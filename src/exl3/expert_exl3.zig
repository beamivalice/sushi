const std = @import("std");
const codebook_tables = @import("codebook_tables.zig");
const expectError = @import("test_expect.zig").expectError;

pub const TILE: usize = 16;
pub const TILE_VALUES: usize = TILE * TILE;
pub const HAD_DIM: usize = 128;
pub const HAD_SCALE: f32 = 0.08838834764831845;
pub const K4: u32 = 4;
pub const MCG_MULT: u32 = 0xCBAC1FED;
pub const MUL1_MULT: u32 = 0x83DCD12D;

/// A hash-mask codebook: one multiply hashes the codeword, `mask` keeps two tiny (often subnormal)
/// halves, and their half sum is rescaled by `scale`. The decoders and kernels take the pair as a
/// parameter, so another member of the family is a new pair, not a new code path.
pub const HashMask = struct { mult: u32, mask: u32, scale: u32 = hash_mask_scale };
pub const hash_mask_scale: u32 = 4096;
pub const ALPHA: HashMask = .{ .mult = 0x84CC1707, .mask = 0x8FE08FC0 };

/// PAIR1's pair codec: weights 2j and 2j+1 both decode from the window of weight 2j+1.
/// `p = cw * mult`; weight 2j is the half sum of `p & mask0`, weight 2j+1 that of
/// `rotl(p, rot) & mask1`, each times `scale`. One row per rate, so a bank decodes with its own.
pub const Pair = struct { mult: u32, rot: u5, mask0: u32, mask1: u32, scale: u32 = 4096 };
/// The pack contract's PAIR1 rows, one per even rate n = 24, 26 ... 64; equal to sashimi's `PAIR1_CONSTANTS`.
const PAIR1_ROWS = [_]Pair{
    .{ .mult = 0x58F41BF3, .rot = 3, .mask0 = 0x8ED78C13, .mask1 = 0x8EEE8C03 }, // n24
    .{ .mult = 0x58F41BF3, .rot = 3, .mask0 = 0x8ED78C13, .mask1 = 0x8EEE8C03 }, // n26
    .{ .mult = 0x7AA2BE15, .rot = 3, .mask0 = 0x8ED78C13, .mask1 = 0x8ECE8C03 }, // n28
    .{ .mult = 0x7B229E11, .rot = 3, .mask0 = 0x8ED78C13, .mask1 = 0x8ECE8C03 }, // n30
    .{ .mult = 0x3B22BE15, .rot = 3, .mask0 = 0x8ED78C13, .mask1 = 0x8ECE8C03 }, // n32
    .{ .mult = 0x46C63E17, .rot = 19, .mask0 = 0x8F9A8E6E, .mask1 = 0x8E258FFE }, // n34
    .{ .mult = 0x46C63E17, .rot = 19, .mask0 = 0x8F9A8E6E, .mask1 = 0x8E258FFE }, // n36
    .{ .mult = 0x46C63E17, .rot = 19, .mask0 = 0x8E6E8F9A, .mask1 = 0x8E258FFE }, // n38
    .{ .mult = 0x46C63E17, .rot = 19, .mask0 = 0x8F9A8E6E, .mask1 = 0x8E258FFE }, // n40
    .{ .mult = 0xF75D60FF, .rot = 19, .mask0 = 0x8E6E8F9A, .mask1 = 0x8E258FFE }, // n42
    .{ .mult = 0xF75D60FF, .rot = 19, .mask0 = 0x8E6E8F9A, .mask1 = 0x8E258FFE }, // n44
    .{ .mult = 0xF75D60FF, .rot = 19, .mask0 = 0x8E6E8F9A, .mask1 = 0x8E258FFE }, // n46
    .{ .mult = 0xF75D60FF, .rot = 19, .mask0 = 0x8E6E8F9A, .mask1 = 0x8E258FFE }, // n48
    .{ .mult = 0xF75D60FF, .rot = 19, .mask0 = 0x8E6E8F9A, .mask1 = 0x8E258FFE }, // n50
    .{ .mult = 0xF75D60FF, .rot = 19, .mask0 = 0x8E6E8F9A, .mask1 = 0x8E258FFE }, // n52
    .{ .mult = 0xF75D60FF, .rot = 19, .mask0 = 0x8E6E8F9A, .mask1 = 0x8E258FFE }, // n54
    .{ .mult = 0x82439F67, .rot = 19, .mask0 = 0x8E6E8F9A, .mask1 = 0x8E258FAE }, // n56
    .{ .mult = 0xE2C7FC0D, .rot = 19, .mask0 = 0x8F408FB0, .mask1 = 0x8F918F89 }, // n58
    .{ .mult = 0xE2C7FC0D, .rot = 19, .mask0 = 0x8F408FA0, .mask1 = 0x8F118FC9 }, // n60
    .{ .mult = 0xE2C7FC0D, .rot = 19, .mask0 = 0x8F408FA0, .mask1 = 0x8F118FC9 }, // n62
    .{ .mult = 0xE2C7FC0D, .rot = 19, .mask0 = 0x8F408FA0, .mask1 = 0x8F118FC9 }, // n64
};

/// The pack contract's PAIR1 row for `rate`; null refuses an odd or out-of-range rate.
pub fn pair1Pair(rate: Rate) ?Pair {
    if (rate.n % 2 != 0 or rate.n < 24 or rate.n > 64) return null;
    return PAIR1_ROWS[(rate.n - 24) / 2];
}

pub const Codebook = enum(u8) {
    mul1 = 0,
    mcg = 1,
    alpha = 2,
    spec1 = 3,
    pair1 = 4,
    std1 = 5,

    pub const count = 6;

    pub fn fromName(name: []const u8) ?Codebook {
        if (std.mem.eql(u8, name, "mcg")) return .mcg;
        if (std.mem.eql(u8, name, "mul1")) return .mul1;
        if (std.mem.eql(u8, name, "alpha")) return .alpha;
        // The converter's name for alpha before its rename; older packs and stamps carry it.
        if (std.mem.eql(u8, name, "andonly")) return .alpha;
        if (std.mem.eql(u8, name, "std1")) return .std1;
        if (std.mem.eql(u8, name, "spec1")) return .spec1;
        if (std.mem.eql(u8, name, "pair1")) return .pair1;
        return null;
    }

    /// A shard stamp's codebook: `s1`, `beta` and `sushi1` (SPEC1's names) and `dd1` and `cantona` (PAIR1's) are read
    /// from shards stamped before their renames.
    pub fn fromStampName(name: []const u8) ?Codebook {
        if (std.mem.eql(u8, name, "s1") or std.mem.eql(u8, name, "beta") or std.mem.eql(u8, name, "sushi1")) return .spec1;
        if (std.mem.eql(u8, name, "dd1") or std.mem.eql(u8, name, "cantona")) return .pair1;
        return fromName(name);
    }

    /// Whether a shard stamped `name` belongs to a pack of this codebook. STD1's global pair was stamped as SPEC1
    /// before it had a codebook of its own.
    pub fn stampedAs(self: Codebook, name: []const u8) bool {
        const stamped = fromStampName(name) orelse return false;
        if (stamped == self) return true;
        return self == .std1 and stamped == .spec1 and !std.mem.eql(u8, name, "spec1");
    }

    /// The codebook's fixed pair: ALPHA's. STD1 and SPEC1 have none, their pair is a row of the pack's table; a bank
    /// decodes with `Decode.hashMask`.
    pub fn hashMask(self: Codebook) ?HashMask {
        return switch (self) {
            .alpha => ALPHA,
            .spec1, .std1, .mcg, .mul1, .pair1 => null,
        };
    }

    /// Whether the codebook decodes through a (multiplier, mask) pair, fixed or from a table.
    pub fn isHashMask(self: Codebook) bool {
        return self == .alpha or self.tabledHashMask();
    }

    /// Whether the codebook decodes through the (multiplier, mask) row of its table: STD1 and SPEC1.
    pub fn tabledHashMask(self: Codebook) bool {
        return self == .spec1 or self == .std1;
    }

    /// Whether a pack of this codebook names a codebook table (STQ's codebooks).
    pub fn hasTable(self: Codebook) bool {
        return self.tabledHashMask() or self == .pair1;
    }

    /// The pair row a bank at `rate` decodes with; non-null only for PAIR1.
    pub fn pair(self: Codebook, rate: Rate) ?Pair {
        return if (self == .pair1) pair1Pair(rate) else null;
    }

    /// The codebooks whose bytes the lane, one-row, cooperative-rows and prefill-grid kernels are proven on.
    pub fn servesLaneFastPaths(self: Codebook) bool {
        return switch (self) {
            .mcg, .alpha, .spec1, .std1, .pair1 => true,
            .mul1 => false,
        };
    }
};

/// The codeword width a pack's Viterbi search hashed: a decoder takes the low
/// `w` bits of the circular bitstream before it decodes. The bitstream and
/// the bits per weight are the same at every width — only the value each
/// window decodes to changes. A pack that names no width is w16, which masks
/// nothing. (Unrelated to the GEMM's row windows.)
pub const Window = enum(u8) {
    /// w16 is tag 0, so a zeroed config means "mask nothing" — the pack every
    /// converter wrote before the field existed. The narrowed widths follow in
    /// ascending order from tag 1, which is what `bits` and `fromBits` index.
    w16 = 0,
    w8,
    w9,
    w10,
    w11,
    w12,
    w13,
    w14,
    w15,
    w18,
    w16_18,

    const mixed_min_n = 48;

    pub fn effectiveForRate(self: Window, rate: Rate) Window {
        if (self != .w16_18) return self;
        // Keep n44 (2.75 bpw) on 2-word W16; W18 needs 35 > 34 bits there and triggers a 3rd-word GEMV cliff.
        return if (rate.n >= mixed_min_n) .w18 else .w16;
    }

    /// Numeric suffix for kernel names and persistent cache keys.
    pub fn key(self: Window) u16 {
        return if (self == .w16_18) 1618 else self.bits();
    }

    pub fn text(self: Window) []const u8 {
        return if (self == .w16_18) "16+18" else @tagName(self)[1..];
    }

    /// A resumed conversion must use the same physical widths even when the wire spelling is unchanged.
    pub fn resumeText(self: Window) []const u8 {
        return if (self == .w16_18) "16+18@n" ++ std.fmt.comptimePrint("{d}", .{mixed_min_n}) else self.text();
    }

    pub fn jsonValue(self: Window) std.json.Value {
        return if (self == .w16_18) .{ .string = self.text() } else .{ .integer = self.bits() };
    }

    pub const min_bits: u8 = 8;
    pub const count = std.enums.values(Window).len;

    pub fn bits(self: Window) u8 {
        if (self == .w16_18) unreachable;
        if (self == .w18) return 18;
        if (self == .w16) return 16;
        return @backingInt(self) + min_bits - 1;
    }

    pub fn mask(self: Window) u32 {
        return (@as(u32, 1) << @intCast(self.bits())) - 1;
    }

    pub fn scalarMask(self: Window) u16 {
        return @truncate(self.mask());
    }

    pub fn index(self: Window) usize {
        return @backingInt(self);
    }

    pub fn fromBits(w: i64) ?Window {
        if (w == 18) return .w18;
        if (w == 16) return .w16;
        if (w < min_bits or w > 15) return null;
        return @fromBackingInt(@intCast(w - min_bits + 1));
    }
};

/// How a pack's trellis decodes. The two travel together — a codeword read
/// under the wrong window is as wrong as one read under the wrong codebook.
pub const Decode = struct {
    codebook: Codebook,
    window: Window = .w16,
    /// The pack's codebook table: an index into `codebook_tables.tables`, one row per rate. STD1 and SPEC1 always have
    /// one, a decode without it has no pair; PAIR1's is informational, every other codebook has none.
    table: ?u8 = null,

    pub fn effectiveForRate(self: Decode, rate: Rate) Decode {
        var dec = self;
        dec.window = self.window.effectiveForRate(rate);
        return dec;
    }

    pub const mul1: Decode = .{ .codebook = .mul1 };
    pub const mcg: Decode = .{ .codebook = .mcg };

    /// Test seam: `codebook` at `window` as a shipped pack names it, SPEC1 under its `spec1-w15` table and STD1 under `std1`.
    pub fn tabled(codebook: Codebook, window: Window) Decode {
        const table: ?u8 = switch (codebook) {
            .spec1 => codebook_tables.indexOf("spec1-w15"),
            .std1 => codebook_tables.indexOf("std1"),
            else => null,
        };
        return .{ .codebook = codebook, .window = window, .table = table };
    }

    /// A table-keyed codebook (STD1, SPEC1) has no pair without a valid table for its codebook; a dispatch refuses it by name.
    pub fn requireTable(self: Decode) error{Exl3CodebookTableUnknown}!void {
        if (self.codebook.tabledHashMask()) {
            const t = self.table orelse return error.Exl3CodebookTableUnknown;
            if (codebook_tables.tableAt(t, self.codebook) == null) return error.Exl3CodebookTableUnknown;
        }
    }

    /// The hash-mask pair a bank at `rate` decodes with: ALPHA's, or the STD1 or SPEC1 table's row; null for any other
    /// codebook, an out-of-bounds or mismatched table index, and a rate the table has no row for.
    pub fn hashMask(self: Decode, rate: Rate) ?HashMask {
        return switch (self.codebook) {
            .alpha => ALPHA,
            .spec1, .std1 => if (self.table) |t| codebook_tables.tabledPairFor(t, self.codebook, rate) else null,
            else => null,
        };
    }
};

/// A trellis rate K = n/16 bits per weight, `n` being the halfwords a packed
/// 256-weight tile carries. Weight t's codeword is the configured window ending at
/// `bitEnd(t)`, so it takes `bitEnd(t) - bitEnd(t-1)` fresh bits; the pattern
/// follows from n and is never stored. An integer K is the uniform case.
pub const Rate = struct {
    n: u32,

    pub const min_n: u32 = 16;
    pub const max_n: u32 = 128;

    pub fn fromK(k: u32) Rate {
        return .{ .n = k * @as(u32, TILE) };
    }

    pub fn halfwords(self: Rate) usize {
        return self.n;
    }

    pub fn words(self: Rate) usize {
        return self.n / 2;
    }

    pub fn totalBits(self: Rate) usize {
        return TILE * @as(usize, self.n);
    }

    /// One past the last bit of weight t's codeword window: floor((t+1)*K).
    pub fn bitEnd(self: Rate, t: usize) usize {
        return ((t + 1) * @as(usize, self.n)) >> 4;
    }

    pub fn freshBits(self: Rate, t: usize) usize {
        return self.bitEnd(t) - if (t == 0) 0 else self.bitEnd(t - 1);
    }

    /// Whether a set of rates (bit n/2 per rate) holds this one; null is every rate.
    /// Rejects odd rates and `n >= 256` (avoiding `u7` cast trap; cf. `Sushi.Spec1.HashMaskTable.rate_in_iff_rowIdx_when_even`).
    pub fn in(self: Rate, set: ?u128) bool {
        if (self.n % 2 != 0 or self.n >= 256) return false;
        const rates = set orelse return true;
        return (rates >> @intCast(self.n / 2)) & 1 == 1;
    }

    pub fn isInteger(self: Rate) bool {
        return self.n % TILE == 0;
    }

    /// The rate as a human reads it ("2.5"), never the packed halfword count.
    pub fn kText(self: Rate, buf: []u8) []const u8 {
        const k = @as(f64, @floatFromInt(self.n)) / 16.0;
        return std.fmt.bufPrint(buf, "{d}", .{k}) catch "?";
    }
};

pub fn packedWords(k: u32) usize {
    return TILE_VALUES * @as(usize, k) / 32;
}

pub fn packedHalfwords(k: u32) usize {
    return TILE_VALUES * @as(usize, k) / 16;
}

/// K1 to K8 in 1/8-bit steps. An odd n would leave a tile's bitstream short of
/// a whole uint32 word, which every reader indexes by.
/// The packed rates a sweep tests: every shipped pack's rate and the table's ends.
pub const ADMITTED_SAMPLE = [_]u32{ 16, 22, 24, 26, 28, 32, 36, 40, 42, 44, 48, 52, 56, 64, 66, 96, 128 };

pub fn kFromPackedDim(packed_hw: usize) ?Rate {
    if (packed_hw % 2 != 0) return null;
    if (packed_hw < Rate.min_n or packed_hw > Rate.max_n) return null;
    return .{ .n = @intCast(packed_hw) };
}

/// How a routed expert's trellis tiles lie in the pack: `[IT][OT][n]` (`pack`), or `[OT/2][IT][2][n]` (`pair_major`),
/// the order the decode and prefill kernels read.
pub const TileOrder = enum {
    pack,
    pair_major,

    /// The `expert_quant.tile_order` value; the legacy order is the field's absence.
    pub fn fromName(name: []const u8) ?TileOrder {
        return if (std.mem.eql(u8, name, "pair_major")) .pair_major else null;
    }
};

pub fn f16BitsToF32(bits: u16) f32 {
    return @floatCast(@as(f16, @bitCast(bits)));
}

pub fn f32ToF16Bits(value: f32) u16 {
    return @bitCast(@as(f16, @floatCast(value)));
}

pub fn decodeMcg(codeword: u16) u16 {
    const mixed = @as(u32, codeword) *% MCG_MULT;
    const pair = 0x3B603B60 ^ (mixed & 0x8FFF8FFF);
    const lo = f16BitsToF32(@truncate(pair));
    const hi = f16BitsToF32(@truncate(pair >> 16));
    return f32ToF16Bits(lo + hi);
}

pub fn decodeMul1(codeword: u16) u16 {
    const mixed = @as(u32, codeword) *% MUL1_MULT;
    const bytes = std.mem.toBytes(mixed);
    var byte_sum: u32 = 0;
    for (bytes) |b| byte_sum += b;
    const h = f16BitsToF32(@truncate(0x6400 + byte_sum));
    const inverse = f16BitsToF32(0x1EEE);
    const bias = f16BitsToF32(0xC931);
    return f32ToF16Bits(@mulAdd(f32, h, inverse, bias));
}

/// MCG's mix without the xor: the mask keeps each half's sign, two exponent bits and its top
/// mantissa bits, so the halves are tiny and often subnormal; their half sum is rescaled by `scale`.
pub fn decodeHashMask(codeword: u16, hm: HashMask) u16 {
    return halfSumScaled((@as(u32, codeword) *% hm.mult) & hm.mask, hm.scale);
}

fn halfSumScaled(halves: u32, scale: u32) u16 {
    const sum = f32ToF16Bits(f16BitsToF32(@truncate(halves)) + f16BitsToF32(@truncate(halves >> 16)));
    return f32ToF16Bits(f16BitsToF32(sum) * @as(f32, @floatFromInt(scale)));
}

/// Both weights of a PAIR1 pair from the odd weight's codeword: `.{ w0, w1 }` as half bits.
pub fn decodePair(codeword: u32, p: Pair) [2]u16 {
    const product = @as(u32, codeword) *% p.mult;
    return .{ halfSumScaled(product & p.mask0, p.scale), halfSumScaled(std.math.rotl(u32, product, p.rot) & p.mask1, p.scale) };
}

/// A scalar codebook's weight. PAIR1 has no scalar decode: a weight needs its pair's codeword (`decodePair`), and
/// STD1's and SPEC1's pair is a table row (`Decode.hashMask`).
pub fn decodeCodeword(codeword: u16, codebook: Codebook) u16 {
    return switch (codebook) {
        .mcg => decodeMcg(codeword),
        .mul1 => decodeMul1(codeword),
        .alpha => decodeHashMask(codeword, ALPHA),
        .spec1, .std1, .pair1 => unreachable,
    };
}

fn wordU32(words: []const u16, index: usize) u32 {
    return @as(u32, words[index * 2]) | (@as(u32, words[index * 2 + 1]) << 16);
}

pub fn unpackTile(words: []const u16, rate: Rate, out: *[TILE_VALUES]u16) void {
    const word_count = rate.words();
    const total = rate.totalBits();
    var thread: usize = 0;
    while (thread < 128) : (thread += 1) {
        const e0 = rate.bitEnd(thread * 2);
        const e1 = rate.bitEnd(thread * 2 + 1);
        // Tail-biting: the pair's window starts 16 bits before e0, one lap up.
        const bit0 = e0 + total - 16;
        const bit2 = e1 + total;
        const index0 = bit0 / 32;
        const index1 = (bit2 - 1) / 32;
        const shift: u6 = @intCast((index1 + 1) * 32 - bit2);
        const merged = (@as(u64, wordU32(words, index0 % word_count)) << 32) | @as(u64, wordU32(words, index1 % word_count));
        const funnel: u32 = @truncate(merged >> shift);
        const fresh: u5 = @intCast(e1 - e0);
        out[thread * 2] = @truncate((funnel >> fresh) & 0xFFFF);
        out[thread * 2 + 1] = @truncate(funnel & 0xFFFF);
    }
}

const DecU16x8 = @Vector(8, u16);
const DecU32x8 = @Vector(8, u32);
const DecF16x8 = @Vector(8, f16);
const DecF32x8 = @Vector(8, f32);
const DecShift8 = @Vector(8, u5);

inline fn halfSumScaled8(halves: DecU32x8, scale: DecF32x8) DecU16x8 {
    const lo_bits: DecU16x8 = @truncate(halves);
    const hi_bits: DecU16x8 = @truncate(halves >> @as(DecShift8, @splat(16)));
    const lo_f32: DecF32x8 = @floatCast(@as(DecF16x8, @bitCast(lo_bits)));
    const hi_f32: DecF32x8 = @floatCast(@as(DecF16x8, @bitCast(hi_bits)));
    const sum_f16: DecF16x8 = @floatCast(lo_f32 + hi_f32);
    const res_f16: DecF16x8 = @floatCast(@as(DecF32x8, @floatCast(sum_f16)) * scale);
    return @bitCast(res_f16);
}

inline fn decodeHashMask8(cws: DecU16x8, hm: HashMask) DecU16x8 {
    const prod = @as(DecU32x8, cws) *% @as(DecU32x8, @splat(hm.mult));
    return halfSumScaled8(prod & @as(DecU32x8, @splat(hm.mask)), @splat(@as(f32, @floatFromInt(hm.scale))));
}

inline fn decodeMcg8(cws: DecU16x8) DecU16x8 {
    const mixed = @as(DecU32x8, cws) *% @as(DecU32x8, @splat(MCG_MULT));
    const pair = @as(DecU32x8, @splat(0x3B603B60)) ^ (mixed & @as(DecU32x8, @splat(0x8FFF8FFF)));
    const lo_bits: DecU16x8 = @truncate(pair);
    const hi_bits: DecU16x8 = @truncate(pair >> @as(DecShift8, @splat(16)));
    const lo_f32: DecF32x8 = @floatCast(@as(DecF16x8, @bitCast(lo_bits)));
    const hi_f32: DecF32x8 = @floatCast(@as(DecF16x8, @bitCast(hi_bits)));
    return @bitCast(@as(DecF16x8, @floatCast(lo_f32 + hi_f32)));
}

inline fn decodeMul1_8(cws: DecU16x8) DecU16x8 {
    const mixed = @as(DecU32x8, cws) *% @as(DecU32x8, @splat(MUL1_MULT));
    const m255: DecU32x8 = @splat(0xFF);
    const byte_sum = (mixed & m255) +
        ((mixed >> @as(DecShift8, @splat(8))) & m255) +
        ((mixed >> @as(DecShift8, @splat(16))) & m255) +
        (mixed >> @as(DecShift8, @splat(24)));
    const h_bits: DecU16x8 = @truncate(@as(DecU32x8, @splat(0x6400)) + byte_sum);
    const h: DecF32x8 = @floatCast(@as(DecF16x8, @bitCast(h_bits)));
    const inv: DecF32x8 = @splat(f16BitsToF32(0x1EEE));
    const bias: DecF32x8 = @splat(f16BitsToF32(0xC931));
    return @bitCast(@as(DecF16x8, @floatCast(@mulAdd(DecF32x8, h, inv, bias))));
}

inline fn decodePair8(cws: DecU32x8, p: Pair) [2]DecU16x8 {
    const prod = @as(DecU32x8, cws) *% @as(DecU32x8, @splat(p.mult));
    const rotated: DecU32x8 = if (p.rot == 0) prod else blk: {
        const rs: DecShift8 = @splat(p.rot);
        const ls: DecShift8 = @splat(@intCast(@as(u6, 32) - p.rot));
        break :blk (prod << rs) | (prod >> ls);
    };
    const sc: DecF32x8 = @splat(@as(f32, @floatFromInt(p.scale)));
    return .{
        halfSumScaled8(prod & @as(DecU32x8, @splat(p.mask0)), sc),
        halfSumScaled8(rotated & @as(DecU32x8, @splat(p.mask1)), sc),
    };
}

/// Converts a slice of raw F16 bit patterns to F32, 8 lanes per vector (bit-exact with `f16BitsToF32`).
pub fn f16BitsSliceToF32(src: []const u16, dst: []f32) void {
    std.debug.assert(src.len == dst.len);
    var i: usize = 0;
    while (i + 8 <= src.len) : (i += 8) {
        const h: DecF16x8 = @bitCast(@as(DecU16x8, src[i..][0..8].*));
        dst[i..][0..8].* = @as(DecF32x8, @floatCast(h));
    }
    while (i < src.len) : (i += 1) dst[i] = f16BitsToF32(src[i]);
}

/// Converts a slice of F32 values to raw F16 bit patterns, 8 lanes per vector (bit-exact with `f32ToF16Bits`).
pub fn f32SliceToF16Bits(src: []const f32, dst: []u16) void {
    std.debug.assert(src.len == dst.len);
    var i: usize = 0;
    while (i + 8 <= src.len) : (i += 8) {
        const h: DecF16x8 = @floatCast(@as(DecF32x8, src[i..][0..8].*));
        dst[i..][0..8].* = @as(DecU16x8, @bitCast(h));
    }
    while (i < src.len) : (i += 1) dst[i] = f32ToF16Bits(src[i]);
}

const TENSOR_CORE_PERM: [TILE_VALUES]usize = blk: {
    var p: [TILE_VALUES]usize = undefined;
    tensorCorePerm(&p);
    break :blk p;
};

pub fn decodeTile(words: []const u16, rate: Rate, policy: Decode, out: *[TILE_VALUES]u16) void {
    const dec = policy.effectiveForRate(rate);
    if (dec.window == .w18) {
        const pair = pair1Pair(rate).?;
        for (0..128) |j| {
            const end = rate.bitEnd(2 * j + 1);
            const last = (end - 1) / 32;
            const prev = if (last == 0) rate.words() - 1 else last - 1;
            const merged = (@as(u64, wordU32(words, prev)) << 32) | wordU32(words, last);
            const cw: u32 = @truncate(merged >> @as(u6, @intCast(32 * (last + 1) - end)));
            const v = decodePair(cw & dec.window.mask(), pair);
            out[TENSOR_CORE_PERM[2 * j]] = v[0];
            out[TENSOR_CORE_PERM[2 * j + 1]] = v[1];
        }
        return;
    }
    var codewords: [TILE_VALUES]u16 = undefined;
    unpackTile(words, rate, &codewords);
    const mask_v: DecU16x8 = @splat(dec.window.scalarMask());
    if (dec.codebook.pair(rate)) |p| {
        var j: usize = 0;
        while (j < TILE_VALUES / 2) : (j += 8) {
            const cws: DecU16x8 = .{
                codewords[2 * (j + 0) + 1], codewords[2 * (j + 1) + 1],
                codewords[2 * (j + 2) + 1], codewords[2 * (j + 3) + 1],
                codewords[2 * (j + 4) + 1], codewords[2 * (j + 5) + 1],
                codewords[2 * (j + 6) + 1], codewords[2 * (j + 7) + 1],
            };
            const w = decodePair8(cws & mask_v, p);
            inline for (0..8) |lane| {
                out[TENSOR_CORE_PERM[2 * (j + lane)]] = w[0][lane];
                out[TENSOR_CORE_PERM[2 * (j + lane) + 1]] = w[1][lane];
            }
        }
        return;
    }
    const hm = dec.hashMask(rate);
    if (dec.codebook.tabledHashMask() and hm == null) @panic("STD1 or SPEC1 decode without a codebook table row for this rate");
    if (hm) |h| {
        var i: usize = 0;
        while (i < TILE_VALUES) : (i += 8) {
            const cws = @as(DecU16x8, codewords[i..][0..8].*) & mask_v;
            const decoded = decodeHashMask8(cws, h);
            inline for (0..8) |lane| out[TENSOR_CORE_PERM[i + lane]] = decoded[lane];
        }
    } else switch (dec.codebook) {
        .mcg => {
            var i: usize = 0;
            while (i < TILE_VALUES) : (i += 8) {
                const cws = @as(DecU16x8, codewords[i..][0..8].*) & mask_v;
                const decoded = decodeMcg8(cws);
                inline for (0..8) |lane| out[TENSOR_CORE_PERM[i + lane]] = decoded[lane];
            }
        },
        .mul1 => {
            var i: usize = 0;
            while (i < TILE_VALUES) : (i += 8) {
                const cws = @as(DecU16x8, codewords[i..][0..8].*) & mask_v;
                const decoded = decodeMul1_8(cws);
                inline for (0..8) |lane| out[TENSOR_CORE_PERM[i + lane]] = decoded[lane];
            }
        },
        else => unreachable,
    }
}

pub const Int8WeightScale = struct {
    /// FP16 bit pattern of `half(127.0 / M_max)`.
    inv_sw_h_bits: u16,
    /// FP32 weight dequant scale `1.0 / f32(half(127.0 / M_max))`, matching the rounded `half` multiplier.
    sw_f32: f32,
};

const n_even_rates: usize = (Rate.max_n - Rate.min_n) / 2 + 1;
const n_pair1_rates: usize = (64 - 24) / 2 + 1;

var max_abs_scalar_cache: [3][Window.count]std.atomic.Value(u32) = @splat(@splat(std.atomic.Value(u32).init(0)));
var max_abs_pair1_cache: [Window.count][n_pair1_rates]std.atomic.Value(u32) = @splat(@splat(std.atomic.Value(u32).init(0)));
var max_abs_tabled_cache: [codebook_tables.tables.len][Window.count][n_even_rates]std.atomic.Value(u32) = @splat(@splat(@splat(std.atomic.Value(u32).init(0))));

fn cacheSlotForMaxAbs(dec: Decode, rate: Rate) ?*std.atomic.Value(u32) {
    if (rate.n % 2 != 0 or rate.n < Rate.min_n or rate.n > Rate.max_n) return null;
    if (dec.window == .w18 and (dec.codebook != .pair1 or rate.n < 44)) return null;
    const wi = dec.window.index();
    return switch (dec.codebook) {
        .mul1 => &max_abs_scalar_cache[0][wi],
        .mcg => &max_abs_scalar_cache[1][wi],
        .alpha => &max_abs_scalar_cache[2][wi],
        .pair1 => if (rate.n >= 24 and rate.n <= 64) &max_abs_pair1_cache[wi][(rate.n - 24) / 2] else null,
        .spec1, .std1 => blk: {
            const tid = dec.table orelse return null;
            if (tid >= codebook_tables.tables.len) return null;
            break :blk &max_abs_tabled_cache[tid][wi][(rate.n - Rate.min_n) / 2];
        },
    };
}

/// Exact algebraic bitmask magnitude ceiling `max(|h_lo + h_hi|) * scale` for a PAIR1 row.
/// Proved exact for all PAIR1-W18 rates (`n = 44..64`) and bit-identical for `int8WeightScale.inv_sw_h_bits`
/// across all 21 PAIR1 rates (`W16`, `W18`, `W16_18`); cf. `Pair1SWAR.pair1_ceiling_tightness_witnesses`.
fn pair1MaskCeiling(p: Pair) f32 {
    const scale_h: f16 = @floatFromInt(p.scale);
    const m0_lo: f16 = @bitCast(@as(u16, @truncate(p.mask0 & 0x7FFF)));
    const m0_hi: f16 = @bitCast(@as(u16, @truncate((p.mask0 >> 16) & 0x7FFF)));
    const m1_lo: f16 = @bitCast(@as(u16, @truncate(p.mask1 & 0x7FFF)));
    const m1_hi: f16 = @bitCast(@as(u16, @truncate((p.mask1 >> 16) & 0x7FFF)));
    const c0: f32 = @floatCast((m0_lo + m0_hi) * scale_h);
    const c1: f32 = @floatCast((m1_lo + m1_hi) * scale_h);
    return @max(c0, c1);
}

/// Hard algebraic ceiling `max |w|` over all masked codewords for `(dec, rate)`.
/// Returns null if `dec`/`rate` has no valid decode (e.g. missing table row).
pub fn maxAbsWeight(policy: Decode, rate: Rate) ?f32 {
    if (policy.window == .w16_18 and policy.codebook != .pair1) return null;
    const dec = policy.effectiveForRate(rate);
    const slot = cacheSlotForMaxAbs(dec, rate) orelse return null;
    if (dec.codebook == .pair1 and dec.window == .w18) {
        const p = pair1Pair(rate) orelse return null;
        return @max(pair1MaskCeiling(p), 1e-6);
    }
    const cached = slot.load(.acquire);
    if (cached != 0) return @bitCast(cached);
    const limit: u32 = @as(u32, dec.window.mask()) + 1;
    var mx_v: DecF32x8 = @splat(0);
    const iota8: DecU16x8 = std.simd.iota(u16, 8);
    if (dec.codebook.pair(rate)) |p| {
        var cw: u32 = 0;
        while (cw < limit) : (cw += 8) {
            const cws = @as(DecU32x8, @splat(cw)) + @as(DecU32x8, iota8);
            const w = decodePair8(cws, p);
            const f0: DecF32x8 = @floatCast(@as(DecF16x8, @bitCast(w[0])));
            const f1: DecF32x8 = @floatCast(@as(DecF16x8, @bitCast(w[1])));
            mx_v = @max(mx_v, @max(@abs(f0), @abs(f1)));
        }
    } else if (dec.codebook.tabledHashMask()) {
        const hm = dec.hashMask(rate) orelse return null;
        var cw: u32 = 0;
        while (cw < limit) : (cw += 8) {
            const cws = @as(DecU16x8, @splat(@intCast(cw))) + iota8;
            const f: DecF32x8 = @floatCast(@as(DecF16x8, @bitCast(decodeHashMask8(cws, hm))));
            mx_v = @max(mx_v, @abs(f));
        }
    } else {
        var cw: u32 = 0;
        while (cw < limit) : (cw += 8) {
            const cws = @as(DecU16x8, @splat(@intCast(cw))) + iota8;
            const decoded: DecU16x8 = switch (dec.codebook) {
                .mcg => decodeMcg8(cws),
                .mul1 => decodeMul1_8(cws),
                .alpha => decodeHashMask8(cws, ALPHA),
                else => unreachable,
            };
            const f: DecF32x8 = @floatCast(@as(DecF16x8, @bitCast(decoded)));
            mx_v = @max(mx_v, @abs(f));
        }
    }
    const mx: f32 = @reduce(.Max, mx_v);
    const safe_mx = @max(mx, 1e-6);
    slot.store(@bitCast(safe_mx), .release);
    return safe_mx;
}

/// Convert a codebook's maximum weight magnitude `mx` into the finite binary16 quantization multiplier
/// `inv_sw_h = half(min(127.0 / mx, 65504.0))` and unbiased FP32 reciprocal `sw_f32`.
/// Bit-identical to `half(127.0 / mx)` for every real codebook (`mx >= 127.0 / 65504.0`), while preventing
/// degenerate/all-zero codebooks (`mx == 0` or `1e-6` floor) from overflowing `half` to `+Inf` (`0x7C00`)
/// (cf. `proof/nax-i8_report.md` hazard #3, `proof/nax-i8/FoldedFmaInt8.lean`).
pub fn int8WeightScaleFromMaxAbs(mx: f32) Int8WeightScale {
    const max_inv_h: f64 = std.math.floatMax(f16); // 65504.0 (0x7BFF)
    const inv_f64: f64 = if (std.math.isFinite(mx) and mx > 0.0)
        @min(@as(f64, 127.0) / @as(f64, mx), max_inv_h)
    else
        max_inv_h;
    const inv_h: f16 = @floatCast(inv_f64);
    const inv_f32: f32 = @floatCast(inv_h);
    return .{
        .inv_sw_h_bits = @bitCast(inv_h),
        .sw_f32 = 1.0 / inv_f32,
    };
}

/// Quantization multiplier (`half(127.0 / M_max)`) and unbiased dequantization scale (`1.0 / f32(half(127.0 / M_max))`)
/// for direct `trellis -> int8` conversion with zero clipping and zero dynamic reduction.
pub fn int8WeightScale(policy: Decode, rate: Rate) ?Int8WeightScale {
    const mx: f32 = blk: {
        if (policy.codebook == .pair1) {
            const dec = policy.effectiveForRate(rate);
            if (dec.window == .w16 or dec.window == .w18) {
                if (cacheSlotForMaxAbs(dec, rate) == null) return null;
                const p = pair1Pair(rate) orelse return null;
                break :blk @max(pair1MaskCeiling(p), 1e-6);
            }
        }
        break :blk maxAbsWeight(policy, rate) orelse return null;
    };
    return int8WeightScaleFromMaxAbs(mx);
}

/// Host truth for a Metal PAIR1 pair decode run over all 65536 codewords at `rate`: `got[cw]` holds weight 2j's
/// half bits low and weight 2j+1's high. The first codeword whose pair differs, or 0 for a rate with no row.
pub fn firstPair1PairMismatch(rate: Rate, got: []const u32) ?usize {
    const p = pair1Pair(rate) orelse return 0;
    if (got.len != 1 << 16) return 0;
    for (got, 0..) |v, cw| {
        const w = decodePair(@intCast(cw), p);
        if (v != (@as(u32, w[0]) | (@as(u32, w[1]) << 16))) return cw;
    }
    return null;
}

/// Host truth for a Metal PAIR1 tile decode: the first row-major weight of `got` that differs from `decodeTile`.
pub fn firstPair1TileMismatch(words: []const u16, rate: Rate, got: *const [TILE_VALUES]u16) ?usize {
    var want: [TILE_VALUES]u16 = undefined;
    decodeTile(words, rate, .{ .codebook = .pair1 }, &want);
    for (want, got, 0..) |a, b, i| if (a != b) return i;
    return null;
}

pub fn tensorCorePerm(out: *[TILE_VALUES]usize) void {
    var thread: usize = 0;
    while (thread < 32) : (thread += 1) {
        const row0 = (thread % 4) * 2;
        const row1 = row0 + 1;
        const row2 = row0 + 8;
        const row3 = row0 + 9;
        const col0 = thread / 4;
        const col1 = col0 + 8;
        const base = thread * 8;
        out[base + 0] = row0 * 16 + col0;
        out[base + 1] = row1 * 16 + col0;
        out[base + 2] = row2 * 16 + col0;
        out[base + 3] = row3 * 16 + col0;
        out[base + 4] = row0 * 16 + col1;
        out[base + 5] = row1 * 16 + col1;
        out[base + 6] = row2 * 16 + col1;
        out[base + 7] = row3 * 16 + col1;
    }
}

fn hadamardEntry(row: usize, col: usize) f32 {
    const bits = @popCount(row & col);
    const sign: f32 = if (bits % 2 == 0) 1.0 else -1.0;
    return sign * HAD_SCALE;
}

const had_signed: [HAD_DIM][HAD_DIM]f32 = blk: {
    @setEvalBranchQuota(200_000);
    var t: [HAD_DIM][HAD_DIM]f32 = undefined;
    for (0..HAD_DIM) |r| {
        for (0..HAD_DIM) |k| t[r][k] = hadamardEntry(r, k);
    }
    break :blk t;
};
const had_lanes = 16;
const HadVec = @Vector(had_lanes, f32);

/// out[r] = sum over k of H[r][k] * values[k], each sum in k order; lanes run 16 outputs at once (H is symmetric).
pub fn hadamard128(values: *[HAD_DIM]f32) void {
    var tmp: [HAD_DIM]f32 = undefined;
    var c: usize = 0;
    while (c < HAD_DIM) : (c += had_lanes) {
        var acc: HadVec = @splat(0);
        for (0..HAD_DIM) |k| acc += @as(HadVec, had_signed[k][c..][0..had_lanes].*) * @as(HadVec, @splat(values[k]));
        tmp[c..][0..had_lanes].* = acc;
    }
    values.* = tmp;
}

pub const had_lanes8 = 8;
pub const HadVec8 = @Vector(had_lanes8, f32);

/// `hadamard128` down eight adjacent columns of a strided run: `v[r]` holds row `r` of the eight columns, so the
/// gathers and scatters become contiguous 32-byte accesses. Each output keeps `hadamard128`'s k order and its
/// separate multiply-then-add rounding, so the result is bit-identical.
pub fn hadamard128Cols8(v: *[HAD_DIM]HadVec8) void {
    var tmp: [HAD_DIM]HadVec8 = undefined;
    for (0..HAD_DIM) |r| {
        var acc: HadVec8 = @splat(0);
        for (0..HAD_DIM) |k| acc += @as(HadVec8, @splat(had_signed[r][k])) * v[k];
        tmp[r] = acc;
    }
    v.* = tmp;
}

/// `hadamard128` down every column of the HAD_DIM rows of `w` from `row0` ([rows, cols] row-major), 16 columns at a
/// time; `tmp` holds HAD_DIM * cols.
fn hadamardColumns(w: []f32, row0: usize, cols: usize, tmp: []f32) void {
    for (0..HAD_DIM) |r| {
        var c: usize = 0;
        while (c < cols) : (c += had_lanes) {
            var acc: HadVec = @splat(0);
            for (0..HAD_DIM) |k| acc += @as(HadVec, @splat(had_signed[r][k])) * @as(HadVec, w[(row0 + k) * cols + c ..][0..had_lanes].*);
            tmp[r * cols + c ..][0..had_lanes].* = acc;
        }
    }
    @memcpy(w[row0 * cols ..][0 .. HAD_DIM * cols], tmp[0 .. HAD_DIM * cols]);
}

pub fn reconstructInner(
    trellis: []const u16,
    in_features: usize,
    out_features: usize,
    rate: Rate,
    dec: Decode,
    out: []u16,
) void {
    const in_tiles = in_features / TILE;
    const out_tiles = out_features / TILE;
    const packed_n = rate.halfwords();
    var tile_out: [TILE_VALUES]u16 = undefined;
    for (0..in_tiles) |tk| {
        for (0..out_tiles) |tn| {
            const off = (tk * out_tiles + tn) * packed_n;
            decodeTile(trellis[off..][0..packed_n], rate, dec, &tile_out);
            for (0..TILE) |r| {
                const dst = (tk * TILE + r) * out_features + tn * TILE;
                @memcpy(out[dst .. dst + TILE], tile_out[r * TILE ..][0..TILE]);
            }
        }
    }
}

pub fn reconstructPublic(
    allocator: std.mem.Allocator,
    trellis: []const u16,
    suh: []const u16,
    svh: []const u16,
    in_features: usize,
    out_features: usize,
    rate: Rate,
    dec: Decode,
    out: []u16,
) !void {
    const inner = try allocator.alloc(u16, in_features * out_features);
    defer allocator.free(inner);
    reconstructInner(trellis, in_features, out_features, rate, dec, inner);
    const w = try allocator.alloc(f32, in_features * out_features);
    defer allocator.free(w);
    f16BitsSliceToF32(inner, w);
    const tmp = try allocator.alloc(f32, HAD_DIM * out_features);
    defer allocator.free(tmp);
    var row_block: usize = 0;
    while (row_block < in_features) : (row_block += HAD_DIM) hadamardColumns(w, row_block, out_features, tmp);
    for (0..in_features) |r| {
        const s = f16BitsToF32(suh[r]);
        const sv: DecF32x8 = @splat(s);
        const row = w[r * out_features ..][0..out_features];
        var c: usize = 0;
        while (c + 8 <= out_features) : (c += 8) row[c..][0..8].* = @as(DecF32x8, row[c..][0..8].*) * sv;
        while (c < out_features) : (c += 1) row[c] *= s;
    }
    var col_block: usize = 0;
    while (col_block < out_features) : (col_block += HAD_DIM) {
        for (0..in_features) |r| hadamard128(w[r * out_features + col_block ..][0..HAD_DIM]);
    }
    const sv_f32 = try allocator.alloc(f32, out_features);
    defer allocator.free(sv_f32);
    f16BitsSliceToF32(svh, sv_f32);
    for (0..in_features) |r| {
        const row = w[r * out_features ..][0..out_features];
        var c: usize = 0;
        while (c + 8 <= out_features) : (c += 8) {
            row[c..][0..8].* = @as(DecF32x8, row[c..][0..8].*) * @as(DecF32x8, sv_f32[c..][0..8].*);
        }
        while (c < out_features) : (c += 1) row[c] *= sv_f32[c];
    }
    f32SliceToF16Bits(w, out);
}

pub fn prepareInput(x: []const f32, suh: []const u16, out: []f32) void {
    for (x, suh, out) |xv, s, *d| {
        d.* = f16BitsToF32(f32ToF16Bits(xv)) * f16BitsToF32(s);
    }
    var block: usize = 0;
    while (block < out.len) : (block += HAD_DIM) {
        var vec: [HAD_DIM]f32 = undefined;
        @memcpy(&vec, out[block..][0..HAD_DIM]);
        hadamard128(&vec);
        for (0..HAD_DIM) |i| out[block + i] = f16BitsToF32(f32ToF16Bits(vec[i]));
    }
}

pub fn innerGemv(
    trellis: []const u16,
    transformed: []const f32,
    in_features: usize,
    out_features: usize,
    rate: Rate,
    dec: Decode,
    out: []f32,
) void {
    const in_tiles = in_features / TILE;
    const out_tiles = out_features / TILE;
    const packed_n = rate.halfwords();
    @memset(out, 0);
    var tile_w: [TILE_VALUES]u16 = undefined;
    for (0..in_tiles) |tk| {
        for (0..out_tiles) |tn| {
            const off = (tk * out_tiles + tn) * packed_n;
            decodeTile(trellis[off..][0..packed_n], rate, dec, &tile_w);
            const xbase = tk * TILE;
            const ybase = tn * TILE;
            for (0..TILE) |r| {
                const xv: DecF32x8 = @splat(transformed[xbase + r]);
                const w_lo: DecF32x8 = @floatCast(@as(DecF16x8, @bitCast(@as(DecU16x8, tile_w[r * TILE ..][0..8].*))));
                const w_hi: DecF32x8 = @floatCast(@as(DecF16x8, @bitCast(@as(DecU16x8, tile_w[r * TILE + 8 ..][0..8].*))));
                out[ybase..][0..8].* = @as(DecF32x8, out[ybase..][0..8].*) + xv * w_lo;
                out[ybase + 8 ..][0..8].* = @as(DecF32x8, out[ybase + 8 ..][0..8].*) + xv * w_hi;
            }
        }
    }
    for (out) |*v| v.* = f16BitsToF32(f32ToF16Bits(v.*));
}

pub fn finishOutput(inner: []const f32, svh: []const u16, out: []f32) void {
    @memcpy(out, inner);
    var block: usize = 0;
    while (block < out.len) : (block += HAD_DIM) {
        var vec: [HAD_DIM]f32 = undefined;
        @memcpy(&vec, out[block..][0..HAD_DIM]);
        hadamard128(&vec);
        @memcpy(out[block..][0..HAD_DIM], &vec);
    }
    for (out, svh) |*v, s| v.* = f16BitsToF32(f32ToF16Bits(v.* * f16BitsToF32(s)));
}

pub fn project(
    x: []const f32,
    trellis: []const u16,
    suh: []const u16,
    svh: []const u16,
    in_features: usize,
    out_features: usize,
    rate: Rate,
    dec: Decode,
    transformed: []f32,
    inner: []f32,
    out: []f32,
) void {
    // Which scratch is which length is the whole contract here, and a wrong
    // one reaches `@memcpy` as silent UB under ReleaseFast.
    std.debug.assert(x.len == in_features and suh.len == in_features and transformed.len == in_features);
    std.debug.assert(svh.len == out_features and inner.len == out_features and out.len == out_features);
    prepareInput(x, suh, transformed);
    innerGemv(trellis, transformed, in_features, out_features, rate, dec, inner);
    finishOutput(inner, svh, out);
}

/// `@embedFile` is byte-aligned and the linker lands it wherever it likes, so a
/// fixture read as u16 through a `[]const u8` is a coin flip on the blob's
/// address. These copies carry the alignment every reader assumes.
pub const fixtures = struct {
    pub const k4 = aligned(@embedFile("fixtures/exl3_k4_linear.safetensors"));
    pub const k3 = aligned(@embedFile("fixtures/exl3_k3_linear.safetensors"));
    pub const k2 = aligned(@embedFile("fixtures/exl3_k2_linear.safetensors"));
    pub const k2p5_mcg = aligned(@embedFile("fixtures/exl3_k2p5_mcg_linear.safetensors"));
    pub const k3_mcg = aligned(@embedFile("fixtures/exl3_k3_mcg_linear.safetensors"));
    /// Searched AND decoded at window 12 by sashimi: the only fixture that
    /// certifies a narrowed window against the library rather than against our
    /// own masking of a w16 bitstream.
    pub const k2p5_mcg_w12 = aligned(@embedFile("fixtures/exl3_k2p5_mcg_w12_linear.safetensors"));
    /// Random packed PAIR1 tiles at every even rate K1.5 to K4 (`trellis_n<n>`) and sashimi's numpy decode of
    /// each, row-major (`decoded_n<n>`): tests/dump_pair1_fixtures.py.
    pub const pair1_tiles = aligned(@embedFile("fixtures/exl3_pair1_tiles.safetensors"));

    fn aligned(comptime raw: []const u8) *align(8) const [raw.len]u8 {
        const holder = struct {
            const value: [raw.len]u8 align(8) = raw[0..raw.len].*;
        };
        return &holder.value;
    }
};

const fixture_bytes = fixtures.k4;

const TensorView = struct {
    dtype: []const u8,
    shape: []const usize,
    bytes: []const u8,
};

fn parseSafetensors(allocator: std.mem.Allocator, raw: []const u8) !std.StringHashMap(TensorView) {
    if (raw.len < 8) return error.TruncatedSafetensors;
    const header_len = std.mem.readInt(u64, raw[0..8], .little);
    if (8 + header_len > raw.len) return error.TruncatedSafetensors;
    const header = raw[8 .. 8 + header_len];
    const data = raw[8 + header_len ..];
    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, header, .{});
    defer parsed.deinit();
    var map = std.StringHashMap(TensorView).init(allocator);
    errdefer map.deinit();
    if (parsed.value != .object) return error.BadSafetensorsHeader;
    var it = parsed.value.object.iterator();
    while (it.next()) |entry| {
        if (std.mem.eql(u8, entry.key_ptr.*, "__metadata__")) continue;
        if (entry.value_ptr.* != .object) continue;
        const obj = entry.value_ptr.*.object;
        const dtype = obj.get("dtype") orelse continue;
        const shape_v = obj.get("shape") orelse continue;
        const offsets = obj.get("data_offsets") orelse continue;
        if (dtype != .string or shape_v != .array or offsets != .array) continue;
        if (offsets.array.items.len != 2) continue;
        const start: usize = @intCast(offsets.array.items[0].integer);
        const end: usize = @intCast(offsets.array.items[1].integer);
        var shape = try allocator.alloc(usize, shape_v.array.items.len);
        for (shape_v.array.items, 0..) |d, i| shape[i] = @intCast(d.integer);
        try map.put(try allocator.dupe(u8, entry.key_ptr.*), .{
            .dtype = try allocator.dupe(u8, dtype.string),
            .shape = shape,
            .bytes = data[start..end],
        });
    }
    return map;
}

fn asU16(view: TensorView) []const u16 {
    return @alignCast(std.mem.bytesAsSlice(u16, view.bytes));
}

test "exl3 packed dim is an even halfword count from K1 to K8 and prints as a rate" {
    const t = std.testing;
    var buf: [8]u8 = undefined;
    try t.expectEqual(@as(u32, 32), kFromPackedDim(32).?.n);
    try t.expectEqual(@as(u32, 40), kFromPackedDim(40).?.n);
    try t.expectEqual(@as(u32, 44), kFromPackedDim(44).?.n);
    try t.expectEqual(@as(u32, 64), kFromPackedDim(64).?.n);
    try t.expectEqual(@as(?Rate, null), kFromPackedDim(14));
    try t.expectEqual(@as(?Rate, null), kFromPackedDim(130));
    try t.expectEqual(@as(?Rate, null), kFromPackedDim(41));
    try t.expectEqualStrings("2", kFromPackedDim(32).?.kText(&buf));
    try t.expectEqualStrings("2.5", kFromPackedDim(40).?.kText(&buf));
    try t.expectEqualStrings("2.75", kFromPackedDim(44).?.kText(&buf));
    try t.expectEqualStrings("3", kFromPackedDim(48).?.kText(&buf));
    try t.expectEqualStrings("4", kFromPackedDim(64).?.kText(&buf));
    try t.expect(kFromPackedDim(48).?.isInteger());
    try t.expect(!kFromPackedDim(40).?.isInteger());
    try t.expectEqual(@as(usize, 32), packedHalfwords(2));
    try t.expectEqual(@as(usize, 48), packedHalfwords(3));
    try t.expectEqual(@as(usize, 64), packedHalfwords(4));
}

test "exl3 bit ends match a hand-computed table at n 40, 44, 48 and 64" {
    const t = std.testing;
    const Case = struct { n: u32, ends: [8]usize, fresh: [16]usize };
    const cases = [_]Case{
        .{
            .n = 40,
            .ends = .{ 2, 5, 7, 10, 12, 15, 17, 20 },
            .fresh = .{ 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3 },
        },
        .{
            .n = 44,
            .ends = .{ 2, 5, 8, 11, 13, 16, 19, 22 },
            .fresh = .{ 2, 3, 3, 3, 2, 3, 3, 3, 2, 3, 3, 3, 2, 3, 3, 3 },
        },
        .{
            .n = 48,
            .ends = .{ 3, 6, 9, 12, 15, 18, 21, 24 },
            .fresh = .{ 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3 },
        },
        .{
            .n = 64,
            .ends = .{ 4, 8, 12, 16, 20, 24, 28, 32 },
            .fresh = .{ 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4 },
        },
    };
    for (cases) |c| {
        const rate = Rate{ .n = c.n };
        for (c.ends, 0..) |want, i| try t.expectEqual(want, rate.bitEnd(i));
        for (c.fresh, 0..) |want, i| try t.expectEqual(want, rate.freshBits(i));
        try t.expectEqual(@as(usize, 16 * c.n), rate.bitEnd(255));
        try t.expectEqual(@as(usize, 16 * c.n), rate.totalBits());
        try t.expectEqual(@as(usize, c.n / 2), rate.words());
        var sum: usize = 0;
        for (0..256) |i| sum += rate.freshBits(i);
        try t.expectEqual(rate.totalBits(), sum);
    }
}

test "exl3 MUL1 codebook pins known codewords" {
    const t = std.testing;
    try t.expectEqual(@as(u16, 49896), decodeMul1(0));
    try t.expectEqual(@as(u16, 14625), decodeMul1(1));
    try t.expectEqual(@as(u16, 47511), decodeMul1(7));
}

test "exl3 codebook names resolve and an unknown name is null" {
    const t = std.testing;
    try t.expectEqual(Codebook.mul1, Codebook.fromName("mul1").?);
    try t.expectEqual(Codebook.mcg, Codebook.fromName("mcg").?);
    try t.expectEqual(Codebook.alpha, Codebook.fromName("alpha").?);
    try t.expectEqual(Codebook.alpha, Codebook.fromName("andonly").?);
    try t.expectEqual(Codebook.std1, Codebook.fromName("std1").?);
    try t.expectEqual(Codebook.spec1, Codebook.fromName("spec1").?);
    try t.expectEqual(Codebook.pair1, Codebook.fromName("pair1").?);
    for ([_][]const u8{ "s1", "dd1", "beta", "sushi1", "cantona", "mul2" }) |old| try t.expectEqual(@as(?Codebook, null), Codebook.fromName(old));
}

test "a shard stamped before STD1, SPEC1 and PAIR1 reads as the codec it names today" {
    const t = std.testing;
    for ([_][]const u8{ "s1", "beta", "sushi1", "spec1" }) |name| try t.expectEqual(Codebook.spec1, Codebook.fromStampName(name).?);
    for ([_][]const u8{ "dd1", "cantona", "pair1" }) |name| try t.expectEqual(Codebook.pair1, Codebook.fromStampName(name).?);
    try t.expectEqual(Codebook.std1, Codebook.fromStampName("std1").?);
    try t.expectEqual(@as(?Codebook, null), Codebook.fromStampName("mul2"));
    // The global pair was stamped as SPEC1 before it had a codebook of its own.
    for ([_][]const u8{ "s1", "beta", "sushi1", "std1" }) |name| try t.expect(Codebook.std1.stampedAs(name));
    for ([_][]const u8{ "spec1", "pair1", "mcg" }) |name| try t.expect(!Codebook.std1.stampedAs(name));
    try t.expect(Codebook.spec1.stampedAs("s1") and Codebook.spec1.stampedAs("spec1") and !Codebook.spec1.stampedAs("std1"));
    try t.expect(Codebook.pair1.stampedAs("cantona") and !Codebook.pair1.stampedAs("std1"));
}

test "exl3 std1 decodes as spec1 does with the same pair at every rate" {
    const t = std.testing;
    const std1 = Decode.tabled(.std1, .w15);
    const as_spec1: Decode = .{ .codebook = .spec1, .window = .w15, .table = std1.table };
    try t.expect(Codebook.std1.isHashMask() and Codebook.std1.hashMask() == null);
    for ([_]u32{ 24, 32, 40, 48, 64 }) |n| {
        const hm = std1.hashMask(.{ .n = n }).?;
        try t.expectEqual(HashMask{ .mult = 0x840C1F37, .mask = 0x8FFE8FD0 }, hm);
        // `tableAt` rejects a `.std1` table index under `.spec1` (cf. `Sushi.Spec1.HashMaskTable.bug_expert_exl3_1069_as_spec1_returns_none`).
        try t.expectEqual(@as(?HashMask, null), as_spec1.hashMask(.{ .n = n }));
        try expectError(error.Exl3CodebookTableUnknown, as_spec1.requireTable());
        // Decoding with `.std1` matches `decodeHashMask` directly using the same pair.
        var perm: [TILE_VALUES]usize = undefined;
        tensorCorePerm(&perm);
        var words: [64]u16 = @splat(0);
        for (0..n) |i| words[i] = @intCast((i * 0x9E37 + n) & 0xFFFF);
        var got_std1: [TILE_VALUES]u16 = undefined;
        var codes: [TILE_VALUES]u16 = undefined;
        decodeTile(words[0..n], .{ .n = n }, std1, &got_std1);
        unpackTile(words[0..n], .{ .n = n }, &codes);
        for (0..TILE_VALUES) |i| {
            try t.expectEqual(decodeHashMask(codes[i] & Window.w15.scalarMask(), hm), got_std1[perm[i]]);
        }
    }
}

test "exl3 alpha codebook pins known codewords, subnormal halves included" {
    const t = std.testing;
    try t.expectEqual(@as(u16, 0x0000), decodeCodeword(0, .alpha));
    try t.expectEqual(@as(u16, 0x3080), decodeCodeword(1, .alpha));
    try t.expectEqual(@as(u16, 0xBD20), decodeCodeword(3, .alpha));
    // Both masked halves are subnormal here.
    try t.expectEqual(@as(u16, 0xB100), decodeCodeword(7, .alpha));
    try t.expectEqual(@as(u16, 0xAB00), decodeCodeword(0x39, .alpha));
    try t.expectEqual(@as(u16, 0xB9D0), decodeCodeword(0xFFFF, .alpha));
}

// Sashimi's reference decoder gives these bits for this fixture pair, whose half sum rounds on some codewords (0x15, 0x3E).
test "exl3 hash-mask decode pins known codewords, rounded half sums included" {
    const t = std.testing;
    const pair: HashMask = .{ .mult = 0x840C1F37, .mask = 0x8FFE8FD0 };
    try t.expectEqual(@as(u16, 0x0000), decodeHashMask(0, pair));
    try t.expectEqual(@as(u16, 0x3E0D), decodeHashMask(1, pair));
    try t.expectEqual(@as(u16, 0xBF94), decodeHashMask(7, pair));
    try t.expectEqual(@as(u16, 0xC060), decodeHashMask(0x15, pair));
    try t.expectEqual(@as(u16, 0xC164), decodeHashMask(0x3E, pair));
    try t.expectEqual(@as(u16, 0xBAD0), decodeHashMask(0x1234, pair));
    try t.expectEqual(@as(u16, 0xBB8A), decodeHashMask(0xFFFF, pair));
}

test "exl3 spec1 has no pair of its own: only a table row decodes it" {
    const t = std.testing;
    try t.expect(Codebook.spec1.hashMask() == null and Codebook.spec1.isHashMask() and Codebook.alpha.isHashMask());
    try t.expect((Decode{ .codebook = .spec1 }).hashMask(.{ .n = 40 }) == null);
    const w15 = codebook_tables.indexOf("spec1-w15");
    try t.expect((Decode{ .codebook = .spec1, .table = w15 }).hashMask(.{ .n = 40 }) != null);
}

test "exl3 pair1 has a pair row at every even rate from K1.5 to K4 and none elsewhere" {
    const t = std.testing;
    var n: u32 = 16;
    while (n <= 72) : (n += 1) {
        const p = Codebook.pair1.pair(.{ .n = n });
        try t.expectEqual(n % 2 == 0 and n >= 24 and n <= 64, p != null);
        try t.expectEqual(@as(?Pair, null), Codebook.spec1.pair(.{ .n = n }));
    }
    try t.expectEqual(Pair{ .mult = 0x58F41BF3, .rot = 3, .mask0 = 0x8ED78C13, .mask1 = 0x8EEE8C03 }, pair1Pair(.{ .n = 24 }).?);
    try t.expectEqual(Pair{ .mult = 0x3B22BE15, .rot = 3, .mask0 = 0x8ED78C13, .mask1 = 0x8ECE8C03 }, pair1Pair(.{ .n = 32 }).?);
    try t.expectEqual(Pair{ .mult = 0xF75D60FF, .rot = 19, .mask0 = 0x8E6E8F9A, .mask1 = 0x8E258FFE }, pair1Pair(.{ .n = 48 }).?);
    try t.expectEqual(Pair{ .mult = 0x82439F67, .rot = 19, .mask0 = 0x8E6E8F9A, .mask1 = 0x8E258FAE }, pair1Pair(.{ .n = 56 }).?);
    try t.expectEqual(Pair{ .mult = 0xE2C7FC0D, .rot = 19, .mask0 = 0x8F408FA0, .mask1 = 0x8F118FC9 }, pair1Pair(.{ .n = 64 }).?);
    // n38's mask0 is the swapped one on purpose: n34, n36 and n40 carry 0x8F9A8E6E.
    for ([_]u32{ 34, 36, 38, 40 }) |rate_n| try t.expectEqual(
        @as(u32, if (rate_n == 38) 0x8E6E8F9A else 0x8F9A8E6E),
        pair1Pair(.{ .n = rate_n }).?.mask0,
    );
}

// Sashimi's numpy `v2rot_tables` gives these bits.
test "exl3 pair1 pairs pin known codewords across the frozen table" {
    const t = std.testing;
    const Case = struct { n: u32, cw: u16, w: [2]u16 };
    for ([_]Case{
        .{ .n = 24, .cw = 0x1, .w = .{ 0x3C74, 0xBDAA } },
        .{ .n = 24, .cw = 0x1234, .w = .{ 0x3A7C, 0xB8CB } },
        .{ .n = 32, .cw = 0x0, .w = .{ 0x0000, 0x0000 } },
        .{ .n = 32, .cw = 0x1, .w = .{ 0xB440, 0xB804 } },
        .{ .n = 32, .cw = 0x1234, .w = .{ 0x3822, 0xB086 } },
        .{ .n = 32, .cw = 0xFFFF, .w = .{ 0xB19E, 0x3DA0 } },
        .{ .n = 38, .cw = 0x1, .w = .{ 0x3FA4, 0x3610 } },
        .{ .n = 38, .cw = 0x1234, .w = .{ 0x3A99, 0xB898 } },
        .{ .n = 40, .cw = 0x1, .w = .{ 0x3FA6, 0x3610 } },
        .{ .n = 40, .cw = 0x1234, .w = .{ 0x3A6D, 0xB898 } },
        .{ .n = 48, .cw = 0x1, .w = .{ 0xB5B2, 0xB7AF } },
        .{ .n = 48, .cw = 0x15, .w = .{ 0x37C6, 0xA9D0 } },
        .{ .n = 48, .cw = 0x8000, .w = .{ 0xA6E0, 0xB3EE } },
        .{ .n = 56, .cw = 0x1, .w = .{ 0xBF92, 0xB91E } },
        .{ .n = 56, .cw = 0x1234, .w = .{ 0xBCF0, 0xBAD6 } },
        .{ .n = 58, .cw = 0x1, .w = .{ 0xBC90, 0x3608 } },
        .{ .n = 58, .cw = 0x1234, .w = .{ 0x3CB0, 0xB102 } },
        .{ .n = 64, .cw = 0x7, .w = .{ 0xAA00, 0xBA80 } },
        .{ .n = 64, .cw = 0x15, .w = .{ 0xC010, 0x34F7 } },
        .{ .n = 64, .cw = 0xFFFF, .w = .{ 0x3B10, 0x3C0C } },
    }) |c| try t.expectEqual(c.w, decodePair(c.cw, pair1Pair(.{ .n = c.n }).?));
}

test "exl3 pair1 tiles decode as sashimi's numpy reference does at every even rate" {
    const t = std.testing;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const map = try parseSafetensors(arena.allocator(), fixtures.pair1_tiles);
    var n: u32 = 24;
    while (n <= 64) : (n += 2) {
        var name: [32]u8 = undefined;
        const packed_words = asU16(map.get(try std.fmt.bufPrint(&name, "trellis_n{d}", .{n})).?);
        const want = asU16(map.get(try std.fmt.bufPrint(&name, "decoded_n{d}", .{n})).?);
        try t.expectEqual(packed_words.len / n, want.len / TILE_VALUES);
        for (0..packed_words.len / n) |tile| {
            var got: [TILE_VALUES]u16 = undefined;
            decodeTile(packed_words[tile * n ..][0..n], .{ .n = n }, .{ .codebook = .pair1 }, &got);
            try t.expectEqualSlices(u16, want[tile * TILE_VALUES ..][0..TILE_VALUES], &got);
            try t.expectEqual(@as(?usize, null), firstPair1TileMismatch(packed_words[tile * n ..][0..n], .{ .n = n }, &got));
        }
    }
}

test "exl3 pair1's host truth hooks find the first codeword or weight a decode got wrong" {
    const t = std.testing;
    const rate: Rate = .{ .n = 36 };
    const p = pair1Pair(rate).?;
    const pairs = try t.allocator.alloc(u32, 1 << 16);
    defer t.allocator.free(pairs);
    for (pairs, 0..) |*v, cw| {
        const w = decodePair(@intCast(cw), p);
        v.* = @as(u32, w[0]) | (@as(u32, w[1]) << 16);
    }
    try t.expectEqual(@as(?usize, null), firstPair1PairMismatch(rate, pairs));
    pairs[0x1234] ^= 1 << 16;
    try t.expectEqual(@as(?usize, 0x1234), firstPair1PairMismatch(rate, pairs));
    try t.expectEqual(@as(?usize, 0), firstPair1PairMismatch(.{ .n = 66 }, pairs));
    var words: [36]u16 = undefined;
    for (&words, 0..) |*w, i| w.* = @truncate(i *% 0x9E37 +% 11);
    var got: [TILE_VALUES]u16 = undefined;
    decodeTile(&words, rate, .{ .codebook = .pair1 }, &got);
    got[77] ^= 0x8000;
    try t.expectEqual(@as(?usize, 77), firstPair1TileMismatch(&words, rate, &got));
}

test "exl3 alpha decodes every codeword exactly, to zero or a normal half" {
    const t = std.testing;
    var subnormal_halves: usize = 0;
    for (0..65536) |cw| {
        const pair = (@as(u32, @intCast(cw)) *% ALPHA.mult) & ALPHA.mask;
        for ([_]u16{ @truncate(pair), @truncate(pair >> 16) }) |h| {
            if (h & 0x7C00 == 0 and h & 0x03FF != 0) subnormal_halves += 1;
        }
        const exact = (@as(f64, f16BitsToF32(@truncate(pair))) + @as(f64, f16BitsToF32(@truncate(pair >> 16)))) * 4096.0;
        const got = f16BitsToF32(decodeCodeword(@intCast(cw), .alpha));
        // No rounding anywhere, so every arithmetic order lands on the same half.
        try t.expectEqual(exact, @as(f64, got));
        try t.expect(got == 0 or @abs(got) >= std.math.floatMin(f16));
    }
    try t.expect(subnormal_halves > 0);
}

test "exl3 MUL1 codebook maps a zero codeword to the finite half" {
    const t = std.testing;
    const bits = decodeMul1(0);
    const mixed: u32 = 0;
    var byte_sum: u32 = 0x6400;
    const b = std.mem.toBytes(mixed);
    for (b) |x| byte_sum += x;
    const h = f16BitsToF32(@truncate(byte_sum));
    const inverse = f16BitsToF32(0x1EEE);
    const bias = f16BitsToF32(0xC931);
    const want = f32ToF16Bits(@mulAdd(f32, h, inverse, bias));
    try t.expectEqual(want, bits);
}

test "exl3 MCG codebook maps a zero codeword to the finite half pair" {
    const t = std.testing;
    const bits = decodeMcg(0);
    const mixed: u32 = 0;
    const pair: u32 = 0x3B603B60 ^ (mixed & 0x8FFF8FFF);
    const lo = f16BitsToF32(@truncate(pair));
    const hi = f16BitsToF32(@truncate(pair >> 16));
    const want = f32ToF16Bits(lo + hi);
    try t.expectEqual(want, bits);
}

test "exl3 K4 packed fixture decodes to the library inner and public f16" {
    const t = std.testing;
    try t.expect(fixture_bytes.len > 8);
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    var tensors = try parseSafetensors(alloc, fixture_bytes);
    defer tensors.deinit();
    const trellis = tensors.get("trellis") orelse return error.MissingTrellis;
    const suh = tensors.get("suh") orelse return error.MissingSuh;
    const svh = tensors.get("svh") orelse return error.MissingSvh;
    const inner = tensors.get("inner") orelse return error.MissingInner;
    const public = tensors.get("public") orelse return error.MissingPublic;
    try t.expectEqual(@as(usize, 3), trellis.shape.len);
    try t.expectEqual(@as(usize, 8), trellis.shape[0]);
    try t.expectEqual(@as(usize, 8), trellis.shape[1]);
    try t.expectEqual(@as(usize, 64), trellis.shape[2]);
    const in_features: usize = 128;
    const out_features: usize = 128;
    const got_inner = try alloc.alloc(u16, in_features * out_features);
    reconstructInner(asU16(trellis), in_features, out_features, Rate.fromK(K4), .mul1, got_inner);
    try t.expectEqualSlices(u16, asU16(inner), got_inner);
    const got_public = try alloc.alloc(u16, in_features * out_features);
    try reconstructPublic(alloc, asU16(trellis), asU16(suh), asU16(svh), in_features, out_features, Rate.fromK(K4), .mul1, got_public);
    try t.expectEqualSlices(u16, asU16(public), got_public);

    var x: [128]f32 = undefined;
    var prng = std.Random.DefaultPrng.init(7);
    const rnd = prng.random();
    for (&x) |*v| v.* = rnd.float(f32) * 2 - 1;
    const transformed = try alloc.alloc(f32, 128);
    const inner_y = try alloc.alloc(f32, 128);
    const y = try alloc.alloc(f32, 128);
    project(&x, asU16(trellis), asU16(suh), asU16(svh), 128, 128, Rate.fromK(K4), .mul1, transformed, inner_y, y);
    const dense = try alloc.alloc(f32, 128);
    @memset(dense, 0);
    const pub_w = asU16(public);
    for (0..128) |o| {
        var acc: f32 = 0;
        for (0..128) |i| acc += x[i] * f16BitsToF32(pub_w[i * 128 + o]);
        dense[o] = acc;
    }
    var ss: f64 = 0;
    var ref: f64 = 0;
    for (y, dense) |g, d| {
        const diff = g - d;
        ss += @as(f64, diff) * @as(f64, diff);
        ref += @as(f64, d) * @as(f64, d);
    }
    const rel = @sqrt(ss / @max(ref, 1e-20));
    try t.expect(rel < 0.02);
}

const fixture_k3_bytes = fixtures.k3;
const fixture_k2_bytes = fixtures.k2;

fn decodePackedFixture(
    alloc: std.mem.Allocator,
    raw: []const u8,
    rate: Rate,
    dec: Decode,
) !void {
    const t = std.testing;
    var tensors = try parseSafetensors(alloc, raw);
    defer tensors.deinit();
    const trellis = tensors.get("trellis") orelse return error.MissingTrellis;
    const suh = tensors.get("suh") orelse return error.MissingSuh;
    const svh = tensors.get("svh") orelse return error.MissingSvh;
    const inner = tensors.get("inner") orelse return error.MissingInner;
    const public = tensors.get("public") orelse return error.MissingPublic;
    try t.expectEqual(@as(usize, 3), trellis.shape.len);
    try t.expectEqual(@as(usize, 8), trellis.shape[0]);
    try t.expectEqual(@as(usize, 8), trellis.shape[1]);
    try t.expectEqual(rate.halfwords(), trellis.shape[2]);
    const in_features: usize = 128;
    const out_features: usize = 128;
    const got_inner = try alloc.alloc(u16, in_features * out_features);
    reconstructInner(asU16(trellis), in_features, out_features, rate, dec, got_inner);
    try t.expectEqualSlices(u16, asU16(inner), got_inner);
    const got_public = try alloc.alloc(u16, in_features * out_features);
    try reconstructPublic(alloc, asU16(trellis), asU16(suh), asU16(svh), in_features, out_features, rate, dec, got_public);
    try t.expectEqualSlices(u16, asU16(public), got_public);
}

test "exl3 K3 packed fixture decodes to the library inner and public f16" {
    const t = std.testing;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    try decodePackedFixture(arena.allocator(), fixture_k3_bytes, Rate.fromK(3), .mul1);
}

test "exl3 K2 packed fixture decodes to the library inner and public f16" {
    const t = std.testing;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    try decodePackedFixture(arena.allocator(), fixture_k2_bytes, Rate.fromK(2), .mul1);
}

const fixture_k2p5_mcg_bytes = fixtures.k2p5_mcg;
const fixture_k3_mcg_bytes = fixtures.k3_mcg;

test "exl3 K2.5 MCG packed fixture decodes to the library inner and public f16" {
    const t = std.testing;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    try decodePackedFixture(arena.allocator(), fixture_k2p5_mcg_bytes, .{ .n = 40 }, .mcg);
}

test "exl3 K3 MCG packed fixture decodes to the library inner and public f16" {
    const t = std.testing;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    try decodePackedFixture(arena.allocator(), fixture_k3_mcg_bytes, .{ .n = 48 }, .mcg);
}

test "exl3 K2.5 MCG w12 packed fixture decodes to the library inner and public f16" {
    const t = std.testing;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const dec: Decode = .{ .codebook = .mcg, .window = .w12 };
    try decodePackedFixture(alloc, fixtures.k2p5_mcg_w12, .{ .n = 40 }, dec);

    // The window is a decode parameter, not a preference: the same bitstream
    // read at w16 is a different weight matrix, so the fixture certifies w12
    // rather than the decoder's arithmetic alone.
    var tensors = try parseSafetensors(alloc, fixtures.k2p5_mcg_w12);
    defer tensors.deinit();
    const trellis = tensors.get("trellis") orelse return error.MissingTrellis;
    const inner = tensors.get("inner") orelse return error.MissingInner;
    const wide = try alloc.alloc(u16, 128 * 128);
    reconstructInner(asU16(trellis), 128, 128, .{ .n = 40 }, .mcg, wide);
    try t.expect(!std.mem.eql(u16, asU16(inner), wide));
}

test "exl3 every supported codeword window has its own kernel slot" {
    const t = std.testing;
    try t.expect(Window.fromBits(7) == null);
    try t.expect(Window.fromBits(17) == null);
    try t.expectEqual(@as(usize, 0), Window.w16.index());
    var seen: [Window.count]bool = @splat(false);
    for ([_]i64{ 8, 9, 10, 11, 12, 13, 14, 15, 16, 18 }) |w| {
        const win = Window.fromBits(w) orelse return error.TestUnexpectedResult;
        try t.expectEqual(@as(u8, @intCast(w)), win.bits());
        try t.expectEqualStrings(win.text(), win.resumeText());
        try t.expect(!seen[win.index()]);
        seen[win.index()] = true;
    }
    try t.expectEqualStrings("16+18@n48", Window.w16_18.resumeText());
    seen[Window.w16_18.index()] = true;
    for (seen) |s| try t.expect(s);
}

test "exl3 the reference decode narrows the codeword window at w8 and w10" {
    const t = std.testing;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var tensors = try parseSafetensors(arena.allocator(), fixtures.k2p5_mcg);
    defer tensors.deinit();
    const rate: Rate = .{ .n = 40 };
    const tile = asU16(tensors.get("trellis") orelse return error.MissingTrellis)[0..rate.halfwords()];
    var codewords: [TILE_VALUES]u16 = undefined;
    unpackTile(tile, rate, &codewords);
    var perm: [TILE_VALUES]usize = undefined;
    tensorCorePerm(&perm);
    var wide: [TILE_VALUES]u16 = undefined;
    decodeTile(tile, rate, .mcg, &wide);
    for ([_]Window{ .w8, .w10 }) |win| {
        var got: [TILE_VALUES]u16 = undefined;
        decodeTile(tile, rate, .{ .codebook = .mcg, .window = win }, &got);
        var want: [TILE_VALUES]u16 = undefined;
        for (codewords, 0..) |cw, i| want[perm[i]] = decodeCodeword(cw & win.scalarMask(), .mcg);
        try t.expectEqualSlices(u16, &want, &got);
        // The narrowed window is a different weight matrix, not a rounding of
        // the wide one: a pack read at the wrong width decodes to noise.
        try t.expect(!std.mem.eql(u16, &wide, &got));
    }
}

test "exl3 Sushi CPU rates admit every even halfword count from 16 through 128" {
    for (0..145) |n| {
        const got = kFromPackedDim(n);
        if (n >= 16 and n <= 128 and n % 2 == 0) {
            try std.testing.expect(got != null);
            try std.testing.expectEqual(@as(u32, @intCast(n)), got.?.n);
        } else try std.testing.expect(got == null);
    }
}

test "exl3 Sushi CPU scalar tiles match independent circular bit extraction" {
    var prng = std.Random.DefaultPrng.init(0x51555348);
    var words: [128]u16 = undefined;
    var perm: [256]usize = undefined;
    tensorCorePerm(&perm);
    for (8..65) |half| {
        const n = half * 2;
        const rate: Rate = .{ .n = @intCast(n) };
        for (0..16) |_| {
            for (words[0..n]) |*w| w.* = prng.random().int(u16);
            var want: [256]u16 = undefined;
            for (&want, 0..) |*cw, slot| {
                cw.* = 0;
                for (0..16) |bit| {
                    const at = ((slot + 1) * n / 16 + 16 * n - 16 + bit) % (16 * n);
                    const v = (words[2 * (at / 32) + (1 - (at % 32) / 16)] >> @as(u4, @intCast(15 - at % 16))) & 1;
                    cw.* = (cw.* << 1) | v;
                }
            }
            var got: [256]u16 = undefined;
            unpackTile(words[0..n], rate, &got);
            try std.testing.expectEqualSlices(u16, &want, &got);
            for (std.enums.values(Codebook)) |cb| {
                for (8..17) |bits| {
                    const window = Window.fromBits(@intCast(bits)).?;
                    const pair = cb.pair(rate);
                    if (cb == .pair1 and pair == null) continue;
                    const dec = Decode.tabled(cb, window);
                    const hm = dec.hashMask(rate);
                    if (cb.tabledHashMask() and hm == null) continue;
                    decodeTile(words[0..n], rate, dec, &got);
                    for (want, 0..) |cw, slot| {
                        const value = if (pair) |p| decodePair(want[slot | 1] & window.mask(), p)[slot & 1] else if (cb.tabledHashMask()) decodeHashMask(cw & window.scalarMask(), hm.?) else decodeCodeword(cw & window.scalarMask(), cb);
                        try std.testing.expectEqual(value, got[perm[slot]]);
                    }
                }
            }
        }
    }
}

test "hadamard128 and the column pass give the bytes of the plain row-by-row sum" {
    const t = std.testing;
    var prng = std.Random.DefaultPrng.init(7);
    const rnd = prng.random();
    const cols = 48;
    var w: [HAD_DIM * cols]f32 = undefined;
    for (&w) |*v| v.* = rnd.floatNorm(f32) * 3;
    var want = w;
    for (0..cols) |c| {
        var vec: [HAD_DIM]f32 = undefined;
        for (0..HAD_DIM) |r| vec[r] = want[r * cols + c];
        var out: [HAD_DIM]f32 = undefined;
        for (0..HAD_DIM) |r| {
            var acc: f32 = 0;
            for (0..HAD_DIM) |k| acc += hadamardEntry(r, k) * vec[k];
            out[r] = acc;
        }
        for (0..HAD_DIM) |r| want[r * cols + c] = out[r];
    }
    var tmp: [HAD_DIM * cols]f32 = undefined;
    var got = w;
    hadamardColumns(&got, 0, cols, &tmp);
    try t.expectEqualSlices(u32, std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(&want)), std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(&got)));
    var row: [HAD_DIM]f32 = w[0..HAD_DIM].*;
    hadamard128(&row);
    for (0..HAD_DIM) |r| {
        var acc: f32 = 0;
        for (0..HAD_DIM) |k| acc += hadamardEntry(r, k) * w[k];
        try t.expectEqual(@as(u32, @bitCast(acc)), @as(u32, @bitCast(row[r])));
    }
}

test "exl3 maxAbsWeight and int8WeightScale bound every active codebook and rate with zero clipping" {
    const t = std.testing;
    try t.expectApproxEqAbs(@as(f32, 3.94921875), maxAbsWeight(.mcg, .{ .n = 48 }).?, 1e-6);
    try t.expectApproxEqAbs(@as(f32, 3.90625), maxAbsWeight(.{ .codebook = .alpha }, .{ .n = 48 }).?, 1e-6);
    try t.expectApproxEqAbs(@as(f32, 3.453125), maxAbsWeight(.mul1, .{ .n = 48 }).?, 1e-6);
    try t.expectApproxEqAbs(@as(f32, 3.9296875), maxAbsWeight(Decode.tabled(.std1, .w16), .{ .n = 48 }).?, 1e-6);
    try t.expectApproxEqAbs(@as(f32, 2.734375), maxAbsWeight(.{ .codebook = .pair1 }, .{ .n = 24 }).?, 1e-6);
    try t.expectApproxEqAbs(@as(f32, 3.71875), maxAbsWeight(.{ .codebook = .pair1 }, .{ .n = 64 }).?, 1e-6);
    const spec1_w15 = Decode.tabled(.spec1, .w15);
    try t.expectApproxEqAbs(@as(f32, 3.98046875), maxAbsWeight(spec1_w15, .{ .n = 96 }).?, 1e-6);
    for ([_]Decode{ .mcg, .{ .codebook = .alpha }, .mul1, Decode.tabled(.std1, .w15), spec1_w15, .{ .codebook = .pair1 } }) |dec| {
        var n: u32 = Rate.min_n;
        while (n <= Rate.max_n) : (n += 2) {
            const rate: Rate = .{ .n = n };
            const mx = maxAbsWeight(dec, rate) orelse continue;
            try t.expect(mx > 0 and mx <= 4.0);
            const sc = int8WeightScale(dec, rate).?;
            const inv_f16: f32 = f16BitsToF32(sc.inv_sw_h_bits);
            try t.expect(mx * inv_f16 < 127.5);
            try t.expectApproxEqAbs(@as(f32, 1.0), inv_f16 * sc.sw_f32, 1e-6);
        }
    }
}

test "exl3 the eight-lane column Hadamard equals hadamard128 bit for bit" {
    const t = std.testing;
    var prng = std.Random.DefaultPrng.init(111);
    const r = prng.random();
    const cases = [_]usize{ 1, 2, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 127, 128, 129, 255, 256 };
    for (cases) |out| {
        const want = try t.allocator.alloc(f32, HAD_DIM * out);
        defer t.allocator.free(want);
        const got = try t.allocator.alloc(f32, HAD_DIM * out);
        defer t.allocator.free(got);
        for (want) |*v| v.* = r.floatNorm(f32);
        @memcpy(got, want);
        var col: [HAD_DIM]f32 = undefined;
        var j: usize = 0;
        while (j < out) : (j += 1) {
            for (&col, 0..) |*v, i| v.* = want[i * out + j];
            hadamard128(&col);
            for (col, 0..) |v, i| want[i * out + j] = v;
        }
        j = 0;
        while (j + had_lanes8 <= out) : (j += had_lanes8) {
            var cols8: [HAD_DIM]HadVec8 = undefined;
            for (0..HAD_DIM) |i| cols8[i] = got[i * out + j ..][0..had_lanes8].*;
            hadamard128Cols8(&cols8);
            for (0..HAD_DIM) |i| got[i * out + j ..][0..had_lanes8].* = cols8[i];
        }
        while (j < out) : (j += 1) {
            for (&col, 0..) |*v, i| v.* = got[i * out + j];
            hadamard128(&col);
            for (col, 0..) |v, i| got[i * out + j] = v;
        }
        for (want, got) |x, y| try t.expectEqual(@as(u32, @bitCast(x)), @as(u32, @bitCast(y)));
    }
}

test "exl3 the eight-lane column Hadamard keeps NaN, Inf, subnormals and signed zeros" {
    const t = std.testing;
    const out = 33;
    const want = try t.allocator.alloc(f32, HAD_DIM * out);
    defer t.allocator.free(want);
    const got = try t.allocator.alloc(f32, HAD_DIM * out);
    defer t.allocator.free(got);
    const specials = [_]f32{
        0.0,               -0.0,               std.math.floatMin(f32), std.math.floatTrueMin(f32),
        1e-38,             -1e-38,             std.math.floatMax(f32), -std.math.floatMax(f32),
        std.math.inf(f32), -std.math.inf(f32), std.math.nan(f32),      1.0,
        -1.0,              0.5,                -0.5,                   3.0,
    };
    for (want, 0..) |*v, i| v.* = specials[i % specials.len];
    @memcpy(got, want);
    var col: [HAD_DIM]f32 = undefined;
    var j: usize = 0;
    while (j < out) : (j += 1) {
        for (&col, 0..) |*v, i| v.* = want[i * out + j];
        hadamard128(&col);
        for (col, 0..) |v, i| want[i * out + j] = v;
    }
    j = 0;
    while (j + had_lanes8 <= out) : (j += had_lanes8) {
        var cols8: [HAD_DIM]HadVec8 = undefined;
        for (0..HAD_DIM) |i| cols8[i] = got[i * out + j ..][0..had_lanes8].*;
        hadamard128Cols8(&cols8);
        for (0..HAD_DIM) |i| got[i * out + j ..][0..had_lanes8].* = cols8[i];
    }
    while (j < out) : (j += 1) {
        for (&col, 0..) |*v, i| v.* = got[i * out + j];
        hadamard128(&col);
        for (col, 0..) |v, i| got[i * out + j] = v;
    }
    for (want, got) |x, y| {
        if (std.math.isNan(x) and std.math.isNan(y)) continue;
        try t.expectEqual(@as(u32, @bitCast(x)), @as(u32, @bitCast(y)));
    }
}

test "exl3: vectorized codeword decoders, f16 slice casts, decodeTile, and innerGemv match scalar bit for bit" {
    const t = std.testing;

    // 1. Exhaustive 65,536-codeword parity for all 8-lane decoders.
    const hm_std1 = Decode.tabled(.std1, .w15).hashMask(.{ .n = 48 }).?;
    const hm_spec1 = Decode.tabled(.spec1, .w16).hashMask(.{ .n = 40 }).?;
    const pair_rot3 = pair1Pair(.{ .n = 32 }).?;
    const pair_rot19 = pair1Pair(.{ .n = 48 }).?;
    const pair_rot0: Pair = .{ .mult = pair_rot3.mult, .rot = 0, .mask0 = pair_rot3.mask0, .mask1 = pair_rot3.mask1, .scale = pair_rot3.scale };
    const iota8: DecU16x8 = std.simd.iota(u16, 8);
    var cw: u32 = 0;
    while (cw < 65536) : (cw += 8) {
        const cws = @as(DecU16x8, @splat(@intCast(cw))) + iota8;
        const g_mcg = decodeMcg8(cws);
        const g_mul1 = decodeMul1_8(cws);
        const g_alpha = decodeHashMask8(cws, ALPHA);
        const g_std1 = decodeHashMask8(cws, hm_std1);
        const g_spec1 = decodeHashMask8(cws, hm_spec1);
        const g_p3 = decodePair8(cws, pair_rot3);
        const g_p19 = decodePair8(cws, pair_rot19);
        const g_p0 = decodePair8(cws, pair_rot0);
        inline for (0..8) |lane| {
            const c: u16 = @intCast(cw + lane);
            try t.expectEqual(decodeMcg(c), g_mcg[lane]);
            try t.expectEqual(decodeMul1(c), g_mul1[lane]);
            try t.expectEqual(decodeHashMask(c, ALPHA), g_alpha[lane]);
            try t.expectEqual(decodeHashMask(c, hm_std1), g_std1[lane]);
            try t.expectEqual(decodeHashMask(c, hm_spec1), g_spec1[lane]);
            const p3 = decodePair(c, pair_rot3);
            try t.expectEqual(p3[0], g_p3[0][lane]);
            try t.expectEqual(p3[1], g_p3[1][lane]);
            const p19 = decodePair(c, pair_rot19);
            try t.expectEqual(p19[0], g_p19[0][lane]);
            try t.expectEqual(p19[1], g_p19[1][lane]);
            const p0 = decodePair(c, pair_rot0);
            try t.expectEqual(p0[0], g_p0[0][lane]);
            try t.expectEqual(p0[1], g_p0[1][lane]);
        }
    }

    // 2. f16BitsSliceToF32 and f32SliceToF16Bits across empty, sub-vector, exact, odd tails, and specials.
    const f16_specials = [_]u16{
        0x0000, 0x8000, // +0, -0
        0x0001, 0x8001, // min subnormal
        0x03FF, 0x83FF, // max subnormal
        0x0400, 0x8400, // min normal
        0x3C00, 0xBC00, // +1, -1
        0x7BFF, 0xFBFF, // max finite
        0x7C00, 0xFC00, // +inf, -inf
        0x7E00, 0xFE01, // NaN
    };
    const f32_specials = [_]f32{
        0.0,               -0.0,               1e-8,              -1e-8,
        6.0e-5,            -6.0e-5,            1.0,               -1.0,
        65504.0,           -65504.0,           1e10,              -1e10,
        std.math.inf(f32), -std.math.inf(f32), std.math.nan(f32), 0.33333334,
    };
    var prng = std.Random.DefaultPrng.init(0xE13_51AD);
    const rnd = prng.random();
    for ([_]usize{ 0, 1, 2, 3, 7, 8, 9, 15, 16, 17, 33 }) |len| {
        const h_in = try t.allocator.alloc(u16, len);
        defer t.allocator.free(h_in);
        const f_got = try t.allocator.alloc(f32, len);
        defer t.allocator.free(f_got);
        const f_in = try t.allocator.alloc(f32, len);
        defer t.allocator.free(f_in);
        const h_got = try t.allocator.alloc(u16, len);
        defer t.allocator.free(h_got);
        for (0..len) |i| {
            h_in[i] = if (i < f16_specials.len) f16_specials[i] else rnd.int(u16);
            f_in[i] = if (i < f32_specials.len) f32_specials[i] else rnd.floatNorm(f32) * 100.0;
        }
        f16BitsSliceToF32(h_in, f_got);
        for (h_in, f_got) |bits, got| {
            const want = f16BitsToF32(bits);
            if (std.math.isNan(want)) {
                try t.expect(std.math.isNan(got));
            } else {
                try t.expectEqual(@as(u32, @bitCast(want)), @as(u32, @bitCast(got)));
            }
        }
        f32SliceToF16Bits(f_in, h_got);
        for (f_in, h_got) |val, got| {
            const want = f32ToF16Bits(val);
            if (std.math.isNan(val)) {
                try t.expect(std.math.isNan(f16BitsToF32(got)));
            } else {
                try t.expectEqual(want, got);
            }
        }
    }

    // 3. decodeTile and innerGemv vs scalar reference across codebooks and windows.
    var perm: [TILE_VALUES]usize = undefined;
    tensorCorePerm(&perm);
    const dec_cases = [_]struct { rate: Rate, dec: Decode }{
        .{ .rate = .{ .n = 48 }, .dec = .mcg },
        .{ .rate = .{ .n = 48 }, .dec = .mul1 },
        .{ .rate = .{ .n = 40 }, .dec = .{ .codebook = .alpha, .window = .w12 } },
        .{ .rate = .{ .n = 48 }, .dec = Decode.tabled(.std1, .w15) },
        .{ .rate = .{ .n = 40 }, .dec = Decode.tabled(.spec1, .w16) },
        .{ .rate = .{ .n = 32 }, .dec = .{ .codebook = .pair1 } },
        .{ .rate = .{ .n = 48 }, .dec = .{ .codebook = .pair1 } },
    };
    for (dec_cases) |c| {
        const in_f: usize = 32;
        const out_f: usize = 32;
        const n_tiles = (in_f / TILE) * (out_f / TILE);
        const trellis = try t.allocator.alloc(u16, n_tiles * c.rate.halfwords());
        defer t.allocator.free(trellis);
        for (trellis) |*w| w.* = rnd.int(u16);

        // Tile-level parity against scalar unpackTile + decode.
        for (0..n_tiles) |ti| {
            const slice = trellis[ti * c.rate.halfwords() ..][0..c.rate.halfwords()];
            var got_tile: [TILE_VALUES]u16 = undefined;
            decodeTile(slice, c.rate, c.dec, &got_tile);
            var codewords: [TILE_VALUES]u16 = undefined;
            unpackTile(slice, c.rate, &codewords);
            var want_tile: [TILE_VALUES]u16 = undefined;
            const mask = c.dec.window.scalarMask();
            if (c.dec.codebook.pair(c.rate)) |p| {
                for (0..TILE_VALUES / 2) |j| {
                    const w = decodePair(codewords[2 * j + 1] & mask, p);
                    want_tile[perm[2 * j]] = w[0];
                    want_tile[perm[2 * j + 1]] = w[1];
                }
            } else if (c.dec.hashMask(c.rate)) |hm| {
                for (codewords, 0..) |cw_v, i| want_tile[perm[i]] = decodeHashMask(cw_v & mask, hm);
            } else {
                for (codewords, 0..) |cw_v, i| want_tile[perm[i]] = decodeCodeword(cw_v & mask, c.dec.codebook);
            }
            try t.expectEqualSlices(u16, &want_tile, &got_tile);
        }

        // innerGemv parity against scalar accumulation.
        var x: [in_f]f32 = undefined;
        for (&x) |*v| v.* = rnd.floatNorm(f32);
        var got_y: [out_f]f32 = undefined;
        innerGemv(trellis, &x, in_f, out_f, c.rate, c.dec, &got_y);
        var want_y: [out_f]f32 = @splat(0);
        for (0..in_f / TILE) |tk| {
            for (0..out_f / TILE) |tn| {
                const off = (tk * (out_f / TILE) + tn) * c.rate.halfwords();
                var tile_w: [TILE_VALUES]u16 = undefined;
                decodeTile(trellis[off..][0..c.rate.halfwords()], c.rate, c.dec, &tile_w);
                for (0..TILE) |r| {
                    const xv = x[tk * TILE + r];
                    for (0..TILE) |col| {
                        want_y[tn * TILE + col] += xv * f16BitsToF32(tile_w[r * TILE + col]);
                    }
                }
            }
        }
        for (&want_y) |*v| v.* = f16BitsToF32(f32ToF16Bits(v.*));
        for (want_y, got_y) |w_v, g_v| try t.expectEqual(@as(u32, @bitCast(w_v)), @as(u32, @bitCast(g_v)));
    }
}

test "exl3 Rate.in rejects odd and out-of-range rates and O(1) PAIR1 int8WeightScale matches certified ceilings" {
    const t = std.testing;
    // Regression for odd/out-of-range rates in `Rate.in` (cf. `proof/spec1/HashMaskTable.lean`: `bug_rate_in_accepts_odd_rate_17`).
    const spec1_rates = codebook_tables.lookup("spec1-w15").?.rates();
    for ([_]u32{ 17, 19, 49, 127, 256, 258, std.math.maxInt(u32) }) |bad_n| {
        try t.expect(!(Rate{ .n = bad_n }).in(spec1_rates));
        try t.expect(!(Rate{ .n = bad_n }).in(null));
    }
    try t.expect((Rate{ .n = 16 }).in(spec1_rates));
    try t.expect((Rate{ .n = 128 }).in(spec1_rates));

    // O(1) PAIR1 `int8WeightScale` transcription anchors across all 6 distinct mask groups
    // (universally proved bit-exact in `proof/pair1/Pair1SWAR.lean`: `pair1_ceiling_tightness_witnesses`).
    const anchors = [_]struct { n: u32, want_inv: u16, want_w18_mx: ?f32 }{
        .{ .n = 24, .want_inv = 0x51CE, .want_w18_mx = null },
        .{ .n = 32, .want_inv = 0x51D1, .want_w18_mx = null },
        .{ .n = 34, .want_inv = 0x507E, .want_w18_mx = null },
        .{ .n = 48, .want_inv = 0x507E, .want_w18_mx = 3.53515625 },
        .{ .n = 56, .want_inv = 0x5087, .want_w18_mx = 3.5078125 },
        .{ .n = 58, .want_inv = 0x5034, .want_w18_mx = 3.775390625 },
        .{ .n = 64, .want_inv = 0x5045, .want_w18_mx = 3.71875 },
    };
    for (anchors) |a| {
        const rate: Rate = .{ .n = a.n };
        const sc16 = int8WeightScale(.{ .codebook = .pair1, .window = .w16 }, rate).?;
        const sc_mix = int8WeightScale(.{ .codebook = .pair1, .window = .w16_18 }, rate).?;
        try t.expectEqual(a.want_inv, sc16.inv_sw_h_bits);
        try t.expectEqual(a.want_inv, sc_mix.inv_sw_h_bits);
        const mx16 = maxAbsWeight(.{ .codebook = .pair1, .window = .w16 }, rate).?;
        const scan_inv: u16 = @bitCast(@as(f16, @floatCast(@as(f64, 127.0) / @as(f64, mx16))));
        try t.expectEqual(scan_inv, sc16.inv_sw_h_bits);
        if (a.want_w18_mx) |want_mx| {
            const sc18 = int8WeightScale(.{ .codebook = .pair1, .window = .w18 }, rate).?;
            try t.expectEqual(a.want_inv, sc18.inv_sw_h_bits);
            try t.expectEqual(want_mx, maxAbsWeight(.{ .codebook = .pair1, .window = .w18 }, rate).?);
        } else {
            try t.expectEqual(@as(?Int8WeightScale, null), int8WeightScale(.{ .codebook = .pair1, .window = .w18 }, rate));
        }
    }
    try t.expectEqual(@as(?Int8WeightScale, null), int8WeightScale(.{ .codebook = .pair1, .window = .w18 }, .{ .n = 42 }));
}

test "exl3 nax-i8 proof guards: degenerate all-zero inv_sw_h finite cap, 4-col tail guard, and BF16 SWAR" {
    const t = std.testing;
    const src_i8 = @import("kernels_source_i8.zig");
    const max_f16_bits: u16 = @bitCast(std.math.floatMax(f16)); // 0x7BFF (65504.0)
    const inf_f16_bits: u16 = @bitCast(std.math.inf(f16)); // 0x7C00

    // Hazard #3 (`proof/nax-i8_report.md`, `proof/nax-i8/FoldedFmaInt8.lean`):
    // Degenerate/all-zero codebooks (mx = 0, 1e-6 floor, or below 127/65520) must clamp inv_sw_h
    // to finite max f16 (0x7BFF) and never overflow to +Inf (0x7C00).
    for ([_]f32{ 0.0, -0.0, 1e-6, 127.0 / 65520.0, -1.0, std.math.nan(f32) }) |bad_mx| {
        const sc = int8WeightScaleFromMaxAbs(bad_mx);
        try t.expectEqual(max_f16_bits, sc.inv_sw_h_bits);
        try t.expect(sc.inv_sw_h_bits != inf_f16_bits);
        try t.expect(std.math.isFinite(sc.sw_f32) and sc.sw_f32 > 0.0);
    }
    // Bit-identical to unguarded binary64->f16 conversion for every certified PAIR1 ceiling.
    for ([_]struct { mx: f32, inv: u16 }{
        .{ .mx = 2.734375, .inv = 0x51CE },
        .{ .mx = 2.728515625, .inv = 0x51D1 },
        .{ .mx = 3.53515625, .inv = 0x507E },
        .{ .mx = 3.5078125, .inv = 0x5087 },
        .{ .mx = 3.775390625, .inv = 0x5034 },
        .{ .mx = 3.71875, .inv = 0x5045 },
    }) |c| {
        const sc = int8WeightScaleFromMaxAbs(c.mx);
        try t.expectEqual(c.inv, sc.inv_sw_h_bits);
    }

    // Hazard #4 (`proof/nax-i8/NaxTileLayout.lean`: `guarded_vector`, `partial_column_hazards`):
    // Vector store helpers guard full 4-column width (never writing cols 65..67 at N=65).
    try t.expect(std.mem.indexOf(u8, src_i8.GEMM_NAX_I8_HEADER, "const uint tail = odim - col0;\n    if (tail >= 4u)") != null);
    try t.expect(std.mem.indexOf(u8, src_i8.GEMM_NAX_I8_SOURCE, "uint(ODIM) - col >= 4u") != null);

    // Wave-1 deferred BF16 2^64 SWAR (`proof/pair1/Pair1SWAR.lean`: `bf16_prescale_swar_exact`):
    // Both vec4 prepare kernels use `(uu + 0x2000u) << 16u` and match legacy bit-for-bit on endpoints.
    try t.expect(std.mem.indexOf(u8, src_i8.TOKEN_PAIR_PREPARE_MULTI_I8_SOURCE, "((uu.x + 0x2000u) << 16u)") != null);
    try t.expect(std.mem.indexOf(u8, src_i8.PREPARE_I8_SOURCE, "((uu.x + 0x2000u) << 16u)") != null);
    try t.expect(std.mem.indexOf(u8, src_i8.TOKEN_PAIR_PREPARE_MULTI_I8_SOURCE, "((a.x + 0x2000u) << 16u)") == null);
    try t.expect(std.mem.indexOf(u8, src_i8.PREPARE_I8_SOURCE, "((a.x + 0x2000u) << 16u)") == null);
    for ([_]u32{ 0x0080, 0x0081, 0x0DFF, 0x8080, 0x8081, 0x8DFF }) |u| {
        const a = u & 0x7FFF;
        const legacy = ((u & 0x8000) << 16) | ((a + 0x2000) << 16);
        const swar = (u + 0x2000) << 16;
        try t.expectEqual(legacy, swar);
    }
}
