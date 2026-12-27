//! Pure std-only EXL3/STQ format descriptor types (`Rate`, `Codebook`, `Window`, `TileOrder`,
//! `Decode`, `Spec`, `HashMask`, `Pair`, and `codebook_tables`). Kept outside `src/exl3/` so
//! `src/model.zig` and host-tier code never import the EXL3 Metal kernel/runtime module.
const std = @import("std");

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
    /// STD1 and SPEC1 require a named table. An omitted PAIR1 table always means the original v1 rows.
    table: ?u8 = null,

    pub fn isPair1V2(self: Decode) bool {
        return self.codebook == .pair1 and self.table == codebook_tables.indexOf("pair1-v2");
    }

    pub fn isPair1W18V3(self: Decode) bool {
        return self.codebook == .pair1 and self.table == codebook_tables.indexOf("pair1-w18-v3");
    }

    /// The original PAIR1 table is implicit in existing kernel names and cache slots.
    pub fn usesTableKey(self: Decode) bool {
        return self.codebook.tabledHashMask() or self.isPair1W18V3();
    }

    /// These rows need table-specific constants and bounded targets. Only the W18
    /// beam and WAVA shortcuts support them. Fast scale still uses the original rows.
    pub fn needsDensePair(self: Decode, rate: Rate) bool {
        return self.isPair1W18V3() or (self.isPair1V2() and !std.meta.eql(self.pairForRate(rate), pair1Pair(rate)));
    }

    pub fn pairForRate(self: Decode, rate: Rate) ?Pair {
        if (self.codebook != .pair1) return null;
        const win = self.window.effectiveForRate(rate);
        if (self.isPair1W18V3()) {
            if (self.window != .w18) return null;
        } else if (win == .w18 and rate.n < 44) return null;
        const tid = self.table orelse return pair1Pair(rate);
        const t = codebook_tables.tableAt(tid, .pair1) orelse return null;
        if (self.isPair1V2() and win != .w18 and (win != .w16 or rate.n >= 48)) return null;
        const r = t.row(rate) orelse return null;
        return .{ .mult = r[0], .rot = @intCast(r[1]), .mask0 = r[2], .mask1 = r[3] };
    }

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
    pub fn requireTable(self: Decode) error{TrellisCodebookTableUnknown}!void {
        if (self.codebook == .pair1) {
            if (self.table) |idx| {
                const table = codebook_tables.tableAt(idx, .pair1) orelse return error.TrellisCodebookTableUnknown;
                if (self.isPair1V2() or !table.admits(self.window)) return error.TrellisCodebookTableUnknown;
            }
            return;
        }
        if (self.codebook.tabledHashMask()) {
            const t = self.table orelse return error.TrellisCodebookTableUnknown;
            if (codebook_tables.tableAt(t, self.codebook) == null) return error.TrellisCodebookTableUnknown;
        }
    }

    /// Unlike v1, W18-v3 can share a rate and window with different constants.
    /// Check both directions so swapping the config cannot reinterpret an older shard.
    pub fn checkShardTable(self: Decode, name: ?[]const u8, digest: ?[]const u8) error{TrellisShardStampMismatch}!void {
        const v3 = &codebook_tables.tables[codebook_tables.indexOf("pair1-w18-v3")];
        const named = std.mem.eql(u8, name orelse "", v3.name);
        const stamped = std.mem.eql(u8, digest orelse "", v3.digest);
        if (named != self.isPair1W18V3() or stamped != self.isPair1W18V3()) return error.TrellisShardStampMismatch;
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

pub const Spec = struct {
    rate: Rate,
    codebook: Codebook,
    window: Window = .w16,
    /// The bank rates the pack's codebook table has a row for (bit n/2); null admits every rate.
    rates: ?u128 = null,
    /// The resolved codebook table named by the pack.
    table: ?u8 = null,
    /// `expert_quant.tile_order`: how the routed experts' trellis tiles lie. A host that reads only the pack order
    /// refuses `pair_major`, whose tensors are named `trellis_pm`.
    tile_order: TileOrder = .pack,
};

pub const codebook_tables = struct {
    pub const k4_lo: u32 = 24;
    pub const k4_count = (64 - k4_lo) / 2 + 1;
    /// The range of the tables from before K8 (n = 24..64), which PAIR1's compiled rows still cover.
    pub const Refusal = error{
        TrellisCodebookTableUnknown,
        TrellisCodebookTableDigestMismatch,
        TrellisCodebookTableWindowMismatch,
        TrellisCodebookTableCodebookMismatch,
        TrellisCodebookTableRateMissing,
        TrellisCodebookTableLegacyConfig,
        TrellisCodebookTableUndecodable,
    };

    pub const Row = [4]u32;

    pub const Table = struct {
        name: []const u8,
        codebook: Codebook,
        window: Window,
        /// First 8 hex digits of sha256 over the canonical text, pinned so a shipped table cannot change.
        digest: []const u8,
        /// How many of a row's constants the codebook uses ((std1 and spec1 2, pair1 4)).
        fields: usize,
        /// The rate of `rows[0]`; row i is rate n_lo + 2i.
        n_lo: u32 = k4_lo,
        rows: []const Row,
        /// Digests of this table's earlier, shorter versions: their rows are this table's at their rates, and a pack
        /// stamped with one is re-stamped by sashimi's migrate tool, not read.
        superseded: []const []const u8 = &.{},

        pub fn row(self: *const Table, rate: Rate) ?Row {
            if (rate.n % 2 != 0 or rate.n < self.n_lo) return null;
            const i = (rate.n - self.n_lo) / 2;
            return if (i < self.rows.len) self.rows[i] else null;
        }

        pub fn rateOf(self: *const Table, i: usize) Rate {
            return .{ .n = self.n_lo + 2 * @as(u32, @intCast(i)) };
        }

        /// The rates this table has a row for, as the bit set `Rate.in` reads (bit n/2).
        pub fn rates(self: *const Table) u128 {
            var set: u128 = 0;
            for (0..self.rows.len) |i| set |= @as(u128, 1) << @intCast(self.rateOf(i).n / 2);
            return set;
        }

        /// Whether a pack at `window` may name this table: STD1 and SPEC1 use 8..16. Only PAIR1 admits 18.
        pub fn admits(self: *const Table, window: Window) bool {
            if (self.codebook == .pair1 and self.window == .w18) return window == .w18;
            if (self.codebook == .pair1) return window == .w16 or window == .w18 or window == .w16_18;
            return window != .w18 and window != .w16_18 and (self.codebook.tabledHashMask() or self.window == window);
        }

        /// PAIR1 kernels use either the original rows or an explicit W18 table keyed by digest.
        pub fn decodable(self: *const Table) bool {
            if (self.codebook.tabledHashMask()) return true;
            if (self.codebook == .pair1 and self.window == .w18) {
                return self.n_lo == 32 and self.rows.len == pair1_w18_v3.len and
                    std.mem.eql(u8, std.mem.sliceAsBytes(self.rows), std.mem.sliceAsBytes(&pair1_w18_v3));
            }
            for (self.rows, 0..) |r, i| {
                const want = compiledRow(self.codebook, self.rateOf(i)) orelse return false;
                if (!std.mem.eql(u32, r[0..self.fields], want[0..self.fields])) return false;
            }
            return true;
        }
    };

    fn compiledRow(codebook: Codebook, rate: Rate) ?Row {
        switch (codebook) {
            .pair1 => {
                const p = pair1Pair(rate) orelse return null;
                return .{ p.mult, p.rot, p.mask0, p.mask1 };
            },
            else => return null,
        }
    }

    fn compiledRows(codebook: Codebook) [k4_count]Row {
        var out: [k4_count]Row = undefined;
        for (&out, 0..) |*r, i| r.* = compiledRow(codebook, .{ .n = k4_lo + 2 * @as(u32, @intCast(i)) }).?;
        return out;
    }

    const Pair2 = struct { u32, u32 };

    /// `pair1-w16-v1` is, by definition, what the kernels have compiled since before the tables existed.
    const shipped = [_]Table{
        .{ .name = "pair1-w16-v1", .codebook = .pair1, .window = .w16, .digest = "c089b4eb", .fields = 4, .rows = &compiledRows(.pair1) },
        .{ .name = "spec1-w15", .codebook = .spec1, .window = .w15, .digest = "37f72431", .fields = 2, .n_lo = 16, .rows = &tabledRows(w15Pairs()), .superseded = &.{"2ac2594d"} },
        .{ .name = "spec1-w16", .codebook = .spec1, .window = .w16, .digest = "a8acacfc", .fields = 2, .n_lo = 16, .rows = &tabledRows(w16Pairs()), .superseded = &.{"753ffa03"} },
        .{ .name = "std1", .codebook = .std1, .window = .w15, .digest = "c5dba171", .fields = 2, .rows = &tabledRows(@as([k4_count]Pair2, @splat(global_pair))) },
    };

    /// The searched set at window 15, n = 16..128 (sashimi's `spec1-w15`, `docs/s1-per-rate/s1-w15.csv`). Its rows
    /// n = 24..64 are the 21-row table it extends (digest `2ac2594d`), so a pack stamped with that digest decodes the same.
    fn w15Pairs() [57]Pair2 {
        return .{
            .{ 0x84d1cf89, 0x8fe08947 },
            .{ 0x84c1cf49, 0x8fe48a47 },
            .{ 0x84d1cfe9, 0x8fe08a47 },
            .{ 0x84d1cfc9, 0x8ff08b67 },
            .{ 0x84c1cf49, 0x8fe08b47 },
            .{ 0x84c1cf99, 0x8fa08b66 },
            .{ 0x862c1d37, 0x8ff28c50 },
            .{ 0x84641fb7, 0x8fa08c40 },
            .{ 0x846c1fa7, 0x8fe08c80 },
            .{ 0x844c1fd7, 0x8ffe8c98 },
            .{ 0x846c1fa7, 0x8ffe8d10 },
            .{ 0x845c1f77, 0x8ffa8e10 },
            .{ 0x843c1fa7, 0x8ffe8e40 },
            .{ 0x843c1fa7, 0x8ffe8e40 },
            .{ 0x842c1fc7, 0x8fff8f00 },
            .{ 0x843c1fb7, 0x8ffe8f10 },
            .{ 0x84181fb5, 0x8fe08f80 },
            .{ 0x84081f75, 0x8ffa8f72 },
            .{ 0x84081f75, 0x8fd68fd0 },
            .{ 0x84241f27, 0x8ffc8fc0 },
            .{ 0x84081f73, 0x8fe08f80 },
            .{ 0x84081f75, 0x8fbe8ff0 },
            .{ 0x3fed4cef, 0x8fe08fe0 },
            .{ 0x3fed4cef, 0x8fc18ff2 },
            .{ 0x3fed4cef, 0x8ff08ff0 },
            .{ 0x3fed4cef, 0x8fe28ff0 },
            .{ 0x3fed4cef, 0x8fe08fe0 },
            .{ 0x80081b7b, 0x8ff08fc8 },
            .{ 0x80081b7b, 0x8ff48fc0 },
            .{ 0x400036cb, 0x8f448fff },
            .{ 0x400036cb, 0x8fe48fff },
            .{ 0x400036cb, 0x8f448ff9 },
            .{ 0x8000387b, 0x8fe08ff7 },
            .{ 0x8000387b, 0x8fc08fee },
            .{ 0x80003779, 0x8fe88ffe },
            .{ 0x80003779, 0x8fc88ffc },
            .{ 0x80003779, 0x8fca8ffc },
            .{ 0x80003779, 0x8fcc8ffe },
            .{ 0x80003879, 0x8ffc8fef },
            .{ 0x50003851, 0x8ff98fff },
            .{ 0xd0003751, 0x8ff98fff },
            .{ 0x50003851, 0x8ff98ff6 },
            .{ 0xd0003931, 0x8ff98fff },
            .{ 0xd0003931, 0x8ff98ffa },
            .{ 0xd0003931, 0x8ff48ffa },
            .{ 0x300031b1, 0x8ffb8ffc },
            .{ 0x300031b1, 0x8ffa8ffe },
            .{ 0x300031b1, 0x8ffb8ffc },
            .{ 0xc00031f1, 0x8ffe8ffa },
            .{ 0x400031f1, 0x8ffe8ffe },
            .{ 0x400031f1, 0x8ffe8ffe },
            .{ 0x40003931, 0x8ffc8ffc },
            .{ 0x40003931, 0x8ffc8ffc },
            .{ 0x40003931, 0x8ff88ffe },
            .{ 0x40003931, 0x8ff88ffc },
            .{ 0x80003811, 0x8ffc8ffc },
            .{ 0x80003811, 0x8ffc8ffc },
        };
    }

    /// The searched set at window 16, n = 16..128 (sashimi's `spec1-w16`, `docs/s1-per-rate/s1-w16-final.csv`). Its rows
    /// n = 24..64 are the 21-row table it extends (digest `753ffa03`), so a pack stamped with that digest decodes the same.
    fn w16Pairs() [57]Pair2 {
        return .{
            .{ 0x84851707, 0x8ffe8ad0 },
            .{ 0x7b7f1635, 0x8ffe8bd0 },
            .{ 0x79a0e3c5, 0x8ffe8ac0 },
            .{ 0x899d2319, 0x8ffe8bd8 },
            .{ 0x862d1c19, 0x8fee8c30 },
            .{ 0x862d1d37, 0x8fee8c30 },
            .{ 0x862d1d37, 0x8ffe8c10 },
            .{ 0x842f1f37, 0x8ffc8d10 },
            .{ 0x840f1f67, 0x8ffc8d10 },
            .{ 0x844f1f77, 0x8ffe8d40 },
            .{ 0x840d1f37, 0x8ffe8e10 },
            .{ 0x84091f33, 0x8fe88e00 },
            .{ 0x844d1f77, 0x8fe08e00 },
            .{ 0x843c1fa7, 0x8ffe8e40 },
            .{ 0x844c1f7f, 0x8ffc8f02 },
            .{ 0x841c1fb9, 0x8fe88f04 },
            .{ 0x842c1fc7, 0x8ffe8fd0 },
            .{ 0x83fc1fa3, 0x8ffe8fd0 },
            .{ 0x83fc1fa3, 0x8ffe8fc1 },
            .{ 0x83fc1fa3, 0x8ffe8fd0 },
            .{ 0x83fc1fa3, 0x8fee8fc0 },
            .{ 0x84061f77, 0x8fd08f80 },
            .{ 0x84081f6f, 0x8ffe8fc0 },
            .{ 0x84081f25, 0x8ffe8fe0 },
            .{ 0x83f81f6f, 0x8ff48fc0 },
            .{ 0x83f81f6f, 0x8ff68fe0 },
            .{ 0x83f81f6f, 0x8fee8fe0 },
            .{ 0x7e2beff9, 0x8fe18fe6 },
            .{ 0x84081f91, 0x8ffe8fd4 },
            .{ 0x80081e93, 0x8fea8ff0 },
            .{ 0x84081fb7, 0x8ff28ffd },
            .{ 0x84069f27, 0x8fe48fd0 },
            .{ 0x80040719, 0x8ff08ff8 },
            .{ 0xd0001bcf, 0x8ffa8ffc },
            .{ 0xd0001bcf, 0x8ff68ffc },
            .{ 0xb0001bef, 0x8fde8ff6 },
            .{ 0x80001b61, 0x8ffe8ffd },
            .{ 0x80001b9f, 0x8ffe8ff0 },
            .{ 0x80001bcf, 0x8fde8ffc },
            .{ 0x8000189f, 0x8fee8fe0 },
            .{ 0xc0001b27, 0x8ff88ff4 },
            .{ 0xd0001a91, 0x8ffe8ff0 },
            .{ 0xb0001bef, 0x8ffe8fe4 },
            .{ 0xd0001871, 0x8fdc8ff8 },
            .{ 0xd0001871, 0x8ffe8ff8 },
            .{ 0xd0001871, 0x8ffc8fff },
            .{ 0xd0001871, 0x8ffc8fff },
            .{ 0xb00018ef, 0x8ff48ffc },
            .{ 0x30001867, 0x8ffe8ffe },
            .{ 0xb00018ef, 0x8ffa8ff8 },
            .{ 0xb00018ef, 0x8ffe8ff8 },
            .{ 0xb00018ef, 0x8ffe8ff9 },
            .{ 0xb00018ef, 0x8ffc8ff8 },
            .{ 0xb00018ef, 0x8ffe8ff8 },
            .{ 0x40001809, 0x8ffe8ffc },
            .{ 0xb00018bf, 0x8ffe8ffc },
            .{ 0x80001871, 0x8ffc8ffa },
        };
    }

    /// The one pair every SPEC1 pack used before the per-rate tables, at every rate (sashimi's `std1`).
    const global_pair: Pair2 = .{ 0x840C1F37, 0x8FFE8FD0 };

    fn tabledRows(pairs: anytype) [pairs.len]Row {
        var out: [pairs.len]Row = undefined;
        for (&out, pairs) |*r, p| r.* = .{ p[0], p[1], 0, 0 };
        return out;
    }

    // Append pack tables before the standalone-only tables to keep existing inference slots stable.
    pub const pack_table_count = shipped.len + 1;
    pub const tables = shipped ++ [_]Table{
        .{ .name = "pair1-w18-v3", .codebook = .pair1, .window = .w18, .digest = "9ed5fd49", .fields = 4, .n_lo = 32, .rows = &pair1_w18_v3 },
        .{ .name = "pair1-v2", .codebook = .pair1, .window = .w16_18, .digest = "8ce0c41f", .fields = 4, .n_lo = 16, .rows = &pair1_v2 },
    };

    const pair1_w18_v3 = [_]Row{
        .{ 0x46E6161F, 19, 0x8F9A8E6E, 0x8E258FFE }, // n32
        .{ 0x46E6161F, 19, 0x8F9A8E6E, 0x8E258FFE }, // n34
        .{ 0x88204307, 19, 0x8FB58E56, 0x8E0A8FFE }, // n36
        .{ 0x88204307, 19, 0x8FB48E56, 0x8E0B8FFE }, // n38
        .{ 0x8A794117, 19, 0x8FB48E4E, 0x8E1B8FFE }, // n40
        .{ 0xCA214107, 19, 0x8F908EC6, 0x8E228FFE }, // n42
        .{ 0xCA214107, 19, 0x8F928E8E, 0x8E2D8FFE }, // n44
        .{ 0xCA214107, 19, 0x8F928E8E, 0x8E2D8FFE }, // n46
        .{ 0xCA214107, 19, 0x8FD48ECA, 0x8E6F8FFA }, // n48
    } ++ pair1_v2[17..].*;

    const pair1_v2 = [_]Row{
        .{ 0x58F61A13, 3, 0x8E358B23, 0x8EFA8913 }, // n16
        .{ 0x58F61BF3, 3, 0x8E318A23, 0x8EFE8803 }, // n18
        .{ 0x58F61BF3, 3, 0x8E318A23, 0x8EFE8803 }, // n20
        .{ 0x58F41C0B, 3, 0x8E6D8AA8, 0x8EFA8917 }, // n22
        .{ 0xD9141C2B, 3, 0x8E1E8C11, 0x8F508999 }, // n24
    } ++ compiledRows(.pair1)[1..12].* ++ [_]Row{
        .{ 0xCA214107, 19, 0x8F908ECE, 0x8E2F8FFE }, // n48
        .{ 0xA28A40F1, 19, 0x8F408FA0, 0x8F118FC9 }, // n50
        .{ 0xA28A40F1, 19, 0x8F408FA0, 0x8F118FC9 }, // n52
        .{ 0xA28A40F1, 19, 0x8F408FA0, 0x8F118FC9 }, // n54
        .{ 0xE6CE3F17, 19, 0x8F6E8F58, 0x8EAF8FBC }, // n56
        .{ 0x866395E5, 19, 0x8F538FA0, 0x8F068FC9 }, // n58
        .{ 0xEA457C6D, 19, 0x8F408FA0, 0x8F118FC9 }, // n60
        .{ 0x9BDE15B9, 19, 0x8F408FA8, 0x8F118FC1 }, // n62
        .{ 0x9BDE15B9, 19, 0x8F408FA8, 0x8F118FC1 }, // n64
        .{ 0x9BDE15B9, 19, 0x8F508FAA, 0x8F018FC3 }, // n66
        .{ 0x9BDE15B9, 19, 0x8F408FA8, 0x8F118FC1 }, // n68
        .{ 0xE4C7CE0D, 19, 0x8F408FB2, 0x8F918F89 }, // n70
        .{ 0xE4C7CE0D, 19, 0x8F408FB2, 0x8F918F89 }, // n72
        .{ 0xE4C7CE0D, 19, 0x8F408FB2, 0x8F918F89 }, // n74
        .{ 0xE4C7CE0D, 19, 0x8F408FB2, 0x8F918F89 }, // n76
        .{ 0xE4C7CE0D, 19, 0x8F408FB2, 0x8F918F89 }, // n78
        .{ 0xE2C7CE0D, 19, 0x8F428FB0, 0x8F118FE1 }, // n80
    };

    pub fn indexOf(comptime name: []const u8) u8 {
        return comptime for (tables, 0..) |t, i| {
            if (std.mem.eql(u8, t.name, name)) break @intCast(i);
        } else @compileError("no codebook table " ++ name);
    }

    pub fn index(t: *const Table) u8 {
        return @intCast(t - &tables[0]);
    }

    /// Returns the shipped table at `which` if in bounds and matching `codebook`; null otherwise.
    pub fn tableAt(which: u8, codebook: Codebook) ?*const Table {
        if (which >= tables.len) return null;
        const t = &tables[which];
        if (t.codebook != codebook) return null;
        return t;
    }

    /// The hash-mask pair a bank at `rate` decodes with under table `which` for `codebook`; null where invalid or missing.
    pub fn tabledPairFor(which: u8, codebook: Codebook, rate: Rate) ?HashMask {
        const t = tableAt(which, codebook) orelse return null;
        if (!t.codebook.tabledHashMask()) return null;
        const r = t.row(rate) orelse return null;
        return .{ .mult = r[0], .mask = r[1] };
    }

    /// The hash-mask pair a bank at `rate` decodes with under table `which`; null where out of bounds, non-hash-mask, or missing.
    pub fn tabledPair(which: u8, rate: Rate) ?HashMask {
        if (which >= tables.len) return null;
        const t = &tables[which];
        if (!t.codebook.tabledHashMask()) return null;
        const r = t.row(rate) orelse return null;
        return .{ .mult = r[0], .mask = r[1] };
    }

    pub fn lookup(name: []const u8) ?*const Table {
        for (&tables) |*t| if (std.mem.eql(u8, t.name, name)) return t;
        return null;
    }

    /// First 8 hex digits of sha256 over one line per row, ascending n: `<n decimal>,<each field as 8 lowercase hex
    /// digits, comma separated>\n`.
    pub fn digestOf(fields: usize, ns: []const u32, rows: []const Row) [8]u8 {
        var h = std.crypto.hash.sha2.Sha256.init(.{});
        for (ns, rows) |n, r| {
            var line: [64]u8 = undefined;
            var len = (std.fmt.bufPrint(&line, "{d}", .{n}) catch unreachable).len;
            for (r[0..fields]) |v| len += (std.fmt.bufPrint(line[len..], ",{x:0>8}", .{v}) catch unreachable).len;
            line[len] = '\n';
            h.update(line[0 .. len + 1]);
        }
        var out: [32]u8 = undefined;
        h.final(&out);
        return std.fmt.bytesToHex(out[0..4].*, .lower);
    }

    pub fn digestOfTable(t: *const Table) [8]u8 {
        var ns: [(Rate.max_n - Rate.min_n) / 2 + 1]u32 = undefined;
        for (ns[0..t.rows.len], 0..) |*n, i| n.* = t.rateOf(i).n;
        return digestOf(t.fields, ns[0..t.rows.len], t.rows);
    }

    const legacy_keys = [_][]const u8{ "cantona_constants", "cantona_scale", "beta_multiplier", "beta_mask" };
    const legacy_table_prefixes = [_][]const u8{ "s1-", "sushi1-", "beta-", "dd1-", "cantona-" };

    /// A table name from before STD1, SPEC1 and PAIR1; the removed partial table is not one, it has no successor.
    fn isLegacyTableName(name: []const u8) bool {
        if (std.mem.endsWith(u8, name, "-partial")) return false;
        for (legacy_table_prefixes) |prefix| if (std.mem.startsWith(u8, name, prefix)) return true;
        return false;
    }

    /// The table `block` names for `codebook` at `window`, refusing by name. Only std1, spec1 and pair1 have tables.
    pub fn resolve(block: std.json.ObjectMap, codebook: Codebook, window: Window) Refusal!*const Table {
        for (legacy_keys) |key| if (block.contains(key)) return error.TrellisCodebookTableLegacyConfig;
        if (!codebook.hasTable()) return error.TrellisCodebookTableCodebookMismatch;
        const name = block.get("codebook_table") orelse return error.TrellisCodebookTableUnknown;
        if (name != .string) return error.TrellisCodebookTableUnknown;
        if (isLegacyTableName(name.string)) return error.TrellisCodebookTableLegacyConfig;
        const table = lookup(name.string) orelse return error.TrellisCodebookTableUnknown;
        const digest = block.get("codebook_digest") orelse return error.TrellisCodebookTableDigestMismatch;
        if (digest != .string) return error.TrellisCodebookTableDigestMismatch;
        for (table.superseded) |old| if (std.mem.eql(u8, digest.string, old)) return error.TrellisCodebookTableLegacyConfig;
        if (!std.mem.eql(u8, digest.string, table.digest)) return error.TrellisCodebookTableDigestMismatch;
        if (table.codebook != codebook) return error.TrellisCodebookTableCodebookMismatch;
        if (!table.admits(window)) return error.TrellisCodebookTableWindowMismatch;
        if (!table.decodable()) return error.TrellisCodebookTableUndecodable;
        return table;
    }

    const legacy_table_names = [_][]const u8{ "s1-w15", "s1-w16", "s1-global", "sushi1-w15", "sushi1-global", "beta-global-v1", "beta-w15-v1", "dd1-w16-v1", "cantona-w16-v1" };

    // Shared with sashimi (its test_codebook_tables.py).
};
