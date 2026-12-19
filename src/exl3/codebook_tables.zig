//! Named, immutable codebook constant tables: what a pack's `expert_quant` points at with `codebook_table` and
//! `codebook_digest`. One row of u32 constants per rate n = 16K, every even n of the table's own range (within 16 to
//! 128), per codebook.
//! sashimi compiles the same tables (`sashimi/ref/codebook_tables.py`) and pins the same digests.
//!
//! A SPEC1 table's window is the one it was tuned at, nothing more: any window the engine admits for MCG decodes it,
//! and the kernels read the row of each bank's own rate from the table (`Decode.table`). PAIR1's pair codec reads
//! the odd codeword at 16 or 18 bits, using the same rows the kernels
//! have compiled (`format.pair1Pair`).
//!
//! STD1 and SPEC1 are table-driven only: a pack names one of `shipped`, and a pack naming none this build holds is
//! refused. `std1` is the single pair every pack before the tables used, at every rate; a config that still names an
//! old table or carries that pair as `beta_multiplier`/`beta_mask` is rewritten by sashimi's migrate tool, not read.
//!
//! To add a SPEC1 table: append one entry to `shipped` (name, window, rows, digest) and keep sashimi's list equal; no
//! kernel changes.
const std = @import("std");
const format = @import("expert_exl3.zig");
const expectError = @import("test_expect.zig").expectError;

/// The range of the tables from before K8 (n = 24..64), which PAIR1's compiled rows still cover.
const k4_lo: u32 = 24;
const k4_count = (64 - k4_lo) / 2 + 1;

pub const Refusal = error{
    Exl3CodebookTableUnknown,
    Exl3CodebookTableDigestMismatch,
    Exl3CodebookTableWindowMismatch,
    Exl3CodebookTableCodebookMismatch,
    Exl3CodebookTableRateMissing,
    Exl3CodebookTableLegacyConfig,
    Exl3CodebookTableUndecodable,
};

pub const Row = [4]u32;

pub const Table = struct {
    name: []const u8,
    codebook: format.Codebook,
    window: format.Window,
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

    pub fn row(self: *const Table, rate: format.Rate) ?Row {
        if (rate.n % 2 != 0 or rate.n < self.n_lo) return null;
        const i = (rate.n - self.n_lo) / 2;
        return if (i < self.rows.len) self.rows[i] else null;
    }

    pub fn rateOf(self: *const Table, i: usize) format.Rate {
        return .{ .n = self.n_lo + 2 * @as(u32, @intCast(i)) };
    }

    /// The rates this table has a row for, as the bit set `Rate.in` reads (bit n/2).
    pub fn rates(self: *const Table) u128 {
        var set: u128 = 0;
        for (0..self.rows.len) |i| set |= @as(u128, 1) << @intCast(self.rateOf(i).n / 2);
        return set;
    }

    /// Whether a pack at `window` may name this table: STD1 and SPEC1 use 8..16. Only PAIR1 admits 18.
    pub fn admits(self: *const Table, window: format.Window) bool {
        if (window == .w18 or window == .w16_18) return self.codebook == .pair1;
        return self.codebook.tabledHashMask() or self.window == window;
    }

    /// Whether the kernels decode this table's rows: STD1's and SPEC1's are data, PAIR1's are the ones compiled in.
    pub fn decodable(self: *const Table) bool {
        if (self.codebook.tabledHashMask()) return true;
        for (self.rows, 0..) |r, i| {
            const want = compiledRow(self.codebook, self.rateOf(i)) orelse return false;
            if (!std.mem.eql(u32, r[0..self.fields], want[0..self.fields])) return false;
        }
        return true;
    }
};

fn compiledRow(codebook: format.Codebook, rate: format.Rate) ?Row {
    switch (codebook) {
        .pair1 => {
            const p = format.pair1Pair(rate) orelse return null;
            return .{ p.mult, p.rot, p.mask0, p.mask1 };
        },
        else => return null,
    }
}

fn compiledRows(codebook: format.Codebook) [k4_count]Row {
    var out: [k4_count]Row = undefined;
    for (&out, 0..) |*r, i| r.* = compiledRow(codebook, .{ .n = k4_lo + 2 * @as(u32, @intCast(i)) }).?;
    return out;
}

const Pair = struct { u32, u32 };

/// `pair1-w16-v1` is, by definition, what the kernels have compiled since before the tables existed.
const shipped = [_]Table{
    .{ .name = "pair1-w16-v1", .codebook = .pair1, .window = .w16, .digest = "c089b4eb", .fields = 4, .rows = &compiledRows(.pair1) },
    .{ .name = "spec1-w15", .codebook = .spec1, .window = .w15, .digest = "37f72431", .fields = 2, .n_lo = 16, .rows = &tabledRows(w15Pairs()), .superseded = &.{"2ac2594d"} },
    .{ .name = "spec1-w16", .codebook = .spec1, .window = .w16, .digest = "a8acacfc", .fields = 2, .n_lo = 16, .rows = &tabledRows(w16Pairs()), .superseded = &.{"753ffa03"} },
    .{ .name = "std1", .codebook = .std1, .window = .w15, .digest = "c5dba171", .fields = 2, .rows = &tabledRows(@as([k4_count]Pair, @splat(global_pair))) },
};

/// The searched set at window 15, n = 16..128 (sashimi's `spec1-w15`, `docs/s1-per-rate/s1-w15.csv`). Its rows
/// n = 24..64 are the 21-row table it extends (digest `2ac2594d`), so a pack stamped with that digest decodes the same.
fn w15Pairs() [57]Pair {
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
fn w16Pairs() [57]Pair {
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
const global_pair: Pair = .{ 0x840C1F37, 0x8FFE8FD0 };

fn tabledRows(pairs: anytype) [pairs.len]Row {
    var out: [pairs.len]Row = undefined;
    for (&out, pairs) |*r, p| r.* = .{ p[0], p[1], 0, 0 };
    return out;
}

pub const tables = shipped;

pub fn indexOf(comptime name: []const u8) u8 {
    return comptime for (tables, 0..) |t, i| {
        if (std.mem.eql(u8, t.name, name)) break @intCast(i);
    } else @compileError("no codebook table " ++ name);
}

pub fn index(t: *const Table) u8 {
    return @intCast(t - &tables[0]);
}

/// Returns the shipped table at `which` if in bounds and matching `codebook`; null otherwise.
pub fn tableAt(which: u8, codebook: format.Codebook) ?*const Table {
    if (which >= tables.len) return null;
    const t = &tables[which];
    if (t.codebook != codebook) return null;
    return t;
}

/// The hash-mask pair a bank at `rate` decodes with under table `which` for `codebook`; null where invalid or missing.
pub fn tabledPairFor(which: u8, codebook: format.Codebook, rate: format.Rate) ?format.HashMask {
    const t = tableAt(which, codebook) orelse return null;
    if (!t.codebook.tabledHashMask()) return null;
    const r = t.row(rate) orelse return null;
    return .{ .mult = r[0], .mask = r[1] };
}

/// The hash-mask pair a bank at `rate` decodes with under table `which`; null where out of bounds, non-hash-mask, or missing.
pub fn tabledPair(which: u8, rate: format.Rate) ?format.HashMask {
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
    var ns: [(format.Rate.max_n - format.Rate.min_n) / 2 + 1]u32 = undefined;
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
pub fn resolve(block: std.json.ObjectMap, codebook: format.Codebook, window: format.Window) Refusal!*const Table {
    for (legacy_keys) |key| if (block.contains(key)) return error.Exl3CodebookTableLegacyConfig;
    if (!codebook.hasTable()) return error.Exl3CodebookTableCodebookMismatch;
    const name = block.get("codebook_table") orelse return error.Exl3CodebookTableUnknown;
    if (name != .string) return error.Exl3CodebookTableUnknown;
    if (isLegacyTableName(name.string)) return error.Exl3CodebookTableLegacyConfig;
    const table = lookup(name.string) orelse return error.Exl3CodebookTableUnknown;
    const digest = block.get("codebook_digest") orelse return error.Exl3CodebookTableDigestMismatch;
    if (digest != .string) return error.Exl3CodebookTableDigestMismatch;
    for (table.superseded) |old| if (std.mem.eql(u8, digest.string, old)) return error.Exl3CodebookTableLegacyConfig;
    if (!std.mem.eql(u8, digest.string, table.digest)) return error.Exl3CodebookTableDigestMismatch;
    if (table.codebook != codebook) return error.Exl3CodebookTableCodebookMismatch;
    if (!table.admits(window)) return error.Exl3CodebookTableWindowMismatch;
    if (!table.decodable()) return error.Exl3CodebookTableUndecodable;
    return table;
}

const legacy_table_names = [_][]const u8{ "s1-w15", "s1-w16", "s1-global", "sushi1-w15", "sushi1-global", "beta-global-v1", "beta-w15-v1", "dd1-w16-v1", "cantona-w16-v1" };

// Shared with sashimi (its test_codebook_tables.py).
test "the canonical digest is pinned by the same vector as sashimi's" {
    const t = std.testing;
    const rows = [_]Row{ .{ 1, 2, 3, 4 }, .{ 0xFFFFFFFF, 0, 0x80000000, 0x7FFFFFFF } };
    try t.expectEqualStrings("72fc0906", &digestOf(4, &.{ 24, 64 }, &rows));
}

test "every table keeps its pinned digest, and the tables from before K8 one row per even n from 24 to 64" {
    const t = std.testing;
    for (&tables) |*table| {
        try t.expectEqualStrings(table.digest, &digestOfTable(table));
        try t.expect(table.decodable());
    }
    for ([_][]const u8{ "pair1-w16-v1", "std1" }) |name| {
        try t.expectEqual(@as(usize, 21), lookup(name).?.rows.len);
        try t.expectEqual(@as(u32, 24), lookup(name).?.n_lo);
    }
    for ([_][]const u8{ "spec1-w15", "spec1-w16" }) |name| {
        try t.expectEqual(@as(usize, 57), lookup(name).?.rows.len);
        try t.expectEqual(@as(u32, 16), lookup(name).?.n_lo);
    }
    try t.expectEqualStrings("c089b4eb", lookup("pair1-w16-v1").?.digest);
    try t.expectEqualStrings("37f72431", lookup("spec1-w15").?.digest);
    try t.expectEqualStrings("c5dba171", lookup("std1").?.digest);
    try t.expectEqualStrings("a8acacfc", lookup("spec1-w16").?.digest);
    for (legacy_table_names) |old| try t.expect(lookup(old) == null);
    const s1 = lookup("spec1-w15").?;
    try t.expectEqual(Row{ 0x84c1cf49, 0x8fe08b47, 0, 0 }, s1.row(.{ .n = 24 }).?);
    try t.expectEqual(Row{ 0x3fed4cef, 0x8ff08ff0, 0, 0 }, s1.row(.{ .n = 64 }).?);
    try t.expect(s1.row(.{ .n = 14 }) == null and s1.row(.{ .n = 25 }) == null and s1.row(.{ .n = 130 }) == null);
    try t.expectEqual(Row{ 0x58F41BF3, 3, 0x8ED78C13, 0x8EEE8C03 }, lookup("pair1-w16-v1").?.row(.{ .n = 24 }).?);
    try t.expectEqual(Row{ 0xE2C7FC0D, 19, 0x8F408FA0, 0x8F118FC9 }, lookup("pair1-w16-v1").?.row(.{ .n = 64 }).?);
}

test "a PAIR1 table the kernels have not compiled is undecodable, never decoded with another table's constants" {
    const t = std.testing;
    var other = lookup("pair1-w16-v1").?.*;
    try t.expect(other.decodable());
    var rows = other.rows[0..k4_count].*;
    rows[3][0] +%= 1;
    other.rows = &rows;
    try t.expect(!other.decodable());
}

test "a SPEC1 table is data: any rows decode, and the shipping per-rate tables vary across rates" {
    const t = std.testing;
    var other = lookup("spec1-w15").?.*;
    var rows = other.rows[0..k4_count].*;
    rows[3][0] +%= 1;
    other.rows = &rows;
    try t.expect(other.decodable());
    const w15 = lookup("spec1-w15").?;
    try t.expect(!std.mem.eql(u32, w15.row(.{ .n = 24 }).?[0..2], w15.row(.{ .n = 32 }).?[0..2]));
    try t.expect(!std.mem.eql(u32, w15.row(.{ .n = 32 }).?[0..2], w15.row(.{ .n = 48 }).?[0..2]));
    try t.expect(!std.mem.eql(u32, w15.row(.{ .n = 48 }).?[0..2], w15.row(.{ .n = 64 }).?[0..2]));
    try t.expect(tabledPair(index(w15), .{ .n = 14 }) == null and tabledPair(index(w15), .{ .n = 130 }) == null);
    try t.expectEqual(w15.rows[12][0], tabledPair(index(w15), .{ .n = 40 }).?.mult);
    const w16 = lookup("spec1-w16").?;
    try t.expect(!std.mem.eql(u32, w16.row(.{ .n = 24 }).?[0..2], w16.row(.{ .n = 32 }).?[0..2]));
    try t.expect(!std.mem.eql(u32, w16.row(.{ .n = 32 }).?[0..2], w16.row(.{ .n = 64 }).?[0..2]));
    try t.expect(tabledPair(index(w16), .{ .n = 14 }) == null and tabledPair(index(w16), .{ .n = 130 }) == null);
    try t.expectEqual(w16.rows[12][0], tabledPair(index(w16), .{ .n = 40 }).?.mult);
}

fn resolveText(raw: []const u8, codebook: format.Codebook, window: format.Window) Refusal!*const Table {
    const t = std.testing;
    const parsed = std.json.parseFromSlice(std.json.Value, t.allocator, raw, .{}) catch unreachable;
    defer parsed.deinit();
    return resolve(parsed.value.object, codebook, window);
}

test "a config names its table and every refusal is named" {
    const t = std.testing;
    const ok_pair1 = "{\"codebook_table\":\"pair1-w16-v1\",\"codebook_digest\":\"c089b4eb\"";
    try t.expectEqualStrings("pair1-w16-v1", (try resolveText(ok_pair1 ++ "}", .pair1, .w16)).name);
    // A SPEC1 table's window is provenance: every admitted window decodes it.
    for (std.enums.values(format.Window)) |w| {
        if (w == .w18 or w == .w16_18) continue;
        try t.expectEqualStrings("spec1-w15", (try resolveText("{\"codebook_table\":\"spec1-w15\",\"codebook_digest\":\"37f72431\"}", .spec1, w)).name);
    }
    for ([_]struct { raw: []const u8, cb: format.Codebook, w: format.Window, want: Refusal }{
        .{ .raw = "{}", .cb = .pair1, .w = .w16, .want = error.Exl3CodebookTableUnknown },
        .{ .raw = "{\"codebook_table\":\"pair1-w16-v9\",\"codebook_digest\":\"c089b4eb\"}", .cb = .pair1, .w = .w16, .want = error.Exl3CodebookTableUnknown },
        .{ .raw = "{\"codebook_table\":7,\"codebook_digest\":\"c089b4eb\"}", .cb = .pair1, .w = .w16, .want = error.Exl3CodebookTableUnknown },
        .{ .raw = "{\"codebook_table\":\"pair1-w16-v1\"}", .cb = .pair1, .w = .w16, .want = error.Exl3CodebookTableDigestMismatch },
        .{ .raw = "{\"codebook_table\":\"pair1-w16-v1\",\"codebook_digest\":\"deadbeef\"}", .cb = .pair1, .w = .w16, .want = error.Exl3CodebookTableDigestMismatch },
        .{ .raw = "{\"codebook_table\":\"pair1-w16-v1\",\"codebook_digest\":\"c089b4eb\"}", .cb = .spec1, .w = .w16, .want = error.Exl3CodebookTableCodebookMismatch },
        .{ .raw = "{\"codebook_table\":\"pair1-w16-v1\",\"codebook_digest\":\"c089b4eb\"}", .cb = .mcg, .w = .w16, .want = error.Exl3CodebookTableCodebookMismatch },
        .{ .raw = "{\"codebook_table\":\"pair1-w16-v1\",\"codebook_digest\":\"c089b4eb\"}", .cb = .pair1, .w = .w15, .want = error.Exl3CodebookTableWindowMismatch },
        .{ .raw = "{\"codebook_table\":\"pair1-w16-v1\",\"codebook_digest\":\"c089b4eb\",\"cantona_constants\":[]}", .cb = .pair1, .w = .w16, .want = error.Exl3CodebookTableLegacyConfig },
        .{ .raw = "{\"cantona_scale\":4096}", .cb = .pair1, .w = .w16, .want = error.Exl3CodebookTableLegacyConfig },
        .{ .raw = "{\"beta_multiplier\":2215386935,\"beta_mask\":2415824848}", .cb = .spec1, .w = .w15, .want = error.Exl3CodebookTableLegacyConfig },
        .{ .raw = "{\"codebook_table\":\"std1\",\"codebook_digest\":\"2ac2594d\"}", .cb = .std1, .w = .w15, .want = error.Exl3CodebookTableDigestMismatch },
        .{ .raw = "{\"codebook_table\":\"std1\",\"codebook_digest\":\"c5dba171\"}", .cb = .spec1, .w = .w15, .want = error.Exl3CodebookTableCodebookMismatch },
        .{ .raw = "{}", .cb = .spec1, .w = .w15, .want = error.Exl3CodebookTableUnknown },
        // spec1-w15 and spec1-w16 before they grew to n = 16..128: re-stamped by tool.
        .{ .raw = "{\"codebook_table\":\"spec1-w15\",\"codebook_digest\":\"2ac2594d\"}", .cb = .spec1, .w = .w15, .want = error.Exl3CodebookTableLegacyConfig },
        .{ .raw = "{\"codebook_table\":\"spec1-w16\",\"codebook_digest\":\"753ffa03\"}", .cb = .spec1, .w = .w16, .want = error.Exl3CodebookTableLegacyConfig },
    }) |c| try expectError(c.want, resolveText(c.raw, c.cb, c.w));
}

test "every name a table went by before STD1, SPEC1 and PAIR1 is refused as a legacy config, whatever its digest" {
    for (legacy_table_names) |old| {
        var buf: [128]u8 = undefined;
        const raw = try std.fmt.bufPrint(&buf, "{{\"codebook_table\":\"{s}\",\"codebook_digest\":\"c5dba171\"}}", .{old});
        for ([_]format.Codebook{ .std1, .spec1, .pair1 }) |cb| try expectError(error.Exl3CodebookTableLegacyConfig, resolveText(raw, cb, .w15));
    }
    try expectError(error.Exl3CodebookTableLegacyConfig, resolveText("{\"codebook_table\":\"s1-w15-v2\"}", .spec1, .w15));
    // The window-15 partial table was removed, so its old names are no table at all: nothing may alias it to spec1-w15.
    for ([_][]const u8{ "s1-w15-partial", "sushi1-w15-partial", "beta-w15-partial", "spec1-w15-partial" }) |gone| {
        var buf: [128]u8 = undefined;
        const raw = try std.fmt.bufPrint(&buf, "{{\"codebook_table\":\"{s}\",\"codebook_digest\":\"c1a1db2c\"}}", .{gone});
        try expectError(error.Exl3CodebookTableUnknown, resolveText(raw, .spec1, .w15));
    }
    try expectError(error.Exl3CodebookTableUnknown, resolveText("{\"codebook_table\":\"spec1-w15-v2\"}", .spec1, .w15));
}

test "std1 is the one pair at every rate and decodes at every window" {
    const t = std.testing;
    const table = lookup("std1").?;
    try t.expect(table.codebook == .std1 and table.window == .w15 and table.fields == 2);
    for (std.enums.values(format.Window)) |w| try t.expectEqual(w != .w18 and w != .w16_18, table.admits(w));
    for (table.rows) |r| try t.expectEqual(Row{ 0x840C1F37, 0x8FFE8FD0, 0, 0 }, r);
    for (std.enums.values(format.Window)) |w| {
        if (w == .w18 or w == .w16_18) continue;
        const ok = "{\"codebook_table\":\"std1\",\"codebook_digest\":\"c5dba171\"}";
        try t.expectEqualStrings("std1", (try resolveText(ok, .std1, w)).name);
    }
}

test "std1 stops at K4 while spec1-w15 reaches K1 and K8" {
    const t = std.testing;
    const std1 = lookup("std1").?;
    const spec1 = lookup("spec1-w15").?;
    for ([_]u32{ 16, 18, 70, 120, 128 }) |n| {
        try t.expect(std1.row(.{ .n = n }) == null);
        try t.expect(n % 2 != 0 or spec1.row(.{ .n = n }) != null);
    }
    for ([_]u32{ 24, 36, 64 }) |n| try t.expect(std1.row(.{ .n = n }) != null);
}

test "spec1-w16 is the searched set at window 16 across n = 16..128" {
    const t = std.testing;
    const table = lookup("spec1-w16").?;
    try t.expect(table.codebook == .spec1 and table.window == .w16 and table.fields == 2);
    try t.expectEqualStrings("a8acacfc", table.digest);
    try t.expectEqual(@as(usize, 57), table.rows.len);
    for (std.enums.values(format.Window)) |w| try t.expectEqual(w != .w18 and w != .w16_18, table.admits(w));
    // The 21-row version it replaced, digest 753ffa03, is its rows at n = 24..64.
    var ns: [k4_count]u32 = undefined;
    for (&ns, 0..) |*n, i| n.* = k4_lo + 2 * @as(u32, @intCast(i));
    try t.expectEqualStrings("753ffa03", &digestOf(2, &ns, table.rows[(k4_lo - table.n_lo) / 2 ..][0..k4_count]));
    try t.expectEqual(Row{ 0x84851707, 0x8ffe8ad0, 0, 0 }, table.row(.{ .n = 16 }).?);
    try t.expectEqual(Row{ 0x899d2319, 0x8ffe8bd8, 0, 0 }, table.row(.{ .n = 22 }).?);
    try t.expectEqual(Row{ 0x83f81f6f, 0x8ff68fe0, 0, 0 }, table.row(.{ .n = 66 }).?);
    try t.expectEqual(Row{ 0x80040719, 0x8ff08ff8, 0, 0 }, table.row(.{ .n = 80 }).?);
    try t.expectEqual(Row{ 0xc0001b27, 0x8ff88ff4, 0, 0 }, table.row(.{ .n = 96 }).?);
    try t.expectEqual(Row{ 0x30001867, 0x8ffe8ffe, 0, 0 }, table.row(.{ .n = 112 }).?);
    try t.expectEqual(Row{ 0x80001871, 0x8ffc8ffa, 0, 0 }, table.row(.{ .n = 128 }).?);
    try t.expect(format.Rate.fromK(8).in(table.rates()) and format.Rate.fromK(1).in(table.rates()));
    const searched = [_]Pair{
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
    };
    for (searched, 0..) |p, i| try t.expectEqual(Row{ p[0], p[1], 0, 0 }, table.row(.{ .n = k4_lo + 2 * @as(u32, @intCast(i)) }).?);
}

test "spec1-w15 holds the searched pairs at every rate" {
    const t = std.testing;
    const table = lookup("spec1-w15").?;
    try t.expectEqualStrings("37f72431", table.digest);
    try t.expectEqual(@as(usize, 57), table.rows.len);
    // The 21-row version it replaced, digest 2ac2594d, is its rows at n = 24..64.
    var ns: [k4_count]u32 = undefined;
    for (&ns, 0..) |*n, i| n.* = k4_lo + 2 * @as(u32, @intCast(i));
    try t.expectEqualStrings("2ac2594d", &digestOf(2, &ns, table.rows[(k4_lo - table.n_lo) / 2 ..][0..k4_count]));
    try t.expectEqual(Row{ 0x84d1cf89, 0x8fe08947, 0, 0 }, table.row(.{ .n = 16 }).?);
    try t.expectEqual(Row{ 0x84d1cfc9, 0x8ff08b67, 0, 0 }, table.row(.{ .n = 22 }).?);
    try t.expectEqual(Row{ 0x3fed4cef, 0x8fe28ff0, 0, 0 }, table.row(.{ .n = 66 }).?);
    try t.expectEqual(Row{ 0x8000387b, 0x8fe08ff7, 0, 0 }, table.row(.{ .n = 80 }).?);
    try t.expectEqual(Row{ 0xd0003751, 0x8ff98fff, 0, 0 }, table.row(.{ .n = 96 }).?);
    try t.expectEqual(Row{ 0xc00031f1, 0x8ffe8ffa, 0, 0 }, table.row(.{ .n = 112 }).?);
    try t.expectEqual(Row{ 0x80003811, 0x8ffc8ffc, 0, 0 }, table.row(.{ .n = 128 }).?);
    try t.expect(format.Rate.fromK(8).in(table.rates()) and format.Rate.fromK(1).in(table.rates()));
    try t.expect(table.window == .w15 and table.admits(.w8) and table.admits(.w16));
    const searched = [_]struct { n: u32, mult: u32, mask: u32 }{
        .{ .n = 24, .mult = 0x84c1cf49, .mask = 0x8fe08b47 },
        .{ .n = 26, .mult = 0x84c1cf99, .mask = 0x8fa08b66 },
        .{ .n = 28, .mult = 0x862c1d37, .mask = 0x8ff28c50 },
        .{ .n = 30, .mult = 0x84641fb7, .mask = 0x8fa08c40 },
        .{ .n = 32, .mult = 0x846c1fa7, .mask = 0x8fe08c80 },
        .{ .n = 34, .mult = 0x844c1fd7, .mask = 0x8ffe8c98 },
        .{ .n = 36, .mult = 0x846c1fa7, .mask = 0x8ffe8d10 },
        .{ .n = 38, .mult = 0x845c1f77, .mask = 0x8ffa8e10 },
        .{ .n = 40, .mult = 0x843c1fa7, .mask = 0x8ffe8e40 },
        .{ .n = 42, .mult = 0x843c1fa7, .mask = 0x8ffe8e40 },
        .{ .n = 44, .mult = 0x842c1fc7, .mask = 0x8fff8f00 },
        .{ .n = 46, .mult = 0x843c1fb7, .mask = 0x8ffe8f10 },
        .{ .n = 48, .mult = 0x84181fb5, .mask = 0x8fe08f80 },
        .{ .n = 50, .mult = 0x84081f75, .mask = 0x8ffa8f72 },
        .{ .n = 52, .mult = 0x84081f75, .mask = 0x8fd68fd0 },
        .{ .n = 54, .mult = 0x84241f27, .mask = 0x8ffc8fc0 },
        .{ .n = 56, .mult = 0x84081f73, .mask = 0x8fe08f80 },
        .{ .n = 58, .mult = 0x84081f75, .mask = 0x8fbe8ff0 },
    };
    for (searched) |r| try t.expectEqual(Row{ r.mult, r.mask, 0, 0 }, table.row(.{ .n = r.n }).?);
    for ([_]Row{ .{ 0x3fed4cef, 0x8fe08fe0, 0, 0 }, .{ 0x3fed4cef, 0x8fc18ff2, 0, 0 }, .{ 0x3fed4cef, 0x8ff08ff0, 0, 0 } }, [_]u32{ 60, 62, 64 }) |want, n| try t.expectEqual(want, table.row(.{ .n = n }).?);
    try t.expectEqual(table.row(.{ .n = 40 }).?, table.row(.{ .n = 42 }).?);
    try t.expectEqual(format.HashMask{ .mult = 0x84181FB5, .mask = 0x8FE08F80 }, tabledPair(index(table), .{ .n = 48 }).?);
}
