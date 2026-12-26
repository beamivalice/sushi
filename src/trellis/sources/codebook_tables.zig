//! Named, immutable codebook constant tables (re-exported from `sushi_trellis_spec.codebook_tables`;
//! tests stay here in the EXL3 test domain).
const std = @import("std");
const format = @import("expert_trellis.zig");
const expectError = @import("test_expect.zig").expectError;
const impl = @import("sushi_trellis_spec").codebook_tables;

const k4_lo = impl.k4_lo;
const k4_count = impl.k4_count;
const Pair = [2]u32;

pub const Refusal = impl.Refusal;
pub const Row = impl.Row;
pub const Table = impl.Table;
pub const tables = impl.tables;
pub const pack_table_count = impl.pack_table_count;
pub const indexOf = impl.indexOf;
pub const index = impl.index;
pub const tableAt = impl.tableAt;
pub const tabledPairFor = impl.tabledPairFor;
pub const tabledPair = impl.tabledPair;
pub const lookup = impl.lookup;
pub const digestOf = impl.digestOf;
pub const digestOfTable = impl.digestOfTable;
pub const resolve = impl.resolve;

const legacy_table_names = [_][]const u8{ "s1-w15", "s1-w16", "s1-global", "sushi1-w15", "sushi1-global", "beta-global-v1", "beta-w15-v1", "dd1-w16-v1", "cantona-w16-v1" };

// Shared with sashimi (its test_codebook_tables.py).
test "the canonical digest is pinned by the same vector as sashimi's" {
    const t = std.testing;
    const rows = [_]Row{ .{ 1, 2, 3, 4 }, .{ 0xFFFFFFFF, 0, 0x80000000, 0x7FFFFFFF } };
    try t.expectEqualStrings("72fc0906", &digestOf(4, &.{ 24, 64 }, &rows));
}

test "every table keeps its pinned digest, and the tables from before K8 one row per even n from 24 to 64" {
    const t = std.testing;
    for (&tables, 0..) |*table, i| {
        try t.expectEqualStrings(table.digest, &digestOfTable(table));
        try t.expectEqual(i < pack_table_count, table.decodable());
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

test "PAIR1 W18 v3 accepts only its own rows, explicit window and digest" {
    const t = std.testing;
    const table = comptime tables[indexOf("pair1-w18-v3")];
    const config = "{\"codebook_table\":\"pair1-w18-v3\",\"codebook_digest\":\"" ++ table.digest ++ "\"}";
    const resolved = try resolveText(config, .pair1, .w18);
    try t.expectEqual(indexOf("pair1-w18-v3"), index(resolved));
    try t.expectEqual(25, resolved.rows.len);
    try t.expectEqual(32, resolved.rateOf(0).n);
    try t.expectEqual(80, resolved.rateOf(resolved.rows.len - 1).n);
    for ([_]format.Window{ .w16, .w16_18 }) |win|
        try expectError(error.TrellisCodebookTableWindowMismatch, resolveText(config, .pair1, win));
    try expectError(error.TrellisCodebookTableDigestMismatch, resolveText("{\"codebook_table\":\"pair1-w18-v3\",\"codebook_digest\":\"c089b4eb\"}", .pair1, .w18));
    var other = table;
    var rows = table.rows[0..25].*;
    rows[24][3] ^= 1;
    other.rows = &rows;
    try t.expect(!other.decodable());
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
        .{ .raw = "{}", .cb = .pair1, .w = .w16, .want = error.TrellisCodebookTableUnknown },
        .{ .raw = "{\"codebook_table\":\"pair1-w16-v9\",\"codebook_digest\":\"c089b4eb\"}", .cb = .pair1, .w = .w16, .want = error.TrellisCodebookTableUnknown },
        .{ .raw = "{\"codebook_table\":7,\"codebook_digest\":\"c089b4eb\"}", .cb = .pair1, .w = .w16, .want = error.TrellisCodebookTableUnknown },
        .{ .raw = "{\"codebook_table\":\"pair1-w16-v1\"}", .cb = .pair1, .w = .w16, .want = error.TrellisCodebookTableDigestMismatch },
        .{ .raw = "{\"codebook_table\":\"pair1-w16-v1\",\"codebook_digest\":\"deadbeef\"}", .cb = .pair1, .w = .w16, .want = error.TrellisCodebookTableDigestMismatch },
        .{ .raw = "{\"codebook_table\":\"pair1-w16-v1\",\"codebook_digest\":\"c089b4eb\"}", .cb = .spec1, .w = .w16, .want = error.TrellisCodebookTableCodebookMismatch },
        .{ .raw = "{\"codebook_table\":\"pair1-w16-v1\",\"codebook_digest\":\"c089b4eb\"}", .cb = .mcg, .w = .w16, .want = error.TrellisCodebookTableCodebookMismatch },
        .{ .raw = "{\"codebook_table\":\"pair1-w16-v1\",\"codebook_digest\":\"c089b4eb\"}", .cb = .pair1, .w = .w15, .want = error.TrellisCodebookTableWindowMismatch },
        .{ .raw = "{\"codebook_table\":\"pair1-w16-v1\",\"codebook_digest\":\"c089b4eb\",\"cantona_constants\":[]}", .cb = .pair1, .w = .w16, .want = error.TrellisCodebookTableLegacyConfig },
        .{ .raw = "{\"cantona_scale\":4096}", .cb = .pair1, .w = .w16, .want = error.TrellisCodebookTableLegacyConfig },
        .{ .raw = "{\"beta_multiplier\":2215386935,\"beta_mask\":2415824848}", .cb = .spec1, .w = .w15, .want = error.TrellisCodebookTableLegacyConfig },
        .{ .raw = "{\"codebook_table\":\"std1\",\"codebook_digest\":\"2ac2594d\"}", .cb = .std1, .w = .w15, .want = error.TrellisCodebookTableDigestMismatch },
        .{ .raw = "{\"codebook_table\":\"std1\",\"codebook_digest\":\"c5dba171\"}", .cb = .spec1, .w = .w15, .want = error.TrellisCodebookTableCodebookMismatch },
        .{ .raw = "{}", .cb = .spec1, .w = .w15, .want = error.TrellisCodebookTableUnknown },
        // spec1-w15 and spec1-w16 before they grew to n = 16..128: re-stamped by tool.
        .{ .raw = "{\"codebook_table\":\"spec1-w15\",\"codebook_digest\":\"2ac2594d\"}", .cb = .spec1, .w = .w15, .want = error.TrellisCodebookTableLegacyConfig },
        .{ .raw = "{\"codebook_table\":\"spec1-w16\",\"codebook_digest\":\"753ffa03\"}", .cb = .spec1, .w = .w16, .want = error.TrellisCodebookTableLegacyConfig },
    }) |c| try expectError(c.want, resolveText(c.raw, c.cb, c.w));
}

test "every name a table went by before STD1, SPEC1 and PAIR1 is refused as a legacy config, whatever its digest" {
    for (legacy_table_names) |old| {
        var buf: [128]u8 = undefined;
        const raw = try std.fmt.bufPrint(&buf, "{{\"codebook_table\":\"{s}\",\"codebook_digest\":\"c5dba171\"}}", .{old});
        for ([_]format.Codebook{ .std1, .spec1, .pair1 }) |cb| try expectError(error.TrellisCodebookTableLegacyConfig, resolveText(raw, cb, .w15));
    }
    try expectError(error.TrellisCodebookTableLegacyConfig, resolveText("{\"codebook_table\":\"s1-w15-v2\"}", .spec1, .w15));
    // The window-15 partial table was removed, so its old names are no table at all: nothing may alias it to spec1-w15.
    for ([_][]const u8{ "s1-w15-partial", "sushi1-w15-partial", "beta-w15-partial", "spec1-w15-partial" }) |gone| {
        var buf: [128]u8 = undefined;
        const raw = try std.fmt.bufPrint(&buf, "{{\"codebook_table\":\"{s}\",\"codebook_digest\":\"c1a1db2c\"}}", .{gone});
        try expectError(error.TrellisCodebookTableUnknown, resolveText(raw, .spec1, .w15));
    }
    try expectError(error.TrellisCodebookTableUnknown, resolveText("{\"codebook_table\":\"spec1-w15-v2\"}", .spec1, .w15));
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
