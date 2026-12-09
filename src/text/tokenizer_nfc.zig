//! Unicode NFC (UAX #15): canonical decomposition, canonical ordering, canonical composition. The tables are
//! `tokenizer_nfc_tables.zig`, generated with the Unicode version of the category tables.
const std = @import("std");
const tables = @import("tokenizer_nfc_tables.zig");

const s_base: u21 = 0xAC00;
const l_base: u21 = 0x1100;
const v_base: u21 = 0x1161;
const t_base: u21 = 0x11A7;
const l_count = 19;
const v_count = 21;
const t_count = 28;
const n_count = v_count * t_count;
const s_count = l_count * n_count;

/// Codepoint paired with its precomputed Canonical Combining Class (`@sizeOf(Entry) == 4`,
/// identical to `u21`), eliminating repeated CCC binary searches during sorting and composition.
const Entry = packed struct(u32) {
    cp: u21,
    ccc: u8,
    _pad: u3 = 0,
};

/// True when every byte in `text` is ASCII (`< 0x80`).
fn isAscii(text: []const u8) bool {
    const V32 = @Vector(32, u8);
    const V16 = @Vector(16, u8);
    var i: usize = 0;
    while (i + 32 <= text.len) : (i += 32) {
        const v: V32 = text[i..][0..32].*;
        if (@reduce(.Max, v) >= 0x80) return false;
    }
    if (i + 16 <= text.len) {
        const v: V16 = text[i..][0..16].*;
        if (@reduce(.Max, v) >= 0x80) return false;
        i += 16;
    }
    while (i < text.len) : (i += 1) {
        if (text[i] >= 0x80) return false;
    }
    return true;
}

/// `text` in NFC, or null when it already is. Invalid UTF-8 is left as it is: only a valid text is normalized.
pub fn normalize(allocator: std.mem.Allocator, text: []const u8) !?[]u8 {
    if (isAscii(text)) return null;
    if (!std.unicode.utf8ValidateSlice(text)) return null;

    var cps = std.ArrayList(Entry).empty;
    defer cps.deinit(allocator);
    var it = std.unicode.Utf8View.initUnchecked(text).iterator();
    while (it.nextCodepoint()) |cp| try decompose(allocator, &cps, cp);
    reorder(cps.items);
    const n = compose(cps.items);

    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    for (cps.items[0..n]) |e| {
        var buf: [4]u8 = undefined;
        const len = std.unicode.utf8Encode(e.cp, &buf) catch unreachable;
        try out.appendSlice(allocator, buf[0..len]);
    }
    if (std.mem.eql(u8, out.items, text)) {
        out.deinit(allocator);
        return null;
    }
    return try out.toOwnedSlice(allocator);
}

/// Branchless Khuong/Morin lower-bound binary search with `@branchHint(.unpredictable)`.
/// Breaks the `lo`/`hi` critical-path dependency so ARM64 emits a single `csel` per step.
inline fn branchlessLowerBound(
    comptime T: type,
    slice: []const T,
    key: anytype,
    comptime lessThan: fn (T, @TypeOf(key)) bool,
) usize {
    var base: usize = 0;
    var n: usize = slice.len;
    while (n > 1) {
        const half = n >> 1;
        const probe = base + half;
        if (lessThan(slice[probe], key)) {
            @branchHint(.unpredictable);
            base = probe;
        }
        n -= half;
    }
    return base + @intFromBool(n > 0 and lessThan(slice[base], key));
}

fn decompose(allocator: std.mem.Allocator, out: *std.ArrayList(Entry), cp: u21) !void {
    if (cp >= s_base and cp < s_base + s_count) {
        const s = cp - s_base;
        try out.append(allocator, .{ .cp = l_base + s / n_count, .ccc = 0 });
        try out.append(allocator, .{ .cp = v_base + (s % n_count) / t_count, .ccc = 0 });
        if (s % t_count != 0) try out.append(allocator, .{ .cp = t_base + s % t_count, .ccc = 0 });
        return;
    }
    const i = branchlessLowerBound(tables.Decomp, &tables.decomp, cp, struct {
        fn lt(d: tables.Decomp, c: u21) bool {
            return d.cp < c;
        }
    }.lt);
    if (i >= tables.decomp.len or tables.decomp[i].cp != cp) {
        return out.append(allocator, .{ .cp = cp, .ccc = combiningClass(cp) });
    }
    const d = tables.decomp[i];
    try out.ensureUnusedCapacity(allocator, d.len);
    for (tables.decomp_cps[d.at..][0..d.len]) |c| {
        out.appendAssumeCapacity(.{ .cp = c, .ccc = combiningClass(c) });
    }
}

fn combiningClass(cp: u21) u8 {
    if (cp < 0x300) return 0;
    const i = branchlessLowerBound(tables.Ccc, &tables.ccc, cp, struct {
        fn lt(e: tables.Ccc, c: u21) bool {
            return e.cp < c;
        }
    }.lt);
    if (i >= tables.ccc.len or tables.ccc[i].cp != cp) return 0;
    return tables.ccc[i].class;
}

fn lessThanCcc(_: void, a: Entry, b: Entry) bool {
    return a.ccc < b.ccc;
}

/// Canonical ordering: a stable O(N log N) sort by combining class of each run of non-starters.
fn reorder(cps: []Entry) void {
    var i: usize = 0;
    while (i < cps.len) {
        if (cps[i].ccc == 0) {
            i += 1;
            continue;
        }
        const start = i;
        i += 1;
        while (i < cps.len and cps[i].ccc != 0) : (i += 1) {}
        const run = cps[start..i];
        if (run.len == 2) {
            if (run[0].ccc > run[1].ccc) std.mem.swap(Entry, &run[0], &run[1]);
        } else if (run.len > 2) {
            std.sort.block(Entry, run, {}, lessThanCcc);
        }
    }
}

fn composite(first: u21, second: u21) ?u21 {
    if (first >= l_base and first < l_base + l_count and second >= v_base and second < v_base + v_count)
        return s_base + ((first - l_base) * v_count + (second - v_base)) * t_count;
    if (first >= s_base and first < s_base + s_count and (first - s_base) % t_count == 0 and second > t_base and second < t_base + t_count)
        return first + (second - t_base);
    const key = [2]u21{ first, second };
    const i = branchlessLowerBound(tables.Pair, &tables.pairs, key, struct {
        fn lt(p: tables.Pair, k: [2]u21) bool {
            return p.first < k[0] or (p.first == k[0] and p.second < k[1]);
        }
    }.lt);
    if (i >= tables.pairs.len) return null;
    const p = tables.pairs[i];
    if (p.first != first or p.second != second) return null;
    return p.composite;
}

/// Canonical composition in place; returns the new length.
fn compose(cps: []Entry) usize {
    if (cps.len == 0) return 0;
    var starter: ?usize = if (cps[0].ccc == 0) 0 else null;
    var last_class: u16 = if (starter == null) 256 else 0;
    var n: usize = 1;
    for (cps[1..]) |e| {
        const class = e.ccc;
        if (starter) |s| if (last_class < class or last_class == 0) if (composite(cps[s].cp, e.cp)) |c| {
            cps[s] = .{ .cp = c, .ccc = 0 };
            continue;
        };
        if (class == 0) starter = n;
        last_class = class;
        cps[n] = e;
        n += 1;
    }
    return n;
}

test "nfc: every oracle case composes as Python's unicodedata does" {
    const a = std.testing.allocator;
    const parsed = try std.json.parseFromSlice([]const [2][]const u8, a, @embedFile("../fixtures/nfc_cases.json"), .{});
    defer parsed.deinit();
    try std.testing.expect(parsed.value.len > 1000);
    for (parsed.value) |c| {
        const got = (try normalize(a, c[0])) orelse return error.NotNormalized;
        defer a.free(got);
        try std.testing.expectEqualStrings(c[1], got);
        try std.testing.expect((try normalize(a, c[1])) == null);
    }
}

test "nfc: ASCII, composed text and invalid UTF-8 are left as they are" {
    const a = std.testing.allocator;
    for ([_][]const u8{ "", "plain ascii", "caf\u{e9} \u{d55c}\u{ad6d}\u{c5b4}", "bad \xff byte e\u{301}" }) |t| try std.testing.expect((try normalize(a, t)) == null);
}

test "nfc: 20,000 alternating combining marks sort stably in O(N log N) under 50ms (M-14)" {
    const a = std.testing.allocator;
    const repeats: usize = 5_000; // 4 marks * 5,000 = 20,000 combining marks
    var input = std.ArrayList(u8).empty;
    defer input.deinit(a);
    try input.append(a, 'x');
    for (0..repeats) |_| {
        // U+0301 (ccc=230), U+0316 (ccc=220), U+0300 (ccc=230), U+0317 (ccc=220)
        try input.appendSlice(a, "\u{0301}\u{0316}\u{0300}\u{0317}");
    }

    var expected = std.ArrayList(u8).empty;
    defer expected.deinit(a);
    try expected.append(a, 'x');
    // Canonical ordering: all ccc=220 marks first (preserving relative order 0316,0317),
    // then all ccc=230 marks (preserving relative order 0301,0300).
    for (0..repeats) |_| try expected.appendSlice(a, "\u{0316}\u{0317}");
    for (0..repeats) |_| try expected.appendSlice(a, "\u{0301}\u{0300}");

    const t0 = std.Io.Clock.awake.now(std.testing.io);
    const got = (try normalize(a, input.items)) orelse return error.NotNormalized;
    defer a.free(got);
    const elapsed_ns = t0.durationTo(std.Io.Clock.awake.now(std.testing.io)).toNanoseconds();

    try std.testing.expectEqualStrings(expected.items, got);
    try std.testing.expect(elapsed_ns < 50 * std.time.ns_per_ms);
}

test "nfc: vectorized isAscii and normalize parity across lengths, lane offsets, and tails" {
    const a = std.testing.allocator;
    const Scalar = struct {
        fn isAsciiRef(text: []const u8) bool {
            for (text) |b| if (b >= 0x80) return false;
            return true;
        }
    };

    // Pure ASCII across boundary lengths (including 0x00 and 0x7F boundary bytes).
    const ascii_lens = [_]usize{ 0, 1, 7, 15, 16, 17, 31, 32, 33, 64, 129 };
    var ascii_buf: [129]u8 = undefined;
    for (&ascii_buf, 0..) |*b, idx| b.* = @intCast(idx % 0x80);
    for (ascii_lens) |len| {
        const s = ascii_buf[0..len];
        try std.testing.expectEqual(Scalar.isAsciiRef(s), isAscii(s));
        try std.testing.expect(isAscii(s));
        try std.testing.expect((try normalize(a, s)) == null);
    }

    // All-0x7F buffer (maximum ASCII byte) stays ASCII; flipping any lane 0..32 or tail to >= 0x80 flips false.
    var buf: [71]u8 = @splat(0x7F);
    try std.testing.expect(isAscii(&buf));
    try std.testing.expect((try normalize(a, &buf)) == null);

    // Non-ASCII byte at every offset 0..32 (first 32-byte chunk + next chunk start) and in the 16-byte / scalar tail.
    const test_offsets = [_]usize{
        0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14, 15,
        16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31,
        32, 47, 48, 63, 64, 69, 70,
    };
    for (test_offsets) |off| {
        for ([_]u8{ 0x80, 0xC3, 0xFF }) |hi| {
            buf[off] = hi;
            try std.testing.expectEqual(Scalar.isAsciiRef(&buf), isAscii(&buf));
            try std.testing.expect(!isAscii(&buf));
            // Single non-ASCII byte is invalid UTF-8, so normalize still returns null without failing.
            try std.testing.expect((try normalize(a, &buf)) == null);
            buf[off] = 0x7F;
        }
    }

    // Valid NFD sequence "e\u{0301}" (0x65, 0xCC, 0x81) placed so the first non-ASCII byte (0xCC)
    // lands at every offset 0..32 and in the tail (buffer len 71 = 32 + 32 + 7).
    var nfd_buf: [71]u8 = undefined;
    var exp_buf: [70]u8 = undefined;
    for (test_offsets) |non_ascii_off| {
        if (non_ascii_off == 0 or non_ascii_off + 2 > nfd_buf.len) continue;
        @memset(&nfd_buf, 'a');
        nfd_buf[non_ascii_off - 1] = 'e';
        nfd_buf[non_ascii_off] = 0xCC;
        nfd_buf[non_ascii_off + 1] = 0x81;

        @memset(&exp_buf, 'a');
        exp_buf[non_ascii_off - 1] = 0xC3;
        exp_buf[non_ascii_off] = 0xA9;

        try std.testing.expect(!isAscii(&nfd_buf));
        const got = (try normalize(a, &nfd_buf)) orelse return error.NotNormalized;
        defer a.free(got);
        try std.testing.expectEqualStrings(&exp_buf, got);
    }

    // Also test non-ASCII at offset 0 with valid NFD ("e\u{0301}" starts at 0 -> 0xCC at 1; "\u{00C5}" vs U+212B at 0).
    // U+212B (ANGSTROM SIGN: 0xE2 0x84 0xAB) normalizes to U+00C5 (0xC3 0x85).
    for ([_]usize{ 0, 15, 16, 31, 32, 63, 64, 68 }) |off| {
        @memset(&nfd_buf, 'z');
        nfd_buf[off] = 0xE2;
        nfd_buf[off + 1] = 0x84;
        nfd_buf[off + 2] = 0xAB;

        @memset(&exp_buf, 'z');
        exp_buf[off] = 0xC3;
        exp_buf[off + 1] = 0x85;

        try std.testing.expect(!isAscii(&nfd_buf));
        const got = (try normalize(a, &nfd_buf)) orelse return error.NotNormalized;
        defer a.free(got);
        try std.testing.expectEqualStrings(&exp_buf, got);
    }
}
