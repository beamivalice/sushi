//! OpenAI o200k / Muse-Glimmer-1.5 Unicode pre-tokenizer.
//!
//! Exact hand-coded matcher for the o200k Split regex:
//!   [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?
//! | [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?
//! | \p{N}{1,3}
//! |  ?[^\s\p{L}\p{N}]+[\r\n/]*
//! | \s*[\r\n]+
//! | \s+(?!\S)
//! | \s+
const std = @import("std");
const unicode = @import("tokenizer_unicode.zig");
const utf8 = @import("utf8_seq.zig");
const pretok_json = @import("pretok_json.zig");
const Allocator = std.mem.Allocator;

pub const pattern = pretok_json.o200k_regex;

const Kind = enum { upper, lower, uncased, mark, number, space, newline, other };
const Cp = struct { kind: Kind, end: usize };

inline fn at(s: []const u8, i: usize) Cp {
    const b0 = s[i];
    if (b0 < 0x80) {
        const kind: Kind = if (b0 >= 'a' and b0 <= 'z')
            .lower
        else if (b0 >= 'A' and b0 <= 'Z')
            .upper
        else if (b0 >= '0' and b0 <= '9')
            .number
        else if (b0 == '\n' or b0 == '\r')
            .newline
        else if (b0 == ' ' or (b0 >= 0x09 and b0 <= 0x0C))
            .space
        else
            .other;
        return .{ .kind = kind, .end = i + 1 };
    }
    const n = std.unicode.utf8ByteSequenceLength(b0) catch return .{ .kind = .other, .end = i + 1 };
    if (i + n > s.len) return .{ .kind = .other, .end = i + 1 };
    const cp = utf8.decode(s[i .. i + n]) orelse return .{ .kind = .other, .end = i + 1 };
    const kind: Kind = switch (unicode.category(cp)) {
        .letter => letterCase(cp),
        .mark => .mark,
        .number => .number,
        else => if (unicode.whitespace(cp)) .space else .other,
    };
    return .{ .kind = kind, .end = i + n };
}

inline fn isLead(k: Kind) bool {
    return k == .space or k == .other or k == .mark;
}

/// Optional trailing ASCII case-insensitive English contraction: `(?i:'s|'t|'re|'ve|'m|'ll|'d)?`.
inline fn matchContraction(s: []const u8, i: usize) usize {
    if (i + 1 >= s.len or s[i] != '\'') return i;
    return switch (std.ascii.toLower(s[i + 1])) {
        's', 't', 'm', 'd' => i + 2,
        'r', 'v' => if (i + 2 < s.len and std.ascii.toLower(s[i + 2]) == 'e') i + 3 else i,
        'l' => if (i + 2 < s.len and std.ascii.toLower(s[i + 2]) == 'l') i + 3 else i,
        else => i,
    };
}

/// Matches `[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?` at `start`.
/// Backtracks to the last shared (`\p{Lm}|\p{Lo}|\p{M}`) codepoint when no strictly-lowercase suffix follows.
fn matchUlStarLlPlus(s: []const u8, start: usize) ?usize {
    var i = start;
    var shared: ?usize = null;
    while (i < s.len) {
        const c = at(s, i);
        switch (c.kind) {
            .upper => i = c.end,
            .uncased, .mark => {
                shared = c.end;
                i = c.end;
            },
            .lower => {
                i = c.end;
                while (i < s.len) {
                    const tail = at(s, i);
                    switch (tail.kind) {
                        .lower, .uncased, .mark => i = tail.end,
                        else => break,
                    }
                }
                return matchContraction(s, i);
            },
            else => break,
        }
    }
    return if (shared) |end| matchContraction(s, end) else null;
}

/// Matches `[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?` at `start`.
fn matchUlPlusLlStar(s: []const u8, start: usize) ?usize {
    var i = start;
    while (i < s.len) {
        const c = at(s, i);
        switch (c.kind) {
            .upper, .uncased, .mark => i = c.end,
            else => break,
        }
    }
    if (i == start) return null;
    while (i < s.len) {
        const c = at(s, i);
        switch (c.kind) {
            .lower, .uncased, .mark => i = c.end,
            else => break,
        }
    }
    return matchContraction(s, i);
}

fn nextEnd(s: []const u8, start: usize) usize {
    const first = at(s, start);
    const lead = isLead(first.kind);

    // Alt 1: [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?
    if (lead) {
        if (matchUlStarLlPlus(s, first.end)) |end| return end;
    }
    if (matchUlStarLlPlus(s, start)) |end| return end;

    // Alt 2: [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?
    if (lead) {
        if (matchUlPlusLlStar(s, first.end)) |end| return end;
    }
    if (matchUlPlusLlStar(s, start)) |end| return end;

    // Alt 3: \p{N}{1,3}
    if (first.kind == .number) {
        var i = first.end;
        var count: usize = 1;
        while (count < 3 and i < s.len) : (count += 1) {
            const c = at(s, i);
            if (c.kind != .number) break;
            i = c.end;
        }
        return i;
    }

    // Alt 4:  ?[^\s\p{L}\p{N}]+[\r\n/]*
    const punct = if (s[start] == ' ') start + 1 else start;
    var i = punct;
    while (i < s.len) {
        const c = at(s, i);
        if (c.kind != .other and c.kind != .mark) break;
        i = c.end;
    }
    if (i > punct) {
        while (i < s.len and (s[i] == '\r' or s[i] == '\n' or s[i] == '/')) i += 1;
        return i;
    }

    // Alt 5..7: \s*[\r\n]+|\s+(?!\S)|\s+
    i = start;
    var newline_end: ?usize = null;
    var last = start;
    while (i < s.len) {
        const c = at(s, i);
        if (c.kind == .newline) {
            newline_end = c.end;
        } else if (c.kind != .space) {
            break;
        }
        last = i;
        i = c.end;
    }
    if (newline_end) |nl| return nl;
    if (i > start) return if (i < s.len and last > start) last else i;
    return first.end;
}

pub fn preTokenize(allocator: Allocator, text: []const u8, words: *std.ArrayList([]const u8)) !void {
    var pos: usize = 0;
    while (pos < text.len) {
        const end = nextEnd(text, pos);
        try words.append(allocator, text[pos..end]);
        pos = end;
    }
}

// Unicode Lu/Lt and Ll, gated by tokenizer_unicode's letter table (Unicode 16.0.0).
// zig fmt: off
fn letterCase(cp: u21) Kind {
    return switch (cp) {
        0x41...0x5a, 0xc0...0xd6, 0xd8...0xde, 0x181...0x182, 0x18a...0x18b, 0x18e...0x191, 0x193...0x194,
        0x196...0x198, 0x19c...0x19d, 0x19f...0x1a0, 0x1b2...0x1b3, 0x1b8, 0x1bc, 0x1c4...0x1c5,
        0x1c7...0x1c8, 0x1ca...0x1cb, 0x1f1...0x1f2, 0x1f7...0x1f8, 0x23a...0x23b, 0x23d...0x23e,
        0x244...0x246, 0x376, 0x37f, 0x386, 0x388...0x38a, 0x38c, 0x38e...0x38f, 0x391...0x3a1, 0x3a3...0x3ab,
        0x3cf, 0x3d2...0x3d4, 0x3f4, 0x3fa, 0x3fd...0x42f, 0x531...0x556, 0x10a0...0x10c5, 0x10c7, 0x10cd,
        0x13a0...0x13f5, 0x1c89, 0x1c90...0x1cba, 0x1cbd...0x1cbf, 0x1f08...0x1f0f, 0x1f18...0x1f1d,
        0x1f28...0x1f2f, 0x1f38...0x1f3f, 0x1f48...0x1f4d, 0x1f59, 0x1f5b, 0x1f5d, 0x1f5f, 0x1f68...0x1f6f,
        0x1f88...0x1f8f, 0x1f98...0x1f9f, 0x1fa8...0x1faf, 0x1fb8...0x1fbc, 0x1fc8...0x1fcc, 0x1fd8...0x1fdb,
        0x1fe8...0x1fec, 0x1ff8...0x1ffc, 0x2102, 0x2107, 0x210b...0x210d, 0x2110...0x2112, 0x2115,
        0x2119...0x211d, 0x2124, 0x2126, 0x2128, 0x212a...0x212d, 0x2130...0x2133, 0x213e...0x213f, 0x2145,
        0x2183, 0x2c00...0x2c2f, 0x2c63...0x2c64, 0x2c6e...0x2c70, 0x2c7e...0x2c80, 0x2cf2, 0xa7ab...0xa7ae,
        0xa7b0...0xa7b4, 0xa7c5...0xa7c7, 0xa7f5, 0xff21...0xff3a, 0x10400...0x10427, 0x104b0...0x104d3,
        0x10570...0x1057a, 0x1057c...0x1058a, 0x1058c...0x10592, 0x10594...0x10595, 0x10c80...0x10cb2,
        0x10d50...0x10d65, 0x118a0...0x118bf, 0x16e40...0x16e5f, 0x16ea0...0x16eb8, 0x1d400...0x1d419,
        0x1d434...0x1d44d, 0x1d468...0x1d481, 0x1d49c, 0x1d49e...0x1d49f, 0x1d4a2, 0x1d4a5...0x1d4a6,
        0x1d4a9...0x1d4ac, 0x1d4ae...0x1d4b5, 0x1d4d0...0x1d4e9, 0x1d504...0x1d505, 0x1d507...0x1d50a,
        0x1d50d...0x1d514, 0x1d516...0x1d51c, 0x1d538...0x1d539, 0x1d53b...0x1d53e, 0x1d540...0x1d544,
        0x1d546, 0x1d54a...0x1d550, 0x1d56c...0x1d585, 0x1d5a0...0x1d5b9, 0x1d5d4...0x1d5ed,
        0x1d608...0x1d621, 0x1d63c...0x1d655, 0x1d670...0x1d689, 0x1d6a8...0x1d6c0, 0x1d6e2...0x1d6fa,
        0x1d71c...0x1d734, 0x1d756...0x1d76e, 0x1d790...0x1d7a8, 0x1d7ca, 0x1e900...0x1e921 => .upper,
        0x61...0x7a, 0xb5, 0xdf...0xf6, 0xf8...0xff, 0x17f...0x180, 0x18c...0x18d, 0x192, 0x195,
        0x199...0x19b, 0x19e, 0x1b9...0x1ba, 0x1bd...0x1bf, 0x1c6, 0x1c9, 0x1f0, 0x234...0x239, 0x23c,
        0x23f...0x240, 0x250...0x293, 0x296...0x2af, 0x377, 0x37b...0x37d, 0x390, 0x3ac...0x3ce,
        0x3d0...0x3d1, 0x3d5...0x3d7, 0x3f0...0x3f3, 0x3f5, 0x3fb...0x3fc, 0x430...0x45f, 0x560...0x588,
        0x10d0...0x10fa, 0x10fd...0x10ff, 0x13f8...0x13fd, 0x1c80...0x1c88, 0x1c8a, 0x1d00...0x1d2b,
        0x1d6b...0x1d77, 0x1d79...0x1d9a, 0x1e96...0x1e9d, 0x1f00...0x1f07, 0x1f10...0x1f15, 0x1f20...0x1f27,
        0x1f30...0x1f37, 0x1f40...0x1f45, 0x1f50...0x1f57, 0x1f60...0x1f67, 0x1f70...0x1f7d, 0x1f80...0x1f87,
        0x1f90...0x1f97, 0x1fa0...0x1fa7, 0x1fb0...0x1fb4, 0x1fb6...0x1fb7, 0x1fbe, 0x1fc2...0x1fc4,
        0x1fc6...0x1fc7, 0x1fd0...0x1fd3, 0x1fd6...0x1fd7, 0x1fe0...0x1fe7, 0x1ff2...0x1ff4, 0x1ff6...0x1ff7,
        0x210a, 0x210e...0x210f, 0x2113, 0x212f, 0x2134, 0x2139, 0x213c...0x213d, 0x2146...0x2149, 0x214e,
        0x2184, 0x2c30...0x2c5f, 0x2c65...0x2c66, 0x2c77...0x2c7b, 0x2ce4, 0x2cf3, 0x2d00...0x2d25, 0x2d27,
        0x2d2d, 0xa730...0xa731, 0xa771...0xa778, 0xa794...0xa795, 0xa7af, 0xa7f6, 0xa7fa, 0xab30...0xab5a,
        0xab60...0xab68, 0xab70...0xabbf, 0xfb00...0xfb06, 0xfb13...0xfb17, 0xff41...0xff5a,
        0x10428...0x1044f, 0x104d8...0x104fb, 0x10597...0x105a1, 0x105a3...0x105b1, 0x105b3...0x105b9,
        0x105bb...0x105bc, 0x10cc0...0x10cf2, 0x10d70...0x10d85, 0x118c0...0x118df, 0x16e60...0x16e7f,
        0x16ebb...0x16ed3, 0x1d41a...0x1d433, 0x1d44e...0x1d454, 0x1d456...0x1d467, 0x1d482...0x1d49b,
        0x1d4b6...0x1d4b9, 0x1d4bb, 0x1d4bd...0x1d4c3, 0x1d4c5...0x1d4cf, 0x1d4ea...0x1d503,
        0x1d51e...0x1d537, 0x1d552...0x1d56b, 0x1d586...0x1d59f, 0x1d5ba...0x1d5d3, 0x1d5ee...0x1d607,
        0x1d622...0x1d63b, 0x1d656...0x1d66f, 0x1d68a...0x1d6a5, 0x1d6c2...0x1d6da, 0x1d6dc...0x1d6e1,
        0x1d6fc...0x1d714, 0x1d716...0x1d71b, 0x1d736...0x1d74e, 0x1d750...0x1d755, 0x1d770...0x1d788,
        0x1d78a...0x1d78f, 0x1d7aa...0x1d7c2, 0x1d7c4...0x1d7c9, 0x1d7cb, 0x1df00...0x1df09,
        0x1df0b...0x1df1e, 0x1df25...0x1df2a, 0x1e922...0x1e943 => .lower,
        0x100...0x137, 0x149...0x178, 0x183...0x186, 0x1a1...0x1a6, 0x1ab...0x1ae, 0x1dd...0x1ef,
        0x1f3...0x1f6, 0x1f9...0x233, 0x247...0x24f, 0x370...0x373, 0x3d8...0x3ef, 0x460...0x481,
        0x48a...0x4c0, 0x4cf...0x52f, 0x1e00...0x1e95, 0x1e9e...0x1eff, 0x2c60...0x2c62, 0x2c71...0x2c73,
        0x2c81...0x2ce3, 0xa640...0xa66d, 0xa680...0xa69b, 0xa722...0xa72f, 0xa732...0xa76f, 0xa77e...0xa787,
        0xa790...0xa793, 0xa796...0xa7aa, 0xa7b5...0xa7c4, 0xa7cc...0xa7dc => if (cp & 1 == 0) .upper else
        .lower,
        0x138...0x148, 0x179...0x17e, 0x187...0x189, 0x1a7...0x1aa, 0x1af...0x1b1, 0x1b4...0x1b7,
        0x1cc...0x1dc, 0x241...0x243, 0x3f7...0x3f9, 0x4c1...0x4ce, 0x2c67...0x2c6d, 0x2c74...0x2c76,
        0x2ceb...0x2cee, 0xa779...0xa77d, 0xa78b...0xa78e, 0xa7c8...0xa7cb => if (cp & 1 == 1) .upper else
        .lower,
        else => .uncased,
    };
}
// zig fmt: on

const testing = std.testing;

fn expectPieces(input: []const u8, expected: []const []const u8) !void {
    var words: std.ArrayList([]const u8) = .empty;
    defer words.deinit(testing.allocator);
    try preTokenize(testing.allocator, input, &words);
    try testing.expectEqual(expected.len, words.items.len);
    for (expected, words.items) |e, a| try testing.expectEqualStrings(e, a);
}

test "o200k pre-tokenizer: CamelCase, attached contractions, left-aligned digits, URLs, marks, whitespace" {
    try expectPieces("HelloWorld", &.{ "Hello", "World" });
    try expectPieces("don't I'm ABC's 中文's 中文ABC's", &.{ "don't", " I'm", " ABC's", " 中文's", " 中文", "ABC's" });
    try expectPieces("a'RE a'r a're's 's", &.{ "a'RE", " a", "'r", " a're", "'s", " '", "s" });
    try expectPieces("1234567 12 123 1234", &.{ "123", "456", "7", " ", "12", " ", "123", " ", "123", "4" });
    try expectPieces("https://example.com/a/b/c/", &.{ "https", "://", "example", ".com", "/a", "/b", "/c", "/" });
    try expectPieces("!/\n//  a   ", &.{ "!/\n//", " ", " a", "   " });
    try expectPieces("  \n  a", &.{ "  \n", " ", " a" });
    try expectPieces(" \u{0301}A", &.{ " \u{0301}", "A" });
    try expectPieces("\u{0301}ABC", &.{ "\u{0301}", "ABC" });
    try expectPieces("\u{0301}a", &.{"\u{0301}a"});
    try expectPieces("\u{0301}!", &.{ "\u{0301}", "!" });
    try expectPieces("!\u{0301}", &.{"!\u{0301}"});
    try expectPieces(
        "<atem:function_calls>\n<atem:invoke name=\"read_file\">",
        &.{ "<atem", ":function", "_calls", ">\n", "<atem", ":invoke", " name", "=\"", "read", "_file", "\">" },
    );
}
