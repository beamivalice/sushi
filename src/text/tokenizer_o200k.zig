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

fn atNonAscii(s: []const u8, i: usize, b0: u8) Cp {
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
    return atNonAscii(s, i, b0);
}

inline fn isLead(k: Kind) bool {
    return k == .space or k == .other or k == .mark;
}

/// Optional trailing Unicode case-insensitive English contraction: `(?i:'s|'t|'re|'ve|'m|'ll|'d)?`.
/// In Rust `fancy-regex` simple Unicode case folding, `U+017F` (`ſ`, UTF-8 `0xC5 0xBF`) is the sole
/// non-ASCII scalar folding to any contraction letter (`s`).
fn matchContraction(s: []const u8, i: usize) usize {
    if (i + 1 >= s.len or s[i] != '\'') return i;
    if (s[i + 1] == 0xC5 and i + 2 < s.len and s[i + 2] == 0xBF) return i + 3;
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

const CaseMode = enum(u2) { upper, lower, even_upper, odd_upper };
const CaseRange = struct { first: u21, last: u21, mode: CaseMode };

fn r(first: u21, last: u21, mode: CaseMode) CaseRange {
    return .{ .first = first, .last = last, .mode = mode };
}

// Non-ASCII Unicode Lu/Lt and Ll, gated by tokenizer_unicode's letter table (Unicode 16.0.0).
// Stored sorted in rodata (`__const`) so `letterCase` stays ~150 B of `__text` instead of a 3 KiB switch.
const case_ranges = blk: {
    // zig fmt: off
    var raw = [_]CaseRange{
        // Lu / Lt
        r(0xc0, 0xd6, .upper), r(0xd8, 0xde, .upper), r(0x181, 0x182, .upper), r(0x18a, 0x18b, .upper),
        r(0x18e, 0x191, .upper), r(0x193, 0x194, .upper), r(0x196, 0x198, .upper), r(0x19c, 0x19d, .upper),
        r(0x19f, 0x1a0, .upper), r(0x1b2, 0x1b3, .upper), r(0x1b8, 0x1b8, .upper), r(0x1bc, 0x1bc, .upper),
        r(0x1c4, 0x1c5, .upper), r(0x1c7, 0x1c8, .upper), r(0x1ca, 0x1cb, .upper), r(0x1f1, 0x1f2, .upper),
        r(0x1f7, 0x1f8, .upper), r(0x23a, 0x23b, .upper), r(0x23d, 0x23e, .upper), r(0x244, 0x246, .upper),
        r(0x376, 0x376, .upper), r(0x37f, 0x37f, .upper), r(0x386, 0x386, .upper), r(0x388, 0x38a, .upper),
        r(0x38c, 0x38c, .upper), r(0x38e, 0x38f, .upper), r(0x391, 0x3a1, .upper), r(0x3a3, 0x3ab, .upper),
        r(0x3cf, 0x3cf, .upper), r(0x3d2, 0x3d4, .upper), r(0x3f4, 0x3f4, .upper), r(0x3fa, 0x3fa, .upper),
        r(0x3fd, 0x42f, .upper), r(0x531, 0x556, .upper), r(0x10a0, 0x10c5, .upper), r(0x10c7, 0x10c7, .upper),
        r(0x10cd, 0x10cd, .upper), r(0x13a0, 0x13f5, .upper), r(0x1c89, 0x1c89, .upper), r(0x1c90, 0x1cba, .upper),
        r(0x1cbd, 0x1cbf, .upper), r(0x1f08, 0x1f0f, .upper), r(0x1f18, 0x1f1d, .upper), r(0x1f28, 0x1f2f, .upper),
        r(0x1f38, 0x1f3f, .upper), r(0x1f48, 0x1f4d, .upper), r(0x1f59, 0x1f59, .upper), r(0x1f5b, 0x1f5b, .upper),
        r(0x1f5d, 0x1f5d, .upper), r(0x1f5f, 0x1f5f, .upper), r(0x1f68, 0x1f6f, .upper), r(0x1f88, 0x1f8f, .upper),
        r(0x1f98, 0x1f9f, .upper), r(0x1fa8, 0x1faf, .upper), r(0x1fb8, 0x1fbc, .upper), r(0x1fc8, 0x1fcc, .upper),
        r(0x1fd8, 0x1fdb, .upper), r(0x1fe8, 0x1fec, .upper), r(0x1ff8, 0x1ffc, .upper), r(0x2102, 0x2102, .upper),
        r(0x2107, 0x2107, .upper), r(0x210b, 0x210d, .upper), r(0x2110, 0x2112, .upper), r(0x2115, 0x2115, .upper),
        r(0x2119, 0x211d, .upper), r(0x2124, 0x2124, .upper), r(0x2126, 0x2126, .upper), r(0x2128, 0x2128, .upper),
        r(0x212a, 0x212d, .upper), r(0x2130, 0x2133, .upper), r(0x213e, 0x213f, .upper), r(0x2145, 0x2145, .upper),
        r(0x2183, 0x2183, .upper), r(0x2c00, 0x2c2f, .upper), r(0x2c63, 0x2c64, .upper), r(0x2c6e, 0x2c70, .upper),
        r(0x2c7e, 0x2c80, .upper), r(0x2cf2, 0x2cf2, .upper), r(0xa7ab, 0xa7ae, .upper), r(0xa7b0, 0xa7b4, .upper),
        r(0xa7c5, 0xa7c7, .upper), r(0xa7f5, 0xa7f5, .upper), r(0xff21, 0xff3a, .upper), r(0x10400, 0x10427, .upper),
        r(0x104b0, 0x104d3, .upper), r(0x10570, 0x1057a, .upper), r(0x1057c, 0x1058a, .upper), r(0x1058c, 0x10592, .upper),
        r(0x10594, 0x10595, .upper), r(0x10c80, 0x10cb2, .upper), r(0x10d50, 0x10d65, .upper), r(0x118a0, 0x118bf, .upper),
        r(0x16e40, 0x16e5f, .upper), r(0x16ea0, 0x16eb8, .upper), r(0x1d400, 0x1d419, .upper), r(0x1d434, 0x1d44d, .upper),
        r(0x1d468, 0x1d481, .upper), r(0x1d49c, 0x1d49c, .upper), r(0x1d49e, 0x1d49f, .upper), r(0x1d4a2, 0x1d4a2, .upper),
        r(0x1d4a5, 0x1d4a6, .upper), r(0x1d4a9, 0x1d4ac, .upper), r(0x1d4ae, 0x1d4b5, .upper), r(0x1d4d0, 0x1d4e9, .upper),
        r(0x1d504, 0x1d505, .upper), r(0x1d507, 0x1d50a, .upper), r(0x1d50d, 0x1d514, .upper), r(0x1d516, 0x1d51c, .upper),
        r(0x1d538, 0x1d539, .upper), r(0x1d53b, 0x1d53e, .upper), r(0x1d540, 0x1d544, .upper), r(0x1d546, 0x1d546, .upper),
        r(0x1d54a, 0x1d550, .upper), r(0x1d56c, 0x1d585, .upper), r(0x1d5a0, 0x1d5b9, .upper), r(0x1d5d4, 0x1d5ed, .upper),
        r(0x1d608, 0x1d621, .upper), r(0x1d63c, 0x1d655, .upper), r(0x1d670, 0x1d689, .upper), r(0x1d6a8, 0x1d6c0, .upper),
        r(0x1d6e2, 0x1d6fa, .upper), r(0x1d71c, 0x1d734, .upper), r(0x1d756, 0x1d76e, .upper), r(0x1d790, 0x1d7a8, .upper),
        r(0x1d7ca, 0x1d7ca, .upper), r(0x1e900, 0x1e921, .upper),
        // Ll
        r(0xb5, 0xb5, .lower), r(0xdf, 0xf6, .lower), r(0xf8, 0xff, .lower), r(0x17f, 0x180, .lower),
        r(0x18c, 0x18d, .lower), r(0x192, 0x192, .lower), r(0x195, 0x195, .lower), r(0x199, 0x19b, .lower),
        r(0x19e, 0x19e, .lower), r(0x1b9, 0x1ba, .lower), r(0x1bd, 0x1bf, .lower), r(0x1c6, 0x1c6, .lower),
        r(0x1c9, 0x1c9, .lower), r(0x1f0, 0x1f0, .lower), r(0x234, 0x239, .lower), r(0x23c, 0x23c, .lower),
        r(0x23f, 0x240, .lower), r(0x250, 0x293, .lower), r(0x295, 0x2af, .lower), r(0x377, 0x377, .lower),
        r(0x37b, 0x37d, .lower), r(0x390, 0x390, .lower), r(0x3ac, 0x3ce, .lower), r(0x3d0, 0x3d1, .lower),
        r(0x3d5, 0x3d7, .lower), r(0x3f0, 0x3f3, .lower), r(0x3f5, 0x3f5, .lower), r(0x3fb, 0x3fc, .lower),
        r(0x430, 0x45f, .lower), r(0x560, 0x588, .lower), r(0x10d0, 0x10fa, .lower), r(0x10fd, 0x10ff, .lower),
        r(0x13f8, 0x13fd, .lower), r(0x1c80, 0x1c88, .lower), r(0x1c8a, 0x1c8a, .lower), r(0x1d00, 0x1d2b, .lower),
        r(0x1d6b, 0x1d77, .lower), r(0x1d79, 0x1d9a, .lower), r(0x1e96, 0x1e9d, .lower), r(0x1f00, 0x1f07, .lower),
        r(0x1f10, 0x1f15, .lower), r(0x1f20, 0x1f27, .lower), r(0x1f30, 0x1f37, .lower), r(0x1f40, 0x1f45, .lower),
        r(0x1f50, 0x1f57, .lower), r(0x1f60, 0x1f67, .lower), r(0x1f70, 0x1f7d, .lower), r(0x1f80, 0x1f87, .lower),
        r(0x1f90, 0x1f97, .lower), r(0x1fa0, 0x1fa7, .lower), r(0x1fb0, 0x1fb4, .lower), r(0x1fb6, 0x1fb7, .lower),
        r(0x1fbe, 0x1fbe, .lower), r(0x1fc2, 0x1fc4, .lower), r(0x1fc6, 0x1fc7, .lower), r(0x1fd0, 0x1fd3, .lower),
        r(0x1fd6, 0x1fd7, .lower), r(0x1fe0, 0x1fe7, .lower), r(0x1ff2, 0x1ff4, .lower), r(0x1ff6, 0x1ff7, .lower),
        r(0x210a, 0x210a, .lower), r(0x210e, 0x210f, .lower), r(0x2113, 0x2113, .lower), r(0x212f, 0x212f, .lower),
        r(0x2134, 0x2134, .lower), r(0x2139, 0x2139, .lower), r(0x213c, 0x213d, .lower), r(0x2146, 0x2149, .lower),
        r(0x214e, 0x214e, .lower), r(0x2184, 0x2184, .lower), r(0x2c30, 0x2c5f, .lower), r(0x2c65, 0x2c66, .lower),
        r(0x2c77, 0x2c7b, .lower), r(0x2ce4, 0x2ce4, .lower), r(0x2cf3, 0x2cf3, .lower), r(0x2d00, 0x2d25, .lower),
        r(0x2d27, 0x2d27, .lower), r(0x2d2d, 0x2d2d, .lower), r(0xa730, 0xa731, .lower), r(0xa771, 0xa778, .lower),
        r(0xa794, 0xa795, .lower), r(0xa7af, 0xa7af, .lower), r(0xa7f6, 0xa7f6, .lower), r(0xa7fa, 0xa7fa, .lower),
        r(0xab30, 0xab5a, .lower), r(0xab60, 0xab68, .lower), r(0xab70, 0xabbf, .lower), r(0xfb00, 0xfb06, .lower),
        r(0xfb13, 0xfb17, .lower), r(0xff41, 0xff5a, .lower), r(0x10428, 0x1044f, .lower), r(0x104d8, 0x104fb, .lower),
        r(0x10597, 0x105a1, .lower), r(0x105a3, 0x105b1, .lower), r(0x105b3, 0x105b9, .lower), r(0x105bb, 0x105bc, .lower),
        r(0x10cc0, 0x10cf2, .lower), r(0x10d70, 0x10d85, .lower), r(0x118c0, 0x118df, .lower), r(0x16e60, 0x16e7f, .lower),
        r(0x16ebb, 0x16ed3, .lower), r(0x1d41a, 0x1d433, .lower), r(0x1d44e, 0x1d454, .lower), r(0x1d456, 0x1d467, .lower),
        r(0x1d482, 0x1d49b, .lower), r(0x1d4b6, 0x1d4b9, .lower), r(0x1d4bb, 0x1d4bb, .lower), r(0x1d4bd, 0x1d4c3, .lower),
        r(0x1d4c5, 0x1d4cf, .lower), r(0x1d4ea, 0x1d503, .lower), r(0x1d51e, 0x1d537, .lower), r(0x1d552, 0x1d56b, .lower),
        r(0x1d586, 0x1d59f, .lower), r(0x1d5ba, 0x1d5d3, .lower), r(0x1d5ee, 0x1d607, .lower), r(0x1d622, 0x1d63b, .lower),
        r(0x1d656, 0x1d66f, .lower), r(0x1d68a, 0x1d6a5, .lower), r(0x1d6c2, 0x1d6da, .lower), r(0x1d6dc, 0x1d6e1, .lower),
        r(0x1d6fc, 0x1d714, .lower), r(0x1d716, 0x1d71b, .lower), r(0x1d736, 0x1d74e, .lower), r(0x1d750, 0x1d755, .lower),
        r(0x1d770, 0x1d788, .lower), r(0x1d78a, 0x1d78f, .lower), r(0x1d7aa, 0x1d7c2, .lower), r(0x1d7c4, 0x1d7c9, .lower),
        r(0x1d7cb, 0x1d7cb, .lower), r(0x1df00, 0x1df09, .lower), r(0x1df0b, 0x1df1e, .lower), r(0x1df25, 0x1df2a, .lower),
        r(0x1e922, 0x1e943, .lower),
        // Alternating even=Lu / odd=Ll
        r(0x100, 0x137, .even_upper), r(0x149, 0x178, .even_upper), r(0x183, 0x186, .even_upper), r(0x1a1, 0x1a6, .even_upper),
        r(0x1ab, 0x1ae, .even_upper), r(0x1dd, 0x1ef, .even_upper), r(0x1f3, 0x1f6, .even_upper), r(0x1f9, 0x233, .even_upper),
        r(0x247, 0x24f, .even_upper), r(0x370, 0x373, .even_upper), r(0x3d8, 0x3ef, .even_upper), r(0x460, 0x481, .even_upper),
        r(0x48a, 0x4c0, .even_upper), r(0x4cf, 0x52f, .even_upper), r(0x1e00, 0x1e95, .even_upper), r(0x1e9e, 0x1eff, .even_upper),
        r(0x2c60, 0x2c62, .even_upper), r(0x2c71, 0x2c73, .even_upper), r(0x2c81, 0x2ce3, .even_upper), r(0xa640, 0xa66d, .even_upper),
        r(0xa680, 0xa69b, .even_upper), r(0xa722, 0xa72f, .even_upper), r(0xa732, 0xa76f, .even_upper), r(0xa77e, 0xa787, .even_upper),
        r(0xa790, 0xa793, .even_upper), r(0xa796, 0xa7aa, .even_upper), r(0xa7b5, 0xa7c4, .even_upper), r(0xa7cc, 0xa7dc, .even_upper),
        // Alternating odd=Lu / even=Ll
        r(0x138, 0x148, .odd_upper), r(0x179, 0x17e, .odd_upper), r(0x187, 0x189, .odd_upper), r(0x1a7, 0x1aa, .odd_upper),
        r(0x1af, 0x1b1, .odd_upper), r(0x1b4, 0x1b7, .odd_upper), r(0x1cc, 0x1dc, .odd_upper), r(0x241, 0x243, .odd_upper),
        r(0x3f7, 0x3f9, .odd_upper), r(0x4c1, 0x4ce, .odd_upper), r(0x2c67, 0x2c6d, .odd_upper), r(0x2c74, 0x2c76, .odd_upper),
        r(0x2ceb, 0x2cee, .odd_upper), r(0xa779, 0xa77d, .odd_upper), r(0xa78b, 0xa78e, .odd_upper), r(0xa7c8, 0xa7cb, .odd_upper),
    };
    // zig fmt: on
    @setEvalBranchQuota(200_000);
    std.mem.sort(CaseRange, &raw, {}, struct {
        fn lessThan(_: void, a: CaseRange, b: CaseRange) bool {
            return a.first < b.first;
        }
    }.lessThan);
    for (1..raw.len) |idx| {
        if (raw[idx - 1].last >= raw[idx].first) @compileError("overlapping o200k case_ranges");
    }
    break :blk raw;
};

fn letterCase(cp: u21) Kind {
    var lo: usize = 0;
    var hi: usize = case_ranges.len;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        const e = case_ranges[mid];
        if (cp < e.first) {
            hi = mid;
        } else if (cp > e.last) {
            lo = mid + 1;
        } else {
            return switch (e.mode) {
                .upper => .upper,
                .lower => .lower,
                .even_upper => if (cp & 1 == 0) .upper else .lower,
                .odd_upper => if (cp & 1 == 1) .upper else .lower,
            };
        }
    }
    return .uncased;
}

const testing = std.testing;

fn expectPieces(input: []const u8, expected: []const []const u8) !void {
    var words: std.ArrayList([]const u8) = .empty;
    defer words.deinit(testing.allocator);
    try preTokenize(testing.allocator, input, &words);
    try testing.expectEqual(expected.len, words.items.len);
    for (expected, words.items) |e, a| try testing.expectEqualStrings(e, a);
}

test "o200k pre-tokenizer: CamelCase, attached contractions, left-aligned digits, URLs, marks, whitespace" {
    try expectPieces("", &.{});
    try expectPieces("HelloWorld", &.{ "Hello", "World" });
    try expectPieces("don't I'm ABC's 中文's 中文ABC's", &.{ "don't", " I'm", " ABC's", " 中文's", " 中文", "ABC's" });
    try expectPieces("a'RE a'r a're's 's", &.{ "a'RE", " a", "'r", " a're", "'s", " '", "s" });
    try expectPieces("A'S A'RE a'll a'd a'\u{017f} A'\u{017f}", &.{ "A'S", " A'RE", " a'll", " a'd", " a'\u{017f}", " A'\u{017f}" });
    try expectPieces("1234567 12 123 1234", &.{ "123", "456", "7", " ", "12", " ", "123", " ", "123", "4" });
    try expectPieces("https://example.com/a/b/c/", &.{ "https", "://", "example", ".com", "/a", "/b", "/c", "/" });
    try expectPieces("!/\n//  a   ", &.{ "!/\n//", " ", " a", "   " });
    try expectPieces("  \n  a", &.{ "  \n", " ", " a" });
    try expectPieces(" \u{0301}A", &.{ " \u{0301}", "A" });
    try expectPieces("\u{0301}ABC", &.{ "\u{0301}", "ABC" });
    try expectPieces("\u{0301}a", &.{"\u{0301}a"});
    try expectPieces("\u{0301}!", &.{ "\u{0301}", "!" });
    try expectPieces("!\u{0301}", &.{"!\u{0301}"});
    try expectPieces("A\u{0301}B A\u{0301}b \u{0295}Aa", &.{ "A\u{0301}", "B", " A\u{0301}b", " \u{0295}", "Aa" });
    try expectPieces(
        "<atem:function_calls>\n<atem:invoke name=\"read_file\">",
        &.{ "<atem", ":function", "_calls", ">\n", "<atem", ":invoke", " name", "=\"", "read", "_file", "\">" },
    );

    // Malformed UTF-8 must terminate cleanly and preserve exact byte concatenation.
    for ([_][]const u8{ "\xff", "\xc0\xaf", "\xe2\x82", "\xed\xa0\x80", "hi\xffworld", " \xffA", "\xff\r\n/" }) |bad| {
        var words: std.ArrayList([]const u8) = .empty;
        defer words.deinit(testing.allocator);
        try preTokenize(testing.allocator, bad, &words);
        var joined: std.ArrayList(u8) = .empty;
        defer joined.deinit(testing.allocator);
        for (words.items) |w| {
            try testing.expect(w.len > 0);
            try joined.appendSlice(testing.allocator, w);
        }
        try testing.expectEqualSlices(u8, bad, joined.items);
    }
}
