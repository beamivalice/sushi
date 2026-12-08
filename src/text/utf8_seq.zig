//! The one decode of a UTF-8 sequence from a slice: `std.unicode.utf8Decode` is `unreachable` when the slice is
//! shorter than its lead byte announces (a character cut by a segment end), so nothing else calls it (lint
//! `utf8-decode-raw`).
const std = @import("std");

/// The code point of `seq`, which must be exactly one whole sequence; null for anything else.
pub fn decode(seq: []const u8) ?u21 {
    if (seq.len == 0) return null;
    const want = std.unicode.utf8ByteSequenceLength(seq[0]) catch return null;
    if (seq.len != want) return null;
    return std.unicode.utf8Decode(seq) catch null;
}

/// One UTF-8 sequence starting at `i`: `valid` = well-formed, else `end` is the maximal
/// subpart to replace with U+FFFD (a character split across two tokens costs ONE replacement).
pub const Utf8Seq = struct { end: usize, valid: bool };

pub fn utf8Next(s: []const u8, i: usize) Utf8Seq {
    const len = std.unicode.utf8ByteSequenceLength(s[i]) catch return .{ .end = i + 1, .valid = false };
    if (i + len <= s.len and std.unicode.utf8ValidateSlice(s[i .. i + len])) return .{ .end = i + len, .valid = true };
    var j = i + 1;
    while (j < s.len and j < i + len and s[j] & 0xC0 == 0x80) j += 1;
    return .{ .end = j, .valid = false };
}

/// The lossy view of bytes that are not valid UTF-8: one U+FFFD per invalid sequence.
/// A token is a BPE fragment, so ANY string built from model bytes can end mid-character;
/// raw, that makes a response body unparseable and a prompt render fall back silently.
pub fn utf8Sanitize(allocator: std.mem.Allocator, input: []const u8) ![]u8 {
    var clean = std.ArrayList(u8).empty;
    errdefer clean.deinit(allocator);
    if (input.len > 0) try clean.ensureTotalCapacityPrecise(allocator, input.len);

    const V16 = @Vector(16, u8);
    const high_bit: V16 = @splat(0x80);

    var i: usize = 0;
    while (i < input.len) {
        if (input[i] >= 0x80) {
            const seq = utf8Next(input, i);
            const slice = if (seq.valid) input[i..seq.end] else blk: {
                @branchHint(.unlikely);
                break :blk "\u{FFFD}";
            };
            try clean.appendSlice(allocator, slice);
            i = seq.end;
            continue;
        }
        const run_start = i;
        while (i + 16 <= input.len) {
            const v: V16 = input[i..][0..16].*;
            const non_ascii = v >= high_bit;
            if (std.simd.firstTrue(non_ascii)) |lane| {
                @branchHint(.unlikely);
                i += lane;
                break;
            }
            i += 16;
        }
        while (i < input.len and input[i] < 0x80) : (i += 1) {}
        try clean.appendSlice(allocator, input[run_start..i]);
    }
    return clean.toOwnedSlice(allocator);
}

const testing = std.testing;

fn utf8SanitizeScalarRef(allocator: std.mem.Allocator, input: []const u8) ![]u8 {
    var clean = std.ArrayList(u8).empty;
    errdefer clean.deinit(allocator);
    var i: usize = 0;
    while (i < input.len) {
        const seq = utf8Next(input, i);
        try clean.appendSlice(allocator, if (seq.valid) input[i..seq.end] else "\u{FFFD}");
        i = seq.end;
    }
    return clean.toOwnedSlice(allocator);
}

fn expectSanitizeParity(input: []const u8) !void {
    const expected = try utf8SanitizeScalarRef(testing.allocator, input);
    defer testing.allocator.free(expected);
    const actual = try utf8Sanitize(testing.allocator, input);
    defer testing.allocator.free(actual);
    try testing.expectEqualSlices(u8, expected, actual);
}

test "decode: a whole sequence is its code point, a cut or malformed one is null" {
    try testing.expectEqual(@as(?u21, 'a'), decode("a"));
    try testing.expectEqual(@as(?u21, 0xE4), decode("\xc3\xa4"));
    try testing.expectEqual(@as(?u21, 0x4E2D), decode("\xe4\xb8\xad"));
    try testing.expectEqual(@as(?u21, 0x1F600), decode("\xf0\x9f\x98\x80"));
    for ([_][]const u8{ "", "\xc3", "\xe4\xb8", "\xf0\x9f\x98", "\xe4\xb8\xad\xad", "\x80", "\xc3\x28", "\xc0\x80", "\xed\xa0\x80" }) |bad| {
        try testing.expectEqual(@as(?u21, null), decode(bad));
    }
}

test "utf8Sanitize: parity across pure ASCII lengths" {
    const lengths = [_]usize{ 0, 1, 3, 7, 8, 15, 16, 17, 31, 32, 33, 64, 257 };
    var buf: [257]u8 = undefined;
    for (&buf, 0..) |*b, idx| b.* = @intCast(idx % 0x80);
    for (lengths) |len| {
        try expectSanitizeParity(buf[0..len]);
        const out = try utf8Sanitize(testing.allocator, buf[0..len]);
        defer testing.allocator.free(out);
        try testing.expectEqualSlices(u8, buf[0..len], out);
    }
}

test "utf8Sanitize: valid multi-byte UTF-8 at every lane offset and straddling 16-byte boundaries" {
    const seqs = [_][]const u8{
        "\xc3\xa9", // 2-byte U+00E9
        "\xe4\xb8\xad", // 3-byte U+4E2D
        "\xf0\x9f\x98\x80", // 4-byte U+1F600
    };
    const lengths = [_]usize{ 0, 1, 3, 7, 8, 15, 16, 17, 31, 32, 33, 64, 257 };
    var buf: [280]u8 = undefined;

    for (seqs) |seq| {
        // Place valid UTF-8 at every lane offset 0..15 in chunk 0 and chunk 1 (straddling 16 & 32).
        for (0..16) |lane| {
            @memset(&buf, 'a');
            @memcpy(buf[lane .. lane + seq.len], seq);
            try expectSanitizeParity(buf[0 .. lane + seq.len]);
            try expectSanitizeParity(buf[0 .. 16 + seq.len]);
            try expectSanitizeParity(buf[0..33]);

            @memset(&buf, 'b');
            @memcpy(buf[16 + lane .. 16 + lane + seq.len], seq);
            try expectSanitizeParity(buf[0..36]);
            try expectSanitizeParity(buf[0..64]);
        }
        // Repeated sequences truncated to every tested length (may cut mid-sequence at tail).
        var pos: usize = 0;
        while (pos < buf.len) {
            const take = @min(seq.len, buf.len - pos);
            @memcpy(buf[pos .. pos + take], seq[0..take]);
            pos += take;
        }
        for (lengths) |len| {
            try expectSanitizeParity(buf[0..len]);
        }
    }
}

test "utf8Sanitize: invalid UTF-8 sequences at every lane offset and tail" {
    const bads = [_][]const u8{
        "\x80", // orphan continuation
        "\xff", // invalid lead
        "\xc3", // truncated 2-byte
        "\xe4\xb8", // truncated 3-byte
        "\xf0\x9f\x98", // truncated 4-byte
        "\xc0\x80", // overlong 2-byte
        "\xed\xa0\x80", // UTF-16 surrogate
        "\xf4\x90\x80\x80", // > U+10FFFF (4 bytes -> 3-byte U+FFFD)
    };
    const lengths = [_]usize{ 1, 3, 7, 8, 15, 16, 17, 31, 32, 33, 64, 257 };
    var buf: [280]u8 = undefined;

    for (bads) |bad| {
        for (0..16) |lane| {
            // In first chunk and straddling 16-byte boundary.
            @memset(&buf, 'x');
            @memcpy(buf[lane .. lane + bad.len], bad);
            try expectSanitizeParity(buf[0 .. lane + bad.len]);
            try expectSanitizeParity(buf[0 .. 16 + bad.len]);
            try expectSanitizeParity(buf[0..35]);

            // In second chunk (after a pure-ASCII SIMD chunk).
            @memset(&buf, 'y');
            @memcpy(buf[16 + lane .. 16 + lane + bad.len], bad);
            try expectSanitizeParity(buf[0..36]);
        }
        // Invalid sequence placed right at the tail for every tested length.
        for (lengths) |len| {
            @memset(buf[0..len], 'z');
            const take = @min(bad.len, len);
            @memcpy(buf[len - take .. len], bad[0..take]);
            try expectSanitizeParity(buf[0..len]);
        }
    }

    // Deterministic mixed corpus across all required lengths.
    var seed: u32 = 0x1234_5678;
    for (&buf) |*b| {
        seed = seed *% 1664525 +% 1013904223;
        b.* = if ((seed >> 24) < 200) @intCast((seed >> 16) % 0x80) else @intCast(seed >> 24);
    }
    for ([_]usize{ 0, 1, 3, 7, 8, 15, 16, 17, 31, 32, 33, 64, 257 }) |len| {
        try expectSanitizeParity(buf[0..len]);
    }
}
