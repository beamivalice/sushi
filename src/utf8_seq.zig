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
    var i: usize = 0;
    while (i < input.len) {
        const seq = utf8Next(input, i);
        try clean.appendSlice(allocator, if (seq.valid) input[i..seq.end] else "\u{FFFD}");
        i = seq.end;
    }
    return clean.toOwnedSlice(allocator);
}

const testing = std.testing;

test "decode: a whole sequence is its code point, a cut or malformed one is null" {
    try testing.expectEqual(@as(?u21, 'a'), decode("a"));
    try testing.expectEqual(@as(?u21, 0xE4), decode("\xc3\xa4"));
    try testing.expectEqual(@as(?u21, 0x4E2D), decode("\xe4\xb8\xad"));
    try testing.expectEqual(@as(?u21, 0x1F600), decode("\xf0\x9f\x98\x80"));
    for ([_][]const u8{ "", "\xc3", "\xe4\xb8", "\xf0\x9f\x98", "\xe4\xb8\xad\xad", "\x80", "\xc3\x28", "\xc0\x80", "\xed\xa0\x80" }) |bad| {
        try testing.expectEqual(@as(?u21, null), decode(bad));
    }
}
