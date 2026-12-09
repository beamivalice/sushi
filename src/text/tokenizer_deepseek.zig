//! DeepSeek-V4.x pre-tokenizer, which Hy4-Flash's tokenizer.json spells the same: the three isolating Splits, in order, each applied to
//! the pieces the one before left. A piece never crosses a run's edge, so a `\s+(?!\S)` at the end of a piece
//! sees the end of input (`"x  1"` keeps its two spaces whole).
const std = @import("std");
const builtin = @import("builtin");
const utf8_seq = @import("utf8_seq.zig");
const uni = @import("tokenizer_unicode.zig");
const pretok_json = @import("pretok_json.zig");

pub const digits_regex = "\\p{N}{1,3}";
pub const cjk_regex = "[\u{4e00}-\u{9fa5}\u{3040}-\u{309f}\u{30a0}-\u{30ff}]+";
pub const main_regex = "[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+| ?[\\p{P}\\p{S}]+[\r\n]*|\\s*[\r\n]+|\\s+(?!\\S)|\\s+";

/// The chat face's `pretokenizer` for every arch whose tokenizer.json spells this grammar (DeepSeek-V4.1, Hy4-Flash).
pub const face = struct {
    pub const name = "deepseek";
    pub const split = preTokenize;

    /// V4.x's `Sequence`: its three Splits (digits, CJK, the punctuation grammar), each isolated, then a ByteLevel
    /// that does not split. Only that exact spelling is read as the grammar `tokenizer_deepseek` runs.
    pub fn matches(pre_tokenizer: std.json.Value) bool {
        if (pre_tokenizer != .object) return false;
        const list = pre_tokenizer.object.get("pretokenizers") orelse return false;
        if (list != .array or list.array.items.len != 4) return false;
        const regexes = [_][]const u8{ digits_regex, cjk_regex, main_regex };
        for (regexes, list.array.items[0..3]) |want, node| {
            if (node != .object) return false;
            const rx = pretok_json.splitRegexOf(node) orelse return false;
            const behavior = node.object.get("behavior") orelse return false;
            const invert = node.object.get("invert") orelse return false;
            if (!std.mem.eql(u8, rx, want) or behavior != .string or !std.mem.eql(u8, behavior.string, "Isolated") or invert != .bool or invert.bool) return false;
        }
        const byte_level = list.array.items[3];
        if (byte_level != .object) return false;
        const ty = byte_level.object.get("type") orelse return false;
        if (ty != .string or !std.mem.eql(u8, ty.string, "ByteLevel")) return false;
        const use_regex = byte_level.object.get("use_regex") orelse return false;
        return use_regex == .bool and !use_regex.bool;
    }
};

const Cp = struct { cp: u21, len: usize };

/// An invalid byte is its own one-byte codepoint of no class.
fn decode(text: []const u8, i: usize) ?Cp {
    if (i >= text.len) return null;
    const n = std.unicode.utf8ByteSequenceLength(text[i]) catch return .{ .cp = 0xFFFD, .len = 1 };
    if (i + n > text.len) return .{ .cp = 0xFFFD, .len = 1 };
    const cp = utf8_seq.decode(text[i .. i + n]) orelse return .{ .cp = 0xFFFD, .len = 1 };
    return .{ .cp = cp, .len = n };
}

fn isNumber(cp: u21) bool {
    return uni.category(cp) == .number;
}

fn isCjk(cp: u21) bool {
    return cp >= 0x4E00 and cp <= 0x9FA5 or cp >= 0x3040 and cp <= 0x30FF;
}

fn isAsciiPunct(cp: u21) bool {
    return cp >= 0x21 and cp <= 0x2F or cp >= 0x3A and cp <= 0x40 or cp >= 0x5B and cp <= 0x60 or cp >= 0x7B and cp <= 0x7E;
}

fn isAsciiLetter(cp: u21) bool {
    return cp >= 'a' and cp <= 'z' or cp >= 'A' and cp <= 'Z';
}

fn isPunctOrSymbol(cp: u21) bool {
    return switch (uni.category(cp)) {
        .punct, .symbol => true,
        else => false,
    };
}

fn isLetterOrMark(cp: u21) bool {
    return switch (uni.category(cp)) {
        .letter, .mark => true,
        else => false,
    };
}

fn isNewline(cp: u21) bool {
    return cp == '\r' or cp == '\n';
}

const V16 = @Vector(16, u8);
const V32 = @Vector(32, u8);

inline fn maskOf(v: @Vector(16, bool)) u16 {
    const raw: u16 = @bitCast(v);
    return if (comptime builtin.cpu.arch.endian() == .big) @bitReverse(raw) else raw;
}

/// First index `>= start` holding an ASCII digit (`0-9`) or a non-ASCII byte (`>= 0x80`), else `text.len`.
fn findNextDigitOrNonAscii(text: []const u8, start: usize) usize {
    const hi_bit: V16 = @splat(0x80);
    const lo_0: V16 = @splat('0');
    const dig_span: V16 = @splat(10);
    var i = start;
    while (i + 16 <= text.len) : (i += 16) {
        const v: V16 = text[i..][0..16].*;
        const hit = maskOf(v >= hi_bit) | maskOf((v -% lo_0) < dig_span);
        if (hit != 0) return i + @ctz(hit);
    }
    while (i < text.len) : (i += 1) {
        const b = text[i];
        if (b >= 0x80 or (b >= '0' and b <= '9')) return i;
    }
    return text.len;
}

/// First index `>= start` holding a non-ASCII byte (`>= 0x80`), else `text.len`.
fn findNextNonAscii(text: []const u8, start: usize) usize {
    const hi16: V16 = @splat(0x80);
    var i = start;
    while (i + 32 <= text.len) : (i += 32) {
        const v: V32 = text[i..][0..32].*;
        if (@reduce(.Max, v) >= 0x80) {
            const lo: V16 = text[i..][0..16].*;
            const lo_mask = maskOf(lo >= hi16);
            if (lo_mask != 0) return i + @ctz(lo_mask);
            const hi: V16 = text[i + 16 ..][0..16].*;
            return i + 16 + @ctz(maskOf(hi >= hi16));
        }
    }
    if (i + 16 <= text.len) {
        const v: V16 = text[i..][0..16].*;
        const m = maskOf(v >= hi16);
        if (m != 0) return i + @ctz(m);
        i += 16;
    }
    while (i < text.len) : (i += 1) {
        if (text[i] >= 0x80) return i;
    }
    return text.len;
}

/// End of the contiguous `[A-Za-z]*` run starting at `start`.
fn scanAsciiLetters(text: []const u8, start: usize) usize {
    const bit20: V16 = @splat(0x20);
    const lo_a: V16 = @splat('a');
    const alpha_span: V16 = @splat(26);
    var i = start;
    while (i + 16 <= text.len) : (i += 16) {
        const v: V16 = text[i..][0..16].*;
        const alpha = maskOf(((v | bit20) -% lo_a) < alpha_span);
        if (alpha != 0xFFFF) return i + @ctz(~alpha);
    }
    while (i < text.len and isAsciiLetter(text[i])) : (i += 1) {}
    return i;
}

/// End of the contiguous `[\p{L}\p{M}]*` run starting at `start`.
fn scanLetterOrMark(text: []const u8, start: usize) usize {
    var end = scanAsciiLetters(text, start);
    while (end < text.len) {
        if (text[end] < 0x80) {
            if (!isAsciiLetter(text[end])) break;
            end = scanAsciiLetters(text, end + 1);
            continue;
        }
        const c = decode(text, end) orelse break;
        if (!isLetterOrMark(c.cp)) break;
        end += c.len;
    }
    return end;
}

/// End of the contiguous ASCII punctuation/symbol run starting at `start`.
fn scanAsciiPunct(text: []const u8, start: usize) usize {
    const lo_vis: V16 = @splat(0x21);
    const vis_span: V16 = @splat(0x7E - 0x21 + 1);
    const bit20: V16 = @splat(0x20);
    const lo_a: V16 = @splat('a');
    const alpha_span: V16 = @splat(26);
    const lo_0: V16 = @splat('0');
    const dig_span: V16 = @splat(10);
    var i = start;
    while (i + 16 <= text.len) : (i += 16) {
        const v: V16 = text[i..][0..16].*;
        const is_vis = maskOf((v -% lo_vis) < vis_span);
        const is_alpha = maskOf(((v | bit20) -% lo_a) < alpha_span);
        const is_dig = maskOf((v -% lo_0) < dig_span);
        const is_punct = is_vis & ~(is_alpha | is_dig);
        if (is_punct != 0xFFFF) return i + @ctz(~is_punct);
    }
    while (i < text.len and isAsciiPunct(text[i])) : (i += 1) {}
    return i;
}

/// End of the contiguous `[\p{P}\p{S}]*` run starting at `start`.
fn scanPunctOrSymbol(text: []const u8, start: usize) usize {
    var end = scanAsciiPunct(text, start);
    while (end < text.len) {
        if (text[end] < 0x80) {
            if (!isAsciiPunct(text[end])) break;
            end = scanAsciiPunct(text, end + 1);
            continue;
        }
        const c = decode(text, end) orelse break;
        if (!isPunctOrSymbol(c.cp)) break;
        end += c.len;
    }
    return end;
}

/// `[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+`
fn matchPunctThenLetters(text: []const u8, i: usize) ?usize {
    if (i >= text.len) return null;
    const b0 = text[i];
    if (b0 >= 0x80 or !isAsciiPunct(b0)) return null;
    const end = scanAsciiLetters(text, i + 1);
    return if (end > i + 1) end else null;
}

/// `[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+`: the optional lead is tried first, then dropped.
fn matchWord(text: []const u8, i: usize) ?usize {
    if (i >= text.len) return null;
    const b0 = text[i];
    if (b0 < 0x80) {
        if (b0 != '\r' and b0 != '\n' and !isAsciiLetter(b0) and !isAsciiPunct(b0)) {
            const end = scanLetterOrMark(text, i + 1);
            if (end > i + 1) return end;
        }
        const end = scanLetterOrMark(text, i);
        return if (end > i) end else null;
    }
    const first = decode(text, i) orelse return null;
    if (!isNewline(first.cp) and uni.category(first.cp) != .letter and !isPunctOrSymbol(first.cp)) {
        const end = scanLetterOrMark(text, i + first.len);
        if (end > i + first.len) return end;
    }
    const end = scanLetterOrMark(text, i);
    return if (end > i) end else null;
}

/// ` ?[\p{P}\p{S}]+[\r\n]*`
fn matchPunctRun(text: []const u8, i: usize) ?usize {
    var end = i;
    if (end < text.len and text[end] == ' ') end += 1;
    const body = end;
    end = scanPunctOrSymbol(text, end);
    if (end == body) return null;
    while (end < text.len and (text[end] == '\r' or text[end] == '\n')) end += 1;
    return end;
}

/// The end of the whitespace run at `i`, and where its last codepoint starts.
fn whitespaceRun(text: []const u8, i: usize) struct { end: usize, last: usize, newline_end: ?usize } {
    var end = i;
    var last = i;
    var newline_end: ?usize = null;
    const sp: V16 = @splat(' ');
    const tab: V16 = @splat(0x09);
    const ctl_span: V16 = @splat(5); // 0x09..0x0D
    const cr: V16 = @splat('\r');
    const lf: V16 = @splat('\n');
    while (end + 16 <= text.len) {
        const v: V16 = text[end..][0..16].*;
        const ws_mask = maskOf(v == sp) | maskOf((v -% tab) < ctl_span);
        const nl_mask = maskOf(v == cr) | maskOf(v == lf);
        if (ws_mask == 0xFFFF) {
            last = end + 15;
            if (nl_mask != 0) newline_end = end + (16 - @as(usize, @clz(nl_mask)));
            end += 16;
            continue;
        }
        const run_len: usize = @ctz(~ws_mask);
        if (run_len > 0) {
            last = end + run_len - 1;
            const prefix_nl = nl_mask & ((@as(u16, 1) << @intCast(run_len)) - 1);
            if (prefix_nl != 0) newline_end = end + (16 - @as(usize, @clz(prefix_nl)));
            end += run_len;
        }
        if (text[end] < 0x80) return .{ .end = end, .last = last, .newline_end = newline_end };
        break;
    }
    while (end < text.len) {
        const b = text[end];
        if (b < 0x80) {
            if (b != ' ' and (b < 0x09 or b > 0x0D)) break;
            last = end;
            end += 1;
            if (b == '\r' or b == '\n') newline_end = end;
            continue;
        }
        const c = decode(text, end) orelse break;
        if (!uni.whitespace(c.cp)) break;
        last = end;
        end += c.len;
        if (isNewline(c.cp)) newline_end = end;
    }
    return .{ .end = end, .last = last, .newline_end = newline_end };
}

fn matchMain(text: []const u8, i: usize) ?usize {
    if (matchPunctThenLetters(text, i)) |e| return e;
    if (matchWord(text, i)) |e| return e;
    if (matchPunctRun(text, i)) |e| return e;
    const run = whitespaceRun(text, i);
    if (run.end == i) return null;
    // `\s*[\r\n]+` ends after the run's last newline; `\s+(?!\S)` gives its last codepoint to what follows.
    if (run.newline_end) |e| return e;
    if (run.end == text.len) return run.end;
    if (run.last > i) return run.last;
    return run.end;
}

fn mainPieces(allocator: std.mem.Allocator, piece: []const u8, words: *std.ArrayList([]const u8)) !void {
    var i: usize = 0;
    var gap: ?usize = null;
    while (i < piece.len) {
        if (matchMain(piece, i)) |end| {
            if (gap) |g| try words.append(allocator, piece[g..i]);
            gap = null;
            try words.append(allocator, piece[i..end]);
            i = end;
        } else {
            if (gap == null) gap = i;
            i += (decode(piece, i) orelse break).len;
        }
    }
    if (gap) |g| try words.append(allocator, piece[g..]);
}

const Range = struct { start: usize, end: usize };

/// `\p{N}{1,3}` isolated: groups of up to three digits and the text between them.
fn digitPieces(allocator: std.mem.Allocator, text: []const u8, out: *std.ArrayList(Range)) !void {
    var i: usize = 0;
    var gap: usize = 0;
    while (i < text.len) {
        i = findNextDigitOrNonAscii(text, i);
        if (i >= text.len) break;
        if (text[i] < 0x80) {
            if (gap < i) try out.append(allocator, .{ .start = gap, .end = i });
            const start = i;
            i += 1;
            var taken: usize = 1;
            while (taken < 3 and i < text.len) : (taken += 1) {
                const nb = text[i];
                if (nb < 0x80) {
                    if (nb < '0' or nb > '9') break;
                    i += 1;
                } else {
                    const d = decode(text, i) orelse break;
                    if (!isNumber(d.cp)) break;
                    i += d.len;
                }
            }
            try out.append(allocator, .{ .start = start, .end = i });
            gap = i;
        } else {
            const c = decode(text, i) orelse break;
            if (!isNumber(c.cp)) {
                i += c.len;
                continue;
            }
            if (gap < i) try out.append(allocator, .{ .start = gap, .end = i });
            const start = i;
            i += c.len;
            var taken: usize = 1;
            while (taken < 3) : (taken += 1) {
                const d = decode(text, i) orelse break;
                if (!isNumber(d.cp)) break;
                i += d.len;
            }
            try out.append(allocator, .{ .start = start, .end = i });
            gap = i;
        }
    }
    if (gap < text.len) try out.append(allocator, .{ .start = gap, .end = text.len });
}

/// The CJK class isolated: each run whole, and the text between runs.
fn cjkPieces(allocator: std.mem.Allocator, text: []const u8, base: usize, out: *std.ArrayList(Range)) !void {
    var i: usize = 0;
    var start: usize = 0;
    var in_run = false;
    while (i < text.len) {
        if (!in_run) {
            i = findNextNonAscii(text, i);
            if (i >= text.len) break;
        } else if (text[i] < 0x80) {
            if (i > start) {
                try out.append(allocator, .{ .start = base + start, .end = base + i });
                start = i;
            }
            in_run = false;
            i += 1;
            continue;
        }
        const c = decode(text, i) orelse break;
        const cjk = isCjk(c.cp);
        if (cjk != in_run and i > start) {
            try out.append(allocator, .{ .start = base + start, .end = base + i });
            start = i;
        }
        in_run = cjk;
        i += c.len;
    }
    if (start < text.len) try out.append(allocator, .{ .start = base + start, .end = base + text.len });
}

pub fn preTokenize(allocator: std.mem.Allocator, text: []const u8, words: *std.ArrayList([]const u8)) !void {
    var first: std.ArrayList(Range) = .empty;
    defer first.deinit(allocator);
    try digitPieces(allocator, text, &first);
    var second: std.ArrayList(Range) = .empty;
    defer second.deinit(allocator);
    for (first.items) |r| try cjkPieces(allocator, text[r.start..r.end], r.start, &second);
    for (second.items) |r| try mainPieces(allocator, text[r.start..r.end], words);
}

const testing = std.testing;

fn expectPieces(input: []const u8, expected: []const []const u8) !void {
    var words: std.ArrayList([]const u8) = .empty;
    defer words.deinit(testing.allocator);
    try preTokenize(testing.allocator, input, &words);
    try testing.expectEqual(expected.len, words.items.len);
    for (expected, words.items) |e, a| try testing.expectEqualStrings(e, a);
}

// The expected pieces are HF `tokenizers`' for the three Splits as the release ships them
// (`Sequence` of `Split(..., "isolated")`, no ByteLevel).
test "deepseek pre-tokenizer: digits, CJK and the punctuation grammar split as HF's Splits do" {
    try expectPieces("Hello world", &.{ "Hello", " world" });
    try expectPieces("x  1", &.{ "x", "  ", "1" });
    try expectPieces("12345 + 6789", &.{ "123", "45", " +", " ", "678", "9" });
    try expectPieces("foo.bar(baz)_qux", &.{ "foo", ".bar", "(baz", ")_", "qux" });
    try expectPieces("a\n\n  b", &.{ "a", "\n\n", " ", " b" });
    try expectPieces("天气 怎么样？今天は晴れです。", &.{ "天气", " ", "怎么样", "？", "今天は晴れです", "。" });
    try expectPieces("زار موسى عيسى ١٢٣", &.{ "زار", " موسى", " عيسى", " ", "١٢٣" });
    try expectPieces("$100, 50% off!!!", &.{ "$", "100", ",", " ", "50", "%", " off", "!!!" });
    try expectPieces("  indented\n", &.{ " ", " indented", "\n" });
    try expectPieces("a.привет b_c", &.{ "a", ".", "привет", " b", "_c" });
    try expectPieces("\u{200b}\u{200b}x", &.{ "\u{200b}", "\u{200b}x" });
    try expectPieces("ア・イ カタカナ", &.{ "ア", "・", "イ", " ", "カタカナ" });
    try expectPieces("tab\there\t\tx", &.{ "tab", "\there", "\t", "\tx" });
    try expectPieces("x\r\n\r\n y", &.{ "x", "\r\n\r\n", " y" });
    try expectPieces("word  \n  \nnext", &.{ "word", "  \n  \n", "next" });
    try expectPieces("été àéîõü ǅ ŉ ﬁ ①", &.{ "été", " àéîõü", " ǅ", " ŉ", " ﬁ", " ", "①" });
    try expectPieces("a1b22c333d4444", &.{ "a", "1", "b", "22", "c", "333", "d", "444", "4" });
    try expectPieces("https://example.com/a_b?x=1&y=2#frag", &.{ "https", "://", "example", ".com", "/a", "_b", "?x", "=", "1", "&y", "=", "2", "#frag" });
    try expectPieces("if (x == 0) { return -1; }", &.{ "if", " (", "x", " ==", " ", "0", ")", " {", " return", " -", "1", ";", " }" });
    try expectPieces(" \u{3000}x\u{3000} y", &.{ " ", "\u{3000}x", "\u{3000}", " y" });
    try expectPieces("e\u{301}a \u{301}b", &.{ "e\u{301}a", " \u{301}b" });
}

fn splitAndFree(a: std.mem.Allocator, text: []const u8) !void {
    var words: std.ArrayList([]const u8) = .empty;
    defer words.deinit(a);
    try preTokenize(a, text, &words);
}

test "deepseek pre-tokenizer: a split that runs out of memory at any allocation frees all it made" {
    try testing.checkAllAllocationFailures(testing.allocator, splitAndFree, .{"ab 12345 你好世界 abab, tail words: here and there!! again\n\n and again."});
}

fn preTokenizeScalarRef(allocator: std.mem.Allocator, text: []const u8, words: *std.ArrayList([]const u8)) !void {
    const Ref = struct {
        fn digitPiecesRef(a: std.mem.Allocator, t: []const u8, out: *std.ArrayList(Range)) !void {
            var i: usize = 0;
            var gap: usize = 0;
            while (decode(t, i)) |c| {
                if (!isNumber(c.cp)) {
                    i += c.len;
                    continue;
                }
                if (gap < i) try out.append(a, .{ .start = gap, .end = i });
                const start = i;
                var taken: usize = 0;
                while (taken < 3) : (taken += 1) {
                    const d = decode(t, i) orelse break;
                    if (!isNumber(d.cp)) break;
                    i += d.len;
                }
                try out.append(a, .{ .start = start, .end = i });
                gap = i;
            }
            if (gap < t.len) try out.append(a, .{ .start = gap, .end = t.len });
        }

        fn cjkPiecesRef(a: std.mem.Allocator, t: []const u8, base: usize, out: *std.ArrayList(Range)) !void {
            var i: usize = 0;
            var start: usize = 0;
            var in_run = false;
            while (decode(t, i)) |c| : (i += c.len) {
                const cjk = isCjk(c.cp);
                if (cjk != in_run and i > start) {
                    try out.append(a, .{ .start = base + start, .end = base + i });
                    start = i;
                }
                in_run = cjk;
            }
            if (start < t.len) try out.append(a, .{ .start = base + start, .end = base + t.len });
        }

        fn matchPunctThenLettersRef(t: []const u8, i: usize) ?usize {
            const first = decode(t, i) orelse return null;
            if (!isAsciiPunct(first.cp)) return null;
            var end = i + first.len;
            while (decode(t, end)) |c| : (end += c.len) if (!isAsciiLetter(c.cp)) break;
            return if (end > i + first.len) end else null;
        }

        fn matchWordRef(t: []const u8, i: usize) ?usize {
            const first = decode(t, i) orelse return null;
            if (!isNewline(first.cp) and uni.category(first.cp) != .letter and !isPunctOrSymbol(first.cp)) {
                var end = i + first.len;
                while (decode(t, end)) |c| : (end += c.len) if (!isLetterOrMark(c.cp)) break;
                if (end > i + first.len) return end;
            }
            var end = i;
            while (decode(t, end)) |c| : (end += c.len) if (!isLetterOrMark(c.cp)) break;
            return if (end > i) end else null;
        }

        fn matchPunctRunRef(t: []const u8, i: usize) ?usize {
            var end = i;
            if (end < t.len and t[end] == ' ') end += 1;
            const body = end;
            while (decode(t, end)) |c| : (end += c.len) if (!isPunctOrSymbol(c.cp)) break;
            if (end == body) return null;
            while (end < t.len and (t[end] == '\r' or t[end] == '\n')) end += 1;
            return end;
        }

        fn matchMainRef(t: []const u8, i: usize) ?usize {
            if (matchPunctThenLettersRef(t, i)) |e| return e;
            if (matchWordRef(t, i)) |e| return e;
            if (matchPunctRunRef(t, i)) |e| return e;
            var end = i;
            var last = i;
            var newline_end: ?usize = null;
            while (decode(t, end)) |c| : (end += c.len) {
                if (!uni.whitespace(c.cp)) break;
                last = end;
                if (isNewline(c.cp)) newline_end = end + c.len;
            }
            if (end == i) return null;
            if (newline_end) |e| return e;
            if (end == t.len) return end;
            if (last > i) return last;
            return end;
        }

        fn mainPiecesRef(a: std.mem.Allocator, piece: []const u8, out: *std.ArrayList([]const u8)) !void {
            var i: usize = 0;
            var gap: ?usize = null;
            while (i < piece.len) {
                if (matchMainRef(piece, i)) |end| {
                    if (gap) |g| try out.append(a, piece[g..i]);
                    gap = null;
                    try out.append(a, piece[i..end]);
                    i = end;
                } else {
                    if (gap == null) gap = i;
                    i += (decode(piece, i) orelse break).len;
                }
            }
            if (gap) |g| try out.append(a, piece[g..]);
        }
    };

    var first: std.ArrayList(Range) = .empty;
    defer first.deinit(allocator);
    try Ref.digitPiecesRef(allocator, text, &first);
    var second: std.ArrayList(Range) = .empty;
    defer second.deinit(allocator);
    for (first.items) |r| try Ref.cjkPiecesRef(allocator, text[r.start..r.end], r.start, &second);
    for (second.items) |r| try Ref.mainPiecesRef(allocator, text[r.start..r.end], words);
}

fn expectScalarParity(input: []const u8) !void {
    var want: std.ArrayList([]const u8) = .empty;
    defer want.deinit(testing.allocator);
    try preTokenizeScalarRef(testing.allocator, input, &want);

    var got: std.ArrayList([]const u8) = .empty;
    defer got.deinit(testing.allocator);
    try preTokenize(testing.allocator, input, &got);

    try testing.expectEqual(want.items.len, got.items.len);
    for (want.items, got.items) |w, g| try testing.expectEqualStrings(w, g);
}

test "pre-tokenizer: SIMD parity across ASCII classes, boundary lengths, lanes, CJK, digits, and UTF-8" {
    // Exhaustive ASCII equivalence against tokenizer_unicode tables.
    for (0..128) |b| {
        const cp: u21 = @intCast(b);
        const cat = uni.category(cp);
        try testing.expectEqual(cat == .letter, isAsciiLetter(cp));
        try testing.expectEqual(cat == .number, b >= '0' and b <= '9');
        try testing.expectEqual(cat == .punct or cat == .symbol, isAsciiPunct(cp));
        try testing.expectEqual(false, cat == .mark);
        try testing.expectEqual(false, isCjk(cp));
        try testing.expectEqual(uni.whitespace(cp), b == ' ' or (b >= 0x09 and b <= 0x0D));
    }

    const lengths = [_]usize{ 0, 1, 3, 7, 8, 15, 16, 17, 31, 32, 33, 64, 257 };
    var buf: [280]u8 = undefined;

    // Pure runs of letters, punctuation, spaces, newlines, and mixed ASCII across boundary lengths.
    for ([_]u8{ 'a', '-', ' ', '\n', '5' }) |fill| {
        @memset(&buf, fill);
        for (lengths) |len| try expectScalarParity(buf[0..len]);
    }
    for (&buf, 0..) |*b, idx| b.* = @intCast(0x20 + (idx % 0x5F));
    for (lengths) |len| try expectScalarParity(buf[0..len]);

    // Digits, CJK, combining marks, Unicode digits, Unicode whitespace, newlines, and invalid UTF-8 at every lane 0..31.
    const probes = [_][]const u8{
        "0",      "9",         "1234",     "\xd9\xa1",     "\xe2\x91\xa0", // ASCII & Unicode digits (١, ①)
        "中",     "あ",        "ア",       "\xe4\xb8\xad", // CJK & Kana
        "\xcc\x81", "\xe3\x80\x80", // combining mark, U+3000 ideographic space
        "\r",     "\n",        "\r\n",     "\t",
        "\x80",   "\xff",      "\xc3", // invalid UTF-8
    };
    for (probes) |p| {
        for (0..33) |lane| {
            // In plain letter run.
            @memset(&buf, 'a');
            @memcpy(buf[lane..][0..p.len], p);
            try expectScalarParity(buf[0 .. lane + p.len]);
            try expectScalarParity(buf[0..40]);
            try expectScalarParity(buf[0..65]);

            // In whitespace run (exercises whitespaceRun newline tracking across lanes).
            @memset(&buf, ' ');
            @memcpy(buf[lane..][0..p.len], p);
            try expectScalarParity(buf[0 .. lane + p.len]);
            try expectScalarParity(buf[0..40]);

            // In punctuation run.
            @memset(&buf, '=');
            @memcpy(buf[lane..][0..p.len], p);
            try expectScalarParity(buf[0 .. lane + p.len]);
            try expectScalarParity(buf[0..40]);
        }
    }

    // ASCII digit immediately followed by Unicode digit across lane boundaries.
    for (0..18) |lane| {
        @memset(&buf, 'x');
        @memcpy(buf[lane..][0..4], "1\xd9\xa2" ++ "3");
        try expectScalarParity(buf[0..36]);
    }
}
