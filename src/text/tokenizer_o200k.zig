//! The o200k pre-tokenizer, which Inkling-2's tokenizer.json spells: one isolating Split whose first two branches
//! cut words at case changes (`HelloWorld` is `Hello` + `World`, `XMLHttp` stays whole), then a ByteLevel that does
//! not split. Each branch below is one alternative of `regex`, tried in order with the regex's own backtracking.
const std = @import("std");
const utf8_seq = @import("utf8_seq.zig");
const uni = @import("tokenizer_unicode.zig");
const case = @import("tokenizer_case.zig");
const pretok_json = @import("pretok_json.zig");

pub const regex =
    \\[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+
;

/// The chat face's `pretokenizer` for an arch whose tokenizer.json spells o200k (Inkling-2).
pub const face = struct {
    pub const name = "o200k";
    pub const split = preTokenize;

    /// A `Sequence` of the o200k Split (isolated, not inverted) and a ByteLevel that does not split. Only that exact
    /// spelling is read as this grammar.
    pub fn matches(pre_tokenizer: std.json.Value) bool {
        if (pre_tokenizer != .object) return false;
        const ty = pre_tokenizer.object.get("type") orelse return false;
        if (ty != .string or !std.mem.eql(u8, ty.string, "Sequence")) return false;
        const list = pre_tokenizer.object.get("pretokenizers") orelse return false;
        if (list != .array or list.array.items.len != 2) return false;
        const node = list.array.items[0];
        const rx = pretok_json.splitRegexOf(node) orelse return false;
        const behavior = node.object.get("behavior") orelse return false;
        const invert = node.object.get("invert") orelse return false;
        if (!std.mem.eql(u8, rx, regex) or behavior != .string or !std.mem.eql(u8, behavior.string, "Isolated") or invert != .bool or invert.bool) return false;
        const byte_level = list.array.items[1];
        if (byte_level != .object) return false;
        const bl = byte_level.object.get("type") orelse return false;
        if (bl != .string or !std.mem.eql(u8, bl.string, "ByteLevel")) return false;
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

fn isNewline(cp: u21) bool {
    return cp == '\r' or cp == '\n';
}

fn isLetter(cp: u21) bool {
    return uni.category(cp) == .letter;
}

fn isNumber(cp: u21) bool {
    return uni.category(cp) == .number;
}

/// `[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]`
fn upperSide(cp: u21) bool {
    return switch (case.side(cp)) {
        .upper, .both => true,
        else => false,
    };
}

/// `[\p{Ll}\p{Lm}\p{Lo}\p{M}]`
fn lowerSide(cp: u21) bool {
    return switch (case.side(cp)) {
        .lower, .both => true,
        else => false,
    };
}

/// `[^\r\n\p{L}\p{N}]`
fn leadOk(cp: u21) bool {
    return !isNewline(cp) and !isLetter(cp) and !isNumber(cp);
}

/// `(?i:'s|'t|'re|'ve|'m|'ll|'d)?`
fn contraction(text: []const u8, i: usize) usize {
    if (i >= text.len or text[i] != '\'') return i;
    const rest = text[i + 1 ..];
    const tails = [_][]const u8{ "s", "t", "re", "ve", "m", "ll", "d" };
    for (tails) |t| {
        if (rest.len >= t.len and std.ascii.eqlIgnoreCase(rest[0..t.len], t)) return i + 1 + t.len;
    }
    return i;
}

/// The end of the longest run at `i` whose codepoints all pass `pred`.
fn runEnd(text: []const u8, i: usize, comptime pred: fn (u21) bool) usize {
    var end = i;
    while (decode(text, end)) |c| : (end += c.len) if (!pred(c.cp)) break;
    return end;
}

/// `[upper]*[lower]+'x?`: the upper run is greedy and gives back codepoints until a lower-side one starts the tail.
fn upperThenLower(text: []const u8, i: usize) ?usize {
    const run = runEnd(text, i, upperSide);
    if (decode(text, run)) |c| if (lowerSide(c.cp)) return contraction(text, runEnd(text, run, lowerSide));
    // Back off inside the run: the last codepoint that is on both sides starts a one-codepoint tail (what follows it
    // in the run is upper only).
    var last_both: ?usize = null;
    var p = i;
    while (p < run) {
        const c = decode(text, p).?;
        if (lowerSide(c.cp)) last_both = p;
        p += c.len;
    }
    const j = last_both orelse return null;
    return contraction(text, j + decode(text, j).?.len);
}

/// `[upper]+[lower]*'x?`
fn upperRun(text: []const u8, i: usize) ?usize {
    const run = runEnd(text, i, upperSide);
    if (run == i) return null;
    return contraction(text, runEnd(text, run, lowerSide));
}

/// `[^\r\n\p{L}\p{N}]?` before `body`: the lead is tried first, then dropped.
fn withLead(text: []const u8, i: usize, comptime body: fn ([]const u8, usize) ?usize) ?usize {
    const first = decode(text, i) orelse return null;
    if (leadOk(first.cp)) if (body(text, i + first.len)) |e| return e;
    return body(text, i);
}

/// `\p{N}{1,3}`
fn digits(text: []const u8, i: usize) ?usize {
    var end = i;
    var taken: usize = 0;
    while (taken < 3) : (taken += 1) {
        const c = decode(text, end) orelse break;
        if (!isNumber(c.cp)) break;
        end += c.len;
    }
    return if (end > i) end else null;
}

/// `[^\s\p{L}\p{N}]`
fn punctLike(cp: u21) bool {
    return !uni.whitespace(cp) and !isLetter(cp) and !isNumber(cp);
}

/// ` ?[^\s\p{L}\p{N}]+[\r\n/]*`
fn punctRun(text: []const u8, i: usize) ?usize {
    var body = i;
    if (body < text.len and text[body] == ' ') body += 1;
    const end = runEnd(text, body, punctLike);
    if (end == body) return null;
    var tail = end;
    while (tail < text.len and (text[tail] == '\r' or text[tail] == '\n' or text[tail] == '/')) tail += 1;
    return tail;
}

/// `\s*[\r\n]+|\s+(?!\S)|\s+`
fn whitespace(text: []const u8, i: usize) ?usize {
    var end = i;
    var last = i;
    var newline_end: ?usize = null;
    while (decode(text, end)) |c| : (end += c.len) {
        if (!uni.whitespace(c.cp)) break;
        last = end;
        if (isNewline(c.cp)) newline_end = end + c.len;
    }
    if (end == i) return null;
    // `\s*[\r\n]+` ends after the run's last newline; `\s+(?!\S)` gives its last codepoint to what follows.
    if (newline_end) |e| return e;
    if (end == text.len) return end;
    if (last > i) return last;
    return end;
}

fn match(text: []const u8, i: usize) ?usize {
    if (withLead(text, i, upperThenLower)) |e| return e;
    if (withLead(text, i, upperRun)) |e| return e;
    if (digits(text, i)) |e| return e;
    if (punctRun(text, i)) |e| return e;
    return whitespace(text, i);
}

pub fn preTokenize(allocator: std.mem.Allocator, text: []const u8, words: *std.ArrayList([]const u8)) !void {
    var i: usize = 0;
    var gap: ?usize = null;
    while (i < text.len) {
        if (match(text, i)) |end| {
            if (gap) |g| try words.append(allocator, text[g..i]);
            gap = null;
            try words.append(allocator, text[i..end]);
            i = end;
        } else {
            if (gap == null) gap = i;
            i += (decode(text, i) orelse break).len;
        }
    }
    if (gap) |g| try words.append(allocator, text[g..]);
}

const testing = std.testing;

fn expectPieces(input: []const u8, expected: []const []const u8) !void {
    var words: std.ArrayList([]const u8) = .empty;
    defer words.deinit(testing.allocator);
    try preTokenize(testing.allocator, input, &words);
    errdefer std.debug.print("input {f}: got {d} pieces\n", .{ std.zig.fmtString(input), words.items.len });
    try testing.expectEqual(expected.len, words.items.len);
    for (expected, words.items) |e, a| try testing.expectEqualStrings(e, a);
}

// The expected pieces are HF `tokenizers` 0.23.3's for the Split as Inkling-2-Small's tokenizer.json ships it
// (`Split(Regex(...), "isolated")`, no ByteLevel).
test "o200k pre-tokenizer: case changes, contractions, digits, punctuation and whitespace split as HF's Split does" {
    try expectPieces("Hello world", &.{ "Hello", " world" });
    try expectPieces("HelloWorld", &.{ "Hello", "World" });
    try expectPieces("XMLHttpRequest", &.{ "XMLHttp", "Request" });
    try expectPieces("iPhone isn't OK", &.{ "i", "Phone", " isn't", " OK" });
    try expectPieces("I'M HERE'S they'RE", &.{ "I'M", " HERE'S", " they'RE" });
    try expectPieces("x  1", &.{ "x", " ", " ", "1" });
    try expectPieces("12345 + 6789", &.{ "123", "45", " +", " ", "678", "9" });
    try expectPieces("foo.bar(baz)_qux", &.{ "foo", ".bar", "(baz", ")_", "qux" });
    try expectPieces("a\n\n  b", &.{ "a", "\n\n", " ", " b" });
    try expectPieces("天气 怎么样？今天は晴れです。", &.{ "天气", " 怎么样", "？今天は晴れです", "。" });
    try expectPieces("زار موسى عيسى ١٢٣", &.{ "زار", " موسى", " عيسى", " ", "١٢٣" });
    try expectPieces("$100, 50% off!!!", &.{ "$", "100", ",", " ", "50", "%", " off", "!!!" });
    try expectPieces("  indented\n", &.{ " ", " indented", "\n" });
    try expectPieces("a.привет b_c", &.{ "a", ".привет", " b", "_c" });
    try expectPieces("\u{200b}\u{200b}x", &.{ "\u{200b}\u{200b}", "x" });
    try expectPieces("tab\there\t\tx", &.{ "tab", "\there", "\t", "\tx" });
    try expectPieces("x\r\n\r\n y", &.{ "x", "\r\n\r\n", " y" });
    try expectPieces("word  \n  \nnext", &.{ "word", "  \n  \n", "next" });
    try expectPieces("été àéîõü ǅ ŉ ﬁ ①", &.{ "été", " àéîõü", " ǅ", " ŉ", " ﬁ", " ", "①" });
    try expectPieces("ÉtéÀ ǅungla ǈJ", &.{ "Été", "À", " ǅungla", " ǈJ" });
    try expectPieces("https://example.com/a_b?x=1&y=2#frag", &.{ "https", "://", "example", ".com", "/a", "_b", "?x", "=", "1", "&y", "=", "2", "#frag" });
    try expectPieces("if (x == 0) { return -1; }", &.{ "if", " (", "x", " ==", " ", "0", ")", " {", " return", " -", "1", ";", " }" });
    try expectPieces(" \u{3000}x\u{3000} y", &.{ " ", "\u{3000}x", "\u{3000}", " y" });
    try expectPieces("e\u{301}a \u{301}b", &.{ "e\u{301}a", " \u{301}b" });
    try expectPieces("\u{301}\u{301}", &.{"\u{301}\u{301}"});
    try expectPieces("ʰello ʰ", &.{ "ʰello", " ʰ" });
    try expectPieces("ABCdef GHi jKL", &.{ "ABCdef", " GHi", " j", "KL" });
    try expectPieces("camelCaseVarName snake_case_name SCREAMING_CASE", &.{ "camel", "Case", "Var", "Name", " snake", "_case", "_name", " SCREAMING", "_CASE" });
    try expectPieces("path/to/file.py\n// comment\n", &.{ "path", "/to", "/file", ".py", "\n", "//", " comment", "\n" });
    try expectPieces("a //\n\nb", &.{ "a", " //\n\n", "b" });
    try expectPieces("x!!\r\n/", &.{ "x", "!!\r\n/" });
    try expectPieces("'s 's'S 'LL'll", &.{ "'s", " '", "s'S", " '", "LL'll" });
    try expectPieces("don't DON'T Don'T", &.{ "don't", " DON'T", " Don'T" });
    try expectPieces("ǅǅa ǅA", &.{ "ǅǅa", " ǅA" });
    try expectPieces("  \n", &.{"  \n"});
    try expectPieces("  ", &.{"  "});
    try expectPieces("a  ", &.{ "a", "  " });
    try expectPieces("a\u{a0}\u{a0}b", &.{ "a", "\u{a0}", "\u{a0}b" });
    try expectPieces("¡Hola! ¿Qué tal?", &.{ "¡Hola", "!", " ¿", "Qué", " tal", "?" });
    try expectPieces("Ω≈ç√ ∫", &.{ "Ω", "≈ç", "√", " ∫" });
    try expectPieces("😀😀 hi 👍🏽", &.{ "😀😀", " hi", " 👍🏽" });
    try expectPieces("x\u{300}\u{300}Y", &.{ "x\u{300}\u{300}", "Y" });
    try expectPieces("ΑΒΓαβγ ΣΑΣ", &.{ "ΑΒΓαβγ", " ΣΑΣ" });
    try expectPieces("İstanbul ıi", &.{ "İstanbul", " ıi" });
    try expectPieces("123456789", &.{ "123", "456", "789" });
    try expectPieces("٣٤٥٦", &.{ "٣٤٥", "٦" });
    try expectPieces("a\tb  \tc", &.{ "a", "\tb", "  ", "\tc" });
}

test "o200k pre-tokenizer: only the release's exact spelling is read as o200k" {
    const a = testing.allocator;
    const release = "{\"type\":\"Sequence\",\"pretokenizers\":[{\"type\":\"Split\",\"pattern\":{\"Regex\":" ++
        "\"[^\\\\r\\\\n\\\\p{L}\\\\p{N}]?[\\\\p{Lu}\\\\p{Lt}\\\\p{Lm}\\\\p{Lo}\\\\p{M}]*[\\\\p{Ll}\\\\p{Lm}\\\\p{Lo}\\\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\\\\r\\\\n\\\\p{L}\\\\p{N}]?[\\\\p{Lu}\\\\p{Lt}\\\\p{Lm}\\\\p{Lo}\\\\p{M}]+[\\\\p{Ll}\\\\p{Lm}\\\\p{Lo}\\\\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\\\\p{N}{1,3}| ?[^\\\\s\\\\p{L}\\\\p{N}]+[\\\\r\\\\n/]*|\\\\s*[\\\\r\\\\n]+|\\\\s+(?!\\\\S)|\\\\s+\"" ++
        "},\"behavior\":\"Isolated\",\"invert\":false},{\"type\":\"ByteLevel\",\"add_prefix_space\":false,\"trim_offsets\":true,\"use_regex\":false}]}";
    const ok = try std.json.parseFromSlice(std.json.Value, a, release, .{});
    defer ok.deinit();
    try testing.expect(face.matches(ok.value));

    const others = [_][]const u8{
        "{\"type\":\"Sequence\",\"pretokenizers\":[{\"type\":\"ByteLevel\",\"use_regex\":false}]}",
        "{\"type\":\"Sequence\",\"pretokenizers\":[{\"type\":\"Split\",\"pattern\":{\"Regex\":\"\\\\s+\"},\"behavior\":\"Isolated\",\"invert\":false},{\"type\":\"ByteLevel\",\"use_regex\":false}]}",
        "{\"type\":\"ByteLevel\",\"use_regex\":true}",
    };
    for (others) |raw| {
        const p = try std.json.parseFromSlice(std.json.Value, a, raw, .{});
        defer p.deinit();
        try testing.expect(!face.matches(p.value));
    }
    // The same Split with an inverted match or a splitting ByteLevel is a different grammar.
    const inverted = try std.mem.replaceOwned(u8, a, release, "\"invert\":false", "\"invert\":true");
    defer a.free(inverted);
    const inv = try std.json.parseFromSlice(std.json.Value, a, inverted, .{});
    defer inv.deinit();
    try testing.expect(!face.matches(inv.value));
    const splitting = try std.mem.replaceOwned(u8, a, release, "\"use_regex\":false", "\"use_regex\":true");
    defer a.free(splitting);
    const spl = try std.json.parseFromSlice(std.json.Value, a, splitting, .{});
    defer spl.deinit();
    try testing.expect(!face.matches(spl.value));
}

fn splitAndFree(a: std.mem.Allocator, text: []const u8) !void {
    var words: std.ArrayList([]const u8) = .empty;
    defer words.deinit(a);
    try preTokenize(a, text, &words);
}

test "o200k pre-tokenizer: a split that runs out of memory at any allocation frees all it made" {
    try testing.checkAllAllocationFailures(testing.allocator, splitAndFree, .{"HelloWorld 12345 你好世界 don't, tail words: here!! again\n\n and again."});
}
