//! Client stop sequences: ONE definition of which stop fires and where the text is cut, shared by
//! every non-streaming surface (`earliest`) and every streaming surface (`Gate`), so a stream and a
//! non-stream answer are the same bytes.
//!
//! The rule: the earliest occurrence in the generated text wins, whatever order the client listed
//! the stops in; at the same start the SHORTEST stop wins, because it is the one a stream sees
//! complete first (a stream cannot know a longer stop is coming).

const std = @import("std");
const log = @import("log.zig");
const reply_tags = @import("reply_tags.zig");

/// Maximum number of stop sequences accepted in a single request.
pub const max_stops: usize = 64;

/// Whether a request's stop field is well formed: a string or an array of at most `max_stops` strings.
pub fn valid(v: std.json.Value) bool {
    return switch (v) {
        .string => true,
        .array => |a| a.items.len <= max_stops and for (a.items) |item| {
            if (item != .string) break false;
        } else true,
        else => false,
    };
}

/// The ONE reader of a request's stop field, for every surface (`valid` has checked it): appends each non-empty
/// stop, in the order sent. Absent or null adds none.
pub fn append(allocator: std.mem.Allocator, list: *std.ArrayList([]const u8), v: ?std.json.Value) !void {
    switch (v orelse return) {
        .null => {},
        .string => |s| if (s.len > 0) try list.append(allocator, s),
        .array => |a| for (a.items) |item| if (item.string.len > 0) try list.append(allocator, item.string),
        else => unreachable,
    }
}

pub const Hit = struct { index: usize, stop: []const u8 };

fn skipLeads(text: []const u8, pos: usize) usize {
    var i = pos;
    while (i < text.len) {
        const l = reply_tags.leadLenAt(text, i);
        if (l == 0) break;
        i += l;
    }
    return i;
}

fn matchesStopAt(text: []const u8, start: usize, stop: []const u8) bool {
    var ti = start;
    var si: usize = 0;
    while (si < stop.len) {
        ti = skipLeads(text, ti);
        if (ti >= text.len or text[ti] != stop[si]) return false;
        ti += 1;
        si += 1;
    }
    return true;
}

/// Earliest byte index where `stop` matches in `text` ignoring structural tag leads; aligned before any
/// immediately preceding lead so a cut never leaves an orphan lead at the end of `text[0..idx]`.
fn findStopWithLeads(text: []const u8, stop: []const u8) ?usize {
    var i: usize = 0;
    while (i < text.len) {
        const cut_at = i;
        i = skipLeads(text, i);
        if (i >= text.len) return null;
        if (matchesStopAt(text, i, stop)) return cut_at;
        i += 1;
    }
    return null;
}

fn isPrefixOfStopWithLeads(text: []const u8, start: usize, stop: []const u8) bool {
    var ti = start;
    var si: usize = 0;
    while (true) {
        ti = skipLeads(text, ti);
        if (ti >= text.len) return si < stop.len;
        if (si >= stop.len or text[ti] != stop[si]) return false;
        ti += 1;
        si += 1;
    }
}

fn pendingStartWithLeads(text: []const u8, stops: []const []const u8) usize {
    var has_nonempty = false;
    for (stops) |s| if (s.len > 0) {
        has_nonempty = true;
        break;
    };
    if (!has_nonempty) return text.len;
    var i: usize = 0;
    while (i < text.len) {
        const cut_at = i;
        i = skipLeads(text, i);
        // Trailing lead bytes with no text after them could precede any stop: hold them so a match cuts before them.
        if (i >= text.len) return cut_at;
        for (stops) |stop| {
            if (stop.len > 0 and isPrefixOfStopWithLeads(text, i, stop)) return cut_at;
        }
        i += 1;
    }
    return text.len;
}

pub fn earliest(text: []const u8, stops: []const []const u8) ?Hit {
    const has_lead = reply_tags.hasLead(text);
    var best: ?Hit = null;
    for (stops) |stop| {
        if (stop.len == 0) continue;
        const idx = (if (has_lead) findStopWithLeads(text, stop) else std.mem.indexOf(u8, text, stop)) orelse continue;
        if (best) |b| if (b.index < idx or (b.index == idx and b.stop.len <= stop.len)) continue;
        best = .{ .index = idx, .stop = stop };
    }
    return best;
}

/// How a reply surface got its text, which decides where the stop that ended it is read from.
pub const Source = union(enum) {
    /// Everything the model generated (a non-stream reply): the stop that ended it is still in the text.
    whole,
    /// What a `Gate` delivered (a stream's reply): cut before the stop, which the text never holds. `matched` is the
    /// gate's own match, null when none fired; the cut position is the end of the text.
    gated: ?[]const u8,
};

pub const Cut = struct {
    text: []const u8,
    /// The stop that ended the generation, null when none did.
    stop: ?[]const u8,
};

/// The ONE place a reply's stop is read, for every surface, streamed or not: a stream's end is the terminator its
/// gate matched, never one searched for again in text the gate already cut.
pub fn cut(text: []const u8, stops: []const []const u8, source: Source) Cut {
    switch (source) {
        .whole => if (earliest(text, stops)) |hit| return .{ .text = text[0..hit.index], .stop = hit.stop },
        .gated => |matched| return .{ .text = text, .stop = matched },
    }
    return .{ .text = text, .stop = null };
}

/// Start of the longest suffix of `text` that is a proper prefix of some stop (`text.len` if none):
/// the bytes a later token could still turn into a match.
fn pendingStart(text: []const u8, stops: []const []const u8) usize {
    if (reply_tags.hasLead(text)) return pendingStartWithLeads(text, stops);
    var start: usize = 0;
    while (start < text.len) : (start += 1) {
        const tail = text[start..];
        for (stops) |stop| {
            if (stop.len > tail.len and std.mem.startsWith(u8, stop, tail)) return start;
        }
    }
    return text.len;
}

/// Number of trailing bytes of `s` that start a UTF-8 sequence the string ends before completing
/// (0 when it ends on a character boundary or in bytes no continuation can repair).
pub fn utf8TrailingIncomplete(s: []const u8) usize {
    if (s.len == 0) return 0;
    var i: usize = s.len;
    var cont: usize = 0;
    while (cont < 3 and i > 0) {
        i -= 1;
        if (s[i] & 0xC0 != 0x80) break;
        cont += 1;
    }
    if (i >= s.len) return 0;
    const lead = s[i];
    const expected: usize = if (lead & 0x80 == 0) 1 else if (lead & 0xE0 == 0xC0) 2 else if (lead & 0xF0 == 0xE0) 3 else if (lead & 0xF8 == 0xF0) 4 else return 0;
    const actual = s.len - i;
    return if (actual < expected) actual else 0;
}

/// Sits between the decoded token text and every delivery path (reasoning, content, tool buffer):
/// bytes that may still become part of a stop are held back until resolved, so a streamed delta is
/// never retracted by a stop that completes a token later. A token may also end inside a
/// character: those bytes wait in `carry` for the next token, so no delta ends mid-character.
pub const Gate = struct {
    stops: []const []const u8,
    held: std.ArrayList(u8) = .empty,
    carry: [3]u8 = undefined,
    carry_len: u8 = 0,
    /// Set once a stop fired; nothing is pushed after that.
    matched: ?[]const u8 = null,
    /// Bytes delivered so far: the generation up to the stop's start, never the stop or what a held prefix still waits on.
    released: usize = 0,

    pub fn deinit(self: *Gate, allocator: std.mem.Allocator) void {
        self.held.deinit(allocator);
    }

    pub fn hasHeld(self: *const Gate) bool {
        return self.held.items.len > 0 or self.carry_len > 0;
    }

    /// Feed one token's decoded bytes; the result is the text safe to deliver now (caller frees).
    pub fn push(self: *Gate, allocator: std.mem.Allocator, text: []const u8) ![]u8 {
        try self.held.appendSlice(allocator, self.carry[0..self.carry_len]);
        self.carry_len = 0;
        try self.held.appendSlice(allocator, text);
        const tail = utf8TrailingIncomplete(self.held.items);
        @memcpy(self.carry[0..tail], self.held.items[self.held.items.len - tail ..]);
        self.carry_len = @intCast(tail);
        self.held.shrinkRetainingCapacity(self.held.items.len - tail);
        return self.release(allocator, false);
    }

    /// The generation ended: resolve what is held (a stop that completed, else the plain tail) with
    /// the unfinished character after it, delivered as the bytes the model produced.
    pub fn finish(self: *Gate, allocator: std.mem.Allocator) ![]u8 {
        return self.finishWith(allocator, "");
    }

    /// `finish`, appending any trailing plain bytes a streaming decoder held (`reply_tags.ReplyDecoder.flush`).
    pub fn finishWith(self: *Gate, allocator: std.mem.Allocator, extra: []const u8) ![]u8 {
        try self.held.appendSlice(allocator, self.carry[0..self.carry_len]);
        self.carry_len = 0;
        try self.held.appendSlice(allocator, extra);
        return self.release(allocator, true);
    }

    fn release(self: *Gate, allocator: std.mem.Allocator, final: bool) ![]u8 {
        const buf = self.held.items;
        const wait_from = if (final) buf.len else pendingStart(buf, self.stops);
        var n = wait_from;
        // A completed stop waits for a held prefix that starts EARLIER: it could still complete as the earlier match.
        if (earliest(buf, self.stops)) |hit| if (hit.index <= wait_from) {
            n = hit.index;
            if (self.matched == null) {
                var line: [160]u8 = undefined;
                log.info("{s}\n", .{matchLine(&line, hit.stop)});
            }
            self.matched = hit.stop;
        };
        const out = try allocator.dupe(u8, buf[0..n]);
        self.released += n;
        if (self.matched != null) {
            self.held.clearRetainingCapacity();
        } else {
            std.mem.copyForwards(u8, buf[0 .. buf.len - n], buf[n..]);
            self.held.shrinkRetainingCapacity(buf.len - n);
        }
        return out;
    }
};

/// The one `[stop]` line a request's own stop sequence leaves, so a turn it cut is told from an EOS.
fn matchLine(out: []u8, stop: []const u8) []const u8 {
    const head = "[stop] reason=stop-seq match=";
    @memcpy(out[0..head.len], head);
    return out[0..log.appendQuoted(out, head.len, stop, 100)];
}

/// Test driver: what a streaming surface delivers for `fragments` (the decoded token texts, in
/// order), and which stop fired. Returns the concatenated delivered bytes (caller frees).
pub fn streamDelivered(allocator: std.mem.Allocator, fragments: []const []const u8, stops: []const []const u8, matched: *?[]const u8) ![]u8 {
    var gate = Gate{ .stops = stops };
    defer gate.deinit(allocator);
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    for (fragments) |f| {
        const piece = try gate.push(allocator, f);
        defer allocator.free(piece);
        try out.appendSlice(allocator, piece);
        if (gate.matched != null) break;
    }
    if (gate.matched == null and gate.hasHeld()) {
        const tail = try gate.finish(allocator);
        defer allocator.free(tail);
        try out.appendSlice(allocator, tail);
    }
    matched.* = gate.matched;
    return out.toOwnedSlice(allocator);
}

/// Test oracle for the non-streaming surfaces: the same cut they apply to the whole text.
pub fn nonStreamDelivered(text: []const u8, stops: []const []const u8, matched: *?[]const u8) []const u8 {
    const hit = earliest(text, stops) orelse {
        matched.* = null;
        return text;
    };
    matched.* = hit.stop;
    return text[0..hit.index];
}

fn expectParity(fragments: []const []const u8, stops: []const []const u8) !void {
    const t = std.testing;
    const whole = try std.mem.concat(t.allocator, u8, fragments);
    defer t.allocator.free(whole);
    var want_stop: ?[]const u8 = null;
    const want = nonStreamDelivered(whole, stops, &want_stop);
    var got_stop: ?[]const u8 = null;
    const got = try streamDelivered(t.allocator, fragments, stops, &got_stop);
    defer t.allocator.free(got);
    try t.expectEqualStrings(want, got);
    try t.expectEqual(want_stop != null, got_stop != null);
    if (want_stop) |w| try t.expectEqualStrings(w, got_stop.?);
}

/// Every way to cut `text` into two and into three consecutive fragments.
fn expectParityAtEverySplit(text: []const u8, stops: []const []const u8) !void {
    var i: usize = 0;
    while (i <= text.len) : (i += 1) {
        try expectParity(&.{ text[0..i], text[i..] }, stops);
        var j: usize = i;
        while (j <= text.len) : (j += 1) try expectParity(&.{ text[0..i], text[i..j], text[j..] }, stops);
    }
}

test "[stop] names the stop sequence that cut the turn" {
    var line: [160]u8 = undefined;
    try std.testing.expectEqualStrings("[stop] reason=stop-seq match=\"\\n\\nUser:\"", matchLine(&line, "\n\nUser:"));
}

test "a stop prefix is held until the stop completes, never delivered" {
    const t = std.testing;
    var matched: ?[]const u8 = null;
    const got = try streamDelivered(t.allocator, &.{ "alpha", "ST", "OP", "beta" }, &.{"STOP"}, &matched);
    defer t.allocator.free(got);
    try t.expectEqualStrings("alpha", got);
    try t.expectEqualStrings("STOP", matched.?);
}

test "a held prefix that never completes is delivered at the end of the generation" {
    const t = std.testing;
    var matched: ?[]const u8 = null;
    const got = try streamDelivered(t.allocator, &.{ "alpha", "ST", "O" }, &.{"STOP"}, &matched);
    defer t.allocator.free(got);
    try t.expectEqualStrings("alphaSTO", got);
    try t.expectEqual(@as(?[]const u8, null), matched);
    const wrong = try streamDelivered(t.allocator, &.{ "a", "ST", "X", "b" }, &.{"STOP"}, &matched);
    defer t.allocator.free(wrong);
    try t.expectEqualStrings("aSTXb", wrong);
}

test "the earliest occurrence wins, not the first listed stop" {
    const t = std.testing;
    const text = "alphaSTOPbetaEND";
    const hit = earliest(text, &.{ "END", "STOP" }).?;
    try t.expectEqual(@as(usize, 5), hit.index);
    try t.expectEqualStrings("STOP", hit.stop);
    // Same start: the shortest stop, whatever the request order.
    try t.expectEqualStrings("ST", earliest("xSTOP", &.{ "STOP", "ST" }).?.stop);
    try t.expectEqualStrings("ST", earliest("xSTOP", &.{ "ST", "STOP" }).?.stop);
    try t.expectEqual(@as(?Hit, null), earliest("all clear", &.{"STOP"}));
}

test "a completed stop waits for a held prefix that could complete earlier" {
    try expectParityAtEverySplit("ABCD", &.{ "ABCD", "BC" });
    try expectParityAtEverySplit("xABCXy", &.{ "ABCD", "BC" });
    try expectParityAtEverySplit("xABCD", &.{ "BC", "ABCD" });
}

test "stream and non-stream agree at every split of a multi-token stop" {
    try expectParityAtEverySplit("alpha STOP beta", &.{"STOP"});
    try expectParityAtEverySplit("alpha\n\nHuman: beta", &.{"\n\nHuman:"});
    try expectParityAtEverySplit("alpha STO beta", &.{"STOP"});
    try expectParityAtEverySplit("alpha ST", &.{"STOP"});
    try expectParityAtEverySplit("naïve STÖP tail", &.{"STÖP"});
}

test "stream and non-stream agree for every order of several stops" {
    const a = "END";
    const b = "STOP";
    const c = "ta ST";
    const text = "alphaSTOPbetaENDgammaST";
    const perms = [_][3][]const u8{
        .{ a, b, c }, .{ a, c, b }, .{ b, a, c }, .{ b, c, a }, .{ c, a, b }, .{ c, b, a },
    };
    for (perms) |p| try expectParityAtEverySplit(text, &p);
    for (perms) |p| try expectParityAtEverySplit("xENDySTOP", &p);
}

test "a stop inside reasoning cuts the raw stream where it falls" {
    try expectParityAtEverySplit("<think>weigh STOP more</think>answer", &.{"STOP"});
    try expectParityAtEverySplit("<think>weigh it</think>answer END", &.{ "END", "</think>ans" });
}

test "a stop that overlaps itself resolves at its first occurrence" {
    try expectParityAtEverySplit("aaab", &.{"aab"});
    try expectParityAtEverySplit("ababab", &.{"abab"});
}

test "utf8TrailingIncomplete reports only a sequence the string ends before completing" {
    const t = std.testing;
    try t.expectEqual(@as(usize, 0), utf8TrailingIncomplete(""));
    try t.expectEqual(@as(usize, 0), utf8TrailingIncomplete("hello"));
    try t.expectEqual(@as(usize, 0), utf8TrailingIncomplete("\xF0\x9F\x8E\x89"));
    try t.expectEqual(@as(usize, 3), utf8TrailingIncomplete("\xF0\x9F\x8E"));
    try t.expectEqual(@as(usize, 2), utf8TrailingIncomplete("\xF0\x9F"));
    try t.expectEqual(@as(usize, 1), utf8TrailingIncomplete("\xF0"));
    try t.expectEqual(@as(usize, 2), utf8TrailingIncomplete("hi\xF0\x9F"));
}

// Chat, Anthropic, Responses and completions all deliver through this Gate, so one parity run
// covers the four streaming loops.
test "a stream that ends inside a character delivers the same bytes as the non-stream text" {
    const tails = [_][]const u8{ "\xC3", "\xE2\x82", "\xE2", "\xF0\x9F\x8E", "\xF0\x9F", "\xF0" };
    for (tails) |tail| {
        for ([_][]const u8{ "alpha", "alphaST", "alphaSTO", "" }) |head| {
            const text = try std.mem.concat(std.testing.allocator, u8, &.{ head, tail });
            defer std.testing.allocator.free(text);
            try expectParityAtEverySplit(text, &.{"STOP"});
            try expectParityAtEverySplit(text, &.{});
        }
    }
}

test "an incomplete character completed by the next token is delivered whole, around a held stop prefix" {
    try expectParityAtEverySplit("alphaST\xC3\xA9tail", &.{"STOP"});
    try expectParityAtEverySplit("alpha\xF0\x9F\x8E\x89STO", &.{"STOP"});
    try expectParityAtEverySplit("alpha\xF0\x9F\x8E\x89STOP", &.{"STOP"});
}

test "valid enforces max_stops cap on stop sequence arrays" {
    const t = std.testing;
    var items = try t.allocator.alloc(std.json.Value, max_stops + 1);
    defer t.allocator.free(items);
    for (items) |*it| it.* = .{ .string = "x" };

    var at_cap = std.json.Array.init(t.allocator);
    defer at_cap.deinit();
    try at_cap.appendSlice(items[0..max_stops]);
    try t.expect(valid(.{ .array = at_cap }));

    try at_cap.append(.{ .string = "overflow" });
    try t.expect(!valid(.{ .array = at_cap }));
}

test "a stop sequence matches across structural tag leads and never leaves an orphan lead" {
    const a = std.testing.allocator;
    const lead = reply_tags.Reading.call_token.lead();

    const newline_call = try std.mem.concat(a, u8, &.{ "hello\n", lead, "<tool_call>body" });
    defer a.free(newline_call);
    var matched: ?[]const u8 = null;
    try std.testing.expectEqualStrings("hello", nonStreamDelivered(newline_call, &.{"\n<tool_call>"}, &matched));
    try std.testing.expectEqualStrings("\n<tool_call>", matched.?);
    try expectParityAtEverySplit(newline_call, &.{"\n<tool_call>"});
    try expectParityAtEverySplit(newline_call, &.{ "<tool_call>", "\n<tool_call>" });

    const bare_close = try std.mem.concat(a, u8, &.{ lead, "</think>answer" });
    defer a.free(bare_close);
    try std.testing.expectEqualStrings("", nonStreamDelivered(bare_close, &.{"</think>"}, &matched));
    try std.testing.expectEqualStrings("</think>", matched.?);
    try expectParityAtEverySplit(bare_close, &.{"</think>"});

    const after_plan = try std.mem.concat(a, u8, &.{ "plan", lead, "</think>answer" });
    defer a.free(after_plan);
    try std.testing.expectEqualStrings("plan", nonStreamDelivered(after_plan, &.{"</think>"}, &matched));
    try std.testing.expectEqualStrings("</think>", matched.?);
    try expectParityAtEverySplit(after_plan, &.{"</think>"});

    const newline_close = try std.mem.concat(a, u8, &.{ "plan\n", lead, "</think>answer" });
    defer a.free(newline_close);
    try std.testing.expectEqualStrings("plan", nonStreamDelivered(newline_close, &.{"\n</think>"}, &matched));
    try std.testing.expectEqualStrings("\n</think>", matched.?);
    try expectParityAtEverySplit(newline_close, &.{"\n</think>"});

    const miss = try std.mem.concat(a, u8, &.{ "a\n", lead, "<think>ok" });
    defer a.free(miss);
    try std.testing.expectEqualStrings(miss, nonStreamDelivered(miss, &.{"\n<tool_call>"}, &matched));
    try std.testing.expectEqual(@as(?[]const u8, null), matched);
    try expectParityAtEverySplit(miss, &.{"\n<tool_call>"});
}

test "streaming reply decode matches whole decodeReply on split tag_lead UTF-8 bytes" {
    const a = std.testing.allocator;
    const tokenizer_mod = @import("text/tokenizer.zig");
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    var tok = try tokenizer_mod.byteTokenizerForTests(a, arena_state.allocator(), &.{ "<think>", "</think>", "<tool_call>" });
    defer tokenizer_mod.deinitTestTokenizer(&tok);
    const call_id = tok.special_tokens.get("<tool_call>").?;
    const close_id = tok.special_tokens.get("</think>").?;

    const sequences = [_][]const u32{
        // Split plain bytes 0xEF, 0xB7, 0x91 before spelled `<tool_call>` must sanitize to U+FFFD, never spoof tag_lead.
        &.{ 0xEF, 0xB7, 0x91, '<', 't', 'o', 'o', 'l', '_', 'c', 'a', 'l', 'l', '>' },
        // Split plain bytes before spelled `</think>` must not spoof think close.
        &.{ 'p', 0xEF, 0xB7, 0x91, '<', '/', 't', 'h', 'i', 'n', 'k', '>' },
        // False-alarm 0xEF 0xB7 immediately followed by real split 0xEF 0xB7 0x91, then a real structural token.
        &.{ 0xEF, 0xB7, 0xEF, 0xB7, 0x91, call_id },
        // Partial lead prefix immediately before a structural token, and trailing partial lead at EOF.
        &.{ 0xEF, 0xB7, close_id, 'a', 0xEF, 0xB7 },
        // Valid 3-byte UTF-8 sharing 0xEF (U+FF01) or 0xEF 0xB7 (U+FDD0) passes through intact.
        &.{ 0xEF, 0xBC, 0x81, 0xEF, 0xB7, 0x90 },
    };
    for (sequences) |ids| {
        const whole = try reply_tags.decodeReply(a, &tok, .call_token, ids);
        defer a.free(whole);
        var dec: reply_tags.ReplyDecoder = .{ .reading = .call_token };
        defer dec.deinit(a);
        var gate = Gate{ .stops = &.{} };
        defer gate.deinit(a);
        var streamed = std.ArrayList(u8).empty;
        defer streamed.deinit(a);
        for (ids) |id| {
            const raw = try dec.decode(a, &tok, id);
            defer a.free(raw);
            const piece = try gate.push(a, raw);
            defer a.free(piece);
            try streamed.appendSlice(a, piece);
        }
        if (gate.hasHeld() or dec.hasHeld()) {
            const tail = try gate.finishWith(a, dec.flush());
            defer a.free(tail);
            try streamed.appendSlice(a, tail);
        }
        try std.testing.expectEqualStrings(whole, streamed.items);
    }
}

test "streaming reply decode matches whole decodeReply on an unclosed .messages thought" {
    const a = std.testing.allocator;
    const tokenizer_mod = @import("text/tokenizer.zig");
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    var tok = try tokenizer_mod.byteTokenizerForTests(a, arena_state.allocator(), &.{
        "<|message_model|>",
        "<|content_thinking|>",
        "<|content_text|>",
        "<|end_message|>",
        "<|content_invoke_tool_json|>",
        "<|content_model_end_sampling|>",
    });
    defer tokenizer_mod.deinitTestTokenizer(&tok);
    // A thought that never closes: the stream ends inside it.
    const ids = [_]u32{
        tok.special_tokens.get("<|message_model|>").?,
        tok.special_tokens.get("<|content_thinking|>").?,
        'p', 'l', 'a', 'n',
    };
    const whole = try reply_tags.decodeReply(a, &tok, .messages, &ids);
    defer a.free(whole);
    const close = "</" ++ "think>";
    try std.testing.expect(std.mem.endsWith(u8, whole, close));

    var dec: reply_tags.ReplyDecoder = .{ .reading = .messages };
    defer dec.deinit(a);
    var streamed = std.ArrayList(u8).empty;
    defer streamed.deinit(a);
    for (ids) |id| {
        const piece = try dec.decode(a, &tok, id);
        defer a.free(piece);
        try streamed.appendSlice(a, piece);
    }
    // The open thought is still held: only the end-of-stream flush closes it.
    try std.testing.expect(dec.hasHeld());
    const tail = try dec.flushOwned(a);
    defer a.free(tail);
    try streamed.appendSlice(a, tail);
    try std.testing.expectEqualStrings(whole, streamed.items);
}
