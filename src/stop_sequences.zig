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

/// Earliest byte index where `stop` matches in `text` ignoring structural tag leads; aligned before at most
/// one immediately preceding lead (`reply_tags.leadLenBefore`) so a cut never leaves an orphan lead at the
/// end of `text[0..idx]` while consecutive marker runs do not force unbounded holdback.
fn findStopWithLeads(text: []const u8, stop: []const u8) ?usize {
    var i: usize = 0;
    while (i < text.len) {
        i = skipLeads(text, i);
        if (i >= text.len) return null;
        if (matchesStopAt(text, i, stop)) return i - reply_tags.leadLenBefore(text, i);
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
        i = skipLeads(text, i);
        // At most one immediately preceding structural lead can attach to a following stop match
        // (matching `findStopWithLeads`); flush any earlier leading markers so `held` stays
        // bounded instead of growing 3n bytes on marker runs (`proof/sampler-stop/StopHoldback.lean:lead_unbounded`).
        if (i >= text.len) return i - reply_tags.leadLenBefore(text, i);
        for (stops) |stop| {
            if (stop.len > 0 and isPrefixOfStopWithLeads(text, i, stop)) {
                return i - reply_tags.leadLenBefore(text, i);
            }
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

    /// Feed one token's decoded bytes into `out` (reusing its capacity), returning the slice safe to deliver now.
    /// In the common no-stop, clean-UTF-8 case, returns `text` directly with zero copies and zero allocations;
    /// callers must not mutate `text` before consuming the returned slice.
    pub fn pushInto(self: *Gate, allocator: std.mem.Allocator, text: []const u8, out: *std.ArrayList(u8)) ![]const u8 {
        if (self.matched != null) {
            out.clearRetainingCapacity();
            return out.items;
        }
        if (self.stops.len == 0 and self.carry_len == 0 and self.held.items.len == 0 and utf8TrailingIncomplete(text) == 0) {
            out.clearRetainingCapacity();
            self.released += text.len;
            return text;
        }
        try self.held.appendSlice(allocator, self.carry[0..self.carry_len]);
        self.carry_len = 0;
        try self.held.appendSlice(allocator, text);
        const tail = utf8TrailingIncomplete(self.held.items);
        @memcpy(self.carry[0..tail], self.held.items[self.held.items.len - tail ..]);
        self.carry_len = @intCast(tail);
        self.held.shrinkRetainingCapacity(self.held.items.len - tail);
        return self.releaseInto(allocator, false, out);
    }

    /// Feed one token's decoded bytes; the result is the text safe to deliver now (caller frees).
    pub fn push(self: *Gate, allocator: std.mem.Allocator, text: []const u8) ![]u8 {
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(allocator);
        const piece = try self.pushInto(allocator, text, &out);
        if (out.items.len == 0 and piece.len > 0) return allocator.dupe(u8, piece);
        return out.toOwnedSlice(allocator);
    }

    /// The generation ended: resolve what is held (a stop that completed, else the plain tail) with
    /// the unfinished character after it, delivered as the bytes the model produced.
    pub fn finish(self: *Gate, allocator: std.mem.Allocator) ![]u8 {
        return self.finishWith(allocator, "");
    }

    /// `finish`, appending any trailing plain bytes a streaming decoder held (`reply_tags.ReplyDecoder.flush`),
    /// writing released bytes into `out` (reusing its capacity) and returning `out.items`.
    pub fn finishWithInto(self: *Gate, allocator: std.mem.Allocator, extra: []const u8, out: *std.ArrayList(u8)) ![]const u8 {
        // A stop already fired: nothing more is delivered (post-stop bytes, including
        // any incomplete UTF-8 carry, were discarded by `releaseInto`).
        if (self.matched != null) {
            out.clearRetainingCapacity();
            return out.items;
        }
        try self.held.appendSlice(allocator, self.carry[0..self.carry_len]);
        self.carry_len = 0;
        try self.held.appendSlice(allocator, extra);
        return self.releaseInto(allocator, true, out);
    }

    /// `finish`, appending any trailing plain bytes a streaming decoder held (`reply_tags.ReplyDecoder.flush`).
    pub fn finishWith(self: *Gate, allocator: std.mem.Allocator, extra: []const u8) ![]u8 {
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(allocator);
        _ = try self.finishWithInto(allocator, extra, &out);
        return out.toOwnedSlice(allocator);
    }

    fn releaseInto(self: *Gate, allocator: std.mem.Allocator, final: bool, out: *std.ArrayList(u8)) ![]const u8 {
        out.clearRetainingCapacity();
        const buf = self.held.items;
        const wait_from = if (final) buf.len else pendingStart(buf, self.stops);
        var n = wait_from;
        var matched_stop: ?[]const u8 = null;
        // A completed stop waits for a held prefix that starts EARLIER: it could still complete as the earlier match.
        if (earliest(buf, self.stops)) |hit| if (hit.index <= wait_from) {
            n = hit.index;
            matched_stop = hit.stop;
        };
        try out.appendSlice(allocator, buf[0..n]);
        if (matched_stop) |stop| {
            if (self.matched == null) {
                var line: [160]u8 = undefined;
                log.info("{s}\n", .{matchLine(&line, stop)});
            }
            self.matched = stop;
        }
        self.released += n;
        if (self.matched != null) {
            self.held.clearRetainingCapacity();
            // Discard post-stop bytes too: `pushInto` parked a trailing incomplete
            // UTF-8 sequence in `carry` before this release; it must not leak out
            // via a later `finish()`/`finishWith()`.
            self.carry_len = 0;
        } else {
            std.mem.copyForwards(u8, buf[0 .. buf.len - n], buf[n..]);
            self.held.shrinkRetainingCapacity(buf.len - n);
        }
        return out.items;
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

test "Gate.pushInto and finishWithInto: bit-exact parity with push and finishWith plus zero-copy fast path" {
    const a = std.testing.allocator;
    const lead = reply_tags.Reading.call_token.lead();

    const Case = struct {
        fragments: []const []const u8,
        stops: []const []const u8,
        extra: []const u8 = "",
    };

    const cases = [_]Case{
        // No stops, clean ASCII (fast path)
        .{ .fragments = &.{ "hello", " ", "world", "!" }, .stops = &.{} },
        // No stops, split 4-byte UTF-8 emoji across tokens + clean ASCII before and after
        .{ .fragments = &.{ "hi ", "\xF0\x9F", "\x8E\x89", " clean" }, .stops = &.{} },
        // No stops, incomplete UTF-8 at EOF flushed via finishWithInto
        .{ .fragments = &.{ "tail", "\xE2\x82" }, .stops = &.{}, .extra = "\xAC" },
        // Active stop: partial prefix held then matched
        .{ .fragments = &.{ "alpha", "ST", "OP", "beta" }, .stops = &.{"STOP"} },
        // Active stop: partial prefix held then diverged (non-match release), then trailing partial flushed
        .{ .fragments = &.{ "a", "ST", "X", "b", "ST", "O" }, .stops = &.{"STOP"} },
        // Overlapping stops where shorter waits for earlier longer prefix
        .{ .fragments = &.{ "x", "A", "B", "C", "D", "y" }, .stops = &.{ "ABCD", "BC" } },
        .{ .fragments = &.{ "x", "A", "B", "C", "X", "y" }, .stops = &.{ "ABCD", "BC" } },
        // Structural tag lead across stop boundary
        .{ .fragments = &.{ "plan\n", lead, "</think>", "answer" }, .stops = &.{"\n</think>"} },
        // Empty stop list with structural tag lead (fast path must still preserve lead)
        .{ .fragments = &.{ "a", lead, "<think>", "b" }, .stops = &.{} },
    };

    for (cases) |c| {
        var g_alloc = Gate{ .stops = c.stops };
        defer g_alloc.deinit(a);
        var g_into = Gate{ .stops = c.stops };
        defer g_into.deinit(a);

        var out_buf: std.ArrayList(u8) = .empty;
        defer out_buf.deinit(a);
        var acc_alloc: std.ArrayList(u8) = .empty;
        defer acc_alloc.deinit(a);
        var acc_into: std.ArrayList(u8) = .empty;
        defer acc_into.deinit(a);

        for (c.fragments) |frag| {
            const p_alloc = try g_alloc.push(a, frag);
            defer a.free(p_alloc);
            const p_into = try g_into.pushInto(a, frag, &out_buf);

            try std.testing.expectEqualStrings(p_alloc, p_into);
            try std.testing.expectEqual(g_alloc.released, g_into.released);
            try std.testing.expectEqual(g_alloc.hasHeld(), g_into.hasHeld());
            try std.testing.expectEqual(g_alloc.matched != null, g_into.matched != null);
            if (g_alloc.matched) |m| try std.testing.expectEqualStrings(m, g_into.matched.?);

            try acc_alloc.appendSlice(a, p_alloc);
            try acc_into.appendSlice(a, p_into);
            if (g_alloc.matched != null) break;
        }
        if (g_alloc.matched == null and (g_alloc.hasHeld() or c.extra.len > 0)) {
            const f_alloc = try g_alloc.finishWith(a, c.extra);
            defer a.free(f_alloc);
            const f_into = try g_into.finishWithInto(a, c.extra, &out_buf);
            try std.testing.expectEqualStrings(f_alloc, f_into);
            try std.testing.expectEqual(g_alloc.released, g_into.released);
            try acc_alloc.appendSlice(a, f_alloc);
            try acc_into.appendSlice(a, f_into);
        }
        try std.testing.expectEqualStrings(acc_alloc.items, acc_into.items);
    }

    // Verify zero-copy fast-path returns the exact input slice pointer without touching `out` or `held`.
    {
        var g = Gate{ .stops = &.{} };
        defer g.deinit(a);
        var out_buf: std.ArrayList(u8) = .empty;
        defer out_buf.deinit(a);
        const tok = "hello UTF-8 \xF0\x9F\x8E\x89";
        const got = try g.pushInto(a, tok, &out_buf);
        try std.testing.expectEqual(tok.ptr, got.ptr);
        try std.testing.expectEqual(tok.len, got.len);
        try std.testing.expectEqual(tok.len, g.released);
        try std.testing.expectEqual(@as(usize, 0), out_buf.capacity);
        try std.testing.expectEqual(@as(usize, 0), g.held.capacity);
    }
}

test "ReplyDecoder.decodeInto + Gate.pushInto: O(1) allocations over 1,000 streamed tokens vs O(N) before" {
    const CountingAllocator = struct {
        child: std.mem.Allocator,
        alloc_count: usize = 0,
        remap_count: usize = 0,

        fn allocator(self: *@This()) std.mem.Allocator {
            return .{
                .ptr = self,
                .vtable = &.{
                    .alloc = allocFn,
                    .resize = resizeFn,
                    .remap = remapFn,
                    .free = freeFn,
                },
            };
        }

        fn allocFn(ctx: *anyopaque, len: usize, alignment: std.mem.Alignment, ret_addr: usize) ?[*]u8 {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.alloc_count += 1;
            return self.child.rawAlloc(len, alignment, ret_addr);
        }

        fn resizeFn(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) bool {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            return self.child.rawResize(memory, alignment, new_len, ret_addr);
        }

        fn remapFn(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) ?[*]u8 {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.remap_count += 1;
            return self.child.rawRemap(memory, alignment, new_len, ret_addr);
        }

        fn freeFn(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, ret_addr: usize) void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.child.rawFree(memory, alignment, ret_addr);
        }
    };

    const a = std.testing.allocator;
    const tokenizer_mod = @import("text/tokenizer.zig");
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    var tok = try tokenizer_mod.byteTokenizerForTests(a, arena_state.allocator(), &.{ "<think>", "</think>", "<tool_call>" });
    defer tokenizer_mod.deinitTestTokenizer(&tok);

    const open_id = tok.special_tokens.get("<think>").?;
    const close_id = tok.special_tokens.get("</think>").?;
    // Pattern includes special tokens, ASCII, split UTF-8, and partial stop prefixes ("ST" then "X").
    const pattern = [_]u32{ open_id, 'a', 'b', 'c', 0xF0, 0x9F, 0x8E, 0x89, 'S', 'T', 'X', close_id };

    const stop_sets = [_][]const []const u8{
        &.{},
        &.{ "STOP", "\n\nUser:" },
    };

    for (stop_sets) |stops| {
        // Baseline: allocating decode + push scales linearly (O(N) heap allocations across 1,000 tokens;
        // held UTF-8 carry / stop-prefix tokens return empty slices without allocating).
        var baseline_counter = CountingAllocator{ .child = a };
        {
            const ca = baseline_counter.allocator();
            var dec: reply_tags.ReplyDecoder = .{ .reading = .call_token };
            var gate = Gate{ .stops = stops };
            defer gate.deinit(ca);
            for (0..1000) |i| {
                const raw = try dec.decode(ca, &tok, pattern[i % pattern.len]);
                defer ca.free(raw);
                const piece = try gate.push(ca, raw);
                defer ca.free(piece);
            }
        }
        try std.testing.expect(baseline_counter.alloc_count >= 1500);

        // Optimized: decodeInto + pushInto does O(1) warmup allocations and 0 steady-state allocations over 1,000 tokens.
        var opt_counter = CountingAllocator{ .child = a };
        {
            const ca = opt_counter.allocator();
            var dec: reply_tags.ReplyDecoder = .{ .reading = .call_token };
            var gate = Gate{ .stops = stops };
            defer gate.deinit(ca);
            var raw_buf: std.ArrayList(u8) = .empty;
            defer raw_buf.deinit(ca);
            var tok_buf: std.ArrayList(u8) = .empty;
            defer tok_buf.deinit(ca);

            // Warmup: one full pattern.
            for (pattern) |id| {
                const raw = try dec.decodeInto(ca, &tok, id, &raw_buf);
                _ = try gate.pushInto(ca, raw, &tok_buf);
            }
            const after_warmup = opt_counter.alloc_count + opt_counter.remap_count;
            try std.testing.expect(after_warmup <= 8);

            // 1,000 steady-state tokens: strictly 0 allocations.
            var delivered: usize = 0;
            for (0..1000) |i| {
                const raw = try dec.decodeInto(ca, &tok, pattern[i % pattern.len], &raw_buf);
                const piece = try gate.pushInto(ca, raw, &tok_buf);
                delivered += piece.len;
            }
            if (gate.hasHeld() or dec.hasHeld()) {
                const tail = try gate.finishWithInto(ca, dec.flush(), &tok_buf);
                delivered += tail.len;
            }
            try std.testing.expect(delivered > 0);
            try std.testing.expectEqual(after_warmup, opt_counter.alloc_count + opt_counter.remap_count);
        }
    }

    // Pure ASCII 1,000 tokens without stops: baseline allocates >= 2,000 times (decode + push per token),
    // while decodeInto + pushInto warms raw_buf once (<= 2 allocs) and performs 0 steady-state allocs.
    {
        var base_ascii = CountingAllocator{ .child = a };
        {
            const ca = base_ascii.allocator();
            var dec: reply_tags.ReplyDecoder = .{ .reading = .text };
            var gate = Gate{ .stops = &.{} };
            defer gate.deinit(ca);
            for (0..1000) |i| {
                const raw = try dec.decode(ca, &tok, @intCast('a' + (i % 26)));
                defer ca.free(raw);
                const piece = try gate.push(ca, raw);
                defer ca.free(piece);
            }
        }
        try std.testing.expect(base_ascii.alloc_count >= 2000);

        var opt_ascii = CountingAllocator{ .child = a };
        {
            const ca = opt_ascii.allocator();
            var dec: reply_tags.ReplyDecoder = .{ .reading = .text };
            var gate = Gate{ .stops = &.{} };
            defer gate.deinit(ca);
            var raw_buf: std.ArrayList(u8) = .empty;
            defer raw_buf.deinit(ca);
            var tok_buf: std.ArrayList(u8) = .empty;
            defer tok_buf.deinit(ca);

            _ = try gate.pushInto(ca, try dec.decodeInto(ca, &tok, 'a', &raw_buf), &tok_buf);
            const after_warmup = opt_ascii.alloc_count + opt_ascii.remap_count;
            try std.testing.expect(after_warmup <= 2);

            var delivered: usize = 0;
            for (0..1000) |i| {
                const raw = try dec.decodeInto(ca, &tok, @intCast('a' + (i % 26)), &raw_buf);
                const piece = try gate.pushInto(ca, raw, &tok_buf);
                delivered += piece.len;
            }
            try std.testing.expectEqual(@as(usize, 1000), delivered);
            try std.testing.expectEqual(after_warmup, opt_ascii.alloc_count + opt_ascii.remap_count);
            try std.testing.expectEqual(@as(usize, 0), tok_buf.capacity);
            try std.testing.expectEqual(@as(usize, 0), gate.held.capacity);
        }
    }
}

test "hunt repro: stop_sequences.Gate leaks trailing incomplete UTF-8 carry bytes after stop match" {
    const a = std.testing.allocator;
    const stops = [_][]const u8{"STOP"};

    // 1-, 2-, and 3-byte incomplete UTF-8 sequences trailing a stop match must all be discarded.
    for ([_][]const u8{ "\xC3", "\xE2", "\xE2\x82", "\xF0\x9F\x8E" }) |trailing_carry| {
        var gate = Gate{ .stops = &stops };
        defer gate.deinit(a);
        const tok = try std.mem.concat(a, u8, &.{ "helloSTOP", trailing_carry });
        defer a.free(tok);

        const piece = try gate.push(a, tok);
        defer a.free(piece);
        try std.testing.expectEqualStrings("hello", piece);
        try std.testing.expectEqualStrings("STOP", gate.matched.?);
        try std.testing.expectEqual(@as(usize, 5), gate.released);
        try std.testing.expect(!gate.hasHeld());

        // Subsequent push/pushInto and finish/finishWith/finishWithInto must all remain silent.
        const extra_push = try gate.push(a, "after-stop\xE2");
        defer a.free(extra_push);
        try std.testing.expectEqualStrings("", extra_push);
        try std.testing.expect(!gate.hasHeld());
        try std.testing.expectEqual(@as(usize, 5), gate.released);

        const tail = try gate.finish(a);
        defer a.free(tail);
        try std.testing.expectEqualStrings("", tail);

        const tail_extra = try gate.finishWith(a, "decoder-tail");
        defer a.free(tail_extra);
        try std.testing.expectEqualStrings("", tail_extra);
        try std.testing.expectEqual(@as(usize, 5), gate.released);
    }

    // Multi-byte UTF-8 stop split across tokens with trailing incomplete UTF-8 carry after the match.
    {
        const utf8_stops = [_][]const u8{"X\xE2\x82\xAC"};
        var gate = Gate{ .stops = &utf8_stops };
        defer gate.deinit(a);
        const p1 = try gate.push(a, "hiX\xE2");
        defer a.free(p1);
        try std.testing.expectEqualStrings("hi", p1);
        try std.testing.expect(gate.matched == null);
        try std.testing.expect(gate.hasHeld());

        const p2 = try gate.push(a, "\x82\xAC\xF0\x9F");
        defer a.free(p2);
        try std.testing.expectEqualStrings("", p2);
        try std.testing.expectEqualStrings("X\xE2\x82\xAC", gate.matched.?);
        try std.testing.expect(!gate.hasHeld());

        const tail = try gate.finishWith(a, "\x8E\x89");
        defer a.free(tail);
        try std.testing.expectEqualStrings("", tail);
    }

    // Overlapping stops with incomplete carry resolved at EOF must still discard post-stop carry.
    {
        const overlap = [_][]const u8{ "ABCD", "BC" };
        var gate = Gate{ .stops = &overlap };
        defer gate.deinit(a);
        const p1 = try gate.push(a, "xABC\xE2");
        defer a.free(p1);
        try std.testing.expectEqualStrings("x", p1);
        try std.testing.expect(gate.matched == null);
        try std.testing.expect(gate.hasHeld());

        const tail = try gate.finish(a);
        defer a.free(tail);
        try std.testing.expectEqualStrings("A", tail);
        try std.testing.expectEqualStrings("BC", gate.matched.?);
        try std.testing.expect(!gate.hasHeld());

        const tail2 = try gate.finish(a);
        defer a.free(tail2);
        try std.testing.expectEqualStrings("", tail2);
    }
}

test "proof-anchored StopHoldback: leading structural markers flush boundedly while preserving parity and carry bounds" {
    // Anchored to `proof/sampler-stop/StopHoldback.lean`: `lead_unbounded`, `gate_whole`, `gate_bytewise`,
    // `gate_safe`, and `carry_bound`.
    const a = std.testing.allocator;
    const lead = reply_tags.Reading.call_token.lead();
    const n_leads: usize = 32;

    // 1. Streaming 32 consecutive structural markers (both per-marker and bytewise) with stop "X"
    //    must keep `held <= 3` bytes and `carry_len <= 3` bytes after every push (never 3n).
    const stops_x = [_][]const u8{"X"};
    for ([_]bool{ false, true }) |bytewise| {
        var gate = Gate{ .stops = &stops_x };
        defer gate.deinit(a);
        var out: std.ArrayList(u8) = .empty;
        defer out.deinit(a);
        var total_raw: std.ArrayList(u8) = .empty;
        defer total_raw.deinit(a);

        for (0..n_leads) |_| {
            try total_raw.appendSlice(a, lead);
            if (bytewise) {
                for (lead) |b| {
                    const p = try gate.push(a, &.{b});
                    defer a.free(p);
                    try out.appendSlice(a, p);
                    try std.testing.expect(gate.held.items.len <= lead.len);
                    try std.testing.expect(gate.carry_len <= 3);
                }
            } else {
                const p = try gate.push(a, lead);
                defer a.free(p);
                try out.appendSlice(a, p);
                try std.testing.expect(gate.held.items.len <= lead.len);
                try std.testing.expect(gate.carry_len <= 3);
            }
        }
        // Leading (n_leads - 1) markers were already flushed; only 1 lead remains held.
        try std.testing.expectEqual((n_leads - 1) * lead.len, out.items.len);
        try std.testing.expectEqual(lead.len, gate.held.items.len);

        // Terminating with "X" cuts before the single immediately preceding lead, matching `earliest`.
        try total_raw.appendSlice(a, "Xtail");
        const p_stop = try gate.push(a, "Xtail");
        defer a.free(p_stop);
        try out.appendSlice(a, p_stop);
        try std.testing.expectEqualStrings("X", gate.matched.?);
        try std.testing.expect(!gate.hasHeld());
        var want_stop: ?[]const u8 = null;
        const want = nonStreamDelivered(total_raw.items, &stops_x, &want_stop);
        try std.testing.expectEqualStrings(want, out.items);
        try std.testing.expectEqualStrings("X", want_stop.?);
        const visible = (try reply_tags.withoutLead(a, out.items)) orelse try a.dupe(u8, out.items);
        defer a.free(visible);
        try std.testing.expect(std.mem.indexOf(u8, visible, "X") == null);
    }

    // 2. Parity (`gate_whole` / `gate_bytewise`) on multi-lead runs before hits, non-hits, EOF, and overlap stops.
    const c_hit = try std.mem.concat(a, u8, &.{ lead, lead, lead, "Xtail" });
    defer a.free(c_hit);
    const c_miss = try std.mem.concat(a, u8, &.{ lead, lead, lead, "Ytail" });
    defer a.free(c_miss);
    const c_eof = try std.mem.concat(a, u8, &.{ lead, lead, lead });
    defer a.free(c_eof);
    const c_ov1 = try std.mem.concat(a, u8, &.{ "hi", lead, lead, lead, "ABCD!" });
    defer a.free(c_ov1);
    const c_ov2 = try std.mem.concat(a, u8, &.{ "hi", lead, lead, lead, "ABC" });
    defer a.free(c_ov2);
    const c_mid = try std.mem.concat(a, u8, &.{ "A", lead, "B" });
    defer a.free(c_mid);
    const cases = [_]struct { text: []const u8, stops: []const []const u8 }{
        .{ .text = c_hit, .stops = &.{"X"} },
        .{ .text = c_miss, .stops = &.{"X"} },
        .{ .text = c_eof, .stops = &.{"X"} },
        .{ .text = c_ov1, .stops = &.{ "ABCD", "BC" } },
        .{ .text = c_ov2, .stops = &.{ "ABCD", "BC" } },
        .{ .text = c_mid, .stops = &.{ "ABCD", "B" } },
    };
    for (cases) |c| {
        // Every 2-way split + bytewise (`gate_whole` / `gate_bytewise`) in <1 ms.
        for (0..c.text.len + 1) |i| try expectParity(&.{ c.text[0..i], c.text[i..] }, c.stops);
        var byte_frags: [64][]const u8 = undefined;
        for (c.text, 0..) |_, idx| byte_frags[idx] = c.text[idx .. idx + 1];
        try expectParity(byte_frags[0..c.text.len], c.stops);
    }
}
