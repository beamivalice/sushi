const std = @import("std");
const builtin = @import("builtin");
const build_options = @import("build_options");
const tokenizer_mod = @import("text/tokenizer.zig");
const Tokenizer = tokenizer_mod.Tokenizer;
const reply_tags = @import("reply_tags.zig");
const abi = @import("text_chat_abi.zig");
const tool_syntax = @import("tool_syntax.zig");
const tool_reading = @import("tool_reading.zig");
const Reading = reply_tags.Reading;
const TagAt = reply_tags.TagAt;
const Tags = reply_tags.Tags;
const ThinkOpen = tool_reading.ThinkOpen;
const nextThinkOpenIn = tool_reading.nextThinkOpenIn;
const nextThinkOpen = tool_reading.nextThinkOpen;
const thinkOpenTagLenAt = reply_tags.thinkOpenTagLenAt;
const thinkCloseTagLenAt = reply_tags.thinkCloseTagLenAt;
const thinkOpenLenAt = reply_tags.thinkOpenLenAt;
const leadLenAt = reply_tags.leadLenAt;
const leadLenBefore = reply_tags.leadLenBefore;
const bareLen = reply_tags.bareLen;
const withoutLead = reply_tags.withoutLead;
const ReplyDecoder = reply_tags.ReplyDecoder;
const BARE_INVOKE = tool_syntax.BARE_INVOKE;
const FUNCTION_CALLS_TAG = tool_syntax.FUNCTION_CALLS_TAG;

/// The FIRST unclosed think/thought opener: the earliest `<|channel>thought`
/// or `<think>` in `text` with no matching close tag anywhere after it.
/// Gemma 4 opens a NEW thought channel at the very end of a prose turn (its
/// channel-thought tail behavior) — and sometimes SEVERAL in a row, none of
/// them closed (seen live from the 26B GGUF via pi). Everything from the
/// first such opener onward is dangling thought; cutting at the LAST opener
/// instead leaks the earlier raw tags into visible content. A pos-0 opener is
/// reported too: callers (the split arms / stripTrailingThinkOpen) strip
/// their leading CLOSED block first, so an unclosed opener at the start of the
/// remainder is a genuine dangling re-open (`…<channel|>\n<|channel>thought\n`,
/// 2026-06-19 live) — excluding it leaked the bare opener into content.
const TrailingThinkOpen = struct { pos: usize, after: usize };
fn lastUnclosedThinkOpen(reading: Reading, text: []const u8) ?TrailingThinkOpen {
    var tags: Tags = .{ .reading = reading };
    return lastUnclosedThinkOpenIn(&tags, text);
}

fn lastUnclosedThinkOpenIn(tags: *Tags, text: []const u8) ?TrailingThinkOpen {
    var from: usize = 0;
    while (nextThinkOpenIn(tags, text, from)) |o| {
        const close = tool_reading.firstOutsideCalls(text, o.after, true, tags, if (o.is_think_style) .think_close else .channel_close);
        if (close) |c| {
            // This block IS closed — keep scanning past its close.
            from = c.pos + c.len;
            continue;
        }
        return .{ .pos = o.pos, .after = o.after };
    }
    return null;
}

/// True when `text` could still GROW into `full` with more streamed bytes
/// (strict prefix: "<th", "<think").
fn isPartialTag(text: []const u8, comptime full: []const u8) bool {
    return text.len > 0 and text.len < full.len and std.mem.startsWith(u8, full, text);
}

/// The first `<think>` at or after `from` outside every call's value, and outside an inline code span in the text
/// reading: the one scan every surface and `normalizeEmbeddedThinkBlocks` use.
fn indexOfThinkOpenTag(reading: Reading, text: []const u8, from: usize) ?TagAt {
    return tool_reading.outsideCalls(reading, false, text, from, .think_open);
}

/// The first `</think>` at or after `from` outside every call's value, and outside an inline code span in the text reading.
pub fn indexOfThinkCloseTag(reading: Reading, text: []const u8, from: usize) ?TagAt {
    return tool_reading.outsideCalls(reading, false, text, from, .think_close);
}

fn indexOfThinkCloseTagIn(tags: *Tags, text: []const u8, from: usize) ?TagAt {
    return tool_reading.firstOutsideCalls(text, from, true, tags, .think_close);
}

/// Where a thought's close stands in the text a stream holds.
pub const ThoughtClose = struct { pos: usize, len: usize, is_channel: bool };

/// Which family opened the current thought (`.any` when opened by the prompt template without a literal opener).
pub const ThoughtStyle = enum { any, think, channel };

/// The first close of a thought in `buf` (either family) that no call holds as payload. A stream's text may still grow, so
/// unless `complete` a think close after a backtick that no closing run pairs yet is no close yet: the same text read as
/// the whole reply says where the thought ends.
pub fn thoughtClose(reading: Reading, buf: []const u8, complete: bool) ?ThoughtClose {
    return thoughtCloseStyled(reading, buf, complete, .any);
}

/// Like `thoughtClose`, constrained to the opener family `style` so `<channel|>` inside a `<think>` block (or
/// `</think>` inside a `<|channel>thought` block) never prematurely closes the thought.
pub fn thoughtCloseStyled(reading: Reading, buf: []const u8, complete: bool, style: ThoughtStyle) ?ThoughtClose {
    const close = thoughtCloseIn(reading, buf, complete, style) orelse return null;
    // In `.text`, a call before the close may take it as payload once more bytes arrive (a tag dialect ends a value by
    // what follows its close), so only the reply's end settles a close after a call opener. Where think tags are tokens,
    // `firstOutsideCalls` ensures openers inside a thought never swallow its close, so the thought closes live.
    if (!complete and reading == .text) if (leakedToolMarkupStart(reading, buf)) |opener| if (opener < close.pos) return null;
    return close;
}

fn thoughtCloseIn(reading: Reading, buf: []const u8, complete: bool, style: ThoughtStyle) ?ThoughtClose {
    // `buf` is a thought's text: the stream's thought arm holds nothing else.
    var tags: Tags = .{ .reading = reading, .complete = complete, .opened = true };
    const think = if (style != .channel) tool_reading.firstOutsideCalls(buf, 0, true, &tags, .think_close) else null;
    const unresolved = tags.unresolved;
    const channel = if (style != .think)
        (if (tool_reading.firstOutsideCalls(buf, 0, true, &tags, .channel_close)) |c| c.pos else null)
    else
        null;
    if (unresolved) |u| if (channel == null or u < channel.?) return null;
    const t = think orelse return if (channel) |c| .{ .pos = c, .len = "<channel|>".len, .is_channel = true } else null;
    if (channel) |c| if (c < t.pos) return .{ .pos = c, .len = "<channel|>".len, .is_channel = true };
    return .{ .pos = t.pos, .len = t.len, .is_channel = false };
}

/// Start of the backtick run that opens a code span still unpaired at the end of `text`, or null. A model writing
/// about its own format quotes the tag in backticks (`` `<think>plan</think>` ``): inside a span a close tag is text,
/// not the end of the thought. A span ends with its line and needs its closing run on it: a tag after this run is
/// decided only by the bytes that follow (`Tags.complete`). Three backticks are a fence, not a span.
pub fn openCodeSpanStart(text: []const u8) ?usize {
    const line = if (std.mem.lastIndexOfScalar(u8, text, '\n')) |nl| nl + 1 else 0;
    var span = CodeSpan{ .at = line };
    span.feed(text[line..]);
    return span.openStart();
}

/// The code-span reading of `openCodeSpanStart` kept over bytes as they arrive, so a stream judges a tag
/// token by the same rule the split applies to the whole reply.
pub const CodeSpan = struct {
    at: usize = 0,
    open: ?usize = null,
    run_start: usize = 0,
    run: usize = 0,

    pub fn feed(self: *CodeSpan, bytes: []const u8) void {
        _ = self.feedCheck(bytes);
    }

    /// Feeds `bytes` into the code-span state using a `@Vector(16, u8)` fast-skip when `run == 0`.
    /// Returns true iff `bytes` contained at least one backtick or newline.
    fn feedCheck(self: *CodeSpan, bytes: []const u8) bool {
        const V16 = @Vector(16, u8);
        const v_bt: V16 = @splat('`');
        const v_nl: V16 = @splat('\n');
        var saw_special = false;
        var i: usize = 0;
        while (i < bytes.len) {
            if (self.run == 0) {
                while (i + 16 <= bytes.len) {
                    const v: V16 = bytes[i..][0..16].*;
                    const hit = (v == v_bt) | (v == v_nl);
                    const raw: u16 = @bitCast(hit);
                    const mask = if (comptime builtin.cpu.arch.endian() == .big) @bitReverse(raw) else raw;
                    if (mask == 0) {
                        i += 16;
                        self.at += 16;
                        continue;
                    }
                    const skip = @ctz(mask);
                    i += skip;
                    self.at += skip;
                    break;
                }
                if (i >= bytes.len) break;
            }
            const b = bytes[i];
            if (b == '`') {
                saw_special = true;
                if (self.run == 0) self.run_start = self.at;
                self.run += 1;
            } else {
                self.settleRun();
                if (b == '\n') {
                    saw_special = true;
                    self.open = null;
                }
            }
            self.at += 1;
            i += 1;
        }
        return saw_special;
    }

    /// A run of one or two backticks opens or closes a span; three or more are a fence.
    fn settleRun(self: *CodeSpan) void {
        if (self.run > 0 and self.run < 3) self.open = if (self.open == null) self.run_start else null;
        self.run = 0;
    }

    /// Start of the span still open after the bytes fed, or null.
    pub fn openStart(self: CodeSpan) ?usize {
        var s = self;
        s.settleRun();
        return s.open;
    }
};

/// What a stream's content arm does with one token (`ContentStream.deliver`).
pub const ContentStep = union(enum) {
    /// A control marker no stream shows.
    marker,
    /// Whitespace leading a content part: never shown.
    drop,
    /// Whitespace at the content's tail: withheld until text follows or the reply ends.
    hold,
    /// The bytes to send now.
    send: []const u8,
};

/// A stream's content arm, token by token, delivering the content the non-stream reply holds
/// (`normalizeEmbeddedThinkBlocks` + `splitThinkBlock`): a think tag outside a code span is structure, a
/// thought re-opened after content goes back to the thought arm, and the content parts around thoughts are
/// trimmed of "\n " and joined by one "\n": a part's leading whitespace never ships, even inside its first token,
/// and a token's trailing whitespace waits for the next text or the end of the reply.
pub const ContentStream = struct {
    reading: Reading,
    span: CodeSpan = .{},
    /// A visible content byte was sent.
    started: bool = false,
    /// The current part has sent nothing yet.
    lead: bool = true,
    held: std.ArrayList(u8) = .empty,
    out: std.ArrayList(u8) = .empty,
    /// Where the reply's tool markup is cut (`MarkupCut`), and the bytes it has not let go yet.
    mark: MarkupCut = .{},
    unsent: std.ArrayList(u8) = .empty,
    /// Tokens `arrive` took that `ready` has not acted on: from a think tag a backtick that nothing has paired yet may quote,
    /// to the byte that decides it. `head` is where the first one starts.
    queue: std.ArrayList(u8) = .empty,
    queued: std.ArrayList(Queued) = .empty,
    head: usize = 0,
    head_token: usize = 0,
    /// A stream that takes thoughts apart before this arm (a tools stream) never opens one here: its think tag is a marker.
    opens_thoughts: bool = true,
    /// How far `ready` has read past the first token for the byte that decides it, and the backticks in a run it stands in.
    look_at: usize = 0,
    look_run: usize = 0,
    look_for: ?usize = null,
    /// Trailing partial prefix of an orphan closer (`</think>` / `<channel|>`) or of an opener (`<think>` /
    /// `<|channel>thought`) held in `.text` reading until the next chunk either completes the tag (so it is structure)
    /// or diverges (flushing as text). `<|channel>thought` is 17 bytes: the whole opener is held, since the byte that
    /// tells a real opener from a word like `"thoughts"` is the one after it.
    partial: [17]u8 = undefined,
    partial_len: u8 = 0,

    const Queued = struct { len: usize, literal: bool = false };

    pub fn deinit(self: *ContentStream, allocator: std.mem.Allocator) void {
        self.held.deinit(allocator);
        self.out.deinit(allocator);
        self.unsent.deinit(allocator);
        self.queue.deinit(allocator);
        self.queued.deinit(allocator);
    }

    /// A token `ready` acts on, in arrival order.
    pub const Ready = union(enum) {
        /// A thought opens here: `takeWaiting` is every later token still queued, which the thought holds.
        opens: []const u8,
        step: struct { step: ContentStep, text: []const u8 },
    };

    /// True while no visible content byte has been delivered or queued in the current part:
    /// only leading `"\n "` whitespace and structural markers precede the current position.
    fn atPartLead(self: *const ContentStream) bool {
        if (!self.lead) return false;
        var pos = self.head;
        for (self.queued.items[self.head_token..]) |q| {
            const tok = self.queue.items[pos..][0..q.len];
            pos += q.len;
            if (std.mem.trimStart(u8, tok, "\n ").len == 0) continue;
            if (!q.literal and isChannelMarkerToken(self.reading, tok)) continue;
            return false;
        }
        return true;
    }

    /// Earliest embedded structural marker inside `s` for `reading`, or null when none appears.
    fn nextEmbeddedMarker(reading: Reading, s: []const u8, at_lead: bool) ?struct { start: usize, len: usize, is_channel_open: bool } {
        const open = reading.open();
        const close = reading.close();
        const b_open = comptime Reading.token.lead() ++ reply_tags.bracket_open;
        const b_close = comptime Reading.token.lead() ++ reply_tags.bracket_close;
        const reads_ch = reading.readsChannel();
        const anchor = open[0];
        if (!reads_ch or anchor == '<') {
            var pos: usize = 0;
            while (std.mem.indexOfScalarPos(u8, s, pos, anchor)) |p| {
                pos = p + 1;
                const tail = s[p..];
                if (std.mem.startsWith(u8, tail, open)) {
                    return .{ .start = p, .len = open.len, .is_channel_open = false };
                }
                if (std.mem.startsWith(u8, tail, close)) {
                    return .{ .start = p, .len = close.len, .is_channel_open = false };
                }
                if (reading != .text) {
                    if (std.mem.startsWith(u8, tail, b_open)) {
                        return .{ .start = p, .len = b_open.len, .is_channel_open = false };
                    }
                    if (std.mem.startsWith(u8, tail, b_close)) {
                        return .{ .start = p, .len = b_close.len, .is_channel_open = false };
                    }
                }
                if (reads_ch) {
                    if (std.mem.startsWith(u8, tail, "<|channel>")) {
                        const after = p + "<|channel>".len;
                        const rest = s[after..];
                        // The byte after `"thought"` decides: a real opener (`"<|channel>thought\n"`) or a word that only
                        // starts with it (`"<|channel>thoughts"`). A chunk may end on the whole opener, so no byte follows
                        // yet: that tail waits in `partial` until the next chunk (or the reply's end) settles it.
                        const opens_thought = std.mem.startsWith(u8, rest, "thought") and
                            after + "thought".len < s.len and !std.ascii.isAlphanumeric(s[after + "thought".len]);
                        // Strip a bare content-channel `<|channel>` only when leading a part and already disambiguated
                        // from `"thought"` (matching `splitThinkBlockKeepingMarkup`); mid-prose `<|channel>` not
                        // followed by `"thought"` stays literal text, and undecided tails wait in `partial`.
                        const leading_content_channel = at_lead and
                            std.mem.trimStart(u8, s[0..p], "\n ").len == 0 and
                            rest.len > 0 and
                            !std.mem.startsWith(u8, rest, "thought") and
                            !(rest.len < "thought".len and std.mem.startsWith(u8, "thought", rest));
                        if (opens_thought or leading_content_channel) {
                            return .{ .start = p, .len = "<|channel>".len, .is_channel_open = opens_thought };
                        }
                    } else if (std.mem.startsWith(u8, tail, "<channel|>")) {
                        return .{ .start = p, .len = "<channel|>".len, .is_channel_open = false };
                    }
                }
            }
            return null;
        }
        var best_start: usize = s.len;
        var best_len: usize = 0;
        var best_ch = false;
        if (std.mem.indexOf(u8, s, open)) |p| {
            best_start = p;
            best_len = open.len;
        }
        if (std.mem.indexOf(u8, s, close)) |p| {
            if (p < best_start) {
                best_start = p;
                best_len = close.len;
                best_ch = false;
            }
        }
        if (reads_ch) {
            var ch_from: usize = 0;
            while (std.mem.indexOfPos(u8, s, ch_from, "<|channel>")) |p| : (ch_from = p + "<|channel>".len) {
                const after = p + "<|channel>".len;
                const rest = s[after..];
                const opens_thought = std.mem.startsWith(u8, rest, "thought") and
                    after + "thought".len < s.len and !std.ascii.isAlphanumeric(s[after + "thought".len]);
                const leading_content_channel = at_lead and
                    std.mem.trimStart(u8, s[0..p], "\n ").len == 0 and
                    rest.len > 0 and
                    !std.mem.startsWith(u8, rest, "thought") and
                    !(rest.len < "thought".len and std.mem.startsWith(u8, "thought", rest));
                if (opens_thought or leading_content_channel) {
                    if (p < best_start) {
                        best_start = p;
                        best_len = "<|channel>".len;
                        best_ch = opens_thought;
                    }
                    break;
                }
            }
            if (std.mem.indexOf(u8, s, "<channel|>")) |p| {
                if (p < best_start) {
                    best_start = p;
                    best_len = "<channel|>".len;
                    best_ch = false;
                }
            }
        }
        if (best_len == 0) return null;
        return .{ .start = best_start, .len = best_len, .is_channel_open = best_ch };
    }

    /// Trailing partial prefix of a closer (`</think>`, `<channel|>`) or opener (`<think>`, `<|channel>thought`)
    /// a `.text` chunk ends on: holds every strict prefix and the whole 17-byte `"<|channel>thought"` so the byte
    /// after it decides whether it opens a thought or spells a word like `"thoughts"`.
    fn partialTagHoldLen(s: []const u8) usize {
        if (s.len == 0) return 0;
        const win_start = s.len -| "<|channel>thought".len;
        const rel = std.mem.lastIndexOfScalar(u8, s[win_start..], '<') orelse return 0;
        const tail = s[win_start + rel ..];
        if (tail.len == 1) return 1;
        return switch (tail[1]) {
            't' => if (tail.len < BARE_THINK_OPENER.len and std.mem.startsWith(u8, BARE_THINK_OPENER, tail)) tail.len else 0,
            '/' => if (tail.len < BARE_THINK_CLOSER.len and std.mem.startsWith(u8, BARE_THINK_CLOSER, tail)) tail.len else 0,
            'c' => if (tail.len < "<channel|>".len and std.mem.startsWith(u8, "<channel|>", tail)) tail.len else 0,
            '|' => if (tail.len <= "<|channel>thought".len and std.mem.startsWith(u8, "<|channel>thought", tail)) tail.len else 0,
            else => 0,
        };
    }

    fn queuePiece(self: *ContentStream, allocator: std.mem.Allocator, piece: []const u8) !void {
        try self.queuePieceLiteral(allocator, piece, false);
    }

    fn queuePieceLiteral(self: *ContentStream, allocator: std.mem.Allocator, piece: []const u8, literal: bool) !void {
        try self.queue.appendSlice(allocator, piece);
        try self.queued.append(allocator, .{ .len = piece.len, .literal = literal });
    }

    /// Move any held trailing partial opener/closer prefix into the queue (called at reply end or when a thought opens).
    pub fn flushPartial(self: *ContentStream, allocator: std.mem.Allocator) !void {
        if (self.partial_len == 0) return;
        const plen = self.partial_len;
        var pbuf: [17]u8 = undefined;
        @memcpy(pbuf[0..plen], self.partial[0..plen]);
        self.partial_len = 0;
        // A reply that ends on the whole `"<|channel>thought"` opener has no byte after it to read: the split reads
        // such a tail as the opener it spells, so the marker and the word open the thought here too.
        if (plen == "<|channel>thought".len and std.mem.eql(u8, pbuf[0..plen], "<|channel>thought")) {
            try self.queuePiece(allocator, "<|channel>");
            try self.queuePiece(allocator, "thought");
            return;
        }
        try self.queuePieceLiteral(allocator, pbuf[0..plen], !self.atPartLead());
    }

    /// The content arm takes a token of the generation. Whether it opens a thought, closes one or is text
    /// can depend on bytes to come (`ready`), so a token is acted on only through `ready`.
    /// Splits coalesced chunks (e.g. `stop_sequences.Gate` holding `"\n"` and releasing `"\n" ++ reading.open()`)
    /// at embedded structural marker boundaries so think/channel detection never depends on chunk boundaries,
    /// and in `.text` reading holds partial opener (`<think>` / `<|channel>thought`) and closer
    /// (`</think>` / `<channel|>`) tails so split tags never leak.
    pub fn arrive(self: *ContentStream, allocator: std.mem.Allocator, tt: []const u8) !void {
        if (self.head_token == self.queued.items.len) {
            self.queue.clearRetainingCapacity();
            self.queued.clearRetainingCapacity();
            self.head = 0;
            self.head_token = 0;
            self.look_for = null;
        }
        var stack_buf: [256]u8 = undefined;
        var heap_buf: ?[]u8 = null;
        defer if (heap_buf) |b| allocator.free(b);
        const input: []const u8 = if (self.partial_len > 0) blk: {
            const plen: usize = self.partial_len;
            const total = plen + tt.len;
            if (total <= stack_buf.len) {
                @memcpy(stack_buf[0..plen], self.partial[0..plen]);
                @memcpy(stack_buf[plen..total], tt);
                self.partial_len = 0;
                break :blk stack_buf[0..total];
            } else {
                const buf = try allocator.alloc(u8, total);
                heap_buf = buf;
                @memcpy(buf[0..plen], self.partial[0..plen]);
                @memcpy(buf[plen..total], tt);
                self.partial_len = 0;
                break :blk buf;
            }
        } else tt;

        if (input.len == 0) {
            try self.queuePiece(allocator, input);
            return;
        }
        const anchor = self.reading.open()[0];
        if ((!self.reading.readsChannel() or anchor == '<') and std.mem.indexOfScalar(u8, input, anchor) == null) {
            try self.queuePieceLiteral(allocator, input, true);
            return;
        }
        if (isThinkOpenExact(self.reading, std.mem.trimEnd(u8, input, "\n"))) {
            try self.queuePiece(allocator, input);
            return;
        }
        var rem = input;
        while (rem.len > 0) {
            const m = nextEmbeddedMarker(self.reading, rem, self.atPartLead()) orelse {
                if (self.reading == .text) {
                    const hold = partialTagHoldLen(rem);
                    if (hold > 0) {
                        if (rem.len > hold) try self.queuePieceLiteral(allocator, rem[0 .. rem.len - hold], true);
                        @memcpy(self.partial[0..hold], rem[rem.len - hold ..]);
                        self.partial_len = @intCast(hold);
                        return;
                    }
                }
                try self.queuePieceLiteral(allocator, rem, true);
                return;
            };
            // `nextEmbeddedMarker` found no structural marker in the text before this one, so a `<|channel>` in it is
            // prose the reply spells: it stays visible instead of being stripped as a marker.
            if (m.start > 0) try self.queuePieceLiteral(allocator, rem[0..m.start], true);
            try self.queuePiece(allocator, rem[m.start .. m.start + m.len]);
            var next_pos = m.start + m.len;
            if (m.is_channel_open and std.mem.startsWith(u8, rem[next_pos..], "thought")) {
                const after_thought = next_pos + "thought".len;
                if (after_thought < rem.len and !std.ascii.isAlphanumeric(rem[after_thought])) {
                    try self.queuePiece(allocator, "thought");
                    next_pos = after_thought;
                }
            }
            rem = rem[next_pos..];
        }
    }

    /// The next queued token acted on, or null when none is left or the first waits: a think tag after a backtick that no
    /// closing run has paired is read by the bytes that follow it on its line, so it waits for the closing run or the
    /// line's end, and every token after it waits too. `over`: no bytes follow the reply, so the tag is read as it stands.
    pub fn ready(self: *ContentStream, allocator: std.mem.Allocator, channel_armed: bool, over: bool) !?Ready {
        if (self.head_token == self.queued.items.len) {
            self.queue.clearRetainingCapacity();
            self.queued.clearRetainingCapacity();
            self.head = 0;
            self.head_token = 0;
            return null;
        }
        const tok = self.queued.items[self.head_token];
        const text = self.queue.items[self.head..][0..tok.len];
        if (self.opens_thoughts and channel_armed and self.reading.readsChannel() and
            text.len > "thought".len and std.mem.startsWith(u8, text, "thought") and
            !std.ascii.isAlphanumeric(text["thought".len]))
        {
            self.head += "thought".len;
            self.queued.items[self.head_token].len -= "thought".len;
            self.look_for = null;
            return .{ .opens = "<|channel>thought" };
        }
        const quoted = self.quotedTag(text, channel_armed, over) orelse return null;
        self.head += tok.len;
        self.head_token += 1;
        self.look_for = null;
        if (self.opens_thoughts and !quoted) if (modelThinkOpener(self.reading, channel_armed, text)) |opener| return .{ .opens = opener };
        return .{ .step = .{ .step = try self.deliverAs(allocator, text, quoted, tok.literal), .text = text } };
    }

    /// Whether the first queued token is a think tag that reads as text; null while the bytes that decide it have not arrived.
    fn quotedTag(self: *ContentStream, text: []const u8, channel_armed: bool, over: bool) ?bool {
        // A special token is structure wherever it stands.
        if (self.reading != .text) return false;
        const opener = modelThinkOpener(self.reading, channel_armed, text);
        const open_tag = opener != null and std.mem.eql(u8, opener.?, BARE_THINK_OPENER);
        const odd = self.span.openStart() != null;
        // Only `<think>` and `</think>` in `.text` reading are backtick-quotable (`reply_tags.Tags.find`);
        // Gemma's `<|channel>thought` is never suppressed by a stray backtick.
        if (!open_tag and !std.mem.eql(u8, text, BARE_THINK_CLOSER)) return false;
        if (!odd) return false;
        if (self.look_for != self.head) {
            self.look_for = self.head;
            self.look_at = self.head + text.len;
            self.look_run = 0;
        }
        while (self.look_at < self.queue.items.len) {
            const b = self.queue.items[self.look_at];
            self.look_at += 1;
            if (b == '`') {
                self.look_run += 1;
                continue;
            }
            const run = self.look_run;
            self.look_run = 0;
            if (run > 0 and run < 3) return true;
            if (b == '\n') return false;
        }
        // The reply's end settles a run of backticks it ends on.
        return if (over) self.look_run > 0 and self.look_run < 3 else null;
    }

    /// Whether a token or buffered partial opener/closer waits in the queue.
    pub fn waiting(self: *const ContentStream) bool {
        return self.head_token < self.queued.items.len or self.partial_len > 0;
    }

    pub const Waiting = struct { bytes: []const u8, tokens: usize };

    /// The tokens still queued behind a thought that opened: the thought holds them, and how many they are.
    /// `bytes` stays valid until the next `arrive` or `ready`: advancing the heads instead of `clearRetainingCapacity`
    /// keeps the slice inside `queue.items` rather than poisoning it under ReleaseSafe.
    pub fn takeWaiting(self: *ContentStream) Waiting {
        const rest: Waiting = .{ .bytes = self.queue.items[self.head..], .tokens = self.queued.items.len - self.head_token };
        self.head = self.queue.items.len;
        self.head_token = self.queued.items.len;
        self.look_for = null;
        return rest;
    }

    /// A thought opens: the part so far ends, and its withheld whitespace is cut as the split trims the part.
    pub fn endPart(self: *ContentStream) void {
        self.held.clearRetainingCapacity();
        self.lead = true;
        self.span = .{};
        self.partial_len = 0;
    }

    /// The content a thought's close token carried: text, never a tag token. `.send` is valid until the next call.
    pub fn deliver(self: *ContentStream, allocator: std.mem.Allocator, tt: []const u8) !ContentStep {
        if (self.partial_len > 0) {
            const plen: usize = self.partial_len;
            var pbuf: [17]u8 = undefined;
            @memcpy(pbuf[0..plen], self.partial[0..plen]);
            self.partial_len = 0;
            const joined = try std.mem.concat(allocator, u8, &.{ pbuf[0..plen], tt });
            defer allocator.free(joined);
            var body: []const u8 = joined;
            const quoted = self.reading == .text and self.span.openStart() != null;
            if (self.reading == .text and !quoted) {
                if (std.mem.startsWith(u8, body, BARE_THINK_CLOSER)) {
                    body = body[BARE_THINK_CLOSER.len..];
                } else if (std.mem.startsWith(u8, body, "<channel|>")) {
                    body = body["<channel|>".len..];
                }
                if (body.len == 0) return .marker;
            }
            return self.deliverAs(allocator, body, quoted, false);
        }
        return self.deliverAs(allocator, tt, self.reading == .text and self.span.openStart() != null, false);
    }

    /// `tt` is a token the reply spells (`quoted`: a think tag among them is text; `literal`: a flushed mid-prose
    /// trailing `<|channel>` that never opened a thought and must stay visible text).
    fn deliverAs(self: *ContentStream, allocator: std.mem.Allocator, tt: []const u8, quoted: bool, literal: bool) !ContentStep {
        const think_tag = isThinkTagExact(self.reading, tt);
        if (!literal and isChannelMarkerToken(self.reading, tt) and !(think_tag and quoted)) return .marker;
        self.span.feed(tt);
        if (std.mem.trimStart(u8, tt, "\n ").len == 0) {
            if (self.lead) return .drop;
            try self.held.appendSlice(allocator, tt);
            return .hold;
        }
        const body = if (self.lead) std.mem.trimStart(u8, tt, "\n ") else tt;
        const text = body[0..std.mem.trimEnd(u8, body, "\n ").len];
        self.out.clearRetainingCapacity();
        const join = self.lead and self.started;
        if (join) try self.out.appendSlice(allocator, content_join);
        self.lead = false;
        self.started = true;
        try self.out.appendSlice(allocator, self.held.items);
        self.held.clearRetainingCapacity();
        try self.out.appendSlice(allocator, text);
        try self.held.appendSlice(allocator, body[text.len..]);
        if (!self.mark.on) return .{ .send = self.out.items };
        try self.unsent.appendSlice(allocator, self.out.items);
        const n = self.mark.sendable(self.reading, self.unsent.items);
        self.out.clearRetainingCapacity();
        try self.out.appendSlice(allocator, self.unsent.items[0..n]);
        self.unsent.replaceRangeAssumeCapacity(0, if (self.mark.cut) self.unsent.items.len else n, &.{});
        return if (n == 0) .hold else .{ .send = self.out.items };
    }

    /// The reply ended outside a thought: the withheld whitespace ships, unless the non-stream reply trims
    /// the content's tail (`trim_tail`: a thought closed, or tool markup follows the content).
    /// Valid until the next `deliver`: the length drops without `clearRetainingCapacity`, which poisons the bytes.
    pub fn finish(self: *ContentStream, allocator: std.mem.Allocator, trim_tail: bool) ![]const u8 {
        if (self.partial_len > 0) {
            const plen: usize = self.partial_len;
            var pbuf: [17]u8 = undefined;
            @memcpy(pbuf[0..plen], self.partial[0..plen]);
            self.partial_len = 0;
            const step = try self.deliverAs(allocator, pbuf[0..plen], false, !self.lead);
            if (!self.mark.on) {
                if (step != .send) self.out.clearRetainingCapacity();
                if (!trim_tail) try self.out.appendSlice(allocator, self.held.items);
                self.held.items.len = 0;
                return self.out.items;
            }
            if (step != .send) self.out.clearRetainingCapacity();
            try self.out.appendSlice(allocator, self.unsent.items[0..self.mark.final(self.reading, self.unsent.items)]);
            if (!trim_tail and !self.mark.cut) try self.out.appendSlice(allocator, self.held.items);
            self.unsent.clearRetainingCapacity();
            self.held.clearRetainingCapacity();
            return self.out.items;
        }
        if (!self.mark.on) {
            const tail = if (trim_tail) "" else self.held.items;
            self.held.items.len = 0;
            return tail;
        }
        self.out.clearRetainingCapacity();
        try self.out.appendSlice(allocator, self.unsent.items[0..self.mark.final(self.reading, self.unsent.items)]);
        if (!trim_tail and !self.mark.cut) try self.out.appendSlice(allocator, self.held.items);
        self.unsent.clearRetainingCapacity();
        self.held.clearRetainingCapacity();
        return self.out.items;
    }
};

/// Reasoning across thoughts as the non-stream reply joins it: one "\n\n" ahead of the first delta of every
/// thought after one that delivered reasoning.
pub const ThoughtJoin = struct {
    before: bool = false,
    this: bool = false,
    closed: bool = false,

    /// The separator to send ahead of `delta`, or "".
    pub fn lead(self: *ThoughtJoin, delta: []const u8) []const u8 {
        if (delta.len == 0) return "";
        defer self.this = true;
        return if (self.before and !self.this) "\n\n" else "";
    }

    pub fn close(self: *ThoughtJoin) void {
        self.before = self.before or self.this;
        self.this = false;
        self.closed = true;
    }

    /// The last delta of a thought the end of the reply cut (`cutThoughtDelta`). After a closed thought
    /// the split merges it into one block, which trims its tail; a first thought keeps it.
    pub fn cutTail(self: ThoughtJoin, tail: []const u8) []const u8 {
        return if (self.closed) std.mem.trimEnd(u8, tail, "\n ") else tail;
    }
};

/// How much of `text` a stream may ship so the rest still carries every open code span's backtick: a
/// trailing run of backticks (its length is not yet known) and an open span wait.
fn spanSettledLen(text: []const u8) usize {
    var n = text.len;
    while (n > 0 and text[n - 1] == '`') n -= 1;
    return openCodeSpanStart(text[0..n]) orelse n;
}

/// Length of the trailing bytes of `buf` that could still GROW into a think
/// close tag with more streamed bytes — either family: `</think>` or
/// Gemma's `<channel|>`. Streaming
/// reasoning flushes must hold this suffix back: flushing half a close tag
/// splits it across the flush boundary, so the retained remainder never
/// matches and the stream stays "inside thinking" forever (tag bytes leak
/// into reasoning_content). 0 = safe to flush everything.
pub fn partialThinkCloseSuffixLen(reading: Reading, buf: []const u8) usize {
    // Token readings emit `</think>` as a single special token and never close on `<channel|>`.
    if (reading != .text) return 0;
    // Any real close tag is well under 32 bytes; a longer '<'-run is prose.
    const window_start = if (buf.len > 32) buf.len - 32 else 0;
    var i = buf.len;
    while (i > window_start) {
        i -= 1;
        if (buf[i] != '<') continue;
        const tail = buf[i..];
        if (isPartialTag(tail, "</think>")) return tail.len;
        if (tail.len < "<channel|>".len and std.mem.startsWith(u8, "<channel|>", tail)) return tail.len;
    }
    return 0;
}

/// Tag length (its lead included) when `text` ENDS with a complete think-close tag.
fn endsWithThinkCloseTag(reading: Reading, text: []const u8) ?usize {
    if (text.len == 0) return null;
    if (reading != .text and text[text.len - 1] == ']') {
        const b_close = comptime Reading.token.lead() ++ reply_tags.bracket_close;
        return if (std.mem.endsWith(u8, text, b_close)) b_close.len else null;
    }
    if (text[text.len - 1] != '>') return null;
    const lt = std.mem.lastIndexOfScalar(u8, text, '<') orelse return null;
    const l = thinkCloseTagLenAt(text[lt..]) orelse return null;
    if (lt + l != text.len) return null;
    const lead = reading.lead();
    return if (std.mem.endsWith(u8, text[0..lt], lead)) lead.len + l else null;
}

/// Tag length when a rendered PROMPT's `text` ENDS with a complete think-open tag.
fn endsWithThinkOpenTag(text: []const u8) ?usize {
    if (text.len == 0) return null;
    if (std.mem.endsWith(u8, text, reply_tags.bracket_open)) return reply_tags.bracket_open.len;
    if (text[text.len - 1] != '>') return null;
    const lt = std.mem.lastIndexOfScalar(u8, text, '<') orelse return null;
    const l = thinkOpenTagLenAt(text[lt..]) orelse return null;
    return if (lt + l == text.len) l else null;
}

const invoke_tail_last_byte: [256]bool = blk: {
    var lut: [256]bool = @splat(false);
    for ([_][]const u8{ FUNCTION_CALLS_TAG, BARE_INVOKE.invoke }) |marker| {
        for (marker[1 .. marker.len - 1]) |b| lut[b] = true;
    }
    break :blk lut;
};

fn invokeTailHolds(buf: []const u8) bool {
    if (buf.len < 2 or !invoke_tail_last_byte[buf[buf.len - 1]]) return false;
    const win_start = buf.len -| (FUNCTION_CALLS_TAG.len - 1);
    const rel = std.mem.lastIndexOfScalar(u8, buf[win_start..], '<') orelse return false;
    const tail = buf[win_start + rel ..];
    if (tail.len < 2) return false;
    return switch (tail[1]) {
        'f' => tail.len < FUNCTION_CALLS_TAG.len and std.mem.startsWith(u8, FUNCTION_CALLS_TAG, tail),
        'i' => tail.len < BARE_INVOKE.invoke.len and std.mem.startsWith(u8, BARE_INVOKE.invoke, tail),
        else => false,
    };
}

/// Where the first unparsed tool-call marker of `text` starts; null with none. Parsing has run by the time this
/// matters, so markup still present did not parse: it is cut rather than shipped as text, by the same family table the
/// reading uses (`tool_reading.markupStart`: a dialect whose opener alone is prose counts where it reads as a call).
pub fn leakedToolMarkupStart(reading: Reading, text: []const u8) ?usize {
    return tool_reading.markupStart(reading, text);
}

/// O(1) prefix fingerprint detecting whether a stream buffer was cleared, shrunk, or prefix-consumed between calls.
/// Exact byte comparison for `<= 64` bytes; head + mid + tail 16B checkpoints for longer held buffers.
const PrefixSnap = struct {
    checked: usize = 0,
    small: [64]u8 = undefined,
    head: [16]u8 = undefined,
    mid: [16]u8 = undefined,
    tail: [16]u8 = undefined,

    fn matches(self: *const PrefixSnap, buf: []const u8) bool {
        const n = self.checked;
        if (n == 0) return true;
        if (buf.len < n) return false;
        if (n <= 64) return std.mem.eql(u8, buf[0..n], self.small[0..n]);
        // A strictly growing stream always has `buf.len > n`; treat same-length calls over >64B as
        // potentially replaced buffers so edits in the unchecked interior can never false-match.
        if (buf.len == n) return false;
        const mid_at = n / 2 - 8;
        return std.mem.eql(u8, buf[0..16], &self.head) and
            std.mem.eql(u8, buf[mid_at..][0..16], &self.mid) and
            std.mem.eql(u8, buf[n - 16 .. n], &self.tail);
    }

    fn record(self: *PrefixSnap, buf: []const u8) void {
        const n = buf.len;
        self.checked = n;
        if (n == 0) return;
        if (n <= 64) {
            @memcpy(self.small[0..n], buf);
        } else {
            const mid_at = n / 2 - 8;
            @memcpy(&self.head, buf[0..16]);
            @memcpy(&self.mid, buf[mid_at..][0..16]);
            @memcpy(&self.tail, buf[n - 16 .. n]);
        }
    }
};

/// Incremental state for `MarkupCut.sendable` / `MarkupCut.thoughtSendable`: avoids O(N^2) per-token rescans of
/// `unsent` when text is held back on an unpaired backtick or pending opener.
const MarkupSendScan = struct {
    snap: PrefixSnap = .{},
    reading: Reading = .text,
    is_thought: bool = false,
    span: CodeSpan = .{},
    has_markup_trigger: bool = false,
    has_generic_tool: bool = false,
    func_held: bool = false,
    invoke_held: bool = false,
    has_bare_invoke: bool = false,
    last_invoke_pos: usize = 0,
    last_trigger_pos: usize = 0,
    last_scan: tool_reading.MarkupScan = .none,
    scan_valid: bool = false,
    mistral_wait: bool = false,
    cached_wait_ret: usize = 0,
    cached_cut_ret: ?usize = null,

    const overlap: usize = 24;

    fn reset(self: *MarkupSendScan, reading: Reading, is_thought: bool) void {
        self.* = .{ .reading = reading, .is_thought = is_thought };
    }

    fn scanWindow(self: *MarkupSendScan, unsent: []const u8, from: usize, new_from: usize) struct { saw_lt: bool, saw_span_char: bool, saw_generic_char: bool, saw_invoke_attr: bool } {
        const new_bytes = unsent[new_from..];
        const had_open_run = self.span.run > 0;
        const saw_span_char = self.span.feedCheck(new_bytes) or (had_open_run and new_bytes.len > 0);
        var saw_lt = false;
        const saw_generic_char = self.has_generic_tool and std.mem.indexOfAny(u8, new_bytes, ">{\"") != null;
        // `invokeReadsAsCall` reads `dsmlAttr(..., "name")` up to 512B after `BARE_INVOKE.invoke`.
        const saw_invoke_attr = self.has_bare_invoke and new_from < self.last_invoke_pos + 528 and new_bytes.len > 0;

        var pos = from;
        while (std.mem.indexOfScalarPos(u8, unsent, pos, '<')) |p| {
            pos = p + 1;
            saw_lt = true;
            const rest = unsent[p..];
            if (rest.len < 2) break;
            switch (rest[1]) {
                't' => {
                    if (std.mem.startsWith(u8, rest, "<tool")) {
                        const after = p + "<tool".len;
                        if (after < unsent.len) {
                            switch (unsent[after]) {
                                '_', '>', ' ', '\t', '\n' => {
                                    self.has_markup_trigger = true;
                                    self.last_trigger_pos = p;
                                    if (unsent[after] != '_' or std.mem.startsWith(u8, rest, "<tool_request")) {
                                        self.has_generic_tool = true;
                                    }
                                },
                                else => {},
                            }
                        }
                    }
                },
                'f' => {
                    if (std.mem.startsWith(u8, rest, "<function")) {
                        const after = p + "<function".len;
                        if (after < unsent.len) {
                            if (unsent[after] == '=') {
                                self.func_held = true;
                                self.has_markup_trigger = true;
                                self.last_trigger_pos = p;
                            } else if (std.mem.startsWith(u8, rest, FUNCTION_CALLS_TAG)) {
                                self.invoke_held = true;
                                self.has_markup_trigger = true;
                                self.last_trigger_pos = p;
                            }
                        }
                    }
                },
                'i' => {
                    if (std.mem.startsWith(u8, rest, BARE_INVOKE.invoke)) {
                        const after = p + BARE_INVOKE.invoke.len;
                        if (after < unsent.len and std.ascii.isWhitespace(unsent[after])) {
                            self.invoke_held = true;
                            self.has_bare_invoke = true;
                            self.last_invoke_pos = p;
                        }
                        self.has_markup_trigger = true;
                        self.last_trigger_pos = p;
                    }
                },
                0xef => {
                    if (std.mem.startsWith(u8, rest, "<｜DSML｜")) {
                        self.has_markup_trigger = true;
                        self.last_trigger_pos = p;
                    }
                },
                '/' => {
                    if (std.mem.startsWith(u8, rest, "</｜DSML｜")) {
                        self.has_markup_trigger = true;
                        self.last_trigger_pos = p;
                    }
                },
                else => {},
            }
        }
        var mpos = from;
        while (std.mem.indexOfPos(u8, unsent, mpos, tool_syntax.MISTRAL_CALL_OPEN)) |p| {
            mpos = p + 1;
            saw_lt = true;
            self.has_markup_trigger = true;
            self.last_trigger_pos = @max(self.last_trigger_pos, p);
        }
        return .{ .saw_lt = saw_lt, .saw_span_char = saw_span_char, .saw_generic_char = saw_generic_char, .saw_invoke_attr = saw_invoke_attr };
    }

    fn pendingTail(self: *const MarkupSendScan, unsent: []const u8) bool {
        if (self.func_held or self.invoke_held) return true;
        if (std.mem.endsWith(u8, unsent, "<function") or std.mem.endsWith(u8, unsent, BARE_INVOKE.invoke) or invokeTailHolds(unsent)) return true;
        const win_start = unsent.len -| 32;
        var pos = win_start;
        while (std.mem.indexOfScalarPos(u8, unsent, pos, '<')) |i| {
            if (tool_reading.openerMayGrow(unsent[i..])) return true;
            pos = i + 1;
        }
        pos = win_start;
        while (std.mem.indexOfScalarPos(u8, unsent, pos, '[')) |i| {
            if (tool_reading.openerMayGrow(unsent[i..])) return true;
            pos = i + 1;
        }
        return false;
    }

    fn settledSpanLen(self: *const MarkupSendScan, unsent_len: usize) usize {
        return self.span.open orelse (unsent_len - self.span.run);
    }
};

/// Independent incremental state for `MarkupCut.thoughtClose` (tracks `think_buf` separately from `unsent`).
const MarkupCloseScan = struct {
    snap: PrefixSnap = .{},
    reading: Reading = .text,
    style: ThoughtStyle = .any,
    saw_close_candidate: bool = false,
    last_null_checked: bool = false,
    prev_ended_backtick: bool = false,

    const overlap: usize = 16;

    fn reset(self: *MarkupCloseScan, reading: Reading, style: ThoughtStyle) void {
        self.* = .{ .reading = reading, .style = style };
    }
};

/// Where a stream stops sending so the reply ends where the whole reply's cut ends it (`splitThinkBlock`): text that may
/// open tool markup waits, text before an opener goes, and once one opened in the content nothing more does. A thought
/// that holds an opener keeps its text from there and reads its close once, at the reply's end (`thoughtClose`): what
/// the opener starts is decided by the thought's end. Off by default: a request with tools parses the markup instead.
pub const MarkupCut = struct {
    on: bool = false,
    cut: bool = false,
    send_scan: MarkupSendScan = .{},
    close_scan: MarkupCloseScan = .{},

    fn advanceSendScan(self: *MarkupCut, reading: Reading, unsent: []const u8, is_thought: bool) void {
        if (self.send_scan.reading != reading or self.send_scan.is_thought != is_thought or !self.send_scan.snap.matches(unsent)) {
            self.send_scan.reset(reading, is_thought);
        }
        const new_from = self.send_scan.snap.checked;
        if (new_from == unsent.len and self.send_scan.scan_valid) return;
        const from = new_from -| MarkupSendScan.overlap;
        const ev = self.send_scan.scanWindow(unsent, from, new_from);
        self.send_scan.snap.record(unsent);

        if (!self.send_scan.has_markup_trigger) {
            self.send_scan.last_scan = .none;
            self.send_scan.scan_valid = true;
            return;
        }
        if (is_thought and self.send_scan.cached_cut_ret != null) return;
        const need_rescan = !self.send_scan.scan_valid or switch (self.send_scan.last_scan) {
            .cut => ev.saw_lt or ev.saw_span_char or ev.saw_generic_char or ev.saw_invoke_attr,
            .wait => ev.saw_lt or ev.saw_span_char or (self.send_scan.mistral_wait and unsent.len > new_from),
            .none => ev.saw_lt or ev.saw_generic_char or ev.saw_invoke_attr or (unsent.len <= self.send_scan.last_trigger_pos + 16),
        };
        if (!need_rescan) return;
        self.send_scan.last_scan = tool_reading.markupScanStreaming(reading, unsent);
        self.send_scan.scan_valid = true;
        self.send_scan.mistral_wait = false;
        switch (self.send_scan.last_scan) {
            .cut => |at| {
                if (is_thought and std.mem.indexOfScalar(u8, unsent[0..at], '<') == null and std.mem.indexOfScalar(u8, unsent[0..at], '[') == null) {
                    const end = openCodeSpanStart(unsent[0..at]) orelse at;
                    self.send_scan.cached_cut_ret = std.mem.trimEnd(u8, unsent[0..end], "\n\r\t ").len;
                }
            },
            .wait => |at| {
                const wait_span = openCodeSpanStart(unsent[0..at]);
                const span_open_across_at = wait_span != null and std.mem.indexOfAny(u8, unsent[at..], "`\n") == null;
                self.send_scan.mistral_wait = !span_open_across_at and at < unsent.len and unsent[at] == '[';
                self.send_scan.cached_wait_ret = if (span_open_across_at) wait_span.? else 0;
            },
            .none => {},
        }
    }

    /// How many leading bytes of `unsent`, content the stream has not sent, may be sent now.
    pub fn sendable(self: *MarkupCut, reading: Reading, unsent: []const u8) usize {
        if (!self.on) return unsent.len;
        if (self.cut) return 0;
        self.advanceSendScan(reading, unsent, false);
        const ret: usize = switch (self.send_scan.last_scan) {
            .cut => |at| blk: {
                self.cut = true;
                break :blk std.mem.trimEnd(u8, unsent[0..at], "\n\r\t ").len;
            },
            .wait => self.send_scan.cached_wait_ret,
            .none => if (self.send_scan.pendingTail(unsent)) 0 else self.send_scan.settledSpanLen(unsent.len),
        };
        // Callers consume `unsent[0..ret]` whenever `ret > 0`, shifting the buffer; invalidate cached state.
        if (ret > 0) self.send_scan.reset(reading, false);
        return ret;
    }

    /// `sendable` for the text of a thought still open: the text before an opener goes and the rest waits for the
    /// thought's end, which decides whether the opener is markup (`closedThought`, `final`).
    pub fn thoughtSendable(self: *MarkupCut, reading: Reading, unsent: []const u8) usize {
        if (!self.on) return unsent.len;
        self.advanceSendScan(reading, unsent, true);
        // A code span the opener stands in waits with it: its backtick says the opener is quoted.
        const ret: usize = switch (self.send_scan.last_scan) {
            .cut => |at| self.send_scan.cached_cut_ret orelse
                std.mem.trimEnd(u8, unsent[0 .. openCodeSpanStart(unsent[0..at]) orelse at], "\n\r\t ").len,
            .wait => self.send_scan.cached_wait_ret,
            .none => if (self.send_scan.pendingTail(unsent)) 0 else self.send_scan.settledSpanLen(unsent.len),
        };
        // `ReplyStream.stepUngated` shifts `think_buf` via `consumeThinkPrefix` when `ret > 0`; invalidate both scans.
        if (ret > 0) {
            self.send_scan.reset(reading, true);
            self.close_scan.reset(reading, self.close_scan.style);
        }
        return ret;
    }

    /// The close of the thought `buf` holds, not before the reply's end once a call opener cut it.
    pub fn thoughtClose(self: *MarkupCut, reading: Reading, buf: []const u8, over: bool, style: ThoughtStyle) ?ThoughtClose {
        if (self.cut and !over) return null;
        if (self.close_scan.reading != reading or self.close_scan.style != style or !self.close_scan.snap.matches(buf)) {
            self.close_scan.reset(reading, style);
        }
        const new_from = self.close_scan.snap.checked;
        const from = new_from -| MarkupCloseScan.overlap;
        const win = buf[from..];
        const new_bytes = buf[new_from..];
        const has_lt_in_win = std.mem.indexOfScalar(u8, win, '<') != null;
        const has_lead_in_win = reading != .text and std.mem.indexOfScalar(u8, win, Reading.token.lead()[0]) != null;
        if (!self.close_scan.saw_close_candidate and (has_lt_in_win or has_lead_in_win)) {
            if (style != .channel and ((has_lt_in_win and std.mem.indexOf(u8, win, "</think") != null) or (has_lead_in_win and std.mem.indexOf(u8, win, comptime Reading.token.lead() ++ reply_tags.bracket_close) != null))) {
                self.close_scan.saw_close_candidate = true;
                self.close_scan.last_null_checked = false;
            } else if (style != .think and reading.readsChannel() and has_lt_in_win and std.mem.indexOf(u8, win, "<channel|>") != null) {
                self.close_scan.saw_close_candidate = true;
                self.close_scan.last_null_checked = false;
            }
        }
        const prev_bt = self.close_scan.prev_ended_backtick;
        self.close_scan.prev_ended_backtick = buf.len > 0 and buf[buf.len - 1] == '`';
        self.close_scan.snap.record(buf);
        if (!self.close_scan.saw_close_candidate) return null;
        if (!over and self.close_scan.last_null_checked and !prev_bt and !has_lt_in_win and !has_lead_in_win and std.mem.indexOfAny(u8, new_bytes, "`\n") == null) {
            return null;
        }
        const res = thoughtCloseStyled(reading, buf, over, style);
        if (res != null) {
            self.close_scan.reset(reading, style);
            self.send_scan.reset(reading, true);
        } else {
            self.close_scan.last_null_checked = !over;
        }
        return res;
    }

    /// How many leading bytes of `unsent` go when no more text follows: content, or a thought the reply ended inside.
    pub fn final(self: *MarkupCut, reading: Reading, unsent: []const u8) usize {
        if (!self.on) return unsent.len;
        if (self.cut) return 0;
        const at = leakedToolMarkupStart(reading, unsent) orelse return unsent.len;
        self.cut = true;
        return std.mem.trimEnd(u8, unsent[0..at], "\n\r\t ").len;
    }

    /// How many leading bytes of `unsent`, the rest of a thought that closed, go (`trimThoughtMarkup`).
    pub fn closedThought(self: *const MarkupCut, reading: Reading, unsent: []const u8) usize {
        return if (self.on) trimThoughtMarkup(reading, unsent).len else unsent.len;
    }
};

/// Cut visible text at the first unparsed tool-call marker. Returns a prefix
/// slice (no alloc); text with no marker is returned untouched.
pub fn trimLeakedToolMarkup(reading: Reading, text: []const u8) []const u8 {
    const cut = leakedToolMarkupStart(reading, text) orelse return text;
    return std.mem.trimEnd(u8, text[0..cut], "\n\r\t ");
}

/// The text of a thought that closed, cut where its call markup starts (`tool_reading.closedThoughtMarkupStart`): a
/// prefix slice.
pub fn trimThoughtMarkup(reading: Reading, thought: []const u8) []const u8 {
    const cut = tool_reading.closedThoughtMarkupStart(reading, thought) orelse return thought;
    return std.mem.trimEnd(u8, thought[0..cut], "\n\r\t ");
}

/// The text the model said before the tool markup, byte for byte as the stream flushes it.
pub fn visibleToolPreamble(content: []const u8) []const u8 {
    return if (std.mem.trim(u8, content, " \t\r\n").len > 0) content else "";
}

// NOTE: there is deliberately NO strip-think helper anymore. Reasoning the
// model generated is ALWAYS delivered (reasoning_content / thinking blocks) —
// thinking-off is enforced on the PROMPT side (`noThinkTailSuffix`), so every
// delivery site takes `splitThinkBlock(text, true, …)` and ships both halves.

/// Trim trailing think/channel CLOSE markers (and surrounding whitespace)
/// from visible content. A close marker is never valid at the tail of content —
/// but a degenerate model can spam them (live: a model emitted 16 bare
/// `<channel|>` after its answer; the leading strip cuts the FIRST close, the
/// trailing-OPEN strip ignores closes, so they leaked).
/// Loops so a run of closers is fully removed: a closer at the tail has no closing backtick after it, so it is never
/// inside a code span. Returns a prefix slice (no alloc).
pub fn trimTrailingThinkClosers(reading: Reading, content: []const u8) []const u8 {
    var s = content;
    while (true) {
        const t = std.mem.trimEnd(u8, s, "\n \t\r");
        if (reading.readsChannel() and std.mem.endsWith(u8, t, "<channel|>")) {
            s = t[0 .. t.len - "<channel|>".len];
        } else if (endsWithThinkCloseTag(reading, t)) |l| {
            s = t[0 .. t.len - l];
        } else {
            return t;
        }
    }
}

/// Truncate a trailing unclosed thought opener (and its dangling thought)
/// out of visible content. Used by the split arms after the leading block has
/// been handled.
fn stripTrailingThinkOpen(reading: Reading, content: []const u8) []const u8 {
    if (lastUnclosedThinkOpen(reading, content)) |o| {
        return std.mem.trimEnd(u8, content[0..o.pos], "\n ");
    }
    return content;
}

pub const ThinkSplit = struct {
    reasoning_content: ?[]const u8,
    content: []const u8,
    /// The thought the reasoning is closed in the text; false when the text ends inside it.
    closed: bool = false,
    /// Multi-thought normalization already cut each thought part individually; skip re-cutting across the join.
    reasoning_trimmed: bool = false,

    /// The reasoning without its call markup, or null when none is left. A thought that closed holds a call only where
    /// one parses whole (`trimThoughtMarkup`); one the text ends inside is cut at its first opener.
    pub fn reasoningWithoutMarkup(self: ThinkSplit, reading: Reading) ?[]const u8 {
        const r = self.reasoning_content orelse return null;
        if (self.reasoning_trimmed) return if (r.len > 0) r else null;
        const t = if (self.closed) trimThoughtMarkup(reading, r) else trimLeakedToolMarkup(reading, r);
        return if (t.len > 0) t else null;
    }
};

/// True when a rendered generation prompt ends inside a think block the
/// A think block the MODEL opens when the template did not: a bare `<think>` token, or
/// Gemma 4's TWO tokens, the `<|channel>` marker (dropped from visible deltas) then the
/// word `thought`. `channel_armed` = the previous delta was that marker and nothing visible
/// has been emitted. Returns the opener to seed `think_buf` with.
fn isThinkOpenExact(reading: Reading, tt: []const u8) bool {
    if (std.mem.eql(u8, tt, reading.open())) return true;
    return reading != .text and std.mem.eql(u8, tt, comptime Reading.token.lead() ++ reply_tags.bracket_open);
}

fn isThinkTagExact(reading: Reading, tt: []const u8) bool {
    if (isThinkOpenExact(reading, tt) or std.mem.eql(u8, tt, reading.close())) return true;
    return reading != .text and std.mem.eql(u8, tt, comptime Reading.token.lead() ++ reply_tags.bracket_close);
}

pub fn modelThinkOpener(reading: Reading, channel_armed: bool, token_text: []const u8) ?[]const u8 {
    const trimmed = std.mem.trimEnd(u8, token_text, "\n");
    if (std.mem.eql(u8, trimmed, reading.open())) return reading.open();
    if (reading != .text and std.mem.eql(u8, trimmed, comptime Reading.token.lead() ++ reply_tags.bracket_open)) return comptime Reading.token.lead() ++ reply_tags.bracket_open;
    if (channel_armed and reading.readsChannel() and std.mem.eql(u8, token_text, "thought")) return "<|channel>thought";
    return null;
}

/// Control-channel marker TOKENS that must never appear in a visible stream
/// delta. Every entry is a single special token in its family's vocab, so
/// exact-match filtering at the delta level is complete — a marker can't be
/// split across deltas. Shared by every streaming surface's flush path.
pub fn isChannelMarkerToken(reading: Reading, tt: []const u8) bool {
    if (reading.readsChannel() and (std.mem.eql(u8, tt, "<|channel>") or std.mem.eql(u8, tt, "<channel|>"))) return true;
    return isThinkTagExact(reading, tt);
}

pub const BARE_THINK_OPENER = "<think>";
pub const BARE_THINK_CLOSER = "</think>";

/// A token an encoder writes DIRECTLY after a turn's think opener, and whether the block is still open behind it.
/// DeepSeek-V4.1's turn tail is `<｜Assistant｜><think>` plus one of these: its `latest_reminder` turn stands inside
/// the thought, so every token after the reminder's text is the model's reasoning (`opens = true`), while its
/// quick-instruction `action` turn is answered with no reasoning at all — the opener is written and the label follows
/// (`opens = false`, the encoder's own `prev_has_task` rule drops the thought of such a turn).
/// A tokenizer that has neither (every pack but that one) reads the opener's own trailing whitespace rule.
pub const opener_followers = [_]struct { text: []const u8, opens: bool }{
    .{ .text = "<｜latest_reminder｜>", .opens = true },
    .{ .text = "<｜action｜>", .opens = false },
};

/// A token that ends the turn a think opener belongs to. The encoder writes one when the conversation moves on, so a
/// prompt holding one AFTER its last opener holds no open block: the model writes a new turn's first token now, not
/// the reasoning of the turn the opener belongs to. DeepSeek-V4.1's reminder turn carries a quick instruction as its
/// own tail (`<｜latest_reminder｜>r<｜query｜>`: the answer is the instruction's output, written with no reasoning), so
/// a task token cuts the block the reminder sits inside. The turn headers cut the same way: a trailer turn that a
/// truncated block left open is still closed by the next `<｜User｜>`/`<｜Assistant｜>`/`<｜System｜>` the template writes.
pub const turn_boundaries = [_][]const u8{
    "<｜User｜>",
    "<｜Assistant｜>",
    "<｜System｜>",
    "<｜end▁of▁sentence｜>",
    "<｜action｜>",
    "<｜query｜>",
    "<｜authority｜>",
    "<｜domain｜>",
    "<｜title｜>",
    "<｜read_url｜>",
};

/// template opened (Qwen 3.5/3.6 style: `…assistant\n<think>\n`). Callers
/// decode the last few prompt tokens and pass the tail here. A thinking-off
/// render ends with a CLOSED `</think>` block and must not match.
pub fn promptTailOpensThink(tail: []const u8) bool {
    const trimmed = std.mem.trimEnd(u8, tail, "\n\r\t ");
    return endsWithThinkOpenTag(trimmed) != null;
}

/// The reasoning opener at the end of a rendered generation prompt.
pub const ThinkTailClass = abi.ThinkTailClass;

pub fn promptThinkTailClass(tail: []const u8) ThinkTailClass {
    const trimmed_tail = std.mem.trimEnd(u8, tail, "\n\r\t ");
    if (std.mem.endsWith(u8, trimmed_tail, "[THINK]")) return .bracket;
    return if (std.mem.endsWith(u8, trimmed_tail, BARE_THINK_OPENER)) .bare else .none;
}

/// Suffix that COMMITS the no-think channel in the rendered prompt, or null.
/// Thinking-off on an always-thinking template otherwise means generating the
/// whole reasoning pass and discarding it — the prompt-side commit is what
/// makes thinking-off a real skip. A think block the template opened unconditionally is closed;
/// thinking-off Qwen-style renders end CLOSED and never match.
pub fn noThinkTailSuffix(rendered: []const u8, enable_thinking: bool) ?[]const u8 {
    if (enable_thinking) return null;
    const tail = contentChannelTail(rendered);
    return if (tail.len > 0) tail else null;
}

/// Where the think opener a render ends with (trailing whitespace ignored) starts and ends, or null.
pub fn tailThinkOpener(rendered: []const u8) ?struct { start: usize, end: usize } {
    const trimmed = std.mem.trimEnd(u8, rendered, "\n\r\t ");
    const l = endsWithThinkOpenTag(trimmed) orelse return null;
    return .{ .start = trimmed.len - l, .end = trimmed.len };
}

/// What must be appended to a rendered prompt so generation resumes in the
/// assistant's VISIBLE CONTENT channel rather than inside a reasoning block.
///
/// Two callers, one rule, deliberately: thinking-off enforces the content
/// channel so no reasoning pass runs, and a CONTINUATION needs the same thing
/// for a different reason — the partial text is prose the user has already
/// read, so a prompt that lands inside a think block would return the rest of
/// their answer as reasoning. Written twice, the thinking-off and continuation
/// cases would drift apart.
pub fn contentChannelTail(rendered: []const u8) []const u8 {
    const tail = std.mem.trimEnd(u8, rendered[rendered.len -| 64..], "\n\r\t ");
    return switch (promptThinkTailClass(tail)) {
        .bracket => reply_tags.bracket_close,
        .bare => BARE_THINK_CLOSER,
        .none => if (promptTailOpensThink(tail)) BARE_THINK_CLOSER else "",
    };
}

/// Split model output into reasoning_content and content.
/// Handles both `<think>...</think>` and Gemma 4's `<|channel>thought\n...<channel|>`.
/// `opened_by_template`: the generation prompt ended with a template-injected
/// think opener (see `promptTailOpensThink`), so output with no literal opener
/// and no close tag is still reasoning — generation started inside the block.
pub fn splitThinkBlock(reading: Reading, text: []const u8, thinking: bool, opened_by_template: bool) ThinkSplit {
    const split = splitThinkBlockKeepingMarkup(reading, text, thinking, opened_by_template);
    return .{ .reasoning_content = split.reasoningWithoutMarkup(reading), .content = trimLeakedToolMarkup(reading, split.content), .closed = split.closed };
}

/// The split WITHOUT the leaked-markup cut — for the one caller that feeds the
/// content back to `parseToolCalls` (the /v1/messages non-streaming path).
/// Every arm below returns raw slices; the cut is applied ONCE in the wrapper
/// above so a new arm cannot forget it.
fn thinkCloseLenAt(reading: Reading, text: []const u8) ?usize {
    return reply_tags.thinkCloseLenAt(reading, text);
}

fn trimLeadingOrphanCloserTags(reading: Reading, text: []const u8) []const u8 {
    var s = std.mem.trimStart(u8, text, "\n ");
    while (true) {
        if (reading.readsChannel() and std.mem.startsWith(u8, s, "<channel|>")) {
            s = std.mem.trimStart(u8, s["<channel|>".len..], "\n ");
        } else if (thinkCloseLenAt(reading, s)) |l| {
            s = std.mem.trimStart(u8, s[l..], "\n ");
        } else {
            return s;
        }
    }
}

fn trimTrailingThinkClosersIfPresent(reading: Reading, content: []const u8) []const u8 {
    const t = std.mem.trimEnd(u8, content, "\n \t\r");
    if ((reading.readsChannel() and std.mem.endsWith(u8, t, "<channel|>")) or endsWithThinkCloseTag(reading, t) != null) {
        return trimTrailingThinkClosers(reading, content);
    }
    return content;
}

// ── Muse-Glimmer-1.5 multi-message recipient protocol (`Reading.recipient_token`) ──

pub const RecipientKind = enum { self, visible, tool, invalid_role };

fn kindOfRecipientName(recip: []const u8) RecipientKind {
    if (std.mem.eql(u8, recip, "self")) return .self;
    if (recip.len == 0 or std.mem.eql(u8, recip, "commentary") or std.mem.eql(u8, recip, "user")) return .visible;
    return .tool;
}

/// Classify a decoded `.recipient_token` message header (`to=self`, `assistant to=read_file`, `user`, etc.).
/// After an explicit `<|start|>` (`after_start == true`), any role other than `assistant` returns `.invalid_role`.
pub fn classifyRecipientHeader(hdr: []const u8, after_start: bool) RecipientKind {
    const h = std.mem.trim(u8, hdr, " \t\r\n");
    if (after_start) {
        const role_end = std.mem.indexOfAny(u8, h, " \t\r\n") orelse h.len;
        const role = h[0..role_end];
        if (!std.mem.eql(u8, role, "assistant")) return .invalid_role;
        const rest = std.mem.trimStart(u8, h[role_end..], " \t\r\n");
        if (rest.len == 0) return .visible;
        if (std.mem.startsWith(u8, rest, "to=")) {
            return kindOfRecipientName(std.mem.trim(u8, rest[3..], " \t\r\n"));
        }
        return .invalid_role;
    }
    if (std.mem.startsWith(u8, h, "to=")) {
        return kindOfRecipientName(std.mem.trim(u8, h[3..], " \t\r\n"));
    }
    if (std.mem.startsWith(u8, h, "assistant") and (h.len == "assistant".len or std.ascii.isWhitespace(h["assistant".len]))) {
        const rest = std.mem.trimStart(u8, h["assistant".len..], " \t\r\n");
        if (rest.len == 0) return .visible;
        if (std.mem.startsWith(u8, rest, "to=")) {
            return kindOfRecipientName(std.mem.trim(u8, rest[3..], " \t\r\n"));
        }
    }
    return .visible;
}

/// True when `buf` (trimmed of leading whitespace) is empty or looks like an incomplete recipient header
/// (`to=...`, `"t"`, `"to"`, or `"assistant..."`) rather than plain direct prose.
pub fn looksLikeRecipientHeaderPrefix(buf: []const u8) bool {
    const h = std.mem.trimStart(u8, buf, " \t\r\n");
    if (h.len == 0) return true;
    if (std.mem.startsWith(u8, h, "to=") or std.mem.startsWith(u8, "to=", h)) return true;
    if (std.mem.startsWith(u8, h, "assistant") or std.mem.startsWith(u8, "assistant", h)) return true;
    return false;
}

/// Earliest of `a`, `b`, `c` (ignoring nulls).
fn earliest3(a: ?usize, b: ?usize, c: ?usize) ?usize {
    var best = a;
    if (b) |v| if (best == null or v < best.?) {
        best = v;
    };
    if (c) |v| if (best == null or v < best.?) {
        best = v;
    };
    return best;
}

/// In `.recipient_token` reading, stop/cut at the first hallucinated non-assistant turn opener
/// (`<|start|>user`, `<|start|>system`, `<|start|>developer`, `<|start|>tool ...`).
/// Plain-text `<|start|>` without `tag_lead` is literal text and is never cut.
pub fn recipientHallucinationCut(reading: Reading, text: []const u8) []const u8 {
    if (reading != .recipient_token) return text;
    const r_start = reply_tags.recipient_start_mark;
    const r_msg = reply_tags.recipient_message_mark;
    const r_eom = reply_tags.recipient_eom_mark;
    var pos: usize = 0;
    while (std.mem.indexOfPos(u8, text, pos, r_start)) |at| {
        const after_start = at + r_start.len;
        const next_mark = earliest3(
            std.mem.indexOfPos(u8, text, after_start, r_msg),
            std.mem.indexOfPos(u8, text, after_start, r_eom),
            std.mem.indexOfPos(u8, text, after_start, r_start),
        ) orelse text.len;
        const hdr = std.mem.trimStart(u8, text[after_start..next_mark], " \t\r\n");
        if (hdr.len > 0) {
            const role_end = std.mem.indexOfAny(u8, hdr, " \t\r\n") orelse hdr.len;
            const role = hdr[0..role_end];
            const complete_role = role_end < hdr.len or next_mark < text.len;
            if (complete_role) {
                if (!std.mem.eql(u8, role, "assistant")) return text[0..at];
            } else if (!std.mem.startsWith(u8, "assistant", role)) {
                return text[0..at];
            }
        }
        pos = after_start;
    }
    return text;
}

fn hasRecipientMarkers(text: []const u8) bool {
    return std.mem.indexOf(u8, text, reply_tags.recipient_message_mark) != null or
        std.mem.indexOf(u8, text, reply_tags.recipient_eom_mark) != null or
        std.mem.indexOf(u8, text, reply_tags.recipient_start_mark) != null;
}

/// Normalize a decoded `.recipient_token` multi-message assistant reply into canonical
/// `\uFDD1<think>\uFDD1\n{reasoning}\uFDD1</think>\n{visible}\n{tool_calls}` so every downstream
/// consumer (`splitThinkBlock`, `reply.toolReply`, `tool_reading`) sees zero recipient framing.
fn normalizeRecipientBlocks(allocator: std.mem.Allocator, text: []const u8) !?[]u8 {
    const r_start = reply_tags.recipient_start_mark;
    const r_msg = reply_tags.recipient_message_mark;
    const r_eom = reply_tags.recipient_eom_mark;
    const cut = recipientHallucinationCut(.recipient_token, text);
    if (!hasRecipientMarkers(cut)) {
        if (std.mem.startsWith(u8, cut, Reading.token.open())) {
            return if (cut.len < text.len) try allocator.dupe(u8, cut) else null;
        }
        if (looksLikeRecipientHeaderPrefix(cut) and std.mem.trim(u8, cut, " \t\r\n").len > 0) {
            return try allocator.alloc(u8, 0);
        }
        return if (cut.len < text.len) try allocator.dupe(u8, cut) else null;
    }

    var reasoning_parts = std.ArrayList([]const u8).empty;
    defer reasoning_parts.deinit(allocator);
    var visible_parts = std.ArrayList([]const u8).empty;
    defer visible_parts.deinit(allocator);
    var tool_parts = std.ArrayList([]const u8).empty;
    defer tool_parts.deinit(allocator);

    var pos: usize = 0;
    while (pos < cut.len) {
        while (pos < cut.len and (cut[pos] == ' ' or cut[pos] == '\t' or cut[pos] == '\r' or cut[pos] == '\n')) : (pos += 1) {}
        if (pos >= cut.len) break;
        if (std.mem.startsWith(u8, cut[pos..], r_eom)) {
            pos += r_eom.len;
            continue;
        }
        var after_start = false;
        if (std.mem.startsWith(u8, cut[pos..], r_start)) {
            after_start = true;
            pos += r_start.len;
        }
        const msg_at = std.mem.indexOfPos(u8, cut, pos, r_msg);
        const eom_at = std.mem.indexOfPos(u8, cut, pos, r_eom);
        const start_at = std.mem.indexOfPos(u8, cut, pos, r_start);
        const next_delim = earliest3(eom_at, start_at, null);
        if (msg_at != null and (next_delim == null or msg_at.? < next_delim.?)) {
            const hdr = cut[pos..msg_at.?];
            const kind = classifyRecipientHeader(hdr, after_start);
            if (kind == .invalid_role) break;
            const body_start = msg_at.? + r_msg.len;
            const next_eom = std.mem.indexOfPos(u8, cut, body_start, r_eom);
            const next_start = std.mem.indexOfPos(u8, cut, body_start, r_start);
            const body_end = earliest3(next_eom, next_start, null) orelse cut.len;
            const body = cut[body_start..body_end];
            switch (kind) {
                .self => {
                    const r = std.mem.trim(u8, body, "\n ");
                    if (r.len > 0) try reasoning_parts.append(allocator, r);
                },
                .visible => {
                    if (leakedToolMarkupStart(.recipient_token, body)) |mark| {
                        const vis = std.mem.trim(u8, body[0..mark], "\n ");
                        if (vis.len > 0) try visible_parts.append(allocator, vis);
                        const tool_tail = std.mem.trim(u8, body[mark..], " \t\r\n");
                        if (tool_tail.len > 0) try tool_parts.append(allocator, tool_tail);
                    } else {
                        const vis = std.mem.trim(u8, body, "\n ");
                        if (vis.len > 0) try visible_parts.append(allocator, vis);
                    }
                },
                .tool => {
                    const t = std.mem.trim(u8, body, " \t\r\n");
                    if (std.mem.indexOf(u8, t, tool_syntax.ATEM_CALLS_OPEN) != null or
                        std.mem.indexOf(u8, t, tool_syntax.ATEM_INVOKE.invoke) != null)
                    {
                        try tool_parts.append(allocator, t);
                    }
                },
                .invalid_role => break,
            }
            if (next_eom != null and body_end == next_eom.?) {
                pos = body_end + r_eom.len;
            } else {
                pos = body_end;
            }
        } else {
            // Incomplete header without <|message|>: discard framing rather than leaking it.
            if (next_delim) |nd| {
                if (eom_at != null and nd == eom_at.?) {
                    pos = nd + r_eom.len;
                } else {
                    pos = nd;
                }
            } else {
                break;
            }
        }
    }

    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    if (reasoning_parts.items.len > 0) {
        try out.appendSlice(allocator, Reading.token.open());
        try out.appendSlice(allocator, Reading.token.lead());
        try out.append(allocator, '\n');
        for (reasoning_parts.items, 0..) |r, idx| {
            if (idx > 0) try out.appendSlice(allocator, "\n\n");
            try out.appendSlice(allocator, r);
        }
        try out.appendSlice(allocator, Reading.token.close());
        try out.append(allocator, '\n');
    }
    for (visible_parts.items, 0..) |v, idx| {
        if (idx > 0) try out.appendSlice(allocator, content_join);
        try out.appendSlice(allocator, v);
    }
    if (tool_parts.items.len > 0) {
        if (visible_parts.items.len > 0) try out.append(allocator, '\n');
        for (tool_parts.items, 0..) |t, idx| {
            if (idx > 0) try out.append(allocator, '\n');
            try out.appendSlice(allocator, t);
        }
    }
    return try out.toOwnedSlice(allocator);
}

/// Zero-allocation direct split for unnormalized `.recipient_token` replies (single thought / single visible block).
fn splitRecipientDirect(text: []const u8) ThinkSplit {
    const r_start = reply_tags.recipient_start_mark;
    const r_msg = reply_tags.recipient_message_mark;
    const r_eom = reply_tags.recipient_eom_mark;
    const cut = recipientHallucinationCut(.recipient_token, text);
    if (!hasRecipientMarkers(cut)) {
        if (looksLikeRecipientHeaderPrefix(cut) and std.mem.trim(u8, cut, " \t\r\n").len > 0) {
            return .{ .reasoning_content = null, .content = "" };
        }
        return .{ .reasoning_content = null, .content = cut };
    }
    var reasoning: ?[]const u8 = null;
    var closed = false;
    var content: []const u8 = "";
    var pos: usize = 0;
    while (pos < cut.len) {
        while (pos < cut.len and (cut[pos] == ' ' or cut[pos] == '\t' or cut[pos] == '\r' or cut[pos] == '\n')) : (pos += 1) {}
        if (pos >= cut.len) break;
        if (std.mem.startsWith(u8, cut[pos..], r_eom)) {
            pos += r_eom.len;
            continue;
        }
        var after_start = false;
        if (std.mem.startsWith(u8, cut[pos..], r_start)) {
            after_start = true;
            pos += r_start.len;
        }
        const msg_at = std.mem.indexOfPos(u8, cut, pos, r_msg);
        const eom_at = std.mem.indexOfPos(u8, cut, pos, r_eom);
        const start_at = std.mem.indexOfPos(u8, cut, pos, r_start);
        const next_delim = earliest3(eom_at, start_at, null);
        if (msg_at != null and (next_delim == null or msg_at.? < next_delim.?)) {
            const kind = classifyRecipientHeader(cut[pos..msg_at.?], after_start);
            if (kind == .invalid_role) break;
            const body_start = msg_at.? + r_msg.len;
            const next_eom = std.mem.indexOfPos(u8, cut, body_start, r_eom);
            const next_start = std.mem.indexOfPos(u8, cut, body_start, r_start);
            const body_end = earliest3(next_eom, next_start, null) orelse cut.len;
            const body = cut[body_start..body_end];
            switch (kind) {
                .self => {
                    const r = std.mem.trim(u8, body, "\n ");
                    if (r.len > 0 and reasoning == null) reasoning = r;
                    if (body_end < cut.len) closed = true;
                },
                .visible => {
                    const v = std.mem.trim(u8, body, "\n ");
                    if (v.len > 0 and content.len == 0) content = v;
                },
                .tool => {},
                .invalid_role => break,
            }
            pos = if (next_eom != null and body_end == next_eom.?) body_end + r_eom.len else body_end;
        } else {
            if (next_delim) |nd| {
                pos = if (eom_at != null and nd == eom_at.?) nd + r_eom.len else nd;
            } else break;
        }
    }
    return .{ .reasoning_content = reasoning, .content = content, .closed = closed, .reasoning_trimmed = true };
}

pub fn splitThinkBlockKeepingMarkup(reading: Reading, text: []const u8, thinking: bool, opened_by_template: bool) ThinkSplit {
    if (reading == .recipient_token and !std.mem.startsWith(u8, text, Reading.token.open())) {
        return splitRecipientDirect(text);
    }
    var tags: Tags = .{ .reading = reading, .opened = opened_by_template };
    const open_len = thinkOpenLenAt(reading, text);
    const has_chan_open = reading.readsChannel() and std.mem.startsWith(u8, text, "<|channel>thought");
    const chan_close = if (has_chan_open or (opened_by_template and open_len == null))
        tool_reading.firstOutsideCalls(text, 0, true, &tags, .channel_close)
    else
        null;
    const think_close = if (!has_chan_open and (open_len != null or opened_by_template))
        indexOfThinkCloseTagIn(&tags, text, 0)
    else
        null;

    // Gemma 4 style: <|channel>thought\n...<channel|>\n<|channel>\ncontent.
    // Only enter when explicitly opened by `<|channel>thought`, or when template-opened without a literal
    // `<think>` opener AND no earlier `</think>` closer precedes `<channel|>`.
    if (chan_close) |close| {
        const earlier_think = if (think_close) |tc| tc.pos < close.pos else false;
        if (!earlier_think) {
            const end = close.pos;
            const think_tag = "<|channel>thought\n";
            var reasoning_start: usize = if (std.mem.startsWith(u8, text, think_tag)) think_tag.len else if (has_chan_open) "<|channel>thought".len else 0;
            var trimmed = false;
            const chan_lead = leadLenAt(text, reasoning_start);
            if (has_chan_open and chan_lead > 0 and std.mem.startsWith(u8, text[reasoning_start + chan_lead ..], "\n")) {
                reasoning_start += chan_lead;
                trimmed = true;
            }
            const reasoning = std.mem.trim(u8, text[reasoning_start..end], "\n ");
            var content = std.mem.trimStart(u8, text[end + 10 ..], "\n ");
            // Strip the content channel tag: <|channel>\n or <|channel>. A
            // re-opened THOUGHT channel (`<|channel>thought…`) is NOT a content
            // opener — stripping its `<|channel>` prefix here left a bare "thought"
            // in visible content (2026-06-19 live); leave it for stripTrailingThinkOpen.
            if (std.mem.startsWith(u8, content, "<|channel>\n")) {
                content = content[11..];
            } else if (std.mem.startsWith(u8, content, "<|channel>") and !std.mem.startsWith(u8, content, "<|channel>thought")) {
                content = content[10..];
            }
            content = std.mem.trimStart(u8, content, "\n ");
            return .{
                .reasoning_content = if (reasoning.len > 0) reasoning else null,
                .content = trimTrailingThinkClosers(reading, stripTrailingThinkOpen(reading, content)),
                .closed = true,
                .reasoning_trimmed = trimmed,
            };
        }
    }
    // Standard style: <think>...</think>
    if (think_close) |close| {
        var reasoning_start: usize = open_len orelse 0;
        var trimmed = false;
        const open_lead = leadLenAt(text, reasoning_start);
        if (open_len != null and open_lead > 0 and std.mem.startsWith(u8, text[reasoning_start + open_lead ..], "\n")) {
            reasoning_start += open_lead;
            trimmed = true;
        }
        const reasoning = std.mem.trim(u8, text[reasoning_start..close.pos], "\n ");
        const content = std.mem.trimStart(u8, text[close.pos + close.len ..], "\n ");
        return .{
            .reasoning_content = if (reasoning.len > 0) reasoning else null,
            .content = trimTrailingThinkClosers(reading, stripTrailingThinkOpen(reading, content)),
            .closed = true,
            .reasoning_trimmed = trimmed,
        };
    }
    if (thinking) {
        // Unclosed think block: split policy depends on whether the model's
        // output begins with a literal opener.
        //   • Literal opener present → model definitely entered thinking but
        //     ran out of tokens / didn't close. Treat as reasoning.
        //   • No literal opener + template-injected opener → generation began
        //     INSIDE the block (Qwen 3.5/3.6 render `…assistant\n<think>\n`);
        //     an unclosed tail is truncated reasoning, never content.
        //   • No literal opener + no template opener → the model answered
        //     directly (Gemma style); keep the answer visible as content.
        if (openThoughtBody(reading, text, opened_by_template)) |reasoning| {
            return .{ .reasoning_content = if (reasoning.len > 0) reasoning else null, .content = "" };
        }
        // Prose answer that ENDS by opening a new, unclosed thought block
        // (Gemma 12B tail behavior): the text before the opener is the
        // answer; the dangling thought is reasoning. The raw opener tag must
        // never leak into visible content.
        if (lastUnclosedThinkOpenIn(&tags, text)) |o| {
            const pre = trimLeadingOrphanCloserTags(reading, text[0..o.pos]);
            const content = trimTrailingThinkClosersIfPresent(reading, std.mem.trimEnd(u8, pre, "\n "));
            const reasoning = std.mem.trimStart(u8, text[o.after..], "\n ");
            return .{
                .reasoning_content = if (reasoning.len > 0) reasoning else null,
                .content = content,
            };
        }
        // No thought block, but the model may have emitted (or been truncated
        // right after) a dangling Gemma 4 *content* channel opener `<|channel>`
        // / `<|channel>\n` or orphan close tags. Strip them so a cut-off reply
        // never leaks raw control tags into visible content; whatever follows
        // is the answer.
        var content = trimLeadingOrphanCloserTags(reading, text);
        if (reading.readsChannel()) {
            if (std.mem.startsWith(u8, content, "<|channel>\n")) {
                content = content[11..];
            } else if (std.mem.startsWith(u8, content, "<|channel>")) {
                content = content[10..];
            }
            content = trimLeadingOrphanCloserTags(reading, content);
        }
        return .{ .reasoning_content = null, .content = trimTrailingThinkClosersIfPresent(reading, content) };
    }
    const trimmed_lead = std.mem.trimStart(u8, text, "\n ");
    const has_lead_closer = (reading.readsChannel() and std.mem.startsWith(u8, trimmed_lead, "<channel|>")) or
        thinkCloseLenAt(reading, trimmed_lead) != null;
    const content = if (has_lead_closer) trimLeadingOrphanCloserTags(reading, trimmed_lead) else text;
    return .{ .reasoning_content = null, .content = trimTrailingThinkClosersIfPresent(reading, content) };
}

fn startsWithThinkOpen(reading: Reading, text: []const u8) bool {
    return thinkOpenLenAt(reading, text) != null or
        (reading.readsChannel() and std.mem.startsWith(u8, text, "<|channel>thought"));
}

/// The reasoning of a thought that has no close yet and starts `text` (its literal opener, or the
/// template's), or null when `text` does not start one.
fn openThoughtBody(reading: Reading, text: []const u8, opened_by_template: bool) ?[]const u8 {
    if (startsWithThinkOpen(reading, text)) {
        const start: usize = if (thinkOpenLenAt(reading, text)) |l| l else if (std.mem.startsWith(u8, text, "<|channel>thought\n")) "<|channel>thought\n".len else "<|channel>thought".len;
        return std.mem.trimStart(u8, text[start..], "\n ");
    }
    return if (opened_by_template) std.mem.trimStart(u8, text, "\n ") else null;
}

/// Earliest close tag at or after `from` (either tag family), over the searches `tags` keeps for this text.
fn nextThinkCloseIn(tags: *Tags, text: []const u8, from: usize) ?ThinkOpen {
    const chan = if (tool_reading.firstOutsideCalls(text, from, true, tags, .channel_close)) |c| c.pos else null;
    const think = indexOfThinkCloseTagIn(tags, text, from);
    if (chan == null and think == null) return null;
    if (think == null or (chan != null and chan.? < think.?.pos)) {
        return .{ .pos = chan.?, .after = chan.? + "<channel|>".len, .is_think_style = false };
    }
    return .{ .pos = think.?.pos, .after = think.?.pos + think.?.len, .is_think_style = true };
}

/// Skip an optional Gemma 4 CONTENT channel opener (`<|channel>` not followed
/// by `thought`) plus surrounding newlines, right after a thought close.
fn skipContentChannelTag(reading: Reading, text: []const u8, start: usize) usize {
    var pos = start;
    while (pos < text.len and (text[pos] == '\n' or text[pos] == ' ')) pos += 1;
    if (!reading.readsChannel()) return pos;
    const tag = "<|channel>";
    if (pos + tag.len <= text.len and std.mem.eql(u8, text[pos .. pos + tag.len], tag)) {
        const rest = text[pos + tag.len ..];
        if (!std.mem.startsWith(u8, rest, "thought")) {
            pos += tag.len;
            while (pos < text.len and (text[pos] == '\n' or text[pos] == ' ')) pos += 1;
        }
    }
    return pos;
}

/// Whether the last think/channel close tag outside calls in `text` ends the text
/// (only `"\n "` or an optional content channel opener follows it).
/// Byte length of the visible prose prefix in `text` BEFORE the first think/channel
/// block starts. Returns `0` when `opened_by_template` is true or when `text` begins
/// with a think/channel opener.
pub fn firstThoughtPrefixLen(reading: Reading, text: []const u8, opened_by_template: bool) usize {
    if (opened_by_template) return 0;
    var tags: Tags = .{ .reading = reading };
    return if (nextThinkOpenIn(&tags, text, 0)) |o| o.pos else text.len;
}

/// Byte index immediately after the last closed think/channel thought (and any
/// following `skipContentChannelTag` whitespace/content-channel tag) in `text`,
/// or `null` when `text` contains no closed thought.
pub fn lastClosedThoughtEnd(reading: Reading, text: []const u8, opened_by_template: bool) ?usize {
    var tags: Tags = .{ .reading = reading, .opened = opened_by_template };
    var pos: usize = 0;
    var last_end: ?usize = null;
    const starts_with_open = startsWithThinkOpen(reading, text);

    if (opened_by_template and !starts_with_open) {
        if (nextThinkCloseIn(&tags, text, 0)) |lc| {
            pos = skipContentChannelTag(reading, text, lc.after);
            last_end = pos;
        }
    }

    while (nextThinkOpenIn(&tags, text, pos)) |o| {
        const close = tool_reading.firstOutsideCalls(text, o.after, true, &tags, if (o.is_think_style) .think_close else .channel_close) orelse break;
        pos = skipContentChannelTag(reading, text, close.pos + close.len);
        last_end = pos;
    }

    return last_end;
}

/// Strip any orphan think/channel close tags in `text[0..open_pos]` before the first
/// think/channel opener (or `text.len` if none). Returns `null` when no close tag precedes
/// the first opener.
pub fn stripLeadingOrphanClosers(reading: Reading, allocator: std.mem.Allocator, text: []const u8) !?[]u8 {
    var tags: Tags = .{ .reading = reading };
    const open_pos = if (nextThinkOpenIn(&tags, text, 0)) |o| o.pos else text.len;
    const first_close = nextThinkCloseIn(&tags, text, 0) orelse return null;
    if (first_close.pos >= open_pos) return null;

    var spans = std.ArrayList(Span).empty;
    defer spans.deinit(allocator);
    _ = try spansWithoutClosers(reading, allocator, &spans, text, 0, open_pos);

    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    for (spans.items) |s| {
        if (s.from < s.to) try out.appendSlice(allocator, text[s.from..s.to]);
    }
    try out.appendSlice(allocator, text[open_pos..]);
    return try out.toOwnedSlice(allocator);
}

pub const SpanContext = struct {
    owned: ?[]u8 = null,
    text: []const u8,
    pad_len: usize = 0,

    pub fn deinit(self: *const SpanContext, allocator: std.mem.Allocator) void {
        if (self.owned) |o| allocator.free(o);
    }
};

fn openCodeSpanPad(reading: Reading, full_buf: []const u8, delivered: usize, out_pad: *[6]u8) []const u8 {
    _ = reading;
    if (delivered == 0) return "";
    const line_start = if (std.mem.lastIndexOfScalar(u8, full_buf[0..delivered], '\n')) |nl| nl + 1 else 0;
    const prefix = full_buf[line_start..delivered];
    if (prefix.len == 0) return "";
    var span = CodeSpan{};
    span.feed(prefix);
    const fence_cont = span.run >= 3 and delivered < full_buf.len and full_buf[delivered] == '`';
    if (span.open == null and !fence_cont and (span.run == 0 or span.run >= 3)) return "";
    var n: usize = 0;
    if (span.open != null) {
        out_pad[n] = '`';
        n += 1;
        out_pad[n] = 'x';
        n += 1;
    }
    if (span.run > 0 and span.run < 3) {
        for (0..span.run) |_| {
            out_pad[n] = '`';
            n += 1;
        }
    } else if (fence_cont) {
        for (0..3) |_| {
            out_pad[n] = '`';
            n += 1;
        }
    }
    return out_pad[0..n];
}

/// Synthetic non-fence prefix preserving the active inline code-span / trailing-backtick-run state
/// at the end of a delivered `tail` when `.split_think` clears `text_buf` and resets `think_scan`.
/// Prefixed with `'x'` so a trailing backtick run never looks like a start-of-line markdown fence.
pub fn openCodeSpanSeed(reading: Reading, tail: []const u8, out_pad: *[8]u8) []const u8 {
    if (reading != .text or tail.len == 0) return "";
    const line_start = if (std.mem.lastIndexOfScalar(u8, tail, '\n')) |nl| nl + 1 else 0;
    const prefix = tail[line_start..];
    if (prefix.len == 0) return "";
    var span = CodeSpan{};
    span.feed(prefix);
    if (span.open == null and span.run == 0) return "";
    var n: usize = 0;
    out_pad[n] = 'x';
    n += 1;
    if (span.open != null) {
        out_pad[n] = '`';
        n += 1;
        out_pad[n] = 'x';
        n += 1;
    }
    if (span.run > 0 and span.run < 3) {
        for (0..span.run) |_| {
            out_pad[n] = '`';
            n += 1;
        }
    } else if (span.run >= 3) {
        for (0..3) |_| {
            out_pad[n] = '`';
            n += 1;
        }
    }
    return out_pad[0..n];
}

/// Return `full_buf[delivered..]`, prepending the active inline code-span state from the
/// current line of `full_buf[0..delivered]` when a backtick span is still open or ends mid-run.
pub fn spanContextSlice(reading: Reading, allocator: std.mem.Allocator, full_buf: []const u8, delivered: usize) !SpanContext {
    var pad_buf: [6]u8 = undefined;
    const pad = openCodeSpanPad(reading, full_buf, delivered, &pad_buf);
    const tail = full_buf[delivered..];
    if (pad.len == 0) return .{ .text = tail };
    const joined = try std.mem.concat(allocator, u8, &.{ pad, tail });
    return .{ .owned = joined, .text = joined, .pad_len = pad.len };
}

/// Segments parsed from the tail of `think_buf` after a closing tag when the plain stream
/// held multiple tokens behind an unresolved code span until `\n` or EOS.
pub const CloseTail = struct {
    pre_content: []const u8 = "",
    closed_reasoning: []const u8 = "",
    had_closed_thought: bool = false,
    post_content: []const u8 = "",
    content: []const u8 = "",
    open_thought: []const u8 = "",
    bufs: [3]?[]u8 = .{ null, null, null },

    pub fn deinit(self: *CloseTail, allocator: std.mem.Allocator) void {
        for (self.bufs) |b| if (b) |slice| allocator.free(slice);
    }
};

fn splitTrailingOpenThought(clean: []const u8, open: ?ThinkOpen) struct { vis: []const u8, open: []const u8 } {
    if (open) |o| {
        return .{
            .vis = std.mem.trimEnd(u8, std.mem.trimStart(u8, clean[0..o.pos], "\n "), "\n "),
            .open = clean[o.pos..],
        };
    }
    return .{ .vis = std.mem.trimStart(u8, clean, "\n "), .open = "" };
}

/// Decompose the slice immediately after a closing think/channel tag in the plain stream's `think_buf`.
pub fn parseCloseTail(reading: Reading, allocator: std.mem.Allocator, after: []const u8) !CloseTail {
    const start = skipContentChannelTag(reading, after, 0);
    const s = after[start..];
    if (s.len == 0) return .{};

    // Strip any orphan close tags preceding the first opener before looking for closed thoughts,
    // since `lastClosedThoughtEnd` treats a leading close as an unprompted block boundary.
    const s_stripped = try stripLeadingOrphanClosers(reading, allocator, s);
    errdefer if (s_stripped) |b| allocator.free(b);
    const clean_s = s_stripped orelse s;

    const cut = lastClosedThoughtEnd(reading, clean_s, false) orelse {
        const tail = splitTrailingOpenThought(clean_s, nextThinkOpen(reading, clean_s, 0));
        return .{
            .content = tail.vis,
            .open_thought = tail.open,
            .bufs = .{ s_stripped, null, null },
        };
    };

    const head = clean_s[0..cut];
    const rest = clean_s[cut..];
    const prefix_len = firstThoughtPrefixLen(reading, head, false);
    const pre_content = std.mem.trimEnd(u8, std.mem.trimStart(u8, head[0..prefix_len], "\n "), "\n ");
    const post_head = head[prefix_len..];
    const post_norm = try normalizeEmbeddedThinkBlocks(reading, allocator, post_head, false);
    errdefer if (post_norm) |b| allocator.free(b);
    const post_split = splitThinkBlock(reading, post_norm orelse post_head, true, false);

    const rest_stripped = try stripLeadingOrphanClosers(reading, allocator, rest);
    errdefer if (rest_stripped) |b| allocator.free(b);
    const clean_rest = rest_stripped orelse rest;
    const tail = splitTrailingOpenThought(clean_rest, nextThinkOpen(reading, clean_rest, 0));
    return .{
        .pre_content = pre_content,
        .closed_reasoning = post_split.reasoning_content orelse "",
        .had_closed_thought = true,
        .post_content = post_split.content,
        .content = tail.vis,
        .open_thought = tail.open,
        .bufs = .{ s_stripped, post_norm, rest_stripped },
    };
}

/// A byte range of the text a reply was generated as.
pub const Span = struct { from: usize, to: usize };

/// Byte spans `[from, to)` of every thought body inside `text` (decoded under `reading` via `ReplyDecoder`), in order,
/// excluding opener/closer tags, visible content, and trimmed leaked call markup. Matches the exact block grammar of
/// `normalizeEmbeddedThinkBlocks` + `splitThinkBlock`. Caller owns the returned slice.
pub fn thoughtBodySpans(reading: Reading, allocator: std.mem.Allocator, text: []const u8, opened_by_template: bool) ![]Span {
    var spans = std.ArrayList(Span).empty;
    errdefer spans.deinit(allocator);
    const appendSlice = struct {
        fn run(al: std.mem.Allocator, list: *std.ArrayList(Span), base: []const u8, sub: []const u8) !void {
            if (sub.len == 0) return;
            const from = @intFromPtr(sub.ptr) - @intFromPtr(base.ptr);
            try list.append(al, .{ .from = from, .to = from + sub.len });
        }
    }.run;

    var tags: Tags = .{ .reading = reading, .opened = opened_by_template };
    var pos: usize = 0;
    var closed_blocks: usize = 0;

    const starts_with_open = startsWithThinkOpen(reading, text);

    // Template-opened leading block: when the prompt opened the thought and the
    // reply did not start with its own opener, everything up to the first close
    // tag (or end of reply if unclosed) is reasoning.
    if (opened_by_template and !starts_with_open) {
        if (nextThinkCloseIn(&tags, text, 0)) |lc| {
            const body = trimThoughtMarkup(reading, std.mem.trim(u8, text[0..lc.pos], "\n "));
            try appendSlice(allocator, &spans, text, body);
            closed_blocks += 1;
            pos = skipContentChannelTag(reading, text, lc.after);
        } else {
            const body = trimLeakedToolMarkup(reading, std.mem.trimStart(u8, text, "\n "));
            try appendSlice(allocator, &spans, text, body);
            return spans.toOwnedSlice(allocator);
        }
    }

    while (nextThinkOpenIn(&tags, text, pos)) |o| {
        const found: ?TagAt = tool_reading.firstOutsideCalls(text, o.after, true, &tags, if (o.is_think_style) .think_close else .channel_close);
        if (found) |close| {
            const body = trimThoughtMarkup(reading, std.mem.trim(u8, text[o.after..close.pos], "\n "));
            try appendSlice(allocator, &spans, text, body);
            closed_blocks += 1;
            pos = skipContentChannelTag(reading, text, close.pos + close.len);
        } else {
            const raw_body = if (closed_blocks > 0)
                std.mem.trim(u8, text[o.after..], "\n ")
            else
                std.mem.trimStart(u8, text[o.after..], "\n ");
            const body = trimLeakedToolMarkup(reading, raw_body);
            try appendSlice(allocator, &spans, text, body);
            return spans.toOwnedSlice(allocator);
        }
    }

    if (closed_blocks == 0 and opened_by_template) {
        const body = trimLeakedToolMarkup(reading, std.mem.trimStart(u8, text, "\n "));
        try appendSlice(allocator, &spans, text, body);
    }
    return spans.toOwnedSlice(allocator);
}

/// The generated tokens the delivered reasoning `delivered_text` is made of: single-pass decode through
/// `ReplyDecoder`, thought-body span extraction (never matching `<think>`/`</think>` tags, visible prose, or
/// synthetic `"\n\n"` multi-thought joins), capped to the delivered bytes, with zero `tok.encode` re-encoding.
pub fn reasoningTokenCount(
    allocator: std.mem.Allocator,
    tok: *const Tokenizer,
    reading: Reading,
    opens_think: bool,
    generated: []const u32,
    delivered_text: []const u8,
) !usize {
    if (delivered_text.len == 0 or generated.len == 0) return 0;
    const bare_owned = try withoutLead(allocator, delivered_text);
    defer if (bare_owned) |b| allocator.free(b);
    const bare = bare_owned orelse delivered_text;
    if (bare.len == 0) return 0;

    var raw = std.ArrayList(u8).empty;
    defer raw.deinit(allocator);
    var scratch = std.ArrayList(u8).empty;
    defer scratch.deinit(allocator);
    const tok_spans = try allocator.alloc(Span, generated.len);
    defer allocator.free(tok_spans);

    var dec: ReplyDecoder = .{ .reading = reading };
    var carry_start: ?usize = null;
    for (generated, 0..) |id, i| {
        const before = raw.items.len;
        const prev_carry: usize = dec.carry_len;
        const step = try dec.decodeAppend(allocator, tok, id, &raw, &scratch);
        if (prev_carry > 0 and step.flush_end > before) {
            for (carry_start.?..i) |ci| tok_spans[ci].to = step.flush_end;
            carry_start = null;
        }
        tok_spans[i] = .{ .from = step.token_from, .to = step.token_to };
        // Token `i` merged with `prev_carry` into a 3-byte `\u{fffd}` iff more bytes flushed than were carried:
        // start its span at `before` so it covers the completed replacement character (whether 1-byte `0x91` or `"\x91x"`).
        if (prev_carry > 0 and step.flush_end - before > prev_carry) {
            tok_spans[i].from = before;
        }
        if (dec.carry_len > 0 and carry_start == null) {
            carry_start = i;
        }
    }
    const tail = dec.flush();
    if (tail.len > 0) {
        try raw.appendSlice(allocator, tail);
        if (carry_start) |cs| {
            for (cs..generated.len) |ci| tok_spans[ci].to = raw.items.len;
        }
    }

    const body_spans = try thoughtBodySpans(reading, allocator, raw.items, opens_think);
    defer allocator.free(body_spans);

    var single_fallback: [1]Span = undefined;
    var active: []Span = body_spans;
    if (body_spans.len > 0) {
        var bi: usize = 0;
        var matched_any = false;
        for (body_spans) |*s| {
            if (bi >= bare.len) {
                s.to = s.from;
                continue;
            }
            // Multi-thought delivery joins consecutive non-empty thought bodies with synthetic "\n\n".
            if (matched_any and std.mem.startsWith(u8, bare[bi..], "\n\n")) {
                bi += 2;
            }
            var p = s.from;
            var matched_end = s.from;
            while (p < s.to and bi < bare.len) {
                if (reading != .text) {
                    const lead = leadLenAt(raw.items[0..s.to], p);
                    if (lead > 0) {
                        p += lead;
                        continue;
                    }
                }
                if (raw.items[p] != bare[bi]) break;
                p += 1;
                bi += 1;
                matched_end = p;
            }
            if (matched_end > s.from) matched_any = true;
            s.to = matched_end;
        }
    } else if (std.mem.indexOf(u8, raw.items, bare)) |from| {
        // Constrained protocols that route a tag-less reasoning prefix before the payload byte.
        single_fallback[0] = .{ .from = from, .to = from + bare.len };
        active = single_fallback[0..1];
    } else {
        return 0;
    }

    var count: usize = 0;
    var si: usize = 0;
    for (tok_spans) |ts| {
        if (ts.from == ts.to) continue;
        while (si < active.len and (active[si].to <= ts.from or active[si].from == active[si].to)) si += 1;
        if (si >= active.len) break;
        if (ts.to > active[si].from) count += 1;
    }
    return count;
}

/// The pieces of `text[from..to]` between its think/thought closers, appended to `spans`: a stream drops a closer's marker
/// token (`ContentStream.deliver`), and a closer inside a code span is text on both. Whether any closer was cut.
fn spansWithoutClosers(reading: Reading, allocator: std.mem.Allocator, spans: *std.ArrayList(Span), text: []const u8, from: usize, to: usize) !bool {
    const part = text[from..to];
    var tags: Tags = .{ .reading = reading };
    var pos: usize = 0;
    var cut = false;
    while (nextThinkCloseIn(&tags, part, pos)) |c| {
        try spans.append(allocator, .{ .from = from + pos, .to = from + c.pos });
        pos = c.after;
        cut = true;
    }
    try spans.append(allocator, .{ .from = from + pos, .to = to });
    return cut;
}

/// `spans` with "\n " trimmed from the start of the first and the end of the last byte they cover, as `std.mem.trim` reads
/// their concatenation; spans that trim to nothing go.
fn trimSpans(text: []const u8, spans: []Span) []Span {
    var a: usize = 0;
    var b = spans.len;
    while (a < b) : (a += 1) {
        const s = &spans[a];
        while (s.from < s.to and (text[s.from] == '\n' or text[s.from] == ' ')) s.from += 1;
        if (s.from < s.to) break;
    }
    while (b > a) : (b -= 1) {
        const s = &spans[b - 1];
        while (s.to > s.from and (text[s.to - 1] == '\n' or text[s.to - 1] == ' ')) s.to -= 1;
        if (s.from < s.to) break;
    }
    return spans[a..b];
}

/// The bytes that join two content parts of a reply around a thought (`normalizeEmbeddedThinkBlocks`, `ContentStream`).
pub const content_join = "\n";

/// Merge ALL closed think/thought blocks in `text` into one leading block.
///
/// The split/strip layer understands exactly one leading block plus an
/// optional UNCLOSED trailing opener. Gemma 4 12B, however, re-opens a thought
/// channel mid-turn and closes it again (`…content<|channel>thought\n…
/// <channel|>more content`) — observed live via Claude Code on /v1/messages,
/// where the raw pair leaked verbatim into the visible text block. This pass
/// rewrites such output to `<|channel>thought\n{all thought text}<channel|>
/// {all content}` so every downstream consumer (splitThinkBlock,
/// parseToolCalls) handles it unchanged.
///
/// Returns null when no rewrite is needed (zero or one LEADING closed block —
/// the overwhelmingly common case, zero-cost). An unclosed trailing opener is
/// left in place for the existing trailing-strip logic.
pub fn normalizeEmbeddedThinkBlocks(reading: Reading, allocator: std.mem.Allocator, text: []const u8, opened_by_template: bool) !?[]u8 {
    if (reading == .recipient_token) return normalizeRecipientBlocks(allocator, text);
    var reasoning_parts = std.ArrayList([]const u8).empty;
    defer reasoning_parts.deinit(allocator);
    // The pieces of every content part in order, and where each part's pieces end.
    var spans = std.ArrayList(Span).empty;
    defer spans.deinit(allocator);
    var part_ends = std.ArrayList(usize).empty;
    defer part_ends.deinit(allocator);
    var stripped_closer = false;

    var style_think = false;
    var style_set = false;
    var closed_blocks: usize = 0;
    var first_block_leading = false;
    var pos: usize = 0;

    const starts_with_open = startsWithThinkOpen(reading, text);

    // Template-opened leading block: when the prompt opened the thought and the
    // reply did not start with its own opener, everything up to the first close
    // tag is reasoning.
    var tags: Tags = .{ .reading = reading, .opened = opened_by_template };
    if (opened_by_template and !starts_with_open) {
        if (nextThinkCloseIn(&tags, text, 0)) |lc| {
            try reasoning_parts.append(allocator, trimThoughtMarkup(reading, std.mem.trim(u8, text[0..lc.pos], "\n ")));
            style_think = lc.is_think_style;
            style_set = true;
            closed_blocks += 1;
            first_block_leading = true;
            pos = skipContentChannelTag(reading, text, lc.after);
        }
    }

    while (true) {
        const o = nextThinkOpenIn(&tags, text, pos) orelse {
            stripped_closer = try spansWithoutClosers(reading, allocator, &spans, text, pos, text.len) or stripped_closer;
            try part_ends.append(allocator, spans.items.len);
            break;
        };
        const found: ?TagAt = tool_reading.firstOutsideCalls(text, o.after, true, &tags, if (o.is_think_style) .think_close else .channel_close);
        const close = found orelse {
            // With no closed block the split's own unclosed arm reads the opener;
            // still strip any orphan close tags preceding the opener so prose stays clean.
            if (closed_blocks == 0) {
                stripped_closer = try spansWithoutClosers(reading, allocator, &spans, text, pos, o.pos) or stripped_closer;
                if (stripped_closer) try spans.append(allocator, .{ .from = o.pos, .to = text.len });
                break;
            }
            // A thought re-opened and cut by the end of the reply is reasoning, cut as an unclosed thought just as a stream cuts it.
            stripped_closer = try spansWithoutClosers(reading, allocator, &spans, text, pos, o.pos) or stripped_closer;
            try part_ends.append(allocator, spans.items.len);
            try reasoning_parts.append(allocator, trimLeakedToolMarkup(reading, std.mem.trim(u8, text[o.after..], "\n ")));
            closed_blocks += 1;
            break;
        };
        stripped_closer = try spansWithoutClosers(reading, allocator, &spans, text, pos, o.pos) or stripped_closer;
        try part_ends.append(allocator, spans.items.len);
        try reasoning_parts.append(allocator, trimThoughtMarkup(reading, std.mem.trim(u8, text[o.after..close.pos], "\n ")));
        if (!style_set) {
            style_think = o.is_think_style;
            style_set = true;
        }
        closed_blocks += 1;
        if (o.pos == 0) first_block_leading = true;
        pos = skipContentChannelTag(reading, text, close.pos + close.len);
    }

    // Rewrite when any orphan closer was stripped (even with zero closed blocks) or
    // when a closed block exists beyond a single leading one.
    if (closed_blocks == 0) {
        if (!stripped_closer) return null;
        var out = std.ArrayList(u8).empty;
        errdefer out.deinit(allocator);
        for (spans.items) |k| {
            if (k.from < k.to) try out.appendSlice(allocator, text[k.from..k.to]);
        }
        return try out.toOwnedSlice(allocator);
    }
    if (closed_blocks == 1 and first_block_leading and !stripped_closer) return null;

    var joined = std.ArrayList(u8).empty;
    defer joined.deinit(allocator);
    var non_empty_parts: usize = 0;
    for (reasoning_parts.items) |r| {
        if (r.len == 0) continue;
        if (non_empty_parts > 0) try joined.appendSlice(allocator, "\n\n");
        try joined.appendSlice(allocator, r);
        non_empty_parts += 1;
    }
    // Each thought was cut individually above; if joining two thoughts pairs an earlier unfinished opener with a later
    // stray closer, mark the synthetic opener so `splitThinkBlock` does not re-cut across the thought boundary.
    const cross_boundary = non_empty_parts > 1 and tool_reading.closedThoughtMarkupStart(reading, joined.items) != null;

    // Never wrap `joined` with a style whose closer appears unescaped inside `joined`:
    // downstream `splitThinkBlock` would split early and dump the tail + synthetic closer into content.
    const has_think_closer = blk: {
        var ct: Tags = .{ .reading = reading, .opened = true };
        break :blk indexOfThinkCloseTagIn(&ct, joined.items, 0) != null;
    };
    const has_chan_closer = if (reading.readsChannel()) blk: {
        var ct: Tags = .{ .reading = reading, .opened = true };
        break :blk tool_reading.firstOutsideCalls(joined.items, 0, true, &ct, .channel_close) != null;
    } else false;
    if (style_think and has_think_closer and reading.readsChannel() and !has_chan_closer) {
        style_think = false;
    } else if (!style_think and has_chan_closer and !has_think_closer) {
        style_think = true;
    }
    const need_escape_closer = (style_think and has_think_closer) or (!style_think and has_chan_closer);

    const use_bracket_wrap = style_think and reading != .text and
        (std.mem.indexOf(u8, text, comptime Reading.token.lead() ++ reply_tags.bracket_open) != null or
            std.mem.indexOf(u8, text, comptime Reading.token.lead() ++ reply_tags.bracket_close) != null) and
        std.mem.indexOf(u8, text, reading.open()) == null and
        std.mem.indexOf(u8, text, reading.close()) == null;
    const wrap_open = if (style_think) (if (use_bracket_wrap) comptime Reading.token.lead() ++ reply_tags.bracket_open else reading.open()) else "<|channel>thought";
    const wrap_close = if (style_think) (if (use_bracket_wrap) comptime Reading.token.lead() ++ reply_tags.bracket_close else reading.close()) else "<channel|>";

    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    try out.appendSlice(allocator, wrap_open);
    if (cross_boundary) try out.appendSlice(allocator, Reading.token.lead());
    try out.append(allocator, '\n');
    if (need_escape_closer) {
        // Inner closer matches are broken with `tag_lead` (which `withoutLead` strips at every output surface) so
        // `splitThinkBlock` reads past them. In non-text readings both `</think>` and `[/THINK]` tokens close thoughts,
        // so escape both when `use_bracket_wrap` is false (or true).
        const needle = wrap_close;
        const alt_needle: ?[]const u8 = if (style_think and reading != .text)
            (if (use_bracket_wrap) reading.close() else comptime Reading.token.lead() ++ reply_tags.bracket_close)
        else
            null;
        const split_at: usize = if (style_think) reading.lead().len + 2 else 1;
        var from: usize = 0;
        while (true) {
            const p1 = std.mem.indexOfPos(u8, joined.items, from, needle);
            const p2 = if (alt_needle) |an| std.mem.indexOfPos(u8, joined.items, from, an) else null;
            const hit: struct { at: usize, n: []const u8 } = if (p1) |a|
                (if (p2) |b| (if (a <= b) .{ .at = a, .n = needle } else .{ .at = b, .n = alt_needle.? }) else .{ .at = a, .n = needle })
            else if (p2) |b|
                .{ .at = b, .n = alt_needle.? }
            else
                break;
            try out.appendSlice(allocator, joined.items[from .. hit.at + split_at]);
            try out.appendSlice(allocator, Reading.token.lead());
            try out.appendSlice(allocator, hit.n[split_at..]);
            from = hit.at + hit.n.len;
        }
        try out.appendSlice(allocator, joined.items[from..]);
    } else {
        try out.appendSlice(allocator, joined.items);
    }
    try out.appendSlice(allocator, wrap_close);
    try out.append(allocator, '\n');
    var first = true;
    var part_from: usize = 0;
    for (part_ends.items) |part_to| {
        defer part_from = part_to;
        const kept = trimSpans(text, spans.items[part_from..part_to]);
        if (kept.len == 0) continue;
        if (!first) try out.appendSlice(allocator, content_join);
        for (kept) |k| {
            if (k.from == k.to) continue;
            try out.appendSlice(allocator, text[k.from..k.to]);
        }
        first = false;
    }
    return try out.toOwnedSlice(allocator);
}

/// Streaming-only: true when the buffer TAIL is a partial prefix of a think
/// opener (`<think>` / `<|channel>thought`). The buffered-stream flush must
/// hold these bytes back until the tag completes or diverges — flushing them
/// leaks tag fragments as visible content (a pi session showed prose ending
/// in a glued "thought" because `<|channel>` flushed before "thought"
/// arrived and completed the opener).
/// Can a thought that begins with `buf` still grow into an opener the streaming gates strip?
/// Every opener starts with `<`, so any other first byte is decided at once instead of waiting
/// for the gates' 7 bytes.
pub fn thinkOpenerPossible(reading: Reading, buf: []const u8) bool {
    const rest = std.mem.trimStart(u8, buf, " \n");
    const lead = reading.lead();
    if (lead.len == 0) return rest.len == 0 or rest[0] == '<';
    return rest.len == 0 or std.mem.startsWith(u8, rest, lead) or std.mem.startsWith(u8, lead, rest);
}

const partial_think_open_last_byte: [256]bool = blk: {
    var lut: [256]bool = @splat(false);
    for ([_][]const u8{ "<|channel>thought", "<think>" }) |tag| {
        for (tag[0 .. tag.len - 1]) |b| lut[b] = true;
    }
    break :blk lut;
};

pub fn endsWithPartialThinkOpen(reading: Reading, buf: []const u8) bool {
    // Token readings emit think openers as one special token and never open Gemma channels.
    if (reading != .text) return false;
    if (buf.len == 0 or !partial_think_open_last_byte[buf[buf.len - 1]]) return false;
    const win_start = buf.len -| ("<|channel>thought".len - 1);
    const rel = std.mem.lastIndexOfScalar(u8, buf[win_start..], '<') orelse return false;
    const tail = buf[win_start + rel ..];
    if (tail.len == 1) return true;
    return switch (tail[1]) {
        '|' => tail.len < "<|channel>thought".len and std.mem.startsWith(u8, "<|channel>thought", tail),
        't' => tail.len < "<think>".len and std.mem.startsWith(u8, "<think>", tail),
        else => false,
    };
}

/// Streaming-only: should the chat-completion SSE path defer flushing
/// because `buf` is on track to become a tool call?
///
/// True when:
///   * `buf` contains `<tool` followed by a valid tag terminator
///     (`>`, ` `, `\t`, `\n`, `_`) somewhere — that's any of the
///     accepted families: `<tool>`, `<tool …>`, `<tool_call…>`, `<tool_calls…>`,
///     `<tool_request…>`, `<tool_requests…>` (mirrors `parseToolCalls`).
///   * A bare Hermes `<function=` opener (or truncated `<function` that may still
///     grow into `<function=` or `<function_calls>`). `<functional`, `<function>`
///     and `<function foo>` keep flowing.
///   * `buf[0] == '{'` and `buf` contains `"name"` (raw JSON tool-call shape).
///   * `buf` ends with a partial prefix that could grow into one of the above
///     in the next token (`<`, `<t`, `<to`, `<too`, `<tool`, `<f`…`<function`,
///     DSML prefixes, or `<invoke`).
///
/// Conservatively false on `<toolkit>`, `<toolbar>`, etc. — anything where
/// the char after `<tool` isn't a valid tag terminator. That keeps prose
/// that happens to mention HTML-ish tags flowing through normally.
pub fn streamShouldBufferForTools(reading: Reading, buf: []const u8) bool {
    var scan: ToolHoldScan = .{ .reading = reading };
    return streamShouldBufferForToolsScan(buf, &scan);
}

const tool_or_invoke_tail_last_byte: [256]bool = blk: {
    var lut: [256]bool = @splat(false);
    lut['<'] = true;
    for ("<tool"[1..]) |b| lut[b] = true;
    for (FUNCTION_CALLS_TAG[1 .. FUNCTION_CALLS_TAG.len - 1]) |b| lut[b] = true;
    for (BARE_INVOKE.invoke[1 .. BARE_INVOKE.invoke.len - 1]) |b| lut[b] = true;
    for (tool_syntax.ATEM_CALLS_OPEN[1 .. tool_syntax.ATEM_CALLS_OPEN.len - 1]) |b| lut[b] = true;
    for (tool_syntax.ATEM_INVOKE.invoke[1 .. tool_syntax.ATEM_INVOKE.invoke.len - 1]) |b| lut[b] = true;
    for ("<｜DSML｜"[1 .. "<｜DSML｜".len - 1]) |b| lut[b] = true;
    for ("</｜DSML｜"[1 .. "</｜DSML｜".len - 1]) |b| lut[b] = true;
    break :blk lut;
};

/// Single-lookup trailing partial prefix check combining tool and invoke openers (`<tool`, `<function` /
/// `<function_calls>`, `<invoke`, `<atem:function_calls>`, `<atem:invoke`, `<｜DSML｜`, `</｜DSML｜`).
fn toolOrInvokeTailHolds(buf: []const u8) bool {
    if (buf.len == 0 or !tool_or_invoke_tail_last_byte[buf[buf.len - 1]]) return false;
    const win_start = buf.len -| (tool_syntax.ATEM_CALLS_OPEN.len - 1);
    const rel = std.mem.lastIndexOfScalar(u8, buf[win_start..], '<') orelse return false;
    const tail = buf[win_start + rel ..];
    if (tail.len == 1) return true;
    return switch (tail[1]) {
        't' => tail.len <= "<tool".len and std.mem.startsWith(u8, "<tool", tail),
        // `"<function"` is a strict prefix of `FUNCTION_CALLS_TAG`, so one check covers both ladders.
        'f' => tail.len < FUNCTION_CALLS_TAG.len and std.mem.startsWith(u8, FUNCTION_CALLS_TAG, tail),
        'i' => tail.len < BARE_INVOKE.invoke.len and std.mem.startsWith(u8, BARE_INVOKE.invoke, tail),
        'a' => (tail.len < tool_syntax.ATEM_CALLS_OPEN.len and std.mem.startsWith(u8, tool_syntax.ATEM_CALLS_OPEN, tail)) or
            (tail.len < tool_syntax.ATEM_INVOKE.invoke.len and std.mem.startsWith(u8, tool_syntax.ATEM_INVOKE.invoke, tail)),
        0xef => tail.len < "<｜DSML｜".len and std.mem.startsWith(u8, "<｜DSML｜", tail),
        '/' => tail.len < "</｜DSML｜".len and std.mem.startsWith(u8, "</｜DSML｜", tail),
        else => false,
    };
}

const marked_bracket_call = Reading.call_token.lead() ++ tool_syntax.MISTRAL_CALL_OPEN;

fn bracketCallMarker(reading: Reading) []const u8 {
    return if (reading == .call_token) marked_bracket_call else tool_syntax.MISTRAL_CALL_OPEN;
}

/// `streamShouldBufferForTools` kept over a growing buffer, so a token costs its own bytes plus a marker's
/// overlap, not the whole reply. A marker is judged from bytes that cannot change, so its verdict latches
/// (`held`); only an opener still arriving (`pending`) is judged again. Reset wherever the buffer is cleared.
pub const ToolHoldScan = struct {
    /// Which `<tool_call` opens a call: in `.call_token` only the model's token, behind its lead.
    reading: Reading,
    checked: usize = 0,
    held: bool = false,
    pending: bool = false,
    tool_from: usize = 0,
    func_from: usize = 0,
    invoke_from: usize = 0,
    /// End offset of the latest closed think/channel block seen so far; a rejected `{` before this
    /// point lived inside a thought and must not blind `bare_json` to a call after `</think>`.
    thought_end: usize = 0,
    /// The first `{` of the text, where a bare JSON call starts, and how far it was looked for.
    brace: ?usize = null,
    brace_scan: usize = 0,
    bare_json: tool_reading.BareJsonCandidate = .{},
    /// Bytes the last call searched; test-visible.
    last_scan_span: usize = 0,

    const needles = [_][]const u8{ "<｜DSML｜", "</｜DSML｜", FUNCTION_CALLS_TAG, tool_syntax.ATEM_CALLS_OPEN, tool_syntax.ATEM_INVOKE.invoke };
    const overlap = blk: {
        var longest: usize = "\"name\"".len;
        for (needles ++ [_][]const u8{ marked_bracket_call, "<tool", "<function", BARE_INVOKE.invoke, Reading.token.close(), "<channel|>" }) |n| longest = @max(longest, n.len);
        break :blk longest - 1;
    };

    fn nextThoughtCloseEnd(reading: Reading, buf: []const u8, from: usize) ?usize {
        if (from >= buf.len) return null;
        var best: ?usize = null;
        const close = reading.close();
        if (std.mem.indexOfPos(u8, buf, from, close)) |p| {
            best = p + close.len;
        }
        if (reading != .text) {
            const b_close = comptime Reading.token.lead() ++ reply_tags.bracket_close;
            if (std.mem.indexOfPos(u8, buf, from, b_close)) |p| {
                const end = p + b_close.len;
                if (best == null or end < best.?) best = end;
            }
        }
        if (reading.readsChannel()) {
            if (std.mem.indexOfPos(u8, buf, from, "<channel|>")) |p| {
                const end = p + "<channel|>".len;
                if (best == null or end < best.?) best = end;
            }
        }
        return best;
    }

    fn bareJsonCall(self: *ToolHoldScan, buf: []const u8) bool {
        if (self.brace == null) {
            self.brace = std.mem.indexOfScalarPos(u8, buf, self.brace_scan, '{');
            self.brace_scan = buf.len;
        }
        switch (self.bare_json.advance(buf, self.brace)) {
            .call => return true,
            .wait => self.pending = true,
            .none => {},
        }
        return false;
    }

    fn advance(self: *ToolHoldScan, buf: []const u8) void {
        self.pending = false;
        if (self.held) return;
        const from = self.checked -| overlap;
        self.last_scan_span = buf.len - from;
        const win = buf[from..];
        if (self.bareJsonCall(buf)) return self.latch();
        var close_scan = @max(self.thought_end, from);
        while (nextThoughtCloseEnd(self.reading, buf, close_scan)) |close_end| {
            close_scan = close_end;
            if (close_end > self.thought_end) {
                self.thought_end = close_end;
                if (self.brace == null or self.brace.? < close_end) {
                    self.brace = null;
                    self.brace_scan = close_end;
                    self.bare_json.reset();
                    self.pending = false;
                    if (self.bareJsonCall(buf)) return self.latch();
                }
            }
        }
        for (needles) |n| if (std.mem.indexOf(u8, win, n) != null) return self.latch();

        const marker = bracketCallMarker(self.reading);
        if (std.mem.indexOf(u8, win, marker) != null) return self.latch();
        const suffix = win[win.len -| (marker.len - 1)..];
        if (std.mem.lastIndexOfScalar(u8, suffix, marker[0])) |i| {
            if (std.mem.startsWith(u8, marker, suffix[i..])) self.pending = true;
        }

        var scan = @max(self.tool_from, from);
        while (std.mem.indexOfPos(u8, buf, scan, "<tool")) |p| {
            const after = p + "<tool".len;
            if (after >= buf.len) {
                self.pending = true;
                break;
            }
            const call_tag = "<tool_call";
            const rest = buf[p..];
            if (self.reading == .call_token and rest.len < call_tag.len and std.mem.startsWith(u8, call_tag, rest)) {
                // Plain pieces still spelling `<tool_call`: text once whole, so only this token waits.
                self.pending = true;
                break;
            }
            if (!spelledTokenOpener(self.reading, buf, p)) switch (buf[after]) {
                '>', ' ', '\t', '\n', '_' => return self.latch(),
                else => {},
            };
            scan = after;
            self.tool_from = after;
        }

        scan = @max(self.func_from, from);
        while (std.mem.indexOfPos(u8, buf, scan, "<function")) |p| {
            const after = p + "<function".len;
            if (after >= buf.len) {
                self.pending = true;
                break;
            }
            if (buf[after] == '=') return self.latch();
            scan = after;
            self.func_from = after;
        }

        scan = @max(self.invoke_from, from);
        while (std.mem.indexOfPos(u8, buf, scan, BARE_INVOKE.invoke)) |p| {
            const after = p + BARE_INVOKE.invoke.len;
            if (after >= buf.len) {
                self.pending = true;
                break;
            }
            if (std.ascii.isWhitespace(buf[after])) return self.latch();
            scan = after;
            self.invoke_from = after;
        }
        self.checked = buf.len;
    }

    fn latch(self: *ToolHoldScan) void {
        self.held = true;
    }

    pub fn reset(self: *ToolHoldScan) void {
        self.* = .{ .reading = self.reading };
    }
};

/// Whether a tools stream holds `buf`, kept over the growing buffer (`ToolHoldScan`); the same verdict at every prefix
/// as a scan that starts on it.
pub fn streamShouldBufferForToolsScan(buf: []const u8, scan: *ToolHoldScan) bool {
    if (buf.len < scan.checked) scan.reset();
    scan.advance(buf);
    return scan.held or scan.pending or toolOrInvokeTailHolds(buf);
}

/// Streaming-only: what should a tools-enabled SSE path do with the buffered
/// text so far, with respect to thinking? Shared by the chat-completions and
/// Anthropic /v1/messages stream handlers — the two paths drifted apart once
/// already: /v1/messages only recognized think OPENERS present in the output,
/// so Qwen-family template-opened thinking (opener injected into the PROMPT)
/// streamed as visible text and a raw `</think>` leaked into Claude Code
/// transcripts (2026-06-10 live).
///
///   .hold_thinking — inside an unclosed think block; buffer, emit nothing
///   .split_think   — close tag arrived; splitThinkBlock once, emit
///                    reasoning + visible remainder, clear the buffer, and
///                    set think_closed for the rest of the turn
///   .flush_text    — plain visible prose; stream it
///
/// `think_closed` releases the enable_thinking hold after the one split —
/// without it the visible answer sits in the buffer until end-of-stream and
/// gets misfiled as reasoning (the pi hidden-answer bug).
pub const StreamThinkGate = enum { flush_text, hold_thinking, split_think };

/// The gate WITHOUT a prompt-opened think block — every family whose template
/// gates its `<think>` on `enable_thinking` renders the closed `<think></think>`
/// signature (or no tag at all) when thinking is off, so the flag is false for
/// them and this stays their exact behavior.
pub fn streamThinkGate(reading: Reading, buf: []const u8, enable_thinking: bool, think_closed: bool) StreamThinkGate {
    return streamThinkGate2(reading, buf, enable_thinking, think_closed, false);
}

/// `prompt_opened_think`: the rendered generation prompt ended with an OPEN
/// think tag (`server.promptOpensThink`). That is a fact about the prompt
/// BYTES, not about our request flag — LFM2.5's template pre-opens `<think>`
/// unconditionally, so with thinking off the model's reasoning arrives as
/// tag-free prose and the 3-arg gate flushed the whole chain-of-thought as the
/// visible answer (live 2026-08-04). It can only ever ADD a hold: when
/// thinking is on `enable_thinking` already held, and once `think_closed` the
/// term is dropped so the answer after the block still flushes.
/// Memoized marker scan for the streaming think gate, owned BESIDE the stream
/// buffer and reset with it.
///
/// Without it `streamThinkGate2` re-scans the whole accumulated buffer on every
/// token for as long as thinking markup is present and no close has arrived —
/// O(buffer) per token, O(n²) over a reasoning block. Measured on a hermetic
/// 4000-token stream growing to 113 KB: 47.99 µs/token with no close in the
/// buffer (every scan runs to the end), 16.98 µs/token with a close near the
/// front (the close scan stops early). ~0.3% of a 15 ms/token model, ~1% at
/// 5 ms/token, and it GROWS with the thought.
///
/// Exactness rests on one property of the marker grammar: every recognized
/// marker contains exactly ONE `<`, at its start. A marker straddling the scanned/unscanned boundary must therefore
/// begin at the LAST `<` in the buffer — and if that `<` cannot still grow into
/// a marker, nothing straddles the boundary at all. So the resume point is
/// exact and bounded, with no overlap constant to get wrong.
pub const ThinkScan = struct {
    reading: Reading,
    /// Bytes already examined. Never trusted when the buffer is SHORTER than
    /// this (the loop reset the buffer without resetting the scan).
    checked_upto: usize = 0,
    /// Index of the last `<` seen, or null. The only position a marker can
    /// straddle the boundary from.
    last_lt: ?usize = null,
    /// First `<|channel>thought` opener in the buffer (`.text` reading only).
    channel_open: ?usize = null,
    /// First `<think>` opener outside calls in the buffer.
    open: ?TagAt = null,
    saw_channel_close: bool = false,
    /// A call opener's start anywhere in the buffer. This is what makes a found close
    /// UNSTABLE and therefore un-latchable: `tool_reading.outsideCalls` reclassifies a
    /// close as a call's value once the call's closer arrives AFTER it, so a close that
    /// was real at token N is payload at token N+k. With no call opener the close is
    /// stable and latching is exact.
    saw_tool_marker: bool = false,
    /// Latest `<function` / `<invoke` opener whose 256B `name=` window is still active, or null.
    /// Avoids a 256B 6-pass lookback on every token when no attribute opener is nearby.
    last_attr_opener: ?usize = null,
    /// Whether an initial thought may close from byte 0 (`(enable_thinking or prompt_opened_think) and !think_closed`).
    /// When false, only a closer after an opener in the buffer closes a thought, so stray closers in prose never latch.
    initial_thought: bool = false,
    /// The buffer starts inside a thought the prompt opened (`Tags.opened`); the same from one `reset` to the next.
    opened: bool = false,
    /// First real close tag, once found and stable.
    close: ?TagAt = null,
    /// The last line leaves a backtick open that no closing run has paired, with a think tag after it: that tag's verdict
    /// waits for the line's end or the closing run, so no tag is looked for and the gate holds. `floor` is where the
    /// tags the wait left unjudged start.
    unresolved: bool = false,
    floor: ?usize = null,
    span: CodeSpan = .{},
    tag_in_span: bool = false,
    tag_scan: usize = 0,
    span_open: ?usize = null,
    /// Memoized state for trailing unclosed opener after a close (`lastUnclosedThinkOpen` equivalent).
    trailing_scan_from: usize = 0,
    trailing_open: ?ThinkOpen = null,
    has_trailing_unclosed: bool = false,
    /// Bytes examined by the last call, INCLUDING the exact full re-scan the
    /// tool-markup case falls back to. Test-visible: the invariant is that this
    /// stays FLAT as the buffer grows for traffic with no tool markup — which
    /// is the arm the 47.99 µs/token bench measured.
    last_scan_span: usize = 0,

    /// Longest plain substring needle minus one — the overlap a windowed
    /// substring search needs so a needle split across two arrivals is caught.
    /// `<|channel>thought` is the longest at 17.
    const substr_overlap: usize = 16;

    pub fn reset(self: *ThinkScan) void {
        self.* = .{ .reading = self.reading };
    }

    /// Reads the bytes since the last scan into the buffer's last-line span, and whether a think tag stands after its
    /// still unpaired opening backtick.
    fn followSpan(self: *ThinkScan, buf: []const u8) void {
        if (self.reading != .text) return;
        self.span.feed(buf[self.checked_upto..]);
        const open = self.span.open;
        if (open != self.span_open) {
            self.span_open = open;
            self.tag_in_span = false;
            self.tag_scan = open orelse 0;
        }
        if (open) |o| {
            if (!self.tag_in_span) {
                const win = buf[@max(o, self.tag_scan -| 7)..];
                self.tag_in_span = std.mem.indexOf(u8, win, BARE_THINK_OPENER) != null or std.mem.indexOf(u8, win, BARE_THINK_CLOSER) != null;
                self.tag_scan = buf.len;
            }
            if (self.tag_in_span) self.floor = if (self.floor) |f| @min(f, o) else o;
        }
        self.unresolved = open != null and self.tag_in_span;
    }

    /// Where the next scan must start so no marker spanning the boundary is
    /// missed: the last `<` if it can still grow into a tag (see the type's
    /// doc comment for why no earlier `<` can), and far enough back for the
    /// plain substring needles either way.
    fn resumeFrom(self: *const ThinkScan, buf: []const u8) usize {
        const upto = @min(self.checked_upto, buf.len);
        const substr_from = upto -| substr_overlap;
        if (self.reading != .text) return substr_from;
        const lt = self.last_lt orelse return substr_from;
        if (lt >= upto) return substr_from;
        const tail = buf[lt..upto];
        const growing = isPartialTag(tail, "<think>") or
            isPartialTag(tail, "</think>") or
            (tail.len < "<|channel>thought".len and std.mem.startsWith(u8, "<|channel>thought", tail)) or
            (tail.len < "<channel|>".len and std.mem.startsWith(u8, "<channel|>", tail));
        return if (growing) @min(lt, substr_from) else substr_from;
    }

    fn advance(self: *ThinkScan, buf: []const u8) void {
        if (buf.len < self.checked_upto) {
            const opened = self.opened;
            const initial = self.initial_thought;
            self.reset(); // buffer was cleared under us
            self.opened = opened;
            self.initial_thought = initial;
        }
        if (buf.len == self.checked_upto and self.checked_upto != 0) {
            self.last_scan_span = 0;
        } else {
            const from = self.resumeFrom(buf);
            self.last_scan_span = buf.len - from;
            const win = buf[from..];
            if (self.reading == .text) if (std.mem.lastIndexOfScalar(u8, win, '<')) |rel| {
                self.last_lt = from + rel;
            };
            if (self.reading.readsChannel()) {
                if (self.channel_open == null) if (std.mem.indexOf(u8, win, "<|channel>thought")) |rel| {
                    self.channel_open = from + rel;
                };
                const ch_close_floor: ?usize = if (self.initial_thought) 0 else if (self.channel_open) |co| co + "<|channel>thought".len else null;
                if (ch_close_floor) |cf| if (!self.saw_channel_close) {
                    const ch_from = @max(from, cf);
                    if (ch_from < buf.len and std.mem.indexOf(u8, buf[ch_from..], "<channel|>") != null)
                        self.saw_channel_close = true;
                };
            }
            // Scan only `buf[from..]` (16B overlap) plus any active `last_attr_opener` 256B `name=` window.
            if (!self.saw_tool_marker) self.scanCallMarkers(buf, from);
            self.followSpan(buf);
            // The open scan takes the FULL buffer with a start offset: it
            // consults nothing before the match, but a windowed slice would
            // shift the reported position. Monotone — a complete opener stays
            // one — so latching is exact.
            if (!self.unresolved) {
                const tags_from = if (self.floor) |f| @min(from, f) else from;
                self.floor = null;
                if (self.open == null) self.open = indexOfThinkOpenTag(self.reading, buf, tags_from);
                const close_floor: ?usize = if (self.initial_thought) 0 else if (self.open) |o| o.pos + o.len else null;
                if (close_floor) |cf| if (self.close == null and !self.saw_tool_marker) {
                    self.close = tool_reading.outsideCalls(self.reading, self.opened, buf, @max(tags_from, cf), .think_close);
                };
                if (!self.saw_tool_marker) self.updateTrailingUnclosed(buf, tags_from);
            }
            self.checked_upto = buf.len;
        }
        if (self.saw_tool_marker and !self.unresolved) {
            // Exact, and only here: the payload classification looks FORWARD
            // past the close for a `</tool_call`, so it must be recomputed on
            // the whole buffer. The caller latches `think_closed` right after a
            // split, so this runs for a handful of tokens, not a whole block.
            const close_floor: ?usize = if (self.initial_thought) 0 else if (self.open) |o| o.pos + o.len else null;
            self.close = if (close_floor) |cf| tool_reading.outsideCalls(self.reading, self.opened, buf, cf, .think_close) else null;
            self.has_trailing_unclosed = lastUnclosedThinkOpen(self.reading, buf) != null;
            self.last_scan_span = buf.len;
        }
    }

    fn updateTrailingUnclosed(self: *ThinkScan, buf: []const u8, tags_from: usize) void {
        var tags: Tags = .{ .reading = self.reading };
        while (true) {
            if (self.trailing_open == null) {
                const open_from = @max(self.trailing_scan_from, tags_from);
                self.trailing_open = nextThinkOpenIn(&tags, buf, open_from);
            }
            const o = self.trailing_open orelse {
                self.has_trailing_unclosed = false;
                return;
            };
            const close_from = @max(o.after, tags_from);
            const close = tool_reading.firstOutsideCalls(buf, close_from, true, &tags, if (o.is_think_style) .think_close else .channel_close);
            if (close) |c| {
                self.trailing_scan_from = c.pos + c.len;
                self.trailing_open = null;
                continue;
            }
            self.has_trailing_unclosed = true;
            return;
        }
    }
    /// Single-pass call-marker check over `buf[start..]` plus any active `last_attr_opener` 256B window.
    /// Enforces `<tool` follow-byte validation (`>`, ` `, `\t`, `\n`, `_`) so prose `<toolkit>`/`<toolbar>` never
    /// false-latches `saw_tool_marker` into O(N^2) rescans.
    fn scanCallMarkers(self: *ThinkScan, buf: []const u8, start: usize) void {
        if (std.mem.indexOf(u8, buf[start..], bracketCallMarker(self.reading)) != null) {
            self.saw_tool_marker = true;
            return;
        }
        if (self.last_attr_opener) |op| {
            const win_end = @min(buf.len, op + 256);
            const scan_start = @max(op, self.checked_upto -| 4);
            if (scan_start < win_end and std.mem.indexOf(u8, buf[scan_start..win_end], "name=") != null) {
                self.saw_tool_marker = true;
                return;
            }
            if (buf.len >= op + 256) self.last_attr_opener = null;
        }
        var pos = start;
        while (std.mem.indexOfScalarPos(u8, buf, pos, '<')) |p| {
            pos = p + 1;
            const rest = buf[p..];
            if (rest.len < 2) break;
            switch (rest[1]) {
                't' => {
                    if (std.mem.startsWith(u8, rest, "<tool")) {
                        const after = p + "<tool".len;
                        // Truncated tail `<tool` waits for the next token's follow byte (covered by 16B overlap)
                        // rather than permanently latching `saw_tool_marker`.
                        if (after < buf.len) {
                            const valid_follow = switch (buf[after]) {
                                '>', ' ', '\t', '\n', '_' => true,
                                else => false,
                            };
                            if (valid_follow and !spelledTokenOpenerOrPrefix(self.reading, buf, p)) {
                                self.saw_tool_marker = true;
                                return;
                            }
                        }
                    }
                },
                '|' => {
                    if (std.mem.startsWith(u8, rest, "<|tool")) {
                        self.saw_tool_marker = true;
                        return;
                    }
                },
                0xef => {
                    if (std.mem.startsWith(u8, rest, "<｜DSML")) {
                        self.saw_tool_marker = true;
                        return;
                    }
                },
                'f' => {
                    if (std.mem.startsWith(u8, rest, "<function")) {
                        const after = p + "<function".len;
                        if (after < buf.len and buf[after] == '=') {
                            self.saw_tool_marker = true;
                            return;
                        }
                        const win_end = @min(buf.len, p + 256);
                        if (std.mem.indexOf(u8, buf[p..win_end], "name=") != null) {
                            self.saw_tool_marker = true;
                            return;
                        }
                        if (buf.len < p + 256) self.last_attr_opener = p;
                    }
                },
                'i' => {
                    if (std.mem.startsWith(u8, rest, "<invoke")) {
                        const win_end = @min(buf.len, p + 256);
                        if (std.mem.indexOf(u8, buf[p..win_end], "name=") != null) {
                            self.saw_tool_marker = true;
                            return;
                        }
                        if (buf.len < p + 256) self.last_attr_opener = p;
                    }
                },
                else => {},
            }
        }
    }
};

/// Whether the `<tool` at `p` is a token opener (`<tool_call…`) that plain pieces spell: text in the `.call_token`
/// reading, where the opener is structure only behind its lead.
fn spelledTokenOpener(reading: Reading, text: []const u8, p: usize) bool {
    if (reading != .call_token or !std.mem.startsWith(u8, text[p..], "<tool_call")) return false;
    return leadLenBefore(text, p) == 0;
}

/// Whether the `<tool` at `p` in `buf` is a spelled `<tool_call…` (or a strict prefix still arriving at the buffer tail)
/// without a leading structural token marker: text in `.call_token`, never latching `saw_tool_marker`.
fn spelledTokenOpenerOrPrefix(reading: Reading, buf: []const u8, p: usize) bool {
    if (reading != .call_token or leadLenBefore(buf, p) != 0) return false;
    const rest = buf[p..];
    return std.mem.startsWith(u8, rest, "<tool_call") or std.mem.startsWith(u8, "<tool_call", rest);
}

/// The settled reasoning of a thought still open on a tools stream, or null when it must wait for
/// its close: only a thought that starts the undelivered buffer (prompt-opened, or its opener first)
/// splits to the same prefix while open as once closed, so its deltas add up to the closed thought.
pub fn heldThoughtSoFar(reading: Reading, buf: []const u8, opens_think: bool, think_closed: bool) ?[]const u8 {
    const prompt_opened = opens_think and !think_closed;
    if (!prompt_opened and thinkOpenLenAt(reading, buf) == null) return null;
    const reasoning = splitThinkBlock(reading, buf, true, prompt_opened).reasoning_content orelse return null;
    return settledReasoning(reading, reasoning);
}

/// `heldThoughtSoFar` kept over the growing undelivered text: the close scan is a `ThinkScan`, and the
/// leaked-markup cut is judged once per byte. Reset whenever the undelivered text starts anew.
pub const ThoughtScan = struct {
    think: ThinkScan,
    /// Offset in the undelivered text of the thought body the fields below describe.
    body_at: usize = 0,
    checked: usize = 0,
    mini_from: usize = 0,
    mini_evidence: bool = false,
    mini_cut: ?usize = null,
    /// Bytes the last call searched; test-visible.
    last_scan_span: usize = 0,

    const overlap = @max("<function".len, "</function>".len) - 1;

    pub fn reset(self: *ThoughtScan) void {
        self.* = .{ .think = .{ .reading = self.think.reading } };
    }

    fn advance(self: *ThoughtScan, body: []const u8, body_at: usize) void {
        if (body_at != self.body_at or body.len < self.checked) {
            const think = self.think;
            self.* = .{ .think = think, .body_at = body_at };
        }
        const from = self.checked -| overlap;
        self.last_scan_span = self.think.last_scan_span + body.len - from;
        const win = body[from..];
        if (!self.mini_evidence)
            self.mini_evidence = std.mem.indexOf(u8, win, "<param") != null or std.mem.indexOf(u8, win, "</function>") != null;
        var scan = @max(self.mini_from, from);
        // The caller's tool gate was clear, so no opener is cut short and every `<function ` has its `>`.
        while (self.mini_cut == null) {
            const p = std.mem.indexOfPos(u8, body, scan, "<function") orelse break;
            const after = p + "<function".len;
            if (after >= body.len) break;
            if (!std.ascii.isWhitespace(body[after])) {
                scan = after;
                self.mini_from = after;
                continue;
            }
            const gt = std.mem.indexOfScalarPos(u8, body, after, '>') orelse break;
            if (std.mem.indexOf(u8, body[after..gt], "name=") != null) self.mini_cut = p;
            scan = gt;
            self.mini_from = gt;
        }
        self.checked = body.len;
    }
};

/// `heldThoughtSoFar` with the per-token rescan memoized; the same answer. `hold` is the scan that judged
/// the buffer `buf` ends: while it is clear, no other tool opener can cut the thought, so only the
/// MiniCPM5 attribute form is looked for.
pub fn heldThoughtSoFarScan(
    buf: []const u8,
    opens_think: bool,
    think_closed: bool,
    hold: *const ToolHoldScan,
    scan: *ThoughtScan,
) ?[]const u8 {
    const prompt_opened = opens_think and !think_closed;
    const reading = scan.think.reading;
    if (!prompt_opened and thinkOpenLenAt(reading, buf) == null) return null;
    if (scan.think.checked_upto > 0 and scan.think.initial_thought != prompt_opened) scan.think.reset();
    scan.think.initial_thought = prompt_opened;
    scan.think.opened = prompt_opened;
    scan.think.advance(buf);
    if (hold.held or hold.pending or scan.think.saw_channel_close or scan.think.close != null or scan.think.unresolved)
        return heldThoughtSoFar(reading, buf, opens_think, think_closed);
    const body = openThoughtBody(reading, buf, prompt_opened).?;
    scan.advance(body, @intFromPtr(body.ptr) - @intFromPtr(buf.ptr));
    const cut = if (scan.mini_evidence) scan.mini_cut orelse body.len else body.len;
    const kept = if (cut == body.len) body else std.mem.trimEnd(u8, body[0..cut], "\n\r\t ");
    return if (kept.len > 0) settledReasoning(reading, kept) else null;
}

/// `streamThinkGate2` with the per-token rescan memoized. Byte-identical
/// verdicts — pinned prefix-by-prefix against the fresh gate over a corpus that
/// includes every marker family, a close buried in a tool argument, and a
/// suffix longer than the partial-scan's tail window.
pub fn streamThinkGateScan(
    buf: []const u8,
    enable_thinking: bool,
    think_closed: bool,
    prompt_opened_think: bool,
    scan: *ThinkScan,
) StreamThinkGate {
    _ = enable_thinking;
    const initial_thought = prompt_opened_think and !think_closed;
    if (scan.checked_upto > 0 and scan.initial_thought != initial_thought) scan.reset();
    scan.initial_thought = initial_thought;
    scan.opened = prompt_opened_think and !think_closed;
    scan.advance(buf);
    // A think tag that waits on a backtick's partner is neither prose to flush nor a close to split at.
    if (scan.unresolved) return .hold_thinking;
    const has_thinking = initial_thought or
        scan.channel_open != null or
        scan.open != null or
        (scan.reading.readsChannel() and std.mem.startsWith(u8, buf, "<|channel>") and buf.len < 18) or
        (scan.reading == .text and std.mem.startsWith(u8, buf, "<think") and buf.len < 7) or
        endsWithPartialThinkOpen(scan.reading, buf);
    if (!has_thinking) return .flush_text;
    if (!(scan.saw_channel_close or scan.close != null)) return .hold_thinking;
    // A buffer that re-opened a thought after an earlier close (or ends with a partial opener)
    // is still mid-thought; keep holding until it closes or EOS flushes the whole buffer.
    if (scan.has_trailing_unclosed or endsWithPartialThinkOpen(scan.reading, buf))
        return .hold_thinking;
    return .split_think;
}

/// The gate over a whole buffer: the stream's scan (`streamThinkGateScan`) run once to its end.
pub fn streamThinkGate2(reading: Reading, buf: []const u8, enable_thinking: bool, think_closed: bool, prompt_opened_think: bool) StreamThinkGate {
    var scan: ThinkScan = .{ .reading = reading };
    return streamThinkGateScan(buf, enable_thinking, think_closed, prompt_opened_think, &scan);
}

/// End-of-stream classification for a think buffer that never saw a close tag:
/// is it reasoning, or was it content all along?
///
/// The streaming loop starts `in_think_block` from `enable_thinking`, i.e. it
/// ASSUMES the model begins inside a think block whenever thinking was
/// requested. That holds only for templates that pre-inject the opener. Gemma 4
/// renders a bare `<|turn>model\n` and lets the MODEL decide, so a turn it
/// answers directly ("391") carries no think markup at all — and the whole
/// answer was flushed as `reasoning_content` with EMPTY content, while the
/// non-streaming path (`splitThinkBlock`, no opener + no close + not
/// template-opened ⇒ content) returned it correctly (live 2026-08-04).
///
/// So require POSITIVE evidence a block was open: the PROMPT opened one, or the
/// model emitted a literal opener. This is what makes the two paths agree.
pub fn streamTailIsReasoning(in_think_block: bool, prompt_opened_think: bool, saw_think_open: bool) bool {
    return in_think_block and (prompt_opened_think or saw_think_open);
}

/// The reasoning bytes not yet streamed, or null when there is nothing new.
///
/// The tools streaming path emits reasoning INCREMENTALLY (see the
/// `.hold_thinking` arm), so every later site that emits reasoning for the same
/// Streaming counterpart to the leading `trimStart(content, "\n ")` every
/// non-streaming split already applies.
///
/// The two surfaces disagreed on the BYTES of the same answer: LFM2.5's template
/// opens `<think>` unconditionally, so its first generated token is the newline
/// pair that follows the closer, and `splitThinkBlock` drops it while a stream
/// flushing tokens verbatim shipped it — `'One, two…'` non-streaming,
/// `'\n\nOne, two…'` streaming (live 2026-08-13). Any model whose first visible
/// token is whitespace is in this class, not just LFM2.5.
///
/// Leading whitespace is the ONE thing a stream can still withhold: nothing
/// visible has been sent yet, so this is a suppression, never a retraction.
///
/// It cuts the leading whitespace of a chunk, inside a token too.
///
/// `content_started` must flip on the first NON-EMPTY emission, so a suppressed
/// whitespace token leaves the next one still eligible.
pub fn streamContentLead(chunk: []const u8, content_started: bool) []const u8 {
    return if (content_started) chunk else std.mem.trimStart(u8, chunk, "\n ");
}

/// turn must send only the remainder or the client sees the thought twice.
///
/// `already >= reasoning.len` returns null rather than underflowing: the split
/// can SHRINK when a tool marker appears mid-thought and `trimLeakedToolMarkup`
/// cuts the tail. An SSE delta cannot be retracted, so the honest behavior is to
/// send nothing further — never to resend from the top.
/// The part of a still-open thought's split a stream may ship. A closed thought
/// is delivered as `trim(thought, "\n ")` and `trimThoughtMarkup` / `trimLeakedToolMarkup`
/// trim `"\n\r\t "` before a call, so a trailing run of those bytes and a close tag still
/// arriving wait for what follows.
pub fn settledReasoning(reading: Reading, open: []const u8) []const u8 {
    return std.mem.trimEnd(u8, open[0 .. open.len - partialThinkCloseSuffixLen(reading, open)], "\n\r\t ");
}

pub const OpenThoughtFlush = struct { skip: usize, ship: usize };

/// How a stream flushes an open thought's raw bytes (everything since its last
/// delta) so the deltas add up to the closed thought's `trim(thought, "\n ")` and
/// `trimThoughtMarkup`: `skip` leading bytes drop before the first delta, `ship`
/// bytes go out, and the rest (a trailing `"\n\r\t "` run, a partial close tag, a
/// split code point) waits.
pub fn openThoughtFlush(reading: Reading, buf: []const u8, shipped: bool) OpenThoughtFlush {
    const skip = if (shipped) 0 else buf.len - std.mem.trimStart(u8, buf, "\n ").len;
    const whole = @max(buf.len - partialThinkCloseSuffixLen(reading, buf), skip);
    var end = skip + std.mem.trimEnd(u8, buf[skip..whole], "\n\r\t ").len;
    // An open code span stays in the buffer: `indexOfThinkCloseTag` reads its backtick to know a tag inside is quoted.
    end = @max(@min(end, spanSettledLen(buf[0..whole])), skip);
    while (end > skip and end < buf.len and (buf[end] & 0xC0) == 0x80) end -= 1;
    return .{ .skip = skip, .ship = end - skip };
}

/// The last delta of a thought whose remaining raw bytes are `body`.
pub fn closedThoughtDelta(body: []const u8, shipped: bool) []const u8 {
    return if (shipped) std.mem.trimEnd(u8, body, "\n ") else std.mem.trim(u8, body, "\n ");
}

/// The last delta of a thought the generation cut while still open, from the
/// bytes the stream still holds: an opener not yet consumed is structure, and a
/// thought that shipped nothing drops its leading "\n " as the split does.
pub fn cutThoughtDelta(reading: Reading, held: []const u8, opener_consumed: bool, shipped: bool) []const u8 {
    var body = held;
    if (!opener_consumed) {
        if (thinkOpenLenAt(reading, body)) |l| {
            body = body[l..];
        } else if (reading.readsChannel() and std.mem.startsWith(u8, body, "<|channel>thought")) {
            body = body["<|channel>thought".len..];
        }
    }
    return if (shipped) body else std.mem.trimStart(u8, body, "\n ");
}

pub fn unstreamedReasoning(reasoning: []const u8, already: usize) ?[]const u8 {
    if (already >= reasoning.len) return null;
    return reasoning[already..];
}

pub const BudgetedReasoning = abi.BudgetedReasoning;

pub fn reasoningWithinBudget(allocator: std.mem.Allocator, tok: *const Tokenizer, reasoning: []const u8, budget: i32) !BudgetedReasoning {
    if (budget < 0) return .{ .text = reasoning, .owned = false };
    const bare = try withoutLead(allocator, reasoning);
    const clean = bare orelse reasoning;
    const ids = tok.encode(allocator, clean) catch |err| {
        if (bare) |b| allocator.free(b);
        return err;
    };
    defer allocator.free(ids);
    const n: usize = @intCast(budget);
    if (ids.len <= n) {
        return if (bare) |b|
            .{ .text = b, .owned = true, .truncated = false, .total_tokens = ids.len }
        else
            .{ .text = reasoning, .owned = false, .truncated = false, .total_tokens = ids.len };
    }
    const cut = tok.decode(allocator, ids[0..n]) catch |err| {
        if (bare) |b| allocator.free(b);
        return err;
    };
    var whole = wholeCharsLen(cut);
    // Tekken's streaming UTF-8 decoder replaces a cut mid-codepoint with valid U+FFFD bytes,
    // which `wholeCharsLen` keeps; strip any trailing synthetic U+FFFD not present in `clean`.
    while (std.mem.endsWith(u8, cut[0..whole], "\u{fffd}") and !std.mem.startsWith(u8, clean, cut[0..whole])) {
        whole -= "\u{fffd}".len;
    }
    if (bare) |b| allocator.free(b);
    if (whole == cut.len) return .{ .text = cut, .owned = true, .truncated = true, .total_tokens = ids.len };
    defer allocator.free(cut);
    return .{ .text = try allocator.dupe(u8, cut[0..whole]), .owned = true, .truncated = true, .total_tokens = ids.len };
}

/// The length of `text` without a trailing character a token cut left half-written.
fn wholeCharsLen(text: []const u8) usize {
    var i = text.len;
    while (i > text.len -| 3) {
        i -= 1;
        if (text[i] & 0xC0 == 0x80) continue;
        const want = std.unicode.utf8ByteSequenceLength(text[i]) catch return text.len;
        return if (i + want > text.len) i else text.len;
    }
    return text.len;
}

/// Remainder of `reasoning` past the `already` bytes streamed (in raw `reasoning` coordinates), capped to `budget`.
/// When `budget >= 0`, `reasoningWithinBudget` drops structural tag leads, so `already` maps to its lead-free byte count.
pub fn unstreamedBudgetedReasoning(
    allocator: std.mem.Allocator,
    tok: ?*const Tokenizer,
    reasoning: []const u8,
    already: usize,
    budget: i32,
) !struct { capped: BudgetedReasoning, rest: ?[]const u8 } {
    if (budget < 0 or tok == null) {
        return .{
            .capped = .{ .text = reasoning, .owned = false },
            .rest = unstreamedReasoning(reasoning, already),
        };
    }
    const capped = try reasoningWithinBudget(allocator, tok.?, reasoning, budget);
    const offset = bareLen(reasoning[0..@min(already, reasoning.len)]);
    return .{ .capped = capped, .rest = unstreamedReasoning(capped.text, offset) };
}

/// Drives the memoized tool gate and held-thought split chunk by chunk over `raw` and fails at the first
/// chunk where either differs from the whole-buffer function. Chunks are 1..9 bytes, so markers split
/// across arrivals at every offset; `delivered` models text the stream already shipped (the thought scan
/// then covers only the undelivered rest, as the stream resets it).
pub fn expectIncrementalGatesAgree(raw: []const u8, seed: usize) !void {
    return expectIncrementalGatesAgreeWith(raw, seed, std.math.maxInt(usize));
}

pub fn expectIncrementalGatesAgreeWith(raw: []const u8, seed: usize, max_oracle_checks: usize) !void {
    const max_steps = 300;
    const delivered_cases = [_]usize{ 0, raw.len / 3 };
    const opens_cases = [_]bool{ false, true };
    for ([_]Reading{ .text, .call_token, .dsml }) |reading| {
        var hold: ToolHoldScan = .{ .reading = reading };
        var thoughts: [delivered_cases.len][opens_cases.len]ThoughtScan = undefined;
        var prev_thought_nonnull: [delivered_cases.len][opens_cases.len]bool = .{ .{ false, false }, .{ false, false } };
        for (&thoughts) |*row| for (row) |*th| {
            th.* = .{ .think = .{ .reading = reading } };
        };
        var prev_hold = false;
        var rng = std.Random.DefaultPrng.init(seed);
        const step_floor = raw.len / max_steps;
        const oracle_stride: usize = if (max_oracle_checks == std.math.maxInt(usize) or max_oracle_checks == 0)
            0
        else
            @max(1, raw.len / max_oracle_checks);
        var next_oracle_n: usize = oracle_stride;
        var n: usize = 0;
        while (n < raw.len) {
            n = @min(raw.len, n + @max(1 + rng.random().uintLessThan(usize, 9), step_floor));
            const buf = raw[0..n];
            const got_hold = streamShouldBufferForToolsScan(buf, &hold);
            const at_checkpoint = oracle_stride == 0 or n >= next_oracle_n or n == raw.len;
            if (at_checkpoint and oracle_stride > 0) {
                while (next_oracle_n <= n) next_oracle_n +|= oracle_stride;
            }
            const hold_changed = got_hold != prev_hold;
            prev_hold = got_hold;

            var want_hold: ?bool = null;
            if (at_checkpoint or hold_changed) {
                const wh = streamShouldBufferForTools(reading, buf);
                if (wh != got_hold) {
                    std.debug.print("tool gate [{s}] at {d} of \"{s}\": {} != {}\n", .{ @tagName(reading), n, raw[0..@min(raw.len, 300)], got_hold, wh });
                    return error.IncrementalGateDiverged;
                }
                want_hold = wh;
            }
            if (got_hold) continue;

            for (delivered_cases, 0..) |delivered, di| {
                if (n < delivered) continue;
                const undelivered = buf[delivered..];
                for (opens_cases, 0..) |opens_think, oi| {
                    const got = heldThoughtSoFarScan(undelivered, opens_think, false, &hold, &thoughts[di][oi]);
                    const nonnull = got != null;
                    const thought_changed = nonnull != prev_thought_nonnull[di][oi];
                    prev_thought_nonnull[di][oi] = nonnull;
                    if (at_checkpoint or hold_changed or thought_changed) {
                        if (want_hold == null) {
                            const wh = streamShouldBufferForTools(reading, buf);
                            if (wh != got_hold) {
                                std.debug.print("tool gate [{s}] at {d} of \"{s}\": {} != {}\n", .{ @tagName(reading), n, raw[0..@min(raw.len, 300)], got_hold, wh });
                                return error.IncrementalGateDiverged;
                            }
                            want_hold = wh;
                        }
                        const want = heldThoughtSoFar(reading, undelivered, opens_think, false);
                        const same = if (want) |w| got != null and std.mem.eql(u8, w, got.?) else got == null;
                        if (!same) {
                            std.debug.print("held thought [{s}] at {d} (delivered {d}, opens {}) of \"{s}\": {?s} != {?s}\n", .{ @tagName(reading), n, delivered, opens_think, raw[0..@min(raw.len, 300)], got, want });
                            return error.IncrementalGateDiverged;
                        }
                    }
                }
            }
        }
    }
}

const self_mod = @This();

pub const test_hooks = if (build_options.test_seams) struct {
    pub const indexOfThinkOpenTag = self_mod.indexOfThinkOpenTag;
    pub const toolOrInvokeTailHolds = self_mod.toolOrInvokeTailHolds;
    pub const invokeTailHolds = self_mod.invokeTailHolds;
} else struct {};
