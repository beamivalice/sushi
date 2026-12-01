const std = @import("std");
const testing = std.testing;
const chat = @import("chat.zig");
const tokenizer_mod = @import("tokenizer.zig");
const Tokenizer = tokenizer_mod.Tokenizer;
const tool_calls_mod = @import("tool_calls.zig");
const BARE_INVOKE = tool_calls_mod.BARE_INVOKE;
const tool_reading = @import("tool_reading.zig");
const ChatConfig = chat.ChatConfig;
const FUNCTION_CALLS_TAG = tool_calls_mod.FUNCTION_CALLS_TAG;
const Message = chat.Message;
const ToolCall = chat.ToolCall;
const miniCpm5AttrValue = tool_calls_mod.miniCpm5AttrValue;
const renderChatTemplate = chat.renderChatTemplate;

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

// ── Think tag matching ──

pub const TagAt = struct { pos: usize, len: usize };

/// Length of the complete tag `base>` at the START of `text` (base "<think" matches "<think>").
pub fn tagLenAt(text: []const u8, comptime base: []const u8) ?usize {
    if (text.len <= base.len or !std.mem.startsWith(u8, text, base) or text[base.len] != '>') return null;
    return base.len + 1;
}

/// `tagLenAt`, or the `base:opensource>` spelling Hy4-Flash gives a call's tags.
pub fn callTagLenAt(text: []const u8, comptime base: []const u8) ?usize {
    if (tagLenAt(text, base)) |n| return n;
    const spelled = ":opensource>";
    return if (text.len > base.len and std.mem.startsWith(u8, text, base) and std.mem.startsWith(u8, text[base.len..], spelled)) base.len + spelled.len else null;
}

/// True when `text` could still GROW into `full` with more streamed bytes
/// (strict prefix: "<th", "<think").
fn isPartialTag(text: []const u8, comptime full: []const u8) bool {
    return text.len > 0 and text.len < full.len and std.mem.startsWith(u8, full, text);
}

pub fn thinkOpenTagLenAt(text: []const u8) ?usize {
    return tagLenAt(text, "<think");
}

pub fn thinkCloseTagLenAt(text: []const u8) ?usize {
    return tagLenAt(text, "</think");
}

/// The last think closer that ends at or before `end` in a template's render, in the plain spelling or Hy4's
/// `</think:opensource>`: a render spells what the template writes, where generated text decodes to the plain tag.
pub fn lastRenderedCloseBefore(text: []const u8, end: usize) ?TagAt {
    var before = end;
    while (std.mem.lastIndexOf(u8, text[0..before], "</think")) |at| {
        if (callTagLenAt(text[at..], "</think")) |len| if (at + len <= end) return .{ .pos = at, .len = len };
        before = at;
    }
    return null;
}

/// The bytes a reply's text carries before a think tag the model wrote as its own special token
/// (`decodeReply`); a Unicode noncharacter, so a plain piece never spells it.
pub const tag_lead = "\u{fdd1}";

/// How a reply's text tells the model's structure from text that spells it: resolved once for a model from its
/// tokenizer (`readingOf`), and the one value every reading of a reply takes.
pub const Reading = enum {
    /// A tag is its text wherever it stands (`<think>`, Gemma's `<|channel>thought`, a call opener of any family): a
    /// tokenizer whose think tags are not both added tokens.
    text,
    /// A think tag is the model's special token, which the reply carries as `tag_lead` then the tag; the same bytes
    /// spelled by plain pieces are text, in a thought or in the answer. A call opener is still read as text.
    token,
    /// `.token`, and the call opener is the model's token too (`<tool_call>` on Qwen and GLM, Hy4's `:opensource`
    /// pair): a `<tool_call` opens a call only behind `tag_lead`, and plain pieces that spell one are text.
    call_token,
    /// `.token` on a model whose calls are DeepSeek's DSML: its opener is a plain `<` before the `｜DSML｜` token, so it
    /// is read as text, and inside a closed thought only a whole DSML call is markup.
    dsml,

    pub fn lead(self: Reading) []const u8 {
        return switch (self) {
            .text => "",
            .token, .call_token, .dsml => tag_lead,
        };
    }

    /// The opener as the reply's text spells it.
    pub fn open(self: Reading) []const u8 {
        return switch (self) {
            .text => "<think>",
            .token, .call_token, .dsml => tag_lead ++ "<think>",
        };
    }

    /// The closer as the reply's text spells it.
    pub fn close(self: Reading) []const u8 {
        return switch (self) {
            .text => "</think>",
            .token, .call_token, .dsml => tag_lead ++ "</think>",
        };
    }

    /// Whether Gemma's channel thought (`<|channel>thought` … `<channel|>`) is structure: only where think tags are
    /// text. A model with think tokens opens no channel thought, so the channel's spellings are its prose.
    pub fn readsChannel(self: Reading) bool {
        return self == .text;
    }
};

/// The added tokens that open a call where the opener is one token. DeepSeek's `｜DSML｜` follows a plain `<`, so its
/// opener is not one token and is read as text (`Reading.dsml`).
pub const call_opener_tokens = [_][]const u8{ "<tool_call>", "<tool_calls:opensource>", "<tool_call:opensource>" };
const dsml_token = "｜DSML｜";

/// The reading of a model's replies, from its tokenizer alone. `.text` unless both think tags are added tokens (Qwen,
/// GLM, DeepSeek, MiMo; Hy4's `:opensource` pair aliases to them); then `.call_token` when a call opener is an added
/// token, `.dsml` when the DSML marker is, else `.token`.
pub fn readingOf(tok: *const Tokenizer) Reading {
    if (thinkTokens(tok) == null) return .text;
    for (call_opener_tokens) |t| if (addedToken(tok, t) != null) return .call_token;
    return if (addedToken(tok, dsml_token) != null) .dsml else .token;
}

/// The id of the added token whose text is `spelling`, or null.
fn addedToken(tok: *const Tokenizer, spelling: []const u8) ?u32 {
    const id = tok.special_tokens.get(spelling) orelse return null;
    return if (std.mem.eql(u8, tok.id_to_token.get(id) orelse return null, spelling)) id else null;
}

const ThinkTokens = struct { open: u32, close: u32 };

fn thinkTokens(tok: *const Tokenizer) ?ThinkTokens {
    return .{ .open = addedToken(tok, BARE_THINK_OPENER) orelse return null, .close = addedToken(tok, BARE_THINK_CLOSER) orelse return null };
}

/// The spelling a reply's text carries behind `tag_lead` for the token `id`, or null for a plain piece.
fn markedSpelling(tok: *const Tokenizer, reading: Reading, think: ThinkTokens, id: u32) ?[]const u8 {
    if (id == think.open) return BARE_THINK_OPENER;
    if (id == think.close) return BARE_THINK_CLOSER;
    if (reading == .call_token) for (call_opener_tokens) |t| if (addedToken(tok, t) == id) return t;
    return null;
}

/// A reply's tokens as the text every reply surface reads. A structural token of the reading (a think tag; in
/// `.call_token` a call opener) is `tag_lead` and its spelling; a noncharacter a plain piece spells is the replacement
/// character, so no plain text carries the lead.
pub fn decodeReply(allocator: std.mem.Allocator, tok: *const Tokenizer, reading: Reading, ids: []const u32) ![]u8 {
    if (reading == .text) return tok.decode(allocator, ids);
    const think = thinkTokens(tok) orelse return error.ThinkTokensMissing;
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    var run: usize = 0;
    for (ids, 0..) |id, i| {
        const spelling = markedSpelling(tok, reading, think, id) orelse continue;
        try appendPlain(allocator, tok, &out, ids[run..i]);
        try out.appendSlice(allocator, tag_lead);
        try out.appendSlice(allocator, spelling);
        run = i + 1;
    }
    try appendPlain(allocator, tok, &out, ids[run..]);
    return out.toOwnedSlice(allocator);
}

fn appendPlain(allocator: std.mem.Allocator, tok: *const Tokenizer, out: *std.ArrayList(u8), ids: []const u32) !void {
    if (ids.len == 0) return;
    const text = try tok.decode(allocator, ids);
    defer allocator.free(text);
    var from: usize = 0;
    while (std.mem.indexOfPos(u8, text, from, tag_lead)) |at| {
        try out.appendSlice(allocator, text[from..at]);
        try out.appendSlice(allocator, "\u{fffd}");
        from = at + tag_lead.len;
    }
    try out.appendSlice(allocator, text[from..]);
}

/// Stateful single-token counterpart to `decodeReply`: holds a trailing 1- or 2-byte prefix of `tag_lead` across plain
/// tokens so split UTF-8 byte tokens (`0xEF`, `0xB7`, `0x91`) sanitize to U+FFFD just as whole `decodeReply` does and
/// never reassemble literal `tag_lead` inside a downstream carry buffer (`stop_sequences.Gate`).
pub const ReplyDecoder = struct {
    reading: Reading,
    carry: [tag_lead.len - 1]u8 = undefined,
    carry_len: u8 = 0,

    pub fn hasHeld(self: *const ReplyDecoder) bool {
        return self.carry_len > 0;
    }

    /// Returns any held trailing plain bytes at end of stream and clears `carry`.
    pub fn flush(self: *ReplyDecoder) []const u8 {
        const n = self.carry_len;
        self.carry_len = 0;
        return self.carry[0..n];
    }

    /// Single-token append counterpart to `decode` reusing caller-owned `out` and `scratch` buffers.
    /// Returns the byte offset where any previously-carried bytes ended (`flush_end`) and this token's own byte span
    /// `[token_from, token_to)` inside `out`.
    pub fn decodeAppend(
        self: *ReplyDecoder,
        allocator: std.mem.Allocator,
        tok: *const Tokenizer,
        id: u32,
        out: *std.ArrayList(u8),
        scratch: *std.ArrayList(u8),
    ) !struct { flush_end: usize, token_from: usize, token_to: usize } {
        const before = out.items.len;
        if (self.reading == .text) {
            try tok.decodeAppend(allocator, id, out);
            return .{ .flush_end = before, .token_from = before, .token_to = out.items.len };
        }
        const think = thinkTokens(tok) orelse return error.ThinkTokensMissing;
        if (markedSpelling(tok, self.reading, think, id)) |spelling| {
            if (self.carry_len > 0) {
                try out.appendSlice(allocator, self.carry[0..self.carry_len]);
                self.carry_len = 0;
            }
            const flush_end = out.items.len;
            try out.appendSlice(allocator, tag_lead);
            try out.appendSlice(allocator, spelling);
            return .{ .flush_end = flush_end, .token_from = flush_end, .token_to = out.items.len };
        }
        scratch.clearRetainingCapacity();
        const had_carry = self.carry_len > 0;
        if (had_carry) {
            try scratch.appendSlice(allocator, self.carry[0..self.carry_len]);
            self.carry_len = 0;
        }
        try tok.decodeAppend(allocator, id, scratch);
        if (std.mem.indexOfScalar(u8, scratch.items, tag_lead[0]) == null) {
            try out.appendSlice(allocator, scratch.items);
            return .{
                .flush_end = if (had_carry) out.items.len else before,
                .token_from = before,
                .token_to = out.items.len,
            };
        }
        var from: usize = 0;
        while (std.mem.indexOfPos(u8, scratch.items, from, tag_lead)) |at| {
            try out.appendSlice(allocator, scratch.items[from..at]);
            try out.appendSlice(allocator, "\u{fffd}");
            from = at + tag_lead.len;
        }
        const tail = scratch.items[from..];
        const hold: usize = if (std.mem.endsWith(u8, tail, tag_lead[0..2]))
            2
        else if (std.mem.endsWith(u8, tail, tag_lead[0..1]))
            1
        else
            0;
        try out.appendSlice(allocator, tail[0 .. tail.len - hold]);
        @memcpy(self.carry[0..hold], tail[tail.len - hold ..]);
        self.carry_len = @intCast(hold);
        return .{
            .flush_end = if (had_carry) out.items.len else before,
            .token_from = before,
            .token_to = out.items.len,
        };
    }

    pub fn decode(self: *ReplyDecoder, allocator: std.mem.Allocator, tok: *const Tokenizer, id: u32) ![]u8 {
        if (self.reading == .text) return tok.decode(allocator, &.{id});
        const think = thinkTokens(tok) orelse return error.ThinkTokensMissing;
        if (markedSpelling(tok, self.reading, think, id)) |spelling| {
            const n = self.carry_len;
            const out = try allocator.alloc(u8, n + tag_lead.len + spelling.len);
            @memcpy(out[0..n], self.carry[0..n]);
            self.carry_len = 0;
            @memcpy(out[n..][0..tag_lead.len], tag_lead);
            @memcpy(out[n + tag_lead.len ..], spelling);
            return out;
        }
        const raw = try tok.decode(allocator, &.{id});
        defer allocator.free(raw);
        if (self.carry_len == 0 and std.mem.indexOfScalar(u8, raw, tag_lead[0]) == null) {
            return allocator.dupe(u8, raw);
        }
        var combined = std.ArrayList(u8).empty;
        defer combined.deinit(allocator);
        try combined.ensureTotalCapacity(allocator, self.carry_len + raw.len);
        combined.appendSliceAssumeCapacity(self.carry[0..self.carry_len]);
        combined.appendSliceAssumeCapacity(raw);
        self.carry_len = 0;

        var out = std.ArrayList(u8).empty;
        errdefer out.deinit(allocator);
        var from: usize = 0;
        while (std.mem.indexOfPos(u8, combined.items, from, tag_lead)) |at| {
            try out.appendSlice(allocator, combined.items[from..at]);
            try out.appendSlice(allocator, "\u{fffd}");
            from = at + tag_lead.len;
        }
        const tail = combined.items[from..];
        const hold: usize = if (std.mem.endsWith(u8, tail, tag_lead[0..2]))
            2
        else if (std.mem.endsWith(u8, tail, tag_lead[0..1]))
            1
        else
            0;
        try out.appendSlice(allocator, tail[0 .. tail.len - hold]);
        @memcpy(self.carry[0..hold], tail[tail.len - hold ..]);
        self.carry_len = @intCast(hold);
        return out.toOwnedSlice(allocator);
    }
};

/// Bytes of `tag_lead` that end right before `at` (0 or its length).
pub fn leadLenBefore(text: []const u8, at: usize) usize {
    return if (std.mem.endsWith(u8, text[0..at], tag_lead)) tag_lead.len else 0;
}

/// Bytes of `tag_lead` that start at `at` (0 or its length).
pub fn leadLenAt(text: []const u8, at: usize) usize {
    return if (std.mem.startsWith(u8, text[at..], tag_lead)) tag_lead.len else 0;
}

/// `text` as a reader that knows no call lead takes it, owned, or null when it is the same bytes: a call opener the
/// model wrote as its token stands bare, and `<tool_call` spelled by plain pieces carries `tag_lead` after its `<`, so
/// no scan reads it as an opener and `withoutLead` gives its bytes back. The `.call_token` reading of a text is the
/// `.token` reading of this one.
pub fn tokenOpenersAsText(allocator: std.mem.Allocator, text: []const u8) !?[]u8 {
    const spelling = "<tool_call";
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    var copied: usize = 0;
    var from: usize = 0;
    while (std.mem.indexOfPos(u8, text, from, spelling)) |at| : (from = at + 1) {
        // Gemma's `<tool_call|>` is a closer, never a `<tool_call` opener: mangling it breaks `Reader` on Gemma examples.
        if (std.mem.startsWith(u8, text[at..], "<tool_call|>")) continue;
        const lead = leadLenBefore(text, at);
        if (lead > 0) {
            try out.appendSlice(allocator, text[copied .. at - lead]);
            copied = at;
        } else {
            try out.appendSlice(allocator, text[copied .. at + 1]);
            try out.appendSlice(allocator, tag_lead);
            copied = at + 1;
        }
    }
    if (copied == 0) return null;
    try out.appendSlice(allocator, text[copied..]);
    return try out.toOwnedSlice(allocator);
}

/// `text` without any `tag_lead`, owned, or null when it holds none. The one exit of the lead: every JSON string the server
/// writes (`http.jsonEscape`, `responses.jsonEscape`) and every parsed call (`tool_calls.parseToolCallsOpen`) takes this,
/// so a tag no scan consumed reaches a client as the tag the model wrote and never with its lead.
pub fn withoutLead(allocator: std.mem.Allocator, text: []const u8) !?[]u8 {
    if (std.mem.indexOf(u8, text, tag_lead) == null) return null;
    const out = try allocator.alloc(u8, text.len - std.mem.count(u8, text, tag_lead) * tag_lead.len);
    var n: usize = 0;
    var from: usize = 0;
    while (std.mem.indexOfPos(u8, text, from, tag_lead)) |at| {
        @memcpy(out[n..][0 .. at - from], text[from..at]);
        n += at - from;
        from = at + tag_lead.len;
    }
    @memcpy(out[n..], text[from..]);
    return out;
}

/// Byte length of `text` with every `tag_lead` removed (zero allocation).
pub fn bareLen(text: []const u8) usize {
    return text.len - std.mem.count(u8, text, tag_lead) * tag_lead.len;
}

/// Whether `text` contains any `tag_lead` marker (zero allocation).
pub fn hasLead(text: []const u8) bool {
    return std.mem.indexOf(u8, text, tag_lead) != null;
}

/// Length of the think opener that STARTS `text` in this reading (its lead included).
pub fn thinkOpenLenAt(reading: Reading, text: []const u8) ?usize {
    const lead = reading.lead();
    if (!std.mem.startsWith(u8, text, lead)) return null;
    return lead.len + (thinkOpenTagLenAt(text[lead.len..]) orelse return null);
}

/// The think and channel tags a reading looks for.
pub const Tag = enum { think_open, think_close, channel_thought, channel_close };

/// The tag searches of ONE text, each kept forward (`tool_reading.Next`): a loop over a text's thoughts asks for the next
/// tag of each kind, and a kind the text never spells is searched once, not once per thought. Never used with a second
/// text, and its tags are asked for rising bytes.
pub const Tags = struct {
    reading: Reading,
    next: [4]tool_reading.Next = .{
        .{ .needle = "<think" },
        .{ .needle = "</think" },
        .{ .needle = "<|channel>thought" },
        .{ .needle = "<channel|>" },
    },
    spans: tool_reading.Spans = .{},
    /// The text is the whole reply. A stream's text may still grow, and a think tag after a backtick that no closing run
    /// pairs yet waits for the bytes that decide it: `find` stops there, and `unresolved` says where.
    complete: bool = true,
    unresolved: ?usize = null,
    /// The text starts inside a thought the prompt opened: until its close, an opener stands in a thought.
    opened: bool = false,

    /// The first `tag` at or after `from`, whatever call it stands in; a think tag inside an inline code span is text.
    pub fn find(self: *Tags, tag: Tag, text: []const u8, from: usize) ?TagAt {
        const n = &self.next[@backingInt(tag)];
        self.unresolved = null;
        if ((tag == .channel_thought or tag == .channel_close) and !self.reading.readsChannel()) return null;
        var i = from;
        while (n.find(text, i)) |p| : (i = p + n.needle.len) {
            const len = switch (tag) {
                .think_open => thinkOpenTagLenAt(text[p..]),
                .think_close => thinkCloseTagLenAt(text[p..]),
                .channel_thought, .channel_close => n.needle.len,
            } orelse continue;
            const think = tag == .think_open or tag == .think_close;
            const lead = if (think) self.reading.lead() else "";
            // A special token is structure wherever it stands: only plain text needs its quoting read from backticks.
            const quotable = think and self.reading == .text;
            if (p < lead.len or !std.mem.eql(u8, text[p - lead.len .. p], lead)) continue;
            const at = p - lead.len;
            if (quotable) switch (self.spans.read(text, at, self.complete)) {
                .outside => {},
                .inside => continue,
                .unresolved => {
                    self.unresolved = at;
                    return null;
                },
            };
            return .{ .pos = at, .len = lead.len + len };
        }
        return null;
    }
};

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

/// The first close of a thought in `buf` (either family) that no call holds as payload. A stream's text may still grow, so
/// unless `complete` a think close after a backtick that no closing run pairs yet is no close yet: the same text read as
/// the whole reply says where the thought ends.
pub fn thoughtClose(reading: Reading, buf: []const u8, complete: bool) ?ThoughtClose {
    const close = thoughtCloseIn(reading, buf, complete) orelse return null;
    // In `.text`, a call before the close may take it as payload once more bytes arrive (a tag dialect ends a value by
    // what follows its close), so only the reply's end settles a close after a call opener. Where think tags are tokens,
    // `firstOutsideCalls` ensures openers inside a thought never swallow its close, so the thought closes live.
    if (!complete and reading == .text) if (leakedToolMarkupStart(reading, buf)) |opener| if (opener < close.pos) return null;
    return close;
}

fn thoughtCloseIn(reading: Reading, buf: []const u8, complete: bool) ?ThoughtClose {
    // `buf` is a thought's text: the stream's thought arm holds nothing else.
    var tags: Tags = .{ .reading = reading, .complete = complete, .opened = true };
    const think = tool_reading.firstOutsideCalls(buf, 0, true, &tags, .think_close);
    const unresolved = tags.unresolved;
    const channel = if (tags.find(.channel_close, buf, 0)) |c| c.pos else null;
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
        for (bytes) |b| {
            if (b == '`') {
                if (self.run == 0) self.run_start = self.at;
                self.run += 1;
            } else {
                self.settleRun();
                if (b == '\n') self.open = null;
            }
            self.at += 1;
        }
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

    const Queued = struct { len: usize };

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

    /// The content arm takes a token of the generation. Whether it opens a thought, closes one or is text
    /// can depend on bytes to come (`ready`), so a token is acted on only through `ready`.
    pub fn arrive(self: *ContentStream, allocator: std.mem.Allocator, tt: []const u8) !void {
        if (self.head_token == self.queued.items.len) {
            self.queue.clearRetainingCapacity();
            self.queued.clearRetainingCapacity();
            self.head = 0;
            self.head_token = 0;
            self.look_for = null;
        }
        try self.queue.appendSlice(allocator, tt);
        try self.queued.append(allocator, .{ .len = tt.len });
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
        const quoted = self.quotedTag(text, channel_armed, over) orelse return null;
        self.head += tok.len;
        self.head_token += 1;
        self.look_for = null;
        if (self.opens_thoughts and !quoted) if (modelThinkOpener(self.reading, channel_armed, text)) |opener| return .{ .opens = opener };
        return .{ .step = .{ .step = try self.deliverAs(allocator, text, quoted), .text = text } };
    }

    /// Whether the first queued token is a think tag that reads as text; null while the bytes that decide it have not arrived.
    fn quotedTag(self: *ContentStream, text: []const u8, channel_armed: bool, over: bool) ?bool {
        // A special token is structure wherever it stands.
        if (self.reading != .text) return false;
        const opener = modelThinkOpener(self.reading, channel_armed, text);
        const open_tag = opener != null and std.mem.eql(u8, opener.?, BARE_THINK_OPENER);
        const odd = self.span.openStart() != null;
        // The channel's `thought` token reads as text in a span, whatever follows.
        if (!open_tag and !std.mem.eql(u8, text, BARE_THINK_CLOSER)) return opener != null and odd;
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

    /// Whether a token waits in the queue.
    pub fn waiting(self: *const ContentStream) bool {
        return self.head_token < self.queued.items.len;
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
    }

    /// The content a thought's close token carried: text, never a tag token. `.send` is valid until the next call.
    pub fn deliver(self: *ContentStream, allocator: std.mem.Allocator, tt: []const u8) !ContentStep {
        return self.deliverAs(allocator, tt, self.reading == .text and self.span.openStart() != null);
    }

    /// `tt` is a token the reply spells (`quoted`: a think tag among them is text).
    fn deliverAs(self: *ContentStream, allocator: std.mem.Allocator, tt: []const u8, quoted: bool) !ContentStep {
        const think_tag = std.mem.eql(u8, tt, self.reading.open()) or std.mem.eql(u8, tt, self.reading.close());
        if (isChannelMarkerToken(self.reading, tt) and !(think_tag and quoted)) return .marker;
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

test "thinkOpenerPossible: a thought no opener can start is delivered without waiting for more bytes" {
    try std.testing.expect(!thinkOpenerPossible(.text, "The"));
    try std.testing.expect(!thinkOpenerPossible(.text, "Okay"));
    try std.testing.expect(!thinkOpenerPossible(.text, "\nWe"));
    try std.testing.expect(thinkOpenerPossible(.text, ""));
    try std.testing.expect(thinkOpenerPossible(.text, " \n"));
    try std.testing.expect(thinkOpenerPossible(.text, "<"));
    try std.testing.expect(thinkOpenerPossible(.text, "<thi"));
    try std.testing.expect(thinkOpenerPossible(.text, "\n<|chan"));
    try std.testing.expect(!thinkOpenerPossible(.text, "too"));
}

test "partialThinkCloseSuffixLen holds back growing close tags, ignores prose" {
    try testing.expectEqual(@as(usize, 0), partialThinkCloseSuffixLen(.text, "plain reasoning text"));
    try testing.expectEqual(@as(usize, 7), partialThinkCloseSuffixLen(.text, "thinking…</think"));
    try testing.expectEqual(@as(usize, 5), partialThinkCloseSuffixLen(.text, "thinking…<chan"));
    // A COMPLETE tag is not a partial — the scan-side indexOf owns it.
    try testing.expectEqual(@as(usize, 0), partialThinkCloseSuffixLen(.text, "done</think>"));
    // A '<' too far back is prose, not a growing tag.
    try testing.expectEqual(@as(usize, 0), partialThinkCloseSuffixLen(.text, "a < b and then lots of ordinary words follow here"));
    for ([_]Reading{ .token, .call_token, .dsml }) |r| {
        try testing.expectEqual(@as(usize, 0), partialThinkCloseSuffixLen(r, "thinking…</think"));
        try testing.expectEqual(@as(usize, 0), partialThinkCloseSuffixLen(r, "thinking…<chan"));
    }
}

/// Tag length (its lead included) when `text` ENDS with a complete think-close tag.
fn endsWithThinkCloseTag(reading: Reading, text: []const u8) ?usize {
    if (text.len == 0 or text[text.len - 1] != '>') return null;
    const lt = std.mem.lastIndexOfScalar(u8, text, '<') orelse return null;
    const l = thinkCloseTagLenAt(text[lt..]) orelse return null;
    if (lt + l != text.len) return null;
    const lead = reading.lead();
    return if (std.mem.endsWith(u8, text[0..lt], lead)) lead.len + l else null;
}

/// Tag length when a rendered PROMPT's `text` ENDS with a complete think-open tag.
fn endsWithThinkOpenTag(text: []const u8) ?usize {
    if (text.len == 0 or text[text.len - 1] != '>') return null;
    const lt = std.mem.lastIndexOfScalar(u8, text, '<') orelse return null;
    const l = thinkOpenTagLenAt(text[lt..]) orelse return null;
    return if (lt + l == text.len) l else null;
}

/// True while `buf` holds, or ends in a growing prefix of, a `<function_calls>` / `<invoke …` opener.
fn invokeOpenerHoldsForTools(buf: []const u8) bool {
    if (std.mem.indexOf(u8, buf, FUNCTION_CALLS_TAG) != null) return true;
    var scan: usize = 0;
    while (std.mem.indexOfPos(u8, buf, scan, BARE_INVOKE.invoke)) |p| {
        const after = p + BARE_INVOKE.invoke.len;
        if (after >= buf.len or std.ascii.isWhitespace(buf[after])) return true;
        scan = after;
    }
    return invokeTailHolds(buf);
}

fn invokeTailHolds(buf: []const u8) bool {
    inline for (.{ FUNCTION_CALLS_TAG, BARE_INVOKE.invoke }) |marker| {
        var k: usize = 2;
        while (k < marker.len) : (k += 1) if (std.mem.endsWith(u8, buf, marker[0..k])) return true;
    }
    return false;
}

/// Where the first unparsed tool-call marker of `text` starts; null with none. Parsing has run by the time this
/// matters, so markup still present did not parse: it is cut rather than shipped as text, by the same family table the
/// reading uses (`tool_reading.markupStart`: a dialect whose opener alone is prose counts where it reads as a call).
pub fn leakedToolMarkupStart(reading: Reading, text: []const u8) ?usize {
    return tool_reading.markupStart(reading, text);
}

/// Whether `unsent`, the text a stream has not sent, may still turn into markup `trimLeakedToolMarkup` cuts: it ends
/// in the start of an opener, or holds an opener whose cut only later bytes decide.
fn markupPending(unsent: []const u8) bool {
    if (functionOpenerHoldsForTools(unsent) or invokeOpenerHoldsForTools(unsent)) return true;
    var i = unsent.len -| 32;
    while (i < unsent.len) : (i += 1) {
        if (unsent[i] == '<' and tool_reading.openerMayGrow(unsent[i..])) return true;
    }
    return false;
}

const closeOfThought = thoughtClose;

/// Where a stream stops sending so the reply ends where the whole reply's cut ends it (`splitThinkBlock`): text that may
/// open tool markup waits, text before an opener goes, and once one opened in the content nothing more does. A thought
/// that holds an opener keeps its text from there and reads its close once, at the reply's end (`thoughtClose`): what
/// the opener starts is decided by the thought's end. Off by default: a request with tools parses the markup instead.
pub const MarkupCut = struct {
    on: bool = false,
    cut: bool = false,

    /// How many leading bytes of `unsent`, content the stream has not sent, may be sent now.
    pub fn sendable(self: *MarkupCut, reading: Reading, unsent: []const u8) usize {
        if (!self.on) return unsent.len;
        if (self.cut) return 0;
        if (tool_reading.markupStartStreaming(reading, unsent)) |at| {
            self.cut = true;
            return std.mem.trimEnd(u8, unsent[0..at], "\n\r\t ").len;
        }
        return if (markupPending(unsent)) 0 else unsent.len;
    }

    /// `sendable` for the text of a thought still open: the text before an opener goes and the rest waits for the
    /// thought's end, which decides whether the opener is markup (`closedThought`, `final`).
    pub fn thoughtSendable(self: *const MarkupCut, reading: Reading, unsent: []const u8) usize {
        if (!self.on) return unsent.len;
        // A code span the opener stands in waits with it: its backtick says the opener is quoted.
        if (tool_reading.markupStartStreaming(reading, unsent)) |at| return std.mem.trimEnd(u8, unsent[0 .. openCodeSpanStart(unsent[0..at]) orelse at], "\n\r\t ").len;
        return if (markupPending(unsent)) 0 else unsent.len;
    }

    /// The close of the thought `buf` holds, not before the reply's end once a call opener cut it.
    pub fn thoughtClose(self: *const MarkupCut, reading: Reading, buf: []const u8, over: bool) ?ThoughtClose {
        if (self.cut and !over) return null;
        return closeOfThought(reading, buf, over);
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

/// Trim trailing think/channel/tool CLOSE markers (and surrounding whitespace)
/// from visible content. A close marker is never valid at the tail of content —
/// but a degenerate model can spam them (live: a Gemma variant emitted 16 bare
/// `<channel|>` after its answer; the leading strip cuts the FIRST close, the
/// trailing-OPEN strip ignores closes, so they leaked). The Gemma tool CLOSE
/// `<tool_call|>` is here too: a degenerate 1-token bare close with no
/// `<|tool_call>` opener leaked as the entire content (live 2026-07-16 soak,
/// gemma-4-26B). parseToolCalls runs BEFORE this strip and extracts any real
/// call, so any residual `<tool_call|>` reaching here is orphan by construction.
/// Loops so a run of closers is fully removed: a closer at the tail has no closing backtick after it, so it is never
/// inside a code span. Returns a prefix slice (no alloc).
pub fn trimTrailingThinkClosers(reading: Reading, content: []const u8) []const u8 {
    var s = content;
    while (true) {
        const t = std.mem.trimEnd(u8, s, "\n \t\r");
        if (reading.readsChannel() and std.mem.endsWith(u8, t, "<channel|>")) {
            s = t[0 .. t.len - "<channel|>".len];
        } else if (reading.readsChannel() and std.mem.endsWith(u8, t, "<tool_call|>")) {
            s = t[0 .. t.len - "<tool_call|>".len];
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
pub fn modelThinkOpener(reading: Reading, channel_armed: bool, token_text: []const u8) ?[]const u8 {
    if (std.mem.eql(u8, std.mem.trimEnd(u8, token_text, "\n"), reading.open())) return reading.open();
    if (channel_armed and reading.readsChannel() and std.mem.eql(u8, token_text, "thought")) return "<|channel>thought";
    return null;
}

/// Control-channel marker TOKENS that must never appear in a visible stream
/// delta. Every entry is a single special token in its family's vocab, so
/// exact-match filtering at the delta level is complete — a marker can't be
/// split across deltas. Shared by every streaming surface's flush path.
pub fn isChannelMarkerToken(reading: Reading, tt: []const u8) bool {
    if (reading.readsChannel() and (std.mem.eql(u8, tt, "<|channel>") or std.mem.eql(u8, tt, "<channel|>"))) return true;
    return std.mem.eql(u8, tt, reading.open()) or std.mem.eql(u8, tt, reading.close());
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

/// Narrow form used by generation-side phase switches: armed against the bare
/// `</think>` boundary only.
pub fn promptTailOpensBareThink(tail: []const u8) bool {
    const trimmed = std.mem.trimEnd(u8, tail, "\n\r\t ");
    return std.mem.endsWith(u8, trimmed, "<think>");
}

/// Which reasoning opener a rendered generation prompt ENDS with (trailing
/// whitespace ignored): a bare `<think>`, or nothing. Generation-side protocol
/// resolution consumes this.
pub const ThinkTailClass = enum { bare, none };

pub fn promptThinkTailClass(tail: []const u8) ThinkTailClass {
    const trimmed_tail = std.mem.trimEnd(u8, tail, "\n\r\t ");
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
    const tail = std.mem.trimEnd(u8, rendered[rendered.len -| 64 ..], "\n\r\t ");
    if (promptTailOpensThink(tail)) return "</think>";
    return "";
}

/// Whether this conversation SHAPE is a continuation: it ends with an
/// assistant message carrying prose or only its thought. The one predicate every surface asks, so
/// "what counts as continuable" cannot differ between the endpoint that
/// implies it and the endpoint that takes a flag — and so the answer matches
/// what `continuationPrefill` will actually do with it.
pub fn continuationRequested(messages: []const Message) bool {
    return continuationPrefill(messages, true) != null;
}

/// The partial assistant reply a continuation request is asking to extend, or
/// null when this is an ordinary turn. Empty when the reply holds only its
/// thought (`reasoning_content`): generation resumes in the content channel.
///
/// The flag describes the SHAPE of the request, so a client that sets it on a
/// conversation not ending in an assistant message gets an ordinary turn —
/// never the user's own words committed into the assistant's mouth.
///
/// The prefill is trimmed of trailing whitespace: a tokenizer merges a trailing
/// space into the word that follows, so a prompt ending in one tokenizes
/// differently than the same text does mid-reply. (Anthropic's API rejects such
/// a prefill outright; trimming keeps the request serviceable, and only the
/// PROMPT is trimmed — the stored reply keeps its whitespace.)
pub fn continuationPrefill(messages: []const Message, continue_final: bool) ?[]const u8 {
    if (!continue_final or messages.len == 0) return null;
    const last = messages[messages.len - 1];
    if (!std.mem.eql(u8, last.role, "assistant")) return null;
    // A reply that ended in a tool call has no prose to resume — splicing a
    // continuation onto it would re-run the parse chain over half a call.
    if (last.tool_calls != null) return null;
    // A turn carrying a quick instruction renders the instruction's own token
    // after its text, and the continuation cut rebuilds the turn without the
    // field: continuing one would silently drop the token the client asked for.
    if (last.task != null) return null;
    const trimmed = std.mem.trimEnd(u8, last.content, " \t\r\n");
    if (trimmed.len > 0) return trimmed;
    const thought = std.mem.trim(u8, last.reasoning_content orelse "", " \t\r\n");
    return if (thought.len > 0) trimmed else null;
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
pub fn splitThinkBlockKeepingMarkup(reading: Reading, text: []const u8, thinking: bool, opened_by_template: bool) ThinkSplit {
    var tags: Tags = .{ .reading = reading, .opened = opened_by_template };
    // Gemma 4 style: <|channel>thought\n...<channel|>\n<|channel>\ncontent
    if (tool_reading.firstOutsideCalls(text, 0, true, &tags, .channel_close)) |close| {
        const end = close.pos;
        const think_tag = "<|channel>thought\n";
        const has_open = std.mem.startsWith(u8, text, "<|channel>thought");
        var reasoning_start: usize = if (std.mem.startsWith(u8, text, think_tag)) think_tag.len else if (has_open) "<|channel>thought".len else 0;
        var trimmed = false;
        if (has_open and leadLenAt(text, reasoning_start) > 0 and std.mem.startsWith(u8, text[reasoning_start + tag_lead.len ..], "\n")) {
            reasoning_start += tag_lead.len;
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
    // Standard style: <think>...</think>
    if (indexOfThinkCloseTagIn(&tags, text, 0)) |close| {
        const open_len = thinkOpenLenAt(reading, text);
        var reasoning_start: usize = open_len orelse 0;
        var trimmed = false;
        if (open_len != null and leadLenAt(text, reasoning_start) > 0 and std.mem.startsWith(u8, text[reasoning_start + tag_lead.len ..], "\n")) {
            reasoning_start += tag_lead.len;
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
            const content = std.mem.trimEnd(u8, std.mem.trimStart(u8, text[0..o.pos], "\n "), "\n ");
            const reasoning = std.mem.trimStart(u8, text[o.after..], "\n ");
            return .{
                .reasoning_content = if (reasoning.len > 0) reasoning else null,
                .content = content,
            };
        }
        // No thought block, but the model may have emitted (or been truncated
        // right after) a dangling Gemma 4 *content* channel opener `<|channel>`
        // / `<|channel>\n`. Strip it so a cut-off reply never leaks the raw
        // control tag into visible content; whatever follows is the answer.
        var content = std.mem.trimStart(u8, text, "\n ");
        if (!reading.readsChannel()) return .{ .reasoning_content = null, .content = content };
        if (std.mem.startsWith(u8, content, "<|channel>\n")) {
            content = content[11..];
        } else if (std.mem.startsWith(u8, content, "<|channel>")) {
            content = content[10..];
        }
        return .{ .reasoning_content = null, .content = std.mem.trimStart(u8, content, "\n ") };
    }
    return .{ .reasoning_content = null, .content = text };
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

pub const ThinkOpen = struct { pos: usize, after: usize, is_think_style: bool };

/// Earliest think/thought opener at or after `from` (either tag family).
pub fn nextThinkOpen(reading: Reading, text: []const u8, from: usize) ?ThinkOpen {
    var tags: Tags = .{ .reading = reading };
    return nextThinkOpenIn(&tags, text, from);
}

/// `nextThinkOpen` over the searches `tags` keeps for this text.
pub fn nextThinkOpenIn(tags: *Tags, text: []const u8, from: usize) ?ThinkOpen {
    const chan = if (tool_reading.firstOutsideCalls(text, from, true, tags, .channel_thought)) |c| c.pos else null;
    const think = tool_reading.firstOutsideCalls(text, from, true, tags, .think_open);
    if (chan == null and think == null) return null;
    if (think == null or (chan != null and chan.? < think.?.pos)) {
        return .{ .pos = chan.?, .after = chan.? + "<|channel>thought".len, .is_think_style = false };
    }
    return .{ .pos = think.?.pos, .after = think.?.pos + think.?.len, .is_think_style = true };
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
/// with a think/channel opener or an implicit leading close tag.
pub fn firstThoughtPrefixLen(reading: Reading, text: []const u8, opened_by_template: bool) usize {
    if (opened_by_template) return 0;
    var tags: Tags = .{ .reading = reading };
    const open_pos = if (nextThinkOpenIn(&tags, text, 0)) |o| o.pos else text.len;
    if (nextThinkCloseIn(&tags, text, 0)) |lc| {
        if (lc.pos < open_pos) return 0;
    }
    return open_pos;
}

/// Byte index immediately after the last closed think/channel thought (and any
/// following `skipContentChannelTag` whitespace/content-channel tag) in `text`,
/// or `null` when `text` contains no closed thought.
pub fn lastClosedThoughtEnd(reading: Reading, text: []const u8, opened_by_template: bool) ?usize {
    var tags: Tags = .{ .reading = reading, .opened = opened_by_template };
    var pos: usize = 0;
    var last_end: ?usize = null;
    const starts_with_open = startsWithThinkOpen(reading, text);

    if (nextThinkCloseIn(&tags, text, 0)) |lc| {
        const open_pos = if (nextThinkOpenIn(&tags, text, 0)) |o| o.pos else text.len;
        if (lc.pos < open_pos or (opened_by_template and !starts_with_open)) {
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
    if (reading != .text or delivered == 0) return "";
    const line_start = if (std.mem.lastIndexOfScalar(u8, full_buf[0..delivered], '\n')) |nl| nl + 1 else 0;
    const prefix = full_buf[line_start..delivered];
    if (prefix.len == 0) return "";
    var span = CodeSpan{};
    span.feed(prefix);
    if (span.open == null and (span.run == 0 or span.run >= 3)) return "";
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

    // Template-opened leading block: a close tag before any opener, or (when the
    // prompt opened the thought and the reply did not start with its own opener)
    // everything up to the first close tag.
    if (nextThinkCloseIn(&tags, text, 0)) |lc| {
        const open_pos = if (nextThinkOpenIn(&tags, text, 0)) |o| o.pos else text.len;
        if (lc.pos < open_pos or (opened_by_template and !starts_with_open)) {
            const body = trimThoughtMarkup(reading, std.mem.trim(u8, text[0..lc.pos], "\n "));
            try appendSlice(allocator, &spans, text, body);
            closed_blocks += 1;
            pos = skipContentChannelTag(reading, text, lc.after);
        }
    } else if (opened_by_template and !starts_with_open) {
        const body = trimLeakedToolMarkup(reading, std.mem.trimStart(u8, text, "\n "));
        try appendSlice(allocator, &spans, text, body);
        return spans.toOwnedSlice(allocator);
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
        const prev_carry = dec.carry_len;
        const step = try dec.decodeAppend(allocator, tok, id, &raw, &scratch);
        if (prev_carry > 0 and step.flush_end > tok_spans[carry_start.?].from) {
            for (carry_start.?..i) |ci| tok_spans[ci].to = step.flush_end;
        }
        tok_spans[i] = .{ .from = step.token_from, .to = step.token_to };
        if (dec.carry_len == 0) {
            carry_start = null;
        } else if (carry_start == null) {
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
                if (reading != .text and std.mem.startsWith(u8, raw.items[p..s.to], tag_lead)) {
                    p += tag_lead.len;
                    continue;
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

    // Template-opened leading block: a close tag BEFORE any opener (Qwen
    // renders `…assistant\n<think>\n` into the prompt, so output starts
    // mid-thought and contains only the close), or through the first close when
    // the prompt opened the thought and the reply did not start with an opener.
    var tags: Tags = .{ .reading = reading, .opened = opened_by_template };
    if (nextThinkCloseIn(&tags, text, 0)) |lc| {
        const open_pos = if (nextThinkOpenIn(&tags, text, 0)) |o| o.pos else text.len;
        if (lc.pos < open_pos or (opened_by_template and !starts_with_open)) {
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
            // With no closed block the split's own unclosed arm reads the opener.
            if (closed_blocks == 0) break;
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

    // Rewrite only when a closed block exists beyond the single leading one.
    if (closed_blocks == 0) return null;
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

    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    try out.appendSlice(allocator, if (style_think) reading.open() else "<|channel>thought");
    if (cross_boundary) try out.appendSlice(allocator, tag_lead);
    try out.append(allocator, '\n');
    try out.appendSlice(allocator, joined.items);
    try out.appendSlice(allocator, if (style_think) reading.close() else "<channel|>");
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

pub fn endsWithPartialThinkOpen(reading: Reading, buf: []const u8) bool {
    // Token readings emit think openers as one special token and never open Gemma channels.
    if (reading != .text) return false;
    const tags = [_][]const u8{ "<|channel>thought", "<think>" };
    for (tags) |tag| {
        // Strictly-partial prefixes only — a COMPLETE opener in the buffer is
        // the caller's contains-check's job; ours is the growing tail.
        var l = @min(buf.len, tag.len - 1);
        while (l > 0) : (l -= 1) {
            if (std.mem.endsWith(u8, buf, tag[0..l])) return true;
        }
    }
    return false;
}

/// Streaming-only: should the chat-completion SSE path defer flushing
/// because `buf` is on track to become a tool call?
///
/// True when:
///   * `buf` contains `<tool` followed by a valid tag terminator
///     (`>`, ` `, `\t`, `\n`, `_`, `|`) somewhere — that's any of the
///     accepted families: `<tool>`, `<tool …>`, `<tool_call…>`, `<tool_calls…>`,
///     `<tool_request…>`, `<tool_requests…>` (mirrors `parseToolCalls`).
///   * `buf` contains the Gemma 4 `<|tool_call` substring.
///   * `functionOpenerHoldsForTools(buf)` — a MiniCPM5 `<function name="…">`
///     opener still unresolved, or resolved into a real call. `<functional`,
///     `<function>` and `<function foo>` are not this dialect and keep flowing.
///     NOTE the bare equals-sign Hermes `<function=NAME>` form is deliberately
///     NOT held here: `parseToolCalls` accepts it wrapper-less, so the gate is
///     narrower than the parser for THAT dialect. Pre-existing on main, tracked
///     separately — two attempts at closing it inside this change were both
///     wrong, and real captures show non-adjacent `<parameter=` openers.
///   * `buf[0] == '{'` and `buf` contains `"name"` (raw JSON tool-call shape).
///   * `buf` ends with a partial prefix that could grow into one of the above
///     in the next token (`<`, `<t`, `<to`, `<too`, `<tool`, or any prefix
///     of `<|tool_call`).
///
/// Conservatively false on `<toolkit>`, `<toolbar>`, etc. — anything where
/// the char after `<tool` isn't a valid tag terminator. That keeps prose
/// that happens to mention HTML-ish tags flowing through normally.
pub fn streamShouldBufferForTools(reading: Reading, buf: []const u8) bool {
    var scan: ToolHoldScan = .{ .reading = reading };
    return streamShouldBufferForToolsScan(buf, &scan);
}

const BareJsonHold = enum { none, wait, call };

/// Whether `buf` holds a bare JSON call (its first `{`, at `brace`, is followed by `"name"`), or holds what may still turn
/// into one: a `{` that may grow into `{"name"`, a trailing `[`, or a backtick run or fence line that may lead to the `{`.
fn bareJsonHold(buf: []const u8, brace: ?usize) BareJsonHold {
    const key = "\"name\"";
    if (brace) |b| {
        const after = std.mem.trimStart(u8, buf[b + 1 ..], " \t\r\n");
        if (std.mem.startsWith(u8, after, key)) return .call;
        return if (after.len < key.len and std.mem.startsWith(u8, key, after)) .wait else .none;
    }
    const tail = std.mem.trimEnd(u8, buf[buf.len -| 64 ..], " \t\r\n");
    if (std.mem.endsWith(u8, tail, "[")) return .wait;
    const line = tail[if (std.mem.lastIndexOfScalar(u8, tail, '\n')) |nl| nl + 1 else 0..];
    var ticks: usize = 0;
    while (ticks < line.len and line[ticks] == '`') ticks += 1;
    if (ticks > 0 and (ticks == line.len or (ticks >= 3 and std.mem.indexOfAny(u8, line[ticks..], " \t`") == null))) return .wait;
    return .none;
}

/// Trailing partial prefixes — the next streamed token could complete any
/// of these into a real tool open.
fn toolTailHolds(buf: []const u8) bool {
    const tail_prefixes = [_][]const u8{
        "<",     "<t",     "<to",     "<too",     "<tool",
        "<|",    "<|t",    "<|to",    "<|too",    "<|tool",
        "<|tool_", "<|tool_c", "<|tool_ca", "<|tool_cal",
        // MiniCPM5 V3 `<function name="…">` — COMPLETE ladder. `<funct` is a
        // real decomposition in this vocabulary (`<f` id 54303 + `unct` id
        // 14185 decode to exactly `<funct`); omitting that one rung flushed the
        // fragment and leaked the rest of the tag. The rungs are DERIVED in the
        // test, so a future gap fails there instead of shipping.
        "<f", "<fu", "<fun", "<func", "<funct", "<functi", "<functio", "<function",
        // DSML fullwidth-bar prefixes (`｜` = 3 bytes; cover mid-codepoint
        // splits too in case the tokenizer spells the marker in pieces)
        "<\xef",  "<\xef\xbd", "<｜",  "<｜D", "<｜DS", "<｜DSM",
        "<｜DSML", "<｜DSML\xef", "<｜DSML\xef\xbd",
        "</", "</\xef", "</\xef\xbd", "</｜", "</｜D", "</｜DS", "</｜DSM",
        "</｜DSML", "</｜DSML\xef", "</｜DSML\xef\xbd",
    };
    for (tail_prefixes) |p| {
        if (std.mem.endsWith(u8, buf, p)) return true;
    }
    return false;
}

/// Streaming-only: does a `<function …` opener anywhere in `buf` still hold?
/// Three arrival states:
///
///   unresolved (no `>` yet)        → HOLD; the next token may complete a call
///   resolved WITH a quoted name=   → HOLD; it is a MiniCPM5 V3 call
///   resolved WITHOUT one          → RELEASE and keep scanning; the parser
///                                    (parseMiniCpm5ToolCalls) will decline it
///
/// The `name=` test delegates to `miniCpm5AttrValue`, so the gate's acceptance
/// is DERIVED from the parser's instead of hand-mirrored. That direction
/// matters: the gate must stay a strict SUPERSET of the parser. A stricter gate
/// (e.g. one demanding `name=` immediately after the whitespace) would flush a
/// real call's opener as content — `<function foo name="x">` does parse — and
/// the end-of-stream parse would then emit the call anyway: leak AND duplicate.
///
/// Releasing the resolved-non-call case is what keeps prose usable. The hold is
/// monotonic over a buffer that never shrinks, so treating any `<function foo>`
/// as a call silences every remaining token of a tool-enabled turn.
fn functionOpenerHoldsForTools(buf: []const u8) bool {
    var scan: usize = 0;
    while (std.mem.indexOf(u8, buf[scan..], "<function")) |rel| {
        const after = scan + rel + "<function".len;
        // Truncated mid-marker — the next token decides what this is.
        if (after >= buf.len) return true;
        // `<functional`, `<function=NAME>` (the equals-sign Hermes form) and
        // `<function>` are not this dialect; skip and keep scanning so ordinary
        // prose keeps flowing. Gating the bare `<function=` dialect is a
        // SEPARATE problem with its own evidence — see the follow-up issue.
        if (buf[after] == '=') return true;
        if (!std.ascii.isWhitespace(buf[after])) {
            scan = after;
            continue;
        }
        const tag_rel = std.mem.indexOfScalar(u8, buf[after..], '>') orelse return true;
        const tag_end = after + tag_rel;
        // Empty `name=""` is rejected by the parser too, so it releases here.
        if (miniCpm5AttrValue(buf[after..tag_end], "name")) |v| {
            if (v.len > 0) return true;
        }
        scan = tag_end + 1;
    }
    return false;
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
    /// Bytes before this hold no `>` for the `<function` opener at `func_from`, once `func_open`.
    func_gt: usize = 0,
    func_open: bool = false,
    invoke_from: usize = 0,
    /// The first `{` of the text, where a bare JSON call starts, and how far it was looked for.
    brace: ?usize = null,
    brace_scan: usize = 0,
    /// Bytes the last call searched; test-visible.
    last_scan_span: usize = 0,

    const needles = [_][]const u8{ "<|tool_call", "<｜DSML｜", "</｜DSML｜", FUNCTION_CALLS_TAG };
    const overlap = blk: {
        var longest: usize = "\"name\"".len;
        for (needles ++ [_][]const u8{ "<tool", "<function", BARE_INVOKE.invoke }) |n| longest = @max(longest, n.len);
        break :blk longest - 1;
    };

    fn bareJsonCall(self: *ToolHoldScan, buf: []const u8) bool {
        if (self.brace == null) {
            self.brace = std.mem.indexOfScalarPos(u8, buf, self.brace_scan, '{');
            self.brace_scan = buf.len;
        }
        switch (bareJsonHold(buf, self.brace)) {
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
        if (buf.len > 0 and buf[0] == '{' and std.mem.indexOf(u8, win, "\"name\"") != null) return self.latch();
        if (self.bareJsonCall(buf)) return self.latch();
        for (needles) |n| if (std.mem.indexOf(u8, win, n) != null) return self.latch();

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
                '>', ' ', '\t', '\n', '_', '|' => return self.latch(),
                else => {},
            };
            scan = after;
            self.tool_from = after;
        }

        scan = if (self.func_open) self.func_from else @max(self.func_from, from);
        self.func_open = false;
        while (std.mem.indexOfPos(u8, buf, scan, "<function")) |p| {
            const after = p + "<function".len;
            if (after >= buf.len) {
                self.pending = true;
                break;
            }
            if (buf[after] == '=') return self.latch();
            if (!std.ascii.isWhitespace(buf[after])) {
                scan = after;
                self.func_from = after;
                continue;
            }
            const gt = std.mem.indexOfScalarPos(u8, buf, @max(after, self.func_gt), '>') orelse {
                self.func_from = p;
                self.func_gt = buf.len;
                self.func_open = true;
                self.pending = true;
                break;
            };
            if (miniCpm5AttrValue(buf[after..gt], "name")) |v| if (v.len > 0) return self.latch();
            scan = gt + 1;
            self.func_from = scan;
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
    return scan.held or scan.pending or toolTailHolds(buf) or invokeTailHolds(buf);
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
            // An opener's `name=` may arrive a token after its `<function`: judge it with the bytes it can straddle.
            if (!self.saw_tool_marker and hasCallMarker(self.reading, buf, from -| 256)) self.saw_tool_marker = true;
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

/// Whether `buf[start..]` holds the start of a call opener of any family (`tool_reading.families`): `<function foo>` and
/// `<invoke>` with no name attribute near by never open a call.
fn hasCallMarker(reading: Reading, buf: []const u8, start: usize) bool {
    var tool: usize = start;
    while (std.mem.indexOfPos(u8, buf, tool, "<tool")) |p| : (tool = p + 1) if (!spelledTokenOpenerOrPrefix(reading, buf, p)) return true;
    const win = buf[start..];
    inline for (.{ "<|tool", "<function=", "<｜DSML" }) |m| if (std.mem.indexOf(u8, win, m) != null) return true;
    inline for (.{ "<function", "<invoke" }) |m| {
        var from: usize = 0;
        while (std.mem.indexOfPos(u8, win, from, m)) |p| : (from = p + m.len) {
            if (std.mem.indexOf(u8, win[p..@min(win.len, p + 256)], "name=") != null) return true;
        }
    }
    return false;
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
    const initial_thought = (enable_thinking or prompt_opened_think) and !think_closed;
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

pub const BudgetedReasoning = struct {
    text: []const u8,
    owned: bool,
    truncated: bool = false,
    total_tokens: usize = 0,
};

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
    if (bare) |b| allocator.free(b);
    const cut = try tok.decode(allocator, ids[0..n]);
    const whole = wholeCharsLen(cut);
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

test "split content: think tags never reach content" {
    try testing.expectEqualStrings("Hello", splitThinkBlock(.text, "<think>reasoning</think>Hello", true, false).content);
    try testing.expectEqualStrings("Hello", splitThinkBlock(.text, "<think>reasoning</think>\nHello", true, false).content);
    try testing.expectEqualStrings("Hello", splitThinkBlock(.text, "<think>reasoning</think>\n\nHello", true, false).content);
}

test "split content: empty for open think tag (truncated thought is never content)" {
    try testing.expectEqualStrings("", splitThinkBlock(.text, "<think>still thinking...", true, false).content);
}

test "indexOfThinkCloseTag: a literal tool close inside the argument does not end the call" {
    const literal_close = "<tool_call>write<arg_value>see </tool_call> and </think> here</arg_value></tool_call>";
    try testing.expect(indexOfThinkCloseTag(.text, literal_close, 0) == null);
    const hermes = "<tool_call><function=write><parameter=content>see </tool_call> and </think> here</parameter></function></tool_call>";
    try testing.expect(indexOfThinkCloseTag(.text, hermes, 0) == null);
}

test "indexOfThinkCloseTag: a close inside an OPEN tool call is argument payload, not a block close" {
    // Agent traffic writes files about prompts, and the think split runs
    // BEFORE the tool parse — so this cut used to destroy the whole call.
    const payload = "<tool_call>write\n<arg_key>content</arg_key>\n" ++
        "<arg_value>a thought ends with </think> here</arg_value>\n</tool_call>";
    try testing.expect(indexOfThinkCloseTag(.text, payload, 0) == null);

    // A call the model emitted and CLOSED inside its thought: the `</think>`
    // after it is a REAL close and the answer stays content.
    const in_thought = "<think>let me try <tool_call>read</tool_call> hmm</think>The answer is 4.";
    const c = indexOfThinkCloseTag(.text, in_thought, 0) orelse return error.MissingClose;
    try testing.expectEqualStrings("The answer is 4.", in_thought[c.pos + c.len ..]);
    try testing.expectEqualStrings("The answer is 4.", splitThinkBlock(.text, in_thought, true, false).content);

    // An opener that NEVER closes is leaked markup, not a payload container:
    // the close still ends the block, and trimLeakedToolMarkup takes the tail.
    const unclosed = "<think>starting <tool_call>partial</think>Answer.";
    try testing.expect(indexOfThinkCloseTag(.text, unclosed, 0) != null);

    // Ordinary shapes are untouched.
    try testing.expect(indexOfThinkCloseTag(.text, "<think>r</think>a", 0).?.pos == 8);
    try testing.expect(indexOfThinkCloseTag(.text, "<think>r</think>a<tool_call>x</tool_call>", 0).?.pos == 8);
}

test "indexOfThinkCloseTag: a close quoted in a code span does not end the thought" {
    // The model's reasoning quoting the raw string it was asked about.
    const quoted = "The user wants `<think>plan A</think>Done` parsed.\n</think>\n\nOPEN plan A CLOSE";
    const split = splitThinkBlock(.text, quoted, true, true);
    try testing.expectEqualStrings("The user wants `<think>plan A</think>Done` parsed.", split.reasoning_content.?);
    try testing.expectEqualStrings("OPEN plan A CLOSE", split.content);
    // Double backticks are a span too; a span ends with its line.
    try testing.expect(indexOfThinkCloseTag(.text, "see ``</think>`` here", 0) == null);
    try testing.expect(indexOfThinkCloseTag(.text, "a stray ` tick\n</think>x", 0) != null);
    // A fence is not a span, so the close after it is the real one.
    try testing.expect(indexOfThinkCloseTag(.text, "```\ncode\n```</think>x", 0) != null);
    // A closed span is behind the tag.
    try testing.expect(indexOfThinkCloseTag(.text, "the `tag` is done</think>x", 0) != null);
    // A span opens only where its closing run follows on the line: a backtick nothing pairs with is literal.
    try testing.expect(indexOfThinkCloseTag(.text, "a `</think>", 0) != null);
    try testing.expect(indexOfThinkCloseTag(.text, "a `</think>`", 0) == null);
}

test "r173-f-stray-backtick: a backtick no later backtick pairs with hides no think tag" {
    const a = testing.allocator;
    const Case = struct { text: []const u8, opened: bool, reasoning: []const u8, content: []const u8 };
    const cases = [_]Case{
        // The thought's last line holds one stray backtick before its close.
        .{ .text = "<think>use the ` key</think>answer", .opened = false, .reasoning = "use the ` key", .content = "answer" },
        .{ .text = "use the ` key</think>answer", .opened = true, .reasoning = "use the ` key", .content = "answer" },
        .{ .text = "<think>plan\nuse the ` key</think>\nanswer", .opened = false, .reasoning = "plan\nuse the ` key", .content = "answer" },
        // A newline before the close ended it already.
        .{ .text = "<think>use the ` key\n</think>answer", .opened = false, .reasoning = "use the ` key", .content = "answer" },
        // A span a later run closes still hides the tag between the two.
        .{ .text = "a `</think>` b</think>c", .opened = true, .reasoning = "a `</think>` b", .content = "c" },
        .{ .text = "a ``</think>`` b</think>c", .opened = true, .reasoning = "a ``</think>`` b", .content = "c" },
        .{ .text = "a ` b </think> c ` d</think>e", .opened = true, .reasoning = "a ` b </think> c ` d", .content = "e" },
        // A fence is no span, so it pairs with nothing.
        .{ .text = "a ``` ` b</think>c", .opened = true, .reasoning = "a ``` ` b", .content = "c" },
    };
    for (cases) |c| {
        const norm = try normalizeEmbeddedThinkBlocks(.text, a, c.text, c.opened);
        defer if (norm) |n| a.free(n);
        const split = splitThinkBlock(.text, norm orelse c.text, true, c.opened);
        errdefer std.debug.print("\nin={f} reasoning={?s} content={s}\n", .{ std.zig.fmtString(c.text), split.reasoning_content, split.content });
        try testing.expectEqualStrings(c.reasoning, split.reasoning_content orelse "");
        try testing.expectEqualStrings(c.content, split.content);
    }
}

test "CodeSpan: fed a byte at a time, it reads every prefix as the whole-text scan does" {
    const texts = [_][]const u8{ "a `b` c `d", "``x`` `y\nz `", "```\nq\n``` `r", "` ` `", "x ``` y `z", "`a``b`" };
    for (texts) |text| for (0..text.len + 1) |n| {
        var span = CodeSpan{};
        for (text[0..n]) |b| span.feed(&.{b});
        try testing.expectEqual(openCodeSpanStart(text[0..n]), span.openStart());
    };
}

test "ContentStream: a think tag after a backtick waits for its closing backtick or the line's end" {
    const allocator = testing.allocator;
    var content = ContentStream{ .reading = .text };
    defer content.deinit(allocator);
    try content.arrive(allocator, BARE_THINK_CLOSER);
    try testing.expect((try content.ready(allocator, false, false)).?.step.step == .marker);
    try content.arrive(allocator, "say `");
    try testing.expectEqualStrings("say `", (try content.ready(allocator, false, false)).?.step.step.send);
    // The closing backtick arrives: the tag between is text.
    try content.arrive(allocator, BARE_THINK_CLOSER);
    try testing.expect(try content.ready(allocator, false, false) == null);
    try testing.expect(content.waiting());
    try content.arrive(allocator, "` done");
    try testing.expectEqualStrings(BARE_THINK_CLOSER, (try content.ready(allocator, false, false)).?.step.step.send);
    try testing.expectEqualStrings("` done", (try content.ready(allocator, false, false)).?.step.step.send);
    try testing.expect(try content.ready(allocator, false, false) == null);
    // A stray backtick: the line's end makes the tag structure, and the opener after it opens a thought.
    try content.arrive(allocator, " a `");
    try testing.expectEqualStrings(" a `", (try content.ready(allocator, false, false)).?.step.step.send);
    try content.arrive(allocator, BARE_THINK_OPENER);
    try content.arrive(allocator, "plan\n");
    try testing.expectEqualStrings(BARE_THINK_OPENER, (try content.ready(allocator, false, false)).?.opens);
    const rest = content.takeWaiting();
    try testing.expectEqualStrings("plan\n", rest.bytes);
    try testing.expectEqual(@as(usize, 1), rest.tokens);
    try testing.expect(!content.waiting());
    // Subsequent arrival reclaims the drained queue without keeping stale bytes.
    content.endPart();
    try content.arrive(allocator, "after");
    try testing.expectEqual(@as(usize, 0), content.head);
    try testing.expectEqualStrings("\nafter", (try content.ready(allocator, false, false)).?.step.step.send);
}

test "ContentStream: a tag that waits when the reply ends is read as the whole reply reads it" {
    const allocator = testing.allocator;
    var content = ContentStream{ .reading = .text };
    defer content.deinit(allocator);
    try content.arrive(allocator, "say `");
    _ = try content.ready(allocator, false, false);
    try content.arrive(allocator, BARE_THINK_CLOSER);
    try content.arrive(allocator, "x");
    try testing.expect(try content.ready(allocator, false, false) == null);
    try testing.expect((try content.ready(allocator, false, true)).?.step.step == .marker);
    try testing.expectEqualStrings("x", (try content.ready(allocator, false, true)).?.step.step.send);
    // A tag a stream's thought arm opens never reaches this arm's marker.
    var tools = ContentStream{ .reading = .text, .opens_thoughts = false };
    defer tools.deinit(allocator);
    try tools.arrive(allocator, BARE_THINK_OPENER);
    try testing.expect((try tools.ready(allocator, false, false)).?.step.step == .marker);
}

test "ContentStream: parts around a thought are trimmed and joined by one newline" {
    const allocator = testing.allocator;
    var content = ContentStream{ .reading = .text };
    defer content.deinit(allocator);
    try testing.expect((try content.deliver(allocator, "\n\n")) == .drop);
    try testing.expectEqualStrings("A", (try content.deliver(allocator, "A")).send);
    try testing.expect((try content.deliver(allocator, " ")) == .hold);
    try testing.expect((try content.deliver(allocator, "\n")) == .hold);
    content.endPart();
    try testing.expect((try content.deliver(allocator, "\n")) == .drop);
    try testing.expectEqualStrings("\nB", (try content.deliver(allocator, "B")).send);
    try testing.expect((try content.deliver(allocator, " ")) == .hold);
    try testing.expectEqualStrings(" C", (try content.deliver(allocator, "C")).send);
    try testing.expect((try content.deliver(allocator, "\n")) == .hold);
    try testing.expectEqualStrings("\n", try content.finish(testing.allocator, false));
}

test "ContentStream: a token's trailing whitespace waits, and a trimmed tail never ships" {
    const allocator = testing.allocator;
    var content = ContentStream{ .reading = .text };
    defer content.deinit(allocator);
    try testing.expectEqualStrings("Checking.", (try content.deliver(allocator, "Checking.\n\n")).send);
    try testing.expectEqualStrings("\n\nNext", (try content.deliver(allocator, "Next")).send);
    try testing.expectEqualStrings("end", (try content.deliver(allocator, "end \n")).send);
    try testing.expectEqualStrings("", try content.finish(testing.allocator, true));
    try testing.expectEqualStrings("", try content.finish(testing.allocator, false));
    try testing.expectEqualStrings("more", (try content.deliver(allocator, "more \n")).send);
    try testing.expectEqualStrings(" \n", try content.finish(testing.allocator, false));
}

test "ThoughtJoin: a later thought's first delta follows one blank line" {
    var join = ThoughtJoin{};
    try testing.expectEqualStrings("", join.lead("t"));
    try testing.expectEqualStrings("", join.lead("u"));
    join.close();
    try testing.expectEqualStrings("", join.lead(""));
    join.close();
    try testing.expectEqualStrings("\n\n", join.lead("v"));
    try testing.expectEqualStrings("", join.lead("w"));
    try testing.expectEqualStrings("w", join.cutTail("w\n "));
    try testing.expectEqualStrings("w\n", (ThoughtJoin{}).cutTail("w\n"));
}

test "normalizeEmbeddedThinkBlocks: a thought re-opened and cut by the end of the reply is reasoning" {
    const merged = (try normalizeEmbeddedThinkBlocks(.text, testing.allocator, "<think>t</think>A\n<think>\nu", false)).?;
    defer testing.allocator.free(merged);
    const split = splitThinkBlock(.text, merged, true, false);
    try testing.expectEqualStrings("t\n\nu", split.reasoning_content.?);
    try testing.expectEqualStrings("A", split.content);
}

test "normalizeEmbeddedThinkBlocks: prompt-opened thought quoting an unclosed opener still merges a later think block" {
    const a = testing.allocator;
    for ([_]Reading{ .token, .call_token, .dsml }) |reading| {
        const raw = try std.mem.concat(a, u8, &.{ "quote <|tool_call> here", reading.close(), "A", reading.open(), "second", reading.close(), "B" });
        defer a.free(raw);
        const merged = (try normalizeEmbeddedThinkBlocks(reading, a, raw, true)) orelse return error.ExpectedNormalization;
        defer a.free(merged);
        const split = splitThinkBlock(reading, merged, true, true);
        try testing.expectEqualStrings("quote <|tool_call> here\n\nsecond", split.reasoning_content.?);
        try testing.expectEqualStrings("A\nB", split.content);
    }
}

test "trimTrailingThinkClosers: a closer after a backtick nothing pairs with is a closer" {
    try testing.expectEqualStrings("Use `", trimTrailingThinkClosers(.text, "Use `</think>"));
    try testing.expectEqualStrings("Use `x`", trimTrailingThinkClosers(.text, "Use `x`</think>\n</think>"));
}

test "a visible answer quoting a think block in a code span stays one answer" {
    // The answer after a closed thought writes the tags it was asked not to; they are text, not a second thought.
    const answer = "Reading `<think>plan A</think>Done` gives plan A and Done.";
    try testing.expect(indexOfThinkOpenTag(.text, answer, 0) == null);
    try testing.expect(try normalizeEmbeddedThinkBlocks(.text, testing.allocator, answer, false) == null);
    // The same tags outside a span still open and close a thought.
    try testing.expect(indexOfThinkOpenTag(.text, "Answer.\n<think>plan A</think>Done", 0) != null);
    const merged = (try normalizeEmbeddedThinkBlocks(.text, testing.allocator, "Answer.\n<think>plan A</think>Done", false)).?;
    defer testing.allocator.free(merged);
    try testing.expectEqualStrings("<think>\nplan A</think>\nAnswer.\nDone", merged);
}

test "openThoughtFlush: an open code span waits so the tag inside it stays quoted" {
    // `` ` `` + `<think>x` arrived: the span's backtick must still be in the buffer when `</think>` lands.
    const open = openThoughtFlush(.text, "the string `<think>plan", false);
    try testing.expectEqual(@as(usize, 0), open.skip);
    try testing.expectEqual(@as(usize, "the string ".len), open.ship);
    // A run of backticks may still grow; a closed span ships.
    try testing.expectEqual(@as(usize, "word ".len), openThoughtFlush(.text, "word `", false).ship);
    try testing.expectEqual(@as(usize, "word `x`y".len), openThoughtFlush(.text, "word `x`y", false).ship);
    // A line break ends the span.
    try testing.expectEqual(@as(usize, "a ` b\nc".len), openThoughtFlush(.text, "a ` b\nc", false).ship);
}

test "split content: text without think tags passes through" {
    try testing.expectEqualStrings("Hello world", splitThinkBlock(.text, "Hello world", true, false).content);
}

test "splitThinkBlock with complete think block" {
    const result = splitThinkBlock(.text, "<think>reasoning here</think>answer here", false, false);
    try testing.expectEqualStrings("reasoning here", result.reasoning_content.?);
    try testing.expectEqualStrings("answer here", result.content);
}

test "splitThinkBlock with empty reasoning" {
    const result = splitThinkBlock(.text, "<think>\n\n</think>\n\nactual content", false, false);
    try testing.expect(result.reasoning_content == null);
    try testing.expectEqualStrings("actual content", result.content);
}

test "splitThinkBlock thinking=true no close tag, literal opener present" {
    // Model entered thinking but ran out of tokens before closing.
    const result = splitThinkBlock(.text, "<think>partial reasoning", true, false);
    try testing.expectEqualStrings("partial reasoning", result.reasoning_content.?);
    try testing.expectEqualStrings("", result.content);
}

test "splitThinkBlock thinking=true no close tag, template-opened block" {
    // Qwen 3.6 truncated-thinking leak (regression): the chat template injects
    // `<think>\n` into the generation prompt, so the model's output starts
    // INSIDE the think block with no literal opener. If generation stops
    // (length) before `</think>`, every token so far is reasoning — it must
    // land in reasoning_content, never in content. Matches the streaming path.
    const result = splitThinkBlock(.text, "The user wants 17*23. Let me compute", true, true);
    try testing.expectEqualStrings("The user wants 17*23. Let me compute", result.reasoning_content.?);
    try testing.expectEqualStrings("", result.content);
}

test "splitThinkBlock thinking=true no close tag, no opener, template did NOT open" {
    // Gemma-style direct answer: thinking enabled but the template injects no
    // opener and the model answered without a thought channel. The answer must
    // stay visible as content.
    const result = splitThinkBlock(.text, "It is currently 8:15 AM PDT.", true, false);
    try testing.expect(result.reasoning_content == null);
    try testing.expectEqualStrings("It is currently 8:15 AM PDT.", result.content);
}

test "splitThinkBlock template-opened block with close tag still splits" {
    // Normal Qwen 3.6 round: no literal opener (template-injected), close tag
    // present — reasoning before it, content after.
    const result = splitThinkBlock(.text, "compute 340+51=391</think>\n\n391.", true, true);
    try testing.expectEqualStrings("compute 340+51=391", result.reasoning_content.?);
    try testing.expectEqualStrings("391.", result.content);
}

test "splitThinkBlock thinking=false no tags" {
    const result = splitThinkBlock(.text, "just content", false, false);
    try testing.expect(result.reasoning_content == null);
    try testing.expectEqualStrings("just content", result.content);
}

test "splitThinkBlock strips think prefix in thinking mode" {
    const result = splitThinkBlock(.text, "<think>my reasoning", true, false);
    try testing.expectEqualStrings("my reasoning", result.reasoning_content.?);
    try testing.expectEqualStrings("", result.content);
}

test "promptTailOpensThink detects template-injected opener" {
    // Qwen 3.6 generation prompt tail with thinking on
    try testing.expect(promptTailOpensThink("<|im_start|>assistant\n<think>\n"));
    try testing.expect(promptTailOpensThink("<|im_start|>assistant\n<think>"));
    // Thinking off renders a CLOSED empty block — must not match
    try testing.expect(!promptTailOpensThink("<|im_start|>assistant\n<think>\n\n</think>\n\n"));
    // Gemma 4 prompt tail (no injected opener)
    try testing.expect(!promptTailOpensThink("<|turn>model\n"));
    try testing.expect(!promptTailOpensThink(""));
}

test "promptThinkTailClass resolves bare and plain tails" {
    try testing.expectEqual(ThinkTailClass.bare, promptThinkTailClass("<|im_start|>assistant\n<think>\n"));
    try testing.expectEqual(ThinkTailClass.none, promptThinkTailClass("<think:opensource>"));
    try testing.expectEqual(ThinkTailClass.none, promptThinkTailClass("<|im_start|>assistant\n"));
    try testing.expectEqual(ThinkTailClass.none, promptThinkTailClass("<|start|>assistant"));
    try testing.expectEqual(ThinkTailClass.none, promptThinkTailClass(""));
    try testing.expectEqual(ThinkTailClass.none, promptThinkTailClass("<think"));
}

test "endsWithPartialThinkOpen holds back partial opener tails (pi GGUF leak repro)" {
    // The exact failure shape: `<|channel>` flushed as content before
    // "thought" arrived; the buffer tail was a partial opener at every step.
    try testing.expect(endsWithPartialThinkOpen(.text, "prose ends here.<|channel>"));
    try testing.expect(endsWithPartialThinkOpen(.text, "prose ends here.<|chan"));
    try testing.expect(endsWithPartialThinkOpen(.text, "prose ends here.<|channel>thoug"));
    try testing.expect(endsWithPartialThinkOpen(.text, "prose <"));
    try testing.expect(endsWithPartialThinkOpen(.text, "prose <think"));
    try testing.expect(endsWithPartialThinkOpen(.text, "<th"));
    // Prose and HTML-ish tags keep flowing.
    try testing.expect(!endsWithPartialThinkOpen(.text, "just prose."));
    try testing.expect(!endsWithPartialThinkOpen(.text, "prose <table"));
    try testing.expect(!endsWithPartialThinkOpen(.text, "a > b"));
    try testing.expect(!endsWithPartialThinkOpen(.text, ""));
    // Token readings emit think openers as one special token and never open channels.
    for ([_]Reading{ .token, .call_token, .dsml }) |r| {
        try testing.expect(!endsWithPartialThinkOpen(r, "prose ends here.<|channel>"));
        try testing.expect(!endsWithPartialThinkOpen(r, "prose <think"));
        try testing.expect(!endsWithPartialThinkOpen(r, "<think"));
    }
}

test "streamThinkGateScan ignores stray closers in prose after think_closed before a reopened thought" {
    // In `.text`, a stray closer followed by a partial or real opener must hold until a closer AFTER that opener.
    var scan: ThinkScan = .{ .reading = .text };
    try testing.expectEqual(StreamThinkGate.flush_text, streamThinkGateScan("391</think>", true, true, true, &scan));
    try testing.expectEqual(StreamThinkGate.hold_thinking, streamThinkGateScan("391</think> Use <think", true, true, true, &scan));
    try testing.expectEqual(StreamThinkGate.hold_thinking, streamThinkGateScan("391</think> Use <think>second", true, true, true, &scan));
    try testing.expectEqual(StreamThinkGate.split_think, streamThinkGateScan("391</think> Use <think>second</think>", true, true, true, &scan));
    // Same with Gemma channel markers in `.text`.
    var ch_scan: ThinkScan = .{ .reading = .text };
    try testing.expectEqual(StreamThinkGate.flush_text, streamThinkGateScan("391<channel|>", true, true, true, &ch_scan));
    try testing.expectEqual(StreamThinkGate.hold_thinking, streamThinkGateScan("391<channel|> Use <|channel>", true, true, true, &ch_scan));
    try testing.expectEqual(StreamThinkGate.hold_thinking, streamThinkGateScan("391<channel|> Use <|channel>thought\np", true, true, true, &ch_scan));
    try testing.expectEqual(StreamThinkGate.split_think, streamThinkGateScan("391<channel|> Use <|channel>thought\np<channel|>", true, true, true, &ch_scan));
}

test "splitThinkBlock with think block before tool call" {
    const text = "<think>I need to call the calculator</think>\n<tool_call>\n{\"name\": \"calc\", \"arguments\": {\"a\": 5}}\n</tool_call>";
    const result = splitThinkBlock(.text, text, false, false);
    try testing.expectEqualStrings("I need to call the calculator", result.reasoning_content.?);
    // `content` is VISIBLE text, so the call block is cut: parseToolCalls runs
    // on the raw output, and whatever it leaves behind is markup the client
    // must never render.
    try testing.expectEqualStrings("", result.content);
    // The keeping-markup variant is what the one parse-from-content caller
    // (/v1/messages non-streaming) uses, and it still hands over the block.
    const raw = splitThinkBlockKeepingMarkup(.text, text, false, false);
    try testing.expect(std.mem.startsWith(u8, raw.content, "<tool_call>"));
}

test "splitThinkBlock with think block before regular content" {
    const text = "<think>Let me think about this</think>\n\nThe answer is 42.";
    const result = splitThinkBlock(.text, text, false, false);
    try testing.expectEqualStrings("Let me think about this", result.reasoning_content.?);
    try testing.expectEqualStrings("The answer is 42.", result.content);
}

test "splitThinkBlock with empty think block" {
    const text = "<think>\n\n</think>\n\nJust content here.";
    const result = splitThinkBlock(.text, text, false, false);
    try testing.expect(result.reasoning_content == null);
    try testing.expectEqualStrings("Just content here.", result.content);
}

test "splitThinkBlock no think tags with tool call" {
    const text = "<tool_call>\n{\"name\": \"search\", \"arguments\": {}}\n</tool_call>";
    const result = splitThinkBlock(.text, text, false, false);
    try testing.expect(result.reasoning_content == null);
    try testing.expectEqualStrings("", result.content);
    try testing.expectEqualStrings(text, splitThinkBlockKeepingMarkup(.text, text, false, false).content);
}

test "split content: Gemma 4 channel tags never reach content" {
    try testing.expectEqualStrings("Hello", splitThinkBlock(.text, "<|channel>thought\nreasoning here<channel|>Hello", true, false).content);
    try testing.expectEqualStrings("Hello", splitThinkBlock(.text, "<|channel>thought\nreasoning<channel|>\nHello", true, false).content);
    try testing.expectEqualStrings("", splitThinkBlock(.text, "<|channel>thought\nstill thinking...", true, false).content);
}

test "splitThinkBlock Gemma 4 channel tags" {
    const result = splitThinkBlock(.text, "<|channel>thought\nmy reasoning<channel|>answer here", false, false);
    try testing.expectEqualStrings("my reasoning", result.reasoning_content.?);
    try testing.expectEqualStrings("answer here", result.content);
}

test "splitThinkBlock Gemma 4 thinking in progress" {
    const result = splitThinkBlock(.text, "<|channel>thought\npartial reasoning", true, false);
    try testing.expectEqualStrings("partial reasoning", result.reasoning_content.?);
    try testing.expectEqualStrings("", result.content);
}

test "splitThinkBlock truncated mid-thinking does not leak channel tag" {
    // Truncation regression: the model emitted the Gemma 4 *content* channel
    // opener (`<|channel>\n…`) directly — no thought block and no `<channel|>`
    // close — then hit the output cap. The raw `<|channel>` control tag must
    // never reach visible content (it used to leak straight through).
    {
        const r = splitThinkBlock(.text, "<|channel>\nThe answer is 42.", true, false);
        try testing.expect(r.reasoning_content == null);
        try testing.expectEqualStrings("The answer is 42.", r.content);
    }
    // Bare dangling opener (cut off right after the tag) → nothing visible.
    {
        const r = splitThinkBlock(.text, "<|channel>", true, false);
        try testing.expectEqualStrings("", r.content);
    }
    {
        const r = splitThinkBlock(.text, "<|channel>\n", true, false);
        try testing.expectEqualStrings("", r.content);
    }
    // The template-injected-but-no-tags case must still pass through untouched.
    {
        const r = splitThinkBlock(.text, "It is currently 8:15 AM PDT.", true, false);
        try testing.expect(r.reasoning_content == null);
        try testing.expectEqualStrings("It is currently 8:15 AM PDT.", r.content);
    }
}

test "splitThinkBlock trailing unclosed thought opener does not leak (Gemma 12B pi regression)" {
    // Gemma 4 12B answers in prose, then opens a NEW thought channel right
    // before the turn ends (its known channel-thought tail behavior). The raw
    // `<|channel>thought` opener — and any unclosed thought text after it —
    // must never reach visible content; pi rendered the literal tag to users.
    {
        // Bare trailing opener, nothing after.
        const r = splitThinkBlock(.text, "Here is the design.\n<|channel>thought", true, false);
        try testing.expectEqualStrings("Here is the design.", r.content);
        try testing.expect(r.reasoning_content == null);
    }
    {
        // Trailing opener with unclosed thought text → thought is reasoning.
        const r = splitThinkBlock(.text, "Here is the design.\n<|channel>thought\nI should now write the file", true, false);
        try testing.expectEqualStrings("Here is the design.", r.content);
        try testing.expectEqualStrings("I should now write the file", r.reasoning_content.?);
    }
    {
        // Same shape for the <think> family.
        const r = splitThinkBlock(.text, "Done.\n<think>wait, maybe I", true, false);
        try testing.expectEqualStrings("Done.", r.content);
        try testing.expectEqualStrings("wait, maybe I", r.reasoning_content.?);
    }
}

test "split content: trailing unclosed thought opener does not leak" {
    // The visible text must be truncated at a trailing unclosed opener (the
    // tag and dangling thought are reasoning, never content).
    try testing.expectEqualStrings("Here is the design.", splitThinkBlock(.text, "Here is the design.\n<|channel>thought", true, false).content);
    try testing.expectEqualStrings("Here is the design.", splitThinkBlock(.text, "Here is the design.\n<|channel>thought\nI should now write", true, false).content);
    try testing.expectEqualStrings("Done.", splitThinkBlock(.text, "Done.\n<think>hmm", true, false).content);
}

test "trimLeakedToolMarkup cuts at the first unparsed tool-call opener" {
    // Untouched when there is no marker (the overwhelmingly common case —
    // the returned slice must be the input itself, not a trimmed copy).
    try testing.expectEqualStrings("plain prose", trimLeakedToolMarkup(.text, "plain prose"));
    try testing.expectEqualStrings("ends in a tag <b>", trimLeakedToolMarkup(.text, "ends in a tag <b>"));

    // Every wrapper family cuts, and the trailing whitespace before the
    // marker goes with it.
    try testing.expectEqualStrings("Done.", trimLeakedToolMarkup(.text, "Done.\n\n<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"x\">"));
    try testing.expectEqualStrings("Done.", trimLeakedToolMarkup(.text, "Done.\n<|tool_call>{}"));
    try testing.expectEqualStrings("Done.", trimLeakedToolMarkup(.text, "Done.\n<tool_call>{}"));
    try testing.expectEqualStrings("Done.", trimLeakedToolMarkup(.text, "Done.\n<tool_calls>"));

    // A marker with nothing before it leaves nothing behind — a bare marker
    // is not an answer (live: DSV4 answered a question and then emitted a
    // lone `<｜DSML｜` with no call behind it).
    try testing.expectEqualStrings("", trimLeakedToolMarkup(.text, "\n\n<｜DSML｜\n"));

    // Earliest marker wins when several families appear.
    try testing.expectEqualStrings("a", trimLeakedToolMarkup(.text, "a<tool_call>b<｜DSML｜c"));
}

test "in-thought tool markup never rides out as reasoning" {
    // Live 2026-08-01 (DeepSeek-V4-Flash-0731 agent session): the model
    // emitted a complete DSML call INSIDE its think block, closed the block,
    // then issued a different call in content. parseToolCalls works on the
    // post-think text, so the in-thought call is deliberately skipped — but
    // it rode out verbatim in reasoning_content, and the client round-tripped
    // it into every later prompt.
    const raw = "Let me check the directory.<｜DSML｜tool_calls>\n" ++
        "<｜DSML｜invoke name=\"listFiles\">\n" ++
        "<｜DSML｜parameter name=\"path\" string=\"true\">quake</｜DSML｜parameter>\n" ++
        "</｜DSML｜invoke>\n</｜DSML｜tool_calls></think>I'll build it.";
    const split = splitThinkBlock(.text, raw, true, true);
    try testing.expectEqualStrings("Let me check the directory.", split.reasoning_content.?);
    try testing.expectEqualStrings("I'll build it.", split.content);

    // Reasoning that is NOTHING but markup reports no reasoning at all.
    const only_markup = splitThinkBlock(.text, "<｜DSML｜tool_calls>\n</｜DSML｜tool_calls></think>answer", true, true);
    try testing.expectEqual(@as(?[]const u8, null), only_markup.reasoning_content);
    try testing.expectEqualStrings("answer", only_markup.content);
}

test "a tool marker split across tokens is only visible once concatenated" {
    // The streaming tools flush holds a tail that looked like a tool call and
    // ships it when nothing parses. DSV4 spells the DSML marker as `<` then
    // `｜DSML｜` (two tokens), so a per-token filter sees neither piece as a
    // marker and both went out as visible content (live 2026-08-01). The
    // flush concatenates first for exactly this reason.
    const pieces = [_][]const u8{ "My name is", "<", "｜DSML｜", "\n" };
    var joined: [64]u8 = undefined;
    var n: usize = 0;
    for (pieces) |p| {
        @memcpy(joined[n .. n + p.len], p);
        n += p.len;
    }
    for (pieces) |p| try testing.expectEqualStrings(p, trimLeakedToolMarkup(.text, p));
    try testing.expectEqualStrings("My name is", trimLeakedToolMarkup(.text, joined[0..n]));
}

test "splitThinkBlock re-opened thought opener right after close does not leak" {
    // 2026-06-19 live regression (gemma-4): the model closed its thought
    // channel and IMMEDIATELY re-opened a fresh one with nothing between, then
    // the turn ended. The leading-strip consumed the first closed block,
    // leaving the bare re-opened opener at pos 0 of the remainder — it must
    // still vanish, and `<|channel>thought` must never be mis-stripped as a
    // CONTENT channel (`<|channel>`), which leaked a glued "thought".
    {
        const r = splitThinkBlock(.text, "<|channel>thought\nLet me plan.<channel|>\n<|channel>thought\n", true, false);
        try testing.expectEqualStrings("", r.content);
        try testing.expectEqualStrings("Let me plan.", r.reasoning_content.?);
    }
    {
        // <think> family equivalent.
        const r = splitThinkBlock(.text, "<think>plan</think>\n<think>", true, false);
        try testing.expectEqualStrings("", r.content);
    }
    {
        // Content BETWEEN the close and the re-open must survive the cut.
        const r = splitThinkBlock(.text, "<|channel>thought\nPlan.<channel|>\nReady.<|channel>thought\n", true, false);
        try testing.expectEqualStrings("Ready.", r.content);
    }
}

test "split content: re-opened thought opener right after close does not leak" {
    // Same regression, content side — this is the exact form that reached
    // chat-history.json (`<|channel>thought\n` as the whole content).
    try testing.expectEqualStrings("", splitThinkBlock(.text, "<|channel>thought\nLet me plan.<channel|>\n<|channel>thought\n", true, false).content);
    try testing.expectEqualStrings("Ready.", splitThinkBlock(.text, "<|channel>thought\nPlan.<channel|>\nReady.<|channel>thought\n", true, false).content);
    try testing.expectEqualStrings("", splitThinkBlock(.text, "<think>plan</think>\n<think>", true, false).content);
}

test "renderChatTemplate: the Flash-Next template renders its own efforts and thinking-off (hermetic)" {
    // The template answers thinking-off with a CLOSED `<think>\n\n</think>\n\n`
    // and no reasoning-instructions preamble (its effort validation lives INSIDE
    // the thinking-on branch), so thinking-off must not be forced onto the
    // thinking-on arm. The effort mapping is keyed on `'xhigh'`: the template
    // raises on OpenAI's "high".
    const allocator = testing.allocator;
    const tpl = @embedFile("fixtures/qwen38_flash_next_chat_template.jinja");

    var config = ChatConfig{
        .chat_template = tpl,
        .bos_token = null,
        .eos_token = "<|im_end|>",
        .add_bos_token = false,
        .allocator = allocator,
    };

    const tools_json =
        \\[{"type":"function","function":{"name":"get_time","description":"Get time","parameters":{"type":"object","properties":{"timezone":{"type":"string"}},"required":["timezone"]}}}]
    ;
    const messages = [_]Message{
        .{ .role = "user", .content = "What time is it?" },
    };

    // Thinking ON is unchanged: OpenAI's "high" still has to become this
    // family's "xhigh" or the render raises and silently falls back.
    {
        const rendered = try renderChatTemplate(allocator, &messages, &config, tools_json, null, true, "high", false);
        defer allocator.free(rendered);
        try testing.expect(std.mem.indexOf(u8, rendered, "Reasoning effort is set to xhigh.") != null);
        try testing.expect(std.mem.indexOf(u8, rendered, "You have access to the following functions:") != null);
        try testing.expect(std.mem.endsWith(u8, rendered, "<|im_start|>assistant\n<think>\n"));
        try testing.expect(promptTailOpensThink(rendered));
    }
    // Absent client effort takes OUR default (low), not the template's xhigh.
    {
        const rendered = try renderChatTemplate(allocator, &messages, &config, tools_json, null, true, null, false);
        defer allocator.free(rendered);
        try testing.expect(std.mem.indexOf(u8, rendered, "Reasoning effort is set to low.") != null);
        try testing.expect(std.mem.indexOf(u8, rendered, "set to xhigh") == null);
    }
    // "medium" injects no preamble.
    {
        const med = try renderChatTemplate(allocator, &messages, &config, tools_json, null, true, "medium", false);
        defer allocator.free(med);
        try testing.expect(std.mem.indexOf(u8, med, "Reasoning effort is set to") == null);
        try testing.expect(std.mem.indexOf(u8, med, "You have access to the following functions:") != null);
    }
    // A tool round renders through the template's own call and response markup.
    {
        const tc = [_]ToolCall{.{ .id = "tc_0", .name = "get_time", .arguments = "{\"timezone\": \"UTC\"}" }};
        const round = [_]Message{
            .{ .role = "user", .content = "What time is it?" },
            .{ .role = "assistant", .content = "", .tool_calls = &tc },
            .{ .role = "tool", .content = "12:34 UTC", .tool_call_id = "tc_0" },
        };
        const rendered = try renderChatTemplate(allocator, &round, &config, tools_json, null, true, null, false);
        defer allocator.free(rendered);
        try testing.expect(std.mem.indexOf(u8, rendered, "<function=get_time>") != null);
        try testing.expect(std.mem.indexOf(u8, rendered, "<parameter=timezone>\nUTC\n</parameter>") != null);
        try testing.expect(std.mem.indexOf(u8, rendered, "<tool_response>\n12:34 UTC\n</tool_response>") != null);
    }
    // Thinking OFF renders the template's OWN no-think prompt: closed block,
    // no reasoning preamble, and nothing appended after it.
    {
        const rendered = try renderChatTemplate(allocator, &messages, &config, tools_json, null, false, null, false);
        defer allocator.free(rendered);
        try testing.expect(std.mem.indexOf(u8, rendered, "Reasoning effort is set to") == null);
        try testing.expect(std.mem.indexOf(u8, rendered, "You have access to the following functions:") != null);
        try testing.expect(std.mem.endsWith(u8, rendered, "<|im_start|>assistant\n<think>\n\n</think>\n\n"));
        try testing.expect(!promptTailOpensThink(rendered));
    }
}

test "streamShouldBufferForTools: empty + plain prose" {
    try testing.expect(!streamShouldBufferForTools(.text, ""));
    try testing.expect(!streamShouldBufferForTools(.text, "hello world"));
    try testing.expect(!streamShouldBufferForTools(.text, "Let me look at this."));
}

test "streamShouldBufferForTools: trailing partial prefixes of <tool" {
    // The exact regression from the screenshot: model emits `<tool` as a
    // single BPE token, server must buffer instead of streaming it as
    // content (so the next token can either complete the open or be flushed
    // together as harmless prose).
    try testing.expect(streamShouldBufferForTools(.text, "<"));
    try testing.expect(streamShouldBufferForTools(.text, "<t"));
    try testing.expect(streamShouldBufferForTools(.text, "<to"));
    try testing.expect(streamShouldBufferForTools(.text, "<too"));
    try testing.expect(streamShouldBufferForTools(.text, "<tool"));
    try testing.expect(streamShouldBufferForTools(.text, "Let me look at the CLI help:\n<tool"));
}

test "streamShouldBufferForTools: trailing partial prefixes of <|tool_call" {
    try testing.expect(streamShouldBufferForTools(.text, "<|"));
    try testing.expect(streamShouldBufferForTools(.text, "<|t"));
    try testing.expect(streamShouldBufferForTools(.text, "<|too"));
    try testing.expect(streamShouldBufferForTools(.text, "<|tool"));
    try testing.expect(streamShouldBufferForTools(.text, "<|tool_"));
    try testing.expect(streamShouldBufferForTools(.text, "<|tool_c"));
    try testing.expect(streamShouldBufferForTools(.text, "<|tool_cal"));
}

test "streamShouldBufferForTools: bare <tool> open (DSV4)" {
    try testing.expect(streamShouldBufferForTools(.text, "<tool>"));
    try testing.expect(streamShouldBufferForTools(.text, "<tool>{\"name\":\"shell\""));
    try testing.expect(streamShouldBufferForTools(.text, "<tool name=\"shell\">"));
    try testing.expect(streamShouldBufferForTools(.text, "hello <tool>{}"));
}

test "streamShouldBufferForTools: canonical <tool_call*> opens" {
    try testing.expect(streamShouldBufferForTools(.text, "<tool_call>"));
    try testing.expect(streamShouldBufferForTools(.text, "<tool_call>{\"name\":"));
    try testing.expect(streamShouldBufferForTools(.text, "<tool_calls>"));
    try testing.expect(streamShouldBufferForTools(.text, "<tool_request>"));
    try testing.expect(streamShouldBufferForTools(.text, "prose first then <tool_call>"));
}

test "streamShouldBufferForTools: Gemma 4 <|tool_call" {
    try testing.expect(streamShouldBufferForTools(.text, "<|tool_call>"));
    try testing.expect(streamShouldBufferForTools(.text, "hello <|tool_call name=\"x\">"));
}

test "streamShouldBufferForTools: false positives — <toolkit> etc." {
    // `<toolkit>` and `<toolbar>` have `<tool` as a prefix but the char
    // after is `k` / `b` — not a tag terminator. Must NOT buffer.
    try testing.expect(!streamShouldBufferForTools(.text, "here is <toolkit>"));
    try testing.expect(!streamShouldBufferForTools(.text, "here is <toolbar>"));
    try testing.expect(!streamShouldBufferForTools(.text, "HTML: <toolset>"));
    // But a later real `<tool>` should still trip detection:
    try testing.expect(streamShouldBufferForTools(.text, "HTML: <toolset> then <tool>{"));
}

test "streamShouldBufferForTools: raw JSON shape" {
    try testing.expect(streamShouldBufferForTools(.text, "{\"name\":\"shell\",\"arguments\":{}}"));
    try testing.expect(streamShouldBufferForTools(.text, "{\"name\":\"shell\""));
    // JSON without `"name"` shouldn't false-trigger; a `{` that may still grow into `{"name"` waits, as the whole reply
    // cuts the call's JSON from the content.
    try testing.expect(streamShouldBufferForTools(.text, "{"));
    try testing.expect(streamShouldBufferForTools(.text, "{\"na"));
    try testing.expect(!streamShouldBufferForTools(.text, "{\"foo\":1}"));
}

test "streamThinkGate: template-opened thinking holds tag-free prose" {
    // The Claude Code leak class: with thinking on and the opener injected by
    // the template, the model's prose has NO tags — it must still be held,
    // never flushed as visible text.
    try testing.expectEqual(StreamThinkGate.hold_thinking, streamThinkGate(.text, "The user is asking about their system specs.", true, false));
    // …and split exactly when the close tag arrives.
    try testing.expectEqual(StreamThinkGate.split_think, streamThinkGate(.text, "The user is asking.\n</think>\n\nI don't have direct access.", true, false));
}

test "streamThinkGate: after the split, prose flushes (hidden-answer guard)" {
    try testing.expectEqual(StreamThinkGate.flush_text, streamThinkGate(.text, "The visible answer streams normally.", true, true));
}

test "streamThinkGate: explicit openers hold even with thinking off or closed" {
    try testing.expectEqual(StreamThinkGate.hold_thinking, streamThinkGate(.text, "Sure.<|channel>thought\nlet me reconsider", true, true));
    try testing.expectEqual(StreamThinkGate.hold_thinking, streamThinkGate(.text, "<think>hmm", false, false));
    try testing.expectEqual(StreamThinkGate.split_think, streamThinkGate(.text, "<|channel>thought\nplan<channel|>done", false, false));
}

test "streamThinkGate: partial opener at the buffer tail holds" {
    try testing.expectEqual(StreamThinkGate.hold_thinking, streamThinkGate(.text, "The answer is 391.\n<|channel>", false, false));
    try testing.expectEqual(StreamThinkGate.hold_thinking, streamThinkGate(.text, "Done. <thi", false, false));
}

test "streamThinkGate: plain prose with thinking off flushes" {
    try testing.expectEqual(StreamThinkGate.flush_text, streamThinkGate(.text, "17 × 23 = 391.", false, false));
}

test "streamThinkGate: a prompt-opened block is held even with thinking OFF" {
    // LFM2.5 renders `…assistant\n<think>` UNCONDITIONALLY — there is no
    // enable_thinking branch in its template, so the model always reasons and
    // the opener is never in the OUTPUT. The gate saw tag-free prose with
    // thinking off and flushed the entire chain-of-thought as the answer
    // (live 2026-08-04, streaming only — non-streaming strips it because the
    // `</think>` is present by the time the text is split).
    //
    // Whether the prompt ends inside a think block is a fact about the
    // RENDERED BYTES, not about our request flag, which is why it needs its
    // own argument rather than riding `enable_thinking`.
    try testing.expectEqual(StreamThinkGate.hold_thinking, streamThinkGate2(.text, "The user wants me to say hi in 5 words.", false, false, true));
    try testing.expectEqual(StreamThinkGate.split_think, streamThinkGate2(.text, "The user wants 5 words.</think>Hi there, how are you?", false, false, true));

    // Containment, both directions. Same buffers with the prompt flag FALSE
    // behave exactly as before — every other family's template renders the
    // closed `<think></think>` signature (or no tag) when thinking is off, so
    // `promptTailOpensThink` is false for them and this term can never fire.
    try testing.expectEqual(StreamThinkGate.flush_text, streamThinkGate2(.text, "The user wants me to say hi in 5 words.", false, false, false));
    // And once the block has closed, a prompt-opened flag must not re-hold the
    // visible answer — that would hide every reply after the first.
    try testing.expectEqual(StreamThinkGate.flush_text, streamThinkGate2(.text, "Hi there, how are you?", false, true, true));
}

test "unstreamedReasoning: only the remainder, and never a resend" {
    try testing.expectEqualStrings("cde", unstreamedReasoning("abcde", 2).?);
    try testing.expectEqualStrings("abcde", unstreamedReasoning("abcde", 0).?);
    // Nothing new since the last delta.
    try testing.expect(unstreamedReasoning("abcde", 5) == null);
    // The split SHRANK (a tool marker appeared mid-thought and the leaked-markup
    // cut took the tail). Deltas cannot be retracted, so send nothing more —
    // resending from the top would duplicate the whole thought.
    try testing.expect(unstreamedReasoning("ab", 5) == null);
    try testing.expect(unstreamedReasoning("", 0) == null);
}

test "streamTailIsReasoning: an unopened block was content all along" {
    // Gemma 4 with enable_thinking:true answering "391" directly — no opener
    // in the prompt (its template renders a bare `<|turn>model\n`) and none in
    // the output. Streamed, the whole answer arrived as reasoning_content with
    // EMPTY content while non-streaming returned it as content (live
    // 2026-08-04). Content is the correct reading: nothing ever opened.
    try testing.expect(!streamTailIsReasoning(true, false, false));

    // A template-opened block that never closed IS reasoning — the truncated
    // thought must not leak into content (Qwen/LFM2.5 pre-inject the opener).
    try testing.expect(streamTailIsReasoning(true, true, false));
    // A model-emitted opener is the same evidence (Gemma's `<|channel>thought`,
    // a `<think>` the model writes itself), even with no prompt opener.
    try testing.expect(streamTailIsReasoning(true, false, true));
    // Already closed and split ⇒ the tail is the visible answer.
    try testing.expect(!streamTailIsReasoning(false, true, true));
}

test "cutThoughtDelta: a thought cut at its opener delivers nothing, as the split does" {
    // `max_tokens: 1` on a model that opens its own block: the stream holds only the seeded opener.
    try testing.expectEqualStrings("", cutThoughtDelta(.text, "<think>", false, false));
    try testing.expectEqualStrings("", cutThoughtDelta(.text, "<|channel>thought", false, false));
    try testing.expectEqualStrings("", splitThinkBlock(.text, "<think>", true, false).reasoning_content orelse "");
    // A prompt-opened thought cut before its first word, and one cut after it.
    try testing.expectEqualStrings("", cutThoughtDelta(.text, "\n", false, false));
    try testing.expectEqualStrings("Ok", cutThoughtDelta(.text, "\nOk", false, false));
    // Once the opener is consumed, the same bytes are the thought's own text.
    try testing.expectEqualStrings("<think>", cutThoughtDelta(.text, "<think>", true, false));
    // After a delta shipped, the held run (withheld whitespace, a partial close) goes out as is.
    try testing.expectEqualStrings(" \n</thi", cutThoughtDelta(.text, " \n</thi", true, true));
}

test "promptTailOpensThink does not match Gemma's channel opener" {
    // The containment boundary for the prompt-opened-think stream arm: it
    // detects the close with `</think>` ONLY, which is sound exactly because
    // the flag can only be set by a `<think`-family opener. Gemma 4 opens with
    // `<|channel>thought` and closes with `<channel|>`, so it never enters
    // that arm and its streaming is byte-unchanged.
    //
    // If `thinkOpenTagLenAt` ever grows the channel opener, this test fails —
    // and `server.zig`'s arm then needs `<channel|>` in its close check, or a
    // Gemma turn would be held forever waiting for a tag that never arrives.
    try testing.expect(!promptTailOpensThink("<|turn>model\n<|channel>thought\n"));
    try testing.expect(!promptTailOpensThink("<|turn>model\n"));
    // The `<think>` family it DOES match.
    try testing.expect(promptTailOpensThink("<|im_start|>assistant\n<think>"));
}

test "streamThinkGate: the 3-arg form is the 4-arg form with no prompt opener" {
    // The old signature is kept as the no-prompt-opener case so every existing
    // call site and test pins the SAME behavior it always did.
    const cases = [_][]const u8{
        "The user is asking about their system specs.",
        "The user is asking.\n</think>\n\nI don't have direct access.",
        "<think>hmm",
        "17 × 23 = 391.",
        "The answer is 391.\n<|channel>",
    };
    for (cases) |c| {
        for ([_]bool{ true, false }) |think| {
            for ([_]bool{ true, false }) |closed| {
                try testing.expectEqual(streamThinkGate(.text, c, think, closed), streamThinkGate2(.text, c, think, closed, false));
            }
        }
    }
}

test "split content: trailing <channel|> close-marker spam never leaks (degenerate model output)" {
    // Live soak capture (record 2151, a Gemma reasoning variant): the model emitted
    // reasoning, one <channel|> close, a scrap of content, then SPAMMED 16 more bare
    // <channel|> close markers. The leading cut takes the FIRST close, and the
    // trailing-open cut only handles unclosed OPENERS — so the 16 stray CLOSE markers
    // leaked into visible content. A close marker is never valid at the tail of
    // content; trailing closers (and openers) are trimmed so <channel|> can't leak.
    const text = "Reasoning here about the file.\n<channel|>`glob` `./game.js`\n\n" ++
        "<channel|><channel|><channel|><channel|><channel|>";
    const content = splitThinkBlock(.text, text, true, false).content;
    try testing.expect(std.mem.indexOf(u8, content, "<channel|>") == null);
    // The scrap of real content before the spam survives.
    try testing.expect(std.mem.indexOf(u8, content, "glob") != null);
}

test "split content: trailing </think> close spam never leaks" {
    const text = "<think>plan</think>The answer.</think></think></think>";
    const content = splitThinkBlock(.text, text, true, false).content;
    try testing.expect(std.mem.indexOf(u8, content, "</think>") == null);
    try testing.expect(std.mem.indexOf(u8, content, "The answer.") != null);
}

test "split content: orphan Gemma <tool_call|> close never leaks (no-tag-leak)" {
    // Live 2026-07-16 soak (gemma-4-26B-A4B-it-qat-4bit, tools present, a "no
    // tools needed" probe at temp 0.7): the model degenerated into a bare
    // 1-token <tool_call|> CLOSE with NO <|tool_call> opener, so parseToolCalls
    // found no call and the orphan control token leaked as the ENTIRE visible
    // content (server response content == "<tool_call|>"). A tool CLOSE marker is
    // never valid at the tail of content — same class as the <channel|> spam.
    // parseToolCalls already extracted any real call before this split runs, so
    // any residual <tool_call|> here is orphan by construction.
    try testing.expectEqualStrings("", splitThinkBlock(.text, "<tool_call|>", true, false).content);
    try testing.expectEqualStrings("Sure.", splitThinkBlock(.text, "Sure.<tool_call|>", true, false).content);
    // Legit prose (no control token) is untouched.
    try testing.expectEqualStrings("2 + 2 = 4", splitThinkBlock(.text, "2 + 2 = 4", true, false).content);
}

test "splitThinkBlock content never keeps trailing channel close spam" {
    const text = "<|channel>thought\nplan<channel|>\n<|channel>\nThe answer.<channel|><channel|><channel|>";
    const split = splitThinkBlock(.text, text, true, false);
    try testing.expect(std.mem.indexOf(u8, split.content, "<channel|>") == null);
    try testing.expect(std.mem.indexOf(u8, split.content, "The answer.") != null);
}

test "streamThinkGate holds a partial re-opened <think at the tail" {
    // Template-opened thinking: reasoning streams in with no literal opener.
    try testing.expectEqual(StreamThinkGate.hold_thinking, streamThinkGate(.text, "partial reasoning", true, false));
    try testing.expectEqual(StreamThinkGate.split_think, streamThinkGate(.text, "reasoning</think>ans", true, false));
    // Mid-text re-open arriving token by token: the partial tail must hold the
    // flush (leaking "<thin" into visible text is the tag-leak class).
    try testing.expectEqual(StreamThinkGate.hold_thinking, streamThinkGate(.text, "visible<thin", false, true));
    // Prose that merely mentions "<think about it" is NOT a partial opener.
    try testing.expectEqual(StreamThinkGate.flush_text, streamThinkGate(.text, "let's <think about it", false, true));
}

test "streamShouldBufferForTools: lone DSML closer holds, ordinary closing tags flush" {
    try testing.expect(streamShouldBufferForTools(.text, "Done.\n\n</｜DSML｜ parameter>"));
    try testing.expect(streamShouldBufferForTools(.text, "Done. </"));
    try testing.expect(streamShouldBufferForTools(.text, "Done. </｜DS"));
    try testing.expect(streamShouldBufferForTools(.text, "Done. </｜DSML\xef\xbd"));
    try testing.expect(!streamShouldBufferForTools(.text, "Use </div> here"));
    try testing.expect(!streamShouldBufferForTools(.text, "a </b> then more"));
    try testing.expectEqualStrings("Done.", trimLeakedToolMarkup(.text, "Done.\n\n</｜DSML｜ calls>"));
}

test "streamShouldBufferForTools: DSML marker and partial fullwidth prefixes hold" {
    try testing.expect(streamShouldBufferForTools(.text, "Sure.\n\n<｜DSML｜tool_calls>"));
    try testing.expect(streamShouldBufferForTools(.text, "<｜DSML｜invoke name=\"x\">"));
    // partial fullwidth-bar prefix at the tail — next token may complete it
    try testing.expect(streamShouldBufferForTools(.text, "answer text <｜DSML"));
    try testing.expect(streamShouldBufferForTools(.text, "answer text <｜"));
    // plain prose with a fullwidth bar elsewhere must NOT hold
    try testing.expect(!streamShouldBufferForTools(.text, "the ｜ character is fun"));
}

test "renderChatTemplate: thinking-off closes a template-opened think block" {
    // The GLM template opens `<think>` unconditionally; thinking-off used to
    // mean generating the whole reasoning pass and discarding it. Closing the
    // block in the prompt skips it. Thinking ON keeps the opener untouched.
    const allocator = testing.allocator;
    var config = ChatConfig{
        .chat_template = @embedFile("fixtures/glm53_chat_template.jinja"),
        .bos_token = null,
        .eos_token = null,
        .add_bos_token = false,
        .allocator = allocator,
    };
    const messages = [_]Message{.{ .role = "user", .content = "hi" }};

    const off = try renderChatTemplate(allocator, &messages, &config, null, null, false, null, false);
    defer allocator.free(off);
    try testing.expect(std.mem.endsWith(u8, off, "<|assistant|><think></think>"));
    try testing.expect(!promptTailOpensThink(off));

    const on = try renderChatTemplate(allocator, &messages, &config, null, null, true, null, false);
    defer allocator.free(on);
    try testing.expect(std.mem.endsWith(u8, on, "<|assistant|><think>"));
}

test "streamShouldBufferForTools: every prefix of a bare <invoke> call holds; prose releases" {
    const text = "<function_calls>\n<invoke name=\"bash\">\n<parameter name=\"command\">ls</parameter>\n</invoke>\n</function_calls>";
    for ([_]usize{ 0, std.mem.indexOf(u8, text, "<invoke").? }) |start| {
        var end = start + 2;
        while (end <= text.len) : (end += 1) {
            testing.expect(streamShouldBufferForTools(.text, text[start..end])) catch |e| {
                std.debug.print("gate flushed a prefix of an accepted call: '{s}'\n", .{text[start..end]});
                return e;
            };
        }
    }
    try testing.expect(!streamShouldBufferForTools(.text, "I <invoked> the <function_callback> helper"));
}

test "ThinkScan: incremental gate matches the fresh gate at every prefix length" {
    // The gate is O(buffer) per token today (measured 47.99 us/token at 113 KB
    // with no close in the buffer), i.e. O(n^2) over a reasoning block. A
    // cursor makes it O(new bytes) — but only if it is EXACT, and the failure
    // a naive cursor introduces is a marker split across two token arrivals.
    // Feeding prefix-by-prefix IS that case, at every possible split point.
    const corpus = [_][]const u8{
        "plain visible prose with no markup at all",
        "<think>reasoning here</think>the answer",
        // A </think> inside a tool ARGUMENT is payload, not a block close.
        "<think>plan<tool_call>f<arg_key>k</arg_key><arg_value>closes with </think> inside</arg_value></tool_call>done</think>visible",
        "<|channel>thought hidden<channel|>visible",
        "prose where a < b and nothing else happens",
        "trailing partial opener at the end <thi",
        "trailing partial close </thin",
    };
    const flags = [_][2]bool{ .{ true, false }, .{ false, false }, .{ false, true } };
    for (corpus) |full| {
        for (flags) |f| {
            const enable_thinking = f[0];
            const prompt_opened = f[1];
            var scan: ThinkScan = .{ .reading = .text };
            var n: usize = 0;
            while (n <= full.len) : (n += 1) {
                const buf = full[0..n];
                const want = streamThinkGate2(.text, buf, enable_thinking, false, prompt_opened);
                const got = streamThinkGateScan(buf, enable_thinking, false, prompt_opened, &scan);
                if (want != got) {
                    std.debug.print("prefix {d} of \"{s}\" (think={}, opened={}): {any} != {any}\n", .{ n, full, enable_thinking, prompt_opened, got, want });
                    return error.IncrementalGateDiverged;
                }
            }
        }
    }
}

test "ThinkScan: a think tag after a backtick nothing pairs with splits only where the whole reply closes" {
    // The gate holds until the line ends or a closing backtick arrives, so it never splits at a close the rest of the line quotes.
    const corpus = [_][]const u8{
        "use the ` key</think>answer\nmore",
        "use the ` key</think>answer ` more</think>",
        "a ` b </think> c ` d</think>e",
        "a ``` ` b</think>c",
        "x `<think>y` z</think>w",
        "x ` y\n</think>w",
    };
    for (corpus) |full| {
        const want = thoughtClose(.text, full, true);
        var scan: ThinkScan = .{ .reading = .text };
        for (0..full.len + 1) |n| {
            const got = streamThinkGateScan(full[0..n], true, false, true, &scan);
            if (got != .split_think) continue;
            errdefer std.debug.print("prefix {d} of {f}\n", .{ n, std.zig.fmtString(full) });
            try testing.expectEqual(want.?.pos, thoughtClose(.text, full[0..n], true).?.pos);
        }
        // A reply that ends on a backtick nothing pairs is settled by its end, not by the gate.
        if (openCodeSpanStart(full) == null) try testing.expectEqual(streamThinkGate2(.text, full, true, false, true), streamThinkGateScan(full, true, false, true, &scan));
    }
}

test "ThinkScan: per-token work is FLAT in buffer size, not linear" {
    // The whole point. A smaller constant is not the fix — the re-examined
    // span must not grow with the buffer, or a 32K-token thought pays 8x what
    // the 113 KB bench measured.
    var scan: ThinkScan = .{ .reading = .text };
    var buf = std.ArrayList(u8).empty;
    defer buf.deinit(testing.allocator);
    var max_span: usize = 0;
    var i: usize = 0;
    while (i < 400) : (i += 1) {
        // A think block that never closes — the expensive arm of the bench.
        try buf.appendSlice(testing.allocator, if (i == 0) "<think>" else "token words and more ");
        _ = streamThinkGateScan(buf.items, true, false, false, &scan);
        if (i > 0 and scan.last_scan_span > max_span) max_span = scan.last_scan_span;
    }
    try testing.expect(buf.items.len > 8_000);
    // Bounded by one token's bytes plus the trailing partial-marker candidate.
    try testing.expect(max_span <= 64);

    // A growing partial marker at the tail is re-examined, and only it.
    var scan2: ThinkScan = .{ .reading = .text };
    var buf2 = std.ArrayList(u8).empty;
    defer buf2.deinit(testing.allocator);
    try buf2.appendSlice(testing.allocator, "<think>");
    var j: usize = 0;
    while (j < 500) : (j += 1) try buf2.appendSlice(testing.allocator, "filler ");
    _ = streamThinkGateScan(buf2.items, true, false, false, &scan2);
    for ("</think:opensou") |c| {
        try buf2.append(testing.allocator, c);
        _ = streamThinkGateScan(buf2.items, true, false, false, &scan2);
        try testing.expect(scan2.last_scan_span <= 64);
    }

    // In `.call_token`, split plain pieces spelling `<tool_call>` must not latch `saw_tool_marker` into O(N^2) rescans.
    var scan3: ThinkScan = .{ .reading = .call_token };
    var buf3 = std.ArrayList(u8).empty;
    defer buf3.deinit(testing.allocator);
    try buf3.appendSlice(testing.allocator, Reading.call_token.open());
    var k: usize = 0;
    while (k < 400) : (k += 1) try buf3.appendSlice(testing.allocator, "filler ");
    _ = streamThinkGateScan(buf3.items, true, false, false, &scan3);
    for ([_][]const u8{ "<tool", "_cal", "l>", " more words", " still flat" }) |piece| {
        try buf3.appendSlice(testing.allocator, piece);
        _ = streamThinkGateScan(buf3.items, true, false, false, &scan3);
        try testing.expect(scan3.last_scan_span <= 64);
    }
}

test "ThinkScan: reset() re-arms the cursor when the stream buffer is cleared" {
    // The buffer is NOT append-only — the stream loop trims and resets it at
    // every emit. A stale cursor then points past the end or into different
    // bytes, which is the second failure mode a naive cursor introduces.
    var scan: ThinkScan = .{ .reading = .text };
    const first = "<think>reasoning</think>";
    try testing.expectEqual(StreamThinkGate.split_think, streamThinkGateScan(first, true, false, false, &scan));
    scan.reset();
    // Same scan struct, fresh (shorter) buffer: must not carry the old close.
    try testing.expectEqual(StreamThinkGate.hold_thinking, streamThinkGateScan("<think>more", true, false, false, &scan));
}

/// Drives the memoized tool gate and held-thought split chunk by chunk over `raw` and fails at the first
/// chunk where either differs from the whole-buffer function. Chunks are 1..9 bytes, so markers split
/// across arrivals at every offset; `delivered` models text the stream already shipped (the thought scan
/// then covers only the undelivered rest, as the stream resets it).
pub fn expectIncrementalGatesAgree(raw: []const u8, seed: usize) !void {
    const max_steps = 300;
    for ([_]Reading{ .text, .call_token, .dsml }) |reading| {
        for ([_]usize{ 0, raw.len / 3 }) |delivered| {
            for ([_]bool{ false, true }) |opens_think| {
                var hold: ToolHoldScan = .{ .reading = reading };
                var thought: ThoughtScan = .{ .think = .{ .reading = reading } };
                var rng = std.Random.DefaultPrng.init(seed);
                var n: usize = 0;
                while (n < raw.len) {
                    n = @min(raw.len, n + @max(1 + rng.random().uintLessThan(usize, 9), raw.len / max_steps));
                    const buf = raw[0..n];
                    const want_hold = streamShouldBufferForTools(reading, buf);
                    const got_hold = streamShouldBufferForToolsScan(buf, &hold);
                    if (want_hold != got_hold) {
                        std.debug.print("tool gate [{s}] at {d} of \"{s}\": {} != {}\n", .{ @tagName(reading), n, raw[0..@min(raw.len, 300)], got_hold, want_hold });
                        return error.IncrementalGateDiverged;
                    }
                    if (want_hold or n < delivered) continue;
                    const undelivered = buf[delivered..];
                    const want = heldThoughtSoFar(reading, undelivered, opens_think, false);
                    const got = heldThoughtSoFarScan(undelivered, opens_think, false, &hold, &thought);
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

test "ToolHoldScan and ThoughtScan: incremental verdicts match the full rescan at every split" {
    const corpus = [_][]const u8{
        "plain visible prose with no markup at all",
        "<think>reasoning here</think>the answer",
        "<think>plan <tool_call>f</tool_call> done",
        "<think>use `<function name=\"x\">` here\n<param>a</param> then <function name=\"shell\">",
        "<think>say <function foo> then <function bar baz> and <functional> and <function\tname=\"\"> end",
        "<think>x <function name=> <param a> y <function name=\"s\"> z",
        "<think>a < b, <functio, <tool, <toolkit>, <tools> end</think>ok",
        "<think>write <invoke> then <invoked> and <invoke name=\"a\"><parameter name=\"b\">1</parameter></invoke>",
        "<think>note </invoke> and <parameter x> only",
        "<think>call <function_calls><invoke name=\"a\"></invoke></function_calls>",
        "{\"name\":\"shell\",\"arguments\":{}}",
        "{\"a\":1} and later \"name\" appears",
        "<think>dsml <\xef\xbd\x9cDSML\xef\xbd\x9ctool_calls> and </\xef\xbd\x9cDSML\xef\xbd\x9c end",
        "<|channel>thought plan<channel|>visible <|tool_call>call:x{}<tool_call|>",
        "<think>  \n  spaced   </think>  after",
        "<think>a</think>b<think>c <function name=\"q\"> <param>",
        "<think>\n\n  <think>nested",
        tag_lead ++ "<think>plan <tool_call>spelled</tool_call> and <channel|> tail" ++ tag_lead ++ "</think>answer " ++ tag_lead ++ "<tool_call>f</tool_call>",
        tag_lead ++ "<think>plan <｜DSML｜ calls> text" ++ tag_lead ++ "</think>answer",
    };
    for (corpus, 0..) |raw, i| try expectIncrementalGatesAgree(raw, i);
}

test "ToolHoldScan and ThoughtScan: per-token work does not grow with the reply" {
    var hold: ToolHoldScan = .{ .reading = .text };
    var thought: ThoughtScan = .{ .think = .{ .reading = .text } };
    var buf = std.ArrayList(u8).empty;
    defer buf.deinit(testing.allocator);
    var max_hold: usize = 0;
    var max_thought: usize = 0;
    var i: usize = 0;
    while (i < 20_000) : (i += 1) {
        const token = if (i == 0) "<think>" else if (i % 50 == 0) " <functional> <function foo> " else "reasoning words ";
        try buf.appendSlice(testing.allocator, token);
        try testing.expect(!streamShouldBufferForToolsScan(buf.items, &hold));
        _ = heldThoughtSoFarScan(buf.items, false, false, &hold, &thought);
        if (i == 0) continue;
        max_hold = @max(max_hold, hold.last_scan_span);
        max_thought = @max(max_thought, thought.last_scan_span);
    }
    try testing.expect(buf.items.len > 300_000);
    // One token plus the longest marker's overlap, not the 300 KB reply.
    try testing.expect(max_hold <= 64);
    try testing.expect(max_thought <= 128);
}

test "streaming content agrees with the non-streaming split on leading whitespace" {
    // LFM2.5 class: the template opens <think> unconditionally, so the first
    // generated token is the newline pair after the closer. The non-streaming
    // split drops it; the stream must reach the same bytes.
    const out = "\n\nOne, two, three.";
    const expected = splitThinkBlock(.text, out, true, false).content;
    try testing.expectEqualStrings("One, two, three.", expected);

    const tokens = [_][]const u8{ "\n\n", "One", ", two", ", three." };
    var streamed: std.ArrayList(u8) = .empty;
    defer streamed.deinit(testing.allocator);
    var content_started = false;
    for (tokens) |tt| {
        const emit = streamContentLead(tt, content_started);
        if (emit.len == 0) continue;
        content_started = true;
        try streamed.appendSlice(testing.allocator, emit);
    }
    try testing.expectEqualStrings(expected, streamed.items);
}
test "streamContentLead never touches whitespace inside the answer" {
    // Only the LEAD is suppressed: once anything visible has been sent, a
    // newline token is ordinary content (markdown paragraphs, code blocks).
    try testing.expectEqualStrings("\n\n", streamContentLead("\n\n", true));
    try testing.expectEqualStrings("  x", streamContentLead("  x", true));
    // And a lead that is not whitespace is untouched.
    try testing.expectEqualStrings("Hello", streamContentLead("Hello", false));
    // The lead of a token that carries text goes too, as the split trims it.
    try testing.expectEqualStrings("Hello", streamContentLead("\nHello", false));
    try testing.expectEqualStrings("\nHello", streamContentLead("\nHello", true));
}

test "streamShouldBufferForTools: MiniCPM5 <function name=...> open" {
    try testing.expect(streamShouldBufferForTools(.text, "<function name=\"shell\">"));
    try testing.expect(streamShouldBufferForTools(.text, "<function name=\"shell\">\n  <param name=\"command\">pwd"));
    try testing.expect(streamShouldBufferForTools(.text, "<function name=\"shell\">\n  <param name=\"command\">pwd</param></functio"));
    try testing.expect(streamShouldBufferForTools(.text, "Sure, running that:\n<function name=\"shell\">"));
}

test "streamShouldBufferForTools: EVERY growing prefix of <function holds" {
    // DERIVED, not enumerated. The previous version of this test was a second
    // hand-written copy of `tail_prefixes` and inherited its hole: `<funct` was
    // missing from BOTH, so a token boundary landing exactly there flushed the
    // fragment and leaked the rest of the tag (`<f` id 54303 + `unct` id 14185
    // decode to exactly `<funct` in this vocabulary — a real decomposition, not
    // a hypothetical). Generating the assertions from the marker string means a
    // rung missing from the array fails here even if nobody remembers to add an
    // assertion for it.
    const marker = "<function";
    var i: usize = 2;
    while (i <= marker.len) : (i += 1) {
        try testing.expect(streamShouldBufferForTools(.text, marker[0..i]));
    }
}

test "streamShouldBufferForTools: MiniCPM5 opener holds while unresolved, releases when resolved-and-not-a-call" {
    // HOLD — the opener is either unresolved (no `>` yet, so the next token
    // could still complete a real call) or resolved WITH a quoted name.
    const hold = [_][]const u8{
        "<f",                        "<fu",
        "<fun",                      "<func",
        "<funct",                    "<functi",
        "<functio",                  "<function",
        "<function ",                "<function n",
        "<function na",              "<function name",
        "<function name=",           "<function name=\"",
        "<function name=\"shell",    "<function name=\"shell\">",
        // Parser-ACCEPTED oddity: miniCpm5AttrValue finds `name=` anywhere in
        // the opener, so this IS a real call. The gate must therefore hold it —
        // a gate stricter than its parser flushes a genuine call's opener as
        // content and then the end-of-stream parse emits the call anyway: leak
        // AND duplicate, the exact class this work exists to fix.
        "<function foo name=\"x\">",
    };
    for (hold) |buf| {
        testing.expect(streamShouldBufferForTools(.text, buf)) catch |e| {
            std.debug.print("expected HOLD, got flush: '{s}'\n", .{buf});
            return e;
        };
    }

    // RELEASE — resolved (`>` seen) and demonstrably not a MiniCPM5 call, or
    // never this dialect at all. Holding these buys nothing and costs the whole
    // remainder of the response: the hold is monotonic, so one `<function foo>`
    // in prose silences every later token of a tool-enabled turn.
    const release = [_][]const u8{
        "<functional",
        "<function-like>",
        "<function>",
        "<function foo>",
        "<function >",
        "<function name=unquoted>",
        // Empty name: the parser rejects it (`fn_name.len == 0` → skip), so the
        // gate releases too. The strictly-earlier prefix `<function name="` is
        // pinned in the hold set above, so the unresolved form still holds.
        "<function name=\"\">",
        "Use a <function foo> block to wrap it, then carry on writing prose.",
    };
    for (release) |buf| {
        testing.expect(!streamShouldBufferForTools(.text, buf)) catch |e| {
            std.debug.print("expected RELEASE, got hold: '{s}'\n", .{buf});
            return e;
        };
    }
}

test "streamShouldBufferForTools: false positive — bare <function> with no attribute" {
    try testing.expect(!streamShouldBufferForTools(.text, "here is <function>"));
    try testing.expect(!streamShouldBufferForTools(.text, "Wrap it in a <functional> block"));
}

test "a model-opened think block latches from its own opener token" {
    // Both openers are dropped from visible deltas as channel markers, so without
    // this latch the whole thought streams as the answer (LFM2.5-8B-A1B, Gemma 4).
    try std.testing.expectEqualStrings("<think>", modelThinkOpener(.text, false, "<think>").?);
    try std.testing.expectEqualStrings("<think>", modelThinkOpener(.text, false, "<think>\n").?);
    try std.testing.expectEqualStrings("<|channel>thought", modelThinkOpener(.text, true, "thought").?);
    try std.testing.expect(modelThinkOpener(.text, false, "thought") == null);
    // Prose that merely BEGINS with the word is not the opener token.
    try std.testing.expect(modelThinkOpener(.text, true, "thoughts") == null);
    try std.testing.expect(modelThinkOpener(.text, true, "\n") == null);
    try std.testing.expect(modelThinkOpener(.text, false, "<think>x") == null);
}

test "heldThoughtSoFar: a held thought streams only while its start cannot move" {
    try testing.expectEqualStrings("The user asks", heldThoughtSoFar(.text, "The user asks\n</thi", true, false).?);
    try testing.expectEqualStrings("plan", heldThoughtSoFar(.text, "<think>plan", false, true).?);
    try testing.expect(heldThoughtSoFar(.text, "Done. <think>plan", true, true) == null);
    try testing.expect(heldThoughtSoFar(.text, "Done. <th", true, true) == null);
}

test "normalizeEmbeddedThinkBlocks: a closer cut from a part splits it, and the parts around the thoughts are joined" {
    const raw = "Sure.<think>hmm</think>X</think>Y<think>q</think>\n\nDone.\n";
    const plain = (try normalizeEmbeddedThinkBlocks(.text, testing.allocator, raw, false)).?;
    defer testing.allocator.free(plain);
    try testing.expectEqualStrings("Sure.\nX" ++ "Y\nDone.", splitThinkBlock(.text, plain, true, false).content);
}

test "decodeReply: a think tag token carries the lead, plain pieces spelling it and a lead a piece spells do not" {
    const a = testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    var lone = try tokenizer_mod.byteTokenizerForTests(a, arena_state.allocator(), &.{"<think>"});
    defer tokenizer_mod.deinitTestTokenizer(&lone);
    // A pack with one of the pair as an added token has no tag token: its tags are text.
    try testing.expectEqual(Reading.text, readingOf(&lone));
    var pair = try tokenizer_mod.byteTokenizerForTests(a, arena_state.allocator(), &.{ "<think:opensource>", "</think:opensource>" });
    defer tokenizer_mod.deinitTestTokenizer(&pair);
    try tokenizer_mod.aliasOpensourceTags(&pair);
    try testing.expectEqual(Reading.token, readingOf(&pair));
    const open = pair.special_tokens.get("<think>").?;
    const close = pair.special_tokens.get("</think>").?;
    const lt = [_]u32{ '<', '/', 't', 'h', 'i', 'n', 'k', '>' };
    const ids = [_]u32{ open, 'a' } ++ lt ++ [_]u32{close};
    const text = try decodeReply(a, &pair, .token, &ids);
    defer a.free(text);
    try testing.expectEqualStrings(tag_lead ++ "<think>a</think>" ++ tag_lead ++ "</think>", text);
    const lead_bytes = [_]u32{ 0xEF, 0xB7, 0x91 };
    const sanitized = try decodeReply(a, &pair, .token, &lead_bytes);
    defer a.free(sanitized);
    try testing.expectEqualStrings("\u{fffd}", sanitized);
    const plain = try decodeReply(a, &pair, .text, &ids);
    defer a.free(plain);
    try testing.expectEqualStrings("<think>a</think></think>", plain);
}

test "decodeReply: a call opener token carries the lead where the tokenizer has one, and a marker token behind a plain `<` never does" {
    const a = testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    var hermes = try tokenizer_mod.byteTokenizerForTests(a, arena_state.allocator(), &.{ "<think>", "</think>", "<tool_call>", "</tool_call>" });
    defer tokenizer_mod.deinitTestTokenizer(&hermes);
    try testing.expectEqual(Reading.call_token, readingOf(&hermes));
    const call = hermes.special_tokens.get("<tool_call>").?;
    const end = hermes.special_tokens.get("</tool_call>").?;
    const spelled = [_]u32{ '<', 't', 'o', 'o', 'l', '_', 'c', 'a', 'l', 'l', '>' };
    const ids = spelled ++ [_]u32{ ' ', call, 'x', end };
    const text = try decodeReply(a, &hermes, .call_token, &ids);
    defer a.free(text);
    // Only the opener is marked: a closer is read by the call's own value rules.
    try testing.expectEqualStrings("<tool_call> " ++ tag_lead ++ "<tool_call>x</tool_call>", text);
    // Token by token, as a stream decodes, the text is the same bytes.
    var streamed = std.ArrayList(u8).empty;
    defer streamed.deinit(a);
    for (ids) |id| {
        const piece = try decodeReply(a, &hermes, .call_token, &.{id});
        defer a.free(piece);
        try streamed.appendSlice(a, piece);
    }
    try testing.expectEqualStrings(text, streamed.items);
    // The readers that know no lead take the token bare and the spelled opener hidden; the exit gives its bytes back.
    const bare = (try tokenOpenersAsText(a, text)).?;
    defer a.free(bare);
    try testing.expectEqualStrings("<" ++ tag_lead ++ "tool_call> <tool_call>x</tool_call>", bare);
    const sent = (try withoutLead(a, bare)).?;
    defer a.free(sent);
    try testing.expectEqualStrings("<tool_call> <tool_call>x</tool_call>", sent);

    // Gemma's `<tool_call|>` closer is never an opener and stays untouched so `Reader` closes Gemma examples cleanly.
    if (try tokenOpenersAsText(a, "<|tool_call>call:x{}<tool_call|>")) |rewritten| {
        defer a.free(rewritten);
        return error.UnexpectedRewrite;
    }
    const with_gemma_close = (try tokenOpenersAsText(a, "<|tool_call>call:x{}<tool_call|> " ++ tag_lead ++ "<tool_call>read_file</tool_call>")).?;
    defer a.free(with_gemma_close);
    try testing.expectEqualStrings("<|tool_call>call:x{}<tool_call|> <tool_call>read_file</tool_call>", with_gemma_close);
    const with_os_close = (try tokenOpenersAsText(a, "<|tool_call>call:x{}<tool_call|> " ++ tag_lead ++ "<tool_call:opensource>read_file</tool_call:opensource>")).?;
    defer a.free(with_os_close);
    try testing.expectEqualStrings("<|tool_call>call:x{}<tool_call|> <tool_call:opensource>read_file</tool_call:opensource>", with_os_close);

    var hy4 = try tokenizer_mod.byteTokenizerForTests(a, arena_state.allocator(), &.{ "<think:opensource>", "</think:opensource>", "<tool_calls:opensource>", "<tool_call:opensource>" });
    defer tokenizer_mod.deinitTestTokenizer(&hy4);
    try tokenizer_mod.aliasOpensourceTags(&hy4);
    try testing.expectEqual(Reading.call_token, readingOf(&hy4));
    const wrapped = try decodeReply(a, &hy4, .call_token, &.{ hy4.special_tokens.get("<tool_calls:opensource>").?, hy4.special_tokens.get("<tool_call>").? });
    defer a.free(wrapped);
    try testing.expectEqualStrings(tag_lead ++ "<tool_calls:opensource>" ++ tag_lead ++ "<tool_call>", wrapped);

    var deepseek = try tokenizer_mod.byteTokenizerForTests(a, arena_state.allocator(), &.{ "<think>", "</think>", dsml_token });
    defer tokenizer_mod.deinitTestTokenizer(&deepseek);
    try testing.expectEqual(Reading.dsml, readingOf(&deepseek));
    const marker = try decodeReply(a, &deepseek, .dsml, &.{ '<', deepseek.special_tokens.get(dsml_token).?, 'x' });
    defer a.free(marker);
    try testing.expectEqualStrings("<" ++ dsml_token ++ "x", marker);

    var plain = try tokenizer_mod.byteTokenizerForTests(a, arena_state.allocator(), &.{ "<think>", "</think>" });
    defer tokenizer_mod.deinitTestTokenizer(&plain);
    try testing.expectEqual(Reading.token, readingOf(&plain));
}

test "streaming reply decode matches whole decodeReply on split tag_lead UTF-8 bytes" {
    const a = testing.allocator;
    const stop_seq = @import("stop_sequences.zig");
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
        const whole = try decodeReply(a, &tok, .call_token, ids);
        defer a.free(whole);
        var dec: ReplyDecoder = .{ .reading = .call_token };
        var gate = stop_seq.Gate{ .stops = &.{} };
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
        try testing.expectEqualStrings(whole, streamed.items);
    }
}

test "thoughtClose: token readings close live after a quoted opener instead of deferring to end of reply" {
    const quoted_cases = [_][]const u8{
        "quote <|tool_call> here",
        "quote <｜DSML｜ here",
    };
    for ([_]Reading{ .token, .call_token, .dsml }) |reading| {
        for (quoted_cases) |prefix| {
            const buf = try std.mem.concat(testing.allocator, u8, &.{ prefix, reading.close(), "answer tokens" });
            defer testing.allocator.free(buf);
            const live = thoughtClose(reading, buf, false) orelse return error.ThoughtCloseDeferred;
            try testing.expectEqual(prefix.len, live.pos);
            try testing.expectEqual(reading.close().len, live.len);
            try testing.expect(!live.is_channel);
        }
    }
    // Text reading keeps deferring after a call opener until the reply ends.
    try testing.expect(thoughtClose(.text, "quote <|tool_call> here</think>answer", false) == null);
    try testing.expect(thoughtClose(.text, "quote <|tool_call> here</think>answer", true) != null);
}

test "openThoughtFlush and settledReasoning hold back trailing tabs and carriage returns" {
    try testing.expectEqualStrings("plan", settledReasoning(.text, "plan\t"));
    try testing.expectEqualStrings("plan", settledReasoning(.text, "plan\r"));
    try testing.expectEqualStrings("plan", settledReasoning(.text, "plan \t\r\n"));
    try testing.expectEqual(@as(usize, "plan".len), openThoughtFlush(.text, "plan\t", false).ship);
    try testing.expectEqual(@as(usize, "plan".len), openThoughtFlush(.text, "plan\r", false).ship);
    try testing.expectEqual(@as(usize, "plan\tmore".len), openThoughtFlush(.text, "plan\tmore", false).ship);
}

test "reasoningTokenCount: counts split thought tokens without tag/content collisions or tok.encode fallback" {
    const a = testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var tok = try tokenizer_mod.byteTokenizerForTests(a, arena, &.{ "<think>", "</think>", "<tool_call>" });
    defer tokenizer_mod.deinitTestTokenizer(&tok);
    // Add merged vocab tokens so any accidental tok.encode fallback would return a smaller merged count.
    try tok.vocab.put("ab", 300);
    try tok.id_to_token.put(300, "ab");
    try tok.merge_ranks.put(.{ .left = "a", .right = "b" }, 0);
    try tok.vocab.put("cd", 301);
    try tok.id_to_token.put(301, "cd");
    try tok.merge_ranks.put(.{ .left = "c", .right = "d" }, 1);
    try tok.vocab.put("ok", 302);
    try tok.id_to_token.put(302, "ok");
    try tok.merge_ranks.put(.{ .left = "o", .right = "k" }, 2);
    try tok.vocab.put("think", 303);
    try tok.id_to_token.put(303, "think");
    const open_id = tok.special_tokens.get("<think>").?;
    const close_id = tok.special_tokens.get("</think>").?;
    const reading = readingOf(&tok);
    try testing.expectEqual(Reading.call_token, reading);

    // (a) Thought text "think" inside <think>think</think>ok split into 5 tokens -> 5 (never 1 inside `<think>`).
    const gen_a = [_]u32{ open_id, 't', 'h', 'i', 'n', 'k', close_id, 302 };
    try testing.expectEqual(@as(usize, 5), try reasoningTokenCount(a, &tok, reading, false, &gen_a, "think"));
    try testing.expectEqual(@as(usize, 5), try reasoningTokenCount(a, &tok, .text, false, &gen_a, "think"));

    // (b) Prior visible content "ok" (1 token) + thought "o"+"k" (2 tokens) -> 2 (never 1 matching prior content).
    const gen_b = [_]u32{ 302, open_id, 'o', 'k', close_id };
    try testing.expectEqual(@as(usize, 2), try reasoningTokenCount(a, &tok, reading, false, &gen_b, "ok"));
    try testing.expectEqual(@as(usize, 2), try reasoningTokenCount(a, &tok, .text, false, &gen_b, "ok"));

    // (c) Multi-thought <think>a+b</think>mid<think>c+d</think> joined by "\n\n" -> 4 generated tokens
    // (never merged via tok.encode and never billing synthetic "\n\n").
    const gen_c = [_]u32{ open_id, 'a', 'b', close_id, 'm', 'i', 'd', open_id, 'c', 'd', close_id };
    try testing.expectEqual(@as(usize, 4), try reasoningTokenCount(a, &tok, reading, false, &gen_c, "ab\n\ncd"));
    try testing.expectEqual(@as(usize, 4), try reasoningTokenCount(a, &tok, .text, false, &gen_c, "ab\n\ncd"));

    // (d) Split UTF-8 tag_lead (U+FDD1 -> U+FFFD) inside thought counts all 3 generated byte tokens;
    // partial 0xEF right before </think> counts 1 (never counting </think>).
    const gen_d = [_]u32{ open_id, 0xEF, 0xB7, 0x91, close_id, 'x' };
    try testing.expectEqual(@as(usize, 3), try reasoningTokenCount(a, &tok, reading, false, &gen_d, "\u{fffd}"));
    const gen_d2 = [_]u32{ open_id, 0xEF, close_id };
    try testing.expectEqual(@as(usize, 1), try reasoningTokenCount(a, &tok, reading, false, &gen_d2, "\xef"));

    // (e) Budget-capped prefix and merged token cut: counts only delivered prefix tokens; empty -> 0; absent -> 0.
    try testing.expectEqual(@as(usize, 2), try reasoningTokenCount(a, &tok, reading, false, &gen_c, "ab"));
    try testing.expectEqual(@as(usize, 1), try reasoningTokenCount(a, &tok, reading, false, &.{ open_id, 300, 'c', close_id }, "a"));
    try testing.expectEqual(@as(usize, 0), try reasoningTokenCount(a, &tok, reading, false, &gen_c, ""));
    try testing.expectEqual(@as(usize, 0), try reasoningTokenCount(a, &tok, reading, false, &gen_c, "zzz"));

    // (f) Template-opened thought (opens_think = true): closed and unclosed.
    try testing.expectEqual(@as(usize, 2), try reasoningTokenCount(a, &tok, reading, true, &.{ 'a', 'b', close_id, 'x' }, "ab"));
    try testing.expectEqual(@as(usize, 2), try reasoningTokenCount(a, &tok, reading, true, &.{ 'a', 'b' }, "ab"));

    // (g) Gemma channel multi-thought & tag word collision ("thought" inside `<|channel>thought\nthought<channel|>`).
    try tok.vocab.put("<|channel>thought\n", 304);
    try tok.id_to_token.put(304, "<|channel>thought\n");
    try tok.vocab.put("<channel|>", 305);
    try tok.id_to_token.put(305, "<channel|>");
    const gen_g = [_]u32{ 304, 't', 'h', 'o', 'u', 'g', 'h', 't', 305, 'm', 304, 'a', 'b', 305 };
    try testing.expectEqual(@as(usize, 9), try reasoningTokenCount(a, &tok, .text, false, &gen_g, "thought\n\nab"));

    // (h) Closed thought trimmed by `trimThoughtMarkup` counts only the delivered prefix tokens.
    const call_id = tok.special_tokens.get("<tool_call>").?;
    const gen_h = [_]u32{ open_id, 'a', 'b', call_id, 'x', '<', '/', 't', 'o', 'o', 'l', '_', 'c', 'a', 'l', 'l', '>', close_id, 'o', 'k' };
    try testing.expectEqual(@as(usize, 2), try reasoningTokenCount(a, &tok, reading, false, &gen_h, "ab"));
}

test "thoughtBodySpans and reasoningTokenCount: template-opened thought containing an inner <think> token keeps leading text through close or end" {
    const a = testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var tok = try tokenizer_mod.byteTokenizerForTests(a, arena, &.{ "<think>", "</think>", "<tool_call>" });
    defer tokenizer_mod.deinitTestTokenizer(&tok);
    const open_id = tok.special_tokens.get("<think>").?;
    const close_id = tok.special_tokens.get("</think>").?;
    const reading = readingOf(&tok);
    try testing.expectEqual(Reading.call_token, reading);

    // Closed inner opener in a template-opened thought (.text and .call_token).
    const closed_text = " " ++ "<think>xy\n</think>ans";
    const closed_spans = try thoughtBodySpans(.text, a, closed_text, true);
    defer a.free(closed_spans);
    try testing.expectEqual(@as(usize, 1), closed_spans.len);
    try testing.expectEqualStrings("<think>xy", closed_text[closed_spans[0].from..closed_spans[0].to]);

    const closed_tok_text = " " ++ tag_lead ++ "<think>xy\n" ++ tag_lead ++ "</think>ans";
    const closed_tok_spans = try thoughtBodySpans(reading, a, closed_tok_text, true);
    defer a.free(closed_tok_spans);
    try testing.expectEqual(@as(usize, 1), closed_tok_spans.len);
    try testing.expectEqualStrings(tag_lead ++ "<think>xy", closed_tok_text[closed_tok_spans[0].from..closed_tok_spans[0].to]);

    const gen_closed = [_]u32{ ' ', open_id, 'x', 'y', '\n', close_id, 'a' };
    try testing.expectEqual(@as(usize, 3), try reasoningTokenCount(a, &tok, reading, true, &gen_closed, "<think>xy"));

    // Unclosed inner opener in a template-opened thought (.text and .call_token).
    const unclosed_text = "plan <think>more";
    const unclosed_spans = try thoughtBodySpans(.text, a, unclosed_text, true);
    defer a.free(unclosed_spans);
    try testing.expectEqual(@as(usize, 1), unclosed_spans.len);
    try testing.expectEqualStrings("plan <think>more", unclosed_text[unclosed_spans[0].from..unclosed_spans[0].to]);

    const unclosed_tok_text = " " ++ tag_lead ++ "<think>more";
    const unclosed_tok_spans = try thoughtBodySpans(reading, a, unclosed_tok_text, true);
    defer a.free(unclosed_tok_spans);
    try testing.expectEqual(@as(usize, 1), unclosed_tok_spans.len);
    try testing.expectEqualStrings(tag_lead ++ "<think>more", unclosed_tok_text[unclosed_tok_spans[0].from..unclosed_tok_spans[0].to]);

    const gen_unclosed = [_]u32{ ' ', open_id, 'm', 'o', 'r', 'e' };
    try testing.expectEqual(@as(usize, 5), try reasoningTokenCount(a, &tok, reading, true, &gen_unclosed, "<think>more"));
}

test "stripLeadingOrphanClosers: strips closers before first opener while preserving code spans and calls" {
    const a = testing.allocator;
    // Zero-alloc null when no leading closer or when opener precedes closer.
    try testing.expectEqual(@as(?[]u8, null), try stripLeadingOrphanClosers(.text, a, "plain text"));
    try testing.expectEqual(@as(?[]u8, null), try stripLeadingOrphanClosers(.text, a, "<think>a</think>b"));
    try testing.expectEqual(@as(?[]u8, null), try stripLeadingOrphanClosers(.text, a, "pre<think>a</think>b"));
    try testing.expectEqual(@as(?[]u8, null), try stripLeadingOrphanClosers(.text, a, "code `</think>` ok"));
    try testing.expectEqual(@as(?[]u8, null), try stripLeadingOrphanClosers(.text, a, "<tool_call>{\"a\":\"</think>\"}</tool_call>"));

    // Strips orphan close(s) before opener and before end, preserving trailing opener block.
    const s1 = (try stripLeadingOrphanClosers(.text, a, "x\n```</think>\n`")).?;
    defer a.free(s1);
    try testing.expectEqualStrings("x\n```\n`", s1);

    const s2 = (try stripLeadingOrphanClosers(.text, a, "a</think>b</think><think>t</think>c")).?;
    defer a.free(s2);
    try testing.expectEqualStrings("ab<think>t</think>c", s2);

    const s3 = (try stripLeadingOrphanClosers(.token, a, "a" ++ tag_lead ++ "</think>b" ++ tag_lead ++ "<think>t" ++ tag_lead ++ "</think>c")).?;
    defer a.free(s3);
    try testing.expectEqualStrings("ab" ++ tag_lead ++ "<think>t" ++ tag_lead ++ "</think>c", s3);
}

test "streamThinkGate2: close followed by unclosed or partial opener keeps holding" {
    try testing.expectEqual(StreamThinkGate.hold_thinking, streamThinkGate2(.text, "```</think><think>\n`", true, false, true));
    try testing.expectEqual(StreamThinkGate.hold_thinking, streamThinkGate2(.text, "plan</think>mid<thin", true, false, true));
    try testing.expectEqual(StreamThinkGate.hold_thinking, streamThinkGate2(.token, "```" ++ tag_lead ++ "</think>" ++ tag_lead ++ "<think>\n`<th", true, false, true));
    try testing.expectEqual(StreamThinkGate.split_think, streamThinkGate2(.text, "```</think><think>x</think>", true, false, true));
}

test "lastClosedThoughtEnd: finds end past last closed thought and ignores trailing unclosed openers" {
    const a = testing.allocator;
    _ = a;
    try testing.expectEqual(@as(?usize, null), lastClosedThoughtEnd(.text, "plain text", false));
    try testing.expectEqual(@as(?usize, null), lastClosedThoughtEnd(.text, "<think>unclosed", false));
    try testing.expectEqual(@as(?usize, "a</think> ".len), lastClosedThoughtEnd(.text, "a</think> b ", true));
    try testing.expectEqual(@as(?usize, "<think>t</think>\n\n".len), lastClosedThoughtEnd(.text, "<think>t</think>\n\nb ", false));
    try testing.expectEqual(@as(?usize, "pre<think>t1</think>mid<think>t2</think>\n".len), lastClosedThoughtEnd(.text, "pre<think>t1</think>mid<think>t2</think>\ntail", false));
    try testing.expectEqual(@as(?usize, "a</think>".len), lastClosedThoughtEnd(.text, "a</think><think>unclosed", true));
    const tok_sample = tag_lead ++ "<think>\n```" ++ tag_lead ++ "</think>\n\nb ";
    try testing.expectEqual(@as(?usize, (tag_lead ++ "<think>\n```" ++ tag_lead ++ "</think>\n\n").len), lastClosedThoughtEnd(.token, tok_sample, true));
}

test "firstThoughtPrefixLen: separates pre-first-thought prose from leading thought blocks" {
    try testing.expectEqual(@as(usize, 0), firstThoughtPrefixLen(.text, "pre<think>u</think>", true));
    try testing.expectEqual(@as(usize, 0), firstThoughtPrefixLen(.text, "<think>u</think>", false));
    try testing.expectEqual(@as(usize, 0), firstThoughtPrefixLen(.text, "plan</think>mid", false));
    try testing.expectEqual(@as(usize, 1), firstThoughtPrefixLen(.text, " <think>u</think>mid", false));
    try testing.expectEqual(@as(usize, "pre<function foo>".len), firstThoughtPrefixLen(.text, "pre<function foo><think>u</think>B", false));
    try testing.expectEqual(@as(usize, "plain".len), firstThoughtPrefixLen(.text, "plain", false));
}

test "ThinkScan: per-token work stays flat after a close while holding a reopened unclosed thought" {
    var scan: ThinkScan = .{ .reading = .text };
    var buf = std.ArrayList(u8).empty;
    defer buf.deinit(testing.allocator);
    try buf.appendSlice(testing.allocator, "<think>first</think>mid<think>");
    try testing.expectEqual(StreamThinkGate.hold_thinking, streamThinkGateScan(buf.items, true, false, false, &scan));
    var max_span: usize = 0;
    for (0..400) |_| {
        try buf.appendSlice(testing.allocator, "token words and more ");
        try testing.expectEqual(StreamThinkGate.hold_thinking, streamThinkGateScan(buf.items, true, false, false, &scan));
        max_span = @max(max_span, scan.last_scan_span);
    }
    try testing.expect(max_span <= 64);
    try buf.appendSlice(testing.allocator, "</think>");
    try testing.expectEqual(StreamThinkGate.split_think, streamThinkGateScan(buf.items, true, false, false, &scan));
}

test "reasoningWithinBudget cuts a thought at the budget and keeps a shorter one whole" {
    const a = std.testing.allocator;
    var tok = Tokenizer.initEmpty(a);
    defer tok.vocab.deinit();
    defer tok.id_to_token.deinit();
    defer tok.merge_ranks.deinit();
    defer tok.special_tokens.deinit();
    defer tok.unicode_to_byte.deinit();
    try tok.special_tokens.put("aa", 1);
    try tok.special_tokens.put("bb", 2);
    try tok.special_tokens.put("cc", 3);
    try tok.id_to_token.put(1, "aa");
    try tok.id_to_token.put(2, "bb");
    try tok.id_to_token.put(3, "cc");
    const thought = "aabbcc";
    const under = try reasoningWithinBudget(a, &tok, thought, 3);
    defer if (under.owned) a.free(under.text);
    try std.testing.expect(!under.owned);
    try std.testing.expectEqualStrings(thought, under.text);
    const over = try reasoningWithinBudget(a, &tok, thought, 2);
    defer if (over.owned) a.free(over.text);
    try std.testing.expectEqualStrings("aabb", over.text);
}

test "reasoningWithinBudget never cuts inside a character" {
    const a = std.testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    var tok = try tokenizer_mod.byteTokenizerForTests(a, arena_state.allocator(), &.{});
    defer tokenizer_mod.deinitTestTokenizer(&tok);
    const thought = "a\u{e9}\u{4e2d}\u{1F600}b";
    const ids = try tok.encode(a, thought);
    defer a.free(ids);
    for (0..ids.len) |n| {
        const cut = try reasoningWithinBudget(a, &tok, thought, @intCast(n));
        defer if (cut.owned) a.free(cut.text);
        try std.testing.expect(std.unicode.utf8ValidateSlice(cut.text));
        try std.testing.expect(std.mem.startsWith(u8, thought, cut.text));
    }
}

test "reasoningWithinBudget strips structural tag leads before encoding and never splits them" {
    const a = std.testing.allocator;
    const lead = Reading.call_token.lead();
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    var tok = try tokenizer_mod.byteTokenizerForTests(a, arena_state.allocator(), &.{ "<think>", "</think>", "<tool_call>" });
    defer tokenizer_mod.deinitTestTokenizer(&tok);
    const bare = "ab<tool_call>cd";
    const thought = try std.mem.concat(a, u8, &.{ "ab", lead, "<tool_call>cd" });
    defer a.free(thought);
    const bare_ids = try tok.encode(a, bare);
    defer a.free(bare_ids);
    try std.testing.expectEqual(@as(usize, 5), bare_ids.len);
    const full = try reasoningWithinBudget(a, &tok, thought, @intCast(bare_ids.len));
    defer if (full.owned) a.free(full.text);
    try std.testing.expectEqualStrings(bare, full.text);
    for (0..bare_ids.len + 1) |n| {
        const cut = try reasoningWithinBudget(a, &tok, thought, @intCast(n));
        defer if (cut.owned) a.free(cut.text);
        try std.testing.expect(std.unicode.utf8ValidateSlice(cut.text));
        try std.testing.expect(std.mem.indexOf(u8, cut.text, lead) == null);
        try std.testing.expect(std.mem.indexOf(u8, cut.text, "\u{fffd}") == null);
        try std.testing.expect(std.mem.startsWith(u8, bare, cut.text));
    }
}

test "unstreamedBudgetedReasoning aligns already-streamed offset across structural tag leads" {
    const a = std.testing.allocator;
    const lead = Reading.call_token.lead();
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    var tok = try tokenizer_mod.byteTokenizerForTests(a, arena_state.allocator(), &.{ "<think>", "</think>", "<tool_call>" });
    defer tokenizer_mod.deinitTestTokenizer(&tok);
    const streamed_prefix = try std.mem.concat(a, u8, &.{ "plan ", lead, "<tool_call> " });
    defer a.free(streamed_prefix);
    const full = try std.mem.concat(a, u8, &.{ streamed_prefix, "more" });
    defer a.free(full);

    const unbounded = try unstreamedBudgetedReasoning(a, &tok, full, streamed_prefix.len, -1);
    defer if (unbounded.capped.owned) a.free(unbounded.capped.text);
    try std.testing.expectEqualStrings("more", unbounded.rest.?);

    const within = try unstreamedBudgetedReasoning(a, &tok, full, streamed_prefix.len, 100);
    defer if (within.capped.owned) a.free(within.capped.text);
    try std.testing.expectEqualStrings("more", within.rest.?);

    // Bare text is "plan <tool_call> more": 5 ("plan ") + 1 (<tool_call>) + 1 (" ") + 2 ("mo") = 9 tokens.
    const cut = try unstreamedBudgetedReasoning(a, &tok, full, streamed_prefix.len, 9);
    defer if (cut.capped.owned) a.free(cut.capped.text);
    try std.testing.expectEqualStrings("mo", cut.rest.?);
}
