//! Leaf primitives for reading a reply's structural tags and inline code spans:
//! forward needle cursor (`Next`), inline backtick code spans (`Spans`), tag-lead
//! marking and stripping (`tag_lead`, `Reading`, `ReplyDecoder`, `decodeReply`,
//! `withoutLead`), and `Tags` search over think/channel tags. Imports `std`,
//! `tokenizer.zig` and the Inkling-2 reply translator (`inkling2_reply.zig`, the
//! `.messages` reading's decoder) so `tool_syntax`, `tool_reading`,
//! `stop_sequences`, `think_tags`, `tool_calls`, `tool_schema`, and `chat` layer
//! strictly above it.
const std = @import("std");
const testing = std.testing;
const tokenizer_mod = @import("text/tokenizer.zig");
const Tokenizer = tokenizer_mod.Tokenizer;
const inkling2_reply = @import("inkling2/inkling2_reply.zig");

/// Bytes every reading search has covered on this thread (the tool-call reading and the think-tag passes beside it): a
/// test holds the work of a whole reply to a multiple of its text, so a pass that rereads the text per call shows.
pub threadlocal var work: usize = 0;

/// Records that a reading search covered `n` bytes.
pub fn charge(n: usize) void {
    work +|= n;
}

/// The first place a needle stands at or after a byte, asked for rising bytes: an answer stays valid for every byte
/// between the one asked and the place found (or, with none found, for every later byte up to where the search looked),
/// so a needle is searched once however many candidates ask.
pub const Next = struct {
    needle: []const u8,
    from: usize = 0,
    at: ?usize = null,
    /// With none found: the text up to here holds none from `from` on.
    to: usize = 0,
    known: bool = false,

    pub fn find(self: *Next, text: []const u8, p: usize) ?usize {
        return self.findBefore(text, p, text.len);
    }

    /// `find` that looks no further than `limit`: a caller that only wants an occurrence before it never pays for the
    /// text beyond. An occurrence at or after `limit` may come back (a cached one), never a nearer one missed.
    pub fn findBefore(self: *Next, text: []const u8, p: usize, limit: usize) ?usize {
        const end = @min(limit, text.len);
        var start = p;
        if (self.known and p >= self.from) {
            if (self.at) |at| {
                if (at >= p) return at;
            } else {
                if (end <= self.to) return null;
                start = @max(p, self.to -| (self.needle.len - 1));
                const found = if (start < end) std.mem.indexOfPos(u8, text[0..end], start, self.needle) else null;
                charge((found orelse end) -| start);
                if (found != null) self.at = found else self.to = end;
                return found;
            }
        }
        self.from = p;
        self.known = true;
        self.at = if (start < end) std.mem.indexOfPos(u8, text[0..end], start, self.needle) else null;
        self.to = end;
        charge((self.at orelse end) -| p);
        return self.at;
    }
};

/// Where a byte stands against the inline code spans of its line.
pub const Quote = enum {
    outside,
    inside,
    /// A backtick no run has paired yet opens before the byte and the text may still grow: the next bytes decide.
    unresolved,
};

/// The inline code spans of one text, asked for rising bytes and kept forward. Runs of one or two backticks pair up in
/// order along the line (three or more are a fence and pair with nothing); a run no later run pairs with is a literal
/// backtick and hides nothing, so a byte is inside a span only where the closing run follows on its line.
pub const Spans = struct {
    tick: Next = .{ .needle = "`" },
    newline: Next = .{ .needle = "\n" },
    /// Where the reading stands: the first byte after the last pair it settled, and the first pair at or after it.
    cursor: usize = 0,
    found: Found = .none,
    found_known: bool = false,
    started: bool = false,

    const Found = union(enum) {
        none,
        /// An opening run with no closing run on the line yet.
        stray: usize,
        pair: Pair,
    };

    /// Where the byte at `at` stands. `complete`: no bytes follow the text; otherwise they may, so a byte after an
    /// opening run that no closing run follows on the text so far is `.unresolved`, never judged on bytes to come. A
    /// text that grows needs a new `Spans` for each look.
    pub fn read(self: *Spans, text: []const u8, at: usize, complete: bool) Quote {
        if (!self.started or at < self.cursor) {
            self.cursor = if (std.mem.lastIndexOfScalar(u8, text[0..at], '\n')) |nl| nl + 1 else 0;
            charge(at - self.cursor);
            self.found_known = false;
            self.started = true;
        }
        while (true) {
            const eol = self.newline.find(text, self.cursor) orelse text.len;
            if (eol < at) {
                self.cursor = eol + 1;
                self.found_known = false;
                continue;
            }
            if (!self.found_known) {
                self.found = self.findPair(text, eol);
                self.found_known = true;
            }
            const open_line = !complete and eol == text.len;
            switch (self.found) {
                .none => return .outside,
                .stray => |open| return if (open_line and at > open) .unresolved else .outside,
                .pair => |p| {
                    if (at < p.open) return .outside;
                    // A closing run at the end of the text may still grow into a fence.
                    if (at < p.close) return if (open_line and p.end == text.len) .unresolved else .inside;
                    self.cursor = p.end;
                    self.found_known = false;
                },
            }
        }
    }

    /// Closing backtick offset of the inline code span that a preceding `.inside` verdict from `read` placed `at` in.
    pub fn currentClose(self: *const Spans) ?usize {
        return switch (self.found) {
            .pair => |p| p.close,
            else => null,
        };
    }

    fn findPair(self: *Spans, text: []const u8, eol: usize) Found {
        const open = self.tickRun(text, self.cursor, eol) orelse return .none;
        const close = self.tickRun(text, open.at + open.len, eol) orelse return .{ .stray = open.at };
        return .{ .pair = .{ .open = open.at, .close = close.at, .end = close.at + close.len } };
    }

    /// The first run of one or two backticks in `[from, eol)`.
    fn tickRun(self: *Spans, text: []const u8, from: usize, eol: usize) ?struct { at: usize, len: usize } {
        var p = from;
        while (self.tick.find(text, p)) |t| {
            if (t >= eol) return null;
            var len: usize = 1;
            while (t + len < text.len and text[t + len] == '`') len += 1;
            if (len < 3) return .{ .at = t, .len = len };
            p = t + len;
        }
        return null;
    }
};

const Pair = struct { open: usize, close: usize, end: usize };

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
    /// Inkling-2's model messages are tokens: each message is a message-model token, a header, a content token
    /// (a thinking, text, or tool-call one), its body, and an end-message token. `decodeReply`/`ReplyDecoder`
    /// translate the ids through `inkling2_reply.Translator`, and the translated text reads exactly as `.text`.
    messages,

    /// Whether the reading takes its structure as plain text wherever it stands: `.text`, and `.messages` once its
    /// ids are translated.
    pub fn asText(self: Reading) bool {
        return self == .text or self == .messages;
    }

    pub fn lead(self: Reading) []const u8 {
        return switch (self) {
            .text, .messages => "",
            .token, .call_token, .dsml => tag_lead,
        };
    }

    /// The opener as the reply's text spells it.
    pub fn open(self: Reading) []const u8 {
        return switch (self) {
            .messages => Reading.text.open(),
            .text => "<think>",
            .token, .call_token, .dsml => tag_lead ++ "<think>",
        };
    }

    /// The closer as the reply's text spells it.
    pub fn close(self: Reading) []const u8 {
        return switch (self) {
            .messages => Reading.text.close(),
            .text => "</think>",
            .token, .call_token, .dsml => tag_lead ++ "</think>",
        };
    }

    /// Whether Gemma's channel thought (`<|channel>thought` … `<channel|>`) is structure: only where think tags are
    /// text. A model with think tokens opens no channel thought, so the channel's spellings are its prose.
    pub fn readsChannel(self: Reading) bool {
        return self.asText();
    }
};

/// The added tokens that open a call where the opener is one token. DeepSeek's `｜DSML｜` follows a plain `<`, so its
/// opener is not one token and is read as text (`Reading.dsml`).
pub const call_opener_tokens = [_][]const u8{ "<tool_call>", "<tool_calls:opensource>", "<tool_call:opensource>" };
const dsml_token = "｜DSML｜";

/// Inkling-2's message tokens as the release tokenizer added them: a tokenizer carrying the message-model and
/// tool-call-json spellings speaks `.messages`; the rest resolve the translator's `Ids` (a spelling the tokenizer
/// does not carry becomes an id no token can hold, so it never fires).
const inkling_message_model = "<|message_model|>";
const inkling_content_text = "<|content_text|>";
const inkling_eos = "<|content_model_end_sampling|>";
const inkling_content_thinking = "<|content_thinking|>";
const inkling_end_message = "<|end_message|>";
const inkling_content_tool_error = "<|content_tool_error|>";
const inkling_invoke_tool_json = "<|content_invoke_tool_json|>";
const inkling_invoke_tool_text = "<|content_invoke_tool_text|>";

/// The reading of a model's replies, from its tokenizer alone. `.messages` when Inkling-2's message tokens are added
/// tokens; `.text` unless both think tags are added tokens (Qwen,
/// GLM, DeepSeek, MiMo; Hy4's `:opensource` pair aliases to them); then `.call_token` when a call opener is an added
/// token, `.dsml` when the DSML marker is, else `.token`.
pub fn readingOf(tok: *const Tokenizer) Reading {
    if (addedToken(tok, inkling_message_model) != null and addedToken(tok, inkling_invoke_tool_json) != null) return .messages;
    if (thinkTokens(tok) == null) return .text;
    for (call_opener_tokens) |t| if (addedToken(tok, t) != null) return .call_token;
    return if (addedToken(tok, dsml_token) != null) .dsml else .token;
}

/// The translator's token ids as this tokenizer spells them.
fn messageIds(tok: *const Tokenizer) inkling2_reply.Ids {
    const id = struct {
        fn f(t: *const Tokenizer, s: []const u8) u32 {
            return addedToken(t, s) orelse std.math.maxInt(u32);
        }
    }.f;
    return .{
        .message_model = id(tok, inkling_message_model),
        .content_text = id(tok, inkling_content_text),
        .eos = id(tok, inkling_eos),
        .content_thinking = id(tok, inkling_content_thinking),
        .end_message = id(tok, inkling_end_message),
        .content_tool_error = id(tok, inkling_content_tool_error),
        .invoke_tool_json = id(tok, inkling_invoke_tool_json),
        .invoke_tool_text = id(tok, inkling_invoke_tool_text),
    };
}

/// The id of the added token whose text is `spelling`, or null.
fn addedToken(tok: *const Tokenizer, spelling: []const u8) ?u32 {
    const id = tok.special_tokens.get(spelling) orelse return null;
    return if (std.mem.eql(u8, tok.id_to_token.get(id) orelse return null, spelling)) id else null;
}

const ThinkTokens = struct { open: u32, close: u32 };

fn thinkTokens(tok: *const Tokenizer) ?ThinkTokens {
    return .{ .open = addedToken(tok, "<think>") orelse return null, .close = addedToken(tok, "</think>") orelse return null };
}

/// The spelling a reply's text carries behind `tag_lead` for the token `id`, or null for a plain piece.
fn markedSpelling(tok: *const Tokenizer, reading: Reading, think: ThinkTokens, id: u32) ?[]const u8 {
    if (id == think.open) return "<think>";
    if (id == think.close) return "</think>";
    if (reading == .call_token) for (call_opener_tokens) |t| if (addedToken(tok, t) == id) return t;
    return null;
}

/// A reply's tokens as the text every reply surface reads. A structural token of the reading (a think tag; in
/// `.call_token` a call opener) is `tag_lead` and its spelling; a noncharacter a plain piece spells is the replacement
/// character, so no plain text carries the lead.
pub fn decodeReply(allocator: std.mem.Allocator, tok: *const Tokenizer, reading: Reading, ids: []const u32) ![]u8 {
    if (reading == .messages) return decodeMessages(allocator, tok, ids);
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

/// The `.messages` reading's whole-reply decode: every id through the translator, then `flush` closes whatever the
/// stream left open (an open thought, an unfinished call, held header bytes). The translated text reads as `.text`.
fn decodeMessages(allocator: std.mem.Allocator, tok: *const Tokenizer, ids: []const u32) ![]u8 {
    var tr = inkling2_reply.Translator{ .ids = messageIds(tok) };
    defer tr.deinit(allocator);
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    for (ids) |id| {
        const text = try tok.decode(allocator, &.{id});
        defer allocator.free(text);
        try tr.push(allocator, id, text, &out);
    }
    try tr.flush(allocator, &out);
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
    /// The `.messages` reading's translator, created at the first token and freed by `deinit`.
    translator: ?inkling2_reply.Translator = null,

    /// Frees the `.messages` translator's buffers; a no-op for the older readings, which never create one.
    pub fn deinit(self: *ReplyDecoder, allocator: std.mem.Allocator) void {
        if (self.translator) |*t| t.deinit(allocator);
        self.translator = null;
    }

    /// The `.messages` reading's translator, created at the first token with this tokenizer's own ids.
    fn messagesTranslator(self: *ReplyDecoder, tok: *const Tokenizer) *inkling2_reply.Translator {
        if (self.translator == null) self.translator = .{ .ids = messageIds(tok) };
        return &self.translator.?;
    }

    pub fn hasHeld(self: *const ReplyDecoder) bool {
        if (self.carry_len > 0) return true;
        if (self.translator) |*t| return t.holds();
        return false;
    }

    /// Returns any held trailing plain bytes at end of stream and clears `carry`.
    pub fn flush(self: *ReplyDecoder) []const u8 {
        const n = self.carry_len;
        self.carry_len = 0;
        return self.carry[0..n];
    }

    /// End-of-stream flush that also drains the `.messages` translator (an open thought's close, an unfinished
    /// call's body, held header bytes): the carried bytes plus the translator's tail, owned. For the older
    /// readings this is exactly `flush`'s bytes.
    pub fn flushOwned(self: *ReplyDecoder, allocator: std.mem.Allocator) ![]u8 {
        var out = std.ArrayList(u8).empty;
        errdefer out.deinit(allocator);
        if (self.carry_len > 0) {
            try out.appendSlice(allocator, self.carry[0..self.carry_len]);
            self.carry_len = 0;
        }
        if (self.translator) |*t| try t.flush(allocator, &out);
        return out.toOwnedSlice(allocator);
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
        if (self.reading == .messages) {
            const text = try tok.decode(allocator, &.{id});
            defer allocator.free(text);
            try self.messagesTranslator(tok).push(allocator, id, text, out);
            return .{ .flush_end = before, .token_from = before, .token_to = out.items.len };
        }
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
        if (self.reading == .messages) {
            const text = try tok.decode(allocator, &.{id});
            defer allocator.free(text);
            var out = std.ArrayList(u8).empty;
            errdefer out.deinit(allocator);
            try self.messagesTranslator(tok).push(allocator, id, text, &out);
            return out.toOwnedSlice(allocator);
        }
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
/// writes (`json_text.jsonEscape`) and every parsed call (`tool_calls.parseToolCallsOpen`) takes this,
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

/// The tag searches of ONE text, each kept forward (`Next`): a loop over a text's thoughts asks for the next
/// tag of each kind, and a kind the text never spells is searched once, not once per thought. Never used with a second
/// text, and its tags are asked for rising bytes.
pub const Tags = struct {
    reading: Reading,
    next: [4]Next = .{
        .{ .needle = "<think" },
        .{ .needle = "</think" },
        .{ .needle = "<|channel>thought" },
        .{ .needle = "<channel|>" },
    },
    spans: Spans = .{},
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
            const quotable = think and self.reading.asText();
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

/// A test tokenizer carrying Inkling-2's message tokens: the specials the release tokenizer added, at the ids
/// `byteTokenizerForTests` gives them (the translator's `Ids` resolve from the tokenizer, not the release defaults).
fn inklingTestTokenizer(a: std.mem.Allocator, arena: std.mem.Allocator) !tokenizer_mod.Tokenizer {
    const specials = [_][]const u8{
        "<|message_model|>",
        "<|content_thinking|>",
        "<|content_text|>",
        "<|end_message|>",
        "<|content_invoke_tool_json|>",
        "<|content_model_end_sampling|>",
    };
    return tokenizer_mod.byteTokenizerForTests(a, arena, &specials);
}

fn inklingTestId(tok: *const tokenizer_mod.Tokenizer, spelling: []const u8) u32 {
    return tok.special_tokens.get(spelling).?;
}

/// The think and tool tags as the translator writes them, built so no source line carries them whole.
const think_open = "<" ++ "think>";
const think_close = "</" ++ "think>";
const tool_open = "<" ++ "tool_call>";
const tool_close = "</" ++ "tool_call>";

test "readingOf: Inkling-2's message tokens make the reading .messages" {
    const a = testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    var tok = try inklingTestTokenizer(a, arena_state.allocator());
    defer tokenizer_mod.deinitTestTokenizer(&tok);
    try testing.expectEqual(Reading.messages, readingOf(&tok));
    // One of the pair missing leaves the reading where the think tags leave it: `.text`.
    var lone = try tokenizer_mod.byteTokenizerForTests(a, arena_state.allocator(), &.{"<|message_model|>"});
    defer tokenizer_mod.deinitTestTokenizer(&lone);
    try testing.expectEqual(Reading.text, readingOf(&lone));
    var lone2 = try tokenizer_mod.byteTokenizerForTests(a, arena_state.allocator(), &.{"<|content_invoke_tool_json|>"});
    defer tokenizer_mod.deinitTestTokenizer(&lone2);
    try testing.expectEqual(Reading.text, readingOf(&lone2));
}

test "decodeReply: .messages translates a thought then the answer, matching the translator directly" {
    const a = testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    var tok = try inklingTestTokenizer(a, arena_state.allocator());
    defer tokenizer_mod.deinitTestTokenizer(&tok);
    const ids = [_]u32{
        inklingTestId(&tok, "<|message_model|>"),
        inklingTestId(&tok, "<|content_thinking|>"),
        'p', 'l', 'a', 'n',
        inklingTestId(&tok, "<|end_message|>"),
        inklingTestId(&tok, "<|message_model|>"),
        inklingTestId(&tok, "<|content_text|>"),
        'h', 'o', 'l', 'a',
        inklingTestId(&tok, "<|content_model_end_sampling|>"),
    };
    const text = try decodeReply(a, &tok, .messages, &ids);
    defer a.free(text);
    // What the translator produces directly, byte for byte.
    var tr = inkling2_reply.Translator{ .ids = messageIds(&tok) };
    defer tr.deinit(a);
    var direct = std.ArrayList(u8).empty;
    defer direct.deinit(a);
    for (ids) |id| {
        const piece = try tok.decode(a, &.{id});
        defer a.free(piece);
        try tr.push(a, id, piece, &direct);
    }
    try tr.flush(a, &direct);
    try testing.expectEqualStrings(direct.items, text);
    const want = try std.mem.concat(a, u8, &.{ think_open, "plan", think_close, "hola" });
    defer a.free(want);
    try testing.expectEqualStrings(want, text);
}

test "decodeReply: .messages streamed token by token matches the whole decode, a tool call JSON included" {
    const a = testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    var tok = try inklingTestTokenizer(a, arena_state.allocator());
    defer tokenizer_mod.deinitTestTokenizer(&tok);
    var ids = std.ArrayList(u32).empty;
    defer ids.deinit(a);
    // A header names the tool, then the call's JSON body, then the message and sampling ends.
    try ids.appendSlice(a, &.{
        inklingTestId(&tok, "<|message_model|>"),
        'l', 'o', 'o', 'k', 'u', 'p',
        inklingTestId(&tok, "<|content_invoke_tool_json|>"),
    });
    const body = "{\"name\":\"lookup\",\"args\":{\"q\":\"cats\"}}";
    for (body) |c| try ids.append(a, c);
    try ids.appendSlice(a, &.{
        inklingTestId(&tok, "<|end_message|>"),
        inklingTestId(&tok, "<|content_model_end_sampling|>"),
    });

    const whole = try decodeReply(a, &tok, .messages, ids.items);
    defer a.free(whole);
    const want = try std.mem.concat(a, u8, &.{ tool_open, "{\"name\":\"lookup\",\"arguments\":{\"q\":\"cats\"}}", tool_close });
    defer a.free(want);
    try testing.expectEqualStrings(want, whole);

    var dec: ReplyDecoder = .{ .reading = .messages };
    defer dec.deinit(a);
    var streamed = std.ArrayList(u8).empty;
    defer streamed.deinit(a);
    for (ids.items) |id| {
        const piece = try dec.decode(a, &tok, id);
        defer a.free(piece);
        try streamed.appendSlice(a, piece);
    }
    const tail = try dec.flushOwned(a);
    defer a.free(tail);
    try streamed.appendSlice(a, tail);
    try testing.expectEqualStrings(whole, streamed.items);
}
