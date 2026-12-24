//! Leaf primitives for reading a reply's structural tags and inline code spans:
//! forward needle cursor (`Next`), inline backtick code spans (`Spans`), tag-lead
//! marking and stripping (`tag_lead`, `Reading`, `ReplyDecoder`, `decodeReply`,
//! `withoutLead`), and `Tags` search over think/channel tags. Imports only `std`
//! and `tokenizer.zig` so `tool_syntax`, `tool_reading`, `stop_sequences`,
//! `think_tags`, `tool_calls`, `tool_schema`, and `chat` layer strictly above it.
const std = @import("std");
const shared_cell = @import("shared_cell.zig");
const testing = std.testing;
const tokenizer_mod = @import("text/tokenizer.zig");
const Tokenizer = tokenizer_mod.Tokenizer;
const reply_lead = @import("text/tag_lead.zig");
const abi = @import("text_chat_abi.zig");

/// Bytes every reading search has covered on this thread (the tool-call reading and the think-tag passes beside it): a
/// test holds the work of a whole reply to a multiple of its text, so a pass that rereads the text per call shows.
pub const work_tls = shared_cell.SharedThreadLocalOwned(.text_chat, usize, "reply_tags_work_tls", 0);
pub inline fn workPtr() *usize {
    return work_tls.get();
}

/// Records that a reading search covered `n` bytes.
pub fn charge(n: usize) void {
    work_tls.get().* +|= n;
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

pub const TagAt = abi.TagAt;

/// Length of the complete tag `base>` at the START of `text` (base "<think" matches "<think>").
pub fn tagLenAt(text: []const u8, comptime base: []const u8) ?usize {
    if (text.len <= base.len or !std.mem.startsWith(u8, text, base) or text[base.len] != '>') return null;
    return base.len + 1;
}

/// `tagLenAt`, or the `base:opensource>` spelling for call tags.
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

/// Length of the trailing bytes of `s` that could still GROW into one of `tags` with more bytes: the half of a tag a
/// chunk ends on. A complete tag is no prefix, and a tail no tag starts with is text.
pub fn partialTagTailLen(s: []const u8, tags: []const []const u8) usize {
    var best: usize = 0;
    for (tags) |tag| {
        if (tag.len == 0) continue;
        var l = @min(s.len, tag.len - 1);
        while (l > best) : (l -= 1) {
            if (std.mem.endsWith(u8, s, tag[0..l])) {
                best = l;
                break;
            }
        }
    }
    return best;
}

/// The last think closer that ends at or before `end` in a template's render, in the plain spelling, `:opensource`
/// `</think:opensource>`, or Mistral 5's `[/THINK]`: a render spells what the template writes, where generated text
/// decodes to the plain tag.
pub fn lastRenderedCloseBefore(text: []const u8, end: usize) ?TagAt {
    var best: ?TagAt = null;
    var before = end;
    while (std.mem.lastIndexOf(u8, text[0..before], "</think")) |at| {
        if (callTagLenAt(text[at..], "</think")) |len| if (at + len <= end) {
            best = .{ .pos = at, .len = len };
            break;
        };
        before = at;
    }
    const mistral_close = "[/THINK]";
    if (std.mem.lastIndexOf(u8, text[0..end], mistral_close)) |at| {
        if (best == null or at > best.?.pos) best = .{ .pos = at, .len = mistral_close.len };
    }
    return best;
}

/// The bytes a reply's text carries before a think tag the model wrote as its own special token
/// (`decodeReply`); a Unicode noncharacter, so a plain piece never spells it.
pub const tag_lead = reply_lead.tag_lead;

/// How a reply's text tells the model's structure from text that spells it: resolved once for a model from its
/// tokenizer (`readingOf`), and the one value every reading of a reply takes.
pub const Reading = abi.Reading;

/// The added tokens that open a call where the opener is one token. DeepSeek's `｜DSML｜` follows a plain `<`, so its
/// opener is not one token and is read as text (`Reading.dsml`).
pub const call_opener_tokens = [_][]const u8{ "<tool_call>", "<tool_calls:opensource>", "<tool_call:opensource>", "[TOOL_CALLS]" };
const dsml_token = "｜DSML｜";

pub const recipient_start_token = "<|start|>";
pub const recipient_message_token = "<|message|>";
pub const recipient_eom_token = "<|eom|>";
pub const recipient_start_mark = tag_lead ++ recipient_start_token;
pub const recipient_message_mark = tag_lead ++ recipient_message_token;
pub const recipient_eom_mark = tag_lead ++ recipient_eom_token;

pub const RecipientTokens = struct { start: u32, message: u32, eom: u32 };

pub fn recipientTokens(tok: *const Tokenizer) ?RecipientTokens {
    const start = addedToken(tok, recipient_start_token) orelse return null;
    const message = addedToken(tok, recipient_message_token) orelse return null;
    const eom = addedToken(tok, recipient_eom_token) orelse return null;
    return .{ .start = start, .message = message, .eom = eom };
}

// ── Muse-Glimmer-1.5 multi-message recipient protocol (`Reading.recipient_token`) ──

pub const RecipientKind = enum { self, visible, tool, invalid_role };

fn kindOfRecipientName(recip: []const u8) RecipientKind {
    if (std.mem.eql(u8, recip, "self")) return .self;
    if (recip.len == 0 or std.mem.eql(u8, recip, "commentary") or std.mem.eql(u8, recip, "user")) return .visible;
    return .tool;
}

/// True when the text after `<|start|>` cannot be (or grow into, when `!done`) the `assistant` role.
pub fn recipientRoleInvalid(hdr: []const u8, done: bool) bool {
    const trimmed = std.mem.trimStart(u8, hdr, " \t\r\n");
    if (trimmed.len == 0) return done;
    const role_end = std.mem.indexOfAny(u8, trimmed, " \t\r\n") orelse trimmed.len;
    const role = trimmed[0..role_end];
    return if (done or role_end < trimmed.len)
        !std.mem.eql(u8, role, "assistant")
    else
        !std.mem.startsWith(u8, "assistant", role);
}

/// Classify a decoded `.recipient_token` message header (`to=self`, `assistant to=read_file`, `user`, etc.).
/// After an explicit `<|start|>` (`after_start == true`), any role other than `assistant` returns `.invalid_role`.
pub fn classifyRecipientHeader(hdr: []const u8, after_start: bool) RecipientKind {
    const h = std.mem.trim(u8, hdr, " \t\r\n");
    if (after_start) {
        const role_end = std.mem.indexOfAny(u8, h, " \t\r\n") orelse h.len;
        if (!std.mem.eql(u8, h[0..role_end], "assistant")) return .invalid_role;
        const rest = std.mem.trimStart(u8, h[role_end..], " \t\r\n");
        if (rest.len == 0) return .visible;
        return if (std.mem.startsWith(u8, rest, "to="))
            kindOfRecipientName(std.mem.trim(u8, rest[3..], " \t\r\n"))
        else
            .invalid_role;
    }
    if (std.mem.startsWith(u8, h, "to=")) return kindOfRecipientName(std.mem.trim(u8, h[3..], " \t\r\n"));
    if (std.mem.startsWith(u8, h, "assistant") and (h.len == "assistant".len or std.ascii.isWhitespace(h["assistant".len]))) {
        const rest = std.mem.trimStart(u8, h["assistant".len..], " \t\r\n");
        if (rest.len == 0) return .visible;
        if (std.mem.startsWith(u8, rest, "to=")) return kindOfRecipientName(std.mem.trim(u8, rest[3..], " \t\r\n"));
    }
    return .visible;
}

fn isToPrefix(s: []const u8) bool {
    if (std.mem.startsWith(u8, "to=", s)) return true;
    return std.mem.startsWith(u8, s, "to=") and std.mem.indexOfAny(u8, s[3..], " \t") == null;
}

/// True when `buf` (trimmed of leading whitespace) is empty or looks like an incomplete single-line
/// recipient header (`t`, `to`, `to=<name>`, `assistant`, `assistant to=<name>`) rather than plain prose.
pub fn looksLikeRecipientHeaderPrefix(buf: []const u8) bool {
    const h = std.mem.trimStart(u8, buf, " \t\r\n");
    if (h.len == 0) return true;
    if (std.mem.indexOfAny(u8, h, "\r\n") != null) return false;
    if (isToPrefix(h)) return true;
    if (std.mem.startsWith(u8, "assistant", h)) return true;
    if (std.mem.startsWith(u8, h, "assistant") and (h.len == "assistant".len or h["assistant".len] == ' ' or h["assistant".len] == '\t')) {
        const rest = std.mem.trimStart(u8, h["assistant".len..], " \t");
        return rest.len == 0 or isToPrefix(rest);
    }
    return false;
}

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
/// (`<|start|>user`, `<|start|>system`, `<|start|>developer`, `<|start|>tool ...`, or empty `<|start|><|message|>`).
/// Plain-text `<|start|>` without `tag_lead` is literal text and is never cut.
pub fn recipientHallucinationCut(reading: Reading, text: []const u8) []const u8 {
    if (reading != .recipient_token) return text;
    var pos: usize = 0;
    while (std.mem.indexOfPos(u8, text, pos, recipient_start_mark)) |at| {
        const after_start = at + recipient_start_mark.len;
        const next_mark = earliest3(
            std.mem.indexOfPos(u8, text, after_start, recipient_message_mark),
            std.mem.indexOfPos(u8, text, after_start, recipient_eom_mark),
            std.mem.indexOfPos(u8, text, after_start, recipient_start_mark),
        ) orelse text.len;
        if (recipientRoleInvalid(text[after_start..next_mark], next_mark < text.len)) return text[0..at];
        pos = after_start;
    }
    return text;
}

pub fn hasRecipientMarkers(text: []const u8) bool {
    return std.mem.indexOf(u8, text, recipient_message_mark) != null or
        std.mem.indexOf(u8, text, recipient_eom_mark) != null or
        std.mem.indexOf(u8, text, recipient_start_mark) != null;
}

/// True when `text` is an unnormalized `.recipient_token` reply carrying raw recipient framing markers.
pub fn isRawRecipientText(reading: Reading, text: []const u8) bool {
    return reading == .recipient_token and
        !std.mem.startsWith(u8, text, Reading.token.open()) and
        hasRecipientMarkers(text);
}

pub const RecipientBlock = struct {
    kind: RecipientKind,
    body: []const u8,
    body_start: usize,
    body_end: usize,
    closed: bool,
};

/// Single-pass iterator over decoded `.recipient_token` messages, shared across `tool_reading`,
/// `think_tags`, and `reply`.
pub const RecipientBlockIter = struct {
    cut: []const u8,
    pos: usize = 0,
    ever_saw_marker: bool = false,

    pub fn next(self: *RecipientBlockIter) ?RecipientBlock {
        while (self.pos < self.cut.len) {
            const raw_start = self.pos;
            while (self.pos < self.cut.len and std.ascii.isWhitespace(self.cut[self.pos])) : (self.pos += 1) {}
            if (self.pos >= self.cut.len) return null;
            if (std.mem.startsWith(u8, self.cut[self.pos..], recipient_eom_mark)) {
                self.ever_saw_marker = true;
                self.pos += recipient_eom_mark.len;
                continue;
            }
            const after_start = std.mem.startsWith(u8, self.cut[self.pos..], recipient_start_mark);
            if (after_start) {
                self.ever_saw_marker = true;
                self.pos += recipient_start_mark.len;
            }
            const msg_at = std.mem.indexOfPos(u8, self.cut, self.pos, recipient_message_mark);
            const eom_at = std.mem.indexOfPos(u8, self.cut, self.pos, recipient_eom_mark);
            const start_at = std.mem.indexOfPos(u8, self.cut, self.pos, recipient_start_mark);
            const next_delim = earliest3(eom_at, start_at, null);
            if (msg_at != null and (next_delim == null or msg_at.? < next_delim.?)) {
                self.ever_saw_marker = true;
                const kind = classifyRecipientHeader(self.cut[self.pos..msg_at.?], after_start);
                if (kind == .invalid_role) {
                    self.pos = self.cut.len;
                    return null;
                }
                const body_start = msg_at.? + recipient_message_mark.len;
                const next_eom = std.mem.indexOfPos(u8, self.cut, body_start, recipient_eom_mark);
                const next_start = std.mem.indexOfPos(u8, self.cut, body_start, recipient_start_mark);
                const body_end = earliest3(next_eom, next_start, null) orelse self.cut.len;
                self.pos = if (next_eom != null and body_end == next_eom.?) body_end + recipient_eom_mark.len else body_end;
                return .{
                    .kind = kind,
                    .body = self.cut[body_start..body_end],
                    .body_start = body_start,
                    .body_end = body_end,
                    .closed = body_end < self.cut.len,
                };
            }
            if (next_delim) |nd| {
                const was_first = !after_start and !self.ever_saw_marker;
                self.ever_saw_marker = true;
                const prefix = self.cut[raw_start..nd];
                self.pos = if (eom_at != null and nd == eom_at.?) nd + recipient_eom_mark.len else nd;
                if (was_first and !looksLikeRecipientHeaderPrefix(prefix)) {
                    return .{
                        .kind = .visible,
                        .body = prefix,
                        .body_start = raw_start,
                        .body_end = nd,
                        .closed = true,
                    };
                }
            } else {
                self.pos = self.cut.len;
                return null;
            }
        }
        return null;
    }
};

/// The reading of a model's replies, from its tokenizer and bound template facts. `.recipient_token`
/// when the tokenizer has `<|start|>`, `<|message|>`, `<|eom|>` and the bound template emits
/// `assistant to=self<|message|>`; `.text` unless both think tags are added tokens (Qwen,
/// DeepSeek; `:opensource` pairs alias to them); then `.call_token` when a call opener is an added
/// token, `.dsml` when the DSML marker is, else `.token`.
pub fn readingOf(tok: *const Tokenizer) Reading {
    if (tok.has_recipient_protocol and recipientTokens(tok) != null) return .recipient_token;
    if (thinkTokens(tok) == null) return .text;
    for (call_opener_tokens) |t| if (addedToken(tok, t) != null) return .call_token;
    return if (addedToken(tok, dsml_token) != null) .dsml else .token;
}

/// The id of the added token whose text is `spelling`, or null.
fn addedToken(tok: *const Tokenizer, spelling: []const u8) ?u32 {
    const id = tok.special_tokens.get(spelling) orelse return null;
    return if (std.mem.eql(u8, tok.id_to_token.get(id) orelse return null, spelling)) id else null;
}

pub const ThinkTokens = abi.ThinkTokens;

pub const bracket_open = abi.bracket_open;
pub const bracket_close = abi.bracket_close;

pub fn thinkTokens(tok: *const Tokenizer) ?ThinkTokens {
    if (addedToken(tok, "<think>")) |open| if (addedToken(tok, "</think>")) |close|
        return .{ .open = open, .close = close, .bracket = false };
    if (addedToken(tok, bracket_open)) |open| if (addedToken(tok, bracket_close)) |close|
        return .{ .open = open, .close = close, .bracket = true };
    return null;
}

/// The spelling a reply's text carries behind `tag_lead` for the token `id`, or null for a plain piece.
fn markedSpelling(tok: *const Tokenizer, reading: Reading, think: ThinkTokens, id: u32) ?[]const u8 {
    if (id == think.open) return if (think.bracket) bracket_open else "<think>";
    if (id == think.close) return if (think.bracket) bracket_close else "</think>";
    if (reading == .call_token) for (call_opener_tokens) |t| if (addedToken(tok, t) == id) return t;
    return null;
}

fn markedRecipientSpelling(rt: RecipientTokens, id: u32) ?[]const u8 {
    if (id == rt.start) return recipient_start_token;
    if (id == rt.message) return recipient_message_token;
    if (id == rt.eom) return recipient_eom_token;
    return null;
}

fn markedTokenSpelling(tok: *const Tokenizer, reading: Reading, id: u32) !?[]const u8 {
    if (reading == .recipient_token) {
        const rt = recipientTokens(tok) orelse return error.ThinkTokensMissing;
        return markedRecipientSpelling(rt, id);
    }
    const think = thinkTokens(tok) orelse return error.ThinkTokensMissing;
    return markedSpelling(tok, reading, think, id);
}

/// A reply's tokens as the text every reply surface reads. A structural token of the reading (a think tag; in
/// `.call_token` a call opener; in `.recipient_token` `<|start|>`, `<|message|>`, `<|eom|>`) is `tag_lead` and
/// its spelling; a noncharacter a plain piece spells is the replacement character, so no plain text carries the lead.
pub fn decodeReply(allocator: std.mem.Allocator, tok: *const Tokenizer, reading: Reading, ids: []const u32) ![]u8 {
    if (reading == .text) return tok.decode(allocator, ids);
    if (reading == .recipient_token) {
        if (recipientTokens(tok) == null) return error.ThinkTokensMissing;
    } else if (thinkTokens(tok) == null) return error.ThinkTokensMissing;
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    var run: usize = 0;
    for (ids, 0..) |id, i| {
        const spelling = (try markedTokenSpelling(tok, reading, id)) orelse continue;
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
        if (try markedTokenSpelling(tok, self.reading, id)) |spelling| {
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
        const carried: usize = self.carry_len;
        if (had_carry) {
            try scratch.appendSlice(allocator, self.carry[0..self.carry_len]);
            self.carry_len = 0;
        }
        try tok.decodeAppend(allocator, id, scratch);
        if (std.mem.indexOfScalar(u8, scratch.items, tag_lead[0]) == null) {
            try out.appendSlice(allocator, scratch.items);
            const flush_end = before + carried;
            return .{ .flush_end = flush_end, .token_from = flush_end, .token_to = out.items.len };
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
        // The carried bytes end where their own output ends: the whole replacement character they completed with this
        // token's leading bytes (never inside it), the bytes they spelled out, or nothing while they stay carried.
        const flush_end = if (!had_carry)
            before
        else if (std.mem.startsWith(u8, scratch.items, tag_lead))
            before + "\u{fffd}".len
        else
            @min(before + carried, out.items.len);
        return .{ .flush_end = flush_end, .token_from = flush_end, .token_to = out.items.len };
    }

    /// Single-token counterpart to `decode` that reuses caller-owned `out` (cleared via `clearRetainingCapacity`),
    /// avoiding per-token heap allocations once warmed. Returned slice borrows `out` until the next `out` mutation.
    pub fn decodeInto(
        self: *ReplyDecoder,
        allocator: std.mem.Allocator,
        tok: *const Tokenizer,
        token_id: u32,
        out: *std.ArrayList(u8),
    ) ![]const u8 {
        out.clearRetainingCapacity();
        if (self.reading == .text) {
            try tok.decodeAppend(allocator, token_id, out);
            return out.items;
        }
        if (try markedTokenSpelling(tok, self.reading, token_id)) |spelling| {
            const n = self.carry_len;
            try out.ensureUnusedCapacity(allocator, n + tag_lead.len + spelling.len);
            if (n > 0) {
                out.appendSliceAssumeCapacity(self.carry[0..n]);
                self.carry_len = 0;
            }
            out.appendSliceAssumeCapacity(tag_lead);
            out.appendSliceAssumeCapacity(spelling);
            return out.items;
        }
        if (self.carry_len > 0) {
            try out.appendSlice(allocator, self.carry[0..self.carry_len]);
        }
        try tok.decodeAppend(allocator, token_id, out);
        self.carry_len = 0;

        if (std.mem.indexOfScalar(u8, out.items, tag_lead[0]) == null) {
            return out.items;
        }
        // `tag_lead` (U+FDD1) and U+FFFD are both 3 UTF-8 bytes, so sanitization is strictly in-place.
        comptime std.debug.assert(tag_lead.len == "\u{fffd}".len);
        var from: usize = 0;
        while (std.mem.indexOfPos(u8, out.items, from, tag_lead)) |at| {
            @memcpy(out.items[at..][0..tag_lead.len], "\u{fffd}");
            from = at + tag_lead.len;
        }
        const tail = out.items[from..];
        const hold: usize = if (std.mem.endsWith(u8, tail, tag_lead[0..2]))
            2
        else if (std.mem.endsWith(u8, tail, tag_lead[0..1]))
            1
        else
            0;
        if (hold > 0) {
            @memcpy(self.carry[0..hold], tail[tail.len - hold ..]);
            self.carry_len = @intCast(hold);
            out.shrinkRetainingCapacity(out.items.len - hold);
        }
        return out.items;
    }

    pub fn decode(self: *ReplyDecoder, allocator: std.mem.Allocator, tok: *const Tokenizer, id: u32) ![]u8 {
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(allocator);
        _ = try self.decodeInto(allocator, tok, id, &out);
        return out.toOwnedSlice(allocator);
    }
};

/// Bytes of `tag_lead` that end right before `at` (0 or its length).
pub const leadLenBefore = reply_lead.leadLenBefore;

/// Bytes of `tag_lead` that start at `at` (0 or its length).
pub const leadLenAt = reply_lead.leadLenAt;

/// `text` as a reader that knows no call lead takes it, owned, or null when it is the same bytes: a call opener the
/// model wrote as its token stands bare, and `<tool_call` / `[TOOL_CALLS]` spelled by plain pieces carries `tag_lead`
/// after its opening delimiter, so no scan reads it as an opener and `withoutLead` gives its bytes back. The
/// `.call_token` reading of a text is the `.token` reading of this one.
pub fn tokenOpenersAsText(allocator: std.mem.Allocator, text: []const u8) !?[]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    var copied: usize = 0;
    var from: usize = 0;
    while (nextTokenOpener(text, from)) |at| : (from = at + 1) {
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

fn nextTokenOpener(text: []const u8, from: usize) ?usize {
    const a = std.mem.indexOfPos(u8, text, from, "<tool_call");
    const b = std.mem.indexOfPos(u8, text, from, "[TOOL_CALLS]");
    if (a) |pa| return if (b) |pb| @min(pa, pb) else pa;
    return b;
}

/// `text` without any `tag_lead`, owned, or null when it holds none. The one exit of the lead: every JSON string the server
/// writes (`json_text.jsonEscape`) and every parsed call (`tool_calls.parseToolCallsOpen`) takes this,
/// so a tag no scan consumed reaches a client as the tag the model wrote and never with its lead.
pub const withoutLead = reply_lead.withoutLead;

/// Byte length of `text` with every `tag_lead` removed (zero allocation).
pub const bareLen = reply_lead.bareLen;

/// Whether `text` contains any `tag_lead` marker (zero allocation).
pub const hasLead = reply_lead.hasLead;

/// Length of the think opener that STARTS `text` in this reading (its lead included).
pub fn thinkOpenLenAt(reading: Reading, text: []const u8) ?usize {
    const lead = reading.lead();
    if (!std.mem.startsWith(u8, text, lead)) return null;
    const rest = text[lead.len..];
    if (thinkOpenTagLenAt(rest)) |l| return lead.len + l;
    if (reading != .text and std.mem.startsWith(u8, rest, bracket_open)) return lead.len + bracket_open.len;
    return null;
}

/// Length of the think closer that STARTS `text` in this reading (its lead included).
pub fn thinkCloseLenAt(reading: Reading, text: []const u8) ?usize {
    const lead = reading.lead();
    if (!std.mem.startsWith(u8, text, lead)) return null;
    const rest = text[lead.len..];
    if (thinkCloseTagLenAt(rest)) |l| return lead.len + l;
    if (reading != .text and std.mem.startsWith(u8, rest, bracket_close)) return lead.len + bracket_close.len;
    return null;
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
    bracket_open_next: Next = .{ .needle = tag_lead ++ bracket_open },
    bracket_close_next: Next = .{ .needle = tag_lead ++ bracket_close },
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
        const think = tag == .think_open or tag == .think_close;
        const lead = if (think) self.reading.lead() else "";
        const bracket_match: ?TagAt = if (think and self.reading != .text) blk: {
            const bn = if (tag == .think_open) &self.bracket_open_next else &self.bracket_close_next;
            const pos = bn.find(text, from) orelse break :blk null;
            break :blk .{ .pos = pos, .len = bn.needle.len };
        } else null;
        var i = from;
        while (n.find(text, i)) |p| : (i = p + n.needle.len) {
            if (bracket_match) |bm| if (p >= bm.pos + lead.len) break;
            const len = switch (tag) {
                .think_open => thinkOpenTagLenAt(text[p..]),
                .think_close => thinkCloseTagLenAt(text[p..]),
                .channel_thought, .channel_close => n.needle.len,
            } orelse continue;
            // A special token is structure wherever it stands: only plain text needs its quoting read from backticks.
            const quotable = think and self.reading == .text;
            if (p < lead.len or !std.mem.eql(u8, text[p - lead.len .. p], lead)) continue;
            const at = p - lead.len;
            if (bracket_match) |bm| if (at >= bm.pos) break;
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
        return bracket_match;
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

    var os_tok = try tokenizer_mod.byteTokenizerForTests(a, arena_state.allocator(), &.{ "<think:opensource>", "</think:opensource>", "<tool_calls:opensource>", "<tool_call:opensource>" });
    defer tokenizer_mod.deinitTestTokenizer(&os_tok);
    try tokenizer_mod.aliasOpensourceTags(&os_tok);
    try testing.expectEqual(Reading.call_token, readingOf(&os_tok));
    const wrapped = try decodeReply(a, &os_tok, .call_token, &.{ os_tok.special_tokens.get("<tool_calls:opensource>").?, os_tok.special_tokens.get("<tool_call>").? });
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

test "ReplyDecoder.decodeAppend: carried lead bytes end where their own output ends, never inside the replacement character" {
    const a = testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    var tok = try tokenizer_mod.byteTokenizerForTests(a, arena_state.allocator(), &.{ "<think>", "</think>" });
    defer tokenizer_mod.deinitTestTokenizer(&tok);
    try testing.expectEqual(Reading.token, readingOf(&tok));
    var dec: ReplyDecoder = .{ .reading = .token };
    var out = std.ArrayList(u8).empty;
    defer out.deinit(a);
    var scratch = std.ArrayList(u8).empty;
    defer scratch.deinit(a);
    // A lead split across byte tokens: nothing ships and each token's span is empty until the lead completes.
    for ([_]u32{ 0xEF, 0xB7 }) |id| {
        const s = try dec.decodeAppend(a, &tok, id, &out, &scratch);
        try testing.expectEqual(@as(usize, 0), s.flush_end);
        try testing.expectEqual(s.flush_end, s.token_from);
        try testing.expectEqual(@as(usize, 0), s.token_to);
    }
    // 0x91 completes the lead: one replacement character, and the carried bytes end at its end (never mid-codepoint).
    const done = try dec.decodeAppend(a, &tok, 0x91, &out, &scratch);
    try testing.expectEqualStrings("\u{fffd}", out.items);
    try testing.expectEqual(@as(usize, 3), done.flush_end);
    try testing.expectEqual(done.flush_end, done.token_from);
    try testing.expectEqual(@as(usize, 3), done.token_to);
    try testing.expect(!dec.hasHeld());
    // A carried byte the next token diverges from ships raw: it ends before the token's own bytes.
    _ = try dec.decodeAppend(a, &tok, 0xEF, &out, &scratch);
    const diverged = try dec.decodeAppend(a, &tok, 'a', &out, &scratch);
    try testing.expectEqualStrings("\u{fffd}\xefa", out.items);
    try testing.expectEqual(@as(usize, 4), diverged.flush_end);
    try testing.expectEqual(diverged.flush_end, diverged.token_from);
    try testing.expectEqual(@as(usize, 5), diverged.token_to);
    // A lead a plain token spells whole belongs to that token alone.
    const addPlainToken = struct {
        fn run(t: *Tokenizer, arena: std.mem.Allocator, id: u32, raw_bytes: []const u8) !void {
            var enc = std.ArrayList(u8).empty;
            defer enc.deinit(arena);
            for (raw_bytes) |b| {
                var buf: [4]u8 = undefined;
                const n = try std.unicode.utf8Encode(t.byte_to_unicode[b], &buf);
                try enc.appendSlice(arena, buf[0..n]);
            }
            try t.id_to_token.put(id, try arena.dupe(u8, enc.items));
        }
    }.run;
    const whole_lead_id: u32 = 300;
    const complete_tail_id: u32 = 301;
    try addPlainToken(&tok, arena_state.allocator(), whole_lead_id, "\u{fdd1}");
    try addPlainToken(&tok, arena_state.allocator(), complete_tail_id, "\x91tail");

    const whole = try dec.decodeAppend(a, &tok, whole_lead_id, &out, &scratch);
    try testing.expectEqualStrings("\u{fffd}\xefa\u{fffd}", out.items);
    try testing.expectEqual(@as(usize, 5), whole.flush_end);
    try testing.expectEqual(@as(usize, 5), whole.token_from);
    try testing.expectEqual(@as(usize, 8), whole.token_to);
    try testing.expect(!dec.hasHeld());

    // A multi-byte token completing a carried lead with trailing bytes: flush_end covers `\u{fffd}`,
    // and token_from..token_to covers the trailing bytes.
    _ = try dec.decodeAppend(a, &tok, 0xEF, &out, &scratch);
    _ = try dec.decodeAppend(a, &tok, 0xB7, &out, &scratch);
    const tail_done = try dec.decodeAppend(a, &tok, complete_tail_id, &out, &scratch);
    try testing.expectEqualStrings("\u{fffd}\xefa\u{fffd}\u{fffd}tail", out.items);
    try testing.expectEqual(@as(usize, 11), tail_done.flush_end);
    try testing.expectEqual(@as(usize, 11), tail_done.token_from);
    try testing.expectEqual(@as(usize, 15), tail_done.token_to);
    try testing.expect(!dec.hasHeld());

    // Consecutive 0xEF bytes: the second flushes the first raw byte and carries the second without advancing token_to.
    const ef1 = try dec.decodeAppend(a, &tok, 0xEF, &out, &scratch);
    try testing.expectEqual(@as(usize, 15), ef1.flush_end);
    try testing.expectEqual(@as(usize, 15), ef1.token_from);
    try testing.expectEqual(@as(usize, 15), ef1.token_to);
    try testing.expect(dec.hasHeld());
    const ef2 = try dec.decodeAppend(a, &tok, 0xEF, &out, &scratch);
    try testing.expectEqualStrings("\u{fffd}\xefa\u{fffd}\u{fffd}tail\xef", out.items);
    try testing.expectEqual(@as(usize, 16), ef2.flush_end);
    try testing.expectEqual(@as(usize, 16), ef2.token_from);
    try testing.expectEqual(@as(usize, 16), ef2.token_to);
    try testing.expect(dec.hasHeld());
}

test "partialTagTailLen: a chunk's trailing partial opener or closer prefix is held, a diverged one is not" {
    // A BPE token may split a tag across two chunks: the half a chunk ends on must wait, never ship as text.
    const openers = [_][]const u8{ "<think>", "<|channel>thought" };
    const closers = [_][]const u8{ "</think>", "<channel|>" };
    try testing.expectEqual(@as(usize, 2), partialTagTailLen("<t", &openers));
    try testing.expectEqual(@as(usize, 6), partialTagTailLen("<think", &openers));
    try testing.expectEqual(@as(usize, 15), partialTagTailLen("<|channel>thoug", &openers));
    try testing.expectEqual(@as(usize, 1), partialTagTailLen("a <", &openers));
    try testing.expectEqual(@as(usize, 7), partialTagTailLen("a </think", &closers));
    // A complete tag is structure, not a prefix to hold; a diverged tail is text.
    try testing.expectEqual(@as(usize, 0), partialTagTailLen("<think>", &openers));
    try testing.expectEqual(@as(usize, 0), partialTagTailLen("<table", &openers));
    try testing.expectEqual(@as(usize, 0), partialTagTailLen("thought", &openers));
    try testing.expectEqual(@as(usize, 0), partialTagTailLen("", &openers));
    // An empty tag in the list holds nothing (and never underflows).
    try testing.expectEqual(@as(usize, 0), partialTagTailLen("x", &.{""}));
    try testing.expectEqual(@as(usize, 1), partialTagTailLen("a <", &.{ "", "<think>" }));
}

test "ReplyDecoder.decodeInto: bit-exact parity with decode and decodeReply across readings, UTF-8, and tag_lead splits" {
    const a = testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    var tok = try tokenizer_mod.byteTokenizerForTests(a, arena_state.allocator(), &.{ "<think>", "</think>", "<tool_call>" });
    defer tokenizer_mod.deinitTestTokenizer(&tok);

    const addPlainToken = struct {
        fn run(t: *Tokenizer, arena: std.mem.Allocator, id: u32, raw_bytes: []const u8) !void {
            var enc = std.ArrayList(u8).empty;
            defer enc.deinit(arena);
            for (raw_bytes) |b| {
                var buf: [4]u8 = undefined;
                const n = try std.unicode.utf8Encode(t.byte_to_unicode[b], &buf);
                try enc.appendSlice(arena, buf[0..n]);
            }
            try t.id_to_token.put(id, try arena.dupe(u8, enc.items));
        }
    }.run;

    const whole_lead_id: u32 = 300;
    const mixed_lead_id: u32 = 301;
    const multi_word_id: u32 = 302;
    try addPlainToken(&tok, arena_state.allocator(), whole_lead_id, "\u{fdd1}");
    try addPlainToken(&tok, arena_state.allocator(), mixed_lead_id, "pre\u{fdd1}mid\u{fdd1}\xEF\xB7");
    try addPlainToken(&tok, arena_state.allocator(), multi_word_id, "hello world!");

    const open_id = tok.special_tokens.get("<think>").?;
    const close_id = tok.special_tokens.get("</think>").?;
    const call_id = tok.special_tokens.get("<tool_call>").?;

    const seq = [_]u32{
        open_id, 'p', 'l', 'a', 'n',
        0xF0, 0x9F, 0x8E, 0x89, // 4-byte emoji split across tokens
        0xEF, 0xB7, 0x91, // split tag_lead -> U+FFFD
        0xEF, 0xB7, 0x90, // U+FDD0 (shares 2-byte prefix with tag_lead)
        0xEF, 0xEF, 0xB7, 0x91, // stray 0xEF followed by split tag_lead
        whole_lead_id, mixed_lead_id, 0x91, // carried 0xEF 0xB7 completed by 0x91
        0xEF,          0xB7,    close_id, // partial carry flushed before special token
        multi_word_id, call_id, 'o',
        'k',
        0xEF, 0xB7, // trailing carry flushed at EOF
    };

    for ([_]Reading{ .text, .token, .call_token, .dsml }) |reading| {
        const whole = try decodeReply(a, &tok, reading, &seq);
        defer a.free(whole);

        var dec_alloc: ReplyDecoder = .{ .reading = reading };
        var dec_into: ReplyDecoder = .{ .reading = reading };
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(a);
        var all_alloc: std.ArrayList(u8) = .empty;
        defer all_alloc.deinit(a);
        var all_into: std.ArrayList(u8) = .empty;
        defer all_into.deinit(a);

        for (seq) |id| {
            const a_piece = try dec_alloc.decode(a, &tok, id);
            defer a.free(a_piece);
            const i_piece = try dec_into.decodeInto(a, &tok, id, &buf);
            // Every single token's emitted bytes and carry state must be bit-exact.
            try testing.expectEqualStrings(a_piece, i_piece);
            try testing.expectEqual(dec_alloc.hasHeld(), dec_into.hasHeld());
            try all_alloc.appendSlice(a, a_piece);
            try all_into.appendSlice(a, i_piece);
        }
        try all_alloc.appendSlice(a, dec_alloc.flush());
        try all_into.appendSlice(a, dec_into.flush());

        try testing.expectEqualStrings(whole, all_alloc.items);
        try testing.expectEqualStrings(whole, all_into.items);
    }
}

test "ReplyDecoder.decodeInto: zero steady-state allocations over 1,000 tokens" {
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

    const a = testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    var tok = try tokenizer_mod.byteTokenizerForTests(a, arena_state.allocator(), &.{ "<think>", "</think>", "<tool_call>" });
    defer tokenizer_mod.deinitTestTokenizer(&tok);
    const open_id = tok.special_tokens.get("<think>").?;
    const close_id = tok.special_tokens.get("</think>").?;
    const call_id = tok.special_tokens.get("<tool_call>").?;

    const pattern = [_]u32{ open_id, 'h', 'e', 'l', 'l', 'o', 0xEF, 0xB7, 0x91, close_id, 'w', 'o', 'r', 'l', 'd', call_id };

    for ([_]Reading{ .text, .call_token }) |reading| {
        var counter = CountingAllocator{ .child = a };
        const ca = counter.allocator();

        var dec: ReplyDecoder = .{ .reading = reading };
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(ca);

        // Warmup pass over one full pattern so `buf` reaches steady-state capacity.
        for (pattern) |id| _ = try dec.decodeInto(ca, &tok, id, &buf);
        const allocs_after_warmup = counter.alloc_count + counter.remap_count;
        try testing.expect(allocs_after_warmup <= 4);

        // 1,000 steady-state tokens must perform 0 heap allocations.
        var total_bytes: usize = 0;
        for (0..1000) |i| {
            const piece = try dec.decodeInto(ca, &tok, pattern[i % pattern.len], &buf);
            total_bytes += piece.len;
        }
        try testing.expect(total_bytes > 0);
        try testing.expectEqual(allocs_after_warmup, counter.alloc_count + counter.remap_count);
    }
}

test "decodeReply preserves native [THINK] and [/THINK] spellings behind tag_lead" {
    const a = testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    var tok = try tokenizer_mod.byteTokenizerForTests(a, arena_state.allocator(), &.{
        "[THINK]", "[/THINK]", "[TOOL_CALLS]",
    });
    defer tokenizer_mod.deinitTestTokenizer(&tok);
    try testing.expectEqual(Reading.call_token, readingOf(&tok));
    const open = tok.special_tokens.get("[THINK]").?;
    const close = tok.special_tokens.get("[/THINK]").?;
    const ids = [_]u32{ open, 'a', close, 'b', '[', 'T', 'H', 'I', 'N', 'K', ']' };
    const decoded = try decodeReply(a, &tok, .call_token, &ids);
    defer a.free(decoded);
    try testing.expectEqualStrings(tag_lead ++ "[THINK]a" ++ tag_lead ++ "[/THINK]b[THINK]", decoded);
    const bare = (try withoutLead(a, decoded)).?;
    defer a.free(bare);
    try testing.expectEqualStrings("[THINK]a[/THINK]b[THINK]", bare);

    // Token readings match bracket tags behind tag_lead, never plain prose spellings.
    try testing.expectEqual(@as(?usize, tag_lead.len + "[THINK]".len), thinkOpenLenAt(.call_token, decoded));
    try testing.expectEqual(@as(?usize, null), thinkOpenLenAt(.text, "[THINK]a"));
    try testing.expectEqual(@as(?usize, tag_lead.len + "[/THINK]".len), thinkCloseLenAt(.call_token, tag_lead ++ "[/THINK]"));
    try testing.expectEqual(@as(?usize, null), thinkCloseLenAt(.text, "[/THINK]"));

    var tags: Tags = .{ .reading = .call_token };
    try testing.expectEqual(@as(?TagAt, .{ .pos = 0, .len = tag_lead.len + "[THINK]".len }), tags.find(.think_open, decoded, 0));
    try testing.expectEqual(@as(?TagAt, null), tags.find(.think_open, decoded, tag_lead.len + "[THINK]".len));
    try testing.expectEqual(@as(?TagAt, .{ .pos = tag_lead.len + "[THINK]a".len, .len = tag_lead.len + "[/THINK]".len }), tags.find(.think_close, decoded, 0));
}
