//! Pure type-only ABI and shared POD data layouts for `text_chat.o` (`src/text_chat_unit.zig`).
//!
//! Imports ONLY lightweight leaves (`std`, `text/tokenizer_types.zig`, `text/tag_lead.zig`,
//! `chat_types.zig`) — NEVER any `template/*`, `text/tokenizer.zig`, `text/json_grammar.zig`,
//! `text/token_mask.zig`, `chat.zig`, `tool_calls/*`, `reply*.zig`, or `<arch>_chat.zig`.
//!
//! Every shared POD enum/struct/union is defined once here and re-exported by both the
//! `text_chat` facade (`src/text_chat.zig`) and the implementation modules inside `text_chat.o`,
//! guaranteeing 100% Zig type identity with zero casting or layout skew.
const std = @import("std");
const tokenizer_types = @import("text/tokenizer_types.zig");
const reply_lead = @import("text/tag_lead.zig");
const chat_types = @import("chat_types.zig");

pub const TokenizerOpaque = tokenizer_types.TokenizerOpaque;
pub const TokenizeCacheOpaque = tokenizer_types.TokenizeCacheOpaque;
pub const GrammarOpaque = tokenizer_types.GrammarOpaque;
pub const SchemaOpaque = tokenizer_types.SchemaOpaque;
pub const TokenBytesOpaque = tokenizer_types.TokenBytesOpaque;
pub const RegexNfaOpaque = tokenizer_types.RegexNfaOpaque;
pub const ReplyDecoderOpaque = tokenizer_types.ReplyDecoderOpaque;
pub const ReplyStreamOpaque = tokenizer_types.ReplyStreamOpaque;
pub const SchemaConstraintOpaque = opaque {};

pub const Constraint = struct {
    grammar: *GrammarOpaque,
    token_bytes: *const TokenBytesOpaque,
    mask_buf: []bool,
    proto: ?*const Protocol = null,
    pstate: ProtocolState = .{},
    pending_span: ?ConstraintSpan = null,
    row_masks: bool = false,
    token_bytes_len: usize = 0,

    pub fn rowsDraftable(self: *const Constraint) bool {
        if (!self.row_masks) return false;
        const proto = self.proto orelse return true;
        return proto.header_len == 0 and (self.pstate.phase == .reasoning or self.pstate.phase == .json_body);
    }

    pub inline fn activeMask(self: *const Constraint) []bool {
        return self.mask_buf[0..self.token_bytes_len];
    }
};

pub fn payloadRouted(constraint: ?*const Constraint) bool {
    const c = constraint orelse return false;
    return c.proto != null;
}

pub const SchemaConstraintInitOut = struct {
    handle: *SchemaConstraintOpaque,
    grammar: *GrammarOpaque,
    mask_buf: []bool,
    token_bytes_len: usize,
};

pub const PackTokenizerRaw = struct {
    tok: *TokenizerOpaque,
    stops: []const u32,
};

pub const WordRules = tokenizer_types.WordRules;
pub const FlaggedSpecial = tokenizer_types.FlaggedSpecial;
pub const PromptTokStats = tokenizer_types.PromptTokStats;
pub const Script = tokenizer_types.Script;
pub const SchemaVisitBudget = tokenizer_types.SchemaVisitBudget;
pub const SchemaDetail = tokenizer_types.SchemaDetail;
pub const MaskResult = tokenizer_types.MaskResult;

pub const ToolCall = chat_types.ToolCall;
pub const ImageDetail = chat_types.ImageDetail;
pub const ImageData = chat_types.ImageData;
pub const VisionPreproc = chat_types.VisionPreproc;
pub const AudioData = chat_types.AudioData;
pub const VideoData = chat_types.VideoData;
pub const MediaPart = chat_types.MediaPart;
pub const PlacedMedia = chat_types.PlacedMedia;
pub const Message = chat_types.Message;

// ── Chat config & text-join leaves ─────────────────────────────────────────────────────────────

pub const CompiledOpaque = opaque {};

pub const MAX_REQUEST_IMAGES: usize = 1024;
pub const max_json_nesting: usize = 256;

pub const request_roles = [_][]const u8{ "system", "developer", "user", "assistant", "tool", "function" };
pub const chat_roles = request_roles ++ [_][]const u8{"latest_reminder"};
pub const template_roles = [_][]const u8{ "system", "user", "assistant", "tool" };

pub fn isTemplateRole(role: []const u8) bool {
    for (template_roles) |r| if (std.mem.eql(u8, role, r)) return true;
    return false;
}

pub fn canonicalRole(role: []const u8) []const u8 {
    if (std.mem.eql(u8, role, "developer")) return "system";
    if (std.mem.eql(u8, role, "function")) return "tool";
    return role;
}

pub const JoinedText = struct { text: []const u8, owned: bool };

pub const TextJoin = struct {
    single: []const u8 = "",
    buf: std.ArrayList(u8) = .empty,
    n: usize = 0,

    pub fn add(self: *TextJoin, allocator: std.mem.Allocator, text: []const u8) !void {
        if (text.len == 0) return;
        self.n += 1;
        if (self.n == 1) {
            self.single = text;
            return;
        }
        if (self.n == 2) try self.buf.appendSlice(allocator, self.single);
        try self.buf.append(allocator, '\n');
        try self.buf.appendSlice(allocator, text);
    }

    pub fn len(self: *const TextJoin) usize {
        return if (self.n <= 1) self.single.len else self.buf.items.len;
    }

    pub fn finish(self: *TextJoin, allocator: std.mem.Allocator) !JoinedText {
        if (self.n <= 1) return .{ .text = self.single, .owned = false };
        return .{ .text = try self.buf.toOwnedSlice(allocator), .owned = true };
    }

    pub fn deinit(self: *TextJoin, allocator: std.mem.Allocator) void {
        self.buf.deinit(allocator);
    }
};

/// Layout-identical cross-unit representation of `chat.ChatConfig` (`compiled` type-erased).
pub const ChatConfigData = struct {
    chat_template: []const u8,
    bos_token: ?[]const u8,
    eos_token: ?[]const u8,
    add_bos_token: bool,
    allocator: std.mem.Allocator,
    preserve_thinking: ?bool = null,
    image_placeholder: ?[]const u8 = null,
    model_type: ?[]const u8 = null,
    compiled: ?*CompiledOpaque = null,
};

pub const ForcedCall = struct {
    sep: []u8,
    call: []u8,
    name_tails: []const []const u8,

    pub fn deinit(self: *ForcedCall, allocator: std.mem.Allocator) void {
        allocator.free(self.sep);
        allocator.free(self.call);
        for (self.name_tails) |t| allocator.free(t);
        allocator.free(self.name_tails);
    }
};

// ── Reply tags ─────────────────────────────────────────────────────────────────────────────────

pub const TagAt = struct { pos: usize, len: usize };

pub const Reading = enum {
    text,
    token,
    call_token,
    dsml,

    pub fn lead(self: Reading) []const u8 {
        return switch (self) {
            .text => "",
            .token, .call_token, .dsml => reply_lead.leadBytes(),
        };
    }

    pub fn open(self: Reading) []const u8 {
        return switch (self) {
            .text => "<think>",
            .token, .call_token, .dsml => comptime reply_lead.leadBytes() ++ "<think>",
        };
    }

    pub fn close(self: Reading) []const u8 {
        return switch (self) {
            .text => "</think>",
            .token, .call_token, .dsml => comptime reply_lead.leadBytes() ++ "</think>",
        };
    }

    pub fn readsChannel(self: Reading) bool {
        return self == .text;
    }
};

pub const ThinkTokens = struct { open: u32, close: u32, bracket: bool = false };
pub const bracket_open = "[THINK]";
pub const bracket_close = "[/THINK]";

pub const DecodeAppendSpan = struct {
    flush_end: usize,
    token_from: usize,
    token_to: usize,
};

pub const ReplyDecoderData = struct {
    reading: Reading,
    carry: [reply_lead.leadBytes().len - 1]u8 = undefined,
    carry_len: u8 = 0,

    pub fn hasHeld(self: *const ReplyDecoderData) bool {
        return self.carry_len > 0;
    }

    pub fn flush(self: *ReplyDecoderData) []const u8 {
        const n = self.carry_len;
        self.carry_len = 0;
        return self.carry[0..n];
    }
};

// ── Tool syntax & tool choice ──────────────────────────────────────────────────────────────────

pub const Dialect = enum {
    function_tag,
    arg_key,
    dsml,
    mistral,
};

pub const ParsedToolCall = struct {
    name: []const u8,
    arguments: []const u8,
    inferred: bool = false,
    bare_json: bool = false,
};

pub const ToolChoice = union(enum) {
    auto,
    none,
    required,
    named: []const u8,

    pub fn instruction(self: ToolChoice, allocator: std.mem.Allocator) !?[]u8 {
        return switch (self) {
            .auto, .none => null,
            .required => try allocator.dupe(u8, "\nYou MUST call one of the available functions. Do not respond with text."),
            .named => |name| try std.fmt.allocPrint(allocator, "\nYou MUST call the function \"{s}\". Do not respond with text.", .{name}),
        };
    }
};

pub const ToolChoiceFault = enum {
    none,
    no_tools_declared,
    undeclared_name,
};

// ── Think tags ─────────────────────────────────────────────────────────────────────────────────

pub const BARE_THINK_OPENER = "<think>";
pub const BARE_THINK_CLOSER = "</think>";

pub const opener_followers = [_]struct { text: []const u8, opens: bool }{
    .{ .text = "<｜latest_reminder｜>", .opens = true },
    .{ .text = "<｜action｜>", .opens = false },
};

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

pub const ThinkTailClass = enum { bare, bracket, none };

pub const ThinkSplitData = struct {
    reasoning_content: ?[]const u8,
    content: []const u8,
    closed: bool = false,
    reasoning_trimmed: bool = false,
};

pub const BudgetedReasoning = struct {
    text: []const u8,
    owned: bool,
    truncated: bool = false,
    total_tokens: usize = 0,
};

// ── Stop sequences ─────────────────────────────────────────────────────────────────────────────

pub const max_stops: usize = 64;

pub const StopHit = struct { index: usize, stop: []const u8 };

pub const StopSource = union(enum) {
    whole,
    gated: ?[]const u8,
};

pub const StopCut = struct {
    text: []const u8,
    stop: ?[]const u8,
};

pub const StopGateData = struct {
    stops: []const []const u8,
    held: std.ArrayList(u8) = .empty,
    carry: [3]u8 = undefined,
    carry_len: u8 = 0,
    matched: ?[]const u8 = null,
    released: usize = 0,

    pub fn deinit(self: *StopGateData, allocator: std.mem.Allocator) void {
        self.held.deinit(allocator);
    }

    pub fn hasHeld(self: *const StopGateData) bool {
        return self.held.items.len > 0 or self.carry_len > 0;
    }
};

// ── Reasoning protocol ─────────────────────────────────────────────────────────────────────────

pub const MAX_MARKER_BYTES = 128;
pub const MAX_FORCED_TOKENS = MAX_MARKER_BYTES;
pub const MAX_TRANSITION_TOKENS = 3 * MAX_FORCED_TOKENS;
pub const SUFFIX_TABLE_BYTES = MAX_MARKER_BYTES * MAX_FORCED_TOKENS;

pub const SuffixRun = struct { offset: u32, len: u8 };
pub const empty_suffix: [MAX_MARKER_BYTES]SuffixRun = @splat(.{ .offset = 0, .len = 0 });

pub const ConstraintSpan = struct { token_index: u32, byte_offset: u32 };

pub fn payloadByteOffset(token_bytes: ?[]const u8, suffix: []const u8) u32 {
    const b = token_bytes orelse return 0;
    std.debug.assert(suffix.len <= b.len);
    return @intCast(b.len - suffix.len);
}

pub fn openerCandidateBytesMatch(opener: []const u8, bytes: []const u8) bool {
    if (bytes.len == 0) return false;
    const without_lead = std.mem.trimStart(u8, bytes, " \t\r\n");
    if (without_lead.len > 0 and (std.mem.startsWith(u8, opener, without_lead) or std.mem.startsWith(u8, without_lead, opener))) return true;
    for (0..opener.len) |k| {
        const rest = opener[k..];
        if (std.mem.startsWith(u8, rest, bytes) or std.mem.startsWith(u8, bytes, rest)) return true;
    }
    return false;
}

pub const Phase = enum { choice, header, reasoning, json_body };

pub const Header = struct {
    text: []const u8,
    target: Phase,
    candidates: []const u32 = &.{},
    suffix: []const SuffixRun = &empty_suffix,
    tokens: []const u32 = &.{},
};

pub const Special = struct { id: u32, text: []const u8 };

pub const Protocol = struct {
    headers: [16]Header = undefined,
    header_len: u8 = 0,
    specials: [16]Special = undefined,
    special_len: u8 = 0,
    initial_phase: ?Phase = null,
    initial_cursor: u8 = 0,
    initial_candidates: u32 = 0,
    opener_atomic: ?u32 = null,
    closer_atomic: ?u32 = null,
    opener_candidates: []const u32 = &.{},
    opener_buf: [MAX_MARKER_BYTES]u8 = undefined,
    opener_len: u8 = 0,
    closer_buf: [MAX_MARKER_BYTES]u8 = undefined,
    closer_len: u8 = 0,
    forced_buf: [MAX_FORCED_TOKENS]u32 = undefined,
    forced_len: u8 = 0,
    closer_suffix: []const SuffixRun = &empty_suffix,
    closer_suffix_buf: []const u32 = &.{},
    opener_suffix: []const SuffixRun = &empty_suffix,
    opener_suffix_buf: []const u32 = &.{},
    closer_span_candidates: []const u32 = &.{},

    pub fn jsonOnly() Protocol {
        var p = Protocol{ .initial_phase = .json_body };
        _ = p.setCloser(BARE_THINK_CLOSER);
        return p;
    }

    /// Restricts the protocol to jump directly to the final JSON body.
    /// Must be called before compiling marker tokens; returns `false` if already compiled and rewriting headers would be needed.
    pub fn finalOnly(self: *Protocol, buffer: []u8) bool {
        const state = self.startState();
        if (state.phase == .json_body) return true;
        if (state.phase == .choice) {
            self.initial_phase = .json_body;
            return true;
        }
        var final: []const u8 = "";
        for (self.headers[0..self.header_len]) |rule| {
            if (rule.target == .json_body) {
                final = rule.text;
                break;
            }
        }
        if (state.phase == .header) {
            var finals: u32 = 0;
            for (self.headers[0..self.header_len], 0..) |rule, i| {
                if (rule.target == .json_body) finals |= @as(u32, 1) << @intCast(i);
            }
            if (state.header_candidates & finals != 0) {
                self.initial_candidates = state.header_candidates & finals;
                return true;
            }
        }
        if (self.isCompiled()) return false;
        var prefix: []const u8 = "";
        if (state.phase == .header) {
            for (self.headers[0..self.header_len], 0..) |rule, i| {
                if (state.header_candidates & (@as(u32, 1) << @intCast(i)) != 0) {
                    prefix = rule.text;
                    break;
                }
            }
        }
        const text = std.fmt.bufPrint(buffer, "{s}{s}{s}", .{ prefix, self.closerText(), final }) catch return false;
        self.header_len = 0;
        self.addHeader(text, .json_body);
        self.initial_phase = .header;
        self.initial_cursor = if (state.phase == .header) state.header_cursor else 0;
        self.initial_candidates = 1;
        return true;
    }

    fn isCompiled(self: *const Protocol) bool {
        if (self.closer_atomic != null or self.opener_atomic != null) return true;
        if (self.closer_suffix_buf.len != 0 or self.opener_suffix_buf.len != 0) return true;
        if (self.closer_suffix.ptr != &empty_suffix or self.opener_suffix.ptr != &empty_suffix) return true;
        if (self.closer_span_candidates.len != 0 or self.opener_candidates.len != 0) return true;
        if (self.forced_len != 0 or self.special_len != 0) return true;
        for (self.headers[0..self.header_len]) |h| {
            if (h.candidates.len != 0 or h.tokens.len != 0 or h.suffix.ptr != &empty_suffix) return true;
        }
        return false;
    }

    fn addHeader(self: *Protocol, text: []const u8, target: Phase) void {
        std.debug.assert(self.header_len < self.headers.len and text.len <= MAX_MARKER_BYTES);
        self.headers[self.header_len] = .{ .text = text, .target = target };
        self.header_len += 1;
    }

    pub fn allHeaders(self: *const Protocol) u32 {
        return (@as(u32, 1) << @intCast(self.header_len)) - 1;
    }

    pub fn startState(self: *const Protocol) ProtocolState {
        if (self.initial_phase) |phase| return .{
            .phase = phase,
            .header_cursor = self.initial_cursor,
            .header_candidates = self.initial_candidates,
        };
        return if (self.openerText() == null) ProtocolState.initPromptOpened() else ProtocolState.initChoice();
    }

    pub fn tokenText(self: *const Protocol, id: u32, ordinary: ?[]const u8) ?[]const u8 {
        if (ordinary) |bytes| return bytes;
        for (self.specials[0..self.special_len]) |special| {
            if (id == special.id) return special.text;
        }
        return null;
    }

    pub fn openerText(self: *const Protocol) ?[]const u8 {
        if (self.opener_len == 0) return null;
        return self.opener_buf[0..self.opener_len];
    }

    pub fn closerText(self: *const Protocol) []const u8 {
        return self.closer_buf[0..self.closer_len];
    }

    pub fn forcedIds(self: *const Protocol) []const u32 {
        return self.forced_buf[0..self.forced_len];
    }

    fn storeMarker(buf: *[MAX_MARKER_BYTES]u8, len: *u8, text: []const u8) bool {
        if (text.len == 0 or text.len > MAX_MARKER_BYTES) return false;
        @memcpy(buf[0..text.len], text);
        len.* = @intCast(text.len);
        return true;
    }

    pub fn setOpener(self: *Protocol, text: []const u8) bool {
        return storeMarker(&self.opener_buf, &self.opener_len, text);
    }

    pub fn setCloser(self: *Protocol, text: []const u8) bool {
        return storeMarker(&self.closer_buf, &self.closer_len, text);
    }

    pub fn setForced(self: *Protocol, ids: []const u32) bool {
        if (ids.len == 0 or ids.len > MAX_FORCED_TOKENS) return false;
        @memcpy(self.forced_buf[0..ids.len], ids);
        self.forced_len = @intCast(ids.len);
        return true;
    }

    pub fn recoveryRemaining(self: *const Protocol) []const u32 {
        if (self.closer_atomic != null) return &.{};
        return self.forcedIds();
    }

    pub fn recoveryTokenCount(self: *const Protocol) usize {
        if (self.closer_atomic != null) return 1;
        return self.forced_len;
    }

    pub fn planRecovery(self: *const Protocol, state: *const ProtocolState, out: *[MAX_TRANSITION_TOKENS]u32) ?usize {
        var n: usize = 0;
        if (state.phase == .header) {
            var selected: ?usize = null;
            for (self.headers[0..self.header_len], 0..) |rule, i| {
                if (state.header_candidates & (@as(u32, 1) << @intCast(i)) == 0) continue;
                if (selected == null or rule.target == .json_body) selected = i;
                if (rule.target == .json_body) break;
            }
            const rule = self.headers[selected orelse return null];
            n = appendRecovery(rule.suffix, rule.tokens, state.header_cursor, out, n) orelse return null;
            if (rule.target == .json_body) return n;
        }
        if (state.phase == .choice and state.open_cursor > 0) {
            const cursor: usize = state.open_cursor;
            if (cursor < self.opener_len) {
                const run = self.opener_suffix[cursor];
                if (run.len == 0) return null;
                if (n + run.len > out.len) return null;
                @memcpy(out[n..][0..run.len], self.opener_suffix_buf[run.offset..][0..run.len]);
                n += run.len;
            }
        }
        if (state.close_match > 0 and state.close_match < self.closer_len) {
            const run = self.closer_suffix[state.close_match];
            if (run.len == 0) return null;
            if (n + run.len > out.len) return null;
            @memcpy(out[n..][0..run.len], self.closer_suffix_buf[run.offset..][0..run.len]);
            n += run.len;
        } else if (self.closer_atomic) |aid| {
            if (n + 1 > out.len) return null;
            out[n] = aid;
            n += 1;
        } else {
            const full = self.forcedIds();
            if (n + full.len > out.len) return null;
            @memcpy(out[n..][0..full.len], full);
            n += full.len;
        }
        if (self.header_len > 0) {
            for (self.headers[0..self.header_len]) |rule| {
                if (rule.target == .json_body) {
                    return appendRecovery(rule.suffix, rule.tokens, 0, out, n);
                }
            }
            return null;
        }
        return n;
    }
};

fn appendRecovery(table: []const SuffixRun, tokens: []const u32, cursor: usize, out: []u32, n: usize) ?usize {
    if (cursor >= table.len) return null;
    const run = table[cursor];
    if (run.len == 0 or n + run.len > out.len) return null;
    @memcpy(out[n..][0..run.len], tokens[run.offset..][0..run.len]);
    return n + run.len;
}

pub const ProtocolState = struct {
    phase: Phase = .json_body,
    header_cursor: u8 = 0,
    header_candidates: u32 = 0,
    invalid: bool = false,
    open_cursor: u8 = 0,
    close_match: u8 = 0,
    tail: [MAX_MARKER_BYTES]u8 = undefined,
    tail_len: u8 = 0,
    recovering: bool = false,
    forced_cursor: u16 = 0,
    pending_len: u16 = 0,
    pending: [MAX_TRANSITION_TOKENS]u32 = undefined,

    pub fn initPromptOpened() ProtocolState {
        return .{ .phase = .reasoning };
    }

    pub fn initChoice() ProtocolState {
        return .{ .phase = .choice };
    }
};

pub const ChoiceOutcome = union(enum) {
    progress,
    opened,
    payload: []const u8,
    json,
};

pub const DeliveryData = struct {
    proto: *const Protocol,
    header_state: ProtocolState,
    token_index: u32 = 0,
    raw_bytes: usize = 0,
    consumed_bytes: usize = 0,
    payload_byte: ?usize = null,
    opener_cursor: usize = 0,
    opened: bool,
    pending: [MAX_MARKER_BYTES]u8 = undefined,
    pending_len: usize = 0,
    lead_pending: [reply_lead.leadBytes().len]u8 = undefined,
    lead_len: u8 = 0,
    reasoning_started: bool = false,
    content_started: bool = false,
    held_ws: std.ArrayList(u8) = .empty,
    reasoning: std.ArrayList(u8) = .empty,
    content: std.ArrayList(u8) = .empty,

    pub fn init(proto: *const Protocol) DeliveryData {
        return .{ .proto = proto, .header_state = proto.startState(), .opened = proto.openerText() == null };
    }

    pub fn deinit(self: *DeliveryData, allocator: std.mem.Allocator) void {
        self.held_ws.deinit(allocator);
        self.reasoning.deinit(allocator);
        self.content.deinit(allocator);
    }

    pub fn noteToken(self: *DeliveryData, len: usize, span: ?ConstraintSpan) void {
        if (span) |s| {
            if (s.token_index == self.token_index) self.payload_byte = self.raw_bytes + s.byte_offset;
        }
        self.raw_bytes += len;
        self.token_index += 1;
    }

    pub fn clearOutput(self: *DeliveryData) void {
        self.reasoning.clearRetainingCapacity();
        self.content.clearRetainingCapacity();
    }
};

// ── Decode constraints & row grammar ───────────────────────────────────────────────────────────

pub const CallForce = struct {
    forced: []const u32,
    call_at: usize,
    closer_id: ?u32,
    opener: [1]u32 = .{0},
    phase: CallForce.Phase,
    last: u32,
    names: []const []const u32 = &.{},
    names_flat: []const u32 = &.{},
    choice_buf: []u32 = &.{},
    name_from: ?usize = null,
    cursor: usize = 0,
    queue: []const u32 = &.{},

    pub const Phase = enum { open, thinking, answer, name, done };
    pub const Decision = union(enum) { sample, force: u32, choose: []const u32 };

    pub fn pending(self: *const CallForce) bool {
        return self.phase != .done or self.queue.len > 0;
    }

    pub fn decide(self: *CallForce, published: []const u32) Decision {
        while (self.cursor < published.len) : (self.cursor += 1) {
            const id = published[self.cursor];
            if (self.phase == .thinking and self.closer_id != null and id == self.closer_id.?) self.phase = .answer;
            self.last = id;
        }
        if (self.queue.len == 0) switch (self.phase) {
            .open => {
                self.queue = &self.opener;
                self.phase = .thinking;
            },
            .answer => {
                const after_closer = self.closer_id != null and self.last == self.closer_id.?;
                self.queue = if (after_closer) self.forced else self.forced[self.call_at..];
                self.phase = if (self.names.len > 0) .name else .done;
            },
            .name => return self.nextNameToken(published),
            .thinking, .done => return .sample,
        };
        if (self.queue.len == 0) return if (self.phase == .name) self.nextNameToken(published) else .sample;
        const id = self.queue[0];
        self.queue = self.queue[1..];
        return .{ .force = id };
    }

    fn nextNameToken(self: *CallForce, published: []const u32) Decision {
        const from = self.name_from orelse published.len;
        self.name_from = from;
        const typed = published[from..];
        var n: usize = 0;
        var complete = false;
        for (self.names) |name| {
            if (name.len < typed.len or !std.mem.eql(u32, name[0..typed.len], typed)) continue;
            if (name.len == typed.len) {
                complete = true;
                break;
            }
            if (std.mem.indexOfScalar(u32, self.choice_buf[0..n], name[typed.len]) == null) {
                self.choice_buf[n] = name[typed.len];
                n += 1;
            }
        }
        if (!complete and n == 1) return .{ .force = self.choice_buf[0] };
        if (!complete and n > 1) return .{ .choose = self.choice_buf[0..n] };
        self.phase = .done;
        return .sample;
    }

    pub fn deinit(self: *CallForce, allocator: std.mem.Allocator) void {
        allocator.free(self.forced);
        allocator.free(self.names_flat);
        allocator.free(self.names);
        allocator.free(self.choice_buf);
    }
};

pub const ThinkBound = struct {
    budget: u32,
    opener_id: ?u32,
    closer_id: u32,
    forced: []const u32,
    in_think: bool,
    count: u32 = 0,
    cursor: usize = 0,
    fired: bool = false,

    pub fn observe(self: *ThinkBound, ids: []const u32) void {
        while (self.cursor < ids.len) : (self.cursor += 1) {
            const id = ids[self.cursor];
            if (id == self.closer_id) {
                self.in_think = false;
            } else if (self.opener_id != null and id == self.opener_id.?) {
                self.in_think = true;
                self.count = 0;
            } else if (self.in_think) {
                self.count += 1;
            }
        }
    }

    pub fn due(self: *const ThinkBound) bool {
        return !self.fired and self.in_think and self.count >= self.budget;
    }

    pub fn wouldBeDue(self: *const ThinkBound, ids: []const u32) bool {
        var copy = self.*;
        copy.observe(ids);
        return copy.due();
    }

    pub fn room(self: *const ThinkBound) ?u32 {
        if (self.fired or !self.in_think) return null;
        return self.budget -| self.count;
    }
};

pub fn forcedBoundaryCanContinue(completion_tokens: u32, max_tokens: u32, transition_tokens: usize) bool {
    return @as(u64, completion_tokens) +| @as(u64, transition_tokens) +| 1 <= max_tokens;
}

pub const RowGrammarAdvance = struct {
    crossed: bool = false,
    suffix: []const u8 = &.{},
};

pub const RowGrammarError = error{ InvalidProtocolTransition, InvalidProtocolPayload, UnsupportedPhase } || std.mem.Allocator.Error;

pub const RowGrammarMask = enum { open, masked };

pub const RowGrammarPlanned = struct {
    rows: usize,
    masked: bool,
};

pub const RowGrammarView = struct {
    grammar: *GrammarOpaque,
    token_bytes: *const TokenBytesOpaque,
    proto: ?*const Protocol,
    pstate: *ProtocolState,
    eos_ids: []const u32,
};

// ── Tool progress, reply, and reply stream ─────────────────────────────────────────────────────

pub const ProgressOpened = struct { id: []u8, name: []u8 };

pub const ProgressBeat = enum { open, tick };

pub const ProgressBeatAt = union(enum) {
    open: usize,
    tick,

    pub fn beat(self: ProgressBeatAt) ProgressBeat {
        return switch (self) {
            .open => .open,
            .tick => .tick,
        };
    }
};

pub const ProgressOwed = enum { arguments, whole };

pub const ProgressPolicy = struct {
    closed_thought_first: bool = false,
    id_prefix: []const u8 = "call",
};

pub const Progress = struct {
    opened: ?ProgressOpened = null,
    detached: bool = false,

    pub fn deinit(self: *Progress, allocator: std.mem.Allocator) void {
        if (self.opened) |o| {
            allocator.free(o.id);
            allocator.free(o.name);
        }
        self.opened = null;
    }

    pub fn settle(self: *Progress, first: ?ParsedToolCall) void {
        const o = self.opened orelse return;
        self.detached = if (first) |f| !std.mem.eql(u8, o.name, f.name) else true;
    }

    pub fn at(self: *const Progress, index: usize) usize {
        return index + @intFromBool(self.detached);
    }

    pub fn owed(self: *const Progress, index: usize) ProgressOwed {
        return if (self.opened != null and !self.detached and index == 0) .arguments else .whole;
    }

    pub fn cut(self: *const Progress) ?ProgressOpened {
        const o = self.opened orelse return null;
        return if (self.detached) o else null;
    }

    pub fn cutEnding(self: *const Progress) ?[]const u8 {
        _ = self;
        return null;
    }
};

pub const write_file_heads = [_][]const u8{
    "<tool_call>\n<function=write_file>\n<parameter=path>\nreport.md\n</parameter>\n<parameter=content>\n",
    "<tool_calls:opensource><tool_call>write_file<arg_key>path</arg_key><arg_value>report.md</arg_value><arg_key>content</arg_key><arg_value>",
    "<tool_calls:opensource><tool_call:opensource>write_file<arg_key:opensource>path</arg_key:opensource><arg_value:opensource>report.md</arg_value:opensource><arg_key:opensource>content</arg_key:opensource><arg_value:opensource>",
};

pub const thought_continued = "continued_after_thought";
pub const thought_loop = "repetition_loop_after_thought";
pub const timeout_details = "timeout";
pub const thought_timeout = "timeout_after_thought";
pub const tool_call_cut = "tool_call_cut";

pub const ThoughtKept = enum {
    max_tokens,
    template_drops_thought,
    render_failed,
    images,
    json_schema,
    continuation_request,

    pub fn details(self: ThoughtKept) []const u8 {
        return switch (self) {
            inline else => |k| "thought_not_continued:" ++ @tagName(k),
        };
    }
};

pub fn toolCallFinishReason(pre_parse: []const u8) []const u8 {
    return if (std.mem.eql(u8, pre_parse, "length")) "length" else "tool_calls";
}

pub fn shouldParseToolCalls(finish_details: ?[]const u8) bool {
    const d = finish_details orelse return true;
    return !std.mem.eql(u8, d, "repetition_loop") and !std.mem.eql(u8, d, thought_loop);
}

pub fn thoughtDetailsJson(details: []const u8) ?[]const u8 {
    if (std.mem.eql(u8, details, thought_continued)) return "{\"type\":\"continued_after_thought\",\"message\":\"continued after the thought ended the turn\"}";
    if (std.mem.eql(u8, details, thought_loop)) return "{\"type\":\"repetition_loop\",\"continued_after_thought\":true}";
    if (std.mem.eql(u8, details, timeout_details)) return "{\"type\":\"timeout\"}";
    if (std.mem.eql(u8, details, thought_timeout)) return "{\"type\":\"timeout\",\"continued_after_thought\":true}";
    inline for (comptime std.enums.values(ThoughtKept)) |k| {
        if (std.mem.eql(u8, details, k.details())) return "{\"type\":\"thought_ended_turn\",\"not_continued\":\"" ++ @tagName(k) ++ "\"}";
    }
    return null;
}

const kept_details = blk: {
    const kept = std.enums.values(ThoughtKept);
    var out: [kept.len][]const u8 = undefined;
    for (kept, 0..) |k, i| out[i] = k.details();
    break :blk out;
};

pub fn thoughtDetailsField(comptime key: []const u8, details: ?[]const u8) []const u8 {
    const d = details orelse return "";
    inline for ([_][]const u8{ thought_continued, thought_loop, timeout_details, thought_timeout } ++ kept_details) |v| {
        if (std.mem.eql(u8, d, v)) return ",\"" ++ key ++ "\":" ++ comptime thoughtDetailsJson(v).?;
    }
    return "";
}

pub const ReplyOrigin = struct {
    reading: Reading,
    dialect: ?Dialect,
    opens_think: bool = false,
    model_ended: bool = false,
};

pub const ReplyDeclined = struct {
    name: ?[]u8,

    pub fn deinit(self: ReplyDeclined, allocator: std.mem.Allocator) void {
        if (self.name) |n| allocator.free(n);
    }
};

pub const ToolReply = struct {
    preamble: []const u8,
    calls: []ParsedToolCall,

    pub fn deinit(self: ToolReply, allocator: std.mem.Allocator) void {
        for (self.calls) |tc| {
            allocator.free(tc.name);
            allocator.free(tc.arguments);
        }
        allocator.free(self.calls);
    }
};

pub const ReplyGenerated = struct {
    text: []const u8,
    source: StopSource,
    finish_reason: []const u8,
    finish_details: ?[]const u8,
};

pub const ReplyAsk = struct {
    reading: Reading,
    stops: []const []const u8,
    normalize: bool,
    has_tools: bool,
    tools_json: ?[]const u8,
    allow_parallel: bool,
    dialect: ?Dialect,
    opens_think: bool,
};

pub const ReplySettled = struct {
    text: []const u8,
    stop: ?[]const u8,
    finish_reason: []const u8,
    reply: ?ToolReply,
    declined: ?ReplyDeclined,
    normalized: ?[]u8,

    pub fn deinit(self: ReplySettled, allocator: std.mem.Allocator) void {
        if (self.reply) |r| r.deinit(allocator);
        if (self.declined) |d| d.deinit(allocator);
        if (self.normalized) |n| allocator.free(n);
    }
};

pub const StreamToolBeat = struct {
    beat: ProgressBeat,
    opened: ProgressOpened,
};

pub const StreamEvent = union(enum) {
    reasoning_delta: []const u8,
    reasoning_close,
    budget_exhausted,
    content_delta: []const u8,
    tool_beat: StreamToolBeat,
};

pub const StreamConfig = struct {
    reading: Reading,
    prompt_opened_think: bool,
    enable_thinking: bool = false,
    surface_budget: i32 = -1,
    constrained_proto: ?*const Protocol = null,
    has_tools: bool = false,
    live_tool_gate: bool = true,
    tools_json: ?[]const u8 = null,
    allow_parallel_tools: bool = true,
    dialect: ?Dialect = null,
    tool_progress_policy: ProgressPolicy = .{},
    stop_sequences: []const []const u8 = &.{},
    capture_raw_text: bool = false,
    capture_delivered_reasoning: bool = false,
};

pub const GatedSettlement = struct {
    settled: ?ReplySettled = null,
    finish_reason: []const u8,
    events: []const StreamEvent,

    pub fn deinit(self: *GatedSettlement, allocator: std.mem.Allocator) void {
        if (self.settled) |s| s.deinit(allocator);
    }
};

pub const TokenizeCacheKey = struct {
    hash: u64,
    bytes: []u8,
};

pub const TokenizeCacheEntryMeta = struct {
    key: u64,
    last_used: u64,
};

pub const RegexError = error{
    InvalidPattern,
    UnsupportedConstruct,
    RegexTooDeep,
    OutOfMemory,
};

/// Comptime-verified layout check between layout-identical structs (mirrors `media_types.assertIdenticalLayout`).
pub fn assertIdenticalLayout(comptime A: type, comptime B: type) void {
    if (@sizeOf(A) != @sizeOf(B) or @alignOf(A) != @alignOf(B)) {
        @compileError("text_chat ABI layout mismatch: " ++ @typeName(A) ++ " vs " ++ @typeName(B));
    }
    const ai = @typeInfo(A).@"struct";
    const bi = @typeInfo(B).@"struct";
    if (ai.field_names.len != bi.field_names.len) {
        @compileError("text_chat ABI field count mismatch: " ++ @typeName(A) ++ " vs " ++ @typeName(B));
    }
    inline for (ai.field_names, bi.field_names, ai.field_types, bi.field_types) |an, bn, at, bt| {
        if (!std.mem.eql(u8, an, bn)) {
            @compileError("text_chat ABI field name mismatch: " ++ an ++ " vs " ++ bn);
        }
        if (@offsetOf(A, an) != @offsetOf(B, bn)) {
            @compileError("text_chat ABI field offset mismatch on " ++ an);
        }
        if (@sizeOf(at) != @sizeOf(bt) or @alignOf(at) != @alignOf(bt)) {
            @compileError("text_chat ABI field size/align mismatch on " ++ an);
        }
    }
}

pub inline fn bitReinterpret(comptime Dst: type, src: anytype) Dst {
    comptime assertIdenticalLayout(@TypeOf(src), Dst);
    var out: Dst = undefined;
    @memcpy(std.mem.asBytes(&out), std.mem.asBytes(&src));
    return out;
}
