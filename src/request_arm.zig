//! Request-arming and reply-boundary helpers extracted from `server.zig` and
//! `responses_api.zig`: think-block detection (`promptOpensThink`), decode-time
//! thinking bounds (`armThinkBound`, `loopCloseBound`), forced tool-call arming
//! (`armCallForce`, `noneCallOpener`), reasoning-protocol resolution
//! (`resolveReasoningProtocol`), constrained-response splitting
//! (`splitConstrainedResponse`), `finish_details` formatting, and completion
//! special-token filtering.
//!
//! Strictly MLX-free and host-tier (`src/tests_host.zig`).
const std = @import("std");
const tokenizer_mod = @import("text_chat.zig").tokenizer;
const Tokenizer = tokenizer_mod.Tokenizer;
const chat_mod = @import("text_chat.zig").chat;
const think_tags = @import("text_chat.zig").think_tags;
const tool_calls_mod = @import("text_chat.zig").tool_calls;
const decode_constraints = @import("text_chat.zig").decode_constraints;
const rp_mod = @import("text_chat.zig").reasoning_protocol;
const reply_tags = @import("text_chat.zig").reply_tags;
const reply_mod = @import("text_chat.zig").reply;
const log = @import("log.zig");

pub fn parseOnOff(word: []const u8) ?bool {
    if (std.mem.eql(u8, word, "on")) return true;
    if (std.mem.eql(u8, word, "off")) return false;
    return null;
}

/// True when the rendered generation prompt ends inside a template-opened
/// think block (Qwen 3.5/3.6 render `…assistant\n<think>\n` when thinking is
/// on). Decodes the last few prompt tokens — cheap, engine-agnostic, and
/// independent of the tokenize cache. Drives the unclosed-think split policy
/// in `think_tags.splitThinkBlock` so a length-truncated thought never leaks into
/// visible content.
pub fn promptOpensThink(
    allocator: std.mem.Allocator,
    tok: *const Tokenizer,
    prompt_ids: []const u32,
) bool {
    if (prompt_ids.len == 0) return false;
    const think = reply_tags.thinkTokens(tok);
    const open = (if (think) |t| t.open else atomicTokenId(allocator, tok, think_tags.BARE_THINK_OPENER)) orelse
        return promptTailOpensThink(allocator, tok, prompt_ids);
    const close = if (think) |t| t.close else atomicTokenId(allocator, tok, think_tags.BARE_THINK_CLOSER);
    var cut: [think_tags.turn_boundaries.len]?u32 = undefined;
    for (think_tags.turn_boundaries, 0..) |text, i| cut[i] = tok.specialTokenId(text);
    // Walk back to the last marker so a filled turn (e.g. a long reminder standing inside `<think>`)
    // keeps its reasoning channel regardless of length.
    var at = prompt_ids.len;
    while (at > 0) {
        at -= 1;
        const id = prompt_ids[at];
        if (close) |c| if (id == c) return false;
        for (cut) |maybe| if (maybe) |c| if (c == id) return false;
        if (id == open) break;
    } else return false;
    const after = prompt_ids[at + 1 ..];
    if (after.len > 0) for (think_tags.opener_followers) |f| {
        const id = tok.specialTokenId(f.text) orelse continue;
        if (after[0] == id) return f.opens;
    };
    const rest = tok.decode(allocator, after) catch return false;
    defer allocator.free(rest);
    return std.mem.trim(u8, rest, "\n\r\t ").len == 0;
}

/// The tail a tokenizer without an atomic opener is read by: its last few tokens, decoded.
fn promptTailOpensThink(allocator: std.mem.Allocator, tok: *const Tokenizer, prompt_ids: []const u32) bool {
    const n = @min(prompt_ids.len, 64);
    const tail = tok.decode(allocator, prompt_ids[prompt_ids.len - n ..]) catch return false;
    defer allocator.free(tail);
    return think_tags.promptTailOpensThink(tail);
}

/// One token id for `text`, or null when the tokenizer spells it in pieces.
pub fn atomicTokenId(allocator: std.mem.Allocator, tok: *const Tokenizer, text: []const u8) ?u32 {
    const ids = tok.encode(allocator, text) catch return null;
    defer allocator.free(ids);
    return if (ids.len == 1) ids[0] else null;
}

/// Qwen's own thinking-budget recipe: the model is told time is up, then the
/// closer is committed and the answer follows.
pub const THINK_BOUND_EARLY_STOP = "\n\nConsidering the limited time by the user, I have to give the solution based on the thinking directly now.\n";

/// Arm a decode-time thinking bound for this request, or null when nothing
/// bounds it (`budget < 0`, where `-1` is the "no cap" sentinel while HTTP
/// ingress rejects `<= -2`; thinking off; markers not atomic). `forced` is
/// allocated; the caller frees it after generation.
pub fn armThinkBound(
    allocator: std.mem.Allocator,
    model_loaded: bool,
    chat_config: ?*const chat_mod.ChatConfig,
    tok: *const Tokenizer,
    prompt_ids: []const u32,
    enable_thinking: bool,
    budget: i32,
) ?decode_constraints.ThinkBound {
    if (budget < 0) return null;
    return thinkBoundWithBudget(allocator, model_loaded, chat_config, tok, prompt_ids, enable_thinking, @intCast(budget), true);
}

/// The bound a loop convicted inside a thought closes it with, built when the loop is convicted.
pub fn loopCloseBound(
    allocator: std.mem.Allocator,
    model_loaded: bool,
    chat_config: ?*const chat_mod.ChatConfig,
    tok: *const Tokenizer,
    prompt_ids: []const u32,
    enable_thinking: bool,
) ?decode_constraints.ThinkBound {
    return thinkBoundWithBudget(allocator, model_loaded, chat_config, tok, prompt_ids, enable_thinking, std.math.maxInt(u32), false);
}

/// What a budget-closed thought commits: the early-stop line, the closer, and the separator the template writes before
/// an answer, so the turn reads back as the template would have written it. Null when the template writes no closer.
fn thinkBoundForced(allocator: std.mem.Allocator, tok: *const Tokenizer, chat_config: *const chat_mod.ChatConfig, closer: u32) !?[]u32 {
    const sep = (try chat_mod.answerSeparator(allocator, chat_config)) orelse return null;
    defer allocator.free(sep);
    const stop_ids = try tok.encode(allocator, THINK_BOUND_EARLY_STOP);
    defer allocator.free(stop_ids);
    const sep_ids = try tok.encode(allocator, sep);
    defer allocator.free(sep_ids);
    const forced = try allocator.alloc(u32, stop_ids.len + 1 + sep_ids.len);
    @memcpy(forced[0..stop_ids.len], stop_ids);
    forced[stop_ids.len] = closer;
    @memcpy(forced[stop_ids.len + 1 ..], sep_ids);
    return forced;
}

fn thinkBoundWithBudget(
    allocator: std.mem.Allocator,
    model_loaded: bool,
    chat_config_opt: ?*const chat_mod.ChatConfig,
    tok: *const Tokenizer,
    prompt_ids: []const u32,
    enable_thinking: bool,
    budget: u32,
    announce: bool,
) ?decode_constraints.ThinkBound {
    if (!enable_thinking or !model_loaded) return null;
    const think = reply_tags.thinkTokens(tok);
    const closer = (if (think) |t| t.close else atomicTokenId(allocator, tok, think_tags.BARE_THINK_CLOSER)) orelse {
        if (announce) log.info("  reasoning budget {d}: think markers are not atomic tokens, delivery cap only\n", .{budget});
        return null;
    };
    const opener = if (think) |t| t.open else atomicTokenId(allocator, tok, think_tags.BARE_THINK_OPENER);
    const opened = promptOpensThink(allocator, tok, prompt_ids);
    if (opener == null and !opened) return null;

    const chat_config = chat_config_opt orelse return null;
    const closed = thinkBoundForced(allocator, tok, chat_config, closer) catch return null;
    const forced = closed orelse {
        if (announce) log.info("  reasoning budget {d}: the template writes no closer before an answer, delivery cap only\n", .{budget});
        return null;
    };
    if (announce) log.info("  reasoning budget {d}: enforced in-stream\n", .{budget});
    return .{ .budget = budget, .opener_id = opener, .closer_id = closer, .forced = forced, .in_think = opened };
}

pub const TOOL_CHOICE_UNDECLARED = "tool_choice names a function that is not in tools";
pub const TOOL_CHOICE_REQUIRES_TOOLS = "tool_choice requires at least one tool in tools";

/// The decode-time half of tool_choice "none": the template's call opener, appended to `eos_ids`
/// when it is one token so a model that sees earlier calls in the history stops instead of writing one as plain text.
pub fn noneCallOpener(allocator: std.mem.Allocator, tok: *const Tokenizer, chat_config: *const chat_mod.ChatConfig) ?u32 {
    const opener = (chat_mod.callOpener(allocator, chat_config) catch null) orelse return null;
    defer allocator.free(opener);
    return atomicTokenId(allocator, tok, opener);
}

/// Arm the decode-time half of a forced tool_choice (required or named), or
/// null when the choice forces nothing or the call cannot be committed: no
/// call markup the template writes after a closed thought, a prompt-opened
/// thought whose closer is not one token, or `required` with no declared name.
/// The prompt instruction then stands alone. The caller `deinit`s the result.
pub fn armCallForce(
    allocator: std.mem.Allocator,
    tok: *const Tokenizer,
    chat_config: *const chat_mod.ChatConfig,
    prompt_ids: []const u32,
    enable_thinking: bool,
    choice: tool_calls_mod.ToolChoice,
    tools_json: ?[]const u8,
) ?decode_constraints.CallForce {
    const name: ?[]const u8 = switch (choice) {
        .auto, .none => return null,
        .required => null,
        .named => |n| n,
    };
    if (prompt_ids.len == 0) return null;
    var text = (chat_mod.forcedCallText(allocator, chat_config, name) catch null) orelse {
        log.info("  [tool-choice] forced call is prompt-only: no call markup after a closed thought in the template\n", .{});
        return null;
    };
    defer text.deinit(allocator);
    const think = reply_tags.thinkTokens(tok);
    const closer = if (think) |t| t.close else atomicTokenId(allocator, tok, think_tags.BARE_THINK_CLOSER);
    const opener = if (think) |t| t.open else atomicTokenId(allocator, tok, think_tags.BARE_THINK_OPENER);
    const phase: decode_constraints.CallForce.Phase = if (promptOpensThink(allocator, tok, prompt_ids)) blk: {
        if (closer == null) {
            log.info("  [tool-choice] forced call is prompt-only: the think closer is not one token\n", .{});
            return null;
        }
        break :blk .thinking;
    } else if (enable_thinking and opener != null and closer != null and chat_mod.templateThinkOpener(chat_config) != null)
        .open
    else
        .answer;

    // A name is followed by one of the template's tails: the model picks among them, so the name goes through `names`
    // when `required` leaves it open or several tails may close it.
    var names: NameIds = .{};
    var armed = false;
    defer if (!armed) names.deinit(allocator);
    if (name == null or text.name_tails.len > 1) {
        names = nameIds(allocator, tok, name, tools_json orelse "[]", text.name_tails) catch return null;
        if (names.slices.len == 0) {
            log.info("  [tool-choice] forced call is prompt-only: no declared function to name\n", .{});
            return null;
        }
    }
    const sep_ids: []u32 = if (text.sep.len == 0) &.{} else tok.encode(allocator, text.sep) catch return null;
    defer if (sep_ids.len > 0) allocator.free(sep_ids);
    const call_ids = (if (name != null and names.slices.len == 0 and
        text.call.len >= name.?.len + text.name_tails[0].len and
        std.mem.eql(u8, text.call[text.call.len - name.?.len - text.name_tails[0].len .. text.call.len - text.name_tails[0].len], name.?))
        chat_mod.encodeCallText(allocator, tok, text.call[0 .. text.call.len - name.?.len - text.name_tails[0].len], name.?, text.name_tails[0])
    else
        tok.encode(allocator, text.call)) catch return null;
    defer allocator.free(call_ids);
    const forced = std.mem.concat(allocator, u32, &.{ sep_ids, call_ids }) catch return null;
    const choice_buf = allocator.alloc(u32, names.slices.len) catch {
        allocator.free(forced);
        return null;
    };
    armed = true;
    log.info("  [tool-choice] forced call {s}: committed {s}\n", .{ name orelse "(any declared)", switch (phase) {
        .open => "after the opener at token 0 and the closed thought",
        .thinking => "once the thought closes",
        .answer, .name, .done => "at token 0",
    } });
    return .{
        .forced = forced,
        .call_at = sep_ids.len,
        .closer_id = closer,
        .opener = .{opener orelse 0},
        .phase = phase,
        .last = prompt_ids[prompt_ids.len - 1],
        .names = names.slices,
        .names_flat = names.flat,
        .choice_buf = choice_buf,
    };
}

const NameIds = struct {
    flat: []const u32 = &.{},
    slices: []const []const u32 = &.{},

    fn deinit(self: *NameIds, allocator: std.mem.Allocator) void {
        allocator.free(self.flat);
        allocator.free(self.slices);
    }
};

/// `only`, else every declared function name, each followed by each of `tails`, tokenized.
fn nameIds(allocator: std.mem.Allocator, tok: *const Tokenizer, only: ?[]const u8, tools_json: []const u8, tails: []const []const u8) !NameIds {
    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const declared: []const []const u8 = if (only) |n| &.{n} else try tool_calls_mod.declaredToolNames(arena, tools_json);
    const per_name = try arena.alloc([]u32, declared.len * tails.len);
    var total: usize = 0;
    for (declared, 0..) |n, i| for (tails, 0..) |tail, j| {
        const encoded = try chat_mod.encodeCallText(allocator, tok, "", n, tail);
        defer allocator.free(encoded);
        per_name[i * tails.len + j] = try arena.dupe(u32, encoded);
        total += encoded.len;
    };
    const flat = try allocator.alloc(u32, total);
    errdefer allocator.free(flat);
    const slices = try allocator.alloc([]const u32, per_name.len);
    var at: usize = 0;
    for (per_name, slices) |ids, *slice| {
        @memcpy(flat[at..][0..ids.len], ids);
        slice.* = flat[at..][0..ids.len];
        at += ids.len;
    }
    return .{ .flat = flat, .slices = slices };
}

/// Resolve a reasoning protocol from the rendered prompt and template.
/// `marker_provider` must provide `reasoningMarker(allocator, io, text)` (e.g. `*LoadedModel`).
pub fn resolveReasoningProtocol(
    allocator: std.mem.Allocator,
    io: std.Io,
    model_loaded: bool,
    marker_provider: anytype,
    tok: *const Tokenizer,
    chat_config: *const chat_mod.ChatConfig,
    prompt_ids: []const u32,
    proto_out: *rp_mod.Protocol,
    allow_reasoning: bool,
) bool {
    if (prompt_ids.len == 0 or !model_loaded) return false;
    const tail_n = @min(prompt_ids.len, 64);
    const tail = tok.decode(allocator, prompt_ids[prompt_ids.len - tail_n ..]) catch return false;
    defer allocator.free(tail);
    const trimmed = std.mem.trimEnd(u8, tail, "\n\r\t ");

    const proto = proto_out;
    proto_out.* = .{};
    switch (think_tags.promptThinkTailClass(trimmed)) {
        .bracket => {
            if (!proto.setCloser("[/THINK]")) return false;
        },
        .bare => {
            if (!proto.setCloser(think_tags.BARE_THINK_CLOSER)) return false;
        },
        .none => {
            // A turn the template opens and then fills leaves the opener behind text (e.g.
            // DeepSeek-V4.1's `latest_reminder`), so scan the whole prompt for a plain `<think>`.
            if (promptOpensThink(allocator, tok, prompt_ids)) {
                const closer_text = if (reply_tags.thinkTokens(tok)) |t|
                    (if (t.bracket) reply_tags.bracket_close else think_tags.BARE_THINK_CLOSER)
                else
                    think_tags.BARE_THINK_CLOSER;
                if (!proto.setCloser(closer_text)) return false;
            } else {
                const opener = chat_mod.templateThinkOpener(chat_config) orelse return false;
                var closer_buf: [rp_mod.MAX_MARKER_BYTES]u8 = undefined;
                const close = std.fmt.bufPrint(&closer_buf, "{c}/{s}", .{ opener[0], opener[1..] }) catch return false;
                if (!proto.setOpener(opener) or !proto.setCloser(close)) return false;
            }
        },
    }

    var final_header: [rp_mod.MAX_MARKER_BYTES]u8 = undefined;
    if (!allow_reasoning and !proto.finalOnly(&final_header)) return false;

    const closer = marker_provider.reasoningMarker(allocator, io, proto.closerText()) catch return false;
    proto.closer_atomic = closer.atomic;
    proto.closer_suffix = closer.suffix;
    proto.closer_suffix_buf = closer.tokens;
    proto.closer_span_candidates = closer.close_candidates;
    if (closer.atomic == null) {
        const run = closer.suffix[0];
        if (run.len == 0 or !proto.setForced(closer.tokens[run.offset..][0..run.len])) return false;
    }
    if (proto.openerText()) |text| {
        const opener = marker_provider.reasoningMarker(allocator, io, text) catch return false;
        proto.opener_atomic = opener.atomic;
        proto.opener_suffix = opener.suffix;
        proto.opener_suffix_buf = opener.tokens;
        proto.opener_candidates = opener.open_candidates;
        if (opener.atomic == null and opener.open_candidates.len == 0) return false;
    }
    for (proto.headers[0..proto.header_len]) |*rule| {
        const marker = marker_provider.reasoningMarker(allocator, io, rule.text) catch return false;
        if (marker.suffix[0].len == 0) return false;
        rule.text = marker.text;
        rule.candidates = marker.open_candidates;
        rule.suffix = marker.suffix;
        rule.tokens = marker.tokens;
    }
    // Structural special ids remain separate from JSON token bytes.
    if (proto.closer_atomic) |id| {
        proto.specials[proto.special_len] = .{ .id = id, .text = closer.text };
        proto.special_len += 1;
    }
    return true;
}

/// Split a constrained generation's output into reasoning + payload using the
/// active reasoning protocol when present, else standard think-tag splitting.
pub fn splitConstrainedResponse(
    reading: reply_tags.Reading,
    allocator: std.mem.Allocator,
    routed: *?rp_mod.Delivery,
    constraint: ?*const decode_constraints.Constraint,
    text: []const u8,
    payload_byte: ?usize,
    keep_markup: bool,
    opened: bool,
) !think_tags.ThinkSplit {
    if (constraint) |c| {
        if (c.proto) |p| {
            routed.* = rp_mod.Delivery.init(p);
            const d = &routed.*.?;
            d.payload_byte = payload_byte;
            try d.feed(allocator, text);
            try d.finish(allocator);
            const reasoning = std.mem.trim(u8, d.reasoning.items, "\n ");
            return .{ .reasoning_content = if (reasoning.len == 0) null else reasoning, .content = d.content.items };
        }
    }
    return if (keep_markup) think_tags.splitThinkBlockKeepingMarkup(reading, text, true, opened) else think_tags.splitThinkBlock(reading, text, true, opened);
}

/// The `finish_details` object emitted BESIDE `finish_reason` on a choice,
/// or "" when there is nothing to say. Comes with its leading comma so call
/// sites splice it straight into the choice literal.
pub fn finishDetailsField(reason: []const u8, details: ?[]const u8) []const u8 {
    const d = details orelse return "";
    // A reply whose turn ended inside its thought says what became of it whatever its finish.
    if (thoughtFinishDetails(d)) |field| return field;
    // `--timeout` keeps `finish_reason = "length"` for SDK compatibility and names `timeout` in `finish_details`.
    if (std.mem.eql(u8, reason, "length")) {
        if (std.mem.eql(u8, d, reply_mod.timeout_details)) return ",\"finish_details\":{\"type\":\"timeout\"}";
        if (std.mem.eql(u8, d, reply_mod.thought_timeout)) return ",\"finish_details\":" ++ comptime reply_mod.thoughtDetailsJson(reply_mod.thought_timeout).?;
        return "";
    }
    // Gate on the reason actually being emitted so a cause never accompanies length/tool/disconnect.
    if (!std.mem.eql(u8, reason, "stop")) return "";
    if (std.mem.eql(u8, d, "repetition_loop")) return ",\"finish_details\":{\"type\":\"repetition_loop\"}";
    if (std.mem.eql(u8, d, reply_mod.thought_loop)) return ",\"finish_details\":" ++ comptime reply_mod.thoughtDetailsJson(reply_mod.thought_loop).?;
    return "";
}

fn thoughtFinishDetails(d: []const u8) ?[]const u8 {
    if (std.mem.eql(u8, d, reply_mod.thought_continued)) return ",\"finish_details\":" ++ comptime reply_mod.thoughtDetailsJson(reply_mod.thought_continued).?;
    inline for (comptime std.enums.values(reply_mod.ThoughtKept)) |k| {
        if (std.mem.eql(u8, d, k.details())) return ",\"finish_details\":" ++ comptime reply_mod.thoughtDetailsJson(k.details()).?;
    }
    return null;
}

/// vLLM's default `skip_special_tokens` for a completion that decodes past EOS: the
/// `special: true` turn markers it writes there stay out of its text, on both paths.
pub fn completionShowsToken(tok: *const Tokenizer, id: u32, skip_special: bool) bool {
    if (!skip_special) return true;
    for (tok.flaggedSpecials()) |sp| if (sp.id == id) return false;
    return true;
}

pub fn completionText(allocator: std.mem.Allocator, tok: *const Tokenizer, ids: []const u32, skip_special: bool) ![]u8 {
    if (!skip_special) return tok.decode(allocator, ids);
    var shown = std.ArrayList(u32).empty;
    defer shown.deinit(allocator);
    for (ids) |id| if (completionShowsToken(tok, id, true)) try shown.append(allocator, id);
    return tok.decode(allocator, shown.items);
}

// ── Tests (MLX-free, host tier) ──

const arch_fx = @import("arch_fixtures_test.zig");
const byteTokenizerForTests = tokenizer_mod.byteTokenizerForTests;
const deinitTestTokenizer = tokenizer_mod.deinitTestTokenizer;

/// One surface's forced tool_choice, end to end without a model: its wire
/// shapes parse, the prompt renders through each family's template, the force
/// arms, and a model that thinks "hmm" (when the turn thinks) meets the call.
pub fn expectSurfaceForcesCall(tool_choice_json: []const u8, openai_tools: []const u8, forced_name: ?[]const u8) !void {
    const a = std.testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    var tok = try byteTokenizerForTests(a, arena_state.allocator(), &.{ "<think>", "</think>", "<tool_call>", "</tool_call>", "<|im_start|>", "<|im_end|>", "<arg_key>" });
    defer deinitTestTokenizer(&tok);

    const parsed = try std.json.parseFromSlice(std.json.Value, a, tool_choice_json, .{});
    defer parsed.deinit();
    const choice = tool_calls_mod.parseToolChoice(parsed.value);
    const instruction = try choice.instruction(a);
    defer if (instruction) |i| a.free(i);

    const families = arch_fx.forced_families;
    if (families.len == 0) return error.SkipZigTest;
    const messages = [_]chat_mod.Message{.{ .role = "user", .content = "What time is it?" }};
    for (families) |f| {
        var config = chat_mod.ChatConfig{ .chat_template = f.tpl, .bos_token = null, .eos_token = "<|im_end|>", .add_bos_token = false, .allocator = a };
        try config.compile();
        defer config.dropCompiled();
        // `required` commits the only declared name too: the call names a declared function.
        const call = try std.mem.concat(a, u8, &.{ f.head, forced_name orelse "get_time", f.name_tail });
        defer a.free(call);
        for ([_]bool{ true, false }) |thinking| {
            const rendered = try chat_mod.renderChatTemplate(a, &messages, &config, openai_tools, instruction, thinking, null, false);
            defer a.free(rendered);
            try std.testing.expect(std.mem.indexOf(u8, rendered, "You MUST call") != null);
            const prompt_ids = try tok.encode(a, rendered);
            defer a.free(prompt_ids);

            var cf = armCallForce(a, &tok, &config, prompt_ids, thinking, choice, openai_tools) orelse return error.ForceNotArmed;
            defer cf.deinit(a);
            var published = std.ArrayList(u32).empty;
            defer published.deinit(a);
            var thought = false;
            while (true) {
                const next = cf.decide(published.items);
                if (next == .force) {
                    try published.append(a, next.force);
                } else if (next == .choose) {
                    try published.append(a, next.choose[0]);
                } else if (!cf.pending()) {
                    break;
                } else {
                    if (thought) return error.ForceNeverFired;
                    thought = true;
                    const ids = try tok.encode(a, "hmm</think>");
                    defer a.free(ids);
                    try published.appendSlice(a, ids);
                }
            }
            const text = try tok.decode(a, published.items);
            defer a.free(text);
            // Qwen's and GLM's templates open the thought in the prompt; MiMo's leaves the opener to the model.
            const opener: []const u8 = if (thinking and f.leaves_opener) "<think>" else "";
            const want = if (thinking)
                try std.mem.concat(a, u8, &.{ opener, "hmm</think>", f.sep, call })
            else
                try a.dupe(u8, call);
            defer a.free(want);
            try std.testing.expectEqualStrings(want, text);
        }
    }
}

test "finishDetailsField: the loop cause rides beside finish_reason, and only a known cause reaches the wire" {
    try std.testing.expectEqualStrings("", finishDetailsField("stop", null));
    try std.testing.expectEqualStrings(
        ",\"finish_details\":{\"type\":\"repetition_loop\"}",
        finishDetailsField("stop", "repetition_loop"),
    );
    try std.testing.expectEqualStrings("", finishDetailsField("stop", "something new"));
    try std.testing.expectEqualStrings("", finishDetailsField("stop", "\",\"x\":\""));
    try std.testing.expectEqualStrings("", finishDetailsField("length", "repetition_loop"));
    try std.testing.expectEqualStrings("", finishDetailsField("tool_calls", "repetition_loop"));
    try std.testing.expectEqualStrings("", finishDetailsField("client_disconnect", "repetition_loop"));
}

test "a budget-closed thought commits the separator its template writes before an answer" {
    const a = std.testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    var tok = try tokenizer_mod.byteTokenizerForTests(a, arena_state.allocator(), &.{ "<think>", "</think>" });
    defer tokenizer_mod.deinitTestTokenizer(&tok);
    const closer = atomicTokenId(a, &tok, think_tags.BARE_THINK_CLOSER).?;
    const Case = struct { tpl: ?[]const u8, sep: []const u8 };
    for ([_]Case{
        .{ .tpl = arch_fx.qwen_template, .sep = "\n\n" },
    }) |c| {
        var cc = chat_mod.ChatConfig{ .chat_template = c.tpl orelse continue, .bos_token = null, .eos_token = null, .add_bos_token = false, .allocator = a };
        try cc.compile();
        defer cc.dropCompiled();
        const forced = (try thinkBoundForced(a, &tok, &cc, closer)).?;
        defer a.free(forced);
        const text = try tok.decode(a, forced);
        defer a.free(text);
        const want = try std.mem.concat(a, u8, &.{ THINK_BOUND_EARLY_STOP, "</think>", c.sep });
        defer a.free(want);
        try std.testing.expectEqualStrings(want, text);
    }
}

test "a reasoning budget closes a thought with the :opensource closer token the template renders, and a continuation bridges with it" {
    const a = std.testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    var tok = try tokenizer_mod.byteTokenizerForTests(a, arena_state.allocator(), &.{ "<think:opensource>", "</think:opensource>" });
    defer tokenizer_mod.deinitTestTokenizer(&tok);
    try tokenizer_mod.aliasOpensourceTags(&tok);
    try tok.indexSpecials();
    const closer_id = tok.specialTokenId("</think:opensource>").?;
    try std.testing.expectEqual(@as(?u32, closer_id), atomicTokenId(a, &tok, think_tags.BARE_THINK_CLOSER));
    const bridge = try tok.encode(a, think_tags.BARE_THINK_CLOSER);
    defer a.free(bridge);
    try std.testing.expectEqualSlices(u32, &.{closer_id}, bridge);
}

test "chat completions: a forced tool_choice is committed at the answer boundary on every family" {
    const tools =
        \\[{"type":"function","function":{"name":"get_time","parameters":{"type":"object","properties":{"timezone":{"type":"string"}}}}},
        \\ {"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}}]
    ;
    try expectSurfaceForcesCall("{\"type\":\"function\",\"function\":{\"name\":\"get_time\"}}", tools, "get_time");
    try expectSurfaceForcesCall("\"required\"", tools, null);
}

fn expectForcedCallAfterNewlineName(tool_choice_json: []const u8, wanted_tail: []const u8, written: []const u8, wanted_args: []const u8) !void {
    const a = std.testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    var tok = try byteTokenizerForTests(a, arena_state.allocator(), &.{ "<think>", "</think>", "<tool_call>", "</tool_call>", "<|assistant|>", "<arg_key>", "</arg_key>", "<arg_value>", "</arg_value>" });
    defer deinitTestTokenizer(&tok);
    const tools =
        \\[{"type":"function","function":{"name":"get_time","parameters":{"type":"object","properties":{"k":{"type":"string"}}}}},
        \\ {"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}}]
    ;
    const parsed_choice = try std.json.parseFromSlice(std.json.Value, a, tool_choice_json, .{});
    defer parsed_choice.deinit();
    const choice = tool_calls_mod.parseToolChoice(parsed_choice.value);
    const instruction = try choice.instruction(a);
    defer if (instruction) |i| a.free(i);
    const newline_call_tpl =
        \\{%- if tools -%}<|system|>{{ tools | tojson }}{%- endif -%}
        \\{%- for m in messages -%}
        \\{%- if m.role == 'user' -%}<|user|>{{ m.content }}
        \\{%- elif m.role == 'tool' -%}<|observation|>{{ m.content }}
        \\{%- elif m.role == 'assistant' -%}<|assistant|>
        \\{%- if m.reasoning_content is string -%}<think>{{ m.reasoning_content }}</think>{%- else -%}<think></think>{%- endif -%}
        \\{%- if m.content -%}{{ m.content }}{%- endif -%}
        \\{%- if m.tool_calls -%}{%- for call in m.tool_calls -%}{%- set tc = call.function if call.function else call -%}
        \\{{- '<tool_call>' ~ tc.name ~ '\n' -}}{%- for k, v in tc.arguments.items() -%}<arg_key>{{ k }}</arg_key>{{ '\n' }}<arg_value>{{ v }}</arg_value>{{ '\n' }}{%- endfor -%}</tool_call>{%- endfor -%}{%- endif -%}
        \\{%- endif -%}{%- endfor -%}
        \\{%- if add_generation_prompt -%}<|assistant|><think>{%- endif -%}
    ;
    var config = chat_mod.ChatConfig{ .chat_template = newline_call_tpl, .bos_token = null, .eos_token = null, .add_bos_token = false, .allocator = a };
    try config.compile();
    defer config.dropCompiled();
    const messages = [_]chat_mod.Message{.{ .role = "user", .content = "What time is it?" }};
    const target = try chat_mod.encodeCallText(a, &tok, "", "get_time", wanted_tail);
    defer a.free(target);

    for ([_]bool{ true, false }) |thinking| {
        const rendered = try chat_mod.renderChatTemplate(a, &messages, &config, tools, instruction, thinking, null, false);
        defer a.free(rendered);
        const prompt_ids = try tok.encode(a, rendered);
        defer a.free(prompt_ids);
        var cf = armCallForce(a, &tok, &config, prompt_ids, thinking, choice, tools) orelse return error.ForceNotArmed;
        defer cf.deinit(a);
        var published = std.ArrayList(u32).empty;
        defer published.deinit(a);
        var thought = false;
        while (true) {
            const next = cf.decide(published.items);
            switch (next) {
                .force => |id| try published.append(a, id),
                .choose => |ids| {
                    const typed = published.items[cf.name_from.?..];
                    try std.testing.expect(typed.len < target.len);
                    try std.testing.expect(std.mem.indexOfScalar(u32, ids, target[typed.len]) != null);
                    try published.append(a, target[typed.len]);
                },
                .sample => {
                    if (!cf.pending()) break;
                    if (thought) return error.ForceNeverFired;
                    thought = true;
                    const ids = try tok.encode(a, "hmm</think>");
                    defer a.free(ids);
                    try published.appendSlice(a, ids);
                },
            }
        }
        const text = try tok.decode(a, published.items);
        defer a.free(text);
        const call_at = std.mem.indexOf(u8, text, "<tool_call>").?;
        const want = try std.mem.concat(a, u8, &.{ "<tool_call>get_time", wanted_tail });
        defer a.free(want);
        try std.testing.expectEqualStrings(want, text[call_at..]);

        const answer = try std.mem.concat(a, u8, &.{ text[call_at..], written });
        defer a.free(answer);
        const dialect = try chat_mod.callDialect(a, &config);
        const calls = (try reply_mod.parseToolCallsForRequest(a, answer, tools, true, .{ .reading = .text, .dialect = dialect })) orelse return error.ForcedCallNotParsed;
        defer {
            for (calls) |tc| {
                a.free(tc.name);
                a.free(tc.arguments);
            }
            a.free(calls);
        }
        try std.testing.expectEqual(@as(usize, 1), calls.len);
        try std.testing.expectEqualStrings("get_time", calls[0].name);
        try std.testing.expectEqualStrings(wanted_args, calls[0].arguments);
    }
}

test "a forced call on a template writing a newline after the name admits the model's own call" {
    const named = "{\"type\":\"function\",\"function\":{\"name\":\"get_time\"}}";
    for ([_][]const u8{ "\"required\"", named }) |choice| {
        try expectForcedCallAfterNewlineName(choice, "\n<arg_key>", "k</arg_key>\n<arg_value>v</arg_value>\n</tool_call>", "{\"k\":\"v\"}");
        try expectForcedCallAfterNewlineName(choice, "\n</tool_call>", "", "{}");
    }
}

test "tool_choice auto and none arm no forced call" {
    const a = std.testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    var tok = try byteTokenizerForTests(a, arena_state.allocator(), &.{ "<think>", "</think>" });
    defer deinitTestTokenizer(&tok);
    var config = chat_mod.ChatConfig{ .chat_template = @embedFile("fixtures/qwen38_flash_next_chat_template.jinja"), .bos_token = null, .eos_token = "<|im_end|>", .add_bos_token = false, .allocator = a };
    try config.compile();
    defer config.dropCompiled();
    const ids = try tok.encode(a, "<|im_start|>assistant\n<think>\n");
    defer a.free(ids);
    try std.testing.expect(armCallForce(a, &tok, &config, ids, true, .auto, null) == null);
    try std.testing.expect(armCallForce(a, &tok, &config, ids, true, .none, null) == null);
}

test "tool_choice none resolves each family's one-token call opener, and nothing else" {
    const a = std.testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    var tok = try byteTokenizerForTests(a, arena_state.allocator(), &.{ "<think>", "</think>", "<tool_call>", "</tool_call>", "<|im_start|>", "<|im_end|>" });
    defer deinitTestTokenizer(&tok);
    var split = try byteTokenizerForTests(a, arena_state.allocator(), &.{ "<think>", "</think>" });
    defer deinitTestTokenizer(&split);
    for ([_][]const u8{
        @embedFile("fixtures/qwen38_flash_next_chat_template.jinja"),
    }) |tpl| {
        var config = chat_mod.ChatConfig{ .chat_template = tpl, .bos_token = null, .eos_token = "<|im_end|>", .add_bos_token = false, .allocator = a };
        try config.compile();
        defer config.dropCompiled();
        try std.testing.expectEqual(tok.specialTokenId("<tool_call>").?, noneCallOpener(a, &tok, &config) orelse return error.OpenerNotFound);
        try std.testing.expect(noneCallOpener(a, &split, &config) == null);
    }
}

test "promptOpensThink: only the think token opens a think block, never its spelling in request text" {
    const a = std.testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    var tok = try tokenizer_mod.byteTokenizerForTests(a, arena_state.allocator(), &.{"<think>"});
    defer tokenizer_mod.deinitTestTokenizer(&tok);
    var spelled: [10]u32 = undefined;
    for ("x <think>\n", &spelled) |b, *id| id.* = b;
    try std.testing.expect(!promptOpensThink(a, &tok, &spelled));
    try std.testing.expect(promptOpensThink(a, &tok, &.{ 'x', 256, '\n' }));
    try std.testing.expect(!promptOpensThink(a, &tok, &.{ 256, 'x' }));
}

test "promptOpensThink: a reminder turn stands inside the turn's thought, an action instruction is answered without one" {
    const a = std.testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var pack = try tokenizer_mod.packTokenizerForTests(a, arena, "dsv41");
    defer tokenizer_mod.deinitTestTokenizer(&pack.tok);
    const open = pack.tok.specialTokenId(think_tags.BARE_THINK_OPENER).?;
    const close = pack.tok.specialTokenId(think_tags.BARE_THINK_CLOSER).?;
    const reminder = pack.tok.specialTokenId("<｜latest_reminder｜>").?;
    const action = pack.tok.specialTokenId("<｜action｜>").?;
    const text = try pack.tok.encode(arena, "Date: 2026-11-30, 09:41 UTC, turn 17 of a long session");
    var ids = std.ArrayList(u32).empty;
    defer ids.deinit(a);
    try ids.appendSlice(a, &.{ open, reminder });
    try ids.appendSlice(a, text);
    try std.testing.expect(promptOpensThink(a, &pack.tok, ids.items));
    try std.testing.expect(!promptOpensThink(a, &pack.tok, &.{ open, action }));
    try std.testing.expect(!promptOpensThink(a, &pack.tok, &.{ open, close, reminder }));
    try std.testing.expect(!promptOpensThink(a, &pack.tok, &.{ reminder, 'D', 'a', 't', 'e' }));
    const long = try pack.tok.encode(arena, "Date: 2026-11-30, 09:41 UTC, workspace /workspace/project, " ++
        "locale en-GB, turn 17 of a long session, model deepseek-v4.1-flash, effort high, tools 0, history 42k tokens. ");
    var wide = std.ArrayList(u32).empty;
    defer wide.deinit(a);
    try wide.appendSlice(a, &.{ open, reminder });
    for (0..40) |_| try wide.appendSlice(a, long);
    try std.testing.expect(wide.items.len > 64);
    try std.testing.expect(promptOpensThink(a, &pack.tok, wide.items));
    const query = pack.tok.specialTokenId("<｜query｜>").?;
    var tasked = std.ArrayList(u32).empty;
    defer tasked.deinit(a);
    try tasked.appendSlice(a, &.{ open, reminder });
    try tasked.appendSlice(a, text);
    try tasked.append(a, query);
    try std.testing.expect(!promptOpensThink(a, &pack.tok, tasked.items));
    const user = pack.tok.specialTokenId("<｜User｜>").?;
    try std.testing.expect(!promptOpensThink(a, &pack.tok, &.{ open, reminder, 'r', user, 'b' }));
    try std.testing.expect(promptOpensThink(a, &pack.tok, &.{ open, reminder, 'r', user, 'b', user, open }));
    try std.testing.expect(!promptOpensThink(a, &pack.tok, &.{ open, reminder, 'r', user, 'b', query }));
    try std.testing.expect(!promptOpensThink(a, &pack.tok, &.{ open, close, reminder, 'r', user, 'b', query }));
}

test "a reminder turn's rendered prompt resolves the bare think protocol, and a variant opener keeps its own closer" {
    const a = std.testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var pack = try tokenizer_mod.packTokenizerForTests(a, arena, "dsv41");
    defer tokenizer_mod.deinitTestTokenizer(&pack.tok);
    var cc = chat_mod.ChatConfig{
        .chat_template = @embedFile("fixtures/dsv41_chat_template.jinja"),
        .bos_token = null,
        .eos_token = "<｜end▁of▁sentence｜>",
        .add_bos_token = false,
        .allocator = a,
        .model_type = "deepseek_v41",
    };
    try cc.compile();
    defer cc.dropCompiled();
    try pack.tok.bindChatConfig(&cc, pack.stops, &.{});
    const variant = "<｜hy_middle:opensource｜>assistant\n<think:opensource>";
    try std.testing.expect(!think_tags.promptTailOpensThink(variant));
    const msgs = [_]chat_mod.Message{
        .{ .role = "user", .content = "a" },
        .{ .role = "latest_reminder", .content = "Date: 2026-11-30, 09:41 UTC" },
    };
    const ids = chat_mod.formatChat(a, &pack.tok, &msgs, &cc, null, null, true, null, false) catch |err| switch (err) {
        error.ChatRoleUnknown => return error.SkipZigTest,
        else => return err,
    };
    defer a.free(ids);
    const n = @min(ids.len, 64);
    const tail = try pack.tok.decode(arena, ids[ids.len - n ..]);
    try std.testing.expect(think_tags.promptThinkTailClass(tail) == .none);
    try std.testing.expect(promptOpensThink(a, &pack.tok, ids));
}

test "L-113: armThinkBound treats -1 as no cap" {
    const a = std.testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    var pack = try tokenizer_mod.packTokenizerForTests(a, arena_state.allocator(), "dsv41");
    defer tokenizer_mod.deinitTestTokenizer(&pack.tok);
    try std.testing.expectEqual(@as(?decode_constraints.ThinkBound, null), armThinkBound(a, true, null, &pack.tok, &.{}, true, -1));
}

test "L-84: finishDetailsField emits timeout beside length and gates it off non-length reasons" {
    try std.testing.expectEqualStrings(
        ",\"finish_details\":{\"type\":\"timeout\"}",
        finishDetailsField("length", "timeout"),
    );
    try std.testing.expectEqualStrings(
        ",\"finish_details\":{\"type\":\"timeout\",\"continued_after_thought\":true}",
        finishDetailsField("length", "timeout_after_thought"),
    );
    try std.testing.expectEqualStrings("", finishDetailsField("stop", "timeout"));
    try std.testing.expectEqualStrings("", finishDetailsField("tool_calls", "timeout"));
    try std.testing.expectEqualStrings("", finishDetailsField("client_disconnect", "timeout"));
    try std.testing.expectEqualStrings("", finishDetailsField("length", "repetition_loop"));
}
