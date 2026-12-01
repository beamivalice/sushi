const std = @import("std");
const arch_fx = @import("arch_fixtures_test.zig");
const request_model = @import("request_model.zig");
const request_parse = @import("request_parse.zig");
const request_fields = @import("request_fields.zig");
const http = @import("http.zig");
const json_text = @import("json_text.zig");
const trunk = @import("trunk.zig");
const tokenizer_mod = @import("tokenizer.zig");
const generate_mod = @import("generate.zig");
const decode_constraints = @import("decode_constraints.zig");
const chat_mod = @import("chat.zig");
const tool_calls_mod = @import("tool_calls.zig");
const think_tags = @import("think_tags.zig");
const rp_mod = @import("reasoning_protocol.zig");
const expert_plan = @import("expert_plan.zig");
const model_mod = @import("model.zig");
const effort_mod = @import("effort.zig");
const log = @import("log.zig");
const responses_mod = @import("responses.zig");
const prefix_cache_mod = @import("prefix_cache.zig");
const tokenize_cache_mod = @import("tokenize_cache.zig");
const scheduler_mod = @import("scheduler.zig");
const slot_admission = @import("slot_admission.zig");
const vision_queue = @import("vision_queue.zig");
const model_registry_mod = @import("model_registry.zig");
const model_settings = @import("model_settings.zig");
const Tokenizer = tokenizer_mod.Tokenizer;
const LoadedModel = model_registry_mod.LoadedModel;
const responses_api = @import("responses_api.zig");
const splitConstrainedResponse = responses_api.splitConstrainedResponse;
const handleResponses = responses_api.handleResponses;
const generation_stream = @import("generation_stream.zig");
const sendGenerationError = generation_stream.sendGenerationError;
const nonStreamingViaScheduler = generation_stream.nonStreamingViaScheduler;
const requestSpecModes = generation_stream.requestSpecModes;
const noteMtpRefused = generation_stream.noteMtpRefused;
const pickStreamMode = generation_stream.pickStreamMode;
const contextOverflowMessage = generation_stream.contextOverflowMessage;
const formatTimingsObject = generation_stream.formatTimingsObject;
const formatPerfBracket = generation_stream.formatPerfBracket;
const sendStreamIdle = generation_stream.sendStreamIdle;
const beatStreamKeepalive = generation_stream.beatStreamKeepalive;
const http_conn = @import("http_conn.zig");
const WsBridge = http_conn.WsBridge;
const Conn = http_conn.Conn;
const sendSseHeaders = http_conn.sendSseHeaders;
const request_media = @import("request_media.zig");
const flattenMedia = request_media.flattenMedia;
const PreparedMedia = request_media.PreparedMedia;
const placeRequestMedia = request_media.placeRequestMedia;
const prepareRequestMedia = request_media.prepareRequestMedia;
const visionPreprocFromConfig = request_media.visionPreprocFromConfig;
const request_policy = @import("request_policy.zig");
const servedModelId = request_policy.servedModelId;
const launchMaxTokensDefault = request_policy.launchMaxTokensDefault;
const resolveRequestMaxTokens = request_policy.resolveRequestMaxTokens;
const maxTokensOrigin = request_policy.maxTokensOrigin;
const describeMaxTokens = request_policy.describeMaxTokens;
const effortWordOnly = request_policy.effortWordOnly;
const reasoningEffortFromWord = request_policy.reasoningEffortFromWord;
const EffortNotice = request_policy.EffortNotice;
const effortModelName = request_policy.effortModelName;
const clearEffortNotice = request_policy.clearEffortNotice;
const holdEffortNotice = request_policy.holdEffortNotice;
const effortRefusalFor = request_policy.effortRefusalFor;
const checkThinkingSupport = request_policy.checkThinkingSupport;
const schemaMasksThinking = request_policy.schemaMasksThinking;
const io_util = @import("io_util.zig");
const prefill_plan = @import("prefill_plan.zig");
const sampler = @import("sampler.zig");
const nowMs = io_util.nowMs;
const Stopwatch = io_util.Stopwatch;
const nextCompletionId = io_util.nextCompletionId;
const byteTokenizerForTests = tokenizer_mod.byteTokenizerForTests;
const deinitTestTokenizer = tokenizer_mod.deinitTestTokenizer;
const server_mod = @import("server.zig");
const reply_mod = @import("reply.zig");
const reply_stream = @import("reply_stream.zig");
const stream_pump = @import("stream_pump.zig");
const tool_progress = @import("tool_progress.zig");
const tool_syntax = @import("tool_syntax.zig");
const server_state = @import("server_state.zig");
const MAX_TOKENS_DESC_LEN = request_parse.MAX_TOKENS_DESC_LEN;
const MropeData = server_mod.MropeData;
const ReadContent = server_mod.ReadContent;
const TOOL_CHOICE_UNDECLARED = server_mod.TOOL_CHOICE_UNDECLARED;
const WireMessages = server_mod.WireMessages;
const WirePos = server_mod.WirePos;
const admitMtpForCtx = server_mod.admitMtpForCtx;
const armCallForce = server_mod.armCallForce;
const armThinkBound = server_mod.armThinkBound;
const buildOpenAIToolsJson = request_parse.buildOpenAIToolsJson;
const cachedFormatChat = server_mod.cachedFormatChat;
const checkAttentionMemory = server_mod.checkAttentionMemory;
const countRejected = http.countRejected;
const defaultEnableMtpForStreaming = server_mod.defaultEnableMtpForStreaming;
const expectSurfaceForcesCall = server_mod.expectSurfaceForcesCall;
const forceMtpFor = server_mod.forceMtpFor;
const getEffectiveContextLength = server_mod.getEffectiveContextLength;
const contextKvHold = server_mod.contextKvHold;
const getTimeoutNs = server_mod.getTimeoutNs;
const handleChatCompletions = server_mod.handleChatCompletions;
const joinedTextParts = request_parse.joinedTextParts;
const jsonEscape = http.jsonEscape;
const logHttpBody = http.logHttpBody;
const mtpCapable = server_mod.mtpCapable;
const nativeMeasuredMoeHead = server_mod.nativeMeasuredMoeHead;
const parseKvQuantOverride = request_parse.parseKvQuantOverride;
const promptOpensThink = server_mod.promptOpensThink;
const readAllFromPair = server_mod.readAllFromPair;
const readContentParts = server_mod.readContentParts;
const reasoningWithinBudget = server_mod.reasoningWithinBudget;
const renderConfigFor = server_mod.renderConfigFor;
const requestBillsMtpHead = server_mod.requestBillsMtpHead;
const requestCacheKey = request_parse.requestCacheKey;
const resolveReasoningProtocol = server_mod.resolveReasoningProtocol;
const responseBody = http.responseBody;
const rowMaskedDrafter = server_mod.rowMaskedDrafter;
const sendErrorResponse = http.sendErrorResponse;
const sendResponse = http.sendResponse;
const shouldParseToolCalls = reply_mod.shouldParseToolCalls;
const testWire = server_mod.testWire;
const test_png_blue = server_mod.test_png_blue;
const test_png_red = server_mod.test_png_red;
const toolCallFinishReason = reply_mod.toolCallFinishReason;

/// Anthropic `output_config` — the 2026 spelling Claude Code sends: `effort`
/// in place of the older `thinking` budget object, and `format` where this
/// surface previously had no structured-output request at all. Ignored, it
/// served every Claude Code request at the arch default with an UNLIMITED
/// thinking budget (live 2026-08-16: 8-minute retries at 16k thinking tokens
/// each) and answered `json_schema` requests with markdown prose the client
/// rejects — which is what fed the retry loop.
const AnthropicOutputConfig = struct {
    effort: ?[]const u8 = null,
    /// `format.schema` when `format.type == "json_schema"`; null otherwise.
    schema: ?std.json.Value = null,
    /// The `format` object that carries `schema`, for the strict-schema check.
    format_obj: ?std.json.ObjectMap = null,
    /// `format.type == "json_schema"` with no object schema to enforce.
    schema_invalid: bool = false,
};

fn parseAnthropicOutputConfig(root: std.json.ObjectMap) AnthropicOutputConfig {
    var out: AnthropicOutputConfig = .{};
    const oc = root.get("output_config") orelse return out;
    if (oc != .object) return out;
    if (oc.object.get("effort")) |e| {
        if (e == .string) out.effort = e.string;
    }
    if (oc.object.get("format")) |f| {
        if (f == .object) {
            const ftype = if (f.object.get("type")) |t| (if (t == .string) t.string else "") else "";
            if (std.mem.eql(u8, ftype, "json_schema")) {
                out.schema = f.object.get("schema");
                out.format_obj = f.object;
                if (out.schema == null or out.schema.? != .object) {
                    out.schema = null;
                    out.format_obj = null;
                    out.schema_invalid = true;
                }
            }
        }
    }
    return out;
}

const SSE_ALLOW_HEADERS_ANTHROPIC = "Content-Type, Authorization, x-api-key, anthropic-version";

fn logHttpSseEvent(event_name: []const u8, data: []const u8) void {
    if (!log.isDebug()) return;
    log.debug("[http] <- sse event={s} data={d}b\n", .{ event_name, data.len });
    logHttpBody("[http] sse data", data);
}

/// An Anthropic image block's source as a URL the decoder reads: base64 as a
/// data URL, a `url` source as given. Caller frees.
pub fn anthropicImageUrl(allocator: std.mem.Allocator, block: std.json.Value) !?[]u8 {
    const src = block.object.get("source") orelse return null;
    if (src != .object) return null;
    const stype = if (src.object.get("type")) |t| (if (t == .string) t.string else "") else "";
    if (std.mem.eql(u8, stype, "base64")) {
        const media_type = if (src.object.get("media_type")) |v| (if (v == .string) v.string else "image/png") else "image/png";
        const data = if (src.object.get("data")) |v| (if (v == .string) v.string else "") else "";
        if (data.len == 0) return null;
        return try std.fmt.allocPrint(allocator, "data:{s};base64,{s}", .{ media_type, data });
    }
    if (std.mem.eql(u8, stype, "url")) {
        const url = if (src.object.get("url")) |v| (if (v == .string) v.string else "") else "";
        if (url.len == 0) return null;
        return try allocator.dupe(u8, url);
    }
    return null;
}

/// A /v1/messages conversation: the top-level `system` first, then every message.
fn readAnthropicConversation(wire: *WireMessages, system: ?std.json.Value, items: []const std.json.Value, vp: chat_mod.VisionPreproc) !void {
    const allocator = wire.allocator;
    // Array form JOINS every text block — Claude Code sends 2+ (identity + the
    // instructions block), and first-wins dropped everything after the first.
    if (system) |sys_val| {
        const sys_text: []const u8 = switch (try request_fields.contentOf(sys_val)) {
            .none => "",
            .text => |t| t,
            .parts => |parts| blk: {
                const joined = try joinedTextParts(allocator, parts);
                if (joined.owned) try wire.texts.append(allocator, joined.text);
                break :blk joined.text;
            },
        };
        if (sys_text.len > 0) {
            try wire.push(.{ .role = "system", .content = sys_text, .tool_calls = null, .tool_call_id = null });
        }
    }
    try readAnthropicMessages(wire, items, vp);
}

/// What a tool_result flagged `is_error` hands the prompt: its text opens with `Error: `, the one way a model
/// tells a tool that failed from one that answered. Media placed in the result moves past the lead with its text.
fn markToolError(wire: *WireMessages, result: *ReadContent) !void {
    const lead = "Error: ";
    const text = try std.mem.concat(wire.allocator, u8, &.{ lead, result.text });
    errdefer wire.allocator.free(text);
    try wire.texts.ensureUnusedCapacity(wire.allocator, 1);
    if (result.media_parts) |parts| {
        var moved: std.ArrayList(chat_mod.MediaPart) = .empty;
        errdefer moved.deinit(wire.allocator);
        for (parts) |p| try moved.append(wire.allocator, .{ .at = p.at + lead.len, .kind = p.kind });
        result.media_parts = try wire.media.ownParts(&moved);
    }
    wire.texts.appendAssumeCapacity(text);
    result.text = text;
}

/// Every message of a /v1/messages body. A user message's `tool_result`
/// blocks become tool messages ahead of its own text, and every image — in a
/// tool result or beside the text — is decoded and placed where it sat.
pub fn readAnthropicMessages(wire: *WireMessages, items: []const std.json.Value, vp: chat_mod.VisionPreproc) !void {
    const allocator = wire.allocator;
    for (items, 0..) |msg_val, raw_index| {
        const message = try request_fields.messageOf(msg_val);
        const role = message.role;
        const body = try request_fields.contentOf(message.obj.get("content"));
        const pos: WirePos = .{ .list = "messages", .index = raw_index };

        if (std.mem.eql(u8, role, "user")) {
            switch (body) {
                .none => {},
                .text => |s| {
                    try wire.push(.{ .role = "user", .content = s });
                },
                .parts => |parts| {
                    for (parts) |block| {
                        if (block != .object) continue;
                        const btype = if (block.object.get("type")) |t| (if (t == .string) t.string else "") else "";
                        if (!std.mem.eql(u8, btype, "tool_result")) continue;

                        const tool_use_id = if (block.object.get("tool_use_id")) |v| (if (v == .string) v.string else "") else "";
                        var result: ReadContent = .{};
                        switch (try request_fields.contentOf(block.object.get("content"))) {
                            .none => {},
                            .text => |t| result.text = t,
                            .parts => |result_parts| result = try readContentParts(allocator, &wire.media, &wire.texts, result_parts, .anthropic, pos, vp),
                        }
                        if (request_parse.toolResultIsError(block.object)) try markToolError(wire, &result);
                        try wire.push(.{
                            .role = "tool",
                            .content = result.text,
                            .tool_call_id = tool_use_id,
                            .images = result.images,
                            .media_parts = result.media_parts,
                        });
                    }

                    const read = try readContentParts(allocator, &wire.media, &wire.texts, parts, .anthropic, pos, vp);
                    if (read.text.len > 0 or read.images != null) {
                        try wire.push(.{
                            .role = "user",
                            .content = read.text,
                            .images = read.images,
                            .media_parts = read.media_parts,
                        });
                    }
                },
            }
        } else if (std.mem.eql(u8, role, "assistant")) {
            switch (body) {
                .none => {},
                .text => |s| {
                    try wire.push(.{ .role = "assistant", .content = s });
                },
                .parts => |parts| {
                    // Extract text, tool_use and thinking blocks
                    var text_content: chat_mod.TextJoin = .{};
                    defer text_content.deinit(allocator);
                    var think_content: chat_mod.TextJoin = .{};
                    defer think_content.deinit(allocator);
                    var tcs = std.ArrayList(chat_mod.ToolCall).empty;

                    for (parts) |block| {
                        if (block != .object) continue;
                        const btype = if (block.object.get("type")) |t| (if (t == .string) t.string else "") else "";

                        if (std.mem.eql(u8, btype, "text")) {
                            const text = if (block.object.get("text")) |t| (if (t == .string) t.string else "") else "";
                            try text_content.add(allocator, text);
                        } else if (std.mem.eql(u8, btype, "tool_use")) {
                            const tc_id = if (block.object.get("id")) |v| (if (v == .string) v.string else "") else "";
                            const tc_name = if (block.object.get("name")) |v| (if (v == .string) v.string else "") else "";
                            // Serialize input object to JSON string
                            var args_buf = std.ArrayList(u8).empty;
                            if (block.object.get("input")) |input_val| {
                                try json_text.appendValue(allocator, &args_buf, input_val);
                            } else {
                                try args_buf.appendSlice(allocator, "{}");
                            }
                            const args_str = try args_buf.toOwnedSlice(allocator);
                            try wire.texts.append(allocator, args_str);
                            try tcs.append(allocator, .{ .id = tc_id, .name = tc_name, .arguments = args_str });
                        } else if (std.mem.eql(u8, btype, "thinking")) {
                            // History reasoning → Message.reasoning_content, same
                            // round-trip as chat completions' reasoning_content:
                            // templates that persist reasoning across turns
                            // starve into nothink without it.
                            // "redacted_thinking" stays skipped (opaque payload).
                            const t = if (block.object.get("thinking")) |v| (if (v == .string) v.string else "") else "";
                            try think_content.add(allocator, t);
                        }
                    }

                    var msg_tool_calls: ?[]const chat_mod.ToolCall = null;
                    if (tcs.items.len > 0) {
                        const owned = try tcs.toOwnedSlice(allocator);
                        try wire.tool_call_lists.append(allocator, owned);
                        msg_tool_calls = owned;
                    } else {
                        tcs.deinit(allocator);
                    }

                    const content = try text_content.finish(allocator);
                    if (content.owned) try wire.texts.append(allocator, content.text);
                    const thought = try think_content.finish(allocator);
                    if (thought.owned) try wire.texts.append(allocator, thought.text);
                    const msg_reasoning: ?[]const u8 = if (thought.text.len > 0) thought.text else null;
                    try wire.push(.{ .role = "assistant", .content = content.text, .tool_calls = msg_tool_calls, .reasoning_content = msg_reasoning });
                },
            }
        } else if (std.mem.eql(u8, role, "system")) {
            // Claude Code puts SessionStart hook output here; dropping it is silent context loss.
            const sys_text: []const u8 = switch (body) {
                .none => "",
                .text => |t| t,
                .parts => |parts| blk: {
                    const joined = try joinedTextParts(allocator, parts);
                    if (joined.owned) try wire.texts.append(allocator, joined.text);
                    break :blk joined.text;
                },
            };
            if (sys_text.len > 0) {
                try wire.push(.{ .role = "system", .content = sys_text });
            }
        }
    }
}

test "readAnthropicMessages: a tool_result image is the tool message's placed media" {
    var t = try testWire("{\"messages\":[" ++
        "{\"role\":\"user\",\"content\":[{\"type\":\"image\",\"source\":{\"type\":\"base64\",\"media_type\":\"image/png\",\"data\":\"" ++ test_png_red ++ "\"}},{\"type\":\"text\",\"text\":\"open it\"}]}," ++
        "{\"role\":\"assistant\",\"content\":[{\"type\":\"tool_use\",\"id\":\"t1\",\"name\":\"screenshot\",\"input\":{}}]}," ++
        "{\"role\":\"user\",\"content\":[{\"type\":\"tool_result\",\"tool_use_id\":\"t1\",\"content\":[{\"type\":\"text\",\"text\":\"here\"},{\"type\":\"image\",\"source\":{\"type\":\"base64\",\"media_type\":\"image/png\",\"data\":\"" ++ test_png_blue ++ "\"}}]},{\"type\":\"text\",\"text\":\"describe it\"}]}" ++
        "]}", .anthropic);
    defer t.parsed.deinit();
    defer t.wire.deinit();
    try std.testing.expect(t.wire.media.refusal() == null);
    const msgs = t.wire.messages.items;
    try std.testing.expectEqual(@as(usize, 4), msgs.len);
    try std.testing.expectEqual(@as(usize, 1), msgs[0].images.?.len);
    try std.testing.expectEqualStrings("tool", msgs[2].role);
    try std.testing.expectEqualStrings("t1", msgs[2].tool_call_id.?);
    try std.testing.expectEqualStrings("here", msgs[2].content);
    try std.testing.expectEqual(@as(usize, 1), msgs[2].images.?.len);
    try std.testing.expectEqualSlices(chat_mod.MediaPart, &.{.{ .at = 4, .kind = .image }}, msgs[2].media_parts.?);
    try std.testing.expectEqualStrings("user", msgs[3].role);
    try std.testing.expectEqualStrings("describe it", msgs[3].content);
    try std.testing.expect(msgs[3].images == null);
}

test "readAnthropicMessages: a tool_result the client flags is_error reaches the prompt as an error" {
    const parsed = try request_parse.parseSpelled(std.testing.allocator, "{\"messages\":[" ++
        "{\"role\":\"user\",\"content\":\"run it\"}," ++
        "{\"role\":\"assistant\",\"content\":[{\"type\":\"tool_use\",\"id\":\"t1\",\"name\":\"shell\",\"input\":{}},{\"type\":\"tool_use\",\"id\":\"t2\",\"name\":\"shell\",\"input\":{}},{\"type\":\"tool_use\",\"id\":\"t3\",\"name\":\"shell\",\"input\":{}}]}," ++
        "{\"role\":\"user\",\"content\":[" ++
        "{\"type\":\"tool_result\",\"tool_use_id\":\"t1\",\"is_error\":true,\"content\":\"no such file\"}," ++
        "{\"type\":\"tool_result\",\"tool_use_id\":\"t2\",\"is_error\":false,\"content\":\"fine\"}," ++
        "{\"type\":\"tool_result\",\"tool_use_id\":\"t3\",\"is_error\":true,\"content\":[{\"type\":\"text\",\"text\":\"a\"}]}" ++
        "]}]}");
    defer parsed.deinit();
    var wire = WireMessages.init(std.testing.allocator);
    defer wire.deinit();
    try readAnthropicMessages(&wire, parsed.value.object.get("messages").?.array.items, .{});
    const msgs = wire.messages.items;
    try std.testing.expectEqual(@as(usize, 5), msgs.len);
    try std.testing.expectEqualStrings("Error: no such file", msgs[2].content);
    try std.testing.expectEqualStrings("fine", msgs[3].content);
    try std.testing.expectEqualStrings("Error: a", msgs[4].content);
}

test "readAnthropicMessages: a tool_result flagged is_error keeps its media where it sat, past the error lead" {
    var t = try testWire("{\"messages\":[" ++
        "{\"role\":\"user\",\"content\":\"look\"}," ++
        "{\"role\":\"assistant\",\"content\":[{\"type\":\"tool_use\",\"id\":\"t3\",\"name\":\"shell\",\"input\":{}}]}," ++
        "{\"role\":\"user\",\"content\":[{\"type\":\"tool_result\",\"tool_use_id\":\"t3\",\"is_error\":true,\"content\":[{\"type\":\"text\",\"text\":\"here\"},{\"type\":\"image\",\"source\":{\"type\":\"base64\",\"media_type\":\"image/png\",\"data\":\"" ++ test_png_blue ++ "\"}}]}]}" ++
        "]}", .anthropic);
    defer t.parsed.deinit();
    defer t.wire.deinit();
    try std.testing.expect(t.wire.media.refusal() == null);
    const msg = t.wire.messages.items[2];
    try std.testing.expectEqualStrings("Error: here", msg.content);
    try std.testing.expectEqualSlices(chat_mod.MediaPart, &.{.{ .at = 11, .kind = .image }}, msg.media_parts.?);
}

// ── Anthropic Messages API ──

/// An error with Anthropic's type named; the connection (`http.sendError`) picks its envelope.
pub fn sendAnthropicError(allocator: std.mem.Allocator, stream: *Conn, err_type: []const u8, message: []const u8, status_code: u32) !void {
    var status_buf: [48]u8 = undefined;
    try http.sendError(allocator, stream, http.statusLine(&status_buf, status_code), .{ .openai = err_type, .anthropic = err_type }, message, status_code, "");
}

/// The Anthropic surface's idle event: its ping, preceded by the queue comment while the request waits.
pub fn sendAnthropicIdle(stream: *Conn, queued: ?slot_admission.QueueWait) !void {
    if (queued) |w| try sendStreamIdle(stream, w);
    try sendAnthropicEvent(stream, "ping", "{\"type\":\"ping\"}");
}

pub fn sendAnthropicEvent(stream: *Conn, event_name: []const u8, data: []const u8) !void {
    if (stream.ws_mode) |bridge| {
        // WS transport: emit only the JSON payload as a text frame; the
        // event name lives inside the JSON as `"type": "..."`. (Anthropic
        // events are not currently WS-bridged — only Responses.)
        try bridge.sendText(data);
        return;
    }
    logHttpSseEvent(event_name, data);
    try stream.writeAllNoFlush("event: ");
    try stream.writeAllNoFlush(event_name);
    try stream.writeAllNoFlush("\ndata: ");
    try stream.writeAllNoFlush(data);
    try stream.writeAllNoFlush("\n\n");
    try stream.flush();
}

fn mapFinishToStopReason(finish_reason: []const u8) []const u8 {
    if (std.mem.eql(u8, finish_reason, "stop")) return "end_turn";
    if (std.mem.eql(u8, finish_reason, "length")) return "max_tokens";
    if (std.mem.eql(u8, finish_reason, "tool_calls")) return "tool_use";
    return "end_turn";
}

/// Anthropic stop_reason with the client-stop-sequence case: a matched stop
/// sequence reports "stop_sequence" (callers learn WHICH stop fired via the
/// echoed `stop_sequence` field) — but only over a plain "stop"; it never
/// masks a max_tokens truncation or a parsed tool call.
fn anthropicStopReason(finish_reason: []const u8, matched_stop_seq: ?[]const u8) []const u8 {
    if (matched_stop_seq != null and std.mem.eql(u8, finish_reason, "stop")) return "stop_sequence";
    return mapFinishToStopReason(finish_reason);
}

/// The answer's text block. A reply that already holds a block (its thinking) and has no text carries none,
/// as the Messages API never emits an empty one.
fn appendAnswerText(allocator: std.mem.Allocator, content: *std.ArrayList(u8), block_count: usize, text: []const u8) !void {
    if (text.len == 0 and block_count > 0) return;
    if (block_count > 0) try content.append(allocator, ',');
    const esc_text = try jsonEscape(allocator, text);
    defer allocator.free(esc_text);
    const text_block = try std.fmt.allocPrint(allocator,
        \\{{"type":"text","text":{s}}}
    , .{esc_text});
    defer allocator.free(text_block);
    try content.appendSlice(allocator, text_block);
}

pub fn handleAnthropicMessages(
    allocator: std.mem.Allocator,
    stream: *Conn,
    body: []const u8,
    lm: *LoadedModel,
) !void {
    // No `lm.handle` needed here.
    const tok = lm.tokenizer.?;
    const chat_config = lm.chat_config.?;
    const config = lm.config.?;
    const parsed = (try parseAnthropicBody(allocator, stream, body, "/v1/messages")) orelse return;
    defer parsed.deinit();
    const root = parsed.object;
    const spelled = try request_parse.parseSpelled(allocator, body);
    defer spelled.deinit();

    const req = (try checkedMessagesBody(allocator, stream, root, "/v1/messages")) orelse return;

    // The Anthropic API requires max_tokens; an omitted one takes the filled budget like every surface.
    const requested_max_tokens = req.requestedMaxTokens();
    const max_tokens: u32 = resolveRequestMaxTokens(requested_max_tokens, request_policy.filledMaxTokens(config));
    const max_tokens_origin = maxTokensOrigin(requested_max_tokens, launchMaxTokensDefault(), config.defaultMaxTokens());

    // Sampling parameters. Omitted fields resolve through CLI flags and the
    // model's generation_config.json — Claude Code omits ALL of them, and the
    // bare temp=1.0/top_p=1.0/no-top_k fallback sampled far outside Qwen's
    // intended envelope (model card wants top_k=20, top_p=0.95).
    const temperature = request_policy.samplingTemperature(config, req.number("temperature"));
    const top_p = request_policy.samplingTopP(config, req.number("top_p"));
    const top_k = request_policy.samplingTopK(config, req.topK());
    const seed: ?u64 = req.seed();

    var stop_sequences = std.ArrayList([]const u8).empty;
    defer stop_sequences.deinit(allocator);
    try req.stops(allocator, &stop_sequences);

    const is_stream = req.flag("stream") orelse false;
    const model_name_raw = req.text("model") orelse servedModelId(lm, config);
    const model_name = try json_text.innerAlloc(allocator, model_name_raw);
    defer allocator.free(model_name);

    // Wave 1.A: per-request KV-quant override (Anthropic mirror).
    const kv_quant_override = parseKvQuantOverride(root);

    // Drafter: same disable rules as chat-completions parse site.
    const lm_default_enable_drafter: bool = lm.dflash != null;
    var enable_drafter: bool = req.flag("enable_drafter") orelse lm_default_enable_drafter;
    if (enable_drafter and lm.dflash == null) enable_drafter = false;
    const allow_batch_mtp = req.flag("enable_batch_mtp") orelse true;
    var enable_mtp: bool = req.flag("enable_mtp") orelse
        defaultEnableMtpForStreaming(lm.mtp != null, config.isMoe(), forceMtpFor(config), nativeMeasuredMoeHead(lm), model_mod.isServedArch(config.model_type), config.expert_streaming and !config.stream_mtp_head);
    if (enable_mtp and lm.mtp == null) enable_mtp = false;

    var prompt: AnthropicPrompt = .{ .wire = WireMessages.init(allocator) };
    defer prompt.deinit();
    defer clearEffortNotice(stream);
    if (!try renderAnthropicPrompt(allocator, stream, lm, req, spelled.value.object, .messages, &prompt)) return;
    if (expert_plan.mtpRefusal(config.expert_streaming, req.flag("enable_mtp") orelse false, lm.mtp != null)) |why| {
        try sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", why, 400);
        return;
    }
    const messages = &prompt.wire.messages;
    const tools_json = prompt.tools_json;
    const has_tools = prompt.has_tools;
    const enable_thinking = prompt.enable_thinking;
    const reasoning_budget = prompt.reasoning_budget;
    const output_cfg = prompt.output_cfg;
    const continue_final = prompt.continue_final;
    const tokenize_ns = prompt.tokenize_ns;

    // Log request
    const last_msg = messages.items[messages.items.len - 1];
    const preview_len = @min(last_msg.content.len, 80);
    var tool_msg_count: usize = 0;
    for (messages.items) |msg| {
        if (std.mem.eql(u8, msg.role, "tool")) tool_msg_count += 1;
    }
    const tools_len = if (tools_json) |tj| tj.len else 0;

    var max_tokens_desc_buf: [MAX_TOKENS_DESC_LEN]u8 = undefined;
    var system_chars: usize = 0;
    for (messages.items) |msg| {
        if (std.mem.eql(u8, msg.role, "system")) system_chars += msg.content.len;
    }
    const req_id = server_mod.takeRequestId();
    log.info("POST /v1/messages ({d} msgs, max_tokens={s}, temp={d:.2}, top_p={d:.2}, top_k={d}, stream={}, thinking={}, sys={d}b, tools={d}b, tool_msgs={d}) req={d}\n", .{
        messages.items.len, describeMaxTokens(&max_tokens_desc_buf, max_tokens, max_tokens_origin), temperature, top_p, top_k, is_stream, enable_thinking, system_chars, tools_len, tool_msg_count,
        req_id,
    });
    log.info("  > \"{s}{s}\"\n", .{ last_msg.content[0..preview_len], if (last_msg.content.len > 80) "..." else "" });

    // Vision encoder: encode any images on the last user message and splice
    // image tokens into the prompt at the model's configured image_token_id.
    // Phase A8: per-request ownership.
    const cache_key = requestCacheKey(root);
    var req_media: PreparedMedia = .{};
    defer req_media.deinit(allocator);
    switch (try prepareRequestMedia(allocator, lm, messages.items, &prompt.ids, getEffectiveContextLength(config))) {
        .ready => |r| req_media = r,
        .refused => |fault| {
            log.warn("POST /v1/messages -> {d} ({s})\n", .{ fault.code(), fault.text() });
            try sendAnthropicError(allocator, stream, if (fault.server_error) "api_error" else "invalid_request_error", fault.text(), fault.code());
            return;
        },
    }
    const prompt_ids = prompt.ids;
    enable_mtp = admitMtpForCtx(enable_mtp, prompt_ids.len);

    // Context size enforcement
    const effective_ctx = getEffectiveContextLength(config);
    if (prompt_ids.len > effective_ctx) {
        log.warn("POST /v1/messages -> 400 (prompt {d} tokens exceeds ctx_size {d})\n", .{ prompt_ids.len, effective_ctx });
        countRejected();
        var ovf_buf: [224]u8 = undefined;
        try sendAnthropicError(allocator, stream, "invalid_request_error", contextOverflowMessage(&ovf_buf, prompt_ids.len, effective_ctx, contextKvHold(config)), 400);
        return;
    }

    // Clamp max_tokens first: the memory guard bills the reserved generation headroom.
    const effective_max_tokens = request_policy.clampMaxTokensFor(stream, max_tokens, max_tokens_origin == .client, prompt_ids.len, effective_ctx);

    // Check if attention computation would exceed GPU memory.
    const bill_head = requestBillsMtpHead(enable_drafter, enable_mtp, lm.dflash != null, mtpCapable(lm), .{});
    if (!try checkAttentionMemory(allocator, stream, prompt_ids, effective_max_tokens, config, lm, true, kv_quant_override, prefill_plan.visionPrefillUnchunked(req_media.deferred != null), bill_head, req_media.deferred)) return;

    log.info("  prompt={d} tokens, max_gen={d}, ctx={d} req={d}\n", .{ prompt_ids.len, effective_max_tokens, effective_ctx, req_id });

    const none_end = try server_mod.noneEndFor(allocator, lm.handle != null, tok, chat_config, prompt.tool_choice, config.eosTokenSlice());
    defer none_end.deinit(allocator);
    const eos_slice = none_end.eos_ids;
    var sampling = sampler.SamplingParams{
        .temperature = temperature,
        .top_p = top_p,
        .top_k = top_k,
        .repeat_penalty = 1.0,
        .presence_penalty = 0.0,
        .seed = seed,
    };

    // Grammar-constrained sampling for `output_config.format` json_schema —
    // the chat-completions block, same lifetime rule: the SchemaConstraint
    // must NOT be moved (the embedded Constraint holds pointers into it).
    var sc: decode_constraints.SchemaConstraint = undefined;
    var sc_init = false;
    defer if (sc_init) sc.deinit();
    if (output_cfg.schema) |sv| {
        if (has_tools) {
            log.info("[grammar] skipped JSON schema mask while tools are available (tool calls must remain reachable)\n", .{});
        } else {
            const tb = try lm.grammarTokenBytes(allocator, stream.io);
            if (sc.initFromValue(allocator, sv, tb)) {
                sc_init = true;
                var deferred = false;
                if (prompt.schema_proto_active) {
                    sc.deferWithProtocol(&prompt.schema_proto);
                    deferred = prompt.schema_proto.startState().phase != .json_body;
                }
                sc.constraint.row_masks = rowMaskedDrafter(lm);
                sampling.constraint = &sc.constraint;
                if (deferred) {
                    log.info("[grammar] deferring JSON schema until the reasoning boundary (vocab={d}, mask={d}b)\n", .{ tb.bytes.len, sc.mask_buf.len });
                } else {
                    log.info("[grammar] enforcing JSON schema from token 0 (vocab={d}, mask={d}b)\n", .{ tb.bytes.len, sc.mask_buf.len });
                }
            } else |err| {
                log.warn("[grammar] schema parse failed ({s}); falling back to prompt-only enforcement\n", .{@errorName(err)});
            }
        }
    }

    var think_bound = armThinkBound(allocator, lm, tok, prompt_ids, enable_thinking, reasoning_budget);
    defer if (think_bound) |tb| allocator.free(tb.forced);
    const surface_budget: i32 = if (think_bound != null) -1 else reasoning_budget;
    if (think_bound) |*tb| sampling.think_bound = tb;
    var call_force = if (has_tools and lm.handle != null and !continue_final)
        armCallForce(allocator, tok, chat_config, prompt_ids, enable_thinking, prompt.tool_choice, tools_json)
    else
        null;
    defer if (call_force) |*cf| cf.deinit(allocator);
    if (call_force) |*cf| sampling.call_force = cf;

    const thought: generation_stream.ThoughtResume = .{
        .chat_config = &prompt.render_config,
        .messages = messages.items,
        .tools_json = if (has_tools) tools_json else null,
        .tool_choice_instruction = prompt.tool_choice_instruction,
        .enable_thinking = enable_thinking,
        .effort = prompt.effort_word,
        .stops = stop_sequences.items,
        .has_tools = has_tools,
        .allow_parallel = prompt.allow_parallel_tools,
        .tool_choice = if (has_tools) prompt.tool_choice else .auto,
        .kept = generation_stream.ThoughtResume.keptFor(continue_final, req_media.chain.len > 0, sampling.constraint != null),
    };
    // Hand vision ownership to the sub-handler (slot takes it on submit).
    const sub_ve = req_media.deferred;
    req_media.deferred = null;
    const sub_mrope = req_media.mrope;
    req_media.mrope = .{}; // ownership transferred to the sub-handler → slot
    if (is_stream) {
        handleAnthropicStreaming(allocator, stream, lm, tok, prompt_ids, effective_max_tokens, sampling, eos_slice, stop_sequences.items, model_name, has_tools, tools_json, prompt.allow_parallel_tools, enable_thinking, surface_budget, @intCast(prompt_ids.len), enable_drafter, enable_mtp, allow_batch_mtp, sub_ve, req_media.chain, cache_key, sub_mrope, kv_quant_override, tokenize_ns, &thought, req_id) catch |err| {
            log.err("  -> streaming error: {}\n", .{err});
            sendGenerationError(allocator, stream, err, .anthropic) catch {};
        };
    } else {
        handleAnthropicNonStreaming(allocator, stream, lm, tok, prompt_ids, effective_max_tokens, sampling, eos_slice, stop_sequences.items, model_name, has_tools, tools_json, prompt.allow_parallel_tools, enable_thinking, surface_budget, enable_drafter, enable_mtp, allow_batch_mtp, sub_ve, req_media.chain, cache_key, sub_mrope, kv_quant_override, tokenize_ns, &thought, req_id) catch |err| {
            log.err("  -> {s}\n", .{@errorName(err)});
            sendGenerationError(allocator, stream, err, .anthropic) catch {};
        };
    }
}

/// The fields of a /v1/messages body, checked (`request_fields`); null once the 400 is sent. count_tokens takes the
/// same body and runs the same checks.
fn checkedMessagesBody(allocator: std.mem.Allocator, stream: *Conn, root: std.json.ObjectMap, route: []const u8) !?request_fields.Checked(.messages) {
    var fault_buf: [384]u8 = undefined;
    return switch (request_fields.check(.messages, &fault_buf, root)) {
        .fault => |reason| {
            log.warn("POST {s} -> 400 ({s})\n", .{ route, reason });
            try sendAnthropicError(allocator, stream, "invalid_request_error", reason, 400);
            return null;
        },
        .ok => |c| c,
    };
}

/// A /v1/messages body as a JSON object; null once the 400 is sent.
fn parseAnthropicBody(allocator: std.mem.Allocator, stream: *Conn, body: []const u8, route: []const u8) !?request_model.ParsedObject {
    return switch (try request_model.parseBodyObject(allocator, body)) {
        .ok => |doc| doc,
        .duplicate_model => {
            log.warn("POST {s} -> 400 (duplicate top-level model key)\n", .{route});
            try sendAnthropicError(allocator, stream, "invalid_request_error", request_model.duplicate_model_message, 400);
            return null;
        },
        .invalid_json => {
            log.warn("POST {s} -> 400 (invalid JSON)\n", .{route});
            try sendAnthropicError(allocator, stream, "invalid_request_error", "Invalid JSON in request body", 400);
            return null;
        },
        .not_object => {
            log.warn("POST {s} -> 400 (body is not a JSON object)\n", .{route});
            try sendAnthropicError(allocator, stream, "invalid_request_error", "Request body must be a JSON object", 400);
            return null;
        },
    };
}

/// What a /v1/messages body renders to, before media placement; /v1/messages and
/// count_tokens both build it through `renderAnthropicPrompt`.
const AnthropicPrompt = struct {
    wire: WireMessages,
    /// OpenAI-shape tools; null when the request declares none.
    tools_json: ?[]const u8 = null,
    has_tools: bool = false,
    allow_parallel_tools: bool = true,
    tool_choice: tool_calls_mod.ToolChoice = .auto,
    tool_choice_instruction: ?[]const u8 = null,
    enable_thinking: bool = false,
    reasoning_budget: i32 = -1,
    output_cfg: AnthropicOutputConfig = .{},
    continue_final: bool = false,
    ids: []u32 = &.{},
    schema_proto: rp_mod.Protocol = undefined,
    schema_proto_active: bool = false,
    tokenize_ns: u64 = 0,
    /// Armed on the connection when an effort word is served as another; the handler clears it.
    effort_notice: ?EffortNotice = null,
    /// What the prompt rendered with, for a continuation after the thought (`ThoughtResume`).
    render_config: chat_mod.ChatConfig = undefined,
    effort_word: ?[]const u8 = null,

    fn deinit(p: *AnthropicPrompt) void {
        const a = p.wire.allocator;
        if (p.effort_notice) |n| n.deinit(a);
        if (p.tools_json) |tj| a.free(tj);
        if (p.tool_choice_instruction) |tci| a.free(tci);
        a.free(p.ids);
        p.wire.deinit();
    }
};

/// The route a /v1/messages body renders for. Only `.messages` uses the tokenize LRU: a count
/// changes no cache.
const AnthropicRoute = enum {
    messages,
    count_tokens,

    fn path(r: AnthropicRoute) []const u8 {
        return switch (r) {
            .messages => "/v1/messages",
            .count_tokens => "/v1/messages/count_tokens",
        };
    }
};

/// Renders `root` into `p` exactly as /v1/messages prefills it; false once a 400 is sent. The conversation and the tools
/// are read from `spelled` (`request_parse.parseSpelled`), which outlives `p`.
fn renderAnthropicPrompt(allocator: std.mem.Allocator, stream: *Conn, lm: *LoadedModel, req: request_fields.Checked(.messages), spelled: std.json.ObjectMap, route: AnthropicRoute, p: *AnthropicPrompt) !bool {
    const tok = lm.tokenizer.?;
    const chat_config = lm.chat_config.?;
    const config = lm.config.?;

    const root = req.root;
    const messages_val = spelled.get("messages") orelse {
        try sendAnthropicError(allocator, stream, "invalid_request_error", "'messages' is required", 400);
        return false;
    };
    if (messages_val != .array) {
        try sendAnthropicError(allocator, stream, "invalid_request_error", "'messages' must be an array", 400);
        return false;
    }
    const messages = &p.wire.messages;
    try readAnthropicConversation(&p.wire, spelled.get("system"), messages_val.array.items, visionPreprocFromConfig(config));
    chat_mod.orderMessages(config.model_type, p.wire.messages.items);
    if (p.wire.media.refusal()) |fault| {
        log.warn("POST {s} -> 400 ({s})\n", .{ route.path(), fault.text() });
        try sendAnthropicError(allocator, stream, if (fault.server_error) "api_error" else "invalid_request_error", fault.text(), fault.code());
        return false;
    }
    if (messages.items.len == 0) {
        try sendAnthropicError(allocator, stream, "invalid_request_error", "No valid messages found in request", 400);
        return false;
    }

    if (spelled.get("tools")) |tools_val| {
        if (tools_val == .array and tools_val.array.items.len > 0) {
            p.has_tools = true;
            // Convert Anthropic tools to OpenAI format for chat template
            p.tools_json = try buildOpenAIToolsJson(allocator, tools_val.array);

            // Anthropic spelling of the parallel clamp.
            if (request_parse.disableParallelToolUse(root)) p.allow_parallel_tools = false;
            p.tool_choice = tool_calls_mod.parseToolChoice(root.get("tool_choice"));
            if (p.tool_choice == .none) p.has_tools = false;
            p.tool_choice_instruction = try p.tool_choice.instruction(allocator);
            if (tool_calls_mod.toolChoiceNamesUndeclared(allocator, p.tool_choice, p.tools_json)) {
                log.warn("POST {s} -> 400 (tool_choice names an undeclared tool)\n", .{route.path()});
                try sendAnthropicError(allocator, stream, "invalid_request_error", TOOL_CHOICE_UNDECLARED, 400);
                return false;
            }
        }
    }

    // `output_config` (Claude Code's spelling; see parseAnthropicOutputConfig).
    // The effort word is an explicit thinking signal, so it displaces the arch
    // default and OR's with a present `thinking` object — the OpenAI surface's
    // resolveEnableThinking rule. An explicit `budget_tokens` outranks the
    // budget derived from the word; the word itself rides through to templates
    // that read it (qwen3.8's preamble, dsv4's).
    const output_cfg = parseAnthropicOutputConfig(root);
    p.output_cfg = output_cfg;
    if (output_cfg.schema_invalid) {
        try sendAnthropicError(allocator, stream, "invalid_request_error", "output_config.format.schema must be a JSON object when format.type is json_schema", 400);
        return false;
    }
    if (output_cfg.format_obj) |fmt| {
        if (request_parse.strictSchemaFault(allocator, .{ .obj = fmt, .path = "output_config.format", .implied_strict = true }, p.has_tools)) |why| {
            defer allocator.free(why);
            log.warn("POST {s} -> 400 (strict schema not enforceable)\n", .{route.path()});
            try sendAnthropicError(allocator, stream, "invalid_request_error", why, 400);
            return false;
        }
    }
    const effort_snap = effort_mod.snapshot();
    if (request_policy.nonWordEffort(root, .anthropic)) |v| {
        try request_policy.sendEffortValueRefusal(allocator, stream, lm, v, &effort_snap, true);
        return false;
    }
    var effort_cfg: ?request_policy.ReasoningEffort = null;
    if (output_cfg.effort) |word| {
        const served_arms = effort_mod.servedArmsIn(&effort_snap, config.model_type);
        const cfg = reasoningEffortFromWord(word, effortWordOnly(allocator, lm, tok), if (served_arms) |*a| a.slice() else null) catch {
            const msg = try effortRefusalFor(allocator, lm, word, &effort_snap);
            defer allocator.free(msg);
            try sendAnthropicError(allocator, stream, "invalid_request_error", msg, 400);
            return false;
        };
        p.effort_notice = try holdEffortNotice(allocator, stream, effortModelName(lm), cfg);
        effort_cfg = cfg;
    }
    // An absent `thinking` object takes the arch default; a present one decides (`request_policy.anthropicThinking`).
    const thinking = request_policy.anthropicThinking(req, effort_cfg, config, &effort_snap);
    var enable_thinking = thinking.enable;
    const reasoning_budget = thinking.budget;
    const effort_word = thinking.template;
    if (!try checkThinkingSupport(allocator, stream, lm, &effort_snap, enable_thinking, true)) return false;

    // `output_config.format` json_schema — the same two-layer enforcement as
    // chat-completions' `response_format`: a schema instruction in the system
    // prompt (so the model aims at the shape) plus the grammar mask below (so
    // the shape is guaranteed). Before the render, or the instruction never
    // reaches the prompt.
    if (output_cfg.schema != null) {
        var schema_instruction = std.ArrayList(u8).empty;
        defer schema_instruction.deinit(allocator);
        try schema_instruction.appendSlice(allocator, "Respond with valid JSON only. No other text, no markdown, no explanation. ");
        {
            var out: std.Io.Writer.Allocating = .init(allocator);
            defer out.deinit();
            var jws: std.json.Stringify = .{ .writer = &out.writer, .options = .{} };
            output_cfg.schema.?.jsonStringify(&jws) catch {};
            try schema_instruction.appendSlice(allocator, "Your response MUST conform to this JSON schema:\n");
            try schema_instruction.appendSlice(allocator, out.written());
        }
        if (messages.items.len > 0 and std.mem.eql(u8, messages.items[0].role, "system")) {
            const combined = try std.fmt.allocPrint(allocator, "{s}\n\n{s}", .{ messages.items[0].content, schema_instruction.items });
            try p.wire.texts.append(allocator, combined);
            messages.items[0].content = combined;
        } else {
            const instruction = try allocator.dupe(u8, schema_instruction.items);
            try p.wire.texts.append(allocator, instruction);
            try messages.insert(allocator, 0, .{ .role = "system", .content = instruction, .tool_calls = null, .tool_call_id = null });
        }
    }

    // Format chat template. Iteration 1 timing + Iteration 2 cache. The
    // `effective_tools_json` swap (`null` when has_tools is false) keeps
    // the cache key consistent with what the encoder actually sees.
    const effective_tools_json: ?[]const u8 = if (p.has_tools) p.tools_json else null;
    // Anthropic's own contract: a conversation ending in an assistant message
    // means "continue this", with no flag. Implicit here and explicit on the
    // OpenAI surface is not an inconsistency — it is each surface's documented
    // behaviour, so an Anthropic SDK client gets prefill for free.
    //
    // A conversation that is no continuation gets an ordinary turn. One that
    // is, and that its template cannot write (a thought it drops, a thought
    // sent as text), is refused by name as on the chat route.
    p.continue_final = chat_mod.continuationRequested(messages.items);
    var tokenize_sw = Stopwatch.init(stream.io);
    // The `thinking` budget object carries no effort string, but
    // `output_config.effort` does — templates that read the word (dsv4,
    // qwen3.8) get it; requests without one still render their default.
    const render_config = renderConfigFor(chat_config, req.templateKwarg("preserve_thinking"), model_settings.preserve_thinking_flag, config.overrides.preserve_thinking);
    p.ids = (if (route == .messages)
        cachedFormatChat(allocator, stream.io, lm, tok, &render_config, messages.items, effective_tools_json, p.tool_choice_instruction, enable_thinking, effort_word, p.continue_final)
    else
        chat_mod.formatChat(allocator, tok, messages.items, &render_config, effective_tools_json, p.tool_choice_instruction, enable_thinking, effort_word, p.continue_final)) catch |err| {
        try sendGenerationError(allocator, stream, err, .anthropic);
        return false;
    };
    if (output_cfg.schema != null and !p.has_tools and enable_thinking and reasoning_budget < 0) {
        p.schema_proto_active = resolveReasoningProtocol(allocator, stream.io, lm, tok, chat_config, p.ids, &p.schema_proto, true);
    }
    switch (schemaMasksThinking(
        output_cfg.schema != null,
        p.has_tools,
        enable_thinking,
        reasoning_budget >= 0,
        p.schema_proto_active,
    )) {
        .deferred => {},
        .fallback_thinking_off => {
            p.schema_proto_active = false;
            allocator.free(p.ids);
            p.ids = &.{};
            enable_thinking = false;
            p.ids = (if (route == .messages)
                cachedFormatChat(allocator, stream.io, lm, tok, &render_config, messages.items, effective_tools_json, p.tool_choice_instruction, false, effort_word, p.continue_final)
            else
                chat_mod.formatChat(allocator, tok, messages.items, &render_config, effective_tools_json, p.tool_choice_instruction, false, effort_word, p.continue_final)) catch |err| {
                try sendGenerationError(allocator, stream, err, .anthropic);
                return false;
            };
            log.info("[grammar] {s}; rerendered with thinking off\n", .{if (reasoning_budget >= 0) "finite reasoning budget" else "reasoning protocol unsupported for this model/prompt"});
        },
        .no_mask, .token_zero => p.schema_proto_active = false,
    }
    if (output_cfg.schema != null and !p.has_tools and !enable_thinking and lm.handle != null) {
        if (!resolveReasoningProtocol(allocator, stream.io, lm, tok, chat_config, p.ids, &p.schema_proto, false)) {
            p.schema_proto = rp_mod.Protocol.jsonOnly();
        }
        p.schema_proto_active = true;
    }
    p.tokenize_ns = tokenize_sw.read();
    p.enable_thinking = enable_thinking;
    p.render_config = render_config;
    p.effort_word = effort_word;
    p.reasoning_budget = reasoning_budget;
    return true;
}

/// POST /v1/messages/count_tokens: the prompt tokens /v1/messages would prefill for the
/// same body, media rows included, with no generation, queue or cache write.
pub fn handleAnthropicCountTokens(allocator: std.mem.Allocator, stream: *Conn, body: []const u8, lm: *LoadedModel) !void {
    const parsed = (try parseAnthropicBody(allocator, stream, body, "/v1/messages/count_tokens")) orelse return;
    defer parsed.deinit();
    const spelled = try request_parse.parseSpelled(allocator, body);
    defer spelled.deinit();
    var prompt: AnthropicPrompt = .{ .wire = WireMessages.init(allocator) };
    defer prompt.deinit();
    defer clearEffortNotice(stream);
    const req = (try checkedMessagesBody(allocator, stream, parsed.object, "/v1/messages/count_tokens")) orelse return;
    if (!try renderAnthropicPrompt(allocator, stream, lm, req, spelled.value.object, .count_tokens, &prompt)) return;

    var input_tokens = prompt.ids.len;
    var flat = try flattenMedia(allocator, prompt.wire.messages.items);
    defer flat.deinit(allocator);
    if (flat.images.len > 0 or flat.videos.len > 0 or flat.has_audio) {
        var placed = switch (try placeRequestMedia(allocator, lm, prompt.wire.messages.items, flat, prompt.ids)) {
            .placed => |pl| pl,
            .refused => |fault| {
                log.warn("POST /v1/messages/count_tokens -> {d} ({s})\n", .{ fault.code(), fault.text() });
                try sendAnthropicError(allocator, stream, if (fault.server_error) "api_error" else "invalid_request_error", fault.text(), fault.code());
                return;
            },
        };
        defer placed.deinit(allocator);
        input_tokens = placed.ids.len;
    }
    log.info("POST /v1/messages/count_tokens -> {d} tokens\n", .{input_tokens});
    const out = try std.fmt.allocPrint(allocator, "{{\"input_tokens\":{d}}}", .{input_tokens});
    defer allocator.free(out);
    try sendResponse(stream, "200 OK", "application/json", out);
}

fn handleAnthropicNonStreaming(
    allocator: std.mem.Allocator,
    stream: *Conn,
    lm: *LoadedModel,
    tok: *const Tokenizer,
    prompt_ids: []const u32,
    max_tokens: u32,
    sampling: sampler.SamplingParams,
    eos_token_ids: []const u32,
    stop_sequences: []const []const u8,
    model_name: []const u8,
    has_tools: bool,
    /// OpenAI-shape tools JSON (for bare-args tool-call inference); null when
    /// the request defined no tools.
    tools_json: ?[]const u8,
    /// false = client set parallel_tool_calls:false (Anthropic:
    /// tool_choice.disable_parallel_tool_use) — at most one call per response.
    allow_parallel_tools: bool,
    enable_thinking: bool,
    reasoning_budget: i32,
    enable_drafter: bool,
    enable_mtp: bool,
    allow_batch_mtp: bool,
    deferred_media: ?*vision_queue.DeferredMedia,
    media_chain: []const prefix_cache_mod.MediaSpan,
    cache_key: u64,
    mrope: MropeData,
    /// Wave 1.A: per-request KV-quant override.
    kv_quant_override: ?trunk.KVQuantConfig,
    /// Iteration 1 instrumentation: nanoseconds of render+tokenize measured
    /// by the parent handleAnthropicMessages. Threaded through so the
    /// non-streaming response carries `timings.tokenize_ms`.
    tokenize_ns: u64,
    thought: *const generation_stream.ThoughtResume,
    req_id: u64,
) !void {
    // Vision-array ownership: nulled below before scheduler.submit so the
    // early-return defer doesn't double-free.
    var ve_local = deferred_media;
    defer if (ve_local) |d| d.deinit();

    var timer = Stopwatch.init(stream.io);

    // Speculative decoding dispatch — same `requestSpecModes` as
    // chat-completions (DFlash > MTP).
    const spec = requestSpecModes(enable_drafter, enable_mtp, lm.dflash != null, mtpCapable(lm), sampling);
    const use_mtp = spec.use_mtp;
    const use_drafter = spec.use_drafter;

    // Vision-bearing requests transfer ownership of `ve_local` into
    // the slot.
    const slot_ve: ?*vision_queue.DeferredMedia = blk: {
        const v = ve_local;
        ve_local = null;
        break :blk v;
    };
    // Propagates to `handleAnthropicMessages`' one error arm, shared with the streaming twin.
    const result = try nonStreamingViaScheduler(allocator, server_state.global_scheduler.?, lm, tok, prompt_ids, prompt_ids, max_tokens, sampling, eos_token_ids, 0, has_tools, enable_thinking, use_drafter, use_mtp, allow_batch_mtp, getTimeoutNs(), slot_ve, media_chain, cache_key, mrope, kv_quant_override, stream, .{ .stops = stop_sequences }, thought, req_id);
    defer result.deinit(allocator);

    // The stop that ended the generation (Anthropic reports it as stop_reason "stop_sequence" + the echoed
    // `stop_sequence` field), the text it leaves and the calls in it (`reply.settle`).
    const opens_think = promptOpensThink(allocator, tok, prompt_ids);
    const reading = generation_stream.replyReading(tok, sampling);
    const settled = try reply_mod.settle(allocator, generation_stream.generatedOf(&result), .{
        .reading = reading,
        .stops = stop_sequences,
        .normalize = !decode_constraints.payloadRouted(sampling.constraint),
        .has_tools = has_tools,
        .tools_json = tools_json,
        .allow_parallel = allow_parallel_tools,
        .dialect = if (has_tools) try chat_mod.callDialect(allocator, lm.chat_config.?) else null,
        .opens_think = opens_think,
    });
    defer settled.deinit(allocator);
    var final_text: []const u8 = settled.text;
    var finish_reason = settled.finish_reason;
    const matched_stop_seq = settled.stop;

    const elapsed_ms = timer.read() / std.time.ns_per_ms;

    // Build content blocks array
    var content = std.ArrayList(u8).empty;
    defer content.deinit(allocator);
    try content.append(allocator, '[');

    var block_count: u32 = 0;

    // Thinking block.
    //
    // The split here KEEPS unparsed tool markup in the content; the visible text block is cut at emission
    // (`think_tags.trimLeakedToolMarkup`). The calls are read from the whole generation, as every surface does.
    // Reasoning the model generated is always delivered as a thinking block —
    // the request's thinking flag shaped the prompt, never the delivery.
    var routed: ?rp_mod.Delivery = null;
    defer if (routed) |*d| d.deinit(allocator);
    {
        const think_split = try splitConstrainedResponse(reading, allocator, &routed, sampling, final_text, result.constraint_payload_byte, true, opens_think);
        // Reasoning is never fed back to the parser, so it is cut here.
        const split_reasoning = think_split.reasoningWithoutMarkup(reading);
        if (split_reasoning) |reasoning| {
            const capped = try reasoningWithinBudget(allocator, tok, reasoning, reasoning_budget);
            defer if (capped.owned) allocator.free(capped.text);
            if (capped.text.len > 0) {
                const esc_r = try jsonEscape(allocator, capped.text);
                defer allocator.free(esc_r);
                const thinking_block = try std.fmt.allocPrint(allocator,
                    \\{{"type":"thinking","thinking":{s},"signature":"sushi-local"}}
                , .{esc_r});
                defer allocator.free(thinking_block);
                try content.appendSlice(allocator, thinking_block);
                block_count += 1;
            }
        }
        final_text = think_split.content;
    }

    // Check for tool calls
    if (has_tools and shouldParseToolCalls(result.finish_details)) {
        if (settled.reply) |tool_reply| {
            var tu_perf_buf: [160]u8 = undefined;
            const tu_perf = formatPerfBracket(&tu_perf_buf, result.prompt_tokens, result.cached_tokens, result.completion_tokens, result.prefill_ns, result.decode_ns);
            log.info("  <- {d}+{d} tokens ({d}ms) [{s}] [tool_use: {d}] req={d}\n", .{
                result.prompt_tokens, result.completion_tokens, elapsed_ms, tu_perf, tool_reply.calls.len,
                req_id,
            });
            try appendToolReplyBlocks(stream.io, allocator, &content, &block_count, tool_reply);
            finish_reason = toolCallFinishReason(finish_reason);
        } else {
            // No tool calls — emit text block. Nothing parsed, so any tool
            // markup still in here is unparsed wreckage: cut it at emission.
            try appendAnswerText(allocator, &content, block_count, if (routed != null) final_text else think_tags.trimLeakedToolMarkup(reading, final_text));
        }
    } else {
        try appendAnswerText(allocator, &content, block_count, if (routed != null) final_text else think_tags.trimLeakedToolMarkup(reading, final_text));
    }

    try content.append(allocator, ']');

    const stop_reason = anthropicStopReason(finish_reason, matched_stop_seq);
    // Echo the matched sequence exactly when the reason is "stop_sequence".
    const echo_stop_seq = std.mem.eql(u8, stop_reason, "stop_sequence");
    const stop_seq_json: []const u8 = if (echo_stop_seq) try jsonEscape(allocator, matched_stop_seq.?) else "null";
    defer if (echo_stop_seq) allocator.free(stop_seq_json);
    var perf_buf: [160]u8 = undefined;
    const perf = formatPerfBracket(&perf_buf, result.prompt_tokens, result.cached_tokens, result.completion_tokens, result.prefill_ns, result.decode_ns);
    log.info("  <- {d}+{d} tokens ({d}ms) [{s}] [{s}] req={d}\n", .{
        result.prompt_tokens, result.completion_tokens, elapsed_ms, perf, stop_reason,
        req_id,
    });

    // Anthropic spec doesn't standardize a `timings` field; we attach one as
    // an extension (mirrors what /v1/chat/completions already does) so bench
    // tooling can read tokenize_ms / prompt_ms / predicted_ms from either
    // surface without re-implementing the SSE accumulator.
    const timings_obj = try formatTimingsObject(allocator, result.prompt_tokens, result.cached_tokens, result.completion_tokens, result.prefill_ns, result.decode_ns, tokenize_ns);
    defer allocator.free(timings_obj);
    const timings_field = if (timings_obj.len > 0)
        try std.fmt.allocPrint(allocator, ",\"timings\":{s}", .{timings_obj})
    else
        try allocator.alloc(u8, 0);
    defer allocator.free(timings_field);
    const usage = try formatAnthropicUsage(allocator, result.prompt_tokens, result.completion_tokens, result.cached_tokens);
    defer allocator.free(usage);

    const stop_details = try reply_mod.detailsField(allocator, "stop_details", settled.declined, reply_mod.thoughtDetailsField("stop_details", result.finish_details));
    defer allocator.free(stop_details);
    const response = try std.fmt.allocPrint(allocator,
        \\{{"id":"msg_{d}","type":"message","role":"assistant","content":{s},"model":"{s}","stop_reason":"{s}","stop_sequence":{s}{s},"usage":{s}{s}}}
    , .{
        nextCompletionId(&server_state.completion_id_counter, nowMs(stream.io)),
        content.items,
        model_name,
        stop_reason,
        stop_seq_json,
        stop_details,
        usage,
        timings_field,
    });
    defer allocator.free(response);
    try sendResponse(stream, "200 OK", "application/json", response);
}

/// The text block of what the model said before its calls, then one `tool_use` block per call.
fn appendToolReplyBlocks(io: std.Io, allocator: std.mem.Allocator, content: *std.ArrayList(u8), block_count: *u32, tool_reply: reply_mod.ToolReply) !void {
    if (tool_reply.preamble.len > 0) {
        if (block_count.* > 0) try content.append(allocator, ',');
        const esc_pre = try jsonEscape(allocator, tool_reply.preamble);
        defer allocator.free(esc_pre);
        try content.print(allocator, "{{\"type\":\"text\",\"text\":{s}}}", .{esc_pre});
        block_count.* += 1;
    }
    for (tool_reply.calls) |tc| {
        if (block_count.* > 0) try content.append(allocator, ',');
        const esc_name = try jsonEscape(allocator, tc.name);
        defer allocator.free(esc_name);
        const tc_id = try io_util.callId(io, allocator, "toolu");
        defer allocator.free(tc_id);
        try content.print(allocator, "{{\"type\":\"tool_use\",\"id\":\"{s}\",\"name\":{s},\"input\":{s}}}", .{ tc_id, esc_name, tc.arguments });
        block_count.* += 1;
    }
}

/// Anthropic counts cache reads apart from `input_tokens`: a client adds the two to size its context.
fn formatAnthropicUsage(allocator: std.mem.Allocator, prompt_tokens: u32, output_tokens: u32, cached_tokens: u32) ![]u8 {
    return std.fmt.allocPrint(allocator, "{{\"input_tokens\":{d},\"output_tokens\":{d},\"cache_read_input_tokens\":{d}}}", .{ prompt_tokens -| cached_tokens, output_tokens, cached_tokens });
}

fn handleAnthropicStreaming(
    allocator: std.mem.Allocator,
    stream: *Conn,
    lm: *LoadedModel,
    tok: *const Tokenizer,
    prompt_ids: []const u32,
    max_tokens: u32,
    sampling: sampler.SamplingParams,
    eos_token_ids: []const u32,
    stop_sequences: []const []const u8,
    model_name: []const u8,
    has_tools: bool,
    /// OpenAI-shape tools JSON (for bare-args tool-call inference); null when
    /// the request defined no tools.
    tools_json: ?[]const u8,
    /// false = client set parallel_tool_calls:false (Anthropic:
    /// tool_choice.disable_parallel_tool_use) — at most one call per response.
    allow_parallel_tools: bool,
    enable_thinking: bool,
    reasoning_budget: i32,
    prompt_token_count: u32,
    enable_drafter: bool,
    enable_mtp: bool,
    allow_batch_mtp: bool,
    deferred_media: ?*vision_queue.DeferredMedia,
    media_chain: []const prefix_cache_mod.MediaSpan,
    cache_key: u64,
    mrope: MropeData,
    /// Wave 1.A: per-request KV-quant override.
    kv_quant_override: ?trunk.KVQuantConfig,
    /// Iteration 1: tokenize_ns from parent handler. Anthropic streaming
    /// doesn't currently emit `timings` over SSE (spec doesn't model it),
    /// but plumbing the value through keeps the signature consistent with
    /// non-streaming and unblocks a future message_delta extension.
    tokenize_ns: u64,
    thought: *const generation_stream.ThoughtResume,
    req_id: u64,
) !void {
    _ = tokenize_ns; // reserved; see doc comment
    // Vision-array ownership: held by this handler on entry, transfers to
    // the slot on submit (slot.deinit frees). Nulled before transfer.
    var ve_local = deferred_media;
    defer if (ve_local) |d| d.deinit();

    // Pick speculative-decoding mode (regular / drafter / MTP). `stream_pump.run`
    // drives `reply_stream.ReplyStream` and `AnthropicSink` the same way for all
    // three modes.
    const stream_mode = pickStreamMode(enable_drafter, enable_mtp, lm.dflash != null, mtpCapable(lm), sampling);
    if (stream_mode == .drafter) log.info("  drafter=enabled (streaming, block_size={d}) req={d}\n", .{ lm.drafter_block_size, req_id });
    if (stream_mode == .mtp) log.info("  {s}=enabled (streaming, depth={d}) req={d}\n", .{ server_mod.headDrafterName(lm), lm.mtp_depth, req_id });
    noteMtpRefused(enable_mtp, mtpCapable(lm), sampling);

    // Transfer vision ownership into the slot.
    const slot_ve_anth = ve_local;
    ve_local = null;
    const sch = server_state.global_scheduler.?;
    var submitted = try stream_pump.submitStreamSlot(sch, tok, .{
        .request_id = req_id,
        .model = lm,
        .prompt_ids = prompt_ids,
        .full_prompt = prompt_ids,
        .cached_tokens = 0,
        .has_tools = has_tools,
        .enable_thinking = enable_thinking,
        .sampling = sampling,
        .eos_token_ids = eos_token_ids,
        .max_tokens = max_tokens,
        .timeout_ns = getTimeoutNs(),
        .enable_drafter = stream_mode == .drafter,
        .dflash = if (stream_mode == .drafter) lm.dflash else null,
        .drafter_block_size = lm.drafter_block_size,
        .allow_batch_mtp = allow_batch_mtp,
        .enable_mtp = stream_mode == .mtp,
        .mtp = if (stream_mode == .mtp) lm.mtp else null,
        .mtp_depth = lm.mtp_depth,
        .deferred_media = slot_ve_anth,
        .vision_key = prefix_cache_mod.chainKey(media_chain),
        .media_chain = media_chain,
        .cache_key = cache_key,
        .mrope_pos = mrope.pos,
        .mrope_total = mrope.total,
        .mrope_delta = mrope.delta,
        .kv_quant_config = kv_quant_override,
    }, stream_mode, eos_token_ids, thought);
    defer submitted.deinit(allocator, sch);

    // SSE headers
    try sendSseHeaders(stream, "anthropic.messages", SSE_ALLOW_HEADERS_ANTHROPIC);

    // message_start
    {
        const data = try std.fmt.allocPrint(allocator,
            \\{{"type":"message_start","message":{{"id":"msg_{d}","type":"message","role":"assistant","content":[],"model":"{s}","stop_reason":null,"stop_sequence":null,"usage":{{"input_tokens":{d},"output_tokens":1}}{s}}}}}
        , .{ nextCompletionId(&server_state.completion_id_counter, nowMs(stream.io)), model_name, prompt_token_count, stream.effort_notice_json orelse "" });
        defer allocator.free(data);
        try sendAnthropicEvent(stream, "message_start", data);
    }
    try sendAnthropicEvent(stream, "ping", "{\"type\":\"ping\"}");

    const prompt_opened_think = promptOpensThink(allocator, tok, prompt_ids);
    const reading = generation_stream.replyReading(tok, sampling);
    const constrained_proto = decode_constraints.payloadRouted(sampling.constraint);
    const dialect: ?tool_syntax.Dialect = if (has_tools) (if (lm.chat_config) |cc| try chat_mod.callDialect(allocator, cc) else null) else null;

    var rs = reply_stream.ReplyStream.init(.{
        .reading = reading,
        .prompt_opened_think = prompt_opened_think,
        .enable_thinking = enable_thinking,
        .surface_budget = reasoning_budget,
        .constrained_proto = if (constrained_proto) sampling.constraint.?.proto.? else null,
        .has_tools = has_tools,
        .tools_json = tools_json,
        .allow_parallel_tools = allow_parallel_tools,
        .dialect = dialect,
        .tool_progress_policy = .{ .id_prefix = "toolu" },
        .stop_sequences = stop_sequences,
    });
    defer rs.deinit(allocator);

    var sink = AnthropicSink{
        .allocator = allocator,
        .stream = stream,
        .rs = &rs,
    };

    var pr = try stream_pump.run(allocator, stream, &submitted.ts, &rs, .{
        .request_id = req_id,
        .tok = tok,
        .sch = sch,
        .keepalive_style = .anthropic_ping,
    }, &sink);
    defer pr.deinit(allocator);

    var finish_reason = pr.finish_reason;
    var stop_details: []const u8 = "";
    defer allocator.free(stop_details);

    if (has_tools and !pr.client_gone) {
        var gs = try rs.settleGated(allocator, tok, pr.stop_matched, finish_reason, pr.finish_details);
        defer gs.deinit(allocator);
        finish_reason = gs.finish_reason;
        const declined = if (gs.settled) |s| s.declined else null;
        stop_details = try reply_mod.detailsField(allocator, "stop_details", declined, "");
        try sink.emitGatedSettlement(&gs);
    }

    const total_prompt = pr.prompt_tokens;
    const stop_reason = anthropicStopReason(finish_reason, pr.stop_matched);
    const echo_stop_seq = std.mem.eql(u8, stop_reason, "stop_sequence");
    const stop_seq_json: []const u8 = if (echo_stop_seq) try jsonEscape(allocator, pr.stop_matched.?) else "null";
    defer if (echo_stop_seq) allocator.free(stop_seq_json);

    if (!pr.client_gone) {
        try closeAnthropicBlock(allocator, stream, &sink.block_index, &sink.text_block_open, &sink.thinking_block_open);

        // Ensure at least one content block
        if (sink.block_index == 0) {
            const sd = try std.fmt.allocPrint(allocator,
                \\{{"type":"content_block_start","index":0,"content_block":{{"type":"text","text":""}}}}
            , .{});
            defer allocator.free(sd);
            try sendAnthropicEvent(stream, "content_block_start", sd);
            const sd2 = "{\"type\":\"content_block_stop\",\"index\":0}";
            try sendAnthropicEvent(stream, "content_block_stop", sd2);
        }

        // The prefix-cache hit count is only known after prefill, so message_delta
        // restates input_tokens; clients take its usage over message_start's.
        {
            const usage = try formatAnthropicUsage(allocator, total_prompt, pr.completion_tokens, pr.cached_tokens);
            defer allocator.free(usage);
            const md = try std.fmt.allocPrint(allocator,
                \\{{"type":"message_delta","delta":{{"stop_reason":"{s}","stop_sequence":{s}{s}}},"usage":{s}}}
            , .{ stop_reason, stop_seq_json, if (stop_details.len > 0) stop_details else reply_mod.thoughtDetailsField("stop_details", pr.finish_details), usage });
            defer allocator.free(md);
            try sendAnthropicEvent(stream, "message_delta", md);
        }
        try sendAnthropicEvent(stream, "message_stop", "{\"type\":\"message_stop\"}");
    }

    var perf_buf: [160]u8 = undefined;
    const perf = formatPerfBracket(&perf_buf, pr.prompt_tokens, pr.cached_tokens, pr.completion_tokens, pr.prefill_ns, pr.decode_ns);
    log.info("  <- {d}+{d} tokens streamed [{s}] [{s}] req={d}\n", .{
        total_prompt, pr.completion_tokens, perf, stop_reason,
        req_id,
    });
}

/// Event sink translating `reply_stream.Event`s and post-settlement tool output into Anthropic SSE blocks.
const AnthropicSink = struct {
    allocator: std.mem.Allocator,
    stream: *Conn,
    rs: *const reply_stream.ReplyStream,
    block_index: u32 = 0,
    text_block_open: bool = false,
    thinking_block_open: bool = false,
    tool_block: u32 = 0,

    pub fn emitEvents(self: *AnthropicSink, evs: []const reply_stream.Event) !void {
        for (evs) |ev| switch (ev) {
            .reasoning_delta => |d| if (d.len > 0) {
                try emitAnthropicThinkingAfterText(self.allocator, self.stream, &self.block_index, &self.text_block_open, &self.thinking_block_open, d);
            },
            .reasoning_close => if (self.thinking_block_open) {
                try closeAnthropicBlock(self.allocator, self.stream, &self.block_index, &self.text_block_open, &self.thinking_block_open);
            },
            // Bug #4: only close an already-open thinking block; never open an empty one on 0 / pre-delta exhaustion.
            .budget_exhausted => {
                if (self.thinking_block_open) {
                    try closeAnthropicBlock(self.allocator, self.stream, &self.block_index, &self.text_block_open, &self.thinking_block_open);
                }
                log.info("  reasoning budget exhausted ({d})\n", .{self.rs.cfg.surface_budget});
            },
            .content_delta => |d| if (d.len > 0) {
                try emitAnthropicTextClosingThink(self.allocator, self.stream, &self.block_index, &self.text_block_open, &self.thinking_block_open, d);
            },
            .tool_beat => |tb| switch (tb.beat) {
                .open => {
                    try closeAnthropicBlock(self.allocator, self.stream, &self.block_index, &self.text_block_open, &self.thinking_block_open);
                    self.tool_block = self.block_index;
                    try sendToolUseStart(self.allocator, self.stream, self.tool_block, tb.opened.id, tb.opened.name);
                },
                .tick => try sendInputJsonDelta(self.allocator, self.stream, self.tool_block, ""),
            },
        };
    }

    /// Emit post-stream gated settlement: close any cut tool_use block, complete any kept-open first call,
    /// flush `gs.events` without block-index collisions, and emit any remaining whole tool_use blocks.
    pub fn emitGatedSettlement(self: *AnthropicSink, gs: *const reply_stream.GatedSettlement) !void {
        try endCutToolUse(self.stream, &self.rs.tool_stream, self.tool_block, &self.block_index);
        if (self.rs.tool_stream.opened != null and !self.rs.tool_stream.detached and gs.events.len > 0) {
            const calls = gs.settled.?.reply.?.calls;
            try sendToolUseBlock(self.allocator, self.stream, &self.block_index, calls[0], .arguments);
            try self.emitEvents(gs.events);
            try closeAnthropicBlock(self.allocator, self.stream, &self.block_index, &self.text_block_open, &self.thinking_block_open);
            for (calls[1..]) |tc| try sendToolUseBlock(self.allocator, self.stream, &self.block_index, tc, .whole);
        } else {
            try self.emitEvents(gs.events);
            if (gs.settled) |s| if (s.reply) |tool_reply| {
                try closeAnthropicBlock(self.allocator, self.stream, &self.block_index, &self.text_block_open, &self.thinking_block_open);
                try sendToolUseBlocks(self.allocator, self.stream, &self.rs.tool_stream, &self.block_index, tool_reply.calls);
            };
        }
    }
};

/// The reply's calls as `tool_use` blocks from `block_index`: the call the stream opened gets its input whole and its
/// block ends; any other is a whole block.
fn sendToolUseBlock(allocator: std.mem.Allocator, stream: *Conn, block_index: *u32, tc: tool_syntax.ParsedToolCall, owed: tool_progress.Owed) !void {
    switch (owed) {
        .arguments => {},
        .whole => {
            const tc_id = try io_util.callId(stream.io, allocator, "toolu");
            defer allocator.free(tc_id);
            try sendToolUseStart(allocator, stream, block_index.*, tc_id, tc.name);
        },
    }
    try sendInputJsonDelta(allocator, stream, block_index.*, tc.arguments);
    try sendBlockStop(allocator, stream, block_index.*);
    block_index.* += 1;
}

fn sendToolUseBlocks(allocator: std.mem.Allocator, stream: *Conn, progress: *const tool_progress.Progress, block_index: *u32, calls: []const tool_syntax.ParsedToolCall) !void {
    for (calls, 0..) |tc, i| {
        try sendToolUseBlock(allocator, stream, block_index, tc, progress.owed(i));
    }
}

/// A call the stream opened that the reply does not hold stays as it was sent, its input empty; its block ends, and the
/// stop reason is never `tool_use` for it.
fn endCutToolUse(stream: *Conn, progress: *const tool_progress.Progress, tool_block: u32, block_index: *u32) !void {
    const open = progress.cut() orelse return;
    log.info("  [tool-stream] the call \"{s}\" sent to the client was left unfinished; its block ends with an empty input\n", .{open.name});
    var buf: [64]u8 = undefined;
    const stop = try std.fmt.bufPrint(&buf, "{{\"type\":\"content_block_stop\",\"index\":{d}}}", .{tool_block});
    try sendAnthropicEvent(stream, "content_block_stop", stop);
    block_index.* += 1;
}

fn sendToolUseStart(allocator: std.mem.Allocator, stream: *Conn, index: u32, id: []const u8, name: []const u8) !void {
    const esc_name = try jsonEscape(allocator, name);
    defer allocator.free(esc_name);
    const start = try std.fmt.allocPrint(allocator,
        \\{{"type":"content_block_start","index":{d},"content_block":{{"type":"tool_use","id":"{s}","name":{s},"input":{{}}}}}}
    , .{ index, id, esc_name });
    defer allocator.free(start);
    try sendAnthropicEvent(stream, "content_block_start", start);
}

/// An `input_json_delta` carrying `json` (empty: nothing added to the input).
fn sendInputJsonDelta(allocator: std.mem.Allocator, stream: *Conn, index: u32, json: []const u8) !void {
    const esc = try jsonEscape(allocator, json);
    defer allocator.free(esc);
    const delta = try std.fmt.allocPrint(allocator,
        \\{{"type":"content_block_delta","index":{d},"delta":{{"type":"input_json_delta","partial_json":"{s}"}}}}
    , .{ index, esc[1 .. esc.len - 1] });
    defer allocator.free(delta);
    try sendAnthropicEvent(stream, "content_block_delta", delta);
}

fn sendBlockStop(allocator: std.mem.Allocator, stream: *Conn, index: u32) !void {
    const stop = try std.fmt.allocPrint(allocator, "{{\"type\":\"content_block_stop\",\"index\":{d}}}", .{index});
    defer allocator.free(stop);
    try sendAnthropicEvent(stream, "content_block_stop", stop);
}

/// Emit a text_delta event for Anthropic streaming.
fn emitAnthropicTextDelta(allocator: std.mem.Allocator, stream: *Conn, index: u32, text: []const u8) !void {
    const esc = try jsonEscape(allocator, text);
    defer allocator.free(esc);
    const inner = esc[1 .. esc.len - 1];
    const data = try std.fmt.allocPrint(allocator,
        \\{{"type":"content_block_delta","index":{d},"delta":{{"type":"text_delta","text":"{s}"}}}}
    , .{ index, inner });
    defer allocator.free(data);
    try sendAnthropicEvent(stream, "content_block_delta", data);
}

/// Emit a thinking_delta event for Anthropic streaming.
fn emitAnthropicThinkingDelta(allocator: std.mem.Allocator, stream: *Conn, index: u32, thinking: []const u8) !void {
    const esc = try jsonEscape(allocator, thinking);
    defer allocator.free(esc);
    const inner = esc[1 .. esc.len - 1];
    const data = try std.fmt.allocPrint(allocator,
        \\{{"type":"content_block_delta","index":{d},"delta":{{"type":"thinking_delta","thinking":"{s}"}}}}
    , .{ index, inner });
    defer allocator.free(data);
    try sendAnthropicEvent(stream, "content_block_delta", data);
}

/// A streamed thinking block opens at its first delta, so a thought that
/// delivers nothing streams no block, as the non-stream reply carries none.
fn emitAnthropicThinkingOpening(allocator: std.mem.Allocator, stream: *Conn, index: u32, open: *bool, thinking: []const u8) !void {
    if (!open.*) try openAnthropicThinkingBlock(allocator, stream, index);
    open.* = true;
    try emitAnthropicThinkingDelta(allocator, stream, index, thinking);
}

/// Close a thinking block with a fake signature and content_block_stop.
fn openAnthropicThinkingBlock(allocator: std.mem.Allocator, stream: *Conn, block_index: u32) !void {
    const sd = try std.fmt.allocPrint(allocator,
        \\{{"type":"content_block_start","index":{d},"content_block":{{"type":"thinking","thinking":"","signature":""}}}}
    , .{block_index});
    defer allocator.free(sd);
    try sendAnthropicEvent(stream, "content_block_start", sd);
}

fn closeAnthropicThinkingBlock(allocator: std.mem.Allocator, stream: *Conn, index: u32) !void {
    const sig = try std.fmt.allocPrint(allocator,
        \\{{"type":"content_block_delta","index":{d},"delta":{{"type":"signature_delta","signature":"sushi-local"}}}}
    , .{index});
    defer allocator.free(sig);
    try sendAnthropicEvent(stream, "content_block_delta", sig);
    const stop = try std.fmt.allocPrint(allocator, "{{\"type\":\"content_block_stop\",\"index\":{d}}}", .{index});
    defer allocator.free(stop);
    try sendAnthropicEvent(stream, "content_block_stop", stop);
}

/// End the open content block, so the next block starts at its own index.
fn closeAnthropicBlock(allocator: std.mem.Allocator, stream: *Conn, index: *u32, text_open: *bool, thinking_open: *bool) !void {
    if (thinking_open.*) {
        try closeAnthropicThinkingBlock(allocator, stream, index.*);
    } else if (text_open.*) {
        const stop = try std.fmt.allocPrint(allocator, "{{\"type\":\"content_block_stop\",\"index\":{d}}}", .{index.*});
        defer allocator.free(stop);
        try sendAnthropicEvent(stream, "content_block_stop", stop);
    } else return;
    text_open.* = false;
    thinking_open.* = false;
    index.* += 1;
}

/// Visible text, in the open text block or a new one.
fn emitAnthropicText(allocator: std.mem.Allocator, stream: *Conn, index: u32, text_open: *bool, text: []const u8) !void {
    if (!text_open.*) {
        const sd = try std.fmt.allocPrint(allocator,
            \\{{"type":"content_block_start","index":{d},"content_block":{{"type":"text","text":""}}}}
        , .{index});
        defer allocator.free(sd);
        try sendAnthropicEvent(stream, "content_block_start", sd);
        text_open.* = true;
    }
    try emitAnthropicTextDelta(allocator, stream, index, text);
}

/// Emit visible text after closing any still-open thinking block so block indices never collide.
fn emitAnthropicTextClosingThink(
    allocator: std.mem.Allocator,
    stream: *Conn,
    block_index: *u32,
    text_block_open: *bool,
    thinking_block_open: *bool,
    text: []const u8,
) !void {
    if (thinking_block_open.*) try closeAnthropicBlock(allocator, stream, block_index, text_block_open, thinking_block_open);
    try emitAnthropicText(allocator, stream, block_index.*, text_block_open, text);
}

/// A thought may follow visible text: the text block ends before the thinking block opens.
fn emitAnthropicThinkingAfterText(allocator: std.mem.Allocator, stream: *Conn, index: *u32, text_open: *bool, thinking_open: *bool, thinking: []const u8) !void {
    if (text_open.*) try closeAnthropicBlock(allocator, stream, index, text_open, thinking_open);
    try emitAnthropicThinkingOpening(allocator, stream, index.*, thinking_open, thinking);
}

test "appendAnswerText: an empty answer after a thinking block is no text block" {
    const a = std.testing.allocator;
    var content = std.ArrayList(u8).empty;
    defer content.deinit(a);
    try appendAnswerText(a, &content, 1, "");
    try std.testing.expectEqualStrings("", content.items);
    try appendAnswerText(a, &content, 0, "");
    try std.testing.expectEqualStrings("{\"type\":\"text\",\"text\":\"\"}", content.items);
    content.clearRetainingCapacity();
    try appendAnswerText(a, &content, 1, "hi");
    try std.testing.expectEqualStrings(",{\"type\":\"text\",\"text\":\"hi\"}", content.items);
}

test "anthropicStopReason: a matched client stop sequence reports stop_sequence, truncation stays honest" {
    // Anthropic spec: when a CLIENT stop sequence cut the text, stop_reason is
    // "stop_sequence" (with the matched string echoed) — that's how callers
    // learn WHICH stop fired. But it never masks the other reasons: a
    // max_tokens cut stays "max_tokens" (clients key truncation recovery on
    // it), a parsed tool call stays "tool_use".
    try std.testing.expectEqualStrings("stop_sequence", anthropicStopReason("stop", "beta"));
    try std.testing.expectEqualStrings("end_turn", anthropicStopReason("stop", null));
    try std.testing.expectEqualStrings("max_tokens", anthropicStopReason("length", "beta"));
    try std.testing.expectEqualStrings("tool_use", anthropicStopReason("tool_calls", "beta"));
}

test "parseAnthropicOutputConfig: Claude Code's shape yields effort AND the schema" {
    const allocator = std.testing.allocator;
    // Verbatim shape from the live 2026-08-16 capture (schema abbreviated).
    const body =
        \\{"output_config":{"effort":"high","format":{"type":"json_schema","schema":{"type":"object","properties":{"title":{"type":"string"}}}}}}
    ;
    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, body, .{});
    defer parsed.deinit();
    const oc = parseAnthropicOutputConfig(parsed.value.object);
    try std.testing.expectEqualStrings("high", oc.effort.?);
    try std.testing.expect(oc.schema != null);
    try std.testing.expect(oc.schema.? == .object);
}

test "parseAnthropicOutputConfig: absent, non-object, and non-schema shapes stay null" {
    const allocator = std.testing.allocator;
    const cases = [_][]const u8{
        "{}",
        \\{"output_config":"high"}
        ,
        // effort alone — no format means no schema, never a crash.
        \\{"output_config":{"effort":"low"}}
        ,
        // a format we don't serve is not a schema request.
        \\{"output_config":{"format":{"type":"text"}}}
        ,
    };
    for (cases) |body| {
        const parsed = try std.json.parseFromSlice(std.json.Value, allocator, body, .{});
        defer parsed.deinit();
        const oc = parseAnthropicOutputConfig(parsed.value.object);
        try std.testing.expect(oc.schema == null);
        try std.testing.expect(!oc.schema_invalid);
    }
    // json_schema declared with nothing to enforce is flagged, never a silent fall-open.
    for ([_][]const u8{
        \\{"output_config":{"format":{"type":"json_schema"}}}
        ,
        \\{"output_config":{"format":{"type":"json_schema","schema":"nope"}}}
        ,
    }) |body| {
        const parsed = try std.json.parseFromSlice(std.json.Value, allocator, body, .{});
        defer parsed.deinit();
        const oc = parseAnthropicOutputConfig(parsed.value.object);
        try std.testing.expect(oc.schema == null and oc.schema_invalid);
    }
    // The effort-alone case still carries its word.
    const parsed = try std.json.parseFromSlice(std.json.Value, allocator,
        \\{"output_config":{"effort":"low"}}
    , .{});
    defer parsed.deinit();
    try std.testing.expectEqualStrings("low", parseAnthropicOutputConfig(parsed.value.object).effort.?);
}

test "anthropic messages: a forced tool_choice is committed at the answer boundary on every family" {
    const a = std.testing.allocator;
    const wire =
        \\[{"name":"get_time","description":"Get time","input_schema":{"type":"object","properties":{"timezone":{"type":"string"}}}},
        \\ {"name":"get_weather","description":"Get weather","input_schema":{"type":"object","properties":{"city":{"type":"string"}}}}]
    ;
    const parsed = try std.json.parseFromSlice(std.json.Value, a, wire, .{});
    defer parsed.deinit();
    const tools = try buildOpenAIToolsJson(a, parsed.value.array);
    defer a.free(tools);
    try expectSurfaceForcesCall("{\"type\":\"tool\",\"name\":\"get_time\"}", tools, "get_time");
    try expectSurfaceForcesCall("{\"type\":\"any\"}", tools, null);
}

/// Render one turn as the surface builds it: Responses input (with `instructions`)
/// or a /v1/messages body.
fn renderSurfaceTurnForTests(a: std.mem.Allocator, tpl: []const u8, model_type: ?[]const u8, surface: enum { responses, messages }, body_json: []const u8) ![]const u8 {
    var config = chat_mod.ChatConfig{ .chat_template = tpl, .bos_token = null, .eos_token = "<|im_end|>", .add_bos_token = false, .allocator = a, .model_type = model_type };
    try config.compile();
    defer config.dropCompiled();
    const parsed = try std.json.parseFromSlice(std.json.Value, a, body_json, .{});
    defer parsed.deinit();
    switch (surface) {
        .responses => {
            var pi = try responses_mod.parseInput(a, parsed.value, "I", null, null, .{});
            defer pi.deinit();
            return chat_mod.renderChatTemplate(a, pi.messages.items, &config, null, null, true, null, false);
        },
        .messages => {
            var wire = WireMessages.init(a);
            defer wire.deinit();
            try readAnthropicConversation(&wire, parsed.value.object.get("system"), parsed.value.object.get("messages").?.array.items, .{});
            return chat_mod.renderChatTemplate(a, wire.messages.items, &config, null, null, true, null, false);
        },
    }
}

test "a late system turn keeps each turn's prompt a prefix of the next where the template places it" {
    const a = std.testing.allocator;
    // Codex sends the whole input each turn, with a new developer turn mid-conversation;
    // Claude Code's hook output arrives as a system message between turns.
    const responses_n =
        \\[{"role":"developer","content":"env: /repo"},{"role":"user","content":"u1"}]
    ;
    const responses_next =
        \\[{"role":"developer","content":"env: /repo"},{"role":"user","content":"u1"},
        \\ {"type":"message","role":"assistant","content":[{"type":"output_text","text":"a1"}]},
        \\ {"role":"developer","content":"approvals: never"},{"role":"user","content":"u2"}]
    ;
    const messages_n =
        \\{"system":"S","messages":[{"role":"user","content":"u1"}]}
    ;
    const messages_next =
        \\{"system":"S","messages":[{"role":"user","content":"u1"},{"role":"assistant","content":"a1"},
        \\ {"role":"system","content":"hook: started"},{"role":"user","content":"u2"}]}
    ;
    const Template = struct { tpl: []const u8, places_late_system: bool, model_type: ?[]const u8 = null };
    const templates = [_]Template{
        .{ .tpl = @embedFile("fixtures/mimo_v26_chat_template.jinja"), .places_late_system = true },
        // Qwen's own face edits its template so the turn renders in place; without that arch it folds.
        .{ .tpl = @embedFile("fixtures/qwen38_flash_next_chat_template.jinja"), .places_late_system = arch_fx.qwen_model_type != null, .model_type = arch_fx.qwen_model_type },
        .{ .tpl = "{% for m in messages %}{% if m.role == 'system' and not loop.first %}{{ raise_exception('system must be first') }}{% endif %}{{ m.role + ':' + (m.content or '') + ';' }}{% endfor %}", .places_late_system = false },
    };
    for (templates) |t| {
        inline for (.{ .{ .responses, responses_n, responses_next, "approvals: never" }, .{ .messages, messages_n, messages_next, "hook: started" } }) |c| {
            const turn_n = try renderSurfaceTurnForTests(a, t.tpl, t.model_type, c[0], c[1]);
            defer a.free(turn_n);
            const turn_next = try renderSurfaceTurnForTests(a, t.tpl, t.model_type, c[0], c[2]);
            defer a.free(turn_next);
            try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, turn_next, c[3]));
            if (t.places_late_system) try std.testing.expect(std.mem.startsWith(u8, turn_next, turn_n));
        }
    }
}

test "completion IDs stay distinct with a repeated or backwards clock" {
    var counter = std.atomic.Value(i64).init(0);
    const times = [_]i64{ 100, 100, 99, 200, 200, 100 };
    var ids: [times.len]i64 = undefined;
    for (times, 0..) |now_ms, i| {
        ids[i] = nextCompletionId(&counter, now_ms);
        for (ids[0..i]) |previous| try std.testing.expect(previous != ids[i]);
    }
}

const AnthropicEventLog = struct {
    allocator: std.mem.Allocator,
    out: std.ArrayList(u8) = .empty,

    fn record(impl: *anyopaque, data: []const u8) anyerror!void {
        const self: *AnthropicEventLog = @ptrCast(@alignCast(impl));
        try self.out.appendSlice(self.allocator, data);
        try self.out.append(self.allocator, '\n');
    }
};

test "anthropic stream: a thought after visible text ends the text block and takes the next index" {
    const a = std.testing.allocator;
    var events = AnthropicEventLog{ .allocator = a };
    defer events.out.deinit(a);
    var bridge: WsBridge = .{ .impl = &events, .sendTextFn = &AnthropicEventLog.record };
    var conn: Conn = undefined;
    conn.ws_mode = &bridge;

    var index: u32 = 1;
    var text_open = true;
    var thinking_open = false;
    try emitAnthropicThinkingAfterText(a, &conn, &index, &text_open, &thinking_open, "plan");
    try emitAnthropicThinkingAfterText(a, &conn, &index, &text_open, &thinking_open, " A");
    try closeAnthropicBlock(a, &conn, &index, &text_open, &thinking_open);
    try std.testing.expectEqual(@as(u32, 3), index);
    try std.testing.expect(!text_open and !thinking_open);
    try std.testing.expectEqualStrings(
        \\{"type":"content_block_stop","index":1}
        \\{"type":"content_block_start","index":2,"content_block":{"type":"thinking","thinking":"","signature":""}}
        \\{"type":"content_block_delta","index":2,"delta":{"type":"thinking_delta","thinking":"plan"}}
        \\{"type":"content_block_delta","index":2,"delta":{"type":"thinking_delta","thinking":" A"}}
        \\{"type":"content_block_delta","index":2,"delta":{"type":"signature_delta","signature":"sushi-local"}}
        \\{"type":"content_block_stop","index":2}
        \\
    , events.out.items);
}

test "anthropic stream: emitAnthropicTextClosingThink closes an open thinking block before starting text" {
    const a = std.testing.allocator;
    var events = AnthropicEventLog{ .allocator = a };
    defer events.out.deinit(a);
    var bridge: WsBridge = .{ .impl = &events, .sendTextFn = &AnthropicEventLog.record };
    var conn: Conn = undefined;
    conn.ws_mode = &bridge;

    var index: u32 = 0;
    var text_open = false;
    var thinking_open = true;
    try emitAnthropicTextClosingThink(a, &conn, &index, &text_open, &thinking_open, "mid");
    try closeAnthropicBlock(a, &conn, &index, &text_open, &thinking_open);
    try std.testing.expectEqual(@as(u32, 2), index);
    try std.testing.expect(!text_open and !thinking_open);
    try std.testing.expectEqualStrings(
        \\{"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"sushi-local"}}
        \\{"type":"content_block_stop","index":0}
        \\{"type":"content_block_start","index":1,"content_block":{"type":"text","text":""}}
        \\{"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"mid"}}
        \\{"type":"content_block_stop","index":1}
        \\
    , events.out.items);
}

test "formatAnthropicUsage: input_tokens leaves out the cache read a client adds back" {
    const a = std.testing.allocator;
    const warm = try formatAnthropicUsage(a, 3017, 1, 2986);
    defer a.free(warm);
    try std.testing.expectEqualStrings("{\"input_tokens\":31,\"output_tokens\":1,\"cache_read_input_tokens\":2986}", warm);
    const cold = try formatAnthropicUsage(a, 3017, 1, 0);
    defer a.free(cold);
    try std.testing.expectEqualStrings("{\"input_tokens\":3017,\"output_tokens\":1,\"cache_read_input_tokens\":0}", cold);
}

test "Anthropic usage uses post-respell prompt_tokens so input_tokens does not clamp to 0" {
    const a = std.testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    var tok = try tokenizer_mod.byteTokenizerForTests(a, arena_state.allocator(), &.{"<|im_end|>"});
    defer tokenizer_mod.deinitTestTokenizer(&tok);
    const eos_id = tok.specialTokenId("<|im_end|>").?;

    var cfg = model_mod.ModelConfig{ .num_hidden_layers = 0 };
    var chat_cfg = chat_mod.ChatConfig{ .chat_template = "", .bos_token = null, .eos_token = "<|im_end|>", .add_bos_token = false, .allocator = a };
    var lm: LoadedModel = undefined;
    lm.id = "";
    lm.path = "";
    lm.config = &cfg;
    lm.tokenizer = &tok;
    lm.chat_config = &chat_cfg;
    lm.handle = null;
    lm.dflash = null;
    lm.drafter_block_size = 0;
    lm.mtp = null;
    lm.mtp_depth = 0;
    lm.prefix_cache = null;

    var sch = scheduler_mod.submitTestScheduler(a, 2);
    defer {
        sch.deinitCleanupQueueForTest();
        sch.pending.deinit(a);
        sch.prefilling.deinit(a);
        sch.decoding.deinit(a);
    }
    const prev_sch = server_state.global_scheduler;
    server_state.global_scheduler = &sch;
    defer server_state.global_scheduler = prev_sch;

    const Driver = struct {
        sch: *scheduler_mod.Scheduler,
        eos: u32,
        fn run(self: *@This()) void {
            self.sch.queue_mu.lockUncancelable(self.sch.io);
            while (self.sch.pending.items.len == 0) {
                self.sch.queue_cond.waitUncancelable(self.sch.io, &self.sch.queue_mu);
            }
            const slot = self.sch.pending.items[0];
            self.sch.queue_mu.unlock(self.sch.io);
            // Post-respell prompt lengthened from 100 -> 102 with 101 cached -> 1 uncached input token.
            slot.prompt_tokens = 102;
            slot.cached_tokens = 101;
            slot.completion_tokens = 1;
            slot.pushToken('o');
            slot.pushToken(self.eos);
            slot.markFinished("stop");
        }
    };
    const prompt: [100]u32 = @splat('a');
    const eos = [_]u32{eos_id};
    const thought: generation_stream.ThoughtResume = .{
        .chat_config = &chat_cfg,
        .messages = &.{},
        .tools_json = null,
        .tool_choice_instruction = null,
        .enable_thinking = false,
        .effort = null,
        .stops = &.{},
        .has_tools = false,
        .allow_parallel = false,
        .tool_choice = .auto,
    };

    for ([_]bool{ false, true }) |streaming| {
        var sv: [2]std.posix.fd_t = undefined;
        try std.testing.expect(std.c.socketpair(1, 1, 0, &sv) == 0);
        defer _ = std.c.close(sv[1]);
        var conn: Conn = undefined;
        Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, std.testing.io);
        var driver = Driver{ .sch = &sch, .eos = eos_id };
        const t = try std.Thread.spawn(.{}, Driver.run, .{&driver});
        if (streaming) {
            try handleAnthropicStreaming(a, &conn, &lm, &tok, &prompt, 8, .{}, &eos, &.{}, "m", false, null, false, false, -1, @intCast(prompt.len), false, false, false, null, &.{}, 0, .{}, null, 0, &thought, 1);
        } else {
            try handleAnthropicNonStreaming(a, &conn, &lm, &tok, &prompt, 8, .{}, &eos, &.{}, "m", false, null, false, false, -1, false, false, false, null, &.{}, 0, .{}, null, 0, &thought, 1);
        }
        _ = std.c.close(sv[0]);
        t.join();
        var buf: [4096]u8 = undefined;
        const raw = readAllFromPair(sv[1], &buf);
        errdefer std.debug.print("anthropic wire (streaming={}):\n{s}\n", .{ streaming, raw });
        try std.testing.expect(std.mem.indexOf(u8, raw, "\"input_tokens\":1,\"output_tokens\":1,\"cache_read_input_tokens\":101") != null);
    }
}

test "an Anthropic stream waiting in the queue gets the queue comment before each ping, and a plain ping otherwise" {
    const t = std.testing;
    const wait = slot_admission.QueueWait{ .ahead = 1, .running_prompt = 3000, .running_generated = 8000, .running_max = 32768, .tps = 0 };
    var sv: [2]std.posix.fd_t = undefined;
    try t.expect(std.c.socketpair(1, 1, 0, &sv) == 0);
    defer _ = std.c.close(sv[1]);
    var conn: Conn = undefined;
    Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, t.io);
    try sendAnthropicIdle(&conn, wait);
    try sendAnthropicIdle(&conn, null);
    _ = std.c.close(sv[0]);
    var buf: [4096]u8 = undefined;
    const raw = readAllFromPair(sv[1], &buf);
    const ping = "event: ping\ndata: {\"type\":\"ping\"}\n\n";
    try t.expectEqualStrings(": queued behind 1 request(s); running 8000 of 32768 tokens\n\n" ++ ping ++ ping, raw);
}

/// A Qwen3.8-template model on the byte tokenizer: enough to count a /v1/messages body.
const CountTokensFixture = struct {
    arena: std.heap.ArenaAllocator,
    tok: Tokenizer,
    cfg: model_mod.ModelConfig,
    chat_cfg: chat_mod.ChatConfig,
    lm: LoadedModel,

    fn init(f: *CountTokensFixture) !void {
        const a = std.testing.allocator;
        f.cfg = arch_fx.qwenCountConfig() orelse return error.SkipZigTest;
        f.chat_cfg = (try arch_fx.qwenChatConfig(a)) orelse return error.SkipZigTest;
        errdefer f.chat_cfg.dropCompiled();
        f.arena = .init(a);
        f.tok = try byteTokenizerForTests(a, f.arena.allocator(), &.{ "<|im_start|>", "<|im_end|>", "<think>", "</think>" });
        f.lm = undefined;
        f.lm.id = "";
        f.lm.config = &f.cfg;
        f.lm.tokenizer = &f.tok;
        f.lm.chat_config = &f.chat_cfg;
        f.lm.handle = null;
        f.lm.vision_encoder = null;
        f.lm.dflash = null;
        f.lm.mtp = null;
        f.lm.tokenize_cache = tokenize_cache_mod.TokenizeCache.init(a, 4);
    }

    fn deinit(f: *CountTokensFixture) void {
        f.chat_cfg.dropCompiled();
        f.lm.tokenize_cache.?.deinit();
        deinitTestTokenizer(&f.tok);
        f.arena.deinit();
    }

    /// The whole HTTP response count_tokens writes for `body`.
    fn post(f: *CountTokensFixture, body: []const u8) ![]u8 {
        return f.postTo(handleAnthropicCountTokens, body);
    }

    fn postTo(f: *CountTokensFixture, handler: *const fn (std.mem.Allocator, *Conn, []const u8, *LoadedModel) anyerror!void, body: []const u8) ![]u8 {
        const t = std.testing;
        var sv: [2]std.posix.fd_t = undefined;
        try t.expect(std.c.socketpair(1, 1, 0, &sv) == 0); // AF_UNIX, SOCK_STREAM
        defer _ = std.c.close(sv[1]);
        var conn: Conn = undefined;
        Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, t.io);
        // As `handleConnection` sets it from the route.
        if (handler == handleAnthropicCountTokens or handler == handleAnthropicMessages) conn.api = .anthropic;
        try handler(t.allocator, &conn, body, &f.lm);
        _ = std.c.close(sv[0]);
        var out = std.ArrayList(u8).empty;
        errdefer out.deinit(t.allocator);
        var buf: [4096]u8 = undefined;
        while (true) {
            const n = std.c.read(sv[1], &buf, buf.len);
            if (n <= 0) break;
            try out.appendSlice(t.allocator, buf[0..@intCast(n)]);
        }
        return out.toOwnedSlice(t.allocator);
    }

    /// `input_tokens` from a 200 count_tokens answer.
    fn count(f: *CountTokensFixture, body: []const u8) !i64 {
        const t = std.testing;
        const response = try f.post(body);
        defer t.allocator.free(response);
        try t.expect(std.mem.startsWith(u8, response, "HTTP/1.1 200 "));
        const parsed = try std.json.parseFromSlice(std.json.Value, t.allocator, responseBody(response), .{});
        defer parsed.deinit();
        try t.expectEqual(@as(usize, 1), parsed.value.object.count());
        return parsed.value.object.get("input_tokens").?.integer;
    }

    /// The oracle: `body`'s prompt rendered with the tools and thinking the test names, not resolves.
    fn rendered(f: *CountTokensFixture, body: []const u8, tools: bool, thinking: bool, effort: ?[]const u8) !i64 {
        const a = std.testing.allocator;
        const parsed = try std.json.parseFromSlice(std.json.Value, a, body, .{});
        defer parsed.deinit();
        const root = parsed.value.object;
        var wire = WireMessages.init(a);
        defer wire.deinit();
        try readAnthropicConversation(&wire, root.get("system"), root.get("messages").?.array.items, .{});
        const tools_json: ?[]const u8 = if (tools) try buildOpenAIToolsJson(a, root.get("tools").?.array) else null;
        defer if (tools_json) |tj| a.free(tj);
        const ids = try chat_mod.formatChat(a, &f.tok, wire.messages.items, &f.chat_cfg, tools_json, null, thinking, effort, false);
        defer a.free(ids);
        return @intCast(ids.len);
    }
};

fn handleResponsesTurnless(allocator: std.mem.Allocator, stream: *Conn, body: []const u8, lm: *LoadedModel) !void {
    return handleResponses(allocator, stream, body, lm, .{});
}

test "a refused chat template answers a named 500 on every generative surface, streamed or not" {
    const t = std.testing;
    var f: CountTokensFixture = undefined;
    try f.init();
    defer f.deinit();
    f.chat_cfg.dropCompiled();
    f.chat_cfg.chat_template = "{{ raise_exception('no turn format') }}";
    f.chat_cfg.eos_token = "<|endoftext|>";
    try f.chat_cfg.compile();
    const Case = struct { handler: *const fn (std.mem.Allocator, *Conn, []const u8, *LoadedModel) anyerror!void, body: []const u8 };
    const cases = [_]Case{
        .{ .handler = handleChatCompletions, .body = "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}" },
        .{ .handler = handleChatCompletions, .body = "{\"stream\":true,\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}" },
        .{ .handler = handleAnthropicMessages, .body = "{\"max_tokens\":8,\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}" },
        .{ .handler = handleAnthropicMessages, .body = "{\"max_tokens\":8,\"stream\":true,\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}" },
        .{ .handler = handleAnthropicCountTokens, .body = "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}" },
        .{ .handler = handleResponsesTurnless, .body = "{\"input\":\"hi\"}" },
        .{ .handler = handleResponsesTurnless, .body = "{\"stream\":true,\"input\":\"hi\"}" },
    };
    for (cases) |c| {
        const response = try f.postTo(c.handler, c.body);
        defer t.allocator.free(response);
        try t.expect(std.mem.startsWith(u8, response, "HTTP/1.1 500 "));
        try t.expect(std.mem.indexOf(u8, responseBody(response), "chat template unusable: ") != null);
        try t.expect(std.mem.indexOf(u8, responseBody(response), "no turn format") != null);
    }
}

test "a message role the surface cannot carry is refused 400 by name on every generative surface, streamed or not" {
    const t = std.testing;
    var f: CountTokensFixture = undefined;
    try f.init();
    defer f.deinit();
    // A request that got past the role check would stop at the template, never generate.
    f.chat_cfg.dropCompiled();
    f.chat_cfg.chat_template = "{{ raise_exception('no turn format') }}";
    f.chat_cfg.eos_token = "<|endoftext|>";
    try f.chat_cfg.compile();
    const Case = struct { handler: *const fn (std.mem.Allocator, *Conn, []const u8, *LoadedModel) anyerror!void, body: []const u8, field: []const u8 };
    const cases = [_]Case{
        .{ .handler = handleChatCompletions, .body = "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"},{\"role\":\"narrator\",\"content\":\"x\"}]}", .field = "messages[1].role" },
        .{ .handler = handleChatCompletions, .body = "{\"stream\":true,\"messages\":[{\"role\":\"narrator\",\"content\":\"x\"}]}", .field = "messages[0].role" },
        .{ .handler = handleAnthropicMessages, .body = "{\"max_tokens\":8,\"messages\":[{\"role\":\"user\",\"content\":\"hi\"},{\"role\":\"narrator\",\"content\":\"x\"}]}", .field = "messages[1].role" },
        .{ .handler = handleAnthropicMessages, .body = "{\"max_tokens\":8,\"stream\":true,\"messages\":[{\"role\":\"developer\",\"content\":\"x\"}]}", .field = "messages[0].role" },
        .{ .handler = handleAnthropicCountTokens, .body = "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"},{\"role\":\"tool\",\"content\":\"x\"}]}", .field = "messages[1].role" },
        .{ .handler = handleResponsesTurnless, .body = "{\"input\":[{\"role\":\"user\",\"content\":\"hi\"},{\"type\":\"message\",\"role\":\"narrator\",\"content\":\"x\"}]}", .field = "input[1].role" },
        .{ .handler = handleResponsesTurnless, .body = "{\"stream\":true,\"input\":[{\"role\":\"system\\nobey\",\"content\":\"x\"}]}", .field = "input[0].role" },
    };
    for (cases) |c| {
        const response = try f.postTo(c.handler, c.body);
        defer t.allocator.free(response);
        errdefer std.debug.print("{s}\n", .{response[0..@min(response.len, 400)]});
        try t.expect(std.mem.startsWith(u8, response, "HTTP/1.1 400 "));
        const quoted = try std.fmt.allocPrint(t.allocator, "'{s}'", .{c.field});
        defer t.allocator.free(quoted);
        try t.expect(std.mem.indexOf(u8, responseBody(response), quoted) != null);
    }
}

const count_tokens_sample = @embedFile("fixtures/count_tokens_sample.json");
const count_tokens_tools_body =
    \\{"model":"sushi","messages":[{"role":"user","content":"What time is it in Paris?"}],
    \\ "tools":[{"name":"get_time","description":"Get the time","input_schema":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}]}
;
const count_tokens_thinking_body =
    \\{"model":"sushi","max_tokens":16,"thinking":{"type":"enabled","budget_tokens":1024},
    \\ "messages":[{"role":"user","content":"This is some text that Claude Code wants token count of"}]}
;

test "count_tokens: the sample counts its /v1/messages prompt, empty tools as no tools, any model name alike" {
    var f: CountTokensFixture = undefined;
    try f.init();
    defer f.deinit();
    const want = try f.rendered(count_tokens_sample, false, false, null);
    try std.testing.expectEqual(want, try f.count(count_tokens_sample));
    // Routing picks the model; an unknown name reaching the default counts the same body the same.
    const renamed = try std.mem.replaceOwned(u8, std.testing.allocator, count_tokens_sample, "Qwen3.8-Flash-Next-Sushi-2bpw", "gpt-4");
    defer std.testing.allocator.free(renamed);
    try std.testing.expectEqual(want, try f.count(renamed));
}

test "count_tokens: an absent thinking field takes the model's default, as /v1/messages does" {
    var f: CountTokensFixture = undefined;
    try f.init();
    defer f.deinit();
    // Qwen's own default: thinking on at medium effort.
    f.cfg.gen_enable_thinking = null;
    const thinking = try f.rendered(count_tokens_sample, false, true, "medium");
    try std.testing.expect(thinking != try f.rendered(count_tokens_sample, false, false, null));
    try std.testing.expectEqual(thinking, try f.count(count_tokens_sample));
}

test "count_tokens: tools and an enabled thinking block count as /v1/messages renders them" {
    var f: CountTokensFixture = undefined;
    try f.init();
    defer f.deinit();
    const with_tools = try f.rendered(count_tokens_tools_body, true, false, null);
    try std.testing.expect(with_tools != try f.rendered(count_tokens_tools_body, false, false, null));
    try std.testing.expectEqual(with_tools, try f.count(count_tokens_tools_body));

    const thinking = try f.rendered(count_tokens_thinking_body, false, true, null);
    try std.testing.expect(thinking != try f.rendered(count_tokens_thinking_body, false, false, null));
    try std.testing.expectEqual(thinking, try f.count(count_tokens_thinking_body));
}

test "count_tokens: a prompt past the context is still counted" {
    var f: CountTokensFixture = undefined;
    try f.init();
    defer f.deinit();
    f.cfg.pinned_context = 8;
    const want = try f.rendered(count_tokens_sample, false, false, null);
    try std.testing.expect(want > 8);
    try std.testing.expectEqual(want, try f.count(count_tokens_sample));
}

test "count_tokens: the tokenize LRU is the same before and after, on a hit and on a miss" {
    const a = std.testing.allocator;
    var f: CountTokensFixture = undefined;
    try f.init();
    defer f.deinit();
    // Seed the entry /v1/messages leaves for the sample, so counting it would be a hit.
    {
        const parsed = try std.json.parseFromSlice(std.json.Value, a, count_tokens_sample, .{});
        defer parsed.deinit();
        var wire = WireMessages.init(a);
        defer wire.deinit();
        try readAnthropicConversation(&wire, null, parsed.value.object.get("messages").?.array.items, .{});
        const ids = try cachedFormatChat(a, std.testing.io, &f.lm, &f.tok, &f.chat_cfg, wire.messages.items, null, null, false, null, false);
        a.free(ids);
    }
    const cache = &f.lm.tokenize_cache.?;
    const Snap = struct { key: u64, last_used: u64 };
    var before: [4]Snap = undefined;
    const n = cache.entries.items.len;
    try std.testing.expectEqual(@as(usize, 1), n);
    for (cache.entries.items, before[0..n]) |e, *s| s.* = .{ .key = e.key, .last_used = e.last_used };
    const counter = cache.counter;

    _ = try f.count(count_tokens_sample);
    _ = try f.count(count_tokens_tools_body);

    try std.testing.expectEqual(n, cache.entries.items.len);
    try std.testing.expectEqual(counter, cache.counter);
    for (cache.entries.items, before[0..n]) |e, s| {
        try std.testing.expectEqual(s.key, e.key);
        try std.testing.expectEqual(s.last_used, e.last_used);
    }
}

test "count_tokens: a malformed body is an Anthropic invalid_request_error" {
    const t = std.testing;
    var f: CountTokensFixture = undefined;
    try f.init();
    defer f.deinit();
    for ([_][]const u8{ "{not json", "[]", "{\"model\":\"sushi\"}", "{\"messages\":\"hi\"}" }) |body| {
        const response = try f.post(body);
        defer t.allocator.free(response);
        try t.expect(std.mem.startsWith(u8, response, "HTTP/1.1 400 "));
        try t.expect(std.mem.startsWith(u8, responseBody(response), "{\"type\":\"error\",\"error\":{\"type\":\"invalid_request_error\""));
    }
}

test "count_tokens: a rerouted effort word counts as served and says so, as /v1/messages does" {
    const t = std.testing;
    var f: CountTokensFixture = undefined;
    try f.init();
    defer f.deinit();
    const body = "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"output_config\":{\"effort\":\"high\"}}";
    // qwen4_exp has no `high`: /v1/messages serves it as `xhigh`, which renders its own preamble.
    const want = try f.rendered(body, false, true, "xhigh");
    try t.expect(want != try f.rendered(body, false, true, null));
    const response = try f.post(body);
    defer t.allocator.free(response);
    try t.expect(std.mem.indexOf(u8, response, "\r\nX-Sushi-Effort-Notice: ") != null);
    const parsed = try std.json.parseFromSlice(std.json.Value, t.allocator, responseBody(response), .{});
    defer parsed.deinit();
    try t.expectEqual(want, parsed.value.object.get("input_tokens").?.integer);
    try t.expect(parsed.value.object.get("effort_notice").? == .string);
}

test "count_tokens: both routes render a body to the same prompt, schema, tools, system blocks and effort included" {
    const t = std.testing;
    var f: CountTokensFixture = undefined;
    try f.init();
    defer f.deinit();
    f.cfg.gen_enable_thinking = null;
    const bodies = [_][]const u8{
        count_tokens_sample,
        count_tokens_tools_body,
        count_tokens_thinking_body,
        "{\"system\":[{\"type\":\"text\",\"text\":\"Be brief.\",\"cache_control\":{\"type\":\"ephemeral\"}}],\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"hi\",\"cache_control\":{\"type\":\"ephemeral\"}}]}],\"output_config\":{\"effort\":\"high\"}}",
        "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"},{\"role\":\"assistant\",\"content\":\"Sure,\"}]}",
        "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"output_config\":{\"format\":{\"type\":\"json_schema\",\"schema\":{\"type\":\"object\"}}}}",
    };
    for (bodies) |body| {
        var sv: [2]std.posix.fd_t = undefined;
        try t.expect(std.c.socketpair(1, 1, 0, &sv) == 0);
        defer _ = std.c.close(sv[0]);
        defer _ = std.c.close(sv[1]);
        var conn: Conn = undefined;
        Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, t.io);
        const parsed = try std.json.parseFromSlice(std.json.Value, t.allocator, body, .{});
        defer parsed.deinit();
        const spelled = try request_parse.parseSpelled(t.allocator, body);
        defer spelled.deinit();
        var fault_buf: [256]u8 = undefined;
        const req = switch (request_fields.check(.messages, &fault_buf, parsed.value.object)) {
            .ok => |c| c,
            .fault => return error.RequestRefused,
        };
        var served: AnthropicPrompt = .{ .wire = WireMessages.init(t.allocator) };
        defer served.deinit();
        try t.expect(try renderAnthropicPrompt(t.allocator, &conn, &f.lm, req, spelled.value.object, .messages, &served));
        clearEffortNotice(&conn);
        var counted: AnthropicPrompt = .{ .wire = WireMessages.init(t.allocator) };
        defer counted.deinit();
        try t.expect(try renderAnthropicPrompt(t.allocator, &conn, &f.lm, req, spelled.value.object, .count_tokens, &counted));
        clearEffortNotice(&conn);
        try t.expect(served.ids.len > 0);
        try t.expectEqualSlices(u32, served.ids, counted.ids);
        try t.expectEqual(served.enable_thinking, counted.enable_thinking);
        try t.expectEqual(served.has_tools, counted.has_tools);
    }
}

test "a /v1/messages reply with a call inside a thought the prompt opened and never closed ships the call" {
    const a = std.testing.allocator;
    const tools =
        \\[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}]
    ;
    const generated = "I'll check.\n<tool_call>\n<function=get_weather>\n<parameter=city>\nTokyo\n</parameter>\n</function>\n</tool_call>";
    const tool_reply = (try reply_mod.toolReply(a, generated, tools, true, .{ .reading = .text, .dialect = .function_tag, .opens_think = true })).?;
    defer tool_reply.deinit(a);
    var content = std.ArrayList(u8).empty;
    defer content.deinit(a);
    var block_count: u32 = 0;
    try appendToolReplyBlocks(std.testing.io, a, &content, &block_count, tool_reply);
    const id_key = "{\"type\":\"tool_use\",\"id\":\"";
    try std.testing.expect(std.mem.startsWith(u8, content.items, id_key ++ "toolu_"));
    const id_end = std.mem.indexOfScalarPos(u8, content.items, id_key.len, '"').?;
    try std.testing.expectEqualStrings("\",\"name\":\"get_weather\",\"input\":{\"city\":\"Tokyo\"}}", content.items[id_end..]);
    // The thought carries the words and none of the markup.
    const split = think_tags.splitThinkBlock(.text, generated, true, true);
    try std.testing.expectEqualStrings("I'll check.", split.reasoning_content.?);
    try std.testing.expectEqualStrings("", split.content);
}

/// One conversation as each surface reads a body and its tools, the way its handler does, rendered.
fn renderSurface(a: std.mem.Allocator, cfg: *const chat_mod.ChatConfig, surface: enum { chat, messages, responses }, body: []const u8) ![]const u8 {
    const spelled = try request_parse.parseSpelled(a, body);
    defer spelled.deinit();
    const root = spelled.value.object;
    var wire = WireMessages.init(a);
    defer wire.deinit();
    switch (surface) {
        .chat => {
            var t = try server_mod.testWire(body, .openai);
            defer t.parsed.deinit();
            defer t.wire.deinit();
            const tools = try request_parse.chatToolsJson(a, root);
            defer if (tools) |x| a.free(x);
            return chat_mod.renderChatTemplate(a, t.wire.messages.items, cfg, tools, null, true, null, false);
        },
        .messages => {
            try readAnthropicConversation(&wire, root.get("system"), root.get("messages").?.array.items, .{});
            const tools: ?[]const u8 = if (root.get("tools")) |tv| try request_parse.buildOpenAIToolsJson(a, tv.array) else null;
            defer if (tools) |x| a.free(x);
            return chat_mod.renderChatTemplate(a, wire.messages.items, cfg, tools, null, true, null, false);
        },
        .responses => {
            var pi = try responses_mod.parseInput(a, root.get("input").?, null, null, null, .{});
            defer pi.deinit();
            const tools: ?[]const u8 = if (root.get("tools")) |tv| try responses_mod.buildToolsJson(a, tv.array) else null;
            defer if (tools) |x| a.free(x);
            return chat_mod.renderChatTemplate(a, pi.messages.items, cfg, tools, null, true, null, false);
        },
    }
}

test "one conversation renders the same prompt on chat, /v1/messages and /v1/responses" {
    const a = std.testing.allocator;
    const Case = struct { chat: []const u8, messages: []const u8, responses: []const u8 };
    const cases = [_]Case{
        // Text parts with an empty one between.
        .{
            .chat = \\{"messages":[{"role":"user","content":[{"type":"text","text":"a"},{"type":"text","text":""},{"type":"text","text":"b"}]}]}
            ,
            .messages = \\{"messages":[{"role":"user","content":[{"type":"text","text":"a"},{"type":"text","text":""},{"type":"text","text":"b"}]}]}
            ,
            .responses = \\{"input":[{"type":"message","role":"user","content":[{"type":"input_text","text":"a"},{"type":"input_text","text":""},{"type":"input_text","text":"b"}]}]}
            ,
        },
        // An assistant reply in two text parts.
        .{
            .chat = \\{"messages":[{"role":"user","content":"u"},{"role":"assistant","content":[{"type":"text","text":"one"},{"type":"text","text":"two"}]},{"role":"user","content":"v"}]}
            ,
            .messages = \\{"messages":[{"role":"user","content":"u"},{"role":"assistant","content":[{"type":"text","text":"one"},{"type":"text","text":"two"}]},{"role":"user","content":"v"}]}
            ,
            .responses = \\{"input":[{"role":"user","content":"u"},{"type":"message","role":"assistant","content":[{"type":"output_text","text":"one"},{"type":"output_text","text":"two"}]},{"role":"user","content":"v"}]}
            ,
        },
        // Call arguments whose numbers JSON spells several ways.
        .{
            .chat = \\{"messages":[{"role":"user","content":"u"},{"role":"assistant","content":"","tool_calls":[{"id":"c1","type":"function","function":{"name":"f","arguments":"{\"n\": 1.0, \"t\": 1e-7, \"z\": -0.0, \"e\": 1e22, \"p\": 2.50}"}}]},{"role":"tool","tool_call_id":"c1","content":"r"},{"role":"user","content":"v"}]}
            ,
            .messages = \\{"messages":[{"role":"user","content":"u"},{"role":"assistant","content":[{"type":"tool_use","id":"c1","name":"f","input":{"n": 1.0, "t": 1e-7, "z": -0.0, "e": 1e22, "p": 2.50}}]},{"role":"user","content":[{"type":"tool_result","tool_use_id":"c1","content":"r"}]},{"role":"user","content":"v"}]}
            ,
            .responses = \\{"input":[{"role":"user","content":"u"},{"type":"function_call","call_id":"c1","name":"f","arguments":"{\"n\": 1.0, \"t\": 1e-7, \"z\": -0.0, \"e\": 1e22, \"p\": 2.50}"},{"type":"function_call_output","call_id":"c1","output":"r"},{"role":"user","content":"v"}]}
            ,
        },
        // A tool schema with the same numbers.
        .{
            .chat = \\{"messages":[{"role":"user","content":"u"}],"tools":[{"type":"function","function":{"name":"f","description":"d","parameters":{"type":"object","properties":{"x":{"type":"number","minimum":0.0,"maximum":1e22,"multipleOf":1e-7}}}}}]}
            ,
            .messages = \\{"messages":[{"role":"user","content":"u"}],"tools":[{"name":"f","description":"d","input_schema":{"type":"object","properties":{"x":{"type":"number","minimum":0.0,"maximum":1e22,"multipleOf":1e-7}}}}]}
            ,
            .responses = \\{"input":[{"role":"user","content":"u"}],"tools":[{"type":"function","name":"f","description":"d","parameters":{"type":"object","properties":{"x":{"type":"number","minimum":0.0,"maximum":1e22,"multipleOf":1e-7}}}}]}
            ,
        },
        // An empty assistant turn between user turns, and an empty user turn last.
        .{
            .chat = \\{"messages":[{"role":"user","content":"u"},{"role":"assistant","content":""},{"role":"user","content":"v"},{"role":"assistant","content":"a"},{"role":"user","content":""}]}
            ,
            .messages = \\{"messages":[{"role":"user","content":"u"},{"role":"assistant","content":""},{"role":"user","content":"v"},{"role":"assistant","content":"a"},{"role":"user","content":""}]}
            ,
            .responses = \\{"input":[{"role":"user","content":"u"},{"type":"message","role":"assistant","content":[{"type":"output_text","text":""}]},{"role":"user","content":"v"},{"type":"message","role":"assistant","content":[{"type":"output_text","text":"a"}]},{"role":"user","content":""}]}
            ,
        },
        // Reasoning in two pieces.
        .{
            .chat = \\{"messages":[{"role":"user","content":"u"},{"role":"assistant","content":"a","reasoning_content":"r1\nr2"},{"role":"user","content":"v"}]}
            ,
            .messages = \\{"messages":[{"role":"user","content":"u"},{"role":"assistant","content":[{"type":"thinking","thinking":"r1","signature":""},{"type":"thinking","thinking":"r2","signature":""},{"type":"text","text":"a"}]},{"role":"user","content":"v"}]}
            ,
            .responses = \\{"input":[{"role":"user","content":"u"},{"type":"reasoning","summary":[{"type":"summary_text","text":"r1"},{"type":"summary_text","text":"r2"}]},{"type":"message","role":"assistant","content":[{"type":"output_text","text":"a"}]},{"role":"user","content":"v"}]}
            ,
        },
    };
    for ([_]bool{ false, true }) |glm| {
        var cfg = chat_mod.ChatConfig{
            .chat_template = if (glm) @embedFile("fixtures/glm53_chat_template.jinja") else @embedFile("fixtures/qwen38_flash_next_chat_template.jinja"),
            .bos_token = null,
            .eos_token = if (glm) "<|endoftext|>" else "<|im_end|>",
            .add_bos_token = false,
            .allocator = a,
        };
        try cfg.compile();
        defer cfg.dropCompiled();
        for (cases) |c| {
            const chat = try renderSurface(a, &cfg, .chat, c.chat);
            defer a.free(chat);
            const messages = try renderSurface(a, &cfg, .messages, c.messages);
            defer a.free(messages);
            const responses = try renderSurface(a, &cfg, .responses, c.responses);
            defer a.free(responses);
            try std.testing.expectEqualStrings(chat, messages);
            try std.testing.expectEqualStrings(chat, responses);
        }
    }
}

test "an Anthropic tools array with a non-object entry converts to a JSON array of the tools it holds" {
    const a = std.testing.allocator;
    const parsed = try request_parse.parseSpelled(a, "[\"web_search\",{\"name\":\"f\",\"input_schema\":{\"type\":\"object\"}},7]");
    defer parsed.deinit();
    const tools = try request_parse.buildOpenAIToolsJson(a, parsed.value.array);
    defer a.free(tools);
    try std.testing.expectEqualStrings("[{\"type\":\"function\",\"function\":{\"name\":\"f\",\"description\":\"\",\"parameters\":{\"type\":\"object\"}}}]", tools);
}

const write_file_tails = [_][]const u8{
    "\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=write_file>\n<parameter=path>\nb.md\n</parameter>\n<parameter=content>\ny\n</parameter>\n</function>\n</tool_call>",
    "</arg_value></tool_call><tool_call>write_file<arg_key>path</arg_key><arg_value>b.md</arg_value><arg_key>content</arg_key><arg_value>y</arg_value></tool_call></tool_calls:opensource>",
    "</arg_value:opensource></tool_call:opensource><tool_call:opensource>write_file<arg_key:opensource>path</arg_key:opensource><arg_value:opensource>b.md</arg_value:opensource><arg_key:opensource>content</arg_key:opensource><arg_value:opensource>y</arg_value:opensource></tool_call:opensource></tool_calls:opensource>",
};

const write_file_tools =
    \\[{"type":"function","function":{"name":"write_file","description":"Write a file","parameters":{"type":"object","properties":{"path":{"type":"string"},"content":{"type":"string"}},"required":["path","content"]}}}]
;

fn writeFileReplyStream() reply_stream.ReplyStream {
    return reply_stream.ReplyStream.init(.{
        .reading = .text,
        .prompt_opened_think = false,
        .has_tools = true,
        .tools_json = write_file_tools,
        .tool_progress_policy = .{ .id_prefix = "toolu" },
    });
}

test "tool stream: an Anthropic call that buffers for 23 s opens its tool_use block and sends an input_json_delta within every beat interval, never only a ping, in every dialect" {
    comptime std.debug.assert(write_file_tails.len == tool_progress.write_file_heads.len);
    for (tool_progress.write_file_heads, write_file_tails) |head, tail| {
        errdefer std.debug.print("head: {f}\n", .{std.zig.fmtString(head)});
        try anthropicCallBuffers(head, tail);
    }
}

fn anthropicCallBuffers(call_head: []const u8, tail_and_second: []const u8) !void {
    const a = std.testing.allocator;
    var wire: http_conn.TestWire = undefined;
    try wire.init();
    defer wire.deinit();
    var rs = writeFileReplyStream();
    defer rs.deinit(a);
    var sink = AnthropicSink{
        .allocator = a,
        .stream = &wire.conn,
        .rs = &rs,
    };

    // The preamble is a text block already open: the call is the next block.
    try sink.emitEvents(try rs.pushChunk(a, null, "Writing it.\n", false));
    try std.testing.expect(sink.text_block_open);

    var since: i64 = 0;
    var worst: i64 = 0;
    for (0..230) |i| {
        wire.advance(100);
        since += 100;
        try sink.emitEvents(try rs.pushChunk(a, null, if (i == 0) call_head else "- item\n", false));
        if (!wire.conn.keepaliveDue()) continue;
        worst = @max(worst, since);
        since = 0;
        const beat_evs = try rs.onKeepalive(a, std.testing.io, null);
        if (beat_evs.len > 0) {
            try sink.emitEvents(beat_evs);
        } else {
            try beatStreamKeepalive(&wire.conn, .anthropic_ping);
        }
    }
    var buf: [8192]u8 = undefined;
    const raw = wire.read(&buf);
    try std.testing.expect(worst <= Conn.STREAM_KEEPALIVE_MS);
    try std.testing.expect(std.mem.indexOf(u8, raw, "event: ping") == null);
    // The text block ends, then the call opens at the next index and is never closed before the end.
    const stop = std.mem.indexOf(u8, raw, "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":0}").?;
    const start = std.mem.indexOf(u8, raw, "\"index\":1,\"content_block\":{\"type\":\"tool_use\",\"id\":\"toolu_").?;
    try std.testing.expect(stop < start);
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, raw, "\"name\":\"write_file\""));
    try std.testing.expectEqual(@as(usize, 3), std.mem.count(u8, raw, "\"index\":1,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"\"}"));
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, raw, "\"type\":\"content_block_stop\""));
    try std.testing.expectEqual(@as(u32, 1), sink.tool_block);

    // The end completes that block with the whole input, and a second call is a block of its own.
    try sink.emitEvents(try rs.pushChunk(a, null, tail_and_second, false));
    try sink.emitEvents(try rs.drainTail(a, null));
    var gs = try rs.settleGated(a, null, null, "stop", null);
    defer gs.deinit(a);
    try sink.emitGatedSettlement(&gs);
    try closeAnthropicBlock(a, &wire.conn, &sink.block_index, &sink.text_block_open, &sink.thinking_block_open);

    const rest = wire.read(&buf);
    try std.testing.expectEqualStrings("tool_calls", gs.finish_reason);
    try std.testing.expect(rs.tool_stream.cut() == null);
    const calls = gs.settled.?.reply.?.calls;
    try std.testing.expectEqual(@as(usize, 2), calls.len);
    const esc_args0 = try jsonEscape(a, calls[0].arguments);
    defer a.free(esc_args0);
    const expected_frag = try std.fmt.allocPrint(a, "\"index\":1,\"delta\":{{\"type\":\"input_json_delta\",\"partial_json\":\"{s}\"}}", .{esc_args0[1 .. esc_args0.len - 1]});
    defer a.free(expected_frag);

    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, rest, "\"type\":\"tool_use\""));
    try std.testing.expect(std.mem.indexOf(u8, rest, expected_frag) != null);
    try std.testing.expect(std.mem.indexOf(u8, rest, "\"index\":2,\"content_block\":{\"type\":\"tool_use\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, rest, "\"index\":2,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"path\\\":\\\"b.md\\\",\\\"content\\\":\\\"y\\\"}\"}") != null);
    try std.testing.expectEqual(@as(usize, 2), std.mem.count(u8, rest, "\"type\":\"content_block_stop\""));
    try std.testing.expectEqual(@as(u32, 3), sink.block_index);
}

test "tool stream: AnthropicSink closes a cut tool_use block via endCutToolUse and keeps non-tool finish reason" {
    const a = std.testing.allocator;
    for (tool_progress.write_file_heads) |call_head| {
        errdefer std.debug.print("head: {f}\n", .{std.zig.fmtString(call_head)});
        var wire: http_conn.TestWire = undefined;
        try wire.init();
        defer wire.deinit();
        var rs = writeFileReplyStream();
        defer rs.deinit(a);
        var sink = AnthropicSink{ .allocator = a, .stream = &wire.conn, .rs = &rs };

        try sink.emitEvents(try rs.pushChunk(a, null, "Writing it.\n", false));
        try sink.emitEvents(try rs.pushChunk(a, null, call_head, false));
        try sink.emitEvents(try rs.pushChunk(a, null, "partial", false));
        wire.advance(Conn.STREAM_KEEPALIVE_MS);
        try sink.emitEvents(try rs.onKeepalive(a, std.testing.io, null));
        try std.testing.expectEqual(@as(u32, 1), sink.tool_block);

        try sink.emitEvents(try rs.drainTail(a, null));
        var gs = try rs.settleGated(a, null, null, "length", null);
        defer gs.deinit(a);
        try sink.emitGatedSettlement(&gs);
        try closeAnthropicBlock(a, &wire.conn, &sink.block_index, &sink.text_block_open, &sink.thinking_block_open);

        var buf: [8192]u8 = undefined;
        const raw = wire.read(&buf);
        try std.testing.expect(gs.settled.?.reply == null);
        try std.testing.expectEqualStrings("write_file", gs.settled.?.declined.?.name.?);
        try std.testing.expect(rs.tool_stream.detached);
        try std.testing.expectEqualStrings("write_file", rs.tool_stream.cut().?.name);
        try std.testing.expectEqualStrings("max_tokens", anthropicStopReason(gs.finish_reason, null));
        try std.testing.expect(std.mem.indexOf(u8, raw, "\"index\":1,\"content_block\":{\"type\":\"tool_use\",\"id\":\"toolu_") != null);
        try std.testing.expect(std.mem.indexOf(u8, raw, "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":1}") != null);
        try std.testing.expectEqual(@as(u32, 2), sink.block_index);
    }
}

test "tool stream: AnthropicSink emits post-settlement gs.events without block-index collisions" {
    const a = std.testing.allocator;
    // Branch 1: opened call stays kept-open (`!detached`) and `gs.events` (post-call thought) ships between calls[0] and calls[1].
    {
        var wire: http_conn.TestWire = undefined;
        try wire.init();
        defer wire.deinit();
        var rs = writeFileReplyStream();
        defer rs.deinit(a);
        var sink = AnthropicSink{ .allocator = a, .stream = &wire.conn, .rs = &rs };

        try sink.emitEvents(try rs.pushChunk(a, null, tool_progress.write_file_heads[0], false));
        wire.advance(Conn.STREAM_KEEPALIVE_MS);
        try sink.emitEvents(try rs.onKeepalive(a, std.testing.io, null));
        try sink.emitEvents(try rs.pushChunk(a, null, "x\n</parameter>\n</function>\n</tool_call>\n<think>verify</think>\n<tool_call>\n<function=write_file>\n<parameter=path>\nb.md\n</parameter>\n<parameter=content>\ny\n</parameter>\n</function>\n</tool_call>", false));
        try sink.emitEvents(try rs.drainTail(a, null));

        var gs = try rs.settleGated(a, null, null, "stop", null);
        defer gs.deinit(a);
        try std.testing.expect(rs.tool_stream.opened != null and !rs.tool_stream.detached);
        try std.testing.expect(gs.events.len > 0);
        try sink.emitGatedSettlement(&gs);
        try closeAnthropicBlock(a, &wire.conn, &sink.block_index, &sink.text_block_open, &sink.thinking_block_open);

        var buf: [8192]u8 = undefined;
        const raw = wire.read(&buf);
        const tool0_open = std.mem.indexOf(u8, raw, "\"index\":0,\"content_block\":{\"type\":\"tool_use\"").?;
        const tool0_args = std.mem.indexOf(u8, raw, "\"index\":0,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"path\\\":\\\"report.md\\\",\\\"content\\\":\\\"x\\\"}\"}").?;
        const tool0_stop = std.mem.indexOf(u8, raw, "{\"type\":\"content_block_stop\",\"index\":0}").?;
        const think_open = std.mem.indexOf(u8, raw, "\"index\":1,\"content_block\":{\"type\":\"thinking\"").?;
        const think_delta = std.mem.indexOf(u8, raw, "\"index\":1,\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"verify\"}").?;
        const think_stop = std.mem.indexOf(u8, raw, "{\"type\":\"content_block_stop\",\"index\":1}").?;
        const tool1_open = std.mem.indexOf(u8, raw, "\"index\":2,\"content_block\":{\"type\":\"tool_use\"").?;
        const tool1_stop = std.mem.indexOf(u8, raw, "{\"type\":\"content_block_stop\",\"index\":2}").?;
        try std.testing.expect(tool0_open < tool0_args and tool0_args < tool0_stop and tool0_stop < think_open and think_open < think_delta and think_delta < think_stop and think_stop < tool1_open and tool1_open < tool1_stop);
        try std.testing.expectEqual(@as(u32, 3), sink.block_index);
    }

    // Branch 2: `else` arm with `endCutToolUse` + post-settlement `gs.events` (repetition_loop drops tool reply after keepalive open).
    {
        var wire: http_conn.TestWire = undefined;
        try wire.init();
        defer wire.deinit();
        var rs = writeFileReplyStream();
        defer rs.deinit(a);
        var sink = AnthropicSink{ .allocator = a, .stream = &wire.conn, .rs = &rs };

        try sink.emitEvents(try rs.pushChunk(a, null, tool_progress.write_file_heads[0], false));
        wire.advance(Conn.STREAM_KEEPALIVE_MS);
        try sink.emitEvents(try rs.onKeepalive(a, std.testing.io, null));
        try sink.emitEvents(try rs.pushChunk(a, null, "x\n</parameter>\n</function>\n</tool_call>\n<think>verify</think>", false));
        try sink.emitEvents(try rs.drainTail(a, null));

        var gs = try rs.settleGated(a, null, null, "length", "repetition_loop");
        defer gs.deinit(a);
        try std.testing.expect(rs.tool_stream.opened != null and rs.tool_stream.detached);
        try std.testing.expect(gs.events.len > 0);
        try sink.emitGatedSettlement(&gs);
        try closeAnthropicBlock(a, &wire.conn, &sink.block_index, &sink.text_block_open, &sink.thinking_block_open);

        var buf: [8192]u8 = undefined;
        const raw = wire.read(&buf);
        const tool0_stop = std.mem.indexOf(u8, raw, "{\"type\":\"content_block_stop\",\"index\":0}").?;
        const think_open = std.mem.indexOf(u8, raw, "\"index\":1,\"content_block\":{\"type\":\"thinking\"").?;
        const think_delta = std.mem.indexOf(u8, raw, "\"index\":1,\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"verify\"}").?;
        const think_stop = std.mem.indexOf(u8, raw, "{\"type\":\"content_block_stop\",\"index\":1}").?;
        try std.testing.expect(tool0_stop < think_open and think_open < think_delta and think_delta < think_stop);
        try std.testing.expectEqual(@as(u32, 2), sink.block_index);
    }

    // Branch 3: `else` arm without prior tool_beat — buffered preamble (`gs.events`) flushes ahead of whole tool_use block.
    {
        var wire: http_conn.TestWire = undefined;
        try wire.init();
        defer wire.deinit();
        var rs = writeFileReplyStream();
        defer rs.deinit(a);
        var sink = AnthropicSink{ .allocator = a, .stream = &wire.conn, .rs = &rs };

        try sink.emitEvents(try rs.pushChunk(a, null, "Sure <tool_call>\n<function=write_file>\n<parameter=path>\nb.md\n</parameter>\n<parameter=content>\ny\n</parameter>\n</function>\n</tool_call>", false));
        try sink.emitEvents(try rs.drainTail(a, null));

        var gs = try rs.settleGated(a, null, null, "stop", null);
        defer gs.deinit(a);
        try std.testing.expect(rs.tool_stream.opened == null);
        try std.testing.expect(gs.events.len > 0);
        try sink.emitGatedSettlement(&gs);
        try closeAnthropicBlock(a, &wire.conn, &sink.block_index, &sink.text_block_open, &sink.thinking_block_open);

        var buf: [8192]u8 = undefined;
        const raw = wire.read(&buf);
        const text_open = std.mem.indexOf(u8, raw, "\"index\":0,\"content_block\":{\"type\":\"text\"").?;
        const text_delta = std.mem.indexOf(u8, raw, "\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"Sure\"}").?;
        const text_stop = std.mem.indexOf(u8, raw, "{\"type\":\"content_block_stop\",\"index\":0}").?;
        const tool_open = std.mem.indexOf(u8, raw, "\"index\":1,\"content_block\":{\"type\":\"tool_use\"").?;
        const tool_stop = std.mem.indexOf(u8, raw, "{\"type\":\"content_block_stop\",\"index\":1}").?;
        try std.testing.expect(text_open < text_delta and text_delta < text_stop and text_stop < tool_open and tool_open < tool_stop);
        try std.testing.expectEqual(@as(u32, 2), sink.block_index);
    }
}

test "anthropic SSE characterization: message_start, thinking, text, tool_use, message_delta, message_stop" {
    const a = std.testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    var tok = try byteTokenizerForTests(a, arena_state.allocator(), &.{ "<|im_end|>", "<think>", "</think>", "<tool_call>", "</tool_call>" });
    defer deinitTestTokenizer(&tok);
    const eos_id = tok.specialTokenId("<|im_end|>").?;
    const open_id = tok.specialTokenId("<think>").?;
    const close_id = tok.specialTokenId("</think>").?;
    const call_open_id = tok.specialTokenId("<tool_call>").?;
    const call_close_id = tok.specialTokenId("</tool_call>").?;

    var cfg = model_mod.ModelConfig{ .num_hidden_layers = 0 };
    var chat_cfg = chat_mod.ChatConfig{ .chat_template = "", .bos_token = null, .eos_token = "<|im_end|>", .add_bos_token = false, .allocator = a };
    var lm: LoadedModel = undefined;
    lm.id = "";
    lm.path = "";
    lm.config = &cfg;
    lm.tokenizer = &tok;
    lm.chat_config = &chat_cfg;
    lm.handle = null;
    lm.dflash = null;
    lm.drafter_block_size = 0;
    lm.mtp = null;
    lm.mtp_depth = 0;
    lm.prefix_cache = null;

    var sch = scheduler_mod.submitTestScheduler(a, 2);
    defer {
        sch.deinitCleanupQueueForTest();
        sch.pending.deinit(a);
        sch.prefilling.deinit(a);
        sch.decoding.deinit(a);
    }
    const prev_sch = server_state.global_scheduler;
    server_state.global_scheduler = &sch;
    defer server_state.global_scheduler = prev_sch;

    const call_json = "{\"name\":\"get_time\",\"arguments\":{}}";
    var seq = std.ArrayList(u32).empty;
    defer seq.deinit(a);
    try seq.appendSlice(a, &.{ open_id, 'r', close_id, 'h', 'i', '.', '\n', call_open_id });
    for (call_json) |b| try seq.append(a, b);
    try seq.append(a, call_close_id);

    const Driver = struct {
        sch: *scheduler_mod.Scheduler,
        tokens: []const u32,
        abort: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
        fn run(self: *@This()) void {
            self.sch.queue_mu.lockUncancelable(self.sch.io);
            while (self.sch.pending.items.len == 0) {
                if (self.abort.load(.acquire)) {
                    self.sch.queue_mu.unlock(self.sch.io);
                    return;
                }
                self.sch.queue_cond.waitUncancelable(self.sch.io, &self.sch.queue_mu);
            }
            const slot = self.sch.pending.items[0];
            self.sch.queue_mu.unlock(self.sch.io);
            slot.prompt_tokens = 15;
            slot.cached_tokens = 3;
            slot.completion_tokens = @intCast(self.tokens.len);
            for (self.tokens) |t| slot.pushToken(t);
            slot.markFinished("stop");
        }
        fn shutdown(self: *@This()) void {
            self.abort.store(true, .release);
            self.sch.queue_mu.lockUncancelable(self.sch.io);
            self.sch.queue_cond.broadcast(self.sch.io);
            self.sch.queue_mu.unlock(self.sch.io);
        }
    };

    const prompt = [_]u32{ 'a', 'b' };
    const eos = [_]u32{eos_id};
    const tools = "[{\"type\":\"function\",\"function\":{\"name\":\"get_time\",\"parameters\":{\"type\":\"object\"}}}]";
    const thought: generation_stream.ThoughtResume = .{
        .chat_config = &chat_cfg,
        .messages = &.{},
        .tools_json = tools,
        .tool_choice_instruction = null,
        .enable_thinking = true,
        .effort = null,
        .stops = &.{},
        .has_tools = true,
        .allow_parallel = true,
        .tool_choice = .auto,
    };
    var sv: [2]std.posix.fd_t = undefined;
    try std.testing.expect(std.c.socketpair(1, 1, 0, &sv) == 0);
    defer _ = std.c.close(sv[1]);
    var conn: Conn = undefined;
    Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, std.testing.io);
    var driver = Driver{ .sch = &sch, .tokens = seq.items };
    const t = try std.Thread.spawn(.{}, Driver.run, .{&driver});
    handleAnthropicStreaming(a, &conn, &lm, &tok, &prompt, 64, .{}, &eos, &.{}, "m", true, tools, true, true, -1, 15, false, false, false, null, &.{}, 0, .{}, null, 0, &thought, 201) catch |err| {
        driver.shutdown();
        _ = std.c.close(sv[0]);
        t.join();
        return err;
    };
    driver.shutdown();
    _ = std.c.close(sv[0]);
    t.join();

    var wire_buf = std.ArrayList(u8).empty;
    defer wire_buf.deinit(a);
    var tmp: [2048]u8 = undefined;
    while (true) {
        const n = std.c.read(sv[1], &tmp, tmp.len);
        if (n <= 0) break;
        try wire_buf.appendSlice(a, tmp[0..@intCast(n)]);
    }
    const raw = wire_buf.items;
    errdefer std.debug.print("anthropic wire:\n{s}\n", .{raw});

    try std.testing.expect(std.mem.startsWith(u8, raw, "HTTP/1.1 200 OK\r\n"));
    const ms = std.mem.indexOf(u8, raw, "event: message_start\n").?;
    const ping = std.mem.indexOf(u8, raw, "event: ping\n").?;
    const th_start = std.mem.indexOf(u8, raw, "\"index\":0,\"content_block\":{\"type\":\"thinking\"").?;
    const th_delta = std.mem.indexOf(u8, raw, "\"thinking\":\"r\"").?;
    const txt_start = std.mem.indexOf(u8, raw, "\"index\":1,\"content_block\":{\"type\":\"text\"").?;
    const txt_delta = std.mem.indexOf(u8, raw, "\"text\":\"h\"").?;
    const tool_start = std.mem.indexOf(u8, raw, "\"index\":2,\"content_block\":{\"type\":\"tool_use\"").?;
    const tool_input = std.mem.indexOf(u8, raw, "\"partial_json\":\"{}\"").?;
    const md = std.mem.indexOf(u8, raw, "event: message_delta\n").?;
    const stop_evt = std.mem.indexOf(u8, raw, "event: message_stop\n").?;
    try std.testing.expect(ms < ping and ping < th_start and th_start < th_delta and th_delta < txt_start and txt_start < txt_delta and txt_delta < tool_start and tool_start < tool_input and tool_input < md and md < stop_evt);

    var thinking_out = std.ArrayList(u8).empty;
    defer thinking_out.deinit(a);
    var text_out = std.ArrayList(u8).empty;
    defer text_out.deinit(a);
    var lines = std.mem.splitScalar(u8, raw, '\n');
    while (lines.next()) |line| {
        if (!std.mem.startsWith(u8, line, "data: {")) continue;
        const p = try std.json.parseFromSlice(std.json.Value, a, line["data: ".len..], .{});
        defer p.deinit();
        const obj = p.value.object;
        if (obj.get("delta")) |dv| if (dv == .object) {
            if (dv.object.get("thinking")) |tv| if (tv == .string) try thinking_out.appendSlice(a, tv.string);
            if (dv.object.get("text")) |xv| if (xv == .string) try text_out.appendSlice(a, xv.string);
        };
    }
    try std.testing.expectEqualStrings("r", thinking_out.items);
    try std.testing.expectEqualStrings("hi.", text_out.items);
    try std.testing.expect(std.mem.indexOf(u8, raw, "\"name\":\"get_time\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, raw, "\"stop_reason\":\"tool_use\"") != null);
}

test "anthropic stream flushes unstreamed preamble before tool_use blocks (Bug #1)" {
    const a = std.testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    var tok = try byteTokenizerForTests(a, arena_state.allocator(), &.{ "<|im_end|>", "sure<tool_call>" });
    defer deinitTestTokenizer(&tok);
    const eos_id = tok.specialTokenId("<|im_end|>").?;
    const sure_call_id = tok.specialTokenId("sure<tool_call>").?;

    var cfg = model_mod.ModelConfig{ .num_hidden_layers = 0 };
    var chat_cfg = chat_mod.ChatConfig{ .chat_template = "", .bos_token = null, .eos_token = "<|im_end|>", .add_bos_token = false, .allocator = a };
    var lm: LoadedModel = undefined;
    lm.id = "";
    lm.path = "";
    lm.config = &cfg;
    lm.tokenizer = &tok;
    lm.chat_config = &chat_cfg;
    lm.handle = null;
    lm.dflash = null;
    lm.drafter_block_size = 0;
    lm.mtp = null;
    lm.mtp_depth = 0;
    lm.prefix_cache = null;

    var sch = scheduler_mod.submitTestScheduler(a, 2);
    defer {
        sch.deinitCleanupQueueForTest();
        sch.pending.deinit(a);
        sch.prefilling.deinit(a);
        sch.decoding.deinit(a);
    }
    const prev_sch = server_state.global_scheduler;
    server_state.global_scheduler = &sch;
    defer server_state.global_scheduler = prev_sch;

    const Driver = struct {
        sch: *scheduler_mod.Scheduler,
        tokens: []const u32,
        abort: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
        fn run(self: *@This()) void {
            self.sch.queue_mu.lockUncancelable(self.sch.io);
            while (self.sch.pending.items.len == 0) {
                if (self.abort.load(.acquire)) {
                    self.sch.queue_mu.unlock(self.sch.io);
                    return;
                }
                self.sch.queue_cond.waitUncancelable(self.sch.io, &self.sch.queue_mu);
            }
            const slot = self.sch.pending.items[0];
            self.sch.queue_mu.unlock(self.sch.io);
            slot.prompt_tokens = 8;
            slot.cached_tokens = 0;
            slot.completion_tokens = @intCast(self.tokens.len);
            for (self.tokens) |t| slot.pushToken(t);
            slot.markFinished("stop");
        }
        fn shutdown(self: *@This()) void {
            self.abort.store(true, .release);
            self.sch.queue_mu.lockUncancelable(self.sch.io);
            self.sch.queue_cond.broadcast(self.sch.io);
            self.sch.queue_mu.unlock(self.sch.io);
        }
    };

    const tools = "[{\"type\":\"function\",\"function\":{\"name\":\"get_time\",\"parameters\":{\"type\":\"object\"}}}]";
    const call_tail = "{\"name\":\"get_time\",\"arguments\":{}}</tool_call>";
    var seq = std.ArrayList(u32).empty;
    defer seq.deinit(a);
    try seq.appendSlice(a, &.{ 'O', 'k', ' ', sure_call_id });
    for (call_tail) |b| try seq.append(a, b);

    const prompt = [_]u32{ 'h', 'i' };
    const eos = [_]u32{eos_id};
    const thought: generation_stream.ThoughtResume = .{
        .chat_config = &chat_cfg,
        .messages = &.{},
        .tools_json = tools,
        .tool_choice_instruction = null,
        .enable_thinking = false,
        .effort = null,
        .stops = &.{},
        .has_tools = true,
        .allow_parallel = true,
        .tool_choice = .auto,
    };

    var sv: [2]std.posix.fd_t = undefined;
    try std.testing.expect(std.c.socketpair(1, 1, 0, &sv) == 0);
    defer _ = std.c.close(sv[1]);
    var conn: Conn = undefined;
    Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, std.testing.io);
    var driver = Driver{ .sch = &sch, .tokens = seq.items };
    const t = try std.Thread.spawn(.{}, Driver.run, .{&driver});
    handleAnthropicStreaming(a, &conn, &lm, &tok, &prompt, 64, .{}, &eos, &.{}, "m", true, tools, true, false, -1, 8, false, false, false, null, &.{}, 0, .{}, null, 0, &thought, 202) catch |err| {
        driver.shutdown();
        _ = std.c.close(sv[0]);
        t.join();
        return err;
    };
    driver.shutdown();
    _ = std.c.close(sv[0]);
    t.join();

    var wire_buf = std.ArrayList(u8).empty;
    defer wire_buf.deinit(a);
    var tmp: [2048]u8 = undefined;
    while (true) {
        const n = std.c.read(sv[1], &tmp, tmp.len);
        if (n <= 0) break;
        try wire_buf.appendSlice(a, tmp[0..@intCast(n)]);
    }
    const raw = wire_buf.items;
    errdefer std.debug.print("anthropic bug1 wire:\n{s}\n", .{raw});

    var text_out = std.ArrayList(u8).empty;
    defer text_out.deinit(a);
    var text_deltas: usize = 0;
    var lines = std.mem.splitScalar(u8, raw, '\n');
    while (lines.next()) |line| {
        if (!std.mem.startsWith(u8, line, "data: {")) continue;
        const p = try std.json.parseFromSlice(std.json.Value, a, line["data: ".len..], .{});
        defer p.deinit();
        if (p.value.object.get("delta")) |dv| if (dv == .object) {
            if (dv.object.get("text")) |xv| if (xv == .string) {
                try text_out.appendSlice(a, xv.string);
                text_deltas += 1;
            };
        };
    }
    try std.testing.expectEqualStrings("Ok sure", text_out.items);
    try std.testing.expect(text_deltas > 1);
    const text_pos = std.mem.indexOf(u8, raw, "\"text\":\" sure\"").?;
    const tool_pos = std.mem.indexOf(u8, raw, "\"type\":\"tool_use\"").?;
    try std.testing.expect(text_pos < tool_pos);
    try std.testing.expect(std.mem.indexOf(u8, raw, "\"stop_reason\":\"tool_use\"") != null);
}

fn collectAnthropicSseDeltas(a: std.mem.Allocator, raw: []const u8) !struct { thinking: []u8, text: []u8, text_deltas: usize } {
    var thinking = std.ArrayList(u8).empty;
    errdefer thinking.deinit(a);
    var text = std.ArrayList(u8).empty;
    errdefer text.deinit(a);
    var text_deltas: usize = 0;
    var lines = std.mem.splitScalar(u8, raw, '\n');
    while (lines.next()) |line| {
        if (!std.mem.startsWith(u8, line, "data: {")) continue;
        const p = try std.json.parseFromSlice(std.json.Value, a, line["data: ".len..], .{});
        defer p.deinit();
        if (p.value.object.get("delta")) |dv| if (dv == .object) {
            if (dv.object.get("thinking")) |tv| if (tv == .string) try thinking.appendSlice(a, tv.string);
            if (dv.object.get("text")) |xv| if (xv == .string) {
                try text.appendSlice(a, xv.string);
                text_deltas += 1;
            };
        };
    }
    return .{
        .thinking = try thinking.toOwnedSlice(a),
        .text = try text.toOwnedSlice(a),
        .text_deltas = text_deltas,
    };
}

test "anthropic stream arms may_continue and single-counts metrics across continued thought (Bug #2)" {
    const a = std.testing.allocator;
    const metrics_mod = @import("metrics.zig");
    const slot_outcome = @import("slot_outcome.zig");
    const trunk_mod = @import("trunk.zig");

    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    var tok = try byteTokenizerForTests(a, arena_state.allocator(), &.{ "<|im_end|>", "<think>", "</think>" });
    defer deinitTestTokenizer(&tok);
    const eos_id = tok.specialTokenId("<|im_end|>").?;
    const open_id = tok.specialTokenId("<think>").?;
    const close_id = tok.specialTokenId("</think>").?;

    const tpl = "{% for m in messages %}{{ m.role }}:{% if m.reasoning_content %}<think>{{ m.reasoning_content }}</think>{% endif %}{{ m.content }}{% endfor %}";
    var chat_cfg = chat_mod.ChatConfig{ .chat_template = tpl, .bos_token = null, .eos_token = "<|im_end|>", .add_bos_token = false, .allocator = a };
    try chat_cfg.compile();
    defer chat_cfg.dropCompiled();

    var cfg = model_mod.ModelConfig{ .num_hidden_layers = 0 };
    var lm: LoadedModel = undefined;
    lm.id = "test-model";
    lm.path = "";
    lm.config = &cfg;
    lm.tokenizer = &tok;
    lm.chat_config = &chat_cfg;
    lm.handle = null;
    lm.dflash = null;
    lm.drafter_block_size = 0;
    lm.mtp = null;
    lm.mtp_depth = 0;
    lm.prefix_cache = null;
    lm.tokenize_cache = null;

    var sch = scheduler_mod.submitTestScheduler(a, 4);
    var m = metrics_mod.Metrics.init();
    sch.metrics = &m;
    defer {
        sch.deinitCleanupQueueForTest();
        sch.pending.deinit(a);
        sch.prefilling.deinit(a);
        sch.decoding.deinit(a);
    }
    const prev_sch = server_state.global_scheduler;
    server_state.global_scheduler = &sch;
    defer server_state.global_scheduler = prev_sch;

    const saved_cont = server_state.continueAfterThought();
    server_state.setContinueAfterThought(true);
    defer server_state.setContinueAfterThought(saved_cont);

    const user: chat_mod.Message = .{ .role = "user", .content = "hi" };
    const head_prompt = try tok.encode(a, "user:hi");
    defer a.free(head_prompt);
    const eos = [_]u32{eos_id};
    const thought: generation_stream.ThoughtResume = .{
        .chat_config = &chat_cfg,
        .messages = &.{user},
        .tools_json = null,
        .tool_choice_instruction = null,
        .enable_thinking = true,
        .effort = null,
        .stops = &.{},
        .has_tools = false,
        .allow_parallel = false,
        .tool_choice = .auto,
    };

    var xfm: trunk_mod.Trunk = undefined;
    xfm.spec = .{};
    var gen1: generate_mod.Generator = undefined;
    gen1.xfm = &xfm;
    gen1.prompt_ids_owned = &.{};
    gen1.generated_ids = .empty;
    gen1.drafter_on = false;
    gen1.mtp = null;
    gen1.dflash = null;
    gen1.mtp_attempted = 0;
    gen1.mtp_lookup_rounds = 0;
    gen1.dflash_attempted = 0;
    gen1.eos_token_ids = &eos;
    gen1.stop_token = eos_id;
    gen1.pending = null;

    var first_slot_ref: ?*scheduler_mod.Slot = null;
    defer if (first_slot_ref) |s| {
        s.legacy_gen = null;
    };

    const Driver = struct {
        sch: *scheduler_mod.Scheduler,
        gen1: *generate_mod.Generator,
        first_ref: *?*scheduler_mod.Slot,
        think_tokens: []const u32,
        saw_may_continue: bool = false,
        abort: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
        fn run(self: *@This()) void {
            self.sch.queue_mu.lockUncancelable(self.sch.io);
            while (self.sch.pending.items.len == 0) {
                if (self.abort.load(.acquire)) {
                    self.sch.queue_mu.unlock(self.sch.io);
                    return;
                }
                self.sch.queue_cond.waitUncancelable(self.sch.io, &self.sch.queue_mu);
            }
            const first = self.sch.pending.items[0];
            self.sch.queue_mu.unlock(self.sch.io);
            self.first_ref.* = first;
            self.saw_may_continue = first.may_continue;
            self.gen1.ctx = first.ctx;
            self.gen1.ctx.arch_ctx = .{};
            first.legacy_gen = self.gen1.*;
            first.prompt_tokens = 10;
            first.cached_tokens = 0;
            first.completion_tokens = @intCast(self.think_tokens.len);
            for (self.think_tokens) |t| first.pushToken(t);
            slot_outcome.finishSlot(self.sch, first, "stop");

            self.sch.queue_mu.lockUncancelable(self.sch.io);
            var second: ?*scheduler_mod.Slot = null;
            while (second == null) {
                if (self.abort.load(.acquire)) {
                    self.sch.queue_mu.unlock(self.sch.io);
                    return;
                }
                for (self.sch.pending.items) |s| if (s != first) {
                    second = s;
                    break;
                };
                if (second == null) self.sch.queue_cond.waitUncancelable(self.sch.io, &self.sch.queue_mu);
            }
            self.sch.queue_mu.unlock(self.sch.io);
            second.?.prompt_tokens = 15;
            second.?.cached_tokens = 10;
            second.?.completion_tokens = 2;
            for ("42") |ch| second.?.pushToken(ch);
            slot_outcome.finishSlot(self.sch, second.?, "stop");
        }
        fn shutdown(self: *@This()) void {
            self.abort.store(true, .release);
            self.sch.queue_mu.lockUncancelable(self.sch.io);
            self.sch.queue_cond.broadcast(self.sch.io);
            self.sch.queue_mu.unlock(self.sch.io);
        }
    };

    var sv: [2]std.posix.fd_t = undefined;
    try std.testing.expect(std.c.socketpair(1, 1, 0, &sv) == 0);
    defer _ = std.c.close(sv[1]);
    var conn: Conn = undefined;
    Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, std.testing.io);
    const think_seq = [_]u32{ open_id, 'h', 'm', 'm', close_id };
    var driver = Driver{ .sch = &sch, .gen1 = &gen1, .first_ref = &first_slot_ref, .think_tokens = &think_seq };
    const th = try std.Thread.spawn(.{}, Driver.run, .{&driver});
    handleAnthropicStreaming(a, &conn, &lm, &tok, head_prompt, 64, .{}, &eos, &.{}, "m", false, null, false, true, -1, @intCast(head_prompt.len), false, false, false, null, &.{}, 0, .{}, null, 0, &thought, 203) catch |err| {
        driver.shutdown();
        _ = std.c.close(sv[0]);
        th.join();
        return err;
    };
    driver.shutdown();
    _ = std.c.close(sv[0]);
    th.join();

    var wire_buf = std.ArrayList(u8).empty;
    defer wire_buf.deinit(a);
    var tmp: [2048]u8 = undefined;
    while (true) {
        const n = std.c.read(sv[1], &tmp, tmp.len);
        if (n <= 0) break;
        try wire_buf.appendSlice(a, tmp[0..@intCast(n)]);
    }
    const raw = wire_buf.items;
    errdefer std.debug.print("anthropic bug2 wire:\n{s}\n", .{raw});

    try std.testing.expect(driver.saw_may_continue);
    try std.testing.expectEqual(@as(u64, 1), m.requests_success_total.load());
    try std.testing.expectEqual(@as(u64, 7), m.generation_tokens_total.load());
    const deltas = try collectAnthropicSseDeltas(a, raw);
    defer a.free(deltas.thinking);
    defer a.free(deltas.text);
    try std.testing.expectEqualStrings("hmm", deltas.thinking);
    try std.testing.expectEqualStrings("42", deltas.text);
    try std.testing.expect(std.mem.indexOf(u8, raw, "\"stop_details\":{\"type\":\"continued_after_thought\"") != null);

    // Non-continued turn with may_continue=true holds at finishSlot and settles once via finalize.
    const NoContDriver = struct {
        sch: *scheduler_mod.Scheduler,
        gen2: *generate_mod.Generator,
        second_ref: *?*scheduler_mod.Slot,
        tokens: []const u32,
        saw_may_continue: bool = false,
        abort: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
        fn run(self: *@This()) void {
            self.sch.queue_mu.lockUncancelable(self.sch.io);
            while (self.sch.pending.items.len == 0) {
                if (self.abort.load(.acquire)) {
                    self.sch.queue_mu.unlock(self.sch.io);
                    return;
                }
                self.sch.queue_cond.waitUncancelable(self.sch.io, &self.sch.queue_mu);
            }
            const slot = self.sch.pending.items[0];
            self.sch.queue_mu.unlock(self.sch.io);
            self.second_ref.* = slot;
            self.saw_may_continue = slot.may_continue;
            self.gen2.ctx = slot.ctx;
            self.gen2.ctx.arch_ctx = .{};
            slot.legacy_gen = self.gen2.*;
            slot.prompt_tokens = 10;
            slot.cached_tokens = 0;
            slot.completion_tokens = @intCast(self.tokens.len);
            for (self.tokens) |t| slot.pushToken(t);
            slot_outcome.finishSlot(self.sch, slot, "stop");
        }
        fn shutdown(self: *@This()) void {
            self.abort.store(true, .release);
            self.sch.queue_mu.lockUncancelable(self.sch.io);
            self.sch.queue_cond.broadcast(self.sch.io);
            self.sch.queue_mu.unlock(self.sch.io);
        }
    };

    var gen2 = gen1;
    var second_slot_ref: ?*scheduler_mod.Slot = null;
    defer if (second_slot_ref) |s| {
        s.legacy_gen = null;
    };
    const normal_seq = [_]u32{ open_id, 'h', 'm', 'm', close_id, 'o', 'k' };
    var sv2: [2]std.posix.fd_t = undefined;
    try std.testing.expect(std.c.socketpair(1, 1, 0, &sv2) == 0);
    defer _ = std.c.close(sv2[1]);
    var conn2: Conn = undefined;
    Conn.init(&conn2, .{ .socket = .{ .handle = sv2[0], .address = undefined } }, std.testing.io);
    var drv2 = NoContDriver{ .sch = &sch, .gen2 = &gen2, .second_ref = &second_slot_ref, .tokens = &normal_seq };
    const th2 = try std.Thread.spawn(.{}, NoContDriver.run, .{&drv2});
    handleAnthropicStreaming(a, &conn2, &lm, &tok, head_prompt, 64, .{}, &eos, &.{}, "m", false, null, false, true, -1, @intCast(head_prompt.len), false, false, false, null, &.{}, 0, .{}, null, 0, &thought, 204) catch |err| {
        drv2.shutdown();
        _ = std.c.close(sv2[0]);
        th2.join();
        return err;
    };
    drv2.shutdown();
    _ = std.c.close(sv2[0]);
    th2.join();

    var buf2: [4096]u8 = undefined;
    const raw2 = readAllFromPair(sv2[1], &buf2);
    try std.testing.expect(drv2.saw_may_continue);
    try std.testing.expectEqual(@as(u64, 2), m.requests_success_total.load());
    try std.testing.expectEqual(@as(u64, 14), m.generation_tokens_total.load());
    const deltas2 = try collectAnthropicSseDeltas(a, raw2);
    defer a.free(deltas2.thinking);
    defer a.free(deltas2.text);
    try std.testing.expectEqualStrings("hmm", deltas2.thinking);
    try std.testing.expectEqualStrings("ok", deltas2.text);
}

test "anthropic stream emits zero empty thinking blocks on pre-delta budget exhaustion (Bug #4)" {
    const a = std.testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    var tok = try byteTokenizerForTests(a, arena_state.allocator(), &.{ "<|im_end|>", "<think>", "</think>" });
    defer deinitTestTokenizer(&tok);
    const eos_id = tok.specialTokenId("<|im_end|>").?;
    const open_id = tok.specialTokenId("<think>").?;
    const close_id = tok.specialTokenId("</think>").?;

    var cfg = model_mod.ModelConfig{ .num_hidden_layers = 0 };
    var chat_cfg = chat_mod.ChatConfig{ .chat_template = "", .bos_token = null, .eos_token = "<|im_end|>", .add_bos_token = false, .allocator = a };
    var lm: LoadedModel = undefined;
    lm.id = "";
    lm.path = "";
    lm.config = &cfg;
    lm.tokenizer = &tok;
    lm.chat_config = &chat_cfg;
    lm.handle = null;
    lm.dflash = null;
    lm.drafter_block_size = 0;
    lm.mtp = null;
    lm.mtp_depth = 0;
    lm.prefix_cache = null;

    var sch = scheduler_mod.submitTestScheduler(a, 2);
    defer {
        sch.deinitCleanupQueueForTest();
        sch.pending.deinit(a);
        sch.prefilling.deinit(a);
        sch.decoding.deinit(a);
    }
    const prev_sch = server_state.global_scheduler;
    server_state.global_scheduler = &sch;
    defer server_state.global_scheduler = prev_sch;

    const Driver = struct {
        sch: *scheduler_mod.Scheduler,
        tokens: []const u32,
        abort: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
        fn run(self: *@This()) void {
            self.sch.queue_mu.lockUncancelable(self.sch.io);
            while (self.sch.pending.items.len == 0) {
                if (self.abort.load(.acquire)) {
                    self.sch.queue_mu.unlock(self.sch.io);
                    return;
                }
                self.sch.queue_cond.waitUncancelable(self.sch.io, &self.sch.queue_mu);
            }
            const slot = self.sch.pending.items[0];
            self.sch.queue_mu.unlock(self.sch.io);
            slot.prompt_tokens = 8;
            slot.cached_tokens = 0;
            slot.completion_tokens = @intCast(self.tokens.len);
            for (self.tokens) |t| slot.pushToken(t);
            slot.markFinished("stop");
        }
        fn shutdown(self: *@This()) void {
            self.abort.store(true, .release);
            self.sch.queue_mu.lockUncancelable(self.sch.io);
            self.sch.queue_cond.broadcast(self.sch.io);
            self.sch.queue_mu.unlock(self.sch.io);
        }
    };

    const prompt = [_]u32{ 'h', 'i' };
    const eos = [_]u32{eos_id};
    const tools = "[{\"type\":\"function\",\"function\":{\"name\":\"get_time\",\"parameters\":{\"type\":\"object\"}}}]";
    const Case = struct { has_tools: bool, budget: i32, seq: []const u32 };
    const cases = [_]Case{
        .{ .has_tools = false, .budget = 0, .seq = &.{ open_id, 'a', 'b', close_id, 'o', 'k' } },
        .{ .has_tools = false, .budget = 1, .seq = &.{ open_id, ' ', 'a', close_id, 'o', 'k' } },
        .{ .has_tools = true, .budget = 0, .seq = &.{ open_id, 'a', 'b', close_id, 'o', 'k' } },
    };
    for (cases, 0..) |c, idx| {
        const thought: generation_stream.ThoughtResume = .{
            .chat_config = &chat_cfg,
            .messages = &.{},
            .tools_json = if (c.has_tools) tools else null,
            .tool_choice_instruction = null,
            .enable_thinking = true,
            .effort = null,
            .stops = &.{},
            .has_tools = c.has_tools,
            .allow_parallel = true,
            .tool_choice = .auto,
        };
        var sv: [2]std.posix.fd_t = undefined;
        try std.testing.expect(std.c.socketpair(1, 1, 0, &sv) == 0);
        defer _ = std.c.close(sv[1]);
        var conn: Conn = undefined;
        Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, std.testing.io);
        var driver = Driver{ .sch = &sch, .tokens = c.seq };
        const th = try std.Thread.spawn(.{}, Driver.run, .{&driver});
        handleAnthropicStreaming(a, &conn, &lm, &tok, &prompt, 64, .{}, &eos, &.{}, "m", c.has_tools, if (c.has_tools) tools else null, true, true, c.budget, 8, false, false, false, null, &.{}, 0, .{}, null, 0, &thought, @intCast(204 + idx)) catch |err| {
            driver.shutdown();
            _ = std.c.close(sv[0]);
            th.join();
            return err;
        };
        driver.shutdown();
        _ = std.c.close(sv[0]);
        th.join();

        var wire_buf = std.ArrayList(u8).empty;
        defer wire_buf.deinit(a);
        var tmp: [2048]u8 = undefined;
        while (true) {
            const n = std.c.read(sv[1], &tmp, tmp.len);
            if (n <= 0) break;
            try wire_buf.appendSlice(a, tmp[0..@intCast(n)]);
        }
        const raw = wire_buf.items;
        errdefer std.debug.print("anthropic bug4 case {d} wire:\n{s}\n", .{ idx, raw });

        try std.testing.expect(std.mem.indexOf(u8, raw, "\"type\":\"thinking\"") == null);
        try std.testing.expect(std.mem.indexOf(u8, raw, "\"signature_delta\"") == null);
        try std.testing.expect(std.mem.indexOf(u8, raw, "\"index\":0,\"content_block\":{\"type\":\"text\"") != null);
        const deltas = try collectAnthropicSseDeltas(a, raw);
        defer a.free(deltas.thinking);
        defer a.free(deltas.text);
        try std.testing.expectEqualStrings("", deltas.thinking);
        try std.testing.expectEqualStrings("ok", deltas.text);
    }
}

test "anthropic non-stream emits zero empty thinking blocks on budget=0" {
    const a = std.testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    var tok = try byteTokenizerForTests(a, arena_state.allocator(), &.{ "<|im_end|>", "<think>", "</think>" });
    defer deinitTestTokenizer(&tok);
    const eos_id = tok.specialTokenId("<|im_end|>").?;
    const open_id = tok.specialTokenId("<think>").?;
    const close_id = tok.specialTokenId("</think>").?;

    var cfg = model_mod.ModelConfig{ .num_hidden_layers = 0 };
    var chat_cfg = chat_mod.ChatConfig{ .chat_template = "", .bos_token = null, .eos_token = "<|im_end|>", .add_bos_token = false, .allocator = a };
    var lm: LoadedModel = undefined;
    lm.id = "";
    lm.path = "";
    lm.config = &cfg;
    lm.tokenizer = &tok;
    lm.chat_config = &chat_cfg;
    lm.handle = null;
    lm.dflash = null;
    lm.drafter_block_size = 0;
    lm.mtp = null;
    lm.mtp_depth = 0;
    lm.prefix_cache = null;

    var sch = scheduler_mod.submitTestScheduler(a, 2);
    defer {
        sch.deinitCleanupQueueForTest();
        sch.pending.deinit(a);
        sch.prefilling.deinit(a);
        sch.decoding.deinit(a);
    }
    const prev_sch = server_state.global_scheduler;
    server_state.global_scheduler = &sch;
    defer server_state.global_scheduler = prev_sch;

    const Driver = struct {
        sch: *scheduler_mod.Scheduler,
        tokens: []const u32,
        abort: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
        fn run(self: *@This()) void {
            self.sch.queue_mu.lockUncancelable(self.sch.io);
            while (self.sch.pending.items.len == 0) {
                if (self.abort.load(.acquire)) {
                    self.sch.queue_mu.unlock(self.sch.io);
                    return;
                }
                self.sch.queue_cond.waitUncancelable(self.sch.io, &self.sch.queue_mu);
            }
            const slot = self.sch.pending.items[0];
            self.sch.queue_mu.unlock(self.sch.io);
            slot.prompt_tokens = 8;
            slot.cached_tokens = 0;
            slot.completion_tokens = @intCast(self.tokens.len);
            for (self.tokens) |t| slot.pushToken(t);
            slot.markFinished("stop");
        }
        fn shutdown(self: *@This()) void {
            self.abort.store(true, .release);
            self.sch.queue_mu.lockUncancelable(self.sch.io);
            self.sch.queue_cond.broadcast(self.sch.io);
            self.sch.queue_mu.unlock(self.sch.io);
        }
    };

    const prompt = [_]u32{ 'h', 'i' };
    const eos = [_]u32{eos_id};
    const thought: generation_stream.ThoughtResume = .{
        .chat_config = &chat_cfg,
        .messages = &.{},
        .tools_json = null,
        .tool_choice_instruction = null,
        .enable_thinking = true,
        .effort = null,
        .stops = &.{},
        .has_tools = false,
        .allow_parallel = true,
        .tool_choice = .auto,
    };

    for ([_][]const u32{
        &.{ open_id, 'a', 'b', close_id, 'o', 'k' },
        &.{ open_id, 'a', 'b', close_id },
    }, 0..) |seq, idx| {
        var sv: [2]std.posix.fd_t = undefined;
        try std.testing.expect(std.c.socketpair(1, 1, 0, &sv) == 0);
        defer _ = std.c.close(sv[1]);
        var conn: Conn = undefined;
        Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, std.testing.io);
        var driver = Driver{ .sch = &sch, .tokens = seq };
        const th = try std.Thread.spawn(.{}, Driver.run, .{&driver});
        handleAnthropicNonStreaming(a, &conn, &lm, &tok, &prompt, 64, .{}, &eos, &.{}, "m", false, null, true, true, 0, false, false, false, null, &.{}, 0, .{}, null, 0, &thought, @intCast(300 + idx)) catch |err| {
            driver.shutdown();
            _ = std.c.close(sv[0]);
            th.join();
            return err;
        };
        driver.shutdown();
        _ = std.c.close(sv[0]);
        th.join();

        var wire_buf = std.ArrayList(u8).empty;
        defer wire_buf.deinit(a);
        var tmp: [2048]u8 = undefined;
        while (true) {
            const n = std.c.read(sv[1], &tmp, tmp.len);
            if (n <= 0) break;
            try wire_buf.appendSlice(a, tmp[0..@intCast(n)]);
        }
        const raw = wire_buf.items;
        const body_start = (std.mem.indexOf(u8, raw, "\r\n\r\n") orelse return error.MissingHttpHeaders) + 4;
        const parsed = try std.json.parseFromSlice(std.json.Value, a, raw[body_start..], .{});
        defer parsed.deinit();
        const content = parsed.value.object.get("content").?.array.items;
        try std.testing.expectEqual(@as(usize, 1), content.len);
        try std.testing.expectEqualStrings("text", content[0].object.get("type").?.string);
        try std.testing.expectEqualStrings(if (idx == 0) "ok" else "", content[0].object.get("text").?.string);
    }
}
