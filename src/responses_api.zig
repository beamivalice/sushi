const std = @import("std");
const json_text = @import("json_text.zig");
const request_parse = @import("request_parse.zig");
const request_fields = @import("request_fields.zig");
const http = @import("http.zig");
const tokenizer_mod = @import("tokenizer.zig");
const generate_mod = @import("generate.zig");
const chat_mod = @import("chat.zig");
const think_tags = @import("think_tags.zig");
const tool_calls_mod = @import("tool_calls.zig");
const tool_schema = @import("tool_schema.zig");
const stop_seq_mod = @import("stop_sequences.zig");
const rp_mod = @import("reasoning_protocol.zig");
const expert_stream_mod = @import("expert_stream.zig");
const model_mod = @import("model.zig");
const effort_mod = @import("effort.zig");
const log = @import("log.zig");
const responses_mod = @import("responses.zig");
const prefix_cache_mod = @import("prefix_cache.zig");
const scheduler_mod = @import("scheduler.zig");
const slot_admission = @import("slot_admission.zig");
const model_registry_mod = @import("model_registry.zig");
const model_settings = @import("model_settings.zig");
const LoadedModel = model_registry_mod.LoadedModel;
const generation_stream = @import("generation_stream.zig");
const sendGenerationError = generation_stream.sendGenerationError;
const nonStreamingViaScheduler = generation_stream.nonStreamingViaScheduler;
const StreamingTokenStream = generation_stream.StreamingTokenStream;
const requestSpecModes = generation_stream.requestSpecModes;
const noteMtpRefused = generation_stream.noteMtpRefused;
const pickStreamMode = generation_stream.pickStreamMode;
const contextOverflowMessage = generation_stream.contextOverflowMessage;
const formatTimingsObject = generation_stream.formatTimingsObject;
const sendStreamIdle = generation_stream.sendStreamIdle;
const beatStreamKeepalive = generation_stream.beatStreamKeepalive;
const http_conn = @import("http_conn.zig");
const Conn = http_conn.Conn;
const sendSseHeaders = http_conn.sendSseHeaders;
const request_media = @import("request_media.zig");
const responsesMediaRefusal = request_media.responsesMediaRefusal;
const decodeImageUrlInto = request_media.decodeImageUrlInto;
const PreparedMedia = request_media.PreparedMedia;
const prepareRequestMedia = request_media.prepareRequestMedia;
const visionPreprocFromConfig = request_media.visionPreprocFromConfig;
const request_policy = @import("request_policy.zig");
const servedModelId = request_policy.servedModelId;
const filledMaxTokens = request_policy.filledMaxTokens;
const resolveRequestMaxTokens = request_policy.resolveRequestMaxTokens;
const effortWordOnly = request_policy.effortWordOnly;
const reasoningEffortFromWord = request_policy.reasoningEffortFromWord;
const EffortNotice = request_policy.EffortNotice;
const effortModelName = request_policy.effortModelName;
const clearEffortNotice = request_policy.clearEffortNotice;
const holdEffortNotice = request_policy.holdEffortNotice;
const withEffortNoticeJson = request_policy.withEffortNoticeJson;
const effortRefusalFor = request_policy.effortRefusalFor;
const checkThinkingSupport = request_policy.checkThinkingSupport;
const schemaMasksThinking = request_policy.schemaMasksThinking;
const io_util = @import("io_util.zig");
const prefill_plan = @import("prefill_plan.zig");
const sampler = @import("sampler.zig");
const nowSecs = io_util.nowSecs;
const Stopwatch = io_util.Stopwatch;
const testing = std.testing;
const server_mod = @import("server.zig");
const reply_mod = @import("reply.zig");
const tool_progress = @import("tool_progress.zig");
const server_state = @import("server_state.zig");
const anthropic = @import("anthropic.zig");
const SSE_ALLOW_HEADERS_DEFAULT = http.SSE_ALLOW_HEADERS_DEFAULT;
const TOOL_CHOICE_UNDECLARED = server_mod.TOOL_CHOICE_UNDECLARED;
const admitMtpForCtx = server_mod.admitMtpForCtx;
const armCallForce = server_mod.armCallForce;
const armThinkBound = server_mod.armThinkBound;
const cachedFormatChat = server_mod.cachedFormatChat;
const checkAttentionMemory = server_mod.checkAttentionMemory;
const countRejected = http.countRejected;
const defaultEnableMtpForStreaming = server_mod.defaultEnableMtpForStreaming;
const forceMtpFor = server_mod.forceMtpFor;
const getEffectiveContextLength = server_mod.getEffectiveContextLength;
const contextKvHold = server_mod.contextKvHold;
const getTimeoutNs = server_mod.getTimeoutNs;
const jsonEscape = http.jsonEscape;
const logHttpSseData = http.logHttpSseData;
const nativeMeasuredMoeHead = server_mod.nativeMeasuredMoeHead;
const parseKvQuantOverride = request_parse.parseKvQuantOverride;
const promptOpensThink = server_mod.promptOpensThink;
const renderConfigFor = server_mod.renderConfigFor;
const renderQwenForResponsesTest = server_mod.renderQwenForResponsesTest;
const requestBillsMtpHead = server_mod.requestBillsMtpHead;
const requestCacheKey = request_parse.requestCacheKey;
const resolveReasoningProtocol = server_mod.resolveReasoningProtocol;
const rowMaskedDrafter = server_mod.rowMaskedDrafter;
const sendAnthropicEvent = anthropic.sendAnthropicEvent;
const sendErrorResponse = http.sendErrorResponse;
const sendResponse = http.sendResponse;
const shouldParseToolCalls = reply_mod.shouldParseToolCalls;

/// In-memory store for OpenAI Responses API state (`store: true` requests).
/// Bounded LRU; lost on restart. `serve` makes it before the first connection and drops it after the last.
var global_response_store: ?responses_mod.ResponseStore = null;
const RESPONSE_STORE_CAP: usize = 256;
const DEFAULT_STRUCTURED_OUTPUT_MAX_TOKENS: u32 = 2048;

pub fn initGlobalResponseStore(io: std.Io, gpa: std.mem.Allocator) void {
    std.debug.assert(global_response_store == null);
    global_response_store = responses_mod.ResponseStore.init(io, gpa, RESPONSE_STORE_CAP);
}

pub fn responseStore() *responses_mod.ResponseStore {
    return &global_response_store.?;
}

pub fn deinitGlobalResponseStore() void {
    if (global_response_store) |*store| {
        store.deinit();
        global_response_store = null;
    }
}

/// What a caller of `handleResponses` resolved for it. The WebSocket loop keeps a `store:false` chain on its
/// connection, never in the shared store.
pub const ResponsesTurn = struct {
    /// The history `previous_response_id` names, held by the caller until the call returns; null looks it up.
    prev_history: ?[]const chat_mod.Message = null,
    /// A finished response that would be stored goes here, the caller's to own, instead of into the store.
    kept: ?*?*responses_mod.StoredResponse = null,
};

fn responsesStoresFinish(finish_reason: []const u8, requested: bool) bool {
    if (std.mem.eql(u8, finish_reason, "client_disconnect")) return false;
    return requested;
}

fn emitConstrainedResponses(a: std.mem.Allocator, stream: *Conn, seq: *u64, reasoning_id: *?[]u8, reasoning_index: *u32, reasoning_started: *bool, message_id: *?[]u8, message_index: *u32, message_started: *bool, d: *rp_mod.Delivery) !void {
    if (d.reasoning.items.len > 0) {
        if (!reasoning_started.*) {
            reasoning_id.* = try responses_mod.makeId(stream.io, a, "rs");
            reasoning_index.* = 0;
            try emitResponsesReasoningStart(a, stream, seq, reasoning_index.*, reasoning_id.*.?);
            reasoning_started.* = true;
        }
        try emitResponsesReasoningDelta(a, stream, seq, reasoning_index.*, reasoning_id.*.?, d.reasoning.items);
    }
    if (d.content.items.len > 0) {
        if (!message_started.*) {
            message_id.* = try responses_mod.makeId(stream.io, a, "msg");
            message_index.* = if (reasoning_started.*) 1 else 0;
            try emitResponsesMessageStart(a, stream, seq, message_index.*, message_id.*.?);
            message_started.* = true;
        }
        try emitResponsesMessageDelta(a, stream, seq, message_index.*, message_id.*.?, d.content.items);
    }
}

pub fn splitConstrainedResponse(reading: think_tags.Reading, allocator: std.mem.Allocator, routed: *?rp_mod.Delivery, sampling: sampler.SamplingParams, text: []const u8, payload_byte: ?usize, keep_markup: bool, opened: bool) !think_tags.ThinkSplit {
    if (sampling.constraint) |c| {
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

/// Wrap a Responses-API streaming event payload with `sequence_number` (which
/// the OpenAI Responses streaming schema requires on every event), then send.
/// The `payload` is expected to be a JSON object string ending in `}`.
pub fn sendResponsesEvent(
    allocator: std.mem.Allocator,
    stream: *Conn,
    seq: *u64,
    event_name: []const u8,
    payload: []const u8,
) !void {
    if (payload.len < 2 or payload[0] != '{' or payload[payload.len - 1] != '}') {
        // Malformed payload — fall back to raw send (defensive; should not happen).
        try sendAnthropicEvent(stream, event_name, payload);
        return;
    }
    var num_buf: [32]u8 = undefined;
    const num_str = try std.fmt.bufPrint(&num_buf, "{d}", .{seq.*});
    seq.* += 1;
    // Detect whether the object has any existing fields (decides leading comma).
    var has_fields = false;
    for (payload[1 .. payload.len - 1]) |c| {
        if (!std.ascii.isWhitespace(c)) {
            has_fields = true;
            break;
        }
    }
    var buf = std.ArrayList(u8).empty;
    defer buf.deinit(allocator);
    try buf.appendSlice(allocator, payload[0 .. payload.len - 1]);
    if (has_fields) try buf.append(allocator, ',');
    try buf.appendSlice(allocator, "\"sequence_number\":");
    try buf.appendSlice(allocator, num_str);
    try buf.append(allocator, '}');
    try sendAnthropicEvent(stream, event_name, buf.items);
}

// ─── /v1/responses (OpenAI Responses API) ────────────────────────────────

pub fn handleResponsesGet(allocator: std.mem.Allocator, stream: *Conn, id: []const u8) !void {
    const store = responseStore();
    if (store.acquire(id)) |sr| {
        defer store.release(sr);
        try sendResponse(stream, "200 OK", "application/json", sr.body_json);
    } else {
        try sendErrorResponse(allocator, stream, "404 Not Found", "not_found", "Response not found", 404);
    }
}

pub fn handleResponsesDelete(allocator: std.mem.Allocator, stream: *Conn, id: []const u8) !void {
    if (responseStore().delete(id)) {
        const esc_id = try jsonEscape(allocator, id);
        defer allocator.free(esc_id);
        const body = try std.fmt.allocPrint(allocator,
            \\{{"id":{s},"object":"response","deleted":true}}
        , .{esc_id});
        defer allocator.free(body);
        try sendResponse(stream, "200 OK", "application/json", body);
    } else {
        try sendErrorResponse(allocator, stream, "404 Not Found", "not_found", "Response not found", 404);
    }
}

fn responsesToolExists(tools_val: ?std.json.Value, name: []const u8) bool {
    return request_parse.findResponsesFunction(tools_val, name) != null;
}

/// The namespace a call to `name` is made in, null for a top-level function.
fn responsesCallNamespace(tools_val: ?std.json.Value, name: []const u8) ?[]const u8 {
    return (request_parse.findResponsesFunction(tools_val, name) orelse return null).namespace;
}

fn buildResponsesJsonInstruction(allocator: std.mem.Allocator, schema_val: ?std.json.Value, tools_active: bool) ![]const u8 {
    var instruction_buf = std.ArrayList(u8).empty;
    defer instruction_buf.deinit(allocator);

    if (tools_active) {
        try instruction_buf.appendSlice(allocator, "If you answer without calling a function, respond with valid JSON only. Do not include markdown or explanation outside the JSON. If a function call is needed, call the function instead; this JSON format applies only to final assistant messages. ");
    } else {
        try instruction_buf.appendSlice(allocator, "Respond with valid JSON only. No other text, no markdown, no explanation. ");
    }

    if (schema_val) |sv| {
        var out: std.Io.Writer.Allocating = .init(allocator);
        defer out.deinit();
        var jws: std.json.Stringify = .{ .writer = &out.writer, .options = .{} };
        sv.jsonStringify(&jws) catch {};
        try instruction_buf.appendSlice(allocator, "Your response MUST conform to this JSON schema:\n");
        try instruction_buf.appendSlice(allocator, out.written());
    }

    return try allocator.dupe(u8, instruction_buf.items);
}

fn shouldInjectResponsesJsonInstruction(wants_json: bool, tools_active: bool, tool_choice_instruction: ?[]const u8) bool {
    if (!wants_json) return false;
    if (!tools_active) return true;

    // Required/forced tool calls must keep the prompt focused on tool syntax.
    // Structured-output instructions apply after the tool result is supplied.
    return tool_choice_instruction == null;
}

/// The text of the message item, or null when the reply has none: beside a call it is the text before the call,
/// and a call that survives the two drops of the output loop (an undeclared name, non-object arguments) is one.
fn responsesMessageText(reading: think_tags.Reading, opens_think: bool, allocator: std.mem.Allocator, tools_val: ?std.json.Value, calls: ?[]const tool_schema.ParsedToolCall, text: []const u8, content: []const u8) ?[]const u8 {
    for (calls orelse return content) |tc| {
        if (!responsesToolExists(tools_val, tc.name) or !isJsonObjectString(allocator, tc.arguments)) continue;
        const preamble = reply_mod.preambleOf(.{ .reading = reading, .dialect = null, .opens_think = opens_think }, text, content, calls.?);
        return if (preamble.len > 0) preamble else null;
    }
    return content;
}

/// The messages a prompt renders: `conversation` with the JSON instruction in its leading system turn (one is added when
/// it has none). The conversation, which a `previous_response_id` chain stores, keeps no instruction. The caller frees
/// the copy; the joined system text goes to `allocs`.
fn withJsonInstruction(allocator: std.mem.Allocator, conversation: []const chat_mod.Message, instruction: []const u8, allocs: *std.ArrayList([]const u8)) ![]chat_mod.Message {
    const leads = conversation.len > 0 and std.mem.eql(u8, conversation[0].role, "system");
    const out = try allocator.alloc(chat_mod.Message, conversation.len + @intFromBool(!leads));
    errdefer allocator.free(out);
    if (leads) {
        @memcpy(out, conversation);
        const combined = try std.fmt.allocPrint(allocator, "{s}\n\n{s}", .{ conversation[0].content, instruction });
        allocs.append(allocator, combined) catch |e| {
            allocator.free(combined);
            return e;
        };
        out[0].content = combined;
    } else {
        out[0] = .{ .role = "system", .content = instruction };
        @memcpy(out[1..], conversation);
    }
    return out;
}

fn isJsonObjectString(allocator: std.mem.Allocator, text: []const u8) bool {
    const parsed = std.json.parseFromSlice(std.json.Value, allocator, text, .{}) catch return false;
    defer parsed.deinit();
    return parsed.value == .object;
}

/// Compact a conversation into a single opaque, round-trippable item.
///
/// The OpenAI Responses spec treats `encrypted_content` as provider-defined.
/// We synthesize a base64-encoded JSON envelope of the resolved messages so
/// the returned `compaction` item can be fed back into `response.create` as
/// an `input` item — exercising the full round-trip without an LLM call.
pub fn handleResponsesCompact(
    allocator: std.mem.Allocator,
    stream: *Conn,
    body: []const u8,
) !void {
    const parsed = std.json.parseFromSlice(std.json.Value, allocator, body, .{}) catch {
        log.warn("POST /v1/responses/compact -> 400 (invalid JSON)\n", .{});
        try sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "Invalid JSON in request body", 400);
        return;
    };
    defer parsed.deinit();
    if (parsed.value != .object) {
        try sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "Request body must be a JSON object", 400);
        return;
    }
    const root = parsed.value.object;

    var fault_buf: [384]u8 = undefined;
    const req = switch (request_fields.check(.compact, &fault_buf, root)) {
        .fault => |reason| {
            log.warn("POST /v1/responses/compact -> 400 ({s})\n", .{reason});
            try sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", reason, 400);
            return;
        },
        .ok => |c| c,
    };

    // ── model (required) ──
    const model_id: []const u8 = req.text("model") orelse "";
    if (model_id.len == 0) {
        try sendErrorResponse(allocator, stream, "422 Unprocessable Entity", "invalid_request_error", "model is required", 422);
        return;
    }

    // ── input (required) ──
    const input_val = root.get("input") orelse {
        try sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "'input' is a required field", 400);
        return;
    };

    // ── instructions (optional) ──
    const instructions: ?[]const u8 = req.text("instructions");

    // ── previous_response_id (optional) ──
    const prev_id: ?[]const u8 = req.text("previous_response_id");

    var prev_messages: ?[]const chat_mod.Message = null;
    var prev_held: ?*responses_mod.StoredResponse = null;
    defer if (prev_held) |sr| responseStore().release(sr);
    if (prev_id) |pid| {
        prev_held = responseStore().acquire(pid) orelse {
            try sendErrorResponse(allocator, stream, "404 Not Found", "not_found", "previous_response_id not found", 404);
            return;
        };
        prev_messages = prev_held.?.history;
    }

    // ── parse → resolved message history ──
    // Compaction drops images, so none is decoded.
    var pi = responses_mod.parseInput(allocator, input_val, instructions, prev_messages, null, .{}) catch |err| {
        log.warn("POST /v1/responses/compact -> 400 (input parse: {s})\n", .{@errorName(err)});
        try sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "Failed to parse input", 400);
        return;
    };
    defer pi.deinit();

    // ── synthesize the opaque blob ──
    const blob = try responses_mod.encodeCompactionBlob(allocator, pi.messages.items);
    defer allocator.free(blob);

    // ── mint ids ──
    const resp_id = try responses_mod.makeId(stream.io, allocator, "comp");
    defer allocator.free(resp_id);
    const item_id = try responses_mod.makeId(stream.io, allocator, "cmp");
    defer allocator.free(item_id);

    const esc_resp_id = try jsonEscape(allocator, resp_id);
    defer allocator.free(esc_resp_id);
    const esc_item_id = try jsonEscape(allocator, item_id);
    defer allocator.free(esc_item_id);
    const esc_blob = try jsonEscape(allocator, blob);
    defer allocator.free(esc_blob);

    const created_ts = nowSecs(stream.io);

    const out = try std.fmt.allocPrint(allocator,
        \\{{"id":{s},"object":"response.compaction","created_at":{d},"output":[{{"type":"compaction","id":{s},"encrypted_content":{s}}}],"usage":{{"input_tokens":0,"output_tokens":0,"total_tokens":0,"input_tokens_details":{{"cached_tokens":0}},"output_tokens_details":{{"reasoning_tokens":0}}}}}}
    , .{ esc_resp_id, created_ts, esc_item_id, esc_blob });
    defer allocator.free(out);

    log.info("POST /v1/responses/compact ({d} msgs -> {d}b blob)\n", .{ pi.messages.items.len, blob.len });
    try sendResponse(stream, "200 OK", "application/json", out);
}

/// Route entry for `/v1/responses`: gives the handler an error arm (it was the one generative
/// surface with no `catch` on its path) and owns the SSE sequence counter the terminal `error`
/// event must carry.
pub fn handleResponses(
    allocator: std.mem.Allocator,
    stream: *Conn,
    body: []const u8,
    lm: *LoadedModel,
    turn: ResponsesTurn,
) !void {
    var seq_num: u64 = 0;
    handleResponsesInner(allocator, stream, body, lm, turn, &seq_num) catch |err| {
        // The WS transport keeps its error: it has its own terminal frame and cleanup.
        if (stream.ws_mode != null) return err;
        log.err("  -> responses error: {s}\n", .{@errorName(err)});
        sendGenerationError(allocator, stream, err, .{ .responses = &seq_num }) catch {};
    };
}

fn handleResponsesInner(
    allocator: std.mem.Allocator,
    stream: *Conn,
    body: []const u8,
    lm: *LoadedModel,
    turn: ResponsesTurn,
    /// Owned by `handleResponses` so its error arm can number the terminal `error` event.
    seq_num: *u64,
) !void {
    // No `lm.handle` needed here.
    const tok = lm.tokenizer.?;
    const chat_config = lm.chat_config.?;
    const config = lm.config.?;
    const parsed = std.json.parseFromSlice(std.json.Value, allocator, body, .{}) catch {
        log.warn("POST /v1/responses -> 400 (invalid JSON)\n", .{});
        try sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "Invalid JSON in request body", 400);
        return;
    };
    defer parsed.deinit();
    if (parsed.value != .object) {
        log.warn("POST /v1/responses -> 400 (body is not a JSON object)\n", .{});
        try sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "Request body must be a JSON object", 400);
        return;
    }
    const root = parsed.value.object;
    // The input and the tools are read with numbers as spelled (`request_parse.parseSpelled`).
    const spelled = try request_parse.parseSpelled(allocator, body);
    defer spelled.deinit();

    var fault_buf: [384]u8 = undefined;
    const req = switch (request_fields.check(.responses, &fault_buf, root)) {
        .fault => |reason| {
            log.warn("POST /v1/responses -> 400 ({s})\n", .{reason});
            try sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", reason, 400);
            return;
        },
        .ok => |c| c,
    };

    // ── input (required) ──
    const input_val = spelled.value.object.get("input") orelse {
        try sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "'input' is a required field", 400);
        return;
    };

    // ── instructions ──
    const instructions: ?[]const u8 = req.text("instructions");

    // ── previous_response_id ──
    const prev_id: ?[]const u8 = req.text("previous_response_id");

    // ── store (default true) ──
    const should_store = req.flag("store") orelse true;
    // A WebSocket `store:false` turn comes forced to store and is kept on its connection (`turn.kept`).
    const store_echo = should_store and turn.kept == null;

    // ── streaming ──
    const is_stream = req.flag("stream") orelse false;

    // ── text.format (or chat-style response_format alias) ──
    var text_format = responses_mod.parseTextFormat(root.get("text"));
    if (text_format.schema_value == null and !std.mem.eql(u8, text_format.kind, "json_schema") and !std.mem.eql(u8, text_format.kind, "json_object")) {
        // Fall back to top-level `response_format` (some clients reuse their
        // chat-completions adapter for /v1/responses).
        const alias = responses_mod.parseResponseFormatAlias(root.get("response_format"));
        if (alias.schema_value != null or std.mem.eql(u8, alias.kind, "json_schema") or std.mem.eql(u8, alias.kind, "json_object")) {
            text_format = alias;
            log.debug("[responses] using top-level response_format as text.format alias\n", .{});
        }
    }
    if (std.mem.eql(u8, text_format.kind, "json_schema") and (text_format.schema_value == null or text_format.schema_value.? != .object)) {
        try sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "text.format.schema must be a JSON object when format.type is json_schema (use {\"type\":\"json_object\"} for unconstrained JSON)", 400);
        return;
    }
    const wants_json = std.mem.eql(u8, text_format.kind, "json_schema") or std.mem.eql(u8, text_format.kind, "json_object");
    // Belt + braces, mirroring the chat-completions path: bare `json_object`
    // carries no schema, so without a synthesized permissive one there is no
    // grammar constraint at all and prompt-ignoring models (Gemma 3 wraps the
    // object in a ```json fence — caught live by llmprobe
    // structured-json-mode-valid, 2026-06-10) emit invalid JSON.
    var json_object_schema_holder: ?std.json.Parsed(std.json.Value) = null;
    defer if (json_object_schema_holder) |*p| p.deinit();
    if (text_format.schema_value == null and std.mem.eql(u8, text_format.kind, "json_object")) {
        json_object_schema_holder = std.json.parseFromSlice(std.json.Value, allocator, "{\"type\":\"object\",\"additionalProperties\":true}", .{}) catch null;
    }
    const grammar_schema_val: ?std.json.Value = if (json_object_schema_holder) |*p|
        p.value
    else
        text_format.schema_value;
    const has_current_tool_output = responses_mod.inputContainsFunctionCallOutput(input_val);

    // ── sampling params ──
    // Track whether the user explicitly supplied max_output_tokens so we can
    // echo `null` (vs. our internal default) in the response envelope.
    const req_max_output_tokens: ?u32 = blk: {
        const r = resolveRequestMaxTokens(req.requestedMaxTokens(), 0);
        break :blk if (r > 0) r else null;
    };
    const max_tokens: u32 = req_max_output_tokens orelse
        (if (wants_json) DEFAULT_STRUCTURED_OUTPUT_MAX_TOKENS else filledMaxTokens(config));
    const temperature = request_policy.samplingTemperature(config, req.number("temperature"));
    const top_p = request_policy.samplingTopP(config, req.number("top_p"));
    const top_k = request_policy.samplingTopK(config, req.topK());
    const frequency_penalty = req.additivePenalty("frequency_penalty");
    const repeat_penalty = req.repeatPenalty();
    const presence_penalty = req.additivePenalty("presence_penalty");

    // ── echo fields (parsed but not consumed by generation; round-tripped
    // back into the response envelope to satisfy the OpenAI Responses schema) ──
    const max_tool_calls_echo: ?u32 = if (req.whole("max_tool_calls")) |n| @intCast(n) else null;
    const truncation_echo: []const u8 = req.truncation();
    const parallel_tool_calls_echo = req.flag("parallel_tool_calls") orelse true;
    const background_echo = req.flag("background") orelse false;
    // Honest rejection: there is no queue/poll machinery behind `background`.
    // Accepting it and running synchronously returns status "completed" on a
    // request the caller expects to come back "queued" — a silent lie strict
    // clients flag. The WS transport already rejects it at body-build time.
    if (background_echo) {
        try sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "background mode is not supported; remove \"background\": true and run the request synchronously", 400);
        return;
    }
    const service_tier_echo: []const u8 = req.text("service_tier") orelse "default";
    const safety_identifier_echo: ?[]const u8 = req.text("safety_identifier");
    const prompt_cache_key_echo: ?[]const u8 = req.text("prompt_cache_key");
    const seed: ?u64 = req.seed();

    // ── stop sequences ──
    var stop_sequences = std.ArrayList([]const u8).empty;
    defer stop_sequences.deinit(allocator);
    try req.stops(allocator, &stop_sequences);

    // ── reasoning ──
    // Budget precedence as on chat: reasoning_budget_tokens > the effort word's cap.
    var reasoning_cfg = responses_mod.parseReasoning(root.get("reasoning"));
    const effort_named = reasoning_cfg.effort != null;
    const effort_snap = effort_mod.snapshot();
    if (request_policy.nonWordEffort(root, .responses)) |v| return request_policy.sendEffortValueRefusal(allocator, stream, lm, v, &effort_snap, false);
    reasoning_cfg.effort = request_policy.responsesEffortWord(root, reasoning_cfg, config, &effort_snap);
    var effort_notice: ?EffortNotice = null;
    defer if (effort_notice) |n| n.deinit(allocator);
    defer clearEffortNotice(stream);
    var word_cfg: ?request_policy.ReasoningEffort = null;
    if (reasoning_cfg.effort) |word| {
        const served_arms = effort_mod.servedArmsIn(&effort_snap, config.model_type);
        const cfg = reasoningEffortFromWord(word, effortWordOnly(allocator, lm, tok), if (served_arms) |*a| a.slice() else null) catch {
            const msg = try effortRefusalFor(allocator, lm, word, &effort_snap);
            defer allocator.free(msg);
            try sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", msg, 400);
            return;
        };
        reasoning_cfg.effort = cfg.effort;
        effort_notice = try holdEffortNotice(allocator, stream, effortModelName(lm), cfg);
        word_cfg = cfg;
    }
    const thinking = request_policy.responsesThinking(req, reasoning_cfg.enable, word_cfg, effort_named, config, &effort_snap);
    var enable_thinking = thinking.enable;
    const reasoning_budget: i32 = thinking.budget;
    const template_effort = thinking.template;

    // ── tools ──
    var tools_json: ?[]const u8 = null;
    var tools_json_owned = false;
    defer if (tools_json_owned) {
        if (tools_json) |tj| allocator.free(tj);
    };
    var has_tools = request_parse.toolsDeclared(root);

    const tool_choice = tool_calls_mod.parseToolChoice(root.get("tool_choice"));
    const tool_choice_instruction = try tool_choice.instruction(allocator);
    defer if (tool_choice_instruction) |ins| allocator.free(ins);
    if (tool_choice == .none) has_tools = false;

    if (has_tools) {
        if (spelled.value.object.get("tools")) |tools_val| if (tools_val == .array) {
            const reshaped = try responses_mod.buildToolsJson(allocator, tools_val.array);
            tools_json = reshaped;
            tools_json_owned = true;
            if (reshaped.len <= 2) has_tools = false; // "[]" — no function tools
        };
    }
    if (has_tools and tool_calls_mod.toolChoiceNamesUndeclared(allocator, tool_choice, tools_json)) {
        log.warn("POST /v1/responses -> 400 (tool_choice names an undeclared function)\n", .{});
        try sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", TOOL_CHOICE_UNDECLARED, 400);
        return;
    }

    // Once tool outputs are supplied for a structured-output request, this turn
    // must produce the final JSON answer. Keeping tools available lets local
    // models reinterpret schema fields as fake tool calls and loop forever.
    const final_answer_mode = wants_json and has_current_tool_output;
    const active_has_tools = has_tools and !final_answer_mode;
    const active_tools_json: ?[]const u8 = if (active_has_tools) tools_json else null;
    const active_tool_choice_instruction: ?[]const u8 = if (active_has_tools) tool_choice_instruction else null;
    if (!try checkThinkingSupport(allocator, stream, lm, &effort_snap, enable_thinking, false)) return;
    if (final_answer_mode and has_tools) {
        log.info("[responses] final-answer mode - tools disabled after function_call_output\n", .{});
    }
    if (std.mem.eql(u8, text_format.kind, "json_schema")) if (text_format.holder) |holder| {
        if (request_parse.strictSchemaFault(allocator, .{ .obj = holder, .path = "text.format" }, active_has_tools)) |why| {
            defer allocator.free(why);
            log.warn("POST /v1/responses -> 400 (strict schema not enforceable)\n", .{});
            try sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", why, 400);
            return;
        }
    };
    // ── model name ──
    const model_name = if (root.get("model")) |v|
        (if (v == .string) v.string else servedModelId(lm, config))
    else
        servedModelId(lm, config);

    // ── previous response — fetch stored history ──
    // Held to the end: the parsed input borrows it, and the stored record copies it only once the reply is done.
    var prev_messages: ?[]const chat_mod.Message = null;
    var prev_held: ?*responses_mod.StoredResponse = null;
    defer if (prev_held) |sr| responseStore().release(sr);
    if (prev_id) |pid| {
        if (turn.prev_history) |h| prev_messages = h else {
            prev_held = responseStore().acquire(pid) orelse {
                try sendErrorResponse(allocator, stream, "404 Not Found", "not_found", "previous_response_id not found", 404);
                return;
            };
            prev_messages = prev_held.?.history;
        }
    }

    // ── parse input → messages ──
    var pi = responses_mod.parseInput(allocator, input_val, instructions, prev_messages, decodeImageUrlInto, visionPreprocFromConfig(config)) catch |err| {
        log.warn("POST /v1/responses -> 400 (input parse: {s})\n", .{@errorName(err)});
        try sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "Failed to parse input", 400);
        return;
    };
    defer pi.deinit();
    chat_mod.orderMessages(config.model_type, pi.messages.items);

    if (responsesMediaRefusal(&pi)) |fault| {
        log.warn("POST /v1/responses -> 400 ({s})\n", .{fault.text()});
        try sendErrorResponse(allocator, stream, fault.status(), fault.errorType(), fault.text(), fault.code());
        return;
    }
    if (pi.messages.items.len == 0) {
        try sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "No valid messages found in 'input'", 400);
        return;
    }

    // ── inject json_schema instruction into system msg (prompt-side belt) ──
    var rf_allocs = std.ArrayList([]const u8).empty;
    defer {
        for (rf_allocs.items) |a| allocator.free(a);
        rf_allocs.deinit(allocator);
    }
    const inject_json_instruction = shouldInjectResponsesJsonInstruction(wants_json, active_has_tools, active_tool_choice_instruction);
    var prompt_messages: []const chat_mod.Message = pi.messages.items;
    var instructed: ?[]chat_mod.Message = null;
    defer if (instructed) |m| allocator.free(m);
    if (inject_json_instruction) {
        const owned = try buildResponsesJsonInstruction(allocator, grammar_schema_val, active_has_tools);
        try rf_allocs.append(allocator, owned);
        instructed = try withJsonInstruction(allocator, pi.messages.items, owned, &rf_allocs);
        prompt_messages = instructed.?;
        if (active_has_tools) {
            log.info("[grammar] injected JSON schema prompt while tools are available (mask deferred for tool calls)\n", .{});
        }
    }

    // ── format chat template ──
    // Iteration 1 timing + Iteration 2 cache. Responses sees the same
    // cache as chat-completions / messages because they all hash the
    // same canonical (messages, tools, flags) tuple.
    var tokenize_sw = Stopwatch.init(stream.io);
    const render_config = renderConfigFor(chat_config, req.templateKwarg("preserve_thinking"), model_settings.preserve_thinking_flag, config.overrides.preserve_thinking);
    var prompt_ids_raw = try cachedFormatChat(allocator, stream.io, lm, tok, &render_config, prompt_messages, active_tools_json, active_tool_choice_instruction, enable_thinking, template_effort, false);
    var schema_proto: rp_mod.Protocol = undefined;
    var schema_proto_active = false;
    if (grammar_schema_val != null and !active_has_tools and enable_thinking) {
        schema_proto_active = resolveReasoningProtocol(allocator, stream.io, lm, tok, chat_config, prompt_ids_raw, &schema_proto, true);
    }
    switch (schemaMasksThinking(
        grammar_schema_val != null,
        active_has_tools,
        enable_thinking,
        reasoning_budget >= 0,
        schema_proto_active,
    )) {
        .deferred => {},
        .fallback_thinking_off => {
            schema_proto_active = false;
            allocator.free(prompt_ids_raw);
            enable_thinking = false;
            prompt_ids_raw = try cachedFormatChat(allocator, stream.io, lm, tok, &render_config, prompt_messages, active_tools_json, active_tool_choice_instruction, false, template_effort, false);
            log.info("[grammar] reasoning protocol unsupported for this model/prompt; rerendered with thinking off\n", .{});
        },
        .no_mask, .token_zero => schema_proto_active = false,
    }
    if (grammar_schema_val != null and !active_has_tools and !enable_thinking and lm.handle != null) {
        if (!resolveReasoningProtocol(allocator, stream.io, lm, tok, chat_config, prompt_ids_raw, &schema_proto, false)) {
            schema_proto = rp_mod.Protocol.jsonOnly();
        }
        schema_proto_active = true;
    }
    const tokenize_ns = tokenize_sw.read();
    const req_id = server_mod.takeRequestId();
    log.info("POST /v1/responses ({d} msgs, max_out={d}, temp={d:.2}, stream={}, thinking={}, prev={?s}) req={d}\n", .{
        pi.messages.items.len, max_tokens, temperature, is_stream, enable_thinking, prev_id,
        req_id,
    });

    // ── media ──
    const cache_key = requestCacheKey(root);
    var req_media: PreparedMedia = .{};
    defer req_media.deinit(allocator);
    switch (try prepareRequestMedia(allocator, lm, prompt_messages, &prompt_ids_raw, getEffectiveContextLength(config))) {
        .ready => |r| req_media = r,
        .refused => |fault| {
            allocator.free(prompt_ids_raw);
            log.warn("POST /v1/responses -> {d} ({s})\n", .{ fault.code(), fault.text() });
            try sendErrorResponse(allocator, stream, fault.status(), fault.errorType(), fault.text(), fault.code());
            return;
        },
    }
    const prompt_ids = prompt_ids_raw;
    defer allocator.free(prompt_ids);

    // ── context limit ──
    const effective_ctx = getEffectiveContextLength(config);
    if (prompt_ids.len > effective_ctx) {
        countRejected();
        var ovf_buf: [224]u8 = undefined;
        try sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", contextOverflowMessage(&ovf_buf, prompt_ids.len, effective_ctx, contextKvHold(config)), 400);
        return;
    }
    const kv_quant_override = parseKvQuantOverride(root);
    // Clamp max_tokens first: the memory guard bills the reserved generation headroom.
    const effective_max_tokens = request_policy.clampMaxTokensFor(stream, max_tokens, req_max_output_tokens != null, prompt_ids.len, effective_ctx);

    const allow_batch_mtp = req.flag("enable_batch_mtp") orelse true;
    if (expert_stream_mod.mtpRefusal(config.expert_streaming, req.flag("enable_mtp") orelse false, lm.mtp != null)) |why| {
        try sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", why, 400);
        return;
    }
    var enable_mtp_resp: bool = req.flag("enable_mtp") orelse
        defaultEnableMtpForStreaming(lm.mtp != null, config.isMoe(), forceMtpFor(config), nativeMeasuredMoeHead(lm), model_mod.isServedArch(config.model_type), config.expert_streaming and !config.stream_mtp_head);
    if (enable_mtp_resp and lm.mtp == null) enable_mtp_resp = false;
    enable_mtp_resp = admitMtpForCtx(enable_mtp_resp, prompt_ids.len);

    // Drafter (Responses-side parsing). Same disable rules as the chat
    // and Anthropic parse sites.
    const lm_default_enable_drafter_resp: bool = lm.dflash != null;
    var enable_drafter_resp: bool = req.flag("enable_drafter") orelse lm_default_enable_drafter_resp;
    if (enable_drafter_resp and lm.dflash == null) enable_drafter_resp = false;

    // Check if attention computation would exceed GPU memory.
    const bill_head = requestBillsMtpHead(enable_drafter_resp, enable_mtp_resp, lm.dflash != null, lm.mtp != null, .{ .repeat_penalty = repeat_penalty, .presence_penalty = presence_penalty, .frequency_penalty = frequency_penalty });
    if (!try checkAttentionMemory(allocator, stream, prompt_ids, effective_max_tokens, config, lm, false, kv_quant_override, prefill_plan.visionPrefillUnchunked(req_media.deferred != null), bill_head, req_media.deferred)) return;

    log.info("  prompt={d} tokens, max_gen={d}, ctx={d} req={d}\n", .{ prompt_ids.len, effective_max_tokens, effective_ctx, req_id });

    // ── sampling ──
    var sampling = sampler.SamplingParams{
        .temperature = temperature,
        .top_p = top_p,
        .top_k = top_k,
        .min_p = req.minP(),
        .repeat_penalty = repeat_penalty,
        .presence_penalty = presence_penalty,
        .frequency_penalty = frequency_penalty,
        .seed = seed,
    };
    var sc: generate_mod.SchemaConstraint = undefined;
    var sc_init = false;
    defer if (sc_init) sc.deinit();
    if (grammar_schema_val) |sv| {
        if (active_has_tools) {
            log.info("[grammar] skipped JSON schema mask while tools are available (tool calls must remain reachable)\n", .{});
        } else {
            const tb = try lm.grammarTokenBytes(allocator, stream.io);
            if (sc.initFromValue(allocator, sv, tb)) {
                sc_init = true;
                var deferred = false;
                if (schema_proto_active) {
                    sc.deferWithProtocol(&schema_proto);
                    deferred = schema_proto.startState().phase != .json_body;
                }
                sc.constraint.row_masks = rowMaskedDrafter(lm);
                sampling.constraint = &sc.constraint;
                if (deferred) {
                    log.info("[grammar] deferring JSON schema until the reasoning boundary (vocab={d}, mask={d}b)\n", .{ tb.bytes.len, sc.mask_buf.len });
                } else {
                    log.info("[grammar] enforcing JSON schema from token 0 (vocab={d}, mask={d}b)\n", .{ tb.bytes.len, sc.mask_buf.len });
                }
            } else |err| {
                log.warn("[grammar] schema parse failed ({s})\n", .{@errorName(err)});
            }
        }
    }

    // Enforced at decode: the bound closes the thought, so this surface parses a closed block.
    var think_bound = armThinkBound(allocator, lm, tok, prompt_ids, enable_thinking, reasoning_budget);
    defer if (think_bound) |tb| allocator.free(tb.forced);
    if (think_bound) |*tb| sampling.think_bound = tb;
    var call_force = if (active_has_tools and lm.handle != null)
        armCallForce(allocator, tok, chat_config, prompt_ids, enable_thinking, tool_choice, active_tools_json)
    else
        null;
    defer if (call_force) |*cf| cf.deinit(allocator);
    if (call_force) |*cf| sampling.call_force = cf;

    // ── pre-allocate response id (used in streaming envelopes too) ──
    const resp_id = try responses_mod.makeId(stream.io, allocator, "resp");
    defer allocator.free(resp_id);
    const esc_resp_id = try jsonEscape(allocator, resp_id);
    defer allocator.free(esc_resp_id);
    const esc_model = try jsonEscape(allocator, model_name);
    defer allocator.free(esc_model);

    // ── pre-render request echoes (live for both the streaming skeleton
    // and the final completed envelope) ──
    const echo_tools_json = try renderResponsesToolsEcho(allocator, root.get("tools"));
    defer allocator.free(echo_tools_json);
    const echo_tool_choice_json = try renderResponsesToolChoiceEcho(allocator, root.get("tool_choice"));
    defer allocator.free(echo_tool_choice_json);
    const echo_text_json = try renderResponsesTextEcho(allocator, root);
    defer allocator.free(echo_text_json);
    const echo_reasoning_json = try renderResponsesReasoningEcho(allocator, root);
    defer allocator.free(echo_reasoning_json);
    const echo_metadata_json = try renderResponsesMetadataEcho(allocator, root);
    defer allocator.free(echo_metadata_json);

    const response_echo = ResponseEcho{
        .tools_json = echo_tools_json,
        .tool_choice_json = echo_tool_choice_json,
        .text_json = echo_text_json,
        .reasoning_json = echo_reasoning_json,
        .metadata_json = echo_metadata_json,
        .instructions = instructions,
        .truncation = truncation_echo,
        .service_tier = service_tier_echo,
        .safety_identifier = safety_identifier_echo,
        .prompt_cache_key = prompt_cache_key_echo,
        .temperature = temperature,
        .top_p = top_p,
        .presence_penalty = presence_penalty,
        .frequency_penalty = frequency_penalty,
        .parallel_tool_calls = parallel_tool_calls_echo,
        .background = background_echo,
        .max_output_tokens = req_max_output_tokens,
        .max_tool_calls = max_tool_calls_echo,
    };

    // SSE event sequence counter, owned by the wrapper (see `handleResponses`).

    // ── streaming: send SSE headers + response.created + response.in_progress ──
    if (is_stream) {
        if (stream.ws_mode == null) {
            try sendSseHeaders(stream, "responses", SSE_ALLOW_HEADERS_DEFAULT);
        }

        // Skeleton envelope (status:in_progress, output:[]): usage is not measured yet, so it is null; the real
        // numbers appear on the final `response.completed` envelope after generation.
        const skel = try buildResponsesEnvelope(
            stream.io,
            allocator,
            esc_resp_id,
            esc_model,
            "in_progress",
            "[]",
            null,
            store_echo,
            prev_id,
            false,
            false,
            null,
            null,
            response_echo,
            0,
            0,
            tokenize_ns,
            0,
        );
        defer allocator.free(skel);
        const skel_noted = try withEffortNoticeJson(allocator, skel, stream.effort_notice_json);
        defer allocator.free(skel_noted);
        const created_payload = try std.fmt.allocPrint(allocator, "{{\"type\":\"response.created\",\"response\":{s}}}", .{skel_noted});
        defer allocator.free(created_payload);
        try sendResponsesEvent(allocator, stream, seq_num, "response.created", created_payload);
        const ip_payload = try std.fmt.allocPrint(allocator, "{{\"type\":\"response.in_progress\",\"response\":{s}}}", .{skel_noted});
        defer allocator.free(ip_payload);
        try sendResponsesEvent(allocator, stream, seq_num, "response.in_progress", ip_payload);
    }

    // ── generate (streaming path: emit deltas live; non-streaming: existing) ──
    const none_end = try server_mod.noneEndFor(allocator, lm.handle != null, tok, chat_config, tool_choice, config.eosTokenSlice());
    defer none_end.deinit(allocator);
    const eos_slice = none_end.eos_ids;

    // Streaming bookkeeping. When we live-stream a reasoning or message item,
    // we record its id + index so the post-loop block emits just the END
    // events instead of full start+delta+end via emit*Events.
    var streamed_reasoning_id: ?[]u8 = null;
    var streamed_reasoning_index: u32 = 0;
    var streamed_reasoning_started = false;
    var streamed_message_id: ?[]u8 = null;
    var streamed_message_index: u32 = 0;
    var streamed_message_started = false;
    defer if (streamed_reasoning_id) |id| allocator.free(id);
    defer if (streamed_message_id) |id| allocator.free(id);
    // The call the stream opens to the client while it is still being written (`tool_progress`): its item id and index.
    var tool_stream: tool_progress.Progress = .{};
    defer tool_stream.deinit(allocator);
    var call_item_id: ?[]u8 = null;
    defer if (call_item_id) |id| allocator.free(id);
    var call_item_index: u32 = 0;

    // Wave 1.A: per-request KV-quant override (Responses path mirror).

    const thought: generation_stream.ThoughtResume = .{
        .chat_config = &render_config,
        .messages = prompt_messages,
        .tools_json = active_tools_json,
        .tool_choice_instruction = active_tool_choice_instruction,
        .enable_thinking = enable_thinking,
        .effort = template_effort,
        .stops = stop_sequences.items,
        .has_tools = active_has_tools,
        .allow_parallel = parallel_tool_calls_echo,
        .tool_choice = if (active_has_tools) tool_choice else .auto,
        .kept = generation_stream.ThoughtResume.keptFor(false, req_media.chain.len > 0, sampling.constraint != null),
    };
    var result: generate_mod.GenerationResult = undefined;
    if (is_stream) {
        // Pick speculative-decoding mode for the streaming Responses path.
        const stream_mode = pickStreamMode(enable_drafter_resp, enable_mtp_resp, lm.dflash != null, lm.mtp != null, sampling);
        if (stream_mode == .drafter) log.info("  drafter=enabled (streaming responses, block_size={d}) req={d}\n", .{ lm.drafter_block_size, req_id });
        if (stream_mode == .mtp) log.info("  {s}=enabled (streaming responses, depth={d}) req={d}\n", .{ server_mod.headDrafterName(lm), lm.mtp_depth, req_id });
        noteMtpRefused(enable_mtp_resp, lm.mtp != null, sampling);

        var slot_handle: ?*scheduler_mod.Slot = null;
        defer if (slot_handle) |s| server_state.global_scheduler.?.complete(s);

        // Transfer vision ownership into the slot.
        const slot_ve_resp = req_media.deferred;
        req_media.deferred = null;
        const slot_mrope_resp = req_media.mrope;
        req_media.mrope = .{};
        const sch = server_state.global_scheduler.?;
        const params: scheduler_mod.SubmitParams = .{
            .request_id = req_id,
            .model = lm,
            .prompt_ids = prompt_ids,
            .full_prompt = prompt_ids,
            .cached_tokens = 0,
            .has_tools = active_has_tools,
            .enable_thinking = enable_thinking,
            .sampling = sampling,
            .eos_token_ids = eos_slice,
            .max_tokens = effective_max_tokens,
            .timeout_ns = getTimeoutNs(),
            .enable_drafter = stream_mode == .drafter,
                .dflash = if (stream_mode == .drafter) lm.dflash else null,
            .drafter_block_size = lm.drafter_block_size,
            .allow_batch_mtp = allow_batch_mtp,
            .enable_mtp = stream_mode == .mtp,
            .mtp = if (stream_mode == .mtp) lm.mtp else null,
            .mtp_depth = lm.mtp_depth,
            .deferred_media = slot_ve_resp,
            .vision_key = prefix_cache_mod.chainKey(req_media.chain),
            .media_chain = req_media.chain,
            .cache_key = cache_key,
            .mrope_pos = slot_mrope_resp.pos,
            .mrope_total = slot_mrope_resp.total,
            .mrope_delta = slot_mrope_resp.delta,
            .kv_quant_config = kv_quant_override,
        };
        slot_handle = try sch.submit(params);
        var ts = StreamingTokenStream.initFromSlot(slot_handle.?, stream_mode, eos_slice);
        defer ts.deinit(allocator);
        ts.armThought(sch, tok, &thought, params);

        var raw_buf = std.ArrayList(u8).empty;
        defer raw_buf.deinit(allocator);
        var token_ids_buf = std.ArrayList(u32).empty;
        defer token_ids_buf.deinit(allocator);

        var stopped = false;
        var stop_gate = stop_seq_mod.Gate{ .stops = stop_sequences.items };
        defer stop_gate.deinit(allocator);
        var tail_flush = false; // the generation ended: this turn delivers the gate's held tail
        var client_gone = false;
        // Prompt-opened thinking streams as reasoning even when the request
        // asked for thinking off — generated reasoning is delivered, never
        // dropped (thinking-off is enforced prompt-side, noThinkTailSuffix).
        // Prompt-derived, never flag-derived — see the chat streaming arm.
        const constrained_proto = generate_mod.payloadRouted(sampling.constraint);
        const reading = generation_stream.replyReading(tok, sampling);
        var reply_dec: think_tags.ReplyDecoder = .{ .reading = reading };
        var in_think_block = promptOpensThink(allocator, tok, prompt_ids) and !constrained_proto;
        var delivery: ?rp_mod.Delivery = if (constrained_proto) rp_mod.Delivery.init(sampling.constraint.?.proto.?) else null;
        defer if (delivery) |*d| d.deinit(allocator);
        var channel_armed = false; // the `<|channel>` marker that may open a Gemma 4 thought
        var content: think_tags.ContentStream = .{ .reading = reading, .mark = .{ .on = !active_has_tools }, .opens_thoughts = !active_has_tools };
        defer content.deinit(allocator);
        var thought_mark: think_tags.MarkupCut = .{ .on = !active_has_tools };
        var join: think_tags.ThoughtJoin = .{};
        var think_buf = std.ArrayList(u8).empty;
        defer think_buf.deinit(allocator);
        var thought_shipped = false; // this thought has streamed a delta (`think_tags.openThoughtFlush`)
        var skipped_think_open = false;
        var live_output_index: u32 = 0;
        // The reply ended: one more turn, with no token, reads what the arms held for bytes that decide it (`think_tags.ContentStream.ready`).
        var reply_over = false;

        while (true) {
            const arms_wait = !active_has_tools and delivery == null and (content.waiting() or (in_think_block and think_buf.items.len > 0));
            // A stop cut resolved on the previous token ends the turn here, once the arms have read what they held.
            if (reply_over or (stopped and !arms_wait)) break;
            if (stopped) reply_over = true;
            const token_id: u32 = if (reply_over) 0 else switch (try ts.nextOrIdle(allocator, Conn.STREAM_KEEPALIVE_MS)) {
                .token => |t| t,
                .done => if (stop_gate.hasHeld() or reply_dec.hasHeld()) flush: {
                    tail_flush = true;
                    break :flush 0;
                } else if (arms_wait) flush: {
                    reply_over = true;
                    break :flush 0;
                } else break,
                .idle => {
                    // No tokens yet (long prefill). Probe the peer: an abandoned
                    // request must cancel instead of grinding a ghost prefill
                    // (Claude Code retries pile up serially otherwise), and the
                    // keepalive stops clients timing out on stream silence.
                    if (stream.peerClosed()) {
                        generation_stream.logClientCancel("client disconnected while waiting for tokens", req_id);
                        ts.slot.?.cancel();
                        client_gone = true;
                        break;
                    }
                    sendStreamIdle(stream, slot_admission.queueWait(server_state.global_scheduler.?, ts.slot.?)) catch {
                        generation_stream.logClientCancel("keepalive write failed (client disconnected)", req_id);
                        ts.slot.?.cancel();
                        client_gone = true;
                        break;
                    };
                    continue;
                },
            };
            if (stream.peerClosed()) {
                ts.slot.?.cancel();
                client_gone = true;
                break;
            }
            const token_text = if (reply_over) try allocator.alloc(u8, 0) else if (tail_flush) try stop_gate.finishWith(allocator, reply_dec.flush()) else blk: {
                try token_ids_buf.append(allocator, token_id);
                const raw_decoded = try reply_dec.decode(allocator, tok, token_id);
                defer allocator.free(raw_decoded);
                if (delivery) |*d| d.noteToken(raw_decoded.len, ts.slot.?.constraintPayloadStart());
                break :blk try stop_gate.push(allocator, raw_decoded);
            };
            defer allocator.free(token_text);

            stopped = stop_gate.matched != null;
            if (stopped) ts.slot.?.stop_hit.store(true, .release);
            if (token_text.len == 0 and !reply_over) continue;

            try raw_buf.appendSlice(allocator, token_text);

            // Beat BEFORE the tool early-continue below: a tool-active request
            // emits nothing for its whole generation, and the thinking branch
            // holds until its close tag. Both look identical to a dead server
            // from the client's socket.
            const beaten = if (active_has_tools and delivery == null and stream.keepaliveDue())
                beatFunctionCall(allocator, stream, seq_num, &tool_stream, .{
                    .reasoning_id = &streamed_reasoning_id,
                    .reasoning_index = &streamed_reasoning_index,
                    .reasoning_started = &streamed_reasoning_started,
                    .message_id = &streamed_message_id,
                    .message_index = &streamed_message_index,
                    .message_started = &streamed_message_started,
                    .live_output_index = &live_output_index,
                    .join = &join,
                    .call_item_id = &call_item_id,
                    .call_item_index = &call_item_index,
                }, raw_buf.items, .{
                    .reading = reading,
                    .dialect = try chat_mod.callDialect(allocator, chat_config),
                    .opens_think = promptOpensThink(allocator, tok, prompt_ids),
                }, active_tools_json, root.get("tools"))
            else
                beatStreamKeepalive(stream, .sse_comment);
            beaten catch {
                generation_stream.logClientCancel("keepalive write failed (client disconnected)", req_id);
                ts.slot.?.cancel();
                client_gone = true;
                break;
            };

            // Tool-active requests buffer entirely — we cannot emit text deltas
            // before knowing whether the output is a tool call.
            if (active_has_tools) continue;

            if (delivery) |*d| {
                try d.feed(allocator, token_text);
                try emitConstrainedResponses(allocator, stream, seq_num, &streamed_reasoning_id, &streamed_reasoning_index, &streamed_reasoning_started, &streamed_message_id, &streamed_message_index, &streamed_message_started, d);
                continue;
            }

            // A think block the MODEL opens, first or after content: seeded like a template-injected one, and holds the tokens
            // that followed its opener while the content arm waited on the tag.
            // The thought holds the token already when it opened here: it took the tokens that followed its opener.
            var think_has_token = false;
            if (!in_think_block) {
                if (token_text.len > 0) try content.arrive(allocator, token_text);
                while (try content.ready(allocator, channel_armed, reply_over)) |r| switch (r) {
                    .opens => |opener| {
                        content.endPart();
                        channel_armed = false;
                        in_think_block = true;
                        skipped_think_open = false;
                        try think_buf.appendSlice(allocator, opener);
                        const rest = content.takeWaiting();
                        try think_buf.appendSlice(allocator, rest.bytes);
                        think_has_token = true;
                        break;
                    },
                    .step => |st| {
                        channel_armed = st.step == .marker and std.mem.eql(u8, st.text, "<|channel>");
                        switch (st.step) {
                            .send => |bytes| try emitResponsesMessage(allocator, stream, seq_num, &streamed_message_id, &streamed_message_index, &streamed_message_started, live_output_index, bytes),
                            else => {},
                        }
                    },
                };
            }
            if (in_think_block) {
                if (!think_has_token) try think_buf.appendSlice(allocator, token_text);

                // Skip a literal think opener if the template did not pre-inject one.
                if (!skipped_think_open and (think_buf.items.len >= reading.open().len or !think_tags.thinkOpenerPossible(reading, think_buf.items))) {
                    if (std.mem.startsWith(u8, think_buf.items, reading.open())) {
                        var skip: usize = reading.open().len;
                        while (skip < think_buf.items.len and think_buf.items[skip] == '\n') skip += 1;
                        const remaining = try allocator.dupe(u8, think_buf.items[skip..]);
                        think_buf.clearAndFree(allocator);
                        try think_buf.appendSlice(allocator, remaining);
                        allocator.free(remaining);
                        skipped_think_open = true;
                    } else if (reading.readsChannel() and think_buf.items.len >= 17 and std.mem.startsWith(u8, think_buf.items, "<|channel>thought")) {
                        var skip: usize = 17;
                        while (skip < think_buf.items.len and think_buf.items[skip] == '\n') skip += 1;
                        const remaining = try allocator.dupe(u8, think_buf.items[skip..]);
                        think_buf.clearAndFree(allocator);
                        try think_buf.appendSlice(allocator, remaining);
                        allocator.free(remaining);
                        skipped_think_open = true;
                    } else if (reading.readsChannel() and think_buf.items.len < 17 and std.mem.startsWith(u8, "<|channel>thought", think_buf.items)) {
                        // partial prefix of channel-thought tag; wait for more
                    } else {
                        skipped_think_open = true;
                    }
                }

                // Detect close tag (</think> or <channel|>).
                // A think close that waits on a backtick's partner is no close yet; the reply's end settles it.
                if (thought_mark.thoughtClose(reading, think_buf.items, reply_over)) |m| {
                    const closed = think_tags.closedThoughtDelta(think_buf.items[0..m.pos], thought_shipped);
                    const before = closed[0..thought_mark.closedThought(reading, closed)];
                    thought_shipped = false;
                    try emitResponsesReasoning(allocator, stream, seq_num, &streamed_reasoning_id, &streamed_reasoning_index, &streamed_reasoning_started, reasoningItemIndex(live_output_index, streamed_message_started, streamed_message_index), &join, before);
                    join.close();
                    if (streamed_reasoning_started and !streamed_message_started) live_output_index += 1;

                    const after = m.pos + m.len;
                    var content_after = std.mem.trimStart(u8, think_buf.items[after..], "\n ");
                    if (reading.readsChannel() and std.mem.startsWith(u8, content_after, "<|channel>\n")) {
                        content_after = content_after[11..];
                    } else if (reading.readsChannel() and std.mem.startsWith(u8, content_after, "<|channel>")) {
                        content_after = content_after[10..];
                    }
                    content_after = std.mem.trimStart(u8, content_after, "\n ");
                    if (content_after.len > 0) switch (try content.deliver(allocator, content_after)) {
                        .send => |bytes| try emitResponsesMessage(allocator, stream, seq_num, &streamed_message_id, &streamed_message_index, &streamed_message_started, live_output_index, bytes),
                        else => {},
                    };
                    think_buf.clearRetainingCapacity();
                    in_think_block = false;
                } else if (skipped_think_open) {
                    // Flush what the closed thought will certainly deliver: a partial
                    // close tag, a trailing "\n " run and a split code point wait.
                    const flush = think_tags.openThoughtFlush(reading, think_buf.items, thought_shipped);
                    const ship = thought_mark.thoughtSendable(reading, think_buf.items[flush.skip..][0..flush.ship]);
                    const safe_len = flush.skip + ship;
                    if (safe_len > 0) {
                        if (ship > 0) {
                            try emitResponsesReasoning(allocator, stream, seq_num, &streamed_reasoning_id, &streamed_reasoning_index, &streamed_reasoning_started, reasoningItemIndex(live_output_index, streamed_message_started, streamed_message_index), &join, think_buf.items[flush.skip..safe_len]);
                            thought_shipped = true;
                        }
                        const remaining = try allocator.dupe(u8, think_buf.items[safe_len..]);
                        think_buf.clearRetainingCapacity();
                        try think_buf.appendSlice(allocator, remaining);
                        allocator.free(remaining);
                    }
                }
            }
        }

        if (!client_gone) {
            if (delivery) |*d| {
                d.clearOutput();
                try d.finish(allocator);
                try emitConstrainedResponses(allocator, stream, seq_num, &streamed_reasoning_id, &streamed_reasoning_index, &streamed_reasoning_started, &streamed_message_id, &streamed_message_index, &streamed_message_started, d);
            }
        }

        // Whitespace the content arm withheld ships unless a thought followed it.
        if (!client_gone and !active_has_tools) {
            const held = try content.finish(allocator, join.closed);
            if (held.len > 0) try emitResponsesMessage(allocator, stream, seq_num, &streamed_message_id, &streamed_message_index, &streamed_message_started, live_output_index, held);
        }

        // Flush any remaining think buffer (no close tag found) as reasoning.
        const think_rest = join.cutTail(think_tags.cutThoughtDelta(reading, think_buf.items, skipped_think_open, thought_shipped));
        const think_tail = think_rest[0..thought_mark.final(reading, think_rest)];
        if (!client_gone and in_think_block and !active_has_tools) {
            try emitResponsesReasoning(allocator, stream, seq_num, &streamed_reasoning_id, &streamed_reasoning_index, &streamed_reasoning_started, reasoningItemIndex(live_output_index, streamed_message_started, streamed_message_index), &join, think_tail);
        }

        if (stopped) ts.finalizeStopped(server_state.global_scheduler.?) else ts.finalize(server_state.global_scheduler.?);

        if (client_gone) {
            // Peer disconnected mid-decode. We've already cancelled the slot;
            // tear down without spending more I/O on terminal envelope events
            // (which would just fail or pile into a dead socket buffer).
            log.info("  <- {d}+{d} tokens streamed [client_disconnect] req={d}\n", .{ ts.prompt_tokens, ts.completion_tokens, req_id });
            return;
        }

        result = ts.result(
            try raw_buf.toOwnedSlice(allocator),
            try token_ids_buf.toOwnedSlice(allocator),
            if (stopped) "stop" else ts.finish_reason,
            if (delivery) |d| d.payload_byte else null,
            stop_gate.matched,
        );
    } else {
        // Non-streaming Responses: `requestSpecModes` (DFlash > MTP > drafter
        // > drafter) so /v1/responses gets the same speedup as /v1/chat/completions.
        const spec = requestSpecModes(enable_drafter_resp, enable_mtp_resp, lm.dflash != null, lm.mtp != null, sampling);
        const use_mtp = spec.use_mtp;
        const use_drafter = spec.use_drafter;
        // Transfer vision ownership into the slot.
        const slot_ve_ns = req_media.deferred;
        req_media.deferred = null;
        const slot_mrope_ns = req_media.mrope;
        req_media.mrope = .{};
        // Propagates to `handleResponses`' one error arm, shared with the streaming half.
        result = try nonStreamingViaScheduler(allocator, server_state.global_scheduler.?, lm, tok, prompt_ids, prompt_ids, effective_max_tokens, sampling, eos_slice, 0, active_has_tools, enable_thinking, use_drafter, use_mtp, allow_batch_mtp, getTimeoutNs(), slot_ve_ns, req_media.chain, cache_key, slot_mrope_ns, kv_quant_override, stream, .{ .stops = stop_sequences.items }, &thought, req_id);
    }
    defer result.deinit(allocator);

    // ── apply stop sequences, split calls ──
    const opens_think = promptOpensThink(allocator, tok, prompt_ids);
    const reading = generation_stream.replyReading(tok, sampling);
    var ended = try reply_mod.settle(allocator, generation_stream.generatedOf(&result), .{
        .reading = reading,
        .stops = stop_sequences.items,
        .normalize = !generate_mod.payloadRouted(sampling.constraint),
        .has_tools = active_has_tools,
        .tools_json = active_tools_json,
        .allow_parallel = parallel_tool_calls_echo,
        .dialect = if (active_has_tools) try chat_mod.callDialect(allocator, chat_config) else null,
        .opens_think = opens_think,
    });
    defer ended.deinit(allocator);
    const final_text = ended.text;
    const finish_reason = ended.finish_reason;

    if (!responsesStoresFinish(finish_reason, true)) {
        log.info("  <- {d}+{d} tokens [client_disconnect] req={d}\n", .{ result.prompt_tokens, result.completion_tokens, req_id });
        return;
    }
    var perf_buf: [160]u8 = undefined;
    const perf = generation_stream.formatPerfBracket(&perf_buf, result.prompt_tokens, result.cached_tokens, result.completion_tokens, result.prefill_ns, result.decode_ns);
    log.info("  <- {d}+{d} tokens{s} [{s}] [{s}] req={d}\n", .{ result.prompt_tokens, result.completion_tokens, if (is_stream) " streamed" else "", perf, finish_reason, req_id });

    const status_str: []const u8 = if (std.mem.eql(u8, finish_reason, "length")) "incomplete" else "completed";

    // ── split thinking & tool calls ──
    // Reasoning the model actually generated is always delivered — the
    // request's thinking flag shaped the PROMPT (think_tags.noThinkTailSuffix),
    // never the delivery.
    var routed: ?rp_mod.Delivery = null;
    defer if (routed) |*d| d.deinit(allocator);
    const think_split = try splitConstrainedResponse(reading, allocator, &routed, sampling, final_text, result.constraint_payload_byte, false, opens_think);
    const reasoning_text: ?[]const u8 = think_split.reasoning_content;
    const visible_text: []const u8 = think_split.content;

    const tool_calls: ?[]tool_schema.ParsedToolCall = if (ended.reply) |r| r.calls else null;

    // ── build output[] array (shared between streaming + non-streaming) ──
    var out_buf = std.ArrayList(u8).empty;
    defer out_buf.deinit(allocator);
    try out_buf.append(allocator, '[');
    var emitted: usize = 0;
    var output_index: u32 = 0;
    var emitted_tool_calls = std.ArrayList(chat_mod.ToolCall).empty;
    defer {
        for (emitted_tool_calls.items) |tc| allocator.free(tc.id);
        emitted_tool_calls.deinit(allocator);
    }

    // The message item carries the text before the markup beside any call, as chat does.
    const message_item = responsesMessageText(reading, opens_think, allocator, root.get("tools"), tool_calls, final_text, visible_text);
    const message_text = message_item orelse "";

    const reasoning_first = responsesReasoningFirst(
        if (is_stream and streamed_reasoning_started) streamed_reasoning_index else null,
        if (is_stream and streamed_message_started) streamed_message_index else null,
    );
    if (!reasoning_first) {
        try responses_mod.appendOutputTextMessage(allocator, &out_buf, streamed_message_id.?, message_text);
        try emitResponsesMessageEnd(allocator, stream, seq_num, streamed_message_index, streamed_message_id.?, message_text);
        emitted += 1;
        output_index += 1;
    }

    if (reasoning_text) |rt| if (rt.len > 0) {
        if (emitted > 0) try out_buf.append(allocator, ',');
        if (is_stream and streamed_reasoning_started) {
            // Live deltas already streamed; emit just the closing events with
            // the canonical reasoning text from splitThinkBlock.
            try responses_mod.appendReasoningItem(allocator, &out_buf, streamed_reasoning_id.?, rt);
            try emitResponsesReasoningEnd(allocator, stream, seq_num, streamed_reasoning_index, streamed_reasoning_id.?, rt);
        } else {
            const rid = try responses_mod.makeId(stream.io, allocator, "rs");
            defer allocator.free(rid);
            try responses_mod.appendReasoningItem(allocator, &out_buf, rid, rt);
            if (is_stream) {
                try emitResponsesReasoningEvents(allocator, stream, seq_num, output_index, rid, rt);
            }
        }
        emitted += 1;
        output_index += 1;
    };

    if (reasoning_first and message_item != null) {
        if (emitted > 0) try out_buf.append(allocator, ',');
        if (is_stream and streamed_message_started) {
            // Live deltas already streamed; emit just the closing events.
            try responses_mod.appendOutputTextMessage(allocator, &out_buf, streamed_message_id.?, message_text);
            try emitResponsesMessageEnd(allocator, stream, seq_num, streamed_message_index, streamed_message_id.?, message_text);
        } else {
            const mid = try responses_mod.makeId(stream.io, allocator, "msg");
            defer allocator.free(mid);
            try responses_mod.appendOutputTextMessage(allocator, &out_buf, mid, message_text);
            if (is_stream) {
                try emitResponsesMessageEvents(allocator, stream, seq_num, output_index, mid, message_text);
            }
        }
        emitted += 1;
        output_index += 1;
    }

    // The reply's first call that ships: the call the stream opened early is that one, or it is cut.
    const reply_calls: []const tool_schema.ParsedToolCall = tool_calls orelse &.{};
    var first_kept: ?tool_schema.ParsedToolCall = null;
    for (reply_calls) |tc| if (responsesCallDropped(allocator, root.get("tools"), tc) == null) {
        first_kept = tc;
        break;
    };
    tool_stream.settle(first_kept);
    // The call the client saw opened keeps its place even when it is cut: the reply's calls follow it.
    if (tool_stream.cut() != null) output_index += 1;
    var kept: usize = 0;
    for (reply_calls) |tc| {
        if (responsesCallDropped(allocator, root.get("tools"), tc)) |why| {
            log.warn("[responses] dropping {s}: {s}\n", .{ why, tc.name });
            continue;
        }
        defer kept += 1;
        const owed = tool_stream.owed(kept);
        // A call the client saw opened stays at the place it was opened.
        if (owed == .arguments and output_index != call_item_index) return error.OpenedCallMoved;
        const fc_id: []const u8 = if (owed == .arguments) call_item_id.? else try responses_mod.makeId(stream.io, allocator, "fc");
        defer if (owed == .whole) allocator.free(fc_id);
        const call_id: []const u8 = if (owed == .arguments) tool_stream.opened.?.id else try io_util.callId(stream.io, allocator, "call");
        defer if (owed == .whole) allocator.free(call_id);
        const stored_call_id = try allocator.dupe(u8, call_id);
        emitted_tool_calls.append(allocator, .{ .id = stored_call_id, .name = tc.name, .arguments = tc.arguments }) catch |err| {
            allocator.free(stored_call_id);
            return err;
        };
        if (emitted > 0) try out_buf.append(allocator, ',');
        const item: responses_mod.CallItem = .{ .id = fc_id, .call_id = call_id, .name = tc.name, .namespace = responsesCallNamespace(root.get("tools"), tc.name), .arguments = tc.arguments };
        try responses_mod.appendFunctionCallItem(allocator, &out_buf, item);
        emitted += 1;
        if (is_stream) switch (owed) {
            .arguments => try emitResponsesFunctionCallRest(allocator, stream, seq_num, output_index, item),
            .whole => try emitResponsesFunctionCallEvents(allocator, stream, seq_num, output_index, item),
        };
        output_index += 1;
    }
    if (tool_stream.cut()) |open| log.info("  [tool-stream] the call \"{s}\" sent to the client was left unfinished; its item is never done\n", .{open.name});

    try out_buf.append(allocator, ']');

    // ── envelope ──
    const is_incomplete = std.mem.eql(u8, status_str, "incomplete");
    const is_completed_status = std.mem.eql(u8, status_str, "completed") or is_incomplete;
    // reasoning token count for usage.output_tokens_details: counts the generated
    // tokens backing the delivered reasoning, never a tok.encode re-encoding.
    const reasoning_tok_count: u32 = responsesReasoningTokenCount(allocator, tok, reading, opens_think, result.token_ids, reasoning_text);
    const envelope = try buildResponsesEnvelope(
        stream.io,
        allocator,
        esc_resp_id,
        esc_model,
        status_str,
        out_buf.items,
        .{
            .input_tokens = result.prompt_tokens,
            .output_tokens = result.completion_tokens,
            .cached_input_tokens = result.cached_tokens,
            .reasoning_output_tokens = reasoning_tok_count,
        },
        store_echo,
        prev_id,
        is_incomplete,
        is_completed_status,
        result.finish_details,
        ended.declined,
        response_echo,
        result.prefill_ns,
        result.decode_ns,
        tokenize_ns,
        result.completion_tokens,
    );
    defer allocator.free(envelope);
    const envelope_noted = try withEffortNoticeJson(allocator, envelope, stream.effort_notice_json);
    defer allocator.free(envelope_noted);

    // ── store response ──
    if (responsesStoresFinish(finish_reason, should_store)) {
        const stored_tool_calls: ?[]const chat_mod.ToolCall = if (emitted_tool_calls.items.len > 0) emitted_tool_calls.items else null;
        const into: KeepIn = if (turn.kept) |k| .{ .caller = k } else .{ .store = responseStore() };
        storeResponse(stream.io, allocator, into, resp_id, model_name, status_str, envelope_noted, pi.messages.items, message_text, reasoning_text, stored_tool_calls, result.finish_details) catch |err| {
            log.warn("[responses] store failed: {s}\n", .{@errorName(err)});
        };
    }

    if (is_stream) {
        // A reply cut by max_output_tokens ends in response.incomplete, as OpenAI's does.
        const terminal = if (is_incomplete) "response.incomplete" else "response.completed";
        const terminal_payload = try std.fmt.allocPrint(allocator, "{{\"type\":\"{s}\",\"response\":{s}}}", .{ terminal, envelope_noted });
        defer allocator.free(terminal_payload);
        try sendResponsesEvent(allocator, stream, seq_num, terminal, terminal_payload);
        // OpenAI terminates the Responses HTTP SSE stream with the same
        // `data: [DONE]` sentinel as chat completions; generic SSE middleware
        // keys stream end off it. The WS transport must NOT get one — its
        // per-response terminator is the `response.completed` (or `.incomplete`) event, and a
        // trailing [DONE] frame would be misread as the NEXT turn's marker
        // on a chained session (see the WS turn loop below).
        if (stream.ws_mode == null) {
            logHttpSseData("[DONE]");
            try stream.writeAll("data: [DONE]\n\n");
        }
    } else {
        try sendResponse(stream, "200 OK", "application/json", envelope_noted);
    }
}

// ─── Response envelope echo helpers ──────────────────────────────────────
// The OpenAI Responses API ResponseResource schema requires the response to
// echo most request configuration (tools, tool_choice, text.format, reasoning,
// metadata, etc.). These helpers re-render those values from the parsed
// request JSON in the exact shape the schema demands. Caller owns the result.

/// One function tool as the envelope echoes it.
fn appendFunctionToolEcho(allocator: std.mem.Allocator, buf: *std.ArrayList(u8), tool: std.json.ObjectMap) !void {
    // Accept both flat (Responses API) and nested-under-"function" (chat-completions) shapes.
    var fn_obj_opt: ?std.json.ObjectMap = null;
    if (tool.get("function")) |fv| if (fv == .object) {
        fn_obj_opt = fv.object;
    };

    const name_v: ?std.json.Value = tool.get("name") orelse if (fn_obj_opt) |fo| fo.get("name") else null;
    const desc_v: ?std.json.Value = tool.get("description") orelse if (fn_obj_opt) |fo| fo.get("description") else null;
    const params_v: ?std.json.Value = tool.get("parameters") orelse if (fn_obj_opt) |fo| fo.get("parameters") else null;
    const strict_v: ?std.json.Value = tool.get("strict") orelse if (fn_obj_opt) |fo| fo.get("strict") else null;

    try buf.appendSlice(allocator, "{\"type\":\"function\",\"name\":");
    if (name_v) |nv| if (nv == .string) {
        const e = try jsonEscape(allocator, nv.string);
        defer allocator.free(e);
        try buf.appendSlice(allocator, e);
    } else {
        try buf.appendSlice(allocator, "\"\"");
    } else {
        try buf.appendSlice(allocator, "\"\"");
    }
    try buf.appendSlice(allocator, ",\"description\":");
    if (desc_v) |dv| if (dv == .string) {
        const e = try jsonEscape(allocator, dv.string);
        defer allocator.free(e);
        try buf.appendSlice(allocator, e);
    } else {
        try buf.appendSlice(allocator, "null");
    } else {
        try buf.appendSlice(allocator, "null");
    }
    try buf.appendSlice(allocator, ",\"parameters\":");
    if (params_v) |pv| if (pv == .object) {
        try json_text.appendValue(allocator, buf, pv);
    } else {
        try buf.appendSlice(allocator, "null");
    } else {
        try buf.appendSlice(allocator, "null");
    }
    try buf.appendSlice(allocator, ",\"strict\":");
    if (strict_v) |sv| if (sv == .bool) {
        try buf.appendSlice(allocator, if (sv.bool) "true" else "false");
    } else {
        try buf.appendSlice(allocator, "null");
    } else {
        try buf.appendSlice(allocator, "null");
    }
    try buf.append(allocator, '}');
}

fn renderResponsesToolsEcho(allocator: std.mem.Allocator, tools_val: ?std.json.Value) ![]const u8 {
    var buf = std.ArrayList(u8).empty;
    errdefer buf.deinit(allocator);
    try buf.append(allocator, '[');
    var emitted: usize = 0;
    if (tools_val) |tv| if (tv == .array) {
        for (tv.array.items) |tool_val| {
            if (tool_val != .object) continue;
            const tool = tool_val.object;
            const t = if (tool.get("type")) |x| (if (x == .string) x.string else "") else "";
            if (std.mem.eql(u8, t, "function")) {
                if (emitted > 0) try buf.append(allocator, ',');
                emitted += 1;
                try appendFunctionToolEcho(allocator, &buf, tool);
            } else if (std.mem.eql(u8, t, "namespace")) {
                if (emitted > 0) try buf.append(allocator, ',');
                emitted += 1;
                try appendNamespaceToolEcho(allocator, &buf, tool);
            }
        }
    };
    try buf.append(allocator, ']');
    return try buf.toOwnedSlice(allocator);
}

/// A namespace tool as the envelope echoes it: its name, description and member functions.
fn appendNamespaceToolEcho(allocator: std.mem.Allocator, buf: *std.ArrayList(u8), ns: std.json.ObjectMap) !void {
    try buf.appendSlice(allocator, "{\"type\":\"namespace\",\"name\":");
    try appendEscapedString(allocator, buf, ns.get("name"));
    try buf.appendSlice(allocator, ",\"description\":");
    try appendEscapedString(allocator, buf, ns.get("description"));
    try buf.appendSlice(allocator, ",\"tools\":[");
    var first = true;
    if (ns.get("tools")) |members| if (members == .array) for (members.array.items) |m| {
        if (m != .object) continue;
        if (!first) try buf.append(allocator, ',');
        first = false;
        try appendFunctionToolEcho(allocator, buf, m.object);
    };
    try buf.appendSlice(allocator, "]}");
}

/// A JSON string for a string value, `null` for anything else.
fn appendEscapedString(allocator: std.mem.Allocator, buf: *std.ArrayList(u8), v: ?std.json.Value) !void {
    const text = if (v) |x| (if (x == .string) x.string else null) else null;
    const e = try jsonEscape(allocator, text orelse {
        try buf.appendSlice(allocator, "null");
        return;
    });
    defer allocator.free(e);
    try buf.appendSlice(allocator, e);
}

fn renderResponsesToolChoiceEcho(allocator: std.mem.Allocator, tc_val: ?std.json.Value) ![]const u8 {
    if (tc_val) |v| switch (v) {
        .string => |s| {
            if (std.mem.eql(u8, s, "auto") or std.mem.eql(u8, s, "none") or std.mem.eql(u8, s, "required")) {
                return try std.fmt.allocPrint(allocator, "\"{s}\"", .{s});
            }
        },
        .object => |obj| {
            const t = if (obj.get("type")) |x| (if (x == .string) x.string else "") else "";
            if (std.mem.eql(u8, t, "function")) {
                var name: []const u8 = "";
                if (obj.get("name")) |x| {
                    if (x == .string) name = x.string;
                } else if (obj.get("function")) |fv| if (fv == .object) {
                    if (fv.object.get("name")) |nv| if (nv == .string) {
                        name = nv.string;
                    };
                };
                if (name.len > 0) {
                    const esc = try jsonEscape(allocator, name);
                    defer allocator.free(esc);
                    return try std.fmt.allocPrint(allocator, "{{\"type\":\"function\",\"name\":{s}}}", .{esc});
                }
                return try allocator.dupe(u8, "{\"type\":\"function\"}");
            }
        },
        else => {},
    };
    return try allocator.dupe(u8, "\"auto\"");
}

fn renderResponsesTextEcho(allocator: std.mem.Allocator, root: std.json.ObjectMap) ![]const u8 {
    if (root.get("text")) |tv| if (tv == .object) {
        var buf = std.ArrayList(u8).empty;
        errdefer buf.deinit(allocator);
        try json_text.appendValue(allocator, &buf, tv);
        return try buf.toOwnedSlice(allocator);
    };
    if (root.get("response_format")) |rf| if (rf == .object) {
        var buf = std.ArrayList(u8).empty;
        errdefer buf.deinit(allocator);
        try buf.appendSlice(allocator, "{\"format\":");
        try json_text.appendValue(allocator, &buf, rf);
        try buf.append(allocator, '}');
        return try buf.toOwnedSlice(allocator);
    };
    return try allocator.dupe(u8, "{\"format\":{\"type\":\"text\"}}");
}

fn renderResponsesReasoningEcho(allocator: std.mem.Allocator, root: std.json.ObjectMap) ![]const u8 {
    var effort_buf: [32]u8 = undefined;
    var effort_str: []const u8 = "null";
    var summary_str: []const u8 = "null";
    if (root.get("reasoning")) |rv| if (rv == .object) {
        if (rv.object.get("effort")) |ev| if (ev == .string) {
            const s = ev.string;
            const valid = std.mem.eql(u8, s, "minimal") or
                std.mem.eql(u8, s, "low") or
                std.mem.eql(u8, s, "medium") or
                std.mem.eql(u8, s, "high");
            if (valid) {
                effort_str = std.fmt.bufPrint(&effort_buf, "\"{s}\"", .{s}) catch "null";
            }
        };
        if (rv.object.get("summary")) |sv| if (sv == .string) {
            const s = sv.string;
            const valid = std.mem.eql(u8, s, "auto") or
                std.mem.eql(u8, s, "concise") or
                std.mem.eql(u8, s, "detailed");
            if (valid) {
                // share buffer is fine since alloc happens immediately after
                if (std.mem.eql(u8, s, "auto")) summary_str = "\"auto\"" else if (std.mem.eql(u8, s, "concise")) summary_str = "\"concise\"" else summary_str = "\"detailed\"";
            }
        };
    };
    return try std.fmt.allocPrint(allocator, "{{\"effort\":{s},\"summary\":{s}}}", .{ effort_str, summary_str });
}

fn renderResponsesMetadataEcho(allocator: std.mem.Allocator, root: std.json.ObjectMap) ![]const u8 {
    if (root.get("metadata")) |mv| if (mv == .object) {
        var buf = std.ArrayList(u8).empty;
        errdefer buf.deinit(allocator);
        try json_text.appendValue(allocator, &buf, mv);
        return try buf.toOwnedSlice(allocator);
    };
    return try allocator.dupe(u8, "{}");
}

/// Echoed-back fields that round out the OpenAI Responses envelope.
/// Owned by the caller (POST handler); freed after the final envelope is built.
const ResponseEcho = struct {
    // Pre-rendered JSON fragments (raw object/array text — caller owns).
    tools_json: []const u8 = "[]",
    tool_choice_json: []const u8 = "\"auto\"",
    text_json: []const u8 = "{\"format\":{\"type\":\"text\"}}",
    reasoning_json: []const u8 = "{\"effort\":null,\"summary\":null}",
    metadata_json: []const u8 = "{}",
    // Plain values; serialized inline.
    instructions: ?[]const u8 = null,
    truncation: []const u8 = "disabled",
    service_tier: []const u8 = "default",
    safety_identifier: ?[]const u8 = null,
    prompt_cache_key: ?[]const u8 = null,
    temperature: f32 = 1.0,
    top_p: f32 = 1.0,
    presence_penalty: f32 = 0.0,
    frequency_penalty: f32 = 0.0,
    top_logprobs: u32 = 0,
    parallel_tool_calls: bool = true,
    background: bool = false,
    max_output_tokens: ?u32 = null,
    max_tool_calls: ?u32 = null,
};

/// A measured usage block; `null` in `buildResponsesEnvelope` means "not measured yet", which OpenAI writes as
/// `"usage":null` until the terminal event.
const ResponsesUsage = struct {
    input_tokens: u32,
    output_tokens: u32,
    cached_input_tokens: u32,
    reasoning_output_tokens: u32,
};

/// Build the Responses envelope JSON body. Used for both the response.created
/// skeleton (in_progress, output:[]) and the final response.completed body.
/// Shape matches the OpenAI Responses API ResponseResource schema.
fn buildResponsesEnvelope(
    io: std.Io,
    allocator: std.mem.Allocator,
    esc_resp_id: []const u8,
    esc_model: []const u8,
    status_str: []const u8,
    output_json: []const u8,
    usage: ?ResponsesUsage,
    should_store: bool,
    prev_id: ?[]const u8,
    incomplete: bool,
    completed: bool,
    /// What became of a turn that ended inside its thought (`reply.thoughtDetailsField`); null = nothing to say.
    finish_details: ?[]const u8,
    /// A call the reply declined: named in `finish_details` before a thought's note (`reply.detailsField`).
    declined: ?reply_mod.Declined,
    echo: ResponseEcho,
    /// Iteration 1: timings extension. The Responses spec doesn't model
    /// per-stage timings, so we attach a sibling `timings` block at the
    /// envelope root with the same shape as /v1/chat/completions. Pass
    /// zeroes to omit the field (legacy callers stay shape-compatible).
    prefill_ns: u64,
    decode_ns: u64,
    tokenize_ns: u64,
    completion_tokens_for_timings: u32,
) ![]const u8 {
    var buf = std.ArrayList(u8).empty;
    errdefer buf.deinit(allocator);
    var num_buf: [32]u8 = undefined;
    // The timings block keeps its shape on the skeleton; only a measured usage block has counts to report.
    const input_tokens = if (usage) |u| u.input_tokens else 0;
    const cached_input_tokens = if (usage) |u| u.cached_input_tokens else 0;

    try buf.append(allocator, '{');
    try buf.appendSlice(allocator, "\"id\":");
    try buf.appendSlice(allocator, esc_resp_id);

    try buf.appendSlice(allocator, ",\"object\":\"response\",\"created_at\":");
    try buf.appendSlice(allocator, try std.fmt.bufPrint(&num_buf, "{d}", .{nowSecs(io)}));

    if (completed) {
        try buf.appendSlice(allocator, ",\"completed_at\":");
        try buf.appendSlice(allocator, try std.fmt.bufPrint(&num_buf, "{d}", .{nowSecs(io)}));
    } else {
        try buf.appendSlice(allocator, ",\"completed_at\":null");
    }

    try buf.appendSlice(allocator, ",\"status\":\"");
    try buf.appendSlice(allocator, status_str);
    try buf.append(allocator, '"');

    if (incomplete) {
        try buf.appendSlice(allocator, ",\"incomplete_details\":{\"reason\":\"max_output_tokens\"}");
    } else {
        try buf.appendSlice(allocator, ",\"incomplete_details\":null");
    }
    const details_field = try reply_mod.detailsField(allocator, "finish_details", declined, reply_mod.thoughtDetailsField("finish_details", finish_details));
    defer allocator.free(details_field);
    try buf.appendSlice(allocator, details_field);

    try buf.appendSlice(allocator, ",\"model\":");
    try buf.appendSlice(allocator, esc_model);

    if (prev_id) |pid| {
        const esc_pid = try jsonEscape(allocator, pid);
        defer allocator.free(esc_pid);
        try buf.appendSlice(allocator, ",\"previous_response_id\":");
        try buf.appendSlice(allocator, esc_pid);
    } else {
        try buf.appendSlice(allocator, ",\"previous_response_id\":null");
    }

    if (echo.instructions) |s| {
        const esc = try jsonEscape(allocator, s);
        defer allocator.free(esc);
        try buf.appendSlice(allocator, ",\"instructions\":");
        try buf.appendSlice(allocator, esc);
    } else {
        try buf.appendSlice(allocator, ",\"instructions\":null");
    }

    try buf.appendSlice(allocator, ",\"output\":");
    try buf.appendSlice(allocator, output_json);

    try buf.appendSlice(allocator, ",\"error\":null");

    try buf.appendSlice(allocator, ",\"tools\":");
    try buf.appendSlice(allocator, echo.tools_json);

    try buf.appendSlice(allocator, ",\"tool_choice\":");
    try buf.appendSlice(allocator, echo.tool_choice_json);

    try buf.appendSlice(allocator, ",\"truncation\":\"");
    try buf.appendSlice(allocator, echo.truncation);
    try buf.append(allocator, '"');

    try buf.appendSlice(allocator, ",\"parallel_tool_calls\":");
    try buf.appendSlice(allocator, if (echo.parallel_tool_calls) "true" else "false");

    try buf.appendSlice(allocator, ",\"text\":");
    try buf.appendSlice(allocator, echo.text_json);

    try buf.appendSlice(allocator, ",\"top_p\":");
    try buf.appendSlice(allocator, try std.fmt.bufPrint(&num_buf, "{d}", .{echo.top_p}));
    try buf.appendSlice(allocator, ",\"presence_penalty\":");
    try buf.appendSlice(allocator, try std.fmt.bufPrint(&num_buf, "{d}", .{echo.presence_penalty}));
    try buf.appendSlice(allocator, ",\"frequency_penalty\":");
    try buf.appendSlice(allocator, try std.fmt.bufPrint(&num_buf, "{d}", .{echo.frequency_penalty}));
    try buf.appendSlice(allocator, ",\"top_logprobs\":");
    try buf.appendSlice(allocator, try std.fmt.bufPrint(&num_buf, "{d}", .{echo.top_logprobs}));
    try buf.appendSlice(allocator, ",\"temperature\":");
    try buf.appendSlice(allocator, try std.fmt.bufPrint(&num_buf, "{d}", .{echo.temperature}));

    try buf.appendSlice(allocator, ",\"reasoning\":");
    try buf.appendSlice(allocator, echo.reasoning_json);

    if (usage) |u| {
        try buf.appendSlice(allocator, ",\"usage\":{\"input_tokens\":");
        try buf.appendSlice(allocator, try std.fmt.bufPrint(&num_buf, "{d}", .{u.input_tokens}));
        try buf.appendSlice(allocator, ",\"output_tokens\":");
        try buf.appendSlice(allocator, try std.fmt.bufPrint(&num_buf, "{d}", .{u.output_tokens}));
        try buf.appendSlice(allocator, ",\"total_tokens\":");
        try buf.appendSlice(allocator, try std.fmt.bufPrint(&num_buf, "{d}", .{u.input_tokens + u.output_tokens}));
        try buf.appendSlice(allocator, ",\"input_tokens_details\":{\"cached_tokens\":");
        try buf.appendSlice(allocator, try std.fmt.bufPrint(&num_buf, "{d}", .{u.cached_input_tokens}));
        try buf.appendSlice(allocator, "},\"output_tokens_details\":{\"reasoning_tokens\":");
        try buf.appendSlice(allocator, try std.fmt.bufPrint(&num_buf, "{d}", .{u.reasoning_output_tokens}));
        try buf.appendSlice(allocator, "}}");
    } else {
        try buf.appendSlice(allocator, ",\"usage\":null");
    }

    if (echo.max_output_tokens) |n| {
        try buf.appendSlice(allocator, ",\"max_output_tokens\":");
        try buf.appendSlice(allocator, try std.fmt.bufPrint(&num_buf, "{d}", .{n}));
    } else {
        try buf.appendSlice(allocator, ",\"max_output_tokens\":null");
    }

    if (echo.max_tool_calls) |n| {
        try buf.appendSlice(allocator, ",\"max_tool_calls\":");
        try buf.appendSlice(allocator, try std.fmt.bufPrint(&num_buf, "{d}", .{n}));
    } else {
        try buf.appendSlice(allocator, ",\"max_tool_calls\":null");
    }

    try buf.appendSlice(allocator, ",\"store\":");
    try buf.appendSlice(allocator, if (should_store) "true" else "false");

    try buf.appendSlice(allocator, ",\"background\":");
    try buf.appendSlice(allocator, if (echo.background) "true" else "false");

    {
        const esc = try jsonEscape(allocator, echo.service_tier);
        defer allocator.free(esc);
        try buf.appendSlice(allocator, ",\"service_tier\":");
        try buf.appendSlice(allocator, esc);
    }

    try buf.appendSlice(allocator, ",\"metadata\":");
    try buf.appendSlice(allocator, echo.metadata_json);

    if (echo.safety_identifier) |s| {
        const esc = try jsonEscape(allocator, s);
        defer allocator.free(esc);
        try buf.appendSlice(allocator, ",\"safety_identifier\":");
        try buf.appendSlice(allocator, esc);
    } else {
        try buf.appendSlice(allocator, ",\"safety_identifier\":null");
    }

    if (echo.prompt_cache_key) |s| {
        const esc = try jsonEscape(allocator, s);
        defer allocator.free(esc);
        try buf.appendSlice(allocator, ",\"prompt_cache_key\":");
        try buf.appendSlice(allocator, esc);
    } else {
        try buf.appendSlice(allocator, ",\"prompt_cache_key\":null");
    }

    // Iteration 1 timings extension. Reuses the chat-completions
    // formatter so any future field added there appears on Responses too
    // without a second touch point.
    const timings_obj = try formatTimingsObject(allocator, input_tokens, cached_input_tokens, completion_tokens_for_timings, prefill_ns, decode_ns, tokenize_ns);
    defer allocator.free(timings_obj);
    if (timings_obj.len > 0) {
        try buf.appendSlice(allocator, ",\"timings\":");
        try buf.appendSlice(allocator, timings_obj);
    }

    try buf.append(allocator, '}');
    return try buf.toOwnedSlice(allocator);
}

/// Emit output_item.added (type=reasoning) + reasoning_summary_part.added.
/// Pair with `emitResponsesReasoningEnd` after deltas are streamed.
fn emitResponsesReasoningStart(
    allocator: std.mem.Allocator,
    stream: *Conn,
    seq: *u64,
    output_index: u32,
    item_id: []const u8,
) !void {
    const esc_id = try jsonEscape(allocator, item_id);
    defer allocator.free(esc_id);
    {
        const item_added = try std.fmt.allocPrint(allocator,
            \\{{"type":"response.output_item.added","output_index":{d},"item":{{"type":"reasoning","id":{s},"summary":[]}}}}
        , .{ output_index, esc_id });
        defer allocator.free(item_added);
        try sendResponsesEvent(allocator, stream, seq, "response.output_item.added", item_added);
    }
    {
        const part_added = try std.fmt.allocPrint(allocator,
            \\{{"type":"response.reasoning_summary_part.added","item_id":{s},"output_index":{d},"summary_index":0,"part":{{"type":"summary_text","text":""}}}}
        , .{ esc_id, output_index });
        defer allocator.free(part_added);
        try sendResponsesEvent(allocator, stream, seq, "response.reasoning_summary_part.added", part_added);
    }
}

/// Whether output[] lists the reasoning item before the message: always, unless a stream opened the
/// reasoning item past the message (a thought re-opened after visible text), whose order it keeps.
fn responsesReasoningFirst(streamed_reasoning_index: ?u32, streamed_message_index: ?u32) bool {
    const r = streamed_reasoning_index orelse return true;
    const m = streamed_message_index orelse return true;
    return r < m;
}

/// Where the reasoning item opens: in turn, or past the message when a thought follows visible text.
fn reasoningItemIndex(live_output_index: u32, message_started: bool, message_index: u32) u32 {
    return if (message_started) message_index + 1 else live_output_index;
}

/// A reasoning delta into the response's one reasoning item, opened at its first delta and led by the
/// blank line that joins a later thought to an earlier one (`ThoughtJoin`).
fn emitResponsesReasoning(allocator: std.mem.Allocator, stream: *Conn, seq: *u64, id: *?[]u8, index: *u32, started: *bool, at: u32, join: *think_tags.ThoughtJoin, delta: []const u8) !void {
    if (delta.len == 0) return;
    if (!started.*) {
        id.* = try responses_mod.makeId(stream.io, allocator, "rs");
        index.* = at;
        try emitResponsesReasoningStart(allocator, stream, seq, at, id.*.?);
        started.* = true;
    }
    try emitResponsesReasoningDelta(allocator, stream, seq, index.*, id.*.?, join.lead(delta));
    try emitResponsesReasoningDelta(allocator, stream, seq, index.*, id.*.?, delta);
}

/// Visible text into the response's message item, opened at its first delta.
fn emitResponsesMessage(allocator: std.mem.Allocator, stream: *Conn, seq: *u64, id: *?[]u8, index: *u32, started: *bool, at: u32, text: []const u8) !void {
    if (!started.*) {
        id.* = try responses_mod.makeId(stream.io, allocator, "msg");
        index.* = at;
        try emitResponsesMessageStart(allocator, stream, seq, at, id.*.?);
        started.* = true;
    }
    try emitResponsesMessageDelta(allocator, stream, seq, index.*, id.*.?, text);
}

/// Emit a single reasoning_summary_text.delta event with the given chunk.
fn emitResponsesReasoningDelta(
    allocator: std.mem.Allocator,
    stream: *Conn,
    seq: *u64,
    output_index: u32,
    item_id: []const u8,
    delta_text: []const u8,
) !void {
    if (delta_text.len == 0) return;
    const esc_id = try jsonEscape(allocator, item_id);
    defer allocator.free(esc_id);
    const esc_delta = try jsonEscape(allocator, delta_text);
    defer allocator.free(esc_delta);
    const delta = try std.fmt.allocPrint(allocator,
        \\{{"type":"response.reasoning_summary_text.delta","item_id":{s},"output_index":{d},"summary_index":0,"delta":{s}}}
    , .{ esc_id, output_index, esc_delta });
    defer allocator.free(delta);
    try sendResponsesEvent(allocator, stream, seq, "response.reasoning_summary_text.delta", delta);
}

/// Emit reasoning_summary_text.done + reasoning_summary_part.done + output_item.done.
fn emitResponsesReasoningEnd(
    allocator: std.mem.Allocator,
    stream: *Conn,
    seq: *u64,
    output_index: u32,
    item_id: []const u8,
    full_text: []const u8,
) !void {
    const esc_id = try jsonEscape(allocator, item_id);
    defer allocator.free(esc_id);
    const esc_text = try jsonEscape(allocator, full_text);
    defer allocator.free(esc_text);
    {
        const done = try std.fmt.allocPrint(allocator,
            \\{{"type":"response.reasoning_summary_text.done","item_id":{s},"output_index":{d},"summary_index":0,"text":{s}}}
        , .{ esc_id, output_index, esc_text });
        defer allocator.free(done);
        try sendResponsesEvent(allocator, stream, seq, "response.reasoning_summary_text.done", done);
    }
    {
        const part_done = try std.fmt.allocPrint(allocator,
            \\{{"type":"response.reasoning_summary_part.done","item_id":{s},"output_index":{d},"summary_index":0,"part":{{"type":"summary_text","text":{s}}}}}
        , .{ esc_id, output_index, esc_text });
        defer allocator.free(part_done);
        try sendResponsesEvent(allocator, stream, seq, "response.reasoning_summary_part.done", part_done);
    }
    {
        const item_done = try std.fmt.allocPrint(allocator,
            \\{{"type":"response.output_item.done","output_index":{d},"item":{{"type":"reasoning","id":{s},"summary":[{{"type":"summary_text","text":{s}}}]}}}}
        , .{ output_index, esc_id, esc_text });
        defer allocator.free(item_done);
        try sendResponsesEvent(allocator, stream, seq, "response.output_item.done", item_done);
    }
}

/// Emit a full reasoning output item in one shot. Used when the entire
/// reasoning text is known up-front (non-streaming generation paths).
fn emitResponsesReasoningEvents(
    allocator: std.mem.Allocator,
    stream: *Conn,
    seq: *u64,
    output_index: u32,
    item_id: []const u8,
    reasoning_text: []const u8,
) !void {
    try emitResponsesReasoningStart(allocator, stream, seq, output_index, item_id);
    try emitResponsesReasoningDelta(allocator, stream, seq, output_index, item_id, reasoning_text);
    try emitResponsesReasoningEnd(allocator, stream, seq, output_index, item_id, reasoning_text);
}

/// Why the reply drops a call of its own (a call the request does not declare, arguments that are no object), or null.
fn responsesCallDropped(allocator: std.mem.Allocator, tools_val: ?std.json.Value, tc: tool_schema.ParsedToolCall) ?[]const u8 {
    if (!responsesToolExists(tools_val, tc.name)) return "undeclared tool call";
    if (!isJsonObjectString(allocator, tc.arguments)) return "tool call with non-object arguments";
    return null;
}

/// The items a response has streamed live, by reference: the thought and the text a call stands after are sent before it.
const LiveItems = struct {
    reasoning_id: *?[]u8,
    reasoning_index: *u32,
    reasoning_started: *bool,
    message_id: *?[]u8,
    message_index: *u32,
    message_started: *bool,
    live_output_index: *u32,
    join: *think_tags.ThoughtJoin,
    call_item_id: *?[]u8,
    call_item_index: *u32,
};

/// The keepalive of a tool request, which buffers its whole generation: while a call is being written, its item,
/// opened, and a `function_call_arguments.delta` that adds nothing to its arguments (`tool_progress`). The thought
/// and the text before the call are sent first, as the live path sends them, so the call opens at its own place.
fn beatFunctionCall(
    allocator: std.mem.Allocator,
    stream: *Conn,
    seq: *u64,
    progress: *tool_progress.Progress,
    live: LiveItems,
    buffered: []const u8,
    origin: reply_mod.Origin,
    tools_json: ?[]const u8,
    request_tools: ?std.json.Value,
) !void {
    // A WebSocket has liveness of its own.
    if (stream.ws_mode == null) {
        if (try progress.beat(allocator, stream.io, buffered, origin, tools_json, .{ .closed_thought_first = true })) |beat| {
            if (beat == .open) {
                const norm = try think_tags.normalizeEmbeddedThinkBlocks(origin.reading, allocator, buffered, origin.opens_think);
                defer if (norm) |n| allocator.free(n);
                const split = think_tags.splitThinkBlock(origin.reading, norm orelse buffered, true, origin.opens_think);
                if (split.reasoning_content) |reasoning| {
                    try emitResponsesReasoning(allocator, stream, seq, live.reasoning_id, live.reasoning_index, live.reasoning_started, reasoningItemIndex(live.live_output_index.*, live.message_started.*, live.message_index.*), live.join, reasoning);
                    if (live.reasoning_started.* and !live.message_started.*) live.live_output_index.* += 1;
                }
                const preamble = think_tags.visibleToolPreamble(split.content);
                if (preamble.len > 0) try emitResponsesMessage(allocator, stream, seq, live.message_id, live.message_index, live.message_started, live.live_output_index.*, preamble);
                live.call_item_index.* = live.live_output_index.* + @intFromBool(live.message_started.*);
                live.call_item_id.* = try responses_mod.makeId(stream.io, allocator, "fc");
                const o = progress.opened.?;
                try emitResponsesFunctionCallAdded(allocator, stream, seq, live.call_item_index.*, .{ .id = live.call_item_id.*.?, .call_id = o.id, .name = o.name, .namespace = responsesCallNamespace(request_tools, o.name), .arguments = "" });
            }
            try emitResponsesFunctionCallDelta(allocator, stream, seq, live.call_item_index.*, live.call_item_id.*.?, "");
            return;
        }
    }
    try beatStreamKeepalive(stream, .sse_comment);
}

/// Emit the SSE event sequence for a function_call output item: output_item.added,
/// function_call_arguments.delta (single full-args delta), .done, output_item.done.
fn emitResponsesFunctionCallEvents(allocator: std.mem.Allocator, stream: *Conn, seq: *u64, output_index: u32, call: responses_mod.CallItem) !void {
    try emitResponsesFunctionCallAdded(allocator, stream, seq, output_index, call);
    try emitResponsesFunctionCallRest(allocator, stream, seq, output_index, call);
}

/// A `response.output_item.added`/`.done` event carrying the call as its item.
fn sendResponsesCallItemEvent(allocator: std.mem.Allocator, stream: *Conn, seq: *u64, event: []const u8, output_index: u32, call: responses_mod.CallItem) !void {
    var buf = std.ArrayList(u8).empty;
    defer buf.deinit(allocator);
    try buf.print(allocator, "{{\"type\":\"{s}\",\"output_index\":{d},\"item\":", .{ event, output_index });
    try responses_mod.appendFunctionCallItem(allocator, &buf, call);
    try buf.append(allocator, '}');
    try sendResponsesEvent(allocator, stream, seq, event, buf.items);
}

/// The function_call item opening: `output_item.added` with its arguments empty.
fn emitResponsesFunctionCallAdded(allocator: std.mem.Allocator, stream: *Conn, seq: *u64, output_index: u32, call: responses_mod.CallItem) !void {
    var opened = call;
    opened.arguments = "";
    opened.status = "in_progress";
    try sendResponsesCallItemEvent(allocator, stream, seq, "response.output_item.added", output_index, opened);
}

/// A `function_call_arguments.delta` of the item (empty: nothing added to its arguments, which a client still counts
/// as an event).
fn emitResponsesFunctionCallDelta(allocator: std.mem.Allocator, stream: *Conn, seq: *u64, output_index: u32, fc_id: []const u8, delta_text: []const u8) !void {
    const esc_id = try jsonEscape(allocator, fc_id);
    defer allocator.free(esc_id);
    const esc_delta = try jsonEscape(allocator, delta_text);
    defer allocator.free(esc_delta);
    const delta = try std.fmt.allocPrint(allocator,
        \\{{"type":"response.function_call_arguments.delta","item_id":{s},"output_index":{d},"delta":{s}}}
    , .{ esc_id, output_index, esc_delta });
    defer allocator.free(delta);
    try sendResponsesEvent(allocator, stream, seq, "response.function_call_arguments.delta", delta);
}

/// What an opened function_call item still owes: its arguments as one delta, then `.done` and `output_item.done`.
fn emitResponsesFunctionCallRest(allocator: std.mem.Allocator, stream: *Conn, seq: *u64, output_index: u32, call: responses_mod.CallItem) !void {
    const esc_id = try jsonEscape(allocator, call.id);
    defer allocator.free(esc_id);
    const esc_args = try jsonEscape(allocator, call.arguments);
    defer allocator.free(esc_args);
    try emitResponsesFunctionCallDelta(allocator, stream, seq, output_index, call.id, call.arguments);
    {
        const done = try std.fmt.allocPrint(allocator,
            \\{{"type":"response.function_call_arguments.done","item_id":{s},"output_index":{d},"arguments":{s}}}
        , .{ esc_id, output_index, esc_args });
        defer allocator.free(done);
        try sendResponsesEvent(allocator, stream, seq, "response.function_call_arguments.done", done);
    }
    try sendResponsesCallItemEvent(allocator, stream, seq, "response.output_item.done", output_index, call);
}

/// Emit output_item.added (type=message) + content_part.added.
/// Pair with `emitResponsesMessageEnd` after output_text.delta events stream.
fn emitResponsesMessageStart(
    allocator: std.mem.Allocator,
    stream: *Conn,
    seq: *u64,
    output_index: u32,
    item_id: []const u8,
) !void {
    const esc_id = try jsonEscape(allocator, item_id);
    defer allocator.free(esc_id);
    {
        const item_added = try std.fmt.allocPrint(allocator,
            \\{{"type":"response.output_item.added","output_index":{d},"item":{{"type":"message","id":{s},"role":"assistant","status":"in_progress","content":[]}}}}
        , .{ output_index, esc_id });
        defer allocator.free(item_added);
        try sendResponsesEvent(allocator, stream, seq, "response.output_item.added", item_added);
    }
    {
        const part_added = try std.fmt.allocPrint(allocator,
            \\{{"type":"response.content_part.added","item_id":{s},"output_index":{d},"content_index":0,"part":{{"type":"output_text","text":"","annotations":[]}}}}
        , .{ esc_id, output_index });
        defer allocator.free(part_added);
        try sendResponsesEvent(allocator, stream, seq, "response.content_part.added", part_added);
    }
}

/// Emit a single output_text.delta event for an in-progress message.
fn emitResponsesMessageDelta(
    allocator: std.mem.Allocator,
    stream: *Conn,
    seq: *u64,
    output_index: u32,
    item_id: []const u8,
    delta_text: []const u8,
) !void {
    if (delta_text.len == 0) return;
    const esc_id = try jsonEscape(allocator, item_id);
    defer allocator.free(esc_id);
    const esc_delta = try jsonEscape(allocator, delta_text);
    defer allocator.free(esc_delta);
    const delta = try std.fmt.allocPrint(allocator,
        \\{{"type":"response.output_text.delta","item_id":{s},"output_index":{d},"content_index":0,"delta":{s}}}
    , .{ esc_id, output_index, esc_delta });
    defer allocator.free(delta);
    try sendResponsesEvent(allocator, stream, seq, "response.output_text.delta", delta);
}

/// Emit output_text.done + content_part.done + output_item.done.
fn emitResponsesMessageEnd(
    allocator: std.mem.Allocator,
    stream: *Conn,
    seq: *u64,
    output_index: u32,
    item_id: []const u8,
    full_text: []const u8,
) !void {
    const esc_id = try jsonEscape(allocator, item_id);
    defer allocator.free(esc_id);
    const esc_text = try jsonEscape(allocator, full_text);
    defer allocator.free(esc_text);
    {
        const done = try std.fmt.allocPrint(allocator,
            \\{{"type":"response.output_text.done","item_id":{s},"output_index":{d},"content_index":0,"text":{s}}}
        , .{ esc_id, output_index, esc_text });
        defer allocator.free(done);
        try sendResponsesEvent(allocator, stream, seq, "response.output_text.done", done);
    }
    {
        const part_done = try std.fmt.allocPrint(allocator,
            \\{{"type":"response.content_part.done","item_id":{s},"output_index":{d},"content_index":0,"part":{{"type":"output_text","text":{s},"annotations":[]}}}}
        , .{ esc_id, output_index, esc_text });
        defer allocator.free(part_done);
        try sendResponsesEvent(allocator, stream, seq, "response.content_part.done", part_done);
    }
    {
        const item_done = try std.fmt.allocPrint(allocator,
            \\{{"type":"response.output_item.done","output_index":{d},"item":{{"type":"message","id":{s},"role":"assistant","status":"completed","content":[{{"type":"output_text","text":{s},"annotations":[]}}]}}}}
        , .{ output_index, esc_id, esc_text });
        defer allocator.free(item_done);
        try sendResponsesEvent(allocator, stream, seq, "response.output_item.done", item_done);
    }
}

/// Emit a full message output item in one shot. Used when the entire visible
/// text is known up-front (non-streaming generation paths).
fn emitResponsesMessageEvents(
    allocator: std.mem.Allocator,
    stream: *Conn,
    seq: *u64,
    output_index: u32,
    item_id: []const u8,
    text: []const u8,
) !void {
    try emitResponsesMessageStart(allocator, stream, seq, output_index, item_id);
    try emitResponsesMessageDelta(allocator, stream, seq, output_index, item_id, text);
    try emitResponsesMessageEnd(allocator, stream, seq, output_index, item_id, text);
}

const KeepIn = union(enum) { store: *responses_mod.ResponseStore, caller: *?*responses_mod.StoredResponse };

/// Persist a finished response into `into`. The stored history is
/// the input messages plus a non-loop-cut assistant turn, deep-copied into
/// the entry's arena so it stays valid across requests.
fn storeResponse(
    io: std.Io,
    gpa: std.mem.Allocator,
    into: KeepIn,
    resp_id: []const u8,
    model_name: []const u8,
    status_str: []const u8,
    body_json: []const u8,
    input_messages: []const chat_mod.Message,
    visible_text: []const u8,
    reasoning_text: ?[]const u8,
    tool_calls: ?[]const chat_mod.ToolCall,
    finish_details: ?[]const u8,
) !void {
    var committed = false;
    const sr = try gpa.create(responses_mod.StoredResponse);
    errdefer if (!committed) gpa.destroy(sr);
    var arena = std.heap.ArenaAllocator.init(gpa);
    errdefer if (!committed) arena.deinit();
    const a = arena.allocator();

    // Keep the response retrievable, but never replay a loop-cut assistant turn.
    const keep_assistant = shouldParseToolCalls(finish_details);

    // Deep-copy input messages.
    const total_msgs = input_messages.len + @intFromBool(keep_assistant);
    const history = try a.alloc(chat_mod.Message, total_msgs);
    for (input_messages, 0..) |m, i| {
        history[i] = .{
            .role = try a.dupe(u8, m.role),
            .content = try a.dupe(u8, m.content),
            .reasoning_content = if (m.reasoning_content) |rc| try a.dupe(u8, rc) else null,
            .tool_call_id = if (m.tool_call_id) |tid| try a.dupe(u8, tid) else null,
            .tool_calls = if (m.tool_calls) |tcs| blk: {
                const copied = try a.alloc(chat_mod.ToolCall, tcs.len);
                for (tcs, 0..) |tc, j| copied[j] = .{
                    .id = try a.dupe(u8, tc.id),
                    .name = try a.dupe(u8, tc.name),
                    .arguments = try a.dupe(u8, tc.arguments),
                };
                break :blk copied;
            } else null,
            // images: not preserved across requests (would require deep-copying pixel buffers).
            .images = null,
        };
    }
    if (keep_assistant) {
        const assistant_content = (try think_tags.withoutLead(a, visible_text)) orelse try a.dupe(u8, visible_text);
        const assistant_reasoning: ?[]const u8 = if (reasoning_text) |rt| blk: {
            if (try think_tags.withoutLead(a, rt)) |bare| break :blk if (bare.len > 0) bare else null;
            break :blk try a.dupe(u8, rt);
        } else null;

        var assistant_tool_calls: ?[]chat_mod.ToolCall = null;
        if (tool_calls) |tcs| if (tcs.len > 0) {
            const arr = try a.alloc(chat_mod.ToolCall, tcs.len);
            for (tcs, 0..) |tc, i| {
                arr[i] = .{
                    .id = try a.dupe(u8, tc.id),
                    .name = try a.dupe(u8, tc.name),
                    .arguments = try a.dupe(u8, tc.arguments),
                };
            }
            assistant_tool_calls = arr;
        };

        history[total_msgs - 1] = .{
            .role = try a.dupe(u8, "assistant"),
            .content = assistant_content,
            .reasoning_content = assistant_reasoning,
            .tool_calls = assistant_tool_calls,
        };
    }

    sr.* = .{
        .id = try a.dupe(u8, resp_id),
        .created_at = nowSecs(io),
        .model = try a.dupe(u8, model_name),
        .status = try a.dupe(u8, status_str),
        .body_json = try a.dupe(u8, body_json),
        .history = history,
        .arena = arena,
    };
    committed = true;
    errdefer sr.deinit();

    switch (into) {
        .store => |store| try store.put(sr),
        .caller => |k| k.* = sr,
    }
}

test "responsesToolExists validates Responses function tool names" {
    const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator,
        \\[{"type":"function","name":"smartSearch","parameters":{}},{"type":"web_search"}]
    , .{});
    defer parsed.deinit();

    try testing.expect(responsesToolExists(parsed.value, "smartSearch"));
    try testing.expect(!responsesToolExists(parsed.value, "cruise_cards"));
}

const namespaced_tools =
    \\[{"type":"function","name":"exec_command","parameters":{"type":"object"}},
    \\ {"type":"namespace","name":"multi_agent_v1","description":"Sub-agents.","tools":[{"type":"function","name":"close_agent","parameters":{"type":"object","properties":{"target":{"type":"string"}}}}]}]
;

test "a call to a namespace member names its namespace; a top-level call and an undeclared name name none" {
    const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, namespaced_tools, .{});
    defer parsed.deinit();
    try testing.expectEqualStrings("multi_agent_v1", responsesCallNamespace(parsed.value, "close_agent").?);
    try testing.expectEqual(@as(?[]const u8, null), responsesCallNamespace(parsed.value, "exec_command"));
    try testing.expectEqual(@as(?[]const u8, null), responsesCallNamespace(parsed.value, "spawn_agent"));
    try testing.expect(responsesToolExists(parsed.value, "close_agent"));
    try testing.expect(!responsesToolExists(parsed.value, "spawn_agent"));
}

test "a namespaced call is the same item on the stream as in the envelope, opened and done" {
    const a = testing.allocator;
    var wire: http_conn.TestWire = undefined;
    try wire.init();
    defer wire.deinit();
    var seq: u64 = 0;
    const call: responses_mod.CallItem = .{ .id = "fc_1", .call_id = "call_1", .name = "close_agent", .namespace = "multi_agent_v1", .arguments = "{\"target\":\"a\"}" };
    try emitResponsesFunctionCallEvents(a, &wire.conn, &seq, 3, call);
    var buf: [4096]u8 = undefined;
    const raw = wire.read(&buf);

    var envelope = std.ArrayList(u8).empty;
    defer envelope.deinit(a);
    try responses_mod.appendFunctionCallItem(a, &envelope, call);
    const done = try std.fmt.allocPrint(a, "\"type\":\"response.output_item.done\",\"output_index\":3,\"item\":{s},\"sequence_number\":", .{envelope.items});
    defer a.free(done);
    try testing.expect(std.mem.indexOf(u8, raw, done) != null);

    // The opening carries the namespace too, with its arguments empty.
    const opened = "\"type\":\"response.output_item.added\",\"output_index\":3,\"item\":{\"type\":\"function_call\",\"id\":\"fc_1\",\"call_id\":\"call_1\",\"name\":\"close_agent\",\"namespace\":\"multi_agent_v1\",\"arguments\":\"\",\"status\":\"in_progress\"},\"sequence_number\":";
    try testing.expect(std.mem.indexOf(u8, raw, opened) != null);
}

test "a call opened early on a keepalive names its namespace" {
    const a = testing.allocator;
    var wire: http_conn.TestWire = undefined;
    try wire.init();
    defer wire.deinit();
    var progress: tool_progress.Progress = .{};
    defer progress.deinit(a);
    const parsed = try std.json.parseFromSlice(std.json.Value, a, namespaced_tools, .{});
    defer parsed.deinit();
    const flat = try responses_mod.buildToolsJson(a, parsed.value.array);
    defer a.free(flat);
    var seq: u64 = 0;
    var reasoning_id: ?[]u8 = null;
    var reasoning_index: u32 = 0;
    var reasoning_started = false;
    var message_id: ?[]u8 = null;
    defer if (message_id) |id| a.free(id);
    var message_index: u32 = 0;
    var message_started = false;
    var live_output_index: u32 = 0;
    var join: think_tags.ThoughtJoin = .{};
    var call_item_id: ?[]u8 = null;
    defer if (call_item_id) |id| a.free(id);
    var call_item_index: u32 = 0;
    const live: LiveItems = .{
        .reasoning_id = &reasoning_id,
        .reasoning_index = &reasoning_index,
        .reasoning_started = &reasoning_started,
        .message_id = &message_id,
        .message_index = &message_index,
        .message_started = &message_started,
        .live_output_index = &live_output_index,
        .join = &join,
        .call_item_id = &call_item_id,
        .call_item_index = &call_item_index,
    };
    const writing = "<tool_call>\n<function=close_agent>\n<parameter=target>\nagent-1\n";
    try beatFunctionCall(a, &wire.conn, &seq, &progress, live, writing, .{ .reading = .text, .dialect = null }, flat, parsed.value);
    var buf: [4096]u8 = undefined;
    const raw = wire.read(&buf);
    try testing.expect(std.mem.indexOf(u8, raw, "\"type\":\"function_call\",\"id\":\"") != null);
    try testing.expect(std.mem.indexOf(u8, raw, "\"name\":\"close_agent\",\"namespace\":\"multi_agent_v1\",\"arguments\":\"\",\"status\":\"in_progress\"") != null);
}

test "the response echoes a namespace tool with its member functions" {
    const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, namespaced_tools, .{});
    defer parsed.deinit();
    const echo = try renderResponsesToolsEcho(testing.allocator, parsed.value);
    defer testing.allocator.free(echo);
    const got = try std.json.parseFromSlice(std.json.Value, testing.allocator, echo, .{});
    defer got.deinit();
    const items = got.value.array.items;
    try testing.expectEqual(@as(usize, 2), items.len);
    try testing.expectEqualStrings("namespace", items[1].object.get("type").?.string);
    try testing.expectEqualStrings("multi_agent_v1", items[1].object.get("name").?.string);
    const members = items[1].object.get("tools").?.array.items;
    try testing.expectEqual(@as(usize, 1), members.len);
    try testing.expectEqualStrings("close_agent", members[0].object.get("name").?.string);
}

test "buildResponsesJsonInstruction scopes schema prompt when tools are active" {
    const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator,
        \\{"type":"object","properties":{"blocks":{"type":"array"}},"required":["blocks"]}
    , .{});
    defer parsed.deinit();

    const with_tools = try buildResponsesJsonInstruction(testing.allocator, parsed.value, true);
    defer testing.allocator.free(with_tools);
    try testing.expect(std.mem.indexOf(u8, with_tools, "If you answer without calling a function") != null);
    try testing.expect(std.mem.indexOf(u8, with_tools, "function call is needed") != null);
    try testing.expect(std.mem.indexOf(u8, with_tools, "\"blocks\"") != null);

    const without_tools = try buildResponsesJsonInstruction(testing.allocator, parsed.value, false);
    defer testing.allocator.free(without_tools);
    try testing.expect(std.mem.indexOf(u8, without_tools, "Respond with valid JSON only") != null);
    try testing.expect(std.mem.indexOf(u8, without_tools, "without calling a function") == null);
}

test "shouldInjectResponsesJsonInstruction skips required tool turns" {
    try testing.expect(!shouldInjectResponsesJsonInstruction(false, false, null));
    try testing.expect(shouldInjectResponsesJsonInstruction(true, false, null));
    try testing.expect(shouldInjectResponsesJsonInstruction(true, true, null));
    try testing.expect(!shouldInjectResponsesJsonInstruction(true, true, "required"));
}

test "Responses history omits loop cuts while retaining the response and input" {
    var store = responses_mod.ResponseStore.init(testing.io, testing.allocator, 8);
    defer store.deinit();
    const messages = [_]chat_mod.Message{.{ .role = "user", .content = "hi" }};
    const calls = [_]chat_mod.ToolCall{.{ .id = "call_1", .name = "writeFile", .arguments = "{}" }};
    try storeResponse(testing.io, testing.allocator, .{ .store = &store }, "loop", "model", "completed", "{\"status\":\"completed\"}", &messages, "loop fragment", "repeated thought", &calls, "repetition_loop");
    const stored = store.acquire("loop").?;
    defer store.release(stored);
    try testing.expectEqualStrings("completed", stored.status);
    try testing.expectEqualStrings("{\"status\":\"completed\"}", stored.body_json);
    try testing.expectEqual(@as(usize, 1), stored.history.len);
    try testing.expectEqualStrings("user", stored.history[0].role);
    try testing.expectEqualStrings("hi", stored.history[0].content);

    // A continuation keeps earlier input and its healthy assistant output.
    try storeResponse(testing.io, testing.allocator, .{ .store = &store }, "next", "model", "completed", "{}", stored.history, "answer", null, null, null);
    const next = store.acquire("next").?;
    defer store.release(next);
    try testing.expectEqual(@as(usize, 2), next.history.len);
    try testing.expectEqualStrings("hi", next.history[0].content);
    try testing.expectEqualStrings("answer", next.history[1].content);
}

test "Responses: a stored chain and an input replay render the same Qwen prompt" {
    var store = responses_mod.ResponseStore.init(testing.io, testing.allocator, 8);
    defer store.deinit();
    const a = testing.allocator;
    const calls = [_]chat_mod.ToolCall{.{ .id = "c1", .name = "lookup", .arguments = "{\"id\":1}" }};
    const first = [_]chat_mod.Message{.{ .role = "user", .content = "compare" }};
    try storeResponse(testing.io, a, .{ .store = &store }, "r1", "model", "completed", "{}", &first, "", "inspect it", &calls, null);
    const stored = store.acquire("r1").?;
    defer store.release(stored);

    const out = try std.json.parseFromSlice(std.json.Value, a,
        \\[{"type":"function_call_output","call_id":"c1","output":"done"}]
    , .{});
    defer out.deinit();
    var chained = try responses_mod.parseInput(a, out.value, null, stored.history, null, .{});
    defer chained.deinit();

    const replay = try std.json.parseFromSlice(std.json.Value, a,
        \\[{"role":"user","content":"compare"},
        \\ {"type":"reasoning","summary":[{"type":"summary_text","text":"inspect it"}]},
        \\ {"type":"function_call","call_id":"c1","name":"lookup","arguments":"{\"id\":1}"},
        \\ {"type":"function_call_output","call_id":"c1","output":"done"}]
    , .{});
    defer replay.deinit();
    var replayed = try responses_mod.parseInput(a, replay.value, null, null, null, .{});
    defer replayed.deinit();

    const by_chain = try renderQwenForResponsesTest(a, chained.messages.items);
    defer a.free(by_chain);
    const by_replay = try renderQwenForResponsesTest(a, replayed.messages.items);
    defer a.free(by_replay);
    try testing.expectEqualStrings(by_replay, by_chain);
    try testing.expect(std.mem.indexOf(u8, by_chain, "inspect it") != null);
}

test "Responses history keeps reasoning as reasoning_content, as an input replay does" {
    var store = responses_mod.ResponseStore.init(testing.io, testing.allocator, 8);
    defer store.deinit();
    const messages = [_]chat_mod.Message{
        .{ .role = "user", .content = "hi" },
        .{ .role = "assistant", .content = "", .reasoning_content = "replayed thought" },
    };
    try storeResponse(testing.io, testing.allocator, .{ .store = &store }, "r1", "model", "completed", "{}", &messages, "answer", "fresh thought", null, null);
    const stored = store.acquire("r1").?;
    defer store.release(stored);
    try testing.expectEqual(@as(usize, 3), stored.history.len);
    try testing.expectEqualStrings("replayed thought", stored.history[1].reasoning_content.?);
    try testing.expectEqualStrings("answer", stored.history[2].content);
    try testing.expectEqualStrings("fresh thought", stored.history[2].reasoning_content.?);
}

fn responsesReasoningTokenCount(
    allocator: std.mem.Allocator,
    tok: *const tokenizer_mod.Tokenizer,
    reading: think_tags.Reading,
    opens_think: bool,
    generated: []const u32,
    reasoning_text: ?[]const u8,
) u32 {
    const rt = reasoning_text orelse return 0;
    if (rt.len == 0) return 0;
    const count = generation_stream.reasoningTokens(allocator, tok, reading, opens_think, generated, rt) catch return 0;
    return @intCast(count);
}

test "responsesReasoningTokenCount counts generated tokens rather than re-encoding merged text" {
    const a = testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    var tok = try tokenizer_mod.byteTokenizerForTests(a, arena_state.allocator(), &.{ "<think>", "</think>" });
    defer tokenizer_mod.deinitTestTokenizer(&tok);
    try tok.vocab.put("ab", 300);
    try tok.id_to_token.put(300, "ab");
    try tok.merge_ranks.put(.{ .left = "a", .right = "b" }, 0);
    try tok.vocab.put("cd", 301);
    try tok.id_to_token.put(301, "cd");
    try tok.merge_ranks.put(.{ .left = "c", .right = "d" }, 1);
    const open_id = tok.special_tokens.get("<think>").?;
    const close_id = tok.special_tokens.get("</think>").?;
    const reading = think_tags.readingOf(&tok);
    // Model wrote 'a' and 'b' apart (2 tokens), while tok.encode("ab") merges them into 1.
    try testing.expectEqual(@as(u32, 2), responsesReasoningTokenCount(a, &tok, reading, false, &.{ open_id, 'a', 'b', close_id, 'x' }, "ab"));
    // Multi-thought turn joined by "\n\n" counts all 4 split generated tokens, never merging or billing "\n\n".
    try testing.expectEqual(@as(u32, 4), responsesReasoningTokenCount(a, &tok, reading, false, &.{ open_id, 'a', 'b', close_id, 'm', open_id, 'c', 'd', close_id }, "ab\n\ncd"));
}

test "storeResponse strips structural tag leads from stored history" {
    const a = testing.allocator;
    const lead = think_tags.Reading.call_token.lead();
    var store = responses_mod.ResponseStore.init(testing.io, a, 8);
    defer store.deinit();
    const messages = [_]chat_mod.Message{.{ .role = "user", .content = "hi" }};
    const visible = try std.mem.concat(a, u8, &.{ "answer ", lead, "<think> text" });
    defer a.free(visible);
    const reasoning = try std.mem.concat(a, u8, &.{ "plan ", lead, "<tool_call> quote" });
    defer a.free(reasoning);
    try storeResponse(testing.io, a, .{ .store = &store }, "r1", "model", "completed", "{}", &messages, visible, reasoning, null, null);
    const stored = store.acquire("r1").?;
    defer store.release(stored);
    try testing.expectEqualStrings("answer <think> text", stored.history[1].content);
    try testing.expectEqualStrings("plan <tool_call> quote", stored.history[1].reasoning_content.?);

    try storeResponse(testing.io, a, .{ .store = &store }, "r2", "model", "completed", "{}", &messages, "ok", lead, null, null);
    const stored2 = store.acquire("r2").?;
    defer store.release(stored2);
    try testing.expect(stored2.history[1].reasoning_content == null);

    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    var tok = try tokenizer_mod.byteTokenizerForTests(a, arena_state.allocator(), &.{ "<think>", "</think>", "<tool_call>" });
    defer tokenizer_mod.deinitTestTokenizer(&tok);
    const open_id = tok.special_tokens.get("<think>").?;
    const close_id = tok.special_tokens.get("</think>").?;
    const call_id = tok.special_tokens.get("<tool_call>").?;
    const reading = think_tags.readingOf(&tok);
    const generated = [_]u32{ open_id, 'a', 'b', call_id, close_id };
    const rtext = try std.mem.concat(a, u8, &.{ "ab", lead, "<tool_call>" });
    defer a.free(rtext);
    try testing.expectEqual(@as(u32, 3), responsesReasoningTokenCount(a, &tok, reading, false, &generated, rtext));
    try testing.expectEqual(@as(u32, 0), responsesReasoningTokenCount(a, &tok, reading, false, &generated, lead));
}

test "deinitGlobalResponseStore frees stored responses" {
    initGlobalResponseStore(testing.io, testing.allocator);
    defer deinitGlobalResponseStore();
    const messages = [_]chat_mod.Message{.{ .role = "user", .content = "hi" }};
    try storeResponse(testing.io, testing.allocator, .{ .store = responseStore() }, "resp_test", "sushi", "completed", "{}", &messages, "hello", null, null, null);
    responseStore().release(responseStore().acquire("resp_test").?);
    deinitGlobalResponseStore();
    try testing.expect(global_response_store == null);
}

test "isJsonObjectString only accepts JSON objects" {
    try testing.expect(isJsonObjectString(testing.allocator, "{\"destination\":\"CARIBBEAN\"}"));
    try testing.expect(!isJsonObjectString(testing.allocator, "[]"));
    try testing.expect(!isJsonObjectString(testing.allocator, "not-json"));
}

test "a responses disconnect is never stored" {
    try std.testing.expect(!responsesStoresFinish("client_disconnect", true));
    try std.testing.expect(!responsesStoresFinish("client_disconnect", false));
    try std.testing.expect(responsesStoresFinish("stop", true));
    try std.testing.expect(!responsesStoresFinish("length", false));
}

test "Responses output order: a reasoning item streamed past the message stays after it" {
    try std.testing.expect(responsesReasoningFirst(null, null));
    try std.testing.expect(responsesReasoningFirst(0, 1));
    try std.testing.expect(responsesReasoningFirst(0, null));
    try std.testing.expect(responsesReasoningFirst(null, 0));
    try std.testing.expect(!responsesReasoningFirst(reasoningItemIndex(0, true, 0), 0));
}

test "a Responses reply with a call carries the text before it as a message item" {
    const a = testing.allocator;
    const tools = try std.json.parseFromSlice(std.json.Value, a,
        \\[{"type":"function","name":"lookup","parameters":{"type":"object"}}]
    , .{});
    defer tools.deinit();
    const declared = [_]tool_schema.ParsedToolCall{.{ .name = "lookup", .arguments = "{\"id\":1}" }};
    const undeclared = [_]tool_schema.ParsedToolCall{.{ .name = "other", .arguments = "{}" }};
    const not_object = [_]tool_schema.ParsedToolCall{.{ .name = "lookup", .arguments = "[1]" }};
    try testing.expectEqualStrings("I will look it up.", responsesMessageText(.text, false, a, tools.value, &declared, "I will look it up.", "I will look it up.").?);
    try testing.expect(responsesMessageText(.text, false, a, tools.value, &declared, " \n", " \n") == null);
    try testing.expect(responsesMessageText(.text, false, a, tools.value, &declared, "", "") == null);
    // Without a surviving call the item is the reply, empty or not.
    try testing.expectEqualStrings("", responsesMessageText(.text, false, a, tools.value, null, "", "").?);
    try testing.expectEqualStrings("Done.", responsesMessageText(.text, false, a, tools.value, null, "Done.", "Done.").?);
    try testing.expectEqualStrings("Done.", responsesMessageText(.text, false, a, tools.value, &undeclared, "Done.", "Done.").?);
    try testing.expectEqualStrings("Done.", responsesMessageText(.text, false, a, tools.value, &not_object, "Done.", "Done.").?);
}

test "a Responses output replayed as input renders the prompt its stored chain does, a call's preamble included" {
    var store = responses_mod.ResponseStore.init(testing.io, testing.allocator, 8);
    defer store.deinit();
    const a = testing.allocator;
    const tools = try std.json.parseFromSlice(std.json.Value, a,
        \\[{"type":"function","name":"lookup","parameters":{"type":"object"}}]
    , .{});
    defer tools.deinit();
    const parsed = [_]tool_schema.ParsedToolCall{.{ .name = "lookup", .arguments = "{\"id\":1}" }};
    const text = responsesMessageText(.text, false, a, tools.value, &parsed, "I will look it up.", "I will look it up.").?;
    const calls = [_]chat_mod.ToolCall{.{ .id = "c1", .name = "lookup", .arguments = "{\"id\":1}" }};
    const first = [_]chat_mod.Message{.{ .role = "user", .content = "compare" }};
    try storeResponse(testing.io, a, .{ .store = &store }, "r1", "model", "completed", "{}", &first, text, "inspect it", &calls, null);
    const stored = store.acquire("r1").?;
    defer store.release(stored);
    const out = try std.json.parseFromSlice(std.json.Value, a,
        \\[{"type":"function_call_output","call_id":"c1","output":"done"}]
    , .{});
    defer out.deinit();
    var chained = try responses_mod.parseInput(a, out.value, null, stored.history, null, .{});
    defer chained.deinit();
    const replay_json = try std.fmt.allocPrint(a,
        \\[{{"role":"user","content":"compare"}},
        \\ {{"type":"reasoning","summary":[{{"type":"summary_text","text":"inspect it"}}]}},
        \\ {{"type":"message","role":"assistant","content":[{{"type":"output_text","text":"{s}"}}]}},
        \\ {{"type":"function_call","call_id":"c1","name":"lookup","arguments":"{{\"id\":1}}"}},
        \\ {{"type":"function_call_output","call_id":"c1","output":"done"}}]
    , .{text});
    defer a.free(replay_json);
    const replay = try std.json.parseFromSlice(std.json.Value, a, replay_json, .{});
    defer replay.deinit();
    var replayed = try responses_mod.parseInput(a, replay.value, null, null, null, .{});
    defer replayed.deinit();
    const by_chain = try renderQwenForResponsesTest(a, chained.messages.items);
    defer a.free(by_chain);
    const by_replay = try renderQwenForResponsesTest(a, replayed.messages.items);
    defer a.free(by_replay);
    try testing.expectEqualStrings(by_replay, by_chain);
}

test "a text.format chain through previous_response_id carries one JSON instruction, and each turn's prompt extends the last" {
    var store = responses_mod.ResponseStore.init(testing.io, testing.allocator, 8);
    defer store.deinit();
    const a = testing.allocator;
    var allocs = std.ArrayList([]const u8).empty;
    defer {
        for (allocs.items) |s| a.free(s);
        allocs.deinit(a);
    }
    const instruction = try buildResponsesJsonInstruction(a, null, false);
    try allocs.append(a, instruction);
    for ([_]?[]const u8{ "Be terse.", null }) |instructions| {
        const in1 = try std.json.parseFromSlice(std.json.Value, a, "[{\"role\":\"user\",\"content\":\"give me json\"}]", .{});
        defer in1.deinit();
        var t1 = try responses_mod.parseInput(a, in1.value, instructions, null, null, .{});
        defer t1.deinit();
        const m1 = try withJsonInstruction(a, t1.messages.items, instruction, &allocs);
        defer a.free(m1);
        const p1 = try renderQwenForResponsesTest(a, m1);
        defer a.free(p1);
        try storeResponse(testing.io, a, .{ .store = &store }, "r1", "model", "completed", "{}", t1.messages.items, "{\"a\":1}", null, null, null);
        const in2 = try std.json.parseFromSlice(std.json.Value, a, "[{\"role\":\"user\",\"content\":\"again\"}]", .{});
        defer in2.deinit();
        const r1 = store.acquire("r1").?;
        defer store.release(r1);
        var t2 = try responses_mod.parseInput(a, in2.value, null, r1.history, null, .{});
        defer t2.deinit();
        const m2 = try withJsonInstruction(a, t2.messages.items, instruction, &allocs);
        defer a.free(m2);
        try testing.expectEqual(@as(usize, 1), std.mem.count(u8, m2[0].content, instruction));
        const p2 = try renderQwenForResponsesTest(a, m2);
        defer a.free(p2);
        try testing.expect(std.mem.startsWith(u8, p2, p1[0..std.mem.lastIndexOf(u8, p1, "<|im_start|>assistant").?]));
    }
}

test "a Responses envelope names the call a reply declined, ahead of a thought's note, and says nothing when none was" {
    const a = testing.allocator;
    const named: reply_mod.Declined = .{ .name = try a.dupe(u8, "read_file") };
    defer named.deinit(a);
    const Case = struct { details: ?[]const u8, declined: ?reply_mod.Declined, want: ?[]const u8 };
    const cases = [_]Case{
        .{ .details = null, .declined = null, .want = null },
        .{ .details = reply_mod.thought_continued, .declined = null, .want = "continued_after_thought" },
        .{ .details = null, .declined = named, .want = "tool_call_cut" },
        .{ .details = reply_mod.thought_continued, .declined = named, .want = "tool_call_cut" },
    };
    for (cases) |c| {
        const envelope = try buildResponsesEnvelope(testing.io, a, "\"resp_1\"", "\"m\"", "completed", "[]", .{ .input_tokens = 1, .output_tokens = 1, .cached_input_tokens = 0, .reasoning_output_tokens = 0 }, false, null, false, true, c.details, c.declined, .{}, 0, 0, 0, 0);
        defer a.free(envelope);
        errdefer std.debug.print("envelope: {s}\n", .{envelope});
        const parsed = try std.json.parseFromSlice(std.json.Value, a, envelope, .{});
        defer parsed.deinit();
        const details = parsed.value.object.get("finish_details") orelse {
            try testing.expect(c.want == null);
            continue;
        };
        try testing.expectEqualStrings(c.want.?, details.object.get("type").?.string);
        if (c.declined != null) try testing.expectEqualStrings("read_file", details.object.get("name").?.string);
    }
}

test "tool stream: a Responses call that buffers for 23 s sends its item and a function_call_arguments.delta within every beat interval, after the thought and text before it, in every dialect" {
    for (tool_progress.write_file_heads) |head| {
        errdefer std.debug.print("head: {f}\n", .{std.zig.fmtString(head)});
        try responsesCallBuffers(head);
    }
}

fn responsesCallBuffers(call_head: []const u8) !void {
    const a = std.testing.allocator;
    const head = try std.mem.concat(a, u8, &.{ "<think>The file is long.</think>\n\nWriting it.\n", call_head });
    defer a.free(head);
    var wire: http_conn.TestWire = undefined;
    try wire.init();
    defer wire.deinit();
    var progress: tool_progress.Progress = .{};
    defer progress.deinit(a);
    const tools =
        \\[{"type":"function","function":{"name":"write_file","description":"Write a file","parameters":{"type":"object","properties":{"path":{"type":"string"},"content":{"type":"string"}},"required":["path","content"]}}}]
    ;
    var seq: u64 = 0;
    var reasoning_id: ?[]u8 = null;
    defer if (reasoning_id) |id| a.free(id);
    var reasoning_index: u32 = 0;
    var reasoning_started = false;
    var message_id: ?[]u8 = null;
    defer if (message_id) |id| a.free(id);
    var message_index: u32 = 0;
    var message_started = false;
    var live_output_index: u32 = 0;
    var join: think_tags.ThoughtJoin = .{};
    var call_item_id: ?[]u8 = null;
    defer if (call_item_id) |id| a.free(id);
    var call_item_index: u32 = 0;
    const live: LiveItems = .{
        .reasoning_id = &reasoning_id,
        .reasoning_index = &reasoning_index,
        .reasoning_started = &reasoning_started,
        .message_id = &message_id,
        .message_index = &message_index,
        .message_started = &message_started,
        .live_output_index = &live_output_index,
        .join = &join,
        .call_item_id = &call_item_id,
        .call_item_index = &call_item_index,
    };
    var buffered = std.ArrayList(u8).empty;
    defer buffered.deinit(a);
    var since: i64 = 0;
    var worst: i64 = 0;
    for (0..230) |i| {
        wire.advance(100);
        since += 100;
        try buffered.appendSlice(a, if (i == 0) head else "- item: pending review\n");
        if (!wire.conn.keepaliveDue()) continue;
        worst = @max(worst, since);
        since = 0;
        try beatFunctionCall(a, &wire.conn, &seq, &progress, live, buffered.items, .{ .reading = .text, .dialect = null }, tools, null);
    }
    var buf: [16384]u8 = undefined;
    const raw = wire.read(&buf);
    try std.testing.expect(worst <= Conn.STREAM_KEEPALIVE_MS);
    try std.testing.expect(std.mem.indexOf(u8, raw, ": keepalive") == null);
    // Reasoning at 0, the text at 1, the call opened at 2; every beat after the first adds nothing to the arguments.
    const reasoning = std.mem.indexOf(u8, raw, "\"output_index\":0,\"item\":{\"type\":\"reasoning\"").?;
    const message = std.mem.indexOf(u8, raw, "\"output_index\":1,\"item\":{\"type\":\"message\"").?;
    const call = std.mem.indexOf(u8, raw, "\"output_index\":2,\"item\":{\"type\":\"function_call\"").?;
    try std.testing.expect(reasoning < message and message < call);
    try std.testing.expectEqual(@as(u32, 2), call_item_index);
    try std.testing.expectEqual(@as(usize, 4), std.mem.count(u8, raw, "event: response.function_call_arguments.delta"));
    try std.testing.expectEqual(@as(usize, 4), std.mem.count(u8, raw, "\"output_index\":2,\"delta\":\"\""));
    try std.testing.expectEqual(@as(usize, 0), std.mem.count(u8, raw, "output_item.done"));

    // The end completes that item: its arguments in one delta, then the done events, and no second `added`.
    try emitResponsesFunctionCallRest(a, &wire.conn, &seq, call_item_index, .{ .id = call_item_id.?, .call_id = progress.opened.?.id, .name = "write_file", .arguments = "{\"path\":\"report.md\"}" });
    const rest = wire.read(&buf);
    try std.testing.expectEqual(@as(usize, 0), std.mem.count(u8, rest, "response.output_item.added"));
    try std.testing.expect(std.mem.indexOf(u8, rest, "\"output_index\":2,\"delta\":\"{\\\"path\\\":\\\"report.md\\\"}\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, rest, "\"type\":\"response.output_item.done\",\"output_index\":2") != null);
}

test "storeResponse OOM in store.put and every earlier allocation frees once with zero double-free or leak" {
    const msgs = [_]chat_mod.Message{.{ .role = "user", .content = "hi" }};
    const tcs = [_]chat_mod.ToolCall{.{ .id = "call_1", .name = "fn_a", .arguments = "{}" }};

    // Case 1: sr allocates cleanly on testing.allocator, then store.put OOMs on FailingAllocator -> sr.deinit runs once.
    {
        var store_fail = std.testing.FailingAllocator.init(testing.allocator, .{ .fail_index = 0 });
        var store = responses_mod.ResponseStore.init(testing.io, store_fail.allocator(), 4);
        defer store.deinit();
        try testing.expectError(error.OutOfMemory, storeResponse(
            testing.io,
            testing.allocator,
            .{ .store = &store },
            "resp_oom_put",
            "test-model",
            "completed",
            "{}",
            &msgs,
            "hello",
            "thought",
            &tcs,
            null,
        ));
        try testing.expect(store.acquire("resp_oom_put") == null);
    }

    // Case 2: sweep every allocation index through create, arena dupes, and store.put -> zero leaks or double-frees.
    var idx: usize = 0;
    while (idx < 64) : (idx += 1) {
        var failing = std.testing.FailingAllocator.init(testing.allocator, .{ .fail_index = idx });
        var store = responses_mod.ResponseStore.init(testing.io, failing.allocator(), 4);
        defer store.deinit();
        const res = storeResponse(
            testing.io,
            failing.allocator(),
            .{ .store = &store },
            "resp_oom_sweep",
            "test-model",
            "completed",
            "{}",
            &msgs,
            "hello",
            "thought",
            &tcs,
            null,
        );
        if (res) |_| {
            const held = store.acquire("resp_oom_sweep") orelse return error.MissingStoredResponse;
            store.release(held);
            break;
        } else |err| {
            try testing.expectEqual(error.OutOfMemory, err);
        }
    }
    try testing.expect(idx > 1 and idx < 64);
}

test "responses SSE characterization: created, reasoning, message, function_call, completed framing" {
    const a = testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    var tok = try tokenizer_mod.byteTokenizerForTests(a, arena_state.allocator(), &.{ "<|im_end|>", "<think>", "</think>", "<tool_call>", "</tool_call>" });
    defer tokenizer_mod.deinitTestTokenizer(&tok);
    const eos_id = tok.specialTokenId("<|im_end|>").?;
    _ = eos_id;
    const open_id = tok.specialTokenId("<think>").?;
    const close_id = tok.specialTokenId("</think>").?;
    const call_open_id = tok.specialTokenId("<tool_call>").?;
    const call_close_id = tok.specialTokenId("</tool_call>").?;

    var cfg = model_mod.ModelConfig{ .num_hidden_layers = 0 };
    var chat_cfg = chat_mod.ChatConfig{
        .chat_template = "{% for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor %}assistant\n",
        .bos_token = null,
        .eos_token = "<|im_end|>",
        .add_bos_token = false,
        .allocator = a,
    };
    var lm: LoadedModel = undefined;
    lm.id = "m";
    lm.path = "";
    lm.config = &cfg;
    lm.tokenizer = &tok;
    lm.chat_config = &chat_cfg;
    lm.handle = null;
    lm.vision_encoder = null;
    lm.dflash = null;
    lm.drafter_block_size = 0;
    lm.mtp = null;
    lm.mtp_depth = 0;
    lm.prefix_cache = null;
    lm.hot_gauge = .{};
    lm.disk_stats = .{};
    lm.tokenize_cache = null;
    lm.token_bytes = null;
    lm.token_bytes_mutex = .init;
    lm.reasoning_markers = .empty;
    lm.reserved_tokens = std.atomic.Value(u64).init(0);

    var sch = scheduler_mod.submitTestScheduler(a, 2);
    defer {
        for (sch.cleanup_queue.items) |s| s.deinit();
        sch.cleanup_queue.deinit(a);
        sch.pending.deinit(a);
        sch.prefilling.deinit(a);
        sch.decoding.deinit(a);
    }
    const prev_sch = server_state.global_scheduler;
    server_state.global_scheduler = &sch;
    defer server_state.global_scheduler = prev_sch;

    const call_json = "{\"name\":\"get_time\",\"arguments\":{}}";
    var seq_tokens = std.ArrayList(u32).empty;
    defer seq_tokens.deinit(a);
    try seq_tokens.appendSlice(a, &.{ open_id, 'r', close_id, 'h', 'i', '.', call_open_id });
    for (call_json) |b| try seq_tokens.append(a, b);
    try seq_tokens.append(a, call_close_id);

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
            slot.prompt_tokens = 18;
            slot.cached_tokens = 2;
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

    var sv: [2]std.posix.fd_t = undefined;
    try testing.expect(std.c.socketpair(1, 1, 0, &sv) == 0);
    defer _ = std.c.close(sv[1]);
    var conn: Conn = undefined;
    Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, testing.io);
    var driver = Driver{ .sch = &sch, .tokens = seq_tokens.items };
    const t = try std.Thread.spawn(.{}, Driver.run, .{&driver});
    const req_body =
        \\{"model":"m","input":"hi","stream":true,"store":false,"tools":[{"type":"function","name":"get_time","parameters":{"type":"object"}}]}
    ;
    handleResponses(a, &conn, req_body, &lm, .{}) catch |err| {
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
    errdefer std.debug.print("responses wire:\n{s}\n", .{raw});

    try testing.expect(std.mem.startsWith(u8, raw, "HTTP/1.1 200 OK\r\n"));
    const created = std.mem.indexOf(u8, raw, "event: response.created\n").?;
    const in_prog = std.mem.indexOf(u8, raw, "event: response.in_progress\n").?;
    const rs = std.mem.indexOf(u8, raw, "\"type\":\"reasoning\"").?;
    const msg = std.mem.indexOf(u8, raw, "\"type\":\"message\"").?;
    const fc = std.mem.indexOf(u8, raw, "\"type\":\"function_call\",\"id\":").?;
    const fc_delta = std.mem.indexOf(u8, raw, "event: response.function_call_arguments.delta\n").?;
    const completed = std.mem.indexOf(u8, raw, "event: response.completed\n").?;
    try testing.expect(created < in_prog and in_prog < rs and rs < msg and msg < fc and fc < fc_delta and fc_delta < completed);
    try testing.expect(std.mem.indexOf(u8, raw, "\"name\":\"get_time\"") != null);
    try testing.expect(std.mem.indexOf(u8, raw, "\"text\":\"hi.\"") != null);
    try testing.expect(std.mem.indexOf(u8, raw, "\"text\":\"r\"") != null);

    var expected_seq: i64 = 0;
    var lines = std.mem.splitScalar(u8, raw, '\n');
    while (lines.next()) |line| {
        if (!std.mem.startsWith(u8, line, "data: {")) continue;
        const p = try std.json.parseFromSlice(std.json.Value, a, line["data: ".len..], .{});
        defer p.deinit();
        if (p.value.object.get("sequence_number")) |sn| {
            try testing.expectEqual(expected_seq, sn.integer);
            expected_seq += 1;
        }
    }
    try testing.expect(expected_seq > 5);
}
