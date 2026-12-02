const std = @import("std");
const json_text = @import("json_text.zig");
const request_model = @import("request_model.zig");
const request_parse = @import("request_parse.zig");
const request_fields = @import("request_fields.zig");
const http = @import("http.zig");
const tokenizer_mod = @import("tokenizer.zig");
const generate_mod = @import("generate.zig");
const decode_constraints = @import("decode_constraints.zig");
const chat_mod = @import("chat.zig");
const reply_tags = @import("reply_tags.zig");
const tool_syntax = @import("tool_syntax.zig");
const think_tags = @import("think_tags.zig");
const tool_calls_mod = @import("tool_calls.zig");
const rp_mod = @import("reasoning_protocol.zig");
const expert_plan = @import("expert_plan.zig");
const model_mod = @import("model.zig");
const effort_mod = @import("effort.zig");
const log = @import("log.zig");
const responses_mod = @import("responses.zig");
const prefix_cache_mod = @import("prefix_cache.zig");
const scheduler_mod = @import("scheduler.zig");
const model_registry_mod = @import("model_registry.zig");
const model_settings = @import("model_settings.zig");
const LoadedModel = model_registry_mod.LoadedModel;
const generation_stream = @import("generation_stream.zig");
const sendGenerationError = generation_stream.sendGenerationError;
const nonStreamingViaScheduler = generation_stream.nonStreamingViaScheduler;
const contextOverflowMessage = generation_stream.contextOverflowMessage;
const formatTimingsObject = generation_stream.formatTimingsObject;
const http_conn = @import("http_conn.zig");
const Conn = http_conn.Conn;
const WsBridge = http_conn.WsBridge;
const sendSseHeaders = http_conn.sendSseHeaders;
const sendResponsesEvent = http_conn.sendResponsesEvent;
const sendErrorResponse = http_conn.sendErrorResponse;
const sendResponse = http_conn.sendResponse;
const ws_mod = @import("ws.zig");
const bills = @import("bills.zig");
const bills_policy = @import("bills_policy.zig");
const bills_mlx = @import("bills_mlx.zig");
const request_arm = @import("request_arm.zig");
const request_admission = @import("request_admission.zig");
const reply_stream = @import("reply_stream.zig");
const stream_pump = @import("stream_pump.zig");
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
const cachedFormatChat = request_policy.cachedFormatChat;
const renderConfigFor = request_policy.renderConfigFor;
const io_util = @import("io_util.zig");
const prefill_plan = @import("prefill_plan.zig");
const sampler = @import("sampler.zig");
const nowSecs = io_util.nowSecs;
const Stopwatch = io_util.Stopwatch;
const testing = std.testing;
const reply_mod = @import("reply.zig");
const tool_progress = @import("tool_progress.zig");
const server_state = @import("server_state.zig");
const SSE_ALLOW_HEADERS_DEFAULT = http.SSE_ALLOW_HEADERS_DEFAULT;
const TOOL_CHOICE_UNDECLARED = request_arm.TOOL_CHOICE_UNDECLARED;
const admitMtpForCtx = request_admission.admitMtpForCtx;
const armCallForce = request_arm.armCallForce;
const checkAttentionMemory = request_admission.checkAttentionMemory;
const countRejected = http.countRejected;
const defaultEnableMtpForStreaming = request_admission.defaultEnableMtpForStreaming;
const forceMtpFor = bills_policy.forceMtpFor;
const getEffectiveContextLength = bills_mlx.getEffectiveContextLength;
const contextKvHold = bills_policy.contextKvHold;
const getTimeoutNs = request_admission.getTimeoutNs;
const jsonEscape = http.jsonEscape;
const logHttpSseData = http.logHttpSseData;
const nativeMeasuredMoeHead = request_admission.nativeMeasuredMoeHead;
const noteMtpRefused = request_admission.noteMtpRefused;
const parseKvQuantOverride = request_parse.parseKvQuantOverride;
const pickStreamMode = request_admission.pickStreamMode;
const promptOpensThink = request_arm.promptOpensThink;
const requestBillsMtpHead = request_admission.requestBillsMtpHead;
const requestCacheKey = request_parse.requestCacheKey;
const requestSpecModes = request_admission.requestSpecModes;
const rowMaskedDrafter = request_admission.rowMaskedDrafter;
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
fn responsesMessageText(reading: reply_tags.Reading, opens_think: bool, allocator: std.mem.Allocator, tools_val: ?std.json.Value, calls: ?[]const tool_syntax.ParsedToolCall, text: []const u8, content: []const u8) ?[]const u8 {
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
    const parsed = switch (try request_model.parseBodyObject(allocator, body)) {
        .ok => |doc| doc,
        .duplicate_model => {
            log.warn("POST /v1/responses/compact -> 400 (duplicate top-level model key)\n", .{});
            try sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", request_model.duplicate_model_message, 400);
            return;
        },
        .invalid_json => {
            log.warn("POST /v1/responses/compact -> 400 (invalid JSON)\n", .{});
            try sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "Invalid JSON in request body", 400);
            return;
        },
        .not_object => {
            try sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "Request body must be a JSON object", 400);
            return;
        },
    };
    defer parsed.deinit();
    const root = parsed.object;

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
    const parsed = switch (try request_model.parseBodyObject(allocator, body)) {
        .ok => |doc| doc,
        .duplicate_model => {
            log.warn("POST /v1/responses -> 400 (duplicate top-level model key)\n", .{});
            try sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", request_model.duplicate_model_message, 400);
            return;
        },
        .invalid_json => {
            log.warn("POST /v1/responses -> 400 (invalid JSON)\n", .{});
            try sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "Invalid JSON in request body", 400);
            return;
        },
        .not_object => {
            log.warn("POST /v1/responses -> 400 (body is not a JSON object)\n", .{});
            try sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "Request body must be a JSON object", 400);
            return;
        },
    };
    defer parsed.deinit();
    const root = parsed.object;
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
    const model_name = req.text("model") orelse servedModelId(lm, config);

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
        rf_allocs.append(allocator, owned) catch |err| {
            allocator.free(owned);
            return err;
        };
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
    var prompt_ids_owned = true;
    defer if (prompt_ids_owned) allocator.free(prompt_ids_raw);
    var schema_proto: rp_mod.Protocol = undefined;
    var schema_proto_active = false;
    if (grammar_schema_val != null and !active_has_tools and enable_thinking) {
        schema_proto_active = request_arm.resolveReasoningProtocol(allocator, stream.io, lm.handle != null, lm, tok, chat_config, prompt_ids_raw, &schema_proto, true);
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
            prompt_ids_owned = false;
            enable_thinking = false;
            prompt_ids_raw = try cachedFormatChat(allocator, stream.io, lm, tok, &render_config, prompt_messages, active_tools_json, active_tool_choice_instruction, false, template_effort, false);
            prompt_ids_owned = true;
            log.info("[grammar] reasoning protocol unsupported for this model/prompt; rerendered with thinking off\n", .{});
        },
        .no_mask, .token_zero => schema_proto_active = false,
    }
    if (grammar_schema_val != null and !active_has_tools and !enable_thinking and lm.handle != null) {
        if (!request_arm.resolveReasoningProtocol(allocator, stream.io, lm.handle != null, lm, tok, chat_config, prompt_ids_raw, &schema_proto, false)) {
            schema_proto = rp_mod.Protocol.jsonOnly();
        }
        schema_proto_active = true;
    }
    const tokenize_ns = tokenize_sw.read();
    const req_id = request_admission.takeRequestId();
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
            log.warn("POST /v1/responses -> {d} ({s})\n", .{ fault.code(), fault.text() });
            try sendErrorResponse(allocator, stream, fault.status(), fault.errorType(), fault.text(), fault.code());
            return;
        },
    }
    const prompt_ids = prompt_ids_raw;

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
    if (expert_plan.mtpRefusal(config.expert_streaming, req.flag("enable_mtp") orelse false, lm.mtp != null)) |why| {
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
    var sc: decode_constraints.SchemaConstraint = undefined;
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
    var think_bound = request_arm.armThinkBound(allocator, lm.handle != null, lm.chat_config, tok, prompt_ids, enable_thinking, reasoning_budget);
    defer if (think_bound) |tb| allocator.free(tb.forced);
    if (think_bound) |*tb| sampling.think_bound = tb;
    const surface_budget: i32 = if (sampling.think_bound != null) -1 else reasoning_budget;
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
    const none_end = try request_policy.noneEndFor(allocator, lm.handle != null, tok, chat_config, tool_choice, config.eosTokenSlice());
    defer none_end.deinit(allocator);
    const eos_slice = none_end.eos_ids;

    const opens_think = promptOpensThink(allocator, tok, prompt_ids);
    const reading = generation_stream.replyReading(tok, sampling);
    const constrained_proto = decode_constraints.payloadRouted(sampling.constraint);
    const dialect: ?tool_syntax.Dialect = if (active_has_tools) try chat_mod.callDialect(allocator, chat_config) else null;

    // Streaming bookkeeping. When we live-stream a reasoning, message, or
    // early-opened function_call item, the sink tracks its id + monotonic
    // output_index so the shared post-loop tail closes or completes it in place.
    var nonstream_tool_stream: tool_progress.Progress = .{};
    defer nonstream_tool_stream.deinit(allocator);
    var rs_opt: ?reply_stream.ReplyStream = null;
    defer if (rs_opt) |*rs| rs.deinit(allocator);
    var sink = ResponsesSink{
        .allocator = allocator,
        .stream = stream,
        .seq = seq_num,
        .surface_budget = surface_budget,
        .request_tools = root.get("tools"),
    };
    defer sink.deinit();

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
        if (stream_mode == .mtp) log.info("  {s}=enabled (streaming responses, depth={d}) req={d}\n", .{ request_admission.headDrafterName(lm), lm.mtp_depth, req_id });
        noteMtpRefused(enable_mtp_resp, lm.mtp != null, sampling);

        // Transfer vision ownership into the slot.
        const slot_ve_resp = req_media.deferred;
        req_media.deferred = null;
        const slot_mrope_resp = req_media.mrope;
        req_media.mrope = .{};
        const sch = server_state.global_scheduler.?;
        var submitted = try stream_pump.submitStreamSlot(sch, tok, .{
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
        }, stream_mode, eos_slice, &thought);
        defer submitted.deinit(allocator, sch);

        rs_opt = reply_stream.ReplyStream.init(.{
            .reading = reading,
            .prompt_opened_think = opens_think,
            .enable_thinking = enable_thinking,
            .surface_budget = surface_budget,
            .constrained_proto = if (constrained_proto) sampling.constraint.?.proto.? else null,
            .has_tools = active_has_tools,
            .live_tool_gate = true,
            .tools_json = active_tools_json,
            .allow_parallel_tools = parallel_tool_calls_echo,
            .dialect = dialect,
            .tool_progress_policy = .{ .closed_thought_first = true },
            .stop_sequences = stop_sequences.items,
            .capture_raw_text = true,
            .capture_delivered_reasoning = true,
        });

        var pr = try stream_pump.run(allocator, stream, &submitted.ts, &rs_opt.?, .{
            .request_id = req_id,
            .tok = tok,
            .sch = sch,
            .keepalive_style = .sse_comment,
            .capture_token_ids = true,
        }, &sink);
        defer pr.deinit(allocator);

        if (pr.client_gone) {
            // Peer disconnected mid-decode. We've already cancelled the slot;
            // tear down without spending more I/O on terminal envelope events
            // (which would just fail or pile into a dead socket buffer).
            log.info("  <- {d}+{d} tokens streamed [client_disconnect] req={d}\n", .{ pr.prompt_tokens, pr.completion_tokens, req_id });
            return;
        }

        const raw_text_owned = try rs_opt.?.raw_text.toOwnedSlice(allocator);
        errdefer allocator.free(raw_text_owned);
        const token_ids_owned = try pr.generated_ids.toOwnedSlice(allocator);
        result = submitted.ts.result(
            raw_text_owned,
            token_ids_owned,
            pr.finish_reason,
            if (rs_opt.?.delivery) |d| d.payload_byte else null,
            pr.stop_matched,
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
    var ended = try reply_mod.settle(allocator, generation_stream.generatedOf(&result), .{
        .reading = reading,
        .stops = stop_sequences.items,
        .normalize = !constrained_proto,
        .has_tools = active_has_tools,
        .tools_json = active_tools_json,
        .allow_parallel = parallel_tool_calls_echo,
        .dialect = dialect,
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
    const think_split = try request_arm.splitConstrainedResponse(reading, allocator, &routed, sampling.constraint, final_text, result.constraint_payload_byte, false, opens_think);
    var reasoning_capped: ?[]const u8 = null;
    defer if (reasoning_capped) |rc| allocator.free(rc);
    const reasoning_text = try resolvedStreamReasoningText(
        allocator,
        tok,
        stream,
        seq_num,
        is_stream,
        if (routed) |*d| d else null,
        surface_budget,
        &sink,
        if (rs_opt) |*rs| rs.delivered_reasoning.items else null,
        think_split.reasoning_content,
        &reasoning_capped,
    );
    const visible_text: []const u8 = think_split.content;

    const tool_calls: ?[]tool_syntax.ParsedToolCall = if (ended.reply) |r| r.calls else null;

    // ── build output[] array (shared between streaming + non-streaming) ──
    var out_buf = std.ArrayList(u8).empty;
    defer out_buf.deinit(allocator);
    var emitted_tool_calls = std.ArrayList(chat_mod.ToolCall).empty;
    defer {
        for (emitted_tool_calls.items) |tc| allocator.free(tc.id);
        emitted_tool_calls.deinit(allocator);
    }

    // The message item carries the text before the markup beside any call, as chat does.
    const raw_message_item = responsesMessageText(reading, opens_think, allocator, root.get("tools"), tool_calls, final_text, visible_text);
    const message_item = try resolvedStreamMessageText(allocator, stream, seq_num, is_stream, &sink, raw_message_item);
    const message_text = message_item orelse "";

    const reply_calls: []const tool_syntax.ParsedToolCall = tool_calls orelse &.{};
    const active_tool_stream: *tool_progress.Progress = if (rs_opt) |*rs| &rs.tool_stream else &nonstream_tool_stream;
    try emitResponsesOutputItems(
        allocator,
        stream,
        seq_num,
        is_stream,
        root.get("tools"),
        &sink,
        active_tool_stream,
        &out_buf,
        &emitted_tool_calls,
        reasoning_text,
        message_item,
        reply_calls,
    );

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

/// Whether output[] lists the reasoning item before the message: keeps the live wire order when both
/// streamed, places an unstreamed reasoning item after a message that already opened at index 0, and
/// otherwise lists reasoning first.
fn responsesReasoningFirst(streamed_reasoning_index: ?u32, streamed_message_index: ?u32) bool {
    if (streamed_reasoning_index) |r| {
        const m = streamed_message_index orelse return true;
        return r < m;
    }
    if (streamed_message_index) |m| return m > 0;
    return true;
}

/// Resolve post-loop reasoning text so streaming `.done` and `output[]` never diverge from deltas already
/// emitted on the wire (under `surface_budget >= 0`, `routed != null`, or partial keepalive flushes), while
/// still extending uncapped streams with buffered reasoning tails or capping non-stream/unstarted replies.
fn resolvedStreamReasoningText(
    allocator: std.mem.Allocator,
    tok: *const tokenizer_mod.Tokenizer,
    stream: *Conn,
    seq_num: *u64,
    is_stream: bool,
    routed: ?*const rp_mod.Delivery,
    surface_budget: i32,
    sink: *const ResponsesSink,
    delivered_reasoning: ?[]const u8,
    split_reasoning: ?[]const u8,
    reasoning_capped: *?[]const u8,
) !?[]const u8 {
    if (is_stream and sink.streamed_reasoning_started) {
        const delivered = delivered_reasoning orelse "";
        if (routed == null and surface_budget < 0) {
            if (split_reasoning) |rt| {
                if (rt.len > 0 and std.mem.startsWith(u8, rt, delivered)) {
                    if (rt.len > delivered.len) {
                        try emitResponsesReasoningDelta(allocator, stream, seq_num, sink.streamed_reasoning_index.?, sink.streamed_reasoning_id.?, rt[delivered.len..]);
                    }
                    return rt;
                }
            }
        }
        return if (delivered.len > 0) delivered else null;
    }
    const rt = split_reasoning orelse return null;
    if (routed == null and surface_budget >= 0) {
        const capped = try think_tags.reasoningWithinBudget(allocator, tok, rt, surface_budget);
        if (capped.owned) reasoning_capped.* = capped.text;
        return if (capped.text.len > 0) capped.text else null;
    }
    return rt;
}

/// Resolve post-loop message text so streaming `output_text.done` and `output[]` never diverge from
/// `output_text.delta` already emitted on the wire, flushing any buffered preamble/tail suffix first.
fn resolvedStreamMessageText(
    allocator: std.mem.Allocator,
    stream: *Conn,
    seq_num: *u64,
    is_stream: bool,
    sink: *const ResponsesSink,
    message_item: ?[]const u8,
) !?[]const u8 {
    if (is_stream and sink.streamed_message_started) {
        const delivered = sink.delivered_content.items;
        if (message_item) |mt| {
            if (mt.len >= delivered.len and std.mem.startsWith(u8, mt, delivered)) {
                if (mt.len > delivered.len) {
                    try emitResponsesMessageDelta(allocator, stream, seq_num, sink.streamed_message_index.?, sink.streamed_message_id.?, mt[delivered.len..]);
                }
                return mt;
            }
        }
        return delivered;
    }
    return message_item;
}

/// Append `reasoning` and `message` items into `out_buf` and close/emit their SSE events in wire order.
/// Any item already opened on the wire (`streamed_reasoning_started` / `streamed_message_started`) is
/// unconditionally closed and retained in `output[]` at its claimed `output_index`, even when empty.
fn emitResponsesThoughtAndMessage(
    allocator: std.mem.Allocator,
    stream: *Conn,
    seq_num: *u64,
    out_buf: *std.ArrayList(u8),
    emitted: *usize,
    output_index: *u32,
    is_stream: bool,
    sink: *ResponsesSink,
    reasoning_text: ?[]const u8,
    message_item: ?[]const u8,
) !void {
    const message_text = message_item orelse "";
    const reasoning_first = responsesReasoningFirst(
        if (is_stream and sink.streamed_reasoning_started) sink.streamed_reasoning_index else null,
        if (is_stream and sink.streamed_message_started) sink.streamed_message_index else null,
    );
    if (!reasoning_first) {
        try responses_mod.appendOutputTextMessage(allocator, out_buf, sink.streamed_message_id.?, message_text);
        try emitResponsesMessageEnd(allocator, stream, seq_num, sink.streamed_message_index.?, sink.streamed_message_id.?, message_text);
        emitted.* += 1;
        output_index.* += 1;
    }

    const emit_reasoning = (reasoning_text != null and reasoning_text.?.len > 0) or (is_stream and sink.streamed_reasoning_started);
    if (emit_reasoning) {
        const rt = reasoning_text orelse "";
        if (emitted.* > 0) try out_buf.append(allocator, ',');
        if (is_stream and sink.streamed_reasoning_started) {
            try responses_mod.appendReasoningItem(allocator, out_buf, sink.streamed_reasoning_id.?, rt);
            try emitResponsesReasoningEnd(allocator, stream, seq_num, sink.streamed_reasoning_index.?, sink.streamed_reasoning_id.?, rt);
        } else {
            const rid = try responses_mod.makeId(stream.io, allocator, "rs");
            defer allocator.free(rid);
            try responses_mod.appendReasoningItem(allocator, out_buf, rid, rt);
            if (is_stream) {
                try emitResponsesReasoningEvents(allocator, stream, seq_num, sink.claimIndex(), rid, rt);
            }
        }
        emitted.* += 1;
        output_index.* += 1;
    }

    if (reasoning_first and (message_item != null or (is_stream and sink.streamed_message_started))) {
        if (emitted.* > 0) try out_buf.append(allocator, ',');
        if (is_stream and sink.streamed_message_started) {
            try responses_mod.appendOutputTextMessage(allocator, out_buf, sink.streamed_message_id.?, message_text);
            try emitResponsesMessageEnd(allocator, stream, seq_num, sink.streamed_message_index.?, sink.streamed_message_id.?, message_text);
        } else {
            const mid = try responses_mod.makeId(stream.io, allocator, "msg");
            defer allocator.free(mid);
            try responses_mod.appendOutputTextMessage(allocator, out_buf, mid, message_text);
            if (is_stream) {
                try emitResponsesMessageEvents(allocator, stream, seq_num, sink.claimIndex(), mid, message_text);
            }
        }
        emitted.* += 1;
        output_index.* += 1;
    }
}

/// Build the shared `output[]` JSON array and emit/close the matching SSE output items, preserving
/// `error.OpenedCallMoved` whenever an already-opened early `fc_...` item would shift index.
fn emitResponsesOutputItems(
    allocator: std.mem.Allocator,
    stream: *Conn,
    seq_num: *u64,
    is_stream: bool,
    tools_val: ?std.json.Value,
    sink: *ResponsesSink,
    active_tool_stream: *tool_progress.Progress,
    out_buf: *std.ArrayList(u8),
    emitted_tool_calls: *std.ArrayList(chat_mod.ToolCall),
    reasoning_text: ?[]const u8,
    message_item: ?[]const u8,
    reply_calls: []const tool_syntax.ParsedToolCall,
) !void {
    try out_buf.append(allocator, '[');
    var emitted: usize = 0;
    var output_index: u32 = 0;

    // The reply's first call that ships: the call the stream opened early is that one, or it is cut.
    var first_kept: ?tool_syntax.ParsedToolCall = null;
    for (reply_calls) |tc| if (responsesCallDropped(allocator, tools_val, tc) == null) {
        first_kept = tc;
        break;
    };
    active_tool_stream.settle(first_kept);

    const has_reasoning = (reasoning_text != null and reasoning_text.?.len > 0) or (is_stream and sink.streamed_reasoning_started);
    const has_message = message_item != null or (is_stream and sink.streamed_message_started);
    const pre_call_count: u32 = @as(u32, @intFromBool(has_reasoning)) + @intFromBool(has_message);
    if (is_stream and active_tool_stream.owed(0) == .arguments and pre_call_count != sink.call_item_index) {
        return error.OpenedCallMoved;
    }

    try emitResponsesThoughtAndMessage(
        allocator,
        stream,
        seq_num,
        out_buf,
        &emitted,
        &output_index,
        is_stream,
        sink,
        reasoning_text,
        message_item,
    );

    // The call the client saw opened keeps its place even when it is cut: the reply's calls follow it.
    if (active_tool_stream.cut() != null) {
        output_index = if (is_stream) sink.next_item_index else output_index + 1;
    }
    var kept: usize = 0;
    for (reply_calls) |tc| {
        if (responsesCallDropped(allocator, tools_val, tc)) |why| {
            log.warn("[responses] dropping {s}: {s}\n", .{ why, tc.name });
            continue;
        }
        defer kept += 1;
        const owed = active_tool_stream.owed(kept);
        // A call the client saw opened stays at the place it was opened.
        if (owed == .arguments and output_index != sink.call_item_index) return error.OpenedCallMoved;
        const fc_id: []const u8 = if (owed == .arguments) sink.call_item_id.? else try responses_mod.makeId(stream.io, allocator, "fc");
        defer if (owed == .whole) allocator.free(fc_id);
        const call_id: []const u8 = if (owed == .arguments) active_tool_stream.opened.?.id else try io_util.callId(stream.io, allocator, "call");
        defer if (owed == .whole) allocator.free(call_id);
        const stored_call_id = try allocator.dupe(u8, call_id);
        emitted_tool_calls.append(allocator, .{ .id = stored_call_id, .name = tc.name, .arguments = tc.arguments }) catch |err| {
            allocator.free(stored_call_id);
            return err;
        };
        if (emitted > 0) try out_buf.append(allocator, ',');
        const item: responses_mod.CallItem = .{ .id = fc_id, .call_id = call_id, .name = tc.name, .namespace = responsesCallNamespace(tools_val, tc.name), .arguments = tc.arguments };
        try responses_mod.appendFunctionCallItem(allocator, out_buf, item);
        emitted += 1;
        if (is_stream) switch (owed) {
            .arguments => try emitResponsesFunctionCallRest(allocator, stream, seq_num, output_index, item),
            .whole => try emitResponsesFunctionCallEvents(allocator, stream, seq_num, sink.claimIndex(), item),
        };
        output_index += 1;
    }
    if (active_tool_stream.cut()) |open| log.info("  [tool-stream] the call \"{s}\" sent to the client was left unfinished; its item is never done\n", .{open.name});

    try out_buf.append(allocator, ']');
}

/// Event sink translating `reply_stream.Event`s into `/v1/responses` SSE items (`rs_...`, `msg_...`, `fc_...`)
/// with monotonic `next_item_index` so out-of-order and post-loop items never collide.
const ResponsesSink = struct {
    allocator: std.mem.Allocator,
    stream: *Conn,
    seq: *u64,
    surface_budget: i32 = -1,
    request_tools: ?std.json.Value = null,
    next_item_index: u32 = 0,
    streamed_reasoning_id: ?[]u8 = null,
    streamed_reasoning_index: ?u32 = null,
    streamed_reasoning_started: bool = false,
    streamed_message_id: ?[]u8 = null,
    streamed_message_index: ?u32 = null,
    streamed_message_started: bool = false,
    delivered_content: std.ArrayList(u8) = .empty,
    call_item_id: ?[]u8 = null,
    call_item_index: u32 = 0,

    pub fn deinit(self: *ResponsesSink) void {
        if (self.streamed_reasoning_id) |id| self.allocator.free(id);
        if (self.streamed_message_id) |id| self.allocator.free(id);
        self.delivered_content.deinit(self.allocator);
        if (self.call_item_id) |id| self.allocator.free(id);
    }

    fn claimIndex(self: *ResponsesSink) u32 {
        const idx = self.next_item_index;
        self.next_item_index += 1;
        return idx;
    }

    pub fn emitEvents(self: *ResponsesSink, evs: []const reply_stream.Event) !void {
        for (evs) |ev| switch (ev) {
            .reasoning_delta => |d| if (d.len > 0) {
                if (!self.streamed_reasoning_started) {
                    const id = try responses_mod.makeId(self.stream.io, self.allocator, "rs");
                    errdefer self.allocator.free(id);
                    const idx = self.claimIndex();
                    try emitResponsesReasoningStart(self.allocator, self.stream, self.seq, idx, id);
                    self.streamed_reasoning_id = id;
                    self.streamed_reasoning_index = idx;
                    self.streamed_reasoning_started = true;
                }
                try emitResponsesReasoningDelta(self.allocator, self.stream, self.seq, self.streamed_reasoning_index.?, self.streamed_reasoning_id.?, d);
            },
            // Responses keeps a single `rs_...` item open across re-opened thoughts until post-loop settlement.
            .reasoning_close => {},
            .budget_exhausted => log.info("  reasoning budget exhausted ({d})\n", .{self.surface_budget}),
            .content_delta => |d| if (d.len > 0) {
                if (!self.streamed_message_started) {
                    const id = try responses_mod.makeId(self.stream.io, self.allocator, "msg");
                    errdefer self.allocator.free(id);
                    const idx = self.claimIndex();
                    try emitResponsesMessageStart(self.allocator, self.stream, self.seq, idx, id);
                    self.streamed_message_id = id;
                    self.streamed_message_index = idx;
                    self.streamed_message_started = true;
                }
                try emitResponsesMessageDelta(self.allocator, self.stream, self.seq, self.streamed_message_index.?, self.streamed_message_id.?, d);
                try self.delivered_content.appendSlice(self.allocator, d);
            },
            .tool_beat => |tb| switch (tb.beat) {
                .open => {
                    const id = try responses_mod.makeId(self.stream.io, self.allocator, "fc");
                    errdefer self.allocator.free(id);
                    const idx = self.claimIndex();
                    try emitResponsesFunctionCallAdded(self.allocator, self.stream, self.seq, idx, .{
                        .id = id,
                        .call_id = tb.opened.id,
                        .name = tb.opened.name,
                        .namespace = responsesCallNamespace(self.request_tools, tb.opened.name),
                        .arguments = "",
                    });
                    self.call_item_id = id;
                    self.call_item_index = idx;
                    try emitResponsesFunctionCallDelta(self.allocator, self.stream, self.seq, self.call_item_index, self.call_item_id.?, "");
                },
                .tick => try emitResponsesFunctionCallDelta(self.allocator, self.stream, self.seq, self.call_item_index, self.call_item_id.?, ""),
            },
        };
    }
};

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
fn responsesCallDropped(allocator: std.mem.Allocator, tools_val: ?std.json.Value, tc: tool_syntax.ParsedToolCall) ?[]const u8 {
    if (!responsesToolExists(tools_val, tc.name)) return "undeclared tool call";
    if (!isJsonObjectString(allocator, tc.arguments)) return "tool call with non-object arguments";
    return null;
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
        const assistant_content = (try reply_tags.withoutLead(a, visible_text)) orelse try a.dupe(u8, visible_text);
        const assistant_reasoning: ?[]const u8 = if (reasoning_text) |rt| blk: {
            if (try reply_tags.withoutLead(a, rt)) |bare| break :blk if (bare.len > 0) bare else null;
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
    const parsed = try std.json.parseFromSlice(std.json.Value, a, namespaced_tools, .{});
    defer parsed.deinit();
    const flat = try responses_mod.buildToolsJson(a, parsed.value.array);
    defer a.free(flat);
    var seq: u64 = 0;
    var rs = reply_stream.ReplyStream.init(.{
        .reading = .text,
        .prompt_opened_think = false,
        .has_tools = true,
        .live_tool_gate = true,
        .tools_json = flat,
        .tool_progress_policy = .{ .closed_thought_first = true },
        .capture_raw_text = true,
    });
    defer rs.deinit(a);
    var sink = ResponsesSink{
        .allocator = a,
        .stream = &wire.conn,
        .seq = &seq,
        .request_tools = parsed.value,
    };
    defer sink.deinit();
    const writing = "<tool_call>\n<function=close_agent>\n<parameter=target>\nagent-1\n";
    try sink.emitEvents(try rs.pushChunk(a, null, writing, false));
    try sink.emitEvents(try rs.onKeepalive(a, testing.io, null));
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
    reading: reply_tags.Reading,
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
    const reading = reply_tags.readingOf(&tok);
    // Model wrote 'a' and 'b' apart (2 tokens), while tok.encode("ab") merges them into 1.
    try testing.expectEqual(@as(u32, 2), responsesReasoningTokenCount(a, &tok, reading, false, &.{ open_id, 'a', 'b', close_id, 'x' }, "ab"));
    // Multi-thought turn joined by "\n\n" counts all 4 split generated tokens, never merging or billing "\n\n".
    try testing.expectEqual(@as(u32, 4), responsesReasoningTokenCount(a, &tok, reading, false, &.{ open_id, 'a', 'b', close_id, 'm', open_id, 'c', 'd', close_id }, "ab\n\ncd"));
}

test "storeResponse strips structural tag leads from stored history" {
    const a = testing.allocator;
    const lead = reply_tags.Reading.call_token.lead();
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
    const reading = reply_tags.readingOf(&tok);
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
    try std.testing.expect(!responsesReasoningFirst(null, 0));
    try std.testing.expect(responsesReasoningFirst(null, 1));
    try std.testing.expect(!responsesReasoningFirst(1, 0));
}

test "a Responses reply with a call carries the text before it as a message item" {
    const a = testing.allocator;
    const tools = try std.json.parseFromSlice(std.json.Value, a,
        \\[{"type":"function","name":"lookup","parameters":{"type":"object"}}]
    , .{});
    defer tools.deinit();
    const declared = [_]tool_syntax.ParsedToolCall{.{ .name = "lookup", .arguments = "{\"id\":1}" }};
    const undeclared = [_]tool_syntax.ParsedToolCall{.{ .name = "other", .arguments = "{}" }};
    const not_object = [_]tool_syntax.ParsedToolCall{.{ .name = "lookup", .arguments = "[1]" }};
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
    const parsed = [_]tool_syntax.ParsedToolCall{.{ .name = "lookup", .arguments = "{\"id\":1}" }};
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
    const tools =
        \\[{"type":"function","function":{"name":"write_file","description":"Write a file","parameters":{"type":"object","properties":{"path":{"type":"string"},"content":{"type":"string"}},"required":["path","content"]}}}]
    ;
    var seq: u64 = 0;
    var rs = reply_stream.ReplyStream.init(.{
        .reading = .text,
        .prompt_opened_think = false,
        .has_tools = true,
        .live_tool_gate = true,
        .tools_json = tools,
        .tool_progress_policy = .{ .closed_thought_first = true },
        .capture_raw_text = true,
    });
    defer rs.deinit(a);
    var sink = ResponsesSink{
        .allocator = a,
        .stream = &wire.conn,
        .seq = &seq,
        .surface_budget = rs.cfg.surface_budget,
    };
    defer sink.deinit();
    var since: i64 = 0;
    var worst: i64 = 0;
    for (0..230) |i| {
        wire.advance(100);
        since += 100;
        try sink.emitEvents(try rs.pushChunk(a, null, if (i == 0) head else "- item: pending review\n", false));
        if (!wire.conn.keepaliveDue()) continue;
        worst = @max(worst, since);
        since = 0;
        const beat_evs = try rs.onKeepalive(a, std.testing.io, null);
        if (beat_evs.len > 0) {
            try sink.emitEvents(beat_evs);
        } else {
            try generation_stream.beatStreamKeepalive(&wire.conn, .sse_comment);
        }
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
    try std.testing.expectEqual(@as(u32, 2), sink.call_item_index);
    try std.testing.expectEqual(@as(usize, 4), std.mem.count(u8, raw, "event: response.function_call_arguments.delta"));
    try std.testing.expectEqual(@as(usize, 4), std.mem.count(u8, raw, "\"output_index\":2,\"delta\":\"\""));
    try std.testing.expectEqual(@as(usize, 0), std.mem.count(u8, raw, "output_item.done"));

    // The end completes that item: its arguments in one delta, then the done events, and no second `added`.
    try emitResponsesFunctionCallRest(a, &wire.conn, &seq, sink.call_item_index, .{ .id = sink.call_item_id.?, .call_id = rs.tool_stream.opened.?.id, .name = "write_file", .arguments = "{\"path\":\"report.md\"}" });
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
    try chat_cfg.compile();
    defer chat_cfg.dropCompiled();
    var lm = initResponsesTestModel("m", &cfg, &tok, &chat_cfg);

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

fn initResponsesTestModel(
    id: []const u8,
    cfg: *model_mod.ModelConfig,
    tok: *tokenizer_mod.Tokenizer,
    chat_cfg: *chat_mod.ChatConfig,
) LoadedModel {
    var lm: LoadedModel = undefined;
    lm.id = id;
    lm.path = "";
    lm.config = cfg;
    lm.tokenizer = tok;
    lm.chat_config = chat_cfg;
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
    return lm;
}

fn runResponsesWireTest(
    a: std.mem.Allocator,
    lm: *LoadedModel,
    sch: *scheduler_mod.Scheduler,
    req_body: []const u8,
    tokens: []const u32,
) ![]u8 {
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
            slot.prompt_tokens = 12;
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

    var sv: [2]std.posix.fd_t = undefined;
    try testing.expect(std.c.socketpair(1, 1, 0, &sv) == 0);
    defer _ = std.c.close(sv[1]);
    var conn: Conn = undefined;
    Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, testing.io);
    var driver = Driver{ .sch = sch, .tokens = tokens };
    const th = try std.Thread.spawn(.{}, Driver.run, .{&driver});
    handleResponses(a, &conn, req_body, lm, .{}) catch |err| {
        driver.shutdown();
        _ = std.c.close(sv[0]);
        th.join();
        return err;
    };
    driver.shutdown();
    _ = std.c.close(sv[0]);
    th.join();

    var wire_buf = std.ArrayList(u8).empty;
    errdefer wire_buf.deinit(a);
    var tmp: [2048]u8 = undefined;
    while (true) {
        const n = std.c.read(sv[1], &tmp, tmp.len);
        if (n <= 0) break;
        try wire_buf.appendSlice(a, tmp[0..@intCast(n)]);
    }
    return try wire_buf.toOwnedSlice(a);
}

fn collectResponsesSseSummary(a: std.mem.Allocator, raw: []const u8) !struct {
    reasoning_deltas: []u8,
    reasoning_done: ?[]u8,
    text_deltas: []u8,
    text_done: ?[]u8,
    completed_json: ?[]u8,
} {
    var reasoning_deltas = std.ArrayList(u8).empty;
    errdefer reasoning_deltas.deinit(a);
    var text_deltas = std.ArrayList(u8).empty;
    errdefer text_deltas.deinit(a);
    var reasoning_done: ?[]u8 = null;
    errdefer if (reasoning_done) |rd| a.free(rd);
    var text_done: ?[]u8 = null;
    errdefer if (text_done) |td| a.free(td);
    var completed_json: ?[]u8 = null;
    errdefer if (completed_json) |cj| a.free(cj);

    var lines = std.mem.splitScalar(u8, raw, '\n');
    while (lines.next()) |line| {
        if (!std.mem.startsWith(u8, line, "data: {")) continue;
        const payload = line["data: ".len..];
        const p = try std.json.parseFromSlice(std.json.Value, a, payload, .{});
        defer p.deinit();
        const obj = p.value.object;
        const kind = obj.get("type").?.string;
        if (std.mem.eql(u8, kind, "response.reasoning_summary_text.delta")) {
            try reasoning_deltas.appendSlice(a, obj.get("delta").?.string);
        } else if (std.mem.eql(u8, kind, "response.reasoning_summary_text.done")) {
            if (reasoning_done) |prev| a.free(prev);
            reasoning_done = try a.dupe(u8, obj.get("text").?.string);
        } else if (std.mem.eql(u8, kind, "response.output_text.delta")) {
            try text_deltas.appendSlice(a, obj.get("delta").?.string);
        } else if (std.mem.eql(u8, kind, "response.output_text.done")) {
            if (text_done) |prev| a.free(prev);
            text_done = try a.dupe(u8, obj.get("text").?.string);
        } else if (std.mem.eql(u8, kind, "response.completed")) {
            if (completed_json) |prev| a.free(prev);
            completed_json = try a.dupe(u8, payload);
        }
    }
    return .{
        .reasoning_deltas = try reasoning_deltas.toOwnedSlice(a),
        .reasoning_done = reasoning_done,
        .text_deltas = try text_deltas.toOwnedSlice(a),
        .text_done = text_done,
        .completed_json = completed_json,
    };
}

test "responses stream arms may_continue and single-counts metrics across continued thought (Bug #2)" {
    const a = testing.allocator;
    const metrics_mod = @import("metrics.zig");
    const slot_outcome = @import("slot_outcome.zig");
    const trunk_mod = @import("trunk.zig");

    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    var tok = try tokenizer_mod.byteTokenizerForTests(a, arena_state.allocator(), &.{ "<|im_end|>", "<think>", "</think>" });
    defer tokenizer_mod.deinitTestTokenizer(&tok);
    const eos_id = tok.specialTokenId("<|im_end|>").?;
    const open_id = tok.specialTokenId("<think>").?;
    const close_id = tok.specialTokenId("</think>").?;

    const tpl = "{% for m in messages %}{{ m.role }}:{% if m.reasoning_content %}<think>{{ m.reasoning_content }}</think>{% endif %}{{ m.content }}{% endfor %}";
    var chat_cfg = chat_mod.ChatConfig{ .chat_template = tpl, .bos_token = null, .eos_token = "<|im_end|>", .add_bos_token = false, .allocator = a };
    try chat_cfg.compile();
    defer chat_cfg.dropCompiled();

    var cfg = model_mod.ModelConfig{ .num_hidden_layers = 0 };
    cfg.eos_token_ids[0] = eos_id;
    cfg.num_eos_tokens = 1;
    var lm = initResponsesTestModel("test-model", &cfg, &tok, &chat_cfg);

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

    const eos = [_]u32{eos_id};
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
        gen: *generate_mod.Generator,
        slot_ref: *?*scheduler_mod.Slot,
        first_tokens: []const u32,
        second_tokens: ?[]const u32 = null,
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
            self.slot_ref.* = first;
            self.saw_may_continue = first.may_continue;
            self.gen.ctx = first.ctx;
            self.gen.ctx.arch_ctx = .{};
            first.legacy_gen = self.gen.*;
            first.prompt_tokens = 10;
            first.cached_tokens = 0;
            first.completion_tokens = @intCast(self.first_tokens.len);
            for (self.first_tokens) |t| first.pushToken(t);
            slot_outcome.finishSlot(self.sch, first, "stop");

            const cont_tokens = self.second_tokens orelse return;
            if (!first.may_continue) return;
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
            second.?.completion_tokens = @intCast(cont_tokens.len);
            for (cont_tokens) |t| second.?.pushToken(t);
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
    try testing.expect(std.c.socketpair(1, 1, 0, &sv) == 0);
    defer _ = std.c.close(sv[1]);
    var conn: Conn = undefined;
    Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, testing.io);
    const think_seq = [_]u32{ open_id, 'h', 'm', 'm', close_id };
    const cont_seq = [_]u32{ '4', '2' };
    var driver = Driver{ .sch = &sch, .gen = &gen1, .slot_ref = &first_slot_ref, .first_tokens = &think_seq, .second_tokens = &cont_seq };
    const th = try std.Thread.spawn(.{}, Driver.run, .{&driver});
    const req_body = "{\"model\":\"test-model\",\"input\":\"hi\",\"stream\":true,\"store\":false,\"reasoning\":{\"effort\":\"high\"}}";
    handleResponses(a, &conn, req_body, &lm, .{}) catch |err| {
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
    errdefer std.debug.print("responses bug2 wire:\n{s}\n", .{raw});

    try testing.expect(driver.saw_may_continue);
    try testing.expectEqual(@as(u64, 1), m.requests_success_total.load());
    try testing.expectEqual(@as(u64, 7), m.generation_tokens_total.load());
    const sum = try collectResponsesSseSummary(a, raw);
    defer a.free(sum.reasoning_deltas);
    defer if (sum.reasoning_done) |rd| a.free(rd);
    defer a.free(sum.text_deltas);
    defer if (sum.text_done) |td| a.free(td);
    defer if (sum.completed_json) |cj| a.free(cj);
    try testing.expectEqualStrings("hmm", sum.reasoning_deltas);
    try testing.expectEqualStrings("hmm", sum.reasoning_done.?);
    try testing.expectEqualStrings("42", sum.text_deltas);
    try testing.expectEqualStrings("42", sum.text_done.?);
    try testing.expect(std.mem.indexOf(u8, sum.completed_json.?, "\"finish_details\":{\"type\":\"continued_after_thought\"") != null);

    // Non-continued turn with may_continue=true holds at finishSlot and settles once via finalize.
    var gen2 = gen1;
    var second_slot_ref: ?*scheduler_mod.Slot = null;
    defer if (second_slot_ref) |s| {
        s.legacy_gen = null;
    };
    const normal_seq = [_]u32{ open_id, 'h', 'm', 'm', close_id, 'o', 'k' };
    var sv2: [2]std.posix.fd_t = undefined;
    try testing.expect(std.c.socketpair(1, 1, 0, &sv2) == 0);
    defer _ = std.c.close(sv2[1]);
    var conn2: Conn = undefined;
    Conn.init(&conn2, .{ .socket = .{ .handle = sv2[0], .address = undefined } }, testing.io);
    var drv2 = Driver{ .sch = &sch, .gen = &gen2, .slot_ref = &second_slot_ref, .first_tokens = &normal_seq };
    const th2 = try std.Thread.spawn(.{}, Driver.run, .{&drv2});
    handleResponses(a, &conn2, req_body, &lm, .{}) catch |err| {
        drv2.shutdown();
        _ = std.c.close(sv2[0]);
        th2.join();
        return err;
    };
    drv2.shutdown();
    _ = std.c.close(sv2[0]);
    th2.join();

    var wire_buf2 = std.ArrayList(u8).empty;
    defer wire_buf2.deinit(a);
    while (true) {
        const n = std.c.read(sv2[1], &tmp, tmp.len);
        if (n <= 0) break;
        try wire_buf2.appendSlice(a, tmp[0..@intCast(n)]);
    }
    const raw2 = wire_buf2.items;
    errdefer std.debug.print("responses bug2 normal wire:\n{s}\n", .{raw2});
    try testing.expect(drv2.saw_may_continue);
    try testing.expectEqual(@as(u64, 2), m.requests_success_total.load());
    try testing.expectEqual(@as(u64, 14), m.generation_tokens_total.load());
    const sum2 = try collectResponsesSseSummary(a, raw2);
    defer a.free(sum2.reasoning_deltas);
    defer if (sum2.reasoning_done) |rd| a.free(rd);
    defer a.free(sum2.text_deltas);
    defer if (sum2.text_done) |td| a.free(td);
    defer if (sum2.completed_json) |cj| a.free(cj);
    try testing.expectEqualStrings("hmm", sum2.reasoning_deltas);
    try testing.expectEqualStrings("ok", sum2.text_deltas);
}

test "responses surface_budget enforces stream and non-stream parity without decode think_bound (Bug #3b)" {
    const a = testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    var tok = try tokenizer_mod.byteTokenizerForTests(a, arena_state.allocator(), &.{ "<|im_end|>", "<think>", "</think>" });
    defer tokenizer_mod.deinitTestTokenizer(&tok);
    const open_id = tok.specialTokenId("<think>").?;
    const close_id = tok.specialTokenId("</think>").?;

    var cfg = model_mod.ModelConfig{ .num_hidden_layers = 0 };
    var chat_cfg = chat_mod.ChatConfig{
        .chat_template = "{% for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor %}assistant\n",
        .bos_token = null,
        .eos_token = "<|im_end|>",
        .add_bos_token = false,
        .allocator = a,
    };
    try chat_cfg.compile();
    defer chat_cfg.dropCompiled();
    var lm = initResponsesTestModel("m", &cfg, &tok, &chat_cfg);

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

    const seq = [_]u32{ open_id, 'a', 'b', 'c', 'd', 'e', close_id, 'o', 'k' };

    // Case 1: finite budget (3) caps streamed deltas, response.completed, and non-stream output equally.
    {
        const stream_raw = try runResponsesWireTest(a, &lm, &sch,
            \\{"model":"m","input":"hi","stream":true,"store":false,"reasoning":{"effort":"high"},"reasoning_budget_tokens":3}
        , &seq);
        defer a.free(stream_raw);
        errdefer std.debug.print("bug3b stream wire:\n{s}\n", .{stream_raw});
        const sum = try collectResponsesSseSummary(a, stream_raw);
        defer a.free(sum.reasoning_deltas);
        defer if (sum.reasoning_done) |rd| a.free(rd);
        defer a.free(sum.text_deltas);
        defer if (sum.text_done) |td| a.free(td);
        defer if (sum.completed_json) |cj| a.free(cj);
        try testing.expectEqualStrings("abc", sum.reasoning_deltas);
        try testing.expectEqualStrings("abc", sum.reasoning_done.?);
        try testing.expectEqualStrings("ok", sum.text_deltas);
        try testing.expectEqualStrings("ok", sum.text_done.?);

        const nonstream_raw = try runResponsesWireTest(a, &lm, &sch,
            \\{"model":"m","input":"hi","stream":false,"store":false,"reasoning":{"effort":"high"},"reasoning_budget_tokens":3}
        , &seq);
        defer a.free(nonstream_raw);
        errdefer std.debug.print("bug3b nonstream wire:\n{s}\n", .{nonstream_raw});
        const body_start = (std.mem.indexOf(u8, nonstream_raw, "\r\n\r\n") orelse return error.MissingBody) + 4;
        const ns_parsed = try std.json.parseFromSlice(std.json.Value, a, nonstream_raw[body_start..], .{});
        defer ns_parsed.deinit();
        const ns_output = ns_parsed.value.object.get("output").?.array.items;
        try testing.expectEqual(@as(usize, 2), ns_output.len);
        try testing.expectEqualStrings("reasoning", ns_output[0].object.get("type").?.string);
        try testing.expectEqualStrings("abc", ns_output[0].object.get("summary").?.array.items[0].object.get("text").?.string);
        try testing.expectEqualStrings("message", ns_output[1].object.get("type").?.string);
        try testing.expectEqualStrings("ok", ns_output[1].object.get("content").?.array.items[0].object.get("text").?.string);
        try testing.expectEqual(@as(i64, 3), ns_parsed.value.object.get("usage").?.object.get("output_tokens_details").?.object.get("reasoning_tokens").?.integer);

        const st_parsed = try std.json.parseFromSlice(std.json.Value, a, sum.completed_json.?, .{});
        defer st_parsed.deinit();
        const st_resp = st_parsed.value.object.get("response").?.object;
        const st_output = st_resp.get("output").?.array.items;
        try testing.expectEqual(@as(usize, 2), st_output.len);
        try testing.expectEqualStrings("abc", st_output[0].object.get("summary").?.array.items[0].object.get("text").?.string);
        try testing.expectEqualStrings("ok", st_output[1].object.get("content").?.array.items[0].object.get("text").?.string);
        try testing.expectEqual(@as(i64, 3), st_resp.get("usage").?.object.get("output_tokens_details").?.object.get("reasoning_tokens").?.integer);
    }

    // Case 2: zero budget suppresses reasoning in both streaming and non-streaming.
    {
        const stream_raw = try runResponsesWireTest(a, &lm, &sch,
            \\{"model":"m","input":"hi","stream":true,"store":false,"reasoning":{"effort":"high"},"reasoning_budget_tokens":0}
        , &seq);
        defer a.free(stream_raw);
        errdefer std.debug.print("bug3b zero stream wire:\n{s}\n", .{stream_raw});
        const sum = try collectResponsesSseSummary(a, stream_raw);
        defer a.free(sum.reasoning_deltas);
        defer if (sum.reasoning_done) |rd| a.free(rd);
        defer a.free(sum.text_deltas);
        defer if (sum.text_done) |td| a.free(td);
        defer if (sum.completed_json) |cj| a.free(cj);
        try testing.expectEqualStrings("", sum.reasoning_deltas);
        try testing.expect(sum.reasoning_done == null);
        try testing.expectEqualStrings("ok", sum.text_deltas);
        try testing.expect(std.mem.indexOf(u8, stream_raw, "\"type\":\"reasoning\"") == null);

        const nonstream_raw = try runResponsesWireTest(a, &lm, &sch,
            \\{"model":"m","input":"hi","stream":false,"store":false,"reasoning":{"effort":"high"},"reasoning_budget_tokens":0}
        , &seq);
        defer a.free(nonstream_raw);
        const body_start = (std.mem.indexOf(u8, nonstream_raw, "\r\n\r\n") orelse return error.MissingBody) + 4;
        const ns_parsed = try std.json.parseFromSlice(std.json.Value, a, nonstream_raw[body_start..], .{});
        defer ns_parsed.deinit();
        const ns_output = ns_parsed.value.object.get("output").?.array.items;
        try testing.expectEqual(@as(usize, 1), ns_output.len);
        try testing.expectEqualStrings("message", ns_output[0].object.get("type").?.string);
        try testing.expectEqualStrings("ok", ns_output[0].object.get("content").?.array.items[0].object.get("text").?.string);
        try testing.expectEqual(@as(i64, 0), ns_parsed.value.object.get("usage").?.object.get("output_tokens_details").?.object.get("reasoning_tokens").?.integer);
    }

    // Case 3: tools-active keepalive + surface_budget=2 caps early-flushed thought before tool_beat(.open).
    {
        const tools = "[{\"type\":\"function\",\"function\":{\"name\":\"write_file\",\"parameters\":{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\"}}}}}]";
        var wire: http_conn.TestWire = undefined;
        try wire.init();
        defer wire.deinit();
        var seq_num: u64 = 0;
        var rs = reply_stream.ReplyStream.init(.{
            .reading = .text,
            .prompt_opened_think = false,
            .enable_thinking = true,
            .surface_budget = 2,
            .has_tools = true,
            .live_tool_gate = true,
            .tools_json = tools,
            .tool_progress_policy = .{ .closed_thought_first = true },
            .capture_raw_text = true,
            .capture_delivered_reasoning = true,
        });
        defer rs.deinit(a);
        var sink = ResponsesSink{
            .allocator = a,
            .stream = &wire.conn,
            .seq = &seq_num,
            .surface_budget = rs.cfg.surface_budget,
        };
        defer sink.deinit();
        try sink.emitEvents(try rs.pushChunk(a, &tok, "<think>abcd</think>\nOk <tool_call>\n<function=write_file>\n<parameter=path>\n", false));
        try sink.emitEvents(try rs.onKeepalive(a, testing.io, &tok));
        var buf: [8192]u8 = undefined;
        const raw = wire.read(&buf);
        const sum = try collectResponsesSseSummary(a, raw);
        defer a.free(sum.reasoning_deltas);
        defer if (sum.reasoning_done) |rd| a.free(rd);
        defer a.free(sum.text_deltas);
        defer if (sum.text_done) |td| a.free(td);
        defer if (sum.completed_json) |cj| a.free(cj);
        try testing.expectEqualStrings("ab", sum.reasoning_deltas);
        try testing.expectEqualStrings("Ok", sum.text_deltas);
        try testing.expectEqual(@as(?u32, 0), sink.streamed_reasoning_index);
        try testing.expectEqual(@as(?u32, 1), sink.streamed_message_index);
        try testing.expectEqual(@as(u32, 2), sink.call_item_index);
        try testing.expect(std.mem.indexOf(u8, raw, "\"output_index\":2,\"item\":{\"type\":\"function_call\"") != null);

        // Finish the call and settle post-loop: closes rs_, msg_, and completes fc_ at output_index=2.
        try sink.emitEvents(try rs.pushChunk(a, &tok, "a.txt\n</parameter>\n</function>\n</tool_call>", false));
        var ended = try reply_mod.settle(a, .{
            .text = rs.raw_text.items,
            .source = .{ .gated = null },
            .finish_reason = "stop",
            .finish_details = null,
        }, .{
            .reading = .text,
            .stops = &.{},
            .normalize = true,
            .has_tools = true,
            .tools_json = tools,
            .allow_parallel = true,
            .dialect = null,
            .opens_think = false,
        });
        defer ended.deinit(a);
        const reply_calls = ended.reply.?.calls;
        try testing.expectEqual(@as(usize, 1), reply_calls.len);

        const parsed_tools = try std.json.parseFromSlice(std.json.Value, a, "[{\"type\":\"function\",\"name\":\"write_file\",\"parameters\":{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\"}}}}]", .{});
        defer parsed_tools.deinit();
        const split = think_tags.splitThinkBlock(.text, ended.text, true, false);
        var reasoning_capped: ?[]const u8 = null;
        defer if (reasoning_capped) |rc| a.free(rc);
        const rt = try resolvedStreamReasoningText(a, &tok, &wire.conn, &seq_num, true, null, rs.cfg.surface_budget, &sink, rs.delivered_reasoning.items, split.reasoning_content, &reasoning_capped);
        const raw_msg = responsesMessageText(.text, false, a, parsed_tools.value, reply_calls, ended.text, split.content);
        const msg_item = try resolvedStreamMessageText(a, &wire.conn, &seq_num, true, &sink, raw_msg);
        var out_buf = std.ArrayList(u8).empty;
        defer out_buf.deinit(a);
        var emitted_tcs = std.ArrayList(chat_mod.ToolCall).empty;
        defer {
            for (emitted_tcs.items) |tc| a.free(tc.id);
            emitted_tcs.deinit(a);
        }
        try emitResponsesOutputItems(a, &wire.conn, &seq_num, true, parsed_tools.value, &sink, &rs.tool_stream, &out_buf, &emitted_tcs, rt, msg_item, reply_calls);
        try testing.expectEqual(tool_progress.Owed.arguments, rs.tool_stream.owed(0));
        try testing.expectEqual(@as(usize, 1), emitted_tcs.items.len);
        const rest = wire.read(&buf);
        const rest_sum = try collectResponsesSseSummary(a, rest);
        defer a.free(rest_sum.reasoning_deltas);
        defer if (rest_sum.reasoning_done) |rd| a.free(rd);
        defer a.free(rest_sum.text_deltas);
        defer if (rest_sum.text_done) |td| a.free(td);
        defer if (rest_sum.completed_json) |cj| a.free(cj);
        try testing.expectEqualStrings("", rest_sum.reasoning_deltas);
        try testing.expectEqualStrings("ab", rest_sum.reasoning_done.?);
        try testing.expectEqualStrings("", rest_sum.text_deltas);
        try testing.expectEqualStrings("Ok", rest_sum.text_done.?);
        try testing.expectEqual(@as(usize, 0), std.mem.count(u8, rest, "response.output_item.added"));
        try testing.expect(std.mem.indexOf(u8, rest, "\"type\":\"response.function_call_arguments.done\",\"item_id\":") != null);
        try testing.expect(std.mem.indexOf(u8, rest, "\"output_index\":2,\"arguments\":\"{\\\"path\\\":\\\"a.txt\\\"}\"") != null);
        try testing.expect(std.mem.indexOf(u8, rest, "\"type\":\"response.output_item.done\",\"output_index\":2") != null);
    }
}

test "responses stream matches non-stream on split opener and re-opened close tail (Bug #5)" {
    const a = testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    var tok = try tokenizer_mod.byteTokenizerForTests(a, arena_state.allocator(), &.{ "<|im_end|>", "<think>", "</think><think>b</think>post" });
    defer tokenizer_mod.deinitTestTokenizer(&tok);
    const open_id = tok.specialTokenId("<think>").?;
    const tail_id = tok.specialTokenId("</think><think>b</think>post").?;

    var cfg = model_mod.ModelConfig{ .num_hidden_layers = 0 };
    var chat_cfg = chat_mod.ChatConfig{
        .chat_template = "{% for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor %}assistant\n<think>\n",
        .bos_token = null,
        .eos_token = "<|im_end|>",
        .add_bos_token = false,
        .allocator = a,
    };
    try chat_cfg.compile();
    defer chat_cfg.dropCompiled();
    var lm = initResponsesTestModel("m", &cfg, &tok, &chat_cfg);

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

    // Case 1: prompt-opened thought with split `<think>` opener across tokens + single-chunk close + re-opened thought + answer.
    {
        const seq = [_]u32{ '<', 't', 'h', 'i', 'n', 'k', '>', 'a', tail_id };
        const stream_raw = try runResponsesWireTest(a, &lm, &sch,
            \\{"model":"m","input":"hi","stream":true,"store":false,"reasoning":{"effort":"high"}}
        , &seq);
        defer a.free(stream_raw);
        errdefer std.debug.print("bug5 case1 stream wire:\n{s}\n", .{stream_raw});
        const sum = try collectResponsesSseSummary(a, stream_raw);
        defer a.free(sum.reasoning_deltas);
        defer if (sum.reasoning_done) |rd| a.free(rd);
        defer a.free(sum.text_deltas);
        defer if (sum.text_done) |td| a.free(td);
        defer if (sum.completed_json) |cj| a.free(cj);

        const nonstream_raw = try runResponsesWireTest(a, &lm, &sch,
            \\{"model":"m","input":"hi","stream":false,"store":false,"reasoning":{"effort":"high"}}
        , &seq);
        defer a.free(nonstream_raw);
        const body_start = (std.mem.indexOf(u8, nonstream_raw, "\r\n\r\n") orelse return error.MissingBody) + 4;
        const ns_parsed = try std.json.parseFromSlice(std.json.Value, a, nonstream_raw[body_start..], .{});
        defer ns_parsed.deinit();
        const ns_output = ns_parsed.value.object.get("output").?.array.items;
        const ns_reasoning = ns_output[0].object.get("summary").?.array.items[0].object.get("text").?.string;
        const ns_content = ns_output[1].object.get("content").?.array.items[0].object.get("text").?.string;

        try testing.expectEqualStrings(ns_reasoning, sum.reasoning_deltas);
        try testing.expectEqualStrings(ns_reasoning, sum.reasoning_done.?);
        try testing.expectEqualStrings(ns_content, sum.text_deltas);
        try testing.expectEqualStrings(ns_content, sum.text_done.?);
        try testing.expectEqualStrings("a\n\nb", sum.reasoning_deltas);
        try testing.expectEqualStrings("post", sum.text_deltas);
    }

    // Case 2: model-opened thought with single-chunk close + re-opened thought keeps one rs_ item at 0 and msg_ at 1.
    {
        var chat_cfg2 = chat_mod.ChatConfig{
            .chat_template = "{% for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor %}assistant\n",
            .bos_token = null,
            .eos_token = "<|im_end|>",
            .add_bos_token = false,
            .allocator = a,
        };
        try chat_cfg2.compile();
        defer chat_cfg2.dropCompiled();
        lm.chat_config = &chat_cfg2;
        const seq = [_]u32{ open_id, 'a', tail_id };
        const stream_raw = try runResponsesWireTest(a, &lm, &sch,
            \\{"model":"m","input":"hi","stream":true,"store":false}
        , &seq);
        defer a.free(stream_raw);
        errdefer std.debug.print("bug5 case2 stream wire:\n{s}\n", .{stream_raw});
        const sum = try collectResponsesSseSummary(a, stream_raw);
        defer a.free(sum.reasoning_deltas);
        defer if (sum.reasoning_done) |rd| a.free(rd);
        defer a.free(sum.text_deltas);
        defer if (sum.text_done) |td| a.free(td);
        defer if (sum.completed_json) |cj| a.free(cj);
        try testing.expectEqualStrings("a\n\nb", sum.reasoning_deltas);
        try testing.expectEqualStrings("a\n\nb", sum.reasoning_done.?);
        try testing.expectEqualStrings("post", sum.text_deltas);
        try testing.expectEqualStrings("post", sum.text_done.?);
        try testing.expectEqual(@as(usize, 2), std.mem.count(u8, stream_raw, "\"item\":{\"type\":\"reasoning\",\"id\":"));
        try testing.expectEqual(@as(usize, 1), std.mem.count(u8, stream_raw, "\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"type\":\"reasoning\""));
        try testing.expectEqual(@as(usize, 1), std.mem.count(u8, stream_raw, "\"type\":\"response.output_item.added\",\"output_index\":1,\"item\":{\"type\":\"message\""));
    }
}

test "responses stream orders late reasoning after message without output_index collision (Bug #6)" {
    const a = testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    var tok = try tokenizer_mod.byteTokenizerForTests(a, arena_state.allocator(), &.{ "<|im_end|>", "<think>", "</think>" });
    defer tokenizer_mod.deinitTestTokenizer(&tok);
    const open_id = tok.specialTokenId("<think>").?;
    const close_id = tok.specialTokenId("</think>").?;

    var cfg = model_mod.ModelConfig{ .num_hidden_layers = 0 };
    var chat_cfg = chat_mod.ChatConfig{
        .chat_template = "{% for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor %}assistant\n",
        .bos_token = null,
        .eos_token = "<|im_end|>",
        .add_bos_token = false,
        .allocator = a,
    };
    try chat_cfg.compile();
    defer chat_cfg.dropCompiled();
    var lm = initResponsesTestModel("m", &cfg, &tok, &chat_cfg);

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

    // Budget=1 exhausted by leading space before any delta streams, then message streams at 0,
    // and post-loop canonical reasoning ("a") must open at output_index=1 (never colliding at 0).
    const seq = [_]u32{ open_id, ' ', 'a', close_id, 'h', 'i' };
    const raw = try runResponsesWireTest(a, &lm, &sch,
        \\{"model":"m","input":"hi","stream":true,"store":false,"reasoning":{"effort":"high"},"reasoning_budget_tokens":1}
    , &seq);
    defer a.free(raw);
    errdefer std.debug.print("bug6 wire:\n{s}\n", .{raw});

    var msg_added_idx: ?i64 = null;
    var msg_done_idx: ?i64 = null;
    var rs_added_idx: ?i64 = null;
    var rs_done_idx: ?i64 = null;
    var lines = std.mem.splitScalar(u8, raw, '\n');
    while (lines.next()) |line| {
        if (!std.mem.startsWith(u8, line, "data: {")) continue;
        const p = try std.json.parseFromSlice(std.json.Value, a, line["data: ".len..], .{});
        defer p.deinit();
        const obj = p.value.object;
        const kind = obj.get("type").?.string;
        if (std.mem.eql(u8, kind, "response.output_item.added")) {
            const idx = obj.get("output_index").?.integer;
            const item_type = obj.get("item").?.object.get("type").?.string;
            if (std.mem.eql(u8, item_type, "message")) msg_added_idx = idx;
            if (std.mem.eql(u8, item_type, "reasoning")) rs_added_idx = idx;
        } else if (std.mem.eql(u8, kind, "response.output_item.done")) {
            const idx = obj.get("output_index").?.integer;
            const item_type = obj.get("item").?.object.get("type").?.string;
            if (std.mem.eql(u8, item_type, "message")) msg_done_idx = idx;
            if (std.mem.eql(u8, item_type, "reasoning")) rs_done_idx = idx;
        }
    }
    try testing.expectEqual(@as(?i64, 0), msg_added_idx);
    try testing.expectEqual(@as(?i64, 0), msg_done_idx);
    try testing.expectEqual(@as(?i64, 1), rs_added_idx);
    try testing.expectEqual(@as(?i64, 1), rs_done_idx);

    // Direct ResponsesSink test: monotonic next_item_index assigns distinct indices for msg -> rs -> fc.
    {
        var wire: http_conn.TestWire = undefined;
        try wire.init();
        defer wire.deinit();
        var seq_num: u64 = 0;
        var sink = ResponsesSink{
            .allocator = a,
            .stream = &wire.conn,
            .seq = &seq_num,
        };
        defer sink.deinit();
        const opened_id = try a.dupe(u8, "call_1");
        defer a.free(opened_id);
        const opened_name = try a.dupe(u8, "lookup");
        defer a.free(opened_name);
        try sink.emitEvents(&.{
            .{ .content_delta = "hi" },
            .{ .reasoning_delta = "late" },
            .reasoning_close,
            .{ .tool_beat = .{ .beat = .open, .opened = .{ .id = opened_id, .name = opened_name } } },
            .{ .tool_beat = .{ .beat = .tick, .opened = .{ .id = opened_id, .name = opened_name } } },
        });
        try testing.expectEqual(@as(?u32, 0), sink.streamed_message_index);
        try testing.expectEqual(@as(?u32, 1), sink.streamed_reasoning_index);
        try testing.expectEqual(@as(u32, 2), sink.call_item_index);
        try testing.expectEqual(@as(u32, 3), sink.next_item_index);
        try testing.expect(!responsesReasoningFirst(sink.streamed_reasoning_index, sink.streamed_message_index));
    }
}

test "responses stream preserves delivered reasoning on UTF-8 truncation and BPE merge mismatch" {
    const a = testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    var tok = try tokenizer_mod.byteTokenizerForTests(a, arena_state.allocator(), &.{ "<|im_end|>", "<think>", "</think>" });
    defer tokenizer_mod.deinitTestTokenizer(&tok);
    const open_id = tok.specialTokenId("<think>").?;
    const close_id = tok.specialTokenId("</think>").?;
    const euro_id: u32 = 300;
    try tok.id_to_token.put(euro_id, "\u{20ac}");
    try tok.vocab.put("ab", 301);
    try tok.id_to_token.put(301, "ab");
    try tok.merge_ranks.put(.{ .left = "a", .right = "b" }, 0);

    var cfg = model_mod.ModelConfig{ .num_hidden_layers = 0 };
    var chat_cfg = chat_mod.ChatConfig{
        .chat_template = "{% for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor %}assistant\n",
        .bos_token = null,
        .eos_token = "<|im_end|>",
        .add_bos_token = false,
        .allocator = a,
    };
    try chat_cfg.compile();
    defer chat_cfg.dropCompiled();
    var lm = initResponsesTestModel("m", &cfg, &tok, &chat_cfg);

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

    // Case 1 (Medium #1 + #2): multi-byte UTF-8 token (€) streamed at budget=1 where tok.encode splits into 3 bytes.
    // Must close rs_ at output_index=0 with "€" and keep msg_ at output_index=1 in output[].
    {
        const seq = [_]u32{ open_id, euro_id, close_id, 'o', 'k' };
        const raw = try runResponsesWireTest(a, &lm, &sch,
            \\{"model":"m","input":"hi","stream":true,"store":false,"reasoning":{"effort":"high"},"reasoning_budget_tokens":1}
        , &seq);
        defer a.free(raw);
        errdefer std.debug.print("utf8 budget=1 wire:\n{s}\n", .{raw});
        const sum = try collectResponsesSseSummary(a, raw);
        defer a.free(sum.reasoning_deltas);
        defer if (sum.reasoning_done) |rd| a.free(rd);
        defer a.free(sum.text_deltas);
        defer if (sum.text_done) |td| a.free(td);
        defer if (sum.completed_json) |cj| a.free(cj);

        try testing.expectEqualStrings("\u{20ac}", sum.reasoning_deltas);
        try testing.expect(sum.reasoning_done != null);
        try testing.expectEqualStrings("\u{20ac}", sum.reasoning_done.?);
        try testing.expectEqualStrings("ok", sum.text_deltas);
        try testing.expectEqualStrings("ok", sum.text_done.?);
        try testing.expect(std.mem.indexOf(u8, raw, "\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"type\":\"reasoning\"") != null);
        try testing.expect(std.mem.indexOf(u8, raw, "\"type\":\"response.output_item.done\",\"output_index\":1,\"item\":{\"type\":\"message\"") != null);

        const st_parsed = try std.json.parseFromSlice(std.json.Value, a, sum.completed_json.?, .{});
        defer st_parsed.deinit();
        const st_resp = st_parsed.value.object.get("response").?.object;
        const st_output = st_resp.get("output").?.array.items;
        try testing.expectEqual(@as(usize, 2), st_output.len);
        try testing.expectEqualStrings("reasoning", st_output[0].object.get("type").?.string);
        try testing.expectEqualStrings("\u{20ac}", st_output[0].object.get("summary").?.array.items[0].object.get("text").?.string);
        try testing.expectEqualStrings("message", st_output[1].object.get("type").?.string);
        try testing.expectEqualStrings("ok", st_output[1].object.get("content").?.array.items[0].object.get("text").?.string);
        try testing.expectEqual(@as(i64, 1), st_resp.get("usage").?.object.get("output_tokens_details").?.object.get("reasoning_tokens").?.integer);
    }

    // Case 2 (Medium #2): BPE merge mismatch — model generated ['a', 'b'] with budget=1, streaming "a",
    // while tok.encode("ab") merges into 1 token. .done and output[] must match streamed "a".
    {
        const seq = [_]u32{ open_id, 'a', 'b', close_id, 'o', 'k' };
        const raw = try runResponsesWireTest(a, &lm, &sch,
            \\{"model":"m","input":"hi","stream":true,"store":false,"reasoning":{"effort":"high"},"reasoning_budget_tokens":1}
        , &seq);
        defer a.free(raw);
        errdefer std.debug.print("bpe budget=1 wire:\n{s}\n", .{raw});
        const sum = try collectResponsesSseSummary(a, raw);
        defer a.free(sum.reasoning_deltas);
        defer if (sum.reasoning_done) |rd| a.free(rd);
        defer a.free(sum.text_deltas);
        defer if (sum.text_done) |td| a.free(td);
        defer if (sum.completed_json) |cj| a.free(cj);

        try testing.expectEqualStrings("a", sum.reasoning_deltas);
        try testing.expectEqualStrings("a", sum.reasoning_done.?);
        try testing.expectEqualStrings("ok", sum.text_deltas);
        try testing.expectEqualStrings("ok", sum.text_done.?);

        const st_parsed = try std.json.parseFromSlice(std.json.Value, a, sum.completed_json.?, .{});
        defer st_parsed.deinit();
        const st_resp = st_parsed.value.object.get("response").?.object;
        const st_output = st_resp.get("output").?.array.items;
        try testing.expectEqual(@as(usize, 2), st_output.len);
        try testing.expectEqualStrings("a", st_output[0].object.get("summary").?.array.items[0].object.get("text").?.string);
        try testing.expectEqual(@as(i64, 1), st_resp.get("usage").?.object.get("output_tokens_details").?.object.get("reasoning_tokens").?.integer);
    }
}

test "emitResponsesThoughtAndMessage closes opened rs_ and msg_ items even when post-loop text is null/empty (Medium #1)" {
    const a = testing.allocator;

    // Case 1: rs_ opened at 0, msg_ opened at 1, fc_ opened at 2; post-loop reasoning_text becomes null.
    {
        var wire: http_conn.TestWire = undefined;
        try wire.init();
        defer wire.deinit();
        var seq_num: u64 = 0;
        var sink = ResponsesSink{
            .allocator = a,
            .stream = &wire.conn,
            .seq = &seq_num,
        };
        defer sink.deinit();
        const opened_id = try a.dupe(u8, "call_1");
        defer a.free(opened_id);
        const opened_name = try a.dupe(u8, "lookup");
        defer a.free(opened_name);
        try sink.emitEvents(&.{
            .{ .reasoning_delta = " " },
            .{ .content_delta = "ok" },
            .{ .tool_beat = .{ .beat = .open, .opened = .{ .id = opened_id, .name = opened_name } } },
        });
        var buf: [8192]u8 = undefined;
        _ = wire.read(&buf);

        var out_buf = std.ArrayList(u8).empty;
        defer out_buf.deinit(a);
        try out_buf.append(a, '[');
        var emitted: usize = 0;
        var output_index: u32 = 0;
        try emitResponsesThoughtAndMessage(a, &wire.conn, &seq_num, &out_buf, &emitted, &output_index, true, &sink, null, "ok");
        try out_buf.append(a, ']');

        try testing.expectEqual(@as(usize, 2), emitted);
        try testing.expectEqual(@as(u32, 2), output_index);
        try testing.expectEqual(sink.call_item_index, output_index);

        const tail = wire.read(&buf);
        const sum = try collectResponsesSseSummary(a, tail);
        defer a.free(sum.reasoning_deltas);
        defer if (sum.reasoning_done) |rd| a.free(rd);
        defer a.free(sum.text_deltas);
        defer if (sum.text_done) |td| a.free(td);
        defer if (sum.completed_json) |cj| a.free(cj);
        try testing.expectEqualStrings("", sum.reasoning_done.?);
        try testing.expectEqualStrings("ok", sum.text_done.?);

        const rs_done_needle = try std.fmt.allocPrint(a, "\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{{\"type\":\"reasoning\",\"id\":\"{s}\"", .{sink.streamed_reasoning_id.?});
        defer a.free(rs_done_needle);
        try testing.expect(std.mem.indexOf(u8, tail, rs_done_needle) != null);
        const msg_done_needle = try std.fmt.allocPrint(a, "\"type\":\"response.output_item.done\",\"output_index\":1,\"item\":{{\"type\":\"message\",\"id\":\"{s}\"", .{sink.streamed_message_id.?});
        defer a.free(msg_done_needle);
        try testing.expect(std.mem.indexOf(u8, tail, msg_done_needle) != null);

        const out_parsed = try std.json.parseFromSlice(std.json.Value, a, out_buf.items, .{});
        defer out_parsed.deinit();
        const items = out_parsed.value.array.items;
        try testing.expectEqual(@as(usize, 2), items.len);
        try testing.expectEqualStrings(sink.streamed_reasoning_id.?, items[0].object.get("id").?.string);
        try testing.expectEqualStrings("", items[0].object.get("summary").?.array.items[0].object.get("text").?.string);
        try testing.expectEqualStrings(sink.streamed_message_id.?, items[1].object.get("id").?.string);
        try testing.expectEqualStrings("ok", items[1].object.get("content").?.array.items[0].object.get("text").?.string);
    }

    // Case 2: msg_ opened at 0, fc_ opened at 1; defensive post-loop message_item == null still closes msg_.
    {
        var wire: http_conn.TestWire = undefined;
        try wire.init();
        defer wire.deinit();
        var seq_num: u64 = 0;
        var sink = ResponsesSink{
            .allocator = a,
            .stream = &wire.conn,
            .seq = &seq_num,
        };
        defer sink.deinit();
        const opened_id = try a.dupe(u8, "call_2");
        defer a.free(opened_id);
        const opened_name = try a.dupe(u8, "lookup");
        defer a.free(opened_name);
        try sink.emitEvents(&.{
            .{ .content_delta = " " },
            .{ .tool_beat = .{ .beat = .open, .opened = .{ .id = opened_id, .name = opened_name } } },
        });
        var buf: [4096]u8 = undefined;
        _ = wire.read(&buf);

        var out_buf = std.ArrayList(u8).empty;
        defer out_buf.deinit(a);
        try out_buf.append(a, '[');
        var emitted: usize = 0;
        var output_index: u32 = 0;
        try emitResponsesThoughtAndMessage(a, &wire.conn, &seq_num, &out_buf, &emitted, &output_index, true, &sink, null, null);
        try out_buf.append(a, ']');

        try testing.expectEqual(@as(usize, 1), emitted);
        try testing.expectEqual(@as(u32, 1), output_index);
        try testing.expectEqual(sink.call_item_index, output_index);
        const tail = wire.read(&buf);
        try testing.expect(std.mem.indexOf(u8, tail, "\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"type\":\"message\"") != null);
    }
}

test "resolvedStreamReasoningText keeps wire parity on keepalive second thought and constrained trailing whitespace" {
    const a = testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    var tok = try tokenizer_mod.byteTokenizerForTests(a, arena_state.allocator(), &.{"<|im_end|>"});
    defer tokenizer_mod.deinitTestTokenizer(&tok);

    // Case 1: surface_budget >= 0 keeps streamed "ab" when unstreamed second thought exists.
    {
        var wire: http_conn.TestWire = undefined;
        try wire.init();
        defer wire.deinit();
        var seq_num: u64 = 0;
        var sink = ResponsesSink{ .allocator = a, .stream = &wire.conn, .seq = &seq_num, .surface_budget = 2 };
        defer sink.deinit();
        try sink.emitEvents(&.{.{ .reasoning_delta = "ab" }});
        var buf: [4096]u8 = undefined;
        _ = wire.read(&buf);
        var capped: ?[]const u8 = null;
        defer if (capped) |c| a.free(c);
        const got = try resolvedStreamReasoningText(a, &tok, &wire.conn, &seq_num, true, null, 2, &sink, "ab", "ab\n\ncd", &capped);
        try testing.expectEqualStrings("ab", got.?);
        try testing.expectEqual(@as(usize, 0), wire.read(&buf).len);
    }

    // Case 2: surface_budget < 0 emits missing tail delta "\n\nt2" so .delta == .done == output[].
    {
        var wire: http_conn.TestWire = undefined;
        try wire.init();
        defer wire.deinit();
        var seq_num: u64 = 0;
        var sink = ResponsesSink{ .allocator = a, .stream = &wire.conn, .seq = &seq_num, .surface_budget = -1 };
        defer sink.deinit();
        try sink.emitEvents(&.{.{ .reasoning_delta = "t1" }});
        var buf: [4096]u8 = undefined;
        _ = wire.read(&buf);
        var capped: ?[]const u8 = null;
        defer if (capped) |c| a.free(c);
        const got = try resolvedStreamReasoningText(a, &tok, &wire.conn, &seq_num, true, null, -1, &sink, "t1", "t1\n\nt2", &capped);
        try testing.expectEqualStrings("t1\n\nt2", got.?);
        const sum = try collectResponsesSseSummary(a, wire.read(&buf));
        defer a.free(sum.reasoning_deltas);
        defer if (sum.reasoning_done) |rd| a.free(rd);
        defer a.free(sum.text_deltas);
        defer if (sum.text_done) |td| a.free(td);
        defer if (sum.completed_json) |cj| a.free(cj);
        try testing.expectEqualStrings("\n\nt2", sum.reasoning_deltas);
    }

    // Case 3: routed != null keeps exact streamed reasoning (including trailing whitespace) rather than trimmed split.
    {
        var wire: http_conn.TestWire = undefined;
        try wire.init();
        defer wire.deinit();
        var seq_num: u64 = 0;
        var sink = ResponsesSink{ .allocator = a, .stream = &wire.conn, .seq = &seq_num };
        defer sink.deinit();
        try sink.emitEvents(&.{.{ .reasoning_delta = "why \n" }});
        var proto = rp_mod.Protocol.jsonOnly();
        var delivery = rp_mod.Delivery.init(&proto);
        defer delivery.deinit(a);
        var capped: ?[]const u8 = null;
        defer if (capped) |c| a.free(c);
        const got = try resolvedStreamReasoningText(a, &tok, &wire.conn, &seq_num, true, &delivery, -1, &sink, "why \n", "why", &capped);
        try testing.expectEqualStrings("why \n", got.?);
    }
}

test "responses live_tool_gate: prose -> buffered think -> tool call orders [msg 0, rs 1, fc 2] without duplicate deltas" {
    const a = testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    var tok = try tokenizer_mod.byteTokenizerForTests(a, arena_state.allocator(), &.{"<|im_end|>"});
    defer tokenizer_mod.deinitTestTokenizer(&tok);
    const buf_tok_id: u32 = 300;
    try tok.id_to_token.put(buf_tok_id, "there<think>plan</think><tool_call>");

    var cfg = model_mod.ModelConfig{ .num_hidden_layers = 0 };
    var chat_cfg = chat_mod.ChatConfig{
        .chat_template = "{% for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor %}assistant\n",
        .bos_token = null,
        .eos_token = "<|im_end|>",
        .add_bos_token = false,
        .allocator = a,
    };
    try chat_cfg.compile();
    defer chat_cfg.dropCompiled();
    var lm = initResponsesTestModel("m", &cfg, &tok, &chat_cfg);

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

    const req_body =
        \\{"model":"m","input":"hi","stream":true,"store":false,"reasoning":{"effort":"none"},"tools":[{"type":"function","name":"lookup","parameters":{"type":"object","properties":{"id":{"type":"integer"}}}}]}
    ;

    // Case A: live "Hi " opens msg at 0; "there<think>plan</think><tool_call>..." buffers behind maybe_tool;
    // post-loop drains " there" delta without duplicating "Hi", then emits rs at 1 and fc at 2.
    {
        var seq = std.ArrayList(u32).empty;
        defer seq.deinit(a);
        try seq.appendSlice(a, &.{ 'H', 'i', ' ', buf_tok_id });
        for ("{\"name\":\"lookup\",\"arguments\":{\"id\":1}}</tool_call>") |b| try seq.append(a, b);

        const raw = try runResponsesWireTest(a, &lm, &sch, req_body, seq.items);
        defer a.free(raw);
        errdefer std.debug.print("live case A wire:\n{s}\n", .{raw});

        const sum = try collectResponsesSseSummary(a, raw);
        defer a.free(sum.reasoning_deltas);
        defer if (sum.reasoning_done) |rd| a.free(rd);
        defer a.free(sum.text_deltas);
        defer if (sum.text_done) |td| a.free(td);
        defer if (sum.completed_json) |cj| a.free(cj);

        try testing.expectEqualStrings("Hi there", sum.text_deltas);
        try testing.expectEqualStrings("Hi there", sum.text_done.?);
        try testing.expectEqualStrings("plan", sum.reasoning_deltas);
        try testing.expectEqualStrings("plan", sum.reasoning_done.?);

        try testing.expect(std.mem.indexOf(u8, raw, "\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"type\":\"message\"") != null);
        try testing.expect(std.mem.indexOf(u8, raw, "\"type\":\"response.output_item.added\",\"output_index\":1,\"item\":{\"type\":\"reasoning\"") != null);
        try testing.expect(std.mem.indexOf(u8, raw, "\"type\":\"response.output_item.added\",\"output_index\":2,\"item\":{\"type\":\"function_call\"") != null);
        try testing.expect(std.mem.indexOf(u8, raw, "\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"type\":\"message\"") != null);
        try testing.expect(std.mem.indexOf(u8, raw, "\"type\":\"response.output_item.done\",\"output_index\":1,\"item\":{\"type\":\"reasoning\"") != null);
        try testing.expect(std.mem.indexOf(u8, raw, "\"type\":\"response.output_item.done\",\"output_index\":2,\"item\":{\"type\":\"function_call\"") != null);

        const st_parsed = try std.json.parseFromSlice(std.json.Value, a, sum.completed_json.?, .{});
        defer st_parsed.deinit();
        const out_items = st_parsed.value.object.get("response").?.object.get("output").?.array.items;
        try testing.expectEqual(@as(usize, 3), out_items.len);
        try testing.expectEqualStrings("message", out_items[0].object.get("type").?.string);
        try testing.expectEqualStrings("Hi there", out_items[0].object.get("content").?.array.items[0].object.get("text").?.string);
        try testing.expectEqualStrings("reasoning", out_items[1].object.get("type").?.string);
        try testing.expectEqualStrings("plan", out_items[1].object.get("summary").?.array.items[0].object.get("text").?.string);
        try testing.expectEqualStrings("function_call", out_items[2].object.get("type").?.string);
        try testing.expectEqualStrings("lookup", out_items[2].object.get("name").?.string);
    }

    // Post-call prose suppression when tools win + no-tool prose drain when call 0 is dropped.
    {
        var seq_sup = std.ArrayList(u32).empty;
        defer seq_sup.deinit(a);
        try seq_sup.appendSlice(a, &.{ 'H', 'i', ' ' });
        for ("<tool_call>{\"name\":\"lookup\",\"arguments\":{\"id\":1}}</tool_call> after") |b| try seq_sup.append(a, b);

        const raw_sup = try runResponsesWireTest(a, &lm, &sch, req_body, seq_sup.items);
        defer a.free(raw_sup);
        const sum_sup = try collectResponsesSseSummary(a, raw_sup);
        defer a.free(sum_sup.reasoning_deltas);
        defer if (sum_sup.reasoning_done) |rd| a.free(rd);
        defer a.free(sum_sup.text_deltas);
        defer if (sum_sup.text_done) |td| a.free(td);
        defer if (sum_sup.completed_json) |cj| a.free(cj);
        try testing.expectEqualStrings("Hi", sum_sup.text_deltas);
        try testing.expectEqualStrings("Hi", sum_sup.text_done.?);
    }
    {
        var seq_drop = std.ArrayList(u32).empty;
        defer seq_drop.deinit(a);
        try seq_drop.appendSlice(a, &.{ 'H', 'i', ' ' });
        for ("there<tool_call>{\"name\":\"bogus\",\"arguments\":{}}</tool_call>") |b| try seq_drop.append(a, b);

        const raw_drop = try runResponsesWireTest(a, &lm, &sch, req_body, seq_drop.items);
        defer a.free(raw_drop);
        const sum_drop = try collectResponsesSseSummary(a, raw_drop);
        defer a.free(sum_drop.reasoning_deltas);
        defer if (sum_drop.reasoning_done) |rd| a.free(rd);
        defer a.free(sum_drop.text_deltas);
        defer if (sum_drop.text_done) |td| a.free(td);
        defer if (sum_drop.completed_json) |cj| a.free(cj);
        try testing.expectEqualStrings("Hi there", sum_drop.text_deltas);
        try testing.expectEqualStrings("Hi there", sum_drop.text_done.?);
        try testing.expect(std.mem.indexOf(u8, raw_drop, "\"type\":\"function_call\"") == null);
    }
    {
        var seq_tail = std.ArrayList(u32).empty;
        defer seq_tail.deinit(a);
        try seq_tail.appendSlice(a, &.{ 'H', 'i', ' ', 't', 'h', 'e', 'r', 'e', '<' });

        const raw_tail = try runResponsesWireTest(a, &lm, &sch, req_body, seq_tail.items);
        defer a.free(raw_tail);
        const sum_tail = try collectResponsesSseSummary(a, raw_tail);
        defer a.free(sum_tail.reasoning_deltas);
        defer if (sum_tail.reasoning_done) |rd| a.free(rd);
        defer a.free(sum_tail.text_deltas);
        defer if (sum_tail.text_done) |td| a.free(td);
        defer if (sum_tail.completed_json) |cj| a.free(cj);
        try testing.expectEqualStrings("Hi there<", sum_tail.text_deltas);
        try testing.expectEqualStrings("Hi there<", sum_tail.text_done.?);
    }
    {
        var seq_mixed = std.ArrayList(u32).empty;
        defer seq_mixed.deinit(a);
        try seq_mixed.appendSlice(a, &.{ 'H', 'i', ' ' });
        for ("<tool_call>{\"name\":\"bogus\",\"arguments\":{}}</tool_call><tool_call>{\"name\":\"lookup\",\"arguments\":{\"id\":9}}</tool_call>") |b| try seq_mixed.append(a, b);

        const raw_mixed = try runResponsesWireTest(a, &lm, &sch, req_body, seq_mixed.items);
        defer a.free(raw_mixed);
        const sum_mixed = try collectResponsesSseSummary(a, raw_mixed);
        defer a.free(sum_mixed.reasoning_deltas);
        defer if (sum_mixed.reasoning_done) |rd| a.free(rd);
        defer a.free(sum_mixed.text_deltas);
        defer if (sum_mixed.text_done) |td| a.free(td);
        defer if (sum_mixed.completed_json) |cj| a.free(cj);
        try testing.expectEqualStrings("Hi", sum_mixed.text_deltas);
        try testing.expectEqualStrings("Hi", sum_mixed.text_done.?);
        const st_parsed = try std.json.parseFromSlice(std.json.Value, a, sum_mixed.completed_json.?, .{});
        defer st_parsed.deinit();
        const out_items = st_parsed.value.object.get("response").?.object.get("output").?.array.items;
        try testing.expectEqual(@as(usize, 2), out_items.len);
        try testing.expectEqualStrings("message", out_items[0].object.get("type").?.string);
        try testing.expectEqualStrings("function_call", out_items[1].object.get("type").?.string);
        try testing.expectEqualStrings("lookup", out_items[1].object.get("name").?.string);
    }
}

test "responses live_tool_gate: pre-call preamble flushes on tool_beat(.open) without duplicate deltas" {
    const a = testing.allocator;
    const tools = "[{\"type\":\"function\",\"function\":{\"name\":\"write_file\",\"parameters\":{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\"}}}}}]";

    // Case B1: "Ok " streams live at msg 0; "sure\n<tool_call>..." buffers until onKeepalive flushes " sure" before fc opens at 1.
    {
        var wire: http_conn.TestWire = undefined;
        try wire.init();
        defer wire.deinit();
        var seq_num: u64 = 0;
        var rs = reply_stream.ReplyStream.init(.{
            .reading = .text,
            .prompt_opened_think = false,
            .enable_thinking = false,
            .has_tools = true,
            .live_tool_gate = true,
            .tools_json = tools,
            .tool_progress_policy = .{ .closed_thought_first = true },
            .capture_raw_text = true,
            .capture_delivered_reasoning = true,
        });
        defer rs.deinit(a);
        var sink = ResponsesSink{
            .allocator = a,
            .stream = &wire.conn,
            .seq = &seq_num,
        };
        defer sink.deinit();

        try sink.emitEvents(try rs.pushChunk(a, null, "Ok ", false));
        try testing.expect(sink.streamed_message_started);
        try testing.expectEqual(@as(?u32, 0), sink.streamed_message_index);

        try sink.emitEvents(try rs.pushChunk(a, null, "sure\n<tool_call>\n<function=write_file>\n<parameter=path>\n", false));
        try sink.emitEvents(try rs.onKeepalive(a, testing.io, null));
        try testing.expectEqual(@as(?u32, 0), sink.streamed_message_index);
        try testing.expectEqual(@as(u32, 1), sink.call_item_index);

        try sink.emitEvents(try rs.pushChunk(a, null, "a.txt\n</parameter>\n</function>\n</tool_call>", false));
        var buf: [8192]u8 = undefined;
        const pre_end = wire.read(&buf);
        const pre_sum = try collectResponsesSseSummary(a, pre_end);
        defer a.free(pre_sum.reasoning_deltas);
        defer if (pre_sum.reasoning_done) |rd| a.free(rd);
        defer a.free(pre_sum.text_deltas);
        defer if (pre_sum.text_done) |td| a.free(td);
        defer if (pre_sum.completed_json) |cj| a.free(cj);
        try testing.expectEqualStrings("Ok sure", pre_sum.text_deltas);
        const sure_pos = std.mem.indexOf(u8, pre_end, "\"delta\":\" sure\"").?;
        const fc_pos = std.mem.indexOf(u8, pre_end, "\"type\":\"function_call\"").?;
        try testing.expect(sure_pos < fc_pos);

        // Post-loop settlement closes msg_ at 0 without duplicating deltas and completes fc_ at 1.
        var ended = try reply_mod.settle(a, .{ .text = rs.raw_text.items, .source = .{ .gated = null }, .finish_reason = "stop", .finish_details = null }, .{
            .reading = .text,
            .stops = &.{},
            .normalize = true,
            .has_tools = true,
            .tools_json = tools,
            .allow_parallel = true,
            .dialect = null,
            .opens_think = false,
        });
        defer ended.deinit(a);
        const reply_calls = ended.reply.?.calls;
        const parsed_tools = try std.json.parseFromSlice(std.json.Value, a, "[{\"type\":\"function\",\"name\":\"write_file\",\"parameters\":{\"type\":\"object\"}}]", .{});
        defer parsed_tools.deinit();
        const split = think_tags.splitThinkBlock(.text, ended.text, true, false);
        const raw_msg = responsesMessageText(.text, false, a, parsed_tools.value, reply_calls, ended.text, split.content);
        const msg_item = try resolvedStreamMessageText(a, &wire.conn, &seq_num, true, &sink, raw_msg);
        var out_buf = std.ArrayList(u8).empty;
        defer out_buf.deinit(a);
        var emitted_tcs = std.ArrayList(chat_mod.ToolCall).empty;
        defer {
            for (emitted_tcs.items) |tc| a.free(tc.id);
            emitted_tcs.deinit(a);
        }
        try emitResponsesOutputItems(a, &wire.conn, &seq_num, true, parsed_tools.value, &sink, &rs.tool_stream, &out_buf, &emitted_tcs, null, msg_item, reply_calls);

        const tail = wire.read(&buf);
        const tail_sum = try collectResponsesSseSummary(a, tail);
        defer a.free(tail_sum.reasoning_deltas);
        defer if (tail_sum.reasoning_done) |rd| a.free(rd);
        defer a.free(tail_sum.text_deltas);
        defer if (tail_sum.text_done) |td| a.free(td);
        defer if (tail_sum.completed_json) |cj| a.free(cj);
        try testing.expectEqualStrings("", tail_sum.text_deltas);
        try testing.expectEqualStrings("Ok sure", tail_sum.text_done.?);
        try testing.expectEqual(@as(usize, 0), std.mem.count(u8, tail, "response.output_item.added"));
        try testing.expect(std.mem.indexOf(u8, tail, "\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"type\":\"message\"") != null);
        try testing.expect(std.mem.indexOf(u8, tail, "\"type\":\"response.output_item.done\",\"output_index\":1,\"item\":{\"type\":\"function_call\"") != null);
    }

    // Case B2: "Ok " opens msg at 0; "world<think>plan</think><tool_call>..." flushes rs at 1 and " world" (not "\nworld") on msg 0 before fc at 2.
    {
        var wire: http_conn.TestWire = undefined;
        try wire.init();
        defer wire.deinit();
        var seq_num: u64 = 0;
        var rs = reply_stream.ReplyStream.init(.{
            .reading = .text,
            .prompt_opened_think = false,
            .enable_thinking = false,
            .has_tools = true,
            .live_tool_gate = true,
            .tools_json = tools,
            .tool_progress_policy = .{ .closed_thought_first = true },
            .capture_raw_text = true,
            .capture_delivered_reasoning = true,
        });
        defer rs.deinit(a);
        var sink = ResponsesSink{
            .allocator = a,
            .stream = &wire.conn,
            .seq = &seq_num,
        };
        defer sink.deinit();

        try sink.emitEvents(try rs.pushChunk(a, null, "Ok ", false));
        try sink.emitEvents(try rs.pushChunk(a, null, "world<think>plan</think><tool_call>\n<function=write_file>\n<parameter=path>\n", false));
        try sink.emitEvents(try rs.onKeepalive(a, testing.io, null));
        try testing.expectEqual(@as(?u32, 0), sink.streamed_message_index);
        try testing.expectEqual(@as(?u32, 1), sink.streamed_reasoning_index);
        try testing.expectEqual(@as(u32, 2), sink.call_item_index);

        var buf: [8192]u8 = undefined;
        const pre_end = wire.read(&buf);
        const pre_sum = try collectResponsesSseSummary(a, pre_end);
        defer a.free(pre_sum.reasoning_deltas);
        defer if (pre_sum.reasoning_done) |rd| a.free(rd);
        defer a.free(pre_sum.text_deltas);
        defer if (pre_sum.text_done) |td| a.free(td);
        defer if (pre_sum.completed_json) |cj| a.free(cj);
        try testing.expectEqualStrings("Ok world", pre_sum.text_deltas);
        try testing.expectEqualStrings("plan", pre_sum.reasoning_deltas);
    }
}

test "responses live_tool_gate: responsesCallDropped handles same-name, different-name, all-dropped, and OpenedCallMoved" {
    const a = testing.allocator;
    const req_tools_json =
        \\[{"type":"function","name":"lookup","parameters":{"type":"object","properties":{"id":{"type":"integer"}}}},
        \\ {"type":"function","name":"write_file","parameters":{"type":"object","properties":{"path":{"type":"string"}}}}]
    ;
    const parsed_tools = try std.json.parseFromSlice(std.json.Value, a, req_tools_json, .{});
    defer parsed_tools.deinit();
    const tools_json = try responses_mod.buildToolsJson(a, parsed_tools.value.array);
    defer a.free(tools_json);

    // Case C1: early-opened call 0 ("lookup") + responsesCallDropped call 0 (non-object args); call 1 is same-name ("lookup") -> completes in place at index 1.
    {
        var wire: http_conn.TestWire = undefined;
        try wire.init();
        defer wire.deinit();
        var seq_num: u64 = 0;
        var rs = reply_stream.ReplyStream.init(.{
            .reading = .text,
            .prompt_opened_think = false,
            .enable_thinking = false,
            .has_tools = true,
            .live_tool_gate = true,
            .tools_json = tools_json,
            .tool_progress_policy = .{ .closed_thought_first = true },
            .capture_raw_text = true,
            .capture_delivered_reasoning = true,
        });
        defer rs.deinit(a);
        var sink = ResponsesSink{ .allocator = a, .stream = &wire.conn, .seq = &seq_num, .request_tools = parsed_tools.value };
        defer sink.deinit();

        try sink.emitEvents(try rs.pushChunk(a, null, "Ok ", false));
        try sink.emitEvents(try rs.pushChunk(a, null, "<tool_call>{\"name\":\"lookup\",\"arguments\":[1", false));
        try sink.emitEvents(try rs.onKeepalive(a, testing.io, null));
        try testing.expectEqual(@as(?u32, 0), sink.streamed_message_index);
        try testing.expectEqual(@as(u32, 1), sink.call_item_index);
        try sink.emitEvents(try rs.pushChunk(a, null, "]}</tool_call><tool_call>{\"name\":\"lookup\",\"arguments\":{\"id\":2}}</tool_call>", false));

        var buf: [8192]u8 = undefined;
        _ = wire.read(&buf);
        const reply_calls = [_]tool_syntax.ParsedToolCall{
            .{ .name = "lookup", .arguments = "[1]" },
            .{ .name = "lookup", .arguments = "{\"id\":2}" },
        };
        const raw_msg = responsesMessageText(.text, false, a, parsed_tools.value, &reply_calls, rs.raw_text.items, "Ok");
        const msg_item = try resolvedStreamMessageText(a, &wire.conn, &seq_num, true, &sink, raw_msg);
        var out_buf = std.ArrayList(u8).empty;
        defer out_buf.deinit(a);
        var emitted_tcs = std.ArrayList(chat_mod.ToolCall).empty;
        defer {
            for (emitted_tcs.items) |tc| a.free(tc.id);
            emitted_tcs.deinit(a);
        }
        try emitResponsesOutputItems(a, &wire.conn, &seq_num, true, parsed_tools.value, &sink, &rs.tool_stream, &out_buf, &emitted_tcs, null, msg_item, &reply_calls);

        try testing.expectEqual(@as(usize, 1), emitted_tcs.items.len);
        try testing.expectEqualStrings("lookup", emitted_tcs.items[0].name);
        try testing.expectEqualStrings("{\"id\":2}", emitted_tcs.items[0].arguments);
        const tail = wire.read(&buf);
        try testing.expectEqual(@as(usize, 0), std.mem.count(u8, tail, "response.output_item.added"));
        try testing.expect(std.mem.indexOf(u8, tail, "\"type\":\"response.output_item.done\",\"output_index\":1") != null);
        try testing.expect(std.mem.indexOf(u8, tail, "\"output_index\":1,\"arguments\":\"{\\\"id\\\":2}\"") != null);
        const out_parsed = try std.json.parseFromSlice(std.json.Value, a, out_buf.items, .{});
        defer out_parsed.deinit();
        const out_items = out_parsed.value.array.items;
        try testing.expectEqual(@as(usize, 2), out_items.len);
        try testing.expectEqualStrings("message", out_items[0].object.get("type").?.string);
        try testing.expectEqualStrings("lookup", out_items[1].object.get("name").?.string);
    }

    // Case C2: early-opened call 0 ("lookup") + responsesCallDropped call 0 (undeclared); call 1 is different-name ("write_file") -> cut at 1, write_file opens & completes at 2.
    {
        var wire: http_conn.TestWire = undefined;
        try wire.init();
        defer wire.deinit();
        var seq_num: u64 = 0;
        var rs = reply_stream.ReplyStream.init(.{
            .reading = .text,
            .prompt_opened_think = false,
            .enable_thinking = false,
            .has_tools = true,
            .live_tool_gate = true,
            .tools_json = tools_json,
            .tool_progress_policy = .{ .closed_thought_first = true },
            .capture_raw_text = true,
            .capture_delivered_reasoning = true,
        });
        defer rs.deinit(a);
        var sink = ResponsesSink{ .allocator = a, .stream = &wire.conn, .seq = &seq_num, .request_tools = parsed_tools.value };
        defer sink.deinit();

        try sink.emitEvents(try rs.pushChunk(a, null, "Ok ", false));
        try sink.emitEvents(try rs.pushChunk(a, null, "<tool_call>{\"name\":\"lookup\",\"arguments\":[1", false));
        try sink.emitEvents(try rs.onKeepalive(a, testing.io, null));
        try sink.emitEvents(try rs.pushChunk(a, null, "]}</tool_call><tool_call>{\"name\":\"write_file\",\"arguments\":{\"path\":\"a.txt\"}}</tool_call>", false));

        var buf: [8192]u8 = undefined;
        _ = wire.read(&buf);
        const reply_calls = [_]tool_syntax.ParsedToolCall{
            .{ .name = "undeclared_fn", .arguments = "{}" },
            .{ .name = "write_file", .arguments = "{\"path\":\"a.txt\"}" },
        };
        const raw_msg = responsesMessageText(.text, false, a, parsed_tools.value, &reply_calls, rs.raw_text.items, "Ok");
        const msg_item = try resolvedStreamMessageText(a, &wire.conn, &seq_num, true, &sink, raw_msg);
        var out_buf = std.ArrayList(u8).empty;
        defer out_buf.deinit(a);
        var emitted_tcs = std.ArrayList(chat_mod.ToolCall).empty;
        defer {
            for (emitted_tcs.items) |tc| a.free(tc.id);
            emitted_tcs.deinit(a);
        }
        try emitResponsesOutputItems(a, &wire.conn, &seq_num, true, parsed_tools.value, &sink, &rs.tool_stream, &out_buf, &emitted_tcs, null, msg_item, &reply_calls);

        try testing.expect(rs.tool_stream.cut() != null);
        try testing.expectEqual(@as(usize, 1), emitted_tcs.items.len);
        try testing.expectEqualStrings("write_file", emitted_tcs.items[0].name);
        const tail = wire.read(&buf);
        try testing.expect(std.mem.indexOf(u8, tail, "\"type\":\"response.output_item.done\",\"output_index\":1") == null);
        try testing.expect(std.mem.indexOf(u8, tail, "\"type\":\"response.output_item.added\",\"output_index\":2,\"item\":{\"type\":\"function_call\"") != null);
        try testing.expect(std.mem.indexOf(u8, tail, "\"type\":\"response.output_item.done\",\"output_index\":2") != null);
        const out_parsed = try std.json.parseFromSlice(std.json.Value, a, out_buf.items, .{});
        defer out_parsed.deinit();
        const out_items = out_parsed.value.array.items;
        try testing.expectEqual(@as(usize, 2), out_items.len);
        try testing.expectEqualStrings("message", out_items[0].object.get("type").?.string);
        try testing.expectEqualStrings("write_file", out_items[1].object.get("name").?.string);
    }

    // Case C3: call 0 dropped (non-object args), no call 1 -> fc_ stays cut at 0, post-loop msg_ opens at 1 (not 0!).
    {
        var wire: http_conn.TestWire = undefined;
        try wire.init();
        defer wire.deinit();
        var seq_num: u64 = 0;
        var rs = reply_stream.ReplyStream.init(.{
            .reading = .text,
            .prompt_opened_think = false,
            .enable_thinking = false,
            .has_tools = true,
            .live_tool_gate = true,
            .tools_json = tools_json,
            .tool_progress_policy = .{ .closed_thought_first = true },
            .capture_raw_text = true,
            .capture_delivered_reasoning = true,
        });
        defer rs.deinit(a);
        var sink = ResponsesSink{ .allocator = a, .stream = &wire.conn, .seq = &seq_num, .request_tools = parsed_tools.value };
        defer sink.deinit();

        try sink.emitEvents(try rs.pushChunk(a, null, "<tool_call>{\"name\":\"lookup\",\"arguments\":[1", false));
        try sink.emitEvents(try rs.onKeepalive(a, testing.io, null));
        try testing.expectEqual(@as(u32, 0), sink.call_item_index);
        try sink.emitEvents(try rs.pushChunk(a, null, "]}</tool_call>", false));
        var buf: [8192]u8 = undefined;
        _ = wire.read(&buf);

        const reply_calls = [_]tool_syntax.ParsedToolCall{
            .{ .name = "lookup", .arguments = "[1]" },
        };
        const raw_msg = responsesMessageText(.text, false, a, parsed_tools.value, &reply_calls, rs.raw_text.items, "");
        const msg_item = try resolvedStreamMessageText(a, &wire.conn, &seq_num, true, &sink, raw_msg);
        var out_buf = std.ArrayList(u8).empty;
        defer out_buf.deinit(a);
        var emitted_tcs = std.ArrayList(chat_mod.ToolCall).empty;
        defer {
            for (emitted_tcs.items) |tc| a.free(tc.id);
            emitted_tcs.deinit(a);
        }
        try emitResponsesOutputItems(a, &wire.conn, &seq_num, true, parsed_tools.value, &sink, &rs.tool_stream, &out_buf, &emitted_tcs, null, msg_item, &reply_calls);

        const tail = wire.read(&buf);
        try testing.expect(std.mem.indexOf(u8, tail, "\"type\":\"response.output_item.added\",\"output_index\":0") == null);
        try testing.expect(std.mem.indexOf(u8, tail, "\"type\":\"response.output_item.added\",\"output_index\":1,\"item\":{\"type\":\"message\"") != null);
        try testing.expect(std.mem.indexOf(u8, tail, "\"type\":\"response.output_item.done\",\"output_index\":1") != null);
        const out_parsed = try std.json.parseFromSlice(std.json.Value, a, out_buf.items, .{});
        defer out_parsed.deinit();
        const out_items = out_parsed.value.array.items;
        try testing.expectEqual(@as(usize, 1), out_items.len);
        try testing.expectEqualStrings("message", out_items[0].object.get("type").?.string);
    }

    // Case C4: OpenedCallMoved fires when early-opened call 0 would shift past an unstreamed reasoning item at settlement.
    {
        var wire: http_conn.TestWire = undefined;
        try wire.init();
        defer wire.deinit();
        var seq_num: u64 = 0;
        var rs = reply_stream.ReplyStream.init(.{
            .reading = .text,
            .prompt_opened_think = false,
            .enable_thinking = false,
            .has_tools = true,
            .live_tool_gate = true,
            .tools_json = tools_json,
            .tool_progress_policy = .{ .closed_thought_first = true },
            .capture_raw_text = true,
            .capture_delivered_reasoning = true,
        });
        defer rs.deinit(a);
        var sink = ResponsesSink{ .allocator = a, .stream = &wire.conn, .seq = &seq_num, .request_tools = parsed_tools.value };
        defer sink.deinit();

        try sink.emitEvents(try rs.pushChunk(a, null, "<tool_call>{\"name\":\"lookup\",\"arguments\":[1", false));
        try sink.emitEvents(try rs.onKeepalive(a, testing.io, null));
        try testing.expectEqual(@as(u32, 0), sink.call_item_index);
        try sink.emitEvents(try rs.pushChunk(a, null, "]}</tool_call><think>late</think><tool_call>{\"name\":\"lookup\",\"arguments\":{\"id\":2}}</tool_call>", false));

        var ended = try reply_mod.settle(a, .{ .text = rs.raw_text.items, .source = .{ .gated = null }, .finish_reason = "stop", .finish_details = null }, .{
            .reading = .text,
            .stops = &.{},
            .normalize = true,
            .has_tools = true,
            .tools_json = tools_json,
            .allow_parallel = true,
            .dialect = null,
            .opens_think = false,
        });
        defer ended.deinit(a);
        const reply_calls = ended.reply.?.calls;
        const split = think_tags.splitThinkBlock(.text, ended.text, true, false);
        var out_buf = std.ArrayList(u8).empty;
        defer out_buf.deinit(a);
        var emitted_tcs = std.ArrayList(chat_mod.ToolCall).empty;
        defer {
            for (emitted_tcs.items) |tc| a.free(tc.id);
            emitted_tcs.deinit(a);
        }
        try testing.expectError(
            error.OpenedCallMoved,
            emitResponsesOutputItems(a, &wire.conn, &seq_num, true, parsed_tools.value, &sink, &rs.tool_stream, &out_buf, &emitted_tcs, split.reasoning_content, null, reply_calls),
        );
    }
}

// ─── WebSocket transport for /v1/responses ────────────────────────────────

const WsConnT = ws_mod.WsConn(Conn);

/// Connection-local LRU cache for `store: false` continuations on a WS session.
/// Bounded by `cap` (default 64) so long sessions cannot grow unboundedly.
/// Each entry owns its arena (StoredResponse.deinit frees both).
const WsLocalCache = struct {
    const default_cap: usize = 64;

    map: std.StringHashMapUnmanaged(*responses_mod.StoredResponse) = .{},
    order: std.DoublyLinkedList = .{},
    cap: usize = default_cap,
    gpa: std.mem.Allocator,

    fn put(self: *WsLocalCache, sr: *responses_mod.StoredResponse) !void {
        if (self.map.fetchRemove(sr.id)) |kv| {
            self.order.remove(&kv.value.list_node);
            kv.value.deinit();
        }
        if (self.cap == 0) {
            sr.deinit();
            return;
        }
        while (self.map.count() >= self.cap) {
            const tail = self.order.last orelse break;
            const victim: *responses_mod.StoredResponse = @fieldParentPtr("list_node", tail);
            _ = self.map.remove(victim.id);
            self.order.remove(tail);
            victim.deinit();
        }
        try self.map.put(self.gpa, sr.id, sr);
        self.order.prepend(&sr.list_node);
    }

    fn get(self: *WsLocalCache, id: []const u8) ?*responses_mod.StoredResponse {
        const sr = self.map.get(id) orelse return null;
        self.order.remove(&sr.list_node);
        self.order.prepend(&sr.list_node);
        return sr;
    }

    fn evict(self: *WsLocalCache, id: []const u8) void {
        if (self.map.fetchRemove(id)) |kv| {
            self.order.remove(&kv.value.list_node);
            kv.value.deinit();
        }
    }

    fn deinit(self: *WsLocalCache) void {
        while (self.order.first) |n| {
            const sr: *responses_mod.StoredResponse = @fieldParentPtr("list_node", n);
            self.order.remove(n);
            _ = self.map.remove(sr.id);
            sr.deinit();
        }
        self.map.deinit(self.gpa);
    }
};

/// Returns the call_id of the first `function_call_output` input item that
/// has no matching `function_call` in the prev response's history (or in
/// the same input list, for parallel tool-call replies). Returns null if
/// every output has a matching call.
fn orphanFunctionCallOutputId(input_val: std.json.Value, prev_history: ?[]const chat_mod.Message) ?[]const u8 {
    if (input_val != .array) return null;
    var known: std.StringHashMapUnmanaged(void) = .{};
    defer known.deinit(std.heap.page_allocator);
    for (prev_history orelse &.{}) |m| {
        if (m.tool_calls) |tcs| for (tcs) |tc| {
            _ = known.put(std.heap.page_allocator, tc.id, {}) catch {};
        };
    }
    for (input_val.array.items) |item| {
        if (item != .object) continue;
        const t_v = item.object.get("type") orelse continue;
        if (t_v != .string or !std.mem.eql(u8, t_v.string, "function_call")) continue;
        const cid_v = item.object.get("call_id") orelse continue;
        if (cid_v == .string) {
            _ = known.put(std.heap.page_allocator, cid_v.string, {}) catch {};
        }
    }
    for (input_val.array.items) |item| {
        if (item != .object) continue;
        const t_v = item.object.get("type") orelse continue;
        if (t_v != .string or !std.mem.eql(u8, t_v.string, "function_call_output")) continue;
        const cid_v = item.object.get("call_id") orelse return "";
        if (cid_v != .string) return "";
        if (!known.contains(cid_v.string)) return cid_v.string;
    }
    return null;
}

fn wsBridgeSend(impl: *anyopaque, data: []const u8) anyerror!void {
    const ws_conn: *WsConnT = @ptrCast(@alignCast(impl));
    try ws_conn.writeText(data);
}

/// A WS turn's generation failure: the error frame, with the mapping every HTTP surface takes.
fn wsGenerationErrorTurn(allocator: std.mem.Allocator, ws_conn: *WsConnT, err: anyerror) !void {
    const ws_wire = try generation_stream.mapGenerationError(allocator, err);
    defer ws_wire.deinit(allocator);
    return wsSendEnvelope(allocator, ws_conn, ws_wire.envelope());
}

fn wsSendErrorTurn(allocator: std.mem.Allocator, ws_conn: *WsConnT, status: u32, code: []const u8, message: []const u8) !void {
    return wsSendEnvelope(allocator, ws_conn, http.ErrorEnvelope.refusal(status, code, message));
}

fn wsSendEnvelope(allocator: std.mem.Allocator, ws_conn: *WsConnT, envelope: http.ErrorEnvelope) !void {
    const err_frame = try envelope.wsFrame(allocator);
    defer allocator.free(err_frame);
    try ws_conn.writeText(err_frame);
}

/// How a WebSocket turn gets its model, as its HTTP twin does: `hold` routes and holds the turn's `model`, or sends
/// the turn's refusal and gives null; `release` ends the hold when the turn ends.
pub const TurnModels = struct {
    hold: *const fn (std.mem.Allocator, *Conn, []const u8) anyerror!?*LoadedModel,
    release: *const fn (*LoadedModel) void,
};

/// How a Responses WebSocket ends: the close frame `handleResponsesWebSocket` sends, none when the peer is gone.
const WsEnd = struct { code: ?u16, reason: []const u8 = "" };

fn wsEndOf(err: anyerror, message_limit: usize, reason_buf: *[123]u8) WsEnd {
    return switch (err) {
        error.WsClosed => .{ .code = null },
        error.Shutdown => .{ .code = 1001, .reason = "server shutting down" },
        error.WsProtocol => .{ .code = 1002, .reason = "protocol error" },
        error.WsFraming => .{ .code = 1009, .reason = "empty fragments over the 8 KiB framing allowance" },
        error.ReadStalled => .{ .code = 1008, .reason = "a frame stalled past the read limit" },
        error.WsTooLarge => blk: {
            const msg = http_conn.payloadTooLargeMessage(reason_buf, null, message_limit);
            log.warn("[http] WS 1009: {s}\n", .{msg});
            break :blk .{ .code = 1009, .reason = msg };
        },
        else => blk: {
            log.warn("WS /v1/responses ended: {s}\n", .{@errorName(err)});
            break :blk .{ .code = 1011, .reason = "internal error" };
        },
    };
}

/// Drive a WebSocket connection that bridges to /v1/responses.
pub fn handleResponsesWebSocket(
    allocator: std.mem.Allocator,
    stream: *Conn,
    headers: []const u8,
    models: TurnModels,
) !void {
    ws_mod.handshake(stream, headers) catch |err| switch (err) {
        error.WsHandshake => {
            log.warn("WS handshake refused: no Sec-WebSocket-Key\n", .{});
            return sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "A WebSocket upgrade needs its Sec-WebSocket-Key header", 400);
        },
        else => return err,
    };
    log.info("WS /v1/responses connected\n", .{});

    var ws_conn = WsConnT.init(stream, &server_state.max_request_bytes);
    ws_conn.frame_limit_ms = http_conn.REQUEST_READ_LIMIT_MS;
    defer ws_conn.deinit(allocator);
    var reason_buf: [123]u8 = undefined;
    const end = wsServeTurns(allocator, stream, &ws_conn, models) catch |err| wsEndOf(err, ws_conn.message_limit, &reason_buf);
    if (end.code) |code| ws_conn.writeClose(code, end.reason) catch {};
}

/// The frame loop, one iteration per inbound message, until the socket ends: every end returns or raises here, so
/// one sender closes it.
fn wsServeTurns(allocator: std.mem.Allocator, stream: *Conn, ws_conn: *WsConnT, models: TurnModels) !WsEnd {
    var local_cache: WsLocalCache = .{ .gpa = allocator };
    defer local_cache.deinit();

    var bridge: WsBridge = .{ .impl = ws_conn, .sendTextFn = &wsBridgeSend, .allocator = allocator };
    defer bridge.reset();

    while (true) {
        if (server_state.shutdown_requested.load(.acquire)) return error.Shutdown;
        const msg = try ws_conn.readMessage(allocator);
        defer allocator.free(msg.payload);

        switch (msg.opcode) {
            .close => return .{ .code = 1000 },
            .ping => {
                try ws_conn.writePong(msg.payload);
                continue;
            },
            .pong => continue,
            .text => {},
            .binary => {
                try wsSendErrorTurn(allocator, ws_conn, 400, "invalid_request_error", "A Responses WebSocket message is JSON in a text frame; a binary frame is not accepted");
                return .{ .code = 1003, .reason = "binary frames are not accepted" };
            },
            else => return error.WsProtocol,
        }

        if (chat_mod.jsonNestingExceeds(msg.payload, chat_mod.max_json_nesting)) {
            try wsSendErrorTurn(allocator, ws_conn, 400, "invalid_request_error", "JSON nesting is too deep");
            continue;
        }
        const parsed = switch (try request_model.parseBodyObject(allocator, msg.payload)) {
            .ok => |doc| doc,
            .duplicate_model => {
                try wsSendErrorTurn(allocator, ws_conn, 400, "invalid_request_error", request_model.duplicate_model_message);
                continue;
            },
            .invalid_json => {
                try wsSendErrorTurn(allocator, ws_conn, 400, "invalid_request_error", "Invalid JSON in request body");
                continue;
            },
            .not_object => {
                try wsSendErrorTurn(allocator, ws_conn, 400, "invalid_request_error", "Request must be a JSON object");
                continue;
            },
        };
        defer parsed.deinit();
        const root = parsed.object;
        const type_val = root.get("type");
        if (type_val == null or type_val.? != .string or !std.mem.eql(u8, type_val.?.string, "response.create")) {
            try wsSendErrorTurn(allocator, ws_conn, 400, "invalid_request_error", "Expected type=response.create");
            continue;
        }
        if (root.get("stream") != null or root.get("stream_options") != null or root.get("background") != null) {
            try wsSendErrorTurn(allocator, ws_conn, 400, "invalid_request_error", "stream/stream_options/background are not allowed over WebSocket");
            continue;
        }

        const prev_id_owned: ?[]const u8 = if (root.get("previous_response_id")) |v|
            (if (v == .string) v.string else null)
        else
            null;
        const store = responseStore();
        var prev_history: ?[]const chat_mod.Message = null;
        var prev_held: ?*responses_mod.StoredResponse = null;
        defer if (prev_held) |sr| store.release(sr);
        if (prev_id_owned) |pid| {
            if (local_cache.get(pid)) |sr| {
                prev_history = sr.history;
            } else if (store.acquire(pid)) |sr| {
                prev_held = sr;
                prev_history = sr.history;
            } else {
                local_cache.evict(pid);
                try wsSendErrorTurn(allocator, ws_conn, 404, "previous_response_not_found", "previous_response_id not found");
                continue;
            }
        }
        const prev_in_local = prev_id_owned != null and prev_held == null;

        if (prev_id_owned) |pid| {
            if (root.get("input")) |input_v| {
                if (orphanFunctionCallOutputId(input_v, prev_history)) |_| {
                    local_cache.evict(pid);
                    try wsSendErrorTurn(allocator, ws_conn, 400, "invalid_request_error", "function_call_output references a missing call_id");
                    continue;
                }
            }
        }

        var fault_buf: [384]u8 = undefined;
        const turn_req = switch (request_fields.check(.responses, &fault_buf, root)) {
            .fault => |why| {
                try wsSendErrorTurn(allocator, ws_conn, 400, "invalid_request_error", why);
                continue;
            },
            .ok => |c| c,
        };
        const want_user_store: bool = turn_req.flag("store") orelse true;
        const body = try buildResponsesBodyFromWsRequest(allocator, root);
        defer allocator.free(body);

        stream.ws_mode = &bridge;
        defer stream.ws_mode = null;

        bridge.reset();
        const model_id = turn_req.text("model") orelse "";
        const lm = (try models.hold(allocator, stream, model_id)) orelse continue;
        defer models.release(lm);
        var kept: ?*responses_mod.StoredResponse = null;
        const turn_result = handleResponses(allocator, stream, body, lm, .{ .prev_history = prev_history, .kept = if (want_user_store) null else &kept });
        if (kept) |sr| local_cache.put(sr) catch sr.deinit();
        turn_result catch |err| {
            log.warn("WS handleResponses error: {s}\n", .{@errorName(err)});
            wsGenerationErrorTurn(allocator, ws_conn, err) catch {};
            continue;
        };

        if (prev_in_local) {
            const turn_failed = bridge.captured_status != null and !std.mem.eql(u8, bridge.captured_status.?, "completed");
            if (turn_failed) local_cache.evict(prev_id_owned.?);
        }
    }
}

/// Reshape a WS `response.create` JSON object into an OpenAI-Responses HTTP request body.
fn buildResponsesBodyFromWsRequest(allocator: std.mem.Allocator, root: std.json.ObjectMap) ![]u8 {
    var buf = std.ArrayList(u8).empty;
    defer buf.deinit(allocator);
    try buf.append(allocator, '{');
    var first = true;
    var stream_seen = false;
    var store_seen = false;
    var iter = root.iterator();
    while (iter.next()) |entry| {
        const k = entry.key_ptr.*;
        if (std.mem.eql(u8, k, "type")) continue;
        if (std.mem.eql(u8, k, "stream")) stream_seen = true;
        if (std.mem.eql(u8, k, "store")) store_seen = true;
        if (!first) try buf.append(allocator, ',');
        first = false;
        const ek = try jsonEscape(allocator, k);
        defer allocator.free(ek);
        try buf.appendSlice(allocator, ek);
        try buf.append(allocator, ':');
        if (std.mem.eql(u8, k, "stream") or std.mem.eql(u8, k, "store")) {
            try buf.appendSlice(allocator, "true");
        } else {
            try json_text.appendValue(allocator, &buf, entry.value_ptr.*);
        }
    }
    if (!stream_seen) {
        if (!first) try buf.append(allocator, ',');
        first = false;
        try buf.appendSlice(allocator, "\"stream\":true");
    }
    if (!store_seen) {
        if (!first) try buf.append(allocator, ',');
        try buf.appendSlice(allocator, "\"store\":true");
    }
    try buf.append(allocator, '}');
    return try buf.toOwnedSlice(allocator);
}

fn renderQwenForResponsesTest(a: std.mem.Allocator, messages: []const chat_mod.Message) ![]const u8 {
    var config = (try @import("arch_fixtures_test.zig").qwenChatConfig(a)) orelse return error.SkipZigTest;
    defer config.dropCompiled();
    const tools = "[{\"type\":\"function\",\"function\":{\"name\":\"lookup\",\"parameters\":{\"type\":\"object\",\"properties\":{\"id\":{\"type\":\"integer\"}}}}}]";
    return chat_mod.renderChatTemplate(a, messages, &config, tools, null, true, null, false);
}

test "Responses: a stored reasoning turn renders as the model's own think block" {
    const a = testing.allocator;
    const calls = [_]chat_mod.ToolCall{.{ .id = "c1", .name = "lookup", .arguments = "{\"id\":1}" }};
    // The Qwen3.8 template reads only reasoning_content; an inline <think> in content renders as literal text.
    const inline_think = [_]chat_mod.Message{
        .{ .role = "user", .content = "compare" },
        .{ .role = "assistant", .content = "<think>inspect it</think>", .tool_calls = &calls },
        .{ .role = "tool", .content = "done", .tool_call_id = "c1" },
    };
    const field = [_]chat_mod.Message{
        inline_think[0],
        .{ .role = "assistant", .content = "", .reasoning_content = "inspect it", .tool_calls = &calls },
        inline_think[2],
    };
    const r_inline = try renderQwenForResponsesTest(a, &inline_think);
    defer a.free(r_inline);
    const r_field = try renderQwenForResponsesTest(a, &field);
    defer a.free(r_field);
    try testing.expect(std.mem.indexOf(u8, r_field, "<think>\ninspect it\n</think>\n\n<tool_call>") != null);
    try testing.expect(std.mem.indexOf(u8, r_inline, "<think>\ninspect it\n</think>") == null);
}

test "a generation refusal reaches the client whole: the longest of each kind, in each dialect, streamed or not, and over the WebSocket" {
    const t = std.testing;
    const a = t.allocator;
    const forward_refusal = @import("forward_refusal.zig");
    const wide: u64 = std.math.maxInt(u64) >> 1;
    const most: u32 = std.math.maxInt(u32);
    const fits = model_registry_mod.MemoryContextRefusal{ .requested = wide, .maximum = most, .needed = wide, .available = wide, .kv_bits = wide, .chunk = wide, .asked_max_tokens = most, .fitting_max_tokens = most };
    var alone = fits;
    alone.fitting_max_tokens = 0;
    // A stored text at its store's whole capacity, with a quote and a line break the wire escapes.
    var forward: [@typeInfo(@FieldType(forward_refusal.Text, "buf")).array.len]u8 = @splat('f');
    forward[0] = '"';
    forward[1] = '\n';
    var media: @import("vision_queue.zig").MediaRefusal = .{ .server_error = false };
    @memset(&media.buf, 'm');
    media.len = media.buf.len;
    const Kind = struct { err: anyerror, context: ?model_registry_mod.MemoryContextRefusal = null, forward: bool = false, media: bool = false };
    var failures: usize = 0;
    var seq: u64 = 0;
    for ([_]Kind{ .{ .err = error.PrefillDoesNotFit, .context = fits }, .{ .err = error.PrefillDoesNotFit, .context = alone }, .{ .err = error.PrefillChunkDoesNotFit, .forward = true }, .{ .err = error.MediaRefused, .media = true } }) |kind| {
        const want = if (kind.context) |c| try bills.memoryContextRefusalMessage(a, c) else try a.dupe(u8, if (kind.forward) &forward else media.text());
        defer a.free(want);
        const esc = try http.jsonEscape(a, want);
        defer a.free(esc);
        for ([_]?generation_stream.ErrorSurface{ .openai, .anthropic, .{ .responses = &seq }, null }) |surface| for ([_]bool{ false, true }) |streamed| {
            if (surface == null and streamed) continue;
            var sv: [2]std.posix.fd_t = undefined;
            try t.expect(std.c.socketpair(1, 1, 0, &sv) == 0);
            defer _ = std.c.close(sv[1]);
            var conn: Conn = undefined;
            Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, t.io);
            conn.sse_headers_sent = streamed;
            server_state.slot_memory_context_refusal = kind.context;
            server_state.slot_forward_refusal = if (kind.forward) blk: {
                forward_refusal.record(&forward);
                break :blk forward_refusal.take();
            } else null;
            server_state.slot_media_refusal = if (kind.media) media else null;
            if (surface) |s| {
                try generation_stream.sendGenerationError(a, &conn, kind.err, s);
            } else {
                var limit = std.atomic.Value(usize).init(1 << 20);
                var ws_conn = WsConnT.init(&conn, &limit);
                try wsGenerationErrorTurn(a, &ws_conn, kind.err);
            }
            _ = std.c.close(sv[0]);
            var buf: [16384]u8 = undefined;
            const raw = http_conn.readAllFromPair(sv[1], &buf);
            if (std.mem.indexOf(u8, raw, esc) == null) {
                failures += 1;
                std.debug.print("{s} on {s}{s}: the wire lacks the refusal's {d}-byte text\n", .{ @errorName(kind.err), if (surface) |s| @tagName(s) else "websocket", if (streamed) " (streamed)" else "", want.len });
            }
        };
    }
    try t.expectEqual(@as(usize, 0), failures);
}

test "WsLocalCache bounds entries at cap and evicts LRU cleanly without leaks" {
    const t = std.testing;
    const makeStored = struct {
        fn make(gpa: std.mem.Allocator, id: []const u8) !*responses_mod.StoredResponse {
            const sr = try gpa.create(responses_mod.StoredResponse);
            errdefer gpa.destroy(sr);
            var arena = std.heap.ArenaAllocator.init(gpa);
            errdefer arena.deinit();
            const a = arena.allocator();
            sr.* = .{
                .id = try a.dupe(u8, id),
                .created_at = 0,
                .model = try a.dupe(u8, "m"),
                .status = try a.dupe(u8, "completed"),
                .body_json = try a.dupe(u8, "{}"),
                .history = &.{},
                .arena = arena,
            };
            return sr;
        }
    }.make;

    var cache: WsLocalCache = .{ .gpa = t.allocator, .cap = 3 };
    defer cache.deinit();

    try cache.put(try makeStored(t.allocator, "r1"));
    try cache.put(try makeStored(t.allocator, "r2"));
    try cache.put(try makeStored(t.allocator, "r3"));
    try t.expectEqual(@as(usize, 3), cache.map.count());

    // Touch r1 so r2 becomes the LRU victim.
    try t.expect(cache.get("r1") != null);
    try cache.put(try makeStored(t.allocator, "r4"));
    try t.expectEqual(@as(usize, 3), cache.map.count());
    try t.expect(cache.get("r2") == null);
    try t.expect(cache.get("r1") != null);
    try t.expect(cache.get("r3") != null);
    try t.expect(cache.get("r4") != null);

    // Default cap bounds long chains cleanly.
    var wide: WsLocalCache = .{ .gpa = t.allocator };
    defer wide.deinit();
    var id_buf: [32]u8 = undefined;
    for (0..WsLocalCache.default_cap + 16) |i| {
        const id = try std.fmt.bufPrint(&id_buf, "chain_{d}", .{i});
        try wide.put(try makeStored(t.allocator, id));
    }
    try t.expectEqual(WsLocalCache.default_cap, wide.map.count());
    try t.expect(wide.get("chain_0") == null);
    try t.expect(wide.get("chain_15") == null);
    try t.expect(wide.get("chain_16") != null);
}
