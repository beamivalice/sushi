const std = @import("std");
const json_text = @import("text/json_text.zig");
const request_model = @import("request_model.zig");
const request_parse = @import("request_parse.zig");
const request_fields = @import("request_fields.zig");
const http = @import("http.zig");
const tokenizer_mod = @import("text_chat.zig").tokenizer;
const generate_mod = @import("generate.zig");
const decode_constraints = @import("text_chat.zig").decode_constraints;
const chat_mod = @import("text_chat.zig").chat;
const reply_tags = @import("text_chat.zig").reply_tags;
const tool_syntax = @import("text_chat.zig").tool_syntax;
const think_tags = @import("text_chat.zig").think_tags;
const tool_calls_mod = @import("text_chat.zig").tool_calls;
const rp_mod = @import("text_chat.zig").reasoning_protocol;
const model_mod = @import("model.zig");
const effort_mod = @import("effort.zig");
const log = @import("log.zig");
const responses_mod = @import("responses.zig");
const scheduler_mod = @import("scheduler/state.zig");
const model_registry_mod = @import("model_registry.zig");
const model_settings = @import("model_settings.zig");
const generation_stream = @import("generation_stream.zig");
const http_conn = @import("http_conn.zig");
const ws_mod = @import("ws.zig");
const bills = @import("billing/root.zig");
const request_arm = @import("request_arm.zig");
const request_admission = @import("request_admission.zig");
const request_ingress = @import("request_ingress.zig");
const reply_stream = @import("text_chat.zig").reply_stream;
const stream_pump = @import("stream_pump.zig");
const reply_pump = @import("reply_pump.zig");
const request_media = @import("media_types.zig");
const request_policy = @import("request_policy.zig");
const io_util = @import("io_util.zig");
const err_name = @import("err_name.zig");
const trunk = @import("trunk.zig");
const reply_mod = @import("text_chat.zig").reply;
const tool_progress = @import("text_chat.zig").tool_progress;
const server_state = @import("server_state.zig");
const expectError = @import("test_expect.zig").expectError;
const runtime_state = @import("runtime_state.zig");

const LoadedModel = model_registry_mod.LoadedModel;
const Conn = http_conn.Conn;
const WsBridge = http_conn.WsBridge;
const EffortNotice = request_policy.EffortNotice;
const Stopwatch = io_util.Stopwatch;
const JsonWriter = json_text.JsonWriter;
const testing = std.testing;

/// In-memory store for OpenAI Responses API state (`store: true` requests).
/// Bounded LRU; lost on restart. `serve` makes it before the first connection and drops it after the last.
var global_response_store: ?responses_mod.ResponseStore = null;
const RESPONSE_STORE_CAP: usize = 256;
const RESPONSE_STORE_MAX_BYTES: usize = responses_mod.ResponseStore.default_max_bytes;
const DEFAULT_STRUCTURED_OUTPUT_MAX_TOKENS: u32 = 2048;

pub fn initGlobalResponseStore(io: std.Io, gpa: std.mem.Allocator) void {
    std.debug.assert(global_response_store == null);
    global_response_store = responses_mod.ResponseStore.initWithByteCap(io, gpa, RESPONSE_STORE_CAP, RESPONSE_STORE_MAX_BYTES);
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
    /// Pre-parsed root object (`.parse_numbers = false`) from WebSocket ingress so the turn is parsed once.
    preparsed_root: ?std.json.ObjectMap = null,
    /// WebSocket turns always stream events and store the resulting turn (into `kept` when `store: false`).
    ws_force_stream_and_store: bool = false,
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
        try http_conn.sendResponse(stream, "200 OK", "application/json", sr.body_json);
    } else {
        try http_conn.sendErrorResponse(allocator, stream, "404 Not Found", "not_found", "Response not found", 404);
    }
}

pub fn handleResponsesDelete(allocator: std.mem.Allocator, stream: *Conn, id: []const u8) !void {
    if (responseStore().delete(id)) {
        const esc_id = try json_text.jsonEscape(allocator, id);
        defer allocator.free(esc_id);
        const body = try std.fmt.allocPrint(allocator,
            \\{{"id":{s},"object":"response","deleted":true}}
        , .{esc_id});
        defer allocator.free(body);
        try http_conn.sendResponse(stream, "200 OK", "application/json", body);
    } else {
        try http_conn.sendErrorResponse(allocator, stream, "404 Not Found", "not_found", "Response not found", 404);
    }
}

const ResponsesToolIndex = struct {
    by_name: std.StringHashMapUnmanaged(?[]const u8) = .empty,

    fn init(allocator: std.mem.Allocator, tools_val: ?std.json.Value) !ResponsesToolIndex {
        var idx: ResponsesToolIndex = .{};
        errdefer idx.deinit(allocator);
        const tv = tools_val orelse return idx;
        if (tv == .array and tv.array.items.len > 0) {
            const cap: u32 = @intCast(@min(tv.array.items.len, std.math.maxInt(u32)));
            try idx.by_name.ensureTotalCapacity(allocator, cap);
        }
        var it = request_parse.responsesFunctions(tv);
        while (it.next()) |f| {
            const holder = if (f.namespace == null) request_parse.functionHolder(f.tool) else f.tool;
            const n = holder.get("name") orelse continue;
            if (n != .string) continue;
            // First declaration wins, matching `request_parse.findResponsesFunction`.
            const gop = try idx.by_name.getOrPut(allocator, n.string);
            if (!gop.found_existing) gop.value_ptr.* = f.namespace;
        }
        return idx;
    }

    fn deinit(self: *ResponsesToolIndex, allocator: std.mem.Allocator) void {
        self.by_name.deinit(allocator);
    }
};

const EvaluatedCall = struct {
    drop_reason: ?[]const u8,
    namespace: ?[]const u8,
};

fn evaluateResponsesCall(allocator: std.mem.Allocator, tool_index: *const ResponsesToolIndex, tc: tool_syntax.ParsedToolCall) EvaluatedCall {
    const ns = tool_index.by_name.get(tc.name) orelse return .{
        .drop_reason = "undeclared tool call",
        .namespace = null,
    };
    if (!isJsonObjectString(allocator, tc.arguments)) return .{
        .drop_reason = "tool call with non-object arguments",
        .namespace = null,
    };
    return .{
        .drop_reason = null,
        .namespace = ns,
    };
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
fn responsesMessageTextWithEvals(reading: reply_tags.Reading, opens_think: bool, calls: ?[]const tool_syntax.ParsedToolCall, evals: []const EvaluatedCall, text: []const u8, content: []const u8) ?[]const u8 {
    const cs = calls orelse return content;
    for (evals) |ev| {
        if (ev.drop_reason != null) continue;
        const preamble = reply_mod.preambleOf(.{ .reading = reading, .dialect = null, .opens_think = opens_think }, text, content, cs);
        return if (preamble.len > 0) preamble else null;
    }
    return content;
}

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
    var scanner = std.json.Scanner.initCompleteInput(allocator, text);
    defer scanner.deinit();
    const first = scanner.peekNextTokenType() catch return false;
    if (first != .object_begin) return false;
    scanner.skipValue() catch return false;
    const end_tok = scanner.next() catch return false;
    return end_tok == .end_of_document;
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
    const parsed = (try request_ingress.parseBodyObject(allocator, stream, body, "/v1/responses/compact", false)) orelse return;
    defer parsed.deinit();
    const root = parsed.object;

    const req = (try request_ingress.checkFields(.compact, allocator, stream, root, "/v1/responses/compact", false)) orelse return;

    // ── model (required) ──
    const model_id: []const u8 = req.text("model") orelse "";
    if (model_id.len == 0) {
        try http_conn.sendErrorResponse(allocator, stream, "422 Unprocessable Entity", "invalid_request_error", "model is required", 422);
        return;
    }

    // ── input (required) ──
    const input_val = root.get("input") orelse {
        try http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "'input' is a required field", 400);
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
            try http_conn.sendErrorResponse(allocator, stream, "404 Not Found", "not_found", "previous_response_id not found", 404);
            return;
        };
        prev_messages = prev_held.?.history;
    }

    // ── parse → resolved message history ──
    // Compaction drops images, so none is decoded.
    var pi = responses_mod.parseInput(allocator, input_val, instructions, prev_messages, null, .{}) catch |err| {
        log.warn("POST /v1/responses/compact -> 400 (input parse: {s})\n", .{@errorName(err)});
        var msg_buf: [128]u8 = undefined;
        const msg = switch (err) {
            error.TooManyInputItems => request_parse.fieldFault(&msg_buf, "'input' may have at most {d} items", .{responses_mod.MAX_INPUT_ITEMS}),
            error.MissingCallId => "'call_id' is required and must be a non-empty string",
            error.MissingToolName => "'name' is required and must be a non-empty string",
            else => "Failed to parse input",
        };
        try http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", msg, 400);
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

    const esc_resp_id = try json_text.jsonEscape(allocator, resp_id);
    defer allocator.free(esc_resp_id);
    const esc_item_id = try json_text.jsonEscape(allocator, item_id);
    defer allocator.free(esc_item_id);
    const esc_blob = try json_text.jsonEscape(allocator, blob);
    defer allocator.free(esc_blob);

    const created_ts = io_util.nowSecs(stream.io);

    const out = try std.fmt.allocPrint(allocator,
        \\{{"id":{s},"object":"response.compaction","created_at":{d},"output":[{{"type":"compaction","id":{s},"encrypted_content":{s}}}],"usage":{{"input_tokens":0,"output_tokens":0,"total_tokens":0,"input_tokens_details":{{"cached_tokens":0}},"output_tokens_details":{{"reasoning_tokens":0}}}}}}
    , .{ esc_resp_id, created_ts, esc_item_id, esc_blob });
    defer allocator.free(out);

    log.info("POST /v1/responses/compact ({d} msgs -> {d}b blob)\n", .{ pi.messages.items.len, blob.len });
    try http_conn.sendResponse(stream, "200 OK", "application/json", out);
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
        if (stream.isWs()) return err;
        log.err("  -> responses error: {s}\n", .{@errorName(err)});
        generation_stream.sendGenerationError(allocator, stream, err, .{ .responses = &seq_num }) catch {};
    };
}

/// Validated `/v1/responses` request parameters, reasoning settings, and tool policy.
/// Borrows JSON strings from `root`/`spelled`, which outlive it.
const ResponsesRequest = struct {
    instructions: ?[]const u8 = null,
    prev_id: ?[]const u8 = null,
    should_store: bool = true,
    store_echo: bool = true,
    is_stream: bool = false,
    text_format: responses_mod.TextFormat = .{ .kind = "text", .schema_value = null },
    wants_json: bool = false,
    json_object_schema_holder: ?std.json.Parsed(std.json.Value) = null,
    has_current_tool_output: bool = false,
    req_max_output_tokens: ?u32 = null,
    max_tokens: u32 = 0,
    temperature: f32 = 1.0,
    top_p: f32 = 1.0,
    top_k: u32 = 0,
    min_p: f32 = 0.0,
    frequency_penalty: f32 = 0.0,
    repeat_penalty: f32 = 1.0,
    presence_penalty: f32 = 0.0,
    max_tool_calls_echo: ?u32 = null,
    truncation_echo: []const u8 = "disabled",
    parallel_tool_calls_echo: bool = true,
    background_echo: bool = false,
    service_tier_echo: []const u8 = "default",
    safety_identifier_echo: ?[]const u8 = null,
    prompt_cache_key_echo: ?[]const u8 = null,
    seed: ?u64 = null,
    ignore_eos: bool = false,
    stop_sequences: std.ArrayList([]const u8) = .empty,
    effort_notice: ?EffortNotice = null,
    enable_thinking: bool = false,
    reasoning_budget: i32 = -1,
    template_effort: ?[]const u8 = null,
    tools_json: ?[]const u8 = null,
    tools_json_owned: bool = false,
    has_tools: bool = false,
    tool_choice: tool_calls_mod.ToolChoice = .auto,
    tool_choice_instruction: ?[]const u8 = null,
    active_has_tools: bool = false,
    active_tools_json: ?[]const u8 = null,
    active_tool_choice_instruction: ?[]const u8 = null,
    model_name: []const u8 = "",
    cache_key: u64 = 0,
    prefix_cache_mode: request_parse.PrefixCacheMode = .read_write,
    kv_quant_override: ?trunk.KVQuantConfig = null,
    spec_flags: request_ingress.SpecFlags = .{ .enable_drafter = false, .enable_mtp = false, .allow_batch_mtp = true },

    fn deinit(self: *ResponsesRequest, allocator: std.mem.Allocator) void {
        if (self.tools_json_owned) {
            if (self.tools_json) |tj| allocator.free(tj);
        }
        if (self.tool_choice_instruction) |ins| allocator.free(ins);
        if (self.effort_notice) |n| n.deinit(allocator);
        self.stop_sequences.deinit(allocator);
        if (self.json_object_schema_holder) |*p| p.deinit();
    }

    fn grammarSchema(self: *const ResponsesRequest) ?std.json.Value {
        if (self.json_object_schema_holder) |*p| return p.value;
        return self.text_format.schema_value;
    }
};

fn parseResponsesTextFormat(
    allocator: std.mem.Allocator,
    stream: *Conn,
    root: std.json.ObjectMap,
    out: *ResponsesRequest,
) !bool {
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
        try http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "text.format.schema must be a JSON object when format.type is json_schema (use {\"type\":\"json_object\"} for unconstrained JSON)", 400);
        return false;
    }
    out.text_format = text_format;
    out.wants_json = std.mem.eql(u8, text_format.kind, "json_schema") or std.mem.eql(u8, text_format.kind, "json_object");
    // Belt + braces, mirroring the chat-completions path: bare `json_object`
    // carries no schema, so without a synthesized permissive one there is no
    // grammar constraint at all and prompt-ignoring models (Gemma 3 wraps the
    // object in a ```json fence — caught live by llmprobe
    // structured-json-mode-valid, 2026-06-10) emit invalid JSON.
    if (text_format.schema_value == null and std.mem.eql(u8, text_format.kind, "json_object")) {
        out.json_object_schema_holder = std.json.parseFromSlice(std.json.Value, allocator, "{\"type\":\"object\",\"additionalProperties\":true}", .{}) catch null;
    }
    return true;
}

fn resolveResponsesReasoning(
    allocator: std.mem.Allocator,
    stream: *Conn,
    lm: *LoadedModel,
    req: request_fields.Checked(.responses),
    effort_snap: *const effort_mod.Snapshot,
    out: *ResponsesRequest,
) !bool {
    const tok = lm.tokenizer.?;
    const config = lm.config.?;
    const root = req.root;
    // Budget precedence as on chat: reasoning_budget_tokens > thinking.budget_tokens > the effort word's cap.
    var reasoning_cfg = responses_mod.parseReasoning(root.get("reasoning"));
    const effort_named = reasoning_cfg.effort != null;
    if (request_policy.nonWordEffort(root, .responses)) |v| {
        try request_policy.sendEffortValueRefusal(allocator, stream, lm, v, effort_snap, false);
        return false;
    }
    reasoning_cfg.effort = request_policy.responsesEffortWord(root, reasoning_cfg, config, effort_snap);
    var word_cfg: ?request_policy.ReasoningEffort = null;
    if (reasoning_cfg.effort) |word| {
        const served_arms = effort_mod.servedArmsIn(effort_snap, config.model_type);
        const cfg = request_policy.reasoningEffortFromWord(word, request_policy.effortWordOnly(allocator, lm, tok), if (served_arms) |*a| a.slice() else null) catch {
            const msg = try request_policy.effortRefusalFor(allocator, lm, word, effort_snap);
            defer allocator.free(msg);
            try http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", msg, 400);
            return false;
        };
        reasoning_cfg.effort = cfg.effort;
        out.effort_notice = try request_policy.holdEffortNotice(allocator, stream, request_policy.effortModelName(lm), cfg);
        word_cfg = cfg;
    }
    const thinking = request_policy.responsesThinking(req, reasoning_cfg.enable, word_cfg, effort_named, config, effort_snap);
    out.enable_thinking = thinking.enable;
    out.reasoning_budget = thinking.budget;
    out.template_effort = thinking.template;
    return true;
}

fn resolveResponsesTools(
    allocator: std.mem.Allocator,
    stream: *Conn,
    lm: *LoadedModel,
    root: std.json.ObjectMap,
    effort_snap: *const effort_mod.Snapshot,
    out: *ResponsesRequest,
) !bool {
    out.has_tools = request_parse.toolsDeclared(root);
    out.tool_choice = tool_calls_mod.parseToolChoice(root.get("tool_choice"));
    out.tool_choice_instruction = try out.tool_choice.instruction(allocator);
    if (out.tool_choice == .none) out.has_tools = false;

    if (out.has_tools) {
        if (root.get("tools")) |tools_val| if (tools_val == .array) {
            const reshaped = try responses_mod.buildToolsJson(allocator, tools_val.array);
            out.tools_json = reshaped;
            out.tools_json_owned = true;
            if (reshaped.len <= 2) out.has_tools = false; // "[]" — no function tools
        };
    }
    switch (tool_calls_mod.validateToolChoice(allocator, out.tool_choice, out.has_tools, out.tools_json)) {
        .none => {},
        .no_tools_declared => {
            log.warn("POST /v1/responses -> 400 (tool_choice forces a tool with no tools declared)\n", .{});
            try http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", request_arm.TOOL_CHOICE_REQUIRES_TOOLS, 400);
            return false;
        },
        .undeclared_name => {
            log.warn("POST /v1/responses -> 400 (tool_choice names an undeclared function)\n", .{});
            try http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", request_arm.TOOL_CHOICE_UNDECLARED, 400);
            return false;
        },
    }

    // Once tool outputs are supplied for a structured-output request, this turn
    // must produce the final JSON answer. Keeping tools available lets local
    // models reinterpret schema fields as fake tool calls and loop forever.
    const final_answer_mode = out.wants_json and out.has_current_tool_output;
    out.active_has_tools = out.has_tools and !final_answer_mode;
    out.active_tools_json = if (out.active_has_tools) out.tools_json else null;
    out.active_tool_choice_instruction = if (out.active_has_tools) out.tool_choice_instruction else null;
    if (!try request_policy.checkThinkingSupport(allocator, stream, lm, effort_snap, out.enable_thinking, false)) return false;
    if (final_answer_mode and out.has_tools) {
        log.info("[responses] final-answer mode - tools disabled after function_call_output\n", .{});
    }
    if (std.mem.eql(u8, out.text_format.kind, "json_schema")) if (out.text_format.holder) |holder| {
        if (request_parse.strictSchemaFault(allocator, .{ .obj = holder, .path = "text.format" }, out.active_has_tools)) |why| {
            defer allocator.free(why);
            log.warn("POST /v1/responses -> 400 (strict schema not enforceable)\n", .{});
            try http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", why, 400);
            return false;
        }
    };
    return true;
}

fn parseResponsesRequest(
    allocator: std.mem.Allocator,
    stream: *Conn,
    lm: *LoadedModel,
    req: request_fields.Checked(.responses),
    input_val: std.json.Value,
    turn: ResponsesTurn,
    out: *ResponsesRequest,
) !bool {
    const config = lm.config.?;
    const root = req.root;

    out.instructions = req.text("instructions");
    out.prev_id = req.text("previous_response_id");
    out.should_store = if (turn.ws_force_stream_and_store) true else (req.flag("store") orelse true);
    // A WebSocket `store:false` turn comes forced to store and is kept on its connection (`turn.kept`).
    out.store_echo = out.should_store and turn.kept == null;
    out.is_stream = if (turn.ws_force_stream_and_store) true else (req.flag("stream") orelse false);

    if (!try parseResponsesTextFormat(allocator, stream, root, out)) return false;
    out.has_current_tool_output = responses_mod.inputContainsFunctionCallOutput(input_val);

    // Track whether the user explicitly supplied max_output_tokens so we can
    // echo `null` (vs. our internal default) in the response envelope.
    out.req_max_output_tokens = blk: {
        const r = request_policy.resolveRequestMaxTokens(req.requestedMaxTokens(), 0);
        break :blk if (r > 0) r else null;
    };
    out.max_tokens = out.req_max_output_tokens orelse
        (if (out.wants_json) DEFAULT_STRUCTURED_OUTPUT_MAX_TOKENS else request_policy.filledMaxTokens(config));
    out.temperature = request_policy.samplingTemperature(config, req.number("temperature"));
    out.top_p = request_policy.samplingTopP(config, req.number("top_p"));
    out.top_k = request_policy.samplingTopK(config, req.topK());
    out.min_p = request_policy.samplingMinP(config, req.number("min_p"));
    out.frequency_penalty = req.additivePenalty("frequency_penalty");
    out.repeat_penalty = req.repeatPenalty();
    out.presence_penalty = req.additivePenalty("presence_penalty");

    // Echo fields (parsed but not consumed by generation; round-tripped back into the envelope).
    out.max_tool_calls_echo = if (req.whole("max_tool_calls")) |n| @intCast(n) else null;
    out.truncation_echo = req.truncation();
    out.parallel_tool_calls_echo = req.flag("parallel_tool_calls") orelse true;
    out.background_echo = req.flag("background") orelse false;
    // Honest rejection: there is no queue/poll machinery behind `background`.
    // Accepting it and running synchronously returns status "completed" on a
    // request the caller expects to come back "queued" — a silent lie strict
    // clients flag. The WS transport already rejects it at body-build time.
    if (out.background_echo) {
        try http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "background mode is not supported; remove \"background\": true and run the request synchronously", 400);
        return false;
    }
    out.service_tier_echo = req.text("service_tier") orelse "default";
    out.safety_identifier_echo = req.text("safety_identifier");
    out.prompt_cache_key_echo = req.text("prompt_cache_key");
    out.seed = req.seed();
    out.ignore_eos = req.flag("ignore_eos") orelse false;

    try req.stops(allocator, &out.stop_sequences);

    const effort_snap = effort_mod.snapshot();
    if (!try resolveResponsesReasoning(allocator, stream, lm, req, &effort_snap, out)) return false;
    if (!try resolveResponsesTools(allocator, stream, lm, root, &effort_snap, out)) return false;

    out.model_name = request_policy.servedModelId(lm, config);
    out.cache_key = request_parse.requestCacheKey(root);
    out.prefix_cache_mode = request_parse.effectivePrefixCacheMode(stream.prefix_cache_mode, req.flag("cache_prompt"));
    out.kv_quant_override = request_parse.parseKvQuantOverride(root);
    out.spec_flags = request_ingress.resolveSpecFlags(config, lm, req.flag("enable_drafter"), req.flag("enable_mtp"), req.flag("enable_batch_mtp"));
    return true;
}

/// Prepared `/v1/responses` conversation, retained `previous_response_id` handle, and rendered tokens.
/// `prev_held` stays acquired until `deinit` (after `storeResponse` copies the history).
const ResponsesPrompt = struct {
    prev_held: ?*responses_mod.StoredResponse = null,
    pi: responses_mod.ParsedInput = undefined,
    pi_init: bool = false,
    rf_allocs: std.ArrayList([]const u8) = .empty,
    instructed: ?[]chat_mod.Message = null,
    render_config: chat_mod.ChatConfig = undefined,
    rendered: request_ingress.RenderedPrompt = .{},
    tokenize_ns: u64 = 0,

    fn deinit(self: *ResponsesPrompt, allocator: std.mem.Allocator) void {
        self.rendered.deinit(allocator);
        if (self.instructed) |m| allocator.free(m);
        for (self.rf_allocs.items) |a| allocator.free(a);
        self.rf_allocs.deinit(allocator);
        if (self.pi_init) self.pi.deinit();
        if (self.prev_held) |sr| responseStore().release(sr);
    }

    fn promptMessages(self: *const ResponsesPrompt) []const chat_mod.Message {
        return self.instructed orelse self.pi.messages.items;
    }
};

fn responsesMediaRefusal(pi: *const responses_mod.ParsedInput) ?request_media.MediaFault {
    if (pi.n_images > chat_mod.MAX_REQUEST_IMAGES) return request_media.imageCountFault(pi.n_images);
    const f = pi.media_fault orelse return null;
    return switch (f.kind) {
        .undecodable_image => request_media.imageDecodeFault(.{ .list = "input", .index = f.item }, f.reason),
        .unsupported_audio => request_media.MediaFault.init(false, "input[{d}]: input_audio is not supported by this model", .{f.item}),
    };
}

fn prepareResponsesPrompt(
    allocator: std.mem.Allocator,
    stream: *Conn,
    lm: *LoadedModel,
    req: request_fields.Checked(.responses),
    cfg: *ResponsesRequest,
    input_val: std.json.Value,
    turn: ResponsesTurn,
    out: *ResponsesPrompt,
) !bool {
    const tok = lm.tokenizer.?;
    const chat_config = lm.chat_config.?;
    const config = lm.config.?;

    // Held to the end: the parsed input borrows it, and the stored record copies it only once the reply is done.
    var prev_messages: ?[]const chat_mod.Message = null;
    if (cfg.prev_id) |pid| {
        if (turn.prev_history) |h| prev_messages = h else {
            out.prev_held = responseStore().acquire(pid) orelse {
                try http_conn.sendErrorResponse(allocator, stream, "404 Not Found", "not_found", "previous_response_id not found", 404);
                return false;
            };
            prev_messages = out.prev_held.?.history;
        }
    }

    out.pi = responses_mod.parseInput(allocator, input_val, cfg.instructions, prev_messages, request_media.decodeImageUrlInto, request_media.visionPreprocFromConfig(config)) catch |err| {
        log.warn("POST /v1/responses -> 400 (input parse: {s})\n", .{@errorName(err)});
        var msg_buf: [128]u8 = undefined;
        const msg = switch (err) {
            error.TooManyInputItems => request_parse.fieldFault(&msg_buf, "'input' may have at most {d} items", .{responses_mod.MAX_INPUT_ITEMS}),
            error.MissingCallId => "'call_id' is required and must be a non-empty string",
            error.MissingToolName => "'name' is required and must be a non-empty string",
            else => "Failed to parse input",
        };
        try http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", msg, 400);
        return false;
    };
    out.pi_init = true;
    chat_mod.orderMessages(config.model_type, out.pi.messages.items);

    if (responsesMediaRefusal(&out.pi)) |fault| {
        log.warn("POST /v1/responses -> 400 ({s})\n", .{fault.text()});
        try http_conn.sendErrorResponse(allocator, stream, fault.status(), fault.errorType(), fault.text(), fault.code());
        return false;
    }
    if (out.pi.messages.items.len == 0) {
        try http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "No valid messages found in 'input'", 400);
        return false;
    }

    // Inject json_schema instruction into system msg (prompt-side belt).
    const grammar_schema = cfg.grammarSchema();
    if (shouldInjectResponsesJsonInstruction(cfg.wants_json, cfg.active_has_tools, cfg.active_tool_choice_instruction)) {
        const owned = try buildResponsesJsonInstruction(allocator, grammar_schema, cfg.active_has_tools);
        out.rf_allocs.append(allocator, owned) catch |err| {
            allocator.free(owned);
            return err;
        };
        out.instructed = try withJsonInstruction(allocator, out.pi.messages.items, owned, &out.rf_allocs);
        if (cfg.active_has_tools) {
            log.info("[grammar] injected JSON schema prompt while tools are available (mask deferred for tool calls)\n", .{});
        }
    }

    // Format chat template. Responses sees the same tokenize LRU as chat/messages
    // because they hash the same canonical (messages, tools, flags) tuple.
    var tokenize_sw = Stopwatch.init(stream.io);
    out.render_config = request_policy.renderConfigFor(chat_config, req.templateKwarg("preserve_thinking"), model_settings.shared().preserve_thinking_flag, config.overrides.preserve_thinking);
    try request_ingress.renderPromptWithSchema(allocator, stream.io, .{
        .lm = lm,
        .tok = tok,
        .chat_config = chat_config,
        .render_config = &out.render_config,
        .messages = out.promptMessages(),
        .tools_json = cfg.active_tools_json,
        .tool_choice_instruction = cfg.active_tool_choice_instruction,
        .enable_thinking = cfg.enable_thinking,
        .effort = cfg.template_effort,
        .continue_final = false,
        .use_cache = true,
        .has_schema = grammar_schema != null,
        .has_tools = cfg.active_has_tools,
        .reasoning_budget = cfg.reasoning_budget,
    }, &out.rendered);
    cfg.enable_thinking = out.rendered.enable_thinking;
    out.tokenize_ns = tokenize_sw.read();
    return true;
}

/// Pre-rendered response id, escaped model name, and echoed JSON fragments shared
/// between the streaming skeleton (`response.created` / `.in_progress`) and final envelope.
const OwnedResponseEcho = struct {
    resp_id: []const u8,
    esc_resp_id: []const u8,
    esc_model: []const u8,
    echo_tools_json: []const u8,
    echo_tool_choice_json: []const u8,
    echo_text_json: []const u8,
    echo_reasoning_json: []const u8,
    echo_metadata_json: []const u8,
    echo: ResponseEcho,

    fn init(allocator: std.mem.Allocator, io: std.Io, root: std.json.ObjectMap, cfg: *const ResponsesRequest) !OwnedResponseEcho {
        const resp_id = try responses_mod.makeId(io, allocator, "resp");
        errdefer allocator.free(resp_id);
        const esc_resp_id = try json_text.jsonEscape(allocator, resp_id);
        errdefer allocator.free(esc_resp_id);
        const esc_model = try json_text.jsonEscape(allocator, cfg.model_name);
        errdefer allocator.free(esc_model);
        const echo_tools_json = try renderResponsesToolsEcho(allocator, root.get("tools"));
        errdefer allocator.free(echo_tools_json);
        const echo_tool_choice_json = try renderResponsesToolChoiceEcho(allocator, root.get("tool_choice"));
        errdefer allocator.free(echo_tool_choice_json);
        const echo_text_json = try renderResponsesTextEcho(allocator, root);
        errdefer allocator.free(echo_text_json);
        const echo_reasoning_json = try renderResponsesReasoningEcho(allocator, root);
        errdefer allocator.free(echo_reasoning_json);
        const echo_metadata_json = try renderResponsesMetadataEcho(allocator, root);
        errdefer allocator.free(echo_metadata_json);

        return .{
            .resp_id = resp_id,
            .esc_resp_id = esc_resp_id,
            .esc_model = esc_model,
            .echo_tools_json = echo_tools_json,
            .echo_tool_choice_json = echo_tool_choice_json,
            .echo_text_json = echo_text_json,
            .echo_reasoning_json = echo_reasoning_json,
            .echo_metadata_json = echo_metadata_json,
            .echo = .{
                .tools_json = echo_tools_json,
                .tool_choice_json = echo_tool_choice_json,
                .text_json = echo_text_json,
                .reasoning_json = echo_reasoning_json,
                .metadata_json = echo_metadata_json,
                .instructions = cfg.instructions,
                .truncation = cfg.truncation_echo,
                .service_tier = cfg.service_tier_echo,
                .safety_identifier = cfg.safety_identifier_echo,
                .prompt_cache_key = cfg.prompt_cache_key_echo,
                .temperature = cfg.temperature,
                .top_p = cfg.top_p,
                .presence_penalty = cfg.presence_penalty,
                .frequency_penalty = cfg.frequency_penalty,
                .parallel_tool_calls = cfg.parallel_tool_calls_echo,
                .background = cfg.background_echo,
                .max_output_tokens = cfg.req_max_output_tokens,
                .max_tool_calls = cfg.max_tool_calls_echo,
            },
        };
    }

    fn deinit(self: *const OwnedResponseEcho, allocator: std.mem.Allocator) void {
        allocator.free(self.echo_metadata_json);
        allocator.free(self.echo_reasoning_json);
        allocator.free(self.echo_text_json);
        allocator.free(self.echo_tool_choice_json);
        allocator.free(self.echo_tools_json);
        allocator.free(self.esc_model);
        allocator.free(self.esc_resp_id);
        allocator.free(self.resp_id);
    }
};

fn sendResponsesStreamStart(
    allocator: std.mem.Allocator,
    stream: *Conn,
    seq_num: *u64,
    cfg: *const ResponsesRequest,
    owned_echo: *const OwnedResponseEcho,
    tokenize_ns: u64,
) !void {
    if (!stream.isWs()) {
        try http_conn.sendSseHeaders(stream, "responses", http.SSE_ALLOW_HEADERS_DEFAULT);
    }

    // Skeleton envelope (status:in_progress, output:[]): usage is not measured yet, so it is null; the real
    // numbers appear on the final `response.completed` envelope after generation.
    const skel = try buildResponsesEnvelope(
        stream.io,
        allocator,
        owned_echo.esc_resp_id,
        owned_echo.esc_model,
        "in_progress",
        "[]",
        null,
        cfg.store_echo,
        cfg.prev_id,
        false,
        false,
        null,
        null,
        owned_echo.echo,
        0,
        0,
        tokenize_ns,
        0,
    );
    defer allocator.free(skel);
    const skel_noted = try request_policy.withEffortNoticeJson(allocator, skel, stream.effort_notice_json);
    defer allocator.free(skel_noted);
    const created_payload = try std.fmt.allocPrint(allocator, "{{\"type\":\"response.created\",\"response\":{s}}}", .{skel_noted});
    defer allocator.free(created_payload);
    try http_conn.sendResponsesEvent(allocator, stream, seq_num, "response.created", created_payload);
    const ip_payload = try std.fmt.allocPrint(allocator, "{{\"type\":\"response.in_progress\",\"response\":{s}}}", .{skel_noted});
    defer allocator.free(ip_payload);
    try http_conn.sendResponsesEvent(allocator, stream, seq_num, "response.in_progress", ip_payload);
}

const ResponsesReplyContext = reply_pump.SurfaceReplyContext;

/// Execute generation for `/v1/responses` (streaming deltas through `ReplyStream` + `ResponsesSink`,
/// or non-streaming via scheduler). Returns `null` when a streaming client disconnected mid-decode.
fn runResponsesGeneration(
    allocator: std.mem.Allocator,
    stream: *Conn,
    lm: *LoadedModel,
    tok: *const tokenizer_mod.Tokenizer,
    cfg: *const ResponsesRequest,
    prompt_ids: []const u32,
    armed: *request_ingress.ArmedRequest,
    reply_ctx: ResponsesReplyContext,
    rs_opt: *?reply_stream.ReplyStream,
    sink: *ResponsesSink,
    req_id: u64,
) !?generate_mod.GenerationResult {
    const job: stream_pump.StreamJobParams = .{
        .lm = lm,
        .tok = tok,
        .prompt_ids = prompt_ids,
        .max_tokens = armed.effective_max_tokens,
        .sampling = armed.sampling,
        .eos_token_ids = armed.eosIds(),
        .stop_sequences = cfg.stop_sequences.items,
        .model_name = cfg.model_name,
        .has_tools = cfg.active_has_tools,
        .tools_json = cfg.active_tools_json,
        .allow_parallel_tools = cfg.parallel_tool_calls_echo,
        .enable_thinking = cfg.enable_thinking,
        .reasoning_budget = armed.surface_budget,
        .enable_drafter = cfg.spec_flags.enable_drafter,
        .enable_mtp = armed.enable_mtp,
        .allow_batch_mtp = cfg.spec_flags.allow_batch_mtp,
        .deferred_media = armed.takeMediaForSlot(),
        .media_chain = armed.media.chain,
        .cache_key = cfg.cache_key,
        .prefix_cache_mode = cfg.prefix_cache_mode,
        .kv_quant_override = cfg.kv_quant_override,
        .thought = armed.thoughtPtr().?,
        .request_id = req_id,
        .return_progress = sink.progress != null,
    };

    if (cfg.is_stream) {
        var pr = try reply_pump.runSurfaceStream(allocator, stream, job, .{
            .keepalive_style = .sse_comment,
            .capture_token_ids = true,
            .capture_raw_text = true,
            .capture_delivered_reasoning = true,
            .live_tool_gate = true,
            .tool_progress_policy = .{ .closed_thought_first = true },
            .log_spec_label = "streaming responses",
            .reply_ctx = reply_ctx,
        }, rs_opt, sink);
        defer pr.deinit(allocator);

        if (pr.client_gone) {
            log.info("  <- {d}+{d} tokens streamed [client_disconnect] req={d}\n", .{ pr.prompt_tokens, pr.completion_tokens, req_id });
            return null;
        }

        const raw_text_owned = try allocator.dupe(u8, rs_opt.*.?.rawText());
        errdefer allocator.free(raw_text_owned);
        const token_ids_owned = try pr.generated_ids.toOwnedSlice(allocator);
        return pr.toGenerationResult(
            raw_text_owned,
            token_ids_owned,
            rs_opt.*.?.deliveryPayloadByte(),
        );
    }

    // Non-streaming Responses: `requestSpecModes` via `stream_pump.runNonStreaming`.
    return try stream_pump.runNonStreaming(allocator, stream, job, .{ .stops = cfg.stop_sequences.items });
}

/// Settle generation output, build `output[]` and the final envelope, persist to the
/// response store (or WS local cache), and write the terminal SSE/WS or HTTP JSON reply.
fn finishResponsesTurn(
    allocator: std.mem.Allocator,
    stream: *Conn,
    seq_num: *u64,
    tok: *const tokenizer_mod.Tokenizer,
    root: std.json.ObjectMap,
    cfg: *const ResponsesRequest,
    prompt: *const ResponsesPrompt,
    armed: *const request_ingress.ArmedRequest,
    owned_echo: *const OwnedResponseEcho,
    reply_ctx: ResponsesReplyContext,
    rs_opt: *?reply_stream.ReplyStream,
    sink: *ResponsesSink,
    result: *const generate_mod.GenerationResult,
    turn: ResponsesTurn,
    req_id: u64,
) !void {
    if (!responsesStoresFinish(result.finish_reason, true)) {
        log.info("  <- {d}+{d} tokens [client_disconnect] req={d}\n", .{ result.prompt_tokens, result.completion_tokens, req_id });
        return;
    }
    var ended = try reply_mod.settle(allocator, generation_stream.generatedOf(result), .{
        .reading = reply_ctx.reading,
        .stops = cfg.stop_sequences.items,
        .normalize = !reply_ctx.constrained_proto,
        .has_tools = cfg.active_has_tools,
        .tools_json = cfg.active_tools_json,
        .allow_parallel = cfg.parallel_tool_calls_echo,
        .dialect = reply_ctx.dialect,
        .opens_think = reply_ctx.opens_think,
    });
    defer ended.deinit(allocator);
    const final_text = ended.text;
    const finish_reason = ended.finish_reason;
    var perf_buf: [160]u8 = undefined;
    const perf = generation_stream.formatPerfBracket(&perf_buf, result.prompt_tokens, result.cached_tokens, result.completion_tokens, result.prefill_ns, result.decode_ns);
    log.info("  <- {d}+{d} tokens{s} [{s}] [{s}] req={d}\n", .{ result.prompt_tokens, result.completion_tokens, if (cfg.is_stream) " streamed" else "", perf, finish_reason, req_id });

    const status_str: []const u8 = if (std.mem.eql(u8, finish_reason, "length")) "incomplete" else "completed";

    // Reasoning the model actually generated is always delivered — the
    // request's thinking flag shaped the PROMPT (think_tags.noThinkTailSuffix),
    // never the delivery.
    var routed: ?rp_mod.Delivery = null;
    defer if (routed) |*d| d.deinit(allocator);
    const think_split = try request_arm.splitConstrainedResponse(reply_ctx.reading, allocator, &routed, armed.sampling.constraint, final_text, result.constraint_payload_byte, false, reply_ctx.opens_think);
    var reasoning_capped: ?[]const u8 = null;
    defer if (reasoning_capped) |rc| allocator.free(rc);
    const reasoning_text = try resolvedStreamReasoningText(
        allocator,
        tok,
        stream,
        seq_num,
        cfg.is_stream,
        if (routed) |*d| d else null,
        armed.surface_budget,
        sink,
        if (rs_opt.*) |*rs| rs.deliveredReasoning() else null,
        think_split.reasoning_content,
        &reasoning_capped,
    );
    const visible_text: []const u8 = think_split.content;

    const tool_calls: ?[]tool_syntax.ParsedToolCall = if (ended.reply) |r| r.calls else null;

    var out_buf = std.ArrayList(u8).empty;
    defer out_buf.deinit(allocator);
    var emitted_tool_calls = std.ArrayList(chat_mod.ToolCall).empty;
    defer {
        for (emitted_tool_calls.items) |tc| allocator.free(tc.id);
        emitted_tool_calls.deinit(allocator);
    }

    const reply_calls: []const tool_syntax.ParsedToolCall = tool_calls orelse &.{};
    var tool_index: ResponsesToolIndex = .{};
    defer tool_index.deinit(allocator);
    var call_evals_buf: [16]EvaluatedCall = undefined;
    var call_evals_heap: ?[]EvaluatedCall = null;
    defer if (call_evals_heap) |s| allocator.free(s);
    const call_evals: []const EvaluatedCall = if (reply_calls.len > 0) blk: {
        tool_index = try ResponsesToolIndex.init(allocator, root.get("tools"));
        const evals = if (reply_calls.len <= call_evals_buf.len)
            call_evals_buf[0..reply_calls.len]
        else hblk: {
            const h = try allocator.alloc(EvaluatedCall, reply_calls.len);
            call_evals_heap = h;
            break :hblk h;
        };
        for (reply_calls, evals) |tc, *ev| ev.* = evaluateResponsesCall(allocator, &tool_index, tc);
        break :blk evals;
    } else &.{};

    // The message item carries the text before the markup beside any call, as chat does.
    const raw_message_item = responsesMessageTextWithEvals(reply_ctx.reading, reply_ctx.opens_think, tool_calls, call_evals, final_text, visible_text);
    const message_item = try resolvedStreamMessageText(allocator, stream, seq_num, cfg.is_stream, sink, raw_message_item);
    const message_text = message_item orelse "";

    var nonstream_tool_stream: tool_progress.Progress = .{};
    defer nonstream_tool_stream.deinit(allocator);
    const active_tool_stream: *tool_progress.Progress = if (rs_opt.*) |*rs| rs.toolStream() else &nonstream_tool_stream;
    try emitResponsesOutputItemsWithEvals(
        allocator,
        stream,
        seq_num,
        cfg.is_stream,
        sink,
        active_tool_stream,
        &out_buf,
        &emitted_tool_calls,
        reasoning_text,
        message_item,
        reply_calls,
        call_evals,
    );

    const is_incomplete = std.mem.eql(u8, status_str, "incomplete");
    const is_completed_status = std.mem.eql(u8, status_str, "completed") or is_incomplete;
    // reasoning token count for usage.output_tokens_details: counts the generated
    // tokens backing the delivered reasoning, never a tok.encode re-encoding.
    const reasoning_tok_count: u32 = responsesReasoningTokenCount(allocator, tok, reply_ctx.reading, reply_ctx.opens_think, result.token_ids, reasoning_text);
    const envelope = try buildResponsesEnvelope(
        stream.io,
        allocator,
        owned_echo.esc_resp_id,
        owned_echo.esc_model,
        status_str,
        out_buf.items,
        .{
            .input_tokens = result.prompt_tokens,
            .output_tokens = result.completion_tokens,
            .cached_input_tokens = result.cached_tokens,
            .reasoning_output_tokens = reasoning_tok_count,
        },
        cfg.store_echo,
        cfg.prev_id,
        is_incomplete,
        is_completed_status,
        result.finish_details,
        ended.declined,
        owned_echo.echo,
        result.prefill_ns,
        result.decode_ns,
        prompt.tokenize_ns,
        result.completion_tokens,
    );
    defer allocator.free(envelope);
    const envelope_noted = try request_policy.withEffortNoticeJson(allocator, envelope, stream.effort_notice_json);
    defer allocator.free(envelope_noted);

    if (responsesStoresFinish(finish_reason, cfg.should_store)) {
        const stored_tool_calls: ?[]const chat_mod.ToolCall = if (emitted_tool_calls.items.len > 0) emitted_tool_calls.items else null;
        const into: KeepIn = if (turn.kept) |k| .{ .caller = k } else .{ .store = responseStore() };
        storeResponse(stream.io, allocator, into, owned_echo.resp_id, cfg.model_name, status_str, envelope_noted, prompt.pi.messages.items, message_text, reasoning_text, stored_tool_calls, result.finish_details) catch |err| {
            log.warn("[responses] store failed: {s}\n", .{@errorName(err)});
        };
    }

    if (cfg.is_stream) {
        // A reply cut by max_output_tokens ends in response.incomplete, as OpenAI's does.
        const terminal = if (is_incomplete) "response.incomplete" else "response.completed";
        const terminal_payload = try std.fmt.allocPrint(allocator, "{{\"type\":\"{s}\",\"response\":{s}}}", .{ terminal, envelope_noted });
        defer allocator.free(terminal_payload);
        try http_conn.sendResponsesEvent(allocator, stream, seq_num, terminal, terminal_payload);
        // OpenAI terminates the Responses HTTP SSE stream with the same
        // `data: [DONE]` sentinel as chat completions; generic SSE middleware
        // keys stream end off it. The WS transport must NOT get one — its
        // per-response terminator is the `response.completed` (or `.incomplete`) event, and a
        // trailing [DONE] frame would be misread as the NEXT turn's marker
        // on a chained session (see the WS turn loop below).
        if (!stream.isWs()) {
            http.logHttpSseData("[DONE]");
            try stream.writeAll("data: [DONE]\n\n");
        }
    } else {
        try http_conn.sendResponse(stream, "200 OK", "application/json", envelope_noted);
    }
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

    var parsed_owned: ?request_model.ParsedObject = null;
    defer if (parsed_owned) |p| p.deinit();
    const root: std.json.ObjectMap = if (turn.preparsed_root) |r| r else blk: {
        const parsed = (try request_ingress.parseBodyObject(allocator, stream, body, "/v1/responses", false)) orelse return;
        parsed_owned = parsed;
        break :blk parsed.object;
    };

    const req = (try request_ingress.checkFields(.responses, allocator, stream, root, "/v1/responses", false)) orelse return;
    const input_val = root.get("input") orelse {
        try http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "'input' is a required field", 400);
        return;
    };

    defer request_policy.clearEffortNotice(stream);
    var cfg: ResponsesRequest = .{};
    defer cfg.deinit(allocator);
    if (!try parseResponsesRequest(allocator, stream, lm, req, input_val, turn, &cfg)) return;
    const prev_served_model = stream.served_model;
    stream.served_model = cfg.model_name;
    defer stream.served_model = prev_served_model;

    var prompt: ResponsesPrompt = .{};
    defer prompt.deinit(allocator);
    if (!try prepareResponsesPrompt(allocator, stream, lm, req, &cfg, input_val, turn, &prompt)) return;

    const req_id = request_admission.takeRequestId();
    log.info("POST /v1/responses ({d} msgs, max_out={d}, temp={d:.2}, stream={}, thinking={}, prev={?s}) req={d}\n", .{
        prompt.pi.messages.items.len, cfg.max_tokens, cfg.temperature, cfg.is_stream, cfg.enable_thinking, cfg.prev_id,
        req_id,
    });

    if (!try request_ingress.checkMtpAllowed(allocator, stream, config, lm, req.flag("enable_mtp"), false)) return;
    var armed: request_ingress.ArmedRequest = .{};
    defer armed.deinit(allocator);
    if (!try request_ingress.admitAndArm(allocator, stream, .{
        .route = "/v1/responses",
        .is_anthropic = false,
        .lm = lm,
        .tok = tok,
        .config = config,
        .chat_config = chat_config,
        .messages = prompt.promptMessages(),
        .prompt_ids = &prompt.rendered.ids,
        .max_tokens = cfg.max_tokens,
        .client_max_tokens = cfg.req_max_output_tokens != null,
        .sampling = .{
            .temperature = cfg.temperature,
            .top_p = cfg.top_p,
            .top_k = cfg.top_k,
            .min_p = cfg.min_p,
            .repeat_penalty = cfg.repeat_penalty,
            .presence_penalty = cfg.presence_penalty,
            .frequency_penalty = cfg.frequency_penalty,
            .seed = cfg.seed,
        },
        .eos_slice = if (cfg.ignore_eos) &.{} else config.eosTokenSlice(),
        .kv_quant_override = cfg.kv_quant_override,
        .enable_drafter = cfg.spec_flags.enable_drafter,
        .enable_mtp = cfg.spec_flags.enable_mtp,
        .req_id = req_id,
        .grammar_schema = cfg.grammarSchema(),
        .schema_proto = prompt.rendered.schemaProtoPtr(),
        .has_tools = cfg.active_has_tools,
        .tools_json = cfg.active_tools_json,
        .tool_choice = cfg.tool_choice,
        .enable_thinking = cfg.enable_thinking,
        .reasoning_budget = cfg.reasoning_budget,
        .continue_final = false,
        .thought_resume = .{
            .render_config = &prompt.render_config,
            .tool_choice_instruction = cfg.active_tool_choice_instruction,
            .effort = cfg.template_effort,
            .stops = cfg.stop_sequences.items,
            .allow_parallel = cfg.parallel_tool_calls_echo,
        },
    }, &armed)) return;

    const owned_echo = try OwnedResponseEcho.init(allocator, stream.io, root, &cfg);
    defer owned_echo.deinit(allocator);
    if (cfg.is_stream) {
        try sendResponsesStreamStart(allocator, stream, seq_num, &cfg, &owned_echo, prompt.tokenize_ns);
    }

    const prompt_ids = prompt.rendered.ids;
    const reply_ctx: ResponsesReplyContext = .{
        .opens_think = request_arm.promptOpensThink(allocator, tok, prompt_ids),
        .reading = generation_stream.replyReading(tok, armed.sampling),
        .constrained_proto = decode_constraints.payloadRouted(armed.sampling.constraint),
        .dialect = if (cfg.active_has_tools) try chat_mod.callDialect(allocator, chat_config) else null,
    };

    var rs_opt: ?reply_stream.ReplyStream = null;
    defer if (rs_opt) |*rs| rs.deinit(allocator);
    var sink = ResponsesSink{
        .allocator = allocator,
        .stream = stream,
        .seq = seq_num,
        .surface_budget = armed.surface_budget,
        .request_tools = root.get("tools"),
        .response_id = owned_echo.resp_id,
        .progress = if (cfg.is_stream and req.returnProgress()) stream_pump.ProgressTracker.init(prompt_ids.len) else null,
    };
    defer sink.deinit();

    const result = (try runResponsesGeneration(allocator, stream, lm, tok, &cfg, prompt_ids, &armed, reply_ctx, &rs_opt, &sink, req_id)) orelse return;
    defer result.deinit(allocator);

    try finishResponsesTurn(allocator, stream, seq_num, tok, root, &cfg, &prompt, &armed, &owned_echo, reply_ctx, &rs_opt, &sink, &result, turn, req_id);
}

// ─── Response envelope echo helpers ──────────────────────────────────────
// The OpenAI Responses API ResponseResource schema requires the response to
// echo most request configuration (tools, tool_choice, text.format, reasoning,
// metadata, etc.). These helpers re-render those values from the parsed
// request JSON in the exact shape the schema demands. Caller owns the result.

/// One function tool as the envelope echoes it.
fn appendFunctionToolEcho(jw: *JsonWriter, scratch: std.mem.Allocator, tool: std.json.ObjectMap) (std.Io.Writer.Error || std.mem.Allocator.Error)!void {
    // Accept both flat (Responses API) and nested-under-"function" (chat-completions) shapes.
    const fn_obj_opt: ?std.json.ObjectMap = if (tool.get("function")) |fv| (if (fv == .object) fv.object else null) else null;
    const name_v: ?std.json.Value = tool.get("name") orelse if (fn_obj_opt) |fo| fo.get("name") else null;
    const desc_v: ?std.json.Value = tool.get("description") orelse if (fn_obj_opt) |fo| fo.get("description") else null;
    const params_v: ?std.json.Value = tool.get("parameters") orelse if (fn_obj_opt) |fo| fo.get("parameters") else null;
    const strict_v: ?std.json.Value = tool.get("strict") orelse if (fn_obj_opt) |fo| fo.get("strict") else null;

    try jw.beginObject();
    try jw.fieldStr("type", "function");
    try jw.fieldGenerated("name", scratch, if (name_v) |nv| (if (nv == .string) nv.string else "") else "");
    try jw.fieldOptGenerated("description", scratch, if (desc_v) |dv| (if (dv == .string) dv.string else null) else null);
    if (params_v) |pv| {
        if (pv == .object) try jw.fieldValue("parameters", pv) else try jw.fieldNull("parameters");
    } else try jw.fieldNull("parameters");
    if (strict_v) |sv| {
        if (sv == .bool) try jw.fieldBool("strict", sv.bool) else try jw.fieldNull("strict");
    } else try jw.fieldNull("strict");
    try jw.endObject();
}

fn renderResponsesToolsEcho(allocator: std.mem.Allocator, tools_val: ?std.json.Value) error{OutOfMemory}![]const u8 {
    var out: std.Io.Writer.Allocating = .init(allocator);
    errdefer out.deinit();
    _ = try json_text.writeAllocating(&out, .{ allocator, tools_val }, struct {
        fn build(jw: *JsonWriter, alloc: std.mem.Allocator, tv_opt: ?std.json.Value) (std.Io.Writer.Error || std.mem.Allocator.Error)!void {
            try jw.beginArray();
            if (tv_opt) |tv| if (tv == .array) {
                for (tv.array.items) |tool_val| {
                    if (tool_val != .object) continue;
                    const tool = tool_val.object;
                    const t = if (tool.get("type")) |x| (if (x == .string) x.string else "") else "";
                    if (std.mem.eql(u8, t, "function")) {
                        try appendFunctionToolEcho(jw, alloc, tool);
                    } else if (std.mem.eql(u8, t, "namespace")) {
                        try writeNamespaceToolEcho(jw, alloc, tool);
                    }
                }
            };
            try jw.endArray();
        }
    }.build);
    return out.toOwnedSlice();
}

/// A namespace tool as the envelope echoes it: its name, description and member functions.
fn writeNamespaceToolEcho(jw: *JsonWriter, scratch: std.mem.Allocator, ns: std.json.ObjectMap) (std.Io.Writer.Error || std.mem.Allocator.Error)!void {
    try jw.beginObject();
    try jw.fieldStr("type", "namespace");
    try jw.fieldOptGenerated("name", scratch, if (ns.get("name")) |x| (if (x == .string) x.string else null) else null);
    try jw.fieldOptGenerated("description", scratch, if (ns.get("description")) |x| (if (x == .string) x.string else null) else null);
    try jw.beginArrayField("tools");
    if (ns.get("tools")) |members| if (members == .array) for (members.array.items) |m| {
        if (m != .object) continue;
        try appendFunctionToolEcho(jw, scratch, m.object);
    };
    try jw.endArray();
    try jw.endObject();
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
                    const esc = try json_text.jsonEscape(allocator, name);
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
        const disabled = if (rv.object.get("enabled")) |en| switch (en) {
            .bool => |b| !b,
            else => false,
        } else false;
        if (!disabled) if (rv.object.get("effort")) |ev| if (ev == .string) {
            const s = ev.string;
            const valid = std.mem.eql(u8, s, "none") or
                std.mem.eql(u8, s, "minimal") or
                std.mem.eql(u8, s, "low") or
                std.mem.eql(u8, s, "medium") or
                std.mem.eql(u8, s, "high") or
                std.mem.eql(u8, s, "xhigh");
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
    /// Iteration 1: timings extension. Pass zeroes to omit the field.
    prefill_ns: u64,
    decode_ns: u64,
    tokenize_ns: u64,
    completion_tokens_for_timings: u32,
) ![]const u8 {
    var out: std.Io.Writer.Allocating = .init(allocator);
    errdefer out.deinit();

    const input_tokens = if (usage) |u| u.input_tokens else 0;
    const cached_input_tokens = if (usage) |u| u.cached_input_tokens else 0;
    const details_field = try reply_mod.detailsField(allocator, "finish_details", declined, reply_mod.thoughtDetailsField("finish_details", finish_details));
    defer allocator.free(details_field);
    const timings_obj = try generation_stream.formatTimingsObject(allocator, input_tokens, cached_input_tokens, completion_tokens_for_timings, prefill_ns, decode_ns, tokenize_ns);
    defer allocator.free(timings_obj);

    _ = try json_text.writeAllocating(&out, .{
        io,
        allocator,
        esc_resp_id,
        esc_model,
        status_str,
        output_json,
        usage,
        should_store,
        prev_id,
        incomplete,
        completed,
        details_field,
        echo,
        timings_obj,
    }, struct {
        fn build(
            jw: *JsonWriter,
            io_arg: std.Io,
            alloc: std.mem.Allocator,
            resp_id_json: []const u8,
            model_json: []const u8,
            status_arg: []const u8,
            output_arg: []const u8,
            usage_arg: ?ResponsesUsage,
            store_arg: bool,
            prev_id_arg: ?[]const u8,
            incomplete_arg: bool,
            completed_arg: bool,
            details_arg: []const u8,
            echo_arg: ResponseEcho,
            timings_arg: []const u8,
        ) (std.Io.Writer.Error || std.mem.Allocator.Error)!void {
            try jw.beginObject();
            try jw.fieldRaw("id", resp_id_json);
            try jw.fieldStr("object", "response");
            try jw.fieldInt("created_at", io_util.nowSecs(io_arg));
            if (completed_arg) try jw.fieldInt("completed_at", io_util.nowSecs(io_arg)) else try jw.fieldNull("completed_at");
            try jw.fieldStr("status", status_arg);
            if (incomplete_arg) try jw.fieldRaw("incomplete_details", "{\"reason\":\"max_output_tokens\"}") else try jw.fieldNull("incomplete_details");
            try jw.rawTail(details_arg);
            try jw.fieldRaw("model", model_json);
            try jw.fieldOptGenerated("previous_response_id", alloc, prev_id_arg);
            try jw.fieldOptGenerated("instructions", alloc, echo_arg.instructions);
            try jw.fieldRaw("output", output_arg);
            try jw.fieldNull("error");
            try jw.fieldRaw("tools", echo_arg.tools_json);
            try jw.fieldRaw("tool_choice", echo_arg.tool_choice_json);
            try jw.fieldStr("truncation", echo_arg.truncation);
            try jw.fieldBool("parallel_tool_calls", echo_arg.parallel_tool_calls);
            try jw.fieldRaw("text", echo_arg.text_json);
            try jw.fieldFloat("top_p", echo_arg.top_p);
            try jw.fieldFloat("presence_penalty", echo_arg.presence_penalty);
            try jw.fieldFloat("frequency_penalty", echo_arg.frequency_penalty);
            try jw.fieldInt("top_logprobs", echo_arg.top_logprobs);
            try jw.fieldFloat("temperature", echo_arg.temperature);
            try jw.fieldRaw("reasoning", echo_arg.reasoning_json);

            if (usage_arg) |u| {
                try jw.beginObjectField("usage");
                try jw.fieldInt("input_tokens", u.input_tokens);
                try jw.fieldInt("output_tokens", u.output_tokens);
                try jw.fieldInt("total_tokens", u.input_tokens + u.output_tokens);
                try jw.beginObjectField("input_tokens_details");
                try jw.fieldInt("cached_tokens", u.cached_input_tokens);
                try jw.endObject();
                try jw.beginObjectField("output_tokens_details");
                try jw.fieldInt("reasoning_tokens", u.reasoning_output_tokens);
                try jw.endObject();
                try jw.endObject();
            } else {
                try jw.fieldNull("usage");
            }

            try jw.fieldOptInt("max_output_tokens", echo_arg.max_output_tokens);
            try jw.fieldOptInt("max_tool_calls", echo_arg.max_tool_calls);
            try jw.fieldBool("store", store_arg);
            try jw.fieldBool("background", echo_arg.background);
            try jw.fieldGenerated("service_tier", alloc, echo_arg.service_tier);
            try jw.fieldRaw("metadata", echo_arg.metadata_json);
            try jw.fieldOptGenerated("safety_identifier", alloc, echo_arg.safety_identifier);
            try jw.fieldOptGenerated("prompt_cache_key", alloc, echo_arg.prompt_cache_key);
            if (timings_arg.len > 0) try jw.fieldRaw("timings", timings_arg);
            try jw.endObject();
        }
    }.build);
    return out.toOwnedSlice();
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
    var out: std.Io.Writer.Allocating = .init(allocator);
    defer out.deinit();
    const item_added = try json_text.writeAllocating(&out, .{ allocator, output_index, item_id }, struct {
        fn build(jw: *JsonWriter, alloc: std.mem.Allocator, idx: u32, id: []const u8) (std.Io.Writer.Error || std.mem.Allocator.Error)!void {
            try jw.beginObject();
            try jw.fieldStr("type", "response.output_item.added");
            try jw.fieldInt("output_index", idx);
            try jw.beginObjectField("item");
            try jw.fieldStr("type", "reasoning");
            try jw.fieldGenerated("id", alloc, id);
            try jw.fieldRaw("summary", "[]");
            try jw.endObject();
            try jw.endObject();
        }
    }.build);
    try http_conn.sendResponsesEvent(allocator, stream, seq, "response.output_item.added", item_added);

    const part_added = try json_text.writeAllocating(&out, .{ allocator, output_index, item_id }, struct {
        fn build(jw: *JsonWriter, alloc: std.mem.Allocator, idx: u32, id: []const u8) (std.Io.Writer.Error || std.mem.Allocator.Error)!void {
            try jw.beginObject();
            try jw.fieldStr("type", "response.reasoning_summary_part.added");
            try jw.fieldGenerated("item_id", alloc, id);
            try jw.fieldInt("output_index", idx);
            try jw.fieldInt("summary_index", @as(u32, 0));
            try jw.fieldRaw("part", "{\"type\":\"summary_text\",\"text\":\"\"}");
            try jw.endObject();
        }
    }.build);
    try http_conn.sendResponsesEvent(allocator, stream, seq, "response.reasoning_summary_part.added", part_added);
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
    var tool_index: ResponsesToolIndex = .{};
    defer tool_index.deinit(allocator);
    var call_evals_buf: [16]EvaluatedCall = undefined;
    var call_evals_heap: ?[]EvaluatedCall = null;
    defer if (call_evals_heap) |s| allocator.free(s);
    const call_evals: []const EvaluatedCall = if (reply_calls.len > 0) blk: {
        tool_index = try ResponsesToolIndex.init(allocator, tools_val);
        const evals = if (reply_calls.len <= call_evals_buf.len)
            call_evals_buf[0..reply_calls.len]
        else hblk: {
            const h = try allocator.alloc(EvaluatedCall, reply_calls.len);
            call_evals_heap = h;
            break :hblk h;
        };
        for (reply_calls, evals) |tc, *ev| ev.* = evaluateResponsesCall(allocator, &tool_index, tc);
        break :blk evals;
    } else &.{};
    try emitResponsesOutputItemsWithEvals(
        allocator,
        stream,
        seq_num,
        is_stream,
        sink,
        active_tool_stream,
        out_buf,
        emitted_tool_calls,
        reasoning_text,
        message_item,
        reply_calls,
        call_evals,
    );
}

fn emitResponsesOutputItemsWithEvals(
    allocator: std.mem.Allocator,
    stream: *Conn,
    seq_num: *u64,
    is_stream: bool,
    sink: *ResponsesSink,
    active_tool_stream: *tool_progress.Progress,
    out_buf: *std.ArrayList(u8),
    emitted_tool_calls: *std.ArrayList(chat_mod.ToolCall),
    reasoning_text: ?[]const u8,
    message_item: ?[]const u8,
    reply_calls: []const tool_syntax.ParsedToolCall,
    call_evals: []const EvaluatedCall,
) !void {
    try out_buf.append(allocator, '[');
    var emitted: usize = 0;
    var output_index: u32 = 0;

    // The reply's first call that ships: the call the stream opened early is that one, or it is cut.
    var first_kept: ?tool_syntax.ParsedToolCall = null;
    for (reply_calls, call_evals) |tc, ev| if (ev.drop_reason == null) {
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
    for (reply_calls, call_evals) |tc, ev| {
        if (ev.drop_reason) |why| {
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
        const item: responses_mod.CallItem = .{ .id = fc_id, .call_id = call_id, .name = tc.name, .namespace = ev.namespace, .arguments = tc.arguments };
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
    response_id: []const u8 = "",
    progress: ?stream_pump.ProgressTracker = null,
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

    pub fn onOpen(self: *ResponsesSink) !void {
        if (self.progress) |*tracker| try tracker.emitInitial(self.stream.io, self);
    }

    pub fn onIdleProgress(self: *ResponsesSink, slot: *const scheduler_mod.Slot) !bool {
        if (self.progress) |*tracker| return tracker.onIdle(self.stream.io, slot, self);
        return false;
    }

    pub fn onTokenProgress(self: *ResponsesSink, slot: *const scheduler_mod.Slot) !void {
        if (self.progress) |*tracker| try tracker.onFirstToken(self.stream.io, slot, self);
    }

    pub fn emitProgress(self: *ResponsesSink, total: u64, cache: u64, processed: u64, time_ms: u64) !void {
        const payload = try std.json.Stringify.valueAlloc(self.allocator, .{
            .type = "response.in_progress",
            .response = .{ .id = self.response_id, .object = "response", .status = "in_progress" },
            .prompt_progress = .{ .total = total, .cache = cache, .processed = processed, .time_ms = time_ms },
        }, .{});
        defer self.allocator.free(payload);
        try http_conn.sendResponsesEvent(self.allocator, self.stream, self.seq, "response.in_progress", payload);
    }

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
                    var id: ?[]u8 = try responses_mod.makeId(self.stream.io, self.allocator, "fc");
                    errdefer if (id) |owned| self.allocator.free(owned);
                    const idx = self.claimIndex();
                    try emitResponsesFunctionCallAdded(self.allocator, self.stream, self.seq, idx, .{
                        .id = id.?,
                        .call_id = tb.opened.id,
                        .name = tb.opened.name,
                        .namespace = responsesCallNamespace(self.request_tools, tb.opened.name),
                        .arguments = "",
                    });
                    if (self.call_item_id) |old| self.allocator.free(old);
                    self.call_item_id = id.?;
                    id = null;
                    self.call_item_index = idx;
                    try emitResponsesFunctionCallDelta(self.allocator, self.stream, self.seq, self.call_item_index, self.call_item_id.?, "");
                },
                .tick => try emitResponsesFunctionCallDelta(self.allocator, self.stream, self.seq, self.call_item_index, self.call_item_id.?, ""),
            },
        };
    }
};

fn writeResponsesDeltaPayload(
    w: *std.Io.Writer,
    scratch: std.mem.Allocator,
    comptime event_type: []const u8,
    item_id: []const u8,
    output_index: u32,
    comptime mid_fields: []const u8,
    delta_text: []const u8,
) (std.Io.Writer.Error || std.mem.Allocator.Error)!void {
    var jw = JsonWriter.init(w);
    try jw.beginObject();
    try jw.fieldStr("type", event_type);
    try jw.fieldGenerated("item_id", scratch, item_id);
    try jw.fieldInt("output_index", output_index);
    try jw.rawTail(mid_fields);
    try jw.fieldGenerated("delta", scratch, delta_text);
    try jw.endObject();
}

fn sendResponsesDeltaEvent(
    allocator: std.mem.Allocator,
    stream: *Conn,
    seq: *u64,
    comptime event_type: []const u8,
    item_id: []const u8,
    output_index: u32,
    comptime mid_fields: []const u8,
    delta_text: []const u8,
) !void {
    var stack_buf: [4096]u8 = undefined;
    var bfa: std.heap.BufferFirstAllocator = .init(&stack_buf, allocator);
    var out: std.Io.Writer.Allocating = try .initCapacity(bfa.allocator(), stack_buf.len);
    defer out.deinit();
    writeResponsesDeltaPayload(&out.writer, allocator, event_type, item_id, output_index, mid_fields, delta_text) catch |err| switch (err) {
        error.WriteFailed => return error.OutOfMemory,
        error.OutOfMemory => return error.OutOfMemory,
    };
    try http_conn.sendResponsesEvent(allocator, stream, seq, event_type, out.written());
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
    try sendResponsesDeltaEvent(
        allocator,
        stream,
        seq,
        "response.reasoning_summary_text.delta",
        item_id,
        output_index,
        ",\"summary_index\":0",
        delta_text,
    );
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
    var out: std.Io.Writer.Allocating = .init(allocator);
    defer out.deinit();
    const done_ev = try json_text.writeAllocating(&out, .{ allocator, output_index, item_id, full_text }, struct {
        fn build(jw: *JsonWriter, alloc: std.mem.Allocator, idx: u32, id: []const u8, text: []const u8) (std.Io.Writer.Error || std.mem.Allocator.Error)!void {
            try jw.beginObject();
            try jw.fieldStr("type", "response.reasoning_summary_text.done");
            try jw.fieldGenerated("item_id", alloc, id);
            try jw.fieldInt("output_index", idx);
            try jw.fieldInt("summary_index", @as(u32, 0));
            try jw.fieldGenerated("text", alloc, text);
            try jw.endObject();
        }
    }.build);
    try http_conn.sendResponsesEvent(allocator, stream, seq, "response.reasoning_summary_text.done", done_ev);

    const part_done = try json_text.writeAllocating(&out, .{ allocator, output_index, item_id, full_text }, struct {
        fn build(jw: *JsonWriter, alloc: std.mem.Allocator, idx: u32, id: []const u8, text: []const u8) (std.Io.Writer.Error || std.mem.Allocator.Error)!void {
            try jw.beginObject();
            try jw.fieldStr("type", "response.reasoning_summary_part.done");
            try jw.fieldGenerated("item_id", alloc, id);
            try jw.fieldInt("output_index", idx);
            try jw.fieldInt("summary_index", @as(u32, 0));
            try jw.beginObjectField("part");
            try jw.fieldStr("type", "summary_text");
            try jw.fieldGenerated("text", alloc, text);
            try jw.endObject();
            try jw.endObject();
        }
    }.build);
    try http_conn.sendResponsesEvent(allocator, stream, seq, "response.reasoning_summary_part.done", part_done);

    const item_done = try json_text.writeAllocating(&out, .{ allocator, output_index, item_id, full_text }, struct {
        fn build(jw: *JsonWriter, alloc: std.mem.Allocator, idx: u32, id: []const u8, text: []const u8) (std.Io.Writer.Error || std.mem.Allocator.Error)!void {
            try jw.beginObject();
            try jw.fieldStr("type", "response.output_item.done");
            try jw.fieldInt("output_index", idx);
            try jw.beginObjectField("item");
            try jw.fieldStr("type", "reasoning");
            try jw.fieldGenerated("id", alloc, id);
            try jw.beginArrayField("summary");
            try jw.beginObject();
            try jw.fieldStr("type", "summary_text");
            try jw.fieldGenerated("text", alloc, text);
            try jw.endObject();
            try jw.endArray();
            try jw.endObject();
            try jw.endObject();
        }
    }.build);
    try http_conn.sendResponsesEvent(allocator, stream, seq, "response.output_item.done", item_done);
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
    try http_conn.sendResponsesEvent(allocator, stream, seq, event, buf.items);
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
    try sendResponsesDeltaEvent(
        allocator,
        stream,
        seq,
        "response.function_call_arguments.delta",
        fc_id,
        output_index,
        "",
        delta_text,
    );
}

/// What an opened function_call item still owes: its arguments as one delta, then `.done` and `output_item.done`.
fn emitResponsesFunctionCallRest(allocator: std.mem.Allocator, stream: *Conn, seq: *u64, output_index: u32, call: responses_mod.CallItem) !void {
    try emitResponsesFunctionCallDelta(allocator, stream, seq, output_index, call.id, call.arguments);
    var out: std.Io.Writer.Allocating = .init(allocator);
    defer out.deinit();
    const done_ev = try json_text.writeAllocating(&out, .{ allocator, output_index, call.id, call.arguments }, struct {
        fn build(jw: *JsonWriter, alloc: std.mem.Allocator, idx: u32, id: []const u8, args: []const u8) (std.Io.Writer.Error || std.mem.Allocator.Error)!void {
            try jw.beginObject();
            try jw.fieldStr("type", "response.function_call_arguments.done");
            try jw.fieldGenerated("item_id", alloc, id);
            try jw.fieldInt("output_index", idx);
            try jw.fieldGenerated("arguments", alloc, args);
            try jw.endObject();
        }
    }.build);
    try http_conn.sendResponsesEvent(allocator, stream, seq, "response.function_call_arguments.done", done_ev);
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
    var out: std.Io.Writer.Allocating = .init(allocator);
    defer out.deinit();
    const item_added = try json_text.writeAllocating(&out, .{ allocator, output_index, item_id }, struct {
        fn build(jw: *JsonWriter, alloc: std.mem.Allocator, idx: u32, id: []const u8) (std.Io.Writer.Error || std.mem.Allocator.Error)!void {
            try jw.beginObject();
            try jw.fieldStr("type", "response.output_item.added");
            try jw.fieldInt("output_index", idx);
            try jw.beginObjectField("item");
            try jw.fieldStr("type", "message");
            try jw.fieldGenerated("id", alloc, id);
            try jw.fieldStr("role", "assistant");
            try jw.fieldStr("status", "in_progress");
            try jw.fieldRaw("content", "[]");
            try jw.endObject();
            try jw.endObject();
        }
    }.build);
    try http_conn.sendResponsesEvent(allocator, stream, seq, "response.output_item.added", item_added);

    const part_added = try json_text.writeAllocating(&out, .{ allocator, output_index, item_id }, struct {
        fn build(jw: *JsonWriter, alloc: std.mem.Allocator, idx: u32, id: []const u8) (std.Io.Writer.Error || std.mem.Allocator.Error)!void {
            try jw.beginObject();
            try jw.fieldStr("type", "response.content_part.added");
            try jw.fieldGenerated("item_id", alloc, id);
            try jw.fieldInt("output_index", idx);
            try jw.fieldInt("content_index", @as(u32, 0));
            try jw.fieldRaw("part", "{\"type\":\"output_text\",\"text\":\"\",\"annotations\":[]}");
            try jw.endObject();
        }
    }.build);
    try http_conn.sendResponsesEvent(allocator, stream, seq, "response.content_part.added", part_added);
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
    try sendResponsesDeltaEvent(
        allocator,
        stream,
        seq,
        "response.output_text.delta",
        item_id,
        output_index,
        ",\"content_index\":0",
        delta_text,
    );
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
    var out: std.Io.Writer.Allocating = .init(allocator);
    defer out.deinit();
    const done_ev = try json_text.writeAllocating(&out, .{ allocator, output_index, item_id, full_text }, struct {
        fn build(jw: *JsonWriter, alloc: std.mem.Allocator, idx: u32, id: []const u8, text: []const u8) (std.Io.Writer.Error || std.mem.Allocator.Error)!void {
            try jw.beginObject();
            try jw.fieldStr("type", "response.output_text.done");
            try jw.fieldGenerated("item_id", alloc, id);
            try jw.fieldInt("output_index", idx);
            try jw.fieldInt("content_index", @as(u32, 0));
            try jw.fieldGenerated("text", alloc, text);
            try jw.endObject();
        }
    }.build);
    try http_conn.sendResponsesEvent(allocator, stream, seq, "response.output_text.done", done_ev);

    const part_done = try json_text.writeAllocating(&out, .{ allocator, output_index, item_id, full_text }, struct {
        fn build(jw: *JsonWriter, alloc: std.mem.Allocator, idx: u32, id: []const u8, text: []const u8) (std.Io.Writer.Error || std.mem.Allocator.Error)!void {
            try jw.beginObject();
            try jw.fieldStr("type", "response.content_part.done");
            try jw.fieldGenerated("item_id", alloc, id);
            try jw.fieldInt("output_index", idx);
            try jw.fieldInt("content_index", @as(u32, 0));
            try jw.beginObjectField("part");
            try jw.fieldStr("type", "output_text");
            try jw.fieldGenerated("text", alloc, text);
            try jw.fieldRaw("annotations", "[]");
            try jw.endObject();
            try jw.endObject();
        }
    }.build);
    try http_conn.sendResponsesEvent(allocator, stream, seq, "response.content_part.done", part_done);

    const item_done = try json_text.writeAllocating(&out, .{ allocator, output_index, item_id, full_text }, struct {
        fn build(jw: *JsonWriter, alloc: std.mem.Allocator, idx: u32, id: []const u8, text: []const u8) (std.Io.Writer.Error || std.mem.Allocator.Error)!void {
            try jw.beginObject();
            try jw.fieldStr("type", "response.output_item.done");
            try jw.fieldInt("output_index", idx);
            try jw.beginObjectField("item");
            try jw.fieldStr("type", "message");
            try jw.fieldGenerated("id", alloc, id);
            try jw.fieldStr("role", "assistant");
            try jw.fieldStr("status", "completed");
            try jw.beginArrayField("content");
            try jw.beginObject();
            try jw.fieldStr("type", "output_text");
            try jw.fieldGenerated("text", alloc, text);
            try jw.fieldRaw("annotations", "[]");
            try jw.endObject();
            try jw.endArray();
            try jw.endObject();
            try jw.endObject();
        }
    }.build);
    try http_conn.sendResponsesEvent(allocator, stream, seq, "response.output_item.done", item_done);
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
    const keep_assistant = reply_mod.shouldParseToolCalls(finish_details);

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
        .created_at = io_util.nowSecs(io),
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
    var rs = try reply_stream.ReplyStream.init(a, .{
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
    try tok.addTestToken(300, "ab");
    try tok.addTestMerge("a", "b", 0);
    try tok.addTestToken(301, "cd");
    try tok.addTestMerge("c", "d", 1);
    const open_id = tok.specialTokenId("<think>").?;
    const close_id = tok.specialTokenId("</think>").?;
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
    const open_id = tok.specialTokenId("<think>").?;
    const close_id = tok.specialTokenId("</think>").?;
    const call_id = tok.specialTokenId("<tool_call>").?;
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
    var rs = try reply_stream.ReplyStream.init(a, .{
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
        .surface_budget = rs.cfg().surface_budget,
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
    try emitResponsesFunctionCallRest(a, &wire.conn, &seq, sink.call_item_index, .{ .id = sink.call_item_id.?, .call_id = rs.toolStreamConst().opened.?.id, .name = "write_file", .arguments = "{\"path\":\"report.md\"}" });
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
        try expectError(error.OutOfMemory, storeResponse(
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
    const prev_sch = server_state.shared().global_scheduler;
    server_state.shared().global_scheduler = &sch;
    defer server_state.shared().global_scheduler = prev_sch;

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
    const wide: c_int = 256 * 1024;
    _ = std.c.setsockopt(sv[0], std.posix.SOL.SOCKET, std.posix.SO.SNDBUF, std.mem.asBytes(&wide), @sizeOf(c_int));
    _ = std.c.setsockopt(sv[1], std.posix.SOL.SOCKET, std.posix.SO.RCVBUF, std.mem.asBytes(&wide), @sizeOf(c_int));
    var conn: Conn = undefined;
    Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, testing.io);
    var driver = Driver{ .sch = &sch, .tokens = seq_tokens.items };
    const t = try std.Thread.spawn(.{}, Driver.run, .{&driver});
    const req_body =
        \\{"model":"m","input":"hi","stream":true,"store":false,"return_progress":true,"tools":[{"type":"function","name":"get_time","parameters":{"type":"object"}}]}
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
    var progress_count: usize = 0;
    const last_progress = std.mem.lastIndexOf(u8, raw, "\"prompt_progress\"").?;
    try testing.expect(last_progress > in_prog and last_progress < rs);
    var lines = std.mem.splitScalar(u8, raw, '\n');
    while (lines.next()) |line| {
        if (!std.mem.startsWith(u8, line, "data: {")) continue;
        const p = try std.json.parseFromSlice(std.json.Value, a, line["data: ".len..], .{});
        defer p.deinit();
        if (p.value.object.get("prompt_progress")) |progress| {
            try testing.expectEqualStrings("response.in_progress", p.value.object.get("type").?.string);
            const total = progress.object.get("total").?.integer;
            try testing.expect(total > 0);
            try testing.expectEqual(if (progress_count == 0) @as(i64, 0) else total, progress.object.get("processed").?.integer);
            progress_count += 1;
        }
        if (p.value.object.get("sequence_number")) |sn| {
            try testing.expectEqual(expected_seq, sn.integer);
            expected_seq += 1;
        }
    }
    try testing.expect(expected_seq > 5);
    try testing.expectEqual(@as(usize, 2), progress_count);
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
    // macOS AF_UNIX default SO_SNDBUF is 8 KiB; widen so full SSE streams never deadlock before reading.
    const wide: c_int = 256 * 1024;
    _ = std.c.setsockopt(sv[0], std.posix.SOL.SOCKET, std.posix.SO.SNDBUF, std.mem.asBytes(&wide), @sizeOf(c_int));
    _ = std.c.setsockopt(sv[1], std.posix.SOL.SOCKET, std.posix.SO.RCVBUF, std.mem.asBytes(&wide), @sizeOf(c_int));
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
    const prev_sch = server_state.shared().global_scheduler;
    server_state.shared().global_scheduler = &sch;
    defer server_state.shared().global_scheduler = prev_sch;

    const saved_cont = server_state.continueAfterThought();
    server_state.setContinueAfterThought(true);
    defer server_state.setContinueAfterThought(saved_cont);

    const eos = [_]u32{eos_id};
    var xfm: trunk_mod.Trunk = undefined;
    xfm.spec = .{};
    var gen1 = generate_mod.Generator.initForTest(&xfm, undefined, &eos, std.testing.io);
    gen1.stop_token = eos_id;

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
    const wide: c_int = 256 * 1024;
    _ = std.c.setsockopt(sv[0], std.posix.SOL.SOCKET, std.posix.SO.SNDBUF, std.mem.asBytes(&wide), @sizeOf(c_int));
    _ = std.c.setsockopt(sv[1], std.posix.SOL.SOCKET, std.posix.SO.RCVBUF, std.mem.asBytes(&wide), @sizeOf(c_int));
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
    _ = std.c.setsockopt(sv2[0], std.posix.SOL.SOCKET, std.posix.SO.SNDBUF, std.mem.asBytes(&wide), @sizeOf(c_int));
    _ = std.c.setsockopt(sv2[1], std.posix.SOL.SOCKET, std.posix.SO.RCVBUF, std.mem.asBytes(&wide), @sizeOf(c_int));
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
    const prev_sch = server_state.shared().global_scheduler;
    server_state.shared().global_scheduler = &sch;
    defer server_state.shared().global_scheduler = prev_sch;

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
        var rs = try reply_stream.ReplyStream.init(a, .{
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
            .surface_budget = rs.cfg().surface_budget,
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
            .text = rs.rawText(),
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
        const rt = try resolvedStreamReasoningText(a, &tok, &wire.conn, &seq_num, true, null, rs.cfg().surface_budget, &sink, rs.deliveredReasoning(), split.reasoning_content, &reasoning_capped);
        const raw_msg = responsesMessageText(.text, false, a, parsed_tools.value, reply_calls, ended.text, split.content);
        const msg_item = try resolvedStreamMessageText(a, &wire.conn, &seq_num, true, &sink, raw_msg);
        var out_buf = std.ArrayList(u8).empty;
        defer out_buf.deinit(a);
        var emitted_tcs = std.ArrayList(chat_mod.ToolCall).empty;
        defer {
            for (emitted_tcs.items) |tc| a.free(tc.id);
            emitted_tcs.deinit(a);
        }
        try emitResponsesOutputItems(a, &wire.conn, &seq_num, true, parsed_tools.value, &sink, rs.toolStream(), &out_buf, &emitted_tcs, rt, msg_item, reply_calls);
        try testing.expectEqual(tool_progress.Owed.arguments, rs.toolStreamConst().owed(0));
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
    const prev_sch = server_state.shared().global_scheduler;
    server_state.shared().global_scheduler = &sch;
    defer server_state.shared().global_scheduler = prev_sch;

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
    const prev_sch = server_state.shared().global_scheduler;
    server_state.shared().global_scheduler = &sch;
    defer server_state.shared().global_scheduler = prev_sch;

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
    try tok.addTestIdToToken(euro_id, "\u{20ac}");
    try tok.addTestToken(301, "ab");
    try tok.addTestMerge("a", "b", 0);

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
    const prev_sch = server_state.shared().global_scheduler;
    server_state.shared().global_scheduler = &sch;
    defer server_state.shared().global_scheduler = prev_sch;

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
    try tok.addTestIdToToken(buf_tok_id, "there<think>plan</think><tool_call>");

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
    const prev_sch = server_state.shared().global_scheduler;
    server_state.shared().global_scheduler = &sch;
    defer server_state.shared().global_scheduler = prev_sch;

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
        var rs = try reply_stream.ReplyStream.init(a, .{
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
        var ended = try reply_mod.settle(a, .{ .text = rs.rawText(), .source = .{ .gated = null }, .finish_reason = "stop", .finish_details = null }, .{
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
        try emitResponsesOutputItems(a, &wire.conn, &seq_num, true, parsed_tools.value, &sink, rs.toolStream(), &out_buf, &emitted_tcs, null, msg_item, reply_calls);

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
        var rs = try reply_stream.ReplyStream.init(a, .{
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
        var rs = try reply_stream.ReplyStream.init(a, .{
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
        const raw_msg = responsesMessageText(.text, false, a, parsed_tools.value, &reply_calls, rs.rawText(), "Ok");
        const msg_item = try resolvedStreamMessageText(a, &wire.conn, &seq_num, true, &sink, raw_msg);
        var out_buf = std.ArrayList(u8).empty;
        defer out_buf.deinit(a);
        var emitted_tcs = std.ArrayList(chat_mod.ToolCall).empty;
        defer {
            for (emitted_tcs.items) |tc| a.free(tc.id);
            emitted_tcs.deinit(a);
        }
        try emitResponsesOutputItems(a, &wire.conn, &seq_num, true, parsed_tools.value, &sink, rs.toolStream(), &out_buf, &emitted_tcs, null, msg_item, &reply_calls);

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
        var rs = try reply_stream.ReplyStream.init(a, .{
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
        const raw_msg = responsesMessageText(.text, false, a, parsed_tools.value, &reply_calls, rs.rawText(), "Ok");
        const msg_item = try resolvedStreamMessageText(a, &wire.conn, &seq_num, true, &sink, raw_msg);
        var out_buf = std.ArrayList(u8).empty;
        defer out_buf.deinit(a);
        var emitted_tcs = std.ArrayList(chat_mod.ToolCall).empty;
        defer {
            for (emitted_tcs.items) |tc| a.free(tc.id);
            emitted_tcs.deinit(a);
        }
        try emitResponsesOutputItems(a, &wire.conn, &seq_num, true, parsed_tools.value, &sink, rs.toolStream(), &out_buf, &emitted_tcs, null, msg_item, &reply_calls);

        try testing.expect(rs.toolStreamConst().cut() != null);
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
        var rs = try reply_stream.ReplyStream.init(a, .{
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
        const raw_msg = responsesMessageText(.text, false, a, parsed_tools.value, &reply_calls, rs.rawText(), "");
        const msg_item = try resolvedStreamMessageText(a, &wire.conn, &seq_num, true, &sink, raw_msg);
        var out_buf = std.ArrayList(u8).empty;
        defer out_buf.deinit(a);
        var emitted_tcs = std.ArrayList(chat_mod.ToolCall).empty;
        defer {
            for (emitted_tcs.items) |tc| a.free(tc.id);
            emitted_tcs.deinit(a);
        }
        try emitResponsesOutputItems(a, &wire.conn, &seq_num, true, parsed_tools.value, &sink, rs.toolStream(), &out_buf, &emitted_tcs, null, msg_item, &reply_calls);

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
        var rs = try reply_stream.ReplyStream.init(a, .{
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

        var ended = try reply_mod.settle(a, .{ .text = rs.rawText(), .source = .{ .gated = null }, .finish_reason = "stop", .finish_details = null }, .{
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
        try expectError(
            error.OpenedCallMoved,
            emitResponsesOutputItems(a, &wire.conn, &seq_num, true, parsed_tools.value, &sink, rs.toolStream(), &out_buf, &emitted_tcs, split.reasoning_content, null, reply_calls),
        );
    }
}

// ─── WebSocket transport for /v1/responses ────────────────────────────────

const WsConnT = ws_mod.WsConn(Conn);

/// Connection-local LRU cache for `store: false` continuations on a WS session.
/// Bounded by BOTH `cap` (default 64) and `max_bytes` (default 16 MiB) so long sessions
/// or large conversations cannot pin unbounded heap memory.
/// Each entry owns its arena (StoredResponse.deinit frees both).
const WsLocalCache = struct {
    const default_cap: usize = 64;
    const default_max_bytes: usize = 16 * 1024 * 1024;

    map: std.StringHashMapUnmanaged(*responses_mod.StoredResponse) = .{},
    order: std.DoublyLinkedList = .{},
    cap: usize = default_cap,
    max_bytes: usize = default_max_bytes,
    used_bytes: usize = 0,
    gpa: std.mem.Allocator,

    fn put(self: *WsLocalCache, sr: *responses_mod.StoredResponse) !void {
        const entry_bytes = sr.approxBytes();
        if (self.map.fetchRemove(sr.id)) |kv| {
            self.order.remove(&kv.value.list_node);
            self.used_bytes -|= kv.value.cached_bytes;
            kv.value.deinit();
        }
        if (self.cap == 0 or entry_bytes > self.max_bytes) {
            sr.deinit();
            return;
        }
        while (self.map.count() >= self.cap or self.used_bytes +| entry_bytes > self.max_bytes) {
            const tail = self.order.last orelse break;
            const victim: *responses_mod.StoredResponse = @fieldParentPtr("list_node", tail);
            _ = self.map.remove(victim.id);
            self.order.remove(tail);
            self.used_bytes -|= victim.cached_bytes;
            victim.deinit();
        }
        try self.map.put(self.gpa, sr.id, sr);
        sr.cached_bytes = entry_bytes;
        self.used_bytes += entry_bytes;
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
            self.used_bytes -|= kv.value.cached_bytes;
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
        self.used_bytes = 0;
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
    const guard = ws_conn.conn.rebindLocalIo();
    defer guard.restore();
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
pub const TurnModels = @import("server_api_types.zig").TurnModels;

/// How a Responses WebSocket ends: the close frame `handleResponsesWebSocket` sends, none when the peer is gone.
const WsEnd = struct { code: ?u16, reason: []const u8 = "" };

fn wsEndOf(err: anyerror, message_limit: usize, reason_buf: *[123]u8) WsEnd {
    return switch (err) {
        error.WsClosed, error.WriteFailed => .{ .code = null },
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
            log.warn("WS /v1/responses ended: {s}\n", .{err_name.format(err)});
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
    ws_mod.handshake(ws_mod.Transport.from(Conn, stream), headers) catch |err| switch (err) {
        error.WsHandshake => {
            log.warn("WS handshake refused: missing or invalid Sec-WebSocket-Key\n", .{});
            return http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "A WebSocket upgrade needs a valid Sec-WebSocket-Key header", 400);
        },
        else => return err,
    };
    stream.wire_mode = .length_framed;
    log.info("WS /v1/responses connected\n", .{});

    var ws_conn = WsConnT.init(stream, &server_state.shared().max_request_bytes);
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

    var bridge: WsBridge = .{
        .impl = ws_conn,
        .sendTextC = WsBridge.cAbiSendText(wsBridgeSend),
        .allocator = allocator,
    };
    defer bridge.reset();

    while (true) {
        if (stream.write_state.hasError() or stream.peer_gone) return .{ .code = null };
        if (runtime_state.shared().shutdown_requested.load(.acquire)) return error.Shutdown;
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
        if (root.contains("ablation")) {
            try wsSendErrorTurn(allocator, ws_conn, 400, "invalid_request_error", request_ingress.unsupported_ablation);
            continue;
        }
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

        const prev_wire_mode = stream.enterWsMode(&bridge);
        defer stream.restoreWireMode(prev_wire_mode);

        bridge.reset();
        const model_id = turn_req.text("model") orelse "";
        if (models.controller) |ctl| if (!ctl.enter()) {
            try wsSendErrorTurn(allocator, ws_conn, 503, "unavailable", "Generation admission is closed");
            continue;
        };
        defer if (models.controller) |ctl| ctl.leave();
        const lm = (try models.acquire(allocator, stream, model_id)) orelse continue;
        defer models.drop(lm);
        var kept: ?*responses_mod.StoredResponse = null;
        const turn_result = handleResponses(allocator, stream, "", lm, .{
            .prev_history = prev_history,
            .kept = if (want_user_store) null else &kept,
            .preparsed_root = root,
            .ws_force_stream_and_store = true,
        });
        if (kept) |sr| local_cache.put(sr) catch sr.deinit();
        turn_result catch |err| {
            if (stream.write_state.hasError() or stream.peer_gone or err == error.WriteFailed) return .{ .code = null };
            log.warn("WS handleResponses error: {s}\n", .{err_name.format(err)});
            wsGenerationErrorTurn(allocator, ws_conn, err) catch |write_err| {
                if (write_err == error.WriteFailed or stream.write_state.hasError() or stream.peer_gone) return .{ .code = null };
            };
            continue;
        };
        if (stream.write_state.hasError() or stream.peer_gone) return .{ .code = null };

        if (prev_in_local) {
            if (wsTurnShouldEvictPrev(bridge.captured_status)) local_cache.evict(prev_id_owned.?);
        }
    }
}

/// Whether a WS turn's final response status should evict `previous_response_id` from the local cache.
/// Both `"completed"` and `"incomplete"` (e.g. `max_output_tokens`) are valid multi-turn continuations.
fn wsTurnShouldEvictPrev(captured_status: ?[]const u8) bool {
    const status = captured_status orelse return false;
    return !std.mem.eql(u8, status, "completed") and !std.mem.eql(u8, status, "incomplete");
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
    var media: @import("media_state.zig").MediaRefusal = .{ .server_error = false };
    @memset(&media.buf, 'm');
    media.len = media.buf.len;
    const Kind = struct { err: anyerror, context: ?model_registry_mod.MemoryContextRefusal = null, forward: bool = false, media: bool = false };
    var failures: usize = 0;
    var seq: u64 = 0;
    for ([_]Kind{ .{ .err = error.PrefillDoesNotFit, .context = fits }, .{ .err = error.PrefillDoesNotFit, .context = alone }, .{ .err = error.PrefillChunkDoesNotFit, .forward = true }, .{ .err = error.MediaRefused, .media = true } }) |kind| {
        const want = if (kind.context) |c| try bills.memoryContextRefusalMessage(a, c) else try a.dupe(u8, if (kind.forward) &forward else media.text());
        defer a.free(want);
        const esc = try json_text.jsonEscape(a, want);
        defer a.free(esc);
        for ([_]?generation_stream.ErrorSurface{ .openai, .anthropic, .{ .responses = &seq }, null }) |surface| for ([_]bool{ false, true }) |streamed| {
            if (surface == null and streamed) continue;
            var sv: [2]std.posix.fd_t = undefined;
            try t.expect(std.c.socketpair(1, 1, 0, &sv) == 0);
            defer _ = std.c.close(sv[1]);
            var conn: Conn = undefined;
            Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, t.io);
            if (streamed) conn.wire_mode = .{ .sse = .{} };
            server_state.slotRefusals().memory_context = kind.context;
            server_state.slotRefusals().forward = if (kind.forward) blk: {
                forward_refusal.record(&forward);
                break :blk forward_refusal.take();
            } else null;
            server_state.slotRefusals().media = if (kind.media) media else null;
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

test "M-38: ResponsesSink.emitEvents does not double-free call_item_id on mid-stream disconnect" {
    const a = testing.allocator;
    const FailOnSecond = struct {
        writes: usize = 0,
        fn send(impl: *anyopaque, _: []const u8) anyerror!void {
            const self: *@This() = @ptrCast(@alignCast(impl));
            self.writes += 1;
            if (self.writes >= 2) return error.BrokenPipe;
        }
    };
    var flaker: FailOnSecond = .{};
    var bridge: WsBridge = .{ .impl = &flaker, .sendTextFn = &FailOnSecond.send };
    var wire: http_conn.TestWire = undefined;
    try wire.init();
    defer wire.deinit();
    wire.conn.wire_mode = .{ .ws = &bridge };

    var seq_num: u64 = 0;
    var sink = ResponsesSink{ .allocator = a, .stream = &wire.conn, .seq = &seq_num };
    defer sink.deinit();

    var call_id = "call_1".*;
    var call_name = "lookup".*;
    const evs = [_]reply_stream.Event{
        .{ .tool_beat = .{ .beat = .open, .opened = .{ .id = &call_id, .name = &call_name } } },
    };
    // 1st write (output_item.added) succeeds and transfers `id` to `sink.call_item_id`;
    // 2nd write (function_call_arguments.delta) fails — errdefer must NOT free `id` again.
    try expectError(error.BrokenPipe, sink.emitEvents(&evs));
    try testing.expect(sink.call_item_id != null);
}

test "M-15: WsLocalCache enforces byte budget and evicts LRU before count cap" {
    const t = std.testing;
    var cache: WsLocalCache = .{ .gpa = t.allocator };
    defer cache.deinit();

    // 10 entries x 2 MiB = 20 MiB exceeds the 16 MiB default WS byte budget even though 10 < 64.
    const chunk_len: usize = 2 * 1024 * 1024;
    var id_buf: [32]u8 = undefined;
    for (0..10) |i| {
        const sr = try t.allocator.create(responses_mod.StoredResponse);
        errdefer t.allocator.destroy(sr);
        var arena = std.heap.ArenaAllocator.init(t.allocator);
        errdefer arena.deinit();
        const aa = arena.allocator();
        const id = try std.fmt.bufPrint(&id_buf, "ws_big_{d}", .{i});
        const payload = try aa.alloc(u8, chunk_len);
        @memset(payload, 'w');
        sr.* = .{
            .id = try aa.dupe(u8, id),
            .created_at = 0,
            .model = try aa.dupe(u8, "m"),
            .status = try aa.dupe(u8, "completed"),
            .body_json = payload,
            .history = &.{},
            .arena = arena,
        };
        try cache.put(sr);
    }
    try t.expect(cache.get("ws_big_0") == null);
    try t.expect(cache.get("ws_big_9") != null);
    try t.expect(cache.used_bytes <= WsLocalCache.default_max_bytes);

    // Tight byte-cap checks: LRU touch, oversized entry rejection, and evict accounting.
    const makeWsSized = struct {
        fn build(alloc: std.mem.Allocator, id: []const u8, payload_len: usize) !*responses_mod.StoredResponse {
            const sr = try alloc.create(responses_mod.StoredResponse);
            errdefer alloc.destroy(sr);
            var arena = std.heap.ArenaAllocator.init(alloc);
            errdefer arena.deinit();
            const aa = arena.allocator();
            const payload = try aa.alloc(u8, payload_len);
            @memset(payload, 'x');
            sr.* = .{
                .id = try aa.dupe(u8, id),
                .created_at = 0,
                .model = try aa.dupe(u8, "m"),
                .status = try aa.dupe(u8, "completed"),
                .body_json = payload,
                .history = &.{},
                .arena = arena,
            };
            return sr;
        }
    }.build;

    const first = try makeWsSized(t.allocator, "w1", 512);
    const unit_bytes = first.approxBytes();
    var tight: WsLocalCache = .{ .gpa = t.allocator, .cap = 64, .max_bytes = unit_bytes * 2 + 64 };
    defer tight.deinit();
    try tight.put(first);
    try tight.put(try makeWsSized(t.allocator, "w2", 512));
    try t.expect(tight.get("w1") != null); // Touch w1 -> w2 becomes LRU victim.
    try tight.put(try makeWsSized(t.allocator, "w3", 512));
    try t.expect(tight.get("w2") == null);
    try t.expect(tight.get("w1") != null);
    try t.expect(tight.get("w3") != null);
    try t.expect(tight.used_bytes <= tight.max_bytes);

    // Oversized single entry is dropped cleanly without evicting w1/w3.
    try tight.put(try makeWsSized(t.allocator, "too_big", unit_bytes * 4));
    try t.expect(tight.get("too_big") == null);
    try t.expect(tight.get("w1") != null);
    tight.evict("w1");
    tight.evict("w3");
    try t.expectEqual(@as(usize, 0), tight.used_bytes);
}

test "L-24: WebSocket /v1/responses preserves exact number spelling (1.0, 1e22) matching HTTP" {
    const a = testing.allocator;
    const shared_fields =
        \\"model":"m",
        \\"input":[
        \\  {"role":"user","content":"u"},
        \\  {"type":"function_call","call_id":"c1","name":"f","arguments":{"n":1.0,"e":1e22,"t":1e-7,"z":-0.0,"p":2.50}},
        \\  {"type":"function_call_output","call_id":"c1","output":"r"}
        \\],
        \\"tools":[{"type":"function","name":"f","description":"d","parameters":{"type":"object","properties":{"x":{"type":"number","minimum":1.0,"maximum":1e22}}}}],
        \\"text":{"format":{"type":"json_schema","name":"s","schema":{"type":"object","properties":{"v":{"type":"number","minimum":1.0,"maximum":1e22}}}}},
        \\"metadata":{"ratio":1.0,"scale":1e22}
    ;
    const http_body = "{" ++ shared_fields ++ "}";
    const ws_frame = "{\"type\":\"response.create\"," ++ shared_fields ++ "}";

    const http_doc = switch (try request_model.parseBodyObject(a, http_body)) {
        .ok => |d| d,
        else => return error.UnexpectedParseFailure,
    };
    defer http_doc.deinit();
    const ws_doc = switch (try request_model.parseBodyObject(a, ws_frame)) {
        .ok => |d| d,
        else => return error.UnexpectedParseFailure,
    };
    defer ws_doc.deinit();

    // Input items (including function_call object arguments), tools, schema instruction, and echoed envelopes
    // must match byte-for-byte between HTTP and WS and preserve exact client number spelling (1.0, 1e22).
    var http_pi = try responses_mod.parseInput(a, http_doc.object.get("input").?, null, null, null, .{});
    defer http_pi.deinit();
    var ws_pi = try responses_mod.parseInput(a, ws_doc.object.get("input").?, null, null, null, .{});
    defer ws_pi.deinit();
    try testing.expectEqual(http_pi.messages.items.len, ws_pi.messages.items.len);
    const http_args = http_pi.messages.items[1].tool_calls.?[0].arguments;
    const ws_args = ws_pi.messages.items[1].tool_calls.?[0].arguments;
    try testing.expectEqualStrings(http_args, ws_args);
    try testing.expect(std.mem.indexOf(u8, ws_args, "\"n\":1.0") != null);
    try testing.expect(std.mem.indexOf(u8, ws_args, "\"e\":1e22") != null);
    try testing.expect(std.mem.indexOf(u8, ws_args, "\"z\":-0.0") != null);
    try testing.expect(std.mem.indexOf(u8, ws_args, "\"p\":2.50") != null);

    const http_tools = try responses_mod.buildToolsJson(a, http_doc.object.get("tools").?.array);
    defer a.free(http_tools);
    const ws_tools = try responses_mod.buildToolsJson(a, ws_doc.object.get("tools").?.array);
    defer a.free(ws_tools);
    try testing.expectEqualStrings(http_tools, ws_tools);
    try testing.expect(std.mem.indexOf(u8, ws_tools, "\"minimum\":1.0") != null);
    try testing.expect(std.mem.indexOf(u8, ws_tools, "\"maximum\":1e22") != null);

    const http_tools_echo = try renderResponsesToolsEcho(a, http_doc.object.get("tools"));
    defer a.free(http_tools_echo);
    const ws_tools_echo = try renderResponsesToolsEcho(a, ws_doc.object.get("tools"));
    defer a.free(ws_tools_echo);
    try testing.expectEqualStrings(http_tools_echo, ws_tools_echo);
    try testing.expect(std.mem.indexOf(u8, ws_tools_echo, "\"minimum\":1.0") != null);
    try testing.expect(std.mem.indexOf(u8, ws_tools_echo, "\"maximum\":1e22") != null);

    const http_text_echo = try renderResponsesTextEcho(a, http_doc.object);
    defer a.free(http_text_echo);
    const ws_text_echo = try renderResponsesTextEcho(a, ws_doc.object);
    defer a.free(ws_text_echo);
    try testing.expectEqualStrings(http_text_echo, ws_text_echo);
    try testing.expect(std.mem.indexOf(u8, ws_text_echo, "\"minimum\":1.0") != null);
    try testing.expect(std.mem.indexOf(u8, ws_text_echo, "\"maximum\":1e22") != null);

    const http_meta_echo = try renderResponsesMetadataEcho(a, http_doc.object);
    defer a.free(http_meta_echo);
    const ws_meta_echo = try renderResponsesMetadataEcho(a, ws_doc.object);
    defer a.free(ws_meta_echo);
    try testing.expectEqualStrings(http_meta_echo, ws_meta_echo);
    try testing.expect(std.mem.indexOf(u8, ws_meta_echo, "\"ratio\":1.0") != null);
    try testing.expect(std.mem.indexOf(u8, ws_meta_echo, "\"scale\":1e22") != null);

    const ws_schema = responses_mod.parseTextFormat(ws_doc.object.get("text")).schema_value;
    const http_schema = responses_mod.parseTextFormat(http_doc.object.get("text")).schema_value;
    const http_instr = try buildResponsesJsonInstruction(a, http_schema, false);
    defer a.free(http_instr);
    const ws_instr = try buildResponsesJsonInstruction(a, ws_schema, false);
    defer a.free(ws_instr);
    try testing.expectEqualStrings(http_instr, ws_instr);
    try testing.expect(std.mem.indexOf(u8, ws_instr, "\"minimum\":1.0") != null);
    try testing.expect(std.mem.indexOf(u8, ws_instr, "\"maximum\":1e22") != null);

    // Confirm the test is non-vacuous: default `.parse_numbers = true` respells 1.0/1e22 lossily.
    const lossy = try std.json.parseFromSlice(std.json.Value, a, ws_frame, .{});
    defer lossy.deinit();
    const lossy_tools = try responses_mod.buildToolsJson(a, lossy.value.object.get("tools").?.array);
    defer a.free(lossy_tools);
    try testing.expect(!std.mem.eql(u8, ws_tools, lossy_tools));
}

test "L-110: WS turn ending response.incomplete preserves previous_response_id in local cache" {
    try testing.expect(!wsTurnShouldEvictPrev("completed"));
    try testing.expect(!wsTurnShouldEvictPrev("incomplete"));
    try testing.expect(!wsTurnShouldEvictPrev(null));
    try testing.expect(wsTurnShouldEvictPrev("failed"));
    try testing.expect(wsTurnShouldEvictPrev("cancelled"));
}

test "M-56: handleResponses returns 400 when tool_choice forces a tool with no tools declared" {
    const a = testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    var tok = try tokenizer_mod.byteTokenizerForTests(a, arena_state.allocator(), &.{"<|im_end|>"});
    defer tokenizer_mod.deinitTestTokenizer(&tok);
    var cfg = model_mod.ModelConfig{ .num_hidden_layers = 0 };
    var chat_cfg = chat_mod.ChatConfig{ .chat_template = "", .bos_token = null, .eos_token = "<|im_end|>", .add_bos_token = false, .allocator = a };
    var lm: LoadedModel = undefined;
    lm.id = "m";
    lm.path = "";
    lm.config = &cfg;
    lm.tokenizer = &tok;
    lm.chat_config = &chat_cfg;
    lm.handle = null;
    lm.drafter_block_size = 0;
    lm.mtp = null;
    lm.mtp_depth = 0;
    lm.prefix_cache = null;
    lm.tokenize_cache = null;

    const cases = [_][]const u8{
        "{\"input\":\"hi\",\"tool_choice\":\"required\"}",
        "{\"input\":\"hi\",\"tools\":[],\"tool_choice\":\"required\"}",
        "{\"input\":\"hi\",\"tool_choice\":{\"type\":\"function\",\"name\":\"get_time\"}}",
    };
    for (cases) |body| {
        var sv: [2]std.posix.fd_t = undefined;
        try testing.expect(std.c.socketpair(1, 1, 0, &sv) == 0);
        defer _ = std.c.close(sv[1]);
        var conn: Conn = undefined;
        Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, testing.io);
        try handleResponses(a, &conn, body, &lm, .{});
        _ = std.c.close(sv[0]);
        var out = std.ArrayList(u8).empty;
        defer out.deinit(a);
        var buf: [2048]u8 = undefined;
        while (true) {
            const n = std.c.read(sv[1], &buf, buf.len);
            if (n <= 0) break;
            try out.appendSlice(a, buf[0..@intCast(n)]);
        }
        try testing.expect(std.mem.startsWith(u8, out.items, "HTTP/1.1 400 Bad Request\r\n"));
    }
}

test "R3A-01: buildResponsesEnvelope formats valid tiny and subnormal floats without NoSpaceLeft" {
    const a = testing.allocator;
    for ([_][]const u8{
        "{\"model\":\"m\",\"input\":\"hi\",\"temperature\":1e-35,\"top_p\":1e-35,\"presence_penalty\":-1e-35,\"frequency_penalty\":1e-35}",
        "{\"model\":\"m\",\"input\":\"hi\",\"temperature\":1.4e-45,\"top_p\":1.4e-45,\"presence_penalty\":-1.4e-45,\"frequency_penalty\":1.4e-45}",
    }) |req_body| {
        var parsed = try std.json.parseFromSlice(std.json.Value, a, req_body, .{});
        defer parsed.deinit();
        var fault_buf: [256]u8 = undefined;
        const checked = switch (request_fields.check(.responses, &fault_buf, parsed.value.object)) {
            .ok => |c| c,
            .fault => return error.UnexpectedFault,
        };
        const echo: ResponseEcho = .{
            .temperature = checked.number("temperature").?,
            .top_p = checked.number("top_p").?,
            .presence_penalty = checked.additivePenalty("presence_penalty"),
            .frequency_penalty = checked.additivePenalty("frequency_penalty"),
        };
        const envelope = try buildResponsesEnvelope(testing.io, a, "\"resp_1\"", "\"m\"", "in_progress", "[]", null, false, null, false, false, null, null, echo, 0, 0, 0, 0);
        defer a.free(envelope);
        var out = try std.json.parseFromSlice(std.json.Value, a, envelope, .{});
        defer out.deinit();
        try testing.expect(out.value == .object);
    }
}

test "R3A-08: renderResponsesReasoningEcho preserves none and xhigh effort words" {
    const a = testing.allocator;
    for ([_][]const u8{ "none", "minimal", "low", "medium", "high", "xhigh" }) |word| {
        const body = try std.fmt.allocPrint(a, "{{\"reasoning\":{{\"effort\":\"{s}\"}}}}", .{word});
        defer a.free(body);
        var parsed = try std.json.parseFromSlice(std.json.Value, a, body, .{});
        defer parsed.deinit();
        const echoed = try renderResponsesReasoningEcho(a, parsed.value.object);
        defer a.free(echoed);
        var out = try std.json.parseFromSlice(std.json.Value, a, echoed, .{});
        defer out.deinit();
        const eff = out.value.object.get("effort") orelse return error.MissingEffort;
        try testing.expect(eff == .string);
        try testing.expectEqualStrings(word, eff.string);
    }
    // `enabled: false` suppresses echoing a stale `effort` word.
    {
        var parsed = try std.json.parseFromSlice(std.json.Value, a, "{\"reasoning\":{\"enabled\":false,\"effort\":\"high\"}}", .{});
        defer parsed.deinit();
        const echoed = try renderResponsesReasoningEcho(a, parsed.value.object);
        defer a.free(echoed);
        var out = try std.json.parseFromSlice(std.json.Value, a, echoed, .{});
        defer out.deinit();
        try testing.expect(out.value.object.get("effort").? == .null);
    }
}

test "R5C-03: Responses nested function tool accepted by toolsFault must preserve name/schema in buildToolsJson and match responsesToolExists/validateToolChoice" {
    const a = testing.allocator;
    const nested_tools_json =
        \\[{"type":"function","function":{"name":"get_weather","description":"Get weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}]
    ;
    var parsed_tools = try std.json.parseFromSlice(std.json.Value, a, nested_tools_json, .{});
    defer parsed_tools.deinit();

    // 1. Ingress accepts the nested shape (consistent with appendFunctionToolEcho).
    var fault_buf: [256]u8 = undefined;
    try testing.expectEqual(@as(?[]const u8, null), request_parse.toolsFault(&fault_buf, parsed_tools.value, .responses));

    // 2. buildToolsJson must preserve the function name and parameters (not emit name:"" / parameters:{}).
    const built = try responses_mod.buildToolsJson(a, parsed_tools.value.array);
    defer a.free(built);
    var built_parsed = try std.json.parseFromSlice(std.json.Value, a, built, .{});
    defer built_parsed.deinit();
    const fn_obj = built_parsed.value.array.items[0].object.get("function").?.object;
    try testing.expectEqualStrings("get_weather", fn_obj.get("name").?.string);
    try testing.expect(fn_obj.get("parameters").?.object.get("properties") != null);

    // 3. responsesToolExists (findResponsesFunction) and validateToolChoice must recognize the nested tool.
    try testing.expect(responsesToolExists(parsed_tools.value, "get_weather"));
    try testing.expectEqual(
        tool_calls_mod.ToolChoiceFault.none,
        tool_calls_mod.validateToolChoice(a, .{ .named = "get_weather" }, true, built),
    );
}

test "Responses WebSocket admits each turn independently and keeps answering after a drain" {
    const ctl_type = @import("internal_mode.zig").InternalModeController;
    const Backend = struct {
        var ctl: *ctl_type = undefined;
        var holds: usize = 0;

        fn hold(_: std.mem.Allocator, _: *Conn, _: []const u8) !?*LoadedModel {
            holds += 1;
            try std.testing.expectEqual(@as(u32, 1), ctl.in_flight);
            try std.testing.expect(ctl.m.command(.drain, 1, .{}, ctl.now_fn(ctl.io)) == .ok);
            return null;
        }

        fn release(_: *LoadedModel) void {
            unreachable;
        }
    };
    const t = std.testing;
    var ctl = ctl_type.init(t.io, undefined);
    Backend.ctl = &ctl;
    Backend.holds = 0;
    var wire: http_conn.TestWire = undefined;
    try wire.init();
    defer wire.deinit();
    initGlobalResponseStore(t.io, t.allocator);
    defer deinitGlobalResponseStore();
    const turn = comptime http_conn.clientFrame(0x81, "{\"type\":\"response.create\",\"input\":\"hi\"}");
    const frames: []const u8 = comptime turn ++ turn ++ http_conn.clientFrame(0x89, "ok") ++ http_conn.clientFrame(0x88, "");
    try t.expectEqual(@as(isize, frames.len), std.c.send(wire.peer, frames.ptr, frames.len, 0));
    var limit = std.atomic.Value(usize).init(1 << 20);
    var ws = WsConnT.init(&wire.conn, &limit);
    defer ws.deinit(t.allocator);
    const end = try wsServeTurns(t.allocator, &wire.conn, &ws, .{ .controller = &ctl, .hold = Backend.hold, .release = Backend.release });
    try t.expectEqual(@as(?u16, 1000), end.code);
    try t.expectEqual(@as(usize, 1), Backend.holds);
    try t.expectEqual(@as(u32, 0), ctl.in_flight);
    var buf: [512]u8 = undefined;
    const reply = wire.read(&buf);
    try t.expect(std.mem.indexOf(u8, reply, "{\"type\":\"error\",\"status\":503,\"error\":{\"code\":\"unavailable\",\"message\":\"Generation admission is closed\"}}") != null);
    try t.expect(std.mem.endsWith(u8, reply, "\x8a\x02ok"));
}

test "WS /v1/responses exits immediately with code=null and zero follow-up writes on start, mid-stream, finish, and error-turn WriteFailed" {
    const t = std.testing;
    const a = t.allocator;
    const prev_limit = http_conn.sendLimitMsPtr().*;
    http_conn.sendLimitMsPtr().* = 25;
    defer http_conn.sendLimitMsPtr().* = prev_limit;

    // 0. wsEndOf maps error.WriteFailed directly to code=null (no close frame attempt).
    var reason_buf: [123]u8 = undefined;
    try t.expectEqual(@as(?u16, null), wsEndOf(error.WriteFailed, 1024, &reason_buf).code);

    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    var tok = try tokenizer_mod.byteTokenizerForTests(a, arena_state.allocator(), &.{"<|im_end|>"});
    defer tokenizer_mod.deinitTestTokenizer(&tok);
    const eos_id = tok.specialTokenId("<|im_end|>").?;

    var cfg = model_mod.ModelConfig{ .num_hidden_layers = 0, .pinned_context = 4096 };
    cfg.addEosToken(eos_id);
    var chat_cfg = chat_mod.ChatConfig{
        .chat_template = "{% for m in messages %}{{ m.role }}:{{ m.content }}{% endfor %}",
        .bos_token = null,
        .eos_token = "<|im_end|>",
        .add_bos_token = false,
        .allocator = a,
    };
    try chat_cfg.compile();
    defer chat_cfg.dropCompiled();

    var lm: LoadedModel = undefined;
    lm.id = "m";
    lm.path = "";
    lm.config = &cfg;
    lm.weights = null;
    lm.handle = null;
    lm.tokenizer = &tok;
    lm.chat_config = &chat_cfg;
    lm.vision_encoder = null;
    lm.drafter_path = "";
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

    const Backend = struct {
        var model: *LoadedModel = undefined;
        fn hold(_: std.mem.Allocator, _: *Conn, _: []const u8) !?*LoadedModel {
            return model;
        }
        fn release(_: *LoadedModel) void {}
    };
    Backend.model = &lm;

    initGlobalResponseStore(t.io, a);
    defer deinitGlobalResponseStore();

    const Scenario = enum { start_timeout, mid_stream_timeout, finish_timeout, error_turn_timeout };
    const turn_frame = comptime http_conn.clientFrame(0x81, "{\"type\":\"response.create\",\"input\":\"hi\"}");

    const Watch = struct {
        io: std.Io,
        peer: std.posix.fd_t,
        done: std.Io.Event = .unset,
        fired: std.atomic.Value(bool) = .init(false),
        fn run(w: *@This()) void {
            w.done.waitTimeout(w.io, .{ .duration = .{ .raw = .fromMilliseconds(2_000), .clock = .awake } }) catch {
                w.fired.store(true, .release);
                _ = std.c.shutdown(w.peer, std.posix.SHUT.RDWR);
            };
        }
    };

    const Driver = struct {
        sch: *scheduler_mod.Scheduler,
        eos: u32,
        scenario: Scenario,
        server_fd: std.posix.fd_t,
        observed_cancel: std.atomic.Value(bool) = .init(false),
        fn run(self: *@This()) void {
            self.sch.queue_mu.lockUncancelable(self.sch.io);
            while (self.sch.pending.items.len == 0) {
                self.sch.queue_cond.waitUncancelable(self.sch.io, &self.sch.queue_mu);
            }
            const slot = self.sch.pending.items[0];
            self.sch.queue_mu.unlock(self.sch.io);
            slot.prompt_tokens = 8;

            switch (self.scenario) {
                .start_timeout => unreachable,
                .mid_stream_timeout => {
                    for (0..400) |_| {
                        if (slot.cancelled.load(.acquire)) {
                            self.observed_cancel.store(true, .release);
                            break;
                        }
                        slot.pushToken('z');
                        slot.completion_tokens += 1;
                    }
                    const t0 = io_util.nowMsMonotonic(self.sch.io);
                    while (!slot.cancelled.load(.acquire) and io_util.nowMsMonotonic(self.sch.io) - t0 < 1_000) {
                        self.sch.io.sleep(.fromMilliseconds(2), .awake) catch {};
                    }
                    if (slot.cancelled.load(.acquire)) self.observed_cancel.store(true, .release);
                    slot.pushToken(self.eos);
                    slot.markFinished("stop");
                },
                .finish_timeout => {
                    // Fill socket buffer right before finishing so stream_pump exits cleanly and
                    // finishResponsesTurn hits SendTimedOut on its terminal WS write.
                    http_conn.fillSocketNonBlocking(self.server_fd);
                    slot.markFinished("stop");
                },
                .error_turn_timeout => {
                    // Fill socket buffer right before failing the slot so handleResponses raises
                    // GenerationFailed (write_state.err == null) and wsGenerationErrorTurn hits SendTimedOut.
                    http_conn.fillSocketNonBlocking(self.server_fd);
                    slot.markError("GenerationFailed");
                },
            }
        }
    };

    for ([_]Scenario{ .start_timeout, .mid_stream_timeout, .finish_timeout, .error_turn_timeout }) |scenario| {
        var sch = scheduler_mod.submitTestScheduler(a, 2);
        defer {
            sch.deinitCleanupQueueForTest();
            sch.pending.deinit(a);
            sch.prefilling.deinit(a);
            sch.decoding.deinit(a);
        }
        const prev_sch = server_state.shared().global_scheduler;
        server_state.shared().global_scheduler = &sch;
        defer server_state.shared().global_scheduler = prev_sch;

        var sv: [2]std.posix.fd_t = undefined;
        try t.expectEqual(@as(c_int, 0), std.c.socketpair(std.posix.AF.UNIX, std.posix.SOCK.STREAM, 0, &sv));
        defer _ = std.c.close(sv[1]);
        const small: c_int = 2048;
        _ = std.c.setsockopt(sv[0], std.posix.SOL.SOCKET, std.posix.SO.SNDBUF, std.mem.asBytes(&small), @sizeOf(c_int));
        _ = std.c.setsockopt(sv[1], std.posix.SOL.SOCKET, std.posix.SO.RCVBUF, std.mem.asBytes(&small), @sizeOf(c_int));

        if (scenario == .start_timeout) http_conn.fillSocketNonBlocking(sv[0]);

        // Send a single response.create frame and keep sv[1] open with no close frame:
        // any regression that loops back into ws_conn.readMessage blocks until the watchdog fires.
        try t.expectEqual(@as(isize, turn_frame.len), std.c.send(sv[1], turn_frame.ptr, turn_frame.len, 0));

        var conn: Conn = undefined;
        Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, t.io);
        var limit = std.atomic.Value(usize).init(1 << 20);
        var ws = WsConnT.init(&conn, &limit);
        defer ws.deinit(a);

        var driver = Driver{ .sch = &sch, .eos = eos_id, .scenario = scenario, .server_fd = sv[0] };
        const driver_th = if (scenario != .start_timeout) try std.Thread.spawn(.{}, Driver.run, .{&driver}) else null;
        var watch: Watch = .{ .io = t.io, .peer = sv[1] };
        const wd = try std.Thread.spawn(.{}, Watch.run, .{&watch});

        const end = wsServeTurns(a, &conn, &ws, .{ .hold = Backend.hold, .release = Backend.release }) catch |err|
            wsEndOf(err, ws.message_limit, &reason_buf);
        watch.done.set(t.io);
        wd.join();
        if (driver_th) |th| th.join();
        _ = std.c.close(sv[0]);

        try t.expectEqual(false, watch.fired.load(.acquire));
        try t.expectEqual(@as(?u16, null), end.code);
        try t.expectEqualStrings("SendTimedOut", conn.write_state.errorName() orelse "");
        if (scenario == .mid_stream_timeout) try t.expectEqual(true, driver.observed_cancel.load(.acquire));

        var wire_buf = std.ArrayList(u8).empty;
        defer wire_buf.deinit(a);
        var tmp: [2048]u8 = undefined;
        while (true) {
            const n = std.c.read(sv[1], &tmp, tmp.len);
            if (n <= 0) break;
            try wire_buf.appendSlice(a, tmp[0..@intCast(n)]);
        }
        // Zero follow-up error frames or close frames may be written once WriteFailed/SendTimedOut latches.
        try t.expectEqual(@as(?usize, null), std.mem.indexOf(u8, wire_buf.items, "\"type\":\"error\""));
        if (scenario == .start_timeout) {
            for (wire_buf.items) |b| try t.expectEqual(@as(u8, 'x'), b);
        } else {
            try t.expect(std.mem.indexOf(u8, wire_buf.items, "\"type\":\"response.created\"") != null);
        }
    }
}

test "Responses SSE delta emitters: zero heap allocations on normal tokens, bit-exact wire format, and >4 KiB heap fallback" {
    const a = std.testing.allocator;
    var wire: http_conn.TestWire = undefined;
    try wire.init();
    defer wire.deinit();

    const special = "hi \"q\"\\b\n\r\t\x00\x1b héllo \u{4e2d}\u{6587} \u{1F600}";
    const esc_special = try json_text.jsonEscape(a, special);
    defer a.free(esc_special);

    var rbuf: [8192]u8 = undefined;
    var seq: u64 = 10;

    // 1. Reasoning, message, and function-call deltas (including http_conn.sendResponsesEvent) must do 0 heap allocations.
    try emitResponsesReasoningDelta(std.testing.failing_allocator, &wire.conn, &seq, 0, "rs_1", special);
    const raw_r = wire.read(&rbuf);
    const want_r = try std.fmt.allocPrint(a,
        \\event: response.reasoning_summary_text.delta
        \\data: {{"type":"response.reasoning_summary_text.delta","item_id":"rs_1","output_index":0,"summary_index":0,"delta":{s},"sequence_number":10}}
        \\
        \\
    , .{esc_special});
    defer a.free(want_r);
    try std.testing.expectEqualStrings(want_r, raw_r);

    try emitResponsesMessageDelta(std.testing.failing_allocator, &wire.conn, &seq, 1, "msg_1", special);
    const raw_m = wire.read(&rbuf);
    const want_m = try std.fmt.allocPrint(a,
        \\event: response.output_text.delta
        \\data: {{"type":"response.output_text.delta","item_id":"msg_1","output_index":1,"content_index":0,"delta":{s},"sequence_number":11}}
        \\
        \\
    , .{esc_special});
    defer a.free(want_m);
    try std.testing.expectEqualStrings(want_m, raw_m);

    try emitResponsesFunctionCallDelta(std.testing.failing_allocator, &wire.conn, &seq, 2, "fc_1", special);
    const raw_f = wire.read(&rbuf);
    const want_f = try std.fmt.allocPrint(a,
        \\event: response.function_call_arguments.delta
        \\data: {{"type":"response.function_call_arguments.delta","item_id":"fc_1","output_index":2,"delta":{s},"sequence_number":12}}
        \\
        \\
    , .{esc_special});
    defer a.free(want_f);
    try std.testing.expectEqualStrings(want_f, raw_f);

    // 2. Payload > 4 KiB triggers heap fallback cleanly in both delta formatter and sendResponsesEvent with zero leaks.
    var big: [5000]u8 = @splat('C');
    big[0] = '"';
    big[2500] = '\n';
    big[4999] = '\\';
    const esc_big = try json_text.jsonEscape(a, &big);
    defer a.free(esc_big);
    try emitResponsesMessageDelta(a, &wire.conn, &seq, 1, "msg_1", &big);
    const raw_big = wire.read(&rbuf);
    const want_big = try std.fmt.allocPrint(a,
        \\event: response.output_text.delta
        \\data: {{"type":"response.output_text.delta","item_id":"msg_1","output_index":1,"content_index":0,"delta":{s},"sequence_number":13}}
        \\
        \\
    , .{esc_big});
    defer a.free(want_big);
    try std.testing.expectEqualStrings(want_big, raw_big);
}

test "H3: isJsonObjectString zero-DOM Scanner and ResponsesToolIndex match reference semantics" {
    const a = testing.allocator;

    // 1. Differential parity of zero-DOM isJsonObjectString against std.json.parseFromSlice(std.json.Value).
    const refIsJsonObject = struct {
        fn check(allocator: std.mem.Allocator, text: []const u8) bool {
            const parsed = std.json.parseFromSlice(std.json.Value, allocator, text, .{}) catch return false;
            defer parsed.deinit();
            return parsed.value == .object;
        }
    }.check;

    const json_cases = [_][]const u8{
        "{}",
        "  { \"a\" : [1, true, false, null, \"x\\n\\u0041\", {\"nested\": -3.14e2}] }  ",
        "[]",
        "123",
        "\"str\"",
        "true",
        "false",
        "null",
        "",
        "   ",
        "{bad",
        "{\"a\":}",
        "{} trailing",
        "{}{}",
        "{\"a\":\"\\uD800\"}",
        "{\"a\":\"\x00\"}",
        "{\"k\":\"v\",}",
    };
    for (json_cases) |s| {
        try testing.expectEqual(refIsJsonObject(a, s), isJsonObjectString(a, s));
    }

    // Large nested JSON object (~8 KiB) parity.
    var big_obj = std.ArrayList(u8).empty;
    defer big_obj.deinit(a);
    try big_obj.appendSlice(a, "{\"payload\":\"");
    try big_obj.appendNTimes(a, 'x', 8192);
    try big_obj.appendSlice(a, "\",\"ok\":true}");
    try testing.expectEqual(refIsJsonObject(a, big_obj.items), isJsonObjectString(a, big_obj.items));
    try testing.expect(isJsonObjectString(a, big_obj.items));

    // 2. ResponsesToolIndex + evaluateResponsesCall + responsesMessageTextWithEvals parity across flat, nested,
    //    namespaced, duplicate-name (first-declaration-wins), and >16 calls (heap fallback) cases.
    const tools_json =
        \\[
        \\  {"type":"function","name":"flat_tool","parameters":{"type":"object"}},
        \\  {"type":"function","function":{"name":"nested_tool","parameters":{"type":"object"}}},
        \\  {"type":"namespace","name":"ns_a","tools":[
        \\    {"type":"function","name":"ns_tool","parameters":{"type":"object"}},
        \\    {"type":"function","name":"flat_tool","parameters":{"type":"object"}}
        \\  ]},
        \\  {"type":"namespace","name":"ns_b","tools":[
        \\    {"type":"function","name":"ns_tool","parameters":{"type":"object"}}
        \\  ]}
        \\]
    ;
    const parsed_tools = try std.json.parseFromSlice(std.json.Value, a, tools_json, .{});
    defer parsed_tools.deinit();

    var idx = try ResponsesToolIndex.init(a, parsed_tools.value);
    defer idx.deinit(a);

    var calls: [20]tool_syntax.ParsedToolCall = undefined;
    for (&calls, 0..) |*c, i| {
        c.* = switch (i % 5) {
            0 => .{ .name = "flat_tool", .arguments = "{\"x\":1}" },
            1 => .{ .name = "nested_tool", .arguments = "{}" },
            2 => .{ .name = "ns_tool", .arguments = "{\"id\":2}" },
            3 => .{ .name = "undeclared_tool", .arguments = "{}" },
            else => .{ .name = "flat_tool", .arguments = "[1,2]" },
        };
    }

    var evals: [20]EvaluatedCall = undefined;
    for (calls, &evals) |tc, *ev| {
        ev.* = evaluateResponsesCall(a, &idx, tc);
        const ref_drop = responsesCallDropped(a, parsed_tools.value, tc);
        if (ref_drop) |want_why| {
            try testing.expectEqualStrings(want_why, ev.drop_reason.?);
            try testing.expectEqual(@as(?[]const u8, null), ev.namespace);
        } else {
            try testing.expectEqual(@as(?[]const u8, null), ev.drop_reason);
            const want_ns = responsesCallNamespace(parsed_tools.value, tc.name);
            if (want_ns) |ns| {
                try testing.expectEqualStrings(ns, ev.namespace.?);
            } else {
                try testing.expectEqual(@as(?[]const u8, null), ev.namespace);
            }
        }
    }
    // Verify first-declaration precedence on duplicate names (`flat_tool` -> null, `ns_tool` -> "ns_a").
    try testing.expectEqual(@as(?[]const u8, null), evals[0].namespace);
    try testing.expectEqualStrings("ns_a", evals[2].namespace.?);

    // Verify responsesMessageTextWithEvals matches responsesMessageText on kept, all-dropped, empty, and null calls.
    try testing.expectEqual(
        responsesMessageText(.text, false, a, parsed_tools.value, &calls, "Before", "Before"),
        responsesMessageTextWithEvals(.text, false, &calls, &evals, "Before", "Before"),
    );
    const all_dropped = [_]tool_syntax.ParsedToolCall{ calls[3], calls[4] };
    const all_dropped_evals = [_]EvaluatedCall{ evals[3], evals[4] };
    try testing.expectEqual(
        responsesMessageText(.text, false, a, parsed_tools.value, &all_dropped, "Done.", "Done."),
        responsesMessageTextWithEvals(.text, false, &all_dropped, &all_dropped_evals, "Done.", "Done."),
    );
    try testing.expectEqual(
        responsesMessageText(.text, false, a, parsed_tools.value, null, "Plain", "Plain"),
        responsesMessageTextWithEvals(.text, false, null, &.{}, "Plain", "Plain"),
    );
}
