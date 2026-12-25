//! OpenAI `/v1/chat/completions` HTTP surface: request parsing, grammar/thinking/tool-choice arming,
//! non-streaming JSON response rendering, and SSE streaming delivery.
const std = @import("std");
const http = @import("http.zig");
const http_conn = @import("http_conn.zig");
const server_state = @import("server_state.zig");
const request_parse = @import("request_parse.zig");
const request_fields = @import("request_fields.zig");
const request_arm = @import("request_arm.zig");
const request_policy = @import("request_policy.zig");
const request_media = @import("media_types.zig");
const request_admission = @import("request_admission.zig");
const request_ingress = @import("request_ingress.zig");
const generation_stream = @import("generation_stream.zig");
const stream_pump = @import("stream_pump.zig");
const reply_pump = @import("reply_pump.zig");
const reply_mod = @import("text_chat.zig").reply;
const reply_stream = @import("text_chat.zig").reply_stream;
const tool_progress = @import("text_chat.zig").tool_progress;
const effort_mod = @import("effort.zig");
const decode_constraints = @import("text_chat.zig").decode_constraints;
const rp_mod = @import("text_chat.zig").reasoning_protocol;
const think_tags = @import("text_chat.zig").think_tags;
const tool_calls_mod = @import("text_chat.zig").tool_calls;
const chat_mod = @import("text_chat.zig").chat;
const model_mod = @import("model.zig");
const model_settings = @import("model_settings.zig");
const model_registry_mod = @import("model_registry.zig");
const tokenizer_mod = @import("text_chat.zig").tokenizer;
const scheduler_mod = @import("scheduler/state.zig");
const json_text = @import("text/json_text.zig");
const io_util = @import("io_util.zig");
const log = @import("log.zig");

const Conn = http_conn.Conn;
const LoadedModel = model_registry_mod.LoadedModel;
const Stopwatch = io_util.Stopwatch;
const nowSecs = io_util.nowSecs;
const nowMs = io_util.nowMs;
const nextCompletionId = io_util.nextCompletionId;
const JsonWriter = json_text.JsonWriter;

/// Whether `/v1/chat/completions` extends the trailing assistant message.
///
/// The flag alone is not enough — the conversation has to BE continuable
/// (`chat_mod.continuationRequested`). A flag set on a user-final request is
/// ignored rather than 400'd: the request is perfectly answerable as an
/// ordinary turn, and refusing it would break the obvious client that sets the
/// field once for the whole session.
fn continueFinalMessageRequested(req: request_fields.Checked(.chat), messages: []const chat_mod.Message) bool {
    if (!(req.flag("continue_final_message") orelse false)) return false;
    return chat_mod.continuationRequested(messages);
}

pub const MAX_PREDICTION_BYTES: usize = 256 * 1024;

/// Truncates `s` to at most `max_bytes` without splitting a multi-byte UTF-8 scalar value.
fn utf8Floor(s: []const u8, max_bytes: usize) usize {
    if (s.len <= max_bytes) return s.len;
    var n = max_bytes;
    while (n > 0 and (s[n] & 0xC0) == 0x80) n -= 1;
    return n;
}

/// Extracts the plain text from OpenAI `prediction: {"type": "content", "content": string | [{type: "text", text}]}`.
/// Bounds output to `MAX_PREDICTION_BYTES` on a valid UTF-8 boundary before allocation.
/// Returns `null` when absent, non-content, or empty. Never fails on unknown shapes so requests remain compatible.
pub fn parsePredictionContent(allocator: std.mem.Allocator, val_opt: ?std.json.Value) !?[]u8 {
    const val = val_opt orelse return null;
    if (val != .object) return null;
    const ty = val.object.get("type") orelse return null;
    if (ty != .string or !std.mem.eql(u8, ty.string, "content")) return null;
    const content = val.object.get("content") orelse return null;
    switch (content) {
        .string => |s| {
            const n = utf8Floor(s, MAX_PREDICTION_BYTES);
            if (n == 0) return null;
            return try allocator.dupe(u8, s[0..n]);
        },
        .array => |arr| {
            var out = std.ArrayList(u8).empty;
            errdefer out.deinit(allocator);
            for (arr.items) |item| {
                if (out.items.len >= MAX_PREDICTION_BYTES) break;
                if (item != .object) continue;
                const it_ty = item.object.get("type") orelse continue;
                if (it_ty != .string or !std.mem.eql(u8, it_ty.string, "text")) continue;
                const txt = item.object.get("text") orelse continue;
                if (txt != .string or txt.string.len == 0) continue;
                const rem = MAX_PREDICTION_BYTES - out.items.len;
                const n = utf8Floor(txt.string, rem);
                if (n == 0) break;
                try out.appendSlice(allocator, txt.string[0..n]);
                if (n < txt.string.len) break;
            }
            if (out.items.len == 0) {
                out.deinit(allocator);
                return null;
            }
            return try out.toOwnedSlice(allocator);
        },
        else => return null,
    }
}

pub fn handleChatCompletions(
    allocator: std.mem.Allocator,
    stream: *Conn,
    body: []const u8,
    lm: *LoadedModel,
) !void {
    const tok = lm.tokenizer.?;
    const chat_config = lm.chat_config.?;
    const config = lm.config.?;
    const parsed = (try request_ingress.parseBodyObject(allocator, stream, body, "/v1/chat/completions", false)) orelse return;
    defer parsed.deinit();
    const root = parsed.object;
    if (!try request_ingress.resolveAblation(allocator, stream, root.get("ablation"), config)) return;

    const req = (try request_ingress.checkFields(.chat, allocator, stream, root, "/v1/chat/completions", false)) orelse return;

    // `request_ingress.parseBodyObject` parses once with `.parse_numbers = false`, so `root`
    // already preserves client number spellings for messages and tools.
    const messages_val = root.get("messages") orelse {
        log.warn("POST /v1/chat/completions -> 400 (missing messages)\n", .{});
        try http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "'messages' is a required field", 400);
        return;
    };

    // `messages` present but not an array (e.g. a string) would panic on the
    // `.array` access below. Reject rather than crash.
    if (messages_val != .array) {
        log.warn("POST /v1/chat/completions -> 400 (messages is not an array)\n", .{});
        try http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "'messages' must be an array", 400);
        return;
    }

    var wire = request_media.WireMessages.init(allocator);
    defer wire.deinit();
    try request_media.readOpenAiMessages(&wire, messages_val.array.items, request_media.visionPreprocFromConfig(config));
    chat_mod.orderMessages(config.model_type, wire.messages.items);
    const messages = &wire.messages;
    if (wire.media.refusal()) |fault| {
        log.warn("POST /v1/chat/completions -> 400 ({s})\n", .{fault.text()});
        try http_conn.sendErrorResponse(allocator, stream, fault.status(), fault.errorType(), fault.text(), fault.code());
        return;
    }
    if (messages.items.len == 0) {
        log.warn("POST /v1/chat/completions -> 400 (no valid messages)\n", .{});
        try http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "No valid messages found in request", 400);
        return;
    }

    // Support both max_tokens and max_completion_tokens (OpenAI alias). Absent
    // or <= 0 → the filled budget.
    const requested_max_tokens = req.requestedMaxTokens();
    const max_tokens: u32 = request_policy.resolveRequestMaxTokens(
        requested_max_tokens,
        request_policy.filledMaxTokens(config),
    );
    // Who decided it: the log line names it, and only the client's own number is a cut to report.
    const max_tokens_origin = request_policy.maxTokensOrigin(requested_max_tokens, request_policy.launchMaxTokensDefault(), config.defaultMaxTokens());

    const is_stream = req.flag("stream") orelse false;

    const temperature = request_policy.samplingTemperature(config, req.number("temperature"));
    const top_p = request_policy.samplingTopP(config, req.number("top_p"));
    const top_k = request_policy.samplingTopK(config, req.topK());

    const repeat_penalty = req.repeatPenalty();

    const presence_penalty = req.additivePenalty("presence_penalty");
    const frequency_penalty = req.additivePenalty("frequency_penalty");

    const seed: ?u64 = req.seed();

    // Extract tools JSON from request body for chat template injection
    var tools_json: ?[]const u8 = null;
    var has_tools = request_parse.toolsDeclared(root);
    const tool_choice = tool_calls_mod.parseToolChoice(root.get("tool_choice"));
    if (tool_choice == .none) has_tools = false;
    const tool_choice_instruction: ?[]const u8 = if (has_tools) try tool_choice.instruction(allocator) else null;
    defer if (tool_choice_instruction) |tci| allocator.free(tci);

    // OpenAI parallel_tool_calls: only an explicit false clamps to one call
    // per response (the SDK sets false in strict structured-output mode).
    const allow_parallel_tools = req.flag("parallel_tool_calls") orelse true;

    defer if (tools_json) |t| allocator.free(t);
    if (has_tools) {
        tools_json = try request_parse.chatToolsJson(allocator, root);
    }
    switch (tool_calls_mod.validateToolChoice(allocator, tool_choice, has_tools, tools_json)) {
        .none => {},
        .no_tools_declared => {
            log.warn("POST /v1/chat/completions -> 400 (tool_choice forces a tool with no tools declared)\n", .{});
            try http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", request_arm.TOOL_CHOICE_REQUIRES_TOOLS, 400);
            return;
        },
        .undeclared_name => {
            log.warn("POST /v1/chat/completions -> 400 (tool_choice names an undeclared function)\n", .{});
            try http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", request_arm.TOOL_CHOICE_UNDECLARED, 400);
            return;
        },
    }

    var stop_sequences = std.ArrayList([]const u8).empty;
    defer stop_sequences.deinit(allocator);
    try req.stops(allocator, &stop_sequences);

    // OpenAI Predicted Outputs (`prediction: {type: "content", content: "..." | [{type: "text", text: "..."}]}`).
    // Pure lossless lookup hint: tokenized without special tokens and passed to BurstEdit/lookup index only.
    const prediction_text = try parsePredictionContent(allocator, root.get("prediction"));
    defer if (prediction_text) |pt| allocator.free(pt);
    var prediction_ids: []u32 = &.{};
    defer if (prediction_ids.len > 0) allocator.free(prediction_ids);
    if (prediction_text) |pt| {
        if (pt.len > 0) {
            if (tok.encodeRequest(allocator, pt)) |enc| {
                if (enc.len > 65536) {
                    prediction_ids = allocator.dupe(u32, enc[0..65536]) catch &.{};
                    allocator.free(enc);
                } else {
                    prediction_ids = enc;
                }
            } else |_| {}
        }
    }

    // Always report the pack that actually serves this request (never echo an alias or raw path).
    const model_name_raw = request_policy.servedModelId(lm, config);
    const prev_served_model = stream.served_model;
    stream.served_model = model_name_raw;
    defer stream.served_model = prev_served_model;
    const model_name = try json_text.innerAlloc(allocator, model_name_raw);
    defer allocator.free(model_name);

    // Track allocations from response_format injection so we can free them
    var rf_allocs = std.ArrayList([]const u8).empty;
    defer {
        for (rf_allocs.items) |a| allocator.free(a);
        rf_allocs.deinit(allocator);
    }

    // Parse response_format — inject JSON schema constraint into system message,
    // and capture the schema value for grammar-constrained sampling below.
    var grammar_schema_val: ?std.json.Value = null;
    // Backing storage for the synthetic `{"type":"object"}` schema used for
    // `response_format: {type: "json_object"}`. Lives for the request and is
    // freed at the bottom; the schema parser arena copies what it needs.
    var json_object_schema_holder: ?std.json.Parsed(std.json.Value) = null;
    defer if (json_object_schema_holder) |*p| p.deinit();
    if (root.get("response_format")) |rf| {
        if (rf == .object) {
            const rf_type = if (rf.object.get("type")) |t| (if (t == .string) t.string else "") else "";
            if (std.mem.eql(u8, rf_type, "json_schema")) {
                const js_obj: ?std.json.ObjectMap = if (rf.object.get("json_schema")) |js| (if (js == .object) js.object else null) else null;
                const declared: ?std.json.Value = if (js_obj) |o| o.get("schema") else null;
                if (declared == null or declared.? != .object) {
                    try http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "response_format.json_schema.schema must be a JSON object (use {\"type\":\"json_object\"} for unconstrained JSON)", 400);
                    return;
                }
                if (request_parse.strictSchemaFault(allocator, .{ .obj = js_obj.?, .path = "response_format.json_schema" }, has_tools)) |why| {
                    defer allocator.free(why);
                    log.warn("POST /v1/chat/completions -> 400 (strict schema not enforceable)\n", .{});
                    try http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", why, 400);
                    return;
                }
                // Extract the schema JSON string from the raw body
                var schema_instruction = std.ArrayList(u8).empty;
                defer schema_instruction.deinit(allocator);
                try schema_instruction.appendSlice(allocator, "Respond with valid JSON only. No other text, no markdown, no explanation. ");

                if (rf.object.get("json_schema")) |js| {
                    if (js == .object) {
                        if (js.object.get("schema")) |schema_val| {
                            grammar_schema_val = schema_val;
                            var out: std.Io.Writer.Allocating = .init(allocator);
                            defer out.deinit();
                            var jws: std.json.Stringify = .{ .writer = &out.writer, .options = .{} };
                            schema_val.jsonStringify(&jws) catch {};
                            try schema_instruction.appendSlice(allocator, "Your response MUST conform to this JSON schema:\n");
                            try schema_instruction.appendSlice(allocator, out.written());
                        }
                    }
                }

                const instruction = try allocator.dupe(u8, schema_instruction.items);
                rf_allocs.append(allocator, instruction) catch |err| {
                    allocator.free(instruction);
                    return err;
                };
                if (messages.items.len > 0 and std.mem.eql(u8, messages.items[0].role, "system")) {
                    const combined = try std.fmt.allocPrint(allocator, "{s}\n\n{s}", .{ messages.items[0].content, instruction });
                    rf_allocs.append(allocator, combined) catch |err| {
                        allocator.free(combined);
                        return err;
                    };
                    messages.items[0].content = combined;
                } else {
                    try messages.insert(allocator, 0, .{ .role = "system", .content = instruction, .tool_calls = null, .tool_call_id = null });
                }
            } else if (std.mem.eql(u8, rf_type, "json_object")) {
                const instruction = "Respond with valid JSON only. No other text, no markdown fences (no ``` or ```json), no explanation. Begin your response with `{` or `[`.";
                if (messages.items.len > 0 and std.mem.eql(u8, messages.items[0].role, "system")) {
                    const combined = try std.fmt.allocPrint(allocator, "{s}\n\n{s}", .{ messages.items[0].content, instruction });
                    rf_allocs.append(allocator, combined) catch |err| {
                        allocator.free(combined);
                        return err;
                    };
                    messages.items[0].content = combined;
                } else {
                    try messages.insert(allocator, 0, .{ .role = "system", .content = instruction, .tool_calls = null, .tool_call_id = null });
                }
                // Belt + braces: also constrain decoding with a permissive
                // object schema so the very first token cannot be a leading
                // backtick (Gemma 4 ignores the prompt-side instruction
                // otherwise). `additionalProperties: true` allows any keys
                // and values — `json_object` only constrains JSON-ness, not
                // a specific shape.
                if (json_object_schema_holder == null) {
                    json_object_schema_holder = std.json.parseFromSlice(std.json.Value, allocator, "{\"type\":\"object\",\"additionalProperties\":true}", .{}) catch null;
                }
                if (json_object_schema_holder) |*p| {
                    grammar_schema_val = p.value;
                }
            }
        }
    }

    // Parse stream_options
    const include_usage = req.includeUsage();
    // `return_progress`: prompt processing progress chunks on the stream.
    const return_progress = req.returnProgress();

    // Thinking opt-ins: `reasoning_effort` (top-level, `reasoning.effort`, or
    // `chat_template_kwargs.reasoning_effort`) and enable switches (`enable_thinking`,
    // `thinking`, `reasoning.enabled`, or `chat_template_kwargs.enable_thinking`).
    // Either switch turns thinking on; effort "none"/"off" alone never does.
    // A request naming NEITHER takes the arch default (off for every arch but
    // the ones whose vendor documents thinking-on).
    const effort_snap = effort_mod.snapshot();
    if (request_policy.nonWordEffort(root, .chat)) |v| return request_policy.sendEffortValueRefusal(allocator, stream, lm, v, &effort_snap, false);
    const served_arms = effort_mod.servedArmsIn(&effort_snap, config.model_type);
    const effort_cfg = request_policy.parseReasoningEffort(root, request_policy.effortWordOnly(allocator, lm, tok), if (served_arms) |*a| a.slice() else null) catch {
        const msg = try request_policy.effortRefusalFor(allocator, lm, request_policy.chatReasoningEffortWord(root).?, &effort_snap);
        defer allocator.free(msg);
        try http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", msg, 400);
        return;
    };
    var effort_notice: ?request_policy.EffortNotice = null;
    defer if (effort_notice) |n| n.deinit(allocator);
    defer request_policy.clearEffortNotice(stream);
    if (effort_cfg) |e| effort_notice = try request_policy.holdEffortNotice(allocator, stream, request_policy.effortModelName(lm), e);
    const thinking = request_policy.chatThinking(req, effort_cfg, config, &effort_snap);
    var enable_thinking = thinking.enable;
    if (!try request_policy.checkThinkingSupport(allocator, stream, lm, &effort_snap, enable_thinking, false)) return;
    // Reasoning budget (max tokens in <think> block, -1 = unlimited).
    const reasoning_budget: i32 = thinking.budget;
    const template_effort = thinking.template;

    const kv_quant_override = request_parse.parseKvQuantOverride(root);

    if (!try request_ingress.checkMtpAllowed(allocator, stream, config, lm, req.flag("enable_mtp"), false)) return;
    const spec_flags = request_ingress.resolveSpecFlags(config, lm, req.flag("enable_drafter"), req.flag("enable_mtp"), req.flag("enable_batch_mtp"));

    // Log the request
    const last_msg = messages.items[messages.items.len - 1];
    const preview_len = @min(last_msg.content.len, 80);

    // Compute sizes for debug info
    var system_chars: usize = 0;
    var user_chars: usize = 0;
    var tool_msg_count: usize = 0;
    for (messages.items) |msg| {
        if (std.mem.eql(u8, msg.role, "system")) {
            system_chars += msg.content.len;
        } else if (std.mem.eql(u8, msg.role, "user")) {
            user_chars += msg.content.len;
        } else if (std.mem.eql(u8, msg.role, "tool")) {
            tool_msg_count += 1;
        }
    }
    const tools_len = if (tools_json) |tj| tj.len else 0;

    // Continuation is explicit on chat (`continue_final_message`).
    const continue_final = continueFinalMessageRequested(req, messages.items);
    var tokenize_sw = Stopwatch.init(stream.io);
    const render_config = request_policy.renderConfigFor(chat_config, req.templateKwarg("preserve_thinking"), model_settings.shared().preserve_thinking_flag, config.overrides.preserve_thinking);
    var rendered: request_ingress.RenderedPrompt = .{};
    defer rendered.deinit(allocator);
    request_ingress.renderPromptWithSchema(allocator, stream.io, .{
        .lm = lm,
        .tok = tok,
        .chat_config = chat_config,
        .render_config = &render_config,
        .messages = messages.items,
        .tools_json = tools_json,
        .tool_choice_instruction = tool_choice_instruction,
        .enable_thinking = enable_thinking,
        .effort = template_effort,
        .continue_final = continue_final,
        .has_schema = grammar_schema_val != null,
        .has_tools = has_tools,
        .reasoning_budget = reasoning_budget,
    }, &rendered) catch |err| return generation_stream.sendGenerationError(allocator, stream, err, .openai);
    enable_thinking = rendered.enable_thinking;
    const tokenize_ns = tokenize_sw.read();

    var max_tokens_desc_buf: [request_parse.MAX_TOKENS_DESC_LEN]u8 = undefined;
    const req_id = request_admission.takeRequestId();
    log.info("POST /v1/chat/completions ({d} msgs, max_tokens={s}, temp={d:.2}, top_p={d:.2}, top_k={d}, stream={}, thinking={}, sys={d}b, user={d}b, tools={d}b, tool_msgs={d}) req={d}\n", .{ messages.items.len, request_policy.describeMaxTokens(&max_tokens_desc_buf, max_tokens, max_tokens_origin), temperature, top_p, top_k, is_stream, enable_thinking, system_chars, user_chars, tools_len, tool_msg_count, req_id });
    log.info("  > \"{s}{s}\"\n", .{ last_msg.content[0..preview_len], if (last_msg.content.len > 80) "..." else "" });
    if (spec_flags.enable_drafter) {
        log.info("  drafter=enabled (block_size={d}) req={d}\n", .{ lm.drafter_block_size, req_id });
    }

    const cache_key = request_parse.requestCacheKey(root);
    var armed: request_ingress.ArmedRequest = .{};
    defer armed.deinit(allocator);
    if (!try request_ingress.admitAndArm(allocator, stream, .{
        .route = "/v1/chat/completions",
        .lm = lm,
        .tok = tok,
        .config = config,
        .chat_config = chat_config,
        .messages = messages.items,
        .prompt_ids = &rendered.ids,
        .max_tokens = max_tokens,
        .client_max_tokens = max_tokens_origin == .client,
        .sampling = .{
            .temperature = temperature,
            .top_p = top_p,
            .top_k = top_k,
            .min_p = request_policy.samplingMinP(config, req.number("min_p")),
            .repeat_penalty = repeat_penalty,
            .presence_penalty = presence_penalty,
            .frequency_penalty = frequency_penalty,
            .seed = seed,
        },
        .eos_slice = if (req.flag("ignore_eos") orelse false) &.{} else config.eosTokenSlice(),
        .kv_quant_override = kv_quant_override,
        .enable_drafter = spec_flags.enable_drafter,
        .enable_mtp = spec_flags.enable_mtp,
        .req_id = req_id,
        .grammar_schema = grammar_schema_val,
        .schema_proto = rendered.schemaProtoPtr(),
        .has_tools = has_tools,
        .tools_json = tools_json,
        .tool_choice = tool_choice,
        .enable_thinking = enable_thinking,
        .reasoning_budget = reasoning_budget,
        .continue_final = continue_final,
        .thought_resume = .{
            .render_config = &render_config,
            .tool_choice_instruction = tool_choice_instruction,
            .effort = template_effort,
            .stops = stop_sequences.items,
            .allow_parallel = allow_parallel_tools,
        },
    }, &armed)) return;

    const job: stream_pump.StreamJobParams = .{
        .lm = lm,
        .tok = tok,
        .prompt_ids = rendered.ids,
        .max_tokens = armed.effective_max_tokens,
        .sampling = armed.sampling,
        .eos_token_ids = armed.eosIds(),
        .stop_sequences = stop_sequences.items,
        .model_name = model_name,
        .has_tools = has_tools,
        .tools_json = tools_json,
        .allow_parallel_tools = allow_parallel_tools,
        .enable_thinking = enable_thinking,
        .reasoning_budget = armed.surface_budget,
        .enable_drafter = spec_flags.enable_drafter,
        .enable_mtp = armed.enable_mtp,
        .allow_batch_mtp = spec_flags.allow_batch_mtp,
        .deferred_media = armed.takeMediaForSlot(),
        .media_chain = armed.media.chain,
        .cache_key = cache_key,
        .kv_quant_override = kv_quant_override,
        .tokenize_ns = tokenize_ns,
        .thought = armed.thoughtPtr(),
        .request_id = req_id,
        .return_progress = return_progress,
        .prediction_ids = prediction_ids,
    };
    if (is_stream) {
        handleStreamingGeneration(allocator, stream, job, include_usage) catch |err| {
            log.err("  -> streaming error: {}\n", .{err});
            // One mapping with the non-streaming arm: an HTTP status before the SSE head, an SSE `error` event after.
            generation_stream.sendGenerationError(allocator, stream, err, .openai) catch {};
        };
    } else {
        handleNonStreamingGeneration(allocator, stream, job) catch |err| {
            log.err("  -> {s}\n", .{@errorName(err)});
            generation_stream.sendGenerationError(allocator, stream, err, .openai) catch {};
        };
    }
}

pub fn handleNonStreamingGeneration(
    allocator: std.mem.Allocator,
    stream: *Conn,
    job: stream_pump.StreamJobParams,
) !void {
    var timer = Stopwatch.init(stream.io);
    // Propagates to `handleChatCompletions`' one error arm, shared with the streaming twin.
    const result = try stream_pump.runNonStreaming(allocator, stream, job, .{ .stops = job.stop_sequences });
    defer result.deinit(allocator);

    if (std.mem.eql(u8, result.finish_reason, "client_disconnect")) {
        log.info("  <- {d}+{d} tokens [client_disconnect] req={d}\n", .{ result.prompt_tokens, result.completion_tokens, job.request_id });
        return;
    }

    const opens_think = request_arm.promptOpensThink(allocator, job.tok, job.prompt_ids);
    const reading = generation_stream.replyReading(job.tok, job.sampling);
    const settled = try reply_mod.settle(allocator, generation_stream.generatedOf(&result), .{
        .reading = reading,
        .stops = job.stop_sequences,
        .normalize = !decode_constraints.payloadRouted(job.sampling.constraint),
        .has_tools = job.has_tools,
        .tools_json = job.tools_json,
        .allow_parallel = job.allow_parallel_tools,
        .dialect = if (job.has_tools) try chat_mod.callDialect(allocator, job.lm.chat_config.?) else null,
        .opens_think = opens_think,
    });
    defer settled.deinit(allocator);
    const final_text = settled.text;

    var budget_truncated_reasoning: ?[]const u8 = null;
    var budget_reasoning_allocated = false;
    defer if (budget_reasoning_allocated) allocator.free(budget_truncated_reasoning.?);

    if (!decode_constraints.payloadRouted(job.sampling.constraint) and job.reasoning_budget >= 0) {
        const think_split = think_tags.splitThinkBlock(reading, final_text, true, opens_think);
        if (think_split.reasoning_content) |reasoning| {
            const capped = try think_tags.reasoningWithinBudget(allocator, job.tok, reasoning, job.reasoning_budget);
            if (capped.truncated) {
                budget_truncated_reasoning = capped.text;
                budget_reasoning_allocated = capped.owned;
                log.info("  reasoning budget truncated ({d}/{d} tokens)\n", .{ @as(usize, @intCast(job.reasoning_budget)), capped.total_tokens });
            } else if (capped.owned) {
                allocator.free(capped.text);
            }
        }
    }

    const elapsed_ms = timer.read() / std.time.ns_per_ms;
    var perf_buf: [160]u8 = undefined;
    const perf = generation_stream.formatPerfBracket(&perf_buf, result.prompt_tokens, result.cached_tokens, result.completion_tokens, result.prefill_ns, result.decode_ns);

    const tool_reply_opt: ?reply_mod.ToolReply = if (job.has_tools and reply_mod.shouldParseToolCalls(result.finish_details)) blk: {
        log.debug("  checked {d} bytes of generated text for tool calls\n", .{final_text.len});
        break :blk settled.reply;
    } else null;

    var routed: ?rp_mod.Delivery = null;
    defer if (routed) |*d| d.deinit(allocator);
    const think_split = if (tool_reply_opt != null)
        think_tags.splitThinkBlock(reading, final_text, true, opens_think)
    else
        try request_arm.splitConstrainedResponse(reading, allocator, &routed, job.sampling.constraint, final_text, result.constraint_payload_byte, false, opens_think);

    const finish_reason = if (tool_reply_opt != null) reply_mod.toolCallFinishReason(settled.finish_reason) else settled.finish_reason;
    if (tool_reply_opt) |tr| {
        log.info("  <- {d}+{d} tokens ({d}ms) [{s}] [tool_calls: {d}] req={d}\n", .{
            result.prompt_tokens, result.completion_tokens, elapsed_ms, perf, tr.calls.len, job.request_id,
        });
    } else {
        log.info("  <- {d}+{d} tokens ({d}ms) [{s}] [{s}] req={d}\n", .{
            result.prompt_tokens, result.completion_tokens, elapsed_ms, perf, finish_reason, job.request_id,
        });
    }

    const reasoning_text = generation_stream.deliveredReasoning(budget_truncated_reasoning, think_split.reasoning_content);
    const usage_details_json = try generation_stream.formatReasoningDetails(allocator, job.tok, reading, opens_think, result.token_ids, reasoning_text orelse "");
    defer allocator.free(usage_details_json);
    const usage_obj = try generation_stream.formatChatUsage(allocator, result.prompt_tokens, result.completion_tokens, result.cached_tokens, usage_details_json);
    defer allocator.free(usage_obj);
    const timings_obj = try generation_stream.formatTimingsObject(allocator, result.prompt_tokens, result.cached_tokens, result.completion_tokens, result.prefill_ns, result.decode_ns, job.tokenize_ns);
    defer allocator.free(timings_obj);
    const finish_details = try reply_mod.detailsField(allocator, "finish_details", settled.declined, request_arm.finishDetailsField(finish_reason, result.finish_details));
    defer allocator.free(finish_details);

    var out: std.Io.Writer.Allocating = .init(allocator);
    defer out.deinit();
    const response = try json_text.writeAllocating(&out, .{
        stream.io,
        allocator,
        job.model_name,
        tool_reply_opt,
        think_split.content,
        reasoning_text,
        finish_reason,
        finish_details,
        usage_obj,
        timings_obj,
    }, struct {
        fn build(
            jw: *JsonWriter,
            io: std.Io,
            alloc: std.mem.Allocator,
            model_name: []const u8,
            tool_reply: ?reply_mod.ToolReply,
            content: []const u8,
            reasoning: ?[]const u8,
            fin_reason: []const u8,
            fin_details: []const u8,
            usage: []const u8,
            timings: []const u8,
        ) (std.Io.Writer.Error || std.mem.Allocator.Error)!void {
            try jw.beginObject();
            try jw.fieldPrintStr("id", "chatcmpl-{d}", .{nextCompletionId(&server_state.shared().completion_id_counter, nowMs(io))});
            try jw.fieldStr("object", "chat.completion");
            try jw.fieldInt("created", nowSecs(io));
            try jw.fieldInnerEscaped("model", model_name);
            try jw.fieldStr("system_fingerprint", "sushi");
            try jw.beginArrayField("choices");
            try jw.beginObject();
            try jw.fieldInt("index", @as(u32, 0));
            try jw.beginObjectField("message");
            try jw.fieldStr("role", "assistant");
            if (tool_reply) |tr| {
                if (tr.preamble.len > 0) try jw.fieldGenerated("content", alloc, tr.preamble) else try jw.fieldNull("content");
                if (reasoning) |r| try jw.fieldGenerated("reasoning_content", alloc, r);
                try jw.beginArrayField("tool_calls");
                for (tr.calls) |tc| {
                    const tc_id = try io_util.callId(io, alloc, "call");
                    defer alloc.free(tc_id);
                    try jw.beginObject();
                    try jw.fieldStr("id", tc_id);
                    try jw.fieldStr("type", "function");
                    try jw.beginObjectField("function");
                    try jw.fieldGenerated("name", alloc, tc.name);
                    try jw.fieldGenerated("arguments", alloc, tc.arguments);
                    try jw.endObject();
                    try jw.endObject();
                }
                try jw.endArray();
            } else {
                try jw.fieldGenerated("content", alloc, content);
                if (reasoning) |r| try jw.fieldGenerated("reasoning_content", alloc, r);
            }
            try jw.endObject(); // message
            try jw.fieldNull("logprobs");
            try jw.fieldStr("finish_reason", fin_reason);
            try jw.rawTail(fin_details);
            try jw.endObject(); // choice 0
            try jw.endArray(); // choices
            try jw.fieldRaw("usage", usage);
            if (timings.len > 0) try jw.fieldRaw("timings", timings);
            try jw.endObject();
        }
    }.build);

    try http_conn.sendResponse(stream, "200 OK", "application/json", response);
}

pub fn handleStreamingGeneration(
    allocator: std.mem.Allocator,
    stream: *Conn,
    job: stream_pump.StreamJobParams,
    include_usage: bool,
) !void {
    const chat_id = nextCompletionId(&server_state.shared().completion_id_counter, nowMs(stream.io));
    var rs_opt: ?reply_stream.ReplyStream = null;
    defer if (rs_opt) |*rs| rs.deinit(allocator);

    const ChatSink = struct {
        allocator: std.mem.Allocator,
        stream: *Conn,
        chat_id: i64,
        model_name: []const u8,
        return_progress: bool,
        rs_opt: *?reply_stream.ReplyStream,
        progress: stream_pump.ProgressTracker,

        pub fn emitProgress(self: *@This(), total: u64, cache: u64, processed: u64, time_ms: u64) !void {
            try sendSSEProgressChunk(self.allocator, self.stream, self.chat_id, self.model_name, total, cache, processed, time_ms);
        }

        pub fn onOpen(self: *@This()) !void {
            try http_conn.sendSseHeaders(self.stream, "chat.completions", http.SSE_ALLOW_HEADERS_DEFAULT);
            try sendSSEChunk(self.allocator, self.stream, self.chat_id, self.model_name, .{ .role = "assistant", .content = "" }, null, null, null);
            if (self.return_progress) try self.progress.emitInitial(self.stream.io, self);
        }

        pub fn emitEvents(self: *@This(), evs: []const reply_stream.Event) !void {
            const rs = &self.rs_opt.*.?;
            for (evs) |ev| switch (ev) {
                .reasoning_delta => |d| try sendSSEChunk(self.allocator, self.stream, self.chat_id, self.model_name, .{ .role = null, .content = null, .reasoning_content = d }, null, null, null),
                .content_delta => |d| try sendSSEChunk(self.allocator, self.stream, self.chat_id, self.model_name, .{ .role = null, .content = d }, null, null, null),
                .tool_beat => |tb| {
                    const delta = try tool_progress.chatBeat(self.allocator, rs.toolStreamConst(), tb.beat);
                    defer self.allocator.free(delta);
                    try sendSSEChunk(self.allocator, self.stream, self.chat_id, self.model_name, .{ .role = null, .content = null, .tool_calls_json = delta }, null, null, null);
                },
                .reasoning_close => {},
                .budget_exhausted => log.info("  reasoning budget exhausted ({d})\n", .{rs.cfg().surface_budget}),
            };
        }

        pub fn onIdleProgress(self: *@This(), slot: *const scheduler_mod.Slot) !bool {
            return self.progress.onIdle(self.stream.io, slot, self);
        }

        pub fn onTokenProgress(self: *@This(), slot: *const scheduler_mod.Slot) !void {
            return self.progress.onFirstToken(self.stream.io, slot, self);
        }
    };

    var sink = ChatSink{
        .allocator = allocator,
        .stream = stream,
        .chat_id = chat_id,
        .model_name = job.model_name,
        .return_progress = job.return_progress,
        .rs_opt = &rs_opt,
        .progress = stream_pump.ProgressTracker.init(job.prompt_ids.len),
    };

    var pr = try reply_pump.runSurfaceStream(allocator, stream, job, .{
        .keepalive_style = .sse_comment,
        .capture_token_ids = include_usage,
        .capture_delivered_reasoning = include_usage,
    }, &rs_opt, &sink);
    defer pr.deinit(allocator);
    const rs = &rs_opt.?;

    var finish_reason = pr.finish_reason;
    var declined_field: []const u8 = "";
    defer allocator.free(declined_field);

    if (job.has_tools and !pr.client_gone) {
        var gs = try rs.settleGated(allocator, job.tok, pr.stop_matched, finish_reason, pr.finish_details);
        defer gs.deinit(allocator);
        try sink.emitEvents(gs.events);
        finish_reason = gs.finish_reason;
        const declined = if (gs.settled) |s| s.declined else null;
        declined_field = try reply_mod.detailsField(allocator, "finish_details", declined, "");
        if (gs.settled) |s| if (s.reply) |tool_reply| {
            for (tool_reply.calls, 0..) |tc, i| {
                const first_delta = try tool_progress.chatEnd(allocator, stream.io, rs.toolStreamConst(), i, tc);
                defer allocator.free(first_delta);
                try sendSSEChunk(allocator, stream, chat_id, job.model_name, .{ .role = null, .content = null, .tool_calls_json = first_delta }, null, null, null);
            }
        };
        try endCutCall(allocator, stream, chat_id, job.model_name, rs.toolStreamConst());
    }

    const total_prompt = pr.prompt_tokens;
    if (!pr.client_gone) {
        try sendSSEChunk(allocator, stream, chat_id, job.model_name, .{ .role = null, .content = null }, .{ .reason = finish_reason, .details = pr.finish_details, .declined_field = if (declined_field.len > 0) declined_field else null }, null, null);

        if (include_usage) {
            const details = try generation_stream.formatReasoningDetails(allocator, job.tok, rs.cfg().reading, rs.cfg().prompt_opened_think, pr.generated_ids.items, rs.deliveredReasoning());
            defer allocator.free(details);
            const usage_json = try generation_stream.formatChatUsage(allocator, total_prompt, pr.completion_tokens, pr.cached_tokens, details);
            defer allocator.free(usage_json);
            const timings_obj = try generation_stream.formatTimingsObject(allocator, total_prompt, pr.cached_tokens, pr.completion_tokens, pr.prefill_ns, pr.decode_ns, job.tokenize_ns);
            defer allocator.free(timings_obj);
            const timings_opt: ?[]const u8 = if (timings_obj.len > 0) timings_obj else null;
            try sendSSEUsageChunk(allocator, stream, chat_id, job.model_name, usage_json, timings_opt);
        }

        http.logHttpSseData("[DONE]");
        try stream.writeAll("data: [DONE]\n\n");
    }

    var perf_buf: [160]u8 = undefined;
    const perf = generation_stream.formatPerfBracket(&perf_buf, pr.prompt_tokens, pr.cached_tokens, pr.completion_tokens, pr.prefill_ns, pr.decode_ns);
    log.info("  <- {d}+{d} tokens streamed [{s}] [{s}] req={d}\n", .{
        total_prompt, pr.completion_tokens, perf, finish_reason, job.request_id,
    });
}

const DeltaFields = struct {
    role: ?[]const u8,
    content: ?[]const u8,
    reasoning_content: ?[]const u8 = null,
    tool_calls_json: ?[]const u8 = null,
};

/// How a stream ended: the wire `finish_reason` plus, when the
/// degenerate-tail guard cut it, the sibling cause (`finishDetailsField`).
const Finish = struct {
    reason: []const u8,
    details: ?[]const u8 = null,
    /// The `finish_details` field naming a call the reply declined (`reply.detailsField`); it outranks `details`.
    declined_field: ?[]const u8 = null,
};

fn writeSseData(stream: *Conn, payload: []const u8) !void {
    http.logHttpSseData(payload);
    try stream.writeAllNoFlush("data: ");
    try stream.writeAllNoFlush(payload);
    try stream.writeAllNoFlush("\n\n");
    try stream.flush();
}

fn beginChatChunkHead(jw: *JsonWriter, chat_id: i64, created: i64, model_name: []const u8) std.Io.Writer.Error!void {
    try jw.beginObject();
    try jw.fieldPrintStr("id", "chatcmpl-{d}", .{chat_id});
    try jw.fieldStr("object", "chat.completion.chunk");
    try jw.fieldInt("created", created);
    try jw.fieldInnerEscaped("model", model_name);
    try jw.fieldStr("system_fingerprint", "sushi");
}

fn writeSSEChunk(
    w: *std.Io.Writer,
    scratch: std.mem.Allocator,
    chat_id: i64,
    created: i64,
    model_name: []const u8,
    delta: DeltaFields,
    finish: ?Finish,
    usage_json: ?[]const u8,
    timings_json: ?[]const u8,
) (std.Io.Writer.Error || std.mem.Allocator.Error)!void {
    var jw = JsonWriter.init(w);
    try beginChatChunkHead(&jw, chat_id, created, model_name);
    try jw.beginArrayField("choices");
    try jw.beginObject();
    try jw.fieldInt("index", @as(u32, 0));
    try jw.beginObjectField("delta");
    if (delta.role) |role| try jw.fieldStr("role", role);
    if (delta.content) |content| try jw.fieldGenerated("content", scratch, content);
    if (delta.reasoning_content) |reasoning| try jw.fieldGenerated("reasoning_content", scratch, reasoning);
    if (delta.tool_calls_json) |tc_json| try jw.fieldRaw("tool_calls", tc_json);
    try jw.endObject(); // delta

    if (finish) |f| {
        const fd_str = f.declined_field orelse request_arm.finishDetailsField(f.reason, f.details);
        if (f.reason.len + 2 <= 64) {
            try jw.fieldStr("finish_reason", f.reason);
        } else {
            try jw.fieldNull("finish_reason");
        }
        try jw.rawTail(fd_str);
    } else {
        try jw.fieldNull("finish_reason");
    }
    try jw.endObject(); // choice 0
    try jw.endArray(); // choices
    try jw.fieldRaw("usage", usage_json orelse "null");
    if (timings_json) |t| try jw.fieldRaw("timings", t);
    try jw.endObject();
}

fn sendSSEChunk(
    allocator: std.mem.Allocator,
    stream: *Conn,
    chat_id: i64,
    model_name: []const u8,
    delta: DeltaFields,
    finish: ?Finish,
    usage_json: ?[]const u8,
    timings_json: ?[]const u8,
) !void {
    var stack_buf: [4096]u8 = undefined;
    var bfa: std.heap.BufferFirstAllocator = .init(&stack_buf, allocator);
    var out: std.Io.Writer.Allocating = try .initCapacity(bfa.allocator(), stack_buf.len);
    defer out.deinit();

    writeSSEChunk(&out.writer, allocator, chat_id, nowSecs(stream.io), model_name, delta, finish, usage_json, timings_json) catch |err| switch (err) {
        error.WriteFailed => return error.OutOfMemory,
        error.OutOfMemory => return error.OutOfMemory,
    };

    const chunk = out.written();
    const shipped_opt: ?[]u8 = if (finish != null and stream.effort_notice_json != null)
        try request_policy.withEffortNoticeJson(allocator, chunk, stream.effort_notice_json)
    else
        null;
    defer if (shipped_opt) |s| allocator.free(s);
    try writeSseData(stream, shipped_opt orelse chunk);
}

fn sendSSEProgressChunk(
    allocator: std.mem.Allocator,
    stream: *Conn,
    chat_id: i64,
    model_name: []const u8,
    total: u64,
    cache: u64,
    processed: u64,
    time_ms: u64,
) !void {
    var stack_buf: [1024]u8 = undefined;
    var bfa: std.heap.BufferFirstAllocator = .init(&stack_buf, allocator);
    var out: std.Io.Writer.Allocating = try .initCapacity(bfa.allocator(), stack_buf.len);
    defer out.deinit();

    (struct {
        fn write(w: *std.Io.Writer, id: i64, created: i64, model: []const u8, tot: u64, ca: u64, proc: u64, ms: u64) std.Io.Writer.Error!void {
            var jw = JsonWriter.init(w);
            try beginChatChunkHead(&jw, id, created, model);
            try jw.fieldRaw("choices", "[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":null},\"finish_reason\":null}]");
            try jw.fieldNull("usage");
            try jw.beginObjectField("prompt_progress");
            try jw.fieldInt("total", tot);
            try jw.fieldInt("cache", ca);
            try jw.fieldInt("processed", proc);
            try jw.fieldInt("time_ms", ms);
            try jw.endObject();
            try jw.endObject();
        }
    }).write(&out.writer, chat_id, nowSecs(stream.io), model_name, total, cache, processed, time_ms) catch return error.OutOfMemory;
    try writeSseData(stream, out.written());
}

/// The `stream_options.include_usage` chunk: OpenAI's shape is an EMPTY
/// `choices` array beside the usage object — no delta, no finish_reason.
fn sendSSEUsageChunk(
    allocator: std.mem.Allocator,
    stream: *Conn,
    chat_id: i64,
    model_name: []const u8,
    usage_json: []const u8,
    timings_json: ?[]const u8,
) !void {
    var stack_buf: [2048]u8 = undefined;
    var bfa: std.heap.BufferFirstAllocator = .init(&stack_buf, allocator);
    var out: std.Io.Writer.Allocating = try .initCapacity(bfa.allocator(), stack_buf.len);
    defer out.deinit();

    (struct {
        fn write(w: *std.Io.Writer, id: i64, created: i64, model: []const u8, usage: []const u8, timings: ?[]const u8) std.Io.Writer.Error!void {
            var jw = JsonWriter.init(w);
            try beginChatChunkHead(&jw, id, created, model);
            try jw.fieldRaw("choices", "[]");
            try jw.fieldRaw("usage", usage);
            if (timings) |t| try jw.fieldRaw("timings", t);
            try jw.endObject();
        }
    }).write(&out.writer, chat_id, nowSecs(stream.io), model_name, usage_json, timings_json) catch return error.OutOfMemory;

    const chunk = out.written();
    const shipped_opt: ?[]u8 = if (stream.effort_notice_json != null)
        try request_policy.withEffortNoticeJson(allocator, chunk, stream.effort_notice_json)
    else
        null;
    defer if (shipped_opt) |s| allocator.free(s);
    try writeSseData(stream, shipped_opt orelse chunk);
}

/// The keepalive of a stream that is buffering tool markup: while a call is being written, a data chunk that adds no
/// bytes to it (`tool_progress`), so a client that counts events, not comments, sees the stream move.
fn beatToolCall(
    allocator: std.mem.Allocator,
    stream: *Conn,
    chat_id: i64,
    model_name: []const u8,
    progress: *tool_progress.Progress,
    buffered: []const u8,
    origin: reply_mod.Origin,
    tools_json: ?[]const u8,
) !void {
    // A WebSocket has liveness of its own, and its frames are not a stream a client times.
    if (stream.ws_mode == null) {
        if (try progress.beat(allocator, stream.io, buffered, origin, tools_json, .{})) |beat| {
            const delta = try tool_progress.chatBeat(allocator, progress, beat);
            defer allocator.free(delta);
            return sendSSEChunk(allocator, stream, chat_id, model_name, .{ .role = null, .content = null, .tool_calls_json = delta }, null, null, null);
        }
    }
    try generation_stream.beatStreamKeepalive(stream, .sse_comment);
}

/// A call sent to the client that the reply does not hold (the generation ended inside it) stays as it was sent,
/// `arguments` empty; the finish is never `tool_calls` and names the cut.
fn endCutCall(allocator: std.mem.Allocator, stream: *Conn, chat_id: i64, model_name: []const u8, progress: *const tool_progress.Progress) !void {
    const open = progress.cut() orelse return;
    log.info("  [tool-stream] the call \"{s}\" sent to the client was left unfinished; it ends under a finish that is not tool_calls\n", .{open.name});
    if (progress.cutEnding()) |ending| try sendSSEChunk(allocator, stream, chat_id, model_name, .{ .role = null, .content = null, .tool_calls_json = ending }, null, null, null);
}

// ── Tests ────────────────────────────────────────────────────────────────────

fn readPairToEnd(a: std.mem.Allocator, fd: std.posix.fd_t) ![]u8 {
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(a);
    var tmp: [2048]u8 = undefined;
    while (true) {
        const n = std.c.read(fd, &tmp, tmp.len);
        if (n <= 0) break;
        try out.appendSlice(a, tmp[0..@intCast(n)]);
    }
    return out.toOwnedSlice(a);
}

test "return_progress keeps cache <= processed <= total and stays monotonic when respelling lengthens full_prompt" {
    const a = std.testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    var tok = try tokenizer_mod.byteTokenizerForTests(a, arena_state.allocator(), &.{"<|im_end|>"});
    defer tokenizer_mod.deinitTestTokenizer(&tok);
    const eos_id = tok.specialTokenId("<|im_end|>").?;

    var cfg = model_mod.ModelConfig{ .num_hidden_layers = 0 };
    var lm: LoadedModel = undefined;
    lm.id = "";
    lm.path = "";
    lm.config = &cfg;
    lm.handle = null;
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
    const prev_sch = server_state.shared().global_scheduler;
    server_state.shared().global_scheduler = &sch;
    defer server_state.shared().global_scheduler = prev_sch;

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
            // Simulate respelling lengthening 10 -> 15 tokens, then restoring 14 cached tokens.
            slot.prefill_progress.total.store(15, .release);
            slot.prefill_progress.cache.store(14, .release);
            slot.prefill_progress.processed.store(14, .release);
            slot.prefill_progress.elapsed_ms.store(5, .monotonic);
            slot.notePrefillProgress();
            // Give the stream loop a brief moment to emit the mid-prefill progress chunk before token 0.
            var ts = std.c.timespec{ .sec = 0, .nsec = 30 * std.time.ns_per_ms };
            _ = std.c.nanosleep(&ts, null);
            slot.prompt_tokens = 15;
            slot.cached_tokens = 14;
            slot.completion_tokens = 1;
            slot.pushToken('o');
            slot.pushToken(self.eos);
            slot.markFinished("stop");
        }
    };

    var sv: [2]std.posix.fd_t = undefined;
    try std.testing.expect(std.c.socketpair(1, 1, 0, &sv) == 0);
    defer _ = std.c.close(sv[1]);
    var conn: Conn = undefined;
    Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, std.testing.io);

    var driver = Driver{ .sch = &sch, .eos = eos_id };
    const t = try std.Thread.spawn(.{}, Driver.run, .{&driver});
    const prompt: [10]u32 = @splat('a');
    const eos = [_]u32{eos_id};
    handleStreamingGeneration(a, &conn, .{
        .lm = &lm,
        .tok = &tok,
        .prompt_ids = &prompt,
        .max_tokens = 8,
        .sampling = .{},
        .eos_token_ids = &eos,
        .model_name = "m",
        .allow_parallel_tools = false,
        .return_progress = true,
        .request_id = 7,
    }, false) catch |e| {
        t.join();
        _ = std.c.close(sv[0]);
        return e;
    };
    _ = std.c.close(sv[0]);
    t.join();

    var wire_buf = std.ArrayList(u8).empty;
    defer wire_buf.deinit(a);
    var tmp: [1024]u8 = undefined;
    while (true) {
        const n = std.c.read(sv[1], &tmp, tmp.len);
        if (n <= 0) break;
        try wire_buf.appendSlice(a, tmp[0..@intCast(n)]);
    }

    var prev_processed: i64 = -1;
    var last_total: i64 = 0;
    var last_processed: i64 = 0;
    var last_cache: i64 = 0;
    var progress_chunks: usize = 0;
    var lines = std.mem.splitScalar(u8, wire_buf.items, '\n');
    while (lines.next()) |line| {
        if (!std.mem.startsWith(u8, line, "data: {")) continue;
        const parsed = try std.json.parseFromSlice(std.json.Value, a, line["data: ".len..], .{});
        defer parsed.deinit();
        const pp_val = parsed.value.object.get("prompt_progress") orelse continue;
        const pp = pp_val.object;
        const total = pp.get("total").?.integer;
        const cache = pp.get("cache").?.integer;
        const processed = pp.get("processed").?.integer;
        try std.testing.expect(cache <= processed);
        try std.testing.expect(processed <= total);
        try std.testing.expect(processed >= prev_processed);
        prev_processed = processed;
        last_total = total;
        last_processed = processed;
        last_cache = cache;
        progress_chunks += 1;
    }
    try std.testing.expect(progress_chunks >= 2);
    try std.testing.expectEqual(@as(i64, 15), last_total);
    try std.testing.expectEqual(@as(i64, 15), last_processed);
    try std.testing.expectEqual(@as(i64, 14), last_cache);
}

test "a stream's final chunk names the call its reply declined, ahead of a thought's note" {
    const a = std.testing.allocator;
    const named: reply_mod.Declined = .{ .name = try a.dupe(u8, "read_file") };
    defer named.deinit(a);
    const field = try reply_mod.detailsField(a, "finish_details", named, "");
    defer a.free(field);
    const Case = struct { finish: Finish, want: []const u8 };
    const cases = [_]Case{
        .{ .finish = .{ .reason = "stop" }, .want = "\"finish_reason\":\"stop\"}" },
        .{ .finish = .{ .reason = "stop", .details = reply_mod.thought_continued }, .want = "\"finish_details\":{\"type\":\"continued_after_thought\"" },
        .{ .finish = .{ .reason = "length", .declined_field = field }, .want = "\"finish_reason\":\"length\",\"finish_details\":{\"type\":\"tool_call_cut\",\"name\":\"read_file\"}" },
        .{ .finish = .{ .reason = "stop", .details = reply_mod.thought_continued, .declined_field = field }, .want = "\"finish_reason\":\"stop\",\"finish_details\":{\"type\":\"tool_call_cut\",\"name\":\"read_file\"}" },
    };
    for (cases) |c| {
        var sv: [2]std.posix.fd_t = undefined;
        try std.testing.expect(std.c.socketpair(1, 1, 0, &sv) == 0);
        defer _ = std.c.close(sv[1]);
        var conn: Conn = undefined;
        Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, std.testing.io);
        try sendSSEChunk(a, &conn, 1, "m", .{ .role = null, .content = null }, c.finish, null, null);
        _ = std.posix.system.shutdown(sv[1], std.posix.SHUT.WR);
        conn.close();
        var buf: [4096]u8 = undefined;
        var got: usize = 0;
        while (got < buf.len) {
            const n = std.c.recv(sv[1], buf[got..].ptr, buf.len - got, 0);
            if (n <= 0) break;
            got += @intCast(n);
        }
        errdefer std.debug.print("chunk: {s}\n", .{buf[0..got]});
        try std.testing.expect(std.mem.indexOf(u8, buf[0..got], c.want) != null);
    }
}

/// A tool whose call the cells below stream.
const stream_cell_tools =
    \\[{"type":"function","function":{"name":"write_file","description":"Write a file","parameters":{"type":"object","properties":{"path":{"type":"string"},"content":{"type":"string"}},"required":["path","content"]}}}]
;

test "tool stream: a chat call that buffers for 23 s sends a data event within every beat interval, never only a comment, in every dialect" {
    for (tool_progress.write_file_heads) |head| {
        errdefer std.debug.print("head: {f}\n", .{std.zig.fmtString(head)});
        try chatCallBuffers(head);
    }
}

fn chatCallBuffers(call_head: []const u8) !void {
    const a = std.testing.allocator;
    var wire: http_conn.TestWire = undefined;
    try wire.init();
    defer wire.deinit();
    var progress: tool_progress.Progress = .{};
    defer progress.deinit(a);
    var buffered = std.ArrayList(u8).empty;
    defer buffered.deinit(a);
    var since: i64 = 0;
    var worst: i64 = 0;
    const head = try std.mem.concat(a, u8, &.{ "Writing it.\n", call_head });
    defer a.free(head);
    for (0..230) |i| {
        wire.advance(100);
        since += 100;
        try buffered.appendSlice(a, if (i == 0) head else "- item: pending review\n");
        if (!wire.conn.keepaliveDue()) continue;
        worst = @max(worst, since);
        since = 0;
        try beatToolCall(a, &wire.conn, 7, "m", &progress, buffered.items, .{ .reading = .text, .dialect = null }, stream_cell_tools);
    }
    var buf: [8192]u8 = undefined;
    const raw = wire.read(&buf);
    try std.testing.expect(worst <= Conn.STREAM_KEEPALIVE_MS);
    try std.testing.expect(std.mem.indexOf(u8, raw, ": keepalive") == null);
    try std.testing.expectEqual(@as(usize, 4), std.mem.count(u8, raw, "data: "));
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, raw, "\"name\":\"write_file\""));
    try std.testing.expectEqual(@as(usize, 4), std.mem.count(u8, raw, "\"arguments\":\"\""));
}

test "chat SSE characterization: reasoning, content, usage, and tool_calls wire framing" {
    const a = std.testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    var tok = try tokenizer_mod.byteTokenizerForTests(a, arena_state.allocator(), &.{ "<|im_end|>", "<think>", "</think>", "<tool_call>", "</tool_call>" });
    defer tokenizer_mod.deinitTestTokenizer(&tok);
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
    lm.chat_config = &chat_cfg;
    lm.handle = null;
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
    const prev_sch = server_state.shared().global_scheduler;
    server_state.shared().global_scheduler = &sch;
    defer server_state.shared().global_scheduler = prev_sch;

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
            slot.cached_tokens = 4;
            slot.completion_tokens = @intCast(self.tokens.len);
            slot.prefill_ns = 1_000_000;
            slot.decode_ns = 2_000_000;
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

    // Subcase A: thought + content + include_usage + [DONE].
    {
        const seq = [_]u32{ open_id, 'p', 'l', 'a', 'n', close_id, '\n', 'h', 'i' };
        var sv: [2]std.posix.fd_t = undefined;
        try std.testing.expect(std.c.socketpair(1, 1, 0, &sv) == 0);
        defer _ = std.c.close(sv[1]);
        var conn: Conn = undefined;
        Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, std.testing.io);
        var driver = Driver{ .sch = &sch, .tokens = &seq };
        const th = try std.Thread.spawn(.{}, Driver.run, .{&driver});
        handleStreamingGeneration(a, &conn, .{ .lm = &lm, .tok = &tok, .prompt_ids = &prompt, .max_tokens = 32, .sampling = .{}, .eos_token_ids = &eos, .model_name = "m", .enable_thinking = true, .request_id = 101 }, true) catch |err| {
            driver.shutdown();
            _ = std.c.close(sv[0]);
            th.join();
            return err;
        };
        driver.shutdown();
        _ = std.c.close(sv[0]);
        th.join();

        const raw = try readPairToEnd(a, sv[1]);
        defer a.free(raw);
        try std.testing.expect(std.mem.startsWith(u8, raw, "HTTP/1.1 200 OK\r\n"));
        try std.testing.expect(std.mem.endsWith(u8, raw, "data: [DONE]\n\n"));

        var reasoning_out = std.ArrayList(u8).empty;
        defer reasoning_out.deinit(a);
        var content_out = std.ArrayList(u8).empty;
        defer content_out.deinit(a);
        var saw_role = false;
        var saw_finish_stop = false;
        var usage_chunks: usize = 0;

        var lines = std.mem.splitScalar(u8, raw, '\n');
        while (lines.next()) |line| {
            if (!std.mem.startsWith(u8, line, "data: {")) continue;
            const p = try std.json.parseFromSlice(std.json.Value, a, line["data: ".len..], .{});
            defer p.deinit();
            const obj = p.value.object;
            const choices = obj.get("choices").?.array.items;
            if (choices.len == 0) {
                if (obj.get("usage")) |u_val| {
                    usage_chunks += 1;
                    try std.testing.expectEqual(@as(i64, 12), u_val.object.get("prompt_tokens").?.integer);
                    const details = u_val.object.get("completion_tokens_details").?.object;
                    try std.testing.expectEqual(@as(i64, 4), details.get("reasoning_tokens").?.integer);
                    try std.testing.expect(obj.get("timings") != null);
                }
                continue;
            }
            const c0 = choices[0].object;
            if (c0.get("finish_reason")) |fr| {
                if (fr == .string) {
                    try std.testing.expectEqualStrings("stop", fr.string);
                    saw_finish_stop = true;
                }
            }
            const delta = c0.get("delta").?.object;
            if (delta.get("role")) |r| if (r == .string and std.mem.eql(u8, r.string, "assistant")) {
                saw_role = true;
            };
            if (delta.get("reasoning_content")) |rc| if (rc == .string) try reasoning_out.appendSlice(a, rc.string);
            if (delta.get("content")) |ct| if (ct == .string) try content_out.appendSlice(a, ct.string);
        }
        try std.testing.expect(saw_role);
        try std.testing.expect(saw_finish_stop);
        try std.testing.expectEqual(@as(usize, 1), usage_chunks);
        try std.testing.expectEqualStrings("plan", reasoning_out.items);
        try std.testing.expectEqualStrings("hi", content_out.items);
    }

    // Subcase B: tool_calls framing with no trailing usage chunk when include_usage=false.
    {
        const tools = "[{\"type\":\"function\",\"function\":{\"name\":\"get_time\",\"parameters\":{\"type\":\"object\"}}}]";
        const body = "{\"name\":\"get_time\",\"arguments\":{}}";
        var seq = std.ArrayList(u32).empty;
        defer seq.deinit(a);
        try seq.appendSlice(a, &.{ open_id, 'p', close_id, '\n', call_open_id });
        for (body) |b| try seq.append(a, b);
        try seq.append(a, call_close_id);

        var sv: [2]std.posix.fd_t = undefined;
        try std.testing.expect(std.c.socketpair(1, 1, 0, &sv) == 0);
        defer _ = std.c.close(sv[1]);
        var conn: Conn = undefined;
        Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, std.testing.io);
        var driver = Driver{ .sch = &sch, .tokens = seq.items };
        const th = try std.Thread.spawn(.{}, Driver.run, .{&driver});
        handleStreamingGeneration(a, &conn, .{ .lm = &lm, .tok = &tok, .prompt_ids = &prompt, .max_tokens = 64, .sampling = .{}, .eos_token_ids = &eos, .model_name = "m", .has_tools = true, .tools_json = tools, .enable_thinking = true, .request_id = 102 }, false) catch |err| {
            driver.shutdown();
            _ = std.c.close(sv[0]);
            th.join();
            return err;
        };
        driver.shutdown();
        _ = std.c.close(sv[0]);
        th.join();

        const raw = try readPairToEnd(a, sv[1]);
        defer a.free(raw);
        try std.testing.expect(std.mem.endsWith(u8, raw, "data: [DONE]\n\n"));
        try std.testing.expect(std.mem.indexOf(u8, raw, "\"reasoning_content\":\"p\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, raw, "\"name\":\"get_time\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, raw, "\"arguments\":\"{}\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, raw, "\"finish_reason\":\"tool_calls\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, raw, "\"usage\":{") == null);
    }
}

test "chat stream flushes unstreamed preamble before tool_calls (Bug #1)" {
    const a = std.testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    var tok = try tokenizer_mod.byteTokenizerForTests(a, arena_state.allocator(), &.{ "<|im_end|>", "sure<tool_call>" });
    defer tokenizer_mod.deinitTestTokenizer(&tok);
    const eos_id = tok.specialTokenId("<|im_end|>").?;
    const sure_call_id = tok.specialTokenId("sure<tool_call>").?;

    var cfg = model_mod.ModelConfig{ .num_hidden_layers = 0 };
    var chat_cfg = chat_mod.ChatConfig{ .chat_template = "", .bos_token = null, .eos_token = "<|im_end|>", .add_bos_token = false, .allocator = a };
    var lm: LoadedModel = undefined;
    lm.id = "";
    lm.path = "";
    lm.config = &cfg;
    lm.chat_config = &chat_cfg;
    lm.handle = null;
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
    const prev_sch = server_state.shared().global_scheduler;
    server_state.shared().global_scheduler = &sch;
    defer server_state.shared().global_scheduler = prev_sch;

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

    var sv: [2]std.posix.fd_t = undefined;
    try std.testing.expect(std.c.socketpair(1, 1, 0, &sv) == 0);
    defer _ = std.c.close(sv[1]);
    var conn: Conn = undefined;
    Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, std.testing.io);
    const prompt = [_]u32{ 'h', 'i' };
    const eos = [_]u32{eos_id};
    var driver = Driver{ .sch = &sch, .tokens = seq.items };
    const th = try std.Thread.spawn(.{}, Driver.run, .{&driver});
    handleStreamingGeneration(a, &conn, .{ .lm = &lm, .tok = &tok, .prompt_ids = &prompt, .max_tokens = 64, .sampling = .{}, .eos_token_ids = &eos, .model_name = "m", .has_tools = true, .tools_json = tools, .request_id = 103 }, false) catch |err| {
        driver.shutdown();
        _ = std.c.close(sv[0]);
        th.join();
        return err;
    };
    driver.shutdown();
    _ = std.c.close(sv[0]);
    th.join();

    const raw = try readPairToEnd(a, sv[1]);
    defer a.free(raw);
    errdefer std.debug.print("bug1 wire:\n{s}\n", .{raw});

    var content_out = std.ArrayList(u8).empty;
    defer content_out.deinit(a);
    var content_chunks: usize = 0;
    var first_tool_idx: ?usize = null;
    var last_content_idx: ?usize = null;
    var chunk_idx: usize = 0;
    var lines = std.mem.splitScalar(u8, raw, '\n');
    while (lines.next()) |line| {
        if (!std.mem.startsWith(u8, line, "data: {")) continue;
        const p = try std.json.parseFromSlice(std.json.Value, a, line["data: ".len..], .{});
        defer p.deinit();
        const choices = p.value.object.get("choices").?.array.items;
        if (choices.len == 0) continue;
        const delta = choices[0].object.get("delta").?.object;
        if (delta.get("content")) |ct| if (ct == .string) {
            try content_out.appendSlice(a, ct.string);
            if (ct.string.len > 0) content_chunks += 1;
            last_content_idx = chunk_idx;
        };
        if (delta.get("tool_calls") != null and first_tool_idx == null) first_tool_idx = chunk_idx;
        chunk_idx += 1;
    }
    try std.testing.expectEqualStrings("Ok sure", content_out.items);
    try std.testing.expect(content_chunks > 1);
    try std.testing.expect(first_tool_idx != null);
    try std.testing.expect(last_content_idx.? < first_tool_idx.?);
}

test "chat stream surface_budget never overshoots into split_think or post-loop tail (Bug #3a)" {
    const a = std.testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    var tok = try tokenizer_mod.byteTokenizerForTests(a, arena_state.allocator(), &.{"<|im_end|>"});
    defer tokenizer_mod.deinitTestTokenizer(&tok);
    const eos_id = tok.specialTokenId("<|im_end|>").?;
    const think_id: u32 = 300;
    const cdefg_close_id: u32 = 301;
    const cdefg_id: u32 = 302;
    try tok.addTestToken(think_id, "<think>");
    try tok.addTestToken(cdefg_close_id, "cdefg</think>");
    try tok.addTestToken(cdefg_id, "cdefg");

    var cfg = model_mod.ModelConfig{ .num_hidden_layers = 0 };
    var chat_cfg = chat_mod.ChatConfig{ .chat_template = "", .bos_token = null, .eos_token = "<|im_end|>", .add_bos_token = false, .allocator = a };
    var lm: LoadedModel = undefined;
    lm.id = "";
    lm.path = "";
    lm.config = &cfg;
    lm.chat_config = &chat_cfg;
    lm.handle = null;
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
    const prev_sch = server_state.shared().global_scheduler;
    server_state.shared().global_scheduler = &sch;
    defer server_state.shared().global_scheduler = prev_sch;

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

    // Case 1: .hold_thinking streams 2 tokens ("ab"), then .split_think sees "cdefg</think>" with budget=3 -> max "abc".
    {
        const seq = [_]u32{ think_id, 'a', 'b', cdefg_close_id, 'o', 'k' };
        var sv: [2]std.posix.fd_t = undefined;
        try std.testing.expect(std.c.socketpair(1, 1, 0, &sv) == 0);
        defer _ = std.c.close(sv[1]);
        var conn: Conn = undefined;
        Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, std.testing.io);
        var driver = Driver{ .sch = &sch, .tokens = &seq };
        const th = try std.Thread.spawn(.{}, Driver.run, .{&driver});
        handleStreamingGeneration(a, &conn, .{ .lm = &lm, .tok = &tok, .prompt_ids = &prompt, .max_tokens = 64, .sampling = .{}, .eos_token_ids = &eos, .model_name = "m", .has_tools = true, .enable_thinking = true, .reasoning_budget = 3, .request_id = 104 }, false) catch |err| {
            driver.shutdown();
            _ = std.c.close(sv[0]);
            th.join();
            return err;
        };
        driver.shutdown();
        _ = std.c.close(sv[0]);
        th.join();

        const raw = try readPairToEnd(a, sv[1]);
        defer a.free(raw);
        var reasoning_out = std.ArrayList(u8).empty;
        defer reasoning_out.deinit(a);
        var content_out = std.ArrayList(u8).empty;
        defer content_out.deinit(a);
        var lines = std.mem.splitScalar(u8, raw, '\n');
        while (lines.next()) |line| {
            if (!std.mem.startsWith(u8, line, "data: {")) continue;
            const p = try std.json.parseFromSlice(std.json.Value, a, line["data: ".len..], .{});
            defer p.deinit();
            const choices = p.value.object.get("choices").?.array.items;
            if (choices.len == 0) continue;
            const delta = choices[0].object.get("delta").?.object;
            if (delta.get("reasoning_content")) |rc| if (rc == .string) try reasoning_out.appendSlice(a, rc.string);
            if (delta.get("content")) |ct| if (ct == .string) try content_out.appendSlice(a, ct.string);
        }
        try std.testing.expectEqualStrings("abc", reasoning_out.items);
        try std.testing.expectEqualStrings("ok", content_out.items);
    }

    // Case 2: .hold_thinking streams 2 tokens ("ab"), then unclosed tail hits post-loop settleGated with budget=3 -> max "abc".
    {
        const seq = [_]u32{ think_id, 'a', 'b', '<', cdefg_id };
        var sv: [2]std.posix.fd_t = undefined;
        try std.testing.expect(std.c.socketpair(1, 1, 0, &sv) == 0);
        defer _ = std.c.close(sv[1]);
        var conn: Conn = undefined;
        Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, std.testing.io);
        var driver = Driver{ .sch = &sch, .tokens = &seq };
        const th = try std.Thread.spawn(.{}, Driver.run, .{&driver});
        handleStreamingGeneration(a, &conn, .{ .lm = &lm, .tok = &tok, .prompt_ids = &prompt, .max_tokens = 64, .sampling = .{}, .eos_token_ids = &eos, .model_name = "m", .has_tools = true, .enable_thinking = true, .reasoning_budget = 3, .request_id = 105 }, false) catch |err| {
            driver.shutdown();
            _ = std.c.close(sv[0]);
            th.join();
            return err;
        };
        driver.shutdown();
        _ = std.c.close(sv[0]);
        th.join();

        const raw = try readPairToEnd(a, sv[1]);
        defer a.free(raw);
        var reasoning_out = std.ArrayList(u8).empty;
        defer reasoning_out.deinit(a);
        var lines = std.mem.splitScalar(u8, raw, '\n');
        while (lines.next()) |line| {
            if (!std.mem.startsWith(u8, line, "data: {")) continue;
            const p = try std.json.parseFromSlice(std.json.Value, a, line["data: ".len..], .{});
            defer p.deinit();
            const choices = p.value.object.get("choices").?.array.items;
            if (choices.len == 0) continue;
            const delta = choices[0].object.get("delta").?.object;
            if (delta.get("reasoning_content")) |rc| if (rc == .string) try reasoning_out.appendSlice(a, rc.string);
        }
        try std.testing.expectEqualStrings("ab<", reasoning_out.items);
    }
}

test "chat non-stream omits reasoning_content on budget=0" {
    const a = std.testing.allocator;
    try std.testing.expect(generation_stream.deliveredReasoning("", "raw") == null);

    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    var tok = try tokenizer_mod.byteTokenizerForTests(a, arena_state.allocator(), &.{ "<|im_end|>", "<think>", "</think>" });
    defer tokenizer_mod.deinitTestTokenizer(&tok);
    const eos_id = tok.specialTokenId("<|im_end|>").?;
    const think_id = tok.specialTokenId("<think>").?;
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
    const prev_sch = server_state.shared().global_scheduler;
    server_state.shared().global_scheduler = &sch;
    defer server_state.shared().global_scheduler = prev_sch;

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
    const seq = [_]u32{ think_id, 'a', 'b', close_id, 'o', 'k' };
    for ([_]bool{ true, false }, 0..) |thinking_flag, idx| {
        var sv: [2]std.posix.fd_t = undefined;
        try std.testing.expect(std.c.socketpair(1, 1, 0, &sv) == 0);
        defer _ = std.c.close(sv[1]);
        var conn: Conn = undefined;
        Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, std.testing.io);
        var driver = Driver{ .sch = &sch, .tokens = &seq };
        const th = try std.Thread.spawn(.{}, Driver.run, .{&driver});
        handleNonStreamingGeneration(a, &conn, .{ .lm = &lm, .tok = &tok, .prompt_ids = &prompt, .max_tokens = 64, .sampling = .{}, .eos_token_ids = &eos, .model_name = "m", .enable_thinking = thinking_flag, .reasoning_budget = 0, .request_id = @intCast(106 + idx) }) catch |err| {
            driver.shutdown();
            _ = std.c.close(sv[0]);
            th.join();
            return err;
        };
        driver.shutdown();
        _ = std.c.close(sv[0]);
        th.join();

        const raw = try readPairToEnd(a, sv[1]);
        defer a.free(raw);
        const body_start = (std.mem.indexOf(u8, raw, "\r\n\r\n") orelse return error.MissingHttpHeaders) + 4;
        const parsed = try std.json.parseFromSlice(std.json.Value, a, raw[body_start..], .{});
        defer parsed.deinit();
        const msg = parsed.value.object.get("choices").?.array.items[0].object.get("message").?.object;
        try std.testing.expect(msg.get("reasoning_content") == null);
        try std.testing.expectEqualStrings("ok", msg.get("content").?.string);
    }
}

test "M-56: handleChatCompletions returns 400 when tool_choice forces a tool with no tools declared" {
    const a = std.testing.allocator;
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
        "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"tool_choice\":\"required\"}",
        "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"tools\":[],\"tool_choice\":\"required\"}",
        "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"tool_choice\":{\"type\":\"function\",\"function\":{\"name\":\"get_time\"}}}",
    };
    for (cases) |body| {
        var sv: [2]std.posix.fd_t = undefined;
        try std.testing.expect(std.c.socketpair(1, 1, 0, &sv) == 0);
        defer _ = std.c.close(sv[1]);
        var conn: Conn = undefined;
        Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, std.testing.io);
        try handleChatCompletions(a, &conn, body, &lm);
        _ = std.c.close(sv[0]);
        const raw = try readPairToEnd(a, sv[1]);
        defer a.free(raw);
        try std.testing.expect(std.mem.startsWith(u8, raw, "HTTP/1.1 400 Bad Request\r\n"));
    }
}

test "issue #659: handleChatCompletions reports servedModelId in body and X-Sushi-Model header for stream and non-stream" {
    const a = std.testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    var tok = try tokenizer_mod.byteTokenizerForTests(a, arena_state.allocator(), &.{"<|im_end|>"});
    defer tokenizer_mod.deinitTestTokenizer(&tok);

    var cfg = model_mod.ModelConfig{ .num_hidden_layers = 0 };
    var chat_cfg = chat_mod.ChatConfig{ .chat_template = "", .bos_token = null, .eos_token = "<|im_end|>", .add_bos_token = false, .allocator = a };
    const reg = try model_registry_mod.ModelRegistry.init(a, std.testing.io, null, 4, 0, null);
    defer reg.deinit();
    const lm = try reg.registerStub("Qwen4-35B-A3B-Sushi-STQ-4bpw", "", 1);
    lm.config = &cfg;
    lm.tokenizer = &tok;
    lm.chat_config = &chat_cfg;
    defer {
        lm.config = null;
        lm.tokenizer = null;
        lm.chat_config = null;
    }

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

    const Driver = struct {
        sch: *scheduler_mod.Scheduler,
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
            const slot = self.sch.pending.orderedRemove(0);
            self.sch.queue_mu.unlock(self.sch.io);
            slot.prompt_tokens = 4;
            slot.cached_tokens = 0;
            slot.completion_tokens = 2;
            slot.pushToken('O');
            slot.pushToken('K');
            slot.markFinished("stop");
        }
        fn shutdown(self: *@This()) void {
            self.abort.store(true, .release);
            self.sch.queue_mu.lockUncancelable(self.sch.io);
            self.sch.queue_cond.broadcast(self.sch.io);
            self.sch.queue_mu.unlock(self.sch.io);
        }
    };

    for ([_]struct { stream: bool, body: []const u8 }{
        .{ .stream = false, .body = "{\"model\":\"sushi\",\"max_tokens\":8,\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}" },
        .{ .stream = true, .body = "{\"model\":\"sushi\",\"stream\":true,\"max_tokens\":8,\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}" },
    }) |c| {
        var sv: [2]std.posix.fd_t = undefined;
        try std.testing.expect(std.c.socketpair(1, 1, 0, &sv) == 0);
        defer _ = std.c.close(sv[1]);
        var conn: Conn = undefined;
        Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, std.testing.io);
        var driver = Driver{ .sch = &sch };
        const th = try std.Thread.spawn(.{}, Driver.run, .{&driver});
        handleChatCompletions(a, &conn, c.body, lm) catch |err| {
            driver.shutdown();
            _ = std.c.close(sv[0]);
            th.join();
            return err;
        };
        driver.shutdown();
        _ = std.c.close(sv[0]);
        th.join();

        const raw = try readPairToEnd(a, sv[1]);
        defer a.free(raw);
        try std.testing.expect(std.mem.startsWith(u8, raw, "HTTP/1.1 200 OK\r\n"));
        try std.testing.expect(std.mem.indexOf(u8, raw, "X-Sushi-Model: Qwen4-35B-A3B-Sushi-STQ-4bpw\r\n") != null);
        try std.testing.expect(std.mem.indexOf(u8, raw, "Access-Control-Expose-Headers: X-Sushi-Model\r\n") != null);
        try std.testing.expect(std.mem.indexOf(u8, raw, "\"model\":\"Qwen4-35B-A3B-Sushi-STQ-4bpw\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, raw, "\"model\":\"sushi\"") == null);
    }
}

test "sendSSEChunk and sendSSEProgressChunk: zero heap allocations on normal tokens, bit-exact wire format, and >4 KiB heap fallback" {
    const a = std.testing.allocator;
    var wire: http_conn.TestWire = undefined;
    try wire.init();
    defer wire.deinit();

    // 1. Normal token chunks (content, reasoning, role+content, tool_calls, progress) must perform 0 heap allocations.
    const special = "hi \"q\"\\b\n\r\t\x00\x1b héllo \u{4e2d}\u{6587} \u{1F600}";
    try sendSSEChunk(std.testing.failing_allocator, &wire.conn, 42, "m/test", .{ .role = null, .content = special }, null, null, null);
    var rbuf: [8192]u8 = undefined;
    const raw_content = wire.read(&rbuf);
    try std.testing.expect(std.mem.startsWith(u8, raw_content, "data: {\"id\":\"chatcmpl-42\",\"object\":\"chat.completion.chunk\",\"created\":"));
    try std.testing.expect(std.mem.endsWith(u8, raw_content, "\n\n"));
    const json_content = raw_content["data: ".len .. raw_content.len - 2];
    const esc_special = try json_text.jsonEscape(a, special);
    defer a.free(esc_special);
    const want_delta = try std.fmt.allocPrint(a, "\"delta\":{{\"content\":{s}}},\"finish_reason\":null", .{esc_special});
    defer a.free(want_delta);
    try std.testing.expect(std.mem.indexOf(u8, json_content, want_delta) != null);
    var parsed_c = try std.json.parseFromSlice(std.json.Value, a, json_content, .{});
    defer parsed_c.deinit();
    try std.testing.expectEqualStrings(special, parsed_c.value.object.get("choices").?.array.items[0].object.get("delta").?.object.get("content").?.string);

    try sendSSEChunk(std.testing.failing_allocator, &wire.conn, 42, "m/test", .{ .role = null, .content = null, .reasoning_content = special }, null, null, null);
    const raw_reason = wire.read(&rbuf);
    const json_reason = raw_reason["data: ".len .. raw_reason.len - 2];
    var parsed_r = try std.json.parseFromSlice(std.json.Value, a, json_reason, .{});
    defer parsed_r.deinit();
    try std.testing.expectEqualStrings(special, parsed_r.value.object.get("choices").?.array.items[0].object.get("delta").?.object.get("reasoning_content").?.string);

    try sendSSEChunk(std.testing.failing_allocator, &wire.conn, 42, "m/test", .{ .role = "assistant", .content = "" }, null, null, null);
    const raw_role = wire.read(&rbuf);
    try std.testing.expect(std.mem.indexOf(u8, raw_role, "\"delta\":{\"role\":\"assistant\",\"content\":\"\"}") != null);

    try sendSSEProgressChunk(std.testing.failing_allocator, &wire.conn, 42, "m/test", 100, 50, 75, 12);
    const raw_prog = wire.read(&rbuf);
    try std.testing.expect(std.mem.indexOf(u8, raw_prog, "\"prompt_progress\":{\"total\":100,\"cache\":50,\"processed\":75,\"time_ms\":12}") != null);

    // 2. Payload > 4 KiB triggers heap fallback cleanly with zero leaks and exact JSON parity.
    var big: [5000]u8 = @splat('A');
    big[0] = '"';
    big[2500] = '\n';
    big[4999] = '\\';
    try sendSSEChunk(a, &wire.conn, 42, "m/test", .{ .role = null, .content = &big }, null, null, null);
    const raw_big = wire.read(&rbuf);
    try std.testing.expect(std.mem.startsWith(u8, raw_big, "data: "));
    try std.testing.expect(std.mem.endsWith(u8, raw_big, "\n\n"));
    var parsed_big = try std.json.parseFromSlice(std.json.Value, a, raw_big["data: ".len .. raw_big.len - 2], .{});
    defer parsed_big.deinit();
    try std.testing.expectEqualStrings(&big, parsed_big.value.object.get("choices").?.array.items[0].object.get("delta").?.object.get("content").?.string);
}

test "issue #698: handleChatCompletions honors chat_template_kwargs.reasoning_effort on refusals and mid-conversation turns" {
    try @import("test_note.zig").needArchs(&.{"qwen4"});
    const a = std.testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    var tok = try tokenizer_mod.byteTokenizerForTests(a, arena_state.allocator(), &.{ "<|im_start|>", "<|im_end|>", "<think>", "</think>" });
    defer tokenizer_mod.deinitTestTokenizer(&tok);

    const tpl = @embedFile("fixtures/qwen4_moe_chat_template.jinja");
    var cfg = model_mod.ModelConfig{ .model_type = "qwen4_moe", .num_hidden_layers = 0 };
    var chat_cfg = chat_mod.ChatConfig{
        .chat_template = tpl,
        .bos_token = null,
        .eos_token = "<|im_end|>",
        .add_bos_token = false,
        .allocator = a,
        .model_type = "qwen4_moe",
    };
    try chat_cfg.compile();
    defer chat_cfg.dropCompiled();

    const reg = try model_registry_mod.ModelRegistry.init(a, std.testing.io, null, 4, 0, null);
    defer reg.deinit();
    const lm = try reg.registerStub("Qwen4-35B-A3B-Test", "", 1);
    lm.config = &cfg;
    lm.tokenizer = &tok;
    lm.chat_config = &chat_cfg;
    defer {
        lm.config = null;
        lm.tokenizer = null;
        lm.chat_config = null;
    }

    // 1. Unknown word and non-word in chat_template_kwargs.reasoning_effort return 400 naming them (no panic).
    for ([_]struct { body: []const u8, needle: []const u8 }{
        .{ .body = "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"chat_template_kwargs\":{\"reasoning_effort\":\"ultra\"}}", .needle = "'ultra'" },
        .{ .body = "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"chat_template_kwargs\":{\"reasoning_effort\":40}}", .needle = "40" },
    }) |c| {
        var sv: [2]std.posix.fd_t = undefined;
        try std.testing.expect(std.c.socketpair(1, 1, 0, &sv) == 0);
        defer _ = std.c.close(sv[1]);
        var conn: Conn = undefined;
        Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, std.testing.io);
        try handleChatCompletions(a, &conn, c.body, lm);
        _ = std.c.close(sv[0]);
        const raw = try readPairToEnd(a, sv[1]);
        defer a.free(raw);
        try std.testing.expect(std.mem.startsWith(u8, raw, "HTTP/1.1 400 Bad Request\r\n"));
        try std.testing.expect(std.mem.indexOf(u8, raw, c.needle) != null);
        try std.testing.expect(std.mem.indexOf(u8, raw, "use one of:") != null);
    }

    // 2. Mid-conversation effort switches via chat_template_kwargs.reasoning_effort render the new effort header and fold notices.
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

    const CaptureDriver = struct {
        sch: *scheduler_mod.Scheduler,
        alloc: std.mem.Allocator,
        tok_ref: *const tokenizer_mod.Tokenizer,
        captured_prompt: ?[]u8 = null,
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
            const slot = self.sch.pending.orderedRemove(0);
            self.sch.queue_mu.unlock(self.sch.io);
            self.captured_prompt = self.tok_ref.decode(self.alloc, slot.full_prompt) catch null;
            slot.prompt_tokens = @intCast(slot.full_prompt.len);
            slot.cached_tokens = 0;
            slot.completion_tokens = 2;
            slot.pushToken('O');
            slot.pushToken('K');
            slot.markFinished("stop");
        }
        fn shutdown(self: *@This()) void {
            self.abort.store(true, .release);
            self.sch.queue_mu.lockUncancelable(self.sch.io);
            self.sch.queue_cond.broadcast(self.sch.io);
            self.sch.queue_mu.unlock(self.sch.io);
        }
    };

    const turns = [_]struct { body: []const u8, want_header: []const u8, want_notice: bool }{
        .{
            .body = "{\"max_tokens\":8,\"messages\":[{\"role\":\"user\",\"content\":\"step 1\"}],\"chat_template_kwargs\":{\"reasoning_effort\":\"low\"}}",
            .want_header = "Reasoning effort is set to low.",
            .want_notice = false,
        },
        .{
            .body = "{\"max_tokens\":8,\"messages\":[{\"role\":\"user\",\"content\":\"step 1\"},{\"role\":\"assistant\",\"content\":\"ok\"},{\"role\":\"user\",\"content\":\"step 2\"}],\"chat_template_kwargs\":{\"reasoning_effort\":\"max\"}}",
            .want_header = "Reasoning effort is set to xhigh.",
            .want_notice = true,
        },
        .{
            .body = "{\"max_tokens\":8,\"messages\":[{\"role\":\"user\",\"content\":\"step 1\"},{\"role\":\"assistant\",\"content\":\"ok\"},{\"role\":\"user\",\"content\":\"step 2\"}],\"chat_template_kwargs\":{\"reasoning_effort\":\"off\"}}",
            .want_header = "Reasoning effort is set to off.",
            .want_notice = false,
        },
    };
    for (turns) |tc| {
        var sv: [2]std.posix.fd_t = undefined;
        try std.testing.expect(std.c.socketpair(1, 1, 0, &sv) == 0);
        defer _ = std.c.close(sv[1]);
        var conn: Conn = undefined;
        Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, std.testing.io);
        var driver = CaptureDriver{ .sch = &sch, .alloc = a, .tok_ref = &tok };
        defer if (driver.captured_prompt) |p| a.free(p);
        const th = try std.Thread.spawn(.{}, CaptureDriver.run, .{&driver});
        handleChatCompletions(a, &conn, tc.body, lm) catch |err| {
            driver.shutdown();
            _ = std.c.close(sv[0]);
            th.join();
            return err;
        };
        driver.shutdown();
        _ = std.c.close(sv[0]);
        th.join();

        const raw = try readPairToEnd(a, sv[1]);
        defer a.free(raw);
        try std.testing.expect(std.mem.startsWith(u8, raw, "HTTP/1.1 200 OK\r\n"));
        try std.testing.expect(driver.captured_prompt != null);
        try std.testing.expect(std.mem.indexOf(u8, driver.captured_prompt.?, tc.want_header) != null);
        try std.testing.expectEqual(tc.want_notice, std.mem.indexOf(u8, raw, "X-Sushi-Effort-Notice:") != null);
    }
}

test "chat_completions: parsePredictionContent supports OpenAI string, text-parts array, and ignores empty/unknown" {
    const a = std.testing.allocator;
    {
        const p = try std.json.parseFromSlice(std.json.Value, a, "{\"type\":\"content\",\"content\":\"fn main() {}\"}", .{});
        defer p.deinit();
        const got = (try parsePredictionContent(a, p.value)).?;
        defer a.free(got);
        try std.testing.expectEqualStrings("fn main() {}", got);
    }
    {
        const p = try std.json.parseFromSlice(std.json.Value, a, "{\"type\":\"content\",\"content\":[{\"type\":\"text\",\"text\":\"line1\\n\"},{\"type\":\"image\",\"text\":\"skip\"},{\"type\":\"text\",\"text\":\"line2\"}]}", .{});
        defer p.deinit();
        const got = (try parsePredictionContent(a, p.value)).?;
        defer a.free(got);
        try std.testing.expectEqualStrings("line1\nline2", got);
    }
    {
        const p = try std.json.parseFromSlice(std.json.Value, a, "{\"type\":\"other\",\"content\":\"abc\"}", .{});
        defer p.deinit();
        try std.testing.expect((try parsePredictionContent(a, p.value)) == null);
    }
    {
        const p = try std.json.parseFromSlice(std.json.Value, a, "{\"type\":\"content\",\"content\":\"\"}", .{});
        defer p.deinit();
        try std.testing.expect((try parsePredictionContent(a, p.value)) == null);
    }
    try std.testing.expect((try parsePredictionContent(a, null)) == null);

    // Cap at MAX_PREDICTION_BYTES on a valid UTF-8 boundary (no mid-codepoint split).
    {
        const raw = try a.alloc(u8, MAX_PREDICTION_BYTES + 128);
        defer a.free(raw);
        @memset(raw, 'a');
        // Place a 3-byte UTF-8 sequence ("€" = E2 82 AC) straddling MAX_PREDICTION_BYTES.
        raw[MAX_PREDICTION_BYTES - 1] = 0xE2;
        raw[MAX_PREDICTION_BYTES] = 0x82;
        raw[MAX_PREDICTION_BYTES + 1] = 0xAC;
        var obj: std.json.ObjectMap = .empty;
        defer obj.deinit(a);
        try obj.put(a, "type", .{ .string = "content" });
        try obj.put(a, "content", .{ .string = raw });
        const got = (try parsePredictionContent(a, .{ .object = obj })).?;
        defer a.free(got);
        try std.testing.expectEqual(@as(usize, MAX_PREDICTION_BYTES - 1), got.len);
        try std.testing.expect(std.unicode.utf8ValidateSlice(got));
    }
    // Malformed shapes (non-object, non-string/array content, missing text) return null with zero leaks.
    for ([_][]const u8{
        "123",
        "{\"type\":\"content\",\"content\":42}",
        "{\"type\":\"content\",\"content\":[{\"type\":\"text\",\"text\":99}]}",
    }) |bad| {
        const p = try std.json.parseFromSlice(std.json.Value, a, bad, .{});
        defer p.deinit();
        try std.testing.expect((try parsePredictionContent(a, p.value)) == null);
    }
}
