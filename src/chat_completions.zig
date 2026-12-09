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
const request_media = @import("request_media.zig");
const request_admission = @import("request_admission.zig");
const request_ingress = @import("request_ingress.zig");
const generation_stream = @import("generation_stream.zig");
const stream_pump = @import("stream_pump.zig");
const reply_mod = @import("reply.zig");
const reply_stream = @import("reply_stream.zig");
const tool_progress = @import("tool_progress.zig");
const effort_mod = @import("effort.zig");
const decode_constraints = @import("text/decode_constraints.zig");
const rp_mod = @import("reasoning_protocol.zig");
const think_tags = @import("think_tags.zig");
const tool_calls_mod = @import("tool_calls.zig");
const tool_syntax = @import("tool_syntax.zig");
const chat_mod = @import("chat.zig");
const model_mod = @import("model.zig");
const model_settings = @import("model_settings.zig");
const model_registry_mod = @import("model_registry.zig");
const tokenizer_mod = @import("text/tokenizer.zig");
const trunk = @import("trunk.zig");
const sampler = @import("sampler.zig");
const scheduler_mod = @import("scheduler.zig");
const prefix_cache_mod = @import("prefix_cache.zig");
const vision_queue = @import("vision_queue.zig");
const json_text = @import("text/json_text.zig");
const io_util = @import("io_util.zig");
const log = @import("log.zig");

const Conn = http_conn.Conn;
const Tokenizer = tokenizer_mod.Tokenizer;
const LoadedModel = model_registry_mod.LoadedModel;
const PrefillNumbers = generation_stream.PrefillNumbers;
const ThoughtResume = generation_stream.ThoughtResume;
const Stopwatch = io_util.Stopwatch;
const nowSecs = io_util.nowSecs;
const nowMs = io_util.nowMs;
const nowMsMonotonic = io_util.nowMsMonotonic;
const nextCompletionId = io_util.nextCompletionId;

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

    // Thinking opt-ins: the OpenAI-standard `reasoning_effort` string and the
    // vendor `enable_thinking` bool (top-level, or nested in `chat_template_kwargs`).
    // Either switch turns thinking on; effort "none" alone never does.
    // A request naming NEITHER takes the arch default (off for every arch but
    // the ones whose vendor documents thinking-on).
    const effort_snap = effort_mod.snapshot();
    if (request_policy.nonWordEffort(root, .chat)) |v| return request_policy.sendEffortValueRefusal(allocator, stream, lm, v, &effort_snap, false);
    const served_arms = effort_mod.servedArmsIn(&effort_snap, config.model_type);
    const effort_cfg = request_policy.parseReasoningEffort(root, request_policy.effortWordOnly(allocator, lm, tok), if (served_arms) |*a| a.slice() else null) catch {
        const msg = try request_policy.effortRefusalFor(allocator, lm, root.get("reasoning_effort").?.string, &effort_snap);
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
    const render_config = request_policy.renderConfigFor(chat_config, req.templateKwarg("preserve_thinking"), model_settings.preserve_thinking_flag, config.overrides.preserve_thinking);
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
            .min_p = req.minP(),
            .repeat_penalty = repeat_penalty,
            .presence_penalty = presence_penalty,
            .frequency_penalty = frequency_penalty,
            .seed = seed,
        },
        .eos_slice = config.eosTokenSlice(),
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

    const prompt_ids = rendered.ids;
    const deferred_media = armed.takeMediaForSlot();
    if (is_stream) {
        handleStreamingGeneration(allocator, stream, lm, tok, prompt_ids, armed.effective_max_tokens, armed.sampling, armed.eosIds(), stop_sequences.items, model_name, include_usage, return_progress, has_tools, tools_json, allow_parallel_tools, enable_thinking, armed.surface_budget, spec_flags.enable_drafter, armed.enable_mtp, spec_flags.allow_batch_mtp, deferred_media, armed.media.chain, cache_key, kv_quant_override, tokenize_ns, armed.thoughtPtr(), req_id) catch |err| {
            log.err("  -> streaming error: {}\n", .{err});
            // One mapping with the non-streaming arm: an HTTP status before the SSE head, an SSE `error` event after.
            generation_stream.sendGenerationError(allocator, stream, err, .openai) catch {};
        };
    } else {
        handleNonStreamingGeneration(allocator, stream, lm, tok, prompt_ids, armed.effective_max_tokens, armed.sampling, armed.eosIds(), stop_sequences.items, model_name, has_tools, tools_json, allow_parallel_tools, enable_thinking, armed.surface_budget, spec_flags.enable_drafter, armed.enable_mtp, spec_flags.allow_batch_mtp, deferred_media, armed.media.chain, cache_key, kv_quant_override, tokenize_ns, armed.thoughtPtr(), req_id) catch |err| {
            log.err("  -> {s}\n", .{@errorName(err)});
            generation_stream.sendGenerationError(allocator, stream, err, .openai) catch {};
        };
    }
}

pub fn handleNonStreamingGeneration(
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
    /// OpenAI-shape tools JSON (for schema filtering and argument coercion); null when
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
    /// Wave 1.A: per-request KV-quant override; null = inherit scheduler default.
    kv_quant_override: ?trunk.KVQuantConfig,
    /// Iteration 1: tokenize_ns from the parent handleChatCompletions, so
    /// the non-streaming chat response carries `timings.tokenize_ms`.
    tokenize_ns: u64,
    thought: ?*const ThoughtResume,
    request_id: u64,
) !void {
    // Phase A8: this handler owns the vision array on entry; ownership
    // transfers to the slot on submit (the scheduler's `Slot.deinit` frees
    // it). Nulled before transfer so the early-return defer is a no-op.
    var ve_local = deferred_media;
    defer if (ve_local) |d| d.deinit();

    var timer = Stopwatch.init(stream.io);

    // Speculative-decoding dispatch (priority: DFlash > MTP > regular).
    const spec = request_admission.requestSpecModes(enable_drafter, enable_mtp, lm.dflash != null, request_admission.mtpCapable(lm), sampling);
    const use_mtp = spec.use_mtp;
    const use_drafter = spec.use_drafter;

    // Transfer vision ownership into the slot via the scheduler.
    const slot_ve: ?*vision_queue.DeferredMedia = blk: {
        const v = ve_local;
        ve_local = null;
        break :blk v;
    };
    // Propagates to `handleChatCompletions`' one error arm, shared with the streaming twin.
    const result = try generation_stream.nonStreamingViaScheduler(allocator, server_state.global_scheduler.?, lm, tok, prompt_ids, prompt_ids, max_tokens, sampling, eos_token_ids, 0, has_tools, enable_thinking, use_drafter, use_mtp, allow_batch_mtp, request_admission.getTimeoutNs(), slot_ve, media_chain, cache_key, kv_quant_override, stream, .{ .stops = stop_sequences }, thought, request_id);
    defer result.deinit(allocator);

    if (std.mem.eql(u8, result.finish_reason, "client_disconnect")) {
        log.info("  <- {d}+{d} tokens [client_disconnect] req={d}\n", .{ result.prompt_tokens, result.completion_tokens, request_id });
        return;
    }

    // Template-opened think block (Qwen 3.5/3.6): unclosed output is reasoning.
    const opens_think = request_arm.promptOpensThink(allocator, tok, prompt_ids);
    const reading = generation_stream.replyReading(tok, sampling);

    // The stop that ended the generation, the text it leaves and the calls in it (`reply.settle`).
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
    const final_text = settled.text;
    const finish_reason = settled.finish_reason;

    // Apply reasoning budget: truncate reasoning by token count
    var budget_truncated_reasoning: ?[]const u8 = null;
    var budget_reasoning_allocated = false;
    defer if (budget_reasoning_allocated) allocator.free(budget_truncated_reasoning.?);

    if (!decode_constraints.payloadRouted(sampling.constraint) and reasoning_budget >= 0) {
        const think_split = think_tags.splitThinkBlock(reading, final_text, true, opens_think);
        if (think_split.reasoning_content) |reasoning| {
            const capped = try think_tags.reasoningWithinBudget(allocator, tok, reasoning, reasoning_budget);
            if (capped.truncated) {
                budget_truncated_reasoning = capped.text;
                budget_reasoning_allocated = capped.owned;
                log.info("  reasoning budget truncated ({d}/{d} tokens)\n", .{ @as(usize, @intCast(reasoning_budget)), capped.total_tokens });
            } else if (capped.owned) {
                allocator.free(capped.text);
            }
        }
    }

    const elapsed_ms = timer.read() / std.time.ns_per_ms;

    // Check for tool calls in the output
    if (has_tools and reply_mod.shouldParseToolCalls(result.finish_details)) {
        log.debug("  checked {d} bytes of generated text for tool calls\n", .{final_text.len});
        if (settled.reply) |tool_reply| {
            const tool_calls = tool_reply.calls;

            var tc_perf_buf: [160]u8 = undefined;
            const tc_perf = generation_stream.formatPerfBracket(&tc_perf_buf, result.prompt_tokens, result.cached_tokens, result.completion_tokens, result.prefill_ns, result.decode_ns);
            log.info("  <- {d}+{d} tokens ({d}ms) [{s}] [tool_calls: {d}] req={d}\n", .{
                result.prompt_tokens, result.completion_tokens, elapsed_ms, tc_perf, tool_calls.len,
                request_id,
            });

            // Build tool_calls JSON array
            var tc_buf = std.ArrayList(u8).empty;
            defer tc_buf.deinit(allocator);
            try tc_buf.appendSlice(allocator, "[");
            for (tool_calls, 0..) |tc, i| {
                if (i > 0) try tc_buf.appendSlice(allocator, ",");
                const tc_id = try io_util.callId(stream.io, allocator, "call");
                defer allocator.free(tc_id);
                const escaped_name = try json_text.jsonEscape(allocator, tc.name);
                defer allocator.free(escaped_name);
                const escaped_args = try json_text.jsonEscape(allocator, tc.arguments);
                defer allocator.free(escaped_args);
                const tc_json = try std.fmt.allocPrint(allocator,
                    \\{{"id":"{s}","type":"function","function":{{"name":{s},"arguments":{s}}}}}
                , .{ tc_id, escaped_name, escaped_args });
                defer allocator.free(tc_json);
                try tc_buf.appendSlice(allocator, tc_json);
            }
            try tc_buf.appendSlice(allocator, "]");

            const tc_think_split = think_tags.splitThinkBlock(reading, final_text, true, opens_think);
            var tc_reasoning_json: []const u8 = "";
            var tc_reasoning_allocated = false;
            {
                if (generation_stream.deliveredReasoning(budget_truncated_reasoning, tc_think_split.reasoning_content)) |reasoning| {
                    const escaped_reasoning = try json_text.jsonEscape(allocator, reasoning);
                    defer allocator.free(escaped_reasoning);
                    tc_reasoning_json = try std.fmt.allocPrint(allocator, ",\"reasoning_content\":{s}", .{escaped_reasoning});
                    tc_reasoning_allocated = true;
                }
            }
            defer if (tc_reasoning_allocated) allocator.free(tc_reasoning_json);

            // The same pre-markup text the stream flushes as a text delta.
            const tc_preamble = tool_reply.preamble;
            const tc_content_esc = json_text.jsonEscapeOrEmpty(allocator, tc_preamble);
            defer if (tc_content_esc.owned) allocator.free(tc_content_esc.slice);
            const tc_content_json: []const u8 = if (tc_preamble.len > 0) tc_content_esc.slice else "null";

            const tc_timings = try generation_stream.formatTimingsObject(allocator, result.prompt_tokens, result.cached_tokens, result.completion_tokens, result.prefill_ns, result.decode_ns, tokenize_ns);
            defer allocator.free(tc_timings);
            const tc_timings_field = if (tc_timings.len > 0)
                try std.fmt.allocPrint(allocator, ",\"timings\":{s}", .{tc_timings})
            else
                try allocator.alloc(u8, 0);
            defer allocator.free(tc_timings_field);

            const tc_details = try generation_stream.formatReasoningDetails(allocator, tok, reading, opens_think, result.token_ids, generation_stream.deliveredReasoning(budget_truncated_reasoning, tc_think_split.reasoning_content) orelse "");
            defer allocator.free(tc_details);
            const tc_usage_obj = try generation_stream.formatChatUsage(allocator, result.prompt_tokens, result.completion_tokens, result.cached_tokens, tc_details);
            defer allocator.free(tc_usage_obj);

            const tc_finish_details = try reply_mod.detailsField(allocator, "finish_details", settled.declined, request_arm.finishDetailsField(reply_mod.toolCallFinishReason(finish_reason), result.finish_details));
            defer allocator.free(tc_finish_details);
            // finish_reason always carries finish_details beside it.
            const response = try std.fmt.allocPrint(allocator,
                \\{{"id":"chatcmpl-{d}","object":"chat.completion","created":{d},"model":"{s}","system_fingerprint":"sushi","choices":[{{"index":0,"message":{{"role":"assistant","content":{s}{s},"tool_calls":{s}}},"logprobs":null,"finish_reason":"{s}"{s}}}],"usage":{s}{s}}}
            , .{
                nextCompletionId(&server_state.completion_id_counter, nowMs(stream.io)),
                nowSecs(stream.io),
                model_name,
                tc_content_json,
                tc_reasoning_json,
                tc_buf.items,
                reply_mod.toolCallFinishReason(finish_reason),
                tc_finish_details,
                tc_usage_obj,
                tc_timings_field,
            });
            defer allocator.free(response);
            try http_conn.sendResponse(stream, "200 OK", "application/json", response);
            return;
        }
    }

    var perf_buf: [160]u8 = undefined;
    const perf = generation_stream.formatPerfBracket(&perf_buf, result.prompt_tokens, result.cached_tokens, result.completion_tokens, result.prefill_ns, result.decode_ns);
    log.info("  <- {d}+{d} tokens ({d}ms) [{s}] [{s}] req={d}\n", .{
        result.prompt_tokens, result.completion_tokens, elapsed_ms, perf, finish_reason,
        request_id,
    });

    var routed: ?rp_mod.Delivery = null;
    defer if (routed) |*d| d.deinit(allocator);
    const think_split = try request_arm.splitConstrainedResponse(reading, allocator, &routed, sampling.constraint, final_text, result.constraint_payload_byte, false, opens_think);
    const content_text = think_split.content;

    const escaped = json_text.jsonEscapeOrEmpty(allocator, content_text);
    const escaped_text = escaped.slice;
    defer if (escaped.owned) allocator.free(escaped.slice);

    var reasoning_json: []const u8 = "";
    var reasoning_allocated = false;
    const reasoning_text = generation_stream.deliveredReasoning(budget_truncated_reasoning, think_split.reasoning_content);
    const usage_details_json = try generation_stream.formatReasoningDetails(allocator, tok, reading, opens_think, result.token_ids, reasoning_text orelse "");
    defer allocator.free(usage_details_json);
    if (reasoning_text) |reasoning| {
        const escaped_reasoning = try json_text.jsonEscape(allocator, reasoning);
        defer allocator.free(escaped_reasoning);
        reasoning_json = try std.fmt.allocPrint(allocator, ",\"reasoning_content\":{s}", .{escaped_reasoning});
        reasoning_allocated = true;
    }
    defer if (reasoning_allocated) allocator.free(reasoning_json);

    const timings_obj = try generation_stream.formatTimingsObject(allocator, result.prompt_tokens, result.cached_tokens, result.completion_tokens, result.prefill_ns, result.decode_ns, tokenize_ns);
    defer allocator.free(timings_obj);
    const timings_field = if (timings_obj.len > 0)
        try std.fmt.allocPrint(allocator, ",\"timings\":{s}", .{timings_obj})
    else
        try allocator.alloc(u8, 0);
    defer allocator.free(timings_field);

    const usage_obj = try generation_stream.formatChatUsage(allocator, result.prompt_tokens, result.completion_tokens, result.cached_tokens, usage_details_json);
    defer allocator.free(usage_obj);

    const finish_details = try reply_mod.detailsField(allocator, "finish_details", settled.declined, request_arm.finishDetailsField(finish_reason, result.finish_details));
    defer allocator.free(finish_details);
    // finish_reason always carries finish_details beside it.
    const response = try std.fmt.allocPrint(allocator,
        \\{{"id":"chatcmpl-{d}","object":"chat.completion","created":{d},"model":"{s}","system_fingerprint":"sushi","choices":[{{"index":0,"message":{{"role":"assistant","content":{s}{s}}},"logprobs":null,"finish_reason":"{s}"{s}}}],"usage":{s}{s}}}
    , .{
        nextCompletionId(&server_state.completion_id_counter, nowMs(stream.io)),
        nowSecs(stream.io),
        model_name,
        escaped_text,
        reasoning_json,
        finish_reason,
        finish_details,
        usage_obj,
        timings_field,
    });
    defer allocator.free(response);

    try http_conn.sendResponse(stream, "200 OK", "application/json", response);
}

pub fn handleStreamingGeneration(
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
    include_usage: bool,
    /// `return_progress`: ship llama.cpp-shaped `prompt_progress` chunks
    /// while the prefill runs. A non-streaming request ignores it, as
    /// llama.cpp's server does.
    return_progress: bool,
    has_tools: bool,
    /// OpenAI-shape tools JSON (for schema filtering and argument coercion); null when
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
    /// Wave 1.A: per-request KV-quant override; null = inherit scheduler default.
    kv_quant_override: ?trunk.KVQuantConfig,
    /// Iteration 1: tokenize_ns measured by the request handler before
    /// dispatching here. Surfaced via `timings.tokenize_ms` on the final
    /// usage SSE chunk so streaming clients see the same metric as
    /// non-streaming.
    tokenize_ns: u64,
    thought: ?*const ThoughtResume,
    request_id: u64,
) !void {
    // Vision array ownership: held by this handler on entry, transfers to
    // the slot on submit (slot.deinit frees). Nulled before transfer so
    // the early-return defer is a no-op.
    var ve_local = deferred_media;
    defer if (ve_local) |d| d.deinit();

    const chat_id = nextCompletionId(&server_state.completion_id_counter, nowMs(stream.io));

    const prompt_opened_think = request_arm.promptOpensThink(allocator, tok, prompt_ids);
    const opens_think = prompt_opened_think;
    const reading = generation_stream.replyReading(tok, sampling);

    const stream_mode = request_admission.pickStreamMode(enable_drafter, enable_mtp, lm.dflash != null, request_admission.mtpCapable(lm), sampling);
    if (stream_mode == .drafter) log.info("  drafter=enabled (streaming, block_size={d}) req={d}\n", .{ lm.drafter_block_size, request_id });
    if (stream_mode == .mtp) log.info("  {s}=enabled (streaming, depth={d}) req={d}\n", .{ request_admission.headDrafterName(lm), lm.mtp_depth, request_id });
    request_admission.noteMtpRefused(enable_mtp, request_admission.mtpCapable(lm), sampling);

    const slot_ve_s = ve_local;
    ve_local = null;
    const sch = server_state.global_scheduler.?;
    var submitted = try stream_pump.submitStreamSlot(sch, tok, .{
        .request_id = request_id,
        .model = lm,
        .prompt_ids = prompt_ids,
        .full_prompt = prompt_ids,
        .cached_tokens = 0,
        .has_tools = has_tools,
        .enable_thinking = enable_thinking,
        .sampling = sampling,
        .eos_token_ids = eos_token_ids,
        .max_tokens = max_tokens,
        .timeout_ns = request_admission.getTimeoutNs(),
        .enable_drafter = stream_mode == .drafter,
        .dflash = if (stream_mode == .drafter) lm.dflash else null,
        .drafter_block_size = lm.drafter_block_size,
        .allow_batch_mtp = allow_batch_mtp,
        .enable_mtp = stream_mode == .mtp,
        .mtp = if (stream_mode == .mtp) lm.mtp else null,
        .mtp_depth = lm.mtp_depth,
        .return_progress = return_progress,
        .deferred_media = slot_ve_s,
        .vision_key = prefix_cache_mod.chainKey(media_chain),
        .media_chain = media_chain,
        .session_tag = stream.session_tag,
        .ablation = stream.ablation,
        .cache_key = cache_key,
        .kv_quant_config = kv_quant_override,
    }, stream_mode, eos_token_ids, thought);
    defer submitted.deinit(allocator, sch);

    try http_conn.sendSseHeaders(stream, "chat.completions", http.SSE_ALLOW_HEADERS_DEFAULT);
    try sendSSEChunk(allocator, stream, chat_id, model_name, .{ .role = "assistant", .content = "" }, null, null, null);

    const progress_fallback: usize = prompt_ids.len;
    var progress_sent: ?PrefillNumbers = null;
    var progress_sent_at: i64 = 0;
    var progress_window = false;
    if (return_progress) {
        try sendSSEProgressChunk(allocator, stream, chat_id, model_name, progress_fallback, 0, 0, 0);
        progress_sent = .{ .total = progress_fallback, .cache = 0, .processed = 0, .time_ms = 0 };
        progress_sent_at = nowMsMonotonic(stream.io);
    }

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
        .stop_sequences = stop_sequences,
        .capture_delivered_reasoning = include_usage,
    });
    defer rs.deinit(allocator);

    const ChatSink = struct {
        allocator: std.mem.Allocator,
        stream: *Conn,
        chat_id: i64,
        model_name: []const u8,
        rs: *const reply_stream.ReplyStream,
        progress_fallback: usize,
        progress_sent: *?PrefillNumbers,
        progress_sent_at: *i64,
        progress_window: *bool,

        pub fn emitEvents(self: *@This(), evs: []const reply_stream.Event) !void {
            for (evs) |ev| switch (ev) {
                .reasoning_delta => |d| {
                    try sendSSEChunk(self.allocator, self.stream, self.chat_id, self.model_name, .{ .role = null, .content = null, .reasoning_content = d }, null, null, null);
                },
                .content_delta => |d| {
                    try sendSSEChunk(self.allocator, self.stream, self.chat_id, self.model_name, .{ .role = null, .content = d }, null, null, null);
                },
                .tool_beat => |tb| {
                    const delta = try tool_progress.chatBeat(self.allocator, &self.rs.tool_stream, tb.beat);
                    defer self.allocator.free(delta);
                    try sendSSEChunk(self.allocator, self.stream, self.chat_id, self.model_name, .{ .role = null, .content = null, .tool_calls_json = delta }, null, null, null);
                },
                .reasoning_close => {},
                .budget_exhausted => log.info("  reasoning budget exhausted ({d})\n", .{self.rs.cfg.surface_budget}),
            };
        }

        pub fn onIdleProgress(self: *@This(), slot: *const scheduler_mod.Slot) !bool {
            if (self.progress_sent.*) |sent| {
                const n = PrefillNumbers.of(slot, self.progress_fallback);
                if (n.movedFrom(sent)) {
                    const now = nowMsMonotonic(self.stream.io);
                    if (!self.progress_window.* or now - self.progress_sent_at.* >= generation_stream.PROGRESS_INTERVAL_MS) {
                        try sendSSEProgressChunk(self.allocator, self.stream, self.chat_id, self.model_name, n.total, n.cache, n.processed, n.time_ms);
                        self.progress_sent.* = n;
                        self.progress_sent_at.* = now;
                        self.progress_window.* = true;
                    }
                    return true;
                }
            }
            return false;
        }

        pub fn onTokenProgress(self: *@This(), slot: *const scheduler_mod.Slot) !void {
            if (self.progress_sent.*) |sent| {
                const fin = PrefillNumbers.finalOf(slot, self.progress_fallback);
                if (sent.processed != fin.processed or sent.total != fin.total) {
                    try sendSSEProgressChunk(self.allocator, self.stream, self.chat_id, self.model_name, fin.total, fin.cache, fin.processed, fin.time_ms);
                    self.progress_sent.* = fin;
                    self.progress_sent_at.* = nowMsMonotonic(self.stream.io);
                }
            }
        }
    };

    var sink = ChatSink{
        .allocator = allocator,
        .stream = stream,
        .chat_id = chat_id,
        .model_name = model_name,
        .rs = &rs,
        .progress_fallback = progress_fallback,
        .progress_sent = &progress_sent,
        .progress_sent_at = &progress_sent_at,
        .progress_window = &progress_window,
    };

    var pr = try stream_pump.run(allocator, stream, &submitted.ts, &rs, .{
        .request_id = request_id,
        .tok = tok,
        .sch = sch,
        .keepalive_style = .sse_comment,
        .capture_token_ids = include_usage,
    }, &sink);
    defer pr.deinit(allocator);

    var finish_reason = pr.finish_reason;
    var declined_field: []const u8 = "";
    defer allocator.free(declined_field);

    if (has_tools and !pr.client_gone) {
        var gs = try rs.settleGated(allocator, tok, pr.stop_matched, finish_reason, pr.finish_details);
        defer gs.deinit(allocator);
        try sink.emitEvents(gs.events);
        finish_reason = gs.finish_reason;
        const declined = if (gs.settled) |s| s.declined else null;
        declined_field = try reply_mod.detailsField(allocator, "finish_details", declined, "");
        if (gs.settled) |s| if (s.reply) |tool_reply| {
            for (tool_reply.calls, 0..) |tc, i| {
                const first_delta = try tool_progress.chatEnd(allocator, stream.io, &rs.tool_stream, i, tc);
                defer allocator.free(first_delta);
                try sendSSEChunk(allocator, stream, chat_id, model_name, .{ .role = null, .content = null, .tool_calls_json = first_delta }, null, null, null);
            }
        };
        try endCutCall(allocator, stream, chat_id, model_name, &rs.tool_stream);
    }

    const total_prompt = pr.prompt_tokens;
    if (!pr.client_gone) {
        try sendSSEChunk(allocator, stream, chat_id, model_name, .{ .role = null, .content = null }, .{ .reason = finish_reason, .details = pr.finish_details, .declined_field = if (declined_field.len > 0) declined_field else null }, null, null);

        if (include_usage) {
            const details = try generation_stream.formatReasoningDetails(allocator, tok, reading, opens_think, pr.generated_ids.items, rs.delivered_reasoning.items);
            defer allocator.free(details);
            const usage_json = try generation_stream.formatChatUsage(allocator, total_prompt, pr.completion_tokens, pr.cached_tokens, details);
            defer allocator.free(usage_json);
            const timings_obj = try generation_stream.formatTimingsObject(allocator, total_prompt, pr.cached_tokens, pr.completion_tokens, pr.prefill_ns, pr.decode_ns, tokenize_ns);
            defer allocator.free(timings_obj);
            const timings_opt: ?[]const u8 = if (timings_obj.len > 0) timings_obj else null;
            try sendSSEUsageChunk(allocator, stream, chat_id, model_name, usage_json, timings_opt);
        }

        http.logHttpSseData("[DONE]");
        try stream.writeAll("data: [DONE]\n\n");
    }

    var perf_buf: [160]u8 = undefined;
    const perf = generation_stream.formatPerfBracket(&perf_buf, pr.prompt_tokens, pr.cached_tokens, pr.completion_tokens, pr.prefill_ns, pr.decode_ns);
    log.info("  <- {d}+{d} tokens streamed [{s}] [{s}] req={d}\n", .{
        total_prompt, pr.completion_tokens, perf, finish_reason,
        request_id,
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

/// Reserve once via `std.Io.Writer.writableSlice` and copy every slice in a single pass.
/// Safe on `std.Io.Writer.Allocating` (which grows on `rebase`).
inline fn writeParts(w: *std.Io.Writer, parts: anytype) std.Io.Writer.Error!void {
    var total: usize = 0;
    inline for (parts) |part| total += part.len;
    const dst = try w.writableSlice(total);
    var pos: usize = 0;
    inline for (parts) |part| {
        @memcpy(dst[pos..][0..part.len], part);
        pos += part.len;
    }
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
    var id_buf: [24]u8 = undefined;
    var created_buf: [24]u8 = undefined;
    const id_str = std.fmt.bufPrint(&id_buf, "{d}", .{chat_id}) catch unreachable;
    const created_str = std.fmt.bufPrint(&created_buf, "{d}", .{created}) catch unreachable;
    try writeParts(w, .{
        "{\"id\":\"chatcmpl-",
        id_str,
        "\",\"object\":\"chat.completion.chunk\",\"created\":",
        created_str,
        ",\"model\":\"",
        model_name,
        "\",\"system_fingerprint\":\"sushi\",\"choices\":[{\"index\":0,\"delta\":{",
    });

    var need_comma = false;
    if (delta.role) |role| {
        try writeParts(w, .{ "\"role\":\"", role, "\"" });
        need_comma = true;
    }

    if (delta.content) |content| {
        try w.writeAll(if (need_comma) ",\"content\":" else "\"content\":");
        try json_text.writeGenerated(w, scratch, content);
        need_comma = true;
    }

    if (delta.reasoning_content) |reasoning| {
        try w.writeAll(if (need_comma) ",\"reasoning_content\":" else "\"reasoning_content\":");
        try json_text.writeGenerated(w, scratch, reasoning);
        need_comma = true;
    }

    if (delta.tool_calls_json) |tc_json| {
        try writeParts(w, .{ if (need_comma) ",\"tool_calls\":" else "\"tool_calls\":", tc_json });
    }

    // Fast path for the hot per-token streaming chunk (no finish, no usage, no timings).
    if (finish == null and usage_json == null and timings_json == null) {
        @branchHint(.likely);
        try w.writeAll("},\"finish_reason\":null}],\"usage\":null}");
        return;
    }

    // finish_reason always carries finish_details beside it.
    try w.writeAll("},\"finish_reason\":");
    if (finish) |f| {
        const fd_str = f.declined_field orelse request_arm.finishDetailsField(f.reason, f.details);
        if (f.reason.len + 2 <= 64) {
            try writeParts(w, .{ "\"", f.reason, "\"", fd_str });
        } else {
            try writeParts(w, .{ "null", fd_str });
        }
    } else {
        try w.writeAll("null");
    }

    const usage = usage_json orelse "null";
    if (timings_json) |t| {
        try writeParts(w, .{ "}],\"usage\":", usage, ",\"timings\":", t, "}" });
    } else {
        try writeParts(w, .{ "}],\"usage\":", usage, "}" });
    }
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
    const shipped = shipped_opt orelse chunk;

    http.logHttpSseData(shipped);
    try stream.writeAllNoFlush("data: ");
    try stream.writeAllNoFlush(shipped);
    try stream.writeAllNoFlush("\n\n");
    try stream.flush();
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

    out.writer.print(
        \\{{"id":"chatcmpl-{d}","object":"chat.completion.chunk","created":{d},"model":"{s}","system_fingerprint":"sushi","choices":[{{"index":0,"delta":{{"role":"assistant","content":null}},"finish_reason":null}}],"usage":null,"prompt_progress":{{"total":{d},"cache":{d},"processed":{d},"time_ms":{d}}}}}
    , .{ chat_id, nowSecs(stream.io), model_name, total, cache, processed, time_ms }) catch return error.OutOfMemory;
    const chunk = out.written();
    http.logHttpSseData(chunk);
    try stream.writeAllNoFlush("data: ");
    try stream.writeAllNoFlush(chunk);
    try stream.writeAllNoFlush("\n\n");
    try stream.flush();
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
            var id_buf: [24]u8 = undefined;
            var created_buf: [24]u8 = undefined;
            const id_str = std.fmt.bufPrint(&id_buf, "{d}", .{id}) catch unreachable;
            const created_str = std.fmt.bufPrint(&created_buf, "{d}", .{created}) catch unreachable;
            try writeParts(w, .{
                "{\"id\":\"chatcmpl-",
                id_str,
                "\",\"object\":\"chat.completion.chunk\",\"created\":",
                created_str,
                ",\"model\":\"",
                model,
                "\",\"system_fingerprint\":\"sushi\",\"choices\":[],\"usage\":",
                usage,
            });
            if (timings) |t| {
                try writeParts(w, .{ ",\"timings\":", t, "}" });
            } else {
                (try w.writableArray(1)).* = "}".*;
            }
        }
    }).write(&out.writer, chat_id, nowSecs(stream.io), model_name, usage_json, timings_json) catch return error.OutOfMemory;

    const chunk = out.written();
    const shipped_opt: ?[]u8 = if (stream.effort_notice_json != null)
        try request_policy.withEffortNoticeJson(allocator, chunk, stream.effort_notice_json)
    else
        null;
    defer if (shipped_opt) |s| allocator.free(s);
    const shipped = shipped_opt orelse chunk;

    http.logHttpSseData(shipped);
    try stream.writeAllNoFlush("data: ");
    try stream.writeAllNoFlush(shipped);
    try stream.writeAllNoFlush("\n\n");
    try stream.flush();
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
    handleStreamingGeneration(
        a,
        &conn,
        &lm,
        &tok,
        &prompt,
        8,
        .{},
        &eos,
        &.{},
        "m",
        false,
        true,
        false,
        null,
        false,
        false,
        -1,
        false,
        false,
        false,
        null,
        &.{},
        0,
        null,
        0,
        null,
        7,
    ) catch |e| {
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
        handleStreamingGeneration(a, &conn, &lm, &tok, &prompt, 32, .{}, &eos, &.{}, "m", true, false, false, null, true, true, -1, false, false, false, null, &.{}, 0, null, 0, null, 101) catch |err| {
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
        handleStreamingGeneration(a, &conn, &lm, &tok, &prompt, 64, .{}, &eos, &.{}, "m", false, false, true, tools, true, true, -1, false, false, false, null, &.{}, 0, null, 0, null, 102) catch |err| {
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

    var sv: [2]std.posix.fd_t = undefined;
    try std.testing.expect(std.c.socketpair(1, 1, 0, &sv) == 0);
    defer _ = std.c.close(sv[1]);
    var conn: Conn = undefined;
    Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, std.testing.io);
    const prompt = [_]u32{ 'h', 'i' };
    const eos = [_]u32{eos_id};
    var driver = Driver{ .sch = &sch, .tokens = seq.items };
    const th = try std.Thread.spawn(.{}, Driver.run, .{&driver});
    handleStreamingGeneration(a, &conn, &lm, &tok, &prompt, 64, .{}, &eos, &.{}, "m", false, false, true, tools, true, false, -1, false, false, false, null, &.{}, 0, null, 0, null, 103) catch |err| {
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
    try tok.vocab.put("<think>", think_id);
    try tok.id_to_token.put(think_id, "<think>");
    try tok.vocab.put("cdefg</think>", cdefg_close_id);
    try tok.id_to_token.put(cdefg_close_id, "cdefg</think>");
    try tok.vocab.put("cdefg", cdefg_id);
    try tok.id_to_token.put(cdefg_id, "cdefg");

    var cfg = model_mod.ModelConfig{ .num_hidden_layers = 0 };
    var chat_cfg = chat_mod.ChatConfig{ .chat_template = "", .bos_token = null, .eos_token = "<|im_end|>", .add_bos_token = false, .allocator = a };
    var lm: LoadedModel = undefined;
    lm.id = "";
    lm.path = "";
    lm.config = &cfg;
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
        handleStreamingGeneration(a, &conn, &lm, &tok, &prompt, 64, .{}, &eos, &.{}, "m", false, false, true, null, true, true, 3, false, false, false, null, &.{}, 0, null, 0, null, 104) catch |err| {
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
        handleStreamingGeneration(a, &conn, &lm, &tok, &prompt, 64, .{}, &eos, &.{}, "m", false, false, true, null, true, true, 3, false, false, false, null, &.{}, 0, null, 0, null, 105) catch |err| {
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
    const seq = [_]u32{ think_id, 'a', 'b', close_id, 'o', 'k' };
    for ([_]bool{ true, false }, 0..) |thinking_flag, idx| {
        var sv: [2]std.posix.fd_t = undefined;
        try std.testing.expect(std.c.socketpair(1, 1, 0, &sv) == 0);
        defer _ = std.c.close(sv[1]);
        var conn: Conn = undefined;
        Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, std.testing.io);
        var driver = Driver{ .sch = &sch, .tokens = &seq };
        const th = try std.Thread.spawn(.{}, Driver.run, .{&driver});
        handleNonStreamingGeneration(a, &conn, &lm, &tok, &prompt, 64, .{}, &eos, &.{}, "m", false, null, true, thinking_flag, 0, false, false, false, null, &.{}, 0, null, 0, null, @intCast(106 + idx)) catch |err| {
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
    lm.dflash = null;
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
    const prev_sch = server_state.global_scheduler;
    server_state.global_scheduler = &sch;
    defer server_state.global_scheduler = prev_sch;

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
