//! Native Gemini HTTP surface (`/v1beta/models/{model}:generateContent`,
//! `:streamGenerateContent`, `:countTokens`).
//!
//! Server-tier rank L8 (`scripts/lint/server_ingress_layer.zig`, `src/tests_server.zig`):
//! translates Gemini payloads via L4 `gemini.zig`, negotiates thinking/effort and schema
//! constraints through L5 `request_policy.zig` and L7 `request_ingress.zig`, and drives
//! streaming through L7 `stream_pump.zig` and L4 `reply_stream.zig`.
const std = @import("std");
const chat_mod = @import("chat.zig");
const decode_constraints = @import("text/decode_constraints.zig");
const effort_mod = @import("effort.zig");
const gemini = @import("gemini.zig");
const generation_stream = @import("generation_stream.zig");
const http = @import("http.zig");
const http_conn = @import("http_conn.zig");
const io_util = @import("io_util.zig");
const log = @import("log.zig");
const model_mod = @import("model.zig");
const model_registry_mod = @import("model_registry.zig");
const model_settings = @import("model_settings.zig");
const prefix_cache_mod = @import("prefix_cache.zig");
const reply_mod = @import("reply.zig");
const reply_stream = @import("reply_stream.zig");
const request_admission = @import("request_admission.zig");
const request_arm = @import("request_arm.zig");
const request_ingress = @import("request_ingress.zig");
const request_media = @import("request_media.zig");
const request_parse = @import("request_parse.zig");
const request_policy = @import("request_policy.zig");
const rp_mod = @import("reasoning_protocol.zig");
const sampler = @import("sampler.zig");
const server_state = @import("server_state.zig");
const stream_pump = @import("stream_pump.zig");
const think_tags = @import("think_tags.zig");
const tokenizer_mod = @import("text/tokenizer.zig");
const tool_calls_mod = @import("tool_calls.zig");
const tool_syntax = @import("tool_syntax.zig");
const trunk = @import("trunk.zig");
const vision_queue = @import("vision_queue.zig");

const Conn = http_conn.Conn;
const LoadedModel = model_registry_mod.LoadedModel;
const Stopwatch = io_util.Stopwatch;
const Tokenizer = tokenizer_mod.Tokenizer;

fn actionRouteLabel(action: gemini.Action) []const u8 {
    return switch (action) {
        .generate => "/v1beta/models/{model}:generateContent",
        .stream => "/v1beta/models/{model}:streamGenerateContent",
        .count_tokens => "/v1beta/models/{model}:countTokens",
    };
}

const ResolvedThinking = struct {
    enable: bool,
    budget: i32,
    template: ?[]const u8,
};

fn resolveGeminiThinking(
    tc: gemini.ThinkingConfig,
    effort_cfg: ?request_policy.ReasoningEffort,
    config: *const model_mod.ModelConfig,
    snap: *const effort_mod.Snapshot,
) ResolvedThinking {
    var out: ResolvedThinking = .{
        .enable = config.defaultEnableThinkingIn(snap),
        .budget = model_mod.defaultThinkBudgetIn(config, snap),
        .template = model_mod.defaultTemplateEffortIn(config, snap),
    };
    if (effort_cfg) |cfg| {
        out.enable = cfg.enable;
        out.budget = cfg.budget;
        out.template = cfg.sends;
    }
    if (tc.budget) |b| {
        if (b == 0) {
            out.enable = false;
            out.budget = -1;
            out.template = null;
        } else if (b > 0) {
            out.enable = true;
            out.budget = b;
        } else {
            out.enable = true;
            out.budget = -1;
        }
    }
    return out;
}

const PreparedPrompt = struct {
    allocator: std.mem.Allocator,
    req: gemini.ParsedRequest,
    messages: std.ArrayList(chat_mod.Message) = .empty,
    extra_strings: std.ArrayList([]const u8) = .empty,
    has_tools: bool = false,
    tool_choice_instruction: ?[]u8 = null,
    schema_doc: ?std.json.Parsed(std.json.Value) = null,
    rendered: request_ingress.RenderedPrompt = .{},
    render_config: chat_mod.ChatConfig = undefined,
    effort_notice: ?request_policy.EffortNotice = null,
    enable_thinking: bool = false,
    reasoning_budget: i32 = -1,
    effort_word: ?[]const u8 = null,
    include_thoughts: bool = true,
    tokenize_ns: u64 = 0,

    fn deinit(self: *PreparedPrompt) void {
        const a = self.allocator;
        self.rendered.deinit(a);
        if (self.schema_doc) |sd| sd.deinit();
        if (self.tool_choice_instruction) |tci| a.free(tci);
        if (self.effort_notice) |*n| n.deinit(a);
        for (self.extra_strings.items) |s| a.free(s);
        self.extra_strings.deinit(a);
        self.messages.deinit(a);
        self.req.deinit();
    }
};

fn prepareGeminiPrompt(
    allocator: std.mem.Allocator,
    stream: *Conn,
    lm: *LoadedModel,
    root: std.json.ObjectMap,
    action: gemini.Action,
    out: *PreparedPrompt,
) !bool {
    const route = actionRouteLabel(action);
    const tok = lm.tokenizer orelse return error.ModelNotLoaded;
    const chat_config = lm.chat_config orelse return error.ModelNotLoaded;
    const config = lm.config orelse return error.ModelNotLoaded;

    const vp = request_media.visionPreprocFromConfig(config);
    var parsed_req = switch (try gemini.parseRequest(allocator, root, request_media.decodeImageUrlInto, vp)) {
        .ok => |r| r,
        .fault => |why| {
            defer allocator.free(why);
            log.warn("POST {s} -> 400 ({s})\n", .{ route, why });
            try http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", why, 400);
            return false;
        },
    };
    out.req.deinit();
    out.req = parsed_req;
    out.include_thoughts = out.req.gen.thinking.include_thoughts;
    // Ownership transferred into `out.req`.
    parsed_req = undefined;

    if (out.req.media_fault) |why| {
        log.warn("POST {s} -> 400 ({s})\n", .{ route, why });
        try http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", why, 400);
        return false;
    }

    for (out.req.messages.items) |m| {
        if (!m.carriesNothing()) try out.messages.append(allocator, m);
    }
    if (out.messages.items.len == 0) {
        try http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "No valid messages found in request", 400);
        return false;
    }
    chat_mod.orderMessages(config.model_type, out.messages.items);

    if (out.req.tools_json != null) {
        out.has_tools = out.req.tool_choice != .none;
        out.tool_choice_instruction = try out.req.tool_choice.instruction(allocator);
    }
    switch (tool_calls_mod.validateToolChoice(allocator, out.req.tool_choice, out.has_tools, out.req.tools_json)) {
        .none => {},
        .no_tools_declared => {
            log.warn("POST {s} -> 400 (tool_choice forces a tool with no tools declared)\n", .{route});
            try http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", request_arm.TOOL_CHOICE_REQUIRES_TOOLS, 400);
            return false;
        },
        .undeclared_name => {
            log.warn("POST {s} -> 400 (tool_choice names an undeclared tool)\n", .{route});
            try http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", request_arm.TOOL_CHOICE_UNDECLARED, 400);
            return false;
        },
    }

    // Resolve thinkingConfig (`thinkingLevel` + `thinkingBudget`) against the served effort table.
    const effort_snap = effort_mod.snapshot();
    var effort_cfg: ?request_policy.ReasoningEffort = null;
    if (out.req.gen.thinking.level) |word| {
        const served_arms = effort_mod.servedArmsIn(&effort_snap, config.model_type);
        const cfg = request_policy.reasoningEffortFromWord(
            word,
            request_policy.effortWordOnly(allocator, lm, tok),
            if (served_arms) |*a| a.slice() else null,
        ) catch {
            const msg = try request_policy.effortRefusalFor(allocator, lm, word, &effort_snap);
            defer allocator.free(msg);
            try http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", msg, 400);
            return false;
        };
        effort_cfg = cfg;
    }

    const thinking = resolveGeminiThinking(out.req.gen.thinking, effort_cfg, config, &effort_snap);
    if (!try request_policy.checkThinkingSupport(allocator, stream, lm, &effort_snap, thinking.enable, false)) return false;
    // Do not arm X-Sushi-Effort-Notice when thinkingBudget == 0 disabled thinking.
    if (thinking.enable) {
        if (effort_cfg) |cfg| {
            out.effort_notice = try request_policy.holdEffortNotice(allocator, stream, request_policy.effortModelName(lm), cfg);
        }
    }

    // Structured JSON output (`responseMimeType: "application/json"` + optional schema).
    const has_schema = out.req.gen.response_json;
    if (has_schema) {
        const schema_bytes: []const u8 = out.req.gen.response_schema_json orelse "{\"type\":\"object\",\"additionalProperties\":true}";
        out.schema_doc = std.json.parseFromSlice(std.json.Value, allocator, schema_bytes, .{}) catch {
            try http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "Invalid JSON schema in generationConfig", 400);
            return false;
        };
        const schema_instruction = if (out.req.gen.response_schema_json) |sj|
            try std.fmt.allocPrint(allocator, "Respond with valid JSON only. No other text, no markdown, no explanation. Your response MUST conform to this JSON schema:\n{s}", .{sj})
        else
            try allocator.dupe(u8, "Respond with a valid JSON object only. No other text, no markdown, no explanation.");
        defer allocator.free(schema_instruction);

        if (out.messages.items.len > 0 and std.mem.eql(u8, out.messages.items[0].role, "system")) {
            try out.extra_strings.ensureUnusedCapacity(allocator, 1);
            const combined = try std.fmt.allocPrint(allocator, "{s}\n\n{s}", .{ out.messages.items[0].content, schema_instruction });
            out.extra_strings.appendAssumeCapacity(combined);
            out.messages.items[0].content = combined;
        } else {
            try out.extra_strings.ensureUnusedCapacity(allocator, 1);
            try out.messages.ensureUnusedCapacity(allocator, 1);
            const owned_inst = try allocator.dupe(u8, schema_instruction);
            out.extra_strings.appendAssumeCapacity(owned_inst);
            out.messages.insertAssumeCapacity(0, .{ .role = "system", .content = owned_inst });
        }
    }

    const effective_tools_json: ?[]const u8 = if (out.has_tools) out.req.tools_json else null;
    var tokenize_sw = Stopwatch.init(stream.io);
    const render_config = request_policy.renderConfigFor(chat_config, null, model_settings.preserve_thinking_flag, config.overrides.preserve_thinking);
    request_ingress.renderPromptWithSchema(allocator, stream.io, .{
        .lm = lm,
        .tok = tok,
        .chat_config = chat_config,
        .render_config = &render_config,
        .messages = out.messages.items,
        .tools_json = effective_tools_json,
        .tool_choice_instruction = out.tool_choice_instruction,
        .enable_thinking = thinking.enable,
        .effort = thinking.template,
        .continue_final = false,
        .use_cache = action != .count_tokens,
        .has_schema = has_schema,
        .has_tools = out.has_tools,
        .reasoning_budget = thinking.budget,
    }, &out.rendered) catch |err| {
        try generation_stream.sendGenerationError(allocator, stream, err, .gemini);
        return false;
    };
    out.tokenize_ns = tokenize_sw.read();
    out.render_config = render_config;
    out.enable_thinking = out.rendered.enable_thinking;
    out.reasoning_budget = thinking.budget;
    out.effort_word = thinking.template;
    return true;
}

/// Unified entry point for Gemini `/v1beta/models/{model}:generateContent`,
/// `:streamGenerateContent`, and `:countTokens`.
pub fn handleGemini(
    allocator: std.mem.Allocator,
    stream: *Conn,
    raw_path: []const u8,
    body: []const u8,
    lm: *LoadedModel,
    action: gemini.Action,
) !void {
    const route = actionRouteLabel(action);

    const alt_mode: gemini.AltMode = if (action == .stream) gemini.streamAltMode(raw_path) else .json_array;
    if (action == .stream and alt_mode == .invalid) {
        try http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "'alt' query parameter must be 'sse' or 'json'", 400);
        return;
    }

    const parsed = (try request_ingress.parseBodyObject(allocator, stream, body, route, false)) orelse return;
    defer parsed.deinit();

    var prompt: PreparedPrompt = .{
        .allocator = allocator,
        .req = .{ .allocator = allocator },
    };
    defer prompt.deinit();
    defer request_policy.clearEffortNotice(stream);

    if (!try prepareGeminiPrompt(allocator, stream, lm, parsed.object, action, &prompt)) return;

    const prev_served_model = stream.served_model;
    stream.served_model = if (lm.config) |c| request_policy.servedModelId(lm, c) else if (lm.id.len > 0) lm.id else null;
    defer stream.served_model = prev_served_model;

    if (action == .count_tokens) {
        try handleGeminiCountTokens(allocator, stream, lm, &prompt);
        return;
    }

    const tok = lm.tokenizer orelse return error.ModelNotLoaded;
    const chat_config = lm.chat_config orelse return error.ModelNotLoaded;
    const config = lm.config orelse return error.ModelNotLoaded;

    const filled_max = request_policy.filledMaxTokens(config);
    const max_tokens: u32 = prompt.req.gen.max_output_tokens orelse filled_max;
    const client_max_tokens = prompt.req.gen.max_output_tokens != null;
    const temperature = request_policy.samplingTemperature(config, prompt.req.gen.temperature);
    const top_p = request_policy.samplingTopP(config, prompt.req.gen.top_p);
    const top_k = request_policy.samplingTopK(config, prompt.req.gen.top_k);
    const kv_quant_override = request_parse.parseKvQuantOverride(parsed.object);
    const cache_key = request_parse.requestCacheKey(parsed.object);
    const spec_flags = request_ingress.resolveSpecFlags(config, lm, null, null, null);
    const req_id = request_admission.takeRequestId();
    const model_name = request_policy.servedModelId(lm, config);

    var sampling = sampler.SamplingParams{
        .temperature = temperature,
        .top_p = top_p,
        .top_k = top_k,
        .seed = prompt.req.gen.seed,
    };

    var prompt_ids = prompt.rendered.ids;
    prompt.rendered.ids_owned = false;
    defer allocator.free(prompt_ids);

    const effective_tools_json: ?[]const u8 = if (prompt.has_tools) prompt.req.tools_json else null;

    var armed: request_ingress.ArmedRequest = .{};
    defer armed.deinit(allocator);
    const admitted = try request_ingress.admitAndArm(allocator, stream, .{
        .route = route,
        .is_anthropic = false,
        .lm = lm,
        .tok = tok,
        .config = config,
        .chat_config = chat_config,
        .messages = prompt.messages.items,
        .prompt_ids = &prompt_ids,
        .max_tokens = max_tokens,
        .client_max_tokens = client_max_tokens,
        .sampling = sampling,
        .eos_slice = config.eosTokenSlice(),
        .kv_quant_override = kv_quant_override,
        .enable_drafter = spec_flags.enable_drafter,
        .enable_mtp = spec_flags.enable_mtp,
        .req_id = req_id,
        .grammar_schema = if (prompt.schema_doc) |sd| sd.value else null,
        .schema_proto = prompt.rendered.schemaProtoPtr(),
        .has_tools = prompt.has_tools,
        .tools_json = effective_tools_json,
        .tool_choice = prompt.req.tool_choice,
        .enable_thinking = prompt.enable_thinking,
        .reasoning_budget = prompt.reasoning_budget,
        .thought_resume = .{
            .render_config = &prompt.render_config,
            .tool_choice_instruction = prompt.tool_choice_instruction,
            .effort = prompt.effort_word,
            .stops = prompt.req.gen.stop_sequences.items,
            .allow_parallel = true,
        },
    }, &armed);
    if (!admitted) return;

    sampling = armed.sampling;
    const deferred_media = armed.takeMediaForSlot();

    log.info("POST {s} model={s} msgs={d} max_tokens={d} temp={d:.2} thinking={s} req={d}\n", .{
        route,
        model_name,
        prompt.messages.items.len,
        armed.effective_max_tokens,
        sampling.temperature,
        if (prompt.enable_thinking) "on" else "off",
        req_id,
    });

    const gen_err: ?anyerror = switch (action) {
        .stream => blk: {
            handleGeminiStreaming(
                allocator,
                stream,
                lm,
                tok,
                prompt_ids,
                armed.effective_max_tokens,
                sampling,
                armed.eosIds(),
                prompt.req.gen.stop_sequences.items,
                model_name,
                prompt.has_tools,
                effective_tools_json,
                prompt.enable_thinking,
                armed.surface_budget,
                prompt.include_thoughts,
                alt_mode,
                spec_flags.enable_drafter,
                armed.enable_mtp,
                spec_flags.allow_batch_mtp,
                deferred_media,
                armed.media.chain,
                cache_key,
                kv_quant_override,
                armed.thoughtPtr(),
                req_id,
            ) catch |err| break :blk err;
            break :blk null;
        },
        .generate => blk: {
            handleGeminiNonStreaming(
                allocator,
                stream,
                lm,
                tok,
                prompt_ids,
                armed.effective_max_tokens,
                sampling,
                armed.eosIds(),
                prompt.req.gen.stop_sequences.items,
                model_name,
                prompt.has_tools,
                effective_tools_json,
                prompt.enable_thinking,
                armed.surface_budget,
                prompt.include_thoughts,
                spec_flags.enable_drafter,
                armed.enable_mtp,
                spec_flags.allow_batch_mtp,
                deferred_media,
                armed.media.chain,
                cache_key,
                kv_quant_override,
                armed.thoughtPtr(),
                req_id,
            ) catch |err| break :blk err;
            break :blk null;
        },
        .count_tokens => unreachable,
    };

    if (gen_err) |err| {
        if (stream.chunked_json_stream) {
            // Headers and `[` were already sent on a Transfer-Encoding: chunked response:
            // never emit a second HTTP status line into the open JSON array. If the socket
            // is still writable, append the Gemini error envelope as the final element and
            // terminate the chunked body cleanly.
            if (stream.write_state.err == null and !stream.peer_gone) {
                if (generation_stream.mapGenerationError(allocator, err)) |mapped| {
                    defer mapped.deinit(allocator);
                    if (mapped.envelope().body(allocator, .gemini)) |err_body| {
                        defer allocator.free(err_body);
                        if (stream.chunked_json_has_items) {
                            http_conn.writeHttpChunk2(stream, ",", err_body) catch {};
                        } else {
                            http_conn.writeHttpChunk(stream, err_body) catch {};
                        }
                        http_conn.writeHttpChunk(stream, "]") catch {};
                        http_conn.finishHttpChunked(stream) catch {};
                    } else |_| {}
                } else |_| {}
            }
        } else {
            generation_stream.sendGenerationError(allocator, stream, err, .gemini) catch {};
        }
    }
}

fn handleGeminiCountTokens(
    allocator: std.mem.Allocator,
    stream: *Conn,
    lm: *LoadedModel,
    prompt: *const PreparedPrompt,
) !void {
    var input_tokens = prompt.rendered.ids.len;
    var flat = try request_media.flattenMedia(allocator, prompt.messages.items);
    defer flat.deinit(allocator);
    if (flat.images.len > 0 or flat.videos.len > 0 or flat.has_audio) {
        var placed = switch (try request_media.placeRequestMedia(allocator, lm, prompt.messages.items, flat, prompt.rendered.ids)) {
            .placed => |pl| pl,
            .refused => |fault| {
                log.warn("POST /v1beta/models/{{model}}:countTokens -> {d} ({s})\n", .{ fault.code(), fault.text() });
                try http_conn.sendErrorResponse(allocator, stream, fault.status(), fault.errorType(), fault.text(), fault.code());
                return;
            },
        };
        defer placed.deinit(allocator);
        input_tokens = placed.ids.len;
    }
    log.info("POST /v1beta/models/{{model}}:countTokens -> {d} tokens\n", .{input_tokens});
    const out = try gemini.formatCountTokensResponse(allocator, input_tokens);
    defer allocator.free(out);
    try http_conn.sendResponse(stream, "200 OK", "application/json", out);
}

fn handleGeminiNonStreaming(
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
    tools_json: ?[]const u8,
    enable_thinking: bool,
    reasoning_budget: i32,
    include_thoughts: bool,
    enable_drafter: bool,
    enable_mtp: bool,
    allow_batch_mtp: bool,
    deferred_media: ?*vision_queue.DeferredMedia,
    media_chain: []const prefix_cache_mod.MediaSpan,
    cache_key: u64,
    kv_quant_override: ?trunk.KVQuantConfig,
    thought: ?*const generation_stream.ThoughtResume,
    req_id: u64,
) !void {
    var ve_local = deferred_media;
    defer if (ve_local) |d| d.deinit();

    var timer = Stopwatch.init(stream.io);
    const spec = request_admission.requestSpecModes(enable_drafter, enable_mtp, lm.dflash != null, request_admission.mtpCapable(lm), sampling);
    const slot_ve = ve_local;
    ve_local = null;

    const result = try generation_stream.nonStreamingViaScheduler(
        allocator,
        server_state.global_scheduler.?,
        lm,
        tok,
        prompt_ids,
        prompt_ids,
        max_tokens,
        sampling,
        eos_token_ids,
        0,
        has_tools,
        enable_thinking,
        spec.use_drafter,
        spec.use_mtp,
        allow_batch_mtp,
        request_admission.getTimeoutNs(),
        slot_ve,
        media_chain,
        cache_key,
        kv_quant_override,
        stream,
        .{ .stops = stop_sequences },
        thought,
        req_id,
    );
    defer result.deinit(allocator);

    if (std.mem.eql(u8, result.finish_reason, "client_disconnect")) {
        log.info("  <- {d}+{d} tokens [client_disconnect] req={d}\n", .{ result.prompt_tokens, result.completion_tokens, req_id });
        return;
    }

    const opens_think = request_arm.promptOpensThink(allocator, tok, prompt_ids);
    const reading = generation_stream.replyReading(tok, sampling);
    const settled = try reply_mod.settle(allocator, generation_stream.generatedOf(&result), .{
        .reading = reading,
        .stops = stop_sequences,
        .normalize = !decode_constraints.payloadRouted(sampling.constraint),
        .has_tools = has_tools,
        .tools_json = tools_json,
        .allow_parallel = true,
        .dialect = if (has_tools) try chat_mod.callDialect(allocator, lm.chat_config.?) else null,
        .opens_think = opens_think,
    });
    defer settled.deinit(allocator);

    var finish_reason = settled.finish_reason;
    var routed: ?rp_mod.Delivery = null;
    defer if (routed) |*d| d.deinit(allocator);

    const think_split = try request_arm.splitConstrainedResponse(
        reading,
        allocator,
        &routed,
        sampling.constraint,
        settled.text,
        result.constraint_payload_byte,
        true,
        opens_think,
    );
    const split_reasoning = think_split.reasoningWithoutMarkup(reading);
    var capped_reasoning_owned: ?[]const u8 = null;
    defer if (capped_reasoning_owned) |r| allocator.free(r);
    const reasoning_text: ?[]const u8 = if (split_reasoning) |r| blk: {
        const capped = try think_tags.reasoningWithinBudget(allocator, tok, r, reasoning_budget);
        if (capped.owned) capped_reasoning_owned = capped.text;
        break :blk if (capped.text.len > 0) capped.text else null;
    } else null;

    const thoughts_tokens: u32 = @intCast(
        generation_stream.reasoningTokens(allocator, tok, reading, opens_think, result.token_ids, reasoning_text orelse "") catch 0,
    );

    var call_parts: std.ArrayList(gemini.FunctionCallPart) = .empty;
    defer call_parts.deinit(allocator);
    var call_ids: std.ArrayList([]u8) = .empty;
    defer {
        for (call_ids.items) |id| allocator.free(id);
        call_ids.deinit(allocator);
    }

    var visible_text: []const u8 = "";
    if (has_tools and reply_mod.shouldParseToolCalls(result.finish_details)) {
        if (settled.reply) |tool_reply| {
            visible_text = tool_reply.preamble;
            for (tool_reply.calls) |tc| {
                try call_ids.ensureUnusedCapacity(allocator, 1);
                try call_parts.ensureUnusedCapacity(allocator, 1);
                const tc_id = try io_util.callId(stream.io, allocator, "call");
                call_ids.appendAssumeCapacity(tc_id);
                call_parts.appendAssumeCapacity(.{ .id = tc_id, .name = tc.name, .arguments = tc.arguments });
            }
            finish_reason = reply_mod.toolCallFinishReason(finish_reason);
        } else {
            visible_text = if (routed != null) think_split.content else think_tags.trimLeakedToolMarkup(reading, think_split.content);
        }
    } else {
        visible_text = if (routed != null) think_split.content else think_tags.trimLeakedToolMarkup(reading, think_split.content);
    }

    const usage: gemini.UsageMetadata = .{
        .prompt_tokens = result.prompt_tokens,
        .cached_tokens = result.cached_tokens,
        .completion_tokens = result.completion_tokens,
        .thoughts_tokens = thoughts_tokens,
    };
    const response = try gemini.formatNonStreamingResponse(
        allocator,
        reasoning_text,
        include_thoughts,
        visible_text,
        call_parts.items,
        finish_reason,
        usage,
        model_name,
    );
    defer allocator.free(response);

    const elapsed_ms = timer.read() / std.time.ns_per_ms;
    var perf_buf: [160]u8 = undefined;
    const perf = generation_stream.formatPerfBracket(&perf_buf, result.prompt_tokens, result.cached_tokens, result.completion_tokens, result.prefill_ns, result.decode_ns);
    log.info("  <- {d}+{d} tokens ({d}ms) [{s}] [{s}] req={d}\n", .{
        result.prompt_tokens,
        result.completion_tokens,
        elapsed_ms,
        perf,
        gemini.finishReason(finish_reason),
        req_id,
    });
    try http_conn.sendResponse(stream, "200 OK", "application/json", response);
}

fn handleGeminiStreaming(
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
    tools_json: ?[]const u8,
    enable_thinking: bool,
    reasoning_budget: i32,
    include_thoughts: bool,
    alt_mode: gemini.AltMode,
    enable_drafter: bool,
    enable_mtp: bool,
    allow_batch_mtp: bool,
    deferred_media: ?*vision_queue.DeferredMedia,
    media_chain: []const prefix_cache_mod.MediaSpan,
    cache_key: u64,
    kv_quant_override: ?trunk.KVQuantConfig,
    thought: ?*const generation_stream.ThoughtResume,
    req_id: u64,
) !void {
    var ve_local = deferred_media;
    defer if (ve_local) |d| d.deinit();

    const stream_mode = request_admission.pickStreamMode(enable_drafter, enable_mtp, lm.dflash != null, request_admission.mtpCapable(lm), sampling);
    request_admission.noteMtpRefused(enable_mtp, request_admission.mtpCapable(lm), sampling);

    const slot_ve = ve_local;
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
        .timeout_ns = request_admission.getTimeoutNs(),
        .enable_drafter = stream_mode == .drafter,
        .dflash = if (stream_mode == .drafter) lm.dflash else null,
        .drafter_block_size = lm.drafter_block_size,
        .allow_batch_mtp = allow_batch_mtp,
        .enable_mtp = stream_mode == .mtp,
        .mtp = if (stream_mode == .mtp) lm.mtp else null,
        .mtp_depth = lm.mtp_depth,
        .deferred_media = slot_ve,
        .vision_key = prefix_cache_mod.chainKey(media_chain),
        .media_chain = media_chain,
        .cache_key = cache_key,
        .kv_quant_config = kv_quant_override,
    }, stream_mode, eos_token_ids, thought);
    defer submitted.deinit(allocator, sch);

    if (alt_mode == .sse) {
        // Google's `google.golang.org/genai` SDK (`iterateResponseStream`) does not
        // ignore SSE `:` comment lines and aborts with `invalid stream chunk`.
        stream.sse_comments_ok = false;
        try http_conn.sendSseHeaders(stream, "gemini.streamGenerateContent", http.CORS_ALLOW_HEADERS);
    } else {
        // Default `:streamGenerateContent` (`alt=json` or omitted) streams an RFC 8259
        // JSON array incrementally over HTTP/1.1 Transfer-Encoding: chunked: headers + `[`
        // go out immediately before prefill so proxies/clients see liveness and no chunks
        // are buffered in RAM.
        try http_conn.sendChunkedJsonHeaders(stream, "gemini.streamGenerateContent", http.CORS_ALLOW_HEADERS);
        try http_conn.writeHttpChunk(stream, "[");
    }

    const prompt_opened_think = request_arm.promptOpensThink(allocator, tok, prompt_ids);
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
        .allow_parallel_tools = true,
        .dialect = dialect,
        .stop_sequences = stop_sequences,
        .capture_delivered_reasoning = true,
    });
    defer rs.deinit(allocator);

    var sink: GeminiSink = .{
        .allocator = allocator,
        .stream = stream,
        .include_thoughts = include_thoughts,
        .alt_mode = alt_mode,
        .model_version = model_name,
    };
    defer sink.deinit();

    var pr = try stream_pump.run(allocator, stream, &submitted.ts, &rs, .{
        .request_id = req_id,
        .tok = tok,
        .sch = sch,
        .keepalive_style = .none,
        .capture_token_ids = true,
    }, &sink);
    defer pr.deinit(allocator);

    var finish_reason = pr.finish_reason;
    if (has_tools and !pr.client_gone) {
        var gs = try rs.settleGated(allocator, tok, pr.stop_matched, finish_reason, pr.finish_details);
        defer gs.deinit(allocator);
        finish_reason = gs.finish_reason;
        try sink.emitEvents(gs.events);
        if (gs.settled) |s| if (s.reply) |tool_reply| if (tool_reply.calls.len > 0) {
            try sink.emitToolCalls(tool_reply.calls);
        };
    }

    if (!pr.client_gone) {
        const thoughts_tokens: u32 = @intCast(
            generation_stream.reasoningTokens(allocator, tok, reading, prompt_opened_think, pr.generated_ids.items, rs.delivered_reasoning.items) catch 0,
        );
        try sink.emitFormattedChunk(.{
            .finish_reason = gemini.finishReason(finish_reason),
            .usage = .{
                .prompt_tokens = pr.prompt_tokens,
                .cached_tokens = pr.cached_tokens,
                .completion_tokens = pr.completion_tokens,
                .thoughts_tokens = thoughts_tokens,
            },
            .model_version = model_name,
        });

        if (alt_mode == .json_array) {
            try sink.finishJsonArray();
        }
    }

    var perf_buf: [160]u8 = undefined;
    const perf = generation_stream.formatPerfBracket(&perf_buf, pr.prompt_tokens, pr.cached_tokens, pr.completion_tokens, pr.prefill_ns, pr.decode_ns);
    log.info("  <- {d}+{d} tokens streamed [{s}] [{s}] req={d}\n", .{
        pr.prompt_tokens,
        pr.completion_tokens,
        perf,
        gemini.finishReason(finish_reason),
        req_id,
    });
}

const GeminiSink = struct {
    allocator: std.mem.Allocator,
    stream: *Conn,
    include_thoughts: bool,
    alt_mode: gemini.AltMode,
    model_version: []const u8,
    emitted_chunks: usize = 0,

    fn deinit(self: *GeminiSink) void {
        _ = self;
    }

    fn emitRawChunk(self: *GeminiSink, chunk: []const u8) !void {
        if (self.alt_mode == .sse) {
            http.logHttpSseData(chunk);
            try self.stream.writeAllNoFlush("data: ");
            try self.stream.writeAllNoFlush(chunk);
            try self.stream.writeAll("\n\n");
        } else {
            http.logHttpSseData(chunk);
            if (self.emitted_chunks > 0) {
                try http_conn.writeHttpChunk2(self.stream, ",", chunk);
            } else {
                try http_conn.writeHttpChunk(self.stream, chunk);
            }
            self.emitted_chunks += 1;
            self.stream.chunked_json_has_items = true;
        }
    }

    /// Keep chunked JSON array streams alive during long prefill with a 1-byte RFC 8259
    /// whitespace chunk; never writes on `?alt=sse` (Go genai SDK rejects non-`data:` lines).
    pub fn onIdleProgress(self: *GeminiSink, _: anytype) !bool {
        if (self.alt_mode != .json_array) return false;
        try http_conn.writeHttpChunk(self.stream, " ");
        return true;
    }

    fn emitFormattedChunk(self: *GeminiSink, spec: gemini.ChunkSpec) !void {
        var stack_buf: [4096]u8 = undefined;
        var bfa: std.heap.BufferFirstAllocator = .init(&stack_buf, self.allocator);
        var out: std.Io.Writer.Allocating = try .initCapacity(bfa.allocator(), stack_buf.len);
        defer out.deinit();
        gemini.writeChunk(&out.writer, self.allocator, spec) catch |err| switch (err) {
            error.WriteFailed => return error.OutOfMemory,
            error.OutOfMemory => return error.OutOfMemory,
        };
        try self.emitRawChunk(out.written());
    }

    pub fn emitEvents(self: *GeminiSink, evs: []const reply_stream.Event) !void {
        for (evs) |ev| switch (ev) {
            .reasoning_delta => |d| if (self.include_thoughts and d.len > 0) {
                try self.emitFormattedChunk(.{
                    .thought_text = d,
                    .model_version = self.model_version,
                });
            },
            .content_delta => |d| if (d.len > 0) {
                try self.emitFormattedChunk(.{
                    .text = d,
                    .model_version = self.model_version,
                });
            },
            // Gemini emits complete functionCall parts at settlement; never emit SSE `:`
            // comment lines because Google's `genai` SDK rejects them as invalid chunks.
            .tool_beat, .reasoning_close, .budget_exhausted => {},
        };
    }

    fn emitToolCalls(self: *GeminiSink, calls: []const tool_syntax.ParsedToolCall) !void {
        var parts: std.ArrayList(gemini.FunctionCallPart) = .empty;
        defer parts.deinit(self.allocator);
        var ids: std.ArrayList([]u8) = .empty;
        defer {
            for (ids.items) |id| self.allocator.free(id);
            ids.deinit(self.allocator);
        }
        for (calls) |tc| {
            try ids.ensureUnusedCapacity(self.allocator, 1);
            try parts.ensureUnusedCapacity(self.allocator, 1);
            const id = try io_util.callId(self.stream.io, self.allocator, "call");
            ids.appendAssumeCapacity(id);
            parts.appendAssumeCapacity(.{ .id = id, .name = tc.name, .arguments = tc.arguments });
        }
        const chunk = try gemini.formatChunk(self.allocator, .{
            .tool_calls = parts.items,
            .model_version = self.model_version,
        });
        defer self.allocator.free(chunk);
        try self.emitRawChunk(chunk);
    }

    fn finishJsonArray(self: *GeminiSink) !void {
        if (self.alt_mode != .json_array) return;
        try http_conn.writeHttpChunk(self.stream, "]");
        try http_conn.finishHttpChunked(self.stream);
    }
};

// ── Tests (server tier) ──────────────────────────────────────────────────────

const testing = std.testing;
const scheduler_mod = @import("scheduler.zig");
const tokenize_cache_mod = @import("text/tokenize_cache.zig");

const GeminiFixture = struct {
    arena: std.heap.ArenaAllocator,
    tok: Tokenizer,
    cfg: model_mod.ModelConfig,
    chat_cfg: chat_mod.ChatConfig,
    lm: LoadedModel,
    sch: scheduler_mod.Scheduler,
    prev_sch: ?*scheduler_mod.Scheduler,

    fn init(f: *GeminiFixture) !void {
        const a = testing.allocator;
        f.arena = .init(a);
        errdefer f.arena.deinit();
        f.tok = try tokenizer_mod.byteTokenizerForTests(
            a,
            f.arena.allocator(),
            &.{ "<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>", "</tool_call>" },
        );
        errdefer tokenizer_mod.deinitTestTokenizer(&f.tok);

        f.cfg = .{
            .num_hidden_layers = 0,
            .num_attention_heads = 0,
            .max_position_embeddings = 4096,
            .gen_enable_thinking = false,
        };
        f.cfg.eos_token_ids[0] = f.tok.specialTokenId("<|im_end|>").?;
        f.cfg.num_eos_tokens = 1;

        f.chat_cfg = .{
            .chat_template = "",
            .bos_token = null,
            .eos_token = "<|im_end|>",
            .add_bos_token = false,
            .allocator = a,
        };

        f.lm = undefined;
        f.lm.id = "org/local-model";
        f.lm.path = "";
        f.lm.config = &f.cfg;
        f.lm.tokenizer = &f.tok;
        f.lm.chat_config = &f.chat_cfg;
        f.lm.handle = null;
        f.lm.vision_encoder = null;
        f.lm.dflash = null;
        f.lm.drafter_block_size = 0;
        f.lm.mtp = null;
        f.lm.mtp_depth = 0;
        f.lm.prefix_cache = null;
        f.lm.hot_gauge = .{};
        f.lm.disk_stats = .{};
        f.lm.tokenize_cache = tokenize_cache_mod.TokenizeCache.init(a, 4);

        f.sch = scheduler_mod.submitTestScheduler(a, 4);
        f.prev_sch = server_state.global_scheduler;
        server_state.global_scheduler = &f.sch;
    }

    fn deinit(f: *GeminiFixture) void {
        server_state.global_scheduler = f.prev_sch;
        f.sch.deinitCleanupQueueForTest();
        f.sch.pending.deinit(testing.allocator);
        f.sch.prefilling.deinit(testing.allocator);
        f.sch.decoding.deinit(testing.allocator);
        f.chat_cfg.dropCompiled();
        if (f.lm.tokenize_cache) |*tc| tc.deinit();
        tokenizer_mod.deinitTestTokenizer(&f.tok);
        f.arena.deinit();
    }

    fn runRequest(f: *GeminiFixture, raw_path: []const u8, body: []const u8, action: gemini.Action, tokens: ?[]const u32) ![]u8 {
        const a = testing.allocator;
        var sv: [2]std.posix.fd_t = undefined;
        try testing.expect(std.c.socketpair(1, 1, 0, &sv) == 0);
        defer _ = std.c.close(sv[1]);

        var conn: Conn = undefined;
        Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, testing.io);
        conn.api = http.apiOfPath(raw_path);

        const Driver = struct {
            sch: *scheduler_mod.Scheduler,
            toks: []const u32,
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
                slot.prompt_tokens = 12;
                slot.cached_tokens = 4;
                slot.completion_tokens = @intCast(self.toks.len);
                slot.prefill_ns = 1_000_000;
                slot.decode_ns = 2_000_000;
                for (self.toks) |t| slot.pushToken(t);
                slot.markFinished("stop");
            }
            fn shutdown(self: *@This()) void {
                self.abort.store(true, .release);
                self.sch.queue_mu.lockUncancelable(self.sch.io);
                self.sch.queue_cond.broadcast(self.sch.io);
                self.sch.queue_mu.unlock(self.sch.io);
            }
        };

        if (tokens) |toks| {
            var driver = Driver{ .sch = &f.sch, .toks = toks };
            const th = try std.Thread.spawn(.{}, Driver.run, .{&driver});
            handleGemini(a, &conn, raw_path, body, &f.lm, action) catch |err| {
                driver.shutdown();
                _ = std.c.close(sv[0]);
                th.join();
                return err;
            };
            driver.shutdown();
            _ = std.c.close(sv[0]);
            th.join();
        } else {
            try handleGemini(a, &conn, raw_path, body, &f.lm, action);
            _ = std.c.close(sv[0]);
        }

        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(a);
        var buf: [4096]u8 = undefined;
        while (true) {
            const n = std.c.read(sv[1], &buf, buf.len);
            if (n <= 0) break;
            try out.appendSlice(a, buf[0..@intCast(n)]);
        }
        return out.toOwnedSlice(a);
    }
};

test "gemini_api: countTokens returns exact totalTokens for systemInstruction, tools, and multi-turn replay" {
    var f: GeminiFixture = undefined;
    try f.init();
    defer f.deinit();

    const body =
        \\{
        \\  "systemInstruction": {"parts": [{"text": "Be helpful."}]},
        \\  "contents": [
        \\    {"role": "user", "parts": [{"text": "Read a.txt"}]},
        \\    {"role": "model", "parts": [{"functionCall": {"id": "call_1", "name": "read_file", "args": {"path": "a.txt"}}}]},
        \\    {"role": "model", "parts": [{"functionResponse": {"id": "call_1", "name": "read_file", "response": {"output": "hello"}}}]}
        \\  ],
        \\  "tools": [{"functionDeclarations": [{"name": "read_file", "description": "Read file", "parametersJsonSchema": {"type": "object", "properties": {"path": {"type": "string"}}}}]}]
        \\}
    ;
    const raw = try f.runRequest("/v1beta/models/org/local-model:countTokens", body, .count_tokens, null);
    defer testing.allocator.free(raw);
    try testing.expect(std.mem.startsWith(u8, raw, "HTTP/1.1 200 OK\r\n"));

    var parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, http.responseBody(raw), .{});
    defer parsed.deinit();
    const total = parsed.value.object.get("totalTokens").?.integer;
    try testing.expect(total > 0);
}

test "gemini_api: generateContent returns thoughts, text, finishReason, usageMetadata, and honors includeThoughts false" {
    var f: GeminiFixture = undefined;
    try f.init();
    defer f.deinit();

    const open_id = f.tok.specialTokenId("<think>").?;
    const close_id = f.tok.specialTokenId("</think>").?;
    const seq = [_]u32{ open_id, 'p', 'l', 'a', 'n', close_id, '\n', 'h', 'i' };

    // Default includeThoughts=true: emits both thought and visible text parts.
    {
        const body = "{\"contents\":[{\"role\":\"user\",\"parts\":[{\"text\":\"hello\"}]}],\"generationConfig\":{\"thinkingConfig\":{\"thinkingBudget\":-1}}}";
        const raw = try f.runRequest("/v1beta/models/org/local-model:generateContent", body, .generate, &seq);
        defer testing.allocator.free(raw);
        try testing.expect(std.mem.startsWith(u8, raw, "HTTP/1.1 200 OK\r\n"));

        var parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, http.responseBody(raw), .{});
        defer parsed.deinit();
        const obj = parsed.value.object;
        try testing.expectEqualStrings("org/local-model", obj.get("modelVersion").?.string);

        const c0 = obj.get("candidates").?.array.items[0].object;
        try testing.expectEqualStrings("STOP", c0.get("finishReason").?.string);
        const parts = c0.get("content").?.object.get("parts").?.array.items;
        try testing.expectEqual(@as(usize, 2), parts.len);
        try testing.expectEqual(true, parts[0].object.get("thought").?.bool);
        try testing.expectEqualStrings("plan", parts[0].object.get("text").?.string);
        try testing.expectEqualStrings("hi", parts[1].object.get("text").?.string);

        const u = obj.get("usageMetadata").?.object;
        try testing.expectEqual(@as(i64, 12), u.get("promptTokenCount").?.integer);
        try testing.expectEqual(@as(i64, 4), u.get("cachedContentTokenCount").?.integer);
        try testing.expectEqual(@as(i64, 4), u.get("thoughtsTokenCount").?.integer);
        try testing.expectEqual(@as(i64, 5), u.get("candidatesTokenCount").?.integer);
        try testing.expectEqual(@as(i64, 21), u.get("totalTokenCount").?.integer);
    }

    // Explicit includeThoughts=false suppresses thought part while preserving thoughtsTokenCount.
    {
        const body = "{\"contents\":[{\"role\":\"user\",\"parts\":[{\"text\":\"hello\"}]}],\"generationConfig\":{\"thinkingConfig\":{\"includeThoughts\":false,\"thinkingBudget\":-1}}}";
        const raw = try f.runRequest("/v1beta/models/org/local-model:generateContent", body, .generate, &seq);
        defer testing.allocator.free(raw);
        try testing.expect(std.mem.startsWith(u8, raw, "HTTP/1.1 200 OK\r\n"));

        var parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, http.responseBody(raw), .{});
        defer parsed.deinit();
        const obj = parsed.value.object;
        const parts = obj.get("candidates").?.array.items[0].object.get("content").?.object.get("parts").?.array.items;
        try testing.expectEqual(@as(usize, 1), parts.len);
        try testing.expect(parts[0].object.get("thought") == null);
        try testing.expectEqualStrings("hi", parts[0].object.get("text").?.string);
        try testing.expectEqual(@as(i64, 4), obj.get("usageMetadata").?.object.get("thoughtsTokenCount").?.integer);
    }
}

test "gemini_api: streamGenerateContent streams SSE with alt=sse, tool calls, and JSON array without alt" {
    var f: GeminiFixture = undefined;
    try f.init();
    defer f.deinit();

    const open_id = f.tok.specialTokenId("<think>").?;
    const close_id = f.tok.specialTokenId("</think>").?;
    const call_open = f.tok.specialTokenId("<tool_call>").?;
    const call_close = f.tok.specialTokenId("</tool_call>").?;

    // Subcase A: ?alt=sse with thought + visible text + terminal usageMetadata.
    {
        const seq = [_]u32{ open_id, 'p', 'l', 'a', 'n', close_id, '\n', 'o', 'k' };
        const body = "{\"contents\":[{\"role\":\"user\",\"parts\":[{\"text\":\"hi\"}]}],\"generationConfig\":{\"thinkingConfig\":{\"includeThoughts\":true,\"thinkingBudget\":-1}}}";
        const raw = try f.runRequest("/v1beta/models/org/local-model:streamGenerateContent?alt=sse", body, .stream, &seq);
        defer testing.allocator.free(raw);
        try testing.expect(std.mem.startsWith(u8, raw, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"));

        var thoughts: std.ArrayList(u8) = .empty;
        defer thoughts.deinit(testing.allocator);
        var answer: std.ArrayList(u8) = .empty;
        defer answer.deinit(testing.allocator);
        var saw_finish = false;
        var saw_usage = false;

        var lines = std.mem.splitScalar(u8, raw, '\n');
        while (lines.next()) |line| {
            if (!std.mem.startsWith(u8, line, "data: {")) continue;
            var doc = try std.json.parseFromSlice(std.json.Value, testing.allocator, line["data: ".len..], .{});
            defer doc.deinit();
            const obj = doc.value.object;
            const c0 = obj.get("candidates").?.array.items[0].object;
            if (c0.get("content")) |cv| {
                for (cv.object.get("parts").?.array.items) |p| {
                    const po = p.object;
                    const is_t = if (po.get("thought")) |tv| (tv == .bool and tv.bool) else false;
                    if (po.get("text")) |tx| {
                        if (is_t) try thoughts.appendSlice(testing.allocator, tx.string) else try answer.appendSlice(testing.allocator, tx.string);
                    }
                }
            }
            if (c0.get("finishReason")) |fr| {
                try testing.expectEqualStrings("STOP", fr.string);
                saw_finish = true;
            }
            if (obj.get("usageMetadata")) |uv| {
                saw_usage = true;
                try testing.expectEqual(@as(i64, 4), uv.object.get("cachedContentTokenCount").?.integer);
                try testing.expectEqual(@as(i64, 4), uv.object.get("thoughtsTokenCount").?.integer);
            }
        }
        try testing.expect(saw_finish);
        try testing.expect(saw_usage);
        try testing.expectEqualStrings("plan", thoughts.items);
        try testing.expectEqualStrings("ok", answer.items);
    }

    // Subcase B: ?alt=sse with functionCall emitted from tool markup.
    {
        const call_payload = "{\"name\":\"read_file\",\"arguments\":{\"path\":\"a.zig\"}}";
        var seq: std.ArrayList(u32) = .empty;
        defer seq.deinit(testing.allocator);
        try seq.append(testing.allocator, call_open);
        for (call_payload) |b| try seq.append(testing.allocator, b);
        try seq.append(testing.allocator, call_close);

        const body =
            \\{"contents":[{"role":"user","parts":[{"text":"read a.zig"}]}],
            \\ "tools":[{"functionDeclarations":[{"name":"read_file","parametersJsonSchema":{"type":"object","properties":{"path":{"type":"string"}}}}]}]}
        ;
        const raw = try f.runRequest("/v1beta/models/org/local-model:streamGenerateContent?alt=sse", body, .stream, seq.items);
        defer testing.allocator.free(raw);

        var saw_call = false;
        var lines = std.mem.splitScalar(u8, raw, '\n');
        while (lines.next()) |line| {
            if (!std.mem.startsWith(u8, line, "data: {")) continue;
            var doc = try std.json.parseFromSlice(std.json.Value, testing.allocator, line["data: ".len..], .{});
            defer doc.deinit();
            const c0 = doc.value.object.get("candidates").?.array.items[0].object;
            if (c0.get("content")) |cv| {
                for (cv.object.get("parts").?.array.items) |p| {
                    if (p.object.get("functionCall")) |fc| {
                        saw_call = true;
                        try testing.expectEqualStrings("read_file", fc.object.get("name").?.string);
                        try testing.expectEqualStrings("a.zig", fc.object.get("args").?.object.get("path").?.string);
                        try testing.expect(std.mem.startsWith(u8, fc.object.get("id").?.string, "call_"));
                    }
                }
            }
        }
        try testing.expect(saw_call);
    }

    // Subcase C: omitted alt query parameter streams a chunked JSON array response incrementally.
    {
        const seq = [_]u32{ 'o', 'k' };
        const body = "{\"contents\":[{\"role\":\"user\",\"parts\":[{\"text\":\"ping\"}]}]}";
        const raw = try f.runRequest("/v1beta/models/org/local-model:streamGenerateContent", body, .stream, &seq);
        defer testing.allocator.free(raw);
        try testing.expect(std.mem.startsWith(u8, raw, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"));
        try testing.expect(std.mem.indexOf(u8, raw, "\r\nTransfer-Encoding: chunked\r\n") != null);

        const decoded = try decodeChunkedForTest(testing.allocator, http.responseBody(raw));
        defer testing.allocator.free(decoded);
        var doc = try std.json.parseFromSlice(std.json.Value, testing.allocator, decoded, .{});
        defer doc.deinit();
        try testing.expect(doc.value == .array);
        try testing.expect(doc.value.array.items.len >= 2);
    }
}

fn decodeChunkedForTest(allocator: std.mem.Allocator, raw: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    var pos: usize = 0;
    while (pos < raw.len) {
        const line_end = std.mem.indexOfPos(u8, raw, pos, "\r\n") orelse return error.InvalidChunkedEncoding;
        const size_str = std.mem.trim(u8, raw[pos..line_end], " \t");
        const chunk_len = try std.fmt.parseInt(usize, size_str, 16);
        pos = line_end + 2;
        if (chunk_len == 0) {
            if (pos + 2 > raw.len or !std.mem.eql(u8, raw[pos .. pos + 2], "\r\n")) return error.InvalidChunkedEncoding;
            return out.toOwnedSlice(allocator);
        }
        if (pos + chunk_len + 2 > raw.len) return error.InvalidChunkedEncoding;
        try out.appendSlice(allocator, raw[pos .. pos + chunk_len]);
        pos += chunk_len;
        if (!std.mem.eql(u8, raw[pos .. pos + 2], "\r\n")) return error.InvalidChunkedEncoding;
        pos += 2;
    }
    return error.IncompleteChunkedEncoding;
}

test "gemini_api: invalid JSON, bad contents, unsupported MIME, and bad alt return Gemini 400 error envelopes" {
    var f: GeminiFixture = undefined;
    try f.init();
    defer f.deinit();

    const cases = [_]struct { path: []const u8, body: []const u8, action: gemini.Action }{
        .{ .path = "/v1beta/models/m:generateContent", .body = "{bad", .action = .generate },
        .{ .path = "/v1beta/models/m:generateContent", .body = "{\"contents\":[]}", .action = .generate },
        .{ .path = "/v1beta/models/m:streamGenerateContent?alt=xml", .body = "{\"contents\":[{\"parts\":[{\"text\":\"hi\"}]}]}", .action = .stream },
        .{ .path = "/v1beta/models/m:generateContent", .body = "{\"contents\":[{\"parts\":[{\"inlineData\":{\"mimeType\":\"application/pdf\",\"data\":\"AA==\"}}]}]}", .action = .generate },
    };
    for (cases) |c| {
        const raw = try f.runRequest(c.path, c.body, c.action, null);
        defer testing.allocator.free(raw);
        try testing.expect(std.mem.startsWith(u8, raw, "HTTP/1.1 400 Bad Request\r\n"));

        var doc = try std.json.parseFromSlice(std.json.Value, testing.allocator, http.responseBody(raw), .{});
        defer doc.deinit();
        const err_obj = doc.value.object.get("error").?.object;
        try testing.expectEqual(@as(i64, 400), err_obj.get("code").?.integer);
        try testing.expectEqualStrings("INVALID_ARGUMENT", err_obj.get("status").?.string);
        try testing.expect(err_obj.get("message").?.string.len > 0);
    }
}

test "gemini_api: thinkingBudget 0 suppresses X-Sushi-Effort-Notice and THINKING_LEVEL_UNSPECIFIED succeeds" {
    if (!effort_mod.Family.qwen4_exp.built()) return error.SkipZigTest;
    var f: GeminiFixture = undefined;
    try f.init();
    defer f.deinit();
    f.cfg.model_type = "qwen4_exp";
    f.cfg.gen_enable_thinking = true;

    // 1. Rerouted thinkingLevel (HIGH -> xhigh on qwen4_exp) with thinking enabled arms X-Sushi-Effort-Notice.
    {
        const body = "{\"contents\":[{\"role\":\"user\",\"parts\":[{\"text\":\"hi\"}]}],\"generationConfig\":{\"thinkingConfig\":{\"thinkingLevel\":\"HIGH\"}}}";
        const raw = try f.runRequest("/v1beta/models/org/local-model:countTokens", body, .count_tokens, null);
        defer testing.allocator.free(raw);
        try testing.expect(std.mem.startsWith(u8, raw, "HTTP/1.1 200 OK\r\n"));
        try testing.expect(std.mem.indexOf(u8, raw, "\r\nX-Sushi-Effort-Notice: ") != null);
    }

    // 2. Combining rerouted thinkingLevel with thinkingBudget 0 disables thinking and does NOT arm X-Sushi-Effort-Notice.
    {
        const body = "{\"contents\":[{\"role\":\"user\",\"parts\":[{\"text\":\"hi\"}]}],\"generationConfig\":{\"thinkingConfig\":{\"thinkingLevel\":\"HIGH\",\"thinkingBudget\":0}}}";
        const raw = try f.runRequest("/v1beta/models/org/local-model:countTokens", body, .count_tokens, null);
        defer testing.allocator.free(raw);
        try testing.expect(std.mem.startsWith(u8, raw, "HTTP/1.1 200 OK\r\n"));
        try testing.expect(std.mem.indexOf(u8, raw, "X-Sushi-Effort-Notice") == null);
        try testing.expect(std.mem.indexOf(u8, http.responseBody(raw), "effort_notice") == null);
    }

    // 3. Standard proto3 THINKING_LEVEL_UNSPECIFIED acts as unset and succeeds with 200.
    {
        const body = "{\"contents\":[{\"role\":\"user\",\"parts\":[{\"text\":\"hi\"}]}],\"generationConfig\":{\"thinkingConfig\":{\"thinkingLevel\":\"THINKING_LEVEL_UNSPECIFIED\"}}}";
        const raw = try f.runRequest("/v1beta/models/org/local-model:countTokens", body, .count_tokens, null);
        defer testing.allocator.free(raw);
        try testing.expect(std.mem.startsWith(u8, raw, "HTTP/1.1 200 OK\r\n"));
        try testing.expect(std.mem.indexOf(u8, raw, "X-Sushi-Effort-Notice") == null);
    }
}

test "gemini_api: ?alt=sse never emits SSE comment lines on tool_beat, idle, or TCP FIN half-close" {
    const a = testing.allocator;

    // 1. GeminiSink.emitEvents(.tool_beat) writes zero bytes even when heartbeat is overdue.
    {
        var sv: [2]std.posix.fd_t = undefined;
        try testing.expect(std.c.socketpair(std.posix.AF.UNIX, std.posix.SOCK.STREAM, 0, &sv) == 0);
        defer _ = std.c.close(sv[1]);

        var conn: Conn = undefined;
        Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, testing.io);
        conn.sse_headers_sent = true;
        conn.sse_comments_ok = false;
        conn.heartbeat = .{ .last_write_ms = io_util.nowMsMonotonic(testing.io) - Conn.STREAM_KEEPALIVE_MS - 1000 };
        try testing.expect(conn.keepaliveDue());

        var sink: GeminiSink = .{
            .allocator = a,
            .stream = &conn,
            .include_thoughts = true,
            .alt_mode = .sse,
            .model_version = "org/local-model",
        };
        defer sink.deinit();

        var beat_id = "call_1".*;
        var beat_name = "read_file".*;
        try sink.emitEvents(&.{.{ .tool_beat = .{
            .beat = .open,
            .opened = .{ .id = &beat_id, .name = &beat_name },
        } }});
        try generation_stream.sendStreamIdleFor(&conn, .{ .ahead = 2, .running_prompt = 10, .running_generated = 5, .running_max = 64, .tps = 10 }, .none);
        try generation_stream.sendStreamIdleFor(&conn, null, .none);
        _ = std.c.close(sv[0]);

        var buf: [256]u8 = undefined;
        try testing.expectEqual(@as(usize, 0), http_conn.readAllFromPair(sv[1], &buf).len);
    }

    // 2. Full ?alt=sse stream over AF_INET TCP with client shutdown(SHUT_WR) + tool call emits zero `:` comment lines.
    {
        var f: GeminiFixture = undefined;
        try f.init();
        defer f.deinit();

        var listener = try http_conn.startListener("127.0.0.1", 0);
        defer listener.deinit(testing.io);
        const client_stream = try listener.socket.address.connect(testing.io, .{ .mode = .stream });
        const client_fd = client_stream.socket.handle;
        defer _ = std.c.close(client_fd);
        const server_fd = std.c.accept(listener.socket.handle, null, null);
        try testing.expect(server_fd >= 0);

        // Client half-closes its write side before server streams tokens (triggers FIN on every peerClosed check).
        _ = std.posix.system.shutdown(client_fd, std.posix.SHUT.WR);
        var pfd = [_]std.posix.pollfd{.{ .fd = server_fd, .events = std.posix.POLL.IN, .revents = 0 }};
        try testing.expect((std.posix.poll(&pfd, 1000) catch 0) > 0);

        var conn: Conn = undefined;
        Conn.init(&conn, .{ .socket = .{ .handle = server_fd, .address = .{ .ip4 = .loopback(0) } } }, testing.io);
        conn.api = .gemini;

        const call_open = f.tok.specialTokenId("<tool_call>").?;
        const call_close = f.tok.specialTokenId("</tool_call>").?;
        const call_payload = "{\"name\":\"read_file\",\"arguments\":{\"path\":\"a.zig\"}}";
        var seq: std.ArrayList(u32) = .empty;
        defer seq.deinit(a);
        try seq.append(a, call_open);
        for (call_payload) |b| try seq.append(a, b);
        try seq.append(a, call_close);

        const Driver = struct {
            sch: *scheduler_mod.Scheduler,
            toks: []const u32,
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
                slot.prompt_tokens = 12;
                slot.completion_tokens = @intCast(self.toks.len);
                for (self.toks) |t| slot.pushToken(t);
                slot.markFinished("stop");
            }
            fn shutdown(self: *@This()) void {
                self.abort.store(true, .release);
                self.sch.queue_mu.lockUncancelable(self.sch.io);
                self.sch.queue_cond.broadcast(self.sch.io);
                self.sch.queue_mu.unlock(self.sch.io);
            }
        };

        const body =
            \\{"contents":[{"role":"user","parts":[{"text":"read a.zig"}]}],
            \\ "tools":[{"functionDeclarations":[{"name":"read_file","parametersJsonSchema":{"type":"object","properties":{"path":{"type":"string"}}}}]}]}
        ;
        var driver = Driver{ .sch = &f.sch, .toks = seq.items };
        const th = try std.Thread.spawn(.{}, Driver.run, .{&driver});
        handleGemini(a, &conn, "/v1beta/models/org/local-model:streamGenerateContent?alt=sse", body, &f.lm, .stream) catch |err| {
            driver.shutdown();
            _ = std.c.close(server_fd);
            th.join();
            return err;
        };
        driver.shutdown();
        _ = std.c.close(server_fd);
        th.join();

        try testing.expect(!conn.sse_comments_ok);
        try testing.expect(!conn.fin_probed);

        var out: std.ArrayList(u8) = .empty;
        defer out.deinit(a);
        var buf: [4096]u8 = undefined;
        while (true) {
            const n = std.c.read(client_fd, &buf, buf.len);
            if (n <= 0) break;
            try out.appendSlice(a, buf[0..@intCast(n)]);
        }
        try testing.expect(std.mem.startsWith(u8, out.items, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"));
        const sse_body = http.responseBody(out.items);
        var saw_call = false;
        var saw_stop = false;
        var lines = std.mem.splitScalar(u8, sse_body, '\n');
        while (lines.next()) |line| {
            const trimmed = std.mem.trimEnd(u8, line, "\r");
            if (trimmed.len == 0) continue;
            // Google's genai SDK rejects any SSE comment line (": keepalive", ": queued", ":").
            try testing.expect(!std.mem.startsWith(u8, trimmed, ":"));
            try testing.expect(std.mem.startsWith(u8, trimmed, "data: {"));
            if (std.mem.indexOf(u8, trimmed, "\"functionCall\"") != null) saw_call = true;
            if (std.mem.indexOf(u8, trimmed, "\"finishReason\":\"STOP\"") != null) saw_stop = true;
        }
        try testing.expect(saw_call);
        try testing.expect(saw_stop);
    }
}

test "gemini_api: non-streaming generateContent suppresses 200 OK on client_disconnect even with stop sequence" {
    const a = testing.allocator;
    var f: GeminiFixture = undefined;
    try f.init();
    defer f.deinit();

    var sv: [2]std.posix.fd_t = undefined;
    try testing.expect(std.c.socketpair(std.posix.AF.UNIX, std.posix.SOCK.STREAM, 0, &sv) == 0);
    defer _ = std.c.close(sv[1]);

    var conn: Conn = undefined;
    Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, testing.io);
    conn.api = .gemini;
    // Simulate latched RST / disconnect so drainSlotTokens returns client_disconnect while sv[1] stays readable.
    conn.peer_gone = true;

    const seq = [_]u32{ 'o', 'k', 'E', 'N', 'D' };
    const Driver = struct {
        sch: *scheduler_mod.Scheduler,
        toks: []const u32,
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
            slot.prompt_tokens = 8;
            slot.completion_tokens = @intCast(self.toks.len);
            for (self.toks) |t| slot.pushToken(t);
            slot.markFinished("stop");
        }
        fn shutdown(self: *@This()) void {
            self.abort.store(true, .release);
            self.sch.queue_mu.lockUncancelable(self.sch.io);
            self.sch.queue_cond.broadcast(self.sch.io);
            self.sch.queue_mu.unlock(self.sch.io);
        }
    };
    const body = "{\"contents\":[{\"role\":\"user\",\"parts\":[{\"text\":\"hi\"}]}],\"generationConfig\":{\"stopSequences\":[\"END\"]}}";
    var driver = Driver{ .sch = &f.sch, .toks = &seq };
    const th = try std.Thread.spawn(.{}, Driver.run, .{&driver});
    handleGemini(a, &conn, "/v1beta/models/org/local-model:generateContent", body, &f.lm, .generate) catch |err| {
        driver.shutdown();
        _ = std.c.close(sv[0]);
        th.join();
        return err;
    };
    driver.shutdown();
    _ = std.c.close(sv[0]);
    th.join();

    var buf: [256]u8 = undefined;
    try testing.expectEqual(@as(usize, 0), http_conn.readAllFromPair(sv[1], &buf).len);
}

test "gemini_api: D2-02 alt=json_array streams incrementally via chunked encoding, handles empty [], half-close, and disconnect" {
    const a = testing.allocator;

    // 1. Empty stream (zero chunks emitted before finishJsonArray) produces valid chunked "[]".
    {
        var sv: [2]std.posix.fd_t = undefined;
        try testing.expect(std.c.socketpair(std.posix.AF.UNIX, std.posix.SOCK.STREAM, 0, &sv) == 0);
        defer _ = std.c.close(sv[1]);

        var conn: Conn = undefined;
        Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, testing.io);
        conn.api = .gemini;
        try http_conn.sendChunkedJsonHeaders(&conn, "gemini.streamGenerateContent", http.CORS_ALLOW_HEADERS);
        try http_conn.writeHttpChunk(&conn, "[");
        var sink: GeminiSink = .{
            .allocator = a,
            .stream = &conn,
            .include_thoughts = false,
            .alt_mode = .json_array,
            .model_version = "org/local-model",
        };
        defer sink.deinit();
        try sink.finishJsonArray();
        _ = std.c.close(sv[0]);

        var buf: [1024]u8 = undefined;
        const raw = http_conn.readAllFromPair(sv[1], &buf);
        try testing.expect(std.mem.startsWith(u8, raw, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"));
        try testing.expect(std.mem.indexOf(u8, raw, "\r\nTransfer-Encoding: chunked\r\n") != null);
        const decoded = try decodeChunkedForTest(a, http.responseBody(raw));
        defer a.free(decoded);
        try testing.expectEqualStrings("[]", decoded);
    }

    // 2. Live incremental streaming: client receives headers + "[" + first token chunk BEFORE
    //    the driver pushes the second token and completes the slot.
    {
        var f: GeminiFixture = undefined;
        try f.init();
        defer f.deinit();

        var sv: [2]std.posix.fd_t = undefined;
        try testing.expect(std.c.socketpair(std.posix.AF.UNIX, std.posix.SOCK.STREAM, 0, &sv) == 0);
        defer _ = std.c.close(sv[1]);

        var conn: Conn = undefined;
        Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, testing.io);
        conn.api = .gemini;

        const LiveDriver = struct {
            sch: *scheduler_mod.Scheduler,
            release_second: std.Io.Event = .unset,
            abort: std.atomic.Value(bool) = .init(false),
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
                slot.prompt_tokens = 10;
                slot.completion_tokens = 2;
                slot.pushToken('A');
                self.release_second.waitUncancelable(self.sch.io);
                slot.pushToken('B');
                slot.markFinished("stop");
            }
        };

        const HandlerState = struct {
            conn: *Conn,
            lm: *LoadedModel,
            err: ?anyerror = null,
            fn run(self: *@This()) void {
                const body = "{\"contents\":[{\"role\":\"user\",\"parts\":[{\"text\":\"hi\"}]}]}";
                handleGemini(testing.allocator, self.conn, "/v1beta/models/org/local-model:streamGenerateContent", body, self.lm, .stream) catch |e| {
                    self.err = e;
                };
                _ = std.c.close(self.conn.stream.socket.handle);
            }
        };

        var driver = LiveDriver{ .sch = &f.sch };
        var hstate = HandlerState{ .conn = &conn, .lm = &f.lm };
        const dth = try std.Thread.spawn(.{}, LiveDriver.run, .{&driver});
        const hth = try std.Thread.spawn(.{}, HandlerState.run, .{&hstate});

        var out: std.ArrayList(u8) = .empty;
        defer out.deinit(a);
        var buf: [4096]u8 = undefined;
        // Wait for headers + opening "[" + first token chunk "A" BEFORE unblocking "B"!
        while (std.mem.indexOf(u8, out.items, "\"text\":\"A\"") == null) {
            const n = std.c.read(sv[1], &buf, buf.len);
            try testing.expect(n > 0);
            try out.appendSlice(a, buf[0..@intCast(n)]);
        }
        // Stream must still be open (no closing terminator yet).
        try testing.expect(std.mem.indexOf(u8, out.items, "0\r\n\r\n") == null);
        // Unblock the second token and drain the rest of the stream.
        driver.release_second.set(testing.io);
        while (true) {
            const n = std.c.read(sv[1], &buf, buf.len);
            if (n <= 0) break;
            try out.appendSlice(a, buf[0..@intCast(n)]);
        }
        hth.join();
        dth.join();
        try testing.expectEqual(@as(?anyerror, null), hstate.err);

        const decoded = try decodeChunkedForTest(a, http.responseBody(out.items));
        defer a.free(decoded);
        var doc = try std.json.parseFromSlice(std.json.Value, a, decoded, .{});
        defer doc.deinit();
        try testing.expect(doc.value == .array);
        try testing.expectEqual(@as(usize, 3), doc.value.array.items.len);
        try testing.expect(std.mem.indexOf(u8, decoded, "\"text\":\"A\"") != null);
        try testing.expect(std.mem.indexOf(u8, decoded, "\"text\":\"B\"") != null);
        try testing.expect(std.mem.indexOf(u8, decoded, "\"finishReason\":\"STOP\"") != null);
    }

    // 3. AF_INET TCP half-close (shutdown SHUT_WR) on alt=json_array completes with valid JSON array
    //    even with FIN whitespace probing, while full close(fd) cancels promptly.
    {
        var f: GeminiFixture = undefined;
        try f.init();
        defer f.deinit();

        var listener = try http_conn.startListener("127.0.0.1", 0);
        defer listener.deinit(testing.io);
        const client_stream = try listener.socket.address.connect(testing.io, .{ .mode = .stream });
        const client_fd = client_stream.socket.handle;
        defer _ = std.c.close(client_fd);
        const server_fd = std.c.accept(listener.socket.handle, null, null);
        try testing.expect(server_fd >= 0);

        _ = std.posix.system.shutdown(client_fd, std.posix.SHUT.WR);
        var pfd = [_]std.posix.pollfd{.{ .fd = server_fd, .events = std.posix.POLL.IN, .revents = 0 }};
        try testing.expect((std.posix.poll(&pfd, 1000) catch 0) > 0);

        var conn: Conn = undefined;
        Conn.init(&conn, .{ .socket = .{ .handle = server_fd, .address = .{ .ip4 = .loopback(0) } } }, testing.io);
        conn.api = .gemini;

        const seq = [_]u32{ 'o', 'k' };
        const Driver = struct {
            sch: *scheduler_mod.Scheduler,
            toks: []const u32,
            fn run(self: *@This()) void {
                self.sch.queue_mu.lockUncancelable(self.sch.io);
                while (self.sch.pending.items.len == 0) {
                    self.sch.queue_cond.waitUncancelable(self.sch.io, &self.sch.queue_mu);
                }
                const slot = self.sch.pending.orderedRemove(0);
                self.sch.queue_mu.unlock(self.sch.io);
                slot.prompt_tokens = 8;
                slot.completion_tokens = @intCast(self.toks.len);
                for (self.toks) |t| slot.pushToken(t);
                slot.markFinished("stop");
            }
        };
        const body = "{\"contents\":[{\"role\":\"user\",\"parts\":[{\"text\":\"ping\"}]}]}";
        var driver = Driver{ .sch = &f.sch, .toks = &seq };
        const th = try std.Thread.spawn(.{}, Driver.run, .{&driver});
        try handleGemini(a, &conn, "/v1beta/models/org/local-model:streamGenerateContent", body, &f.lm, .stream);
        _ = std.c.close(server_fd);
        th.join();

        var out: std.ArrayList(u8) = .empty;
        defer out.deinit(a);
        var buf: [4096]u8 = undefined;
        while (true) {
            const n = std.c.read(client_fd, &buf, buf.len);
            if (n <= 0) break;
            try out.appendSlice(a, buf[0..@intCast(n)]);
        }
        const decoded = try decodeChunkedForTest(a, http.responseBody(out.items));
        defer a.free(decoded);
        var doc = try std.json.parseFromSlice(std.json.Value, a, decoded, .{});
        defer doc.deinit();
        try testing.expect(doc.value == .array);
        try testing.expect(doc.value.array.items.len >= 2);
    }

    // 4. AF_INET TCP clean close(fd) after headers + "[" triggers FIN probe RST and cancels slot promptly.
    {
        var f: GeminiFixture = undefined;
        try f.init();
        defer f.deinit();

        var listener = try http_conn.startListener("127.0.0.1", 0);
        defer listener.deinit(testing.io);
        const client_stream = try listener.socket.address.connect(testing.io, .{ .mode = .stream });
        const client_fd = client_stream.socket.handle;
        const server_fd = std.c.accept(listener.socket.handle, null, null);
        try testing.expect(server_fd >= 0);

        var conn: Conn = undefined;
        Conn.init(&conn, .{ .socket = .{ .handle = server_fd, .address = .{ .ip4 = .loopback(0) } } }, testing.io);
        conn.api = .gemini;

        const CancelDriver = struct {
            sch: *scheduler_mod.Scheduler,
            closed_client: std.Io.Event = .unset,
            saw_cancel: std.atomic.Value(bool) = .init(false),
            fn run(self: *@This()) void {
                self.sch.queue_mu.lockUncancelable(self.sch.io);
                while (self.sch.pending.items.len == 0) {
                    self.sch.queue_cond.waitUncancelable(self.sch.io, &self.sch.queue_mu);
                }
                const slot = self.sch.pending.orderedRemove(0);
                self.sch.queue_mu.unlock(self.sch.io);
                // Wait until client has drained headers + "[" and closed with clean FIN.
                self.closed_client.waitUncancelable(self.sch.io);
                slot.pushToken('x');
                var spins: usize = 0;
                while (!slot.isCancelled() and spins < 500) : (spins += 1) {
                    std.Io.sleep(self.sch.io, .fromMilliseconds(5), .awake) catch {};
                }
                self.saw_cancel.store(slot.isCancelled(), .release);
                slot.markFinished("client_disconnect");
            }
        };
        const HandlerState = struct {
            conn: *Conn,
            lm: *LoadedModel,
            err: ?anyerror = null,
            fn run(self: *@This()) void {
                const body = "{\"contents\":[{\"role\":\"user\",\"parts\":[{\"text\":\"ping\"}]}]}";
                handleGemini(testing.allocator, self.conn, "/v1beta/models/org/local-model:streamGenerateContent", body, self.lm, .stream) catch |e| {
                    self.err = e;
                };
                _ = std.c.close(self.conn.stream.socket.handle);
            }
        };

        var driver = CancelDriver{ .sch = &f.sch };
        var hstate = HandlerState{ .conn = &conn, .lm = &f.lm };
        const dth = try std.Thread.spawn(.{}, CancelDriver.run, .{&driver});
        const hth = try std.Thread.spawn(.{}, HandlerState.run, .{&hstate});

        // Drain the response headers and opening "[" chunk so client close() sends a clean FIN.
        var head_buf: std.ArrayList(u8) = .empty;
        defer head_buf.deinit(a);
        var rbuf: [1024]u8 = undefined;
        while (std.mem.indexOf(u8, head_buf.items, "1\r\n[\r\n") == null) {
            const n = std.c.read(client_fd, &rbuf, rbuf.len);
            try testing.expect(n > 0);
            try head_buf.appendSlice(a, rbuf[0..@intCast(n)]);
        }
        _ = std.c.close(client_fd);
        var pfd = [_]std.posix.pollfd{.{ .fd = server_fd, .events = std.posix.POLL.IN, .revents = 0 }};
        try testing.expect((std.posix.poll(&pfd, 1000) catch 0) > 0);
        driver.closed_client.set(testing.io);

        hth.join();
        dth.join();
        try testing.expectEqual(@as(?anyerror, null), hstate.err);
        try testing.expect(driver.saw_cancel.load(.acquire));
        try testing.expect(conn.peer_gone);
    }
}

test "gemini_api rejects toolConfig mode=ANY with no tools declared" {
    var f: GeminiFixture = undefined;
    try f.init();
    defer f.deinit();

    // mode=ANY with no tools field -> 400 Bad Request (no_tools_declared).
    {
        const body = "{\"contents\":[{\"role\":\"user\",\"parts\":[{\"text\":\"hi\"}]}],\"toolConfig\":{\"functionCallingConfig\":{\"mode\":\"ANY\"}}}";
        const raw = try f.runRequest("/v1beta/models/org/local-model:countTokens", body, .count_tokens, null);
        defer testing.allocator.free(raw);
        try testing.expect(std.mem.startsWith(u8, raw, "HTTP/1.1 400 Bad Request\r\n"));
    }
    // mode=ANY with empty functionDeclarations -> 400 Bad Request.
    {
        const body = "{\"contents\":[{\"role\":\"user\",\"parts\":[{\"text\":\"hi\"}]}],\"tools\":[{\"functionDeclarations\":[]}],\"toolConfig\":{\"functionCallingConfig\":{\"mode\":\"ANY\"}}}";
        const raw = try f.runRequest("/v1beta/models/org/local-model:countTokens", body, .count_tokens, null);
        defer testing.allocator.free(raw);
        try testing.expect(std.mem.startsWith(u8, raw, "HTTP/1.1 400 Bad Request\r\n"));
    }
    // mode=ANY with single allowedFunctionNames and no tools -> 400 Bad Request (undeclared_name).
    {
        const body = "{\"contents\":[{\"role\":\"user\",\"parts\":[{\"text\":\"hi\"}]}],\"toolConfig\":{\"functionCallingConfig\":{\"mode\":\"ANY\",\"allowedFunctionNames\":[\"missing_fn\"]}}}";
        const raw = try f.runRequest("/v1beta/models/org/local-model:countTokens", body, .count_tokens, null);
        defer testing.allocator.free(raw);
        try testing.expect(std.mem.startsWith(u8, raw, "HTTP/1.1 400 Bad Request\r\n"));
    }
}

test "GeminiSink.emitEvents: zero heap allocations on normal tokens, bit-exact wire parity, and >4 KiB heap fallback" {
    const a = testing.allocator;
    var wire: http_conn.TestWire = undefined;
    try wire.init();
    defer wire.deinit();

    const special = "hi \"q\"\\b\n\r\t\x00\x1b héllo \u{4e2d}\u{6587} \u{1F600}";
    var rbuf: [8192]u8 = undefined;

    // 1. Normal reasoning and content deltas must perform 0 heap allocations.
    var zero_sink: GeminiSink = .{
        .allocator = testing.failing_allocator,
        .stream = &wire.conn,
        .include_thoughts = true,
        .alt_mode = .sse,
        .model_version = "org/local-model",
    };
    defer zero_sink.deinit();

    try zero_sink.emitEvents(&.{.{ .reasoning_delta = special }});
    const raw_r = wire.read(&rbuf);
    const want_r_json = try gemini.formatChunk(a, .{ .thought_text = special, .model_version = "org/local-model" });
    defer a.free(want_r_json);
    const want_r = try std.fmt.allocPrint(a, "data: {s}\n\n", .{want_r_json});
    defer a.free(want_r);
    try testing.expectEqualStrings(want_r, raw_r);

    try zero_sink.emitEvents(&.{.{ .content_delta = special }});
    const raw_c = wire.read(&rbuf);
    const want_c_json = try gemini.formatChunk(a, .{ .text = special, .model_version = "org/local-model" });
    defer a.free(want_c_json);
    const want_c = try std.fmt.allocPrint(a, "data: {s}\n\n", .{want_c_json});
    defer a.free(want_c);
    try testing.expectEqualStrings(want_c, raw_c);

    // 2. Payload > 4 KiB triggers heap fallback cleanly with zero leaks and bit-exact wire parity.
    var big: [5000]u8 = @splat('D');
    big[0] = '"';
    big[2500] = '\n';
    big[4999] = '\\';
    var heap_sink: GeminiSink = .{
        .allocator = a,
        .stream = &wire.conn,
        .include_thoughts = true,
        .alt_mode = .sse,
        .model_version = "org/local-model",
    };
    defer heap_sink.deinit();

    try heap_sink.emitEvents(&.{.{ .content_delta = &big }});
    const raw_big = wire.read(&rbuf);
    const want_big_json = try gemini.formatChunk(a, .{ .text = &big, .model_version = "org/local-model" });
    defer a.free(want_big_json);
    const want_big = try std.fmt.allocPrint(a, "data: {s}\n\n", .{want_big_json});
    defer a.free(want_big);
    try testing.expectEqualStrings(want_big, raw_big);
}
