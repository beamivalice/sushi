//! Shared HTTP request ingress helpers across all four generative surfaces
//! (`/v1/chat/completions`, `/v1/messages`, `/v1/responses`, `/v1/completions`):
//! JSON body parsing, field validation, speculative-flag resolution, chat-template
//! rendering with schema reasoning-protocol negotiation, and the unified
//! admit-and-arm tail (`ArmedRequest` + `admitAndArm`).
//!
//! Server-tier rank L7 (`scripts/lint/server_ingress_layer.zig`): imports strictly
//! below L7 (`http`, `http_conn`, `request_{model,parse,fields,arm,policy,media,admission}`,
//! `generation_stream`) and is imported by the L8 API surfaces.
const std = @import("std");
const bills_ledger = @import("billing/ledger_plan.zig");
const bills_policy = @import("billing/policy.zig");
const chat_mod = @import("text_chat.zig").chat;
const decode_constraints = @import("text_chat.zig").decode_constraints;
const expert_plan = @import("expert_plan_types.zig");
const generation_stream = @import("generation_stream.zig");
const http = @import("http.zig");
const http_conn = @import("http_conn.zig");
const log = @import("log.zig");
const model_mod = @import("model.zig");
const model_registry_mod = @import("model_registry.zig");
const prefill_plan = @import("prefill_plan.zig");
const request_admission = @import("request_admission.zig");
const request_arm = @import("request_arm.zig");
const request_fields = @import("request_fields.zig");
const request_media = @import("media_types.zig");
const request_model = @import("request_model.zig");
const request_policy = @import("request_policy.zig");
const rp_mod = @import("text_chat.zig").reasoning_protocol;
const sampler = @import("sampler.zig");
const tokenizer_mod = @import("text_chat.zig").tokenizer;
const tool_calls_mod = @import("text_chat.zig").tool_calls;
const trunk = @import("trunk.zig");
const vision_queue = @import("media_types.zig");

const Conn = http_conn.Conn;
const LoadedModel = model_registry_mod.LoadedModel;
const Tokenizer = tokenizer_mod.Tokenizer;

fn sendInvalidRequest(allocator: std.mem.Allocator, stream: *Conn, is_anthropic: bool, message: []const u8) !void {
    if (is_anthropic) {
        try http_conn.sendAnthropicError(allocator, stream, "invalid_request_error", message, 400);
    } else {
        try http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", message, 400);
    }
}

fn sendMediaFault(allocator: std.mem.Allocator, stream: *Conn, is_anthropic: bool, fault: request_media.MediaFault) !void {
    if (is_anthropic) {
        try http_conn.sendAnthropicError(allocator, stream, if (fault.server_error) "api_error" else "invalid_request_error", fault.text(), fault.code());
    } else {
        try http_conn.sendErrorResponse(allocator, stream, fault.status(), fault.errorType(), fault.text(), fault.code());
    }
}

/// Parse a JSON request body object and reject duplicate top-level `"model"` keys,
/// invalid JSON, or non-object payloads in the surface's own 400 error envelope.
/// Returns `null` once a 400 response has been sent.
pub const unsupported_ablation = "ablation is served on /v1/chat/completions and /v1/completions only";

pub fn resolveAblation(a: std.mem.Allocator, conn: *Conn, field: ?std.json.Value, config: *const @import("model.zig").ModelConfig) !bool {
    if (field == null) return true;
    const ablation = @import("arch/handle.zig").ablation;
    var buf: [384]u8 = undefined;
    const served = @import("arch/handle.zig").served(config);
    switch (ablation.resolve(conn.ablation_profiles, field, conn.ablation_key, served, &buf)) {
        .plain => {},
        .selected => |sel| {
            conn.ablation_selected = sel;
            conn.ablation = sel.active();
        },
        .refused => |r| {
            try http_conn.sendErrorResponse(a, conn, if (r.code == 401) "401 Unauthorized" else "400 Bad Request", if (r.code == 401) "authentication_error" else "invalid_request_error", r.msg, r.code);
            return false;
        },
    }
    return true;
}

pub fn parseBodyObject(
    allocator: std.mem.Allocator,
    stream: *Conn,
    body: []const u8,
    route: []const u8,
    is_anthropic: bool,
) !?request_model.ParsedObject {
    return switch (try request_model.parseBodyObject(allocator, body)) {
        .ok => |doc| blk: {
            if (doc.object.contains("ablation") and !std.mem.eql(u8, route, "/v1/chat/completions") and !std.mem.eql(u8, route, "/v1/completions")) {
                defer doc.deinit();
                try sendInvalidRequest(allocator, stream, is_anthropic, unsupported_ablation);
                return null;
            }
            break :blk doc;
        },
        .duplicate_model => {
            log.warn("POST {s} -> 400 (duplicate top-level model key)\n", .{route});
            try sendInvalidRequest(allocator, stream, is_anthropic, request_model.duplicate_model_message);
            return null;
        },
        .invalid_json => {
            log.warn("POST {s} -> 400 (invalid JSON)\n", .{route});
            try sendInvalidRequest(allocator, stream, is_anthropic, "Invalid JSON in request body");
            return null;
        },
        .not_object => {
            log.warn("POST {s} -> 400 (body is not a JSON object)\n", .{route});
            try sendInvalidRequest(allocator, stream, is_anthropic, "Request body must be a JSON object");
            return null;
        },
    };
}

/// Validate `root` against `request_fields.check(surface, ...)` and send the surface's
/// 400 refusal on fault. Returns `null` once the 400 has been sent.
pub fn checkFields(
    comptime surface: request_fields.Surface,
    allocator: std.mem.Allocator,
    stream: *Conn,
    root: std.json.ObjectMap,
    route: []const u8,
    is_anthropic: bool,
) !?request_fields.Checked(surface) {
    var fault_buf: [384]u8 = undefined;
    return switch (request_fields.check(surface, &fault_buf, root)) {
        .fault => |reason| {
            log.warn("POST {s} -> 400 ({s})\n", .{ route, reason });
            try sendInvalidRequest(allocator, stream, is_anthropic, reason);
            return null;
        },
        .ok => |c| c,
    };
}

/// Per-request speculative decoding flags resolved from body overrides + loaded model defaults.
pub const SpecFlags = struct {
    enable_drafter: bool,
    enable_mtp: bool,
    allow_batch_mtp: bool,
};

pub fn resolveSpecFlags(
    config: *const model_mod.ModelConfig,
    lm: *LoadedModel,
    req_drafter: ?bool,
    req_mtp: ?bool,
    req_batch_mtp: ?bool,
) SpecFlags {
    _ = req_drafter;
    // A head-less lookup load (`lookup_spec.zig`: default on for width-exact `--no-mtp` loads) has a lookup-only drafter handle
    // and no stage/head weights, so its verify rounds run unless the request turns them off. Querying the handle
    // (`head.isLookupOnly()`) ensures non-lookup architectures are never affected by the env flag.
    const lookup_only = if (lm.mtp) |head| head.isLookupOnly() else false;
    const mtp = req_mtp orelse (lookup_only or request_admission.defaultEnableMtpForStreaming(
        lm.mtp != null,
        config.isMoe(),
        bills_policy.forceMtpFor(config),
        request_admission.nativeMeasuredMoeHead(lm),
        model_mod.isServedArch(config.model_type),
        config.expert_streaming and !config.stream_mtp_head,
    ));
    return .{
        .enable_drafter = false,
        .enable_mtp = mtp and lm.mtp != null,
        .allow_batch_mtp = req_batch_mtp orelse true,
    };
}

/// Refuse explicit `enable_mtp: true` when expert streaming left the MTP head unloaded.
pub fn checkMtpAllowed(
    allocator: std.mem.Allocator,
    stream: *Conn,
    config: *const model_mod.ModelConfig,
    lm: *const LoadedModel,
    req_mtp: ?bool,
    is_anthropic: bool,
) !bool {
    if (expert_plan.mtpRefusal(config.expert_streaming, req_mtp orelse false, lm.mtp != null)) |why| {
        try sendInvalidRequest(allocator, stream, is_anthropic, why);
        return false;
    }
    return true;
}

/// Rendered prompt tokens plus negotiated reasoning protocol for deferred JSON-schema masking.
/// MUST NOT be moved once `schemaProtoPtr()` is handed to `admitAndArm`.
pub const RenderedPrompt = struct {
    ids: []u32 = &.{},
    ids_owned: bool = false,
    enable_thinking: bool = false,
    schema_proto: rp_mod.Protocol = undefined,
    schema_proto_active: bool = false,

    pub fn deinit(self: *RenderedPrompt, allocator: std.mem.Allocator) void {
        if (self.ids_owned) {
            allocator.free(self.ids);
            self.ids = &.{};
            self.ids_owned = false;
        }
    }

    pub fn schemaProtoPtr(self: *const RenderedPrompt) ?*const rp_mod.Protocol {
        return if (self.schema_proto_active) &self.schema_proto else null;
    }
};

pub const RenderPromptParams = struct {
    lm: *LoadedModel,
    tok: *const Tokenizer,
    chat_config: *const chat_mod.ChatConfig,
    render_config: *const chat_mod.ChatConfig,
    messages: []const chat_mod.Message,
    tools_json: ?[]const u8,
    tool_choice_instruction: ?[]const u8,
    enable_thinking: bool,
    effort: ?[]const u8,
    continue_final: bool,
    use_cache: bool = true,
    has_schema: bool,
    has_tools: bool,
    reasoning_budget: i32,
};

fn formatChatForSurface(
    allocator: std.mem.Allocator,
    io: std.Io,
    params: RenderPromptParams,
    enable_thinking: bool,
) ![]u32 {
    if (params.use_cache) {
        return request_policy.cachedFormatChat(
            allocator,
            io,
            params.lm,
            params.tok,
            params.render_config,
            params.messages,
            params.tools_json,
            params.tool_choice_instruction,
            enable_thinking,
            params.effort,
            params.continue_final,
        );
    }
    return chat_mod.formatChat(
        allocator,
        params.tok,
        params.messages,
        params.render_config,
        params.tools_json,
        params.tool_choice_instruction,
        enable_thinking,
        params.effort,
        params.continue_final,
    );
}

/// Render chat messages to token ids and negotiate reasoning-protocol deferral when a
/// JSON schema constraint is requested (falling back to thinking-off rerender when the
/// model/prompt has no enforceable reasoning boundary or carries a finite budget).
pub fn renderPromptWithSchema(
    allocator: std.mem.Allocator,
    io: std.Io,
    params: RenderPromptParams,
    out: *RenderedPrompt,
) !void {
    out.deinit(allocator);
    out.* = .{};
    out.ids = try formatChatForSurface(allocator, io, params, params.enable_thinking);
    out.ids_owned = true;
    out.enable_thinking = params.enable_thinking;

    if (params.has_schema and !params.has_tools and out.enable_thinking and params.reasoning_budget < 0) {
        out.schema_proto_active = request_arm.resolveReasoningProtocol(
            allocator,
            io,
            params.lm.handle != null,
            params.lm,
            params.tok,
            params.chat_config,
            out.ids,
            &out.schema_proto,
            true,
        );
    }
    switch (request_policy.schemaMasksThinking(
        params.has_schema,
        params.has_tools,
        out.enable_thinking,
        params.reasoning_budget >= 0,
        out.schema_proto_active,
    )) {
        .deferred => {},
        .fallback_thinking_off => {
            out.schema_proto_active = false;
            allocator.free(out.ids);
            out.ids = &.{};
            out.ids_owned = false;
            out.enable_thinking = false;
            out.ids = try formatChatForSurface(allocator, io, params, false);
            out.ids_owned = true;
            log.info("[grammar] {s}; rerendered with thinking off\n", .{if (params.reasoning_budget >= 0) "finite reasoning budget" else "reasoning protocol unsupported for this model/prompt"});
        },
        .no_mask, .token_zero => out.schema_proto_active = false,
    }
    if (params.has_schema and !params.has_tools and !out.enable_thinking and params.lm.handle != null) {
        if (!request_arm.resolveReasoningProtocol(
            allocator,
            io,
            params.lm.handle != null,
            params.lm,
            params.tok,
            params.chat_config,
            out.ids,
            &out.schema_proto,
            false,
        )) {
            out.schema_proto = rp_mod.Protocol.jsonOnly();
        }
        out.schema_proto_active = true;
    }
}

pub const ThoughtResumeInput = struct {
    render_only_tools_json: ?[]const u8 = null,
    render_config: *const chat_mod.ChatConfig,
    tool_choice_instruction: ?[]const u8,
    effort: ?[]const u8,
    stops: []const []const u8,
    allow_parallel: bool,
};

pub const AdmitArmParams = struct {
    route: []const u8,
    is_anthropic: bool = false,
    lm: *LoadedModel,
    tok: *const Tokenizer,
    config: *const model_mod.ModelConfig,
    /// Null on `/v1/completions` (no chat template, `noneEnd`, `ThinkBound`, or `CallForce`).
    chat_config: ?*const chat_mod.ChatConfig = null,
    /// Prompt messages for media placement and `ThoughtResume`; null on `/v1/completions`.
    messages: ?[]const chat_mod.Message = null,
    /// Owned prompt ids; `prepareRequestMedia` may replace the slice in place when media expands.
    prompt_ids: *[]u32,
    /// Refuse zero-token prompts with 400 (`EMPTY_PROMPT_MSG`) before admission (`/v1/completions`).
    reject_empty_prompt: bool = false,
    max_tokens: u32,
    /// True when the client explicitly passed `max_tokens`/`max_output_tokens` (controls cut header).
    client_max_tokens: bool,
    sampling: sampler.SamplingParams,
    eos_slice: []const u32,
    kv_quant_override: ?trunk.KVQuantConfig = null,
    enable_drafter: bool,
    enable_mtp: bool,
    req_id: u64,
    log_admitted: bool = true,
    grammar_schema: ?std.json.Value = null,
    /// Must outlive `ArmedRequest` (referenced by `SchemaConstraint.deferWithProtocol`).
    schema_proto: ?*const rp_mod.Protocol = null,
    has_tools: bool = false,
    tools_json: ?[]const u8 = null,
    tool_choice: tool_calls_mod.ToolChoice = .auto,
    enable_thinking: bool = false,
    reasoning_budget: i32 = -1,
    continue_final: bool = false,
    thought_resume: ?ThoughtResumeInput = null,
};

/// Admitted and armed per-request generation state.
///
/// MUST NOT BE MOVED after `admitAndArm` returns `true`: `sampling.constraint`,
/// `sampling.think_bound`, and `sampling.call_force` point into fields stored inline here.
pub const ArmedRequest = struct {
    media: request_media.PreparedMedia = .{},
    effective_ctx: u32 = 0,
    effective_max_tokens: u32 = 0,
    enable_mtp: bool = false,
    sampling: sampler.SamplingParams = .{},
    none_end: request_policy.NoneEnd = .{ .eos_ids = &.{}, .owned = false },
    schema_constraint: decode_constraints.SchemaConstraint = undefined,
    schema_constraint_init: bool = false,
    think_bound: ?decode_constraints.ThinkBound = null,
    surface_budget: i32 = -1,
    call_force: ?decode_constraints.CallForce = null,
    thought: generation_stream.ThoughtResume = undefined,
    has_thought: bool = false,

    pub fn deinit(self: *ArmedRequest, allocator: std.mem.Allocator) void {
        if (self.call_force) |*cf| {
            cf.deinit(allocator);
            self.call_force = null;
        }
        if (self.think_bound) |tb| {
            allocator.free(tb.forced);
            self.think_bound = null;
        }
        self.none_end.deinit(allocator);
        self.none_end = .{ .eos_ids = &.{}, .owned = false };
        if (self.schema_constraint_init) {
            self.schema_constraint.deinit();
            self.schema_constraint_init = false;
        }
        self.media.deinit(allocator);
    }

    pub fn eosIds(self: *const ArmedRequest) []const u32 {
        return self.none_end.eos_ids;
    }

    pub fn thoughtPtr(self: *const ArmedRequest) ?*const generation_stream.ThoughtResume {
        return if (self.has_thought) &self.thought else null;
    }

    /// Transfer deferred vision ownership to the scheduler slot at submit time.
    pub fn takeMediaForSlot(self: *ArmedRequest) ?*vision_queue.DeferredMedia {
        const d = self.media.deferred;
        self.media.deferred = null;
        return d;
    }
};

/// Run the shared request admit-and-arm tail in place on `out`:
/// media preparation, empty-prompt/context-overflow checks, `max_tokens` clamping,
/// `--max-mtp-ctx` gating, attention memory precheck, grammar schema masking,
/// `tool_choice: "none"` EOS arming, `ThinkBound` / `CallForce` arming, and `ThoughtResume`.
///
/// Returns `false` once an HTTP error response has been written to `stream`.
/// The caller always owns `out.deinit(allocator)` (safe on both `true` and `false`).
pub fn admitAndArm(
    allocator: std.mem.Allocator,
    stream: *Conn,
    params: AdmitArmParams,
    out: *ArmedRequest,
) !bool {
    out.deinit(allocator);
    out.* = .{};

    const effective_ctx = bills_ledger.getEffectiveContextLength(params.config);
    out.effective_ctx = effective_ctx;

    if (params.messages) |msgs| {
        switch (try request_media.prepareRequestMedia(allocator, params.lm, msgs, params.prompt_ids, effective_ctx)) {
            .ready => |r| out.media = r,
            .refused => |fault| {
                log.warn("POST {s} -> {d} ({s})\n", .{ params.route, fault.code(), fault.text() });
                try sendMediaFault(allocator, stream, params.is_anthropic, fault);
                return false;
            },
        }
    }

    const prompt_ids = params.prompt_ids.*;
    if (params.reject_empty_prompt and prompt_ids.len == 0) {
        log.warn("POST {s} -> 400 (prompt tokenizes to zero tokens)\n", .{params.route});
        try sendInvalidRequest(allocator, stream, params.is_anthropic, generation_stream.EMPTY_PROMPT_MSG);
        return false;
    }

    if (prompt_ids.len >= effective_ctx) {
        log.warn("POST {s} -> 400 (prompt {d} tokens leaves no generation room in ctx_size {d})\n", .{ params.route, prompt_ids.len, effective_ctx });
        http.countRejected();
        var ovf_buf: [224]u8 = undefined;
        const msg = generation_stream.contextOverflowMessage(&ovf_buf, prompt_ids.len, effective_ctx, bills_policy.contextKvHold(params.config));
        try sendInvalidRequest(allocator, stream, params.is_anthropic, msg);
        return false;
    }

    out.enable_mtp = request_admission.admitMtpForCtx(params.enable_mtp, prompt_ids.len);

    // Clamp max_tokens first: the memory guard bills the reserved generation headroom.
    out.effective_max_tokens = request_policy.clampMaxTokensFor(
        stream,
        params.max_tokens,
        params.client_max_tokens,
        prompt_ids.len,
        effective_ctx,
    );

    const bill_head = request_admission.requestBillsMtpHead(
        out.enable_mtp,
        request_admission.mtpCapable(params.lm),
        .{
            .repeat_penalty = params.sampling.repeat_penalty,
            .presence_penalty = params.sampling.presence_penalty,
            .frequency_penalty = params.sampling.frequency_penalty,
        },
    );
    if (!try request_admission.checkAttentionMemory(
        allocator,
        stream,
        prompt_ids,
        out.effective_max_tokens,
        params.config,
        params.lm,
        params.is_anthropic,
        params.kv_quant_override,
        prefill_plan.visionPrefillUnchunked(out.media.deferred != null),
        bill_head,
        out.media.deferred,
    )) return false;

    if (params.log_admitted) {
        log.info("  prompt={d} tokens, max_gen={d}, ctx={d} req={d}\n", .{ prompt_ids.len, out.effective_max_tokens, effective_ctx, params.req_id });
    }

    out.sampling = params.sampling;

    if (params.grammar_schema) |sv| {
        if (params.has_tools) {
            log.info("[grammar] skipped JSON schema mask while tools are available (tool calls must remain reachable)\n", .{});
        } else {
            const tb = try params.lm.grammarTokenBytes(allocator, stream.io);
            if (out.schema_constraint.initFromValue(allocator, sv, tb)) {
                out.schema_constraint_init = true;
                var deferred = false;
                if (params.schema_proto) |proto| {
                    out.schema_constraint.deferWithProtocol(proto);
                    deferred = proto.startState().phase != .json_body;
                }
                out.schema_constraint.constraint.row_masks = request_admission.rowMaskedDrafter(params.lm);
                out.sampling.constraint = &out.schema_constraint.constraint;
                if (deferred) {
                    log.info("[grammar] deferring JSON schema until the reasoning boundary (vocab={d}, mask={d}b)\n", .{ tb.bytesSlice().len, out.schema_constraint.mask_buf.len });
                } else {
                    log.info("[grammar] enforcing JSON schema from token 0 (vocab={d}, mask={d}b)\n", .{ tb.bytesSlice().len, out.schema_constraint.mask_buf.len });
                }
            } else |err| {
                log.warn("[grammar] schema parse failed ({s}); falling back to prompt-only enforcement\n", .{@errorName(err)});
            }
        }
    }

    if (params.chat_config) |cc| {
        out.none_end = try request_policy.noneEndFor(allocator, params.lm.handle != null, params.tok, cc, params.tool_choice, params.eos_slice);
        out.think_bound = request_arm.armThinkBound(allocator, params.lm.handle != null, params.lm.chat_config, params.tok, prompt_ids, params.enable_thinking, params.reasoning_budget);
        out.call_force = if (params.has_tools and params.lm.handle != null and !params.continue_final)
            request_arm.armCallForce(allocator, params.tok, cc, prompt_ids, params.enable_thinking, params.tool_choice, params.tools_json)
        else
            null;
        if (out.call_force) |*cf| {
            request_arm.clampThinkBoundForCallForce(
                allocator,
                &out.think_bound,
                cf,
                params.lm.handle != null,
                params.lm.chat_config orelse cc,
                params.tok,
                prompt_ids,
                params.enable_thinking,
                out.effective_max_tokens,
            );
            out.sampling.call_force = cf;
        }
        if (out.think_bound) |*tb| out.sampling.think_bound = tb;
        out.surface_budget = if (out.think_bound != null) -1 else params.reasoning_budget;
    } else {
        out.none_end = .{ .eos_ids = params.eos_slice, .owned = false };
        out.surface_budget = params.reasoning_budget;
    }

    if (params.thought_resume) |tr| {
        out.thought = .{
            .chat_config = tr.render_config,
            .render_only_tools_json = if (!params.has_tools) tr.render_only_tools_json else null,
            .messages = params.messages orelse &.{},
            .tools_json = if (params.has_tools) params.tools_json else null,
            .tool_choice_instruction = tr.tool_choice_instruction,
            .enable_thinking = params.enable_thinking,
            .effort = tr.effort,
            .stops = tr.stops,
            .has_tools = params.has_tools,
            .allow_parallel = tr.allow_parallel,
            .tool_choice = if (params.has_tools) params.tool_choice else .auto,
            .kept = generation_stream.ThoughtResume.keptFor(params.continue_final, out.media.chain.len > 0, out.sampling.constraint != null),
        };
        out.has_thought = true;
    }

    return true;
}

// ── Tests ──

const testing = std.testing;
const server_state = @import("runtime_state.zig");

fn runAdmitTestConn(is_anthropic: bool, wire: *http_conn.TestWire) void {
    wire.conn.api = if (is_anthropic) .anthropic else .openai;
}

test "request_ingress.parseBodyObject preserves OpenAI vs Anthropic 400 envelopes" {
    const a = testing.allocator;
    const cases = [_]struct { body: []const u8, needle: []const u8 }{
        .{ .body = "{not-json", .needle = "Invalid JSON in request body" },
        .{ .body = "[]", .needle = "Request body must be a JSON object" },
        .{ .body = "{\"model\":\"a\",\"model\":\"b\"}", .needle = request_model.duplicate_model_message },
    };
    for ([_]bool{ false, true }) |is_anthropic| {
        for (cases) |c| {
            var wire: http_conn.TestWire = undefined;
            try wire.init();
            defer wire.deinit();
            runAdmitTestConn(is_anthropic, &wire);

            const parsed = try parseBodyObject(a, &wire.conn, c.body, if (is_anthropic) "/v1/messages" else "/v1/chat/completions", is_anthropic);
            try testing.expect(parsed == null);
            var buf: [2048]u8 = undefined;
            const raw = wire.read(&buf);
            try testing.expect(std.mem.startsWith(u8, raw, "HTTP/1.1 400 "));
            try testing.expect(std.mem.indexOf(u8, raw, c.needle) != null);
            if (is_anthropic) {
                try testing.expect(std.mem.indexOf(u8, raw, "\"type\":\"error\"") != null);
            } else {
                try testing.expect(std.mem.indexOf(u8, raw, "\"param\":null") != null);
            }
        }
    }
}

test "request_ingress.admitAndArm enforces empty-prompt, context overflow, max_tokens clamp, and MTP ctx ceiling" {
    const a = testing.allocator;
    const saved_ctx = server_state.shared().server_config.max_context_size;
    defer server_state.shared().server_config.max_context_size = saved_ctx;
    server_state.shared().server_config.max_context_size = 16;

    const reg = try model_registry_mod.ModelRegistry.init(a, testing.io, null, 1, 0, null);
    defer reg.deinit();
    const lm = try reg.registerStub("stub", "/m/stub", 1);
    var cfg: model_mod.ModelConfig = .{ .model_type = "qwen4_exp", .num_attention_heads = 0 };
    var tok: Tokenizer = undefined;

    // 1. Empty prompt rejected on completions surface.
    {
        var wire: http_conn.TestWire = undefined;
        try wire.init();
        defer wire.deinit();
        var ids = try a.alloc(u32, 0);
        defer a.free(ids);
        var armed: ArmedRequest = .{};
        defer armed.deinit(a);
        const ok = try admitAndArm(a, &wire.conn, .{
            .route = "/v1/completions",
            .lm = lm,
            .tok = &tok,
            .config = &cfg,
            .prompt_ids = &ids,
            .reject_empty_prompt = true,
            .max_tokens = 8,
            .client_max_tokens = true,
            .sampling = .{},
            .eos_slice = &.{},
            .enable_drafter = false,
            .enable_mtp = false,
            .req_id = 1,
            .log_admitted = false,
        }, &armed);
        try testing.expect(!ok);
        var buf: [2048]u8 = undefined;
        const raw = wire.read(&buf);
        try testing.expect(std.mem.indexOf(u8, raw, generation_stream.EMPTY_PROMPT_MSG) != null);
    }

    // 2. Context overflow rejected in both OpenAI and Anthropic envelopes.
    for ([_]bool{ false, true }) |is_anthropic| {
        var wire: http_conn.TestWire = undefined;
        try wire.init();
        defer wire.deinit();
        runAdmitTestConn(is_anthropic, &wire);
        var ids = try a.alloc(u32, 20);
        defer a.free(ids);
        @memset(ids, 1);
        var armed: ArmedRequest = .{};
        defer armed.deinit(a);
        const ok = try admitAndArm(a, &wire.conn, .{
            .route = if (is_anthropic) "/v1/messages" else "/v1/chat/completions",
            .is_anthropic = is_anthropic,
            .lm = lm,
            .tok = &tok,
            .config = &cfg,
            .prompt_ids = &ids,
            .max_tokens = 8,
            .client_max_tokens = true,
            .sampling = .{},
            .eos_slice = &.{},
            .enable_drafter = false,
            .enable_mtp = false,
            .req_id = 2,
            .log_admitted = false,
        }, &armed);
        try testing.expect(!ok);
        var buf: [2048]u8 = undefined;
        const raw = wire.read(&buf);
        try testing.expect(std.mem.startsWith(u8, raw, "HTTP/1.1 400 "));
        if (is_anthropic) {
            try testing.expect(std.mem.indexOf(u8, raw, "\"type\":\"error\"") != null);
        } else {
            try testing.expect(std.mem.indexOf(u8, raw, "\"param\":null") != null);
        }
    }

    // 3. Valid prompt admits, clamps max_tokens, stamps cut header, and preserves EOS slice.
    {
        var wire: http_conn.TestWire = undefined;
        try wire.init();
        defer wire.deinit();
        var ids = try a.alloc(u32, 10);
        defer a.free(ids);
        @memset(ids, 1);
        const eos = [_]u32{151645};
        var armed: ArmedRequest = .{};
        defer armed.deinit(a);
        const ok = try admitAndArm(a, &wire.conn, .{
            .route = "/v1/completions",
            .lm = lm,
            .tok = &tok,
            .config = &cfg,
            .prompt_ids = &ids,
            .max_tokens = 100,
            .client_max_tokens = true,
            .sampling = .{ .temperature = 0.5 },
            .eos_slice = &eos,
            .enable_drafter = false,
            .enable_mtp = false,
            .req_id = 3,
            .log_admitted = false,
        }, &armed);
        try testing.expect(ok);
        try testing.expectEqual(@as(u32, 16), armed.effective_ctx);
        try testing.expectEqual(@as(u32, 6), armed.effective_max_tokens);
        try testing.expectEqualSlices(u32, &eos, armed.eosIds());
        try testing.expectEqual(@as(f32, 0.5), armed.sampling.temperature);
        try testing.expectEqualStrings("100 -> 6", wire.conn.max_tokens_cut[0..wire.conn.max_tokens_cut_len]);
        try testing.expect(armed.thoughtPtr() == null);
    }

    // 4. Exact-boundary prompt (prompt_ids.len == effective_ctx) is rejected with HTTP 400 so
    //    prompt + max_tokens never overflows effective_ctx, while effective_ctx - 1 admits with max_tokens == 1.
    {
        var wire: http_conn.TestWire = undefined;
        try wire.init();
        defer wire.deinit();
        var ids = try a.alloc(u32, 16);
        defer a.free(ids);
        @memset(ids, 1);
        var armed: ArmedRequest = .{};
        defer armed.deinit(a);
        const ok = try admitAndArm(a, &wire.conn, .{
            .route = "/v1/chat/completions",
            .lm = lm,
            .tok = &tok,
            .config = &cfg,
            .prompt_ids = &ids,
            .max_tokens = 8,
            .client_max_tokens = true,
            .sampling = .{},
            .eos_slice = &.{},
            .enable_drafter = false,
            .enable_mtp = false,
            .req_id = 4,
            .log_admitted = false,
        }, &armed);
        try testing.expect(!ok);
        var buf: [2048]u8 = undefined;
        const raw = wire.read(&buf);
        try testing.expect(std.mem.startsWith(u8, raw, "HTTP/1.1 400 "));
    }
    {
        var wire: http_conn.TestWire = undefined;
        try wire.init();
        defer wire.deinit();
        var ids = try a.alloc(u32, 15);
        defer a.free(ids);
        @memset(ids, 1);
        var armed: ArmedRequest = .{};
        defer armed.deinit(a);
        const ok = try admitAndArm(a, &wire.conn, .{
            .route = "/v1/chat/completions",
            .lm = lm,
            .tok = &tok,
            .config = &cfg,
            .prompt_ids = &ids,
            .max_tokens = 8,
            .client_max_tokens = true,
            .sampling = .{},
            .eos_slice = &.{},
            .enable_drafter = false,
            .enable_mtp = false,
            .req_id = 5,
            .log_admitted = false,
        }, &armed);
        try testing.expect(ok);
        try testing.expectEqual(@as(u32, 1), armed.effective_max_tokens);
    }
}

test "ablation ingress refuses unsupported routes before model execution" {
    for ([_][]const u8{ "/v1/responses", "/v1/messages", "/api/chat", "/api/generate", "/v1beta/models/m:generateContent" }) |route| {
        var wire: http_conn.TestWire = undefined;
        try wire.init();
        defer wire.deinit();
        const is_anthropic = std.mem.eql(u8, route, "/v1/messages");
        runAdmitTestConn(is_anthropic, &wire);
        try testing.expect(try parseBodyObject(testing.allocator, &wire.conn, "{\"ablation\":null}", route, is_anthropic) == null);
        var buf: [2048]u8 = undefined;
        const raw = wire.read(&buf);
        try testing.expect(std.mem.startsWith(u8, raw, "HTTP/1.1 400 "));
        try testing.expect(std.mem.indexOf(u8, raw, unsupported_ablation) != null);
    }
}

test "ablation ingress emits the selected profile on SSE and JSON, including zero strength" {
    if (comptime !@hasField(@import("arch/meta.zig").Tag, "dsv41")) return error.SkipZigTest;
    const abl = @import("ablation.zig");
    var profiles = [_]abl.Profile{.{ .name = "axis", .direction = &.{ 0, 1 }, .hash = 42 }};
    var reg: abl.Registry = .{ .arena = .init(testing.allocator), .profiles = &profiles, .key_digest = undefined };
    defer reg.arena.deinit();
    std.crypto.hash.sha2.Sha256.hash("secret", &reg.key_digest, .{});
    const config: @import("model.zig").ModelConfig = .{ .model_type = "deepseek_v41", .hidden_size = 2, .config_sha256 = @splat(0) };
    for ([_]bool{ false, true }) |sse| for ([_][]const u8{ "0.000", "0.500" }) |strength| {
        var wire: http_conn.TestWire = undefined;
        try wire.init();
        defer wire.deinit();
        wire.conn.ablation_profiles = &reg;
        wire.conn.ablation_key = "secret";
        var json: [128]u8 = undefined;
        const body = try std.fmt.bufPrint(&json, "{{\"ablation\":{{\"profile\":\"axis\",\"strength\":{s}}}}}", .{strength});
        const doc = (try parseBodyObject(testing.allocator, &wire.conn, body, if (sse) "/v1/chat/completions" else "/v1/completions", false)).?;
        defer doc.deinit();
        try testing.expect(try resolveAblation(testing.allocator, &wire.conn, doc.object.get("ablation"), &config));
        try testing.expectEqual(strength[2] != '0', wire.conn.ablation != null);
        if (sse) try http_conn.sendSseHeaders(&wire.conn, "chat", "") else try http_conn.sendResponse(&wire.conn, "200 OK", "application/json", "{}");
        var buf: [2048]u8 = undefined;
        var header: [96]u8 = undefined;
        const expected = try std.fmt.bufPrint(&header, "X-Ablation: profile=axis; strength={s}; hash=000000000000002a\r\n", .{strength});
        try testing.expectEqual(@as(usize, 1), std.mem.count(u8, wire.read(&buf), expected));
    };
}

test "resolveSpecFlags: lookup_only never leaks across other streamed MoE archs" {
    const arch_drafter = @import("arch/drafter.zig");
    // Any non-dsv41 drafter handle (e.g. qwen4) reports isLookupOnly() == false, so streamed MoE --no-mtp stays off.
    // The positive dsv41 lookup_spec test lives in src/dsv41/dsv41_generate_test.zig so request_ingress stays arch-free.
    if (comptime arch_drafter.Drafter.has("qwen4")) {
        var cfg: model_mod.ModelConfig = .{
            .model_type = "qwen4_exp",
            .expert_streaming = true,
            .stream_mtp_head = false,
            .num_experts = 128,
        };
        var dummy_trunk: @import("trunk.zig").Trunk = undefined;
        var lm: LoadedModel = undefined;
        lm.config = &cfg;
        lm.handle = null;
        lm.mtp = arch_drafter.Drafter.ofName("qwen4", &dummy_trunk);
        try testing.expect(!lm.mtp.?.isLookupOnly());
        const flags = resolveSpecFlags(&cfg, &lm, null, null, null);
        try testing.expect(!flags.enable_mtp);
    }
}

test "request_ingress.admitAndArm auto-clamps ThinkBound for forced tool_choice under bounded max_tokens" {
    const a = testing.allocator;
    const saved_ctx = server_state.shared().server_config.max_context_size;
    defer server_state.shared().server_config.max_context_size = saved_ctx;
    server_state.shared().server_config.max_context_size = 4096;

    const reg = try model_registry_mod.ModelRegistry.init(a, testing.io, null, 1, 0, null);
    defer reg.deinit();
    const lm = try reg.registerStub("hy4-stub", "/m/hy4-stub", 1);

    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    var tok = try tokenizer_mod.byteTokenizerForTests(a, arena_state.allocator(), &.{
        "<｜hy_start:opensource｜>",
        "<｜hy_middle:opensource｜>",
        "<｜hy_end:opensource｜>",
        "<think:opensource>",
        "</think:opensource>",
        "<tool_calls:opensource>",
        "</tool_calls:opensource>",
        "<tool_call:opensource>",
        "</tool_call:opensource>",
        "<arg_key:opensource>",
        "</arg_key:opensource>",
        "<arg_value:opensource>",
        "</arg_value:opensource>",
    });
    defer tokenizer_mod.deinitTestTokenizer(&tok);
    try tokenizer_mod.aliasOpensourceTags(&tok);
    try tok.indexSpecials();

    const opensource_tpl =
        \\{%- if tools -%}<｜hy_start:opensource｜>system<｜hy_middle:opensource｜>{{ tools | tojson }}<｜hy_end:opensource｜>{%- endif -%}
        \\{%- for m in messages -%}
        \\{%- if m.role == 'user' -%}<｜hy_start:opensource｜>user<｜hy_middle:opensource｜>{{ m.content }}<｜hy_end:opensource｜>
        \\{%- elif m.role == 'assistant' -%}<｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜>
        \\{%- if m.reasoning_content is string -%}<think:opensource>{{ m.reasoning_content }}</think:opensource>{%- else -%}<think:opensource></think:opensource>{%- endif -%}
        \\{%- if m.content -%}{{ m.content }}{%- endif -%}
        \\{%- if m.tool_calls -%}<tool_calls:opensource>{%- for call in m.tool_calls -%}{%- set tc = call.function if call.function else call -%}
        \\<tool_call:opensource>{{ tc.name }}{%- for k, v in tc.arguments.items() -%}<arg_key:opensource>{{ k }}</arg_key:opensource><arg_value:opensource>{{ v }}</arg_value:opensource>{%- endfor -%}</tool_call:opensource>{%- endfor -%}</tool_calls:opensource>{%- endif -%}<｜hy_end:opensource｜>
        \\{%- endif -%}{%- endfor -%}
        \\{%- if add_generation_prompt -%}<｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜><think:opensource>{%- if not enable_thinking -%}</think:opensource>{%- endif -%}{%- endif -%}
    ;
    var cc = chat_mod.ChatConfig{
        .chat_template = opensource_tpl,
        .bos_token = "<｜hy_start:opensource｜>",
        .eos_token = "<｜hy_end:opensource｜>",
        .add_bos_token = false,
        .allocator = a,
    };
    try cc.compile();
    defer cc.dropCompiled();

    var dummy_trunk: trunk.Trunk = undefined;
    lm.handle = .{ .tag = std.enums.values(@import("arch/meta.zig").Tag)[0], .ptr = &dummy_trunk };
    lm.chat_config = &cc;
    defer {
        lm.handle = null;
        lm.chat_config = null;
    }

    const tools =
        \\[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}]
    ;
    const msgs = [_]chat_mod.Message{.{ .role = "user", .content = "Weather in Paris?" }};
    const rendered = try chat_mod.renderChatTemplate(a, &msgs, &cc, tools, null, true, null, false);
    defer a.free(rendered);
    var cfg: model_mod.ModelConfig = .{ .model_type = "qwen4_exp", .num_attention_heads = 0 };

    // 1. Uncapped reasoning_budget (-1) with tool_choice="required" auto-arms ThinkBound inside max_tokens.
    for ([_]u32{ 64, 256, 512, 1024 }) |max_toks| {
        var wire: http_conn.TestWire = undefined;
        try wire.init();
        defer wire.deinit();
        var ids = try tok.encode(a, rendered);
        defer a.free(ids);
        var armed: ArmedRequest = .{};
        defer armed.deinit(a);
        const ok = try admitAndArm(a, &wire.conn, .{
            .route = "/v1/chat/completions",
            .lm = lm,
            .tok = &tok,
            .config = &cfg,
            .chat_config = &cc,
            .prompt_ids = &ids,
            .max_tokens = max_toks,
            .client_max_tokens = true,
            .sampling = .{},
            .eos_slice = &.{},
            .enable_drafter = false,
            .enable_mtp = false,
            .req_id = max_toks,
            .log_admitted = false,
            .has_tools = true,
            .tools_json = tools,
            .tool_choice = .required,
            .enable_thinking = true,
            .reasoning_budget = -1,
        }, &armed);
        try testing.expect(ok);
        try testing.expect(armed.call_force != null);
        try testing.expect(armed.think_bound != null);
        try testing.expect(armed.sampling.think_bound != null);
        try testing.expectEqual(@as(i32, -1), armed.surface_budget);
        const tb = armed.think_bound.?;
        try testing.expect(decode_constraints.forcedBoundaryCanContinue(tb.budget, max_toks, tb.forced.len + 1));
    }

    // 2. Explicit smaller reasoning_budget_tokens (16) is preserved rather than overwritten upward.
    {
        var wire: http_conn.TestWire = undefined;
        try wire.init();
        defer wire.deinit();
        var ids = try tok.encode(a, rendered);
        defer a.free(ids);
        var armed: ArmedRequest = .{};
        defer armed.deinit(a);
        const ok = try admitAndArm(a, &wire.conn, .{
            .route = "/v1/chat/completions",
            .lm = lm,
            .tok = &tok,
            .config = &cfg,
            .chat_config = &cc,
            .prompt_ids = &ids,
            .max_tokens = 512,
            .client_max_tokens = true,
            .sampling = .{},
            .eos_slice = &.{},
            .enable_drafter = false,
            .enable_mtp = false,
            .req_id = 999,
            .log_admitted = false,
            .has_tools = true,
            .tools_json = tools,
            .tool_choice = .required,
            .enable_thinking = true,
            .reasoning_budget = 16,
        }, &armed);
        try testing.expect(ok);
        try testing.expectEqual(@as(u32, 16), armed.think_bound.?.budget);
    }
}
