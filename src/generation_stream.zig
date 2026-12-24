const std = @import("std");
const test_note = @import("test_note.zig");
const arch_load = @import("arch/handle.zig");
const http = @import("http.zig");
const json_text = @import("text/json_text.zig");
const trunk = @import("trunk.zig");
const tokenizer_mod = @import("text_chat.zig").tokenizer;
const generate_mod = @import("generate.zig");
const decode_constraints = @import("text_chat.zig").decode_constraints;
const spec_types = @import("spec_types.zig");
const spec_dispatch = @import("arch/spec_dispatch.zig");
const chat_mod = @import("text_chat.zig").chat;
const reply_tags = @import("text_chat.zig").reply_tags;
const think_tags = @import("text_chat.zig").think_tags;
const stop_seq_mod = @import("text_chat.zig").stop_sequences;
const expert_plan = @import("expert_plan_types.zig");
const log = @import("log.zig");
const prefix_cache_mod = @import("prefix_cache_client.zig");
const scheduler_mod = @import("scheduler/state.zig");
const slot_outcome = @import("slot_outcome.zig");
const streaming_budget = @import("billing/budget.zig");
const vision_queue = @import("media_types.zig");
const slot_admission = @import("slot_admission.zig");
const model_registry_mod = @import("model_registry.zig");
const bills_mod = @import("billing/root.zig");
const bills_ledger = @import("billing/ledger_plan.zig");
const bills_machine = @import("billing/machine.zig");
const bills_refusal = @import("billing/refusal.zig");
const forward_refusal_mod = @import("forward_refusal.zig");
const Tokenizer = tokenizer_mod.Tokenizer;
const Generator = generate_mod.Generator;
const LoadedModel = model_registry_mod.LoadedModel;
const http_conn = @import("http_conn.zig");
const Conn = http_conn.Conn;
const io_util = @import("io_util.zig");
const err_name = @import("err_name.zig");
const sampler = @import("sampler.zig");
const tool_calls_mod = @import("text_chat.zig").tool_calls;
const nowMsMonotonic = io_util.nowMsMonotonic;
const reply_mod = @import("text_chat.zig").reply;
const server_state = @import("server_state.zig");
const runtime_state = @import("runtime_state.zig");
const arch_packs = @import("arch/config.zig");
const request_arm = @import("request_arm.zig");
const request_admission = @import("request_admission.zig");
const expectError = @import("test_expect.zig").expectError;
const StreamMode = request_admission.StreamMode;

/// The message `error.GenerationOutOfMemory` sends on every surface and both paths.
pub const GEN_OOM_MSG = "This request ran out of GPU memory and was stopped; the server is still running.\nTo serve it:\n- Quit other apps or unload another model on the Models page, then retry.\n- Lower max_tokens or shorten the prompt: a smaller request needs less memory.";

/// Plays the inference thread's decode tick: publishes `n` tokens, then accounts them one by one
/// with `gap_ms` between steps, all inside one `in_pass`.
pub const TickPlayer = struct {
    sch: *scheduler_mod.Scheduler,
    slot: *scheduler_mod.Slot,
    n: u32,
    gap_ms: i64,

    pub fn run(self: *TickPlayer) void {
        const io = self.slot.io;
        var i: u32 = 0;
        while (i < self.n) : (i += 1) self.slot.pushToken(i + 1);
        std.Io.sleep(io, .fromMilliseconds(self.gap_ms), .real) catch {};
        i = 0;
        while (i < self.n) : (i += 1) {
            self.slot.incCompletionTokens();
            std.Io.sleep(io, .fromMilliseconds(self.gap_ms), .real) catch {};
        }
        self.slot.addDecodeNs(777);
        self.sch.leavePass(self.slot);
    }
};

pub const FakeSlot = struct {
    tokens: []const u32,
    next: usize = 0,
    cancelled: bool = false,
    stop_hit: bool = false,

    pub fn waitNextTimeout(self: *FakeSlot, _: i64) ?scheduler_mod.NextResult {
        if (self.cancelled or self.next == self.tokens.len) return .{ .done = {} };
        defer self.next += 1;
        return .{ .token = self.tokens[self.next] };
    }

    pub fn cancel(self: *FakeSlot) void {
        self.cancelled = true;
    }

    pub fn cancelOnStop(self: *FakeSlot) void {
        self.stop_hit = true;
        self.cancel();
    }

    fn asDrainSlot(self: *FakeSlot) DrainSlot {
        return .{
            .ctx = @ptrCast(self),
            .request_id = 0,
            .wait_next_timeout = fakeWaitNextTimeout,
            .cancel_fn = fakeCancel,
            .cancel_on_stop_fn = fakeCancelOnStop,
        };
    }

    fn fakeWaitNextTimeout(ctx: *anyopaque, timeout_ms: i64) ?scheduler_mod.NextResult {
        const self: *FakeSlot = @ptrCast(@alignCast(ctx));
        return self.waitNextTimeout(timeout_ms);
    }

    fn fakeCancel(ctx: *anyopaque) void {
        const self: *FakeSlot = @ptrCast(@alignCast(ctx));
        self.cancel();
    }

    fn fakeCancelOnStop(ctx: *anyopaque) void {
        const self: *FakeSlot = @ptrCast(@alignCast(ctx));
        self.cancelOnStop();
    }
};

/// Tokens a client should be shown after a loop cut: everything before the
/// degenerate span. `start` is an index into the SAME emitted-token sequence,
/// but it is computed from the generator's own list, so it is clamped rather
/// than trusted — a mismatch must degrade to "emit everything", never to a
/// slice out of bounds.
fn loopTrimmedIds(ids: []const u32, start: ?usize) []const u32 {
    const s = start orelse return ids;
    if (s >= ids.len) return ids;
    return ids[0..s];
}

/// A slot that errored reports why: the MLX error latch's `error.OutOfMemory` is a memory
/// failure the operator can act on. One helper for the three slot-drain sites.
fn slotFailure(slot: *scheduler_mod.Slot) anyerror {
    server_state.slotRefusals().memory_context = slot.memory_context_refusal;
    server_state.slotRefusals().media = slot.media_refusal;
    server_state.slotRefusals().forward = slot.forward_refusal;
    if (slot.shutdown_cancelled.load(.acquire)) return error.ServerShutdown;
    if (slot.errorNameIs("MediaRefused")) return error.MediaRefused;
    // A pre-prefill admission refusal is not an abandoned generation: the client gets a 400.
    if (slot.errorNameIs("PrefillDoesNotFit")) return error.PrefillDoesNotFit;
    if (slot.errorNameIs("TransientCapExceeded")) return error.TransientCapExceeded;
    if (slot.errorNameIs("PrefillChunkDoesNotFit")) return error.PrefillChunkDoesNotFit;
    if (slot.errorIsMemory()) return error.GenerationOutOfMemory;
    return error.GenerationFailed;
}

/// The message `error.TransientCapExceeded` sends: MLX refused an allocation past the transient memory cap.
const TRANSIENT_CAP_MSG = "This request ran out of GPU memory while it ran and was stopped; the server is still running.\nTo serve it:\n- Quit other apps or unload another model on the Models page, then retry.\n- Lower max_tokens or shorten the prompt: a smaller request needs less memory.";

/// The message `error.PrefillDoesNotFit` sends: refused before its first forward by the same
/// estimator the guard uses, re-asked after the hot cache gave back everything it could. It knows no pack, so it
/// offers none (the context refusal's text does, from the load's stamp).
pub const PREFILL_NOFIT_MSG = "This request does not fit in GPU memory, even with the prefix cache emptied; nothing ran.\nTo serve it:\n- Quit other apps or unload another model on the Models page, then retry.\n- Lower max_tokens or shorten the prompt.";

/// The message `error.PrefillChunkDoesNotFit` sends when the arch left no text of its own.
pub const PREFILL_CHUNK_NOFIT_MSG = "This prompt ran out of GPU memory partway through reading it.\nTo serve it:\n- Quit other apps or unload another model on the Models page, then retry.\n- Shorten the prompt.\n- Restart sushi with a smaller --prefill-chunk-max, or lower the model's prefill chunk max in Settings: a narrower chunk needs less memory.";

/// The message `error.EmptyPrompt` sends: generation continues from the prompt's last token.
pub const EMPTY_PROMPT_MSG = "The prompt tokenizes to zero tokens; send non-empty text to continue.";

/// A generation failure as the wire sees it: one status, one message, both dialects' type.
pub const GenErrorWire = struct {
    status_line: []const u8,
    code: u32,
    openai_type: []const u8,
    anthropic_type: []const u8,
    /// Owned: a refusal's text reaches the client whole, whatever its length.
    message: []const u8,

    pub fn deinit(self: GenErrorWire, allocator: std.mem.Allocator) void {
        allocator.free(self.message);
    }

    /// The answer in every dialect's frame, built by `http.ErrorEnvelope`.
    pub fn envelope(self: GenErrorWire) http.ErrorEnvelope {
        return .{ .status = self.code, .types = .{ .openai = self.openai_type, .anthropic = self.anthropic_type }, .message = self.message, .code = self.code };
    }
};

/// The mapping from a failed generation to what the client is told. It existed only on the
/// non-streaming arms; streaming arms wrote a bare `server_error` into an SSE frame, so agents
/// never saw the actionable 400/503. The unknown arm keeps the error name at a mapped 500.
pub fn mapGenerationError(allocator: std.mem.Allocator, err: anyerror) !GenErrorWire {
    const context_refusal = server_state.slotRefusals().memory_context;
    server_state.slotRefusals().memory_context = null;
    const media_refusal = server_state.slotRefusals().media;
    server_state.slotRefusals().media = null;
    const forward_refusal = server_state.slotRefusals().forward;
    server_state.slotRefusals().forward = null;
    var said: std.Io.Writer.Allocating = .init(allocator);
    defer said.deinit();
    var wire: GenErrorWire = switch (err) {
        // The media encode the prefix restore left to do could not run: the same text and status the
        // connection thread gave before the encode moved behind the restore.
        error.MediaRefused => if (media_refusal) |*r| .{
            .status_line = if (r.server_error) "500 Internal Server Error" else "400 Bad Request",
            .code = if (r.server_error) 500 else 400,
            .openai_type = if (r.server_error) "server_error" else "invalid_request_error",
            .anthropic_type = if (r.server_error) "api_error" else "invalid_request_error",
            .message = r.text(),
        } else .{
            .status_line = "500 Internal Server Error",
            .code = 500,
            .openai_type = "server_error",
            .anthropic_type = "api_error",
            .message = "media refused",
        },
        // The MLX working-set latch (#353): a memory 503.
        error.GenerationOutOfMemory, error.OutOfMemory => .{
            .status_line = "503 Service Unavailable",
            .code = 503,
            .openai_type = "server_error",
            .anthropic_type = "api_error",
            .message = GEN_OOM_MSG,
        },
        // Refused mid-prefill for memory: the arch's text names the chunk, the shortfall and what to change.
        error.PrefillChunkDoesNotFit => .{
            .status_line = "503 Service Unavailable",
            .code = 503,
            .openai_type = "server_error",
            .anthropic_type = "api_error",
            .message = if (forward_refusal) |*r| r.text() else PREFILL_CHUNK_NOFIT_MSG,
        },
        error.TransientCapExceeded => .{
            .status_line = "503 Service Unavailable",
            .code = 503,
            .openai_type = "server_error",
            .anthropic_type = "api_error",
            .message = TRANSIENT_CAP_MSG,
        },
        // Refused before the first forward: the request is too large, a named 400.
        error.PrefillDoesNotFit => .{
            .status_line = "400 Bad Request",
            .code = 400,
            .openai_type = "invalid_request_error",
            .anthropic_type = "invalid_request_error",
            // A load on the ledger refuses with its own text (`static_bill.admit`).
            .message = if (forward_refusal) |*r| r.text() else if (context_refusal) |r| blk: {
                try bills_mod.writeMemoryContextRefusal(&said.writer, r);
                break :blk said.written();
            } else PREFILL_NOFIT_MSG,
        },
        // Refused at submit, so every surface answers it the same way.
        error.EmptyPrompt => .{
            .status_line = "400 Bad Request",
            .code = 400,
            .openai_type = "invalid_request_error",
            .anthropic_type = "invalid_request_error",
            .message = EMPTY_PROMPT_MSG,
        },
        // The shutdown drain ended a request that was queued or running, or refused one at submit.
        error.ServerShutdown, error.Shutdown => .{
            .status_line = "503 Service Unavailable",
            .code = 503,
            .openai_type = http.shutting_down_type,
            .anthropic_type = "api_error",
            .message = http.shutting_down_message,
        },
        error.GenerationFailed => .{
            .status_line = "500 Internal Server Error",
            .code = 500,
            .openai_type = "server_error",
            .anthropic_type = "api_error",
            .message = "generation failed",
        },
        error.ChatNeedsUserTurn => .{
            .status_line = "400 Bad Request",
            .code = 400,
            .openai_type = "invalid_request_error",
            .anthropic_type = "invalid_request_error",
            .message = "messages hold no user turn to answer: this model's chat template needs one",
        },
        error.ChatRoleUnknown => .{
            .status_line = "400 Bad Request",
            .code = 400,
            .openai_type = "invalid_request_error",
            .anthropic_type = "invalid_request_error",
            .message = blk: {
                try said.writer.print("a message role must be one of system, user, assistant or tool; got \"{s}\"", .{chat_mod.roleRefusal()});
                break :blk said.written();
            },
        },
        error.ChatTaskUnsupported => .{
            .status_line = "400 Bad Request",
            .code = 400,
            .openai_type = "invalid_request_error",
            .anthropic_type = "invalid_request_error",
            .message = blk: {
                try said.writer.print("messages[].task: {s}", .{chat_mod.taskRefusal()});
                break :blk said.written();
            },
        },
        error.ContinuationThoughtInContent => .{
            .status_line = "400 Bad Request",
            .code = 400,
            .openai_type = "invalid_request_error",
            .anthropic_type = "invalid_request_error",
            .message = "the continued assistant message holds a think close tag in its text: send its thought in reasoning_content (a thinking block on /v1/messages) and only the visible reply as content",
        },
        error.ContinuationDropsThought => .{
            .status_line = "400 Bad Request",
            .code = 400,
            .openai_type = "invalid_request_error",
            .anthropic_type = "invalid_request_error",
            .message = "the continued assistant message holds only its thought, and this model's chat template writes no thought for it in this request (a template whose thinking-off turns carry none drops it): turn thinking on, or send the visible reply so far as content",
        },
        error.ChatTemplateUnusable => .{
            .status_line = "500 Internal Server Error",
            .code = 500,
            .openai_type = "server_error",
            .anthropic_type = "api_error",
            .message = blk: {
                try said.writer.print("chat template unusable: {s}", .{chat_mod.templateRefusal()});
                break :blk said.written();
            },
        },
        else => .{
            .status_line = "500 Internal Server Error",
            .code = 500,
            .openai_type = "server_error",
            .anthropic_type = "api_error",
            .message = blk: {
                try said.writer.print("Internal server error: {s}", .{err_name.format(err)});
                break :blk said.written();
            },
        },
    };
    wire.message = try allocator.dupe(u8, wire.message);
    return wire;
}

/// Which stream a generative surface ends with its error event.
pub const ErrorSurface = union(enum) {
    openai,
    completions,
    anthropic,
    responses: *u64,
    gemini,
};

/// The error arm for every generative surface, streaming or not: before the SSE head the
/// stream gets the same response its non-streaming twin would; past it the same `type` and
/// `message` ride the surface's terminal `error` event.
pub fn sendGenerationError(allocator: std.mem.Allocator, stream: *Conn, err: anyerror, surface: ErrorSurface) !void {
    if (stream.write_state.hasError() or stream.peer_gone or err == error.WriteFailed) {
        server_state.slotRefusals().memory_context = null;
        server_state.slotRefusals().media = null;
        server_state.slotRefusals().forward = null;
        return;
    }
    const w = try mapGenerationError(allocator, err);
    defer w.deinit(allocator);

    if (!stream.sse_headers_sent) return http_conn.sendError(allocator, stream, w.status_line, .{ .openai = w.openai_type, .anthropic = w.anthropic_type }, w.message, w.code, "");

    switch (surface) {
        .openai, .completions => {
            const body = try w.envelope().openaiStreamFrame(allocator, surface == .completions);
            defer allocator.free(body);
            try stream.writeAllNoFlush(body);
            try stream.writeAll("data: [DONE]\n\n");
        },
        .anthropic => {
            const body = try w.envelope().anthropicStreamEvent(allocator);
            defer allocator.free(body);
            // Anthropic streams have no `[DONE]`; the `error` event is the terminator.
            try http_conn.sendAnthropicEvent(stream, "error", body);
        },
        .responses => |seq| {
            const body = try w.envelope().responsesStreamEvent(allocator);
            defer allocator.free(body);
            try http_conn.sendResponsesEvent(allocator, stream, seq, "error", body);
            // Same gate as the success path: no `[DONE]` over the WS bridge.
            if (stream.ws_mode == null) try stream.writeAll("data: [DONE]\n\n");
        },
        .gemini => {
            const body = try w.envelope().geminiStreamFrame(allocator);
            defer allocator.free(body);
            try stream.writeAll(body);
        },
    }
}

/// A client that vanished mid-generation, or a slot the cancel API ended, did not hit a token cap.
fn nonStreamFinishReason(end: DrainEnd, slot_reason: []const u8) []const u8 {
    return switch (end) {
        .client_gone => "client_disconnect",
        .cancelled => "cancelled",
        else => slot_reason,
    };
}

/// A generation result as the reply end handling reads it.
pub fn generatedOf(r: *const generate_mod.GenerationResult) reply_mod.Generated {
    return .{ .text = r.text, .source = r.stop_source, .finish_reason = r.finish_reason, .finish_details = r.finish_details };
}

pub const visibleToolPreamble = think_tags.visibleToolPreamble;

pub fn deliveredReasoning(capped: ?[]const u8, raw: ?[]const u8) ?[]const u8 {
    if (capped) |c| return if (c.len > 0) c else null;
    return raw;
}

/// How a chat reply's text spells its think tags. A constrained reply's payload is data, so its text is the model's bytes
/// as decoded.
pub fn replyReading(tok: *const Tokenizer, sampling: sampler.SamplingParams) reply_tags.Reading {
    return if (decode_constraints.payloadRouted(sampling.constraint)) .text else reply_tags.readingOf(tok);
}

/// Client stop sequences a non-stream surface hands the scheduler wait, so generation ends when one completes.
const StopSpec = struct {
    stops: []const []const u8 = &.{},
    /// Completions decode the raw continuation (null = chat decode); true drops flagged special tokens.
    completion_skip_special: ?bool = null,
    /// The client sent the prompt as token ids (`SubmitParams.keep_ids`).
    keep_ids: bool = false,
    /// Per-token top-k logprobs requested (`/v1/completions` `logprobs`); null = disabled.
    top_logprobs: ?u32 = null,
};

/// Feeds the stream path's `Gate` token by token. The answer is still cut by `stop_sequences.earliest`
/// over the whole decoded text, so generation ends only on a stop that text also contains.
const EarlyStop = struct {
    tok: *const Tokenizer,
    gate: stop_seq_mod.Gate,
    completion_skip_special: ?bool,
    decoder: reply_tags.ReplyDecoder = .{ .reading = .text },
    spent: bool = false,

    /// `ids` holds every token so far; the last one is new. True once the generation can end.
    fn observe(self: *EarlyStop, allocator: std.mem.Allocator, ids: []const u32) !bool {
        if (self.spent) return false;
        const id = ids[ids.len - 1];
        if (self.completion_skip_special) |skip| if (!request_arm.completionShowsToken(self.tok, id, skip)) return false;
        const piece = try self.decoder.decode(allocator, self.tok, id);
        defer allocator.free(piece);
        allocator.free(try self.gate.push(allocator, piece));
        if (self.gate.matched == null) return false;
        self.spent = true;
        const text = if (self.completion_skip_special) |skip|
            try request_arm.completionText(allocator, self.tok, ids, skip)
        else
            try reply_tags.decodeReply(allocator, self.tok, self.decoder.reading, ids);
        defer allocator.free(text);
        return stop_seq_mod.earliest(text, self.gate.stops) != null;
    }
};

/// What a request gives the server to continue a reply whose turn ended inside its thought
/// (`server.continue_after_thought`): the render a client-side `continue_final_message` of that thought-only reply gives.
pub const ThoughtResume = struct {
    chat_config: *const chat_mod.ChatConfig,
    messages: []const chat_mod.Message,
    tools_json: ?[]const u8,
    tool_choice_instruction: ?[]const u8,
    enable_thinking: bool,
    effort: ?[]const u8,
    /// The reply's end handling, as its surface settles it (`reply.Ask`).
    stops: []const []const u8,
    has_tools: bool,
    allow_parallel: bool,
    /// The request's tool_choice: a forced call stays forced in the continuation.
    tool_choice: tool_calls_mod.ToolChoice = .auto,
    /// Why this request is not continued; `finish_details` names it when its turn ends inside the thought.
    kept: ?reply_mod.ThoughtKept = null,

    /// What a request that cannot be continued is kept for, or null when it can be.
    pub fn keptFor(continue_final: bool, images: bool, constrained: bool) ?reply_mod.ThoughtKept {
        if (continue_final) return .continuation_request;
        if (images) return .images;
        if (constrained) return .json_schema;
        return null;
    }
};

const ThoughtStep = union(enum) {
    /// The turn did not end inside its thought, or the setting is off: the reply is the generation's own.
    none,
    /// It did, and is not continued: the `finish_details` naming why.
    kept: []const u8,
    /// The continuation's slot, the head slot's snapshotted accounting (since `replaceForContinuation`
    /// has already released the head slot to cleanup), its owned thought for a later recovery prompt, and the close
    /// tag carried before its tokens.
    continued: struct { slot: *scheduler_mod.Slot, head: slot_outcome.Head, thought: []u8, bridge: []u32 },
};

/// The first thought is part of the recovery continuation's history. Its message array and reasoning are owned here;
/// the second and final continuation never extends this history because no third continuation is allowed.
const ThoughtHistory = struct {
    messages: []chat_mod.Message = &.{},
    reasoning: ?[]u8 = null,

    fn set(self: *ThoughtHistory, allocator: std.mem.Allocator, base: []const chat_mod.Message, thought: []u8) !void {
        const turns = try allocator.alloc(chat_mod.Message, base.len + 1);
        errdefer allocator.free(turns);
        @memcpy(turns[0..base.len], base);
        turns[base.len] = .{ .role = "assistant", .content = "", .reasoning_content = thought };
        self.messages = turns;
        self.reasoning = thought;
    }

    fn resumed(self: *const ThoughtHistory, base: *const ThoughtResume) ThoughtResume {
        var r = base.*;
        r.messages = self.messages;
        return r;
    }

    fn deinit(self: *ThoughtHistory, allocator: std.mem.Allocator) void {
        if (self.messages.len > 0) allocator.free(self.messages);
        if (self.reasoning) |thought| allocator.free(thought);
    }
};

fn paramsOfActiveContinuation(params: *scheduler_mod.SubmitParams, slot: *const scheduler_mod.Slot) void {
    params.prompt_ids = slot.full_prompt;
    params.full_prompt = slot.full_prompt;
    params.max_tokens = slot.max_tokens;
    params.sampling = slot.sampling;
    params.may_continue = slot.may_continue;
    params.continuation_of = slot.continuation_of;
}

fn resizeLogprobs(allocator: std.mem.Allocator, logprobs: *?[]?generate_mod.TokenLogprob, len: usize) !void {
    const old = logprobs.* orelse return;
    if (old.len == len) return;
    const resized = try allocator.realloc(old, len);
    if (len > old.len) @memset(resized[old.len..], null);
    logprobs.* = resized;
}

/// After `slot`'s turn ends: whether it ended on its end-of-turn token with a thought and nothing else, and if so the
/// once-only continuation, atomically replacing `slot` in the scheduler, or why none runs. `params` is what `slot`
/// was submitted with. `force` holds the continuation's forced call, if any, until its slot completes.
fn continueAfterThought(allocator: std.mem.Allocator, sch: *scheduler_mod.Scheduler, tok: *const Tokenizer, r: *const ThoughtResume, slot: *scheduler_mod.Slot, generated: []const u32, params: scheduler_mod.SubmitParams, force: *?decode_constraints.CallForce) !ThoughtStep {
    if (!std.mem.eql(u8, slot.finish_reason, "stop") or slot.finish_details != null) return .none;
    const stop = slot.stopToken() orelse return .none;
    if (!spec_types.isEosId(stop, slot.eos_token_ids) or !server_state.continueAfterThought()) return .none;
    const reading = reply_tags.readingOf(tok);
    const text = try reply_tags.decodeReply(allocator, tok, reading, generated);
    defer allocator.free(text);
    const ask: reply_mod.Ask = .{
        .reading = reading,
        .stops = r.stops,
        .normalize = true,
        .has_tools = r.has_tools,
        .tools_json = r.tools_json,
        .allow_parallel = r.allow_parallel,
        .dialect = if (r.has_tools) try chat_mod.callDialect(allocator, r.chat_config) else null,
        .opens_think = request_arm.promptOpensThink(allocator, tok, params.prompt_ids),
    };
    const thought = (try reply_mod.soleThought(allocator, text, ask)) orelse return .none;
    var thought_transferred = false;
    defer if (!thought_transferred) allocator.free(thought);
    // The ordinary thought continuation remains once-only. Only a reply made solely of malformed tool markup earns
    // one recovery continuation; the caller's two-continuation cap prevents any further retry.
    if (params.continuation_of != null and !try reply_mod.malformedToolOnly(allocator, text, ask)) return .none;
    if (r.kept) |k| return keptThought(slot, k);
    const turns = try std.mem.concat(allocator, chat_mod.Message, &.{ r.messages, &.{.{ .role = "assistant", .content = "", .reasoning_content = thought }} });
    defer allocator.free(turns);
    const prompt = chat_mod.formatChat(allocator, tok, turns, r.chat_config, r.tools_json, r.tool_choice_instruction, r.enable_thinking, r.effort, true) catch |err| switch (err) {
        error.OutOfMemory => return err,
        error.ContinuationDropsThought => return keptThought(slot, .template_drops_thought),
        else => {
            log.warn("  [thought] the continuation did not render ({s}) req={d}\n", .{ err_name.format(err), slot.request_id });
            return keptThought(slot, .render_failed);
        },
    };
    defer allocator.free(prompt);
    // The continuation spends what the thought left of max_tokens, inside the prompt plus max_tokens the request was billed.
    const billed = params.prompt_ids.len + params.max_tokens;
    const left = @min(params.max_tokens -| slot.completion_tokens, billed -| prompt.len);
    if (left == 0) return keptThought(slot, .max_tokens);
    const head = slot_outcome.Head.of(slot, @intCast(slot.request_start_ts.untilNow(sch.io, .boot).nanoseconds));
    var next = params;
    // Keep the head's request id so every log line and cancelSlotById stay correlated to one request.
    next.request_id = head.request_id;
    // Hold this pass's metrics until the reader decides whether its malformed reply gets the one recovery pass.
    next.may_continue = true;
    next.continuation_of = head;
    next.prompt_ids = prompt;
    next.full_prompt = prompt;
    next.cached_tokens = 0;
    next.max_tokens = left;
    next.sampling = continuationSampling(allocator, tok, r, prompt, params.sampling, force);
    const bridge = if (think_tags.indexOfThinkCloseTag(reading, text, 0) == null) try tok.encode(allocator, think_tags.BARE_THINK_CLOSER) else try allocator.alloc(u32, 0);
    errdefer allocator.free(bridge);
    const cont = try sch.replaceForContinuation(slot, next);
    log.info("  [thought] ended its turn inside its thought: continued after its closed think block ({d} prompt tokens, {d} max_tokens left) req={d}\n", .{ prompt.len, left, cont.request_id });
    thought_transferred = true;
    return .{ .continued = .{ .slot = cont, .head = head, .thought = thought, .bridge = bridge } };
}

/// The request's sampling for its continuation, which starts after the closed thought.
fn continuationSampling(allocator: std.mem.Allocator, tok: *const Tokenizer, r: *const ThoughtResume, prompt: []const u32, base: sampler.SamplingParams, force: *?decode_constraints.CallForce) sampler.SamplingParams {
    var s = base;
    s.think_bound = null;
    // A recovery continuation replaces the previous pass's force before arming its own.
    if (force.*) |*f| f.deinit(allocator);
    force.* = null;
    // The prompt closed the thought, so a forced call is armed as an answer's: committed at the first token.
    force.* = request_arm.armCallForce(allocator, tok, r.chat_config, prompt, false, r.tool_choice, r.tools_json);
    s.call_force = if (force.*) |*f| f else null;
    return s;
}

fn keptThought(slot: *const scheduler_mod.Slot, k: reply_mod.ThoughtKept) ThoughtStep {
    log.info("  [thought] ended its turn inside its thought: not continued ({s}) req={d}\n", .{ @tagName(k), slot.request_id });
    return .{ .kept = k.details() };
}

/// What the continuation reused: its prompt's tokens the prefix cache restored, and its prefill time.
fn logContinuation(cont: *const scheduler_mod.Slot) void {
    log.debug("  [thought] {d} of {d} prompt tokens restored, prefill {d} us req={d}\n", .{ slot_outcome.settledCachedTokens(cont), cont.prompt_tokens, cont.prefill_ns / std.time.ns_per_us, cont.request_id });
}

/// The `finish_details` of a reply its continuation ended: the continuation's own loop/timeout stop, or that it ran.
fn continuedDetails(last: ?[]const u8) []const u8 {
    if (last) |d| {
        if (std.mem.eql(u8, d, "repetition_loop")) return reply_mod.thought_loop;
        if (std.mem.eql(u8, d, reply_mod.timeout_details)) return reply_mod.thought_timeout;
    }
    return reply_mod.thought_continued;
}

const DrainEnd = enum { done, client_gone, stopped, cancelled, failed };

/// Client-disconnect cancellation line across every HTTP surface, carrying the request id.
pub fn logClientCancel(reason: []const u8, request_id: u64) void {
    log.info("  [cancel] {s} — cancelling slot req={d}\n", .{ reason, request_id });
}

const DrainSlot = struct {
    ctx: *anyopaque,
    request_id: u64,
    wait_next_timeout: *const fn (*anyopaque, i64) ?scheduler_mod.NextResult,
    cancel_fn: *const fn (*anyopaque) void,
    cancel_on_stop_fn: *const fn (*anyopaque) void,

    fn fromSlot(slot: *scheduler_mod.Slot) DrainSlot {
        return .{
            .ctx = @ptrCast(slot),
            .request_id = slot.request_id,
            .wait_next_timeout = slotWaitNextTimeout,
            .cancel_fn = slotCancel,
            .cancel_on_stop_fn = slotCancelOnStop,
        };
    }

    fn slotWaitNextTimeout(ctx: *anyopaque, timeout_ms: i64) ?scheduler_mod.NextResult {
        const slot: *scheduler_mod.Slot = @ptrCast(@alignCast(ctx));
        return slot.waitNextTimeout(timeout_ms);
    }

    fn slotCancel(ctx: *anyopaque) void {
        const slot: *scheduler_mod.Slot = @ptrCast(@alignCast(ctx));
        slot.cancel();
    }

    fn slotCancelOnStop(ctx: *anyopaque) void {
        const slot: *scheduler_mod.Slot = @ptrCast(@alignCast(ctx));
        slot.cancelOnStop();
    }
};

/// Connection thread: collect the slot's tokens until it ends, the client leaves or `early` sees a stop complete.
fn drainSlotTokens(slot: DrainSlot, conn: ?*Conn, allocator: std.mem.Allocator, output_ids: *std.ArrayList(u32), early: ?*EarlyStop) !DrainEnd {
    const req_id: u64 = slot.request_id;
    while (true) {
        const nr = slot.wait_next_timeout(slot.ctx, Conn.STREAM_KEEPALIVE_MS) orelse {
            // Idle (long prefill). If the client is gone, cancel and serve
            // whatever accumulated — the response write will fail upstream,
            // which is fine; the win is freeing the GPU.
            if (conn) |c| {
                if (c.peerClosed()) {
                    logClientCancel("client disconnected while waiting (non-stream)", req_id);
                    slot.cancel_fn(slot.ctx);
                    return .client_gone;
                }
            }
            continue;
        };
        switch (nr) {
            .token => |t| try output_ids.append(allocator, t),
            .done => return .done,
            .cancelled => return .cancelled,
            .err => return .failed,
        }
        if (conn) |c| {
            if (c.peerClosed()) {
                logClientCancel("client disconnected while decoding (non-stream)", req_id);
                slot.cancel_fn(slot.ctx);
                return .client_gone;
            }
        }
        if (early) |e| if (try e.observe(allocator, output_ids.items)) {
            slot.cancel_on_stop_fn(slot.ctx);
            return .stopped;
        };
    }
}

/// `drainSlotTokens`, then, once the slot is cancelled (an early stop, the cancel API, a client that left), wait out
/// the inference pass still publishing and accounting it: its statistics are plain fields only a quiet slot lets the
/// caller read.
fn drainSettled(sch: *scheduler_mod.Scheduler, slot: *scheduler_mod.Slot, conn: ?*Conn, allocator: std.mem.Allocator, output_ids: *std.ArrayList(u32), early: ?*EarlyStop) !DrainEnd {
    const end = try drainSlotTokens(DrainSlot.fromSlot(slot), conn, allocator, output_ids, early);
    if (slot.cancelled.load(.acquire)) sch.quiesce(slot);
    return end;
}

/// Run a non-streaming generation through the scheduler. Returns the same
/// shape as `generate.generate` so the calling handler's response builder
/// is unchanged.
///
/// `deferred_media`: when non-null, ownership transfers into the slot, which
/// encodes it after the prefix restore. Each handler holds a per-request local;
/// it nulls its copy before passing here so its own `defer` doesn't double-free.
pub fn nonStreamingViaScheduler(
    allocator: std.mem.Allocator,
    sch: *scheduler_mod.Scheduler,
    lm: *LoadedModel,
    tok: *const Tokenizer,
    prompt_ids: []const u32,
    full_prompt: []const u32,
    max_tokens: u32,
    sampling: sampler.SamplingParams,
    eos_token_ids: []const u32,
    cached_tokens: u32,
    has_tools: bool,
    enable_thinking: bool,
    enable_drafter: bool,
    enable_mtp: bool,
    allow_batch_mtp: bool,
    timeout_ns: u64,
    deferred_media: ?*vision_queue.DeferredMedia,
    media_chain: []const prefix_cache_mod.MediaSpan,
    cache_key: u64,
    /// Wave 1.A: per-request KV-quant override; null = inherit scheduler default.
    kv_quant_override: ?trunk.KVQuantConfig,
    /// When non-null, the peer socket is probed on idle wakeups during the
    /// wait — a vanished client cancels the slot (aborting its prefill)
    /// instead of grinding out a ghost generation nobody will read.
    conn: ?*Conn,
    stop: StopSpec,
    /// Continue a turn that ends inside its thought (`server.continue_after_thought`); null on a surface with none.
    thought: ?*const ThoughtResume,
    /// The id the handler took for this request; null when no line named it before this call.
    request_id: ?u64,
) !generate_mod.GenerationResult {
    _ = enable_drafter;
    const params: scheduler_mod.SubmitParams = .{
        .request_id = request_id,
        .model = lm,
        .prompt_ids = prompt_ids,
        .full_prompt = full_prompt,
        .keep_ids = stop.keep_ids,
        .cached_tokens = cached_tokens,
        .has_tools = has_tools,
        .enable_thinking = enable_thinking,
        .sampling = sampling,
        .eos_token_ids = eos_token_ids,
        .max_tokens = max_tokens,
        .timeout_ns = timeout_ns,
        .enable_drafter = false,
        .drafter_block_size = lm.drafter_block_size,
        .allow_batch_mtp = allow_batch_mtp,
        .enable_mtp = enable_mtp and request_admission.mtpCapable(lm),
        .mtp = if (enable_mtp) lm.mtp else null,
        .mtp_depth = lm.mtp_depth,
        .deferred_media = deferred_media,
        .vision_key = prefix_cache_mod.chainKey(media_chain),
        .media_chain = media_chain,
        .session_tag = if (conn) |c| c.session_tag else @splat(0),
        .ablation = if (conn) |c| c.ablation else null,
        .cache_key = cache_key,
        .kv_quant_config = kv_quant_override,
        .may_continue = thought != null and server_state.continueAfterThought(),
        .top_logprobs = stop.top_logprobs,
    };
    // The continuation's forced call (if any) outlives `active_slot` (`defer` runs LIFO, so
    // `sch.complete(active_slot)` always runs before `force.deinit`).
    var force: ?decode_constraints.CallForce = null;
    defer if (force) |*f| f.deinit(allocator);
    var active_slot: *scheduler_mod.Slot = try sch.submit(params);
    defer sch.complete(active_slot);

    var output_ids = std.ArrayList(u32).empty;
    defer output_ids.deinit(allocator);

    // A completion's text is the model's raw bytes; a chat reply's spells its think tag tokens (`reply_tags.decodeReply`).
    const reading: reply_tags.Reading = if (stop.completion_skip_special == null) replyReading(tok, sampling) else .text;
    var early: ?EarlyStop = if (stop.stops.len > 0) .{
        .tok = tok,
        .gate = .{ .stops = stop.stops },
        .completion_skip_special = stop.completion_skip_special,
        .decoder = .{ .reading = reading },
    } else null;
    defer if (early) |*e| e.gate.deinit(allocator);
    var end = try drainSettled(sch, active_slot, conn, allocator, &output_ids, if (early) |*e| e else null);
    if (end == .failed) return slotFailure(active_slot);
    // Snapshot head-slot scalar metadata (and head logprobs if requested) before `continueAfterThought`
    // atomically releases the head slot to cleanup.
    const head_restore_ns = active_slot.restore_ns;
    const head_spec_mode = active_slot.spec_mode;
    const head_constraint_start = active_slot.constraintPayloadStart();
    var head_logprobs: ?[]?generate_mod.TokenLogprob = null;
    defer if (head_logprobs) |hlps| {
        for (hlps) |opt| if (opt) |lp| lp.deinit(allocator);
        allocator.free(hlps);
    };
    if (stop.top_logprobs != null) {
        const hlps = try allocator.alloc(?generate_mod.TokenLogprob, output_ids.items.len);
        @memset(hlps, null);
        head_logprobs = hlps;
        for (0..hlps.len) |i| {
            hlps[i] = try active_slot.takeLogprob(i, allocator);
        }
    }
    var head: ?slot_outcome.Head = null;
    var cont_from: usize = 0;
    var bridged: usize = 0;
    var details = active_slot.finish_details;
    var active_params = params;
    var history: ThoughtHistory = .{};
    defer history.deinit(allocator);
    var continuations: u8 = 0;
    while (end == .done and continuations < 2) {
        const base_resume = thought orelse break;
        if (continuations > 0 and stop.top_logprobs != null) {
            const completed_len = output_ids.items.len;
            try resizeLogprobs(allocator, &head_logprobs, completed_len);
            for (cont_from..completed_len) |i| head_logprobs.?[i] = try active_slot.takeLogprob(i - cont_from, allocator);
        }
        const resumed = if (continuations == 0) base_resume.* else history.resumed(base_resume);
        switch (try continueAfterThought(allocator, sch, tok, &resumed, active_slot, output_ids.items, active_params, &force)) {
            .none => break,
            .kept => |d| {
                details = d;
                break;
            },
            .continued => |c| {
                defer allocator.free(c.bridge);
                active_slot = c.slot;
                head = c.head;
                var thought_owned = true;
                defer if (thought_owned) allocator.free(c.thought);
                if (continuations == 0) {
                    try history.set(allocator, base_resume.messages, c.thought);
                    thought_owned = false;
                }
                continuations += 1;
                paramsOfActiveContinuation(&active_params, active_slot);
                try output_ids.appendSlice(allocator, c.bridge);
                try resizeLogprobs(allocator, &head_logprobs, output_ids.items.len);
                bridged += c.bridge.len;
                cont_from = output_ids.items.len;
                end = try drainSettled(sch, active_slot, conn, allocator, &output_ids, if (early) |*e| e else null);
                if (end == .failed) return slotFailure(active_slot);
                logContinuation(active_slot);
                details = continuedDetails(active_slot.finish_details);
            },
        }
    }
    slot_outcome.settleHeld(sch.metrics, active_slot);
    // An early stop or a cancel reports the tokens it returned, not the ones decoded past its end.
    const returned = end == .stopped or end == .cancelled;
    const prompt_tokens: u32 = if (head) |h| h.prompt_tokens else active_slot.prompt_tokens;
    const generated: u32 = active_slot.completion_tokens + if (head) |h| h.completion_tokens else 0;
    const prefill_ns = active_slot.prefill_ns + if (head) |h| h.prefill_ns else 0;
    const decode_ns = active_slot.decode_ns + if (head) |h| h.decode_ns else 0;

    // The scheduler measures prefill_ns / decode_ns per-slot directly. Pull
    // those instead of the old single-wall-clock approximation, which
    // double-counted total time into both phases.
    const settled_cached = if (head) |h| h.cached_tokens else slot_outcome.settledCachedTokens(active_slot);
    const prefill_tps = generate_mod.prefillTokensPerSec(prompt_tokens, settled_cached, prefill_ns);
    const decode_tps = generate_mod.tokensPerSec(generated, decode_ns);

    // A loop cut is a truncation, and the degenerate span is the part the
    // client must not get: an agent re-sends the cut turn as history, the
    // model reads its own loop back and resumes it — five loop-stops in a
    // row, each firing sooner than the last (live 2026-08-05, under pi).
    // Only reachable non-streaming: a delta cannot be retracted, so a
    // streaming client has already received the tail.
    const token_ids = try output_ids.toOwnedSlice(allocator);
    errdefer allocator.free(token_ids);
    const emit_ids = loopTrimmedIds(token_ids, if (active_slot.loop_trim_start) |t| cont_from + t else null);
    const text = try reply_tags.decodeReply(allocator, tok, reading, emit_ids);
    errdefer allocator.free(text);

    // Convert the generator's (token index, byte offset) payload boundary
    // into a byte offset inside `text`. The prefix decode uses the same
    // leading-space convention as the full text, so offsets are exact.
    var constraint_payload_byte: ?usize = null;
    if (head_constraint_start) |ps| {
        var pb: ?usize = ps.byte_offset;
        if (ps.token_index > 0) {
            if (ps.token_index <= emit_ids.len) {
                const prefix = reply_tags.decodeReply(allocator, tok, reading, emit_ids[0..ps.token_index]) catch null;
                if (prefix) |p| {
                    pb = p.len + ps.byte_offset;
                    allocator.free(p);
                } else pb = null;
            } else pb = null;
        }
        if (pb) |b| {
            if (b <= text.len) constraint_payload_byte = b;
        }
    }

    var token_logprobs: ?[]generate_mod.TokenLogprob = null;
    errdefer if (token_logprobs) |tlps| {
        for (tlps) |lp| lp.deinit(allocator);
        allocator.free(tlps);
    };
    if (stop.top_logprobs != null) {
        const list = try allocator.alloc(generate_mod.TokenLogprob, emit_ids.len);
        var filled: usize = 0;
        errdefer {
            for (list[0..filled]) |lp| lp.deinit(allocator);
            allocator.free(list);
        }
        for (0..emit_ids.len) |i| {
            const taken: ?generate_mod.TokenLogprob = if (head_logprobs) |hlps| blk: {
                if (i < hlps.len) {
                    const lp = hlps[i];
                    hlps[i] = null;
                    break :blk lp;
                }
                break :blk if (head != null and i >= cont_from)
                    try active_slot.takeLogprob(i - cont_from, allocator)
                else
                    null;
            } else null;
            list[i] = taken orelse .{
                .token_id = emit_ids[i],
                .logprob = 0.0,
                .top = try allocator.alloc(generate_mod.LogprobEntry, 0),
            };
            filled += 1;
        }
        token_logprobs = list;
    }

    return .{
        .text = text,
        .token_ids = token_ids,
        .prompt_tokens = prompt_tokens,
        .completion_tokens = if (returned) @intCast(token_ids.len - bridged) else generated,
        .finish_reason = nonStreamFinishReason(end, active_slot.finish_reason),
        .prefill_tps = prefill_tps,
        .decode_tps = decode_tps,
        .prefill_ns = prefill_ns,
        .decode_ns = decode_ns,
        .cached_tokens = settled_cached,
        .finish_details = details,
        .constraint_payload_byte = constraint_payload_byte,
        .restore_ns = head_restore_ns,
        .spec_mode = head_spec_mode,
        .token_logprobs = token_logprobs,
    };
}

/// Token-stream adapter that drives the streaming SSE state machine the same
/// way regardless of whether speculative decoding (drafter / MTP) is on. Each
/// `next()` call yields exactly one token (or null on EOS / max_tokens), so
/// the per-token state machine in `handleStreamingGeneration` /
/// `handleAnthropicStreaming` / `handleResponses` does not need to know
/// anything about multi-token batches that the drafter and MTP emit per step.
///
/// EOS-in-batch behavior: the stop token is NOT yielded — the loop just
/// terminates. This keeps tokens leaking past EOS impossible regardless of
/// where in an N-token batch the EOS lands.
///
/// `pending_buf` is a heap-owned pending buffer (the drafter yields up to
/// `block_size` tokens per step). Caller must `deinit`.
/// Source of streamed tokens. Either a legacy Generator (single-slot mlx on
/// the calling thread) or a Scheduler Slot (mlx on the scheduler's inference
/// thread, this thread reads via waitNext). `next()` yields one token id at
/// a time regardless of source. Post-generation stats are surfaced via the
/// `prompt_tokens` / `completion_tokens` / `finish_reason` fields populated
/// by `finalize()`.
pub const StreamingTokenStream = struct {
    /// Active source. Exactly one of `gen`/`slot` is set per stream.
    gen: ?*Generator = null,
    slot: ?*scheduler_mod.Slot = null,
    mode: StreamMode,
    eos_token_ids: []const u32,
    /// Pending tokens from a multi-token speculative step (legacy path only).
    /// Drained one at a time before the next call to nextMtp.
    pending_buf: std.ArrayList(u32) = .empty,
    pending_idx: usize = 0,
    finished: bool = false,

    /// Stats populated by `finalize()` after the stream ends. Consumers read
    /// these instead of touching the underlying gen/slot directly so the same
    /// post-generation code works for both legacy and scheduler paths.
    prompt_tokens: u32 = 0,
    cached_tokens: u32 = 0,
    completion_tokens: u32 = 0,
    finish_reason: []const u8 = "stop",
    /// Set only by the degenerate-tail guard (scheduler path). Rides the
    /// FINAL chunk beside `finish_reason`; the tokens themselves are already
    /// gone — a delta cannot be retracted, so streaming gets the signal, not
    /// the trim.
    finish_details: ?[]const u8 = null,
    /// Wall-clock ns for prefill / decode (scheduler path only; the legacy
    /// Generator path leaves these at 0, in which case the server omits the
    /// `timings` block from the usage chunk).
    prefill_ns: u64 = 0,
    decode_ns: u64 = 0,
    /// Tokens `nextOrIdle` has handed out: what a client stop sequence or a cancel leaves as the completion count.
    delivered: u32 = 0,
    /// Tokens `nextOrIdle` has handed out from the current `slot`; indexes `slot.takeLogprob` and resets across `resumeThought`.
    slot_delivered: usize = 0,
    /// The slot was cancelled under the reader before it finished (`NextResult.cancelled`).
    cancelled: bool = false,
    /// Continues a turn that ends inside its thought (`armThought`); `slot` is then the part generating now.
    thought: ?ThoughtArm = null,
    /// The slot's prefill progress wakes this reader (`return_progress`): an idle with nothing to read may be a
    /// chunk's store, so it re-reads the numbers instead of waiting out the keepalive.
    progress_wake: bool = false,
    /// Last popped token's logprobs (when `slot.top_logprobs != null`).
    last_logprob: ?generate_mod.TokenLogprob = null,

    const ThoughtArm = struct {
        sch: *scheduler_mod.Scheduler,
        tok: *const Tokenizer,
        render: *const ThoughtResume,
        params: scheduler_mod.SubmitParams,
        /// The thought part's tokens, read when its turn ends.
        ids: std.ArrayList(u32) = .empty,
        /// The thought part's snapshotted accounting once the continuation replaces its slot in place.
        head: ?slot_outcome.Head = null,
        /// The close tag handed out before the continuation's tokens.
        bridge: []u32 = &.{},
        bridge_at: usize = 0,
        /// Why the turn that ended inside its thought was not continued.
        kept: ?[]const u8 = null,
        /// Number of replacements, capped at the ordinary continuation plus one malformed-tool recovery.
        continuations: u8 = 0,
        history: ThoughtHistory = .{},
        /// The continuation's forced call, freed once its slot completes.
        force: ?decode_constraints.CallForce = null,
    };

    /// True once thought continuation atomically replaced the original head slot (already handed
    /// off to scheduler cleanup); callers must skip completing the original slot when true.
    pub fn headReplaced(self: *const StreamingTokenStream) bool {
        return if (self.thought) |t| t.head != null else false;
    }

    /// Phase A2-streaming: build a token stream backed by a scheduler Slot.
    /// `mode` is recorded for telemetry but doesn't drive next()'s dispatch
    /// (the scheduler's inference thread already routed drafter/MTP inside
    /// runSingleDecodeTick — this side just drains the resulting token ring).
    pub fn initFromSlot(slot: *scheduler_mod.Slot, mode: StreamMode, eos: []const u32) StreamingTokenStream {
        return .{
            .slot = slot,
            .mode = mode,
            .eos_token_ids = eos,
            .progress_wake = slot.return_progress,
        };
    }

    pub fn deinit(self: *StreamingTokenStream, allocator: std.mem.Allocator) void {
        if (self.last_logprob) |lp| {
            lp.deinit(allocator);
            self.last_logprob = null;
        }
        self.pending_buf.deinit(allocator);
        if (self.thought) |*t| {
            t.ids.deinit(allocator);
            allocator.free(t.bridge);
            if (t.head != null) t.sch.complete(self.slot.?);
            if (t.force) |*f| f.deinit(allocator);
            t.history.deinit(allocator);
        }
    }

    /// Continue the turn once when it ends inside its thought; `params` is what the stream's slot was submitted with.
    /// Callers must complete the original head slot only when `!self.headReplaced()`.
    pub fn armThought(self: *StreamingTokenStream, sch: *scheduler_mod.Scheduler, tok: *const Tokenizer, render: ?*const ThoughtResume, params: scheduler_mod.SubmitParams) void {
        const r = render orelse return;
        self.thought = .{ .sch = sch, .tok = tok, .render = r, .params = params };
    }

    /// At the end of the thought part: switch to the continuation when its turn ended inside its thought.
    fn resumeThought(self: *StreamingTokenStream, allocator: std.mem.Allocator) !bool {
        const t = if (self.thought) |*t| t else return false;
        if (t.continuations >= 2) return false;
        const s = self.slot.?;
        const resumed = if (t.continuations == 0) t.render.* else t.history.resumed(t.render);
        switch (try continueAfterThought(allocator, t.sch, t.tok, &resumed, s, t.ids.items, t.params, &t.force)) {
            .none => return false,
            .kept => |d| {
                t.kept = d;
                return false;
            },
            .continued => |c| {
                t.head = c.head;
                self.slot = c.slot;
                var thought_owned = true;
                defer if (thought_owned) allocator.free(c.thought);
                if (t.continuations == 0) {
                    try t.history.set(allocator, t.render.messages, c.thought);
                    thought_owned = false;
                }
                t.continuations += 1;
                paramsOfActiveContinuation(&t.params, c.slot);
                allocator.free(t.bridge);
                t.bridge = c.bridge;
                t.bridge_at = 0;
                t.ids.clearRetainingCapacity();
                self.slot_delivered = 0;
                return true;
            },
        }
    }

    /// `finalize` after the request's own stop sequence ended the stream: the slot is cancelled and waited
    /// out, and usage counts the tokens delivered, not the ones a speculative block decoded past the stop.
    pub fn finalizeStopped(self: *StreamingTokenStream, sch: *scheduler_mod.Scheduler) void {
        if (self.slot) |s| s.cancelOnStop();
        self.finalize(sch);
        self.completion_tokens = self.delivered;
    }

    /// Snapshot prompt/completion tokens + finish reason from the underlying
    /// source so callers can read them after the loop exits without having
    /// to know which source was active. Safe to call multiple times; idempotent.
    /// A cancelled slot is waited out first: a pass may still write the fields read here.
    pub fn finalize(self: *StreamingTokenStream, sch: *scheduler_mod.Scheduler) void {
        if (self.slot) |s| {
            if (s.cancelled.load(.acquire)) sch.quiesce(s);
            const head: ?slot_outcome.Head = if (self.thought) |t| t.head else null;
            slot_outcome.settleHeld(sch.metrics, s);
            if (head != null) logContinuation(s);
            self.prompt_tokens = if (head) |h| h.prompt_tokens else s.prompt_tokens;
            self.cached_tokens = if (head) |h| h.cached_tokens else slot_outcome.settledCachedTokens(s);
            // A cancel ends the stream on what it handed out; no finish set the slot's reason.
            self.completion_tokens = if (self.cancelled) self.delivered else s.completion_tokens + if (head) |h| h.completion_tokens else 0;
            self.finish_reason = if (self.cancelled) "cancelled" else s.finish_reason;
            self.finish_details = if (head != null) continuedDetails(s.finish_details) else if (self.thought) |t| t.kept orelse s.finish_details else s.finish_details;
            self.prefill_ns = s.prefill_ns + if (head) |h| h.prefill_ns else 0;
            self.decode_ns = s.decode_ns + if (head) |h| h.decode_ns else 0;
        } else if (self.gen) |g| {
            self.prompt_tokens = g.prompt_tokens;
            self.completion_tokens = g.completion_tokens;
            self.finish_reason = g.finish_reason;
            self.finish_details = g.finish_details;
        }
    }

    /// The finalized stream as the result a non-stream generation returns: the one place the stats are copied.
    /// `gate_matched` is the stop the stream's `Gate` matched (null when none): `text` is what the gate delivered, cut before it.
    pub fn result(self: *const StreamingTokenStream, text: []u8, token_ids: []u32, finish_reason: []const u8, constraint_payload_byte: ?usize, gate_matched: ?[]const u8) generate_mod.GenerationResult {
        return .{
            .text = text,
            .token_ids = token_ids,
            .prompt_tokens = self.prompt_tokens,
            .completion_tokens = self.completion_tokens,
            .finish_reason = finish_reason,
            .prefill_tps = generate_mod.prefillTokensPerSec(self.prompt_tokens, self.cached_tokens, self.prefill_ns),
            .decode_tps = generate_mod.tokensPerSec(self.completion_tokens, self.decode_ns),
            .prefill_ns = self.prefill_ns,
            .decode_ns = self.decode_ns,
            .cached_tokens = self.cached_tokens,
            .finish_details = self.finish_details,
            .constraint_payload_byte = constraint_payload_byte,
            .restore_ns = if (self.slot) |sl| sl.restore_ns else null,
            .spec_mode = if (self.slot) |sl| sl.spec_mode else .none,
            .stop_source = .{ .gated = gate_matched },
        };
    }

    const NextOrIdle = union(enum) { token: u32, done, idle };

    /// `next` with an idle timeout (scheduler path only): returns `.idle`
    /// after `timeout_ms` with no progress so the caller can poll the peer
    /// socket and emit SSE keepalives during long prefills. The local-
    /// generator path computes synchronously and never idles.
    pub fn takeLastLogprob(self: *StreamingTokenStream) ?generate_mod.TokenLogprob {
        const lp = self.last_logprob;
        self.last_logprob = null;
        return lp;
    }

    pub fn nextOrIdle(self: *StreamingTokenStream, allocator: std.mem.Allocator, timeout_ms: i64) !NextOrIdle {
        while (self.slot) |s| {
            if (self.thought) |*t| if (t.bridge_at < t.bridge.len) {
                if (self.last_logprob) |old| {
                    old.deinit(allocator);
                    self.last_logprob = null;
                }
                t.bridge_at += 1;
                return .{ .token = t.bridge[t.bridge_at - 1] };
            };
            if (self.finished) return .done;
            const nr = (if (self.progress_wake) s.waitNextProgressTimeout(timeout_ms) else s.waitNextTimeout(timeout_ms)) orelse return .idle;
            switch (nr) {
                .token => |t| {
                    if (s.top_logprobs != null) {
                        if (self.last_logprob) |old| {
                            old.deinit(allocator);
                            self.last_logprob = null;
                        }
                        self.last_logprob = try s.takeLogprob(self.slot_delivered, allocator);
                    }
                    self.slot_delivered += 1;
                    self.delivered += 1;
                    if (self.thought) |*th| if (th.continuations < 2) try th.ids.append(allocator, t);
                    return .{ .token = t };
                },
                .done => {
                    if (try self.resumeThought(allocator)) continue;
                    self.finished = true;
                    return .done;
                },
                .cancelled => {
                    self.finished = true;
                    self.cancelled = true;
                    return .done;
                },
                .err => return slotFailure(s),
            }
        }
        if (try self.next(allocator)) |t| {
            self.delivered += 1;
            return .{ .token = t };
        }
        return .done;
    }

    /// Yield the next decoded token id, or null if generation is complete.
    /// Mirrors the contract of `Generator.next` for the regular path.
    fn next(self: *StreamingTokenStream, allocator: std.mem.Allocator) !?u32 {
        // Scheduler path: drain the slot's output ring one token at a time.
        // The inference thread already handled regular/drafter/MTP dispatch
        // via runSingleDecodeTick; we just consume what it pushed.
        if (self.slot) |s| {
            if (self.finished) return null;
            switch (s.waitNext()) {
                .token => |t| return t,
                .done => {
                    self.finished = true;
                    return null;
                },
                .cancelled => {
                    self.finished = true;
                    self.cancelled = true;
                    return null;
                },
                .err => return slotFailure(s),
            }
        }
        // Drain any pending tokens from a previous speculative step FIRST,
        // before honoring `self.finished`. The drafter/MTP branches set
        // `self.finished = true` mid-batch when an EOS lands at index > 0;
        // tokens *before* that EOS were pushed to pending_buf and must still
        // flush before we terminate. Skipping the drain here would silently
        // truncate the last few output tokens (observed on Gemma 4 drafter
        // with `print(sum_two(10, 20))` losing its trailing `))`).
        if (self.pending_idx < self.pending_buf.items.len) {
            const tok = self.pending_buf.items[self.pending_idx];
            self.pending_idx += 1;
            return tok;
        }
        // Reset the pending buffer once drained so the speculative path can
        // refill it.
        if (self.pending_idx > 0) {
            self.pending_buf.clearRetainingCapacity();
            self.pending_idx = 0;
        }

        if (self.finished) return null;

        const gen = self.gen orelse {
            self.finished = true;
            return null;
        };
        switch (self.mode) {
            .regular => return gen.next(allocator),
            .mtp => {
                // Mirror the drafter branch — `nextMtp` returns the same
                // `{tokens, accepted_tokens}` shape. Stop at the first EOS so
                // tokens after an EOS at index 0 never leak.
                const r = (try spec_dispatch.nextMtp(gen, allocator)) orelse return null;
                defer allocator.free(r.tokens);
                const taken = try takeSpecBatchTokens(allocator, r.tokens, self.eos_token_ids, &self.pending_buf);
                if (taken.hit_eos) {
                    gen.done = true;
                    gen.finish_reason = "stop";
                    self.finished = true;
                }
                if (taken.first) |tok| return tok;
                self.finished = true;
                return null;
            },
            .drafter => unreachable,
        }
    }
};

const SpecBatchTake = struct {
    first: ?u32 = null,
    hit_eos: bool = false,
};

/// Extracts tokens from one speculative decode batch up to (and excluding) the first EOS token.
/// If index 0 is EOS, stops immediately with `first == null` and leaves `pending_buf` untouched.
fn takeSpecBatchTokens(
    allocator: std.mem.Allocator,
    tokens: []const u32,
    eos_token_ids: []const u32,
    pending_buf: *std.ArrayList(u32),
) !SpecBatchTake {
    if (tokens.len == 0) return .{};
    if (spec_types.isEosId(tokens[0], eos_token_ids)) {
        return .{ .hit_eos = true };
    }
    var hit_eos = false;
    for (tokens[1..]) |tok| {
        if (spec_types.isEosId(tok, eos_token_ids)) {
            hit_eos = true;
            break;
        }
        try pending_buf.append(allocator, tok);
    }
    return .{ .first = tokens[0], .hit_eos = hit_eos };
}

/// One `prompt_progress` chunk: llama.cpp's shape on sushi's chat chunk —
/// an assistant delta with no content yet plus the top-level `prompt_progress`
/// object. Shipped while the prefill runs, when the request set
/// `return_progress`. The four values read like llama.cpp's: the overall
/// progress is `processed/total`, the timed progress is
/// `(processed-cache)/(total-cache)`.
/// How often a `return_progress` stream may ship a chunk while the prefill runs: a fast prefill's per-chunk wakes
/// report the latest numbers at this cadence instead of flooding the stream.
pub const PROGRESS_INTERVAL_MS: i64 = 250;

/// The numbers one `prompt_progress` chunk carries, read off a slot's atomics, with `cache <= processed <= total`
/// guaranteed even if respelling changed `full_prompt.len` after submission.
pub const PrefillNumbers = struct {
    total: u64,
    cache: u64,
    processed: u64,
    time_ms: u64,

    pub fn of(slot: *const scheduler_mod.Slot, fallback_total: usize) PrefillNumbers {
        const raw_processed = slot.prefill_progress.processed.load(.acquire);
        const raw_cache = slot.prefill_progress.cache.load(.acquire);
        const raw_total = slot.prefill_progress.total.load(.acquire);
        const total: u64 = if (raw_total > 0) raw_total else fallback_total;
        const processed = @min(raw_processed, total);
        const cache = @min(raw_cache, processed);
        return .{
            .total = total,
            .cache = cache,
            .processed = processed,
            .time_ms = slot.prefill_progress.elapsed_ms.load(.monotonic),
        };
    }

    pub fn finalOf(slot: *const scheduler_mod.Slot, fallback_total: usize) PrefillNumbers {
        const n = of(slot, fallback_total);
        return .{
            .total = n.total,
            .cache = @min(n.cache, n.total),
            .processed = n.total,
            .time_ms = n.time_ms,
        };
    }

    pub fn movedFrom(self: PrefillNumbers, seen: PrefillNumbers) bool {
        return self.processed != seen.processed or self.time_ms != seen.time_ms or self.cache != seen.cache or self.total != seen.total;
    }
};

/// The same progress report on a `/v1/completions` stream: llama.cpp's shape
/// on sushi's text-completion chunk, an empty `text` where the chat chunk
/// carries the empty assistant delta.
pub fn sendCompletionProgressChunk(
    allocator: std.mem.Allocator,
    stream: *Conn,
    cmpl_id: i64,
    created_ts: i64,
    model_name: []const u8,
    total: u64,
    cache: u64,
    processed: u64,
    time_ms: u64,
) !void {
    const chunk = try std.fmt.allocPrint(allocator,
        \\{{"id":"cmpl-{d}","object":"text_completion.chunk","created":{d},"model":"{s}","system_fingerprint":"sushi","choices":[{{"index":0,"text":"","logprobs":null,"finish_reason":null}}],"prompt_progress":{{"total":{d},"cache":{d},"processed":{d},"time_ms":{d}}}}}
    , .{ cmpl_id, created_ts, model_name, total, cache, processed, time_ms });
    defer allocator.free(chunk);
    http.logHttpSseData(chunk);
    try stream.writeAllNoFlush("data: ");
    try stream.writeAllNoFlush(chunk);
    try stream.writeAllNoFlush("\n\n");
    try stream.flush();
}

pub const LoadRefusal = struct { type: []const u8, message: []const u8, retry_after: ?u32 = null };

/// Exhaustive refusal mapping for every error preserved across the registry boundary.
/// Zero `else =>` wildcard: adding an error to `model_registry.PreservedLoadError` fails to compile
/// until its HTTP refusal type and message are defined here.
pub fn preservedLoadRefusal(err: model_registry_mod.PreservedLoadError) LoadRefusal {
    return switch (err) {
        error.InsufficientMemory => .{ .type = "out_of_memory", .message = http.insufficient_free_memory_message },
        error.ContextSizeAboveKvTokens => .{ .type = "context_size_above_kv_tokens", .message = "--ctx-size, or this model's saved ctx_size, is above its max_kv_tokens, the tokens its requests may hold together. Lower it, or raise max_kv_tokens." },
        error.ContextSizeAboveWindow => .{ .type = "context_size_above_window", .message = "--ctx-size, or this model's saved ctx_size, is above the context window the model has under its yarn_factor and --config-overrides. Lower it, or raise yarn_factor." },
        error.LaunchFlagUnsupported => .{ .type = "launch_flag_unsupported", .message = "A launch flag this server was started with has no effect on this model. The server log names the flag; restart without it." },
        error.PrefillChunkSettingRefused => .{ .type = "prefill_chunk_setting_refused", .message = "This model's saved prefill_chunk_min or prefill_chunk_max is one it cannot run. The server log names it; change it in the model's settings." },
        error.GlmKvQuantUnsupported => .{ .type = "kv_quant_unsupported", .message = "The KV-cache quantization in force (--kv-quant or the model's saved kv_quant) is not one this model stores. The server log names the accepted widths." },
        error.ArchitectureUnsupported => .{ .type = "architecture_unsupported", .message = "This checkpoint's model_type is not served by this build, which loads " ++ arch_packs.served_list ++ "." },
        error.CoolerRequired => .{ .type = "cooler_format_unsupported", .message = "This checkpoint format is not supported by Sushi Cooler (pure affine / MXFP4 checkpoints are unsupported in Sushi 2.0; serve a Sushi STQ/EXL3 pack or the BF16 checkpoint)." },
        error.ModelFormatUnsupported => .{ .type = "model_format_unsupported", .message = "This checkpoint's file format is not supported. Serve a safetensors checkpoint (" ++ arch_packs.served_types_or ++ ")." },
        error.ExpertCacheDoesNotFit => .{ .type = "expert_cache_does_not_fit", .message = "Not enough memory to load this model: its SSD streaming memory and what serving needs beside it do not fit under the GPU memory limit. Lower Memory budget (GiB) in its settings (--memory-budget-gb), or quit other apps or unload another model." },
        error.ExpertStreamingMtpUnsupported => .{ .type = "expert_streaming_mtp_unsupported", .message = expert_plan.MTP_UNSUPPORTED },
        error.MtpHeadMissing => .{ .type = "mtp_head_missing", .message = "--mtp, or this model's saved mtp, asks for a drafting head this pack does not ship. Restart with --no-mtp." },
        error.ExpertStreamingRequired => .{ .type = "expert_streaming_required", .message = streaming_budget.budget_required_message },
        error.ExpertStreamingUnsupportedLayout => .{ .type = "expert_streaming_unsupported_layout", .message = arch_load.refusalText(.expert_streaming_unsupported_layout) orelse "This checkpoint has no complete expert-bank layout this build can stream. Check the pack and all indexed shards." },
        error.ExpertSlabImportCopied => .{ .type = "expert_slab_import_copied", .message = "The engine copied the expert slab instead of aliasing it, so this machine cannot stream experts zero-copy. Report the Mac model and macOS version." },
        error.ExpertLayoutUnsupported => .{ .type = "expert_layout_unsupported", .message = "This checkpoint's routed experts are not a pack layout this build can load. An EXL3 pack's expert_quant names format exl3, a k, and codebook mcg or mul1, or format stq and codebook std1, spec1 or pair1 (with their codebook_table and codebook_digest); re-convert the pack." },
        error.TrellisGroupMissing => .{ .type = "trellis_group_missing", .message = "A trellis rate group or projection tensor is missing." },
        error.TrellisGroupNameInvalid => .{ .type = "trellis_group_name_invalid", .message = "Trellis rate groups must use contiguous g0 through g31 names." },
        error.TrellisMixedGroupLayout => .{ .type = "trellis_mixed_group_layout", .message = "A layer mixes grouped and ungrouped trellis tensors." },
        error.TrellisGroupGeometry => .{ .type = "trellis_group_geometry", .message = "Trellis group expert counts or projection dimensions disagree." },
        error.TrellisGroupDtype => .{ .type = "trellis_group_dtype", .message = "Trellises must be U16 and axis scales must be F16." },
        error.TrellisRouterWidthMismatch => .{ .type = "trellis_router_width_mismatch", .message = "The router width must equal the sum of its layer expert group sizes." },
        error.TrellisTopKExceedsExperts => .{ .type = "trellis_topk_exceeds_experts", .message = "The routed top-k exceeds this layer expert count." },
        error.TrellisRaggedStreamingUnsupported => .{ .type = "trellis_ragged_streaming_unsupported", .message = "Trellis rate groups and pruned expert layers require resident loading." },
        error.TrellisRateGroupsUnsupported => .{ .type = "trellis_rate_groups_unsupported", .message = arch_load.refusalText(.trellis_rate_groups_unsupported) orelse "This model serves one rate per layer; a rate-grouped layer needs a model that reads rate groups." },
        error.TrellisRouterGroupsUnsupported => .{ .type = "trellis_router_groups_unsupported", .message = "Reordered or pruned trellis experts require n_group=1 routing." },
        error.TrellisTopKExceedsReduceBank => .{ .type = "trellis_topk_exceeds_reduce_bank", .message = "This trellis pack's num_experts_per_tok exceeds the decode reduce-bank (32). Re-convert with top-k <= 32." },
        error.TrellisRateGroupsStreamingUnsupported => .{ .type = "trellis_rate_groups_streaming_unsupported", .message = "SSD streaming does not support trellis rate-group (.gN) packs. Use uniform leading-index expert banks." },
        error.TrellisGateUpRateMismatch => .{ .type = "trellis_gate_up_rate_mismatch", .message = "The trellis gate and up projections must use the same packed rate." },
        error.TrellisGeometry => .{ .type = "trellis_geometry", .message = "This trellis pack has a routed-expert trellis this build cannot decode, or one that disagrees with the expert count, shape or k its config.json names. Re-convert the pack." },
        error.TrellisWindowUnsupported => .{ .type = "trellis_window_unsupported", .message = "This trellis pack names a codeword window this build cannot decode: expert_quant.window must be an integer from 8 to 16, 18 or \"16+18\" (pair1 only), or absent for 16." },
        error.TrellisTileOrderUnsupported => .{ .type = "trellis_tile_order_unsupported", .message = "This pack's routed experts are stored in a tile order this model does not read: pair_major is read by DeepSeek-V4.1-Flash only (docs/pack-format.md#tile-order)." },
        error.TrellisTileOrderMixed => .{ .type = "trellis_tile_order_mixed", .message = "This pack stores some routed trellis tensors as trellis and some as trellis_pm. Re-convert the pack." },
        error.TrellisTileOrderMismatch => .{ .type = "trellis_tile_order_mismatch", .message = "This pack's routed trellis tensor names do not match the tile_order its config.json names. Re-convert the pack, or fix expert_quant to match." },
        error.TrellisTileOrderNeedsGroups => .{ .type = "trellis_tile_order_needs_groups", .message = "A pair_major pack stores every routed layer as rate groups (gN); this layer is not." },
        error.PackRevisionMixed => .{ .type = "pack_revision_mixed", .message = "This pack folder mixes shards of two pack revisions, or has an unstamped shard in a stamped pack; the server log names the files. Run `sushi pull <name>` again or re-download the pack." },
        error.KvOffloadSlabTooSmall => .{ .type = "kv_offload_slab_too_small", .message = "--kv-offload on, or this server's saved kv_offload, needs more RAM for the offload slab pool than the memory left after the model loads provides. Lower --max-concurrent or --ctx-size, free memory, or use --kv-offload off." },
        error.KvOffloadDirInvalid => .{ .type = "kv_offload_dir_invalid", .message = "--kv-offload-dir, or this server's saved kv_offload_dir, is not a directory the server can create and write for offloaded KV pages (a symlink or a read-only location is refused). The server log names the path; pass a writable directory." },
        error.KvOffloadDiskInsufficient => .{ .type = "kv_offload_disk_insufficient", .message = "Not enough free SSD space for SSD KV-cache offload at the requested context size and concurrency. Lower --ctx-size or --max-concurrent, use a narrower --kv-quant, free disk space, or point --kv-offload-dir to a volume with more room." },
        error.TrellisShardStampMismatch => .{ .type = "trellis_shard_stamp_mismatch", .message = "A trellis shard in this pack was written for a different decoder than config.json's expert_quant names (k, codebook or window). Re-convert the pack, or fix expert_quant to match the shards." },
        error.TrellisCodebookTableUnknown => .{ .type = "trellis_codebook_table_unknown", .message = "This STQ pack names no codebook table this build holds: expert_quant.codebook_table must be one of std1, spec1-w15, spec1-w16 or pair1-w16-v1. A pack that names no table is reconverted." },
        error.TrellisCodebookTableDigestMismatch => .{ .type = "trellis_codebook_table_digest_mismatch", .message = "This STQ pack's expert_quant.codebook_digest is not its codebook table's digest in this build. Re-convert the pack." },
        error.TrellisCodebookTableWindowMismatch => .{ .type = "trellis_codebook_table_window_mismatch", .message = "The PAIR1 codebook table this STQ pack names decodes only at its supported windows (pair1-w16-v1: 16, 18, or \"16+18\"), not at expert_quant.window." },
        error.TrellisCodebookTableCodebookMismatch => .{ .type = "trellis_codebook_table_codebook_mismatch", .message = "The codebook table this STQ pack names is for another codebook than expert_quant.codebook." },
        error.TrellisCodebookTableRateMissing => .{ .type = "trellis_codebook_table_rate_missing", .message = "This STQ pack has a routed bank at a rate its codebook table has no row for (each table covers the even n it lists: spec1-w15 n16 to n128, the others n24 to n64)." },
        error.TrellisCodebookTableLegacyConfig => .{ .type = "trellis_codebook_table_legacy_config", .message = "This pack's expert_quant names a codebook table by a digest from before the table grew (spec1-w15 2ac2594d, now 37f72431). Re-convert the pack." },
        error.TrellisCodebookTableUndecodable => .{ .type = "trellis_codebook_table_undecodable", .message = "This STQ pack's codebook table holds PAIR1 constants this build's kernels have not compiled." },
        error.ConflictingBudgetSettings => .{ .type = "conflicting_budget_settings", .message = streaming_budget.budget_settings_conflict_msg },
        error.WeightBudgetExceedsMemoryBudget => .{ .type = "weight_budget_exceeds_memory_budget", .message = streaming_budget.weight_exceeds_memory_msg },
        error.SsdBudgetBelowResident => .{ .type = "ssd_budget_below_resident", .message = "This model's memory or weight budget is too small to load it: raise Memory budget (GiB) (--memory-budget-gb) or Weight budget (GiB) (--weight-budget-gb) in its settings." },
        error.SsdBudgetBelowVision => .{ .type = "ssd_budget_below_vision", .message = arch_load.refusalText(.ssd_budget_below_vision) orelse "--memory-budget-gb / --weight-budget-gb cannot hold the vision tower (--vision) beside the minimum expert cache. Raise the budget or pass --no-vision." },
        error.SsdBudgetExceedsWiredLimit => .{ .type = "ssd_budget_exceeds_wired_limit", .message = "Not enough memory to load this model: its SSD streaming memory and the context it plans are more than this Mac's GPU memory limit. Lower Memory budget (GiB) (--memory-budget-gb) or Weight budget (GiB) (--weight-budget-gb) in its settings." },
    };
}

comptime {
    err_name.assertKnown(model_registry_mod.PreservedLoadError || error{
        MediaRefused,
        GenerationOutOfMemory,
        OutOfMemory,
        PrefillChunkDoesNotFit,
        TransientCapExceeded,
        PrefillDoesNotFit,
        EmptyPrompt,
        ServerShutdown,
        Shutdown,
        GenerationFailed,
        ChatNeedsUserTurn,
        ChatRoleUnknown,
        ChatTaskUnsupported,
        ContinuationThoughtInContent,
        ContinuationDropsThought,
        ChatTemplateUnusable,
        PackDownloading,
        ResidentModelsCapReached,
        NotEnoughMemory,
    });
}

pub fn loadRefusalFor(err: anyerror) ?LoadRefusal {
    if (model_registry_mod.asPreservedLoadError(err)) |preserved| return preservedLoadRefusal(preserved);
    return switch (err) {
        error.NotEnoughMemory => .{ .type = "out_of_memory", .message = http.not_enough_memory_message },
        error.ResidentModelsCapReached => .{ .type = "resident_models_cap", .message = http.resident_models_cap_message, .retry_after = http.BUSY_RETRY_AFTER_SECS },
        else => null,
    };
}

test "preserved load refusals round-trip and obey wording contracts" {
    const t = std.testing;
    inline for (@typeInfo(model_registry_mod.PreservedLoadError).error_set.error_names.?) |ename| {
        const err = @field(model_registry_mod.PreservedLoadError, ename);
        const refusal = preservedLoadRefusal(err);
        try t.expect(refusal.type.len > 0 and refusal.message.len > 0);
        try t.expectEqual(err, model_registry_mod.ModelRegistry.loadErrorFromName(ename));
        const via_any = loadRefusalFor(err) orelse return error.TestUnexpectedResult;
        try t.expectEqualStrings(refusal.type, via_any.type);
        try t.expectEqualStrings(refusal.message, via_any.message);
    }
    for (model_registry_mod.preserved_load_error_aliases) |alias| {
        try t.expect(loadRefusalFor(model_registry_mod.ModelRegistry.loadErrorFromName(alias.name)) != null);
    }
    try t.expect(loadRefusalFor(error.LoadFailed) == null);
    try t.expect(loadRefusalFor(error.UnknownModelId) == null);

    try t.expect(std.mem.indexOf(u8, preservedLoadRefusal(error.SsdBudgetBelowVision).message, "--vision") != null);
    try t.expect(std.mem.indexOf(u8, preservedLoadRefusal(error.ExpertStreamingRequired).message, "--memory-budget-gb") != null);
    try t.expect(std.mem.indexOf(u8, preservedLoadRefusal(error.ArchitectureUnsupported).message, arch_packs.served_list) != null);
    try t.expect(std.mem.indexOf(u8, preservedLoadRefusal(error.ModelFormatUnsupported).message, arch_packs.served_types_or) != null);
    for ([_][]const u8{
        PREFILL_NOFIT_MSG,
        preservedLoadRefusal(error.ExpertCacheDoesNotFit).message,
        preservedLoadRefusal(error.SsdBudgetExceedsWiredLimit).message,
    }) |fixed_msg| {
        try t.expect(std.mem.indexOf(u8, fixed_msg, "smaller") == null);
    }
    const not_enough = loadRefusalFor(error.NotEnoughMemory) orelse return error.TestUnexpectedResult;
    try t.expectEqualStrings("out_of_memory", not_enough.type);
    try t.expectEqualStrings(http.not_enough_memory_message, not_enough.message);
    try t.expect(not_enough.retry_after == null);
    try t.expect(std.mem.indexOf(u8, http.not_enough_memory_message, "--max-resident-mem") != null);
    try t.expect(std.mem.indexOf(u8, http.not_enough_memory_message, "resident-model budget") != null);
    try t.expect(std.mem.indexOf(u8, http.not_enough_memory_message, "retry after current requests") == null);
    try t.expect(std.mem.indexOf(u8, http.not_enough_memory_message, "free memory") == null);
    try t.expect(std.mem.indexOf(u8, http.insufficient_free_memory_message, "Skip the memory check before loading") != null);
    try t.expect(std.mem.indexOf(u8, http.insufficient_free_memory_message, "--skip-mem-preflight") != null);
    const cap = loadRefusalFor(error.ResidentModelsCapReached) orelse return error.TestUnexpectedResult;
    try t.expect(std.mem.indexOf(u8, cap.message, "--max-resident-models") != null);
    try t.expect(std.mem.indexOf(u8, cap.message, "--max-resident-mem") == null);
    try t.expect(cap.retry_after != null);
}

test "userWireWarning, which spans every loaded model, offers no smaller pack" {
    var buf: [384]u8 = undefined;
    const gib: u64 = 1 << 30;
    const text = bills_refusal.userWireWarning(&buf, 117 * gib, .{ 116 * gib, 116 * gib }, 0, 128 * gib).?;
    try std.testing.expect(std.mem.indexOf(u8, text, "smaller") == null);
}

pub fn sendNamedLoadRefusal(allocator: std.mem.Allocator, stream: *Conn, scheduler: *scheduler_mod.Scheduler, id: []const u8, err: anyerror, report: *const scheduler_mod.LoadReport) !bool {
    if (err == error.PackDownloading) {
        var gate_buf: [512]u8 = undefined;
        const entry = scheduler.registry.resolveEntry(id) catch null;
        const why = (if (entry) |e| scheduler.registry.loadBlocked(&gate_buf, e) else null) orelse
            "A download into this model's folder was running: load it again";
        try http_conn.sendErrorResponse(allocator, stream, "409 Conflict", "pack_downloading", why, 409);
        return true;
    }
    const refusal = loadRefusalFor(err) orelse return false;
    // Only this request's own load names a context: a fast answer from a stored failure is never a refusal.
    const context = if (err == error.InsufficientMemory) report.context else null;
    const message = try loadRefusalMessage(allocator, err, refusal, context, report.refusalText());
    defer allocator.free(message);
    var retry_buf: [40]u8 = undefined;
    const retry = if (refusal.retry_after) |secs| std.fmt.bufPrint(&retry_buf, "Retry-After: {d}\r\n", .{secs}) catch "" else "";
    try http_conn.sendErrorResponseWithHeaders(allocator, stream, "503 Service Unavailable", refusal.type, message, 503, retry);
    return true;
}

/// The message a load refusal's answer carries: the text the load wrote when it wrote one (the memory check's names the
/// bound and what to free or change), else the refusal's own. The caller frees it.
pub fn loadRefusalMessage(allocator: std.mem.Allocator, err: anyerror, refusal: LoadRefusal, context: ?model_registry_mod.MemoryContextRefusal, text: ?[]const u8) ![]u8 {
    const written = err == error.InsufficientMemory or err == error.ConflictingBudgetSettings or err == error.WeightBudgetExceedsMemoryBudget or err == error.ContextSizeAboveWindow or err == error.ContextSizeAboveKvTokens or err == error.LaunchFlagUnsupported or err == error.PrefillChunkSettingRefused or err == error.GlmKvQuantUnsupported or
        err == error.SsdBudgetExceedsWiredLimit or err == error.ExpertCacheDoesNotFit or err == error.SsdBudgetBelowResident or err == error.SsdBudgetBelowVision or err == error.NotEnoughMemory or err == error.KvOffloadDiskInsufficient;
    if (written) if (text) |t| return allocator.dupe(u8, t);
    if (context) |c| return bills_mod.memoryContextRefusalMessage(allocator, c);
    return allocator.dupe(u8, refusal.message);
}

test "a request refused for memory with no text of its own gets the actions that can help it, one per line" {
    const a = std.testing.allocator;
    for ([_]anyerror{ error.TransientCapExceeded, error.GenerationOutOfMemory, error.PrefillDoesNotFit, error.PrefillChunkDoesNotFit }) |e| {
        const w = try mapGenerationError(a, e);
        defer w.deinit(a);
        errdefer std.debug.print("{s}: {s}\n", .{ @errorName(e), w.message });
        try std.testing.expect(std.mem.indexOf(u8, w.message, "\n- Quit other apps or unload another model") != null);
        try std.testing.expect(std.mem.indexOf(u8, w.message, "max_tokens") != null or std.mem.indexOf(u8, w.message, "prompt") != null);
        try std.testing.expect(std.mem.indexOf(u8, w.message, "cap allows") == null and std.mem.indexOf(u8, w.message, "image size") == null);
    }
    const shut = try mapGenerationError(a, error.ServerShutdown);
    defer shut.deinit(a);
    try std.testing.expect(std.mem.indexOf(u8, shut.message, "retry") != null);
}

test "a prefill chunk refused mid-request for memory answers 503 with the arch's whole text, not the admission refusal" {
    const text = "This prompt ran out of GPU memory partway through its prefill.\nIts 2048-token chunk, tokens 4096 to 6144, needs 5.00 GB, and the free memory with every expert-cache pool the prefill can borrow holds 4.50 GB: about 0.5 GB short. The chunks before it ran.\nTo serve it:\n- Lower --prefill-chunk-max to 1024, or the model's prefill chunk max in Settings: a narrower chunk needs less memory at this length.\n- Retry when other requests finish or other apps quit: the memory they hold comes back.\n- Shorten the prompt to 4096 tokens or fewer: the chunks up to there fit.";
    forward_refusal_mod.record(text);
    server_state.slotRefusals().forward = forward_refusal_mod.take();
    const a = std.testing.allocator;
    const w = try mapGenerationError(a, error.PrefillChunkDoesNotFit);
    defer w.deinit(a);
    try std.testing.expectEqual(@as(u32, 503), w.code);
    try std.testing.expectEqualStrings(text, w.message);
    // With no text left, the answer still names a mid-prefill refusal, never the before-any-work one.
    const bare = try mapGenerationError(a, error.PrefillChunkDoesNotFit);
    defer bare.deinit(a);
    try std.testing.expectEqualStrings(PREFILL_CHUNK_NOFIT_MSG, bare.message);
    try std.testing.expect(std.mem.indexOf(u8, bare.message, "before any work started") == null);
}

test "a load refused by a check that wrote its text answers with that text, as the memory preflight does" {
    const a = std.testing.allocator;
    for ([_]anyerror{ error.SsdBudgetExceedsWiredLimit, error.ExpertCacheDoesNotFit, error.SsdBudgetBelowResident, error.NotEnoughMemory, error.WeightBudgetExceedsMemoryBudget }) |e| {
        const message = try loadRefusalMessage(a, e, loadRefusalFor(e).?, null, "Not enough memory to load this model.\nIt needs 150.0 GB ...");
        defer a.free(message);
        try std.testing.expectEqualStrings("Not enough memory to load this model.\nIt needs 150.0 GB ...", message);
    }
}

test "a memory-refused load's 503 carries the check's whole text, its lines intact" {
    const a = std.testing.allocator;
    var text_buf: [2048]u8 = undefined;
    const gib: u64 = 1 << 30;
    const text = bills_refusal.loadMemoryRefusalText(&text_buf, .{ .needed = 20 * gib, .avail = bills_machine.sushiAvailable(12 * gib, 0, 29 * gib, 0, 28 * gib), .wired_beside = 0 });
    const context = model_registry_mod.MemoryContextRefusal{ .requested = 9, .maximum = 4, .needed = 1, .available = 0, .kv_bits = 8, .chunk = 512 };
    const message = try loadRefusalMessage(a, error.InsufficientMemory, loadRefusalFor(error.InsufficientMemory).?, context, text);
    defer a.free(message);
    try std.testing.expectEqualStrings(text, message);
    // The body the web UI and Sushibar read `error.message` from.
    const escaped = try json_text.jsonEscape(a, message);
    defer a.free(escaped);
    const body = try std.fmt.allocPrint(a, "{{\"error\":{{\"message\":{s}}}}}", .{escaped});
    defer a.free(body);
    const E = struct { @"error": struct { message: []const u8 } };
    const parsed = try std.json.parseFromSlice(E, a, body, .{});
    defer parsed.deinit();
    try std.testing.expectEqualStrings(text, parsed.value.@"error".message);
    try std.testing.expect(std.mem.indexOf(u8, parsed.value.@"error".message, "Free about 8.0 GB more.\nTo load it:\n- Quit other apps") != null);
    // An answer with no text written falls back to the context figures.
    const again = try loadRefusalMessage(a, error.InsufficientMemory, loadRefusalFor(error.InsufficientMemory).?, context, null);
    defer a.free(again);
    try std.testing.expect(std.mem.startsWith(u8, again, "Context 9 does not fit"));
}

/// #144: `error.LoadFailed` used to surface as a bare "Model load failed" for
/// every on-demand load failure — the inference thread's error name was
/// dropped at the thread boundary. The registry keeps it; echo it.
pub fn sendLoadFailedResponse(allocator: std.mem.Allocator, stream: *Conn, report: *const scheduler_mod.LoadReport) !void {
    if (report.failed.get()) |name| return sendLoadFailedNamed(allocator, stream, name);
    // No load of this request's own: the stored failure it was answered from fast, an earlier load's by design.
    if (report.stored.get()) |name| return sendLoadFailedNamed(allocator, stream, name);
    try http_conn.sendErrorResponse(allocator, stream, "500 Internal Server Error", "model_load_failed", "Model load failed", 500);
}

fn sendLoadFailedNamed(allocator: std.mem.Allocator, stream: *Conn, name: []const u8) !void {
    const msg = std.fmt.allocPrint(allocator, "Model load failed: {s}", .{name}) catch
        return http_conn.sendErrorResponse(allocator, stream, "500 Internal Server Error", "model_load_failed", "Model load failed", 500);
    defer allocator.free(msg);
    try http_conn.sendErrorResponse(allocator, stream, "500 Internal Server Error", "model_load_failed", msg, 500);
}

/// `kv_cap`: the model's `max_kv_tokens` when it holds the context (`bills.contextKvHold`), else 0.
pub fn contextOverflowMessage(buf: []u8, prompt_tokens: usize, ctx: usize, kv_cap: u64) []const u8 {
    if (kv_cap > 0) return std.fmt.bufPrint(
        buf,
        "Prompt exceeds maximum context length: {d} tokens requested, {d} available, held by this model's max_kv_tokens {d}",
        .{ prompt_tokens, ctx, kv_cap },
    ) catch "Prompt exceeds maximum context length";
    return std.fmt.bufPrint(
        buf,
        "Prompt exceeds maximum context length: {d} tokens requested, {d} available",
        .{ prompt_tokens, ctx },
    ) catch "Prompt exceeds maximum context length";
}

/// Delivered reasoning is a subset of completion_tokens, not an additional charge.
pub fn formatReasoningDetails(
    allocator: std.mem.Allocator,
    tok: *const tokenizer_mod.Tokenizer,
    reading: reply_tags.Reading,
    opens_think: bool,
    generated: []const u32,
    text: []const u8,
) ![]u8 {
    return reasoningDetailsJson(allocator, try reasoningTokens(allocator, tok, reading, opens_think, generated, text));
}

/// The generated tokens the delivered reasoning `text` is made of (`think_tags.reasoningTokenCount`), never a
/// `tok.encode` re-encoding.
pub const reasoningTokens = think_tags.reasoningTokenCount;

fn reasoningDetailsJson(allocator: std.mem.Allocator, count: usize) ![]u8 {
    return std.fmt.allocPrint(allocator, ",\"completion_tokens_details\":{{\"reasoning_tokens\":{d}}}", .{count});
}

/// The OpenAI `usage` object, shared by chat's non-stream, tool-call and
/// streaming-final-chunk emitters and by `/v1/completions` so the shape never
/// drifts per path. `prompt_tokens_details.cached_tokens` is ALWAYS present
/// (0 when cold): OpenAI emits it unconditionally, and black-box
/// conformance/cost tooling (llmprobe) treats a missing field as "no prompt
/// caching" even though the engine caches. `extra_details` is a pre-formatted
/// `,"key":{...}` fragment (completion_tokens_details) or "".
pub fn formatChatUsage(
    allocator: std.mem.Allocator,
    prompt_tokens: u32,
    completion_tokens: u32,
    cached_tokens: u32,
    extra_details: []const u8,
) ![]u8 {
    return try std.fmt.allocPrint(allocator,
        \\{{"prompt_tokens":{d},"completion_tokens":{d},"total_tokens":{d},"prompt_tokens_details":{{"cached_tokens":{d}}}{s}}}
    , .{ prompt_tokens, completion_tokens, prompt_tokens + completion_tokens, cached_tokens, extra_details });
}

pub fn formatTimingsObject(
    allocator: std.mem.Allocator,
    prompt_tokens: u32,
    cached_tokens: u32,
    completion_tokens: u32,
    prefill_ns: u64,
    decode_ns: u64,
    tokenize_ns: u64,
) ![]u8 {
    if (prefill_ns == 0 and decode_ns == 0 and tokenize_ns == 0) return try allocator.alloc(u8, 0);
    const ns_per_ms_f: f64 = @as(f64, @floatFromInt(std.time.ns_per_ms));
    const p_ms = @as(f64, @floatFromInt(prefill_ns)) / ns_per_ms_f;
    const d_ms = @as(f64, @floatFromInt(decode_ns)) / ns_per_ms_f;
    const t_ms = @as(f64, @floatFromInt(tokenize_ns)) / ns_per_ms_f;
    // prompt_per_second reflects compute: divide by the tokens actually run
    // (prompt minus the KV-cache prefix). `cached_n` exposes the reuse so a
    // bench / client can tell a warm hit from a cold prefill.
    const p_tps = generate_mod.prefillTokensPerSec(prompt_tokens, cached_tokens, prefill_ns);
    const d_tps = generate_mod.tokensPerSec(completion_tokens, decode_ns);
    // Always emit `tokenize_ms` (even at 0.0) so clients can rely on the key
    // being present — they can branch on the value, not on presence/absence.
    return try std.fmt.allocPrint(
        allocator,
        \\{{"prompt_n":{d},"cached_n":{d},"prompt_ms":{d:.3},"prompt_per_second":{d:.3},"predicted_n":{d},"predicted_ms":{d:.3},"predicted_per_second":{d:.3},"tokenize_ms":{d:.3}}}
    ,
        .{ prompt_tokens, cached_tokens, p_ms, p_tps, completion_tokens, d_ms, d_tps, t_ms },
    );
}

/// Format the "prefill: X tok/s [(C cached / P total)], decode: Y tok/s" perf
/// bracket into `buf` so every API path logs prefill compute (and any prefix
/// reuse) identically. `cached > 0` adds the cached/total hint; otherwise the
/// short form keeps the existing log shape for cold prefills. Single source of
/// truth so the format never drifts across the chat/anthropic/streaming logs.
pub fn formatPerfBracket(
    buf: []u8,
    prompt_tokens: u32,
    cached_tokens: u32,
    completion_tokens: u32,
    prefill_ns: u64,
    decode_ns: u64,
) []const u8 {
    const p_tps = generate_mod.prefillTokensPerSec(prompt_tokens, cached_tokens, prefill_ns);
    const d_tps = generate_mod.tokensPerSec(completion_tokens, decode_ns);
    const s = if (cached_tokens > 0)
        std.fmt.bufPrint(buf, "prefill: {d:.1} tok/s ({d} cached / {d} total), decode: {d:.1} tok/s", .{ p_tps, cached_tokens, prompt_tokens, d_tps })
    else
        std.fmt.bufPrint(buf, "prefill: {d:.1} tok/s, decode: {d:.1} tok/s", .{ p_tps, d_tps });
    return s catch buf[0..0];
}

/// SSE comment keepalive for the OpenAI-style streaming surfaces. Comments
/// are SSE-spec-legal and skipped by every SSE parser. No-op on the
/// WebSocket transport — a raw comment line would corrupt WS framing, and
/// WS has protocol-level liveness of its own.
fn sendStreamKeepalive(stream: *Conn) !void {
    if (stream.ws_mode != null) return;
    try stream.writeAll(": keepalive\n\n");
}

/// The keepalive of a stream still waiting for its first token: while the request is queued
/// behind another, the comment says so. It is a comment, so no client reads it as content.
pub fn sendStreamIdle(stream: *Conn, queued: ?slot_admission.QueueWait) !void {
    const w = queued orelse return sendStreamKeepalive(stream);
    if (stream.ws_mode != null) return;
    var buf: [196]u8 = undefined;
    const line = slot_admission.queueWaitText(buf[0..192], w, false);
    buf[line.len] = '\n';
    buf[line.len + 1] = '\n';
    try stream.writeAll(buf[0 .. line.len + 2]);
}

/// The Anthropic surface's idle event: its ping, preceded by the queue comment while the request waits.
pub fn sendAnthropicIdle(stream: *Conn, queued: ?slot_admission.QueueWait) !void {
    if (queued) |w| try sendStreamIdle(stream, w);
    try http_conn.sendAnthropicEvent(stream, "ping", "{\"type\":\"ping\"}");
}

/// Emit an idle keepalive matching the surface's keepalive style (`StreamPump`).
pub fn sendStreamIdleFor(stream: *Conn, queued: ?slot_admission.QueueWait, style: KeepaliveStyle) !void {
    switch (style) {
        .sse_comment => try sendStreamIdle(stream, queued),
        .anthropic_ping => try sendAnthropicIdle(stream, queued),
        .none => {},
    }
}

/// Which no-op event a surface uses to prove liveness.
pub const KeepaliveStyle = enum { sse_comment, anthropic_ping, none };

/// Emit a keepalive iff the socket has been SILENT for `STREAM_KEEPALIVE_MS`.
///
/// Every streaming token loop calls this once per iteration — not just on the
/// `.idle` (waiting-for-first-token) path. Those two are different facts: a
/// surface buffering tokens for tool-call or thinking detection is receiving
/// tokens steadily while writing nothing, and only bytes on the wire hold off
/// a client's idle-body timeout (Node's `fetch`/undici: 300 s, then
/// `TypeError: terminated`). A one-shot `write_file` of a whole source file
/// buffers for exactly that long.
pub fn beatStreamKeepalive(stream: *Conn, style: KeepaliveStyle) !void {
    if (!stream.keepaliveDue()) return;
    switch (style) {
        .sse_comment => try sendStreamKeepalive(stream),
        .anthropic_ping => try http_conn.sendAnthropicEvent(stream, "ping", "{\"type\":\"ping\"}"),
        .none => {},
    }
    // The WS transport and `.none` (buffered JSON array) write nothing on the
    // wire; stamp regardless so `keepaliveDue()` resets instead of staying
    // permanently true on every subsequent token.
    stream.heartbeat.noteWrite(nowMsMonotonic(stream.io));
}

test "beatStreamKeepalive with .none clears keepaliveDue without writing bytes" {
    const t = std.testing;
    var sv: [2]std.posix.fd_t = undefined;
    try t.expect(std.c.socketpair(1, 1, 0, &sv) == 0);
    defer _ = std.c.close(sv[1]);

    var conn: Conn = undefined;
    Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, t.io);
    conn.heartbeat = .{ .last_write_ms = nowMsMonotonic(t.io) - Conn.STREAM_KEEPALIVE_MS - 1000 };
    try t.expect(conn.keepaliveDue());

    try beatStreamKeepalive(&conn, .none);
    try t.expect(!conn.keepaliveDue());

    _ = std.c.close(sv[0]);
    var buf: [64]u8 = undefined;
    try t.expectEqual(@as(usize, 0), http_conn.readAllFromPair(sv[1], &buf).len);
}

test "loopTrimmedIds: the degenerate span is cut, and a bad index degrades to emitting everything" {
    const ids = [_]u32{ 1, 2, 3, 4, 5 };
    // No cut → untouched (identity for every non-loop response).
    try std.testing.expectEqualSlices(u32, &ids, loopTrimmedIds(&ids, null));
    try std.testing.expectEqualSlices(u32, ids[0..3], loopTrimmedIds(&ids, 3));
    // A whole-generation loop leaves nothing: honest, and finish_reason
    // "length" already says the server cut it.
    try std.testing.expectEqualSlices(u32, ids[0..0], loopTrimmedIds(&ids, 0));
    // The index comes from the generator's own token list, so a mismatch
    // must emit everything rather than slice out of bounds.
    try std.testing.expectEqualSlices(u32, &ids, loopTrimmedIds(&ids, 5));
    try std.testing.expectEqualSlices(u32, &ids, loopTrimmedIds(&ids, 99));
}

test "a tool-call reply delivers the budget-capped thought" {
    try std.testing.expectEqualStrings("short", deliveredReasoning("short", "short and the rest the budget withholds").?);
    try std.testing.expectEqualStrings("full", deliveredReasoning(null, "full").?);
    try std.testing.expect(deliveredReasoning(null, null) == null);
}

test "formatChatUsage: prompt_tokens_details.cached_tokens always present (llmprobe chat caching)" {
    const t = std.testing;
    const a = t.allocator;

    // Cold request: field present with 0, matching OpenAI's unconditional emission.
    const cold = try formatChatUsage(a, 100, 5, 0, "");
    defer a.free(cold);
    try t.expectEqualStrings(
        \\{"prompt_tokens":100,"completion_tokens":5,"total_tokens":105,"prompt_tokens_details":{"cached_tokens":0}}
    , cold);

    // Warm request: cached count surfaces; cached ≤ prompt by construction
    // (scheduler folds cached into prompt_tokens).
    const warm = try formatChatUsage(a, 300, 12, 250, "");
    defer a.free(warm);
    try t.expectEqualStrings(
        \\{"prompt_tokens":300,"completion_tokens":12,"total_tokens":312,"prompt_tokens_details":{"cached_tokens":250}}
    , warm);

    // Reasoning responses append completion_tokens_details after the prompt details.
    const with_details = try formatChatUsage(a, 10, 20, 4, ",\"completion_tokens_details\":{\"reasoning_tokens\":7}");
    defer a.free(with_details);
    try t.expectEqualStrings(
        \\{"prompt_tokens":10,"completion_tokens":20,"total_tokens":30,"prompt_tokens_details":{"cached_tokens":4},"completion_tokens_details":{"reasoning_tokens":7}}
    , with_details);
}

test "a slot the transient cap failed answers a named 503, not the memory 503" {
    const t = std.testing;
    var slot = scheduler_mod.Slot.initForTest(std.testing.io, std.testing.allocator, scheduler_mod.slot_mod.testSlotModel());
    slot.bindCtxForTest();
    slot.io = t.io;
    slot.out_mu = .init;
    slot.memory_context_refusal = null;
    slot.media_refusal = null;
    slot.shutdown_cancelled = .init(false);
    slot.error_code = "TransientCapExceeded";

    try t.expect(slotFailure(&slot) == error.TransientCapExceeded);
    const w = try mapGenerationError(t.allocator, error.TransientCapExceeded);
    defer w.deinit(t.allocator);
    try t.expectEqual(@as(u32, 503), w.code);
    try t.expectEqualStrings(TRANSIENT_CAP_MSG, w.message);
    try t.expect(!std.mem.eql(u8, w.message, GEN_OOM_MSG));

    slot.error_code = "OutOfMemory";
    try t.expect(slotFailure(&slot) == error.GenerationOutOfMemory);
}

test "a refused message role is a 400 that names the role, on both dialects" {
    const t = std.testing;
    var config = chat_mod.ChatConfig{ .chat_template = "", .bos_token = null, .eos_token = "<|im_end|>", .add_bos_token = false, .allocator = t.allocator };
    const msgs = [_]chat_mod.Message{.{ .role = "narrator", .content = "x" }};
    try expectError(error.ChatRoleUnknown, chat_mod.renderChatTemplate(t.allocator, &msgs, &config, null, null, true, null, false));
    const w = try mapGenerationError(t.allocator, error.ChatRoleUnknown);
    defer w.deinit(t.allocator);
    try t.expectEqual(@as(u32, 400), w.code);
    try t.expectEqualStrings("invalid_request_error", w.openai_type);
    try t.expectEqualStrings("invalid_request_error", w.anthropic_type);
    try t.expect(std.mem.indexOf(u8, w.message, "\"narrator\"") != null);
}

test "a refused message task is a 400 that names the task, on both dialects" {
    const t = std.testing;
    var config = chat_mod.ChatConfig{ .chat_template = "", .bos_token = null, .eos_token = "<|im_end|>", .add_bos_token = false, .allocator = t.allocator };
    const msgs = [_]chat_mod.Message{.{ .role = "user", .content = "x", .task = "query" }};
    try expectError(error.ChatTaskUnsupported, chat_mod.renderChatTemplate(t.allocator, &msgs, &config, null, null, true, null, false));
    const w = try mapGenerationError(t.allocator, error.ChatTaskUnsupported);
    defer w.deinit(t.allocator);
    try t.expectEqual(@as(u32, 400), w.code);
    try t.expectEqualStrings("invalid_request_error", w.openai_type);
    try t.expectEqualStrings("invalid_request_error", w.anthropic_type);
    try t.expect(std.mem.indexOf(u8, w.message, "\"query\"") != null);
}

test "a streaming fault answers with the SAME mapped error a non-streaming one does" {
    // The 400/503 mapping existed only on the non-streaming arms; streaming arms wrote a bare `server_error` frame.
    const t = std.testing;
    const a = t.allocator;

    {
        const w = try mapGenerationError(a, error.GenerationOutOfMemory);
        defer w.deinit(a);
        try t.expectEqual(@as(u32, 503), w.code);
        try t.expectEqualStrings("503 Service Unavailable", w.status_line);
        try t.expectEqualStrings(GEN_OOM_MSG, w.message);
        try t.expectEqualStrings("server_error", w.openai_type);
        try t.expectEqualStrings("api_error", w.anthropic_type);
    }
    {
        const w = try mapGenerationError(a, error.PrefillDoesNotFit);
        defer w.deinit(a);
        try t.expectEqual(@as(u32, 400), w.code);
        try t.expectEqualStrings(PREFILL_NOFIT_MSG, w.message);
        try t.expectEqualStrings("invalid_request_error", w.openai_type);
        try t.expectEqualStrings("invalid_request_error", w.anthropic_type);
    }
    for ([_]anyerror{ error.ServerShutdown, error.Shutdown }) |e| {
        const w = try mapGenerationError(a, e);
        defer w.deinit(a);
        try t.expectEqual(@as(u32, 503), w.code);
        // The type every other shutdown refusal sends (an unload, a load, a download, a cache job).
        try t.expectEqualStrings("shutting_down", w.openai_type);
        try t.expectEqualStrings(http.shutting_down_message, w.message);
    }
    {
        const w = try mapGenerationError(a, error.GenerationFailed);
        defer w.deinit(a);
        try t.expectEqual(@as(u32, 500), w.code);
        try t.expectEqualStrings("generation failed", w.message);
    }
    {
        // Anything else keeps its name in the message, at a mapped status.
        const w = try mapGenerationError(a, error.WriteFailed);
        defer w.deinit(a);
        try t.expectEqual(@as(u32, 500), w.code);
        try t.expectEqualStrings("Internal server error: WriteFailed", w.message);
    }

    // The SSE bodies carry the same type and message, plus the surface's terminal marker.
    {
        const w = try mapGenerationError(a, error.GenerationOutOfMemory);
        defer w.deinit(a);
        const quoted = try json_text.jsonEscape(a, GEN_OOM_MSG);
        defer a.free(quoted);
        const escaped = quoted[1 .. quoted.len - 1];
        const body = try w.envelope().openaiStreamFrame(a, false);
        defer a.free(body);
        try t.expect(std.mem.indexOf(u8, body, "\"type\":\"server_error\"") != null);
        try t.expect(std.mem.indexOf(u8, body, "\"code\":503") != null);
        try t.expect(std.mem.indexOf(u8, body, escaped) != null);
        try t.expect(std.mem.indexOf(u8, body, "\"finish_reason\":\"error\"") != null);

        const anth = try w.envelope().anthropicStreamEvent(a);
        defer a.free(anth);
        try t.expect(std.mem.indexOf(u8, anth, "\"type\":\"error\"") != null);
        try t.expect(std.mem.indexOf(u8, anth, "\"type\":\"api_error\"") != null);
        try t.expect(std.mem.indexOf(u8, anth, escaped) != null);

        const resp = try w.envelope().responsesStreamEvent(a);
        defer a.free(resp);
        try t.expect(std.mem.indexOf(u8, resp, "\"type\":\"error\"") != null);
        try t.expect(std.mem.indexOf(u8, resp, "\"code\":\"server_error\"") != null);
        try t.expect(std.mem.indexOf(u8, resp, escaped) != null);
    }
}

test "every error frame of a generation failure is the same bytes in its dialect" {
    const a = std.testing.allocator;
    const w: GenErrorWire = .{
        .status_line = "503 Service Unavailable",
        .code = 503,
        .openai_type = "server_error",
        .anthropic_type = "api_error",
        .message = "He said \"hi\"\n",
    };
    const quoted = "\"He said \\\"hi\\\"\\n\"";
    const chat = try w.envelope().openaiStreamFrame(a, false);
    defer a.free(chat);
    try std.testing.expectEqualStrings("data: {\"error\":{\"message\":" ++ quoted ++ ",\"type\":\"server_error\",\"param\":null,\"code\":503}," ++
        "\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"error\"}]}\n\n", chat);
    const text = try w.envelope().openaiStreamFrame(a, true);
    defer a.free(text);
    try std.testing.expectEqualStrings("data: {\"error\":{\"message\":" ++ quoted ++ ",\"type\":\"server_error\",\"param\":null,\"code\":503}," ++
        "\"choices\":[{\"index\":0,\"text\":\"\",\"logprobs\":null,\"finish_reason\":\"error\"}]}\n\n", text);
    const anth = try w.envelope().anthropicStreamEvent(a);
    defer a.free(anth);
    try std.testing.expectEqualStrings("{\"type\":\"error\",\"error\":{\"type\":\"api_error\",\"message\":" ++ quoted ++ "}}", anth);
    const resp = try w.envelope().responsesStreamEvent(a);
    defer a.free(resp);
    try std.testing.expectEqualStrings("{\"type\":\"error\",\"code\":\"server_error\",\"message\":" ++ quoted ++ ",\"param\":null}", resp);
    const ws = try w.envelope().wsFrame(a);
    defer a.free(ws);
    try std.testing.expectEqualStrings("{\"type\":\"error\",\"status\":503,\"error\":{\"code\":\"server_error\",\"message\":" ++ quoted ++ "}}", ws);
}

test "an empty prompt refused at submit is a 400 invalid_request_error in both dialects" {
    const t = std.testing;
    const w = try mapGenerationError(t.allocator, error.EmptyPrompt);
    defer w.deinit(t.allocator);
    try t.expectEqual(@as(u32, 400), w.code);
    try t.expectEqualStrings("400 Bad Request", w.status_line);
    try t.expectEqualStrings("invalid_request_error", w.openai_type);
    try t.expectEqualStrings("invalid_request_error", w.anthropic_type);
    try t.expectEqualStrings(EMPTY_PROMPT_MSG, w.message);
}

test "contextOverflowMessage: the 400 names both counts so a client can act on it" {
    const t = std.testing;
    var buf: [160]u8 = undefined;

    // The counts ARE the feature: without them a client can only say "too
    // long", and our own app can't offer "raise the context to N" — which is
    // the one action that fixes it.
    const msg = contextOverflowMessage(&buf, 4108, 4096, 0);
    try t.expectEqualStrings("Prompt exceeds maximum context length: 4108 tokens requested, 4096 available", msg);

    // Legacy prefix preserved verbatim — APIError.looksLikeContextOverflow and
    // every third-party client key on this exact phrase.
    try t.expect(std.mem.startsWith(u8, msg, "Prompt exceeds maximum context length"));

    // No quotes or control bytes, so the message is safe to drop into a JSON
    // error body without escaping (the appendJsonString class).
    for (msg) |c| try t.expect(c >= 0x20 and c != '"' and c != '\\');
}

test "contextOverflowMessage: a context held by the model's max_kv_tokens says so, and one that is not stays as it was" {
    const t = std.testing;
    var buf: [200]u8 = undefined;
    try t.expectEqualStrings("Prompt exceeds maximum context length: 110 tokens requested, 59 available, held by this model's max_kv_tokens 64", contextOverflowMessage(&buf, 110, 59, 64));
    try t.expectEqualStrings("Prompt exceeds maximum context length: 98 tokens requested, 64 available", contextOverflowMessage(&buf, 98, 64, 0));
}

test "contextOverflowMessage: a buffer too small falls back rather than sending nothing" {
    const t = std.testing;
    // bufPrint failing must not propagate — the media-gen 400 that sent NO body
    // at all when its fixed buffer overflowed is the class this guards.
    var tiny: [8]u8 = undefined;
    try t.expectEqualStrings("Prompt exceeds maximum context length", contextOverflowMessage(&tiny, 999999, 1, 0));
}

test "a vanished client is not a token cap: the non-stream finish reason says so" {
    // Bar: the non-streaming path reports what the three streaming paths do.
    const t = std.testing;
    try t.expectEqualStrings("client_disconnect", nonStreamFinishReason(.client_gone, "length"));
    try t.expectEqualStrings("cancelled", nonStreamFinishReason(.cancelled, "length"));
    try t.expectEqualStrings("stop", nonStreamFinishReason(.done, "stop"));
    try t.expectEqualStrings("length", nonStreamFinishReason(.done, "length"));
}

test "a tool-call answer keeps the model's visible preamble" {
    // Bar: non-streamed content == what the stream flushes before the tool markup.
    const t = std.testing;
    const raw = "<think>pick a tool</think>Checking the weather.\n<tool_call>{\"name\":\"w\",\"arguments\":{}}</tool_call>";
    const split = think_tags.splitThinkBlock(.text, raw, true, false);
    try t.expectEqualStrings("Checking the weather.", visibleToolPreamble(split.content));
    const bare = think_tags.splitThinkBlock(.text, "<tool_call>{\"name\":\"w\",\"arguments\":{}}</tool_call>", true, false);
    try t.expectEqualStrings("", visibleToolPreamble(bare.content));
    try t.expectEqualStrings("", visibleToolPreamble("  \n "));
}

fn expectSettledAfterEarlyStop(published: u32) !void {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tok = Tokenizer.initEmpty(a);
    defer tokenizer_mod.deinitTestTokenizer(&tok);
    try tok.addTestIdToToken(1, "S");
    var sch = scheduler_mod.Scheduler.initForTest(std.testing.io, std.testing.allocator);
    sch.io = io;
    sch.queue_mu = .init;
    var slot = scheduler_mod.Slot.initForTest(std.testing.io, std.testing.allocator, scheduler_mod.slot_mod.testSlotModel());
    slot.bindCtxForTest();
    slot.io = io;
    slot.allocator = a;
    slot.out_mu = .init;
    slot.out_cond = .init;
    slot.out_event = .unset;
    slot.out_buf = .empty;
    defer slot.out_buf.deinit(a);
    slot.out_idx = 0;
    slot.handover_token = null;
    slot.cancelled = .init(false);
    slot.finished = false;
    slot.error_code = null;
    slot.completion_tokens = 0;
    slot.decode_ns = 0;
    slot.in_pass = .init(1);

    var player = TickPlayer{ .sch = &sch, .slot = &slot, .n = published, .gap_ms = 2 };
    const t = try std.Thread.spawn(.{}, TickPlayer.run, .{&player});
    const stops = [_][]const u8{"S"};
    var early = EarlyStop{ .tok = &tok, .gate = .{ .stops = &stops }, .completion_skip_special = null };
    defer early.gate.deinit(a);
    var out = std.ArrayList(u32).empty;
    defer out.deinit(a);
    const end = try drainSettled(&sch, &slot, null, a, &out, &early);
    // Read exactly as the result builder does, before the player is joined.
    const settled_tokens = slot.completion_tokens;
    const settled_ns = slot.decode_ns;
    t.join();
    try std.testing.expectEqual(DrainEnd.stopped, end);
    try std.testing.expectEqual(@as(usize, 1), out.items.len);
    try std.testing.expectEqual(published, settled_tokens);
    try std.testing.expectEqual(@as(u64, 777), settled_ns);
}

test "a streamed stop reports the tokens it delivered, not the speculative block decoded past it" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var sch = scheduler_mod.Scheduler.initForTest(std.testing.io, std.testing.allocator);
    sch.io = io;
    sch.queue_mu = .init;
    var slot = scheduler_mod.Slot.initForTest(std.testing.io, std.testing.allocator, scheduler_mod.slot_mod.testSlotModel());
    slot.bindCtxForTest();
    slot.io = io;
    slot.allocator = a;
    slot.out_mu = .init;
    slot.out_cond = .init;
    slot.out_event = .unset;
    slot.out_buf = .empty;
    defer slot.out_buf.deinit(a);
    slot.out_idx = 0;
    slot.handover_token = null;
    slot.cancelled = .init(false);
    slot.stop_hit = .init(false);
    slot.shutdown_cancelled = .init(false);
    slot.finished = false;
    slot.error_code = null;
    slot.completion_tokens = 0;
    slot.prompt_tokens = 0;
    slot.cached_tokens = 0;
    slot.finish_reason = "stop";
    slot.finish_details = null;
    slot.prefill_ns = 0;
    slot.decode_ns = 0;
    slot.in_pass = .init(1);

    var player = TickPlayer{ .sch = &sch, .slot = &slot, .n = 4, .gap_ms = 2 };
    const t = try std.Thread.spawn(.{}, TickPlayer.run, .{&player});
    var ts = StreamingTokenStream.initFromSlot(&slot, .regular, &.{});
    switch (try ts.nextOrIdle(a, 1000)) {
        .token => {},
        else => return error.TestUnexpectedResult,
    }
    ts.finalizeStopped(&sch);
    t.join();
    try std.testing.expectEqual(@as(u32, 4), slot.completion_tokens);
    try std.testing.expectEqual(@as(u32, 1), ts.completion_tokens);
}

/// The inference pass still holding a slot the cancel API ended: it writes the prompt count, two tokens decoded past
/// what the reader took and the decode time, then lets go.
const LatePass = struct {
    sch: *scheduler_mod.Scheduler,
    slot: *scheduler_mod.Slot,
    fn run(self: *LatePass) void {
        std.Io.sleep(self.slot.io, .fromMilliseconds(5), .real) catch {};
        self.slot.prompt_tokens = 12;
        self.slot.incCompletionTokens();
        self.slot.incCompletionTokens();
        self.slot.addDecodeNs(777);
        self.sch.leavePass(self.slot);
    }
};

test "a reply the cancel API ends mid-decode says cancelled and counts the tokens it returned, read once its pass settles" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    for ([_]bool{ false, true }) |streamed| {
        var sch = scheduler_mod.Scheduler.initForTest(std.testing.io, std.testing.allocator);
        sch.io = io;
        sch.queue_mu = .init;
        var slot = scheduler_mod.Slot.initForTest(std.testing.io, std.testing.allocator, scheduler_mod.slot_mod.testSlotModel());
        slot.bindCtxForTest();
        slot.io = io;
        slot.allocator = a;
        slot.out_mu = .init;
        slot.out_cond = .init;
        slot.out_event = .unset;
        slot.out_buf = .empty;
        defer slot.out_buf.deinit(a);
        slot.out_idx = 0;
        slot.handover_token = null;
        slot.cancelled = .init(false);
        slot.stop_hit = .init(false);
        slot.shutdown_cancelled = .init(false);
        slot.finished = false;
        slot.error_code = null;
        // What `Slot.init` leaves until a finish publishes its own.
        slot.finish_reason = "length";
        slot.finish_details = null;
        slot.prompt_tokens = 0;
        slot.cached_tokens = 0;
        slot.completion_tokens = 3;
        slot.prefill_ns = 0;
        slot.decode_ns = 0;
        slot.in_pass = .init(1);
        for (0..3) |i| slot.pushToken(@intCast(i + 1));
        // POST /v1/slots/cancel, from another connection, while a pass holds the slot.
        slot.cancel();
        var pass = LatePass{ .sch = &sch, .slot = &slot };
        const t = try std.Thread.spawn(.{}, LatePass.run, .{&pass});
        defer t.join();
        if (streamed) {
            var ts = StreamingTokenStream.initFromSlot(&slot, .regular, &.{});
            var got: u32 = 0;
            while (try ts.nextOrIdle(a, 1000) == .token) got += 1;
            ts.finalize(&sch);
            try std.testing.expectEqual(@as(u32, 3), got);
            try std.testing.expectEqualStrings("cancelled", ts.finish_reason);
            try std.testing.expectEqual(@as(u32, 3), ts.completion_tokens);
            try std.testing.expectEqual(@as(u32, 12), ts.prompt_tokens);
            try std.testing.expectEqual(@as(u64, 777), ts.decode_ns);
        } else {
            var out = std.ArrayList(u32).empty;
            defer out.deinit(a);
            const end = try drainSettled(&sch, &slot, null, a, &out, null);
            // Read exactly as the result builder does.
            const prompt = slot.prompt_tokens;
            try std.testing.expectEqualStrings("cancelled", @tagName(end));
            try std.testing.expectEqual(@as(usize, 3), out.items.len);
            try std.testing.expectEqual(@as(u32, 12), prompt);
        }
    }
}

test "a non-stream early stop reads usage and timing only after the tick that published its token settles" {
    try expectSettledAfterEarlyStop(1);
}

test "StreamingTokenStream.finalize clears cached_tokens when a request ends mid-prefill before prompt_tokens is set" {
    const a = std.testing.allocator;
    var sch = scheduler_mod.Scheduler.initForTest(std.testing.io, a);
    var slot = scheduler_mod.Slot.initForTest(std.testing.io, a, scheduler_mod.slot_mod.testSlotModel());
    slot.io = std.testing.io;
    slot.out_mu = .init;
    slot.out_cond = .init;
    slot.out_event = .unset;
    slot.out_buf = .empty;
    defer slot.out_buf.deinit(a);
    slot.cancelled = .init(true);
    slot.stop_hit = .init(false);
    slot.shutdown_cancelled = .init(false);
    slot.finished = true;
    slot.error_code = null;
    slot.finish_reason = "cancelled";
    slot.finish_details = null;
    slot.prompt_tokens = 0;
    slot.cached_tokens = 900;
    slot.completion_tokens = 0;
    slot.prefill_ns = 0;
    slot.decode_ns = 0;
    slot.in_pass = .init(0);

    var ts = StreamingTokenStream.initFromSlot(&slot, .regular, &.{});
    ts.finalize(&sch);
    try std.testing.expectEqual(@as(u32, 0), ts.prompt_tokens);
    try std.testing.expectEqual(@as(u32, 0), ts.cached_tokens);
}

test "nonStreamingViaScheduler clears cached_tokens when cancelled mid-prefill before prompt_tokens is set" {
    const a = std.testing.allocator;
    var cfg = @import("model.zig").ModelConfig{ .num_hidden_layers = 0 };
    var lm: LoadedModel = undefined;
    lm.id = "";
    lm.path = "";
    lm.config = &cfg;
    lm.handle = null;
    lm.drafter_block_size = 0;
    lm.mtp = null;
    lm.mtp_depth = 0;
    lm.prefix_cache = null;
    var tok = Tokenizer.initEmpty(a);
    defer tokenizer_mod.deinitTestTokenizer(&tok);

    const Driver = struct {
        sch: *scheduler_mod.Scheduler,
        prompt_tokens: u32,
        cached_tokens: u32,
        stop: std.atomic.Value(bool) = .init(false),
        fn run(self: *@This()) void {
            self.sch.queue_mu.lockUncancelable(self.sch.io);
            while (self.sch.pending.items.len == 0 and !self.stop.load(.acquire)) {
                self.sch.queue_cond.waitUncancelable(self.sch.io, &self.sch.queue_mu);
            }
            const slot: ?*scheduler_mod.Slot = if (self.sch.pending.items.len > 0) self.sch.pending.items[0] else null;
            self.sch.queue_mu.unlock(self.sch.io);
            if (slot) |s| {
                // Mirror publishRestoredPrefill followed by cancel before or after prompt_tokens settles.
                s.cached_tokens = self.cached_tokens;
                s.prompt_tokens = self.prompt_tokens;
                s.finish_reason = "cancelled";
                s.cancel();
            }
        }
    };

    const cases = [_]struct { prompt: u32, cached: u32, want_cached: u32 }{
        .{ .prompt = 0, .cached = 900, .want_cached = 0 },
        .{ .prompt = 1000, .cached = 900, .want_cached = 900 },
    };
    const prompt = [_]u32{ 1, 2, 3 };
    for (cases) |c| {
        var sch = scheduler_mod.submitTestScheduler(a, 2);
        defer {
            sch.deinitCleanupQueueForTest();
            sch.pending.deinit(a);
            sch.prefilling.deinit(a);
            sch.decoding.deinit(a);
        }

        var driver = Driver{ .sch = &sch, .prompt_tokens = c.prompt, .cached_tokens = c.cached };
        const t = try std.Thread.spawn(.{}, Driver.run, .{&driver});
        errdefer {
            driver.stop.store(true, .release);
            sch.queue_mu.lockUncancelable(sch.io);
            sch.queue_cond.broadcast(sch.io);
            sch.queue_mu.unlock(sch.io);
            t.join();
        }

        const res = try nonStreamingViaScheduler(
            a,
            &sch,
            &lm,
            &tok,
            &prompt,
            &prompt,
            16,
            .{},
            &.{},
            0,
            false,
            false,
            false,
            false,
            false,
            0,
            null,
            &.{},
            0,
            null,
            null,
            .{},
            null,
            null,
        );
        defer res.deinit(a);
        t.join();

        try std.testing.expectEqualStrings("cancelled", res.finish_reason);
        try std.testing.expectEqual(c.prompt, res.prompt_tokens);
        try std.testing.expectEqual(c.want_cached, res.cached_tokens);
    }
}

test "a non-stream early stop inside a speculative block settles the whole block's accounting" {
    try expectSettledAfterEarlyStop(4);
}

fn expectNonStreamStopsAt(stop: []const u8, pieces: []const []const u8, stop_token: usize) !void {
    const a = std.testing.allocator;
    var tok = Tokenizer.initEmpty(a);
    defer tokenizer_mod.deinitTestTokenizer(&tok);
    var ids: [16]u32 = undefined;
    for (pieces, 0..) |p, i| {
        ids[i] = @intCast(i + 1);
        try tok.addTestIdToToken(ids[i], p);
    }
    var slot = FakeSlot{ .tokens = ids[0..pieces.len] };
    const stops = [_][]const u8{stop};
    var early = EarlyStop{ .tok = &tok, .gate = .{ .stops = &stops }, .completion_skip_special = null };
    defer early.gate.deinit(a);
    var out = std.ArrayList(u32).empty;
    defer out.deinit(a);
    const end = try drainSlotTokens(slot.asDrainSlot(), null, a, &out, &early);
    try std.testing.expectEqual(DrainEnd.stopped, end);
    try std.testing.expectEqual(stop_token, out.items.len);
    try std.testing.expect(slot.cancelled);
    try std.testing.expect(slot.stop_hit);
}

test "a non-stream generation ends on the token that completes a stop" {
    try expectNonStreamStopsAt("END", &.{ "a", "b", "E", "N", "D", "c", "d", "e" }, 5);
    try expectNonStreamStopsAt("\n\n", &.{ "x", "\n", "\n", "y", "z" }, 3);
}

test "a non-stream generation without a stop in its text runs to the end" {
    const a = std.testing.allocator;
    var tok = Tokenizer.initEmpty(a);
    defer tokenizer_mod.deinitTestTokenizer(&tok);
    try tok.addTestIdToToken(1, "E");
    try tok.addTestIdToToken(2, "N");
    var slot = FakeSlot{ .tokens = &.{ 1, 2, 1 } };
    const stops = [_][]const u8{"END"};
    var early = EarlyStop{ .tok = &tok, .gate = .{ .stops = &stops }, .completion_skip_special = null };
    defer early.gate.deinit(a);
    var out = std.ArrayList(u32).empty;
    defer out.deinit(a);
    try std.testing.expectEqual(DrainEnd.done, try drainSlotTokens(slot.asDrainSlot(), null, a, &out, &early));
    try std.testing.expectEqual(@as(usize, 3), out.items.len);
}

test "EarlyStop and reply.settle agree on a stop spanning a structural token lead" {
    const a = std.testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    var tok = try tokenizer_mod.byteTokenizerForTests(a, arena_state.allocator(), &.{ "<think>", "</think>", "<tool_call>" });
    defer tokenizer_mod.deinitTestTokenizer(&tok);
    const call_id = tok.specialTokenId("<tool_call>").?;
    const close_id = tok.specialTokenId("</think>").?;
    const ids = [_]u32{ 'p', close_id, 'h', 'i', '\n', call_id, 'x' };
    var slot = FakeSlot{ .tokens = &ids };
    const stops = [_][]const u8{"\n<tool_call>"};
    var early = EarlyStop{ .tok = &tok, .gate = .{ .stops = &stops }, .completion_skip_special = null, .decoder = .{ .reading = .call_token } };
    defer early.gate.deinit(a);
    var out = std.ArrayList(u32).empty;
    defer out.deinit(a);
    try std.testing.expectEqual(DrainEnd.stopped, try drainSlotTokens(slot.asDrainSlot(), null, a, &out, &early));
    try std.testing.expectEqual(@as(usize, 6), out.items.len);
    const text = try reply_tags.decodeReply(a, &tok, .call_token, out.items);
    defer a.free(text);
    const settled = try reply_mod.settle(a, .{ .text = text, .source = .whole, .finish_reason = "stop", .finish_details = null }, .{
        .reading = .call_token,
        .stops = &stops,
        .normalize = true,
        .has_tools = true,
        .tools_json = null,
        .allow_parallel = true,
        .dialect = .function_tag,
        .opens_think = true,
    });
    defer settled.deinit(a);
    try std.testing.expectEqualStrings("\n<tool_call>", settled.stop orelse return error.StopMissed);
    try std.testing.expect(settled.declined == null);
    const split = think_tags.splitThinkBlock(.call_token, settled.text, true, true);
    try std.testing.expectEqualStrings("p", split.reasoning_content.?);
    try std.testing.expectEqualStrings("hi", split.content);
}

test "reasoning usage preserves totals and reports zero" {
    const a = std.testing.allocator;
    for ([_]usize{ 0, 7 }) |count| {
        const details = try reasoningDetailsJson(a, count);
        defer a.free(details);
        const raw = try formatChatUsage(a, 10, 20, 4, details);
        defer a.free(raw);
        const parsed = try std.json.parseFromSlice(std.json.Value, a, raw, .{});
        defer parsed.deinit();
        try std.testing.expectEqual(@as(i64, @intCast(count)), parsed.value.object.get("completion_tokens_details").?.object.get("reasoning_tokens").?.integer);
        try std.testing.expectEqual(@as(i64, 30), parsed.value.object.get("total_tokens").?.integer);
        try std.testing.expectEqual(@as(i64, 4), parsed.value.object.get("prompt_tokens_details").?.object.get("cached_tokens").?.integer);
    }
}

test "reasoning usage counts the tokens the model generated, where the tokenizer would merge two of them; a capped reasoning counts the token it cuts" {
    const a = std.testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    var tok = try tokenizer_mod.byteTokenizerForTests(a, arena_state.allocator(), &.{ "<think>", "</think>" });
    defer tokenizer_mod.deinitTestTokenizer(&tok);
    // One merged token `ab` the encoder prefers; the model wrote `a` and `b` apart.
    try tok.addTestToken(300, "ab");
    try tok.addTestMerge("a", "b", 0);
    const reading = reply_tags.readingOf(&tok);
    const generated = [_]u32{ 256, 'a', 'b', 'c', 257, 'a', 'b' };
    const by_text = try tok.encode(a, "abc");
    defer a.free(by_text);
    try std.testing.expectEqual(@as(usize, 2), by_text.len);
    try std.testing.expectEqual(@as(usize, 3), try reasoningTokens(a, &tok, reading, false, &generated, "abc"));
    try std.testing.expectEqual(@as(usize, 2), try reasoningTokens(a, &tok, reading, false, &generated, "ab"));
    // One merged token cut by a cap still counts once.
    try std.testing.expectEqual(@as(usize, 1), try reasoningTokens(a, &tok, reading, false, &.{ 256, 300, 'c', 257 }, "a"));
    // Text absent from generated thoughts never falls back to tok.encode.
    try std.testing.expectEqual(@as(usize, 0), try reasoningTokens(a, &tok, reading, false, &generated, "zzz"));
    try std.testing.expectEqual(@as(usize, 0), try reasoningTokens(a, &tok, reading, false, &generated, ""));
}

test "reasoningTokens avoids think tag and visible content collisions and multi-thought tok.encode fallback" {
    const a = std.testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    var tok = try tokenizer_mod.byteTokenizerForTests(a, arena_state.allocator(), &.{ "<think>", "</think>" });
    defer tokenizer_mod.deinitTestTokenizer(&tok);
    try tok.addTestToken(300, "ab");
    try tok.addTestMerge("a", "b", 0);
    try tok.addTestToken(301, "cd");
    try tok.addTestMerge("c", "d", 1);
    try tok.addTestToken(302, "ok");
    try tok.addTestMerge("o", "k", 2);
    const open_id = tok.specialTokenId("<think>").?;
    const close_id = tok.specialTokenId("</think>").?;
    const reading = reply_tags.readingOf(&tok);

    // (a) Thought "think" inside <think>think</think>ok split into 5 tokens -> 5 (not 1 inside <think>).
    try std.testing.expectEqual(@as(usize, 5), try reasoningTokens(a, &tok, reading, false, &.{ open_id, 't', 'h', 'i', 'n', 'k', close_id, 302 }, "think"));
    // (b) Prior visible content "ok" (1 token) + thought "o"+"k" (2 tokens) -> 2 (not 1).
    try std.testing.expectEqual(@as(usize, 2), try reasoningTokens(a, &tok, reading, false, &.{ 302, open_id, 'o', 'k', close_id }, "ok"));
    // (c) Multi-thought <think>a+b</think>mid<think>c+d</think> joined by "\n\n" -> 4 (no tok.encode merge / synthetic "\n\n").
    try std.testing.expectEqual(@as(usize, 4), try reasoningTokens(a, &tok, reading, false, &.{ open_id, 'a', 'b', close_id, 'm', 'i', 'd', open_id, 'c', 'd', close_id }, "ab\n\ncd"));
}

test "reasoning usage tokenization ignores SSE boundaries" {
    const a = std.testing.allocator;
    var tok = Tokenizer.initEmpty(a);
    defer tokenizer_mod.deinitTestTokenizer(&tok);
    try tok.addTestToken(1, "a");
    try tok.addTestToken(2, "b");
    try tok.addTestToken(3, "ab");
    try tok.addTestMerge("a", "b", 0);
    var delivered = std.ArrayList(u8).empty;
    defer delivered.deinit(a);
    try delivered.appendSlice(a, "a");
    try delivered.appendSlice(a, "b");
    const details = try formatReasoningDetails(a, &tok, .text, true, &.{3}, delivered.items);
    defer a.free(details);
    try std.testing.expectEqualStrings(",\"completion_tokens_details\":{\"reasoning_tokens\":1}", details);
    const split = try formatReasoningDetails(a, &tok, .text, true, &.{ 1, 2 }, delivered.items);
    defer a.free(split);
    try std.testing.expectEqualStrings(",\"completion_tokens_details\":{\"reasoning_tokens\":2}", split);
    const empty = try formatReasoningDetails(a, &tok, .text, true, &.{3}, "");
    defer a.free(empty);
    try std.testing.expectEqualStrings(",\"completion_tokens_details\":{\"reasoning_tokens\":0}", empty);
}

test "formatReasoningDetails strips structural tag leads before counting tokens" {
    const a = std.testing.allocator;
    const lead = reply_tags.Reading.call_token.lead();
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    var tok = try tokenizer_mod.byteTokenizerForTests(a, arena_state.allocator(), &.{ "<think>", "</think>", "<tool_call>" });
    defer tokenizer_mod.deinitTestTokenizer(&tok);
    const open_id = tok.specialTokenId("<think>").?;
    const close_id = tok.specialTokenId("</think>").?;
    const call_id = tok.specialTokenId("<tool_call>").?;
    const reading = reply_tags.readingOf(&tok);
    const generated = [_]u32{ open_id, 'a', 'b', call_id, close_id };
    const with_lead = try std.mem.concat(a, u8, &.{ "ab", lead, "<tool_call>" });
    defer a.free(with_lead);
    const details = try formatReasoningDetails(a, &tok, reading, false, &generated, with_lead);
    defer a.free(details);
    try std.testing.expectEqualStrings(",\"completion_tokens_details\":{\"reasoning_tokens\":3}", details);
    const lone = try formatReasoningDetails(a, &tok, reading, false, &generated, lead);
    defer a.free(lone);
    try std.testing.expectEqualStrings(",\"completion_tokens_details\":{\"reasoning_tokens\":0}", lone);
}

test "a streamed result carries the prefix reuse and the timings its stream finalized" {
    var text = [_]u8{'x'};
    var ids = [_]u32{7};
    const ts = StreamingTokenStream{
        .mode = .regular,
        .eos_token_ids = &.{},
        .prompt_tokens = 683,
        .cached_tokens = 457,
        .completion_tokens = 20,
        .prefill_ns = 500_000_000,
        .decode_ns = 1_000_000_000,
        .finish_details = "repetition_loop",
    };
    const r = ts.result(&text, &ids, "stop", 3, "cd");
    try std.testing.expectEqual(@as(u32, 683), r.prompt_tokens);
    try std.testing.expectEqual(@as(u32, 457), r.cached_tokens);
    try std.testing.expectEqual(@as(u32, 20), r.completion_tokens);
    try std.testing.expectEqual(@as(u64, 500_000_000), r.prefill_ns);
    try std.testing.expectEqual(@as(u64, 1_000_000_000), r.decode_ns);
    try std.testing.expectEqual(generate_mod.prefillTokensPerSec(683, 457, 500_000_000), r.prefill_tps);
    try std.testing.expectEqual(@as(f64, 20), r.decode_tps);
    try std.testing.expectEqualStrings("repetition_loop", r.finish_details.?);
    try std.testing.expectEqual(@as(?usize, 3), r.constraint_payload_byte);
    // The stream's own end: the stop its gate matched, which `reply.settle` reads instead of searching the cut text.
    try std.testing.expectEqualStrings("cd", generatedOf(&r).source.gated.?);
}

/// The answer `sendNamedLoadRefusal` writes for `err`, read back off a socket pair. Only the scheduler's registry is read.
fn answerOf(id: []const u8, err: anyerror, report: *const scheduler_mod.LoadReport, reg: *model_registry_mod.ModelRegistry, out: []u8) ![]u8 {
    var sv: [2]std.posix.fd_t = undefined;
    try std.testing.expect(std.c.socketpair(1, 1, 0, &sv) == 0);
    defer _ = std.c.close(sv[1]);
    var conn: Conn = undefined;
    Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, std.testing.io);
    var sch = scheduler_mod.Scheduler.initForTest(std.testing.io, std.testing.allocator);
    sch.registry = reg;
    try std.testing.expect(try sendNamedLoadRefusal(std.testing.allocator, &conn, &sch, id, err, report));
    _ = std.posix.system.shutdown(sv[1], std.posix.SHUT.WR);
    conn.close();
    var got: usize = 0;
    while (got < out.len) {
        const n = std.c.recv(sv[1], out[got..].ptr, out.len - got, 0);
        if (n <= 0) break;
        got += @intCast(n);
    }
    return out[0..got];
}

test "a files read that ran out of memory is answered with its own refusal, not an earlier load's context figures" {
    var reg = try model_registry_mod.ModelRegistry.init(std.testing.allocator, std.testing.io, null, 2, 0, null);
    defer reg.deinit();
    const e = try reg.registerStub("b", "b", 10);
    // An earlier load of b was refused for its context, which the entry keeps.
    e.memory_context_refusal = .{ .requested = 500000, .maximum = 128000, .needed = 100, .available = 90, .kv_bits = 8, .chunk = 2048 };
    const report: scheduler_mod.LoadReport = .{ .failed = model_registry_mod.FailureName.of("OutOfMemory") };
    var buf: [4096]u8 = undefined;
    const raw = try answerOf("b", error.InsufficientMemory, &report, reg, &buf);
    try std.testing.expect(std.mem.indexOf(u8, raw, "500000") == null);
}

test "a continued thought keeps the request's forced tool_choice: the call is committed at the continuation's first token on every family" {
    const a = std.testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    var tok = try tokenizer_mod.byteTokenizerForTests(a, arena_state.allocator(), &.{ "<think>", "</think>", "<tool_call>", "</tool_call>", "<|im_start|>", "<|im_end|>", "<arg_key>" });
    defer tokenizer_mod.deinitTestTokenizer(&tok);
    const families = @import("arch_fixtures_test.zig").forced_families;
    if (families.len == 0) return error.SkipZigTest;
    const tools = "[{\"type\":\"function\",\"function\":{\"name\":\"get_time\",\"parameters\":{\"type\":\"object\",\"properties\":{}}}}]";
    const user: chat_mod.Message = .{ .role = "user", .content = "What time is it?" };
    for (families) |f| {
        var config = chat_mod.ChatConfig{ .chat_template = f.tpl, .bos_token = null, .eos_token = "<|im_end|>", .add_bos_token = false, .allocator = a };
        try config.compile();
        defer config.dropCompiled();
        for ([_]tool_calls_mod.ToolChoice{ .required, .{ .named = "get_time" } }) |choice| {
            const instruction = try choice.instruction(a);
            defer if (instruction) |i| a.free(i);
            const r: ThoughtResume = .{ .chat_config = &config, .messages = &.{user}, .tools_json = tools, .tool_choice_instruction = instruction, .enable_thinking = true, .effort = null, .stops = &.{}, .has_tools = true, .allow_parallel = true, .tool_choice = choice };
            const turns = [_]chat_mod.Message{ user, .{ .role = "assistant", .content = "", .reasoning_content = "hmm" } };
            const prompt = try chat_mod.formatChat(a, &tok, &turns, &config, tools, instruction, true, null, true);
            defer a.free(prompt);
            var force: ?decode_constraints.CallForce = null;
            defer if (force) |*cf| cf.deinit(a);
            const sampling = continuationSampling(a, &tok, &r, prompt, .{}, &force);
            errdefer std.debug.print("[{s}] {s}\n", .{ f.head, @tagName(choice) });
            const cf = sampling.call_force orelse return error.ForceNotCarried;
            // The thought is closed in the prompt: the call starts at the continuation's first token.
            var published = std.ArrayList(u32).empty;
            defer published.deinit(a);
            while (true) switch (cf.decide(published.items)) {
                .force => |id| try published.append(a, id),
                .choose => |ids| try published.append(a, ids[0]),
                .sample => if (cf.pending()) return error.CallNotAtFirstToken else break,
            };
            const text = try tok.decode(a, published.items);
            defer a.free(text);
            const want = try std.mem.concat(a, u8, &.{ f.head, "get_time", f.name_tail });
            defer a.free(want);
            try std.testing.expectEqualStrings(want, text);
        }
    }
}

test "a malformed tool reply after a thought continuation recovers once with both thoughts and no third continuation" {
    const a = std.testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    var tok = try tokenizer_mod.byteTokenizerForTests(a, arena_state.allocator(), &.{ "<think>", "</think>", "｜DSML｜", "<|im_end|>" });
    defer tokenizer_mod.deinitTestTokenizer(&tok);
    const eos_id = tok.specialTokenId("<|im_end|>").?;

    const tpl = "{% for m in messages %}{{ m.role }}:{% if m.reasoning_content %}<think>{{ m.reasoning_content }}</think>{% endif %}{{ m.content }}{% endfor %}";
    var chat_cfg = chat_mod.ChatConfig{ .chat_template = tpl, .bos_token = null, .eos_token = "<|im_end|>", .add_bos_token = false, .allocator = a };
    try chat_cfg.compile();
    defer chat_cfg.dropCompiled();
    var cfg = @import("model.zig").ModelConfig{ .num_hidden_layers = 0 };
    var lm: LoadedModel = undefined;
    lm.id = "";
    lm.path = "";
    lm.config = &cfg;
    lm.handle = null;
    lm.drafter_block_size = 0;
    lm.mtp = null;
    lm.mtp_depth = 0;
    lm.prefix_cache = null;
    var sch = scheduler_mod.submitTestScheduler(a, 4);
    defer {
        sch.deinitCleanupQueueForTest();
        sch.pending.deinit(a);
        sch.prefilling.deinit(a);
        sch.decoding.deinit(a);
    }

    const user: chat_mod.Message = .{ .role = "user", .content = "hi" };
    const head_prompt = try tok.encode(a, "user:hi");
    defer a.free(head_prompt);
    const eos = [_]u32{eos_id};
    const params: scheduler_mod.SubmitParams = .{ .request_id = null, .model = &lm, .prompt_ids = head_prompt, .full_prompt = head_prompt, .sampling = .{}, .eos_token_ids = &eos, .max_tokens = 4096 };
    const head_slot = try sch.submit(params);
    const r: ThoughtResume = .{
        .chat_config = &chat_cfg,
        .messages = &.{user},
        .tools_json = "[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"parameters\":{\"type\":\"object\",\"properties\":{}}}}]",
        .tool_choice_instruction = null,
        .enable_thinking = true,
        .effort = null,
        .stops = &.{},
        .has_tools = true,
        .allow_parallel = true,
        .tool_choice = .auto,
    };
    var stream = StreamingTokenStream.initFromSlot(head_slot, .regular, &eos);
    defer if (!stream.headReplaced()) sch.complete(head_slot);
    defer stream.deinit(a);
    defer if (stream.slot) |s| {
        s.legacy_gen = null;
    };
    stream.armThought(&sch, &tok, &r, params);
    const saved_cont = server_state.continueAfterThought();
    server_state.setContinueAfterThought(true);
    defer server_state.setContinueAfterThought(saved_cont);

    const head_toks = try tok.encode(a, "<think>first</think>");
    defer a.free(head_toks);
    try stream.thought.?.ids.appendSlice(a, head_toks);
    var gen: generate_mod.Generator = undefined;
    gen.stop_token = eos_id;
    head_slot.legacy_gen = gen;
    head_slot.prompt_tokens = @intCast(head_prompt.len);
    head_slot.completion_tokens = @intCast(head_toks.len);
    head_slot.finish_reason = "stop";
    try std.testing.expect(try stream.resumeThought(a));
    head_slot.legacy_gen = null;

    // A second ordinary thought-only turn is final: the extra pass is exclusively for malformed tool markup.
    const ordinary_toks = try tok.encode(a, "<think>ordinary</think>");
    defer a.free(ordinary_toks);
    const first_cont = stream.slot.?;
    first_cont.legacy_gen = gen;
    first_cont.prompt_tokens = @intCast(first_cont.full_prompt.len);
    first_cont.completion_tokens = @intCast(ordinary_toks.len);
    first_cont.finish_reason = "stop";
    stream.thought.?.ids.clearRetainingCapacity();
    try stream.thought.?.ids.appendSlice(a, ordinary_toks);
    try std.testing.expect(!try stream.resumeThought(a));
    try std.testing.expectEqual(@as(u8, 1), stream.thought.?.continuations);
    try std.testing.expect(stream.slot.? == first_cont);

    const malformed_toks = try tok.encode(a, "<think>second</think>\n\n<｜DSML｜ calls for={\"pattern\":\"get_weather\",\"path\":\"adpc-jenkins\"}</｜DSML｜ par");
    defer a.free(malformed_toks);
    stream.thought.?.ids.clearRetainingCapacity();
    try stream.thought.?.ids.appendSlice(a, malformed_toks);
    first_cont.legacy_gen = gen;
    first_cont.prompt_tokens = @intCast(first_cont.full_prompt.len);
    first_cont.completion_tokens = @intCast(malformed_toks.len);
    first_cont.finish_reason = "stop";
    try std.testing.expect(try stream.resumeThought(a));
    first_cont.legacy_gen = null;
    const recovered_prompt = try tok.decode(a, stream.slot.?.full_prompt);
    defer a.free(recovered_prompt);
    try std.testing.expect(std.mem.indexOf(u8, recovered_prompt, "first") != null);
    try std.testing.expect(std.mem.indexOf(u8, recovered_prompt, "second") != null);
    try std.testing.expectEqual(@as(u32, @intCast(head_toks.len + malformed_toks.len)), stream.thought.?.head.?.completion_tokens);

    stream.thought.?.ids.clearRetainingCapacity();
    try stream.thought.?.ids.appendSlice(a, malformed_toks);
    const second_cont = stream.slot.?;
    second_cont.legacy_gen = gen;
    second_cont.prompt_tokens = @intCast(second_cont.full_prompt.len);
    second_cont.completion_tokens = @intCast(malformed_toks.len);
    second_cont.finish_reason = "stop";
    try std.testing.expect(!try stream.resumeThought(a));
    second_cont.legacy_gen = null;
}

test "a max_kv_tokens refusal answers 400 with the cap and the request's reservation, not a 500" {
    var text = forward_refusal_mod.Text{};
    const line = "This request reserves 9000 tokens (prompt 8000 + max_tokens 1000), above the model's max_kv_tokens 4096; lower the prompt or max_tokens, or raise max_kv_tokens";
    text.len = line.len;
    @memcpy(text.buf[0..line.len], line);
    server_state.slotRefusals().forward = text;
    const t = std.testing;
    const w = try mapGenerationError(t.allocator, error.PrefillDoesNotFit);
    defer w.deinit(t.allocator);
    try t.expectEqual(@as(u32, 400), w.code);
    try t.expectEqualStrings("invalid_request_error", w.openai_type);
    try t.expect(std.mem.indexOf(u8, w.message, "max_kv_tokens 4096") != null);
    try t.expect(std.mem.indexOf(u8, w.message, "9000 tokens") != null);
}

test "drainSlotTokens tags client-disconnect cancel lines with req=N" {
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = dir_buf[0..try tmp.dir.realPath(std.testing.io, &dir_buf)];
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/cancel.log", .{dir});

    const saved_level = log.getLevel();
    log.setLevel(.info);
    defer log.setLevel(saved_level);
    try log.openFile(path, 0);
    defer log.closeFile();

    var sv: [2]std.posix.fd_t = undefined;
    try std.testing.expect(std.c.socketpair(1, 1, 0, &sv) == 0);
    defer _ = std.c.close(sv[0]);
    var conn: Conn = undefined;
    Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, std.testing.io);
    _ = std.c.close(sv[1]); // peer disconnects after accept

    var slot = scheduler_mod.Slot.initForTest(std.testing.io, a, scheduler_mod.slot_mod.testSlotModel());
    defer slot.out_buf.deinit(a);
    slot.request_id = 42;
    slot.pushToken(7);

    var out = std.ArrayList(u32).empty;
    defer out.deinit(a);
    const end = try drainSlotTokens(DrainSlot.fromSlot(&slot), &conn, a, &out, null);
    log.closeFile();

    try std.testing.expectEqual(DrainEnd.client_gone, end);
    const text = try tmp.dir.readFileAlloc(std.testing.io, "cancel.log", a, .limited(4096));
    defer a.free(text);
    errdefer std.debug.print("cancel log: {s}\n", .{text});
    try std.testing.expect(std.mem.indexOf(u8, text, "  [cancel] client disconnected while decoding (non-stream) — cancelling slot req=42\n") != null);
}

test "continueAfterThought inherits the head request_id and logs [thought] lines with trailing req=N" {
    const a = std.testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    var tok = try tokenizer_mod.byteTokenizerForTests(a, arena_state.allocator(), &.{ "<think>", "</think>", "<|im_end|>" });
    defer tokenizer_mod.deinitTestTokenizer(&tok);
    const eos_id = tok.specialTokenId("<|im_end|>").?;

    const tpl = "{% for m in messages %}{{ m.role }}:{% if m.reasoning_content %}<think>{{ m.reasoning_content }}</think>{% endif %}{{ m.content }}{% endfor %}";
    var chat_cfg = chat_mod.ChatConfig{ .chat_template = tpl, .bos_token = null, .eos_token = "<|im_end|>", .add_bos_token = false, .allocator = a };
    try chat_cfg.compile();
    defer chat_cfg.dropCompiled();

    var cfg = @import("model.zig").ModelConfig{ .num_hidden_layers = 0 };
    var lm: LoadedModel = undefined;
    lm.id = "";
    lm.path = "";
    lm.config = &cfg;
    lm.handle = null;
    lm.drafter_block_size = 0;
    lm.mtp = null;
    lm.mtp_depth = 0;
    lm.prefix_cache = null;

    var sch = scheduler_mod.submitTestScheduler(a, 4);
    defer {
        sch.deinitCleanupQueueForTest();
        sch.pending.deinit(a);
        sch.prefilling.deinit(a);
        sch.decoding.deinit(a);
    }

    const user: chat_mod.Message = .{ .role = "user", .content = "hi" };
    const head_prompt = try tok.encode(a, "user:hi");
    defer a.free(head_prompt);
    const eos = [_]u32{eos_id};
    // `params.request_id` is null: `submit` assigns the head's id, and the continuation must inherit `slot.request_id`.
    const params: scheduler_mod.SubmitParams = .{
        .request_id = null,
        .model = &lm,
        .prompt_ids = head_prompt,
        .full_prompt = head_prompt,
        .sampling = .{},
        .eos_token_ids = &eos,
        .max_tokens = 64,
    };
    var active_slot = try sch.submit(params);
    defer sch.complete(active_slot);
    const slot = active_slot;
    // The turn's end-of-turn token is the generator's record (`Slot.stopToken`): nothing else of it is read here.
    var gen: generate_mod.Generator = undefined;
    gen.stop_token = eos_id;
    slot.legacy_gen = gen;
    defer slot.legacy_gen = null;
    slot.finish_reason = "stop";
    slot.prompt_tokens = @intCast(head_prompt.len);
    slot.completion_tokens = 4;

    const generated = try tok.encode(a, "<think>hmm</think>");
    defer a.free(generated);
    const r: ThoughtResume = .{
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

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = dir_buf[0..try tmp.dir.realPath(std.testing.io, &dir_buf)];
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/thought.log", .{dir});

    const saved_level = log.getLevel();
    log.setLevel(.debug);
    defer log.setLevel(saved_level);
    try log.openFile(path, 0);
    defer log.closeFile();

    const saved_cont = server_state.continueAfterThought();
    server_state.setContinueAfterThought(true);
    defer server_state.setContinueAfterThought(saved_cont);

    var force: ?decode_constraints.CallForce = null;
    defer if (force) |*f| f.deinit(a);
    const step = try continueAfterThought(a, &sch, &tok, &r, slot, generated, params, &force);
    switch (step) {
        .continued => |c| {
            defer a.free(c.bridge);
            defer a.free(c.thought);
            active_slot = c.slot;
            try std.testing.expectEqual(c.head.request_id, c.slot.request_id);
            logContinuation(c.slot);
        },
        else => return error.TestExpectedContinued,
    }
    _ = keptThought(slot, .max_tokens);
    log.closeFile();

    const text = try tmp.dir.readFileAlloc(std.testing.io, "thought.log", a, .limited(4096));
    defer a.free(text);
    errdefer std.debug.print("thought log:\n{s}\n", .{text});

    var want_req_buf: [32]u8 = undefined;
    const want_req = try std.fmt.bufPrint(&want_req_buf, " req={d}\n", .{slot.request_id});
    try std.testing.expect(std.mem.indexOf(u8, text, "as request ") == null);
    try std.testing.expect(std.mem.indexOf(u8, text, "  [thought] ended its turn inside its thought: continued after its closed think block (") != null);
    try std.testing.expect(std.mem.indexOf(u8, text, "  [thought] ended its turn inside its thought: not continued (max_tokens)") != null);
    try std.testing.expect(std.mem.indexOf(u8, text, "  [thought] 0 of 0 prompt tokens restored, prefill 0 us") != null);
    try std.testing.expectEqual(@as(usize, 3), std.mem.count(u8, text, want_req));
}

/// What an SSE parser keeps: the events, with every comment block dropped.
fn sseEventsOnly(allocator: std.mem.Allocator, raw: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    var blocks = std.mem.splitSequence(u8, raw, "\n\n");
    while (blocks.next()) |block| {
        if (block.len == 0 or block[0] == ':') continue;
        try out.appendSlice(allocator, block);
        try out.appendSlice(allocator, "\n\n");
    }
    return out.toOwnedSlice(allocator);
}

test "a queued stream gets SSE comments while it waits and its events are the same bytes as when not queued" {
    const t = std.testing;
    const events = [_][]const u8{
        "data: {\"choices\":[{\"delta\":{\"content\":\"Hel\"}}]}\n\n",
        "data: {\"choices\":[{\"delta\":{\"content\":\"lo\"}}]}\n\n",
        "data: [DONE]\n\n",
    };
    const wait = slot_admission.QueueWait{ .ahead = 2, .running_prompt = 3000, .running_generated = 8012, .running_max = 32768, .tps = 0 };
    var outs: [2][]u8 = undefined;
    var raws: [2][]u8 = undefined;
    for ([_]bool{ true, false }, 0..) |queued, i| {
        var sv: [2]std.posix.fd_t = undefined;
        try t.expect(std.c.socketpair(1, 1, 0, &sv) == 0);
        defer _ = std.c.close(sv[1]);
        var conn: Conn = undefined;
        Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, t.io);
        for (events) |ev| {
            if (queued) try sendStreamIdle(&conn, wait);
            try conn.writeAll(ev);
        }
        try sendStreamIdle(&conn, null);
        _ = std.c.close(sv[0]);
        var buf: [4096]u8 = undefined;
        raws[i] = try t.allocator.dupe(u8, http_conn.readAllFromPair(sv[1], &buf));
        outs[i] = try sseEventsOnly(t.allocator, raws[i]);
    }
    defer for (outs) |o| t.allocator.free(o);
    defer for (raws) |r| t.allocator.free(r);
    const note = ": queued behind 2 request(s); running 8012 of 32768 tokens\n\n";
    try t.expect(std.mem.startsWith(u8, raws[0], note));
    try t.expectEqual(@as(usize, 3), std.mem.count(u8, raws[0], note));
    try t.expectEqual(@as(usize, 0), std.mem.count(u8, raws[1], "queued"));
    try t.expect(std.mem.endsWith(u8, raws[1], ": keepalive\n\n"));
    try t.expectEqualStrings(outs[1], outs[0]);
}

test "a media encode refused after the restore reaches the client with the text and status it was given" {
    const a = std.testing.allocator;
    var refused = vision_queue.MediaRefusal.init(false, "needs ~9 MB, ~1 MB is available", .{});
    server_state.slotRefusals().media = refused;
    const wire = try mapGenerationError(a, error.MediaRefused);
    defer wire.deinit(a);
    try std.testing.expectEqual(@as(u32, 400), wire.code);
    try std.testing.expectEqualStrings("needs ~9 MB, ~1 MB is available", wire.message);
    try std.testing.expectEqual(@as(?vision_queue.MediaRefusal, null), server_state.slotRefusals().media);
    refused.server_error = true;
    server_state.slotRefusals().media = refused;
    const failed = try mapGenerationError(a, error.MediaRefused);
    defer failed.deinit(a);
    try std.testing.expectEqual(@as(u32, 500), failed.code);
}

test "Sushi quant memory request refusal prices the actual KV width and MTP, and its maximum reaches the wire" {
    try test_note.needArchs(&.{"qwen4"});
    const fixtures = @import("billing/fixtures_test.zig");
    const saved_ctx = runtime_state.shared().server_config.max_context_size;
    defer runtime_state.shared().server_config.max_context_size = saved_ctx;
    const saved_mtp = runtime_state.shared().configured_mtp;
    defer runtime_state.shared().configured_mtp = saved_mtp;
    runtime_state.shared().server_config.max_context_size = 500000;
    runtime_state.shared().configured_mtp = null;
    var cfg = fixtures.qwen4RequestTestConfig();
    cfg.expert_layout = .trellis_k4;
    const chunk: u64 = 1024;
    const budget = bills_ledger.prefillNeededAtChunk(&cfg, 64000, 0, 4, chunk, .{});
    const bill = bills_mod.AdmissionBill{ .needed = bills_ledger.prefillNeededAtChunk(&cfg, 128000, 32000, 4, chunk, .{}), .available = budget, .chunk = chunk };
    const refusal = bills_mod.requestContextRefusal(&cfg, 128000, 32000, trunk.KVQuantConfig.affine(4), bill, .{}).?;
    try std.testing.expectEqual(@as(u64, 4), refusal.kv_bits);
    try std.testing.expectEqual(@as(u32, 64000), refusal.maximum);
    try std.testing.expectEqual(@as(u64, 160000), refusal.requested);
    const mtp = bills_mod.requestContextRefusal(&cfg, 128000, 32000, trunk.KVQuantConfig.affine(4), bill, .{ .mtp_on = true }).?;
    try std.testing.expect(mtp.maximum < refusal.maximum);
    const message = try bills_mod.memoryContextRefusalMessage(std.testing.allocator, refusal);
    defer std.testing.allocator.free(message);
    try std.testing.expect(std.mem.indexOf(u8, message, "Maximum context: 64000 tokens") != null);
    server_state.slotRefusals().memory_context = refusal;
    const wire = try mapGenerationError(std.testing.allocator, error.PrefillDoesNotFit);
    defer wire.deinit(std.testing.allocator);
    try std.testing.expectEqual(@as(u32, 400), wire.code);
    try std.testing.expect(std.mem.indexOf(u8, wire.message, "Maximum context: 64000 tokens") != null);
    try std.testing.expectEqual(@as(?model_registry_mod.MemoryContextRefusal, null), server_state.slotRefusals().memory_context);
    const bare = try mapGenerationError(std.testing.allocator, error.PrefillDoesNotFit);
    defer bare.deinit(std.testing.allocator);
    try std.testing.expectEqualStrings(PREFILL_NOFIT_MSG, bare.message);
}

test "M-17: 33 simultaneous thought-ending requests at max_concurrent=1 never deadlock the pending queue" {
    const a = std.testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    var tok = try tokenizer_mod.byteTokenizerForTests(a, arena_state.allocator(), &.{"<|im_end|>"});
    defer tokenizer_mod.deinitTestTokenizer(&tok);
    const eos_id = tok.specialTokenId("<|im_end|>").?;
    const eos = [_]u32{eos_id};
    const think_open_id: u32 = 300;
    const think_close_id: u32 = 301;
    try tok.addTestToken(think_open_id, "<think>");
    try tok.addTestToken(think_close_id, "</think>");

    const tpl = "{% for m in messages %}{{ m.role }}:{% if m.reasoning_content %}<think>{{ m.reasoning_content }}</think>{% endif %}{{ m.content }}{% endfor %}";
    var chat_cfg = chat_mod.ChatConfig{ .chat_template = tpl, .bos_token = null, .eos_token = "<|im_end|>", .add_bos_token = false, .allocator = a };
    try chat_cfg.compile();
    defer chat_cfg.dropCompiled();

    var cfg = @import("model.zig").ModelConfig{ .num_hidden_layers = 0 };
    var lm: LoadedModel = undefined;
    lm.id = "";
    lm.path = "";
    lm.config = &cfg;
    lm.handle = null;
    lm.drafter_block_size = 0;
    lm.mtp = null;
    lm.mtp_depth = 0;
    lm.prefix_cache = null;
    lm.tokenize_cache = null;

    // Default max_concurrent=1 => queue_cap = 1 + 32 = 33.
    const n_reqs: usize = 33;
    var sch = scheduler_mod.submitTestScheduler(a, 1 + 32);
    defer {
        while (sch.popCleanupLocked()) |s| {
            s.legacy_gen = null;
            s.deinit();
        }
        for (sch.pending.items) |s| {
            s.legacy_gen = null;
            s.deinit();
        }
        sch.pending.deinit(a);
        sch.prefilling.deinit(a);
        sch.decoding.deinit(a);
    }

    const saved_cont = server_state.continueAfterThought();
    server_state.setContinueAfterThought(true);
    defer server_state.setContinueAfterThought(saved_cont);

    const user: chat_mod.Message = .{ .role = "user", .content = "hi" };
    const head_prompt = try tok.encode(a, "user:hi");
    defer a.free(head_prompt);
    const thought: ThoughtResume = .{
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

    const Shared = struct {
        sch: *scheduler_mod.Scheduler,
        lm: *LoadedModel,
        tok: *const Tokenizer,
        prompt: []const u32,
        eos: []const u32,
        thought: *const ThoughtResume,
        think_open_id: u32,
        think_close_id: u32,
        eos_id: u32,
        done_count: std.atomic.Value(usize) = .init(0),
        ready_submitted: std.atomic.Value(bool) = .init(false),
        deadlocked: std.atomic.Value(bool) = .init(false),
        errors: [n_reqs]?anyerror = @splat(null),
        continued_ok: [n_reqs]bool = @splat(false),
    };
    var shared = Shared{
        .sch = &sch,
        .lm = &lm,
        .tok = &tok,
        .prompt = head_prompt,
        .eos = &eos,
        .thought = &thought,
        .think_open_id = think_open_id,
        .think_close_id = think_close_id,
        .eos_id = eos_id,
    };

    const Driver = struct {
        shared: *Shared,
        fn drainCleanup(s: *scheduler_mod.Scheduler) void {
            while (s.popCleanupLocked()) |dead| {
                dead.legacy_gen = null;
                dead.deinit();
            }
        }
        fn run(self: @This()) void {
            const s = self.shared.sch;
            const io = s.io;
            const start_ms = nowMsMonotonic(io);
            // Wait until all 33 initial requests saturate the pending queue (deterministic trigger).
            s.queue_mu.lockUncancelable(io);
            while (s.pending.items.len < n_reqs and nowMsMonotonic(io) - start_ms < 2000) {
                s.queue_cond.waitTimeout(io, &s.queue_mu, .{ .duration = .{ .raw = .fromMilliseconds(10), .clock = .awake } }) catch {};
            }
            s.queue_mu.unlock(io);
            self.shared.ready_submitted.store(true, .release);

            while (self.shared.done_count.load(.acquire) < n_reqs) {
                if (nowMsMonotonic(io) - start_ms >= 2000) {
                    self.shared.deadlocked.store(true, .release);
                    s.beginShutdown();
                    return;
                }
                s.queue_mu.lockUncancelable(io);
                drainCleanup(s);
                const next_slot: ?*scheduler_mod.Slot = if (s.pending.items.len > 0) s.pending.orderedRemove(0) else null;
                if (next_slot == null) {
                    s.queue_cond.waitTimeout(io, &s.queue_mu, .{ .duration = .{ .raw = .fromMilliseconds(10), .clock = .awake } }) catch {};
                    drainCleanup(s);
                    s.queue_mu.unlock(io);
                    continue;
                }
                s.queue_mu.unlock(io);

                const sl = next_slot.?;
                if (sl.continuation_of == null) {
                    var gen: generate_mod.Generator = undefined;
                    gen.stop_token = self.shared.eos_id;
                    sl.legacy_gen = gen;
                    sl.prompt_tokens = @intCast(sl.full_prompt.len);
                    for ([_]u32{ self.shared.think_open_id, 'h', 'm', 'm', self.shared.think_close_id }) |t_id| sl.pushToken(t_id);
                    sl.completion_tokens = 5;
                    sl.markFinished("stop");
                } else {
                    sl.prompt_tokens = @intCast(sl.full_prompt.len);
                    for ("ok") |ch| sl.pushToken(ch);
                    sl.completion_tokens = 2;
                    sl.markFinished("stop");
                }
            }
            s.queue_mu.lockUncancelable(io);
            drainCleanup(s);
            s.queue_mu.unlock(io);
        }
    };

    const Worker = struct {
        shared: *Shared,
        idx: usize,
        fn run(self: @This()) void {
            defer _ = self.shared.done_count.fetchAdd(1, .acq_rel);
            var res = nonStreamingViaScheduler(
                std.testing.allocator,
                self.shared.sch,
                self.shared.lm,
                self.shared.tok,
                self.shared.prompt,
                self.shared.prompt,
                64,
                .{},
                self.shared.eos,
                0,
                false,
                true,
                false,
                false,
                false,
                0,
                null,
                &.{},
                0,
                null,
                null,
                .{},
                self.shared.thought,
                null,
            ) catch |err| {
                self.shared.errors[self.idx] = err;
                return;
            };
            defer res.deinit(std.testing.allocator);
            const details_ok = if (res.finish_details) |d| std.mem.eql(u8, d, reply_mod.thought_continued) else false;
            self.shared.continued_ok[self.idx] = details_ok and std.mem.eql(u8, res.text, "<think>hmm</think>ok");
        }
    };

    const driver_thread = try std.Thread.spawn(.{}, Driver.run, .{Driver{ .shared = &shared }});
    var workers: [n_reqs]std.Thread = undefined;
    var spawned: usize = 0;
    var joined = false;
    errdefer if (!joined) {
        sch.beginShutdown();
        for (workers[0..spawned]) |w| w.join();
        driver_thread.join();
    };
    for (0..n_reqs) |i| {
        workers[i] = try std.Thread.spawn(.{}, Worker.run, .{Worker{ .shared = &shared, .idx = i }});
        spawned += 1;
    }
    joined = true;
    for (workers[0..spawned]) |w| w.join();
    driver_thread.join();

    try std.testing.expect(!shared.deadlocked.load(.acquire));
    for (0..n_reqs) |i| {
        try std.testing.expectEqual(@as(?anyerror, null), shared.errors[i]);
        try std.testing.expect(shared.continued_ok[i]);
    }
    try std.testing.expectEqual(@as(u32, 0), sch.in_flight);
}

test "R3S-07: StreamingTokenStream.nextOrIdle preserves per-slot logprob alignment across resumeThought" {
    const a = std.testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    var tok = try tokenizer_mod.byteTokenizerForTests(a, arena_state.allocator(), &.{ "<think>", "</think>", "<|im_end|>" });
    defer tokenizer_mod.deinitTestTokenizer(&tok);
    const eos_id = tok.specialTokenId("<|im_end|>").?;

    const tpl = "{% for m in messages %}{{ m.role }}:{% if m.reasoning_content %}<think>{{ m.reasoning_content }}</think>{% endif %}{{ m.content }}{% endfor %}";
    var chat_cfg = chat_mod.ChatConfig{ .chat_template = tpl, .bos_token = null, .eos_token = "<|im_end|>", .add_bos_token = false, .allocator = a };
    try chat_cfg.compile();
    defer chat_cfg.dropCompiled();

    var cfg = @import("model.zig").ModelConfig{ .num_hidden_layers = 0 };
    var lm: LoadedModel = undefined;
    lm.id = "";
    lm.path = "";
    lm.config = &cfg;
    lm.handle = null;
    lm.drafter_block_size = 0;
    lm.mtp = null;
    lm.mtp_depth = 0;
    lm.prefix_cache = null;

    var sch = scheduler_mod.submitTestScheduler(a, 4);
    defer {
        sch.deinitCleanupQueueForTest();
        sch.pending.deinit(a);
        sch.prefilling.deinit(a);
        sch.decoding.deinit(a);
    }

    const user: chat_mod.Message = .{ .role = "user", .content = "hi" };
    const head_prompt = try tok.encode(a, "user:hi");
    defer a.free(head_prompt);
    const eos = [_]u32{eos_id};
    const params: scheduler_mod.SubmitParams = .{
        .request_id = null,
        .model = &lm,
        .prompt_ids = head_prompt,
        .full_prompt = head_prompt,
        .sampling = .{},
        .eos_token_ids = &eos,
        .max_tokens = 64,
        .top_logprobs = 2,
    };
    const head_slot = try sch.submit(params);
    var gen: generate_mod.Generator = undefined;
    gen.stop_token = eos_id;
    head_slot.legacy_gen = gen;
    defer {
        head_slot.legacy_gen = null;
        if (!head_slot.detached.load(.acquire)) sch.complete(head_slot);
    }

    const head_toks = try tok.encode(a, "<think>hmm</think>");
    defer a.free(head_toks);
    for (head_toks, 0..) |t, i| {
        const top = try a.dupe(generate_mod.LogprobEntry, &.{.{ .token_id = t, .logprob = -0.1 * @as(f32, @floatFromInt(i + 1)) }});
        head_slot.pushTokenWithLogprob(t, .{ .token_id = t, .logprob = -0.1 * @as(f32, @floatFromInt(i + 1)), .top = top });
    }
    head_slot.prompt_tokens = @intCast(head_prompt.len);
    head_slot.completion_tokens = @intCast(head_toks.len);
    head_slot.markFinished("stop");

    const r: ThoughtResume = .{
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

    var stream = StreamingTokenStream.initFromSlot(head_slot, .regular, &eos);
    defer stream.deinit(a);
    stream.armThought(&sch, &tok, &r, params);

    // Drain all head tokens and verify each carries its own logprob.
    for (head_toks) |want_t| {
        const ev = try stream.nextOrIdle(a, 100);
        try std.testing.expectEqual(@as(u32, want_t), ev.token);
        const lp = stream.takeLastLogprob() orelse return error.TestUnexpectedResult;
        defer lp.deinit(a);
        try std.testing.expectEqual(want_t, lp.token_id);
    }

    const ContFeeder = struct {
        sch: *scheduler_mod.Scheduler,
        head: *scheduler_mod.Slot,
        tok0: u32,
        tok1: u32,
        fn run(self: @This()) void {
            var waited: usize = 0;
            while (waited < 500) : (waited += 1) {
                self.sch.queue_mu.lockUncancelable(std.testing.io);
                var found: ?*scheduler_mod.Slot = null;
                for (self.sch.pending.items) |s| {
                    if (s != self.head) {
                        found = s;
                        break;
                    }
                }
                self.sch.queue_mu.unlock(std.testing.io);
                if (found) |cont| {
                    const t0 = std.testing.allocator.dupe(generate_mod.LogprobEntry, &.{.{ .token_id = self.tok0, .logprob = -0.25 }}) catch return;
                    cont.pushTokenWithLogprob(self.tok0, .{ .token_id = self.tok0, .logprob = -0.25, .top = t0 });
                    const t1 = std.testing.allocator.dupe(generate_mod.LogprobEntry, &.{.{ .token_id = self.tok1, .logprob = -0.75 }}) catch return;
                    cont.pushTokenWithLogprob(self.tok1, .{ .token_id = self.tok1, .logprob = -0.75, .top = t1 });
                    cont.completion_tokens = 2;
                    cont.markFinished("stop");
                    return;
                }
                std.testing.io.sleep(.fromMilliseconds(1), .awake) catch {};
            }
        }
    };
    const cont_toks = try tok.encode(a, "ok");
    defer a.free(cont_toks);
    const feeder = try std.Thread.spawn(.{}, ContFeeder.run, .{ContFeeder{
        .sch = &sch,
        .head = head_slot,
        .tok0 = cont_toks[0],
        .tok1 = cont_toks[1],
    }});
    defer feeder.join();

    // Continuation tokens must carry continuation slot's logprobs[0] and logprobs[1].
    const ev0 = try stream.nextOrIdle(a, 500);
    try std.testing.expectEqual(cont_toks[0], ev0.token);
    const lp0 = stream.takeLastLogprob() orelse return error.TestUnexpectedResult;
    defer lp0.deinit(a);
    try std.testing.expectEqual(cont_toks[0], lp0.token_id);
    try std.testing.expectApproxEqAbs(@as(f32, -0.25), lp0.logprob, 1e-6);

    const ev1 = try stream.nextOrIdle(a, 500);
    try std.testing.expectEqual(cont_toks[1], ev1.token);
    const lp1 = stream.takeLastLogprob() orelse return error.TestUnexpectedResult;
    defer lp1.deinit(a);
    try std.testing.expectEqual(cont_toks[1], lp1.token_id);
    try std.testing.expectApproxEqAbs(@as(f32, -0.75), lp1.logprob, 1e-6);
}

test "sendGenerationError writes nothing on WriteFailed, write_state.err, or peer_gone" {
    const t = std.testing;
    const a = t.allocator;
    const Case = enum { write_failed, write_state_err, peer_gone };
    var seq: u64 = 0;
    const surfaces = [_]ErrorSurface{ .openai, .completions, .anthropic, .{ .responses = &seq }, .gemini };

    for (surfaces) |surface| {
        for ([_]bool{ false, true }) |streamed| {
            for ([_]Case{ .write_failed, .write_state_err, .peer_gone }) |case| {
                var sv: [2]std.posix.fd_t = undefined;
                try t.expectEqual(@as(c_int, 0), std.c.socketpair(std.posix.AF.UNIX, std.posix.SOCK.STREAM, 0, &sv));
                defer _ = std.c.close(sv[1]);
                const conn = try a.create(Conn);
                defer a.destroy(conn);
                Conn.init(conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, t.io);
                conn.sse_headers_sent = streamed;
                if (case == .write_state_err) conn.write_state.err = error.SendTimedOut;
                if (case == .peer_gone) conn.peer_gone = true;

                // Seed threadlocal refusal latches to confirm early return also clears them cleanly.
                server_state.slotRefusals().media = .{ .server_error = false };
                const err: anyerror = if (case == .write_failed) error.WriteFailed else error.GenerationFailed;
                try sendGenerationError(a, conn, err, surface);
                try t.expectEqual(@as(?vision_queue.MediaRefusal, null), server_state.slotRefusals().media);

                _ = std.c.close(sv[0]);
                var buf: [1024]u8 = undefined;
                try t.expectEqual(@as(usize, 0), http_conn.readAllFromPair(sv[1], &buf).len);
            }
        }
    }
}

test "nonStreamingViaScheduler: preserves logprobs across thought and malformed recovery continuations" {
    const a = std.testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    var tok = try tokenizer_mod.byteTokenizerForTests(a, arena_state.allocator(), &.{ "<think>", "</think>", "｜DSML｜", "<|im_end|>" });
    defer tokenizer_mod.deinitTestTokenizer(&tok);
    const eos_id = tok.specialTokenId("<|im_end|>").?;

    const tpl = "{% for m in messages %}{{ m.role }}:{% if m.reasoning_content %}<think>{{ m.reasoning_content }}</think>{% endif %}{{ m.content }}{% endfor %}";
    var chat_cfg = chat_mod.ChatConfig{ .chat_template = tpl, .bos_token = null, .eos_token = "<|im_end|>", .add_bos_token = false, .allocator = a };
    try chat_cfg.compile();
    defer chat_cfg.dropCompiled();

    var cfg = @import("model.zig").ModelConfig{ .num_hidden_layers = 0 };
    var lm: LoadedModel = undefined;
    lm.id = "";
    lm.path = "";
    lm.config = &cfg;
    lm.handle = null;
    lm.drafter_block_size = 0;
    lm.mtp = null;
    lm.mtp_depth = 0;
    lm.prefix_cache = null;

    var sch = scheduler_mod.submitTestScheduler(a, 4);
    defer {
        sch.deinitCleanupQueueForTest();
        sch.pending.deinit(a);
        sch.prefilling.deinit(a);
        sch.decoding.deinit(a);
    }

    const user: chat_mod.Message = .{ .role = "user", .content = "hi" };
    const head_prompt = try tok.encode(a, "user:hi");
    defer a.free(head_prompt);
    const eos = [_]u32{eos_id};
    const head_toks = try tok.encode(a, "<think>hmm</think>");
    defer a.free(head_toks);
    const malformed_toks = try tok.encode(a, "<think>recovery</think>\n\n<｜DSML｜ calls for={\"pattern\":\"get_weather\",\"path\":\"adpc-jenkins\"}</｜DSML｜ par");
    defer a.free(malformed_toks);
    const cont_toks = try tok.encode(a, "ok");
    defer a.free(cont_toks);

    const Feeder = struct {
        sch: *scheduler_mod.Scheduler,
        eos_id: u32,
        head_toks: []const u32,
        malformed_toks: []const u32,
        cont_toks: []const u32,
        head_slot_out: *?*scheduler_mod.Slot,
        malformed_slot_out: *?*scheduler_mod.Slot,
        fn run(self: @This()) void {
            var head_slot: ?*scheduler_mod.Slot = null;
            var waited: usize = 0;
            while (waited < 500) : (waited += 1) {
                self.sch.queue_mu.lockUncancelable(std.testing.io);
                if (self.sch.pending.items.len > 0) head_slot = self.sch.pending.items[0];
                self.sch.queue_mu.unlock(std.testing.io);
                if (head_slot != null) break;
                std.testing.io.sleep(.fromMilliseconds(1), .awake) catch {};
            }
            const hs = head_slot orelse return;
            self.head_slot_out.* = hs;
            var gen: generate_mod.Generator = undefined;
            gen.stop_token = self.eos_id;
            hs.legacy_gen = gen;
            for (self.head_toks, 0..) |tok_id, i| {
                const lp = -0.1 * @as(f32, @floatFromInt(i + 1));
                const top = std.testing.allocator.dupe(generate_mod.LogprobEntry, &.{.{ .token_id = tok_id, .logprob = lp }}) catch return;
                hs.pushTokenWithLogprob(tok_id, .{ .token_id = tok_id, .logprob = lp, .top = top });
            }
            hs.prompt_tokens = 7;
            hs.completion_tokens = @intCast(self.head_toks.len);
            hs.markFinished("stop");

            waited = 0;
            while (waited < 500) : (waited += 1) {
                self.sch.queue_mu.lockUncancelable(std.testing.io);
                var cont_slot: ?*scheduler_mod.Slot = null;
                for (self.sch.pending.items) |s| {
                    if (s != hs) {
                        cont_slot = s;
                        break;
                    }
                }
                self.sch.queue_mu.unlock(std.testing.io);
                if (cont_slot) |cs| {
                    self.malformed_slot_out.* = cs;
                    cs.legacy_gen = gen;
                    for (self.malformed_toks) |tok_id| {
                        const top = std.testing.allocator.dupe(generate_mod.LogprobEntry, &.{.{ .token_id = tok_id, .logprob = -0.25 }}) catch return;
                        cs.pushTokenWithLogprob(tok_id, .{ .token_id = tok_id, .logprob = -0.25, .top = top });
                    }
                    cs.prompt_tokens = @intCast(cs.full_prompt.len);
                    cs.completion_tokens = @intCast(self.malformed_toks.len);
                    cs.markFinished("stop");

                    waited = 0;
                    while (waited < 500) : (waited += 1) {
                        self.sch.queue_mu.lockUncancelable(std.testing.io);
                        var recovered_slot: ?*scheduler_mod.Slot = null;
                        for (self.sch.pending.items) |s| {
                            if (s != hs and s != cs) {
                                recovered_slot = s;
                                break;
                            }
                        }
                        self.sch.queue_mu.unlock(std.testing.io);
                        if (recovered_slot) |rs| {
                            const t0 = std.testing.allocator.dupe(generate_mod.LogprobEntry, &.{.{ .token_id = self.cont_toks[0], .logprob = -0.5 }}) catch return;
                            rs.pushTokenWithLogprob(self.cont_toks[0], .{ .token_id = self.cont_toks[0], .logprob = -0.5, .top = t0 });
                            const t1 = std.testing.allocator.dupe(generate_mod.LogprobEntry, &.{.{ .token_id = self.cont_toks[1], .logprob = -0.75 }}) catch return;
                            rs.pushTokenWithLogprob(self.cont_toks[1], .{ .token_id = self.cont_toks[1], .logprob = -0.75, .top = t1 });
                            rs.prompt_tokens = @intCast(rs.full_prompt.len);
                            rs.completion_tokens = 2;
                            rs.markFinished("stop");
                            return;
                        }
                        std.testing.io.sleep(.fromMilliseconds(1), .awake) catch {};
                    }
                    return;
                }
                std.testing.io.sleep(.fromMilliseconds(1), .awake) catch {};
            }
        }
    };

    var head_slot_ref: ?*scheduler_mod.Slot = null;
    defer if (head_slot_ref) |hs| {
        hs.legacy_gen = null;
    };
    var malformed_slot_ref: ?*scheduler_mod.Slot = null;
    defer if (malformed_slot_ref) |cs| {
        cs.legacy_gen = null;
    };
    const feeder = try std.Thread.spawn(.{}, Feeder.run, .{Feeder{
        .sch = &sch,
        .eos_id = eos_id,
        .head_toks = head_toks,
        .malformed_toks = malformed_toks,
        .cont_toks = cont_toks,
        .head_slot_out = &head_slot_ref,
        .malformed_slot_out = &malformed_slot_ref,
    }});
    defer feeder.join();

    const saved_cont = server_state.continueAfterThought();
    server_state.setContinueAfterThought(true);
    defer server_state.setContinueAfterThought(saved_cont);

    const r: ThoughtResume = .{
        .chat_config = &chat_cfg,
        .messages = &.{user},
        .tools_json = "[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"parameters\":{\"type\":\"object\",\"properties\":{}}}}]",
        .tool_choice_instruction = null,
        .enable_thinking = true,
        .effort = null,
        .stops = &.{},
        .has_tools = true,
        .allow_parallel = true,
        .tool_choice = .auto,
    };

    var res = try nonStreamingViaScheduler(
        a,
        &sch,
        &lm,
        &tok,
        head_prompt,
        head_prompt,
        4096,
        .{},
        &eos,
        0,
        true,
        true,
        false,
        false,
        false,
        5_000_000_000,
        null,
        &.{},
        0,
        null,
        null,
        .{ .top_logprobs = 2 },
        &r,
        null,
    );
    defer res.deinit(a);

    const lps = res.token_logprobs orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(head_toks.len + malformed_toks.len + cont_toks.len, lps.len);
    try std.testing.expectEqual(@as(u32, @intCast(lps.len)), res.completion_tokens);
    for (head_toks, 0..) |want_t, i| {
        try std.testing.expectEqual(want_t, lps[i].token_id);
        try std.testing.expectApproxEqAbs(-0.1 * @as(f32, @floatFromInt(i + 1)), lps[i].logprob, 1e-6);
    }
    for (malformed_toks, 0..) |want_t, i| {
        const at = head_toks.len + i;
        try std.testing.expectEqual(want_t, lps[at].token_id);
        try std.testing.expectApproxEqAbs(@as(f32, -0.25), lps[at].logprob, 1e-6);
    }
    try std.testing.expectEqual(cont_toks[0], lps[head_toks.len + malformed_toks.len].token_id);
    try std.testing.expectApproxEqAbs(@as(f32, -0.5), lps[head_toks.len + malformed_toks.len].logprob, 1e-6);
    try std.testing.expectEqual(cont_toks[1], lps[head_toks.len + malformed_toks.len + 1].token_id);
    try std.testing.expectApproxEqAbs(@as(f32, -0.75), lps[head_toks.len + malformed_toks.len + 1].logprob, 1e-6);
}

test "takeSpecBatchTokens: stops at index-0 EOS without leaking post-EOS tokens" {
    const a = std.testing.allocator;
    const eos = [_]u32{ 2, 9 };

    // Index-0 EOS followed by non-EOS tokens must stop immediately and leak nothing.
    {
        var pending: std.ArrayList(u32) = .empty;
        defer pending.deinit(a);
        const taken = try takeSpecBatchTokens(a, &.{ 2, 42, 43 }, &eos, &pending);
        try std.testing.expect(taken.hit_eos);
        try std.testing.expectEqual(@as(?u32, null), taken.first);
        try std.testing.expectEqual(@as(usize, 0), pending.items.len);
    }

    // Mid-batch EOS keeps only tokens strictly before EOS.
    {
        var pending: std.ArrayList(u32) = .empty;
        defer pending.deinit(a);
        const taken = try takeSpecBatchTokens(a, &.{ 10, 20, 9, 42 }, &eos, &pending);
        try std.testing.expect(taken.hit_eos);
        try std.testing.expectEqual(@as(?u32, 10), taken.first);
        try std.testing.expectEqualSlices(u32, &.{20}, pending.items);
    }

    // Batch with no EOS yields first and queues the rest.
    {
        var pending: std.ArrayList(u32) = .empty;
        defer pending.deinit(a);
        const taken = try takeSpecBatchTokens(a, &.{ 10, 20, 30 }, &eos, &pending);
        try std.testing.expect(!taken.hit_eos);
        try std.testing.expectEqual(@as(?u32, 10), taken.first);
        try std.testing.expectEqualSlices(u32, &.{ 20, 30 }, pending.items);
    }
}
