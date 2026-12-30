//! Shared server-tier streaming pump driving scheduler token delivery, stop gates, idle/progress keepalives,
//! client-disconnect cancellation, and two-phase `ReplyStream` teardown (`drainTail` BEFORE `finalize*`).
const std = @import("std");
const tokenizer_mod = @import("text_chat.zig").tokenizer;
const Tokenizer = tokenizer_mod.Tokenizer;
const scheduler_mod = @import("scheduler/state.zig");
const slot_admission = @import("slot_admission.zig");
const server_state = @import("server_state.zig");
const http_conn = @import("http_conn.zig");
const Conn = http_conn.Conn;
const request_admission = @import("request_admission.zig");
const generation_stream = @import("generation_stream.zig");
const StreamingTokenStream = generation_stream.StreamingTokenStream;
const generate_mod = @import("generate.zig");
const sampler = @import("sampler.zig");
const trunk = @import("trunk.zig");
const vision_queue = @import("media_types.zig");
const prefix_cache_mod = @import("prefix_cache_client.zig");
const prefix_policy = @import("prefix_policy.zig");
const model_registry_mod = @import("model_registry.zig");
const io_util = @import("io_util.zig");
const log = @import("log.zig");

/// Unified per-request job descriptor shared across all 5 HTTP generative surfaces
/// (`/v1/chat/completions`, `/v1/messages`, `/v1/responses`, `/v1beta/models`, `/v1/completions`),
/// replacing the 19–27-argument streaming and non-streaming handler signatures.
pub const StreamJobParams = struct {
    lm: *model_registry_mod.LoadedModel,
    tok: *const Tokenizer,
    prompt_ids: []const u32,
    max_tokens: u32,
    sampling: sampler.SamplingParams,
    eos_token_ids: []const u32,
    stop_sequences: []const []const u8 = &.{},
    model_name: []const u8 = "",
    has_tools: bool = false,
    tools_json: ?[]const u8 = null,
    allow_parallel_tools: bool = true,
    enable_thinking: bool = false,
    reasoning_budget: i32 = -1,
    enable_drafter: bool = false,
    enable_mtp: bool = false,
    allow_batch_mtp: bool = false,
    deferred_media: ?*vision_queue.DeferredMedia = null,
    media_chain: []const prefix_cache_mod.MediaSpan = &.{},
    cache_key: u64 = 0,
    prefix_cache_mode: ?prefix_policy.PrefixCacheMode = null,
    kv_quant_override: ?trunk.KVQuantConfig = null,
    tokenize_ns: u64 = 0,
    thought: ?*const generation_stream.ThoughtResume = null,
    request_id: u64 = 0,
    keep_ids: bool = false,
    return_progress: bool = false,
    top_logprobs: ?u32 = null,
    /// Optional tokenized OpenAI `prediction` content for lossless BurstEdit lookup drafting.
    prediction_ids: []const u32 = &.{},
};

/// Shared monotonic `prompt_progress` tracker for the OpenAI generation streams.
pub const ProgressTracker = struct {
    fallback: usize,
    sent: ?generation_stream.PrefillNumbers = null,
    sent_at: i64 = 0,
    window: bool = false,

    pub fn init(prompt_len: usize) ProgressTracker {
        return .{ .fallback = prompt_len };
    }

    pub fn emitInitial(self: *ProgressTracker, io: std.Io, emit_fn: anytype) !void {
        try emit_fn.emitProgress(self.fallback, 0, 0, 0);
        self.sent = .{ .total = self.fallback, .cache = 0, .processed = 0, .time_ms = 0 };
        self.sent_at = io_util.nowMsMonotonic(io);
    }

    pub fn onIdle(self: *ProgressTracker, io: std.Io, slot: *const scheduler_mod.Slot, emit_fn: anytype) !bool {
        const sent = self.sent orelse return false;
        const n = generation_stream.PrefillNumbers.of(slot, self.fallback);
        if (!n.movedFrom(sent)) return false;
        const now = io_util.nowMsMonotonic(io);
        if (!self.window or now - self.sent_at >= generation_stream.PROGRESS_INTERVAL_MS) {
            try emit_fn.emitProgress(n.total, n.cache, n.processed, n.time_ms);
            self.sent = n;
            self.sent_at = now;
            self.window = true;
        }
        return true;
    }

    pub fn onFirstToken(self: *ProgressTracker, io: std.Io, slot: *const scheduler_mod.Slot, emit_fn: anytype) !void {
        const sent = self.sent orelse return;
        const fin = generation_stream.PrefillNumbers.finalOf(slot, self.fallback);
        if (sent.processed != fin.processed or sent.total != fin.total) {
            try emit_fn.emitProgress(fin.total, fin.cache, fin.processed, fin.time_ms);
            self.sent = fin;
            self.sent_at = io_util.nowMsMonotonic(io);
        }
    }
};

/// Submit a streaming slot from `job`, transferring `job.deferred_media` ownership safely into the
/// scheduler (or freeing it on error), picking speculative mode, and arming thought continuation.
pub fn submitSurfaceSlot(
    /// Null: no connection (the engine dylib's requests).
    stream: ?*Conn,
    job: StreamJobParams,
    log_spec_label: ?[]const u8,
) !Submitted {
    var ve_local = job.deferred_media;
    defer if (ve_local) |d| d.deinit();

    const stream_mode = request_admission.pickStreamMode(
        job.enable_mtp,
        request_admission.mtpCapable(job.lm),
        job.sampling,
    );
    if (log_spec_label) |lbl| {
        if (stream_mode == .drafter) log.info("  drafter=enabled ({s}, block_size={d}) req={d}\n", .{ lbl, job.lm.drafter_block_size, job.request_id });
        if (stream_mode == .mtp) log.info("  {s}=enabled ({s}, depth={d}) req={d}\n", .{ request_admission.headDrafterName(job.lm), lbl, job.lm.mtp_depth, job.request_id });
    }
    request_admission.noteMtpRefused(job.enable_mtp, request_admission.mtpCapable(job.lm), job.sampling);

    const slot_ve = ve_local;
    ve_local = null;
    const sch = server_state.shared().global_scheduler.?;
    return submitStreamSlot(sch, job.tok, .{
        .request_id = job.request_id,
        .model = job.lm,
        .prompt_ids = job.prompt_ids,
        .full_prompt = job.prompt_ids,
        .keep_ids = job.keep_ids,
        .cached_tokens = 0,
        .has_tools = job.has_tools,
        .enable_thinking = job.enable_thinking,
        .sampling = job.sampling,
        .eos_token_ids = job.eos_token_ids,
        .max_tokens = job.max_tokens,
        .timeout_ns = request_admission.getTimeoutNs(),
        .enable_drafter = stream_mode == .drafter,
        .drafter_block_size = job.lm.drafter_block_size,
        .allow_batch_mtp = job.allow_batch_mtp,
        .enable_mtp = stream_mode == .mtp,
        .mtp = if (stream_mode == .mtp) job.lm.mtp else null,
        .mtp_depth = job.lm.mtp_depth,
        .return_progress = job.return_progress,
        .deferred_media = slot_ve,
        .vision_key = if (job.media_chain.len > 0) prefix_cache_mod.chainKey(job.media_chain) else 0,
        .media_chain = job.media_chain,
        .session_tag = if (stream) |c| c.session_tag else @splat(0),
        .ablation = if (stream) |c| c.ablation else null,
        .cache_key = job.cache_key,
        .prefix_cache_mode = job.prefix_cache_mode orelse (if (stream) |c| c.prefix_cache_mode else .read_write),
        .kv_quant_config = job.kv_quant_override,
        .top_logprobs = job.top_logprobs,
        .prediction_ids = job.prediction_ids,
    }, stream_mode, job.eos_token_ids, job.thought);
}

pub const NonStreamStopSpec = struct {
    stops: []const []const u8 = &.{},
    completion_skip_special: ?bool = null,
    keep_ids: bool = false,
    top_logprobs: ?u32 = null,
};

/// Unified non-streaming scheduler submission for all 5 HTTP surfaces, transferring `job.deferred_media`
/// ownership safely into the slot and picking speculative modes once.
pub fn runNonStreaming(
    allocator: std.mem.Allocator,
    stream: *Conn,
    job: StreamJobParams,
    stop: NonStreamStopSpec,
) !generate_mod.GenerationResult {
    var ve_local = job.deferred_media;
    defer if (ve_local) |d| d.deinit();

    const spec = request_admission.requestSpecModes(
        job.enable_mtp,
        request_admission.mtpCapable(job.lm),
        job.sampling,
    );
    const slot_ve = ve_local;
    ve_local = null;
    return generation_stream.nonStreamingViaScheduler(
        allocator,
        server_state.shared().global_scheduler.?,
        job.lm,
        job.tok,
        job.prompt_ids,
        job.prompt_ids,
        job.max_tokens,
        job.sampling,
        job.eos_token_ids,
        0,
        job.has_tools,
        job.enable_thinking,
        spec.use_drafter,
        spec.use_mtp,
        job.allow_batch_mtp,
        request_admission.getTimeoutNs(),
        slot_ve,
        job.media_chain,
        job.cache_key,
        job.kv_quant_override,
        stream,
        .{
            .stops = stop.stops,
            .completion_skip_special = stop.completion_skip_special,
            .keep_ids = stop.keep_ids,
            .top_logprobs = stop.top_logprobs,
            .prefix_cache_mode = job.prefix_cache_mode orelse stream.prefix_cache_mode,
            .prediction_ids = job.prediction_ids,
        },
        job.thought,
        job.request_id,
    );
}

pub const RawTokenAction = enum { cont, stopped, client_gone };

/// Unified streaming pump for raw-token surfaces (`/v1/completions`) that run their own
/// token/logprob buffer instead of `ReplyStream`, sharing slot submission, idle keepalives,
/// `return_progress`, client-disconnect cancellation, and two-phase slot finalization.
pub fn runRawTokenPump(
    allocator: std.mem.Allocator,
    stream: *Conn,
    job: StreamJobParams,
    sink: anytype,
) !PumpResult {
    const SinkT = @TypeOf(sink.*);
    const has_idle_progress = comptime @hasDecl(SinkT, "onIdleProgress");
    const has_token_progress = comptime @hasDecl(SinkT, "onTokenProgress");
    const sch = server_state.shared().global_scheduler.?;
    var submitted = try submitSurfaceSlot(stream, job, "streaming");
    defer submitted.deinit(allocator, sch);

    if (comptime @hasDecl(SinkT, "onOpen")) {
        try sink.onOpen();
    }

    var ts = &submitted.ts;
    var tail_flush = false;
    var stopped = false;
    var client_gone = false;
    var progress_final = false;

    while (true) {
        if (stopped) break;
        var tok_lp: ?generate_mod.TokenLogprob = null;
        defer if (tok_lp) |lp| lp.deinit(allocator);
        const token_id: u32 = switch (try ts.nextOrIdle(allocator, Conn.STREAM_KEEPALIVE_MS)) {
            .token => |t| blk: {
                if (job.top_logprobs != null) tok_lp = ts.takeLastLogprob();
                break :blk t;
            },
            .done => if (sink.hasHeld()) flush: {
                tail_flush = true;
                break :flush 0;
            } else break,
            .idle => {
                if (try handleIdle(stream, ts, .{ .request_id = job.request_id, .tok = job.tok, .sch = sch, .keepalive_style = .sse_comment }, has_idle_progress, progress_final, sink)) {
                    client_gone = true;
                    break;
                }
                continue;
            },
        };
        if (has_token_progress and !progress_final) {
            progress_final = true;
            if (ts.slot) |s| {
                sink.onTokenProgress(s) catch |err| {
                    if (@as(anyerror, err) == error.OutOfMemory) return error.OutOfMemory;
                    generation_stream.logClientCancel("progress write failed (client disconnected)", job.request_id);
                    s.cancel();
                    client_gone = true;
                    break;
                };
            }
        }
        if (stream.peerClosed()) {
            if (ts.slot) |s| s.cancel();
            client_gone = true;
            break;
        }
        switch (try sink.onToken(token_id, tail_flush, &tok_lp)) {
            .cont => {},
            .stopped => {
                stopped = true;
                if (ts.slot) |s| s.stop_hit.store(true, .release);
            },
            .client_gone => {
                if (ts.slot) |s| s.cancel();
                client_gone = true;
                break;
            },
        }
    }

    if (stopped) ts.finalizeStopped(sch) else ts.finalize(sch);
    return finishResult(ts, client_gone, stopped, null, .empty);
}

pub const Submitted = struct {
    slot: *scheduler_mod.Slot,
    ts: StreamingTokenStream,

    pub fn deinit(self: *Submitted, allocator: std.mem.Allocator, sch: *scheduler_mod.Scheduler) void {
        const replaced = self.ts.headReplaced();
        self.ts.deinit(allocator);
        if (!replaced) sch.complete(self.slot);
    }
};

/// Submit a streaming slot with `.may_continue` enabled when a `ThoughtResume` is present and server continuation is on,
/// and arm the token stream's thought continuation handle.
pub fn submitStreamSlot(
    sch: *scheduler_mod.Scheduler,
    tok: *const Tokenizer,
    params_in: scheduler_mod.SubmitParams,
    stream_mode: request_admission.StreamMode,
    eos_token_ids: []const u32,
    thought: ?*const generation_stream.ThoughtResume,
) !Submitted {
    var params = params_in;
    params.may_continue = thought != null and server_state.continueAfterThought();
    const slot = try sch.submit(params);
    var ts = StreamingTokenStream.initFromSlot(slot, stream_mode, eos_token_ids);
    ts.armThought(sch, tok, thought, params);
    return .{ .slot = slot, .ts = ts };
}

pub const PumpConfig = struct {
    request_id: u64,
    tok: *const Tokenizer,
    sch: *scheduler_mod.Scheduler,
    keepalive_style: generation_stream.KeepaliveStyle = .sse_comment,
    capture_token_ids: bool = false,
};

pub const PumpResult = struct {
    client_gone: bool = false,
    stopped: bool = false,
    stop_matched: ?[]const u8 = null,
    generated_ids: std.ArrayList(u32) = .empty,
    finish_reason: []const u8,
    finish_details: ?[]const u8,
    prompt_tokens: u32,
    cached_tokens: u32,
    completion_tokens: u32,
    prefill_ns: u64,
    decode_ns: u64,
    base_result: generate_mod.GenerationResult,

    pub fn deinit(self: *PumpResult, allocator: std.mem.Allocator) void {
        self.generated_ids.deinit(allocator);
    }

    /// Build a `GenerationResult` from this completed pump result (derived via `StreamingTokenStream.result`).
    pub fn toGenerationResult(
        self: *const PumpResult,
        text: []u8,
        token_ids: []u32,
        constraint_payload_byte: ?usize,
    ) generate_mod.GenerationResult {
        var r = self.base_result;
        r.text = text;
        r.token_ids = token_ids;
        r.constraint_payload_byte = constraint_payload_byte;
        return r;
    }
};

pub fn finishResult(
    ts: *const StreamingTokenStream,
    client_gone: bool,
    stopped: bool,
    stop_matched: ?[]const u8,
    generated_ids: std.ArrayList(u32),
) PumpResult {
    const finish_reason: []const u8 = if (client_gone) "client_disconnect" else if (stopped) "stop" else ts.finish_reason;
    return .{
        .client_gone = client_gone,
        .stopped = stopped,
        .stop_matched = stop_matched,
        .generated_ids = generated_ids,
        .finish_reason = finish_reason,
        .finish_details = ts.finish_details,
        .prompt_tokens = ts.prompt_tokens,
        .cached_tokens = ts.cached_tokens,
        .completion_tokens = ts.completion_tokens,
        .prefill_ns = ts.prefill_ns,
        .decode_ns = ts.decode_ns,
        .base_result = ts.result(&.{}, &.{}, finish_reason, null, stop_matched),
    };
}

/// Handle one `.idle` wake from `ts.nextOrIdle`: peer-close check, optional prefill progress, and keepalive.
/// Returns `true` when the client disconnected and the caller must stop pumping.
pub fn handleIdle(
    stream: *Conn,
    ts: *StreamingTokenStream,
    cfg: PumpConfig,
    comptime has_idle_progress: bool,
    progress_final: bool,
    sink: anytype,
) !bool {
    if (stream.peerClosed()) {
        generation_stream.logClientCancel("client disconnected while waiting for tokens", cfg.request_id);
        if (ts.slot) |s| s.cancel();
        return true;
    }
    if (has_idle_progress and !progress_final and ts.delivered == 0) {
        if (ts.slot) |s| {
            const sent = sink.onIdleProgress(s) catch |err| {
                if (@as(anyerror, err) == error.OutOfMemory) return error.OutOfMemory;
                generation_stream.logClientCancel("progress write failed (client disconnected)", cfg.request_id);
                s.cancel();
                return true;
            };
            if (sent) return false;
        }
    }
    const queued = if (ts.slot) |s| slot_admission.queueWait(cfg.sch, s) else null;
    generation_stream.sendStreamIdleFor(stream, queued, cfg.keepalive_style) catch {
        generation_stream.logClientCancel("keepalive write failed (client disconnected)", cfg.request_id);
        if (ts.slot) |s| s.cancel();
        return true;
    };
    return false;
}

const testing = std.testing;
const model_mod = @import("model.zig");
const chat_mod = @import("text_chat.zig").chat;

test "submitStreamSlot sets may_continue only when thought and continueAfterThought are active" {
    const a = testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    var tok = try tokenizer_mod.byteTokenizerForTests(a, arena_state.allocator(), &.{"<|im_end|>"});
    defer tokenizer_mod.deinitTestTokenizer(&tok);

    var cfg = model_mod.ModelConfig{ .num_hidden_layers = 0 };
    var chat_cfg = chat_mod.ChatConfig{ .chat_template = "", .bos_token = null, .eos_token = "<|im_end|>", .add_bos_token = false, .allocator = a };
    var lm: model_registry_mod.LoadedModel = undefined;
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

    const prompt = [_]u32{'a'};
    const eos = [_]u32{tok.specialTokenId("<|im_end|>").?};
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

    const saved_cont = server_state.continueAfterThought();
    defer server_state.setContinueAfterThought(saved_cont);

    const base_params: scheduler_mod.SubmitParams = .{
        .model = &lm,
        .prompt_ids = &prompt,
        .sampling = .{},
        .eos_token_ids = &eos,
        .max_tokens = 8,
    };

    server_state.setContinueAfterThought(true);
    {
        var sub = try submitStreamSlot(&sch, &tok, base_params, .regular, &eos, &thought);
        defer sub.deinit(a, &sch);
        try testing.expect(sub.slot.may_continue);
        try testing.expect(sub.ts.thought != null);
    }
    {
        var sub = try submitStreamSlot(&sch, &tok, base_params, .regular, &eos, null);
        defer sub.deinit(a, &sch);
        try testing.expect(!sub.slot.may_continue);
        try testing.expect(sub.ts.thought == null);
    }
    server_state.setContinueAfterThought(false);
    {
        var sub = try submitStreamSlot(&sch, &tok, base_params, .regular, &eos, &thought);
        defer sub.deinit(a, &sch);
        try testing.expect(!sub.slot.may_continue);
    }
}

test "sendStreamIdleFor dispatches sse_comment and anthropic_ping styles cleanly" {
    const wait = slot_admission.QueueWait{ .ahead = 1, .running_prompt = 100, .running_generated = 50, .running_max = 1000, .tps = 0 };

    for ([_]generation_stream.KeepaliveStyle{ .sse_comment, .anthropic_ping, .none }) |style| {
        var sv: [2]std.posix.fd_t = undefined;
        try testing.expect(std.c.socketpair(1, 1, 0, &sv) == 0);
        defer _ = std.c.close(sv[1]);
        var conn: Conn = undefined;
        Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, testing.io);
        try generation_stream.sendStreamIdleFor(&conn, wait, style);
        try generation_stream.sendStreamIdleFor(&conn, null, style);
        _ = std.c.close(sv[0]);
        var buf: [2048]u8 = undefined;
        var len: usize = 0;
        while (len < buf.len) {
            const n = std.c.read(sv[1], buf[len..].ptr, buf.len - len);
            if (n <= 0) break;
            len += @intCast(n);
        }
        const raw = buf[0..len];
        switch (style) {
            .sse_comment => try testing.expectEqualStrings(": queued behind 1 request(s); running 50 of 1000 tokens\n\n: keepalive\n\n", raw),
            .anthropic_ping => {
                const ping = "event: ping\ndata: {\"type\":\"ping\"}\n\n";
                try testing.expectEqualStrings(": queued behind 1 request(s); running 50 of 1000 tokens\n\n" ++ ping ++ ping, raw);
            },
            .none => try testing.expectEqualStrings("", raw),
        }
    }
}

test "M-17: 33 simultaneous streaming thought-ending requests at max_concurrent=1 never deadlock" {
    const a = testing.allocator;
    const reply_mod = @import("text_chat.zig").reply;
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

    var cfg = model_mod.ModelConfig{ .num_hidden_layers = 0 };
    var lm: model_registry_mod.LoadedModel = undefined;
    lm.id = "";
    lm.path = "";
    lm.config = &cfg;
    lm.handle = null;
    lm.drafter_block_size = 0;
    lm.mtp = null;
    lm.mtp_depth = 0;
    lm.prefix_cache = null;
    lm.tokenize_cache = null;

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

    const Shared = struct {
        sch: *scheduler_mod.Scheduler,
        lm: *model_registry_mod.LoadedModel,
        tok: *const Tokenizer,
        prompt: []const u32,
        eos: []const u32,
        thought: *const generation_stream.ThoughtResume,
        think_open_id: u32,
        think_close_id: u32,
        eos_id: u32,
        done_count: std.atomic.Value(usize) = .init(0),
        deadlocked: std.atomic.Value(bool) = .init(false),
        errors: [n_reqs]?anyerror = @splat(null),
        ok: [n_reqs]bool = @splat(false),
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
            const start_ms = io_util.nowMsMonotonic(io);
            s.queue_mu.lockUncancelable(io);
            while (s.pending.items.len < n_reqs and io_util.nowMsMonotonic(io) - start_ms < 2000) {
                s.queue_cond.waitTimeout(io, &s.queue_mu, .{ .duration = .{ .raw = .fromMilliseconds(10), .clock = .awake } }) catch {};
            }
            s.queue_mu.unlock(io);
            while (self.shared.done_count.load(.acquire) < n_reqs) {
                if (io_util.nowMsMonotonic(io) - start_ms >= 2000) {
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
                    for ("42") |ch| sl.pushToken(ch);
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
            var sub = submitStreamSlot(self.shared.sch, self.shared.tok, .{
                .model = self.shared.lm,
                .prompt_ids = self.shared.prompt,
                .full_prompt = self.shared.prompt,
                .sampling = .{},
                .eos_token_ids = self.shared.eos,
                .max_tokens = 64,
            }, .regular, self.shared.eos, self.shared.thought) catch |err| {
                self.shared.errors[self.idx] = err;
                return;
            };
            defer sub.deinit(testing.allocator, self.shared.sch);
            var got = std.ArrayList(u32).empty;
            defer got.deinit(testing.allocator);
            while (true) {
                const ev = sub.ts.nextOrIdle(testing.allocator, 1000) catch |err| {
                    self.shared.errors[self.idx] = err;
                    return;
                };
                switch (ev) {
                    .token => |tok_id| got.append(testing.allocator, tok_id) catch |err| {
                        self.shared.errors[self.idx] = err;
                        return;
                    },
                    .done => break,
                    .idle => {},
                }
            }
            sub.ts.finalize(self.shared.sch);
            const details_ok = if (sub.ts.finish_details) |d| std.mem.eql(u8, d, reply_mod.thought_continued) else false;
            self.shared.ok[self.idx] = details_ok and sub.ts.headReplaced() and got.items.len == 7 and sub.ts.completion_tokens == 7;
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

    try testing.expect(!shared.deadlocked.load(.acquire));
    for (0..n_reqs) |i| {
        try testing.expectEqual(@as(?anyerror, null), shared.errors[i]);
        try testing.expect(shared.ok[i]);
    }
    try testing.expectEqual(@as(u32, 0), sch.in_flight);
}
