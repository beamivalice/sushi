//! ReplyStream-driven streaming pump split out of `stream_pump.zig` for `server_api.o`
//! (`chat_completions`, `anthropic`, `gemini_api`, `responses_api`), keeping `host_http.o`
//! (`completions`, `engine_dylib`) decoupled from `ReplyStream` / `tool_progress` pumping.
const std = @import("std");
const decode_constraints = @import("text_chat.zig").decode_constraints;
const reply_tags = @import("text_chat.zig").reply_tags;
const stop_seq_mod = @import("text_chat.zig").stop_sequences;
const reply_stream = @import("text_chat.zig").reply_stream;
const ReplyStream = reply_stream.ReplyStream;
const tool_progress = @import("text_chat.zig").tool_progress;
const tool_syntax = @import("text_chat.zig").tool_syntax;
const chat_mod = @import("text_chat.zig").chat;
const server_state = @import("server_state.zig");
const http_conn = @import("http_conn.zig");
const Conn = http_conn.Conn;
const request_arm = @import("request_arm.zig");
const generation_stream = @import("generation_stream.zig");
const StreamingTokenStream = generation_stream.StreamingTokenStream;
const stream_pump = @import("stream_pump.zig");

pub const StreamJobParams = stream_pump.StreamJobParams;
pub const PumpConfig = stream_pump.PumpConfig;
pub const PumpResult = stream_pump.PumpResult;

/// Shared prompt/reply decoding context computed once per generative turn.
pub const SurfaceReplyContext = struct {
    opens_think: bool,
    reading: reply_tags.Reading,
    constrained_proto: bool,
    dialect: ?tool_syntax.Dialect,

    pub fn fromJob(allocator: std.mem.Allocator, job: StreamJobParams) !SurfaceReplyContext {
        return .{
            .opens_think = request_arm.promptOpensThink(allocator, job.tok, job.prompt_ids),
            .reading = generation_stream.replyReading(job.tok, job.sampling),
            .constrained_proto = decode_constraints.payloadRouted(job.sampling.constraint),
            .dialect = if (job.has_tools) (if (job.lm.chat_config) |cc| try chat_mod.callDialect(allocator, cc) else null) else null,
        };
    }
};

/// Surface-specific streaming behavior layered over `StreamJobParams`.
pub const SurfaceStreamConfig = struct {
    keepalive_style: generation_stream.KeepaliveStyle = .sse_comment,
    capture_token_ids: bool = false,
    capture_raw_text: bool = false,
    capture_delivered_reasoning: bool = false,
    live_tool_gate: bool = true,
    tool_progress_policy: tool_progress.Policy = .{},
    /// Optional label in drafter/MTP streaming boot logs (e.g. `"streaming"`, `"streaming responses"`); null suppresses.
    log_spec_label: ?[]const u8 = "streaming",
    /// Optional precomputed reply context (e.g. `/v1/responses` computes it before streaming).
    reply_ctx: ?SurfaceReplyContext = null,
};

/// Unified end-to-end streaming pipeline for ReplyStream-driven surfaces (`chat_completions`,
/// `anthropic`, `gemini_api`, `responses_api`): submits the slot, opens SSE headers via optional
/// `sink.onOpen()`, initializes `rs_out`, and drives `reply_pump.run`.
pub fn runSurfaceStream(
    allocator: std.mem.Allocator,
    stream: *Conn,
    job: StreamJobParams,
    cfg: SurfaceStreamConfig,
    rs_out: *?ReplyStream,
    sink: anytype,
) !PumpResult {
    const SinkT = @TypeOf(sink.*);
    const sch = server_state.shared().global_scheduler.?;
    var submitted = try stream_pump.submitSurfaceSlot(stream, job, cfg.log_spec_label);
    defer submitted.deinit(allocator, sch);

    if (comptime @hasDecl(SinkT, "onOpen")) {
        try sink.onOpen();
    }

    const rctx = cfg.reply_ctx orelse try SurfaceReplyContext.fromJob(allocator, job);
    rs_out.* = try ReplyStream.init(allocator, .{
        .reading = rctx.reading,
        .prompt_opened_think = rctx.opens_think,
        .enable_thinking = job.enable_thinking,
        .surface_budget = job.reasoning_budget,
        .constrained_proto = if (rctx.constrained_proto) job.sampling.constraint.?.proto.? else null,
        .has_tools = job.has_tools,
        .live_tool_gate = cfg.live_tool_gate,
        .tools_json = job.tools_json,
        .allow_parallel_tools = job.allow_parallel_tools,
        .dialect = rctx.dialect,
        .tool_progress_policy = cfg.tool_progress_policy,
        .stop_sequences = job.stop_sequences,
        .capture_raw_text = cfg.capture_raw_text,
        .capture_delivered_reasoning = cfg.capture_delivered_reasoning,
    });

    return run(allocator, stream, &submitted.ts, &rs_out.*.?, .{
        .request_id = job.request_id,
        .tok = job.tok,
        .sch = sch,
        .keepalive_style = cfg.keepalive_style,
        .capture_token_ids = cfg.capture_token_ids,
    }, sink);
}

/// Emit `evs` to `sink`, classifying non-OOM write failures as a client disconnect while propagating `error.OutOfMemory`.
/// Returns `true` when the client disconnected so `run` stops pumping and reports `client_disconnect`.
fn emitOrDisconnect(
    sink: anytype,
    evs: []const reply_stream.Event,
    ts: *StreamingTokenStream,
    request_id: u64,
    label: []const u8,
) error{OutOfMemory}!bool {
    sink.emitEvents(evs) catch |err| {
        if (@as(anyerror, err) == error.OutOfMemory) return error.OutOfMemory;
        generation_stream.logClientCancel(label, request_id);
        if (ts.slot) |s| s.cancel();
        return true;
    };
    return false;
}

/// Run the shared streaming pump loop over `ts` and `rs`, forwarding surface events to `sink`, flushing `drainTail`
/// before `finalize*`, and never caching `ts.slot` across `nextOrIdle` (`resumeThought` may replace it in place).
pub fn run(
    allocator: std.mem.Allocator,
    stream: *Conn,
    ts: *StreamingTokenStream,
    rs: *ReplyStream,
    cfg: PumpConfig,
    sink: anytype,
) !PumpResult {
    const SinkT = @TypeOf(sink.*);
    const has_idle_progress = comptime @hasDecl(SinkT, "onIdleProgress");
    const has_token_progress = comptime @hasDecl(SinkT, "onTokenProgress");

    var stop_gate = stop_seq_mod.Gate{ .stops = rs.cfg().stop_sequences };
    defer stop_gate.deinit(allocator);
    var reply_dec: reply_tags.ReplyDecoder = .{ .reading = rs.cfg().reading };
    var raw_buf: std.ArrayList(u8) = .empty;
    defer raw_buf.deinit(allocator);
    var tok_buf: std.ArrayList(u8) = .empty;
    defer tok_buf.deinit(allocator);
    var stopped = false;
    var tail_flush = false;
    var reply_over = false;
    var client_gone = false;
    var progress_final = false;
    var generated_ids = std.ArrayList(u32).empty;
    errdefer generated_ids.deinit(allocator);

    while (true) {
        const arms_wait = rs.armsWait();
        if (reply_over or (stopped and !arms_wait)) break;
        if (stopped) reply_over = true;
        const token_id: u32 = if (reply_over) 0 else switch (try ts.nextOrIdle(allocator, Conn.STREAM_KEEPALIVE_MS)) {
            .token => |t| got: {
                if (cfg.capture_token_ids) try generated_ids.append(allocator, t);
                break :got t;
            },
            .done => if (stop_gate.hasHeld() or reply_dec.hasHeld()) flush: {
                tail_flush = true;
                break :flush 0;
            } else if (arms_wait) flush: {
                reply_over = true;
                break :flush 0;
            } else break,
            .idle => {
                if (try stream_pump.handleIdle(stream, ts, cfg, has_idle_progress, progress_final, sink)) {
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
                    generation_stream.logClientCancel("progress write failed (client disconnected)", cfg.request_id);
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
        const token_text: []const u8 = if (reply_over)
            ""
        else if (tail_flush)
            try stop_gate.finishWithInto(allocator, reply_dec.flush(), &tok_buf)
        else blk: {
            const raw_decoded = try reply_dec.decodeInto(allocator, cfg.tok, token_id, &raw_buf);
            const span = if (ts.slot) |s| s.constraintPayloadStart() else null;
            rs.noteToken(raw_decoded.len, span);
            break :blk try stop_gate.pushInto(allocator, raw_decoded, &tok_buf);
        };

        stopped = stop_gate.matched != null;
        if (stopped) {
            if (ts.slot) |s| s.stop_hit.store(true, .release);
        }
        if (token_text.len == 0 and !reply_over) continue;

        const evs = try rs.pushChunk(allocator, cfg.tok, token_text, reply_over);
        if (evs.len > 0 and try emitOrDisconnect(sink, evs, ts, cfg.request_id, "stream write failed (client disconnected)")) {
            client_gone = true;
            break;
        }

        if (cfg.keepalive_style != .none and stream.ws_mode == null and rs.gatedStream() and stream.keepaliveDue()) {
            const beat_evs = try rs.onKeepalive(allocator, stream.io, cfg.tok);
            if (beat_evs.len > 0) {
                if (try emitOrDisconnect(sink, beat_evs, ts, cfg.request_id, "keepalive write failed (client disconnected)")) {
                    client_gone = true;
                    break;
                }
                continue;
            }
        }
        generation_stream.beatStreamKeepalive(stream, cfg.keepalive_style) catch {
            generation_stream.logClientCancel("keepalive write failed (client disconnected)", cfg.request_id);
            if (ts.slot) |s| s.cancel();
            client_gone = true;
            break;
        };
    }

    if (!client_gone) {
        const tail_evs = try rs.drainTail(allocator, cfg.tok);
        if (tail_evs.len > 0 and try emitOrDisconnect(sink, tail_evs, ts, cfg.request_id, "tail write failed (client disconnected)")) {
            client_gone = true;
        }
    }

    if (stopped) ts.finalizeStopped(cfg.sch) else ts.finalize(cfg.sch);
    return stream_pump.finishResult(ts, client_gone, stopped, stop_gate.matched, generated_ids);
}

const testing = std.testing;
const model_mod = @import("model.zig");
const tokenizer_mod = @import("text_chat.zig").tokenizer;
const scheduler_mod = @import("scheduler/state.zig");
const model_registry_mod = @import("model_registry.zig");
const generate_mod = @import("generate.zig");
const expectError = @import("test_expect.zig").expectError;
const submitStreamSlot = stream_pump.submitStreamSlot;

test "StreamPump.run handles null ts.slot, stop sequence truncation, and client disconnect cancellation" {
    const a = testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    var tok = try tokenizer_mod.byteTokenizerForTests(a, arena_state.allocator(), &.{"<|im_end|>"});
    defer tokenizer_mod.deinitTestTokenizer(&tok);
    const eos = [_]u32{tok.specialTokenId("<|im_end|>").?};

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

    var sch = scheduler_mod.submitTestScheduler(a, 4);
    defer {
        sch.deinitCleanupQueueForTest();
        sch.pending.deinit(a);
        sch.prefilling.deinit(a);
        sch.decoding.deinit(a);
    }

    const Sink = struct {
        a: std.mem.Allocator,
        content: std.ArrayList(u8) = .empty,
        reasoning: std.ArrayList(u8) = .empty,
        fn emitEvents(self: *@This(), evs: []const reply_stream.Event) !void {
            for (evs) |ev| switch (ev) {
                .reasoning_delta => |d| try self.reasoning.appendSlice(self.a, d),
                .content_delta => |d| try self.content.appendSlice(self.a, d),
                else => {},
            };
        }
    };

    // Case 1: ts.slot == null driven from pending_buf.
    {
        var sv: [2]std.posix.fd_t = undefined;
        try testing.expect(std.c.socketpair(1, 1, 0, &sv) == 0);
        defer {
            _ = std.c.close(sv[0]);
            _ = std.c.close(sv[1]);
        }
        var conn: Conn = undefined;
        Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, testing.io);
        var ts = StreamingTokenStream{ .mode = .regular, .eos_token_ids = &.{} };
        defer ts.deinit(a);
        try ts.pending_buf.appendSlice(a, &.{ 'h', 'i', '!' });
        var rs = try ReplyStream.init(a, .{ .reading = .text, .prompt_opened_think = false });
        defer rs.deinit(a);
        var sink = Sink{ .a = a };
        defer sink.content.deinit(a);
        defer sink.reasoning.deinit(a);
        var pr = try run(a, &conn, &ts, &rs, .{ .request_id = 1, .tok = &tok, .sch = &sch }, &sink);
        defer pr.deinit(a);
        try testing.expect(!pr.client_gone);
        try testing.expect(!pr.stopped);
        try testing.expectEqualStrings("hi!", sink.content.items);
    }

    // Case 2: stop sequence fires, marks slot.stop_hit, and sets completion_tokens = delivered.
    {
        var sv: [2]std.posix.fd_t = undefined;
        try testing.expect(std.c.socketpair(1, 1, 0, &sv) == 0);
        defer {
            _ = std.c.close(sv[0]);
            _ = std.c.close(sv[1]);
        }
        var conn: Conn = undefined;
        Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, testing.io);
        const prompt = [_]u32{'a'};
        var sub = try submitStreamSlot(&sch, &tok, .{ .model = &lm, .prompt_ids = &prompt, .sampling = .{}, .eos_token_ids = &eos, .max_tokens = 16 }, .regular, &eos, null);
        defer sub.deinit(a, &sch);
        sub.slot.completion_tokens = 99;
        for ("alphaSTOPbeta") |ch| sub.slot.pushToken(ch);
        sub.slot.markFinished("stop");

        var rs = try ReplyStream.init(a, .{ .reading = .text, .prompt_opened_think = false, .stop_sequences = &.{"STOP"} });
        defer rs.deinit(a);
        var sink = Sink{ .a = a };
        defer sink.content.deinit(a);
        defer sink.reasoning.deinit(a);
        var pr = try run(a, &conn, &sub.ts, &rs, .{ .request_id = 2, .tok = &tok, .sch = &sch }, &sink);
        defer pr.deinit(a);
        try testing.expect(pr.stopped);
        try testing.expectEqualStrings("STOP", pr.stop_matched.?);
        try testing.expect(sub.slot.stop_hit.load(.acquire));
        try testing.expectEqualStrings("alpha", sink.content.items);
        try testing.expectEqualStrings("stop", pr.finish_reason);
        try testing.expectEqual(sub.ts.delivered, pr.completion_tokens);
    }

    // Case 3: peer disconnect cancels slot and avoids drainTail.
    {
        var sv: [2]std.posix.fd_t = undefined;
        try testing.expect(std.c.socketpair(1, 1, 0, &sv) == 0);
        defer _ = std.c.close(sv[0]);
        var conn: Conn = undefined;
        Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, testing.io);
        _ = std.c.close(sv[1]); // Peer closes after Conn init.
        const prompt = [_]u32{'a'};
        var sub = try submitStreamSlot(&sch, &tok, .{ .model = &lm, .prompt_ids = &prompt, .sampling = .{}, .eos_token_ids = &eos, .max_tokens = 16 }, .regular, &eos, null);
        defer sub.deinit(a, &sch);
        sub.slot.pushToken('x');
        sub.slot.markFinished("stop");

        var rs = try ReplyStream.init(a, .{ .reading = .text, .prompt_opened_think = false });
        defer rs.deinit(a);
        var sink = Sink{ .a = a };
        defer sink.content.deinit(a);
        defer sink.reasoning.deinit(a);
        var pr = try run(a, &conn, &sub.ts, &rs, .{ .request_id = 3, .tok = &tok, .sch = &sch }, &sink);
        defer pr.deinit(a);
        try testing.expect(pr.client_gone);
        try testing.expect(sub.slot.cancelled.load(.acquire));
        try testing.expectEqualStrings("client_disconnect", pr.finish_reason);
    }
}

test "StreamPump.run dynamically follows ts.slot across thought continuation" {
    const a = testing.allocator;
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

    var sch = scheduler_mod.submitTestScheduler(a, 4);
    defer {
        sch.deinitCleanupQueueForTest();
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

    var sv: [2]std.posix.fd_t = undefined;
    try testing.expect(std.c.socketpair(1, 1, 0, &sv) == 0);
    defer {
        _ = std.c.close(sv[0]);
        _ = std.c.close(sv[1]);
    }
    var conn: Conn = undefined;
    Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, testing.io);

    var sub = try submitStreamSlot(&sch, &tok, .{
        .model = &lm,
        .prompt_ids = head_prompt,
        .full_prompt = head_prompt,
        .sampling = .{},
        .eos_token_ids = &eos,
        .max_tokens = 64,
    }, .regular, &eos, &thought);
    defer sub.deinit(a, &sch);
    const first_slot = sub.slot;
    var gen: generate_mod.Generator = undefined;
    gen.stop_token = eos_id;
    first_slot.legacy_gen = gen;
    defer first_slot.legacy_gen = null;
    for ([_]u32{ think_open_id, 'h', 'm', 'm', think_close_id }) |t| first_slot.pushToken(t);
    first_slot.completion_tokens = 5;
    first_slot.markFinished("stop");

    const Driver = struct {
        sch: *scheduler_mod.Scheduler,
        first: *scheduler_mod.Slot,
        abort: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
        fn run(self: *@This()) void {
            self.sch.queue_mu.lockUncancelable(self.sch.io);
            var second: ?*scheduler_mod.Slot = null;
            while (second == null) {
                if (self.abort.load(.acquire)) {
                    self.sch.queue_mu.unlock(self.sch.io);
                    return;
                }
                for (self.sch.pending.items) |s| if (s != self.first) {
                    second = s;
                    break;
                };
                if (second == null) self.sch.queue_cond.waitUncancelable(self.sch.io, &self.sch.queue_mu);
            }
            self.sch.queue_mu.unlock(self.sch.io);
            for ("42") |ch| second.?.pushToken(ch);
            second.?.completion_tokens = 2;
            second.?.markFinished("stop");
        }
        fn shutdown(self: *@This()) void {
            self.abort.store(true, .release);
            self.sch.queue_mu.lockUncancelable(self.sch.io);
            self.sch.queue_cond.broadcast(self.sch.io);
            self.sch.queue_mu.unlock(self.sch.io);
        }
    };
    var driver = Driver{ .sch = &sch, .first = first_slot };
    const th = try std.Thread.spawn(.{}, Driver.run, .{&driver});

    const Sink = struct {
        a: std.mem.Allocator,
        content: std.ArrayList(u8) = .empty,
        reasoning: std.ArrayList(u8) = .empty,
        fn emitEvents(self: *@This(), evs: []const reply_stream.Event) !void {
            for (evs) |ev| switch (ev) {
                .reasoning_delta => |d| try self.reasoning.appendSlice(self.a, d),
                .content_delta => |d| try self.content.appendSlice(self.a, d),
                else => {},
            };
        }
    };
    var sink = Sink{ .a = a };
    defer sink.content.deinit(a);
    defer sink.reasoning.deinit(a);

    var rs = try ReplyStream.init(a, .{ .reading = .text, .prompt_opened_think = false });
    defer rs.deinit(a);
    var pr = run(a, &conn, &sub.ts, &rs, .{ .request_id = 4, .tok = &tok, .sch = &sch }, &sink) catch |err| {
        driver.shutdown();
        th.join();
        return err;
    };
    driver.shutdown();
    th.join();
    defer pr.deinit(a);

    try testing.expect(sub.ts.slot != null and sub.ts.slot.? != first_slot);
    try testing.expectEqualStrings("hmm", sink.reasoning.items);
    try testing.expectEqualStrings("42", sink.content.items);
}

test "H1-01: mid-stream and tail emitEvents write failures classify as client_disconnect while OutOfMemory propagates" {
    const a = testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    var tok = try tokenizer_mod.byteTokenizerForTests(a, arena_state.allocator(), &.{"<|im_end|>"});
    defer tokenizer_mod.deinitTestTokenizer(&tok);
    const eos = [_]u32{tok.specialTokenId("<|im_end|>").?};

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

    var sch = scheduler_mod.submitTestScheduler(a, 4);
    defer {
        sch.deinitCleanupQueueForTest();
        sch.pending.deinit(a);
        sch.prefilling.deinit(a);
        sch.decoding.deinit(a);
    }

    const FailingSink = struct {
        fail_on_call: usize,
        fail_err: anyerror,
        calls: usize = 0,
        fn emitEvents(self: *@This(), _: []const reply_stream.Event) anyerror!void {
            self.calls += 1;
            if (self.calls == self.fail_on_call) return self.fail_err;
        }
    };

    // Case 1: mid-stream emitEvents WriteFailed -> client_gone=true, slot cancelled, finish_reason="client_disconnect".
    {
        var sv: [2]std.posix.fd_t = undefined;
        try testing.expect(std.c.socketpair(1, 1, 0, &sv) == 0);
        defer {
            _ = std.c.close(sv[0]);
            _ = std.c.close(sv[1]);
        }
        var conn: Conn = undefined;
        Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, testing.io);
        const prompt = [_]u32{'a'};
        var sub = try submitStreamSlot(&sch, &tok, .{ .model = &lm, .prompt_ids = &prompt, .sampling = .{}, .eos_token_ids = &eos, .max_tokens = 16 }, .regular, &eos, null);
        defer sub.deinit(a, &sch);
        for ("abcd") |ch| sub.slot.pushToken(ch);
        sub.slot.markFinished("stop");

        var rs = try ReplyStream.init(a, .{ .reading = .text, .prompt_opened_think = false });
        defer rs.deinit(a);
        var sink = FailingSink{ .fail_on_call = 2, .fail_err = error.WriteFailed };
        var pr = try run(a, &conn, &sub.ts, &rs, .{ .request_id = 101, .tok = &tok, .sch = &sch }, &sink);
        defer pr.deinit(a);
        try testing.expect(pr.client_gone);
        try testing.expect(sub.slot.cancelled.load(.acquire));
        try testing.expectEqualStrings("client_disconnect", pr.finish_reason);
        try testing.expectEqual(@as(usize, 2), sink.calls);
    }

    // Case 2: drainTail emitEvents WriteFailed -> client_gone=true, finish_reason="client_disconnect".
    {
        var sv: [2]std.posix.fd_t = undefined;
        try testing.expect(std.c.socketpair(1, 1, 0, &sv) == 0);
        defer {
            _ = std.c.close(sv[0]);
            _ = std.c.close(sv[1]);
        }
        var conn: Conn = undefined;
        Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, testing.io);
        const prompt = [_]u32{'a'};
        var sub = try submitStreamSlot(&sch, &tok, .{ .model = &lm, .prompt_ids = &prompt, .sampling = .{}, .eos_token_ids = &eos, .max_tokens = 16 }, .regular, &eos, null);
        defer sub.deinit(a, &sch);
        // Partial "<thin" is buffered by ReplyStream until drainTail flushes it at stream end.
        for ("<thin") |ch| sub.slot.pushToken(ch);
        sub.slot.markFinished("stop");

        var rs = try ReplyStream.init(a, .{ .reading = .text, .prompt_opened_think = false });
        defer rs.deinit(a);
        var sink = FailingSink{ .fail_on_call = 1, .fail_err = error.WriteFailed };
        var pr = try run(a, &conn, &sub.ts, &rs, .{ .request_id = 102, .tok = &tok, .sch = &sch }, &sink);
        defer pr.deinit(a);
        try testing.expect(pr.client_gone);
        try testing.expectEqualStrings("client_disconnect", pr.finish_reason);
        try testing.expectEqual(@as(usize, 1), sink.calls);
    }

    // Case 3: emitEvents OutOfMemory must propagate, never be masked as client_disconnect.
    {
        var sv: [2]std.posix.fd_t = undefined;
        try testing.expect(std.c.socketpair(1, 1, 0, &sv) == 0);
        defer {
            _ = std.c.close(sv[0]);
            _ = std.c.close(sv[1]);
        }
        var conn: Conn = undefined;
        Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, testing.io);
        const prompt = [_]u32{'a'};
        var sub = try submitStreamSlot(&sch, &tok, .{ .model = &lm, .prompt_ids = &prompt, .sampling = .{}, .eos_token_ids = &eos, .max_tokens = 16 }, .regular, &eos, null);
        defer sub.deinit(a, &sch);
        sub.slot.pushToken('z');
        sub.slot.markFinished("stop");

        var rs = try ReplyStream.init(a, .{ .reading = .text, .prompt_opened_think = false });
        defer rs.deinit(a);
        var sink = FailingSink{ .fail_on_call = 1, .fail_err = error.OutOfMemory };
        try expectError(error.OutOfMemory, run(a, &conn, &sub.ts, &rs, .{ .request_id = 103, .tok = &tok, .sch = &sch }, &sink));
        try testing.expect(!sub.slot.cancelled.load(.acquire));
    }
}

test "StreamPump.run: O(1) steady-state allocations over 1,000 streamed tokens with and without stop sequences" {
    const CountingAllocator = struct {
        child: std.mem.Allocator,
        alloc_count: usize = 0,
        remap_count: usize = 0,

        fn allocator(self: *@This()) std.mem.Allocator {
            return .{
                .ptr = self,
                .vtable = &.{
                    .alloc = allocFn,
                    .resize = resizeFn,
                    .remap = remapFn,
                    .free = freeFn,
                },
            };
        }

        fn allocFn(ctx: *anyopaque, len: usize, alignment: std.mem.Alignment, ret_addr: usize) ?[*]u8 {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.alloc_count += 1;
            return self.child.rawAlloc(len, alignment, ret_addr);
        }

        fn resizeFn(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) bool {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            return self.child.rawResize(memory, alignment, new_len, ret_addr);
        }

        fn remapFn(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) ?[*]u8 {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.remap_count += 1;
            return self.child.rawRemap(memory, alignment, new_len, ret_addr);
        }

        fn freeFn(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, ret_addr: usize) void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.child.rawFree(memory, alignment, ret_addr);
        }
    };

    const a = testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    var tok = try tokenizer_mod.byteTokenizerForTests(a, arena_state.allocator(), &.{ "<|im_end|>", "<think>", "</think>" });
    defer tokenizer_mod.deinitTestTokenizer(&tok);
    const open_id = tok.specialTokenId("<think>").?;
    const close_id = tok.specialTokenId("</think>").?;

    var sch = scheduler_mod.submitTestScheduler(a, 4);
    defer {
        sch.deinitCleanupQueueForTest();
        sch.pending.deinit(a);
        sch.prefilling.deinit(a);
        sch.decoding.deinit(a);
    }

    const CountingSink = struct {
        content_bytes: usize = 0,
        reasoning_bytes: usize = 0,
        fn emitEvents(self: *@This(), evs: []const reply_stream.Event) !void {
            for (evs) |ev| switch (ev) {
                .reasoning_delta => |d| self.reasoning_bytes += d.len,
                .content_delta => |d| self.content_bytes += d.len,
                else => {},
            };
        }
    };

    // Exercise 1,000 tokens with think block, split 4-byte UTF-8, partial stop prefix "ST" + non-match "X",
    // and both empty and active stop sequences.
    const stop_sets = [_][]const []const u8{
        &.{},
        &.{ "STOP", "\n\nUser:" },
    };
    const body = [_]u32{ 'a', 'b', 'c', 0xF0, 0x9F, 0x8E, 0x89, 'S', 'T', 'X' };

    for (stop_sets) |stops| {
        var sv: [2]std.posix.fd_t = undefined;
        try testing.expect(std.c.socketpair(1, 1, 0, &sv) == 0);
        defer {
            _ = std.c.close(sv[0]);
            _ = std.c.close(sv[1]);
        }
        var conn: Conn = undefined;
        Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, testing.io);

        var ts = StreamingTokenStream{ .mode = .regular, .eos_token_ids = &.{} };
        defer ts.deinit(a);
        try ts.pending_buf.append(a, open_id);
        for ("plan") |ch| try ts.pending_buf.append(a, ch);
        try ts.pending_buf.append(a, close_id);
        for (0..1000) |i| try ts.pending_buf.append(a, body[i % body.len]);

        var counter = CountingAllocator{ .child = a };
        var rs = try ReplyStream.init(counter.allocator(), .{
            .reading = .token,
            .prompt_opened_think = false,
            .stop_sequences = stops,
        });
        defer rs.deinit(counter.allocator());

        var sink = CountingSink{};
        var pr = try run(counter.allocator(), &conn, &ts, &rs, .{ .request_id = 200, .tok = &tok, .sch = &sch }, &sink);
        defer pr.deinit(counter.allocator());

        try testing.expect(!pr.client_gone);
        try testing.expect(!pr.stopped);
        try testing.expectEqual(@as(usize, 4), sink.reasoning_bytes);
        try testing.expectEqual(@as(usize, 1000), sink.content_bytes);
        // Must be O(1) warmup allocations, far below O(N) per-token allocations.
        try testing.expect(counter.alloc_count + counter.remap_count < 32);
    }
}

test "StreamPump.run propagates OutOfMemory from onTokenProgress while classifying WriteFailed as client_disconnect" {
    const a = testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    var tok = try tokenizer_mod.byteTokenizerForTests(a, arena_state.allocator(), &.{"<|im_end|>"});
    defer tokenizer_mod.deinitTestTokenizer(&tok);
    const eos = [_]u32{tok.specialTokenId("<|im_end|>").?};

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

    var sch = scheduler_mod.submitTestScheduler(a, 4);
    defer {
        sch.deinitCleanupQueueForTest();
        sch.pending.deinit(a);
        sch.prefilling.deinit(a);
        sch.decoding.deinit(a);
    }

    const ProgressFailSink = struct {
        fail_err: anyerror,
        pub fn emitEvents(_: *@This(), _: []const reply_stream.Event) anyerror!void {}
        pub fn onTokenProgress(self: *@This(), _: *const scheduler_mod.Slot) anyerror!void {
            return self.fail_err;
        }
    };

    // OutOfMemory must propagate and must not cancel the slot as client_disconnect.
    {
        var sv: [2]std.posix.fd_t = undefined;
        try testing.expect(std.c.socketpair(1, 1, 0, &sv) == 0);
        defer {
            _ = std.c.close(sv[0]);
            _ = std.c.close(sv[1]);
        }
        var conn: Conn = undefined;
        Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, testing.io);
        const prompt = [_]u32{'a'};
        var sub = try submitStreamSlot(&sch, &tok, .{ .model = &lm, .prompt_ids = &prompt, .sampling = .{}, .eos_token_ids = &eos, .max_tokens = 8 }, .regular, &eos, null);
        defer sub.deinit(a, &sch);
        sub.slot.pushToken('x');
        sub.slot.markFinished("stop");

        var rs = try ReplyStream.init(a, .{ .reading = .text, .prompt_opened_think = false });
        defer rs.deinit(a);
        var sink = ProgressFailSink{ .fail_err = error.OutOfMemory };
        try expectError(error.OutOfMemory, run(a, &conn, &sub.ts, &rs, .{ .request_id = 301, .tok = &tok, .sch = &sch }, &sink));
        try testing.expect(!sub.slot.cancelled.load(.acquire));
    }

    // WriteFailed must cancel the slot and report client_disconnect.
    {
        var sv: [2]std.posix.fd_t = undefined;
        try testing.expect(std.c.socketpair(1, 1, 0, &sv) == 0);
        defer {
            _ = std.c.close(sv[0]);
            _ = std.c.close(sv[1]);
        }
        var conn: Conn = undefined;
        Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, testing.io);
        const prompt = [_]u32{'a'};
        var sub = try submitStreamSlot(&sch, &tok, .{ .model = &lm, .prompt_ids = &prompt, .sampling = .{}, .eos_token_ids = &eos, .max_tokens = 8 }, .regular, &eos, null);
        defer sub.deinit(a, &sch);
        sub.slot.pushToken('x');
        sub.slot.markFinished("stop");

        var rs = try ReplyStream.init(a, .{ .reading = .text, .prompt_opened_think = false });
        defer rs.deinit(a);
        var sink = ProgressFailSink{ .fail_err = error.WriteFailed };
        var pr = try run(a, &conn, &sub.ts, &rs, .{ .request_id = 302, .tok = &tok, .sch = &sch }, &sink);
        defer pr.deinit(a);
        try testing.expect(pr.client_gone);
        try testing.expect(sub.slot.cancelled.load(.acquire));
        try testing.expectEqualStrings("client_disconnect", pr.finish_reason);
    }
}
