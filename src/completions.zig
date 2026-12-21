const std = @import("std");
const request_parse = @import("request_parse.zig");
const request_fields = @import("request_fields.zig");
const http = @import("http.zig");
const json_text = @import("text/json_text.zig");
const tokenizer_mod = @import("text/tokenizer.zig");
const stop_seq_mod = @import("stop_sequences.zig");
const model_mod = @import("model.zig");
const log = @import("log.zig");
const scheduler_mod = @import("scheduler.zig");
const generate_mod = @import("generate.zig");
const model_registry_mod = @import("model_registry.zig");
const generation_stream = @import("generation_stream.zig");
const stream_pump = @import("stream_pump.zig");
const http_conn = @import("http_conn.zig");
const request_arm = @import("request_arm.zig");
const request_policy = @import("request_policy.zig");
const request_admission = @import("request_admission.zig");
const request_ingress = @import("request_ingress.zig");
const bills_mlx = @import("billing/legacy_mlx.zig");
const bills_policy = @import("billing/policy.zig");
const io_util = @import("io_util.zig");
const sampler = @import("sampler.zig");
const server_state = @import("server_state.zig");
const expectError = @import("test_expect.zig").expectError;

const Conn = http_conn.Conn;
const Tokenizer = tokenizer_mod.Tokenizer;
const LoadedModel = model_registry_mod.LoadedModel;
const Stopwatch = io_util.Stopwatch;
const JsonWriter = json_text.JsonWriter;
const testing = std.testing;

/// vLLM's `ignore_eos`: an EOS id does not end the reply, so it runs to `max_tokens`. Stop
/// sequences and the loop stops still end it.
fn requestEosSlice(config: *const model_mod.ModelConfig, req: request_fields.Checked(.completions)) []const u32 {
    return if (req.flag("ignore_eos") orelse false) &.{} else config.eosTokenSlice();
}

fn withTextPromptBos(allocator: std.mem.Allocator, config: *const model_mod.ModelConfig, body: []const u32) ![]u32 {
    const bos = config.text_prompt_bos orelse return allocator.dupe(u32, body);
    // An empty prompt stays empty so it is refused as one, not answered from BOS alone.
    if (body.len == 0) return allocator.dupe(u32, body);
    const ids = try allocator.alloc(u32, body.len + 1);
    ids[0] = bos;
    @memcpy(ids[1..], body);
    return ids;
}

const CompletionPrompt = union(enum) {
    text: []const u8,
    /// Caller frees.
    ids: []u32,
    invalid: []const u8,
    missing,
};

fn parseCompletionTokenIds(allocator: std.mem.Allocator, items: []const std.json.Value, vocab_size: u32) !CompletionPrompt {
    if (items.len == 0) return .{ .invalid = "'prompt' is empty" };
    const ids = try allocator.alloc(u32, items.len);
    for (items, ids) |item, *id| {
        const tok_id = request_parse.exactInt(item) orelse {
            allocator.free(ids);
            return .{ .invalid = "'prompt' token ids must be integers inside the model's vocabulary" };
        };
        if (tok_id < 0 or tok_id >= vocab_size) {
            allocator.free(ids);
            return .{ .invalid = "'prompt' token ids must be integers inside the model's vocabulary" };
        }
        id.* = @intCast(tok_id);
    }
    return .{ .ids = ids };
}

/// `/v1/completions` `prompt`: a string or token ids (OpenAI's `int[]`, what lm-eval sends),
/// either also as a one-item list (`string | string[] | int[] | int[][]`). Deeper nesting is
/// rejected with `.invalid`; a real batch is a named 400, like `n`.
fn parseCompletionPrompt(allocator: std.mem.Allocator, v: ?std.json.Value, vocab_size: u32) !CompletionPrompt {
    const val = v orelse return .missing;
    switch (val) {
        .null => return .missing,
        .string => |s| return .{ .text = s },
        .array => |arr| {
            if (arr.items.len == 0) return .{ .invalid = "'prompt' is empty" };
            if (arr.items[0] == .string) {
                if (arr.items.len > 1) return .{ .invalid = "batched prompts are not supported: send one prompt per request" };
                return .{ .text = arr.items[0].string };
            }
            if (arr.items[0] == .array) {
                if (arr.items.len > 1) return .{ .invalid = "batched prompts are not supported: send one prompt per request" };
                return parseCompletionTokenIds(allocator, arr.items[0].array.items, vocab_size);
            }
            return parseCompletionTokenIds(allocator, arr.items, vocab_size);
        },
        else => return .{ .invalid = "'prompt' must be a string or a list of token ids" },
    }
}

/// The prompt is not echoed back and there are no token probabilities to give for it: refused by name, never dropped.
fn echoRejectReason(req: request_fields.Checked(.completions)) ?[]const u8 {
    if (!(req.flag("echo") orelse false)) return null;
    return "'echo' is not supported: the prompt is not echoed";
}

pub fn handleCompletions(
    allocator: std.mem.Allocator,
    stream: *Conn,
    body: []const u8,
    lm: *LoadedModel,
) !void {
    const tok = lm.tokenizer.?;
    const config = lm.config.?;
    const parsed = (try request_ingress.parseBodyObject(allocator, stream, body, "/v1/completions", false)) orelse return;
    defer parsed.deinit();
    const root = parsed.object;
    if (!try request_ingress.resolveAblation(allocator, stream, root.get("ablation"), config)) return;
    const cache_key = request_parse.requestCacheKey(root);
    const kv_quant_override = request_parse.parseKvQuantOverride(root);

    const req = (try request_ingress.checkFields(.completions, allocator, stream, root, "/v1/completions", false)) orelse return;

    if (echoRejectReason(req)) |reason| {
        log.warn("POST /v1/completions -> 400 (unsupported echo)\n", .{});
        try http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", reason, 400);
        return;
    }

    const prompt = try parseCompletionPrompt(allocator, root.get("prompt"), @min(config.vocab_size, tok.definedVocabSize()));
    defer if (prompt == .ids) allocator.free(prompt.ids);
    switch (prompt) {
        .missing, .invalid => {
            const reason = if (prompt == .invalid) prompt.invalid else "'prompt' is a required field";
            log.warn("POST /v1/completions -> 400 ({s})\n", .{reason});
            try http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", reason, 400);
            return;
        },
        .text, .ids => {},
    }

    const requested_max_tokens = req.requestedMaxTokens();
    const max_tokens: u32 = request_policy.resolveRequestMaxTokens(
        requested_max_tokens,
        request_policy.filledMaxTokens(config),
    );
    // Who decided it: the log line names it, and only the client's own number is a cut to report.
    const max_tokens_origin = request_policy.maxTokensOrigin(requested_max_tokens, request_policy.launchMaxTokensDefault(), config.defaultMaxTokens());

    const is_stream = req.flag("stream") orelse false;
    const sampling = requestSampling(config, req);

    var stop_sequences = std.ArrayList([]const u8).empty;
    defer stop_sequences.deinit(allocator);
    try req.stops(allocator, &stop_sequences);

    const model_name_raw = request_policy.servedModelId(lm, config);
    const prev_served_model = stream.served_model;
    stream.served_model = model_name_raw;
    defer stream.served_model = prev_served_model;
    const model_name = try json_text.innerAlloc(allocator, model_name_raw);
    defer allocator.free(model_name);

    const include_usage = req.includeUsage();
    const return_progress = req.returnProgress();

    // Spec-decode flags (mirror chat-completions). Logprobs requires full exact per-token logits, so disable spec decode.
    const top_logprobs: ?u32 = if (req.whole("logprobs")) |n| @intCast(n) else null;
    if (!try request_ingress.checkMtpAllowed(allocator, stream, config, lm, req.flag("enable_mtp"), false)) return;
    const lookup_only = if (lm.mtp) |head| head.isLookupOnly() else false;
    const spec_request = requestSpec(config, req, lm.dflash != null, lm.mtp != null, request_admission.nativeMeasuredMoeHead(lm), lookup_only);
    const enable_drafter = spec_request.drafter and top_logprobs == null;
    const allow_batch_mtp = spec_request.allow_batch_mtp;
    const enable_mtp_req = spec_request.mtp and top_logprobs == null;

    var max_tokens_desc_buf: [request_parse.MAX_TOKENS_DESC_LEN]u8 = undefined;
    const req_id = request_admission.takeRequestId();
    log.info("POST /v1/completions (max_tokens={s}, temp={d:.2}, top_p={d:.2}, top_k={d}, stream={}) req={d}\n", .{ request_policy.describeMaxTokens(&max_tokens_desc_buf, max_tokens, max_tokens_origin), sampling.temperature, sampling.top_p, sampling.top_k, is_stream, req_id });
    switch (prompt) {
        .text => |s| log.info("  > \"{s}{s}\"\n", .{ s[0..@min(s.len, 80)], if (s.len > 80) "..." else "" }),
        .ids => |ids| log.info("  > [{d} token ids]\n", .{ids.len}),
        else => unreachable,
    }

    // Tokenize prompt directly (no chat template); token ids are taken as sent.
    var prompt_ids = switch (prompt) {
        .text => |s| blk: {
            const piece = try tok.encodeRequest(allocator, s);
            defer allocator.free(piece);
            break :blk try withTextPromptBos(allocator, config, piece);
        },
        .ids => |ids| try allocator.dupe(u32, ids),
        else => unreachable,
    };
    defer allocator.free(prompt_ids);

    var armed: request_ingress.ArmedRequest = .{};
    defer armed.deinit(allocator);
    if (!try request_ingress.admitAndArm(allocator, stream, .{
        .route = "/v1/completions",
        .lm = lm,
        .tok = tok,
        .config = config,
        .prompt_ids = &prompt_ids,
        .reject_empty_prompt = true,
        .max_tokens = max_tokens,
        .client_max_tokens = max_tokens_origin == .client,
        .sampling = sampling,
        .eos_slice = requestEosSlice(config, req),
        .kv_quant_override = kv_quant_override,
        .enable_drafter = enable_drafter,
        .enable_mtp = enable_mtp_req,
        .req_id = req_id,
        .log_admitted = false,
    }, &armed)) return;

    const skip_special = req.flag("ignore_eos") orelse false;
    const job: stream_pump.StreamJobParams = .{
        .lm = lm,
        .tok = tok,
        .prompt_ids = prompt_ids,
        .max_tokens = armed.effective_max_tokens,
        .sampling = armed.sampling,
        .eos_token_ids = armed.eosIds(),
        .stop_sequences = stop_sequences.items,
        .model_name = model_name,
        .enable_drafter = enable_drafter,
        .enable_mtp = armed.enable_mtp,
        .allow_batch_mtp = allow_batch_mtp,
        .cache_key = cache_key,
        .kv_quant_override = kv_quant_override,
        .request_id = req_id,
        .keep_ids = prompt == .ids,
        .return_progress = return_progress,
        .top_logprobs = top_logprobs,
    };
    if (is_stream) {
        handleStreamingCompletion(allocator, stream, job, skip_special, include_usage) catch |err| {
            log.err("  -> streaming error: {}\n", .{err});
            generation_stream.sendGenerationError(allocator, stream, err, .completions) catch {};
        };
    } else {
        handleNonStreamingCompletion(allocator, stream, job, skip_special) catch |err| {
            log.err("  -> {s}\n", .{@errorName(err)});
            generation_stream.sendGenerationError(allocator, stream, err, .completions) catch {};
        };
    }
}

/// The sampling a completions request resolves: the body, then the launch flags,
/// then the model's generation config.
fn requestSampling(config: *const model_mod.ModelConfig, req: request_fields.Checked(.completions)) sampler.SamplingParams {
    return .{
        .temperature = request_policy.samplingTemperature(config, req.number("temperature")),
        .top_p = request_policy.samplingTopP(config, req.number("top_p")),
        .top_k = request_policy.samplingTopK(config, req.topK()),
        .min_p = request_policy.samplingMinP(config, req.number("min_p")),
        .repeat_penalty = req.repeatPenalty(),
        .presence_penalty = req.additivePenalty("presence_penalty"),
        .frequency_penalty = req.additivePenalty("frequency_penalty"),
        .seed = req.seed(),
    };
}

const SpecRequest = struct { drafter: bool, mtp: bool, allow_batch_mtp: bool };

/// The speculative switches a request resolves: its own fields, else what the loaded model defaults to.
fn requestSpec(config: *const model_mod.ModelConfig, req: request_fields.Checked(.completions), dflash_loaded: bool, mtp_loaded: bool, native_measured: bool, lookup_only: bool) SpecRequest {
    const drafter = req.flag("enable_drafter") orelse dflash_loaded;
    const mtp = req.flag("enable_mtp") orelse defaultMtp(config, mtp_loaded, native_measured, lookup_only);
    return .{
        .drafter = drafter and dflash_loaded,
        .mtp = mtp and mtp_loaded,
        .allow_batch_mtp = req.flag("enable_batch_mtp") orelse true,
    };
}

/// Whether a request that names no `enable_mtp` runs the loaded model's MTP head (or a head-less lookup-spec drafter).
fn defaultMtp(config: *const model_mod.ModelConfig, mtp_loaded: bool, native_measured: bool, lookup_only: bool) bool {
    if (mtp_loaded and lookup_only) return true;
    return request_admission.defaultEnableMtpForStreaming(mtp_loaded, config.isMoe(), bills_policy.forceMtpFor(config), native_measured, model_mod.isServedArch(config.model_type), config.expert_streaming and !config.stream_mtp_head);
}

/// The streaming job `handleCompletions` resolves for a prompt of token ids that names only its sampling, its EOS ids
/// and its length, with no connection: the engine dylib's requests. `no_drafts` turns every speculative arm off.
/// The memory admission is the scheduler's, which refuses the same rule the HTTP precheck does.
pub fn idsJob(lm: *LoadedModel, ids: []const u32, max_tokens: u32, sampling: sampler.SamplingParams, eos: []const u32, no_drafts: bool) !stream_pump.StreamJobParams {
    const config = lm.config.?;
    const effective_ctx = bills_mlx.getEffectiveContextLength(config);
    if (ids.len == 0) return error.EmptyPrompt;
    if (ids.len >= effective_ctx) return error.PromptExceedsContext;
    const mtp_loaded = lm.mtp != null;
    const lookup_only = if (lm.mtp) |head| head.isLookupOnly() else false;
    const mtp = !no_drafts and mtp_loaded and defaultMtp(config, mtp_loaded, request_admission.nativeMeasuredMoeHead(lm), lookup_only);
    return .{
        .lm = lm,
        .tok = lm.tokenizer.?,
        .prompt_ids = ids,
        .max_tokens = request_policy.clampMaxTokens(max_tokens, true, ids.len, effective_ctx),
        .sampling = sampling,
        .eos_token_ids = eos,
        .enable_drafter = !no_drafts and lm.dflash != null,
        .enable_mtp = request_admission.admitMtpForCtx(mtp, ids.len),
        .allow_batch_mtp = true,
        .keep_ids = true,
        .request_id = request_admission.takeRequestId(),
    };
}

/// A non-streaming completion of token ids with no connection, for `sushi bench` in this process: the request
/// `handleCompletions` resolves from `{"prompt": ids, "max_tokens": n, "temperature": 0, "ignore_eos": true}`,
/// through the same resolution and the same scheduler path.
pub fn completeIds(allocator: std.mem.Allocator, lm: *LoadedModel, ids: []const u32, max_tokens: u32) !generate_mod.GenerationResult {
    const tok = lm.tokenizer.?;
    const config = lm.config.?;
    var body_buf: [96]u8 = undefined;
    const body = try std.fmt.bufPrint(&body_buf, "{{\"max_tokens\":{d},\"temperature\":0,\"ignore_eos\":true}}", .{max_tokens});
    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, body, .{});
    defer parsed.deinit();
    const root = parsed.value.object;
    var fault_buf: [128]u8 = undefined;
    const req = switch (request_fields.check(.completions, &fault_buf, root)) {
        .fault => unreachable,
        .ok => |c| c,
    };

    const effective_ctx = bills_mlx.getEffectiveContextLength(config);
    if (ids.len >= effective_ctx) return error.PromptExceedsContext;
    const sampling = requestSampling(config, req);
    const lookup_only = if (lm.mtp) |head| head.isLookupOnly() else false;
    const spec_request = requestSpec(config, req, lm.dflash != null, lm.mtp != null, request_admission.nativeMeasuredMoeHead(lm), lookup_only);
    const enable_mtp = request_admission.admitMtpForCtx(spec_request.mtp, ids.len);
    const spec = request_admission.requestSpecModes(spec_request.drafter, enable_mtp, lm.dflash != null, request_admission.mtpCapable(lm), sampling);

    return generation_stream.nonStreamingViaScheduler(allocator, server_state.global_scheduler.?, lm, tok, ids, ids, request_policy.clampMaxTokens(max_tokens, true, ids.len, effective_ctx), sampling, requestEosSlice(config, req), 0, false, false, spec.use_drafter, spec.use_mtp, spec_request.allow_batch_mtp, request_admission.getTimeoutNs(), null, &.{}, request_parse.requestCacheKey(root), request_parse.parseKvQuantOverride(root), null, .{ .stops = &.{}, .completion_skip_special = true, .keep_ids = true }, null, null);
}

fn handleNonStreamingCompletion(
    allocator: std.mem.Allocator,
    stream: *Conn,
    job: stream_pump.StreamJobParams,
    skip_special: bool,
) !void {
    var timer = Stopwatch.init(stream.io);

    // Every failure class propagates to the surface's one error arm (`sendGenerationError`), shared with the streaming twin.
    const result = try stream_pump.runNonStreaming(allocator, stream, job, .{
        .stops = job.stop_sequences,
        .completion_skip_special = skip_special,
        .keep_ids = job.keep_ids,
        .top_logprobs = job.top_logprobs,
    });
    defer result.deinit(allocator);

    if (std.mem.eql(u8, result.finish_reason, "client_disconnect")) {
        log.info("  <- {d}+{d} tokens [client_disconnect] req={d}\n", .{ result.prompt_tokens, result.completion_tokens, job.request_id });
        return;
    }

    // Text completion is a raw continuation: FIM clients rely on exact
    // indentation (stream and non-stream bytes match).
    const raw_text = try request_arm.completionText(allocator, job.tok, result.token_ids, skip_special);
    defer allocator.free(raw_text);

    var final_text: []const u8 = raw_text;
    var finish_reason = result.finish_reason;
    if (stop_seq_mod.earliest(final_text, job.stop_sequences)) |hit| {
        final_text = final_text[0..hit.index];
        finish_reason = "stop";
    }

    const elapsed_ms = timer.read() / std.time.ns_per_ms;
    var perf_buf: [160]u8 = undefined;
    const perf = generation_stream.formatPerfBracket(&perf_buf, result.prompt_tokens, result.cached_tokens, result.completion_tokens, result.prefill_ns, result.decode_ns);
    log.info("  <- {d}+{d} tokens ({d}ms) [{s}] [{s}] req={d}\n", .{
        result.prompt_tokens, result.completion_tokens, elapsed_ms, perf, finish_reason,
        job.request_id,
    });

    const logprobs_json = if (result.token_logprobs) |tlps| blk: {
        const filtered = try filterLogprobsForCompletion(allocator, job.tok, tlps, skip_special, final_text.len, raw_text.len);
        defer allocator.free(filtered);
        break :blk try formatLogprobsObject(allocator, job.tok, filtered, 0);
    } else try allocator.dupe(u8, "null");
    defer allocator.free(logprobs_json);

    const timings_obj = try generation_stream.formatTimingsObject(allocator, result.prompt_tokens, result.cached_tokens, result.completion_tokens, result.prefill_ns, result.decode_ns, 0);
    defer allocator.free(timings_obj);

    const usage_obj = try generation_stream.formatChatUsage(allocator, result.prompt_tokens, result.completion_tokens, result.cached_tokens, "");
    defer allocator.free(usage_obj);

    var out: std.Io.Writer.Allocating = .init(allocator);
    defer out.deinit();
    const response = try json_text.writeAllocating(&out, .{
        stream.io,
        allocator,
        job.model_name,
        final_text,
        logprobs_json,
        finish_reason,
        result.finish_details,
        usage_obj,
        timings_obj,
    }, struct {
        fn build(
            jw: *JsonWriter,
            io: std.Io,
            alloc: std.mem.Allocator,
            model_name: []const u8,
            text: []const u8,
            lp: []const u8,
            fin_reason: []const u8,
            fin_details: ?[]const u8,
            usage: []const u8,
            timings: []const u8,
        ) (std.Io.Writer.Error || std.mem.Allocator.Error)!void {
            try jw.beginObject();
            try jw.fieldPrintStr("id", "cmpl-{d}", .{io_util.nextCompletionId(&server_state.completion_id_counter, io_util.nowMs(io))});
            try jw.fieldStr("object", "text_completion");
            try jw.fieldInt("created", io_util.nowSecs(io));
            try jw.fieldInnerEscaped("model", model_name);
            try jw.fieldStr("system_fingerprint", "sushi");
            try jw.beginArrayField("choices");
            try jw.beginObject();
            try jw.fieldInt("index", @as(u32, 0));
            try jw.fieldGenerated("text", alloc, text);
            try jw.fieldRaw("logprobs", lp);
            try jw.fieldStr("finish_reason", fin_reason);
            try jw.rawTail(request_arm.finishDetailsField(fin_reason, fin_details));
            try jw.endObject();
            try jw.endArray();
            try jw.fieldRaw("usage", usage);
            if (timings.len > 0) try jw.fieldRaw("timings", timings);
            try jw.endObject();
        }
    }.build);

    try http_conn.sendResponse(stream, "200 OK", "application/json", response);
}

fn completeUtf8PrefixLen(bytes: []const u8) usize {
    var i: usize = 0;
    while (i < bytes.len) {
        const b0 = bytes[i];
        if (b0 < 0x80) {
            i += 1;
            continue;
        }
        const seq_len = std.unicode.utf8ByteSequenceLength(b0) catch {
            i += 1;
            continue;
        };
        if (i + seq_len > bytes.len) {
            var j: usize = i + 1;
            while (j < bytes.len and bytes[j] >= 0x80 and bytes[j] <= 0xBF) : (j += 1) {}
            if (j == bytes.len) return i;
            i += 1;
            continue;
        }
        if (std.unicode.utf8ValidateSlice(bytes[i .. i + seq_len])) {
            i += seq_len;
        } else {
            i += 1;
        }
    }
    return bytes.len;
}

/// Keep non-streaming logprobs synchronized with `completionText(..., skip_special)` and stop-sequence slicing.
/// Mirrors streaming `completions.zig`: special tokens omitted by `skip_special` are skipped, and when
/// `stop_sequences` cut `raw_text` to `final_text_len < raw_text_len`, only visible tokens whose decoded prefix
/// starts strictly before `final_text_len` are retained.
fn filterLogprobsForCompletion(
    allocator: std.mem.Allocator,
    tok: *const Tokenizer,
    tlps: []const generate_mod.TokenLogprob,
    skip_special: bool,
    final_text_len: usize,
    raw_text_len: usize,
) ![]generate_mod.TokenLogprob {
    if (tlps.len == 0 or (final_text_len == 0 and final_text_len < raw_text_len)) {
        return allocator.alloc(generate_mod.TokenLogprob, 0);
    }

    var kept = std.ArrayList(generate_mod.TokenLogprob).empty;
    defer kept.deinit(allocator);
    var shown_ids = std.ArrayList(u32).empty;
    defer shown_ids.deinit(allocator);

    for (tlps) |lp| {
        if (!request_arm.completionShowsToken(tok, lp.token_id, skip_special)) continue;
        try kept.append(allocator, lp);
        try shown_ids.append(allocator, lp.token_id);
    }

    if (final_text_len < raw_text_len and kept.items.len > 1) {
        var raw = std.ArrayList(u8).empty;
        defer raw.deinit(allocator);
        var cut_idx: usize = 1;
        try tok.decodeAppend(allocator, shown_ids.items[0], &raw);
        while (cut_idx < kept.items.len) : (cut_idx += 1) {
            if (raw.items.len >= final_text_len) break;
            try tok.decodeAppend(allocator, shown_ids.items[cut_idx], &raw);
        }
        kept.shrinkRetainingCapacity(cut_idx);
    }

    return kept.toOwnedSlice(allocator);
}

const CompletionStreamBuffer = struct {
    const PendingLp = struct {
        lp: generate_mod.TokenLogprob,
        start: usize,
    };

    stop_gate: stop_seq_mod.Gate,
    utf8_carry: std.ArrayList(u8) = .empty,
    pending_lps: std.ArrayList(PendingLp) = .empty,
    pending_bytes: usize = 0,

    fn init(stops: []const []const u8) CompletionStreamBuffer {
        return .{ .stop_gate = .{ .stops = stops } };
    }

    fn deinit(self: *CompletionStreamBuffer, allocator: std.mem.Allocator) void {
        self.stop_gate.deinit(allocator);
        self.utf8_carry.deinit(allocator);
        for (self.pending_lps.items) |item| item.lp.deinit(allocator);
        self.pending_lps.deinit(allocator);
    }

    fn hasHeld(self: *const CompletionStreamBuffer) bool {
        return self.stop_gate.hasHeld() or self.utf8_carry.items.len > 0;
    }

    fn matched(self: *const CompletionStreamBuffer) bool {
        return self.stop_gate.matched != null;
    }

    fn pushToken(
        self: *CompletionStreamBuffer,
        allocator: std.mem.Allocator,
        tok: *const Tokenizer,
        token_id: u32,
        lp_opt: *?generate_mod.TokenLogprob,
    ) ![]u8 {
        const start = self.pending_bytes + self.utf8_carry.items.len;
        try tok.decodeAppend(allocator, token_id, &self.utf8_carry);
        const complete_len = completeUtf8PrefixLen(self.utf8_carry.items);
        if (lp_opt.*) |lp| {
            try self.pending_lps.append(allocator, .{ .lp = lp, .start = start });
            lp_opt.* = null;
        }
        self.pending_bytes += complete_len;
        if (complete_len == 0) return allocator.alloc(u8, 0);
        const piece = try allocator.dupe(u8, self.utf8_carry.items[0..complete_len]);
        defer allocator.free(piece);
        const rem = self.utf8_carry.items.len - complete_len;
        if (rem > 0) std.mem.copyForwards(u8, self.utf8_carry.items[0..rem], self.utf8_carry.items[complete_len..]);
        self.utf8_carry.shrinkRetainingCapacity(rem);
        return self.stop_gate.push(allocator, piece);
    }

    fn finish(self: *CompletionStreamBuffer, allocator: std.mem.Allocator) ![]u8 {
        if (self.utf8_carry.items.len == 0) return self.stop_gate.finish(allocator);
        self.pending_bytes += self.utf8_carry.items.len;
        const tail_raw = try allocator.dupe(u8, self.utf8_carry.items);
        defer allocator.free(tail_raw);
        self.utf8_carry.clearRetainingCapacity();
        const p1 = try self.stop_gate.push(allocator, tail_raw);
        defer allocator.free(p1);
        if (self.stop_gate.matched != null) return allocator.dupe(u8, p1);
        const p2 = try self.stop_gate.finish(allocator);
        defer allocator.free(p2);
        return std.mem.concat(allocator, u8, &.{ p1, p2 });
    }

    fn takeLogprobsJson(
        self: *CompletionStreamBuffer,
        allocator: std.mem.Allocator,
        tok: *const Tokenizer,
        emitted_len: usize,
        text_offset: usize,
    ) ![]u8 {
        self.pending_bytes -|= emitted_len;
        var n_emit: usize = 0;
        while (n_emit < self.pending_lps.items.len and self.pending_lps.items[n_emit].start < emitted_len) : (n_emit += 1) {}
        for (self.pending_lps.items[n_emit..]) |*item| item.start -|= emitted_len;
        return self.emitLogprobsJson(allocator, tok, n_emit, text_offset);
    }

    /// Drain any trailing pending logprobs when the stream finishes without a stop match
    /// (e.g. visible tokens that decoded to zero bytes at EOS). When a stop sequence matched,
    /// remaining `pending_lps` belong to stripped stop-sequence tokens and are discarded.
    fn drainLogprobsJson(
        self: *CompletionStreamBuffer,
        allocator: std.mem.Allocator,
        tok: *const Tokenizer,
        text_offset: usize,
    ) ![]u8 {
        self.pending_bytes = 0;
        if (self.matched()) {
            for (self.pending_lps.items) |item| item.lp.deinit(allocator);
            self.pending_lps.clearRetainingCapacity();
            return allocator.dupe(u8, "null");
        }
        return self.emitLogprobsJson(allocator, tok, self.pending_lps.items.len, text_offset);
    }

    fn emitLogprobsJson(
        self: *CompletionStreamBuffer,
        allocator: std.mem.Allocator,
        tok: *const Tokenizer,
        n_emit: usize,
        text_offset: usize,
    ) ![]u8 {
        if (n_emit == 0) return allocator.dupe(u8, "null");

        const slice = try allocator.alloc(generate_mod.TokenLogprob, n_emit);
        defer {
            for (slice) |lp| lp.deinit(allocator);
            allocator.free(slice);
        }
        for (self.pending_lps.items[0..n_emit], 0..) |item, i| slice[i] = item.lp;
        const rem = self.pending_lps.items.len - n_emit;
        if (rem > 0) std.mem.copyForwards(PendingLp, self.pending_lps.items[0..rem], self.pending_lps.items[n_emit..]);
        self.pending_lps.shrinkRetainingCapacity(rem);

        return formatLogprobsObject(allocator, tok, slice, text_offset);
    }
};

fn formatLogprobsObject(
    allocator: std.mem.Allocator,
    tok: *const Tokenizer,
    tlps: []const generate_mod.TokenLogprob,
    start_offset: usize,
) ![]u8 {
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    try out.appendSlice(allocator, "{\"tokens\":[");
    var offsets = try allocator.alloc(usize, tlps.len);
    defer allocator.free(offsets);
    var cur_off = start_offset;
    for (tlps, 0..) |lp, i| {
        if (i > 0) try out.append(allocator, ',');
        const txt = try tok.decodeTokenForLogprobs(allocator, lp.token_id);
        defer allocator.free(txt);
        const esc = try json_text.jsonEscape(allocator, txt);
        defer allocator.free(esc);
        try out.appendSlice(allocator, esc);
        offsets[i] = cur_off;
        cur_off += txt.len;
    }
    try out.appendSlice(allocator, "],\"token_logprobs\":[");
    for (tlps, 0..) |lp, i| {
        if (i > 0) try out.append(allocator, ',');
        const v: f64 = if (std.math.isFinite(lp.logprob)) (if (lp.logprob == 0.0) 0.0 else lp.logprob) else -1e9;
        try out.print(allocator, "{d}", .{v});
    }
    try out.appendSlice(allocator, "],\"top_logprobs\":[");
    for (tlps, 0..) |lp, i| {
        if (i > 0) try out.append(allocator, ',');
        try out.append(allocator, '{');
        var seen_stack: [request_fields.MAX_COMPLETION_LOGPROBS][]const u8 = undefined;
        const seen_heap = if (lp.top.len > seen_stack.len) try allocator.alloc([]const u8, lp.top.len) else null;
        defer if (seen_heap) |h| allocator.free(h);
        const seen_buf = seen_heap orelse seen_stack[0..lp.top.len];
        var seen_len: usize = 0;
        defer for (seen_buf[0..seen_len]) |k| allocator.free(k);
        for (lp.top) |e| {
            const key = try tok.decodeTokenForLogprobs(allocator, e.token_id);
            const esc = blk: {
                defer allocator.free(key);
                break :blk try json_text.jsonEscape(allocator, key);
            };
            var dup = false;
            for (seen_buf[0..seen_len]) |prev| {
                if (std.mem.eql(u8, prev, esc)) {
                    dup = true;
                    break;
                }
            }
            if (dup) {
                allocator.free(esc);
                continue;
            }
            seen_buf[seen_len] = esc;
            seen_len += 1;
            if (seen_len > 1) try out.append(allocator, ',');
            const v: f64 = if (std.math.isFinite(e.logprob)) (if (e.logprob == 0.0) 0.0 else e.logprob) else -1e9;
            try out.print(allocator, "{s}:{d}", .{ esc, v });
        }
        try out.append(allocator, '}');
    }
    try out.appendSlice(allocator, "],\"text_offset\":[");
    for (offsets, 0..) |off, i| {
        if (i > 0) try out.append(allocator, ',');
        try out.print(allocator, "{d}", .{off});
    }
    try out.appendSlice(allocator, "]}");
    return out.toOwnedSlice(allocator);
}

/// `,"timings":{...}` for a non-streaming completion, empty when nothing was timed. The same object a chat reply carries.
fn completionTimingsField(allocator: std.mem.Allocator, prompt_tokens: u32, cached_tokens: u32, completion_tokens: u32, prefill_ns: u64, decode_ns: u64) ![]u8 {
    const obj = try generation_stream.formatTimingsObject(allocator, prompt_tokens, cached_tokens, completion_tokens, prefill_ns, decode_ns, 0);
    defer allocator.free(obj);
    if (obj.len == 0) return allocator.alloc(u8, 0);
    return std.fmt.allocPrint(allocator, ",\"timings\":{s}", .{obj});
}

fn writeCompletionChunkHead(jw: *JsonWriter, cmpl_id: i64, created_ts: i64, model_name: []const u8) std.Io.Writer.Error!void {
    try jw.beginObject();
    try jw.fieldPrintStr("id", "cmpl-{d}", .{cmpl_id});
    try jw.fieldStr("object", "text_completion.chunk");
    try jw.fieldInt("created", created_ts);
    try jw.fieldInnerEscaped("model", model_name);
    try jw.fieldStr("system_fingerprint", "sushi");
}

fn sendCompletionSseData(stream: *Conn, chunk: []const u8, flush: bool) std.Io.Writer.Error!void {
    http.logHttpSseData(chunk);
    try stream.writeAllNoFlush("data: ");
    try stream.writeAllNoFlush(chunk);
    try stream.writeAllNoFlush("\n\n");
    if (flush) try stream.flush();
}

fn handleStreamingCompletion(
    allocator: std.mem.Allocator,
    stream: *Conn,
    job: stream_pump.StreamJobParams,
    skip_special: bool,
    include_usage: bool,
) !void {
    const cmpl_id = io_util.nextCompletionId(&server_state.completion_id_counter, io_util.nowMs(stream.io));
    const created_ts = io_util.nowSecs(stream.io);
    var timer = Stopwatch.init(stream.io);

    var stream_buf = CompletionStreamBuffer.init(job.stop_sequences);
    defer stream_buf.deinit(allocator);

    const CompletionSink = struct {
        allocator: std.mem.Allocator,
        stream: *Conn,
        tok: *const Tokenizer,
        cmpl_id: i64,
        created_ts: i64,
        model_name: []const u8,
        skip_special: bool,
        return_progress: bool,
        req_id: u64,
        stream_buf: *CompletionStreamBuffer,
        progress: stream_pump.ProgressTracker,
        text_offset: usize = 0,

        pub fn emitProgress(self: *@This(), total: u64, cache: u64, processed: u64, time_ms: u64) !void {
            try generation_stream.sendCompletionProgressChunk(self.allocator, self.stream, self.cmpl_id, self.created_ts, self.model_name, total, cache, processed, time_ms);
        }

        pub fn onOpen(self: *@This()) !void {
            try http_conn.sendSseHeaders(self.stream, "completions", http.SSE_ALLOW_HEADERS_DEFAULT);
            if (self.return_progress) try self.progress.emitInitial(self.stream.io, self);
        }

        pub fn hasHeld(self: *const @This()) bool {
            return self.stream_buf.hasHeld();
        }

        pub fn onIdleProgress(self: *@This(), slot: *const scheduler_mod.Slot) !bool {
            return self.progress.onIdle(self.stream.io, slot, self);
        }

        pub fn onTokenProgress(self: *@This(), slot: *const scheduler_mod.Slot) !void {
            return self.progress.onFirstToken(self.stream.io, slot, self);
        }

        pub fn onToken(self: *@This(), token_id: u32, tail_flush: bool, tok_lp: *?generate_mod.TokenLogprob) !stream_pump.RawTokenAction {
            const token_text = if (tail_flush) try self.stream_buf.finish(self.allocator) else blk: {
                if (!request_arm.completionShowsToken(self.tok, token_id, self.skip_special)) return .cont;
                break :blk try self.stream_buf.pushToken(self.allocator, self.tok, token_id, tok_lp);
            };
            defer self.allocator.free(token_text);

            const matched = self.stream_buf.matched();
            if (token_text.len == 0) return if (matched) .stopped else .cont;

            const logprobs_json = try self.stream_buf.takeLogprobsJson(self.allocator, self.tok, token_text.len, self.text_offset);
            defer self.allocator.free(logprobs_json);
            self.text_offset += token_text.len;

            var stack_buf: [2048]u8 = undefined;
            var bfa: std.heap.BufferFirstAllocator = .init(&stack_buf, self.allocator);
            var out: std.Io.Writer.Allocating = try .initCapacity(bfa.allocator(), stack_buf.len);
            defer out.deinit();
            var jw = JsonWriter.init(&out.writer);
            (struct {
                fn write(j: *JsonWriter, scratch: std.mem.Allocator, id: i64, ts: i64, model: []const u8, txt: []const u8, lp: []const u8) (std.Io.Writer.Error || std.mem.Allocator.Error)!void {
                    try writeCompletionChunkHead(j, id, ts, model);
                    try j.beginArrayField("choices");
                    try j.beginObject();
                    try j.fieldInt("index", @as(u32, 0));
                    try j.fieldGenerated("text", scratch, txt);
                    try j.fieldRaw("logprobs", lp);
                    try j.fieldNull("finish_reason");
                    try j.endObject();
                    try j.endArray();
                    try j.endObject();
                }
            }).write(&jw, self.allocator, self.cmpl_id, self.created_ts, self.model_name, token_text, logprobs_json) catch |err| switch (err) {
                error.WriteFailed => return error.OutOfMemory,
                error.OutOfMemory => return error.OutOfMemory,
            };

            sendCompletionSseData(self.stream, out.written(), true) catch |err| switch (err) {
                error.WriteFailed => {
                    generation_stream.logClientCancel("stream write failed (client disconnected)", self.req_id);
                    return .client_gone;
                },
            };
            return if (matched) .stopped else .cont;
        }
    };

    var sink = CompletionSink{
        .allocator = allocator,
        .stream = stream,
        .tok = job.tok,
        .cmpl_id = cmpl_id,
        .created_ts = created_ts,
        .model_name = job.model_name,
        .skip_special = skip_special,
        .return_progress = job.return_progress,
        .req_id = job.request_id,
        .stream_buf = &stream_buf,
        .progress = stream_pump.ProgressTracker.init(job.prompt_ids.len),
    };

    var pr = try stream_pump.runRawTokenPump(allocator, stream, job, &sink);
    defer pr.deinit(allocator);

    if (!pr.client_gone) {
        const final_logprobs_json = if (!pr.stopped) try stream_buf.drainLogprobsJson(allocator, job.tok, sink.text_offset) else try allocator.dupe(u8, "null");
        defer allocator.free(final_logprobs_json);

        var out: std.Io.Writer.Allocating = .init(allocator);
        defer out.deinit();
        const final_chunk = try json_text.writeAllocating(&out, .{ cmpl_id, created_ts, job.model_name, final_logprobs_json, pr.finish_reason, pr.finish_details }, struct {
            fn build(jw: *JsonWriter, id: i64, ts: i64, model_name: []const u8, lp: []const u8, fin_reason: []const u8, fin_details: ?[]const u8) std.Io.Writer.Error!void {
                try writeCompletionChunkHead(jw, id, ts, model_name);
                try jw.beginArrayField("choices");
                try jw.beginObject();
                try jw.fieldInt("index", @as(u32, 0));
                try jw.fieldStr("text", "");
                try jw.fieldRaw("logprobs", lp);
                try jw.fieldStr("finish_reason", fin_reason);
                try jw.rawTail(request_arm.finishDetailsField(fin_reason, fin_details));
                try jw.endObject();
                try jw.endArray();
                try jw.endObject();
            }
        }.build);
        try sendCompletionSseData(stream, final_chunk, false);

        if (include_usage) {
            const usage_obj = try generation_stream.formatChatUsage(allocator, pr.prompt_tokens, pr.completion_tokens, pr.cached_tokens, "");
            defer allocator.free(usage_obj);
            const usage_chunk = try json_text.writeAllocating(&out, .{ cmpl_id, created_ts, job.model_name, usage_obj }, struct {
                fn build(jw: *JsonWriter, id: i64, ts: i64, model_name: []const u8, usage: []const u8) std.Io.Writer.Error!void {
                    try writeCompletionChunkHead(jw, id, ts, model_name);
                    try jw.fieldRaw("choices", "[]");
                    try jw.fieldRaw("usage", usage);
                    try jw.endObject();
                }
            }.build);
            try sendCompletionSseData(stream, usage_chunk, false);
        }

        http.logHttpSseData("[DONE]");
        try stream.writeAll("data: [DONE]\n\n");
    }

    const elapsed_ms = timer.read() / std.time.ns_per_ms;
    var perf_buf: [160]u8 = undefined;
    const perf = generation_stream.formatPerfBracket(&perf_buf, pr.prompt_tokens, pr.cached_tokens, pr.completion_tokens, pr.prefill_ns, pr.decode_ns);
    log.info("  <- {d}+{d} tokens streamed ({d}ms) [{s}] [{s}] req={d}\n", .{
        pr.prompt_tokens, pr.completion_tokens, elapsed_ms, perf, pr.finish_reason,
        job.request_id,
    });
}

test "parseCompletionPrompt: a token-id prompt is a prompt, a batch is a named 400" {
    const allocator = std.testing.allocator;
    const Want = union(enum) { text: []const u8, ids: []const u32, invalid, missing };
    const cases = [_]struct { body: []const u8, want: Want }{
        .{ .body = "{\"prompt\":\"hi\"}", .want = .{ .text = "hi" } },
        .{ .body = "{\"prompt\":[\"hi\"]}", .want = .{ .text = "hi" } },
        .{ .body = "{\"prompt\":[1,2,3]}", .want = .{ .ids = &.{ 1, 2, 3 } } },
        .{ .body = "{\"prompt\":[[5,6]]}", .want = .{ .ids = &.{ 5, 6 } } },
        .{ .body = "{\"prompt\":[[1],[2]]}", .want = .invalid },
        .{ .body = "{\"prompt\":[\"a\",\"b\"]}", .want = .invalid },
        .{ .body = "{\"prompt\":[]}", .want = .invalid },
        .{ .body = "{\"prompt\":[1,-2]}", .want = .invalid },
        .{ .body = "{\"prompt\":[1,100]}", .want = .invalid },
        .{ .body = "{\"prompt\":7}", .want = .invalid },
        .{ .body = "{}", .want = .missing },
    };
    for (cases) |case| {
        const parsed = try std.json.parseFromSlice(std.json.Value, allocator, case.body, .{});
        defer parsed.deinit();
        const got = try parseCompletionPrompt(allocator, parsed.value.object.get("prompt"), 100);
        defer if (got == .ids) allocator.free(got.ids);
        switch (case.want) {
            .text => |t| try std.testing.expectEqualStrings(t, got.text),
            .ids => |ids| try std.testing.expectEqualSlices(u32, ids, got.ids),
            .invalid => try std.testing.expect(got == .invalid),
            .missing => try std.testing.expect(got == .missing),
        }
    }
}

test "a text prompt opens with BOS only where the model's template opens with it, never with an endoftext BOS" {
    const a = testing.allocator;
    var ds = model_mod.ModelConfig{};
    ds.text_prompt_bos = 0;
    const with = try withTextPromptBos(a, &ds, &.{ 671, 6102 });
    defer a.free(with);
    try testing.expectEqualSlices(u32, &.{ 0, 671, 6102 }, with);
    const empty = try withTextPromptBos(a, &ds, &.{});
    defer a.free(empty);
    try testing.expectEqual(@as(usize, 0), empty.len);

    var qwen = model_mod.ModelConfig{};
    qwen.bos_token_id = 248044;
    const without = try withTextPromptBos(a, &qwen, &.{ 671, 6102 });
    defer a.free(without);
    try testing.expectEqualSlices(u32, &.{ 671, 6102 }, without);
}

test "echoRejectReason: echo is refused by name, never silently dropped" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    for ([_]struct { body: []const u8, rejected: bool }{
        .{ .body = "{}", .rejected = false },
        .{ .body = "{\"echo\":false}", .rejected = false },
        .{ .body = "{\"echo\":true}", .rejected = true },
    }) |case| {
        try std.testing.expectEqual(case.rejected, echoRejectReason(try rootOf(arena_state.allocator(), case.body)) != null);
    }
}

test "ignore_eos: a completion's text past EOS drops the special turn markers, the same on both paths" {
    const t = std.testing;
    const a = t.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    var tok = try tokenizer_mod.byteTokenizerForTests(a, arena_state.allocator(), &.{ "<think>", "<|im_end|>", "<|endoftext|>" });
    defer tokenizer_mod.deinitTestTokenizer(&tok);
    // `<think>` is an added token but not `special: true`, as in the Qwen vocabulary.
    tok.flagged_specials = &.{ .{ .id = 257, .content = "<|im_end|>" }, .{ .id = 258, .content = "<|endoftext|>" } };
    const ids = [_]u32{ 'P', 'a', 'r', 'i', 's', 257, '\n', 258, 256, 'x' };

    const kept = try request_arm.completionText(a, &tok, &ids, false);
    defer a.free(kept);
    try t.expectEqualStrings("Paris<|im_end|>\n<|endoftext|><think>x", kept);
    const skipped = try request_arm.completionText(a, &tok, &ids, true);
    defer a.free(skipped);
    try t.expectEqualStrings("Paris\n<think>x", skipped);
    // The stream decodes token by token and drops what `completionShowsToken` hides.
    var streamed = std.ArrayList(u8).empty;
    defer streamed.deinit(a);
    for (ids) |id| {
        if (!request_arm.completionShowsToken(&tok, id, true)) continue;
        const piece = try tok.decode(a, &.{id});
        defer a.free(piece);
        try streamed.appendSlice(a, piece);
    }
    try t.expectEqualStrings(skipped, streamed.items);
}

test "ignore_eos: a completion that sets it decodes past EOS" {
    const t = std.testing;
    var config = model_mod.ModelConfig{};
    config.addEosToken(248044);
    config.addEosToken(248046);
    var arena_state = std.heap.ArenaAllocator.init(t.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    for ([_]struct { body: []const u8, stops: usize }{
        .{ .body = "{\"ignore_eos\":true}", .stops = 0 },
        .{ .body = "{\"ignore_eos\":false}", .stops = 2 },
        .{ .body = "{\"max_tokens\":64}", .stops = 2 },
    }) |c| {
        try t.expectEqual(c.stops, requestEosSlice(&config, try rootOf(a, c.body)).len);
    }
}

test "completionTimingsField: a non-streaming completion reports cached and prefill timings" {
    const a = testing.allocator;
    const field = try completionTimingsField(a, 8223, 31, 512, 2_000_000_000, 4_000_000_000);
    defer a.free(field);
    try testing.expect(std.mem.startsWith(u8, field, ",\"timings\":{"));
    try testing.expect(std.mem.indexOf(u8, field, "\"cached_n\":31") != null);
    try testing.expect(std.mem.indexOf(u8, field, "\"prompt_ms\":2000.000") != null);
    const none = try completionTimingsField(a, 1, 0, 1, 0, 0);
    defer a.free(none);
    try testing.expectEqual(@as(usize, 0), none.len);
}

fn rootOf(arena: std.mem.Allocator, body: []const u8) !request_fields.Checked(.completions) {
    var buf: [256]u8 = undefined;
    const root = (try std.json.parseFromSliceLeaky(std.json.Value, arena, body, .{})).object;
    return switch (request_fields.check(.completions, &buf, root)) {
        .ok => |c| c,
        .fault => error.RequestRefused,
    };
}

test "completions sampling: the body outranks the launch flag, which outranks the generation config, which outranks the fallback" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    var config = model_mod.ModelConfig{};
    const bare = requestSampling(&config, try rootOf(a, "{}"));
    try testing.expectEqual(@as(f32, 1.0), bare.temperature);
    try testing.expectEqual(@as(f32, 1.0), bare.top_p);
    try testing.expectEqual(@as(u32, 0), bare.top_k);
    try testing.expectEqual(@as(f32, 1.0), bare.repeat_penalty);
    try testing.expectEqual(@as(f32, 0.0), bare.presence_penalty);
    try testing.expect(bare.seed == null);

    config.gen_temperature = 0.6;
    config.gen_top_p = 0.95;
    config.gen_top_k = 20;
    const gen = requestSampling(&config, try rootOf(a, "{}"));
    try testing.expectEqual(@as(f32, 0.6), gen.temperature);
    try testing.expectEqual(@as(f32, 0.95), gen.top_p);
    try testing.expectEqual(@as(u32, 20), gen.top_k);

    const saved = server_state.server_config;
    defer server_state.server_config = saved;
    server_state.server_config.default_temperature = 0.3;
    server_state.server_config.default_top_k = 5;
    const flag = requestSampling(&config, try rootOf(a, "{}"));
    try testing.expectEqual(@as(f32, 0.3), flag.temperature);
    try testing.expectEqual(@as(u32, 5), flag.top_k);
    try testing.expectEqual(@as(f32, 0.95), flag.top_p);

    const body = requestSampling(&config, try rootOf(a, "{\"temperature\":0,\"top_k\":0,\"repetition_penalty\":1.1,\"presence_penalty\":0.5,\"seed\":7}"));
    try testing.expectEqual(@as(f32, 0.0), body.temperature);
    try testing.expectEqual(@as(u32, 0), body.top_k);
    try testing.expectEqual(@as(f32, 1.1), body.repeat_penalty);
    try testing.expectEqual(@as(f32, 0.5), body.presence_penalty);
    try testing.expectEqual(@as(?u64, 7), body.seed);
}

test "completions spec: a request's own switches outrank the model's defaults, and a head that is not loaded stays off" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    var config = model_mod.ModelConfig{};
    config.model_type = "qwen4_exp";
    const loaded = requestSpec(&config, try rootOf(a, "{}"), true, true, false, false);
    try testing.expect(loaded.drafter and loaded.mtp and loaded.allow_batch_mtp);
    const off = requestSpec(&config, try rootOf(a, "{\"enable_drafter\":false,\"enable_mtp\":false,\"enable_batch_mtp\":false}"), true, true, false, false);
    try testing.expect(!off.drafter and !off.mtp and !off.allow_batch_mtp);
    const asked = requestSpec(&config, try rootOf(a, "{\"enable_drafter\":true,\"enable_mtp\":true}"), false, false, false, false);
    try testing.expect(!asked.drafter and !asked.mtp);
    const unserved = model_mod.ModelConfig{};
    const other = requestSpec(&unserved, try rootOf(a, "{}"), false, true, false, false);
    try testing.expect(other.mtp);
    var moe = model_mod.ModelConfig{};
    moe.model_type = "unserved_moe";
    moe.num_experts = 8;
    try testing.expect(!requestSpec(&moe, try rootOf(a, "{}"), false, true, false, false).mtp);
    try testing.expect(requestSpec(&moe, try rootOf(a, "{}"), false, true, true, false).mtp);
    var streamed_lookup = model_mod.ModelConfig{
        .model_type = "deepseek_v41",
        .expert_streaming = true,
        .stream_mtp_head = false,
        .num_experts = 128,
    };
    try testing.expect(!defaultMtp(&streamed_lookup, true, false, false));
    try testing.expect(defaultMtp(&streamed_lookup, true, false, true));
    try testing.expect(!defaultMtp(&streamed_lookup, false, false, true));
    // Non-lookup streamed MoE models (e.g. qwen4/mimo2 where handle.isLookupOnly() is false) never leak enable_mtp.
    for ([_][]const u8{ "qwen4_exp", "mimo_v2_flash" }) |mt| {
        const other_moe = model_mod.ModelConfig{
            .model_type = mt,
            .expert_streaming = true,
            .stream_mtp_head = false,
            .num_experts = 128,
        };
        try testing.expect(!defaultMtp(&other_moe, true, false, false));
    }
}

test "idsJob: a host's token ids refuse an empty or full prompt, clamp max_tokens to the context, and no_drafts keeps every head off" {
    var config: model_mod.ModelConfig = .{ .model_type = "qwen4_exp", .pinned_context = 64 };
    var tok: tokenizer_mod.Tokenizer = undefined;
    var head: @import("dflash.zig").DflashModel = undefined;
    var lm: LoadedModel = undefined;
    lm.config = &config;
    lm.tokenizer = &tok;
    lm.handle = null;
    lm.mtp = null;
    lm.dflash = &head;
    const ids: [64]u32 = @splat(7);
    const eos = [_]u32{2};
    try expectError(error.EmptyPrompt, idsJob(&lm, ids[0..0], 8, .{}, &eos, false));
    try expectError(error.PromptExceedsContext, idsJob(&lm, &ids, 8, .{}, &eos, false));
    const job = try idsJob(&lm, ids[0..60], 100, .{ .temperature = 0.5 }, &eos, false);
    try testing.expectEqual(@as(u32, 4), job.max_tokens);
    try testing.expectEqual(@as(f32, 0.5), job.sampling.temperature);
    try testing.expect(job.enable_drafter and job.keep_ids and job.allow_batch_mtp);
    try testing.expectEqualSlices(u32, &eos, job.eos_token_ids);
    const plain = try idsJob(&lm, ids[0..60], 2, .{}, &eos, true);
    try testing.expectEqual(@as(u32, 2), plain.max_tokens);
    try testing.expect(!plain.enable_drafter and !plain.enable_mtp);
}

test "completions return_progress keeps cache <= processed <= total and stays monotonic when respelling lengthens full_prompt" {
    const a = testing.allocator;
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
            slot.prefill_progress.total.store(15, .release);
            slot.prefill_progress.cache.store(14, .release);
            slot.prefill_progress.processed.store(14, .release);
            slot.prefill_progress.elapsed_ms.store(5, .monotonic);
            slot.notePrefillProgress();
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
    try testing.expect(std.c.socketpair(1, 1, 0, &sv) == 0);
    defer _ = std.c.close(sv[1]);
    var conn: Conn = undefined;
    Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, testing.io);

    var driver = Driver{ .sch = &sch, .eos = eos_id };
    const t = try std.Thread.spawn(.{}, Driver.run, .{&driver});
    const prompt: [10]u32 = @splat('a');
    const eos = [_]u32{eos_id};
    handleStreamingCompletion(a, &conn, .{ .lm = &lm, .tok = &tok, .prompt_ids = &prompt, .max_tokens = 8, .sampling = .{}, .eos_token_ids = &eos, .model_name = "m", .return_progress = true, .request_id = 9 }, true, false) catch |e| {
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
        try testing.expect(cache <= processed);
        try testing.expect(processed <= total);
        try testing.expect(processed >= prev_processed);
        prev_processed = processed;
        last_total = total;
        last_processed = processed;
        progress_chunks += 1;
    }
    try testing.expect(progress_chunks >= 2);
    try testing.expectEqual(@as(i64, 15), last_total);
    try testing.expectEqual(@as(i64, 15), last_processed);
}

test "filterLogprobsForCompletion drops hidden special tokens and tokens past stop truncation" {
    const a = testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    var tok = try tokenizer_mod.byteTokenizerForTests(a, arena_state.allocator(), &.{"<|im_end|>"});
    defer tokenizer_mod.deinitTestTokenizer(&tok);
    const eos_id = tok.specialTokenId("<|im_end|>").?;
    tok.flagged_specials = try arena_state.allocator().dupe(tokenizer_mod.FlaggedSpecial, &.{.{ .id = eos_id, .content = "<|im_end|>" }});

    const ids = [_]u32{ 'a', 'b', 'S', 'T', eos_id };
    var tlps = [_]generate_mod.TokenLogprob{
        .{ .token_id = 'a', .logprob = -0.1, .top = &.{} },
        .{ .token_id = 'b', .logprob = -0.2, .top = &.{} },
        .{ .token_id = 'S', .logprob = -0.3, .top = &.{} },
        .{ .token_id = 'T', .logprob = -0.4, .top = &.{} },
        .{ .token_id = eos_id, .logprob = -0.5, .top = &.{} },
    };

    const raw = try request_arm.completionText(a, &tok, &ids, true);
    defer a.free(raw);
    try testing.expectEqualStrings("abST", raw);

    // Full output with skip_special=true drops the trailing special token.
    const full_kept = try filterLogprobsForCompletion(a, &tok, &tlps, true, raw.len, raw.len);
    defer a.free(full_kept);
    try testing.expectEqual(@as(usize, 4), full_kept.len);
    try testing.expectEqual(@as(u32, 'a'), full_kept[0].token_id);
    try testing.expectEqual(@as(u32, 'T'), full_kept[3].token_id);

    // Stop sequence "ST" cuts at index 2 -> keeps only "ab" logprobs.
    const stop_kept = try filterLogprobsForCompletion(a, &tok, &tlps, true, 2, raw.len);
    defer a.free(stop_kept);
    try testing.expectEqual(@as(usize, 2), stop_kept.len);
    try testing.expectEqual(@as(u32, 'a'), stop_kept[0].token_id);
    try testing.expectEqual(@as(u32, 'b'), stop_kept[1].token_id);

    const obj = try formatLogprobsObject(a, &tok, stop_kept, 0);
    defer a.free(obj);
    const parsed = try std.json.parseFromSlice(std.json.Value, a, obj, .{});
    defer parsed.deinit();
    const tokens_arr = parsed.value.object.get("tokens").?.array.items;
    try testing.expectEqual(@as(usize, 2), tokens_arr.len);
    try testing.expectEqualStrings("a", tokens_arr[0].string);
    try testing.expectEqualStrings("b", tokens_arr[1].string);

    // Stop match at byte 0 keeps zero logprobs.
    const empty_kept = try filterLogprobsForCompletion(a, &tok, &tlps, true, 0, raw.len);
    defer a.free(empty_kept);
    try testing.expectEqual(@as(usize, 0), empty_kept.len);

    // Non-stopped zero-byte visible token at EOS keeps its logprob (parity with streaming).
    var empty_tok = try tokenizer_mod.byteTokenizerForTests(a, arena_state.allocator(), &.{""});
    defer tokenizer_mod.deinitTestTokenizer(&empty_tok);
    const zero_tlps = [_]generate_mod.TokenLogprob{
        .{ .token_id = 256, .logprob = -0.25, .top = &.{} },
    };
    const zero_kept = try filterLogprobsForCompletion(a, &empty_tok, &zero_tlps, true, 0, 0);
    defer a.free(zero_kept);
    try testing.expectEqual(@as(usize, 1), zero_kept.len);
    try testing.expectEqual(@as(u32, 256), zero_kept[0].token_id);

    // Incomplete UTF-8 lead byte followed immediately by a stop sequence must not leak the stop token.
    const utf8_stop_tlps = [_]generate_mod.TokenLogprob{
        .{ .token_id = 0xC3, .logprob = -0.1, .top = &.{} },
        .{ .token_id = 'S', .logprob = -0.2, .top = &.{} },
    };
    const utf8_stop_kept = try filterLogprobsForCompletion(a, &tok, &utf8_stop_tlps, true, 1, 2);
    defer a.free(utf8_stop_kept);
    try testing.expectEqual(@as(usize, 1), utf8_stop_kept.len);
    try testing.expectEqual(@as(u32, 0xC3), utf8_stop_kept[0].token_id);
}

test "CompletionStreamBuffer preserves logprobs across stop_gate buffering, EOS tail flush, and split UTF-8" {
    const a = testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    var tok = try tokenizer_mod.byteTokenizerForTests(a, arena_state.allocator(), &.{});
    defer tokenizer_mod.deinitTestTokenizer(&tok);

    // 1. Partial stop prefix "ST" (of "STOP") buffered then flushed by "x" emits all 3 logprobs in order.
    {
        var sb = CompletionStreamBuffer.init(&.{"STOP"});
        defer sb.deinit(a);
        var lp0: ?generate_mod.TokenLogprob = .{ .token_id = 'S', .logprob = -0.1, .top = &.{} };
        const t0 = try sb.pushToken(a, &tok, 'S', &lp0);
        defer a.free(t0);
        try testing.expectEqual(@as(usize, 0), t0.len);
        try testing.expect(lp0 == null);

        var lp1: ?generate_mod.TokenLogprob = .{ .token_id = 'T', .logprob = -0.2, .top = &.{} };
        const t1 = try sb.pushToken(a, &tok, 'T', &lp1);
        defer a.free(t1);
        try testing.expectEqual(@as(usize, 0), t1.len);

        var lp2: ?generate_mod.TokenLogprob = .{ .token_id = 'x', .logprob = -0.3, .top = &.{} };
        const t2 = try sb.pushToken(a, &tok, 'x', &lp2);
        defer a.free(t2);
        try testing.expectEqualStrings("STx", t2);

        const json_s = try sb.takeLogprobsJson(a, &tok, t2.len, 5);
        defer a.free(json_s);
        const parsed = try std.json.parseFromSlice(std.json.Value, a, json_s, .{});
        defer parsed.deinit();
        const toks = parsed.value.object.get("tokens").?.array.items;
        const offs = parsed.value.object.get("text_offset").?.array.items;
        try testing.expectEqual(@as(usize, 3), toks.len);
        try testing.expectEqualStrings("S", toks[0].string);
        try testing.expectEqualStrings("T", toks[1].string);
        try testing.expectEqualStrings("x", toks[2].string);
        try testing.expectEqual(@as(i64, 5), offs[0].integer);
        try testing.expectEqual(@as(i64, 6), offs[1].integer);
        try testing.expectEqual(@as(i64, 7), offs[2].integer);
    }

    // 2. Partial stop prefix held until EOS tail_flush preserves held logprobs instead of null.
    {
        var sb = CompletionStreamBuffer.init(&.{"STOP"});
        defer sb.deinit(a);
        var lp0: ?generate_mod.TokenLogprob = .{ .token_id = 'S', .logprob = -0.4, .top = &.{} };
        const t0 = try sb.pushToken(a, &tok, 'S', &lp0);
        defer a.free(t0);
        try testing.expectEqual(@as(usize, 0), t0.len);
        try testing.expect(sb.hasHeld());

        const tail = try sb.finish(a);
        defer a.free(tail);
        try testing.expectEqualStrings("S", tail);
        const json_s = try sb.takeLogprobsJson(a, &tok, tail.len, 0);
        defer a.free(json_s);
        const parsed = try std.json.parseFromSlice(std.json.Value, a, json_s, .{});
        defer parsed.deinit();
        try testing.expectEqual(@as(usize, 1), parsed.value.object.get("tokens").?.array.items.len);
    }

    // 3. Split multi-byte UTF-8 sequence (0xC3, 0xA9 = "é") holds incomplete lead byte then flushes cleanly with both logprobs.
    {
        var sb = CompletionStreamBuffer.init(&.{});
        defer sb.deinit(a);
        var lp0: ?generate_mod.TokenLogprob = .{ .token_id = 0xC3, .logprob = -0.5, .top = &.{} };
        const t0 = try sb.pushToken(a, &tok, 0xC3, &lp0);
        defer a.free(t0);
        try testing.expectEqual(@as(usize, 0), t0.len);
        try testing.expect(sb.hasHeld());

        var lp1: ?generate_mod.TokenLogprob = .{ .token_id = 0xA9, .logprob = -0.6, .top = &.{} };
        const t1 = try sb.pushToken(a, &tok, 0xA9, &lp1);
        defer a.free(t1);
        try testing.expectEqualStrings("\xc3\xa9", t1);
        const json_s = try sb.takeLogprobsJson(a, &tok, t1.len, 0);
        defer a.free(json_s);
        const parsed = try std.json.parseFromSlice(std.json.Value, a, json_s, .{});
        defer parsed.deinit();
        try testing.expectEqual(@as(usize, 2), parsed.value.object.get("tokens").?.array.items.len);
    }
}

test "completion stream buffer: final drain excludes stripped stop tokens and drains non-stopped pending logprobs" {
    const a = std.testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    var tok = try tokenizer_mod.byteTokenizerForTests(a, arena_state.allocator(), &.{""});
    defer tokenizer_mod.deinitTestTokenizer(&tok);

    // 1. Nothing pending: the final chunk keeps `"logprobs":null`.
    {
        var sb = CompletionStreamBuffer.init(&.{});
        defer sb.deinit(a);
        const json_s = try sb.drainLogprobsJson(a, &tok, 0);
        defer a.free(json_s);
        try testing.expectEqualStrings("null", json_s);
    }

    // 2. When a stop sequence matches (`stopped == true`), stripped stop-sequence tokens are NOT
    // leaked into `logprobs` (returns `"null"`), even after pre-stop text was emitted.
    {
        var sb = CompletionStreamBuffer.init(&.{"STOP"});
        defer sb.deinit(a);
        var text_offset: usize = 0;
        for ("hiSTOP", 0..) |ch, i| {
            var lp: ?generate_mod.TokenLogprob = .{ .token_id = ch, .logprob = -0.1 * @as(f32, @floatFromInt(i + 1)), .top = &.{} };
            const piece = try sb.pushToken(a, &tok, ch, &lp);
            defer a.free(piece);
            try testing.expect(lp == null);
            if (piece.len > 0) {
                const chunk_lp = try sb.takeLogprobsJson(a, &tok, piece.len, text_offset);
                defer a.free(chunk_lp);
                text_offset += piece.len;
            }
        }
        try testing.expect(sb.matched());
        try testing.expectEqual(@as(usize, 2), text_offset);
        try testing.expectEqual(@as(usize, 4), sb.pending_lps.items.len);
        const json_s = try sb.drainLogprobsJson(a, &tok, text_offset);
        defer a.free(json_s);
        try testing.expectEqualStrings("null", json_s);
        try testing.expectEqual(@as(usize, 0), sb.pending_lps.items.len);
    }

    // 3. When finishing without a stop match (`!stopped`), trailing pending logprobs (e.g. a
    // zero-byte visible token at EOS) drain cleanly and empty `pending_lps`.
    {
        var sb = CompletionStreamBuffer.init(&.{"STOP"});
        defer sb.deinit(a);
        var lp: ?generate_mod.TokenLogprob = .{ .token_id = 256, .logprob = -0.25, .top = &.{} };
        const piece = try sb.pushToken(a, &tok, 256, &lp);
        defer a.free(piece);
        try testing.expectEqual(@as(usize, 0), piece.len);
        try testing.expect(lp == null);
        try testing.expect(!sb.matched());
        try testing.expect(!sb.hasHeld());
        try testing.expectEqual(@as(usize, 1), sb.pending_lps.items.len);

        const json_s = try sb.drainLogprobsJson(a, &tok, 5);
        defer a.free(json_s);
        const parsed = try std.json.parseFromSlice(std.json.Value, a, json_s, .{});
        defer parsed.deinit();
        const toks = parsed.value.object.get("tokens").?.array.items;
        const offs = parsed.value.object.get("text_offset").?.array.items;
        try testing.expectEqual(@as(usize, 1), toks.len);
        try testing.expectEqualStrings("", toks[0].string);
        try testing.expectEqual(@as(i64, 5), offs[0].integer);
        try testing.expectEqual(@as(usize, 0), sb.pending_lps.items.len);

        // A second drain has nothing left and reports `null`.
        const again = try sb.drainLogprobsJson(a, &tok, 5);
        defer a.free(again);
        try testing.expectEqualStrings("null", again);
    }

    // 4. Incomplete UTF-8 bytes held in `utf8_carry` followed immediately by a stop sequence
    // must record the stop token's start offset past the carried bytes so it is NOT leaked.
    {
        var sb = CompletionStreamBuffer.init(&.{"STOP"});
        defer sb.deinit(a);
        var lp_lead: ?generate_mod.TokenLogprob = .{ .token_id = 0xC3, .logprob = -0.1, .top = &.{} };
        const p0 = try sb.pushToken(a, &tok, 0xC3, &lp_lead);
        defer a.free(p0);
        try testing.expectEqual(@as(usize, 0), p0.len);

        var text_offset: usize = 0;
        var emitted_tokens: usize = 0;
        for ("STOP", 0..) |ch, i| {
            var lp: ?generate_mod.TokenLogprob = .{ .token_id = ch, .logprob = -0.2 - 0.1 * @as(f32, @floatFromInt(i)), .top = &.{} };
            const piece = try sb.pushToken(a, &tok, ch, &lp);
            defer a.free(piece);
            if (piece.len > 0) {
                const chunk_lp = try sb.takeLogprobsJson(a, &tok, piece.len, text_offset);
                defer a.free(chunk_lp);
                const parsed = try std.json.parseFromSlice(std.json.Value, a, chunk_lp, .{});
                defer parsed.deinit();
                const toks = parsed.value.object.get("tokens").?.array.items;
                emitted_tokens += toks.len;
                text_offset += piece.len;
            }
        }
        try testing.expect(sb.matched());
        try testing.expectEqual(@as(usize, 1), text_offset);
        try testing.expectEqual(@as(usize, 1), emitted_tokens);
        const tail_lp = try sb.drainLogprobsJson(a, &tok, text_offset);
        defer a.free(tail_lp);
        try testing.expectEqualStrings("null", tail_lp);
    }
}

test "POST /v1/completions with a prompt that tokenizes to nothing answers 400 before any generation" {
    const t = std.testing;
    const a = t.allocator;
    var tok = Tokenizer.initEmpty(a);
    defer tok.deinit();
    var cfg = model_mod.ModelConfig{ .num_hidden_layers = 0, .pinned_context = 4096 };
    var lm: LoadedModel = undefined;
    lm.id = "";
    lm.config = &cfg;
    lm.tokenizer = &tok;
    lm.handle = null;
    lm.dflash = null;
    lm.mtp = null;

    var sv: [2]std.posix.fd_t = undefined;
    try t.expect(std.c.socketpair(1, 1, 0, &sv) == 0); // AF_UNIX, SOCK_STREAM
    defer _ = std.c.close(sv[1]);
    var conn: Conn = undefined;
    Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, t.io);
    try handleCompletions(a, &conn, "{\"prompt\":\"\",\"max_tokens\":4}", &lm);
    _ = std.c.close(sv[0]);

    var buf: [4096]u8 = undefined;
    var got: usize = 0;
    while (got < buf.len) {
        const n = std.c.read(sv[1], buf[got..].ptr, buf.len - got);
        if (n <= 0) break;
        got += @intCast(n);
    }
    try t.expect(std.mem.startsWith(u8, buf[0..got], "HTTP/1.1 400 Bad Request\r\n"));
    try t.expect(std.mem.indexOf(u8, buf[0..got], "\"invalid_request_error\"") != null);
    try t.expect(std.mem.indexOf(u8, buf[0..got], generation_stream.EMPTY_PROMPT_MSG) != null);
}

test "R3A-09: parseCompletionPrompt rejects nested prompt arrays beyond one outer wrapper" {
    const a = std.testing.allocator;
    for ([_][]const u8{
        "[[\"hello\"]]",
        "[[[[[\"hello\"]]]]]",
        "[[[1,2,3]]]",
        "[[[[[1,2,3]]]]]",
        "[[]]",
    }) |raw| {
        var parsed = try std.json.parseFromSlice(std.json.Value, a, raw, .{});
        defer parsed.deinit();
        const got = try parseCompletionPrompt(a, parsed.value, 100);
        defer switch (got) {
            .ids => |s| a.free(s),
            else => {},
        };
        try std.testing.expect(got == .invalid);
    }
}

test "formatLogprobsObject deduplicates top_logprobs keys decoded to U+FFFD and keeps highest logprob" {
    const a = testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    var tok = try tokenizer_mod.byteTokenizerForTests(a, arena_state.allocator(), &.{});
    defer tokenizer_mod.deinitTestTokenizer(&tok);

    // Distinct single-byte UTF-8 lead/continuation tokens (0xE4, 0xE5, 0x80) all decode to U+FFFD.
    var top_entries = [_]generate_mod.LogprobEntry{
        .{ .token_id = 0xE4, .logprob = -0.32 },
        .{ .token_id = 'a', .logprob = -0.50 },
        .{ .token_id = 0xE5, .logprob = -1.14 },
        .{ .token_id = 0x80, .logprob = -2.00 },
        .{ .token_id = 'b', .logprob = -2.50 },
    };
    const tlps = [_]generate_mod.TokenLogprob{
        .{ .token_id = 0xE4, .logprob = -0.32, .top = &top_entries },
    };

    const obj = try formatLogprobsObject(a, &tok, &tlps, 0);
    defer a.free(obj);

    const parsed = try std.json.parseFromSlice(std.json.Value, a, obj, .{ .duplicate_field_behavior = .@"error" });
    defer parsed.deinit();

    const top_arr = parsed.value.object.get("top_logprobs").?.array.items;
    try testing.expectEqual(@as(usize, 1), top_arr.len);
    const top_obj = top_arr[0].object;
    try testing.expectEqual(@as(usize, 3), top_obj.count());
    try testing.expectApproxEqAbs(@as(f64, -0.32), top_obj.get("\u{FFFD}").?.float, 1e-6);
    try testing.expectApproxEqAbs(@as(f64, -0.50), top_obj.get("a").?.float, 1e-6);
    try testing.expectApproxEqAbs(@as(f64, -2.50), top_obj.get("b").?.float, 1e-6);

    // Also exercise heap fallback when lp.top.len exceeds MAX_COMPLETION_LOGPROBS (20).
    var many: [request_fields.MAX_COMPLETION_LOGPROBS + 4]generate_mod.LogprobEntry = undefined;
    for (&many, 0..) |*slot, idx| {
        slot.* = .{
            .token_id = if (idx == 0) 0xE4 else if (idx == many.len - 1) 0xE5 else @intCast('a' + (idx % 20)),
            .logprob = -0.1 * @as(f64, @floatFromInt(idx + 1)),
        };
    }
    const big_tlps = [_]generate_mod.TokenLogprob{
        .{ .token_id = 0xE4, .logprob = -0.1, .top = &many },
    };
    const big_obj = try formatLogprobsObject(a, &tok, &big_tlps, 0);
    defer a.free(big_obj);
    const big_parsed = try std.json.parseFromSlice(std.json.Value, a, big_obj, .{ .duplicate_field_behavior = .@"error" });
    defer big_parsed.deinit();
    const big_top = big_parsed.value.object.get("top_logprobs").?.array.items[0].object;
    try testing.expectApproxEqAbs(@as(f64, -0.1), big_top.get("\u{FFFD}").?.float, 1e-6);
}

test "handleStreamingCompletion catches WriteFailed mid-stream, cancels slot, and skips terminal chunks" {
    const a = testing.allocator;
    const prev_limit = http_conn.send_limit_ms;
    http_conn.send_limit_ms = 25;
    defer http_conn.send_limit_ms = prev_limit;

    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    var tok = try tokenizer_mod.byteTokenizerForTests(a, arena_state.allocator(), &.{"<|im_end|>"});
    defer tokenizer_mod.deinitTestTokenizer(&tok);
    const eos_id = tok.specialTokenId("<|im_end|>").?;

    var cfg = model_mod.ModelConfig{ .num_hidden_layers = 0 };
    var lm: LoadedModel = undefined;
    lm.id = "m";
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
        observed_cancel: std.atomic.Value(bool) = .init(false),
        fn run(self: *@This()) void {
            self.sch.queue_mu.lockUncancelable(self.sch.io);
            while (self.sch.pending.items.len == 0) {
                self.sch.queue_cond.waitUncancelable(self.sch.io, &self.sch.queue_mu);
            }
            const slot = self.sch.pending.items[0];
            self.sch.queue_mu.unlock(self.sch.io);
            slot.prompt_tokens = 4;
            // Push enough single-byte tokens so SSE chunks saturate the small socket buffer mid-stream.
            for (0..400) |_| {
                if (slot.cancelled.load(.acquire)) {
                    self.observed_cancel.store(true, .release);
                    break;
                }
                slot.pushToken('z');
                slot.completion_tokens += 1;
            }
            // Wait briefly for the consumer to hit SendTimedOut and cancel the slot.
            const t0 = io_util.nowMsMonotonic(self.sch.io);
            while (!slot.cancelled.load(.acquire) and io_util.nowMsMonotonic(self.sch.io) - t0 < 1000) {
                self.sch.io.sleep(.fromMilliseconds(2), .awake) catch {};
            }
            if (slot.cancelled.load(.acquire)) self.observed_cancel.store(true, .release);
            slot.pushToken(self.eos);
            slot.markFinished("stop");
        }
    };

    var sv: [2]std.posix.fd_t = undefined;
    try testing.expectEqual(@as(c_int, 0), std.c.socketpair(std.posix.AF.UNIX, std.posix.SOCK.STREAM, 0, &sv));
    defer _ = std.c.close(sv[1]);
    const small: c_int = 2048;
    _ = std.c.setsockopt(sv[0], std.posix.SOL.SOCKET, std.posix.SO.SNDBUF, std.mem.asBytes(&small), @sizeOf(c_int));
    _ = std.c.setsockopt(sv[1], std.posix.SOL.SOCKET, std.posix.SO.RCVBUF, std.mem.asBytes(&small), @sizeOf(c_int));

    var conn: Conn = undefined;
    Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, testing.io);

    var driver = Driver{ .sch = &sch, .eos = eos_id };
    const th = try std.Thread.spawn(.{}, Driver.run, .{&driver});
    const prompt = [_]u32{ 'h', 'i', '!', '?' };
    const eos = [_]u32{eos_id};
    // Must return cleanly without propagating WriteFailed to sendGenerationError.
    handleStreamingCompletion(a, &conn, .{ .lm = &lm, .tok = &tok, .prompt_ids = &prompt, .max_tokens = 512, .sampling = .{}, .eos_token_ids = &eos, .model_name = "m", .request_id = 77 }, true, true) catch |e| {
        _ = std.c.close(sv[0]);
        th.join();
        return e;
    };
    _ = std.c.close(sv[0]);
    th.join();

    try testing.expectEqual(@as(?anyerror, error.SendTimedOut), conn.write_state.err);
    try testing.expect(driver.observed_cancel.load(.acquire));

    // Drain everything the peer received before timeout: must contain SSE headers, never 500 or [DONE].
    var wire_buf = std.ArrayList(u8).empty;
    defer wire_buf.deinit(a);
    var tmp: [2048]u8 = undefined;
    while (true) {
        const n = std.c.read(sv[1], &tmp, tmp.len);
        if (n <= 0) break;
        try wire_buf.appendSlice(a, tmp[0..@intCast(n)]);
    }
    try testing.expect(std.mem.startsWith(u8, wire_buf.items, "HTTP/1.1 200 OK\r\n"));
    try testing.expect(std.mem.indexOf(u8, wire_buf.items, "Internal server error") == null);
    try testing.expect(std.mem.indexOf(u8, wire_buf.items, "data: [DONE]") == null);
}
