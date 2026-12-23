//! Pure engine-side offline single-prompt runner (`sushi --model <dir>` without `--serve`).
//! Kept free of `cli_flags.zig` and host/HTTP imports so it compiles cleanly inside `engine.o`.
const std = @import("std");
const gpu_mem = @import("gpu_mem.zig");
const model_mod = @import("model.zig");
const model_weights = @import("model_weights.zig");
const tokenizer_mod = @import("text_chat.zig").tokenizer;
const trunk = @import("trunk.zig");
const round_cost_mod = @import("round_cost.zig");
const prefill_job = @import("prefill_job.zig");
const chat_mod = @import("text_chat.zig").chat;
const split = @import("unit_split.zig");
const mlb_call = @import("model_load_billing_call.zig");
const log = @import("log.zig");
const sampler = @import("sampler.zig");

pub const OfflinePromptOpts = @import("offline_opts.zig").OfflinePromptOpts;

/// Offline single-prompt mode: Cooler ops run on this thread with no scheduler.
pub fn runOfflinePrompt(
    allocator: std.mem.Allocator,
    io: std.Io,
    opts: OfflinePromptOpts,
    config: *model_mod.ModelConfig,
    tok: *tokenizer_mod.Tokenizer,
    chat_config: *chat_mod.ChatConfig,
) anyerror!void {
    if (config.expertStreamingRequired()) {
        log.err("This checkpoint requires expert streaming. Use `run <model>` or `--serve`.\n", .{});
        return error.ExpertStreamingRequired;
    }
    var weights: model_weights.Weights = undefined;
    var xfm: trunk.Trunk = undefined;
    if (comptime split.call_model_load_billing_extern) {
        try mlb_call.modelLoadOfflineLoadAndSetup(io, allocator, opts, config, tok, chat_config, &weights, &xfm);
    } else {
        const mlb = @import("module_root").model_load_billing_backend;
        var launch_buf: [384]u8 = undefined;
        if (mlb.load_settings.launchRefusalFor(&launch_buf, config, opts.kv_quant_flag, opts.ctx_size, trunk.Trunk.mtpHeadKvQuantFlag().*, .offline)) |r| {
            log.err("{s}\n", .{r.line});
            return r.err;
        }
        mlb.load_settings.logIgnoredSettings(config);
        log.info("Loading weights...\n", .{});
        const load_vision = config.has_vision and !opts.no_vision;
        try mlb.load_weights.loadTrunkCore(io, allocator, .{
            .profile = .offline,
            .model_dir = opts.model_dir,
            .config = config,
            .load_vision = load_vision,
            .out_weights = &weights,
            .out_xfm = &xfm,
        });
        errdefer {
            xfm.deinit();
            weights.deinit();
        }
        try mlb.load_weights.bindTokenizerRuntime(config, tok, chat_config, &xfm);
        const kv_cache = mlb.billing_policy.kvCacheForLaunch(config, opts.kv_quant_flag);
        log.info("[kv-cache] {s} ({s})\n", .{ kv_cache.label(), kv_cache.sourceName() });
        const mtp_choice = mlb.load_settings.mtpChoiceFor(opts.mtp_flag, config);
        log.info("[mtp] {s} ({s})\n", .{ mtp_choice.label(), mtp_choice.sourceName() });
        try mlb.load_weights.applyRuntimeSetup(.{
            .profile = .offline,
            .config = config,
            .xfm = &xfm,
            .kv_quant = kv_cache.config,
        });
    }
    defer weights.deinit();
    defer xfm.deinit();

    xfm.spec.round_cost.layout = round_cost_mod.layoutFor(.{ .layout = config.costLayout() });
    log.info("Model ready.\n", .{});

    const user_prompt = opts.prompt orelse "What is 2+2? Answer in one sentence.";
    const messages = [_]chat_mod.Message{
        .{ .role = "user", .content = user_prompt },
    };

    const prompt_ids = try chat_mod.formatChat(allocator, tok, &messages, chat_config, null, null, false, null, false);
    defer allocator.free(prompt_ids);

    gpu_mem.resetPeak();

    const eos_slice = config.eosTokenSlice();
    const sampling = sampler.SamplingParams{ .temperature = opts.temperature };

    var stdout_buf: [16 * 1024]u8 = undefined;
    var stdout_w_state = std.Io.File.stdout().writerStreaming(io, &stdout_buf);
    const stdout_w = &stdout_w_state.interface;
    defer stdout_w.flush() catch {};

    if (opts.stream_mode) {
        const prefill_start = std.Io.Timestamp.now(io, .awake);
        var gen = try prefill_job.init(io, allocator, &xfm, tok, prompt_ids, opts.max_tokens, sampling, eos_slice);
        defer gen.deinit(allocator);

        const prefill_ns: u64 = @intCast(prefill_start.untilNow(io, .awake).nanoseconds);
        const prefill_tps: f64 = if (prefill_ns > 0)
            @as(f64, @floatFromInt(prompt_ids.len)) * @as(f64, @floatFromInt(std.time.ns_per_s)) / @as(f64, @floatFromInt(prefill_ns))
        else
            0.0;

        try stdout_w.writeAll("==========\n");
        const decode_start = std.Io.Timestamp.now(io, .awake);
        var completion_tokens: u32 = 0;
        while (try gen.next(allocator)) |token_id| {
            const ids = [_]u32{token_id};
            const piece = try tok.decode(allocator, &ids);
            defer allocator.free(piece);
            if (piece.len > 0) {
                try stdout_w.writeAll(piece);
                try stdout_w.flush();
            }
            completion_tokens += 1;
        }
        const decode_ns: u64 = @intCast(decode_start.untilNow(io, .awake).nanoseconds);
        const decode_tps: f64 = if (decode_ns > 0)
            @as(f64, @floatFromInt(completion_tokens)) * @as(f64, @floatFromInt(std.time.ns_per_s)) / @as(f64, @floatFromInt(decode_ns))
        else
            0.0;

        try stdout_w.writeAll("\n==========\n");
        try stdout_w.print("Prompt: {d} tokens, {d:.3} tokens-per-sec\n", .{ prompt_ids.len, prefill_tps });
        try stdout_w.print("Generation: {d} tokens, {d:.3} tokens-per-sec\n", .{ completion_tokens, decode_tps });
    } else {
        const result = try prefill_job.generate(io, allocator, &xfm, tok, prompt_ids, opts.max_tokens, sampling, eos_slice, 0);
        defer result.deinit(allocator);

        try stdout_w.writeAll("==========\n");
        try stdout_w.writeAll(result.text);
        try stdout_w.writeAll("\n==========\n");
        try stdout_w.print("Prompt: {d} tokens, {d:.3} tokens-per-sec\n", .{ result.prompt_tokens, result.prefill_tps });
        try stdout_w.print("Generation: {d} tokens, {d:.3} tokens-per-sec\n", .{ result.completion_tokens, result.decode_tps });
    }

    const peak_gb = @as(f64, @floatFromInt(gpu_mem.peakBytes())) / (1024.0 * 1024.0 * 1024.0);
    try stdout_w.print("Peak memory: {d:.3} GB\n", .{peak_gb});
}
