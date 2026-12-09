//! Offline single-prompt runner (`sushi --model <dir>` without `--serve` / `--prompt`).
//!
//! Rank 1 leaf in the CLI DAG (imports `cli_flags.zig` only among CLI modules; never imports
//! `main.zig`, `cli_dispatch.zig`, or `cli_serve.zig`).
const std = @import("std");
const bills_policy = @import("billing/policy.zig");
const gpu_mem = @import("gpu_mem.zig");
const model_mod = @import("model.zig");
const model_weights = @import("model_weights.zig");
const tokenizer_mod = @import("text/tokenizer.zig");
const trunk = @import("trunk.zig");
const round_cost_mod = @import("round_cost.zig");
const prefill_job = @import("prefill_job.zig");
const chat_mod = @import("chat.zig");
const load_settings = @import("model_load/settings.zig");
const load_weights = @import("model_load/weights.zig");
const cli_flags = @import("cli_flags.zig");
const log = @import("log.zig");
const sampler = @import("sampler.zig");

/// Offline single-prompt mode: mlx ops run on this thread with no scheduler.
pub fn runOfflinePrompt(
    allocator: std.mem.Allocator,
    io: std.Io,
    launch: *const cli_flags.LaunchArgs,
    config: *model_mod.ModelConfig,
    tok: *tokenizer_mod.Tokenizer,
    chat_config: *chat_mod.ChatConfig,
) !void {
    if (config.expertStreamingRequired()) {
        log.err("This checkpoint requires expert streaming. Use `run <model>` or `--serve`.\n", .{});
        return error.ExpertStreamingRequired;
    }
    var launch_buf: [384]u8 = undefined;
    if (load_settings.launchRefusalFor(&launch_buf, config, launch.kv_quant_flag, launch.ctx_size, trunk.Trunk.mtp_head_kv_quant_flag, .offline)) |r| {
        log.err("{s}\n", .{r.line});
        return r.err;
    }
    load_settings.logIgnoredSettings(config);
    log.info("Loading weights...\n", .{});
    const load_vision = config.has_vision and !launch.no_vision;
    var weights: model_weights.Weights = undefined;
    var xfm: trunk.Trunk = undefined;
    try load_weights.loadTrunkCore(io, allocator, .{
        .profile = .offline,
        .model_dir = launch.model_dir,
        .config = config,
        .load_vision = load_vision,
        .out_weights = &weights,
        .out_xfm = &xfm,
    });
    defer weights.deinit();
    defer xfm.deinit();

    xfm.spec.round_cost.layout = round_cost_mod.layoutFor(.{ .layout = config.costLayout() });

    // Reserved-token suppression, same derivation as the serve path.
    try load_weights.bindTokenizerRuntime(config, tok, chat_config, &xfm);

    // Honor --kv-quant in offline mode too. The serve path threads this
    // through Slot caches via the scheduler; here we swap the
    // Trunk's own legacy cache to match.
    const kv_cache = bills_policy.kvCacheForLaunch(config, launch.kv_quant_flag);
    log.info("[kv-cache] {s} ({s})\n", .{ kv_cache.label(), kv_cache.sourceName() });
    const mtp_choice = load_settings.mtpChoiceFor(launch.mtp_flag, config);
    log.info("[mtp] {s} ({s})\n", .{ mtp_choice.label(), mtp_choice.sourceName() });
    try load_weights.applyRuntimeSetup(.{
        .profile = .offline,
        .config = config,
        .xfm = &xfm,
        .kv_quant = kv_cache.config,
    });
    log.info("Model ready.\n", .{});

    const user_prompt = launch.prompt orelse "What is 2+2? Answer in one sentence.";
    const messages = [_]chat_mod.Message{
        .{ .role = "user", .content = user_prompt },
    };

    const prompt_ids = try chat_mod.formatChat(allocator, tok, &messages, chat_config, null, null, false, null, false);
    defer allocator.free(prompt_ids);

    gpu_mem.resetPeak();

    const eos_slice = config.eosTokenSlice();
    const sampling = sampler.SamplingParams{ .temperature = launch.temperature() };

    var stdout_buf: [16 * 1024]u8 = undefined;
    var stdout_w_state = std.Io.File.stdout().writerStreaming(io, &stdout_buf);
    const stdout_w = &stdout_w_state.interface;
    defer stdout_w.flush() catch {};

    if (launch.stream_mode) {
        // Streaming: print tokens as they're generated
        const prefill_start = std.Io.Timestamp.now(io, .awake);
        var gen = try prefill_job.init(io, allocator, &xfm, tok, prompt_ids, launch.max_tokens, sampling, eos_slice);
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
        // Non-streaming: generate all tokens then print
        const result = try prefill_job.generate(io, allocator, &xfm, tok, prompt_ids, launch.max_tokens, sampling, eos_slice, 0);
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
