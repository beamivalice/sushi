//! Offline single-prompt runner (`sushi --model <dir>` without `--serve` / `--prompt`).
//!
//! Rank 1 leaf in the CLI DAG (imports `cli_flags.zig` only among CLI modules; never imports
//! `main.zig`, `cli_dispatch.zig`, or `cli_serve.zig`). Delegates the heavy engine body to
//! `offline_runner.zig` via `engine_call` (`engine.o`) under `-Dunits=true`.
const std = @import("std");
const model_mod = @import("model.zig");
const tokenizer_mod = @import("text_chat.zig").tokenizer;
const chat_mod = @import("text_chat.zig").chat;
const cli_flags = @import("cli_flags.zig");
const offline_opts = @import("offline_opts.zig");
const split = @import("unit_split.zig");
const engine_call = @import("engine_call.zig");
const log = @import("log.zig");

/// Offline single-prompt mode: Cooler ops run on this thread with no scheduler.
pub fn runOfflinePrompt(
    allocator: std.mem.Allocator,
    io: std.Io,
    launch: *const cli_flags.LaunchArgs,
    config: *model_mod.ModelConfig,
    tok: *tokenizer_mod.Tokenizer,
    chat_config: *chat_mod.ChatConfig,
) !void {
    if (launch.vision_dynamic) log.warn("[vision] --vision-dynamic applies to served models; this run keeps the tower resident\n", .{});
    const opts: offline_opts.OfflinePromptOpts = .{
        .model_dir = launch.model_dir,
        .kv_quant_flag = launch.kv_quant_flag,
        .ctx_size = launch.ctx_size,
        .no_vision = launch.no_vision,
        .mtp_flag = launch.mtp_flag,
        .prompt = launch.prompt,
        .temperature = launch.temperature(),
        .stream_mode = launch.stream_mode,
        .max_tokens = launch.max_tokens,
    };
    if (comptime split.call_engine_extern) {
        return engine_call.runOfflinePrompt(allocator, io, opts, config, tok, chat_config);
    }
    return @import("module_root").engine_backend.offline_runner.runOfflinePrompt(allocator, io, opts, config, tok, chat_config);
}
