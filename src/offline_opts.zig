//! Lightweight options struct for offline single-prompt execution (`src/offline_runner.zig`),
//! kept free of `cli_flags.zig` and weight-loading imports so `host.o` and `engine.o` share the
//! exact layout across the C-ABI boundary.
const kv_quant_config = @import("kv_quant_config.zig");
const lora_spec = @import("lora_spec.zig");

pub const OfflinePromptOpts = struct {
    model_dir: []const u8,
    kv_quant_flag: ?kv_quant_config.KVQuantConfig,
    ctx_size: u32,
    no_vision: bool,
    mtp_flag: ?bool,
    prompt: ?[]const u8,
    temperature: f32,
    stream_mode: bool,
    max_tokens: u32,
    lora: lora_spec.LoraSpec = .{},
};
