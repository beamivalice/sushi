//! Launch settings and KV-quant validation for Muse-Glimmer-1.5.
//! Strictly MLX-free / host-tier safe (never imports `glimmer_chat.zig`).
const std = @import("std");
const KVQuantConfig = @import("../kv_quant_config.zig").KVQuantConfig;
const ModelConfig = @import("../model.zig").ModelConfig;
const flags = @import("../arch/flags.zig");
const types = @import("glimmer_types.zig");

pub const options = [_]flags.Option{};
pub const help = [_]flags.HelpChunk{};

pub const think_rank: u8 = 4;
pub const think_help = "Muse-Glimmer-1.5 low|medium|high|xhigh (default xhigh);\n";
pub const think_refusal = "Muse-Glimmer-1.5 supports low, medium, high and xhigh reasoning effort. Thinking cannot be disabled.";

/// Global NoPE layers support `8` (`sym_i8_gs16`, default), `16`/`off` (BF16 teacher), and `4` (`kv4` affine gs=64).
/// The 39 SWA-2048 layers stay BF16 fixed ring buffers (`78 MiB`).
pub const kv_quant_choices = [_][]const u8{ "8", "16", "4" };

pub fn storesKv(kv: KVQuantConfig) bool {
    return types.GlobalKvMode.fromConfig(kv) != null;
}

pub fn kvQuantRequestRefusal(kv: KVQuantConfig) ?[]const u8 {
    if (storesKv(kv)) return null;
    return "Muse-Glimmer-1.5 supports --kv-quant 8 (sym_i8_gs16, default), 16/off (BF16), or 4 (kv4 affine gs=64) for global layers.";
}

pub fn configureKv(config: *ModelConfig, explicit: ?KVQuantConfig) void {
    const g_cfg = @import("glimmer_config.zig");
    if (g_cfg.Config.ofMut(config)) |c| c.kv_quant = explicit;
}

pub fn kvFormat(config: *const ModelConfig) ?[]const u8 {
    return switch (types.GlobalKvMode.ofModelConfig(config) orelse .sym_i8_gs16) {
        .bf16 => "bf16+swa-bf16",
        .sym_i8_gs16 => "sym_i8_gs16+swa-bf16",
        .kv4_affine => "kv4_gs64+swa-bf16",
    };
}

test "glimmer_flags: admits sym_i8_gs16 (8), BF16 (16/off), and kv4 (4), refuses kv6/affine8" {
    try std.testing.expect(kvQuantRequestRefusal(.engine_default) == null);
    try std.testing.expect(kvQuantRequestRefusal(.dense) == null);
    try std.testing.expect(kvQuantRequestRefusal(.affine(4)) == null);
    try std.testing.expect(kvQuantRequestRefusal(.affine(6)) != null);
    try std.testing.expect(kvQuantRequestRefusal(.affine(8)) != null);
}
