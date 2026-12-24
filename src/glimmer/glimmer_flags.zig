//! Launch settings and KV-quant validation for Muse-Glimmer-1.5.
//! Strictly MLX-free / host-tier safe (never imports `glimmer_chat.zig`).
const std = @import("std");
const KVQuantConfig = @import("../kv_quant_config.zig").KVQuantConfig;
const ModelConfig = @import("../model.zig").ModelConfig;
const flags = @import("../arch/flags.zig");
const types = @import("glimmer_types.zig");

var draft_model_buf: [1024]u8 = undefined;
var draft_model_len: usize = 0;

pub fn draftModelDir() ?[]const u8 {
    return if (draft_model_len > 0) draft_model_buf[0..draft_model_len] else null;
}

pub fn setDraftModel(value: []const u8) bool {
    if (value.len == 0 or value.len > draft_model_buf.len) return false;
    @memcpy(draft_model_buf[0..value.len], value);
    draft_model_len = value.len;
    return true;
}

pub fn clearDraftModel() void {
    draft_model_len = 0;
}

pub const options = [_]flags.Option{
    .{
        .name = "--draft-model",
        .takes_value = true,
        .apply = setDraftModel,
        .expected = "expected path to a Muse-Glimmer-1.5 DFlash-2 assistant directory",
    },
};

pub const help = [_]flags.HelpChunk{
    .{
        .before = "  --mtp-min-depth",
        .text =
        \\  --draft-model <dir> Muse-Glimmer-1.5 only: DFlash-2 assistant directory
        \\                      (BF16 `-assistant` or QAD INT4 `-INT4-assistant`).
        \\
        ,
    },
};

pub const think_rank: u8 = 4;
pub const think_help = "Muse-Glimmer-1.5 low|medium|high|xhigh (default xhigh);\n";
pub const think_refusal = "Muse-Glimmer-1.5 supports low, medium, high and xhigh reasoning effort. Thinking cannot be disabled.";

pub fn mtpDepthCap(config: *const ModelConfig) ?flags.MtpDepthCap {
    const g_cfg = @import("glimmer_config.zig");
    const c = g_cfg.Config.ofPtr(config) orelse return null;
    if (!c.dflash2.enabled and draftModelDir() == null) return null;
    const max_d: u32 = if (c.dflash2.block_size >= 2) c.dflash2.block_size - 1 else @intCast(types.dflash2_max_drafts);
    return .{ .max_depth = max_d, .label = "muse_glimmer's DFlash-2 block" };
}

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

    defer clearDraftModel();
    try std.testing.expect(draftModelDir() == null);
    try std.testing.expect(!setDraftModel(""));
    try std.testing.expect(setDraftModel("/models/glimmer-assistant"));
    try std.testing.expectEqualStrings("/models/glimmer-assistant", draftModelDir().?);
    clearDraftModel();
    try std.testing.expect(draftModelDir() == null);
}
