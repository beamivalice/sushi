//! Launch settings for the packed sym_i8_gs16 DSA cache and the shared MTP head.
const std = @import("std");
const KVQuantConfig = @import("../kv_quant_config.zig").KVQuantConfig;
const ModelConfig = @import("../model.zig").ModelConfig;
const flags = @import("../arch/flags.zig");
const Trunk = @import("../trunk.zig").Trunk;

// The combined CLI already registers this switch through Qwen.
const shared_option = @import("../arch/meta.zig").has("qwen4");
pub const options = if (shared_option) [_]flags.Option{} else [_]flags.Option{
    .{ .name = "--mtp-head-kv-quant", .takes_value = false, .apply = setMtpHeadKvQuant },
};

pub const help = [_]flags.HelpChunk{
    .{ .before = "  --mtp-min-depth", .text = if (shared_option)
        "                        On Mistral 5, MTP head KV uses sym_i8_gs16 by default.\n"
    else
        "  --mtp-head-kv-quant Store Mistral 5 MTP head KV in sym_i8_gs16 (default).\n" },
};

fn setMtpHeadKvQuant(_: []const u8) bool {
    Trunk.mtpHeadKvQuantFlag().* = true;
    return true;
}

pub const think_rank = 1;
pub const think_help = "Mistral 5 low|high|max (default high);\n";
pub const max_verify_drafts: u32 = @import("mistral5_types.zig").mtp_depth;
pub const kv_quant_choices = [_][]const u8{"8"};

pub fn storesKv(kv: KVQuantConfig) bool {
    return kv.bits == 8 and ((kv.scheme == .sym_i8 and kv.group_size == 16) or (kv.scheme == .affine and kv.group_size == 64));
}

pub fn kvQuantRequestRefusal(kv: KVQuantConfig) ?[]const u8 {
    if (storesKv(kv)) return null;
    return "Mistral 5 requires kv_quant 8 for its sym_i8_gs16 DSA cache.";
}

pub fn mtpDepthCap(config: *const ModelConfig) ?flags.MtpDepthCap {
    const c = @import("mistral5_config.zig").Config.ofPtr(config) orelse return null;
    const head = c.mtp orelse return null;
    if (head.n_layers == 0 or head.depth == 0) return null;
    return .{ .max_depth = max_verify_drafts, .label = "Mistral 5's MTP head" };
}

test "mistral5 flags admit only the engine kv8 setting" {
    try std.testing.expect(kvQuantRequestRefusal(.engine_default) == null);
    for ([_]KVQuantConfig{ .dense, .affine(4), .affine(6), .{ .scheme = .affine, .bits = 8, .group_size = 32 } }) |kv|
        try std.testing.expect(kvQuantRequestRefusal(kv) != null);
}

test "mistral5 flags cap the shared MTP layer at recurrent depth" {
    const M5Config = @import("mistral5_config.zig").Config;
    var config: ModelConfig = .{};
    try std.testing.expect(mtpDepthCap(&config) == null);
    M5Config.set(&config, try M5Config.parseParamsJson(std.testing.allocator, @import("mistral5_fixtures.zig").config));
    defer if (M5Config.ofMut(&config)) |c| c.deinit(std.testing.allocator);
    try std.testing.expectEqual(@import("mistral5_types.zig").mtp_depth, mtpDepthCap(&config).?.max_depth);
    M5Config.ofMut(&config).?.mtp.?.depth = 0;
    try std.testing.expect(mtpDepthCap(&config) == null);
    M5Config.ofMut(&config).?.mtp = null;
    try std.testing.expect(mtpDepthCap(&config) == null);
}

test "mistral5 accepts --mtp-head-kv-quant for the MTP cache only" {
    const M5Config = @import("mistral5_config.zig").Config;
    const saved = Trunk.mtpHeadKvQuantFlag().*;
    defer Trunk.mtpHeadKvQuantFlag().* = saved;
    Trunk.mtpHeadKvQuantFlag().* = false;
    var i: usize = 0;
    try std.testing.expectEqual(flags.Parsed.applied, flags.parseOption(&.{"--mtp-head-kv-quant"}, &i) orelse return error.UnknownFlag);
    var config: ModelConfig = .{ .model_type = "mistral5" };
    M5Config.set(&config, try M5Config.parseParamsJson(std.testing.allocator, @import("mistral5_fixtures.zig").config));
    defer if (M5Config.ofMut(&config)) |c| c.deinit(std.testing.allocator);
    try std.testing.expect(flags.archFlagRefusal(&config, .{ .mtp_head_kv_quant = Trunk.mtpHeadKvQuantFlag().* }) == null);
    const c = M5Config.ofMut(&config).?;
    c.dsa.fp8_kv_cache = false;
    c.applyRuntimeFlags(Trunk.mtpHeadKvQuantFlag().*);
    try std.testing.expect(c.mtp.?.dsa.fp8_kv_cache);
    try std.testing.expect(!c.dsa.fp8_kv_cache);
}
