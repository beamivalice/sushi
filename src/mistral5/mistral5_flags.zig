//! Launch settings for the packed FP8 DSA cache and the shared MTP head.
const std = @import("std");
const KVQuantConfig = @import("../kv_quant_config.zig").KVQuantConfig;
const ModelConfig = @import("../model.zig").ModelConfig;
const flags = @import("../arch/flags.zig");

pub const think_rank = 1;
pub const think_help = "Mistral 5 low|high|max (default high);\n";
pub const max_verify_drafts: u32 = 3;
pub const kv_quant_choices = [_][]const u8{"8"};

pub fn storesKv(kv: KVQuantConfig) bool {
    return kv.scheme == .affine and kv.bits == 8 and kv.group_size == 64;
}

pub fn kvQuantRequestRefusal(kv: KVQuantConfig) ?[]const u8 {
    if (storesKv(kv)) return null;
    return "Mistral 5 requires kv_quant 8 for its FP8 DSA cache.";
}

pub fn mtpDepthCap(config: *const ModelConfig) ?flags.MtpDepthCap {
    const c = config.mistral5 orelse return null;
    const head = c.mtp orelse return null;
    if (head.n_layers == 0 or head.depth == 0) return null;
    return .{ .max_depth = @min(max_verify_drafts, head.depth), .label = "Mistral 5's MTP head" };
}

test "mistral5 flags admit only the engine kv8 setting" {
    try std.testing.expect(kvQuantRequestRefusal(.engine_default) == null);
    for ([_]KVQuantConfig{ .dense, .affine(4), .affine(6), .{ .scheme = .affine, .bits = 8, .group_size = 32 } }) |kv|
        try std.testing.expect(kvQuantRequestRefusal(kv) != null);
}

test "mistral5 shared MTP layer can draft three tokens" {
    var config: ModelConfig = .{};
    try std.testing.expect(mtpDepthCap(&config) == null);
    config.mistral5 = try @import("mistral5_config.zig").Config.parseParamsJson(std.testing.allocator, @import("mistral5_fixtures.zig").config);
    defer config.mistral5.?.deinit(std.testing.allocator);
    try std.testing.expectEqual(3, mtpDepthCap(&config).?.max_depth);
    config.mistral5.?.mtp.?.depth = 1;
    try std.testing.expectEqual(1, mtpDepthCap(&config).?.max_depth);
    config.mistral5.?.mtp = null;
    try std.testing.expect(mtpDepthCap(&config) == null);
}
