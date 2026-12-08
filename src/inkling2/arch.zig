//! Inkling-2 (`inkling2`) as the registry sees it: its one public face. The arch is registered so its config parses
//! and its chat face serves, but its forward is not ported yet: `init` refuses a load with `error.Inkling2NotPorted`,
//! and `forward`/`lmHeadForDraft` return the same error. The CPU oracle (`inkling2_ref_*.zig`) is the reference the
//! GPU forward will be held to. See docs/inkling2-arch.md.
const std = @import("std");
const mlx = @import("../mlx.zig");
const trunk = @import("../trunk.zig");
const admission = @import("../arch/admission.zig");
const arch_config = @import("../arch/config.zig");
const registry = @import("../arch/registry.zig");
const config_file = @import("inkling2_config.zig");
const Trunk = trunk.Trunk;

pub const model_types = chat.model_types;
pub const Config = @import("../model.zig").ModelConfig;
pub const Model = *Trunk;

pub const packs = struct { // slot:packs
    pub const product = "Inkling-2";
    pub const published: bool = false;
    pub const aliases = [_]@import("../arch/packs.zig").Alias{};
};
pub const flags = @import("inkling2_flags.zig"); // slot:flags
pub const sched = @import("inkling2_sched.zig"); // slot:sched
pub const chat = @import("inkling2_chat.zig"); // slot:chat

pub const tools = struct {
    pub const @"inkling2-generate" = @import("inkling2_cli.zig");
};

// The slots below are empty until the forward lands: no drafter, no prefix codec, no own bill terms, text only.
pub const drafter = struct { // slot:drafter
    pub const kinds = [_]@import("../spec_kind.zig").Kind{};
};
pub const prefix = struct {}; // slot:prefix
pub const bill = struct {}; // slot:bill
pub const media = @import("inkling2_media.zig"); // slot:media
pub const State = struct {};

pub const config_types = chat.config_types;
pub const discovery_types = config_types;
pub const config_facts: arch_config.Facts = .{
    .thinks_by_default = true,
};

pub const OwnConfig = config_file.Config;

pub fn parseConfig(config: *Config, root: std.json.ObjectMap, cfg_obj: std.json.ObjectMap) !void {
    config.model_type = model_types[0];
    config.unsupported_note = "[load] Inkling-2 is registered but its forward is not ported yet";
    config.inkling2 = try config_file.parse(cfg_obj, root);
}

pub fn releaseOwn() !OwnConfig {
    return config_file.parseText(chat.fixtures.config);
}

/// The forward is not ported: nothing loads until it is.
pub fn init(io: std.Io, allocator: std.mem.Allocator, config: Config, weights: *trunk.Weights, s: mlx.mlx_stream) !Trunk {
    _ = .{ io, allocator, config, weights, s };
    return error.Inkling2NotPorted;
}

pub fn deinit(xfm: Model) void {
    xfm.deinitTrunk();
}

pub fn resetCache(xfm: Model) !void {
    return xfm.resetTrunk();
}

pub fn warmup(xfm: Model) !void {
    _ = xfm;
}

pub fn forward(xfm: Model, ctx: *trunk.ForwardCtx, ids: mlx.mlx_array) !mlx.mlx_array {
    _ = .{ xfm, ctx, ids };
    return error.Inkling2NotPorted;
}

pub fn lmHeadForDraft(xfm: Model, x: mlx.mlx_array) !mlx.mlx_array {
    _ = .{ xfm, x };
    return error.Inkling2NotPorted;
}

pub fn ownsModuleDecodeState(xfm: Model) bool {
    _ = xfm;
    return false;
}

pub fn expertStream(config: *const Config) admission.ExpertStreamTraits {
    _ = config;
    return .{};
}

test "the release config parses as inkling2 and the registry dispatches it to inkling2" {
    const tag = registry.ofModelType("inkling2") orelse return error.TestUnexpectedResult;
    try std.testing.expectEqualStrings("inkling2", @tagName(tag));
    var config = try @import("../model_parse.zig").parseConfigFromJson(std.testing.allocator, chat.fixtures.config);
    defer config.deinit(std.testing.allocator);
    try std.testing.expectEqualStrings("inkling2", config.model_type);
    const own = config.inkling2 orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual((try releaseOwn()).hidden_size, own.hidden_size);
    try std.testing.expect(own.hidden_size > 0);
}

test "the unported forward refuses with its named error" {
    var xfm: Trunk = undefined;
    try std.testing.expectError(error.Inkling2NotPorted, forward(&xfm, undefined, undefined));
    try std.testing.expectError(error.Inkling2NotPorted, lmHeadForDraft(&xfm, undefined));
}
