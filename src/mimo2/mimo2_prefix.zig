//! MiMo-V2.6-Flash prefix-cache parts. The sliding layers' ring is a cache kind (`KVCache.swa_ring_window`) the hot
//! cache and the SSD tier serve for any arch that sets it, so this arch declares no state of its own, only the SSD
//! layout key salt when streamed expert-pick tolerance (`--expert-pick-tolerance`) is active.
const std = @import("std");
const trunk_mod = @import("../trunk.zig");

/// The SSD namespace of a streamed `mimo_v2` load whose expert picks depend on cache residency
/// (`--expert-pick-tolerance`): returns null when inactive so exact boots keep their namespace tag.
pub fn diskLayoutKey(allocator: std.mem.Allocator, config: *const @import("../model.zig").ModelConfig, model_dir: []const u8, xfm: *trunk_mod.Trunk) !?[]u8 {
    _ = model_dir;
    const pick_tolerance: f32 = if (xfm.expert_stream != null) @import("../expert_plan.zig").pick_tolerance else 0;
    return layoutKey(allocator, config.cacheLayoutNamespace() orelse "", pick_tolerance);
}

pub fn layoutKey(allocator: std.mem.Allocator, tag: []const u8, pick_tolerance: f32) !?[]u8 {
    if (!(pick_tolerance > 0)) return null;
    return try std.fmt.allocPrint(allocator, "{s}-pick{x:0>8}", .{ tag, @as(u32, @bitCast(pick_tolerance)) });
}

test "mimo2 prefix: diskLayoutKey salts streamed --expert-pick-tolerance and stays null when exact or unstreamed" {
    const testing = std.testing;
    const a = testing.allocator;
    const expert_plan = @import("../expert_plan.zig");
    const expert_stream = @import("../expert_stream.zig");
    const prefix_arch = @import("../arch/prefix.zig");

    const prev_tol = expert_plan.pick_tolerance;
    defer expert_plan.pick_tolerance = prev_tol;

    var xfm = @import("../test_support.zig").testTrunk("mimo_v2");
    xfm.expert_stream = null;
    xfm.config.expert_layout = .exl3_k4;
    const cfg = xfm.config;

    // Unstreamed load ignores pick_tolerance (returns null so exact namespace is preserved).
    expert_plan.pick_tolerance = 0.3;
    try testing.expect((try prefix_arch.diskLayoutKey(a, &cfg, "", &xfm)) == null);

    var engine = expert_stream.Engine{
        .allocator = a,
        .geometry = undefined,
        .plan = undefined,
        .store = undefined,
        .layers = &.{},
        .s = .{},
        .forward_clock = undefined,
        .cache_bias = 0,
    };
    xfm.expert_stream = &engine;

    // Streamed with tolerance == 0 returns null.
    expert_plan.pick_tolerance = 0;
    try testing.expect((try prefix_arch.diskLayoutKey(a, &cfg, "", &xfm)) == null);

    // Streamed with positive tolerance salts -pick<hex> and distinguishes distinct tolerances.
    expert_plan.pick_tolerance = 0.3;
    const picked_a = (try prefix_arch.diskLayoutKey(a, &cfg, "", &xfm)) orelse return error.TestUnexpectedResult;
    defer a.free(picked_a);
    try testing.expect(std.mem.indexOf(u8, picked_a, "-pick") != null);

    expert_plan.pick_tolerance = 0.2;
    const picked_b = (try prefix_arch.diskLayoutKey(a, &cfg, "", &xfm)) orelse return error.TestUnexpectedResult;
    defer a.free(picked_b);
    try testing.expect(std.mem.indexOf(u8, picked_b, "-pick") != null);
    try testing.expect(!std.mem.eql(u8, picked_a, picked_b));
}
