//! Where a load runs, decided in one place for every arch: Sushi Cooler, the engine of our own.
//! An arch may declare unsupported checkpoint formats (`coolerGap`), which production preflight
//! refuses by name before loading weights (`model_load/settings.zig` `launchRefusalFor`).
//! The arch's gap and a test's side are read here and nowhere else (lint `cooler-side-query`).
//! The answer is a pure function of the config, so a load's side is fixed for its life.
const std = @import("std");
const mlx = @import("mlx.zig");
const model = @import("model.zig");
const arch_config = @import("arch/config.zig");
const arch_vtable = @import("arch/vtable.zig");

pub const Side = union(enum) {
    engine,
    /// The arch has no Sushi Cooler.
    mlx_no_engine,
    /// The arch cannot run this checkpoint format on Sushi Cooler, for the reason it gives.
    mlx_gap: []const u8,
};

pub fn sideOf(config: *const model.ModelConfig) Side {
    const tag = arch_config.tagOf(config) orelse return .mlx_no_engine;
    const cfg_vt = arch_vtable.get(tag).config;
    return sideFor(cfg_vt.has_cooler, cfg_vt.cooler_gap, config);
}

/// If `config`'s arch declares `coolerGap` and this checkpoint format is unsupported on Sushi Cooler,
/// returns the user-facing refusal reason; null otherwise.
pub fn formatGap(config: *const model.ModelConfig) ?[]const u8 {
    return switch (sideOf(config)) {
        .mlx_gap => |why| why,
        else => null,
    };
}

/// The side of a load whose arch declares `cooler` and optional `coolerGap`.
fn sideFor(has_cooler: bool, cooler_gap: ?*const fn (*const model.ModelConfig) ?[]const u8, config: *const model.ModelConfig) Side {
    if (!has_cooler) return .mlx_no_engine;
    if (cooler_gap) |f| {
        if (f(config)) |why| return .{ .mlx_gap = why };
    }
    return .engine;
}

/// Whether the load of `config` runs on the engine of our own. Every hook that differs by side asks here.
pub fn onEngine(config: *const model.ModelConfig) bool {
    return sideOf(config) == .engine;
}

/// The stream a load of `config` runs on when it is the engine's; null for the thread's GPU stream.
pub fn stream(config: *const model.ModelConfig) ?mlx.mlx_stream {
    return if (onEngine(config)) mlx.engine.stream() else null;
}

/// A test names the side its load runs on, before the load.
pub fn forTest(config: *model.ModelConfig, on: bool) void {
    config.cooler.for_test = on;
}

/// The load line of `config`'s side after `what` (the arch's own words for the forwards it moves).
pub fn line(buf: []u8, what: []const u8, config: *const model.ModelConfig) []const u8 {
    return switch (sideOf(config)) {
        .engine => std.fmt.bufPrint(buf, "{s}: on Sushi Cooler, the engine of our own", .{what}),
        .mlx_no_engine => std.fmt.bufPrint(buf, "{s}: on MLX", .{what}),
        .mlx_gap => |why| std.fmt.bufPrint(buf, "{s}: unsupported format: {s}", .{ what, why }),
    } catch what;
}

test "cooler side: a Cooler-only arch runs every load on the engine, ignoring for_test" {
    var c: model.ModelConfig = .{ .model_type = "cooler_only" };
    try std.testing.expect(sideFor(true, null, &c) == .engine);
    c.cooler.for_test = false;
    try std.testing.expect(sideFor(true, null, &c) == .engine);
}

test "cooler side: an arch with coolerGap reports the gap, and runs supported formats on the engine" {
    const Gapped = struct {
        pub fn coolerGap(config: *const model.ModelConfig) ?[]const u8 {
            return if (config.quant_bits == 4) "no 4-bit packs" else null;
        }
    };
    var c: model.ModelConfig = .{ .model_type = "opt_out" };
    try std.testing.expect(sideFor(true, &Gapped.coolerGap, &c) == .engine);
    c.quant_bits = 4;
    try std.testing.expectEqualStrings("no 4-bit packs", sideFor(true, &Gapped.coolerGap, &c).mlx_gap);
    c.quant_bits = 0;
    try std.testing.expect(sideFor(true, &Gapped.coolerGap, &c) == .engine);
    try std.testing.expect(sideFor(false, &Gapped.coolerGap, &c) == .mlx_no_engine);
}
