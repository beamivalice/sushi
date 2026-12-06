//! Unlimited-SVG load hooks (`arch/load.zig`).
const std = @import("std");
const model = @import("../model.zig");

pub const refusals = struct {};

pub fn residentLoadBytes(_: std.Io, _: std.mem.Allocator, _: []const u8, _: *const model.ModelConfig, _: bool, _: bool) !?u64 {
    return null;
}
