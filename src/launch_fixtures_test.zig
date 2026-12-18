//! The reasoning words each served arch advertises, read from the engine's own tables, for the launch tests.
const std = @import("std");
const effort_mod = @import("effort.zig");
const launch = @import("launch.zig");

const max_words = std.enums.values(effort_mod.Effort).len;

const CachedWords = struct {
    buf: [max_words][]const u8 = undefined,
    len: usize = 0,
    ready: bool = false,

    fn get(self: *CachedWords, model_type: []const u8) []const []const u8 {
        if (!self.ready) {
            var i: usize = 0;
            for (effort_mod.effortArms(model_type) orelse &.{}) |a| if (effort_mod.isListed(a)) {
                self.buf[i] = @tagName(a.effort);
                i += 1;
            };
            self.len = i;
            self.ready = true;
        }
        return self.buf[0..self.len];
    }
};

var qwen4_cache: CachedWords = .{};
var dsv41_cache: CachedWords = .{};
var step5_cache: CachedWords = .{};

pub fn qwen4Efforts() []const []const u8 {
    return qwen4_cache.get("qwen4_exp");
}

pub fn dsv41Efforts() []const []const u8 {
    return dsv41_cache.get("deepseek_v41");
}

pub fn step5Efforts() []const []const u8 {
    return step5_cache.get("step5_vl");
}

pub const on_off_efforts = [_][]const u8{ "off", "on" };

pub fn dsv41Entry() launch.Entry {
    return .{ .id = "DeepSeek-V4.1-Flash-1214-Sushi-STQ-1.75bpw", .budget = launch.budgetForContext(1048576), .vision = true, .loaded = true, .efforts = dsv41Efforts(), .default_effort = "high" };
}
