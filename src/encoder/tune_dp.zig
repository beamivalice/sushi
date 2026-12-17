//! Full-duplex TB5 TCP Data-Parallel communicator (`SDP2` wire-compatible with `dp_tcp.py`).
//! Owned exclusively by Slice 1 (`tune-core-io-dp-optim`).
const std = @import("std");
const types = @import("tune_types.zig");

pub const DpGroup = struct {
    allocator: std.mem.Allocator,
    world: u32,
    rank: u32,

    pub fn init(a: std.mem.Allocator, world: u32, rank: u32, master: []const u8, timeout_s: f64) !DpGroup {
        _ = master;
        _ = timeout_s;
        if (world < 1 or rank >= world) return error.InvalidDpArgs;
        if (world > 1) return error.NotImplemented;
        return .{ .allocator = a, .world = world, .rank = rank };
    }

    pub fn deinit(self: *DpGroup) void {
        _ = self;
    }

    pub fn barrier(self: *DpGroup) !void {
        if (self.world == 1) return;
        return error.NotImplemented;
    }

    pub fn broadcastBytes(self: *DpGroup, a: std.mem.Allocator, payload: ?[]const u8) ![]u8 {
        if (self.world == 1) return a.dupe(u8, payload orelse "");
        return error.NotImplemented;
    }

    pub fn broadcastF32Slices(self: *DpGroup, slices: []const []f32) !void {
        _ = slices;
        if (self.world == 1) return;
        return error.NotImplemented;
    }

    pub fn allSumScalarsF64(self: *DpGroup, values: []f64) !void {
        _ = values;
        if (self.world == 1) return;
        return error.NotImplemented;
    }

    pub fn allSumU64Slice(self: *DpGroup, values: []u64) !void {
        _ = values;
        if (self.world == 1) return;
        return error.NotImplemented;
    }

    pub fn allSumF32Slices(self: *DpGroup, names: []const []const u8, slices: []const []f32) !void {
        _ = names;
        _ = slices;
        if (self.world == 1) return;
        return error.NotImplemented;
    }

    pub fn checkEqualBytes(self: *DpGroup, payload: []const u8) !void {
        _ = payload;
        if (self.world == 1) return;
        return error.NotImplemented;
    }
};

comptime {
    _ = types;
}
