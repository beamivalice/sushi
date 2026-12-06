//! Model-lifetime state and per-forward context for `unlimited_svg` (`Trunk.arch_state.unlimited_svg`).
const std = @import("std");
const mlx = @import("../mlx.zig");
const decoder = @import("decoder.zig");

pub const State = struct {
    model: ?*decoder.Decoder = null,

    pub fn deinit(self: *State, allocator: std.mem.Allocator) void {
        if (self.model) |m| {
            m.deinit();
            allocator.destroy(m);
            self.model = null;
        }
    }

    pub fn runsOwnModel(self: *const State) bool {
        return self.model != null;
    }

    pub fn rawEmbedding(self: *const State, ids: mlx.mlx_array) !?mlx.mlx_array {
        const m = self.model orelse return null;
        return try m.rawEmbedding(ids);
    }
};

pub const Ctx = struct {};
