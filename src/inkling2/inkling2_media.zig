//! Inkling-2 media: none yet. The arch serves text only, so it claims no config's tower and every media hook refuses.
const std = @import("std");
const chat = @import("../chat.zig");
const mlx = @import("../mlx.zig");
const model = @import("../model.zig");
const model_weights = @import("../model_weights.zig");
const vision_common = @import("../vision_common.zig");

pub const mode = .inkling2;

/// No tower exists; the type is here because the media dispatch names one per arch.
pub const Tower = struct {
    pub fn deinit(self: *Tower) void {
        _ = self;
    }

    pub fn forward(self: *Tower, patches: mlx.mlx_array, grid_h: u32, grid_w: u32) !mlx.mlx_array {
        _ = .{ self, patches, grid_h, grid_w };
        return error.MissingVisionWeights;
    }
};

pub fn scratchBytes(config: *const model.ModelConfig, patches: u64) u64 {
    _ = .{ config, patches };
    return 0;
}

pub fn claims(config: *const model.ModelConfig) bool {
    _ = config;
    return false;
}

pub fn preproc(config: *const model.ModelConfig) chat.VisionPreproc {
    _ = config;
    return .{ .mode = .inkling2 };
}

pub fn initTower(allocator: std.mem.Allocator, config: model.ModelConfig, weights: *model_weights.Weights) !Tower {
    _ = .{ allocator, config, weights };
    return error.MissingVisionWeights;
}

pub fn resize(vp: chat.VisionPreproc, factor: u32, src_h: u32, src_w: u32) vision_common.Resized {
    _ = .{ vp, factor };
    return .{ .h = src_h, .w = src_w };
}

pub fn normalizeChw(allocator: std.mem.Allocator, vp: chat.VisionPreproc, dst: []f32, rgb: []const u8, src_h: u32, src_w: u32, dst_h: u32, dst_w: u32, frames: u32) !void {
    _ = .{ allocator, vp, dst, rgb, src_h, src_w, dst_h, dst_w, frames };
    return error.MediaLayoutUnsupported;
}
