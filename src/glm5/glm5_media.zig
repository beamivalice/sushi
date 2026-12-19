//! GLM-5.3-Flash media: the GLM tower, its token-budget processor and the timestamped video blocks. No M-RoPE.
const std = @import("std");
const chat = @import("../chat.zig");
const model = @import("../model.zig");
const model_parse = @import("../model_parse.zig");
const model_weights = @import("../model_weights.zig");
const tokenizer_mod = @import("../text/tokenizer.zig");
const vision_common = @import("../vision_common.zig");
const glm5_vision = @import("glm5_vision.zig");
const expectError = @import("../test_expect.zig").expectError;

pub const mode = .glm5;
pub const Tower = glm5_vision.GlmVision;
pub const scratchBytes = glm5_vision.encodeScratchBytes;

pub fn claims(config: *const model.ModelConfig) bool {
    return config.glm5_vision;
}

pub fn preproc(config: *const model.ModelConfig) chat.VisionPreproc {
    return .{
        .mode = .glm5,
        .patch = config.qv_patch,
        .tps = config.qv_temporal_patch,
        .merge = config.qv_merge,
        .min_tokens = config.vision_min_image_tokens,
        .max_tokens = config.vision_max_image_tokens,
        .max_video_tokens = config.vision_max_video_tokens,
    };
}

pub fn initTower(allocator: std.mem.Allocator, config: model.ModelConfig, weights: *model_weights.Weights) !Tower {
    return Tower.init(allocator, config, weights);
}

pub fn maxImagePatches(vp: chat.VisionPreproc) u64 {
    const merge: u64 = @max(vp.merge, 1);
    return @as(u64, vp.max_tokens) * merge * merge;
}

pub fn resize(vp: chat.VisionPreproc, factor: u32, src_h: u32, src_w: u32) vision_common.Resized {
    return glm5_vision.smartResize(vp.tps, src_h, src_w, vp.tps, factor, vp.min_tokens, vp.max_tokens);
}

pub fn normalizeChw(allocator: std.mem.Allocator, vp: chat.VisionPreproc, dst: []f32, rgb: []const u8, src_h: u32, src_w: u32, dst_h: u32, dst_w: u32, frames: u32) !void {
    const factor = std.math.mul(u32, vp.patch, vp.merge) catch return error.InvalidImageDimensions;
    return glm5_vision.resizeNormalizedChw(allocator, dst, rgb, src_h, src_w, dst_h, dst_w, frames, vp.tps, factor, vp.min_tokens);
}

pub fn videoResize(vp: chat.VisionPreproc, frames: u32, first_h: u32, first_w: u32, factor: u32) ?vision_common.Resized {
    if (@as(u64, (frames + vp.tps - 1) / vp.tps) > vp.max_video_tokens) return null;
    return glm5_vision.smartResize(frames, first_h, first_w, vp.tps, factor, vp.min_tokens, vp.max_video_tokens);
}

/// Each temporal group is its own start, image-pad run, end and a "N.N seconds" stamp.
pub fn expandVideo(allocator: std.mem.Allocator, out: *std.ArrayList(u32), config: *const model.ModelConfig, tokenizer: ?*const tokenizer_mod.Tokenizer, video: chat.VideoData, rows: usize) !void {
    const tok = tokenizer orelse return error.MediaLayoutUnsupported;
    if (video.grid_t == 0 or rows % video.grid_t != 0 or !std.math.isFinite(video.fps) or video.fps <= 0) {
        return error.MediaLayoutUnsupported;
    }
    const per_group = rows / video.grid_t;
    for (0..video.grid_t) |group| {
        try out.append(allocator, config.vision_start_token_id);
        try out.appendNTimes(allocator, config.image_token_id, per_group);
        try out.append(allocator, config.vision_end_token_id);
        var stamp: [64]u8 = undefined;
        const seconds = @as(f64, @floatFromInt(group * config.qv_temporal_patch)) / video.fps;
        if (!std.math.isFinite(seconds)) return error.MediaLayoutUnsupported;
        const text = std.fmt.bufPrint(&stamp, "{d:.1} seconds", .{seconds}) catch return error.MediaLayoutUnsupported;
        const stamp_ids = try tok.encode(allocator, text);
        defer allocator.free(stamp_ids);
        try out.appendSlice(allocator, stamp_ids);
    }
}

pub fn testConfig() model.ModelConfig {
    return model_parse.parseConfigFromJson(std.testing.allocator, @embedFile("../fixtures/glm5_config.json")) catch unreachable;
}

test "glm5 media: expandVideo rejects zero grid_t, indivisible rows, and non-positive or non-finite fps" {
    const testing = std.testing;
    const a = testing.allocator;
    const cfg = testConfig();
    var tok = tokenizer_mod.Tokenizer.initEmpty(a);
    defer tok.deinit();

    const bad_cases = [_]struct { video: chat.VideoData, rows: usize }{
        .{ .video = .{ .pixels = &.{}, .grid_t = 0, .grid_h = 4, .grid_w = 4, .fps = 2.0 }, .rows = 16 },
        .{ .video = .{ .pixels = &.{}, .grid_t = 3, .grid_h = 4, .grid_w = 4, .fps = 2.0 }, .rows = 10 },
        .{ .video = .{ .pixels = &.{}, .grid_t = 2, .grid_h = 4, .grid_w = 4, .fps = 0.0 }, .rows = 8 },
        .{ .video = .{ .pixels = &.{}, .grid_t = 2, .grid_h = 4, .grid_w = 4, .fps = -1.0 }, .rows = 8 },
        .{ .video = .{ .pixels = &.{}, .grid_t = 2, .grid_h = 4, .grid_w = 4, .fps = std.math.nan(f64) }, .rows = 8 },
        .{ .video = .{ .pixels = &.{}, .grid_t = 2, .grid_h = 4, .grid_w = 4, .fps = std.math.inf(f64) }, .rows = 8 },
        .{ .video = .{ .pixels = &.{}, .grid_t = 2, .grid_h = 4, .grid_w = 4, .fps = -std.math.inf(f64) }, .rows = 8 },
    };
    for (bad_cases) |tc| {
        var out: std.ArrayList(u32) = .empty;
        defer out.deinit(a);
        try expectError(error.MediaLayoutUnsupported, expandVideo(a, &out, &cfg, &tok, tc.video, tc.rows));
    }

    // Valid video expands cleanly into grid_t groups.
    var out: std.ArrayList(u32) = .empty;
    defer out.deinit(a);
    try expandVideo(a, &out, &cfg, &tok, .{ .pixels = &.{}, .grid_t = 2, .grid_h = 4, .grid_w = 4, .fps = 2.0 }, 8);
    try testing.expectEqual(@as(usize, 2), std.mem.count(u32, out.items, &.{cfg.vision_start_token_id}));
    try testing.expectEqual(@as(usize, 8), std.mem.count(u32, out.items, &.{cfg.image_token_id}));
    try testing.expectEqual(@as(usize, 2), std.mem.count(u32, out.items, &.{cfg.vision_end_token_id}));
}
