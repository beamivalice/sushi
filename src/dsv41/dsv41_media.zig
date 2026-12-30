//! DeepSeek-V4.1-Flash media: the aligner tower, its letterboxing processor and the image span a prompt holds.
//! Images only, no M-RoPE. The rows are spliced inside the model's own pass.
const std = @import("std");
const arch_config = @import("../arch/config.zig");
const catalog_mod = @import("../checkpoint_catalog.zig");
const chat = @import("../text_chat.zig").chat;
const log = @import("../log.zig");
const mlx = @import("../tensor.zig");
const model = @import("../model.zig");
const model_parse = @import("../model_parse.zig");
const model_weights = @import("../model_weights.zig");
const arch_media = @import("../arch/media.zig");
const dsv41_config = @import("dsv41_config.zig");
const dsv41_source = @import("dsv41_source.zig");
const dsv41_vision = @import("dsv41_vision.zig");

pub const mode = .dsv41;

/// Type-erased media tower wrapper for DeepSeek-V4.1: owns `Dsv41Vision` and, for dynamically
/// attached towers, the backing unpinned `model_weights.Weights` so `deinit` frees both inside `dsv41.o`.
pub const MediaTower = struct {
    inner: dsv41_vision.Dsv41Vision,
    owned_weights: ?model_weights.Weights = null,

    pub fn deinit(self: *MediaTower) void {
        self.inner.deinit();
        if (self.owned_weights) |*w| {
            w.deinit();
            self.owned_weights = null;
        }
    }

    pub fn ownStream(self: *const MediaTower) ?mlx.mlx_stream {
        return self.inner.ownStream();
    }

    pub fn writesMedia(self: *const MediaTower) bool {
        return self.inner.writesMedia();
    }

    pub fn makeMedia(self: *MediaTower, rows: usize) !mlx.mlx_array {
        return self.inner.makeMedia(rows);
    }

    pub fn encodeInto(self: *MediaTower, xfm: *@import("../trunk.zig").Trunk, media: *mlx.mlx_array, row0: usize, pixels: []const u8, grid_h: u32, grid_w: u32) !void {
        return self.inner.encodeInto(xfm, media, row0, pixels, grid_h, grid_w);
    }

    pub fn forward(self: *MediaTower, patches: mlx.mlx_array, grid_h: u32, grid_w: u32) !mlx.mlx_array {
        return self.inner.forward(patches, grid_h, grid_w);
    }
};

pub const Tower = MediaTower;
pub const scratchBytes = dsv41_vision.encodeScratchBytes;

/// Zero-I/O check against the open `CheckpointCatalog` for whether the pack ships DSv4.1 vision weights.
pub fn hasVisionWeights(catalog: *const catalog_mod.CheckpointCatalog, _: *const model.ModelConfig) bool {
    return dsv41_source.hasVisionWeightsFromCatalog(catalog);
}

/// Zero-I/O peak attach bytes `B_attach` (`~595 MB` affine-8 including transient `aligner.w1` or
/// `~970 MB` `--vision-bf16`), `0` on TP follower ranks (`tp_vision_rank0_only = true`), or `null`
/// if vision weights are absent from `catalog`.
pub fn visionAttachBytes(catalog: *const catalog_mod.CheckpointCatalog, config: *const model.ModelConfig, vision_bf16: bool) ?u64 {
    if (!dsv41_source.hasVisionWeightsFromCatalog(catalog)) return null;
    if (config.tpSlicePlan() catch null) |pl| if (pl.rank > 0) return 0;
    return dsv41_source.visionAttachBytesFromCatalog(catalog, vision_bf16);
}

pub fn mediaBill(config: *const model.ModelConfig, _: u64, input_bytes: u64, rows: usize) ?u64 {
    const c = dsv41_config.ofPtr(config) orelse return null;
    if (c.vision == null) return null;
    const raw = std.mem.alignForward(u64, @max(@as(u64, rows) * c.dim * 2, 1), std.heap.page_size_min);
    return raw +| input_bytes;
}

pub fn claims(config: *const model.ModelConfig) bool {
    return arch_config.isOf(config, "dsv41") or dsv41_config.ofPtr(config) != null;
}

pub fn preproc(config: *const model.ModelConfig) chat.VisionPreproc {
    const c = dsv41_config.ofPtr(config) orelse return .{};
    const v = c.vision orelse return .{};
    return .{
        .mode = .dsv41,
        .patch = v.patch,
        .merge = v.downsample,
        .min_pixels = v.min_pixels,
        .max_tokens = v.max_tokens,
        .max_wh_ratio = v.max_wh_ratio,
    };
}

pub fn initTower(allocator: std.mem.Allocator, config: model.ModelConfig, weights: *model_weights.Weights) !Tower {
    return .{ .inner = try dsv41_vision.Dsv41Vision.init(allocator, config, weights) };
}

pub fn attachTower(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8, config: model.ModelConfig) !Tower {
    const res = try dsv41_vision.Dsv41Vision.attachDynamic(io, allocator, model_dir, config);
    return .{ .inner = res.tower, .owned_weights = res.owned_weights };
}

pub fn initDryTowerForPlan(allocator: std.mem.Allocator, config: model.ModelConfig) !Tower {
    return .{ .inner = try dsv41_vision.Dsv41Vision.initDryForPlan(allocator, config) };
}

fn processor(vp: chat.VisionPreproc) dsv41_vision.Processor {
    return .{ .patch = vp.patch, .downsample = vp.merge, .max_tokens = vp.max_tokens, .min_pixels = vp.min_pixels, .max_wh_ratio = vp.max_wh_ratio };
}

pub fn maxImagePatches(vp: chat.VisionPreproc) u64 {
    const merge: u64 = @max(vp.merge, 1);
    return merge *| merge *| @as(u64, vp.max_tokens -| 2);
}

/// A span never exceeds the processor's token budget, delimiters included.
pub fn maxImageRows(vp: chat.VisionPreproc) usize {
    return vp.max_tokens;
}

/// An image's span: its aligner cells, a newline per row, start and end.
pub fn imageRows(merge: u32, grid_h: u32, grid_w: u32) usize {
    return dsv41_vision.spanRows(grid_h, grid_w, merge);
}

pub fn planImage(vp: chat.VisionPreproc, src_w: u32, src_h: u32) ?arch_media.ImagePlan {
    const plan = dsv41_vision.planGrid(src_w, src_h, processor(vp)) orelse return null;
    return .{ .width = plan.w, .height = plan.h, .grid_h = plan.vit_h, .grid_w = plan.vit_w };
}

/// The release letterboxes into a canvas of whole patches.
pub fn decodeImage(allocator: std.mem.Allocator, rgb: []const u8, src_h: u32, src_w: u32, vp: chat.VisionPreproc) ?chat.ImageData {
    const rgb_pixels = std.math.mul(usize, src_h, src_w) catch return null;
    const rgb_len = std.math.mul(usize, rgb_pixels, 3) catch return null;
    if (rgb.len < rgb_len) return null;
    const pv = dsv41_vision.preprocess(allocator, rgb[0..rgb_len], src_h, src_w, processor(vp)) catch return null;
    log.info("  Decoded {d}x{d} image → deepseek grid {d}x{d} ({d} tokens, canvas {d}x{d})\n", .{ src_w, src_h, pv.grid_h, pv.grid_w, dsv41_vision.spanRows(pv.grid_h, pv.grid_w, vp.merge), pv.w, pv.h });
    return .{ .pixels = pv.bytes, .width = pv.w, .height = pv.h, .grid_h = pv.grid_h, .grid_w = pv.grid_w };
}

pub fn testConfig() model.ModelConfig {
    const a = if (@import("builtin").is_test) std.testing.allocator else std.heap.c_allocator;
    return model_parse.parseConfigFromJson(a, @import("dsv41_config.zig").release_config) catch unreachable;
}
