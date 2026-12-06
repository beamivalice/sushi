//! Unlimited-SVG media slot (`arch/media.zig` reads it):
//! - Aspect-preserving Pillow-exact `ImageOps.pad(..., (2048, 2048), BICUBIC, color=(127,127,127))`
//! - Bypasses `vision_common.ENGINE_MAX_PIXELS` (`1536^2`) clamp cleanly because DeepEncoder Q-tiles global SDPA
//! - Runs `DeepEncoder` (`SAM ViT-B -> CLIP-L -> Linear Projector -> 1057 x 1280` BF16 soft tokens)
const std = @import("std");
const mlx = @import("../mlx.zig");
const chat = @import("../chat.zig");
const log = @import("../log.zig");
const model = @import("../model.zig");
const model_weights = @import("../model_weights.zig");
const vision_common = @import("../vision_common.zig");
const arch_media = @import("../arch/media.zig");
const cfg_mod = @import("unlimited_svg_config.zig");
const deepencoder = @import("deepencoder.zig");

pub const mode = .unlimited_svg;

pub const Tower = struct {
    enc: deepencoder.DeepEncoder,

    pub fn deinit(self: *Tower) void {
        self.enc.deinit();
    }

    /// Takes flat `[16384, 768]` or `[1, 2048, 2048, 3]` float32 NHWC pixels normalized to `[-1, 1]`
    /// and returns `[1, 1057, 1280]` BF16 visual embeddings.
    pub fn forward(self: *Tower, patches: mlx.mlx_array, grid_h: u32, grid_w: u32) !mlx.mlx_array {
        const side_h: c_int = @intCast(grid_h * self.enc.cfg.sam_patch_size);
        const side_w: c_int = @intCast(grid_w * self.enc.cfg.sam_patch_size);
        var img = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(img);
        try mlx.check(mlx.mlx_reshape(&img, patches, &[_]c_int{ 1, side_h, side_w, 3 }, 4, self.enc.s));
        return self.enc.encode(img);
    }
};

pub fn claims(config: *const model.ModelConfig) bool {
    return config.unlimited_svg != null;
}

pub fn preproc(config: *const model.ModelConfig) chat.VisionPreproc {
    const c = config.unlimited_svg orelse cfg_mod.Config{};
    const px = c.image_size * c.image_size;
    return .{
        .mode = .unlimited_svg,
        .patch = c.sam_patch_size,
        .tps = 1,
        .merge = 4,
        .min_pixels = px,
        .max_pixels = px,
    };
}

pub fn initTower(allocator: std.mem.Allocator, config: model.ModelConfig, weights: *model_weights.Weights) !Tower {
    const c = config.unlimited_svg orelse return error.MissingVisionWeights;
    if (weights.get("model.sam_model.patch_embed.proj.weight") == null) return error.MissingVisionWeights;
    const enc = try deepencoder.DeepEncoder.init(allocator, c, weights, mlx.gpuStream());
    log.info("Vision encoder: Unlimited-SVG DeepEncoder (SAM ViT-B 12L + CLIP-L 24L, canvas={d}x{d}, tokens={d})\n", .{
        c.image_size, c.image_size, c.imageTokenCount(),
    });
    return .{ .enc = enc };
}

/// Peak GPU scratch for one Q-tiled 2048x2048 DeepEncoder pass (`GLOBAL_Q_ROWS=16` -> 768 MiB bias + 128 MiB QKV/rel).
pub fn scratchBytes(_: *const model.ModelConfig, patches: u64) u64 {
    if (patches == 0) return 0;
    return 896 * 1024 * 1024 + @import("../bills_policy.zig").BILL_MARGIN_BYTES;
}

pub fn maxImagePatches(vp: chat.VisionPreproc) u64 {
    const side: u64 = if (vp.max_pixels > 0) std.math.sqrt(vp.max_pixels) else 2048;
    const p: u64 = @max(vp.patch, 1);
    const g = side / p;
    return g * g;
}

pub fn maxImageRows(vp: chat.VisionPreproc) usize {
    const side: usize = if (vp.max_pixels > 0) std.math.sqrt(vp.max_pixels) else 2048;
    const p: usize = @max(vp.patch, 1);
    const m: usize = @max(vp.merge, 1);
    const g = (side / p) / m;
    return g * (g + 1) + 1;
}

pub fn imageRows(merge: u32, grid_h: u32, grid_w: u32) usize {
    const m = @max(merge, 1);
    const gh: usize = grid_h / m;
    const gw: usize = grid_w / m;
    return gh * (gw + 1) + 1;
}

pub fn planImage(vp: chat.VisionPreproc, src_w: u32, src_h: u32) ?arch_media.ImagePlan {
    if (src_w == 0 or src_h == 0 or vp.patch == 0) return null;
    const side: u32 = if (vp.max_pixels > 0) @intCast(std.math.sqrt(vp.max_pixels)) else 2048;
    return .{
        .width = side,
        .height = side,
        .grid_h = side / vp.patch,
        .grid_w = side / vp.patch,
    };
}

/// Resizes interleaved RGB8 `[src_h, src_w, 3]` onto gray `(127, 127, 127)` `side x side` canvas
/// matching Pillow's `ImageOps.pad(..., (2048, 2048), method=BICUBIC, color=(127, 127, 127))`,
/// then normalizes to float32 NHWC `[-1, 1]` (`(v / 255.0 - 0.5) / 0.5`).
pub fn decodeImage(allocator: std.mem.Allocator, rgb: []const u8, src_h: u32, src_w: u32, vp: chat.VisionPreproc) ?chat.ImageData {
    if (src_h == 0 or src_w == 0 or vp.patch == 0) return null;
    const side: u32 = if (vp.max_pixels > 0) @intCast(std.math.sqrt(vp.max_pixels)) else 2048;
    const geom = cfg_mod.computeCanvasGeometry(src_w, src_h, side);

    const resized = vision_common.resizeRgbU8(allocator, rgb, src_h, src_w, geom.content_h, geom.content_w, .bicubic) catch return null;
    defer allocator.free(resized);

    const n_elems: usize = @as(usize, side) * side * 3;
    const out_bytes = allocator.alloc(u8, n_elems * @sizeOf(f32)) catch return null;

    // Fill background with gray 127 normalized: (127 / 255.0 - 0.5) / 0.5 = 127.0 / 127.5 - 1.0
    // Write via unaligned-safe 4-byte copies so `out_bytes` keeps `[]u8` alignment for `allocator.free`.
    const bg_val: f32 = @as(f32, 127.0) / 127.5 - 1.0;
    const bg_bytes: [4]u8 = @bitCast(bg_val);
    for (0..n_elems) |k| {
        out_bytes[k * 4 ..][0..4].* = bg_bytes;
    }

    // Paste resized content centered at (pad_x, pad_y) in NHWC float32 layout.
    const cw: usize = geom.content_w;
    const ch: usize = geom.content_h;
    const px: usize = geom.pad_x;
    const py: usize = geom.pad_y;
    const s_u: usize = side;
    for (0..ch) |y| {
        const src_row = resized[y * cw * 3 ..][0 .. cw * 3];
        const dst_off = ((py + y) * s_u + px) * 3;
        for (0 .. cw * 3) |i| {
            const v: f32 = @as(f32, @floatFromInt(src_row[i])) / 127.5 - 1.0;
            out_bytes[(dst_off + i) * 4 ..][0..4].* = @bitCast(v);
        }
    }

    return .{
        .pixels = out_bytes,
        .width = side,
        .height = side,
        .grid_h = side / vp.patch,
        .grid_w = side / vp.patch,
    };
}

/// Unused for Unlimited-SVG (images go through `decodeImage`, video is unsupported); present for `arch/media.zig`.
pub fn normalizeChw(_: std.mem.Allocator, _: chat.VisionPreproc, _: []f32, _: []const u8, _: u32, _: u32, _: u32, _: u32, _: u32) !void {
    return error.MediaLayoutUnsupported;
}
