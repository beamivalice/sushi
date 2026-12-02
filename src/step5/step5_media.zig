//! Step-5-Preview media slot (`arch/media.zig` reads it): Perception Encoder ViT (`step5_vision.zig`),
//! 2-stage Conv2d 3x3 stride-2 downsamplers (`52x52 -> 169` overview tokens, `36x36 -> 81` crop tokens),
//! and `vit_large_projector`. Rows splice inside `step5_model.Model.VisionRows` at `<im_patch>`.
const std = @import("std");
const model = @import("../model.zig");
const model_weights = @import("../model_weights.zig");
const mlx = @import("../mlx.zig");
const chat = @import("../chat.zig");
const log = @import("../log.zig");
const Ops = @import("../mlx_ops.zig").Ops;
const vision_common = @import("../vision_common.zig");
const arch_media = @import("../arch/media.zig");
const step5_vision = @import("step5_vision.zig");
const step5_encode_plan = @import("step5_encode_plan.zig");

pub const mode = .step5;

pub const Tower = struct {
    tower: step5_vision.Tower,
    out_hidden: u32,

    pub fn deinit(self: *Tower) void {
        self.tower.deinit();
    }

    /// Step-5 runs every forward on the Sushi Cooler engine stream.
    pub fn ownStream(_: *const Tower) ?mlx.mlx_stream {
        return mlx.engine.stream();
    }

    /// A request's `Media`: its images' `rows` rows (`step5_encode_plan.makeMedia`).
    pub fn makeMedia(self: *Tower, rows: usize) !mlx.mlx_array {
        return step5_encode_plan.makeMedia(self.tower.v, rows);
    }

    /// Encodes one image from host CHW f32 bytes `[1, 3, grid_h * patch, grid_w * patch]` into `media` from `row0`
    /// on the load's planned wide arena (or directly on the pool when unplanned).
    pub fn encodeInto(self: *Tower, xfm: *@import("../trunk.zig").Trunk, media: *mlx.mlx_array, row0: usize, pixels: []const u8, grid_h: u32, grid_w: u32) !void {
        const m = xfm.arch_state.step5.model orelse return error.Step5ModelMissing;
        return step5_encode_plan.run(m.plans, &self.tower, media, row0, pixels, grid_h, grid_w);
    }

    /// Direct forward of `[1, 3, H, W]` or flat `[N, 3 * P * P]` float32 pixels -> `[1, rows, out_hidden]` BF16.
    pub fn forward(self: *Tower, patches: mlx.mlx_array, grid_h: u32, grid_w: u32) !mlx.mlx_array {
        var o: Ops = .{ .s = mlx.engine.stream() };
        defer o.deinit();
        const sh = mlx.getShape(patches);
        const h: c_int = @intCast(grid_h * self.tower.v.patch_size);
        const w: c_int = @intCast(grid_w * self.tower.v.patch_size);
        const c_in: c_int = @intCast(self.tower.v.num_channels);
        const pv = if (sh.len == 4) patches else try o.reshape(patches, &.{ 1, c_in, h, w });
        const rows = try self.tower.encodeImages(&o, pv, null);
        const out = try o.result(rows);
        errdefer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_array_eval(out));
        return out;
    }
};

pub fn claims(config: *const model.ModelConfig) bool {
    const c = config.step5 orelse return false;
    return c.vision_config != null;
}

pub fn preproc(config: *const model.ModelConfig) chat.VisionPreproc {
    const v = (config.step5 orelse return .{}).vision_config orelse return .{};
    const px = v.image_size * v.image_size;
    return .{
        .mode = .step5,
        .patch = v.patch_size,
        .tps = 1,
        .merge = 4,
        .min_pixels = px,
        .max_pixels = px,
    };
}

pub fn initTower(allocator: std.mem.Allocator, config: model.ModelConfig, weights: *model_weights.Weights) !Tower {
    const v = (config.step5 orelse return error.MissingVisionWeights).vision_config orelse return error.MissingVisionWeights;
    if (weights.get("vision_model.conv1.weight") == null) return error.MissingVisionWeights;
    var tower = try step5_vision.Tower.init(allocator, v, weights);
    errdefer tower.deinit();
    try tower.warmEngine();
    log.info("Vision encoder: Step-5 Perception ViT (depth={d}, width={d}, heads={d}, patch={d}, image_size={d}, out_hidden={d})\n", .{
        v.layers, v.width, v.heads, v.patch_size, v.image_size, v.out_hidden,
    });
    return .{ .tower = tower, .out_hidden = v.out_hidden };
}

/// Conservative peak scratch estimate for one ViT encode of `patches` patches (unplanned/admission fallback).
pub fn scratchBytes(config: *const model.ModelConfig, patches: u64) u64 {
    const v = (config.step5 orelse return 0).vision_config orelse return 0;
    if (patches == 0) return 0;
    const d: u64 = v.width;
    const h: u64 = v.heads;
    const mlp: u64 = v.mlp_inter;
    const q_rows: u64 = @min(patches, step5_vision.attn_query_rows);
    const qkv_bytes = patches * d * 3 * 2 * 2;
    const attn_bytes = h * q_rows * patches * 4 * 2;
    const mlp_bytes = patches * mlp * 2 * 2;
    return @max(qkv_bytes + attn_bytes, mlp_bytes) + @import("../bills_policy.zig").BILL_MARGIN_BYTES;
}

/// Request's encode bill (`arch/media.zig` `mediaBill`): its `Media` buffer plus host pixel uploads.
pub fn mediaBill(config: *const model.ModelConfig, _: u64, input_bytes: u64, rows: usize) u64 {
    const v = (config.step5 orelse return 0).vision_config orelse return 0;
    return step5_encode_plan.mediaBytes(v, rows) +| input_bytes;
}

fn squareSide(vp: chat.VisionPreproc) u32 {
    if (vp.patch == 0) return 0;
    const px = if (vp.max_pixels > 0) vp.max_pixels else @as(u32, 728 * 728);
    const raw = std.math.sqrt(px);
    return @max(vp.patch, (raw / vp.patch) * vp.patch);
}

pub fn maxImagePatches(vp: chat.VisionPreproc) u64 {
    const side = squareSide(vp);
    if (side == 0 or vp.patch == 0) return 0;
    const g: u64 = side / vp.patch;
    return g * g;
}

pub fn maxImageRows(vp: chat.VisionPreproc) usize {
    const side = squareSide(vp);
    if (side == 0 or vp.patch == 0) return 0;
    const g: u32 = side / vp.patch;
    return step5_vision.Tower.rowsOf(g, g);
}

pub fn imageRows(_: u32, grid_h: u32, grid_w: u32) usize {
    return step5_vision.Tower.rowsOf(grid_h, grid_w);
}

pub fn planImage(vp: chat.VisionPreproc, src_w: u32, src_h: u32) ?arch_media.ImagePlan {
    if (vp.patch == 0 or src_w == 0 or src_h == 0) return null;
    const side = squareSide(vp);
    if (side == 0) return null;
    const g = side / vp.patch;
    return .{ .width = side, .height = side, .grid_h = g, .grid_w = g };
}

/// Resizes an RGB8 image to Step-5's fixed overview square (`image_size x image_size`, bicubic, mean=0.5, std=0.5)
/// in contiguous CHW float32 layout (`[3, H, W]`).
pub fn decodeImage(allocator: std.mem.Allocator, rgb: []const u8, src_h: u32, src_w: u32, vp: chat.VisionPreproc) ?chat.ImageData {
    const plan = planImage(vp, src_w, src_h) orelse return null;
    const h: usize = plan.height;
    const w: usize = plan.width;
    const chw = allocator.alloc(f32, 3 * h * w) catch return null;
    defer allocator.free(chw);
    vision_common.resizeRgbNormalizedChw(allocator, chw, rgb[0 .. @as(usize, src_h) * src_w * 3], src_h, src_w, plan.height, plan.width, .bicubic) catch return null;
    const bytes = allocator.alloc(u8, chw.len * @sizeOf(f32)) catch return null;
    @memcpy(bytes, std.mem.sliceAsBytes(chw));
    log.info("  Decoded {d}x{d} image → step5 grid {d}x{d} ({d} tokens)\n", .{
        src_w, src_h, plan.grid_h, plan.grid_w, imageRows(vp.merge, plan.grid_h, plan.grid_w),
    });
    return .{ .pixels = bytes, .width = plan.width, .height = plan.height, .grid_h = plan.grid_h, .grid_w = plan.grid_w };
}
