//! Step-5-Preview media slot (`arch/media.zig` reads it): Perception Encoder ViT (`step5_vision.zig`),
//! 2-stage Conv2d 3x3 stride-2 downsamplers (`52x52 -> 169` overview tokens, `36x36 -> 81` crop tokens),
//! and `vit_large_projector`. Matches upstream Step-5 / Step3p7 / Step3VL image preprocessing:
//! sliding-window local crops (`504x504` -> 81 tokens) before the global overview (`728x728` -> 169 tokens),
//! bilinear resampling, OpenAI CLIP normalization, and `<patch_start>`/`<patch_end>`/`<patch_newline>` +
//! `<im_start>`/`<im_end>` delimiters around `<im_patch>` (`128001`). Rows splice inside `step5_model.Model.VisionRows`.
const std = @import("std");
const model = @import("../model.zig");
const model_parse = @import("../model_parse.zig");
const model_weights = @import("../model_weights.zig");
const mlx = @import("../mlx.zig");
const chat = @import("../chat.zig");
const log = @import("../log.zig");
const Ops = @import("../mlx_ops.zig").Ops;
const vision_common = @import("../vision_common.zig");
const arch_media = @import("../arch/media.zig");
const tokenizer_mod = @import("../text/tokenizer.zig");
const step5_vision = @import("step5_vision.zig");
const step5_encode_plan = @import("step5_encode_plan.zig");
const step5_fixtures = @import("step5_fixtures.zig");

pub const mode = .step5;

/// Longest side ceiling before sliding-window crop planning (`Step3p7ImageProcessor.max_image_size` / `MAX_IMAGE_SIZE`).
pub const max_image_size: u32 = 3024;

/// OpenAI CLIP channel mean and standard deviation (`Step3p7ImageProcessor` / `Step3VisionProcessor`).
pub const clip_mean = [3]f32{ 0.48145466, 0.4578275, 0.40821073 };
pub const clip_std = [3]f32{ 0.26862954, 0.26130258, 0.27577711 };

/// Internal lazy tile payload tag: 8-byte magic + little-endian `(width, height)` + packed RGB8 bytes.
const tile_magic = "S5RGB8\x00\x01";
const tile_header_len: usize = 16;

/// Sliding-window crop layout matching `Step3p7ImageProcessor._plan_patches` (`image_processing_step3p7.py:78-140`).
pub const PatchPlan = struct {
    needs_square_pad: bool = false,
    global_w: u32 = 0,
    global_h: u32 = 0,
    crop_w: u32 = 0,
    crop_h: u32 = 0,
    window_size: u32 = 0,
    num_patches_x: u32 = 0,
    num_patches_y: u32 = 0,

    pub fn numPatches(self: PatchPlan) u32 {
        return self.num_patches_x * self.num_patches_y;
    }

    pub fn numNewlines(self: PatchPlan) u32 {
        return if (self.num_patches_x > 0 and self.num_patches_y > 1) self.num_patches_y - 1 else 0;
    }
};

/// One preprocessed RGB8 tile (either a local crop at `crop_side x crop_side` or the overview at `image_size x image_size`).
pub const TileRgb = struct {
    rgb: []u8,
    width: u32,
    height: u32,
    grid_h: u32,
    grid_w: u32,
};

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

    /// Encodes one image tile from host CHW f32 bytes `[1, 3, grid_h * patch, grid_w * patch]` into `media` from `row0`
    /// on the load's planned wide arena (or directly on the pool when unplanned).
    pub fn encodeInto(self: *Tower, xfm: *@import("../trunk.zig").Trunk, media: *mlx.mlx_array, row0: usize, pixels: []const u8, grid_h: u32, grid_w: u32) !void {
        const m = xfm.arch_state.step5.model orelse return error.Step5ModelMissing;
        return step5_encode_plan.run(m.plans, &self.tower, media, row0, pixels, grid_h, grid_w);
    }

    /// Direct forward of `[1, 3, H, W]` or flat `[N, 3 * P * P]` float32 pixels -> `[1, rows, out_hidden]` BF16.
    pub fn forward(self: *Tower, patches: mlx.mlx_array, grid_h: u32, grid_w: u32) !mlx.mlx_array {
        const scope = mlx.engine.enter(mlx.engine.stream());
        defer scope.end();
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

    /// Direct forward of `grid_t` overview video frames `[grid_t, 3, H, W]` or flat `[grid_t * grid_h * grid_w, 3 * P * P]`
    /// float32 pixels -> `[1, grid_t * rows, out_hidden]` BF16.
    pub fn forwardVideo(self: *Tower, patches: mlx.mlx_array, grid_t: u32, grid_h: u32, grid_w: u32) !mlx.mlx_array {
        if (grid_t == 0) return error.Step5VisionShape;
        const scope = mlx.engine.enter(mlx.engine.stream());
        defer scope.end();
        var o: Ops = .{ .s = mlx.engine.stream() };
        defer o.deinit();
        const sh = mlx.getShape(patches);
        const t_in: c_int = @intCast(grid_t);
        const h: c_int = @intCast(grid_h * self.tower.v.patch_size);
        const w: c_int = @intCast(grid_w * self.tower.v.patch_size);
        const c_in: c_int = @intCast(self.tower.v.num_channels);
        const pv = if (sh.len == 4) patches else try o.reshape(patches, &.{ t_in, c_in, h, w });
        const rows = try self.tower.encodeImages(&o, pv, null);
        const rsh = mlx.getShape(rows);
        const flat = try o.reshape(rows, &.{ 1, rsh[0] * rsh[1], rsh[2] });
        const out = try o.result(flat);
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
    const px = std.math.mul(u32, v.image_size, v.image_size) catch return .{};
    return .{
        .mode = .step5,
        .patch = v.patch_size,
        .tps = 1,
        .merge = v.downsampler_stride,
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
    return @max(qkv_bytes + attn_bytes, mlp_bytes) + @import("../billing/policy.zig").BILL_MARGIN_BYTES;
}

/// Request's encode bill (`arch/media.zig` `mediaBill`): its `Media` buffer plus host pixel uploads.
pub fn mediaBill(config: *const model.ModelConfig, _: u64, input_bytes: u64, rows: usize) u64 {
    const v = (config.step5 orelse return 0).vision_config orelse return 0;
    return step5_encode_plan.mediaBytes(v, rows) +| input_bytes;
}

fn squareSide(vp: chat.VisionPreproc) u32 {
    if (vp.patch == 0 or vp.max_pixels == 0) return 0;
    const raw = std.math.sqrt(vp.max_pixels);
    if (raw < vp.patch) return 0;
    return (raw / vp.patch) * vp.patch;
}

/// Pixel side of one local crop tile (`504` on release `728/14=52`, `56` on tiny `112/14=8`).
pub fn cropSide(vp: chat.VisionPreproc) u32 {
    const side = squareSide(vp);
    if (side == 0 or vp.patch == 0) return 0;
    return step5_vision.cropGrid(side / vp.patch) * vp.patch;
}

pub fn maxImagePatches(vp: chat.VisionPreproc) u64 {
    const side = squareSide(vp);
    if (side == 0 or vp.patch == 0) return 0;
    const g: u64 = side / vp.patch;
    return g * g;
}

pub fn maxImageRows(vp: chat.VisionPreproc) usize {
    const side = squareSide(vp);
    const cs = cropSide(vp);
    if (side == 0 or cs == 0 or vp.patch == 0) return 0;
    const base_g: u32 = side / vp.patch;
    const crop_g: u32 = cs / vp.patch;
    const max_patches = maxPatchesFor(side, cs);
    return @as(usize, @intCast(max_patches)) * step5_vision.Tower.rowsOf(crop_g, crop_g) + step5_vision.Tower.rowsOf(base_g, base_g);
}

pub fn plannedImageRows(vp: chat.VisionPreproc, im: chat.ImageData) usize {
    const side = squareSide(vp);
    const cs = cropSide(vp);
    if (side == 0 or cs == 0 or vp.patch == 0) return 0;
    const base_g: u32 = side / vp.patch;
    const crop_g: u32 = cs / vp.patch;
    const plan = planPatchesWithDetail(im.width, im.height, side, cs, im.detail);
    return @as(usize, plan.numPatches()) * step5_vision.Tower.rowsOf(crop_g, crop_g) + step5_vision.Tower.rowsOf(base_g, base_g);
}

fn maxPatchesFor(image_size: u32, crop_side: u32) u64 {
    if (image_size == 0 or crop_side == 0) return 0;
    const cs: u64 = crop_side;
    const axis = @max(@as(u64, 1), @as(u64, max_image_size) / cs + @intFromBool(5 * (@as(u64, max_image_size) % cs) > cs));
    return axis * axis;
}

pub fn imageRows(_: u32, grid_h: u32, grid_w: u32) usize {
    return step5_vision.Tower.rowsOf(grid_h, grid_w);
}

/// Every sampled video frame on Step-5 resizes to the fixed global overview square (`728x728`, no sub-crops).
pub fn videoResize(vp: chat.VisionPreproc, frames: u32, first_h: u32, first_w: u32, factor: u32) ?vision_common.Resized {
    _ = .{ first_h, first_w, factor };
    if (frames == 0) return null;
    const side = squareSide(vp);
    if (side == 0) return null;
    return .{ .h = side, .w = side };
}

/// Resizes one video frame (`rgb`, `[src_h, src_w, 3]`) into Step-5's global overview square (`dst_h x dst_w`,
/// bilinear, OpenAI CLIP mean/std) in contiguous CHW float32 layout (`[3, dst_h, dst_w]`).
pub fn normalizeChw(
    allocator: std.mem.Allocator,
    vp: chat.VisionPreproc,
    dst: []f32,
    rgb: []const u8,
    src_h: u32,
    src_w: u32,
    dst_h: u32,
    dst_w: u32,
    frames: u32,
) !void {
    _ = frames;
    if (src_h == 0 or src_w == 0 or dst_h == 0 or dst_w == 0 or dst_h != dst_w) return error.InvalidImageDimensions;
    const src_plane = std.math.mul(usize, src_h, src_w) catch return error.InvalidImageDimensions;
    const need_rgb = std.math.mul(usize, src_plane, 3) catch return error.InvalidImageDimensions;
    if (rgb.len != need_rgb) return error.InvalidImageBuffer;
    const dst_plane = std.math.mul(usize, dst_h, dst_w) catch return error.InvalidImageDimensions;
    const need_dst = std.math.mul(usize, dst_plane, 3) catch return error.InvalidImageDimensions;
    if (dst.len != need_dst) return error.InvalidImageBuffer;

    const cs = cropSide(vp);
    const plan = planPatchesWithDetail(src_w, src_h, dst_w, if (cs > 0) cs else dst_w, .low);
    var padded_owned: ?[]u8 = null;
    defer if (padded_owned) |buf| allocator.free(buf);
    var cur_w: u32 = src_w;
    var cur_h: u32 = src_h;
    const padded: []const u8 = if (plan.needs_square_pad) blk: {
        const p = try squarePadRgb(allocator, rgb, src_h, src_w);
        padded_owned = p.pixels;
        cur_w = p.side;
        cur_h = p.side;
        break :blk p.pixels;
    } else rgb;

    const ov_rgb = try buildOverviewRgb(allocator, padded, cur_h, cur_w, plan, dst_w);
    defer allocator.free(ov_rgb);
    normalizeClipChw(dst, ov_rgb, dst_h, dst_w);
}

/// Expands one video placeholder into `video.grid_t` global overview frames in prompt order:
/// `<im_start> + ov_rows * <im_patch> + <im_end>` per frame (no sub-crops).
pub fn expandVideo(
    allocator: std.mem.Allocator,
    out: *std.ArrayList(u32),
    config: *const model.ModelConfig,
    tokenizer: ?*const tokenizer_mod.Tokenizer,
    video: chat.VideoData,
    rows: usize,
) !void {
    const c = config.step5 orelse return error.MediaLayoutUnsupported;
    const tok = tokenizer orelse return error.MediaLayoutUnsupported;
    if (video.grid_t == 0) return error.MediaLayoutUnsupported;
    const ov_rows = step5_vision.Tower.rowsOf(video.grid_h, video.grid_w);
    if (ov_rows != c.image_token_len or rows != @as(usize, video.grid_t) * ov_rows) return error.MediaLayoutUnsupported;
    const im_start = validSpecial(tok, "<im_start>", c.vocab_size) orelse return error.MediaLayoutUnsupported;
    const im_end = validSpecial(tok, "<im_end>", c.vocab_size) orelse return error.MediaLayoutUnsupported;
    for (0..video.grid_t) |_| {
        try out.append(allocator, im_start);
        try out.appendNTimes(allocator, c.image_token_id, ov_rows);
        try out.append(allocator, im_end);
    }
}

/// Plans Step-5's sliding-window local crop layout for an image of `(src_w, src_h)` pixels.
pub fn planPatches(src_w: u32, src_h: u32, image_size: u32, crop_side: u32) PatchPlan {
    return planPatchesWithDetail(src_w, src_h, image_size, crop_side, .auto);
}

/// Plans Step-5's sliding-window local crop layout honoring `detail`: `.low` emits only the global overview
/// (`num_patches_x = 0, num_patches_y = 0`), while `.high` and `.auto` use full sliding-window local crops.
pub fn planPatchesWithDetail(src_w: u32, src_h: u32, image_size: u32, crop_side: u32, detail: chat.ImageDetail) PatchPlan {
    if (src_w == 0 or src_h == 0 or image_size == 0 or crop_side == 0) return .{};

    var w: u64 = src_w;
    var h: u64 = src_h;
    const min_s = @min(w, h);
    const max_s = @max(w, h);
    const needs_square_pad = min_s < 32 and max_s > 4 * min_s;
    if (needs_square_pad) {
        w = max_s;
        h = max_s;
    }
    const after_pad_max = @max(w, h);
    if (after_pad_max > max_image_size) {
        const scale = @as(f64, @floatFromInt(max_image_size)) / @as(f64, @floatFromInt(after_pad_max));
        w = @max(@as(u64, 1), @as(u64, @intFromFloat(@as(f64, @floatFromInt(w)) * scale)));
        h = @max(@as(u64, 1), @as(u64, @intFromFloat(@as(f64, @floatFromInt(h)) * scale)));
    }

    if (detail == .low) {
        return .{
            .needs_square_pad = needs_square_pad,
            .global_w = @intCast(w),
            .global_h = @intCast(h),
            .crop_w = @intCast(w),
            .crop_h = @intCast(h),
            .window_size = 0,
            .num_patches_x = 0,
            .num_patches_y = 0,
        };
    }

    const short_s = @min(w, h);
    const long_s = @max(w, h);
    var window_u64: u64 = if (long_s <= image_size)
        (if (2 * long_s > 3 * short_s) short_s else 0)
    else if (long_s > 4 * short_s)
        @min(short_s, crop_side)
    else
        crop_side;

    const max_patches = maxPatchesFor(image_size, crop_side);
    if (window_u64 == 0 or max_patches == 0) {
        return .{
            .needs_square_pad = needs_square_pad,
            .global_w = @intCast(w),
            .global_h = @intCast(h),
            .crop_w = @intCast(w),
            .crop_h = @intCast(h),
            .window_size = 0,
            .num_patches_x = 0,
            .num_patches_y = 0,
        };
    }

    if (window_u64 < crop_side) {
        const min_win = std.math.divCeil(u64, 5 * long_s, 5 * max_patches + 1) catch crop_side;
        if (min_win > window_u64) window_u64 = @min(@as(u64, crop_side), min_win);
    }

    const cw: u64 = if (w >= window_u64)
        window_u64 * (w / window_u64 + @intFromBool(5 * (w % window_u64) > window_u64))
    else
        w;
    const ch: u64 = if (h >= window_u64)
        window_u64 * (h / window_u64 + @intFromBool(5 * (h % window_u64) > window_u64))
    else
        h;
    const nx: u32 = @intCast(@max(@as(u64, 1), cw / window_u64));
    const ny: u32 = @intCast(@max(@as(u64, 1), ch / window_u64));
    std.debug.assert(@as(u64, nx) * ny <= max_patches);

    return .{
        .needs_square_pad = needs_square_pad,
        .global_w = @intCast(w),
        .global_h = @intCast(h),
        .crop_w = @intCast(cw),
        .crop_h = @intCast(ch),
        .window_size = @intCast(window_u64),
        .num_patches_x = nx,
        .num_patches_y = ny,
    };
}

/// Preserves source dimensions `(src_w, src_h)` in `width`/`height` so `expandImage` and `prepareImageTiles`
/// can plan local crops directly from the header without decoding pixels upfront.
pub fn planImage(vp: chat.VisionPreproc, src_w: u32, src_h: u32) ?arch_media.ImagePlan {
    if (vp.patch == 0 or src_w == 0 or src_h == 0) return null;
    const side = squareSide(vp);
    if (side == 0) return null;
    const g = side / vp.patch;
    return .{ .width = src_w, .height = src_h, .grid_h = g, .grid_w = g };
}

fn validSpecial(tok: *const tokenizer_mod.Tokenizer, name: []const u8, vocab_size: u32) ?u32 {
    const id = tok.specialTokenId(name) orelse return null;
    return if (id < vocab_size) id else null;
}

/// Expands one `<im_patch>` placeholder into Step-5's upstream layout (`Step3p7Processor` / `Step3VLProcessor`):
/// local crops (`<patch_start> + crop_rows*<im_patch> + <patch_end>` + `<patch_newline>` between rows) first,
/// followed by the global overview (`<im_start> + ov_rows*<im_patch> + <im_end>`).
/// Appends one `PlacedMedia` entry per tile (`n_crops + 1` entries) and returns total visual `<im_patch>` rows.
pub fn expandImage(
    allocator: std.mem.Allocator,
    out: *std.ArrayList(u32),
    items: anytype,
    config: *const model.ModelConfig,
    tokenizer: ?*const tokenizer_mod.Tokenizer,
    im: chat.ImageData,
    token: u32,
) !usize {
    const c = config.step5 orelse return error.MediaLayoutUnsupported;
    const v = c.vision_config orelse return error.MediaLayoutUnsupported;
    const tok = tokenizer orelse return error.MediaLayoutUnsupported;
    const base = v.baseGrid();
    const crop_g = step5_vision.cropGrid(base);
    const ov_rows = step5_vision.Tower.rowsOf(base, base);
    const crop_rows = step5_vision.Tower.rowsOf(crop_g, crop_g);
    if (ov_rows != c.image_token_len) return error.MediaLayoutUnsupported;

    const plan = planPatchesWithDetail(im.width, im.height, v.image_size, crop_g * v.patch_size, im.detail);
    const n_crops = plan.numPatches();
    if (n_crops > 0 and crop_rows != c.patch_token_len) return error.MediaLayoutUnsupported;

    const im_start = validSpecial(tok, "<im_start>", c.vocab_size) orelse return error.MediaLayoutUnsupported;
    const im_end = validSpecial(tok, "<im_end>", c.vocab_size) orelse return error.MediaLayoutUnsupported;

    if (n_crops > 0) {
        const patch_start = validSpecial(tok, "<patch_start>", c.vocab_size) orelse return error.MediaLayoutUnsupported;
        const patch_end = validSpecial(tok, "<patch_end>", c.vocab_size) orelse return error.MediaLayoutUnsupported;
        const patch_newline: u32 = if (plan.num_patches_y > 1)
            (validSpecial(tok, "<patch_newline>", c.vocab_size) orelse return error.MediaLayoutUnsupported)
        else
            0;
        for (0..plan.num_patches_y) |row| {
            for (0..plan.num_patches_x) |col| {
                try out.append(allocator, patch_start);
                try items.append(allocator, .{ .kind = .image, .start = out.items.len, .rows = crop_rows, .token_len = crop_rows });
                try out.appendNTimes(allocator, token, crop_rows);
                try out.append(allocator, patch_end);
                if (col + 1 == plan.num_patches_x and row + 1 < plan.num_patches_y) {
                    try out.append(allocator, patch_newline);
                }
            }
        }
    }

    try out.append(allocator, im_start);
    try items.append(allocator, .{ .kind = .image, .start = out.items.len, .rows = ov_rows, .token_len = ov_rows });
    try out.appendNTimes(allocator, token, ov_rows);
    try out.append(allocator, im_end);

    return @as(usize, n_crops) * crop_rows + ov_rows;
}

/// Whether `im` produces local crop tiles in addition to its overview.
pub fn needsTileExpansion(vp: chat.VisionPreproc, im: chat.ImageData) bool {
    if (im.detail == .low) return false;
    const side = squareSide(vp);
    const cs = cropSide(vp);
    if (side == 0 or cs == 0) return false;
    return planPatchesWithDetail(im.width, im.height, side, cs, im.detail).numPatches() > 0;
}

/// Converts packed RGB8 `[H, W, 3]` into float32 CHW `[3, H, W]` with OpenAI CLIP normalization.
pub fn normalizeClipChw(dst: []f32, rgb: []const u8, h: u32, w: u32) void {
    const plane: usize = @as(usize, h) * w;
    std.debug.assert(rgb.len == plane * 3);
    std.debug.assert(dst.len == plane * 3);
    vision_common.normalizeRgbU8ToChw(dst, rgb, clip_mean, clip_std);
}

const PaddedRgb = struct {
    pixels: []u8,
    side: u32,
};

fn squarePadRgb(allocator: std.mem.Allocator, rgb: []const u8, src_h: u32, src_w: u32) !PaddedRgb {
    const max_s: u32 = @max(src_h, src_w);
    var work_owned: ?[]u8 = null;
    defer if (work_owned) |buf| allocator.free(buf);
    var work_rgb: []const u8 = rgb;
    var work_h: u32 = src_h;
    var work_w: u32 = src_w;
    if (max_s > max_image_size) {
        const scale = @as(f64, @floatFromInt(max_image_size)) / @as(f64, @floatFromInt(max_s));
        work_w = if (src_w == max_s) max_image_size else @max(@as(u32, 1), @as(u32, @intFromFloat(@as(f64, @floatFromInt(src_w)) * scale)));
        work_h = if (src_h == max_s) max_image_size else @max(@as(u32, 1), @as(u32, @intFromFloat(@as(f64, @floatFromInt(src_h)) * scale)));
        const resized = try vision_common.resizeRgbU8(allocator, rgb, src_h, src_w, work_h, work_w, .bilinear);
        work_owned = resized;
        work_rgb = resized;
    }
    const side_u32: u32 = @max(work_h, work_w);
    const side: usize = side_u32;
    const total = try std.math.mul(usize, try std.math.mul(usize, side, side), 3);
    const out = try allocator.alloc(u8, total);
    @memset(out, 0);
    const row_bytes = @as(usize, work_w) * 3;
    const dst_stride = side * 3;
    for (0..work_h) |y| {
        @memcpy(out[y * dst_stride ..][0..row_bytes], work_rgb[y * row_bytes ..][0..row_bytes]);
    }
    return .{ .pixels = out, .side = side_u32 };
}

fn cropRectRgb(allocator: std.mem.Allocator, rgb: []const u8, img_w: u32, y0: u32, x0: u32, th: u32, tw: u32) ![]u8 {
    const total = try std.math.mul(usize, try std.math.mul(usize, th, tw), 3);
    const out = try allocator.alloc(u8, total);
    const src_stride = @as(usize, img_w) * 3;
    const dst_stride = @as(usize, tw) * 3;
    const x_off = @as(usize, x0) * 3;
    for (0..th) |dy| {
        const src_row = (@as(usize, y0) + dy) * src_stride + x_off;
        @memcpy(out[dy * dst_stride ..][0..dst_stride], rgb[src_row..][0..dst_stride]);
    }
    return out;
}

fn buildOverviewRgb(
    allocator: std.mem.Allocator,
    padded: []const u8,
    cur_h: u32,
    cur_w: u32,
    plan: PatchPlan,
    side: u32,
) ![]u8 {
    var global_owned: ?[]u8 = null;
    defer if (global_owned) |buf| allocator.free(buf);
    const global_rgb: []const u8 = if (plan.global_w != cur_w or plan.global_h != cur_h) blk: {
        const g = try vision_common.resizeRgbU8(allocator, padded, cur_h, cur_w, plan.global_h, plan.global_w, .bilinear);
        global_owned = g;
        break :blk g;
    } else padded;

    if (plan.global_w == side and plan.global_h == side) {
        if (global_owned) |buf| {
            global_owned = null;
            return buf;
        }
        return allocator.dupe(u8, global_rgb);
    }
    return vision_common.resizeRgbU8(allocator, global_rgb, plan.global_h, plan.global_w, side, side, .bilinear);
}

/// Builds every RGB8 tile for one image in upstream order: `numPatches()` local crops (`crop_side x crop_side`)
/// followed by the global overview (`image_size x image_size`). Caller owns each `tile.rgb` and the returned slice.
pub fn buildTilesRgb(
    allocator: std.mem.Allocator,
    rgb: []const u8,
    src_h: u32,
    src_w: u32,
    vp: chat.VisionPreproc,
) ![]TileRgb {
    return buildTilesRgbWithDetail(allocator, rgb, src_h, src_w, vp, .auto);
}

/// Builds every RGB8 tile for one image honoring `detail`: `.low` emits only the overview tile.
pub fn buildTilesRgbWithDetail(
    allocator: std.mem.Allocator,
    rgb: []const u8,
    src_h: u32,
    src_w: u32,
    vp: chat.VisionPreproc,
    detail: chat.ImageDetail,
) ![]TileRgb {
    if (src_h == 0 or src_w == 0 or vp.patch == 0) return error.InvalidImageDimensions;
    const src_plane = std.math.mul(usize, src_h, src_w) catch return error.InvalidImageDimensions;
    const need_rgb = std.math.mul(usize, src_plane, 3) catch return error.InvalidImageDimensions;
    if (rgb.len != need_rgb) return error.InvalidImageBuffer;

    const side = squareSide(vp);
    const cs = cropSide(vp);
    if (side == 0 or cs == 0) return error.InvalidImageDimensions;
    const base_grid = side / vp.patch;
    const crop_grid = cs / vp.patch;
    const plan = planPatchesWithDetail(src_w, src_h, side, cs, detail);
    const n_crops: usize = plan.numPatches();

    var padded_owned: ?[]u8 = null;
    defer if (padded_owned) |buf| allocator.free(buf);
    var cur_w: u32 = src_w;
    var cur_h: u32 = src_h;
    const padded: []const u8 = if (plan.needs_square_pad) blk: {
        const p = try squarePadRgb(allocator, rgb, src_h, src_w);
        padded_owned = p.pixels;
        cur_w = p.side;
        cur_h = p.side;
        break :blk p.pixels;
    } else rgb;

    const tiles = try allocator.alloc(TileRgb, n_crops + 1);
    var filled: usize = 0;
    errdefer {
        for (tiles[0..filled]) |t| allocator.free(t.rgb);
        allocator.free(tiles);
    }

    if (n_crops > 0) {
        var crop_canvas_owned: ?[]u8 = null;
        defer if (crop_canvas_owned) |buf| allocator.free(buf);
        const crop_canvas: []const u8 = if (plan.crop_w != cur_w or plan.crop_h != cur_h) blk: {
            const c = try vision_common.resizeRgbU8(allocator, padded, cur_h, cur_w, plan.crop_h, plan.crop_w, .bilinear);
            crop_canvas_owned = c;
            break :blk c;
        } else padded;

        const ws = plan.window_size;
        for (0..plan.num_patches_y) |row| {
            const y0: u32 = @intCast(row * ws);
            const th = @min(ws, plan.crop_h - y0);
            for (0..plan.num_patches_x) |col| {
                const x0: u32 = @intCast(col * ws);
                const tw = @min(ws, plan.crop_w - x0);
                const raw_patch = try cropRectRgb(allocator, crop_canvas, plan.crop_w, y0, x0, th, tw);
                defer allocator.free(raw_patch);
                const resized_patch = if (th == cs and tw == cs)
                    try allocator.dupe(u8, raw_patch)
                else
                    try vision_common.resizeRgbU8(allocator, raw_patch, th, tw, cs, cs, .bilinear);
                tiles[filled] = .{
                    .rgb = resized_patch,
                    .width = cs,
                    .height = cs,
                    .grid_h = crop_grid,
                    .grid_w = crop_grid,
                };
                filled += 1;
            }
        }
    }

    const ov_rgb = try buildOverviewRgb(allocator, padded, cur_h, cur_w, plan, side);
    tiles[filled] = .{
        .rgb = ov_rgb,
        .width = side,
        .height = side,
        .grid_h = base_grid,
        .grid_w = base_grid,
    };
    filled += 1;
    return tiles;
}

pub fn freeTilesRgb(allocator: std.mem.Allocator, tiles: []TileRgb) void {
    for (tiles) |t| allocator.free(t.rgb);
    allocator.free(tiles);
}

/// Wraps one preprocessed RGB8 tile into a compact lazy payload decoded on demand by `decodeTilePayload`.
pub fn encodeTilePayload(allocator: std.mem.Allocator, tile: TileRgb) ![]u8 {
    const out = try allocator.alloc(u8, tile_header_len + tile.rgb.len);
    @memcpy(out[0..8], tile_magic);
    std.mem.writeInt(u32, out[8..12], tile.width, .little);
    std.mem.writeInt(u32, out[12..16], tile.height, .little);
    @memcpy(out[tile_header_len..], tile.rgb);
    return out;
}

/// Decodes a compact lazy RGB8 tile payload (`encodeTilePayload`) into CLIP-normalized CHW float32 pixels.
/// Returns null if `encoded` is not a Step-5 tile payload (so normal PNG/JPEG/WebP files fall through to stb/webp).
pub fn decodeTilePayload(allocator: std.mem.Allocator, encoded: []const u8, vp: chat.VisionPreproc) ?chat.ImageData {
    if (encoded.len < tile_header_len or !std.mem.eql(u8, encoded[0..8], tile_magic)) return null;
    if (vp.patch == 0) return null;
    const w = std.mem.readInt(u32, encoded[8..12], .little);
    const h = std.mem.readInt(u32, encoded[12..16], .little);
    if (w == 0 or h == 0 or w % vp.patch != 0 or h % vp.patch != 0) return null;
    const plane = std.math.mul(usize, h, w) catch return null;
    const rgb_len = std.math.mul(usize, plane, 3) catch return null;
    if (encoded.len != tile_header_len + rgb_len) return null;
    const side = squareSide(vp);
    const cs = cropSide(vp);
    if (!((w == side and h == side) or (w == cs and h == cs))) return null;

    const float_count = rgb_len;
    const byte_len = std.math.mul(usize, float_count, @sizeOf(f32)) catch return null;
    const bytes = allocator.alloc(u8, byte_len) catch return null;
    const chw = @as([*]f32, @ptrCast(@alignCast(bytes.ptr)))[0..float_count];
    normalizeClipChw(chw, encoded[tile_header_len..], h, w);
    return .{
        .pixels = bytes,
        .width = w,
        .height = h,
        .grid_h = h / vp.patch,
        .grid_w = w / vp.patch,
    };
}

/// Expands one decoded RGB8 image into its lazy tile payloads (`n_crops` crops before the overview), appending
/// owned payload buffers to `owned_buffers` and `ImageData` views to `out_images`.
pub fn expandRgbToTileImages(
    allocator: std.mem.Allocator,
    rgb: []const u8,
    src_h: u32,
    src_w: u32,
    vp: chat.VisionPreproc,
    out_images: *std.ArrayList(chat.ImageData),
    owned_buffers: *std.ArrayList([]u8),
) !usize {
    const tiles = try buildTilesRgb(allocator, rgb, src_h, src_w, vp);
    defer freeTilesRgb(allocator, tiles);

    try out_images.ensureUnusedCapacity(allocator, tiles.len);
    try owned_buffers.ensureUnusedCapacity(allocator, tiles.len);
    for (tiles) |tile| {
        const payload = try encodeTilePayload(allocator, tile);
        owned_buffers.appendAssumeCapacity(payload);
        out_images.appendAssumeCapacity(.{
            .pixels = payload,
            .width = tile.width,
            .height = tile.height,
            .grid_h = tile.grid_h,
            .grid_w = tile.grid_w,
            .undecoded = true,
        });
    }
    return tiles.len;
}

/// Resizes an RGB8 image to Step-5's overview square (`image_size x image_size`, bilinear, OpenAI CLIP mean/std)
/// in contiguous CHW float32 layout (`[3, H, W]`), preserving the exact error cause.
pub fn decodeImageChecked(
    allocator: std.mem.Allocator,
    rgb: []const u8,
    src_h: u32,
    src_w: u32,
    vp: chat.VisionPreproc,
) !chat.ImageData {
    if (src_h == 0 or src_w == 0 or vp.patch == 0) return error.InvalidImageDimensions;
    const src_plane = std.math.mul(usize, src_h, src_w) catch return error.InvalidImageDimensions;
    const need_rgb = std.math.mul(usize, src_plane, 3) catch return error.InvalidImageDimensions;
    if (rgb.len != need_rgb) return error.InvalidImageBuffer;
    const side = squareSide(vp);
    const cs = cropSide(vp);
    if (side == 0 or cs == 0) return error.InvalidImageDimensions;

    const plan = planPatches(src_w, src_h, side, cs);
    var padded_owned: ?[]u8 = null;
    defer if (padded_owned) |buf| allocator.free(buf);
    var cur_w: u32 = src_w;
    var cur_h: u32 = src_h;
    const padded: []const u8 = if (plan.needs_square_pad) blk: {
        const p = try squarePadRgb(allocator, rgb, src_h, src_w);
        padded_owned = p.pixels;
        cur_w = p.side;
        cur_h = p.side;
        break :blk p.pixels;
    } else rgb;

    const ov_rgb = try buildOverviewRgb(allocator, padded, cur_h, cur_w, plan, side);
    defer allocator.free(ov_rgb);

    const plane = try std.math.mul(usize, side, side);
    const float_count = try std.math.mul(usize, plane, 3);
    const byte_len = try std.math.mul(usize, float_count, @sizeOf(f32));
    const bytes = try allocator.alloc(u8, byte_len);
    const chw = @as([*]f32, @ptrCast(@alignCast(bytes.ptr)))[0..float_count];
    normalizeClipChw(chw, ov_rgb, side, side);

    const base_grid = side / vp.patch;
    log.info("  Decoded {d}x{d} image → step5 grid {d}x{d} ({d} tokens)\n", .{
        src_w, src_h, base_grid, base_grid, imageRows(vp.merge, base_grid, base_grid),
    });
    return .{ .pixels = bytes, .width = src_w, .height = src_h, .grid_h = base_grid, .grid_w = base_grid };
}

/// `arch/media.zig` image-decode seam; logs the underlying error cause instead of swallowing it silently.
pub fn decodeImage(allocator: std.mem.Allocator, rgb: []const u8, src_h: u32, src_w: u32, vp: chat.VisionPreproc) ?chat.ImageData {
    return decodeImageChecked(allocator, rgb, src_h, src_w, vp) catch |err| {
        if (!@import("builtin").is_test) log.err("step5: image decode failed ({d}x{d}): {t}\n", .{ src_w, src_h, err });
        return null;
    };
}

/// Release `step5_vl` `ModelConfig` for host/media tests (`arch/media.zig` `testConfig`).
pub fn testConfig() model.ModelConfig {
    return model_parse.parseConfigFromJson(std.testing.allocator, step5_fixtures.config) catch unreachable;
}

test "step5 media: planPatches matches upstream Step3p7 / Step3VL sliding-window tiling" {
    const testing = std.testing;

    // 1. Small/square images fitting global 728x728 (ratio <= 1.5) -> overview only (0 crops).
    for ([_][2]u32{ .{ 40, 30 }, .{ 64, 48 }, .{ 512, 512 }, .{ 728, 728 }, .{ 600, 400 } }) |sz| {
        const p = planPatches(sz[0], sz[1], 728, 504);
        try testing.expect(!p.needs_square_pad);
        try testing.expectEqual(@as(u32, 0), p.window_size);
        try testing.expectEqual(@as(u32, 0), p.numPatches());
        try testing.expectEqual(@as(u32, 0), p.numNewlines());
    }

    // 2. Elongated image within 728x728 (ratio > 1.5): window = short_side.
    {
        // 33x57 (test_png_2): ratio = 57/33 = 1.727 > 1.5 -> window=33, crop_h = 33*(1 + (24>6.6))=66 -> 1x2 crops, 1 newline.
        const p = planPatches(33, 57, 728, 504);
        try testing.expect(!p.needs_square_pad);
        try testing.expectEqual(@as(u32, 33), p.window_size);
        try testing.expectEqual(@as(u32, 33), p.crop_w);
        try testing.expectEqual(@as(u32, 66), p.crop_h);
        try testing.expectEqual(@as(u32, 1), p.num_patches_x);
        try testing.expectEqual(@as(u32, 2), p.num_patches_y);
        try testing.expectEqual(@as(u32, 2), p.numPatches());
        try testing.expectEqual(@as(u32, 1), p.numNewlines());
    }

    // 3. Release validation case (inference/README.md:385): 1500x1500 -> 3x3 = 9 crops + 1 overview = 898 visual tokens.
    {
        const p = planPatches(1500, 1500, 728, 504);
        try testing.expectEqual(@as(u32, 504), p.window_size);
        try testing.expectEqual(@as(u32, 1512), p.crop_w);
        try testing.expectEqual(@as(u32, 1512), p.crop_h);
        try testing.expectEqual(@as(u32, 3), p.num_patches_x);
        try testing.expectEqual(@as(u32, 3), p.num_patches_y);
        try testing.expectEqual(@as(u32, 9), p.numPatches());
        try testing.expectEqual(@as(u32, 2), p.numNewlines());
        try testing.expectEqual(@as(usize, 898), @as(usize, p.numPatches()) * 81 + 169);
    }

    // 4. Downscale cap at MAX_IMAGE_SIZE=3024: 6048x3024 -> 3024x1512 -> 6x3 = 18 crops, 2 newlines.
    {
        const p = planPatches(6048, 3024, 728, 504);
        try testing.expectEqual(@as(u32, 3024), p.global_w);
        try testing.expectEqual(@as(u32, 1512), p.global_h);
        try testing.expectEqual(@as(u32, 6), p.num_patches_x);
        try testing.expectEqual(@as(u32, 3), p.num_patches_y);
        try testing.expectEqual(@as(u32, 18), p.numPatches());
        try testing.expectEqual(@as(u32, 2), p.numNewlines());
    }

    // 5. Extreme aspect ratio (min < 32 and ratio > 4) square-pads first (test_image_processing_step3p7.py:149).
    {
        const p = planPatches(200, 20, 64, 32);
        try testing.expect(p.needs_square_pad);
        try testing.expectEqual(@as(u32, 224), p.crop_w);
        try testing.expectEqual(@as(u32, 224), p.crop_h);
        try testing.expectEqual(@as(u32, 7), p.num_patches_x);
        try testing.expectEqual(@as(u32, 7), p.num_patches_y);
        try testing.expectEqual(@as(u32, 49), p.numPatches());
    }

    // 6. Narrow image > 728 with dim < patch_size (300x900, ratio 3.0 <= 4): crop_w stays 300, 1x2 crops.
    {
        const p = planPatches(300, 900, 728, 504);
        try testing.expectEqual(@as(u32, 504), p.window_size);
        try testing.expectEqual(@as(u32, 300), p.crop_w);
        try testing.expectEqual(@as(u32, 1008), p.crop_h);
        try testing.expectEqual(@as(u32, 1), p.num_patches_x);
        try testing.expectEqual(@as(u32, 2), p.num_patches_y);
    }

    // 7. Step3p7 unit test cases: 200x64 (image=64, patch=32) -> 7x2=14; 96x32 -> 3x1=3.
    {
        const wide = planPatches(200, 64, 64, 32);
        try testing.expectEqual(@as(u32, 14), wide.numPatches());
        const strip = planPatches(96, 32, 64, 32);
        try testing.expectEqual(@as(u32, 3), strip.numPatches());
        try testing.expectEqual(@as(u32, 0), strip.numNewlines());
    }
}

test "step5 media: preproc bounds overflow, squareSide has no 728 fallback, and decodeImageChecked preserves error causes" {
    const testing = std.testing;
    const a = testing.allocator;

    // 1. preproc handles u32 overflow in image_size * image_size without panicking.
    var huge_cfg = testConfig();
    huge_cfg.step5.?.vision_config.?.image_size = 70_000;
    const ovf_vp = preproc(&huge_cfg);
    try testing.expectEqual(arch_media.Mode.none, ovf_vp.mode);

    // 2. squareSide returns 0 (no dead 728*728 fallback) when max_pixels is 0.
    const empty_vp: chat.VisionPreproc = .{ .mode = .step5, .patch = 14, .max_pixels = 0 };
    try testing.expectEqual(@as(?arch_media.ImagePlan, null), planImage(empty_vp, 100, 100));
    try testing.expectEqual(@as(u64, 0), maxImagePatches(empty_vp));
    try testing.expectEqual(@as(usize, 0), maxImageRows(empty_vp));

    // 3. decodeImageChecked returns exact error causes instead of swallowing them into null.
    const cfg = testConfig();
    const vp = preproc(&cfg);
    try testing.expectError(error.InvalidImageDimensions, decodeImageChecked(a, &.{}, 0, 16, vp));
    try testing.expectError(error.InvalidImageBuffer, decodeImageChecked(a, &.{ 0, 1, 2 }, 4, 4, vp));

    // OOM is preserved by decodeImageChecked.
    var rgb: [4 * 4 * 3]u8 = @splat(128);
    var fail = testing.FailingAllocator.init(a, .{ .fail_index = 0 });
    try testing.expectError(error.OutOfMemory, decodeImageChecked(fail.allocator(), &rgb, 4, 4, vp));

    // 4. OpenAI CLIP normalization check on pure black and pure white pixels.
    var tiny_cfg = testConfig();
    tiny_cfg.step5.?.vision_config.?.image_size = 28;
    const tiny_vp = preproc(&tiny_cfg);
    const black: [28 * 28 * 3]u8 = @splat(0);
    const decoded = try decodeImageChecked(a, &black, 28, 28, tiny_vp);
    defer a.free(decoded.pixels);
    const floats = std.mem.bytesAsSlice(f32, decoded.pixels);
    const plane = 28 * 28;
    for (0..3) |c| {
        const want = (0.0 - clip_mean[c]) / clip_std[c];
        try testing.expectApproxEqAbs(want, floats[c * plane], 1e-5);
    }
}

test "step5 media: buildTilesRgb and tile payload round-trip crops before overview with exact CLIP pixels" {
    const testing = std.testing;
    const a = testing.allocator;

    // Tiny vision geometry: overview 56x56 (grid 4x4 -> 1 row), crop 28x28 (grid 2x2 -> 1 row).
    var cfg = testConfig();
    cfg.step5.?.vision_config.?.image_size = 56;
    const vp = preproc(&cfg);
    try testing.expectEqual(@as(u32, 28), cropSide(vp));

    // 56x28 image: long=56 <= 56, ratio=2.0 > 1.5 -> window=28 -> 2x1 crops (left=red, right=blue) + 1 overview.
    const w: u32 = 56;
    const h: u32 = 28;
    const rgb = try a.alloc(u8, w * h * 3);
    defer a.free(rgb);
    for (0..h) |y| {
        for (0..w) |x| {
            const i = (y * w + x) * 3;
            if (x < 28) {
                rgb[i + 0] = 255;
                rgb[i + 1] = 0;
                rgb[i + 2] = 0;
            } else {
                rgb[i + 0] = 0;
                rgb[i + 1] = 0;
                rgb[i + 2] = 255;
            }
        }
    }

    const tiles = try buildTilesRgb(a, rgb, h, w, vp);
    defer freeTilesRgb(a, tiles);
    try testing.expectEqual(@as(usize, 3), tiles.len);
    // Tile 0: left red crop (28x28, grid 2x2).
    try testing.expectEqual(@as(u32, 28), tiles[0].width);
    try testing.expectEqual(@as(u32, 2), tiles[0].grid_h);
    try testing.expectEqual(@as(u8, 255), tiles[0].rgb[0]);
    try testing.expectEqual(@as(u8, 0), tiles[0].rgb[2]);
    // Tile 1: right blue crop (28x28, grid 2x2).
    try testing.expectEqual(@as(u32, 28), tiles[1].width);
    try testing.expectEqual(@as(u32, 2), tiles[1].grid_h);
    try testing.expectEqual(@as(u8, 0), tiles[1].rgb[0]);
    try testing.expectEqual(@as(u8, 255), tiles[1].rgb[2]);
    // Tile 2: overview (56x56, grid 4x4).
    try testing.expectEqual(@as(u32, 56), tiles[2].width);
    try testing.expectEqual(@as(u32, 4), tiles[2].grid_h);

    // Round-trip tile 0 through encodeTilePayload -> decodeTilePayload and check CLIP normalized red.
    const payload = try encodeTilePayload(a, tiles[0]);
    defer a.free(payload);
    const decoded = decodeTilePayload(a, payload, vp) orelse return error.TileDecodeFailed;
    defer a.free(decoded.pixels);
    try testing.expectEqual(@as(u32, 2), decoded.grid_h);
    try testing.expectEqual(@as(u32, 2), decoded.grid_w);
    const fl = std.mem.bytesAsSlice(f32, decoded.pixels);
    const p28 = 28 * 28;
    try testing.expectApproxEqAbs((1.0 - clip_mean[0]) / clip_std[0], fl[0], 1e-5);
    try testing.expectApproxEqAbs((0.0 - clip_mean[1]) / clip_std[1], fl[p28], 1e-5);
    try testing.expectApproxEqAbs((0.0 - clip_mean[2]) / clip_std[2], fl[2 * p28], 1e-5);
}

test "step5 media: expandImage wraps overview with <im_start>/<im_end> and places crops + <patch_newline> before overview" {
    const testing = std.testing;
    const a = testing.allocator;
    const cfg = testConfig();
    const img_tok = cfg.image_token_id;
    try testing.expectEqual(@as(u32, 128001), img_tok);

    var tok = tokenizer_mod.Tokenizer.initEmpty(a);
    defer tok.deinit();
    const specials = [_]struct { []const u8, u32 }{
        .{ "<im_start>", 128000 },
        .{ "<im_patch>", 128001 },
        .{ "<im_end>", 128002 },
        .{ "<patch_start>", 128003 },
        .{ "<patch_newline>", 128004 },
        .{ "<patch_end>", 128005 },
    };
    for (specials) |sp| {
        const key = try a.dupe(u8, sp[0]);
        errdefer a.free(key);
        try tok.special_tokens.ensureUnusedCapacity(1);
        tok.special_tokens.putAssumeCapacity(key, sp[1]);
    }

    const Span = struct { kind: chat.MediaPart.Kind, start: usize, rows: usize, token_len: usize = 0 };

    // 1. Overview-only (512x512 -> 0 crops): <im_start> + 169*<im_patch> + <im_end>.
    {
        var out: std.ArrayList(u32) = .empty;
        defer out.deinit(a);
        var items: std.ArrayList(Span) = .empty;
        defer items.deinit(a);
        const rows = try expandImage(a, &out, &items, &cfg, &tok, .{ .pixels = &.{}, .width = 512, .height = 512, .grid_h = 52, .grid_w = 52 }, img_tok);
        try testing.expectEqual(@as(usize, 169), rows);
        try testing.expectEqual(@as(usize, 171), out.items.len);
        try testing.expectEqual(@as(u32, 128000), out.items[0]);
        for (out.items[1..170]) |id| try testing.expectEqual(img_tok, id);
        try testing.expectEqual(@as(u32, 128002), out.items[170]);
        try testing.expectEqual(@as(usize, 1), items.items.len);
        try testing.expectEqual(@as(usize, 1), items.items[0].start);
        try testing.expectEqual(@as(usize, 169), items.items[0].rows);
        try testing.expectEqual(@as(usize, 169), items.items[0].token_len);
    }

    // 2. 1500x1500 -> 3x3 = 9 crops (2 <patch_newline>s) before overview = 898 visual tokens, 920 total tokens.
    {
        var out: std.ArrayList(u32) = .empty;
        defer out.deinit(a);
        var items: std.ArrayList(Span) = .empty;
        defer items.deinit(a);
        const rows = try expandImage(a, &out, &items, &cfg, &tok, .{ .pixels = &.{}, .width = 1500, .height = 1500, .grid_h = 52, .grid_w = 52 }, img_tok);
        try testing.expectEqual(@as(usize, 898), rows);
        try testing.expectEqual(@as(usize, 9 * (1 + 81 + 1) + 2 + (1 + 169 + 1)), out.items.len);
        try testing.expectEqual(@as(usize, 10), items.items.len);
        // First 9 spans are 81-row crops, last span is 169-row overview.
        for (items.items[0..9]) |sp| {
            try testing.expectEqual(@as(usize, 81), sp.rows);
            try testing.expectEqual(@as(usize, 81), sp.token_len);
        }
        try testing.expectEqual(@as(usize, 169), items.items[9].rows);
        try testing.expectEqual(@as(usize, 169), items.items[9].token_len);
        // Check exact delimiter counts and ordering (<patch_start> before <im_start>).
        try testing.expectEqual(@as(usize, 9), std.mem.count(u32, out.items, &.{128003}));
        try testing.expectEqual(@as(usize, 9), std.mem.count(u32, out.items, &.{128005}));
        try testing.expectEqual(@as(usize, 2), std.mem.count(u32, out.items, &.{128004}));
        try testing.expectEqual(@as(usize, 1), std.mem.count(u32, out.items, &.{128000}));
        try testing.expectEqual(@as(usize, 1), std.mem.count(u32, out.items, &.{128002}));
        try testing.expectEqual(@as(usize, 898), std.mem.count(u32, out.items, &.{img_tok}));
        const first_patch = std.mem.indexOfScalar(u32, out.items, 128003).?;
        const im_start_pos = std.mem.indexOfScalar(u32, out.items, 128000).?;
        try testing.expect(first_patch < im_start_pos);
        // First <patch_newline> sits right after the 3rd crop (<patch_end>).
        const row0_end = 3 * (1 + 81 + 1);
        try testing.expectEqual(@as(u32, 128004), out.items[row0_end]);
    }

    // 3. Missing tokenizer is refused cleanly with MediaLayoutUnsupported.
    {
        var out: std.ArrayList(u32) = .empty;
        defer out.deinit(a);
        var items: std.ArrayList(Span) = .empty;
        defer items.deinit(a);
        try testing.expectError(error.MediaLayoutUnsupported, expandImage(a, &out, &items, &cfg, null, .{ .pixels = &.{}, .width = 512, .height = 512, .grid_h = 52, .grid_w = 52 }, img_tok));
    }
}

test "step5 media: detail low emits overview-only (169 rows) vs high/auto local crops + overview on 2048x1024" {
    const testing = std.testing;
    const a = testing.allocator;
    const cfg = testConfig();
    const vp = preproc(&cfg);
    const img_tok = cfg.image_token_id;

    // 2048x1024 -> high/auto produces 4x2 = 8 crops (8*81=648) + overview (169) = 817 rows; low skips crops (169 rows).
    const p_low = planPatchesWithDetail(2048, 1024, 728, 504, .low);
    const p_high = planPatchesWithDetail(2048, 1024, 728, 504, .high);
    const p_auto = planPatchesWithDetail(2048, 1024, 728, 504, .auto);
    try testing.expectEqual(@as(u32, 0), p_low.num_patches_x);
    try testing.expectEqual(@as(u32, 0), p_low.num_patches_y);
    try testing.expectEqual(@as(u32, 0), p_low.numPatches());
    try testing.expectEqual(@as(u32, 4), p_high.num_patches_x);
    try testing.expectEqual(@as(u32, 2), p_high.num_patches_y);
    try testing.expectEqual(@as(u32, 8), p_high.numPatches());
    try testing.expectEqualDeep(p_high, p_auto);

    const low_img: chat.ImageData = .{ .pixels = &.{}, .width = 2048, .height = 1024, .grid_h = 52, .grid_w = 52, .detail = .low };
    const high_img: chat.ImageData = .{ .pixels = &.{}, .width = 2048, .height = 1024, .grid_h = 52, .grid_w = 52, .detail = .high };
    const auto_img: chat.ImageData = .{ .pixels = &.{}, .width = 2048, .height = 1024, .grid_h = 52, .grid_w = 52, .detail = .auto };
    try testing.expect(!needsTileExpansion(vp, low_img));
    try testing.expect(needsTileExpansion(vp, high_img));
    try testing.expect(needsTileExpansion(vp, auto_img));

    var tok = tokenizer_mod.Tokenizer.initEmpty(a);
    defer tok.deinit();
    for ([_]struct { []const u8, u32 }{
        .{ "<im_start>", 128000 },
        .{ "<im_patch>", 128001 },
        .{ "<im_end>", 128002 },
        .{ "<patch_start>", 128003 },
        .{ "<patch_newline>", 128004 },
        .{ "<patch_end>", 128005 },
    }) |sp| {
        const key = try a.dupe(u8, sp[0]);
        errdefer a.free(key);
        try tok.special_tokens.ensureUnusedCapacity(1);
        tok.special_tokens.putAssumeCapacity(key, sp[1]);
    }

    const Span = struct { kind: chat.MediaPart.Kind, start: usize, rows: usize, token_len: usize = 0 };
    // detail: "low" -> 1 span (169 rows), zero <patch_start>/<patch_end>/<patch_newline>.
    {
        var out: std.ArrayList(u32) = .empty;
        defer out.deinit(a);
        var items: std.ArrayList(Span) = .empty;
        defer items.deinit(a);
        const rows = try expandImage(a, &out, &items, &cfg, &tok, low_img, img_tok);
        try testing.expectEqual(@as(usize, 169), rows);
        try testing.expectEqual(@as(usize, 171), out.items.len);
        try testing.expectEqual(@as(usize, 1), items.items.len);
        try testing.expectEqual(@as(usize, 169), items.items[0].rows);
        try testing.expectEqual(@as(usize, 169), items.items[0].token_len);
        try testing.expectEqual(@as(usize, 0), std.mem.count(u32, out.items, &.{128003}));
        try testing.expectEqual(@as(usize, 1), std.mem.count(u32, out.items, &.{128000}));
        try testing.expectEqual(@as(usize, 1), std.mem.count(u32, out.items, &.{128002}));
    }
    // detail: "high" and "auto" -> 8 crops + 1 overview = 9 spans (817 rows).
    for ([_]chat.ImageData{ high_img, auto_img }) |im| {
        var out: std.ArrayList(u32) = .empty;
        defer out.deinit(a);
        var items: std.ArrayList(Span) = .empty;
        defer items.deinit(a);
        const rows = try expandImage(a, &out, &items, &cfg, &tok, im, img_tok);
        try testing.expectEqual(@as(usize, 8 * 81 + 169), rows);
        try testing.expectEqual(@as(usize, 9), items.items.len);
        try testing.expectEqual(@as(usize, 8), std.mem.count(u32, out.items, &.{128003}));
        try testing.expectEqual(@as(usize, 1), std.mem.count(u32, out.items, &.{128004}));
    }

    // buildTilesRgbWithDetail: tiny 56x28 -> low emits 1 overview tile, high emits 2 crops + 1 overview = 3 tiles.
    var tiny_cfg = testConfig();
    tiny_cfg.step5.?.vision_config.?.image_size = 56;
    const tiny_vp = preproc(&tiny_cfg);
    const rgb = try a.alloc(u8, 56 * 28 * 3);
    defer a.free(rgb);
    @memset(rgb, 128);
    const low_tiles = try buildTilesRgbWithDetail(a, rgb, 28, 56, tiny_vp, .low);
    defer freeTilesRgb(a, low_tiles);
    try testing.expectEqual(@as(usize, 1), low_tiles.len);
    try testing.expectEqual(@as(u32, 56), low_tiles[0].width);
    const high_tiles = try buildTilesRgbWithDetail(a, rgb, 28, 56, tiny_vp, .high);
    defer freeTilesRgb(a, high_tiles);
    try testing.expectEqual(@as(usize, 3), high_tiles.len);
}

test "step5 media: videoResize, normalizeChw, and expandVideo emit overview-only 169-token frames" {
    const testing = std.testing;
    const a = testing.allocator;
    const cfg = testConfig();
    const vp = preproc(&cfg);

    const rs = videoResize(vp, 3, 1080, 1920, vp.patch * vp.merge) orelse return error.MissingVideoResize;
    try testing.expectEqual(@as(u32, 728), rs.w);
    try testing.expectEqual(@as(u32, 728), rs.h);
    try testing.expect(videoResize(vp, 0, 1080, 1920, vp.patch * vp.merge) == null);

    // normalizeChw matches decodeImageChecked byte-for-byte on a tiny 28x28 overview geometry.
    var tiny_cfg = testConfig();
    tiny_cfg.step5.?.vision_config.?.image_size = 28;
    const tiny_vp = preproc(&tiny_cfg);
    var rgb: [16 * 12 * 3]u8 = undefined;
    for (&rgb, 0..) |*b, i| b.* = @truncate(i *% 37 +% 11);
    const decoded = try decodeImageChecked(a, &rgb, 12, 16, tiny_vp);
    defer a.free(decoded.pixels);
    const chw = try a.alloc(f32, 3 * 28 * 28);
    defer a.free(chw);
    try normalizeChw(a, tiny_vp, chw, &rgb, 12, 16, 28, 28, 3);
    try testing.expectEqualSlices(u8, decoded.pixels, std.mem.sliceAsBytes(chw));

    // expandVideo wraps each of 3 frames in <im_start> + 169*<im_patch> + <im_end> (no <patch_start>).
    var tok = tokenizer_mod.Tokenizer.initEmpty(a);
    defer tok.deinit();
    for ([_]struct { []const u8, u32 }{
        .{ "<im_start>", 128000 },
        .{ "<im_patch>", 128001 },
        .{ "<im_end>", 128002 },
    }) |sp| {
        const key = try a.dupe(u8, sp[0]);
        errdefer a.free(key);
        try tok.special_tokens.ensureUnusedCapacity(1);
        tok.special_tokens.putAssumeCapacity(key, sp[1]);
    }
    var out: std.ArrayList(u32) = .empty;
    defer out.deinit(a);
    const vid: chat.VideoData = .{ .pixels = &.{}, .grid_t = 3, .grid_h = 52, .grid_w = 52 };
    try expandVideo(a, &out, &cfg, &tok, vid, 3 * 169);
    try testing.expectEqual(@as(usize, 3 * (1 + 169 + 1)), out.items.len);
    try testing.expectEqual(@as(usize, 3), std.mem.count(u32, out.items, &.{128000}));
    try testing.expectEqual(@as(usize, 3 * 169), std.mem.count(u32, out.items, &.{128001}));
    try testing.expectEqual(@as(usize, 3), std.mem.count(u32, out.items, &.{128002}));
    try testing.expectEqual(@as(u32, 128000), out.items[0]);
    try testing.expectEqual(@as(u32, 128002), out.items[170]);
    try testing.expectEqual(@as(u32, 128000), out.items[171]);
    try testing.expectEqual(@as(u32, 128002), out.items[341]);
}

test "step5 media: Tower.forwardVideo and frame-by-frame step5_encode_plan.run produce matching video embeddings" {
    const testing = std.testing;
    const a = testing.allocator;
    const v: @import("step5_config.zig").VisionConfig = .{
        .image_size = 16,
        .patch_size = 4,
        .width = 32,
        .layers = 1,
        .heads = 2,
        .mlp_inter = 64,
        .ls_init_value = 0.1,
        .out_hidden = 32,
    };

    const was = mlx.engine.enabled;
    const was_own = mlx.engine.own_weights;
    defer {
        mlx.engine.enabled = was;
        mlx.engine.own_weights = was_own;
    }
    mlx.engine.enabled = true;
    mlx.engine.own_weights = true;
    defer {
        mlx.engine.close();
        mlx.engine.trim();
    }
    const scope = mlx.engine.enter(mlx.engine.stream());
    defer scope.end();

    const putBf16 = struct {
        fn put(w: *model_weights.Weights, name: []const u8, shape: []const c_int, seed: u32) !void {
            var total: usize = 1;
            for (shape) |d| total *= @intCast(d);
            const buf = try w.allocator.alloc(f32, total);
            defer w.allocator.free(buf);
            for (buf, 0..) |*x, i| x.* = @as(f32, @floatFromInt((i *% 17 +% seed) % 31)) * 0.02 - 0.3;
            const f32_arr = try mlx.newData(buf.ptr, shape, .float32);
            defer _ = mlx.mlx_array_free(f32_arr);
            var o: Ops = .{ .s = mlx.engine.stream() };
            defer o.deinit();
            const bf = try o.result(try o.cast(f32_arr, .bfloat16));
            errdefer _ = mlx.mlx_array_free(bf);
            try mlx.check(mlx.mlx_array_eval(bf));
            try w.map.ensureUnusedCapacity(1);
            const key = try w.allocator.dupe(u8, name);
            w.map.putAssumeCapacity(key, bf);
        }
    }.put;

    var w = model_weights.Weights.init(a);
    defer w.deinit();
    const d: c_int = @intCast(v.width);
    const mlp: c_int = @intCast(v.mlp_inter);
    const base_n: c_int = @intCast(v.baseGrid() * v.baseGrid());
    try putBf16(&w, "vision_model.conv1.weight", &.{ d, 3 * 4 * 4 }, 1);
    try putBf16(&w, "vision_model.positional_embedding", &.{ base_n, d }, 2);
    try putBf16(&w, "vision_model.ln_pre.weight", &.{d}, 3);
    try putBf16(&w, "vision_model.ln_pre.bias", &.{d}, 4);
    try putBf16(&w, "vision_model.transformer.resblocks.0.ln_1.weight", &.{d}, 5);
    try putBf16(&w, "vision_model.transformer.resblocks.0.ln_1.bias", &.{d}, 6);
    try putBf16(&w, "vision_model.transformer.resblocks.0.attn.in_proj_weight", &.{ 3 * d, d }, 7);
    try putBf16(&w, "vision_model.transformer.resblocks.0.attn.in_proj_bias", &.{3 * d}, 8);
    try putBf16(&w, "vision_model.transformer.resblocks.0.attn.out_proj.weight", &.{ d, d }, 9);
    try putBf16(&w, "vision_model.transformer.resblocks.0.attn.out_proj.bias", &.{d}, 10);
    try putBf16(&w, "vision_model.transformer.resblocks.0.ls_1.gamma", &.{d}, 11);
    try putBf16(&w, "vision_model.transformer.resblocks.0.ln_2.weight", &.{d}, 12);
    try putBf16(&w, "vision_model.transformer.resblocks.0.ln_2.bias", &.{d}, 13);
    try putBf16(&w, "vision_model.transformer.resblocks.0.mlp.c_fc.weight", &.{ mlp, d }, 14);
    try putBf16(&w, "vision_model.transformer.resblocks.0.mlp.c_fc.bias", &.{mlp}, 15);
    try putBf16(&w, "vision_model.transformer.resblocks.0.mlp.c_proj.weight", &.{ d, mlp }, 16);
    try putBf16(&w, "vision_model.transformer.resblocks.0.mlp.c_proj.bias", &.{d}, 17);
    try putBf16(&w, "vision_model.transformer.resblocks.0.ls_2.gamma", &.{d}, 18);
    try putBf16(&w, "vision_model.vit_downsampler1.weight", &.{ 2 * d, d * 9 }, 19);
    try putBf16(&w, "vision_model.vit_downsampler1.bias", &.{2 * d}, 20);
    try putBf16(&w, "vision_model.vit_downsampler2.weight", &.{ 4 * d, 2 * d * 9 }, 21);
    try putBf16(&w, "vision_model.vit_downsampler2.bias", &.{4 * d}, 22);
    try putBf16(&w, "vit_large_projector.weight", &.{ @intCast(v.out_hidden), 4 * d }, 23);

    var tower = Tower{
        .tower = try step5_vision.Tower.init(a, v, &w),
        .out_hidden = v.out_hidden,
    };
    defer tower.deinit();

    const grid_t: u32 = 3;
    const g: u32 = v.baseGrid(); // 4
    const rows_per_frame = step5_vision.Tower.rowsOf(g, g); // 1
    const frame_floats: usize = 3 * 16 * 16;
    const host = try a.alloc(f32, grid_t * frame_floats);
    defer a.free(host);
    for (host, 0..) |*x, i| x.* = @as(f32, @floatFromInt(i % 29)) * 0.05 - 0.7;

    // 1. Direct Tower.forwardVideo on [grid_t, 3, 16, 16] -> [1, grid_t * rows_per_frame, out_hidden].
    const pv = try mlx.newData(host.ptr, &[_]c_int{ @intCast(grid_t), 3, 16, 16 }, .float32);
    defer _ = mlx.mlx_array_free(pv);
    const batched = try tower.forwardVideo(pv, grid_t, g, g);
    defer _ = mlx.mlx_array_free(batched);
    const bsh = mlx.getShape(batched);
    try testing.expectEqual(@as(usize, 3), bsh.len);
    try testing.expectEqual(@as(c_int, 1), bsh[0]);
    try testing.expectEqual(@as(c_int, @intCast(grid_t * rows_per_frame)), bsh[1]);
    try testing.expectEqual(@as(c_int, @intCast(v.out_hidden)), bsh[2]);

    // 2. Frame-by-frame step5_encode_plan.run into makeMedia(grid_t * rows_per_frame) (serving EncodeRun path).
    var media = try tower.makeMedia(grid_t * rows_per_frame);
    defer _ = mlx.mlx_array_free(media);
    const bytes = std.mem.sliceAsBytes(host);
    const frame_bytes = frame_floats * @sizeOf(f32);
    for (0..grid_t) |fi| {
        try step5_encode_plan.run(null, &tower.tower, &media, fi * rows_per_frame, bytes[fi * frame_bytes ..][0..frame_bytes], g, g);
    }

    // Compare batched forwardVideo vs frame-by-frame Media buffer in FP32.
    var o: Ops = .{ .s = mlx.engine.stream() };
    defer o.deinit();
    const b_f32 = try o.result(try o.cast(batched, .float32));
    defer _ = mlx.mlx_array_free(b_f32);
    const m_f32 = try o.result(try o.cast(media, .float32));
    defer _ = mlx.mlx_array_free(m_f32);
    try mlx.check(mlx.mlx_array_eval(b_f32));
    try mlx.check(mlx.mlx_array_eval(m_f32));
    const n_elems: usize = grid_t * rows_per_frame * v.out_hidden;
    const b_slice = (mlx.mlx_array_data_float32(b_f32) orelse return error.MissingData)[0..n_elems];
    const m_slice = (mlx.mlx_array_data_float32(m_f32) orelse return error.MissingData)[0..n_elems];
    for (b_slice, m_slice) |bv, mv| {
        try testing.expectApproxEqAbs(bv, mv, 1e-3);
    }
}

test "R2L-05: step5 planPatchesWithDetail bounds local crops within maxImageRows across adversarial and random aspects" {
    const testing = std.testing;
    const cfg = testConfig();
    const vp = preproc(&cfg);
    const max_rows = maxImageRows(vp);
    const base_g = squareSide(vp) / vp.patch;
    const crop_g = step5_vision.cropGrid(base_g);
    const ov_rows = step5_vision.Tower.rowsOf(base_g, base_g);
    const crop_rows = step5_vision.Tower.rowsOf(crop_g, crop_g);

    const cases = [_][2]u32{ .{ 16384, 32 }, .{ 32, 16384 }, .{ 3024, 32 }, .{ 8192, 32 }, .{ 3024, 83 }, .{ 1280, 32 } };
    var prng = std.Random.DefaultPrng.init(0x57E5_0005);
    const rnd = prng.random();
    for (cases) |c| {
        const plan = planPatchesWithDetail(c[0], c[1], squareSide(vp), cropSide(vp), .auto);
        const rows = @as(usize, plan.numPatches()) * crop_rows + ov_rows;
        try testing.expect(rows <= max_rows);
        const img = chat.ImageData{ .pixels = &.{}, .width = c[0], .height = c[1], .grid_h = base_g, .grid_w = base_g };
        try testing.expectEqual(@as(?usize, null), arch_media.imagePastPlan(&cfg, &.{img}));
    }
    for (0..256) |_| {
        const w = rnd.intRangeAtMost(u32, 32, 16384);
        const max_h = @min(@as(u32, 16384), @as(u32, @intCast((@as(u64, 64) * 1024 * 1024) / w)));
        const h = rnd.intRangeAtMost(u32, 1, max_h);
        const plan = planPatchesWithDetail(w, h, squareSide(vp), cropSide(vp), .auto);
        const rows = @as(usize, plan.numPatches()) * crop_rows + ov_rows;
        try testing.expect(rows <= max_rows);
    }
}

test "R2L-06: step5 squarePadRgb downscales oversized skinny images before padding to stay under 32 MiB" {
    const testing = std.testing;
    const cfg = testConfig();
    const vp = preproc(&cfg);

    const w: u32 = 16384;
    const h: u32 = 1;
    const rgb = try testing.allocator.alloc(u8, @as(usize, w) * h * 3);
    defer testing.allocator.free(rgb);
    @memset(rgb, 0x80);

    var cap_state = struct {
        backing: std.mem.Allocator,
        max_single: usize,
        largest_requested: usize = 0,

        fn alloc(ctx: *anyopaque, len: usize, alignment: std.mem.Alignment, ret_addr: usize) ?[*]u8 {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            if (len > self.largest_requested) self.largest_requested = len;
            if (len > self.max_single) return null;
            return self.backing.rawAlloc(len, alignment, ret_addr);
        }
        fn resize(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) bool {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            if (new_len > self.max_single) return false;
            return self.backing.rawResize(memory, alignment, new_len, ret_addr);
        }
        fn remap(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) ?[*]u8 {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            if (new_len > self.max_single) return null;
            return self.backing.rawRemap(memory, alignment, new_len, ret_addr);
        }
        fn free(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, ret_addr: usize) void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.backing.rawFree(memory, alignment, ret_addr);
        }
    }{ .backing = testing.allocator, .max_single = 64 * 1024 * 1024 };

    const capped = std.mem.Allocator{
        .ptr = &cap_state,
        .vtable = &.{
            .alloc = @TypeOf(cap_state).alloc,
            .resize = @TypeOf(cap_state).resize,
            .remap = @TypeOf(cap_state).remap,
            .free = @TypeOf(cap_state).free,
        },
    };
    const img = try decodeImageChecked(capped, rgb, h, w, vp);
    defer capped.free(img.pixels);
    try testing.expect(cap_state.largest_requested <= @as(usize, max_image_size) * max_image_size * 3);

    const tiles = try buildTilesRgbWithDetail(capped, rgb, h, w, vp, .low);
    defer freeTilesRgb(capped, tiles);
    try testing.expectEqual(@as(usize, 1), tiles.len);
    try testing.expect(cap_state.largest_requested <= @as(usize, max_image_size) * max_image_size * 3);
}

test "step5 media: maxPatchesFor preserves local crops when max_image_size <= image_size and matches tile rows" {
    const testing = std.testing;
    const a = testing.allocator;

    // When image_size >= max_image_size, wide/tall images still retain local crops bounded by maxPatchesFor.
    try testing.expectEqual(@as(u64, 36), maxPatchesFor(max_image_size, 504));
    try testing.expectEqual(@as(u64, 36), maxPatchesFor(max_image_size + 512, 504));
    try testing.expectEqual(@as(u64, 1), maxPatchesFor(max_image_size, max_image_size * 6));
    const wide = planPatchesWithDetail(3024, 1000, max_image_size, 504, .auto);
    try testing.expect(wide.numPatches() > 0);
    try testing.expect(wide.numPatches() <= maxPatchesFor(max_image_size, 504));
    const skinny = planPatchesWithDetail(3024, 32, max_image_size + 512, 504, .auto);
    try testing.expect(skinny.numPatches() > 0);
    try testing.expect(skinny.numPatches() <= maxPatchesFor(max_image_size + 512, 504));

    // Built tile rows match plannedImageRows and stay within maxImageRows across aspects and detail modes.
    const cfg = testConfig();
    const vp = preproc(&cfg);
    const cases = [_][2]u32{ .{ 100, 80 }, .{ 728, 728 }, .{ 1500, 1500 }, .{ 900, 300 }, .{ 200, 20 } };
    for (cases) |c| for ([_]chat.ImageDetail{ .auto, .high, .low }) |detail| {
        const rgb = try a.alloc(u8, @as(usize, c[0]) * c[1] * 3);
        defer a.free(rgb);
        @memset(rgb, 0x80);
        const tiles = try buildTilesRgbWithDetail(a, rgb, c[1], c[0], vp, detail);
        defer freeTilesRgb(a, tiles);
        var rows: usize = 0;
        for (tiles) |t| rows += step5_vision.Tower.rowsOf(t.grid_h, t.grid_w);
        const im = chat.ImageData{ .pixels = &.{}, .width = c[0], .height = c[1], .detail = detail };
        try testing.expectEqual(plannedImageRows(vp, im), rows);
        try testing.expect(rows <= maxImageRows(vp));
    };
}

test "step5 media: normalizeClipChw vectorized parity across tail sizes and extreme RGB values" {
    const testing = std.testing;
    const a = testing.allocator;
    const counts = [_]u32{ 0, 1, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64, 100 };
    const extremes = [_]u8{ 0, 1, 127, 128, 254, 255 };

    for (counts) |n| {
        const plane: usize = n;
        const rgb = try a.alloc(u8, plane * 3);
        defer a.free(rgb);
        for (0..plane) |p| {
            inline for (0..3) |c| {
                rgb[p * 3 + c] = if (p < extremes.len)
                    extremes[(p + c * 2) % extremes.len]
                else
                    @truncate((p * 53 + c * 97 + 7) % 256);
            }
        }
        const got = try a.alloc(f32, plane * 3);
        defer a.free(got);
        normalizeClipChw(got, rgb, 1, n);
        for (0..plane) |p| {
            inline for (0..3) |c| {
                const want = (@as(f32, @floatFromInt(rgb[p * 3 + c])) / 255.0 - clip_mean[c]) / clip_std[c];
                try testing.expectEqual(@as(u32, @bitCast(want)), @as(u32, @bitCast(got[c * plane + p])));
            }
        }
    }
}
