//! Muse-Glimmer-1.5 image & video preprocessing, prompt token expansion, and cached media tower wrapper.
//!
//! Verified against `processor_config.json`, `MuseGlimmerImageProcessor`, `MuseGlimmerVideoProcessor`,
//! `MuseGlimmerProcessor`, and SGLang PR `#59492`:
//! - **Image:** aspect-ratio-preserving Lanczos-3 resize to multiples of `patch_size * merge_size = 28`,
//!   capped at `max_image_tokens = 4096` (`<= 16,384` patches); rescale `1/255`, normalize `(0.5, 0.5, 0.5)`,
//!   round to BF16, duplicate across `patch_temporal = 2` frames in `(pt, c, py, px)` layout -> `[H*W, 1176]` BF16;
//!   prompt expansion `<|image_start|>` + `N * <|patch|>` + `<|image_end|>`.
//! - **Video:** uniform frame sampling (`fps = 2.0`, `num_frames <= 600`, padded to multiple of `2` by repeating
//!   last frame), Lanczos-3 resize to multiples of `patch_size * merge_size * pool_factor = 56`, capped at
//!   `max_video_frame_tokens = 256` (`<= 4,096` patches/temporal-group); `[grid_t*H*W, 1176]` BF16;
//!   prompt expansion `<|vid_start|>` + per-group `"Time: {ts:.1f}s"` + `N * <|video|>` +
//!   `<|vid_frame_separator|>` / `<|vid_end|>`.

const std = @import("std");
const api = @import("../tensor/api.zig");
const model = @import("../model.zig");
const mw = @import("../model_weights.zig");
const chat = @import("../chat_types.zig");
const arch_media = @import("../arch/media.zig");
const buffers = @import("../tensor/plan/encode_media.zig");
const tokenizer_mod = @import("../text_chat.zig").tokenizer;
const vision_common = @import("../vision_common.zig");
const emb_cache = @import("../vision_emb_cache.zig");
const g_cfg = @import("glimmer_config.zig");
const types = @import("glimmer_types.zig");
const fwd_call = @import("glimmer_forward_call.zig");
const expectError = @import("../test_expect.zig").expectError;

const Allocator = std.mem.Allocator;

pub const mode = @import("../arch/meta.zig").Mode.glimmer;

pub const PATCH_SIZE: u32 = types.vision_patch_size; // 14
pub const MERGE_SIZE: u32 = types.vision_merge_size; // 2
pub const PATCH_TEMPORAL: u32 = types.vision_patch_temporal; // 2
pub const PATCH_FEATURES: u32 = types.vision_patch_features; // 1176
pub const VIDEO_POOL_FACTOR: u32 = types.vision_video_pool_factor; // 2
pub const IMAGE_FACTOR: u32 = PATCH_SIZE * MERGE_SIZE; // 28
pub const VIDEO_FACTOR: u32 = PATCH_SIZE * MERGE_SIZE * VIDEO_POOL_FACTOR; // 56
pub const MAX_IMAGE_TOKENS: u32 = types.vision_max_image_tokens; // 4096
pub const MAX_IMAGE_PATCHES: u64 = @as(u64, MAX_IMAGE_TOKENS) * MERGE_SIZE * MERGE_SIZE; // 16384
pub const MAX_VIDEO_FRAME_TOKENS: u32 = types.vision_max_video_frame_tokens; // 256
pub const MAX_VIDEO_FRAMES: u32 = 600;
pub const DEFAULT_VIDEO_FPS: f64 = 2.0;
pub const DEFAULT_SOURCE_FPS: f64 = 24.0;

// Verified special token IDs from Muse-Glimmer-1.5-30B `tokenizer.json` & `config.json`.
pub const IMAGE_START_TOKEN_ID: u32 = 200080; // <|image_start|>
pub const IMAGE_END_TOKEN_ID: u32 = 200081; // <|image_end|>
pub const VID_START_TOKEN_ID: u32 = 200082; // <|vid_start|>
pub const VID_END_TOKEN_ID: u32 = 200083; // <|vid_end|>
pub const VID_FRAME_SEP_TOKEN_ID: u32 = 200087; // <|vid_frame_separator|>
pub const VIDEO_TOKEN_ID: u32 = 200091; // <|video|>
pub const PATCH_TOKEN_ID: u32 = 200092; // <|patch|>

pub const Grid = struct {
    width: u32,
    height: u32,
    grid_h: u32,
    grid_w: u32,
    tokens: u32,
};

pub fn claims(config: *const model.ModelConfig) bool {
    return config.has_vision and @import("../arch/config.zig").isOf(config, "glimmer");
}

pub fn preproc(config: *const model.ModelConfig) chat.VisionPreproc {
    if (!claims(config)) return .{};
    return .{
        .mode = mode,
        .patch = PATCH_SIZE,
        .tps = PATCH_TEMPORAL,
        .merge = MERGE_SIZE,
        .min_pixels = IMAGE_FACTOR * IMAGE_FACTOR,
        .max_pixels = @intCast(MAX_IMAGE_PATCHES * PATCH_SIZE * PATCH_SIZE),
        .max_tokens = MAX_IMAGE_TOKENS,
        .max_video_tokens = MAX_VIDEO_FRAME_TOKENS,
    };
}

pub fn maxImagePatches(_: chat.VisionPreproc) u64 {
    return MAX_IMAGE_PATCHES;
}

pub fn maxImageRows(_: chat.VisionPreproc) usize {
    return MAX_IMAGE_TOKENS;
}

pub fn imageRows(_: u32, grid_h: u32, grid_w: u32) usize {
    return types.imageRowsOf(grid_h, grid_w) catch 0;
}

pub fn videoRows(_: u32, grid_t: u32, grid_h: u32, grid_w: u32) usize {
    return types.videoRowsOf(grid_t, grid_h, grid_w, VIDEO_POOL_FACTOR) catch 0;
}

pub fn videoResize(vp: chat.VisionPreproc, frames: u32, first_h: u32, first_w: u32, _: u32) ?vision_common.Resized {
    if (frames == 0) return null;
    const g = planVideoGrid(first_w, first_h, VIDEO_POOL_FACTOR, vp.max_video_tokens) orelse return null;
    return .{ .h = g.height, .w = g.width };
}

pub fn testConfig() model.ModelConfig {
    var mc: model.ModelConfig = .{};
    const c: g_cfg.Config = .{ .has_vision_config = true };
    c.applyToModelConfig(&mc);
    return mc;
}

pub fn videoGroupBytes(_: chat.VisionPreproc, grid_h: u32, grid_w: u32) usize {
    return @as(usize, grid_h) *| @as(usize, grid_w) *| PATCH_FEATURES *| @sizeOf(u16);
}

/// Packs one temporal group (`<= 2` RGB8 frames) into `dst_bytes` (`[grid_h * grid_w, 1176]` BF16)
/// using Lanczos-3 resize and exact `(pt, c, py, px)` feature order for `request_media.zig`.
pub fn packVideoGroup(
    a: Allocator,
    _: chat.VisionPreproc,
    rgb_frames: []const []const u8,
    src_hs: []const u32,
    src_ws: []const u32,
    dst_h: u32,
    dst_w: u32,
    dst_bytes: []u8,
) !void {
    if (rgb_frames.len == 0 or rgb_frames.len > PATCH_TEMPORAL or rgb_frames.len != src_hs.len or rgb_frames.len != src_ws.len) return error.InvalidImageBuffer;
    if (dst_h == 0 or dst_w == 0 or dst_h % VIDEO_FACTOR != 0 or dst_w % VIDEO_FACTOR != 0) return error.InvalidImageDimensions;
    const gh: usize = dst_h / PATCH_SIZE;
    const gw: usize = dst_w / PATCH_SIZE;
    _ = types.videoRowsOf(1, @intCast(gh), @intCast(gw), VIDEO_POOL_FACTOR) catch return error.InvalidImageDimensions;
    const n_patches = std.math.mul(usize, gh, gw) catch return error.InvalidImageDimensions;
    const need_bytes = std.math.mul(usize, n_patches, PATCH_FEATURES * @sizeOf(u16)) catch return error.InvalidImageDimensions;
    if (dst_bytes.len != need_bytes) return error.InvalidImageBuffer;

    const r0 = rgb_frames[0];
    const h0 = src_hs[0];
    const w0 = src_ws[0];
    if (h0 == 0 or w0 == 0) return error.InvalidImageDimensions;
    const expected0 = std.math.mul(usize, std.math.mul(usize, h0, w0) catch return error.InvalidImageBuffer, 3) catch return error.InvalidImageBuffer;
    if (r0.len != expected0) return error.InvalidImageBuffer;
    const need_rs0 = h0 != dst_h or w0 != dst_w;
    const f0 = if (need_rs0) try vision_common.resizeRgbU8(a, r0, h0, w0, dst_h, dst_w, .lanczos) else r0;
    defer if (need_rs0) a.free(f0);

    const same_frame = rgb_frames.len == 1 or (rgb_frames[1].ptr == r0.ptr and src_hs[1] == h0 and src_ws[1] == w0);
    const need_rs1 = !same_frame and (src_hs[1] != dst_h or src_ws[1] != dst_w);
    const f1: []const u8 = if (same_frame)
        f0
    else blk: {
        const r1 = rgb_frames[1];
        const h1 = src_hs[1];
        const w1 = src_ws[1];
        if (h1 == 0 or w1 == 0) return error.InvalidImageDimensions;
        const expected1 = std.math.mul(usize, std.math.mul(usize, h1, w1) catch return error.InvalidImageBuffer, 3) catch return error.InvalidImageBuffer;
        if (r1.len != expected1) return error.InvalidImageBuffer;
        break :blk if (need_rs1) try vision_common.resizeRgbU8(a, r1, h1, w1, dst_h, dst_w, .lanczos) else r1;
    };
    defer if (need_rs1) a.free(f1);

    const half_feat: usize = 3 * PATCH_SIZE * PATCH_SIZE;
    const dst = std.mem.bytesAsSlice(u16, dst_bytes);
    for (0..gh) |gy| {
        for (0..gw) |gx| {
            const patch_base = (gy * gw + gx) * PATCH_FEATURES;
            for (0..PATCH_SIZE) |py| {
                const sy = gy * PATCH_SIZE + py;
                for (0..PATCH_SIZE) |px| {
                    const sx = gx * PATCH_SIZE + px;
                    const src_off = (sy * dst_w + sx) * 3;
                    const spatial_off = py * PATCH_SIZE + px;
                    inline for (0..3) |c| {
                        const feat_idx = c * (PATCH_SIZE * PATCH_SIZE) + spatial_off;
                        dst[patch_base + feat_idx] = normPixelBf16(f0[src_off + c]);
                        dst[patch_base + half_feat + feat_idx] = normPixelBf16(f1[src_off + c]);
                    }
                }
            }
        }
    }
}

pub fn scratchBytes(config: *const model.ModelConfig, patches: u64) u64 {
    if (patches == 0) return 0;
    const dim = if (config.hidden_size > 0) config.hidden_size else types.vision_text_hidden_size;
    return types.visionScratchBytes(patches, dim) +| @import("../billing/policy.zig").BILL_MARGIN_BYTES;
}

pub fn mediaBill(config: *const model.ModelConfig, worst_patches: u64, input_bytes: u64, rows: usize) u64 {
    const dim = if (config.hidden_size > 0) config.hidden_size else types.vision_text_hidden_size;
    return buffers.mediaBytes(dim, rows, .bfloat16) +| input_bytes +| scratchBytes(config, worst_patches);
}

// ── Aspect-Ratio-Preserving Smart Resize (Exact MuseGlimmerImageProcessor / VideoProcessor) ──

/// Exact port of `smart_resize(height, width, patch_size=factor, max_tokens)`:
/// picks the integer grid `(ph, pw)` closest to `height / width` with `ph >= 1, pw >= 1, ph * pw <= max_tokens`,
/// returning `(ph * factor, pw * factor)` in pixels.
pub fn smartResize(height: u32, width: u32, factor: u32, max_tokens: u32) ?struct { h: u32, w: u32 } {
    if (height == 0 or width == 0 or factor == 0 or max_tokens == 0) return null;
    const fh: f64 = @floatFromInt(height);
    const fw: f64 = @floatFromInt(width);
    const ff: f64 = @floatFromInt(factor);
    const max_t: f64 = @floatFromInt(max_tokens);

    var ideal_h = fh / ff;
    var ideal_w = fw / ff;
    const ratio = if (ideal_h > 0.0) ideal_w / ideal_h else 1.0;
    if (ideal_h * ideal_w > max_t) {
        ideal_h = @sqrt(max_t / ratio);
        ideal_w = ideal_h * ratio;
    }

    const h_lo: u64 = @intFromFloat(@floor(ideal_h));
    const h_hi: u64 = @intFromFloat(@ceil(ideal_h));
    const w_lo: u64 = @intFromFloat(@floor(ideal_w));
    const w_hi: u64 = @intFromFloat(@ceil(ideal_w));
    const target_ar = fh / fw;

    const cands = [4][2]u64{
        .{ h_lo, w_lo },
        .{ h_lo, w_hi },
        .{ h_hi, w_lo },
        .{ h_hi, w_hi },
    };

    var found = false;
    var best_h: u64 = 1;
    var best_w: u64 = 1;
    var best_err: f64 = std.math.inf(f64);
    for (cands) |cand| {
        const ph = cand[0];
        const pw = cand[1];
        if (ph < 1 or pw < 1) continue;
        const prod = std.math.mul(u64, ph, pw) catch continue;
        if (prod > max_tokens) continue;
        const err = @abs(@as(f64, @floatFromInt(ph)) / @as(f64, @floatFromInt(pw)) - target_ar);
        if (!found or err < best_err) {
            found = true;
            best_h = ph;
            best_w = pw;
            best_err = err;
        }
    }
    if (!found) {
        // Extreme aspect ratio (e.g. 1x20000): clamp to valid (h, w) with h >= 1, w >= 1, h * w <= max_tokens.
        const max_f: f64 = @floatFromInt(max_tokens);
        const rh: u64 = @intFromFloat(std.math.clamp(vision_common.roundHalfEven(ideal_h), 1.0, max_f));
        const rw: u64 = @intFromFloat(std.math.clamp(vision_common.roundHalfEven(ideal_w), 1.0, max_f));
        if (fh >= fw) {
            best_h = std.math.clamp(rh, 1, max_tokens);
            best_w = std.math.clamp(rw, 1, max_tokens / best_h);
        } else {
            best_w = std.math.clamp(rw, 1, max_tokens);
            best_h = std.math.clamp(rh, 1, max_tokens / best_w);
        }
    }
    const best_h_u32 = std.math.cast(u32, best_h) orelse return null;
    const best_w_u32 = std.math.cast(u32, best_w) orelse return null;
    const out_h = std.math.mul(u32, best_h_u32, factor) catch return null;
    const out_w = std.math.mul(u32, best_w_u32, factor) catch return null;
    return .{
        .h = out_h,
        .w = out_w,
    };
}

pub fn planImageGrid(src_w: u32, src_h: u32, max_tokens: u32) ?Grid {
    const cap = if (max_tokens > 0) @min(max_tokens, MAX_IMAGE_TOKENS) else MAX_IMAGE_TOKENS;
    const rs = smartResize(src_h, src_w, IMAGE_FACTOR, cap) orelse return null;
    const gh = rs.h / PATCH_SIZE;
    const gw = rs.w / PATCH_SIZE;
    return .{
        .width = rs.w,
        .height = rs.h,
        .grid_h = gh,
        .grid_w = gw,
        .tokens = (gh / MERGE_SIZE) * (gw / MERGE_SIZE),
    };
}

pub fn planImage(vp: chat.VisionPreproc, src_w: u32, src_h: u32) ?arch_media.ImagePlan {
    const g = planImageGrid(src_w, src_h, vp.max_tokens) orelse return null;
    return .{ .width = g.width, .height = g.height, .grid_h = g.grid_h, .grid_w = g.grid_w };
}

pub fn planVideoGrid(src_w: u32, src_h: u32, pool_factor: u32, max_frame_tokens: u32) ?Grid {
    if (pool_factor == 0 or @as(u64, pool_factor) * pool_factor > types.vision_max_video_compression_ratio) return null;
    const cap = if (max_frame_tokens > 0) @min(max_frame_tokens, MAX_VIDEO_FRAME_TOKENS) else MAX_VIDEO_FRAME_TOKENS;
    const factor = PATCH_SIZE * MERGE_SIZE * pool_factor;
    const rs = smartResize(src_h, src_w, factor, cap) orelse return null;
    const gh = rs.h / PATCH_SIZE;
    const gw = rs.w / PATCH_SIZE;
    const step = MERGE_SIZE * pool_factor;
    return .{
        .width = rs.w,
        .height = rs.h,
        .grid_h = gh,
        .grid_w = gw,
        .tokens = (gh / step) * (gw / step),
    };
}

// ── BF16 Conversion & Patchification ──

/// IEEE-754 float32 -> BF16 round-to-nearest-even.
pub inline fn f32ToBf16(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    if ((bits & 0x7FFF_FFFF) > 0x7F80_0000) return @truncate((bits >> 16) | 0x0040); // NaN
    const lsb = (bits >> 16) & 1;
    return @truncate((bits +% 0x7FFF +% lsb) >> 16);
}

inline fn normPixelBf16(v: u8) u16 {
    // Exact match to `(float32(u8) / 255.0 - 0.5) / 0.5` rounded to BF16.
    const f: f32 = (@as(f32, @floatFromInt(v)) / 255.0 - 0.5) / 0.5;
    return f32ToBf16(f);
}

/// Packs one resized RGB8 image `[H, W, 3]` into `[grid_h * grid_w, 1176]` BF16 bytes,
/// duplicating across `patch_temporal = 2` frames in exact `(pt, c, py, px)` feature order.
pub fn patchifyImageRgbBf16(a: Allocator, rgb: []const u8, height: u32, width: u32) ![]u8 {
    if (height == 0 or width == 0 or height % PATCH_SIZE != 0 or width % PATCH_SIZE != 0) {
        return error.InvalidImageDimensions;
    }
    const expected_rgb = std.math.mul(usize, std.math.mul(usize, height, width) catch return error.InvalidImageBuffer, 3) catch return error.InvalidImageBuffer;
    if (rgb.len != expected_rgb) return error.InvalidImageBuffer;

    const gh: usize = height / PATCH_SIZE;
    const gw: usize = width / PATCH_SIZE;
    const n_patches = std.math.mul(usize, gh, gw) catch return error.InvalidImageDimensions;
    const out_len = std.math.mul(usize, n_patches, PATCH_FEATURES * @sizeOf(u16)) catch return error.InvalidImageDimensions;
    const half_feat: usize = 3 * PATCH_SIZE * PATCH_SIZE; // 588
    const out_bytes = try a.alloc(u8, out_len);
    errdefer a.free(out_bytes);
    const dst = std.mem.bytesAsSlice(u16, out_bytes);

    for (0..gh) |gy| {
        for (0..gw) |gx| {
            const patch_base = (gy * gw + gx) * PATCH_FEATURES;
            for (0..PATCH_SIZE) |py| {
                const sy = gy * PATCH_SIZE + py;
                for (0..PATCH_SIZE) |px| {
                    const sx = gx * PATCH_SIZE + px;
                    const src_off = (sy * width + sx) * 3;
                    const spatial_off = py * PATCH_SIZE + px;
                    inline for (0..3) |c| {
                        const bf = normPixelBf16(rgb[src_off + c]);
                        const feat_idx = c * (PATCH_SIZE * PATCH_SIZE) + spatial_off;
                        dst[patch_base + feat_idx] = bf; // pt = 0
                        dst[patch_base + half_feat + feat_idx] = bf; // pt = 1 (duplicate)
                    }
                }
            }
        }
    }
    return out_bytes;
}

/// Resizes one RGB8 image with Pillow-compatible LANCZOS-3 and packs `[grid_h * grid_w, 1176]` BF16 bytes.
pub fn preprocessImage(a: Allocator, rgb: []const u8, src_h: u32, src_w: u32, max_tokens: u32) !struct {
    pixels: []u8,
    grid: Grid,
} {
    const g = planImageGrid(src_w, src_h, max_tokens) orelse return error.InvalidImageDimensions;
    const expected_rgb = std.math.mul(usize, std.math.mul(usize, src_h, src_w) catch return error.InvalidImageBuffer, 3) catch return error.InvalidImageBuffer;
    if (rgb.len != expected_rgb) return error.InvalidImageBuffer;
    const resized = if (g.height == src_h and g.width == src_w)
        rgb
    else
        try vision_common.resizeRgbU8(a, rgb, src_h, src_w, g.height, g.width, .lanczos);
    defer if (g.height != src_h or g.width != src_w) a.free(resized);
    const pixels = try patchifyImageRgbBf16(a, resized, g.height, g.width);
    return .{ .pixels = pixels, .grid = g };
}

pub fn decodeImage(a: Allocator, rgb: []const u8, src_h: u32, src_w: u32, vp: chat.VisionPreproc) ?chat.ImageData {
    const out = preprocessImage(a, rgb, src_h, src_w, vp.max_tokens) catch return null;
    return .{
        .pixels = out.pixels,
        .width = out.grid.width,
        .height = out.grid.height,
        .grid_h = out.grid.grid_h,
        .grid_w = out.grid.grid_w,
    };
}

// ── Video Sampling & Preprocessing ──

pub const SampledFrames = struct {
    indices: []u32, // always a multiple of PATCH_TEMPORAL (padded by repeating last frame)
    group_timestamps: []f64, // [indices.len / 2] timestamp of first frame in each temporal group

    pub fn deinit(self: *SampledFrames, a: Allocator) void {
        a.free(self.indices);
        a.free(self.group_timestamps);
    }
};

/// Exact uniform video frame sampler (`fps = 2.0`, `num_frames <= 600`, padded to multiple of `2`).
pub fn sampleVideoFrames(
    a: Allocator,
    total_frames: u32,
    source_fps: f64,
    max_frames: u32,
    target_fps: f64,
) !SampledFrames {
    if (total_frames == 0) return error.EmptyVideo;
    const src_fps = if (std.math.isFinite(source_fps) and source_fps > 0.0) source_fps else DEFAULT_SOURCE_FPS;
    const samp_fps = if (std.math.isFinite(target_fps) and target_fps > 0.0) target_fps else DEFAULT_VIDEO_FPS;
    const cap_frames = if (max_frames > 0) @min(max_frames, MAX_VIDEO_FRAMES) else MAX_VIDEO_FRAMES;
    const limit = @min(cap_frames, total_frames);

    const raw_f = @floor(@as(f64, @floatFromInt(total_frames)) * samp_fps / src_fps);
    const raw_clamped = if (std.math.isFinite(raw_f))
        std.math.clamp(raw_f, 0.0, @as(f64, @floatFromInt(limit)))
    else
        @as(f64, @floatFromInt(limit));
    const raw_n: u32 = @intFromFloat(raw_clamped);
    var n = @min(@max(PATCH_TEMPORAL, raw_n), limit);
    n = @max(PATCH_TEMPORAL, (n / PATCH_TEMPORAL) * PATCH_TEMPORAL);
    n = @min(n, limit);

    // Pad odd frame count (e.g., single-frame clip) to a multiple of PATCH_TEMPORAL by repeating last frame.
    const rem = n % PATCH_TEMPORAL;
    const padded_n = if (rem == 0) n else n + (PATCH_TEMPORAL - rem);
    const grid_t = padded_n / PATCH_TEMPORAL;

    const indices = try a.alloc(u32, padded_n);
    errdefer a.free(indices);
    const group_ts = try a.alloc(f64, grid_t);
    errdefer a.free(group_ts);

    for (0..n) |i| {
        const idx: u32 = if (n <= 1)
            0
        else
            @intFromFloat(@floor(@as(f64, @floatFromInt(i)) * @as(f64, @floatFromInt(total_frames - 1)) / @as(f64, @floatFromInt(n - 1))));
        indices[i] = @min(idx, total_frames - 1);
    }
    for (n..padded_n) |i| indices[i] = indices[n - 1];
    for (0..grid_t) |g| {
        group_ts[g] = @as(f64, @floatFromInt(indices[g * PATCH_TEMPORAL])) / src_fps;
    }
    return .{ .indices = indices, .group_timestamps = group_ts };
}

pub const VideoPreprocResult = struct {
    pixels: []u8, // [grid_t * grid_h * grid_w, 1176] BF16 bytes
    grid_t: u32,
    grid_h: u32,
    grid_w: u32,
    tokens_per_group: u32,
    group_timestamps: []f64,

    pub fn deinit(self: *VideoPreprocResult, a: Allocator) void {
        a.free(self.pixels);
        a.free(self.group_timestamps);
    }

    pub fn totalRows(self: VideoPreprocResult) usize {
        return @as(usize, self.grid_t) * self.tokens_per_group;
    }
};

/// Preprocesses decoded RGB8 video frames (`frames[f]` = `[src_h, src_w, 3]` RGB8):
/// uniform sampling (`fps=2.0`, `<= 600` frames, padded to multiple of 2) -> LANCZOS-3 resize to multiple
/// of `patch * merge * pool_factor = 56` (`<= 256` tokens/group) -> `[grid_t * grid_h * grid_w, 1176]` BF16.
pub fn preprocessVideoFrames(
    a: Allocator,
    frames: []const []const u8,
    src_h: u32,
    src_w: u32,
    source_fps: f64,
    pool_factor: u32,
    do_sample: bool,
) !VideoPreprocResult {
    if (frames.len == 0) return error.EmptyVideo;
    const g = planVideoGrid(src_w, src_h, pool_factor, MAX_VIDEO_FRAME_TOKENS) orelse return error.InvalidImageDimensions;
    const expected_bytes = std.math.mul(usize, std.math.mul(usize, src_h, src_w) catch return error.InvalidImageBuffer, 3) catch return error.InvalidImageBuffer;
    for (frames) |f| if (f.len != expected_bytes) return error.InvalidImageBuffer;

    var sampled: SampledFrames = undefined;
    if (do_sample) {
        const frame_count = std.math.cast(u32, frames.len) orelse return error.InvalidImageBuffer;
        sampled = try sampleVideoFrames(a, frame_count, source_fps, MAX_VIDEO_FRAMES, DEFAULT_VIDEO_FPS);
    } else {
        const src_fps = if (std.math.isFinite(source_fps) and source_fps > 0.0) source_fps else DEFAULT_VIDEO_FPS;
        const n: usize = @min(frames.len, MAX_VIDEO_FRAMES);
        const rem = n % PATCH_TEMPORAL;
        const padded_n = if (rem == 0) n else n + (PATCH_TEMPORAL - rem);
        const grid_t = padded_n / PATCH_TEMPORAL;
        const idxs = try a.alloc(u32, padded_n);
        errdefer a.free(idxs);
        const ts = try a.alloc(f64, grid_t);
        errdefer a.free(ts);
        for (0..n) |i| idxs[i] = @intCast(i);
        for (n..padded_n) |i| idxs[i] = idxs[n - 1];
        for (0..grid_t) |gi| ts[gi] = @as(f64, @floatFromInt(idxs[gi * PATCH_TEMPORAL])) / src_fps;
        sampled = .{ .indices = idxs, .group_timestamps = ts };
    }
    defer a.free(sampled.indices);
    errdefer a.free(sampled.group_timestamps);

    const grid_t: u32 = @intCast(sampled.indices.len / PATCH_TEMPORAL);
    const patches_per_group: usize = @as(usize, g.grid_h) * g.grid_w;
    const total_patches: usize = @as(usize, grid_t) * patches_per_group;
    const half_feat: usize = 3 * PATCH_SIZE * PATCH_SIZE; // 588
    const out_bytes = try a.alloc(u8, total_patches * PATCH_FEATURES * @sizeOf(u16));
    errdefer a.free(out_bytes);
    const dst = std.mem.bytesAsSlice(u16, out_bytes);

    const needs_resize = g.height != src_h or g.width != src_w;
    for (0..grid_t) |tg| {
        const idx0 = sampled.indices[tg * PATCH_TEMPORAL + 0];
        const idx1 = sampled.indices[tg * PATCH_TEMPORAL + 1];
        const f0 = if (needs_resize)
            try vision_common.resizeRgbU8(a, frames[idx0], src_h, src_w, g.height, g.width, .lanczos)
        else
            frames[idx0];
        defer if (needs_resize) a.free(f0);
        const f1 = if (idx1 == idx0)
            f0
        else if (needs_resize)
            try vision_common.resizeRgbU8(a, frames[idx1], src_h, src_w, g.height, g.width, .lanczos)
        else
            frames[idx1];
        defer if (needs_resize and idx1 != idx0) a.free(f1);

        const group_base = tg * patches_per_group;
        for (0..g.grid_h) |gy| {
            for (0..g.grid_w) |gx| {
                const patch_base = (group_base + gy * g.grid_w + gx) * PATCH_FEATURES;
                for (0..PATCH_SIZE) |py| {
                    const sy = gy * PATCH_SIZE + py;
                    for (0..PATCH_SIZE) |px| {
                        const sx = gx * PATCH_SIZE + px;
                        const src_off = (sy * g.width + sx) * 3;
                        const spatial_off = py * PATCH_SIZE + px;
                        inline for (0..3) |c| {
                            const feat_idx = c * (PATCH_SIZE * PATCH_SIZE) + spatial_off;
                            dst[patch_base + feat_idx] = normPixelBf16(f0[src_off + c]);
                            dst[patch_base + half_feat + feat_idx] = normPixelBf16(f1[src_off + c]);
                        }
                    }
                }
            }
        }
    }

    return .{
        .pixels = out_bytes,
        .grid_t = grid_t,
        .grid_h = g.grid_h,
        .grid_w = g.grid_w,
        .tokens_per_group = g.tokens,
        .group_timestamps = sampled.group_timestamps,
    };
}

// ── Prompt Token Expansion (Image & Video) ──

/// Expands one image into `<|image_start|>` + `N * <|patch|>` + `<|image_end|>`.
/// Returns `N` (the number of vision feature rows).
pub fn expandImageTokens(a: Allocator, out: *std.ArrayList(u32), grid_h: u32, grid_w: u32) !usize {
    return expandImageTokensWithId(a, out, grid_h, grid_w, PATCH_TOKEN_ID);
}

fn expandImageTokensWithId(a: Allocator, out: *std.ArrayList(u32), grid_h: u32, grid_w: u32, patch_token_id: u32) !usize {
    const rows = try types.imageRowsOf(grid_h, grid_w);
    try out.ensureUnusedCapacity(a, rows + 2);
    out.appendAssumeCapacity(IMAGE_START_TOKEN_ID);
    out.appendNTimesAssumeCapacity(patch_token_id, rows);
    out.appendAssumeCapacity(IMAGE_END_TOKEN_ID);
    return rows;
}

/// Sushi `MediaVTable.expand_image`-compatible hook.
pub fn expandImage(
    a: Allocator,
    out: *std.ArrayList(u32),
    items: *std.ArrayList(chat.PlacedMedia),
    config: *const model.ModelConfig,
    _: ?*const tokenizer_mod.Tokenizer,
    im: chat.ImageData,
    token: u32,
) !usize {
    const expected_tok = if (config.image_token_id > 0) config.image_token_id else PATCH_TOKEN_ID;
    if (token != expected_tok) return error.MediaLayoutUnsupported;
    const start = out.items.len;
    const rows = try expandImageTokensWithId(a, out, im.grid_h, im.grid_w, token);
    errdefer out.shrinkRetainingCapacity(start);
    try items.append(a, .{ .kind = .image, .start = start, .rows = rows, .token_len = out.items.len - start });
    return rows;
}

const MAX_TIMESTAMP_SEC: f64 = 1.0e15;

/// Formats one temporal group timestamp string `"Time: {ts:.1f}s"`, sanitizing non-finite, negative,
/// or extreme magnitudes so caller-supplied tiny `fps` never triggers `error.NoSpaceLeft` or `"infs"`.
pub fn formatGroupTimestamp(buf: []u8, ts_sec: f64) ![]const u8 {
    const clean_ts: f64 = if (!std.math.isFinite(ts_sec) or ts_sec < 0.0)
        0.0
    else
        @min(ts_sec, MAX_TIMESTAMP_SEC);
    return std.fmt.bufPrint(buf, "Time: {d:.1}s", .{clean_ts});
}

/// Expands one video into `<|vid_start|>` + per-group (`"Time: {ts:.1f}s"` + `N * <|video|>` +
/// `<|vid_frame_separator|>` / `<|vid_end|>`). Returns total video feature rows (`grid_t * tokens_per_group`).
pub fn expandVideoTokens(
    a: Allocator,
    out: *std.ArrayList(u32),
    tokenizer: ?*const tokenizer_mod.Tokenizer,
    grid_t: u32,
    grid_h: u32,
    grid_w: u32,
    pool_factor: u32,
    group_timestamps: ?[]const f64,
    fallback_fps: f64,
) !usize {
    return expandVideoTokensWithId(a, out, tokenizer, grid_t, grid_h, grid_w, pool_factor, group_timestamps, fallback_fps, VIDEO_TOKEN_ID);
}

fn expandVideoTokensWithId(
    a: Allocator,
    out: *std.ArrayList(u32),
    tokenizer: ?*const tokenizer_mod.Tokenizer,
    grid_t: u32,
    grid_h: u32,
    grid_w: u32,
    pool_factor: u32,
    group_timestamps: ?[]const f64,
    fallback_fps: f64,
    video_token_id: u32,
) !usize {
    const total_rows = try types.videoRowsOf(grid_t, grid_h, grid_w, pool_factor);
    const tokens_per_group = total_rows / grid_t;
    const eff_fps = if (std.math.isFinite(fallback_fps) and fallback_fps > 0.0) fallback_fps else DEFAULT_VIDEO_FPS;

    const start = out.items.len;
    errdefer out.shrinkRetainingCapacity(start);

    try out.append(a, VID_START_TOKEN_ID);
    var ts_buf: [64]u8 = undefined;
    for (0..grid_t) |g| {
        const ts: f64 = if (group_timestamps) |tss|
            if (g < tss.len) tss[g] else if (tss.len > 0) tss[tss.len - 1] else 0.0
        else
            @as(f64, @floatFromInt(g * PATCH_TEMPORAL)) / eff_fps;

        if (tokenizer) |tok| {
            const ts_text = try formatGroupTimestamp(&ts_buf, ts);
            const ts_ids = try tok.encode(a, ts_text);
            defer a.free(ts_ids);
            try out.appendSlice(a, ts_ids);
        }
        try out.appendNTimes(a, video_token_id, tokens_per_group);
        try out.append(a, if (g + 1 < grid_t) VID_FRAME_SEP_TOKEN_ID else VID_END_TOKEN_ID);
    }
    return total_rows;
}

/// Sushi `MediaVTable.expand_video`-compatible hook.
pub fn expandVideo(
    a: Allocator,
    out: *std.ArrayList(u32),
    config: *const model.ModelConfig,
    tokenizer: ?*const tokenizer_mod.Tokenizer,
    video: chat.VideoData,
    expected_rows: usize,
) !void {
    const video_tok = if (config.video_token_id > 0) config.video_token_id else VIDEO_TOKEN_ID;
    const start = out.items.len;
    const rows = try expandVideoTokensWithId(
        a,
        out,
        tokenizer,
        video.grid_t,
        video.grid_h,
        video.grid_w,
        VIDEO_POOL_FACTOR,
        null,
        video.fps,
        video_tok,
    );
    if (expected_rows != 0 and rows != expected_rows) {
        out.shrinkRetainingCapacity(start);
        return error.MediaLayoutUnsupported;
    }
}

// ── Media Tower Wrapper with Host-RAM Content-Addressed Vision Embedding Cache ──

pub fn initTower(a: Allocator, config: model.ModelConfig, weights: *mw.Weights) !Tower {
    if (!claims(&config)) return error.MissingVisionWeights;
    var vcfg: types.VisionConfig = if (g_cfg.Config.ofPtr(&config)) |c| c.vision else .{};
    if (config.hidden_size > 0) vcfg.text_hidden_size = config.hidden_size;
    return Tower.init(a, vcfg, weights, 0);
}

pub const Tower = struct {
    encoder: *types.TowerOpaque,
    cache: emb_cache.VisionEmbCache,
    dim: u32,

    pub fn init(a: Allocator, cfg: types.VisionConfig, weights: *const mw.Weights, cache_budget_bytes: u64) !Tower {
        const encoder = try fwd_call.visionTowerInit(a, cfg, weights);
        return .{
            .encoder = encoder,
            .cache = emb_cache.VisionEmbCache.init(a, cache_budget_bytes),
            .dim = cfg.text_hidden_size,
        };
    }

    pub fn deinit(self: *Tower) void {
        self.cache.deinit();
        fwd_call.visionTowerDeinit(self.encoder);
    }

    pub fn ownStream(_: *const Tower) ?api.Stream {
        return api.stream();
    }

    pub fn makeMedia(self: *const Tower, rows: usize) !api.Arr {
        return buffers.makeMedia(self.dim, rows, .bfloat16);
    }

    /// `[grid_h * grid_w, 1176]` BF16 -> `[1, N_out, text_hidden]` BF16.
    pub fn forward(self: *const Tower, patches: api.Arr, grid_h: u32, grid_w: u32) !api.Arr {
        const rows = try fwd_call.visionTowerEncodeImage(self.encoder, patches, grid_h, grid_w);
        defer api.free(rows);
        return api.reshape(rows, &.{ 1, -1, @intCast(self.dim) });
    }

    /// `[grid_t * grid_h * grid_w, 1176]` BF16 -> `[1, N_out, text_hidden]` BF16.
    pub fn forwardVideo(self: *const Tower, patches: api.Arr, grid_t: u32, grid_h: u32, grid_w: u32) !api.Arr {
        const rows = try fwd_call.visionTowerEncodeVideo(self.encoder, patches, grid_t, grid_h, grid_w);
        defer api.free(rows);
        return api.reshape(rows, &.{ 1, -1, @intCast(self.dim) });
    }

    /// Encodes one still image (`pixels` = BF16 `[grid_h * grid_w, 1176]` bytes) into `media[row0..row0+rows]`,
    /// reusing host-RAM `VisionEmbCache` on content-hash hits. Matches `MediaVTable.tower_encode_into`.
    pub fn encodeInto(self: *Tower, _: *@import("../trunk.zig").Trunk, media: *api.Arr, row0: usize, pixels: []const u8, grid_h: u32, grid_w: u32) !void {
        const rows = try types.imageRowsOf(grid_h, grid_w);
        const expected = @as(usize, grid_h) * grid_w * PATCH_FEATURES * @sizeOf(u16);
        if (pixels.len != expected) return error.InvalidVisionPatches;

        const scope = api.enter(api.stream());
        defer scope.end();

        const key = emb_cache.keyDecoded(grid_h, grid_w, pixels);
        if (self.cache.get(key)) |hit| {
            const need_hit_bytes = std.math.mul(usize, rows, @as(usize, self.dim) * @sizeOf(u16)) catch 0;
            if (hit.rows == rows and hit.out_dim == self.dim and hit.dtype_raw == @backingInt(api.Dtype.bfloat16) and hit.bytes.len == need_hit_bytes) {
                const cached = try api.newData(hit.bytes.ptr, &.{ 1, @intCast(rows), @intCast(self.dim) }, .bfloat16);
                defer api.free(cached);
                try buffers.writeRows(media, row0, cached, self.dim, api.stream());
                return;
            }
        }

        const patches = try api.newData(pixels.ptr, &.{ @intCast(grid_h * grid_w), PATCH_FEATURES }, .bfloat16);
        defer api.free(patches);
        const encoded = try self.forward(patches, grid_h, grid_w);
        defer api.free(encoded);
        if (self.cache.max_bytes > 0) {
            const raw_out = try api.data(u8, encoded);
            self.cache.putCopy(key, @intCast(rows), self.dim, @backingInt(api.Dtype.bfloat16), raw_out);
        }
        try buffers.writeRows(media, row0, encoded, self.dim, api.stream());
    }

    /// Encodes one video (`pixels` = BF16 `[grid_t * grid_h * grid_w, 1176]` bytes) into `media[row0..row0+rows]`.
    /// Matches `MediaVTable.tower_encode_video_into`.
    pub fn encodeVideoInto(self: *Tower, _: *@import("../trunk.zig").Trunk, media: *api.Arr, row0: usize, pixels: []const u8, grid_t: u32, grid_h: u32, grid_w: u32) !void {
        const pf = try fwd_call.visionTowerPoolFactor(self.encoder);
        _ = try types.videoRowsOf(grid_t, grid_h, grid_w, pf);
        const total_patches: usize = @as(usize, grid_t) * grid_h * grid_w;
        if (pixels.len != total_patches * PATCH_FEATURES * @sizeOf(u16)) return error.InvalidVisionPatches;

        const scope = api.enter(api.stream());
        defer scope.end();

        const patches = try api.newData(pixels.ptr, &.{ @intCast(total_patches), PATCH_FEATURES }, .bfloat16);
        defer api.free(patches);
        const encoded = try self.forwardVideo(patches, grid_t, grid_h, grid_w);
        defer api.free(encoded);
        try buffers.writeRows(media, row0, encoded, self.dim, api.stream());
    }
};

// ── Host Unit Tests (No GPU Required) ──

test "glimmer_media: aspect-ratio-preserving smartResize for images (mult 28, <=4096) and video (mult 56, <=256)" {
    const t = std.testing;
    try t.expect(planImageGrid(0, 100, 0) == null);

    // Exact 224x224 -> 16x16 patches, 64 tokens
    const g224 = planImageGrid(224, 224, 0).?;
    try t.expectEqual(Grid{ .width = 224, .height = 224, .grid_h = 16, .grid_w = 16, .tokens = 64 }, g224);

    // Huge 4096x2048 image -> capped at <= 4096 tokens, multiple of 28, ~2:1 aspect preserved
    const g4k = planImageGrid(4096, 2048, 0).?;
    try t.expectEqual(@as(u32, 0), g4k.width % IMAGE_FACTOR);
    try t.expectEqual(@as(u32, 0), g4k.height % IMAGE_FACTOR);
    try t.expect(g4k.tokens <= MAX_IMAGE_TOKENS);
    try t.expect(@as(u64, g4k.grid_h) * g4k.grid_w <= MAX_IMAGE_PATCHES);

    // Tiny 10x10 -> clamped to 28x28 (2x2 patches, 1 token)
    const gtiny = planImageGrid(10, 10, 0).?;
    try t.expectEqual(Grid{ .width = 28, .height = 28, .grid_h = 2, .grid_w = 2, .tokens = 1 }, gtiny);

    // Video 1920x1080 -> multiple of 56, <= 256 tokens/group (<= 4096 patches/group)
    const gv = planVideoGrid(1920, 1080, VIDEO_POOL_FACTOR, 0).?;
    try t.expectEqual(@as(u32, 0), gv.width % VIDEO_FACTOR);
    try t.expectEqual(@as(u32, 0), gv.height % VIDEO_FACTOR);
    try t.expect(gv.tokens <= MAX_VIDEO_FRAME_TOKENS);
    try t.expect(@as(u64, gv.grid_h) * gv.grid_w <= 4096);

    // Extreme aspect ratios must strictly stay <= max_tokens.
    const ext_wide = smartResize(1, 20000, VIDEO_FACTOR, MAX_VIDEO_FRAME_TOKENS).?;
    try t.expectEqual(@as(u32, 0), ext_wide.h % VIDEO_FACTOR);
    try t.expectEqual(@as(u32, 0), ext_wide.w % VIDEO_FACTOR);
    try t.expect(@as(u64, ext_wide.h / VIDEO_FACTOR) * (ext_wide.w / VIDEO_FACTOR) <= MAX_VIDEO_FRAME_TOKENS);

    const ext_tall = smartResize(20000, 1, IMAGE_FACTOR, MAX_IMAGE_TOKENS).?;
    try t.expectEqual(@as(u32, 0), ext_tall.h % IMAGE_FACTOR);
    try t.expectEqual(@as(u32, 0), ext_tall.w % IMAGE_FACTOR);
    try t.expect(@as(u64, ext_tall.h / IMAGE_FACTOR) * (ext_tall.w / IMAGE_FACTOR) <= MAX_IMAGE_TOKENS);

    try t.expect(planVideoGrid(224, 224, 8, 0) == null);
}

test "glimmer_media: preprocessVideoFrames OOM error paths have zero double-free or leak" {
    const t = std.testing;
    const base_a = t.allocator;
    const fbytes: usize = 56 * 56 * 3;
    const f0 = try base_a.alloc(u8, fbytes);
    defer base_a.free(f0);
    @memset(f0, 128);
    const frames = [2][]const u8{ f0, f0 };

    for (0..6) |fail_idx| {
        var fa = std.testing.FailingAllocator.init(base_a, .{ .fail_index = fail_idx });
        if (preprocessVideoFrames(fa.allocator(), &frames, 56, 56, 2.0, VIDEO_POOL_FACTOR, false)) |res_val| {
            var res = res_val;
            res.deinit(fa.allocator());
            break;
        } else |err| {
            try t.expectEqual(error.OutOfMemory, err);
        }
    }
}

test "glimmer_media: image patchify (pt, c, py, px) layout and static temporal duplication" {
    const t = std.testing;
    const a = t.allocator;
    // 28x28 RGB image -> 2x2 patches = 4 rows x 1176 BF16
    var rgb: [28 * 28 * 3]u8 = undefined;
    for (0..28 * 28) |p| {
        rgb[p * 3 + 0] = @intCast(p % 256);
        rgb[p * 3 + 1] = @intCast((p * 3) % 256);
        rgb[p * 3 + 2] = 255;
    }
    const pixels = try patchifyImageRgbBf16(a, &rgb, 28, 28);
    defer a.free(pixels);
    try t.expectEqual(@as(usize, 4 * PATCH_FEATURES * 2), pixels.len);

    const bf = std.mem.bytesAsSlice(u16, pixels);
    // Patch (0, 0), pixel (0, 0): R=0 -> -1.0 (0xBF80), G=0 -> -1.0, B=255 -> +1.0 (0x3F80)
    try t.expectEqual(@as(u16, 0xBF80), bf[0]); // pt=0, c=0
    try t.expectEqual(@as(u16, 0xBF80), bf[196]); // pt=0, c=1
    try t.expectEqual(@as(u16, 0x3F80), bf[392]); // pt=0, c=2
    // pt=1 is an exact duplicate of pt=0 (offset 588)
    try t.expectEqualSlices(u8, pixels[0 .. 588 * 2], pixels[588 * 2 .. 1176 * 2]);
}

test "glimmer_media: video uniform sampling, odd-frame padding, and prompt token expansion" {
    const t = std.testing;
    const a = t.allocator;

    // 240 frames @ 24 fps (10s) at target 2.0 fps => 20 sampled frames => 10 temporal groups.
    var s10 = try sampleVideoFrames(a, 240, 24.0, MAX_VIDEO_FRAMES, DEFAULT_VIDEO_FPS);
    defer s10.deinit(a);
    try t.expectEqual(@as(usize, 20), s10.indices.len);
    try t.expectEqual(@as(usize, 10), s10.group_timestamps.len);
    try t.expectEqual(@as(u32, 0), s10.indices[0]);
    try t.expectEqual(@as(u32, 239), s10.indices[19]);
    try t.expectApproxEqAbs(@as(f64, 0.0), s10.group_timestamps[0], 1e-6);

    // 1-frame clip => padded to 2 frames by repeating frame 0 => 1 temporal group.
    var s1 = try sampleVideoFrames(a, 1, 24.0, MAX_VIDEO_FRAMES, DEFAULT_VIDEO_FPS);
    defer s1.deinit(a);
    try t.expectEqualSlices(u32, &.{ 0, 0 }, s1.indices);

    // Very long video => capped at 600 frames (300 groups).
    var slong = try sampleVideoFrames(a, 100000, 24.0, MAX_VIDEO_FRAMES, DEFAULT_VIDEO_FPS);
    defer slong.deinit(a);
    try t.expectEqual(@as(usize, 600), slong.indices.len);
    try t.expectEqual(@as(usize, 300), slong.group_timestamps.len);

    // Image prompt expansion: <|image_start|> + 4*<|patch|> + <|image_end|>
    var img_ids: std.ArrayList(u32) = .empty;
    defer img_ids.deinit(a);
    const img_rows = try expandImageTokens(a, &img_ids, 4, 4);
    try t.expectEqual(@as(usize, 4), img_rows);
    try t.expectEqualSlices(u32, &.{ IMAGE_START_TOKEN_ID, PATCH_TOKEN_ID, PATCH_TOKEN_ID, PATCH_TOKEN_ID, PATCH_TOKEN_ID, IMAGE_END_TOKEN_ID }, img_ids.items);
    try expectError(error.InvalidImageGrid, expandImageTokens(a, &img_ids, 3, 4));

    // Video prompt expansion (no tokenizer -> verifies start/video/separator/end structure)
    var vid_ids: std.ArrayList(u32) = .empty;
    defer vid_ids.deinit(a);
    const vid_rows = try expandVideoTokens(a, &vid_ids, null, 2, 8, 8, VIDEO_POOL_FACTOR, &.{ 0.0, 1.0 }, 2.0);
    try t.expectEqual(@as(usize, 8), vid_rows); // 2 groups * (2*2) = 8
    try t.expectEqualSlices(u32, &.{
        VID_START_TOKEN_ID,
        VIDEO_TOKEN_ID,
        VIDEO_TOKEN_ID,
        VIDEO_TOKEN_ID,
        VIDEO_TOKEN_ID,
        VID_FRAME_SEP_TOKEN_ID,
        VIDEO_TOKEN_ID,
        VIDEO_TOKEN_ID,
        VIDEO_TOKEN_ID,
        VIDEO_TOKEN_ID,
        VID_END_TOKEN_ID,
    }, vid_ids.items);

    var ts_buf: [32]u8 = undefined;
    try t.expectEqualStrings("Time: 1.5s", try formatGroupTimestamp(&ts_buf, 1.5));

    // Shared MediaVTable video hooks: videoResize (mult 56), videoRows (vcr=4 pool), packVideoGroup -> BF16 patches.
    const vp: chat.VisionPreproc = .{
        .mode = mode,
        .patch = PATCH_SIZE,
        .tps = PATCH_TEMPORAL,
        .merge = MERGE_SIZE,
        .max_tokens = MAX_IMAGE_TOKENS,
        .max_video_tokens = MAX_VIDEO_FRAME_TOKENS,
    };
    const vrs = videoResize(vp, 4, 112, 112, IMAGE_FACTOR).?;
    try t.expectEqual(@as(u32, 112), vrs.h);
    try t.expectEqual(@as(u32, 112), vrs.w);
    try t.expect(videoResize(vp, 0, 112, 112, IMAGE_FACTOR) == null);
    try t.expectEqual(@as(usize, 8), videoRows(MERGE_SIZE, 2, 8, 8)); // 2 groups * (8/4)*(8/4) = 8 (4x smaller than imageRows)
    const gbytes = videoGroupBytes(vp, 4, 4);
    try t.expectEqual(@as(usize, 16 * PATCH_FEATURES * 2), gbytes);
    const f_rgb = try a.alloc(u8, 56 * 56 * 3);
    defer a.free(f_rgb);
    @memset(f_rgb, 255);
    const packed_grp = try a.alloc(u8, gbytes);
    defer a.free(packed_grp);
    try packVideoGroup(a, vp, &.{ f_rgb, f_rgb }, &.{ 56, 56 }, &.{ 56, 56 }, 56, 56, packed_grp);
    const packed_u16 = std.mem.bytesAsSlice(u16, packed_grp);
    try t.expectEqual(@as(u16, 0x3F80), packed_u16[0]); // +1.0 BF16
    try t.expectEqual(@as(u16, 0x3F80), packed_u16[588]); // pt=1 +1.0 BF16
}

test "glimmer_media: edge-case hardening (tiny/non-finite fps, max_frames=1, smartResize overflow, packVideoGroup bounds, expandVideo OOM)" {
    const t = std.testing;
    const a = t.allocator;

    // 1. smartResize must return null instead of panicking on u32 pixel overflow.
    try t.expect(smartResize(1, std.math.maxInt(u32), 2, std.math.maxInt(u32)) == null);
    try t.expect(smartResize(1, 1, 28, 4096) != null);
    const s1x1 = smartResize(1, 1, IMAGE_FACTOR, MAX_IMAGE_TOKENS).?;
    try t.expectEqual(@as(u32, IMAGE_FACTOR), s1x1.h);
    try t.expectEqual(@as(u32, IMAGE_FACTOR), s1x1.w);

    // 2. sampleVideoFrames handles tiny/non-finite fps without @intFromFloat panic and respects max_frames=1.
    var s_tiny = try sampleVideoFrames(a, 1000, 1e-10, MAX_VIDEO_FRAMES, DEFAULT_VIDEO_FPS);
    defer s_tiny.deinit(a);
    try t.expectEqual(@as(usize, MAX_VIDEO_FRAMES), s_tiny.indices.len);

    var s_inf = try sampleVideoFrames(a, 240, std.math.inf(f64), MAX_VIDEO_FRAMES, std.math.inf(f64));
    defer s_inf.deinit(a);
    try t.expectEqual(@as(usize, 20), s_inf.indices.len);

    var s_one = try sampleVideoFrames(a, 10, 24.0, 1, 2.0);
    defer s_one.deinit(a);
    try t.expectEqualSlices(u32, &.{ 0, 0 }, s_one.indices);

    // 3. formatGroupTimestamp & expandVideoTokens handle tiny/inf/NaN fps without NoSpaceLeft or "infs"/"nans".
    var ts_buf: [64]u8 = undefined;
    try t.expectEqualStrings("Time: 0.0s", try formatGroupTimestamp(&ts_buf, std.math.nan(f64)));
    try t.expectEqualStrings("Time: 0.0s", try formatGroupTimestamp(&ts_buf, std.math.inf(f64)));
    try t.expectEqualStrings("Time: 0.0s", try formatGroupTimestamp(&ts_buf, -5.0));
    const huge_ts = try formatGroupTimestamp(&ts_buf, 1e200);
    try t.expect(huge_ts.len > 0 and std.mem.indexOf(u8, huge_ts, "inf") == null);

    // expandVideoTokens OOM partway through appending (after VID_START fits in existing capacity)
    // must roll back partial appends to `out` cleanly.
    var small_buf: [16]u8 = undefined; // holds at most 4 u32 tokens
    var fba = std.heap.FixedBufferAllocator.init(&small_buf);
    var out_oom: std.ArrayList(u32) = .empty;
    defer out_oom.deinit(fba.allocator());
    try out_oom.ensureTotalCapacityPrecise(fba.allocator(), 2);
    out_oom.appendAssumeCapacity(42);
    try expectError(error.OutOfMemory, expandVideoTokens(fba.allocator(), &out_oom, null, 2, 16, 16, VIDEO_POOL_FACTOR, null, 1e-200));
    try t.expectEqualSlices(u32, &.{42}, out_oom.items);

    // 4. packVideoGroup rejects >2 frames, 0-dim sources, and oversized targets cleanly (no overflow/panic).
    const vp: chat.VisionPreproc = .{
        .mode = mode,
        .patch = PATCH_SIZE,
        .tps = PATCH_TEMPORAL,
        .merge = MERGE_SIZE,
        .max_tokens = MAX_IMAGE_TOKENS,
        .max_video_tokens = MAX_VIDEO_FRAME_TOKENS,
    };
    const f_rgb = try a.alloc(u8, 56 * 56 * 3);
    defer a.free(f_rgb);
    @memset(f_rgb, 0);
    const out_grp = try a.alloc(u8, videoGroupBytes(vp, 4, 4));
    defer a.free(out_grp);
    try expectError(error.InvalidImageBuffer, packVideoGroup(a, vp, &.{ f_rgb, f_rgb, f_rgb }, &.{ 56, 56, 56 }, &.{ 56, 56, 56 }, 56, 56, out_grp));
    try expectError(error.InvalidImageDimensions, packVideoGroup(a, vp, &.{""}, &.{0}, &.{56}, 56, 56, out_grp));
    try expectError(error.InvalidImageDimensions, packVideoGroup(a, vp, &.{f_rgb}, &.{56}, &.{56}, 56 * 32, 56 * 32, out_grp));
    try expectError(error.InvalidImageBuffer, patchifyImageRgbBf16(a, "", std.math.maxInt(u32) - (std.math.maxInt(u32) % PATCH_SIZE), std.math.maxInt(u32) - (std.math.maxInt(u32) % PATCH_SIZE)));
}

test "glimmer_media: bit-exact patchify parity against PyTorch golden inputs" {
    const io = std.testing.io;
    const t = std.testing;
    const a = t.allocator;
    const golden_dir_c = std.c.getenv("GLIMMER_VISION_GOLDEN_DIR") orelse return error.SkipZigTest;
    const golden_dir = std.mem.span(golden_dir_c);
    const img_check = try std.fs.path.join(a, &.{ golden_dir, "img_224x224_rgb.bin" });
    defer a.free(img_check);
    std.Io.Dir.cwd().access(io, img_check, .{}) catch return error.SkipZigTest;

    var gdir = try std.Io.Dir.cwd().openDir(io, golden_dir, .{});
    defer gdir.close(io);

    // 1. Image 224x224 bit-exact check
    {
        const rgb = try gdir.readFileAlloc(io, "img_224x224_rgb.bin", a, .limited(4 << 20));
        defer a.free(rgb);
        const want = try gdir.readFileAlloc(io, "img_224x224_input_patches.bf16", a, .limited(4 << 20));
        defer a.free(want);
        const got = try preprocessImage(a, rgb, 224, 224, 0);
        defer a.free(got.pixels);
        try t.expectEqualSlices(u8, want, got.pixels);
    }

    // 2. Video 4x224x224 bit-exact check
    {
        const rgb_all = try gdir.readFileAlloc(io, "vid_4x224x224_rgb.bin", a, .limited(4 << 20));
        defer a.free(rgb_all);
        const want = try gdir.readFileAlloc(io, "vid_4x224x224_input_patches.bf16", a, .limited(4 << 20));
        defer a.free(want);
        const fbytes: usize = 224 * 224 * 3;
        const frames = [4][]const u8{
            rgb_all[0 * fbytes ..][0..fbytes],
            rgb_all[1 * fbytes ..][0..fbytes],
            rgb_all[2 * fbytes ..][0..fbytes],
            rgb_all[3 * fbytes ..][0..fbytes],
        };
        var got = try preprocessVideoFrames(a, &frames, 224, 224, 2.0, VIDEO_POOL_FACTOR, false);
        defer got.deinit(a);
        try t.expectEqual(@as(u32, 2), got.grid_t);
        try t.expectEqual(@as(u32, 16), got.grid_h);
        try t.expectEqual(@as(u32, 16), got.grid_w);
        try t.expectEqual(@as(u32, 16), got.tokens_per_group);
        try t.expectEqualSlices(u8, want, got.pixels);
    }
}
