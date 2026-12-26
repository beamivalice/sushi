//! Media of the loaded arch: its vision tower, its image processor and the prompt rows an image or a video holds.
//! Type-erased `Tower` handle dispatched via `arch/vtable.zig` (zero `registry.zig`).
const std = @import("std");
const mlx = @import("../tensor.zig");
const chat = @import("../chat_types.zig");
const catalog_mod = @import("../checkpoint_catalog.zig");
const model = @import("../model.zig");
const model_parse = @import("../model_parse.zig");
const model_weights = @import("../model_weights.zig");
const tokenizer_mod = @import("../text_chat.zig").tokenizer;
const vision_common = @import("../vision_common_types.zig");
const meta = @import("meta.zig");
const handles = @import("handles.zig");
const config_types = @import("config_types.zig");
const vtable = @import("vtable.zig");

pub const Mode = meta.Mode;
pub const modeNamed = meta.modeNamed;
pub const ImagePlan = config_types.ImagePlan;
pub const Mrope = config_types.Mrope;

/// Soft-token rows a patch-grid tower produces for one block: its merged grid.
pub fn gridRows(grid_t: u32, grid_h: u32, grid_w: u32, merge: u32) usize {
    const m = @max(merge, 1);
    return @as(usize, grid_t) * (grid_h / m) * (grid_w / m);
}

fn ofConfig(config: *const model.ModelConfig) ?*const vtable.ArchVTable {
    for (vtable.all()) |vt| if (vt.media.claims(config)) return vt;
    return null;
}

fn ofMode(mode: Mode) ?*const vtable.ArchVTable {
    for (vtable.all()) |vt| if (vt.media.mode == mode) return vt;
    return null;
}

/// Whether an enabled arch claims the config's tower.
pub fn claimed(config: *const model.ModelConfig) bool {
    return ofConfig(config) != null;
}

/// Zero-I/O check against the open `CheckpointCatalog` for whether the pack ships vision weights.
/// Returns `true` when the arch has not yet implemented `dynamic_vision` so resident loads degrade via `init_tower`.
pub fn hasVisionWeights(catalog: *const catalog_mod.CheckpointCatalog, config: *const model.ModelConfig) bool {
    const vt = ofConfig(config) orelse return false;
    if (vt.media.dynamic_vision) |dv| return dv.has_vision_weights(catalog, config);
    return true;
}

/// Peak attach bytes `B_attach` reported by the arch for dynamic vision mode (honoring `vision_bf16`), or null if unimplemented.
pub fn visionAttachBytes(catalog: *const catalog_mod.CheckpointCatalog, config: *const model.ModelConfig, vision_bf16: bool) ?u64 {
    const vt = ofConfig(config) orelse return null;
    if (vt.media.dynamic_vision) |dv| return dv.vision_attach_bytes(catalog, config, vision_bf16);
    return null;
}

/// True when the arch claiming `config` implements `attach_tower` for on-demand dynamic vision.
pub fn supportsDynamicVision(config: *const model.ModelConfig) bool {
    const vt = ofConfig(config) orelse return false;
    const dv = vt.media.dynamic_vision orelse return false;
    return dv.attach_tower != null;
}

/// True when the arch claiming `config` writes encoded image rows into a Cooler media buffer.
pub fn writesMediaForConfig(config: *const model.ModelConfig) bool {
    const vt = ofConfig(config) orelse return false;
    return vt.media.tower_make_media != null and vt.media.tower_encode_into != null;
}

/// True when the arch claiming `config` implements a video forward path.
pub fn supportsVideoForConfig(config: *const model.ModelConfig) bool {
    const vt = ofConfig(config) orelse return false;
    return vt.media.tower_forward_video != null;
}

/// Whether an enabled arch declares this processor mode.
pub fn servesMode(mode: Mode) bool {
    return ofMode(mode) != null;
}

pub fn preproc(config: *const model.ModelConfig) chat.VisionPreproc {
    const vt = ofConfig(config) orelse return .{};
    return vt.media.preproc(config);
}

/// Type-erased resident image tower of a served model, owning its weights and GPU stream.
pub const Tower = struct {
    pub inline fn toOpaque(self: *Tower) *handles.MediaTowerOpaque {
        return @ptrCast(self);
    }
    pub inline fn fromOpaque(p: *handles.MediaTowerOpaque) *Tower {
        return @ptrCast(@alignCast(p));
    }

    handle: handles.MediaTowerHandle,

    /// `error.MissingVisionWeights` when no arch claims the config.
    pub fn init(allocator: std.mem.Allocator, config: model.ModelConfig, weights: *model_weights.Weights) !Tower {
        const vt = ofConfig(&config) orelse return error.MissingVisionWeights;
        const ptr = try vt.media.init_tower(allocator, config, weights.toOpaque()).unwrap();
        return .{ .handle = .{ .tag = vt.tag, .ptr = ptr, .allocator = allocator } };
    }

    /// Dynamic on-demand attach: loads vision-only weights inside the arch unit and returns an owned `Tower`
    /// whose `deinit()` frees both the tower and its backing weights.
    pub fn attachDynamic(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8, config: model.ModelConfig) !Tower {
        const vt = ofConfig(&config) orelse return error.MissingVisionWeights;
        const dv = vt.media.dynamic_vision orelse return error.DynamicVisionUnsupported;
        const f = dv.attach_tower orelse return error.DynamicVisionUnsupported;
        const ptr = try f(io, allocator, model_dir, config).unwrap();
        return .{ .handle = .{ .tag = vt.tag, .ptr = ptr, .allocator = allocator } };
    }

    /// Optional zero-weight dry tower for Cooler load-time encode-plan recording when dynamic vision is detached.
    /// Returns null when the arch does not provide `init_dry_tower_for_plan`.
    pub fn initDryForPlan(allocator: std.mem.Allocator, config: model.ModelConfig) !?Tower {
        const vt = ofConfig(&config) orelse return null;
        const dv = vt.media.dynamic_vision orelse return null;
        const f = dv.init_dry_tower_for_plan orelse return null;
        const ptr = try f(allocator, config).unwrap();
        return .{ .handle = .{ .tag = vt.tag, .ptr = ptr, .allocator = allocator } };
    }

    pub fn deinit(self: *Tower) void {
        vtable.get(self.handle.tag).media.deinit_tower(self.handle.ptr, self.handle.allocator);
    }

    /// Downcasts the opaque tower handle to `T` when its tag matches `tag`.
    pub fn as(self: *Tower, comptime tag: meta.Tag, comptime T: type) ?*T {
        if (self.handle.tag != tag) return null;
        return @ptrCast(@alignCast(self.handle.ptr));
    }

    /// Const downcast of the opaque tower handle to `T` when its tag matches `tag`.
    pub fn asConst(self: *const Tower, comptime tag: meta.Tag, comptime T: type) ?*const T {
        if (self.handle.tag != tag) return null;
        return @ptrCast(@alignCast(self.handle.ptr));
    }

    pub fn ownStream(self: *const Tower) ?mlx.mlx_stream {
        if (vtable.get(self.handle.tag).media.tower_own_stream) |f| return f(self.handle.ptr);
        return null;
    }

    pub fn forward(self: *Tower, patches: mlx.mlx_array, grid_h: u32, grid_w: u32) !mlx.mlx_array {
        return vtable.get(self.handle.tag).media.tower_forward(self.handle.ptr, patches, grid_h, grid_w).unwrap();
    }

    pub fn writesMedia(self: *const Tower) bool {
        if (vtable.get(self.handle.tag).media.tower_writes_media) |f| return f(self.handle.ptr);
        return false;
    }

    pub fn makeMedia(self: *Tower, rows: usize) !mlx.mlx_array {
        if (vtable.get(self.handle.tag).media.tower_make_media) |f| return f(self.handle.ptr, rows).unwrap();
        return error.NoMediaBuffer;
    }

    pub fn encodeInto(self: *Tower, xfm: *@import("../trunk.zig").Trunk, media: *mlx.mlx_array, row0: usize, pixels: []const u8, grid_h: u32, grid_w: u32) !void {
        if (vtable.get(self.handle.tag).media.tower_encode_into) |f| return f(self.handle.ptr, xfm.toOpaque(), media, row0, pixels, grid_h, grid_w).unwrap();
        return error.NoMediaBuffer;
    }

    pub fn forwardVideo(self: *Tower, patches: mlx.mlx_array, grid_t: u32, grid_h: u32, grid_w: u32) !mlx.mlx_array {
        if (vtable.get(self.handle.tag).media.tower_forward_video) |f| return f(self.handle.ptr, patches, grid_t, grid_h, grid_w).unwrap();
        return error.NoVideoEncoder;
    }

    pub fn supportsVideo(self: *const Tower) bool {
        return vtable.get(self.handle.tag).media.tower_forward_video != null;
    }
};

pub fn scratchBytes(config: *const model.ModelConfig, patches: u64) u64 {
    const vt = ofConfig(config) orelse return 0;
    return vt.media.scratch_bytes(config, patches);
}

pub fn mediaBill(config: *const model.ModelConfig, worst: u64, input_bytes: u64, rows: usize) ?u64 {
    const vt = ofConfig(config) orelse return null;
    if (vt.media.media_bill) |f| return f(config, worst, input_bytes, rows);
    return null;
}

pub fn imagePastPlan(config: *const model.ModelConfig, images: []const chat.ImageData) ?usize {
    if (mediaBill(config, 0, 0, 0) == null) return null;
    const vp = preproc(config);
    const most = maxImagePatches(vp);
    const most_rows = maxImageRows(vp);
    const vt_opt = ofConfig(config);
    for (images, 0..) |img, i| {
        if (@as(u64, img.grid_h) * img.grid_w > most) return i;
        if (most_rows > 0) {
            const rows: usize = if (vt_opt) |vt|
                if (vt.media.planned_image_rows) |f| f(vp, img) else imageRows(config, vp.merge, img.grid_h, img.grid_w)
            else
                imageRows(config, vp.merge, img.grid_h, img.grid_w);
            if (rows > most_rows) return i;
        }
    }
    return null;
}

pub fn maxImagePatches(vp: chat.VisionPreproc) u64 {
    const pixel_cap = vision_common.effectivePixelBounds(vp.min_pixels, vp.max_pixels).max / @max(@as(u64, vp.patch) * vp.patch, 1);
    const vt = ofMode(vp.mode) orelse return pixel_cap;
    if (vt.media.max_image_patches) |f| return f(vp);
    return pixel_cap;
}

pub fn maxImageRows(vp: chat.VisionPreproc) usize {
    const vt = ofMode(vp.mode) orelse return @intCast(maxImagePatches(vp) / (@max(@as(u64, vp.merge), 1) * @max(@as(u64, vp.merge), 1)));
    if (vt.media.max_image_rows) |f| return f(vp);
    return @intCast(maxImagePatches(vp) / (@max(@as(u64, vp.merge), 1) * @max(@as(u64, vp.merge), 1)));
}

pub fn encodeBillFor(config: *const model.ModelConfig, worst: u64, input_bytes: u64, rows: usize) u64 {
    if (mediaBill(config, worst, input_bytes, rows)) |bytes| return bytes;
    const output_bytes = @as(u64, rows) * @max(config.qv_out_hidden, 1) * 2;
    return scratchBytes(config, worst) + input_bytes + 3 * output_bytes;
}

pub fn largestImageEncodeBytes(config: *const model.ModelConfig) u64 {
    const vp = preproc(config);
    const patches = maxImagePatches(vp);
    const patch_bytes: u64 = 3 * @as(u64, config.qv_temporal_patch) * config.qv_patch * config.qv_patch * 4;
    return encodeBillFor(config, patches, patches * patch_bytes, maxImageRows(vp));
}

pub fn imageRows(config: *const model.ModelConfig, merge: u32, grid_h: u32, grid_w: u32) usize {
    const vt = ofConfig(config) orelse return gridRows(1, grid_h, grid_w, merge);
    if (vt.media.image_rows) |f| return f(merge, grid_h, grid_w);
    return gridRows(1, grid_h, grid_w, merge);
}

pub fn expandVideo(
    allocator: std.mem.Allocator,
    out: *std.ArrayList(u32),
    config: *const model.ModelConfig,
    tokenizer: ?*const tokenizer_mod.Tokenizer,
    video: chat.VideoData,
    rows: usize,
    token: u32,
) !void {
    const vt = ofConfig(config) orelse return out.appendNTimes(allocator, token, rows);
    if (vt.media.expand_video) |f| return f(allocator, out, config, if (tokenizer) |t| t.toOpaqueConst() else null, video, rows).unwrap();
    return out.appendNTimes(allocator, token, rows);
}

pub fn mropePositions(
    allocator: std.mem.Allocator,
    prompt_ids: []const u32,
    images: []const chat.ImageData,
    videos: []const chat.VideoData,
    config: *const model.ModelConfig,
) !Mrope {
    const vt = ofConfig(config) orelse return .{};
    if (vt.media.mrope_positions) |f| return f(allocator, prompt_ids, images, videos, config).unwrap();
    return .{};
}

pub fn planImage(vp: chat.VisionPreproc, src_w: u32, src_h: u32) ?ImagePlan {
    const vt = ofMode(vp.mode) orelse return null;
    if (vt.media.plan_image) |f| return f(vp, src_w, src_h);
    const resize = vt.media.resize orelse return null;
    const factor = std.math.mul(u32, vp.patch, vp.merge) catch return null;
    if (factor == 0 or vp.tps == 0) return null;
    const rs = resize(vp, factor, src_h, src_w);
    return .{ .width = rs.w, .height = rs.h, .grid_h = rs.h / vp.patch, .grid_w = rs.w / vp.patch };
}

pub fn decodesItself(vp: chat.VisionPreproc) bool {
    const vt = ofMode(vp.mode) orelse return false;
    return vt.media.decode_image != null;
}

pub fn decodeImage(allocator: std.mem.Allocator, rgb: []const u8, src_h: u32, src_w: u32, vp: chat.VisionPreproc) ?chat.ImageData {
    const vt = ofMode(vp.mode) orelse return null;
    if (vt.media.decode_image) |f| return f(allocator, rgb, src_h, src_w, vp);
    return null;
}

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
    const vt = ofMode(vp.mode) orelse return error.NoPatchGridProcessor;
    if (vt.media.normalize_chw) |f| return f(allocator, vp, dst, rgb, src_h, src_w, dst_h, dst_w, frames).unwrap();
    return error.NoPatchGridProcessor;
}

pub fn hasVideo(vp: chat.VisionPreproc) bool {
    const vt = ofMode(vp.mode) orelse return false;
    return vt.media.video_resize != null;
}

pub fn videoResize(vp: chat.VisionPreproc, frames: u32, first_h: u32, first_w: u32, factor: u32) ?vision_common.Resized {
    const vt = ofMode(vp.mode) orelse return null;
    if (vt.media.video_resize) |f| return f(vp, frames, first_h, first_w, factor);
    return null;
}

pub fn testConfig(model_type: []const u8) ?model.ModelConfig {
    const tag = meta.ofModelType(model_type) orelse return null;
    const vt = vtable.getOpt(tag) orelse return null;
    if (vt.media.test_config) |f| return f();
    return null;
}

pub fn quantGroupAtLoad(key: []const u8, bf16: bool, dims: []const u64) ?u32 {
    for (vtable.all()) |vt| {
        if (vt.media.quant_group_at_load) |f| if (f(key, bf16, dims)) |g| return g;
    }
    return null;
}

pub fn expandImage(
    allocator: std.mem.Allocator,
    out: *std.ArrayList(u32),
    items: *std.ArrayList(chat.PlacedMedia),
    config: *const model.ModelConfig,
    tokenizer: ?*const tokenizer_mod.Tokenizer,
    im: chat.ImageData,
    token: u32,
) !?usize {
    const vt = ofConfig(config) orelse return null;
    if (vt.media.expand_image) |f| return try f(allocator, out, items, config, if (tokenizer) |t| t.toOpaqueConst() else null, im, token).unwrap();
    return null;
}

pub fn decodeTilePayload(allocator: std.mem.Allocator, encoded: []const u8, vp: chat.VisionPreproc) ?chat.ImageData {
    const vt = ofMode(vp.mode) orelse return null;
    if (vt.media.decode_tile_payload) |f| return f(allocator, encoded, vp);
    return null;
}

pub fn tileExpansionHooks(config: *const model.ModelConfig) ?struct {
    vp: chat.VisionPreproc,
    needs: *const fn (chat.VisionPreproc, chat.ImageData) bool,
    expand_raw: *const fn (std.mem.Allocator, []const u8, u32, u32, chat.VisionPreproc, *std.ArrayList(chat.ImageData), *std.ArrayList([]u8)) @import("../err_name.zig").Result(usize),

    pub fn expand(self: @This(), a: std.mem.Allocator, rgb: []const u8, w: u32, h: u32, vp: chat.VisionPreproc, imgs: *std.ArrayList(chat.ImageData), bufs: *std.ArrayList([]u8)) !usize {
        return self.expand_raw(a, rgb, w, h, vp, imgs, bufs).unwrap();
    }
} {
    const vt = ofConfig(config) orelse return null;
    const needs = vt.media.needs_tile_expansion orelse return null;
    const expand_raw = vt.media.expand_rgb_to_tile_images orelse return null;
    return .{ .vp = vt.media.preproc(config), .needs = needs, .expand_raw = expand_raw };
}

test "at most one arch claims a parsed config, whatever the claim order" {
    const docs = [_][]const u8{
        @embedFile("../fixtures/model-configs/qwen4_exp.json"),
    };
    for (docs) |doc| {
        const config = try model_parse.parseConfigFromJson(std.testing.allocator, doc);
        try std.testing.expect(claimCount(&config) <= 1);
    }
    const dsv = testConfig("deepseek_v41") orelse return;
    try std.testing.expect(claimCount(&dsv) <= 1);
}

fn claimCount(config: *const model.ModelConfig) usize {
    var n: usize = 0;
    for (vtable.all()) |vt| {
        if (vt.media.claims(config)) n += 1;
    }
    return n;
}

test "a config no arch claims has no tower, no scratch and no image processor" {
    const config = model.ModelConfig{};
    try std.testing.expectEqual(Mode.none, preproc(&config).mode);
    try std.testing.expectEqual(@as(u64, 0), scratchBytes(&config, 1000));
    try std.testing.expectEqual(@as(usize, 9), imageRows(&config, 2, 6, 6));
    try std.testing.expectEqual(@as(?ImagePlan, null), planImage(.{}, 100, 100));
    try std.testing.expect(!hasVideo(.{}));
    try std.testing.expect(!decodesItself(.{}));
    const none = try mropePositions(std.testing.allocator, &.{ 1, 2 }, &.{}, &.{}, &config);
    try std.testing.expectEqual(@as(?[]const i32, null), none.pos);
}

test "capability sub-structs wire coherently across all registered arch vtables" {
    var dynamic_vision_count: usize = 0;
    var slot_request_count: usize = 0;
    var prefix_state_count: usize = 0;
    var draft_head_count: usize = 0;
    for (vtable.all()) |vt| {
        if (vt.media.dynamic_vision != null) dynamic_vision_count += 1;
        if (vt.state.keepsRequest()) {
            slot_request_count += 1;
            try std.testing.expect(vt.state.slot_request != null);
        }
        if (vt.prefix.ownsState()) {
            prefix_state_count += 1;
            const pe = vtable.prefixEntryOf(vt);
            try std.testing.expect(pe.reset != null and pe.restore_disk != null and pe.restore_entry != null);
        }
        if (vt.drafter.hasHead()) draft_head_count += 1;
        try std.testing.expectEqual(vt.media.decode_image != null, decodesItself(.{ .mode = vt.media.mode }));
        try std.testing.expectEqual(vt.media.video_resize != null, hasVideo(.{ .mode = vt.media.mode }));
    }
    try std.testing.expect(dynamic_vision_count > 0);
    try std.testing.expect(slot_request_count > 0);
    try std.testing.expect(prefix_state_count > 0);
    try std.testing.expect(draft_head_count > 0);
}
