//! Hy4.1-flash's media slot (`arch/media.zig`): BF16/F32 ViT tower + merger (`hy4_vision.zig`)
//! over smart-resized bicubic raster patches `(C, P, P)`, zero-MLX Cooler `tensor_ops.zig`,
//! static-bill wide encoding (`hy4_encode_plan.zig`), and automatic host-RAM `vision_emb_cache`
//! reuse via `vision_queue.zig`.
const std = @import("std");
const catalog_mod = @import("../checkpoint_catalog.zig");
const model = @import("../model.zig");
const model_weights = @import("../model_weights.zig");
const api = @import("../tensor/api.zig");
const chat = @import("../text_chat.zig").chat;
const log = @import("../log.zig");
const Ops = @import("../tensor_ops.zig").Ops;
const vision_common = @import("../vision_common.zig");
const arch_media = @import("../arch/media.zig");
const mrope = @import("../mrope.zig");
const hy4_config = @import("hy4_config.zig");
const hy4_load = @import("hy4_load.zig");
const hy4_vision = @import("hy4_forward_call.zig").vision;
const hy4_encode_plan = @import("hy4_encode_plan.zig");

pub const mode = .hy4flash;

const min_pixels: u32 = hy4_config.vision_min_pixels;
const max_pixels: u32 = hy4_config.vision_max_pixels;

pub const Tower = struct {
    tower: hy4_vision.Tower,
    out_hidden: u32,
    owned_weights: ?model_weights.Weights = null,

    pub fn deinit(self: *Tower) void {
        self.tower.deinit();
        if (self.owned_weights) |*w| {
            w.deinit();
            self.owned_weights = null;
        }
    }

    pub fn ownStream(_: *const Tower) ?api.Stream {
        return api.stream();
    }

    pub fn makeMedia(self: *Tower, rows: usize) !api.Arr {
        return hy4_encode_plan.makeMedia(self.tower.v, rows);
    }

    /// Writes one image's encoded rows into `media` starting at `row0`.
    /// Content-addressed repeat images are served from `vision_emb_cache` automatically by `vision_queue.zig`.
    pub fn encodeInto(self: *Tower, xfm: *@import("../trunk.zig").Trunk, media: *api.Arr, row0: usize, pixels: []const u8, grid_h: u32, grid_w: u32) !void {
        const m = @import("hy4_state.zig").ofConst(xfm).model orelse return error.Hy4ModelMissing;
        return hy4_encode_plan.run(m.plans, &self.tower, media, row0, pixels, grid_h, grid_w);
    }

    pub fn forward(self: *Tower, patches: api.Arr, grid_h: u32, grid_w: u32) !api.Arr {
        var o: Ops = .{ .s = api.stream() };
        defer o.deinit();
        const rows = try self.tower.forward(&o, patches, grid_h, grid_w, null);
        const out = try o.result(try o.reshape(rows, &.{ 1, -1, @intCast(self.out_hidden) }));
        errdefer api.free(out);
        try api.eval(out);
        return out;
    }
};

pub fn claims(config: *const model.ModelConfig) bool {
    const c = hy4_config.ofPtr(config) orelse return false;
    return c.vision != null;
}

pub fn preproc(config: *const model.ModelConfig) chat.VisionPreproc {
    const v = (hy4_config.ofPtr(config) orelse return .{}).vision orelse return .{};
    return .{ .mode = .hy4flash, .patch = v.patch, .tps = 1, .merge = v.merge, .min_pixels = min_pixels, .max_pixels = max_pixels };
}

pub fn hasVisionWeights(catalog: *const catalog_mod.CheckpointCatalog, config: *const model.ModelConfig) bool {
    return hy4_load.hasVisionWeights(catalog, config);
}

pub fn visionAttachBytes(catalog: *const catalog_mod.CheckpointCatalog, config: *const model.ModelConfig, vision_bf16: bool) ?u64 {
    return hy4_load.visionAttachBytes(catalog, config, vision_bf16);
}

pub fn initTower(allocator: std.mem.Allocator, config: model.ModelConfig, weights: *model_weights.Weights) !Tower {
    const v = (hy4_config.ofPtr(&config) orelse return error.MissingVisionWeights).vision orelse return error.MissingVisionWeights;
    if (weights.get(hy4_load.canonical_vision_weight) == null) return error.MissingVisionWeights;
    var tower = try hy4_vision.Tower.init(allocator, v, weights);
    errdefer tower.deinit();
    try tower.warmEngine();
    log.info("Vision encoder: Hy4.1-flash ViT (depth={d}, hidden={d}, heads={d}, merge={d}, out_hidden={d})\n", .{ v.layers, v.hidden, v.heads, v.merge, v.out_hidden });
    return .{ .tower = tower, .out_hidden = v.out_hidden };
}

/// On-demand dynamic tower attach: loads ONLY `vit.*` vision shards into unpinned `WeightArena` slabs
/// (zero `mlock(2)`), initializes `Hy4Vision`, and owns the backing `Weights` inside `Tower` so
/// `deinit_tower` releases both tower and slabs inside `hy4flash`.
pub fn attachTower(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8, config: model.ModelConfig) !Tower {
    const v = (hy4_config.ofPtr(&config) orelse return error.MissingVisionWeights).vision orelse return error.MissingVisionWeights;
    var owned = try hy4_load.loadVisionWeightsUnpinned(io, allocator, model_dir, &config);
    errdefer owned.deinit();
    var tower = try hy4_vision.Tower.init(allocator, v, &owned);
    errdefer tower.deinit();
    try tower.warmEngineDynamic();
    log.info("Vision encoder: Hy4.1-flash ViT attached dynamically (depth={d}, hidden={d}, heads={d}, merge={d}, out_hidden={d}, codec={s})\n", .{
        v.layers, v.hidden, v.heads, v.merge, v.out_hidden, tower.codecTag(),
    });
    return .{ .tower = tower, .out_hidden = v.out_hidden, .owned_weights = owned };
}

/// Zero-SSD-I/O dry phantom tower for load-time `planRecord` (`p.encode`) and cold PSO warmup when
/// dynamic vision stays detached at load, respecting the open catalog's FAST8 vs BF16 codec.
pub fn initDryTowerForPlan(allocator: std.mem.Allocator, config: model.ModelConfig) !Tower {
    const v = (hy4_config.ofPtr(&config) orelse return error.MissingVisionWeights).vision orelse return error.MissingVisionWeights;
    const cat = hy4_load.activeCatalogFor(&config);
    var owned = try hy4_load.initDryVisionWeights(allocator, &config, cat);
    errdefer owned.deinit();
    var tower = try hy4_vision.Tower.init(allocator, v, &owned);
    errdefer tower.deinit();
    try tower.warmEngineDry();
    return .{ .tower = tower, .out_hidden = v.out_hidden, .owned_weights = owned };
}

pub fn scratchBytes(config: *const model.ModelConfig, patches: u64) u64 {
    const v = (hy4_config.ofPtr(config) orelse return 0).vision orelse return 0;
    if (patches == 0) return 0;
    const m: u64 = v.merge;
    if (m == 0) return std.math.maxInt(u64);
    const held = hy4_vision.encodeHeldBytes(v, hy4_vision.attn_query_rows, @max(patches / m, m), m) catch |e| {
        log.err("hy_v4_flash: the vision encode's bill: {t}\n", .{e});
        return std.math.maxInt(u64);
    };
    return held +| @import("../billing/policy.zig").BILL_MARGIN_BYTES;
}

pub fn mediaBill(config: *const model.ModelConfig, _: u64, input_bytes: u64, rows: usize) u64 {
    const v = (hy4_config.ofPtr(config) orelse return 0).vision orelse return 0;
    return hy4_encode_plan.mediaBytes(v, rows) +| input_bytes;
}

fn bounds(vp: chat.VisionPreproc) vision_common.PixelBounds {
    return vision_common.effectivePixelBounds(vp.min_pixels, vp.max_pixels);
}

pub fn maxImagePatches(vp: chat.VisionPreproc) u64 {
    return bounds(vp).max / @max(@as(u64, vp.patch) * vp.patch, 1);
}

pub fn maxImageRows(vp: chat.VisionPreproc) usize {
    const merge: u64 = @max(vp.merge, 1);
    return @intCast(2 * (maxImagePatches(vp) / (merge * merge)));
}

pub fn imageRows(merge: u32, grid_h: u32, grid_w: u32) usize {
    const m: usize = @max(merge, 1);
    return (@as(usize, grid_h) / m) * (@as(usize, grid_w) / m + 1);
}

pub fn mropePositions(allocator: std.mem.Allocator, prompt_ids: []const u32, images: []const chat.ImageData, _: []const chat.VideoData, config: *const model.ModelConfig) !arch_media.Mrope {
    if (images.len == 0) return .{};
    const merge = config.qv_merge;
    if (merge == 0 or config.vision_start_token_id == config.image_token_id) return error.MalformedVisionSequence;
    const grids = try allocator.alloc(mrope.ImageGrid, images.len);
    defer allocator.free(grids);
    var cursor: usize = 0;
    for (images, grids) |im, *grid| {
        if (im.grid_h == 0 or im.grid_w == 0 or im.grid_h % merge != 0 or im.grid_w % merge != 0) return error.MalformedVisionSequence;
        // The shared indexer assumes each grid fits its expanded placeholder run.
        const start = cursor + (std.mem.indexOfScalar(u32, prompt_ids[cursor..], config.image_token_id) orelse return error.MalformedVisionSequence);
        if (start == 0 or prompt_ids[start - 1] != config.vision_start_token_id) return error.MalformedVisionSequence;
        const rows = imageRows(merge, im.grid_h, im.grid_w);
        if (rows > prompt_ids.len - start) return error.MalformedVisionSequence;
        cursor = start + rows;
        for (prompt_ids[start..cursor]) |id| if (id != config.image_token_id) return error.MalformedVisionSequence;

        // A learned newline occupies one extra column AFTER spatial merge.
        grid.* = .{ .t = 1, .h = im.grid_h / merge, .w = im.grid_w / merge + 1 };
    }
    if (std.mem.indexOfScalar(u32, prompt_ids[cursor..], config.image_token_id) != null) return error.MalformedVisionSequence;
    // Video grids are not populated here; pass an unreachable sentinel so a literal
    // `[vision_start, video_token_id]` (or default `video_token_id == 0`) never fails with MissingVideoGrid.
    var ri = try mrope.getRopeIndex(allocator, prompt_ids, grids, &.{}, config.image_token_id, std.math.maxInt(u32), config.vision_start_token_id, 1);
    defer ri.deinit();
    const total = prompt_ids.len;
    const flat = try allocator.alloc(i32, 3 * total);
    for (ri.pos, 0..) |axis, i| @memcpy(flat[i * total ..][0..total], axis);
    return .{ .pos = flat, .total = total, .delta = ri.delta };
}

pub fn planImage(vp: chat.VisionPreproc, src_w: u32, src_h: u32) ?arch_media.ImagePlan {
    const factor = std.math.mul(u32, vp.patch, vp.merge) catch return null;
    if (factor == 0 or src_w == 0 or src_h == 0) return null;
    const b = bounds(vp);
    const r = vision_common.smartResizeImage(src_h, src_w, factor, b.min, b.max);
    return .{ .width = r.w, .height = r.h, .grid_h = r.h / vp.patch, .grid_w = r.w / vp.patch };
}

pub fn decodeImage(allocator: std.mem.Allocator, rgb: []const u8, src_h: u32, src_w: u32, vp: chat.VisionPreproc) ?chat.ImageData {
    const plan = planImage(vp, src_w, src_h) orelse return null;
    const rgb_pixels = std.math.mul(usize, src_h, src_w) catch return null;
    const rgb_len = std.math.mul(usize, rgb_pixels, 3) catch return null;
    if (rgb.len < rgb_len) return null;
    const h: usize = plan.height;
    const w: usize = plan.width;
    const p: usize = vp.patch;
    const hw = std.math.mul(usize, h, w) catch return null;
    const chw_len = std.math.mul(usize, 3, hw) catch return null;
    const chw = allocator.alloc(f32, chw_len) catch return null;
    defer allocator.free(chw);
    vision_common.resizeRgbNormalizedChw(allocator, chw, rgb[0..rgb_len], src_h, src_w, plan.height, plan.width, .bicubic) catch return null;
    const p2 = std.math.mul(usize, p, p) catch return null;
    const feat = std.math.mul(usize, 3, p2) catch return null;
    const grid_n = std.math.mul(usize, plan.grid_h, plan.grid_w) catch return null;
    const total_floats = std.math.mul(usize, grid_n, feat) catch return null;
    const total_bytes = std.math.mul(usize, total_floats, @sizeOf(f32)) catch return null;
    const bytes = allocator.alloc(u8, total_bytes) catch return null;
    for (0..plan.grid_h) |pi| for (0..plan.grid_w) |pj| {
        const base = (pi * plan.grid_w + pj) * feat;
        for (0..3) |c| for (0..p) |y| {
            const src = chw[c * hw + (pi * p + y) * w + pj * p ..][0..p];
            const dst_byte_off = (base + c * p2 + y * p) * @sizeOf(f32);
            @memcpy(bytes[dst_byte_off..][0 .. p * @sizeOf(f32)], std.mem.sliceAsBytes(src));
        };
    };
    log.info("  Decoded {d}x{d} image → hy4 grid {d}x{d} ({d} tokens)\n", .{ src_w, src_h, plan.grid_h, plan.grid_w, imageRows(vp.merge, plan.grid_h, plan.grid_w) });
    return .{ .pixels = bytes, .width = plan.width, .height = plan.height, .grid_h = plan.grid_h, .grid_w = plan.grid_w };
}

test "Hy4 M-RoPE: merged newline column and tall second image advance text by each block's span" {
    const a = std.testing.allocator;
    const config = model.ModelConfig{ .qv_merge = 2, .vision_start_token_id = 7, .image_token_id = 9 };
    const images = [_]chat.ImageData{
        .{ .pixels = "", .width = 64, .height = 64, .grid_h = 4, .grid_w = 4 },
        .{ .pixels = "", .width = 32, .height = 96, .grid_h = 6, .grid_w = 2 },
    };
    const ids = [_]u32{ 1, 7, 9, 9, 9, 9, 9, 9, 8, 7, 9, 9, 9, 9, 9, 9, 8, 2 };
    const positions = try mropePositions(a, &ids, &images, &.{}, &config);
    const pos = positions.pos orelse return error.MissingPositions;
    defer a.free(pos);
    try std.testing.expectEqual(ids.len, positions.total);
    try std.testing.expectEqual(@as(i32, -6), positions.delta);
    try std.testing.expectEqualSlices(i32, &.{
        0, 1, 2, 2, 2, 2, 2, 2, 5, 6, 7, 7, 7, 7, 7, 7, 10, 11,
        0, 1, 2, 2, 2, 3, 3, 3, 5, 6, 7, 7, 8, 8, 9, 9, 10, 11,
        0, 1, 2, 3, 4, 2, 3, 4, 5, 6, 7, 8, 7, 8, 7, 8, 10, 11,
    }, pos);
}

test "Hy4 M-RoPE: text alone needs no table and a truncated image cannot overrun the prompt" {
    const a = std.testing.allocator;
    const config = model.ModelConfig{ .qv_merge = 2, .vision_start_token_id = 7, .image_token_id = 9 };
    const text = try mropePositions(a, &.{ 1, 2 }, &.{}, &.{}, &config);
    try std.testing.expect(text.pos == null);
    const image = chat.ImageData{ .pixels = "", .width = 32, .height = 32, .grid_h = 2, .grid_w = 2 };
    try @import("../test_expect.zig").expectError(error.MalformedVisionSequence, mropePositions(a, &.{ 7, 9 }, &.{image}, &.{}, &config));
    // A literal `[vision_start, 0]` in surrounding text must not trip video_token_id (default 0).
    const ids_with_zero = [_]u32{ 7, 0, 7, 9, 9, 8 };
    const with_zero = try mropePositions(a, &ids_with_zero, &.{image}, &.{}, &config);
    const zpos = with_zero.pos orelse return error.MissingPositions;
    defer a.free(zpos);
    try std.testing.expectEqual(ids_with_zero.len, with_zero.total);
    try std.testing.expectEqual(@as(i32, 0), with_zero.delta);
    try std.testing.expectEqualSlices(i32, &.{
        0, 1, 2, 3, 3, 5,
        0, 1, 2, 3, 3, 5,
        0, 1, 2, 3, 4, 5,
    }, zpos);
}
