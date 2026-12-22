//! Tekken v15 image processing and prompt placement. Shared request code decodes files to RGB8.
const std = @import("std");
const vision = @import("mistral5_vision.zig");
const api = @import("../tensor/api.zig");
const model = @import("../model.zig");
const chat = @import("../text_chat.zig").chat;
const arch_media = @import("../arch/media.zig");
const buffers = @import("../tensor/plan/encode_media.zig");
const expectError = @import("../test_expect.zig").expectError;
const Ops = @import("../tensor_ops.zig").Ops;
const Allocator = std.mem.Allocator;
const patch = vision.patch;
const factor = patch * vision.merge;
pub const mode = .mistral5;

pub fn claims(config: *const model.ModelConfig) bool {
    return config.has_vision and @import("../arch/config.zig").isOf(config, "mistral5");
}
pub fn preproc(config: *const model.ModelConfig) chat.VisionPreproc {
    if (!claims(config)) return .{};
    return .{ .mode = mode, .patch = patch, .merge = vision.merge, .tps = 1, .min_pixels = factor * factor, .max_pixels = vision.edge * vision.edge };
}

pub fn maxImagePatches(_: chat.VisionPreproc) u64 {
    return (vision.edge / patch) * (vision.edge / patch);
}
pub fn maxImageRows(vp: chat.VisionPreproc) usize {
    return maxImagePatches(vp) / 4;
}
pub fn imageRows(_: u32, h: u32, w: u32) usize {
    return vision.rowsOf(h, w) catch 0;
}

const Grid = struct { width: u32, height: u32, grid_h: u32, grid_w: u32 };
fn side(size: u32, ratio: f64) u32 {
    const scaled = @as(f64, @floatFromInt(size)) / ratio;
    const floor: u32 = @intFromFloat(@floor(scaled));
    const rem = scaled - @as(f64, @floatFromInt(floor));
    const rounded = @max(1, floor + @as(u32, @intFromBool(rem > 0.5 or (rem == 0.5 and floor % 2 == 1))));
    return ((rounded + factor - 1) / factor) * factor;
}
fn grid(w: u32, h: u32) ?Grid {
    if (w == 0 or h == 0) return null;
    const ratio = @max(1.0, @as(f64, @floatFromInt(@max(w, h))) / vision.edge);
    const width = side(w, ratio);
    const height = side(h, ratio);
    return .{ .width = width, .height = height, .grid_h = height / patch, .grid_w = width / patch };
}
pub fn planImage(_: chat.VisionPreproc, w: u32, h: u32) ?arch_media.ImagePlan {
    const g = grid(w, h) orelse return null;
    return .{ .width = g.width, .height = g.height, .grid_h = g.grid_h, .grid_w = g.grid_w };
}

// mistral_common uses OpenCV INTER_CUBIC on float32 RGB. Preserve overshoots until normalization.
const Tap = struct {
    index: [4]usize,
    weight: [4]f32,
    fn init(src: u32, dst: u32, i: usize) Tap {
        const pos: f32 = @floatCast((@as(f64, @floatFromInt(i)) + 0.5) * @as(f64, @floatFromInt(src)) / @as(f64, @floatFromInt(dst)) - 0.5);
        const base: i64 = @intFromFloat(@floor(pos));
        const x = pos - @floor(pos);
        const a: f32 = -0.75;
        const z = 1 - x;
        const w0 = ((a * (x + 1) - 5 * a) * (x + 1) + 8 * a) * (x + 1) - 4 * a;
        const w1 = ((a + 2) * x - (a + 3)) * x * x + 1;
        const w2 = ((a + 2) * z - (a + 3)) * z * z + 1;
        var t = Tap{ .index = undefined, .weight = .{ w0, w1, w2, 1 - w0 - w1 - w2 } };
        for (&t.index, 0..) |*idx, j| idx.* = @intCast(std.math.clamp(base + @as(i64, @intCast(j)) - 1, 0, @as(i64, src) - 1));
        return t;
    }
};
const mean = [_]f32{ 0.48145466, 0.4578275, 0.40821073 };
const deviation = [_]f32{ 0.26862954, 0.26130258, 0.27577711 };

fn preprocess(a: Allocator, rgb: []const u8, h: u32, w: u32, g: Grid) ![]u8 {
    if (h == 0 or w == 0 or rgb.len % 3 != 0 or rgb.len / 3 != @as(usize, h) * w) return error.InvalidImageBuffer;
    const xs = try a.alloc(Tap, g.width);
    defer a.free(xs);
    for (xs, 0..) |*t, i| t.* = Tap.init(w, g.width, i);
    const data = try a.alloc(u8, @as(usize, g.width) * g.height * 3 * 4);
    const dst = std.mem.bytesAsSlice(f32, data);
    for (0..g.height) |y| {
        const ty = Tap.init(h, g.height, y);
        for (xs, 0..) |tx, x| {
            var pixel: [3]f32 = @splat(0);
            for (ty.index, ty.weight) |sy, wy| {
                var row: [3]f32 = @splat(0);
                for (tx.index, tx.weight) |sx, wx| {
                    const p = (sy * w + sx) * 3;
                    inline for (0..3) |c| row[c] += @as(f32, @floatFromInt(rgb[p + c])) * wx;
                }
                inline for (0..3) |c| pixel[c] += row[c] * wy;
            }
            const tile = y / patch * g.grid_w + x / patch;
            const offset = tile * vision.features + y % patch * patch + x % patch;
            inline for (0..3) |c| dst[offset + c * patch * patch] = (pixel[c] / 255 - mean[c]) / deviation[c];
        }
    }
    return data;
}

pub fn decodeImage(a: Allocator, rgb: []const u8, h: u32, w: u32, _: chat.VisionPreproc) ?chat.ImageData {
    const g = grid(w, h) orelse return null;
    return .{ .pixels = preprocess(a, rgb, h, w, g) catch return null, .width = g.width, .height = g.height, .grid_h = g.grid_h, .grid_w = g.grid_w };
}

pub fn expand(a: Allocator, out: *std.ArrayList(u32), h: u32, w: u32) !usize {
    const rows = try vision.rowsOf(h, w);
    try out.ensureUnusedCapacity(a, rows + h / 2);
    for (0..h / 2) |y| {
        out.appendNTimesAssumeCapacity(vision.image_id, w / 2);
        out.appendAssumeCapacity(if (y + 1 == h / 2) vision.end_id else vision.break_id);
    }
    return rows;
}
pub fn expandImage(a: Allocator, out: *std.ArrayList(u32), items: anytype, _: *const model.ModelConfig, _: ?*const @import("../text_chat.zig").tokenizer.Tokenizer, im: chat.ImageData, token: u32) !usize {
    if (token != vision.image_id) return error.MediaLayoutUnsupported;
    const start = out.items.len;
    const rows = try expand(a, out, im.grid_h, im.grid_w);
    errdefer out.shrinkRetainingCapacity(start);
    try items.append(a, .{ .kind = .image, .start = start, .rows = rows, .token_len = out.items.len - start });
    return rows;
}

pub fn initTower(a: Allocator, config: model.ModelConfig, weights: *@import("../model_weights.zig").Weights) !Tower {
    if (!claims(&config)) return error.MissingVisionWeights;
    const v = try vision.VisionConfig.init(config.hidden_size, config.rms_norm_eps);
    return .{ .encoder = try vision.Tower.init(a, v, weights) };
}

pub fn supportsDynamicTower(config: *const model.ModelConfig) bool {
    return claims(config);
}
pub fn dynamicTowerBytes(config: *const model.ModelConfig) u64 {
    return @import("mistral5_load.zig").visionAttachBytes(config);
}
pub fn loadTowerWeights(allocator: Allocator, io: std.Io, model_dir: []const u8, config: *const model.ModelConfig) !@import("../model_weights.zig").Weights {
    return @import("mistral5_load.zig").visionWeights(io, allocator, model_dir, config);
}

pub fn scratchBytes(config: *const model.ModelConfig, patches: u64) u64 {
    if (patches == 0) return 0;
    return vision.scratchBytes(patches, config.hidden_size) +| @import("../billing/policy.zig").BILL_MARGIN_BYTES;
}
pub fn mediaBill(config: *const model.ModelConfig, worst: u64, input_bytes: u64, rows: usize) u64 {
    return buffers.mediaBytes(config.hidden_size, rows, .bfloat16) +| input_bytes +| scratchBytes(config, worst);
}

/// The request's Media buffer sized from the config alone (its vision output width), for a fully cached encode
/// that never attaches the tower; `Tower.makeMedia` with `encoder.v.dim` replaced by that config width.
pub fn makeMediaFor(config: *const model.ModelConfig, rows: usize) !api.Arr {
    const dim = if (config.qv_out_hidden != 0) config.qv_out_hidden else config.hidden_size;
    return buffers.makeMedia(dim, rows, .bfloat16);
}

pub const Tower = struct {
    encoder: vision.Tower,
    pub fn deinit(self: *Tower) void {
        self.encoder.deinit();
    }
    pub fn ownStream(_: *const Tower) ?api.Stream {
        return api.stream();
    }
    pub fn makeMedia(self: *Tower, rows: usize) !api.Arr {
        return buffers.makeMedia(self.encoder.v.dim, rows, .bfloat16);
    }
    pub fn forward(self: *Tower, patches: api.Arr, h: u32, w: u32) !api.Arr {
        const rows = try self.encoder.encode(patches, h, w);
        defer api.free(rows);
        return api.reshape(rows, &.{ 1, -1, @intCast(self.encoder.v.dim) });
    }
    pub fn encodeInto(self: *Tower, _: *@import("../trunk.zig").Trunk, media: *api.Arr, row0: usize, pixels: []const u8, h: u32, w: u32) !void {
        const n = try vision.rowsOf(h, w);
        if (pixels.len != n * 4 * vision.features * 4) return error.InvalidVisionPatches;
        const scope = api.enter(api.stream());
        defer scope.end();
        const patches = try api.newData(pixels.ptr, &.{ @intCast(h * w), vision.features }, .float32);
        defer api.free(patches);
        const rows = try self.forward(patches, h, w);
        defer api.free(rows);
        try buffers.writeRows(media, row0, rows, self.encoder.v.dim, api.stream());
    }
};

pub const VisionRows = struct { rows: api.Arr, offset: usize = 0 };
fn indices(ids: []const u32, dst: []u32) usize {
    var count: usize = 0;
    for (ids, dst, 0..) |id, *idx, i| {
        idx.* = @intCast(if (id == vision.image_id) ids.len + count else i);
        count += @intFromBool(id == vision.image_id);
    }
    return count;
}

/// Splice a prefill chunk. Offset counts already consumed IMG rows, excluding delimiters.
/// Returns an owned array with the same shape and dtype as the text embeddings.
pub fn scatter(a: Allocator, text: api.Arr, ids: []const u32, image: VisionRows) !api.Arr {
    const shape = api.getShape(text);
    if (shape.len < 2 or shape.len > 3 or (shape.len == 3 and shape[0] != 1) or shape[shape.len - 2] != ids.len) return error.ImageSpliceMismatch;
    const dim = shape[shape.len - 1];
    const sh = api.getShape(image.rows);
    if (dim <= 0 or sh.len < 2 or sh.len > 3 or (sh.len == 3 and sh[0] != 1) or sh[sh.len - 1] != dim) return error.ImageSpliceMismatch;
    if (std.mem.indexOfScalar(u32, ids, vision.image_id) == null) return api.retain(text);
    const idx = try a.alloc(u32, ids.len);
    defer a.free(idx);
    const count = indices(ids, idx);
    const end = try std.math.add(usize, image.offset, count);
    if (sh[sh.len - 2] < 0 or end > @as(usize, @intCast(sh[sh.len - 2]))) return error.ImageSpliceMismatch;
    const scope = api.enter(api.stream());
    defer scope.end();
    var o: Ops = .{ .s = api.stream() };
    defer o.deinit();
    const flat = try o.reshape(image.rows, &.{ -1, dim });
    const slice = try o.slice(flat, 0, @intCast(image.offset), @intCast(end));
    const both = try o.concat(&.{ try o.reshape(text, &.{ -1, dim }), try o.cast(slice, api.dtype(text)) }, 0);
    const take = try o.own(try api.newData(idx.ptr, &.{@intCast(ids.len)}, .uint32));
    return o.result(try o.reshape(try o.take(both, take, 0), shape));
}

test "mistral5 Tekken resize rounds to even before ceiling to merged patches" {
    try std.testing.expect(grid(0, 1) == null);
    try std.testing.expectEqual(Grid{ .width = 56, .height = 28, .grid_w = 4, .grid_h = 2 }, grid(29, 1) orelse return error.NoGrid);
    try std.testing.expectEqual(@as(u32, 28), (grid(3080, 57) orelse return error.NoGrid).height);
    try std.testing.expectEqual(@as(u32, 56), (grid(3080, 58) orelse return error.NoGrid).height);
    try std.testing.expectEqual(Grid{ .width = 28, .height = 1540, .grid_w = 2, .grid_h = 110 }, grid(1, 100000) orelse return error.NoGrid);
}

test "mistral5 Tekken placement counts only image rows and ends each image" {
    const a = std.testing.allocator;
    var ids: std.ArrayList(u32) = .empty;
    defer ids.deinit(a);
    try std.testing.expectEqual(6, try expand(a, &ids, 4, 6));
    try std.testing.expectEqual(1, try expand(a, &ids, 2, 2));
    try std.testing.expectEqualSlices(u32, &.{ 10, 10, 10, 12, 10, 10, 10, 13, 10, 13 }, ids.items);
    try expectError(error.InvalidImageGrid, expand(a, &ids, 3, 2));
}

test "mistral5 float cubic RGB normalization and raster CHW patches" {
    const a = std.testing.allocator;
    const pixels = try preprocess(a, &.{ 0, 80, 255, 255, 100, 0, 50, 200, 20, 190, 100, 40 }, 2, 2, grid(56, 28).?);
    defer a.free(pixels);
    const x = std.mem.bytesAsSlice(f32, pixels);
    try std.testing.expectApproxEqAbs(@as(f32, -2.24247149), x[0], 0.00001);
    try std.testing.expectApproxEqAbs(@as(f32, 2.86938496), x[392], 0.00001);
    try std.testing.expectApproxEqAbs(@as(f32, 0.26947697), x[588 + 196 + 13 * 14], 0.00001);
    try std.testing.expectApproxEqAbs(@as(f32, -1.67104858), x[4 * 588], 0.00001);
}

test "mistral5 splice index leaves breaks and ends embedded as text" {
    var idx: [6]u32 = undefined;
    try std.testing.expectEqual(3, indices(&.{ 10, 12, 10, 10, 13, 50 }, &idx));
    try std.testing.expectEqualSlices(u32, &.{ 6, 1, 7, 8, 4, 5 }, &idx);
}
