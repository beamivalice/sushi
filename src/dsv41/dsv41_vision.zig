//! DeepSeek-V4.1-Flash image input: the release's processor (`inference/image_processor.py`) and tower
//! (`inference/vision.py`). The pack keeps the release's tensor names: `vision.*`, `aligner.*`,
//! `image_start/end/newline`, all bf16.
//!
//! A 32-block ViT with 2-D RoPE and full attention over one image's 14 px patches, then the aligner:
//! a 3x3 unfold into the text width through `w2(gelu(w1(x)))`. The trunk sees an image as
//!
//!     [start] + ([row of n_w aligner tokens] + [newline]) * n_h + [end]
//!
//! every position of which carries `image_token_id`, so `forward` returns the whole span (the three
//! delimiters are learned embeddings) and the trunk's splice lands it row by row.
//!
//! Plan, letterbox and unfold geometry follow ddalcu/mlx-serve's `dsv41_vision.zig` (MIT), re-derived
//! against the release's reference.
const std = @import("std");
const mlx = @import("../tensor.zig");
const model = @import("../model.zig");
const model_weights = @import("../model_weights.zig");
const common = @import("../vision_common.zig");
const cfg_mod = @import("dsv41_config.zig");
const sc_mod = @import("dsv41_scope.zig");
const log = @import("../log.zig");
const transient_peak = @import("../transient_peak.zig");
const types = @import("dsv41_types.zig");
const cooler_pipelines = @import("../arch/cooler_pipelines.zig");
const matmul = @import("../tensor/matmul.zig");
const attention_plan = @import("../tensor/attention.zig");
const metal = @import("../metal.zig");
const manifest = @import("../pipeline_manifest.zig");
const io_util = @import("../io_util.zig");
const core = @import("../tensor/core.zig");
const plan_api = @import("../tensor/plan/plan_api.zig");
const probe_driver = @import("../tensor/plan/probe_driver.zig");
const source = @import("dsv41_source.zig");
const expectError = @import("../test_expect.zig").expectError;

const A = sc_mod.A;
const Scope = sc_mod.Scope;
const none = sc_mod.none;
const ci = sc_mod.ci;

/// Query rows per attention call: bounds the score sheet a non-fused SDPA would build.
pub const QUERY_CHUNK: usize = 512;
const EPS: f32 = 1e-6;

/// What the image processor reads of the config.
pub const Processor = struct {
    patch: u32,
    downsample: u32,
    max_tokens: u32,
    min_pixels: u32,
    /// An image wider than this many heights is stretched into the capped canvas; 0 = no cap.
    max_wh_ratio: u32,

    pub fn of(v: cfg_mod.Vision) Processor {
        return .{ .patch = v.patch, .downsample = v.downsample, .max_tokens = v.max_tokens, .min_pixels = v.min_pixels, .max_wh_ratio = v.max_wh_ratio };
    }
};

/// `plan_image_grid` + `load_image`: the canvas in pixels, the ViT patch grid and the aligner grid, and
/// whether the image is stretched into the canvas (the `max_wh_ratio` arm) rather than letterboxed.
pub const Plan = struct { h: u32, w: u32, vit_h: u32, vit_w: u32, llm_h: u32, llm_w: u32, stretch: bool };

/// Tokens one image costs: its aligner grid, a newline per row, start and end.
pub fn spanTokens(llm_h: u32, llm_w: u32) usize {
    return @as(usize, llm_h) * (@as(usize, llm_w) + 1) + 2;
}

/// The aligner grid of a ViT grid: `ceil(n / downsample)` per axis.
pub fn llmCells(vit: u32, downsample: u32) u32 {
    if (downsample == 0) return 0;
    return @intCast((@as(u64, vit) + downsample - 1) / downsample);
}

/// Tokens an image with ViT grid `grid_h x grid_w` occupies in the prompt.
pub fn spanRows(grid_h: u32, grid_w: u32, downsample: u32) usize {
    return spanTokens(llmCells(grid_h, downsample), llmCells(grid_w, downsample));
}

fn ceilDiv(a: u64, b: u64) u64 {
    return (a + b - 1) / b;
}

fn llmGrid(best_h: u64, best_w: u64, patch: u64, ds: u64) [2]u64 {
    return .{ ceilDiv(best_h / patch, ds), ceilDiv(best_w / patch, ds) };
}

fn spanTokensU64(llm_h: u64, llm_w: u64) u64 {
    return llm_h *| (llm_w +| 1) +| 2;
}

/// `plan_image_grid` for an image of `width` x `height` pixels. Null only for a degenerate config.
pub fn planGrid(width: u32, height: u32, v: Processor) ?Plan {
    const patch = v.patch;
    const ds = v.downsample;
    const max_tokens = v.max_tokens;
    if (width == 0 or height == 0 or patch == 0 or ds == 0 or max_tokens < 4) return null;
    const p: u64 = patch;
    var w: u64 = width;
    var h: u64 = height;
    const stretch = v.max_wh_ratio != 0 and w >= @as(u64, v.max_wh_ratio) * h;
    if (v.max_wh_ratio != 0 and w > @as(u64, v.max_wh_ratio) * h) w = @as(u64, v.max_wh_ratio) * h;
    if (w * h < v.min_pixels) {
        const ratio = @sqrt(@as(f64, @floatFromInt(v.min_pixels)) / @as(f64, @floatFromInt(w * h)));
        w = @intFromFloat(@trunc(@as(f64, @floatFromInt(w)) * ratio));
        h = @intFromFloat(@trunc(@as(f64, @floatFromInt(h)) * ratio));
        if (w == 0 or h == 0) return null;
    }
    var best_w = ceilDiv(w, p) *| p;
    var best_h = ceilDiv(h, p) *| p;
    var grid = llmGrid(best_h, best_w, p, ds);
    if (spanTokensU64(grid[0], grid[1]) > max_tokens) {
        // `solve_resize_ratio`: the largest aspect-preserving size whose grid fits the budget.
        const r = @as(f64, @floatFromInt(h)) / @as(f64, @floatFromInt(w));
        const max_w_f = @sqrt(@as(f64, @floatFromInt(max_tokens - 2)) / r + 0.25) - 0.5;
        const max_h_f = max_w_f * r;
        const cell = p * ds;
        if (max_w_f < 1.0) {
            best_h = (@as(u64, max_tokens) - 2) / 2 *| cell;
            best_w = cell;
        } else if (max_h_f < 1.0) {
            best_h = cell;
            best_w = (@as(u64, max_tokens) - 3) *| cell;
        } else {
            const cf: f64 = @floatFromInt(cell);
            const beta = @min(@floor(max_w_f) * cf / @as(f64, @floatFromInt(w)), @floor(max_h_f) * cf / @as(f64, @floatFromInt(h)));
            best_h = @as(u64, @intFromFloat(@floor(@as(f64, @floatFromInt(h)) * beta / @as(f64, @floatFromInt(p))))) *| p;
            best_w = @as(u64, @intFromFloat(@floor(@as(f64, @floatFromInt(w)) * beta / @as(f64, @floatFromInt(p))))) *| p;
        }
        grid = llmGrid(best_h, best_w, p, ds);
        if (best_h == 0 or best_w == 0 or spanTokensU64(grid[0], grid[1]) > max_tokens) return null;
    }
    if (best_h > std.math.maxInt(u32) or best_w > std.math.maxInt(u32) or grid[0] > std.math.maxInt(u32) or grid[1] > std.math.maxInt(u32)) return null;
    return .{
        .h = @intCast(best_h),
        .w = @intCast(best_w),
        .vit_h = @intCast(best_h / p),
        .vit_w = @intCast(best_w / p),
        .llm_h = @intCast(grid[0]),
        .llm_w = @intCast(grid[1]),
        .stretch = stretch,
    };
}

/// Python's `round`: half to even.
fn pyRound(x: f64) u32 {
    const f = @floor(x);
    const d = x - f;
    const r: f64 = if (d > 0.5) f + 1 else if (d < 0.5) f else if (@mod(f, 2.0) == 0) f else f + 1;
    return @intFromFloat(r);
}

/// Pillow `ImageOps.pad(image, (w, h), BICUBIC, 127)`: `contain` picks the resized size, the rest is
/// the fill, centered (half to even on an odd margin).
pub const Letterbox = struct { rw: u32, rh: u32, x: u32, y: u32 };

pub fn letterbox(src_w: u32, src_h: u32, w: u32, h: u32) Letterbox {
    const im_ratio = @as(f64, @floatFromInt(src_w)) / @as(f64, @floatFromInt(src_h));
    const dest_ratio = @as(f64, @floatFromInt(w)) / @as(f64, @floatFromInt(h));
    var rw = w;
    var rh = h;
    if (im_ratio != dest_ratio) {
        // Clamp to [1, dim] like Pillow's ImageOps.contain so extreme aspect ratios never round to 0 or overflow.
        if (im_ratio > dest_ratio) {
            rh = std.math.clamp(pyRound(@as(f64, @floatFromInt(src_h)) / @as(f64, @floatFromInt(src_w)) * @as(f64, @floatFromInt(w))), 1, h);
        } else {
            rw = std.math.clamp(pyRound(@as(f64, @floatFromInt(src_w)) / @as(f64, @floatFromInt(src_h)) * @as(f64, @floatFromInt(h))), 1, w);
        }
    }
    return .{
        .rw = rw,
        .rh = rh,
        .x = if (rw != w) pyRound(@as(f64, @floatFromInt(w - rw)) * 0.5) else 0,
        .y = if (rw == w and rh != h) pyRound(@as(f64, @floatFromInt(h - rh)) * 0.5) else 0,
    };
}

/// `(x / 255 - 0.5) / 0.5`, the processor's normalization, in f32 as the reference does it.
fn normalizePixel(v: u8) f32 {
    return (@as(f32, @floatFromInt(v)) / 255.0 - 0.5) / 0.5;
}

/// One image's ViT patches: f32 bytes of `[grid_h * grid_w, 3 * patch * patch]` in `(c, py, px)` order,
/// row-major over the grid. `h`/`w` are the canvas in pixels.
pub const Pixels = struct {
    bytes: []u8,
    h: u32,
    w: u32,
    grid_h: u32,
    grid_w: u32,

    /// Unaligned f32 view over `bytes` (`bytes` stays `align(1)` `[]u8` for `chat.ImageData.pixels` free compatibility).
    pub fn floats(self: Pixels) []align(1) const f32 {
        return @as([*]align(1) const f32, @ptrCast(self.bytes.ptr))[0 .. self.bytes.len / @sizeOf(f32)];
    }
};

/// `load_image` for `rgb` (HWC u8): plan, letterbox (or stretch), normalize, patchify. Caller owns `bytes`.
pub fn preprocess(allocator: std.mem.Allocator, rgb: []const u8, src_h: u32, src_w: u32, v: Processor) !Pixels {
    const patch = v.patch;
    const plan = planGrid(src_w, src_h, v) orelse return error.InvalidImageDimensions;
    const expected_rgb = std.math.mul(usize, @as(usize, src_h) * @as(usize, src_w), 3) catch return error.InvalidImageBuffer;
    if (rgb.len != expected_rgb) return error.InvalidImageBuffer;
    const box: Letterbox = if (plan.stretch) .{ .rw = plan.w, .rh = plan.h, .x = 0, .y = 0 } else letterbox(src_w, src_h, plan.w, plan.h);
    const resized: ?[]u8 = if (box.rw == src_w and box.rh == src_h)
        null
    else
        try common.resizeRgbU8(allocator, rgb, src_h, src_w, box.rh, box.rw, .bicubic);
    defer if (resized) |r| allocator.free(r);
    const content = resized orelse rgb;

    const n: usize = std.math.mul(usize, plan.vit_h, plan.vit_w) catch return error.InvalidImageDimensions;
    const pp = std.math.mul(usize, patch, patch) catch return error.InvalidImageDimensions;
    const feat: usize = std.math.mul(usize, 3, pp) catch return error.InvalidImageDimensions;
    const elems = std.math.mul(usize, n, feat) catch return error.InvalidImageDimensions;
    const byte_len = std.math.mul(usize, elems, @sizeOf(f32)) catch return error.InvalidImageDimensions;
    const bytes = try allocator.alloc(u8, byte_len);
    errdefer allocator.free(bytes);
    const fill = normalizePixel(127);
    const mean = [3]f32{ 0.5, 0.5, 0.5 };
    const std_dev = [3]f32{ 0.5, 0.5, 0.5 };
    const box_y1 = box.y + box.rh;
    const box_x1 = box.x + box.rw;
    const floats = @as([*]align(1) f32, @ptrCast(bytes.ptr))[0..elems];
    for (0..plan.vit_h) |vh| {
        const y0 = vh * patch;
        for (0..plan.vit_w) |vw| {
            const x0 = vw * patch;
            const row_base = (vh * plan.vit_w + vw) * feat;
            const r_patch = floats[row_base..][0..pp];
            const g_patch = floats[row_base + pp ..][0..pp];
            const b_patch = floats[row_base + 2 * pp ..][0..pp];

            if (y0 >= box.y and y0 + patch <= box_y1 and x0 >= box.x and x0 + patch <= box_x1) {
                const cx0 = x0 - box.x;
                for (0..patch) |py| {
                    const src_off = ((y0 + py - box.y) * box.rw + cx0) * 3;
                    const dst_off = py * patch;
                    common.normalizeRgbU8Planes(
                        r_patch[dst_off..][0..patch],
                        g_patch[dst_off..][0..patch],
                        b_patch[dst_off..][0..patch],
                        content[src_off..][0 .. patch * 3],
                        mean,
                        std_dev,
                    );
                }
                continue;
            }

            @memset(floats[row_base..][0..feat], fill);
            const y_lo = @max(y0, box.y);
            const y_hi = @min(y0 + patch, box_y1);
            const x_lo = @max(x0, box.x);
            const x_hi = @min(x0 + patch, box_x1);
            if (y_lo < y_hi and x_lo < x_hi) {
                const span_w = x_hi - x_lo;
                const px_off = x_lo - x0;
                const cx_off = x_lo - box.x;
                for (y_lo..y_hi) |y| {
                    const dst_off = (y - y0) * patch + px_off;
                    const src_off = ((y - box.y) * box.rw + cx_off) * 3;
                    common.normalizeRgbU8Planes(
                        r_patch[dst_off..][0..span_w],
                        g_patch[dst_off..][0..span_w],
                        b_patch[dst_off..][0..span_w],
                        content[src_off..][0 .. span_w * 3],
                        mean,
                        std_dev,
                    );
                }
            }
        }
    }
    return .{ .bytes = bytes, .h = plan.h, .w = plan.w, .grid_h = plan.vit_h, .grid_w = plan.vit_w };
}

pub const QUANT_GROUP: u32 = cfg_mod.vision_quant_group;

/// Does the tower run the pack tensor `key` quantized? The ViT blocks' and the aligner's bf16 weight matrices
/// whose input width is whole groups; the patch embedding, norms, biases and delimiters stay as stored.
pub const quantizesAtLoad = cfg_mod.visionQuantizesAtLoad;

/// Bytes a quantized `[out, in]` weight holds: the codes and a bf16 scale and bias per group.
pub fn quantizedBytes(out: u64, in: u64) u64 {
    return common.quantizedBytes(out, in, QUANT_GROUP);
}

pub const quantizedHeldBytes = cfg_mod.visionQuantizedHeldBytes;

/// The rows the tower sees for the images a processor admits: ViT patches (every ViT linear's rows, and the keys of
/// every attention call) and aligner cells (the aligner's rows). Read off `planGrid` over image sizes from 1 px to
/// 16,384 px a side: a geometric grid on both axes (`step`), and every width under 128 px (and every height) against a
/// geometric grid of the other side, where the thin canvases are. A sample cannot undercut the true minimum; it can
/// miss it.
pub const Reach = struct { min_patches: u64, max_patches: u64, min_cells: u64, max_cells: u64 };

fn grow(r: *?Reach, p: Processor, w: u32, h: u32) void {
    const plan = planGrid(w, h, p) orelse return;
    const patches = @as(u64, plan.vit_h) * plan.vit_w;
    const cells = @as(u64, plan.llm_h) * plan.llm_w;
    r.* = if (r.*) |x|
        .{ .min_patches = @min(x.min_patches, patches), .max_patches = @max(x.max_patches, patches), .min_cells = @min(x.min_cells, cells), .max_cells = @max(x.max_cells, cells) }
    else
        .{ .min_patches = patches, .max_patches = patches, .min_cells = cells, .max_cells = cells };
}

pub fn reachOf(p: Processor, step: f64) ?Reach {
    var out: ?Reach = null;
    var a: f64 = 1;
    while (a <= 16384) : (a = @max(a + 1, a * step)) {
        var b: f64 = 1;
        while (b <= 16384) : (b = @max(b + 1, b * step)) grow(&out, p, @intFromFloat(a), @intFromFloat(b));
        for (1..128) |thin| {
            grow(&out, p, @intCast(thin), @intFromFloat(a));
            grow(&out, p, @intFromFloat(a), @intCast(thin));
        }
    }
    return out;
}

/// An image the engine's tower would have to refuse: the plan MLX takes for it and the engine lacks.
pub const Gap = struct { what: []const u8, rows: u64 };

/// The first shape an admissible image can give the attention that the engine does not port, else null. Decided at
/// the load, so no request meets a refusal MLX would not give. Every plan MLX picks for a quantized linear is ported.
pub fn engineGap(v: cfg_mod.Vision) ?Gap {
    if (v.headDim() != 64) return .{ .what = "attention head dimension other than 64", .rows = 0 };
    const r = reachOf(Processor.of(v), 1.06) orelse return .{ .what = "no admissible image", .rows = 0 };
    // The last chunk of a query is at most as long as the keys.
    if (r.min_patches < 8) return .{ .what = "fewer keys than a vector attention chunk", .rows = r.min_patches };
    return null;
}

/// A linear: `w` is a bf16 `[out, in]`, or `q` holds it as MLX affine codes.
const Lin = struct {
    w: A = none,
    bias: A = none,
    q: ?common.AffineLinear = null,

    fn apply(self: Lin, sc: *Scope, x: A) !A {
        const y = if (self.q) |q| blk: {
            var o = mlx.mlx_array_new();
            break :blk try sc.res(common.quantizedMatmul(&o, x, q, sc.s), &o);
        } else try sc.matmul(x, try sc.t2(self.w));
        return if (self.bias.ctx != null) sc.add(y, self.bias) else y;
    }

    /// Frees what the tower owns of this linear: the quantized triple.
    fn release(self: *Lin) void {
        if (self.q) |*q| q.deinit();
        self.q = null;
    }
};

const Block = struct { norm1: A = none, norm2: A = none, wqkv: Lin = .{}, wo: Lin = .{}, w1: Lin = .{}, w2: Lin = .{} };

fn tensor(weights: *const model_weights.Weights, comptime fmt: []const u8, args: anytype) !A {
    var buf: [128]u8 = undefined;
    const name = std.fmt.bufPrint(&buf, fmt, args) catch return error.MissingVisionWeights;
    return weights.get(name) orelse {
        log.warn("MISSING DEEPSEEK VISION WEIGHT: {s}\n", .{name});
        return error.MissingVisionWeights;
    };
}

/// What the tower's load does to its weights: the map the linears come from, and the quantization it ran.
const Load = struct {
    weights: *model_weights.Weights,
    s: mlx.mlx_stream,
    quantize: bool,
    consume: bool = true,
    /// Dynamic attach mode: never mutates `pool_limit` via `mlx.engine.room(...)`; records all
    /// requantized arrays in `quant_arrays` so the caller packs them via `ownInPlaceBatchUnpinned`.
    dynamic: bool = false,
    quant_arrays: ?*std.ArrayList(A) = null,
    allocator: ?std.mem.Allocator = null,
    linears: u32 = 0,
    bf16_bytes: u64 = 0,
    quant_bytes: u64 = 0,
};

fn lin(ld: *Load, comptime fmt: []const u8, args: anytype, out_dim: usize, in_dim: usize, with_bias: bool) !Lin {
    var l: Lin = .{ .w = try tensor(ld.weights, fmt ++ ".weight", args) };
    if (with_bias) l.bias = try tensor(ld.weights, fmt ++ ".bias", args);
    const shape = mlx.getShape(l.w);
    if (shape.len != 2 or shape[0] != ci(out_dim) or shape[1] != ci(in_dim) or mlx.mlx_array_dtype(l.w) != .bfloat16) {
        log.warn("DEEPSEEK VISION: " ++ fmt ++ " is not a bf16 [{d}, {d}] weight\n", args ++ .{ out_dim, in_dim });
        return error.InvalidVisionWeights;
    }
    var name_buf: [128]u8 = undefined;
    const name = try std.fmt.bufPrint(&name_buf, fmt ++ ".weight", args);
    if (!quantizesAtLoad(name, true, &.{ out_dim, in_dim })) return l;
    if (!ld.quantize) {
        ld.bf16_bytes += 2 * out_dim * in_dim;
        return l;
    }
    if (ld.consume and !ld.dynamic) {
        // Resident path: the codes, scales and biases outlive every forward so the pool's cap rises by them.
        const groups = 2 * out_dim * (in_dim / QUANT_GROUP);
        mlx.engine.room(&.{ out_dim * in_dim * common.QUANT_BITS / 8, groups, groups });
    }
    // The bf16 copy goes as soon as its codes exist: the load holds one linear's worth of both.
    var q = try common.requantize(l.w, QUANT_GROUP, ld.s);
    errdefer q.deinit();
    if (ld.consume) _ = mlx.mlx_array_free(ld.weights.take(name).?);
    if (ld.quant_arrays) |list| {
        const a = ld.allocator.?;
        try list.appendSlice(a, &.{ q.w, q.scales, q.biases });
    }
    ld.linears += 1;
    ld.bf16_bytes += 2 * out_dim * in_dim;
    ld.quant_bytes += quantizedBytes(out_dim, in_dim);
    l.w = none;
    l.q = q;
    return l;
}

/// Validates `[out_dim, in_dim]` bf16 shape/dtype and returns `error.InvalidVisionWeights` on mismatch.
fn validateBf16Matrix(w: A, name: []const u8, out_dim: usize, in_dim: usize) !void {
    const shape = mlx.getShape(w);
    if (shape.len != 2 or shape[0] != ci(out_dim) or shape[1] != ci(in_dim) or mlx.mlx_array_dtype(w) != .bfloat16) {
        log.warn("DEEPSEEK VISION: {s} is not a bf16 [{d}, {d}] weight\n", .{ name, out_dim, in_dim });
        return error.InvalidVisionWeights;
    }
}

pub const Dsv41Vision = struct {
    allocator: std.mem.Allocator,
    /// Cooler engine stream.
    s: mlx.mlx_stream,
    v: cfg_mod.Vision,
    /// The text width an aligner row and a delimiter take.
    out_dim: u32,
    patch: Lin,
    blocks: []Block,
    norm: A,
    a_w1: Lin,
    a_w2: Lin,
    image_start: A,
    image_end: A,
    image_newline: A,
    /// Non-`Lin.q` dry phantom arrays owned by `initDryForPlan` and freed in `deinit()`.
    dry_arrays: std.ArrayList(A) = .empty,

    /// Result of dynamic on-demand attach: the initialized tower plus the unpinned backing `Weights`
    /// that must outlive borrowed non-requantized / BF16 tensor handles (freed inside `MediaTower.deinit`).
    pub const Attached = struct {
        tower: Dsv41Vision,
        owned_weights: model_weights.Weights,
    };

    /// The serving tower: its block and aligner matrices are requantized to affine 8-bit and their bf16 copies leave
    /// `weights`. The tower's other handles are borrowed from `weights`, which outlives it.
    pub fn init(allocator: std.mem.Allocator, config: model.ModelConfig, weights: *model_weights.Weights) !Dsv41Vision {
        return initOpts(allocator, config, weights, true);
    }

    /// Builds a temporary tower to record encode plans without removing bf16 weights or double-billing `mlx.engine.room`.
    pub fn initForPlan(allocator: std.mem.Allocator, config: model.ModelConfig, weights: *model_weights.Weights) !Dsv41Vision {
        return initOpts(allocator, config, weights, false);
    }

    /// Dynamic attach from already-loaded unpinned weights: wraps `common.requantize` in `core.widePhase()` +
    /// `core.uncapped()`, never calls `mlx.engine.room(...)`, frees each BF16 source immediately after requantizing,
    /// and packs all requantized tensors into unpinned slab(s) via `model_weights.ownInPlaceBatchUnpinned(...)`
    /// so 0 B of tower weights remain in Cooler's buffer pool.
    pub fn initDynamic(allocator: std.mem.Allocator, config: model.ModelConfig, weights: *model_weights.Weights) !Dsv41Vision {
        const quantize_at_load = !common.shared().vision_bf16;
        const c = cfg_mod.ofPtr(&config) orelse return error.MissingVisionWeights;
        const v = c.vision orelse return error.MissingVisionWeights;
        if (engineGap(v)) |g| {
            log.err("[vision] Sushi Cooler does not support this vision tower: an image of {d} rows reaches {s}\n", .{ g.rows, g.what });
            return error.VisionTowerNotPorted;
        }
        var quant_arrays: std.ArrayList(A) = .empty;
        defer quant_arrays.deinit(allocator);
        const wide = core.widePhase();
        defer wide.end();
        const was_uncapped = core.uncapped();
        defer core.capped(was_uncapped);
        var self = try loadOpts(allocator, config, weights, quantize_at_load, true, true, &quant_arrays);
        errdefer self.deinit();
        if (quant_arrays.items.len > 0) {
            try model_weights.ownInPlaceBatchUnpinned(allocator, quant_arrays.items);
            mlx.engine.trim();
        }
        return self;
    }

    /// Dynamic on-demand attach from `model_dir`: opens ONLY `.vision_tower` shards (`F_NOCACHE=1`, unpinned
    /// `WeightArena.allocateRegionsUnpinned`), and in affine-8 mode streams & requantizes BF16 matrices in bounded
    /// batches (`<= 64 MiB` BF16; `aligner.w1` solo first) inside `core.widePhase()` + `core.uncapped()` with
    /// immediate BF16 free and `model_weights.ownInPlaceBatchUnpinned(...)` so peak DRAM stays within
    /// `vision_attach_bytes` (~595 MB) and 0 B remain in Cooler's buffer pool.
    pub fn attachDynamic(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8, config: model.ModelConfig) !Attached {
        const quantize_at_load = !common.shared().vision_bf16;
        const c = cfg_mod.ofPtr(&config) orelse return error.MissingVisionWeights;
        const v = c.vision orelse return error.MissingVisionWeights;
        if (engineGap(v)) |g| {
            log.err("[vision] Sushi Cooler does not support this vision tower: an image of {d} rows reaches {s}\n", .{ g.rows, g.what });
            return error.VisionTowerNotPorted;
        }

        var shards = try source.VisionTowerShards.open(io, allocator, model_dir);
        defer shards.deinit();

        var owned_weights = try shards.loadBaseUnpinned(!quantize_at_load);
        errdefer owned_weights.deinit();

        if (!quantize_at_load) {
            var self = try loadOpts(allocator, config, &owned_weights, false, false, true, null);
            errdefer self.deinit();
            return .{ .tower = self, .owned_weights = owned_weights };
        }

        const d = v.hidden;
        const feat = std.math.mul(u32, 3, std.math.mul(u32, v.patch, v.patch) catch return error.TensorShape) catch return error.TensorShape;
        const fold = std.math.mul(u32, d, std.math.mul(u32, v.downsample, v.downsample) catch return error.TensorShape) catch return error.TensorShape;
        const qkv_dim = std.math.mul(u32, 3, d) catch return error.TensorShape;
        const gate_up_dim = std.math.mul(u32, 2, v.inter) catch return error.TensorShape;
        const blocks = try allocator.alloc(Block, v.layers);
        for (blocks) |*b| b.* = .{};
        var self: Dsv41Vision = .{
            .allocator = allocator,
            .s = mlx.engine.stream(),
            .v = v,
            .out_dim = c.dim,
            .patch = .{},
            .blocks = blocks,
            .norm = none,
            .a_w1 = .{},
            .a_w2 = .{},
            .image_start = none,
            .image_end = none,
            .image_newline = none,
        };
        errdefer self.deinit();

        const RequantTarget = struct {
            name: []const u8,
            entry: *const source.VisionTowerShards.Entry,
            dst: *Lin,
            out_dim: usize,
            in_dim: usize,
        };
        var targets: std.ArrayList(RequantTarget) = .empty;
        defer targets.deinit(allocator);

        const bindLinear = struct {
            fn f(
                sh: *const source.VisionTowerShards,
                base_w: *const model_weights.Weights,
                list: *std.ArrayList(RequantTarget),
                alloc: std.mem.Allocator,
                dst: *Lin,
                comptime fmt: []const u8,
                args: anytype,
                out_dim: usize,
                in_dim: usize,
                with_bias: bool,
            ) !void {
                if (with_bias) dst.bias = try tensor(base_w, fmt ++ ".bias", args);
                var name_buf: [128]u8 = undefined;
                const name = try std.fmt.bufPrint(&name_buf, fmt ++ ".weight", args);
                if (quantizesAtLoad(name, true, &.{ out_dim, in_dim })) {
                    if (sh.get(name)) |entry| {
                        if (entry.isRequantized()) {
                            if (entry.ndim != 2 or entry.shape[0] != out_dim or entry.shape[1] != in_dim or entry.wire_dtype != .bf16) {
                                log.warn("DEEPSEEK VISION: {s} is not a bf16 [{d}, {d}] weight\n", .{ name, out_dim, in_dim });
                                return error.InvalidVisionWeights;
                            }
                            try list.append(alloc, .{
                                .name = entry.name,
                                .entry = entry,
                                .dst = dst,
                                .out_dim = out_dim,
                                .in_dim = in_dim,
                            });
                            return;
                        }
                    }
                }
                dst.w = try tensor(base_w, fmt ++ ".weight", args);
                try validateBf16Matrix(dst.w, name, out_dim, in_dim);
            }
        }.f;

        // Bind aligner first so the largest transient BF16 matrices (`aligner.w1`, `aligner.w2`)
        // are requantized while held slabs are near 0 MB, keeping peak attach memory well below B_attach.
        try bindLinear(&shards, &owned_weights, &targets, allocator, &self.a_w1, "aligner.w1", .{}, c.dim, fold, true);
        try bindLinear(&shards, &owned_weights, &targets, allocator, &self.a_w2, "aligner.w2", .{}, c.dim, c.dim, true);
        try bindLinear(&shards, &owned_weights, &targets, allocator, &self.patch, "vision.patch_embed.proj", .{}, d, feat, true);
        for (blocks, 0..) |*b, i| {
            b.norm1 = try tensor(&owned_weights, "vision.blocks.{d}.norm1.weight", .{i});
            b.norm2 = try tensor(&owned_weights, "vision.blocks.{d}.norm2.weight", .{i});
            try bindLinear(&shards, &owned_weights, &targets, allocator, &b.wqkv, "vision.blocks.{d}.attn.wqkv", .{i}, qkv_dim, d, true);
            try bindLinear(&shards, &owned_weights, &targets, allocator, &b.wo, "vision.blocks.{d}.attn.wo", .{i}, d, d, true);
            try bindLinear(&shards, &owned_weights, &targets, allocator, &b.w1, "vision.blocks.{d}.mlp.w1", .{i}, gate_up_dim, d, false);
            try bindLinear(&shards, &owned_weights, &targets, allocator, &b.w2, "vision.blocks.{d}.mlp.w2", .{i}, d, v.inter, false);
        }
        self.norm = try tensor(&owned_weights, "vision.norm.weight", .{});
        self.image_start = try tensor(&owned_weights, "image_start", .{});
        self.image_end = try tensor(&owned_weights, "image_end", .{});
        self.image_newline = try tensor(&owned_weights, "image_newline", .{});

        var clock = io_util.Stopwatch.init(std.Io.Threaded.global_single_threaded.io());
        var bf16_bytes: u64 = 0;
        var quant_bytes: u64 = 0;
        const max_batch_bf16: u64 = 64 << 20;

        const wide = core.widePhase();
        defer wide.end();
        const was_uncapped = core.uncapped();
        defer core.capped(was_uncapped);

        var batch_entries: std.ArrayList(*const source.VisionTowerShards.Entry) = .empty;
        defer batch_entries.deinit(allocator);
        var batch_q8: std.ArrayList(A) = .empty;
        defer batch_q8.deinit(allocator);

        var idx: usize = 0;
        while (idx < targets.items.len) {
            batch_entries.clearRetainingCapacity();
            batch_q8.clearRetainingCapacity();
            const start_idx = idx;
            var batch_bytes: u64 = 0;
            while (idx < targets.items.len) {
                const nbytes = targets.items[idx].entry.nbytes;
                if (batch_entries.items.len > 0 and batch_bytes +| nbytes > max_batch_bf16) break;
                try batch_entries.append(allocator, targets.items[idx].entry);
                batch_bytes +|= nbytes;
                idx += 1;
            }

            var batch_w = try shards.loadEntriesUnpinned(batch_entries.items, false);
            defer batch_w.deinit();

            const makers = mlx.engine.makers(true);
            defer makers.end();
            for (targets.items[start_idx..idx]) |tgt| {
                const raw = batch_w.get(tgt.name) orelse return error.MissingVisionWeights;
                try validateBf16Matrix(raw, tgt.name, tgt.out_dim, tgt.in_dim);
                const q = try common.requantize(raw, QUANT_GROUP, self.s);
                // Immediately unmap the BF16 source tensor before moving to the next matrix.
                _ = mlx.mlx_array_free(batch_w.take(tgt.name).?);
                tgt.dst.q = q;
                try batch_q8.appendSlice(allocator, &.{ q.w, q.scales, q.biases });
                bf16_bytes += 2 * tgt.out_dim * tgt.in_dim;
                quant_bytes += quantizedBytes(tgt.out_dim, tgt.in_dim);
            }
            if (batch_q8.items.len > 0) {
                try model_weights.ownInPlaceBatchUnpinned(allocator, batch_q8.items);
                mlx.engine.trim();
            }
        }

        log.info("Vision encoder: DeepSeek-V4.1 ViT dynamic (depth={d}, hidden={d}, heads={d}, patch={d}, downsample={d})\n", .{ v.layers, d, v.heads, v.patch, v.downsample });
        if (targets.items.len > 0) log.info("[vision] dynamic tower requantized: bf16 {d:.2} GB -> affine{d} g{d} {d:.2} GB ({d} linears, {d} ms)\n", .{
            @as(f64, @floatFromInt(bf16_bytes)) / 1e9,
            common.QUANT_BITS,
            QUANT_GROUP,
            @as(f64, @floatFromInt(quant_bytes)) / 1e9,
            targets.items.len,
            clock.read() / std.time.ns_per_ms,
        });
        return .{ .tower = self, .owned_weights = owned_weights };
    }

    /// Zero-SSD-I/O, zero-GPU-RAM dry phantom tower for load-time `planRecord` (`p.encode`) and cold PSO warmup
    /// (including pre-seal dummy `[128, 128]` `common.requantize(..., g=128)` warmup so `mlx_quantize` compiles
    /// before `core.seal(true)` with 0 late PSOs on the first dynamic attach).
    pub fn initDryForPlan(allocator: std.mem.Allocator, config: model.ModelConfig) !Dsv41Vision {
        const quantize_at_load = !common.shared().vision_bf16;
        const c = cfg_mod.ofPtr(&config) orelse return error.MissingVisionWeights;
        const v = c.vision orelse return error.MissingVisionWeights;
        if (engineGap(v)) |g| {
            log.err("[vision] Sushi Cooler does not support this vision tower: an image of {d} rows reaches {s}\n", .{ g.rows, g.what });
            return error.VisionTowerNotPorted;
        }
        const d = v.hidden;
        const feat = std.math.mul(u32, 3, std.math.mul(u32, v.patch, v.patch) catch return error.TensorShape) catch return error.TensorShape;
        const fold = std.math.mul(u32, d, std.math.mul(u32, v.downsample, v.downsample) catch return error.TensorShape) catch return error.TensorShape;
        const qkv_dim = std.math.mul(u32, 3, d) catch return error.TensorShape;
        const gate_up_dim = std.math.mul(u32, 2, v.inter) catch return error.TensorShape;
        const blocks = try allocator.alloc(Block, v.layers);
        for (blocks) |*b| b.* = .{};
        var self: Dsv41Vision = .{
            .allocator = allocator,
            .s = mlx.engine.stream(),
            .v = v,
            .out_dim = c.dim,
            .patch = .{},
            .blocks = blocks,
            .norm = none,
            .a_w1 = .{},
            .a_w2 = .{},
            .image_start = none,
            .image_end = none,
            .image_newline = none,
        };
        errdefer self.deinit();

        const dryFresh = struct {
            fn owned(dst: *Dsv41Vision, dims: []const c_int, dtype: mlx.mlx_dtype) !A {
                var arr = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(arr);
                try mlx.check(mlx.engine.freshArray(&arr, dims, dtype));
                try dst.dry_arrays.append(dst.allocator, arr);
                return arr;
            }
            fn raw(dims: []const c_int, dtype: mlx.mlx_dtype) !A {
                var arr = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(arr);
                try mlx.check(mlx.engine.freshArray(&arr, dims, dtype));
                return arr;
            }
            fn makeLin(dst: *Dsv41Vision, comptime fmt: []const u8, args: anytype, out_dim: usize, in_dim: usize, with_bias: bool, quantize: bool) !Lin {
                var l: Lin = .{};
                if (with_bias) l.bias = try owned(dst, &.{ci(out_dim)}, .bfloat16);
                var name_buf: [128]u8 = undefined;
                const name = try std.fmt.bufPrint(&name_buf, fmt ++ ".weight", args);
                if (quantize and quantizesAtLoad(name, true, &.{ out_dim, in_dim })) {
                    const packed_cols = (in_dim * common.QUANT_BITS) / 32;
                    const groups = in_dim / QUANT_GROUP;
                    var q = common.AffineLinear{
                        .w = try raw(&.{ ci(out_dim), ci(packed_cols) }, .uint32),
                        .scales = none,
                        .biases = none,
                        .bits = common.QUANT_BITS,
                        .group_size = QUANT_GROUP,
                    };
                    errdefer q.deinit();
                    q.scales = try raw(&.{ ci(out_dim), ci(groups) }, .bfloat16);
                    q.biases = try raw(&.{ ci(out_dim), ci(groups) }, .bfloat16);
                    l.q = q;
                } else {
                    l.w = try owned(dst, &.{ ci(out_dim), ci(in_dim) }, .bfloat16);
                }
                return l;
            }
        };

        {
            const scope = mlx.engine.enter(self.s);
            defer scope.end();
            var rec = plan_api.Recorder.begin(allocator);
            defer rec.deinit();
            var driver: plan_api.Driver = .{ .gpa = allocator };
            defer driver.deinit();
            try core.beginRecording(.{ .dry = .{ .driver = &driver } }, &rec);
            defer core.endRecording() catch {};

            self.patch = try dryFresh.makeLin(&self, "vision.patch_embed.proj", .{}, d, feat, true, quantize_at_load);
            for (blocks, 0..) |*b, i| {
                b.norm1 = try dryFresh.owned(&self, &.{ci(d)}, .bfloat16);
                b.norm2 = try dryFresh.owned(&self, &.{ci(d)}, .bfloat16);
                b.wqkv = try dryFresh.makeLin(&self, "vision.blocks.{d}.attn.wqkv", .{i}, qkv_dim, d, true, quantize_at_load);
                b.wo = try dryFresh.makeLin(&self, "vision.blocks.{d}.attn.wo", .{i}, d, d, true, quantize_at_load);
                b.w1 = try dryFresh.makeLin(&self, "vision.blocks.{d}.mlp.w1", .{i}, gate_up_dim, d, false, quantize_at_load);
                b.w2 = try dryFresh.makeLin(&self, "vision.blocks.{d}.mlp.w2", .{i}, d, v.inter, false, quantize_at_load);
            }
            self.norm = try dryFresh.owned(&self, &.{ci(d)}, .bfloat16);
            self.a_w1 = try dryFresh.makeLin(&self, "aligner.w1", .{}, c.dim, fold, true, quantize_at_load);
            self.a_w2 = try dryFresh.makeLin(&self, "aligner.w2", .{}, c.dim, c.dim, true, quantize_at_load);
            self.image_start = try dryFresh.owned(&self, &.{ci(c.dim)}, .bfloat16);
            self.image_end = try dryFresh.owned(&self, &.{ci(c.dim)}, .bfloat16);
            self.image_newline = try dryFresh.owned(&self, &.{ci(c.dim)}, .bfloat16);
        }

        try self.warmEngineDry(quantize_at_load);
        return self;
    }

    fn initOpts(allocator: std.mem.Allocator, config: model.ModelConfig, weights: *model_weights.Weights, consume: bool) !Dsv41Vision {
        const quantize_at_load = !common.shared().vision_bf16;
        const c = cfg_mod.ofPtr(&config) orelse return error.MissingVisionWeights;
        const v = c.vision orelse return error.MissingVisionWeights;
        if (engineGap(v)) |g| {
            log.err("[vision] Sushi Cooler does not support this vision tower: an image of {d} rows reaches {s}\n", .{ g.rows, g.what });
            return error.VisionTowerNotPorted;
        }
        // The requantization's kernel is this load's to make, as the warm's are.
        const making = @import("../arch/handle.zig").making(true);
        defer if (making) |seal| seal.end();
        var self = try load(allocator, config, weights, quantize_at_load, consume);
        errdefer self.deinit();
        try self.warmEngine();
        return self;
    }

    fn stream(_: *const Dsv41Vision) mlx.mlx_stream {
        return mlx.engine.stream();
    }

    /// Cooler engine stream: where callers make patch arrays and join spans.
    pub fn ownStream(_: *const Dsv41Vision) ?mlx.mlx_stream {
        return mlx.engine.stream();
    }

    pub fn writesMedia(_: *const Dsv41Vision) bool {
        return true;
    }

    pub fn makeMedia(self: *Dsv41Vision, rows: usize) !A {
        return @import("../tensor/plan/plan_host.zig").encode_media.makeMedia(self.out_dim, rows, .bfloat16);
    }

    pub fn encodeIntoRaw(self: *Dsv41Vision, media: *A, row0: usize, pixels: []const u8, grid_h: u32, grid_w: u32) !void {
        const s = mlx.engine.stream();
        const scope = mlx.engine.enter(s);
        defer scope.end();
        const n: usize = @as(usize, grid_h) * grid_w;
        const feat: usize = 3 * @as(usize, self.v.patch) * self.v.patch;
        if (pixels.len != n * feat * @sizeOf(f32)) return error.InvalidPatchGrid;
        const patches = try mlx.newData(pixels.ptr, &[_]c_int{ @intCast(n), @intCast(feat) }, .float32);
        defer _ = mlx.mlx_array_free(patches);
        const sp = try self.encode(patches, grid_h, grid_w);
        defer _ = mlx.mlx_array_free(sp);
        try @import("../tensor/plan/plan_host.zig").encode_media.writeRows(media, row0, sp, self.out_dim, s);
    }

    pub fn encodeInto(self: *Dsv41Vision, xfm: *@import("../trunk.zig").Trunk, media: *A, row0: usize, pixels: []const u8, grid_h: u32, grid_w: u32) !void {
        const m = types.upper.modelOf(xfm) orelse return error.Dsv41NoModel;
        return @import("../tensor/plan/plan_host.zig").encode_media.runInto(
            *Dsv41Vision,
            if (m.plans) |p| &p.host else null,
            "[dsv41-plan]",
            self,
            media,
            row0,
            pixels,
            grid_h,
            grid_w,
            encodeIntoRaw,
        );
    }

    /// The engine runs this pass: its ops take over and its pool may hold the pass's scratch, or the encode's bill
    /// when one is installed.
    const Run = struct {
        makers: mlx.engine.Makers,

        fn end(r: Run) void {
            r.makers.end();
        }
    };

    fn engage(self: *const Dsv41Vision, patches: usize) !Run {
        if (!types.upper.visionBilled() and !plan_api.planned()) try mlx.engine.budget(scratchOf(self.v, self.out_dim, patches));
        return .{ .makers = mlx.engine.makers(true) };
    }

    /// `quantize` false keeps every linear bf16 (the reference-parity tests).
    pub fn initWith(allocator: std.mem.Allocator, config: model.ModelConfig, weights: *model_weights.Weights, quantize: bool) !Dsv41Vision {
        return load(allocator, config, weights, quantize, true);
    }

    fn load(allocator: std.mem.Allocator, config: model.ModelConfig, weights: *model_weights.Weights, quantize: bool, consume: bool) !Dsv41Vision {
        return loadOpts(allocator, config, weights, quantize, consume, false, null);
    }

    fn loadOpts(
        allocator: std.mem.Allocator,
        config: model.ModelConfig,
        weights: *model_weights.Weights,
        quantize: bool,
        consume: bool,
        dynamic: bool,
        quant_arrays: ?*std.ArrayList(A),
    ) !Dsv41Vision {
        const c = cfg_mod.ofPtr(&config) orelse return error.MissingVisionWeights;
        const v = c.vision orelse return error.MissingVisionWeights;
        const d = v.hidden;
        const feat = std.math.mul(u32, 3, std.math.mul(u32, v.patch, v.patch) catch return error.TensorShape) catch return error.TensorShape;
        const fold = std.math.mul(u32, d, std.math.mul(u32, v.downsample, v.downsample) catch return error.TensorShape) catch return error.TensorShape;
        const qkv_dim = std.math.mul(u32, 3, d) catch return error.TensorShape;
        const gate_up_dim = std.math.mul(u32, 2, v.inter) catch return error.TensorShape;
        const blocks = try allocator.alloc(Block, v.layers);
        errdefer allocator.free(blocks);
        for (blocks) |*b| b.* = .{};
        var self: Dsv41Vision = .{
            .allocator = allocator,
            .s = mlx.engine.stream(),
            .v = v,
            .out_dim = c.dim,
            .patch = .{},
            .blocks = blocks,
            .norm = none,
            .a_w1 = .{},
            .a_w2 = .{},
            .image_start = none,
            .image_end = none,
            .image_newline = none,
        };
        errdefer {
            self.release();
            _ = mlx.mlx_stream_free(self.s);
        }
        var ld: Load = .{
            .weights = weights,
            .s = mlx.engine.stream(),
            .quantize = quantize,
            .consume = consume,
            .dynamic = dynamic,
            .quant_arrays = quant_arrays,
            .allocator = allocator,
        };
        var clock = io_util.Stopwatch.init(std.Io.Threaded.global_single_threaded.io());
        self.patch = try lin(&ld, "vision.patch_embed.proj", .{}, d, feat, true);
        for (blocks, 0..) |*b, i| {
            b.norm1 = try tensor(weights, "vision.blocks.{d}.norm1.weight", .{i});
            b.norm2 = try tensor(weights, "vision.blocks.{d}.norm2.weight", .{i});
            b.wqkv = try lin(&ld, "vision.blocks.{d}.attn.wqkv", .{i}, qkv_dim, d, true);
            b.wo = try lin(&ld, "vision.blocks.{d}.attn.wo", .{i}, d, d, true);
            b.w1 = try lin(&ld, "vision.blocks.{d}.mlp.w1", .{i}, gate_up_dim, d, false);
            b.w2 = try lin(&ld, "vision.blocks.{d}.mlp.w2", .{i}, d, v.inter, false);
        }
        self.norm = try tensor(weights, "vision.norm.weight", .{});
        self.a_w1 = try lin(&ld, "aligner.w1", .{}, c.dim, fold, true);
        self.a_w2 = try lin(&ld, "aligner.w2", .{}, c.dim, c.dim, true);
        self.image_start = try tensor(weights, "image_start", .{});
        self.image_end = try tensor(weights, "image_end", .{});
        self.image_newline = try tensor(weights, "image_newline", .{});
        log.info("Vision encoder: DeepSeek-V4.1 ViT (depth={d}, hidden={d}, heads={d}, patch={d}, downsample={d})\n", .{ v.layers, d, v.heads, v.patch, v.downsample });
        if (!quantize and common.shared().vision_bf16) log.info("[vision] tower kept bf16 (--vision-bf16): {d:.2} GB\n", .{@as(f64, @floatFromInt(ld.bf16_bytes)) / 1e9});
        if (ld.linears > 0) log.info("[vision] tower requantized at load: bf16 {d:.2} GB -> affine{d} g{d} {d:.2} GB ({d} linears, {d} ms)\n", .{
            @as(f64, @floatFromInt(ld.bf16_bytes)) / 1e9,
            common.QUANT_BITS,
            QUANT_GROUP,
            @as(f64, @floatFromInt(ld.quant_bytes)) / 1e9,
            ld.linears,
            clock.read() / std.time.ns_per_ms,
        });
        return self;
    }

    fn release(self: *Dsv41Vision) void {
        self.patch.release();
        for (self.blocks) |*b| for ([_]*Lin{ &b.wqkv, &b.wo, &b.w1, &b.w2 }) |l| l.release();
        self.a_w1.release();
        self.a_w2.release();
    }

    pub fn deinit(self: *Dsv41Vision) void {
        self.release();
        for (self.dry_arrays.items) |a| {
            if (a.ctx != null) _ = mlx.mlx_array_free(a);
        }
        self.dry_arrays.deinit(self.allocator);
        self.allocator.free(self.blocks);
        _ = mlx.mlx_stream_free(self.s);
    }

    /// Encode one image: `patches` is `[grid_h * grid_w, 3 * p * p]`. Returns the trunk's whole span,
    /// `[1, spanRows, out_dim]`, evaluated.
    pub fn forward(self: *Dsv41Vision, patches: A, grid_h: u32, grid_w: u32) !A {
        const out = try self.encode(patches, grid_h, grid_w);
        // The pass's scratch leaves the pool; the span stays.
        if (!plan_api.planned()) mlx.engine.trim();
        return out;
    }

    pub fn encode(self: *Dsv41Vision, patches: A, grid_h: u32, grid_w: u32) !A {
        transient_peak.begin();
        defer transient_peak.end(.vision_encode, @as(usize, grid_h) * grid_w, null);
        const run = try self.engage(@as(usize, grid_h) * grid_w);
        defer run.end();
        const hidden = try self.towerHidden(patches, grid_h, grid_w);
        defer _ = mlx.mlx_array_free(hidden);
        return self.tail(hidden, grid_h, grid_w);
    }

    /// The aligner and the span of a tower output `hidden`, evaluated.
    fn tail(self: *Dsv41Vision, hidden: A, grid_h: u32, grid_w: u32) !A {
        var sc = Scope.plain(self.allocator, self.stream());
        defer sc.deinit();
        const feats = try self.aligner(&sc, hidden, grid_h, grid_w);
        const out = sc.out(try self.span(&sc, feats, grid_h, grid_w));
        errdefer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_array_eval(out));
        return out;
    }

    /// Patch counts whose one-block runs between them reach every pipeline of an image under the release's
    /// geometry: query chunks whole or short of a 64, key counts whole 32s or not, and a last chunk of 1 to 4 and
    /// of 5 to 8 rows (the vector attention kernels), over at most 8,192 keys and over more (their blocks on a Max
    /// and an Ultra).
    const warm_patches = [_]usize{ 1536, 1509, 1632, 1537, 1544, 8200, 8193 };

    /// Warms that ran in this process: tests read it to see that a load from a manifest ran none.
    pub var warms: u32 = 0;

    /// Dry PSO warmup for `initDryForPlan`: compiles all ViT/aligner/span PSOs (and dummy `[128, 128]`
    /// `common.requantize(..., g=128)` when quantized) under `core.dry_makes = true` with 0 B GPU RAM and
    /// 0 SSD I/O before `core.seal(true)`. Skips immediately when the manifest/process already warmed `key`.
    fn warmEngineDry(self: *Dsv41Vision, quantize: bool) !void {
        var key_buf: [96]u8 = undefined;
        const v = self.v;
        const key = std.fmt.bufPrint(&key_buf, "{s}/{d}.{d}.{d}.{d}.{d}.{d}/w1", .{
            if (quantize) "q8" else "bf16",
            v.hidden,
            v.heads,
            v.inter,
            v.patch,
            v.downsample,
            self.out_dim,
        }) catch return error.TensorShape;
        if (cooler_pipelines.takeVisionWarmMarker(key)) return;
        warms += 1;
        const making = @import("../arch/handle.zig").making(true);
        defer if (making) |seal| seal.end();
        var clock = io_util.Stopwatch.init(std.Io.Threaded.global_single_threaded.io());
        const made_before = mlx.engine.pipelinesMade().count;
        const scope = mlx.engine.enter(self.stream());
        defer scope.end();

        var stage = probe_driver.DryStage.init(self.allocator);
        defer stage.deinit();

        if (quantize) {
            const QuantCtx = struct { s: mlx.mlx_stream };
            _ = try stage.run(QuantCtx{ .s = self.stream() }, struct {
                fn body(ctx: QuantCtx) !void {
                    const makers = mlx.engine.makers(true);
                    defer makers.end();
                    var dummy = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(dummy);
                    try mlx.check(mlx.engine.freshArray(&dummy, &[_]c_int{ 128, 128 }, .bfloat16));
                    var q = try common.requantize(dummy, QUANT_GROUP, ctx.s);
                    q.deinit();
                }
            }.body);
        }

        const feat: usize = 3 * self.v.patch * self.v.patch;
        const PatchCtx = struct { tower: *Dsv41Vision, n: usize, feat: usize };
        for (warm_patches) |n| {
            _ = try stage.run(PatchCtx{ .tower = self, .n = n, .feat = feat }, struct {
                fn body(ctx: PatchCtx) !void {
                    var patches = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(patches);
                    try mlx.check(mlx.engine.freshArray(&patches, &[_]c_int{ ci(ctx.n), ci(ctx.feat) }, .float32));
                    const run = try ctx.tower.engage(ctx.n);
                    defer run.end();
                    const hidden = try ctx.tower.towerAfter(patches, 1, @intCast(ctx.n), 1);
                    defer _ = mlx.mlx_array_free(hidden);
                    _ = mlx.mlx_array_free(try ctx.tower.tail(hidden, 1, @intCast(ctx.n)));
                }
            }.body);
        }
        log.info("[vision] engine tower dry-warmed: {d} pipelines, {d} ms\n", .{
            mlx.engine.pipelinesMade().count - made_before,
            clock.read() / std.time.ns_per_ms,
        });
        cooler_pipelines.recordVisionWarmMarker(key);
    }

    fn warmEngine(self: *Dsv41Vision) !void {
        var key_buf: [96]u8 = undefined;
        const v = self.v;
        const key = std.fmt.bufPrint(&key_buf, "{s}/{d}.{d}.{d}.{d}.{d}.{d}/w1", .{ if (self.blocks[0].wqkv.q != null) "q8" else "bf16", v.hidden, v.heads, v.inter, v.patch, v.downsample, self.out_dim }) catch return error.TensorShape;
        // A manifest of this load's key that holds the warm: its pipelines are made, so the run would find them all.
        if (cooler_pipelines.takeVisionWarmMarker(key)) return;
        warms += 1;
        const making = @import("../arch/handle.zig").making(true).?;
        defer making.end();
        var clock = io_util.Stopwatch.init(std.Io.Threaded.global_single_threaded.io());
        const made_before = mlx.engine.pipelinesMade().count;
        const feat: usize = 3 * self.v.patch * self.v.patch;
        for (warm_patches) |n| {
            const zeros = try self.allocator.alloc(f32, n * feat);
            defer self.allocator.free(zeros);
            @memset(zeros, 0);
            // The engine's own array, made between forwards: the pool's cap rises by it until the pass's cap replaces it.
            mlx.engine.room(&.{zeros.len * @sizeOf(f32)});
            const patches = blk: {
                const scope = mlx.engine.enter(self.stream());
                defer scope.end();
                break :blk try mlx.newData(zeros.ptr, &[_]c_int{ ci(n), ci(feat) }, .float32);
            };
            defer _ = mlx.mlx_array_free(patches);
            const run = try self.engage(n);
            defer run.end();
            const hidden = try self.towerAfter(patches, 1, @intCast(n), 1);
            defer _ = mlx.mlx_array_free(hidden);
            _ = mlx.mlx_array_free(try self.tail(hidden, 1, @intCast(n)));
        }
        mlx.engine.trim();
        log.info("[vision] engine tower warmed: {d} pipelines, {d} ms\n", .{ mlx.engine.pipelinesMade().count - made_before, clock.read() / std.time.ns_per_ms });
        cooler_pipelines.recordVisionWarmMarker(key);
    }

    /// The ViT through its final norm: `[grid_h * grid_w, hidden]`, evaluated; the caller frees it.
    pub fn towerHidden(self: *Dsv41Vision, patches: A, grid_h: u32, grid_w: u32) !A {
        return self.towerAfter(patches, grid_h, grid_w, self.blocks.len);
    }

    /// The stream after the patch embedding and the first `n_blocks` blocks (the final norm only after all of them).
    pub fn towerAfter(self: *Dsv41Vision, patches: A, grid_h: u32, grid_w: u32, n_blocks: usize) !A {
        const v = self.v;
        const n: usize = @as(usize, grid_h) * grid_w;
        const shape = mlx.getShape(patches);
        if (n == 0 or shape.len != 2 or shape[0] != ci(n) or shape[1] != ci(3 * v.patch * v.patch)) return error.InvalidPatchGrid;
        const run = try self.engage(n);
        defer run.end();
        var x: A = blk: {
            var sc = Scope.plain(self.allocator, self.stream());
            defer sc.deinit();
            const e = sc.out(try self.patch.apply(&sc, try sc.astype(patches, .bfloat16)));
            errdefer _ = mlx.mlx_array_free(e);
            try mlx.check(mlx.mlx_array_eval(e));
            break :blk e;
        };
        defer _ = mlx.mlx_array_free(x);
        var rope_sc = Scope.plain(self.allocator, self.stream());
        defer rope_sc.deinit();
        const rope = try ropeTables(&rope_sc, v, grid_h, grid_w);
        for (self.blocks[0..n_blocks]) |*b| {
            var sc = Scope.plain(self.allocator, self.stream());
            defer sc.deinit();
            const attn = try self.attention(&sc, try sc.rms(x, b.norm1, EPS), b, rope);
            const mid = try sc.add(x, attn);
            const next = sc.out(try sc.add(mid, try self.mlp(&sc, try sc.rms(mid, b.norm2, EPS), b)));
            errdefer _ = mlx.mlx_array_free(next);
            try mlx.check(mlx.mlx_array_eval(next));
            _ = mlx.mlx_array_free(x);
            x = next;
        }
        if (n_blocks < self.blocks.len) {
            var partial = mlx.mlx_array_new();
            _ = mlx.mlx_array_set(&partial, x);
            return partial;
        }
        var sc = Scope.plain(self.allocator, self.stream());
        defer sc.deinit();
        const out = sc.out(try sc.rms(x, self.norm, EPS));
        errdefer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_array_eval(out));
        return out;
    }

    const Rope = struct { cos: A, sin: A };

    /// The release's 2-D rope: each rotate-half pair of a head carries a row angle in its first half of
    /// pairs and a column angle in its second, `[n, 1, head_dim / 2]` f32 apiece.
    fn ropeTables(sc: *Scope, v: cfg_mod.Vision, grid_h: u32, grid_w: u32) !Rope {
        const half: usize = v.headDim() / 2;
        const n: usize = @as(usize, grid_h) * grid_w;
        const cos = try sc.a.alloc(f32, n * half);
        defer sc.a.free(cos);
        const sin = try sc.a.alloc(f32, n * half);
        defer sc.a.free(sin);
        try fillRopeTablesHost(sc.a, half, v.rope_theta, grid_h, grid_w, cos, sin);
        const shape = [_]c_int{ ci(n), 1, ci(half) };
        return .{ .cos = try sc.keep(try mlx.newData(cos.ptr, &shape, .float32)), .sin = try sc.keep(try mlx.newData(sin.ptr, &shape, .float32)) };
    }

    fn fillRopeTablesHost(
        a: std.mem.Allocator,
        half: usize,
        rope_theta: f64,
        grid_h: u32,
        grid_w: u32,
        cos: []f32,
        sin: []f32,
    ) !void {
        const axis = half / 2;
        if (grid_h == 0 or grid_w == 0 or axis == 0) return;
        const inv = try a.alloc(f32, axis);
        defer a.free(inv);
        for (0..axis) |i| {
            const e = @as(f64, @floatFromInt(2 * i)) / @as(f64, @floatFromInt(half));
            inv[i] = @floatCast(1.0 / std.math.pow(f64, rope_theta, e));
        }
        const row_cos = try a.alloc(f32, @as(usize, grid_h) * axis);
        defer a.free(row_cos);
        const row_sin = try a.alloc(f32, @as(usize, grid_h) * axis);
        defer a.free(row_sin);
        const col_cos = try a.alloc(f32, @as(usize, grid_w) * axis);
        defer a.free(col_cos);
        const col_sin = try a.alloc(f32, @as(usize, grid_w) * axis);
        defer a.free(col_sin);

        for (0..grid_h) |r| {
            const rf: f32 = @floatFromInt(r);
            for (0..axis) |i| {
                const hr = rf * inv[i];
                row_cos[r * axis + i] = @cos(hr);
                row_sin[r * axis + i] = @sin(hr);
            }
        }
        for (0..grid_w) |col| {
            const cf: f32 = @floatFromInt(col);
            for (0..axis) |i| {
                const wc = cf * inv[i];
                col_cos[col * axis + i] = @cos(wc);
                col_sin[col * axis + i] = @sin(wc);
            }
        }

        const V8 = @Vector(8, f32);
        for (0..grid_h) |r| {
            const rc = row_cos[r * axis ..][0..axis];
            const rs = row_sin[r * axis ..][0..axis];
            for (0..grid_w) |col| {
                const row = r * grid_w + col;
                const cc = col_cos[col * axis ..][0..axis];
                const cs = col_sin[col * axis ..][0..axis];
                const dc = cos[row * half ..][0..half];
                const ds = sin[row * half ..][0..half];
                var i: usize = 0;
                while (i + 8 <= axis) : (i += 8) {
                    dc[i..][0..8].* = @as(V8, rc[i..][0..8].*);
                    ds[i..][0..8].* = @as(V8, rs[i..][0..8].*);
                    dc[axis + i ..][0..8].* = @as(V8, cc[i..][0..8].*);
                    ds[axis + i ..][0..8].* = @as(V8, cs[i..][0..8].*);
                }
                while (i < axis) : (i += 1) {
                    dc[i] = rc[i];
                    ds[i] = rs[i];
                    dc[axis + i] = cc[i];
                    ds[axis + i] = cs[i];
                }
            }
        }
    }

    /// `x [n, heads, head_dim]` rotated in f32, back in its dtype.
    fn rotate(sc: *Scope, x: A, r: Rope) !A {
        const f = try sc.astype(x, .float32);
        const half = sc_mod.dim(x, 2) / 2;
        const x1 = try sc.slice(f, 2, 0, half);
        const x2 = try sc.slice(f, 2, half, 2 * half);
        const lo = try sc.sub(try sc.mul(x1, r.cos), try sc.mul(x2, r.sin));
        const hi = try sc.add(try sc.mul(x2, r.cos), try sc.mul(x1, r.sin));
        return sc.astype(try sc.concat(&.{ lo, hi }, 2), mlx.mlx_array_dtype(x));
    }

    fn attention(self: *Dsv41Vision, sc: *Scope, x: A, b: *const Block, r: Rope) !A {
        const heads: usize = self.v.heads;
        const hd: usize = self.v.headDim();
        const n = sc_mod.dim(x, 0);
        const qkv = try sc.reshape(try b.wqkv.apply(sc, x), &.{ ci(n), 3, ci(heads), ci(hd) });
        var parts: [3]A = undefined;
        inline for (0..3) |j| {
            var p = try sc.reshape(try sc.slice(qkv, 1, j, j + 1), &.{ ci(n), ci(heads), ci(hd) });
            if (j < 2) p = try rotate(sc, p, r);
            parts[j] = try sc.transpose(p, &.{ 1, 0, 2 }); // [heads, n, hd]
        }
        const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
        const q = try sc.expand(parts[0], 0);
        const k = try sc.expand(parts[1], 0);
        const val = try sc.expand(parts[2], 0);
        var pieces: std.ArrayList(A) = .empty;
        defer pieces.deinit(self.allocator);
        var lo: usize = 0;
        while (lo < n) : (lo += QUERY_CHUNK) {
            const hi = @min(n, lo + QUERY_CHUNK);
            const q_chunk = try sc.slice(q, 2, lo, hi);
            var o = mlx.mlx_array_new();
            const piece = try sc.res(mlx.mlx_fast_scaled_dot_product_attention(&o, q_chunk, k, val, scale, "", none, none, false, sc.s), &o);
            try mlx.check(mlx.mlx_array_eval(piece));
            try pieces.append(self.allocator, piece);
        }
        const joined = try sc.concat(pieces.items, 2);
        return b.wo.apply(sc, try sc.reshape(try sc.transpose(joined, &.{ 0, 2, 1, 3 }), &.{ ci(n), ci(heads * hd) }));
    }

    /// `w2(silu(gate) * up)`, gate and up the halves of `w1`'s output; silu rounds to bf16 before the product.
    fn mlp(self: *Dsv41Vision, sc: *Scope, x: A, b: *const Block) !A {
        const gu = try b.w1.apply(sc, x);
        const gate = try sc.astype(try sc.slice(gu, 1, 0, self.v.inter), .float32);
        const up = try sc.slice(gu, 1, self.v.inter, 2 * self.v.inter);
        const act = try sc.astype(try sc.mul(gate, try sc.sigmoid(gate)), .bfloat16);
        return b.w2.apply(sc, try sc.mul(act, up));
    }

    /// `Aligner.forward`: the grid zero-padded to multiples of the ratio, every block unfolded channel-major
    /// into one row, then `w2(gelu(w1(x)))` -> `[llm_h * llm_w, out_dim]`.
    fn aligner(self: *Dsv41Vision, sc: *Scope, hidden: A, grid_h: u32, grid_w: u32) !A {
        const r: usize = self.v.downsample;
        const c: usize = self.v.hidden;
        const lh: usize = llmCells(grid_h, self.v.downsample);
        const lw: usize = llmCells(grid_w, self.v.downsample);
        var x = try sc.reshape(hidden, &.{ ci(grid_h), ci(grid_w), ci(c) });
        if (lh * r != grid_h or lw * r != grid_w) {
            var padded = mlx.mlx_array_new();
            const zero = try sc.keep(try mlx.newFloat(0.0));
            x = try sc.res(mlx.mlx_pad(&padded, x, &[_]c_int{ 0, 1 }, 2, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ ci(lh * r - grid_h), ci(lw * r - grid_w) }, 2, zero, "constant", sc.s), &padded);
        }
        // [lh, r, lw, r, C] -> [lh, lw, C, r, r]: torch's unfold orders a block's features (c, ky, kx).
        const blocks = try sc.transpose(try sc.reshape(x, &.{ ci(lh), ci(r), ci(lw), ci(r), ci(c) }), &.{ 0, 2, 4, 1, 3 });
        const rows = try sc.reshape(blocks, &.{ ci(lh * lw), ci(c * r * r) });
        const h1 = try self.a_w1.apply(sc, rows);
        return self.a_w2.apply(sc, try gelu(sc, h1));
    }

    /// The trunk's span: start, each aligner row followed by newline, end -> `[1, spanRows, out_dim]`.
    fn span(self: *Dsv41Vision, sc: *Scope, feats: A, grid_h: u32, grid_w: u32) !A {
        const lh: usize = llmCells(grid_h, self.v.downsample);
        const lw: usize = llmCells(grid_w, self.v.downsample);
        const d: c_int = ci(self.out_dim);
        const dt = mlx.mlx_array_dtype(feats);
        const rows = try sc.reshape(feats, &.{ ci(lh), ci(lw), d });
        const nl = try sc.broadcast(try sc.reshape(try sc.astype(self.image_newline, dt), &.{ 1, 1, d }), &.{ ci(lh), 1, d });
        const lines = try sc.reshape(try sc.concat(&.{ rows, nl }, 1), &.{ ci(lh * (lw + 1)), d });
        const start = try sc.reshape(try sc.astype(self.image_start, dt), &.{ 1, d });
        const end = try sc.reshape(try sc.astype(self.image_end, dt), &.{ 1, d });
        return sc.expand(try sc.concat(&.{ start, lines, end }, 0), 0);
    }
};

/// Exact (erf) GELU in f32, rounded back to the input's dtype as torch's bf16 op does.
fn gelu(sc: *Scope, x: A) !A {
    const f = try sc.astype(x, .float32);
    const e = try sc.op1(mlx.mlx_erf, try sc.mul(f, try sc.f(1.0 / @sqrt(2.0))));
    return sc.astype(try sc.mul(try sc.mul(f, try sc.f(0.5)), try sc.add(e, try sc.f(1.0))), mlx.mlx_array_dtype(x));
}

/// GPU bytes one encode of `patches` ViT patches peaks at: activations per block, the query-chunked score
/// sheet and the aligner. A bound, not a measurement.
pub fn encodeScratchBytes(cfg: *const model.ModelConfig, patches: u64) u64 {
    return scratchBound(cfg.qv_heads, cfg.qv_hidden, cfg.qv_intermediate, cfg.qv_out_hidden, cfg.qv_merge, patches);
}

fn scratchOf(v: cfg_mod.Vision, out_hidden: u32, patches: usize) u64 {
    return scratchBound(v.heads, v.hidden, v.inter, out_hidden, v.downsample, patches);
}

fn scratchBound(heads: u64, hidden: u64, inter: u64, out_hidden: u64, merge: u64, patches: u64) u64 {
    const scores = 4 * heads * @min(patches, @as(u64, QUERY_CHUNK)) * patches;
    const activations = 4 * patches * (12 * hidden + 6 * inter);
    const aligner = 4 * (patches / @max(merge * merge, 1)) * (hidden * merge * merge + 4 * out_hidden);
    return (64 << 20) + scores * 13 / 10 + @max(activations, aligner);
}

// ── Tests ──

const testing = std.testing;

const release_vision: Processor = .{ .patch = 14, .downsample = 3, .max_tokens = 1024, .min_pixels = 295936, .max_wh_ratio = 0 };

test "dsv41 vision: the resize plan and letterbox match the release's image processor" {
    // Rows of the release's `plan_image_grid` and Pillow's `ImageOps.pad` box at the release config
    // (tests/dsv41/dump_dsv41_vision_fixtures.py writes them from the reference as plan.json).
    const cases = [_]struct { w: u32, h: u32, bw: u32, bh: u32, lh: u32, lw: u32, rw: u32, rh: u32, x: u32, y: u32 }{
        .{ .w = 730, .h = 487, .bw = 742, .bh = 490, .lh = 12, .lw = 18, .rw = 734, .rh = 490, .x = 4, .y = 0 },
        .{ .w = 97, .h = 61, .bw = 686, .bh = 434, .lh = 11, .lw = 17, .rw = 686, .rh = 431, .x = 0, .y = 2 },
        .{ .w = 7000, .h = 1000, .bw = 3528, .bh = 504, .lh = 12, .lw = 84, .rw = 3528, .rh = 504, .x = 0, .y = 0 },
        .{ .w = 4000, .h = 3000, .bw = 1512, .bh = 1134, .lh = 27, .lw = 36, .rw = 1512, .rh = 1134, .x = 0, .y = 0 },
        .{ .w = 14, .h = 14, .bw = 546, .bh = 546, .lh = 13, .lw = 13, .rw = 546, .rh = 546, .x = 0, .y = 0 },
        .{ .w = 1, .h = 1, .bw = 546, .bh = 546, .lh = 13, .lw = 13, .rw = 546, .rh = 546, .x = 0, .y = 0 },
        .{ .w = 5000, .h = 50, .bw = 5446, .bh = 56, .lh = 2, .lw = 130, .rw = 5446, .rh = 54, .x = 0, .y = 1 },
        .{ .w = 50, .h = 5000, .bw = 56, .bh = 5446, .lh = 130, .lw = 2, .rw = 54, .rh = 5446, .x = 1, .y = 0 },
        .{ .w = 1920, .h = 1080, .bw = 1708, .bh = 966, .lh = 23, .lw = 41, .rw = 1708, .rh = 961, .x = 0, .y = 2 },
        .{ .w = 640, .h = 640, .bw = 644, .bh = 644, .lh = 16, .lw = 16, .rw = 644, .rh = 644, .x = 0, .y = 0 },
        .{ .w = 1000, .h = 7000, .bw = 462, .bh = 3234, .lh = 77, .lw = 11, .rw = 462, .rh = 3234, .x = 0, .y = 0 },
        .{ .w = 300, .h = 2900, .bw = 308, .bh = 2912, .lh = 70, .lw = 8, .rw = 301, .rh = 2912, .x = 4, .y = 0 },
    };
    for (cases) |c| {
        const p = planGrid(c.w, c.h, release_vision).?;
        const box = letterbox(c.w, c.h, p.w, p.h);
        try testing.expectEqual(Plan{ .h = c.bh, .w = c.bw, .vit_h = c.bh / 14, .vit_w = c.bw / 14, .llm_h = c.lh, .llm_w = c.lw, .stretch = false }, p);
        try testing.expectEqual(Letterbox{ .rw = c.rw, .rh = c.rh, .x = c.x, .y = c.y }, box);
        try testing.expect(spanTokens(p.llm_h, p.llm_w) <= 1024);
        try testing.expectEqual(spanTokens(p.llm_h, p.llm_w), spanRows(p.vit_h, p.vit_w, 3));
    }
    // A wh cap stretches a wider image into the capped canvas instead of letterboxing it.
    var capped = release_vision;
    capped.max_wh_ratio = 2;
    const wide = planGrid(4000, 1000, capped).?;
    try testing.expectEqual(Plan{ .h = 924, .w = 1848, .vit_h = 66, .vit_w = 132, .llm_h = 22, .llm_w = 44, .stretch = true }, wide);
    var degenerate = release_vision;
    degenerate.min_pixels = 0;
    try testing.expect(planGrid(0, 10, degenerate) == null);
}

test "dsv41 vision: patches hold the letterboxed image in (c, py, px) order and gray elsewhere" {
    const a = testing.allocator;
    var v = release_vision;
    v.min_pixels = 0;
    // A 28x14 image already at the canvas size: patch 0 is the left half, patch 1 the right.
    var rgb: [28 * 14 * 3]u8 = undefined;
    for (0..14) |y| for (0..28) |x| {
        const val: u8 = if (x < 14) 255 else 0;
        rgb[(y * 28 + x) * 3 + 0] = val;
        rgb[(y * 28 + x) * 3 + 1] = 51;
        rgb[(y * 28 + x) * 3 + 2] = val;
    };
    const px = try preprocess(a, &rgb, 14, 28, v);
    defer a.free(px.bytes);
    try testing.expectEqual(@as(u32, 1), px.grid_h);
    try testing.expectEqual(@as(u32, 2), px.grid_w);
    const f = px.floats();
    try testing.expectEqual(@as(usize, 2 * 588), f.len);
    try testing.expectApproxEqAbs(@as(f32, 1.0), f[0], 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 51.0 / 255.0 * 2.0 - 1.0), f[196], 1e-6);
    try testing.expectApproxEqAbs(@as(f32, -1.0), f[588], 1e-6);

    // A 28x7 image lands in a 28x14 canvas centered (rows 4..10): the rows above and below are the fill.
    const small = try preprocess(a, rgb[0 .. 28 * 7 * 3], 7, 28, v);
    defer a.free(small.bytes);
    const g = small.floats();
    try testing.expectEqual(@as(u32, 2), small.grid_w);
    try testing.expectApproxEqAbs(normalizePixel(127), g[0], 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 1.0), g[4 * 14], 1e-6);
    try testing.expectApproxEqAbs(normalizePixel(127), g[11 * 14], 1e-6);
}

test "dsv41 vision: Pixels.floats reads misaligned align(1) byte slices without alignment panic" {
    const want = [_]f32{ -1.0, 0.25, 0.5, 1.0 };
    var backing: [1 + want.len * @sizeOf(f32)]u8 align(4) = @splat(0xAA);
    const misaligned = backing[1..];
    try testing.expectEqual(@as(usize, 1), @intFromPtr(misaligned.ptr) % @alignOf(f32));
    @memcpy(misaligned, std.mem.sliceAsBytes(&want));
    const px = Pixels{ .bytes = misaligned, .h = 14, .w = 14, .grid_h = 1, .grid_w = 1 };
    const got = px.floats();
    try testing.expectEqual(want.len, got.len);
    for (want, got) |w, g| {
        try testing.expectEqual(@as(u32, @bitCast(w)), @as(u32, @bitCast(g)));
    }
}

test "dsv41 vision: vectorized preprocess matches scalar reference across interior and letterboxed patches" {
    const a = testing.allocator;
    const extremes = [_]u8{ 0, 1, 127, 128, 254, 255 };
    const Case = struct { h: u32, w: u32, patch: u32 };
    const cases = [_]Case{
        .{ .h = 28, .w = 42, .patch = 14 }, // exact interior patches (14px -> 8 vec + 6 tail)
        .{ .h = 19, .w = 37, .patch = 14 }, // letterboxed vertically/horizontally
        .{ .h = 12, .w = 15, .patch = 7 }, // patch < 8 (pure scalar tail)
        .{ .h = 33, .w = 33, .patch = 17 }, // patch = 17 (16 vec + 1 tail) + border padding
    };
    for (cases) |tc| {
        var proc = release_vision;
        proc.min_pixels = 0;
        proc.patch = tc.patch;
        const plan = planGrid(tc.w, tc.h, proc).?;
        const box = letterbox(tc.w, tc.h, plan.w, plan.h);
        const rgb = try a.alloc(u8, @as(usize, tc.h) * tc.w * 3);
        defer a.free(rgb);
        for (rgb, 0..) |*b, i| {
            b.* = if (i < extremes.len * 3) extremes[i % extremes.len] else @truncate((i * 29 + 17) % 256);
        }

        const px = try preprocess(a, rgb, tc.h, tc.w, proc);
        defer a.free(px.bytes);
        const got = px.floats();

        const resized: ?[]u8 = if (box.rw == tc.w and box.rh == tc.h)
            null
        else
            try common.resizeRgbU8(a, rgb, tc.h, tc.w, box.rh, box.rw, .bicubic);
        defer if (resized) |r| a.free(r);
        const content = resized orelse rgb;

        const fill = normalizePixel(127);
        const feat: usize = 3 * @as(usize, tc.patch) * tc.patch;
        for (0..plan.vit_h) |vh| for (0..plan.vit_w) |vw| {
            const row_base = (vh * plan.vit_w + vw) * feat;
            for (0..3) |c| for (0..tc.patch) |py| for (0..tc.patch) |px_i| {
                const y = vh * tc.patch + py;
                const x = vw * tc.patch + px_i;
                const inside = y >= box.y and y < box.y + box.rh and x >= box.x and x < box.x + box.rw;
                const want = if (inside) normalizePixel(content[((y - box.y) * box.rw + (x - box.x)) * 3 + c]) else fill;
                const actual = got[row_base + (c * tc.patch + py) * tc.patch + px_i];
                try testing.expectEqual(@as(u32, @bitCast(want)), @as(u32, @bitCast(actual)));
            };
        };
    }
}

test "dsv41 vision: the encode bill grows with the patches and stays under 2 GB at the processor's cap" {
    const cfg = model.ModelConfig{ .qv_heads = 16, .qv_hidden = 1024, .qv_intermediate = 2816, .qv_out_hidden = 5120, .qv_merge = 3 };
    const max_patches: u64 = 9 * 1022;
    const cap = encodeScratchBytes(&cfg, max_patches);
    try testing.expect(cap > encodeScratchBytes(&cfg, max_patches / 2));
    try testing.expect(cap < 2 * (1 << 30));
}

// ── Parity against the release's reference (tests/dsv41/dump_dsv41_vision_fixtures.py) ──
//
// The fixture holds the reference's bf16 processor patches and tower/aligner outputs on two images, and the
// pack's own tower tensors; both sit under `kld-teacher/dsv41-vision` in the models root. The tests skip
// when it is absent.

fn fixtureFile(buf: []u8, comptime name: [:0]const u8) ![:0]const u8 {
    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = try @import("../test_models.zig").packPath(&dir_buf, "kld-teacher/dsv41-vision");
    const text = std.fmt.bufPrint(buf, "{s}/" ++ name ++ "\x00", .{dir}) catch return error.SkipZigTest;
    const path = text[0 .. text.len - 1 :0];
    (std.Io.Dir.openFileAbsolute(testing.io, path, .{}) catch return error.SkipZigTest).close(testing.io);
    return path;
}

fn loadFile(path: [*:0]const u8) !model_weights.Weights {
    var weights = model_weights.Weights.init(testing.allocator);
    errdefer weights.deinit();
    const cpu = mlx.engine.stream();
    defer _ = mlx.mlx_stream_free(cpu);
    try model_weights.loadSafetensorsFile(testing.allocator, &weights, path, cpu, true);
    return weights;
}

fn fixtureTensor(fx: *const model_weights.Weights, case: []const u8, comptime what: []const u8) !A {
    var buf: [64]u8 = undefined;
    const a = fx.get(try std.fmt.bufPrint(&buf, "{s}_" ++ what, .{case})) orelse return error.MissingFixtureTensor;
    try mlx.check(mlx.mlx_array_eval(a));
    return a;
}

/// Round to the nearest bf16 (ties to even), as a float.
fn bf16Round(x: f32) f32 {
    const bits: u32 = @bitCast(x);
    const rounded = (bits +% 0x7fff +% ((bits >> 16) & 1)) & 0xffff0000;
    return @bitCast(rounded);
}

fn releaseConfig() !model.ModelConfig {
    var cfg: model.ModelConfig = .{};
    cfg.setOwnConfig(try cfg_mod.parseText(cfg_mod.release_config));
    return cfg;
}

test "dsv41 vision: the processor's patches equal the reference's, bf16 for bf16" {
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    var fx = try loadFile((try fixtureFile(&buf, "fixture.safetensors")).ptr);
    defer fx.deinit();
    const rc = try releaseConfig();
    const proc = Processor.of(cfg_mod.ofPtr(&rc).?.vision.?);
    for ([_][]const u8{ "odd", "photo" }) |case| {
        const rgb_arr = try fixtureTensor(&fx, case, "rgb");
        const shape = mlx.getShape(rgb_arr);
        const h: u32 = @intCast(shape[0]);
        const w: u32 = @intCast(shape[1]);
        const rgb = mlx.mlx_array_data_uint8(rgb_arr).?[0 .. @as(usize, h) * w * 3];
        const px = try preprocess(testing.allocator, rgb, h, w, proc);
        defer testing.allocator.free(px.bytes);
        const grid_arr = try fixtureTensor(&fx, case, "grid");
        const grid = mlx.mlx_array_data_int32(grid_arr).?[0..4];
        try testing.expectEqual(@as(u32, @intCast(grid[0])), px.grid_h);
        try testing.expectEqual(@as(u32, @intCast(grid[1])), px.grid_w);
        try testing.expectEqual(@as(usize, @intCast(grid[2] * grid[3])), llmCells(px.grid_h, 3) * llmCells(px.grid_w, 3));
        const want_arr = try fixtureTensor(&fx, case, "patches");
        const got = px.floats();
        try testing.expectEqual(mlx.mlx_array_size(want_arr), got.len);
        const want = mlx.mlx_array_data_float32(want_arr).?[0..got.len];
        var worst: f32 = 0;
        for (got, want) |g, x| worst = @max(worst, @abs(bf16Round(g) - x));
        errdefer std.debug.print("[dsv41-vision] {s} patches max|diff|={e}\n", .{ case, worst });
        try testing.expectEqual(@as(f32, 0), worst);
    }
}

test "dsv41 vision: tower, aligner and span match the reference" {
    try mlx.requireGpu();
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    var fx = try loadFile((try fixtureFile(&buf, "fixture.safetensors")).ptr);
    defer fx.deinit();
    var tower_buf: [std.fs.max_path_bytes]u8 = undefined;
    var weights = try loadFile((try fixtureFile(&tower_buf, "tower.safetensors")).ptr);
    defer weights.deinit();
    var dv = try Dsv41Vision.initWith(testing.allocator, try releaseConfig(), &weights, false);
    defer dv.deinit();
    for ([_][]const u8{ "odd", "photo" }) |case| {
        const grid_arr = try fixtureTensor(&fx, case, "grid");
        const grid = mlx.mlx_array_data_int32(grid_arr).?[0..4];
        const gh: u32 = @intCast(grid[0]);
        const gw: u32 = @intCast(grid[1]);
        const patches = try fixtureTensor(&fx, case, "patches");
        const embed = try dv.towerAfter(patches, gh, gw, 0);
        defer _ = mlx.mlx_array_free(embed);
        const block0 = try dv.towerAfter(patches, gh, gw, 1);
        defer _ = mlx.mlx_array_free(block0);
        const tower = try dv.towerHidden(patches, gh, gw);
        defer _ = mlx.mlx_array_free(tower);
        const span = try dv.forward(patches, gh, gw);
        defer _ = mlx.mlx_array_free(span);
        try testing.expectEqual(@as(c_int, @intCast(spanRows(gh, gw, 3))), mlx.getShape(span)[1]);
        const Stage = struct { name: []const u8, got: A, want: A, min_cos: f32 };
        for ([_]Stage{
            // The first stages are bf16 rounding noise only; deeper ones carry the 32-block drift of two bf16 stacks.
            .{ .name = "embed", .got = embed, .want = try fixtureTensor(&fx, case, "embed"), .min_cos = 0.99999 },
            .{ .name = "block0", .got = block0, .want = try fixtureTensor(&fx, case, "block0"), .min_cos = 0.9999 },
            .{ .name = "tower", .got = tower, .want = try fixtureTensor(&fx, case, "tower"), .min_cos = 0.99 },
            .{ .name = "span", .got = span, .want = try fixtureTensor(&fx, case, "span"), .min_cos = 0.995 },
        }) |stage| {
            const cos = try common.cosineSim(stage.got, stage.want, dv.s);
            const ratio = try common.rmsRatio(stage.got, stage.want, dv.s);
            errdefer std.debug.print("[dsv41-vision] {s} {s} cosine={d:.7} rms_ratio={d:.7}\n", .{ case, stage.name, cos, ratio });
            try testing.expect(cos > stage.min_cos);
            try testing.expect(ratio > 0.99 and ratio < 1.01);
        }
        // The yardstick for the drift: the reference's own fp32 run. Our bf16 tower is as close to it as the
        // reference's bf16 tower is.
        const f32_tower = try fixtureTensor(&fx, case, "tower_f32");
        const ours = try common.cosineSim(tower, f32_tower, dv.s);
        const theirs = try common.cosineSim(try fixtureTensor(&fx, case, "tower"), f32_tower, dv.s);
        errdefer std.debug.print("[dsv41-vision] {s} cosine to the fp32 tower: ours {d:.7}, reference bf16 {d:.7}\n", .{ case, ours, theirs });
        try testing.expect(ours > theirs - 0.002);
    }
}

test "dsv41 vision: the tokenizer reads the image atom as the config's image token, once" {
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = try @import("../test_models.zig").packPath(&buf, "deepseek-ai/DeepSeek-V4.1-Flash-1017");
    var tok = @import("../text_chat.zig").tokenizer.loadTokenizer(testing.io, testing.allocator, dir) catch return error.SkipZigTest;
    defer tok.deinit();
    const rc = try releaseConfig();
    const c = cfg_mod.of(&rc).?;
    const ids = try tok.encode(testing.allocator, "<\xef\xbd\x9cUser\xef\xbd\x9c><\xef\xbd\x9cdeepseek_image\xef\xbd\x9c>\n\nWhat is this?");
    defer testing.allocator.free(ids);
    try testing.expectEqual(@as(usize, 1), std.mem.count(u32, ids, &.{c.image_token_id}));
}

// ── Requantization at load ──

test "dsv41 vision: the load requantizes the block and aligner matrices of whole groups and nothing else" {
    const bf = true;
    try testing.expect(quantizesAtLoad("vision.blocks.0.attn.wqkv.weight", bf, &.{ 3072, 1024 }));
    try testing.expect(quantizesAtLoad("vision.blocks.31.attn.wo.weight", bf, &.{ 1024, 1024 }));
    try testing.expect(quantizesAtLoad("vision.blocks.5.mlp.w1.weight", bf, &.{ 5632, 1024 }));
    try testing.expect(quantizesAtLoad("vision.blocks.5.mlp.w2.weight", bf, &.{ 1024, 2816 }));
    try testing.expect(quantizesAtLoad("aligner.w1.weight", bf, &.{ 5120, 9216 }));
    try testing.expect(quantizesAtLoad("aligner.w2.weight", bf, &.{ 5120, 5120 }));
    // The patch embedding is 588 wide; norms, biases and the delimiters are not block matrices.
    try testing.expect(!quantizesAtLoad("vision.patch_embed.proj.weight", bf, &.{ 1024, 588 }));
    try testing.expect(!quantizesAtLoad("vision.blocks.0.norm1.weight", bf, &.{1024}));
    try testing.expect(!quantizesAtLoad("vision.blocks.0.attn.wqkv.bias", bf, &.{3072}));
    try testing.expect(!quantizesAtLoad("image_start", bf, &.{5120}));
    try testing.expect(!quantizesAtLoad("layers.3.ffn.gate.weight", bf, &.{ 256, 4096 }));
    try testing.expect(!quantizesAtLoad("vision.blocks.0.mlp.w2.weight", bf, &.{ 1024, 2800 }));
    try testing.expect(!quantizesAtLoad("vision.blocks.0.mlp.w2.weight", false, &.{ 1024, 2816 }));
    // Codes plus a bf16 scale and bias per group.
    try testing.expectEqual(@as(u64, 1024 * 1024 + 4 * 1024 * 8), quantizedBytes(1024, 1024));
}

fn putBf16(w: *model_weights.Weights, name: []const u8, shape: []const c_int, seed: u64, scale: f32, base: f32) !void {
    try common.putRandomBf16(w.allocator, &w.map, name, shape, seed, scale, base);
}

const tiny_vision: cfg_mod.Vision = .{ .layers = 2, .hidden = 256, .heads = 4, .inter = 256, .patch = 4, .rope_theta = 10000, .downsample = 2, .max_tokens = 64, .min_pixels = 256, .max_wh_ratio = 0 };
const tiny_dim: u32 = 128;

/// A synthetic tower of the release's structure at widths of whole 128-groups.
fn tinyTower() !model_weights.Weights {
    return towerOf(tiny_vision, tiny_dim);
}

fn towerOf(v: cfg_mod.Vision, dim: u32) !model_weights.Weights {
    const d: c_int = @intCast(v.hidden);
    const inter: c_int = @intCast(v.inter);
    var w = model_weights.Weights.init(testing.allocator);
    errdefer w.deinit();
    var buf: [96]u8 = undefined;
    var seed: u64 = 1;
    const feat: c_int = @intCast(3 * v.patch * v.patch);
    try putBf16(&w, "vision.patch_embed.proj.weight", &.{ d, feat }, 1, 0.1, 0);
    try putBf16(&w, "vision.patch_embed.proj.bias", &.{d}, 2, 0.05, 0);
    for (0..v.layers) |i| {
        const Part = struct { name: []const u8, shape: [2]c_int, rank: u2 };
        const parts = [_]Part{
            .{ .name = "norm1.weight", .shape = .{ d, 0 }, .rank = 1 },
            .{ .name = "norm2.weight", .shape = .{ d, 0 }, .rank = 1 },
            .{ .name = "attn.wqkv.weight", .shape = .{ 3 * d, d }, .rank = 2 },
            .{ .name = "attn.wqkv.bias", .shape = .{ 3 * d, 0 }, .rank = 1 },
            .{ .name = "attn.wo.weight", .shape = .{ d, d }, .rank = 2 },
            .{ .name = "attn.wo.bias", .shape = .{ d, 0 }, .rank = 1 },
            .{ .name = "mlp.w1.weight", .shape = .{ 2 * inter, d }, .rank = 2 },
            .{ .name = "mlp.w2.weight", .shape = .{ d, inter }, .rank = 2 },
        };
        for (parts) |p| {
            seed += 1;
            const norm = std.mem.startsWith(u8, p.name, "norm");
            try putBf16(&w, try std.fmt.bufPrint(&buf, "vision.blocks.{d}.{s}", .{ i, p.name }), p.shape[0..p.rank], seed, if (norm) 0.1 else 0.1, if (norm) 1 else 0);
        }
    }
    try putBf16(&w, "vision.norm.weight", &.{d}, 80, 0.1, 1);
    const out: c_int = @intCast(dim);
    try putBf16(&w, "aligner.w1.weight", &.{ out, d * @as(c_int, @intCast(v.downsample * v.downsample)) }, 81, 0.1, 0);
    try putBf16(&w, "aligner.w1.bias", &.{out}, 82, 0.05, 0);
    try putBf16(&w, "aligner.w2.weight", &.{ out, out }, 83, 0.1, 0);
    try putBf16(&w, "aligner.w2.bias", &.{out}, 84, 0.05, 0);
    for ([_][]const u8{ "image_start", "image_end", "image_newline" }) |name| try putBf16(&w, name, &.{out}, 70, 0.1, 0);
    return w;
}

fn tinyConfig() model.ModelConfig {
    return configOf(tiny_vision, tiny_dim);
}

fn configOf(v: cfg_mod.Vision, dim: u32) model.ModelConfig {
    var cfg: model.ModelConfig = .{ .model_type = "deepseek_v41" };
    cfg.setOwnConfig(cfg_mod.Config{ .dim = dim, .vision = v });
    return cfg;
}

test "dsv41 vision: requantized tower holds affine 8-bit g128 codes, frees the bf16 copies and tracks the bf16 tower" {
    try mlx.requireGpu();
    var wq = try tinyTower();
    defer wq.deinit();
    var wb = try tinyTower();
    defer wb.deinit();
    const before = wq.count();
    var dq = try Dsv41Vision.init(testing.allocator, tinyConfig(), &wq);
    defer dq.deinit();
    var db = try Dsv41Vision.initWith(testing.allocator, tinyConfig(), &wb, false);
    defer db.deinit();

    // Two blocks of wqkv, wo, w1, w2 and the aligner's two: their bf16 entries leave the map, the rest stay.
    const linears: u32 = 2 * 4 + 2;
    try testing.expectEqual(before - linears, wq.count());
    try testing.expectEqual(before, wb.count());
    try testing.expect(wq.get("vision.blocks.1.mlp.w2.weight") == null and wq.get("aligner.w1.weight") == null);
    try testing.expect(wq.get("vision.patch_embed.proj.weight") != null and wq.get("vision.blocks.0.attn.wqkv.bias") != null);
    try testing.expect(dq.patch.q == null and dq.patch.w.ctx != null);

    var bytes: u64 = 0;
    for ([_]*const Lin{ &dq.blocks[0].wqkv, &dq.blocks[1].w2, &dq.a_w1 }) |l| {
        const q = l.q.?;
        try testing.expectEqual(@as(u32, 8), q.bits);
        try testing.expectEqual(@as(u32, 128), q.group_size);
        try testing.expectEqual(mlx.mlx_dtype.uint32, mlx.mlx_array_dtype(q.w));
        try testing.expectEqual(mlx.mlx_dtype.bfloat16, mlx.mlx_array_dtype(q.scales));
        try testing.expectEqual(@divExact(mlx.getShape(q.w)[1] * 4, 128), mlx.getShape(q.scales)[1]);
        bytes += mlx.mlx_array_size(q.w) * 4 + (mlx.mlx_array_size(q.scales) + mlx.mlx_array_size(q.biases)) * 2;
    }
    try testing.expectEqual(quantizedBytes(768, 256) + quantizedBytes(256, 256) + quantizedBytes(128, 1024), bytes);

    var prng = std.Random.DefaultPrng.init(7);
    const grid_h: u32 = 6;
    const grid_w: u32 = 8;
    var px: [6 * 8 * 48]f32 = undefined;
    for (&px) |*x| x.* = prng.random().float(f32) * 2 - 1;
    const patches = mlx.mlx_array_new_data(&px, &[_]c_int{ grid_h * grid_w, 48 }, 2, .float32);
    defer _ = mlx.mlx_array_free(patches);
    const got = try dq.forward(patches, grid_h, grid_w);
    defer _ = mlx.mlx_array_free(got);
    const want = try db.forward(patches, grid_h, grid_w);
    defer _ = mlx.mlx_array_free(want);
    const cos = try common.cosineSim(got, want, dq.s);
    errdefer std.debug.print("[dsv41-vision] tiny q8 vs bf16 cosine={d:.6}\n", .{cos});
    try testing.expect(cos > 0.999);
}

test "dsv41 vision: --vision-bf16 keeps bf16 linears and matches the bf16 arm byte for byte" {
    try mlx.requireGpu();
    var wk = try tinyTower();
    defer wk.deinit();
    var wb = try tinyTower();
    defer wb.deinit();
    const before = wk.count();
    common.shared().vision_bf16 = true;
    defer common.shared().vision_bf16 = false;
    var dk = try Dsv41Vision.init(testing.allocator, tinyConfig(), &wk);
    defer dk.deinit();
    var db = try Dsv41Vision.initWith(testing.allocator, tinyConfig(), &wb, false);
    defer db.deinit();

    try testing.expectEqual(before, wk.count());
    for ([_]*const Lin{ &dk.blocks[0].wqkv, &dk.blocks[1].w2, &dk.a_w1, &dk.patch }) |l| {
        try testing.expect(l.q == null);
        try testing.expectEqual(mlx.mlx_dtype.bfloat16, mlx.mlx_array_dtype(l.w));
    }

    var px: [6 * 8 * 48]f32 = undefined;
    var prng = std.Random.DefaultPrng.init(7);
    for (&px) |*x| x.* = prng.random().float(f32) * 2 - 1;
    const patches = mlx.mlx_array_new_data(&px, &[_]c_int{ 6 * 8, 48 }, 2, .float32);
    defer _ = mlx.mlx_array_free(patches);
    const got = try dk.forward(patches, 6, 8);
    defer _ = mlx.mlx_array_free(got);
    const want = try db.forward(patches, 6, 8);
    defer _ = mlx.mlx_array_free(want);
    const g = try common.gap(got, want, dk.s);
    try testing.expectEqual(@as(f64, 0), g.max_abs);
}

/// Every linear's inner width is one group.
const engine_vision: cfg_mod.Vision = .{ .layers = 2, .hidden = 128, .heads = 2, .inter = 128, .patch = 4, .rope_theta = 10000, .downsample = 1, .max_tokens = 4096, .min_pixels = 256, .max_wh_ratio = 0 };

test "dsv41 vision: the tower on the engine's stream asks no MLX op, lends nothing and makes no pipeline after the warm" {
    try mlx.requireGpu();
    // A failed engine warm leaves its raise latched; taking it keeps it from failing a later test that reads the latch.
    const had_error = mlx.errorPending();
    errdefer mlx.dropLatchedErrorUnless(had_error);
    var we = try towerOf(engine_vision, tiny_dim);
    defer we.deinit();
    var on_engine = try Dsv41Vision.init(testing.allocator, configOf(engine_vision, tiny_dim), &we);
    defer on_engine.deinit();
    defer mlx.engine.seal(false);
    // A pass leaves its pool budget in place, as a forward does; a later test sees no limit.
    defer mlx.engine.budget(1 << 62) catch {};

    // 36 x 44: chunks of 512 and a last of 48; 1 x 1544: a last chunk of 8 rows, the vector kernels.
    for ([_][2]u32{ .{ 36, 44 }, .{ 1, 1544 } }) |grid| {
        const n: usize = @as(usize, grid[0]) * grid[1];
        const px = try testing.allocator.alloc(f32, n * 48);
        defer testing.allocator.free(px);
        var prng = std.Random.DefaultPrng.init(n);
        for (px) |*x| x.* = prng.random().float(f32) * 2 - 1;
        const patches = mlx.mlx_array_new_data(px.ptr, &[_]c_int{ ci(n), 48 }, 2, .float32);
        defer _ = mlx.mlx_array_free(patches);

        const made_before = mlx.engine.pipelinesMade().count;
        const got = try on_engine.forward(patches, grid[0], grid[1]);
        defer _ = mlx.mlx_array_free(got);
        try testing.expectEqual(made_before, mlx.engine.pipelinesMade().count);

        try testing.expect(mlx.engine.isOurs(got));
        try testing.expectEqual(@as(c_int, @intCast(spanRows(grid[0], grid[1], engine_vision.downsample))), mlx.getShape(got)[1]);
        try mlx.check(mlx.mlx_array_eval(got));
    }
}

/// `towerOf` with every weight the engine's own tensor, as a Cooler load holds them.
fn ownTowerOf(v: cfg_mod.Vision, dim: u32) !model_weights.Weights {
    var w = try towerOf(v, dim);
    errdefer w.deinit();
    var it = w.map.valueIterator();
    while (it.next()) |a| {
        const shape = mlx.getShape(a.*);
        const ours = mlx.engine.mlx_array_new_data(mlx.mlx_array_data_uint8(a.*).?, shape.ptr, @intCast(shape.len), mlx.mlx_array_dtype(a.*));
        if (ours.ctx == null) return error.OutOfMemory;
        _ = mlx.mlx_array_free(a.*);
        a.* = ours;
    }
    return w;
}

/// Whether one of the warm's runs takes the attention pipeline a query chunk of `rows` over `keys` takes on `g`.
fn warmTakes(g: matmul.Gpu, rows: usize, keys: usize) bool {
    const want = attention_plan.planOf(g, .bfloat16, rows, keys, 1, 64);
    for (Dsv41Vision.warm_patches) |w| {
        var lo: usize = 0;
        while (lo < w) : (lo += QUERY_CHUNK) {
            if (std.meta.eql(want, attention_plan.planOf(g, .bfloat16, @min(w - lo, QUERY_CHUNK), w, 1, 64))) return true;
        }
    }
    return false;
}

test "dsv41 vision: the warm reaches every attention pipeline an admissible image's chunks take, on every GPU class and both tile arms" {
    const r = reachOf(Processor.of(try releaseVision()), 1.06).?;
    for (std.enums.values(@FieldType(matmul.Gpu, "class"))) |class| for ([_]bool{ true, false }) |nax| {
        const g: matmul.Gpu = .{ .class = class, .gen = 17, .nax = nax, .tf32 = true };
        var n: usize = @intCast(r.min_patches);
        while (n <= r.max_patches) : (n += 1) {
            const last = n % QUERY_CHUNK;
            const whole = n >= QUERY_CHUNK and warmTakes(g, QUERY_CHUNK, n);
            if (!(n < QUERY_CHUNK or whole) or !(last == 0 or warmTakes(g, last, n))) {
                std.debug.print("{s} nax {}: {d} patches, a last chunk of {d} rows, takes a pipeline the warm does not\n", .{ @tagName(class), nax, n, last });
                return error.TestUnexpectedResult;
            }
        }
    };
}

test "dsv41 vision: a Cooler encode of large images and a small last one joins their spans under the encode's bill" {
    try mlx.requireGpu();
    const had_error = mlx.errorPending();
    errdefer mlx.dropLatchedErrorUnless(had_error);
    // A wide trunk gives large spans from a cheap tower: eight of them outgrow a small image's pass cap.
    const v: cfg_mod.Vision = .{ .layers = 2, .hidden = 128, .heads = 2, .inter = 128, .patch = 4, .rope_theta = 10000, .downsample = 3, .max_tokens = 4096, .min_pixels = 144, .max_wh_ratio = 0 };
    const dim: u32 = 4096;
    var w = try towerOf(v, dim);
    defer w.deinit();
    var config = configOf(v, dim);
    config.model_type = "deepseek_v41";
    // Skip warmEngine (not this test's subject).
    var t = try Dsv41Vision.initWith(testing.allocator, config, &w, true);
    defer t.deinit();
    defer mlx.engine.budget(1 << 62) catch {};
    // The request's end closes the pass the join left open, as `endRequest` does.
    defer mlx.engine.close();
    const ram_cap = types.upper.poolRamCapPtr().*;
    types.upper.poolRamCapPtr().* = 8 << 30;
    defer types.upper.poolRamCapPtr().* = ram_cap;

    const large = [2]u32{ 126, 126 };
    const grids = [_][2]u32{ large, large, large, large, large, large, large, large, .{ 48, 48 } };
    // The bill `request_media.visionEncodeBill` gives these images: the worst pass, the inputs and three outputs.
    var rows: u64 = 0;
    var inputs: u64 = 0;
    for (grids) |g| {
        rows += spanRows(g[0], g[1], v.downsample);
        inputs += @as(u64, g[0]) * g[1] * 48 * 4;
    }
    const bill = scratchOf(v, dim, large[0] * large[1]) + inputs + 3 * rows * dim * 2;
    types.upper.enterVision(bill, &config);
    defer types.upper.leaveVision(&config);

    var spans: std.ArrayList(A) = .empty;
    defer {
        for (spans.items) |a| _ = mlx.mlx_array_free(a);
        spans.deinit(testing.allocator);
    }
    for (grids) |g| {
        const n: usize = @as(usize, g[0]) * g[1];
        const px = try testing.allocator.alloc(f32, n * 48);
        defer testing.allocator.free(px);
        @memset(px, 0.25);
        // The queue makes each image's patches on the engine between the tower's passes.
        const patches = blk: {
            const host = mlx.engine.enter(mlx.engine.stream());
            defer host.end();
            break :blk mlx.mlx_array_new_data(px.ptr, &[_]c_int{ ci(n), 48 }, 2, .float32);
        };
        defer _ = mlx.mlx_array_free(patches);
        try spans.append(testing.allocator, try t.forward(patches, g[0], g[1]));
    }
    // The queue's join (`vision_queue.runVisionEncode`).
    const host = mlx.engine.enter(mlx.engine.stream());
    defer host.end();
    const vec = mlx.mlx_vector_array_new_data(spans.items.ptr, spans.items.len);
    defer _ = mlx.mlx_vector_array_free(vec);
    var joined = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(joined);
    try mlx.check(mlx.mlx_concatenate_axis(&joined, vec, 1, mlx.engine.stream()));
    try testing.expectEqual(@as(c_int, @intCast(rows)), mlx.getShape(joined)[1]);
}

test "dsv41 vision: an image under every generation's vector limit runs its linears on the engine's vector kernels with no op on MLX" {
    try mlx.requireGpu();
    var we = try towerOf(engine_vision, tiny_dim);
    defer we.deinit();
    var on_engine = try Dsv41Vision.initWith(testing.allocator, configOf(engine_vision, tiny_dim), &we, true);
    defer on_engine.deinit();
    defer mlx.engine.budget(1 << 62) catch {};
    // Four patches: under the vector limit of every generation (6 rows at the least).
    var px: [2 * 2 * 48]f32 = undefined;
    for (&px, 0..) |*x, i| x.* = @as(f32, @floatFromInt(i % 17)) / 8 - 1;
    const patches = mlx.mlx_array_new_data(&px, &[_]c_int{ 4, 48 }, 2, .float32);
    defer _ = mlx.mlx_array_free(patches);
    const got = try on_engine.forward(patches, 2, 2);
    defer _ = mlx.mlx_array_free(got);
    try testing.expect(mlx.engine.isOurs(got));
    try mlx.check(mlx.mlx_array_eval(got));
}

// Rows the tower can see, for any image the release processor admits (`reachOf`; `planGrid` over every width under 128 px
// and a geometric grid of sizes up to 16,384 px, and exhaustively over widths 1 to 79 and heights 1 to 200,000 below):
//   - ViT patches, the rows of every ViT linear and the keys of every attention call: 1,084 at the fewest (a 79 x 14,281
//     image, cut by the token cap to a 28 x 7,588 canvas; the 546 px square a tiny image scales up to has 1,521) to
//     9,198 (`maxPatches`, 1,022 aligner cells of nine);
//   - aligner cells, the rows of the aligner's two linears: 164 at the fewest (a 3 x 481 image) to 1,022;
//   - an attention call's query chunk: 512 rows, and a last chunk of 1 to 512, against those keys.
// Every plan MLX picks for the tower's quantized linears at those rows is the engine's (`tensor/quantized.zig`);
// `engineGap` checks the attention at the load, and a pack whose vision config could reach a gap keeps its tower on
// MLX, said in a log line.

fn releaseVision() !cfg_mod.Vision {
    return (try cfg_mod.parseText(cfg_mod.release_config)).vision.?;
}

test "dsv41 vision: every image the release processor admits gives the tower rows the engine covers" {
    try mlx.requireGpu();
    const v = try releaseVision();
    const fine = reachOf(Processor.of(v), 1.013).?;
    try testing.expect(fine.min_patches >= 1084 and fine.min_patches < 1100);
    try testing.expect(fine.max_patches <= v.maxPatches() and fine.max_patches > 9000);
    try testing.expect(fine.min_cells >= 164 and fine.min_cells < 170);
    try testing.expect(fine.max_cells <= 1022 and fine.max_cells > 1000);
    try testing.expect(engineGap(v) == null);

    // A processor with no pixel floor admits a one-patch image, which no chunk of keys covers; with a floor of about
    // forty patches the linears take MLX's vector kernels, which the engine has too.
    var floorless = v;
    floorless.min_pixels = 0;
    try testing.expectEqualStrings("fewer keys than a vector attention chunk", engineGap(floorless).?.what);
    floorless.min_pixels = 196 * 40;
    try testing.expect(engineGap(floorless) == null);
    var wide_head = v;
    wide_head.hidden = 2048;
    try testing.expectEqualStrings("attention head dimension other than 64", engineGap(wide_head).?.what);
}

test "dsv41 vision: a Cooler load refuses a tower the engine does not port by name" {
    try mlx.requireGpu();
    // No pixel floor: a one-patch image is admissible, and no chunk of keys covers it.
    var floorless = engine_vision;
    floorless.min_pixels = 0;
    var w = try towerOf(floorless, tiny_dim);
    defer w.deinit();
    try testing.expect(engineGap(floorless) != null);
    const cooler = configOf(floorless, tiny_dim);
    try expectError(error.VisionTowerNotPorted, Dsv41Vision.init(testing.allocator, cooler, &w));
}

test "dsv41 vision: the fewest patches and aligner cells any image gives the release tower, over every thin size" {
    const p = Processor.of(try releaseVision());
    var least: ?Reach = null;
    for (1..80) |w| {
        for (1..200_001) |h| grow(&least, p, @intCast(w), @intCast(h));
    }
    try testing.expectEqual(@as(u64, 1084), least.?.min_patches);
    try testing.expectEqual(@as(u64, 164), least.?.min_cells);
}

test "dsv41 vision: at the release's geometry the engine's tower loads and encodes the smallest, a thin and a large image with nothing asked of MLX and no pipeline made" {
    try mlx.requireGpu();
    const had_error = mlx.errorPending();
    errdefer mlx.dropLatchedErrorUnless(had_error);
    cooler_pipelines.forget();
    var v = try releaseVision();
    v.layers = 2;
    var we = try ownTowerOf(v, 5120);
    defer we.deinit();
    defer mlx.engine.budget(1 << 62) catch {};
    // A load that follows a forward meets that forward's cap: here a sixth of the aligner's first codes.
    try mlx.engine.budget(8 << 20);
    const cooler = configOf(v, 5120);
    // The model's load has sealed the engine by the time the tower loads.
    mlx.engine.seal(true);
    defer mlx.engine.seal(false);
    const late = mlx.engine.latePipelines();
    var on_engine = try Dsv41Vision.init(testing.allocator, cooler, &we);
    defer on_engine.deinit();
    try testing.expectEqual(late, mlx.engine.latePipelines());
    try testing.expect(mlx.engine.isOurs(on_engine.blocks[0].wqkv.q.?.w));

    // 1 x 1 scales up to the 546 px square (1,521 patches); 5000 x 50 is the thin canvas; 2000 x 1500 a large one;
    // 561 x 2790 gives 8,200 patches, a last query chunk of 8 rows over more than 8,192 keys.
    const sizes = [_][2]u32{ .{ 1, 1 }, .{ 5000, 50 }, .{ 2000, 1500 }, .{ 561, 2790 } };
    const PreCtx = struct {
        size: [2]u32,
        proc: Processor,
        px: ?@typeInfo(@typeInfo(@TypeOf(preprocess)).@"fn".return_type.?).error_union.payload = null,
        err: ?anyerror = null,
    };
    var pre_ctxs: [sizes.len]PreCtx = undefined;
    var pre_init: usize = 0;
    defer for (pre_ctxs[0..pre_init]) |c| if (c.px) |px| testing.allocator.free(px.bytes);
    const PreWorker = struct {
        fn run(self: *PreCtx) void {
            const rgb = testing.allocator.alloc(u8, @as(usize, self.size[0]) * self.size[1] * 3) catch |e| {
                self.err = e;
                return;
            };
            defer testing.allocator.free(rgb);
            var w_prng = std.Random.DefaultPrng.init(self.size[0]);
            w_prng.random().bytes(rgb);
            self.px = preprocess(testing.allocator, rgb, self.size[1], self.size[0], self.proc) catch |e| {
                self.err = e;
                return;
            };
        }
    };
    var pre_threads: [sizes.len]std.Thread = undefined;
    var pre_spawned: usize = 0;
    for (sizes, 0..) |size, i| {
        pre_ctxs[i] = .{ .size = size, .proc = Processor.of(v) };
        pre_init = i + 1;
        if (i + 1 == sizes.len) {
            PreWorker.run(&pre_ctxs[i]);
            break;
        }
        pre_threads[pre_spawned] = std.Thread.spawn(.{}, PreWorker.run, .{&pre_ctxs[i]}) catch {
            PreWorker.run(&pre_ctxs[i]);
            continue;
        };
        pre_spawned += 1;
    }
    for (pre_threads[0..pre_spawned]) |t| t.join();
    for (pre_ctxs) |c| if (c.err) |e| return e;
    for (pre_ctxs) |c| {
        const px = c.px.?;
        const n: usize = @as(usize, px.grid_h) * px.grid_w;
        const patches = mlx.mlx_array_new_data(px.bytes.ptr, &[_]c_int{ ci(n), 588 }, 2, .float32);
        defer _ = mlx.mlx_array_free(patches);

        const made_before = mlx.engine.pipelinesMade().count;
        const got = try on_engine.forward(patches, px.grid_h, px.grid_w);
        defer _ = mlx.mlx_array_free(got);
        // The warm covers the pipelines an image of any size reaches.
        try testing.expectEqual(@as(c_int, @intCast(spanRows(px.grid_h, px.grid_w, v.downsample))), mlx.getShape(got)[1]);
        try mlx.check(mlx.mlx_array_eval(got));
        try testing.expectEqual(made_before, mlx.engine.pipelinesMade().count);
    }
}

test "dsv41 vision: the tower's pipelines ride the manifest: a first load warms and stores them, a same-key load warms nothing" {
    try mlx.requireGpu();
    // A failed engine warm leaves its raise latched; taking it keeps it from failing a later test that reads the latch.
    const had_error = mlx.errorPending();
    errdefer mlx.dropLatchedErrorUnless(had_error);
    defer mlx.engine.seal(false);
    defer cooler_pipelines.forget();
    defer cooler_pipelines.clearWarmedVisionKeysForTest();
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    const io = std.Io.Threaded.global_single_threaded.io();
    const key: manifest.Key = .{ .scope = "70e570e570e570e5".*, .build = "b2b2b2b2b2b2b2b2".* };
    var w1 = try towerOf(engine_vision, tiny_dim);
    defer w1.deinit();
    var w2 = try towerOf(engine_vision, tiny_dim);
    defer w2.deinit();
    const pipelines_registry = mlx.engine.pipeline_registry;

    // First load: no manifest, the load stores its own after its warm, then the tower warms and the manifest is
    // written again with the warm's marker.
    cooler_pipelines.clearWarmedVisionKeysForTest();
    pipelines_registry.resetForTest();
    var first = cooler_pipelines.begin(testing.allocator, io, tmp.dir, "", key, 0);
    defer first.deinit();
    try testing.expectEqual(cooler_pipelines.Case.none, first.case);
    _ = first.settle();
    first.store();
    const warms = Dsv41Vision.warms;
    var one = try Dsv41Vision.init(testing.allocator, configOf(engine_vision, tiny_dim), &w1);
    defer one.deinit();
    defer mlx.engine.budget(1 << 62) catch {};
    try testing.expectEqual(warms + 1, Dsv41Vision.warms);
    var stored = try manifest.lookup(testing.allocator, io, tmp.dir, key);
    defer stored.deinit();
    try testing.expect(stored == .same);
    var markers: usize = 0;
    for (stored.same.recipes) |r| markers += @intFromBool(r.kind == .marker and std.mem.startsWith(u8, r.key, "q8/"));
    try testing.expectEqual(@as(usize, 1), markers);

    // Same-key load, as a new process: the manifest's recipes make, the marker is trusted, and the tower runs no warm.
    cooler_pipelines.clearWarmedVisionKeysForTest();
    pipelines_registry.resetForTest();
    var second = cooler_pipelines.begin(testing.allocator, io, tmp.dir, "", key, 0);
    defer second.deinit();
    try testing.expectEqual(cooler_pipelines.Case.same, second.case);
    try testing.expect(second.settle());
    const late = mlx.engine.latePipelines();
    const made = mlx.engine.pipelinesMade().count;
    var two = try Dsv41Vision.init(testing.allocator, configOf(engine_vision, tiny_dim), &w2);
    defer two.deinit();
    try testing.expectEqual(warms + 1, Dsv41Vision.warms);
    try testing.expectEqual(late, mlx.engine.latePipelines());
    try testing.expectEqual(made, mlx.engine.pipelinesMade().count);

    // A manifest whose recipes did not all make is not trusted: its marker is dropped and the tower warms.
    pipelines_registry.resetForTest();
    pipelines_registry.putMarker(.{ .kind = .marker, .function = "vision tower", .key = "q8/stale" }) catch unreachable;
    pipelines_registry.settleMarkers(false);
    try testing.expect(!pipelines_registry.takeMarker("q8/stale"));
}

test "dsv41 vision: a stock kernel with an int function constant is made from its recipe, and a launch finds it" {
    try mlx.requireGpu();
    const stock = mlx.engine.stock_kernels;
    const cache = mlx.engine.pipeline_cache;
    const name = "sdpa_vector_2pass_1_float16_t_64_64";
    const flags = [_]metal.Flag{ .{ .index = 20, .value = false }, .{ .index = 21, .value = false }, .{ .index = 22, .value = false }, .{ .index = 23, .value = false }, .{ .index = 24, .value = false }, .{ .index = 25, .value = false } };
    const ints = [_]metal.IntConstant{.{ .index = 26, .value = 160 }};
    _ = try stock.kernelConstants(name, "int_recipe_probe_made", &flags, &ints);
    var recipe: ?manifest.Recipe = null;
    for (mlx.engine.pipeline_registry.recipes()) |r| {
        if (std.mem.eql(u8, r.key, "int_recipe_probe_made")) recipe = r;
    }
    var made = recipe orelse return error.RecipeNotRecorded;
    try testing.expectEqual(@as(i32, 160), made.ints[0].value);
    // Another process names the same pipeline by another key; the file carries the constants.
    made.key = "int_recipe_probe_waiting";
    const bytes = try manifest.encode(testing.allocator, "k", &.{made});
    defer testing.allocator.free(bytes);
    var loaded = try manifest.decode(testing.allocator, bytes);
    defer loaded.deinit();
    const report = cache.finish(try cache.start(loaded.recipes, 1));
    try testing.expectEqual(@as(usize, 1), report.made);
    const before = mlx.engine.pipelinesMade().count;
    const preloaded = mlx.engine.preloadedPipelines();
    _ = try stock.kernelConstants(name, "int_recipe_probe_waiting", &flags, &ints);
    try testing.expectEqual(before, mlx.engine.pipelinesMade().count);
    try testing.expectEqual(preloaded + 1, mlx.engine.preloadedPipelines());
}

// ── The requantized tower against the bf16 tower on a real image (the pack's tower, SUSHI_MODELS_DIR) ──

test "dsv41 vision: the requantized tower stays within bf16's drift of the bf16 tower on house.jpeg at 642 tokens" {
    try mlx.requireGpu();
    const a = testing.allocator;
    var tower_buf: [std.fs.max_path_bytes]u8 = undefined;
    const tower_path = try fixtureFile(&tower_buf, "tower.safetensors");
    const house = try common.loadHouse(a, testing.io);
    defer a.free(house.rgb);
    const src_w = house.w;
    const src_h = house.h;
    const rgb = house.rgb;

    // The picture letterboxed on a 1302 x 812 canvas: a 58 x 93 ViT grid and 20 x 31 aligner cells, 642 span tokens.
    const cw: u32 = 1302;
    const chh: u32 = 812;
    const box = letterbox(src_w, src_h, cw, chh);
    const fitted = try common.resizeRgbU8(a, rgb, src_h, src_w, box.rh, box.rw, .bicubic);
    defer a.free(fitted);
    const canvas = try a.alloc(u8, @as(usize, cw) * chh * 3);
    defer a.free(canvas);
    @memset(canvas, 127);
    for (0..box.rh) |y| @memcpy(canvas[((y + box.y) * cw + box.x) * 3 ..][0 .. @as(usize, box.rw) * 3], fitted[y * box.rw * 3 ..][0 .. @as(usize, box.rw) * 3]);
    const rc = try releaseConfig();
    const px = try preprocess(a, canvas, chh, cw, Processor.of(cfg_mod.ofPtr(&rc).?.vision.?));
    defer a.free(px.bytes);
    try testing.expectEqual(@as(u32, 58), px.grid_h);
    try testing.expectEqual(@as(u32, 93), px.grid_w);
    const patches = mlx.mlx_array_new_data(px.bytes.ptr, &[_]c_int{ ci(px.grid_h * px.grid_w), 588 }, 2, .float32);
    defer _ = mlx.mlx_array_free(patches);

    var wb = try loadFile(tower_path.ptr);
    defer wb.deinit();
    var wq = try loadFile(tower_path.ptr);
    defer wq.deinit();
    var active: [2]usize = undefined;
    _ = mlx.mlx_get_active_memory(&active[0]);
    var load = io_util.Stopwatch.init(testing.io);
    var dq = try Dsv41Vision.init(a, try releaseConfig(), &wq);
    const load_ms = @as(f64, @floatFromInt(load.read())) / 1e6;
    defer dq.deinit();
    _ = mlx.mlx_get_active_memory(&active[1]);
    var db = try Dsv41Vision.initWith(a, try releaseConfig(), &wb, false);
    defer db.deinit();

    const stages = [_]struct { name: []const u8, blocks: usize }{ .{ .name = "after 16 blocks", .blocks = 16 }, .{ .name = "after 31 blocks", .blocks = 31 } };
    const report = std.c.getenv("SUSHI_VISION_Q8_REPORT") != null;
    const span_q = try dq.forward(patches, px.grid_h, px.grid_w);
    defer _ = mlx.mlx_array_free(span_q);
    const span_b = try db.forward(patches, px.grid_h, px.grid_w);
    defer _ = mlx.mlx_array_free(span_b);
    const gs = try common.gap(span_q, span_b, dq.s);
    if (report) {
        var worst_cos: f64 = 1;
        for (stages) |st| {
            const got = try dq.towerAfter(patches, px.grid_h, px.grid_w, st.blocks);
            defer _ = mlx.mlx_array_free(got);
            const want = try db.towerAfter(patches, px.grid_h, px.grid_w, st.blocks);
            defer _ = mlx.mlx_array_free(want);
            const g = try common.gap(got, want, dq.s);
            worst_cos = @min(worst_cos, g.cos);
            std.debug.print("[vision-q8] {s}: cos {d:.6} max|d| {d:.4} rel-rms {d:.5}\n", .{ st.name, g.cos, g.max_abs, g.rel_rms });
        }
        const tower_q = try dq.towerHidden(patches, px.grid_h, px.grid_w);
        defer _ = mlx.mlx_array_free(tower_q);
        const tower_b = try db.towerHidden(patches, px.grid_h, px.grid_w);
        defer _ = mlx.mlx_array_free(tower_b);
        const gt = try common.gap(tower_q, tower_b, dq.s);
        std.debug.print("[vision-q8] final norm: cos {d:.6} max|d| {d:.4} rel-rms {d:.5}\n", .{ gt.cos, gt.max_abs, gt.rel_rms });
        std.debug.print("[vision-q8] span (aligner out): cos {d:.6} max|d| {d:.4} rel-rms {d:.5}\n", .{ gs.cos, gs.max_abs, gs.rel_rms });
        std.debug.print("[vision-q8] init {d:.0} ms; active {d:.3} GB -> {d:.3} GB\n", .{ load_ms, @as(f64, @floatFromInt(active[0])) / 1e9, @as(f64, @floatFromInt(active[1])) / 1e9 });
        var probe: [2]usize = undefined;
        _ = mlx.mlx_get_active_memory(&probe[0]);
        var one = try common.quantizeDense(wb.get("aligner.w1.weight").?, common.QUANT_BITS, QUANT_GROUP, dq.s);
        for ([_]A{ one.w, one.scales, one.biases }) |x| try mlx.check(mlx.mlx_array_eval(x));
        _ = mlx.mlx_get_active_memory(&probe[1]);
        one.deinit();
        std.debug.print("[vision-q8] aligner.w1 quantized: active +{d} B, billed {d} B\n", .{ probe[1] - probe[0], quantizedBytes(5120, 9216) });
        for ([_]*Dsv41Vision{ &db, &dq }, [_][]const u8{ "bf16", "q8" }) |d, name| {
            mlx.engine.resetPoolPeak(.phase);
            const o = try d.forward(patches, px.grid_h, px.grid_w);
            _ = mlx.mlx_array_free(o);
            std.debug.print("[vision-q8] {s} encode transient peak {d:.3} GiB\n", .{ name, @as(f64, @floatFromInt(mlx.engine.poolPeak(.phase))) / (1 << 30) });
        }
        try testing.expect(worst_cos > 0.998);
        try testing.expect(gt.cos > 0.998);
    }
    try testing.expect(gs.cos > 0.998);
}

test "dsv41 vision: letterbox clamps extreme aspect ratios to >= 1 px and preprocess rejects short buffers" {
    const p = Processor.of(try releaseVision());
    // Tall thin image admitted by release planGrid: 1 x 100_000 -> 42 x 21462 canvas (rw would round to 0 without clamp).
    const tall_plan = planGrid(1, 100_000, p) orelse return error.TestUnexpectedResult;
    const tall_box = letterbox(1, 100_000, tall_plan.w, tall_plan.h);
    try testing.expect(tall_box.rw >= 1 and tall_box.rw <= tall_plan.w);
    try testing.expect(tall_box.rh >= 1 and tall_box.rh <= tall_plan.h);
    const tall_rgb = try testing.allocator.alloc(u8, 100_000 * 3);
    defer testing.allocator.free(tall_rgb);
    @memset(tall_rgb, 64);
    const tall_px = try preprocess(testing.allocator, tall_rgb, 100_000, 1, p);
    defer testing.allocator.free(tall_px.bytes);
    try testing.expectEqual(tall_plan.vit_h, tall_px.grid_h);
    try testing.expectEqual(tall_plan.vit_w, tall_px.grid_w);

    // Wide thin image with max_wh_ratio = 0: rh would round to 0 without clamp.
    var no_cap = p;
    no_cap.max_wh_ratio = 0;
    const wide_plan = planGrid(100_000, 1, no_cap) orelse return error.TestUnexpectedResult;
    const wide_box = letterbox(100_000, 1, wide_plan.w, wide_plan.h);
    try testing.expect(wide_box.rw >= 1 and wide_box.rw <= wide_plan.w);
    try testing.expect(wide_box.rh >= 1 and wide_box.rh <= wide_plan.h);

    // Exact canvas size with truncated RGB buffer must return an error, never panic on OOB indexing.
    const small: Processor = .{ .patch = 14, .downsample = 3, .max_tokens = 16, .min_pixels = 0, .max_wh_ratio = 0 };
    try expectError(error.InvalidImageBuffer, preprocess(testing.allocator, &.{ 1, 2, 3 }, 42, 42, small));
}

test "dsv41 vision: llmCells and planGrid avoid u32 overflow and preprocess works with 1-byte-aligned allocators" {
    try testing.expectEqual(@as(u32, 0), llmCells(10, 0));
    try testing.expectEqual(@as(u32, 1_431_655_765), llmCells(std.math.maxInt(u32), 3));

    // Extreme dimensions with huge max_tokens exceed u32 canvas height/width -> must return null, never @intCast panic.
    const huge: Processor = .{ .patch = 14, .downsample = 3, .max_tokens = std.math.maxInt(u32), .min_pixels = 0, .max_wh_ratio = 0 };
    try testing.expectEqual(@as(?Plan, null), planGrid(std.math.maxInt(u32), 14, huge));

    // Unaligned u8 allocator: offset FixedBufferAllocator by 1 byte so bytes.ptr is 1-byte aligned.
    var raw_buf: [65536]u8 = undefined;
    var fba = std.heap.FixedBufferAllocator.init(raw_buf[1..]);
    const small: Processor = .{ .patch = 2, .downsample = 1, .max_tokens = 16, .min_pixels = 0, .max_wh_ratio = 0 };
    const rgb: [2 * 2 * 3]u8 = @splat(127);
    const px = try preprocess(fba.allocator(), &rgb, 2, 2, small);
    try testing.expectEqual(@as(usize, 1 * 3 * 2 * 2 * 4), px.bytes.len);
    const first_f32: f32 = @bitCast(px.bytes[0..4].*);
    try testing.expectApproxEqAbs(normalizePixel(127), first_f32, 1e-6);
}

test "dsv41 vision: fillRopeTablesHost matches scalar bit-for-bit across empty, sub-vector, exact, and odd-tail axes" {
    const scalar = struct {
        fn run(a: std.mem.Allocator, half: usize, theta: f64, gh: u32, gw: u32, cos: []f32, sin: []f32) !void {
            const axis = half / 2;
            const inv = try a.alloc(f32, axis);
            defer a.free(inv);
            for (0..axis) |i| {
                const e = @as(f64, @floatFromInt(2 * i)) / @as(f64, @floatFromInt(half));
                inv[i] = @floatCast(1.0 / std.math.pow(f64, theta, e));
            }
            for (0..gh) |r| for (0..gw) |col| {
                const row = r * gw + col;
                for (0..axis) |i| {
                    const hr = @as(f32, @floatFromInt(r)) * inv[i];
                    const wc = @as(f32, @floatFromInt(col)) * inv[i];
                    cos[row * half + i] = @cos(hr);
                    sin[row * half + i] = @sin(hr);
                    cos[row * half + axis + i] = @cos(wc);
                    sin[row * half + axis + i] = @sin(wc);
                }
            };
        }
    }.run;

    const Case = struct { half: usize, gh: u32, gw: u32 };
    const cases = [_]Case{
        .{ .half = 32, .gh = 0, .gw = 4 },
        .{ .half = 6, .gh = 3, .gw = 5 }, // axis = 3 (sub-vector)
        .{ .half = 16, .gh = 5, .gw = 7 }, // axis = 8 (exact)
        .{ .half = 22, .gh = 7, .gw = 9 }, // axis = 11 (8 + 3 tail)
        .{ .half = 32, .gh = 11, .gw = 13 }, // axis = 16 (production)
    };
    for (cases) |c| {
        const n = @as(usize, c.gh) * c.gw * c.half;
        const want_c = try testing.allocator.alloc(f32, n);
        defer testing.allocator.free(want_c);
        const want_s = try testing.allocator.alloc(f32, n);
        defer testing.allocator.free(want_s);
        const got_c = try testing.allocator.alloc(f32, n);
        defer testing.allocator.free(got_c);
        const got_s = try testing.allocator.alloc(f32, n);
        defer testing.allocator.free(got_s);
        try scalar(testing.allocator, c.half, 10000.0, c.gh, c.gw, want_c, want_s);
        try Dsv41Vision.fillRopeTablesHost(testing.allocator, c.half, 10000.0, c.gh, c.gw, got_c, got_s);
        try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(want_c), std.mem.sliceAsBytes(got_c));
        try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(want_s), std.mem.sliceAsBytes(got_s));
    }
}

test "dsv41 vision: dynamic attach/encode/detach 3x loop (affine-8 & bf16) is zero-leak, bit-exact with resident, and compiles 0 late PSOs" {
    try mlx.requireGpu();
    const had_error = mlx.errorPending();
    errdefer mlx.dropLatchedErrorUnless(had_error);
    defer mlx.engine.seal(false);
    defer mlx.engine.budget(1 << 62) catch {};

    const a = testing.allocator;
    const io = testing.io;
    const prev_bf16 = common.shared().vision_bf16;
    defer common.shared().vision_bf16 = prev_bf16;

    // Write a compact safetensors shard matching `engine_vision` + `tiny_dim` (plus trunk `bias_vl` to verify split).
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const v = engine_vision;
    const d: u64 = v.hidden;
    const inter: u64 = v.inter;
    const feat: u64 = 3 * @as(u64, v.patch) * v.patch;
    const fold: u64 = d * v.downsample * v.downsample;
    const out_d: u64 = tiny_dim;

    var name_arena = std.heap.ArenaAllocator.init(a);
    defer name_arena.deinit();
    const na = name_arena.allocator();
    const TSpec = struct { name: []const u8, shape: []const u64 };
    var specs: std.ArrayList(TSpec) = .empty;
    defer specs.deinit(a);
    try specs.appendSlice(a, &.{
        .{ .name = "vision.patch_embed.proj.weight", .shape = &.{ d, feat } },
        .{ .name = "vision.patch_embed.proj.bias", .shape = &.{d} },
    });
    for (0..v.layers) |i| {
        try specs.appendSlice(a, &.{
            .{ .name = try std.fmt.allocPrint(na, "vision.blocks.{d}.norm1.weight", .{i}), .shape = &.{d} },
            .{ .name = try std.fmt.allocPrint(na, "vision.blocks.{d}.norm2.weight", .{i}), .shape = &.{d} },
            .{ .name = try std.fmt.allocPrint(na, "vision.blocks.{d}.attn.wqkv.weight", .{i}), .shape = &.{ 3 * d, d } },
            .{ .name = try std.fmt.allocPrint(na, "vision.blocks.{d}.attn.wqkv.bias", .{i}), .shape = &.{3 * d} },
            .{ .name = try std.fmt.allocPrint(na, "vision.blocks.{d}.attn.wo.weight", .{i}), .shape = &.{ d, d } },
            .{ .name = try std.fmt.allocPrint(na, "vision.blocks.{d}.attn.wo.bias", .{i}), .shape = &.{d} },
            .{ .name = try std.fmt.allocPrint(na, "vision.blocks.{d}.mlp.w1.weight", .{i}), .shape = &.{ 2 * inter, d } },
            .{ .name = try std.fmt.allocPrint(na, "vision.blocks.{d}.mlp.w2.weight", .{i}), .shape = &.{ d, inter } },
        });
    }
    try specs.appendSlice(a, &.{
        .{ .name = "vision.norm.weight", .shape = &.{d} },
        .{ .name = "aligner.w1.weight", .shape = &.{ out_d, fold } },
        .{ .name = "aligner.w1.bias", .shape = &.{out_d} },
        .{ .name = "aligner.w2.weight", .shape = &.{ out_d, out_d } },
        .{ .name = "aligner.w2.bias", .shape = &.{out_d} },
        .{ .name = "image_start", .shape = &.{out_d} },
        .{ .name = "image_end", .shape = &.{out_d} },
        .{ .name = "image_newline", .shape = &.{out_d} },
        .{ .name = "layers.0.ffn.gate.bias_vl", .shape = &.{64} },
    });

    var hdr: std.ArrayList(u8) = .empty;
    defer hdr.deinit(a);
    var payload: std.ArrayList(u8) = .empty;
    defer payload.deinit(a);
    try hdr.append(a, '{');
    for (specs.items, 0..) |sp, idx| {
        if (idx > 0) try hdr.append(a, ',');
        var elems: usize = 1;
        for (sp.shape) |dim_v| elems *= @intCast(dim_v);
        const start = payload.items.len;
        const is_norm = std.mem.indexOf(u8, sp.name, "norm") != null;
        for (0..elems) |ei| {
            const f: f32 = if (is_norm) 1.0 else @as(f32, @floatFromInt(@as(i32, @intCast((ei + idx * 5) % 13)) - 6)) * 0.02;
            const b: u16 = @truncate(@as(u32, @bitCast(f)) >> 16);
            try payload.appendSlice(a, std.mem.asBytes(&b));
        }
        const end = payload.items.len;
        try hdr.appendSlice(a, try std.fmt.allocPrint(na, "\"{s}\":{{\"dtype\":\"BF16\",\"shape\":[", .{sp.name}));
        for (sp.shape, 0..) |dim_v, di| {
            if (di > 0) try hdr.append(a, ',');
            try hdr.appendSlice(a, try std.fmt.allocPrint(na, "{d}", .{dim_v}));
        }
        try hdr.appendSlice(a, try std.fmt.allocPrint(na, "],\"data_offsets\":[{d},{d}]}}", .{ start, end }));
    }
    try hdr.append(a, '}');
    const shard = try a.alloc(u8, 8 + hdr.items.len + payload.items.len);
    defer a.free(shard);
    std.mem.writeInt(u64, shard[0..8], hdr.items.len, .little);
    @memcpy(shard[8..][0..hdr.items.len], hdr.items);
    @memcpy(shard[8 + hdr.items.len ..], payload.items);
    try tmp.dir.writeFile(io, .{ .sub_path = "model-00001-of-00001.safetensors", .data = shard });

    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const model_dir = dir_buf[0..try tmp.dir.realPath(io, &dir_buf)];

    const cfg = configOf(v, tiny_dim);
    const grid_h: u32 = 3;
    const grid_w: u32 = 3;
    const n_patches: usize = @as(usize, grid_h) * grid_w;
    const patch_f32 = try a.alloc(f32, n_patches * @as(usize, @intCast(feat)));
    defer a.free(patch_f32);
    for (patch_f32, 0..) |*p, i| p.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 17)) - 8)) * 0.05;

    for ([_]bool{ false, true }) |vision_bf16| {
        common.shared().vision_bf16 = vision_bf16;
        cooler_pipelines.clearWarmedVisionKeysForTest();
        defer cooler_pipelines.clearWarmedVisionKeysForTest();

        // 1. Cold dry PSO warmup (includes dummy requantize when affine-8) before seal.
        mlx.engine.seal(false);
        {
            var dry = try Dsv41Vision.initDryForPlan(a, cfg);
            dry.deinit();
        }

        // 2. Resident reference encode (loaded from the same safetensors shard).
        const ref_bytes: []u8 = blk: {
            var shards = try source.VisionTowerShards.open(io, a, model_dir);
            defer shards.deinit();
            var res_w = try shards.loadBaseUnpinned(true);
            defer res_w.deinit();
            var res_tower = try Dsv41Vision.init(a, cfg, &res_w);
            defer res_tower.deinit();
            const scope = mlx.engine.enter(res_tower.stream());
            defer scope.end();
            const p_arr = try mlx.newData(patch_f32.ptr, &.{ @intCast(n_patches), @intCast(feat) }, .float32);
            defer _ = mlx.mlx_array_free(p_arr);
            const out = try res_tower.forward(p_arr, grid_h, grid_w);
            defer _ = mlx.mlx_array_free(out);
            try mlx.check(mlx.mlx_array_eval(out));
            const raw = mlx.mlx_array_data_uint8(out).?;
            break :blk try a.dupe(u8, raw[0 .. mlx.mlx_array_size(out) * mlx.mlx_array_itemsize(out)]);
        };
        defer a.free(ref_bytes);

        mlx.engine.close();
        metal.commitResident();
        mlx.engine.trim();

        mlx.engine.seal(true);
        defer mlx.engine.seal(false);

        const regions0 = model_weights.ownedRegionCount();
        const owned0 = model.shared().owned_bytes.load(.monotonic);
        const mapped0 = core.mappedTotal();
        const pool0 = core.poolTotal();
        const late0 = mlx.engine.latePipelines();

        // 3. 3x dynamic attach (with D97 pool closed `.refuse`!) -> encode -> bit-exact parity -> zero-leak detach -> 0 late PSOs!
        for (0..3) |_| {
            try core.closePool(.refuse);
            var attached = Dsv41Vision.attachDynamic(io, a, model_dir, cfg) catch |err| {
                core.closePool(.open) catch {};
                return err;
            };
            try core.closePool(.open);
            {
                const scope = mlx.engine.enter(attached.tower.stream());
                defer scope.end();
                const p_arr = try mlx.newData(patch_f32.ptr, &.{ @intCast(n_patches), @intCast(feat) }, .float32);
                defer _ = mlx.mlx_array_free(p_arr);
                const out = try attached.tower.forward(p_arr, grid_h, grid_w);
                defer _ = mlx.mlx_array_free(out);
                try mlx.check(mlx.mlx_array_eval(out));
                const raw = mlx.mlx_array_data_uint8(out).?;
                try testing.expectEqualSlices(u8, ref_bytes, raw[0 .. mlx.mlx_array_size(out) * mlx.mlx_array_itemsize(out)]);
            }
            mlx.engine.close();
            attached.tower.deinit();
            attached.owned_weights.deinit();
            metal.commitResident();
            mlx.engine.trim();

            try testing.expectEqual(regions0, model_weights.ownedRegionCount());
            try testing.expectEqual(owned0, model.shared().owned_bytes.load(.monotonic));
            try testing.expectEqual(mapped0, core.mappedTotal());
            try testing.expectEqual(pool0, core.poolTotal());
            try testing.expectEqual(late0, mlx.engine.latePipelines());
        }
    }
}
