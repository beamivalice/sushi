//! Image preprocessing shared by the vision towers: smart-resize geometry,
//! Pillow-compatible resampling and the Qwen2-VL patch layout.

const std = @import("std");
const mlx = @import("mlx.zig");
const dflash = @import("dflash.zig");

/// Qwen3VLImageProcessor fallbacks (processing_qwen3_vl.py:96-98). Checkpoint
/// processor metadata overrides these when present.
pub const FACTOR: u32 = 32; // patch_size(16) * merge_size(2)
pub const MIN_PIXELS: u32 = 56 * 56; // 3136
pub const MAX_PIXELS: u32 = 14 * 14 * 4 * 1280; // 1003520

pub const Resized = struct { h: u32, w: u32 };

/// Engine ceiling on the image area, whatever the checkpoint's processor
/// declares. Qwen3.8 packs ship `longest_edge: 16777216` (16.7 Mpx); the
/// reference survives that behind flash attention, while our ViT
/// MATERIALIZES the full bidirectional score matrix per layer — a 5100x3300
/// photo became 65k patches and an uncatchable Metal OOM (live, 26.8.9).
/// 1536x1536: ~9.2k patches, ~2.7 GB of bf16 scores per layer at 16 heads;
/// a 1920x1080 screenshot is barely touched (2.07 -> 2.36 Mpx cap).
pub const ENGINE_MAX_PIXELS: u32 = 1536 * 1536;

pub const PixelBounds = struct { min: u32, max: u32, clamped: bool };

/// The bounds the resize actually uses: the checkpoint's when sane, the
/// processor defaults otherwise, and never above ENGINE_MAX_PIXELS.
pub fn effectivePixelBounds(cfg_min: u32, cfg_max: u32) PixelBounds {
    const requested_min = if (cfg_min > 0) cfg_min else MIN_PIXELS;
    const min = @min(requested_min, ENGINE_MAX_PIXELS);
    const declared = if (cfg_max >= requested_min) cfg_max else @max(MAX_PIXELS, requested_min);
    const max = @max(min, @min(declared, ENGINE_MAX_PIXELS));
    return .{ .min = min, .max = max, .clamped = max < declared };
}

/// Python `round()` is round-half-to-EVEN (banker's rounding); Zig's
/// `std.math.round` is round-half-away-from-zero. `_smart_resize_image` uses the
/// Python builtin, so we must match it for byte-faithful grids. Inputs here are
/// always positive (image dimensions / factor).
pub fn roundHalfEven(x: f64) f64 {
    const fl = std.math.floor(x);
    const frac = x - fl;
    if (frac < 0.5) return fl;
    if (frac > 0.5) return fl + 1.0;
    // Exactly .5 → choose the even neighbour.
    return if (@mod(fl, 2.0) == 0.0) fl else fl + 1.0;
}

/// Faithful port of `_smart_resize_image` (processing_qwen3_vl.py:93-116): snap
/// each side to a multiple of `factor`, then rescale into [min_pixels, max_pixels]
/// preserving aspect ratio. Returns the resized (H, W) in pixels.
pub fn smartResizeImage(height: u32, width: u32, factor: u32, min_pixels: u32, max_pixels: u32) Resized {
    const fh: f64 = @floatFromInt(height);
    const fw: f64 = @floatFromInt(width);
    const ff: f64 = @floatFromInt(factor);
    const fmin: f64 = @floatFromInt(min_pixels);
    const fmax: f64 = @floatFromInt(max_pixels);

    var h_bar = roundHalfEven(fh / ff) * ff;
    var w_bar = roundHalfEven(fw / ff) * ff;
    if (h_bar * w_bar > fmax) {
        const beta = @sqrt((fh * fw) / fmax);
        h_bar = @max(ff, std.math.floor(fh / beta / ff) * ff);
        w_bar = @max(ff, std.math.floor(fw / beta / ff) * ff);
    } else if (h_bar * w_bar < fmin) {
        const beta = @sqrt(fmin / (fh * fw));
        h_bar = std.math.ceil(fh * beta / ff) * ff;
        w_bar = std.math.ceil(fw * beta / ff) * ff;
    }
    return .{ .h = @intFromFloat(h_bar), .w = @intFromFloat(w_bar) };
}

/// Convenience wrapper using the Qwen3VL processor defaults.
pub fn smartResizeDefault(height: u32, width: u32) Resized {
    return smartResizeImage(height, width, FACTOR, MIN_PIXELS, MAX_PIXELS);
}

/// Resampling kernels, matching Pillow's. Qwen's processor asks for BICUBIC,
/// the Lanczos arm's.
pub const Filter = enum {
    bilinear,
    bicubic,
    lanczos,

    fn support(self: Filter) f64 {
        return switch (self) {
            .bilinear => 1.0,
            .bicubic => 2.0,
            .lanczos => 3.0,
        };
    }

    /// Triangle / Keys bicubic (a = -0.5) / Lanczos-3.
    fn weight(self: Filter, distance: f64) f64 {
        const x = @abs(distance);
        switch (self) {
            .bilinear => return if (x < 1.0) 1.0 - x else 0.0,
            .bicubic => {
                if (x <= 1.0) return (1.5 * x - 2.5) * x * x + 1.0;
                if (x < 2.0) return ((-0.5 * x + 2.5) * x - 4.0) * x + 2.0;
                return 0.0;
            },
            .lanczos => {
                if (x >= 3.0) return 0.0;
                return sinc(x) * sinc(x / 3.0);
            },
        }
    }
};

fn sinc(x: f64) f64 {
    if (x == 0.0) return 1.0;
    const t = x * std.math.pi;
    return @sin(t) / t;
}

const RESAMPLE_PRECISION_BITS: u6 = 22;
const RESAMPLE_PRECISION_SCALE: f64 = @floatFromInt(@as(i64, 1) << RESAMPLE_PRECISION_BITS);
const RESAMPLE_ROUNDING_BIAS: i64 = @as(i64, 1) << (RESAMPLE_PRECISION_BITS - 1);

const ResampleBound = struct {
    start: usize,
    len: usize,
};

const ResampleCoefficients = struct {
    bounds: []ResampleBound,
    weights: []i32,
    kernel_size: usize,

    fn deinit(self: *ResampleCoefficients, allocator: std.mem.Allocator) void {
        allocator.free(self.weights);
        allocator.free(self.bounds);
        self.* = undefined;
    }
};

/// Precompute one separable Pillow-style resize axis. Downscaling widens the
/// filter footprint by `input_len / output_len`; this anti-aliasing step is the
/// material difference between Image.resize(BICUBIC) and a fixed 4-tap sampler.
/// Separable-axis geometry, shared by every consumer of this filter so the
/// fixed-point image path and the float matrix path cannot drift apart.
const AxisGeometry = struct {
    scale: f64,
    support: f64,
    inverse_filter_scale: f64,

    fn init(input_len: usize, output_len: usize, filter: Filter) AxisGeometry {
        const scale = @as(f64, @floatFromInt(input_len)) / @as(f64, @floatFromInt(output_len));
        const filter_scale = @max(scale, 1.0);
        return .{
            .scale = scale,
            .support = filter.support() * filter_scale,
            .inverse_filter_scale = 1.0 / filter_scale,
        };
    }

    fn kernelSize(self: AxisGeometry) usize {
        return @intFromFloat(@ceil(self.support) * 2.0 + 1.0);
    }

    /// The clipped input window contributing to one output coordinate, plus its
    /// filter center. Pillow's half-pixel convention throughout.
    fn window(self: AxisGeometry, output_index: usize, input_len: usize) !struct { start: usize, count: usize, center: f64 } {
        const center = (@as(f64, @floatFromInt(output_index)) + 0.5) * self.scale;
        const raw_start: i64 = @intFromFloat(center - self.support + 0.5);
        const raw_end: i64 = @intFromFloat(center + self.support + 0.5);
        const start = if (raw_start <= 0) 0 else @min(@as(usize, @intCast(raw_start)), input_len);
        const end = if (raw_end <= 0) 0 else @min(@as(usize, @intCast(raw_end)), input_len);
        if (end <= start) return error.InvalidResampleCoefficients;
        return .{ .start = start, .count = end - start, .center = center };
    }

    /// Normalized (sum == 1) tap weights for one output coordinate.
    fn taps(self: AxisGeometry, dst: []f64, start: usize, center: f64, filter: Filter) !void {
        var total: f64 = 0.0;
        for (dst, 0..) |*w, i| {
            const source_center = @as(f64, @floatFromInt(start + i)) + 0.5;
            w.* = filter.weight((source_center - center) * self.inverse_filter_scale);
            total += w.*;
        }
        if (total == 0.0) return error.InvalidResampleCoefficients;
        for (dst) |*w| w.* /= total;
    }
};

fn buildResampleCoefficients(
    allocator: std.mem.Allocator,
    input_len: usize,
    output_len: usize,
    filter: Filter,
) !ResampleCoefficients {
    if (input_len == 0 or output_len == 0) return error.InvalidImageDimensions;

    const geo = AxisGeometry.init(input_len, output_len, filter);
    const kernel_size = geo.kernelSize();
    const weights_len = try std.math.mul(usize, output_len, kernel_size);

    const bounds = try allocator.alloc(ResampleBound, output_len);
    errdefer allocator.free(bounds);
    const weights = try allocator.alloc(i32, weights_len);
    errdefer allocator.free(weights);

    const taps = try allocator.alloc(f64, kernel_size);
    defer allocator.free(taps);

    for (0..output_len) |output_index| {
        const win = try geo.window(output_index, input_len);
        try geo.taps(taps[0..win.count], win.start, win.center, filter);

        // Pillow converts each normalized coefficient to signed 22-bit fixed
        // point before applying it to uint8 image rows.
        const row = weights[output_index * kernel_size ..][0..win.count];
        for (row, taps[0..win.count]) |*weight, value| {
            const scaled = value * RESAMPLE_PRECISION_SCALE;
            weight.* = @intFromFloat(if (scaled < 0.0) scaled - 0.5 else scaled + 0.5);
        }
        bounds[output_index] = .{ .start = win.start, .len = win.count };
    }

    return .{ .bounds = bounds, .weights = weights, .kernel_size = kernel_size };
}

/// Dense `[output_len, input_len]` row-major resample matrix in f32, so an
/// axis can be resampled by a matmul instead of a gather. Same taps as the
/// image path — including the anti-aliasing footprint widening on downscale,
/// which is what makes this equal to torch's `interpolate(..., antialias=True)`
/// and unequal to a fixed 2-tap bilinear.
pub fn resampleWeightMatrix(
    allocator: std.mem.Allocator,
    dst: []f32,
    input_len: usize,
    output_len: usize,
    filter: Filter,
) !void {
    if (input_len == 0 or output_len == 0) return error.InvalidImageDimensions;
    std.debug.assert(dst.len == output_len * input_len);
    @memset(dst, 0);

    const geo = AxisGeometry.init(input_len, output_len, filter);
    const taps = try allocator.alloc(f64, geo.kernelSize());
    defer allocator.free(taps);

    for (0..output_len) |output_index| {
        const win = try geo.window(output_index, input_len);
        try geo.taps(taps[0..win.count], win.start, win.center, filter);
        const row = dst[output_index * input_len ..][0..input_len];
        for (taps[0..win.count], 0..) |value, i| row[win.start + i] = @floatCast(value);
    }
}

fn clipFixedResample(value: i64) u8 {
    const rounded = @divFloor(value, @as(i64, 1) << RESAMPLE_PRECISION_BITS);
    return @intCast(std.math.clamp(rounded, 0, 255));
}

/// Vectorized equivalent of `clipFixedResample`: arithmetic right shift by 22
/// matches `@divFloor(acc, 1 << 22)` for all signed `i64` (including negative
/// cubic/Lanczos overshoot), then narrows to `i32` for native NEON `smax`/`smin`
/// clamping to `[0, 255]`.
inline fn clipFixedResampleVec(comptime n: usize, acc: @Vector(n, i64)) @Vector(n, u8) {
    const shift: @Vector(n, u6) = @splat(RESAMPLE_PRECISION_BITS);
    const shifted: @Vector(n, i32) = @intCast(acc >> shift);
    const zero: @Vector(n, i32) = @splat(0);
    const max_val: @Vector(n, i32) = @splat(255);
    return @intCast(@min(@max(shifted, zero), max_val));
}

fn normalizeQwenPixel(value: u8) f32 {
    return @as(f32, @floatFromInt(value)) / 127.5 - 1.0;
}

pub fn resizeRgbBicubicNormalizedChw(
    allocator: std.mem.Allocator,
    dst: []f32,
    rgb: []const u8,
    source_h: u32,
    source_w: u32,
    target_h: u32,
    target_w: u32,
) !void {
    return resizeRgbNormalizedChw(allocator, dst, rgb, source_h, source_w, target_h, target_w, .bicubic);
}

/// Returns true when the half-open byte ranges `[a_ptr, a_ptr + a_bytes)` and
/// `[b_ptr, b_ptr + b_bytes)` do not overlap. Empty ranges are always disjoint.
pub fn slicesDisjoint(a_ptr: ?*const anyopaque, a_bytes: usize, b_ptr: ?*const anyopaque, b_bytes: usize) bool {
    if (a_bytes == 0 or b_bytes == 0) return true;
    const a_start = @intFromPtr(a_ptr);
    const b_start = @intFromPtr(b_ptr);
    const a_end, const a_ov = @addWithOverflow(a_start, a_bytes);
    const b_end, const b_ov = @addWithOverflow(b_start, b_bytes);
    if (a_ov != 0 or b_ov != 0) return false;
    return a_end <= b_start or b_end <= a_start;
}

/// Vectorized conversion of `n` interleaved RGB `u8` pixels (`n * 3` bytes)
/// into three separate channel `f32` spans (`dst_r`, `dst_g`, `dst_b`, each of
/// length `n`): bit-exact `(@as(f32, @floatFromInt(u8)) / 255.0 - mean[c]) / std_dev[c]`
/// via `@Vector(8, f32)`.
pub fn normalizeRgbU8Planes(
    dst_r: []align(1) f32,
    dst_g: []align(1) f32,
    dst_b: []align(1) f32,
    rgb: []const u8,
    mean: [3]f32,
    std_dev: [3]f32,
) void {
    const n = dst_r.len;
    std.debug.assert(dst_g.len == n and dst_b.len == n);
    std.debug.assert(rgb.len == n * 3);
    const plane_bytes = n * @sizeOf(f32);
    std.debug.assert(slicesDisjoint(@ptrCast(dst_r.ptr), plane_bytes, @ptrCast(dst_g.ptr), plane_bytes));
    std.debug.assert(slicesDisjoint(@ptrCast(dst_r.ptr), plane_bytes, @ptrCast(dst_b.ptr), plane_bytes));
    std.debug.assert(slicesDisjoint(@ptrCast(dst_g.ptr), plane_bytes, @ptrCast(dst_b.ptr), plane_bytes));
    std.debug.assert(slicesDisjoint(@ptrCast(dst_r.ptr), plane_bytes, @ptrCast(rgb.ptr), rgb.len));
    std.debug.assert(slicesDisjoint(@ptrCast(dst_g.ptr), plane_bytes, @ptrCast(rgb.ptr), rgb.len));
    std.debug.assert(slicesDisjoint(@ptrCast(dst_b.ptr), plane_bytes, @ptrCast(rgb.ptr), rgb.len));
    normalizeRgbU8PlanesNoalias(dst_r, dst_g, dst_b, rgb, mean, std_dev);
}

fn normalizeRgbU8PlanesNoalias(
    noalias dst_r: []align(1) f32,
    noalias dst_g: []align(1) f32,
    noalias dst_b: []align(1) f32,
    noalias rgb: []const u8,
    mean: [3]f32,
    std_dev: [3]f32,
) void {
    const n = dst_r.len;
    const V8f = @Vector(8, f32);
    const V8u8 = @Vector(8, u8);
    const V24u8 = @Vector(24, u8);
    const v255: V8f = @splat(255.0);
    const mean_r_v: V8f = @splat(mean[0]);
    const mean_g_v: V8f = @splat(mean[1]);
    const mean_b_v: V8f = @splat(mean[2]);
    const std_r_v: V8f = @splat(std_dev[0]);
    const std_g_v: V8f = @splat(std_dev[1]);
    const std_b_v: V8f = @splat(std_dev[2]);

    var p: usize = 0;
    while (p + 8 <= n) : (p += 8) {
        const chunk: V24u8 = rgb[p * 3 ..][0..24].*;
        const r_u8: V8u8 = @shuffle(u8, chunk, undefined, [8]i32{ 0, 3, 6, 9, 12, 15, 18, 21 });
        const g_u8: V8u8 = @shuffle(u8, chunk, undefined, [8]i32{ 1, 4, 7, 10, 13, 16, 19, 22 });
        const b_u8: V8u8 = @shuffle(u8, chunk, undefined, [8]i32{ 2, 5, 8, 11, 14, 17, 20, 23 });
        dst_r[p..][0..8].* = (@as(V8f, @floatFromInt(r_u8)) / v255 - mean_r_v) / std_r_v;
        dst_g[p..][0..8].* = (@as(V8f, @floatFromInt(g_u8)) / v255 - mean_g_v) / std_g_v;
        dst_b[p..][0..8].* = (@as(V8f, @floatFromInt(b_u8)) / v255 - mean_b_v) / std_b_v;
    }
    while (p < n) : (p += 1) {
        const base = p * 3;
        dst_r[p] = (@as(f32, @floatFromInt(rgb[base])) / 255.0 - mean[0]) / std_dev[0];
        dst_g[p] = (@as(f32, @floatFromInt(rgb[base + 1])) / 255.0 - mean[1]) / std_dev[1];
        dst_b[p] = (@as(f32, @floatFromInt(rgb[base + 2])) / 255.0 - mean[2]) / std_dev[2];
    }
}

/// Vectorized conversion of interleaved RGB `u8` (`plane * 3` bytes) to planar
/// CHW `f32` (`[3, plane]`): `(u8 / 255.0 - mean[c]) / std_dev[c]`.
pub fn normalizeRgbU8ToChw(
    dst: []f32,
    rgb: []const u8,
    mean: [3]f32,
    std_dev: [3]f32,
) void {
    std.debug.assert(rgb.len % 3 == 0);
    std.debug.assert(dst.len == rgb.len);
    const plane = rgb.len / 3;
    normalizeRgbU8Planes(
        dst[0..plane],
        dst[plane .. 2 * plane],
        dst[2 * plane .. 3 * plane],
        rgb,
        mean,
        std_dev,
    );
}

/// Pillow-compatible resize of interleaved RGB, followed by float32 CHW
/// normalization (mean/std 0.5 — both processors use it). Each separable pass
/// is quantized to uint8, matching the reference's `PIL.Image.resize` boundary.
pub fn resizeRgbNormalizedChw(
    allocator: std.mem.Allocator,
    dst: []f32,
    rgb: []const u8,
    source_h: u32,
    source_w: u32,
    target_h: u32,
    target_w: u32,
    filter: Filter,
) !void {
    const source_plane: usize = @as(usize, source_h) * source_w;
    const target_plane: usize = @as(usize, target_h) * target_w;
    if (source_h == 0 or source_w == 0 or target_h == 0 or target_w == 0)
        return error.InvalidImageDimensions;
    if (rgb.len != source_plane * 3 or dst.len != target_plane * 3)
        return error.InvalidImageBuffer;
    const resized = try resizeRgbU8(allocator, rgb, source_h, source_w, target_h, target_w, filter);
    defer allocator.free(resized);
    normalizeRgbU8ToChw(dst, resized, .{ 0.5, 0.5, 0.5 }, .{ 0.5, 0.5, 0.5 });
}

fn resizeRgbHorizontalNoalias(
    noalias dst: []u8,
    noalias src: []const u8,
    noalias bounds: []const ResampleBound,
    noalias weights_all: []const i32,
    source_h: usize,
    source_w: usize,
    target_w: usize,
    kernel_size: usize,
    safe_w: usize,
) void {
    const src_row_bytes = source_w * 3;
    const dst_row_bytes = target_w * 3;
    const V4i64 = @Vector(4, i64);
    const V4i32 = @Vector(4, i32);
    const V8i32 = @Vector(8, i32);
    const V4u8 = @Vector(4, u8);
    const V8u8 = @Vector(8, u8);

    for (0..source_h) |y| {
        const src_row = src[y * src_row_bytes ..][0..src_row_bytes];
        const dst_row = dst[y * dst_row_bytes ..][0..dst_row_bytes];
        for (0..safe_w) |x| {
            const bound = bounds[x];
            const weights = weights_all[x * kernel_size ..][0..bound.len];
            var acc0: V4i64 = @splat(RESAMPLE_ROUNDING_BIAS);
            var acc1: V4i64 = @splat(0);
            var src_idx = bound.start * 3;
            var i: usize = 0;
            while (i + 2 <= weights.len) : (i += 2) {
                const chunk: V8u8 = src_row[src_idx..][0..8].*;
                const chunk32: V8i32 = chunk;
                const p0: V4i32 = @shuffle(i32, chunk32, undefined, [4]i32{ 0, 1, 2, 3 });
                const p1: V4i32 = @shuffle(i32, chunk32, undefined, [4]i32{ 3, 4, 5, 6 });
                const w0: V4i32 = @splat(weights[i]);
                const w1: V4i32 = @splat(weights[i + 1]);
                acc0 += @as(V4i64, p0) * @as(V4i64, w0);
                acc1 += @as(V4i64, p1) * @as(V4i64, w1);
                src_idx += 6;
            }
            var acc = acc0 + acc1;
            while (i < weights.len) : (i += 1) {
                const px_u8: V4u8 = src_row[src_idx..][0..4].*;
                const px32: V4i32 = px_u8;
                const w32: V4i32 = @splat(weights[i]);
                acc += @as(V4i64, px32) * @as(V4i64, w32);
                src_idx += 3;
            }
            const clamped = clipFixedResampleVec(4, acc);
            const dst_idx = x * 3;
            dst_row[dst_idx] = clamped[0];
            dst_row[dst_idx + 1] = clamped[1];
            dst_row[dst_idx + 2] = clamped[2];
        }
        for (safe_w..target_w) |x| {
            const bound = bounds[x];
            const weights = weights_all[x * kernel_size ..][0..bound.len];
            var acc: V4i64 = @splat(RESAMPLE_ROUNDING_BIAS);
            var src_idx = bound.start * 3;
            for (weights) |weight| {
                const px32: V4i32 = .{ src_row[src_idx], src_row[src_idx + 1], src_row[src_idx + 2], 0 };
                const w32: V4i32 = @splat(weight);
                acc += @as(V4i64, px32) * @as(V4i64, w32);
                src_idx += 3;
            }
            const clamped = clipFixedResampleVec(4, acc);
            const dst_idx = x * 3;
            dst_row[dst_idx] = clamped[0];
            dst_row[dst_idx + 1] = clamped[1];
            dst_row[dst_idx + 2] = clamped[2];
        }
    }
}

fn resizeRgbVerticalNoalias(
    noalias dst: []u8,
    noalias src: []const u8,
    noalias bounds: []const ResampleBound,
    noalias weights_all: []const i32,
    target_h: usize,
    row_bytes: usize,
    kernel_size: usize,
) void {
    const V = 16;
    const Vi64 = @Vector(V, i64);
    const Vi32 = @Vector(V, i32);
    const Vu8 = @Vector(V, u8);

    for (0..target_h) |y| {
        const bound = bounds[y];
        const weights = weights_all[y * kernel_size ..][0..bound.len];
        const dst_row = dst[y * row_bytes ..][0..row_bytes];
        var c: usize = 0;
        while (c + V <= row_bytes) : (c += V) {
            var acc: Vi64 = @splat(RESAMPLE_ROUNDING_BIAS);
            for (weights, 0..) |weight, source_offset| {
                const src_base = (bound.start + source_offset) * row_bytes + c;
                const px_u8: Vu8 = src[src_base..][0..V].*;
                const px32: Vi32 = px_u8;
                const w32: Vi32 = @splat(weight);
                acc += @as(Vi64, px32) * @as(Vi64, w32);
            }
            dst_row[c..][0..V].* = clipFixedResampleVec(V, acc);
        }
        while (c < row_bytes) : (c += 1) {
            var sum: i64 = RESAMPLE_ROUNDING_BIAS;
            for (weights, 0..) |weight, source_offset| {
                const src_idx = (bound.start + source_offset) * row_bytes + c;
                sum += @as(i64, src[src_idx]) * @as(i64, weight);
            }
            dst_row[c] = clipFixedResample(sum);
        }
    }
}

/// Pillow's `Image.resize` of interleaved RGB, uint8 in and out (the caller frees): a horizontal
/// pass then a vertical one, each rounded to uint8 as Pillow does.
pub fn resizeRgbU8(
    allocator: std.mem.Allocator,
    rgb: []const u8,
    source_h: u32,
    source_w: u32,
    target_h: u32,
    target_w: u32,
    filter: Filter,
) ![]u8 {
    if (source_h == 0 or source_w == 0 or target_h == 0 or target_w == 0)
        return error.InvalidImageDimensions;
    if (rgb.len != @as(usize, source_h) * source_w * 3) return error.InvalidImageBuffer;

    var horizontal_owned: ?[]u8 = null;
    defer if (horizontal_owned) |buffer| allocator.free(buffer);
    const horizontal: []const u8 = if (target_w != source_w) resize: {
        const horizontal_len = try std.math.mul(usize, @as(usize, source_h) * target_w, 3);
        const buffer = try allocator.alloc(u8, horizontal_len);
        horizontal_owned = buffer;

        var coefficients = try buildResampleCoefficients(allocator, source_w, target_w, filter);
        defer coefficients.deinit(allocator);

        // `bounds[x].start + bounds[x].len` is monotonically non-decreasing in `x`.
        // For every `x < safe_w`, `end < source_w` guarantees `3 * end + 2 <= src_row_bytes`,
        // so both 2-tap 8-byte loads and 1-tap 4-byte loads stay strictly inside `src_row`.
        var safe_w: usize = target_w;
        while (safe_w > 0) {
            const b = coefficients.bounds[safe_w - 1];
            if (b.start + b.len < source_w) break;
            safe_w -= 1;
        }

        const bounds_bytes = coefficients.bounds.len * @sizeOf(ResampleBound);
        const weights_bytes = coefficients.weights.len * @sizeOf(i32);
        std.debug.assert(slicesDisjoint(@ptrCast(buffer.ptr), buffer.len, @ptrCast(rgb.ptr), rgb.len));
        std.debug.assert(slicesDisjoint(@ptrCast(buffer.ptr), buffer.len, @ptrCast(coefficients.bounds.ptr), bounds_bytes));
        std.debug.assert(slicesDisjoint(@ptrCast(buffer.ptr), buffer.len, @ptrCast(coefficients.weights.ptr), weights_bytes));
        std.debug.assert(slicesDisjoint(@ptrCast(rgb.ptr), rgb.len, @ptrCast(coefficients.bounds.ptr), bounds_bytes));
        std.debug.assert(slicesDisjoint(@ptrCast(rgb.ptr), rgb.len, @ptrCast(coefficients.weights.ptr), weights_bytes));
        std.debug.assert(slicesDisjoint(@ptrCast(coefficients.bounds.ptr), bounds_bytes, @ptrCast(coefficients.weights.ptr), weights_bytes));

        resizeRgbHorizontalNoalias(
            buffer,
            rgb,
            coefficients.bounds,
            coefficients.weights,
            source_h,
            source_w,
            target_w,
            coefficients.kernel_size,
            safe_w,
        );
        break :resize buffer;
    } else rgb;

    const out = try allocator.alloc(u8, @as(usize, target_h) * target_w * 3);
    errdefer allocator.free(out);
    if (target_h != source_h) {
        var coefficients = try buildResampleCoefficients(allocator, source_h, target_h, filter);
        defer coefficients.deinit(allocator);

        const row_bytes = @as(usize, target_w) * 3;
        const bounds_bytes = coefficients.bounds.len * @sizeOf(ResampleBound);
        const weights_bytes = coefficients.weights.len * @sizeOf(i32);
        std.debug.assert(slicesDisjoint(@ptrCast(out.ptr), out.len, @ptrCast(horizontal.ptr), horizontal.len));
        std.debug.assert(slicesDisjoint(@ptrCast(out.ptr), out.len, @ptrCast(coefficients.bounds.ptr), bounds_bytes));
        std.debug.assert(slicesDisjoint(@ptrCast(out.ptr), out.len, @ptrCast(coefficients.weights.ptr), weights_bytes));
        std.debug.assert(slicesDisjoint(@ptrCast(horizontal.ptr), horizontal.len, @ptrCast(coefficients.bounds.ptr), bounds_bytes));
        std.debug.assert(slicesDisjoint(@ptrCast(horizontal.ptr), horizontal.len, @ptrCast(coefficients.weights.ptr), weights_bytes));
        std.debug.assert(slicesDisjoint(@ptrCast(coefficients.bounds.ptr), bounds_bytes, @ptrCast(coefficients.weights.ptr), weights_bytes));

        resizeRgbVerticalNoalias(
            out,
            horizontal,
            coefficients.bounds,
            coefficients.weights,
            target_h,
            row_bytes,
            coefficients.kernel_size,
        );
    } else @memcpy(out, horizontal);
    return out;
}

/// Number of LLM image-pad tokens an image of resized (H,W) expands to.
pub fn imageTokenCount(resized: Resized, patch: u32, merge: u32) u32 {
    const gh = resized.h / patch;
    const gw = resized.w / patch;
    return (gh / merge) * (gw / merge);
}

inline fn copyPatchRowFixed(comptime P: comptime_int, noalias dst: *[P]f32, noalias src: *const [P]f32) void {
    if (P == 14) {
        // Two overlapping 8-float NEON vector loads/stores (56 bytes, zero memcpy call overhead).
        const V8 = @Vector(8, f32);
        const lo: V8 = src[0..8].*;
        const hi: V8 = src[6..14].*;
        dst[0..8].* = lo;
        dst[6..14].* = hi;
    } else if (P == 16) {
        const V8 = @Vector(8, f32);
        const lo: V8 = src[0..8].*;
        const hi: V8 = src[8..16].*;
        dst[0..8].* = lo;
        dst[8..16].* = hi;
    } else if (P == 4) {
        const V4 = @Vector(4, f32);
        const v: V4 = src[0..4].*;
        dst[0..4].* = v;
    } else {
        dst.* = src.*;
    }
}

fn buildPixelValuesVideoImpl(
    comptime fixed_patch: ?comptime_int,
    noalias out: []f32,
    noalias frames: []const []const f32,
    C: u32,
    rh: u32,
    rw: u32,
    runtime_patch: u32,
    merge: u32,
) void {
    const patch: u32 = fixed_patch orelse runtime_patch;
    const tps: u32 = @intCast(frames.len);
    const gh = rh / patch;
    const gw = rw / patch;
    const mh = gh / merge;
    const mw = gw / merge;
    const patch_usize: usize = patch;
    const feat: usize = @as(usize, C) * tps * patch_usize * patch_usize;
    std.debug.assert(out.len == @as(usize, gh) * gw * feat);

    const plane: usize = @as(usize, rh) * rw;
    const rw_usize: usize = rw;
    var token: usize = 0;
    var bh: u32 = 0;
    while (bh < mh) : (bh += 1) {
        var bw: u32 = 0;
        while (bw < mw) : (bw += 1) {
            var ir: u32 = 0;
            while (ir < merge) : (ir += 1) {
                var ic: u32 = 0;
                while (ic < merge) : (ic += 1) {
                    const row = bh * merge + ir;
                    const col = bw * merge + ic;
                    const base = token * feat;
                    const y0_off: usize = @as(usize, row) * patch_usize * rw_usize + @as(usize, col) * patch_usize;
                    var f: usize = 0;
                    var c: u32 = 0;
                    while (c < C) : (c += 1) {
                        const c_off = @as(usize, c) * plane + y0_off;
                        var tt: u32 = 0;
                        while (tt < tps) : (tt += 1) {
                            const frame = frames[tt];
                            var src_off = c_off;
                            if (fixed_patch) |P| {
                                inline for (0..P) |_| {
                                    copyPatchRowFixed(P, out[base + f ..][0..P], frame[src_off..][0..P]);
                                    f += P;
                                    src_off += rw_usize;
                                }
                            } else {
                                var py: u32 = 0;
                                while (py < patch) : (py += 1) {
                                    @memcpy(out[base + f ..][0..patch_usize], frame[src_off..][0..patch_usize]);
                                    f += patch_usize;
                                    src_off += rw_usize;
                                }
                            }
                        }
                    }
                    token += 1;
                }
            }
        }
    }
}

/// Build one temporal-patch group's `pixel_values` [N, C*tps*ps*ps] from `tps`
/// REAL consecutive decoded frames, in merge-block token order with feature
/// layout [C, tps, py, px] — the exact ordering of mlx-vlm's `_process_one`
/// transpose. Each `frames[tt]` is `[C, rh, rw]`, already rescaled+normalized
/// and resized to the SAME (rh, rw) as every other frame in the group (a
/// video's whole frame set shares one patch grid). Caller owns `out`.
pub fn buildPixelValuesVideo(
    out: []f32,
    frames: []const []const f32,
    C: u32,
    rh: u32,
    rw: u32,
    patch: u32,
    merge: u32,
) void {
    const out_bytes = out.len * @sizeOf(f32);
    std.debug.assert(slicesDisjoint(@ptrCast(out.ptr), out_bytes, @ptrCast(frames.ptr), frames.len * @sizeOf([]const f32)));
    for (frames) |frame| {
        std.debug.assert(slicesDisjoint(@ptrCast(out.ptr), out_bytes, @ptrCast(frame.ptr), frame.len * @sizeOf(f32)));
    }
    switch (patch) {
        4 => buildPixelValuesVideoImpl(4, out, frames, C, rh, rw, 4, merge),
        14 => buildPixelValuesVideoImpl(14, out, frames, C, rh, rw, 14, merge),
        16 => buildPixelValuesVideoImpl(16, out, frames, C, rh, rw, 16, merge),
        else => buildPixelValuesVideoImpl(null, out, frames, C, rh, rw, patch, merge),
    }
}

/// Build one still IMAGE's `pixel_values` — the `tps` slots the Conv3d-as-Linear
/// weight expects are filled by duplicating the single frame, per Qwen's own
/// image processor (there is no second real frame for a still image). Thin
/// wrapper over `buildPixelValuesVideo`'s real per-frame path.
pub fn buildPixelValues(
    out: []f32,
    img_chw: []const f32,
    C: u32,
    rh: u32,
    rw: u32,
    patch: u32,
    tps: u32,
    merge: u32,
) void {
    std.debug.assert(tps <= 8);
    var reps: [8][]const f32 = undefined;
    for (0..tps) |i| reps[i] = img_chw;
    buildPixelValuesVideo(out, reps[0..tps], C, rh, rw, patch, merge);
}

test "qwen smart_resize matches reference table" {
    const cases = [_]struct { h: u32, w: u32, eh: u32, ew: u32 }{
        .{ .h = 768, .w = 768, .eh = 768, .ew = 768 }, // in-range, 48x48 grid → 576 tokens
        .{ .h = 1024, .w = 768, .eh = 1024, .ew = 768 }, // 64x48 → 768 tokens
        .{ .h = 480, .w = 640, .eh = 480, .ew = 640 }, // 30x40 → 300 tokens
        .{ .h = 4000, .w = 3000, .eh = 1152, .ew = 864 }, // > max → 72x54 → 972 tokens
        .{ .h = 100, .w = 100, .eh = 96, .ew = 96 }, // round(3.125)=3 → 96, 6x6 grid
        .{ .h = 40, .w = 40, .eh = 64, .ew = 64 }, // < min → upscaled to 64x64
    };
    for (cases) |c| {
        const r = smartResizeDefault(c.h, c.w);
        try std.testing.expectEqual(c.eh, r.h);
        try std.testing.expectEqual(c.ew, r.w);
    }
}

test "qwen: a checkpoint's 16.7 Mpx bound is clamped to what the ViT can attend" {
    const b = effectivePixelBounds(65536, 16777216);
    try std.testing.expectEqual(ENGINE_MAX_PIXELS, b.max);
    try std.testing.expect(b.clamped);
    // The live crash: 5100x3300 -> 16377 merged tokens. Under the cap it
    // is ~2300, and the engine never builds a 65k-patch score matrix.
    const r = smartResizeImage(3300, 5100, 32, b.min, b.max);
    try std.testing.expect(imageTokenCount(r, 16, 2) <= ENGINE_MAX_PIXELS / (32 * 32));
    try std.testing.expect(imageTokenCount(r, 16, 2) > 2000);
    // Defaults and sane checkpoints pass through unchanged.
    const d = effectivePixelBounds(0, 0);
    try std.testing.expectEqual(MIN_PIXELS, d.min);
    try std.testing.expectEqual(MAX_PIXELS, d.max);
    try std.testing.expect(!d.clamped);
    try std.testing.expectEqual(@as(u32, 1003520), effectivePixelBounds(3136, 1003520).max);
}

test "qwen smart_resize honors checkpoint processor pixel bounds" {
    const r = smartResizeImage(971, 1619, 32, 65536, 16777216);
    try std.testing.expectEqual(@as(u32, 960), r.h);
    try std.testing.expectEqual(@as(u32, 1632), r.w);
    try std.testing.expectEqual(@as(u32, 1530), imageTokenCount(r, 16, 2));
}

test "qwen pixel minimum cannot raise the engine ceiling" {
    for ([_]u32{ 0, 16777216 }) |max| {
        const bounds = effectivePixelBounds(16777216, max);
        try std.testing.expectEqual(ENGINE_MAX_PIXELS, bounds.max);
        try std.testing.expect(bounds.min <= bounds.max);
        try std.testing.expect(bounds.clamped);
        const resized = smartResizeImage(512, 512, FACTOR, bounds.min, bounds.max);
        try std.testing.expect(@as(u64, resized.h) * resized.w <= ENGINE_MAX_PIXELS);
    }
}

test "qwen bicubic RGB preprocessing preserves colors and interpolates" {
    const rgb = [_]u8{
        255, 0, 0, // red
        0, 255, 0, // green
        0, 0, 255, // blue
        255, 255, 255, // white
    };
    var same: [3 * 2 * 2]f32 = undefined;
    try resizeRgbBicubicNormalizedChw(std.testing.allocator, &same, &rgb, 2, 2, 2, 2);
    const expected = [_]f32{
        1,  -1, -1, 1,
        -1, 1,  -1, 1,
        -1, -1, 1,  1,
    };
    for (same, expected) |got, want| {
        try std.testing.expectApproxEqAbs(want, got, 1e-6);
    }

    const checker = [_]u8{
        0,   0,   0,
        255, 255, 255,
        255, 255, 255,
        0,   0,   0,
    };
    var upsampled: [3 * 3 * 3]f32 = undefined;
    try resizeRgbBicubicNormalizedChw(std.testing.allocator, &upsampled, &checker, 2, 2, 3, 3);
    const center: usize = 4;
    const pillow_center = normalizeQwenPixel(128);
    try std.testing.expectApproxEqAbs(pillow_center, upsampled[center], 1e-6);
    try std.testing.expectApproxEqAbs(pillow_center, upsampled[9 + center], 1e-6);
    try std.testing.expectApproxEqAbs(pillow_center, upsampled[18 + center], 1e-6);
}

test "normalizeRgbU8ToChw vectorized parity across pixel counts, extreme bytes, and asymmetric stats" {
    const a = std.testing.allocator;
    const counts = [_]usize{ 0, 1, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64, 100 };
    const extremes = [_]u8{ 0, 1, 127, 128, 254, 255 };
    const Stat = struct { mean: [3]f32, std_dev: [3]f32 };
    const stats = [_]Stat{
        .{ .mean = .{ 0.5, 0.5, 0.5 }, .std_dev = .{ 0.5, 0.5, 0.5 } },
        .{ .mean = .{ 0.48145466, 0.4578275, 0.40821073 }, .std_dev = .{ 0.26862954, 0.26130258, 0.27577711 } },
        .{ .mean = .{ 0.485, 0.456, 0.406 }, .std_dev = .{ 0.229, 0.224, 0.225 } },
        .{ .mean = .{ 0.1, 0.5, 0.9 }, .std_dev = .{ 0.2, 0.5, 0.8 } },
    };

    for (counts) |n| {
        const rgb = try a.alloc(u8, n * 3);
        defer a.free(rgb);
        for (0..n) |p| {
            inline for (0..3) |c| {
                rgb[p * 3 + c] = if (p < extremes.len)
                    extremes[(p + c * 2) % extremes.len]
                else
                    @truncate((p * 37 + c * 89 + 13) % 256);
            }
        }
        const got = try a.alloc(f32, n * 3);
        defer a.free(got);
        const unaligned_bytes = try a.alloc(u8, n * 3 * @sizeOf(f32) + 1);
        defer a.free(unaligned_bytes);
        const unaligned_f = @as([*]align(1) f32, @ptrCast(unaligned_bytes.ptr + 1))[0 .. n * 3];

        for (stats) |st| {
            @memset(got, std.math.nan(f32));
            normalizeRgbU8ToChw(got, rgb, st.mean, st.std_dev);
            normalizeRgbU8Planes(
                unaligned_f[0..n],
                unaligned_f[n .. 2 * n],
                unaligned_f[2 * n .. 3 * n],
                rgb,
                st.mean,
                st.std_dev,
            );
            for (0..n) |p| {
                inline for (0..3) |c| {
                    const want = (@as(f32, @floatFromInt(rgb[p * 3 + c])) / 255.0 - st.mean[c]) / st.std_dev[c];
                    const idx = c * n + p;
                    try std.testing.expectEqual(@as(u32, @bitCast(want)), @as(u32, @bitCast(got[idx])));
                    try std.testing.expectEqual(@as(u32, @bitCast(want)), @as(u32, @bitCast(unaligned_f[idx])));
                }
            }
        }
    }
}

test "resampleWeightMatrix reproduces torch's antialiased bilinear on one axis" {
    // Reference: torch.nn.functional.interpolate(mode="bilinear",
    // align_corners=False, antialias=True) on a 16-long signal — the exact call
    // Siglip2 makes to resample its 16x16 position table onto an image's own
    // patch grid. A grid axis SHORTER than 16 is a real downscale, where a
    // fixed 2-tap bilinear (no footprint widening) diverges; 16 -> 8 below is
    // that case, and its last entry (204.571426, not 210.5) is the clipped
    // edge window renormalizing, which a hand-rolled sampler also misses.
    const signal = [_]f64{ 0, 1, 4, 9, 16, 25, 36, 49, 64, 81, 100, 121, 144, 169, 196, 225 };
    const cases = [_]struct { out: usize, want: []const f32 }{
        .{ .out = 14, .want = &.{ 0.166667, 1.833334, 5.944445, 12.500000, 21.500004, 32.944450, 47.736851, 65.894753, 86.277786, 108.166679, 132.500015, 159.277786, 188.500031, 220.166687 } },
        .{ .out = 20, .want = &.{ 0.000000, 0.700000, 2.500000, 5.500000, 9.700001, 15.300001, 22.300003, 30.500000, 39.900002, 50.500000, 62.500008, 75.899994, 90.500000, 106.300011, 123.300011, 141.700012, 161.500000, 182.500000, 204.700012, 225.000000 } },
        .{ .out = 8, .want = &.{ 1.000000, 7.000000, 21.000000, 43.000000, 73.000000, 111.000000, 157.000000, 204.571426 } },
        .{ .out = 32, .want = &.{ 0.000000, 0.250000, 0.750000, 1.750000, 3.250000, 5.250000, 7.750000, 10.750000, 14.250000, 18.250000, 22.750000, 27.750000, 33.250000, 39.250000, 45.750000, 52.750000, 60.250000, 68.250000, 76.750000, 85.750000, 95.250000, 105.250000, 115.750000, 126.750000, 138.250000, 150.250000, 162.750000, 175.750000, 189.250000, 203.250000, 217.750000, 225.000000 } },
    };
    const a = std.testing.allocator;
    for (cases) |c| {
        const m = try a.alloc(f32, c.out * signal.len);
        defer a.free(m);
        try resampleWeightMatrix(a, m, signal.len, c.out, .bilinear);
        for (0..c.out) |i| {
            var acc: f64 = 0;
            for (signal, 0..) |v, j| acc += v * m[i * signal.len + j];
            std.testing.expectApproxEqAbs(c.want[i], @as(f32, @floatCast(acc)), 2e-4) catch |e| {
                std.debug.print("16->{d} [{d}] = {d:.6}, want {d:.6}\n", .{ c.out, i, acc, c.want[i] });
                return e;
            };
        }
    }
}

test "qwen bicubic downscale matches Pillow anti-aliased RGB output" {
    var rgb: [8 * 8 * 3]u8 = undefined;
    for (0..8) |y| {
        for (0..8) |x| {
            for (0..3) |channel| {
                rgb[(y * 8 + x) * 3 + channel] =
                    @intCast((x * 31 + y * 17 + channel * 53 + x * y * 7) % 256);
            }
        }
    }

    var actual: [3 * 2 * 3]f32 = undefined;
    try resizeRgbBicubicNormalizedChw(std.testing.allocator, &actual, &rgb, 8, 8, 2, 3);
    // Pillow 12.3.0: Image.fromarray(rgb).resize((3, 2), Image.Resampling.BICUBIC)
    // flattened as CHW after the uint8 resize boundary.
    const expected_u8 = [_]u8{
        73,  135, 130, 141, 123, 119,
        124, 129, 112, 156, 115, 120,
        156, 116, 104, 119, 125, 114,
    };
    for (actual, expected_u8) |got, expected| {
        try std.testing.expectApproxEqAbs(normalizeQwenPixel(expected), got, 1e-6);
    }
}

fn scalarResizeRgbU8Reference(
    allocator: std.mem.Allocator,
    rgb: []const u8,
    source_h: u32,
    source_w: u32,
    target_h: u32,
    target_w: u32,
    filter: Filter,
) ![]u8 {
    var horizontal_owned: ?[]u8 = null;
    defer if (horizontal_owned) |buffer| allocator.free(buffer);
    const horizontal: []const u8 = if (target_w != source_w) resize: {
        const buffer = try allocator.alloc(u8, @as(usize, source_h) * target_w * 3);
        horizontal_owned = buffer;
        var coefficients = try buildResampleCoefficients(allocator, source_w, target_w, filter);
        defer coefficients.deinit(allocator);
        for (0..source_h) |y| {
            for (0..target_w) |x| {
                const bound = coefficients.bounds[x];
                const weights = coefficients.weights[x * coefficients.kernel_size ..][0..bound.len];
                inline for (0..3) |channel| {
                    var sum: i64 = RESAMPLE_ROUNDING_BIAS;
                    for (weights, 0..) |weight, source_offset| {
                        const source = (y * source_w + bound.start + source_offset) * 3 + channel;
                        sum += @as(i64, rgb[source]) * @as(i64, weight);
                    }
                    buffer[(y * target_w + x) * 3 + channel] = clipFixedResample(sum);
                }
            }
        }
        break :resize buffer;
    } else rgb;

    const out = try allocator.alloc(u8, @as(usize, target_h) * target_w * 3);
    errdefer allocator.free(out);
    if (target_h != source_h) {
        var coefficients = try buildResampleCoefficients(allocator, source_h, target_h, filter);
        defer coefficients.deinit(allocator);
        for (0..target_h) |y| {
            const bound = coefficients.bounds[y];
            const weights = coefficients.weights[y * coefficients.kernel_size ..][0..bound.len];
            for (0..target_w) |x| {
                inline for (0..3) |channel| {
                    var sum: i64 = RESAMPLE_ROUNDING_BIAS;
                    for (weights, 0..) |weight, source_offset| {
                        const source = ((bound.start + source_offset) * target_w + x) * 3 + channel;
                        sum += @as(i64, horizontal[source]) * @as(i64, weight);
                    }
                    out[(y * target_w + x) * 3 + channel] = clipFixedResample(sum);
                }
            }
        }
    } else @memcpy(out, horizontal);
    return out;
}

test "resizeRgbU8 vectorized passes match scalar reference bit-for-bit across widths, filters, and overshoot" {
    const a = std.testing.allocator;
    const widths = [_]u32{ 1, 2, 3, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64 };
    const filters = [_]Filter{ .bilinear, .bicubic, .lanczos };

    // Test every width against upscale, downscale, horizontal-only, vertical-only, and identity shapes.
    for (filters) |filter| {
        for (widths, 0..) |sw, wi| {
            const sh: u32 = if (wi % 2 == 0) 7 else 11;
            const rgb = try a.alloc(u8, @as(usize, sh) * sw * 3);
            defer a.free(rgb);
            for (0..sh) |y| {
                for (0..sw) |x| {
                    const base = (y * sw + x) * 3;
                    // Mix smooth gradients with hard 0/255 edges to exercise both rounding and overshoot clamping.
                    rgb[base] = if ((x + y) % 2 == 0) 0 else 255;
                    rgb[base + 1] = @truncate(x * 37 + y * 59 + 13);
                    rgb[base + 2] = if (x % 3 == 0) 255 else if (y % 3 == 0) 0 else 128;
                }
            }

            const targets = [_][2]u32{
                .{ sh, sw }, // identity
                .{ sh, widths[(wi + 5) % widths.len] }, // horizontal-only
                .{ 13, sw }, // vertical-only upscale
                .{ 4, sw }, // vertical-only downscale
                .{ 15, widths[(wi + 3) % widths.len] }, // both axes
                .{ 5, widths[(widths.len - 1) - wi] }, // opposite-end width pair
            };
            for (targets) |t| {
                const want = try scalarResizeRgbU8Reference(a, rgb, sh, sw, t[0], t[1], filter);
                defer a.free(want);
                const got = try resizeRgbU8(a, rgb, sh, sw, t[0], t[1], filter);
                defer a.free(got);
                try std.testing.expectEqualSlices(u8, want, got);
            }
        }
    }

    // Dedicated extreme boundary & cubic/Lanczos ringing test: all-0, all-255, and high-contrast
    // 0/255 checkerboards & stripes producing both negative (< 0) and > 255 fixed-point overshoot.
    const sh: u32 = 17;
    const sw: u32 = 19;
    const patterns = [_]u8{ 0, 1, 2, 3 };
    for (patterns) |pat| {
        const rgb = try a.alloc(u8, @as(usize, sh) * sw * 3);
        defer a.free(rgb);
        for (0..sh) |y| {
            for (0..sw) |x| {
                const v: u8 = switch (pat) {
                    0 => 0,
                    1 => 255,
                    2 => if ((x ^ y) & 1 == 0) 0 else 255,
                    else => if (x < sw / 2) 0 else 255,
                };
                const base = (y * sw + x) * 3;
                rgb[base] = v;
                rgb[base + 1] = 255 - v;
                rgb[base + 2] = if (y < sh / 2) v else 255 - v;
            }
        }
        for (filters) |filter| {
            for ([_][2]u32{ .{ 33, 37 }, .{ 9, 11 }, .{ 1, 1 }, .{ 17, 1 }, .{ 1, 19 } }) |t| {
                const want = try scalarResizeRgbU8Reference(a, rgb, sh, sw, t[0], t[1], filter);
                defer a.free(want);
                const got = try resizeRgbU8(a, rgb, sh, sw, t[0], t[1], filter);
                defer a.free(got);
                try std.testing.expectEqualSlices(u8, want, got);
            }
        }
    }
}

test "qwen buildPixelValues merge-order + [C,tps,py,px] feature layout" {
    const a = std.testing.allocator;
    // 2x2 image, patch=1, merge=2, tps=2, C=3. img[c,y,x] = c*100 + y*10 + x.
    const C: u32 = 3;
    const rh: u32 = 2;
    const rw: u32 = 2;
    var img: [3 * 2 * 2]f32 = undefined;
    for (0..C) |c| for (0..rh) |y| for (0..rw) |x| {
        img[c * 4 + y * 2 + x] = @floatFromInt(c * 100 + y * 10 + x);
    };
    const pv = try a.alloc(f32, 4 * 6);
    defer a.free(pv);
    buildPixelValues(pv, &img, C, rh, rw, 1, 2, 2);
    // 4 tokens (merge-block order over a single 2x2 block) × feat 6 (=C*tps*1*1).
    const expect = [_]f32{
        0, 0, 100, 100, 200, 200, // token0 row0col0
        1, 1, 101, 101, 201, 201, // token1 row0col1
        10, 10, 110, 110, 210, 210, // token2 row1col0
        11, 11, 111, 111, 211, 211, // token3 row1col1
    };
    try std.testing.expectEqualSlices(f32, &expect, pv);
}

test "qwen buildPixelValuesVideo reads REAL per-frame data, not one frame duplicated" {
    const a = std.testing.allocator;
    // Two distinct 2x2 "frames" (single channel, patch=1, merge=2 → one token
    // covering the whole 2x2 grid). frame0[y,x] = y*10+x; frame1 = frame0+1000
    // so the two temporal slots are trivially distinguishable in the output.
    const C: u32 = 1;
    const rh: u32 = 2;
    const rw: u32 = 2;
    var f0: [4]f32 = .{ 0, 1, 10, 11 };
    var f1: [4]f32 = .{ 1000, 1001, 1010, 1011 };
    const frames = [_][]const f32{ &f0, &f1 };
    const pv = try a.alloc(f32, 4 * 2); // 4 tokens × feat 2 (C*tps*1*1)
    defer a.free(pv);
    buildPixelValuesVideo(pv, &frames, C, rh, rw, 1, 2);
    // Merge-block order over the single 2x2 block; each token's feature is
    // [frame0_px, frame1_px] — proving both real frames land in the output,
    // not one frame duplicated tps times (that would make both slots equal).
    const expect = [_]f32{
        0, 1000, // token0 row0col0
        1, 1001, // token1 row0col1
        10, 1010, // token2 row1col0
        11, 1011, // token3 row1col1
    };
    try std.testing.expectEqualSlices(f32, &expect, pv);
}

fn scalarBuildPixelValuesVideoReference(
    out: []f32,
    frames: []const []const f32,
    C: u32,
    rh: u32,
    rw: u32,
    patch: u32,
    merge: u32,
) void {
    const tps: u32 = @intCast(frames.len);
    const gh = rh / patch;
    const gw = rw / patch;
    const mh = gh / merge;
    const mw = gw / merge;
    const feat: usize = @as(usize, C) * tps * patch * patch;
    const plane: usize = @as(usize, rh) * rw;
    var token: usize = 0;
    var bh: u32 = 0;
    while (bh < mh) : (bh += 1) {
        var bw: u32 = 0;
        while (bw < mw) : (bw += 1) {
            var ir: u32 = 0;
            while (ir < merge) : (ir += 1) {
                var ic: u32 = 0;
                while (ic < merge) : (ic += 1) {
                    const row = bh * merge + ir;
                    const col = bw * merge + ic;
                    const base = token * feat;
                    var f: usize = 0;
                    var c: u32 = 0;
                    while (c < C) : (c += 1) {
                        var tt: u32 = 0;
                        while (tt < tps) : (tt += 1) {
                            const frame = frames[tt];
                            var py: u32 = 0;
                            while (py < patch) : (py += 1) {
                                const y = row * patch + py;
                                var px: u32 = 0;
                                while (px < patch) : (px += 1) {
                                    const x = col * patch + px;
                                    out[base + f] = frame[@as(usize, c) * plane + @as(usize, y) * rw + x];
                                    f += 1;
                                }
                            }
                        }
                    }
                    token += 1;
                }
            }
        }
    }
}

test "buildPixelValues and buildPixelValuesVideo bit-exact parity across patch, tps, merge, and non-square grids" {
    const a = std.testing.allocator;
    const Case = struct { C: u32, mh: u32, mw: u32, patch: u32, tps: u32, merge: u32 };
    const cases = [_]Case{
        .{ .C = 3, .mh = 2, .mw = 3, .patch = 1, .tps = 1, .merge = 1 },
        .{ .C = 3, .mh = 3, .mw = 2, .patch = 1, .tps = 2, .merge = 2 },
        .{ .C = 3, .mh = 2, .mw = 5, .patch = 4, .tps = 2, .merge = 2 },
        .{ .C = 1, .mh = 3, .mw = 4, .patch = 4, .tps = 4, .merge = 1 },
        .{ .C = 3, .mh = 2, .mw = 3, .patch = 7, .tps = 2, .merge = 2 },
        .{ .C = 3, .mh = 2, .mw = 3, .patch = 14, .tps = 1, .merge = 1 },
        .{ .C = 3, .mh = 3, .mw = 2, .patch = 14, .tps = 2, .merge = 2 },
        .{ .C = 3, .mh = 2, .mw = 4, .patch = 14, .tps = 4, .merge = 2 },
        .{ .C = 3, .mh = 2, .mw = 3, .patch = 16, .tps = 1, .merge = 2 },
        .{ .C = 3, .mh = 3, .mw = 2, .patch = 16, .tps = 2, .merge = 2 },
        .{ .C = 3, .mh = 1, .mw = 3, .patch = 16, .tps = 4, .merge = 1 },
    };

    const edge_bits = [_]u32{
        0x0000_0000, // +0.0
        0x8000_0000, // -0.0
        0x7F80_0000, // +inf
        0xFF80_0000, // -inf
        0x7FC0_1234, // qNaN with payload
        0x0000_0001, // min subnormal
        0xBF80_0000, // -1.0
        0x3F80_0000, // +1.0
    };

    for (cases) |tc| {
        const rh = tc.mh * tc.merge * tc.patch;
        const rw = tc.mw * tc.merge * tc.patch;
        const frame_len: usize = @as(usize, tc.C) * rh * rw;
        const out_len: usize = @as(usize, tc.C) * tc.tps * rh * rw;

        var frame_bufs: [4][]f32 = undefined;
        var frame_slices: [4][]const f32 = undefined;
        for (0..tc.tps) |tt| {
            frame_bufs[tt] = try a.alloc(f32, frame_len);
            frame_slices[tt] = frame_bufs[tt];
            for (frame_bufs[tt], 0..) |*dst, idx| {
                const bits: u32 = if (idx < edge_bits.len)
                    edge_bits[(idx + tt) % edge_bits.len]
                else
                    @as(u32, @truncate(idx *% 2654435761 +% tt *% 40503));
                dst.* = @bitCast(bits);
            }
        }
        defer for (0..tc.tps) |tt| a.free(frame_bufs[tt]);

        const want = try a.alloc(f32, out_len);
        defer a.free(want);
        const got = try a.alloc(f32, out_len);
        defer a.free(got);

        // Video (distinct per-frame data).
        scalarBuildPixelValuesVideoReference(want, frame_slices[0..tc.tps], tc.C, rh, rw, tc.patch, tc.merge);
        @memset(got, 0);
        buildPixelValuesVideo(got, frame_slices[0..tc.tps], tc.C, rh, rw, tc.patch, tc.merge);
        try std.testing.expect(std.mem.eql(
            u32,
            std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(want)),
            std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(got)),
        ));

        // Still image (frame 0 duplicated tps times).
        var reps: [4][]const f32 = undefined;
        for (0..tc.tps) |tt| reps[tt] = frame_slices[0];
        scalarBuildPixelValuesVideoReference(want, reps[0..tc.tps], tc.C, rh, rw, tc.patch, tc.merge);
        @memset(got, 0);
        buildPixelValues(got, frame_slices[0], tc.C, rh, rw, tc.patch, tc.tps, tc.merge);
        try std.testing.expect(std.mem.eql(
            u32,
            std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(want)),
            std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(got)),
        ));
    }
}

test "slicesDisjoint handles empty, adjacent, overlapping, contained, and overflowing byte ranges" {
    var buf: [64]u8 = undefined;
    const base: *const anyopaque = @ptrCast(&buf[0]);
    const mid: *const anyopaque = @ptrCast(&buf[16]);
    const inner: *const anyopaque = @ptrCast(&buf[8]);
    const far: *const anyopaque = @ptrCast(&buf[20]);

    // Empty ranges never overlap, even at the same or null address.
    try std.testing.expect(slicesDisjoint(base, 0, base, 0));
    try std.testing.expect(slicesDisjoint(null, 0, base, 16));
    try std.testing.expect(slicesDisjoint(base, 16, null, 0));
    try std.testing.expect(slicesDisjoint(inner, 0, base, 32));
    try std.testing.expect(slicesDisjoint(base, 32, inner, 0));

    // Adjacent and separated non-overlapping ranges (both orders).
    try std.testing.expect(slicesDisjoint(base, 16, mid, 16));
    try std.testing.expect(slicesDisjoint(mid, 16, base, 16));
    try std.testing.expect(slicesDisjoint(base, 16, far, 12));
    try std.testing.expect(slicesDisjoint(far, 12, base, 16));

    // Identical, 1-byte overlap, and contained ranges (both orders).
    try std.testing.expect(!slicesDisjoint(base, 16, base, 16));
    try std.testing.expect(!slicesDisjoint(base, 17, mid, 16));
    try std.testing.expect(!slicesDisjoint(mid, 16, base, 17));
    try std.testing.expect(!slicesDisjoint(base, 32, inner, 8));
    try std.testing.expect(!slicesDisjoint(inner, 8, base, 32));

    // Address-space wrap overflow conservatively reports overlap.
    const high: *const anyopaque = @ptrFromInt(std.math.maxInt(usize) - 7);
    try std.testing.expect(!slicesDisjoint(high, 16, base, 16));
    try std.testing.expect(!slicesDisjoint(base, 16, high, 16));
}

test "noalias vision kernels preserve bit-exact output with immediately adjacent buffers" {
    const a = std.testing.allocator;
    // Carve `dst` (f32 CHW) immediately adjacent to `rgb` (u8) in one backing buffer.
    const n: usize = 33;
    const dst_bytes = n * 3 * @sizeOf(f32);
    const rgb_bytes = n * 3;
    const backing_u32 = try a.alloc(u32, (dst_bytes + rgb_bytes + 3) / 4);
    defer a.free(backing_u32);
    const backing = std.mem.sliceAsBytes(backing_u32);
    const dst: []f32 = @as([*]f32, @ptrCast(@alignCast(backing.ptr)))[0 .. n * 3];
    const rgb = backing[dst_bytes .. dst_bytes + rgb_bytes];
    for (rgb, 0..) |*px, idx| px.* = @truncate(idx * 41 + 7);
    const mean = [3]f32{ 0.485, 0.456, 0.406 };
    const std_dev = [3]f32{ 0.229, 0.224, 0.225 };
    normalizeRgbU8ToChw(dst, rgb, mean, std_dev);
    for (0..n) |p| {
        inline for (0..3) |c| {
            const want = (@as(f32, @floatFromInt(rgb[p * 3 + c])) / 255.0 - mean[c]) / std_dev[c];
            try std.testing.expectEqual(@as(u32, @bitCast(want)), @as(u32, @bitCast(dst[c * n + p])));
        }
    }

    // Carve `out` immediately adjacent to `img_chw` for `buildPixelValues`.
    const C: u32 = 3;
    const patch: u32 = 14;
    const merge: u32 = 2;
    const tps: u32 = 2;
    const rh: u32 = patch * merge;
    const rw: u32 = patch * merge;
    const img_len: usize = @as(usize, C) * rh * rw;
    const out_len: usize = img_len * tps;
    const pv_backing = try a.alloc(f32, img_len + out_len);
    defer a.free(pv_backing);
    const img_chw = pv_backing[0..img_len];
    const pv_out = pv_backing[img_len .. img_len + out_len];
    for (img_chw, 0..) |*v, idx| v.* = @bitCast(@as(u32, @truncate(idx *% 2654435761 +% 19)));
    const want_pv = try a.alloc(f32, out_len);
    defer a.free(want_pv);
    const reps = [_][]const f32{ img_chw, img_chw };
    scalarBuildPixelValuesVideoReference(want_pv, &reps, C, rh, rw, patch, merge);
    buildPixelValues(pv_out, img_chw, C, rh, rw, patch, tps, merge);
    try std.testing.expect(std.mem.eql(
        u32,
        std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(want_pv)),
        std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(pv_out)),
    ));
}

test "qwen image token count" {
    try std.testing.expectEqual(@as(u32, 576), imageTokenCount(.{ .h = 768, .w = 768 }, 16, 2));
    try std.testing.expectEqual(@as(u32, 972), imageTokenCount(.{ .h = 1152, .w = 864 }, 16, 2));
    try std.testing.expectEqual(@as(u32, 300), imageTokenCount(.{ .h = 480, .w = 640 }, 16, 2));
}

test "qwen roundHalfEven matches python banker's rounding" {
    try std.testing.expectEqual(@as(f64, 0.0), roundHalfEven(0.5)); // → even 0
    try std.testing.expectEqual(@as(f64, 2.0), roundHalfEven(1.5)); // → even 2
    try std.testing.expectEqual(@as(f64, 2.0), roundHalfEven(2.5)); // → even 2
    try std.testing.expectEqual(@as(f64, 4.0), roundHalfEven(3.5)); // → even 4
    try std.testing.expectEqual(@as(f64, 3.0), roundHalfEven(3.125));
    try std.testing.expectEqual(@as(f64, 94.0), roundHalfEven(93.75));
}

pub fn binary(comptime f: anytype, a: mlx.mlx_array, b: mlx.mlx_array, s: mlx.mlx_stream) !mlx.mlx_array {
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(f(&out, a, b, s));
    return out;
}

pub fn astype(a: mlx.mlx_array, dtype: mlx.mlx_dtype, s: mlx.mlx_stream) !mlx.mlx_array {
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_astype(&out, a, dtype, s));
    return out;
}

pub fn reshape(a: mlx.mlx_array, shape: []const c_int, s: mlx.mlx_stream) !mlx.mlx_array {
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_reshape(&out, a, shape.ptr, shape.len, s));
    return out;
}

fn sumProduct(a: mlx.mlx_array, b: mlx.mlx_array, s: mlx.mlx_stream) !f32 {
    const af = try astype(a, .float32, s);
    defer _ = mlx.mlx_array_free(af);
    const bf = try astype(b, .float32, s);
    defer _ = mlx.mlx_array_free(bf);
    const flat = [_]c_int{-1};
    const a1 = try reshape(af, &flat, s);
    defer _ = mlx.mlx_array_free(a1);
    const b1 = try reshape(bf, &flat, s);
    defer _ = mlx.mlx_array_free(b1);
    const prod = try binary(mlx.mlx_multiply, a1, b1, s);
    defer _ = mlx.mlx_array_free(prod);
    var total = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(total);
    try mlx.check(mlx.mlx_sum(&total, prod, false, s));
    try mlx.check(mlx.mlx_array_eval(total));
    var v: f32 = 0;
    try mlx.check(mlx.mlx_array_item_float32(&v, total));
    return v;
}

/// Cosine of two tensors read as flat vectors, in f32. NaN fails every bar.
pub fn cosineSim(a: mlx.mlx_array, b: mlx.mlx_array, s: mlx.mlx_stream) !f32 {
    const ab = try sumProduct(a, b, s);
    const aa = try sumProduct(a, a, s);
    const bb = try sumProduct(b, b, s);
    if (!std.math.isFinite(ab) or aa <= 0 or bb <= 0) return std.math.nan(f32);
    return ab / (@sqrt(aa) * @sqrt(bb));
}

/// ||a|| / ||b||: the scale error a cosine cannot see.
pub fn rmsRatio(a: mlx.mlx_array, b: mlx.mlx_array, s: mlx.mlx_stream) !f32 {
    const aa = try sumProduct(a, a, s);
    const bb = try sumProduct(b, b, s);
    if (!std.math.isFinite(aa) or bb <= 0) return std.math.nan(f32);
    return @sqrt(aa / bb);
}

// ── Towers requantized at load: bf16 matrices become MLX affine 8-bit ──

pub const QUANT_BITS: u32 = 8;

/// `--vision-bf16`: a tower stored bf16 stays bf16 at load instead of becoming affine 8-bit codes.
pub var vision_bf16: bool = false;

/// Bytes a requantized `[out, in]` weight holds: the codes and a bf16 scale and bias per `group`.
pub fn quantizedBytes(out: u64, in: u64, group: u64) u64 {
    return out * in * QUANT_BITS / 8 + 2 * 2 * out * (in / group);
}

/// `quantizedBytes` as a load holds them: on the engine of our own the codes, scales and biases are each a pool
/// tensor of its size class.
pub fn quantizedHeldBytes(out: u64, in: u64, group: u64, engine: bool) u64 {
    if (!engine) return quantizedBytes(out, in, group);
    const side = 2 * out * (in / group);
    return mlx.engine.poolBytes(out * in * QUANT_BITS / 8) + 2 * mlx.engine.poolBytes(side);
}

/// `raw` (a bf16 `[out, in]` matrix) as evaluated affine 8-bit codes of `group`; the caller owns `raw` and the result.
pub fn requantize(raw: mlx.mlx_array, group: u32, s: mlx.mlx_stream) !dflash.DflashLinear {
    var q = try dflash.quantizeDense(raw, QUANT_BITS, group, s);
    errdefer q.deinit();
    for ([_]mlx.mlx_array{ q.w, q.scales, q.biases }) |a| try mlx.check(mlx.mlx_array_eval(a));
    return q;
}

/// `x` through the transposed codes of `q`.
pub fn quantizedMatmul(out: *mlx.mlx_array, x: mlx.mlx_array, q: dflash.DflashLinear, s: mlx.mlx_stream) c_int {
    return mlx.mlx_quantized_matmul(out, x, q.w, q.scales, q.biases, true, mlx.mlx_optional_int.some(@intCast(q.group_size)), mlx.mlx_optional_int.some(@intCast(q.bits)), "affine", s);
}

/// A safetensors header entry read as a matrix: its dtype and `[out, in]`; null for any other rank or malformed entry.
pub const HeaderMatrix = struct { bf16: bool, dims: [2]u64 };

pub fn headerMatrix(entry: std.json.ObjectMap) ?HeaderMatrix {
    const dtype = entry.get("dtype") orelse return null;
    const shape = entry.get("shape") orelse return null;
    if (dtype != .string or shape != .array or shape.array.items.len != 2) return null;
    var dims: [2]u64 = undefined;
    for (shape.array.items, &dims) |item, *d| {
        if (item != .integer or item.integer < 0) return null;
        d.* = @intCast(item.integer);
    }
    return .{ .bf16 = std.mem.eql(u8, dtype.string, "BF16"), .dims = dims };
}

// ── Test helpers shared by the requantized-tower checks (compiled only into tests) ──

/// `[1]`-valued tensor `base + scale * U(-1, 1)` as bf16 under `name` in `map`.
pub fn putRandomBf16(allocator: std.mem.Allocator, map: *std.StringHashMap(mlx.mlx_array), name: []const u8, shape: []const c_int, seed: u64, scale: f32, base: f32) !void {
    var n: usize = 1;
    for (shape) |d| n *= @intCast(d);
    const data = try allocator.alloc(f32, n);
    defer allocator.free(data);
    var prng = std.Random.DefaultPrng.init(seed);
    for (data) |*x| x.* = base + scale * (prng.random().float(f32) * 2 - 1);
    const f = try mlx.newData(data.ptr, shape, .float32);
    defer _ = mlx.mlx_array_free(f);
    var b = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(b);
    const cpu = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(cpu);
    try mlx.check(mlx.mlx_astype(&b, f, .bfloat16, cpu));
    try mlx.check(mlx.mlx_array_eval(b));
    try map.ensureUnusedCapacity(1);
    map.putAssumeCapacity(try allocator.dupe(u8, name), b);
}

pub const Gap = struct { cos: f64, max_abs: f64, rel_rms: f64 };

/// How far `got` is from `want`: cosine, largest absolute difference and ||got - want|| / ||want||, in f64 on the host.
pub fn gap(got: mlx.mlx_array, want: mlx.mlx_array, s: mlx.mlx_stream) !Gap {
    var f: [2]mlx.mlx_array = .{ mlx.mlx_array_new(), mlx.mlx_array_new() };
    defer for (f) |x| {
        _ = mlx.mlx_array_free(x);
    };
    try mlx.check(mlx.mlx_astype(&f[0], got, .float32, s));
    try mlx.check(mlx.mlx_astype(&f[1], want, .float32, s));
    try mlx.check(mlx.mlx_array_eval(f[0]));
    try mlx.check(mlx.mlx_array_eval(f[1]));
    const n = mlx.mlx_array_size(f[0]);
    const a = mlx.mlx_array_data_float32(f[0]).?[0..n];
    const b = mlx.mlx_array_data_float32(f[1]).?[0..n];
    var ab: f64 = 0;
    var aa: f64 = 0;
    var bb: f64 = 0;
    var dd: f64 = 0;
    var mx: f64 = 0;
    for (a, b) |x, y| {
        const dx: f64 = x;
        const dy: f64 = y;
        ab += dx * dy;
        aa += dx * dx;
        bb += dy * dy;
        dd += (dx - dy) * (dx - dy);
        mx = @max(mx, @abs(dx - dy));
    }
    return .{ .cos = ab / @sqrt(aa * bb), .max_abs = mx, .rel_rms = @sqrt(dd / bb) };
}

pub fn median(xs: []f64) f64 {
    std.mem.sort(f64, xs, {}, std.sort.asc(f64));
    return xs[xs.len / 2];
}

/// tests/fixtures/house.jpeg as interleaved RGB; SkipZigTest when the file is not found from the working directory.
pub const House = struct { rgb: []u8, w: u32, h: u32 };

pub fn loadHouse(allocator: std.mem.Allocator, io: std.Io) !House {
    const stb = @import("stb");
    const jpeg = std.Io.Dir.cwd().readFileAlloc(io, "tests/fixtures/house.jpeg", allocator, .limited(1 << 24)) catch return error.SkipZigTest;
    defer allocator.free(jpeg);
    var w: c_int = 0;
    var h: c_int = 0;
    var ch: c_int = 0;
    const rgba = stb.stbi_load_from_memory(jpeg.ptr, @intCast(jpeg.len), &w, &h, &ch, 4) orelse return error.SkipZigTest;
    defer stb.stbi_image_free(rgba);
    const px: usize = @as(usize, @intCast(w)) * @as(usize, @intCast(h));
    const rgb = try allocator.alloc(u8, px * 3);
    for (0..px) |i| @memcpy(rgb[i * 3 ..][0..3], rgba[i * 4 ..][0..3]);
    return .{ .rgb = rgb, .w = @intCast(w), .h = @intCast(h) };
}
