//! Lightweight types, shared state, and pure geometry/sizing helpers for `vision_common.zig`.
//!
//! Kept strictly free of `@import("vision_common.zig")` and `stb` so `host.o`, `engine.o`,
//! `shared_all.zig`, `arch/vtable.zig`, `arch/media.zig`, `model_weights.zig`, `memory_bill.zig`,
//! and `cli_flags.zig` never compile or cache-watch `src/vision_common.zig` (~61 KB).
const std = @import("std");
const shared_cell = @import("shared_cell.zig");
const mlx = @import("tensor.zig");

/// Qwen3VLImageProcessor fallbacks (processing_qwen3_vl.py:96-98). Checkpoint
/// processor metadata overrides these when present.
pub const FACTOR: u32 = 32; // patch_size(16) * merge_size(2)
pub const MIN_PIXELS: u32 = 56 * 56; // 3136
pub const MAX_PIXELS: u32 = 14 * 14 * 4 * 1280; // 1003520

pub const Resized = struct { h: u32, w: u32 };

/// Engine ceiling on the image area, whatever the checkpoint's processor declares.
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

/// Python `round()` is round-half-to-EVEN (banker's rounding).
pub fn roundHalfEven(x: f64) f64 {
    const fl = std.math.floor(x);
    const frac = x - fl;
    if (frac < 0.5) return fl;
    if (frac > 0.5) return fl + 1.0;
    return if (@mod(fl, 2.0) == 0.0) fl else fl + 1.0;
}

/// Faithful port of `_smart_resize_image`: snap each side to a multiple of `factor`,
/// then rescale into `[min_pixels, max_pixels]` preserving aspect ratio.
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

/// Resampling kernels, matching Pillow's.
pub const Filter = enum {
    bilinear,
    bicubic,
    lanczos,

    pub fn support(self: Filter) f64 {
        return switch (self) {
            .bilinear => 1.0,
            .bicubic => 2.0,
            .lanczos => 3.0,
        };
    }

    /// Triangle / Keys bicubic (a = -0.5) / Lanczos-3.
    pub fn weight(self: Filter, distance: f64) f64 {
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

    fn sinc(x: f64) f64 {
        if (x == 0.0) return 1.0;
        const px = x * std.math.pi;
        return @sin(px) / px;
    }
};

/// Number of LLM image-pad tokens an image of resized (H,W) expands to.
pub fn imageTokenCount(resized: Resized, patch: u32, merge: u32) u32 {
    const gh = resized.h / patch;
    const gw = resized.w / patch;
    return (gh / merge) * (gw / merge);
}

pub const MAX_TEMPORAL_PATCH = 8;

pub const QUANT_BITS: u32 = 8;

/// `--vision-bf16`: a tower stored bf16 stays bf16 at load instead of becoming affine 8-bit codes.
pub const SharedState = struct {
    vision_bf16: bool = false,
};
pub const state_cell = shared_cell.Shared(SharedState, "vision_common_state", .{});
pub inline fn shared() *SharedState {
    return state_cell.get();
}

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

/// Affine-quantized linear weight (packed codes, scales, biases) for vision towers.
pub const AffineLinear = struct {
    w: mlx.mlx_array,
    scales: mlx.mlx_array,
    biases: mlx.mlx_array,
    bits: u32 = 0,
    group_size: u32 = 0,

    pub fn isQuantized(self: *const AffineLinear) bool {
        return self.bits != 0;
    }

    pub fn deinit(self: *AffineLinear) void {
        _ = mlx.mlx_array_free(self.w);
        _ = mlx.mlx_array_free(self.scales);
        _ = mlx.mlx_array_free(self.biases);
    }
};

/// `x` through the transposed codes of `q`.
pub fn quantizedMatmul(out: *mlx.mlx_array, x: mlx.mlx_array, q: AffineLinear, s: mlx.mlx_stream) c_int {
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

pub const Gap = struct { cos: f64, max_abs: f64, rel_rms: f64 };
pub const House = struct { rgb: []u8, w: u32, h: u32 };
