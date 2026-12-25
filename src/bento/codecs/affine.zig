//! Pure-Zig SIMD affine quantization and dequantization, bit-for-bit identical to MLX's
//! CPU `mlx_quantize(..., "affine")` and `mlx_dequantize(..., "affine")` implementations.
//!
//! Supports `bits ∈ {2, 3, 4, 5, 6, 8}` and `group_size ∈ {32, 64, 128}` with packed `u32`
//! codewords and BF16 `scales` / `biases`, zero MLX dependencies.
const std = @import("std");
const pool_mod = @import("../core/pool.zig");
const source = @import("../core/source.zig");
const st = @import("../core/safetensors.zig");
const types = @import("types.zig");

pub const AffineTriple = types.affine.AffineTriple;
pub const Error = types.affine.Error;

const Vec4 = @Vector(4, f32);
const Vec4U32 = @Vector(4, u32);

pub const Quantized = types.affine.Quantized;
pub const bf16ToF32 = types.affine.bf16ToF32;
pub const bf16FromF32 = types.affine.bf16FromF32;

inline fn bf16VecToF32(src: *const [4]u16) Vec4 {
    const raw: @Vector(4, u16) = src.*;
    const wide: Vec4U32 = @as(Vec4U32, raw) << @as(@Vector(4, u5), @splat(16));
    return @bitCast(wide);
}

/// Exact IEEE-754 round-to-nearest-even (`std::rint` / `frintn`), matching C++ `std::rint`.
pub inline fn rintF32(x: f32) f32 {
    const two23: f32 = 8388608.0; // 2^23
    const bits: u32 = @bitCast(x);
    const abs_x: f32 = @bitCast(bits & 0x7FFF_FFFF);
    if (!(abs_x < two23)) return x;
    const magic: f32 = @bitCast((bits & 0x8000_0000) | @as(u32, @bitCast(two23)));
    return (x + magic) - magic;
}

inline fn rintF32Vec(x: Vec4) Vec4 {
    const two23: Vec4 = @splat(8388608.0);
    const sign_mask: Vec4U32 = @splat(0x8000_0000);
    const abs_mask: Vec4U32 = @splat(0x7FFF_FFFF);
    const bits: Vec4U32 = @bitCast(x);
    const abs_x: Vec4 = @bitCast(bits & abs_mask);
    const magic: Vec4 = @bitCast((bits & sign_mask) | @as(Vec4U32, @bitCast(two23)));
    const rounded = (x + magic) - magic;
    return @select(f32, abs_x < two23, rounded, x);
}

fn validateGeometry(rows: usize, cols: usize, bits: u32, group_size: u32) !void {
    if (rows == 0 or cols == 0) return error.EmptyTensor;
    if (bits != 2 and bits != 3 and bits != 4 and bits != 5 and bits != 6 and bits != 8) return error.GeometryUnsupported;
    if (group_size != 32 and group_size != 64 and group_size != 128) return error.GeometryUnsupported;
    if (cols % group_size != 0 or (cols * bits) % 32 != 0) return error.GeometryUnsupported;
}

inline fn packGroupBits(comptime bits: u32, q: []const u8, out_bytes: []u8) void {
    switch (bits) {
        2 => {
            var j: usize = 0;
            var qi: usize = 0;
            while (qi < q.len) : ({
                qi += 16;
                j += 4;
            }) {
                var w: u32 = 0;
                inline for (0..16) |k| {
                    w |= @as(u32, q[qi + k]) << @as(u5, @intCast(k * 2));
                }
                std.mem.writeInt(u32, out_bytes[j..][0..4], w, .little);
            }
        },
        3 => {
            var j: usize = 0;
            var qi: usize = 0;
            while (qi < q.len) : ({
                qi += 8;
                j += 3;
            }) {
                var w: u32 = 0;
                inline for (0..8) |k| {
                    w |= @as(u32, q[qi + k]) << @as(u5, @intCast(k * 3));
                }
                out_bytes[j] = @truncate(w);
                out_bytes[j + 1] = @truncate(w >> 8);
                out_bytes[j + 2] = @truncate(w >> 16);
            }
        },
        4 => {
            var j: usize = 0;
            var qi: usize = 0;
            while (qi < q.len) : ({
                qi += 8;
                j += 4;
            }) {
                var w: u32 = 0;
                inline for (0..8) |k| {
                    w |= @as(u32, q[qi + k]) << @as(u5, @intCast(k * 4));
                }
                std.mem.writeInt(u32, out_bytes[j..][0..4], w, .little);
            }
        },
        5 => {
            var j: usize = 0;
            var qi: usize = 0;
            while (qi < q.len) : ({
                qi += 8;
                j += 5;
            }) {
                var w: u64 = 0;
                inline for (0..8) |k| {
                    w |= @as(u64, q[qi + k]) << @as(u6, @intCast(k * 5));
                }
                out_bytes[j] = @truncate(w);
                out_bytes[j + 1] = @truncate(w >> 8);
                out_bytes[j + 2] = @truncate(w >> 16);
                out_bytes[j + 3] = @truncate(w >> 24);
                out_bytes[j + 4] = @truncate(w >> 32);
            }
        },
        6 => {
            var j: usize = 0;
            var qi: usize = 0;
            while (qi < q.len) : ({
                qi += 4;
                j += 3;
            }) {
                var w: u32 = 0;
                inline for (0..4) |k| {
                    w |= @as(u32, q[qi + k]) << @as(u5, @intCast(k * 6));
                }
                out_bytes[j] = @truncate(w);
                out_bytes[j + 1] = @truncate(w >> 8);
                out_bytes[j + 2] = @truncate(w >> 16);
            }
        },
        8 => {
            @memcpy(out_bytes[0..q.len], q);
        },
        else => unreachable,
    }
}

fn quantizeGroupsRange(
    comptime InputT: type,
    comptime bits: u32,
    comptime group_size: u32,
    src: []const InputT,
    out_bytes: []u8,
    scales: []u16,
    biases: []u16,
    g_start: usize,
    g_end: usize,
) void {
    const n_bins: f32 = @floatFromInt((@as(u32, 1) << @intCast(bits)) - 1);
    const eps: f32 = 1e-7;
    const zero_v: Vec4 = @splat(0.0);
    const bins_v: Vec4 = @splat(n_bins);
    const group_out_bytes: usize = group_size * bits / 8;

    var vals: [group_size]f32 = undefined;
    var q_buf: [group_size]u8 = undefined;

    for (g_start..g_end) |g| {
        const base = g * group_size;
        var min_v: Vec4 = @splat(std.math.inf(f32));
        var max_v: Vec4 = @splat(-std.math.inf(f32));

        var j: usize = 0;
        while (j < group_size) : (j += 4) {
            const v: Vec4 = if (InputT == u16)
                bf16VecToF32(src[base + j ..][0..4])
            else
                src[base + j ..][0..4].*;
            vals[j..][0..4].* = v;
            min_v = @min(min_v, v);
            max_v = @max(max_v, v);
        }

        const w_min = @reduce(.Min, min_v);
        const w_max = @reduce(.Max, max_v);
        const bounds_finite = std.math.isFinite(w_min) and std.math.isFinite(w_max) and w_min <= w_max;
        var scale: f32 = eps;
        var bias: f32 = 0.0;
        if (bounds_finite) {
            const raw_range = w_max - w_min;
            const span = if (std.math.isFinite(raw_range)) raw_range / n_bins else (w_max / n_bins - w_min / n_bins);
            scale = @max(span, eps);
            const mask = @abs(w_min) > @abs(w_max);
            if (!mask) scale = -scale;

            const edge: f32 = if (mask) w_min else w_max;
            const q0 = rintF32(edge / scale);
            if (q0 != 0.0) {
                bias = edge;
                if (std.math.isFinite(q0)) {
                    const refined = edge / q0;
                    if (std.math.isFinite(refined) and refined != 0.0) {
                        scale = refined;
                    }
                }
            }
        }

        const bf16_max: f32 = @bitCast(@as(u32, 0x7F7F_0000));
        const max_scale: f32 = comptime blk: {
            var b = bf16FromF32(std.math.floatMax(f32) / n_bins);
            if (!std.math.isFinite(bf16ToF32(b) * n_bins)) b -= 1;
            break :blk @min(bf16_max, bf16ToF32(b));
        };
        scale = std.math.clamp(scale, -max_scale, max_scale);
        bias = std.math.clamp(bias, -bf16_max, bf16_max);

        const scale_v: Vec4 = @splat(scale);
        const bias_v: Vec4 = @splat(bias);
        const inf_v: Vec4 = @splat(std.math.inf(f32));
        j = 0;
        while (j < group_size) : (j += 4) {
            const v: Vec4 = vals[j..][0..4].*;
            const diff = v - bias_v;
            const diff_fin = @abs(diff) < inf_v;
            // Exact vector division preserves 0-ULP parity with MLX's `(w_el - bias) / scale`.
            const ratio = @select(f32, diff_fin, diff / scale_v, v / scale_v - bias_v / scale_v);
            const ratio_fin = @abs(ratio) < inf_v;
            const safe_ratio = @select(f32, ratio_fin, ratio, zero_v);
            const qf = @min(@max(rintF32Vec(safe_ratio), zero_v), bins_v);
            const qi: @Vector(4, u32) = @intFromFloat(qf);
            inline for (0..4) |k| q_buf[j + k] = @truncate(qi[k]);
        }

        packGroupBits(bits, &q_buf, out_bytes[g * group_out_bytes ..][0..group_out_bytes]);
        scales[g] = bf16FromF32(scale);
        biases[g] = bf16FromF32(bias);
    }
}

fn dispatchQuantizeGroups(
    comptime InputT: type,
    bits: u32,
    group_size: u32,
    src: []const InputT,
    out_bytes: []u8,
    scales: []u16,
    biases: []u16,
    g_start: usize,
    g_end: usize,
) void {
    switch (bits) {
        2 => switch (group_size) {
            32 => quantizeGroupsRange(InputT, 2, 32, src, out_bytes, scales, biases, g_start, g_end),
            64 => quantizeGroupsRange(InputT, 2, 64, src, out_bytes, scales, biases, g_start, g_end),
            128 => quantizeGroupsRange(InputT, 2, 128, src, out_bytes, scales, biases, g_start, g_end),
            else => unreachable,
        },
        3 => switch (group_size) {
            32 => quantizeGroupsRange(InputT, 3, 32, src, out_bytes, scales, biases, g_start, g_end),
            64 => quantizeGroupsRange(InputT, 3, 64, src, out_bytes, scales, biases, g_start, g_end),
            128 => quantizeGroupsRange(InputT, 3, 128, src, out_bytes, scales, biases, g_start, g_end),
            else => unreachable,
        },
        4 => switch (group_size) {
            32 => quantizeGroupsRange(InputT, 4, 32, src, out_bytes, scales, biases, g_start, g_end),
            64 => quantizeGroupsRange(InputT, 4, 64, src, out_bytes, scales, biases, g_start, g_end),
            128 => quantizeGroupsRange(InputT, 4, 128, src, out_bytes, scales, biases, g_start, g_end),
            else => unreachable,
        },
        5 => switch (group_size) {
            32 => quantizeGroupsRange(InputT, 5, 32, src, out_bytes, scales, biases, g_start, g_end),
            64 => quantizeGroupsRange(InputT, 5, 64, src, out_bytes, scales, biases, g_start, g_end),
            128 => quantizeGroupsRange(InputT, 5, 128, src, out_bytes, scales, biases, g_start, g_end),
            else => unreachable,
        },
        6 => switch (group_size) {
            32 => quantizeGroupsRange(InputT, 6, 32, src, out_bytes, scales, biases, g_start, g_end),
            64 => quantizeGroupsRange(InputT, 6, 64, src, out_bytes, scales, biases, g_start, g_end),
            128 => quantizeGroupsRange(InputT, 6, 128, src, out_bytes, scales, biases, g_start, g_end),
            else => unreachable,
        },
        8 => switch (group_size) {
            32 => quantizeGroupsRange(InputT, 8, 32, src, out_bytes, scales, biases, g_start, g_end),
            64 => quantizeGroupsRange(InputT, 8, 64, src, out_bytes, scales, biases, g_start, g_end),
            128 => quantizeGroupsRange(InputT, 8, 128, src, out_bytes, scales, biases, g_start, g_end),
            else => unreachable,
        },
        else => unreachable,
    }
}

fn quantizeImpl(
    comptime InputT: type,
    allocator: std.mem.Allocator,
    src: []const InputT,
    rows: usize,
    cols: usize,
    bits: u32,
    group_size: u32,
    pool: ?*pool_mod.Pool,
) !Quantized {
    try validateGeometry(rows, cols, bits, group_size);
    if (src.len != rows * cols) return error.ShapeMismatch;

    const w_cols = cols * bits / 32;
    const s_cols = cols / group_size;
    const n_groups = rows * s_cols;

    const weight = try allocator.alloc(u32, rows * w_cols);
    errdefer allocator.free(weight);
    const scales = try allocator.alloc(u16, n_groups);
    errdefer allocator.free(scales);
    const biases = try allocator.alloc(u16, n_groups);
    errdefer allocator.free(biases);

    const out_bytes = std.mem.sliceAsBytes(weight);
    if (pool != null and n_groups >= 256) {
        const Ctx = struct {
            src: []const InputT,
            out_bytes: []u8,
            scales: []u16,
            biases: []u16,
            bits: u32,
            group_size: u32,
            n_groups: usize,
            chunk: usize,
            fn run(self: *const @This(), i: usize) void {
                const g0 = i * self.chunk;
                const g1 = @min(self.n_groups, g0 + self.chunk);
                dispatchQuantizeGroups(InputT, self.bits, self.group_size, self.src, self.out_bytes, self.scales, self.biases, g0, g1);
            }
        };
        const chunk: usize = 64;
        const tasks = (n_groups + chunk - 1) / chunk;
        var ctx = Ctx{
            .src = src,
            .out_bytes = out_bytes,
            .scales = scales,
            .biases = biases,
            .bits = bits,
            .group_size = group_size,
            .n_groups = n_groups,
            .chunk = chunk,
        };
        pool.?.run(tasks, &ctx, Ctx.run);
    } else {
        dispatchQuantizeGroups(InputT, bits, group_size, src, out_bytes, scales, biases, 0, n_groups);
    }

    return .{
        .weight = weight,
        .scales = scales,
        .biases = biases,
        .rows = rows,
        .w_cols = w_cols,
        .s_cols = s_cols,
    };
}

/// Affine-quantizes row-major BF16 `[rows, cols]` into packed `u32` + BF16 `scales`/`biases`.
pub fn quantizeBf16(
    allocator: std.mem.Allocator,
    raw_bf16: []const u16,
    rows: usize,
    cols: usize,
    bits: u32,
    group_size: u32,
    pool: ?*pool_mod.Pool,
) !Quantized {
    return quantizeImpl(u16, allocator, raw_bf16, rows, cols, bits, group_size, pool);
}

/// Affine-quantizes row-major F32 `[rows, cols]` into packed `u32` + BF16 `scales`/`biases`.
pub fn quantizeF32(
    allocator: std.mem.Allocator,
    raw_f32: []const f32,
    rows: usize,
    cols: usize,
    bits: u32,
    group_size: u32,
    pool: ?*pool_mod.Pool,
) Error!Quantized {
    return quantizeImpl(f32, allocator, raw_f32, rows, cols, bits, group_size, pool);
}

inline fn unpackGroupBits(comptime bits: u32, in_bytes: []const u8, q: []u8) void {
    switch (bits) {
        2 => {
            var j: usize = 0;
            var qi: usize = 0;
            while (qi < q.len) : ({
                qi += 16;
                j += 4;
            }) {
                const w = std.mem.readInt(u32, in_bytes[j..][0..4], .little);
                inline for (0..16) |k| q[qi + k] = @truncate((w >> @as(u5, @intCast(k * 2))) & 0x3);
            }
        },
        3 => {
            var j: usize = 0;
            var qi: usize = 0;
            while (qi < q.len) : ({
                qi += 8;
                j += 3;
            }) {
                const w: u32 = @as(u32, in_bytes[j]) | (@as(u32, in_bytes[j + 1]) << 8) | (@as(u32, in_bytes[j + 2]) << 16);
                inline for (0..8) |k| q[qi + k] = @truncate((w >> @as(u5, @intCast(k * 3))) & 0x7);
            }
        },
        4 => {
            var j: usize = 0;
            var qi: usize = 0;
            while (qi < q.len) : ({
                qi += 8;
                j += 4;
            }) {
                const w = std.mem.readInt(u32, in_bytes[j..][0..4], .little);
                inline for (0..8) |k| q[qi + k] = @truncate((w >> @as(u5, @intCast(k * 4))) & 0xF);
            }
        },
        5 => {
            var j: usize = 0;
            var qi: usize = 0;
            while (qi < q.len) : ({
                qi += 8;
                j += 5;
            }) {
                const w: u64 = @as(u64, in_bytes[j]) |
                    (@as(u64, in_bytes[j + 1]) << 8) |
                    (@as(u64, in_bytes[j + 2]) << 16) |
                    (@as(u64, in_bytes[j + 3]) << 24) |
                    (@as(u64, in_bytes[j + 4]) << 32);
                inline for (0..8) |k| q[qi + k] = @truncate((w >> @as(u6, @intCast(k * 5))) & 0x1F);
            }
        },
        6 => {
            var j: usize = 0;
            var qi: usize = 0;
            while (qi < q.len) : ({
                qi += 4;
                j += 3;
            }) {
                const w: u32 = @as(u32, in_bytes[j]) | (@as(u32, in_bytes[j + 1]) << 8) | (@as(u32, in_bytes[j + 2]) << 16);
                inline for (0..4) |k| q[qi + k] = @truncate((w >> @as(u5, @intCast(k * 6))) & 0x3F);
            }
        },
        8 => {
            @memcpy(q, in_bytes[0..q.len]);
        },
        else => unreachable,
    }
}

fn dequantizeGroups(
    comptime bits: u32,
    comptime group_size: u32,
    weight_bytes: []const u8,
    scales: []const u16,
    biases: []const u16,
    dst: []f32,
) void {
    const group_in_bytes: usize = group_size * bits / 8;
    const n_groups = scales.len;
    var q_buf: [group_size]u8 = undefined;
    for (0..n_groups) |g| {
        const s_v: Vec4 = @splat(bf16ToF32(scales[g]));
        const b_v: Vec4 = @splat(bf16ToF32(biases[g]));
        unpackGroupBits(bits, weight_bytes[g * group_in_bytes ..][0..group_in_bytes], &q_buf);
        const out_g = dst[g * group_size ..][0..group_size];
        var j: usize = 0;
        while (j < group_size) : (j += 4) {
            const qv: @Vector(4, u32) = .{ q_buf[j], q_buf[j + 1], q_buf[j + 2], q_buf[j + 3] };
            const qf: Vec4 = @floatFromInt(qv);
            out_g[j..][0..4].* = qf * s_v + b_v;
        }
    }
}

/// Dequantizes packed affine `weight` `[rows, cols * bits / 32]` + BF16 `scales`/`biases`
/// `[rows, cols / group_size]` into row-major F32 `dst` `[rows, cols]`.
pub fn dequantizeToF32(
    weight: []const u32,
    scales: []const u16,
    biases: []const u16,
    rows: usize,
    cols: usize,
    bits: u32,
    group_size: u32,
    dst: []f32,
) Error!void {
    try validateGeometry(rows, cols, bits, group_size);
    const w_cols = cols * bits / 32;
    const s_cols = cols / group_size;
    if (weight.len != rows * w_cols or scales.len != rows * s_cols or biases.len != rows * s_cols or dst.len != rows * cols) {
        return error.ShapeMismatch;
    }
    const wb = std.mem.sliceAsBytes(weight);
    switch (bits) {
        2 => switch (group_size) {
            32 => dequantizeGroups(2, 32, wb, scales, biases, dst),
            64 => dequantizeGroups(2, 64, wb, scales, biases, dst),
            128 => dequantizeGroups(2, 128, wb, scales, biases, dst),
            else => unreachable,
        },
        3 => switch (group_size) {
            32 => dequantizeGroups(3, 32, wb, scales, biases, dst),
            64 => dequantizeGroups(3, 64, wb, scales, biases, dst),
            128 => dequantizeGroups(3, 128, wb, scales, biases, dst),
            else => unreachable,
        },
        4 => switch (group_size) {
            32 => dequantizeGroups(4, 32, wb, scales, biases, dst),
            64 => dequantizeGroups(4, 64, wb, scales, biases, dst),
            128 => dequantizeGroups(4, 128, wb, scales, biases, dst),
            else => unreachable,
        },
        5 => switch (group_size) {
            32 => dequantizeGroups(5, 32, wb, scales, biases, dst),
            64 => dequantizeGroups(5, 64, wb, scales, biases, dst),
            128 => dequantizeGroups(5, 128, wb, scales, biases, dst),
            else => unreachable,
        },
        6 => switch (group_size) {
            32 => dequantizeGroups(6, 32, wb, scales, biases, dst),
            64 => dequantizeGroups(6, 64, wb, scales, biases, dst),
            128 => dequantizeGroups(6, 128, wb, scales, biases, dst),
            else => unreachable,
        },
        8 => switch (group_size) {
            32 => dequantizeGroups(8, 32, wb, scales, biases, dst),
            64 => dequantizeGroups(8, 64, wb, scales, biases, dst),
            128 => dequantizeGroups(8, 128, wb, scales, biases, dst),
            else => unreachable,
        },
        else => unreachable,
    }
}

const testing = std.testing;

test "affine: rintF32 and rintF32Vec match IEEE-754 round-to-nearest-even" {
    const cases = [_][2]f32{
        .{ 0.0, 0.0 },
        .{ -0.0, -0.0 },
        .{ 0.5, 0.0 },
        .{ 1.5, 2.0 },
        .{ 2.5, 2.0 },
        .{ 3.5, 4.0 },
        .{ -0.5, 0.0 },
        .{ -1.5, -2.0 },
        .{ -2.5, -2.0 },
        .{ 127.499, 127.0 },
        .{ 127.5, 128.0 },
        .{ 1.0e7, 1.0e7 },
        .{ -1.0e7, -1.0e7 },
    };
    for (cases) |c| {
        try testing.expectEqual(c[1], rintF32(c[0]));
        const v = rintF32Vec(@splat(c[0]));
        try testing.expectEqual(c[1], v[0]);
    }
}

test "affine: round-trip accuracy and packing across all supported bits and group sizes" {
    const a = testing.allocator;
    const rows: usize = 8;
    const cols: usize = 128;
    const src = try a.alloc(f32, rows * cols);
    defer a.free(src);
    for (src, 0..) |*v, i| {
        const x: f32 = @floatFromInt(@as(i32, @intCast(i % 97)) - 48);
        v.* = x * 0.03125;
    }

    const bit_list = [_]u32{ 2, 3, 4, 5, 6, 8 };
    const gs_list = [_]u32{ 32, 64, 128 };
    const dst = try a.alloc(f32, rows * cols);
    defer a.free(dst);

    for (bit_list) |bits| {
        const tol: f32 = if (bits >= 8) 0.02 else if (bits >= 6) 0.06 else if (bits >= 4) 0.25 else 0.75;
        for (gs_list) |gs| {
            var q = try quantizeF32(a, src, rows, cols, bits, gs, null);
            defer q.deinit(a);
            try dequantizeToF32(q.weight, q.scales, q.biases, rows, cols, bits, gs, dst);
            var max_err: f32 = 0;
            for (src, dst) |s, d| max_err = @max(max_err, @abs(s - d));
            try testing.expect(max_err <= tol);
        }
    }
}

test "affine: constant zero and non-zero constant groups stay finite" {
    const a = testing.allocator;
    var zeros: [64]u16 = @splat(0);
    var q0 = try quantizeBf16(a, &zeros, 1, 64, 4, 64, null);
    defer q0.deinit(a);
    var out0: [64]f32 = undefined;
    try dequantizeToF32(q0.weight, q0.scales, q0.biases, 1, 64, 4, 64, &out0);
    for (out0) |v| try testing.expectEqual(@as(f32, 0.0), v);

    var ones: [64]u16 = @splat(bf16FromF32(2.0));
    var q1 = try quantizeBf16(a, &ones, 1, 64, 8, 64, null);
    defer q1.deinit(a);
    var out1: [64]f32 = undefined;
    try dequantizeToF32(q1.weight, q1.scales, q1.biases, 1, 64, 8, 64, &out1);
    for (out1) |v| try testing.expectApproxEqAbs(@as(f32, 2.0), v, 1e-2);
}

test "splithunt3: encoder affine quantizeF32/quantizeBf16 must guard 2^110 zero-scale, +-2^127 range overflow, and NaN (KvAffine.lean parity with #1121)" {
    const a = testing.allocator;
    const gs: usize = 64;
    const cols: usize = 3 * gs;
    var src_f32: [cols]f32 = undefined;
    // Group 0: constant 2^110 -> edge / (-eps) overflows to -Inf -> scale = edge / -Inf = -0.0 (violates scale_nonzero, 0/0=NaN)!
    const huge_const: f32 = std.math.ldexp(@as(f32, 1.0), 110);
    for (0..gs) |i| src_f32[i] = huge_const;
    // Group 1: alternating +-2^127 (both exact BF16) -> w_max - w_min overflows to +Inf -> scale = -Inf -> deq NaN/-Inf!
    const max_ext: f32 = std.math.ldexp(@as(f32, 1.0), 127);
    for (gs..2 * gs) |i| src_f32[i] = if (i % 2 == 0) -max_ext else max_ext;
    // Group 2: all NaN -> scales[2] = NaN, biases[2] = -Inf!
    for (2 * gs..3 * gs) |i| src_f32[i] = std.math.nan(f32);

    var q_f32 = try quantizeF32(a, &src_f32, 1, cols, 4, gs, null);
    defer q_f32.deinit(a);
    for (0..3) |g| {
        const sc = bf16ToF32(q_f32.scales[g]);
        const bi = bf16ToF32(q_f32.biases[g]);
        try testing.expect(std.math.isFinite(sc) and sc != 0.0);
        try testing.expect(std.math.isFinite(bi));
    }
    var out_f32: [cols]f32 = undefined;
    try dequantizeToF32(q_f32.weight, q_f32.scales, q_f32.biases, 1, cols, 4, gs, &out_f32);
    for (out_f32) |v| try testing.expect(std.math.isFinite(v));

    var src_bf16: [cols]u16 = undefined;
    for (src_f32, 0..) |v, i| src_bf16[i] = bf16FromF32(v);
    var q_bf16 = try quantizeBf16(a, &src_bf16, 1, cols, 4, gs, null);
    defer q_bf16.deinit(a);
    for (0..3) |g| {
        const sc = bf16ToF32(q_bf16.scales[g]);
        const bi = bf16ToF32(q_bf16.biases[g]);
        try testing.expect(std.math.isFinite(sc) and sc != 0.0);
        try testing.expect(std.math.isFinite(bi));
    }
    var out_bf16: [cols]f32 = undefined;
    try dequantizeToF32(q_bf16.weight, q_bf16.scales, q_bf16.biases, 1, cols, 4, gs, &out_bf16);
    for (out_bf16) |v| try testing.expect(std.math.isFinite(v));
}

pub fn quantizeAffineBf16(
    allocator: std.mem.Allocator,
    raw_bf16: []const u16,
    rows: usize,
    cols: usize,
    bits: u32,
    group_size: u32,
) Error!AffineTriple {
    if (rows == 0 or cols == 0) return error.EmptyTensor;
    if (raw_bf16.len != rows * cols) return error.ShapeMismatch;
    if (bits != 2 and bits != 3 and bits != 4 and bits != 5 and bits != 6 and bits != 8) return error.GeometryUnsupported;
    if (group_size != 32 and group_size != 64 and group_size != 128) return error.GeometryUnsupported;
    if (cols % group_size != 0 or (cols * bits) % 32 != 0) return error.GeometryUnsupported;
    if (!source.isBf16SliceFinite(raw_bf16)) return error.NonFiniteSourceWeight;

    var q = try quantizeBf16(allocator, raw_bf16, rows, cols, bits, group_size, null);
    errdefer q.deinit(allocator);
    if (!source.isBf16SliceFinite(q.scales) or !source.isBf16SliceFinite(q.biases)) return error.NonFiniteAffineGrid;
    return .{
        .weight = q.weight,
        .scales = q.scales,
        .biases = q.biases,
        .rows = q.rows,
        .w_cols = q.w_cols,
        .s_cols = q.s_cols,
    };
}

test "source: trunk affine quantization matches mlx_quantize bit for bit" {
    const t = std.testing;
    var file = try st.parse(t.allocator, st.sources);
    defer file.deinit(t.allocator);

    const bf16_raw = st.slice(u16, file.tensors.get("bf16.raw").?);
    const Case = struct { prefix: []const u8, bits: u32, gs: u32 };
    const cases = [_]Case{
        .{ .prefix = "affine_q8_g64", .bits = 8, .gs = 64 },
        .{ .prefix = "affine_q6_g128", .bits = 6, .gs = 128 },
        .{ .prefix = "affine_q4_g64", .bits = 4, .gs = 64 },
    };
    for (cases) |c| {
        var triple = try quantizeAffineBf16(t.allocator, bf16_raw, 32, 128, c.bits, c.gs);
        defer triple.deinit(t.allocator);
        var kbuf: [64]u8 = undefined;
        const want_w = st.slice(u32, file.tensors.get(try std.fmt.bufPrint(&kbuf, "{s}.weight", .{c.prefix})).?);
        const want_s = st.slice(u16, file.tensors.get(try std.fmt.bufPrint(&kbuf, "{s}.scales", .{c.prefix})).?);
        const want_b = st.slice(u16, file.tensors.get(try std.fmt.bufPrint(&kbuf, "{s}.biases", .{c.prefix})).?);
        try t.expectEqualSlices(u32, want_w, triple.weight);
        try t.expectEqualSlices(u16, want_s, triple.scales);
        try t.expectEqualSlices(u16, want_b, triple.biases);
    }
}

test "source: affine finite F32 inputs near floatMax stay finite in BF16 scales, biases, and dequantization" {
    const a = testing.allocator;
    const gs: usize = 64;
    const cols: usize = 3 * gs;
    var src: [cols]f32 = undefined;
    // Group 0: constant +floatMax(f32) (> bf16_max = 3.38953139e38).
    for (0..gs) |i| src[i] = std.math.floatMax(f32);
    // Group 1: constant -floatMax(f32).
    for (gs..2 * gs) |i| src[i] = -std.math.floatMax(f32);
    // Group 2: alternating +-floatMax(f32).
    for (2 * gs..3 * gs) |i| src[i] = if (i % 2 == 0) -std.math.floatMax(f32) else std.math.floatMax(f32);

    var q = try quantizeF32(a, &src, 1, cols, 4, gs, null);
    defer q.deinit(a);
    for (0..3) |g| {
        const sc = bf16ToF32(q.scales[g]);
        const bi = bf16ToF32(q.biases[g]);
        try testing.expect(std.math.isFinite(sc) and sc != 0.0);
        try testing.expect(std.math.isFinite(bi));
    }
    var out: [cols]f32 = undefined;
    try dequantizeToF32(q.weight, q.scales, q.biases, 1, cols, 4, gs, &out);
    for (out) |v| try testing.expect(std.math.isFinite(v));
}
