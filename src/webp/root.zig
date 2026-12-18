//! Pure-Zig WebP decoder library root and test root (`test-host-webp`).
//!
//! Supports simple lossy (`VP8 `), simple lossless (`VP8L`), extended (`VP8X` + `ALPH`,
//! skipping metadata chunks `ICCP`/`EXIF`/`XMP `), and animated (`ANIM`/`ANMF` first-frame).
const std = @import("std");
pub const limits = @import("limits.zig");
pub const riff = @import("riff.zig");
pub const vp8 = @import("vp8.zig");
pub const vp8l = @import("vp8l.zig");
pub const alpha = @import("alpha.zig");
pub const anim = @import("anim.zig");

pub const Error = limits.Error;
pub const Format = limits.Format;
pub const ImageInfo = limits.ImageInfo;
pub const Dims = limits.Dims;
pub const PixelFormat = limits.PixelFormat;

/// Parse WebP container header dimensions and alpha/animation flags without allocating.
pub fn getInfo(data: []const u8) Error!ImageInfo {
    return riff.getInfo(data);
}

/// Decode a WebP image into caller-allocated straight RGB bytes (`out.len >= w * h * 3`).
pub fn decodeRgbInto(allocator: std.mem.Allocator, data: []const u8, out: []u8) Error!Dims {
    return decode(allocator, data, out, .rgb);
}

/// Decode a WebP image into caller-allocated RGBA bytes (`out.len >= w * h * 4`).
pub fn decodeRgbaInto(allocator: std.mem.Allocator, data: []const u8, out: []u8) Error!Dims {
    return decode(allocator, data, out, .rgba);
}

/// Decode any supported WebP container into `out` in the requested pixel format.
pub fn decode(
    allocator: std.mem.Allocator,
    data: []const u8,
    out: []u8,
    fmt: PixelFormat,
) Error!Dims {
    const container = try riff.parseContainer(data);
    const info = container.info;
    const needed = try limits.checkedOutBytes(info.width, info.height, fmt);
    if (out.len < needed) return error.BufferTooSmall;
    const dst = out[0..needed];

    if (info.is_animated) {
        try anim.decodeFirstFrame(allocator, container, dst, fmt, vp8.decode);
        return .{ .width = info.width, .height = info.height };
    }

    if (container.vp8_chunk != null and container.vp8l_chunk != null) {
        return error.InvalidHeader;
    }

    if (container.vp8l_chunk) |vp8l_chunk| {
        const dims = try vp8l.decode(allocator, vp8l_chunk, dst, fmt);
        if (dims.width != info.width or dims.height != info.height) return error.InvalidHeader;
        return dims;
    }

    if (container.vp8_chunk) |vp8_chunk| {
        const vp8_dims = try vp8.parseHeader(vp8_chunk);
        if (vp8_dims.width != info.width or vp8_dims.height != info.height) return error.InvalidHeader;
        const alpha_plane: ?[]u8 = if (fmt == .rgba) blk: {
            if (container.alph_chunk) |alph_chunk| {
                break :blk try alpha.decode(allocator, alph_chunk, info.width, info.height);
            }
            break :blk null;
        } else null;
        defer if (alpha_plane) |plane| allocator.free(plane);
        const dims = try vp8.decode(allocator, vp8_chunk, alpha_plane, dst, fmt);
        if (dims.width != info.width or dims.height != info.height) return error.InvalidHeader;
        return dims;
    }

    return error.InvalidHeader;
}

test "webp root rejects empty and truncated inputs without allocating" {
    var no_alloc = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = 0 });
    var out: [16]u8 = undefined;
    try std.testing.expect(std.meta.isError(getInfo("")));
    try std.testing.expect(std.meta.isError(getInfo("NOT_A_WEBP_FILE!")));
    try std.testing.expect(std.meta.isError(decodeRgbInto(no_alloc.allocator(), "", &out)));
    try std.testing.expect(std.meta.isError(decodeRgbaInto(no_alloc.allocator(), "RIFF\x04\x00\x00\x00WEBP", &out)));
    try std.testing.expectEqual(@as(usize, 0), no_alloc.alloc_index);
}

test {
    _ = @import("limits.zig");
    _ = @import("riff.zig");
    _ = @import("vp8_bool.zig");
    _ = @import("vp8_tables.zig");
    _ = @import("vp8_pred.zig");
    _ = @import("vp8_filter.zig");
    _ = @import("vp8_yuv.zig");
    _ = @import("vp8.zig");
    _ = @import("vp8l_huffman.zig");
    _ = @import("vp8l_transforms.zig");
    _ = @import("vp8l.zig");
    _ = @import("alpha.zig");
    _ = @import("anim.zig");
    _ = @import("abi.zig");
}
