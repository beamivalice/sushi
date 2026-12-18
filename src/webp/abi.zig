//! Caller-facing C-ABI shim for Sushi's isolated pure-Zig WebP compile unit (`webp.o`).
//!
//! Imports ONLY `std` (zero other `src/webp/` imports) so callers such as
//! `src/request_media.zig` never pull the codec implementation into their AST/Sema
//! compilation closure.
const std = @import("std");

pub const Info = struct {
    width: u32,
    height: u32,
    has_alpha: bool,
    /// True whenever the container/bitstream can carry non-opaque pixels (anything
    /// other than a simple opaque `VP8 ` chunk, e.g. `VP8L`, `VP8X`, or `ANIM`).
    can_have_alpha: bool = false,
};

pub const Dims = struct {
    width: u32,
    height: u32,
};

extern fn sushi_webp_get_info(
    data_ptr: [*]const u8,
    data_len: usize,
    out_w: *u32,
    out_h: *u32,
    out_has_alpha: *bool,
    out_can_have_alpha: *bool,
) callconv(.c) bool;

extern fn sushi_webp_decode_rgb_into(
    data_ptr: [*]const u8,
    data_len: usize,
    out_rgb: [*]u8,
    out_cap: usize,
    out_w: *u32,
    out_h: *u32,
) callconv(.c) bool;

extern fn sushi_webp_decode_rgba_into(
    data_ptr: [*]const u8,
    data_len: usize,
    out_rgba: [*]u8,
    out_cap: usize,
    out_w: *u32,
    out_h: *u32,
) callconv(.c) bool;

/// Parse WebP header dimensions and alpha presence without allocating.
pub fn getInfo(data: []const u8) ?Info {
    if (data.len == 0) return null;
    var w: u32 = 0;
    var h: u32 = 0;
    var has_alpha: bool = false;
    var can_have_alpha: bool = false;
    if (!sushi_webp_get_info(data.ptr, data.len, &w, &h, &has_alpha, &can_have_alpha)) return null;
    return .{
        .width = w,
        .height = h,
        .has_alpha = has_alpha,
        .can_have_alpha = can_have_alpha,
    };
}

/// Decode WebP image directly into a caller-allocated RGB buffer (`out.len >= w * h * 3`).
pub fn decodeRgbInto(data: []const u8, out: []u8) ?Dims {
    if (data.len == 0 or out.len == 0) return null;
    var w: u32 = 0;
    var h: u32 = 0;
    if (!sushi_webp_decode_rgb_into(data.ptr, data.len, out.ptr, out.len, &w, &h)) return null;
    return .{ .width = w, .height = h };
}

/// Decode WebP image directly into a caller-allocated RGBA buffer (`out.len >= w * h * 4`).
pub fn decodeRgbaInto(data: []const u8, out: []u8) ?Dims {
    if (data.len == 0 or out.len == 0) return null;
    var w: u32 = 0;
    var h: u32 = 0;
    if (!sushi_webp_decode_rgba_into(data.ptr, data.len, out.ptr, out.len, &w, &h)) return null;
    return .{ .width = w, .height = h };
}

test "webp abi signatures and value types match C-ABI boundary" {
    try std.testing.expectEqual(@as(usize, 0), @offsetOf(Info, "width"));
    try std.testing.expect(@TypeOf(getInfo) == fn ([]const u8) ?Info);
    try std.testing.expect(@TypeOf(decodeRgbInto) == fn ([]const u8, []u8) ?Dims);
    try std.testing.expect(@TypeOf(decodeRgbaInto) == fn ([]const u8, []u8) ?Dims);
}
