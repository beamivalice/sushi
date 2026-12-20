//! Isolated compile-unit root for `webp.o`.
//!
//! Exports hidden C-ABI entrypoints backed by `std.heap.c_allocator` with zero
//! mutable globals and zero public dynamic-library symbol leakage.
const std = @import("std");
const root = @import("root.zig");
const abi = @import("abi.zig");

pub const sushi_unit = .webp;

pub const Info = abi.Info;
pub const Dims = abi.Dims;
pub const getInfo = abi.getInfo;
pub const decodeRgbInto = abi.decodeRgbInto;
pub const decodeRgbaInto = abi.decodeRgbaInto;

fn webpGetInfo(
    data_ptr: [*]const u8,
    data_len: usize,
    out_w: *u32,
    out_h: *u32,
    out_has_alpha: *bool,
    out_can_have_alpha: *bool,
) callconv(.c) bool {
    if (data_len == 0) return false;
    const info = root.getInfo(data_ptr[0..data_len]) catch return false;
    out_w.* = info.width;
    out_h.* = info.height;
    out_has_alpha.* = info.has_alpha;
    out_can_have_alpha.* = info.has_alpha or info.format != .vp8;
    return true;
}

fn webpDecodeRgbInto(
    data_ptr: [*]const u8,
    data_len: usize,
    out_rgb: [*]u8,
    out_cap: usize,
    out_w: *u32,
    out_h: *u32,
) callconv(.c) bool {
    if (data_len == 0 or out_cap == 0) return false;
    const dims = root.decodeRgbInto(std.heap.c_allocator, data_ptr[0..data_len], out_rgb[0..out_cap]) catch return false;
    out_w.* = dims.width;
    out_h.* = dims.height;
    return true;
}

fn webpDecodeRgbaInto(
    data_ptr: [*]const u8,
    data_len: usize,
    out_rgba: [*]u8,
    out_cap: usize,
    out_w: *u32,
    out_h: *u32,
) callconv(.c) bool {
    if (data_len == 0 or out_cap == 0) return false;
    const dims = root.decodeRgbaInto(std.heap.c_allocator, data_ptr[0..data_len], out_rgba[0..out_cap]) catch return false;
    out_w.* = dims.width;
    out_h.* = dims.height;
    return true;
}

pub fn exportAll() void {
    @export(&webpGetInfo, .{ .name = "sushi_webp_get_info", .visibility = .hidden });
    @export(&webpDecodeRgbInto, .{ .name = "sushi_webp_decode_rgb_into", .visibility = .hidden });
    @export(&webpDecodeRgbaInto, .{ .name = "sushi_webp_decode_rgba_into", .visibility = .hidden });
}

comptime {
    if (@This() == @import("root")) exportAll();
}
