//! Cross-unit C-ABI client for `bento.o` (`src/bento/unit.zig`) under `-Dunits=true`.
//!
//! Exposes a `cli` namespace compatible with `src/bento_main.zig` while marshaling errors via
//! `err_name.toError` so raw `u16` error IDs never cross the `.o` boundary.
const std = @import("std");
const err_name = @import("err_name.zig");

extern fn sushi_bento_version(out_ptr: *[*]const u8, out_len: *usize) callconv(.c) void;
extern fn sushi_bento_usage(out_ptr: *[*]const u8, out_len: *usize) callconv(.c) void;
extern fn sushi_bento_skips_metal_boot(args_ptr: [*]const []const u8, args_len: usize) callconv(.c) bool;
extern fn sushi_bento_cmd_convert(
    alloc_ptr: *const std.mem.Allocator,
    io_ptr: *const std.Io,
    args_ptr: [*]const []const u8,
    args_len: usize,
    err_ptr: *[*]const u8,
    err_len: *usize,
) callconv(.c) bool;

pub const cli = struct {
    pub fn versionFn() []const u8 {
        var ptr: [*]const u8 = "";
        var len: usize = 0;
        sushi_bento_version(&ptr, &len);
        return ptr[0..len];
    }

    pub fn usageFn() []const u8 {
        var ptr: [*]const u8 = "";
        var len: usize = 0;
        sushi_bento_usage(&ptr, &len);
        return ptr[0..len];
    }

    pub fn skipsMetalBoot(args: []const []const u8) bool {
        return sushi_bento_skips_metal_boot(args.ptr, args.len);
    }

    pub fn cmdConvert(allocator: std.mem.Allocator, io: std.Io, args: []const []const u8) anyerror!void {
        var e_ptr: [*]const u8 = "";
        var e_len: usize = 0;
        const ok = sushi_bento_cmd_convert(&allocator, &io, args.ptr, args.len, &e_ptr, &e_len);
        if (!ok) return err_name.toError(e_ptr[0..e_len]);
    }
};
