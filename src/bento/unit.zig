//! Standalone parallel bento compilation unit (`bento.o`) under `-Dunits=true`.
//!
//! Compiles `src/bento/` concurrently with `cooler.o`, `exl3.o`, arch units, and `host.o`,
//! exporting the narrow C-ABI surface called by `src/bento_main.zig` with `err_name` error
//! marshaling and `io_util.local(io)` vtable rebinding.
pub const sushi_unit = .bento;

const std = @import("std");
pub const std_options: std.Options = .{ .allow_stack_tracing = true };
extern fn sushi_unit_panic(msg_ptr: [*]const u8, msg_len: usize, first_trace_addr: usize, has_addr: bool) callconv(.c) noreturn;
fn unitPanic(msg: []const u8, first_trace_addr: ?usize) noreturn {
    @branchHint(.cold);
    sushi_unit_panic(msg.ptr, msg.len, first_trace_addr orelse @returnAddress(), true);
}
pub const panic = std.debug.FullPanic(unitPanic);
const host = @import("tensor_host");
const cli = @import("cli.zig");
const codecs_call = @import("codecs/call.zig");

fn bentoVersion(out_ptr: *[*]const u8, out_len: *usize) callconv(.c) void {
    out_ptr.* = cli.version.ptr;
    out_len.* = cli.version.len;
}

fn bentoUsage(out_ptr: *[*]const u8, out_len: *usize) callconv(.c) void {
    out_ptr.* = cli.USAGE.ptr;
    out_len.* = cli.USAGE.len;
}

fn bentoSkipsMetalBoot(args_ptr: [*]const []const u8, args_len: usize) callconv(.c) bool {
    return cli.skipsMetalBoot(args_ptr[0..args_len]);
}

fn bentoCmdConvert(
    alloc_ptr: *const std.mem.Allocator,
    io_ptr: *const std.Io,
    args_ptr: [*]const []const u8,
    args_len: usize,
    err_ptr: *[*]const u8,
    err_len: *usize,
) callconv(.c) bool {
    const local_io = host.io_util.local(io_ptr.*);
    codecs_call.keepShared();
    cli.cmdConvertWith(cli.RemoteBackends, alloc_ptr.*, local_io, args_ptr[0..args_len]) catch |err| {
        const name = host.unit_call.err_name.format(err);
        err_ptr.* = name.ptr;
        err_len.* = name.len;
        return false;
    };
    return true;
}

comptime {
    @export(&bentoVersion, .{ .name = "sushi_bento_version", .visibility = .hidden });
    @export(&bentoUsage, .{ .name = "sushi_bento_usage", .visibility = .hidden });
    @export(&bentoSkipsMetalBoot, .{ .name = "sushi_bento_skips_metal_boot", .visibility = .hidden });
    @export(&bentoCmdConvert, .{ .name = "sushi_bento_cmd_convert", .visibility = .hidden });
}
