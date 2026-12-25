//! Standalone parallel bento trainer compilation unit (`bento_tune.o`) under `-Dunits=true`.
//!
//! Owns the `bento tune` domain (`tune_trainer`, `tune_dsv41`, `tune_mistral5`, `tune_ops`,
//! `tune_m5_ops`, `tune_nax`, `tune_m5_nax`, `tune_optim`, `tune_export`, `tune_plan`, `tune_dp`),
//! isolated behind a 1-function C-ABI seam from `bento.o` (pack/quant/convert/fold).
pub const sushi_unit = .bento_tune;

const std = @import("std");
pub const std_options: std.Options = .{ .allow_stack_tracing = true };
extern fn sushi_unit_panic(msg_ptr: [*]const u8, msg_len: usize, first_trace_addr: usize, has_addr: bool) callconv(.c) noreturn;
fn unitPanic(msg: []const u8, first_trace_addr: ?usize) noreturn {
    @branchHint(.cold);
    sushi_unit_panic(msg.ptr, msg.len, first_trace_addr orelse @returnAddress(), true);
}
pub const panic = std.debug.FullPanic(unitPanic);
const host = @import("tensor_host");
const types = @import("tune/tune_types.zig");
const trainer = @import("tune/tune_trainer.zig");

fn bentoTuneRun(
    alloc_ptr: *const anyopaque,
    io_ptr: *const anyopaque,
    cfg_ptr: *const anyopaque,
    err_ptr: *[*]const u8,
    err_len: *usize,
) callconv(.c) bool {
    const allocator: *const std.mem.Allocator = @ptrCast(@alignCast(alloc_ptr));
    const io: *const std.Io = @ptrCast(@alignCast(io_ptr));
    const cfg: *const types.TuneConfig = @ptrCast(@alignCast(cfg_ptr));
    const local_io = host.io_util.local(io.*);
    trainer.run(allocator.*, local_io, cfg) catch |err| {
        const name = host.unit_call.err_name.format(err);
        err_ptr.* = name.ptr;
        err_len.* = name.len;
        return false;
    };
    return true;
}

comptime {
    @export(&bentoTuneRun, .{ .name = "sushi_bento_tune_run", .visibility = .hidden });
}
