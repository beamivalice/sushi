//! Standalone parallel bento trainer compilation unit (`bento_tune.o`).
//!
//! Owns the `bento tune` domain (`tune_trainer`, `tune_dsv41`, `tune_mistral5`, `tune_ops`,
//! `tune_m5_ops`, `tune_nax`, `tune_m5_nax`, `tune_optim`, `tune_export`, `tune_plan`, `tune_dp`),
//! isolated behind a 1-function C-ABI seam (`sushi_bento_tune_run`) so `tune/*.zig` compiles in
//! parallel with the rest of `bento` and `sushi`.
const std = @import("std");
const types = @import("tune/tune_types.zig");
const trainer = @import("tune/tune_trainer.zig");

/// Rebind a `std.Io.Threaded`-backed `std.Io` onto this `.o` unit's local vtable so I/O error IDs
/// (`FileNotFound`, `NotDir`, etc.) match this unit's error table.
fn rebindThreaded(io: std.Io) std.Io {
    const userdata = io.userdata orelse return io;
    const t: *std.Io.Threaded = @ptrCast(@alignCast(userdata));
    return t.io();
}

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
    const local_io = rebindThreaded(io.*);
    trainer.run(allocator.*, local_io, cfg) catch |err| {
        const name = @errorName(err);
        err_ptr.* = name.ptr;
        err_len.* = name.len;
        return false;
    };
    return true;
}

comptime {
    @export(&bentoTuneRun, .{ .name = "sushi_bento_tune_run", .visibility = .hidden });
}
