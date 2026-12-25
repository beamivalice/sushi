//! Type-only C-ABI client for `hy4flash_aux.o` (`src/hy4flash/aux_unit.zig`).
//!
//! Deliberately imports ONLY `model.zig`, `kld_abi.zig`, and `unit_call.zig` — NEVER
//! `hy4_kld_capture.zig`, `hy4_layer_major.zig`, `kld.zig`, `kld_calib.zig`, or `kld_fixture.zig`.
//!
//! Every signature in `Sigs` is comptime-checked against `aux_exports.fns` via `unit_call.verifySigs`.
const std = @import("std");
const model = @import("../model.zig");
const kld_abi = @import("../kld_abi.zig");
const unit_call = @import("../unit_call.zig");

pub const Sigs = struct {
    pub const refuse = fn (*const model.ModelConfig, kld_abi.Options) anyerror!void;
    pub const beforeLoad = fn (*model.ModelConfig, kld_abi.Options) anyerror!void;
    pub const afterUnload = fn (*const model.ModelConfig) void;
    pub const accepts = fn (*const model.ModelConfig, kld_abi.Options) anyerror!bool;
    pub const tryRun = fn (std.mem.Allocator, std.Io, kld_abi.Options, *kld_abi.Out) anyerror!bool;
    pub const captureFloor = fn (std.Io, std.mem.Allocator, *const model.ModelConfig, []const u8) anyerror!u64;
};

inline fn call(comptime name: []const u8, args: std.meta.ArgsTuple(@field(Sigs, name))) @typeInfo(@field(Sigs, name)).@"fn".return_type.? {
    return unit_call.callTyped("sushi_hy4flash_aux_" ++ name, @field(Sigs, name), args);
}

pub fn refuse(config: *const model.ModelConfig, opts: kld_abi.Options) anyerror!void {
    return call("refuse", .{ config, opts });
}

pub fn beforeLoad(config: *model.ModelConfig, opts: kld_abi.Options) anyerror!void {
    return call("beforeLoad", .{ config, opts });
}

pub fn afterUnload(config: *const model.ModelConfig) void {
    return call("afterUnload", .{config});
}

pub fn accepts(config: *const model.ModelConfig, opts: kld_abi.Options) anyerror!bool {
    return call("accepts", .{ config, opts });
}

pub fn tryRun(a: std.mem.Allocator, io: std.Io, opts: kld_abi.Options, out: *kld_abi.Out) anyerror!bool {
    return call("tryRun", .{ a, io, opts, out });
}

pub fn captureFloor(io: std.Io, a: std.mem.Allocator, cfg: *const model.ModelConfig, model_dir: []const u8) anyerror!u64 {
    return call("captureFloor", .{ io, a, cfg, model_dir });
}
