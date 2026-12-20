//! Cross-unit C-ABI client for `server_api.o` -> `host.o` reverse hooks under `-Dunits=true`.
//!
//! Deliberately imports ONLY lightweight leaf modules — NEVER `src/update.zig`,
//! `src/pack_update.zig`, or `src/loop_download.zig` — so `server_api.o` stays completely
//! free of host background-updater/downloader globals and code.
//! Every signature in `Sigs` is comptime-checked against `host_exports.fns` via `unit_call.verifySigs`.
const std = @import("std");
const split = @import("unit_split.zig");
const unit_call = @import("unit_call.zig");
const loop_spec = @import("loop_spec.zig");

pub const Sigs = struct {
    pub const update_propsJson = fn (std.mem.Allocator) anyerror![]u8;
    pub const update_setAutoCheck = fn (bool) void;
    pub const packUpdate_rowFragment = fn (std.Io, std.mem.Allocator, []const u8) anyerror![]u8;
    pub const packUpdate_setAuto = fn (bool) void;
    pub const loopDownload_populateLoopProps = fn (std.mem.Allocator, std.Io, *loop_spec.LoopProps, []const u8, u32, u32, []const u8, bool) void;
};

inline fn call(comptime name: []const u8, args: std.meta.ArgsTuple(@field(Sigs, name))) @typeInfo(@field(Sigs, name)).@"fn".return_type.? {
    return unit_call.callTyped("sushi_host_api_" ++ name, @field(Sigs, name), args);
}

pub fn updatePropsJson(allocator: std.mem.Allocator) anyerror![]u8 {
    if (comptime split.call_host_extern) return call("update_propsJson", .{allocator});
    return @import("module_root").host_backend.update.propsJson(allocator);
}

pub fn updateSetAutoCheck(on: bool) void {
    if (comptime split.call_host_extern) return call("update_setAutoCheck", .{on});
    @import("module_root").host_backend.update.setAutoCheck(on);
}

pub fn packUpdateRowFragment(io: std.Io, allocator: std.mem.Allocator, path: []const u8) anyerror![]u8 {
    if (comptime split.call_host_extern) return call("packUpdate_rowFragment", .{ io, allocator, path });
    return @import("module_root").host_backend.pack_update.rowFragment(io, allocator, path);
}

pub fn packUpdateSetAuto(on: bool) void {
    if (comptime split.call_host_extern) return call("packUpdate_setAuto", .{on});
    @import("module_root").host_backend.pack_update.setAuto(on);
}

pub fn loopDownloadPopulateLoopProps(
    allocator: std.mem.Allocator,
    io: std.Io,
    lp: *loop_spec.LoopProps,
    arch: []const u8,
    num_hidden_layers: u32,
    hidden_size: u32,
    model_path: []const u8,
    from_hf_cache: bool,
) void {
    if (comptime split.call_host_extern) {
        return call("loopDownload_populateLoopProps", .{ allocator, io, lp, arch, num_hidden_layers, hidden_size, model_path, from_hf_cache });
    }
    @import("module_root").host_backend.loop_download.populateLoopProps(allocator, io, lp, arch, num_hidden_layers, hidden_size, model_path, from_hf_cache);
}
