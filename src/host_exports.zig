//! Host reverse-hook C-ABI exports (`sushi_host_api_*`) compiled exclusively inside `host.o`
//! (`src/host_unit.zig`) for consumption by `server_api.o`.
//!
//! Every exported signature is comptime-checked against `host_call.Sigs`.
const std = @import("std");
const io_util = @import("io_util.zig");
const unit_call = @import("unit_call.zig");
const loop_spec = @import("loop_spec.zig");
const host_call = @import("host_call.zig");
const update_mod = @import("update.zig");
const pack_update = @import("pack_update.zig");
const loop_download = @import("loop_download.zig");

pub const fns = struct {
    pub fn update_propsJson(allocator: std.mem.Allocator) anyerror![]u8 {
        return update_mod.propsJson(allocator);
    }

    pub fn update_setAutoCheck(on: bool) void {
        update_mod.setAutoCheck(on);
    }

    pub fn packUpdate_rowFragment(io: std.Io, allocator: std.mem.Allocator, path: []const u8) anyerror![]u8 {
        return pack_update.rowFragment(io_util.local(io), allocator, path);
    }

    pub fn packUpdate_setAuto(on: bool) void {
        pack_update.setAuto(on);
    }

    pub fn loopDownload_populateLoopProps(
        allocator: std.mem.Allocator,
        io: std.Io,
        lp: *loop_spec.LoopProps,
        arch: []const u8,
        num_hidden_layers: u32,
        hidden_size: u32,
        model_path: []const u8,
        from_hf_cache: bool,
    ) void {
        loop_download.populateLoopProps(allocator, io_util.local(io), lp, arch, num_hidden_layers, hidden_size, model_path, from_hf_cache);
    }
};

pub fn exportAll() void {
    unit_call.verifySigs(host_call.Sigs, fns);
    unit_call.exportAll("sushi_host_api_", fns);
}
