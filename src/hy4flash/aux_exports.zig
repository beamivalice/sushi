//! Exported C-ABI entrypoints for `hy4flash_aux.o` (`src/hy4flash/aux_unit.zig`).
//!
//! Comptime-verified against `hy4_aux_call.Sigs` via `unit_call.verifySigs`.
//! Linked as hidden symbols from `hy4flash_aux.o` under `-Dunits=true`, and exported directly
//! from `src/arch/registry.zig` under `-Dunits=false` and GPU tests.
const std = @import("std");
const model = @import("../model.zig");
const kld_abi = @import("../kld_abi.zig");
const io_util = @import("../io_util.zig");
const unit_call = @import("../unit_call.zig");

const aux_call = @import("hy4_aux_call.zig");
const hy4_kld_capture = @import("hy4_kld_capture.zig");

pub const fns = struct {
    pub fn refuse(config: *const model.ModelConfig, opts: kld_abi.Options) anyerror!void {
        return hy4_kld_capture.refuse(config, opts);
    }
    pub fn beforeLoad(config: *model.ModelConfig, opts: kld_abi.Options) anyerror!void {
        return hy4_kld_capture.beforeLoad(config, opts);
    }
    pub fn afterUnload(config: *const model.ModelConfig) void {
        hy4_kld_capture.afterUnload(config);
    }
    pub fn accepts(config: *const model.ModelConfig, opts: kld_abi.Options) anyerror!bool {
        return hy4_kld_capture.accepts(config, opts);
    }
    pub fn tryRun(a: std.mem.Allocator, io: std.Io, opts: kld_abi.Options, out: *kld_abi.Out) anyerror!bool {
        return hy4_kld_capture.tryRun(a, io_util.local(io), opts, out);
    }
    pub fn captureFloor(io: std.Io, a: std.mem.Allocator, cfg: *const model.ModelConfig, model_dir: []const u8) anyerror!u64 {
        return hy4_kld_capture.captureFloor(io_util.local(io), a, cfg, model_dir);
    }
};

pub fn exportAll() void {
    comptime {
        unit_call.verifySigs(aux_call.Sigs, fns);
        unit_call.exportAll("sushi_hy4flash_aux_", fns);
    }
}
