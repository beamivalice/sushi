//! Standalone parallel bento codecs compilation unit (`bento_codecs.o`) under `-Dunits=true`.
//!
//! Owns the heavy GPU/quantization search & codec kernels in `src/bento/codecs/`
//! (`metal_search`, `pair_kernel`, `spec1_kernel`, `metal_ops`, `stq_tensor`, `quantize`,
//! `gpu_factor`, `pair_search`, `encode`, `affine`, `gptq`, `target`,
//! `fast_dense`) and exports the narrow `sushi_bento_codecs_*` C-ABI surface plus the
//! process-wide bento shared cells (`metal_ctx`, `pool`, `stages`).
pub const sushi_unit = .bento_codecs;

const std = @import("std");
pub const std_options: std.Options = .{ .allow_stack_tracing = true };
extern fn sushi_unit_panic(msg_ptr: [*]const u8, msg_len: usize, first_trace_addr: usize, has_addr: bool) callconv(.c) noreturn;
fn unitPanic(msg: []const u8, first_trace_addr: ?usize) noreturn {
    @branchHint(.cold);
    sushi_unit_panic(msg.ptr, msg.len, first_trace_addr orelse @returnAddress(), true);
}
pub const panic = std.debug.FullPanic(unitPanic);

const host = @import("tensor_host");
const exports = @import("codecs/exports.zig");
const metal_ctx = @import("core/metal_ctx.zig");
const pool = @import("core/pool.zig");
const stages = @import("core/stages.zig");

const shared_cells = .{
    metal_ctx.default_state_cell,
    pool.cpu_cap_cell,
    stages.gpu_wait_ns_cell,
    stages.current_layer_cell,
};

fn keepShared() callconv(.c) void {
    host.shared_cell.keepAll(shared_cells);
}

comptime {
    host.shared_cell.validateRegistry(shared_cells);
    for (shared_cells) |Cell| {
        _ = &Cell.keep;
    }
    @export(&keepShared, .{ .name = "sushi_bento_codecs_keep_shared", .visibility = .hidden });
    exports.exportAll();
}
