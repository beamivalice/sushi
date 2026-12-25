//! Trellis compilation unit (`trellis.o`) under `-Dunits=true`.
//!
//! Owns `src/trellis/` (~34k LOC, ~304 kernel/cache/config globals kept unit-private) and exports
//! the C-ABI `sushi_trellis_*` surface for callers (`host.o`, `bento`, `libsushi_engine.dylib`).
//! Inside `trellis.o`, all Cooler tensor/kernel calls go through Cooler's `extern` C-ABI surface.
pub const sushi_unit = .trellis;

const std = @import("std");
pub const std_options: std.Options = .{ .allow_stack_tracing = true };
extern fn sushi_unit_panic(msg_ptr: [*]const u8, msg_len: usize, first_trace_addr: usize, has_addr: bool) callconv(.c) noreturn;
fn unitPanic(msg: []const u8, first_trace_addr: ?usize) noreturn {
    @branchHint(.cold);
    sushi_unit_panic(msg.ptr, msg.len, first_trace_addr orelse @returnAddress(), true);
}
pub const panic = std.debug.FullPanic(unitPanic);

const shared_cell = @import("tensor_host").tensor.shared_cell;
const trellis_cells = .{
    @import("side_cache.zig").ints_cell,
    @import("side_cache.zig").hc_sigmoid_cell,
    @import("side_cache.zig").swiglu_sig_tables_cell,
    @import("side_cache.zig").attn_f32_scalars_cell,
    @import("side_cache.zig").attn_i32_scalars_cell,
    @import("side_cache.zig").attn_dummy_bools_cell,
    @import("side_cache.zig").attn_dummy_blocks_cell,
};

fn keepShared() callconv(.c) void {
    shared_cell.keepAll(trellis_cells);
}

const test_fns = struct {
    pub fn columnSlots(nax: bool) *const anyopaque {
        const dispatch = @import("project_rows_dispatch.zig");
        return if (nax) @ptrCast(dispatch.columnVariant(true).slots) else @ptrCast(dispatch.columnVariant(false).slots);
    }

    pub fn residentGemmSlots(i8_act: bool, pm: bool) *const anyopaque {
        const kernels = @import("expert_trellis_kernels.zig");
        return if (i8_act)
            (if (pm) @ptrCast(kernels.residentGemmVariant(true, true).slots) else @ptrCast(kernels.residentGemmVariant(true, false).slots))
        else
            (if (pm) @ptrCast(kernels.residentGemmVariant(false, true).slots) else @ptrCast(kernels.residentGemmVariant(false, false).slots));
    }
};

comptime {
    shared_cell.validateRegistry(trellis_cells);
    for (trellis_cells) |Cell| {
        _ = &Cell.keep;
    }
    if (@import("build_options").test_seams) {
        _ = &@import("types.zig").test_flags_cell.keep;
        @import("tensor_host").unit_call.exportAllHashed("sushi_trellis_test_", test_fns);
    }
    @export(&keepShared, .{ .name = "sushi_trellis_keep_shared", .visibility = .hidden });
    @import("exports.zig").exportAll();
}
