//! Standalone parallel bento DeepSeek-V4.1 converter compilation unit (`bento_dsv41.o`) under `-Dunits=true`.
//!
//! Owns `arch/dsv41.zig`, `arch/dsv41_loop_fold.zig`, `arch/dsv41_dspark_fold.zig`, calls
//! `bento_codecs.o` via extern C-ABI, and exports the narrow `sushi_bento_dsv41_*` surface for `bento.o`.
pub const sushi_unit = .bento_dsv41;

const std = @import("std");
pub const std_options: std.Options = .{ .allow_stack_tracing = true };
extern fn sushi_unit_panic(msg_ptr: [*]const u8, msg_len: usize, first_trace_addr: usize, has_addr: bool) callconv(.c) noreturn;
fn unitPanic(msg: []const u8, first_trace_addr: ?usize) noreturn {
    @branchHint(.cold);
    sushi_unit_panic(msg.ptr, msg.len, first_trace_addr orelse @returnAddress(), true);
}
pub const panic = std.debug.FullPanic(unitPanic);

const exports = @import("arch/dsv41_exports.zig");

comptime {
    exports.exportAll();
}
