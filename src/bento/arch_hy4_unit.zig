//! Standalone parallel bento Hy4.1-Flash converter compilation unit (`bento_hy4.o`) under `-Dunits=true`.
//!
//! Owns `arch/hy4.zig`, calls `bento_codecs.o` via extern C-ABI (`codecs/call.zig`), and exports
//! the narrow `sushi_bento_hy4_*` surface for `bento.o`.
pub const sushi_unit = .bento_hy4;

const std = @import("std");
pub const std_options: std.Options = .{ .allow_stack_tracing = true };
extern fn sushi_unit_panic(msg_ptr: [*]const u8, msg_len: usize, first_trace_addr: usize, has_addr: bool) callconv(.c) noreturn;
fn unitPanic(msg: []const u8, first_trace_addr: ?usize) noreturn {
    @branchHint(.cold);
    sushi_unit_panic(msg.ptr, msg.len, first_trace_addr orelse @returnAddress(), true);
}
pub const panic = std.debug.FullPanic(unitPanic);

const exports = @import("arch/hy4_exports.zig");

comptime {
    exports.exportAll();
}
