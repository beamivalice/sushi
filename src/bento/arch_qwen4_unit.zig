//! Standalone parallel bento Qwen4 converter compilation unit (`bento_qwen4.o`) under `-Dunits=true`.
//!
//! Owns `arch/qwen4*.zig` (`qwen4`, `qwen4_capture`, `qwen4_layer_stage`, `qwen4_loop_fold`,
//! `qwen4_slice`, `qwen4_trunk`, `qwen4_trunk_stq`), calls `bento_codecs.o` via extern C-ABI,
//! and exports the narrow `sushi_bento_qwen4_*` surface for `bento.o`.
pub const sushi_unit = .bento_qwen4;

const std = @import("std");
pub const std_options: std.Options = .{ .allow_stack_tracing = true };
extern fn sushi_unit_panic(msg_ptr: [*]const u8, msg_len: usize, first_trace_addr: usize, has_addr: bool) callconv(.c) noreturn;
fn unitPanic(msg: []const u8, first_trace_addr: ?usize) noreturn {
    @branchHint(.cold);
    sushi_unit_panic(msg.ptr, msg.len, first_trace_addr orelse @returnAddress(), true);
}
pub const panic = std.debug.FullPanic(unitPanic);

const exports = @import("arch/qwen4_exports.zig");

comptime {
    exports.exportAll();
}
