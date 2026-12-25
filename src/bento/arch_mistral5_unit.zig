//! Standalone parallel bento Mistral-5 converter compilation unit (`bento_mistral5.o`) under `-Dunits=true`.
//!
//! Owns `arch/mistral5_{lossless_pack,stq_pack,stq_plan,stq_probe}.zig` and token backfill,
//! calls `bento_codecs.o` via extern C-ABI, and exports the narrow `sushi_bento_mistral5_*`
//! surface for `bento.o`. Built and linked conditionally when `src/mistral5/` is present and selected.
pub const sushi_unit = .bento_mistral5;

const std = @import("std");
pub const std_options: std.Options = .{ .allow_stack_tracing = true };
extern fn sushi_unit_panic(msg_ptr: [*]const u8, msg_len: usize, first_trace_addr: usize, has_addr: bool) callconv(.c) noreturn;
fn unitPanic(msg: []const u8, first_trace_addr: ?usize) noreturn {
    @branchHint(.cold);
    sushi_unit_panic(msg.ptr, msg.len, first_trace_addr orelse @returnAddress(), true);
}
pub const panic = std.debug.FullPanic(unitPanic);

const exports = @import("arch/mistral5_exports.zig");

comptime {
    exports.exportAll();
}
