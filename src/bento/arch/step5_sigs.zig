//! Exact C-ABI function signatures for `bento_step5.o` (`sushi_bento_step5_*`).
//!
//! Imported by both `step5_call.zig` (caller side) and `step5_exports.zig` (callee side,
//! comptime-verified via `unit_call.verifySigs`). Every signature uses an explicit return type.
const std = @import("std");
const sink_mod = @import("../core/sink.zig");
const st = @import("step5_types.zig");

pub const Sigs = struct {
    pub const run = fn (std.mem.Allocator, std.Io, st.Options, ?sink_mod.CabiSink) anyerror!st.Summary;
};
