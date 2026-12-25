//! Exact C-ABI function signatures for `bento_hy4.o` (`sushi_bento_hy4_*`).
//!
//! Imported by both `hy4_call.zig` (caller side) and `hy4_exports.zig` (callee side,
//! comptime-verified via `unit_call.verifySigs`). Every signature uses an explicit return type.
const std = @import("std");
const sink_mod = @import("../core/sink.zig");
const ht = @import("hy4_types.zig");

pub const Sigs = struct {
    pub const run = fn (std.mem.Allocator, std.Io, ht.Options, ?sink_mod.CabiSink) anyerror!ht.Summary;
};
