//! Exact C-ABI function signatures for `bento_dsv41.o` (`sushi_bento_dsv41_*`).
//!
//! Imported by both `dsv41_call.zig` (caller side) and `dsv41_exports.zig` (callee side,
//! comptime-verified via `unit_call.verifySigs`). Every signature uses an explicit return type.
const std = @import("std");
const sink_mod = @import("../core/sink.zig");
const dt = @import("dsv41_types.zig");

pub const Sigs = struct {
    pub const run = fn (std.mem.Allocator, std.Io, dt.Options, ?sink_mod.CabiSink) anyerror!dt.Summary;
    pub const runLoopFold = fn (std.mem.Allocator, std.Io, dt.LoopFoldOptions, ?sink_mod.CabiSink) anyerror!dt.LoopFoldSummary;
    pub const runDsparkFold = fn (std.mem.Allocator, std.Io, dt.DsparkFoldOptions, ?sink_mod.CabiSink) anyerror!dt.DsparkFoldSummary;
};
