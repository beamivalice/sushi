//! Exact C-ABI function signatures for `bento_qwen4.o` (`sushi_bento_qwen4_*`).
//!
//! Imported by both `qwen4_call.zig` (caller side) and `qwen4_exports.zig` (callee side,
//! comptime-verified via `unit_call.verifySigs`). Every signature uses an explicit return type.
const std = @import("std");
const calib = @import("../core/calib.zig");
const source = @import("../core/source.zig");
const sink_mod = @import("../core/sink.zig");
const qt = @import("qwen4_types.zig");

pub const Sigs = struct {
    pub const run = fn (std.mem.Allocator, std.Io, qt.Options, ?*const calib.Windows, ?*const source.SafetensorsSource, u64, ?sink_mod.CabiSink) anyerror!qt.Summary;
    pub const runTrunkStq = fn (std.mem.Allocator, std.Io, qt.TrunkStqOptions, *const calib.Windows, *const source.SafetensorsSource, u64, ?sink_mod.CabiSink) anyerror!qt.TrunkStqSummary;
    pub const runLoopFold = fn (std.mem.Allocator, std.Io, qt.LoopFoldOptions, ?sink_mod.CabiSink) anyerror!qt.LoopFoldSummary;
};
