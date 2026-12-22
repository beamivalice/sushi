//! Exact C-ABI function signatures for `bento_mistral5.o` (`sushi_bento_mistral5_*`).
//!
//! Imported by both `mistral5_call.zig` (caller side) and `mistral5_exports.zig` (callee side,
//! comptime-verified via `unit_call.verifySigs`). Every signature uses an explicit return type.
const std = @import("std");
const mt = @import("mistral5_types.zig");

pub const Sigs = struct {
    pub const convert = fn (std.mem.Allocator, std.Io, std.Io.Dir, ?std.Io.Dir, mt.Options) anyerror!mt.Stats;
    pub const repackVisionFast8 = fn (std.mem.Allocator, std.Io, std.Io.Dir, usize) anyerror!mt.RepackVisionStats;
    pub const packRange = fn (std.mem.Allocator, std.Io, std.Io.Dir, std.Io.Dir, std.Io.Dir, usize, bool, mt.PlanOptions, ?mt.LayerRange) anyerror!mt.Stats;
    pub const probeRun = fn (std.mem.Allocator, std.Io, mt.ProbeOptions) anyerror!void;
    pub const backfillTokens = fn (std.mem.Allocator, std.Io, []const u8, []const u8, std.Io.Dir) anyerror!void;
};
