//! Cross-unit C-ABI client facade for optional `bento_mistral5.o` (`src/bento/arch_mistral5_unit.zig`).
//!
//! Under `-Dunits=true` (`unit_split.call_bento_arch_extern`):
//! - Resolves entry trampolines via `sushi_bento_link_mistral5_entry` (provided by
//!   `src/bento_link_host.zig`). When `bento_mistral5.o` is omitted (arch dropped or excluded
//!   via `-Darchs`), returns `error.ArchitectureNotConvertible` with zero undefined symbols.
//! Under `-Dunits=false` and tests (`!remote`):
//! - Calls `mistral5_exports.fns.*` directly with zero overhead.
const std = @import("std");
const host = @import("mlx_host");
const mt = @import("mistral5_types.zig");
const sigs = @import("mistral5_sigs.zig");

pub const remote: bool = @hasDecl(host, "unit_split") and host.unit_split.call_bento_arch_extern;

pub const PruneMode = mt.PruneMode;
pub const DenseCodec = mt.DenseCodec;
pub const OutputCodec = mt.OutputCodec;
pub const Accuracy = mt.Accuracy;
pub const PlanOptions = mt.PlanOptions;
pub const ScrubFloor = mt.ScrubFloor;
pub const Options = mt.Options;
pub const Stats = mt.Stats;
pub const RepackVisionStats = mt.RepackVisionStats;
pub const LayerRange = mt.LayerRange;
pub const ProbeOptions = mt.ProbeOptions;

inline fn callOptional(
    comptime idx: u32,
    comptime name: []const u8,
    args: std.meta.ArgsTuple(@field(sigs.Sigs, name)),
) @typeInfo(@field(sigs.Sigs, name)).@"fn".return_type.? {
    if (comptime remote) {
        const abi = struct {
            extern fn sushi_bento_link_mistral5_entry(i: u32) callconv(.c) ?host.unit_call.Entry;
        };
        const entry = abi.sushi_bento_link_mistral5_entry(idx) orelse return error.ArchitectureNotConvertible;
        return host.unit_call.callEntry(@field(sigs.Sigs, name), entry, "sushi_bento_mistral5_" ++ name, args);
    } else {
        const exports = @import("mistral5_exports.zig");
        return @call(.auto, @field(exports.fns, name), args);
    }
}

pub fn convert(gpa: std.mem.Allocator, io: std.Io, source: std.Io.Dir, destination: ?std.Io.Dir, opt: Options) anyerror!Stats {
    return callOptional(0, "convert", .{ gpa, io, source, destination, opt });
}

pub fn repackVisionFast8(gpa: std.mem.Allocator, io: std.Io, pack_dir: std.Io.Dir, workers: usize) anyerror!RepackVisionStats {
    return callOptional(1, "repackVisionFast8", .{ gpa, io, pack_dir, workers });
}

pub fn packRange(
    gpa: std.mem.Allocator,
    io: std.Io,
    source: std.Io.Dir,
    cap: std.Io.Dir,
    out: std.Io.Dir,
    workers: usize,
    resuming: bool,
    rates: PlanOptions,
    layer_range: ?LayerRange,
) anyerror!Stats {
    return callOptional(2, "packRange", .{ gpa, io, source, cap, out, workers, resuming, rates, layer_range });
}

pub fn probeRun(gpa: std.mem.Allocator, io: std.Io, opts: ProbeOptions) anyerror!void {
    return callOptional(3, "probeRun", .{ gpa, io, opts });
}

pub fn backfillTokens(
    allocator: std.mem.Allocator,
    io: std.Io,
    model_dir: []const u8,
    prompts_path: []const u8,
    capture_dir: std.Io.Dir,
) anyerror!void {
    return callOptional(4, "backfillTokens", .{ allocator, io, model_dir, prompts_path, capture_dir });
}
