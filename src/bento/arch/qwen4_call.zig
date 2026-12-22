//! Cross-unit C-ABI client facade for `bento_qwen4.o` (`src/bento/arch_qwen4_unit.zig`).
//!
//! Invokes `sushi_bento_qwen4_*` via `unit_call.callTyped` and never imports
//! `qwen4_exports.zig`, keeping Qwen4 converter bodies strictly out of `bento.o`.
//! Monolithic (`-Dunits=false`) and test builds wire `qwen4_exports.zig` directly via
//! `src/bento/root.zig`.
const std = @import("std");
const host = @import("tensor_host");
const calib = @import("../core/calib.zig");
const source = @import("../core/source.zig");
const sink_mod = @import("../core/sink.zig");
const qt = @import("qwen4_types.zig");
const sigs = @import("qwen4_sigs.zig");

pub const TrunkMode = qt.TrunkMode;
pub const Stq = qt.Stq;
pub const Options = qt.Options;
pub const Summary = qt.Summary;
pub const TrunkStqOptions = qt.TrunkStqOptions;
pub const TrunkStqSummary = qt.TrunkStqSummary;
pub const LoopFoldOptions = qt.LoopFoldOptions;
pub const LoopFoldSummary = qt.LoopFoldSummary;
pub const Sink = qt.Sink;

inline fn call(comptime name: []const u8, args: std.meta.ArgsTuple(@field(sigs.Sigs, name))) @typeInfo(@field(sigs.Sigs, name)).@"fn".return_type.? {
    return host.unit_call.callTyped("sushi_bento_qwen4_" ++ name, @field(sigs.Sigs, name), args);
}

pub fn run(
    allocator: std.mem.Allocator,
    io: std.Io,
    opts: Options,
    windows: ?*const calib.Windows,
    src: ?*const source.SafetensorsSource,
    capture_budget_bytes: u64,
    sink: ?Sink,
) anyerror!Summary {
    var adapter = sink_mod.Adapter{};
    return call("run", .{ allocator, io, opts, windows, src, capture_budget_bytes, adapter.bind(sink) });
}

pub fn runTrunkStq(
    allocator: std.mem.Allocator,
    io: std.Io,
    opts: TrunkStqOptions,
    windows: *const calib.Windows,
    src: *const source.SafetensorsSource,
    capture_budget_bytes: u64,
    sink: ?Sink,
) anyerror!TrunkStqSummary {
    var adapter = sink_mod.Adapter{};
    return call("runTrunkStq", .{ allocator, io, opts, windows, src, capture_budget_bytes, adapter.bind(sink) });
}

pub fn runLoopFold(
    allocator: std.mem.Allocator,
    io: std.Io,
    opts: LoopFoldOptions,
    sink: ?Sink,
) anyerror!LoopFoldSummary {
    var adapter = sink_mod.Adapter{};
    return call("runLoopFold", .{ allocator, io, opts, adapter.bind(sink) });
}
