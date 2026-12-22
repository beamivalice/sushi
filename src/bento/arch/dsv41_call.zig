//! Cross-unit C-ABI client facade for `bento_dsv41.o` (`src/bento/arch_dsv41_unit.zig`).
//!
//! Invokes `sushi_bento_dsv41_*` via `unit_call.callTyped` and never imports
//! `dsv41_exports.zig`, keeping DeepSeek-V4.1 converter bodies strictly out of `bento.o`.
//! Monolithic (`-Dunits=false`) and test builds wire `dsv41_exports.zig` directly via
//! `src/bento/root.zig`.
const std = @import("std");
const host = @import("tensor_host");
const sink_mod = @import("../core/sink.zig");
const dt = @import("dsv41_types.zig");
const sigs = @import("dsv41_sigs.zig");

pub const default_trunk_rate = dt.default_trunk_rate;
pub const head_rate = dt.head_rate;
pub const default_stage_rate = dt.default_stage_rate;
pub const default_embed_bits = dt.default_embed_bits;
pub const embed_group = dt.embed_group;
pub const trunk_dec = dt.trunk_dec;
pub const expert_dec = dt.expert_dec;
pub const max_dspark_block = dt.max_dspark_block;
pub const Options = dt.Options;
pub const Summary = dt.Summary;
pub const LoopFoldOptions = dt.LoopFoldOptions;
pub const LoopFoldSummary = dt.LoopFoldSummary;
pub const DsparkFoldOptions = dt.DsparkFoldOptions;
pub const DsparkFoldSummary = dt.DsparkFoldSummary;
pub const Sink = dt.Sink;

inline fn call(comptime name: []const u8, args: std.meta.ArgsTuple(@field(sigs.Sigs, name))) @typeInfo(@field(sigs.Sigs, name)).@"fn".return_type.? {
    return host.unit_call.callTyped("sushi_bento_dsv41_" ++ name, @field(sigs.Sigs, name), args);
}

pub fn run(allocator: std.mem.Allocator, io: std.Io, opts: Options, sink: ?Sink) anyerror!Summary {
    var adapter = sink_mod.Adapter{};
    return call("run", .{ allocator, io, opts, adapter.bind(sink) });
}

pub fn runLoopFold(allocator: std.mem.Allocator, io: std.Io, opts: LoopFoldOptions, sink: ?Sink) anyerror!LoopFoldSummary {
    var adapter = sink_mod.Adapter{};
    return call("runLoopFold", .{ allocator, io, opts, adapter.bind(sink) });
}

pub fn runDsparkFold(allocator: std.mem.Allocator, io: std.Io, opts: DsparkFoldOptions, sink: ?Sink) anyerror!DsparkFoldSummary {
    var adapter = sink_mod.Adapter{};
    return call("runDsparkFold", .{ allocator, io, opts, adapter.bind(sink) });
}
