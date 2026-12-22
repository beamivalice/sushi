//! Cross-unit C-ABI client facade for `bento_dsv41.o` (`src/bento/arch_dsv41_unit.zig`).
//!
//! Under `-Dunits=true` (`unit_split.call_bento_arch_extern`):
//! - Invokes `sushi_bento_dsv41_*` via `unit_call.callTyped`, never evaluating
//!   `@import("dsv41_exports.zig")` so `bento.o` never compiles DeepSeek-V4.1 converter bodies.
//! Under `-Dunits=false` and tests (`!remote`):
//! - Calls `dsv41_exports.fns.*` directly with zero overhead.
const std = @import("std");
const host = @import("mlx_host");
const sink_mod = @import("../core/sink.zig");
const dt = @import("dsv41_types.zig");
const sigs = @import("dsv41_sigs.zig");

pub const remote: bool = @hasDecl(host, "unit_split") and host.unit_split.call_bento_arch_extern;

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
    if (comptime remote) {
        return host.unit_call.callTyped("sushi_bento_dsv41_" ++ name, @field(sigs.Sigs, name), args);
    } else {
        const exports = @import("dsv41_exports.zig");
        return @call(.auto, @field(exports.fns, name), args);
    }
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
