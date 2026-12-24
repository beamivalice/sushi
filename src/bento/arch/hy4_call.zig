//! Cross-unit C-ABI client facade for `bento_hy4.o` (`src/bento/arch_hy4_unit.zig`).
//!
//! Invokes `sushi_bento_hy4_*` via `unit_call.callTyped` and never imports `hy4_exports.zig`,
//! keeping Hy4.1 converter bodies strictly out of `bento.o`.
const std = @import("std");
const host = @import("tensor_host");
const sink_mod = @import("../core/sink.zig");
const ht = @import("hy4_types.zig");
const sigs = @import("hy4_sigs.zig");

pub const default_trunk_rate = ht.default_trunk_rate;
pub const default_expert_rate = ht.default_expert_rate;
pub const default_drafter_rate = ht.default_drafter_rate;
pub const dfly_out_proj_rate = ht.dfly_out_proj_rate;
pub const default_min_rows = ht.default_min_rows;
pub const trunk_dec = ht.trunk_dec;
pub const default_expert_dec = ht.default_expert_dec;
pub const globals_file = ht.globals_file;
pub const dfly_file = ht.dfly_file;
pub const VisionCodec = ht.VisionCodec;
pub const EngramCodec = ht.EngramCodec;
pub const Codes = ht.Codes;
pub const Options = ht.Options;
pub const Summary = ht.Summary;
pub const Sink = ht.Sink;

inline fn callOptional(
    comptime idx: u32,
    comptime name: []const u8,
    args: std.meta.ArgsTuple(@field(sigs.Sigs, name)),
) @typeInfo(@field(sigs.Sigs, name)).@"fn".return_type.? {
    const abi = struct {
        extern fn sushi_bento_link_hy4_entry(i: u32) callconv(.c) ?host.unit_call.Entry;
    };
    const entry = abi.sushi_bento_link_hy4_entry(idx) orelse return error.ArchitectureNotConvertible;
    return host.unit_call.callEntry(@field(sigs.Sigs, name), entry, "sushi_bento_hy4_" ++ name, args);
}

pub fn run(allocator: std.mem.Allocator, io: std.Io, opts: Options, sink: ?Sink) anyerror!Summary {
    var adapter = sink_mod.Adapter{};
    return callOptional(0, "run", .{ allocator, io, opts, adapter.bind(sink) });
}
