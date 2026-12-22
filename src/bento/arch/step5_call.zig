//! Cross-unit C-ABI client facade for optional `bento_step5.o` (`src/bento/arch_step5_unit.zig`).
//!
//! Resolves the entry trampoline via `sushi_bento_link_step5_entry` (provided by
//! `src/bento_link_host.zig`) and never imports `step5_exports.zig`. When `bento_step5.o`
//! is omitted (arch dropped or excluded via `-Darchs`), returns `error.ArchitectureNotConvertible`
//! with zero undefined symbols. Monolithic (`-Dunits=false`) and test builds wire
//! `step5_exports.zig` directly via `src/bento/root.zig`.
const std = @import("std");
const host = @import("tensor_host");
const sink_mod = @import("../core/sink.zig");
const st = @import("step5_types.zig");
const sigs = @import("step5_sigs.zig");

pub const default_trunk_rate = st.default_trunk_rate;
pub const default_head_rate = st.default_head_rate;
pub const default_min_rows = st.default_min_rows;
pub const trunk_dec = st.trunk_dec;
pub const default_expert_dec = st.default_expert_dec;
pub const Codes = st.Codes;
pub const Sink = st.Sink;
pub const Options = st.Options;
pub const Summary = st.Summary;

pub fn run(allocator: std.mem.Allocator, io: std.Io, opts: Options, sink: ?Sink) anyerror!Summary {
    var adapter = sink_mod.Adapter{};
    const cabi_sink = adapter.bind(sink);
    const abi = struct {
        extern fn sushi_bento_link_step5_entry(idx: u32) callconv(.c) ?host.unit_call.Entry;
    };
    const entry = abi.sushi_bento_link_step5_entry(0) orelse return error.ArchitectureNotConvertible;
    return host.unit_call.callEntry(sigs.Sigs.run, entry, "sushi_bento_step5_run", .{ allocator, io, opts, cabi_sink });
}
