//! Cross-unit C-ABI client facade for optional `bento_step5.o` (`src/bento/arch_step5_unit.zig`).
//!
//! Under `-Dunits=true` (`unit_split.call_bento_arch_extern`):
//! - Resolves the entry trampoline via `sushi_bento_link_step5_entry` (provided by
//!   `src/bento_link_host.zig`). When `bento_step5.o` is omitted (arch dropped or excluded
//!   via `-Darchs`), returns `error.ArchitectureNotConvertible` with zero undefined symbols.
//! Under `-Dunits=false` and tests (`!remote`):
//! - Calls `step5_exports.fns.run` directly when `host.has_step5`, else returns
//!   `error.ArchitectureNotConvertible`.
const std = @import("std");
const host = @import("mlx_host");
const sink_mod = @import("../core/sink.zig");
const st = @import("step5_types.zig");
const sigs = @import("step5_sigs.zig");

pub const remote: bool = @hasDecl(host, "unit_split") and host.unit_split.call_bento_arch_extern;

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
    if (comptime remote) {
        const abi = struct {
            extern fn sushi_bento_link_step5_entry(idx: u32) callconv(.c) ?host.unit_call.Entry;
        };
        const entry = abi.sushi_bento_link_step5_entry(0) orelse return error.ArchitectureNotConvertible;
        return host.unit_call.callEntry(sigs.Sigs.run, entry, "sushi_bento_step5_run", .{ allocator, io, opts, cabi_sink });
    } else if (comptime !@hasDecl(host, "has_step5") or host.has_step5) {
        const exports = @import("step5_exports.zig");
        return exports.fns.run(allocator, io, opts, cabi_sink);
    } else {
        return error.ArchitectureNotConvertible;
    }
}
