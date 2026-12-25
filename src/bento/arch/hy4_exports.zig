//! Callee-side C-ABI exports (`sushi_bento_hy4_*`) compiled inside `bento_hy4.o`
//! (`src/bento/arch_hy4_unit.zig`) under `-Dunits=true`, and called directly when `-Dunits=false`/tests.
const std = @import("std");
const host = @import("tensor_host");
const sink_mod = @import("../core/sink.zig");
const ht = @import("hy4_types.zig");
const sigs = @import("hy4_sigs.zig");
const hy4 = @import("hy4.zig");

pub const fns = struct {
    pub fn run(
        allocator: std.mem.Allocator,
        io: std.Io,
        opts: ht.Options,
        cabi_sink: ?sink_mod.CabiSink,
    ) anyerror!ht.Summary {
        var bridge = sink_mod.Bridge{};
        return hy4.run(allocator, io, opts, bridge.bind(cabi_sink));
    }
};

pub fn exportAll() void {
    host.unit_call.verifySigs(sigs.Sigs, fns);
    host.unit_call.exportAll("sushi_bento_hy4_", fns);
}
