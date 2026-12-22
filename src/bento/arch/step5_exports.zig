//! Callee-side C-ABI exports (`sushi_bento_step5_*`) compiled inside `bento_step5.o`
//! (`src/bento/arch_step5_unit.zig`) under `-Dunits=true`, and called directly when `-Dunits=false`/tests.
const std = @import("std");
const host = @import("tensor_host");
const sink_mod = @import("../core/sink.zig");
const st = @import("step5_types.zig");
const sigs = @import("step5_sigs.zig");

const step5 = @import("step5.zig");

pub const fns = struct {
    pub fn run(
        allocator: std.mem.Allocator,
        io: std.Io,
        opts: st.Options,
        cabi_sink: ?sink_mod.CabiSink,
    ) anyerror!st.Summary {
        var bridge = sink_mod.Bridge{};
        return step5.run(allocator, io, opts, bridge.bind(cabi_sink));
    }
};

pub fn exportAll() void {
    host.unit_call.verifySigs(sigs.Sigs, fns);
    host.unit_call.exportAll("sushi_bento_step5_", fns);
}
