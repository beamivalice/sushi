//! Callee-side C-ABI exports (`sushi_bento_dsv41_*`) compiled inside `bento_dsv41.o`
//! (`src/bento/arch_dsv41_unit.zig`) under `-Dunits=true`, and called directly when `-Dunits=false`/tests.
const std = @import("std");
const host = @import("tensor_host");
const sink_mod = @import("../core/sink.zig");
const dt = @import("dsv41_types.zig");
const sigs = @import("dsv41_sigs.zig");

const dsv41 = @import("dsv41.zig");
const loop_fold = @import("dsv41_loop_fold.zig");
const dspark_fold = @import("dsv41_dspark_fold.zig");

pub const fns = struct {
    pub fn run(
        allocator: std.mem.Allocator,
        io: std.Io,
        opts: dt.Options,
        cabi_sink: ?sink_mod.CabiSink,
    ) anyerror!dt.Summary {
        var bridge = sink_mod.Bridge{};
        return dsv41.run(allocator, io, opts, bridge.bind(cabi_sink));
    }

    pub fn runLoopFold(
        allocator: std.mem.Allocator,
        io: std.Io,
        opts: dt.LoopFoldOptions,
        cabi_sink: ?sink_mod.CabiSink,
    ) anyerror!dt.LoopFoldSummary {
        var bridge = sink_mod.Bridge{};
        return loop_fold.run(allocator, io, opts, bridge.bind(cabi_sink));
    }

    pub fn runDsparkFold(
        allocator: std.mem.Allocator,
        io: std.Io,
        opts: dt.DsparkFoldOptions,
        cabi_sink: ?sink_mod.CabiSink,
    ) anyerror!dt.DsparkFoldSummary {
        var bridge = sink_mod.Bridge{};
        return dspark_fold.run(allocator, io, opts, bridge.bind(cabi_sink));
    }
};

pub fn exportAll() void {
    host.unit_call.verifySigs(sigs.Sigs, fns);
    host.unit_call.exportAll("sushi_bento_dsv41_", fns);
}
