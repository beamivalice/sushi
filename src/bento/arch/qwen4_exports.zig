//! Callee-side C-ABI exports (`sushi_bento_qwen4_*`) compiled inside `bento_qwen4.o`
//! (`src/bento/arch_qwen4_unit.zig`) under `-Dunits=true`, and called directly when `-Dunits=false`/tests.
const std = @import("std");
const host = @import("tensor_host");
const calib = @import("../core/calib.zig");
const source = @import("../core/source.zig");
const sink_mod = @import("../core/sink.zig");
const qt = @import("qwen4_types.zig");
const sigs = @import("qwen4_sigs.zig");

const qwen4 = @import("qwen4.zig");
const capture_mod = @import("qwen4_capture.zig");
const trunk_stq = @import("qwen4_trunk_stq.zig");
const loop_fold = @import("qwen4_loop_fold.zig");

pub const fns = struct {
    pub fn run(
        allocator: std.mem.Allocator,
        io: std.Io,
        opts: qt.Options,
        windows: ?*const calib.Windows,
        src: ?*const source.SafetensorsSource,
        capture_budget_bytes: u64,
        cabi_sink: ?sink_mod.CabiSink,
    ) anyerror!qt.Summary {
        var bridge = sink_mod.Bridge{};
        const sink = bridge.bind(cabi_sink);
        var capture: ?capture_mod.Capture = if (windows != null and src != null)
            capture_mod.Capture.init(allocator, io, windows.?, src.?, capture_budget_bytes)
        else
            null;
        defer if (capture) |*c| c.deinit();
        return qwen4.run(allocator, io, opts, if (capture) |*c| c.calibrator() else null, sink);
    }

    pub fn runTrunkStq(
        allocator: std.mem.Allocator,
        io: std.Io,
        opts: qt.TrunkStqOptions,
        windows: *const calib.Windows,
        src: *const source.SafetensorsSource,
        capture_budget_bytes: u64,
        cabi_sink: ?sink_mod.CabiSink,
    ) anyerror!qt.TrunkStqSummary {
        var bridge = sink_mod.Bridge{};
        const sink = bridge.bind(cabi_sink);
        var capture = capture_mod.Capture.init(allocator, io, windows, src, capture_budget_bytes);
        defer capture.deinit();
        return trunk_stq.run(allocator, io, opts, &capture, sink);
    }

    pub fn runLoopFold(
        allocator: std.mem.Allocator,
        io: std.Io,
        opts: qt.LoopFoldOptions,
        cabi_sink: ?sink_mod.CabiSink,
    ) anyerror!qt.LoopFoldSummary {
        var bridge = sink_mod.Bridge{};
        const sink = bridge.bind(cabi_sink);
        return loop_fold.run(allocator, io, opts, sink);
    }
};

pub fn exportAll() void {
    host.unit_call.verifySigs(sigs.Sigs, fns);
    host.unit_call.exportAll("sushi_bento_qwen4_", fns);
}
