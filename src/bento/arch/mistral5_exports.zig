//! Callee-side C-ABI exports (`sushi_bento_mistral5_*`) compiled inside `bento_mistral5.o`
//! (`src/bento/arch_mistral5_unit.zig`) under `-Dunits=true`, and called directly when `-Dunits=false`/tests.
const std = @import("std");
const host = @import("tensor_host");
const mt = @import("mistral5_types.zig");
const sigs = @import("mistral5_sigs.zig");

const lossless = @import("mistral5_lossless_pack.zig");
const stq_pack = @import("mistral5_stq_pack.zig");
const stq_probe = @import("mistral5_stq_probe.zig");

pub const fns = struct {
    pub fn convert(
        gpa: std.mem.Allocator,
        io: std.Io,
        source: std.Io.Dir,
        destination: ?std.Io.Dir,
        opt: mt.Options,
    ) anyerror!mt.Stats {
        return lossless.convert(gpa, io, source, destination, opt);
    }

    pub fn repackVisionFast8(
        gpa: std.mem.Allocator,
        io: std.Io,
        pack_dir: std.Io.Dir,
        workers: usize,
    ) anyerror!mt.RepackVisionStats {
        return lossless.repackVisionFast8(gpa, io, pack_dir, workers);
    }

    pub fn packRange(
        gpa: std.mem.Allocator,
        io: std.Io,
        source: std.Io.Dir,
        cap: std.Io.Dir,
        out: std.Io.Dir,
        workers: usize,
        resuming: bool,
        rates: mt.PlanOptions,
        layer_range: ?mt.LayerRange,
    ) anyerror!mt.Stats {
        return stq_pack.packRange(gpa, io, source, cap, out, workers, resuming, rates, layer_range);
    }

    pub fn probeRun(
        gpa: std.mem.Allocator,
        io: std.Io,
        opts: mt.ProbeOptions,
    ) anyerror!void {
        return stq_probe.run(gpa, io, opts);
    }

    pub fn backfillTokens(
        allocator: std.mem.Allocator,
        io: std.Io,
        model_dir: []const u8,
        prompts_path: []const u8,
        capture_dir: std.Io.Dir,
    ) anyerror!void {
        if (comptime !@hasDecl(host, "has_mistral5") or host.has_mistral5) {
            return host.mistral5_calib_capture.backfillTokens(allocator, io, model_dir, prompts_path, capture_dir);
        }
        return error.ArchitectureNotConvertible;
    }
};

pub fn exportAll() void {
    host.unit_call.verifySigs(sigs.Sigs, fns);
    host.unit_call.exportAll("sushi_bento_mistral5_", fns);
}
