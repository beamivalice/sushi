//! The STQ/EXL3 encoder behind `bento`. Imports `sushi_trellis` for the codebooks and decoders.
const std = @import("std");
const host = @import("tensor_host");
pub const unit_split = if (@hasDecl(host, "unit_split")) host.unit_split else struct {
    pub const units_enabled: bool = false;
};
const cli_mod = @import("cli.zig");
const sink_mod = @import("core/sink.zig");
const qwen4_exports = @import("arch/qwen4_exports.zig");
const dsv41_exports = @import("arch/dsv41_exports.zig");
const mistral5_exports = @import("arch/mistral5_exports.zig");

const LocalBackends = struct {
    pub const qwen4 = struct {
        pub fn run(
            allocator: std.mem.Allocator,
            io: std.Io,
            opts: @import("arch/qwen4_types.zig").Options,
            windows: ?*const calib.Windows,
            src: ?*const source.SafetensorsSource,
            capture_budget_bytes: u64,
            sink: ?@import("arch/qwen4_types.zig").Sink,
        ) anyerror!@import("arch/qwen4_types.zig").Summary {
            var adapter = sink_mod.Adapter{};
            return qwen4_exports.fns.run(allocator, io, opts, windows, src, capture_budget_bytes, adapter.bind(sink));
        }

        pub fn runTrunkStq(
            allocator: std.mem.Allocator,
            io: std.Io,
            opts: @import("arch/qwen4_types.zig").TrunkStqOptions,
            windows: *const calib.Windows,
            src: *const source.SafetensorsSource,
            capture_budget_bytes: u64,
            sink: ?@import("arch/qwen4_types.zig").Sink,
        ) anyerror!@import("arch/qwen4_types.zig").TrunkStqSummary {
            var adapter = sink_mod.Adapter{};
            return qwen4_exports.fns.runTrunkStq(allocator, io, opts, windows, src, capture_budget_bytes, adapter.bind(sink));
        }

        pub fn runLoopFold(
            allocator: std.mem.Allocator,
            io: std.Io,
            opts: @import("arch/qwen4_types.zig").LoopFoldOptions,
            sink: ?@import("arch/qwen4_types.zig").Sink,
        ) anyerror!@import("arch/qwen4_types.zig").LoopFoldSummary {
            var adapter = sink_mod.Adapter{};
            return qwen4_exports.fns.runLoopFold(allocator, io, opts, adapter.bind(sink));
        }
    };

    pub const dsv41 = struct {
        pub fn run(
            allocator: std.mem.Allocator,
            io: std.Io,
            opts: @import("arch/dsv41_types.zig").Options,
            sink: ?@import("arch/dsv41_types.zig").Sink,
        ) anyerror!@import("arch/dsv41_types.zig").Summary {
            var adapter = sink_mod.Adapter{};
            return dsv41_exports.fns.run(allocator, io, opts, adapter.bind(sink));
        }

        pub fn runLoopFold(
            allocator: std.mem.Allocator,
            io: std.Io,
            opts: @import("arch/dsv41_types.zig").LoopFoldOptions,
            sink: ?@import("arch/dsv41_types.zig").Sink,
        ) anyerror!@import("arch/dsv41_types.zig").LoopFoldSummary {
            var adapter = sink_mod.Adapter{};
            return dsv41_exports.fns.runLoopFold(allocator, io, opts, adapter.bind(sink));
        }

        pub fn runDsparkFold(
            allocator: std.mem.Allocator,
            io: std.Io,
            opts: @import("arch/dsv41_types.zig").DsparkFoldOptions,
            sink: ?@import("arch/dsv41_types.zig").Sink,
        ) anyerror!@import("arch/dsv41_types.zig").DsparkFoldSummary {
            var adapter = sink_mod.Adapter{};
            return dsv41_exports.fns.runDsparkFold(allocator, io, opts, adapter.bind(sink));
        }
    };

    pub const step5 = struct {
        pub fn run(
            allocator: std.mem.Allocator,
            io: std.Io,
            opts: @import("arch/step5_types.zig").Options,
            sink: ?@import("arch/step5_types.zig").Sink,
        ) anyerror!@import("arch/step5_types.zig").Summary {
            if (comptime !@hasDecl(host, "has_step5") or host.has_step5) {
                var adapter = sink_mod.Adapter{};
                return @import("arch/step5_exports.zig").fns.run(allocator, io, opts, adapter.bind(sink));
            }
            return error.ArchitectureNotConvertible;
        }
    };

    pub const mistral5 = mistral5_exports.fns;

    pub fn runTune(allocator: std.mem.Allocator, io: std.Io, cfg: *const tune_types.TuneConfig) !void {
        return tune_trainer.run(allocator, io, cfg);
    }
};

// Top-level entrypoints
pub const cli = struct {
    pub const version = cli_mod.version;
    pub const USAGE = cli_mod.USAGE;
    pub const skipsMetalBoot = cli_mod.skipsMetalBoot;

    pub fn cmdConvert(allocator: std.mem.Allocator, io: std.Io, args: []const []const u8) !void {
        return cli_mod.cmdConvertWith(LocalBackends, allocator, io, args);
    }
};
/// The microbench bodies `sushi-ubench` runs; its host root supplies `report`.
pub const ubench = @import("ubench.zig");

// Layer 0: core/
pub const calib = @import("core/calib.zig");
pub const convert_threads = @import("core/convert_threads.zig");
pub const fisher = @import("core/fisher.zig");
pub const metal_ctx = @import("core/metal_ctx.zig");
pub const pack = @import("core/pack.zig");
pub const pool = @import("core/pool.zig");
pub const safetensors = @import("core/safetensors.zig");
pub const safetensors_dir = @import("core/safetensors_dir.zig");
pub const shard = @import("core/shard.zig");
pub const source = @import("core/source.zig");
pub const stages = @import("core/stages.zig");
pub const trunk_from = @import("core/trunk_from.zig");

// Layer 1: codecs/
pub const affine = @import("codecs/affine.zig");
pub const encode_common = @import("codecs/encode_common.zig");
pub const encode = @import("codecs/encode.zig");
pub const fast_dense = @import("codecs/fast_dense.zig");
pub const gptq = @import("codecs/gptq.zig");
pub const gpu_factor = @import("codecs/gpu_factor.zig");
pub const metal_ops = @import("codecs/metal_ops.zig");
pub const metal_search = @import("codecs/metal_search.zig");
pub const mxfp8 = @import("sushi_mxfp8");
pub const pair_kernel = @import("codecs/pair_kernel.zig");
pub const pair_search = @import("codecs/pair_search.zig");
pub const quantize = @import("codecs/quantize.zig");
pub const spec1_kernel = @import("codecs/spec1_kernel.zig");
pub const stq_tensor = @import("codecs/stq_tensor.zig");
pub const target = @import("codecs/target.zig");
pub const vision_affine = @import("codecs/vision_affine.zig");

// Layer 2: pipeline/
pub const convert = @import("pipeline/convert.zig");
pub const cooler_ops = @import("pipeline/cooler_ops.zig");
pub const hessians = @import("pipeline/hessians.zig");
pub const rate_plan = @import("pipeline/rate_plan.zig");
pub const stq_driver = @import("pipeline/stq_driver.zig");

// Layer 3: arch/
pub const qwen4 = @import("arch/qwen4.zig");
pub const driver = qwen4;
pub const capture = @import("arch/qwen4_capture.zig");
pub const layer_stage = @import("arch/qwen4_layer_stage.zig");
pub const qwen4_loop_fold = @import("arch/qwen4_loop_fold.zig");
pub const slice = @import("arch/qwen4_slice.zig");
pub const trunk = @import("arch/qwen4_trunk.zig");
pub const trunk_stq = @import("arch/qwen4_trunk_stq.zig");
pub const dsv41 = @import("arch/dsv41.zig");
pub const dsv41_dspark_fold = @import("arch/dsv41_dspark_fold.zig");
pub const dsv41_loop_fold = @import("arch/dsv41_loop_fold.zig");
pub const step5 = @import("arch/step5.zig");
pub const mistral5_lossless_pack = @import("arch/mistral5_lossless_pack.zig");
pub const mistral5_stq_plan = @import("arch/mistral5_stq_plan.zig");
pub const mistral5_stq_pack = @import("arch/mistral5_stq_pack.zig");
pub const mistral5_stq_probe = @import("arch/mistral5_stq_probe.zig");

// Parallel branch: tune/
pub const tune_types = @import("tune/tune_types.zig");
pub const tune_plan = @import("tune/tune_plan.zig");
pub const tune_dp = @import("tune/tune_dp.zig");
pub const tune_optim = @import("tune/tune_optim.zig");
pub const tune_export = @import("tune/tune_export.zig");
pub const tune_metal_common = @import("tune/tune_metal_common.zig");
pub const tune_ops = @import("tune/tune_ops.zig");
pub const tune_nax = @import("tune/tune_nax.zig");
pub const tune_m5_nax = @import("tune/tune_m5_nax.zig");
pub const tune_m5_ops = @import("tune/tune_m5_ops.zig");
pub const tune_mistral5 = @import("tune/tune_mistral5.zig");
pub const tune_dsv41 = @import("tune/tune_dsv41.zig");
pub const tune_trainer = @import("tune/tune_trainer.zig");

test {
    _ = mistral5_lossless_pack;
    _ = mistral5_stq_plan;
    _ = mistral5_stq_pack;
    _ = mistral5_stq_probe;
    _ = affine;
    _ = encode_common;
    _ = fast_dense;
    _ = mxfp8;
    _ = safetensors_dir;
    _ = capture;
    _ = calib;
    _ = cli_mod;
    _ = convert;
    _ = cooler_ops;
    _ = driver;
    _ = dsv41;
    _ = dsv41_dspark_fold;
    _ = dsv41_loop_fold;
    _ = qwen4_loop_fold;
    if (comptime !@hasDecl(@import("tensor_host"), "has_step5") or @import("tensor_host").has_step5) _ = step5;
    _ = encode;
    _ = fisher;
    _ = hessians;
    _ = layer_stage;
    _ = gpu_factor;
    _ = gptq;
    _ = slice;
    _ = metal_ctx;
    _ = metal_ops;
    _ = metal_search;
    _ = pack;
    _ = pair_search;
    _ = pair_kernel;
    _ = spec1_kernel;
    _ = quantize;
    _ = rate_plan;
    _ = safetensors;
    _ = trunk_from;
    _ = shard;
    _ = source;
    _ = stages;
    _ = target;
    _ = pool;
    _ = trunk;
    _ = vision_affine;
    _ = trunk_stq;
    _ = stq_driver;
    _ = stq_tensor;
    _ = tune_types;
    _ = tune_plan;
    _ = tune_dp;
    _ = tune_optim;
    _ = tune_export;
    _ = tune_metal_common;
    _ = tune_ops;
    _ = tune_nax;
    _ = @import("tune/tune_nax_test.zig");
    _ = tune_m5_nax;
    _ = tune_m5_ops;
    _ = tune_mistral5;
    _ = tune_dsv41;
    _ = tune_trainer;
}

test "tune_host: M5 FAST6 gather reverses the global signed rotation" {
    var rng = std.Random.DefaultPrng.init(16);
    var x: [256]f32 = undefined;
    for (&x) |*v| v.* = rng.random().floatNorm(f32);
    var codes: [tune_m5_ops.Fast6.wordsForK(256)]u32 = undefined;
    var scratch: [2][128]f32 = undefined;
    const sc = try fast_dense.encodeFast6G1(&x, &codes, &scratch);
    try tune_mistral5.verifyFast6Gather(std.testing.allocator, &codes, sc, &x);
}
