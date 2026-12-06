const std = @import("std");
const pipeline_manifest = @import("pipeline_manifest.zig");
// pub: src/exl3 reaches mlx, log and io_util through its host root.
pub const mlx = @import("mlx.zig");
const gpu_mem = @import("gpu_mem.zig");
pub const io_util = @import("io_util.zig");
pub const tokenizer = @import("text/tokenizer.zig");
pub const kld = @import("kld.zig");
pub const bench = @import("bench.zig");
pub const imatrix = @import("imatrix.zig");
pub const model_handle = @import("model_handle.zig");
pub const trunk = @import("trunk.zig");
// pub: the encoder's converters read the engine's model, loader and calibration capture.
pub const has_dsv41 = @hasField(@import("arch/registry.zig").Tag, "dsv41");
pub const dsv41_model = if (has_dsv41) @import("dsv41/dsv41_model.zig") else struct {};
pub const dsv41_config = if (has_dsv41) @import("dsv41/dsv41_config.zig") else struct {};
pub const dsv41_source = if (has_dsv41) @import("dsv41/dsv41_source.zig") else struct {};
pub const dsv41_scope = if (has_dsv41) @import("dsv41/dsv41_scope.zig") else struct {};
pub const cooler_side = @import("cooler_side.zig");
pub const dsv41_kld_capture = if (has_dsv41) @import("dsv41/kld_capture.zig") else struct {};
pub const has_hy4flash = @hasField(@import("arch/registry.zig").Tag, "hy4flash");
pub const hy4_config = if (has_hy4flash) @import("hy4flash/hy4_config.zig") else struct {};
pub const hy4_census = if (has_hy4flash) @import("hy4flash/hy4_census.zig") else struct {};
pub const has_step5 = @hasField(@import("arch/registry.zig").Tag, "step5");
pub const step5_config = if (has_step5) @import("arch/registry.zig").Mod(.step5).step5_config else struct {};
pub const step5_census = if (has_step5) @import("arch/registry.zig").Mod(.step5).step5_census else struct {};
pub const expert_io = @import("expert_io.zig");
pub const model = @import("model.zig");
pub const model_parse = @import("model_parse.zig");
pub const model_weights = @import("model_weights.zig");
const cli_dispatch = @import("cli_dispatch.zig");
const cli_flags = @import("cli_flags.zig");
const cli_serve = @import("cli_serve.zig");
const cli_offline = @import("cli_offline.zig");
const cli_error = @import("cli_error.zig");
pub const log = @import("log.zig");
const metrics_history = @import("metrics_history.zig");
const version_mod = @import("version.zig");
const update_mod = @import("update.zig");

// Keep frame-pointer unwinding active under `-Dstrip=true` (aarch64-macos ABI preserves x29 with zero DWARF)
// so kernel profiling and pool/fault caller diagnostics work in stripped ReleaseFast binaries.
pub const std_options: std.Options = .{
    .allow_stack_tracing = true,
};

pub const VERSION: []const u8 = version_mod.current;
pub const removedFlagRefusal = cli_flags.removedFlagRefusal;

/// What a load asks the device, asked once before any load: a load that is the engine's then asks MLX nothing.
fn settleDeviceReads() void {
    if (mlx.noGpuBackend()) return;
    _ = mlx.maxRecommendedWorkingSet();
    _ = @import("sushi_exl3").device.current();
}

pub fn main(init: std.process.Init) void {
    runCli(init) catch |err| {
        log.err("{s}\n", .{cli_error.describe(err)});
        std.process.exit(1);
    };
}

fn runCli(init: std.process.Init) !void {
    const allocator = init.gpa;
    const io = init.io;
    metrics_history.process.markStarted(io, io_util.nowMs(io));
    if (std.c.getenv("HOME")) |home| pipeline_manifest.setRootFromHome(std.mem.span(home)) catch |e| log.warn("no pipeline manifest root: {s}\n", .{@errorName(e)});

    // Bound MLX's reclaimable buffer pool before anything can allocate. ONCE,
    // above every GPU subcommand branch — a per-serve-path call is how
    // `runHeadlessServe` (the mode the app always launches) silently ate the
    // launch flags. See server.mlxCacheLimitBytes for why MLX's own default
    // (~121 GB on a 128 GB Mac) is no defense.
    if (cli_dispatch.commandUsesGpu(init.minimal.args)) {
        gpu_mem.applyMlxCacheLimit();
        gpu_mem.resolveMlxCadence();
        // The engine's own reading of the GPU, on the main thread before any other asks.
        _ = mlx.engine.matrixUnits();
        settleDeviceReads();
    }
    // Resolve lazily-cached env reads on the main thread before other threads exist.
    @import("arch/kernels.zig").warmEnvCaches();

    // mlx-c's default handler exits the process; latch MLX failures instead (#353).
    mlx.installErrorHandler();

    // Materialize CLI args from the iterator API into a flat slice.
    var args_iter = try std.process.Args.Iterator.initAllocator(init.minimal.args, allocator);
    defer args_iter.deinit();
    var args_list: std.ArrayList([]const u8) = .empty;
    defer {
        for (args_list.items) |a| allocator.free(a);
        args_list.deinit(allocator);
    }
    while (args_iter.next()) |arg| {
        try args_list.ensureUnusedCapacity(allocator, 1);
        args_list.appendAssumeCapacity(try allocator.dupe(u8, arg));
    }
    var args: []const []const u8 = args_list.items;
    // Runs after every other defer: an update asked for by /v1/update or the REPL replaces this process only once
    // the server has shut down the way a SIGTERM exit does.
    defer update_mod.relaunchIfRequested(allocator, io, args);

    if (args.len == 1) {
        cli_dispatch.printUsage(io);
        return;
    }

    // ── Subcommands (`run|pull|list|serve|launch|kld|bench|convert|repack|memory-bill|update`) ──
    var dispatch = switch (try cli_dispatch.dispatchSubcommand(allocator, io, args)) {
        .done => return,
        .proceed => |d| d,
    };
    defer dispatch.deinit(allocator);
    args = dispatch.args;

    // ── Launch Flags & Validation ──
    var launch = switch (cli_flags.parseLaunchArgs(allocator, io, args, dispatch.arg_start)) {
        .print_version => {
            cli_dispatch.printVersion(io, VERSION);
            return;
        },
        .print_guest_manifest => {
            try cli_dispatch.printGuestManifest(allocator, io, VERSION);
            return;
        },
        .print_help => {
            cli_dispatch.printUsage(io);
            return;
        },
        .ok => |parsed| parsed,
    };
    try cli_flags.validateAndFinalize(allocator, io, &launch, .{
        .has_bench_run = dispatch.bench_run != null,
        .has_run_model_dir = dispatch.run_model_dir != null,
        .use_default_models_root = dispatch.use_default_models_root,
    });

    // ── Serving Environment & Metal Init ──
    var env: cli_serve.ServeEnv = .{};
    defer env.deinit(allocator);
    try cli_serve.prepareServeEnv(
        allocator,
        io,
        &env,
        &launch,
        dispatch.run_model_dir,
        dispatch.use_default_models_root,
        dispatch.bench_run,
        &dispatch.repl_after_serve,
    );
    try cli_serve.initMetalAndLogBoot(io, &launch, VERSION);

    if (launch.serve_mode and launch.model_dir.len == 0) {
        // Headless boot: `--model-dir` given, no `--model`. Start with no
        // primary model; everything (chat + media) loads on demand through the registry.
        try cli_serve.runHeadlessServe(io, allocator, &env, &launch, VERSION);
        return;
    }

    // ── Primary Model CPU State & Serve / Offline Dispatch ──
    var cpu = try cli_serve.loadPrimaryCpuState(allocator, io, &launch);
    defer cpu.deinit(allocator);

    if (launch.serve_mode) {
        try cli_serve.runModelServe(io, allocator, &env, &launch, &cpu, dispatch.bench_run);
    } else {
        try cli_offline.runOfflinePrompt(allocator, io, &launch, cpu.config, cpu.tok, cpu.chat_config);
    }
}

test "the device reads a load makes are asked before it: under a hold they ask MLX nothing" {
    try mlx.requireGpu();
    const exl3_kernels = @import("sushi_exl3").kernels;
    mlx.forgetDeviceForTest();
    settleDeviceReads();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("test_support.zig").restoreEngine(was);
    mlx.engine.hold();
    defer @import("arch/handle.zig").engineHoldEnd();
    const breaks = mlx.rest_breaks.load(.monotonic);
    _ = mlx.noGpuBackend();
    _ = mlx.maxRecommendedWorkingSet();
    _ = exl3_kernels.gemmNaxOn();
    try std.testing.expectEqual(breaks, mlx.rest_breaks.load(.monotonic));
}
