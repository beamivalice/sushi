const std = @import("std");
const pipeline_manifest = @import("pipeline_manifest.zig");
// pub: src/trellis reaches tensor, log, io_util, unit_split, and unit_call through its host root.
pub const tensor = @import("tensor.zig");
const gpu_mem = @import("gpu_mem.zig");
pub const io_util = @import("io_util.zig");
pub const unit_split = @import("unit_split.zig");
pub const unit_call = @import("unit_call.zig");
const cli_dispatch = @import("cli_dispatch.zig");
const cli_flags = @import("cli_flags.zig");
const cli_serve = @import("cli_serve.zig");
const cli_offline = @import("cli_offline.zig");
const cli_error = @import("cli_error.zig");
pub const log = @import("log.zig");
const metrics_history = @import("metrics_history.zig");
const version_mod = @import("version.zig");
const host_http_call = @import("host_http_call.zig");

// Keep frame-pointer unwinding active under `-Dstrip=true` (aarch64-macos ABI preserves x29 with zero DWARF)
// so kernel profiling and pool/fault caller diagnostics work in stripped ReleaseFast binaries.
pub const std_options: std.Options = .{
    .allow_stack_tracing = true,
};

pub fn version() []const u8 {
    return version_mod.current();
}
pub const removedFlagRefusal = cli_flags.removedFlagRefusal;

/// What a load asks the device, asked once before any load: a load that is the engine's then asks MLX nothing.
fn settleDeviceReads() void {
    if (tensor.noGpuBackend()) return;
    _ = tensor.maxRecommendedWorkingSet();
    _ = @import("sushi_device").current();
}

pub fn main(init: std.process.Init) void {
    runCli(init) catch |err| {
        // A refusal the serve already named exits without a second line.
        if (err != error.RefusalLogged) log.err("{s}\n", .{cli_error.describe(err)});
        std.process.exit(1);
    };
}

fn runCli(init: std.process.Init) !void {
    const allocator = init.gpa;
    const io = init.io;
    initProcess(io, cli_dispatch.commandUsesGpu(init.minimal.args));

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
    defer host_http_call.updateRelaunchIfRequested(allocator, io, args);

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
    try serveDispatched(allocator, io, &dispatch);
}

/// What every command's process sets up first, on its main thread before any other thread exists.
pub fn initProcess(io: std.Io, uses_gpu: bool) void {
    metrics_history.process().markStarted(io, io_util.nowMs(io));
    if (std.c.getenv("HOME")) |home| pipeline_manifest.setRootFromHome(std.mem.span(home)) catch |e| log.warn("no pipeline manifest root: {s}\n", .{@errorName(e)});
    // Stamp the RAM-scaled SSD writer permit once for every subcommand (including `kld` and `libsushi_engine.dylib`,
    // which do not all pass through `cli_serve.initMetalAndLogBoot`).
    @import("runtime_state.zig").shared().disk_writer_permit_bytes = @import("prefix_policy.zig").permitForRam(@import("status.zig").getTotalMemBytes());

    // Bound MLX's reclaimable buffer pool before anything can allocate. ONCE,
    // above every GPU subcommand branch — a per-serve-path call is how
    // `runHeadlessServe` (the mode the app always launches) silently ate the
    // launch flags. See billing/machine.poolFreeCapBytes for why an uncapped
    // free pool is no defense.
    if (uses_gpu) {
        gpu_mem.applyPoolFreeCap();
        gpu_mem.initGpuMemory();
        // The engine's own reading of the GPU, on the main thread before any other asks.
        _ = tensor.engine.matrixUnits();
        settleDeviceReads();
    }
    // Resolve lazily-cached env reads on the main thread before other threads exist.
    @import("arch/config.zig").warmEnvCaches();
}

/// A dispatch that serves or runs a model (`sushi run|serve`, `bench --model`, the engine dylib), from its flags.
pub fn serveDispatched(allocator: std.mem.Allocator, io: std.Io, dispatch: *cli_dispatch.DispatchState) !void {
    // ── Launch Flags & Validation ──
    var launch = switch (cli_flags.tryParseLaunchArgs(allocator, io, dispatch.args, dispatch.arg_start)) {
        .print_version => {
            cli_dispatch.printVersion(io, version());
            return;
        },
        .print_guest_manifest => {
            cli_dispatch.printGuestManifestCompat(io, version());
            return;
        },
        .print_help => {
            cli_dispatch.printUsage(io);
            return;
        },
        .ok => |parsed| parsed,
        .refused => |diag| {
            log.err("{s}\n", .{diag.message()});
            return error.RefusalLogged;
        },
    };
    try cli_flags.validateAndFinalize(allocator, io, &launch, .{
        .in_process = dispatch.embedded != null,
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
        dispatch.embedded != null,
        dispatch.hosted,
        &dispatch.repl_after_serve,
    );
    try cli_serve.initMetalAndLogBoot(io, &launch, version());

    if (launch.serve_mode and launch.model_dir.len == 0) {
        // Headless boot: `--model-dir` given, no `--model`. Start with no
        // primary model; everything (chat + media) loads on demand through the registry.
        try cli_serve.runHeadlessServe(io, allocator, &env, &launch, version());
        return;
    }

    // ── Primary Model CPU State & Serve / Offline Dispatch ──
    var cpu = try cli_serve.loadPrimaryCpuState(allocator, io, &launch, dispatch.hosted);
    defer cpu.deinit(allocator);

    if (launch.serve_mode) {
        try cli_serve.runModelServe(io, allocator, &env, &launch, &cpu, dispatch.bench_run, .{ .embedded_client = dispatch.embedded, .hosted = dispatch.hosted });
    } else {
        try cli_offline.runOfflinePrompt(allocator, io, &launch, cpu.config, cpu.tok, cpu.chat_config);
    }
}

test "the device reads a load makes are asked before it: under a hold they ask MLX nothing" {
    try tensor.requireGpu();
    const trellis_kernels = @import("sushi_trellis").kernels;
    tensor.forgetDeviceForTest();
    settleDeviceReads();
    const was = tensor.engine.enabled;
    tensor.engine.enabled = true;
    defer @import("test_support.zig").restoreEngine(was);
    tensor.engine.hold();
    defer @import("arch/handle.zig").engineHoldEnd();
    try std.testing.expect(!tensor.noGpuBackend());
    try std.testing.expect(tensor.maxRecommendedWorkingSet() > 0);
    _ = trellis_kernels.gemmNaxOn();
}
