const std = @import("std");
const builtin = @import("builtin");
const deps = @import("build/deps_check.zig");
const engine_digest = @import("build/engine_digest.zig");
const metallib = @import("build/metallib.zig");
const tp = @import("build/test_plan.zig");
const webui_gen = @import("build/webui_gen.zig");

comptime {
    // 0.16.0's bundled libc++ fails to compile against the macOS 27 SDK
    // (`use of undeclared identifier 'INFINITY'` in its vendored <random>).
    if (builtin.zig_version.major == 0 and builtin.zig_version.minor < 17) {
        @compileError(std.fmt.comptimePrint(
            "sushi requires Zig 0.17 (have {d}.{d}.{d}). Run ./scripts/fetch-zig.sh, or grab 0.17.1 from https://ziglang.org/download/.",
            .{ builtin.zig_version.major, builtin.zig_version.minor, builtin.zig_version.patch },
        ));
    }
}

pub fn build(b: *std.Build) void {
    // Match libmlx's macOS 26.2 deployment target, required by its NAX kernels.
    // macOS 26.2 on aarch64 requires Apple Silicon (M1+), so default to apple_m1
    // (ARMv8.5-A: LSE atomics, FP16, dotprod, Apple scheduling) instead of generic
    // ARMv8.0 baseline while staying portable across all Apple Silicon Macs.
    // Callers can still override via `-Dcpu=native` (e.g. apple_m5).
    const target = b.standardTargetOptions(.{
        .default_target = .{
            .cpu_model = if (builtin.os.tag == .macos and builtin.cpu.arch == .aarch64)
                .{ .explicit = &std.Target.aarch64.cpu.apple_m1 }
            else
                .determined_by_arch_os,
            .os_version_min = .{ .semver = .{ .major = 26, .minor = 2, .patch = 0 } },
        },
    });
    const optimize = b.standardOptimizeOption(.{});
    const strip_opt = b.option(bool, "strip", "Strip DWARF debug info (default: true for ReleaseFast/ReleaseSmall, false for Debug/ReleaseSafe)");
    const strip = resolveStrip(strip_opt, optimize);

    const macos_sdk = deps.resolveMacosSdk(b, target);
    const macos_sdk_frameworks: ?[]const u8 = if (macos_sdk) |sdk| b.fmt("{s}/System/Library/Frameworks", .{sdk}) else null;
    const enable_mlx = b.option(bool, "enable-mlx", "Link libmlxc and enable MLX interop paths in src/tensor and src/mlx.zig (default: true)") orelse true;
    const encoder_no_mlx = b.option(bool, "encoder-no-mlx", "Build test-encoder with enable_mlx=false and zero libmlxc linkage (default: true)") orelse true;

    if (target.result.os.tag == .macos) {
        if (enable_mlx) deps.verifyMlxStage(b);
    }
    if (builtin.os.tag != .macos) return;

    // Version: SemVer, build.zig.zon's `.version` unless the release workflow
    // passes the tag's version (release.sh checks the two agree).
    const version = b.option([]const u8, "version", "SemVer version string (default: build.zig.zon)") orelse @import("build.zig.zon").version;
    _ = std.SemanticVersion.parse(version) catch {
        std.debug.print("[sushi] -Dversion={s} is not a SemVer version (MAJOR.MINOR.PATCH[-pre])\n", .{version});
        std.process.exit(1);
    };

    const mlx_c_version = b.option([]const u8, "mlx-c-version", "Pinned mlx-c version") orelse deps.readMlxPin(b, "mlxc=") orelse "unknown";
    const mlx_sha = deps.readMlxPin(b, "mlx=") orelse "";

    const folders = deps.srcFolders(b);
    const build_roots = deps.archBuildRoots(b, folders);
    const tool = deps.toolRoot(b, build_roots);
    const git_sha = b.option([]const u8, "git-sha", "Engine build id for the round-cost table: a release sha stands for the executable bytes, which are then not hashed; the MLX dylib and metallib fingerprints are always mixed in") orelse "";
    const archs = archList(b);
    const opts_cfg: BuildOptionsConfig = .{
        .tool = tool orelse "",
        .mlx_c_version = mlx_c_version,
        .mlx_sha = mlx_sha,
        .git_sha = git_sha,
    };
    const build_options = addBuildOptions(b, opts_cfg, archs, false, false, enable_mlx);
    const test_options_mod = addBuildOptions(b, opts_cfg, archs, false, true, enable_mlx).createModule();
    test_options_mod.strip = strip;
    const ubench_options = addBuildOptions(b, opts_cfg, archs, false, true, enable_mlx);
    const git_describe = b.option([]const u8, "git-describe", "Build-time git describe string for --version (default: git describe --tags --always --dirty)") orelse deps.readGitDescribe(b);

    // Keep `.version` and `.git_describe` in a dedicated options module imported only by `src/version.zig`
    // (and attached only to targets that reach it: `sushi`, `test-host-core`, `test-server`), so bumping
    // `.version` or committing keeps all other test binaries cache-warm and `--continue`-reusable.
    const version_options = b.addOptions();
    version_options.addOption([]const u8, "version", version);
    version_options.addOption([]const u8, "git_describe", git_describe);
    const version_options_mod = version_options.createModule();
    version_options_mod.strip = strip;

    const host_options_mod = addBuildOptions(b, opts_cfg, archs, true, false, false).createModule();
    host_options_mod.strip = strip;
    const build_options_mod = build_options.createModule();
    build_options_mod.strip = strip;

    // Deterministic fail-closed per-arch engine digests in a dedicated options module so non-engine
    // edits (WebUI, MCP, HTTP, CLI, chat/templates, tests) preserve `.same` pipeline manifest hits
    // and never trigger recompilation of `pipeline_manifest` / `cooler_pipelines`.
    const engine_tree = engine_digest.scan(b);
    const ship_engine_digest_mod = engine_digest.addOptionsModule(b, &engine_tree, .{
        .mlx_c_version = mlx_c_version,
        .mlx_sha = mlx_sha,
        .host_tier = false,
        .include_test_kernels = false,
    }, strip);
    const test_engine_digest_mod = engine_digest.addOptionsModule(b, &engine_tree, .{
        .mlx_c_version = mlx_c_version,
        .mlx_sha = mlx_sha,
        .host_tier = false,
        .include_test_kernels = true,
    }, strip);
    const host_engine_digest_mod = engine_digest.addOptionsModule(b, &engine_tree, .{
        .mlx_c_version = mlx_c_version,
        .mlx_sha = mlx_sha,
        .host_tier = true,
        .include_test_kernels = false,
    }, strip);

    const stb_mod = addCHeaderModule(b, b.path("lib/stb_image.h"), b.path("lib"), target, optimize, strip);
    const webp_obj = addWebpObject(b, target, optimize, strip);
    const webp_abi_mod = addWebpAbiModule(b, target, optimize, strip);
    const native_shims = addNativeShims(b, target, optimize, strip, macos_sdk, macos_sdk_frameworks);
    const device_mod = addDeviceModule(b, target, optimize, strip);
    const mxfp8_mod = addMxfp8Module(b, target, optimize, strip);
    const webui_mod = webui_gen.addWebuiModule(b, target, optimize, strip);

    const serve_imports: []const std.Build.Module.Import = &.{
        .{ .name = "build_options", .module = build_options_mod },
        .{ .name = "engine_digest", .module = ship_engine_digest_mod },
        .{ .name = "version_options", .module = version_options_mod },
        .{ .name = "webui_generated", .module = webui_mod },
        .{ .name = "stb", .module = stb_mod },
        .{ .name = "webp", .module = webp_abi_mod },
        .{ .name = "sushi_device", .module = device_mod },
        .{ .name = "sushi_mxfp8", .module = mxfp8_mod },
    };
    const mod = b.createModule(.{
        .root_source_file = b.path(if (tool != null) "src/tool_root.zig" else "src/main.zig"),
        .target = target,
        .optimize = optimize,
        .strip = strip,
        .imports = serve_imports,
    });
    attachEngineDeps(b, mod, webp_obj, native_shims, target, macos_sdk_frameworks, enable_mlx);
    _ = addExl3Module(b, mod, device_mod, target, optimize, strip);

    const exe = b.addExecutable(.{ .name = "sushi", .root_module = mod });
    exe.headerpad_max_install_names = true;
    exe.stack_size = 32 * 1024 * 1024;

    const sushi_metallibs = metallib.addSushiMetallib(b, archs, folders);
    const install_metallib = b.addInstallFileWithDir(sushi_metallibs.ship, .lib, "sushi.metallib");
    const install_manifest = b.addInstallFileWithDir(sushi_metallibs.manifest, .lib, "sushi.metallib.manifest.json");
    const install_ubench_metallib = b.addInstallFileWithDir(sushi_metallibs.with_tests, .lib, "sushi-ubench.metallib");
    b.getInstallStep().dependOn(&install_metallib.step);
    b.getInstallStep().dependOn(&install_manifest.step);
    b.installArtifact(sushi_metallibs.gen_exe);
    const metallib_step = b.step("sushi-metallib", "Compile and install zig-out/lib/sushi.metallib");
    metallib_step.dependOn(&install_metallib.step);
    metallib_step.dependOn(&install_manifest.step);

    b.installArtifact(exe);
    b.installArtifact(addSushibar(b, target, optimize, strip, macos_sdk_frameworks));

    // mlx-serve's engine table (`src/engine_dylib.zig`): the serve path of `sushi`, linking no MLX.
    const engine_step = b.step("engine-dylib", "Compile and install zig-out/lib/libsushi_engine.dylib (mlx-serve's engine; needs -Denable-mlx=false) and zig-out/lib/sushi.metallib");
    if (enable_mlx) {
        engine_step.dependOn(&b.addFail("engine-dylib links no MLX: pass -Denable-mlx=false").step);
    } else {
        const engine_mod = b.createModule(.{ .root_source_file = b.path("src/engine_dylib.zig"), .target = target, .optimize = optimize, .strip = strip, .imports = serve_imports });
        attachEngineDeps(b, engine_mod, webp_obj, native_shims, target, macos_sdk_frameworks, false);
        _ = addExl3Module(b, engine_mod, device_mod, target, optimize, strip);
        const engine_lib = b.addLibrary(.{ .linkage = .dynamic, .name = "sushi_engine", .root_module = engine_mod });
        engine_lib.headerpad_max_install_names = true;
        engine_step.dependOn(&b.addInstallArtifact(engine_lib, .{}).step);
        engine_step.dependOn(&install_metallib.step);
        engine_step.dependOn(&install_manifest.step);
    }

    const bento_step = b.step("bento", "Compile and install zig-out/bin/bento (standalone zero-MLX converter) and zig-out/lib/sushi.metallib");
    const bento_has_folders = hasFolder(folders, "qwen4") and hasFolder(folders, "dsv41") and hasFolder(folders, "hy4flash");
    const bento_archs_ok = bentoArchsSelected(archs);
    if (!bento_has_folders) {
        bento_step.dependOn(&b.addFail("bento requires src/qwen4, src/dsv41, and src/hy4flash").step);
    } else if (!bento_archs_ok) {
        bento_step.dependOn(&b.addFail("bento requires -Darchs to be unset or include qwen4, dsv41, and hy4flash (sushi.metallib must include their kernels)").step);
    } else {
        const bento_exe = addBento(
            b,
            opts_cfg,
            ship_engine_digest_mod,
            version_options_mod,
            device_mod,
            mxfp8_mod,
            native_shims,
            target,
            optimize,
            strip,
            macos_sdk_frameworks,
        );
        const install_bento = b.addInstallArtifact(bento_exe, .{});
        bento_step.dependOn(&install_bento.step);
        bento_step.dependOn(&install_metallib.step);
        bento_step.dependOn(&install_manifest.step);
        // Compile & install `bento` in parallel with `sushi` whenever `tool == null` and bento's archs are selected.
        if (tool == null) b.getInstallStep().dependOn(&install_bento.step);
    }

    const run_cmd = b.addRunArtifact(exe);
    run_cmd.step.dependOn(b.getInstallStep());
    run_cmd.addPassthruArgs();
    const run_step = b.step("run", "Run sushi");
    run_step.dependOn(&run_cmd.step);

    // Unit tests — each MLX domain compiles its own `src/tests*.zig` root so Zig's AstGen import scan
    // stays scoped to that domain, keeping all other domain binaries cache-warm across single-domain edits.
    const test_env: MlxTestEnv = .{
        .b = b,
        .target = target,
        .optimize = optimize,
        .strip = strip,
        .macos_sdk_frameworks = macos_sdk_frameworks,
        .opts_cfg = opts_cfg,
        .archs = archs,
        .enable_mlx = enable_mlx,
        .build_options_mod = test_options_mod,
        .engine_digest_mod = test_engine_digest_mod,
        .version_options_mod = version_options_mod,
        .webui_mod = webui_mod,
        .stb_mod = stb_mod,
        .webp_mod = webp_abi_mod,
        .webp_obj = webp_obj,
        .native_shims = native_shims,
        .device_mod = device_mod,
        .mxfp8_mod = mxfp8_mod,
    };
    const exl3_test_mod = makeMlxTestModule(test_env, "src/tests_exl3_host.zig", false, false, false, null, enable_mlx).exl3;
    const encoder_mod = makeMlxTestModule(test_env, "src/tests_encoder_host.zig", false, false, true, null, !encoder_no_mlx).encoder.?;
    const encoder_nomlx_mod = makeMlxTestModule(test_env, "src/tests_encoder_host.zig", false, false, true, null, false).encoder.?;

    const test_filter = b.option([]const []const u8, "test-filter", "Only run tests whose name contains this substring (repeat for several)");
    const test_model = b.option(tp.TestModel, "model", "Make one model folder's test step (qwen4: test-qwen, mimo2: test-mimo, glm5: test-glm, dsv41: test-deepseek, hy4flash: test-hy4, step5: test-step5, mistral5: test-mistral5) and every shared step, which `zig build test` all runs (-Dtest-step=<step> runs one alone); or only the exl3 or encoder module's");
    const qwen_preprocess_fixture = b.option([]const u8, "qwen-preprocess-fixture", "CPU reference fixture for the gated Qwen preprocessing parity test");
    const test_log = b.option([]const u8, "test-log", "Append a line per test (UTC, step, PASS/SKIP/FAIL, ms, name) and each step's DONE totals to this absolute path");
    const test_cache = b.option(bool, "test-cache", "Reuse local .zig-cache/test-results/ stamps for unchanged unit test runs (default: true; false passes --no-test-cache)") orelse true;
    const fixture_cut = b.option(bool, "fixture-cut", "QWEN4_TEST_MODEL names a Qwen cut or pack: the test steps that load it declare 16 GiB; a test step that sees it without this fails") orelse false;
    const test_profile = b.option(tp.TestProfile, "test-profile", "Resource-lane concurrency profile for `zig build test` (auto: 80g safe multi-agent default or off for single-step/filtered runs; 32g: 4/2; 80g: 12/6; 200g: 20/8; off: uncapped)") orelse .auto;
    const gpu_jobs = b.option(u32, "gpu-jobs", "Override max concurrent GPU/Metal test processes (0 = uncapped)");
    const pso_jobs = b.option(u32, "pso-jobs", "Override max concurrent Metal PSO-compiling test processes (0 = uncapped)");
    const test_only = b.option([]const []const u8, "test-step", "Run only this test run step (repeat for several), as zig-out/test-plan.json names it: -Dmodel=dsv41 -Dtest-step=test-deepseek runs the DeepSeek folder's tests and no shared step") orelse &.{};
    const test_skip = b.option([]const []const u8, "test-skip-step", "Leave out this test run step (repeat for several): tests/gate.sh --continue reuses its tests' results") orelse &.{};
    const slot_caps = tp.resolveSlotCaps(test_profile, gpu_jobs, pso_jobs, test_filter != null or test_only.len == 1);
    const user_filter_env = tp.joinUserFilters(b, test_filter);
    var runs: tp.TestRuns = .{
        .b = b,
        .log = test_log,
        .fixture_cut = fixture_cut,
        .test_cache = test_cache,
        .slot_caps = slot_caps,
        .user_filter_env = user_filter_env,
        .skip = test_skip,
        .only = test_only,
    };
    if (test_log) |path| if (!std.fs.path.isAbsolute(path)) std.debug.panic("-Dtest-log={s} is not an absolute path", .{path});

    const test_build = b.step("test-build", "Compile unit tests without running them");
    test_build.dependOn(&install_metallib.step);
    const test_step = b.step("test", "Run unit tests");
    const test_host_step = b.step("test-host", "Run the unit tests that link no MLX");
    const lint_step = addLint(b, target, strip_opt);
    test_step.dependOn(lint_step);
    test_host_step.dependOn(lint_step);
    const count_guard = addCountGuard(b, target);

    // Keep GPU tests out of the host binary even when the runtime filter is broad.
    const cpu_filters = [_][]const u8{ "test.pair_kernel:", "test.hessians_cpu:", "test.metal_search_cpu:", "test.convert: nonfinite Hessian", "test.dsv41 fisher resume key", "test.dsv41 fisher combo", "test.dsv41 fisher prewarm", "test.cli dsv41 embed-bits", "test.dsv41 embed-bits", "test.convert: Fisher Scaler", "test.fisher:", "test.cli dsv41 fisher", "test.driver fisher resume key", "test.tune_host:", "test.tune_cli:", "test.tune_m5_cpu", "test.tune_metal_common:", "test.source:", "test.convert cli:", "test.bento pair1 i8", "test.pair1 window 18 CLI", "test.pair1 window auto", "test.M5 PAIR1 CLI", "test.M5 PAIR1 CPU rate table", "test.M5 PAIR1 CPU dead banks", "test.M5 hybrid probe projection" };
    const encoder_host_name = "test-host-encoder";
    runs.registerKnown(encoder_host_name, .{ "test-host", null, null });
    const run_encoder_host = if (test_filter) |u| tp.filesMatchUserFilter(
        b,
        "src/bento",
        &.{ "root", "cli", "core/fisher", "core/source", "codecs/affine", "codecs/metal_ops", "codecs/metal_search", "codecs/pair_kernel", "pipeline/convert", "pipeline/hessians", "arch/dsv41", "arch/hy4", "arch/mistral5_stq_pack", "arch/mistral5_stq_probe", "arch/qwen4", "tune/tune_dp", "tune/tune_dsv41", "tune/tune_export", "tune/tune_m5_ops", "tune/tune_metal_common", "tune/tune_mistral5", "tune/tune_nax", "tune/tune_ops", "tune/tune_optim", "tune/tune_plan", "tune/tune_trainer", "tune/tune_types" },
        b.fmt("*{s}", .{std.mem.join(b.allocator, "\n*", &cpu_filters) catch @panic("OOM")}),
        u,
    ) else true;
    if (run_encoder_host and runs.isSelected(encoder_host_name, .{ "test-host", null, null })) {
        const encoder_host = b.addTest(.{
            .name = encoder_host_name,
            .root_module = encoder_nomlx_mod,
            .filters = &cpu_filters,
            .test_runner = testRunner(b),
            .max_rss = 12 * tp.gib,
        });
        const run = b.addRunArtifact(encoder_host);
        run.has_side_effects = true;
        run.setName("run " ++ encoder_host_name);
        run.addArg("--env=SUSHI_TEST_STEP=" ++ encoder_host_name);
        if (user_filter_env) |uf| run.addArg(b.fmt("--env=SUSHI_TEST_FILTER={s}", .{uf}));
        if (test_log) |path| run.addArg(b.fmt("--env=SUSHI_TEST_LOG={s}", .{path}));
        tp.addMemoArgs(run, test_cache);
        tp.addLaneArgs(b, run, .cpu, slot_caps);
        run.step.max_rss = tp.host_run_gib * tp.gib;
        test_host_step.dependOn(&run.step);
        if (test_filter == null) test_host_step.dependOn(countGuard(b, count_guard, encoder_host));
    }

    const all_host_paths = tp.allHostPaths(b, folders);
    for (tp.host_buckets) |bucket| {
        const bucket_paths = tp.hostBucketPaths(b, bucket, folders, archs);
        const sel = tp.buildHostSelection(b, bucket, bucket_paths);
        if (sel.filters.len == 0) continue;
        runs.registerKnown(bucket.name, .{ "test-host", null, null });
        if (test_filter) |u| {
            if (!tp.hostBucketMatchesUserFilter(b, bucket, bucket_paths, sel.select, u, folders, archs)) continue;
        }
        const host_mod = b.createModule(.{
            .root_source_file = b.path(bucket.root),
            .target = target,
            .optimize = optimize,
            .strip = strip,
            .imports = &.{
                .{ .name = "build_options", .module = host_options_mod },
                .{ .name = "engine_digest", .module = host_engine_digest_mod },
                .{ .name = "sushi_device", .module = device_mod },
                .{ .name = "sushi_mxfp8", .module = mxfp8_mod },
            },
        });
        if (bucket.needs_version) host_mod.addImport("version_options", version_options_mod);
        if (bucket.needs_webui) host_mod.addImport("webui_generated", webui_mod);
        if (bucket.needs_engine_deps) {
            _ = addExl3Module(b, host_mod, device_mod, target, optimize, strip);
            host_mod.addImport("stb", stb_mod);
            host_mod.linkLibrary(native_shims.media);
            if (bucket.has_arch_bills) host_mod.linkLibrary(native_shims.dflash_cache_space);
            host_mod.linkLibrary(native_shims.volume_space);
            linkVideoFrames(host_mod);
            linkImageIO(host_mod, target);
            host_mod.addImport("webp", webp_abi_mod);
            host_mod.addObject(webp_obj);
            attachTpShim(host_mod, native_shims.tp);
        }
        linkApple(host_mod, macos_sdk_frameworks);
        const host_tests = b.addTest(.{
            .name = bucket.name,
            .root_module = host_mod,
            .filters = sel.filters,
            .test_runner = testRunner(b),
            .max_rss = bucket.compile_gib * tp.gib,
        });
        test_build.dependOn(&b.addInstallArtifact(host_tests, .{ .dest_dir = .{ .override = .{ .custom = "tests" } } }).step);
        const host_env: []const [2][]const u8 = &.{.{ "SUSHI_TEST_SELECT", sel.select }};
        if (runs.add(host_tests, host_tests.name, host_env, false, tp.host_run_gib, false, .cpu, .{ "test-host", null, null })) |run_host_tests| {
            test_host_step.dependOn(&run_host_tests.step);
            test_step.dependOn(&run_host_tests.step);
            if (test_filter == null) {
                const host_count = countGuard(b, count_guard, host_tests);
                test_host_step.dependOn(host_count);
                test_step.dependOn(host_count);
            }
        }
    }

    // Pure, MLX-free host-tier coverage of `src/exl3/policy.zig` under `zig build test-host`.
    runs.registerKnown("test-exl3-policy-host", .{ "test-host", null, null });
    const run_policy = if (test_filter) |u| tp.fileHasMatchingTest(b, "src/exl3/policy.zig", "policy.", "", u) else true;
    if (run_policy and runs.isSelected("test-exl3-policy-host", .{ "test-host", null, null })) {
        const policy_host_mod = b.createModule(.{
            .root_source_file = b.path("src/exl3/policy.zig"),
            .target = target,
            .optimize = optimize,
            .strip = strip,
            .link_libc = true,
            .imports = &.{.{ .name = "sushi_device", .module = device_mod }},
        });
        linkApple(policy_host_mod, macos_sdk_frameworks);
        const policy_host_tests = b.addTest(.{
            .name = "test-exl3-policy-host",
            .root_module = policy_host_mod,
            .filters = &.{"policy.test."},
            .test_runner = testRunner(b),
            .max_rss = 1 * tp.gib,
        });
        const run_policy_host = b.addRunArtifact(policy_host_tests);
        run_policy_host.has_side_effects = true;
        run_policy_host.setName("run test-exl3-policy-host");
        run_policy_host.addArg("--env=SUSHI_TEST_STEP=test-exl3-policy-host");
        if (user_filter_env) |uf| run_policy_host.addArg(b.fmt("--env=SUSHI_TEST_FILTER={s}", .{uf}));
        if (test_log) |path| run_policy_host.addArg(b.fmt("--env=SUSHI_TEST_LOG={s}", .{path}));
        tp.addMemoArgs(run_policy_host, test_cache);
        tp.addLaneArgs(b, run_policy_host, .cpu, slot_caps);
        run_policy_host.step.max_rss = tp.host_run_gib * tp.gib;
        test_host_step.dependOn(&run_policy_host.step);
        if (test_filter == null) test_host_step.dependOn(countGuard(b, count_guard, policy_host_tests));
    }

    const ScheduledRun = struct { run: *std.Build.Step.Run, weight: u16 };
    var scheduled_runs: std.ArrayList(ScheduledRun) = .empty;
    var count_guards: std.ArrayList(*std.Build.Step) = .empty;

    // Top-level `src/device.zig` (`sushi_device` module) unit tests: MLX-free, run in both `test-host` and `test`.
    runs.registerKnown("test-host-device", .{ "test-host", null, null });
    const run_device = if (test_filter) |u| tp.fileHasMatchingTest(b, "src/device.zig", "device.", "", u) else true;
    if (run_device) {
        const device_test_mod = addDeviceModule(b, target, optimize, strip);
        linkApple(device_test_mod, macos_sdk_frameworks);
        const device_tests = b.addTest(.{
            .name = "test-host-device",
            .root_module = device_test_mod,
            .filters = &.{"device.test."},
            .test_runner = testRunner(b),
            .max_rss = 1 * tp.gib,
        });
        test_build.dependOn(&b.addInstallArtifact(device_tests, .{ .dest_dir = .{ .override = .{ .custom = "tests" } } }).step);
        if (runs.add(device_tests, device_tests.name, &.{}, false, tp.host_run_gib, false, .cpu, .{ "test-host", null, null })) |run_device_tests| {
            test_host_step.dependOn(&run_device_tests.step);
            scheduled_runs.append(b.allocator, .{ .run = run_device_tests, .weight = 1 }) catch @panic("OOM");
            if (test_filter == null) {
                const device_count = countGuard(b, count_guard, device_tests);
                test_host_step.dependOn(device_count);
                count_guards.append(b.allocator, device_count) catch @panic("OOM");
            }
        }
    }

    // Pure-Zig WebP decoder (`src/webp/root.zig`) unit tests: MLX-free, run in `test-host`, `test`, and `test-build`.
    runs.registerKnown("test-host-webp", .{ "test-host", null, null });
    const run_webp = if (test_filter) |u| tp.dirMatchesUserFilter(b, "src/webp", u) else true;
    if (run_webp) {
        const webp_test_mod = b.createModule(.{
            .root_source_file = b.path("src/webp/root.zig"),
            .target = target,
            .optimize = optimize,
            .strip = strip,
        });
        const webp_tests = b.addTest(.{
            .name = "test-host-webp",
            .root_module = webp_test_mod,
            .test_runner = testRunner(b),
            .max_rss = 1 * tp.gib,
        });
        test_build.dependOn(&b.addInstallArtifact(webp_tests, .{ .dest_dir = .{ .override = .{ .custom = "tests" } } }).step);
        if (runs.add(webp_tests, webp_tests.name, &.{}, false, tp.host_run_gib, false, .cpu, .{ "test-host", null, null })) |run_webp_tests| {
            test_host_step.dependOn(&run_webp_tests.step);
            scheduled_runs.append(b.allocator, .{ .run = run_webp_tests, .weight = 1 }) catch @panic("OOM");
            if (test_filter == null) {
                const webp_count = countGuard(b, count_guard, webp_tests);
                test_host_step.dependOn(webp_count);
                count_guards.append(b.allocator, webp_count) catch @panic("OOM");
            }
        }
    }

    // Leaf `src/bento/codecs/mxfp8.zig` (`sushi_mxfp8` module) unit tests: MLX-free, run in both `test-host` and `test`.
    runs.registerKnown("test-host-mxfp8", .{ "test-host", null, null });
    const run_mxfp8 = if (test_filter) |u| tp.fileHasMatchingTest(b, "src/bento/codecs/mxfp8.zig", "mxfp8.", "", u) else true;
    if (run_mxfp8) {
        const mxfp8_test_mod = addMxfp8Module(b, target, optimize, strip);
        const mxfp8_tests = b.addTest(.{
            .name = "test-host-mxfp8",
            .root_module = mxfp8_test_mod,
            .filters = &.{"mxfp8.test."},
            .test_runner = testRunner(b),
            .max_rss = 1 * tp.gib,
        });
        test_build.dependOn(&b.addInstallArtifact(mxfp8_tests, .{ .dest_dir = .{ .override = .{ .custom = "tests" } } }).step);
        if (runs.add(mxfp8_tests, mxfp8_tests.name, &.{}, false, tp.host_run_gib, false, .cpu, .{ "test-host", null, null })) |run_mxfp8_tests| {
            test_host_step.dependOn(&run_mxfp8_tests.step);
            scheduled_runs.append(b.allocator, .{ .run = run_mxfp8_tests, .weight = 1 }) catch @panic("OOM");
            if (test_filter == null) {
                const mxfp8_count = countGuard(b, count_guard, mxfp8_tests);
                test_host_step.dependOn(mxfp8_count);
                count_guards.append(b.allocator, mxfp8_count) catch @panic("OOM");
            }
        }
    }

    if (test_model != .exl3 and test_model != .enc) {
        const non_arch_claims = tp.nonArchDomainClaims(b);
        for (tp.test_domains) |d| {
            const files = tp.domainFiles(b, d, all_host_paths, non_arch_claims, archs, test_model);
            const steps = tp.planDomainSteps(b, d, files, test_filter, &runs);
            if (steps.len == 0) continue;

            var filters: std.ArrayList([]const u8) = .empty;
            for (files) |f| filters.append(b.allocator, tp.testPrefix(b, f)) catch @panic("OOM");
            const domain_root = makeMlxTestModule(
                test_env,
                d.root,
                d.needs_version,
                d.needs_webui,
                d.needs_encoder,
                tp.domainScopedArch(archs, d.scoped_arch),
                enable_mlx,
            ).root;
            const compile = b.addTest(.{
                .name = b.fmt("test-{s}", .{d.name}),
                .root_module = domain_root,
                .filters = filters.items,
                .test_runner = testRunner(b),
                .max_rss = d.compile_gib * tp.gib,
            });
            if (d.scoped_arch == null) compile.stack_size = 32 * 1024 * 1024;
            test_build.dependOn(&b.addInstallArtifact(compile, .{ .dest_dir = .{ .override = .{ .custom = "tests" } } }).step);

            var runs_any = false;
            for (steps) |step| {
                var env: std.ArrayList([2][]const u8) = .empty;
                env.append(b.allocator, .{ "SUSHI_TEST_SELECT", step.select }) catch @panic("OOM");
                if (step.env) |kv| env.append(b.allocator, kv) catch @panic("OOM");
                if (qwen_preprocess_fixture) |fixture| env.append(b.allocator, .{ "QWEN_PREPROCESS_FIXTURE", fixture }) catch @panic("OOM");
                const run = runs.add(compile, step.name, env.items, step.holds_cut orelse d.cut, step.run_gib orelse d.run_gib, d.metallib, step.lane, .{ step.group, step.domain_group, step.alias_group }) orelse continue;
                if (d.metallib) {
                    run.addFileArg2(sushi_metallibs.with_tests, .{ .prefix = "--env=SUSHI_METALLIB=", .make_absolute = true });
                } else {
                    run.addArg("--env=SUSHI_METALLIB=/dev/null");
                }
                if (qwen_preprocess_fixture) |fixture| {
                    run.addFileInput(.{ .cwd_relative = b.fmt("{s}/manifest.json", .{fixture}) });
                    run.addFileInput(.{ .cwd_relative = b.fmt("{s}/source_rgb.bin", .{fixture}) });
                    run.addFileInput(.{ .cwd_relative = b.fmt("{s}/pixel_values.bin", .{fixture}) });
                }
                scheduled_runs.append(b.allocator, .{ .run = run, .weight = step.weight }) catch @panic("OOM");
                runs_any = true;
            }
            if (runs_any) count_guards.append(b.allocator, countGuard(b, count_guard, compile)) catch @panic("OOM");
        }
    }

    if (test_model == null or test_model == .exl3) {
        for (tp.exl3_test_bins) |area| {
            const steps = tp.planExl3Steps(b, area, test_filter, &runs);
            if (steps.len == 0) continue;
            var filters: std.ArrayList([]const u8) = .empty;
            for (area.files) |stem| filters.append(b.allocator, b.fmt("{s}.test.", .{stem})) catch @panic("OOM");
            const compile = b.addTest(.{
                .name = b.fmt("test-exl3-{s}", .{area.area}),
                .root_module = exl3_test_mod,
                .filters = filters.items,
                .test_runner = testRunner(b),
                .max_rss = area.compile_gib * tp.gib,
            });
            test_build.dependOn(&b.addInstallArtifact(compile, .{ .dest_dir = .{ .override = .{ .custom = "tests" } } }).step);
            var runs_any = false;
            for (steps) |step| {
                var env: std.ArrayList([2][]const u8) = .empty;
                if (step.select.len > 0) env.append(b.allocator, .{ "SUSHI_TEST_SELECT", step.select }) catch @panic("OOM");
                if (step.env) |kv| env.append(b.allocator, kv) catch @panic("OOM");
                const run_exl3 = runs.add(compile, step.name, env.items, step.holds_cut orelse area.cut, step.run_gib orelse area.run_gib, area.metallib, step.lane, .{ step.group, step.domain_group, null }) orelse continue;
                if (area.metallib) {
                    run_exl3.addFileArg2(sushi_metallibs.with_tests, .{ .prefix = "--env=SUSHI_METALLIB=", .make_absolute = true });
                } else {
                    run_exl3.addArg("--env=SUSHI_METALLIB=/dev/null");
                }
                scheduled_runs.append(b.allocator, .{ .run = run_exl3, .weight = step.weight }) catch @panic("OOM");
                runs_any = true;
            }
            if (runs_any) count_guards.append(b.allocator, countGuard(b, count_guard, compile)) catch @panic("OOM");
        }
    }

    if (test_model == null or test_model == .enc) runs.registerKnown("test-encoder", .{ null, null, null });
    const run_encoder = (test_model == null or test_model == .enc) and
        (if (test_filter) |u| tp.encoderMatchesUserFilter(b, u) else true);
    if (run_encoder) {
        const encoder_tests = b.addTest(.{
            .test_runner = testRunner(b),
            .max_rss = 12 * tp.gib,
            .name = "test-encoder",
            .root_module = encoder_mod,
        });
        encoder_tests.stack_size = 32 * 1024 * 1024;
        test_build.dependOn(&b.addInstallArtifact(encoder_tests, .{ .dest_dir = .{ .override = .{ .custom = "tests" } } }).step);
        if (runs.add(encoder_tests, encoder_tests.name, &.{}, false, 7, encoder_no_mlx, .gpu, .{ null, null, null })) |run_enc| {
            if (encoder_no_mlx) {
                run_enc.addFileArg2(sushi_metallibs.with_tests, .{ .prefix = "--env=SUSHI_METALLIB=", .make_absolute = true });
            } else {
                run_enc.addArg("--env=SUSHI_METALLIB=/dev/null");
            }
            scheduled_runs.append(b.allocator, .{ .run = run_enc, .weight = 45 }) catch @panic("OOM");
            count_guards.append(b.allocator, countGuard(b, count_guard, encoder_tests)) catch @panic("OOM");
        }
    }

    // Zero-libmlxc encoder test binary (`enable_mlx = false`, no `addMlxLib`, no `libc++`).
    const encoder_nomlx_tests = b.addTest(.{
        .test_runner = testRunner(b),
        .max_rss = 12 * tp.gib,
        .name = "test-encoder-nomlx",
        .root_module = encoder_nomlx_mod,
    });
    encoder_nomlx_tests.stack_size = 32 * 1024 * 1024;
    const install_encoder_nomlx = b.addInstallArtifact(encoder_nomlx_tests, .{ .dest_dir = .{ .override = .{ .custom = "tests" } } });
    const build_encoder_nomlx_step = b.step("build-encoder-nomlx", "Compile and install zig-out/tests/test-encoder-nomlx with enable_mlx=false and zero libmlxc linkage");
    build_encoder_nomlx_step.dependOn(&install_encoder_nomlx.step);
    build_encoder_nomlx_step.dependOn(&install_metallib.step);

    const run_encoder_nomlx = b.addRunArtifact(encoder_nomlx_tests);
    run_encoder_nomlx.has_side_effects = true;
    run_encoder_nomlx.setName("run test-encoder-nomlx");
    run_encoder_nomlx.addArg("--env=SUSHI_TEST_STEP=test-encoder-nomlx");
    run_encoder_nomlx.addFileArg2(sushi_metallibs.with_tests, .{ .prefix = "--env=SUSHI_METALLIB=", .make_absolute = true });
    if (user_filter_env) |uf| run_encoder_nomlx.addArg(b.fmt("--env=SUSHI_TEST_FILTER={s}", .{uf}));
    if (test_log) |path| run_encoder_nomlx.addArg(b.fmt("--env=SUSHI_TEST_LOG={s}", .{path}));
    tp.addMemoArgs(run_encoder_nomlx, test_cache);
    tp.addLaneArgs(b, run_encoder_nomlx, .gpu, slot_caps);
    run_encoder_nomlx.step.max_rss = 7 * tp.gib;
    const test_encoder_nomlx_step = b.step("test-encoder-nomlx", "Build and run encoder tests with enable_mlx=false and zero libmlxc linkage (supports -Dtest-filter=...)");
    test_encoder_nomlx_step.dependOn(&install_encoder_nomlx.step);
    test_encoder_nomlx_step.dependOn(&run_encoder_nomlx.step);

    if (test_model == null) runs.registerKnown("test-sushibar", .{ null, null, null });
    const run_sushibar = test_model == null and
        (if (test_filter) |u| tp.fileHasMatchingTest(b, "src/sushibar_main.zig", "sushibar_main.", "", u) else true);
    if (run_sushibar) {
        const bar_tests = b.addTest(.{
            .test_runner = testRunner(b),
            .max_rss = 1 * tp.gib,
            .name = "test-sushibar",
            .root_module = sushibarModule(b, target, optimize, strip, macos_sdk_frameworks),
            .filters = &.{"sushibar_main.test."},
        });
        test_build.dependOn(&b.addInstallArtifact(bar_tests, .{ .dest_dir = .{ .override = .{ .custom = "tests" } } }).step);
        if (runs.add(bar_tests, bar_tests.name, &.{}, false, 1, false, .cpu, .{ null, null, null })) |run_bar| {
            scheduled_runs.append(b.allocator, .{ .run = run_bar, .weight = 1 }) catch @panic("OOM");
            count_guards.append(b.allocator, countGuard(b, count_guard, bar_tests)) catch @panic("OOM");
        }
    }

    // Register run steps longest-pole-first. Gate short steps behind `lint_step` in unfiltered runs so
    // Wave-1 long poles claim their RSS budget before fast steps fill Zig's LIFO `memory_blocked_steps` stack.
    std.mem.sort(ScheduledRun, scheduled_runs.items, {}, struct {
        fn gt(_: void, a: ScheduledRun, c: ScheduledRun) bool {
            return a.weight > c.weight;
        }
    }.gt);
    const gate_short_steps = test_filter == null and runs.only.len == 0;
    for (scheduled_runs.items) |entry| {
        if (gate_short_steps and entry.weight < tp.long_pole_min_weight) {
            entry.run.step.dependOn(lint_step);
        }
        test_step.dependOn(&entry.run.step);
    }
    for (count_guards.items) |guard_step| test_step.dependOn(guard_step);

    runs.finish();

    const ubench_tp_shim = if (optimize == .fast)
        native_shims.tp
    else
        addTpShim(b, target, .ReleaseFast, resolveStrip(strip_opt, .ReleaseFast), macos_sdk);
    const ubench_step = b.step("ubench", "Build zig-out/bin/sushi-ubench (always ReleaseFast): the microbenches, which no test step builds");
    ubench_step.dependOn(&install_metallib.step);
    ubench_step.dependOn(&install_ubench_metallib.step);
    ubench_step.dependOn(&b.addInstallArtifact(addUbench(b, ubench_options, &engine_tree, opts_cfg, ubench_tp_shim, target, strip_opt, macos_sdk_frameworks, enable_mlx), .{}).step);

    addLiteGpuTest(b, target, optimize, strip, macos_sdk_frameworks, archs, sushi_metallibs.gen_exe, test_cache);

    addArchSlice(b, target, optimize, strip, build_options, ship_engine_digest_mod);
}

fn resolveStrip(explicit: ?bool, optimize: std.builtin.OptimizeMode) bool {
    if (explicit) |v| return v;
    return switch (optimize) {
        .ReleaseFast, .ReleaseSmall => true,
        .Debug, .ReleaseSafe => false,
    };
}

const BuildOptionsConfig = struct {
    tool: []const u8,
    mlx_c_version: []const u8,
    mlx_sha: []const u8,
    git_sha: []const u8,
};

fn addBuildOptions(
    b: *std.Build,
    cfg: BuildOptionsConfig,
    archs: []const []const u8,
    host_tier: bool,
    include_test_kernels: bool,
    enable_mlx: bool,
) *std.Build.Step.Options {
    const opts = b.addOptions();
    if (!host_tier) opts.addOption([]const u8, "tool", cfg.tool);
    opts.addOption([]const u8, "mlx_c_version", cfg.mlx_c_version);
    opts.addOption([]const u8, "mlx_sha", cfg.mlx_sha);
    opts.addOption([]const u8, "git_sha", cfg.git_sha);
    opts.addOption([]const []const u8, "archs", archs);
    opts.addOption(bool, "host_tier", host_tier);
    opts.addOption(bool, "metallib_codegen", false);
    opts.addOption(bool, "include_test_kernels", include_test_kernels);
    opts.addOption(bool, "enable_mlx", enable_mlx);
    return opts;
}

fn archList(b: *std.Build) []const []const u8 {
    const raw = b.option([]const u8, "archs", "Architectures to build, comma separated (default: every registered one)") orelse return &.{};
    var out: std.ArrayList([]const u8) = .empty;
    var it = std.mem.tokenizeScalar(u8, raw, ',');
    while (it.next()) |name| out.append(b.allocator, name) catch @panic("OOM");
    return out.items;
}

fn hasFolder(folders: []const []const u8, name: []const u8) bool {
    for (folders) |f| if (std.mem.eql(u8, f, name)) return true;
    return false;
}

fn bentoArchsSelected(archs: []const []const u8) bool {
    if (archs.len == 0) return true;
    for ([_][]const u8{ "qwen4", "dsv41", "hy4flash" }) |req| {
        if (!hasFolder(archs, req)) return false;
    }
    return true;
}

fn addBento(
    b: *std.Build,
    opts_cfg: BuildOptionsConfig,
    engine_digest_mod: *std.Build.Module,
    version_options_mod: *std.Build.Module,
    device_mod: *std.Build.Module,
    mxfp8_mod: *std.Build.Module,
    native_shims: NativeShims,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    strip: bool,
    macos_sdk_frameworks: ?[]const u8,
) *std.Build.Step.Compile {
    const bento_archs: []const []const u8 = &.{ "qwen4", "dsv41" };
    const bento_opts_mod = addBuildOptions(b, opts_cfg, bento_archs, false, false, false).createModule();
    bento_opts_mod.strip = strip;

    const host_mod = b.createModule(.{
        .root_source_file = b.path("src/bento_host.zig"),
        .target = target,
        .optimize = optimize,
        .strip = strip,
        .link_libc = true,
        .imports = &.{
            .{ .name = "build_options", .module = bento_opts_mod },
            .{ .name = "engine_digest", .module = engine_digest_mod },
            .{ .name = "sushi_device", .module = device_mod },
            .{ .name = "sushi_mxfp8", .module = mxfp8_mod },
        },
    });
    // Zero MLX, zero libc++, zero webp/stb/AVFoundation/ImageIO/webui.
    host_mod.linkLibrary(native_shims.volume_space);
    linkApple(host_mod, macos_sdk_frameworks);
    attachTpShim(host_mod, native_shims.tp);

    const exl3_mod = addExl3Module(b, host_mod, device_mod, target, optimize, strip);
    const enc_mod = addEncoderModule(b, host_mod, exl3_mod, device_mod, mxfp8_mod, target, optimize, strip);

    // Compile `src/bento/tune/*.zig` as a standalone object (`bento_tune.o`) behind the 1-fn
    // C-ABI seam `sushi_bento_tune_run` so the trainer compiles in parallel with `bento` and `sushi`.
    // Keep its `mlx_host` module free of static archive `linkLibrary` edges so `bento_tune.o`
    // stays a single pure `.o` (no `ld -r` pass that internalizes `.visibility = .hidden` symbols).
    const bento_tune_host_mod = b.createModule(.{
        .root_source_file = b.path("src/bento_host.zig"),
        .target = target,
        .optimize = optimize,
        .strip = strip,
        .pic = true,
        .link_libc = true,
        .imports = &.{
            .{ .name = "build_options", .module = bento_opts_mod },
            .{ .name = "engine_digest", .module = engine_digest_mod },
            .{ .name = "sushi_device", .module = device_mod },
            .{ .name = "sushi_mxfp8", .module = mxfp8_mod },
        },
    });
    const bento_tune_exl3_mod = addExl3Module(b, bento_tune_host_mod, device_mod, target, optimize, strip);
    const bento_tune_mod = b.createModule(.{
        .root_source_file = b.path("src/bento/tune_unit.zig"),
        .target = target,
        .optimize = optimize,
        .strip = strip,
        .pic = true,
        .link_libc = true,
        .imports = &.{
            .{ .name = "mlx_host", .module = bento_tune_host_mod },
            .{ .name = "sushi_exl3", .module = bento_tune_exl3_mod },
            .{ .name = "sushi_device", .module = device_mod },
            .{ .name = "sushi_mxfp8", .module = mxfp8_mod },
        },
    });
    const bento_tune_obj = b.addObject(.{
        .name = "bento_tune",
        .root_module = bento_tune_mod,
    });

    const bento_mod = b.createModule(.{
        .root_source_file = b.path("src/bento_main.zig"),
        .target = target,
        .optimize = optimize,
        .strip = strip,
        .link_libc = true,
        .imports = &.{
            .{ .name = "bento_host", .module = host_mod },
            .{ .name = "sushi_encoder", .module = enc_mod },
            .{ .name = "sushi_device", .module = device_mod },
            .{ .name = "version_options", .module = version_options_mod },
        },
    });
    bento_mod.addObject(bento_tune_obj);
    const exe = b.addExecutable(.{ .name = "bento", .root_module = bento_mod });
    exe.stack_size = 32 * 1024 * 1024;
    return exe;
}

fn addSushibar(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, strip: bool, macos_sdk_frameworks: ?[]const u8) *std.Build.Step.Compile {
    return b.addExecutable(.{ .name = "sushibar", .root_module = sushibarModule(b, target, optimize, strip, macos_sdk_frameworks) });
}

fn sushibarModule(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, strip: bool, macos_sdk_frameworks: ?[]const u8) *std.Build.Module {
    const mod = b.createModule(.{
        .root_source_file = b.path("src/sushibar_main.zig"),
        .target = target,
        .optimize = optimize,
        .strip = strip,
        .link_libc = true,
    });
    if (macos_sdk_frameworks) |fw_path| mod.addFrameworkPath(.{ .cwd_relative = fw_path });
    mod.linkFramework("AppKit", .{});
    mod.linkFramework("Foundation", .{});
    mod.linkFramework("CoreGraphics", .{});
    mod.linkFramework("CoreFoundation", .{});
    return mod;
}

fn addUbench(b: *std.Build, build_options: *std.Build.Step.Options, engine_tree: *const engine_digest.TreeHashes, opts_cfg: BuildOptionsConfig, tp_shim: TpShim, target: std.Build.ResolvedTarget, strip_opt: ?bool, macos_sdk_frameworks: ?[]const u8, enable_mlx: bool) *std.Build.Step.Compile {
    const ubench_strip = resolveStrip(strip_opt, .ReleaseFast);
    const stamp_run = b.addSystemCommand(&.{ "sh", "-c", stamp_script });
    stamp_run.setCwd(b.path("."));
    stamp_run.has_side_effects = true;
    const stamp = b.createModule(.{
        .root_source_file = stamp_run.captureStdOut(.{ .basename = "ubench_stamp.zig" }),
        .strip = ubench_strip,
    });
    const opts_mod = build_options.createModule();
    opts_mod.strip = ubench_strip;
    const ubench_engine_digest_mod = engine_digest.addOptionsModule(b, engine_tree, .{
        .mlx_c_version = opts_cfg.mlx_c_version,
        .mlx_sha = opts_cfg.mlx_sha,
        .host_tier = false,
        .include_test_kernels = true,
    }, ubench_strip);
    const ubench_device = addDeviceModule(b, target, .ReleaseFast, ubench_strip);
    const ubench_mxfp8 = addMxfp8Module(b, target, .ReleaseFast, ubench_strip);
    const mod = b.createModule(.{
        .root_source_file = b.path("src/ubench_main.zig"),
        .target = target,
        .optimize = .ReleaseFast,
        .strip = ubench_strip,
        .link_libcpp = enable_mlx,
        .imports = &.{
            .{ .name = "build_options", .module = opts_mod },
            .{ .name = "engine_digest", .module = ubench_engine_digest_mod },
            .{ .name = "ubench_stamp", .module = stamp },
            .{ .name = "sushi_device", .module = ubench_device },
            .{ .name = "sushi_mxfp8", .module = ubench_mxfp8 },
        },
    });
    if (enable_mlx) addMlxLib(b, mod);
    const exl3 = addExl3Module(b, mod, ubench_device, target, .ReleaseFast, ubench_strip);
    mod.addImport("sushi_encoder", addEncoderModule(b, mod, exl3, ubench_device, ubench_mxfp8, target, .ReleaseFast, ubench_strip));
    mod.addImport("sushi_exl3_ubench", b.createModule(.{
        .root_source_file = b.path("src/exl3_ubench/root.zig"),
        .target = target,
        .optimize = .ReleaseFast,
        .strip = ubench_strip,
        .imports = &.{
            .{ .name = "mlx_host", .module = mod },
            .{ .name = "sushi_exl3", .module = exl3 },
            .{ .name = "sushi_device", .module = ubench_device },
        },
    }));
    linkApple(mod, macos_sdk_frameworks);
    attachTpShim(mod, tp_shim);
    return b.addExecutable(.{ .name = "sushi-ubench", .root_module = mod });
}

const stamp_script =
    \\printf 'pub const commit = "%s";\npub const dirty = %s;\npub const repo = "%s";\n' \
    \\  "$(git rev-parse HEAD)" "$(test -n "$(git status --porcelain --untracked-files=no)" && echo true || echo false)" "$(pwd -P)"
;

fn linkApple(module: *std.Build.Module, macos_sdk_frameworks: ?[]const u8) void {
    if (macos_sdk_frameworks) |fw_path| module.addFrameworkPath(.{ .cwd_relative = fw_path });
    module.linkFramework("IOKit", .{});
    module.linkFramework("CoreFoundation", .{});
    module.linkFramework("Foundation", .{});
    module.linkFramework("Metal", .{});
    module.linkFramework("IOSurface", .{});
}

fn linkVideoFrames(module: *std.Build.Module) void {
    module.linkFramework("AVFoundation", .{});
    module.linkFramework("CoreMedia", .{});
    module.linkFramework("CoreGraphics", .{});
}

fn linkImageIO(module: *std.Build.Module, target: std.Build.ResolvedTarget) void {
    if (target.result.os.tag != .macos) return;
    module.linkFramework("ImageIO", .{});
    module.linkFramework("CoreGraphics", .{});
}

fn attachEngineDeps(
    b: *std.Build,
    mod: *std.Build.Module,
    webp_obj: *std.Build.Step.Compile,
    native_shims: NativeShims,
    target: std.Build.ResolvedTarget,
    macos_sdk_frameworks: ?[]const u8,
    enable_mlx: bool,
) void {
    mod.linkLibrary(native_shims.media);
    mod.linkLibrary(native_shims.dflash_cache_space);
    mod.linkLibrary(native_shims.volume_space);
    linkVideoFrames(mod);
    linkImageIO(mod, target);
    if (enable_mlx) addMlxLib(b, mod);
    mod.addObject(webp_obj);
    linkApple(mod, macos_sdk_frameworks);
    attachTpShim(mod, native_shims.tp);
}

const MlxTestEnv = struct {
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    strip: bool,
    macos_sdk_frameworks: ?[]const u8,
    opts_cfg: BuildOptionsConfig,
    archs: []const []const u8,
    enable_mlx: bool,
    build_options_mod: *std.Build.Module,
    engine_digest_mod: *std.Build.Module,
    version_options_mod: *std.Build.Module,
    webui_mod: *std.Build.Module,
    stb_mod: *std.Build.Module,
    webp_mod: *std.Build.Module,
    webp_obj: *std.Build.Step.Compile,
    native_shims: NativeShims,
    device_mod: *std.Build.Module,
    mxfp8_mod: *std.Build.Module,
};

const MlxTestBundle = struct {
    root: *std.Build.Module,
    exl3: *std.Build.Module,
    encoder: ?*std.Build.Module,
};

fn makeMlxTestModule(
    env: MlxTestEnv,
    root_path: []const u8,
    needs_version: bool,
    needs_webui: bool,
    needs_encoder: bool,
    scoped_arch: ?[]const u8,
    mod_enable_mlx: bool,
) MlxTestBundle {
    const b = env.b;
    const domain_opts_mod = if (scoped_arch != null or mod_enable_mlx != env.enable_mlx) blk: {
        const mod_archs = if (scoped_arch) |arch| b.allocator.dupe([]const u8, &.{arch}) catch @panic("OOM") else env.archs;
        const m_opts = addBuildOptions(b, env.opts_cfg, mod_archs, false, true, mod_enable_mlx).createModule();
        m_opts.strip = env.strip;
        break :blk m_opts;
    } else env.build_options_mod;
    const m = b.createModule(.{
        .root_source_file = b.path(root_path),
        .target = env.target,
        .optimize = env.optimize,
        .strip = env.strip,
        .link_libcpp = mod_enable_mlx,
        .imports = &.{
            .{ .name = "build_options", .module = domain_opts_mod },
            .{ .name = "engine_digest", .module = env.engine_digest_mod },
            .{ .name = "stb", .module = env.stb_mod },
            .{ .name = "webp", .module = env.webp_mod },
            .{ .name = "sushi_device", .module = env.device_mod },
            .{ .name = "sushi_mxfp8", .module = env.mxfp8_mod },
        },
    });
    if (needs_version) m.addImport("version_options", env.version_options_mod);
    if (needs_webui) m.addImport("webui_generated", env.webui_mod);
    if (mod_enable_mlx) m.linkSystemLibrary("c++", .{});
    attachEngineDeps(b, m, env.webp_obj, env.native_shims, env.target, env.macos_sdk_frameworks, mod_enable_mlx);
    const exl3 = addExl3Module(b, m, env.device_mod, env.target, env.optimize, env.strip);
    const encoder: ?*std.Build.Module = if (needs_encoder) blk: {
        const enc = addEncoderModule(b, m, exl3, env.device_mod, env.mxfp8_mod, env.target, env.optimize, env.strip);
        m.addImport("sushi_encoder", enc);
        break :blk enc;
    } else null;
    return .{ .root = m, .exl3 = exl3, .encoder = encoder };
}

fn addCHeaderModule(
    b: *std.Build,
    header_path: std.Build.LazyPath,
    include_dir: std.Build.LazyPath,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    strip: bool,
) *std.Build.Module {
    const translate = b.addTranslateC(.{
        .root_source_file = header_path,
        .target = target,
        .optimize = optimize,
    });
    translate.addIncludePath(include_dir);
    const mod = translate.createModule();
    mod.strip = strip;
    return mod;
}

fn addWebpObject(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    strip: bool,
) *std.Build.Step.Compile {
    const unit_mod = b.createModule(.{
        .root_source_file = b.path("src/webp/unit.zig"),
        .target = target,
        .optimize = optimize,
        .strip = strip,
        .pic = true,
        .link_libc = true,
    });
    return b.addObject(.{
        .name = "webp",
        .root_module = unit_mod,
    });
}

fn addWebpAbiModule(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    strip: bool,
) *std.Build.Module {
    return b.createModule(.{
        .root_source_file = b.path("src/webp/abi.zig"),
        .target = target,
        .optimize = optimize,
        .strip = strip,
    });
}

fn addDeviceModule(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, strip: bool) *std.Build.Module {
    return b.createModule(.{
        .root_source_file = b.path("src/device.zig"),
        .target = target,
        .optimize = optimize,
        .strip = strip,
        .link_libc = true,
    });
}

fn addMxfp8Module(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, strip: bool) *std.Build.Module {
    return b.createModule(.{
        .root_source_file = b.path("src/bento/codecs/mxfp8.zig"),
        .target = target,
        .optimize = optimize,
        .strip = strip,
    });
}

fn addExl3Module(b: *std.Build, host: *std.Build.Module, device: *std.Build.Module, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, strip: bool) *std.Build.Module {
    const exl3 = b.createModule(.{
        .root_source_file = b.path("src/exl3/root.zig"),
        .target = target,
        .optimize = optimize,
        .strip = strip,
        .link_libc = true,
        .imports = &.{
            .{ .name = "mlx_host", .module = host },
            .{ .name = "sushi_device", .module = device },
        },
    });
    host.addImport("sushi_exl3", exl3);
    return exl3;
}

fn addLint(b: *std.Build, target: std.Build.ResolvedTarget, strip_opt: ?bool) *std.Build.Step {
    const exe = b.addExecutable(.{ .name = "lint", .root_module = b.createModule(.{
        .root_source_file = b.path("scripts/lint/main.zig"),
        .target = target,
        .optimize = .ReleaseFast,
        .strip = resolveStrip(strip_opt, .ReleaseFast),
    }) });
    const run = b.addRunArtifact(exe);
    run.setCwd(b.path("."));
    run.addArgs(&.{ "src", "tests/guards/lint.allow" });
    run.has_side_effects = true;
    const step = b.step("lint", "Run the source lint rules (scripts/lint/) over src/");
    step.dependOn(&run.step);
    return step;
}

fn addCountGuard(b: *std.Build, target: std.Build.ResolvedTarget) *std.Build.Step.Compile {
    return b.addExecutable(.{ .name = "test-count-guard", .root_module = b.createModule(.{
        .root_source_file = b.path("scripts/test_count_guard.zig"),
        .target = target,
        .optimize = .Debug,
    }) });
}

fn countGuard(b: *std.Build, guard: *std.Build.Step.Compile, unit_test: *std.Build.Step.Compile) *std.Build.Step {
    const run = b.addRunArtifact(guard);
    run.addArg(unit_test.name);
    run.addArtifactArg(unit_test);
    return &run.step;
}

fn addLiteGpuTest(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    strip: bool,
    macos_sdk_frameworks: ?[]const u8,
    built_archs: []const []const u8,
    gen_exe: *std.Build.Step.Compile,
    test_cache: bool,
) void {
    const lite_arch = b.option(metallib.LiteArch, "lite-arch", "Suite(s) for `zig build test-litegpu`: all|shared|dsv41|qwen4 (default: all)") orelse .all;
    const lite_filter = b.option([]const u8, "lite-filter", "Only run `test-litegpu` cases whose name contains this substring");

    const lite_opts = b.addOptions();
    lite_opts.addOption([]const []const u8, "archs", built_archs);
    lite_opts.addOption(bool, "host_tier", true);
    lite_opts.addOption(bool, "metallib_codegen", false);
    lite_opts.addOption(bool, "include_test_kernels", false);
    lite_opts.addOption(bool, "enable_mlx", false);
    const lite_opts_mod = lite_opts.createModule();
    lite_opts_mod.strip = strip;

    // Pure-Zig zero-MLX host stub matching `gen-metallib` so `litegpu-test` resolves real
    // catalog symbol names & function constants without linking libmlx/libmlxc/libc++.
    const exl3_stub = b.createModule(.{
        .root_source_file = b.path("src/metallib_exl3_host.zig"),
        .target = target,
        .optimize = optimize,
        .strip = strip,
    });
    const lite_device_mod = addDeviceModule(b, target, optimize, strip);
    const lite_exl3_mod = b.createModule(.{
        .root_source_file = b.path("src/exl3/root.zig"),
        .target = target,
        .optimize = optimize,
        .strip = strip,
        .link_libc = true,
        .imports = &.{
            .{ .name = "mlx_host", .module = exl3_stub },
            .{ .name = "sushi_device", .module = lite_device_mod },
        },
    });
    const lite_mod = b.createModule(.{
        .root_source_file = b.path("src/litegpu_main.zig"),
        .target = target,
        .optimize = optimize,
        .strip = strip,
        .link_libc = true,
        .imports = &.{
            .{ .name = "build_options", .module = lite_opts_mod },
            .{ .name = "sushi_exl3", .module = lite_exl3_mod },
            .{ .name = "sushi_device", .module = lite_device_mod },
        },
    });
    linkApple(lite_mod, macos_sdk_frameworks);

    const lite_exe = b.addExecutable(.{ .name = "litegpu-test", .root_module = lite_mod });
    const install_lite = b.addInstallArtifact(lite_exe, .{});
    const lite_metallib = metallib.addLiteMetallib(b, gen_exe, lite_arch, built_archs);

    const run_lite = b.addRunArtifact(lite_exe);
    run_lite.has_side_effects = true;
    run_lite.setName(b.fmt("run litegpu-test ({s})", .{@tagName(lite_arch)}));
    run_lite.addArg(b.fmt("--arch={s}", .{@tagName(lite_arch)}));
    if (lite_filter) |f| run_lite.addArg(b.fmt("--filter={s}", .{f}));
    run_lite.addFileArg2(lite_metallib, .{ .prefix = "--default-metallib=", .make_absolute = true });
    if (!test_cache) run_lite.addArg("--no-test-cache");
    run_lite.addPassthruArgs();

    const step = b.step("test-litegpu", "Run zero-MLX pure-Metal GPU shader correctness tests (-Dlite-arch=all|shared|dsv41|qwen4, -Dlite-filter=...)");
    step.dependOn(&install_lite.step);
    step.dependOn(&run_lite.step);
}

fn addArchSlice(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, strip: bool, build_options: *std.Build.Step.Options, engine_digest_mod: *std.Build.Module) void {
    const step = b.step("arch-slice", "Compile one arch's folder alone against the host stub (-Dslice-arch=<name>); nothing links or runs");
    const arch = b.option([]const u8, "slice-arch", "The architecture folder src/<name> that arch-slice builds") orelse {
        step.dependOn(&b.addFail("arch-slice needs -Dslice-arch=<name>, the folder under src/ that holds an arch.zig").step);
        return;
    };
    const root = b.fmt("src/{s}/arch.zig", .{arch});
    const named = arch.len > 0 and for (arch) |c| {
        if (!std.ascii.isLower(c) and !std.ascii.isDigit(c) and c != '_') break false;
    } else true;
    if (!named or std.meta.isError(deps.buildRootHandle(b).access(b.graph.io, root, .{}))) {
        step.dependOn(&b.addFail(b.fmt("-Dslice-arch={s}: {s} does not exist", .{ arch, root })).step);
        return;
    }
    const opts_mod = build_options.createModule();
    opts_mod.strip = strip;
    const slice_device = addDeviceModule(b, target, optimize, strip);
    const slice_mxfp8 = addMxfp8Module(b, target, optimize, strip);
    const host = b.createModule(.{
        .root_source_file = b.path("src/arch_host_stub.zig"),
        .target = target,
        .optimize = optimize,
        .strip = strip,
        .imports = &.{
            .{ .name = "build_options", .module = opts_mod },
            .{ .name = "engine_digest", .module = engine_digest_mod },
            .{ .name = "sushi_device", .module = slice_device },
            .{ .name = "sushi_mxfp8", .module = slice_mxfp8 },
        },
    });
    addMlxLib(b, host);
    const exl3 = addExl3Module(b, host, slice_device, target, optimize, strip);
    const folder = b.createModule(.{
        .root_source_file = b.path(root),
        .target = target,
        .optimize = optimize,
        .strip = strip,
        .imports = &.{
            .{ .name = "build_options", .module = opts_mod },
            .{ .name = "engine_digest", .module = engine_digest_mod },
            .{ .name = "arch_host", .module = host },
            .{ .name = "sushi_exl3", .module = exl3 },
            .{ .name = "sushi_device", .module = slice_device },
            .{ .name = "sushi_mxfp8", .module = slice_mxfp8 },
        },
    });
    const check = b.createModule(.{
        .root_source_file = b.path("src/arch/slice_check.zig"),
        .target = target,
        .optimize = optimize,
        .strip = strip,
        .imports = &.{.{ .name = "arch_slice", .module = folder }},
    });
    step.dependOn(&b.addTest(.{ .name = b.fmt("arch-slice-{s}", .{arch}), .root_module = check, .emit_object = true }).step);
}

fn addEncoderModule(b: *std.Build, host: *std.Build.Module, exl3: *std.Build.Module, device: *std.Build.Module, mxfp8: *std.Build.Module, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, strip: bool) *std.Build.Module {
    const mod = b.createModule(.{
        .root_source_file = b.path("src/bento/root.zig"),
        .target = target,
        .optimize = optimize,
        .strip = strip,
        .link_libc = true,
        .imports = &.{
            .{ .name = "mlx_host", .module = host },
            .{ .name = "sushi_exl3", .module = exl3 },
            .{ .name = "sushi_device", .module = device },
            .{ .name = "sushi_mxfp8", .module = mxfp8 },
        },
    });
    if (target.result.os.tag == .macos) mod.linkFramework("Accelerate", .{});
    return mod;
}

const TpShim = struct {
    mod: *std.Build.Module,
    lib: *std.Build.Step.Compile,
};

const NativeShims = struct {
    tp: TpShim,
    volume_space: *std.Build.Step.Compile,
    media: *std.Build.Step.Compile,
    dflash_cache_space: *std.Build.Step.Compile,
};

fn addCShimLib(
    b: *std.Build,
    name: []const u8,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    strip: bool,
) struct { lib: *std.Build.Step.Compile, mod: *std.Build.Module } {
    const mod = b.createModule(.{
        .target = target,
        .optimize = optimize,
        .strip = strip,
        .pic = true,
        .link_libc = true,
    });
    return .{
        .lib = b.addLibrary(.{ .linkage = .static, .name = name, .root_module = mod }),
        .mod = mod,
    };
}

fn addNativeShims(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    strip: bool,
    macos_sdk: ?[]const u8,
    macos_sdk_frameworks: ?[]const u8,
) NativeShims {
    const volume = addCShimLib(b, "sushi_volume_space", target, optimize, strip);
    if (macos_sdk_frameworks) |fw_path| volume.mod.addFrameworkPath(.{ .cwd_relative = fw_path });
    volume.mod.addCSourceFile(.{ .file = b.path("lib/volume_space.m"), .flags = &.{ "-O2", "-fobjc-arc" } });

    const media = addCShimLib(b, "sushi_media_shims", target, optimize, strip);
    media.mod.addIncludePath(b.path("lib"));
    if (macos_sdk_frameworks) |fw_path| media.mod.addFrameworkPath(.{ .cwd_relative = fw_path });
    media.mod.addCSourceFile(.{ .file = b.path("lib/stb_image_impl.c"), .flags = &.{"-O2"} });
    media.mod.addCSourceFile(.{ .file = b.path("lib/video_frames.m"), .flags = &.{ "-O2", "-fobjc-arc" } });

    const dflash = addCShimLib(b, "sushi_dflash_cache_space", target, optimize, strip);
    dflash.mod.addCSourceFile(.{ .file = b.path("lib/dflash_cache_space.c"), .flags = &.{"-O2"} });

    return .{
        .tp = addTpShim(b, target, optimize, strip, macos_sdk),
        .volume_space = volume.lib,
        .media = media.lib,
        .dflash_cache_space = dflash.lib,
    };
}

fn addTpShim(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, strip: bool, macos_sdk: ?[]const u8) TpShim {
    const mod = addCHeaderModule(b, b.path("src/tp/tp_c.h"), b.path("src/tp"), target, optimize, strip);
    const ibv = addCShimLib(b, "sushi_ibv_shim", target, optimize, strip);
    ibv.mod.addIncludePath(b.path("src/tp"));
    if (macos_sdk) |sdk| ibv.mod.addSystemIncludePath(.{ .cwd_relative = b.fmt("{s}/usr/include", .{sdk}) });
    ibv.mod.addCSourceFile(.{ .file = b.path("src/tp/ibv_shim.c"), .flags = &.{"-O2"} });
    return .{
        .mod = mod,
        .lib = ibv.lib,
    };
}

fn attachTpShim(module: *std.Build.Module, tp_shim: TpShim) void {
    module.addImport("ibv_shim", tp_shim.mod);
    module.linkLibrary(tp_shim.lib);
}

fn addMlxLib(b: *std.Build, module: *std.Build.Module) void {
    module.addIncludePath(b.path("lib/mlx/include"));
    module.addLibraryPath(b.path("lib/mlx/lib"));
    module.linkSystemLibrary("mlxc", .{ .use_pkg_config = .no });
    module.addRPath(.{ .cwd_relative = "@loader_path/../../lib/mlx/lib" });
    module.addRPath(.{ .cwd_relative = "@loader_path/../../../lib/mlx/lib" });
}

fn testRunner(b: *std.Build) std.Build.Step.Compile.TestRunner {
    return .{ .path = b.path("scripts/test_runner.zig"), .mode = .server };
}

test "resolveStrip defaults to true for ReleaseFast/ReleaseSmall and honors explicit override" {
    try std.testing.expect(resolveStrip(null, .ReleaseFast));
    try std.testing.expect(resolveStrip(null, .ReleaseSmall));
    try std.testing.expect(!resolveStrip(null, .Debug));
    try std.testing.expect(!resolveStrip(null, .ReleaseSafe));
    try std.testing.expect(!resolveStrip(false, .ReleaseFast));
    try std.testing.expect(resolveStrip(true, .Debug));
    try std.testing.expect(resolveStrip(true, .ReleaseSafe));
}

test {
    _ = deps;
    _ = engine_digest;
    _ = metallib;
    _ = tp;
    _ = webui_gen;
}
