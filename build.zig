const std = @import("std");
const builtin = @import("builtin");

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

    // Setting any non-default target field disables Zig's native macOS SDK detection,
    // so we resolve the SDK path ourselves and surface its frameworks dir.
    const macos_sdk: ?[]const u8 = blk: {
        if (target.result.os.tag != .macos) break :blk null;
        if (b.graph.environ_map.get("SDKROOT")) |raw| {
            const sdk = std.mem.trim(u8, raw, " \n\r\t");
            if (sdk.len > 0 and std.fs.path.isAbsolute(sdk)) {
                const fw = b.fmt("{s}/System/Library/Frameworks", .{sdk});
                const inc = b.fmt("{s}/usr/include", .{sdk});
                const fw_ok = if (std.Io.Dir.accessAbsolute(b.graph.io, fw, .{})) |_| true else |_| false;
                const inc_ok = if (std.Io.Dir.accessAbsolute(b.graph.io, inc, .{})) |_| true else |_| false;
                if (fw_ok and inc_ok) break :blk b.dupe(sdk);
            }
        }
        var code: u8 = undefined;
        const stdout = b.runAllowFail(
            &.{ "xcrun", "--sdk", "macosx", "--show-sdk-path" },
            &code,
            .inherit,
        ) catch break :blk null;
        const sdk = std.mem.trim(u8, stdout, " \n\r\t");
        if (sdk.len == 0) break :blk null;
        break :blk b.dupe(sdk);
    };
    const macos_sdk_frameworks: ?[]const u8 = if (macos_sdk) |sdk| b.fmt("{s}/System/Library/Frameworks", .{sdk}) else null;

    if (target.result.os.tag == .macos) {
        verifyBrewDeps(b);
        verifyMlxStage(b);
    }

    if (builtin.os.tag != .macos) return;

    // Version: SemVer, build.zig.zon's `.version` unless the release workflow
    // passes the tag's version (release.sh checks the two agree).
    const version = b.option([]const u8, "version", "SemVer version string (default: build.zig.zon)") orelse @import("build.zig.zon").version;
    _ = std.SemanticVersion.parse(version) catch {
        std.debug.print("[sushi] -Dversion={s} is not a SemVer version (MAJOR.MINOR.PATCH[-pre])\n", .{version});
        std.process.exit(1);
    };

    // MLX reports its version at runtime; mlx-c and the guest manifest need build-time pins.
    const mlx_c_version = b.option([]const u8, "mlx-c-version", "Pinned mlx-c version") orelse readMlxPin(b, "mlxc=") orelse "unknown";
    const mlx_sha = readMlxPin(b, "mlx=") orelse "";

    const build_roots = archBuildRoots(b);
    const tool = toolRoot(b, build_roots);
    const git_sha = b.option([]const u8, "git-sha", "Engine build id for the round-cost table: a release sha stands for the executable bytes, which are then not hashed; the MLX dylib and metallib fingerprints are always mixed in") orelse "";
    const archs = archList(b);
    built_archs = archs;
    const opts_cfg: BuildOptionsConfig = .{
        .tool = tool orelse "",
        .mlx_c_version = mlx_c_version,
        .mlx_sha = mlx_sha,
        .git_sha = git_sha,
    };
    const build_options = addBuildOptions(b, opts_cfg, archs, false, false);
    const test_options_mod = addBuildOptions(b, opts_cfg, archs, false, true).createModule();
    test_options_mod.strip = strip;
    const ubench_options = addBuildOptions(b, opts_cfg, archs, false, true);
    const git_describe = b.option([]const u8, "git-describe", "Build-time git describe string for --version (default: git describe --tags --always --dirty)") orelse readGitDescribe(b);
    // Keep `.version` and `.git_describe` in a dedicated options module imported only by `src/version.zig`
    // (and attached only to targets that reach it: `sushi`, `test-host-core`, `test-server`), so bumping
    // `.version` or committing keeps all other test binaries cache-warm and `--continue`-reusable.
    const version_options = b.addOptions();
    version_options.addOption([]const u8, "version", version);
    version_options.addOption([]const u8, "git_describe", git_describe);
    const version_options_mod = version_options.createModule();
    version_options_mod.strip = strip;
    // The host test roots link no MLX, so gpu_mem.zig refuses a live GPU read under them.
    const host_options_mod = addBuildOptions(b, opts_cfg, archs, true, false).createModule();
    host_options_mod.strip = strip;

    const build_options_mod = build_options.createModule();
    build_options_mod.strip = strip;
    const stb_mod = addCHeaderModule(b, b.path("lib/stb_image.h"), b.path("lib"), target, optimize, strip);
    const webp_mod = addCHeaderModule(b, .{ .cwd_relative = "/opt/homebrew/include/webp/decode.h" }, .{ .cwd_relative = "/opt/homebrew/include" }, target, optimize, strip);
    const device_mod = addDeviceModule(b, target, optimize, strip);

    const mod = b.createModule(.{
        .root_source_file = b.path(if (tool != null) "src/tool_root.zig" else "src/main.zig"),
        .target = target,
        .optimize = optimize,
        .strip = strip,
        .imports = &.{
            .{ .name = "build_options", .module = build_options_mod },
            .{ .name = "version_options", .module = version_options_mod },
            .{ .name = "stb", .module = stb_mod },
            .{ .name = "webp", .module = webp_mod },
            .{ .name = "sushi_device", .module = device_mod },
        },
    });

    // stb_image + macOS ImageIO (JPEG / large PNG) for image decoding in the vision pipeline
    mod.addCSourceFile(.{ .file = b.path("lib/stb_image_impl.c"), .flags = &.{"-O2"} });
    mod.addCSourceFile(.{ .file = b.path("lib/dflash_cache_space.c"), .flags = &.{"-O2"} });
    mod.addCSourceFile(.{ .file = b.path("lib/volume_space.m"), .flags = &.{ "-O2", "-fobjc-arc" } });
    addVideoFrames(b, mod);
    linkImageIO(mod, target);
    mod.addIncludePath(b.path("lib"));

    // The staged MLX library path must precede Homebrew's.
    addMlxLib(b, mod);
    const exl3_mod = addExl3Module(b, mod, device_mod, target, optimize, strip);
    mod.addImport("sushi_encoder", addEncoderModule(b, mod, exl3_mod, device_mod, target, optimize, strip));
    // webp include/lib paths (homebrew)
    mod.addIncludePath(.{ .cwd_relative = "/opt/homebrew/include" });
    mod.addLibraryPath(.{ .cwd_relative = "/opt/homebrew/lib" });
    mod.linkSystemLibrary("webp", .{});

    linkApple(mod, macos_sdk_frameworks);
    addTpShim(b, mod, target, optimize, strip, macos_sdk);

    const exe = b.addExecutable(.{
        .name = "sushi",
        .root_module = mod,
    });

    // Ensure Mach-O header has room for install_name_tool path changes — the
    // release tarball rewires @rpath/libmlxc.dylib to @executable_path.
    exe.headerpad_max_install_names = true;

    const sushi_metallibs = addSushiMetallib(b, target);
    const install_metallib = b.addInstallFileWithDir(sushi_metallibs.ship, .lib, "sushi.metallib");
    const install_ubench_metallib = b.addInstallFileWithDir(sushi_metallibs.with_tests, .lib, "sushi-ubench.metallib");
    b.getInstallStep().dependOn(&install_metallib.step);
    const metallib_step = b.step("sushi-metallib", "Compile and install zig-out/lib/sushi.metallib");
    metallib_step.dependOn(&install_metallib.step);

    b.installArtifact(exe);
    b.installArtifact(addSushibar(b, target, optimize, strip, macos_sdk_frameworks));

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
        .macos_sdk = macos_sdk,
        .macos_sdk_frameworks = macos_sdk_frameworks,
        .opts_cfg = opts_cfg,
        .build_options_mod = test_options_mod,
        .version_options_mod = version_options_mod,
        .stb_mod = stb_mod,
        .webp_mod = webp_mod,
        .device_mod = device_mod,
    };
    const exl3_test_mod = makeMlxTestModule(test_env, "src/tests_exl3_host.zig", false, false, null).exl3;
    const encoder_mod = makeMlxTestModule(test_env, "src/tests_encoder_host.zig", false, true, null).encoder.?;

    const test_filter = b.option([]const []const u8, "test-filter", "Only run tests whose name contains this substring (repeat for several)");
    const test_model = b.option(TestModel, "model", "Make one model folder's test step (qwen4: test-qwen, mimo2: test-mimo, glm5: test-glm, dsv41: test-deepseek, hy4flash: test-hy4, step5: test-step5) and every shared step, which `zig build test` all runs (-Dtest-step=<step> runs one alone); or only the exl3 or encoder module's");
    const qwen_preprocess_fixture = b.option(
        []const u8,
        "qwen-preprocess-fixture",
        "CPU reference fixture for the gated Qwen preprocessing parity test",
    );
    const test_log = b.option([]const u8, "test-log", "Append a line per test (UTC, step, PASS/SKIP/FAIL, ms, name) and each step's DONE totals to this absolute path");
    const fixture_cut = b.option(bool, "fixture-cut", "QWEN4_TEST_MODEL names a Qwen cut or pack: the test steps that load it declare 16 GiB; a test step that sees it without this fails") orelse false;
    const test_profile = b.option(
        TestProfile,
        "test-profile",
        "Resource-lane concurrency profile for `zig build test` (auto: 80g safe multi-agent default or off for single-step/filtered runs; 32g: 4/2; 80g: 12/6; 200g: 20/8; off: uncapped)",
    ) orelse .auto;
    const gpu_jobs = b.option(u32, "gpu-jobs", "Override max concurrent GPU/Metal test processes (0 = uncapped)");
    const pso_jobs = b.option(u32, "pso-jobs", "Override max concurrent Metal PSO-compiling test processes (0 = uncapped)");
    const test_only = b.option([]const []const u8, "test-step", "Run only this test run step (repeat for several), as zig-out/test-plan.json names it: -Dmodel=dsv41 -Dtest-step=test-deepseek runs the DeepSeek folder's tests and no shared step") orelse &.{};
    const slot_caps = resolveSlotCaps(test_profile, gpu_jobs, pso_jobs, test_filter != null or test_only.len == 1);
    var runs: TestRuns = .{
        .b = b,
        .log = test_log,
        .fixture_cut = fixture_cut,
        .slot_caps = slot_caps,
        .skip = b.option([]const []const u8, "test-skip-step", "Leave out this test run step (repeat for several): tests/gate.sh --continue reuses its tests' results") orelse &.{},
        .only = test_only,
    };
    if (test_log) |path| if (!std.fs.path.isAbsolute(path)) std.debug.panic("-Dtest-log={s} is not an absolute path", .{path});
    const test_build = b.step("test-build", "Compile unit tests without running them");
    test_build.dependOn(&install_metallib.step);
    const test_step = b.step("test", "Run unit tests");
    // The host roots link no MLX: a file in them that reaches MLX fails the link, so this tier can run beside a live server.
    const test_host_step = b.step("test-host", "Run the unit tests that link no MLX");
    const lint_step = addLint(b, target, strip_opt);
    test_step.dependOn(lint_step);
    test_host_step.dependOn(lint_step);
    const count_guard = addCountGuard(b, target);
    const all_host_names: []const []const u8 = allHostTestNames(b);
    for (host_buckets) |bucket| {
        // A user's filter narrows each host bucket to its own tests that the filter selects: a bare substring would also select
        // MLX-tier tests of files the host files reach, and those do not link. A bucket with no matches builds no binary.
        const host_filters = if (test_filter) |user|
            hostBucketUserFilters(b, bucket, user, all_host_names)
        else
            hostBucketFilters(b, bucket, all_host_names);
        if (host_filters.len == 0) continue;
        const host_mod = b.createModule(.{
            .root_source_file = b.path(bucket.root),
            .target = target,
            .optimize = optimize,
            .strip = strip,
            .imports = &.{
                .{ .name = "build_options", .module = host_options_mod },
                .{ .name = "sushi_device", .module = device_mod },
            },
        });
        if (bucket.needs_version) host_mod.addImport("version_options", version_options_mod);
        if (bucket.needs_engine_deps) {
            // bills.zig and core helpers reach exl3/stb/webp/tp types; no MLX symbol is linked.
            _ = addExl3Module(b, host_mod, device_mod, target, optimize, strip);
            host_mod.addImport("stb", stb_mod);
            host_mod.addCSourceFile(.{ .file = b.path("lib/stb_image_impl.c"), .flags = &.{"-O2"} });
            host_mod.addCSourceFile(.{ .file = b.path("lib/volume_space.m"), .flags = &.{ "-O2", "-fobjc-arc" } });
            addVideoFrames(b, host_mod);
            linkImageIO(host_mod, target);
            host_mod.addIncludePath(b.path("lib"));
            host_mod.addImport("webp", webp_mod);
            addTpShim(b, host_mod, target, optimize, strip, macos_sdk);
        }
        linkApple(host_mod, macos_sdk_frameworks);
        const host_tests = b.addTest(.{
            .name = bucket.name,
            .root_module = host_mod,
            .filters = host_filters,
            .test_runner = testRunner(b),
            .max_rss = bucket.compile_gib * gib,
        });
        test_build.dependOn(&b.addInstallArtifact(host_tests, .{ .dest_dir = .{ .override = .{ .custom = "tests" } } }).step);
        if (runs.add(host_tests, host_tests.name, &.{}, false, host_run_gib, false, .cpu, .{ "test-host", null, null })) |run_host_tests| {
            test_host_step.dependOn(&run_host_tests.step);
            test_step.dependOn(&run_host_tests.step);
            if (test_filter == null) {
                const host_count = countGuard(b, count_guard, host_tests);
                test_host_step.dependOn(host_count);
                test_step.dependOn(host_count);
            }
        }
    }
    // Pure, MLX-free host-tier coverage of `src/exl3/policy.zig` under `zig build test-host`
    // (on `zig build test`, `test-exl3-format` already runs it, so it stays off `test_step` and `runs.plan`).
    if (runs.isSelected("test-exl3-policy-host", .{ "test-host", null, null })) if (exl3PolicyHostFilters(b, test_filter)) |policy_filters| {
        const policy_host_mod = b.createModule(.{
            .root_source_file = b.path("src/exl3/policy.zig"),
            .target = target,
            .optimize = optimize,
            .strip = strip,
            .link_libc = true,
            .imports = &.{
                .{ .name = "sushi_device", .module = device_mod },
            },
        });
        linkApple(policy_host_mod, macos_sdk_frameworks);
        const policy_host_tests = b.addTest(.{
            .name = "test-exl3-policy-host",
            .root_module = policy_host_mod,
            .filters = policy_filters,
            .test_runner = testRunner(b),
            .max_rss = 1 * gib,
        });
        const run_policy_host = b.addRunArtifact(policy_host_tests);
        runEveryTime(run_policy_host);
        run_policy_host.setName("run test-exl3-policy-host");
        run_policy_host.addArg("--env=SUSHI_TEST_STEP=test-exl3-policy-host");
        if (test_log) |path| run_policy_host.addArg(b.fmt("--env=SUSHI_TEST_LOG={s}", .{path}));
        addLaneArgs(b, run_policy_host, .cpu, slot_caps);
        run_policy_host.step.max_rss = host_run_gib * gib;
        test_host_step.dependOn(&run_policy_host.step);
        if (test_filter == null) test_host_step.dependOn(countGuard(b, count_guard, policy_host_tests));
    };
    const ScheduledRun = struct { run: *std.Build.Step.Run, weight: u16 };
    var scheduled_runs: std.ArrayList(ScheduledRun) = .empty;
    var count_guards: std.ArrayList(*std.Build.Step) = .empty;
    // Top-level `src/device.zig` (`sushi_device` module) unit tests: MLX-free, run in both `test-host` and `test`.
    if (deviceHostFilters(b, test_filter)) |device_filters| {
        const device_test_mod = addDeviceModule(b, target, optimize, strip);
        linkApple(device_test_mod, macos_sdk_frameworks);
        const device_tests = b.addTest(.{
            .name = "test-host-device",
            .root_module = device_test_mod,
            .filters = device_filters,
            .test_runner = testRunner(b),
            .max_rss = 1 * gib,
        });
        test_build.dependOn(&b.addInstallArtifact(device_tests, .{ .dest_dir = .{ .override = .{ .custom = "tests" } } }).step);
        if (runs.add(device_tests, device_tests.name, &.{}, false, host_run_gib, false, .cpu, .{ "test-host", null, null })) |run_device_tests| {
            test_host_step.dependOn(&run_device_tests.step);
            scheduled_runs.append(b.allocator, .{ .run = run_device_tests, .weight = 1 }) catch @panic("OOM");
            if (test_filter == null) {
                const device_count = countGuard(b, count_guard, device_tests);
                test_host_step.dependOn(device_count);
                count_guards.append(b.allocator, device_count) catch @panic("OOM");
            }
        }
    }
    const domains: []const DomainBuild = if (test_model == .exl3 or test_model == .enc)
        &.{}
    else
        addTestDomains(b, test_env, test_model, test_filter);
    for (domains) |domain| {
        test_build.dependOn(&b.addInstallArtifact(domain.compile, .{ .dest_dir = .{ .override = .{ .custom = "tests" } } }).step);
        var runs_any = false;
        for (domain.steps) |step| {
            var env: std.ArrayList([2][]const u8) = .empty;
            env.append(b.allocator, .{ "SUSHI_TEST_SELECT", step.select }) catch @panic("OOM");
            if (step.env) |kv| env.append(b.allocator, kv) catch @panic("OOM");
            if (qwen_preprocess_fixture) |fixture| env.append(b.allocator, .{ "QWEN_PREPROCESS_FIXTURE", fixture }) catch @panic("OOM");
            const uses_metallib = domain.domain.metallib;
            const run = runs.add(domain.compile, step.name, env.items, step.holds_cut orelse domain.domain.cut, step.run_gib orelse domain.domain.run_gib, uses_metallib, step.lane, .{ step.group, step.domain_group, step.alias_group }) orelse continue;
            if (uses_metallib) {
                run.addFileArg2(sushi_metallibs.with_tests, .{ .prefix = "--env=SUSHI_METALLIB=", .make_absolute = true });
            } else {
                // Fail loudly if a non-metallib domain ever tries to load sushi.metallib (keeps test_keys.py sound).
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
        // A binary none of whose steps runs (`-Dtest-step`, `-Dtest-skip-step`) is not compiled for its guard alone.
        if (runs_any) count_guards.append(b.allocator, countGuard(b, count_guard, domain.compile)) catch @panic("OOM");
    }

    // Zig collects tests from an artifact's root module only, so src/exl3 is its own.
    const exl3_builds: []const Exl3Build = if (test_model != null and test_model != .exl3)
        &.{}
    else
        addExl3TestBins(b, exl3_test_mod, test_filter);
    for (exl3_builds) |exl3| {
        test_build.dependOn(&b.addInstallArtifact(exl3.compile, .{ .dest_dir = .{ .override = .{ .custom = "tests" } } }).step);
        var runs_any = false;
        for (exl3.steps) |step| {
            var env: std.ArrayList([2][]const u8) = .empty;
            if (step.select.len > 0) env.append(b.allocator, .{ "SUSHI_TEST_SELECT", step.select }) catch @panic("OOM");
            if (step.env) |kv| env.append(b.allocator, kv) catch @panic("OOM");
            const run_exl3 = runs.add(
                exl3.compile,
                step.name,
                env.items,
                step.holds_cut orelse exl3.area.cut,
                step.run_gib orelse exl3.area.run_gib,
                exl3.area.metallib,
                step.lane,
                .{ step.group, step.domain_group, null },
            ) orelse continue;
            if (exl3.area.metallib) {
                run_exl3.addFileArg2(sushi_metallibs.with_tests, .{ .prefix = "--env=SUSHI_METALLIB=", .make_absolute = true });
            } else {
                run_exl3.addArg("--env=SUSHI_METALLIB=/dev/null");
            }
            scheduled_runs.append(b.allocator, .{ .run = run_exl3, .weight = step.weight }) catch @panic("OOM");
            runs_any = true;
        }
        if (runs_any) count_guards.append(b.allocator, countGuard(b, count_guard, exl3.compile)) catch @panic("OOM");
    }

    const encoder_tests = b.addTest(.{
        .test_runner = testRunner(b),
        .max_rss = 7 * gib,
        .name = "test-encoder",
        .root_module = encoder_mod,
        .filters = test_filter orelse &.{},
    });
    if ((test_model == null or test_model == .enc) and encoderSelected(b, test_filter)) {
        test_build.dependOn(&b.addInstallArtifact(encoder_tests, .{ .dest_dir = .{ .override = .{ .custom = "tests" } } }).step);
        if (runs.add(encoder_tests, encoder_tests.name, &.{}, false, 7, false, .gpu, .{ null, null, null })) |run_encoder| {
            run_encoder.addArg("--env=SUSHI_METALLIB=/dev/null");
            scheduled_runs.append(b.allocator, .{ .run = run_encoder, .weight = 45 }) catch @panic("OOM");
            count_guards.append(b.allocator, countGuard(b, count_guard, encoder_tests)) catch @panic("OOM");
        }
    }

    if (test_model == null) if (sushibarFilters(b, test_filter)) |filters| {
        const bar_tests = b.addTest(.{
            .test_runner = testRunner(b),
            .max_rss = 1 * gib,
            .name = "test-sushibar",
            .root_module = sushibarModule(b, target, optimize, strip, macos_sdk_frameworks),
            .filters = filters,
        });
        test_build.dependOn(&b.addInstallArtifact(bar_tests, .{ .dest_dir = .{ .override = .{ .custom = "tests" } } }).step);
        if (runs.add(bar_tests, bar_tests.name, &.{}, false, 1, false, .cpu, .{ null, null, null })) |run_bar| {
            scheduled_runs.append(b.allocator, .{ .run = run_bar, .weight = 1 }) catch @panic("OOM");
            count_guards.append(b.allocator, countGuard(b, count_guard, bar_tests)) catch @panic("OOM");
        }
    };

    // Register run steps longest-pole-first. Zig's build runner (`Maker.zig`) shuffles direct step deps and uses a
    // LIFO `memory_blocked_steps` stack with head-of-line blocking under `--maxrss`; in an unfiltered full suite,
    // gating short/medium steps behind `lint_step` (~0.3s) ensures every `>= long_pole_min_weight` step claims its
    // RSS budget and starts immediately at t=0 before fast steps or `alone_tests` fill the stack.
    std.mem.sort(ScheduledRun, scheduled_runs.items, {}, struct {
        fn gt(_: void, a: ScheduledRun, c: ScheduledRun) bool {
            return a.weight > c.weight;
        }
    }.gt);
    const gate_short_steps = test_filter == null and runs.only.len == 0;
    for (scheduled_runs.items) |entry| {
        if (gate_short_steps and entry.weight < long_pole_min_weight) {
            entry.run.step.dependOn(lint_step);
        }
        test_step.dependOn(&entry.run.step);
    }
    for (count_guards.items) |guard_step| test_step.dependOn(guard_step);

    runs.finish();

    guardBenchFiles(b, build_roots);
    const ubench_step = b.step("ubench", "Build zig-out/bin/sushi-ubench (always ReleaseFast): the microbenches, which no test step builds");
    ubench_step.dependOn(&install_metallib.step);
    ubench_step.dependOn(&install_ubench_metallib.step);
    ubench_step.dependOn(&b.addInstallArtifact(addUbench(b, ubench_options, target, strip_opt, macos_sdk, macos_sdk_frameworks), .{}).step);

    const host_check_step = b.step("exl3-host-check", "Compile the sushi_exl3 module and its tests against the minimal host root src/exl3/host_min.zig (nothing links or runs)");
    for (addExl3HostCheck(b, target, strip_opt, build_options)) |check| host_check_step.dependOn(&check.step);

    addArchSlice(b, target, optimize, strip, build_options);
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
    return opts;
}

/// Returns the single architecture a domain scopes itself to when the user did not pass `-Darchs=...`.
fn domainScopedArch(global_archs: []const []const u8, scoped_arch: ?[]const u8) ?[]const u8 {
    if (global_archs.len != 0) return null;
    return scoped_arch;
}

/// `-Darchs=qwen4,glm5`: the architectures this build serves, named as `src/arch/registry.zig` names them; empty is
/// every registered one. An arch left out has no prong in the dispatch unions, so none of its code is analysed.
var built_archs: []const []const u8 = &.{};

/// An arch folder (one with `build_roots.zon`) whose arch `-Darchs` leaves out: its tests have no step.
fn archLeftOut(b: *std.Build, folder: []const u8) bool {
    if (built_archs.len == 0 or folder.len == 0) return false;
    for (built_archs) |a| if (std.mem.eql(u8, a, folder)) return false;
    buildRootHandle(b).access(b.graph.io, b.fmt("src/{s}/build_roots.zon", .{folder}), .{}) catch return false;
    return true;
}

fn archList(b: *std.Build) []const []const u8 {
    const raw = b.option([]const u8, "archs", "Architectures to build, comma separated (default: every registered one)") orelse return &.{};
    var out: std.ArrayList([]const u8) = .empty;
    var it = std.mem.tokenizeScalar(u8, raw, ',');
    while (it.next()) |name| out.append(b.allocator, name) catch @panic("OOM");
    return out.items;
}

/// `sushibar`: the menu bar app. It links no MLX or server module, only the Objective-C runtime and AppKit.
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

/// The filters of `test-sushibar`, sushibar's AppKit tests (those of `sushibar_main.zig`; its logic and proc files are
/// host-tier); null when the user's filters select none of them.
fn sushibarFilters(b: *std.Build, user: ?[]const []const u8) ?[]const []const u8 {
    const path = "src/sushibar_main.zig";
    const source = buildRootHandle(b).readFileAlloc(b.graph.io, path, b.allocator, .limited(16 << 20)) catch |e| std.debug.panic("{s}: {t}", .{ path, e });
    b.dependOnFileContents(b.path(path));
    var names: std.ArrayList([]const u8) = .empty;
    appendTestNames(b, &names, "sushibar_main", source);
    const filters = user orelse return &.{"sushibar_main.test."};
    var out: std.ArrayList([]const u8) = .empty;
    for (names.items) |name| if (selectedByUser(filters, name)) out.append(b.allocator, nameFilter(name, names.items, filters)) catch @panic("OOM");
    return if (out.items.len == 0) null else out.items;
}

/// Filters for the MLX-free `src/exl3/policy.zig` host-tier test binary; null when the user's filter selects none.
fn exl3PolicyHostFilters(b: *std.Build, user: ?[]const []const u8) ?[]const []const u8 {
    const path = "src/exl3/policy.zig";
    const source = buildRootHandle(b).readFileAlloc(b.graph.io, path, b.allocator, .limited(16 << 20)) catch |e| std.debug.panic("{s}: {t}", .{ path, e });
    b.dependOnFileContents(b.path(path));
    var names: std.ArrayList([]const u8) = .empty;
    appendTestNames(b, &names, "policy", source);
    const filters = user orelse return &.{"policy.test."};
    var out: std.ArrayList([]const u8) = .empty;
    for (names.items) |name| if (selectedByUser(filters, name)) out.append(b.allocator, nameFilter(name, names.items, filters)) catch @panic("OOM");
    return if (out.items.len == 0) null else out.items;
}

/// Filters for the MLX-free `src/device.zig` (`sushi_device`) host-tier test binary; null when the user's filter selects none.
fn deviceHostFilters(b: *std.Build, user: ?[]const []const u8) ?[]const []const u8 {
    const path = "src/device.zig";
    const source = buildRootHandle(b).readFileAlloc(b.graph.io, path, b.allocator, .limited(16 << 20)) catch |e| std.debug.panic("{s}: {t}", .{ path, e });
    b.dependOnFileContents(b.path(path));
    var names: std.ArrayList([]const u8) = .empty;
    appendTestNames(b, &names, "device", source);
    const filters = user orelse return &.{"device.test."};
    var out: std.ArrayList([]const u8) = .empty;
    for (names.items) |name| if (selectedByUser(filters, name)) out.append(b.allocator, nameFilter(name, names.items, filters)) catch @panic("OOM");
    return if (out.items.len == 0) null else out.items;
}

/// `sushi-ubench`: the microbench harness and the bench bodies, a binary of its own. It stamps the commit it was
/// built from so a stale or dirty binary refuses to take a number.
fn addUbench(b: *std.Build, build_options: *std.Build.Step.Options, target: std.Build.ResolvedTarget, strip_opt: ?bool, macos_sdk: ?[]const u8, macos_sdk_frameworks: ?[]const u8) *std.Build.Step.Compile {
    const ubench_strip = resolveStrip(strip_opt, .ReleaseFast);
    // A run step that always runs: a configure-time read would stay cached across commits.
    const stamp_run = b.addSystemCommand(&.{ "sh", "-c", stamp_script });
    stamp_run.setCwd(b.path("."));
    stamp_run.has_side_effects = true;
    const stamp = b.createModule(.{
        .root_source_file = stamp_run.captureStdOut(.{ .basename = "ubench_stamp.zig" }),
        .strip = ubench_strip,
    });
    const opts_mod = build_options.createModule();
    opts_mod.strip = ubench_strip;
    const ubench_device = addDeviceModule(b, target, .ReleaseFast, ubench_strip);
    const mod = b.createModule(.{
        .root_source_file = b.path("src/ubench_main.zig"),
        .target = target,
        .optimize = .ReleaseFast,
        .strip = ubench_strip,
        .link_libcpp = true,
        .imports = &.{
            .{ .name = "build_options", .module = opts_mod },
            .{ .name = "ubench_stamp", .module = stamp },
            .{ .name = "sushi_device", .module = ubench_device },
        },
    });
    addMlxLib(b, mod);
    const exl3 = addExl3Module(b, mod, ubench_device, target, .ReleaseFast, ubench_strip);
    mod.addImport("sushi_encoder", addEncoderModule(b, mod, exl3, ubench_device, target, .ReleaseFast, ubench_strip));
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
    addTpShim(b, mod, target, .ReleaseFast, ubench_strip, macos_sdk);
    return b.addExecutable(.{ .name = "sushi-ubench", .root_module = mod });
}

const stamp_script =
    \\printf 'pub const commit = "%s";\npub const dirty = %s;\npub const repo = "%s";\n' \
    \\  "$(git rev-parse HEAD)" "$(test -n "$(git status --porcelain --untracked-files=no)" && echo true || echo false)" "$(pwd -P)"
;

/// What an arch folder declares to the build in `src/<arch>/build_roots.zon`, so the shared build names no arch: an
/// offline tool built in place of the server by `-D<option>=true` (the tool itself is in the arch's `tools`), and the
/// arch's microbench files, by path from the repo root. A dropped folder takes its options with it.
const BuildRoots = struct {
    tools: []const struct { option: []const u8, help: []const u8 } = &.{},
    benches: []const []const u8 = &.{},
};

fn parseBuildRoots(arena: std.mem.Allocator, source: [:0]const u8, diag: *std.zon.parse.Diagnostics) !BuildRoots {
    return std.zon.parse.fromSlice(BuildRoots, .{ .gpa = arena, .arena = arena, .source = source, .diagnostics = diag });
}

/// The folders of `src/`, in name order.
fn srcFolders(b: *std.Build) []const []const u8 {
    const io = b.graph.io;
    var src = buildRootHandle(b).openDir(io, "src", .{ .iterate = true }) catch |e| std.debug.panic("src: {t}", .{e});
    defer src.close(io);
    b.dependOnDirectoryContents(b.path("src"));
    var folders: std.ArrayList([]const u8) = .empty;
    var it = src.iterate();
    while (it.next(io) catch |e| std.debug.panic("src: {t}", .{e})) |entry| {
        if (entry.kind == .directory or entry.kind == .sym_link) folders.append(b.allocator, b.dupe(entry.name)) catch @panic("OOM");
    }
    std.mem.sortUnstable([]const u8, folders.items, {}, struct {
        fn lt(_: void, x: []const u8, y: []const u8) bool {
            return std.mem.lessThan(u8, x, y);
        }
    }.lt);
    return folders.items;
}

/// Every `src/<folder>/build_roots.zon`, in folder order.
fn archBuildRoots(b: *std.Build) []const BuildRoots {
    const io = b.graph.io;
    var out: std.ArrayList(BuildRoots) = .empty;
    for (srcFolders(b)) |folder| {
        b.dependOnDirectoryContents(b.path(b.fmt("src/{s}", .{folder})));
        const path = b.fmt("src/{s}/build_roots.zon", .{folder});
        const source = buildRootHandle(b).readFileAllocOptions(io, path, b.allocator, .limited(1 << 16), .of(u8), 0) catch |e| switch (e) {
            error.FileNotFound, error.NotDir => continue,
            else => std.debug.panic("{s}: {t}", .{ path, e }),
        };
        b.dependOnFileContents(b.path(path));
        var diag: std.zon.parse.Diagnostics = undefined;
        const roots = parseBuildRoots(b.allocator, source, &diag) catch |e| {
            if (e == error.ParseZon) diag.log(path);
            std.debug.panic("{s}: {t}", .{ path, e });
        };
        out.append(b.allocator, roots) catch @panic("OOM");
    }
    return out.items;
}

/// The first declared offline tool whose `-D` option is on; null builds the server. A tool is run through
/// `src/tool_root.zig`, which finds it by this name in the declaring arch's `tools`.
fn toolRoot(b: *std.Build, roots: []const BuildRoots) ?[]const u8 {
    var picked: ?[]const u8 = null;
    for (roots) |r| for (r.tools) |tool| {
        if (b.option(bool, tool.option, tool.help) orelse false) picked = picked orelse tool.option;
    };
    return picked;
}

/// A microbench file holds no `test` block: a bench is timed by `sushi-ubench`, never run by the suite.
/// `ubench_report.zig` is the harness's host tier and keeps its tests.
fn guardBenchFiles(b: *std.Build, roots: []const BuildRoots) void {
    const io = b.graph.io;
    const shared = [_][]const u8{ "src/ubench_shared.zig", "src/exl3_ubench/ubench.zig", "src/encoder/ubench.zig" };
    var files: std.ArrayList([]const u8) = .empty;
    files.appendSlice(b.allocator, &shared) catch @panic("OOM");
    for (roots) |r| files.appendSlice(b.allocator, r.benches) catch @panic("OOM");
    for (files.items) |path| {
        const source = buildRootHandle(b).readFileAlloc(io, path, b.allocator, .limited(8 << 20)) catch |e| std.debug.panic("{s}: {t}", .{ path, e });
        b.dependOnFileContents(b.path(path));
        var lines = std.mem.splitScalar(u8, source, '\n');
        while (lines.next()) |line| {
            const at = std.mem.indexOf(u8, line, "test \"") orelse continue;
            if (std.mem.trim(u8, line[0..at], " ").len == 0)
                std.debug.panic("{s} holds a test block: a microbench is never a test ({s})", .{ path, line });
        }
    }
}

fn linkApple(module: *std.Build.Module, macos_sdk_frameworks: ?[]const u8) void {
    if (macos_sdk_frameworks) |fw_path| module.addFrameworkPath(.{ .cwd_relative = fw_path });
    module.linkFramework("IOKit", .{});
    module.linkFramework("CoreFoundation", .{});
    module.linkFramework("Foundation", .{});
    module.linkFramework("Metal", .{});
    module.linkFramework("IOSurface", .{});
}

fn addVideoFrames(b: *std.Build, module: *std.Build.Module) void {
    module.addCSourceFile(.{ .file = b.path("lib/video_frames.m"), .flags = &.{ "-O2", "-fobjc-arc" } });
    module.linkFramework("AVFoundation", .{});
    module.linkFramework("CoreMedia", .{});
    module.linkFramework("CoreGraphics", .{});
}

fn linkImageIO(module: *std.Build.Module, target: std.Build.ResolvedTarget) void {
    if (target.result.os.tag != .macos) return;
    module.linkFramework("ImageIO", .{});
    module.linkFramework("CoreGraphics", .{});
}

/// Tests split out of `cooler_load_fault_test.zig` into `cooler-load-fault-mlx` (sibling step `cooler-load-fault-pool`
/// excludes this exact slice so every test runs once and new tests land automatically in the pool sibling).
const cooler_load_fault_mlx_tests = [_]TestRef{
    .{ .file = "cooler_load_fault_test", .name = "cooler contract: a Cooler load failed at the first checked MLX call of any step, or the last of a bring-up step, leaves nothing of it behind" },
};

/// Tests split out of `cooler_requests_fault_test.zig` into `cooler-requests-fault-spec` (sibling step
/// `cooler-requests-fault-rows` excludes this exact slice for a ~50/50 wall-time balance).
const cooler_requests_fault_spec_tests = [_]TestRef{
    .{ .file = "cooler_requests_fault_test", .name = "cooler contract: speculative rows failed at any checked MLX call site their solo plain requests lack, at its first call or its last, leave the next rows their solo tokens and the pool as it was" },
    .{ .file = "cooler_requests_fault_test", .name = "cooler contract: a Cooler request failed at any of its checked MLX call sites leaves the engine as a whole request does, and the next says the same tokens" },
};

/// Heavy affine FC full-matrix sweeps split out of `tensor/route_test.zig` into parallel `test-kernels-affine-*`
/// run steps (sibling step `test-kernels-route` excludes both so every test runs once).
const kernels_affine_f16_tests = [_]TestRef{
    .{ .file = "tensor/route_test", .name = "engine affine FC full matrix matches MLX (f16, f32 quant/dequant, bits 2..8, groups 32/64/128, qmm plans, and gather_qmm)" },
};
const kernels_affine_bf16_tests = [_]TestRef{
    .{ .file = "tensor/route_test", .name = "engine affine FC full matrix matches MLX (bf16, bits 2..8, groups 32/64/128, qmm plans, and gather_qmm)" },
};
const kernels_affine_all_tests = kernels_affine_f16_tests ++ kernels_affine_bf16_tests;

/// The MLX tests compile as one binary per domain, `test-<name>`, named by what its tests prove. A domain holds every
/// test file of its `folders` (`src/<folder>/`) and the files it lists (`src/`-relative, without `.zig`); a listed file
/// leaves its folder's domain. A test file that no domain holds, or that two list, fails the configure by name.
/// `compile_gib` bounds the compile's RSS, `run_gib` each run step's (`--maxrss` schedules both); a `cut` domain's
/// steps can hold the Qwen cut, which `-Dfixture-cut=true` declares at `cut_run_gib`.
const test_domains = [_]TestDomain{
    .{
        .name = "cooler",
        .root = "src/tests_cooler.zig",
        .cut = true,
        .compile_gib = 8,
        .lane = .pso,
        .files = &.{
            "cooler_contract_test",  "cooler_late_test",         "cooler_load_test",       "cooler_manifest_test",
            "cooler_pool_test",      "cooler_prefill_bill_test", "cooler_load_fault_test", "hy4flash/hy4_late_test",
            "step5/step5_late_test",
        },
        .steps = &.{
            // Non-cut cooler steps (measured <= 2 GiB on tiny fixtures) declare `.holds_cut = false` so they do not
            // reserve 12 GiB cut slots and starve actual cut steps under `--maxrss`.
            .{ .name = "cooler-pool", .files = &.{"cooler_pool_test"}, .weight = 34 },
            // The manifest's cells warm whole loads: beside the load step, not after it.
            .{ .name = "cooler-manifest", .files = &.{"cooler_manifest_test"}, .holds_cut = false, .run_gib = 4, .weight = 25 },
            // The fault sweeps, each family's longest cells, split in two and run beside their family's step.
            .{ .name = "cooler-load-fault-mlx", .group = "cooler-load-fault", .files = &.{"cooler_load_fault_test"}, .tests = &cooler_load_fault_mlx_tests, .holds_cut = false, .run_gib = 5, .weight = 40 },
            .{ .name = "cooler-load-fault-pool", .group = "cooler-load-fault", .files = &.{"cooler_load_fault_test"}, .exclude_tests = &cooler_load_fault_mlx_tests, .holds_cut = false, .run_gib = 5, .weight = 34 },
            .{ .name = "cooler-load", .files = &.{ "cooler_contract_test", "cooler_load_test" }, .holds_cut = false, .run_gib = 4, .weight = 18 },
            .{ .name = "cooler-prefill-bill", .files = &.{"cooler_prefill_bill_test"}, .holds_cut = false, .run_gib = 2, .lane = .gpu, .weight = 2 },
            // Every test of the file runs alone (`alone_tests`).
            .{ .name = "cooler-late", .files = &.{"cooler_late_test"} },
            .{ .name = "cooler-late-hy4", .files = &.{"hy4flash/hy4_late_test"}, .holds_cut = false, .env = hy4_tf32_off },
        },
    },
    .{
        .name = "cooler-requests",
        .root = "src/tests_cooler_requests.zig",
        .alias_group = "test-cooler",
        .cut = true,
        .compile_gib = 8,
        .lane = .pso,
        .files = &.{
            "cooler_requests_test",      "cooler_requests_fault_test", "cooler_restore_test",
            "cooler_held_requests_test", "cooler_held_restore_test",
        },
        .steps = &.{
            // A served load per fixture held across the step's request-level cells (`heldLoad`), apart from the cells
            // that make their own loads.
            .{ .name = "cooler-held-requests", .files = &.{"cooler_held_requests_test"}, .weight = 24 },
            .{ .name = "cooler-held-restore", .files = &.{"cooler_held_restore_test"}, .weight = 30 },
            .{ .name = "cooler-requests-fault-spec", .group = "cooler-requests-fault", .files = &.{"cooler_requests_fault_test"}, .tests = &cooler_requests_fault_spec_tests, .holds_cut = false, .run_gib = 4, .weight = 14 },
            .{ .name = "cooler-requests-fault-rows", .group = "cooler-requests-fault", .files = &.{"cooler_requests_fault_test"}, .exclude_tests = &cooler_requests_fault_spec_tests, .holds_cut = false, .run_gib = 4, .weight = 10 },
            .{ .name = "cooler-requests", .files = &.{"cooler_requests_test"}, .holds_cut = false, .run_gib = 4, .weight = 20 },
            .{ .name = "cooler-restore", .files = &.{"cooler_restore_test"}, .holds_cut = false, .run_gib = 4, .weight = 16 },
        },
    },
    .{
        .name = "deepseek",
        .root = "src/tests_deepseek.zig",
        .scoped_arch = "dsv41",
        .folders = &.{"dsv41"},
        .compile_gib = 10,
        .run_gib = 9,
        .needs_encoder = true,
        .steps = &.{
            .{ .name = "test-deepseek-generate", .group = "test-deepseek-generate", .files = &.{"dsv41/dsv41_generate_test"}, .run_gib = 3, .weight = 62 },
            .{ .name = "test-deepseek-generate-kld", .group = "test-deepseek-generate", .files = &.{"dsv41/kld_capture"}, .run_gib = 3, .weight = 33 },
            .{ .name = "test-deepseek-core-model", .group = "test-deepseek-core", .files = &.{ "dsv41/dsv41_model_test", "dsv41/dsv41_kernels_test", "dsv41/dsv41_vision" }, .run_gib = 9, .weight = 34 },
            .{ .name = "test-deepseek-core", .group = "test-deepseek-core", .rest = true, .run_gib = 3, .weight = 36 },
            .{ .name = "test-deepseek-stream", .files = &.{"dsv41/dsv41_stream"}, .run_gib = 3, .weight = 25 },
        },
    },
    .{
        .name = "qwen",
        .root = "src/tests_qwen.zig",
        .scoped_arch = "qwen4",
        .folders = &.{"qwen4"},
        .cut = true,
        .compile_gib = 7,
        .run_gib = 6,
        .steps = &.{
            .{ .name = "test-qwen-shared", .group = "test-qwen-core", .files = &.{ "qwen4/qwen4_shared", "qwen4/qwen4_hc", "qwen4/qwen4_hc_prefill_test", "qwen4/qwen4_trunk_stq_test" }, .holds_cut = false, .run_gib = 4, .weight = 34 },
            .{ .name = "test-qwen-core", .group = "test-qwen-core", .rest = true, .weight = 38 },
            .{
                .name = "test-qwen-qsa",
                .files = &.{
                    "qwen4/qwen4_qsa",       "qwen4/qwen4_qsa_attn",  "qwen4/qwen4_qsa_gather", "qwen4/qwen4_qsa_select",
                    "qwen4/qwen4_qsa_state", "qwen4/qwen4_qsa_test",  "qwen4/qwen4_gdn",        "qwen4/gdn_decode",
                    "qwen4/qwen_vision",     "qwen4/qwen4_ssm_group",
                },
                .holds_cut = false,
                .run_gib = 4,
                .weight = 32,
            },
        },
    },
    .{
        .name = "glm",
        .root = "src/tests_glm.zig",
        .scoped_arch = "glm5",
        .folders = &.{"glm5"},
        .compile_gib = 7,
        .run_gib = 3,
        .metallib = false,
        .steps = &.{
            .{ .name = "test-glm-capture", .files = &.{ "glm5/glm5_kld_capture", "glm5/glm5_regrow_test", "glm5/glm5_shared" }, .weight = 30 },
            .{ .name = "test-glm-attn", .group = "test-glm-core", .files = &.{ "glm5/glm5_attention", "glm5/glm5_dflash_ffn", "glm5/glm5_kda_prework", "glm5/glm5_kda_value_rows", "glm5/glm5_hc_prefill" }, .weight = 34 },
            .{ .name = "test-glm-core", .group = "test-glm-core", .rest = true, .weight = 42 },
        },
    },
    .{ .name = "mimo", .root = "src/tests_mimo.zig", .scoped_arch = "mimo2", .folders = &.{"mimo2"}, .run_gib = 3, .metallib = false, .weight = 14 },
    // Cold compile peaks at 8.85 GB: 9 GiB leaves 9% over it.
    .{
        .name = "hy4",
        .root = "src/tests_hy4.zig",
        .scoped_arch = "hy4flash",
        .folders = &.{"hy4flash"},
        .compile_gib = 9,
        .run_gib = 3,
        .needs_encoder = true,
        .env = hy4_tf32_off,
        .steps = &.{
            .{ .name = "test-hy4-stq", .files = &.{ "hy4flash/hy4_stq_test", "hy4flash/hy4_layer_major", "hy4flash/hy4_oracle_test" }, .weight = 28 },
            .{ .name = "test-hy4-plan", .files = &.{ "hy4flash/hy4_plan_test", "hy4flash/hy4_plan_audit_test" }, .weight = 39 },
            .{ .name = "test-hy4-request", .files = &.{ "hy4flash/hy4_request_test", "hy4flash/hy4_ledger_test" }, .weight = 34 },
            .{ .name = "test-hy4-core", .rest = true, .weight = 20 },
        },
    },
    .{
        .name = "step5",
        .root = "src/tests_step5.zig",
        .scoped_arch = "step5",
        .folders = &.{"step5"},
        .compile_gib = 8,
        .run_gib = 3,
        .env = step5_tf32_off,
        .weight = 10,
    },
    .{
        .name = "kernels",
        .root = "src/tests_kernels.zig",
        .folders = &.{ "tensor", "tensor/plan" },
        .run_gib = 4,
        .lane = .pso,
        .files = &.{
            "affine_int8_nax", "attn_kernels",       "dflash_conv",    "dflash_qmv", "expert_bf16_kernels", "fp8_block",    "fp8_int8_nax", "hc_kernels",
            "linear",          "metal",              "metal_mlx",      "mlx",        "mlx_kernel_keys",     "mlx_pages",    "mlx_util",     "moe_gqmv",
            "moe_router",      "moe_stream_compute", "mtp_dense_rows", "mtp_qmv",    "nax_gate",            "sampler_draw", "verify_moe",   "verify_qmm",
        },
        .steps = &.{
            .{ .name = "test-kernels-stock", .files = &.{ "tensor/stock_test", "tensor/core_test" }, .run_gib = 4, .weight = 40 },
            .{ .name = "test-kernels-nax", .files = &.{ "affine_int8_nax", "fp8_int8_nax", "verify_moe", "verify_qmm", "nax_gate" }, .run_gib = 4, .weight = 35 },
            .{ .name = "test-kernels-core", .rest = true, .run_gib = 4, .weight = 30 },
            .{ .name = "test-kernels-affine-f16", .files = &.{"tensor/route_test"}, .tests = &kernels_affine_f16_tests, .run_gib = 2, .weight = 16 },
            .{ .name = "test-kernels-affine-bf16", .files = &.{"tensor/route_test"}, .tests = &kernels_affine_bf16_tests, .run_gib = 2, .weight = 25 },
            .{ .name = "test-kernels-route", .files = &.{"tensor/route_test"}, .exclude_tests = &kernels_affine_all_tests, .run_gib = 3, .weight = 22 },
        },
    },
    .{ .name = "generate", .root = "src/tests_generate.zig", .compile_gib = 10, .run_gib = 2, .weight = 14, .folders = &.{"scheduler"}, .files = &.{
        "arm_trial",    "degenerate",     "dflash",         "dflash_round", "drafter_round", "forward_diag", "generate",    "group_sched",        "hc_prefill",   "kv_cache_test",
        "kv_quant",     "mtp",            "mtp_plan",       "mtp_policy",   "mtp_round",     "mtp_tick",     "prefill_job", "prefill_plan",       "restore_dump", "row_store",
        "sampler_test", "scheduler_test", "slot_admission", "slot_outcome", "spec_commit",   "spec_types",   "ssm_cache",   "trunk_helpers_test", "trunk_stq",    "trunk_test",
    } },
    // `tests` is the `load` domain's root: its own test only names the files `test-load` reaches.
    .{ .name = "load", .root = "src/tests.zig", .folders = &.{ "arch", "expert_stream", "model_load" }, .compile_gib = 8, .run_gib = 7, .weight = 24, .files = &.{
        "arch_host_stub", "billing/bills_live_test", "cooler_side", "cooler_warm", "engram",        "exl3_flat_layout_test", "expert_io",       "expert_store",      "expert_stream_test",
        "hidden_capture", "imatrix",                 "kld",         "kld_calib",   "layer_weights", "model_test",            "model_discovery", "model_load",        "model_registry_test",
        "ngram_store",    "owned_weights",           "pack_index",  "tests",       "tp",            "transient_peak",        "vision_common",   "repack_stamp_test",
    } },
    .{ .name = "server", .root = "src/tests_server.zig", .compile_gib = 12, .run_gib = 3, .weight = 32, .needs_version = true, .needs_encoder = true, .files = &.{
        "adaptive_serving", "anthropic",     "bench",             "byte_budget",     "chat_completions", "cli_dispatch",   "cli_flags",     "cli_serve",     "cli_test", "completions",
        "downloads",        "gemini_api",    "generation_stream", "http_conn_test",  "http_head",        "launch",         "loop_download", "main",          "metrics",  "model_settings",
        "models_api",       "repack",        "request_admission", "request_ingress", "request_media",    "request_policy", "responses",     "responses_api", "server",   "server_test",
        "settings_api",     "sleep_inhibit", "status",            "stream_pump",     "version",          "vision_queue",
    } },
    .{ .name = "prefix-cache", .root = "src/tests_prefix_cache.zig", .run_gib = 2, .weight = 24, .files = &.{
        "disk_placement",          "disk_placement_test",      "dsv41/dsv41_prefix_cache_test", "glm5/glm5_prefix_cache_test",
        "kv_disk_fs",              "kv_disk_index",            "kv_disk_index_test",            "kv_disk_persist_test",
        "kv_disk_restore_test",    "live_points",              "prefix_cache",                  "prefix_cache_admin",
        "prefix_cache_commit",     "prefix_cache_commit_test", "prefix_cache_evict_test",       "prefix_cache_index_test",
        "prefix_vfs_tensors_test", "qwen4/qwen4_disk_qsa",     "qwen4/qwen4_prefix_cache_test", "safetensors",
    } },
};

/// Tests that run alone, each in a process of its own (a step named `step`), left out of their file's step: what they
/// prove holds only on state the process starts with. `name` is the test's name in `src/<file>.zig`.
const alone_tests = [_]AloneTest{
    .{ .step = "cooler-late-qwen-tinies", .holds_cut = false, .run_gib = 2, .weight = 46, .file = "cooler_late_test", .name = "cooler contract: after a Cooler load's served warm, lengths, widest chunk, restore and bench compile no kernel, on the Qwen tinies" },
    .{ .step = "cooler-late-qwen-cut", .weight = 16, .file = "cooler_late_test", .name = "cooler contract: after a Cooler load's served warm, lengths, widest chunk, restore and bench compile no kernel, on the Qwen cut" },
    .{ .step = "cooler-late-dsv41", .holds_cut = false, .weight = 26, .file = "cooler_late_test", .name = "cooler contract: after a Cooler load's served warm, lengths, restore and bench compile no kernel, on DeepSeek" },
    .{ .step = "cooler-late-dsv41-group-dspark", .holds_cut = false, .weight = 14, .file = "cooler_requests_test", .name = "cooler contract: a warmed DeepSeek load runs grouped DSpark rounds of three requests on its plans and compiles nothing in them" },
    .{ .step = "cooler-late-hy4", .holds_cut = false, .weight = 14, .file = "cooler_late_test", .name = "cooler contract: after a Cooler load's served warm, lengths, restore and bench compile no kernel, on Hy4" },
    .{ .step = "cooler-late-step5", .holds_cut = false, .env = step5_tf32_off, .file = "cooler_late_test", .name = "cooler contract: after a Cooler load's served warm, lengths, restore and bench compile no kernel, on Step5" },
    .{ .step = "cooler-late-lend", .holds_cut = false, .weight = 14, .file = "cooler_late_test", .name = "cooler contract: after a Cooler load's warm, and after one whose served warm its manifest skipped, a prefill that lends decoder pools compiles no kernel" },
    .{ .step = "deepseek-late-new-row-count", .file = "dsv41/dsv41_kernels_test", .name = "dsv41 kernels: a new row count, pick count, split count or context width compiles no new Metal library" },
    .{ .step = "deepseek-late-group-dspark-plans", .weight = 8, .file = "dsv41/dsv41_close_test", .name = "dsv41 plans: the pipelines made for grouped DSpark ticks from the plans cover every way a tick splits the joined rows, keeps its blocks' rows and drafts, at each depth and at a load of few joined rows (DSV41_STQ_TINY)" },
    .{ .step = "deepseek-late-stq", .weight = 12, .file = "dsv41/dsv41_generate_test", .name = "dsv41 engine: STQ load without drafter, joined rows, NAX GEMM, sampled DSpark, image splice, and streamed wide chunks compile nothing after warm (DSV41_STQ_TINY)" },
    .{ .step = "deepseek-late-release-layout", .weight = 12, .file = "dsv41/dsv41_generate_test", .name = "dsv41 engine: the release's layout (FP8 trunk, MXFP4 experts) on Sushi Cooler with no drafter and with DSpark on a streamed cache asks MLX nothing and compiles nothing after warm (DSV41_TINY)" },
    .{ .step = "deepseek-late-manifest", .weight = 2, .file = "dsv41/dsv41_pipelines", .name = "dsv41 pipelines: a load with no manifest writes one with the wide chunks' recipes, and a load from it skips the engine's forwards, serves the same tokens and compiles none inside a prompt or tiled index scan (DSV41_STQ_TINY)" },
    .{ .step = "hy4-late-bf16-served", .holds_cut = false, .weight = 10, .env = hy4_tf32_off, .file = "hy4flash/hy4_late_test", .name = "hy4 late: after a Cooler load's served warm, a chunk's short last span and an image request's encode and prompt prefill compile no kernel (HY4_BF16_TINY)" },
    .{ .step = "hy4-late-stq-served", .holds_cut = false, .weight = 16, .env = hy4_tf32_off, .file = "hy4flash/hy4_late_test", .name = "hy4 late: after a Cooler load's served warm, a chunk's short last span, an image splice, a 2..8-row verify and joined ticks compile no kernel (HY4_STQ_TINY)" },
    .{ .step = "hy4-late-span-tail-warm", .holds_cut = false, .weight = 4, .env = hy4_tf32_off, .file = "hy4flash/hy4_late_test", .name = "hy4 late: the kernel warm alone makes every pipeline a chunk's short last span takes through the gate and W_o, at every width a rows arm serves (HY4_STQ_TINY)" },
    .{ .step = "hy4-late-tower-bf16", .weight = 14, .file = "hy4flash/hy4_vision_test", .name = "hy4 vision: a Cooler load's tower warms before the seal, so an image of any grid compiles nothing inside a request, at the release's widths, its matrices BF16" },
    .{ .step = "hy4-late-tower-affine", .weight = 2, .file = "hy4flash/hy4_vision_test", .name = "hy4 vision: a Cooler load's tower warms before the seal, so an image of any grid compiles nothing inside a request, at the release's widths, its matrices affine 8" },
    .{ .step = "hy4-late-embed-gather", .weight = 6, .file = "hy4flash/hy4_stq_test", .name = "hy4 stq: after warmKernels a GPU embedding gather of any block count, in any order, makes no pipeline (HY4_STQ_TINY, HY4_BF16_TINY_STQ)" },
    .{ .step = "hy4-late-vision-image", .weight = 2, .file = "hy4flash/hy4_vision_test", .name = "hy4 vision: after warmKernels an image prompt's prefill makes no pipeline a text prefill of its width did not (HY4_BF16_TINY)" },
    .{ .step = "step5-late-bf16-served", .holds_cut = false, .run_gib = 5, .weight = 5, .env = step5_tf32_off, .file = "step5/step5_late_test", .name = "step5 late: after a Cooler load's served warm, image encode + splice and joined ticks compile no kernel (STEP5_BF16_TINY)" },
    .{ .step = "qwen-late-gdn-captured-verify", .holds_cut = false, .file = "qwen4/gdn_decode", .name = "gdn recur: on the engine before the seal a captured verify makes the replay kernel at each count up to its own" },
    .{ .step = "qwen-late-gdn-final-state", .holds_cut = false, .file = "qwen4/gdn_decode", .name = "gdn recur: on the engine before the seal a verify that keeps only its final state makes the replay at each count up to its own" },
    .{ .step = "qwen-late-vision-tower", .holds_cut = false, .weight = 2, .file = "qwen4/qwen_vision", .name = "qwen vision: a Cooler load's tower warms before the seal, so images and videos of any grid compile nothing inside a request" },
    .{ .step = "qwen-late-qsa-split", .holds_cut = false, .file = "qwen4/qwen4_qsa_select", .name = "qsa select on the engine before the seal makes the split's pipelines, so a long select after it compiles none" },
    .{ .step = "qwen-late-qsa-row-class", .holds_cut = false, .file = "qwen4/qwen4_qsa_select", .name = "qsa select before the seal, at the one row class a warm's wide chunk takes, makes every row class's, so a chunk's remainder of any width compiles none" },
    .{ .step = "kernels-late-f32-simd", .file = "tensor/route_test", .name = "engine f32 matmul on the SIMD tiles: the first use of a tile before the seal makes every alignment of it, so no length compiles inside a request" },
    .{ .step = "kernels-late-bf16-nax", .file = "tensor/route_test", .name = "engine bf16 matmul on the NAX tiles: a weight's first product before the seal makes what every row count to the widest chunk picks, so no length compiles inside a request" },
    .{ .step = "kernels-late-by-size", .file = "tensor/route_test", .name = "engine kernels a request's lengths pick by size: an elementwise op's and a matrix-vector product's first use before the seal makes every size's, so a long prompt compiles nothing" },
};

/// Resource concurrency lane for `scripts/test_runner.zig`'s POSIX `flock` slot pool:
/// `.cpu` runs unthrottled (zero Metal/GPU usage), `.gpu` takes one GPU slot, and `.pso`
/// takes a PSO-compiler slot before a GPU slot (strict total order `pso < gpu`).
const Lane = enum { cpu, gpu, pso };

const TestProfile = enum { auto, @"32g", @"80g", @"200g", off };

const SlotCaps = struct { gpu: u32 = 0, pso: u32 = 0 };

fn resolveSlotCaps(
    profile: TestProfile,
    gpu_override: ?u32,
    pso_override: ?u32,
    targeted_single: bool,
) SlotCaps {
    const base: SlotCaps = switch (profile) {
        .auto => if (targeted_single) .{} else .{ .gpu = 12, .pso = 6 },
        .@"32g" => .{ .gpu = 4, .pso = 2 },
        .@"80g" => .{ .gpu = 12, .pso = 6 },
        .@"200g" => .{ .gpu = 20, .pso = 8 },
        .off => .{},
    };
    return .{
        .gpu = gpu_override orelse base.gpu,
        .pso = pso_override orelse base.pso,
    };
}

/// Passes resource-lane throttle args on argv (never in `test-plan.json`'s `env` array,
/// so `tests/lib/test_keys.py` step keys stay identical across profiles for `--continue`).
fn addLaneArgs(b: *std.Build, run: *std.Build.Step.Run, lane: Lane, caps: SlotCaps) void {
    if (caps.gpu == 0 and caps.pso == 0) return;
    run.addArg(b.fmt("--lane={t}", .{lane}));
    if (lane != .cpu) {
        if (caps.gpu > 0) run.addArg(b.fmt("--gpu-slots={d}", .{caps.gpu}));
        if (lane == .pso and caps.pso > 0) run.addArg(b.fmt("--pso-slots={d}", .{caps.pso}));
    }
}

/// What every `alone_tests` entry proves: no kernel compiles after a load's warm or seal, which only a process whose
/// pipeline cache that load filled can show (an earlier test's compiles would hide a late one).
/// `holds_cut`: false for a test of a cut domain that never loads the Qwen cut (its runner then refuses it).
const AloneTest = struct { step: []const u8, holds_cut: ?bool = null, run_gib: ?u64 = null, lane: Lane = .pso, weight: ?u16 = null, file: []const u8, name: []const u8, env: ?[2][]const u8 = null };

/// A single named test in `src/<file>.zig`, used by `RunStep.tests` / `exclude_tests` to split a heavy test file.
const TestRef = struct { file: []const u8, name: []const u8 };

/// Hy4-Flash's and Step-5's tiny GPU cells hold their bytes with f32 products off TF32: the steps that run them set it, so no cell
/// depends on the caller's environment or on which test read MLX's TF32 setting first.
const hy4_tf32_off: [2][]const u8 = .{ "MLX_ENABLE_TF32", "0" };
const step5_tf32_off: [2][]const u8 = .{ "MLX_ENABLE_TF32", "0" };

const TestDomain = struct {
    name: []const u8,
    /// Dedicated test root file (`src/tests*.zig`) so Zig's AstGen import scan only visits this domain's files.
    root: []const u8,
    /// Optional single architecture name (`src/arch/registry.zig`) to scope this domain's `build_options.archs`
    /// when the caller did not pass `-Darchs=...`, avoiding compiling all 6 architectures for arch-owned domains.
    scoped_arch: ?[]const u8 = null,
    /// Optional umbrella `-Dtest-step` alias shared across split domain binaries (e.g. `test-cooler` covering both `test-cooler` and `test-cooler-requests`).
    alias_group: ?[]const u8 = null,
    folders: []const []const u8 = &.{},
    files: []const []const u8 = &.{},
    compile_gib: u64 = 6,
    run_gib: u64 = 4,
    cut: bool = false,
    /// True when any test in the domain may load `sushi.metallib` (false disables `SUSHI_METALLIB` and skips hashing it in `test_keys.py`).
    metallib: bool = true,
    /// True only when tests in this domain read `version.current` (`version_options`).
    needs_version: bool = false,
    /// True only when tests in this domain import `sushi_encoder` (`server` via `main.zig`, `hy4` via `hy4_vision_test.zig`).
    needs_encoder: bool = false,
    /// What every step of the domain runs under, where the step names none of its own.
    env: ?[2][]const u8 = null,
    /// Resource-lane throttle class inherited by steps that leave `.lane` unset.
    lane: Lane = .gpu,
    /// Approximate wall-time weight (seconds) for longest-pole-first scheduling when `.steps` is empty.
    weight: u16 = 10,
    /// The run steps that share the binary, each a process of its own; none means one, `test-<name>`, over every file.
    steps: []const RunStep = &.{},
};

/// One process of a domain's binary: the tests of `files` (none: every file of the domain; `rest`: every domain file
/// unclaimed by sibling steps), optionally split by `tests` / `exclude_tests`, under `env`. An `again` step runs tests
/// another step runs, on another backend: only an unfiltered run takes it.
const RunStep = struct {
    name: []const u8,
    files: []const []const u8 = &.{},
    rest: bool = false,
    tests: []const TestRef = &.{},
    exclude_tests: []const TestRef = &.{},
    group: ?[]const u8 = null,
    env: ?[2][]const u8 = null,
    again: bool = false,
    /// False for a step of a cut domain whose tests never load the Qwen cut (its runner then refuses it).
    holds_cut: ?bool = null,
    /// Override the domain's `run_gib` when not holding the Qwen cut.
    run_gib: ?u64 = null,
    /// Override the domain's resource lane when a single step has a different Metal profile.
    lane: ?Lane = null,
    /// Approximate wall-time weight (seconds) for longest-pole-first scheduling. Steps `>= long_pole_min_weight`
    /// start immediately at t=0 without waiting on `lint_step`.
    weight: u16 = 10,
};

/// Steps with `weight >= long_pole_min_weight` launch in Wave 1 at t=0 (before `lint_step` finishes), so their RSS
/// claim precedes fast/alone steps under `Maker.zig`'s shuffled graph and LIFO `memory_blocked_steps` stack.
/// Balanced across `<= 6` `.pso` and `<= 6` `.gpu` poles within the 72 GiB M5 Max tier so `--maxrss 80G` never starves either lane.
const long_pole_min_weight: u16 = 35;

/// The RSS a step that loads the Qwen cut declares: its measured peak is 10 GB. `--maxrss` (the box's RAM) runs as
/// many steps at once as their declared bounds fit, so a bound past the peak keeps steps waiting.
const cut_run_gib: u64 = 12;
/// An alone step outside a cut domain: one test, its measured peak 1 GB.
const alone_run_gib: u64 = 2;
/// `test-host` run RSS (ungated so `zig build test-host` never pulls in `lint_step`).
const host_run_gib: u64 = 1;
const gib: u64 = 1 << 30;

/// The model folders hold their own test files beside the root's; src/exl3 and src/encoder are modules of their own.
const test_dirs = [_][]const u8{ "src", "src/billing", "src/scheduler", "src/expert_stream", "src/model_load", "src/arch", "src/tensor", "src/tensor/plan", "src/tp", "src/qwen4", "src/mimo2", "src/glm5", "src/dsv41", "src/hy4flash", "src/step5" };

/// A test's model is its file's folder; the src root is shared.
const TestModel = enum { qwen4, mimo2, glm5, dsv41, hy4flash, step5, exl3, enc };

/// Zig keeps a test when its fully qualified name holds any filter, and filters OR, so a user's filter cannot narrow
/// a domain's: the scan names each test in full and keeps those the user's filters select.
fn selectedByUser(user: ?[]const []const u8, full: []const u8) bool {
    const filters = user orelse return true;
    for (filters) |f| if (std.mem.indexOf(u8, full, f) != null) return true;
    return false;
}

/// The longest piece of `full` between quotes and backslashes that no name of `others` holds. Filters reach `zig test`
/// in a response file whose parser reads a quote or backslash as syntax; null when every piece selects another test.
fn quoteFreeFilter(full: []const u8, all: []const []const u8, user: []const []const u8) ?[]const u8 {
    if (std.mem.indexOfAny(u8, full, "'\"\\") == null) return full;
    var best: ?[]const u8 = null;
    var pieces = std.mem.tokenizeAny(u8, full, "'\"\\");
    while (pieces.next()) |piece| {
        if (best) |b| if (b.len >= piece.len) continue;
        for (all) |other| {
            if (std.mem.indexOf(u8, other, piece) != null and !selectedByUser(user, other)) break;
        } else best = piece;
    }
    return best;
}

fn nameFilter(full: []const u8, all: []const []const u8, user: []const []const u8) []const u8 {
    return quoteFreeFilter(full, all, user) orelse
        std.debug.panic("rename the test \"{s}\": no quote-free part of it avoids the tests your filter skips", .{full});
}

/// One test as the runner names it: `<path>.test.<name>`, `<path>.<Struct>.test.<name>` in a struct opened at column 0,
/// or `<path>.test_<n>` for an anonymous block, `<path>` being the file's `src/`-relative path with `.` for `/`.
const TestName = struct {
    full: []const u8,
    /// An anonymous block survives every filter, so it is never one.
    anonymous: bool = false,
    /// A test nested where the scan cannot name it; its file's prefix still selects it.
    unnamed: bool = false,
};

const TestFile = struct {
    /// `src/`-relative, without `.zig`.
    path: []const u8,
    /// The prefix every test of the file carries: `<path with . for />.`.
    prefix: []const u8,
    names: []const TestName,
    in_scope: bool,
    host: bool,
    domain: usize = 0,
};

fn testFolder(path: []const u8) []const u8 {
    return if (std.mem.lastIndexOfScalar(u8, path, '/')) |i| path[0..i] else "";
}

/// The tests of one file, as `TestName`s; in an MLX file (`strict`), a test line the build cannot cut out fails, naming it.
fn scanTestNames(b: *std.Build, path: []const u8, prefix: []const u8, source: []const u8, strict: bool) []const TestName {
    var out: std.ArrayList(TestName) = .empty;
    var owner: []const u8 = "";
    var anonymous: usize = 0;
    var lines = std.mem.splitScalar(u8, source, '\n');
    while (lines.next()) |line| {
        if ((std.mem.startsWith(u8, line, "pub const ") or std.mem.startsWith(u8, line, "const ")) and std.mem.endsWith(u8, line, " = struct {"))
            owner = line[std.mem.indexOf(u8, line, "const ").? + "const ".len .. line.len - " = struct {".len];
        const trimmed = std.mem.trimStart(u8, line, " ");
        const indent = line.len - trimmed.len;
        if (std.mem.startsWith(u8, trimmed, "test {")) {
            out.append(b.allocator, .{ .full = b.fmt("{s}test_{d}", .{ prefix, anonymous }), .anonymous = true, .unnamed = indent != 0 }) catch @panic("OOM");
            if (indent == 0) anonymous += 1;
            continue;
        }
        if (!std.mem.startsWith(u8, trimmed, "test \"")) continue;
        // A nested name this scan cannot cut out would drop its test from every binary.
        const clean = std.mem.endsWith(u8, line, "\" {");
        if (strict and indent != 0 and (!clean or std.mem.indexOfScalar(u8, line, '\\') != null))
            std.debug.panic("src/{s}.zig: write `test \"name\" {{` on one line without escapes: {s}", .{ path, line });
        if (!clean) {
            out.append(b.allocator, .{ .full = b.fmt("{s}test.?", .{prefix}), .unnamed = true }) catch @panic("OOM");
            continue;
        }
        const name = trimmed["test \"".len .. trimmed.len - "\" {".len];
        if (indent == 0) {
            out.append(b.allocator, .{ .full = b.fmt("{s}test.{s}", .{ prefix, name }) }) catch @panic("OOM");
        } else {
            const named = indent == 4 and owner.len != 0;
            out.append(b.allocator, .{ .full = b.fmt("{s}{s}.test.{s}", .{ prefix, if (named) owner else "?", name }), .unnamed = !named }) catch @panic("OOM");
        }
    }
    return out.items;
}

/// Every file whose tests the MLX root reaches, the host tier's included (their names keep a domain's filters off
/// them), with its domain; a file no domain holds fails here.
fn scanTestFiles(b: *std.Build, model: ?TestModel) []TestFile {
    const io = b.graph.io;
    const host_paths = hostPaths(b);
    var files: std.ArrayList(TestFile) = .empty;
    for (test_dirs) |dir_path| {
        const folder = if (std.mem.eql(u8, dir_path, "src")) "" else dir_path["src/".len..];
        const in_scope = !archLeftOut(b, folder) and if (model) |m| folder.len == 0 or std.mem.eql(u8, folder, "billing") or std.mem.eql(u8, folder, "scheduler") or std.mem.eql(u8, folder, "expert_stream") or std.mem.eql(u8, folder, "model_load") or std.mem.eql(u8, folder, "arch") or std.mem.eql(u8, folder, "tensor") or std.mem.eql(u8, folder, "tensor/plan") or std.mem.eql(u8, folder, @tagName(m)) else true;
        // A dropped architecture has no folder.
        var src = buildRootHandle(b).openDir(io, dir_path, .{ .iterate = true }) catch |e| switch (e) {
            error.FileNotFound => continue,
            else => std.debug.panic("{s}: {t}", .{ dir_path, e }),
        };
        // The scan runs at configure time, whose cache would otherwise miss a new or edited test file.
        b.dependOnDirectoryContents(b.path(dir_path));
        defer src.close(io);
        var it = src.iterate();
        while (it.next(io) catch |e| std.debug.panic("{s}: {t}", .{ dir_path, e })) |entry| {
            if (entry.kind != .file or !std.mem.endsWith(u8, entry.name, ".zig")) continue;
            const stem = entry.name[0 .. entry.name.len - ".zig".len];
            if (std.mem.startsWith(u8, stem, "ubench_")) continue;
            // sushibar's own binary (`test-sushibar`) and `sushi_device` (`test-host-device`) run their own tests;
            // `tests_*.zig` root the host tier and per-domain binaries; `arch/slice_check.zig` roots `zig build arch-slice`.
            if (folder.len == 0 and (std.mem.eql(u8, stem, "sushibar_main") or std.mem.eql(u8, stem, "device") or std.mem.startsWith(u8, stem, "tests_"))) continue;
            if (std.mem.eql(u8, folder, "arch") and std.mem.eql(u8, stem, "slice_check")) continue;
            const path = if (folder.len == 0) b.dupe(stem) else b.fmt("{s}/{s}", .{ folder, stem });
            b.dependOnFileContents(b.path(b.fmt("{s}/{s}", .{ dir_path, entry.name })));
            const source = src.readFileAlloc(io, entry.name, b.allocator, .limited(16 << 20)) catch |e| std.debug.panic("{s}: {t}", .{ entry.name, e });
            const prefix = b.fmt("{s}.", .{std.mem.replaceOwned(u8, b.allocator, path, "/", ".") catch @panic("OOM")});
            const host = isHostFile(host_paths, dir_path, stem);
            if (!host) {
                if (domainOf(path)) |di| {
                    if (test_domains[di].scoped_arch) |arch| {
                        if (foreignNeedArch(source, arch)) |other| {
                            std.debug.panic("src/{s}.zig calls needArchs(\"{s}\") inside single-arch domain test-{s} (scoped to {s}): move cross-arch checks to a host or shared test", .{ path, other, test_domains[di].name, arch });
                        }
                    }
                }
            }
            const names = scanTestNames(b, path, prefix, source, !host);
            if (names.len == 0) continue;
            files.append(b.allocator, .{ .path = path, .prefix = prefix, .names = names, .in_scope = in_scope, .host = host }) catch @panic("OOM");
        }
    }
    // Host files outside the scanned folders (src/template/, src/text/) are reached by the MLX root too.
    for (host_paths) |path| {
        const folder = testFolder(path);
        const scanned = for (test_dirs) |d| {
            if (std.mem.eql(u8, d, if (folder.len == 0) "src" else b.fmt("src/{s}", .{folder}))) break true;
        } else false;
        if (scanned) continue;
        const source = buildRootHandle(b).readFileAlloc(io, b.fmt("src/{s}.zig", .{path}), b.allocator, .limited(16 << 20)) catch |e| switch (e) {
            error.FileNotFound => continue,
            else => std.debug.panic("src/{s}.zig: {t}", .{ path, e }),
        };
        const prefix = b.fmt("{s}.", .{std.mem.replaceOwned(u8, b.allocator, path, "/", ".") catch @panic("OOM")});
        files.append(b.allocator, .{ .path = path, .prefix = prefix, .names = scanTestNames(b, path, prefix, source, false), .in_scope = false, .host = true }) catch @panic("OOM");
    }
    // Directory order varies; the filters key the compile step's cache.
    std.mem.sortUnstable(TestFile, files.items, {}, struct {
        fn lt(_: void, x: TestFile, y: TestFile) bool {
            return std.mem.lessThan(u8, x.path, y.path);
        }
    }.lt);
    for (files.items) |*f| {
        if (f.host) continue;
        f.domain = domainOf(f.path) orelse
            std.debug.panic("src/{s}.zig holds tests that no test_domains entry holds: list it in build.zig", .{f.path});
    }
    for (test_domains) |d| for (d.files) |listed| {
        const found = for (files.items) |f| {
            if (!f.host and std.mem.eql(u8, f.path, listed)) break true;
        } else false;
        if (found) continue;
        // A dropped architecture's folder is gone with its files.
        const folder = testFolder(listed);
        if (folder.len != 0) {
            var dir = buildRootHandle(b).openDir(io, b.fmt("src/{s}", .{folder}), .{}) catch continue;
            dir.close(io);
        }
        std.debug.panic("test_domains lists {s} under test-{s}, which is no MLX test file", .{ listed, d.name });
    };
    return files.items;
}

/// Returns the first arch named inside a `needArchs(...)` call in `source` that differs from `scoped_arch`
/// (ignoring `//` line comments and handling multi-line calls), or null when every call stays within `scoped_arch`.
fn foreignNeedArch(source: []const u8, scoped_arch: []const u8) ?[]const u8 {
    var i: usize = 0;
    while (i < source.len) {
        if (i + 1 < source.len and source[i] == '/' and source[i + 1] == '/') {
            i = std.mem.indexOfScalarPos(u8, source, i, '\n') orelse source.len;
            continue;
        }
        if (std.mem.startsWith(u8, source[i..], "needArchs(")) {
            i += "needArchs(".len;
            while (i < source.len and source[i] != ')') {
                if (i + 1 < source.len and source[i] == '/' and source[i + 1] == '/') {
                    i = std.mem.indexOfScalarPos(u8, source, i, '\n') orelse source.len;
                    continue;
                }
                if (source[i] == '"') {
                    const start = i + 1;
                    i += 1;
                    while (i < source.len and source[i] != '"') : (i += 1) {}
                    if (i < source.len) {
                        const name = source[start..i];
                        if (name.len > 0 and !std.mem.eql(u8, name, scoped_arch)) return name;
                        i += 1;
                    }
                } else {
                    i += 1;
                }
            }
            if (i < source.len) i += 1;
            continue;
        }
        i += 1;
    }
    return null;
}

/// The domain that lists `path`, else the one whose folder holds it; two that list it fail.
fn domainOf(path: []const u8) ?usize {
    var listed: ?usize = null;
    for (test_domains, 0..) |d, i| for (d.files) |f| if (std.mem.eql(u8, f, path)) {
        if (listed) |first| std.debug.panic("test_domains lists {s} under test-{s} and test-{s}", .{ path, test_domains[first].name, d.name });
        listed = i;
    };
    if (listed) |i| return i;
    const folder = testFolder(path);
    if (folder.len == 0) return null;
    for (test_domains, 0..) |d, i| for (d.folders) |f| if (std.mem.eql(u8, f, folder)) return i;
    return null;
}

/// A domain's binary and the run steps that share it.
const DomainBuild = struct {
    compile: *std.Build.Step.Compile,
    domain: TestDomain,
    steps: []const PlannedStep,
};

const PlannedStep = struct {
    name: []const u8,
    /// `SUSHI_TEST_SELECT`: the prefix of each file the step runs.
    select: []const u8,
    env: ?[2][]const u8,
    /// Null: the domain's.
    holds_cut: ?bool = null,
    run_gib: ?u64 = null,
    group: ?[]const u8 = null,
    domain_group: ?[]const u8 = null,
    alias_group: ?[]const u8 = null,
    lane: Lane = .gpu,
    weight: u16 = 10,
};

const MlxTestEnv = struct {
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    strip: bool,
    macos_sdk: ?[]const u8,
    macos_sdk_frameworks: ?[]const u8,
    opts_cfg: BuildOptionsConfig,
    build_options_mod: *std.Build.Module,
    version_options_mod: *std.Build.Module,
    stb_mod: *std.Build.Module,
    webp_mod: *std.Build.Module,
    device_mod: *std.Build.Module,
};

const MlxTestBundle = struct {
    root: *std.Build.Module,
    exl3: *std.Build.Module,
    encoder: ?*std.Build.Module,
};

/// Creates a per-domain test module graph rooted at `root_path` (`src/tests*.zig`) so Zig's AstGen
/// import scanner only traverses that domain's files. Only domains with `needs_version` receive
/// `version_options` (keeping other binaries cache-warm on `.version` bumps), only domains with
/// `needs_encoder` attach `sushi_encoder`, and arch-owned domains receive a single-arch `build_options`
/// when `scoped_arch` is non-null.
fn makeMlxTestModule(
    env: MlxTestEnv,
    root_path: []const u8,
    needs_version: bool,
    needs_encoder: bool,
    scoped_arch: ?[]const u8,
) MlxTestBundle {
    const b = env.b;
    const domain_opts_mod = if (scoped_arch) |arch| blk: {
        const single = b.allocator.dupe([]const u8, &.{arch}) catch @panic("OOM");
        const m_opts = addBuildOptions(b, env.opts_cfg, single, false, true).createModule();
        m_opts.strip = env.strip;
        break :blk m_opts;
    } else env.build_options_mod;
    const m = b.createModule(.{
        .root_source_file = b.path(root_path),
        .target = env.target,
        .optimize = env.optimize,
        .strip = env.strip,
        .link_libcpp = true,
        .imports = &.{
            .{ .name = "build_options", .module = domain_opts_mod },
            .{ .name = "stb", .module = env.stb_mod },
            .{ .name = "webp", .module = env.webp_mod },
            .{ .name = "sushi_device", .module = env.device_mod },
        },
    });
    if (needs_version) m.addImport("version_options", env.version_options_mod);
    m.addCSourceFile(.{ .file = b.path("lib/stb_image_impl.c"), .flags = &.{"-O2"} });
    m.addCSourceFile(.{ .file = b.path("lib/dflash_cache_space.c"), .flags = &.{"-O2"} });
    m.addCSourceFile(.{ .file = b.path("lib/volume_space.m"), .flags = &.{ "-O2", "-fobjc-arc" } });
    addVideoFrames(b, m);
    linkImageIO(m, env.target);
    m.addIncludePath(b.path("lib"));
    m.linkSystemLibrary("c++", .{});
    addMlxLib(b, m);
    const exl3 = addExl3Module(b, m, env.device_mod, env.target, env.optimize, env.strip);
    const encoder: ?*std.Build.Module = if (needs_encoder) blk: {
        const enc = addEncoderModule(b, m, exl3, env.device_mod, env.target, env.optimize, env.strip);
        m.addImport("sushi_encoder", enc);
        break :blk enc;
    } else null;
    m.addIncludePath(.{ .cwd_relative = "/opt/homebrew/include" });
    m.addLibraryPath(.{ .cwd_relative = "/opt/homebrew/lib" });
    m.linkSystemLibrary("webp", .{});
    linkApple(m, env.macos_sdk_frameworks);
    addTpShim(b, m, env.target, env.optimize, env.strip, env.macos_sdk);
    return .{ .root = m, .exl3 = exl3, .encoder = encoder };
}

fn addTestDomains(b: *std.Build, test_env: MlxTestEnv, model: ?TestModel, user: ?[]const []const u8) []const DomainBuild {
    const files = scanTestFiles(b, model);
    var all_names: std.ArrayList([]const u8) = .empty;
    for (files) |f| for (f.names) |n| all_names.append(b.allocator, n.full) catch @panic("OOM");

    var planned: std.ArrayList(struct { domain: usize, step: PlannedStep, again: bool }) = .empty;
    for (test_domains, 0..) |d, di| {
        const steps: []const RunStep = if (d.steps.len > 0) d.steps else &.{.{ .name = b.fmt("test-{s}", .{d.name}), .lane = d.lane, .weight = d.weight }};
        const domain_group: ?[]const u8 = if (d.steps.len > 0) b.fmt("test-{s}", .{d.name}) else null;
        var rest_count: usize = 0;
        for (steps) |s| {
            if (s.rest) rest_count += 1;
            if (s.again and user != null) continue;
            var select: std.ArrayList(u8) = .empty;
            if (s.tests.len > 0) {
                for (s.tests) |t| {
                    const folder = testFolder(t.file);
                    if (folder.len > 0 and std.meta.isError(buildRootHandle(b).access(b.graph.io, b.fmt("src/{s}", .{folder}), .{}))) continue;
                    const f = for (files) |f| {
                        if (!f.host and std.mem.eql(u8, f.path, t.file)) break f;
                    } else std.debug.panic("step {s} names src/{s}.zig, which holds no MLX test", .{ s.name, t.file });
                    if (f.domain != di or !f.in_scope) continue;
                    const full = b.fmt("{s}test.{s}", .{ f.prefix, t.name });
                    var held: usize = 0;
                    for (f.names) |n| held += @intFromBool(std.mem.startsWith(u8, n.full, full));
                    if (held != 1) std.debug.panic("step {s}'s test ref would run {d} tests, not one: {s}", .{ s.name, held, full });
                    select.print(b.allocator, "{s}\n", .{full}) catch @panic("OOM");
                }
            } else {
                for (files) |f| {
                    if (f.host or f.domain != di or !f.in_scope or !stepHolds(steps, s, f.path)) continue;
                    select.print(b.allocator, "{s}\n", .{f.prefix}) catch @panic("OOM");
                    for (alone_tests) |t| if (std.mem.eql(u8, t.file, f.path))
                        select.print(b.allocator, "!{s}test.{s}\n", .{ f.prefix, t.name }) catch @panic("OOM");
                    for (s.exclude_tests) |t| if (std.mem.eql(u8, t.file, f.path)) {
                        const full = b.fmt("{s}test.{s}", .{ f.prefix, t.name });
                        var held: usize = 0;
                        for (f.names) |n| held += @intFromBool(std.mem.startsWith(u8, n.full, full));
                        if (held != 1) std.debug.panic("step {s}'s exclude_tests ref would drop {d} tests, not one: {s}", .{ s.name, held, full });
                        select.print(b.allocator, "!{s}\n", .{full}) catch @panic("OOM");
                    };
                }
            }
            // A step is made when it runs a test the user's filters select (any named test without filters).
            var runs_one = false;
            for (files) |f| {
                if (f.host or f.domain != di or !f.in_scope or !stepHolds(steps, s, f.path)) continue;
                for (f.names) |n| runs_one = runs_one or (!n.anonymous and selectedByUser(user, n.full) and selects(select.items, n.full));
            }
            if (runs_one) planned.append(b.allocator, .{
                .domain = di,
                .step = .{
                    .name = s.name,
                    .select = select.items,
                    .env = s.env orelse d.env,
                    .holds_cut = s.holds_cut,
                    .run_gib = s.run_gib,
                    .group = s.group,
                    .domain_group = domain_group,
                    .alias_group = d.alias_group,
                    .lane = s.lane orelse d.lane,
                    .weight = s.weight,
                },
                .again = s.again,
            }) catch @panic("OOM");
        }
        if (rest_count > 1) std.debug.panic("test-{s} has {d} .rest steps, at most one is allowed", .{ d.name, rest_count });
        for (alone_tests) |t| {
            const folder = testFolder(t.file);
            if (folder.len > 0 and std.meta.isError(buildRootHandle(b).access(b.graph.io, b.fmt("src/{s}", .{folder}), .{}))) continue;
            const f = for (files) |f| {
                if (!f.host and std.mem.eql(u8, f.path, t.file)) break f;
            } else std.debug.panic("alone_tests names src/{s}.zig, which holds no MLX test", .{t.file});
            if (f.domain != di or !f.in_scope) continue;
            const full = b.fmt("{s}test.{s}", .{ f.prefix, t.name });
            var held: usize = 0;
            for (f.names) |n| held += @intFromBool(std.mem.startsWith(u8, n.full, full));
            if (held != 1) std.debug.panic("alone_tests' step {s} would run {d} tests, not one: {s}", .{ t.step, held, full });
            if (!selectedByUser(user, full)) continue;
            planned.append(b.allocator, .{
                .domain = di,
                .step = .{
                    .name = t.step,
                    .select = b.fmt("{s}\n", .{full}),
                    .env = t.env orelse d.env,
                    .holds_cut = t.holds_cut,
                    .run_gib = t.run_gib orelse if (t.holds_cut orelse d.cut) null else alone_run_gib,
                    .lane = t.lane,
                    .weight = t.weight orelse if (t.holds_cut orelse d.cut) 12 else 1,
                },
                .again = false,
            }) catch @panic("OOM");
        }
        for (d.steps) |s| {
            for (s.files) |sf| if (domainOf(sf) != di)
                std.debug.panic("test-{s}'s step {s} names {s}, a file of another domain", .{ d.name, s.name, sf });
            for (s.tests) |t| if (domainOf(t.file) != di)
                std.debug.panic("test-{s}'s step {s} names test in {s}, a file of another domain", .{ d.name, s.name, t.file });
            for (s.exclude_tests) |t| if (domainOf(t.file) != di)
                std.debug.panic("test-{s}'s step {s} excludes test in {s}, a file of another domain", .{ d.name, s.name, t.file });
        }
    }
    // Every test the steps can see runs in exactly one of them (a second backend's run aside).
    for (files) |f| {
        if (f.host or !f.in_scope) continue;
        for (f.names) |n| {
            if (user != null and (n.anonymous or !selectedByUser(user, n.full))) continue;
            var runs: usize = 0;
            for (planned.items) |p| {
                if (!p.again and selects(p.step.select, n.full)) runs += 1;
            }
            if (runs != 1) std.debug.panic("the test '{s}' runs in {d} test steps, not one: check test_domains", .{ n.full, runs });
        }
    }

    var out: std.ArrayList(DomainBuild) = .empty;
    for (test_domains, 0..) |d, di| {
        var steps: std.ArrayList(PlannedStep) = .empty;
        for (planned.items) |p| if (p.domain == di) steps.append(b.allocator, p.step) catch @panic("OOM");
        if (steps.items.len == 0) continue;
        // A file's prefix filter is kept when it selects only the domain's tests; else its tests are named one by one.
        var others: std.ArrayList([]const u8) = .empty;
        for (files) |f| if (f.host or f.domain != di or !f.in_scope) for (f.names) |n| others.append(b.allocator, n.full) catch @panic("OOM");
        var filters: std.ArrayList([]const u8) = .empty;
        for (files) |f| {
            if (f.host or f.domain != di or !f.in_scope) continue;
            if (user == null) {
                const exclusive = for (others.items) |o| {
                    if (std.mem.indexOf(u8, o, f.prefix) != null) break false;
                } else true;
                if (exclusive) {
                    filters.append(b.allocator, f.prefix) catch @panic("OOM");
                    continue;
                }
            }
            for (f.names) |n| {
                if (n.anonymous or !selectedByUser(user, n.full)) continue;
                if (n.unnamed) std.debug.panic("src/{s}.zig: cannot name the nested test {s}; nest it in a struct opened at column 0", .{ f.path, n.full });
                filters.append(b.allocator, if (user) |u| nameFilter(n.full, all_names.items, u) else domainFilter(n.full, others.items)) catch @panic("OOM");
            }
        }
        // Guard against silent drops if a file is moved in `test_domains` without updating its root file.
        b.dependOnFileContents(b.path(d.root));
        const root_source = buildRootHandle(b).readFileAlloc(b.graph.io, d.root, b.allocator, .limited(1 << 20)) catch |e|
            std.debug.panic("{s}: {t}", .{ d.root, e });
        for (files) |f| {
            if (f.host or f.domain != di or !f.in_scope or std.mem.eql(u8, f.path, "tests")) continue;
            const direct = b.fmt("@import(\"{s}.zig\")", .{f.path});
            if (std.mem.indexOf(u8, root_source, direct) != null) continue;
            const folder = testFolder(f.path);
            if (folder.len > 0) {
                const via_arch = b.fmt("@import(\"{s}/arch_tests.zig\")", .{folder});
                if (std.mem.indexOf(u8, root_source, via_arch) != null) continue;
            }
            std.debug.panic("{s} does not import src/{s}.zig (assigned to test-{s} in build.zig)", .{ d.root, f.path, d.name });
        }
        const domain_root = makeMlxTestModule(
            test_env,
            d.root,
            d.needs_version,
            d.needs_encoder,
            domainScopedArch(built_archs, d.scoped_arch),
        ).root;
        const compile = b.addTest(.{ .name = b.fmt("test-{s}", .{d.name}), .root_module = domain_root, .filters = filters.items, .test_runner = testRunner(b), .max_rss = d.compile_gib * gib });
        out.append(b.allocator, .{ .compile = compile, .domain = d, .steps = steps.items }) catch @panic("OOM");
    }
    return out.items;
}

fn stepHolds(domain_steps: []const RunStep, step: RunStep, path: []const u8) bool {
    if (step.rest) {
        for (domain_steps) |other| {
            if (other.rest or other.again) continue;
            for (other.files) |f| if (std.mem.eql(u8, f, path)) return false;
        }
        return true;
    }
    if (step.files.len == 0) return true;
    for (step.files) |f| if (std.mem.eql(u8, f, path)) return true;
    return false;
}

/// The runner's reading of `SUSHI_TEST_SELECT` (scripts/test_runner.zig `isSelected`).
fn selects(select: []const u8, name: []const u8) bool {
    var kept = false;
    var it = std.mem.splitScalar(u8, select, '\n');
    while (it.next()) |line| {
        if (line.len == 0) continue;
        if (line[0] == '!') {
            if (std.mem.startsWith(u8, name, line[1..])) return false;
        } else if (std.mem.startsWith(u8, name, line)) kept = true;
    }
    return kept;
}

/// A filter for one test that selects no name of `others`: its full name, or its longest quote-free piece.
fn domainFilter(full: []const u8, others: []const []const u8) []const u8 {
    var best: ?[]const u8 = null;
    var pieces = std.mem.tokenizeAny(u8, full, "'\"\\");
    while (pieces.next()) |piece| {
        if (best) |b| if (b.len >= piece.len) continue;
        for (others) |other| {
            if (std.mem.indexOf(u8, other, piece) != null) break;
        } else best = piece;
    }
    return best orelse std.debug.panic("rename the test \"{s}\": every quote-free part of it is in a test of another domain", .{full});
}

const HostBucket = struct {
    name: []const u8,
    root: []const u8,
    /// True on the bucket that imports each arch's `host_tests` and reaches `<arch>_bill.zig`.
    has_arch_bills: bool = false,
    /// True only when tests in this bucket read `version_options` (`src/update.zig`).
    needs_version: bool = false,
    /// True when tests in this bucket reach `sushi_exl3`, `stb`, `webp`, or `ibv_shim` types (still zero MLX linked).
    needs_engine_deps: bool = true,
    compile_gib: u64 = 3,
};

/// Parallel MLX-free host-tier binaries under the umbrella `-Dtest-step=test-host` group.
const host_buckets = [_]HostBucket{
    .{ .name = "test-host-text", .root = "src/tests_host_text.zig", .needs_engine_deps = false, .compile_gib = 3 },
    .{ .name = "test-host-bills", .root = "src/tests_host_bills.zig", .has_arch_bills = true, .compile_gib = 4 },
    .{ .name = "test-host-core", .root = "src/tests_host_core.zig", .needs_version = true, .compile_gib = 4 },
};

/// The `src/`-relative paths without `.zig` listed inside `test { ... }` of one host bucket root,
/// plus each arch folder's `host_tests` when `bucket.has_arch_bills` is true.
fn hostBucketPaths(b: *std.Build, bucket: HostBucket) []const []const u8 {
    b.dependOnFileContents(b.path(bucket.root));
    const source = buildRootHandle(b).readFileAlloc(b.graph.io, bucket.root, b.allocator, .limited(1 << 20)) catch |e|
        std.debug.panic("{s}: {t}", .{ bucket.root, e });
    var paths: std.ArrayList([]const u8) = .empty;
    var in_test = false;
    var lines = std.mem.splitScalar(u8, source, '\n');
    while (lines.next()) |line| {
        if (!in_test) {
            if (std.mem.eql(u8, std.mem.trim(u8, line, " \t\r"), "test {")) in_test = true;
            continue;
        }
        if (std.mem.eql(u8, std.mem.trim(u8, line, " \t\r"), "}")) break;
        const head = "    _ = @import(\"";
        const tail = ".zig\");";
        if (!std.mem.startsWith(u8, line, head) or !std.mem.endsWith(u8, line, tail)) continue;
        paths.append(b.allocator, line[head.len .. line.len - tail.len]) catch @panic("OOM");
    }
    if (bucket.has_arch_bills) {
        // A folder left out of -Darchs is listed too: its host files stay out of the MLX buckets whichever arch is built.
        for (srcFolders(b)) |folder| {
            const arch_zig = b.fmt("src/{s}/arch_tests.zig", .{folder});
            const arch_source = buildRootHandle(b).readFileAlloc(b.graph.io, arch_zig, b.allocator, .limited(1 << 20)) catch |e| switch (e) {
                error.FileNotFound, error.NotDir => continue,
                else => std.debug.panic("{s}: {t}", .{ arch_zig, e }),
            };
            b.dependOnFileContents(b.path(arch_zig));
            appendArchList(b.allocator, &paths, folder, arch_source, "host_tests") catch |e|
                std.debug.panic("{s}: `pub const host_tests = .{{` takes one `@import(\"<file>.zig\"),` a line: {t}", .{ arch_zig, e });
        }
    }
    return paths.items;
}

/// Every host-tier file across all `host_buckets`, as `src/`-relative paths without `.zig`.
/// Panics if any file is listed in more than one host bucket.
fn hostPaths(b: *std.Build) []const []const u8 {
    var paths: std.ArrayList([]const u8) = .empty;
    for (host_buckets) |bucket| {
        for (hostBucketPaths(b, bucket)) |path| {
            for (paths.items) |seen| {
                if (std.mem.eql(u8, seen, path))
                    std.debug.panic("host test file src/{s}.zig is listed in multiple host_buckets roots (including {s})", .{ path, bucket.root });
            }
            paths.append(b.allocator, path) catch @panic("OOM");
        }
    }
    return paths.items;
}

/// Appends `<folder>/<file>` for each `@import("<file>.zig"),` line of `pub const <decl> = .{ ... };` in an arch_tests.zig. The
/// files sit in the arch's folder; a comment or blank line is skipped, any other line is an error.
fn appendArchList(gpa: std.mem.Allocator, out: *std.ArrayList([]const u8), folder: []const u8, source: []const u8, decl: []const u8) !void {
    const open = try std.fmt.allocPrint(gpa, "pub const {s} = .{{", .{decl});
    var inside = false;
    var lines = std.mem.splitScalar(u8, source, '\n');
    while (lines.next()) |raw| {
        const line = std.mem.trim(u8, raw, " \t\r");
        if (!inside) {
            inside = std.mem.eql(u8, line, open);
            continue;
        }
        if (std.mem.eql(u8, line, "};")) return;
        if (line.len == 0 or std.mem.startsWith(u8, line, "//")) continue;
        const head = "@import(\"";
        const tail = ".zig\"),";
        if (!std.mem.startsWith(u8, line, head) or !std.mem.endsWith(u8, line, tail)) return error.UnreadableTestList;
        const file = line[head.len .. line.len - tail.len];
        if (std.mem.indexOfScalar(u8, file, '/') != null) return error.UnreadableTestList;
        try out.append(gpa, try std.fmt.allocPrint(gpa, "{s}/{s}", .{ folder, file }));
    }
    if (inside) return error.UnreadableTestList;
}

fn hostStems(b: *std.Build) []const []const u8 {
    var stems: std.ArrayList([]const u8) = .empty;
    for (hostPaths(b)) |path| stems.append(b.allocator, path[if (std.mem.lastIndexOfScalar(u8, path, '/')) |i| i + 1 else 0..]) catch @panic("OOM");
    return stems.items;
}

/// An arch's `<arch>_bill.zig` is MLX-free and runs in the host tier; the bills test reaches each enabled arch's through the registry.
const arch_bill_suffix = "_bill";

/// One host bucket's tests by name. Zig keeps a test by its name (substring match) and collects the tests of every
/// file the root reaches: bills.zig reaches the transformer and the model, whose own tests need MLX and must not join
/// this binary; a file prefix like `chat.test.` that is a substring of another bucket's test (e.g. `arch.chat.test.`,
/// `dsv41.dsv41_chat.test.`) falls back to per-test `domainFilter` so every named host test runs in exactly one bucket.
fn hostBucketFilters(b: *std.Build, bucket: HostBucket, all_host_names: []const []const u8) []const []const u8 {
    const io = b.graph.io;
    var bucket_names: std.ArrayList([]const u8) = .empty;
    appendHostBucketTestNames(b, bucket, &bucket_names);
    var others: std.ArrayList([]const u8) = .empty;
    for (all_host_names) |name| {
        const mine = for (bucket_names.items) |bn| {
            if (std.mem.eql(u8, bn, name)) break true;
        } else false;
        if (!mine) others.append(b.allocator, name) catch @panic("OOM");
    }
    var out: std.ArrayList([]const u8) = .empty;
    for (hostBucketPaths(b, bucket)) |path| {
        const prefix = std.mem.replaceOwned(u8, b.allocator, path, "/", ".") catch @panic("OOM");
        // A dropped arch's file is missing: the import then fails the compile, naming it, instead of the configure.
        const file = buildRootHandle(b).readFileAlloc(io, b.fmt("src/{s}.zig", .{path}), b.allocator, .limited(16 << 20)) catch |e| switch (e) {
            error.FileNotFound => continue,
            else => std.debug.panic("src/{s}.zig: {t}", .{ path, e }),
        };
        b.dependOnFileContents(b.path(b.fmt("src/{s}.zig", .{path})));
        const file_prefix = b.fmt("{s}.test.", .{prefix});
        const exclusive = for (others.items) |o| {
            if (std.mem.indexOf(u8, o, file_prefix) != null) break false;
        } else true;
        if (exclusive) {
            out.append(b.allocator, file_prefix) catch @panic("OOM");
            var owner: []const u8 = "";
            var rows = std.mem.splitScalar(u8, file, '\n');
            while (rows.next()) |row| {
                if ((std.mem.startsWith(u8, row, "pub const ") or std.mem.startsWith(u8, row, "const ")) and std.mem.endsWith(u8, row, " = struct {"))
                    owner = row[std.mem.indexOf(u8, row, "const ").? + "const ".len .. row.len - " = struct {".len];
                if (std.mem.startsWith(u8, row, "    test \"") and owner.len != 0)
                    out.append(b.allocator, b.fmt("{s}.{s}.test.", .{ prefix, owner })) catch @panic("OOM");
            }
        } else {
            var file_names: std.ArrayList([]const u8) = .empty;
            appendTestNames(b, &file_names, prefix, file);
            for (file_names.items) |full| {
                out.append(b.allocator, domainFilter(full, others.items)) catch @panic("OOM");
            }
        }
    }
    if (bucket.has_arch_bills) out.append(b.allocator, arch_bill_suffix ++ ".test.") catch @panic("OOM");
    return out.items;
}

/// Appends the full name of each test in `source`, a file whose stem is `stem`: `<stem>.test.<name>`, or
/// `<stem>.<Struct>.test.<name>` inside a struct opened at column 0 (the same reading the buckets' scan makes).
fn appendTestNames(b: *std.Build, out: *std.ArrayList([]const u8), stem: []const u8, source: []const u8) void {
    var owner: []const u8 = "";
    var rows = std.mem.splitScalar(u8, source, '\n');
    while (rows.next()) |row| {
        if ((std.mem.startsWith(u8, row, "pub const ") or std.mem.startsWith(u8, row, "const ")) and std.mem.endsWith(u8, row, " = struct {"))
            owner = row[std.mem.indexOf(u8, row, "const ").? + "const ".len .. row.len - " = struct {".len];
        if (!std.mem.endsWith(u8, row, "\" {")) continue;
        if (std.mem.startsWith(u8, row, "test \""))
            out.append(b.allocator, b.fmt("{s}.test.{s}", .{ stem, row["test \"".len .. row.len - "\" {".len] })) catch @panic("OOM")
        else if (std.mem.startsWith(u8, row, "    test \"") and owner.len != 0)
            out.append(b.allocator, b.fmt("{s}.{s}.test.{s}", .{ stem, owner, row["    test \"".len .. row.len - "\" {".len] })) catch @panic("OOM");
    }
}

fn appendHostBucketTestNames(b: *std.Build, bucket: HostBucket, names: *std.ArrayList([]const u8)) void {
    const io = b.graph.io;
    for (hostBucketPaths(b, bucket)) |path| {
        const prefix = std.mem.replaceOwned(u8, b.allocator, path, "/", ".") catch @panic("OOM");
        const file = buildRootHandle(b).readFileAlloc(io, b.fmt("src/{s}.zig", .{path}), b.allocator, .limited(16 << 20)) catch |e| switch (e) {
            error.FileNotFound => continue,
            else => std.debug.panic("src/{s}.zig: {t}", .{ path, e }),
        };
        b.dependOnFileContents(b.path(b.fmt("src/{s}.zig", .{path})));
        appendTestNames(b, names, prefix, file);
    }
    if (bucket.has_arch_bills) {
        for (test_dirs) |dir_path| {
            var dir = buildRootHandle(b).openDir(io, dir_path, .{ .iterate = true }) catch |e| switch (e) {
                error.FileNotFound => continue,
                else => std.debug.panic("{s}: {t}", .{ dir_path, e }),
            };
            defer dir.close(io);
            var it = dir.iterate();
            while (it.next(io) catch |e| std.debug.panic("{s}: {t}", .{ dir_path, e })) |entry| {
                if (entry.kind != .file or !std.mem.endsWith(u8, entry.name, arch_bill_suffix ++ ".zig")) continue;
                const file = dir.readFileAlloc(io, entry.name, b.allocator, .limited(16 << 20)) catch |e| std.debug.panic("{s}: {t}", .{ entry.name, e });
                b.dependOnFileContents(b.path(b.fmt("{s}/{s}", .{ dir_path, entry.name })));
                appendTestNames(b, names, entry.name[0 .. entry.name.len - ".zig".len], file);
            }
        }
    }
}

fn allHostTestNames(b: *std.Build) []const []const u8 {
    var names: std.ArrayList([]const u8) = .empty;
    for (host_buckets) |bucket| appendHostBucketTestNames(b, bucket, &names);
    return names.items;
}

/// One host bucket's tests that a user's `-Dtest-filter` selects, each by its own name (`selectedByUser`).
fn hostBucketUserFilters(b: *std.Build, bucket: HostBucket, user: []const []const u8, all_names: []const []const u8) []const []const u8 {
    var names: std.ArrayList([]const u8) = .empty;
    appendHostBucketTestNames(b, bucket, &names);
    var out: std.ArrayList([]const u8) = .empty;
    for (names.items) |full| if (selectedByUser(user, full)) out.append(b.allocator, nameFilter(full, all_names, user)) catch @panic("OOM");
    return out.items;
}

/// Whether `<dir_path>/<stem>.zig` is a host-tier file, matched by its path under src/, never by its stem alone.
fn isHostFile(host_paths: []const []const u8, dir_path: []const u8, stem: []const u8) bool {
    if (std.mem.endsWith(u8, stem, arch_bill_suffix)) return true;
    const folder = if (std.mem.eql(u8, dir_path, "src")) "" else dir_path["src/".len..];
    for (host_paths) |h| {
        const sep = std.mem.lastIndexOfScalar(u8, h, '/');
        const h_folder = if (sep) |i| h[0..i] else "";
        const h_stem = if (sep) |i| h[i + 1 ..] else h;
        if (std.mem.eql(u8, h_folder, folder) and std.mem.eql(u8, h_stem, stem)) return true;
    }
    return false;
}

/// Heavy int8/row32 NAX parity sweeps split out of `expert_exl3_kernels_test.zig` into `test-exl3-experts-kernels-nax`
/// (sibling `test-exl3-experts-kernels` excludes this exact slice so every test runs once).
const exl3_experts_kernels_nax_tests = [_]TestRef{
    .{ .file = "expert_exl3_kernels_test", .name = "exl3 int8 nax parity matches f16 nax across codebooks, rates, shapes, and tile orders" },
    .{ .file = "expert_exl3_kernels_test", .name = "exl3 row32 i8 & bf16: parity across tail M=1..32, nsplit, codebooks, rates, dtypes, and Cooler metallib" },
    .{ .file = "expert_exl3_kernels_test", .name = "exl3 row32 i8 & bf16: groups > 1 (4 and 8) batched dense parity across tail M=17, 24, 32" },
};

/// The exl3 tests run as one binary per area, `test-exl3-<area>`: the tests of the src/exl3 files listed for it, with
/// its compile's and its run's RSS bounds in GiB (as `test_domains`). Every file that holds a test is listed once, and
/// every listed file holds one.
const exl3_test_bins = [_]Exl3Bin{
    .{
        .area = "experts",
        .compile_gib = 4,
        .run_gib = 6,
        .lane = .pso,
        .files = &.{ "expert_exl3_kernels_test", "expert_exl3", "rate_groups_test", "project_rows", "coop_rows2", "prefill_grid", "sorted_windows", "geometry_5120x2304_test" },
        .steps = &.{
            .{ .name = "test-exl3-experts-groups", .group = "test-exl3-experts-groups", .rest = true, .run_gib = 3, .weight = 20 },
            .{ .name = "test-exl3-experts-groups-rows", .group = "test-exl3-experts-groups", .files = &.{ "rate_groups_test", "project_rows" }, .run_gib = 6, .weight = 48 },
            .{ .name = "test-exl3-experts-kernels", .group = "test-exl3-experts-kernels", .files = &.{"expert_exl3_kernels_test"}, .exclude_tests = &exl3_experts_kernels_nax_tests, .run_gib = 4, .weight = 42 },
            .{ .name = "test-exl3-experts-kernels-nax", .group = "test-exl3-experts-kernels", .files = &.{"expert_exl3_kernels_test"}, .tests = &exl3_experts_kernels_nax_tests, .run_gib = 3, .weight = 24 },
        },
    },
    .{ .area = "trunk", .compile_gib = 2, .run_gib = 4, .cut = true, .weight = 26, .files = &.{ "linear", "trunk", "trunk_gemm" } },
    // Compiles 57 Metal kernels via `mlx_fast_metal_kernel` (cold shard up to ~24s).
    .{ .area = "format", .compile_gib = 2, .run_gib = 2, .metallib = false, .lane = .pso, .weight = 20, .files = &.{ "root", "policy", "kernel_source", "codebook_tables", "side_cache", "layout", "pack", "stq_bank" } },
};

const Exl3Bin = struct {
    area: []const u8,
    compile_gib: u64,
    run_gib: u64,
    cut: bool = false,
    metallib: bool = true,
    lane: Lane = .gpu,
    weight: u16 = 10,
    files: []const []const u8,
    steps: []const RunStep = &.{},
};

const Exl3Build = struct {
    compile: *std.Build.Step.Compile,
    area: Exl3Bin,
    steps: []const PlannedStep,
};

/// The binary `exl3_test_bins` lists the file `stem` under.
fn exl3Bin(stem: []const u8) usize {
    var bin: ?usize = null;
    for (exl3_test_bins, 0..) |area, i| for (area.files) |listed| if (std.mem.eql(u8, listed, stem)) {
        if (bin != null) std.debug.panic("exl3_test_bins lists src/exl3/{s}.zig under two binaries", .{stem});
        bin = i;
    };
    return bin orelse std.debug.panic("src/exl3/{s}.zig holds tests that exl3_test_bins lists under no binary", .{stem});
}

const Exl3Test = struct { full: []const u8, filter: []const u8, bin: usize };

/// The exl3 tests compile and run as the binaries of `exl3_test_bins`. A filter matches `<file stem>.test.<name>`,
/// so each test is a filter of its own, found by scanning src/exl3. An area with `.steps` splits its single binary
/// across parallel `SUSHI_TEST_SELECT` processes while verifying every selected test runs exactly once.
fn addExl3TestBins(b: *std.Build, root: *std.Build.Module, user: ?[]const []const u8) []const Exl3Build {
    const io = b.graph.io;
    var tests: std.ArrayList(Exl3Test) = .empty;
    var all_names: std.ArrayList([]const u8) = .empty;
    var all_bins: std.ArrayList(usize) = .empty;
    var with_tests: std.ArrayList([]const u8) = .empty;
    var dir = buildRootHandle(b).openDir(io, "src/exl3", .{ .iterate = true }) catch |e| std.debug.panic("src/exl3/: {t}", .{e});
    defer dir.close(io);
    b.dependOnDirectoryContents(b.path("src/exl3"));
    var files = dir.iterate();
    while (files.next(io) catch |e| std.debug.panic("src/exl3/: {t}", .{e})) |entry| {
        if (entry.kind != .file or !std.mem.endsWith(u8, entry.name, ".zig")) continue;
        // host_min.zig roots exl3-host-check, which compiles its test; the exl3 root reaches it from no binary.
        if (std.mem.eql(u8, entry.name, "host_min.zig")) continue;
        const stem = b.dupe(entry.name[0 .. entry.name.len - ".zig".len]);
        const source = dir.readFileAlloc(io, entry.name, b.allocator, .limited(8 << 20)) catch |e| std.debug.panic("{s}: {t}", .{ entry.name, e });
        b.dependOnFileContents(b.path(b.fmt("src/exl3/{s}", .{entry.name})));
        var bin: ?usize = null;
        var lines = std.mem.splitScalar(u8, source, '\n');
        while (lines.next()) |line| {
            if (!std.mem.startsWith(u8, line, "test \"")) continue;
            // A name this scan cannot cut out would drop its test from every binary.
            if (!std.mem.endsWith(u8, line, "\" {") or std.mem.indexOfScalar(u8, line, '\\') != null)
                std.debug.panic("{s}: write `test \"name\" {{` on one line without escapes: {s}", .{ entry.name, line });
            const name = line["test \"".len .. line.len - "\" {".len];
            if (bin == null) {
                bin = exl3Bin(stem);
                with_tests.append(b.allocator, stem) catch @panic("OOM");
            }
            const full = b.fmt("{s}.test.{s}", .{ stem, name });
            all_names.append(b.allocator, full) catch @panic("OOM");
            all_bins.append(b.allocator, bin.?) catch @panic("OOM");
            if (selectedByUser(user, full)) tests.append(b.allocator, .{ .full = full, .filter = full, .bin = bin.? }) catch @panic("OOM");
        }
    }
    for (exl3_test_bins) |area| for (area.files) |listed| {
        for (with_tests.items) |stem| {
            if (std.mem.eql(u8, stem, listed)) break;
        } else std.debug.panic("exl3_test_bins lists {s}, which is no src/exl3 file with tests", .{listed});
    };
    if (user) |u| for (tests.items) |*t| {
        t.filter = nameFilter(t.filter, all_names.items, u);
    };
    // A filter matches anywhere in a name: one that also selects a test of another binary would run that test twice.
    for (tests.items) |t| for (all_names.items, all_bins.items) |other, bin| {
        if (bin != t.bin and std.mem.indexOf(u8, other, t.filter) != null)
            std.debug.panic("the exl3 filter '{s}' also selects '{s}' of another binary in exl3_test_bins", .{ t.filter, other });
    };
    var out: std.ArrayList(Exl3Build) = .empty;
    for (exl3_test_bins, 0..) |area, i| {
        var filters: std.ArrayList([]const u8) = .empty;
        if (user != null) {
            for (tests.items) |t| if (t.bin == i) filters.append(b.allocator, t.filter) catch @panic("OOM");
        } else {
            var others: std.ArrayList([]const u8) = .empty;
            for (all_names.items, all_bins.items) |other, bin| {
                if (bin != i) others.append(b.allocator, other) catch @panic("OOM");
            }
            for (area.files) |stem| {
                const file_prefix = b.fmt("{s}.test.", .{stem});
                var exclusive = true;
                for (others.items) |o| {
                    if (std.mem.indexOf(u8, o, file_prefix) != null) {
                        exclusive = false;
                        break;
                    }
                }
                if (exclusive) {
                    for (tests.items) |t| {
                        if (t.bin == i and std.mem.startsWith(u8, t.full, file_prefix)) {
                            filters.append(b.allocator, file_prefix) catch @panic("OOM");
                            break;
                        }
                    }
                } else {
                    for (tests.items) |t| {
                        if (t.bin == i and std.mem.startsWith(u8, t.full, file_prefix))
                            filters.append(b.allocator, domainFilter(t.full, others.items)) catch @panic("OOM");
                    }
                }
            }
        }
        if (filters.items.len == 0) continue;

        const bin_name = b.fmt("test-exl3-{s}", .{area.area});
        var planned: std.ArrayList(PlannedStep) = .empty;
        if (area.steps.len == 0) {
            planned.append(b.allocator, .{
                .name = bin_name,
                .select = "",
                .env = null,
                .lane = area.lane,
                .weight = area.weight,
            }) catch @panic("OOM");
        } else {
            var rest_count: usize = 0;
            for (area.steps) |s| {
                if (s.again)
                    std.debug.panic("{s}'s step {s}: exl3 run steps do not support .again", .{ bin_name, s.name });
                if (s.rest) rest_count += 1;
                for (s.files) |sf| if (exl3Bin(sf) != i)
                    std.debug.panic("{s}'s step {s} names {s}, a file of another exl3 binary", .{ bin_name, s.name, sf });
                for (s.tests) |t| if (exl3Bin(t.file) != i)
                    std.debug.panic("{s}'s step {s} names test in {s}, a file of another exl3 binary", .{ bin_name, s.name, t.file });
                for (s.exclude_tests) |t| if (exl3Bin(t.file) != i)
                    std.debug.panic("{s}'s step {s} excludes test in {s}, a file of another exl3 binary", .{ bin_name, s.name, t.file });
                var select: std.ArrayList(u8) = .empty;
                if (s.tests.len > 0) {
                    for (s.tests) |t| {
                        const full = b.fmt("{s}.test.{s}", .{ t.file, t.name });
                        var held: usize = 0;
                        for (all_names.items) |n| held += @intFromBool(std.mem.startsWith(u8, n, full));
                        if (held != 1) std.debug.panic("{s}'s step {s} test ref would run {d} tests, not one: {s}", .{ bin_name, s.name, held, full });
                        select.print(b.allocator, "{s}\n", .{full}) catch @panic("OOM");
                    }
                } else {
                    for (area.files) |stem| {
                        if (!stepHolds(area.steps, s, stem)) continue;
                        select.print(b.allocator, "{s}.\n", .{stem}) catch @panic("OOM");
                        for (s.exclude_tests) |t| if (std.mem.eql(u8, t.file, stem)) {
                            const full = b.fmt("{s}.test.{s}", .{ stem, t.name });
                            var held: usize = 0;
                            for (all_names.items) |n| held += @intFromBool(std.mem.startsWith(u8, n, full));
                            if (held != 1) std.debug.panic("{s}'s step {s} exclude_tests ref would drop {d} tests, not one: {s}", .{ bin_name, s.name, held, full });
                            select.print(b.allocator, "!{s}\n", .{full}) catch @panic("OOM");
                        };
                    }
                }
                var runs_one = false;
                for (tests.items) |t| {
                    if (t.bin == i and selects(select.items, t.full)) {
                        runs_one = true;
                        break;
                    }
                }
                if (runs_one) planned.append(b.allocator, .{
                    .name = s.name,
                    .select = select.items,
                    .env = s.env,
                    .holds_cut = s.holds_cut,
                    .run_gib = s.run_gib,
                    .group = s.group,
                    .domain_group = bin_name,
                    .lane = s.lane orelse area.lane,
                    .weight = s.weight,
                }) catch @panic("OOM");
            }
            if (rest_count > 1) std.debug.panic("{s} has {d} .rest steps, at most one is allowed", .{ bin_name, rest_count });
            for (tests.items) |t| {
                if (t.bin != i) continue;
                var runs: usize = 0;
                for (planned.items) |p| if (selects(p.select, t.full)) {
                    runs += 1;
                };
                if (runs != 1) std.debug.panic("the exl3 test '{s}' runs in {d} steps of {s}, not one", .{ t.full, runs, bin_name });
            }
        }
        const compile = b.addTest(.{ .name = bin_name, .root_module = root, .filters = filters.items, .test_runner = testRunner(b), .max_rss = area.compile_gib * gib });
        out.append(b.allocator, .{ .compile = compile, .area = area, .steps = planned.items }) catch @panic("OOM");
    }
    return out.items;
}

/// Whether the user's filters select a test of src/encoder, the encoder binary's root module; with none, no binary.
fn encoderSelected(b: *std.Build, user: ?[]const []const u8) bool {
    const filters = user orelse return true;
    const io = b.graph.io;
    var dir = buildRootHandle(b).openDir(io, "src/encoder", .{ .iterate = true }) catch |e| std.debug.panic("src/encoder/: {t}", .{e});
    defer dir.close(io);
    var walker = dir.walk(b.allocator) catch @panic("OOM");
    defer walker.deinit();
    var names: std.ArrayList([]const u8) = .empty;
    while (walker.next(io) catch |e| std.debug.panic("src/encoder/: {t}", .{e})) |entry| {
        if (entry.kind == .directory) b.dependOnDirectoryContents(b.path(b.fmt("src/encoder/{s}", .{entry.path})));
        if (entry.kind != .file or !std.mem.endsWith(u8, entry.path, ".zig")) continue;
        const source = dir.readFileAlloc(io, entry.path, b.allocator, .limited(8 << 20)) catch |e| std.debug.panic("{s}: {t}", .{ entry.path, e });
        b.dependOnFileContents(b.path(b.fmt("src/encoder/{s}", .{entry.path})));
        const stem = std.mem.replaceOwned(u8, b.allocator, entry.path[0 .. entry.path.len - ".zig".len], "/", ".") catch @panic("OOM");
        appendTestNames(b, &names, stem, source);
    }
    b.dependOnDirectoryContents(b.path("src/encoder"));
    for (names.items) |name| if (selectedByUser(filters, name)) return true;
    return false;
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

fn buildRootHandle(b: *std.Build) std.Io.Dir {
    return b.root.root_dir.handle;
}

/// Top-level device profile (`src/device.zig`), shared as a zero-cycle module by the host root, `sushi_exl3`,
/// `sushi_encoder`, and arch slices so process-global profile overrides (`withProfile`/`forceMatrix`) share one state.
fn addDeviceModule(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, strip: bool) *std.Build.Module {
    return b.createModule(.{
        .root_source_file = b.path("src/device.zig"),
        .target = target,
        .optimize = optimize,
        .strip = strip,
        .link_libc = true,
    });
}

/// src/exl3: the EXL3 expert engine, a module so another MLX host (mlx-serve)
/// can root it too. It reaches mlx, log and io_util through `mlx_host`, so the
/// host root file must expose them as `pub const`.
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

/// `sushi_exl3` compiled against `src/exl3/host_min.zig`, whose `mlx`, `log` and `io_util` are sushi's own files. A
/// module that reaches any other host name fails here instead of in a host that lacks it. Two objects: the module's
/// own tests, and host_min's walk over the module's public declarations.
fn addExl3HostCheck(b: *std.Build, target: std.Build.ResolvedTarget, strip_opt: ?bool, build_options: *std.Build.Step.Options) [2]*std.Build.Step.Compile {
    const check_strip = resolveStrip(strip_opt, .Debug);
    const opts_mod = build_options.createModule();
    opts_mod.strip = check_strip;
    const check_device = addDeviceModule(b, target, .Debug, check_strip);
    const files = b.createModule(.{
        .root_source_file = b.path("src/arch_host_stub.zig"),
        .target = target,
        .optimize = .Debug,
        .strip = check_strip,
        .imports = &.{
            .{ .name = "build_options", .module = opts_mod },
            .{ .name = "sushi_device", .module = check_device },
        },
    });
    const host = b.createModule(.{
        .root_source_file = b.path("src/exl3/host_min.zig"),
        .target = target,
        .optimize = .Debug,
        .strip = check_strip,
        .imports = &.{
            .{ .name = "host_files", .module = files },
            .{ .name = "sushi_device", .module = check_device },
        },
    });
    const exl3 = b.createModule(.{
        .root_source_file = b.path("src/exl3/root.zig"),
        .target = target,
        .optimize = .Debug,
        .strip = check_strip,
        .link_libc = true,
        .imports = &.{
            .{ .name = "mlx_host", .module = host },
            .{ .name = "sushi_device", .module = check_device },
        },
    });
    host.addImport("sushi_exl3", exl3);
    // Sushi's own files behind the three names reach the module too (the engine's stock ops ask its device profile).
    files.addImport("sushi_exl3", exl3);
    return .{
        b.addTest(.{ .name = "exl3-host-check-tests", .root_module = exl3, .emit_object = true }),
        b.addTest(.{ .name = "exl3-host-check-decls", .root_module = host, .emit_object = true }),
    };
}

/// `zig build lint`: scripts/lint/ over src/, every rule on every file. It always runs, so a new or edited file is read.
/// ReleaseFast: the Debug walk of src/ alone costs over half a second.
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

/// Zig reports a test binary whose filters select nothing as a pass. This helper fails such a binary, naming it.
fn addCountGuard(b: *std.Build, target: std.Build.ResolvedTarget) *std.Build.Step.Compile {
    return b.addExecutable(.{ .name = "test-count-guard", .root_module = b.createModule(.{
        .root_source_file = b.path("scripts/test_count_guard.zig"),
        .target = target,
        .optimize = .Debug,
    }) });
}

/// A test reads its fixtures and engine switches from the environment, which neither the configure cache nor a run's
/// cache key sees: the run always executes, so a pass made without a fixture never stands for a run with it.
fn runEveryTime(run: *std.Build.Step.Run) void {
    run.has_side_effects = true;
}

/// The test run steps, each a process of one test binary, and their plan, which `zig build test-plan` writes to
/// `zig-out/test-plan.json`: each step's name, its binary's path beside the plan (`zig build test-build`) and the env it sets. tests/gate.sh
/// keys a step by them (tests/lib/test_keys.py) and leaves out, with `-Dtest-skip-step`, the steps it reuses.
const TestRuns = struct {
    b: *std.Build,
    log: ?[]const u8,
    fixture_cut: bool,
    slot_caps: SlotCaps = .{},
    skip: []const []const u8,
    /// `-Dtest-step`: when set, only these run steps (or split groups such as `test-deepseek`, `test-hy4`,
    /// `cooler-requests-fault`) run; every step made stays in the plan.
    only: []const []const u8,
    plan: std.ArrayList(PlanRow) = .empty,
    plan_groups: std.ArrayList([3]?[]const u8) = .empty,

    const PlanRow = struct { step: []const u8, binary: []const u8, metallib: bool, env: []const [2][]const u8 };

    fn matchesStep(name: []const u8, groups: [3]?[]const u8, query: []const u8) bool {
        if (std.mem.eql(u8, name, query)) return true;
        for (groups) |g| if (g) |gn| if (std.mem.eql(u8, gn, query)) return true;
        return false;
    }

    fn isSelected(self: *const TestRuns, name: []const u8, groups: [3]?[]const u8) bool {
        for (self.skip) |s| if (matchesStep(name, groups, s)) return false;
        if (self.only.len > 0) {
            for (self.only) |s| if (matchesStep(name, groups, s)) return true;
            return false;
        }
        return true;
    }

    /// The run step `name` of `compile` with `env` set, or null when `-Dtest-skip-step` names it. Its RSS bound for
    /// `--maxrss` is `run_gib` (Metal is not in RSS, so it is generous); a step that can load the Qwen cut holds
    /// `cut_run_gib` under `-Dfixture-cut=true`, and without it its runner refuses QWEN4_TEST_MODEL.
    fn add(
        self: *TestRuns,
        compile: *std.Build.Step.Compile,
        name: []const u8,
        env: []const [2][]const u8,
        holds_cut: bool,
        run_gib: u64,
        uses_metallib: bool,
        lane: Lane,
        groups: [3]?[]const u8,
    ) ?*std.Build.Step.Run {
        const b = self.b;
        var all: std.ArrayList([2][]const u8) = .empty;
        all.append(b.allocator, .{ "SUSHI_TEST_STEP", name }) catch @panic("OOM");
        all.appendSlice(b.allocator, env) catch @panic("OOM");
        if (holds_cut) all.append(b.allocator, .{ "SUSHI_TEST_FIXTURE_CUT", if (self.fixture_cut) "1" else "0" }) catch @panic("OOM");
        self.plan.append(b.allocator, .{ .step = name, .binary = b.fmt("tests/{s}", .{compile.name}), .metallib = uses_metallib, .env = all.items }) catch @panic("OOM");
        self.plan_groups.append(b.allocator, groups) catch @panic("OOM");
        if (!self.isSelected(name, groups)) return null;
        const run = b.addRunArtifact(compile);
        runEveryTime(run);
        run.setName(b.fmt("run {s}", .{name}));
        // The step's variables ride the argv, never `run.setEnvironmentVariable`: that snapshots the build's whole environment
        // into the configuration, and a cached configure would replay it over the environment this invocation sets.
        for (all.items) |kv| run.addArg(b.fmt("--env={s}={s}", .{ kv[0], kv[1] }));
        if (self.log) |path| run.addArg(b.fmt("--env=SUSHI_TEST_LOG={s}", .{path}));
        addLaneArgs(b, run, lane, self.slot_caps);
        run.step.max_rss = (if (self.fixture_cut and holds_cut) cut_run_gib else run_gib) * gib;
        return run;
    }

    /// Writes the plan for `zig build test-plan`; a `-Dtest-skip-step` or `-Dtest-step` that names no run step fails, and
    /// so does a step both name.
    fn finish(self: *TestRuns) void {
        const b = self.b;
        for (self.only) |s| for (self.skip) |k| if (std.mem.eql(u8, s, k))
            std.debug.panic("-Dtest-step={s} is also named by -Dtest-skip-step", .{s});
        for (self.skip) |s| {
            for (self.plan.items, self.plan_groups.items) |row, grp| {
                if (matchesStep(row.step, grp, s)) break;
            } else std.debug.panic("-Dtest-skip-step={s} names no test run step", .{s});
        }
        for (self.only) |s| {
            for (self.plan.items, self.plan_groups.items) |row, grp| {
                if (matchesStep(row.step, grp, s)) break;
            } else std.debug.panic("-Dtest-step={s} names no test run step", .{s});
        }
        const json = std.json.Stringify.valueAlloc(b.allocator, self.plan.items, .{}) catch @panic("OOM");
        const file = b.addWriteFiles().add("test-plan.json", json);
        const step = b.step("test-plan", "Write zig-out/test-plan.json: each test run step's name, binary and env");
        step.dependOn(&b.addInstallFileWithDir(file, .prefix, "test-plan.json").step);
    }
};

fn countGuard(b: *std.Build, guard: *std.Build.Step.Compile, unit_test: *std.Build.Step.Compile) *std.Build.Step {
    const run = b.addRunArtifact(guard);
    run.addArg(unit_test.name);
    run.addArtifactArg(unit_test);
    return &run.step;
}

/// `zig build arch-slice -Dslice-arch=<name>`: the arch's folder as a module of its own, rooted at its `arch.zig`, against
/// `arch_host_stub.zig`. Zig refuses an import that leaves a module's folder, so every engine file the folder reaches
/// other than through `arch_host` is a compile error; nothing links or runs.
fn addArchSlice(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, strip: bool, build_options: *std.Build.Step.Options) void {
    const step = b.step("arch-slice", "Compile one arch's folder alone against the host stub (-Dslice-arch=<name>); nothing links or runs");
    const arch = b.option([]const u8, "slice-arch", "The architecture folder src/<name> that arch-slice builds") orelse {
        step.dependOn(&b.addFail("arch-slice needs -Dslice-arch=<name>, the folder under src/ that holds an arch.zig").step);
        return;
    };
    const root = b.fmt("src/{s}/arch.zig", .{arch});
    const named = arch.len > 0 and for (arch) |c| {
        if (!std.ascii.isLower(c) and !std.ascii.isDigit(c) and c != '_') break false;
    } else true;
    if (!named or std.meta.isError(buildRootHandle(b).access(b.graph.io, root, .{}))) {
        step.dependOn(&b.addFail(b.fmt("-Dslice-arch={s}: {s} does not exist", .{ arch, root })).step);
        return;
    }
    const opts_mod = build_options.createModule();
    opts_mod.strip = strip;
    const slice_device = addDeviceModule(b, target, optimize, strip);
    const host = b.createModule(.{
        .root_source_file = b.path("src/arch_host_stub.zig"),
        .target = target,
        .optimize = optimize,
        .strip = strip,
        .imports = &.{
            .{ .name = "build_options", .module = opts_mod },
            .{ .name = "sushi_device", .module = slice_device },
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
            .{ .name = "arch_host", .module = host },
            .{ .name = "sushi_exl3", .module = exl3 },
            .{ .name = "sushi_device", .module = slice_device },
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

/// The encoder behind `sushi convert exl3`, also tested alone as `test-encoder`.
fn addEncoderModule(b: *std.Build, host: *std.Build.Module, exl3: *std.Build.Module, device: *std.Build.Module, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, strip: bool) *std.Build.Module {
    const encoder = b.createModule(.{
        .root_source_file = b.path("src/encoder/root.zig"),
        .target = target,
        .optimize = optimize,
        .strip = strip,
        .link_libc = true,
        .imports = &.{
            .{ .name = "mlx_host", .module = host },
            .{ .name = "sushi_exl3", .module = exl3 },
            .{ .name = "sushi_device", .module = device },
        },
    });
    return encoder;
}

/// Zero-MLX IBVerbs C shim for direct JACCL TB5 RDMA.
fn addTpShim(b: *std.Build, module: *std.Build.Module, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, strip: bool, macos_sdk: ?[]const u8) void {
    const translate = b.addTranslateC(.{
        .root_source_file = b.path("src/tp/tp_c.h"),
        .target = target,
        .optimize = optimize,
    });
    translate.addIncludePath(b.path("src/tp"));
    const shim_mod = translate.createModule();
    shim_mod.strip = strip;
    module.addImport("ibv_shim", shim_mod);
    module.addIncludePath(b.path("src/tp"));
    module.addCSourceFile(.{ .file = b.path("src/tp/ibv_shim.c"), .flags = &.{"-O2"} });
    if (macos_sdk) |sdk| module.addSystemIncludePath(.{ .cwd_relative = b.fmt("{s}/usr/include", .{sdk}) });
}

/// Link the NAX-enabled libraries staged by scripts/build-mlx.sh.
/// Release packaging rewrites their @rpath install names to @executable_path.
fn addMlxLib(b: *std.Build, module: *std.Build.Module) void {
    module.addIncludePath(b.path("lib/mlx/include"));
    module.addLibraryPath(b.path("lib/mlx/lib"));
    // Prevent Homebrew's mlx-c.pc from overriding the staged libraries.
    module.linkSystemLibrary("mlxc", .{ .use_pkg_config = .no });
    // Binary-relative paths cover zig-out/bin and .zig-cache/o/<hash> respectively.
    module.addRPath(.{ .cwd_relative = "@loader_path/../../lib/mlx/lib" });
    module.addRPath(.{ .cwd_relative = "@loader_path/../../../lib/mlx/lib" });
}

/// Compile Sushi Cooler's Metal library (`sushi.metallib`) from our lean MLX stock
/// instantiation files under `src/tensor/metallib/`, the small whole-file MLX
/// kernels in `lib/mlx-src`, and the generated Sushi Cooler kernel units emitted by
/// `src/metallib_gen_main.zig`. Stock MLX units use MLX's exact `-fno-fast-math`
/// flags; generated custom units use `-fmetal-math-mode=safe` so their math mode
/// and FP32 transcendental functions match `MTLCompileOptions.mathMode = Safe`
/// (used by MLX's `fast::metal_kernel`) byte for byte.
const SushiMetallibs = struct {
    /// Shipping library installed to `zig-out/lib/sushi.metallib` (excludes test & ubench-only kernels).
    ship: std.Build.LazyPath,
    /// Test/ubench library stitching the exact same precompiled shipping parts plus `test_kernels` (~16 fns).
    with_tests: std.Build.LazyPath,
};

fn addSushiMetallib(b: *std.Build, target: std.Build.ResolvedTarget) SushiMetallibs {
    const metal_flags = [_][]const u8{
        "xcrun",
        "-sdk",
        "macosx",
        "metal",
        "-x",
        "metal",
        "-Wall",
        "-Wextra",
        "-fno-fast-math",
        "-Wno-c++17-extensions",
        "-Wno-c++20-extensions",
        "-Wmetal-addr-spaces",
        "-mmacosx-version-min=26.2",
    };
    const custom_metal_flags = [_][]const u8{
        "xcrun",
        "-sdk",
        "macosx",
        "metal",
        "-x",
        "metal",
        "-Wall",
        "-Wextra",
        "-fmetal-math-mode=safe",
        "-Wno-c++17-extensions",
        "-Wno-c++20-extensions",
        "-Wmetal-addr-spaces",
        "-mmacosx-version-min=26.2",
    };
    // fence.metal uses `#pragma METAL internals : enable`, so it stays standalone.
    const mlx_whole_files = [_][]const u8{
        "fence",
    };
    // Heaviest static stock units first so `quantized` and `quantized_nax` start immediately at t=0
    // in parallel with compiling `gen-metallib`, avoiding tail stragglers on 3–4 core CI runners.
    const sushi_units = [_][]const u8{
        "quantized",
        "quantized_nax",
        "steel_gemm_splitk",
        "steel_gemm_fused_nax",
        "steel_gemm_fused",
        "steel_gemm_splitk_nax",
        "fp_quantized_nax",
        "fp_quantized",
        "sort",
        "gemv",
        "steel_attention_nax",
        "stock_small_a",
        "sdpa_vector",
        "reduce",
        "stock_small_b",
    };
    // Post-FC rebalanced unit layout: heaviest generated shards FIRST so Zig schedules them on P-cores immediately
    // after `gen-metallib`, while keeping shrunk EXL3 units collapsed (`exl3_fz_nax` 2, `exl3_rows_nax` 2,
    // `exl3_fz_simd` 2, `exl3_rg_simd` 1, `exl3_simd` 1, `exl3_rows_simd` 1) to avoid redundant `metal` + `air-lld`
    // launches. Each `.metal` unit compiles directly to its own `.metallib` in parallel, then
    // `xcrun metallib --split-module-without-linking` stitches all parts.
    const gen_unit_specs = [_]struct { base: []const u8, shards: usize }{
        .{ .base = "exl3_fz_simd", .shards = 2 },
        .{ .base = "exl3_fz_nax", .shards = 2 },
        .{ .base = "exl3_rows_nax", .shards = 2 },
        .{ .base = "exl3_rg_simd", .shards = 1 },
        .{ .base = "nax_small", .shards = 1 },
        .{ .base = "shared_simd", .shards = 1 },
        .{ .base = "ops_all", .shards = 1 },
        .{ .base = "exl3_simd", .shards = 1 },
        .{ .base = "exl3_rows_simd", .shards = 1 },
    };
    var gen_units: std.ArrayList([]const u8) = .empty;
    for (gen_unit_specs) |u| {
        if (u.shards == 1) {
            gen_units.append(b.allocator, u.base) catch @panic("OOM");
        } else {
            for (0..u.shards) |si| {
                gen_units.append(b.allocator, b.fmt("{s}_p{d}of{d}", .{ u.base, si, u.shards })) catch @panic("OOM");
            }
        }
    }
    for (srcFolders(b)) |folder| {
        if (built_archs.len > 0) {
            var included = false;
            for (built_archs) |a| included = included or std.mem.eql(u8, a, folder);
            if (!included) continue;
        }
        const mpath = b.fmt("src/{s}/metallib.zig", .{folder});
        buildRootHandle(b).access(b.graph.io, mpath, .{}) catch continue;
        gen_units.append(b.allocator, b.fmt("arch_{s}_simd", .{folder})) catch @panic("OOM");
    }

    const exl3_host_stub = b.createModule(.{
        .root_source_file = b.path("src/metallib_exl3_host.zig"),
        .target = target,
        .optimize = .Debug,
    });
    const gen_device_mod = b.createModule(.{
        .root_source_file = b.path("src/device.zig"),
        .target = target,
        .optimize = .Debug,
    });
    const exl3_gen_mod = b.createModule(.{
        .root_source_file = b.path("src/exl3/root.zig"),
        .target = target,
        .optimize = .Debug,
        .imports = &.{
            .{ .name = "mlx_host", .module = exl3_host_stub },
            .{ .name = "sushi_device", .module = gen_device_mod },
        },
    });
    const gen_options = b.addOptions();
    gen_options.addOption([]const []const u8, "archs", built_archs);
    gen_options.addOption(bool, "host_tier", true);
    gen_options.addOption(bool, "metallib_codegen", true);
    gen_options.addOption(bool, "include_test_kernels", true);
    const gen_exe = b.addExecutable(.{
        .name = "gen-metallib",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/metallib_gen_main.zig"),
            .target = target,
            .optimize = .Debug,
            .imports = &.{
                .{ .name = "build_options", .module = gen_options.createModule() },
                .{ .name = "sushi_exl3", .module = exl3_gen_mod },
                .{ .name = "sushi_device", .module = gen_device_mod },
            },
        }),
    });
    const gen_run = b.addRunArtifact(gen_exe);
    gen_run.setName("generate sushi.metallib sources");

    const link = b.addSystemCommand(&.{ "xcrun", "-sdk", "macosx", "metallib", "--split-module-without-linking" });
    link.setName("metallib stitch sushi.metallib");
    const link_tests = b.addSystemCommand(&.{ "xcrun", "-sdk", "macosx", "metallib", "--split-module-without-linking" });
    link_tests.setName("metallib stitch sushi.metallib (tests)");

    for (sushi_units) |stem| {
        const compile = b.addSystemCommand(&metal_flags);
        compile.setName(b.fmt("metal {s}.metal", .{stem}));
        compile.addArg("-MMD");
        compile.addArg("-MF");
        _ = compile.addDepFileOutputArg2(b.fmt("sushi_{s}.d", .{stem}), .{});
        compile.addFileArg2(b.path(b.fmt("src/tensor/metallib/{s}.metal", .{stem})), .{});
        compile.addDirectoryArg2(b.path("lib/mlx-src"), .{ .prefix = "-I" });
        compile.addArg("-o");
        const part = compile.addOutputFileArg2(b.fmt("sushi_{s}.metallib", .{stem}), .{});
        link.addFileArg2(part, .{});
        link_tests.addFileArg2(part, .{});
    }
    for (gen_units.items) |unit| {
        gen_run.addArg(unit);
        const metal_src = gen_run.addOutputFileArg2(b.fmt("sushi_{s}.metal", .{unit}), .{});
        const compile = b.addSystemCommand(&custom_metal_flags);
        compile.setName(b.fmt("metal sushi_{s}.metal", .{unit}));
        if (!std.mem.startsWith(u8, unit, "ops_")) {
            compile.addArgs(&.{ "-Wno-unused-parameter", "-Wno-unused-variable", "-Wno-sign-compare", "-Wno-unused-function", "-Wno-unused-but-set-variable", "-Wno-unused-but-set-parameter", "-Wno-sometimes-uninitialized" });
        }
        compile.addFileArg2(metal_src, .{});
        compile.addArg("-o");
        const part = compile.addOutputFileArg2(b.fmt("sushi_gen_{s}.metallib", .{unit}), .{});
        link.addFileArg2(part, .{});
        link_tests.addFileArg2(part, .{});
    }

    for (mlx_whole_files) |stem| {
        const compile = b.addSystemCommand(&metal_flags);
        compile.setName(b.fmt("metal mlx/{s}.metal", .{stem}));
        compile.addArg("-MMD");
        compile.addArg("-MF");
        _ = compile.addDepFileOutputArg2(b.fmt("mlx_{s}.d", .{stem}), .{});
        compile.addFileArg2(b.path(b.fmt("lib/mlx-src/mlx/backend/metal/kernels/{s}.metal", .{stem})), .{});
        compile.addDirectoryArg2(b.path("lib/mlx-src"), .{ .prefix = "-I" });
        compile.addArg("-o");
        const part = compile.addOutputFileArg2(b.fmt("mlx_{s}.metallib", .{stem}), .{});
        link.addFileArg2(part, .{});
        link_tests.addFileArg2(part, .{});
    }

    // Dedicated tiny unit for test & ubench-only kernels (~16 fns): compiled and stitched only for
    // `zig build test` / `zig build ubench`, never shipped in `zig-out/lib/sushi.metallib`.
    const gen_test_run = b.addRunArtifact(gen_exe);
    gen_test_run.setName("generate sushi_test_kernels.metal");
    gen_test_run.addArg("test_kernels");
    const test_metal_src = gen_test_run.addOutputFileArg2("sushi_test_kernels.metal", .{});
    const compile_test = b.addSystemCommand(&custom_metal_flags);
    compile_test.setName("metal sushi_test_kernels.metal");
    compile_test.addArgs(&.{ "-Wno-unused-parameter", "-Wno-unused-variable", "-Wno-sign-compare", "-Wno-unused-function", "-Wno-unused-but-set-variable", "-Wno-unused-but-set-parameter", "-Wno-sometimes-uninitialized" });
    compile_test.addFileArg2(test_metal_src, .{});
    compile_test.addArg("-o");
    const test_part = compile_test.addOutputFileArg2("sushi_gen_test_kernels.metallib", .{});
    link_tests.addFileArg2(test_part, .{});

    link.addArg("-o");
    link_tests.addArg("-o");
    return .{
        .ship = link.addOutputFileArg2("sushi.metallib", .{}),
        .with_tests = link_tests.addOutputFileArg2("sushi.metallib", .{}),
    };
}

/// Fail before linking if the local MLX stage or kernel headers are missing.
fn verifyMlxStage(b: *std.Build) void {
    const stage_ok = blk: {
        buildRootHandle(b).access(b.graph.io, "lib/mlx/lib/libmlxc.dylib", .{}) catch break :blk false;
        buildRootHandle(b).access(b.graph.io, "lib/mlx/lib/mlx.metallib", .{}) catch break :blk false;
        buildRootHandle(b).access(b.graph.io, "lib/mlx/.version", .{}) catch break :blk false;
        buildRootHandle(b).access(b.graph.io, "lib/mlx-src/mlx/backend/metal/kernels/utils.h", .{}) catch break :blk false;
        break :blk true;
    };
    if (!stage_ok) {
        std.debug.print(
            "\n[sushi] lib/mlx is not staged (self-built mlx + mlx-c). Run:\n" ++
                "  git submodule update --init lib/mlx-src lib/mlxc-src && ./scripts/build-mlx.sh\n\n",
            .{},
        );
        std.process.exit(1);
    }
}

/// Build-time `git describe --tags --always --dirty` output in the repo root.
/// Returns `""` (rendered as `unknown` by `--version`) when `.git` or `git` is unavailable.
fn readGitDescribe(b: *std.Build) []const u8 {
    const root = b.root.root_dir.path orelse ".";
    var code: u8 = undefined;
    const stdout = b.runAllowFail(
        &.{ "git", "-C", root, "describe", "--tags", "--always", "--dirty" },
        &code,
        .ignore,
    ) catch return "";
    const trimmed = std.mem.trim(u8, stdout, " \t\r\n");
    return if (trimmed.len == 0) "" else b.dupe(trimmed);
}

/// A pinned revision (`key` "mlx=" or "mlxc=") from lib/mlx/.version, written
/// by scripts/build-mlx.sh as "mlx=<sha> mlxc=<sha> target=<ver>". Returns
/// null when not staged yet.
fn readMlxPin(b: *std.Build, key: []const u8) ?[]const u8 {
    const bytes = buildRootHandle(b).readFileAlloc(
        b.graph.io,
        "lib/mlx/.version",
        b.allocator,
        .limited(256),
    ) catch return null;
    var it = std.mem.tokenizeScalar(u8, std.mem.trim(u8, bytes, " \t\r\n"), ' ');
    while (it.next()) |tok| {
        if (std.mem.startsWith(u8, tok, key)) return b.dupe(tok[key.len..]);
    }
    return null;
}

const BrewDep = struct { name: []const u8, min: std.SemanticVersion };

const required_brew_deps = [_]BrewDep{
    .{ .name = "webp", .min = .{ .major = 1, .minor = 6, .patch = 0 } },
};

/// Parses a Homebrew version token, stripping any revision suffix (e.g., "1.6.0_2" -> 1.6.0).
fn parseBrewVersion(raw: []const u8) ?std.SemanticVersion {
    var ver_str = std.mem.trim(u8, raw, " \n\r\t");
    if (std.mem.indexOfScalar(u8, ver_str, '_')) |us| ver_str = ver_str[0..us];
    return std.SemanticVersion.parse(ver_str) catch null;
}

/// Extracts the installed SemVer from a `/opt/homebrew/opt/<dep>` symlink target (e.g., `../Cellar/webp/1.6.0`).
fn parseBrewOptLinkVersion(link_target: []const u8) ?std.SemanticVersion {
    const trimmed = std.mem.trimEnd(u8, link_target, "/");
    const base = std.fs.path.basename(trimmed);
    return parseBrewVersion(base);
}

fn verifyBrewDeps(b: *std.Build) void {
    for (required_brew_deps) |dep| {
        const have: std.SemanticVersion = blk: {
            // Fast path: verify target exists (reject dangling symlinks), then resolve `/opt/homebrew/opt/<dep>` target with zero subprocesses.
            const opt_path = b.fmt("/opt/homebrew/opt/{s}", .{dep.name});
            var link_buf: [std.fs.max_path_bytes]u8 = undefined;
            if (std.Io.Dir.accessAbsolute(b.graph.io, opt_path, .{})) |_| {
                if (std.Io.Dir.readLinkAbsolute(b.graph.io, opt_path, &link_buf)) |n| {
                    if (parseBrewOptLinkVersion(link_buf[0..n])) |ver| break :blk ver;
                } else |_| {}
            } else |_| {}

            // Fallback when Homebrew uses a non-default prefix or non-symlink layout.
            var code: u8 = undefined;
            const stdout = b.runAllowFail(
                &.{ "brew", "list", "--versions", dep.name },
                &code,
                .inherit,
            ) catch {
                std.debug.print(
                    "\n[sushi] missing Homebrew dependency '{s}' (>= {d}.{d}.{d}). Install with: brew install webp\n\n",
                    .{ dep.name, dep.min.major, dep.min.minor, dep.min.patch },
                );
                std.process.exit(1);
            };
            const trimmed = std.mem.trim(u8, stdout, " \n\r\t");
            const space = std.mem.indexOfScalar(u8, trimmed, ' ') orelse {
                std.debug.print("[sushi] cannot parse `brew list --versions {s}` output: {s}\n", .{ dep.name, trimmed });
                std.process.exit(1);
            };
            const ver_str = trimmed[space + 1 ..];
            break :blk parseBrewVersion(ver_str) orelse {
                std.debug.print("[sushi] cannot parse '{s}' version '{s}'\n", .{ dep.name, ver_str });
                std.process.exit(1);
            };
        };
        if (have.order(dep.min) == .lt) {
            std.debug.print(
                "\n[sushi] Homebrew '{s}' is {d}.{d}.{d}; need >= {d}.{d}.{d}. Run: brew upgrade {s}\n\n",
                .{ dep.name, have.major, have.minor, have.patch, dep.min.major, dep.min.minor, dep.min.patch, dep.name },
            );
            std.process.exit(1);
        }
    }
}

test "a test name with an apostrophe keeps a quote-free filter that skips no other test" {
    const all = [_][]const u8{
        "server.test.Flash-Next's request bill brackets the peaks",
        "server.test.Flash-Next's streamed request bill brackets the streamed peaks",
        "server.test.plain name",
    };
    const user = [_][]const u8{"streamed request bill brackets"};
    const f = quoteFreeFilter(all[1], &all, &user).?;
    try std.testing.expect(std.mem.indexOfAny(u8, f, "'\"\\") == null);
    for (all, 0..) |name, i| try std.testing.expectEqual(i == 1, std.mem.indexOf(u8, name, f) != null);
}

test "a name without a quote is its own filter, and an unavoidable quote yields none" {
    const all = [_][]const u8{ "a.test.x's y", "a.test.x and s y" };
    const user = [_][]const u8{"x's y"};
    try std.testing.expectEqualStrings("a.test.plain", quoteFreeFilter("a.test.plain", &all, &user).?);
    try std.testing.expect(quoteFreeFilter(all[0], &all, &user) == null);
}

test "a build_roots.zon declares tools and benches, and a misspelt key is refused" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    var diag: std.zon.parse.Diagnostics = undefined;
    const roots = try parseBuildRoots(arena.allocator(),
        \\.{
        \\    .tools = .{ .{ .option = "a-tool", .help = "Build a" } },
        \\    .benches = .{ "src/a/ubench.zig", "src/b.zig" },
        \\}
    , &diag);
    try std.testing.expectEqual(@as(usize, 1), roots.tools.len);
    try std.testing.expectEqualStrings("a-tool", roots.tools[0].option);
    try std.testing.expectEqualStrings("Build a", roots.tools[0].help);
    try std.testing.expectEqual(@as(usize, 2), roots.benches.len);
    try std.testing.expectEqual(@as(usize, 0), (try parseBuildRoots(arena.allocator(), ".{}", &diag)).benches.len);
    try std.testing.expectError(error.ParseZon, parseBuildRoots(arena.allocator(), ".{ .bench = .{} }", &diag));
}

test "an arch_tests.zig lists its host tests one import a line, and a stray line is refused" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    var out: std.ArrayList([]const u8) = .empty;
    try appendArchList(arena.allocator(), &out, "zz",
        \\pub const tests = .{
        \\    @import("not_host.zig"),
        \\};
        \\pub const host_tests = .{
        \\    @import("a_rows.zig"),
        \\    // a note
        \\
        \\    @import("b_tokens.zig"),
        \\};
        \\pub const after = 1;
    , "host_tests");
    try std.testing.expectEqual(@as(usize, 2), out.items.len);
    try std.testing.expectEqualStrings("zz/a_rows", out.items[0]);
    try std.testing.expectEqualStrings("zz/b_tokens", out.items[1]);
    try appendArchList(arena.allocator(), &out, "zz", "pub const tests = .{};\n", "host_tests");
    try std.testing.expectEqual(@as(usize, 2), out.items.len);
    try std.testing.expectError(error.UnreadableTestList, appendArchList(arena.allocator(), &out, "zz",
        \\pub const host_tests = .{
        \\    @import("../up.zig"),
        \\};
    , "host_tests"));
    try std.testing.expectError(error.UnreadableTestList, appendArchList(arena.allocator(), &out, "zz",
        \\pub const host_tests = .{
        \\    @import("a.zig")
        \\};
    , "host_tests"));
}

test "split steps claim listed files while .rest claims the rest, and -Dtest-step matches step or group" {
    const steps = [_]RunStep{
        .{ .name = "test-ds-stream", .files = &.{"dsv41/dsv41_stream"} },
        .{ .name = "test-ds-core", .rest = true },
    };
    try std.testing.expect(stepHolds(&steps, steps[0], "dsv41/dsv41_stream"));
    try std.testing.expect(!stepHolds(&steps, steps[0], "dsv41/dsv41_model"));
    try std.testing.expect(!stepHolds(&steps, steps[1], "dsv41/dsv41_stream"));
    try std.testing.expect(stepHolds(&steps, steps[1], "dsv41/dsv41_model"));
    try std.testing.expect(stepHolds(&steps, steps[1], "dsv41/new_future_test"));
    try std.testing.expect(TestRuns.matchesStep("cooler-requests-fault-spec", .{ "cooler-requests-fault", "test-cooler-requests", "test-cooler" }, "cooler-requests-fault-spec"));
    try std.testing.expect(TestRuns.matchesStep("cooler-requests-fault-spec", .{ "cooler-requests-fault", "test-cooler-requests", "test-cooler" }, "cooler-requests-fault"));
    try std.testing.expect(TestRuns.matchesStep("cooler-requests-fault-spec", .{ "cooler-requests-fault", "test-cooler-requests", "test-cooler" }, "test-cooler-requests"));
    try std.testing.expect(TestRuns.matchesStep("cooler-requests-fault-spec", .{ "cooler-requests-fault", "test-cooler-requests", "test-cooler" }, "test-cooler"));
    try std.testing.expect(!TestRuns.matchesStep("cooler-requests-fault-spec", .{ "cooler-requests-fault", "test-cooler-requests", "test-cooler" }, "cooler-load"));

    const none = [3]?[]const u8{ null, null, null };
    const default_runs: TestRuns = .{ .b = undefined, .log = null, .fixture_cut = false, .skip = &.{}, .only = &.{} };
    try std.testing.expect(default_runs.isSelected("test-host", none));
    const skipped_host: TestRuns = .{ .b = undefined, .log = null, .fixture_cut = false, .skip = &.{"test-host"}, .only = &.{} };
    try std.testing.expect(!skipped_host.isSelected("test-host", none));
    try std.testing.expect(skipped_host.isSelected("test-qwen", none));
    const only_qwen: TestRuns = .{ .b = undefined, .log = null, .fixture_cut = false, .skip = &.{}, .only = &.{"test-qwen"} };
    try std.testing.expect(!only_qwen.isSelected("test-host-text", .{ "test-host", null, null }));
    try std.testing.expect(only_qwen.isSelected("test-qwen-core", .{ null, "test-qwen", null }));
    const skipped_host_group: TestRuns = .{ .b = undefined, .log = null, .fixture_cut = false, .skip = &.{"test-host"}, .only = &.{} };
    try std.testing.expect(!skipped_host_group.isSelected("test-host-text", .{ "test-host", null, null }));
    try std.testing.expect(!skipped_host_group.isSelected("test-host-bills", .{ "test-host", null, null }));
    try std.testing.expect(skipped_host_group.isSelected("test-qwen-core", .{ null, "test-qwen", null }));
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

test "domainScopedArch scopes arch-owned domains only when global -Darchs is unset" {
    try std.testing.expectEqualStrings("dsv41", domainScopedArch(&.{}, "dsv41").?);
    try std.testing.expect(domainScopedArch(&.{}, null) == null);
    try std.testing.expect(domainScopedArch(&.{"qwen4"}, "dsv41") == null);
    try std.testing.expect(domainScopedArch(&.{ "qwen4", "dsv41" }, "dsv41") == null);
    for (test_domains) |d| {
        const expected: ?[]const u8 = if (std.mem.eql(u8, d.name, "deepseek"))
            "dsv41"
        else if (std.mem.eql(u8, d.name, "qwen"))
            "qwen4"
        else if (std.mem.eql(u8, d.name, "glm"))
            "glm5"
        else if (std.mem.eql(u8, d.name, "mimo"))
            "mimo2"
        else if (std.mem.eql(u8, d.name, "hy4"))
            "hy4flash"
        else if (std.mem.eql(u8, d.name, "step5"))
            "step5"
        else
            null;
        if (expected) |want| {
            try std.testing.expectEqualStrings(want, d.scoped_arch.?);
        } else {
            try std.testing.expect(d.scoped_arch == null);
        }
    }
}

test "foreignNeedArch rejects cross-arch needArchs calls in scoped domains while ignoring comments" {
    try std.testing.expect(foreignNeedArch("try test_note.needArchs(&.{\"dsv41\"});\n", "dsv41") == null);
    try std.testing.expect(foreignNeedArch("// try test_note.needArchs(&.{\"qwen4\"});\n", "dsv41") == null);
    try std.testing.expectEqualStrings("qwen4", foreignNeedArch("try test_note.needArchs(&.{\"qwen4\"});\n", "dsv41").?);
    try std.testing.expectEqualStrings("glm5", foreignNeedArch("try test_note.needArchs(&.{ \"qwen4\", \"glm5\" });\n", "qwen4").?);
}

test "parseBrewOptLinkVersion parses Homebrew Cellar symlink targets and revision suffixes" {
    const v1 = parseBrewOptLinkVersion("../Cellar/webp/1.6.0").?;
    try std.testing.expectEqual(@as(usize, 1), v1.major);
    try std.testing.expectEqual(@as(usize, 6), v1.minor);
    try std.testing.expectEqual(@as(usize, 0), v1.patch);
    const v2 = parseBrewOptLinkVersion("../Cellar/webp/1.6.2_3/").?;
    try std.testing.expectEqual(@as(usize, 1), v2.major);
    try std.testing.expectEqual(@as(usize, 6), v2.minor);
    try std.testing.expectEqual(@as(usize, 2), v2.patch);
    try std.testing.expect(parseBrewOptLinkVersion("../Cellar/webp/HEAD-abc123") == null);
    try std.testing.expect(parseBrewVersion("not-a-version") == null);
}

test "wave-1 long-pole steps balance pso/gpu lanes and fit within the 72 GiB M5 Max budget with -Dfixture-cut=true" {
    // Host buckets are ungated so `zig build test-host` never triggers `lint_step`; count their RSS in wave 1.
    var wave1_gib: u64 = host_buckets.len * host_run_gib;
    var wave1_count: usize = 0;
    var wave1_pso: usize = 0;
    var wave1_gpu: usize = 0;
    for (test_domains) |d| {
        if (d.steps.len == 0) {
            if (d.weight >= long_pole_min_weight) {
                wave1_gib += if (d.cut) cut_run_gib else d.run_gib;
                wave1_count += 1;
                if (d.lane == .pso) wave1_pso += 1 else if (d.lane == .gpu) wave1_gpu += 1;
            }
        } else for (d.steps) |s| {
            if (s.weight >= long_pole_min_weight) {
                const holds_cut = s.holds_cut orelse d.cut;
                wave1_gib += if (holds_cut) cut_run_gib else (s.run_gib orelse d.run_gib);
                wave1_count += 1;
                const lane = s.lane orelse d.lane;
                if (lane == .pso) wave1_pso += 1 else if (lane == .gpu) wave1_gpu += 1;
            }
        }
    }
    for (alone_tests) |t| {
        const domain = test_domains[domainOf(t.file).?];
        const holds_cut = t.holds_cut orelse domain.cut;
        const w = t.weight orelse if (holds_cut) @as(u16, 12) else @as(u16, 1);
        if (w >= long_pole_min_weight) {
            const gib_req = if (holds_cut) cut_run_gib else (t.run_gib orelse alone_run_gib);
            wave1_gib += gib_req;
            wave1_count += 1;
            if (t.lane == .pso) wave1_pso += 1 else if (t.lane == .gpu) wave1_gpu += 1;
        }
    }
    for (exl3_test_bins) |a| {
        if (a.steps.len == 0) {
            if (a.weight >= long_pole_min_weight) {
                wave1_gib += if (a.cut) cut_run_gib else a.run_gib;
                wave1_count += 1;
                if (a.lane == .pso) wave1_pso += 1 else if (a.lane == .gpu) wave1_gpu += 1;
            }
        } else for (a.steps) |s| {
            if (s.weight >= long_pole_min_weight) {
                const holds_cut = s.holds_cut orelse a.cut;
                wave1_gib += if (holds_cut) cut_run_gib else (s.run_gib orelse a.run_gib);
                wave1_count += 1;
                const lane = s.lane orelse a.lane;
                if (lane == .pso) wave1_pso += 1 else if (lane == .gpu) wave1_gpu += 1;
            }
        }
    }
    try std.testing.expect(wave1_count >= 10);
    try std.testing.expect(wave1_gib <= 72);
    try std.testing.expect(wave1_pso >= 4 and wave1_pso <= 6);
    try std.testing.expect(wave1_gpu >= 4 and wave1_gpu <= 6);
    try std.testing.expect(wave1_pso + wave1_gpu <= 12);
}

test "resolveSlotCaps maps profiles, single-step auto bypass, and explicit overrides" {
    try std.testing.expectEqual(SlotCaps{ .gpu = 12, .pso = 6 }, resolveSlotCaps(.auto, null, null, false));
    try std.testing.expectEqual(SlotCaps{ .gpu = 0, .pso = 0 }, resolveSlotCaps(.auto, null, null, true));
    try std.testing.expectEqual(SlotCaps{ .gpu = 4, .pso = 2 }, resolveSlotCaps(.@"32g", null, null, false));
    try std.testing.expectEqual(SlotCaps{ .gpu = 12, .pso = 6 }, resolveSlotCaps(.@"80g", null, null, true));
    try std.testing.expectEqual(SlotCaps{ .gpu = 20, .pso = 8 }, resolveSlotCaps(.@"200g", null, null, false));
    try std.testing.expectEqual(SlotCaps{ .gpu = 20, .pso = 8 }, resolveSlotCaps(.@"200g", null, null, true));
    try std.testing.expectEqual(SlotCaps{ .gpu = 0, .pso = 0 }, resolveSlotCaps(.off, null, null, false));
    try std.testing.expectEqual(SlotCaps{ .gpu = 16, .pso = 8 }, resolveSlotCaps(.@"200g", 16, null, false));
    try std.testing.expectEqual(SlotCaps{ .gpu = 12, .pso = 0 }, resolveSlotCaps(.@"80g", null, 0, false));
    try std.testing.expectEqual(SlotCaps{ .gpu = 4, .pso = 2 }, resolveSlotCaps(.auto, 4, 2, true));
    try std.testing.expectEqual(SlotCaps{ .gpu = 4, .pso = 0 }, resolveSlotCaps(.auto, 4, null, true));
}

test "resource lanes classify pso and gpu steps accurately across domains, alone_tests, and exl3" {
    for (alone_tests) |t| try std.testing.expectEqual(Lane.pso, t.lane);
    for (test_domains) |d| {
        const expected_domain: Lane = if (std.mem.eql(u8, d.name, "cooler") or
            std.mem.eql(u8, d.name, "cooler-requests") or
            std.mem.eql(u8, d.name, "kernels")) .pso else .gpu;
        try std.testing.expectEqual(expected_domain, d.lane);
        for (d.steps) |s| {
            const lane = s.lane orelse d.lane;
            if (std.mem.eql(u8, s.name, "cooler-prefill-bill")) {
                try std.testing.expectEqual(Lane.gpu, lane);
            } else {
                try std.testing.expectEqual(expected_domain, lane);
            }
        }
    }
    for (exl3_test_bins) |a| {
        if (std.mem.eql(u8, a.area, "trunk")) {
            try std.testing.expectEqual(Lane.gpu, a.lane);
        } else {
            try std.testing.expectEqual(Lane.pso, a.lane);
            if (std.mem.eql(u8, a.area, "format")) try std.testing.expect(a.weight >= 20);
        }
    }
}

/// Every test binary runs under sushi's runner: std's, plus the check after each test that the engine is at rest.
fn testRunner(b: *std.Build) std.Build.Step.Compile.TestRunner {
    return .{ .path = b.path("scripts/test_runner.zig"), .mode = .server };
}
