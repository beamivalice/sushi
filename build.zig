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
    // macOS 26.2 deployment target is required by our Metal NAX (M5) kernels.
    // macOS 26.2 on aarch64 requires Apple Silicon (M1+), so default to apple_m1
    // (ARMv8.4-A + LSE atomics, FP16, dotprod, Apple scheduling) instead of generic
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
    const units_opt = b.option(bool, "units", "Compile host_http, host_cli_ops, mcp, server_api, engine, text_chat, engram, media, cooler, trellis, per-arch, and bento as separate parallel compilation units") orelse (target.result.os.tag == .macos);
    const no_metallib = b.option(bool, "no-metallib", "Skip compiling/installing sushi.metallib on `sushi` and `engine-dylib` (reuses primary build's sushi.metallib)") orelse false;

    const macos_sdk = deps.resolveMacosSdk(b, target);
    const macos_sdk_frameworks: ?[]const u8 = if (macos_sdk) |sdk| b.fmt("{s}/System/Library/Frameworks", .{sdk}) else null;

    if (target.result.os.tag == .macos) {
        // Zero MLX and pure Zig src/webp/: no MLX stage or Homebrew deps required.
    }
    if (builtin.os.tag != .macos) return;

    // Version: SemVer, build.zig.zon's `.version` unless the release workflow
    // passes the tag's version (release.sh checks the two agree).
    const version = b.option([]const u8, "version", "SemVer version string (default: build.zig.zon)") orelse @import("build.zig.zon").version;
    _ = std.SemanticVersion.parse(version) catch {
        std.debug.print("[sushi] -Dversion={s} is not a SemVer version (MAJOR.MINOR.PATCH[-pre])\n", .{version});
        std.process.exit(1);
    };

    const folders = deps.srcFolders(b);
    const build_roots = deps.archBuildRoots(b, folders);
    const tool = deps.toolRoot(b, build_roots);
    // Standalone `-Dtool=<name>` builds compile `src/tool_root.zig` directly (no host/engine/arch split).
    const units = if (tool != null) false else units_opt;
    const git_sha = b.option([]const u8, "git-sha", "Engine build id for the round-cost table: a release sha stands for the executable bytes, which are then not hashed; the metallib fingerprint is always mixed in") orelse "";
    const archs = archList(b);
    const opts_cfg: BuildOptionsConfig = .{
        .tool = tool orelse "",
        .units = units,
    };
    const test_opts_cfg: BuildOptionsConfig = .{
        .tool = tool orelse "",
        .units = false,
    };
    const build_options = addBuildOptions(b, opts_cfg, archs, false, false, false);
    const test_options_mod = addBuildOptions(b, test_opts_cfg, archs, false, true, true).createModule();
    test_options_mod.strip = strip;
    const ubench_options = addBuildOptions(b, test_opts_cfg, archs, false, true, false);
    const git_describe = b.option([]const u8, "git-describe", "Build-time git describe string for --version (default: git describe --tags --always --dirty)") orelse deps.readGitDescribe(b);

    // Keep `.version`, `.git_describe`, and `.git_sha` in a dedicated options module attached
    // ONLY to thin link roots (`exe`, `engine_dylib_root`, `bento_main`) and monolithic/test roots
    // (`test-host-core`, `test-server`) so bumping `.version`, clean/dirty `git_describe` flips, or
    // passing `-Dgit-sha` never taints any shared `.o` unit (`host.o`, `server_api.o`, engine, cooler, arch).
    const version_options = b.addOptions();
    version_options.addOption([]const u8, "version", version);
    version_options.addOption([]const u8, "git_describe", git_describe);
    version_options.addOption([]const u8, "git_sha", git_sha);
    const version_options_mod = version_options.createModule();
    version_options_mod.strip = strip;

    const host_options_mod = addBuildOptions(b, test_opts_cfg, archs, true, false, true).createModule();
    host_options_mod.strip = strip;
    const build_options_mod = build_options.createModule();
    build_options_mod.strip = strip;

    // Deterministic fail-closed per-arch engine digests in a dedicated options module so non-engine
    // edits (WebUI, MCP, HTTP, CLI, chat/templates, tests) preserve `.same` pipeline manifest hits
    // and never trigger recompilation of `pipeline_manifest` / `cooler_pipelines`.
    const engine_tree = engine_digest.scan(b);
    const ship_engine_digest_mod = engine_digest.addOptionsModule(b, &engine_tree, .{
        .host_tier = false,
        .include_test_kernels = false,
    }, strip);
    const test_engine_digest_mod = engine_digest.addOptionsModule(b, &engine_tree, .{
        .host_tier = false,
        .include_test_kernels = true,
    }, strip);
    const host_engine_digest_mod = engine_digest.addOptionsModule(b, &engine_tree, .{
        .host_tier = true,
        .include_test_kernels = false,
    }, strip);

    const stb_mod = addCHeaderModule(b, b.path("lib/stb_image.h"), b.path("lib"), target, optimize, strip);
    const webp_obj = addWebpObject(b, target, optimize, strip);
    const webp_abi_mod = addWebpAbiModule(b, target, optimize, strip);
    const native_shims = addNativeShims(b, target, optimize, strip, macos_sdk, macos_sdk_frameworks);
    const device_mod = addDeviceModule(b, target, optimize, strip);
    const trellis_spec_mod = addTrellisSpecModule(b, target, optimize, strip);
    const mxfp8_mod = addMxfp8Module(b, target, optimize, strip);
    const webui_mod = webui_gen.addWebuiModule(b, target, optimize, strip);
    const tp_shim_mod = native_shims.tp.mod;

    const bento_has_folders = hasFolder(folders, "qwen4") and hasFolder(folders, "dsv41");
    const shared_units_cfg: SharedUnitsCfg = .{
        .target = target,
        .optimize = optimize,
        .strip = strip,
        .folders = folders,
        .archs = archs,
        .build_bento = bento_has_folders,
        .webui_mod = webui_mod,
        .stb_mod = stb_mod,
        .webp_mod = webp_abi_mod,
        .device_mod = device_mod,
        .trellis_spec_mod = trellis_spec_mod,
        .mxfp8_mod = mxfp8_mod,
        .tp_shim_mod = tp_shim_mod,
        .macos_sdk = macos_sdk,
    };
    const shared_units: ?SharedUnits = if (units)
        addSharedUnits(b, shared_units_cfg)
    else
        null;
    const test_shared_units: ?TestSharedUnits = if (units)
        addTestSharedUnits(b, shared_units_cfg, archs)
    else
        null;
    const trellis_sources_mod = addTrellisSourcesModule(
        b,
        if (shared_units) |su| su.unit_opts_mod else build_options_mod,
        device_mod,
        trellis_spec_mod,
        target,
        optimize,
        strip,
    );

    const serve_imports: []const std.Build.Module.Import = &.{
        .{ .name = "build_options", .module = build_options_mod },
        .{ .name = "engine_digest", .module = ship_engine_digest_mod },
        .{ .name = "version_options", .module = version_options_mod },
        .{ .name = "webui_generated", .module = webui_mod },
        .{ .name = "stb", .module = stb_mod },
        .{ .name = "webp", .module = webp_abi_mod },
        .{ .name = "sushi_device", .module = device_mod },
        .{ .name = "sushi_trellis_spec", .module = trellis_spec_mod },
        .{ .name = "sushi_mxfp8", .module = mxfp8_mod },
    };

    const metallib_resolve_obj: ?*std.Build.Step.Compile = if (units) blk: {
        const mr_mod = b.createModule(.{
            .root_source_file = b.path("src/metallib_resolve_unit.zig"),
            .target = target,
            .optimize = optimize,
            .strip = strip,
            .link_libc = true,
            .imports = &.{
                .{ .name = "build_options", .module = shared_units.?.unit_opts_mod },
                .{ .name = "sushi_device", .module = device_mod },
                .{ .name = "sushi_trellis_sources", .module = trellis_sources_mod },
            },
        });
        break :blk b.addObject(.{ .name = "metallib_resolve", .root_module = mr_mod });
    } else null;

    // Production (`test_seams = false`) metallib resolver with test/ubench kernels for `sushi-ubench`.
    const metallib_resolve_ubench_obj: ?*std.Build.Step.Compile = if (units) blk: {
        const mr_ub_opts = b.addOptions();
        mr_ub_opts.addOption([]const []const u8, "archs", archs);
        mr_ub_opts.addOption(bool, "host_tier", false);
        mr_ub_opts.addOption(bool, "metallib_codegen", false);
        mr_ub_opts.addOption(bool, "include_test_kernels", true);
        mr_ub_opts.addOption(bool, "test_seams", false);
        mr_ub_opts.addOption(bool, "units", true);
        const mr_ub_opts_mod = mr_ub_opts.createModule();
        mr_ub_opts_mod.strip = strip;
        const mr_ub_mod = b.createModule(.{
            .root_source_file = b.path("src/metallib_resolve_unit.zig"),
            .target = target,
            .optimize = optimize,
            .strip = strip,
            .link_libc = true,
            .imports = &.{
                .{ .name = "build_options", .module = mr_ub_opts_mod },
                .{ .name = "sushi_device", .module = device_mod },
                .{ .name = "sushi_trellis_sources", .module = trellis_sources_mod },
            },
        });
        break :blk b.addObject(.{ .name = "metallib_resolve_ubench", .root_module = mr_ub_mod });
    } else null;

    const units_step = b.step("units", "Compile host_http, host_net_tls, host_cli_ops, mcp, server_api_infer, server_api_admin, scheduler, model_load_billing, trunk_kld, text_chat, engram, media, kv_cache_io, expert_io_tp, cooler, trellis, per-arch, bento, and metallib_resolve `.o` units (-Dunits=true) without linking");
    if (shared_units) |su| {
        installSharedUnits(b, units_step, su);
        if (metallib_resolve_obj) |mr| {
            units_step.dependOn(&b.addInstallFile(mr.getEmittedBin(), "units/metallib_resolve.o").step);
        }
    } else {
        units_step.dependOn(&b.addFail("pass -Dunits=true to build standalone unit objects").step);
    }

    const units_budget_step = b.step("units-budget", "Verify per-unit __text <= 1.35 MiB and crypto.tls isolation (scripts/unit_text_budget.py)");
    if (shared_units != null) {
        const budget_run = b.addSystemCommand(&.{ "python3", "scripts/unit_text_budget.py", "--max-mib", "1.35", "zig-out/units" });
        budget_run.setCwd(b.path("."));
        budget_run.has_side_effects = true;
        budget_run.step.dependOn(units_step);
        units_budget_step.dependOn(&budget_run.step);
    } else {
        units_budget_step.dependOn(&b.addFail("pass -Dunits=true to run units-budget").step);
    }

    var sushi_link_check_mod: ?*std.Build.Module = null;
    const mod = if (units and tool == null) blk: {
        const link_imports: []const std.Build.Module.Import = &.{
            .{ .name = "build_options", .module = build_options_mod },
            .{ .name = "engine_digest", .module = ship_engine_digest_mod },
            .{ .name = "version_options", .module = version_options_mod },
        };
        sushi_link_check_mod = b.createModule(.{
            .root_source_file = b.path("src/exe.zig"),
            .target = target,
            .optimize = optimize,
            .strip = strip,
            .link_libc = true,
            .imports = link_imports,
        });
        const link_mod = b.createModule(.{
            .root_source_file = b.path("src/exe.zig"),
            .target = target,
            .optimize = optimize,
            .strip = strip,
            .link_libc = true,
            .imports = link_imports,
        });
        attachEngineDeps(b, link_mod, webp_obj, native_shims, target, macos_sdk_frameworks);
        const su = shared_units.?;
        // Longest-pole-first (LPT) unit registration so Zig schedules the 6 heaviest poles onto
        // Apple Silicon's 6 Super cores immediately.
        addSelectedArchObject(link_mod, su.dsv41_forward, archs, "dsv41");
        addSelectedArchObject(link_mod, su.dsv41_kld_aux, archs, "dsv41");
        addSelectedArchObject(link_mod, su.dsv41, archs, "dsv41");
        link_mod.addObject(su.host_http);
        addSelectedArchObject(link_mod, su.qwen4_forward, archs, "qwen4");
        addSelectedArchObject(link_mod, su.qwen4_attn, archs, "qwen4");
        addSelectedArchObject(link_mod, su.qwen4, archs, "qwen4");
        link_mod.addObject(su.server_api_infer);
        link_mod.addObject(su.server_api_admin);
        addSelectedArchObject(link_mod, su.mistral5_forward, archs, "mistral5");
        addSelectedArchObject(link_mod, su.mistral5, archs, "mistral5");
        addSelectedArchObject(link_mod, su.hy4flash_forward, archs, "hy4flash");
        addSelectedArchObject(link_mod, su.hy4flash_aux, archs, "hy4flash");
        addSelectedArchObject(link_mod, su.hy4flash, archs, "hy4flash");
        link_mod.addObject(su.model_load_billing);
        link_mod.addObject(su.scheduler);
        link_mod.addObject(su.host_cli_ops);
        link_mod.addObject(su.host_net_tls);
        link_mod.addObject(su.trunk_kld);
        link_mod.addObject(su.text_chat);
        link_mod.addObject(su.mcp);
        link_mod.addObject(su.cooler);
        link_mod.addObject(su.trellis);
        link_mod.addObject(su.kv_cache_io);
        link_mod.addObject(su.expert_io_tp);
        link_mod.addObject(su.engram);
        link_mod.addObject(su.media);
        link_mod.addObject(su.shared_cells);
        link_mod.addObject(metallib_resolve_obj.?);
        break :blk link_mod;
    } else blk: {
        const m = b.createModule(.{
            .root_source_file = b.path(if (tool != null) "src/tool_root.zig" else "src/main_mono.zig"),
            .target = target,
            .optimize = optimize,
            .strip = strip,
            .imports = serve_imports,
        });
        m.addImport("module_root", m);
        attachEngineDeps(b, m, webp_obj, native_shims, target, macos_sdk_frameworks);
        _ = if (shared_units != null)
            addTrellisClientModule(b, m, device_mod, trellis_spec_mod, target, optimize, strip)
        else
            addTrellisModule(b, m, device_mod, trellis_spec_mod, target, optimize, strip);
        if (shared_units) |su| {
            m.addObject(su.cooler);
            m.addObject(su.trellis);
        }
        break :blk m;
    };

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

    const install_exe = b.addInstallArtifact(exe, .{});
    b.getInstallStep().dependOn(&install_exe.step);

    const sushi_step = b.step("sushi", "Compile and install zig-out/bin/sushi and zig-out/lib/sushi.metallib (omits bento and sushibar)");
    sushi_step.dependOn(&install_exe.step);
    if (!no_metallib) {
        sushi_step.dependOn(&install_metallib.step);
        sushi_step.dependOn(&install_manifest.step);
    }

    const sushibar_mod = sushibarModule(b, target, optimize, strip, macos_sdk_frameworks);
    b.installArtifact(b.addExecutable(.{ .name = "sushibar", .root_module = sushibar_mod }));

    // `zig build check`: semantic analysis / type-check with `-fno-emit-bin` (no LLVM codegen).
    // Mirror Compile steps share the exact `root_module` without `installArtifact` or `getEmittedBin`.
    const check_step = b.step("check", "Type-check sushi, bento, sushibar, gen-metallib, litegpu-test, and host tests (-fno-emit-bin, no LLVM codegen)");
    if (shared_units) |su| {
        addSharedUnitsCheck(b, check_step, su);
        if (metallib_resolve_obj) |mr| {
            check_step.dependOn(&b.addObject(.{ .name = "metallib_resolve", .root_module = mr.root_module }).step);
        }
        if (sushi_link_check_mod) |lm| {
            check_step.dependOn(&b.addExecutable(.{ .name = "sushi-link", .root_module = lm }).step);
        }
    } else {
        check_step.dependOn(&b.addExecutable(.{ .name = "sushi", .root_module = mod }).step);
    }
    check_step.dependOn(&b.addExecutable(.{ .name = "sushibar", .root_module = sushibar_mod }).step);
    check_step.dependOn(&b.addExecutable(.{ .name = "gen-metallib", .root_module = sushi_metallibs.gen_exe.root_module }).step);

    // mlx-serve's engine table (`src/engine_dylib.zig`): the serve path of `sushi`, linking no MLX.
    const engine_step = b.step("engine-dylib", "Compile and install zig-out/lib/libsushi_engine.dylib (zero-MLX engine) and zig-out/lib/sushi.metallib");
    {
        const engine_mod = if (shared_units) |su| blk: {
            const dylib_imports: []const std.Build.Module.Import = &.{
                .{ .name = "build_options", .module = build_options_mod },
                .{ .name = "engine_digest", .module = ship_engine_digest_mod },
                .{ .name = "version_options", .module = version_options_mod },
            };
            const dylib_check_mod = b.createModule(.{
                .root_source_file = b.path("src/engine_dylib_root.zig"),
                .target = target,
                .optimize = optimize,
                .strip = strip,
                .link_libc = true,
                .imports = dylib_imports,
            });
            check_step.dependOn(&b.addObject(.{ .name = "engine-dylib-link", .root_module = dylib_check_mod }).step);

            const m = b.createModule(.{
                .root_source_file = b.path("src/engine_dylib_root.zig"),
                .target = target,
                .optimize = optimize,
                .strip = strip,
                .link_libc = true,
                .imports = dylib_imports,
            });
            attachEngineDeps(b, m, webp_obj, native_shims, target, macos_sdk_frameworks);
            addSelectedArchObject(m, su.dsv41_forward, archs, "dsv41");
            addSelectedArchObject(m, su.dsv41_kld_aux, archs, "dsv41");
            addSelectedArchObject(m, su.dsv41, archs, "dsv41");
            m.addObject(su.host_http);
            addSelectedArchObject(m, su.qwen4_forward, archs, "qwen4");
            addSelectedArchObject(m, su.qwen4_attn, archs, "qwen4");
            addSelectedArchObject(m, su.qwen4, archs, "qwen4");
            addSelectedArchObject(m, su.mistral5_forward, archs, "mistral5");
            addSelectedArchObject(m, su.mistral5, archs, "mistral5");
            addSelectedArchObject(m, su.hy4flash_forward, archs, "hy4flash");
            addSelectedArchObject(m, su.hy4flash_aux, archs, "hy4flash");
            addSelectedArchObject(m, su.hy4flash, archs, "hy4flash");
            m.addObject(su.scheduler);
            m.addObject(su.model_load_billing);
            m.addObject(su.trunk_kld);
            m.addObject(su.text_chat);
            m.addObject(su.cooler);
            m.addObject(su.trellis);
            m.addObject(su.kv_cache_io);
            m.addObject(su.expert_io_tp);
            m.addObject(su.engram);
            m.addObject(su.media);
            m.addObject(su.shared_cells);
            m.addObject(metallib_resolve_obj.?);
            break :blk m;
        } else blk: {
            const m = b.createModule(.{ .root_source_file = b.path("src/engine_dylib_mono.zig"), .target = target, .optimize = optimize, .strip = strip, .imports = serve_imports });
            m.addImport("module_root", m);
            attachEngineDeps(b, m, webp_obj, native_shims, target, macos_sdk_frameworks);
            _ = addTrellisModule(b, m, device_mod, trellis_spec_mod, target, optimize, strip);
            break :blk m;
        };
        const engine_lib = b.addLibrary(.{ .linkage = .dynamic, .name = "sushi_engine", .root_module = engine_mod });
        engine_lib.headerpad_max_install_names = true;
        engine_step.dependOn(&b.addInstallArtifact(engine_lib, .{}).step);
        if (!no_metallib) {
            engine_step.dependOn(&install_metallib.step);
            engine_step.dependOn(&install_manifest.step);
        }
    }

    const bento_step = b.step("bento", "Compile and install zig-out/bin/bento (standalone zero-MLX converter) and zig-out/lib/sushi.metallib");
    const bento_archs_ok = bentoArchsSelected(archs);
    if (!bento_has_folders) {
        bento_step.dependOn(&b.addFail("bento requires src/qwen4 and src/dsv41").step);
    } else if (!bento_archs_ok) {
        bento_step.dependOn(&b.addFail("bento requires -Darchs to be unset or include qwen4 and dsv41 (sushi.metallib must include their kernels)").step);
    } else {
        // Scope `bento`'s engine digest to the cooler pipeline arches it actually links (`qwen4`,
        // `dsv41`) so edits to unlinked arches (e.g. `hy4flash`, `mistral5`) do not rebuild `bento`.
        const bento_engine_digest_mod = engine_digest.addOptionsModuleForArches(b, &engine_tree, .{
            .host_tier = false,
            .include_test_kernels = false,
        }, strip, &.{ "qwen4", "dsv41" });
        const bento_res = addBento(
            b,
            opts_cfg,
            archs,
            bento_engine_digest_mod,
            version_options_mod,
            device_mod,
            trellis_spec_mod,
            mxfp8_mod,
            native_shims,
            shared_units,
            metallib_resolve_obj,
            target,
            optimize,
            strip,
            macos_sdk,
            macos_sdk_frameworks,
        );
        check_step.dependOn(&b.addExecutable(.{ .name = "bento", .root_module = bento_res.check_mod }).step);
        const install_bento = b.addInstallArtifact(bento_res.exe, .{});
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

    // Unit tests — each Cooler domain compiles its own `src/tests*.zig` root so Zig's AstGen import scan
    // stays scoped to that domain, keeping all other domain binaries cache-warm across single-domain edits.
    // Under `-Dunits=true`, all test binaries link a single shared `*_test.o` unit set (`test_seams = true`)
    // while keeping any domain whose inline `test "..."` blocks they exercise compiled locally.
    const test_env: TestEnv = .{
        .b = b,
        .target = target,
        .optimize = optimize,
        .strip = strip,
        .macos_sdk_frameworks = macos_sdk_frameworks,
        .opts_cfg = test_opts_cfg,
        .archs = archs,
        .build_options_mod = test_options_mod,
        .engine_digest_mod = test_engine_digest_mod,
        .version_options_mod = version_options_mod,
        .webui_mod = webui_mod,
        .stb_mod = stb_mod,
        .webp_mod = webp_abi_mod,
        .webp_obj = webp_obj,
        .native_shims = native_shims,
        .device_mod = device_mod,
        .trellis_spec_mod = trellis_spec_mod,
        .mxfp8_mod = mxfp8_mod,
        .test_shared_units = test_shared_units,
    };
    const trellis_test_mod = makeTestModule(
        test_env,
        "src/tests_trellis_host.zig",
        false,
        false,
        false,
        null,
        .{
            .trellis = true,
            .kv_cache_io = true,
            .expert_io_tp = true,
            .scheduler = true,
            .model_load_billing = true,
            .trunk_kld = true,
            .link_archs = false,
            .link_engram = false,
            .link_media = false,
            .link_kv_cache_io = false,
            .link_expert_io_tp = false,
            .link_scheduler = false,
            .link_model_load_billing = false,
            .link_trunk_kld = false,
            .link_text_chat = false,
            .link_trellis = false,
        },
        false,
    ).trellis;
    const bento_ok = bento_has_folders and bento_archs_ok;
    const encoder_mod: ?*std.Build.Module = if (bento_ok)
        makeTestModule(test_env, "src/tests_bento_host.zig", false, false, true, null, .{ .bento_codecs = true }, false).bento.?
    else
        null;

    const test_filter = b.option([]const []const u8, "test-filter", "Only run tests whose name contains this substring (repeat for several)");
    const test_model = b.option(tp.TestModel, "model", "Make one model folder's test step (qwen4: test-qwen, dsv41: test-deepseek, mistral5: test-mistral5, hy4flash: test-hy4) and every shared step, which `zig build test` all runs (-Dtest-step=<step> runs one alone); or only the trellis or encoder module's");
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
    const TestBuildItem = struct { step: *std.Build.Step, compile: ?*std.Build.Step = null, is_gpu: bool = false, priority: u16 };
    var test_build_items: std.ArrayList(TestBuildItem) = .empty;
    test_build_items.append(b.allocator, .{ .step = &install_metallib.step, .priority = 90 }) catch @panic("OOM");
    const test_step = b.step("test", "Run unit tests");
    const test_host_step = b.step("test-host", "Run the unit tests that link no MLX");
    const lint_step = addLint(b, target, strip_opt);
    test_step.dependOn(lint_step);
    test_host_step.dependOn(lint_step);
    const count_guard = addCountGuard(b, target);

    // Keep GPU tests out of the host binary even when the runtime filter is broad.
    const cpu_filters = [_][]const u8{ "test.pair_kernel:", "test.hessians_cpu:", "test.metal_search_cpu:", "test.convert: nonfinite Hessian", "test.dsv41 fisher resume key", "test.dsv41 fisher combo", "test.dsv41 fisher prewarm", "test.cli dsv41 embed-bits", "test.dsv41 embed-bits", "test.convert: Fisher Scaler", "test.fisher:", "test.cli dsv41 fisher", "test.driver fisher resume key", "test.tune_host:", "test.tune_cli:", "test.tune_m5_cpu", "test.tune_metal_common:", "test.source:", "test.convert cli:", "test.bento pair1 i8", "test.pair1 window 18 CLI", "test.pair1 window auto", "test.M5 PAIR1 CLI", "test.M5 PAIR1 CPU rate table", "test.M5 PAIR1 CPU dead banks", "test.M5 hybrid probe projection", "test.hy4_vision_fast8:", "test.hy4_engram_i8:", "test.hy4_bento:" };
    if (encoder_mod) |enc_mod| {
        const encoder_host_name = "test-host-encoder";
        runs.registerKnown(encoder_host_name, .{ "test-host", null, null });
        const run_encoder_host = if (test_filter) |u| tp.filesMatchUserFilter(
            b,
            "src/bento",
            &.{ "root", "cli", "core/fisher", "core/source", "codecs/affine", "codecs/gpu_factor", "codecs/metal_ops", "codecs/metal_search", "codecs/pair_kernel", "pipeline/convert", "pipeline/hessians", "arch/dsv41", "arch/hy4", "arch/hy4_vision_fast8", "arch/hy4_engram_i8", "arch/mistral5_stq_pack", "arch/mistral5_stq_probe", "arch/qwen4", "tune/tune_dp", "tune/tune_dsv41", "tune/tune_export", "tune/tune_m5_ops", "tune/tune_metal_common", "tune/tune_mistral5", "tune/tune_nax", "tune/tune_ops", "tune/tune_optim", "tune/tune_plan", "tune/tune_trainer", "tune/tune_types" },
            b.fmt("*{s}", .{std.mem.join(b.allocator, "\n*", &cpu_filters) catch @panic("OOM")}),
            u,
        ) else true;
        if (run_encoder_host and runs.isSelected(encoder_host_name, .{ "test-host", null, null })) {
            const encoder_host = b.addTest(.{
                .name = encoder_host_name,
                .root_module = enc_mod,
                .filters = &cpu_filters,
                .test_runner = testRunnerFor(b, test_shared_units != null),
                .max_rss = (if (test_shared_units != null) @as(u64, 4) else @as(u64, 12)) * tp.gib,
            });
            check_step.dependOn(&b.addTest(.{
                .name = encoder_host_name,
                .root_module = enc_mod,
                .filters = &cpu_filters,
                .test_runner = testRunnerFor(b, test_shared_units != null),
            }).step);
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
    }

    const all_host_paths = tp.allHostPaths(b, folders);
    for (tp.host_buckets) |bucket| {
        const bucket_paths = tp.hostBucketPaths(b, bucket, folders, archs);
        const sel = tp.buildHostSelection(b, bucket, bucket_paths, folders, archs);
        if (sel.filters.len == 0) continue;
        runs.registerKnown(bucket.name, .{ "test-host", null, null });
        if (test_filter) |u| {
            if (!tp.hostBucketMatchesUserFilter(b, bucket, bucket_paths, sel.select, u, folders, archs)) continue;
        }
        const use_host_shared = bucket.needs_engine_deps and test_shared_units != null;
        const host_local_shared_cells = bucket.has_arch_bills or std.mem.eql(u8, bucket.name, "test-host-bills");
        const bucket_opts_mod = if (use_host_shared) blk: {
            const o = addBuildOptions(b, .{ .tool = tool orelse "", .units = true }, archs, true, false, true);
            o.addOption(bool, "unit_extern_metallib", true);
            o.addOption(bool, "unit_local_shared_cells", host_local_shared_cells);
            o.addOption(bool, "unit_local_cooler", true);
            o.addOption(bool, "unit_local_trellis", true);
            o.addOption(bool, "unit_local_text_chat", false);
            o.addOption(bool, "unit_local_engram", true);
            o.addOption(bool, "unit_local_media", true);
            o.addOption(bool, "unit_local_kv_cache_io", true);
            o.addOption(bool, "unit_local_expert_io_tp", true);
            o.addOption(bool, "unit_local_bento_codecs", true);
            o.addOption(bool, "unit_local_scheduler", true);
            o.addOption(bool, "unit_local_model_load_billing", true);
            o.addOption(bool, "unit_local_trunk_kld", true);
            o.addOption(bool, "unit_local_host_net_tls", true);
            o.addOption(bool, "unit_local_server_api_infer", true);
            o.addOption(bool, "unit_local_server_api_admin", true);
            o.addOption(bool, "unit_local_host_cli_ops", true);
            o.addOption(bool, "unit_local_mcp", true);
            o.addOption(bool, "unit_local_dsv41", true);
            o.addOption(bool, "unit_local_dsv41_forward", true);
            o.addOption(bool, "unit_local_dsv41_kld_aux", true);
            o.addOption(bool, "unit_local_qwen4", true);
            o.addOption(bool, "unit_local_qwen4_forward", true);
            o.addOption(bool, "unit_local_qwen4_attn", true);
            o.addOption(bool, "unit_local_mistral5", true);
            o.addOption(bool, "unit_local_mistral5_forward", true);
            o.addOption(bool, "unit_local_hy4flash", true);
            o.addOption(bool, "unit_local_hy4flash_forward", true);
            o.addOption(bool, "unit_local_hy4flash_aux", true);
            const om = o.createModule();
            om.strip = strip;
            break :blk om;
        } else host_options_mod;
        const host_mod = b.createModule(.{
            .root_source_file = b.path(bucket.root),
            .target = target,
            .optimize = optimize,
            .strip = strip,
            .imports = &.{
                .{ .name = "build_options", .module = bucket_opts_mod },
                .{ .name = "engine_digest", .module = host_engine_digest_mod },
                .{ .name = "sushi_device", .module = device_mod },
                .{ .name = "sushi_trellis_spec", .module = trellis_spec_mod },
                .{ .name = "sushi_mxfp8", .module = mxfp8_mod },
            },
        });
        host_mod.addImport("module_root", host_mod);
        if (bucket.needs_version) host_mod.addImport("version_options", version_options_mod);
        if (bucket.needs_webui) host_mod.addImport("webui_generated", webui_mod);
        if (bucket.needs_engine_deps) {
            _ = addTrellisModule(b, host_mod, device_mod, trellis_spec_mod, target, optimize, strip);
            host_mod.addImport("stb", stb_mod);
            host_mod.linkLibrary(native_shims.media);
            // Pure-Zig WebP object provides the extern symbols imported via `src/webp/abi.zig`.
            host_mod.linkLibrary(native_shims.volume_space);
            linkVideoFrames(host_mod);
            linkImageIO(host_mod, target);
            host_mod.addImport("webp", webp_abi_mod);
            host_mod.addObject(webp_obj);
            attachTpShim(host_mod, native_shims.tp);
            if (test_shared_units) |tsu| {
                host_mod.addObject(tsu.text_chat);
                if (!host_local_shared_cells) host_mod.addObject(tsu.shared_cells);
                host_mod.addObject(tsu.metallib_resolve);
            }
        }
        linkApple(host_mod, macos_sdk_frameworks);
        const host_runner: std.Build.Step.Compile.TestRunner = if (use_host_shared and host_local_shared_cells)
            .{ .path = b.path("scripts/test_runner_units_local_cells.zig"), .mode = .server }
        else
            testRunnerFor(b, use_host_shared);
        const host_tests = b.addTest(.{
            .name = bucket.name,
            .root_module = host_mod,
            .filters = sel.filters,
            .test_runner = host_runner,
            .max_rss = (if (use_host_shared) bucket.compile_gib else bucket.compile_gib * 2) * tp.gib,
        });
        check_step.dependOn(&b.addTest(.{
            .name = bucket.name,
            .root_module = host_mod,
            .filters = sel.filters,
            .test_runner = host_runner,
        }).step);
        const host_env: []const [2][]const u8 = &.{.{ "SUSHI_TEST_SELECT", sel.select }};
        const run_host_opt = runs.add(host_tests, host_tests.name, host_env, false, bucket.run_gib, false, .cpu, .{ "test-host", null, null });
        if (run_host_opt != null or runs.only.len == 0) {
            test_build_items.append(b.allocator, .{
                .step = &b.addInstallArtifact(host_tests, .{ .dest_dir = .{ .override = .{ .custom = "tests" } } }).step,
                .priority = if (std.mem.eql(u8, bucket.name, "test-host-core") or std.mem.eql(u8, bucket.name, "test-host-bills-arch")) 100 else if (std.mem.eql(u8, bucket.name, "test-host-bills")) 85 else if (std.mem.eql(u8, bucket.name, "test-host-text")) 70 else 40,
            }) catch @panic("OOM");
        }
        if (run_host_opt) |run_host_tests| {
            test_host_step.dependOn(&run_host_tests.step);
            test_step.dependOn(&run_host_tests.step);
            if (test_filter == null) {
                const host_count = countGuard(b, count_guard, host_tests);
                test_host_step.dependOn(host_count);
                test_step.dependOn(host_count);
            }
        }
    }

    // Pure, MLX-free host-tier coverage of `src/trellis/sources/policy.zig` under `zig build test-host`.
    runs.registerKnown("test-trellis-policy-host", .{ "test-host", null, null });
    const run_policy = if (test_filter) |u| tp.fileHasMatchingTest(b, "src/trellis/sources/policy.zig", "policy.", "", u) else true;
    if (run_policy and runs.isSelected("test-trellis-policy-host", .{ "test-host", null, null })) {
        const policy_host_mod = b.createModule(.{
            .root_source_file = b.path("src/trellis/sources/policy.zig"),
            .target = target,
            .optimize = optimize,
            .strip = strip,
            .link_libc = true,
            .imports = &.{
                .{ .name = "build_options", .module = host_options_mod },
                .{ .name = "sushi_device", .module = device_mod },
            },
        });
        linkApple(policy_host_mod, macos_sdk_frameworks);
        const policy_host_tests = b.addTest(.{
            .name = "test-trellis-policy-host",
            .root_module = policy_host_mod,
            .filters = &.{"policy.test."},
            .test_runner = testRunner(b),
            .max_rss = 1 * tp.gib,
        });
        check_step.dependOn(&b.addTest(.{
            .name = "test-trellis-policy-host",
            .root_module = policy_host_mod,
            .filters = &.{"policy.test."},
            .test_runner = testRunner(b),
        }).step);
        const run_policy_host = b.addRunArtifact(policy_host_tests);
        run_policy_host.has_side_effects = true;
        run_policy_host.setName("run test-trellis-policy-host");
        run_policy_host.addArg("--env=SUSHI_TEST_STEP=test-trellis-policy-host");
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
        check_step.dependOn(&b.addTest(.{
            .name = "test-host-device",
            .root_module = device_test_mod,
            .filters = &.{"device.test."},
            .test_runner = testRunner(b),
        }).step);
        const run_device_opt = runs.add(device_tests, device_tests.name, &.{}, false, tp.host_run_gib, false, .cpu, .{ "test-host", null, null });
        if (run_device_opt != null or runs.only.len == 0) {
            test_build_items.append(b.allocator, .{ .step = &b.addInstallArtifact(device_tests, .{ .dest_dir = .{ .override = .{ .custom = "tests" } } }).step, .priority = 5 }) catch @panic("OOM");
        }
        if (run_device_opt) |run_device_tests| {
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
        const run_webp_opt = runs.add(webp_tests, webp_tests.name, &.{}, false, tp.host_run_gib, false, .cpu, .{ "test-host", null, null });
        if (run_webp_opt != null or runs.only.len == 0) {
            test_build_items.append(b.allocator, .{ .step = &b.addInstallArtifact(webp_tests, .{ .dest_dir = .{ .override = .{ .custom = "tests" } } }).step, .priority = 5 }) catch @panic("OOM");
        }
        if (run_webp_opt) |run_webp_tests| {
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
        check_step.dependOn(&b.addTest(.{
            .name = "test-host-mxfp8",
            .root_module = mxfp8_test_mod,
            .filters = &.{"mxfp8.test."},
            .test_runner = testRunner(b),
        }).step);
        const run_mxfp8_opt = runs.add(mxfp8_tests, mxfp8_tests.name, &.{}, false, tp.host_run_gib, false, .cpu, .{ "test-host", null, null });
        if (run_mxfp8_opt != null or runs.only.len == 0) {
            test_build_items.append(b.allocator, .{ .step = &b.addInstallArtifact(mxfp8_tests, .{ .dest_dir = .{ .override = .{ .custom = "tests" } } }).step, .priority = 5 }) catch @panic("OOM");
        }
        if (run_mxfp8_opt) |run_mxfp8_tests| {
            test_host_step.dependOn(&run_mxfp8_tests.step);
            scheduled_runs.append(b.allocator, .{ .run = run_mxfp8_tests, .weight = 1 }) catch @panic("OOM");
            if (test_filter == null) {
                const mxfp8_count = countGuard(b, count_guard, mxfp8_tests);
                test_host_step.dependOn(mxfp8_count);
                count_guards.append(b.allocator, mxfp8_count) catch @panic("OOM");
            }
        }
    }

    if (test_model != .trellis and test_model != .enc) {
        const non_arch_claims = tp.nonArchDomainClaims(b);
        for (tp.test_domains) |d| {
            const files = tp.domainFiles(b, d, all_host_paths, non_arch_claims, archs, test_model);
            const steps = tp.planDomainSteps(b, d, files, test_filter, &runs);
            if (steps.len == 0) continue;

            var filters: std.ArrayList([]const u8) = .empty;
            for (files) |f| filters.append(b.allocator, tp.testPrefix(b, f)) catch @panic("OOM");
            const domain_root = makeTestModule(
                test_env,
                d.root,
                d.needs_version,
                d.needs_webui,
                d.needs_bento,
                tp.domainScopedArch(archs, d.scoped_arch),
                domainLocalUnits(d.name),
                d.needs_bento_dsv41,
            ).root;
            const compile = b.addTest(.{
                .name = b.fmt("test-{s}", .{d.name}),
                .root_module = domain_root,
                .filters = filters.items,
                .test_runner = testRunnerFor(b, test_shared_units != null),
                .max_rss = (if (test_shared_units != null) d.compile_gib else d.compile_gib * 2) * tp.gib,
            });
            if (d.scoped_arch == null) compile.stack_size = 32 * 1024 * 1024;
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
            if (runs_any or runs.only.len == 0) {
                test_build_items.append(b.allocator, .{
                    .step = &b.addInstallArtifact(compile, .{ .dest_dir = .{ .override = .{ .custom = "tests" } } }).step,
                    .compile = &compile.step,
                    .is_gpu = true,
                    .priority = domainBuildPriority(d.name),
                }) catch @panic("OOM");
            }
            if (runs_any) count_guards.append(b.allocator, countGuard(b, count_guard, compile)) catch @panic("OOM");
        }
    }

    if (test_model == null or test_model == .trellis) {
        for (tp.trellis_test_bins) |area| {
            const steps = tp.planTrellisSteps(b, area, test_filter, &runs);
            if (steps.len == 0) continue;
            var filters: std.ArrayList([]const u8) = .empty;
            for (area.files) |stem| filters.append(b.allocator, b.fmt("{s}.test.", .{stem})) catch @panic("OOM");
            const compile = b.addTest(.{
                .name = b.fmt("test-trellis-{s}", .{area.area}),
                .root_module = trellis_test_mod,
                .filters = filters.items,
                .test_runner = testRunnerFor(b, test_shared_units != null),
                .max_rss = (if (test_shared_units != null) area.compile_gib else area.compile_gib * 2) * tp.gib,
            });
            var runs_any = false;
            for (steps) |step| {
                var env: std.ArrayList([2][]const u8) = .empty;
                if (step.select.len > 0) env.append(b.allocator, .{ "SUSHI_TEST_SELECT", step.select }) catch @panic("OOM");
                if (step.env) |kv| env.append(b.allocator, kv) catch @panic("OOM");
                const run_trellis = runs.add(compile, step.name, env.items, step.holds_cut orelse area.cut, step.run_gib orelse area.run_gib, area.metallib, step.lane, .{ step.group, step.domain_group, null }) orelse continue;
                if (area.metallib) {
                    run_trellis.addFileArg2(sushi_metallibs.with_tests, .{ .prefix = "--env=SUSHI_METALLIB=", .make_absolute = true });
                } else {
                    run_trellis.addArg("--env=SUSHI_METALLIB=/dev/null");
                }
                scheduled_runs.append(b.allocator, .{ .run = run_trellis, .weight = step.weight }) catch @panic("OOM");
                runs_any = true;
            }
            if (runs_any or runs.only.len == 0) {
                test_build_items.append(b.allocator, .{
                    .step = &b.addInstallArtifact(compile, .{ .dest_dir = .{ .override = .{ .custom = "tests" } } }).step,
                    .compile = &compile.step,
                    .is_gpu = true,
                    .priority = if (std.mem.eql(u8, area.area, "experts")) 45 else 25,
                }) catch @panic("OOM");
            }
            if (runs_any) count_guards.append(b.allocator, countGuard(b, count_guard, compile)) catch @panic("OOM");
        }
    }

    if (encoder_mod) |enc_mod| {
        if (test_model == null or test_model == .enc) runs.registerKnown("test-encoder", .{ null, null, null });
        const run_encoder = (test_model == null or test_model == .enc) and
            (if (test_filter) |u| tp.bentoMatchesUserFilter(b, u) else true);
        if (run_encoder) {
            const encoder_tests = b.addTest(.{
                .test_runner = testRunnerFor(b, test_shared_units != null),
                .max_rss = (if (test_shared_units != null) @as(u64, 5) else @as(u64, 12)) * tp.gib,
                .name = "test-encoder",
                .root_module = enc_mod,
            });
            encoder_tests.stack_size = 32 * 1024 * 1024;
            const run_enc_opt = runs.add(encoder_tests, encoder_tests.name, &.{}, false, 7, true, .gpu, .{ null, null, null });
            if (run_enc_opt != null or runs.only.len == 0) {
                test_build_items.append(b.allocator, .{
                    .step = &b.addInstallArtifact(encoder_tests, .{ .dest_dir = .{ .override = .{ .custom = "tests" } } }).step,
                    .compile = &encoder_tests.step,
                    .is_gpu = true,
                    .priority = 98,
                }) catch @panic("OOM");
            }
            if (run_enc_opt) |run_enc| {
                run_enc.addFileArg2(sushi_metallibs.with_tests, .{ .prefix = "--env=SUSHI_METALLIB=", .make_absolute = true });
                scheduled_runs.append(b.allocator, .{ .run = run_enc, .weight = 45 }) catch @panic("OOM");
                count_guards.append(b.allocator, countGuard(b, count_guard, encoder_tests)) catch @panic("OOM");
            }
        }
    }

    if (test_model == null) runs.registerKnown("test-sushibar", .{ null, null, null });
    const run_sushibar = test_model == null and
        (if (test_filter) |u| tp.fileHasMatchingTest(b, "src/sushibar_main.zig", "sushibar_main.", "", u) else true);
    if (run_sushibar) {
        const bar_tests = b.addTest(.{
            .test_runner = testRunner(b),
            .max_rss = 1 * tp.gib,
            .name = "test-sushibar",
            .root_module = sushibar_mod,
            .filters = &.{"sushibar_main.test."},
        });
        check_step.dependOn(&b.addTest(.{
            .test_runner = testRunner(b),
            .name = "test-sushibar",
            .root_module = sushibar_mod,
            .filters = &.{"sushibar_main.test."},
        }).step);
        const run_bar_opt = runs.add(bar_tests, bar_tests.name, &.{}, false, 1, false, .cpu, .{ null, null, null });
        if (run_bar_opt != null or runs.only.len == 0) {
            test_build_items.append(b.allocator, .{ .step = &b.addInstallArtifact(bar_tests, .{ .dest_dir = .{ .override = .{ .custom = "tests" } } }).step, .priority = 5 }) catch @panic("OOM");
        }
        if (run_bar_opt) |run_bar| {
            scheduled_runs.append(b.allocator, .{ .run = run_bar, .weight = 1 }) catch @panic("OOM");
            count_guards.append(b.allocator, countGuard(b, count_guard, bar_tests)) catch @panic("OOM");
        }
    }

    // Register `test-build` artifacts longest-pole-first. In unfiltered `-Dunits=true` builds,
    // pair short GPU Wave-2 test compiles 1-to-1 behind Wave-1 GPU poles so the shared `*_test.o`
    // fan-out stays below `std.Io.Threaded`'s `async_limit` (avoiding synchronous `groupAsyncEager`
    // head-of-line blocking of late heavy poles like `test-encoder`) while keeping `test-host`
    // 100% MLX-free and unchained.
    std.mem.sort(TestBuildItem, test_build_items.items, {}, struct {
        fn gt(_: void, a: TestBuildItem, c: TestBuildItem) bool {
            return a.priority > c.priority;
        }
    }.gt);
    const gate_short_steps = test_filter == null and runs.only.len == 0;
    if (gate_short_steps and test_shared_units != null) {
        var gpu_compiles: std.ArrayList(*std.Build.Step) = .empty;
        for (test_build_items.items) |item| {
            if (item.is_gpu) if (item.compile) |c| gpu_compiles.append(b.allocator, c) catch @panic("OOM");
        }
        const wave1_cap: usize = 11;
        if (gpu_compiles.items.len > wave1_cap) {
            for (gpu_compiles.items[wave1_cap..], 0..) |short_step, idx| {
                // Pair longest Wave-2 onto shortest Wave-1 (Graham LPT balance, <= 1 dependant per Wave-1).
                const parent_idx = wave1_cap - 1 - (idx % wave1_cap);
                short_step.dependOn(gpu_compiles.items[parent_idx]);
            }
        }
    }
    for (test_build_items.items) |item| test_build.dependOn(item.step);

    // Register run steps longest-pole-first. Gate short steps behind `lint_step` in unfiltered runs so
    // Wave-1 long poles claim their RSS budget before fast steps fill Zig's LIFO `memory_blocked_steps` stack.
    std.mem.sort(ScheduledRun, scheduled_runs.items, {}, struct {
        fn gt(_: void, a: ScheduledRun, c: ScheduledRun) bool {
            return a.weight > c.weight;
        }
    }.gt);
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
    const ubench_mr = if (optimize == .fast) metallib_resolve_ubench_obj else null;
    const ubench_su = if (optimize == .fast) shared_units else null;
    ubench_step.dependOn(&b.addInstallArtifact(addUbench(b, ubench_options, archs, &engine_tree, ubench_tp_shim, native_shims.volume_space, ubench_su, ubench_mr, target, strip_opt, macos_sdk_frameworks), .{}).step);

    addLiteGpuTest(b, check_step, target, optimize, strip, macos_sdk_frameworks, archs, sushi_metallibs.gen_exe, test_cache);

    addArchSlice(b, target, optimize, strip, build_options);

    addUnitChecks(b, .{
        .target = target,
        .folders = folders,
        .build_bento = bento_has_folders,
        .macos_sdk = macos_sdk,
        .reuse_units = if (units and optimize == .debug and !strip and archs.len == 0) shared_units else null,
        .reuse_metallib_resolve = if (units and optimize == .debug and !strip and archs.len == 0) metallib_resolve_obj else null,
    });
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
    units: bool = false,
};

fn addBuildOptions(
    b: *std.Build,
    cfg: BuildOptionsConfig,
    archs: []const []const u8,
    host_tier: bool,
    include_test_kernels: bool,
    test_seams: bool,
) *std.Build.Step.Options {
    const opts = b.addOptions();
    if (!host_tier) opts.addOption([]const u8, "tool", cfg.tool);
    opts.addOption([]const []const u8, "archs", archs);
    opts.addOption(bool, "host_tier", host_tier);
    opts.addOption(bool, "metallib_codegen", false);
    opts.addOption(bool, "include_test_kernels", include_test_kernels);
    opts.addOption(bool, "test_seams", test_seams);
    opts.addOption(bool, "units", cfg.units);
    return opts;
}

const SharedUnits = struct {
    unit_opts_mod: *std.Build.Module,
    shared_cells: *std.Build.Step.Compile,
    host_http: *std.Build.Step.Compile,
    host_net_tls: *std.Build.Step.Compile,
    host_cli_ops: *std.Build.Step.Compile,
    mcp: *std.Build.Step.Compile,
    server_api_infer: *std.Build.Step.Compile,
    server_api_admin: *std.Build.Step.Compile,
    scheduler: *std.Build.Step.Compile,
    model_load_billing: *std.Build.Step.Compile,
    trunk_kld: *std.Build.Step.Compile,
    text_chat: *std.Build.Step.Compile,
    engram: *std.Build.Step.Compile,
    media: *std.Build.Step.Compile,
    kv_cache_io: *std.Build.Step.Compile,
    expert_io_tp: *std.Build.Step.Compile,
    cooler: *std.Build.Step.Compile,
    trellis: *std.Build.Step.Compile,
    qwen4: ?*std.Build.Step.Compile,
    qwen4_forward: ?*std.Build.Step.Compile,
    qwen4_attn: ?*std.Build.Step.Compile,
    dsv41: ?*std.Build.Step.Compile,
    dsv41_forward: ?*std.Build.Step.Compile,
    dsv41_kld_aux: ?*std.Build.Step.Compile,
    mistral5: ?*std.Build.Step.Compile,
    mistral5_forward: ?*std.Build.Step.Compile,
    hy4flash: ?*std.Build.Step.Compile,
    hy4flash_forward: ?*std.Build.Step.Compile,
    hy4flash_aux: ?*std.Build.Step.Compile,
    bento: ?*std.Build.Step.Compile,
    bento_tune: ?*std.Build.Step.Compile,
    bento_codecs: ?*std.Build.Step.Compile,
    bento_qwen4: ?*std.Build.Step.Compile,
    bento_dsv41: ?*std.Build.Step.Compile,
    bento_mistral5: ?*std.Build.Step.Compile,
    bento_hy4: ?*std.Build.Step.Compile,
};

const SharedUnitsCfg = struct {
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    strip: bool,
    folders: []const []const u8,
    archs: []const []const u8 = &.{},
    build_bento: bool,
    webui_mod: *std.Build.Module,
    stb_mod: *std.Build.Module,
    webp_mod: *std.Build.Module,
    device_mod: *std.Build.Module,
    trellis_spec_mod: *std.Build.Module,
    mxfp8_mod: *std.Build.Module,
    tp_shim_mod: *std.Build.Module,
    macos_sdk: ?[]const u8,
};

/// Minimal, tool-free `build_options` for shared `.o` compilation units
/// (`host.o`, `cooler.o`, `trellis.o`, per-arch `.o`, `bento.o`). Carries `archs` so
/// `arch/meta.zig` and `shared_cell` layout hashes match the linking root under `-Darchs=<subset>`.
fn createUnitBuildOptions(b: *std.Build, archs: []const []const u8, strip: bool) *std.Build.Module {
    const opts = b.addOptions();
    opts.addOption([]const []const u8, "archs", archs);
    opts.addOption(bool, "host_tier", false);
    opts.addOption(bool, "metallib_codegen", false);
    opts.addOption(bool, "include_test_kernels", false);
    opts.addOption(bool, "test_seams", false);
    opts.addOption(bool, "units", true);
    const m = opts.createModule();
    m.strip = strip;
    return m;
}

fn addArchUnit(
    b: *std.Build,
    name: []const u8,
    root_path: []const u8,
    unit_opts_mod: *std.Build.Module,
    cfg: SharedUnitsCfg,
) *std.Build.Step.Compile {
    const mod = b.createModule(.{
        .root_source_file = b.path(root_path),
        .target = cfg.target,
        .optimize = cfg.optimize,
        .strip = cfg.strip,
        .link_libc = true,
        .imports = &.{
            .{ .name = "build_options", .module = unit_opts_mod },
            .{ .name = "sushi_device", .module = cfg.device_mod },
            .{ .name = "sushi_trellis_spec", .module = cfg.trellis_spec_mod },
            .{ .name = "sushi_mxfp8", .module = cfg.mxfp8_mod },
        },
    });
    mod.addImport("module_root", mod);
    _ = addTrellisClientModule(b, mod, cfg.device_mod, cfg.trellis_spec_mod, cfg.target, cfg.optimize, cfg.strip);
    return b.addObject(.{ .name = name, .root_module = mod });
}

/// Builds all 35 `SharedUnits` compilation units (`shared_cells`, `host_*`, `mcp`, `server_api_*`,
/// `scheduler`, `model_load_billing`, `trunk_kld`, `text_chat`, `engram`, `media`, `kv_cache_io`,
/// `expert_io_tp`, `cooler`, `trellis`, 11 per-arch units, and 7 `bento*` units) with zero inter-unit
/// dependencies so Zig compiles them concurrently alongside `metallib_resolve` (36 units total) and
/// shares the exact `.o` objects across `sushi`, `bento`, `libsushi_engine.dylib`, `sushi-ubench`,
/// and GPU test binaries. None attaches C/ObjC sources (linked once via `native_shims`).
fn addSharedUnits(b: *std.Build, cfg: SharedUnitsCfg) SharedUnits {
    const unit_opts_mod = createUnitBuildOptions(b, cfg.archs, cfg.strip);

    const shared_cells_mod = b.createModule(.{
        .root_source_file = b.path("src/shared_cells_unit.zig"),
        .target = cfg.target,
        .optimize = cfg.optimize,
        .strip = cfg.strip,
        .link_libc = true,
        .imports = &.{
            .{ .name = "build_options", .module = unit_opts_mod },
            .{ .name = "sushi_device", .module = cfg.device_mod },
        },
    });
    const shared_cells_obj = b.addObject(.{ .name = "shared_cells", .root_module = shared_cells_mod });

    const text_chat_mod = b.createModule(.{
        .root_source_file = b.path("src/text_chat_unit.zig"),
        .target = cfg.target,
        .optimize = cfg.optimize,
        .strip = cfg.strip,
        .link_libc = true,
        .imports = &.{
            .{ .name = "build_options", .module = unit_opts_mod },
        },
    });
    text_chat_mod.addImport("module_root", text_chat_mod);
    const text_chat_obj = b.addObject(.{ .name = "text_chat", .root_module = text_chat_mod });

    const cooler_mod = b.createModule(.{
        .root_source_file = b.path("src/cooler_unit.zig"),
        .target = cfg.target,
        .optimize = cfg.optimize,
        .strip = cfg.strip,
        .link_libc = true,
        .imports = &.{
            .{ .name = "build_options", .module = unit_opts_mod },
            .{ .name = "sushi_device", .module = cfg.device_mod },
        },
    });
    const cooler_obj = b.addObject(.{ .name = "cooler", .root_module = cooler_mod });

    const trellis_host_mod = b.createModule(.{
        .root_source_file = b.path("src/trellis_unit_host.zig"),
        .target = cfg.target,
        .optimize = cfg.optimize,
        .strip = cfg.strip,
        .link_libc = true,
        .imports = &.{
            .{ .name = "build_options", .module = unit_opts_mod },
            .{ .name = "sushi_device", .module = cfg.device_mod },
            .{ .name = "sushi_trellis_spec", .module = cfg.trellis_spec_mod },
        },
    });
    const trellis_unit_sources = addTrellisSourcesModule(b, unit_opts_mod, cfg.device_mod, cfg.trellis_spec_mod, cfg.target, cfg.optimize, cfg.strip);
    const trellis_unit_mod = b.createModule(.{
        .root_source_file = b.path("src/trellis/unit.zig"),
        .target = cfg.target,
        .optimize = cfg.optimize,
        .strip = cfg.strip,
        .link_libc = true,
        .imports = &.{
            .{ .name = "tensor_host", .module = trellis_host_mod },
            .{ .name = "sushi_device", .module = cfg.device_mod },
            .{ .name = "sushi_trellis_spec", .module = cfg.trellis_spec_mod },
            .{ .name = "sushi_trellis_sources", .module = trellis_unit_sources },
            .{ .name = "build_options", .module = unit_opts_mod },
        },
    });
    const trellis_obj = b.addObject(.{ .name = "trellis", .root_module = trellis_unit_mod });

    const host_http_unit_mod = b.createModule(.{
        .root_source_file = b.path("src/host_http_unit.zig"),
        .target = cfg.target,
        .optimize = cfg.optimize,
        .strip = cfg.strip,
        .link_libc = true,
        .imports = &.{
            .{ .name = "build_options", .module = unit_opts_mod },
            .{ .name = "sushi_device", .module = cfg.device_mod },
            .{ .name = "sushi_trellis_spec", .module = cfg.trellis_spec_mod },
        },
    });
    host_http_unit_mod.addImport("module_root", host_http_unit_mod);
    _ = addTrellisClientModule(b, host_http_unit_mod, cfg.device_mod, cfg.trellis_spec_mod, cfg.target, cfg.optimize, cfg.strip);
    const host_http_obj = b.addObject(.{ .name = "host_http", .root_module = host_http_unit_mod });

    const host_net_tls_unit_mod = b.createModule(.{
        .root_source_file = b.path("src/host_net_tls_unit.zig"),
        .target = cfg.target,
        .optimize = cfg.optimize,
        .strip = cfg.strip,
        .link_libc = true,
        .imports = &.{
            .{ .name = "build_options", .module = unit_opts_mod },
            .{ .name = "sushi_device", .module = cfg.device_mod },
            .{ .name = "sushi_trellis_spec", .module = cfg.trellis_spec_mod },
        },
    });
    host_net_tls_unit_mod.addImport("module_root", host_net_tls_unit_mod);
    _ = addTrellisClientModule(b, host_net_tls_unit_mod, cfg.device_mod, cfg.trellis_spec_mod, cfg.target, cfg.optimize, cfg.strip);
    const host_net_tls_obj = b.addObject(.{ .name = "host_net_tls", .root_module = host_net_tls_unit_mod });

    const host_cli_ops_unit_mod = b.createModule(.{
        .root_source_file = b.path("src/host_cli_ops_unit.zig"),
        .target = cfg.target,
        .optimize = cfg.optimize,
        .strip = cfg.strip,
        .link_libc = true,
        .imports = &.{
            .{ .name = "build_options", .module = unit_opts_mod },
            .{ .name = "sushi_device", .module = cfg.device_mod },
            .{ .name = "sushi_trellis_spec", .module = cfg.trellis_spec_mod },
        },
    });
    host_cli_ops_unit_mod.addImport("module_root", host_cli_ops_unit_mod);
    _ = addTrellisClientModule(b, host_cli_ops_unit_mod, cfg.device_mod, cfg.trellis_spec_mod, cfg.target, cfg.optimize, cfg.strip);
    const host_cli_ops_obj = b.addObject(.{ .name = "host_cli_ops", .root_module = host_cli_ops_unit_mod });

    const mcp_unit_mod = b.createModule(.{
        .root_source_file = b.path("src/mcp_unit.zig"),
        .target = cfg.target,
        .optimize = cfg.optimize,
        .strip = cfg.strip,
        .link_libc = true,
        .imports = &.{
            .{ .name = "build_options", .module = unit_opts_mod },
            .{ .name = "sushi_device", .module = cfg.device_mod },
        },
    });
    mcp_unit_mod.addImport("module_root", mcp_unit_mod);
    const mcp_obj = b.addObject(.{ .name = "mcp", .root_module = mcp_unit_mod });

    const server_api_infer_unit_mod = b.createModule(.{
        .root_source_file = b.path("src/server_api_infer_unit.zig"),
        .target = cfg.target,
        .optimize = cfg.optimize,
        .strip = cfg.strip,
        .link_libc = true,
        .imports = &.{
            .{ .name = "build_options", .module = unit_opts_mod },
            .{ .name = "sushi_device", .module = cfg.device_mod },
            .{ .name = "sushi_trellis_spec", .module = cfg.trellis_spec_mod },
        },
    });
    server_api_infer_unit_mod.addImport("module_root", server_api_infer_unit_mod);
    _ = addTrellisClientModule(b, server_api_infer_unit_mod, cfg.device_mod, cfg.trellis_spec_mod, cfg.target, cfg.optimize, cfg.strip);
    const server_api_infer_obj = b.addObject(.{ .name = "server_api_infer", .root_module = server_api_infer_unit_mod });

    const server_api_admin_unit_mod = b.createModule(.{
        .root_source_file = b.path("src/server_api_admin_unit.zig"),
        .target = cfg.target,
        .optimize = cfg.optimize,
        .strip = cfg.strip,
        .link_libc = true,
        .imports = &.{
            .{ .name = "build_options", .module = unit_opts_mod },
            .{ .name = "webui_generated", .module = cfg.webui_mod },
            .{ .name = "sushi_device", .module = cfg.device_mod },
            .{ .name = "sushi_trellis_spec", .module = cfg.trellis_spec_mod },
        },
    });
    server_api_admin_unit_mod.addImport("module_root", server_api_admin_unit_mod);
    _ = addTrellisClientModule(b, server_api_admin_unit_mod, cfg.device_mod, cfg.trellis_spec_mod, cfg.target, cfg.optimize, cfg.strip);
    const server_api_admin_obj = b.addObject(.{ .name = "server_api_admin", .root_module = server_api_admin_unit_mod });

    const scheduler_unit_mod = b.createModule(.{
        .root_source_file = b.path("src/scheduler_unit.zig"),
        .target = cfg.target,
        .optimize = cfg.optimize,
        .strip = cfg.strip,
        .link_libc = true,
        .imports = &.{
            .{ .name = "build_options", .module = unit_opts_mod },
            .{ .name = "sushi_device", .module = cfg.device_mod },
            .{ .name = "sushi_trellis_spec", .module = cfg.trellis_spec_mod },
        },
    });
    scheduler_unit_mod.addImport("module_root", scheduler_unit_mod);
    _ = addTrellisClientModule(b, scheduler_unit_mod, cfg.device_mod, cfg.trellis_spec_mod, cfg.target, cfg.optimize, cfg.strip);
    const scheduler_obj = b.addObject(.{ .name = "scheduler", .root_module = scheduler_unit_mod });

    const model_load_billing_unit_mod = b.createModule(.{
        .root_source_file = b.path("src/model_load_billing_unit.zig"),
        .target = cfg.target,
        .optimize = cfg.optimize,
        .strip = cfg.strip,
        .link_libc = true,
        .imports = &.{
            .{ .name = "build_options", .module = unit_opts_mod },
            .{ .name = "sushi_device", .module = cfg.device_mod },
            .{ .name = "sushi_trellis_spec", .module = cfg.trellis_spec_mod },
        },
    });
    model_load_billing_unit_mod.addImport("module_root", model_load_billing_unit_mod);
    _ = addTrellisClientModule(b, model_load_billing_unit_mod, cfg.device_mod, cfg.trellis_spec_mod, cfg.target, cfg.optimize, cfg.strip);
    const model_load_billing_obj = b.addObject(.{ .name = "model_load_billing", .root_module = model_load_billing_unit_mod });

    const trunk_kld_unit_mod = b.createModule(.{
        .root_source_file = b.path("src/trunk_kld_unit.zig"),
        .target = cfg.target,
        .optimize = cfg.optimize,
        .strip = cfg.strip,
        .link_libc = true,
        .imports = &.{
            .{ .name = "build_options", .module = unit_opts_mod },
            .{ .name = "sushi_device", .module = cfg.device_mod },
            .{ .name = "sushi_trellis_spec", .module = cfg.trellis_spec_mod },
        },
    });
    trunk_kld_unit_mod.addImport("module_root", trunk_kld_unit_mod);
    _ = addTrellisClientModule(b, trunk_kld_unit_mod, cfg.device_mod, cfg.trellis_spec_mod, cfg.target, cfg.optimize, cfg.strip);
    const trunk_kld_obj = b.addObject(.{ .name = "trunk_kld", .root_module = trunk_kld_unit_mod });

    const engram_unit_mod = b.createModule(.{
        .root_source_file = b.path("src/engram_unit.zig"),
        .target = cfg.target,
        .optimize = cfg.optimize,
        .strip = cfg.strip,
        .link_libc = true,
        .imports = &.{
            .{ .name = "build_options", .module = unit_opts_mod },
            .{ .name = "sushi_device", .module = cfg.device_mod },
            .{ .name = "sushi_trellis_spec", .module = cfg.trellis_spec_mod },
        },
    });
    engram_unit_mod.addImport("module_root", engram_unit_mod);
    _ = addTrellisClientModule(b, engram_unit_mod, cfg.device_mod, cfg.trellis_spec_mod, cfg.target, cfg.optimize, cfg.strip);
    const engram_obj = b.addObject(.{ .name = "engram", .root_module = engram_unit_mod });

    const media_unit_mod = b.createModule(.{
        .root_source_file = b.path("src/media_unit.zig"),
        .target = cfg.target,
        .optimize = cfg.optimize,
        .strip = cfg.strip,
        .link_libc = true,
        .imports = &.{
            .{ .name = "build_options", .module = unit_opts_mod },
            .{ .name = "stb", .module = cfg.stb_mod },
            .{ .name = "webp", .module = cfg.webp_mod },
            .{ .name = "sushi_device", .module = cfg.device_mod },
            .{ .name = "sushi_trellis_spec", .module = cfg.trellis_spec_mod },
        },
    });
    media_unit_mod.addImport("module_root", media_unit_mod);
    media_unit_mod.addIncludePath(b.path("lib"));
    _ = addTrellisClientModule(b, media_unit_mod, cfg.device_mod, cfg.trellis_spec_mod, cfg.target, cfg.optimize, cfg.strip);
    const media_obj = b.addObject(.{ .name = "media", .root_module = media_unit_mod });

    const kv_cache_io_unit_mod = b.createModule(.{
        .root_source_file = b.path("src/kv_cache_io_unit.zig"),
        .target = cfg.target,
        .optimize = cfg.optimize,
        .strip = cfg.strip,
        .link_libc = true,
        .imports = &.{
            .{ .name = "build_options", .module = unit_opts_mod },
            .{ .name = "sushi_device", .module = cfg.device_mod },
            .{ .name = "sushi_trellis_spec", .module = cfg.trellis_spec_mod },
        },
    });
    kv_cache_io_unit_mod.addImport("module_root", kv_cache_io_unit_mod);
    const kv_cache_io_obj = b.addObject(.{ .name = "kv_cache_io", .root_module = kv_cache_io_unit_mod });

    const expert_io_tp_unit_mod = b.createModule(.{
        .root_source_file = b.path("src/expert_io_tp_unit.zig"),
        .target = cfg.target,
        .optimize = cfg.optimize,
        .strip = cfg.strip,
        .link_libc = true,
        .imports = &.{
            .{ .name = "build_options", .module = unit_opts_mod },
            .{ .name = "sushi_device", .module = cfg.device_mod },
            .{ .name = "sushi_trellis_spec", .module = cfg.trellis_spec_mod },
            .{ .name = "ibv_shim", .module = cfg.tp_shim_mod },
        },
    });
    expert_io_tp_unit_mod.addImport("module_root", expert_io_tp_unit_mod);
    expert_io_tp_unit_mod.addIncludePath(b.path("src/tp"));
    if (cfg.macos_sdk) |sdk| expert_io_tp_unit_mod.addSystemIncludePath(.{ .cwd_relative = b.fmt("{s}/usr/include", .{sdk}) });
    _ = addTrellisClientModule(b, expert_io_tp_unit_mod, cfg.device_mod, cfg.trellis_spec_mod, cfg.target, cfg.optimize, cfg.strip);
    const expert_io_tp_obj = b.addObject(.{ .name = "expert_io_tp", .root_module = expert_io_tp_unit_mod });

    const qwen4_obj = if (hasFolder(cfg.folders, "qwen4") and archSelected(cfg.archs, "qwen4"))
        addArchUnit(b, "qwen4", "src/qwen4_unit.zig", unit_opts_mod, cfg)
    else
        null;
    const qwen4_forward_obj = if (hasFolder(cfg.folders, "qwen4") and archSelected(cfg.archs, "qwen4"))
        addArchUnit(b, "qwen4_forward", "src/qwen4_forward_unit.zig", unit_opts_mod, cfg)
    else
        null;
    const qwen4_attn_obj = if (hasFolder(cfg.folders, "qwen4") and archSelected(cfg.archs, "qwen4"))
        addArchUnit(b, "qwen4_attn", "src/qwen4_attn_unit.zig", unit_opts_mod, cfg)
    else
        null;
    const dsv41_obj = if (hasFolder(cfg.folders, "dsv41") and archSelected(cfg.archs, "dsv41"))
        addArchUnit(b, "dsv41", "src/dsv41_unit.zig", unit_opts_mod, cfg)
    else
        null;
    const dsv41_forward_obj = if (hasFolder(cfg.folders, "dsv41") and archSelected(cfg.archs, "dsv41"))
        addArchUnit(b, "dsv41_forward", "src/dsv41_forward_unit.zig", unit_opts_mod, cfg)
    else
        null;
    const dsv41_kld_aux_obj = if (hasFolder(cfg.folders, "dsv41") and archSelected(cfg.archs, "dsv41"))
        addArchUnit(b, "dsv41_kld_aux", "src/dsv41_kld_aux_unit.zig", unit_opts_mod, cfg)
    else
        null;
    const mistral5_obj = if (hasFolder(cfg.folders, "mistral5") and archSelected(cfg.archs, "mistral5"))
        addArchUnit(b, "mistral5", "src/mistral5_unit.zig", unit_opts_mod, cfg)
    else
        null;
    const mistral5_forward_obj = if (hasFolder(cfg.folders, "mistral5") and archSelected(cfg.archs, "mistral5"))
        addArchUnit(b, "mistral5_forward", "src/mistral5_forward_unit.zig", unit_opts_mod, cfg)
    else
        null;
    const hy4flash_obj = if (hasFolder(cfg.folders, "hy4flash") and archSelected(cfg.archs, "hy4flash"))
        addArchUnit(b, "hy4flash", "src/hy4flash_unit.zig", unit_opts_mod, cfg)
    else
        null;
    const hy4flash_forward_obj = if (hasFolder(cfg.folders, "hy4flash") and archSelected(cfg.archs, "hy4flash"))
        addArchUnit(b, "hy4flash_forward", "src/hy4flash_forward_unit.zig", unit_opts_mod, cfg)
    else
        null;
    const hy4flash_aux_obj = if (hasFolder(cfg.folders, "hy4flash") and archSelected(cfg.archs, "hy4flash"))
        addArchUnit(b, "hy4flash_aux", "src/hy4flash_aux_unit.zig", unit_opts_mod, cfg)
    else
        null;

    const bento_objs: struct {
        bento: ?*std.Build.Step.Compile,
        bento_tune: ?*std.Build.Step.Compile,
        bento_codecs: ?*std.Build.Step.Compile,
        bento_qwen4: ?*std.Build.Step.Compile,
        bento_dsv41: ?*std.Build.Step.Compile,
        bento_mistral5: ?*std.Build.Step.Compile,
        bento_hy4: ?*std.Build.Step.Compile,
    } = if (cfg.build_bento and bentoArchsSelected(cfg.archs)) blk: {
        const makeBentoObj = struct {
            fn f(
                bld: *std.Build,
                obj_name: []const u8,
                root_file: []const u8,
                host_file: []const u8,
                u_opts: *std.Build.Module,
                scfg: SharedUnitsCfg,
            ) *std.Build.Step.Compile {
                const h_mod = bld.createModule(.{
                    .root_source_file = bld.path(host_file),
                    .target = scfg.target,
                    .optimize = scfg.optimize,
                    .strip = scfg.strip,
                    .link_libc = true,
                    .imports = &.{
                        .{ .name = "build_options", .module = u_opts },
                        .{ .name = "sushi_device", .module = scfg.device_mod },
                        .{ .name = "sushi_trellis_spec", .module = scfg.trellis_spec_mod },
                        .{ .name = "sushi_mxfp8", .module = scfg.mxfp8_mod },
                    },
                });
                h_mod.addImport("module_root", h_mod);
                const h_trellis = addTrellisClientModule(bld, h_mod, scfg.device_mod, scfg.trellis_spec_mod, scfg.target, scfg.optimize, scfg.strip);
                const m = bld.createModule(.{
                    .root_source_file = bld.path(root_file),
                    .target = scfg.target,
                    .optimize = scfg.optimize,
                    .strip = scfg.strip,
                    .link_libc = true,
                    .imports = &.{
                        .{ .name = "tensor_host", .module = h_mod },
                        .{ .name = "sushi_trellis", .module = h_trellis },
                        .{ .name = "sushi_device", .module = scfg.device_mod },
                        .{ .name = "sushi_trellis_spec", .module = scfg.trellis_spec_mod },
                        .{ .name = "sushi_mxfp8", .module = scfg.mxfp8_mod },
                        .{ .name = "build_options", .module = u_opts },
                    },
                });
                return bld.addObject(.{ .name = obj_name, .root_module = m });
            }
        }.f;
        break :blk .{
            .bento = makeBentoObj(b, "bento", "src/bento/unit.zig", "src/bento_unit_host_cli.zig", unit_opts_mod, cfg),
            .bento_tune = makeBentoObj(b, "bento_tune", "src/bento/tune_unit.zig", "src/bento_unit_host_tune.zig", unit_opts_mod, cfg),
            .bento_codecs = makeBentoObj(b, "bento_codecs", "src/bento/codecs_unit.zig", "src/bento_unit_host_core.zig", unit_opts_mod, cfg),
            .bento_qwen4 = makeBentoObj(b, "bento_qwen4", "src/bento/arch_qwen4_unit.zig", "src/bento_unit_host_qwen4.zig", unit_opts_mod, cfg),
            .bento_dsv41 = makeBentoObj(b, "bento_dsv41", "src/bento/arch_dsv41_unit.zig", "src/bento_unit_host_dsv41.zig", unit_opts_mod, cfg),
            .bento_mistral5 = if (hasFolder(cfg.folders, "mistral5") and archSelected(cfg.archs, "mistral5"))
                makeBentoObj(b, "bento_mistral5", "src/bento/arch_mistral5_unit.zig", "src/bento_unit_host_mistral5.zig", unit_opts_mod, cfg)
            else
                null,
            .bento_hy4 = if (hasFolder(cfg.folders, "hy4flash") and archSelected(cfg.archs, "hy4flash"))
                makeBentoObj(b, "bento_hy4", "src/bento/arch_hy4_unit.zig", "src/bento_unit_host_hy4.zig", unit_opts_mod, cfg)
            else
                null,
        };
    } else .{
        .bento = null,
        .bento_tune = null,
        .bento_codecs = null,
        .bento_qwen4 = null,
        .bento_dsv41 = null,
        .bento_mistral5 = null,
        .bento_hy4 = null,
    };

    return .{
        .unit_opts_mod = unit_opts_mod,
        .shared_cells = shared_cells_obj,
        .host_http = host_http_obj,
        .host_net_tls = host_net_tls_obj,
        .host_cli_ops = host_cli_ops_obj,
        .mcp = mcp_obj,
        .server_api_infer = server_api_infer_obj,
        .server_api_admin = server_api_admin_obj,
        .scheduler = scheduler_obj,
        .model_load_billing = model_load_billing_obj,
        .trunk_kld = trunk_kld_obj,
        .text_chat = text_chat_obj,
        .engram = engram_obj,
        .media = media_obj,
        .kv_cache_io = kv_cache_io_obj,
        .expert_io_tp = expert_io_tp_obj,
        .cooler = cooler_obj,
        .trellis = trellis_obj,
        .qwen4 = qwen4_obj,
        .qwen4_forward = qwen4_forward_obj,
        .qwen4_attn = qwen4_attn_obj,
        .dsv41 = dsv41_obj,
        .dsv41_forward = dsv41_forward_obj,
        .dsv41_kld_aux = dsv41_kld_aux_obj,
        .mistral5 = mistral5_obj,
        .mistral5_forward = mistral5_forward_obj,
        .hy4flash = hy4flash_obj,
        .hy4flash_forward = hy4flash_forward_obj,
        .hy4flash_aux = hy4flash_aux_obj,
        .bento = bento_objs.bento,
        .bento_tune = bento_objs.bento_tune,
        .bento_codecs = bento_objs.bento_codecs,
        .bento_qwen4 = bento_objs.bento_qwen4,
        .bento_dsv41 = bento_objs.bento_dsv41,
        .bento_mistral5 = bento_objs.bento_mistral5,
        .bento_hy4 = bento_objs.bento_hy4,
    };
}

/// Shared `*_test.o` compilation unit set built ONCE with `test_seams = true`,
/// `include_test_kernels = true`, and `units = true` for all 22 test binaries (never mixed with
/// production `SharedUnits` where `test_seams = false`).
const TestSharedUnits = struct {
    unit_opts_mod: *std.Build.Module,
    shared_cells: *std.Build.Step.Compile,
    text_chat: *std.Build.Step.Compile,
    cooler: *std.Build.Step.Compile,
    trellis: *std.Build.Step.Compile,
    engram: *std.Build.Step.Compile,
    media: *std.Build.Step.Compile,
    kv_cache_io: *std.Build.Step.Compile,
    expert_io_tp: *std.Build.Step.Compile,
    scheduler: *std.Build.Step.Compile,
    model_load_billing: *std.Build.Step.Compile,
    trunk_kld: *std.Build.Step.Compile,
    host_net_tls: *std.Build.Step.Compile,
    host_cli_ops: *std.Build.Step.Compile,
    mcp: *std.Build.Step.Compile,
    server_api_infer: *std.Build.Step.Compile,
    server_api_admin: *std.Build.Step.Compile,
    bento_codecs: ?*std.Build.Step.Compile,
    qwen4_forward: ?*std.Build.Step.Compile,
    qwen4_attn: ?*std.Build.Step.Compile,
    qwen4: ?*std.Build.Step.Compile,
    dsv41_forward: ?*std.Build.Step.Compile,
    dsv41_kld_aux: ?*std.Build.Step.Compile,
    dsv41: ?*std.Build.Step.Compile,
    mistral5_forward: ?*std.Build.Step.Compile,
    mistral5: ?*std.Build.Step.Compile,
    hy4flash_forward: ?*std.Build.Step.Compile,
    hy4flash_aux: ?*std.Build.Step.Compile,
    hy4flash: ?*std.Build.Step.Compile,
    metallib_resolve: *std.Build.Step.Compile,
};

fn createTestUnitBuildOptions(b: *std.Build, archs: []const []const u8, strip: bool) *std.Build.Module {
    const opts = b.addOptions();
    opts.addOption([]const []const u8, "archs", archs);
    opts.addOption(bool, "host_tier", false);
    opts.addOption(bool, "metallib_codegen", false);
    opts.addOption(bool, "include_test_kernels", true);
    opts.addOption(bool, "test_seams", true);
    opts.addOption(bool, "units", true);
    const m = opts.createModule();
    m.strip = strip;
    return m;
}

/// Builds the shared `*_test.o` unit set (`test_seams = true`, `units = true`) once across all
/// CPU cores and shares those exact `.o` objects across all test binaries (keeping inline-tested
/// domains local per binary).
fn addTestSharedUnits(b: *std.Build, cfg: SharedUnitsCfg, archs: []const []const u8) TestSharedUnits {
    const unit_opts_mod = createTestUnitBuildOptions(b, archs, cfg.strip);

    const shared_cells_mod = b.createModule(.{
        .root_source_file = b.path("src/shared_cells_unit.zig"),
        .target = cfg.target,
        .optimize = cfg.optimize,
        .strip = cfg.strip,
        .link_libc = true,
        .imports = &.{
            .{ .name = "build_options", .module = unit_opts_mod },
            .{ .name = "sushi_device", .module = cfg.device_mod },
        },
    });
    const shared_cells_obj = b.addObject(.{ .name = "shared_cells_test", .root_module = shared_cells_mod });

    const text_chat_mod = b.createModule(.{
        .root_source_file = b.path("src/text_chat_unit.zig"),
        .target = cfg.target,
        .optimize = cfg.optimize,
        .strip = cfg.strip,
        .link_libc = true,
        .imports = &.{
            .{ .name = "build_options", .module = unit_opts_mod },
        },
    });
    text_chat_mod.addImport("module_root", text_chat_mod);
    const text_chat_obj = b.addObject(.{ .name = "text_chat_test", .root_module = text_chat_mod });

    const cooler_mod = b.createModule(.{
        .root_source_file = b.path("src/cooler_unit.zig"),
        .target = cfg.target,
        .optimize = cfg.optimize,
        .strip = cfg.strip,
        .link_libc = true,
        .imports = &.{
            .{ .name = "build_options", .module = unit_opts_mod },
            .{ .name = "sushi_device", .module = cfg.device_mod },
        },
    });
    const cooler_obj = b.addObject(.{ .name = "cooler_test", .root_module = cooler_mod });

    const trellis_host_mod = b.createModule(.{
        .root_source_file = b.path("src/trellis_unit_host.zig"),
        .target = cfg.target,
        .optimize = cfg.optimize,
        .strip = cfg.strip,
        .link_libc = true,
        .imports = &.{
            .{ .name = "build_options", .module = unit_opts_mod },
            .{ .name = "sushi_device", .module = cfg.device_mod },
            .{ .name = "sushi_trellis_spec", .module = cfg.trellis_spec_mod },
        },
    });
    const trellis_unit_sources = addTrellisSourcesModule(b, unit_opts_mod, cfg.device_mod, cfg.trellis_spec_mod, cfg.target, cfg.optimize, cfg.strip);
    const trellis_unit_mod = b.createModule(.{
        .root_source_file = b.path("src/trellis/unit.zig"),
        .target = cfg.target,
        .optimize = cfg.optimize,
        .strip = cfg.strip,
        .link_libc = true,
        .imports = &.{
            .{ .name = "tensor_host", .module = trellis_host_mod },
            .{ .name = "sushi_device", .module = cfg.device_mod },
            .{ .name = "sushi_trellis_spec", .module = cfg.trellis_spec_mod },
            .{ .name = "sushi_trellis_sources", .module = trellis_unit_sources },
            .{ .name = "build_options", .module = unit_opts_mod },
        },
    });
    const trellis_obj = b.addObject(.{ .name = "trellis_test", .root_module = trellis_unit_mod });

    const engram_unit_mod = b.createModule(.{
        .root_source_file = b.path("src/engram_unit.zig"),
        .target = cfg.target,
        .optimize = cfg.optimize,
        .strip = cfg.strip,
        .link_libc = true,
        .imports = &.{
            .{ .name = "build_options", .module = unit_opts_mod },
            .{ .name = "sushi_device", .module = cfg.device_mod },
            .{ .name = "sushi_trellis_spec", .module = cfg.trellis_spec_mod },
        },
    });
    engram_unit_mod.addImport("module_root", engram_unit_mod);
    _ = addTrellisClientModule(b, engram_unit_mod, cfg.device_mod, cfg.trellis_spec_mod, cfg.target, cfg.optimize, cfg.strip);
    const engram_obj = b.addObject(.{ .name = "engram_test", .root_module = engram_unit_mod });

    const media_unit_mod = b.createModule(.{
        .root_source_file = b.path("src/media_unit.zig"),
        .target = cfg.target,
        .optimize = cfg.optimize,
        .strip = cfg.strip,
        .link_libc = true,
        .imports = &.{
            .{ .name = "build_options", .module = unit_opts_mod },
            .{ .name = "stb", .module = cfg.stb_mod },
            .{ .name = "webp", .module = cfg.webp_mod },
            .{ .name = "sushi_device", .module = cfg.device_mod },
            .{ .name = "sushi_trellis_spec", .module = cfg.trellis_spec_mod },
        },
    });
    media_unit_mod.addImport("module_root", media_unit_mod);
    media_unit_mod.addIncludePath(b.path("lib"));
    _ = addTrellisClientModule(b, media_unit_mod, cfg.device_mod, cfg.trellis_spec_mod, cfg.target, cfg.optimize, cfg.strip);
    const media_obj = b.addObject(.{ .name = "media_test", .root_module = media_unit_mod });

    const kv_cache_io_unit_mod = b.createModule(.{
        .root_source_file = b.path("src/kv_cache_io_unit.zig"),
        .target = cfg.target,
        .optimize = cfg.optimize,
        .strip = cfg.strip,
        .link_libc = true,
        .imports = &.{
            .{ .name = "build_options", .module = unit_opts_mod },
            .{ .name = "sushi_device", .module = cfg.device_mod },
            .{ .name = "sushi_trellis_spec", .module = cfg.trellis_spec_mod },
        },
    });
    kv_cache_io_unit_mod.addImport("module_root", kv_cache_io_unit_mod);
    const kv_cache_io_obj = b.addObject(.{ .name = "kv_cache_io_test", .root_module = kv_cache_io_unit_mod });

    const expert_io_tp_unit_mod = b.createModule(.{
        .root_source_file = b.path("src/expert_io_tp_unit.zig"),
        .target = cfg.target,
        .optimize = cfg.optimize,
        .strip = cfg.strip,
        .link_libc = true,
        .imports = &.{
            .{ .name = "build_options", .module = unit_opts_mod },
            .{ .name = "sushi_device", .module = cfg.device_mod },
            .{ .name = "sushi_trellis_spec", .module = cfg.trellis_spec_mod },
            .{ .name = "ibv_shim", .module = cfg.tp_shim_mod },
        },
    });
    expert_io_tp_unit_mod.addImport("module_root", expert_io_tp_unit_mod);
    expert_io_tp_unit_mod.addIncludePath(b.path("src/tp"));
    if (cfg.macos_sdk) |sdk| expert_io_tp_unit_mod.addSystemIncludePath(.{ .cwd_relative = b.fmt("{s}/usr/include", .{sdk}) });
    _ = addTrellisClientModule(b, expert_io_tp_unit_mod, cfg.device_mod, cfg.trellis_spec_mod, cfg.target, cfg.optimize, cfg.strip);
    const expert_io_tp_obj = b.addObject(.{ .name = "expert_io_tp_test", .root_module = expert_io_tp_unit_mod });

    const scheduler_unit_mod = b.createModule(.{
        .root_source_file = b.path("src/scheduler_unit.zig"),
        .target = cfg.target,
        .optimize = cfg.optimize,
        .strip = cfg.strip,
        .link_libc = true,
        .imports = &.{
            .{ .name = "build_options", .module = unit_opts_mod },
            .{ .name = "sushi_device", .module = cfg.device_mod },
            .{ .name = "sushi_trellis_spec", .module = cfg.trellis_spec_mod },
        },
    });
    scheduler_unit_mod.addImport("module_root", scheduler_unit_mod);
    _ = addTrellisClientModule(b, scheduler_unit_mod, cfg.device_mod, cfg.trellis_spec_mod, cfg.target, cfg.optimize, cfg.strip);
    const scheduler_obj = b.addObject(.{ .name = "scheduler_test", .root_module = scheduler_unit_mod });

    const model_load_billing_unit_mod = b.createModule(.{
        .root_source_file = b.path("src/model_load_billing_unit.zig"),
        .target = cfg.target,
        .optimize = cfg.optimize,
        .strip = cfg.strip,
        .link_libc = true,
        .imports = &.{
            .{ .name = "build_options", .module = unit_opts_mod },
            .{ .name = "sushi_device", .module = cfg.device_mod },
            .{ .name = "sushi_trellis_spec", .module = cfg.trellis_spec_mod },
        },
    });
    model_load_billing_unit_mod.addImport("module_root", model_load_billing_unit_mod);
    _ = addTrellisClientModule(b, model_load_billing_unit_mod, cfg.device_mod, cfg.trellis_spec_mod, cfg.target, cfg.optimize, cfg.strip);
    const model_load_billing_obj = b.addObject(.{ .name = "model_load_billing_test", .root_module = model_load_billing_unit_mod });

    const trunk_kld_unit_mod = b.createModule(.{
        .root_source_file = b.path("src/trunk_kld_unit.zig"),
        .target = cfg.target,
        .optimize = cfg.optimize,
        .strip = cfg.strip,
        .link_libc = true,
        .imports = &.{
            .{ .name = "build_options", .module = unit_opts_mod },
            .{ .name = "sushi_device", .module = cfg.device_mod },
            .{ .name = "sushi_trellis_spec", .module = cfg.trellis_spec_mod },
        },
    });
    trunk_kld_unit_mod.addImport("module_root", trunk_kld_unit_mod);
    _ = addTrellisClientModule(b, trunk_kld_unit_mod, cfg.device_mod, cfg.trellis_spec_mod, cfg.target, cfg.optimize, cfg.strip);
    const trunk_kld_obj = b.addObject(.{ .name = "trunk_kld_test", .root_module = trunk_kld_unit_mod });

    const host_net_tls_unit_mod = b.createModule(.{
        .root_source_file = b.path("src/host_net_tls_unit.zig"),
        .target = cfg.target,
        .optimize = cfg.optimize,
        .strip = cfg.strip,
        .link_libc = true,
        .imports = &.{
            .{ .name = "build_options", .module = unit_opts_mod },
            .{ .name = "sushi_device", .module = cfg.device_mod },
            .{ .name = "sushi_trellis_spec", .module = cfg.trellis_spec_mod },
        },
    });
    host_net_tls_unit_mod.addImport("module_root", host_net_tls_unit_mod);
    _ = addTrellisClientModule(b, host_net_tls_unit_mod, cfg.device_mod, cfg.trellis_spec_mod, cfg.target, cfg.optimize, cfg.strip);
    const host_net_tls_obj = b.addObject(.{ .name = "host_net_tls_test", .root_module = host_net_tls_unit_mod });

    const host_cli_ops_unit_mod = b.createModule(.{
        .root_source_file = b.path("src/host_cli_ops_unit.zig"),
        .target = cfg.target,
        .optimize = cfg.optimize,
        .strip = cfg.strip,
        .link_libc = true,
        .imports = &.{
            .{ .name = "build_options", .module = unit_opts_mod },
            .{ .name = "sushi_device", .module = cfg.device_mod },
            .{ .name = "sushi_trellis_spec", .module = cfg.trellis_spec_mod },
        },
    });
    host_cli_ops_unit_mod.addImport("module_root", host_cli_ops_unit_mod);
    _ = addTrellisClientModule(b, host_cli_ops_unit_mod, cfg.device_mod, cfg.trellis_spec_mod, cfg.target, cfg.optimize, cfg.strip);
    const host_cli_ops_obj = b.addObject(.{ .name = "host_cli_ops_test", .root_module = host_cli_ops_unit_mod });

    const mcp_unit_mod = b.createModule(.{
        .root_source_file = b.path("src/mcp_unit.zig"),
        .target = cfg.target,
        .optimize = cfg.optimize,
        .strip = cfg.strip,
        .link_libc = true,
        .imports = &.{
            .{ .name = "build_options", .module = unit_opts_mod },
            .{ .name = "sushi_device", .module = cfg.device_mod },
        },
    });
    mcp_unit_mod.addImport("module_root", mcp_unit_mod);
    const mcp_obj = b.addObject(.{ .name = "mcp_test", .root_module = mcp_unit_mod });

    const server_api_infer_unit_mod = b.createModule(.{
        .root_source_file = b.path("src/server_api_infer_unit.zig"),
        .target = cfg.target,
        .optimize = cfg.optimize,
        .strip = cfg.strip,
        .link_libc = true,
        .imports = &.{
            .{ .name = "build_options", .module = unit_opts_mod },
            .{ .name = "sushi_device", .module = cfg.device_mod },
            .{ .name = "sushi_trellis_spec", .module = cfg.trellis_spec_mod },
        },
    });
    server_api_infer_unit_mod.addImport("module_root", server_api_infer_unit_mod);
    _ = addTrellisClientModule(b, server_api_infer_unit_mod, cfg.device_mod, cfg.trellis_spec_mod, cfg.target, cfg.optimize, cfg.strip);
    const server_api_infer_obj = b.addObject(.{ .name = "server_api_infer_test", .root_module = server_api_infer_unit_mod });

    const server_api_admin_unit_mod = b.createModule(.{
        .root_source_file = b.path("src/server_api_admin_unit.zig"),
        .target = cfg.target,
        .optimize = cfg.optimize,
        .strip = cfg.strip,
        .link_libc = true,
        .imports = &.{
            .{ .name = "build_options", .module = unit_opts_mod },
            .{ .name = "webui_generated", .module = cfg.webui_mod },
            .{ .name = "sushi_device", .module = cfg.device_mod },
            .{ .name = "sushi_trellis_spec", .module = cfg.trellis_spec_mod },
        },
    });
    server_api_admin_unit_mod.addImport("module_root", server_api_admin_unit_mod);
    _ = addTrellisClientModule(b, server_api_admin_unit_mod, cfg.device_mod, cfg.trellis_spec_mod, cfg.target, cfg.optimize, cfg.strip);
    const server_api_admin_obj = b.addObject(.{ .name = "server_api_admin_test", .root_module = server_api_admin_unit_mod });

    // `bento_codecs_test.o` has zero arch dependencies, so build it unconditionally even when
    // `src/qwen4/` or `src/dsv41/` is dropped (`cfg.build_bento == false`).
    const bento_codecs_obj: ?*std.Build.Step.Compile = blk: {
        const h_mod = b.createModule(.{
            .root_source_file = b.path("src/bento_unit_host_core.zig"),
            .target = cfg.target,
            .optimize = cfg.optimize,
            .strip = cfg.strip,
            .link_libc = true,
            .imports = &.{
                .{ .name = "build_options", .module = unit_opts_mod },
                .{ .name = "sushi_device", .module = cfg.device_mod },
                .{ .name = "sushi_trellis_spec", .module = cfg.trellis_spec_mod },
                .{ .name = "sushi_mxfp8", .module = cfg.mxfp8_mod },
            },
        });
        h_mod.addImport("module_root", h_mod);
        const h_trellis = addTrellisClientModule(b, h_mod, cfg.device_mod, cfg.trellis_spec_mod, cfg.target, cfg.optimize, cfg.strip);
        const m = b.createModule(.{
            .root_source_file = b.path("src/bento/codecs_unit.zig"),
            .target = cfg.target,
            .optimize = cfg.optimize,
            .strip = cfg.strip,
            .link_libc = true,
            .imports = &.{
                .{ .name = "tensor_host", .module = h_mod },
                .{ .name = "sushi_trellis", .module = h_trellis },
                .{ .name = "sushi_device", .module = cfg.device_mod },
                .{ .name = "sushi_trellis_spec", .module = cfg.trellis_spec_mod },
                .{ .name = "sushi_mxfp8", .module = cfg.mxfp8_mod },
                .{ .name = "build_options", .module = unit_opts_mod },
            },
        });
        break :blk b.addObject(.{ .name = "bento_codecs_test", .root_module = m });
    };

    const qwen4_obj = if (hasFolder(cfg.folders, "qwen4") and archSelected(archs, "qwen4"))
        addArchUnit(b, "qwen4_test", "src/qwen4_unit.zig", unit_opts_mod, cfg)
    else
        null;
    const qwen4_forward_obj = if (hasFolder(cfg.folders, "qwen4") and archSelected(archs, "qwen4"))
        addArchUnit(b, "qwen4_forward_test", "src/qwen4_forward_unit.zig", unit_opts_mod, cfg)
    else
        null;
    const qwen4_attn_obj = if (hasFolder(cfg.folders, "qwen4") and archSelected(archs, "qwen4"))
        addArchUnit(b, "qwen4_attn_test", "src/qwen4_attn_unit.zig", unit_opts_mod, cfg)
    else
        null;
    const dsv41_obj = if (hasFolder(cfg.folders, "dsv41") and archSelected(archs, "dsv41"))
        addArchUnit(b, "dsv41_test", "src/dsv41_unit.zig", unit_opts_mod, cfg)
    else
        null;
    const dsv41_forward_obj = if (hasFolder(cfg.folders, "dsv41") and archSelected(archs, "dsv41"))
        addArchUnit(b, "dsv41_forward_test", "src/dsv41_forward_unit.zig", unit_opts_mod, cfg)
    else
        null;
    const dsv41_kld_aux_obj = if (hasFolder(cfg.folders, "dsv41") and archSelected(archs, "dsv41"))
        addArchUnit(b, "dsv41_kld_aux_test", "src/dsv41_kld_aux_unit.zig", unit_opts_mod, cfg)
    else
        null;
    const mistral5_obj = if (hasFolder(cfg.folders, "mistral5") and archSelected(archs, "mistral5"))
        addArchUnit(b, "mistral5_test", "src/mistral5_unit.zig", unit_opts_mod, cfg)
    else
        null;
    const mistral5_forward_obj = if (hasFolder(cfg.folders, "mistral5") and archSelected(archs, "mistral5"))
        addArchUnit(b, "mistral5_forward_test", "src/mistral5_forward_unit.zig", unit_opts_mod, cfg)
    else
        null;
    const hy4flash_obj = if (hasFolder(cfg.folders, "hy4flash") and archSelected(archs, "hy4flash"))
        addArchUnit(b, "hy4flash_test", "src/hy4flash_unit.zig", unit_opts_mod, cfg)
    else
        null;
    const hy4flash_forward_obj = if (hasFolder(cfg.folders, "hy4flash") and archSelected(archs, "hy4flash"))
        addArchUnit(b, "hy4flash_forward_test", "src/hy4flash_forward_unit.zig", unit_opts_mod, cfg)
    else
        null;
    const hy4flash_aux_obj = if (hasFolder(cfg.folders, "hy4flash") and archSelected(archs, "hy4flash"))
        addArchUnit(b, "hy4flash_aux_test", "src/hy4flash_aux_unit.zig", unit_opts_mod, cfg)
    else
        null;

    const mr_test_mod = b.createModule(.{
        .root_source_file = b.path("src/metallib_resolve_unit.zig"),
        .target = cfg.target,
        .optimize = cfg.optimize,
        .strip = cfg.strip,
        .link_libc = true,
        .imports = &.{
            .{ .name = "build_options", .module = unit_opts_mod },
            .{ .name = "sushi_device", .module = cfg.device_mod },
            .{ .name = "sushi_trellis_sources", .module = trellis_unit_sources },
        },
    });
    const metallib_resolve_obj = b.addObject(.{ .name = "metallib_resolve_test", .root_module = mr_test_mod });

    return .{
        .unit_opts_mod = unit_opts_mod,
        .shared_cells = shared_cells_obj,
        .text_chat = text_chat_obj,
        .cooler = cooler_obj,
        .trellis = trellis_obj,
        .engram = engram_obj,
        .media = media_obj,
        .kv_cache_io = kv_cache_io_obj,
        .expert_io_tp = expert_io_tp_obj,
        .scheduler = scheduler_obj,
        .model_load_billing = model_load_billing_obj,
        .trunk_kld = trunk_kld_obj,
        .host_net_tls = host_net_tls_obj,
        .host_cli_ops = host_cli_ops_obj,
        .mcp = mcp_obj,
        .server_api_infer = server_api_infer_obj,
        .server_api_admin = server_api_admin_obj,
        .bento_codecs = bento_codecs_obj,
        .qwen4_forward = qwen4_forward_obj,
        .qwen4_attn = qwen4_attn_obj,
        .qwen4 = qwen4_obj,
        .dsv41_forward = dsv41_forward_obj,
        .dsv41_kld_aux = dsv41_kld_aux_obj,
        .dsv41 = dsv41_obj,
        .mistral5_forward = mistral5_forward_obj,
        .mistral5 = mistral5_obj,
        .hy4flash_forward = hy4flash_forward_obj,
        .hy4flash_aux = hy4flash_aux_obj,
        .hy4flash = hy4flash_obj,
        .metallib_resolve = metallib_resolve_obj,
    };
}

fn addSelectedArchObject(
    mod: *std.Build.Module,
    obj: ?*std.Build.Step.Compile,
    archs: []const []const u8,
    name: []const u8,
) void {
    if (archs.len == 0 or hasFolder(archs, name)) {
        if (obj) |o| mod.addObject(o);
    }
}

fn installSharedUnits(b: *std.Build, step: *std.Build.Step, su: SharedUnits) void {
    // Longest-pole-first (LPT) order.
    if (su.dsv41_forward) |o| step.dependOn(&b.addInstallFile(o.getEmittedBin(), "units/dsv41_forward.o").step);
    if (su.dsv41_kld_aux) |o| step.dependOn(&b.addInstallFile(o.getEmittedBin(), "units/dsv41_kld_aux.o").step);
    if (su.dsv41) |o| step.dependOn(&b.addInstallFile(o.getEmittedBin(), "units/dsv41.o").step);
    step.dependOn(&b.addInstallFile(su.host_http.getEmittedBin(), "units/host_http.o").step);
    if (su.qwen4_forward) |o| step.dependOn(&b.addInstallFile(o.getEmittedBin(), "units/qwen4_forward.o").step);
    if (su.qwen4_attn) |o| step.dependOn(&b.addInstallFile(o.getEmittedBin(), "units/qwen4_attn.o").step);
    if (su.qwen4) |o| step.dependOn(&b.addInstallFile(o.getEmittedBin(), "units/qwen4.o").step);
    step.dependOn(&b.addInstallFile(su.server_api_infer.getEmittedBin(), "units/server_api_infer.o").step);
    step.dependOn(&b.addInstallFile(su.server_api_admin.getEmittedBin(), "units/server_api_admin.o").step);
    if (su.mistral5_forward) |o| step.dependOn(&b.addInstallFile(o.getEmittedBin(), "units/mistral5_forward.o").step);
    if (su.mistral5) |o| step.dependOn(&b.addInstallFile(o.getEmittedBin(), "units/mistral5.o").step);
    if (su.hy4flash_forward) |o| step.dependOn(&b.addInstallFile(o.getEmittedBin(), "units/hy4flash_forward.o").step);
    if (su.hy4flash_aux) |o| step.dependOn(&b.addInstallFile(o.getEmittedBin(), "units/hy4flash_aux.o").step);
    if (su.hy4flash) |o| step.dependOn(&b.addInstallFile(o.getEmittedBin(), "units/hy4flash.o").step);
    step.dependOn(&b.addInstallFile(su.model_load_billing.getEmittedBin(), "units/model_load_billing.o").step);
    step.dependOn(&b.addInstallFile(su.scheduler.getEmittedBin(), "units/scheduler.o").step);
    step.dependOn(&b.addInstallFile(su.host_cli_ops.getEmittedBin(), "units/host_cli_ops.o").step);
    step.dependOn(&b.addInstallFile(su.host_net_tls.getEmittedBin(), "units/host_net_tls.o").step);
    step.dependOn(&b.addInstallFile(su.trunk_kld.getEmittedBin(), "units/trunk_kld.o").step);
    step.dependOn(&b.addInstallFile(su.text_chat.getEmittedBin(), "units/text_chat.o").step);
    step.dependOn(&b.addInstallFile(su.mcp.getEmittedBin(), "units/mcp.o").step);
    if (su.bento) |o| step.dependOn(&b.addInstallFile(o.getEmittedBin(), "units/bento.o").step);
    if (su.bento_tune) |o| step.dependOn(&b.addInstallFile(o.getEmittedBin(), "units/bento_tune.o").step);
    if (su.bento_codecs) |o| step.dependOn(&b.addInstallFile(o.getEmittedBin(), "units/bento_codecs.o").step);
    if (su.bento_dsv41) |o| step.dependOn(&b.addInstallFile(o.getEmittedBin(), "units/bento_dsv41.o").step);
    if (su.bento_qwen4) |o| step.dependOn(&b.addInstallFile(o.getEmittedBin(), "units/bento_qwen4.o").step);
    if (su.bento_mistral5) |o| step.dependOn(&b.addInstallFile(o.getEmittedBin(), "units/bento_mistral5.o").step);
    if (su.bento_hy4) |o| step.dependOn(&b.addInstallFile(o.getEmittedBin(), "units/bento_hy4.o").step);
    step.dependOn(&b.addInstallFile(su.cooler.getEmittedBin(), "units/cooler.o").step);
    step.dependOn(&b.addInstallFile(su.trellis.getEmittedBin(), "units/trellis.o").step);
    step.dependOn(&b.addInstallFile(su.kv_cache_io.getEmittedBin(), "units/kv_cache_io.o").step);
    step.dependOn(&b.addInstallFile(su.expert_io_tp.getEmittedBin(), "units/expert_io_tp.o").step);
    step.dependOn(&b.addInstallFile(su.engram.getEmittedBin(), "units/engram.o").step);
    step.dependOn(&b.addInstallFile(su.media.getEmittedBin(), "units/media.o").step);
    step.dependOn(&b.addInstallFile(su.shared_cells.getEmittedBin(), "units/shared_cells.o").step);
}

fn addSharedUnitsCheck(b: *std.Build, step: *std.Build.Step, su: SharedUnits) void {
    // Longest-pole-first (LPT) order.
    if (su.dsv41_forward) |o| step.dependOn(&b.addObject(.{ .name = "dsv41_forward", .root_module = o.root_module }).step);
    if (su.dsv41_kld_aux) |o| step.dependOn(&b.addObject(.{ .name = "dsv41_kld_aux", .root_module = o.root_module }).step);
    if (su.dsv41) |o| step.dependOn(&b.addObject(.{ .name = "dsv41", .root_module = o.root_module }).step);
    step.dependOn(&b.addObject(.{ .name = "host_http", .root_module = su.host_http.root_module }).step);
    if (su.qwen4_forward) |o| step.dependOn(&b.addObject(.{ .name = "qwen4_forward", .root_module = o.root_module }).step);
    if (su.qwen4_attn) |o| step.dependOn(&b.addObject(.{ .name = "qwen4_attn", .root_module = o.root_module }).step);
    if (su.qwen4) |o| step.dependOn(&b.addObject(.{ .name = "qwen4", .root_module = o.root_module }).step);
    step.dependOn(&b.addObject(.{ .name = "server_api_infer", .root_module = su.server_api_infer.root_module }).step);
    step.dependOn(&b.addObject(.{ .name = "server_api_admin", .root_module = su.server_api_admin.root_module }).step);
    if (su.mistral5_forward) |o| step.dependOn(&b.addObject(.{ .name = "mistral5_forward", .root_module = o.root_module }).step);
    if (su.mistral5) |o| step.dependOn(&b.addObject(.{ .name = "mistral5", .root_module = o.root_module }).step);
    if (su.hy4flash_forward) |o| step.dependOn(&b.addObject(.{ .name = "hy4flash_forward", .root_module = o.root_module }).step);
    if (su.hy4flash_aux) |o| step.dependOn(&b.addObject(.{ .name = "hy4flash_aux", .root_module = o.root_module }).step);
    if (su.hy4flash) |o| step.dependOn(&b.addObject(.{ .name = "hy4flash", .root_module = o.root_module }).step);
    step.dependOn(&b.addObject(.{ .name = "model_load_billing", .root_module = su.model_load_billing.root_module }).step);
    step.dependOn(&b.addObject(.{ .name = "scheduler", .root_module = su.scheduler.root_module }).step);
    step.dependOn(&b.addObject(.{ .name = "host_cli_ops", .root_module = su.host_cli_ops.root_module }).step);
    step.dependOn(&b.addObject(.{ .name = "host_net_tls", .root_module = su.host_net_tls.root_module }).step);
    step.dependOn(&b.addObject(.{ .name = "trunk_kld", .root_module = su.trunk_kld.root_module }).step);
    step.dependOn(&b.addObject(.{ .name = "text_chat", .root_module = su.text_chat.root_module }).step);
    step.dependOn(&b.addObject(.{ .name = "mcp", .root_module = su.mcp.root_module }).step);
    if (su.bento) |o| step.dependOn(&b.addObject(.{ .name = "bento", .root_module = o.root_module }).step);
    if (su.bento_tune) |o| step.dependOn(&b.addObject(.{ .name = "bento_tune", .root_module = o.root_module }).step);
    if (su.bento_codecs) |o| step.dependOn(&b.addObject(.{ .name = "bento_codecs", .root_module = o.root_module }).step);
    if (su.bento_dsv41) |o| step.dependOn(&b.addObject(.{ .name = "bento_dsv41", .root_module = o.root_module }).step);
    if (su.bento_qwen4) |o| step.dependOn(&b.addObject(.{ .name = "bento_qwen4", .root_module = o.root_module }).step);
    if (su.bento_mistral5) |o| step.dependOn(&b.addObject(.{ .name = "bento_mistral5", .root_module = o.root_module }).step);
    if (su.bento_hy4) |o| step.dependOn(&b.addObject(.{ .name = "bento_hy4", .root_module = o.root_module }).step);
    step.dependOn(&b.addObject(.{ .name = "cooler", .root_module = su.cooler.root_module }).step);
    step.dependOn(&b.addObject(.{ .name = "trellis", .root_module = su.trellis.root_module }).step);
    step.dependOn(&b.addObject(.{ .name = "kv_cache_io", .root_module = su.kv_cache_io.root_module }).step);
    step.dependOn(&b.addObject(.{ .name = "expert_io_tp", .root_module = su.expert_io_tp.root_module }).step);
    step.dependOn(&b.addObject(.{ .name = "engram", .root_module = su.engram.root_module }).step);
    step.dependOn(&b.addObject(.{ .name = "media", .root_module = su.media.root_module }).step);
    step.dependOn(&b.addObject(.{ .name = "shared_cells", .root_module = su.shared_cells.root_module }).step);
}

fn addTrellisSourcesModule(
    b: *std.Build,
    build_options_mod: *std.Build.Module,
    device_mod: *std.Build.Module,
    trellis_spec_mod: *std.Build.Module,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    strip: bool,
) *std.Build.Module {
    return b.createModule(.{
        .root_source_file = b.path("src/trellis/sources/root.zig"),
        .target = target,
        .optimize = optimize,
        .strip = strip,
        .link_libc = true,
        .imports = &.{
            .{ .name = "build_options", .module = build_options_mod },
            .{ .name = "sushi_device", .module = device_mod },
            .{ .name = "sushi_trellis_spec", .module = trellis_spec_mod },
        },
    });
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

fn archSelected(archs: []const []const u8, name: []const u8) bool {
    return archs.len == 0 or hasFolder(archs, name);
}

fn bentoArchsSelected(archs: []const []const u8) bool {
    if (archs.len == 0) return true;
    for ([_][]const u8{ "qwen4", "dsv41" }) |req| {
        if (!hasFolder(archs, req)) return false;
    }
    return true;
}

const BentoBuild = struct {
    exe: *std.Build.Step.Compile,
    check_mod: *std.Build.Module,
};

fn addBento(
    b: *std.Build,
    opts_cfg: BuildOptionsConfig,
    archs: []const []const u8,
    engine_digest_mod: *std.Build.Module,
    version_options_mod: *std.Build.Module,
    device_mod: *std.Build.Module,
    trellis_spec_mod: *std.Build.Module,
    mxfp8_mod: *std.Build.Module,
    native_shims: NativeShims,
    shared_units: ?SharedUnits,
    metallib_resolve_obj: ?*std.Build.Step.Compile,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    strip: bool,
    macos_sdk: ?[]const u8,
    macos_sdk_frameworks: ?[]const u8,
) BentoBuild {
    if (shared_units) |su| {
        const link_bento_mistral5 = su.bento_mistral5 != null and archSelected(archs, "mistral5");
        const link_bento_hy4 = su.bento_hy4 != null and archSelected(archs, "hy4flash");
        const bento_link_opts = b.addOptions();
        bento_link_opts.addOption([]const []const u8, "archs", archs);
        bento_link_opts.addOption(bool, "host_tier", false);
        bento_link_opts.addOption(bool, "metallib_codegen", false);
        bento_link_opts.addOption(bool, "include_test_kernels", false);
        bento_link_opts.addOption(bool, "test_seams", false);
        bento_link_opts.addOption(bool, "units", true);
        bento_link_opts.addOption(bool, "link_bento_mistral5", link_bento_mistral5);
        bento_link_opts.addOption(bool, "link_bento_hy4", link_bento_hy4);
        const bento_link_opts_mod = bento_link_opts.createModule();
        bento_link_opts_mod.strip = strip;

        const unit_host_mod = b.createModule(.{
            .root_source_file = b.path("src/bento_link_host.zig"),
            .target = target,
            .optimize = optimize,
            .strip = strip,
            .link_libc = true,
            .imports = &.{
                .{ .name = "build_options", .module = bento_link_opts_mod },
                .{ .name = "sushi_device", .module = device_mod },
                .{ .name = "sushi_trellis_spec", .module = trellis_spec_mod },
            },
        });
        _ = addTrellisClientModule(b, unit_host_mod, device_mod, trellis_spec_mod, target, optimize, strip);
        unit_host_mod.addImport("module_root", unit_host_mod);
        _ = macos_sdk;
        const bento_imports: []const std.Build.Module.Import = &.{
            .{ .name = "bento_host", .module = unit_host_mod },
            .{ .name = "sushi_device", .module = device_mod },
            .{ .name = "engine_digest", .module = engine_digest_mod },
            .{ .name = "version_options", .module = version_options_mod },
        };
        const check_mod = b.createModule(.{
            .root_source_file = b.path("src/bento_main.zig"),
            .target = target,
            .optimize = optimize,
            .strip = strip,
            .link_libc = true,
            .imports = bento_imports,
        });
        const bento_mod = b.createModule(.{
            .root_source_file = b.path("src/bento_main.zig"),
            .target = target,
            .optimize = optimize,
            .strip = strip,
            .link_libc = true,
            .imports = bento_imports,
        });
        // Zero MLX, zero libc++, zero webp/stb/AVFoundation/ImageIO/webui; zero second compilation of shared units.
        bento_mod.linkLibrary(native_shims.volume_space);
        linkApple(bento_mod, macos_sdk_frameworks);
        if (target.result.os.tag == .macos) bento_mod.linkFramework("Accelerate", .{});
        attachTpShim(bento_mod, native_shims.tp);
        bento_mod.addObject(su.dsv41_forward.?);
        bento_mod.addObject(su.dsv41_kld_aux.?);
        bento_mod.addObject(su.dsv41.?);
        bento_mod.addObject(su.qwen4_forward.?);
        bento_mod.addObject(su.qwen4_attn.?);
        bento_mod.addObject(su.qwen4.?);
        bento_mod.addObject(su.bento.?);
        bento_mod.addObject(su.bento_tune.?);
        bento_mod.addObject(su.bento_codecs.?);
        bento_mod.addObject(su.bento_dsv41.?);
        bento_mod.addObject(su.bento_qwen4.?);
        if (link_bento_mistral5) bento_mod.addObject(su.bento_mistral5.?);
        if (link_bento_hy4) bento_mod.addObject(su.bento_hy4.?);
        bento_mod.addObject(su.cooler);
        bento_mod.addObject(su.trellis);
        bento_mod.addObject(su.trunk_kld);
        bento_mod.addObject(su.text_chat);
        bento_mod.addObject(su.kv_cache_io);
        bento_mod.addObject(su.expert_io_tp);
        bento_mod.addObject(su.engram);
        bento_mod.addObject(su.shared_cells);
        bento_mod.addObject(metallib_resolve_obj.?);
        const exe = b.addExecutable(.{ .name = "bento", .root_module = bento_mod });
        exe.stack_size = 32 * 1024 * 1024;
        return .{ .exe = exe, .check_mod = check_mod };
    }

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
            .{ .name = "sushi_device", .module = device_mod },
            .{ .name = "sushi_trellis_spec", .module = trellis_spec_mod },
            .{ .name = "sushi_mxfp8", .module = mxfp8_mod },
        },
    });
    host_mod.addImport("module_root", host_mod);
    // Zero MLX, zero libc++, zero webp/stb/AVFoundation/ImageIO/webui.
    host_mod.linkLibrary(native_shims.volume_space);
    linkApple(host_mod, macos_sdk_frameworks);
    attachTpShim(host_mod, native_shims.tp);

    const trellis_mod = addTrellisModule(b, host_mod, device_mod, trellis_spec_mod, target, optimize, strip);
    const bento_core_mod = addBentoModule(b, host_mod, trellis_mod, device_mod, mxfp8_mod, target, optimize, strip);

    const bento_mod = b.createModule(.{
        .root_source_file = b.path("src/bento_main.zig"),
        .target = target,
        .optimize = optimize,
        .strip = strip,
        .link_libc = true,
        .imports = &.{
            .{ .name = "bento_host", .module = host_mod },
            .{ .name = "sushi_bento", .module = bento_core_mod },
            .{ .name = "sushi_device", .module = device_mod },
            .{ .name = "engine_digest", .module = engine_digest_mod },
            .{ .name = "version_options", .module = version_options_mod },
        },
    });
    const exe = b.addExecutable(.{ .name = "bento", .root_module = bento_mod });
    exe.stack_size = 32 * 1024 * 1024;
    return .{ .exe = exe, .check_mod = bento_mod };
}

const UnitCheckCfg = struct {
    target: std.Build.ResolvedTarget,
    folders: []const []const u8,
    build_bento: bool,
    macos_sdk: ?[]const u8,
    reuse_units: ?SharedUnits,
    reuse_metallib_resolve: ?*std.Build.Step.Compile,
};

fn addUnitChecks(b: *std.Build, cfg: UnitCheckCfg) void {
    const closure_strict = b.option(bool, "unit-closure-strict", "Fail `zig build unit-closure` on forbidden cross-unit imports (all units)") orelse false;
    const closure_run = b.addSystemCommand(if (closure_strict)
        &.{ "python3", "scripts/unit_closure.py", "--strict" }
    else
        &.{ "python3", "scripts/unit_closure.py", "--report", "--enforce", "shared_cells,sushibar,gen-metallib,cooler,trellis,text_chat,kv_cache_io,expert_io_tp,qwen4,qwen4_forward,qwen4_attn,dsv41,dsv41_forward,dsv41_kld_aux,mistral5,mistral5_forward,hy4flash,hy4flash_forward,hy4flash_aux,bento,bento_tune,bento_codecs,bento_qwen4,bento_dsv41,bento_mistral5,bento_hy4,engram,media,server_api_infer,server_api_admin,scheduler,model_load_billing,trunk_kld,host_http,host_net_tls,host_cli_ops,mcp" });
    closure_run.setCwd(b.path("."));
    closure_run.has_side_effects = true;
    const closure_step = b.step("unit-closure", "Audit per-unit @import closures, SCCs, and cross-unit leaks (scripts/unit_closure.py)");
    closure_step.dependOn(&closure_run.step);

    const units_check_step = b.step("units-check", "Audit Debug -Dunits `.o` files for duplicated mutable globals (scripts/unit_globals.py)");
    if (b.option([]const u8, "units-dir", "Directory of Debug `.o` unit files for `zig build units-check`")) |units_dir| {
        const globals_run = b.addSystemCommand(&.{ "python3", "scripts/unit_globals.py", "--verbose", units_dir });
        globals_run.setCwd(b.path("."));
        globals_run.has_side_effects = true;
        units_check_step.dependOn(&globals_run.step);
        return;
    }

    // Build Debug unstripped `.o` objects (Debug preserves Zig symbol names for `nm -m`)
    // for all active `-Dunits=true` units (`host.o`, `engine.o`, `cooler.o`, `trellis.o`, per-arch `.o`, `bento.o`, `metallib_resolve.o`).
    const su = cfg.reuse_units orelse blk: {
        const dbg_opt: std.builtin.OptimizeMode = .debug;
        const dbg_strip = false;
        const dbg_stb = addCHeaderModule(b, b.path("lib/stb_image.h"), b.path("lib"), cfg.target, dbg_opt, dbg_strip);
        const dbg_webp = addWebpAbiModule(b, cfg.target, dbg_opt, dbg_strip);
        const dbg_device = addDeviceModule(b, cfg.target, dbg_opt, dbg_strip);
        const dbg_trellis_spec = addTrellisSpecModule(b, cfg.target, dbg_opt, dbg_strip);
        const dbg_mxfp8 = addMxfp8Module(b, cfg.target, dbg_opt, dbg_strip);
        const dbg_webui = webui_gen.addWebuiModule(b, cfg.target, dbg_opt, dbg_strip);
        const dbg_tp = addTpShim(b, cfg.target, dbg_opt, dbg_strip, cfg.macos_sdk).mod;

        break :blk addSharedUnits(b, .{
            .target = cfg.target,
            .optimize = dbg_opt,
            .strip = dbg_strip,
            .folders = cfg.folders,
            .archs = &.{},
            .build_bento = cfg.build_bento,
            .webui_mod = dbg_webui,
            .stb_mod = dbg_stb,
            .webp_mod = dbg_webp,
            .device_mod = dbg_device,
            .trellis_spec_mod = dbg_trellis_spec,
            .mxfp8_mod = dbg_mxfp8,
            .tp_shim_mod = dbg_tp,
            .macos_sdk = cfg.macos_sdk,
        });
    };

    const dbg_mr = cfg.reuse_metallib_resolve orelse blk: {
        const dbg_opt: std.builtin.OptimizeMode = .debug;
        const dbg_strip = false;
        const dbg_device = addDeviceModule(b, cfg.target, dbg_opt, dbg_strip);
        const dbg_trellis_spec = addTrellisSpecModule(b, cfg.target, dbg_opt, dbg_strip);
        const dbg_mr_trellis_sources = addTrellisSourcesModule(b, su.unit_opts_mod, dbg_device, dbg_trellis_spec, cfg.target, dbg_opt, dbg_strip);
        const dbg_mr_mod = b.createModule(.{
            .root_source_file = b.path("src/metallib_resolve_unit.zig"),
            .target = cfg.target,
            .optimize = dbg_opt,
            .strip = dbg_strip,
            .link_libc = true,
            .imports = &.{
                .{ .name = "build_options", .module = su.unit_opts_mod },
                .{ .name = "sushi_device", .module = dbg_device },
                .{ .name = "sushi_trellis_sources", .module = dbg_mr_trellis_sources },
            },
        });
        break :blk b.addObject(.{ .name = "metallib_resolve", .root_module = dbg_mr_mod });
    };

    const globals_run = b.addSystemCommand(&.{ "python3", "scripts/unit_globals.py", "--verbose" });
    if (su.dsv41_forward) |o| globals_run.addFileArg(o.getEmittedBin());
    if (su.dsv41_kld_aux) |o| globals_run.addFileArg(o.getEmittedBin());
    if (su.dsv41) |o| globals_run.addFileArg(o.getEmittedBin());
    globals_run.addFileArg(su.host_http.getEmittedBin());
    if (su.qwen4_forward) |o| globals_run.addFileArg(o.getEmittedBin());
    if (su.qwen4_attn) |o| globals_run.addFileArg(o.getEmittedBin());
    if (su.qwen4) |o| globals_run.addFileArg(o.getEmittedBin());
    globals_run.addFileArg(su.server_api_infer.getEmittedBin());
    globals_run.addFileArg(su.server_api_admin.getEmittedBin());
    if (su.mistral5_forward) |o| globals_run.addFileArg(o.getEmittedBin());
    if (su.mistral5) |o| globals_run.addFileArg(o.getEmittedBin());
    if (su.hy4flash_forward) |o| globals_run.addFileArg(o.getEmittedBin());
    if (su.hy4flash_aux) |o| globals_run.addFileArg(o.getEmittedBin());
    if (su.hy4flash) |o| globals_run.addFileArg(o.getEmittedBin());
    globals_run.addFileArg(su.model_load_billing.getEmittedBin());
    globals_run.addFileArg(su.scheduler.getEmittedBin());
    globals_run.addFileArg(su.host_cli_ops.getEmittedBin());
    globals_run.addFileArg(su.host_net_tls.getEmittedBin());
    globals_run.addFileArg(su.trunk_kld.getEmittedBin());
    globals_run.addFileArg(su.text_chat.getEmittedBin());
    globals_run.addFileArg(su.mcp.getEmittedBin());
    if (su.bento) |o| globals_run.addFileArg(o.getEmittedBin());
    if (su.bento_tune) |o| globals_run.addFileArg(o.getEmittedBin());
    if (su.bento_codecs) |o| globals_run.addFileArg(o.getEmittedBin());
    if (su.bento_dsv41) |o| globals_run.addFileArg(o.getEmittedBin());
    if (su.bento_qwen4) |o| globals_run.addFileArg(o.getEmittedBin());
    if (su.bento_mistral5) |o| globals_run.addFileArg(o.getEmittedBin());
    if (su.bento_hy4) |o| globals_run.addFileArg(o.getEmittedBin());
    globals_run.addFileArg(su.cooler.getEmittedBin());
    globals_run.addFileArg(su.trellis.getEmittedBin());
    globals_run.addFileArg(su.kv_cache_io.getEmittedBin());
    globals_run.addFileArg(su.expert_io_tp.getEmittedBin());
    globals_run.addFileArg(su.engram.getEmittedBin());
    globals_run.addFileArg(su.media.getEmittedBin());
    globals_run.addFileArg(su.shared_cells.getEmittedBin());
    globals_run.addFileArg(dbg_mr.getEmittedBin());
    globals_run.setCwd(b.path("."));
    globals_run.has_side_effects = true;
    units_check_step.dependOn(&globals_run.step);

    // Also audit Debug unstripped `*_test.o` (`test_seams = true`) objects for duplicated mutable
    // test-seam globals (`zig build test-units-check`).
    const test_units_check_step = b.step("test-units-check", "Audit Debug -Dunits `*_test.o` files for duplicated mutable globals (scripts/unit_globals.py)");
    {
        const dbg_opt: std.builtin.OptimizeMode = .debug;
        const dbg_strip = false;
        const dbg_stb = addCHeaderModule(b, b.path("lib/stb_image.h"), b.path("lib"), cfg.target, dbg_opt, dbg_strip);
        const dbg_webp = addWebpAbiModule(b, cfg.target, dbg_opt, dbg_strip);
        const dbg_device = addDeviceModule(b, cfg.target, dbg_opt, dbg_strip);
        const dbg_trellis_spec = addTrellisSpecModule(b, cfg.target, dbg_opt, dbg_strip);
        const dbg_mxfp8 = addMxfp8Module(b, cfg.target, dbg_opt, dbg_strip);
        const dbg_webui = webui_gen.addWebuiModule(b, cfg.target, dbg_opt, dbg_strip);
        const dbg_tp = addTpShim(b, cfg.target, dbg_opt, dbg_strip, cfg.macos_sdk).mod;
        const tsu = addTestSharedUnits(b, .{
            .target = cfg.target,
            .optimize = dbg_opt,
            .strip = dbg_strip,
            .folders = cfg.folders,
            .archs = &.{},
            .build_bento = cfg.build_bento,
            .webui_mod = dbg_webui,
            .stb_mod = dbg_stb,
            .webp_mod = dbg_webp,
            .device_mod = dbg_device,
            .trellis_spec_mod = dbg_trellis_spec,
            .mxfp8_mod = dbg_mxfp8,
            .tp_shim_mod = dbg_tp,
            .macos_sdk = cfg.macos_sdk,
        }, &.{});
        const t_globals = b.addSystemCommand(&.{
            "python3",
            "scripts/unit_globals.py",
            "--verbose",
            "--owners",
            "shared_cells_test,text_chat_test,cooler_test,trellis_test,engram_test,media_test,kv_cache_io_test,expert_io_tp_test,scheduler_test,model_load_billing_test,trunk_kld_test,host_net_tls_test,host_cli_ops_test,mcp_test,server_api_infer_test,server_api_admin_test,bento_codecs_test,qwen4_forward_test,qwen4_attn_test,qwen4_test,dsv41_forward_test,dsv41_kld_aux_test,dsv41_test,mistral5_forward_test,mistral5_test,hy4flash_forward_test,hy4flash_aux_test,hy4flash_test,metallib_resolve_test",
        });
        if (tsu.dsv41_forward) |o| t_globals.addFileArg(o.getEmittedBin());
        if (tsu.dsv41_kld_aux) |o| t_globals.addFileArg(o.getEmittedBin());
        if (tsu.dsv41) |o| t_globals.addFileArg(o.getEmittedBin());
        if (tsu.qwen4_forward) |o| t_globals.addFileArg(o.getEmittedBin());
        if (tsu.qwen4_attn) |o| t_globals.addFileArg(o.getEmittedBin());
        if (tsu.qwen4) |o| t_globals.addFileArg(o.getEmittedBin());
        if (tsu.mistral5_forward) |o| t_globals.addFileArg(o.getEmittedBin());
        if (tsu.mistral5) |o| t_globals.addFileArg(o.getEmittedBin());
        if (tsu.hy4flash_forward) |o| t_globals.addFileArg(o.getEmittedBin());
        if (tsu.hy4flash_aux) |o| t_globals.addFileArg(o.getEmittedBin());
        if (tsu.hy4flash) |o| t_globals.addFileArg(o.getEmittedBin());
        t_globals.addFileArg(tsu.model_load_billing.getEmittedBin());
        t_globals.addFileArg(tsu.scheduler.getEmittedBin());
        t_globals.addFileArg(tsu.trunk_kld.getEmittedBin());
        t_globals.addFileArg(tsu.host_net_tls.getEmittedBin());
        t_globals.addFileArg(tsu.host_cli_ops.getEmittedBin());
        t_globals.addFileArg(tsu.mcp.getEmittedBin());
        t_globals.addFileArg(tsu.server_api_infer.getEmittedBin());
        t_globals.addFileArg(tsu.server_api_admin.getEmittedBin());
        t_globals.addFileArg(tsu.text_chat.getEmittedBin());
        if (tsu.bento_codecs) |o| t_globals.addFileArg(o.getEmittedBin());
        t_globals.addFileArg(tsu.cooler.getEmittedBin());
        t_globals.addFileArg(tsu.trellis.getEmittedBin());
        t_globals.addFileArg(tsu.kv_cache_io.getEmittedBin());
        t_globals.addFileArg(tsu.expert_io_tp.getEmittedBin());
        t_globals.addFileArg(tsu.engram.getEmittedBin());
        t_globals.addFileArg(tsu.media.getEmittedBin());
        t_globals.addFileArg(tsu.shared_cells.getEmittedBin());
        t_globals.addFileArg(tsu.metallib_resolve.getEmittedBin());
        t_globals.setCwd(b.path("."));
        t_globals.has_side_effects = true;
        test_units_check_step.dependOn(&t_globals.step);
    }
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

fn addUbench(
    b: *std.Build,
    build_options: *std.Build.Step.Options,
    archs: []const []const u8,
    engine_tree: *const engine_digest.TreeHashes,
    tp_shim: TpShim,
    volume_space: *std.Build.Step.Compile,
    shared_units: ?SharedUnits,
    metallib_resolve_ubench_obj: ?*std.Build.Step.Compile,
    target: std.Build.ResolvedTarget,
    strip_opt: ?bool,
    macos_sdk_frameworks: ?[]const u8,
) *std.Build.Step.Compile {
    const ubench_strip = resolveStrip(strip_opt, .ReleaseFast);
    const stamp_run = b.addSystemCommand(&.{ "sh", "-c", stamp_script });
    stamp_run.setCwd(b.path("."));
    stamp_run.has_side_effects = true;
    const stamp = b.createModule(.{
        .root_source_file = stamp_run.captureStdOut(.{ .basename = "ubench_stamp.zig" }),
        .strip = ubench_strip,
    });
    const use_units = shared_units != null and metallib_resolve_ubench_obj != null;
    const opts_mod = if (use_units) blk: {
        const o = addBuildOptions(b, .{ .tool = "", .units = true }, archs, false, true, false);
        o.addOption(bool, "unit_extern_metallib", true);
        o.addOption(bool, "unit_local_cooler", false);
        o.addOption(bool, "unit_local_trellis", true);
        o.addOption(bool, "unit_local_text_chat", false);
        o.addOption(bool, "unit_local_engram", false);
        o.addOption(bool, "unit_local_media", false);
        o.addOption(bool, "unit_local_kv_cache_io", false);
        // Keep `expert_io_tp` local because `unit_local_trellis = true` (no `trellis.o`), so
        // `expert_io_tp.o` would have unresolved `_sushi_trellis_*` externs; `test_units_host`
        // exports `_sushi_expert_io_tp_*` locally for `engram.o`.
        o.addOption(bool, "unit_local_expert_io_tp", true);
        o.addOption(bool, "unit_local_bento_codecs", true);
        o.addOption(bool, "unit_local_scheduler", true);
        o.addOption(bool, "unit_local_model_load_billing", true);
        o.addOption(bool, "unit_local_trunk_kld", true);
        o.addOption(bool, "unit_local_host_net_tls", true);
        o.addOption(bool, "unit_local_server_api_infer", true);
        o.addOption(bool, "unit_local_server_api_admin", true);
        o.addOption(bool, "unit_local_host_cli_ops", true);
        o.addOption(bool, "unit_local_mcp", true);
        o.addOption(bool, "unit_local_dsv41", true);
        o.addOption(bool, "unit_local_dsv41_forward", true);
        o.addOption(bool, "unit_local_dsv41_kld_aux", true);
        o.addOption(bool, "unit_local_qwen4", true);
        o.addOption(bool, "unit_local_qwen4_forward", true);
        o.addOption(bool, "unit_local_qwen4_attn", true);
        o.addOption(bool, "unit_local_mistral5", true);
        o.addOption(bool, "unit_local_mistral5_forward", true);
        o.addOption(bool, "unit_local_hy4flash", true);
        o.addOption(bool, "unit_local_hy4flash_forward", true);
        o.addOption(bool, "unit_local_hy4flash_aux", true);
        const om = o.createModule();
        om.strip = ubench_strip;
        break :blk om;
    } else if (metallib_resolve_ubench_obj != null) blk: {
        const o = addBuildOptions(b, .{ .tool = "", .units = false }, archs, false, true, false);
        o.addOption(bool, "unit_extern_metallib", true);
        const om = o.createModule();
        om.strip = ubench_strip;
        break :blk om;
    } else blk: {
        const om = build_options.createModule();
        om.strip = ubench_strip;
        break :blk om;
    };
    const ubench_engine_digest_mod = engine_digest.addOptionsModule(b, engine_tree, .{
        .host_tier = false,
        .include_test_kernels = true,
    }, ubench_strip);
    const ubench_device = addDeviceModule(b, target, .ReleaseFast, ubench_strip);
    const ubench_trellis_spec = addTrellisSpecModule(b, target, .ReleaseFast, ubench_strip);
    const ubench_mxfp8 = addMxfp8Module(b, target, .ReleaseFast, ubench_strip);
    const mod = b.createModule(.{
        .root_source_file = b.path("src/ubench_main.zig"),
        .target = target,
        .optimize = .ReleaseFast,
        .strip = ubench_strip,
        .link_libc = true,
        .imports = &.{
            .{ .name = "build_options", .module = opts_mod },
            .{ .name = "engine_digest", .module = ubench_engine_digest_mod },
            .{ .name = "ubench_stamp", .module = stamp },
            .{ .name = "sushi_device", .module = ubench_device },
            .{ .name = "sushi_trellis_spec", .module = ubench_trellis_spec },
            .{ .name = "sushi_mxfp8", .module = ubench_mxfp8 },
        },
    });
    mod.addImport("module_root", mod);
    const trellis = addTrellisModule(b, mod, ubench_device, ubench_trellis_spec, target, .ReleaseFast, ubench_strip);
    mod.addImport("sushi_bento", addBentoModule(b, mod, trellis, ubench_device, ubench_mxfp8, target, .ReleaseFast, ubench_strip));
    mod.addImport("sushi_trellis_ubench", b.createModule(.{
        .root_source_file = b.path("src/trellis_ubench/root.zig"),
        .target = target,
        .optimize = .ReleaseFast,
        .strip = ubench_strip,
        .imports = &.{
            .{ .name = "tensor_host", .module = mod },
            .{ .name = "sushi_trellis", .module = trellis },
            .{ .name = "sushi_device", .module = ubench_device },
        },
    }));
    linkApple(mod, macos_sdk_frameworks);
    mod.linkLibrary(volume_space);
    attachTpShim(mod, tp_shim);
    if (use_units) {
        const su = shared_units.?;
        mod.addObject(su.text_chat);
        mod.addObject(su.cooler);
        mod.addObject(su.engram);
        mod.addObject(su.media);
        mod.addObject(su.kv_cache_io);
        mod.addObject(su.shared_cells);
        mod.addObject(metallib_resolve_ubench_obj.?);
    } else if (metallib_resolve_ubench_obj) |mr| {
        mod.addObject(mr);
    }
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
) void {
    _ = b;
    mod.linkLibrary(native_shims.media);
    mod.linkLibrary(native_shims.volume_space);
    linkVideoFrames(mod);
    linkImageIO(mod, target);
    mod.addObject(webp_obj);
    linkApple(mod, macos_sdk_frameworks);
    attachTpShim(mod, native_shims.tp);
}

const TestEnv = struct {
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    strip: bool,
    macos_sdk_frameworks: ?[]const u8,
    opts_cfg: BuildOptionsConfig,
    archs: []const []const u8,
    build_options_mod: *std.Build.Module,
    engine_digest_mod: *std.Build.Module,
    version_options_mod: *std.Build.Module,
    webui_mod: *std.Build.Module,
    stb_mod: *std.Build.Module,
    webp_mod: *std.Build.Module,
    webp_obj: *std.Build.Step.Compile,
    native_shims: NativeShims,
    device_mod: *std.Build.Module,
    trellis_spec_mod: *std.Build.Module,
    mxfp8_mod: *std.Build.Module,
    test_shared_units: ?TestSharedUnits,
};

/// Per-test-binary unit locality policy under `-Dunits=true`: any domain whose own inline
/// `test "..."` blocks are exercised by this binary stays compiled locally (`true`), while every
/// other domain links the precompiled `*_test.o` object (`test_seams = true`).
const TestLocalUnits = struct {
    cooler: bool = false,
    trellis: bool = false,
    text_chat: bool = false,
    engram: bool = false,
    media: bool = false,
    kv_cache_io: bool = false,
    expert_io_tp: bool = false,
    scheduler: bool = false,
    model_load_billing: bool = false,
    trunk_kld: bool = false,
    bento_codecs: bool = false,
    server_api: bool = true,
    host_net_tls: bool = true,
    host_cli_ops: bool = true,
    mcp: bool = true,
    dsv41: bool = false,
    dsv41_forward: bool = false,
    dsv41_kld_aux: bool = false,
    qwen4: bool = false,
    qwen4_forward: bool = false,
    qwen4_attn: bool = false,
    mistral5: bool = false,
    mistral5_forward: bool = false,
    hy4flash: bool = false,
    hy4flash_forward: bool = false,
    hy4flash_aux: bool = false,
    link_archs: bool = true,
    link_engram: bool = true,
    link_media: bool = true,
    link_kv_cache_io: bool = true,
    link_expert_io_tp: bool = true,
    link_scheduler: bool = true,
    link_model_load_billing: bool = true,
    link_trunk_kld: bool = true,
    link_text_chat: bool = true,
    link_trellis: bool = true,
    link_bento_codecs: bool = false,
    link_server_units: bool = false,
};

fn domainBuildPriority(name: []const u8) u16 {
    if (std.mem.eql(u8, name, "deepseek")) return 97;
    if (std.mem.eql(u8, name, "qwen")) return 95;
    if (std.mem.eql(u8, name, "deepseek-generate")) return 93;
    if (std.mem.eql(u8, name, "server")) return 91;
    if (std.mem.eql(u8, name, "qwen-ext")) return 89;
    if (std.mem.eql(u8, name, "kernels")) return 87;
    if (std.mem.eql(u8, name, "load")) return 85;
    if (std.mem.eql(u8, name, "load-expert")) return 83;
    if (std.mem.eql(u8, name, "server-cli")) return 81;
    if (std.mem.eql(u8, name, "generate")) return 79;
    if (std.mem.eql(u8, name, "prefix-cache")) return 75;
    if (std.mem.eql(u8, name, "mistral5")) return 55;
    if (std.mem.eql(u8, name, "hy4")) return 54;
    if (std.mem.eql(u8, name, "cooler")) return 52;
    if (std.mem.eql(u8, name, "cooler-requests")) return 50;
    return 40;
}

fn domainLocalUnits(name: []const u8) TestLocalUnits {
    if (std.mem.eql(u8, name, "kernels")) return .{ .cooler = true };
    if (std.mem.eql(u8, name, "deepseek")) return .{ .dsv41 = true, .dsv41_forward = true, .dsv41_kld_aux = true, .expert_io_tp = true };
    if (std.mem.eql(u8, name, "deepseek-generate")) return .{ .link_bento_codecs = true };
    if (std.mem.eql(u8, name, "qwen")) return .{ .qwen4 = true, .qwen4_forward = true, .qwen4_attn = true, .engram = true };
    if (std.mem.eql(u8, name, "qwen-ext")) return .{ .qwen4 = true, .qwen4_forward = true, .qwen4_attn = true };
    if (std.mem.eql(u8, name, "mistral5")) return .{ .mistral5 = true, .mistral5_forward = true };
    if (std.mem.eql(u8, name, "hy4")) return .{ .hy4flash = true, .hy4flash_forward = true, .hy4flash_aux = true };
    if (std.mem.eql(u8, name, "prefix-cache")) return .{ .kv_cache_io = true };
    if (std.mem.eql(u8, name, "generate")) return .{ .scheduler = true };
    if (std.mem.eql(u8, name, "load")) return .{ .engram = true, .model_load_billing = true };
    if (std.mem.eql(u8, name, "load-expert")) return .{ .expert_io_tp = true, .trunk_kld = true };
    if (std.mem.eql(u8, name, "server")) return .{ .server_api = true, .host_net_tls = false, .host_cli_ops = false, .mcp = false, .link_server_units = true };
    if (std.mem.eql(u8, name, "server-cli")) return .{ .server_api = false, .host_net_tls = true, .host_cli_ops = true, .mcp = false, .media = true, .link_server_units = true };
    // Black-box Cooler contract binaries (`cooler`, `cooler-requests`) drive `scheduler.*` through
    // the `test_seams`-only `sushi_scheduler_test_*` bridge in `scheduler_test.o`, sharing every
    // single unit (`scheduler`, `kv_cache_io`, `expert_io_tp`, `model_load_billing`, `trunk_kld`,
    // all 8 arch units, `cooler`, `trellis`, `text_chat`, `engram`, `media`, and `shared_cells`).
    return .{};
}

const TestBundle = struct {
    root: *std.Build.Module,
    trellis: *std.Build.Module,
    bento: ?*std.Build.Module,
};

fn makeTestModule(
    env: TestEnv,
    root_path: []const u8,
    needs_version: bool,
    needs_webui: bool,
    needs_bento: bool,
    scoped_arch: ?[]const u8,
    local: TestLocalUnits,
    needs_bento_dsv41: bool,
) TestBundle {
    const b = env.b;
    const mod_archs = if (env.test_shared_units == null and scoped_arch != null)
        b.allocator.dupe([]const u8, &.{scoped_arch.?}) catch @panic("OOM")
    else
        env.archs;
    const domain_opts_mod = if (env.test_shared_units != null) blk: {
        const o = addBuildOptions(b, .{ .tool = env.opts_cfg.tool, .units = true }, mod_archs, false, true, true);
        o.addOption(bool, "unit_extern_metallib", true);
        o.addOption(bool, "unit_local_cooler", local.cooler);
        o.addOption(bool, "unit_local_trellis", local.trellis);
        o.addOption(bool, "unit_local_text_chat", local.text_chat);
        o.addOption(bool, "unit_local_engram", local.engram);
        o.addOption(bool, "unit_local_media", local.media);
        o.addOption(bool, "unit_local_kv_cache_io", local.kv_cache_io);
        o.addOption(bool, "unit_local_expert_io_tp", local.expert_io_tp);
        o.addOption(bool, "unit_local_bento_codecs", local.bento_codecs or env.test_shared_units.?.bento_codecs == null);
        o.addOption(bool, "unit_local_scheduler", local.scheduler);
        o.addOption(bool, "unit_local_model_load_billing", local.model_load_billing);
        o.addOption(bool, "unit_local_trunk_kld", local.trunk_kld);
        o.addOption(bool, "unit_local_host_net_tls", local.host_net_tls);
        o.addOption(bool, "unit_local_server_api_infer", local.server_api);
        o.addOption(bool, "unit_local_server_api_admin", local.server_api);
        o.addOption(bool, "unit_local_host_cli_ops", local.host_cli_ops);
        o.addOption(bool, "unit_local_mcp", local.mcp);
        o.addOption(bool, "unit_local_dsv41", local.dsv41);
        o.addOption(bool, "unit_local_dsv41_forward", local.dsv41_forward);
        o.addOption(bool, "unit_local_dsv41_kld_aux", local.dsv41_kld_aux);
        o.addOption(bool, "unit_local_qwen4", local.qwen4);
        o.addOption(bool, "unit_local_qwen4_forward", local.qwen4_forward);
        o.addOption(bool, "unit_local_qwen4_attn", local.qwen4_attn);
        o.addOption(bool, "unit_local_mistral5", local.mistral5);
        o.addOption(bool, "unit_local_mistral5_forward", local.mistral5_forward);
        o.addOption(bool, "unit_local_hy4flash", local.hy4flash);
        o.addOption(bool, "unit_local_hy4flash_forward", local.hy4flash_forward);
        o.addOption(bool, "unit_local_hy4flash_aux", local.hy4flash_aux);
        const m_opts = o.createModule();
        m_opts.strip = env.strip;
        break :blk m_opts;
    } else if (scoped_arch != null) blk: {
        const m_opts = addBuildOptions(b, env.opts_cfg, mod_archs, false, true, true).createModule();
        m_opts.strip = env.strip;
        break :blk m_opts;
    } else env.build_options_mod;

    const m = b.createModule(.{
        .root_source_file = b.path(root_path),
        .target = env.target,
        .optimize = env.optimize,
        .strip = env.strip,
        .link_libc = true,
        .imports = &.{
            .{ .name = "build_options", .module = domain_opts_mod },
            .{ .name = "engine_digest", .module = env.engine_digest_mod },
            .{ .name = "stb", .module = env.stb_mod },
            .{ .name = "webp", .module = env.webp_mod },
            .{ .name = "sushi_device", .module = env.device_mod },
            .{ .name = "sushi_trellis_spec", .module = env.trellis_spec_mod },
            .{ .name = "sushi_mxfp8", .module = env.mxfp8_mod },
        },
    });
    m.addImport("module_root", m);
    if (needs_version) m.addImport("version_options", env.version_options_mod);
    if (needs_webui) m.addImport("webui_generated", env.webui_mod);
    attachEngineDeps(b, m, env.webp_obj, env.native_shims, env.target, env.macos_sdk_frameworks);
    const trellis = if (env.test_shared_units != null and !local.trellis)
        addTrellisClientModule(b, m, env.device_mod, env.trellis_spec_mod, env.target, env.optimize, env.strip)
    else
        addTrellisModule(b, m, env.device_mod, env.trellis_spec_mod, env.target, env.optimize, env.strip);
    if (env.test_shared_units) |tsu| {
        // Longest-pole-first (LPT) object registration so shared `*_test.o` heavy poles launch first.
        if (local.link_archs) {
            if (!local.dsv41_forward) addSelectedArchObject(m, tsu.dsv41_forward, mod_archs, "dsv41");
            if (!local.dsv41_kld_aux) addSelectedArchObject(m, tsu.dsv41_kld_aux, mod_archs, "dsv41");
            if (!local.dsv41) addSelectedArchObject(m, tsu.dsv41, mod_archs, "dsv41");
            if (!local.qwen4_forward) addSelectedArchObject(m, tsu.qwen4_forward, mod_archs, "qwen4");
            if (!local.qwen4_attn) addSelectedArchObject(m, tsu.qwen4_attn, mod_archs, "qwen4");
            if (!local.qwen4) addSelectedArchObject(m, tsu.qwen4, mod_archs, "qwen4");
            if (!local.mistral5_forward) addSelectedArchObject(m, tsu.mistral5_forward, mod_archs, "mistral5");
            if (!local.mistral5) addSelectedArchObject(m, tsu.mistral5, mod_archs, "mistral5");
            if (!local.hy4flash_forward) addSelectedArchObject(m, tsu.hy4flash_forward, mod_archs, "hy4flash");
            if (!local.hy4flash_aux) addSelectedArchObject(m, tsu.hy4flash_aux, mod_archs, "hy4flash");
            if (!local.hy4flash) addSelectedArchObject(m, tsu.hy4flash, mod_archs, "hy4flash");
        }
        if (local.link_text_chat and !local.text_chat) m.addObject(tsu.text_chat);
        if (local.link_kv_cache_io and !local.kv_cache_io) m.addObject(tsu.kv_cache_io);
        if (local.link_scheduler and !local.scheduler) m.addObject(tsu.scheduler);
        if (local.link_model_load_billing and !local.model_load_billing) m.addObject(tsu.model_load_billing);
        if (local.link_expert_io_tp and !local.expert_io_tp) m.addObject(tsu.expert_io_tp);
        if (local.link_trunk_kld and !local.trunk_kld) m.addObject(tsu.trunk_kld);
        if (!local.cooler) m.addObject(tsu.cooler);
        if (local.link_trellis and !local.trellis) m.addObject(tsu.trellis);
        if (local.link_bento_codecs and !local.bento_codecs) {
            if (tsu.bento_codecs) |bc| m.addObject(bc);
        }
        if (local.link_engram and !local.engram) m.addObject(tsu.engram);
        if (local.link_media and !local.media) m.addObject(tsu.media);
        if (local.link_server_units) {
            if (!local.server_api) {
                m.addObject(tsu.server_api_infer);
                m.addObject(tsu.server_api_admin);
            }
            if (!local.host_net_tls) m.addObject(tsu.host_net_tls);
            if (!local.host_cli_ops) m.addObject(tsu.host_cli_ops);
            if (!local.mcp) m.addObject(tsu.mcp);
        }
        m.addObject(tsu.shared_cells);
        m.addObject(tsu.metallib_resolve);
    }
    const bento: ?*std.Build.Module = if (needs_bento) blk: {
        const bm = addBentoModule(b, m, trellis, env.device_mod, env.mxfp8_mod, env.target, env.optimize, env.strip);
        m.addImport("sushi_bento", bm);
        break :blk bm;
    } else if (needs_bento_dsv41) blk: {
        const bm = addBentoModuleWithRoot(b, "src/bento/dsv41_test_root.zig", m, trellis, env.device_mod, env.mxfp8_mod, env.target, env.optimize, env.strip);
        m.addImport("sushi_bento", bm);
        break :blk bm;
    } else null;
    return .{ .root = m, .trellis = trellis, .bento = bento };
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

fn addTrellisSpecModule(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, strip: bool) *std.Build.Module {
    return b.createModule(.{
        .root_source_file = b.path("src/trellis_spec.zig"),
        .target = target,
        .optimize = optimize,
        .strip = strip,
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

fn addTrellisModuleWithRoot(b: *std.Build, root_path: []const u8, host: *std.Build.Module, device: *std.Build.Module, trellis_spec: *std.Build.Module, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, strip: bool) *std.Build.Module {
    const opts_mod = host.import_table.get("build_options").?;
    const trellis_sources = addTrellisSourcesModule(b, opts_mod, device, trellis_spec, target, optimize, strip);
    const trellis = b.createModule(.{
        .root_source_file = b.path(root_path),
        .target = target,
        .optimize = optimize,
        .strip = strip,
        .link_libc = true,
        .imports = &.{
            .{ .name = "build_options", .module = opts_mod },
            .{ .name = "tensor_host", .module = host },
            .{ .name = "sushi_device", .module = device },
            .{ .name = "sushi_trellis_spec", .module = trellis_spec },
            .{ .name = "sushi_trellis_sources", .module = trellis_sources },
        },
    });
    host.addImport("sushi_trellis_sources", trellis_sources);
    host.addImport("sushi_trellis", trellis);
    return trellis;
}

fn addTrellisModule(b: *std.Build, host: *std.Build.Module, device: *std.Build.Module, trellis_spec: *std.Build.Module, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, strip: bool) *std.Build.Module {
    return addTrellisModuleWithRoot(b, "src/trellis/root.zig", host, device, trellis_spec, target, optimize, strip);
}

fn addTrellisClientModule(b: *std.Build, host: *std.Build.Module, device: *std.Build.Module, trellis_spec: *std.Build.Module, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, strip: bool) *std.Build.Module {
    return addTrellisModuleWithRoot(b, "src/trellis/client.zig", host, device, trellis_spec, target, optimize, strip);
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
    check_step: *std.Build.Step,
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
    lite_opts.addOption(bool, "test_seams", false);
    lite_opts.addOption(bool, "units", false);
    const lite_opts_mod = lite_opts.createModule();
    lite_opts_mod.strip = strip;

    // `litegpu-test` resolves real catalog symbol names & function constants via zero-host
    // `sushi_trellis_sources` without linking libmlx/libmlxc/libc++.
    const lite_device_mod = addDeviceModule(b, target, optimize, strip);
    const lite_trellis_spec_mod = addTrellisSpecModule(b, target, optimize, strip);
    const lite_trellis_sources_mod = addTrellisSourcesModule(b, lite_opts_mod, lite_device_mod, lite_trellis_spec_mod, target, optimize, strip);
    const lite_mod = b.createModule(.{
        .root_source_file = b.path("src/litegpu_main.zig"),
        .target = target,
        .optimize = optimize,
        .strip = strip,
        .link_libc = true,
        .imports = &.{
            .{ .name = "build_options", .module = lite_opts_mod },
            .{ .name = "sushi_device", .module = lite_device_mod },
            .{ .name = "sushi_trellis_sources", .module = lite_trellis_sources_mod },
        },
    });
    linkApple(lite_mod, macos_sdk_frameworks);

    check_step.dependOn(&b.addExecutable(.{ .name = "litegpu-test", .root_module = lite_mod }).step);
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
    if (!named or std.meta.isError(deps.buildRootHandle(b).access(b.graph.io, root, .{}))) {
        step.dependOn(&b.addFail(b.fmt("-Dslice-arch={s}: {s} does not exist", .{ arch, root })).step);
        return;
    }
    const opts_mod = build_options.createModule();
    opts_mod.strip = strip;
    const slice_device = addDeviceModule(b, target, optimize, strip);
    const slice_trellis_spec = addTrellisSpecModule(b, target, optimize, strip);
    const slice_mxfp8 = addMxfp8Module(b, target, optimize, strip);
    const host = b.createModule(.{
        .root_source_file = b.path("src/arch_host_stub.zig"),
        .target = target,
        .optimize = optimize,
        .strip = strip,
        .imports = &.{
            .{ .name = "build_options", .module = opts_mod },
            .{ .name = "sushi_device", .module = slice_device },
            .{ .name = "sushi_trellis_spec", .module = slice_trellis_spec },
            .{ .name = "sushi_mxfp8", .module = slice_mxfp8 },
        },
    });
    const trellis = addTrellisModule(b, host, slice_device, slice_trellis_spec, target, optimize, strip);
    const slice_trellis_sources = host.import_table.get("sushi_trellis_sources").?;
    const folder = b.createModule(.{
        .root_source_file = b.path(root),
        .target = target,
        .optimize = optimize,
        .strip = strip,
        .imports = &.{
            .{ .name = "build_options", .module = opts_mod },
            .{ .name = "arch_host", .module = host },
            .{ .name = "sushi_trellis", .module = trellis },
            .{ .name = "sushi_trellis_sources", .module = slice_trellis_sources },
            .{ .name = "sushi_device", .module = slice_device },
            .{ .name = "sushi_trellis_spec", .module = slice_trellis_spec },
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

fn addBentoModule(b: *std.Build, host: *std.Build.Module, trellis: *std.Build.Module, device: *std.Build.Module, mxfp8: *std.Build.Module, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, strip: bool) *std.Build.Module {
    return addBentoModuleWithRoot(b, "src/bento/root.zig", host, trellis, device, mxfp8, target, optimize, strip);
}

fn addBentoModuleWithRoot(b: *std.Build, root_path: []const u8, host: *std.Build.Module, trellis: *std.Build.Module, device: *std.Build.Module, mxfp8: *std.Build.Module, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, strip: bool) *std.Build.Module {
    const opts_mod = host.import_table.get("build_options").?;
    const mod = b.createModule(.{
        .root_source_file = b.path(root_path),
        .target = target,
        .optimize = optimize,
        .strip = strip,
        .link_libc = true,
        .imports = &.{
            .{ .name = "build_options", .module = opts_mod },
            .{ .name = "tensor_host", .module = host },
            .{ .name = "sushi_trellis", .module = trellis },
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
    const c_opt: []const u8 = if (optimize == .fast) "-O3" else "-O2";
    const volume = addCShimLib(b, "sushi_volume_space", target, optimize, strip);
    if (macos_sdk_frameworks) |fw_path| volume.mod.addFrameworkPath(.{ .cwd_relative = fw_path });
    volume.mod.addCSourceFile(.{ .file = b.path("lib/volume_space.m"), .flags = &.{ c_opt, "-fobjc-arc", "-fvisibility=hidden" } });

    const media = addCShimLib(b, "sushi_media_shims", target, optimize, strip);
    media.mod.addIncludePath(b.path("lib"));
    if (macos_sdk_frameworks) |fw_path| media.mod.addFrameworkPath(.{ .cwd_relative = fw_path });
    media.mod.addCSourceFile(.{ .file = b.path("lib/stb_image_impl.c"), .flags = &.{ c_opt, "-fvisibility=hidden" } });
    media.mod.addCSourceFile(.{ .file = b.path("lib/video_frames.m"), .flags = &.{ c_opt, "-fobjc-arc", "-fvisibility=hidden" } });

    return .{
        .tp = addTpShim(b, target, optimize, strip, macos_sdk),
        .volume_space = volume.lib,
        .media = media.lib,
    };
}

fn addTpShim(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, strip: bool, macos_sdk: ?[]const u8) TpShim {
    const c_opt: []const u8 = if (optimize == .fast) "-O3" else "-O2";
    const mod = addCHeaderModule(b, b.path("src/tp/tp_c.h"), b.path("src/tp"), target, optimize, strip);
    const ibv = addCShimLib(b, "sushi_ibv_shim", target, optimize, strip);
    ibv.mod.addIncludePath(b.path("src/tp"));
    if (macos_sdk) |sdk| ibv.mod.addSystemIncludePath(.{ .cwd_relative = b.fmt("{s}/usr/include", .{sdk}) });
    ibv.mod.addCSourceFile(.{ .file = b.path("src/tp/ibv_shim.c"), .flags = &.{ c_opt, "-fvisibility=hidden" } });
    return .{
        .mod = mod,
        .lib = ibv.lib,
    };
}

fn attachTpShim(module: *std.Build.Module, tp_shim: TpShim) void {
    module.addImport("ibv_shim", tp_shim.mod);
    module.linkLibrary(tp_shim.lib);
}

fn testRunner(b: *std.Build) std.Build.Step.Compile.TestRunner {
    return .{ .path = b.path("scripts/test_runner.zig"), .mode = .server };
}

fn testRunnerFor(b: *std.Build, use_units: bool) std.Build.Step.Compile.TestRunner {
    return .{ .path = b.path(if (use_units) "scripts/test_runner_units.zig" else "scripts/test_runner.zig"), .mode = .server };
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
