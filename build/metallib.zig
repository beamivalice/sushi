//! Sushi Cooler Metal library (`sushi.metallib` and `sushi-ubench.metallib`) compilation and stitching.
const std = @import("std");
const deps = @import("deps_check.zig");

/// Compile Sushi Cooler's Metal library (`sushi.metallib`) from our lean MLX stock
/// instantiation files under `src/tensor/metallib/`, the vendored MIT MSL kernel
/// headers and `fence.metal` under `src/tensor/metallib/mlx/`, and the generated
/// Sushi Cooler kernel units emitted by `src/metallib_gen_main.zig`. Stock MLX units
/// use MLX's exact `-fno-fast-math` flags; generated custom units use `-fmetal-math-mode=safe`
/// so their math mode and FP32 transcendental functions match `MTLCompileOptions.mathMode = Safe`
/// (used by MLX's `fast::metal_kernel`) byte for byte.
pub const SushiMetallibs = struct {
    /// Shipping library installed to `zig-out/lib/sushi.metallib` (excludes test & ubench-only kernels).
    ship: std.Build.LazyPath,
    /// Test/ubench library stitching the exact same precompiled shipping parts plus `test_kernels` (~16 fns).
    with_tests: std.Build.LazyPath,
    /// Build-time Metal source generator executable reused by `addLiteMetallib` and `insight air`.
    gen_exe: *std.Build.Step.Compile,
    /// Build-time JSON manifest mapping stock units, flags, and generated kernels (`sushi.metallib.manifest.json`).
    manifest: std.Build.LazyPath,
};

pub const LiteArch = enum { all, shared, dsv41, qwen4 };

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

const custom_warn_suppress = [_][]const u8{
    "-Wno-unused-parameter",
    "-Wno-unused-variable",
    "-Wno-sign-compare",
    "-Wno-unused-function",
    "-Wno-unused-but-set-variable",
    "-Wno-unused-but-set-parameter",
    "-Wno-sometimes-uninitialized",
};

pub fn addSushiMetallib(
    b: *std.Build,
    built_archs: []const []const u8,
    folders: []const []const u8,
) SushiMetallibs {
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
        "rdma_coherent",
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
    for (folders) |folder| {
        if (built_archs.len > 0) {
            var included = false;
            for (built_archs) |a| included = included or std.mem.eql(u8, a, folder);
            if (!included) continue;
        }
        const mpath = b.fmt("src/{s}/metallib.zig", .{folder});
        deps.buildRootHandle(b).access(b.graph.io, mpath, .{}) catch continue;
        gen_units.append(b.allocator, b.fmt("arch_{s}_simd", .{folder})) catch @panic("OOM");
    }

    const host = b.graph.host;
    const exl3_host_stub = b.createModule(.{
        .root_source_file = b.path("src/metallib_exl3_host.zig"),
        .target = host,
        .optimize = .Debug,
    });
    const gen_device_mod = b.createModule(.{
        .root_source_file = b.path("src/device.zig"),
        .target = host,
        .optimize = .Debug,
    });
    const gen_trellis_spec_mod = b.createModule(.{
        .root_source_file = b.path("src/trellis_spec.zig"),
        .target = host,
        .optimize = .Debug,
    });
    const trellis_gen_mod = b.createModule(.{
        .root_source_file = b.path("src/trellis/root.zig"),
        .target = host,
        .optimize = .Debug,
        .imports = &.{
            .{ .name = "mlx_host", .module = exl3_host_stub },
            .{ .name = "sushi_device", .module = gen_device_mod },
            .{ .name = "sushi_trellis_spec", .module = gen_trellis_spec_mod },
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
            .target = host,
            .optimize = .Debug,
            .imports = &.{
                .{ .name = "build_options", .module = gen_options.createModule() },
                .{ .name = "sushi_trellis", .module = trellis_gen_mod },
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

    // Defer static stock shaders behind `gen_run` so their 17 short `xcrun metal` jobs (0.2s–4.8s)
    // do not flood Wave 1 worker slots and starve heavy 60–80s `.o` compile units (`host`, `dsv41`,
    // `bento`, `step5`, `engine`). They still finish in ~5s alongside the generated shaders, well
    // before `metallib stitch` runs (~45s).
    for (sushi_units) |stem| {
        const compile = b.addSystemCommand(&metal_flags);
        compile.setName(b.fmt("metal {s}.metal", .{stem}));
        compile.step.dependOn(&gen_run.step);
        compile.addArg("-MMD");
        compile.addArg("-MF");
        _ = compile.addDepFileOutputArg2(b.fmt("sushi_{s}.d", .{stem}), .{});
        compile.addFileArg2(b.path(b.fmt("src/tensor/metallib/{s}.metal", .{stem})), .{});
        compile.addDirectoryArg2(b.path("src/tensor/metallib"), .{ .prefix = "-I" });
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
            compile.addArgs(&custom_warn_suppress);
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
        compile.step.dependOn(&gen_run.step);
        compile.addArg("-MMD");
        compile.addArg("-MF");
        _ = compile.addDepFileOutputArg2(b.fmt("mlx_{s}.d", .{stem}), .{});
        compile.addFileArg2(b.path(b.fmt("src/tensor/metallib/mlx/backend/metal/kernels/{s}.metal", .{stem})), .{});
        compile.addDirectoryArg2(b.path("src/tensor/metallib"), .{ .prefix = "-I" });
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
    compile_test.addArgs(&custom_warn_suppress);
    compile_test.addFileArg2(test_metal_src, .{});
    compile_test.addArg("-o");
    const test_part = compile_test.addOutputFileArg2("sushi_gen_test_kernels.metallib", .{});
    link_tests.addFileArg2(test_part, .{});

    const gen_manifest_run = b.addRunArtifact(gen_exe);
    gen_manifest_run.setName("generate sushi.metallib.manifest.json");
    gen_manifest_run.addArg("--manifest");
    const manifest_path = gen_manifest_run.addOutputFileArg2("sushi.metallib.manifest.json", .{});

    link.addArg("-o");
    link_tests.addArg("-o");
    return .{
        .ship = link.addOutputFileArg2("sushi.metallib", .{}),
        .with_tests = link_tests.addOutputFileArg2("sushi.metallib", .{}),
        .gen_exe = gen_exe,
        .manifest = manifest_path,
    };
}

/// Compiles and stitches ONLY the custom `.metal` units required by `litegpu-test` for `lite_arch`,
/// skipping all 16 heavy stock MLX `.metal` units and every unrelated architecture unit.
pub fn addLiteMetallib(
    b: *std.Build,
    gen_exe: *std.Build.Step.Compile,
    lite_arch: LiteArch,
    built_archs: []const []const u8,
) std.Build.LazyPath {
    const shared_units = [_][]const u8{
        "ops_all",
        "shared_simd",
        "exl3_simd",
        "exl3_fz_simd_p0of2",
        "exl3_fz_simd_p1of2",
        "exl3_fz_nax_p0of2",
        "exl3_fz_nax_p1of2",
        "exl3_rows_nax_p0of2",
        "exl3_rows_nax_p1of2",
        "exl3_gemm_nax",
    };

    var units: std.ArrayList([]const u8) = .empty;
    if (lite_arch == .all or lite_arch == .shared) {
        units.appendSlice(b.allocator, &shared_units) catch @panic("OOM");
    }
    if (lite_arch == .qwen4) {
        units.append(b.allocator, "shared_simd") catch @panic("OOM");
    }
    const arch_list: []const []const u8 = switch (lite_arch) {
        .all => &.{ "dsv41", "qwen4" },
        .shared => &.{},
        .dsv41 => &.{"dsv41"},
        .qwen4 => &.{"qwen4"},
    };
    for (arch_list) |arch_name| {
        if (built_archs.len > 0) {
            var included = false;
            for (built_archs) |a| included = included or std.mem.eql(u8, a, arch_name);
            if (!included) continue;
        }
        const mpath = b.fmt("src/{s}/metallib.zig", .{arch_name});
        deps.buildRootHandle(b).access(b.graph.io, mpath, .{}) catch continue;
        units.append(b.allocator, b.fmt("arch_{s}_simd", .{arch_name})) catch @panic("OOM");
        units.append(b.allocator, b.fmt("arch_{s}_nax", .{arch_name})) catch @panic("OOM");
    }

    const gen_run = b.addRunArtifact(gen_exe);
    gen_run.setName(b.fmt("generate litegpu ({s}) metallib sources", .{@tagName(lite_arch)}));
    const link = b.addSystemCommand(&.{ "xcrun", "-sdk", "macosx", "metallib", "--split-module-without-linking" });
    link.setName(b.fmt("metallib stitch litegpu_{s}.metallib", .{@tagName(lite_arch)}));

    for (units.items) |unit| {
        gen_run.addArg(unit);
        const metal_src = gen_run.addOutputFileArg2(b.fmt("sushi_{s}.metal", .{unit}), .{});
        const compile = b.addSystemCommand(&custom_metal_flags);
        compile.setName(b.fmt("metal sushi_{s}.metal", .{unit}));
        if (!std.mem.startsWith(u8, unit, "ops_")) {
            compile.addArgs(&custom_warn_suppress);
        }
        compile.addFileArg2(metal_src, .{});
        compile.addArg("-o");
        const part = compile.addOutputFileArg2(b.fmt("sushi_gen_{s}.metallib", .{unit}), .{});
        link.addFileArg2(part, .{});
    }

    link.addArg("-o");
    return link.addOutputFileArg2(b.fmt("litegpu_{s}.metallib", .{@tagName(lite_arch)}), .{});
}
