//! Sushi Cooler Metal library (`sushi.metallib` and `sushi-ubench.metallib`) compilation and stitching.
const std = @import("std");
const deps = @import("deps_check.zig");
const units_manifest = @import("units.zig");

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

comptime {
    for (@typeInfo(LiteArch).@"enum".field_names) |name| {
        if (std.mem.eql(u8, name, "all") or std.mem.eql(u8, name, "shared")) continue;
        const spec = units_manifest.findArch(name) orelse @compileError("build/metallib.zig: LiteArch." ++ name ++ " not registered in build/units.zig");
        if (!spec.lite_metallib) @compileError("build/metallib.zig: LiteArch." ++ name ++ " missing .lite_metallib = true in build/units.zig");
    }
}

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

const CachedCompile = struct {
    step: *std.Build.Step,
    part: std.Build.LazyPath,
};

const gib: u64 = units_manifest.gib;
const heavy_metal_gib: u64 = 3;
const light_metal_gib: u64 = 2;

/// Compiles one generated `.metal` unit via `gen-metallib --compile-cached`, keying the cache on
/// compiler version, exact flags, and `.metal` content bytes (not Zig's `.zig-cache/o/<hash>/` path).
fn addCachedMetalCompile(
    b: *std.Build,
    gen_exe: *std.Build.Step.Compile,
    step_name: []const u8,
    metal_src: std.Build.LazyPath,
    out_name: []const u8,
    warn_suppress: bool,
    max_rss_gib: u64,
) CachedCompile {
    const compile = b.addRunArtifact(gen_exe);
    compile.addArg("--compile-cached");
    compile.addDirectoryArg(std.Build.LazyPath.cache_root);
    compile.addFileArg2(metal_src, .{});
    const part = compile.addOutputFileArg2(out_name, .{});
    compile.addArg("--");
    compile.addArgs(&custom_metal_flags);
    if (warn_suppress) {
        compile.addArgs(&custom_warn_suppress);
    }
    compile.setName(step_name);
    // `gen-metallib --compile-cached` spawns `xcrun metal` -> `metal` (peaks up to ~1 GiB each);
    // declaring `max_rss` lets Zig's build runner throttle concurrent Metal compiles on 16–36 GB Macs.
    compile.step.max_rss = max_rss_gib * gib;
    return .{ .step = &compile.step, .part = part };
}

/// Stitches precompiled `.metallib` parts via `gen-metallib --stitch-cached`, keying the cache on
/// linker version, exact flags, and every input part's content bytes.
fn addCachedMetallibStitch(
    b: *std.Build,
    gen_exe: *std.Build.Step.Compile,
    step_name: []const u8,
    out_name: []const u8,
    parts: []const std.Build.LazyPath,
) std.Build.LazyPath {
    const stitch = b.addRunArtifact(gen_exe);
    stitch.addArg("--stitch-cached");
    stitch.addDirectoryArg(std.Build.LazyPath.cache_root);
    const out = stitch.addOutputFileArg2(out_name, .{});
    stitch.addArgs(&.{ "--", "xcrun", "-sdk", "macosx", "metallib", "--split-module-without-linking", "--inputs" });
    for (parts) |p| stitch.addFileArg2(p, .{});
    stitch.setName(step_name);
    stitch.step.max_rss = 1 * gib;
    return out;
}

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
    const vendored_whole_files = [_][]const u8{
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
    // LPT-balanced unit layout: shard counts break heavy Trellis/NAX stragglers (`trellis_rg_simd` 48s→17s,
    // `trellis_fz_nax` 39s→17s, `trellis_fz_simd` 38s→14s [6 avoids stride-4 resonance at 4], `nax_small` 26s→11s).
    // Generated units are split into small `gen_run` buckets (<= 6 heavy dependants each) so Zig's
    // `std.Io.Threaded.groupAsync` cannot stall a single 46-dependant loop on a synchronous heavy compile
    // when `busy_count >= ncpu`. Each `.metal` unit compiles directly to its own `.metallib` in parallel,
    // then `xcrun metallib --split-module-without-linking` stitches all parts.
    const GenBucket = enum { fz_nax, rg_simd, fz_simd, nax_small, med_rows, light };
    const gen_unit_specs = [_]struct { base: []const u8, shards: usize, bucket: GenBucket }{
        .{ .base = "trellis_fz_nax", .shards = 6, .bucket = .fz_nax },
        .{ .base = "trellis_rg_simd", .shards = 5, .bucket = .rg_simd },
        .{ .base = "trellis_fz_simd", .shards = 6, .bucket = .fz_simd },
        .{ .base = "nax_small", .shards = 2, .bucket = .nax_small },
        .{ .base = "trellis_rows_nax", .shards = 2, .bucket = .med_rows },
        .{ .base = "shared_simd", .shards = 1, .bucket = .med_rows },
        .{ .base = "ops_all", .shards = 1, .bucket = .light },
        .{ .base = "trellis_simd", .shards = 1, .bucket = .light },
        .{ .base = "trellis_rows_simd", .shards = 1, .bucket = .light },
    };
    const GenUnit = struct { name: []const u8, bucket: GenBucket };
    var gen_units: std.ArrayList(GenUnit) = .empty;
    for (gen_unit_specs) |u| {
        if (u.shards == 1) {
            gen_units.append(b.allocator, .{ .name = u.base, .bucket = u.bucket }) catch @panic("OOM");
        } else {
            for (0..u.shards) |si| {
                gen_units.append(b.allocator, .{
                    .name = b.fmt("{s}_p{d}of{d}", .{ u.base, si, u.shards }),
                    .bucket = u.bucket,
                }) catch @panic("OOM");
            }
        }
    }
    for (folders) |folder| {
        if (built_archs.len > 0) {
            var included = false;
            for (built_archs) |a| included = included or std.mem.eql(u8, a, folder);
            if (!included) continue;
        }
        const mpath = units_manifest.archMetallibPath(b, folder);
        deps.buildRootHandle(b).access(b.graph.io, mpath, .{}) catch continue;
        gen_units.append(b.allocator, .{
            .name = units_manifest.archSimdUnit(b, folder),
            .bucket = .light,
        }) catch @panic("OOM");
    }

    const host = b.graph.host;
    // Keep `.Debug`: post-Wave-A0a empirically `.Debug` = 9.7s compile + 3.2s run (12.9s)
    // vs `.ReleaseSafe` = 18.2s compile + 0.4s run (18.6s).
    const gen_opt: std.builtin.OptimizeMode = .Debug;
    const gen_device_mod = b.createModule(.{
        .root_source_file = b.path("src/device.zig"),
        .target = host,
        .optimize = gen_opt,
    });
    const gen_trellis_spec_mod = b.createModule(.{
        .root_source_file = b.path("src/trellis_spec.zig"),
        .target = host,
        .optimize = gen_opt,
    });
    const gen_options = b.addOptions();
    gen_options.addOption([]const []const u8, "archs", built_archs);
    gen_options.addOption(bool, "host_tier", true);
    gen_options.addOption(bool, "metallib_codegen", true);
    gen_options.addOption(bool, "include_test_kernels", true);
    gen_options.addOption(bool, "test_seams", false);
    const gen_options_mod = gen_options.createModule();
    const trellis_sources_gen_mod = b.createModule(.{
        .root_source_file = b.path("src/trellis/sources/root.zig"),
        .target = host,
        .optimize = gen_opt,
        .imports = &.{
            .{ .name = "build_options", .module = gen_options_mod },
            .{ .name = "sushi_device", .module = gen_device_mod },
            .{ .name = "sushi_trellis_spec", .module = gen_trellis_spec_mod },
        },
    });
    const gen_exe = b.addExecutable(.{
        .name = "gen-metallib",
        .max_rss = 2 * gib,
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/metallib_gen_main.zig"),
            .target = host,
            .optimize = gen_opt,
            .imports = &.{
                .{ .name = "build_options", .module = gen_options_mod },
                .{ .name = "sushi_trellis_sources", .module = trellis_sources_gen_mod },
                .{ .name = "sushi_device", .module = gen_device_mod },
            },
        }),
    });
    const bucket_tags = comptime std.meta.tags(GenBucket);
    var gen_runs: [bucket_tags.len]*std.Build.Step.Run = undefined;
    inline for (bucket_tags, 0..) |tag, i| {
        const run = b.addRunArtifact(gen_exe);
        run.setName(b.fmt("generate sushi.metallib sources ({s})", .{@tagName(tag)}));
        run.step.max_rss = 1 * gib;
        gen_runs[i] = run;
    }
    // Run all 6 `gen_runs` in parallel (never serialize source generation behind heavy buckets);
    // keep the Wave 1 -> Wave 2 -> Wave 3 P-core prioritization on the `compile` steps below.
    const stock_gate = &gen_runs[@backingInt(GenBucket.light)].step;
    var ship_parts: std.ArrayList(std.Build.LazyPath) = .empty;
    var test_parts: std.ArrayList(std.Build.LazyPath) = .empty;

    // Register generated shards before deferred static stock units so the heaviest Trellis/NAX
    // shards claim P-cores immediately after `gen_runs` instead of waiting behind 17 short stock jobs.
    for (gen_units.items) |u| {
        const gen_run = gen_runs[@backingInt(u.bucket)];
        gen_run.addArg(u.name);
        const metal_src = gen_run.addOutputFileArg2(b.fmt("sushi_{s}.metal", .{u.name}), .{});
        const compiled = addCachedMetalCompile(
            b,
            gen_exe,
            b.fmt("metal sushi_{s}.metal", .{u.name}),
            metal_src,
            b.fmt("sushi_gen_{s}.metallib", .{u.name}),
            !std.mem.startsWith(u8, u.name, "ops_"),
            if (u.bucket == .light) light_metal_gib else heavy_metal_gib,
        );
        switch (u.bucket) {
            .fz_nax, .rg_simd, .fz_simd => {},
            .nax_small, .med_rows => {
                compiled.step.dependOn(&gen_runs[@backingInt(GenBucket.fz_nax)].step);
                compiled.step.dependOn(&gen_runs[@backingInt(GenBucket.rg_simd)].step);
                compiled.step.dependOn(&gen_runs[@backingInt(GenBucket.fz_simd)].step);
            },
            .light => {
                compiled.step.dependOn(&gen_runs[@backingInt(GenBucket.nax_small)].step);
                compiled.step.dependOn(&gen_runs[@backingInt(GenBucket.med_rows)].step);
            },
        }
        ship_parts.append(b.allocator, compiled.part) catch @panic("OOM");
        test_parts.append(b.allocator, compiled.part) catch @panic("OOM");
    }

    // Defer static stock shaders behind `gen_runs[.light]` so their 17 short `xcrun metal` jobs (0.05s–5s)
    // do not flood Wave 1 worker slots and starve heavy 60–80s `.o` compile units (`host`, `dsv41`,
    // `bento`, `engine`). They still finish in ~5s alongside the generated shaders, well
    // before `metallib stitch` runs.
    for (sushi_units) |stem| {
        const compile = b.addSystemCommand(&metal_flags);
        compile.setName(b.fmt("metal {s}.metal", .{stem}));
        const is_light = std.mem.startsWith(u8, stem, "stock_small_") or
            std.mem.eql(u8, stem, "sdpa_vector") or
            std.mem.eql(u8, stem, "reduce") or
            std.mem.eql(u8, stem, "rdma_coherent");
        compile.step.max_rss = (if (is_light) light_metal_gib else heavy_metal_gib) * gib;
        compile.step.dependOn(stock_gate);
        compile.step.dependOn(&gen_runs[@backingInt(GenBucket.nax_small)].step);
        compile.step.dependOn(&gen_runs[@backingInt(GenBucket.med_rows)].step);
        compile.addArg("-MMD");
        compile.addArg("-MF");
        _ = compile.addDepFileOutputArg2(b.fmt("sushi_{s}.d", .{stem}), .{});
        compile.addFileArg2(b.path(b.fmt("src/tensor/metallib/{s}.metal", .{stem})), .{});
        compile.addDirectoryArg2(b.path("src/tensor/metallib"), .{ .prefix = "-I" });
        compile.addArg("-o");
        const part = compile.addOutputFileArg2(b.fmt("sushi_{s}.metallib", .{stem}), .{});
        ship_parts.append(b.allocator, part) catch @panic("OOM");
        test_parts.append(b.allocator, part) catch @panic("OOM");
    }

    for (vendored_whole_files) |stem| {
        const compile = b.addSystemCommand(&metal_flags);
        compile.setName(b.fmt("metal mlx/{s}.metal", .{stem}));
        compile.step.max_rss = light_metal_gib * gib;
        compile.step.dependOn(stock_gate);
        compile.step.dependOn(&gen_runs[@backingInt(GenBucket.nax_small)].step);
        compile.step.dependOn(&gen_runs[@backingInt(GenBucket.med_rows)].step);
        compile.addArg("-MMD");
        compile.addArg("-MF");
        _ = compile.addDepFileOutputArg2(b.fmt("mlx_{s}.d", .{stem}), .{});
        compile.addFileArg2(b.path(b.fmt("src/tensor/metallib/mlx/backend/metal/kernels/{s}.metal", .{stem})), .{});
        compile.addDirectoryArg2(b.path("src/tensor/metallib"), .{ .prefix = "-I" });
        compile.addArg("-o");
        const part = compile.addOutputFileArg2(b.fmt("mlx_{s}.metallib", .{stem}), .{});
        ship_parts.append(b.allocator, part) catch @panic("OOM");
        test_parts.append(b.allocator, part) catch @panic("OOM");
    }

    // Dedicated tiny unit for test & ubench-only kernels (~16 fns): compiled and stitched only for
    // `zig build test` / `zig build ubench`, never shipped in `zig-out/lib/sushi.metallib`.
    const gen_test_run = b.addRunArtifact(gen_exe);
    gen_test_run.setName("generate sushi_test_kernels.metal");
    gen_test_run.step.max_rss = 1 * gib;
    gen_test_run.addArg("test_kernels");
    const test_metal_src = gen_test_run.addOutputFileArg2("sushi_test_kernels.metal", .{});
    const compiled_test = addCachedMetalCompile(
        b,
        gen_exe,
        "metal sushi_test_kernels.metal",
        test_metal_src,
        "sushi_gen_test_kernels.metallib",
        true,
        light_metal_gib,
    );
    test_parts.append(b.allocator, compiled_test.part) catch @panic("OOM");

    const gen_manifest_run = b.addRunArtifact(gen_exe);
    gen_manifest_run.setName("generate sushi.metallib.manifest.json");
    gen_manifest_run.step.max_rss = 1 * gib;
    gen_manifest_run.addArg("--manifest");
    const manifest_path = gen_manifest_run.addOutputFileArg2("sushi.metallib.manifest.json", .{});

    return .{
        .ship = addCachedMetallibStitch(b, gen_exe, "metallib stitch sushi.metallib", "sushi.metallib", ship_parts.items),
        .with_tests = addCachedMetallibStitch(b, gen_exe, "metallib stitch sushi.metallib (tests)", "sushi.metallib", test_parts.items),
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
        "shared_nax",
        "trellis_simd",
        "trellis_fz_simd_p0of2",
        "trellis_fz_simd_p1of2",
        "trellis_fz_nax_p0of2",
        "trellis_fz_nax_p1of2",
        "trellis_rows_nax_p0of2",
        "trellis_rows_nax_p1of2",
        "trellis_gemm_nax",
    };

    var units: std.ArrayList([]const u8) = .empty;
    if (lite_arch == .all or lite_arch == .shared) {
        units.appendSlice(b.allocator, &shared_units) catch @panic("OOM");
    }
    if (lite_arch == .qwen4) {
        units.append(b.allocator, "shared_simd") catch @panic("OOM");
        units.append(b.allocator, "shared_nax") catch @panic("OOM");
    } else if (lite_arch == .dsv41) {
        units.append(b.allocator, "shared_nax") catch @panic("OOM");
    }
    const arch_list: []const []const u8 = switch (lite_arch) {
        .all => units_manifest.lite_metallib_archs,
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
        const mpath = units_manifest.archMetallibPath(b, arch_name);
        deps.buildRootHandle(b).access(b.graph.io, mpath, .{}) catch continue;
        units.append(b.allocator, units_manifest.archSimdUnit(b, arch_name)) catch @panic("OOM");
        units.append(b.allocator, units_manifest.archNaxUnit(b, arch_name)) catch @panic("OOM");
    }

    const gen_run = b.addRunArtifact(gen_exe);
    gen_run.setName(b.fmt("generate litegpu ({s}) metallib sources", .{@tagName(lite_arch)}));
    gen_run.step.max_rss = 1 * gib;
    var parts: std.ArrayList(std.Build.LazyPath) = .empty;

    for (units.items) |unit| {
        gen_run.addArg(unit);
        const metal_src = gen_run.addOutputFileArg2(b.fmt("sushi_{s}.metal", .{unit}), .{});
        const is_light = std.mem.eql(u8, unit, "ops_all") or
            std.mem.eql(u8, unit, "trellis_simd") or
            std.mem.endsWith(u8, unit, "_simd");
        const compiled = addCachedMetalCompile(
            b,
            gen_exe,
            b.fmt("metal sushi_{s}.metal", .{unit}),
            metal_src,
            b.fmt("sushi_gen_{s}.metallib", .{unit}),
            !std.mem.startsWith(u8, unit, "ops_"),
            if (is_light) light_metal_gib else heavy_metal_gib,
        );
        parts.append(b.allocator, compiled.part) catch @panic("OOM");
    }

    return addCachedMetallibStitch(
        b,
        gen_exe,
        b.fmt("metallib stitch litegpu_{s}.metallib", .{@tagName(lite_arch)}),
        b.fmt("litegpu_{s}.metallib", .{@tagName(lite_arch)}),
        parts.items,
    );
}
