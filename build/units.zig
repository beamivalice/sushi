//! Single source of truth for Sushi's registered model architectures and `-Dunits=true`
//! compilation units.
//!
//! Drives `build.zig` (unit compilation, LPT link/install/check registration, `unit-closure`,
//! `units-check`, `test-units-check`, and `bento` arch scoping), `build/metallib.zig`
//! (arch shader catalog discovery & `litegpu` arch sets), `build/engine_digest.zig`
//! (per-arch offline exclusions & non-engine unit-root verification), and `build/test_plan.zig`
//! (`TestModel` & domain-scoped arch validation).
//!
//! Adding a new model architecture or compilation unit updates this manifest once; every
//! downstream build manifest validates against it at `comptime`.
const std = @import("std");

pub const ArchSpec = struct {
    /// Canonical folder name under `src/<name>/` (containing `arch.zig`).
    name: []const u8,
    /// Required for `bento` builds and included in `bento`'s scoped `engine_digest`.
    bento_required: bool = false,
    /// Optional per-arch `bento` compilation unit name (must exist in `units` when non-null).
    bento_unit: ?[]const u8 = null,
    /// Included in `litegpu-test` (`-Dlite-arch=all`) custom metallib builds.
    lite_metallib: bool = false,
    /// Splits `<name>` into its own dedicated host-bills test bucket (`test-host-bills-<name>`).
    dedicated_host_bills_bucket: bool = false,
    /// Offline-only files under `src/<name>/` excluded from serving `engine_digest` hashes.
    digest_excluded_rel_files: []const []const u8 = &.{},
};

pub const UnitKind = enum {
    core,
    arch,
    bento,
    metallib_resolve,
};

pub const gib: u64 = 1 << 30;

pub const UnitSpec = struct {
    /// Canonical compilation unit name (also matches field names in `SharedUnits` / `TestSharedUnits`).
    name: []const u8,
    /// Root `.zig` source file relative to repo root.
    root: []const u8,
    /// Classification used by build-graph generators.
    kind: UnitKind,
    /// Owning architecture name for `.arch` units and per-arch `.bento` units (must exist in `archs`).
    arch: ?[]const u8 = null,
    /// Minimal `tensor_host` root for `.bento` units (`src/bento_unit_host_*.zig`).
    bento_host: ?[]const u8 = null,
    /// Present as a field on `SharedUnits` (all units except `metallib_resolve`).
    in_shared_units: bool = true,
    /// Present as a field on `TestSharedUnits` and checked by `zig build test-units-check`.
    in_test_units: bool = true,
    /// Linked into `zig-out/bin/sushi` under `-Dunits=true`.
    in_sushi: bool = false,
    /// Linked into `zig-out/lib/libsushi_engine.dylib` under `-Dunits=true`.
    in_engine_dylib: bool = false,
    /// Linked into `zig-out/bin/bento` under `-Dunits=true`.
    in_bento: bool = false,
    /// Top-level `src/<file>.zig` unit root that must be in `engine_digest.excluded_top_files`.
    digest_excluded_root: bool = false,
    /// Upper-bound RSS budget (GiB) passed to Zig's build runner (`Step.max_rss`) so parallel
    /// compilation honors `--maxrss` and leaves macOS headroom on 16–36 GB machines without
    /// throttling >= 48 GB hosts (measured peaks: 0.55–0.85 GiB heavy -> 3 GiB, 0.30–0.45 GiB
    /// medium -> 2 GiB, <= 0.20 GiB tiny -> 1 GiB).
    compile_gib: u64 = 3,
};

/// Canonical registered model architectures.
pub const archs = [_]ArchSpec{
    .{
        .name = "dsv41",
        .bento_required = true,
        .bento_unit = "bento_dsv41",
        .lite_metallib = true,
        .dedicated_host_bills_bucket = true,
    },
    .{
        .name = "qwen4",
        .bento_required = true,
        .bento_unit = "bento_qwen4",
        .lite_metallib = true,
    },
    .{
        .name = "mistral5",
        .bento_unit = "bento_mistral5",
    },
    .{
        .name = "hy4flash",
        .bento_unit = "bento_hy4",
        .digest_excluded_rel_files = &.{
            "hy4flash/aux_exports.zig",
            "hy4flash/aux_unit.zig",
            "hy4flash/hy4_kld_capture.zig",
            "hy4flash/hy4_layer_major.zig",
            "hy4flash/ubench.zig",
        },
    },
};

/// Extra non-`.o` targets audited by `scripts/unit_closure.py --report --enforce`.
pub const extra_closure_targets = [_][]const u8{
    "sushibar",
    "gen-metallib",
};

/// All 36 `-Dunits=true` compilation units in Longest-Pole-First (LPT) scheduling order so Zig
/// schedules the heaviest poles onto Apple Silicon's Super cores first across `sushi`,
/// `engine-dylib`, `bento`, `units`, `check`, `units-check`, and `test-units-check`.
pub const units = [_]UnitSpec{
    .{ .name = "dsv41_forward", .root = "src/dsv41_forward_unit.zig", .kind = .arch, .arch = "dsv41", .in_sushi = true, .in_engine_dylib = true, .in_bento = true },
    .{ .name = "dsv41_kld_aux", .root = "src/dsv41_kld_aux_unit.zig", .kind = .arch, .arch = "dsv41", .in_sushi = true, .in_engine_dylib = true, .in_bento = true },
    .{ .name = "dsv41", .root = "src/dsv41_unit.zig", .kind = .arch, .arch = "dsv41", .in_sushi = true, .in_engine_dylib = true, .in_bento = true },
    .{ .name = "host_http", .root = "src/host_http_unit.zig", .kind = .core, .in_test_units = false, .in_sushi = true, .in_engine_dylib = true, .digest_excluded_root = true },
    .{ .name = "qwen4_forward", .root = "src/qwen4_forward_unit.zig", .kind = .arch, .arch = "qwen4", .in_sushi = true, .in_engine_dylib = true, .in_bento = true },
    .{ .name = "qwen4_attn", .root = "src/qwen4_attn_unit.zig", .kind = .arch, .arch = "qwen4", .in_sushi = true, .in_engine_dylib = true, .in_bento = true },
    .{ .name = "qwen4", .root = "src/qwen4_unit.zig", .kind = .arch, .arch = "qwen4", .in_sushi = true, .in_engine_dylib = true, .in_bento = true },
    .{ .name = "server_api_infer", .root = "src/server_api_infer_unit.zig", .kind = .core, .in_sushi = true, .digest_excluded_root = true },
    .{ .name = "server_api_admin", .root = "src/server_api_admin_unit.zig", .kind = .core, .in_sushi = true, .digest_excluded_root = true },
    .{ .name = "mistral5_forward", .root = "src/mistral5_forward_unit.zig", .kind = .arch, .arch = "mistral5", .in_sushi = true, .in_engine_dylib = true },
    .{ .name = "mistral5", .root = "src/mistral5_unit.zig", .kind = .arch, .arch = "mistral5", .in_sushi = true, .in_engine_dylib = true },
    .{ .name = "hy4flash_forward", .root = "src/hy4flash_forward_unit.zig", .kind = .arch, .arch = "hy4flash", .in_sushi = true, .in_engine_dylib = true },
    .{ .name = "hy4flash_aux", .root = "src/hy4flash_aux_unit.zig", .kind = .arch, .arch = "hy4flash", .in_sushi = true, .in_engine_dylib = true, .digest_excluded_root = true },
    .{ .name = "hy4flash", .root = "src/hy4flash_unit.zig", .kind = .arch, .arch = "hy4flash", .in_sushi = true, .in_engine_dylib = true },
    .{ .name = "model_load_billing", .root = "src/model_load_billing_unit.zig", .kind = .core, .in_sushi = true, .in_engine_dylib = true },
    .{ .name = "scheduler", .root = "src/scheduler_unit.zig", .kind = .core, .in_sushi = true, .in_engine_dylib = true },
    .{ .name = "host_cli_ops", .root = "src/host_cli_ops_unit.zig", .kind = .core, .in_sushi = true, .digest_excluded_root = true },
    .{ .name = "host_net_tls", .root = "src/host_net_tls_unit.zig", .kind = .core, .in_sushi = true, .digest_excluded_root = true },
    .{ .name = "trunk_kld", .root = "src/trunk_kld_unit.zig", .kind = .core, .in_sushi = true, .in_engine_dylib = true, .in_bento = true },
    .{ .name = "text_chat", .root = "src/text_chat_unit.zig", .kind = .core, .in_sushi = true, .in_engine_dylib = true, .in_bento = true, .digest_excluded_root = true },
    .{ .name = "mcp", .root = "src/mcp_unit.zig", .kind = .core, .in_sushi = true, .digest_excluded_root = true, .compile_gib = 2 },
    .{ .name = "bento", .root = "src/bento/unit.zig", .kind = .bento, .bento_host = "src/bento_unit_host_cli.zig", .in_test_units = false, .in_bento = true, .compile_gib = 2 },
    .{ .name = "bento_tune", .root = "src/bento/tune_unit.zig", .kind = .bento, .bento_host = "src/bento_unit_host_tune.zig", .in_test_units = false, .in_bento = true },
    .{ .name = "bento_codecs", .root = "src/bento/codecs_unit.zig", .kind = .bento, .bento_host = "src/bento_unit_host_core.zig", .in_test_units = true, .in_bento = true },
    .{ .name = "bento_dsv41", .root = "src/bento/arch_dsv41_unit.zig", .kind = .bento, .arch = "dsv41", .bento_host = "src/bento_unit_host_dsv41.zig", .in_test_units = false, .in_bento = true },
    .{ .name = "bento_qwen4", .root = "src/bento/arch_qwen4_unit.zig", .kind = .bento, .arch = "qwen4", .bento_host = "src/bento_unit_host_qwen4.zig", .in_test_units = false, .in_bento = true },
    .{ .name = "bento_mistral5", .root = "src/bento/arch_mistral5_unit.zig", .kind = .bento, .arch = "mistral5", .bento_host = "src/bento_unit_host_mistral5.zig", .in_test_units = false, .in_bento = true, .compile_gib = 2 },
    .{ .name = "bento_hy4", .root = "src/bento/arch_hy4_unit.zig", .kind = .bento, .arch = "hy4flash", .bento_host = "src/bento_unit_host_hy4.zig", .in_test_units = false, .in_bento = true, .compile_gib = 2 },
    .{ .name = "cooler", .root = "src/cooler_unit.zig", .kind = .core, .in_sushi = true, .in_engine_dylib = true, .in_bento = true },
    .{ .name = "trellis", .root = "src/trellis/unit.zig", .kind = .core, .in_sushi = true, .in_engine_dylib = true, .in_bento = true },
    .{ .name = "kv_cache_io", .root = "src/kv_cache_io_unit.zig", .kind = .core, .in_sushi = true, .in_engine_dylib = true, .in_bento = true },
    .{ .name = "expert_io_tp", .root = "src/expert_io_tp_unit.zig", .kind = .core, .in_sushi = true, .in_engine_dylib = true, .in_bento = true },
    .{ .name = "engram", .root = "src/engram_unit.zig", .kind = .core, .in_sushi = true, .in_engine_dylib = true, .in_bento = true, .compile_gib = 2 },
    .{ .name = "media", .root = "src/media_unit.zig", .kind = .core, .in_sushi = true, .in_engine_dylib = true, .compile_gib = 2 },
    .{ .name = "shared_cells", .root = "src/shared_cells_unit.zig", .kind = .core, .in_sushi = true, .in_engine_dylib = true, .in_bento = true, .compile_gib = 1 },
    .{ .name = "metallib_resolve", .root = "src/metallib_resolve_unit.zig", .kind = .metallib_resolve, .in_shared_units = false, .in_sushi = true, .in_engine_dylib = true, .in_bento = true, .compile_gib = 2 },
};

pub fn isKnownArch(name: []const u8) bool {
    for (archs) |a| if (std.mem.eql(u8, a.name, name)) return true;
    return false;
}

pub fn findArch(name: []const u8) ?ArchSpec {
    for (archs) |a| if (std.mem.eql(u8, a.name, name)) return a;
    return null;
}

pub fn findUnit(name: []const u8) ?UnitSpec {
    for (units) |u| if (std.mem.eql(u8, u.name, name)) return u;
    return null;
}

pub fn unitMaxRss(comptime name: []const u8) u64 {
    return comptime blk: {
        @setEvalBranchQuota(10000);
        const u = findUnit(name) orelse @compileError("build/units.zig: unknown unit in unitMaxRss: " ++ name);
        break :blk u.compile_gib * gib;
    };
}

/// Architectures required to build `bento` (and included in `bento`'s scoped `engine_digest`).
pub const bento_required_archs: []const []const u8 = blk: {
    var list: []const []const u8 = &.{};
    for (archs) |a| {
        if (a.bento_required) list = list ++ &[_][]const u8{a.name};
    }
    break :blk list;
};

/// Architectures built by `litegpu-test` under `-Dlite-arch=all`.
pub const lite_metallib_archs: []const []const u8 = blk: {
    var list: []const []const u8 = &.{};
    for (archs) |a| {
        if (a.lite_metallib) list = list ++ &[_][]const u8{a.name};
    }
    break :blk list;
};

/// Architectures with a dedicated host-bills test bucket (`test-host-bills-<arch>`).
pub const dedicated_host_bills_archs: []const []const u8 = blk: {
    var list: []const []const u8 = &.{};
    for (archs) |a| {
        if (a.dedicated_host_bills_bucket) list = list ++ &[_][]const u8{a.name};
    }
    break :blk list;
};

/// All per-arch offline-only files excluded from `engine_digest` (derived from `archs`).
pub const arch_excluded_rel_files: []const []const u8 = blk: {
    var list: []const []const u8 = &.{};
    for (archs) |a| {
        list = list ++ a.digest_excluded_rel_files;
    }
    break :blk list;
};

/// All `.arch` compilation units in LPT order.
pub const arch_units: []const UnitSpec = blk: {
    var list: []const UnitSpec = &.{};
    for (units) |u| {
        if (u.kind == .arch) list = list ++ &[_]UnitSpec{u};
    }
    break :blk list;
};

/// All `.bento` compilation units in LPT order.
pub const bento_units: []const UnitSpec = blk: {
    var list: []const UnitSpec = &.{};
    for (units) |u| {
        if (u.kind == .bento) list = list ++ &[_]UnitSpec{u};
    }
    break :blk list;
};

/// Comma-separated target list passed to `scripts/unit_closure.py --report --enforce`.
pub const closure_enforce_csv: []const u8 = blk: {
    var out: []const u8 = "";
    for (units) |u| {
        out = if (out.len == 0) u.name else out ++ "," ++ u.name;
    }
    for (extra_closure_targets) |extra| {
        out = out ++ "," ++ extra;
    }
    break :blk out;
};

/// Comma-separated owner list passed to `scripts/unit_globals.py --owners` for `test-units-check`.
pub const test_globals_owners_csv: []const u8 = blk: {
    var out: []const u8 = "";
    for (units) |u| {
        if (!u.in_test_units) continue;
        const test_name = u.name ++ "_test";
        out = if (out.len == 0) test_name else out ++ "," ++ test_name;
    }
    break :blk out;
};

/// Canonical metallib source path (`src/<arch>/metallib.zig`) and unit names for an arch folder.
pub fn archMetallibPath(b: *std.Build, arch_name: []const u8) []const u8 {
    return b.fmt("src/{s}/metallib.zig", .{arch_name});
}

pub fn archSimdUnit(b: *std.Build, arch_name: []const u8) []const u8 {
    return b.fmt("arch_{s}_simd", .{arch_name});
}

pub fn archNaxUnit(b: *std.Build, arch_name: []const u8) []const u8 {
    return b.fmt("arch_{s}_nax", .{arch_name});
}

// Comptime structural validation of the manifest itself (unique names, valid arch links,
// complete `bento_host` bindings, and consistent unit kinds).
comptime {
    @setEvalBranchQuota(20000);
    for (archs, 0..) |a, i| {
        for (archs[i + 1 ..]) |b_arch| {
            if (std.mem.eql(u8, a.name, b_arch.name)) {
                @compileError("build/units.zig: duplicate ArchSpec name: " ++ a.name);
            }
        }
        if (a.bento_unit) |bu_name| {
            const bu = findUnit(bu_name) orelse @compileError("build/units.zig: ArchSpec.bento_unit missing from units: " ++ bu_name);
            if (bu.kind != .bento) @compileError("build/units.zig: ArchSpec.bento_unit must have kind == .bento: " ++ bu_name);
            if (bu.arch == null or !std.mem.eql(u8, bu.arch.?, a.name)) {
                @compileError("build/units.zig: ArchSpec.bento_unit arch mismatch for " ++ bu_name);
            }
        }
        for (a.digest_excluded_rel_files) |rel| {
            const prefix = a.name ++ "/";
            if (!std.mem.startsWith(u8, rel, prefix)) {
                @compileError("build/units.zig: ArchSpec.digest_excluded_rel_files entry must start with " ++ prefix ++ ": " ++ rel);
            }
        }
    }

    var shared_count: usize = 0;
    var test_count: usize = 0;
    var mr_count: usize = 0;
    for (units, 0..) |u, i| {
        for (units[i + 1 ..]) |other| {
            if (std.mem.eql(u8, u.name, other.name)) {
                @compileError("build/units.zig: duplicate UnitSpec name: " ++ u.name);
            }
            if (std.mem.eql(u8, u.root, other.root)) {
                @compileError("build/units.zig: duplicate UnitSpec root: " ++ u.root);
            }
        }
        if (!std.mem.startsWith(u8, u.root, "src/") or !std.mem.endsWith(u8, u.root, ".zig")) {
            @compileError("build/units.zig: UnitSpec.root must be src/*.zig: " ++ u.root);
        }
        if (u.arch) |an| {
            if (!isKnownArch(an)) {
                @compileError("build/units.zig: UnitSpec.arch not registered in archs: " ++ an);
            }
        } else if (u.kind == .arch) {
            @compileError("build/units.zig: .arch UnitSpec must declare .arch: " ++ u.name);
        }
        if (u.kind == .bento) {
            if (u.bento_host == null) @compileError("build/units.zig: .bento UnitSpec must declare .bento_host: " ++ u.name);
        } else if (u.bento_host != null) {
            @compileError("build/units.zig: non-.bento UnitSpec must not declare .bento_host: " ++ u.name);
        }
        if (u.compile_gib == 0 or u.compile_gib > 8) {
            @compileError("build/units.zig: UnitSpec.compile_gib must be in 1..8: " ++ u.name);
        }
        if (u.in_shared_units) shared_count += 1;
        if (u.in_test_units) test_count += 1;
        if (u.kind == .metallib_resolve) mr_count += 1;
    }
    if (mr_count != 1) @compileError("build/units.zig: expected exactly one .metallib_resolve unit");
    if (shared_count + 1 != units.len) @compileError("build/units.zig: every unit except metallib_resolve must have in_shared_units = true");
    if (test_count == 0) @compileError("build/units.zig: expected non-empty test unit list");
}

test "build/units manifest: archs, units, CSV builders, and cross-manifest invariants are consistent" {
    const t = std.testing;
    try t.expectEqual(@as(usize, 4), archs.len);
    try t.expectEqual(@as(usize, 36), units.len);
    try t.expectEqual(@as(usize, 11), arch_units.len);
    try t.expectEqual(@as(usize, 7), bento_units.len);
    try t.expectEqualSlices([]const u8, &.{ "dsv41", "qwen4" }, bento_required_archs);
    try t.expectEqualSlices([]const u8, &.{ "dsv41", "qwen4" }, lite_metallib_archs);
    try t.expectEqualSlices([]const u8, &.{"dsv41"}, dedicated_host_bills_archs);
    try t.expectEqual(@as(usize, 5), arch_excluded_rel_files.len);

    // Every unit + extra_closure_targets appears in closure_enforce_csv with exact count.
    var closure_n: usize = 0;
    var cit = std.mem.splitScalar(u8, closure_enforce_csv, ',');
    while (cit.next()) |item| {
        try t.expect(item.len > 0);
        closure_n += 1;
    }
    try t.expectEqual(units.len + extra_closure_targets.len, closure_n);

    // Every in_test_units entry appears in test_globals_owners_csv with `_test` suffix.
    var test_n: usize = 0;
    var tit = std.mem.splitScalar(u8, test_globals_owners_csv, ',');
    while (tit.next()) |item| {
        try t.expect(std.mem.endsWith(u8, item, "_test"));
        const base = item[0 .. item.len - "_test".len];
        const spec = findUnit(base) orelse return error.TestUnexpectedResult;
        try t.expect(spec.in_test_units);
        test_n += 1;
    }
    try t.expectEqual(@as(usize, 29), test_n);

    // Cross-validate against build/test_plan.zig manifest (engine_digest.zig validates its own
    // `excluded_rel_files` / `excluded_top_files` parity against this manifest at comptime).
    const tp = @import("test_plan.zig");
    for (archs) |a| {
        var has_domain = false;
        for (tp.test_domains) |d| {
            if (d.scoped_arch) |sa| {
                if (std.mem.eql(u8, sa, a.name)) has_domain = true;
            }
        }
        try t.expect(has_domain);
    }

    // Cross-validate every unit root and bento_host exists on disk under the repo root.
    const io = t.io;
    const cwd = std.Io.Dir.cwd();
    for (units) |u| {
        try cwd.access(io, u.root, .{});
        if (u.bento_host) |bh| try cwd.access(io, bh, .{});
        try t.expect(u.compile_gib >= 1 and u.compile_gib <= 8);
    }
    for (archs) |a| {
        var buf: [128]u8 = undefined;
        const arch_zig = try std.fmt.bufPrint(&buf, "src/{s}/arch.zig", .{a.name});
        try cwd.access(io, arch_zig, .{});
    }

    inline for (units) |u| {
        try t.expectEqual(u.compile_gib * gib, unitMaxRss(u.name));
    }
}
