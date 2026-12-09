//! Configure-time dependency, SDK, MLX stage, Homebrew, git metadata, and arch build_roots.zon checks.
const std = @import("std");

pub fn buildRootHandle(b: *std.Build) std.Io.Dir {
    return b.root.root_dir.handle;
}

/// Setting any non-default target field disables Zig's native macOS SDK detection,
/// so resolve the SDK path explicitly and surface its frameworks dir.
pub fn resolveMacosSdk(b: *std.Build, target: std.Build.ResolvedTarget) ?[]const u8 {
    if (target.result.os.tag != .macos) return null;
    if (b.graph.environ_map.get("SDKROOT")) |raw| {
        const sdk = std.mem.trim(u8, raw, " \n\r\t");
        if (sdk.len > 0 and std.fs.path.isAbsolute(sdk)) {
            const fw = b.fmt("{s}/System/Library/Frameworks", .{sdk});
            const inc = b.fmt("{s}/usr/include", .{sdk});
            const fw_ok = if (std.Io.Dir.accessAbsolute(b.graph.io, fw, .{})) |_| true else |_| false;
            const inc_ok = if (std.Io.Dir.accessAbsolute(b.graph.io, inc, .{})) |_| true else |_| false;
            if (fw_ok and inc_ok) return b.dupe(sdk);
        }
    }
    var code: u8 = undefined;
    const stdout = b.runAllowFail(
        &.{ "xcrun", "--sdk", "macosx", "--show-sdk-path" },
        &code,
        .inherit,
    ) catch return null;
    const sdk = std.mem.trim(u8, stdout, " \n\r\t");
    if (sdk.len == 0) return null;
    return b.dupe(sdk);
}

/// Fail before linking if the local MLX stage or kernel headers are missing.
pub fn verifyMlxStage(b: *std.Build) void {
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
pub fn readGitDescribe(b: *std.Build) []const u8 {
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
pub fn readMlxPin(b: *std.Build, key: []const u8) ?[]const u8 {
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
pub fn parseBrewVersion(raw: []const u8) ?std.SemanticVersion {
    var ver_str = std.mem.trim(u8, raw, " \n\r\t");
    if (std.mem.indexOfScalar(u8, ver_str, '_')) |us| ver_str = ver_str[0..us];
    return std.SemanticVersion.parse(ver_str) catch null;
}

/// Extracts the installed SemVer from a `/opt/homebrew/opt/<dep>` symlink target (e.g., `../Cellar/webp/1.6.0`).
pub fn parseBrewOptLinkVersion(link_target: []const u8) ?std.SemanticVersion {
    const trimmed = std.mem.trimEnd(u8, link_target, "/");
    const base = std.fs.path.basename(trimmed);
    return parseBrewVersion(base);
}

pub fn verifyBrewDeps(b: *std.Build) void {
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

/// What an arch folder declares to the build in `src/<arch>/build_roots.zon`, so the shared build names no arch: an
/// offline tool built in place of the server by `-D<option>=true` (the tool itself is in the arch's `tools`), and the
/// arch's microbench files, by path from the repo root. A dropped folder takes its options with it.
pub const BuildRoots = struct {
    tools: []const struct { option: []const u8, help: []const u8 } = &.{},
    benches: []const []const u8 = &.{},
};

pub fn parseBuildRoots(arena: std.mem.Allocator, source: [:0]const u8, diag: *std.zon.parse.Diagnostics) !BuildRoots {
    return std.zon.parse.fromSlice(BuildRoots, .{ .gpa = arena, .arena = arena, .source = source, .diagnostics = diag });
}

/// The folders of `src/`, in name order.
pub fn srcFolders(b: *std.Build) []const []const u8 {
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
pub fn archBuildRoots(b: *std.Build, folders: []const []const u8) []const BuildRoots {
    const io = b.graph.io;
    var out: std.ArrayList(BuildRoots) = .empty;
    for (folders) |folder| {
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
pub fn toolRoot(b: *std.Build, roots: []const BuildRoots) ?[]const u8 {
    var picked: ?[]const u8 = null;
    for (roots) |r| for (r.tools) |tool| {
        if (b.option(bool, tool.option, tool.help) orelse false) picked = picked orelse tool.option;
    };
    return picked;
}

/// A microbench file holds no `test` block: a bench is timed by `sushi-ubench`, never run by the suite.
/// `ubench_report.zig` is the harness's host tier and keeps its tests.
pub fn guardBenchFiles(b: *std.Build, roots: []const BuildRoots) void {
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
