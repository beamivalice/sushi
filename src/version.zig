//! `sushi --version` report — the versions of the app and every embedded
//! engine, WITHOUT booting the HTTP server. The macOS app spawns
//! `sushi --version` as a one-shot subprocess and parses this so Settings
//! can show engine versions without a running server (Swift side:
//! `EngineVersions.parse`). Keep this a pure formatter — main.zig gathers the
//! runtime value (`mlx_version()`) and the build-time pins (`build_options`, `version_options`)
//! and calls `writeReport`.

const std = @import("std");

/// Build-time SemVer string from `build.zig.zon` (or `-Dversion=`), isolated in `version_options`
/// so bumping `.version` only invalidates targets that read it (`sushi`, `test-host`, `test-server`).
pub const current: []const u8 = @import("version_options").version;

/// Build-time `git describe --tags --always --dirty` output (or `-Dgit-describe=`), empty if unavailable.
pub const git_describe: []const u8 = @import("version_options").git_describe;

/// Every version string surfaced by `--version`. `mlx` comes from the linked
/// library at runtime; the rest are build-time pins.
pub const Info = struct {
    /// sushi app version (`version.current`).
    app: []const u8,
    /// Build-time `git describe --tags --always --dirty` output (`version.git_describe`).
    git: []const u8 = "",
    /// MLX core, from `mlx_version()` at runtime.
    mlx: []const u8,
    /// mlx-c C bindings, the pinned submodule revision (no runtime API).
    mlx_c: []const u8,
    /// M5 NAX (neural accelerator) status: "on (...)" / "off (<reason>)",
    /// from `nax_gate.naxStatus()` (GPU gen + macOS floor; the bundled
    /// MLX always ships the NAX kernels — asserted at build time).
    nax: []const u8,
};

/// Render one `name value` line per component in a stable order. Machine-
/// parseable: the first whitespace-delimited token is the component name, the
/// remainder is its version (which may itself contain spaces, e.g.
/// `nax on (M5 neural accelerators)`). A pin with no value collapses to
/// `unknown` so every line always has a value token.
pub fn writeReport(w: *std.Io.Writer, info: Info) !void {
    try w.print("sushi {s}\n", .{val(info.app)});
    try w.print("git {s}\n", .{val(info.git)});
    try w.print("mlx {s}\n", .{val(info.mlx)});
    try w.print("mlx-c {s}\n", .{val(info.mlx_c)});
    try w.print("nax {s}\n", .{val(info.nax)});
}

/// Minimal JSON payload for the hidden `--guest-manifest` compatibility shim:
/// sushi 1.1-1.9.3 `sushi update` runs `--guest-manifest` after swapping and checks `.version`.
pub fn writeGuestManifestCompat(w: *std.Io.Writer, app_version: []const u8) !void {
    try std.json.Stringify.value(.{ .version = val(app_version) }, .{}, w);
    try w.writeByte('\n');
}

/// Allocate the report as a string (test/caller convenience).
pub fn report(allocator: std.mem.Allocator, info: Info) ![]u8 {
    var out: std.Io.Writer.Allocating = .init(allocator);
    defer out.deinit();
    try writeReport(&out.writer, info);
    return allocator.dupe(u8, out.written());
}

/// A blank pin reads as `unknown` — never an empty value token, so the Swift
/// parser always gets `name` + `version`.
fn val(s: []const u8) []const u8 {
    return if (s.len == 0) "unknown" else s;
}

test "version: report renders one name-value line per component" {
    const s = try report(std.testing.allocator, .{
        .app = "1.0.0",
        .git = "v1.0.0-3-gabcdef0",
        .mlx = "0.32.0",
        .mlx_c = "0.6.0",
        .nax = "on (M5 neural accelerators)",
    });
    defer std.testing.allocator.free(s);
    try std.testing.expectEqualStrings(
        \\sushi 1.0.0
        \\git v1.0.0-3-gabcdef0
        \\mlx 0.32.0
        \\mlx-c 0.6.0
        \\nax on (M5 neural accelerators)
        \\
    , s);
}

test "version: blank pins read as unknown" {
    const s = try report(std.testing.allocator, .{
        .app = "1.0.0",
        .git = "",
        .mlx = "0.32.0",
        .mlx_c = "", // build.sh couldn't resolve it (dev build)
        .nax = "",
    });
    defer std.testing.allocator.free(s);
    try std.testing.expectEqualStrings(
        \\sushi 1.0.0
        \\git unknown
        \\mlx 0.32.0
        \\mlx-c unknown
        \\nax unknown
        \\
    , s);
}

test "version: --guest-manifest compat output satisfies 1.x sushi update version check" {
    const t = std.testing;
    const UpdaterManifest = struct { version: []const u8 = "" };
    for ([_][2][]const u8{
        .{ "1.10.1", "1.10.1" },
        .{ "1.10.1-dev1", "1.10.1-dev1" },
        .{ "", "unknown" },
    }) |case| {
        var out: std.Io.Writer.Allocating = .init(t.allocator);
        defer out.deinit();
        try writeGuestManifestCompat(&out.writer, case[0]);
        const parsed = try std.json.parseFromSlice(UpdaterManifest, t.allocator, out.written(), .{ .ignore_unknown_fields = true });
        defer parsed.deinit();
        try t.expectEqualStrings(case[1], parsed.value.version);
    }
}
