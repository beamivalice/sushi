//! `sushi --version` report — the versions of the app and embedded engine,
//! WITHOUT booting the HTTP server. Keep this a pure formatter — `cli_dispatch`
//! gathers the build-time pins (`version_abi`) and runtime NAX status and
//! calls `writeReport`.

const std = @import("std");
const version_abi = @import("version_abi.zig");

/// Build-time SemVer string from `build.zig.zon` (or `-Dversion=`), isolated via `version_abi`
/// so bumping `.version` or clean/dirty `git_describe` flips never taint shared `.o` units.
pub fn current() []const u8 {
    return version_abi.current();
}

/// Build-time `git describe --tags --always --dirty` output (or `-Dgit-describe=`), empty if unavailable.
pub fn gitDescribe() []const u8 {
    return version_abi.gitDescribe();
}

/// Every version string surfaced by `--version`.
pub const Info = struct {
    /// sushi app version (`version.current()`).
    app: []const u8,
    /// Build-time `git describe --tags --always --dirty` output (`version.gitDescribe()`).
    git: []const u8 = "",
    /// Inference engine name (e.g. `"cooler"`).
    engine: []const u8,
    /// M5 NAX (neural accelerator) status: "on (...)" / "off (<reason>)",
    /// from `nax_gate.naxStatus()` (GPU gen + macOS floor).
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
    try w.print("engine {s}\n", .{val(info.engine)});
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

/// A blank pin reads as `unknown` — never an empty value token, so line
/// parsers always get `name` + `value`.
fn val(s: []const u8) []const u8 {
    return if (s.len == 0) "unknown" else s;
}

test "version: report renders one name-value line per component" {
    const s = try report(std.testing.allocator, .{
        .app = "2.0.0",
        .git = "v2.0.0-3-gabcdef0",
        .engine = "cooler",
        .nax = "on (M5 neural accelerators)",
    });
    defer std.testing.allocator.free(s);
    try std.testing.expectEqualStrings(
        \\sushi 2.0.0
        \\git v2.0.0-3-gabcdef0
        \\engine cooler
        \\nax on (M5 neural accelerators)
        \\
    , s);
}

test "version: blank pins read as unknown" {
    const s = try report(std.testing.allocator, .{
        .app = "2.0.0",
        .git = "",
        .engine = "",
        .nax = "",
    });
    defer std.testing.allocator.free(s);
    try std.testing.expectEqualStrings(
        \\sushi 2.0.0
        \\git unknown
        \\engine unknown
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
