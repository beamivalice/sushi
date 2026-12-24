//! Rule `arch-test-scope`: a test whose name mentions an architecture must live inside
//! `src/<arch>/` unless allowlisted in `tests/guards/lint.allow` as shared code tested at
//! that architecture's geometry.
//!
//! Uses `std.zig.Ast` `.test_decl` nodes (covering string-literal, escaped, identifier,
//! and nested-container tests) across all known architectures (`qwen4`, `mimo2`, `glm5`,
//! `dsv41`, `hy4flash`, `mistral5`) plus any additional concrete `src/<arch>/` folder discovered
//! dynamically on disk (identified by `arch.zig` or `arch_tests.zig`).
//!
//! Exempts `src/bento/` (the standalone offline converter module `-Dmodel=enc`, which
//! intentionally houses per-architecture converter files such as `dsv41.zig`, `hy4.zig`,
//! and `mistral5.zig`).
const std = @import("std");
const Ast = std.zig.Ast;
const rule = @import("rule.zig");

pub const name = "arch-test-scope";
pub const reason = "a test named for an architecture must live in src/<arch>/ unless allowlisted as shared code tested at that arch's geometry";

const ArchSpec = struct {
    folder: []const u8,
    aliases: []const []const u8,
};

/// Known registered architecture folders and their model-name tokens.
/// Kept alongside dynamic discovery so arch-drop worktrees (which delete one `src/<arch>/`)
/// continue matching shared-file allowlist entries without going stale.
const known_archs = [_]ArchSpec{
    .{ .folder = "qwen4", .aliases = &.{"qwen"} },
    .{ .folder = "mimo2", .aliases = &.{"mimo"} },
    .{ .folder = "glm5", .aliases = &.{"glm"} },
    .{ .folder = "dsv41", .aliases = &.{ "dsv41", "deepseek" } },
    .{ .folder = "hy4flash", .aliases = &.{ "hy4", "hy_v4" } },
    .{ .folder = "mistral5", .aliases = &.{ "mistral5", "mistral-5", "mistral_5" } },
};

const max_dynamic_archs = 32;
const max_name_len = 64;

const DynamicCache = struct {
    initialized: bool = false,
    root_len: usize = 0,
    root_buf: [256]u8 = undefined,
    count: usize = 0,
    lens: [max_dynamic_archs]usize = @splat(0),
    names: [max_dynamic_archs][max_name_len]u8 = undefined,

    fn matchesRoot(self: *const DynamicCache, root: []const u8) bool {
        return self.initialized and self.root_len == root.len and std.mem.eql(u8, self.root_buf[0..self.root_len], root);
    }

    fn sliceAt(self: *const DynamicCache, idx: usize) []const u8 {
        return self.names[idx][0..self.lens[idx]];
    }
};

var dynamic_cache: DynamicCache = .{};

fn isKnownArch(folder: []const u8) bool {
    for (known_archs) |spec| {
        if (std.mem.eql(u8, spec.folder, folder)) return true;
    }
    return false;
}

fn discoverDynamicArchs(root: []const u8) *const DynamicCache {
    if (dynamic_cache.matchesRoot(root)) return &dynamic_cache;
    dynamic_cache = .{ .initialized = true };
    if (root.len == 0 or root.len > dynamic_cache.root_buf.len) return &dynamic_cache;
    @memcpy(dynamic_cache.root_buf[0..root.len], root);
    dynamic_cache.root_len = root.len;

    const io = std.Io.Threaded.global_single_threaded.io();
    const cwd = std.Io.Dir.cwd();
    var dir = cwd.openDir(io, root, .{ .iterate = true }) catch return &dynamic_cache;
    defer dir.close(io);
    var it = dir.iterate();
    while (it.next(io) catch null) |entry| {
        if (entry.kind != .directory and entry.kind != .sym_link) continue;
        if (entry.name.len == 0 or entry.name.len > max_name_len) continue;
        if (isKnownArch(entry.name)) continue;
        var path_buf: [512]u8 = undefined;
        const arch_zig = std.fmt.bufPrint(&path_buf, "{s}/{s}/arch.zig", .{ root, entry.name }) catch continue;
        const has_arch = if (cwd.access(io, arch_zig, .{})) |_| true else |_| blk: {
            const arch_tests = std.fmt.bufPrint(&path_buf, "{s}/{s}/arch_tests.zig", .{ root, entry.name }) catch break :blk false;
            break :blk if (cwd.access(io, arch_tests, .{})) |_| true else |_| false;
        };
        if (!has_arch) continue;
        if (dynamic_cache.count >= max_dynamic_archs) break;
        const idx = dynamic_cache.count;
        @memcpy(dynamic_cache.names[idx][0..entry.name.len], entry.name);
        dynamic_cache.lens[idx] = entry.name.len;
        dynamic_cache.count += 1;
    }
    return &dynamic_cache;
}

/// Case-insensitive match of `needle` in `haystack` where the preceding byte (if any)
/// is not an ASCII letter (mirrors `(?<![a-z])` with `re.I`).
fn matchesArchToken(haystack: []const u8, needle: []const u8) bool {
    if (needle.len == 0 or needle.len > haystack.len) return false;
    var i: usize = 0;
    while (i + needle.len <= haystack.len) : (i += 1) {
        if (i > 0 and std.ascii.isAlphabetic(haystack[i - 1])) continue;
        if (std.ascii.eqlIgnoreCase(haystack[i .. i + needle.len], needle)) return true;
    }
    return false;
}

fn matchesSpec(test_name: []const u8, spec: ArchSpec) bool {
    for (spec.aliases) |alias| {
        if (matchesArchToken(test_name, alias)) return true;
    }
    return false;
}

fn folderOf(path: []const u8) ?[]const u8 {
    const first_slash = std.mem.indexOfScalar(u8, path, '/') orelse return null;
    const rest = path[first_slash + 1 ..];
    const second_slash = std.mem.indexOfScalar(u8, rest, '/') orelse return null;
    return rest[0..second_slash];
}

fn srcRootOf(path: []const u8) []const u8 {
    const first_slash = std.mem.indexOfScalar(u8, path, '/') orelse return "";
    return path[0..first_slash];
}

fn isExemptPath(path: []const u8) bool {
    const folder = folderOf(path) orelse return false;
    return std.mem.eql(u8, folder, "bento");
}

fn decodeTestName(arena: std.mem.Allocator, tree: *const Ast, tok: Ast.TokenIndex) !?[]const u8 {
    const raw = tree.tokenSlice(tok);
    return switch (tree.tokenTag(tok)) {
        .string_literal => std.zig.string_literal.parseAlloc(arena, raw) catch |e| switch (e) {
            error.OutOfMemory => return error.OutOfMemory,
            error.InvalidLiteral => if (raw.len >= 2) raw[1 .. raw.len - 1] else raw,
        },
        .identifier => if (raw.len >= 3 and std.mem.startsWith(u8, raw, "@\"") and raw[raw.len - 1] == '"')
            std.zig.string_literal.parseAlloc(arena, raw[1..]) catch |e| switch (e) {
                error.OutOfMemory => return error.OutOfMemory,
                error.InvalidLiteral => raw[2 .. raw.len - 1],
            }
        else
            raw,
        else => null,
    };
}

pub fn check(arena: std.mem.Allocator, tree: *const Ast, report: rule.Report) !void {
    if (isExemptPath(report.file)) return;
    const cache = discoverDynamicArchs(srcRootOf(report.file));
    var extra_buf: [max_dynamic_archs][]const u8 = undefined;
    for (0..cache.count) |i| extra_buf[i] = cache.sliceAt(i);
    try checkWithExtras(arena, tree, report, extra_buf[0..cache.count]);
}

fn checkWithExtras(
    arena: std.mem.Allocator,
    tree: *const Ast,
    report: rule.Report,
    extra_archs: []const []const u8,
) !void {
    if (isExemptPath(report.file)) return;
    const file_folder = folderOf(report.file);

    for (0..tree.nodes.len) |i| {
        const node: Ast.Node.Index = @fromBackingInt(@intCast(i));
        if (tree.nodeTag(node) != .test_decl) continue;
        const name_tok = tree.nodeData(node).opt_token_and_node[0].unwrap() orelse continue;
        const test_name = (try decodeTestName(arena, tree, name_tok)) orelse continue;

        var first_named: ?[]const u8 = null;
        var in_named_folder = false;

        for (known_archs) |spec| {
            if (matchesSpec(test_name, spec)) {
                if (first_named == null) first_named = spec.folder;
                if (file_folder) |ff| {
                    if (std.mem.eql(u8, ff, spec.folder)) in_named_folder = true;
                }
            }
        }
        for (extra_archs) |arch| {
            if (matchesArchToken(test_name, arch)) {
                if (first_named == null) first_named = arch;
                if (file_folder) |ff| {
                    if (std.mem.eql(u8, ff, arch)) in_named_folder = true;
                }
            }
        }

        if (first_named) |target_arch| {
            if (!in_named_folder) {
                const key = try rule.testKey(arena, tree, name_tok);
                try report.add(
                    tree,
                    tree.nodeMainToken(node),
                    key,
                    "test \"{s}\" names '{s}' outside src/{s}/; move it into src/{s}/ or allowlist it",
                    .{ test_name, target_arch, target_arch, target_arch },
                );
            }
        }
    }
}

fn runCase(file: []const u8, source: [:0]const u8, extras: []const []const u8) !usize {
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const tree = try Ast.parse(arena, source, .{});
    try std.testing.expectEqual(@as(usize, 0), tree.errors.len);
    var findings: std.ArrayList(rule.Finding) = .empty;
    defer findings.deinit(arena);
    try checkWithExtras(arena, &tree, .{
        .gpa = arena,
        .file = file,
        .rule = name,
        .findings = &findings,
    }, extras);
    return findings.items.len;
}

test "arch-test-scope catches all 6 built-in architectures including hy4flash and mistral5" {
    const t = std.testing;
    try t.expectEqual(@as(usize, 1), try runCase("src/engine.zig", "test \"qwen router\" {}\n", &.{}));
    try t.expectEqual(@as(usize, 1), try runCase("src/engine.zig", "test \"mimo sinks\" {}\n", &.{}));
    try t.expectEqual(@as(usize, 1), try runCase("src/engine.zig", "test \"GLM gate\" {}\n", &.{}));
    try t.expectEqual(@as(usize, 1), try runCase("src/engine.zig", "test \"DeepSeek engram\" {}\n", &.{}));
    try t.expectEqual(@as(usize, 1), try runCase("src/engine.zig", "test \"dsv41 pool\" {}\n", &.{}));
    try t.expectEqual(@as(usize, 1), try runCase("src/engine.zig", "test \"Hy4-Flash vision\" {}\n", &.{}));
    try t.expectEqual(@as(usize, 1), try runCase("src/engine.zig", "test \"hy_v4_flash config\" {}\n", &.{}));
    try t.expectEqual(@as(usize, 1), try runCase("src/engine.zig", "test \"Mistral-5 vision\" {}\n", &.{}));
    try t.expectEqual(@as(usize, 1), try runCase("src/engine.zig", "test \"mistral5 parser\" {}\n", &.{}));
}

test "arch-test-scope handles escaped strings, identifier tests, nested tests, and cross-arch folders" {
    const t = std.testing;
    try t.expectEqual(@as(usize, 1), try runCase("src/engine.zig", "test \"hy\\x34 escaped\" {}\n", &.{}));
    try t.expectEqual(@as(usize, 1), try runCase("src/engine.zig", "test mistral5_ident {}\n", &.{}));
    try t.expectEqual(@as(usize, 1), try runCase("src/engine.zig", "const S = struct { test \"qwen nested\" {} };\n", &.{}));
    try t.expectEqual(@as(usize, 1), try runCase("src/mimo2/other.zig", "test \"hy4 in wrong folder\" {}\n", &.{}));
}

test "arch-test-scope supports dynamically discovered arch folders and respects own folder / near misses" {
    const t = std.testing;
    try t.expectEqual(@as(usize, 1), try runCase("src/engine.zig", "test \"nova7 router\" {}\n", &.{"nova7"}));
    try t.expectEqual(@as(usize, 0), try runCase("src/nova7/router.zig", "test \"nova7 router\" {}\n", &.{"nova7"}));
    try t.expectEqual(@as(usize, 0), try runCase("src/hy4flash/hy4_model.zig", "test \"Hy4-Flash vision\" {}\n", &.{}));
    try t.expectEqual(@as(usize, 0), try runCase("src/mistral5/mistral5_model.zig", "test \"Mistral-5 vision\" {}\n", &.{}));
    try t.expectEqual(@as(usize, 0), try runCase("src/qwen4/cross.zig", "test \"qwen4 vs glm5\" {}\n", &.{}));
    try t.expectEqual(@as(usize, 0), try runCase("src/bento/mistral5.zig", "test \"mistral5 convert\" {}\n", &.{}));
    try t.expectEqual(@as(usize, 0), try runCase("src/engine.zig", "test \"step 5 of pipeline\" {}\ntest {}\n", &.{}));
}
