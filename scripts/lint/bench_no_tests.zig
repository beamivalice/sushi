//! Rule `bench-no-tests`: a microbench file must not declare any `test` block.
//! Microbenches are timed by `sushi-ubench`, never run by the test suite; `ubench_report.zig`
//! (the harness's host tier) and `*_test.zig` files keep their tests.
//!
//! Replaces the old `guardBenchFiles` substring scan in `build/deps_check.zig` with a real
//! `std.zig.Ast` `.test_decl` check (catching unnamed `test {}`, identifier tests, tabs,
//! nested container tests, and every `*ubench*` / `trellis_ubench/` / `build_roots.zon` bench
//! file while ignoring comments and strings).
const std = @import("std");
const Ast = std.zig.Ast;
const rule = @import("rule.zig");

pub const name = "bench-no-tests";
pub const reason = "a microbench file holds no test block: benches are timed by sushi-ubench, never run by the test suite";

const BuildRoots = struct {
    tools: []const struct { option: []const u8, help: []const u8 } = &.{},
    benches: []const []const u8 = &.{},
};

fn isExemptBenchFile(path: []const u8) bool {
    if (rule.testFile(path)) return true;
    const base = std.fs.path.basename(path);
    return std.mem.eql(u8, base, "ubench_report.zig");
}

fn isBenchPath(path: []const u8) bool {
    if (isExemptBenchFile(path)) return false;
    const base = std.fs.path.basename(path);
    if (std.mem.indexOf(u8, base, "ubench") != null) return true;
    var parts = std.mem.splitScalar(u8, path, '/');
    while (parts.next()) |part| {
        if (std.mem.eql(u8, part, "ubench") or std.mem.endsWith(u8, part, "_ubench")) return true;
    }
    return false;
}

fn listedInBuildRoots(arena: std.mem.Allocator, file: []const u8) bool {
    const slash = std.mem.lastIndexOfScalar(u8, file, '/') orelse return false;
    const zon_path = std.fmt.allocPrint(arena, "{s}/build_roots.zon", .{file[0..slash]}) catch return false;
    const io = std.Io.Threaded.global_single_threaded.io();
    const source = std.Io.Dir.cwd().readFileAllocOptions(io, zon_path, arena, .limited(1 << 16), .of(u8), 0) catch return false;
    var diag: std.zon.parse.Diagnostics = undefined;
    const roots = std.zon.parse.fromSlice(BuildRoots, .{
        .gpa = arena,
        .arena = arena,
        .source = source,
        .diagnostics = &diag,
    }) catch return false;
    for (roots.benches) |bench| {
        if (std.mem.eql(u8, bench, file)) return true;
    }
    return false;
}

pub fn check(arena: std.mem.Allocator, tree: *const Ast, report: rule.Report) !void {
    if (isExemptBenchFile(report.file)) return;
    const is_bench = isBenchPath(report.file) or listedInBuildRoots(arena, report.file);
    if (!is_bench) return;
    try checkBenchAst(arena, tree, report);
}

fn checkBenchAst(arena: std.mem.Allocator, tree: *const Ast, report: rule.Report) !void {
    for (0..tree.nodes.len) |i| {
        const node: Ast.Node.Index = @fromBackingInt(@intCast(i));
        if (tree.nodeTag(node) != .test_decl) continue;
        const name_tok = tree.nodeData(node).opt_token_and_node[0].unwrap();
        const key = try rule.testKey(arena, tree, name_tok);
        try report.add(
            tree,
            tree.nodeMainToken(node),
            key,
            "microbench file declares a test block: a microbench is never a test",
            .{},
        );
    }
}

fn runCase(file: []const u8, source: [:0]const u8) !usize {
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const tree = try Ast.parse(arena, source, .{});
    try std.testing.expectEqual(@as(usize, 0), tree.errors.len);
    var findings: std.ArrayList(rule.Finding) = .empty;
    defer findings.deinit(arena);
    try check(arena, &tree, .{
        .gpa = arena,
        .file = file,
        .rule = name,
        .findings = &findings,
    });
    return findings.items.len;
}

test "bench-no-tests catches named, unnamed, identifier, tabbed, and nested tests in bench files" {
    const t = std.testing;
    try t.expectEqual(@as(usize, 1), try runCase("src/ubench_shared.zig", "test \"named\" {}\n"));
    try t.expectEqual(@as(usize, 1), try runCase("src/ubench_shared.zig", "test {}\n"));
    try t.expectEqual(@as(usize, 1), try runCase("src/ubench_shared.zig", "test bench_ident {}\n"));
    try t.expectEqual(@as(usize, 1), try runCase("src/qwen4/ubench_qwen4.zig", "\ttest \"tabbed\" {}\n"));
    try t.expectEqual(@as(usize, 1), try runCase("src/hy4flash/ubench.zig", "const S = struct { test \"nested\" {} };\n"));
    try t.expectEqual(@as(usize, 1), try runCase("src/mistral5/ubench.zig", "test \"mistral5\" {}\n"));
    try t.expectEqual(@as(usize, 1), try runCase("src/glm5/glm5_rows_ubench.zig", "test {}\n"));
    try t.expectEqual(@as(usize, 1), try runCase("src/trellis_ubench/bench_util.zig", "test \"util\" {}\n"));
}

test "bench-no-tests allows ubench_report, test files, regular files, and comments/strings in benches" {
    const t = std.testing;
    try t.expectEqual(@as(usize, 0), try runCase("src/ubench_report.zig", "test \"report\" {}\n"));
    try t.expectEqual(@as(usize, 0), try runCase("src/ubench_report_fixtures_test.zig", "test \"fixtures\" {}\n"));
    try t.expectEqual(@as(usize, 0), try runCase("src/model.zig", "test \"regular\" {}\n"));
    try t.expectEqual(
        @as(usize, 0),
        try runCase("src/ubench_shared.zig", "// test \"in comment\" {}\npub const s = \"test \\\"in string\\\" {}\";\n"),
    );
}
