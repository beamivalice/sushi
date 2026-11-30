//! Rule `scheduler-leaf-import`: any module under `src/scheduler/` must remain an acyclic leaf and
//! never `@import` `src/scheduler.zig` or `src/server.zig` (directly, via relative paths, or in tests).
const std = @import("std");
const Ast = std.zig.Ast;
const rule = @import("rule.zig");

pub const name = "scheduler-leaf-import";
pub const reason = "scheduler/ leaf modules remain acyclic and never @import scheduler.zig or server.zig";

pub fn check(arena: std.mem.Allocator, tree: *const Ast, report: rule.Report) !void {
    if (!std.mem.startsWith(u8, report.file, "src/scheduler/")) return;
    const owners = try rule.owners(arena, tree);
    const dir = std.fs.path.dirname(report.file) orelse return;
    var t: u32 = 0;
    while (t + 2 < tree.tokens.len) : (t += 1) {
        if (tree.tokenTag(t) != .builtin) continue;
        if (!std.mem.eql(u8, tree.tokenSlice(t), "@import")) continue;
        if (tree.tokenTag(t + 1) != .l_paren) continue;
        if (tree.tokenTag(t + 2) != .string_literal) continue;
        const lit = tree.tokenSlice(t + 2);
        if (lit.len < 2) continue;
        const target = lit[1 .. lit.len - 1];
        if (!isForbiddenImport(arena, dir, target)) continue;
        const key = if (rule.ownerOf(owners.items, t)) |o| o.key else "-";
        try report.add(tree, t, key, "forbidden leaf @import(\"{s}\"): scheduler/ leaf modules cannot import scheduler.zig or server.zig", .{target});
    }
}

fn isForbiddenImport(arena: std.mem.Allocator, dir: []const u8, target: []const u8) bool {
    if (!std.mem.endsWith(u8, target, ".zig")) return false;
    const resolved = std.fs.path.resolvePosix(arena, &.{ dir, target }) catch return false;
    return std.mem.eql(u8, resolved, "src/scheduler.zig") or std.mem.eql(u8, resolved, "src/server.zig");
}
