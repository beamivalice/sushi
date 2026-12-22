//! Rule `cooler-no-mlx-import`: Cooler-only production modules (`src/tensor/api.zig`
//! and `src/step5/**`, excluding `*_test.zig`) must never `@import`
//! `src/tensor.zig` directly or via relative paths — all tensor ops go through `src/tensor/api.zig`.
//! Oracle and MLX-interoperability tests remain isolated in `*_test.zig`.
const std = @import("std");
const Ast = std.zig.Ast;
const rule = @import("rule.zig");

pub const name = "cooler-no-mlx-import";
pub const reason = "Cooler-only prod modules (tensor/api.zig, step5/**) never @import tensor.zig; use src/tensor/api.zig";

fn isProtectedProdFile(file: []const u8) bool {
    if (std.mem.eql(u8, file, "src/tensor/api.zig")) return true;
    if (rule.testFile(file)) return false;
    return std.mem.startsWith(u8, file, "src/step5/");
}

pub fn check(arena: std.mem.Allocator, tree: *const Ast, report: rule.Report) !void {
    if (!isProtectedProdFile(report.file)) return;
    const owners = try rule.owners(arena, tree);
    const imports = try rule.collectImports(arena, tree);
    const dir = std.fs.path.dirname(report.file) orelse return;
    for (imports.items) |imp| {
        const key = if (rule.ownerOf(owners.items, imp.token)) |o| o.key else "-";
        const target = imp.target orelse {
            try report.add(tree, imp.token, key, "forbidden non-literal @import(...): Cooler-only prod modules must use static literal imports", .{});
            continue;
        };
        if (!std.ascii.endsWithIgnoreCase(target, ".zig")) {
            if (std.ascii.eqlIgnoreCase(target, "tensor") or std.ascii.eqlIgnoreCase(target, "mlx")) {
                try report.add(tree, imp.token, key, "forbidden @import(\"{s}\"): Cooler-only prod modules must use src/tensor/api.zig instead of tensor.zig", .{target});
            }
            continue;
        }
        const resolved = try std.fs.path.resolvePosix(arena, &.{ dir, target });
        if (std.ascii.eqlIgnoreCase(resolved, "src/tensor.zig") or std.ascii.eqlIgnoreCase(resolved, "src/mlx.zig")) {
            try report.add(tree, imp.token, key, "forbidden @import(\"{s}\"): Cooler-only prod modules must use src/tensor/api.zig instead of tensor.zig", .{target});
        }
    }
}
