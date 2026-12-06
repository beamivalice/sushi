//! Rule `tensor-layer-import`: enforces the Cooler-to-MLX acyclic severing boundary across all
//! non-test files under `src/tensor/**`:
//!   - ZERO `@import("../mlx.zig")`, `@import("../metal_mlx.zig")`, `@import("../mlx_pages.zig")`,
//!     or `@import("../bills_mlx.zig")` anywhere in non-test `src/tensor/**`.
//!   - ZERO `@import("../mlx/...")` anywhere in non-test `src/tensor/**`, EXCEPT the 3 comptime
//!     `build_cfg.enable_mlx` seams (`src/tensor/core.zig`, `src/tensor/route.zig`,
//!     `src/tensor/matmul.zig`) importing `src/mlx/bridge.zig`.
//!   - ZERO `@import("../../expert_stream.zig")` under `src/tensor/plan/**` (prevents reintroducing
//!     a transitive `mlx.zig` back-door through `arena_host.zig`).
const std = @import("std");
const Ast = std.zig.Ast;
const rule = @import("rule.zig");

pub const name = "tensor-layer-import";
pub const reason = "non-test src/tensor/** modules never import mlx.zig or mlx/* (except core/route/matmul comptime bridge seam)";

const bridge_seam_files = [_][]const u8{
    "src/tensor/core.zig",
    "src/tensor/route.zig",
    "src/tensor/matmul.zig",
};

const forbidden_targets = [_][]const u8{
    "src/mlx.zig",
    "src/metal_mlx.zig",
    "src/mlx_pages.zig",
    "src/bills_mlx.zig",
};

fn contains(list: []const []const u8, value: []const u8) bool {
    for (list) |item| {
        if (std.mem.eql(u8, item, value)) return true;
    }
    return false;
}

pub fn check(arena: std.mem.Allocator, tree: *const Ast, report: rule.Report) !void {
    if (!std.mem.startsWith(u8, report.file, "src/tensor/")) return;
    if (rule.testFile(report.file)) return;
    const owners = try rule.owners(arena, tree);
    const imports = try rule.collectImports(arena, tree);
    const dir = std.fs.path.dirname(report.file) orelse return;
    for (imports.items) |imp| {
        const key = if (rule.ownerOf(owners.items, imp.token)) |o| o.key else "-";
        const target = imp.target orelse {
            try report.add(tree, imp.token, key, "forbidden non-literal @import(...): src/tensor/ modules must use static literal imports", .{});
            continue;
        };
        const why = (try violationFor(arena, report.file, dir, target)) orelse continue;
        try report.add(tree, imp.token, key, "forbidden @import(\"{s}\"): {s}", .{ target, why });
    }
}

fn violationFor(arena: std.mem.Allocator, file: []const u8, dir: []const u8, target: []const u8) !?[]const u8 {
    if (!std.mem.endsWith(u8, target, ".zig")) return null;
    const resolved = try std.fs.path.resolvePosix(arena, &.{ dir, target });
    if (contains(&forbidden_targets, resolved)) {
        return "src/tensor/ must stay severed from mlx.zig, metal_mlx.zig, mlx_pages.zig, and bills_mlx.zig";
    }
    if (std.mem.startsWith(u8, resolved, "src/mlx/")) {
        if (std.mem.eql(u8, resolved, "src/mlx/bridge.zig") and contains(&bridge_seam_files, file)) {
            return null;
        }
        return "only core.zig, route.zig, and matmul.zig may import src/mlx/bridge.zig (no other src/mlx/* imports in src/tensor/)";
    }
    if (std.mem.startsWith(u8, file, "src/tensor/plan/") and std.mem.eql(u8, resolved, "src/expert_stream.zig")) {
        return "src/tensor/plan/ must not import expert_stream.zig (transitive mlx.zig back-door)";
    }
    return null;
}
