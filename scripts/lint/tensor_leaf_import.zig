//! Rule `tensor-leaf-import`: the extracted Cooler core leaf modules under `src/tensor/`
//! (`pool_class.zig`, `storage.zig`, `pass.zig`, `pool.zig`, `arena.zig`) must remain strictly
//! acyclic and layered:
//!   Tier 0: `pool_class.zig` (pure host size-class math; no sibling/src `.zig` imports)
//!   Tier 1: `storage.zig`    -> `pool_class.zig`, `plan/{plan_trace,plan_region}.zig`
//!   Tier 2: `pass.zig`       -> Tier 0-1 (no `mlx.zig`)
//!   Tier 3: `pool.zig`       -> Tier 0-2 (disjoint from `arena.zig`)
//!           `arena.zig`      -> Tier 0-2 (disjoint from `pool.zig`, no `mlx.zig`)
//! None of these leaves may `@import` `core.zig`, `route.zig`, `ops.zig`, `kernel.zig`, `matmul.zig`,
//! `plan/plan_api.zig`, scheduler/server/bill callers, or any concrete architecture folder, directly,
//! via relative paths, or in tests.
const std = @import("std");
const Ast = std.zig.Ast;
const rule = @import("rule.zig");

pub const name = "tensor-leaf-import";
pub const reason = "extracted tensor/ core leaves remain strictly acyclic and never @import core.zig, route.zig, higher tensor ops, or architecture modules";

const Leaf = enum {
    pool_class,
    storage,
    pass,
    pool,
    arena,
};

fn leafOf(file: []const u8) ?Leaf {
    if (std.mem.eql(u8, file, "src/tensor/pool_class.zig")) return .pool_class;
    if (std.mem.eql(u8, file, "src/tensor/storage.zig")) return .storage;
    if (std.mem.eql(u8, file, "src/tensor/pass.zig")) return .pass;
    if (std.mem.eql(u8, file, "src/tensor/pool.zig")) return .pool;
    if (std.mem.eql(u8, file, "src/tensor/arena.zig")) return .arena;
    return null;
}

const allowed_tier1_tensor = [_][]const u8{
    "src/tensor/pool_class.zig",
    "src/tensor/plan/plan_trace.zig",
    "src/tensor/plan/plan_region.zig",
};

const allowed_tier2_tensor = allowed_tier1_tensor ++ [_][]const u8{
    "src/tensor/storage.zig",
};

const allowed_tier3_tensor = allowed_tier2_tensor ++ [_][]const u8{
    "src/tensor/pass.zig",
};

const allowed_host_src = [_][]const u8{
    "src/metal.zig",
    "src/io_util.zig",
    "src/fill_marks.zig",
    "src/log.zig",
};

const allowed_host_src_with_mlx = allowed_host_src ++ [_][]const u8{
    "src/metal_mlx.zig",
    "src/mlx.zig",
};

pub fn check(arena: std.mem.Allocator, tree: *const Ast, report: rule.Report) !void {
    const leaf = leafOf(report.file) orelse return;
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
        if (!isForbiddenImport(arena, leaf, dir, target)) continue;
        const key = if (rule.ownerOf(owners.items, t)) |o| o.key else "-";
        try report.add(tree, t, key, "forbidden leaf @import(\"{s}\"): violates acyclic tensor/ core leaf layering", .{target});
    }
}

fn contains(list: []const []const u8, value: []const u8) bool {
    for (list) |item| {
        if (std.mem.eql(u8, item, value)) return true;
    }
    return false;
}

fn isForbiddenImport(arena: std.mem.Allocator, leaf: Leaf, dir: []const u8, target: []const u8) bool {
    if (!std.mem.endsWith(u8, target, ".zig")) return false;
    const resolved = std.fs.path.resolvePosix(arena, &.{ dir, target }) catch return true;
    return switch (leaf) {
        .pool_class => true,
        .storage => !contains(&allowed_tier1_tensor, resolved) and !contains(&allowed_host_src_with_mlx, resolved),
        .pass => !contains(&allowed_tier2_tensor, resolved) and !contains(&allowed_host_src, resolved),
        .pool => !contains(&allowed_tier3_tensor, resolved) and !contains(&allowed_host_src_with_mlx, resolved),
        .arena => !contains(&allowed_tier3_tensor, resolved) and !contains(&allowed_host_src, resolved),
    };
}
