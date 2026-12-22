//! Rule `random-draw-seam`: `mlx_random_categorical` / `random_categorical` called anywhere but `src/sampler.zig`. A draw there picks its
//! key by the stream's side (the engine's per-position key, or MLX's `seedKey`); a draw elsewhere keyed from MLX
//! failed every sampled MTP round on a Cooler load. The route and the mlx-c seam declare it, and tests are exempt.
//! Token scan, no Sema.
const std = @import("std");
const Ast = std.zig.Ast;
const rule = @import("rule.zig");

pub const name = "random-draw-seam";
pub const reason = "a categorical draw outside src/sampler.zig takes MLX's key on the engine's stream";

const allowed = [_][]const u8{ "src/sampler.zig", "src/tensor/route.zig", "src/tensor.zig" };

pub fn check(arena: std.mem.Allocator, tree: *const Ast, report: rule.Report) !void {
    for (allowed) |f| if (std.mem.eql(u8, report.file, f)) return;
    if (rule.testFile(report.file)) return;
    const owners = try rule.owners(arena, tree);
    const test_only = try rule.testOnly(arena, tree, owners.items);
    for (0..tree.tokens.len) |i| {
        const t: u32 = @intCast(i);
        if (tree.tokenTag(t) != .identifier) continue;
        const word = tree.tokenSlice(t);
        if (!std.mem.eql(u8, word, "mlx_random_categorical") and !std.mem.eql(u8, word, "random_categorical")) continue;
        if (rule.inTest(owners.items, t)) continue;
        const owner = rule.ownerOf(owners.items, t);
        if (owner) |o| if (onlyTests(owners.items, test_only, o)) continue;
        const key = if (owner) |o| o.key else "-";
        try report.add(tree, t, key, "a categorical draw outside src/sampler.zig: call sampler.drawRowsLogProbs", .{});
    }
}

fn onlyTests(list: []const rule.Owner, marked: []const bool, o: rule.Owner) bool {
    for (list, marked) |c, only| if (c.first == o.first and c.last == o.last) return only;
    return false;
}
