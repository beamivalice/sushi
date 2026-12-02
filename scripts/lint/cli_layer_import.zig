//! Rule `cli-layer-import`: enforces the strict acyclic layer DAG across the CLI entrypoint
//! decomposition (forbidding upward, peer, or self `@import`s across top-level decls, function
//! bodies, comptime blocks, and tests):
//!
//!   Rank 0: `src/cli_flags.zig`
//!   Rank 1: `src/cli_dispatch.zig`, `src/cli_serve.zig`, `src/cli_offline.zig`
//!   Rank 2: `src/main.zig`
const std = @import("std");
const Ast = std.zig.Ast;
const rule = @import("rule.zig");

pub const name = "cli-layer-import";
pub const reason = "CLI entrypoint modules obey a strict acyclic DAG (cli_flags < cli_{dispatch,serve,offline} < main)";

const Layer = struct {
    path: []const u8,
    rank: u8,
};

const layers = [_]Layer{
    .{ .path = "src/cli_flags.zig", .rank = 0 },
    .{ .path = "src/cli_dispatch.zig", .rank = 1 },
    .{ .path = "src/cli_serve.zig", .rank = 1 },
    .{ .path = "src/cli_offline.zig", .rank = 1 },
    .{ .path = "src/main.zig", .rank = 2 },
};

fn rankOf(path: []const u8) ?u8 {
    for (layers) |l| if (std.mem.eql(u8, l.path, path)) return l.rank;
    return null;
}

pub fn check(arena: std.mem.Allocator, tree: *const Ast, report: rule.Report) !void {
    const src_rank = rankOf(report.file) orelse return;
    const owners = try rule.owners(arena, tree);
    const imports = try rule.collectImports(arena, tree);
    const dir = std.fs.path.dirname(report.file) orelse return;

    for (imports.items) |imp| {
        const key = if (rule.ownerOf(owners.items, imp.token)) |o| o.key else "-";
        const target = imp.target orelse {
            try report.add(tree, imp.token, key, "forbidden non-literal @import(...): CLI layering requires static literal imports", .{});
            continue;
        };
        if (!std.mem.endsWith(u8, target, ".zig")) continue;
        const resolved = try std.fs.path.resolvePosix(arena, &.{ dir, target });
        if (rankOf(resolved)) |dst_rank| {
            if (dst_rank >= src_rank) {
                try report.add(tree, imp.token, key, "forbidden CLI upward/peer @import(\"{s}\"): rank {d} cannot import rank {d} ({s})", .{ target, src_rank, dst_rank, resolved });
            }
        }
    }
}
