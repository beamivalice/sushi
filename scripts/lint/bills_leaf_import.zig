//! Rule `bills-leaf-import`: enforces the strict acyclic DAG across the bills & streaming-budget
//! leaf modules and forbids upward, peer, runtime-surface, or concrete-architecture `@import`s
//! (including inside functions, tests, and via relative paths).
//!
//! Strict topological ranks (every internal edge must satisfy `src_rank > dst_rank`):
//!   Rank 0: `src/bills_machine.zig`
//!   Rank 1: `src/bills_refusal.zig`
//!   Rank 2: `src/bills_policy.zig`
//!   Rank 3: `src/bills_ledger.zig`  (strictly MLX-estimator-free: never imports `bills_mlx.zig`)
//!   Rank 4: `src/bills_mlx.zig`     (isolated legacy dynamic / off-ledger MLX estimator)
//!   Rank 5: `src/bills_fixtures_test.zig`
//!   Rank 6: `src/streaming_budget.zig`
//!
//! No leaf (Ranks 0..6) may `@import` `src/bills.zig`, `src/model_load.zig`, `src/model_load/*`,
//! `src/scheduler.zig`, `src/server.zig`, `src/static_bill.zig`, `src/memory_bill.zig`,
//! `src/mlx.zig`, `src/expert_stream.zig`, `src/expert_stream/*`, or any concrete architecture
//! folder (`src/<arch>/...`).
const std = @import("std");
const Ast = std.zig.Ast;
const rule = @import("rule.zig");

pub const name = "bills-leaf-import";
pub const reason = "bills/streaming-budget leaves form a strict acyclic DAG and never @import bills.zig, model_load.zig, scheduler.zig, server.zig, mlx.zig, or concrete arch modules";

const Layer = struct {
    path: []const u8,
    rank: u8,
};

const layers = [_]Layer{
    .{ .path = "src/bills_machine.zig", .rank = 0 },
    .{ .path = "src/bills_refusal.zig", .rank = 1 },
    .{ .path = "src/bills_policy.zig", .rank = 2 },
    .{ .path = "src/bills_ledger.zig", .rank = 3 },
    .{ .path = "src/bills_mlx.zig", .rank = 4 },
    .{ .path = "src/bills_fixtures_test.zig", .rank = 5 },
    .{ .path = "src/streaming_budget.zig", .rank = 6 },
};

const forbidden_upward = [_][]const u8{
    "src/bills.zig",
    "src/model_load.zig",
    "src/scheduler.zig",
    "src/server.zig",
    "src/static_bill.zig",
    "src/memory_bill.zig",
    "src/mlx.zig",
    "src/expert_stream.zig",
};

const forbidden_prefixes = [_][]const u8{
    "src/model_load/",
    "src/expert_stream/",
};

/// Non-architecture shared subdirectories under `src/`. Any other `src/<subdir>/...` path is a
/// concrete architecture folder and cannot be imported by a bills leaf module.
const shared_subdirs = [_][]const u8{
    "arch",
    "encoder",
    "exl3",
    "exl3_ubench",
    "expert_stream",
    "fixtures",
    "kernels",
    "model_load",
    "scheduler",
    "sushibar",
    "template",
    "tensor",
    "tp",
    "webui",
    "assets",
};

fn rankOf(path: []const u8) ?u8 {
    for (layers) |l| if (std.mem.eql(u8, l.path, path)) return l.rank;
    return null;
}

fn inList(list: []const []const u8, value: []const u8) bool {
    for (list) |item| if (std.mem.eql(u8, item, value)) return true;
    return false;
}

fn hasForbiddenPrefix(path: []const u8) bool {
    for (forbidden_prefixes) |pfx| if (std.mem.startsWith(u8, path, pfx)) return true;
    return false;
}

fn isConcreteArchPath(path: []const u8) bool {
    if (!std.mem.startsWith(u8, path, "src/")) return false;
    const rest = path["src/".len..];
    const slash = std.mem.indexOfScalar(u8, rest, '/') orelse return false;
    return !inList(&shared_subdirs, rest[0..slash]);
}

pub fn check(arena: std.mem.Allocator, tree: *const Ast, report: rule.Report) !void {
    const src_rank = rankOf(report.file) orelse return;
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
        if (!std.mem.endsWith(u8, target, ".zig")) continue;

        const resolved = std.fs.path.resolvePosix(arena, &.{ dir, target }) catch continue;
        if (std.mem.eql(u8, resolved, report.file)) continue;
        const key = if (rule.ownerOf(owners.items, t)) |o| o.key else "-";

        if (rankOf(resolved)) |dst_rank| {
            if (dst_rank >= src_rank) {
                try report.add(tree, t, key, "forbidden leaf @import(\"{s}\"): bills rank {d} cannot import rank {d} ({s})", .{ target, src_rank, dst_rank, resolved });
                continue;
            }
        }
        if (inList(&forbidden_upward, resolved) or hasForbiddenPrefix(resolved)) {
            try report.add(tree, t, key, "forbidden leaf @import(\"{s}\"): bills leaf cannot import upward runtime module {s}", .{ target, resolved });
            continue;
        }
        if (isConcreteArchPath(resolved)) {
            try report.add(tree, t, key, "forbidden leaf @import(\"{s}\"): bills leaf cannot import concrete architecture module {s}", .{ target, resolved });
            continue;
        }
    }
}
