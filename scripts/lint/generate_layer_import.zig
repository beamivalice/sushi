//! Rule `generate-layer-import`: enforces the strict acyclic DAG among the generation, constraint,
//! sampling, prefill-job, and MTP layering modules:
//!
//!   Rank 0: `src/decode_constraints.zig` (MLX-free host leaf), `src/spec_types.zig`
//!   Rank 1: `src/sampler.zig`
//!   Rank 2: `src/mtp_plan.zig`
//!   Rank 3: `src/generate.zig`
//!   Rank 4: `src/mtp_policy.zig`
//!   Rank 5: `src/mtp_round.zig`, `src/prefill_job.zig`
//!   Rank 6 (upper callers, never imported by ranks 0..5): `src/mtp_tick.zig`, `src/scheduler.zig`, `src/server.zig`
//!
//! Additionally:
//! - `src/decode_constraints.zig` must remain MLX-free (never `@import` GPU/MLX runtime modules).
//! - `src/arch/drafter.zig` must never `@import` `src/generate.zig`, `src/mtp_policy.zig`,
//!   `src/mtp_round.zig`, or `src/prefill_job.zig` (keeps the arch drafter seam cycle-free).
const std = @import("std");
const Ast = std.zig.Ast;
const rule = @import("rule.zig");

pub const name = "generate-layer-import";
pub const reason = "decode_constraints/spec_types/sampler/mtp_plan/generate/mtp_policy/mtp_round/prefill_job form a strict acyclic DAG and decode_constraints stays MLX-free";

const Layer = struct { path: []const u8, rank: u8 };

const layers = [_]Layer{
    .{ .path = "src/decode_constraints.zig", .rank = 0 },
    .{ .path = "src/spec_types.zig", .rank = 0 },
    .{ .path = "src/sampler.zig", .rank = 1 },
    .{ .path = "src/mtp_plan.zig", .rank = 2 },
    .{ .path = "src/generate.zig", .rank = 3 },
    .{ .path = "src/mtp_policy.zig", .rank = 4 },
    .{ .path = "src/mtp_round.zig", .rank = 5 },
    .{ .path = "src/prefill_job.zig", .rank = 5 },
    .{ .path = "src/mtp_tick.zig", .rank = 6 },
    .{ .path = "src/scheduler.zig", .rank = 6 },
    .{ .path = "src/server.zig", .rank = 6 },
};

const host_leaf_forbidden_runtime = [_][]const u8{
    "src/mlx.zig",
    "src/trunk.zig",
    "src/model_handle.zig",
    "src/gpu_mem.zig",
    "src/kv_cache.zig",
};

const drafter_seam_forbidden = [_][]const u8{
    "src/generate.zig",
    "src/mtp_policy.zig",
    "src/mtp_round.zig",
    "src/prefill_job.zig",
};

fn rankOf(path: []const u8) ?u8 {
    for (layers) |entry| {
        if (std.mem.eql(u8, entry.path, path)) return entry.rank;
    }
    return null;
}

fn containsPath(list: []const []const u8, path: []const u8) bool {
    for (list) |item| {
        if (std.mem.eql(u8, item, path)) return true;
    }
    return false;
}

pub fn check(arena: std.mem.Allocator, tree: *const Ast, report: rule.Report) !void {
    const self_rank = rankOf(report.file);
    const is_drafter_seam = std.mem.eql(u8, report.file, "src/arch/drafter.zig");
    if ((self_rank == null or self_rank.? >= 6) and !is_drafter_seam) return;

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

        if (is_drafter_seam) {
            if (containsPath(&drafter_seam_forbidden, resolved)) {
                try report.add(tree, t, key, "forbidden drafter-seam @import(\"{s}\"): arch/drafter.zig cannot import generate/mtp_policy/mtp_round/prefill_job", .{target});
            }
            continue;
        }

        const r = self_rank.?;
        if (std.mem.eql(u8, report.file, "src/decode_constraints.zig") and containsPath(&host_leaf_forbidden_runtime, resolved)) {
            try report.add(tree, t, key, "forbidden runtime @import(\"{s}\"): decode_constraints.zig must stay MLX-free for host tests", .{target});
            continue;
        }

        if (rankOf(resolved)) |target_rank| {
            if (target_rank >= r) {
                try report.add(tree, t, key, "forbidden upward/peer @import(\"{s}\"): layer rank {d} cannot import rank {d} ({s})", .{ target, r, target_rank, resolved });
            }
        }
    }
}
