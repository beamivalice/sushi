//! Rule `bills-leaf-import`: enforces three invariants on the billing architecture:
//!
//! 1. Strict acyclic DAG across the `src/billing/` leaf modules (forbidding upward,
//!    peer, runtime-surface, or concrete-architecture `@import`s, including inside functions,
//!    tests, and via relative paths):
//!      Rank 0: `src/billing/ledger.zig`, `src/billing/residency.zig` (pure std-only leaves)
//!      Rank 1: `src/billing/machine.zig`
//!      Rank 2: `src/billing/refusal.zig`
//!      Rank 3: `src/billing/policy.zig`
//!      Rank 4: `src/billing/ledger_plan.zig` (strictly MLX-estimator-free: never imports `legacy_mlx.zig`)
//!      Rank 5: `src/billing/legacy_mlx.zig`  (isolated legacy dynamic / off-ledger MLX estimator)
//!      Rank 6: `src/billing/fixtures_test.zig`
//!      Rank 7: `src/billing/budget.zig`
//!
//!    No leaf (Ranks 0..7) may `@import` `src/billing/root.zig`, `src/billing/static_bill.zig`,
//!    `src/bills.zig`, `src/static_bill.zig`, `src/model_load.zig`, `src/model_load/*`,
//!    `src/scheduler.zig`, `src/server.zig`, `src/memory_bill.zig`,
//!    `src/mlx.zig`, `src/expert_stream.zig`, `src/expert_stream/*`, or any concrete architecture
//!    folder (`src/<arch>/...`).
//!
//! 2. Live Cooler isolation: live Cooler bill/warm/config/media/sched modules (`src/billing/static_bill.zig`,
//!    `src/static_bill.zig`, `src/cooler_warm.zig`, `src/group_sched.zig`, `src/prefill_job.zig`, all non-test
//!    files under `src/hy4flash/`, `src/qwen4/`, and `src/step5/`, `src/dsv41/dsv41_{bill,borrow,config}.zig`,
//!    and non-test scopes of other `src/dsv41/` production files) must never `@import` `src/billing/legacy_mlx.zig`
//!    (or legacy bridge `src/bills_mlx.zig`).
//!
//! 3. Zero forwarder shims in `src/billing/root.zig`: top-level `pub const` re-exports and single-call
//!    `pub fn` forwarder wrappers delegating directly to a billing leaf (`billing/{ledger,residency,
//!    machine,refusal,policy,ledger_plan,legacy_mlx,budget}.zig`) or `server_state.zig` are forbidden;
//!    callers must import the owning leaf module directly.
const std = @import("std");
const Ast = std.zig.Ast;
const Node = Ast.Node;
const rule = @import("rule.zig");

pub const name = "bills-leaf-import";
pub const reason = "src/billing/ leaves form a strict acyclic DAG, live Cooler modules never @import legacy_mlx.zig, and src/billing/root.zig carries zero forwarder shims";

const Layer = struct {
    path: []const u8,
    rank: u8,
};

const layers = [_]Layer{
    .{ .path = "src/billing/ledger.zig", .rank = 0 },
    .{ .path = "src/billing/residency.zig", .rank = 0 },
    .{ .path = "src/billing/machine.zig", .rank = 1 },
    .{ .path = "src/billing/refusal.zig", .rank = 2 },
    .{ .path = "src/billing/policy.zig", .rank = 3 },
    .{ .path = "src/billing/ledger_plan.zig", .rank = 4 },
    .{ .path = "src/billing/legacy_mlx.zig", .rank = 5 },
    .{ .path = "src/billing/fixtures_test.zig", .rank = 6 },
    .{ .path = "src/billing/budget.zig", .rank = 7 },
};

const bills_mlx_paths = [_][]const u8{
    "src/billing/legacy_mlx.zig",
    "src/bills_mlx.zig",
};
/// Temporary Wave B root compatibility bridges. Leaves under `src/billing/` must not bypass the
/// DAG or MLX isolation by importing these (except the two intentional same-rank state bridges:
/// `billing/machine.zig` -> `bills_machine.zig` and `billing/policy.zig` -> `bills_policy.zig`),
/// and `src/billing/root.zig` must not re-export symbols through them.
const legacy_bridge_paths = [_][]const u8{
    "src/ledger.zig",
    "src/bills_machine.zig",
    "src/bills_refusal.zig",
    "src/bills_policy.zig",
    "src/bills_ledger.zig",
    "src/bills_mlx.zig",
    "src/streaming_budget.zig",
};
const bills_top_path = "src/billing/root.zig";
const server_state_path = "src/server_state.zig";

const cooler_no_mlx_strict = [_][]const u8{
    "src/billing/static_bill.zig",
    "src/static_bill.zig",
    "src/cooler_warm.zig",
    "src/group_sched.zig",
    "src/prefill_job.zig",
    "src/dsv41/dsv41_bill.zig",
    "src/dsv41/dsv41_borrow.zig",
    "src/dsv41/dsv41_config.zig",
};

const forbidden_upward = [_][]const u8{
    "src/billing/root.zig",
    "src/billing/static_bill.zig",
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
    "billing",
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
    "text",
    "tool_calls",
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

const CoolerMlxGuard = enum { none, strict, non_test_only };

fn coolerMlxGuard(path: []const u8) CoolerMlxGuard {
    if (inList(&cooler_no_mlx_strict, path)) return .strict;
    if (rule.testFile(path)) return .none;
    if (std.mem.startsWith(u8, path, "src/hy4flash/")) return .strict;
    if (std.mem.startsWith(u8, path, "src/qwen4/")) return .strict;
    if (std.mem.startsWith(u8, path, "src/step5/")) return .strict;
    if (std.mem.startsWith(u8, path, "src/dsv41/")) return .non_test_only;
    return .none;
}

fn bareName(slice: []const u8) []const u8 {
    if (std.mem.startsWith(u8, slice, "@\"")) return slice[2 .. slice.len - 1];
    return slice;
}

fn unwrapGroup(tree: *const Ast, start: Node.Index) Node.Index {
    var n = start;
    while (tree.nodeTag(n) == .grouped_expression) {
        n = tree.nodeData(n).node_and_token[0];
    }
    return n;
}

fn isAllowedWaveBStateBridge(src_file: []const u8, resolved: []const u8) bool {
    return (std.mem.eql(u8, src_file, "src/billing/machine.zig") and std.mem.eql(u8, resolved, "src/bills_machine.zig")) or
        (std.mem.eql(u8, src_file, "src/billing/policy.zig") and std.mem.eql(u8, resolved, "src/bills_policy.zig"));
}

fn isShimTargetModule(resolved: []const u8) bool {
    return rankOf(resolved) != null or inList(&legacy_bridge_paths, resolved) or std.mem.eql(u8, resolved, server_state_path);
}

fn resolvedImportTarget(arena: std.mem.Allocator, tree: *const Ast, dir: []const u8, node: Node.Index) !?[]const u8 {
    const imp = (try rule.importCall(arena, tree, unwrapGroup(tree, node))) orelse return null;
    const target = imp.target orelse return null;
    if (!std.mem.endsWith(u8, target, ".zig")) return null;
    return try std.fs.path.resolvePosix(arena, &.{ dir, target });
}

fn isLeafModuleExpr(
    arena: std.mem.Allocator,
    tree: *const Ast,
    dir: []const u8,
    leaf_aliases: *const std.StringHashMapUnmanaged([]const u8),
    node: Node.Index,
) !?[]const u8 {
    const n = unwrapGroup(tree, node);
    if (tree.nodeTag(n) == .identifier) {
        return leaf_aliases.get(bareName(tree.tokenSlice(tree.nodeMainToken(n))));
    }
    if (try resolvedImportTarget(arena, tree, dir, n)) |resolved| {
        if (isShimTargetModule(resolved)) return resolved;
    }
    return null;
}

fn checkBillsNoShims(arena: std.mem.Allocator, tree: *const Ast, report: rule.Report) !void {
    const dir = std.fs.path.dirname(report.file) orelse return;
    var leaf_aliases: std.StringHashMapUnmanaged([]const u8) = .empty;

    // Pass 1: collect all top-level aliases bound to a bills leaf or server_state.zig.
    for (tree.rootDecls()) |decl_node| {
        const decl = tree.fullVarDecl(decl_node) orelse continue;
        if (tree.tokenTag(decl.ast.mut_token) != .keyword_const) continue;
        const init_node = decl.ast.init_node.unwrap() orelse continue;
        const resolved = (try resolvedImportTarget(arena, tree, dir, init_node)) orelse continue;
        if (!isShimTargetModule(resolved)) continue;
        const alias_name = bareName(tree.tokenSlice(decl.ast.mut_token + 1));
        try leaf_aliases.put(arena, alias_name, resolved);
    }

    // Pass 2: forbid top-level `pub const` leaf/symbol re-exports and single-call `pub fn` forwarders.
    for (tree.rootDecls()) |decl_node| {
        if (tree.fullVarDecl(decl_node)) |decl| {
            if (decl.visib_token == null or tree.tokenTag(decl.ast.mut_token) != .keyword_const) continue;
            const init_node = unwrapGroup(tree, decl.ast.init_node.unwrap() orelse continue);
            const decl_tok = decl.ast.mut_token + 1;
            const decl_name = bareName(tree.tokenSlice(decl_tok));

            if (try isLeafModuleExpr(arena, tree, dir, &leaf_aliases, init_node)) |target_mod| {
                try report.add(tree, decl_tok, decl_name, "forbidden re-export shim '{s}': import {s} directly instead of re-exporting from src/billing/root.zig", .{ decl_name, target_mod });
                continue;
            }
            if (tree.nodeTag(init_node) == .field_access) {
                const lhs = tree.nodeData(init_node).node_and_token[0];
                if (try isLeafModuleExpr(arena, tree, dir, &leaf_aliases, lhs)) |target_mod| {
                    try report.add(tree, decl_tok, decl_name, "forbidden re-export shim '{s}': import symbol directly from {s} instead of re-exporting from src/billing/root.zig", .{ decl_name, target_mod });
                    continue;
                }
            }
            continue;
        }

        if (tree.nodeTag(decl_node) != .fn_decl) continue;
        var proto_buf: [1]Node.Index = undefined;
        const proto = tree.fullFnProto(&proto_buf, decl_node) orelse continue;
        if (proto.visib_token == null) continue;
        const fn_tok = proto.name_token orelse tree.firstToken(decl_node);
        const fn_name = bareName(tree.tokenSlice(fn_tok));
        const body = tree.nodeData(decl_node).node_and_node[1];
        var stmt_buf: [2]Node.Index = undefined;
        const stmts = tree.blockStatements(&stmt_buf, body) orelse continue;
        if (stmts.len != 1) continue;

        var expr = unwrapGroup(tree, stmts[0]);
        if (tree.nodeTag(expr) == .@"return") {
            expr = unwrapGroup(tree, tree.nodeData(expr).opt_node.unwrap() orelse continue);
        }
        if (tree.nodeTag(expr) == .@"try") {
            expr = unwrapGroup(tree, tree.nodeData(expr).node);
        }
        var call_buf: [1]Node.Index = undefined;
        const call = tree.fullCall(&call_buf, expr) orelse continue;
        const callee = unwrapGroup(tree, call.ast.fn_expr);
        if (tree.nodeTag(callee) != .field_access) continue;
        const lhs = tree.nodeData(callee).node_and_token[0];
        if (try isLeafModuleExpr(arena, tree, dir, &leaf_aliases, lhs)) |target_mod| {
            try report.add(tree, fn_tok, fn_name, "forbidden forwarder shim '{s}': callers must call {s} directly instead of forwarding through src/billing/root.zig", .{ fn_name, target_mod });
        }
    }
}

pub fn check(arena: std.mem.Allocator, tree: *const Ast, report: rule.Report) !void {
    if (std.mem.eql(u8, report.file, bills_top_path)) {
        try checkBillsNoShims(arena, tree, report);
        return;
    }

    const src_rank = rankOf(report.file);
    const cooler_guard = coolerMlxGuard(report.file);
    if (src_rank == null and cooler_guard == .none) return;

    const owners = try rule.owners(arena, tree);
    const imports = try rule.collectImports(arena, tree);
    const dir = std.fs.path.dirname(report.file) orelse return;

    for (imports.items) |imp| {
        const key = if (rule.ownerOf(owners.items, imp.token)) |o| o.key else "-";
        if (cooler_guard == .non_test_only and rule.inTest(owners.items, imp.token)) continue;
        const target = imp.target orelse {
            try report.add(tree, imp.token, key, "forbidden non-literal @import(...): bills/Cooler layering requires static literal imports", .{});
            continue;
        };
        if (!std.mem.endsWith(u8, target, ".zig")) continue;

        const resolved = try std.fs.path.resolvePosix(arena, &.{ dir, target });
        if (std.mem.eql(u8, resolved, report.file)) continue;

        if (cooler_guard != .none and inList(&bills_mlx_paths, resolved)) {
            try report.add(tree, imp.token, key, "forbidden Cooler @import(\"{s}\"): live Cooler modules must not import legacy {s}", .{ target, resolved });
            continue;
        }

        if (src_rank) |rank| {
            if (rank == 0) {
                try report.add(tree, imp.token, key, "forbidden leaf @import(\"{s}\"): bills rank 0 ({s}) must stay a pure std-only leaf", .{ target, report.file });
                continue;
            }
            if (inList(&legacy_bridge_paths, resolved) and !isAllowedWaveBStateBridge(report.file, resolved)) {
                try report.add(tree, imp.token, key, "forbidden leaf @import(\"{s}\"): src/billing/ leaves cannot bypass the DAG via legacy bridge {s}", .{ target, resolved });
                continue;
            }
            if (rankOf(resolved)) |dst_rank| {
                if (dst_rank >= rank) {
                    try report.add(tree, imp.token, key, "forbidden leaf @import(\"{s}\"): bills rank {d} cannot import rank {d} ({s})", .{ target, rank, dst_rank, resolved });
                    continue;
                }
            }
            if (inList(&forbidden_upward, resolved) or hasForbiddenPrefix(resolved)) {
                try report.add(tree, imp.token, key, "forbidden leaf @import(\"{s}\"): bills leaf cannot import upward runtime module {s}", .{ target, resolved });
                continue;
            }
            if (isConcreteArchPath(resolved)) {
                try report.add(tree, imp.token, key, "forbidden leaf @import(\"{s}\"): bills leaf cannot import concrete architecture module {s}", .{ target, resolved });
                continue;
            }
        }
    }
}
