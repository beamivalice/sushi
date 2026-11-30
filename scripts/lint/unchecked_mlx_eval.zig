//! Rule `unchecked-mlx-eval`: `_ = mlx_eval(...)` or `_ = mlx_array_eval(...)` in production code discards MLX's C status
//! code instead of checking it with `mlx.check(...)`, letting an allocator/Metal/fault failure pass unnoticed or leave a
//! lazy graph behind. Skips `*_test.zig`, `test_support.zig`, `test` blocks, and test-only private fns (`rule.testOnly`).
//! Does NOT flag `mlx_async_eval`: async eval only enqueues graph execution without synchronizing, and errors are caught at
//! the subsequent synchronous eval/checkError/item boundary. AST scan, no Sema.
const std = @import("std");
const Ast = std.zig.Ast;
const Node = Ast.Node;
const rule = @import("rule.zig");

pub const name = "unchecked-mlx-eval";
pub const reason = "discarding mlx_eval / mlx_array_eval status lets an MLX error pass silently";

const checked_callees = [_][]const u8{ "mlx_eval", "mlx_array_eval" };

pub fn check(arena: std.mem.Allocator, tree: *const Ast, report: rule.Report) !void {
    if (rule.testFile(report.file)) return;
    const owners = try rule.owners(arena, tree);
    const test_only = try rule.testOnly(arena, tree, owners.items);
    for (0..tree.nodes.len) |i| {
        const node: Node.Index = @enumFromInt(i);
        if (tree.nodeTag(node) != .assign) continue;
        const lhs, var rhs = tree.nodeData(node).node_and_node;
        if (!isDiscard(tree, lhs)) continue;
        while (tree.nodeTag(rhs) == .grouped_expression) {
            rhs = tree.nodeData(rhs).node_and_token[0];
        }
        switch (tree.nodeTag(rhs)) {
            .call_one, .call_one_comma, .call, .call_comma => {},
            else => continue,
        }
        var buf: [1]Node.Index = undefined;
        const call = tree.fullCall(&buf, rhs) orelse continue;
        const tok = calleeToken(tree, call.ast.fn_expr) orelse continue;
        const callee = tree.tokenSlice(tok);
        if (!isTargetCallee(callee)) continue;
        if (rule.inTest(owners.items, tok) or inTestOnly(owners.items, test_only, tok)) continue;
        const owner = if (rule.ownerOf(owners.items, tok)) |o| o.key else "-";
        try report.add(tree, tok, owner, "discarded {s} status: check with mlx.check(...)", .{callee});
    }
}

fn isDiscard(tree: *const Ast, node: Node.Index) bool {
    if (tree.nodeTag(node) != .identifier) return false;
    return std.mem.eql(u8, tree.tokenSlice(tree.nodeMainToken(node)), "_");
}

fn calleeToken(tree: *const Ast, fn_expr: Node.Index) ?u32 {
    var n = fn_expr;
    while (tree.nodeTag(n) == .grouped_expression) {
        n = tree.nodeData(n).node_and_token[0];
    }
    return switch (tree.nodeTag(n)) {
        .identifier => tree.nodeMainToken(n),
        .field_access => tree.nodeData(n).node_and_token[1],
        else => null,
    };
}

fn isTargetCallee(callee: []const u8) bool {
    for (checked_callees) |target| {
        if (std.mem.eql(u8, callee, target)) return true;
    }
    return false;
}

fn inTestOnly(list: []const rule.Owner, test_only: []const bool, tok: u32) bool {
    for (list, test_only) |o, m| {
        if (m and tok >= o.first and tok <= o.last) return true;
    }
    return false;
}
