//! Rule `testing-expect-error`: flags raw `std.testing.expectError` (and `@import("std").testing.expectError` or
//! aliases like `testing.expectError` / `t.expectError` bound to `std.testing`) outside `test_expect.zig` files.
//! `std.testing.expectError` formats success payloads with `{any}`, instantiating large printers per payload type
//! and bloating ReleaseFast compile RSS. Use `test_expect.expectError` instead.
const std = @import("std");
const Ast = std.zig.Ast;
const rule = @import("rule.zig");

pub const name = "testing-expect-error";
pub const reason = "std.testing.expectError formats success payloads with {any}, bloating ReleaseFast compile RSS; use test_expect.expectError";

const Scope = struct {
    first: u32,
    last: u32,

    fn contains(self: Scope, tok: u32) bool {
        return tok >= self.first and tok <= self.last;
    }
};

const Alias = struct {
    name: []const u8,
    scope: Scope,
};

fn unwrap(tree: *const Ast, start: Ast.Node.Index) Ast.Node.Index {
    var n = start;
    while (true) {
        switch (tree.nodeTag(n)) {
            .grouped_expression => n = tree.nodeData(n).node_and_token[0],
            .@"comptime" => n = tree.nodeData(n).node,
            else => return n,
        }
    }
}

fn scopeOf(list: []const rule.Owner, tree: *const Ast, tok: u32) Scope {
    if (rule.ownerOf(list, tok)) |o| return .{ .first = o.first, .last = o.last };
    return .{ .first = 0, .last = @intCast(tree.tokens.len) };
}

fn hasAlias(aliases: []const Alias, ident: []const u8, tok: u32) bool {
    for (aliases) |a| {
        if (std.mem.eql(u8, a.name, ident) and a.scope.contains(tok)) return true;
    }
    return false;
}

fn isStdExpr(arena: std.mem.Allocator, tree: *const Ast, raw: Ast.Node.Index, std_aliases: []const Alias) !bool {
    const n = unwrap(tree, raw);
    if (tree.nodeTag(n) == .identifier) {
        const ident = tree.tokenSlice(tree.nodeMainToken(n));
        if (std.mem.eql(u8, ident, "std")) return true;
        return hasAlias(std_aliases, ident, tree.nodeMainToken(n));
    }
    if (try rule.importCall(arena, tree, n)) |imp| {
        if (imp.target) |tgt| return std.mem.eql(u8, tgt, "std");
    }
    return false;
}

fn isRawTestingExpr(arena: std.mem.Allocator, tree: *const Ast, raw: Ast.Node.Index, std_aliases: []const Alias) !bool {
    const n = unwrap(tree, raw);
    if (tree.nodeTag(n) != .field_access) return false;
    const pair = tree.nodeData(n).node_and_token;
    if (!std.mem.eql(u8, tree.tokenSlice(pair[1]), "testing")) return false;
    return isStdExpr(arena, tree, pair[0], std_aliases);
}

fn isTestingExpr(arena: std.mem.Allocator, tree: *const Ast, raw: Ast.Node.Index, std_aliases: []const Alias, testing_aliases: []const Alias) !bool {
    const n = unwrap(tree, raw);
    if (try isRawTestingExpr(arena, tree, n, std_aliases)) return true;
    if (tree.nodeTag(n) == .identifier) {
        return hasAlias(testing_aliases, tree.tokenSlice(tree.nodeMainToken(n)), tree.nodeMainToken(n));
    }
    return false;
}

pub fn check(arena: std.mem.Allocator, tree: *const Ast, report: rule.Report) !void {
    if (std.mem.eql(u8, std.fs.path.basename(report.file), "test_expect.zig")) return;

    const owners = try rule.owners(arena, tree);
    var std_aliases: std.ArrayList(Alias) = .empty;
    var testing_aliases: std.ArrayList(Alias) = .empty;

    for (0..tree.nodes.len) |i| {
        const node: Ast.Node.Index = @fromBackingInt(@intCast(i));
        const decl = tree.fullVarDecl(node) orelse continue;
        if (tree.tokenTag(decl.ast.mut_token) != .keyword_const) continue;
        const init_node = decl.ast.init_node.unwrap() orelse continue;
        if (try rule.importCall(arena, tree, unwrap(tree, init_node))) |imp| {
            if (imp.target) |tgt| if (std.mem.eql(u8, tgt, "std")) {
                const ident = tree.tokenSlice(decl.ast.mut_token + 1);
                try std_aliases.append(arena, .{ .name = ident, .scope = scopeOf(owners.items, tree, decl.ast.mut_token) });
            };
        }
    }

    var changed = true;
    while (changed) {
        changed = false;
        for (0..tree.nodes.len) |i| {
            const node: Ast.Node.Index = @fromBackingInt(@intCast(i));
            const decl = tree.fullVarDecl(node) orelse continue;
            if (tree.tokenTag(decl.ast.mut_token) != .keyword_const) continue;
            const init_node = decl.ast.init_node.unwrap() orelse continue;
            if (!(try isTestingExpr(arena, tree, init_node, std_aliases.items, testing_aliases.items))) continue;
            const ident = tree.tokenSlice(decl.ast.mut_token + 1);
            const scope = scopeOf(owners.items, tree, decl.ast.mut_token);
            var exists = false;
            for (testing_aliases.items) |a| {
                if (std.mem.eql(u8, a.name, ident) and a.scope.first == scope.first and a.scope.last == scope.last) {
                    exists = true;
                    break;
                }
            }
            if (!exists) {
                try testing_aliases.append(arena, .{ .name = ident, .scope = scope });
                changed = true;
            }
        }
    }

    for (0..tree.nodes.len) |i| {
        const node: Ast.Node.Index = @fromBackingInt(@intCast(i));
        if (tree.nodeTag(node) != .field_access) continue;
        const pair = tree.nodeData(node).node_and_token;
        const field_tok = pair[1];
        if (!std.mem.eql(u8, tree.tokenSlice(field_tok), "expectError")) continue;
        const lhs = unwrap(tree, pair[0]);
        if (!(try isTestingExpr(arena, tree, lhs, std_aliases.items, testing_aliases.items))) continue;
        const owner = if (rule.ownerOf(owners.items, field_tok)) |o| o.key else "-";
        const base_name = if (tree.nodeTag(lhs) == .identifier) tree.tokenSlice(tree.nodeMainToken(lhs)) else "std.testing";
        try report.add(tree, field_tok, owner, "{s}.expectError formats payloads with {{any}}; use test_expect.expectError", .{base_name});
    }
}
