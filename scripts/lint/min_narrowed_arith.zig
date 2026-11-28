//! Rule `min-narrowed-arith`: `@min` with a comptime-known operand returns the smallest integer type that holds that
//! operand (`@min(keys, 4095)` is a `u12`), and an integer literal beside it in `*`, `+` or `<<` takes that type too: the
//! result overflows past the bound's width (`2 * @min(keys, 4095)` at 2,048 keys), illegal behaviour that ReleaseFast
//! does not stop. Widen first: `2 * @as(u64, @min(keys, 4095))`. A comptime-known operand is an integer literal or a
//! `const` of the file initialised by one. AST scan, no Sema.
const std = @import("std");
const Ast = std.zig.Ast;
const rule = @import("rule.zig");

pub const name = "min-narrowed-arith";
pub const reason = "@min of a comptime bound is an integer as narrow as the bound: a literal beside it in * + << overflows that width; widen it with @as first";

fn strip(tree: *const Ast, node: Ast.Node.Index) Ast.Node.Index {
    var n = node;
    while (tree.nodeTag(n) == .grouped_expression) n = tree.nodeData(n).node_and_token[0];
    return n;
}

fn isIntLiteral(tree: *const Ast, node: Ast.Node.Index) bool {
    const n = strip(tree, node);
    if (tree.nodeTag(n) != .number_literal) return false;
    const s = tree.tokenSlice(tree.nodeMainToken(n));
    if (std.mem.indexOfAny(u8, s, ".pP") != null) return false;
    const hex = s.len >= 2 and s[0] == '0' and (s[1] == 'x' or s[1] == 'X');
    return hex or std.mem.indexOfAny(u8, s, "eE") == null;
}

/// The `@min` call `node` is, when one of its operands is comptime-known.
fn boundedMin(tree: *const Ast, consts: *const std.StringHashMapUnmanaged(void), node: Ast.Node.Index) bool {
    const n = strip(tree, node);
    switch (tree.nodeTag(n)) {
        .builtin_call_two, .builtin_call_two_comma, .builtin_call, .builtin_call_comma => {},
        else => return false,
    }
    if (!std.mem.eql(u8, tree.tokenSlice(tree.nodeMainToken(n)), "@min")) return false;
    var buf: [2]Ast.Node.Index = undefined;
    const params = tree.builtinCallParams(&buf, n) orelse return false;
    for (params) |p| {
        const q = strip(tree, p);
        if (isIntLiteral(tree, q)) return true;
        if (tree.nodeTag(q) == .identifier and consts.contains(tree.tokenSlice(tree.nodeMainToken(q)))) return true;
    }
    return false;
}

pub fn check(arena: std.mem.Allocator, tree: *const Ast, report: rule.Report) !void {
    var consts: std.StringHashMapUnmanaged(void) = .empty;
    for (0..tree.nodes.len) |i| {
        const node: Ast.Node.Index = @fromBackingInt(@intCast(i));
        const decl = tree.fullVarDecl(node) orelse continue;
        if (tree.tokenTag(decl.ast.mut_token) != .keyword_const) continue;
        const init = decl.ast.init_node.unwrap() orelse continue;
        if (isIntLiteral(tree, init)) try consts.put(arena, tree.tokenSlice(decl.ast.mut_token + 1), {});
    }
    var owners: ?std.ArrayList(rule.Owner) = null;
    for (0..tree.nodes.len) |i| {
        const node: Ast.Node.Index = @fromBackingInt(@intCast(i));
        const tag = tree.nodeTag(node);
        switch (tag) {
            .mul, .add, .shl => {},
            else => continue,
        }
        const lhs, const rhs = tree.nodeData(node).node_and_node;
        // `<<` takes the LHS type only: `1 << @min(n, 63)` does not narrow to the RHS bound, while `@min(n, 63) << 1` does.
        const narrowed = (boundedMin(tree, &consts, lhs) and isIntLiteral(tree, rhs)) or
            (tag != .shl and isIntLiteral(tree, lhs) and boundedMin(tree, &consts, rhs));
        if (!narrowed) continue;
        if (owners == null) owners = try rule.owners(arena, tree);
        const at = tree.nodeMainToken(node);
        const key = if (rule.ownerOf(owners.?.items, at)) |o| o.key else "-";
        try report.add(tree, at, key, "'{s}' between a literal and a comptime-bounded @min is computed at the bound's width: widen the @min with @as first", .{tree.tokenSlice(at)});
    }
}
