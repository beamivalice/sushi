//! Rule `testing-expect-error`: flags raw `std.testing.expectError` (and `@import("std").testing.expectError` or
//! lexically scoped aliases such as `const s = std; const t = s.testing; t.expectError(...)`) outside `test_expect.zig`.
//! `std.testing.expectError` formats success payloads with `{any}`, instantiating large printers per payload type
//! and bloating ReleaseFast compile RSS. Use `test_expect.expectError` instead.
const std = @import("std");
const Ast = std.zig.Ast;
const rule = @import("rule.zig");

pub const name = "testing-expect-error";
pub const reason = "std.testing.expectError formats success payloads with {any}, bloating ReleaseFast compile RSS; use test_expect.expectError";

const BindingKind = enum { std, testing, unknown, other };

const Scope = struct {
    first: u32,
    last: u32,
    is_container: bool,
    parent: ?usize = null,
};

const Binding = struct {
    name: []const u8,
    scope_idx: usize,
    visible_after: u32,
    init_node: ?Ast.Node.Index,
    kind: BindingKind = .other,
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

fn innermostScope(scopes: []const Scope, tok: u32) usize {
    var best: usize = 0;
    var best_span: u32 = scopes[0].last - scopes[0].first;
    for (scopes[1..], 1..) |s, idx| {
        if (tok < s.first or tok > s.last) continue;
        const span = s.last - s.first;
        if (span < best_span or (span == best_span and idx > best)) {
            best = idx;
            best_span = span;
        }
    }
    return best;
}

fn lookup(scopes: []const Scope, bindings: []const Binding, start_scope: usize, at_tok: u32, ident: []const u8) ?BindingKind {
    var cur: ?usize = start_scope;
    while (cur) |scope_idx| {
        const sc = scopes[scope_idx];
        var matched: ?Binding = null;
        for (bindings) |b| {
            if (b.scope_idx != scope_idx) continue;
            if (!std.mem.eql(u8, b.name, ident)) continue;
            if (sc.is_container) {
                if (matched == null or b.kind == .std or b.kind == .testing) matched = b;
            } else {
                if (b.visible_after >= at_tok) continue;
                if (matched == null or b.visible_after > matched.?.visible_after) matched = b;
            }
        }
        if (matched) |m| return m.kind;
        cur = sc.parent;
    }
    return null;
}

fn classify(
    arena: std.mem.Allocator,
    tree: *const Ast,
    scopes: []const Scope,
    bindings: []const Binding,
    scope_idx: usize,
    at_tok: u32,
    raw: Ast.Node.Index,
) !BindingKind {
    const n = unwrap(tree, raw);
    if (try rule.importCall(arena, tree, n)) |imp| {
        if (imp.target) |tgt| if (std.mem.eql(u8, tgt, "std")) return .std;
        return .other;
    }
    return switch (tree.nodeTag(n)) {
        .identifier => {
            const tok = tree.nodeMainToken(n);
            const ident = tree.tokenSlice(tok);
            if (lookup(scopes, bindings, scope_idx, at_tok, ident)) |kind| {
                if (kind != .unknown) return kind;
            }
            return if (std.mem.eql(u8, ident, "std")) .std else .other;
        },
        .field_access => {
            const pair = tree.nodeData(n).node_and_token;
            if (!std.mem.eql(u8, tree.tokenSlice(pair[1]), "testing")) return .other;
            return if ((try classify(arena, tree, scopes, bindings, scope_idx, at_tok, pair[0])) == .std) .testing else .other;
        },
        else => .other,
    };
}

fn initialKind(tree: *const Ast, init_node: ?Ast.Node.Index) BindingKind {
    const raw = init_node orelse return .other;
    return switch (tree.nodeTag(unwrap(tree, raw))) {
        .identifier, .field_access => .unknown,
        else => .other,
    };
}

pub fn check(arena: std.mem.Allocator, tree: *const Ast, report: rule.Report) !void {
    if (std.mem.eql(u8, std.fs.path.basename(report.file), "test_expect.zig")) return;

    const owners = try rule.owners(arena, tree);

    var scopes: std.ArrayList(Scope) = .empty;
    try scopes.append(arena, .{ .first = 0, .last = @intCast(tree.tokens.len), .is_container = true });

    for (0..tree.nodes.len) |i| {
        const node: Ast.Node.Index = @fromBackingInt(@intCast(i));
        const tag = tree.nodeTag(node);
        var buf: [2]Ast.Node.Index = undefined;
        const is_container = tree.fullContainerDecl(&buf, node) != null;
        const is_block = switch (tag) {
            .block, .block_semicolon, .block_two, .block_two_semicolon => true,
            else => false,
        };
        const is_fn = tag == .fn_decl;
        if (!is_container and !is_block and !is_fn) continue;
        try scopes.append(arena, .{
            .first = tree.firstToken(node),
            .last = tree.lastToken(node),
            .is_container = is_container,
        });
    }

    for (scopes.items[1..], 1..) |*s, idx| {
        var parent_idx: usize = 0;
        var parent_span: u32 = scopes.items[0].last - scopes.items[0].first;
        for (scopes.items[1..], 1..) |cand, cidx| {
            if (cidx == idx) continue;
            if (cand.first > s.first or cand.last < s.last) continue;
            const span = cand.last - cand.first;
            if (span == s.last - s.first and cidx > idx) continue;
            if (span < parent_span) {
                parent_idx = cidx;
                parent_span = span;
            }
        }
        s.parent = parent_idx;
    }

    var bindings: std.ArrayList(Binding) = .empty;
    for (0..tree.nodes.len) |i| {
        const node: Ast.Node.Index = @fromBackingInt(@intCast(i));
        if (tree.fullVarDecl(node)) |decl| {
            const mut_tok = decl.ast.mut_token;
            const is_const = tree.tokenTag(mut_tok) == .keyword_const;
            const scope_idx = innermostScope(scopes.items, mut_tok);
            const init_opt = if (is_const) decl.ast.init_node.unwrap() else null;
            try bindings.append(arena, .{
                .name = tree.tokenSlice(mut_tok + 1),
                .scope_idx = scope_idx,
                .visible_after = tree.lastToken(node),
                .init_node = init_opt,
                .kind = initialKind(tree, init_opt),
            });
            continue;
        }
        if (tree.nodeTag(node) == .fn_decl) {
            var buf: [1]Ast.Node.Index = undefined;
            const proto = tree.fullFnProto(&buf, node) orelse continue;
            const fn_scope = innermostScope(scopes.items, tree.firstToken(node));
            var it = proto.iterate(tree);
            while (it.next()) |param| {
                const name_tok = param.name_token orelse continue;
                try bindings.append(arena, .{
                    .name = tree.tokenSlice(name_tok),
                    .scope_idx = fn_scope,
                    .visible_after = tree.firstToken(node),
                    .init_node = null,
                    .kind = .other,
                });
            }
        }
    }

    var changed = true;
    while (changed) {
        changed = false;
        for (bindings.items) |*b| {
            if (b.kind == .std or b.kind == .testing) continue;
            const init_node = b.init_node orelse continue;
            const next = try classify(arena, tree, scopes.items, bindings.items, b.scope_idx, tree.firstToken(init_node), init_node);
            if (next == .std or next == .testing) {
                b.kind = next;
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
        const scope_idx = innermostScope(scopes.items, field_tok);
        if ((try classify(arena, tree, scopes.items, bindings.items, scope_idx, field_tok, lhs)) != .testing) continue;
        const owner = if (rule.ownerOf(owners.items, field_tok)) |o| o.key else "-";
        const base_name = if (tree.nodeTag(lhs) == .identifier) tree.tokenSlice(tree.nodeMainToken(lhs)) else "std.testing";
        try report.add(tree, field_tok, owner, "{s}.expectError formats payloads with {{any}}; use test_expect.expectError", .{base_name});
    }
}
