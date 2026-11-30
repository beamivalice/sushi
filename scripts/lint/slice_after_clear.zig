//! Rule `slice-after-clear`: a binding derived from `X.items` (`X.items`, `X.items[...]`, or a call taking `X.items`
//! or an already-tainted binding) read after `X.clearRetainingCapacity()`, `X.clearAndFree(...)`,
//! `X.shrinkRetainingCapacity(...)`, or `X.shrinkAndFree(...)` in the same lexical block. Clearing or shrinking an
//! ArrayList invalidates any slice into its backing buffer (and under ReleaseSafe poisons `items`). AST scan, no Sema.
const std = @import("std");
const Ast = std.zig.Ast;
const Node = Ast.Node;
const rule = @import("rule.zig");

pub const name = "slice-after-clear";
pub const reason = "clearing or shrinking an ArrayList invalidates any slice or call result derived from its .items";

const Binding = struct {
    name: []const u8,
    source: []const u8,
    invalidated: bool = false,
    clear_token: u32 = 0,
};

const Ctx = struct {
    arena: std.mem.Allocator,
    tree: *const Ast,
    report: rule.Report,
    owners: []const rule.Owner,
};

const clear_methods = [_][]const u8{
    "clearRetainingCapacity",
    "clearAndFree",
    "shrinkRetainingCapacity",
    "shrinkAndFree",
};

const copy_helpers = [_][]const u8{
    "dupe",
    "dupeZ",
    "toOwnedSlice",
    "allocPrint",
    "alloc",
};

const transparent_builtins = [_][]const u8{
    "@as",
    "@ptrCast",
    "@alignCast",
    "@constCast",
    "@volatileCast",
};

pub fn check(arena: std.mem.Allocator, tree: *const Ast, report: rule.Report) !void {
    const owners = try rule.owners(arena, tree);
    const ctx: Ctx = .{
        .arena = arena,
        .tree = tree,
        .report = report,
        .owners = owners.items,
    };
    for (tree.rootDecls()) |decl| try visitDecl(ctx, decl);
}

fn visitDecl(ctx: Ctx, node: Node.Index) anyerror!void {
    const tree = ctx.tree;
    switch (tree.nodeTag(node)) {
        .fn_decl => {
            var empty: std.ArrayList(Binding) = .empty;
            try visitExpr(ctx, &empty, tree.nodeData(node).node_and_node[1]);
        },
        .test_decl => {
            var empty: std.ArrayList(Binding) = .empty;
            try visitExpr(ctx, &empty, tree.nodeData(node).opt_token_and_node[1]);
        },
        .global_var_decl, .local_var_decl, .simple_var_decl, .aligned_var_decl => {
            const decl = tree.fullVarDecl(node) orelse return;
            if (decl.ast.init_node.unwrap()) |init| {
                var empty: std.ArrayList(Binding) = .empty;
                try visitExpr(ctx, &empty, init);
            }
        },
        else => {
            var buf: [2]Node.Index = undefined;
            if (tree.fullContainerDecl(&buf, node)) |cd| {
                for (cd.ast.members) |m| try visitDecl(ctx, m);
            }
        },
    }
}

fn cloneBindings(arena: std.mem.Allocator, src: []const Binding) !std.ArrayList(Binding) {
    var out: std.ArrayList(Binding) = .empty;
    try out.appendSlice(arena, src);
    return out;
}

fn findBinding(bindings: []Binding, ident: []const u8) ?*Binding {
    for (bindings) |*b| {
        if (std.mem.eql(u8, b.name, ident)) return b;
    }
    return null;
}

fn setBinding(arena: std.mem.Allocator, bindings: *std.ArrayList(Binding), ident: []const u8, source: ?[]const u8) !void {
    if (std.mem.eql(u8, ident, "_")) return;
    for (bindings.items, 0..) |*b, i| {
        if (!std.mem.eql(u8, b.name, ident)) continue;
        if (source) |s| {
            b.* = .{ .name = ident, .source = s, .invalidated = false, .clear_token = 0 };
        } else {
            _ = bindings.swapRemove(i);
        }
        return;
    }
    if (source) |s| {
        try bindings.append(arena, .{ .name = ident, .source = s });
    }
}

fn exprPath(arena: std.mem.Allocator, tree: *const Ast, node: Node.Index) !?[]const u8 {
    return switch (tree.nodeTag(node)) {
        .identifier => tree.tokenSlice(tree.nodeMainToken(node)),
        .grouped_expression => try exprPath(arena, tree, tree.nodeData(node).node_and_token[0]),
        .deref => blk: {
            const base = (try exprPath(arena, tree, tree.nodeData(node).node)) orelse return null;
            break :blk try std.fmt.allocPrint(arena, "{s}.*", .{base});
        },
        .field_access => blk: {
            const base_node, const field_tok = tree.nodeData(node).node_and_token;
            const base = (try exprPath(arena, tree, base_node)) orelse return null;
            break :blk try std.fmt.allocPrint(arena, "{s}.{s}", .{ base, tree.tokenSlice(field_tok) });
        },
        else => null,
    };
}

fn calleeName(tree: *const Ast, fn_expr: Node.Index) ?[]const u8 {
    return switch (tree.nodeTag(fn_expr)) {
        .identifier => tree.tokenSlice(tree.nodeMainToken(fn_expr)),
        .field_access => tree.tokenSlice(tree.nodeData(fn_expr).node_and_token[1]),
        .grouped_expression => calleeName(tree, tree.nodeData(fn_expr).node_and_token[0]),
        else => null,
    };
}

fn isOneOf(needle: []const u8, haystack: []const []const u8) bool {
    for (haystack) |h| if (std.mem.eql(u8, needle, h)) return true;
    return false;
}

fn clearTarget(arena: std.mem.Allocator, tree: *const Ast, fn_expr: Node.Index) !?[]const u8 {
    var n = fn_expr;
    while (tree.nodeTag(n) == .grouped_expression) n = tree.nodeData(n).node_and_token[0];
    if (tree.nodeTag(n) != .field_access) return null;
    const base, const field_tok = tree.nodeData(n).node_and_token;
    if (!isOneOf(tree.tokenSlice(field_tok), &clear_methods)) return null;
    return try exprPath(arena, tree, base);
}

fn taintedSource(arena: std.mem.Allocator, tree: *const Ast, bindings: []const Binding, node: Node.Index) anyerror!?[]const u8 {
    switch (tree.nodeTag(node)) {
        .grouped_expression => return try taintedSource(arena, tree, bindings, tree.nodeData(node).node_and_token[0]),
        .@"try", .@"comptime", .@"nosuspend" => return try taintedSource(arena, tree, bindings, tree.nodeData(node).node),
        .unwrap_optional => return try taintedSource(arena, tree, bindings, tree.nodeData(node).node_and_token[0]),
        .identifier => {
            const ident = tree.tokenSlice(tree.nodeMainToken(node));
            for (bindings) |b| if (std.mem.eql(u8, b.name, ident)) return b.source;
            return null;
        },
        .field_access => {
            const base, const field_tok = tree.nodeData(node).node_and_token;
            const field = tree.tokenSlice(field_tok);
            if (std.mem.eql(u8, field, "len") or std.mem.eql(u8, field, "capacity")) return null;
            if (std.mem.eql(u8, field, "items")) return try exprPath(arena, tree, base);
            return try taintedSource(arena, tree, bindings, base);
        },
        .slice, .slice_open, .slice_sentinel => {
            const s = tree.fullSlice(node) orelse return null;
            return try taintedSource(arena, tree, bindings, s.ast.sliced);
        },
        .@"orelse", .@"catch" => {
            const lhs, const rhs = tree.nodeData(node).node_and_node;
            if (try taintedSource(arena, tree, bindings, lhs)) |src| return src;
            return try taintedSource(arena, tree, bindings, rhs);
        },
        .@"if", .if_simple => {
            const fi = tree.fullIf(node) orelse return null;
            if (try taintedSource(arena, tree, bindings, fi.ast.then_expr)) |src| return src;
            if (fi.ast.else_expr.unwrap()) |el| return try taintedSource(arena, tree, bindings, el);
            return null;
        },
        .call_one, .call_one_comma, .call, .call_comma => {
            var buf: [1]Node.Index = undefined;
            const call = tree.fullCall(&buf, node) orelse return null;
            if (calleeName(tree, call.ast.fn_expr)) |cname| {
                if (isOneOf(cname, &copy_helpers) or isOneOf(cname, &clear_methods)) return null;
            }
            if (tree.nodeTag(call.ast.fn_expr) == .field_access) {
                const recv = tree.nodeData(call.ast.fn_expr).node_and_token[0];
                if (try taintedSource(arena, tree, bindings, recv)) |src| return src;
            }
            for (call.ast.params) |arg| {
                if (try taintedSource(arena, tree, bindings, arg)) |src| return src;
            }
            return null;
        },
        .builtin_call_two, .builtin_call_two_comma, .builtin_call, .builtin_call_comma => {
            if (!isOneOf(tree.tokenSlice(tree.nodeMainToken(node)), &transparent_builtins)) return null;
            var buf: [2]Node.Index = undefined;
            const params = tree.builtinCallParams(&buf, node) orelse return null;
            if (params.len == 0) return null;
            return try taintedSource(arena, tree, bindings, params[params.len - 1]);
        },
        else => return null,
    }
}

fn reportInvalidated(ctx: Ctx, tok: u32, b: Binding) !void {
    const owner = if (rule.ownerOf(ctx.owners, tok)) |o| o.key else "-";
    const clear_line = ctx.tree.tokenLocation(0, b.clear_token).line + 1;
    try ctx.report.add(
        ctx.tree,
        tok,
        owner,
        "'{s}' (derived from '{s}.items') read after '{s}' was cleared on line {d}",
        .{ b.name, b.source, b.source, clear_line },
    );
}

fn blockDeferFrees(tree: *const Ast, stmts: []const Node.Index, ident: []const u8) bool {
    for (stmts) |st| {
        const tag = tree.nodeTag(st);
        if (tag != .@"defer" and tag != .@"errdefer") continue;
        if (exprFreesIdent(tree, tree.nodeData(st).node, ident)) return true;
    }
    return false;
}

fn exprFreesIdent(tree: *const Ast, node: Node.Index, ident: []const u8) bool {
    return switch (tree.nodeTag(node)) {
        .assign => exprFreesIdent(tree, tree.nodeData(node).node_and_node[1], ident),
        .block, .block_semicolon, .block_two, .block_two_semicolon => blk: {
            var buf: [2]Node.Index = undefined;
            const stmts = tree.blockStatements(&buf, node) orelse break :blk false;
            for (stmts) |st| if (exprFreesIdent(tree, st, ident)) break :blk true;
            break :blk false;
        },
        .call_one, .call_one_comma, .call, .call_comma => blk: {
            var buf: [1]Node.Index = undefined;
            const call = tree.fullCall(&buf, node) orelse break :blk false;
            const cname = calleeName(tree, call.ast.fn_expr) orelse break :blk false;
            const is_free = std.mem.eql(u8, cname, "free") or std.mem.eql(u8, cname, "deinit") or std.mem.endsWith(u8, cname, "_free");
            if (!is_free) break :blk false;
            if (tree.nodeTag(call.ast.fn_expr) == .field_access) {
                const recv = tree.nodeData(call.ast.fn_expr).node_and_token[0];
                if (tree.nodeTag(recv) == .identifier and std.mem.eql(u8, tree.tokenSlice(tree.nodeMainToken(recv)), ident)) break :blk true;
            }
            for (call.ast.params) |p| {
                if (tree.nodeTag(p) == .identifier and std.mem.eql(u8, tree.tokenSlice(tree.nodeMainToken(p)), ident)) break :blk true;
            }
            break :blk false;
        },
        else => false,
    };
}

fn visitStmt(ctx: Ctx, bindings: *std.ArrayList(Binding), stmts: []const Node.Index, stmt_idx: usize, node: Node.Index) anyerror!void {
    const tree = ctx.tree;
    if (tree.fullVarDecl(node)) |decl| {
        if (decl.ast.init_node.unwrap()) |init| {
            try visitExpr(ctx, bindings, init);
            const ident = tree.tokenSlice(decl.ast.mut_token + 1);
            const src = if (blockDeferFrees(tree, stmts[stmt_idx + 1 ..], ident))
                null
            else
                try taintedSource(ctx.arena, tree, bindings.items, init);
            try setBinding(ctx.arena, bindings, ident, src);
        }
        return;
    }
    switch (tree.nodeTag(node)) {
        .assign => {
            const lhs, const rhs = tree.nodeData(node).node_and_node;
            try visitExpr(ctx, bindings, rhs);
            if (tree.nodeTag(lhs) == .identifier) {
                const src = try taintedSource(ctx.arena, tree, bindings.items, rhs);
                try setBinding(ctx.arena, bindings, tree.tokenSlice(tree.nodeMainToken(lhs)), src);
            } else {
                try visitExpr(ctx, bindings, lhs);
            }
        },
        .assign_destructure => {
            const ad = tree.assignDestructure(node);
            try visitExpr(ctx, bindings, ad.ast.value_expr);
            for (ad.ast.variables) |v| {
                if (tree.fullVarDecl(v)) |vd| {
                    try setBinding(ctx.arena, bindings, tree.tokenSlice(vd.ast.mut_token + 1), null);
                } else if (tree.nodeTag(v) == .identifier) {
                    try setBinding(ctx.arena, bindings, tree.tokenSlice(tree.nodeMainToken(v)), null);
                } else {
                    try visitExpr(ctx, bindings, v);
                }
            }
        },
        else => try visitExpr(ctx, bindings, node),
    }
}

fn visitExpr(ctx: Ctx, bindings: *std.ArrayList(Binding), node: Node.Index) anyerror!void {
    const tree = ctx.tree;
    switch (tree.nodeTag(node)) {
        .identifier => {
            const ident = tree.tokenSlice(tree.nodeMainToken(node));
            if (findBinding(bindings.items, ident)) |b| {
                if (b.invalidated) try reportInvalidated(ctx, tree.nodeMainToken(node), b.*);
            }
        },
        .block, .block_semicolon, .block_two, .block_two_semicolon => {
            var buf: [2]Node.Index = undefined;
            const stmts = tree.blockStatements(&buf, node) orelse return;
            var sub = try cloneBindings(ctx.arena, bindings.items);
            for (stmts, 0..) |st, idx| try visitStmt(ctx, &sub, stmts, idx, st);
        },
        .@"defer", .@"errdefer" => {
            var sub = try cloneBindings(ctx.arena, bindings.items);
            try visitExpr(ctx, &sub, tree.nodeData(node).node);
        },
        .fn_decl, .test_decl => try visitDecl(ctx, node),
        .field_access, .unwrap_optional => try visitExpr(ctx, bindings, tree.nodeData(node).node_and_token[0]),
        .grouped_expression => try visitExpr(ctx, bindings, tree.nodeData(node).node_and_token[0]),
        .@"try", .@"comptime", .@"nosuspend", .address_of, .deref, .negation, .bit_not, .bool_not, .negation_wrap => {
            try visitExpr(ctx, bindings, tree.nodeData(node).node);
        },
        .@"return" => if (tree.nodeData(node).opt_node.unwrap()) |v| try visitExpr(ctx, bindings, v),
        .@"break" => if (tree.nodeData(node).opt_token_and_opt_node[1].unwrap()) |v| try visitExpr(ctx, bindings, v),
        .slice, .slice_open, .slice_sentinel => {
            const s = tree.fullSlice(node) orelse return;
            try visitExpr(ctx, bindings, s.ast.sliced);
            try visitExpr(ctx, bindings, s.ast.start);
            if (s.ast.end.unwrap()) |e| try visitExpr(ctx, bindings, e);
            if (s.ast.sentinel.unwrap()) |sen| try visitExpr(ctx, bindings, sen);
        },
        .array_access => {
            const arr, const idx = tree.nodeData(node).node_and_node;
            try visitExpr(ctx, bindings, arr);
            try visitExpr(ctx, bindings, idx);
        },
        .call_one, .call_one_comma, .call, .call_comma => {
            var buf: [1]Node.Index = undefined;
            const call = tree.fullCall(&buf, node) orelse return;
            try visitExpr(ctx, bindings, call.ast.fn_expr);
            for (call.ast.params) |p| try visitExpr(ctx, bindings, p);
            if (try clearTarget(ctx.arena, tree, call.ast.fn_expr)) |target| {
                const tok = tree.nodeMainToken(node);
                for (bindings.items) |*b| {
                    if (std.mem.eql(u8, b.source, target)) {
                        b.invalidated = true;
                        b.clear_token = tok;
                    }
                }
            }
        },
        .builtin_call_two, .builtin_call_two_comma, .builtin_call, .builtin_call_comma => {
            var buf: [2]Node.Index = undefined;
            const params = tree.builtinCallParams(&buf, node) orelse return;
            for (params) |p| try visitExpr(ctx, bindings, p);
        },
        .@"if", .if_simple => {
            const fi = tree.fullIf(node) orelse return;
            try visitExpr(ctx, bindings, fi.ast.cond_expr);
            var then_b = try cloneBindings(ctx.arena, bindings.items);
            if (fi.payload_token) |pt| {
                if (try taintedSource(ctx.arena, tree, bindings.items, fi.ast.cond_expr)) |src| {
                    try setBinding(ctx.arena, &then_b, tree.tokenSlice(pt), src);
                }
            }
            try visitExpr(ctx, &then_b, fi.ast.then_expr);
            if (fi.ast.else_expr.unwrap()) |el| {
                var else_b = try cloneBindings(ctx.arena, bindings.items);
                try visitExpr(ctx, &else_b, el);
            }
        },
        .@"while", .while_simple, .while_cont => {
            const fw = tree.fullWhile(node) orelse return;
            try visitExpr(ctx, bindings, fw.ast.cond_expr);
            var body_b = try cloneBindings(ctx.arena, bindings.items);
            if (fw.payload_token) |pt| {
                if (try taintedSource(ctx.arena, tree, bindings.items, fw.ast.cond_expr)) |src| {
                    try setBinding(ctx.arena, &body_b, tree.tokenSlice(pt), src);
                }
            }
            try visitExpr(ctx, &body_b, fw.ast.then_expr);
            if (fw.ast.cont_expr.unwrap()) |c| try visitExpr(ctx, &body_b, c);
            if (fw.ast.else_expr.unwrap()) |el| {
                var else_b = try cloneBindings(ctx.arena, bindings.items);
                try visitExpr(ctx, &else_b, el);
            }
        },
        .@"for", .for_simple => {
            const ff = tree.fullFor(node) orelse return;
            for (ff.ast.inputs) |inp| try visitExpr(ctx, bindings, inp);
            var body_b = try cloneBindings(ctx.arena, bindings.items);
            try visitExpr(ctx, &body_b, ff.ast.then_expr);
            if (ff.ast.else_expr.unwrap()) |el| {
                var else_b = try cloneBindings(ctx.arena, bindings.items);
                try visitExpr(ctx, &else_b, el);
            }
        },
        .@"switch", .switch_comma => {
            const sw = tree.fullSwitch(node) orelse return;
            try visitExpr(ctx, bindings, sw.ast.condition);
            for (sw.ast.cases) |case_node| {
                const sc = tree.fullSwitchCase(case_node) orelse continue;
                for (sc.ast.values) |v| try visitExpr(ctx, bindings, v);
                var case_b = try cloneBindings(ctx.arena, bindings.items);
                try visitExpr(ctx, &case_b, sc.ast.target_expr);
            }
        },
        .@"orelse", .@"catch" => {
            const lhs, const rhs = tree.nodeData(node).node_and_node;
            try visitExpr(ctx, bindings, lhs);
            var rhs_b = try cloneBindings(ctx.arena, bindings.items);
            try visitExpr(ctx, &rhs_b, rhs);
        },
        .struct_init, .struct_init_comma, .struct_init_dot, .struct_init_dot_comma, .struct_init_one, .struct_init_one_comma, .struct_init_dot_two, .struct_init_dot_two_comma => {
            var buf: [2]Node.Index = undefined;
            const si = tree.fullStructInit(&buf, node) orelse return;
            for (si.ast.fields) |f| try visitExpr(ctx, bindings, f);
        },
        .array_init, .array_init_comma, .array_init_dot, .array_init_dot_comma, .array_init_one, .array_init_one_comma, .array_init_dot_two, .array_init_dot_two_comma => {
            var buf: [2]Node.Index = undefined;
            const ai = tree.fullArrayInit(&buf, node) orelse return;
            for (ai.ast.elements) |e| try visitExpr(ctx, bindings, e);
        },
        .equal_equal,
        .bang_equal,
        .less_than,
        .greater_than,
        .less_or_equal,
        .greater_or_equal,
        .mul,
        .div,
        .mod,
        .mul_wrap,
        .mul_sat,
        .add,
        .sub,
        .array_cat,
        .add_wrap,
        .sub_wrap,
        .add_sat,
        .sub_sat,
        .shl,
        .shl_sat,
        .shr,
        .bit_and,
        .bit_xor,
        .bit_or,
        .bool_and,
        .bool_or,
        .merge_error_sets,
        .assign_mul,
        .assign_div,
        .assign_mod,
        .assign_add,
        .assign_sub,
        .assign_shl,
        .assign_shl_sat,
        .assign_shr,
        .assign_bit_and,
        .assign_bit_xor,
        .assign_bit_or,
        .assign_mul_wrap,
        .assign_add_wrap,
        .assign_sub_wrap,
        .assign_mul_sat,
        .assign_add_sat,
        .assign_sub_sat,
        => {
            const lhs, const rhs = tree.nodeData(node).node_and_node;
            try visitExpr(ctx, bindings, lhs);
            try visitExpr(ctx, bindings, rhs);
        },
        else => {
            var buf: [2]Node.Index = undefined;
            if (tree.fullContainerDecl(&buf, node)) |cd| {
                for (cd.ast.members) |m| try visitDecl(ctx, m);
            }
        },
    }
}
