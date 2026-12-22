//! Rule `model-layer-import`: enforces two invariants on the `model` config/parse/weights cluster:
//!
//! 1. Strict acyclic DAG across the model family (full AST walk via `rule.collectImports`,
//!    failing closed on non-literal `@import(...)`):
//!      - `src/model.zig` (core config & metadata): never `@import`s `model_parse.zig`,
//!        `model_weights.zig`, `weights_where.zig`, `model_load.zig`, `model_load/*`,
//!        `server.zig`, `scheduler.zig`, or concrete architecture folders (`src/<arch>/...`).
//!      - `src/model_parse.zig` (host-tier config parser): never `@import`s `mlx.zig`,
//!        `tensor/core.zig`, `model_weights.zig`, `weights_where.zig`, `model_load.zig`,
//!        `model_load/*`, `server.zig`, `scheduler.zig`, or concrete architecture folders.
//!      - `src/model_weights.zig` (weight loader): never `@import`s `model_parse.zig`,
//!        `weights_where.zig`, `model_load.zig`, `model_load/*`, `server.zig`, `scheduler.zig`,
//!        or concrete architecture folders.
//!      - `src/weights_where.zig` (keep-predicate shard loader): never `@import`s
//!        `model_parse.zig`, `model_load.zig`, `model_load/*`, `server.zig`, `scheduler.zig`,
//!        or concrete architecture folders.
//!
//! 2. Zero re-export / forwarder shims in `src/model.zig`: top-level `pub const` module/symbol
//!    re-exports (other than `arch/registry.zig`) and single-call `pub fn` forwarder wrappers
//!    delegating directly to an imported `.zig` module are forbidden so facade shims do not creep
//!    back into `src/model.zig`.
const std = @import("std");
const Ast = std.zig.Ast;
const Node = Ast.Node;
const rule = @import("rule.zig");

pub const name = "model-layer-import";
pub const reason = "model/{model_parse,model_weights,weights_where} form an acyclic DAG, model_parse stays MLX-free, and src/model.zig carries zero re-export/forwarder shims";

const Role = enum {
    model,
    model_parse,
    model_weights,
    weights_where,
};

fn roleOf(path: []const u8) ?Role {
    if (std.mem.eql(u8, path, "src/model.zig")) return .model;
    if (std.mem.eql(u8, path, "src/model_parse.zig")) return .model_parse;
    if (std.mem.eql(u8, path, "src/model_weights.zig")) return .model_weights;
    if (std.mem.eql(u8, path, "src/weights_where.zig")) return .weights_where;
    return null;
}

const forbidden_upward = [_][]const u8{
    "src/model_load.zig",
    "src/server.zig",
    "src/scheduler.zig",
};

const forbidden_prefixes = [_][]const u8{
    "src/model_load/",
};

const shared_subdirs = [_][]const u8{
    "billing",
    "kv_offload",
    "prefix",
    "arch",
    "assets",
    "bento",
    "exl3",
    "exl3_ubench",
    "expert_stream",
    "fixtures",
    "kernels",
    "model_load",
    "spec",
    "scheduler",
    "sushibar",
    "template",
    "tensor",
    "text",
    "tool_calls",
    "tp",
    "webui",
};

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

fn resolvedZigImport(arena: std.mem.Allocator, tree: *const Ast, dir: []const u8, node: Node.Index) !?[]const u8 {
    const imp = (try rule.importCall(arena, tree, unwrapGroup(tree, node))) orelse return null;
    const target = imp.target orelse return null;
    if (!std.mem.endsWith(u8, target, ".zig")) return null;
    return try std.fs.path.resolvePosix(arena, &.{ dir, target });
}

fn importedModuleExpr(
    arena: std.mem.Allocator,
    tree: *const Ast,
    dir: []const u8,
    mod_aliases: *const std.StringHashMapUnmanaged([]const u8),
    node: Node.Index,
) !?[]const u8 {
    const n = unwrapGroup(tree, node);
    if (tree.nodeTag(n) == .identifier) {
        return mod_aliases.get(bareName(tree.tokenSlice(tree.nodeMainToken(n))));
    }
    if (try resolvedZigImport(arena, tree, dir, n)) |resolved| {
        return resolved;
    }
    return null;
}

fn checkModelNoShims(arena: std.mem.Allocator, tree: *const Ast, report: rule.Report) !void {
    const dir = std.fs.path.dirname(report.file) orelse return;
    var mod_aliases: std.StringHashMapUnmanaged([]const u8) = .empty;

    for (tree.rootDecls()) |decl_node| {
        const decl = tree.fullVarDecl(decl_node) orelse continue;
        if (tree.tokenTag(decl.ast.mut_token) != .keyword_const) continue;
        const init_node = decl.ast.init_node.unwrap() orelse continue;
        const resolved = (try resolvedZigImport(arena, tree, dir, init_node)) orelse continue;
        const alias_name = bareName(tree.tokenSlice(decl.ast.mut_token + 1));
        try mod_aliases.put(arena, alias_name, resolved);
    }

    for (tree.rootDecls()) |decl_node| {
        if (tree.fullVarDecl(decl_node)) |decl| {
            if (decl.visib_token == null or tree.tokenTag(decl.ast.mut_token) != .keyword_const) continue;
            const init_node = unwrapGroup(tree, decl.ast.init_node.unwrap() orelse continue);
            const decl_tok = decl.ast.mut_token + 1;
            const decl_name = bareName(tree.tokenSlice(decl_tok));

            if (try importedModuleExpr(arena, tree, dir, &mod_aliases, init_node)) |target_mod| {
                try report.add(tree, decl_tok, decl_name, "forbidden re-export shim '{s}': import {s} directly instead of re-exporting from src/model.zig", .{ decl_name, target_mod });
                continue;
            }
            if (tree.nodeTag(init_node) == .field_access) {
                const lhs = tree.nodeData(init_node).node_and_token[0];
                if (try importedModuleExpr(arena, tree, dir, &mod_aliases, lhs)) |target_mod| {
                    if (std.mem.eql(u8, target_mod, "src/arch/registry.zig") or std.mem.eql(u8, target_mod, "src/arch/meta.zig")) continue;
                    try report.add(tree, decl_tok, decl_name, "forbidden re-export shim '{s}': import symbol directly from {s} instead of re-exporting from src/model.zig", .{ decl_name, target_mod });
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
        if (try importedModuleExpr(arena, tree, dir, &mod_aliases, lhs)) |target_mod| {
            try report.add(tree, fn_tok, fn_name, "forbidden forwarder shim '{s}': callers must call {s} directly instead of forwarding through src/model.zig", .{ fn_name, target_mod });
        }
    }
}

fn violationFor(role: Role, resolved: []const u8) ?[]const u8 {
    if (inList(&forbidden_upward, resolved) or hasForbiddenPrefix(resolved)) {
        return "model family modules cannot import upward runtime modules (model_load, server, scheduler)";
    }
    if (isConcreteArchPath(resolved)) {
        return "model family modules cannot import concrete architecture folders";
    }
    return switch (role) {
        .model => if (std.mem.eql(u8, resolved, "src/model_parse.zig") or
            std.mem.eql(u8, resolved, "src/model_weights.zig") or
            std.mem.eql(u8, resolved, "src/weights_where.zig"))
            "src/model.zig cannot import extracted model_parse/model_weights/weights_where modules"
        else
            null,
        .model_parse => if (std.mem.eql(u8, resolved, "src/model_weights.zig") or
            std.mem.eql(u8, resolved, "src/weights_where.zig"))
            "src/model_parse.zig cannot import model_weights.zig or weights_where.zig"
        else if (std.mem.eql(u8, resolved, "src/mlx.zig") or std.mem.eql(u8, resolved, "src/tensor/core.zig"))
            "host-tier src/model_parse.zig must stay MLX/Cooler-free"
        else
            null,
        .model_weights => if (std.mem.eql(u8, resolved, "src/model_parse.zig") or
            std.mem.eql(u8, resolved, "src/weights_where.zig"))
            "src/model_weights.zig cannot import model_parse.zig or weights_where.zig"
        else
            null,
        .weights_where => if (std.mem.eql(u8, resolved, "src/model_parse.zig"))
            "src/weights_where.zig cannot import model_parse.zig"
        else
            null,
    };
}

pub fn check(arena: std.mem.Allocator, tree: *const Ast, report: rule.Report) !void {
    const role = roleOf(report.file) orelse return;
    if (role == .model) try checkModelNoShims(arena, tree, report);

    const owners = try rule.owners(arena, tree);
    const imports = try rule.collectImports(arena, tree);
    const dir = std.fs.path.dirname(report.file) orelse return;
    for (imports.items) |imp| {
        const key = if (rule.ownerOf(owners.items, imp.token)) |o| o.key else "-";
        const target = imp.target orelse {
            try report.add(tree, imp.token, key, "forbidden non-literal @import(...): model family layering requires static literal imports", .{});
            continue;
        };
        if (!std.mem.endsWith(u8, target, ".zig")) continue;
        const resolved = try std.fs.path.resolvePosix(arena, &.{ dir, target });
        if (std.mem.eql(u8, resolved, report.file)) continue;
        if (violationFor(role, resolved)) |why| {
            try report.add(tree, imp.token, key, "forbidden layer @import(\"{s}\"): {s}", .{ target, why });
        }
    }
}
