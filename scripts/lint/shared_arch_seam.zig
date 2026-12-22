//! Rule `shared-arch-seam`: locks shared production code outside `src/<arch>/` and `src/arch/registry.zig`
//! free of concrete architecture `@import`s, architecture enum literals / field accesses / struct-init
//! field names, and architecture names in string literals or string-constructing expressions (including
//! multiline strings, static `const` bindings, `@as`/`@*Cast` wrappers, char-array literals, single-break
//! blocks, `if`/`switch` branches, `++` concatenations, and `@field`/`@hasField`/`@hasDecl`/`@unionInit`
//! dynamic field-name expressions).
//!
//! Scope: every `.zig` file under `src/` except:
//! - concrete architecture folders (`src/<arch>/...`),
//! - the single architecture registry (`src/arch/registry.zig`),
//! - test-only files (`*_test.zig`, `*test_support.zig`) and test roots (`src/tests.zig`, `src/tests_*.zig`),
//! - offline converter (`src/bento/...`) and offline microbenches (`src/exl3_ubench/...`, `src/ubench_*.zig`).
//! Inside checked shared files, `test` blocks and private test-only helpers (`rule.testOnly`) are skipped so
//! unit tests may reference model types while production paths remain architecture-agnostic.
//!
//! Top-level findings outside any `fn`/`test` are keyed by their innermost enclosing declaration or
//! container-field name (falling back to `"-"` only for unnamed blocks) so allowlist entries never blind
//! sibling declarations in the same file.
const std = @import("std");
const Ast = std.zig.Ast;
const Node = Ast.Node;
const rule = @import("rule.zig");

pub const name = "shared-arch-seam";
pub const reason = "shared production code outside src/<arch>/ and src/arch/registry.zig must route architecture-specific logic through src/arch/ hooks";

/// Non-architecture shared subdirectories under `src/`. Any other `src/<subdir>/...` path is a
/// concrete architecture folder.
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
    "litegpu",
    "mcp",
    "model_load",
    "scheduler",
    "spec",
    "sushibar",
    "template",
    "tensor",
    "text",
    "tool_calls",
    "tp",
    "webui",
};

/// Unambiguous case-insensitive substrings naming a concrete architecture tag or `model_type`.
const forbidden_string_substrings = [_][]const u8{
    "dsv41",
    "deepseek_v41",
    "hy4flash",
    "hy_v4_flash",
    "qwen4",
    "qwen4_exp",
    "step5_vl",
    "glm5_next",
    "mimo_v2",
};

/// Word-bounded (punctuation / underscore / camelCase segmented) case-insensitive arch tag names.
const forbidden_string_words = [_][]const u8{
    "step5",
    "glm5",
    "mimo2",
};

const max_eval_depth: u8 = 24;
const max_eval_results: usize = 16;

const DeclSpan = struct {
    name: []const u8,
    first: u32,
    last: u32,
};

const ConstBinding = struct {
    name: []const u8,
    name_tok: u32,
    init_node: Node.Index,
    scope_first: u32,
    scope_last: u32,
};

fn inList(list: []const []const u8, value: []const u8) bool {
    for (list) |item| if (std.mem.eql(u8, item, value)) return true;
    return false;
}

fn isConcreteArchPath(path: []const u8) bool {
    if (!std.mem.startsWith(u8, path, "src/")) return false;
    const rest = path["src/".len..];
    const slash = std.mem.indexOfScalar(u8, rest, '/') orelse return false;
    return !inList(&shared_subdirs, rest[0..slash]);
}

fn isArchUnitShim(path: []const u8) bool {
    if (!std.mem.startsWith(u8, path, "src/") or !std.mem.endsWith(u8, path, "_unit.zig")) return false;
    const rest = path["src/".len .. path.len - "_unit.zig".len];
    if (std.mem.indexOfScalar(u8, rest, '/') != null) return false;
    return !std.mem.eql(u8, rest, "cooler") and !std.mem.eql(u8, rest, "host") and !std.mem.eql(u8, rest, "exl3") and !std.mem.eql(u8, rest, "bento");
}

fn isExemptFile(path: []const u8) bool {
    if (!std.mem.startsWith(u8, path, "src/")) return true;
    if (isConcreteArchPath(path) or isArchUnitShim(path)) return true;
    if (std.mem.eql(u8, path, "src/arch/registry.zig") or
        std.mem.eql(u8, path, "src/arch/chat_registry.zig") or
        std.mem.eql(u8, path, "src/arch/meta.zig") or
        std.mem.eql(u8, path, "src/arch/metallib_registry.zig")) return true;
    if (rule.testFile(path)) return true;
    const base = std.fs.path.basename(path);
    if (std.mem.eql(u8, path, "src/tests.zig") or
        (std.mem.eql(u8, std.fs.path.dirname(path) orelse "", "src") and std.mem.startsWith(u8, base, "tests_")))
        return true;
    if (std.mem.startsWith(u8, path, "src/bento/") or std.mem.startsWith(u8, path, "src/exl3_ubench/") or std.mem.startsWith(u8, path, "src/litegpu/")) return true;
    if (std.mem.eql(u8, path, "src/bento_host.zig") or std.mem.eql(u8, path, "src/bento_link_host.zig") or std.mem.startsWith(u8, path, "src/bento_unit_host_") or std.mem.eql(u8, path, "src/litegpu_main.zig") or std.mem.eql(u8, path, "src/ubench_main.zig") or std.mem.eql(u8, path, "src/ubench_report.zig") or std.mem.eql(u8, path, "src/ubench_shared.zig")) return true;
    return false;
}

/// Decodes a Zig identifier token, unescaping `@"..."` quoted identifiers via `std.zig.string_literal`.
/// Returns `null` if a `@"..."` literal is malformed (callers fail closed).
fn bareIdent(arena: std.mem.Allocator, slice: []const u8) std.mem.Allocator.Error!?[]const u8 {
    if (slice.len >= 3 and std.mem.startsWith(u8, slice, "@\"") and slice[slice.len - 1] == '"') {
        return std.zig.string_literal.parseAlloc(arena, slice[1..]) catch |e| switch (e) {
            error.OutOfMemory => return error.OutOfMemory,
            error.InvalidLiteral => return null,
        };
    }
    return slice;
}

fn containsAsciiIgnoreCase(haystack: []const u8, needle: []const u8) bool {
    if (needle.len == 0 or needle.len > haystack.len) return false;
    var i: usize = 0;
    while (i + needle.len <= haystack.len) : (i += 1) {
        if (std.ascii.eqlIgnoreCase(haystack[i .. i + needle.len], needle)) return true;
    }
    return false;
}

fn matchArchTerm(text: []const u8) ?[]const u8 {
    for (forbidden_string_substrings) |term| {
        if (containsAsciiIgnoreCase(text, term)) return term;
    }
    var i: usize = 0;
    while (i < text.len) {
        while (i < text.len and !std.ascii.isAlphanumeric(text[i])) : (i += 1) {}
        if (i >= text.len) break;
        const start = i;
        i += 1;
        while (i < text.len and std.ascii.isAlphanumeric(text[i])) {
            const prev = text[i - 1];
            const cur = text[i];
            if ((std.ascii.isLower(prev) or std.ascii.isDigit(prev)) and std.ascii.isUpper(cur)) break;
            i += 1;
        }
        const word = text[start..i];
        for (forbidden_string_words) |term| {
            if (std.ascii.eqlIgnoreCase(word, term)) return term;
        }
    }
    return null;
}

fn isTestToken(owners: []const rule.Owner, test_only: []const bool, token: u32) bool {
    if (rule.inTest(owners, token)) return true;
    var inner: ?usize = null;
    for (owners, 0..) |o, i| {
        if (token >= o.first and token <= o.last and (inner == null or o.last - o.first < owners[inner.?].last - owners[inner.?].first)) {
            inner = i;
        }
    }
    return if (inner) |idx| test_only[idx] else false;
}

fn collectDeclSpans(arena: std.mem.Allocator, tree: *const Ast) !std.ArrayList(DeclSpan) {
    var list: std.ArrayList(DeclSpan) = .empty;
    for (0..tree.nodes.len) |ni| {
        const node: Node.Index = @fromBackingInt(@intCast(ni));
        if (tree.fullVarDecl(node)) |decl| {
            const name_tok = decl.ast.mut_token + 1;
            if (tree.tokenTag(name_tok) != .identifier) continue;
            const raw = tree.tokenSlice(name_tok);
            const decl_name = (try bareIdent(arena, raw)) orelse raw;
            try list.append(arena, .{
                .name = decl_name,
                .first = tree.firstToken(node),
                .last = tree.lastToken(node),
            });
            continue;
        }
        if (tree.fullContainerField(node)) |cf| {
            if (cf.ast.tuple_like) continue;
            const name_tok = cf.ast.main_token;
            if (tree.tokenTag(name_tok) != .identifier) continue;
            const raw = tree.tokenSlice(name_tok);
            const field_name = (try bareIdent(arena, raw)) orelse raw;
            try list.append(arena, .{
                .name = field_name,
                .first = tree.firstToken(node),
                .last = tree.lastToken(node),
            });
        }
    }
    return list;
}

/// Resolves the allowlist key for `token`: innermost `fn`/`test` owner if inside one, else the
/// innermost enclosing `var_decl` or container field name, falling back to `"-"` for unnamed blocks.
fn ownerKey(owners: []const rule.Owner, decl_spans: []const DeclSpan, token: u32) []const u8 {
    if (rule.ownerOf(owners, token)) |o| return o.key;
    var best: ?DeclSpan = null;
    for (decl_spans) |d| {
        if (token >= d.first and token <= d.last and (best == null or d.last - d.first < best.?.last - best.?.first)) {
            best = d;
        }
    }
    return if (best) |d| d.name else "-";
}

fn collectConstBindings(arena: std.mem.Allocator, tree: *const Ast) !std.ArrayList(ConstBinding) {
    // Collect block and container spans so local `const` declarations resolve inside their enclosing scope.
    const Scope = struct { first: u32, last: u32 };
    var scopes: std.ArrayList(Scope) = .empty;
    for (0..tree.nodes.len) |ni| {
        const node: Node.Index = @fromBackingInt(@intCast(ni));
        switch (tree.nodeTag(node)) {
            .block,
            .block_semicolon,
            .block_two,
            .block_two_semicolon,
            .container_decl,
            .container_decl_trailing,
            .container_decl_two,
            .container_decl_two_trailing,
            .container_decl_arg,
            .container_decl_arg_trailing,
            .tagged_union,
            .tagged_union_trailing,
            .tagged_union_two,
            .tagged_union_two_trailing,
            .tagged_union_enum_tag,
            .tagged_union_enum_tag_trailing,
            => {
                try scopes.append(arena, .{ .first = tree.firstToken(node), .last = tree.lastToken(node) });
            },
            else => {},
        }
    }

    var list: std.ArrayList(ConstBinding) = .empty;
    const max_tok: u32 = if (tree.tokens.len > 0) @intCast(tree.tokens.len - 1) else 0;
    for (0..tree.nodes.len) |ni| {
        const node: Node.Index = @fromBackingInt(@intCast(ni));
        const decl = tree.fullVarDecl(node) orelse continue;
        if (tree.tokenTag(decl.ast.mut_token) != .keyword_const) continue;
        const init_node = decl.ast.init_node.unwrap() orelse continue;
        const name_tok = decl.ast.mut_token + 1;
        if (tree.tokenTag(name_tok) != .identifier) continue;
        const bind_name = (try bareIdent(arena, tree.tokenSlice(name_tok))) orelse continue;

        var scope_first: u32 = 0;
        var scope_last: u32 = max_tok;
        for (scopes.items) |sc| {
            if (name_tok >= sc.first and name_tok <= sc.last and (sc.last - sc.first < scope_last - scope_first)) {
                scope_first = sc.first;
                scope_last = sc.last;
            }
        }
        try list.append(arena, .{
            .name = bind_name,
            .name_tok = name_tok,
            .init_node = init_node,
            .scope_first = scope_first,
            .scope_last = scope_last,
        });
    }
    return list;
}

fn lookupConstBinding(bindings: []const ConstBinding, ident: []const u8, use_tok: u32) ?ConstBinding {
    var best: ?ConstBinding = null;
    for (bindings) |b| {
        if (!std.mem.eql(u8, b.name, ident)) continue;
        if (use_tok < b.scope_first or use_tok > b.scope_last) continue;
        if (use_tok == b.name_tok) continue;
        if (best == null or (b.scope_last - b.scope_first < best.?.scope_last - best.?.scope_first)) {
            best = b;
        }
    }
    return best;
}

fn appendUniqueString(arena: std.mem.Allocator, out: *std.ArrayList([]const u8), s: []const u8) !void {
    if (out.items.len >= max_eval_results) return;
    for (out.items) |existing| if (std.mem.eql(u8, existing, s)) return;
    try out.append(arena, s);
}

fn parseStaticByte(tree: *const Ast, start: Node.Index) ?u8 {
    var n = start;
    var d: u8 = 0;
    while (d < 8) : (d += 1) {
        switch (tree.nodeTag(n)) {
            .grouped_expression => n = tree.nodeData(n).node_and_token[0],
            .@"comptime" => n = tree.nodeData(n).node,
            .char_literal => {
                const raw = tree.tokenSlice(tree.nodeMainToken(n));
                const cp = switch (std.zig.parseCharLiteral(raw)) {
                    .success => |v| v,
                    .failure => return null,
                };
                if (cp > 0x7f) return null;
                return @intCast(cp);
            },
            .number_literal => {
                const raw = tree.tokenSlice(tree.nodeMainToken(n));
                return std.fmt.parseInt(u8, raw, 0) catch null;
            },
            else => return null,
        }
    }
    return null;
}

fn unwrapSimple(tree: *const Ast, start: Node.Index) Node.Index {
    var n = start;
    var d: u8 = 0;
    while (d < 16) : (d += 1) {
        switch (tree.nodeTag(n)) {
            .grouped_expression => n = tree.nodeData(n).node_and_token[0],
            .@"comptime", .address_of => n = tree.nodeData(n).node,
            else => return n,
        }
    }
    return n;
}

fn evalStaticStrings(
    arena: std.mem.Allocator,
    tree: *const Ast,
    bindings: []const ConstBinding,
    start: Node.Index,
    depth: u8,
) std.mem.Allocator.Error![]const []const u8 {
    if (depth >= max_eval_depth) return &.{};
    var out: std.ArrayList([]const u8) = .empty;
    switch (tree.nodeTag(start)) {
        .grouped_expression => return evalStaticStrings(arena, tree, bindings, tree.nodeData(start).node_and_token[0], depth + 1),
        .@"comptime", .address_of => return evalStaticStrings(arena, tree, bindings, tree.nodeData(start).node, depth + 1),
        .string_literal => {
            const raw = tree.tokenSlice(tree.nodeMainToken(start));
            const parsed = std.zig.string_literal.parseAlloc(arena, raw) catch |e| switch (e) {
                error.OutOfMemory => return error.OutOfMemory,
                error.InvalidLiteral => return &.{},
            };
            try out.append(arena, parsed);
            return out.items;
        },
        .multiline_string_literal => {
            const pair = tree.nodeData(start).token_and_token;
            var buf: std.ArrayList(u8) = .empty;
            var tok = pair[0];
            while (tok <= pair[1]) : (tok += 1) {
                if (tree.tokenTag(tok) != .multiline_string_literal_line) return &.{};
                const line = tree.tokenSlice(tok);
                if (line.len < 2) return &.{};
                if (tok > pair[0]) try buf.append(arena, '\n');
                try buf.appendSlice(arena, std.mem.trimEnd(u8, line[2..], "\r\n"));
            }
            try out.append(arena, buf.items);
            return out.items;
        },
        .array_cat => {
            const pair = tree.nodeData(start).node_and_node;
            const lhs = try evalStaticStrings(arena, tree, bindings, pair[0], depth + 1);
            const rhs = try evalStaticStrings(arena, tree, bindings, pair[1], depth + 1);
            if (lhs.len == 0 or rhs.len == 0) return &.{};
            for (lhs) |l| {
                for (rhs) |r| {
                    const joined = try std.mem.concat(arena, u8, &.{ l, r });
                    try appendUniqueString(arena, &out, joined);
                    if (out.items.len >= max_eval_results) return out.items;
                }
            }
            return out.items;
        },
        .identifier => {
            const tok = tree.nodeMainToken(start);
            const ident = (try bareIdent(arena, tree.tokenSlice(tok))) orelse return &.{};
            const binding = lookupConstBinding(bindings, ident, tok) orelse return &.{};
            return evalStaticStrings(arena, tree, bindings, binding.init_node, depth + 1);
        },
        .builtin_call, .builtin_call_comma, .builtin_call_two, .builtin_call_two_comma => {
            const bname = tree.tokenSlice(tree.nodeMainToken(start));
            var buf: [2]Node.Index = undefined;
            const params = tree.builtinCallParams(&buf, start) orelse return &.{};
            if (std.mem.eql(u8, bname, "@as") and params.len == 2) {
                return evalStaticStrings(arena, tree, bindings, params[1], depth + 1);
            }
            if ((std.mem.eql(u8, bname, "@constCast") or std.mem.eql(u8, bname, "@ptrCast") or std.mem.eql(u8, bname, "@alignCast")) and params.len == 1) {
                return evalStaticStrings(arena, tree, bindings, params[0], depth + 1);
            }
            return &.{};
        },
        .array_init,
        .array_init_comma,
        .array_init_one,
        .array_init_one_comma,
        .array_init_dot,
        .array_init_dot_comma,
        .array_init_dot_two,
        .array_init_dot_two_comma,
        => {
            var buf: [2]Node.Index = undefined;
            const ai = tree.fullArrayInit(&buf, start) orelse return &.{};
            if (ai.ast.elements.len == 0 or ai.ast.elements.len > 256) return &.{};
            var bytes = try arena.alloc(u8, ai.ast.elements.len);
            for (ai.ast.elements, 0..) |elem, idx| {
                bytes[idx] = parseStaticByte(tree, elem) orelse return &.{};
            }
            try out.append(arena, bytes);
            return out.items;
        },
        .@"if", .if_simple => {
            const fi = tree.fullIf(start) orelse return &.{};
            const cond = unwrapSimple(tree, fi.ast.cond_expr);
            if (tree.nodeTag(cond) == .identifier) {
                const cname = tree.tokenSlice(tree.nodeMainToken(cond));
                if (std.mem.eql(u8, cname, "true")) {
                    return evalStaticStrings(arena, tree, bindings, fi.ast.then_expr, depth + 1);
                }
                if (std.mem.eql(u8, cname, "false")) {
                    if (fi.ast.else_expr.unwrap()) |else_node| {
                        return evalStaticStrings(arena, tree, bindings, else_node, depth + 1);
                    }
                    return &.{};
                }
            }
            for (try evalStaticStrings(arena, tree, bindings, fi.ast.then_expr, depth + 1)) |s| {
                try appendUniqueString(arena, &out, s);
            }
            if (fi.ast.else_expr.unwrap()) |else_node| {
                for (try evalStaticStrings(arena, tree, bindings, else_node, depth + 1)) |s| {
                    try appendUniqueString(arena, &out, s);
                }
            }
            return out.items;
        },
        .@"switch", .switch_comma => {
            const sw = tree.switchFull(start);
            for (sw.ast.cases) |case_node| {
                const fc = tree.fullSwitchCase(case_node) orelse continue;
                for (try evalStaticStrings(arena, tree, bindings, fc.ast.target_expr, depth + 1)) |s| {
                    try appendUniqueString(arena, &out, s);
                }
            }
            return out.items;
        },
        .block, .block_semicolon, .block_two, .block_two_semicolon => {
            const lbrace = tree.nodeMainToken(start);
            const first = tree.firstToken(start);
            const last = tree.lastToken(start);
            // Determine optional block label (token before `:` before `{`).
            const label: ?[]const u8 = if (lbrace >= 2 and tree.tokenTag(lbrace - 1) == .colon and tree.tokenTag(lbrace - 2) == .identifier)
                tree.tokenSlice(lbrace - 2)
            else
                null;
            for (0..tree.nodes.len) |ni| {
                const n: Node.Index = @fromBackingInt(@intCast(ni));
                if (tree.nodeTag(n) != .@"break") continue;
                const btok = tree.nodeMainToken(n);
                if (btok < first or btok > last) continue;
                const bdata = tree.nodeData(n).opt_token_and_opt_node;
                const val_node = bdata[1].unwrap() orelse continue;
                if (bdata[0].unwrap()) |lbl_tok| {
                    const want = label orelse continue;
                    if (!std.mem.eql(u8, tree.tokenSlice(lbl_tok), want)) continue;
                } else if (label != null) continue;
                for (try evalStaticStrings(arena, tree, bindings, val_node, depth + 1)) |s| {
                    try appendUniqueString(arena, &out, s);
                }
            }
            return out.items;
        },
        else => return &.{},
    }
}

fn markStringSubtree(tree: *const Ast, node: Node.Index, skip: []bool, depth: u8) void {
    if (depth >= max_eval_depth) return;
    const idx: usize = @backingInt(node);
    if (idx >= skip.len) return;
    skip[idx] = true;
    switch (tree.nodeTag(node)) {
        .grouped_expression => markStringSubtree(tree, tree.nodeData(node).node_and_token[0], skip, depth + 1),
        .@"comptime", .address_of => markStringSubtree(tree, tree.nodeData(node).node, skip, depth + 1),
        .array_cat => {
            const pair = tree.nodeData(node).node_and_node;
            markStringSubtree(tree, pair[0], skip, depth + 1);
            markStringSubtree(tree, pair[1], skip, depth + 1);
        },
        .builtin_call, .builtin_call_comma, .builtin_call_two, .builtin_call_two_comma => {
            const bname = tree.tokenSlice(tree.nodeMainToken(node));
            var buf: [2]Node.Index = undefined;
            const params = tree.builtinCallParams(&buf, node) orelse return;
            if (std.mem.eql(u8, bname, "@as") and params.len == 2) {
                markStringSubtree(tree, params[1], skip, depth + 1);
            } else if ((std.mem.eql(u8, bname, "@constCast") or std.mem.eql(u8, bname, "@ptrCast") or std.mem.eql(u8, bname, "@alignCast")) and params.len == 1) {
                markStringSubtree(tree, params[0], skip, depth + 1);
            }
        },
        .@"if", .if_simple => {
            const fi = tree.fullIf(node) orelse return;
            markStringSubtree(tree, fi.ast.then_expr, skip, depth + 1);
            if (fi.ast.else_expr.unwrap()) |e| markStringSubtree(tree, e, skip, depth + 1);
        },
        else => {},
    }
}

/// True when `node` is a string-constructing expression (concatenation, block, branch, array init,
/// or builtin call other than `@tagName`) whose field-name argument to `@field`/`@hasField`/
/// `@hasDecl`/`@unionInit` must fail closed if it cannot be statically resolved.
fn isStringConstructingExpr(tree: *const Ast, bindings: []const ConstBinding, start: Node.Index, depth: u8) bool {
    if (depth >= 8) return true;
    const n = unwrapSimple(tree, start);
    return switch (tree.nodeTag(n)) {
        .array_cat,
        .block,
        .block_semicolon,
        .block_two,
        .block_two_semicolon,
        .@"if",
        .if_simple,
        .@"switch",
        .switch_comma,
        .array_init,
        .array_init_comma,
        .array_init_one,
        .array_init_one_comma,
        .array_init_dot,
        .array_init_dot_comma,
        .array_init_dot_two,
        .array_init_dot_two_comma,
        .call,
        .call_comma,
        .call_one,
        .call_one_comma,
        => true,
        .builtin_call, .builtin_call_comma, .builtin_call_two, .builtin_call_two_comma => {
            const bname = tree.tokenSlice(tree.nodeMainToken(n));
            return !std.mem.eql(u8, bname, "@tagName");
        },
        .identifier => {
            const tok = tree.nodeMainToken(n);
            const raw = tree.tokenSlice(tok);
            const ident = if (raw.len >= 3 and std.mem.startsWith(u8, raw, "@\"") and raw[raw.len - 1] == '"')
                raw[2 .. raw.len - 1]
            else
                raw;
            const binding = lookupConstBinding(bindings, ident, tok) orelse return false;
            return isStringConstructingExpr(tree, bindings, binding.init_node, depth + 1);
        },
        else => false,
    };
}

fn isReflectFieldBuiltin(bname: []const u8) bool {
    return std.mem.eql(u8, bname, "@field") or
        std.mem.eql(u8, bname, "@hasField") or
        std.mem.eql(u8, bname, "@hasDecl") or
        std.mem.eql(u8, bname, "@unionInit");
}

pub fn check(arena: std.mem.Allocator, tree: *const Ast, report: rule.Report) !void {
    if (isExemptFile(report.file)) return;

    const owners = try rule.owners(arena, tree);
    const test_only = try rule.testOnly(arena, tree, owners.items);
    const decl_spans = try collectDeclSpans(arena, tree);
    const bindings = try collectConstBindings(arena, tree);
    const imports = try rule.collectImports(arena, tree);
    const dir = std.fs.path.dirname(report.file) orelse return;
    const in_arch_seam = std.mem.startsWith(u8, report.file, "src/arch/");

    // 1. Guard all non-test @import(...) calls (fail-closed on non-literals and arch named modules).
    for (imports.items) |imp| {
        if (isTestToken(owners.items, test_only, imp.token)) continue;
        const key = ownerKey(owners.items, decl_spans.items, imp.token);
        const target = imp.target orelse {
            try report.add(tree, imp.token, key, "forbidden non-literal @import(...): shared production code must use static literal imports", .{});
            continue;
        };
        if (!std.mem.endsWith(u8, target, ".zig")) {
            if (matchArchTerm(target)) |term| {
                try report.add(tree, imp.token, key, "forbidden concrete architecture module @import(\"{s}\") (matches '{s}'): route architecture code through src/arch/", .{ target, term });
            }
            continue;
        }
        const resolved = try std.fs.path.resolvePosix(arena, &.{ dir, target });
        if (isConcreteArchPath(resolved)) {
            try report.add(tree, imp.token, key, "forbidden concrete architecture @import(\"{s}\"): route architecture code through src/arch/ ({s})", .{ target, resolved });
        }
    }

    // 2. Guard non-test enum literals, field accesses, and struct/union field initializers
    //    (decoding @"..." escapes and matching arch-prefixed/suffixed identifiers via matchArchTerm).
    for (0..tree.nodes.len) |ni| {
        const node: Node.Index = @fromBackingInt(@intCast(ni));
        switch (tree.nodeTag(node)) {
            .enum_literal => {
                const tok = tree.nodeMainToken(node);
                if (isTestToken(owners.items, test_only, tok)) continue;
                const key = ownerKey(owners.items, decl_spans.items, tok);
                const ident = (try bareIdent(arena, tree.tokenSlice(tok))) orelse {
                    try report.add(tree, tok, key, "forbidden invalid escaped enum literal: route arch-specific dispatch through src/arch/", .{});
                    continue;
                };
                if (matchArchTerm(ident)) |term| {
                    try report.add(tree, tok, key, "forbidden architecture enum literal '.{s}' (matches '{s}'): route arch-specific dispatch through src/arch/", .{ ident, term });
                }
            },
            .field_access => {
                const tok = tree.nodeData(node).node_and_token[1];
                if (isTestToken(owners.items, test_only, tok)) continue;
                const key = ownerKey(owners.items, decl_spans.items, tok);
                const ident = (try bareIdent(arena, tree.tokenSlice(tok))) orelse {
                    try report.add(tree, tok, key, "forbidden invalid escaped field access: route arch-specific state through src/arch/", .{});
                    continue;
                };
                if (matchArchTerm(ident)) |term| {
                    try report.add(tree, tok, key, "forbidden architecture field access '.{s}' (matches '{s}'): route arch-specific state through src/arch/", .{ ident, term });
                }
            },
            .error_value => {
                const err_tok = tree.nodeMainToken(node);
                const tok = err_tok + 2;
                if (tok >= tree.tokens.len or tree.tokenTag(err_tok + 1) != .period or tree.tokenTag(tok) != .identifier) continue;
                if (isTestToken(owners.items, test_only, tok)) continue;
                const key = ownerKey(owners.items, decl_spans.items, tok);
                const ident = (try bareIdent(arena, tree.tokenSlice(tok))) orelse {
                    try report.add(tree, tok, key, "forbidden invalid escaped error value: route arch-specific errors through src/arch/", .{});
                    continue;
                };
                if (matchArchTerm(ident)) |term| {
                    try report.add(tree, tok, key, "forbidden architecture error value 'error.{s}' (matches '{s}'): route arch-specific errors through src/arch/", .{ ident, term });
                }
            },
            .container_field_init, .container_field_align, .container_field => {
                const cf = tree.fullContainerField(node) orelse continue;
                if (cf.ast.tuple_like) continue;
                const tok = cf.ast.main_token;
                if (tree.tokenTag(tok) != .identifier or isTestToken(owners.items, test_only, tok)) continue;
                const key = ownerKey(owners.items, decl_spans.items, tok);
                const ident = (try bareIdent(arena, tree.tokenSlice(tok))) orelse {
                    try report.add(tree, tok, key, "forbidden invalid escaped field declaration: route arch-specific fields through src/arch/", .{});
                    continue;
                };
                if (matchArchTerm(ident)) |term| {
                    try report.add(tree, tok, key, "forbidden architecture field declaration '{s}' (matches '{s}'): route arch-specific fields through src/arch/", .{ ident, term });
                }
            },
            .struct_init,
            .struct_init_comma,
            .struct_init_one,
            .struct_init_one_comma,
            .struct_init_dot,
            .struct_init_dot_comma,
            .struct_init_dot_two,
            .struct_init_dot_two_comma,
            => {
                var buf: [2]Node.Index = undefined;
                const si = tree.fullStructInit(&buf, node) orelse continue;
                for (si.ast.fields) |field_init| {
                    const first = tree.firstToken(field_init);
                    if (first < 3 or tree.tokenTag(first - 1) != .equal or tree.tokenTag(first - 2) != .identifier or tree.tokenTag(first - 3) != .period) continue;
                    const name_tok = first - 2;
                    if (isTestToken(owners.items, test_only, name_tok)) continue;
                    const key = ownerKey(owners.items, decl_spans.items, name_tok);
                    const ident = (try bareIdent(arena, tree.tokenSlice(name_tok))) orelse {
                        try report.add(tree, name_tok, key, "forbidden invalid escaped field initializer: route arch-specific state through src/arch/", .{});
                        continue;
                    };
                    if (matchArchTerm(ident)) |term| {
                        try report.add(tree, name_tok, key, "forbidden architecture field initializer '.{s}' (matches '{s}'): route arch-specific state through src/arch/", .{ ident, term });
                    }
                }
            },
            else => {},
        }
    }

    // 3. Guard @field/@hasField/@hasDecl/@unionInit field-name expressions outside src/arch/
    //    (resolving const bindings, wrappers, blocks, char arrays, branches, and failing closed on
    //    unresolvable dynamic string-constructing expressions).
    const skip = try arena.alloc(bool, tree.nodes.len);
    @memset(skip, false);
    for (0..tree.nodes.len) |ni| {
        const node: Node.Index = @fromBackingInt(@intCast(ni));
        switch (tree.nodeTag(node)) {
            .builtin_call, .builtin_call_comma, .builtin_call_two, .builtin_call_two_comma => {
                const tok = tree.nodeMainToken(node);
                const bname = tree.tokenSlice(tok);
                var buf: [2]Node.Index = undefined;
                const params = tree.builtinCallParams(&buf, node) orelse continue;
                if (std.mem.eql(u8, bname, "@import")) {
                    for (params) |p| markStringSubtree(tree, p, skip, 0);
                    continue;
                }
                if (!in_arch_seam and isReflectFieldBuiltin(bname) and params.len >= 2) {
                    if (isTestToken(owners.items, test_only, tok)) continue;
                    const field_arg = params[1];
                    const resolved = try evalStaticStrings(arena, tree, bindings.items, field_arg, 0);
                    const key = ownerKey(owners.items, decl_spans.items, tok);
                    if (resolved.len > 0) {
                        markStringSubtree(tree, field_arg, skip, 0);
                        for (resolved) |text| {
                            if (matchArchTerm(text)) |term| {
                                try report.add(tree, tree.firstToken(field_arg), key, "forbidden architecture name '{s}' in {s} field argument: route arch-specific logic through src/arch/", .{ term, bname });
                                break;
                            }
                        }
                    } else if (isStringConstructingExpr(tree, bindings.items, field_arg, 0)) {
                        try report.add(tree, tree.firstToken(field_arg), key, "forbidden unresolvable dynamic field-name expression in {s}(...): use a static literal or route through src/arch/", .{bname});
                    }
                }
            },
            else => {},
        }
    }

    // 4. Guard non-test string literals, multiline strings, char-array literals, and static `++`
    //    concatenations (including const-indirected, wrapped, and branched concatenations).
    const cat_child = try arena.alloc(bool, tree.nodes.len);
    @memset(cat_child, false);
    for (0..tree.nodes.len) |ni| {
        const node: Node.Index = @fromBackingInt(@intCast(ni));
        if (skip[ni] or tree.nodeTag(node) != .array_cat) continue;
        if ((try evalStaticStrings(arena, tree, bindings.items, node, 0)).len == 0) continue;
        const pair = tree.nodeData(node).node_and_node;
        markStringSubtree(tree, pair[0], cat_child, 0);
        markStringSubtree(tree, pair[1], cat_child, 0);
    }

    for (0..tree.nodes.len) |ni| {
        const node: Node.Index = @fromBackingInt(@intCast(ni));
        if (skip[ni] or cat_child[ni]) continue;
        switch (tree.nodeTag(node)) {
            .array_cat,
            .string_literal,
            .multiline_string_literal,
            .array_init,
            .array_init_comma,
            .array_init_one,
            .array_init_one_comma,
            .array_init_dot,
            .array_init_dot_comma,
            .array_init_dot_two,
            .array_init_dot_two_comma,
            => {
                const tok = tree.firstToken(node);
                if (isTestToken(owners.items, test_only, tok)) continue;
                const resolved = try evalStaticStrings(arena, tree, bindings.items, node, 0);
                for (resolved) |text| {
                    if (matchArchTerm(text)) |term| {
                        const key = ownerKey(owners.items, decl_spans.items, tok);
                        try report.add(tree, tok, key, "forbidden architecture name '{s}' in string literal: route arch-specific logic through src/arch/", .{term});
                        break;
                    }
                }
            },
            else => {},
        }
    }
}
