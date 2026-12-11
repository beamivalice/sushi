//! Rule `memory-bill-arch-seam`: locks `src/memory_bill.zig` (and `src/arch/memory_bill.zig`) free of
//! concrete architecture names, `src/<arch>/*` imports, and MLX/Metal runtime imports across top-level
//! decls, function bodies, comptime blocks, and tests.
//!
//! 1. `@import(...)` guard (fail-closed on non-literal imports):
//!    - Forbids importing any concrete architecture folder (`src/<arch>/...`).
//!    - Forbids importing `src/mlx.zig`, `src/metal.zig`, or `src/metal_mlx.zig` (host-tier invariant).
//!    - In `src/memory_bill.zig`, forbids importing `src/arch/registry.zig` directly (dispatch must go
//!      through `src/arch/memory_bill.zig` or other `src/arch/` seams).
//! 2. Architecture-name guard across identifiers, string literals, multiline string literals, and
//!    statically concatenated (`++`) string expressions:
//!    - Forbids concrete architecture names and arch-specific seam terms (`deepseek`, `dsv41`, `ds41`,
//!      `dspark`, `hy_v4`, `hy4`, `dfly`, `qwen`, `glm5`, `glm`, `mimo`, `step5`, `step_5`, `stepfun`,
//!      `gdn`, `engram`, `qsa`, `ple`).
const std = @import("std");
const Ast = std.zig.Ast;
const Node = Ast.Node;
const rule = @import("rule.zig");

pub const name = "memory-bill-arch-seam";
pub const reason = "src/memory_bill.zig and src/arch/memory_bill.zig must stay architecture-agnostic and MLX-free (route arch behavior through src/arch/memory_bill.zig hooks)";

const guarded_files = [_][]const u8{
    "src/memory_bill.zig",
    "src/arch/memory_bill.zig",
};

const forbidden_runtime = [_][]const u8{
    "src/mlx.zig",
    "src/metal.zig",
    "src/metal_mlx.zig",
};

/// Non-architecture shared subdirectories under `src/`. Any other `src/<subdir>/...` path is a
/// concrete architecture folder and cannot be imported by the memory-bill seam.
const shared_subdirs = [_][]const u8{
    "billing",
    "kv_offload",
    "prefix",
    "arch",
    "assets",
    "encoder",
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

/// Unambiguous case-insensitive substrings naming a concrete architecture or its drafter.
const forbidden_substrings = [_][]const u8{
    "deepseek",
    "dsv41",
    "ds41",
    "dspark",
    "hy_v4",
    "hy4",
    "dfly",
    "qwen",
    "glm5",
    "mimo",
    "step5",
    "step_5",
    "stepfun",
};

/// Word-bounded (underscore / punctuation / camelCase segmented) case-insensitive arch/seam terms.
const forbidden_words = [_][]const u8{
    "glm",
    "gdn",
    "engram",
    "qsa",
    "ple",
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

fn containsAsciiIgnoreCase(haystack: []const u8, needle: []const u8) bool {
    if (needle.len == 0 or needle.len > haystack.len) return false;
    var i: usize = 0;
    while (i + needle.len <= haystack.len) : (i += 1) {
        if (std.ascii.eqlIgnoreCase(haystack[i .. i + needle.len], needle)) return true;
    }
    return false;
}

fn matchArchTerm(text: []const u8) ?[]const u8 {
    for (forbidden_substrings) |term| {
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
        for (forbidden_words) |term| {
            if (std.ascii.eqlIgnoreCase(word, term)) return term;
        }
    }
    return null;
}

fn bareIdent(slice: []const u8) []const u8 {
    if (slice.len >= 3 and std.mem.startsWith(u8, slice, "@\"") and slice[slice.len - 1] == '"') {
        return slice[2 .. slice.len - 1];
    }
    return slice;
}

fn evalStaticString(arena: std.mem.Allocator, tree: *const Ast, start: Node.Index, depth: u8) std.mem.Allocator.Error!?[]const u8 {
    var n = start;
    var d = depth;
    while (d < 32) : (d += 1) {
        switch (tree.nodeTag(n)) {
            .grouped_expression => n = tree.nodeData(n).node_and_token[0],
            .@"comptime" => n = tree.nodeData(n).node,
            .string_literal => {
                const raw = tree.tokenSlice(tree.nodeMainToken(n));
                return std.zig.string_literal.parseAlloc(arena, raw) catch |e| switch (e) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.InvalidLiteral => return null,
                };
            },
            .multiline_string_literal => {
                const pair = tree.nodeData(n).token_and_token;
                var out: std.ArrayList(u8) = .empty;
                var tok = pair[0];
                while (tok <= pair[1]) : (tok += 1) {
                    if (tree.tokenTag(tok) != .multiline_string_literal_line) return null;
                    const line = tree.tokenSlice(tok);
                    if (line.len < 2) return null;
                    if (tok > pair[0]) try out.append(arena, '\n');
                    try out.appendSlice(arena, std.mem.trimEnd(u8, line[2..], "\r\n"));
                }
                return out.items;
            },
            .array_cat => {
                const pair = tree.nodeData(n).node_and_node;
                const lhs = (try evalStaticString(arena, tree, pair[0], d + 1)) orelse return null;
                const rhs = (try evalStaticString(arena, tree, pair[1], d + 1)) orelse return null;
                return try std.mem.concat(arena, u8, &.{ lhs, rhs });
            },
            else => return null,
        }
    }
    return null;
}

fn markStringSubtree(tree: *const Ast, node: Node.Index, skip: []bool, depth: u8) void {
    if (depth >= 32) return;
    const idx: usize = @backingInt(node);
    if (idx >= skip.len) return;
    skip[idx] = true;
    switch (tree.nodeTag(node)) {
        .grouped_expression => markStringSubtree(tree, tree.nodeData(node).node_and_token[0], skip, depth + 1),
        .@"comptime" => markStringSubtree(tree, tree.nodeData(node).node, skip, depth + 1),
        .array_cat => {
            const pair = tree.nodeData(node).node_and_node;
            markStringSubtree(tree, pair[0], skip, depth + 1);
            markStringSubtree(tree, pair[1], skip, depth + 1);
        },
        else => {},
    }
}

pub fn check(arena: std.mem.Allocator, tree: *const Ast, report: rule.Report) !void {
    if (!inList(&guarded_files, report.file)) return;
    const is_top = std.mem.eql(u8, report.file, "src/memory_bill.zig");

    const owners = try rule.owners(arena, tree);
    const imports = try rule.collectImports(arena, tree);
    const dir = std.fs.path.dirname(report.file) orelse return;

    // 1. Guard all @import(...) calls (fail-closed on non-literals).
    for (imports.items) |imp| {
        const key = if (rule.ownerOf(owners.items, imp.token)) |o| o.key else "-";
        const target = imp.target orelse {
            try report.add(tree, imp.token, key, "forbidden non-literal @import(...): memory_bill seam requires static literal imports", .{});
            continue;
        };
        if (!std.mem.endsWith(u8, target, ".zig")) continue;
        const resolved = try std.fs.path.resolvePosix(arena, &.{ dir, target });
        if (isConcreteArchPath(resolved)) {
            try report.add(tree, imp.token, key, "forbidden @import(\"{s}\"): concrete architecture import ({s}) must go through src/arch/memory_bill.zig", .{ target, resolved });
            continue;
        }
        if (inList(&forbidden_runtime, resolved)) {
            try report.add(tree, imp.token, key, "forbidden @import(\"{s}\"): memory_bill seam must stay MLX/Metal-free ({s})", .{ target, resolved });
            continue;
        }
        if (is_top and std.mem.eql(u8, resolved, "src/arch/registry.zig")) {
            try report.add(tree, imp.token, key, "forbidden @import(\"{s}\"): route registry dispatch through src/arch/memory_bill.zig", .{target});
            continue;
        }
    }

    // 2. Guard identifiers against concrete architecture names.
    for (0..tree.tokens.len) |ti| {
        const tok: u32 = @intCast(ti);
        if (tree.tokenTag(tok) != .identifier) continue;
        const ident = bareIdent(tree.tokenSlice(tok));
        if (matchArchTerm(ident)) |term| {
            const key = if (rule.ownerOf(owners.items, tok)) |o| o.key else "-";
            try report.add(tree, tok, key, "forbidden architecture name '{s}' in identifier '{s}': route arch-specific logic through src/arch/memory_bill.zig", .{ term, ident });
        }
    }

    // 3. Guard string literals, multiline strings, and statically concatenated string expressions.
    // Skip `@import(...)` argument subtrees (already checked above) and inner pieces of resolved `array_cat`s.
    const skip = try arena.alloc(bool, tree.nodes.len);
    @memset(skip, false);
    for (0..tree.nodes.len) |ni| {
        const node: Node.Index = @fromBackingInt(@intCast(ni));
        switch (tree.nodeTag(node)) {
            .builtin_call, .builtin_call_comma, .builtin_call_two, .builtin_call_two_comma => {
                if (!std.mem.eql(u8, tree.tokenSlice(tree.nodeMainToken(node)), "@import")) continue;
                var buf: [2]Node.Index = undefined;
                if (tree.builtinCallParams(&buf, node)) |params| {
                    for (params) |p| markStringSubtree(tree, p, skip, 0);
                }
            },
            else => {},
        }
    }

    // Mark children of every statically-resolvable `array_cat` so only outermost static concatenations
    // (e.g. "de" ++ "ep" ++ "seek_v41") are checked, avoiding duplicate findings on inner pieces.
    const cat_child = try arena.alloc(bool, tree.nodes.len);
    @memset(cat_child, false);
    for (0..tree.nodes.len) |ni| {
        const node: Node.Index = @fromBackingInt(@intCast(ni));
        if (skip[ni] or tree.nodeTag(node) != .array_cat) continue;
        if ((try evalStaticString(arena, tree, node, 0)) == null) continue;
        const pair = tree.nodeData(node).node_and_node;
        markStringSubtree(tree, pair[0], cat_child, 0);
        markStringSubtree(tree, pair[1], cat_child, 0);
    }

    for (0..tree.nodes.len) |ni| {
        const node: Node.Index = @fromBackingInt(@intCast(ni));
        if (skip[ni] or cat_child[ni]) continue;
        switch (tree.nodeTag(node)) {
            .array_cat, .string_literal, .multiline_string_literal => {
                const text = (try evalStaticString(arena, tree, node, 0)) orelse continue;
                if (matchArchTerm(text)) |term| {
                    const tok = tree.firstToken(node);
                    const key = if (rule.ownerOf(owners.items, tok)) |o| o.key else "-";
                    try report.add(tree, tok, key, "forbidden architecture name '{s}' in string literal: route arch-specific logic through src/arch/memory_bill.zig", .{term});
                }
            },
            else => {},
        }
    }
}
