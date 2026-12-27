//! What a lint rule sees and says. A rule file exports `name`, `reason` and `check`; main.zig lists the rules.
const std = @import("std");
const Ast = std.zig.Ast;

pub const Finding = struct {
    file: []const u8,
    rule: []const u8,
    fn_name: []const u8,
    line: usize,
    col: usize,
    message: []const u8,
};

pub const Report = struct {
    gpa: std.mem.Allocator,
    file: []const u8,
    rule: []const u8,
    findings: *std.ArrayList(Finding),

    /// Records a finding at `token`, inside the fn `fn_name` (a construct outside any fn passes "-").
    pub fn add(r: Report, tree: *const Ast, token: u32, fn_name: []const u8, comptime fmt: []const u8, args: anytype) !void {
        const loc = tree.tokenLocation(0, token);
        try r.findings.append(r.gpa, .{
            .file = r.file,
            .rule = r.rule,
            .fn_name = try r.gpa.dupe(u8, fn_name),
            .line = loc.line + 1,
            .col = loc.column + 1,
            .message = try std.fmt.allocPrint(r.gpa, fmt, args),
        });
    }
};

/// One `@import(...)` call in `tree`, found by walking all AST nodes (top-level decls,
/// function bodies, `comptime` blocks, nested containers, and `test` blocks).
/// `target` is the statically resolved import path when the argument is a string literal,
/// multiline string literal, grouped/comptime expression, or `++` concatenation of those;
/// `null` when the argument is non-literal or unresolvable (so layering rules fail closed).
pub const Import = struct {
    token: u32,
    target: ?[]const u8,
};

fn evalStaticString(arena: std.mem.Allocator, tree: *const Ast, start: Ast.Node.Index, depth: u8) std.mem.Allocator.Error!?[]const u8 {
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

/// If `node` is an `@import(...)` builtin call, returns its token and statically resolved target
/// (`null` when the argument is non-literal or unresolvable). Returns `null` if `node` is not `@import`.
pub fn importCall(arena: std.mem.Allocator, tree: *const Ast, node: Ast.Node.Index) std.mem.Allocator.Error!?Import {
    switch (tree.nodeTag(node)) {
        .builtin_call, .builtin_call_comma, .builtin_call_two, .builtin_call_two_comma => {},
        else => return null,
    }
    const tok = tree.nodeMainToken(node);
    if (!std.mem.eql(u8, tree.tokenSlice(tok), "@import")) return null;
    var buf: [2]Ast.Node.Index = undefined;
    const params = tree.builtinCallParams(&buf, node);
    const target = if (params) |p|
        if (p.len == 1) try evalStaticString(arena, tree, p[0], 0) else null
    else
        null;
    return .{ .token = tok, .target = target };
}

/// Every `@import(...)` call in `tree` across all AST nodes (top-level decls, function bodies,
/// `comptime` blocks, nested containers, and `test` blocks), ordered by source token.
pub fn collectImports(arena: std.mem.Allocator, tree: *const Ast) !std.ArrayList(Import) {
    var list: std.ArrayList(Import) = .empty;
    for (0..tree.nodes.len) |i| {
        const node: Ast.Node.Index = @fromBackingInt(@intCast(i));
        if (try importCall(arena, tree, node)) |imp| try list.append(arena, imp);
    }
    std.mem.sort(Import, list.items, {}, struct {
        fn less(_: void, a: Import, b: Import) bool {
            return a.token < b.token;
        }
    }.less);
    return list;
}

/// A fn or a test of the file: the allowlist key a finding inside it takes.
pub const Owner = struct { key: []const u8, first: u32, last: u32, is_test: bool };

/// Every fn and test of `tree`. `arena` outlives the call.
pub fn owners(arena: std.mem.Allocator, tree: *const Ast) !std.ArrayList(Owner) {
    var list: std.ArrayList(Owner) = .empty;
    for (0..tree.nodes.len) |i| {
        const node: Ast.Node.Index = @fromBackingInt(@intCast(i));
        switch (tree.nodeTag(node)) {
            .fn_decl => {
                var buf: [1]Ast.Node.Index = undefined;
                const proto = tree.fullFnProto(&buf, node) orelse continue;
                try list.append(arena, .{
                    .key = if (proto.name_token) |t| tree.tokenSlice(t) else "(anonymous)",
                    .first = tree.firstToken(node),
                    .last = tree.lastToken(node),
                    .is_test = false,
                });
            },
            .test_decl => {
                const data = tree.nodeData(node).opt_token_and_node;
                try list.append(arena, .{ .key = try testKey(arena, tree, data[0].unwrap()), .first = tree.firstToken(data[1]), .last = tree.lastToken(data[1]), .is_test = true });
            },
            else => {},
        }
    }
    return list;
}

/// The innermost fn or test that holds `token`; null outside any.
pub fn ownerOf(list: []const Owner, token: u32) ?Owner {
    var found: ?Owner = null;
    for (list) |o| if (token >= o.first and token <= o.last and (found == null or o.last - o.first < found.?.last - found.?.first)) {
        found = o;
    };
    return found;
}

/// Whether `token` is inside a test, directly or in a fn a test declares.
pub fn inTest(list: []const Owner, token: u32) bool {
    for (list) |o| if (o.is_test and token >= o.first and token <= o.last) return true;
    return false;
}

/// The allowlist key of a test: its name with everything but letters and digits as `_`.
pub fn testKey(arena: std.mem.Allocator, tree: *const Ast, name_token: ?u32) ![]const u8 {
    const t = name_token orelse return "(unnamed)";
    const slice = tree.tokenSlice(t);
    const inner = if (slice.len >= 2 and slice[0] == '"') slice[1 .. slice.len - 1] else slice;
    const out = try arena.dupe(u8, inner);
    for (out) |*c| if (!std.ascii.isAlphanumeric(c.*)) {
        c.* = '_';
    };
    return out;
}

/// A file only tests compile: `*_test.zig` or a test-support file.
pub fn testFile(path: []const u8) bool {
    const base = std.fs.path.basename(path);
    return std.mem.endsWith(u8, base, "_test.zig") or std.mem.endsWith(u8, base, "test_support.zig");
}

/// Non-architecture shared subdirectories under `src/`. Any other `src/<subdir>/...` path is a
/// concrete architecture folder.
pub const shared_subdirs = [_][]const u8{
    "arch",
    "assets",
    "bento",
    "billing",
    "trellis",
    "trellis_ubench",
    "expert_bias",
    "expert_stream",
    "fixtures",
    "kernels",
    "kv_offload",
    "litegpu",
    "mcp",
    "model_load",
    "prefix",
    "scheduler",
    "spec",
    "sushibar",
    "template",
    "tensor",
    "text",
    "tool_calls",
    "tp",
    "webp",
    "webui",
};

/// Whether `path` sits inside a concrete architecture folder (`src/<arch>/...`),
/// i.e. under `src/<subdir>/` where `<subdir>` is not in `shared_subdirs`.
pub fn isConcreteArchPath(path: []const u8) bool {
    if (!std.mem.startsWith(u8, path, "src/")) return false;
    const rest = path["src/".len..];
    const slash = std.mem.indexOfScalar(u8, rest, '/') orelse return false;
    const sub = rest[0..slash];
    for (shared_subdirs) |allowed| {
        if (std.mem.eql(u8, sub, allowed)) return false;
    }
    return true;
}

/// Marks each private fn whose every use in the file sits in a test or in a fn already marked, to a fixed point.
pub fn testOnly(arena: std.mem.Allocator, tree: *const Ast, list: []const Owner) ![]bool {
    const marked = try arena.alloc(bool, list.len);
    for (list, marked) |o, *m| m.* = o.is_test;
    var uses: std.StringHashMapUnmanaged(std.ArrayList(u32)) = .empty;
    for (list) |o| if (!o.is_test) try uses.put(arena, o.key, .empty);
    for (0..tree.tokens.len) |i| {
        const t: u32 = @intCast(i);
        if (tree.tokenTag(t) != .identifier) continue;
        if (uses.getPtr(tree.tokenSlice(t))) |at| try at.append(arena, t);
    }
    var changed = true;
    while (changed) {
        changed = false;
        for (list, marked) |o, *m| {
            if (m.* or tree.tokenTag(o.first) != .keyword_fn) continue;
            var used = false;
            var only_tests = true;
            for (uses.get(o.key).?.items) |t| {
                if (t >= o.first and t <= o.last) continue;
                used = true;
                var inner: ?usize = null;
                for (list, 0..) |c, j| if (t >= c.first and t <= c.last and (inner == null or c.last - c.first < list[inner.?].last - list[inner.?].first)) {
                    inner = j;
                };
                if (inner == null or !(marked[inner.?] or inTest(list, t))) only_tests = false;
            }
            if (used and only_tests) {
                m.* = true;
                changed = true;
            }
        }
    }
    return marked;
}
