//! Rule `text-layer-import`: full-AST import layering rule (`rule.collectImports`, covering
//! top-level decls, function bodies, `comptime` blocks, nested containers, and tests; failing
//! closed on non-literal `@import(...)`) enforcing strict acyclicity and host-tier MLX/GPU/runtime
//! isolation across `src/text/`:
//!
//! Strict topological ranks (every internal `src/text/*` edge must satisfy `src_rank > dst_rank`):
//!   Rank 0 (pure leaves — zero `src/text/*` imports):
//!     - std-only / zero-import leaves (forbid ALL `.zig` imports):
//!       `utf8_seq.zig`, `regex.zig`, `pretok_json.zig`,
//!       `tokenizer_unicode.zig`, `tokenizer_nfc_tables.zig`
//!     - host-only cache leaf (allows only `src/cache_stats.zig`):
//!       `segment_cache.zig`
//!   Rank 1 (pure `src/text/`-only leaves + host prompt-prefix cache):
//!     - `tokenizer_nfc.zig`, `tokenizer_deepseek.zig`, `tokenizer_tekken.zig`, `json_schema.zig` (pure `src/text/`-only)
//!     - `prompt_tok_cache.zig` (host tier)
//!   Rank 2:
//!     - `json_grammar.zig` (pure `src/text/`-only leaf)
//!     - `tokenizer.zig` (host tier; allowed to import `src/arch/chat.zig`)
//!   Rank 3:
//!     - `token_mask.zig` (pure `src/text/`-only leaf)
//!     - `json_text.zig`, `tokenize_cache.zig`, `prompt_tok_cache_test.zig`, `tokenizer_test.zig` (host tier)
//!   Rank 4:
//!     - `decode_constraints.zig`, `row_grammar.zig` (host tier)
//!
//! Additionally:
//! - Every `.zig` file under `src/text/` MUST be registered in `layers` (unranked files fail).
//! - No file under `src/text/` may `@import` GPU/MLX/Metal/tensor/exl3/bento/tp/trunk/model/
//!   runtime/scheduler/generate/sampler/MTP/drafter/server/HTTP/CLI modules or concrete `src/<arch>/*`.
const std = @import("std");
const Ast = std.zig.Ast;
const rule = @import("rule.zig");

pub const name = "text-layer-import";
pub const reason = "src/text/ modules obey a strict acyclic DAG and stay MLX/GPU/runtime/scheduler/generate/server-free";

const Kind = enum {
    std_only,
    segment_cache,
    text_only,
    host_tokenizer,
    host_general,
};

const Layer = struct {
    path: []const u8,
    rank: u8,
    kind: Kind,
};

const layers = [_]Layer{
    .{ .path = "src/text/utf8_seq.zig", .rank = 0, .kind = .std_only },
    .{ .path = "src/text/tag_lead.zig", .rank = 0, .kind = .std_only },
    .{ .path = "src/text/regex.zig", .rank = 0, .kind = .std_only },
    .{ .path = "src/text/pretok_json.zig", .rank = 0, .kind = .std_only },
    .{ .path = "src/text/tokenizer_unicode.zig", .rank = 0, .kind = .std_only },
    .{ .path = "src/text/tokenizer_nfc_tables.zig", .rank = 0, .kind = .std_only },
    .{ .path = "src/text/tokenizer_types.zig", .rank = 0, .kind = .std_only },
    .{ .path = "src/text/segment_cache.zig", .rank = 0, .kind = .segment_cache },
    .{ .path = "src/text/tokenizer_nfc.zig", .rank = 1, .kind = .text_only },
    .{ .path = "src/text/tokenizer_deepseek.zig", .rank = 1, .kind = .text_only },
    .{ .path = "src/text/tokenizer_o200k.zig", .rank = 1, .kind = .text_only },
    .{ .path = "src/text/tokenizer_tekken.zig", .rank = 1, .kind = .text_only },
    .{ .path = "src/text/json_schema.zig", .rank = 1, .kind = .text_only },
    .{ .path = "src/text/script_ban.zig", .rank = 1, .kind = .text_only },
    .{ .path = "src/text/prompt_tok_cache.zig", .rank = 1, .kind = .host_general },
    .{ .path = "src/text/json_grammar.zig", .rank = 2, .kind = .text_only },
    .{ .path = "src/text/tokenizer.zig", .rank = 2, .kind = .host_tokenizer },
    .{ .path = "src/text/tokenizer_test.zig", .rank = 3, .kind = .host_tokenizer },
    .{ .path = "src/text/token_mask.zig", .rank = 3, .kind = .text_only },
    .{ .path = "src/text/json_text.zig", .rank = 3, .kind = .text_only },
    .{ .path = "src/text/tokenize_cache.zig", .rank = 3, .kind = .host_general },
    .{ .path = "src/text/prompt_tok_cache_test.zig", .rank = 3, .kind = .host_general },
    .{ .path = "src/text/decode_constraints.zig", .rank = 4, .kind = .host_general },
    .{ .path = "src/text/row_grammar.zig", .rank = 4, .kind = .host_general },
};

const forbidden_exact = [_][]const u8{
    "src/tensor.zig",
    "src/metal.zig",
    "src/trunk.zig",
    "src/model.zig",
    "src/gpu_mem.zig",
    "src/kv_cache.zig",
    "src/ssm_cache.zig",
    "src/scheduler.zig",
    "src/generate.zig",
    "src/prefill_job.zig",
    "src/sampler.zig",
    "src/server.zig",
    "src/anthropic.zig",
    "src/gemini.zig",
    "src/gemini_api.zig",
    "src/chat_completions.zig",
    "src/completions.zig",
    "src/main.zig",
    "src/vision.zig",
};

const forbidden_prefixes = [_][]const u8{
    "src/tensor_",
    "src/metal_",
    "src/tensor/",
    "src/trellis/",
    "src/trellis_ubench/",
    "src/bento/",
    "src/litegpu/",
    "src/mcp/",
    "src/tp/",
    "src/trunk_",
    "src/model_",
    "src/cooler_",
    "src/vision_",
    "src/expert_",
    "src/prefix_cache",
    "src/kv_disk_",
    "src/scheduler/",
    "src/sampler_",
    "src/mtp_",
    "src/drafter_",
    "src/server_",
    "src/http",
    "src/responses",
    "src/request_",
    "src/cli",
};

fn layerOf(path: []const u8) ?Layer {
    for (layers) |l| if (std.mem.eql(u8, l.path, path)) return l;
    return null;
}

fn inList(list: []const []const u8, value: []const u8) bool {
    for (list) |item| if (std.mem.eql(u8, item, value)) return true;
    return false;
}

fn hasAnyPrefix(prefixes: []const []const u8, value: []const u8) bool {
    for (prefixes) |p| if (std.mem.startsWith(u8, value, p)) return true;
    return false;
}

fn isForbiddenRuntimeOrUpper(resolved: []const u8, allow_arch_chat: bool) bool {
    if (inList(&forbidden_exact, resolved) or hasAnyPrefix(&forbidden_prefixes, resolved)) return true;
    if (rule.isConcreteArchPath(resolved)) return true;
    if (std.mem.startsWith(u8, resolved, "src/arch/")) {
        return !(allow_arch_chat and std.mem.eql(u8, resolved, "src/arch/chat.zig"));
    }
    return false;
}

const allowed_pure_modules = [_][]const u8{ "std", "builtin" };
const allowed_host_modules = [_][]const u8{ "std", "builtin", "build_options" };

fn isAllowedNamedModule(kind: Kind, target: []const u8) bool {
    return switch (kind) {
        .std_only, .segment_cache, .text_only => inList(&allowed_pure_modules, target),
        .host_tokenizer, .host_general => inList(&allowed_host_modules, target),
    };
}

pub fn check(arena: std.mem.Allocator, tree: *const Ast, report: rule.Report) !void {
    if (!std.mem.startsWith(u8, report.file, "src/text/")) return;

    const self_layer = layerOf(report.file) orelse {
        const tok: u32 = if (tree.rootDecls().len > 0) tree.firstToken(tree.rootDecls()[0]) else 0;
        try report.add(tree, tok, "-", "unranked file under src/text/: register {s} in scripts/lint/text_layer_import.zig", .{report.file});
        return;
    };

    const owners = try rule.owners(arena, tree);
    const imports = try rule.collectImports(arena, tree);
    const dir = std.fs.path.dirname(report.file) orelse return;

    for (imports.items) |imp| {
        const key = if (rule.ownerOf(owners.items, imp.token)) |o| o.key else "-";
        const target = imp.target orelse {
            try report.add(tree, imp.token, key, "forbidden non-literal @import(...): src/text/ modules must use static literal imports", .{});
            continue;
        };
        if (!std.mem.endsWith(u8, target, ".zig")) {
            if (!isAllowedNamedModule(self_layer.kind, target)) {
                try report.add(tree, imp.token, key, "forbidden named module @import(\"{s}\"): {s} may not import runtime/GPU/external modules", .{ target, report.file });
            }
            continue;
        }

        const resolved = try std.fs.path.resolvePosix(arena, &.{ dir, target });

        switch (self_layer.kind) {
            .std_only => {
                try report.add(tree, imp.token, key, "forbidden leaf @import(\"{s}\"): {s} must remain a std-only leaf", .{ target, report.file });
                continue;
            },
            .segment_cache => {
                if (!std.mem.eql(u8, resolved, "src/cache_stats.zig")) {
                    try report.add(tree, imp.token, key, "forbidden leaf @import(\"{s}\"): {s} may only import src/cache_stats.zig", .{ target, report.file });
                }
                continue;
            },
            .text_only => {
                if (!std.mem.startsWith(u8, resolved, "src/text/")) {
                    try report.add(tree, imp.token, key, "forbidden external @import(\"{s}\"): pure text leaf {s} may only import lower-ranked src/text/ leaves", .{ target, report.file });
                    continue;
                }
            },
            .host_tokenizer, .host_general => {},
        }

        if (layerOf(resolved)) |dst| {
            if (dst.rank >= self_layer.rank) {
                try report.add(tree, imp.token, key, "forbidden text-layer upward/peer @import(\"{s}\"): rank {d} cannot import rank {d} ({s})", .{ target, self_layer.rank, dst.rank, resolved });
                continue;
            }
        } else if (std.mem.startsWith(u8, resolved, "src/text/")) {
            try report.add(tree, imp.token, key, "forbidden unranked text @import(\"{s}\"): {s} is not registered in text_layer_import.zig", .{ target, resolved });
            continue;
        }

        if (isForbiddenRuntimeOrUpper(resolved, self_layer.kind == .host_tokenizer)) {
            try report.add(tree, imp.token, key, "forbidden runtime/upper @import(\"{s}\"): host-tier {s} must stay MLX/GPU/scheduler/generate/server/arch-free", .{ target, report.file });
        }
    }
}
