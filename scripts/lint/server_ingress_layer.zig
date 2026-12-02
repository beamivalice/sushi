//! Rule `server-ingress-layer`: enforces the strict acyclic layer DAG across the HTTP,
//! request-ingress, API surface, and server modules, keeps MLX-free host leaves free of
//! GPU/MLX/engine runtime imports (including inside functions and tests), and locks the
//! single-sourced route table (`http_routes.zig`), JSON escaper (`text/json_text.zig`), and
//! L7 admit-and-arm ingress path (`request_ingress.zig`).
//!
//! Strict topological ranks (every internal edge must satisfy `src_rank > dst_rank`):
//!   L0: `server_state.zig`, `boot_gate.zig`, `http_head.zig`, `http_routes.zig`,
//!       `text/json_text.zig`, `request_model.zig`, `request_media_fixtures_test.zig`
//!   L1: `ws.zig`, `http.zig`
//!   L2: `http_conn.zig`, `request_parse.zig`, `reply.zig`
//!   L3: `request_fields.zig`, `tool_progress.zig`, `request_arm.zig`
//!   L4: `responses.zig`, `reply_stream.zig`, `gemini.zig`
//!   L5: `request_policy.zig`, `request_media.zig`, `request_admission.zig`, `web_tools.zig`
//!   L6: `generation_stream.zig`
//!   L7: `stream_pump.zig`, `request_ingress.zig`, `models_api.zig`, `downloads.zig`
//!   L8: `completions.zig`, `chat_completions.zig`, `anthropic.zig`, `responses_api.zig`,
//!       `gemini_api.zig`, `settings_api.zig`
//!   L9: `server.zig`
//!   L10: `server_test.zig`
const std = @import("std");
const Ast = std.zig.Ast;
const rule = @import("rule.zig");

pub const name = "server-ingress-layer";
pub const reason = "HTTP/ingress/API/server modules obey a strict acyclic layer DAG (no upward, peer, or self imports), keep host leaves MLX-free, and route through single-sourced http_routes, json_text, and request_ingress seams";

const Layer = struct {
    path: []const u8,
    rank: u8,
};

const layers = [_]Layer{
    .{ .path = "src/server_state.zig", .rank = 0 },
    .{ .path = "src/boot_gate.zig", .rank = 0 },
    .{ .path = "src/http_head.zig", .rank = 0 },
    .{ .path = "src/http_routes.zig", .rank = 0 },
    .{ .path = "src/text/json_text.zig", .rank = 0 },
    .{ .path = "src/request_model.zig", .rank = 0 },
    .{ .path = "src/request_media_fixtures_test.zig", .rank = 0 },
    .{ .path = "src/ws.zig", .rank = 1 },
    .{ .path = "src/http.zig", .rank = 1 },
    .{ .path = "src/http_conn.zig", .rank = 2 },
    .{ .path = "src/request_parse.zig", .rank = 2 },
    .{ .path = "src/reply.zig", .rank = 2 },
    .{ .path = "src/request_fields.zig", .rank = 3 },
    .{ .path = "src/tool_progress.zig", .rank = 3 },
    .{ .path = "src/request_arm.zig", .rank = 3 },
    .{ .path = "src/responses.zig", .rank = 4 },
    .{ .path = "src/reply_stream.zig", .rank = 4 },
    .{ .path = "src/gemini.zig", .rank = 4 },
    .{ .path = "src/request_policy.zig", .rank = 5 },
    .{ .path = "src/request_media.zig", .rank = 5 },
    .{ .path = "src/request_admission.zig", .rank = 5 },
    .{ .path = "src/web_tools.zig", .rank = 5 },
    .{ .path = "src/generation_stream.zig", .rank = 6 },
    .{ .path = "src/stream_pump.zig", .rank = 7 },
    .{ .path = "src/request_ingress.zig", .rank = 7 },
    .{ .path = "src/models_api.zig", .rank = 7 },
    .{ .path = "src/downloads.zig", .rank = 7 },
    .{ .path = "src/completions.zig", .rank = 8 },
    .{ .path = "src/chat_completions.zig", .rank = 8 },
    .{ .path = "src/anthropic.zig", .rank = 8 },
    .{ .path = "src/responses_api.zig", .rank = 8 },
    .{ .path = "src/gemini_api.zig", .rank = 8 },
    .{ .path = "src/settings_api.zig", .rank = 8 },
    .{ .path = "src/server.zig", .rank = 9 },
    .{ .path = "src/server_test.zig", .rank = 10 },
};

const host_leaves = [_][]const u8{
    "src/http_head.zig",
    "src/http_routes.zig",
    "src/text/json_text.zig",
    "src/ws.zig",
    "src/http.zig",
    "src/request_arm.zig",
    "src/web_tools.zig",
    "src/gemini.zig",
};

const host_parse_leaves = [_][]const u8{
    "src/request_parse.zig",
    "src/request_fields.zig",
};

const generative_surfaces = [_][]const u8{
    "src/completions.zig",
    "src/chat_completions.zig",
    "src/anthropic.zig",
    "src/responses_api.zig",
    "src/gemini_api.zig",
};

const duplicate_escaper_fns = [_][]const u8{
    "jsonEscape",
    "jsonEscapeValid",
    "jsonEscapeOrEmpty",
    "appendJsonString",
};

const duplicate_route_decls = [_][]const u8{
    "ROUTE_PATHS",
    "ROUTES_GET",
    "ROUTES_POST",
};

const ingress_bypass_calls = [_][]const u8{
    "checkAttentionMemory",
    "prepareRequestMedia",
    "armThinkBound",
    "armCallForce",
    "initFromValue",
    "resolveReasoningProtocol",
    "schemaMasksThinking",
};

const host_leaf_forbidden_runtime = [_][]const u8{
    "src/mlx.zig",
    "src/metal.zig",
    "src/metal_mlx.zig",
    "src/model_handle.zig",
    "src/gpu_mem.zig",
    "src/kv_cache.zig",
    "src/scheduler.zig",
    "src/model_registry.zig",
    "src/model_load.zig",
    "src/generate.zig",
};

fn rankOf(path: []const u8) ?u8 {
    for (layers) |l| if (std.mem.eql(u8, l.path, path)) return l.rank;
    return null;
}

fn containsPath(list: []const []const u8, path: []const u8) bool {
    for (list) |item| if (std.mem.eql(u8, item, path)) return true;
    return false;
}

pub fn check(arena: std.mem.Allocator, tree: *const Ast, report: rule.Report) !void {
    const src_rank = rankOf(report.file) orelse return;
    const is_host_leaf = containsPath(&host_leaves, report.file);
    const is_host_parse_leaf = containsPath(&host_parse_leaves, report.file);
    const is_gen_surface = containsPath(&generative_surfaces, report.file);
    const allow_escaper_decl = std.mem.eql(u8, report.file, "src/text/json_text.zig");
    const allow_route_decl = std.mem.eql(u8, report.file, "src/http_routes.zig");
    const owners = try rule.owners(arena, tree);
    const imports = try rule.collectImports(arena, tree);
    const dir = std.fs.path.dirname(report.file) orelse return;

    for (imports.items) |imp| {
        const key = if (rule.ownerOf(owners.items, imp.token)) |o| o.key else "-";
        const target = imp.target orelse {
            try report.add(tree, imp.token, key, "forbidden non-literal @import(...): server-ingress modules must use static literal imports", .{});
            continue;
        };
        if (!std.mem.endsWith(u8, target, ".zig")) continue;

        const resolved = try std.fs.path.resolvePosix(arena, &.{ dir, target });

        if (rankOf(resolved)) |dst_rank| {
            if (dst_rank >= src_rank) {
                try report.add(tree, imp.token, key, "layer violation @import(\"{s}\"): rank {d} cannot import rank {d} ({s})", .{ target, src_rank, dst_rank, resolved });
                continue;
            }
        }
        if ((is_host_leaf or is_host_parse_leaf) and containsPath(&host_leaf_forbidden_runtime, resolved)) {
            try report.add(tree, imp.token, key, "forbidden runtime @import(\"{s}\"): host-tier leaf {s} must stay MLX/engine-free", .{ target, report.file });
            continue;
        }
        if (is_host_leaf and std.mem.eql(u8, resolved, "src/trunk.zig")) {
            try report.add(tree, imp.token, key, "forbidden runtime @import(\"{s}\"): host-tier leaf {s} must stay MLX/engine-free", .{ target, report.file });
            continue;
        }
    }

    var t: u32 = 0;
    while (t + 1 < tree.tokens.len) : (t += 1) {
        const tag = tree.tokenTag(t);
        if (!allow_escaper_decl and tag == .keyword_fn and tree.tokenTag(t + 1) == .identifier) {
            const fn_name = tree.tokenSlice(t + 1);
            if (containsPath(&duplicate_escaper_fns, fn_name)) {
                const key = if (rule.ownerOf(owners.items, t + 1)) |o| o.key else "-";
                try report.add(tree, t + 1, key, "duplicate JSON escaper fn {s}: consolidate into src/text/json_text.zig", .{fn_name});
            }
        }
        if (!allow_route_decl) {
            if (tag == .keyword_const and tree.tokenTag(t + 1) == .identifier) {
                const decl_name = tree.tokenSlice(t + 1);
                if (containsPath(&duplicate_route_decls, decl_name)) {
                    const key = if (rule.ownerOf(owners.items, t + 1)) |o| o.key else "-";
                    try report.add(tree, t + 1, key, "duplicate HTTP route table {s}: single-source routes in src/http_routes.zig", .{decl_name});
                }
            } else if (tag == .keyword_fn and tree.tokenTag(t + 1) == .identifier and std.mem.eql(u8, tree.tokenSlice(t + 1), "isChatPagePath")) {
                const key = if (rule.ownerOf(owners.items, t + 1)) |o| o.key else "-";
                try report.add(tree, t + 1, key, "duplicate HTTP route matcher isChatPagePath: single-source routes in src/http_routes.zig", .{});
            }
        }
        if (is_gen_surface and tag == .identifier and tree.tokenTag(t + 1) == .l_paren and !rule.inTest(owners.items, t)) {
            const ident = tree.tokenSlice(t);
            if (containsPath(&ingress_bypass_calls, ident)) {
                const key = if (rule.ownerOf(owners.items, t)) |o| o.key else "-";
                try report.add(tree, t, key, "direct call {s}(...) in L8 surface: route through src/request_ingress.zig", .{ident});
            }
        }
    }
}
