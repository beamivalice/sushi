//! Rule `server-ingress-layer`: enforces the strict acyclic layer DAG across the HTTP,
//! request-ingress, API surface, and server modules, and keeps MLX-free host leaves free of
//! GPU/MLX/engine runtime imports (including inside functions and tests).
//!
//! Strict topological ranks (every internal edge must satisfy `src_rank > dst_rank`):
//!   L0: `server_state.zig`, `boot_gate.zig`, `http_head.zig`, `request_model.zig`,
//!       `request_media_fixtures_test.zig`
//!   L1: `ws.zig`, `http.zig`
//!   L2: `http_conn.zig`, `request_parse.zig`, `reply.zig`
//!   L3: `request_fields.zig`, `tool_progress.zig`, `request_arm.zig`
//!   L4: `responses.zig`, `reply_stream.zig`
//!   L5: `request_policy.zig`, `request_media.zig`, `request_admission.zig`, `web_tools.zig`
//!   L6: `generation_stream.zig`
//!   L7: `stream_pump.zig`, `models_api.zig`, `downloads.zig`
//!   L8: `completions.zig`, `chat_completions.zig`, `anthropic.zig`, `responses_api.zig`,
//!       `settings_api.zig`
//!   L9: `server.zig`
//!   L10: `server_test.zig`
const std = @import("std");
const Ast = std.zig.Ast;
const rule = @import("rule.zig");

pub const name = "server-ingress-layer";
pub const reason = "HTTP/ingress/API/server modules obey a strict acyclic layer DAG (no upward, peer, or self imports) and host-tier ingress leaves stay MLX-free";

const Layer = struct {
    path: []const u8,
    rank: u8,
};

const layers = [_]Layer{
    .{ .path = "src/server_state.zig", .rank = 0 },
    .{ .path = "src/boot_gate.zig", .rank = 0 },
    .{ .path = "src/http_head.zig", .rank = 0 },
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
    .{ .path = "src/request_policy.zig", .rank = 5 },
    .{ .path = "src/request_media.zig", .rank = 5 },
    .{ .path = "src/request_admission.zig", .rank = 5 },
    .{ .path = "src/web_tools.zig", .rank = 5 },
    .{ .path = "src/generation_stream.zig", .rank = 6 },
    .{ .path = "src/stream_pump.zig", .rank = 7 },
    .{ .path = "src/models_api.zig", .rank = 7 },
    .{ .path = "src/downloads.zig", .rank = 7 },
    .{ .path = "src/completions.zig", .rank = 8 },
    .{ .path = "src/chat_completions.zig", .rank = 8 },
    .{ .path = "src/anthropic.zig", .rank = 8 },
    .{ .path = "src/responses_api.zig", .rank = 8 },
    .{ .path = "src/settings_api.zig", .rank = 8 },
    .{ .path = "src/server.zig", .rank = 9 },
    .{ .path = "src/server_test.zig", .rank = 10 },
};

const host_leaves = [_][]const u8{
    "src/http_head.zig",
    "src/ws.zig",
    "src/http.zig",
    "src/request_arm.zig",
    "src/web_tools.zig",
};

const host_parse_leaves = [_][]const u8{
    "src/request_parse.zig",
    "src/request_fields.zig",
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
    const owners = try rule.owners(arena, tree);
    const dir = std.fs.path.dirname(report.file) orelse return;

    var t: u32 = 0;
    while (t + 2 < tree.tokens.len) : (t += 1) {
        if (tree.tokenTag(t) != .builtin) continue;
        if (!std.mem.eql(u8, tree.tokenSlice(t), "@import")) continue;
        if (tree.tokenTag(t + 1) != .l_paren) continue;
        if (tree.tokenTag(t + 2) != .string_literal) continue;
        const lit = tree.tokenSlice(t + 2);
        if (lit.len < 2) continue;
        const target = lit[1 .. lit.len - 1];
        if (!std.mem.endsWith(u8, target, ".zig")) continue;

        const resolved = std.fs.path.resolvePosix(arena, &.{ dir, target }) catch continue;
        const key = if (rule.ownerOf(owners.items, t)) |o| o.key else "-";

        if (rankOf(resolved)) |dst_rank| {
            if (dst_rank >= src_rank) {
                try report.add(tree, t, key, "layer violation @import(\"{s}\"): rank {d} cannot import rank {d} ({s})", .{ target, src_rank, dst_rank, resolved });
                continue;
            }
        }
        if ((is_host_leaf or is_host_parse_leaf) and containsPath(&host_leaf_forbidden_runtime, resolved)) {
            try report.add(tree, t, key, "forbidden runtime @import(\"{s}\"): host-tier leaf {s} must stay MLX/engine-free", .{ target, report.file });
            continue;
        }
        if (is_host_leaf and std.mem.eql(u8, resolved, "src/trunk.zig")) {
            try report.add(tree, t, key, "forbidden runtime @import(\"{s}\"): host-tier leaf {s} must stay MLX/engine-free", .{ target, report.file });
            continue;
        }
    }
}
