//! Rule `chat-parse-layer`: enforces the strict acyclic layer DAG across the chat, think-tag,
//! tool-call, and top-level JSON `"model"` parsing modules, and forbids upward, same-layer,
//! server/HTTP-surface, or concrete-architecture `@import`s (including inside functions and tests).
//!
//! Strict topological ranks (every internal edge must satisfy `src_rank > dst_rank`):
//!   L0: `utf8_seq.zig`, `reply_tags.zig`, `request_model.zig`
//!   L1: `json_text.zig`, `tool_syntax.zig`, `stop_sequences.zig`
//!   L2: `tool_reading.zig`, `chat_json_test.zig`
//!   L3: `think_tags.zig`, `tool_calls.zig` (mutually independent)
//!   L4: `tool_schema.zig`
//!   L5: `chat.zig`
const std = @import("std");
const Ast = std.zig.Ast;
const rule = @import("rule.zig");

pub const name = "chat-parse-layer";
pub const reason = "chat/tool-calls/think-tags/request-model modules obey a strict acyclic layer DAG and never import upward, peer, server/HTTP, or concrete arch modules";

const Layer = struct {
    path: []const u8,
    rank: u8,
};

const layers = [_]Layer{
    .{ .path = "src/utf8_seq.zig", .rank = 0 },
    .{ .path = "src/reply_tags.zig", .rank = 0 },
    .{ .path = "src/request_model.zig", .rank = 0 },
    .{ .path = "src/json_text.zig", .rank = 1 },
    .{ .path = "src/tool_syntax.zig", .rank = 1 },
    .{ .path = "src/stop_sequences.zig", .rank = 1 },
    .{ .path = "src/tool_reading.zig", .rank = 2 },
    .{ .path = "src/chat_json_test.zig", .rank = 2 },
    .{ .path = "src/think_tags.zig", .rank = 3 },
    .{ .path = "src/tool_calls.zig", .rank = 3 },
    .{ .path = "src/tool_schema.zig", .rank = 4 },
    .{ .path = "src/chat.zig", .rank = 5 },
};

const pure_leaves = [_][]const u8{
    "src/utf8_seq.zig",
    "src/request_model.zig",
};

const forbidden_surfaces = [_][]const u8{
    "src/server.zig",
    "src/http.zig",
    "src/http_conn.zig",
    "src/anthropic.zig",
    "src/responses_api.zig",
    "src/responses.zig",
    "src/completions.zig",
    "src/chat_completions.zig",
    "src/reply.zig",
    "src/reply_stream.zig",
    "src/generation_stream.zig",
    "src/stream_pump.zig",
    "src/tool_progress.zig",
    "src/request_parse.zig",
    "src/request_fields.zig",
    "src/request_arm.zig",
    "src/request_policy.zig",
    "src/request_media.zig",
    "src/request_admission.zig",
    "src/web_tools.zig",
    "src/scheduler.zig",
    "src/model_registry.zig",
    "src/arch/registry.zig",
};

const shared_subdirs = [_][]const u8{
    "scheduler",
    "arch",
    "tensor",
    "exl3",
    "exl3_ubench",
    "encoder",
    "kernels",
    "template",
    "tp",
    "sushibar",
    "assets",
    "fixtures",
    "webui",
};

fn rankOf(path: []const u8) ?u8 {
    for (layers) |l| if (std.mem.eql(u8, l.path, path)) return l.rank;
    return null;
}

fn isPureLeaf(path: []const u8) bool {
    for (pure_leaves) |leaf| if (std.mem.eql(u8, leaf, path)) return true;
    return false;
}

fn isForbiddenSurface(path: []const u8) bool {
    for (forbidden_surfaces) |bad| if (std.mem.eql(u8, bad, path)) return true;
    return false;
}

fn isSharedSubdir(subdir: []const u8) bool {
    for (shared_subdirs) |allowed| if (std.mem.eql(u8, subdir, allowed)) return true;
    return false;
}

fn isConcreteArchPath(path: []const u8) bool {
    if (!std.mem.startsWith(u8, path, "src/")) return false;
    const rest = path["src/".len..];
    const slash = std.mem.indexOfScalar(u8, rest, '/') orelse return false;
    return !isSharedSubdir(rest[0..slash]);
}

pub fn check(arena: std.mem.Allocator, tree: *const Ast, report: rule.Report) !void {
    const src_rank = rankOf(report.file) orelse return;
    const owners = try rule.owners(arena, tree);
    const dir = std.fs.path.dirname(report.file) orelse return;
    const leaf = isPureLeaf(report.file);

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

        if (leaf) {
            try report.add(tree, t, key, "forbidden leaf @import(\"{s}\"): {s} must remain a zero-dependency leaf", .{ target, report.file });
            continue;
        }
        if (rankOf(resolved)) |dst_rank| {
            if (dst_rank >= src_rank) {
                try report.add(tree, t, key, "layer violation @import(\"{s}\"): rank {d} cannot import rank {d} ({s})", .{ target, src_rank, dst_rank, resolved });
                continue;
            }
        }
        if (isForbiddenSurface(resolved)) {
            try report.add(tree, t, key, "forbidden surface @import(\"{s}\"): chat/parse layer cannot import {s}", .{ target, resolved });
            continue;
        }
        if (isConcreteArchPath(resolved) or (src_rank < 5 and std.mem.startsWith(u8, resolved, "src/arch/"))) {
            try report.add(tree, t, key, "forbidden arch @import(\"{s}\"): chat/parse rank {d} cannot import {s}", .{ target, src_rank, resolved });
            continue;
        }
    }
}
