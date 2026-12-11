//! Rule `chat-parse-layer`: enforces the strict acyclic layer DAG across the chat, think-tag,
//! tool-call, and top-level JSON `"model"` parsing modules, and forbids upward, same-layer,
//! server/HTTP-surface, or concrete-architecture `@import`s (including inside functions and tests).
//!
//! Strict topological ranks (every internal edge must satisfy `src_rank > dst_rank`):
//!   L0: `text/utf8_seq.zig`, `reply_tags.zig`, `request_model.zig`
//!   L1: `text/json_text.zig`, `tool_syntax.zig`, `stop_sequences.zig`
//!   L2: `tool_reading.zig`, `chat_json_test.zig`
//!   L3: `tool_calls/json_repair.zig`
//!   L4: `tool_calls/xml_hermes.zig`
//!   L5: `tool_calls/tag_dispatch.zig`
//!   L6: `think_tags.zig`, `tool_calls.zig` (mutually independent; `think_tags.zig` also forbidden from `src/tool_calls/*`)
//!   L7: `tool_schema.zig`
//!   L8: `chat.zig`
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
    .{ .path = "src/text/utf8_seq.zig", .rank = 0 },
    .{ .path = "src/reply_tags.zig", .rank = 0 },
    .{ .path = "src/request_model.zig", .rank = 0 },
    .{ .path = "src/text/json_text.zig", .rank = 1 },
    .{ .path = "src/tool_syntax.zig", .rank = 1 },
    .{ .path = "src/stop_sequences.zig", .rank = 1 },
    .{ .path = "src/tool_reading.zig", .rank = 2 },
    .{ .path = "src/chat_json_test.zig", .rank = 2 },
    .{ .path = "src/tool_calls/json_repair.zig", .rank = 3 },
    .{ .path = "src/tool_calls/xml_hermes.zig", .rank = 4 },
    .{ .path = "src/tool_calls/tag_dispatch.zig", .rank = 5 },
    .{ .path = "src/think_tags.zig", .rank = 6 },
    .{ .path = "src/tool_calls.zig", .rank = 6 },
    .{ .path = "src/tool_schema.zig", .rank = 7 },
    .{ .path = "src/chat.zig", .rank = 8 },
};

const pure_leaves = [_][]const u8{
    "src/text/utf8_seq.zig",
    "src/request_model.zig",
};

const forbidden_surfaces = [_][]const u8{
    "src/server.zig",
    "src/http.zig",
    "src/http_conn.zig",
    "src/anthropic.zig",
    "src/gemini.zig",
    "src/gemini_api.zig",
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
    "billing",
    "kv_offload",
    "prefix",
    "scheduler",
    "spec",
    "arch",
    "tensor",
    "exl3",
    "exl3_ubench",
    "encoder",
    "kernels",
    "template",
    "text",
    "tool_calls",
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
    const imports = try rule.collectImports(arena, tree);
    const dir = std.fs.path.dirname(report.file) orelse return;
    const leaf = isPureLeaf(report.file);

    for (imports.items) |imp| {
        const key = if (rule.ownerOf(owners.items, imp.token)) |o| o.key else "-";
        const target = imp.target orelse {
            try report.add(tree, imp.token, key, "forbidden non-literal @import(...): chat/parse modules must use static literal imports", .{});
            continue;
        };
        if (!std.mem.endsWith(u8, target, ".zig")) continue;

        const resolved = try std.fs.path.resolvePosix(arena, &.{ dir, target });

        if (leaf) {
            try report.add(tree, imp.token, key, "forbidden leaf @import(\"{s}\"): {s} must remain a zero-dependency leaf", .{ target, report.file });
            continue;
        }
        if (std.mem.eql(u8, report.file, "src/think_tags.zig") and std.mem.startsWith(u8, resolved, "src/tool_calls/")) {
            try report.add(tree, imp.token, key, "peer-subtree violation @import(\"{s}\"): src/think_tags.zig cannot import peer subtree {s}", .{ target, resolved });
            continue;
        }
        if (rankOf(resolved)) |dst_rank| {
            if (dst_rank >= src_rank) {
                try report.add(tree, imp.token, key, "layer violation @import(\"{s}\"): rank {d} cannot import rank {d} ({s})", .{ target, src_rank, dst_rank, resolved });
                continue;
            }
        }
        if (isForbiddenSurface(resolved)) {
            try report.add(tree, imp.token, key, "forbidden surface @import(\"{s}\"): chat/parse layer cannot import {s}", .{ target, resolved });
            continue;
        }
        if (isConcreteArchPath(resolved) or (src_rank < 8 and std.mem.startsWith(u8, resolved, "src/arch/"))) {
            try report.add(tree, imp.token, key, "forbidden arch @import(\"{s}\"): chat/parse rank {d} cannot import {s}", .{ target, src_rank, resolved });
            continue;
        }
    }
}
