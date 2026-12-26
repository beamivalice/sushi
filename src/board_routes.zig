//! Single source of truth for every `/board/*` (HTTP MCP listener) and `/api/board/*`
//! (main server WebUI proxy) route: path suffix, matching rule, allowed methods, body policy,
//! and sub-id extraction.
//!
//! Pure zero-dependency host leaf (imports only `std` and `mcp_types.zig`) so `host_http.o`,
//! `server_api_*.o`, and `mcp.o` all share one table with zero `unit_closure.py` violations.
const std = @import("std");
const mcp_types = @import("mcp_types.zig");

pub const BoardRoute = mcp_types.BoardRoute;

pub const Method = enum {
    get,
    post,
    delete,

    pub fn name(self: Method) []const u8 {
        return switch (self) {
            .get => "GET",
            .post => "POST",
            .delete => "DELETE",
        };
    }

    pub fn matches(self: Method, method: []const u8) bool {
        return std.mem.eql(u8, method, self.name());
    }
};

pub const MatchKind = enum {
    exact,
    worker_log,
    external_heartbeat,
    external_delete,
};

pub const BoardRouteSpec = struct {
    route: BoardRoute,
    /// Suffix under `/board` (MCP listener) or `/api/board` (main server proxy).
    sub_path: []const u8,
    kind: MatchKind = .exact,
    /// `Allow` header on the main HTTP server (`/api/board/*`).
    api_allow: []const u8,
    /// Required HTTP method on the MCP listener (`/board/*`) and for strict proxy checks.
    mcp_method: Method,
    /// True when the MCP listener allows POST/DELETE with no Content-Length body.
    optional_body: bool = false,
};

/// Single declarative table of every board route (exact routes before prefix routes so
/// `/workers/external/register` resolves ahead of `/workers/external/{id}`, and
/// `/workers/external/*` resolves ahead of `/workers/{id}/log`).
pub const board_routes = [_]BoardRouteSpec{
    .{ .route = .messages, .sub_path = "/messages", .api_allow = "GET, HEAD", .mcp_method = .get },
    .{ .route = .wait, .sub_path = "/wait", .api_allow = "GET", .mcp_method = .get },
    .{ .route = .post, .sub_path = "/post", .api_allow = "POST", .mcp_method = .post },
    .{ .route = .clear, .sub_path = "/clear", .api_allow = "POST", .mcp_method = .post, .optional_body = true },
    .{ .route = .namer_suggest, .sub_path = "/namer/suggest", .api_allow = "GET, HEAD", .mcp_method = .get },
    .{ .route = .workers, .sub_path = "/workers", .api_allow = "GET, HEAD", .mcp_method = .get },
    .{ .route = .workers_spawn, .sub_path = "/workers/spawn", .api_allow = "POST", .mcp_method = .post },
    .{ .route = .workers_compact, .sub_path = "/workers/compact", .api_allow = "POST", .mcp_method = .post },
    .{ .route = .workers_pause, .sub_path = "/workers/pause", .api_allow = "POST", .mcp_method = .post },
    .{ .route = .workers_resume, .sub_path = "/workers/resume", .api_allow = "POST", .mcp_method = .post },
    .{ .route = .workers_abort, .sub_path = "/workers/abort", .api_allow = "POST", .mcp_method = .post },
    .{ .route = .workers_abort_all, .sub_path = "/workers/abort-all", .api_allow = "POST", .mcp_method = .post, .optional_body = true },
    .{ .route = .workers_delete, .sub_path = "/workers/delete", .api_allow = "POST", .mcp_method = .post },
    .{ .route = .workers_max_turns, .sub_path = "/workers/max-turns", .api_allow = "POST", .mcp_method = .post },
    .{ .route = .workers_external_register, .sub_path = "/workers/external/register", .api_allow = "POST", .mcp_method = .post },
    .{ .route = .workers_external_heartbeat, .sub_path = "/workers/external/", .kind = .external_heartbeat, .api_allow = "POST", .mcp_method = .post },
    .{ .route = .workers_external_delete, .sub_path = "/workers/external/", .kind = .external_delete, .api_allow = "DELETE", .mcp_method = .delete, .optional_body = true },
    .{ .route = .worker_log, .sub_path = "/workers/", .kind = .worker_log, .api_allow = "GET, HEAD", .mcp_method = .get },
};

comptime {
    const all = std.enums.values(BoardRoute);
    if (board_routes.len != all.len) {
        @compileError("board_routes must contain exactly one BoardRouteSpec per mcp_types.BoardRoute variant");
    }
    var seen_non_exact = false;
    for (board_routes) |spec| {
        if (spec.kind == .exact) {
            if (seen_non_exact) @compileError("exact board_routes entries must appear before prefix entries");
        } else {
            seen_non_exact = true;
        }
    }
    for (all) |variant| {
        var count: usize = 0;
        for (board_routes) |spec| {
            if (spec.route == variant) count += 1;
        }
        if (count != 1) {
            @compileError("BoardRoute." ++ @tagName(variant) ++ " must appear exactly once in board_routes");
        }
    }
}

pub const Matched = struct {
    spec: BoardRouteSpec,
    route: BoardRoute,
    sub_id: []const u8 = "",
};

/// Extracts `<id>` from `<prefix><id>/log` (rejecting empty or multi-segment ids).
/// When `reject_external` is true, rejects `id == "external"` so `/workers/external/log`
/// stays reserved for the external-worker namespace.
pub fn extractWorkerLogId(path: []const u8, prefix: []const u8, reject_external: bool) ?[]const u8 {
    const suffix = "/log";
    if (!std.mem.startsWith(u8, path, prefix)) return null;
    if (!std.mem.endsWith(u8, path, suffix)) return null;
    if (path.len <= prefix.len + suffix.len) return null;
    const id = path[prefix.len .. path.len - suffix.len];
    if (std.mem.indexOfScalar(u8, id, '/') != null) return null;
    if (reject_external and std.mem.eql(u8, id, "external")) return null;
    return id;
}

/// Extracts `<id>` from `<prefix><id>` (rejecting empty or multi-segment ids).
pub fn extractExternalWorkerId(path: []const u8, prefix: []const u8) ?[]const u8 {
    if (!std.mem.startsWith(u8, path, prefix)) return null;
    const id = path[prefix.len..];
    if (id.len == 0 or std.mem.indexOfScalar(u8, id, '/') != null) return null;
    return id;
}

/// Extracts `<id>` from `<prefix><id>/heartbeat` (rejecting empty or multi-segment ids).
pub fn extractExternalHeartbeatId(path: []const u8, prefix: []const u8) ?[]const u8 {
    const suffix = "/heartbeat";
    if (!std.mem.startsWith(u8, path, prefix) or !std.mem.endsWith(u8, path, suffix)) return null;
    if (path.len <= prefix.len + suffix.len) return null;
    const id = path[prefix.len .. path.len - suffix.len];
    if (id.len == 0 or std.mem.indexOfScalar(u8, id, '/') != null) return null;
    return id;
}

/// Matches `path` (query string already stripped) against `board_routes` under `prefix`
/// (`"/board"` for the MCP listener, `"/api/board"` for the main server proxy).
pub fn matchWithPrefix(comptime prefix: []const u8, path: []const u8) ?Matched {
    if (!std.mem.startsWith(u8, path, prefix)) return null;
    const rest = path[prefix.len..];
    inline for (board_routes) |spec| {
        switch (spec.kind) {
            .exact => {
                if (std.mem.eql(u8, rest, spec.sub_path)) {
                    return .{ .spec = spec, .route = spec.route };
                }
            },
            .external_heartbeat => {
                if (extractExternalHeartbeatId(rest, spec.sub_path)) |id| {
                    return .{ .spec = spec, .route = spec.route, .sub_id = id };
                }
            },
            .external_delete => {
                if (extractExternalWorkerId(rest, spec.sub_path)) |id| {
                    return .{ .spec = spec, .route = spec.route, .sub_id = id };
                }
            },
            .worker_log => {
                if (extractWorkerLogId(rest, spec.sub_path, true)) |id| {
                    return .{ .spec = spec, .route = spec.route, .sub_id = id };
                }
            },
        }
    }
    return null;
}

pub fn matchBoardPath(path: []const u8) ?Matched {
    return matchWithPrefix("/board", path);
}

pub fn matchApiBoardPath(path: []const u8) ?Matched {
    return matchWithPrefix("/api/board", path);
}

pub fn specOf(route: BoardRoute) BoardRouteSpec {
    inline for (board_routes) |spec| {
        if (spec.route == route) return spec;
    }
    unreachable;
}
