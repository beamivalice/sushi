//! Single source of truth for every HTTP route served by `sushi serve`: path matching
//! (exact before prefix), allowed HTTP methods (`Allow` header / 405), auth exemption,
//! cross-origin guard policy, and text-generation / status / tokenize classification.
//!
//! Strictly MLX-free host-tier leaf (`src/tests_host.zig`).
const std = @import("std");
const board_routes = @import("board_routes.zig");

pub const RouteId = enum {
    chat_page,
    health,
    metrics,
    metrics_json,
    metrics_enable,
    props,
    tokenize,
    detokenize,
    chat_completions,
    completions,
    messages,
    messages_count_tokens,
    responses,
    responses_compact,
    responses_item,
    gemini_models,
    models,
    models_load_preview,
    models_rescan,
    models_delete,
    models_loop_download,
    models_loop_check,
    models_item,
    load_model,
    unload_model,
    settings,
    prefix_cache,
    prefix_cache_clear,
    downloads,
    downloads_cancel,
    downloads_settings,
    slots_cancel,
    board_messages,
    board_wait,
    board_post,
    board_clear,
    board_namer_suggest,
    board_workers,
    board_workers_spawn,
    board_workers_compact,
    board_workers_pause,
    board_workers_resume,
    board_workers_abort,
    board_workers_abort_all,
    board_workers_delete,
    board_workers_max_turns,
    board_worker_log,
    board_workers_external_register,
    board_workers_external_item,
    tools,
    update,
};

pub const MatchKind = enum { exact, prefix };

pub const CrossOriginGuard = enum { none, always, ws_upgrade };

pub const Spec = struct {
    id: RouteId,
    pattern: []const u8,
    match: MatchKind = .exact,
    allow: []const u8,
    auth_exempt_get: bool = false,
    admin: bool = false,
    /// The route is admin-gated for `DELETE` only: its reads stay open to inference clients.
    admin_delete: bool = false,
    cross_origin: CrossOriginGuard = .none,
    text_gen_post: bool = false,
    text_gen_get: bool = false,
    status_get: bool = false,
    tokenize_post: bool = false,

    pub fn isTextGen(self: Spec, method: []const u8) bool {
        if (std.mem.eql(u8, method, "POST")) return self.text_gen_post;
        if (std.mem.eql(u8, method, "GET")) return self.text_gen_get;
        return false;
    }

    pub fn admitsGenerationOnRequest(self: Spec, method: []const u8) bool {
        return self.isTextGen(method) and !(self.id == .responses and std.mem.eql(u8, method, "GET"));
    }

    pub fn isStatus(self: Spec, method: []const u8) bool {
        return self.status_get and std.mem.eql(u8, method, "GET");
    }

    pub fn isTokenizePost(self: Spec, method: []const u8) bool {
        return self.tokenize_post and std.mem.eql(u8, method, "POST");
    }

    /// True when `method` on this route needs admin credentials: the whole route, or its `DELETE` alone.
    pub fn isAdmin(self: Spec, method: []const u8) bool {
        return self.admin or (self.admin_delete and std.mem.eql(u8, method, "DELETE"));
    }

    /// True for routes that must not advertise wildcard CORS (`Access-Control-Allow-Origin: *`):
    /// origin-guarded state/conversation routes, `/v1/tools`, and `/v1/update`.
    pub fn restrictsCors(self: Spec) bool {
        return self.cross_origin == .always or self.id == .tools or self.id == .update;
    }
};

/// Every HTTP endpoint `server.handleConnection` dispatches.
/// Exact routes are declared ahead of prefix routes so literal sub-paths
/// (`/v1/models/load-preview`, `/v1/models/rescan`, `/v1/responses/compact`)
/// always resolve ahead of `/v1/models/{id}` and `/v1/responses/{id}`.
pub const table = [_]Spec{
    // Web UI chat pages (open without API key on GET/HEAD).
    .{ .id = .chat_page, .pattern = "/", .allow = "GET, HEAD", .auth_exempt_get = true },
    .{ .id = .chat_page, .pattern = "/chat", .allow = "GET, HEAD", .auth_exempt_get = true },
    .{ .id = .chat_page, .pattern = "/dashboard", .allow = "GET, HEAD", .auth_exempt_get = true },
    .{ .id = .chat_page, .pattern = "/downloads", .allow = "GET, HEAD", .auth_exempt_get = true },
    .{ .id = .chat_page, .pattern = "/models", .allow = "GET, HEAD", .auth_exempt_get = true },
    .{ .id = .chat_page, .pattern = "/settings", .allow = "GET, HEAD", .auth_exempt_get = true },
    .{ .id = .chat_page, .pattern = "/board", .allow = "GET, HEAD", .auth_exempt_get = true },

    // Health, metrics, props, tokenizer endpoints.
    .{ .id = .health, .pattern = "/health", .allow = "GET, HEAD", .auth_exempt_get = true },
    .{ .id = .metrics, .pattern = "/metrics", .allow = "GET, HEAD" },
    .{ .id = .metrics_json, .pattern = "/metrics.json", .allow = "GET, HEAD" },
    .{ .id = .metrics_enable, .pattern = "/metrics/enable", .allow = "POST", .admin = true, .cross_origin = .always },
    .{ .id = .props, .pattern = "/props", .allow = "GET, HEAD", .status_get = true },
    .{ .id = .tokenize, .pattern = "/tokenize", .allow = "POST", .tokenize_post = true },
    .{ .id = .detokenize, .pattern = "/detokenize", .allow = "POST", .tokenize_post = true },

    // Generative inference APIs.
    .{ .id = .chat_completions, .pattern = "/v1/chat/completions", .allow = "POST", .text_gen_post = true },
    .{ .id = .completions, .pattern = "/v1/completions", .allow = "POST", .text_gen_post = true },
    .{ .id = .messages, .pattern = "/v1/messages", .allow = "POST", .text_gen_post = true },
    .{ .id = .messages_count_tokens, .pattern = "/v1/messages/count_tokens", .allow = "POST", .text_gen_post = true },
    .{ .id = .responses, .pattern = "/v1/responses", .allow = "GET, POST", .cross_origin = .ws_upgrade, .text_gen_post = true, .text_gen_get = true },
    .{ .id = .responses_compact, .pattern = "/v1/responses/compact", .allow = "POST", .cross_origin = .always },

    // Model discovery, residency, settings, cache, downloads, tools, updates.
    .{ .id = .models, .pattern = "/v1/models", .allow = "GET, HEAD" },
    .{ .id = .models_load_preview, .pattern = "/v1/models/load-preview", .allow = "GET, HEAD" },
    .{ .id = .models_rescan, .pattern = "/v1/models/rescan", .allow = "POST", .admin = true, .cross_origin = .always },
    .{ .id = .models_delete, .pattern = "/v1/models/delete", .allow = "POST", .admin = true, .cross_origin = .always },
    .{ .id = .models_loop_download, .pattern = "/v1/models/loop/download", .allow = "POST", .admin = true, .cross_origin = .always },
    .{ .id = .models_loop_check, .pattern = "/v1/models/loop/check", .allow = "POST", .admin = true, .cross_origin = .always },
    .{ .id = .load_model, .pattern = "/v1/load-model", .allow = "POST", .admin = true, .cross_origin = .always },
    .{ .id = .unload_model, .pattern = "/v1/unload-model", .allow = "POST", .admin = true, .cross_origin = .always },
    .{ .id = .settings, .pattern = "/v1/settings", .allow = "GET, HEAD, POST", .admin = true, .cross_origin = .always },
    .{ .id = .prefix_cache, .pattern = "/v1/prefix-cache", .allow = "GET, HEAD", .admin = true, .cross_origin = .always },
    .{ .id = .prefix_cache_clear, .pattern = "/v1/prefix-cache/clear", .allow = "POST", .admin = true, .cross_origin = .always },
    .{ .id = .downloads, .pattern = "/v1/downloads", .allow = "GET, HEAD, POST", .admin = true, .cross_origin = .always },
    .{ .id = .downloads_cancel, .pattern = "/v1/downloads/cancel", .allow = "POST", .admin = true, .cross_origin = .always },
    .{ .id = .downloads_settings, .pattern = "/v1/downloads/settings", .allow = "POST", .admin = true, .cross_origin = .always },
    .{ .id = .slots_cancel, .pattern = "/v1/slots/cancel", .allow = "POST", .admin = true, .cross_origin = .always },
    .{ .id = .board_messages, .pattern = "/api/board/messages", .allow = "GET, HEAD", .admin = true, .cross_origin = .always },
    .{ .id = .board_wait, .pattern = "/api/board/wait", .allow = "GET", .admin = true, .cross_origin = .always },
    .{ .id = .board_post, .pattern = "/api/board/post", .allow = "POST", .admin = true, .cross_origin = .always },
    .{ .id = .board_clear, .pattern = "/api/board/clear", .allow = "POST", .admin = true, .cross_origin = .always },
    .{ .id = .board_namer_suggest, .pattern = "/api/board/namer/suggest", .allow = "GET, HEAD", .admin = true, .cross_origin = .always },
    .{ .id = .board_workers, .pattern = "/api/board/workers", .allow = "GET, HEAD", .admin = true, .cross_origin = .always },
    .{ .id = .board_workers_spawn, .pattern = "/api/board/workers/spawn", .allow = "POST", .admin = true, .cross_origin = .always },
    .{ .id = .board_workers_compact, .pattern = "/api/board/workers/compact", .allow = "POST", .admin = true, .cross_origin = .always },
    .{ .id = .board_workers_pause, .pattern = "/api/board/workers/pause", .allow = "POST", .admin = true, .cross_origin = .always },
    .{ .id = .board_workers_resume, .pattern = "/api/board/workers/resume", .allow = "POST", .admin = true, .cross_origin = .always },
    .{ .id = .board_workers_abort, .pattern = "/api/board/workers/abort", .allow = "POST", .admin = true, .cross_origin = .always },
    .{ .id = .board_workers_abort_all, .pattern = "/api/board/workers/abort-all", .allow = "POST", .admin = true, .cross_origin = .always },
    .{ .id = .board_workers_delete, .pattern = "/api/board/workers/delete", .allow = "POST", .admin = true, .cross_origin = .always },
    .{ .id = .board_workers_max_turns, .pattern = "/api/board/workers/max-turns", .allow = "POST", .admin = true, .cross_origin = .always },
    .{ .id = .board_workers_external_register, .pattern = "/api/board/workers/external/register", .allow = "POST", .admin = true, .cross_origin = .always },
    .{ .id = .tools, .pattern = "/v1/tools", .allow = "POST", .admin = true },
    .{ .id = .update, .pattern = "/v1/update", .allow = "POST", .admin = true },

    // Prefix routes (`/v1/responses/{id}`, `/v1/models/{id}`, `/v1beta/models/{model}:{action}`, `/api/board/workers/{id}/log`).
    .{ .id = .responses_item, .pattern = "/v1/responses/", .match = .prefix, .allow = "GET, HEAD, DELETE", .admin_delete = true, .cross_origin = .always },
    .{ .id = .models_item, .pattern = "/v1/models/", .match = .prefix, .allow = "GET, HEAD" },
    .{ .id = .gemini_models, .pattern = "/v1beta/models/", .match = .prefix, .allow = "POST", .text_gen_post = true },
    // More specific external-item prefix first, or an external worker with id
    // "log" (`/api/board/workers/external/log`) would be claimed by the log route.
    .{ .id = .board_workers_external_item, .pattern = "/api/board/workers/external/", .match = .prefix, .allow = "POST, DELETE", .admin = true, .cross_origin = .always },
    .{ .id = .board_worker_log, .pattern = "/api/board/workers/", .match = .prefix, .allow = "GET, HEAD", .admin = true, .cross_origin = .always },
};

/// Extracts `<id>` from `/api/board/workers/<id>/log` (rejecting empty or multi-segment ids).
pub fn boardWorkerLogId(path: []const u8) ?[]const u8 {
    return board_routes.extractWorkerLogId(path, "/api/board/workers/", true);
}

/// Extracts `<id>` from `/api/board/workers/external/<id>` (DELETE form).
pub fn boardWorkerExternalId(path: []const u8) ?[]const u8 {
    return board_routes.extractExternalWorkerId(path, "/api/board/workers/external/");
}

/// Extracts `<id>` from `/api/board/workers/external/<id>/heartbeat`.
pub fn boardWorkerExternalHeartbeatId(path: []const u8) ?[]const u8 {
    return board_routes.extractExternalHeartbeatId(path, "/api/board/workers/external/");
}

/// Maps every `board_routes.BoardRoute` to its `http_routes.RouteId` (exhaustive at comptime).
pub fn routeIdForBoard(route: board_routes.BoardRoute) RouteId {
    return switch (route) {
        .messages => .board_messages,
        .wait => .board_wait,
        .post => .board_post,
        .clear => .board_clear,
        .namer_suggest => .board_namer_suggest,
        .workers => .board_workers,
        .workers_spawn => .board_workers_spawn,
        .workers_compact => .board_workers_compact,
        .workers_pause => .board_workers_pause,
        .workers_resume => .board_workers_resume,
        .workers_abort => .board_workers_abort,
        .workers_abort_all => .board_workers_abort_all,
        .workers_delete => .board_workers_delete,
        .workers_max_turns => .board_workers_max_turns,
        .worker_log => .board_worker_log,
        .workers_external_register => .board_workers_external_register,
        .workers_external_heartbeat, .workers_external_delete => .board_workers_external_item,
    };
}

comptime {
    for (table) |r| {
        if (r.auth_exempt_get and (r.admin or r.admin_delete)) {
            @compileError("http_routes admin route must never be auth_exempt_get: " ++ r.pattern);
        }
    }
    // Guarantee `http_routes.table` stays in lockstep with `board_routes.board_routes`
    // (pattern, allow methods, admin + cross-origin guards).
    for (board_routes.board_routes) |bs| {
        const want_id = routeIdForBoard(bs.route);
        const want_pattern = "/api/board" ++ bs.sub_path;
        var matched = false;
        for (table) |r| {
            if (r.id != want_id) continue;
            if (!std.mem.eql(u8, r.pattern, want_pattern)) {
                @compileError("http_routes pattern drifted from board_routes for " ++ @tagName(bs.route));
            }
            if (!r.admin or r.cross_origin != .always) {
                @compileError("http_routes board route must be admin + cross_origin.always: " ++ @tagName(bs.route));
            }
            if (bs.kind == .exact and !std.mem.eql(u8, r.allow, bs.api_allow)) {
                @compileError("http_routes Allow header drifted from board_routes for " ++ @tagName(bs.route));
            }
            matched = true;
            break;
        }
        if (!matched) @compileError("http_routes.table is missing board_routes entry " ++ @tagName(bs.route));
    }
}

const exact_route_index = blk: {
    @setEvalBranchQuota(20_000);
    var count: usize = 0;
    for (table) |r| {
        if (r.match == .exact) count += 1;
    }
    var entries: [count]struct { []const u8, usize } = undefined;
    var j: usize = 0;
    for (table, 0..) |r, idx| {
        if (r.match == .exact) {
            entries[j] = .{ r.pattern, idx };
            j += 1;
        }
    }
    break :blk std.StaticStringMap(usize).initComptime(entries);
};

const prefix_routes = blk: {
    var count: usize = 0;
    for (table) |r| {
        if (r.match == .prefix) count += 1;
    }
    var out: [count]Spec = undefined;
    var j: usize = 0;
    for (table) |r| {
        if (r.match == .prefix) {
            out[j] = r;
            j += 1;
        }
    }
    break :blk out;
};

/// Resolve `path` (query string already stripped) against the route table, checking exact
/// paths ahead of prefix paths.
pub fn find(path: []const u8) ?Spec {
    if (exact_route_index.get(path)) |idx| return table[idx];
    for (prefix_routes) |r| {
        if (std.mem.startsWith(u8, path, r.pattern)) {
            if (r.id == .board_workers_external_item) {
                if (boardWorkerExternalId(path) != null or boardWorkerExternalHeartbeatId(path) != null) return r;
                continue;
            }
            if (r.id == .board_worker_log) {
                if (boardWorkerLogId(path) != null) return r;
                continue;
            }
            return r;
        }
    }
    return null;
}

/// The methods a known path answers (the `Allow` header of its 405), or null for an unknown path.
pub fn allowedMethods(path: []const u8) ?[]const u8 {
    return if (find(path)) |r| r.allow else null;
}

/// Whether `method` is one of the comma-separated `allow` list.
pub fn methodAllowed(allow: []const u8, method: []const u8) bool {
    var it = std.mem.tokenizeAny(u8, allow, ", ");
    while (it.next()) |m| if (std.mem.eql(u8, m, method)) return true;
    return false;
}

/// Is `path` an endpoint this server serves at all (any method)?
pub fn routeExists(path: []const u8) bool {
    return find(path) != null;
}

/// Cross-origin policy for `path` (`.none` for unknown paths).
pub fn crossOriginGuard(path: []const u8) CrossOriginGuard {
    return if (find(path)) |r| r.cross_origin else .none;
}

/// True for routes or prefixes that must not advertise wildcard CORS
/// (`Access-Control-Allow-Origin: *`), including `/v1/internal/*` and `/v1/cache/*`.
pub fn restrictsCorsPath(path: []const u8) bool {
    if (find(path)) |r| return r.restrictsCors();
    return std.mem.startsWith(u8, path, "/v1/internal/") or std.mem.startsWith(u8, path, "/v1/cache/");
}

/// True for a read-only route that reports on a model without stamping it as used (`GET /props`).
pub fn isStatusRoute(method: []const u8, path: []const u8) bool {
    return if (find(path)) |r| r.isStatus(method) else false;
}

/// True for routes guarded by text-generation model checks before cold load.
pub fn isTextGenRoute(method: []const u8, path: []const u8) bool {
    return if (find(path)) |r| r.isTextGen(method) else false;
}

/// True when `/api/board/*` must be refused on `:12345`: without `--api-key` or `--admin-key`,
/// only loopback peers may read/post to the message board or steer/abort MCP workers.
pub fn boardRemoteRefused(peer_is_loopback: bool, has_key: bool) bool {
    return !peer_is_loopback and !has_key;
}

/// True for administrative, state-mutating, or network-reaching routes gated by `--admin-key`.
pub fn isAdminRoute(path: []const u8) bool {
    return if (find(path)) |r| r.admin else false;
}

/// True when `method` on `path` is admin-gated: an admin route, or a `DELETE`-only route's `DELETE`.
pub fn isAdminRequest(method: []const u8, path: []const u8) bool {
    return if (find(path)) |r| r.isAdmin(method) else false;
}

// ── Tests (MLX-free, host tier) ──

const testing = std.testing;

test {
    _ = board_routes;
}

test "http_routes: external worker register/heartbeat/delete routes resolve without shadowing log route" {
    try testing.expectEqual(RouteId.board_workers_external_register, find("/api/board/workers/external/register").?.id);
    try testing.expectEqual(RouteId.board_workers_external_item, find("/api/board/workers/external/ext-1/heartbeat").?.id);
    try testing.expectEqual(RouteId.board_workers_external_item, find("/api/board/workers/external/ext-1").?.id);
    try testing.expectEqualStrings("ext-1", boardWorkerExternalId("/api/board/workers/external/ext-1").?);
    try testing.expectEqualStrings("ext-1", boardWorkerExternalHeartbeatId("/api/board/workers/external/ext-1/heartbeat").?);
    try testing.expect(boardWorkerExternalHeartbeatId("/api/board/workers/external/register") == null);
    try testing.expectEqual(RouteId.board_worker_log, find("/api/board/workers/ext-1/log").?.id);
    try testing.expectEqual("POST", allowedMethods("/api/board/workers/external/register").?);
    try testing.expect(methodAllowed(allowedMethods("/api/board/workers/external/ext-1").?, "DELETE"));
    try testing.expect(methodAllowed(allowedMethods("/api/board/workers/external/ext-1/heartbeat").?, "POST"));
    try testing.expect(!methodAllowed(allowedMethods("/api/board/workers/external/ext-1").?, "GET"));
    try testing.expectEqual(CrossOriginGuard.always, crossOriginGuard("/api/board/workers/external/ext-1/heartbeat"));
    try testing.expect(restrictsCorsPath("/api/board/workers/external/ext-1"));
    try testing.expect(isAdminRoute("/api/board/workers/external/register"));
}

test "http_routes: table covers every RouteId, has unique patterns, and orders exact before prefix" {
    var seen_prefix = false;
    for (table, 0..) |r, i| {
        if (r.match == .prefix) {
            seen_prefix = true;
        } else {
            try testing.expect(!seen_prefix);
        }
        try testing.expect(r.allow.len > 0);
        for (table[i + 1 ..]) |other| {
            try testing.expect(!std.mem.eql(u8, r.pattern, other.pattern));
        }
        if (r.match == .exact) {
            const matched = find(r.pattern) orelse return error.RouteNotFound;
            try testing.expectEqual(r.id, matched.id);
            try testing.expectEqualStrings(r.allow, allowedMethods(r.pattern).?);
        }
    }
    for (std.enums.values(RouteId)) |target| {
        var present = false;
        for (table) |r| if (r.id == target) {
            present = true;
            break;
        };
        try testing.expect(present);
    }
}

test "http_routes: exact sub-routes win over prefix routes and unknown paths return null" {
    try testing.expectEqual(RouteId.models_load_preview, find("/v1/models/load-preview").?.id);
    try testing.expectEqual(RouteId.models_rescan, find("/v1/models/rescan").?.id);
    try testing.expectEqual(RouteId.models_delete, find("/v1/models/delete").?.id);
    try testing.expectEqual(CrossOriginGuard.always, crossOriginGuard("/v1/models/delete"));
    try testing.expectEqual(RouteId.models_loop_download, find("/v1/models/loop/download").?.id);
    try testing.expectEqual(RouteId.models_loop_check, find("/v1/models/loop/check").?.id);
    try testing.expectEqual(CrossOriginGuard.always, crossOriginGuard("/v1/models/loop/download"));
    try testing.expectEqual(CrossOriginGuard.always, crossOriginGuard("/v1/models/loop/check"));
    try testing.expectEqual(RouteId.chat_page, find("/board").?.id);
    try testing.expectEqual(RouteId.board_messages, find("/api/board/messages").?.id);
    try testing.expectEqual(RouteId.board_wait, find("/api/board/wait").?.id);
    try testing.expectEqual(RouteId.board_post, find("/api/board/post").?.id);
    try testing.expectEqual(RouteId.board_clear, find("/api/board/clear").?.id);
    try testing.expectEqual(RouteId.board_workers, find("/api/board/workers").?.id);
    try testing.expectEqual(RouteId.board_workers_abort, find("/api/board/workers/abort").?.id);
    try testing.expectEqual(RouteId.board_workers_max_turns, find("/api/board/workers/max-turns").?.id);
    try testing.expectEqual(CrossOriginGuard.always, crossOriginGuard("/api/board/messages"));
    try testing.expectEqual(CrossOriginGuard.always, crossOriginGuard("/api/board/wait"));
    try testing.expectEqual(CrossOriginGuard.always, crossOriginGuard("/api/board/post"));
    try testing.expectEqual(CrossOriginGuard.always, crossOriginGuard("/api/board/clear"));
    try testing.expectEqual(CrossOriginGuard.always, crossOriginGuard("/api/board/workers"));
    try testing.expectEqual(CrossOriginGuard.always, crossOriginGuard("/api/board/workers/abort"));
    try testing.expectEqual(CrossOriginGuard.always, crossOriginGuard("/api/board/workers/max-turns"));
    try testing.expect(restrictsCorsPath("/api/board/post"));
    try testing.expect(restrictsCorsPath("/api/board/clear"));
    try testing.expect(!boardRemoteRefused(true, false));
    try testing.expect(!boardRemoteRefused(false, true));
    try testing.expect(!boardRemoteRefused(true, true));
    try testing.expect(boardRemoteRefused(false, false));
    try testing.expectEqual(RouteId.models_item, find("/v1/models/some-model").?.id);
    try testing.expectEqual(RouteId.responses_compact, find("/v1/responses/compact").?.id);
    try testing.expectEqual(RouteId.responses_item, find("/v1/responses/resp_1").?.id);
    try testing.expectEqualStrings("GET, HEAD, DELETE", allowedMethods("/v1/responses/resp_1").?);
    try testing.expectEqualStrings("POST", allowedMethods("/v1/responses/compact").?);
    try testing.expect(find("/nope") == null);
    try testing.expect(!routeExists("/v1/embeddings"));
    try testing.expect(methodAllowed("GET, HEAD", "HEAD"));
    try testing.expect(!methodAllowed("POST", "GET"));
}

test "http_routes: text-gen, status, auth-exempt, and cross-origin classifications match contracts" {
    try testing.expect(isTextGenRoute("POST", "/v1/chat/completions"));
    try testing.expect(isTextGenRoute("POST", "/v1/completions"));
    try testing.expect(isTextGenRoute("POST", "/v1/messages"));
    try testing.expect(isTextGenRoute("POST", "/v1/messages/count_tokens"));
    try testing.expect(isTextGenRoute("POST", "/v1/responses"));
    try testing.expect(isTextGenRoute("GET", "/v1/responses"));
    try testing.expect(!isTextGenRoute("GET", "/v1/models"));
    try testing.expect(!isTextGenRoute("POST", "/v1/responses/compact"));

    try testing.expect(isStatusRoute("GET", "/props"));
    try testing.expect(!isStatusRoute("POST", "/props"));
    try testing.expect(!isStatusRoute("GET", "/health"));

    try testing.expect(find("/health").?.auth_exempt_get);
    try testing.expect(find("/chat").?.auth_exempt_get);
    try testing.expect(!find("/v1/models").?.auth_exempt_get);

    try testing.expectEqual(CrossOriginGuard.ws_upgrade, crossOriginGuard("/v1/responses"));
    try testing.expectEqual(CrossOriginGuard.always, crossOriginGuard("/v1/load-model"));
    try testing.expectEqual(CrossOriginGuard.always, crossOriginGuard("/v1/slots/cancel"));
    try testing.expectEqual(CrossOriginGuard.none, crossOriginGuard("/v1/chat/completions"));
    try testing.expectEqual(CrossOriginGuard.none, crossOriginGuard("/v1/update"));
}

test "H-06: stored Responses item and compact routes require cross-origin protection" {
    try testing.expectEqual(CrossOriginGuard.always, crossOriginGuard("/v1/responses/resp_abc"));
    try testing.expectEqual(CrossOriginGuard.always, crossOriginGuard("/v1/responses/compact"));
}

test "http_routes: Gemini /v1beta/models prefix route matches POST text-gen and rejects GET" {
    const cases = [_][]const u8{
        "/v1beta/models/local-pack:generateContent",
        "/v1beta/models/org/slash-model:streamGenerateContent",
        "/v1beta/models/local-pack:countTokens",
    };
    for (cases) |path| {
        const matched = find(path) orelse return error.RouteNotFound;
        try testing.expectEqual(RouteId.gemini_models, matched.id);
        try testing.expectEqualStrings("POST", matched.allow);
        try testing.expect(methodAllowed(matched.allow, "POST"));
        try testing.expect(!methodAllowed(matched.allow, "GET"));
        try testing.expect(isTextGenRoute("POST", path));
        try testing.expect(!isTextGenRoute("GET", path));
        try testing.expectEqual(CrossOriginGuard.none, crossOriginGuard(path));
        try testing.expect(!matched.restrictsCors());
    }
}

test "Responses admission belongs to the POST request and to each turn of a GET upgrade" {
    const route = find("/v1/responses").?;
    try testing.expect(!route.admitsGenerationOnRequest("GET"));
    try testing.expect(route.admitsGenerationOnRequest("POST"));
    try testing.expect(find("/v1/chat/completions").?.admitsGenerationOnRequest("POST"));
}

test "http_routes: /v1/internal/* and /v1/cache/* restrict wildcard CORS" {
    try testing.expect(restrictsCorsPath("/v1/internal/mode"));
    try testing.expect(restrictsCorsPath("/v1/internal/form"));
    try testing.expect(restrictsCorsPath("/v1/internal/tp1"));
    try testing.expect(restrictsCorsPath("/v1/cache/import"));
    try testing.expect(restrictsCorsPath("/v1/cache/export"));
    try testing.expect(restrictsCorsPath("/v1/cache/rdma/offer"));
    try testing.expect(restrictsCorsPath("/v1/load-model"));
    try testing.expect(!restrictsCorsPath("/v1/chat/completions"));
}

test "http_routes: /api/board/workers/<id>/log prefix route matches worker log and preserves exact /abort and /max-turns" {
    try testing.expectEqual(RouteId.board_workers_abort, find("/api/board/workers/abort").?.id);
    const mt = find("/api/board/workers/max-turns").?;
    try testing.expectEqual(RouteId.board_workers_max_turns, mt.id);
    try testing.expectEqualStrings("POST", mt.allow);
    try testing.expect(methodAllowed(mt.allow, "POST"));
    try testing.expect(!methodAllowed(mt.allow, "GET"));
    try testing.expect(mt.admin);
    try testing.expectEqual(CrossOriginGuard.always, mt.cross_origin);
    try testing.expect(restrictsCorsPath("/api/board/workers/max-turns"));
    try testing.expectEqual(RouteId.board_worker_log, find("/api/board/workers/w1/log").?.id);
    try testing.expectEqual(RouteId.board_worker_log, find("/api/board/workers/rev-sushi-641/log").?.id);
    try testing.expectEqualStrings("w1", boardWorkerLogId("/api/board/workers/w1/log").?);
    try testing.expectEqualStrings("rev-sushi-641", boardWorkerLogId("/api/board/workers/rev-sushi-641/log").?);
    try testing.expectEqualStrings("GET, HEAD", allowedMethods("/api/board/workers/w1/log").?);
    try testing.expect(methodAllowed(allowedMethods("/api/board/workers/w1/log").?, "GET"));
    try testing.expect(!methodAllowed(allowedMethods("/api/board/workers/w1/log").?, "POST"));
    try testing.expectEqual(CrossOriginGuard.always, crossOriginGuard("/api/board/workers/w1/log"));
    try testing.expect(restrictsCorsPath("/api/board/workers/w1/log"));
    try testing.expect(find("/api/board/workers//log") == null);
    try testing.expect(find("/api/board/workers/w1/extra/log") == null);
    try testing.expect(find("/api/board/workers/w1/other") == null);
}

test "http_routes: DELETE of a stored Responses item is admin-gated while its reads stay open" {
    try testing.expect(isAdminRequest("DELETE", "/v1/responses/resp_1"));
    try testing.expect(!isAdminRequest("GET", "/v1/responses/resp_1"));
    try testing.expect(!isAdminRequest("HEAD", "/v1/responses/resp_1"));
    try testing.expect(!isAdminRequest("POST", "/v1/responses/compact"));
    try testing.expect(!isAdminRequest("GET", "/v1/responses"));
    try testing.expect(!isAdminRequest("POST", "/v1/responses"));
    try testing.expect(find("/v1/responses/resp_1").?.isAdmin("DELETE"));
    try testing.expect(!find("/v1/responses/resp_1").?.isAdmin("GET"));
    // An admin route is gated whatever the method; an unknown path is gated for none.
    try testing.expect(isAdminRequest("GET", "/v1/settings"));
    try testing.expect(isAdminRequest("POST", "/v1/downloads"));
    try testing.expect(!isAdminRequest("DELETE", "/nope"));
    // `isAdminRoute` stays the path-only answer: the item's reads are open to inference clients.
    try testing.expect(!isAdminRoute("/v1/responses/resp_1"));
}

test "http_routes: isAdminRoute separates admin/mutating/download/board routes from inference and read-only routes" {
    for ([_][]const u8{
        "/metrics/enable",
        "/v1/models/rescan",
        "/v1/models/loop/download",
        "/v1/models/loop/check",
        "/v1/load-model",
        "/v1/unload-model",
        "/v1/settings",
        "/v1/prefix-cache",
        "/v1/prefix-cache/clear",
        "/v1/downloads",
        "/v1/downloads/cancel",
        "/v1/downloads/settings",
        "/v1/slots/cancel",
        "/api/board/messages",
        "/api/board/wait",
        "/api/board/post",
        "/api/board/clear",
        "/api/board/namer/suggest",
        "/api/board/workers",
        "/api/board/workers/spawn",
        "/api/board/workers/compact",
        "/api/board/workers/pause",
        "/api/board/workers/resume",
        "/api/board/workers/abort",
        "/api/board/workers/abort-all",
        "/api/board/workers/delete",
        "/api/board/workers/max-turns",
        "/api/board/workers/external/register",
        "/api/board/workers/external/ext-1",
        "/api/board/workers/external/ext-1/heartbeat",
        "/api/board/workers/w1/log",
        "/v1/tools",
        "/v1/update",
    }) |p| {
        try testing.expect(isAdminRoute(p));
    }
    for ([_][]const u8{
        "/",
        "/chat",
        "/dashboard",
        "/downloads",
        "/models",
        "/settings",
        "/board",
        "/health",
        "/metrics",
        "/metrics.json",
        "/props",
        "/tokenize",
        "/detokenize",
        "/v1/chat/completions",
        "/v1/completions",
        "/v1/messages",
        "/v1/messages/count_tokens",
        "/v1/responses",
        "/v1/responses/compact",
        "/v1/responses/resp_1",
        "/v1/models",
        "/v1/models/load-preview",
        "/v1/models/some-model",
        "/v1beta/models/local-pack:generateContent",
        "/nope",
    }) |p| {
        try testing.expect(!isAdminRoute(p));
    }
}

test "http_routes: 1.10 fleet endpoints enforce admin=true, CrossOriginGuard.always, CORS restriction, and exact methods" {
    const cases = [_]struct {
        path: []const u8,
        id: RouteId,
        allow: []const u8,
        get_ok: bool,
        post_ok: bool,
    }{
        .{ .path = "/api/board/namer/suggest", .id = .board_namer_suggest, .allow = "GET, HEAD", .get_ok = true, .post_ok = false },
        .{ .path = "/api/board/workers/spawn", .id = .board_workers_spawn, .allow = "POST", .get_ok = false, .post_ok = true },
        .{ .path = "/api/board/workers/compact", .id = .board_workers_compact, .allow = "POST", .get_ok = false, .post_ok = true },
        .{ .path = "/api/board/workers/pause", .id = .board_workers_pause, .allow = "POST", .get_ok = false, .post_ok = true },
        .{ .path = "/api/board/workers/resume", .id = .board_workers_resume, .allow = "POST", .get_ok = false, .post_ok = true },
        .{ .path = "/api/board/workers/abort-all", .id = .board_workers_abort_all, .allow = "POST", .get_ok = false, .post_ok = true },
        .{ .path = "/api/board/workers/delete", .id = .board_workers_delete, .allow = "POST", .get_ok = false, .post_ok = true },
    };
    for (cases) |c| {
        const spec = find(c.path) orelse return error.TestUnexpectedResult;
        try testing.expectEqual(c.id, spec.id);
        try testing.expectEqualStrings(c.allow, spec.allow);
        try testing.expect(spec.admin);
        try testing.expect(isAdminRoute(c.path));
        try testing.expectEqual(CrossOriginGuard.always, spec.cross_origin);
        try testing.expectEqual(CrossOriginGuard.always, crossOriginGuard(c.path));
        try testing.expect(restrictsCorsPath(c.path));
        try testing.expectEqual(c.get_ok, methodAllowed(spec.allow, "GET"));
        try testing.expectEqual(c.post_ok, methodAllowed(spec.allow, "POST"));
    }
    // Prefix `/api/board/workers/<id>/log` still works alongside the new exact worker endpoints.
    try testing.expectEqual(RouteId.board_worker_log, find("/api/board/workers/honey-bee-2/log").?.id);
}

test "hunt repro: external worker id 'log' is shadowed by board_worker_log prefix route" {
    const spec = find("/api/board/workers/external/log") orelse return error.TestUnexpectedResult;
    try testing.expectEqual(RouteId.board_workers_external_item, spec.id);
    try testing.expect(methodAllowed(spec.allow, "DELETE"));
    try testing.expectEqualStrings("log", boardWorkerExternalId("/api/board/workers/external/log").?);
    try testing.expect(boardWorkerLogId("/api/board/workers/external/log") == null);

    const hb = find("/api/board/workers/external/log/heartbeat") orelse return error.TestUnexpectedResult;
    try testing.expectEqual(RouteId.board_workers_external_item, hb.id);
    try testing.expectEqualStrings("log", boardWorkerExternalHeartbeatId("/api/board/workers/external/log/heartbeat").?);

    const hb_item = find("/api/board/workers/external/heartbeat") orelse return error.TestUnexpectedResult;
    try testing.expectEqual(RouteId.board_workers_external_item, hb_item.id);
    try testing.expectEqualStrings("heartbeat", boardWorkerExternalId("/api/board/workers/external/heartbeat").?);
    try testing.expect(boardWorkerExternalHeartbeatId("/api/board/workers/external/heartbeat") == null);

    try testing.expectEqual(RouteId.board_workers_external_register, find("/api/board/workers/external/register").?.id);
    try testing.expect(find("/api/board/workers/external/ext-1/log") == null);
    try testing.expect(find("/api/board/workers/external/") == null);
    try testing.expect(find("/api/board/workers/external") == null);
}

test "http_routes: /v1/downloads/settings is POST-only, admin-gated, and cross-origin protected" {
    const spec = find("/v1/downloads/settings") orelse return error.RouteNotFound;
    try testing.expectEqual(RouteId.downloads_settings, spec.id);
    try testing.expectEqualStrings("POST", spec.allow);
    try testing.expect(methodAllowed(spec.allow, "POST"));
    try testing.expect(!methodAllowed(spec.allow, "GET"));
    try testing.expect(spec.admin);
    try testing.expect(isAdminRoute("/v1/downloads/settings"));
    try testing.expectEqual(CrossOriginGuard.always, spec.cross_origin);
    try testing.expect(restrictsCorsPath("/v1/downloads/settings"));
}

test "board_routes: matches all exact and prefix routes identically under /board and /api/board" {
    inline for (board_routes.board_routes) |spec| {
        if (spec.kind == .exact) {
            const b = board_routes.matchBoardPath("/board" ++ spec.sub_path) orelse return error.TestUnexpectedResult;
            const a = board_routes.matchApiBoardPath("/api/board" ++ spec.sub_path) orelse return error.TestUnexpectedResult;
            try testing.expectEqual(spec.route, b.route);
            try testing.expectEqual(spec.route, a.route);
            try testing.expectEqualStrings("", b.sub_id);
        }
    }
    const ext_log = board_routes.matchBoardPath("/board/workers/external/log").?;
    try testing.expectEqual(board_routes.BoardRoute.workers_external_delete, ext_log.route);
    try testing.expectEqualStrings("log", ext_log.sub_id);

    const ext_log_hb = board_routes.matchApiBoardPath("/api/board/workers/external/log/heartbeat").?;
    try testing.expectEqual(board_routes.BoardRoute.workers_external_heartbeat, ext_log_hb.route);
    try testing.expectEqualStrings("log", ext_log_hb.sub_id);

    const ext_hb_name = board_routes.matchBoardPath("/board/workers/external/heartbeat").?;
    try testing.expectEqual(board_routes.BoardRoute.workers_external_delete, ext_hb_name.route);
    try testing.expectEqualStrings("heartbeat", ext_hb_name.sub_id);

    const reg = board_routes.matchBoardPath("/board/workers/external/register").?;
    try testing.expectEqual(board_routes.BoardRoute.workers_external_register, reg.route);

    const log_route = board_routes.matchApiBoardPath("/api/board/workers/honey-bee-2/log").?;
    try testing.expectEqual(board_routes.BoardRoute.worker_log, log_route.route);
    try testing.expectEqualStrings("honey-bee-2", log_route.sub_id);

    try testing.expect(board_routes.matchBoardPath("/board/workers/external/ext-1/log") == null);
    try testing.expect(board_routes.matchBoardPath("/board/workers/external/") == null);
    try testing.expect(board_routes.matchBoardPath("/board/workers/external") == null);
    try testing.expect(board_routes.matchBoardPath("/board/workers//log") == null);
}
