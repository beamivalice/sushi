//! Pure type-only leaf shared across `host_http.o` (`cli_dispatch`, `cli_serve`, `server`)
//! and `mcp.o` (`src/mcp/*`).
//!
//! Deliberately imports ZERO `src/mcp/*` files so `host_http.o` never pulls `src/mcp/*`
//! into its Zig `@import` closure.
const std = @import("std");
const err_name = @import("err_name.zig");
const fast_model = @import("fast_model.zig");
const shared_cell = @import("shared_cell.zig");

/// Type-erased handle to `*mcp/http_server.HttpMcpServer` owned by `mcp.o`.
pub const HttpMcpServerOpaque = opaque {};

/// Default suggested port when the user enables the HTTP MCP server (distinct from `sushi serve`'s 12345).
pub const DEFAULT_ENABLED_PORT: u16 = 12346;

pub const DEFAULT_COMPACT_THRESHOLD_PCT: u8 = 90;
pub const MAX_TURNS_PER_BURST: u64 = 96;

/// Runaway-thinking watchdog: single-turn thinking budget (UTF-8 bytes) for native MCP workers.
pub const default_thinking_watchdog_chars: usize = 64_000;

/// Process-wide Board setting sampled once per native worker turn (owned by `host_http.o` / `.host`).
pub const thinking_watchdog_cell = shared_cell.Shared(
    std.atomic.Value(usize),
    "board_thinking_watchdog_chars",
    .init(default_thinking_watchdog_chars),
);

pub const AccessMode = enum {
    read_only,
    full_access,

    pub fn name(self: AccessMode) []const u8 {
        return switch (self) {
            .read_only => "read_only",
            .full_access => "full_access",
        };
    }

    pub fn parse(s: []const u8) ?AccessMode {
        const trimmed = std.mem.trim(u8, s, " \t\r\n");
        if (std.mem.eql(u8, trimmed, "read_only") or std.mem.eql(u8, trimmed, "ro")) return .read_only;
        if (std.mem.eql(u8, trimmed, "full_access") or std.mem.eql(u8, trimmed, "rw")) return .full_access;
        return null;
    }

    pub fn allowsWriteTools(self: AccessMode) bool {
        return self == .full_access;
    }
};

/// Live board spawn defaults read from `server.board.*` (or fallback defaults in standalone tests).
pub const BoardSpawnDefaults = struct {
    compact_threshold_pct: u8 = DEFAULT_COMPACT_THRESHOLD_PCT,
    max_turns: u64 = MAX_TURNS_PER_BURST,
    access_mode: AccessMode = .read_only,
};

/// Result of checking loaded model residency for `POST /api/board/workers/spawn`.
pub const LoadedModelQuery = union(enum) {
    ok: struct {
        id: []const u8,
        max_context_tokens: ?u64 = null,
    },
    no_model_loaded,
    model_not_loaded,
};

pub const FastModelStatusAbi = extern struct {
    has_configured: bool = false,
    configured_len: usize = 0,
    has_active: bool = false,
    active_len: usize = 0,
    mode: u8 = 0,
};

pub const LoadedModelQueryAbi = extern struct {
    tag: u8 = 1, // 0 = ok, 1 = no_model_loaded, 2 = model_not_loaded
    id_len: usize = 0,
    has_max_context_tokens: bool = false,
    max_context_tokens: u64 = 0,
};

pub const BoardSpawnDefaultsAbi = extern struct {
    compact_threshold_pct: u8 = DEFAULT_COMPACT_THRESHOLD_PCT,
    max_turns: u64 = MAX_TURNS_PER_BURST,
    access_mode: u8 = 0, // 0 = read_only, 1 = full_access
};

pub const ResolveFastModelFn = *const fn (ctx: ?*anyopaque, primary_ptr: [*]const u8, primary_len: usize, out_ptr: [*]u8, out_cap: usize, out_len: *usize) callconv(.c) bool;
pub const FastModelStatusFn = *const fn (ctx: ?*anyopaque, cfg_ptr: [*]u8, cfg_cap: usize, active_ptr: [*]u8, active_cap: usize, out: *FastModelStatusAbi) callconv(.c) void;
pub const ResolveLoadedModelFn = *const fn (ctx: ?*anyopaque, req_ptr: ?[*]const u8, req_len: usize, out_id_ptr: [*]u8, out_id_cap: usize, out: *LoadedModelQueryAbi) callconv(.c) void;
pub const BoardDefaultsFn = *const fn (ctx: ?*anyopaque, out: *BoardSpawnDefaultsAbi) callconv(.c) void;

/// Optional host-server callbacks wired by `server.zig` once `ModelRegistry` is live (and cleared before
/// `ModelRegistry` teardown). Keeps `src/mcp/*` 100% MLX-free and host-testable.
pub const ServerHooks = struct {
    ctx: ?*anyopaque = null,
    resolve_fast_model: ?ResolveFastModelFn = null,
    fast_model_status: ?FastModelStatusFn = null,
    resolve_loaded_model: ?ResolveLoadedModelFn = null,
    board_defaults: ?BoardDefaultsFn = null,

    fn copyToOut(dst_ptr: [*]u8, dst_cap: usize, s: []const u8) ?usize {
        if (s.len > dst_cap) return null;
        if (s.len > 0 and s.ptr != dst_ptr) {
            const dst_addr = @intFromPtr(dst_ptr);
            const src_addr = @intFromPtr(s.ptr);
            if (src_addr < dst_addr) {
                std.mem.copyBackwards(u8, dst_ptr[0..s.len], s);
            } else {
                std.mem.copyForwards(u8, dst_ptr[0..s.len], s);
            }
        }
        return s.len;
    }

    pub fn wrapResolveFastModel(comptime f: fn (?*anyopaque, []const u8, []u8) ?[]const u8) ResolveFastModelFn {
        return struct {
            fn call(ctx: ?*anyopaque, primary_ptr: [*]const u8, primary_len: usize, out_ptr: [*]u8, out_cap: usize, out_len: *usize) callconv(.c) bool {
                if (f(ctx, primary_ptr[0..primary_len], out_ptr[0..out_cap])) |s| {
                    if (copyToOut(out_ptr, out_cap, s)) |n| {
                        out_len.* = n;
                        return true;
                    }
                }
                out_len.* = 0;
                return false;
            }
        }.call;
    }

    pub fn wrapFastModelStatus(comptime f: fn (?*anyopaque, []u8, []u8) fast_model.FastModelResolution) FastModelStatusFn {
        return struct {
            fn call(ctx: ?*anyopaque, cfg_ptr: [*]u8, cfg_cap: usize, active_ptr: [*]u8, active_cap: usize, out: *FastModelStatusAbi) callconv(.c) void {
                const res = f(ctx, cfg_ptr[0..cfg_cap], active_ptr[0..active_cap]);
                const cfg_len = if (res.configured) |c| copyToOut(cfg_ptr, cfg_cap, c) else null;
                const act_len = if (res.active) |a| copyToOut(active_ptr, active_cap, a) else null;
                out.* = .{
                    .has_configured = cfg_len != null,
                    .configured_len = cfg_len orelse 0,
                    .has_active = act_len != null,
                    .active_len = act_len orelse 0,
                    .mode = @intFromEnum(res.mode),
                };
            }
        }.call;
    }

    pub fn wrapResolveLoadedModel(comptime f: fn (?*anyopaque, ?[]const u8, []u8) LoadedModelQuery) ResolveLoadedModelFn {
        return struct {
            fn call(ctx: ?*anyopaque, req_ptr: ?[*]const u8, req_len: usize, out_id_ptr: [*]u8, out_id_cap: usize, out: *LoadedModelQueryAbi) callconv(.c) void {
                const req: ?[]const u8 = if (req_ptr) |p| p[0..req_len] else null;
                switch (f(ctx, req, out_id_ptr[0..out_id_cap])) {
                    .ok => |ok| if (copyToOut(out_id_ptr, out_id_cap, ok.id)) |n| {
                        out.* = .{
                            .tag = 0,
                            .id_len = n,
                            .has_max_context_tokens = ok.max_context_tokens != null,
                            .max_context_tokens = ok.max_context_tokens orelse 0,
                        };
                    } else {
                        out.* = .{ .tag = 2 };
                    },
                    .no_model_loaded => out.* = .{ .tag = 1 },
                    .model_not_loaded => out.* = .{ .tag = 2 },
                }
            }
        }.call;
    }

    pub fn wrapBoardDefaults(comptime f: fn (?*anyopaque) BoardSpawnDefaults) BoardDefaultsFn {
        return struct {
            fn call(ctx: ?*anyopaque, out: *BoardSpawnDefaultsAbi) callconv(.c) void {
                const d = f(ctx);
                out.* = .{
                    .compact_threshold_pct = d.compact_threshold_pct,
                    .max_turns = d.max_turns,
                    .access_mode = @intFromEnum(d.access_mode),
                };
            }
        }.call;
    }
};

comptime {
    err_name.assertNoRawErrors(ServerHooks);
}

pub const ResolvedKeys = struct {
    auth_key: ?[]const u8,
    upstream_api_key: ?[]const u8,
};

/// Resolves inbound MCP control-plane auth and upstream inference API keys from
/// `sushi serve`'s `--api-key` and `--admin-key` flags.
pub fn resolveServeKeys(api_key: ?[]const u8, admin_key: ?[]const u8) ResolvedKeys {
    const clean_api: ?[]const u8 = if (api_key) |k| (if (k.len > 0) k else null) else null;
    const clean_admin: ?[]const u8 = if (admin_key) |k| (if (k.len > 0) k else null) else null;
    return .{
        .auth_key = clean_admin orelse clean_api,
        .upstream_api_key = clean_api,
    };
}

pub const Config = struct {
    /// Port to bind on `127.0.0.1`. Pass `0` in tests to pick an ephemeral OS port.
    listen_port: u16 = DEFAULT_ENABLED_PORT,
    /// Upstream Sushi HTTP server URL (e.g. `http://127.0.0.1:12345`).
    sushi_url: []const u8,
    /// Optional Bearer token required on every inbound `/mcp` and `/board/*` request.
    auth_key: ?[]const u8 = null,
    /// Optional Bearer token forwarded to `sushi_url` (`/v1/*`) and worker `SUSHI_API_KEY`.
    /// Must never carry `--admin-key` so admin credentials are not exposed to worker `bash` shells.
    upstream_api_key: ?[]const u8 = null,
    /// Optional workspace root (`--mcp-root`). When null, filesystem (`chat.files`) and `fleet`/`agent_*` tools stay disabled.
    mcp_root: ?[]const u8 = null,
    /// When true (`--mcp-legacy-tools`), advertise legacy 14-tool names in `tools/list` instead of the lean 2-tool (`board` + `fleet`) surface.
    legacy_tools: bool = false,
    /// Optional server-side registry/settings hooks (or attached later via `setServerHooks`).
    server_hooks: ServerHooks = .{},
};

pub const BoardHttpResponse = struct {
    status_code: u16,
    status_line: []const u8,
    body: []const u8,
    owned: bool = false,

    pub fn deinit(self: BoardHttpResponse, allocator: std.mem.Allocator) void {
        if (self.owned) allocator.free(self.body);
    }
};

/// Unified dispatch tag collapsing all 17 `/v1/board/*` WebUI proxy routes into a single
/// cross-unit C-ABI call (`http_handleBoardRoute`).
pub const BoardRoute = enum(u8) {
    messages,
    wait,
    post,
    clear,
    namer_suggest,
    workers,
    workers_spawn,
    workers_compact,
    workers_pause,
    workers_resume,
    workers_abort,
    workers_abort_all,
    workers_delete,
    workers_max_turns,
    worker_log,
    workers_external_register,
    workers_external_heartbeat,
    workers_external_delete,
};
