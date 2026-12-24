//! Cross-unit C-ABI client for `mcp.o` (`src/mcp_unit.zig`) under `-Dunits=true`.
//!
//! Deliberately imports ONLY `src/mcp_types.zig` — NEVER any file under `src/mcp/` —
//! so editing MCP protocol/board/worker code never invalidates `host_http.o`'s Zig cache.
//!
//! Under `-Dunits=true`, entry trampolines resolve through `sushi_link_mcp_entry`
//! (exported by `src/exe.zig` forwarding to `mcp.o`, and stubbed to return `null`
//! by `src/engine_dylib_root.zig` so `libsushi_engine.dylib` omits `mcp.o` while
//! sharing the exact same `host_http.o`).
//! Every signature in `Sigs` is comptime-checked against `mcp_exports.fns` via
//! `unit_call.verifySigs`.
const std = @import("std");
const split = @import("unit_split.zig");
const unit_call = @import("unit_call.zig");
const types = @import("mcp_types.zig");

pub const HttpMcpServerOpaque = types.HttpMcpServerOpaque;
pub const Config = types.Config;
pub const ServerHooks = types.ServerHooks;
pub const BoardHttpResponse = types.BoardHttpResponse;
pub const BoardRoute = types.BoardRoute;

pub const Sigs = struct {
    pub const stdio_run = fn (std.mem.Allocator, std.Io, []const []const u8) anyerror!void;
    pub const http_start = fn (std.mem.Allocator, std.Io, Config) anyerror!*HttpMcpServerOpaque;
    pub const http_port = fn (*const HttpMcpServerOpaque) u16;
    pub const http_stopAndDeinit = fn (*HttpMcpServerOpaque) void;
    pub const http_setServerHooks = fn (*HttpMcpServerOpaque, ServerHooks) void;
    pub const http_clearServerHooks = fn (*HttpMcpServerOpaque) void;
    pub const http_cancelAllWaits = fn (*HttpMcpServerOpaque) void;
    pub const http_handleBoardRoute = fn (
        *HttpMcpServerOpaque,
        std.mem.Allocator,
        BoardRoute,
        []const u8,
        []const u8,
        []const u8,
        std.posix.socket_t,
    ) BoardHttpResponse;
};

pub fn sigIndex(comptime name: []const u8) u32 {
    inline for (comptime std.meta.declarations(Sigs), 0..) |decl_name, idx| {
        if (comptime std.mem.eql(u8, decl_name, name)) return @intCast(idx);
    }
    @compileError("mcp_call.sigIndex: unknown sig " ++ name);
}

inline fn resolveEntry(comptime name: []const u8) ?unit_call.Entry {
    const abi = struct {
        extern fn sushi_link_mcp_entry(idx: u32) callconv(.c) ?unit_call.Entry;
    };
    return abi.sushi_link_mcp_entry(comptime sigIndex(name));
}

inline fn callRequired(comptime name: []const u8, args: std.meta.ArgsTuple(@field(Sigs, name))) @typeInfo(@field(Sigs, name)).@"fn".return_type.? {
    const entry = resolveEntry(name) orelse @panic("mcp unit not linked: " ++ name);
    return unit_call.callEntry(@field(Sigs, name), entry, "sushi_mcp_" ++ name, args);
}

pub fn stdioRun(allocator: std.mem.Allocator, io: std.Io, args: []const []const u8) anyerror!void {
    if (comptime split.call_mcp_extern) return callRequired("stdio_run", .{ allocator, io, args });
    return @import("module_root").mcp_backend.stdio.run(allocator, io, args);
}

pub fn httpStart(allocator: std.mem.Allocator, io: std.Io, cfg: Config) anyerror!*HttpMcpServerOpaque {
    if (comptime split.call_mcp_extern) return callRequired("http_start", .{ allocator, io, cfg });
    const ms = try @import("module_root").mcp_backend.http_server.HttpMcpServer.start(allocator, io, cfg);
    return @ptrCast(ms);
}

pub fn httpPort(ms: *const HttpMcpServerOpaque) u16 {
    if (comptime split.call_mcp_extern) return callRequired("http_port", .{ms});
    const hs = @import("module_root").mcp_backend.http_server;
    const s: *const hs.HttpMcpServer = @ptrCast(@alignCast(ms));
    return s.port();
}

pub fn httpStopAndDeinit(ms: *HttpMcpServerOpaque) void {
    if (comptime split.call_mcp_extern) {
        const entry = resolveEntry("http_stopAndDeinit") orelse return;
        return unit_call.callEntry(Sigs.http_stopAndDeinit, entry, "sushi_mcp_http_stopAndDeinit", .{ms});
    }
    const hs = @import("module_root").mcp_backend.http_server;
    const s: *hs.HttpMcpServer = @ptrCast(@alignCast(ms));
    s.stopAndDeinit();
}

pub fn httpSetServerHooks(ms: *HttpMcpServerOpaque, hooks: ServerHooks) void {
    if (comptime split.call_mcp_extern) {
        const entry = resolveEntry("http_setServerHooks") orelse return;
        return unit_call.callEntry(Sigs.http_setServerHooks, entry, "sushi_mcp_http_setServerHooks", .{ ms, hooks });
    }
    const hs = @import("module_root").mcp_backend.http_server;
    const s: *hs.HttpMcpServer = @ptrCast(@alignCast(ms));
    s.setServerHooks(hooks);
}

pub fn httpClearServerHooks(ms: *HttpMcpServerOpaque) void {
    if (comptime split.call_mcp_extern) {
        const entry = resolveEntry("http_clearServerHooks") orelse return;
        return unit_call.callEntry(Sigs.http_clearServerHooks, entry, "sushi_mcp_http_clearServerHooks", .{ms});
    }
    const hs = @import("module_root").mcp_backend.http_server;
    const s: *hs.HttpMcpServer = @ptrCast(@alignCast(ms));
    s.clearServerHooks();
}

pub fn httpCancelAllWaits(ms: *HttpMcpServerOpaque) void {
    if (comptime split.call_mcp_extern) {
        const entry = resolveEntry("http_cancelAllWaits") orelse return;
        return unit_call.callEntry(Sigs.http_cancelAllWaits, entry, "sushi_mcp_http_cancelAllWaits", .{ms});
    }
    const hs = @import("module_root").mcp_backend.http_server;
    const s: *hs.HttpMcpServer = @ptrCast(@alignCast(ms));
    s.cancelAllWaits();
}

pub fn httpHandleBoardRoute(
    ms: *HttpMcpServerOpaque,
    allocator: std.mem.Allocator,
    route: BoardRoute,
    query: []const u8,
    body: []const u8,
    sub_id: []const u8,
    peer_fd: std.posix.socket_t,
) BoardHttpResponse {
    if (comptime split.call_mcp_extern) {
        return callRequired("http_handleBoardRoute", .{ ms, allocator, route, query, body, sub_id, peer_fd });
    }
    const hs = @import("module_root").mcp_backend.http_server;
    const s: *hs.HttpMcpServer = @ptrCast(@alignCast(ms));
    return dispatchBoardRoute(hs, s, allocator, route, query, body, sub_id, peer_fd);
}

pub fn dispatchBoardRoute(
    comptime hs: type,
    ms: *hs.HttpMcpServer,
    allocator: std.mem.Allocator,
    route: BoardRoute,
    query: []const u8,
    body: []const u8,
    sub_id: []const u8,
    peer_fd: std.posix.socket_t,
) BoardHttpResponse {
    return switch (route) {
        .messages => ms.handleBoardMessages(allocator, query),
        .wait => ms.handleBoardWaitWithPeer(allocator, query, peer_fd, hs.WEBUI_MAX_WAIT_MS),
        .post => ms.handleBoardPost(allocator, body),
        .clear => ms.handleBoardClear(allocator),
        .namer_suggest => ms.handleBoardNamerSuggest(allocator),
        .workers => ms.handleBoardWorkers(allocator),
        .workers_spawn => ms.handleBoardWorkerSpawn(allocator, body),
        .workers_compact => ms.handleBoardWorkerCompact(allocator, body),
        .workers_pause => ms.handleBoardWorkerPause(allocator, body),
        .workers_resume => ms.handleBoardWorkerResume(allocator, body),
        .workers_abort => ms.handleBoardWorkerAbort(allocator, body),
        .workers_abort_all => ms.handleBoardWorkerAbortAll(allocator),
        .workers_delete => ms.handleBoardWorkerDelete(allocator, body),
        .workers_max_turns => ms.handleBoardWorkerMaxTurns(allocator, body),
        .worker_log => ms.handleBoardWorkerLog(allocator, sub_id, query),
        .workers_external_register => ms.handleBoardWorkerExternalRegister(allocator, body),
        .workers_external_heartbeat => ms.handleBoardWorkerExternalHeartbeat(allocator, sub_id, body),
        .workers_external_delete => ms.handleBoardWorkerExternalDelete(allocator, sub_id, body),
    };
}
