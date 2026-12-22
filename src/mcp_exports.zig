//! MCP stdio & HTTP board server C-ABI exports (`sushi_mcp_*`) compiled exclusively
//! inside `mcp.o` (`src/mcp_unit.zig`).
//!
//! Every exported signature is comptime-checked against `mcp_call.Sigs`, and
//! `sushi_mcp_entry` dispatches by `mcp_call.sigIndex` so `src/exe.zig` links `mcp.o`
//! through a single symbol while `src/engine_dylib_root.zig` omits it.
const std = @import("std");
const io_util = @import("io_util.zig");
const unit_call = @import("unit_call.zig");
const types = @import("mcp_types.zig");
const mcp_call = @import("mcp_call.zig");
const mcp_stdio = @import("mcp/stdio.zig");
const mcp_http_server = @import("mcp/http_server.zig");

const HttpMcpServerOpaque = types.HttpMcpServerOpaque;
const Config = types.Config;
const ServerHooks = types.ServerHooks;
const BoardHttpResponse = types.BoardHttpResponse;
const BoardRoute = types.BoardRoute;

pub const fns = struct {
    pub fn stdio_run(allocator: std.mem.Allocator, io: std.Io, args: []const []const u8) anyerror!void {
        return mcp_stdio.run(allocator, io_util.local(io), args);
    }

    pub fn http_start(allocator: std.mem.Allocator, io: std.Io, cfg: Config) anyerror!*HttpMcpServerOpaque {
        const ms = try mcp_http_server.HttpMcpServer.start(allocator, io_util.local(io), cfg);
        return @ptrCast(ms);
    }

    pub fn http_port(ms: *const HttpMcpServerOpaque) u16 {
        const s: *const mcp_http_server.HttpMcpServer = @ptrCast(@alignCast(ms));
        return s.port();
    }

    pub fn http_stopAndDeinit(ms: *HttpMcpServerOpaque) void {
        const s: *mcp_http_server.HttpMcpServer = @ptrCast(@alignCast(ms));
        s.stopAndDeinit();
    }

    pub fn http_setServerHooks(ms: *HttpMcpServerOpaque, hooks: ServerHooks) void {
        const s: *mcp_http_server.HttpMcpServer = @ptrCast(@alignCast(ms));
        s.setServerHooks(hooks);
    }

    pub fn http_clearServerHooks(ms: *HttpMcpServerOpaque) void {
        const s: *mcp_http_server.HttpMcpServer = @ptrCast(@alignCast(ms));
        s.clearServerHooks();
    }

    pub fn http_cancelAllWaits(ms: *HttpMcpServerOpaque) void {
        const s: *mcp_http_server.HttpMcpServer = @ptrCast(@alignCast(ms));
        s.cancelAllWaits();
    }

    pub fn http_handleBoardRoute(
        ms: *HttpMcpServerOpaque,
        allocator: std.mem.Allocator,
        route: BoardRoute,
        query: []const u8,
        body: []const u8,
        sub_id: []const u8,
        peer_fd: std.posix.socket_t,
    ) BoardHttpResponse {
        const s: *mcp_http_server.HttpMcpServer = @ptrCast(@alignCast(ms));
        return mcp_call.dispatchBoardRoute(mcp_http_server, s, allocator, route, query, body, sub_id, peer_fd);
    }
};

fn entryByIndex(idx: u32) callconv(.c) ?unit_call.Entry {
    inline for (comptime std.meta.declarations(mcp_call.Sigs), 0..) |decl_name, i| {
        if (idx == i) return @extern(unit_call.Entry, .{ .name = "sushi_mcp_" ++ decl_name });
    }
    return null;
}

pub fn exportAll() void {
    unit_call.verifySigs(mcp_call.Sigs, fns);
    unit_call.exportAll("sushi_mcp_", fns);
    @export(&entryByIndex, .{ .name = "sushi_mcp_entry", .visibility = .hidden });
}
