//! Direct local Host Net/TLS backend used inside `host_net_tls.o`, monolithic (`-Dunits=false`),
//! and test builds. Never attached to `host_http.o`, `server_api_infer.o`, `server_api_admin.o`,
//! `host_cli_ops.o`, or `mcp.o` under `-Dunits=true` so `src/update.zig`, `src/pack_update.zig`,
//! `src/loop_download.zig`, and `src/http_client_bridge.zig` (the SOLE owners of `std.http.Client`
//! / `std.crypto.tls` + background updater/downloader threads) stay strictly private to
//! `host_net_tls.o`.
const std = @import("std");
const http_conn = @import("http_conn.zig");
const http_head = @import("http_head.zig");
const log = @import("log.zig");
const server_state = @import("server_state.zig");

pub const update = @import("update.zig");
pub const pack_update = @import("pack_update.zig");
pub const loop_download = @import("loop_download.zig");
pub const http_client_bridge = @import("http_client_bridge.zig");

/// `POST /v1/update`: `update.guard` decides. On accept the answer is 202 and the server shuts
/// down through its SIGTERM path; main then replaces the process with the updater
/// (`update.relaunchIfRequested`).
pub fn handleUpdatePost(
    allocator: std.mem.Allocator,
    stream: *http_conn.Conn,
    headers: []const u8,
    raw_path: []const u8,
    busy: bool,
) anyerror!void {
    var ebuf: [std.fs.max_path_bytes]u8 = undefined;
    var rbuf: [512]u8 = undefined;
    var vbuf: [64]u8 = undefined;
    const latest = update.availableVersion(&vbuf);
    const update_key = server_state.shared().g_admin_key orelse server_state.shared().g_api_key;
    var origin_it = http_head.fields(headers, "origin");
    const first_origin = origin_it.next();
    const single_origin: ?[]const u8 = if (origin_it.next() != null) "" else first_origin;
    const ask: update.Ask = .{
        .bind_host = server_state.shared().listen_host,
        .port = server_state.shared().listen_port,
        .peer_loopback = http_conn.peerIsLoopback(stream),
        .origin = single_origin,
        .key_set = update_key != null,
        .key_ok = if (update_key) |k| http_conn.keyMatches(k, headers, raw_path) else true,
        .busy = busy,
        .install = update.selfInstallRefusal(stream.io, &ebuf, &rbuf),
        .available = latest != null,
    };
    if (update.guard(ask)) |r| {
        log.info("[update] POST /v1/update -> {d}: {s}\n", .{ r.code, r.message });
        if (r.code == 401) return http_conn.sendUnauthorized(allocator, stream, headers);
        return http_conn.sendErrorResponse(allocator, stream, r.status, r.kind, r.message, r.code);
    }
    const cur = update.version();
    const body = try std.fmt.allocPrint(allocator, "{{\"status\":\"updating\",\"from\":\"{s}\",\"to\":\"{s}\"}}", .{ cur, latest.? });
    defer allocator.free(body);
    try http_conn.sendResponse(stream, "202 Accepted", "application/json", body);
    log.info("[update] updating {s} -> {s} from the chat page; the server restarts\n", .{ cur, latest.? });
    update.relaunch_requested.store(true, .release);
    server_state.requestShutdown();
}
