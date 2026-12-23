//! HTTP admin/diagnostic handlers moved out of `src/server.zig` into `server_api_admin.o`
//! (`/metrics`, `/metrics.json`, `/v1/cache/*`) so `host_http.o` stays free of Prometheus/JSON
//! metrics formatting, `cache_rdma.handleRequest`, and `cache_transfer` HTTP import/export bodies.
const std = @import("std");
const adaptive = @import("adaptive_serving.zig");
const http_conn = @import("http_conn.zig");
const http_head = @import("http_head.zig");
const instr = @import("metrics.zig");
const internal = @import("internal_mode.zig");
const io_util = @import("io_util.zig");
const metrics_history = @import("metrics_history.zig");
const prompt_tok_cache_mod = @import("text_chat.zig").prompt_tok_cache;
const rdma = @import("cache_rdma.zig");
const server_state = @import("server_state.zig");
const transfer = @import("cache_transfer.zig");

pub fn handleMetricsPrometheus(
    allocator: std.mem.Allocator,
    stream: *http_conn.Conn,
    prompt_stats: prompt_tok_cache_mod.StatsSnapshot,
) anyerror!void {
    if (instr.current()) |m| {
        server_state.shared().gauge_sampler.noteScrapeAndRefresh(stream.io, metrics_history.interval_ms);
        var out: std.Io.Writer.Allocating = .init(allocator);
        defer out.deinit();
        try instr.renderPrometheus(m, &out.writer);
        try prompt_stats.writePrometheus(&out.writer);
        // Quiet: don't dump the ~3 KB scrape body every 2 s at debug level.
        try http_conn.sendResponseQuiet(stream, "200 OK", "text/plain; version=0.0.4; charset=utf-8", out.written());
    } else {
        try http_conn.sendResponse(stream, "503 Service Unavailable", "text/plain", "metrics not enabled (remove --no-metrics, or POST /metrics/enable)");
    }
}

pub fn handleMetricsJson(
    allocator: std.mem.Allocator,
    stream: *http_conn.Conn,
    raw_path: []const u8,
    prompt_stats: prompt_tok_cache_mod.StatsSnapshot,
    sessions: []const instr.Session,
) anyerror!void {
    if (instr.current()) |m| {
        server_state.shared().gauge_sampler.noteScrapeAndRefresh(stream.io, metrics_history.interval_ms);
        var out: std.Io.Writer.Allocating = .init(allocator);
        defer out.deinit();
        var extra: std.Io.Writer.Allocating = .init(allocator);
        defer extra.deinit();
        try prompt_stats.writeJsonField(&extra.writer);
        if (metrics_history.sinceParam(raw_path)) |since| {
            try extra.writer.writeAll(",");
            try metrics_history.process().writeSince(stream.io, since, &extra.writer);
            try extra.writer.writeAll(",");
            try m.finished.writeSince(stream.io, since, &extra.writer);
        }
        try instr.renderJsonWith(m, sessions, extra.written(), &out.writer);
        // Quiet: dashboards poll this ~1 Hz — don't log the body.
        try http_conn.sendResponseQuiet(stream, "200 OK", "application/json", out.written());
    } else {
        try http_conn.sendErrorResponse(allocator, stream, "503 Service Unavailable", "metrics_disabled", "Metrics are off: remove --no-metrics, or POST /metrics/enable", 503);
    }
}

fn sendTransfer(a: std.mem.Allocator, stream: *http_conn.Conn, res: transfer.Response) !void {
    defer res.deinit(a);
    var headers: [160]u8 = undefined;
    try http_conn.sendResponseQuietWithHeaders(stream, internal.statusLine(res.status), res.content_type, res.body, try res.extraHeaders(&headers));
}

pub fn handleCacheTransfer(
    a: std.mem.Allocator,
    stream: *http_conn.Conn,
    head: http_conn.RequestHead,
    path: []const u8,
) anyerror!void {
    const rt = adaptive.currentPtr().* orelse return sendTransfer(a, stream, try transfer.failure(a, error.TransferDisabled));
    const svc = adaptive.service(rt);
    if (svc.key == null) return sendTransfer(a, stream, try transfer.failure(a, error.TransferDisabled));
    const auth_ok = if (head.parsed) |p|
        !p.authorization_multi and svc.authorizedHeader(p.authorization)
    else blk: {
        var auth_fields = http_head.fields(head.head(), "Authorization");
        const auth = auth_fields.next();
        break :blk auth_fields.next() == null and svc.authorizedHeader(auth);
    };
    if (!auth_ok)
        return sendTransfer(a, stream, try transfer.failure(a, error.Unauthorized));
    var req = transfer.Request.fromHead(head.head(), "") catch return sendTransfer(a, stream, try transfer.failure(a, error.BadRequest));
    const importing = std.mem.eql(u8, path, "/v1/cache/import");
    const exporting = std.mem.eql(u8, path, "/v1/cache/export");
    if (!importing and !exporting and !std.mem.startsWith(u8, path, rdma.prefix))
        return sendTransfer(a, stream, try transfer.failure(a, error.NotFound));
    const moving = importing or exporting or std.mem.eql(u8, path, rdma.prefix ++ "offer") or std.mem.eql(u8, path, rdma.prefix ++ "accept") or std.mem.eql(u8, path, rdma.prefix ++ "pull");
    if (moving and !rt.controller.enter()) return sendTransfer(a, stream, try transfer.failure(a, error.Draining));
    defer if (moving) rt.controller.leave();
    if (moving and rt.distributed.load(.acquire)) return sendTransfer(a, stream, try transfer.failure(a, error.Unavailable));
    var limit: usize = 64 * 1024;
    var lease: transfer.Lease = .{};
    defer lease.release();
    if (importing) {
        if (!std.mem.eql(u8, req.method, "POST")) return sendTransfer(a, stream, try transfer.failure(a, error.MethodNotAllowed));
        const session = req.session_key orelse return sendTransfer(a, stream, try transfer.failure(a, error.BadRequest));
        if (session.len == 0 or req.deadline_ms == 0) return sendTransfer(a, stream, try transfer.failure(a, error.BadRequest));
        const frame = (if (head.parsed) |p| p.framing() else http_head.framing(head.head())) catch return sendTransfer(a, stream, try transfer.failure(a, error.BadRequest));
        limit = switch (frame) {
            .length => |n| n,
            .chunked => return http_conn.sendResponse(stream, "411 Length Required", "application/json", "{}"),
        };
        svc.admit(@max(req.import_peak orelse 0, limit)) catch |err| return sendTransfer(a, stream, try transfer.failure(a, err));
        lease = svc.reserve(@max(head.total_read, head.header_end +| limit)) catch |err| return sendTransfer(a, stream, try transfer.failure(a, err));
        req.reserved_bytes = lease.bytes;
    }
    const raw = switch (try http_conn.readBodyWithinLimit(a, stream, head, http_conn.REQUEST_READ_LIMIT_MS, head.header_end +| limit)) {
        .request => |r| r,
        else => return,
    };
    defer a.free(raw.buf);
    req.body = raw.buf[raw.header_end..raw.end];
    const res = if (importing) try svc.handleHttpImport(a, req) else if (exporting) try svc.handleHttpExport(a, req) else try rdma.handleRequest(&rt.manager, &svc, io_util.local(rt.scheduler.io), a, req);
    try sendTransfer(a, stream, res);
}
