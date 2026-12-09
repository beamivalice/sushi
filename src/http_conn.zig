const std = @import("std");
const http = @import("http.zig");
const log = @import("log.zig");
const model_registry_mod = @import("model_registry.zig");
const update_mod = @import("update.zig");
const ModelRegistry = model_registry_mod.ModelRegistry;
const io_util = @import("io_util.zig");
const ws_mod = @import("ws.zig");
const http_head = @import("http_head.zig");
const http_routes = @import("http_routes.zig");
const ByteBudget = @import("byte_budget.zig").ByteBudget;
const nowMsMonotonic = io_util.nowMsMonotonic;
const testing = std.testing;
const server_state = @import("server_state.zig");

pub fn startListener(host: []const u8, port: u16) (error{InvalidHost} || std.Io.net.IpAddress.ListenError)!std.Io.net.Server {
    var addr = try http.bindAddress(host, port);
    const ip4 = addr.ip4;
    const rc = std.posix.system.socket(std.posix.AF.INET, std.posix.SOCK.STREAM, 0);
    switch (std.posix.errno(rc)) {
        .SUCCESS => {},
        .MFILE => return error.ProcessFdQuotaExceeded,
        .NFILE => return error.SystemFdQuotaExceeded,
        .NOMEM, .NOBUFS => return error.SystemResources,
        else => return error.Unexpected,
    }
    const fd: std.posix.socket_t = @intCast(rc);
    errdefer _ = std.posix.system.close(fd);
    if (std.posix.errno(std.posix.system.fcntl(fd, std.posix.F.SETFD, @as(usize, std.posix.FD_CLOEXEC))) != .SUCCESS) return error.Unexpected;

    const on: c_int = 1;
    if (std.posix.errno(std.posix.system.setsockopt(fd, std.posix.SOL.SOCKET, std.posix.SO.REUSEADDR, @ptrCast(&on), @sizeOf(c_int))) != .SUCCESS) return error.Unexpected;

    const sa = std.posix.sockaddr.in{
        .port = std.mem.nativeToBig(u16, ip4.port),
        .addr = @bitCast(ip4.bytes),
    };
    switch (std.posix.errno(std.posix.system.bind(fd, @ptrCast(&sa), @sizeOf(std.posix.sockaddr.in)))) {
        .SUCCESS => {},
        .ADDRINUSE => return error.AddressInUse,
        .ACCES => return error.AccessDenied,
        .ADDRNOTAVAIL => return error.AddressUnavailable,
        .AFNOSUPPORT => return error.AddressFamilyUnsupported,
        .NOMEM, .NOBUFS => return error.SystemResources,
        else => return error.Unexpected,
    }
    switch (std.posix.errno(std.posix.system.listen(fd, 128))) {
        .SUCCESS => {},
        .ADDRINUSE => return error.AddressInUse,
        else => return error.Unexpected,
    }
    var bound: std.posix.sockaddr.in = undefined;
    var bound_len: std.posix.socklen_t = @sizeOf(@TypeOf(bound));
    if (std.posix.errno(std.posix.system.getsockname(fd, @ptrCast(&bound), &bound_len)) != .SUCCESS) return error.Unexpected;
    addr.ip4.port = std.mem.bigToNative(u16, bound.port);
    return .{ .socket = .{ .handle = fd, .address = addr }, .options = {} };
}

pub fn ensurePortFree(io: std.Io, host: []const u8, port: u16) (error{InvalidHost} || std.Io.net.IpAddress.ListenError)!void {
    const addr = try http.bindAddress(host, port);
    if (addr.connect(io, .{ .mode = .stream })) |s| {
        s.close(io);
        return error.AddressInUse;
    } else |_| {}
    var probe = try startListener(host, port);
    probe.deinit(io);
}

pub fn peerIsLoopback(conn: *const Conn) bool {
    return http.ipIsLoopback(conn.stream.socket.address);
}

/// The request line decides the error envelope, HEAD body-omission, and restricted-CORS policy,
/// so it is read before the reader can answer anything (a 431, a 413, the shutdown error, or pre-registry 503).
fn noteRequestLine(stream: *Conn, head: []const u8) void {
    const line = http_head.requestLine(head);
    const path = line.target[0 .. std.mem.indexOfScalar(u8, line.target, '?') orelse line.target.len];
    stream.api = http.apiOfPath(path);
    stream.head_only = std.mem.eql(u8, line.method, "HEAD");
    stream.cors_restricted = http_routes.restrictsCorsPath(path);
}

/// Bridge that lets a Conn route OpenAI-Responses output through a WebSocket
/// transport instead of HTTP/SSE. When `Conn.ws_mode` is set, `sendResponse`
/// and `sendAnthropicEvent` send the JSON payload as a single WS text frame
/// instead of an HTTP body or SSE event line.
pub const WsBridge = struct {
    impl: *anyopaque,
    sendTextFn: *const fn (impl: *anyopaque, data: []const u8) anyerror!void,
    allocator: ?std.mem.Allocator = null,
    /// Status emitted in the most recent `response.completed`-class event,
    /// or null if no terminal event was seen.
    captured_status: ?[]u8 = null,

    pub fn sendText(self: *WsBridge, data: []const u8) !void {
        if (self.allocator) |a| {
            if (extractCompletedStatus(a, data)) |st| {
                if (self.captured_status) |old| a.free(old);
                self.captured_status = st;
            }
        }
        try self.sendTextFn(self.impl, data);
    }

    pub fn reset(self: *WsBridge) void {
        if (self.allocator) |a| {
            if (self.captured_status) |st| a.free(st);
        }
        self.captured_status = null;
    }
};

/// Pull the value of `"status":"..."` (response-level, not item-level)
/// from a `response.completed`/`.failed`/`.incomplete` payload.
fn extractCompletedStatus(allocator: std.mem.Allocator, data: []const u8) ?[]u8 {
    // Only look in completed/failed/incomplete events.
    const is_terminal = std.mem.indexOf(u8, data, "\"type\":\"response.completed\"") != null or
        std.mem.indexOf(u8, data, "\"type\":\"response.failed\"") != null or
        std.mem.indexOf(u8, data, "\"type\":\"response.incomplete\"") != null;
    if (!is_terminal) return null;
    // Status field appears after the response object; first match is fine.
    const needle = "\"status\":\"";
    const start = std.mem.indexOf(u8, data, needle) orelse return null;
    const v_start = start + needle.len;
    const v_end = std.mem.indexOfScalarPos(u8, data, v_start, '"') orelse return null;
    return allocator.dupe(u8, data[v_start..v_end]) catch null;
}

/// Tracks how long a streaming connection has been SILENT so the token loops
/// can emit a protocol-level keepalive before a client's idle-body timeout
/// fires. The mirror image of `degenerate.StallClock`: that one protects the
/// server from a wedged model, this one protects the client from a wedged-
/// looking socket.
///
/// It exists because every streaming surface buffers tokens while it might be
/// looking at a tool call or an unclosed thinking block — during a large
/// tool call (an agent one-shotting a whole file into `write_file`) the
/// handler produces no SSE output at all, sometimes for minutes. Node's
/// `fetch`/undici drops such a body after 300 s (`TypeError: terminated`).
pub const StreamHeartbeat = struct {
    /// MONOTONIC milliseconds (`io_util.nowMsMonotonic`) — an NTP step must not
    /// be able to stall the keepalive, nor spam one per token.
    last_write_ms: i64 = 0,
    interval_ms: i64 = Conn.STREAM_KEEPALIVE_MS,

    pub fn noteWrite(self: *StreamHeartbeat, now_ms: i64) void {
        self.last_write_ms = now_ms;
    }

    /// True once `interval_ms` has elapsed with no bytes handed to the socket.
    pub fn due(self: *const StreamHeartbeat, now_ms: i64) bool {
        return now_ms - self.last_write_ms >= self.interval_ms;
    }
};

/// How long a connection's write waits for the client to take a byte, as its reads are bounded: a client that stops
/// reading with its socket open fails the write, so its request is cancelled and the model it holds is released.
const SEND_LIMIT_MS: i64 = 30_000;
/// `SEND_LIMIT_MS`, which a test shortens.
pub var send_limit_ms: i64 = SEND_LIMIT_MS;

/// `std.Io.net.Stream.Writer`'s socket writer, each send bounded by `send_limit_ms` of no progress (`err` is then
/// `error.SendTimedOut`), which the kernel's `SO_SNDTIMEO` enforces.
pub const SocketWriter = struct {
    interface: std.Io.Writer,
    fd: std.posix.fd_t,
    io: std.Io,
    err: ?anyerror = null,

    fn init(fd: std.posix.fd_t, io: std.Io, buffer: []u8) SocketWriter {
        const sock_ms = @max(@as(i64, 1), @min(send_limit_ms, Conn.SHUTDOWN_POLL_MS));
        const limit: std.posix.timeval = .{ .sec = @intCast(@divTrunc(sock_ms, 1000)), .usec = @intCast(@rem(sock_ms, 1000) * 1000) };
        const rc = std.posix.system.setsockopt(fd, std.posix.SOL.SOCKET, std.posix.SO.SNDTIMEO, @ptrCast(&limit), @sizeOf(std.posix.timeval));
        const err = std.posix.errno(rc);
        if (err != .SUCCESS and err != .INVAL and err != .CONNRESET and err != .NOTCONN and err != .PIPE) {
            log.warn("[http] a connection's writes stay unbounded: SO_SNDTIMEO refused ({t})\n", .{err});
        }
        return .{ .fd = fd, .io = io, .interface = .{ .vtable = &.{ .drain = drain }, .buffer = buffer } };
    }

    fn drain(io_w: *std.Io.Writer, data: []const []const u8, splat: usize) std.Io.Writer.Error!usize {
        const w: *SocketWriter = @alignCast(@fieldParentPtr("interface", io_w));
        if (w.err != null) return error.WriteFailed;
        var iov: [16]std.posix.iovec_const = undefined;
        var n: usize = 0;
        const parts = .{ io_w.buffered(), data[0 .. data.len - 1] };
        if (parts[0].len > 0) {
            iov[n] = .{ .base = parts[0].ptr, .len = parts[0].len };
            n += 1;
        }
        for (parts[1]) |d| if (d.len > 0 and n < iov.len) {
            iov[n] = .{ .base = d.ptr, .len = d.len };
            n += 1;
        };
        const pattern = data[data.len - 1];
        if (pattern.len > 0) for (0..splat) |_| {
            if (n == iov.len) break;
            iov[n] = .{ .base = pattern.ptr, .len = pattern.len };
            n += 1;
        };
        if (n == 0) return io_w.consume(0);
        const sent = w.sendWithin(iov[0..n]) catch |e| {
            w.err = e;
            return error.WriteFailed;
        };
        return io_w.consume(sent);
    }

    /// A send that moved some bytes returns their count; one that moved none in `send_limit_ms` fails.
    fn sendWithin(w: *SocketWriter, iov: []const std.posix.iovec_const) !usize {
        const msg: std.posix.msghdr_const = .{ .name = null, .namelen = 0, .iov = iov.ptr, .iovlen = @intCast(iov.len), .control = null, .controllen = 0, .flags = 0 };
        const deadline = nowMsMonotonic(w.io) +| send_limit_ms;
        const wake = server_state.shutdownWakeReadFd();
        var fds = [_]std.posix.pollfd{
            .{ .fd = w.fd, .events = std.posix.POLL.OUT, .revents = 0 },
            .{ .fd = wake, .events = std.posix.POLL.IN, .revents = 0 },
        };
        const nfds: usize = if (wake >= 0) 2 else 1;
        while (true) {
            const rc = std.posix.system.sendmsg(w.fd, &msg, std.posix.MSG.NOSIGNAL);
            switch (std.posix.errno(rc)) {
                .SUCCESS => return @intCast(rc),
                .INTR => continue,
                .AGAIN => {
                    // The socket's own timeout is one poll slice: the send waits out its limit in slices a shutdown wakes.
                    if (server_state.shutdown_requested.load(.acquire)) return error.Shutdown;
                    const left = deadline - nowMsMonotonic(w.io);
                    if (left <= 0) return error.SendTimedOut;
                    const slice_ms = @min(left, Conn.SHUTDOWN_POLL_MS);
                    const n = std.posix.poll(fds[0..nfds], @intCast(slice_ms)) catch return error.SendTimedOut;
                    if (n > 0) {
                        if (server_state.shutdown_requested.load(.acquire)) return error.Shutdown;
                        if (nfds == 2 and fds[1].revents != 0) server_state.drainShutdownWakeIfNotRequested();
                    }
                    if (server_state.shutdown_requested.load(.acquire)) return error.Shutdown;
                    continue;
                },
                .PIPE => return error.BrokenPipe,
                .CONNRESET => return error.ConnectionResetByPeer,
                else => |e| return std.posix.unexpectedErrno(e),
            }
        }
    }
};

/// Connection wrapper bundling a TCP stream with its `Io` and per-connection
/// reader/writer buffers. Replaces `std.net.Stream` in 0.16 — methods that took
/// a bare stream now take `*Conn` so the IO interface and buffers travel together.
const ablation_mod = @import("ablation.zig");

pub const Conn = struct {
    ablation_key: ?[]const u8 = null,
    ablation_profiles: ?*const ablation_mod.Registry = null,
    ablation: ?ablation_mod.Active = null,
    ablation_selected: ?ablation_mod.Selected = null,
    session_tag: [32]u8 = @splat(0),
    stream: std.Io.net.Stream,
    io: std.Io,
    write_buf: [16 * 1024]u8,
    read_buf: [16 * 1024]u8,
    write_state: SocketWriter,
    read_state: std.Io.net.Stream.Reader,
    /// Silence tracker for the streaming keepalive. Stamped by every write
    /// path below, so it measures client-visible silence rather than "time
    /// since the last token" — a buffered tool call keeps producing tokens
    /// while emitting nothing. (`writeAllNoFlush` stamps too: every SSE emit
    /// path flushes before returning, so a stamp can't outrun the socket by
    /// more than one event.)
    heartbeat: StreamHeartbeat = .{},
    /// Non-null when this connection is bridged onto a WebSocket. Output that
    /// would otherwise be HTTP/SSE is reshaped into WS text frames at the
    /// `sendResponse` / `sendAnthropicEvent` chokepoints.
    ws_mode: ?*WsBridge = null,
    /// The API this request speaks, from its route: `sendErrorResponse` shapes every error by it.
    api: http.Api = .openai,
    /// True once this connection has written a `text/event-stream` head: past it a generation
    /// failure can only be an SSE `error` event. Set only in `sendSseHeaders`.
    sse_headers_sent: bool = false,
    /// True once this connection has written a `Transfer-Encoding: chunked` JSON array head
    /// (Gemini `:streamGenerateContent` without `?alt=sse`). Set only in `sendChunkedJsonHeaders`.
    chunked_json_stream: bool = false,
    /// True once at least one JSON array element has been written on a `chunked_json_stream`.
    chunked_json_has_items: bool = false,
    /// True once a true peer disconnect (`RST`, `EPIPE`, `POLLNVAL`, `TCPS_CLOSED`, or `AF_UNIX`
    /// peer detach) has been observed. Latched because `SO_ERROR` clears on read.
    peer_gone: bool = false,
    /// True once a clean `FIN` on an active probeable stream (SSE with comments, or chunked JSON
    /// array) has been probed to distinguish `close(fd)` (`RST`) from `shutdown(SHUT_WR)` (`ACK`).
    fin_probed: bool = false,
    /// Earliest monotonic millisecond at which `peerClosed` may emit the next FIN probe.
    /// Exponential backoff (`FIN_PROBE_INITIAL_MS` -> `STREAM_KEEPALIVE_MS`) prevents duplicate
    /// back-to-back probes while avoiding permanent blindness after a half-close or slow RST.
    fin_probe_next_ms: i64 = 0,
    fin_probe_backoff_ms: i64 = FIN_PROBE_INITIAL_MS,
    /// Whether `peerClosed` may emit a `":\n\n"` SSE comment probe on `FIN`.
    /// Disabled on Gemini `?alt=sse` because Google's `genai` SDK rejects SSE `:` comment lines.
    sse_comments_ok: bool = true,
    /// Bytes the request reader took past its request (a WebSocket frame sent with the upgrade): read before the socket.
    early: []const u8 = &.{},
    /// The request was HEAD: a response sends its head and never its body.
    head_only: bool = false,
    /// A Content-Length response ends by length and can release its socket immediately.
    length_framed: bool = false,
    /// True on origin-restricted routes (`/v1/responses/{id}`, `/v1/responses/compact`, `/v1/tools`,
    /// state-mutating endpoints): omits wildcard `Access-Control-Allow-Origin: *` headers.
    cors_restricted: bool = false,
    /// Set for one request when Qwen `high`/`max` was served as `xhigh`. The
    /// text is the log line; `effort_notice_json` is `,"effort_notice":"..."`.
    effort_notice: ?[]const u8 = null,
    effort_notice_json: ?[]const u8 = null,
    /// `<requested> -> <granted>` when the window cut this request's `max_tokens`; empty otherwise.
    max_tokens_cut: [40]u8 = undefined,
    max_tokens_cut_len: u8 = 0,
    /// Served model id for this request (`X-Sushi-Model`), borrowed for the request lifetime.
    served_model: ?[]const u8 = null,

    pub fn init(c: *Conn, stream: std.Io.net.Stream, io: std.Io) void {
        c.stream = stream;
        c.io = io;
        c.write_state = SocketWriter.init(stream.socket.handle, io, &c.write_buf);
        c.read_state = stream.reader(io, &c.read_buf);
        c.ws_mode = null;
        c.early = &.{};
        c.api = .openai;
        c.ablation_key = null;
        c.ablation_profiles = null;
        c.ablation = null;
        c.ablation_selected = null;
        c.session_tag = @splat(0);
        c.sse_headers_sent = false;
        c.chunked_json_stream = false;
        c.chunked_json_has_items = false;
        c.peer_gone = false;
        c.fin_probed = false;
        c.fin_probe_next_ms = 0;
        c.fin_probe_backoff_ms = FIN_PROBE_INITIAL_MS;
        c.sse_comments_ok = true;
        c.head_only = false;
        c.length_framed = false;
        c.cors_restricted = false;
        c.effort_notice = null;
        c.effort_notice_json = null;
        c.max_tokens_cut_len = 0;
        c.served_model = null;
        c.heartbeat = .{ .last_write_ms = nowMsMonotonic(io) };
    }

    /// True when the connection has been silent long enough that a streaming
    /// keepalive is due.
    pub fn keepaliveDue(c: *Conn) bool {
        return c.heartbeat.due(nowMsMonotonic(c.io));
    }

    pub fn nowMs(c: *const Conn) i64 {
        return nowMsMonotonic(c.io);
    }

    pub fn writer(c: *Conn) *std.Io.Writer {
        return &c.write_state.interface;
    }

    /// Only `takeReadable`, `readArrived` and `awaitReadable` reach it (lint `conn-read-unbounded`).
    fn reader(c: *Conn) *std.Io.Reader {
        return &c.read_state.interface;
    }

    pub fn writeAll(c: *Conn, data: []const u8) !void {
        c.heartbeat.noteWrite(nowMsMonotonic(c.io));
        try c.writer().writeAll(data);
        try c.writer().flush();
    }

    pub fn writeAllNoFlush(c: *Conn, data: []const u8) !void {
        c.heartbeat.noteWrite(nowMsMonotonic(c.io));
        try c.writer().writeAll(data);
    }

    pub fn flush(c: *Conn) !void {
        c.heartbeat.noteWrite(nowMsMonotonic(c.io));
        try c.writer().flush();
    }

    /// The one read of a connection: up to buf.len bytes, maybe fewer, 0 at EOF; `error.ReadStalled` when nothing came
    /// within `limit_ms` (null: no limit). It waits in `awaitReadable` first, so a shutdown ends it (`error.Shutdown`)
    /// even with bytes waiting. Bytes the reader holds come back alone: a `readVec` that wants more blocks in the
    /// socket for the rest.
    pub fn read(c: *Conn, buf: []u8, limit_ms: ?i64) !usize {
        if (!try c.awaitReadable(limit_ms)) return error.ReadStalled;
        return c.takeReadable(buf);
    }

    /// Up to buf.len of the bytes already here, whatever the shutdown flag says, without waiting: 0 when none. Bounded
    /// by `buf`, so a shutdown still learns the request line of a request that arrived.
    pub fn readArrived(c: *Conn, buf: []u8) usize {
        if (c.early.len == 0 and c.reader().bufferedLen() == 0) {
            var fds = [_]std.posix.pollfd{.{ .fd = c.stream.socket.handle, .events = std.posix.POLL.IN, .revents = 0 }};
            if ((std.posix.poll(&fds, 0) catch 0) == 0) return 0;
        }
        return c.takeReadable(buf) catch 0;
    }

    /// The early bytes or the held bytes alone, else one read of a socket seen readable.
    fn takeReadable(c: *Conn, buf: []u8) !usize {
        if (c.early.len > 0) {
            const n = @min(c.early.len, buf.len);
            @memcpy(buf[0..n], c.early[0..n]);
            c.early = c.early[n..];
            return n;
        }
        const r = c.reader();
        if (r.bufferedLen() > 0) {
            const n = @min(r.bufferedLen(), buf.len);
            @memcpy(buf[0..n], r.buffered()[0..n]);
            r.toss(n);
            return n;
        }
        var bufs: [1][]u8 = .{buf};
        return r.readVec(&bufs) catch |err| switch (err) {
            error.EndOfStream => 0,
            else => |e| e,
        };
    }

    /// How often a wait for a client's bytes looks at the shutdown flag.
    const SHUTDOWN_POLL_MS: i64 = 100;
    var awaiting_readers = std.atomic.Value(u32).init(0);

    pub fn awaitingReaders() u32 {
        return awaiting_readers.load(.acquire);
    }

    /// Waits up to `limit_ms` (null: no limit) for bytes to read; false when none came. Every read of a connection
    /// waits here, and the shutdown flag is read first: a client that keeps bytes arriving cannot hold the drain, and
    /// an idle one is let go within `SHUTDOWN_POLL_MS`. Bytes the reader already buffered count as readable.
    fn awaitReadable(c: *Conn, limit_ms: ?i64) error{Shutdown}!bool {
        if (server_state.shutdown_requested.load(.acquire)) return error.Shutdown;
        if (c.early.len > 0 or c.reader().bufferedLen() > 0) return true;
        const deadline = if (limit_ms) |ms| nowMsMonotonic(c.io) +| ms else null;
        const wake = server_state.shutdownWakeReadFd();
        var fds = [_]std.posix.pollfd{
            .{ .fd = c.stream.socket.handle, .events = std.posix.POLL.IN, .revents = 0 },
            .{ .fd = wake, .events = std.posix.POLL.IN, .revents = 0 },
        };
        const nfds: usize = if (wake >= 0) 2 else 1;
        var parked = false;
        defer if (parked) {
            _ = awaiting_readers.fetchSub(1, .acq_rel);
        };
        var slice_ms: i64 = 0;
        while (true) {
            if (slice_ms != 0 and !parked) {
                parked = true;
                _ = awaiting_readers.fetchAdd(1, .acq_rel);
            }
            const n = std.posix.poll(fds[0..nfds], @intCast(slice_ms)) catch return true;
            if (n > 0) {
                if (server_state.shutdown_requested.load(.acquire)) return error.Shutdown;
                if (fds[0].revents != 0) return true;
                if (nfds == 2 and fds[1].revents != 0) {
                    server_state.drainShutdownWakeIfNotRequested();
                    if (server_state.shutdown_requested.load(.acquire)) return error.Shutdown;
                }
            }
            if (server_state.shutdown_requested.load(.acquire)) return error.Shutdown;
            if (deadline) |d| {
                const left = d - nowMsMonotonic(c.io);
                if (left <= 0) return false;
                slice_ms = if (nfds == 2) @min(left, std.math.maxInt(i32)) else @min(left, SHUTDOWN_POLL_MS);
            } else {
                slice_ms = if (nfds == 2) -1 else SHUTDOWN_POLL_MS;
            }
        }
    }

    const CLOSE_WAIT_MS: i64 = 5 * 60 * 1000;
    /// How long a length-framed response waits for the client to close first: a client that sent bytes we never
    /// read (a refused body, a reused socket) would otherwise get a reset that can destroy the response.
    const LINGER_MS: i64 = 250;
    /// `LINGER_MS`, which a test shortens so it does not wait out the real linger.
    var linger_ms: i64 = LINGER_MS;
    var close_flushes_for_test = std.atomic.Value(u32).init(0);

    /// Keep close-delimited responses owned until the reader closes: orphaned FIN_WAIT_2
    /// sockets can expire with a reset while a slow client is still consuming the body.
    pub fn close(c: *Conn) void {
        if (c.write_state.err == null) {
            if (comptime @import("builtin").is_test) _ = close_flushes_for_test.fetchAdd(1, .acq_rel);
            c.flush() catch {};
        }
        const fd = c.stream.socket.handle;
        _ = std.posix.system.shutdown(fd, std.posix.SHUT.WR);
        const wait_ms: i64 = if (c.write_state.err != null or c.peer_gone)
            0
        else if (c.sse_headers_sent and !c.length_framed)
            CLOSE_WAIT_MS
        else if (c.length_framed or c.ws_mode != null)
            linger_ms
        else
            0;
        if (wait_ms > 0) {
            const deadline = nowMsMonotonic(c.io) + wait_ms;
            const wake = server_state.shutdownWakeReadFd();
            var fds = [_]std.posix.pollfd{
                .{ .fd = fd, .events = std.posix.POLL.IN, .revents = 0 },
                .{ .fd = wake, .events = std.posix.POLL.IN, .revents = 0 },
            };
            const nfds: usize = if (wake >= 0) 2 else 1;
            const poll_cap: i64 = if (nfds == 2) std.math.maxInt(i32) else 500;
            var sink: [256]u8 = undefined;
            while (nowMsMonotonic(c.io) < deadline and !server_state.shutdown_requested.load(.acquire)) {
                const n = std.posix.poll(fds[0..nfds], @intCast(std.math.clamp(deadline - nowMsMonotonic(c.io), 0, poll_cap))) catch break;
                if (n == 0) continue;
                if (server_state.shutdown_requested.load(.acquire)) break;
                if (nfds == 2 and fds[1].revents != 0) server_state.drainShutdownWakeIfNotRequested();
                if (fds[0].revents == 0) continue;
                // EOF or reset ends the wait; discard any pipelined request bytes.
                if (std.c.recv(fd, &sink, sink.len, std.posix.MSG.DONTWAIT) <= 0) break;
            }
        }
        c.stream.close(c.io);
    }

    /// Non-blocking probe: has the peer truly disconnected (`RST`, `EPIPE`,
    /// `POLLNVAL`, `TCPS_CLOSED`, or `AF_UNIX` peer detach)? TCP send buffers
    /// absorb hundreds of SSE writes after the client closes so `writeAll` only
    /// fails seconds late; this surfaces the disconnect promptly so a long-running
    /// decode can be cancelled before the GPU burns more cycles, WITHOUT aborting
    /// a valid half-closed client (`shutdown(SHUT_WR)`) that is still reading its
    /// response.
    ///
    /// On Darwin XNU, `poll(POLLIN)` returns `POLLIN | POLLHUP` on both
    /// `shutdown(SHUT_WR)` and `close(fd)` and leaves `POLLERR` unset even after
    /// `RST` (`SO_ERROR == ECONNRESET`). Before the server sends new payload bytes,
    /// `shutdown(SHUT_WR)` and clean `close(fd)` produce byte-identical TCP state
    /// (`TCPS_CLOSE_WAIT`, `SO_ERROR == 0`, identical `TCP_CONNECTION_INFO`), so
    /// non-streaming requests and Gemini `?alt=sse` (where `google.golang.org/genai`
    /// rejects both `:` comments and extra blank lines) cannot write a probe byte
    /// without violating framing; they rely on `SO_ERROR`, `TCP_CONNECTION_INFO`
    /// (`TCPS_CLOSED`), and `getpeername` (`AF_UNIX` `close()`). On probeable
    /// streams (SSE with comments via `":\n\n"`, or chunked JSON array via valid
    /// RFC 8259 whitespace chunk `"1\r\n \r\n"`), bounded re-probing with
    /// exponential backoff (`FIN_PROBE_INITIAL_MS` -> `STREAM_KEEPALIVE_MS`)
    /// forces a closed peer's TCP stack to reply with `RST` while a half-closed
    /// reader ACKs cleanly — without permanently latching blind after a single
    /// 1 ms probe.
    /// Idle interval (ms) between keepalive probes while a streaming
    /// request waits on its first tokens (prefill). Short enough that an
    /// abandoned prefill is noticed and cancelled quickly and that clients
    /// never hit stream-idle timeouts; tiny traffic cost.
    pub const STREAM_KEEPALIVE_MS: i64 = 5000;
    pub const FIN_PROBE_INITIAL_MS: i64 = 250;

    fn socketError(fd: std.posix.fd_t) c_int {
        var so_err: c_int = 0;
        var opt_len: std.posix.socklen_t = @sizeOf(c_int);
        if (std.c.getsockopt(fd, std.posix.SOL.SOCKET, std.posix.SO.ERROR, @ptrCast(&so_err), &opt_len) != 0) {
            return 1;
        }
        return so_err;
    }

    fn peerDetached(fd: std.posix.fd_t) bool {
        var storage: std.posix.sockaddr.storage = undefined;
        var len: std.posix.socklen_t = @sizeOf(std.posix.sockaddr.storage);
        return std.c.getpeername(fd, @ptrCast(&storage), &len) != 0;
    }

    /// Darwin XNU zero-write TCP state check (`TCP_CONNECTION_INFO`): `tcpi_state == 0`
    /// (`TCPS_CLOSED`) catches a reset socket even if `SO_ERROR` was already consumed.
    /// Returns `false` on non-TCP sockets (e.g. `AF_UNIX`, where `getsockopt` fails).
    fn tcpClosed(fd: std.posix.fd_t) bool {
        if (@import("builtin").os.tag != .macos) return false;
        const TCP_CONNECTION_INFO: c_int = 0x106;
        var info_bytes: [128]u8 = undefined;
        var opt_len: std.posix.socklen_t = @intCast(info_bytes.len);
        if (std.c.getsockopt(fd, std.posix.IPPROTO.TCP, TCP_CONNECTION_INFO, &info_bytes, &opt_len) != 0) {
            return false;
        }
        return opt_len >= 1 and info_bytes[0] == 0;
    }

    fn finProbePayload(c: *const Conn) ?[]const u8 {
        if (c.ws_mode != null) return null;
        if (c.sse_headers_sent and c.sse_comments_ok) return ":\n\n";
        if (c.chunked_json_stream) return "1\r\n \r\n";
        return null;
    }

    pub fn peerClosed(c: *Conn) bool {
        if (c.peer_gone or c.write_state.err != null) return true;
        const fd = c.stream.socket.handle;
        var fds = [_]std.posix.pollfd{.{
            .fd = fd,
            .events = std.posix.POLL.IN,
            .revents = 0,
        }};
        const n = std.posix.poll(&fds, 0) catch return false;
        if (n == 0) return false;
        const revents = fds[0].revents;
        if ((revents & std.posix.POLL.NVAL) != 0) {
            c.peer_gone = true;
            return true;
        }
        if (socketError(fd) != 0 or peerDetached(fd) or tcpClosed(fd)) {
            c.peer_gone = true;
            return true;
        }
        const eof = (revents & std.posix.POLL.HUP) != 0 or blk: {
            if ((revents & std.posix.POLL.IN) == 0) break :blk false;
            var peek_buf: [1]u8 = undefined;
            const flags: c_int = std.posix.MSG.PEEK | std.posix.MSG.DONTWAIT;
            const r = std.c.recv(fd, &peek_buf, peek_buf.len, flags);
            break :blk r == 0;
        };
        if (!eof) return false;

        // Peer sent FIN with zero socket error and peer still attached:
        // On active probeable streams, emit a framing-safe probe with bounded
        // exponential backoff so a closed peer's TCP stack replies with RST while
        // a half-closed reader (shutdown(SHUT_WR)) ACKs cleanly and a later close()
        // or delayed RST (>1 ms) is still caught.
        const probe = c.finProbePayload() orelse return false;
        const now = nowMsMonotonic(c.io);
        if (!c.fin_probed or now >= c.fin_probe_next_ms) {
            c.fin_probed = true;
            c.fin_probe_next_ms = now +| c.fin_probe_backoff_ms;
            c.fin_probe_backoff_ms = @min(c.fin_probe_backoff_ms *| 2, STREAM_KEEPALIVE_MS);
            c.writeAll(probe) catch {
                c.peer_gone = true;
                return true;
            };
            c.io.sleep(.fromMilliseconds(1), .awake) catch {};
            if (socketError(fd) != 0 or peerDetached(fd) or tcpClosed(fd)) {
                c.peer_gone = true;
                return true;
            }
        }
        return false;
    }
};

pub fn closeEmbeddedListener(io: std.Io, listener: *std.Io.net.Server, client: ?std.Thread) void {
    listener.deinit(io);
    if (client) |thread| thread.join();
}

fn headerValueSafe(value: []const u8) bool {
    const V = @Vector(16, u8);
    const sp: V = @splat(0x20);
    const del: V = @splat(0x7f);
    var i: usize = 0;
    while (i + 16 <= value.len) : (i += 16) {
        const v: V = value[i..][0..16].*;
        const lt_sp: @Vector(16, u1) = @bitCast(v < sp);
        const eq_del: @Vector(16, u1) = @bitCast(v == del);
        const bad: @Vector(16, bool) = @bitCast(lt_sp | eq_del);
        if (@reduce(.Or, bad)) return false;
    }
    while (i < value.len) : (i += 1) {
        const c = value[i];
        if (c < 0x20 or c == 0x7f) return false;
    }
    return true;
}

pub fn writeEffortNoticeHeader(stream: *Conn) !void {
    const notice = stream.effort_notice orelse return;
    if (!headerValueSafe(notice)) return;
    try stream.writeAllNoFlush("X-Sushi-Effort-Notice: ");
    try stream.writeAllNoFlush(notice);
    try stream.writeAllNoFlush("\r\nAccess-Control-Expose-Headers: X-Sushi-Effort-Notice\r\n");
}

pub fn writeMaxTokensCutHeader(stream: *Conn) !void {
    if (stream.max_tokens_cut_len == 0) return;
    try stream.writeAllNoFlush("X-Sushi-Max-Tokens-Cut: ");
    try stream.writeAllNoFlush(stream.max_tokens_cut[0..stream.max_tokens_cut_len]);
    try stream.writeAllNoFlush("\r\nAccess-Control-Expose-Headers: X-Sushi-Max-Tokens-Cut\r\n");
}

pub fn writeServedModelHeader(stream: *Conn) !void {
    const model_id = stream.served_model orelse return;
    if (model_id.len == 0 or !headerValueSafe(model_id)) return;
    try stream.writeAllNoFlush("X-Sushi-Model: ");
    try stream.writeAllNoFlush(model_id);
    try stream.writeAllNoFlush("\r\n");
    if (!stream.cors_restricted) {
        try stream.writeAllNoFlush("Access-Control-Expose-Headers: X-Sushi-Model\r\n");
    }
}

const CORS_WILDCARD_HEADERS = "Access-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: " ++ http.CORS_ALLOW_METHODS ++ "\r\nAccess-Control-Allow-Headers: " ++ http.CORS_ALLOW_HEADERS ++ "\r\n";

/// A response whose head carries `extra_headers` (complete `Name: value\r\n` lines), then closes: the 405's
/// `Allow`, a 503's `Retry-After`, or the Web UI's clickjacking headers.
pub fn sendResponseWithHeaders(stream: *Conn, status: []const u8, content_type: []const u8, body: []const u8, extra_headers: []const u8) !void {
    http.logHttpResponse(status, content_type, body);
    try sendResponseWithHeadersInner(stream, status, content_type, body, extra_headers);
}

/// Like `sendResponseWithHeaders`, without dumping the response body to the debug log
/// (for large static payloads like the embedded Web UI HTML page).
pub fn sendResponseQuietWithHeaders(stream: *Conn, status: []const u8, content_type: []const u8, body: []const u8, extra_headers: []const u8) !void {
    if (log.isDebug()) log.debug("[http] <- {s} {s} body={d}b (scrape; body not logged)\n", .{ status, content_type, body.len });
    try sendResponseWithHeadersInner(stream, status, content_type, body, extra_headers);
}

fn sendResponseWithHeadersInner(stream: *Conn, status: []const u8, content_type: []const u8, body: []const u8, extra_headers: []const u8) !void {
    if (stream.ws_mode) |bridge| {
        if (body.len > 0) try bridge.sendText(body);
        return;
    }
    const cors = if (stream.cors_restricted) "" else CORS_WILDCARD_HEADERS;
    var hdr_buf: [1024]u8 = undefined;
    const hdr = std.fmt.bufPrint(&hdr_buf, "HTTP/1.1 {s}\r\nContent-Type: {s}\r\nContent-Length: {d}\r\n{s}Connection: close\r\n{s}\r\n", .{
        status, content_type, body.len, extra_headers, cors,
    }) catch return error.Overflow;
    try stream.writeAllNoFlush(hdr);
    stream.length_framed = true;
    if (body.len > 0 and !stream.head_only) try stream.writeAll(body) else try stream.flush();
}

/// A known path asked with a method it does not answer: 405 with the `Allow` list.
pub fn sendMethodNotAllowed(allocator: std.mem.Allocator, stream: *Conn, path: []const u8, allow: []const u8) !void {
    const message = try std.fmt.allocPrint(allocator, "{s} answers {s} only", .{ path, allow });
    defer allocator.free(message);
    var allow_line: [96]u8 = undefined;
    const header = std.fmt.bufPrint(&allow_line, "Allow: {s}\r\n", .{allow}) catch "";
    try sendErrorResponseWithHeaders(allocator, stream, "405 Method Not Allowed", "invalid_request_error", message, 405, header);
}

/// The body-less answer to a HEAD request: the head a GET would send, its Content-Length included.
fn sendHeadOnly(stream: *Conn, status: []const u8, content_type: []const u8, body_len: usize) !void {
    const cors = if (stream.cors_restricted) "" else "Access-Control-Allow-Origin: *\r\n";
    var hdr_buf: [512]u8 = undefined;
    const hdr = std.fmt.bufPrint(&hdr_buf, "HTTP/1.1 {s}\r\nContent-Type: {s}\r\nContent-Length: {d}\r\nConnection: close\r\n{s}", .{ status, content_type, body_len, cors }) catch return error.Overflow;
    try stream.writeAllNoFlush(hdr);
    if (status.len > 0 and status[0] == '2') try writeServedModelHeader(stream);
    try stream.writeAllNoFlush("\r\n");
    stream.length_framed = true;
    try stream.flush();
}

pub fn sendResponse(stream: *Conn, status: []const u8, content_type: []const u8, body: []const u8) !void {
    http.logHttpResponse(status, content_type, body);
    try sendResponseFramed(stream, status, content_type, body);
}

/// Like `sendResponse` but does NOT dump the response body to the debug log —
/// only a one-line status summary. For high-frequency, self-describing bodies
/// where the full dump is pure noise: the Prometheus scrape (`/metrics`, hit
/// every couple seconds) and the panel's JSON feed (`/metrics.json`, ~1 Hz).
pub fn sendResponseQuiet(stream: *Conn, status: []const u8, content_type: []const u8, body: []const u8) !void {
    if (log.isDebug()) log.debug("[http] <- {s} {s} body={d}b (scrape; body not logged)\n", .{ status, content_type, body.len });
    try sendResponseFramed(stream, status, content_type, body);
}

pub fn sendResponseFramed(stream: *Conn, status: []const u8, content_type: []const u8, body: []const u8) !void {
    if (stream.head_only) return sendHeadOnly(stream, status, content_type, body.len);
    const extra = stream.effort_notice_json orelse "";
    const inject = extra.len > 0 and body.len > 0 and body[body.len - 1] == '}' and std.mem.indexOf(u8, body, "\"effort_notice\":") == null;
    const out_len = body.len + if (inject) extra.len else 0;
    if (stream.ws_mode) |bridge| {
        if (body.len > 0) try bridge.sendText(body);
        return;
    }

    const cors = if (stream.cors_restricted) "" else CORS_WILDCARD_HEADERS;
    var hdr_buf: [1024]u8 = undefined;
    const hdr = std.fmt.bufPrint(&hdr_buf, "HTTP/1.1 {s}\r\nContent-Type: {s}\r\nContent-Length: {d}\r\nConnection: close\r\n{s}", .{
        status,
        content_type,
        out_len,
        cors,
    }) catch return error.Overflow;
    try stream.writeAllNoFlush(hdr);
    if (status.len > 0 and status[0] == '2') {
        if (stream.ablation_selected) |sel| {
            var buf: [160]u8 = undefined;
            try stream.writeAllNoFlush(ablation_mod.headerLine(&buf, sel));
        }
        try writeServedModelHeader(stream);
    }
    try writeEffortNoticeHeader(stream);
    try writeMaxTokensCutHeader(stream);
    try stream.writeAllNoFlush("\r\n");
    stream.length_framed = true;
    if (inject) {
        try stream.writeAllNoFlush(body[0 .. body.len - 1]);
        try stream.writeAllNoFlush(extra);
        try stream.writeAll("}");
    } else if (body.len > 0) {
        try stream.writeAll(body);
    } else try stream.flush();
}

pub fn sendErrorResponse(allocator: std.mem.Allocator, stream: *Conn, status: []const u8, err_type: []const u8, message: []const u8, code: ?u32) !void {
    return sendErrorResponseWithHeaders(allocator, stream, status, err_type, message, code, "");
}

/// `sendErrorResponse` whose head also carries `extra_headers` (complete `Name: value\r\n` lines).
pub fn sendErrorResponseWithHeaders(allocator: std.mem.Allocator, stream: *Conn, status: []const u8, err_type: []const u8, message: []const u8, code: ?u32, extra_headers: []const u8) !void {
    return sendError(allocator, stream, status, .{ .openai = err_type, .anthropic = http.anthropicErrorType(http.statusCode(status)) }, message, code, extra_headers);
}

/// THE error sender: the connection picks the envelope, never the caller. On a Responses WebSocket an error is the
/// turn's terminal frame; otherwise the request's API (`Conn.api`) shapes the body.
pub fn sendError(allocator: std.mem.Allocator, stream: *Conn, status: []const u8, types: http.ErrorTypes, message: []const u8, code: ?u32, extra_headers: []const u8) !void {
    const envelope = http.ErrorEnvelope.of(status, types, message, code);
    if (stream.ws_mode) |bridge| {
        const frame = try envelope.wsFrame(allocator);
        defer allocator.free(frame);
        http.logHttpResponse(status, "application/json", frame);
        return bridge.sendText(frame);
    }
    const body = try envelope.body(allocator, stream.api);
    defer allocator.free(body);
    if (extra_headers.len == 0) return sendResponse(stream, status, "application/json", body);
    try sendResponseWithHeaders(stream, status, "application/json", body, extra_headers);
}

/// An error with Anthropic's type named; the connection (`sendError`) picks its envelope.
pub fn sendAnthropicError(allocator: std.mem.Allocator, stream: *Conn, err_type: []const u8, message: []const u8, status_code: u32) !void {
    var status_buf: [48]u8 = undefined;
    try sendError(allocator, stream, http.statusLine(&status_buf, status_code), .{ .openai = err_type, .anthropic = err_type }, message, status_code, "");
}

pub fn sendAnthropicEvent(stream: *Conn, event_name: []const u8, data: []const u8) !void {
    if (stream.ws_mode) |bridge| {
        // WS transport: emit only the JSON payload as a text frame; the
        // event name lives inside the JSON as `"type": "..."`. (Anthropic
        // events are not currently WS-bridged — only Responses.)
        try bridge.sendText(data);
        return;
    }
    http.logHttpSseEvent(event_name, data);
    try stream.writeAllNoFlush("event: ");
    try stream.writeAllNoFlush(event_name);
    try stream.writeAllNoFlush("\ndata: ");
    try stream.writeAllNoFlush(data);
    try stream.writeAllNoFlush("\n\n");
    try stream.flush();
}

/// Wrap a Responses-API streaming event payload with `sequence_number` (which
/// the OpenAI Responses streaming schema requires on every event), then send.
/// The `payload` is expected to be a JSON object string ending in `}`.
pub fn sendResponsesEvent(
    allocator: std.mem.Allocator,
    stream: *Conn,
    seq: *u64,
    event_name: []const u8,
    payload: []const u8,
) !void {
    if (payload.len < 2 or payload[0] != '{' or payload[payload.len - 1] != '}') {
        // Malformed payload — fall back to raw send (defensive; should not happen).
        try sendAnthropicEvent(stream, event_name, payload);
        return;
    }
    var num_buf: [32]u8 = undefined;
    const num_str = try std.fmt.bufPrint(&num_buf, "{d}", .{seq.*});
    seq.* += 1;
    // Detect whether the object has any existing fields (decides leading comma).
    var has_fields = false;
    for (payload[1 .. payload.len - 1]) |c| {
        if (!std.ascii.isWhitespace(c)) {
            has_fields = true;
            break;
        }
    }
    var stack_buf: [4096]u8 = undefined;
    var bfa: std.heap.BufferFirstAllocator = .init(&stack_buf, allocator);
    const tmp = bfa.allocator();
    const field = "\"sequence_number\":";
    const needed = payload.len - 1 + @as(usize, if (has_fields) 1 else 0) + field.len + num_str.len + 1;
    const out = try tmp.alloc(u8, needed);
    defer tmp.free(out);
    var pos: usize = 0;
    @memcpy(out[pos..][0 .. payload.len - 1], payload[0 .. payload.len - 1]);
    pos += payload.len - 1;
    if (has_fields) {
        out[pos] = ',';
        pos += 1;
    }
    @memcpy(out[pos..][0..field.len], field);
    pos += field.len;
    @memcpy(out[pos..][0..num_str.len], num_str);
    pos += num_str.len;
    out[pos] = '}';
    try sendAnthropicEvent(stream, event_name, out);
}

pub fn readAllFromPair(fd: std.posix.fd_t, buf: []u8) []u8 {
    var got: usize = 0;
    while (got < buf.len) {
        const n = std.c.recv(fd, buf[got..].ptr, buf.len - got, 0);
        if (n <= 0) break;
        got += @intCast(n);
    }
    return buf[0..got];
}

const ModelRoute = union(enum) { entry: []const u8, default, not_found_id, not_found_path };

/// Where a request's `model` routes. Empty or `"sushi"` selects the default model;
/// an exact registry id selects that entry; a path (`/…`, `~/…`, never `org/repo`)
/// names its own entry (`peekByPath`) or `.not_found_path`; any other non-matching
/// name returns `.not_found_id` (404 `model_not_found`) so an unknown or mis-spelled
/// model id is never silently substituted with the default pack.
pub fn routeRequestModel(registry: *ModelRegistry, id: []const u8, home: ?[]const u8) ModelRoute {
    if (id.len == 0 or std.mem.eql(u8, id, "sushi")) return .default;
    if (registry.peek(id)) |e| return .{ .entry = e.id };
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = if (std.mem.startsWith(u8, id, "~/"))
        std.fmt.bufPrint(&buf, "{s}{s}", .{ std.mem.trimEnd(u8, home orelse return .not_found_path, "/"), id[1..] }) catch return .not_found_path
    else if (std.mem.startsWith(u8, id, "/"))
        id
    else
        return .not_found_id;
    const e = registry.peekByPath(path) orelse return .not_found_path;
    return .{ .entry = e.id };
}

test "routeRequestModel: exact id or registered path routes to entry, unknown names 404" {
    const t = std.testing;
    const reg = try ModelRegistry.init(t.allocator, t.io, null, 4, 0, null);
    defer reg.deinit();
    _ = try reg.registerStub("org/good", "/m/org/good", 1);
    // The exact path wins over another pack registered under the same basename.
    _ = try reg.registerStub("good", "/elsewhere/good", 1);
    // `--model` and `/v1/load-model` register a folder under its name.
    _ = try reg.registerStub("Pack", "/x/y/Pack", 1);
    _ = try reg.registerStub("home-pack", "/Users/t/.sushi/models/home-pack", 1);
    const home: ?[]const u8 = "/Users/t";

    try t.expectEqualDeep(ModelRoute{ .entry = "org/good" }, routeRequestModel(reg, "org/good", home));
    try t.expectEqualDeep(ModelRoute{ .entry = "org/good" }, routeRequestModel(reg, "/m/org/good", home));
    try t.expectEqualDeep(ModelRoute{ .entry = "org/good" }, routeRequestModel(reg, "/m/org/good/", home));
    try t.expectEqualDeep(ModelRoute{ .entry = "Pack" }, routeRequestModel(reg, "/x/y/Pack", home));
    // A folder no entry is at names none, whatever its name: another model answering would pass for it.
    try t.expectEqualDeep(ModelRoute.not_found_path, routeRequestModel(reg, "/elsewhere/Pack", home));
    try t.expectEqualDeep(ModelRoute{ .entry = "home-pack" }, routeRequestModel(reg, "~/.sushi/models/home-pack", home));

    try t.expectEqualDeep(ModelRoute.not_found_path, routeRequestModel(reg, "/m/org/missing", home));
    try t.expectEqualDeep(ModelRoute.not_found_path, routeRequestModel(reg, "~/.sushi/models/missing", home));
    try t.expectEqualDeep(ModelRoute.not_found_path, routeRequestModel(reg, "~/.sushi/models/home-pack", null));
    try t.expectEqualDeep(ModelRoute.not_found_path, routeRequestModel(reg, "/", home));

    // Unknown plain or HF-style org/repo ids are rejected strictly rather than silently routed to default.
    try t.expectEqualDeep(ModelRoute.not_found_id, routeRequestModel(reg, "gpt-4", home));
    try t.expectEqualDeep(ModelRoute.not_found_id, routeRequestModel(reg, "org/unknown", home));
    try t.expectEqualDeep(ModelRoute.not_found_id, routeRequestModel(reg, "beamster/Pack", home));
    try t.expectEqualDeep(ModelRoute.default, routeRequestModel(reg, "sushi", home));
    try t.expectEqualDeep(ModelRoute.default, routeRequestModel(reg, "", home));
}

fn isWildcardHost(host: []const u8) bool {
    return std.mem.eql(u8, host, "0.0.0.0") or std.mem.eql(u8, host, "::") or std.mem.eql(u8, host, "[::]");
}

fn isIpv6WildcardHost(host: []const u8) bool {
    return std.mem.eql(u8, host, "::") or std.mem.eql(u8, host, "[::]");
}

/// Strict decimal port parser (`1..65535`, no leading zero, no sign/underscores).
fn parseStrictPort(s: []const u8) ?u16 {
    if (s.len == 0 or s.len > 5 or s[0] == '0') return null;
    for (s) |c| if (!std.ascii.isDigit(c)) return null;
    const p = std.fmt.parseInt(u16, s, 10) catch return null;
    return if (p == 0) null else p;
}

const LoopbackHost = enum { ipv4, localhost, ipv6 };
const LoopbackAuthority = struct { host: LoopbackHost, port: u16 };

/// Parses `127.0.0.1[:port]`, `localhost[:port]` (ASCII case-insensitive), or `[::1][:port]`.
/// Omitted port defaults to HTTP port 80; any trailing junk or invalid port returns null.
fn parseLoopbackAuthority(raw: []const u8) ?LoopbackAuthority {
    const parsed: struct { host: LoopbackHost, rest: []const u8 } = if (std.mem.startsWith(u8, raw, "[::1]"))
        .{ .host = .ipv6, .rest = raw["[::1]".len..] }
    else if (std.mem.startsWith(u8, raw, "127.0.0.1"))
        .{ .host = .ipv4, .rest = raw["127.0.0.1".len..] }
    else if (raw.len >= "localhost".len and std.ascii.eqlIgnoreCase(raw[0.."localhost".len], "localhost"))
        .{ .host = .localhost, .rest = raw["localhost".len..] }
    else
        return null;
    if (parsed.rest.len == 0) return .{ .host = parsed.host, .port = 80 };
    if (parsed.rest[0] != ':') return null;
    const port = parseStrictPort(parsed.rest[1..]) orelse return null;
    return .{ .host = parsed.host, .port = port };
}

/// True when `origin` is `http://<loopback>[:<p>]` and the single `Host` header names that exact
/// same loopback host and port (handling implicit `:80`). Allows SSH local port forwards such as
/// `ssh -L 12355:127.0.0.1:12345` while still refusing cross-port local CSRF (`Origin` port !=
/// `Host` port) and host mismatches.
fn loopbackForwardedOriginMatches(origin: []const u8, headers: []const u8) bool {
    if (!std.mem.startsWith(u8, origin, "http://")) return false;
    const origin_auth = parseLoopbackAuthority(origin["http://".len..]) orelse return false;
    var host_it = http_head.fields(headers, "host");
    const host_hdr = std.mem.trim(u8, host_it.next() orelse return false, " \t");
    if (host_it.next() != null) return false;
    const host_auth = parseLoopbackAuthority(host_hdr) orelse return false;
    return origin_auth.host == host_auth.host and origin_auth.port == host_auth.port;
}

const HostNamePort = struct { name: []const u8, port: ?u16 };

/// Parses a single non-bracketed `Host` header into its hostname and optional explicit port.
fn hostHeaderNamePort(headers: []const u8) ?HostNamePort {
    var it = http_head.fields(headers, "host");
    const raw = std.mem.trim(u8, it.next() orelse return null, " \t");
    if (it.next() != null) return null;
    if (raw.len == 0 or raw[0] == '[') return null;
    if (std.mem.indexOfScalar(u8, raw, ':')) |colon| {
        const name = raw[0..colon];
        if (name.len == 0) return null;
        const port = parseStrictPort(raw[colon + 1 ..]) orelse return null;
        return .{ .name = name, .port = port };
    }
    return .{ .name = raw, .port = null };
}

/// True when `origin` is `http://<expected_host>:<port>` (or `http://<expected_host>` when
/// `port == 80`), matching the hostname ASCII case-insensitively.
fn originMatchesHostCaseInsensitive(origin: []const u8, expected_host: []const u8, port: u16) bool {
    if (!std.mem.startsWith(u8, origin, "http://")) return false;
    const rest = origin["http://".len..];
    if (rest.len < expected_host.len) return false;
    if (!std.ascii.eqlIgnoreCase(rest[0..expected_host.len], expected_host)) return false;
    const tail = rest[expected_host.len..];
    if (tail.len == 0) return port == 80;
    if (tail[0] != ':') return false;
    const parsed_port = parseStrictPort(tail[1..]) orelse return false;
    return parsed_port == port;
}

/// Cross-origin guard with TCP peer locality and this machine's own `.local` mDNS hostname:
/// - Loopback peers (including `ssh -L <local>:127.0.0.1:<listen>`) are allowed when `Origin` is
///   `http://<loopback>[:<p>]` and `Host` names that exact same loopback host and port.
/// - On a wildcard bind (`0.0.0.0`, `::`, `[::]`), `Host` naming this machine's own `<hostname>.local`
///   (case-insensitive, port omitted or equal to `port`) matches `Origin` against that exact `.local`
///   name and `port`. Arbitrary DNS names and other `.local` hosts remain refused (DNS rebinding guard).
pub fn crossOriginRefusedForPeer(
    method: []const u8,
    path: []const u8,
    headers: []const u8,
    host: []const u8,
    port: u16,
    peer_is_loopback: bool,
    own_local_host: ?[]const u8,
) bool {
    const guarded = switch (http_routes.crossOriginGuard(path)) {
        .none => false,
        .always => true,
        .ws_upgrade => std.mem.eql(u8, method, "GET") and ws_mod.isUpgrade(headers),
    };
    if (!guarded) return false;
    const origin = http_head.value(headers, "origin") orelse return false;
    if (peer_is_loopback and loopbackForwardedOriginMatches(origin, headers)) return false;
    // A wildcard bind (`0.0.0.0`, `::`, `[::]`) has no host of its own: a page opened at any IP address the
    // server answers on, or at this machine's own `.local` mDNS hostname, is its own page. Arbitrary DNS
    // names remain refused because an external domain can be rebound to this Mac.
    if (isWildcardHost(host)) {
        if (hostHeaderIp(headers)) |ip| return !update_mod.originMatches(origin, ip, port);
        if (own_local_host) |own| {
            if (own.len > ".local".len and std.ascii.endsWithIgnoreCase(own, ".local")) {
                if (hostHeaderNamePort(headers)) |hp| {
                    if (std.ascii.eqlIgnoreCase(hp.name, own) and (hp.port == null or hp.port.? == port)) {
                        return !originMatchesHostCaseInsensitive(origin, own, port);
                    }
                }
            }
        }
        if (update_mod.originMatches(origin, "127.0.0.1", port)) return false;
        if (isIpv6WildcardHost(host) and update_mod.originMatches(origin, "[::1]", port)) return false;
        return true;
    }
    var bracket_buf: [64]u8 = undefined;
    const want = if (std.mem.indexOfScalar(u8, host, ':') != null and host[0] != '[')
        std.fmt.bufPrint(&bracket_buf, "[{s}]", .{host}) catch host
    else
        host;
    return !update_mod.originMatches(origin, want, port);
}

/// The `Host` header's host when it is an IP literal (IPv4, or bracketed IPv6), its port stripped; null otherwise.
fn hostHeaderIp(headers: []const u8) ?[]const u8 {
    const h = std.mem.trim(u8, http_head.value(headers, "host") orelse return null, " ");
    if (h.len == 0) return null;
    if (h[0] == '[') {
        const close = std.mem.indexOfScalar(u8, h, ']') orelse return null;
        if (close + 1 < h.len and h[close + 1] != ':') return null;
        for (h[1..close]) |c| if (!std.ascii.isHex(c) and c != ':' and c != '.') return null;
        return if (close > 1) h[0 .. close + 1] else null;
    }
    const name = if (std.mem.indexOfScalar(u8, h, ':')) |colon| h[0..colon] else h;
    var parts: usize = 0;
    var it = std.mem.splitScalar(u8, name, '.');
    while (it.next()) |part| : (parts += 1) {
        if (part.len == 0 or part.len > 3) return null;
        const v = std.fmt.parseInt(u16, part, 10) catch return null;
        if (v > 255) return null;
    }
    return if (parts == 4) name else null;
}

pub const allowedMethods = http_routes.allowedMethods;
pub const methodAllowed = http_routes.methodAllowed;
pub const routeExists = http_routes.routeExists;

test "allowedMethods names each route's methods, and HEAD rides GET" {
    const t = std.testing;
    try t.expectEqualStrings("GET, HEAD", allowedMethods("/health").?);
    try t.expectEqualStrings("POST", allowedMethods("/v1/chat/completions").?);
    try t.expectEqualStrings("POST", allowedMethods("/v1/models/rescan").?);
    try t.expectEqualStrings("GET, HEAD", allowedMethods("/v1/models/load-preview").?);
    try t.expectEqualStrings("GET, HEAD", allowedMethods("/v1/models/some-id").?);
    try t.expectEqualStrings("GET, HEAD, DELETE", allowedMethods("/v1/responses/resp_1").?);
    try t.expectEqualStrings("POST", allowedMethods("/v1/responses/compact").?);
    try t.expect(allowedMethods("/nope") == null);
    try t.expect(methodAllowed("GET, HEAD", "HEAD"));
    try t.expect(!methodAllowed("POST", "GET"));
    // Every served route has an Allow entry.
    for (http_routes.table) |r| if (r.match == .exact) try t.expect(allowedMethods(r.pattern) != null);
}

/// The 413 names BOTH numbers it compared (context-overflow-400 class): a
/// refusal that only names the cap reads as "this should have worked".
/// A chunked body stops at the cap, so its size is unknown (`got` null).
pub fn payloadTooLargeMessage(buf: []u8, got: ?usize, cap: usize) []const u8 {
    const mb = 1024 * 1024;
    const setting = "limit (server.max_request_mb)";
    const msg = if (got) |n|
        std.fmt.bufPrint(buf, "Request body too large: {d} MB exceeds the {d} MB " ++ setting, .{ n / mb + @intFromBool(n % mb != 0), cap / mb })
    else
        std.fmt.bufPrint(buf, "Request body too large: over the {d} MB " ++ setting, .{cap / mb});
    return msg catch "Request body too large";
}

/// Per-connection thread arguments. Heap-allocated so the spawned thread
/// owns its lifetime; freed in `handleConnectionThread` after the handler
/// returns. The accepted stream is moved into a stack-allocated `Conn`
/// inside the thread.
pub const ConnThreadArgs = struct {
    allocator: std.mem.Allocator,
    accepted_stream: std.Io.net.Stream,
    io: std.Io,
};

/// Copies the bytes already read into the request buffer; pipelined bytes past `buf.len` are dropped.
fn seedRequestBuf(buf: []u8, already_read: []const u8) usize {
    const n = @min(buf.len, already_read.len);
    @memcpy(buf[0..n], already_read[0..n]);
    return n;
}

/// One whole request, owned: its head (`buf[0..header_end]`), its complete body to `end`, then any bytes the read took
/// past it (a WebSocket frame sent with the upgrade). Built only once the body is whole, so a short body never reaches
/// the router.
pub const RawRequest = struct {
    buf: []u8,
    header_end: usize,
    end: usize,
};

/// One validated request head stored in a caller-owned `MAX_HEAD_BYTES` buffer:
/// `head()` is `buf[0..header_end]`, and `leftover()` is any body or pipelined
/// bytes already pulled into `buf[header_end..total_read]`.
pub const RequestHead = struct {
    buf: *[MAX_HEAD_BYTES]u8,
    header_end: usize,
    total_read: usize,

    pub fn head(self: RequestHead) []const u8 {
        return self.buf[0..self.header_end];
    }

    pub fn leftover(self: RequestHead) []const u8 {
        return self.buf[self.header_end..self.total_read];
    }
};

/// What reading a request head came to; only `.head` proceeds to auth and body reading.
pub const ReadHeadOutcome = union(enum) {
    head: RequestHead,
    /// Nothing came within the read limit: the connection closes bare.
    stalled,
    /// The client closed before its head ended.
    closed,
    /// The head ran past `MAX_HEAD_BYTES`: answered 431.
    head_too_large,
    /// The head failed RFC 9112 grammar validation: answered 400 and closed.
    bad_framing,
    /// A shutdown ended the read: a request whose line arrived got the shutdown error.
    shutdown,
};

/// What reading one request came to; only `.request` is routed.
pub const ReadOutcome = union(enum) {
    request: RawRequest,
    /// Nothing came within the read limit: the connection closes bare.
    stalled,
    /// The client closed before its head ended.
    closed,
    /// The client closed mid-body: what arrived is dropped, never routed (RFC 9112 §6.3).
    cut_short,
    /// The head ran past `MAX_HEAD_BYTES`: answered 431.
    head_too_large,
    /// Refused with its answer sent: a body over the cap (413), a transfer coding (501), an expectation (417), a bad
    /// chunk (400).
    refused,
    /// A body framing that is not one reading (RFC 9112 §6.3): a Content-Length not one number, Transfer-Encoding
    /// twice or beside Content-Length. Answered 400 and closed.
    bad_framing,
    /// A shutdown ended the read: a request whose line arrived got the shutdown error.
    shutdown,
};

/// The most a request head (its line and headers) may take.
pub const MAX_HEAD_BYTES = 16 * 1024;

/// How long reading a single HTTP request (or a WebSocket frame) may stall
/// before the connection is dropped.
pub const REQUEST_READ_LIMIT_MS: i64 = 30_000;

/// Decodes a `Transfer-Encoding: chunked` body one piece at a time, however the bytes arrive.
const ChunkDecoder = struct {
    state: enum { size, data, data_end, trailer, done } = .size,
    remaining: usize = 0,
    line: [80]u8 = undefined,
    line_len: usize = 0,
    /// The bytes of the size or trailer line being read, its CR included.
    line_raw: usize = 0,
    cr: bool = false,

    /// Appends the decoded bytes of `input` to `out`; returns how much of `input` it used. `budget` takes the data as
    /// payload and, as idle framing, what a chunk's minimal size line and CRLFs do not need (extensions, leading
    /// zeros) and every byte of the last chunk and its trailers.
    fn feed(d: *ChunkDecoder, a: std.mem.Allocator, out: *std.ArrayList(u8), input: []const u8, budget: *ByteBudget) (ByteBudget.Error || error{ BadChunk, OutOfMemory })!usize {
        var i: usize = 0;
        // Labeled-switch state machine (Zig 0.14): threaded direct transitions avoid
        // re-dispatching `d.state` on every byte across framing and payload boundaries.
        sw: switch (d.state) {
            .done => return i,
            .data => {
                if (i >= input.len) {
                    d.state = .data;
                    return i;
                }
                const n = @min(d.remaining, input.len - i);
                try budget.take(n, 0);
                try out.appendSlice(a, input[i..][0..n]);
                i += n;
                d.remaining -= n;
                if (d.remaining == 0) continue :sw .data_end;
                d.state = .data;
                return i;
            },
            .data_end => {
                // CRLF only (RFC 9112 §7.1): CR must be followed by LF, and LF must follow CR.
                if (!d.cr) {
                    if (i >= input.len) {
                        d.state = .data_end;
                        return i;
                    }
                    const b = input[i];
                    i += 1;
                    if (b != '\r') return error.BadChunk;
                    d.cr = true;
                }
                if (i >= input.len) {
                    d.state = .data_end;
                    return i;
                }
                const b = input[i];
                i += 1;
                if (b != '\n') return error.BadChunk;
                d.cr = false;
                continue :sw .size;
            },
            .size => {
                while (i < input.len) {
                    const b = input[i];
                    i += 1;
                    d.line_raw += 1;
                    if (d.cr) {
                        if (b != '\n') return error.BadChunk;
                        d.cr = false;
                        const text = d.line[0..d.line_len];
                        // chunk-size = 1*HEXDIG, then optional whitespace only before an extension's ';' (RFC 9112 §7.1).
                        const hex = if (std.mem.indexOfScalar(u8, text, ';')) |semi| std.mem.trimEnd(u8, text[0..semi], " \t") else text;
                        const size = http_head.digits(hex, 16) orelse return error.BadChunk;
                        // A chunk that carries data has its minimal size line and CRLFs free; the rest is idle framing.
                        const free: usize = if (size == 0) 0 else std.fmt.count("{x}", .{size}) + 2;
                        try budget.take(0, d.line_raw -| free);
                        d.line_len = 0;
                        d.line_raw = 0;
                        d.remaining = size;
                        if (size == 0) continue :sw .trailer else continue :sw .data;
                    }
                    if (b == '\r') {
                        d.cr = true;
                        continue;
                    }
                    if (b == '\n') return error.BadChunk;
                    if (d.line_len == d.line.len) return error.BadChunk;
                    d.line[d.line_len] = b;
                    d.line_len += 1;
                }
                d.state = .size;
                return i;
            },
            .trailer => {
                while (i < input.len) {
                    const b = input[i];
                    i += 1;
                    d.line_raw += 1;
                    if (d.cr) {
                        if (b != '\n') return error.BadChunk;
                        d.cr = false;
                        // Charge trailer bytes as they arrive so an unterminated trailer line cannot bypass the framing budget.
                        try budget.take(0, 1);
                        if (d.line_len == 0) {
                            d.line_raw = 0;
                            d.state = .done;
                            return i;
                        }
                        d.line_len = 0;
                        d.line_raw = 0;
                        continue;
                    }
                    try budget.take(0, 1);
                    if (b == '\r') {
                        d.cr = true;
                        continue;
                    }
                    if (b == '\n') return error.BadChunk;
                    d.line_len += 1;
                }
                d.state = .trailer;
                return i;
            },
        }
    }
};

/// Whether every `Expect` field of `head` names `100-continue` alone: the one expectation the server answers. An empty
/// list element is no expectation and is ignored (RFC 9110 §5.6.1.2).
fn expectSupported(head: []const u8) bool {
    var it = http_head.fields(head, "expect");
    while (it.next()) |v| {
        var items = std.mem.splitScalar(u8, v, ',');
        while (items.next()) |item| {
            const token = std.mem.trim(u8, item, " \t");
            if (token.len == 0) continue;
            if (!std.ascii.eqlIgnoreCase(token, "100-continue")) return false;
        }
    }
    return true;
}

/// Whether the head asks for the interim answer, `Expect: 100-continue` (the only expectation `checkExpect` lets by).
fn continueAsked(head: []const u8) bool {
    return http_head.hasToken(head, "expect", "100-continue");
}

/// Refuses an `Expect` the server does not support (417) before any body is read, whether or not the body came with
/// the head; true when the request may go on.
fn checkExpect(allocator: std.mem.Allocator, stream: *Conn, head: []const u8) !bool {
    if (expectSupported(head)) return true;
    try sendErrorResponse(allocator, stream, "417 Expectation Failed", "invalid_request_error", "Only Expect: 100-continue is supported", 417);
    return false;
}

/// Answers `Expect: 100-continue` so a client holding its body back sends it.
fn sendContinue(stream: *Conn) !void {
    try stream.writeAll("HTTP/1.1 100 Continue\r\n\r\n");
}

/// A shutdown ended a request's read: one whose request line arrived gets the shutdown error, an idle connection
/// nothing.
fn refuseAtShutdown(allocator: std.mem.Allocator, stream: *Conn, head: []const u8) !void {
    if (std.mem.indexOf(u8, head, "\r\n") == null) return;
    noteRequestLine(stream, head);
    try sendErrorResponse(allocator, stream, "503 Service Unavailable", http.shutting_down_type, http.shutting_down_message, 503);
}

/// Reads a chunked body after `head` (the request line and headers through the blank line); `leftover` is what
/// already arrived past it. The result holds the head followed by the decoded body.
fn readChunkedRequest(allocator: std.mem.Allocator, stream: *Conn, limit_ms: i64, head: []const u8, leftover: []const u8, max_request_bytes: usize) !ReadOutcome {
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(allocator);
    try out.appendSlice(allocator, head);
    var decoder: ChunkDecoder = .{};
    var budget = ByteBudget.init(max_request_bytes -| head.len);
    var buf: [8 * 1024]u8 = undefined;
    var pending = leftover;
    var asked = false;
    const body_deadline = nowMsMonotonic(stream.io) +| limit_ms;
    while (true) {
        const used = decoder.feed(allocator, &out, pending, &budget) catch |err| switch (err) {
            error.OutOfMemory => return err,
            error.TooLarge => {
                var msg_buf: [128]u8 = undefined;
                const msg = payloadTooLargeMessage(&msg_buf, null, max_request_bytes);
                log.warn("[http] 413: {s}\n", .{msg});
                try sendErrorResponse(allocator, stream, "413 Payload Too Large", "invalid_request_error", msg, 413);
                return .refused;
            },
            error.FramingOverAllowance => {
                const msg = "The chunked body's framing that carries no data (chunk extensions, padding, the last chunk and trailers) is over its 8 KiB allowance";
                log.warn("[http] 413: {s}\n", .{msg});
                try sendErrorResponse(allocator, stream, "413 Payload Too Large", "invalid_request_error", msg, 413);
                return .refused;
            },
            error.BadChunk => {
                try sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "Invalid chunked request body", 400);
                return .refused;
            },
        };
        if (decoder.state == .done) {
            const end = out.items.len;
            try out.appendSlice(allocator, pending[used..]);
            const owned = try out.toOwnedSlice(allocator);
            return .{ .request = .{ .buf = owned, .header_end = head.len, .end = end } };
        }
        if (!asked) {
            asked = true;
            // Only a head that asked for it gets the interim answer (RFC 9110 §15.2.1).
            if (continueAsked(head)) try sendContinue(stream);
        }
        const left = body_deadline -| nowMsMonotonic(stream.io);
        if (left <= 0) {
            return .stalled;
        }
        const n = stream.read(&buf, left) catch |err| {
            return switch (err) {
                error.Shutdown => {
                    try refuseAtShutdown(allocator, stream, head);
                    return .shutdown;
                },
                error.ReadStalled => .stalled,
                else => err,
            };
        };
        if (n == 0) {
            return .cut_short;
        }
        pending = buf[0..n];
    }
}

/// Phase 1 of request reading: reads and validates only the HTTP request line + headers into `hdr_buf`
/// (up to `MAX_HEAD_BYTES`, zero heap allocation for the request itself). Sets `Conn.api`, `Conn.head_only`,
/// and `Conn.cors_restricted` from the request line before any error can be sent, so callers can enforce
/// CORS preflight and API-key authentication before allocating or reading any request body.
pub fn readHeadWithin(allocator: std.mem.Allocator, stream: *Conn, hdr_buf: *[MAX_HEAD_BYTES]u8, limit_ms: i64) !ReadHeadOutcome {
    const head_deadline = nowMsMonotonic(stream.io) +| limit_ms;
    var total_read: usize = 0;
    const header_end_pos = while (total_read < hdr_buf.len) {
        const left = head_deadline -| nowMsMonotonic(stream.io);
        if (left <= 0) return .stalled;
        const n = stream.read(hdr_buf[total_read..], left) catch |err| switch (err) {
            error.Shutdown => {
                total_read += stream.readArrived(hdr_buf[total_read..]);
                try refuseAtShutdown(allocator, stream, hdr_buf[0..total_read]);
                return .shutdown;
            },
            error.ReadStalled => return .stalled,
            else => return err,
        };
        if (n == 0) return .closed;
        total_read += n;
        if (std.mem.indexOf(u8, hdr_buf[0..total_read], "\r\n\r\n")) |he| break he + 4;
    } else {
        noteRequestLine(stream, hdr_buf[0..total_read]);
        log.warn("[http] 431: a request head over {d} KB\n", .{MAX_HEAD_BYTES / 1024});
        try sendErrorResponse(allocator, stream, "431 Request Header Fields Too Large", "invalid_request_error", "The request head (its line and headers) is over the 16 KB limit", 431);
        return .head_too_large;
    };
    const head = hdr_buf[0..header_end_pos];
    noteRequestLine(stream, head);
    http_head.check(head) catch {
        try sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "The request head is malformed: a request line, a field line or a line end the HTTP/1.1 grammar does not allow", 400);
        return .bad_framing;
    };
    return .{ .head = .{ .buf = hdr_buf, .header_end = header_end_pos, .total_read = total_read } };
}

/// Phase 2 of request reading: parses body framing (`Content-Length` or `Transfer-Encoding: chunked`)
/// from a validated `req_head`, enforces `max_request_bytes`, refuses an `Expect` it does not support (417),
/// answers `Expect: 100-continue` when the body is still to come, and reads the complete request body within `limit_ms`.
pub fn readBodyWithin(allocator: std.mem.Allocator, stream: *Conn, req_head: RequestHead, limit_ms: i64) !ReadOutcome {
    return readBodyWithinLimit(allocator, stream, req_head, limit_ms, server_state.max_request_bytes.load(.monotonic));
}

pub fn readBodyWithinLimit(allocator: std.mem.Allocator, stream: *Conn, req_head: RequestHead, limit_ms: i64, max_request_bytes: usize) !ReadOutcome {
    const head = req_head.head();
    const header_end_pos = req_head.header_end;
    const total_read = req_head.total_read;
    const length = switch (http_head.framing(head) catch |err| switch (err) {
        error.BadFraming => {
            try sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "The request body's framing is ambiguous: a Content-Length that is not one number, or Transfer-Encoding twice or beside Content-Length", 400);
            return .bad_framing;
        },
        error.UnsupportedCoding => {
            try sendErrorResponse(allocator, stream, "501 Not Implemented", "invalid_request_error", "Only Transfer-Encoding: chunked is supported", 501);
            return .refused;
        },
    }) {
        .chunked => {
            if (header_end_pos > max_request_bytes) {
                var msg_buf: [128]u8 = undefined;
                const msg = payloadTooLargeMessage(&msg_buf, header_end_pos, max_request_bytes);
                log.warn("[http] 413: {s}\n", .{msg});
                try sendErrorResponse(allocator, stream, "413 Payload Too Large", "invalid_request_error", msg, 413);
                return .refused;
            }
            if (!try checkExpect(allocator, stream, head)) return .refused;
            return readChunkedRequest(allocator, stream, limit_ms, head, req_head.leftover(), max_request_bytes);
        },
        .length => |n| n,
    };
    const total_size = header_end_pos +| length;
    if (total_size > max_request_bytes) {
        var msg_buf: [128]u8 = undefined;
        const msg = payloadTooLargeMessage(&msg_buf, total_size, max_request_bytes);
        log.warn("[http] 413: {s}\n", .{msg});
        try sendErrorResponse(allocator, stream, "413 Payload Too Large", "invalid_request_error", msg, 413);
        return .refused;
    }
    // An expectation the server does not support is refused whether or not the body came with the head.
    if (!try checkExpect(allocator, stream, head)) return .refused;

    const buf = try allocator.alloc(u8, @max(total_size, total_read));
    var whole = false;
    defer if (!whole) allocator.free(buf);
    var got = seedRequestBuf(buf, req_head.buf[0..total_read]);
    if (got < total_size and continueAsked(head)) try sendContinue(stream);
    const body_deadline = nowMsMonotonic(stream.io) +| limit_ms;
    while (got < total_size) {
        const left = body_deadline -| nowMsMonotonic(stream.io);
        if (left <= 0) return .stalled;
        const n = stream.read(buf[got..total_size], left) catch |err| switch (err) {
            error.Shutdown => {
                try refuseAtShutdown(allocator, stream, head);
                return .shutdown;
            },
            error.ReadStalled => return .stalled,
            else => return err,
        };
        if (n == 0) return .cut_short;
        got += n;
    }
    whole = true;
    return .{ .request = .{ .buf = buf, .header_end = header_end_pos, .end = total_size } };
}

/// Reads one request: the head (up to `MAX_HEAD_BYTES`), then its `Content-Length` or chunked body, whole. Sets
/// `Conn.api` from the head before it can send anything, so every error of the request takes its API's envelope.
pub fn readRequestWithin(allocator: std.mem.Allocator, stream: *Conn, limit_ms: i64) !ReadOutcome {
    var hdr_buf: [MAX_HEAD_BYTES]u8 = undefined;
    const req_head = switch (try readHeadWithin(allocator, stream, &hdr_buf, limit_ms)) {
        .head => |h| h,
        .stalled => return .stalled,
        .closed => return .closed,
        .head_too_large => return .head_too_large,
        .bad_framing => return .bad_framing,
        .shutdown => return .shutdown,
    };
    return readBodyWithin(allocator, stream, req_head, limit_ms);
}

pub const isStatusRoute = http_routes.isStatusRoute;
pub const isTextGenRoute = http_routes.isTextGenRoute;

/// The one place a `text/event-stream` response head is written. Past this call a generation
/// failure is an SSE `error` event; before it the stream answers like its non-streaming twin.
pub fn sendSseHeaders(stream: *Conn, kind: []const u8, allow_headers: []const u8) !void {
    try stream.writeAllNoFlush("HTTP/1.1 200 OK\r\n" ++
        "Content-Type: text/event-stream\r\n" ++
        "Cache-Control: no-cache\r\n" ++
        "Connection: close\r\n");
    if (!stream.cors_restricted) {
        try stream.writeAllNoFlush("Access-Control-Allow-Origin: *\r\n" ++
            "Access-Control-Allow-Methods: " ++ http.CORS_ALLOW_METHODS ++ "\r\n" ++
            "Access-Control-Allow-Headers: ");
        try stream.writeAllNoFlush(allow_headers);
        try stream.writeAllNoFlush("\r\n");
    }
    if (stream.ablation_selected) |sel| {
        var buf: [160]u8 = undefined;
        try stream.writeAllNoFlush(ablation_mod.headerLine(&buf, sel));
    }
    try writeServedModelHeader(stream);
    try writeEffortNoticeHeader(stream);
    try writeMaxTokensCutHeader(stream);
    try stream.writeAll("\r\n");
    stream.sse_headers_sent = true;
    logHttpStreamStart(kind);
}

/// Write a `Transfer-Encoding: chunked` `application/json` response head for incremental JSON
/// array streaming (Gemini `:streamGenerateContent` without `?alt=sse`).
pub fn sendChunkedJsonHeaders(stream: *Conn, kind: []const u8, allow_headers: []const u8) !void {
    try stream.writeAllNoFlush("HTTP/1.1 200 OK\r\n" ++
        "Content-Type: application/json\r\n" ++
        "Cache-Control: no-cache\r\n" ++
        "Transfer-Encoding: chunked\r\n" ++
        "Connection: close\r\n");
    if (!stream.cors_restricted) {
        try stream.writeAllNoFlush("Access-Control-Allow-Origin: *\r\n" ++
            "Access-Control-Allow-Methods: " ++ http.CORS_ALLOW_METHODS ++ "\r\n" ++
            "Access-Control-Allow-Headers: ");
        try stream.writeAllNoFlush(allow_headers);
        try stream.writeAllNoFlush("\r\n");
    }
    if (stream.ablation_selected) |sel| {
        var buf: [160]u8 = undefined;
        try stream.writeAllNoFlush(ablation_mod.headerLine(&buf, sel));
    }
    try writeServedModelHeader(stream);
    try writeEffortNoticeHeader(stream);
    try writeMaxTokensCutHeader(stream);
    try stream.writeAll("\r\n");
    stream.chunked_json_stream = true;
    if (log.isDebug()) log.debug("[http] <- 200 OK application/json chunked ({s})\n", .{kind});
}

/// Write one HTTP/1.1 chunked-transfer frame and flush it immediately.
pub fn writeHttpChunk(stream: *Conn, data: []const u8) !void {
    if (data.len == 0) return;
    var len_buf: [24]u8 = undefined;
    const hdr = std.fmt.bufPrint(&len_buf, "{x}\r\n", .{data.len}) catch return error.Overflow;
    try stream.writeAllNoFlush(hdr);
    try stream.writeAllNoFlush(data);
    try stream.writeAll("\r\n");
}

/// Write a two-part HTTP/1.1 chunked-transfer frame (`prefix ++ data`) in a single chunk without allocating.
pub fn writeHttpChunk2(stream: *Conn, prefix: []const u8, data: []const u8) !void {
    const total = prefix.len + data.len;
    if (total == 0) return;
    var len_buf: [24]u8 = undefined;
    const hdr = std.fmt.bufPrint(&len_buf, "{x}\r\n", .{total}) catch return error.Overflow;
    try stream.writeAllNoFlush(hdr);
    if (prefix.len > 0) try stream.writeAllNoFlush(prefix);
    if (data.len > 0) try stream.writeAllNoFlush(data);
    try stream.writeAll("\r\n");
}

/// Terminate an HTTP/1.1 chunked-transfer body (`0\r\n\r\n`).
pub fn finishHttpChunked(stream: *Conn) !void {
    stream.length_framed = true;
    try stream.writeAll("0\r\n\r\n");
}

fn logHttpStreamStart(kind: []const u8) void {
    if (!log.isDebug()) return;
    log.debug("[http] <- 200 OK text/event-stream ({s})\n", .{kind});
}

/// Whether the API-key auth gate covers this peer at all: a key must be set,
/// and the peer must be non-loopback — unless `--api-key-strict` removed the
/// loopback exemption. Pure so the truth table is hermetically testable.
pub fn apiKeyGateApplies(key_set: bool, strict: bool, peer_loopback: bool) bool {
    return key_set and (!peer_loopback or strict);
}

test "apiKeyGateApplies: strict removes exactly the loopback exemption" {
    // No key: fully open regardless of strictness or peer.
    try std.testing.expect(!apiKeyGateApplies(false, false, true));
    try std.testing.expect(!apiKeyGateApplies(false, true, false));
    // Key, default: loopback exempt, network gated.
    try std.testing.expect(!apiKeyGateApplies(true, false, true));
    try std.testing.expect(apiKeyGateApplies(true, false, false));
    // Key, strict: everyone gated.
    try std.testing.expect(apiKeyGateApplies(true, true, true));
    try std.testing.expect(apiKeyGateApplies(true, true, false));
}

/// Constant-time equality — avoids a timing oracle on the API key.
fn constTimeEql(a: []const u8, b: []const u8) bool {
    if (a.len != b.len) return false;
    var diff: u8 = 0;
    for (a, b) |x, y| diff |= x ^ y;
    return diff == 0;
}

/// Extract a query-string parameter from the RAW (un-stripped) request path,
/// decoding percent-escapes (`%XX`) and `+` in parameter names,
/// e.g. `queryParamValue("/metrics?api%5Fkey=abc", "api_key") == "abc"`.
fn queryParamValue(raw_path: []const u8, name: []const u8) ?[]const u8 {
    const qpos = std.mem.indexOfScalar(u8, raw_path, '?') orelse return null;
    var it = std.mem.splitScalar(u8, raw_path[qpos + 1 ..], '&');
    while (it.next()) |pair| {
        const eq = std.mem.indexOfScalar(u8, pair, '=') orelse continue;
        if (http.queryNameEql(pair[0..eq], name)) return pair[eq + 1 ..];
    }
    return null;
}

/// True if an `Authorization: Basic base64(user:pass)` value carries the key as
/// its password (browser index/metrics pages send this after the Basic prompt).
/// A user-only entry (no colon) matching the key is also accepted.
fn basicAuthMatches(enc: []const u8, key: []const u8) bool {
    var dbuf: [1024]u8 = undefined;
    const dec_len = std.base64.standard.Decoder.calcSizeForSlice(enc) catch return false;
    if (dec_len > dbuf.len) return false;
    std.base64.standard.Decoder.decode(dbuf[0..dec_len], enc) catch return false;
    const creds = dbuf[0..dec_len];
    const pass = if (std.mem.indexOfScalar(u8, creds, ':')) |c| creds[c + 1 ..] else creds;
    return constTimeEql(pass, key);
}

/// True if the request carries `expected` in any supported credential slot (constant-time compare):
/// `Authorization: Bearer <key>`, HTTP Basic (key as the password), `x-api-key: <key>` (Anthropic),
/// `x-goog-api-key: <key>` (Gemini), and `?api_key=` / `?key=`.
pub fn keyMatches(expected: []const u8, raw_headers: []const u8, raw_path: []const u8) bool {
    if (http_head.value(raw_headers, "authorization")) |auth| {
        if (std.ascii.startsWithIgnoreCase(auth, "Bearer ")) {
            if (constTimeEql(std.mem.trim(u8, auth["Bearer ".len..], " \t"), expected)) return true;
        } else if (std.ascii.startsWithIgnoreCase(auth, "Basic ")) {
            if (basicAuthMatches(std.mem.trim(u8, auth["Basic ".len..], " \t"), expected)) return true;
        }
    }
    if (http_head.value(raw_headers, "x-api-key")) |xk| {
        if (constTimeEql(xk, expected)) return true;
    }
    if (http_head.value(raw_headers, "x-goog-api-key")) |gk| {
        if (constTimeEql(gk, expected)) return true;
    }
    if (queryParamValue(raw_path, "api_key")) |q| {
        if (constTimeEql(q, expected)) return true;
    }
    if (queryParamValue(raw_path, "key")) |q| {
        if (constTimeEql(q, expected)) return true;
    }
    return false;
}

/// Pure request-level authorization decision across `--api-key`, `--admin-key`, `--api-key-strict`,
/// peer locality, route exemption, and admin-route classification:
/// - Exempt GET/HEAD routes with no body (`/health`, Web UI HTML pages) stay open.
/// - Loopback peers are exempt unless `strict` (`--api-key-strict`) is set.
/// - Admin routes require `admin_key` when set, else `api_key` when set, else open.
/// - Non-admin (inference/read-only) routes require `api_key` (or `admin_key`) when `api_key` is
///   set, and stay open when only `admin_key` is set (keyless LAN inference).
pub fn requestAuthorized(
    api_key: ?[]const u8,
    admin_key: ?[]const u8,
    strict: bool,
    peer_loopback: bool,
    exempt_get_no_body: bool,
    is_admin: bool,
    raw_headers: []const u8,
    raw_path: []const u8,
) bool {
    if (exempt_get_no_body) return true;
    if (peer_loopback and !strict) return true;
    if (is_admin) {
        if (admin_key) |ak| return keyMatches(ak, raw_headers, raw_path);
        if (api_key) |k| return keyMatches(k, raw_headers, raw_path);
        return true;
    }
    if (api_key) |k| {
        if (keyMatches(k, raw_headers, raw_path)) return true;
        if (admin_key) |ak| return keyMatches(ak, raw_headers, raw_path);
        return false;
    }
    return true;
}

/// A 401 with a Basic-auth challenge, so browsers prompt for the key on the index and metrics pages; API clients
/// read the error envelope of the request's API.
pub fn sendUnauthorized(allocator: std.mem.Allocator, stream: *Conn) !void {
    try sendErrorResponseWithHeaders(allocator, stream, "401 Unauthorized", "authentication_error", "missing or invalid API key", 401, "WWW-Authenticate: Basic realm=\"sushi\"\r\n");
}

test "requestAuthorized accepts Bearer, x-api-key, Basic, and query param" {
    // Bearer
    try std.testing.expect(requestAuthorized("s3cret", null, false, false, false, false, "Authorization: Bearer s3cret\r\n", "/v1/chat/completions"));
    // x-api-key (Anthropic)
    try std.testing.expect(requestAuthorized("s3cret", null, false, false, false, false, "x-api-key: s3cret\r\n", "/v1/messages"));
    // x-goog-api-key (Gemini)
    try std.testing.expect(requestAuthorized("s3cret", null, false, false, false, false, "x-goog-api-key: s3cret\r\n", "/v1beta/models/m:generateContent"));
    try std.testing.expect(requestAuthorized("s3cret", null, false, false, false, false, "X-Goog-Api-Key: s3cret\r\n", "/v1beta/models/m:streamGenerateContent?alt=sse"));
    // Basic — base64("user:s3cret") = "dXNlcjpzM2NyZXQ="
    try std.testing.expect(requestAuthorized("s3cret", null, false, false, false, false, "Authorization: Basic dXNlcjpzM2NyZXQ=\r\n", "/"));
    // Query param (browser fallback), including percent-encoded parameter names
    try std.testing.expect(requestAuthorized("s3cret", null, false, false, false, false, "", "/metrics.json?api_key=s3cret"));
    try std.testing.expect(requestAuthorized("s3cret", null, false, false, false, false, "", "/metrics?key=s3cret"));
    try std.testing.expectEqualStrings("s3cret", queryParamValue("/metrics?api%5Fkey=s3cret", "api_key").?);
    try std.testing.expectEqualStrings("s3cret", queryParamValue("/metrics?%6bey=s3cret", "key").?);
    try std.testing.expect(requestAuthorized("s3cret", null, false, false, false, false, "", "/metrics.json?api%5Fkey=s3cret"));
    try std.testing.expect(requestAuthorized("s3cret", null, false, false, false, false, "", "/metrics?%6bey=s3cret"));
    try std.testing.expect(!requestAuthorized("s3cret", null, false, false, false, false, "", "/metrics.json?api%5Fkey=wrong"));

    // Wrong / missing key is rejected
    try std.testing.expect(!requestAuthorized("s3cret", null, false, false, false, false, "Authorization: Bearer wrong\r\n", "/"));
    try std.testing.expect(!requestAuthorized("s3cret", null, false, false, false, false, "x-api-key: nope\r\n", "/"));
    try std.testing.expect(!requestAuthorized("s3cret", null, false, false, false, false, "x-goog-api-key: nope\r\n", "/v1beta/models/m:generateContent"));
    // RFC 7235: the auth scheme is case-insensitive.
    try std.testing.expect(requestAuthorized("s3cret", null, false, false, false, false, "authorization: bearer s3cret\r\n", "/v1/models"));
    try std.testing.expect(requestAuthorized("s3cret", null, false, false, false, false, "Authorization: BASIC dXNlcjpzM2NyZXQ=\r\n", "/"));
    try std.testing.expect(!requestAuthorized("s3cret", null, false, false, false, false, "", "/v1/models"));

    // No key configured ⇒ always authorized (open mode)
    try std.testing.expect(requestAuthorized(null, null, false, false, false, false, "", "/v1/chat/completions"));
}

test "requestAuthorized: --admin-key gates admin routes while keeping LAN inference keyless" {
    const t = std.testing;
    // 1. --admin-key only (no --api-key): inference open, admin gated on non-loopback.
    try t.expect(requestAuthorized(null, "adm-secret", false, false, false, false, "", "/v1/chat/completions"));
    try t.expect(requestAuthorized(null, "adm-secret", false, false, false, false, "", "/v1/models"));
    try t.expect(requestAuthorized(null, "adm-secret", false, false, false, false, "", "/props"));
    try t.expect(!requestAuthorized(null, "adm-secret", false, false, false, true, "", "/v1/settings"));
    try t.expect(!requestAuthorized(null, "adm-secret", false, false, false, true, "Authorization: Bearer wrong\r\n", "/v1/downloads"));
    try t.expect(requestAuthorized(null, "adm-secret", false, false, false, true, "Authorization: Bearer adm-secret\r\n", "/v1/downloads"));
    try t.expect(requestAuthorized(null, "adm-secret", false, false, false, true, "x-api-key: adm-secret\r\n", "/v1/models/loop/download"));
    try t.expect(requestAuthorized(null, "adm-secret", false, false, false, true, "", "/v1/settings?api_key=adm-secret"));
    // Loopback exempt unless --api-key-strict is set.
    try t.expect(requestAuthorized(null, "adm-secret", false, true, false, true, "", "/v1/settings"));
    try t.expect(!requestAuthorized(null, "adm-secret", true, true, false, true, "", "/v1/settings"));
    try t.expect(requestAuthorized(null, "adm-secret", true, true, false, true, "Authorization: Bearer adm-secret\r\n", "/v1/settings"));
    // Under --api-key-strict with --admin-key only, inference still stays keyless.
    try t.expect(requestAuthorized(null, "adm-secret", true, true, false, false, "", "/v1/chat/completions"));

    // 2. Both --api-key and --admin-key: inference accepts either; admin requires --admin-key only.
    try t.expect(!requestAuthorized("inf-key", "adm-key", false, false, false, false, "", "/v1/chat/completions"));
    try t.expect(requestAuthorized("inf-key", "adm-key", false, false, false, false, "Authorization: Bearer inf-key\r\n", "/v1/chat/completions"));
    try t.expect(requestAuthorized("inf-key", "adm-key", false, false, false, false, "Authorization: Bearer adm-key\r\n", "/v1/chat/completions"));
    try t.expect(!requestAuthorized("inf-key", "adm-key", false, false, false, true, "", "/v1/load-model"));
    try t.expect(!requestAuthorized("inf-key", "adm-key", false, false, false, true, "Authorization: Bearer inf-key\r\n", "/v1/load-model"));
    try t.expect(requestAuthorized("inf-key", "adm-key", false, false, false, true, "Authorization: Bearer adm-key\r\n", "/v1/load-model"));

    // 3. Exempt GET/HEAD with no body stays open regardless of keys or strictness.
    try t.expect(requestAuthorized("inf-key", "adm-key", true, false, true, false, "", "/health"));
    try t.expect(requestAuthorized("inf-key", "adm-key", true, false, true, false, "", "/settings"));
}

test "routeExists answers endpoint existence without consulting the model" {
    // Whether a path EXISTS has nothing to do with which models are loaded, but
    // model resolution runs ahead of dispatch — so on a headless boot (`--serve
    // --model-dir`, no `--model`, how the app always launches) an unknown path
    // never reached the 404 branch and came back 503 "No default model
    // configured". Any client that maps endpoints by probing them then concludes
    // the server implements EVERYTHING (llmprobe: "server answers unknown paths
    // with HTTP 503" → every surface scored absent, live 2026-07-25).
    try std.testing.expect(routeExists("/v1/chat/completions"));
    try std.testing.expect(!routeExists("/v1/embeddings")); // not served: an unknown path
    try std.testing.expect(routeExists("/health"));
    try std.testing.expect(routeExists("/downloads") and routeExists("/v1/downloads") and routeExists("/v1/downloads/cancel"));
    // `/v1/responses/{id}` is served by prefix, not by an exact literal.
    try std.testing.expect(routeExists("/v1/responses/resp_abc123"));
    try std.testing.expect(routeExists("/v1/responses/compact"));

    try std.testing.expect(!routeExists("/v1/__llmprobe_no_such_endpoint__"));
    try std.testing.expect(!routeExists("/v1/audio/transcriptions")); // real OpenAI route we don't serve
    try std.testing.expect(!routeExists("/v1/images/generations")); // media generation left this build
    try std.testing.expect(!routeExists("/nope"));
    try std.testing.expect(!routeExists(""));
}

const WsConnT = ws_mod.WsConn(Conn);

test "Conn.peerClosed: alive socket returns false, closed peer returns true" {
    // Create a connected socket pair (AF_UNIX SOCK_STREAM via socketpair).
    var sv: [2]std.posix.fd_t = undefined;
    const AF_UNIX: c_uint = 1;
    const SOCK_STREAM: c_uint = 1;
    const rc = std.c.socketpair(AF_UNIX, SOCK_STREAM, 0, &sv);
    try testing.expect(rc == 0);

    const server_fd = sv[0];
    const client_fd = sv[1];

    var conn: Conn = undefined;
    Conn.init(&conn, .{ .socket = .{ .handle = server_fd, .address = undefined } }, testing.io);

    // Healthy connection: no data pending, no FIN → peerClosed returns false.
    try testing.expect(!conn.peerClosed());

    // Client closes its side → server should observe FIN/HUP.
    _ = std.c.close(client_fd);

    // socketpair() returns connected sockets in the kernel; close-of-peer
    // is observable immediately on the other side without delay.
    const closed = conn.peerClosed();
    _ = std.c.close(server_fd);
    try testing.expect(closed);
    try testing.expect(conn.peer_gone);
}

fn tcpLoopbackPairForTest() !struct { server_fd: std.posix.fd_t, client_fd: std.posix.fd_t } {
    var listener = try startListener("127.0.0.1", 0);
    defer listener.deinit(testing.io);
    const client_stream = try listener.socket.address.connect(testing.io, .{ .mode = .stream });
    const client_fd = client_stream.socket.handle;
    errdefer _ = std.c.close(client_fd);
    const accepted = std.c.accept(listener.socket.handle, null, null);
    if (accepted < 0) return error.AcceptFailed;
    return .{ .server_fd = accepted, .client_fd = client_fd };
}

fn waitUntilReadableForTest(fd: std.posix.fd_t, timeout_ms: i32) bool {
    var fds = [_]std.posix.pollfd{.{ .fd = fd, .events = std.posix.POLL.IN, .revents = 0 }};
    return (std.posix.poll(&fds, timeout_ms) catch 0) > 0;
}

test "M-34: Conn.peerClosed distinguishes AF_UNIX shutdown(SHUT_WR) from close()" {
    // 1. Non-streaming half-close stays open (peerClosed == false), then full close returns true.
    {
        var sv: [2]std.posix.fd_t = undefined;
        try testing.expect(std.c.socketpair(std.posix.AF.UNIX, std.posix.SOCK.STREAM, 0, &sv) == 0);
        defer _ = std.c.close(sv[0]);
        var client_open = true;
        defer if (client_open) {
            _ = std.c.close(sv[1]);
        };

        var conn: Conn = undefined;
        Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, testing.io);
        _ = std.posix.system.shutdown(sv[1], std.posix.SHUT.WR);
        try testing.expect(!conn.peerClosed());
        try testing.expect(!conn.peerClosed());

        // Server can still deliver a full response to the half-closed client.
        try conn.writeAll("ok");
        var buf: [8]u8 = undefined;
        const n = std.c.recv(sv[1], &buf, buf.len, 0);
        try testing.expectEqual(@as(isize, 2), n);
        try testing.expectEqualStrings("ok", buf[0..2]);

        _ = std.c.close(sv[1]);
        client_open = false;
        try testing.expect(conn.peerClosed());
        try testing.expect(conn.peer_gone);
    }

    // 2. Gemini SSE (sse_comments_ok == false) never emits ":\n\n" on AF_UNIX shutdown(SHUT_WR).
    {
        var sv: [2]std.posix.fd_t = undefined;
        try testing.expect(std.c.socketpair(std.posix.AF.UNIX, std.posix.SOCK.STREAM, 0, &sv) == 0);
        defer _ = std.c.close(sv[1]);

        var conn: Conn = undefined;
        Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, testing.io);
        conn.sse_headers_sent = true;
        conn.sse_comments_ok = false;
        _ = std.posix.system.shutdown(sv[1], std.posix.SHUT.WR);
        try testing.expect(!conn.peerClosed());
        try testing.expect(!conn.fin_probed);
        _ = std.c.close(sv[0]);

        var buf: [16]u8 = undefined;
        try testing.expectEqual(@as(usize, 0), readAllFromPair(sv[1], &buf).len);
    }
}

test "M-34: Conn.peerClosed on AF_INET TCP distinguishes shutdown(SHUT_WR) from close(fd) and RST" {
    // 1. Non-streaming TCP shutdown(SHUT_WR): peerClosed returns false and response delivers cleanly.
    {
        const pair = try tcpLoopbackPairForTest();
        defer _ = std.c.close(pair.server_fd);
        defer _ = std.c.close(pair.client_fd);

        var conn: Conn = undefined;
        Conn.init(&conn, .{ .socket = .{ .handle = pair.server_fd, .address = .{ .ip4 = .loopback(0) } } }, testing.io);
        _ = std.posix.system.shutdown(pair.client_fd, std.posix.SHUT.WR);
        try testing.expect(waitUntilReadableForTest(pair.server_fd, 1000));

        try testing.expect(!conn.peerClosed());
        try testing.expect(!conn.peer_gone);
        try conn.writeAll("{\"ok\":true}");

        var buf: [64]u8 = undefined;
        const n = std.c.recv(pair.client_fd, &buf, buf.len, 0);
        try testing.expectEqual(@as(isize, 11), n);
        try testing.expectEqualStrings("{\"ok\":true}", buf[0..11]);
    }

    // 2. Non-streaming TCP RST (SO_LINGER={1,0}): peerClosed returns true and latches peer_gone.
    {
        const pair = try tcpLoopbackPairForTest();
        defer _ = std.c.close(pair.server_fd);

        var conn: Conn = undefined;
        Conn.init(&conn, .{ .socket = .{ .handle = pair.server_fd, .address = .{ .ip4 = .loopback(0) } } }, testing.io);
        const Linger = extern struct { l_onoff: c_int, l_linger: c_int };
        const linger: Linger = .{ .l_onoff = 1, .l_linger = 0 };
        _ = std.c.setsockopt(pair.client_fd, std.posix.SOL.SOCKET, std.posix.SO.LINGER, @ptrCast(&linger), @sizeOf(Linger));
        _ = std.c.close(pair.client_fd);
        try testing.expect(waitUntilReadableForTest(pair.server_fd, 1000));

        try testing.expect(conn.peerClosed());
        try testing.expect(conn.peer_gone);
        // Must remain latched true on subsequent calls even though SO_ERROR clears on read.
        try testing.expect(conn.peerClosed());
    }

    // 3. SSE TCP shutdown(SHUT_WR): one-shot ":\n\n" probe is ACKed, peerClosed stays false, data flows.
    {
        const pair = try tcpLoopbackPairForTest();
        defer _ = std.c.close(pair.server_fd);
        defer _ = std.c.close(pair.client_fd);

        var conn: Conn = undefined;
        Conn.init(&conn, .{ .socket = .{ .handle = pair.server_fd, .address = .{ .ip4 = .loopback(0) } } }, testing.io);
        conn.sse_headers_sent = true;
        _ = std.posix.system.shutdown(pair.client_fd, std.posix.SHUT.WR);
        try testing.expect(waitUntilReadableForTest(pair.server_fd, 1000));

        try testing.expect(!conn.peerClosed());
        try testing.expect(conn.fin_probed);
        try testing.expect(!conn.peer_gone);
        // Second call must not emit a duplicate probe.
        try testing.expect(!conn.peerClosed());

        try conn.writeAll("data: ok\n\n");
        var buf: [64]u8 = undefined;
        var got: usize = 0;
        while (got < ":\n\ndata: ok\n\n".len) {
            const n = std.c.recv(pair.client_fd, buf[got..].ptr, buf.len - got, 0);
            try testing.expect(n > 0);
            got += @intCast(n);
        }
        try testing.expectEqualStrings(":\n\ndata: ok\n\n", buf[0..got]);
    }

    // 4. SSE TCP clean close(fd): one-shot ":\n\n" probe triggers RST and detects disconnect on call 1.
    {
        const pair = try tcpLoopbackPairForTest();
        defer _ = std.c.close(pair.server_fd);

        var conn: Conn = undefined;
        Conn.init(&conn, .{ .socket = .{ .handle = pair.server_fd, .address = .{ .ip4 = .loopback(0) } } }, testing.io);
        conn.sse_headers_sent = true;
        _ = std.c.close(pair.client_fd);
        try testing.expect(waitUntilReadableForTest(pair.server_fd, 1000));

        try testing.expect(conn.peerClosed());
        try testing.expect(conn.fin_probed);
        try testing.expect(conn.peer_gone);
    }

    // 5. Gemini SSE (sse_comments_ok == false) TCP shutdown(SHUT_WR): never writes ":\n\n".
    {
        const pair = try tcpLoopbackPairForTest();
        defer _ = std.c.close(pair.client_fd);

        var conn: Conn = undefined;
        Conn.init(&conn, .{ .socket = .{ .handle = pair.server_fd, .address = .{ .ip4 = .loopback(0) } } }, testing.io);
        conn.sse_headers_sent = true;
        conn.sse_comments_ok = false;
        _ = std.posix.system.shutdown(pair.client_fd, std.posix.SHUT.WR);
        try testing.expect(waitUntilReadableForTest(pair.server_fd, 1000));

        try testing.expect(!conn.peerClosed());
        try testing.expect(!conn.fin_probed);
        try conn.writeAll("data: {}\n\n");
        _ = std.c.close(pair.server_fd);

        var buf: [64]u8 = undefined;
        const got = readAllFromPair(pair.client_fd, &buf);
        try testing.expectEqualStrings("data: {}\n\n", got);
    }

    // 6. D2-01: SSE FIN probe uses bounded backoff rather than latching permanently: a half-closed
    //    client that later closes its fd is caught on the next probe window.
    {
        const pair = try tcpLoopbackPairForTest();
        defer _ = std.c.close(pair.server_fd);

        var conn: Conn = undefined;
        Conn.init(&conn, .{ .socket = .{ .handle = pair.server_fd, .address = .{ .ip4 = .loopback(0) } } }, testing.io);
        conn.sse_headers_sent = true;
        _ = std.posix.system.shutdown(pair.client_fd, std.posix.SHUT.WR);
        try testing.expect(waitUntilReadableForTest(pair.server_fd, 1000));

        // First probe is ACKed by the half-closed reader; immediate repeat does not re-probe.
        try testing.expect(!conn.peerClosed());
        try testing.expect(conn.fin_probed);
        const first_next = conn.fin_probe_next_ms;
        try testing.expect(!conn.peerClosed());
        try testing.expectEqual(first_next, conn.fin_probe_next_ms);

        // Drain the first probe, then close the client socket completely.
        var drain: [16]u8 = undefined;
        try testing.expectEqual(@as(isize, 3), std.c.recv(pair.client_fd, &drain, drain.len, 0));
        _ = std.c.close(pair.client_fd);

        // Simulate elapsed backoff window: re-probe elicits RST and catches the close.
        conn.fin_probe_next_ms = nowMsMonotonic(testing.io);
        try testing.expect(conn.peerClosed());
        try testing.expect(conn.peer_gone);
    }

    // 7. D2-01 + D2-02: chunked JSON array stream probes FIN with valid JSON whitespace ("1\r\n \r\n").
    {
        const pair = try tcpLoopbackPairForTest();
        defer _ = std.c.close(pair.server_fd);
        defer _ = std.c.close(pair.client_fd);

        var conn: Conn = undefined;
        Conn.init(&conn, .{ .socket = .{ .handle = pair.server_fd, .address = .{ .ip4 = .loopback(0) } } }, testing.io);
        conn.chunked_json_stream = true;
        _ = std.posix.system.shutdown(pair.client_fd, std.posix.SHUT.WR);
        try testing.expect(waitUntilReadableForTest(pair.server_fd, 1000));

        try testing.expect(!conn.peerClosed());
        try testing.expect(conn.fin_probed);
        try testing.expect(!conn.peer_gone);
        var buf: [32]u8 = undefined;
        const n = std.c.recv(pair.client_fd, &buf, buf.len, 0);
        try testing.expectEqual(@as(isize, "1\r\n \r\n".len), n);
        try testing.expectEqualStrings("1\r\n \r\n", buf[0..@intCast(n)]);
    }
    {
        const pair = try tcpLoopbackPairForTest();
        defer _ = std.c.close(pair.server_fd);

        var conn: Conn = undefined;
        Conn.init(&conn, .{ .socket = .{ .handle = pair.server_fd, .address = .{ .ip4 = .loopback(0) } } }, testing.io);
        conn.chunked_json_stream = true;
        _ = std.c.close(pair.client_fd);
        try testing.expect(waitUntilReadableForTest(pair.server_fd, 1000));

        try testing.expect(conn.peerClosed());
        try testing.expect(conn.fin_probed);
        try testing.expect(conn.peer_gone);
    }

    // 8. D2-01: Darwin TCP_CONNECTION_INFO (TCPS_CLOSED) detects RST even if SO_ERROR was already cleared.
    if (@import("builtin").os.tag == .macos) {
        const pair = try tcpLoopbackPairForTest();
        defer _ = std.c.close(pair.server_fd);

        var conn: Conn = undefined;
        Conn.init(&conn, .{ .socket = .{ .handle = pair.server_fd, .address = .{ .ip4 = .loopback(0) } } }, testing.io);
        const Linger = extern struct { l_onoff: c_int, l_linger: c_int };
        const linger: Linger = .{ .l_onoff = 1, .l_linger = 0 };
        _ = std.c.setsockopt(pair.client_fd, std.posix.SOL.SOCKET, std.posix.SO.LINGER, @ptrCast(&linger), @sizeOf(Linger));
        _ = std.c.close(pair.client_fd);
        try testing.expect(waitUntilReadableForTest(pair.server_fd, 1000));

        // Consume and clear SO_ERROR before calling peerClosed().
        _ = Conn.socketError(pair.server_fd);
        try testing.expectEqual(@as(c_int, 0), Conn.socketError(pair.server_fd));
        try testing.expect(conn.peerClosed());
        try testing.expect(conn.peer_gone);
    }
}

/// Runs `Conn.close` after one response, with a peer that stays connected, and checks whether it
/// held the socket (`close_delimited`) or returned at once.
fn expectCloseWaitsForPeer(close_delimited: bool, stop_server: bool) !void {
    Conn.linger_ms = 20;
    defer Conn.linger_ms = Conn.LINGER_MS;
    const was_shutdown = server_state.shutdown_requested.swap(false, .acq_rel);
    defer {
        server_state.shutdown_requested.store(was_shutdown, .release);
        server_state.drainShutdownWakeIfNotRequested();
    }
    server_state.drainShutdownWakeIfNotRequested();
    var sv: [2]std.posix.fd_t = undefined;
    const AF_UNIX: c_uint = 1;
    const SOCK_STREAM: c_uint = 1;
    try testing.expect(std.c.socketpair(AF_UNIX, SOCK_STREAM, 0, &sv) == 0);

    var conn: Conn = undefined;
    Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, testing.io);
    const tail: []const u8 = if (close_delimited) "data: [DONE]\n\n" else "{}";
    if (close_delimited) {
        try sendSseHeaders(&conn, "test", http.SSE_ALLOW_HEADERS_DEFAULT);
        try conn.writeAll(tail);
    } else {
        try sendResponseFramed(&conn, "200 OK", "application/json", tail);
    }

    var closed = std.atomic.Value(bool).init(false);
    const closer = try std.Thread.spawn(.{}, struct {
        fn run(c: *Conn, done: *std.atomic.Value(bool)) void {
            c.close();
            done.store(true, .release);
        }
    }.run, .{ &conn, &closed });
    var client_open = true;
    defer closer.join();
    defer if (client_open) {
        _ = std.c.close(sv[1]);
    };

    // The reader gets the whole response and then EOF ...
    var buf: [2048]u8 = undefined;
    var got: usize = 0;
    while (got < buf.len) {
        const n = std.c.recv(sv[1], &buf[got], buf.len - got, 0);
        if (n <= 0) break;
        got += @intCast(n);
    }
    try testing.expect(std.mem.endsWith(u8, buf[0..got], tail));

    // ... a Content-Length body lingers only briefly, and only a close-delimited body keeps the server's end
    // open, so the kernel cannot reset a lagging reader. The held socket is watched for twice the linger; the
    // lingering one is given up to a second (the 5-minute close wait is what it must not take).
    var waited: u32 = 0;
    const watch_ms: u32 = if (close_delimited) @intCast(2 * Conn.linger_ms) else 1000;
    while (!closed.load(.acquire) and waited < watch_ms) : (waited += 1) {
        std.Io.sleep(testing.io, .fromMilliseconds(1), .real) catch {};
    }
    try testing.expectEqual(!close_delimited, closed.load(.acquire));

    if (stop_server) {
        server_state.shutdown_requested.store(true, .release);
        server_state.wakeShutdown();
        // A stray byte wakes the close's poll when no wake pipe is open yet.
        _ = std.c.send(sv[1], "x", 1, 0);
    } else {
        _ = std.c.close(sv[1]);
        client_open = false;
    }
    waited = 0;
    while (!closed.load(.acquire) and waited < 3000) : (waited += 1) {
        std.Io.sleep(testing.io, .fromMilliseconds(1), .real) catch {};
    }
    try testing.expect(closed.load(.acquire));
}

test "Conn.close keeps the socket until the peer hangs up, after a close-delimited body" {
    try expectCloseWaitsForPeer(true, false);
}

test "Conn.close lingers only briefly for the peer after a Content-Length response" {
    try expectCloseWaitsForPeer(false, false);
}

test "Conn.close stops waiting when the server shuts down" {
    try expectCloseWaitsForPeer(true, true);
}

/// A connection on one end of a socket pair, for a test that reads what a stream writes: silence grows by `advance`
/// (a fake clock for `keepaliveDue`), and `read` returns the bytes written since the last read.
pub const TestWire = struct {
    conn: Conn,
    peer: std.posix.fd_t,
    far: std.posix.fd_t,

    /// In place: the connection holds its own address.
    pub fn init(self: *TestWire) !void {
        var sv: [2]std.posix.fd_t = undefined;
        if (std.c.socketpair(1, 1, 0, &sv) != 0) return error.SocketPairFailed;
        self.peer = sv[1];
        self.far = sv[0];
        Conn.init(&self.conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, std.testing.io);
    }

    pub fn deinit(self: *TestWire) void {
        _ = std.c.close(self.far);
        _ = std.c.close(self.peer);
    }

    /// `ms` more of silence: the last write moves back.
    pub fn advance(self: *TestWire, ms: i64) void {
        self.conn.heartbeat.last_write_ms -= ms;
    }

    pub fn read(self: *TestWire, buf: []u8) []u8 {
        const n = std.c.recv(self.peer, buf.ptr, buf.len, std.c.MSG.DONTWAIT);
        return buf[0..if (n > 0) @intCast(n) else 0];
    }
};

test "StreamHeartbeat: a write resets the deadline, silence expires it" {
    var hb = StreamHeartbeat{ .last_write_ms = 1_000, .interval_ms = 5_000 };

    // Silent, but not yet for a full interval.
    try testing.expect(!hb.due(1_000));
    try testing.expect(!hb.due(5_999));
    // Exactly the interval is due (the client's clock is not ours to trust).
    try testing.expect(hb.due(6_000));
    try testing.expect(hb.due(60_000));

    // Any byte written to the socket pushes the deadline out.
    hb.noteWrite(60_000);
    try testing.expect(!hb.due(60_001));
    try testing.expect(hb.due(65_000));
}

test "StreamHeartbeat: buffered tokens do NOT reset the deadline" {
    // The regression this guards: the old code beat only when NO token was
    // available (`.idle`). A tool call buffers tokens continuously while
    // writing nothing, so token arrival must not be mistaken for liveness —
    // only `noteWrite` (bytes on the socket) counts.
    var hb = StreamHeartbeat{ .last_write_ms = 0, .interval_ms = 5_000 };
    var now: i64 = 0;
    // 300 tokens arrive over 30s. Not one is written out (buffered tool call).
    var i: usize = 0;
    while (i < 300) : (i += 1) now += 100;
    try testing.expectEqual(@as(i64, 30_000), now);
    try testing.expect(hb.due(now));
}

test "effort notice rides the response header and does not replace the answer" {
    var sv: [2]std.posix.fd_t = undefined;
    try std.testing.expect(std.c.socketpair(1, 1, 0, &sv) == 0);
    defer _ = std.c.close(sv[1]);
    var conn: Conn = undefined;
    Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, std.testing.io);
    const notice = "Qwen3.8-Flash-Next has no `high` effort; served at `xhigh`";
    conn.effort_notice = notice;
    conn.effort_notice_json = ",\"effort_notice\":\"Qwen3.8-Flash-Next has no `high` effort; served at `xhigh`\"";
    try sendResponseFramed(&conn, "200 OK", "application/json", "{\"content\":\"page summary\"}");
    conn.close();
    var buf: [2048]u8 = undefined;
    var got: usize = 0;
    while (got < buf.len) {
        const n = std.c.recv(sv[1], buf[got..].ptr, buf.len - got, 0);
        if (n <= 0) break;
        got += @intCast(n);
    }
    const raw = buf[0..got];
    try std.testing.expect(std.mem.indexOf(u8, raw, "X-Sushi-Effort-Notice: " ++ notice ++ "\r\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, raw, "Access-Control-Expose-Headers: X-Sushi-Effort-Notice\r\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, raw, "\"content\":\"page summary\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, raw, "\"effort_notice\":\"" ++ notice ++ "\"") != null);
}

test "served model rides X-Sushi-Model on 2xx JSON/SSE/chunked responses and rejects unsafe header bytes" {
    // 1. 200 JSON response carries X-Sushi-Model + CORS expose header.
    {
        var sv: [2]std.posix.fd_t = undefined;
        try std.testing.expect(std.c.socketpair(1, 1, 0, &sv) == 0);
        defer _ = std.c.close(sv[1]);
        var conn: Conn = undefined;
        Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, std.testing.io);
        conn.served_model = "Qwen4-35B-A3B-Sushi-STQ-4bpw";
        try sendResponseFramed(&conn, "200 OK", "application/json", "{\"ok\":true}");
        var buf: [2048]u8 = undefined;
        const raw = try rawResponseFor(&conn, sv[1], &buf);
        try std.testing.expect(std.mem.indexOf(u8, raw, "X-Sushi-Model: Qwen4-35B-A3B-Sushi-STQ-4bpw\r\n") != null);
        try std.testing.expect(std.mem.indexOf(u8, raw, "Access-Control-Expose-Headers: X-Sushi-Model\r\n") != null);
    }
    // 2. SSE headers carry X-Sushi-Model.
    {
        var sv: [2]std.posix.fd_t = undefined;
        try std.testing.expect(std.c.socketpair(1, 1, 0, &sv) == 0);
        defer _ = std.c.close(sv[1]);
        var conn: Conn = undefined;
        Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, std.testing.io);
        conn.served_model = "DeepSeek-V4.1-Flash";
        try sendSseHeaders(&conn, "chat", http.CORS_ALLOW_HEADERS);
        var buf: [2048]u8 = undefined;
        const raw = try rawResponseFor(&conn, sv[1], &buf);
        try std.testing.expect(std.mem.indexOf(u8, raw, "X-Sushi-Model: DeepSeek-V4.1-Flash\r\n") != null);
        try std.testing.expect(std.mem.indexOf(u8, raw, "Access-Control-Expose-Headers: X-Sushi-Model\r\n") != null);
    }
    // 3. Chunked JSON headers carry X-Sushi-Model.
    {
        var sv: [2]std.posix.fd_t = undefined;
        try std.testing.expect(std.c.socketpair(1, 1, 0, &sv) == 0);
        defer _ = std.c.close(sv[1]);
        var conn: Conn = undefined;
        Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, std.testing.io);
        conn.served_model = "Qwen4-35B";
        try sendChunkedJsonHeaders(&conn, "gemini", http.CORS_ALLOW_HEADERS);
        var buf: [2048]u8 = undefined;
        const raw = try rawResponseFor(&conn, sv[1], &buf);
        try std.testing.expect(std.mem.indexOf(u8, raw, "X-Sushi-Model: Qwen4-35B\r\n") != null);
        try std.testing.expect(std.mem.indexOf(u8, raw, "Access-Control-Expose-Headers: X-Sushi-Model\r\n") != null);
    }
    // 4. Non-2xx status and control characters never emit X-Sushi-Model.
    {
        var sv: [2]std.posix.fd_t = undefined;
        try std.testing.expect(std.c.socketpair(1, 1, 0, &sv) == 0);
        defer _ = std.c.close(sv[1]);
        var conn: Conn = undefined;
        Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, std.testing.io);
        conn.served_model = "Qwen4-35B";
        try sendResponseFramed(&conn, "400 Bad Request", "application/json", "{\"error\":true}");
        var buf: [2048]u8 = undefined;
        const raw = try rawResponseFor(&conn, sv[1], &buf);
        try std.testing.expect(std.mem.indexOf(u8, raw, "X-Sushi-Model:") == null);
    }
    {
        var sv: [2]std.posix.fd_t = undefined;
        try std.testing.expect(std.c.socketpair(1, 1, 0, &sv) == 0);
        defer _ = std.c.close(sv[1]);
        var conn: Conn = undefined;
        Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, std.testing.io);
        conn.served_model = "bad\r\nInjected: yes";
        try sendResponseFramed(&conn, "200 OK", "application/json", "{\"ok\":true}");
        var buf: [2048]u8 = undefined;
        const raw = try rawResponseFor(&conn, sv[1], &buf);
        try std.testing.expect(std.mem.indexOf(u8, raw, "X-Sushi-Model:") == null);
        try std.testing.expect(std.mem.indexOf(u8, raw, "Injected:") == null);
    }
    // 5. cors_restricted emits X-Sushi-Model without Access-Control-Expose-Headers.
    {
        var sv: [2]std.posix.fd_t = undefined;
        try std.testing.expect(std.c.socketpair(1, 1, 0, &sv) == 0);
        defer _ = std.c.close(sv[1]);
        var conn: Conn = undefined;
        Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, std.testing.io);
        conn.cors_restricted = true;
        conn.served_model = "Qwen4-35B";
        try sendResponseFramed(&conn, "200 OK", "application/json", "{\"ok\":true}");
        var buf: [2048]u8 = undefined;
        const raw = try rawResponseFor(&conn, sv[1], &buf);
        try std.testing.expect(std.mem.indexOf(u8, raw, "X-Sushi-Model: Qwen4-35B\r\n") != null);
        try std.testing.expect(std.mem.indexOf(u8, raw, "Access-Control-Expose-Headers:") == null);
    }
    // 6. HEAD 2xx response carries X-Sushi-Model (matching GET metadata), while HEAD non-2xx and unsafe bytes omit it.
    {
        var sv: [2]std.posix.fd_t = undefined;
        try std.testing.expect(std.c.socketpair(1, 1, 0, &sv) == 0);
        defer _ = std.c.close(sv[1]);
        var conn: Conn = undefined;
        Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, std.testing.io);
        conn.head_only = true;
        conn.served_model = "Qwen4-35B";
        try sendResponseFramed(&conn, "200 OK", "application/json", "{\"ok\":true}");
        var buf: [2048]u8 = undefined;
        const raw = try rawResponseFor(&conn, sv[1], &buf);
        try std.testing.expect(std.mem.indexOf(u8, raw, "X-Sushi-Model: Qwen4-35B\r\n") != null);
        try std.testing.expect(std.mem.endsWith(u8, raw, "\r\n\r\n"));
    }
    {
        var sv: [2]std.posix.fd_t = undefined;
        try std.testing.expect(std.c.socketpair(1, 1, 0, &sv) == 0);
        defer _ = std.c.close(sv[1]);
        var conn: Conn = undefined;
        Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, std.testing.io);
        conn.head_only = true;
        conn.served_model = "Qwen4-35B";
        try sendResponseFramed(&conn, "404 Not Found", "application/json", "{\"error\":true}");
        var buf: [2048]u8 = undefined;
        const raw = try rawResponseFor(&conn, sv[1], &buf);
        try std.testing.expect(std.mem.indexOf(u8, raw, "X-Sushi-Model:") == null);
    }
}

pub fn rawResponseFor(conn: *Conn, peer: std.posix.fd_t, buf: []u8) ![]u8 {
    // The peer ends its side first, as a client does: `close` waits for it, minutes on a close-delimited answer.
    _ = std.posix.system.shutdown(peer, std.posix.SHUT.WR);
    conn.close();
    var got: usize = 0;
    while (got < buf.len) {
        const n = std.c.recv(peer, buf[got..].ptr, buf.len - got, 0);
        if (n <= 0) break;
        got += @intCast(n);
    }
    return buf[0..got];
}

test "isTextGenRoute covers exactly the guarded surfaces" {
    try std.testing.expect(isTextGenRoute("POST", "/v1/chat/completions"));
    try std.testing.expect(isTextGenRoute("POST", "/v1/completions"));
    try std.testing.expect(isTextGenRoute("POST", "/v1/messages"));
    try std.testing.expect(isTextGenRoute("POST", "/v1/responses"));
    try std.testing.expect(isTextGenRoute("GET", "/v1/responses")); // WS upgrade
    try std.testing.expect(!isTextGenRoute("GET", "/v1/models"));
}

test "isStatusRoute: only /props reaches the shared release" {
    try std.testing.expect(isStatusRoute("GET", "/props"));
    // Generation is use.
    try std.testing.expect(!isStatusRoute("POST", "/v1/chat/completions"));
    try std.testing.expect(!isStatusRoute("POST", "/v1/completions"));
    // An explicit load is use — it is the whole point of the request.
    try std.testing.expect(!isStatusRoute("POST", "/v1/load-model"));
    // Method matters: the path alone is not the predicate.
    try std.testing.expect(!isStatusRoute("POST", "/props"));
}

test "the 413 names both counts it compared, and the setting that moves the limit" {
    var buf: [128]u8 = undefined;
    try std.testing.expectEqualStrings("Request body too large: 98 MB exceeds the 64 MB limit (server.max_request_mb)", payloadTooLargeMessage(&buf, 97 * 1024 * 1024 + 1, 64 * 1024 * 1024));
    try std.testing.expectEqualStrings("Request body too large: over the 64 MB limit (server.max_request_mb)", payloadTooLargeMessage(&buf, null, 64 * 1024 * 1024));
    // At the widest counts both still fit the 123 bytes a WebSocket close reason carries, so no 413 or 1009 is cut.
    var close: [123]u8 = undefined;
    const most = std.math.maxInt(usize);
    try std.testing.expect(std.mem.endsWith(u8, payloadTooLargeMessage(&close, most, most), "(server.max_request_mb)"));
    try std.testing.expect(std.mem.endsWith(u8, payloadTooLargeMessage(&close, null, most), "(server.max_request_mb)"));
}

test "startListener: a second bind on the same port is refused" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var p: u16 = 23850;
    var a: std.Io.net.Server = undefined;
    var got = false;
    while (p < 23950) : (p += 1) {
        a = startListener("127.0.0.1", p) catch |e| switch (e) {
            error.AddressInUse => continue,
            else => return e,
        };
        got = true;
        break;
    }
    if (!got) return error.NoFreeTestPort;
    defer a.deinit(io);
    try std.testing.expectError(error.AddressInUse, startListener("127.0.0.1", p));
}

test "one-shot listener reports its private ephemeral port" {
    var listener = try startListener("127.0.0.1", 0);
    defer listener.deinit(std.testing.io);
    try std.testing.expect(listener.socket.address.ip4.port != 0);
    try std.testing.expectEqualSlices(u8, &.{ 127, 0, 0, 1 }, &listener.socket.address.ip4.bytes);
}

test "one-shot shutdown closes an unaccepted connection before joining its client" {
    const Waiter = struct {
        fd: std.posix.socket_t,
        disconnected: bool = false,
        fn run(self: *@This()) void {
            var fds = [_]std.posix.pollfd{.{ .fd = self.fd, .events = std.posix.POLL.IN, .revents = 0 }};
            self.disconnected = (std.posix.poll(&fds, 500) catch 0) > 0;
        }
    };
    var listener = try startListener("127.0.0.1", 0);
    const client = try listener.socket.address.connect(std.testing.io, .{ .mode = .stream });
    defer client.close(std.testing.io);
    var waiter: Waiter = .{ .fd = client.socket.handle };
    const thread = try std.Thread.spawn(.{}, Waiter.run, .{&waiter});
    closeEmbeddedListener(std.testing.io, &listener, thread);
    try std.testing.expect(waiter.disconnected);
}

test "cross-origin policy: a foreign Origin is refused on the state-changing routes only" {
    const t = std.testing;
    const ws = "Upgrade: websocket\r\nConnection: Upgrade\r\n";
    const Case = struct { method: []const u8, path: []const u8, headers: []const u8, host: []const u8 = "127.0.0.1", refused: bool };
    for ([_]Case{
        .{ .method = "POST", .path = "/v1/load-model", .headers = "Origin: http://evil.test\r\n", .refused = true },
        .{ .method = "POST", .path = "/v1/unload-model", .headers = "Origin: null\r\n", .refused = true },
        .{ .method = "POST", .path = "/v1/models/rescan", .headers = "ORIGIN: http://127.0.0.1:12346\r\n", .refused = true },
        .{ .method = "POST", .path = "/v1/prefix-cache/clear", .headers = "Origin: http://evil.test\r\n", .refused = true },
        .{ .method = "POST", .path = "/v1/prefix-cache/clear", .headers = "Origin: http://localhost:12345\r\n", .refused = false },
        .{ .method = "GET", .path = "/v1/responses", .headers = ws ++ "Origin: http://evil.test\r\n", .refused = true },
        .{ .method = "POST", .path = "/metrics/enable", .headers = "Origin: http://evil.test\r\n", .refused = true },
        .{ .method = "GET", .path = "/v1/downloads", .headers = "Origin: http://evil.test\r\n", .refused = true },
        .{ .method = "POST", .path = "/v1/downloads", .headers = "Origin: http://evil.test\r\n", .refused = true },
        .{ .method = "POST", .path = "/v1/downloads/cancel", .headers = "Origin: http://evil.test\r\n", .refused = true },
        .{ .method = "POST", .path = "/v1/models/loop/download", .headers = "Origin: http://evil.test\r\n", .refused = true },
        .{ .method = "POST", .path = "/v1/models/loop/check", .headers = "Origin: http://evil.test\r\n", .refused = true },
        .{ .method = "POST", .path = "/v1/models/loop/download", .headers = "Origin: http://localhost:12345\r\n", .refused = false },
        .{ .method = "POST", .path = "/v1/models/loop/check", .headers = "Origin: http://localhost:12345\r\n", .refused = false },
        .{ .method = "POST", .path = "/v1/slots/cancel", .headers = "Origin: http://evil.test\r\n", .refused = true },
        .{ .method = "GET", .path = "/v1/responses/resp_abc", .headers = "Origin: http://evil.test\r\n", .refused = true },
        .{ .method = "DELETE", .path = "/v1/responses/resp_abc", .headers = "Origin: http://evil.test\r\n", .refused = true },
        .{ .method = "POST", .path = "/v1/responses/compact", .headers = "Origin: http://evil.test\r\n", .refused = true },
        .{ .method = "GET", .path = "/v1/responses/resp_abc", .headers = "Origin: http://localhost:12345\r\n", .refused = false },
        .{ .method = "GET", .path = "/v1/responses/resp_abc", .headers = "", .refused = false },
        .{ .method = "POST", .path = "/v1/responses/compact", .headers = "", .refused = false },
        .{ .method = "POST", .path = "/v1/slots/cancel", .headers = "Origin: http://localhost:12345\r\n", .refused = false },
        .{ .method = "POST", .path = "/v1/downloads", .headers = "Origin: http://localhost:12345\r\n", .refused = false },
        .{ .method = "POST", .path = "/metrics/enable", .headers = "Origin: http://localhost:12345\r\n", .refused = false },
        .{ .method = "POST", .path = "/v1/load-model", .headers = "Origin: http://localhost:12345\r\n", .refused = false },
        .{ .method = "POST", .path = "/v1/models/rescan", .headers = "Origin: http://127.0.0.1:12345\r\n", .refused = false },
        .{ .method = "GET", .path = "/v1/responses", .headers = ws ++ "Origin: http://127.0.0.1:12345\r\n", .refused = false },
        .{ .method = "POST", .path = "/v1/load-model", .headers = "Origin: http://localhost:12345\r\n", .host = "0.0.0.0", .refused = false },
        .{ .method = "POST", .path = "/v1/load-model", .headers = "Origin: http://192.168.1.5:12345\r\nHost: 192.168.1.5:12345\r\n", .host = "0.0.0.0", .refused = false },
        .{ .method = "POST", .path = "/v1/load-model", .headers = "Origin: http://192.168.1.5:12345\r\nHost: 192.168.1.5\r\n", .host = "0.0.0.0", .refused = false },
        .{ .method = "POST", .path = "/v1/load-model", .headers = "Origin: http://[::1]:12345\r\nHost: [::1]:12345\r\n", .host = "0.0.0.0", .refused = false },
        .{ .method = "POST", .path = "/v1/load-model", .headers = "Origin: http://evil.test:12345\r\nHost: 192.168.1.5:12345\r\n", .host = "0.0.0.0", .refused = true },
        // DNS rebinding: a foreign name pointed at this Mac sends its own name as both Origin and Host.
        .{ .method = "POST", .path = "/v1/load-model", .headers = "Origin: http://evil.test:12345\r\nHost: evil.test:12345\r\n", .host = "0.0.0.0", .refused = true },
        .{ .method = "POST", .path = "/v1/settings", .headers = "Origin: http://mac.example:12345\r\nHost: mac.example:12345\r\n", .host = "0.0.0.0", .refused = true },
        .{ .method = "POST", .path = "/v1/load-model", .headers = "Origin: http://localhost:12345\r\nHost: localhost:12345\r\n", .host = "0.0.0.0", .refused = false },
        .{ .method = "POST", .path = "/v1/load-model", .headers = "Origin: http://192.168.1.5:12346\r\nHost: 192.168.1.5:12345\r\n", .host = "0.0.0.0", .refused = true },
        .{ .method = "POST", .path = "/v1/unload-model", .headers = "Origin: http://192.168.1.5:12345\r\nHost: 127.0.0.1:12345\r\n", .host = "0.0.0.0", .refused = true },
        .{ .method = "POST", .path = "/v1/load-model", .headers = "Origin: http://192.168.1.5:12345\r\n", .host = "0.0.0.0", .refused = true },
        .{ .method = "POST", .path = "/v1/load-model", .headers = "Origin: http://evil.test\r\nHost: 192.168.1.5:12345\r\n", .refused = true },
        .{ .method = "POST", .path = "/v1/unload-model", .headers = "Host: x\r\n", .refused = false },
        .{ .method = "GET", .path = "/v1/responses", .headers = ws, .refused = false },
        // IPv6 wildcard (`::`, `[::]`) and explicit IPv6 bind hosts (D2-03).
        .{ .method = "POST", .path = "/v1/load-model", .headers = "Origin: http://[::1]:12345\r\nHost: [::1]:12345\r\n", .host = "::", .refused = false },
        .{ .method = "POST", .path = "/v1/load-model", .headers = "Origin: http://[::1]:12345\r\nHost: [::1]\r\n", .host = "::", .refused = false },
        .{ .method = "POST", .path = "/v1/load-model", .headers = "Origin: http://[::1]:12345\r\nHost: [::1]:12345\r\n", .host = "[::]", .refused = false },
        .{ .method = "POST", .path = "/v1/settings", .headers = "Origin: http://[fe80::1]:12345\r\nHost: [fe80::1]:12345\r\n", .host = "::", .refused = false },
        .{ .method = "GET", .path = "/v1/responses", .headers = ws ++ "Origin: http://[::1]:12345\r\nHost: [::1]:12345\r\n", .host = "::", .refused = false },
        .{ .method = "POST", .path = "/v1/load-model", .headers = "Origin: http://localhost:12345\r\nHost: localhost:12345\r\n", .host = "::", .refused = false },
        .{ .method = "POST", .path = "/v1/load-model", .headers = "Origin: http://[::1]:12345\r\n", .host = "::", .refused = false },
        .{ .method = "POST", .path = "/v1/load-model", .headers = "Origin: http://192.168.1.5:12345\r\nHost: 192.168.1.5:12345\r\n", .host = "::", .refused = false },
        .{ .method = "POST", .path = "/v1/load-model", .headers = "Origin: http://192.168.1.5:12345\r\n", .host = "::", .refused = true },
        .{ .method = "POST", .path = "/v1/load-model", .headers = "Origin: http://evil.test:12345\r\nHost: [::1]:12345\r\n", .host = "::", .refused = true },
        .{ .method = "POST", .path = "/v1/load-model", .headers = "Origin: http://evil.test:12345\r\nHost: evil.test:12345\r\n", .host = "::", .refused = true },
        .{ .method = "POST", .path = "/v1/load-model", .headers = "Origin: http://[::1]:12346\r\nHost: [::1]:12345\r\n", .host = "::", .refused = true },
        .{ .method = "POST", .path = "/v1/load-model", .headers = "Origin: http://[::1]:12345\r\nHost: [::1]evil.test\r\n", .host = "0.0.0.0", .refused = true },
        .{ .method = "POST", .path = "/v1/load-model", .headers = "Origin: http://[::1]:12345\r\n", .host = "::1", .refused = false },
        .{ .method = "POST", .path = "/v1/load-model", .headers = "Origin: http://[::1]:12345\r\n", .host = "[::1]", .refused = false },
        .{ .method = "POST", .path = "/v1/load-model", .headers = "Origin: http://evil.test:12345\r\n", .host = "::1", .refused = true },
        // The inference routes stay open to any page.
        .{ .method = "POST", .path = "/v1/chat/completions", .headers = "Origin: http://evil.test\r\n", .refused = false },
        .{ .method = "GET", .path = "/v1/responses", .headers = "Origin: http://evil.test\r\n", .refused = false },
    }) |c| try t.expectEqual(c.refused, crossOriginRefusedForPeer(c.method, c.path, c.headers, c.host, 12345, false, null));
}

test "cross-origin policy: SSH loopback port-forward allows exact Origin == http://Host and refuses cross-port CSRF" {
    const t = std.testing;
    const Case = struct {
        headers: []const u8,
        host: []const u8 = "127.0.0.1",
        peer_loopback: bool = true,
        refused: bool,
    };
    for ([_]Case{
        // SSH local port forwards (`ssh -L 12355:127.0.0.1:12345`): exact Host + Origin loopback match allowed.
        .{ .headers = "Host: 127.0.0.1:12355\r\nOrigin: http://127.0.0.1:12355\r\n", .refused = false },
        .{ .headers = "Host: localhost:12355\r\nOrigin: http://localhost:12355\r\n", .refused = false },
        .{ .headers = "Host: LOCALHOST:12355\r\nOrigin: http://localhost:12355\r\n", .refused = false },
        .{ .headers = "Host: [::1]:12355\r\nOrigin: http://[::1]:12355\r\n", .refused = false },
        // Implicit HTTP :80 port matching.
        .{ .headers = "Host: 127.0.0.1\r\nOrigin: http://127.0.0.1\r\n", .refused = false },
        .{ .headers = "Host: 127.0.0.1:80\r\nOrigin: http://127.0.0.1\r\n", .refused = false },
        .{ .headers = "Host: localhost\r\nOrigin: http://localhost\r\n", .refused = false },
        .{ .headers = "Host: [::1]\r\nOrigin: http://[::1]\r\n", .refused = false },
        // Also works when the server itself bound wildcard `0.0.0.0`.
        .{ .headers = "Host: 127.0.0.1:12355\r\nOrigin: http://127.0.0.1:12355\r\n", .host = "0.0.0.0", .refused = false },
        // Security invariant: cross-port local CSRF MUST be refused.
        .{ .headers = "Host: 127.0.0.1:12345\r\nOrigin: http://127.0.0.1:12355\r\n", .refused = true },
        .{ .headers = "Host: 127.0.0.1:12345\r\nOrigin: http://localhost:12355\r\n", .refused = true },
        .{ .headers = "Host: 127.0.0.1:12355\r\nOrigin: http://localhost:12355\r\n", .refused = true },
        .{ .headers = "Host: 127.0.0.1:12355\r\nOrigin: https://127.0.0.1:12355\r\n", .refused = true },
        .{ .headers = "Host: 127.0.0.1:12355\r\nOrigin: http://evil.test:12355\r\n", .refused = true },
        .{ .headers = "Host: localhost.evil.test:12355\r\nOrigin: http://localhost.evil.test:12355\r\n", .refused = true },
        .{ .headers = "Origin: http://127.0.0.1:12355\r\n", .refused = true },
        // Duplicate Host header refused.
        .{ .headers = "Host: 127.0.0.1:12355\r\nHost: 127.0.0.1:12355\r\nOrigin: http://127.0.0.1:12355\r\n", .refused = true },
        // Security invariant: non-loopback peer spoofing loopback Host + Origin MUST be refused.
        .{ .headers = "Host: 127.0.0.1:12355\r\nOrigin: http://127.0.0.1:12355\r\n", .peer_loopback = false, .refused = true },
        .{ .headers = "Host: 127.0.0.1:12355\r\nOrigin: http://127.0.0.1:12355\r\n", .host = "0.0.0.0", .peer_loopback = false, .refused = true },
        .{ .headers = "Host: localhost:12355\r\nOrigin: http://localhost:12355\r\n", .host = "0.0.0.0", .peer_loopback = false, .refused = true },
        .{ .headers = "Host: [::1]:12355\r\nOrigin: http://[::1]:12355\r\n", .host = "::", .peer_loopback = false, .refused = true },
    }) |c| {
        try t.expectEqual(c.refused, crossOriginRefusedForPeer("POST", "/v1/settings", c.headers, c.host, 12345, c.peer_loopback, null));
    }
}

test "cross-origin policy: wildcard bind allows own .local mDNS hostname and refuses foreign/rebound names" {
    const t = std.testing;
    const Case = struct {
        headers: []const u8,
        host: []const u8 = "0.0.0.0",
        port: u16 = 12345,
        own_local: ?[]const u8 = "msmax.local",
        refused: bool,
    };
    for ([_]Case{
        // Own .local hostname on IPv4/IPv6 wildcard bind (case-insensitive, port explicit or omitted on Host).
        .{ .headers = "Host: msmax.local:12345\r\nOrigin: http://msmax.local:12345\r\n", .refused = false },
        .{ .headers = "Host: MSMAX.local:12345\r\nOrigin: http://msmax.local:12345\r\n", .refused = false },
        .{ .headers = "Host: msmax.local:12345\r\nOrigin: http://MSMAX.LOCAL:12345\r\n", .refused = false },
        .{ .headers = "Host: msmax.local\r\nOrigin: http://msmax.local:12345\r\n", .refused = false },
        .{ .headers = "Host: msmax.local:12345\r\nOrigin: http://msmax.local:12345\r\n", .host = "::", .refused = false },
        .{ .headers = "Host: msmax.local\r\nOrigin: http://msmax.local\r\n", .port = 80, .refused = false },
        // Security invariants: wrong .local, external DNS rebinding, port mismatch, non-wildcard bind, null own host MUST be refused.
        .{ .headers = "Host: other.local:12345\r\nOrigin: http://other.local:12345\r\n", .refused = true },
        .{ .headers = "Host: evil.com:12345\r\nOrigin: http://evil.com:12345\r\n", .refused = true },
        .{ .headers = "Host: msmax.local.evil.com:12345\r\nOrigin: http://msmax.local.evil.com:12345\r\n", .refused = true },
        .{ .headers = "Host: msmax.local:12345\r\nOrigin: http://evil.com:12345\r\n", .refused = true },
        .{ .headers = "Host: msmax.local:12345\r\nOrigin: http://msmax.local:12346\r\n", .refused = true },
        .{ .headers = "Host: msmax.local:12346\r\nOrigin: http://msmax.local:12345\r\n", .refused = true },
        .{ .headers = "Host: msmax.local:12345\r\nOrigin: https://msmax.local:12345\r\n", .refused = true },
        .{ .headers = "Origin: http://msmax.local:12345\r\n", .refused = true },
        .{ .headers = "Host: msmax.local:12345\r\nOrigin: http://msmax.local:12345\r\n", .host = "127.0.0.1", .refused = true },
        .{ .headers = "Host: msmax.local:12345\r\nOrigin: http://msmax.local:12345\r\n", .host = "192.168.1.42", .refused = true },
        .{ .headers = "Host: msmax.local:12345\r\nOrigin: http://msmax.local:12345\r\n", .own_local = null, .refused = true },
    }) |c| {
        try t.expectEqual(c.refused, crossOriginRefusedForPeer("POST", "/v1/load-model", c.headers, c.host, c.port, false, c.own_local));
    }
}

test "seedRequestBuf drops bytes past the allocation" {
    const buf = try std.testing.allocator.alloc(u8, 4);
    defer std.testing.allocator.free(buf);
    try std.testing.expectEqual(@as(usize, 4), seedRequestBuf(buf, "abcdefgh"));
    try std.testing.expectEqualStrings("abcd", buf);
    try std.testing.expectEqual(@as(usize, 2), seedRequestBuf(buf, "xy"));
}

/// Runs `readRequestWithin(limit_ms)` against a client that sends `sent`, then one byte per
/// `drip_ms` (0 = nothing more), and never finishes; true when the reader gave up on its own.
fn readerGivesUp(sent: []const u8, limit_ms: i64, drip_ms: u64) !bool {
    const t = std.testing;
    var sv: [2]std.posix.fd_t = undefined;
    try t.expect(std.c.socketpair(1, 1, 0, &sv) == 0); // AF_UNIX, SOCK_STREAM
    // Wide enough that `sent` lands whole, so the first read can take more than the head.
    const wide: c_int = 256 * 1024;
    _ = std.c.setsockopt(sv[0], std.posix.SOL.SOCKET, std.posix.SO.RCVBUF, std.mem.asBytes(&wide), @sizeOf(c_int));
    _ = std.c.setsockopt(sv[1], std.posix.SOL.SOCKET, std.posix.SO.SNDBUF, std.mem.asBytes(&wide), @sizeOf(c_int));
    var conn: Conn = undefined;
    Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, t.io);
    defer conn.close();
    _ = std.c.send(sv[1], sent.ptr, sent.len, 0);

    var done = std.atomic.Value(bool).init(false);
    const reader = try std.Thread.spawn(.{}, struct {
        fn run(c: *Conn, limit: i64, d: *std.atomic.Value(bool)) void {
            if (readRequestWithin(t.allocator, c, limit) catch null) |o| if (o == .request) t.allocator.free(o.request.buf);
            d.store(true, .release);
        }
    }.run, .{ &conn, limit_ms, &done });
    var waited: u64 = 0;
    while (!done.load(.acquire) and waited < 2000) : (waited += 10) {
        std.Io.sleep(t.io, .fromMilliseconds(10), .real) catch {};
        if (drip_ms > 0 and waited % drip_ms == 0) _ = std.c.send(sv[1], "x", 1, 0);
    }
    const gave_up = done.load(.acquire);
    _ = std.c.close(sv[1]);
    reader.join();
    return gave_up;
}

test "readRequest: a client that stalls its head or body, or drips its head, is dropped" {
    const head = "POST /v1/chat/completions HTTP/1.1\r\n";
    try std.testing.expect(try readerGivesUp(head, 40, 0));
    try std.testing.expect(try readerGivesUp(head, 60, 10));
    try std.testing.expect(try readerGivesUp(head ++ "Content-Length: 100\r\n\r\n{}", 40, 0));
}

test "readRequest: a body read past the reader's buffer and then stalled is dropped at the limit, by length or chunked" {
    const pad: [24_000]u8 = @splat('a');
    try std.testing.expect(try readerGivesUp("POST /v1/completions HTTP/1.1\r\nContent-Length: 40000\r\n\r\n" ++ pad, 40, 0));
    try std.testing.expect(try readerGivesUp("POST /v1/completions HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n9c40\r\n" ++ pad, 40, 0));
}

test "chunked decoder: any split of the bytes decodes the same body" {
    const t = std.testing;
    const wire = "5\r\nhello\r\n6;ext=1\r\n world\r\nA\r\n0123456789\r\n0\r\nX-Trailer: 1\r\n\r\n";
    var step: usize = 1;
    while (step <= wire.len) : (step += 1) {
        var d: ChunkDecoder = .{};
        var budget = ByteBudget.init(1024);
        var out: std.ArrayList(u8) = .empty;
        defer out.deinit(t.allocator);
        var at: usize = 0;
        while (at < wire.len) : (at += step) _ = try d.feed(t.allocator, &out, wire[at..@min(wire.len, at + step)], &budget);
        try t.expectEqualStrings("hello world0123456789", out.items);
        try t.expect(d.state == .done);
    }
}

test "chunked decoder: a bad size, an over-cap body and a bare line are refused" {
    const t = std.testing;
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(t.allocator);
    var roomy = ByteBudget.init(1024);
    var bad: ChunkDecoder = .{};
    try t.expectError(error.BadChunk, bad.feed(t.allocator, &out, "zz\r\nab\r\n", &roomy));
    var small = ByteBudget.init(8);
    var big: ChunkDecoder = .{};
    try t.expectError(error.TooLarge, big.feed(t.allocator, &out, "20\r\n" ++ "xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx" ++ "\r\n", &small));
    var stray: ChunkDecoder = .{};
    try t.expectError(error.BadChunk, stray.feed(t.allocator, &out, "1\r\nab\r\n", &roomy));
}

/// A client for the read tests: sends `sent` whole (a wide socket, so the first read can take past the head), then
/// drips, floods or stalls; the shutdown flag is set after `shutdown_after_ms`.
const ReadOpts = struct {
    sent: []const u8,
    /// Sent one byte per `drip_ms` after `sent`.
    drip: []const u8 = "",
    drip_ms: u64 = 0,
    limit_ms: i64,
    shutdown_after_ms: ?u64 = null,
    /// Sent forever after `sent` (and `drip`), as fast as the socket takes it.
    flood: ?[]const u8 = null,
    wait_ms: u64 = 2000,
    /// The WebSocket message cap `wsReadAgainst` reads with.
    ws_limit: usize = 1 << 20,
    /// The shutdown flag is set before the read starts, with every byte of `sent` already waiting.
    shutdown_first: bool = false,
    /// The client closes its side after `sent` and `drip`.
    half_close: bool = false,
    /// `WsConnT.frame_limit_ms` for `wsReadAgainst`.
    ws_frame_limit_ms: ?i64 = null,
};
const ReadResult = struct { returned: bool, ms: i64, outcome: ?std.meta.Tag(ReadOutcome), len: ?usize, reply: []u8, body: []u8 };

const FeedClient = struct {
    fd: std.posix.fd_t,
    o: ReadOpts,
    stop: *std.atomic.Value(bool),
    fn sendAllNb(fd: std.posix.fd_t, bytes: []const u8, stop: *std.atomic.Value(bool)) bool {
        var off: usize = 0;
        while (off < bytes.len) {
            if (stop.load(.acquire)) return false;
            const n = std.c.send(fd, bytes[off..].ptr, bytes.len - off, std.posix.MSG.DONTWAIT);
            if (n > 0) {
                off += @intCast(n);
                continue;
            }
            if (n < 0 and std.posix.errno(n) == .AGAIN) {
                std.Io.sleep(std.testing.io, .fromMilliseconds(1), .real) catch {};
                continue;
            }
            return false;
        }
        return true;
    }
    fn run(c: *FeedClient) void {
        if (!c.o.shutdown_first and !sendAllNb(c.fd, c.o.sent, c.stop)) return;
        for (c.o.drip) |b| {
            std.Io.sleep(std.testing.io, .fromMilliseconds(@intCast(c.o.drip_ms)), .real) catch {};
            if (!sendAllNb(c.fd, &.{b}, c.stop)) return;
        }
        if (c.o.half_close) _ = std.c.shutdown(c.fd, std.posix.SHUT.WR);
        if (c.o.flood) |f| {
            var block: [64 * 1024]u8 = undefined;
            var i: usize = 0;
            while (i + f.len <= block.len) : (i += f.len) @memcpy(block[i..][0..f.len], f);
            while (!c.stop.load(.acquire)) if (!sendAllNb(c.fd, block[0..i], c.stop)) return;
        }
    }
};

fn widePair() ![2]std.posix.fd_t {
    var sv: [2]std.posix.fd_t = undefined;
    if (std.c.socketpair(1, 1, 0, &sv) != 0) return error.SocketPairFailed;
    const wide: c_int = 256 * 1024;
    for (sv) |fd| {
        _ = std.c.setsockopt(fd, std.posix.SOL.SOCKET, std.posix.SO.RCVBUF, std.mem.asBytes(&wide), @sizeOf(c_int));
        _ = std.c.setsockopt(fd, std.posix.SOL.SOCKET, std.posix.SO.SNDBUF, std.mem.asBytes(&wide), @sizeOf(c_int));
    }
    // The client's send gives up after 20 ms when the server stops reading (MSG_DONTWAIT alone can still block here).
    const send_limit: std.posix.timeval = .{ .sec = 0, .usec = 20_000 };
    _ = std.c.setsockopt(sv[1], std.posix.SOL.SOCKET, std.posix.SO.SNDTIMEO, std.mem.asBytes(&send_limit), @sizeOf(std.posix.timeval));
    return sv;
}

fn drainReply(a: std.mem.Allocator, fd: std.posix.fd_t) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    var buf: [4096]u8 = undefined;
    while (true) {
        const n = std.c.recv(fd, &buf, buf.len, std.posix.MSG.DONTWAIT);
        if (n <= 0) break;
        try out.appendSlice(a, buf[0..@intCast(n)]);
    }
    return out.toOwnedSlice(a);
}

/// `readRequestWithin(limit_ms)` against a client that sends `o.sent` whole (a wide socket, so the first read can take
/// past the head), then drips, floods or stalls; the shutdown flag set after `shutdown_after_ms`.
fn readAgainst(o: ReadOpts) !ReadResult {
    const t = std.testing;
    const sv = try widePair();
    var conn: Conn = undefined;
    Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, t.io);
    var stop = std.atomic.Value(bool).init(false);
    var client: FeedClient = .{ .fd = sv[1], .o = o, .stop = &stop };
    const State = struct {
        done: std.atomic.Value(bool) = .init(false),
        outcome: ?ReadOutcome = null,
        len: ?usize = null,
        body: []u8 = &.{},
        ms: i64 = 0,
    };
    var st: State = .{};
    if (o.shutdown_first) {
        _ = std.c.send(sv[1], o.sent.ptr, o.sent.len, 0);
        server_state.shutdown_requested.store(true, .release);
    }
    const t0 = nowMsMonotonic(t.io);
    const reader = try std.Thread.spawn(.{}, struct {
        fn run(c: *Conn, limit: i64, s: *State, start: i64) void {
            if (readRequestWithin(t.allocator, c, limit) catch null) |got| {
                s.outcome = got;
                if (got == .request) {
                    s.len = got.request.end;
                    s.body = t.allocator.dupe(u8, got.request.buf[got.request.header_end..got.request.end]) catch &.{};
                    t.allocator.free(got.request.buf);
                }
            }
            s.ms = nowMsMonotonic(t.io) - start;
            s.done.store(true, .release);
        }
    }.run, .{ &conn, o.limit_ms, &st, t0 });
    const sender = try std.Thread.spawn(.{}, FeedClient.run, .{&client});
    var shut_at: i64 = 0;
    var waited: u64 = 0;
    while (!st.done.load(.acquire) and waited < o.wait_ms) : (waited += 5) {
        std.Io.sleep(t.io, .fromMilliseconds(5), .real) catch {};
        if (o.shutdown_after_ms) |s| if (waited >= s and shut_at == 0) {
            server_state.shutdown_requested.store(true, .release);
            server_state.wakeShutdown();
            shut_at = nowMsMonotonic(t.io) - t0;
        };
    }
    const returned = st.done.load(.acquire);
    stop.store(true, .release);
    sender.join();
    const reply = try drainReply(t.allocator, sv[1]);
    _ = std.c.close(sv[1]);
    reader.join();
    server_state.shutdown_requested.store(false, .release);
    server_state.drainShutdownWakeIfNotRequested();
    conn.close();
    return .{ .returned = returned, .ms = if (returned) st.ms - shut_at else -1, .outcome = if (st.outcome) |x| std.meta.activeTag(x) else null, .len = st.len, .reply = reply, .body = st.body };
}

fn freeRead(r: ReadResult) void {
    std.testing.allocator.free(r.reply);
    if (r.body.len > 0) std.testing.allocator.free(r.body);
}

/// `WsConnT.readMessage` in a loop (pings and pongs are messages) over a `Conn`, against a `ReadOpts` client.
const WsReadResult = struct { returned: bool, ms: i64, err: ?anyerror, messages: usize };

/// `readMessage` in a loop (pings and pongs are messages) until it fails, against a client that sends `o.sent` whole
/// and then stalls, drips or floods; the shutdown flag set after `shutdown_after_ms`.
fn wsReadAgainst(o: ReadOpts) !WsReadResult {
    const t = std.testing;
    const sv = try widePair();
    var conn: Conn = undefined;
    Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, t.io);
    var stop = std.atomic.Value(bool).init(false);
    var client: FeedClient = .{ .fd = sv[1], .o = o, .stop = &stop };
    const State = struct { done: std.atomic.Value(bool) = .init(false), err: ?anyerror = null, ms: i64 = 0, messages: usize = 0 };
    var st: State = .{};
    var limit = std.atomic.Value(usize).init(o.ws_limit);
    if (o.shutdown_first) {
        _ = std.c.send(sv[1], o.sent.ptr, o.sent.len, 0);
        server_state.shutdown_requested.store(true, .release);
    }
    const t0 = nowMsMonotonic(t.io);
    const use_arena = o.sent.len >= (2 << 20);
    const reader = try std.Thread.spawn(.{}, struct {
        fn run(c: *Conn, lim: *std.atomic.Value(usize), frame_limit: ?i64, s: *State, start: i64, fast_arena: bool) void {
            var ws = WsConnT.init(c, lim);
            ws.frame_limit_ms = frame_limit;
            // Fast path: a >=2 MiB wire burst (e.g. 1 MiB message in 1-byte frames) would
            // otherwise hit the Debug GPA's per-alloc stack-trace capture 1M+ times.
            var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
            defer arena.deinit();
            const ra = if (fast_arena) arena.allocator() else t.allocator;
            defer ws.deinit(ra);
            while (true) {
                const m = ws.readMessage(ra) catch |e| {
                    s.err = e;
                    break;
                };
                ra.free(m.payload);
                s.messages += 1;
            }
            s.ms = nowMsMonotonic(t.io) - start;
            s.done.store(true, .release);
        }
    }.run, .{ &conn, &limit, o.ws_frame_limit_ms, &st, t0, use_arena });
    const sender = try std.Thread.spawn(.{}, FeedClient.run, .{&client});
    var shut_at: i64 = 0;
    var waited: u64 = 0;
    while (!st.done.load(.acquire) and waited < o.wait_ms) : (waited += 5) {
        std.Io.sleep(t.io, .fromMilliseconds(5), .real) catch {};
        if (o.shutdown_after_ms) |s| if (waited >= s and shut_at == 0) {
            server_state.shutdown_requested.store(true, .release);
            server_state.wakeShutdown();
            shut_at = nowMsMonotonic(t.io) - t0;
        };
    }
    const returned = st.done.load(.acquire);
    stop.store(true, .release);
    sender.join();
    _ = std.c.close(sv[1]);
    reader.join();
    server_state.shutdown_requested.store(false, .release);
    server_state.drainShutdownWakeIfNotRequested();
    conn.close();
    return .{ .returned = returned, .ms = if (returned) st.ms - shut_at else -1, .err = st.err, .messages = st.messages };
}

/// A masked client frame with a zero mask.
pub fn clientFrame(comptime b0: u8, comptime payload: []const u8) []const u8 {
    if (payload.len < 126) return &[_]u8{ b0, 0x80 | @as(u8, payload.len), 0, 0, 0, 0 } ++ payload;
    return &[_]u8{ b0, 0x80 | 126, @as(u8, payload.len >> 8), @as(u8, payload.len & 0xff), 0, 0, 0, 0 } ++ payload;
}

const chunked_head = "POST /v1/completions HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\n\r\n";

test "read: a shutdown answers a request still arriving with the shutdown error, never reads it on" {
    // The whole request is waiting: a reader that takes waiting bytes before the flag would read it to its end.
    const r = try readAgainst(.{ .sent = chunked_head ++ "4e20\r\n" ++ @as([20_000]u8, @splat('a')) ++ "\r\n0\r\n\r\n", .limit_ms = 30_000, .shutdown_first = true });
    defer freeRead(r);
    if (!r.returned or r.len != null or !std.mem.startsWith(u8, r.reply, "HTTP/1.1 503 ") or std.mem.indexOf(u8, r.reply, http.shutting_down_type) == null) {
        std.debug.print("a request waiting at a shutdown: returned={any} len={?d} reply '{s}'\n", .{ r.returned, r.len, r.reply[0..@min(r.reply.len, 120)] });
        return error.ReadOnPastShutdown;
    }
}

test "read: a chunked body of carriage returns alone stops at the request cap" {
    const previous = server_state.max_request_bytes.swap(4096, .monotonic);
    defer server_state.max_request_bytes.store(previous, .monotonic);
    const r = try readAgainst(.{ .sent = chunked_head, .flood = "\r", .limit_ms = 30_000, .wait_ms = 3000 });
    defer freeRead(r);
    if (!r.returned or r.len != null or !(std.mem.startsWith(u8, r.reply, "HTTP/1.1 400 ") or std.mem.startsWith(u8, r.reply, "HTTP/1.1 413 "))) {
        std.debug.print("a CR flood under a 4 KB cap: returned={any} reply '{s}'\n", .{ r.returned, r.reply[0..@min(r.reply.len, 60)] });
        return error.UncappedRead;
    }
}

test "ws: a shutdown ends a fragmented message whose empty continuation frames are already waiting" {
    const a = std.testing.allocator;
    var frames: std.ArrayList(u8) = .empty;
    defer frames.deinit(a);
    try frames.appendSlice(a, comptime clientFrame(0x01, "{"));
    for (0..1000) |_| try frames.appendSlice(a, comptime clientFrame(0x00, ""));
    try frames.appendSlice(a, comptime clientFrame(0x80, "}"));
    const r = try wsReadAgainst(.{ .sent = frames.items, .limit_ms = 0, .shutdown_first = true });
    if (!r.returned or r.messages != 0 or r.err == null or r.err.? != error.Shutdown) {
        std.debug.print("a fragmented message waiting at a shutdown: returned={any} messages={d} err={s}\n", .{ r.returned, r.messages, if (r.err) |e| @errorName(e) else "none" });
        return error.ReadOnPastShutdown;
    }
}

test "ws: empty continuation frames end at the framing allowance" {
    const r = try wsReadAgainst(.{ .sent = comptime clientFrame(0x01, "{"), .flood = comptime clientFrame(0x00, ""), .limit_ms = 0, .wait_ms = 3000, .ws_limit = 4096 });
    if (!r.returned or r.err == null or r.err.? != error.WsFraming) {
        std.debug.print("an empty-continuation flood under a 4 KB cap: returned={any} err={s}\n", .{ r.returned, if (r.err) |e| @errorName(e) else "none" });
        return error.UncappedMessage;
    }
}

test "Conn.read: a shutdown ends a read with bytes waiting, held by the reader or in the socket" {
    const t = std.testing;
    const sv = try widePair();
    var conn: Conn = undefined;
    Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, t.io);
    // The peer goes first, so the close does not wait for it.
    defer conn.close();
    defer _ = std.c.close(sv[1]);
    const sent: [64]u8 = @splat('x');
    _ = std.c.send(sv[1], &sent, sent.len, 0);
    // The first read takes 8 bytes and leaves the rest held by the reader.
    var buf: [8]u8 = undefined;
    try t.expectEqual(@as(usize, 8), try conn.read(&buf, null));
    try t.expect(conn.reader().bufferedLen() > 0);
    server_state.shutdown_requested.store(true, .release);
    defer server_state.shutdown_requested.store(false, .release);
    try t.expectError(error.Shutdown, conn.read(&buf, null));
    // Bytes in the socket and none held.
    conn.reader().tossBuffered();
    _ = std.c.send(sv[1], &sent, sent.len, 0);
    try t.expectError(error.Shutdown, conn.read(&buf, 1000));
}

test "Conn.read: unbounded wait with wake pipe wakes immediately on shutdown" {
    const t = std.testing;
    try t.expect(server_state.ensureShutdownWake() >= 0);
    const prev = server_state.shutdown_requested.swap(false, .acq_rel);
    defer {
        server_state.shutdown_requested.store(prev, .release);
        server_state.drainShutdownWakeIfNotRequested();
    }
    server_state.drainShutdownWakeIfNotRequested();
    const sv = try widePair();
    var conn: Conn = undefined;
    Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, t.io);
    defer conn.close();
    defer _ = std.c.close(sv[1]);

    const State = struct { err: ?anyerror = null, done: std.atomic.Value(bool) = .init(false) };
    var st: State = .{};
    const before = Conn.awaitingReaders();
    const reader = try std.Thread.spawn(.{}, struct {
        fn run(c: *Conn, s: *State) void {
            var b: [8]u8 = undefined;
            _ = c.read(&b, null) catch |e| {
                s.err = e;
            };
            s.done.store(true, .release);
        }
    }.run, .{ &conn, &st });
    var wait: @import("test_wait.zig").Bounded = .{ .what = "unbounded Conn.read to park" };
    while (Conn.awaitingReaders() <= before) try wait.tick();
    server_state.shutdown_requested.store(true, .release);
    server_state.wakeShutdown();
    reader.join();
    try t.expect(st.done.load(.acquire));
    try t.expectEqual(@as(?anyerror, error.Shutdown), st.err);
}

test "read: a head over 16 KB is answered 431, never closed bare" {
    const r = try readAgainst(.{ .sent = "GET /health HTTP/1.1\r\nX-Pad: " ++ @as([17_000]u8, @splat('p')) ++ "\r\n\r\n", .limit_ms = 1000 });
    defer freeRead(r);
    if (r.outcome != .head_too_large or !std.mem.startsWith(u8, r.reply, "HTTP/1.1 431 Request Header Fields Too Large\r\n") or std.mem.indexOf(u8, r.reply, "16 KB") == null) {
        std.debug.print("a 17 KB head: outcome={?} {d}-byte answer '{s}'\n", .{ r.outcome, r.reply.len, r.reply[0..@min(r.reply.len, 80)] });
        return error.HeadOverLimitUnanswered;
    }
}

test "read: a body cut short by the client's EOF is dropped, by length or chunked, never routed truncated" {
    var bad: usize = 0;
    for ([_][]const u8{
        "POST /v1/load-model HTTP/1.1\r\nContent-Length: 100\r\n\r\n{\"model\":\"tiny\"}",
        chunked_head ++ "40\r\n{\"model\":\"tiny\"}",
    }) |sent| {
        const r = try readAgainst(.{ .sent = sent, .limit_ms = 2000, .half_close = true });
        defer freeRead(r);
        if (!r.returned or r.outcome != .cut_short) {
            std.debug.print("EOF mid-body ({s}): returned={any} outcome={?} body='{s}'\n", .{ sent[0..20], r.returned, r.outcome, r.body });
            bad += 1;
        }
    }
    try std.testing.expectEqual(@as(usize, 0), bad);
}

test "read: a Content-Length the reader does not take whole (no space, a tab, junk, two values) is never routed with its body dropped" {
    var bad: usize = 0;
    for ([_][]const u8{
        "POST /v1/load-model HTTP/1.1\r\nContent-Length:16\r\n\r\n{\"model\":\"tiny\"}",
        "POST /v1/load-model HTTP/1.1\r\nContent-Length:\t16\r\n\r\n{\"model\":\"tiny\"}",
        "POST /v1/load-model HTTP/1.1\r\nContent-Length: 16\t\r\n\r\n{\"model\":\"tiny\"}",
        "POST /v1/load-model HTTP/1.1\r\nContent-Length: 1_6\r\n\r\n{\"model\":\"tiny\"}",
        "POST /v1/load-model HTTP/1.1\r\nContent-Length: 0\r\nContent-Length: 16\r\n\r\n{\"model\":\"tiny\"}",
    }) |sent| {
        const r = try readAgainst(.{ .sent = sent, .limit_ms = 500 });
        defer freeRead(r);
        // The contract: routed with its whole body, or refused (400). Never routed with the body left behind.
        const whole = r.outcome == .request and std.mem.eql(u8, r.body, "{\"model\":\"tiny\"}");
        const refused = r.outcome == .bad_framing and std.mem.startsWith(u8, r.reply, "HTTP/1.1 400 ");
        if (!whole and !refused) {
            const hl = std.mem.indexOf(u8, sent, "Content-Length") orelse 0;
            std.debug.print("'{s}': outcome={s} routed body='{s}' ({d} B)\n", .{ sent[hl .. std.mem.indexOf(u8, sent, "\r\n\r\n") orelse sent.len], if (r.outcome) |x| @tagName(x) else "none", r.body, r.body.len });
            bad += 1;
        }
    }
    try std.testing.expectEqual(@as(usize, 0), bad);
}

/// A request head of exactly `total` bytes: `line`, one pad header, the blank line.
fn headOfSize(a: std.mem.Allocator, line: []const u8, extra: []const u8, total: usize) ![]u8 {
    const fixed = line.len + "X-Pad: ".len + "\r\n".len + extra.len + "\r\n".len;
    const pad = total - fixed;
    var out: std.ArrayList(u8) = .empty;
    try out.appendSlice(a, line);
    try out.appendSlice(a, "X-Pad: ");
    try out.appendNTimes(a, 'p', pad);
    try out.appendSlice(a, "\r\n");
    try out.appendSlice(a, extra);
    try out.appendSlice(a, "\r\n");
    std.debug.assert(out.items.len == total);
    return out.toOwnedSlice(a);
}

test "read: a HEAD refused by the reader (431, 413, 503 at a shutdown) carries no body" {
    const a = std.testing.allocator;
    var bad: usize = 0;
    const big = try headOfSize(a, "HEAD /health HTTP/1.1\r\n", "", 17_000);
    defer a.free(big);
    const previous = server_state.max_request_bytes.swap(4096, .monotonic);
    defer server_state.max_request_bytes.store(previous, .monotonic);
    for ([_]struct { what: []const u8, o: ReadOpts }{
        .{ .what = "431", .o = .{ .sent = big, .limit_ms = 1000 } },
        .{ .what = "413", .o = .{ .sent = "HEAD /v1/models HTTP/1.1\r\nContent-Length: 999999\r\n\r\n", .limit_ms = 1000 } },
        .{ .what = "503 shutdown", .o = .{ .sent = "HEAD /v1/models HTTP/1.1\r\nHost: x\r\n\r\n", .limit_ms = 1000, .shutdown_first = true } },
    }) |c| {
        const r = try readAgainst(c.o);
        defer freeRead(r);
        const body = http.responseBody(r.reply);
        if (!std.mem.startsWith(u8, r.reply, "HTTP/1.1 ") or body.len != 0) {
            std.debug.print("HEAD {s}: outcome={s} {d}-byte body: '{s}'\n", .{ c.what, if (r.outcome) |x| @tagName(x) else "none", body.len, body[0..@min(body.len, 120)] });
            bad += 1;
        }
    }
    try std.testing.expectEqual(@as(usize, 0), bad);
}

test "ws: a message of exactly the cap, its last fragment empty, is read, never refused as over it" {
    const a = std.testing.allocator;
    const pay: [4096]u8 = @splat('m');
    var bad: usize = 0;
    for ([_][]const []const u8{
        // 4096 bytes, then an empty final continuation.
        &.{ comptime clientFrame(0x01, &pay), comptime clientFrame(0x80, "") },
        // An empty first fragment, then 4096 bytes.
        &.{ comptime clientFrame(0x01, ""), comptime clientFrame(0x80, &pay) },
        // Control: 4096 bytes in two halves.
        &.{ comptime clientFrame(0x01, pay[0..2048]), comptime clientFrame(0x80, pay[2048..]) },
    }, 0..) |frames, i| {
        const sent = try std.mem.concat(a, u8, frames);
        defer a.free(sent);
        const r = try wsReadAgainst(.{ .sent = sent, .limit_ms = 0, .ws_limit = 4096, .half_close = true, .wait_ms = 2000 });
        if (r.messages != 1) {
            std.debug.print("ws exact-cap message {d}: messages={d} err={s}\n", .{ i, r.messages, if (r.err) |e| @errorName(e) else "none" });
            bad += 1;
        }
    }
    try std.testing.expectEqual(@as(usize, 0), bad);
}

test "read: chunk-size lines (extensions) count toward the request cap, so raw bytes stop near it" {
    const a = std.testing.allocator;
    const previous = server_state.max_request_bytes.swap(4096, .monotonic);
    defer server_state.max_request_bytes.store(previous, .monotonic);
    // Each chunk: an 80-byte size line (1 data byte and an extension), its byte, CRLF: 85 raw bytes per decoded byte.
    const chunk = "1;" ++ @as([78]u8, @splat('e')) ++ "\r\nA\r\n";
    var sent: std.ArrayList(u8) = .empty;
    defer sent.deinit(a);
    try sent.appendSlice(a, chunked_head);
    // 200 decoded bytes, far under the 4 KB cap, in 17 KB of raw bytes: 4x the cap.
    for (0..200) |_| try sent.appendSlice(a, chunk);
    try sent.appendSlice(a, "0\r\n\r\n");
    const r = try readAgainst(.{ .sent = sent.items, .limit_ms = 1000 });
    defer freeRead(r);
    if (r.outcome == .request) {
        std.debug.print("chunk extensions: {d} raw bytes under a 4096 B cap routed as a request of {d} B (body {d} B)\n", .{ sent.items.len, r.len orelse 0, r.body.len });
        return error.RawBytesUncapped;
    }
}

fn statusLineOf(reply: []const u8) []const u8 {
    return reply[0..@min(reply.len, std.mem.indexOf(u8, reply, "\r\n") orelse reply.len)];
}

test "read: a field name with whitespace before its colon, a folded line or a bare LF is a 400, never a body dropped" {
    // RFC 9112 §5.1: whitespace between a field name and its colon MUST be a 400. §5.2: an obs-fold MUST be a 400 or
    // read as SP ("1 6" is then no number, a 400). §2.2: a bare LF may end a line (then Content-Length is 16) or be
    // refused. The contract of the h15-1 test: routed with its whole body, or refused 400; never routed with it dropped.
    const body = "{\"model\":\"tiny\"}";
    var bad: usize = 0;
    for ([_][]const u8{
        "POST /v1/load-model HTTP/1.1\r\nContent-Length : 16\r\n\r\n" ++ body,
        "POST /v1/load-model HTTP/1.1\r\nContent-Length\t: 16\r\n\r\n" ++ body,
        "POST /v1/load-model HTTP/1.1\r\nContent-Length: 1\r\n 6\r\n\r\n" ++ body,
        "POST /v1/load-model HTTP/1.1\r\nContent-Length: 1\r\n\t6\r\n\r\n" ++ body,
        "POST /v1/load-model HTTP/1.1\r\nHost: x\nContent-Length: 16\r\n\r\n" ++ body,
        "POST /v1/load-model HTTP/1.1\r\nTransfer-Encoding : chunked\r\n\r\n10\r\n" ++ body ++ "\r\n0\r\n\r\n",
        "POST /v1/load-model HTTP/1.1\r\nHost: x\nTransfer-Encoding: chunked\r\n\r\n10\r\n" ++ body ++ "\r\n0\r\n\r\n",
    }) |sent| {
        const r = try readAgainst(.{ .sent = sent, .limit_ms = 500 });
        defer freeRead(r);
        const whole = r.outcome == .request and std.mem.eql(u8, r.body, body);
        const refused = std.mem.startsWith(u8, r.reply, "HTTP/1.1 400 ");
        if (!whole and !refused) {
            const he = std.mem.indexOf(u8, sent, "\r\n\r\n").?;
            std.debug.print("head '{f}': outcome={s} routed body='{s}' ({d} B) reply='{s}'\n", .{ std.zig.fmtString(sent[30..he]), if (r.outcome) |x| @tagName(x) else "none", r.body, r.body.len, statusLineOf(r.reply) });
            bad += 1;
        }
    }
    try std.testing.expectEqual(@as(usize, 0), bad);
}

test "read: Content-Length without space after colon is accepted and malformed Content-Length headers are 400, never dropped" {
    const body = "{\"model\":\"tiny2\"}";
    const ok = try readAgainst(.{
        .sent = "POST /v1/unload-model HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length:17\r\n\r\n" ++ body,
        .limit_ms = 500,
    });
    defer freeRead(ok);
    try std.testing.expect(ok.outcome == .request and std.mem.eql(u8, ok.body, body));
    var bad: usize = 0;
    for ([_][]const u8{
        "Content-Length : 17\r\n",
        "Content-Length\t:17\r\n",
        "Content-Length: 1\r\n 7\r\n",
        "X-A: b\nContent-Length: 17\r\n",
    }) |field| {
        const sent = try std.mem.concat(std.testing.allocator, u8, &.{ "POST /v1/unload-model HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n", field, "\r\n", body });
        defer std.testing.allocator.free(sent);
        const r = try readAgainst(.{ .sent = sent, .limit_ms = 500 });
        defer freeRead(r);
        const whole = r.outcome == .request and std.mem.eql(u8, r.body, body);
        const refused = std.mem.startsWith(u8, r.reply, "HTTP/1.1 400 ");
        if (!whole and !refused) bad += 1;
    }
    try std.testing.expectEqual(@as(usize, 0), bad);
}

test "read: a chunk size is hex digits alone: a sign, an underscore or a negative zero is a 400" {
    // RFC 9112 §7.1: chunk-size = 1*HEXDIG. The sibling rule http_head took for Content-Length ("1_6" and "+16" are a
    // 400, its own test): Zig's parseInt also reads '+', '_' and "-0".
    const body = "{\"model\":\"tiny\"}";
    var bad: usize = 0;
    for ([_][]const u8{
        "+10\r\n" ++ body ++ "\r\n0\r\n\r\n",
        "1_0\r\n" ++ body ++ "\r\n0\r\n\r\n",
        "10\r\n" ++ body ++ "\r\n-0\r\n\r\n",
        "10\r\n" ++ body ++ "\r\n+0\r\n\r\n",
        "0_10\r\n" ++ body ++ "\r\n0\r\n\r\n",
    }) |chunks| {
        const whole = try std.mem.concat(std.testing.allocator, u8, &.{ chunked_head, chunks });
        defer std.testing.allocator.free(whole);
        const r = try readAgainst(.{ .sent = whole, .limit_ms = 500 });
        defer freeRead(r);
        if (!std.mem.startsWith(u8, r.reply, "HTTP/1.1 400 ")) {
            std.debug.print("chunks '{f}': outcome={s} routed body='{s}' reply='{s}'\n", .{ std.zig.fmtString(chunks[0..@min(chunks.len, 8)]), if (r.outcome) |x| @tagName(x) else "none", r.body, statusLineOf(r.reply) });
            bad += 1;
        }
    }
    try std.testing.expectEqual(@as(usize, 0), bad);
}

test "read: a HEAD whose request line alone runs past 16 KB gets its 431 without a body" {
    // docs/server-http-apis.md: "a HEAD gets every refusal (431, 413, 501, 417, 400, the shutdown 503) without a body".
    const a = std.testing.allocator;
    const line = try std.mem.concat(a, u8, &.{ "HEAD /health?x=", &@as([17_000]u8, @splat('q')), " HTTP/1.1\r\n\r\n" });
    defer a.free(line);
    const r = try readAgainst(.{ .sent = line, .limit_ms = 1000 });
    defer freeRead(r);
    const body = http.responseBody(r.reply);
    if (!std.mem.startsWith(u8, r.reply, "HTTP/1.1 431 ") or body.len != 0) {
        std.debug.print("HEAD with a 17 KB target: outcome={s} reply='{s}' {d}-byte body: '{s}'\n", .{ if (r.outcome) |x| @tagName(x) else "none", statusLineOf(r.reply), body.len, body[0..@min(body.len, 120)] });
        return error.HeadBodySent;
    }
}

fn chunkedBodyOf(a: std.mem.Allocator, head: []const u8, payload: usize, chunk: usize) ![]u8 {
    var sent: std.ArrayList(u8) = .empty;
    errdefer sent.deinit(a);
    try sent.appendSlice(a, head);
    var left = payload;
    while (left > 0) {
        const n = @min(chunk, left);
        var size_buf: [20]u8 = undefined;
        try sent.appendSlice(a, try std.fmt.bufPrint(&size_buf, "{x}\r\n", .{n}));
        try sent.appendNTimes(a, 'b', n);
        try sent.appendSlice(a, "\r\n");
        left -= n;
    }
    try sent.appendSlice(a, "0\r\n\r\n");
    return sent.toOwnedSlice(a);
}

test "read: a chunked body of exactly the cap is read whatever its chunk size" {
    // docs/server-lifecycle.md: ByteBudget "charges decoded payload against the cap (a message of exactly the cap is
    // read)"; docs/server-http-apis.md: the cap includes "headers and the decoded chunked body". 1 MiB is the
    // smallest server.max_request_mb.
    const a = std.testing.allocator;
    const cap: usize = 1 << 20;
    const previous = server_state.max_request_bytes.swap(cap, .monotonic);
    defer server_state.max_request_bytes.store(previous, .monotonic);
    var bad: usize = 0;
    for ([_]usize{ 4096, 128, 64, 32, 16, 1 }) |chunk| {
        const sent = try chunkedBodyOf(a, chunked_head, cap - chunked_head.len, chunk);
        defer a.free(sent);
        const r = try readAgainst(.{ .sent = sent, .limit_ms = 2000, .wait_ms = 10_000 });
        defer freeRead(r);
        if (r.outcome != .request or r.body.len != cap - chunked_head.len) {
            std.debug.print("exact-cap chunked body in {d}-byte chunks ({d} raw B): outcome={s} reply='{s}'\n", .{ chunk, sent.len, if (r.outcome) |x| @tagName(x) else "none", statusLineOf(r.reply) });
            bad += 1;
        }
    }
    try std.testing.expectEqual(@as(usize, 0), bad);
}

test "read: a small chunked body in 1-byte chunks, far under the cap, is read" {
    // A 1 KiB body under a 4 KiB cap: the cap is on the decoded body (docs/server-http-apis.md).
    const a = std.testing.allocator;
    const previous = server_state.max_request_bytes.swap(4096, .monotonic);
    defer server_state.max_request_bytes.store(previous, .monotonic);
    var bad: usize = 0;
    for ([_]usize{ 1024, 2048 }) |n| {
        const sent = try chunkedBodyOf(a, chunked_head, n, 1);
        defer a.free(sent);
        const r = try readAgainst(.{ .sent = sent, .limit_ms = 1000 });
        defer freeRead(r);
        if (r.outcome != .request or r.body.len != n) {
            std.debug.print("{d}-byte body in 1-byte chunks under a 4096 B cap: outcome={s} reply='{s}'\n", .{ n, if (r.outcome) |x| @tagName(x) else "none", statusLineOf(r.reply) });
            bad += 1;
        }
    }
    try std.testing.expectEqual(@as(usize, 0), bad);
}

fn wsFragmentsOf(a: std.mem.Allocator, payload: usize, frag: usize) ![]u8 {
    const full = payload / frag;
    const rem = payload % frag;
    const full_hdr: usize = if (frag < 126) 6 else 8;
    const rem_hdr: usize = if (rem == 0) 0 else if (rem < 126) 6 else 8;
    const total = full * (full_hdr + frag) + rem_hdr + rem;
    const buf = try a.alloc(u8, total);
    errdefer a.free(buf);
    var pos: usize = 0;
    var left = payload;
    var first = true;
    while (left > 0) {
        const n = @min(frag, left);
        const fin: u8 = if (n == left) 0x80 else 0;
        const op: u8 = if (first) 0x01 else 0x00;
        first = false;
        if (n < 126) {
            @memcpy(buf[pos..][0..6], &[_]u8{ fin | op, 0x80 | @as(u8, @intCast(n)), 0, 0, 0, 0 });
            pos += 6;
        } else {
            @memcpy(buf[pos..][0..8], &[_]u8{ fin | op, 0x80 | 126, @as(u8, @intCast(n >> 8)), @as(u8, @intCast(n & 0xff)), 0, 0, 0, 0 });
            pos += 8;
        }
        @memset(buf[pos..][0..n], 'm');
        pos += n;
        left -= n;
    }
    return buf;
}

test "ws: a message of exactly the cap is read whatever its fragment size" {
    // docs/server-lifecycle.md: "a message of exactly the cap is read"; docs/server-http-apis.md: a WebSocket message
    // over the limit closes with 1009, so one at it must not.
    const cap: usize = 1 << 20;
    const Ctx = struct {
        frag: usize,
        bad: usize = 0,
        err: ?anyerror = null,
        fn run(self: *@This()) void {
            var w_gpa: std.heap.DebugAllocator(.{ .safety = true, .thread_safe = false, .stack_trace_frames = 0 }) = .{};
            defer if (w_gpa.deinit() != .ok and self.err == null) {
                self.err = error.MemoryLeakDetected;
            };
            const wa = w_gpa.allocator();
            const sent = wsFragmentsOf(wa, cap, self.frag) catch |e| {
                self.err = e;
                return;
            };
            defer wa.free(sent);
            const r = wsReadAgainst(.{ .sent = sent, .limit_ms = 0, .ws_limit = cap, .half_close = true, .wait_ms = 10_000 }) catch |e| {
                self.err = e;
                return;
            };
            self.bad = if (r.messages != 1) 1 else 0;
        }
    };
    var ctxs: [5]Ctx = undefined;
    var threads: [4]std.Thread = undefined;
    var spawned: usize = 0;
    const frags = [_]usize{ 4096, 128, 64, 32, 1 };
    for (frags, 0..) |frag, i| {
        ctxs[i] = .{ .frag = frag };
    }
    for (0..4) |i| {
        threads[spawned] = std.Thread.spawn(.{}, Ctx.run, .{&ctxs[i]}) catch {
            Ctx.run(&ctxs[i]);
            continue;
        };
        spawned += 1;
    }
    Ctx.run(&ctxs[4]);
    for (threads[0..spawned]) |t| t.join();
    var bad: usize = 0;
    for (ctxs) |c| {
        if (c.err) |e| return e;
        bad += c.bad;
    }
    try std.testing.expectEqual(@as(usize, 0), bad);
}

test "read: bytes sent past a request in the same write are kept for the connection, never dropped" {
    const frame = comptime clientFrame(0x89, "hi");
    for ([_][]const u8{
        "GET /v1/responses HTTP/1.1\r\nUpgrade: websocket\r\n\r\n",
        "POST /v1/completions HTTP/1.1\r\nContent-Length: 2\r\n\r\n{}",
        chunked_head ++ "2\r\n{}\r\n0\r\n\r\n",
    }) |head| {
        const t = std.testing;
        const sv = try widePair();
        var conn: Conn = undefined;
        Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, t.io);
        defer conn.close();
        defer _ = std.c.close(sv[1]);
        const sent = try std.mem.concat(t.allocator, u8, &.{ head, frame });
        defer t.allocator.free(sent);
        _ = std.c.send(sv[1], sent.ptr, sent.len, 0);
        const got = try readRequestWithin(t.allocator, &conn, 1000);
        try t.expect(got == .request);
        defer t.allocator.free(got.request.buf);
        try t.expectEqualStrings(frame, got.request.buf[got.request.end..]);
    }
}

test "ws: a frame stalled mid-payload is dropped at the frame read limit" {
    const r = try wsReadAgainst(.{ .sent = comptime clientFrame(0x81, &@as([20_000]u8, @splat('w')))[0..18_000], .limit_ms = 0, .ws_frame_limit_ms = 200, .wait_ms = 3000 });
    if (!r.returned or r.err == null or r.err.? != error.ReadStalled) {
        std.debug.print("a half frame under a 200 ms frame limit: returned={any} err={s}\n", .{ r.returned, if (r.err) |e| @errorName(e) else "none" });
        return error.HalfFrameHeld;
    }
}

test "read: RFC 9112 framing statuses: chunked not last is a 400, Transfer-Encoding on HTTP/1.0 is faulty" {
    // RFC 9112 §6.3 (4): Transfer-Encoding whose final coding is not chunked: MUST 400 and close. §6.1: Transfer-Encoding
    // in an HTTP/1.0 request MUST be treated as faulty framing.
    var bad: usize = 0;
    for ([_][]const u8{
        "POST /v1/completions HTTP/1.1\r\nTransfer-Encoding: chunked, gzip\r\n\r\n2\r\n{}\r\n0\r\n\r\n",
        "POST /v1/completions HTTP/1.1\r\nTransfer-Encoding: gzip\r\n\r\n{}",
        "POST /v1/completions HTTP/1.0\r\nTransfer-Encoding: chunked\r\n\r\n2\r\n{}\r\n0\r\n\r\n",
    }) |sent| {
        const r = try readAgainst(.{ .sent = sent, .limit_ms = 500 });
        defer freeRead(r);
        if (!std.mem.startsWith(u8, r.reply, "HTTP/1.1 400 ")) {
            const he = std.mem.indexOf(u8, sent, "\r\n\r\n").?;
            std.debug.print("'{f}': outcome={s} reply='{s}'\n", .{ std.zig.fmtString(sent[0..he]), if (r.outcome) |x| @tagName(x) else "none", statusLineOf(r.reply) });
            bad += 1;
        }
    }
    try std.testing.expectEqual(@as(usize, 0), bad);
}

pub fn fillSocketNonBlocking(fd: std.posix.fd_t) void {
    const fl = std.posix.system.fcntl(fd, std.posix.F.GETFL, @as(usize, 0));
    if (fl < 0) return;
    const nonblock: usize = @as(u32, @bitCast(std.c.O{ .NONBLOCK = true }));
    _ = std.posix.system.fcntl(fd, std.posix.F.SETFL, @as(usize, @intCast(fl)) | nonblock);
    defer _ = std.posix.system.fcntl(fd, std.posix.F.SETFL, @as(usize, @intCast(fl)));
    var fill: [1024]u8 = @splat('x');
    for (0..256) |_| {
        if (std.c.send(fd, &fill, fill.len, 0) <= 0) break;
    }
    var one: [1]u8 = .{'x'};
    for (0..2048) |_| {
        if (std.c.send(fd, &one, 1, 0) <= 0) break;
    }
}

test "SocketWriter: a shutdown wakes a write blocked on a full socket buffer and close does not wait out a second send limit" {
    const t = std.testing;
    const prev_limit = send_limit_ms;
    send_limit_ms = 2000;
    defer send_limit_ms = prev_limit;
    const prev_shutdown = server_state.shutdown_requested.swap(false, .acq_rel);
    defer {
        server_state.shutdown_requested.store(prev_shutdown, .release);
        server_state.drainShutdownWakeIfNotRequested();
    }
    _ = server_state.ensureShutdownWake();
    server_state.drainShutdownWakeIfNotRequested();

    var sv: [2]std.posix.fd_t = undefined;
    try t.expectEqual(@as(c_int, 0), std.c.socketpair(std.posix.AF.UNIX, std.posix.SOCK.STREAM, 0, &sv));
    defer _ = std.c.close(sv[1]);
    const small: c_int = 2048;
    _ = std.c.setsockopt(sv[0], std.posix.SOL.SOCKET, std.posix.SO.SNDBUF, std.mem.asBytes(&small), @sizeOf(c_int));
    _ = std.c.setsockopt(sv[1], std.posix.SOL.SOCKET, std.posix.SO.RCVBUF, std.mem.asBytes(&small), @sizeOf(c_int));
    fillSocketNonBlocking(sv[0]);

    var conn: Conn = undefined;
    Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, t.io);
    const State = struct {
        conn: *Conn,
        peer: std.posix.fd_t,
        started: std.Io.Event = .unset,
        done: std.Io.Event = .unset,
        write_err: ?anyerror = null,
        flushes_in_close: u32 = 0,
        watchdog_fired: std.atomic.Value(bool) = .init(false),
        fn run(s: *@This()) void {
            var chunk: [4096]u8 = @splat('y');
            s.started.set(s.conn.io);
            s.conn.writeAll(&chunk) catch |e| {
                s.write_err = e;
            };
            const before = Conn.close_flushes_for_test.load(.acquire);
            s.conn.close();
            s.flushes_in_close = Conn.close_flushes_for_test.load(.acquire) - before;
            s.done.set(s.conn.io);
        }
        fn watch(s: *@This()) void {
            s.done.waitTimeout(s.conn.io, .{ .duration = .{ .raw = .fromMilliseconds(10_000), .clock = .awake } }) catch {
                s.watchdog_fired.store(true, .release);
                _ = std.c.shutdown(s.peer, std.posix.SHUT.RDWR);
            };
        }
    };
    var st: State = .{ .conn = &conn, .peer = sv[1] };
    const th = try std.Thread.spawn(.{}, State.run, .{&st});
    const wd = try std.Thread.spawn(.{}, State.watch, .{&st});
    st.started.waitUncancelable(t.io);
    server_state.shutdown_requested.store(true, .release);
    server_state.wakeShutdown();
    th.join();
    wd.join();
    if (st.watchdog_fired.load(.acquire)) {
        std.debug.print("SocketWriter writeAll/close waiting on shutdown did not return within 10000 ms\n", .{});
        return error.WriteOutlivedShutdown;
    }
    try t.expectEqual(@as(?anyerror, error.WriteFailed), st.write_err);
    try t.expectEqual(@as(?anyerror, error.Shutdown), conn.write_state.err);
    try t.expectEqual(@as(u32, 0), st.flushes_in_close);
}

test "Conn.close does not wait out a second send limit after a write fails" {
    const t = std.testing;
    const prev_limit = send_limit_ms;
    send_limit_ms = 300;
    defer send_limit_ms = prev_limit;
    const prev_linger = Conn.linger_ms;
    Conn.linger_ms = 10;
    defer Conn.linger_ms = prev_linger;
    var sv: [2]std.posix.fd_t = undefined;
    try t.expectEqual(@as(c_int, 0), std.c.socketpair(std.posix.AF.UNIX, std.posix.SOCK.STREAM, 0, &sv));
    defer _ = std.c.close(sv[1]);
    const small: c_int = 2048;
    _ = std.c.setsockopt(sv[0], std.posix.SOL.SOCKET, std.posix.SO.SNDBUF, std.mem.asBytes(&small), @sizeOf(c_int));
    _ = std.c.setsockopt(sv[1], std.posix.SOL.SOCKET, std.posix.SO.RCVBUF, std.mem.asBytes(&small), @sizeOf(c_int));
    fillSocketNonBlocking(sv[0]);

    var conn: Conn = undefined;
    Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, t.io);
    conn.length_framed = true;
    var chunk: [4096]u8 = @splat('y');
    try t.expectError(error.WriteFailed, conn.writeAll(&chunk));
    try t.expectEqual(@as(?anyerror, error.SendTimedOut), conn.write_state.err);
    const Watch = struct {
        io: std.Io,
        peer: std.posix.fd_t,
        done: std.Io.Event = .unset,
        fired: std.atomic.Value(bool) = .init(false),
        fn run(w: *@This()) void {
            w.done.waitTimeout(w.io, .{ .duration = .{ .raw = .fromMilliseconds(10_000), .clock = .awake } }) catch {
                w.fired.store(true, .release);
                _ = std.c.shutdown(w.peer, std.posix.SHUT.RDWR);
            };
        }
    };
    var watch: Watch = .{ .io = t.io, .peer = sv[1] };
    const wd = try std.Thread.spawn(.{}, Watch.run, .{&watch});
    const flushes_before = Conn.close_flushes_for_test.load(.acquire);
    conn.close();
    watch.done.set(t.io);
    wd.join();
    if (watch.fired.load(.acquire)) {
        std.debug.print("Conn.close after write failure did not return within 10000 ms\n", .{});
        return error.CloseWaitedSecondSendLimit;
    }
    try t.expectEqual(flushes_before, Conn.close_flushes_for_test.load(.acquire));
}

test "readRequest: a client that drips a Content-Length or chunked body past the absolute deadline is dropped" {
    const head = "POST /v1/chat/completions HTTP/1.1\r\n";
    // Each body needs 500 bytes, dripped at 1 byte per 10 ms under a 60 ms limit: without an absolute
    // body deadline, every 10 ms drip would reset the 60 ms per-read timeout and hold the socket open.
    try std.testing.expect(try readerGivesUp(head ++ "Content-Length: 500\r\n\r\n{}", 60, 10));
    try std.testing.expect(try readerGivesUp(head ++ "Transfer-Encoding: chunked\r\n\r\n1f4\r\n{}", 60, 10));
}

test "chunked decoder: an unterminated trailer line trips FramingOverAllowance at the framing cap" {
    const t = std.testing;
    var d: ChunkDecoder = .{};
    var budget = ByteBudget.init(1024);
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(t.allocator);

    _ = try d.feed(t.allocator, &out, "0\r\n", &budget);
    try t.expect(d.state == .trailer);
    var junk: [9000]u8 = undefined;
    @memset(&junk, 'a');
    try t.expectError(error.FramingOverAllowance, d.feed(t.allocator, &out, &junk, &budget));
}

test "readRequest: chunked head exceeding max_request_bytes is refused 413 and expired head deadline stalls immediately" {
    const t = std.testing;
    const prev_max = server_state.max_request_bytes.swap(32, .monotonic);
    defer _ = server_state.max_request_bytes.swap(prev_max, .monotonic);

    // Chunked head > max_request_bytes (32) must be refused 413 even for an empty 0-byte body.
    {
        var sv: [2]std.posix.fd_t = undefined;
        try t.expectEqual(@as(c_int, 0), std.c.socketpair(std.posix.AF.UNIX, std.posix.SOCK.STREAM, 0, &sv));
        var conn: Conn = undefined;
        Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, t.io);
        defer conn.close();
        defer _ = std.c.close(sv[1]);

        const req = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n";
        _ = std.c.send(sv[1], req.ptr, req.len, 0);
        const got = try readRequestWithin(t.allocator, &conn, 1000);
        try t.expect(got == .refused);
        var resp: [64]u8 = undefined;
        const rn = std.c.recv(sv[1], &resp, resp.len, 0);
        try t.expect(rn > 0);
        try t.expect(std.mem.startsWith(u8, resp[0..@intCast(rn)], "HTTP/1.1 413 "));
    }

    // Expired header deadline (limit_ms = 0) must return .stalled immediately even when bytes are readable.
    {
        var sv: [2]std.posix.fd_t = undefined;
        try t.expectEqual(@as(c_int, 0), std.c.socketpair(std.posix.AF.UNIX, std.posix.SOCK.STREAM, 0, &sv));
        var conn: Conn = undefined;
        Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, t.io);
        defer conn.close();
        defer _ = std.c.close(sv[1]);

        const partial = "POST /v1/chat/completions HTTP/1.1\r\n";
        _ = std.c.send(sv[1], partial.ptr, partial.len, 0);
        const got = try readRequestWithin(t.allocator, &conn, 0);
        try t.expect(got == .stalled);
    }
}

test "L-25: CORS headers allow Anthropic and OpenAI SDK headers and DELETE on open routes while keeping restricted routes excluded" {
    const t = std.testing;
    // Open route response (e.g. OPTIONS preflight on /v1/messages or /v1/chat/completions).
    {
        var sv: [2]std.posix.fd_t = undefined;
        try t.expectEqual(@as(c_int, 0), std.c.socketpair(std.posix.AF.UNIX, std.posix.SOCK.STREAM, 0, &sv));
        defer _ = std.c.close(sv[1]);
        var conn: Conn = undefined;
        Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, t.io);
        conn.cors_restricted = false;
        try sendResponse(&conn, "204 No Content", "text/plain", "");
        _ = std.c.close(sv[0]);
        var buf: [2048]u8 = undefined;
        const raw = readAllFromPair(sv[1], &buf);
        try t.expect(std.mem.indexOf(u8, raw, "Access-Control-Allow-Origin: *\r\n") != null);
        try t.expect(std.mem.indexOf(u8, raw, "DELETE") != null);
        for ([_][]const u8{
            "Content-Type",
            "Authorization",
            "x-api-key",
            "anthropic-version",
            "anthropic-dangerous-direct-browser-access",
            "x-stainless-lang",
            "x-stainless-os",
            "x-stainless-runtime",
        }) |hdr| {
            try t.expect(std.mem.indexOf(u8, raw, hdr) != null);
        }
    }
    // Restricted route (e.g. /v1/responses/{id}, /v1/responses/compact, /v1/tools) must still omit wildcard CORS.
    {
        var sv: [2]std.posix.fd_t = undefined;
        try t.expectEqual(@as(c_int, 0), std.c.socketpair(std.posix.AF.UNIX, std.posix.SOCK.STREAM, 0, &sv));
        defer _ = std.c.close(sv[1]);
        var conn: Conn = undefined;
        Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, t.io);
        conn.cors_restricted = true;
        try sendResponse(&conn, "204 No Content", "text/plain", "");
        _ = std.c.close(sv[0]);
        var buf: [2048]u8 = undefined;
        const raw = readAllFromPair(sv[1], &buf);
        try t.expect(std.mem.indexOf(u8, raw, "Access-Control-Allow-Origin:") == null);
        try t.expect(std.mem.indexOf(u8, raw, "Access-Control-Allow-Headers:") == null);
    }
}

test "M-48: readHeadWithin parses headers with zero heap allocation and defers body read to readBodyWithin" {
    const t = std.testing;
    // 1. Valid head with a multi-MB Content-Length and no body bytes sent: readHeadWithin
    //    succeeds immediately under failing_allocator (zero heap allocations) without waiting for body bytes.
    {
        const sv = try widePair();
        var conn: Conn = undefined;
        Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, t.io);
        defer conn.close();
        defer _ = std.c.close(sv[1]);

        const head_wire = "POST /v1/messages HTTP/1.1\r\nHost: localhost\r\nContent-Length: 33554432\r\n\r\n";
        _ = std.c.send(sv[1], head_wire.ptr, head_wire.len, 0);

        var hdr_buf: [MAX_HEAD_BYTES]u8 = undefined;
        const out = try readHeadWithin(t.failing_allocator, &conn, &hdr_buf, 1000);
        try t.expect(out == .head);
        try t.expectEqualStrings(head_wire, out.head.head());
        try t.expectEqual(@as(usize, 0), out.head.leftover().len);
        try t.expectEqual(http.Api.anthropic, conn.api);
    }

    // 2. Head + partial/full body arriving in one write: readHeadWithin preserves leftover bytes
    //    and readBodyWithin assembles the complete body (both Content-Length and chunked).
    for ([_]struct { wire: []const u8, body: []const u8 }{
        .{ .wire = "POST /v1/completions HTTP/1.1\r\nHost: x\r\nContent-Length: 13\r\n\r\n{\"ok\":true,1}", .body = "{\"ok\":true,1}" },
        .{ .wire = chunked_head ++ "5\r\nhello\r\n6\r\n world\r\n0\r\n\r\n", .body = "hello world" },
    }) |case| {
        const sv = try widePair();
        var conn: Conn = undefined;
        Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, t.io);
        defer conn.close();
        defer _ = std.c.close(sv[1]);

        _ = std.c.send(sv[1], case.wire.ptr, case.wire.len, 0);
        var hdr_buf: [MAX_HEAD_BYTES]u8 = undefined;
        const head_out = try readHeadWithin(t.failing_allocator, &conn, &hdr_buf, 1000);
        try t.expect(head_out == .head);
        try t.expect(head_out.head.leftover().len > 0);

        const body_out = try readBodyWithin(t.allocator, &conn, head_out.head, 1000);
        try t.expect(body_out == .request);
        defer t.allocator.free(body_out.request.buf);
        try t.expectEqualStrings(case.body, body_out.request.buf[body_out.request.header_end..body_out.request.end]);
    }
}

/// `readHeadWithin` then `readBodyWithinLimit` over a socketpair the client sent `wire` whole, and the reply the
/// server wrote. A request that was read is freed here, so only its tag is kept.
const WholeRead = struct { outcome: std.meta.Tag(ReadOutcome), reply: []u8 };

fn readWholeRequestForTest(wire: []const u8) !WholeRead {
    const t = std.testing;
    const sv = try widePair();
    var conn: Conn = undefined;
    Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, t.io);
    defer conn.close();
    defer _ = std.c.close(sv[1]);
    _ = std.c.send(sv[1], wire.ptr, wire.len, 0);
    var hdr_buf: [MAX_HEAD_BYTES]u8 = undefined;
    const head_out = try readHeadWithin(t.allocator, &conn, &hdr_buf, 1000);
    const outcome: ReadOutcome = switch (head_out) {
        .head => |h| blk: {
            const o = try readBodyWithinLimit(t.allocator, &conn, h, 1000, server_state.max_request_bytes.load(.monotonic));
            if (o == .request) t.allocator.free(o.request.buf);
            break :blk o;
        },
        else => .closed,
    };
    return .{ .outcome = std.meta.activeTag(outcome), .reply = try drainReply(t.allocator, sv[1]) };
}

test "read: an Expect the server does not support is a 417 even when the body came with the head" {
    const t = std.testing;
    for ([_][]const u8{
        "POST /v1/completions HTTP/1.1\r\nHost: x\r\nExpect: 200-ok\r\nContent-Length: 2\r\n\r\n{}",
        "POST /v1/completions HTTP/1.1\r\nHost: x\r\nExpect: 200-ok\r\nTransfer-Encoding: chunked\r\n\r\n2\r\n{}\r\n0\r\n\r\n",
        "POST /v1/completions HTTP/1.1\r\nHost: x\r\nExpect: 100-continue, 200-ok\r\nContent-Length: 2\r\n\r\n{}",
    }) |wire| {
        const r = try readWholeRequestForTest(wire);
        defer t.allocator.free(r.reply);
        if (r.outcome != .refused) {
            std.debug.print("an unsupported Expect was not refused: {s}\n", .{wire});
            return error.ExpectAccepted;
        }
        try t.expect(std.mem.startsWith(u8, r.reply, "HTTP/1.1 417 Expectation Failed\r\n"));
        try t.expect(std.mem.indexOf(u8, r.reply, "100 Continue") == null);
    }
}

test "read: Expect 100-continue with the body already arrived is read without an interim answer" {
    const t = std.testing;
    const r = try readWholeRequestForTest("POST /v1/completions HTTP/1.1\r\nHost: x\r\nExpect: 100-continue\r\nContent-Length: 2\r\n\r\n{}");
    defer t.allocator.free(r.reply);
    try t.expect(r.outcome == .request);
    try t.expectEqual(@as(usize, 0), r.reply.len);
}

/// `readHeadWithin` on `head_wire` alone, then `readBodyWithinLimit` in a thread while the client sends `body` after
/// `wait_ms`; the reply the server wrote before the body went out, and the outcome.
const SplitRead = struct { outcome: std.meta.Tag(ReadOutcome), interim: []u8 };

fn readSplitRequestForTest(head_wire: []const u8, body: []const u8, wait_ms: u64) !SplitRead {
    const t = std.testing;
    const sv = try widePair();
    var conn: Conn = undefined;
    Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, t.io);
    defer conn.close();
    defer _ = std.c.close(sv[1]);
    _ = std.c.send(sv[1], head_wire.ptr, head_wire.len, 0);
    var hdr_buf: [MAX_HEAD_BYTES]u8 = undefined;
    const head_out = try readHeadWithin(t.allocator, &conn, &hdr_buf, 1000);
    try t.expect(head_out == .head);
    const State = struct { done: std.atomic.Value(bool) = .init(false), outcome: ?ReadOutcome = null };
    var st: State = .{};
    const reader = try std.Thread.spawn(.{}, struct {
        fn run(c: *Conn, h: RequestHead, s: *State) void {
            s.outcome = readBodyWithin(t.allocator, c, h, 5000) catch null;
            s.done.store(true, .release);
        }
    }.run, .{ &conn, head_out.head, &st });
    var interim: std.ArrayList(u8) = .empty;
    errdefer interim.deinit(t.allocator);
    var buf: [64]u8 = undefined;
    var waited: u64 = 0;
    // Wait for the interim answer to end, or for `wait_ms` when none comes.
    while (waited < wait_ms and !std.mem.endsWith(u8, interim.items, "\r\n\r\n")) : (waited += 1) {
        const n = std.c.recv(sv[1], &buf, buf.len, std.posix.MSG.DONTWAIT);
        if (n > 0) try interim.appendSlice(t.allocator, buf[0..@intCast(n)]);
        std.Io.sleep(t.io, .fromMilliseconds(1), .real) catch {};
    }
    _ = std.c.send(sv[1], body.ptr, body.len, 0);
    while (!st.done.load(.acquire)) std.Io.sleep(t.io, .fromMilliseconds(1), .real) catch {};
    reader.join();
    const outcome: ReadOutcome = st.outcome orelse .closed;
    if (outcome == .request) t.allocator.free(outcome.request.buf);
    return .{ .outcome = std.meta.activeTag(outcome), .interim = try interim.toOwnedSlice(t.allocator) };
}

test "read: Expect 100-continue is answered before a body still to come" {
    const t = std.testing;
    const r = try readSplitRequestForTest("POST /v1/completions HTTP/1.1\r\nHost: x\r\nExpect: 100-continue\r\nContent-Length: 2\r\n\r\n", "{}", 5000);
    defer t.allocator.free(r.interim);
    try t.expect(std.mem.startsWith(u8, r.interim, "HTTP/1.1 100 Continue\r\n\r\n"));
    try t.expect(r.outcome == .request);
}

test "read: an empty Expect list element is ignored, never a 417" {
    const t = std.testing;
    const r = try readSplitRequestForTest("POST /v1/completions HTTP/1.1\r\nHost: x\r\nExpect: 100-continue,\r\nContent-Length: 2\r\n\r\n", "{}", 5000);
    defer t.allocator.free(r.interim);
    try t.expect(std.mem.startsWith(u8, r.interim, "HTTP/1.1 100 Continue\r\n\r\n"));
    try t.expect(r.outcome == .request);
}

test "read: a body sent after a head with no Expect gets no interim answer" {
    const t = std.testing;
    // RFC 9110 §15.2.1: a server sends no 100 Continue to a request that did not ask for one.
    const r = try readSplitRequestForTest("POST /v1/completions HTTP/1.1\r\nHost: x\r\nContent-Length: 2\r\n\r\n", "{}", 100);
    defer t.allocator.free(r.interim);
    try t.expectEqual(@as(usize, 0), r.interim.len);
    try t.expect(r.outcome == .request);
}

test "ChunkDecoder rejects bare LF in Transfer-Encoding: chunked (RFC 9112 §7.1)" {
    const t = std.testing;
    // Bare LF on size line, chunk-data terminator, or final trailer terminator must all be refused (400).
    for ([_][]const u8{
        chunked_head ++ "5\nhello\n0\n\n",
        chunked_head ++ "5\r\nhello\n0\r\n\r\n",
        chunked_head ++ "5\r\nhello\r\n0\r\n\n",
        chunked_head ++ "5\r\nhello\r\n0\r\nX-Trail: 1\n\r\n",
    }) |wire| {
        const sv = try widePair();
        var conn: Conn = undefined;
        Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, t.io);
        defer conn.close();
        defer _ = std.c.close(sv[1]);

        _ = std.c.send(sv[1], wire.ptr, wire.len, 0);
        _ = std.c.shutdown(sv[1], std.c.SHUT.WR);

        const out = try readRequestWithin(t.allocator, &conn, 1000);
        if (out == .request) t.allocator.free(out.request.buf);
        try t.expectEqual(std.meta.Tag(ReadOutcome).refused, std.meta.activeTag(out));
    }
}

test "import reader enforces its reserved length independently of the general request limit" {
    var wire: TestWire = undefined;
    try wire.init();
    defer wire.deinit();
    var buf: [MAX_HEAD_BYTES]u8 = undefined;
    const header = "POST /v1/cache/import HTTP/1.1\r\nContent-Length: 4\r\n\r\n";
    @memcpy(buf[0..header.len], header);
    @memcpy(buf[header.len..][0..4], "snap");
    const req: RequestHead = .{ .buf = &buf, .header_end = header.len, .total_read = header.len + 4 };
    try std.testing.expect(try readBodyWithinLimit(std.testing.allocator, &wire.conn, req, 50, header.len + 3) == .refused);
    const ok = try readBodyWithinLimit(std.testing.allocator, &wire.conn, req, 50, header.len + 4);
    try std.testing.expect(ok == .request);
    defer std.testing.allocator.free(ok.request.buf);
    try std.testing.expectEqualStrings("snap", ok.request.buf[ok.request.header_end..ok.request.end]);
}

test "Conn.close closes immediately for silent/stalled sockets and errored streams, and lingers briefly on WebSocket sessions" {
    const t = std.testing;
    const was_shutdown = server_state.shutdown_requested.swap(false, .acq_rel);
    defer {
        server_state.shutdown_requested.store(was_shutdown, .release);
        server_state.drainShutdownWakeIfNotRequested();
    }
    server_state.drainShutdownWakeIfNotRequested();

    const Watch = struct {
        io: std.Io,
        peer: std.posix.fd_t,
        timeout_ms: i64,
        done: std.Io.Event = .unset,
        fired: std.atomic.Value(bool) = .init(false),
        fn run(w: *@This()) void {
            w.done.waitTimeout(w.io, .{ .duration = .{ .raw = .fromMilliseconds(w.timeout_ms), .clock = .awake } }) catch {
                w.fired.store(true, .release);
                _ = std.c.shutdown(w.peer, std.posix.SHUT.RDWR);
            };
        }
    };

    // (a) Silent/stalled socket with no response started (`!length_framed and !sse_headers_sent and ws_mode == null`)
    //     skips poll completely (does not even wait out `linger_ms`, let alone `CLOSE_WAIT_MS`).
    {
        const prev_linger = Conn.linger_ms;
        Conn.linger_ms = 5_000;
        defer Conn.linger_ms = prev_linger;
        var sv: [2]std.posix.fd_t = undefined;
        try t.expectEqual(@as(c_int, 0), std.c.socketpair(std.posix.AF.UNIX, std.posix.SOCK.STREAM, 0, &sv));
        defer _ = std.c.close(sv[1]);

        var conn: Conn = undefined;
        Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, t.io);
        var watch: Watch = .{ .io = t.io, .peer = sv[1], .timeout_ms = 1_500 };
        const wd = try std.Thread.spawn(.{}, Watch.run, .{&watch});
        conn.close();
        watch.done.set(t.io);
        wd.join();
        try t.expect(!watch.fired.load(.acquire));
    }

    // (b) Active SSE stream (`sse_headers_sent == true, length_framed == false`) with a real write failure
    //     (`write_state.err == error.SendTimedOut`) or `peer_gone == true` closes immediately while peer stays open.
    for ([_]bool{ false, true }) |via_peer_gone| {
        const prev_limit = send_limit_ms;
        send_limit_ms = 50;
        defer send_limit_ms = prev_limit;
        const prev_linger = Conn.linger_ms;
        Conn.linger_ms = 5_000;
        defer Conn.linger_ms = prev_linger;
        var sv: [2]std.posix.fd_t = undefined;
        try t.expectEqual(@as(c_int, 0), std.c.socketpair(std.posix.AF.UNIX, std.posix.SOCK.STREAM, 0, &sv));
        defer _ = std.c.close(sv[1]);

        var conn: Conn = undefined;
        Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, t.io);
        conn.sse_headers_sent = true;
        if (via_peer_gone) {
            conn.peer_gone = true;
        } else {
            const small: c_int = 2048;
            _ = std.c.setsockopt(sv[0], std.posix.SOL.SOCKET, std.posix.SO.SNDBUF, std.mem.asBytes(&small), @sizeOf(c_int));
            _ = std.c.setsockopt(sv[1], std.posix.SOL.SOCKET, std.posix.SO.RCVBUF, std.mem.asBytes(&small), @sizeOf(c_int));
            fillSocketNonBlocking(sv[0]);
            var chunk: [4096]u8 = @splat('y');
            try t.expectError(error.WriteFailed, conn.writeAll(&chunk));
            try t.expectEqual(@as(?anyerror, error.SendTimedOut), conn.write_state.err);
        }
        var watch: Watch = .{ .io = t.io, .peer = sv[1], .timeout_ms = 1_500 };
        const wd = try std.Thread.spawn(.{}, Watch.run, .{&watch});
        conn.close();
        watch.done.set(t.io);
        wd.join();
        try t.expect(!watch.fired.load(.acquire));
    }

    // (c) WebSocket session (`ws_mode != null`, `length_framed == false`) uses `linger_ms`, not `CLOSE_WAIT_MS`.
    {
        const prev_linger = Conn.linger_ms;
        Conn.linger_ms = 20;
        defer Conn.linger_ms = prev_linger;
        var sv: [2]std.posix.fd_t = undefined;
        try t.expectEqual(@as(c_int, 0), std.c.socketpair(std.posix.AF.UNIX, std.posix.SOCK.STREAM, 0, &sv));
        defer _ = std.c.close(sv[1]);

        var dummy: u8 = 0;
        var bridge: WsBridge = .{
            .impl = &dummy,
            .sendTextFn = struct {
                fn send(_: *anyopaque, _: []const u8) anyerror!void {}
            }.send,
        };
        var conn: Conn = undefined;
        Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, t.io);
        conn.ws_mode = &bridge;
        var watch: Watch = .{ .io = t.io, .peer = sv[1], .timeout_ms = 1_500 };
        const wd = try std.Thread.spawn(.{}, Watch.run, .{&watch});
        conn.close();
        watch.done.set(t.io);
        wd.join();
        try t.expect(!watch.fired.load(.acquire));
    }
}

test "noteRequestLine: early errors (431, 400, 503) on /v1/internal/* and /v1/cache/* omit wildcard CORS" {
    const a = std.testing.allocator;
    const t = std.testing;
    for ([_][]const u8{ "/v1/internal/foo", "/v1/internal/mode?x=1", "/v1/cache/bar", "/v1/cache/export?id=1" }) |target| {
        const line_431 = try std.fmt.allocPrint(a, "GET {s} HTTP/1.1\r\n", .{target});
        defer a.free(line_431);
        const big = try headOfSize(a, line_431, "", 17_000);
        defer a.free(big);
        const bad_head = try std.fmt.allocPrint(a, "POST {s} HTTP/1.1\r\nBad Header : 1\r\n\r\n", .{target});
        defer a.free(bad_head);
        const shut_req = try std.fmt.allocPrint(a, "POST {s} HTTP/1.1\r\nHost: localhost\r\n\r\n", .{target});
        defer a.free(shut_req);

        for ([_]struct { prefix: []const u8, o: ReadOpts }{
            .{ .prefix = "HTTP/1.1 431 ", .o = .{ .sent = big, .limit_ms = 1000 } },
            .{ .prefix = "HTTP/1.1 400 ", .o = .{ .sent = bad_head, .limit_ms = 1000 } },
            .{ .prefix = "HTTP/1.1 503 ", .o = .{ .sent = shut_req, .limit_ms = 1000, .shutdown_first = true } },
        }) |case| {
            const r = try readAgainst(case.o);
            defer freeRead(r);
            try t.expect(std.mem.startsWith(u8, r.reply, case.prefix));
            try t.expect(std.mem.indexOf(u8, r.reply, "Access-Control-Allow-Origin:") == null);
        }
    }

    // Contrast: an open route still receives wildcard CORS on early errors.
    const open_bad = try readAgainst(.{ .sent = "POST /v1/chat/completions HTTP/1.1\r\nBad Header : 1\r\n\r\n", .limit_ms = 1000 });
    defer freeRead(open_bad);
    try t.expect(std.mem.startsWith(u8, open_bad.reply, "HTTP/1.1 400 "));
    try t.expect(std.mem.indexOf(u8, open_bad.reply, "Access-Control-Allow-Origin: *\r\n") != null);
}

test "SocketWriter.drain short-circuits immediately when w.err is latched without writing or stalling" {
    const t = std.testing;
    const prev_limit = send_limit_ms;
    send_limit_ms = 30;
    defer send_limit_ms = prev_limit;

    var sv: [2]std.posix.fd_t = undefined;
    try t.expectEqual(@as(c_int, 0), std.c.socketpair(std.posix.AF.UNIX, std.posix.SOCK.STREAM, 0, &sv));
    defer _ = std.c.close(sv[1]);

    const small: c_int = 2048;
    _ = std.c.setsockopt(sv[0], std.posix.SOL.SOCKET, std.posix.SO.SNDBUF, std.mem.asBytes(&small), @sizeOf(c_int));
    _ = std.c.setsockopt(sv[1], std.posix.SOL.SOCKET, std.posix.SO.RCVBUF, std.mem.asBytes(&small), @sizeOf(c_int));
    fillSocketNonBlocking(sv[0]);

    var conn: Conn = undefined;
    Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, t.io);
    defer _ = std.c.close(sv[0]);

    var chunk: [4096]u8 = @splat('y');
    try t.expectError(error.WriteFailed, conn.writeAll(&chunk));
    try t.expectEqual(@as(?anyerror, error.SendTimedOut), conn.write_state.err);

    // Simulate a slow peer resuming reads so the socket buffer becomes writable again.
    {
        const fl = std.posix.system.fcntl(sv[1], std.posix.F.GETFL, @as(usize, 0));
        try t.expect(fl >= 0);
        const nonblock: usize = @as(u32, @bitCast(std.c.O{ .NONBLOCK = true }));
        _ = std.posix.system.fcntl(sv[1], std.posix.F.SETFL, @as(usize, @intCast(fl)) | nonblock);
        defer _ = std.posix.system.fcntl(sv[1], std.posix.F.SETFL, @as(usize, @intCast(fl)));
        var drain_buf: [4096]u8 = undefined;
        while (std.c.recv(sv[1], &drain_buf, drain_buf.len, 0) > 0) {}
    }

    // Even with a large send limit and a writable socket, follow-up writes must fail immediately
    // with zero bytes written and preserve the original latched error.
    send_limit_ms = 5_000;
    const t0 = nowMsMonotonic(t.io);
    try t.expectError(error.WriteFailed, conn.writeAll("SHOULD_NOT_APPEAR"));
    const elapsed_ms = nowMsMonotonic(t.io) - t0;
    try t.expect(elapsed_ms < 500);
    try t.expectEqual(@as(?anyerror, error.SendTimedOut), conn.write_state.err);

    // Confirm zero bytes reached the peer after the drain.
    _ = std.c.shutdown(sv[0], std.posix.SHUT.WR);
    var after: [256]u8 = undefined;
    try t.expectEqual(@as(usize, 0), readAllFromPair(sv[1], &after).len);
}

test "headerValueSafe: bit-exact scalar parity across lengths, lanes, tails, tabs, and high bytes" {
    const t = std.testing;
    const Scalar = struct {
        fn ref(value: []const u8) bool {
            for (value) |c| if (c < 0x20 or c == 0x7f) return false;
            return true;
        }
    };

    // Exhaustive single-byte and per-lane check for all 256 byte values.
    var lane_buf: [33]u8 = undefined;
    for (0..256) |byte_val| {
        const b: u8 = @intCast(byte_val);
        const one = [_]u8{b};
        try t.expectEqual(Scalar.ref(&one), headerValueSafe(&one));

        const positions = [_]usize{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 31, 32 };
        for (positions) |pos| {
            @memset(&lane_buf, 'x');
            lane_buf[pos] = b;
            try t.expectEqual(Scalar.ref(&lane_buf), headerValueSafe(&lane_buf));
        }
    }

    const lengths = [_]usize{ 0, 1, 7, 15, 16, 17, 31, 32, 33, 64, 257 };
    // Note: '\t' (0x09) MUST be rejected by headerValueSafe (c < 0x20), unlike http_head.isFieldValue.
    const invalid_bytes = [_]u8{ 0x00, 0x01, '\t', '\n', '\r', 0x1f, 0x7f };
    var buf: [257]u8 = undefined;

    for (lengths) |len| {
        // Fill with valid printable ASCII + high bytes 0x80..0xFF.
        for (0..len) |i| {
            buf[i] = if (i % 3 == 0) @intCast(0x80 + (i % 128)) else @intCast(0x20 + (i % 95));
        }
        try t.expect(headerValueSafe(buf[0..len]));

        for (invalid_bytes) |bad| {
            for (0..len) |pos| {
                if (len > 64 and pos > 16 and (pos < 30 or pos > 33) and (pos < 63 or pos > 65) and pos + 17 < len) continue;
                const saved = buf[pos];
                buf[pos] = bad;
                try t.expect(!headerValueSafe(buf[0..len]));
                try t.expectEqual(Scalar.ref(buf[0..len]), headerValueSafe(buf[0..len]));
                buf[pos] = saved;
            }
        }
    }
}

test "readChunkedRequest: read error mid-chunked body does not double-free out buffer" {
    const t = std.testing;
    const head = "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding: chunked\r\n\r\n";

    // Case 1: peer resets connection mid-chunked body (no buffered payload, SO_LINGER{1,0} sends RST -> ReadFailed).
    {
        const pair = try tcpLoopbackPairForTest();
        defer _ = std.c.close(pair.server_fd);
        var conn: Conn = undefined;
        conn.init(.{ .socket = .{ .handle = pair.server_fd, .address = .{ .ip4 = .loopback(0) } } }, t.io);

        const Linger = extern struct { l_onoff: c_int, l_linger: c_int };
        const rst: Linger = .{ .l_onoff = 1, .l_linger = 0 };
        _ = std.c.setsockopt(pair.client_fd, std.posix.SOL.SOCKET, std.posix.SO.LINGER, @ptrCast(&rst), @sizeOf(Linger));
        _ = std.c.close(pair.client_fd);

        try t.expectError(error.ReadFailed, readChunkedRequest(t.allocator, &conn, 2_000, head, "10\r\nabc", 64 * 1024));
    }

    // Case 2: shutdown fires mid-chunked body while client is gone (refuseAtShutdown fails -> WriteFailed).
    {
        const pair = try tcpLoopbackPairForTest();
        defer _ = std.c.close(pair.server_fd);
        var conn: Conn = undefined;
        conn.init(.{ .socket = .{ .handle = pair.server_fd, .address = .{ .ip4 = .loopback(0) } } }, t.io);

        const Linger = extern struct { l_onoff: c_int, l_linger: c_int };
        const rst: Linger = .{ .l_onoff = 1, .l_linger = 0 };
        _ = std.c.setsockopt(pair.client_fd, std.posix.SOL.SOCKET, std.posix.SO.LINGER, @ptrCast(&rst), @sizeOf(Linger));
        _ = std.c.close(pair.client_fd);

        const prev_shutdown = server_state.shutdown_requested.swap(true, .acq_rel);
        defer server_state.shutdown_requested.store(prev_shutdown, .release);

        try t.expectError(error.WriteFailed, readChunkedRequest(t.allocator, &conn, 2_000, head, "10\r\nabc", 64 * 1024));
    }

    // Case 3 (F2b): Conn.init on a socket whose peer already sent RST must not panic in setsockopt(SO_SNDTIMEO).
    {
        const pair = try tcpLoopbackPairForTest();
        defer _ = std.c.close(pair.server_fd);
        const Linger = extern struct { l_onoff: c_int, l_linger: c_int };
        const rst: Linger = .{ .l_onoff = 1, .l_linger = 0 };
        _ = std.c.setsockopt(pair.client_fd, std.posix.SOL.SOCKET, std.posix.SO.LINGER, @ptrCast(&rst), @sizeOf(Linger));
        _ = std.c.close(pair.client_fd);

        var conn: Conn = undefined;
        conn.init(.{ .socket = .{ .handle = pair.server_fd, .address = .{ .ip4 = .loopback(0) } } }, t.io);
    }
}
