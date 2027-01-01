const std = @import("std");
const build_options = @import("build_options");
const http = @import("http.zig");
const log = @import("log.zig");
const model_registry_mod = @import("model_registry.zig");
pub const ModelRegistry = model_registry_mod.ModelRegistry;
const io_util = @import("io_util.zig");
const ws_mod = @import("ws.zig");
const http_head = @import("http_head.zig");
const http_routes = @import("http_routes.zig");
const ByteBudget = @import("byte_budget.zig").ByteBudget;
pub const nowMsMonotonic = io_util.nowMsMonotonic;
const server_state = @import("server_state.zig");
const runtime_state = @import("runtime_state.zig");
const err_name = @import("err_name.zig");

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
pub fn noteRequestLine(stream: *Conn, head: []const u8) void {
    const line = http_head.requestLine(head);
    const path = line.target[0 .. std.mem.indexOfScalar(u8, line.target, '?') orelse line.target.len];
    stream.api = http.apiOfPath(path);
    stream.setHeadOnly(std.mem.eql(u8, line.method, "HEAD"));
    stream.cors_restricted = http_routes.restrictsCorsPath(path);
}

/// Cross-unit error-name-safe C-ABI callback for `WsBridge.sendText` (`server_api.o` -> `host.o`).
pub const WsSendTextCAbiFn = *const fn (
    impl: *anyopaque,
    data_ptr: [*]const u8,
    data_len: usize,
    err_ptr: *[*]const u8,
    err_len: *usize,
) callconv(.c) bool;

/// Bridge that lets a Conn route OpenAI-Responses output through a WebSocket
/// transport instead of HTTP/SSE. When `Conn.wire_mode` is `.ws`, `sendResponse`
/// and `sendAnthropicEvent` send the JSON payload as a single WS text frame
/// instead of an HTTP body or SSE event line.
pub const WsBridge = struct {
    impl: *anyopaque,
    sendTextFn: ?*const fn (impl: *anyopaque, data: []const u8) anyerror!void = null,
    /// Cross-unit error-name-safe C-ABI callback (`server_api.o` -> `host.o`).
    /// When set, `sendText` invokes this instead of raw `sendTextFn` so errors marshal by
    /// `@errorName` (`err_name.format` / `err_name.toError`) instead of raw unit-local `anyerror` IDs.
    sendTextC: ?WsSendTextCAbiFn = null,
    allocator: ?std.mem.Allocator = null,
    /// Status emitted in the most recent `response.completed`-class event,
    /// or null if no terminal event was seen.
    captured_status: ?[]u8 = null,

    /// Wraps a comptime `send_fn` into a cross-unit-safe C-ABI callback whose errors marshal by `@errorName`.
    pub fn cAbiSendText(comptime send_fn: fn (*anyopaque, []const u8) anyerror!void) WsSendTextCAbiFn {
        return &struct {
            fn call(
                impl: *anyopaque,
                data_ptr: [*]const u8,
                data_len: usize,
                err_ptr: *[*]const u8,
                err_len: *usize,
            ) callconv(.c) bool {
                send_fn(impl, data_ptr[0..data_len]) catch |e| {
                    const ename = err_name.format(e);
                    err_ptr.* = ename.ptr;
                    err_len.* = ename.len;
                    return false;
                };
                return true;
            }
        }.call;
    }

    pub fn sendText(self: *WsBridge, data: []const u8) !void {
        if (self.allocator) |a| {
            if (extractCompletedStatus(a, data)) |st| {
                if (self.captured_status) |old| a.free(old);
                self.captured_status = st;
            }
        }
        if (self.sendTextC) |f| {
            var e_ptr: [*]const u8 = "";
            var e_len: usize = 0;
            if (!f(self.impl, data.ptr, data.len, &e_ptr, &e_len)) {
                return err_name.toError(e_ptr[0..e_len]);
            }
            return;
        }
        try self.sendTextFn.?(self.impl, data);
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
    // Only look in completed/failed/incomplete events. Every Responses WS frame
    // serialized by the server starts at byte 0 with `{"type":"<event>"`, so an
    // O(1) prefix check skips non-terminal frames without scanning the payload
    // (and prevents false matches inside model-generated prose).
    const prefix = "{\"type\":\"response.";
    if (!std.mem.startsWith(u8, data, prefix)) return null;
    const rest = data[prefix.len..];
    const is_terminal = std.mem.startsWith(u8, rest, "completed\"") or
        std.mem.startsWith(u8, rest, "failed\"") or
        std.mem.startsWith(u8, rest, "incomplete\"");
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
pub inline fn sendLimitMsPtr() *i64 {
    return &@import("test_seam_cells.zig").state().http_conn_send_limit_ms;
}

inline fn activeSendLimitMs() i64 {
    return if (comptime build_options.test_seams) sendLimitMsPtr().* else SEND_LIMIT_MS;
}

/// Write error latched on a `SocketWriter`, pairing the compile-unit-local `anyerror`
/// with its static `@errorName` string, and detaching the unit-local `u16` error ID at
/// `-Dunits=true` cross-unit boundaries (`LocalIoGuard.restore`) so a foreign compile unit
/// never interprets another unit's `anyerror` tag.
pub const LatchedError = union(enum) {
    none,
    local: struct {
        err: anyerror,
        name: []const u8,
    },
    /// Cross-unit detached error: the static `@errorName` string outlives the originating
    /// compile unit without exposing its unit-local `u16` error ID.
    detached_name: []const u8,

    pub fn fromError(e: anyerror) LatchedError {
        return .{ .local = .{ .err = e, .name = @errorName(e) } };
    }

    pub fn isSet(self: LatchedError) bool {
        return self != .none;
    }

    pub fn rawError(self: LatchedError) ?anyerror {
        return switch (self) {
            .local => |l| l.err,
            .none, .detached_name => null,
        };
    }

    pub fn errorName(self: LatchedError) ?[]const u8 {
        return switch (self) {
            .none => null,
            .local => |l| l.name,
            .detached_name => |n| n,
        };
    }

    pub fn detachUnitId(self: *LatchedError) void {
        switch (self.*) {
            .local => |l| self.* = .{ .detached_name = l.name },
            .none, .detached_name => {},
        }
    }
};

/// `std.Io.net.Stream.Writer`'s socket writer, each send bounded by `send_limit_ms` of no progress (`latched` is then
/// `error.SendTimedOut`), which the kernel's `SO_SNDTIMEO` enforces.
pub const SocketWriter = struct {
    interface: std.Io.Writer,
    fd: std.posix.fd_t,
    io: std.Io,
    latched: LatchedError = .none,

    pub fn latchError(w: *SocketWriter, e: anyerror) void {
        w.latched = LatchedError.fromError(e);
    }

    pub fn hasError(w: *const SocketWriter) bool {
        return w.latched.isSet();
    }

    pub fn rawError(w: *const SocketWriter) ?anyerror {
        return w.latched.rawError();
    }

    pub fn errorName(w: *const SocketWriter) ?[]const u8 {
        return w.latched.errorName();
    }

    pub fn localVTable() *const std.Io.Writer.VTable {
        return &.{ .drain = drain };
    }

    fn init(fd: std.posix.fd_t, io: std.Io, buffer: []u8) SocketWriter {
        const sock_ms: i64 = @max(@as(i64, 1), @min(activeSendLimitMs(), Conn.SHUTDOWN_POLL_MS));
        const limit: std.posix.timeval = .{ .sec = @intCast(@divTrunc(sock_ms, 1000)), .usec = @intCast(@rem(sock_ms, 1000) * 1000) };
        const rc = std.posix.system.setsockopt(fd, std.posix.SOL.SOCKET, std.posix.SO.SNDTIMEO, @ptrCast(&limit), @sizeOf(std.posix.timeval));
        const err = std.posix.errno(rc);
        if (err != .SUCCESS and err != .INVAL and err != .CONNRESET and err != .NOTCONN and err != .PIPE) {
            log.warn("[http] a connection's writes stay unbounded: SO_SNDTIMEO refused ({t})\n", .{err});
        }
        return .{ .fd = fd, .io = io, .interface = .{ .vtable = localVTable(), .buffer = buffer } };
    }

    fn drain(io_w: *std.Io.Writer, data: []const []const u8, splat: usize) std.Io.Writer.Error!usize {
        const w: *SocketWriter = @alignCast(@fieldParentPtr("interface", io_w));
        if (w.hasError()) return error.WriteFailed;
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
            w.latchError(e);
            return error.WriteFailed;
        };
        return io_w.consume(sent);
    }

    /// A send that moved some bytes returns their count; one that moved none in `send_limit_ms` fails.
    fn sendWithin(w: *SocketWriter, iov: []const std.posix.iovec_const) !usize {
        const msg: std.posix.msghdr_const = .{ .name = null, .namelen = 0, .iov = iov.ptr, .iovlen = @intCast(iov.len), .control = null, .controllen = 0, .flags = 0 };
        const deadline = nowMsMonotonic(w.io) +| activeSendLimitMs();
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
                    if (runtime_state.shared().shutdown_requested.load(.acquire)) return error.Shutdown;
                    const left = deadline - nowMsMonotonic(w.io);
                    if (left <= 0) return error.SendTimedOut;
                    const slice_ms = @min(left, Conn.SHUTDOWN_POLL_MS);
                    const n = std.posix.poll(fds[0..nfds], @intCast(slice_ms)) catch return error.SendTimedOut;
                    if (n > 0) {
                        if (runtime_state.shared().shutdown_requested.load(.acquire)) return error.Shutdown;
                        if (nfds == 2 and fds[1].revents != 0) server_state.drainShutdownWakeIfNotRequested();
                    }
                    if (runtime_state.shared().shutdown_requested.load(.acquire)) return error.Shutdown;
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
const prefix_policy = @import("prefix_policy.zig");

pub const Conn = struct {
    ablation_key: ?[]const u8 = null,
    ablation_profiles: ?*const ablation_mod.Registry = null,
    ablation: ?ablation_mod.Active = null,
    ablation_selected: ?ablation_mod.Selected = null,
    session_tag: [32]u8 = @splat(0),
    prefix_cache_mode: prefix_policy.PrefixCacheMode = .read_write,
    stream: std.Io.net.Stream,
    io: std.Io,
    write_buf: [16 * 1024]u8,
    read_buf: [16 * 1024]u8,
    write_state: SocketWriter,
    read_state: std.Io.net.Stream.Reader,
    /// Static `@errorName` captured when `read_state.err` was latched in a foreign compile unit
    /// (`server_api.o` -> `host.o`) so the caller never interprets a foreign `u16` error ID.
    read_err_name: ?[]const u8 = null,
    /// Silence tracker for the streaming keepalive. Stamped by every write
    /// path below, so it measures client-visible silence rather than "time
    /// since the last token" — a buffered tool call keeps producing tokens
    /// while emitting nothing. (`writeAllNoFlush` stamps too: every SSE emit
    /// path flushes before returning, so a stamp can't outrun the socket by
    /// more than one event.)
    heartbeat: StreamHeartbeat = .{},
    /// Mutually exclusive framing/transport mode (`uncommitted` until a request/response commits one).
    wire_mode: WireMode = .uncommitted,
    /// The API this request speaks, from its route: `sendErrorResponse` shapes every error by it.
    api: http.Api = .openai,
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
    /// Bytes the request reader took past its request (a WebSocket frame sent with the upgrade): read before the socket.
    early: []const u8 = &.{},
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

    /// Mutually exclusive response framing / transport mode for this connection.
    /// Replaces 7 independent framing booleans/optionals so illegal combinations
    /// (e.g. SSE + chunked JSON, HEAD + SSE, WS + chunked JSON) are unrepresentable.
    pub const WireMode = union(enum) {
        /// No response framing committed yet.
        uncommitted,
        /// The request was HEAD: a response sends its head and never its body.
        head_only,
        /// A Content-Length (or finalized chunked / WS handshake) response ends by length
        /// and lingers briefly (`linger_ms`) so the peer can close cleanly without RST.
        length_framed,
        /// A `text/event-stream` head has been written: past it a generation failure can only
        /// be an SSE `error` event. `comments_ok` controls whether `peerClosed` may emit
        /// `":\n\n"` probes on FIN (disabled on Gemini `?alt=sse`, where Go `genai` rejects `:`).
        sse: struct { comments_ok: bool = true },
        /// A `Transfer-Encoding: chunked` JSON array head has been written (Gemini
        /// `:streamGenerateContent` without `?alt=sse`). `has_items` tracks whether at least
        /// one JSON array element has already been written.
        chunked_json: struct { has_items: bool = false },
        /// Connection is bridged onto a WebSocket: `sendResponse` / `sendAnthropicEvent`
        /// reshape output into WS text frames instead of HTTP/SSE.
        ws: *WsBridge,
    };

    pub fn init(c: *Conn, stream: std.Io.net.Stream, io: std.Io) void {
        c.stream = stream;
        c.io = io;
        c.write_state = SocketWriter.init(stream.socket.handle, io, &c.write_buf);
        c.read_state = stream.reader(io, &c.read_buf);
        c.read_err_name = null;
        c.wire_mode = .uncommitted;
        c.early = &.{};
        c.api = .openai;
        c.ablation_key = null;
        c.ablation_profiles = null;
        c.ablation = null;
        c.ablation_selected = null;
        c.session_tag = @splat(0);
        c.prefix_cache_mode = .read_write;
        c.peer_gone = false;
        c.fin_probed = false;
        c.fin_probe_next_ms = 0;
        c.fin_probe_backoff_ms = FIN_PROBE_INITIAL_MS;
        c.cors_restricted = false;
        c.effort_notice = null;
        c.effort_notice_json = null;
        c.max_tokens_cut_len = 0;
        c.served_model = null;
        c.heartbeat = .{ .last_write_ms = nowMsMonotonic(io) };
    }

    pub fn wsBridge(c: *const Conn) ?*WsBridge {
        return switch (c.wire_mode) {
            .ws => |bridge| bridge,
            else => null,
        };
    }

    pub fn isWs(c: *const Conn) bool {
        return c.wire_mode == .ws;
    }

    pub fn enterWsMode(c: *Conn, bridge: *WsBridge) WireMode {
        const prev = c.wire_mode;
        c.wire_mode = .{ .ws = bridge };
        return prev;
    }

    pub fn restoreWireMode(c: *Conn, prev: WireMode) void {
        c.wire_mode = prev;
    }

    pub fn isSse(c: *const Conn) bool {
        return c.wire_mode == .sse;
    }

    pub fn sseCommentsOk(c: *const Conn) bool {
        return switch (c.wire_mode) {
            .sse => |s| s.comments_ok,
            else => false,
        };
    }

    pub fn isHeadOnly(c: *const Conn) bool {
        return c.wire_mode == .head_only;
    }

    pub fn setHeadOnly(c: *Conn, head_only: bool) void {
        if (head_only) {
            c.wire_mode = .head_only;
        } else if (c.wire_mode == .head_only) {
            c.wire_mode = .uncommitted;
        }
    }

    pub fn noteChunkedJsonItem(c: *Conn) void {
        switch (c.wire_mode) {
            .chunked_json => |*cj| cj.has_items = true,
            else => {},
        }
    }

    /// Name of any latched read error, safe across compile units.
    pub fn readErrorName(c: *const Conn) ?[]const u8 {
        if (c.read_err_name) |name| return name;
        if (c.read_state.err) |re| return @errorName(re);
        return null;
    }

    /// RAII guard that rebinds a `Conn`'s `io`, `read_state`, and `write_state` vtables onto
    /// the calling compile unit under `-Dunits=true`, and restores the caller unit's bindings
    /// on exit while capturing any newly-latched `read_state.err` / `write_state.err` as static
    /// `@errorName` strings before leaving the unit where those `u16` error IDs are valid.
    pub const LocalIoGuard = struct {
        conn: *Conn = undefined,
        orig_io: std.Io = undefined,
        orig_read_io: std.Io = undefined,
        orig_read_vtable: *const std.Io.Reader.VTable = undefined,
        orig_read_err_was_null: bool = false,
        orig_write_io: std.Io = undefined,
        orig_write_vtable: *const std.Io.Writer.VTable = undefined,
        orig_write_err_was_null: bool = false,
        active: bool = false,

        pub fn restore(self: LocalIoGuard) void {
            if (!self.active) return;
            const c = self.conn;
            if (self.orig_read_err_was_null) {
                if (c.read_state.err) |re| {
                    c.read_err_name = @errorName(re);
                    c.read_state.err = null;
                }
            }
            if (self.orig_write_err_was_null) {
                c.write_state.latched.detachUnitId();
            }
            c.io = self.orig_io;
            c.read_state.io = self.orig_read_io;
            c.read_state.interface.vtable = self.orig_read_vtable;
            c.write_state.io = self.orig_write_io;
            c.write_state.interface.vtable = self.orig_write_vtable;
        }
    };

    /// Rebinds `c.io`, `c.read_state`, and `c.write_state` onto this compile unit's vtables
    /// under `-Dunits=true` (no-op in monolithic/test builds). Pair with `defer guard.restore();`.
    pub inline fn rebindLocalIo(c: *Conn) LocalIoGuard {
        return c.rebindLocalIoIf(comptime io_util.unitsEnabled());
    }

    /// Conditional `rebindLocalIo` gated on a comptime `enabled` flag so unit tests can
    /// directly exercise the rebind, restore, and error-name capture paths.
    pub inline fn rebindLocalIoIf(c: *Conn, comptime enabled: bool) LocalIoGuard {
        if (comptime !enabled) return .{ .active = false };
        const orig_io = c.io;
        const orig_read_io = c.read_state.io;
        const orig_read_vtable = c.read_state.interface.vtable;
        const orig_write_io = c.write_state.io;
        const orig_write_vtable = c.write_state.interface.vtable;
        const local_io = io_util.rebindThreaded(orig_io);
        const local_reader = c.stream.reader(local_io, &.{});
        c.io = local_io;
        c.read_state.io = local_io;
        c.read_state.interface.vtable = local_reader.interface.vtable;
        c.write_state.io = local_io;
        c.write_state.interface.vtable = SocketWriter.localVTable();
        return .{
            .conn = c,
            .orig_io = orig_io,
            .orig_read_io = orig_read_io,
            .orig_read_vtable = orig_read_vtable,
            .orig_read_err_was_null = c.read_state.err == null,
            .orig_write_io = orig_write_io,
            .orig_write_vtable = orig_write_vtable,
            .orig_write_err_was_null = c.write_state.rawError() == null,
            .active = true,
        };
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
    pub fn reader(c: *Conn) *std.Io.Reader {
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

    pub fn awaitingReaders() u32 {
        return server_state.shared().http_awaiting_readers.load(.acquire);
    }

    /// Waits up to `limit_ms` (null: no limit) for bytes to read; false when none came. Every read of a connection
    /// waits here, and the shutdown flag is read first: a client that keeps bytes arriving cannot hold the drain, and
    /// an idle one is let go within `SHUTDOWN_POLL_MS`. Bytes the reader already buffered count as readable.
    fn awaitReadable(c: *Conn, limit_ms: ?i64) error{Shutdown}!bool {
        if (runtime_state.shared().shutdown_requested.load(.acquire)) return error.Shutdown;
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
            _ = server_state.shared().http_awaiting_readers.fetchSub(1, .acq_rel);
        };
        var slice_ms: i64 = 0;
        while (true) {
            if (slice_ms != 0 and !parked) {
                parked = true;
                _ = server_state.shared().http_awaiting_readers.fetchAdd(1, .acq_rel);
            }
            const n = std.posix.poll(fds[0..nfds], @intCast(slice_ms)) catch return true;
            if (n > 0) {
                if (runtime_state.shared().shutdown_requested.load(.acquire)) return error.Shutdown;
                if (fds[0].revents != 0) return true;
                if (nfds == 2 and fds[1].revents != 0) {
                    server_state.drainShutdownWakeIfNotRequested();
                    if (runtime_state.shared().shutdown_requested.load(.acquire)) return error.Shutdown;
                }
            }
            if (runtime_state.shared().shutdown_requested.load(.acquire)) return error.Shutdown;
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
    pub const LINGER_MS: i64 = 250;
    /// `LINGER_MS`, which a test shortens so it does not wait out the real linger.
    pub var linger_ms: i64 = LINGER_MS;
    pub var close_flushes_for_test = std.atomic.Value(u32).init(0);

    /// Keep close-delimited responses owned until the reader closes: orphaned FIN_WAIT_2
    /// sockets can expire with a reset while a slow client is still consuming the body.
    pub fn close(c: *Conn) void {
        if (!c.write_state.hasError()) {
            if (comptime build_options.test_seams) _ = close_flushes_for_test.fetchAdd(1, .acq_rel);
            c.flush() catch {};
        }
        const fd = c.stream.socket.handle;
        _ = std.posix.system.shutdown(fd, std.posix.SHUT.WR);
        const wait_ms: i64 = if (c.write_state.hasError() or c.peer_gone)
            0
        else switch (c.wire_mode) {
            .sse => CLOSE_WAIT_MS,
            .length_framed, .ws => linger_ms,
            .uncommitted, .head_only, .chunked_json => 0,
        };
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
            while (nowMsMonotonic(c.io) < deadline and !runtime_state.shared().shutdown_requested.load(.acquire)) {
                const n = std.posix.poll(fds[0..nfds], @intCast(std.math.clamp(deadline - nowMsMonotonic(c.io), 0, poll_cap))) catch break;
                if (n == 0) continue;
                if (runtime_state.shared().shutdown_requested.load(.acquire)) break;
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

    pub fn socketError(fd: std.posix.fd_t) c_int {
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
        return switch (c.wire_mode) {
            .sse => |s| if (s.comments_ok) ":\n\n" else null,
            .chunked_json => "1\r\n \r\n",
            .uncommitted, .head_only, .length_framed, .ws => null,
        };
    }

    pub fn peerClosed(c: *Conn) bool {
        if (c.peer_gone or c.write_state.hasError()) return true;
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

pub fn headerValueSafe(value: []const u8) bool {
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
    if (stream.wsBridge()) |bridge| {
        if (body.len > 0) try bridge.sendText(body);
        return;
    }
    const omit_body = stream.isHeadOnly();
    const cors = if (stream.cors_restricted) "" else CORS_WILDCARD_HEADERS;
    var hdr_buf: [1024]u8 = undefined;
    const hdr = std.fmt.bufPrint(&hdr_buf, "HTTP/1.1 {s}\r\nContent-Type: {s}\r\nContent-Length: {d}\r\n{s}Connection: close\r\n{s}\r\n", .{
        status, content_type, body.len, extra_headers, cors,
    }) catch return error.Overflow;
    try stream.writeAllNoFlush(hdr);
    stream.wire_mode = .length_framed;
    if (body.len > 0 and !omit_body) try stream.writeAll(body) else try stream.flush();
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
    try writeEffortNoticeHeader(stream);
    try writeMaxTokensCutHeader(stream);
    try stream.writeAllNoFlush("\r\n");
    stream.wire_mode = .length_framed;
    try stream.flush();
}

pub const EffortNoticeSplice = struct {
    insert_at: usize,
    extra: []const u8,
};

fn isJsonContentType(content_type: []const u8) bool {
    const media = "application/json";
    if (content_type.len < media.len or !std.ascii.eqlIgnoreCase(content_type[0..media.len], media)) return false;
    const rest = std.mem.trimStart(u8, content_type[media.len..], " \t");
    return rest.len == 0 or rest[0] == ';';
}

fn endsJsonValue(b: u8) bool {
    return switch (b) {
        '"', '}', ']', 'e', 'l', '0'...'9' => true,
        else => false,
    };
}

/// Computes where to splice `extra` (typically `,"effort_notice":...`) into a JSON object body.
/// Returns null for non-object or malformed bodies and strips a leading comma on an empty `{}` object.
pub fn planEffortNoticeSplice(body: []const u8, extra: []const u8) ?EffortNoticeSplice {
    if (extra.len == 0 or body.len < 2) return null;
    if (std.mem.indexOf(u8, body, "\"effort_notice\":") != null) return null;
    const trimmed_end = std.mem.trimEnd(u8, body, " \t\r\n");
    if (trimmed_end.len < 2 or trimmed_end[trimmed_end.len - 1] != '}') return null;
    const trimmed = std.mem.trimStart(u8, trimmed_end, " \t\r\n");
    if (trimmed.len < 2 or trimmed[0] != '{') return null;
    const inner_end = std.mem.trimEnd(u8, trimmed_end[0 .. trimmed_end.len - 1], " \t\r\n");
    const empty = std.mem.trim(u8, trimmed[1 .. trimmed.len - 1], " \t\r\n").len == 0;
    if (!empty and !endsJsonValue(inner_end[inner_end.len - 1])) return null;
    const spliced_extra = if (empty and extra[0] == ',') extra[1..] else extra;
    if (spliced_extra.len == 0) return null;
    return .{ .insert_at = inner_end.len, .extra = spliced_extra };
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
    const extra = stream.effort_notice_json orelse "";
    const splice = if (isJsonContentType(content_type)) planEffortNoticeSplice(body, extra) else null;
    const out_len = body.len + if (splice) |s| s.extra.len else 0;
    if (stream.isHeadOnly()) return sendHeadOnly(stream, status, content_type, out_len);
    if (stream.wsBridge()) |bridge| {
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
    stream.wire_mode = .length_framed;
    if (splice) |s| {
        try stream.writeAllNoFlush(body[0..s.insert_at]);
        try stream.writeAllNoFlush(s.extra);
        try stream.writeAll(body[s.insert_at..]);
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
    if (stream.wsBridge()) |bridge| {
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
    if (stream.wsBridge()) |bridge| {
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

pub const ModelRoute = union(enum) { entry: []const u8, default, not_found_id, not_found_path };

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

/// True when `origin` is `http://<loopback>[:<p>]` and `raw_host` names that exact
/// same loopback host and port (handling implicit `:80`). Allows SSH local port forwards such as
/// `ssh -L 12355:127.0.0.1:12345` while still refusing cross-port local CSRF (`Origin` port !=
/// `Host` port) and host mismatches.
fn loopbackForwardedOriginMatchesHost(origin: []const u8, raw_host: []const u8) bool {
    if (!std.mem.startsWith(u8, origin, "http://")) return false;
    const origin_auth = parseLoopbackAuthority(origin["http://".len..]) orelse return false;
    const host_hdr = std.mem.trim(u8, raw_host, " \t");
    const host_auth = parseLoopbackAuthority(host_hdr) orelse return false;
    return origin_auth.host == host_auth.host and origin_auth.port == host_auth.port;
}

const HostNamePort = struct { name: []const u8, port: ?u16 };

/// Parses a single non-bracketed `Host` header value into its hostname and optional explicit port.
fn hostHeaderNamePortFromValue(raw_host: []const u8) ?HostNamePort {
    const raw = std.mem.trim(u8, raw_host, " \t");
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

fn crossOriginRefusedCore(
    origin: []const u8,
    first_host: ?[]const u8,
    unique_host: ?[]const u8,
    host: []const u8,
    port: u16,
    peer_is_loopback: bool,
    own_local_host: ?[]const u8,
) bool {
    if (peer_is_loopback) {
        if (unique_host) |h| if (loopbackForwardedOriginMatchesHost(origin, h)) return false;
    }
    // A wildcard bind (`0.0.0.0`, `::`, `[::]`) has no host of its own: a page opened at any IP address the
    // server answers on, or at this machine's own `.local` mDNS hostname, is its own page. Arbitrary DNS
    // names remain refused because an external domain can be rebound to this Mac.
    if (isWildcardHost(host)) {
        if (first_host) |h| if (hostHeaderIpFromValue(h)) |ip| return !http.originMatches(origin, ip, port);
        if (own_local_host) |own| {
            if (own.len > ".local".len and std.ascii.endsWithIgnoreCase(own, ".local")) {
                if (unique_host) |h| if (hostHeaderNamePortFromValue(h)) |hp| {
                    if (std.ascii.eqlIgnoreCase(hp.name, own) and (hp.port == null or hp.port.? == port)) {
                        return !originMatchesHostCaseInsensitive(origin, own, port);
                    }
                };
            }
        }
        if (http.originMatches(origin, "127.0.0.1", port)) return false;
        if (isIpv6WildcardHost(host) and http.originMatches(origin, "[::1]", port)) return false;
        return true;
    }
    var bracket_buf: [64]u8 = undefined;
    const want = if (std.mem.indexOfScalar(u8, host, ':') != null and host[0] != '[')
        std.fmt.bufPrint(&bracket_buf, "[{s}]", .{host}) catch host
    else
        host;
    return !http.originMatches(origin, want, port);
}

/// Cross-origin guard using a pre-parsed `http_head.ParsedHead` (O(1), zero header rescans).
pub fn crossOriginRefusedForPeerParsed(
    method: []const u8,
    path: []const u8,
    parsed: http_head.ParsedHead,
    host: []const u8,
    port: u16,
    peer_is_loopback: bool,
    own_local_host: ?[]const u8,
) bool {
    const guarded = switch (http_routes.crossOriginGuard(path)) {
        .none => false,
        .always => true,
        .ws_upgrade => std.mem.eql(u8, method, "GET") and parsed.isWsUpgrade(),
    };
    if (!guarded) return false;
    // RFC 6454 Origin is single-valued; fail closed on duplicates so a leading loopback Origin cannot mask another.
    if (parsed.origin_multi) return true;
    const origin = parsed.origin orelse return false;
    return crossOriginRefusedCore(origin, parsed.host, parsed.host, host, port, peer_is_loopback, own_local_host);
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
    var origin_it = http_head.fields(headers, "origin");
    const origin = origin_it.next() orelse return false;
    // RFC 6454 Origin is single-valued; fail closed on duplicates so a leading loopback Origin cannot mask another.
    if (origin_it.next() != null) return true;
    var host_it = http_head.fields(headers, "host");
    const first_host = host_it.next();
    const unique_host = if (host_it.next() == null) first_host else null;
    return crossOriginRefusedCore(origin, first_host, unique_host, host, port, peer_is_loopback, own_local_host);
}

/// The `Host` header's host when it is an IP literal (IPv4, or bracketed IPv6), its port stripped; null otherwise.
fn hostHeaderIpFromValue(raw_host: []const u8) ?[]const u8 {
    const h = std.mem.trim(u8, raw_host, " ");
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
pub fn seedRequestBuf(buf: []u8, already_read: []const u8) usize {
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
    parsed: ?http_head.ParsedHead = null,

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
pub const ChunkDecoder = struct {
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
    pub fn feed(d: *ChunkDecoder, a: std.mem.Allocator, out: *std.ArrayList(u8), input: []const u8, budget: *ByteBudget) (ByteBudget.Error || error{ BadChunk, OutOfMemory })!usize {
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
fn checkExpectSupported(allocator: std.mem.Allocator, stream: *Conn, supported: bool) !bool {
    if (supported) return true;
    try sendErrorResponse(allocator, stream, "417 Expectation Failed", "invalid_request_error", "Only Expect: 100-continue is supported", 417);
    return false;
}

/// Answers `Expect: 100-continue` so a client holding its body back sends it.
fn sendContinue(stream: *Conn) !void {
    try stream.writeAll("HTTP/1.1 100 Continue\r\n\r\n");
}

/// A shutdown ended a request's read: one whose request line arrived gets the shutdown error, an idle connection
/// nothing.
pub fn refuseAtShutdown(allocator: std.mem.Allocator, stream: *Conn, head: []const u8) !void {
    if (std.mem.indexOf(u8, head, "\r\n") == null) return;
    noteRequestLine(stream, head);
    try sendErrorResponse(allocator, stream, "503 Service Unavailable", http.shutting_down_type, http.shutting_down_message, 503);
}

/// Reads a chunked body after `head` (the request line and headers through the blank line); `leftover` is what
/// already arrived past it. The result holds the head followed by the decoded body.
pub fn readChunkedRequest(allocator: std.mem.Allocator, stream: *Conn, limit_ms: i64, head: []const u8, leftover: []const u8, max_request_bytes: usize) !ReadOutcome {
    return readChunkedRequestImpl(allocator, stream, limit_ms, head, leftover, max_request_bytes, continueAsked(head));
}

fn readChunkedRequestImpl(allocator: std.mem.Allocator, stream: *Conn, limit_ms: i64, head: []const u8, leftover: []const u8, max_request_bytes: usize, expect_continue: bool) !ReadOutcome {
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
            if (expect_continue) try sendContinue(stream);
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
        const prev_read = total_read;
        total_read += n;
        if (std.mem.indexOfPos(u8, hdr_buf[0..total_read], prev_read -| 3, "\r\n\r\n")) |he| break he + 4;
    } else {
        noteRequestLine(stream, hdr_buf[0..total_read]);
        log.warn("[http] 431: a request head over {d} KB\n", .{MAX_HEAD_BYTES / 1024});
        try sendErrorResponse(allocator, stream, "431 Request Header Fields Too Large", "invalid_request_error", "The request head (its line and headers) is over the 16 KB limit", 431);
        return .head_too_large;
    };
    const head = hdr_buf[0..header_end_pos];
    noteRequestLine(stream, head);
    const parsed = http_head.parse(head) catch {
        try sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "The request head is malformed: a request line, a field line or a line end the HTTP/1.1 grammar does not allow", 400);
        return .bad_framing;
    };
    return .{ .head = .{ .buf = hdr_buf, .header_end = header_end_pos, .total_read = total_read, .parsed = parsed } };
}

/// Phase 2 of request reading: parses body framing (`Content-Length` or `Transfer-Encoding: chunked`)
/// from a validated `req_head`, enforces `max_request_bytes`, refuses an `Expect` it does not support (417),
/// answers `Expect: 100-continue` when the body is still to come, and reads the complete request body within `limit_ms`.
pub fn readBodyWithin(allocator: std.mem.Allocator, stream: *Conn, req_head: RequestHead, limit_ms: i64) !ReadOutcome {
    return readBodyWithinLimit(allocator, stream, req_head, limit_ms, server_state.shared().max_request_bytes.load(.monotonic));
}

pub fn readBodyWithinLimit(allocator: std.mem.Allocator, stream: *Conn, req_head: RequestHead, limit_ms: i64, max_request_bytes: usize) !ReadOutcome {
    const head = req_head.head();
    const header_end_pos = req_head.header_end;
    const total_read = req_head.total_read;
    const framing_res = if (req_head.parsed) |p| p.framing() else http_head.framing(head);
    const expect_ok = if (req_head.parsed) |p| p.expect_supported else expectSupported(head);
    const expect_continue = if (req_head.parsed) |p| p.expect_100_continue else continueAsked(head);
    const length = switch (framing_res catch |err| switch (err) {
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
            if (!try checkExpectSupported(allocator, stream, expect_ok)) return .refused;
            return readChunkedRequestImpl(allocator, stream, limit_ms, head, req_head.leftover(), max_request_bytes, expect_continue);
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
    if (!try checkExpectSupported(allocator, stream, expect_ok)) return .refused;

    const buf = try allocator.alloc(u8, @max(total_size, total_read));
    var whole = false;
    defer if (!whole) allocator.free(buf);
    var got = seedRequestBuf(buf, req_head.buf[0..total_read]);
    if (got < total_size and expect_continue) try sendContinue(stream);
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
    return sendSseHeadersWithComments(stream, kind, allow_headers, true);
}

/// Like `sendSseHeaders`, specifying whether `peerClosed` may emit `":\n\n"` SSE comment probes
/// on FIN (`false` for Gemini `?alt=sse`, where Go `genai` rejects comment lines).
pub fn sendSseHeadersWithComments(stream: *Conn, kind: []const u8, allow_headers: []const u8, comments_ok: bool) !void {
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
    stream.wire_mode = .{ .sse = .{ .comments_ok = comments_ok } };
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
    stream.wire_mode = .{ .chunked_json = .{} };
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
    stream.wire_mode = .length_framed;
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

/// Constant-time equality over SHA-256 digests — avoids both byte-by-byte and key-length timing oracles.
fn constTimeEql(a: []const u8, b: []const u8) bool {
    var ha: [32]u8 = undefined;
    var hb: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(a, &ha, .{});
    std.crypto.hash.sha2.Sha256.hash(b, &hb, .{});
    return std.crypto.timing_safe.eql([32]u8, ha, hb);
}

/// Extract a query-string parameter from the RAW (un-stripped) request path,
/// decoding percent-escapes (`%XX`) and `+` in parameter names,
/// e.g. `queryParamValue("/metrics?api%5Fkey=abc", "api_key") == "abc"`.
pub fn queryParamValue(raw_path: []const u8, name: []const u8) ?[]const u8 {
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

const UniqueParam = union(enum) {
    absent,
    unique: []const u8,
    duplicate,
};

fn queryParamUnique(raw_path: []const u8, name: []const u8) UniqueParam {
    const qpos = std.mem.indexOfScalar(u8, raw_path, '?') orelse return .absent;
    var it = std.mem.splitScalar(u8, raw_path[qpos + 1 ..], '&');
    var count: usize = 0;
    var found: ?[]const u8 = null;
    while (it.next()) |pair| {
        const eq = std.mem.indexOfScalar(u8, pair, '=');
        const key_part = if (eq) |e| pair[0..e] else pair;
        if (http.queryNameEql(key_part, name)) {
            count += 1;
            if (count > 1) return .duplicate;
            if (eq) |e| found = pair[e + 1 ..];
        }
    }
    return if (found) |v| .{ .unique = v } else .absent;
}

fn singleHeaderValue(raw_headers: []const u8, name: []const u8) error{Duplicate}!?[]const u8 {
    var it = http_head.fields(raw_headers, name);
    const first = it.next() orelse return null;
    if (it.next() != null) return error.Duplicate;
    return first;
}

fn keyMatchesValues(expected: []const u8, auth_opt: ?[]const u8, x_api_key_opt: ?[]const u8, x_goog_api_key_opt: ?[]const u8, raw_path: []const u8) bool {
    const q_api_key = queryParamUnique(raw_path, "api_key");
    if (q_api_key == .duplicate) return false;
    const q_key = queryParamUnique(raw_path, "key");
    if (q_key == .duplicate) return false;
    if (auth_opt) |auth| {
        if (std.ascii.startsWithIgnoreCase(auth, "Bearer ")) {
            if (constTimeEql(std.mem.trim(u8, auth["Bearer ".len..], " \t"), expected)) return true;
        } else if (std.ascii.startsWithIgnoreCase(auth, "Basic ")) {
            if (basicAuthMatches(std.mem.trim(u8, auth["Basic ".len..], " \t"), expected)) return true;
        }
    }
    if (x_api_key_opt) |xk| {
        if (constTimeEql(xk, expected)) return true;
    }
    if (x_goog_api_key_opt) |gk| {
        if (constTimeEql(gk, expected)) return true;
    }
    switch (q_api_key) {
        .unique => |q| if (constTimeEql(q, expected)) return true,
        .absent, .duplicate => {},
    }
    switch (q_key) {
        .unique => |q| if (constTimeEql(q, expected)) return true,
        .absent, .duplicate => {},
    }
    return false;
}

/// True if the pre-parsed request carries `expected` in any supported credential slot (O(1), zero header rescans).
/// Fails closed if any credential header or query parameter is duplicated.
pub fn keyMatchesParsed(expected: []const u8, parsed: http_head.ParsedHead, raw_path: []const u8) bool {
    if (parsed.authorization_multi or parsed.x_api_key_multi or parsed.x_goog_api_key_multi) return false;
    return keyMatchesValues(expected, parsed.authorization, parsed.x_api_key, parsed.x_goog_api_key, raw_path);
}

/// True if the request carries `expected` in any supported credential slot (constant-time compare):
/// `Authorization: Bearer <key>`, HTTP Basic (key as the password), `x-api-key: <key>` (Anthropic),
/// `x-goog-api-key: <key>` (Gemini), and `?api_key=` / `?key=`.
/// Fails closed if any credential header or query parameter is duplicated.
pub fn keyMatches(expected: []const u8, raw_headers: []const u8, raw_path: []const u8) bool {
    const auth = singleHeaderValue(raw_headers, "authorization") catch return false;
    const x_api_key = singleHeaderValue(raw_headers, "x-api-key") catch return false;
    const x_goog_api_key = singleHeaderValue(raw_headers, "x-goog-api-key") catch return false;
    return keyMatchesValues(expected, auth, x_api_key, x_goog_api_key, raw_path);
}

/// Request-level authorization decision using a pre-parsed `http_head.ParsedHead` (O(1), zero header rescans).
pub fn requestAuthorizedParsed(
    api_key: ?[]const u8,
    admin_key: ?[]const u8,
    strict: bool,
    peer_loopback: bool,
    exempt_get_no_body: bool,
    is_admin: bool,
    parsed: http_head.ParsedHead,
    raw_path: []const u8,
) bool {
    if (exempt_get_no_body) return true;
    if (is_admin) {
        // Explicit `--admin-key` always gates admin routes, including loopback (so reverse
        // proxies / tunnels terminating on 127.0.0.1 cannot bypass admin authentication).
        if (admin_key) |ak| return keyMatchesParsed(ak, parsed, raw_path);
        if (peer_loopback and !strict) return true;
        if (api_key) |k| return keyMatchesParsed(k, parsed, raw_path);
        return true;
    }
    if (peer_loopback and !strict) return true;
    if (api_key) |k| {
        if (keyMatchesParsed(k, parsed, raw_path)) return true;
        if (admin_key) |ak| return keyMatchesParsed(ak, parsed, raw_path);
        return false;
    }
    return true;
}

/// Pure request-level authorization decision across `--api-key`, `--admin-key`, `--api-key-strict`,
/// peer locality, route exemption, and admin-route classification:
/// - Exempt GET/HEAD routes with no body (`/health`, Web UI HTML pages) stay open.
/// - Admin routes ALWAYS require `admin_key` when `--admin-key` is set (including from loopback);
///   when `--admin-key` is unset, loopback is exempt unless `strict` (`--api-key-strict`), and
///   non-loopback requires `api_key` when set, else open.
/// - Non-admin (inference/read-only) routes exempt loopback unless `strict`; when `api_key` is
///   set they require `api_key` (or `admin_key`), and stay open when only `admin_key` is set
///   (keyless LAN inference).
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
    if (is_admin) {
        if (admin_key) |ak| return keyMatches(ak, raw_headers, raw_path);
        if (peer_loopback and !strict) return true;
        if (api_key) |k| return keyMatches(k, raw_headers, raw_path);
        return true;
    }
    if (peer_loopback and !strict) return true;
    if (api_key) |k| {
        if (keyMatches(k, raw_headers, raw_path)) return true;
        if (admin_key) |ak| return keyMatches(ak, raw_headers, raw_path);
        return false;
    }
    return true;
}

/// The Web UI prompts for the key itself; keep the browser's Basic prompt for direct navigation.
pub fn sendUnauthorized(allocator: std.mem.Allocator, stream: *Conn, headers: []const u8) !void {
    const challenge = if (http_head.hasToken(headers, "X-Requested-With", "XMLHttpRequest"))
        "WWW-Authenticate: Bearer realm=\"sushi\"\r\n"
    else
        "WWW-Authenticate: Basic realm=\"sushi\"\r\n";
    try sendErrorResponseWithHeaders(allocator, stream, "401 Unauthorized", "authentication_error", "missing or invalid API key", 401, challenge);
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

/// A masked client frame with a zero mask.
pub fn clientFrame(comptime b0: u8, comptime payload: []const u8) []const u8 {
    if (payload.len < 126) return &[_]u8{ b0, 0x80 | @as(u8, payload.len), 0, 0, 0, 0 } ++ payload;
    return &[_]u8{ b0, 0x80 | 126, @as(u8, payload.len >> 8), @as(u8, payload.len & 0xff), 0, 0, 0, 0 } ++ payload;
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
