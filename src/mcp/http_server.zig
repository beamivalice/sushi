//! Optional auto-OFF loopback HTTP MCP listener (`--mcp-port <port>` / `server.mcp_port`).
//!
//! Security & resource guarantees:
//! - Default is OFF (`mcp_port == 0` -> zero sockets, zero threads, 0.0% CPU).
//! - When enabled (default suggested port `12346`), binds strictly `127.0.0.1:<port>` on `POST /mcp`.
//! - Enforces `Authorization: Bearer <api_key>` when `sushi serve` has an API key configured.
//! - Rejects non-loopback `Origin` headers with `403 Forbidden` (DNS-rebinding / CSRF protection).
//! - Stays 100% filesystem-blind & agent-disabled (`direct_only_tools`, `allow_files = false`)
//!   unless an explicit `--mcp-root <dir>` is configured.
//! - Shares `stdio.ServerCtx`, `stdio.ToolDef`, session history, and `stdio.dispatchJsonRpcLineSync`
//!   with `sushi mcp` (zero duplicated protocol or tool code).
//! - Blocks inside kernel `poll([listen_fd, wake_pipe_r], -1)` at 0.0% idle CPU and exits in <1ms on `stop()`.
const std = @import("std");
const posix = std.posix;
const http = @import("../http.zig");
const mcp_board = @import("board.zig");
const mcp_http = @import("http_client.zig");
const mcp_stdio = @import("stdio.zig");
const worker_log = @import("worker_log.zig");

/// Default suggested port when the user enables the HTTP MCP server (distinct from `sushi serve`'s 12345).
pub const DEFAULT_ENABLED_PORT: u16 = 12346;

pub const MAX_HEADER_BYTES: usize = 16 * 1024;
pub const MAX_BODY_BYTES: usize = 4 * 1024 * 1024;
pub const MAX_BOARD_POST_BYTES: usize = 64 * 1024;
pub const WEBUI_MAX_WAIT_MS: u64 = mcp_board.DEFAULT_WAIT_MS;
pub const MAX_CONCURRENT_HTTP_CALLS: usize = 64;

pub const Config = struct {
    /// Port to bind on `127.0.0.1`. Pass `0` in tests to pick an ephemeral OS port.
    listen_port: u16 = DEFAULT_ENABLED_PORT,
    /// Upstream Sushi HTTP server URL (e.g. `http://127.0.0.1:12345`).
    sushi_url: []const u8,
    /// Optional Bearer token required on every `POST /mcp` request AND forwarded to `sushi_url`.
    api_key: ?[]const u8 = null,
    /// Optional workspace root (`--mcp-root`). When null, filesystem (`chat.files`) and `agent_*` tools stay disabled.
    mcp_root: ?[]const u8 = null,
    /// Default agent harness when `mcp_root` is enabled.
    default_agent: []const u8 = "omp",
};

pub const HttpMcpServer = struct {
    allocator: std.mem.Allocator,
    io: std.Io,
    listen_fd: posix.socket_t,
    bound_port: u16,
    wake_pipe: [2]posix.fd_t,
    api_key_owned: ?[]u8,
    sushi_url_owned: []u8,
    root_owned: []u8,
    default_agent_owned: []u8,
    ctx: mcp_stdio.ServerCtx,

    stopping: std.atomic.Value(bool) = .init(false),
    accept_thread: ?std.Thread = null,
    conn_mu: std.Io.Mutex = .init,
    conn_done: std.Io.Condition = .init,
    active_conns: usize = 0,

    pub fn start(allocator: std.mem.Allocator, io: std.Io, cfg: Config) !*HttpMcpServer {
        mcp_stdio.ignoreSigpipe();

        const listen_raw = std.c.socket(posix.AF.INET, posix.SOCK.STREAM, 0);
        if (listen_raw < 0) return error.SocketFailed;
        const listen_fd: posix.socket_t = @intCast(listen_raw);
        errdefer _ = std.c.close(listen_fd);
        _ = std.c.fcntl(listen_fd, std.c.F.SETFD, @as(c_int, std.c.FD_CLOEXEC));

        const one: c_int = 1;
        _ = std.c.setsockopt(listen_fd, posix.SOL.SOCKET, posix.SO.REUSEADDR, @ptrCast(&one), @sizeOf(c_int));

        var addr: posix.sockaddr.in = .{
            .family = posix.AF.INET,
            .port = std.mem.nativeToBig(u16, cfg.listen_port),
            .addr = @bitCast([4]u8{ 127, 0, 0, 1 }),
        };
        if (std.c.bind(listen_fd, @ptrCast(&addr), @sizeOf(posix.sockaddr.in)) != 0) {
            return switch (posix.errno(-1)) {
                .ADDRINUSE => error.AddressInUse,
                .ACCES => error.AccessDenied,
                else => error.BindFailed,
            };
        }
        if (std.c.listen(listen_fd, 32) != 0) return error.ListenFailed;

        var bound: posix.sockaddr.in = undefined;
        var blen: posix.socklen_t = @sizeOf(posix.sockaddr.in);
        if (std.c.getsockname(listen_fd, @ptrCast(&bound), &blen) != 0) return error.BindFailed;
        const bound_port = std.mem.bigToNative(u16, bound.port);

        var wake_pipe: [2]posix.fd_t = undefined;
        if (std.c.pipe(&wake_pipe) != 0) return error.PipeFailed;
        errdefer {
            _ = std.c.close(wake_pipe[0]);
            _ = std.c.close(wake_pipe[1]);
        }
        _ = std.c.fcntl(wake_pipe[0], std.c.F.SETFD, @as(c_int, std.c.FD_CLOEXEC));
        _ = std.c.fcntl(wake_pipe[1], std.c.F.SETFD, @as(c_int, std.c.FD_CLOEXEC));

        const sushi_url_owned = try allocator.dupe(u8, cfg.sushi_url);
        errdefer allocator.free(sushi_url_owned);

        const api_key_owned: ?[]u8 = if (cfg.api_key) |k| (if (k.len > 0) try allocator.dupe(u8, k) else null) else null;
        errdefer if (api_key_owned) |k| allocator.free(k);

        const default_agent_owned = try allocator.dupe(u8, cfg.default_agent);
        errdefer allocator.free(default_agent_owned);

        const has_root = cfg.mcp_root != null and cfg.mcp_root.?.len > 0;
        const root_owned: []u8 = if (has_root) blk: {
            const rp = try std.Io.Dir.realPathFileAlloc(std.Io.Dir.cwd(), io, cfg.mcp_root.?, allocator);
            defer allocator.free(rp);
            break :blk try allocator.dupe(u8, rp);
        } else try allocator.dupe(u8, "");
        errdefer allocator.free(root_owned);

        const tools: []const mcp_stdio.ToolDef = if (has_root) &mcp_stdio.builtin_tools else mcp_stdio.direct_only_tools;

        const self = try allocator.create(HttpMcpServer);
        errdefer allocator.destroy(self);

        self.* = .{
            .allocator = allocator,
            .io = io,
            .listen_fd = listen_fd,
            .bound_port = bound_port,
            .wake_pipe = wake_pipe,
            .api_key_owned = api_key_owned,
            .sushi_url_owned = sushi_url_owned,
            .root_owned = root_owned,
            .default_agent_owned = default_agent_owned,
            .ctx = try mcp_stdio.ServerCtx.init(
                allocator,
                io,
                sushi_url_owned,
                root_owned,
                api_key_owned,
                default_agent_owned,
                tools,
                has_root,
                null,
            ),
        };
        errdefer self.ctx.deinit();

        // Publish our own loopback URL to `pi_bridge` and attach in-process board hooks for `.sushi` workers.
        var url_buf: [64]u8 = undefined;
        const self_url = std.fmt.bufPrint(&url_buf, "http://127.0.0.1:{d}", .{bound_port}) catch unreachable;
        try self.ctx.bridge.setMcpUrl(self_url);
        self.ctx.attachBoardHooks();

        self.accept_thread = try std.Thread.spawn(.{}, acceptLoop, .{self});
        return self;
    }

    pub fn port(self: *const HttpMcpServer) u16 {
        return self.bound_port;
    }

    /// Cancels all active board/MCP waits immediately so external callers (e.g. `:12345` WebUI long-polls)
    /// unblock in `<1ms` during main-server shutdown before `stopAndDeinit()` destroys `self`.
    pub fn cancelAllWaits(self: *HttpMcpServer) void {
        self.ctx.cancelAll();
        self.ctx.board.shutdown();
    }

    pub fn stopAndDeinit(self: *HttpMcpServer) void {
        const a = self.allocator;
        self.stopping.store(true, .release);

        // Wake `poll()` immediately (0ms delay).
        const b = [1]u8{'q'};
        _ = std.c.write(self.wake_pipe[1], &b, 1);

        if (self.accept_thread) |th| {
            th.join();
            self.accept_thread = null;
        }

        // Cancel in-flight HTTP calls, wake blocked board waiters, & shut down spawned workers before draining conns.
        self.ctx.cancelAll();
        self.ctx.board.shutdown();
        self.ctx.bridge.shutdownAll();
        self.waitAllConns();

        self.ctx.deinit();
        _ = std.c.close(self.listen_fd);
        _ = std.c.close(self.wake_pipe[0]);
        _ = std.c.close(self.wake_pipe[1]);
        if (self.api_key_owned) |k| a.free(k);
        a.free(self.sushi_url_owned);
        a.free(self.root_owned);
        a.free(self.default_agent_owned);
        a.destroy(self);
    }

    fn tryConnEnter(self: *HttpMcpServer) bool {
        self.conn_mu.lockUncancelable(self.io);
        defer self.conn_mu.unlock(self.io);
        if (self.active_conns >= MAX_CONCURRENT_HTTP_CALLS) return false;
        self.active_conns += 1;
        return true;
    }

    fn connLeave(self: *HttpMcpServer) void {
        self.conn_mu.lockUncancelable(self.io);
        self.active_conns -= 1;
        const done = self.active_conns == 0;
        self.conn_mu.unlock(self.io);
        if (done) self.conn_done.broadcast(self.io);
    }

    fn waitAllConns(self: *HttpMcpServer) void {
        self.conn_mu.lockUncancelable(self.io);
        defer self.conn_mu.unlock(self.io);
        while (self.active_conns > 0) {
            self.conn_done.waitUncancelable(self.io, &self.conn_mu);
        }
    }

    fn acceptLoop(self: *HttpMcpServer) void {
        while (!self.stopping.load(.acquire)) {
            var fds = [_]posix.pollfd{
                .{ .fd = self.listen_fd, .events = posix.POLL.IN, .revents = 0 },
                .{ .fd = self.wake_pipe[0], .events = posix.POLL.IN, .revents = 0 },
            };
            const rc = std.c.poll(&fds, fds.len, -1);
            if (rc < 0) {
                if (posix.errno(rc) == .INTR) continue;
                break;
            }
            if ((fds[1].revents & posix.POLL.IN) != 0 or self.stopping.load(.acquire)) break;
            if ((fds[0].revents & posix.POLL.IN) == 0) continue;

            const cfd_raw = std.c.accept(self.listen_fd, null, null);
            if (cfd_raw < 0) {
                if (posix.errno(cfd_raw) == .INTR) continue;
                continue;
            }
            const cfd: posix.socket_t = @intCast(cfd_raw);
            _ = std.c.fcntl(cfd, std.c.F.SETFD, @as(c_int, std.c.FD_CLOEXEC));
            const one: c_int = 1;
            _ = std.c.setsockopt(cfd, posix.SOL.SOCKET, posix.SO.NOSIGPIPE, @ptrCast(&one), @sizeOf(c_int));

            if (!self.tryConnEnter()) {
                sendSimpleResponse(cfd, "503 Service Unavailable", "text/plain", "Too many concurrent MCP requests");
                _ = std.c.close(cfd);
                continue;
            }
            const job = self.allocator.create(ConnJob) catch {
                self.connLeave();
                _ = std.c.close(cfd);
                continue;
            };
            job.* = .{ .server = self, .fd = cfd };
            const t = std.Thread.spawn(.{}, ConnJob.run, .{job}) catch {
                self.allocator.destroy(job);
                self.connLeave();
                _ = std.c.close(cfd);
                continue;
            };
            t.detach();
        }
    }

    pub const BoardHttpResponse = struct {
        status_code: u16,
        status_line: []const u8,
        body: []const u8,
        owned: bool = false,

        pub fn deinit(self: BoardHttpResponse, allocator: std.mem.Allocator) void {
            if (self.owned) allocator.free(self.body);
        }
    };

    pub fn boardError(
        allocator: std.mem.Allocator,
        status_code: u16,
        status_line: []const u8,
        err_type: []const u8,
        message: []const u8,
    ) BoardHttpResponse {
        const body = http.ErrorEnvelope.refusal(status_code, err_type, message).body(allocator, .openai) catch {
            return .{ .status_code = status_code, .status_line = status_line, .body = "", .owned = false };
        };
        return .{ .status_code = status_code, .status_line = status_line, .body = body, .owned = true };
    }

    pub fn handleBoardMessages(self: *HttpMcpServer, allocator: std.mem.Allocator, query: []const u8) BoardHttpResponse {
        const q = parseBoardQuery(query) catch |err| return switch (err) {
            error.InvalidAgentName => boardError(allocator, 400, "400 Bad Request", "invalid_request_error", "invalid mention name"),
            else => boardError(allocator, 400, "400 Bad Request", "invalid_request_error", "invalid query parameter"),
        };
        const json = self.ctx.board.readJson(allocator, q.since, q.limit) catch {
            return boardError(allocator, 500, "500 Internal Server Error", "server_error", "internal error");
        };
        return .{ .status_code = 200, .status_line = "200 OK", .body = json, .owned = true };
    }

    pub fn handleBoardWait(self: *HttpMcpServer, allocator: std.mem.Allocator, query: []const u8) BoardHttpResponse {
        return self.handleBoardWaitWithPeer(allocator, query, null, mcp_board.MAX_WAIT_MS);
    }

    pub fn handleBoardWaitWithPeer(
        self: *HttpMcpServer,
        allocator: std.mem.Allocator,
        query: []const u8,
        peer_fd: ?posix.socket_t,
        max_timeout_ms: u64,
    ) BoardHttpResponse {
        const q = parseBoardQuery(query) catch |err| return switch (err) {
            error.InvalidAgentName => boardError(allocator, 400, "400 Bad Request", "invalid_request_error", "invalid mention name"),
            else => boardError(allocator, 400, "400 Bad Request", "invalid_request_error", "invalid query parameter"),
        };
        var cancel_slot: mcp_http.CancelSlot = .{};
        self.ctx.registerCall("http-board-wait", &cancel_slot) catch {
            return boardError(allocator, 500, "500 Internal Server Error", "server_error", "internal error");
        };
        defer self.ctx.unregisterCall(&cancel_slot);

        const clamped_timeout = @min(q.timeout_ms, max_timeout_ms);
        const json = self.ctx.board.waitJsonWithPeer(allocator, q.since, q.mention(), q.limit, clamped_timeout, &cancel_slot, peer_fd) catch |err| return switch (err) {
            error.InvalidAgentName => boardError(allocator, 400, "400 Bad Request", "invalid_request_error", "invalid mention name"),
            else => boardError(allocator, 500, "500 Internal Server Error", "server_error", "internal error"),
        };
        return .{ .status_code = 200, .status_line = "200 OK", .body = json, .owned = true };
    }

    pub fn handleBoardPost(self: *HttpMcpServer, allocator: std.mem.Allocator, body: []const u8) BoardHttpResponse {
        if (body.len > MAX_BOARD_POST_BYTES) {
            return boardError(allocator, 413, "413 Payload Too Large", "invalid_request_error", "payload exceeds 64 KiB limit");
        }
        var parsed = std.json.parseFromSlice(std.json.Value, allocator, body, .{}) catch {
            return boardError(allocator, 400, "400 Bad Request", "invalid_request_error", "invalid JSON body");
        };
        defer parsed.deinit();
        if (parsed.value != .object) {
            return boardError(allocator, 400, "400 Bad Request", "invalid_request_error", "body must be a JSON object");
        }
        const agent_v = parsed.value.object.get("agent") orelse {
            return boardError(allocator, 400, "400 Bad Request", "invalid_request_error", "missing string field 'agent'");
        };
        const text_v = parsed.value.object.get("text") orelse {
            return boardError(allocator, 400, "400 Bad Request", "invalid_request_error", "missing string field 'text'");
        };
        if (agent_v != .string or text_v != .string) {
            return boardError(allocator, 400, "400 Bad Request", "invalid_request_error", "'agent' and 'text' must be strings");
        }
        const mode = mcp_stdio.parseDeliveryOptions(parsed.value.object) catch |err| return switch (err) {
            error.InvalidDeliveryMode => boardError(allocator, 400, "400 Bad Request", "invalid_request_error", "'delivery' must be one of: auto, steer, follow_up, none"),
            error.InvalidNotifyFlag => boardError(allocator, 400, "400 Bad Request", "invalid_request_error", "'notify' must be a boolean"),
        };

        const json = self.ctx.postToBoardWithMode(allocator, agent_v.string, text_v.string, mode) catch |err| return switch (err) {
            error.InvalidAgentName => boardError(allocator, 400, "400 Bad Request", "invalid_request_error", "invalid agent name"),
            error.EmptyMessage => boardError(allocator, 400, "400 Bad Request", "invalid_request_error", "empty message"),
            error.MessageTooLarge => boardError(allocator, 413, "413 Payload Too Large", "invalid_request_error", "message exceeds 32 KiB limit"),
            error.ShuttingDown => boardError(allocator, 503, "503 Service Unavailable", "server_error", "server shutting down"),
            else => boardError(allocator, 500, "500 Internal Server Error", "server_error", "internal error"),
        };
        return .{ .status_code = 200, .status_line = "200 OK", .body = json, .owned = true };
    }

    pub fn handleBoardClear(self: *HttpMcpServer, allocator: std.mem.Allocator) BoardHttpResponse {
        const dropped = self.ctx.board.clear();
        const json = std.fmt.allocPrint(allocator, "{{\"cleared\":true,\"head\":0,\"dropped\":{d}}}", .{dropped}) catch {
            return boardError(allocator, 500, "500 Internal Server Error", "server_error", "internal error");
        };
        return .{ .status_code = 200, .status_line = "200 OK", .body = json, .owned = true };
    }

    pub fn handleBoardWorkers(self: *HttpMcpServer, allocator: std.mem.Allocator) BoardHttpResponse {
        var cancel_slot: mcp_http.CancelSlot = .{};
        const raw = self.ctx.bridge.status(null, 0, 10, &cancel_slot) catch {
            return boardError(allocator, 500, "500 Internal Server Error", "server_error", "internal error");
        };
        defer self.allocator.free(raw);
        const dup = allocator.dupe(u8, raw) catch {
            return boardError(allocator, 500, "500 Internal Server Error", "server_error", "internal error");
        };
        return .{ .status_code = 200, .status_line = "200 OK", .body = dup, .owned = true };
    }

    pub fn handleBoardWorkerAbort(self: *HttpMcpServer, allocator: std.mem.Allocator, body: []const u8) BoardHttpResponse {
        if (!self.ctx.allow_files) {
            return boardError(allocator, 403, "403 Forbidden", "permission_error", "worker control requires --mcp-root");
        }
        if (body.len > MAX_BOARD_POST_BYTES) {
            return boardError(allocator, 413, "413 Payload Too Large", "invalid_request_error", "payload too large");
        }
        var parsed = std.json.parseFromSlice(std.json.Value, allocator, body, .{}) catch {
            return boardError(allocator, 400, "400 Bad Request", "invalid_request_error", "invalid JSON body");
        };
        defer parsed.deinit();
        if (parsed.value != .object) {
            return boardError(allocator, 400, "400 Bad Request", "invalid_request_error", "body must be a JSON object");
        }
        const wid_v = parsed.value.object.get("worker_id") orelse {
            return boardError(allocator, 400, "400 Bad Request", "invalid_request_error", "missing string field 'worker_id'");
        };
        if (wid_v != .string or wid_v.string.len == 0) {
            return boardError(allocator, 400, "400 Bad Request", "invalid_request_error", "'worker_id' must be a non-empty string");
        }
        const terminate = if (parsed.value.object.get("terminate")) |tv| (tv == .bool and tv.bool) else false;

        const raw = self.ctx.bridge.abort(wid_v.string, terminate) catch |err| return switch (err) {
            error.WorkerNotFound => boardError(allocator, 404, "404 Not Found", "not_found_error", "worker not found"),
            else => boardError(allocator, 500, "500 Internal Server Error", "server_error", "worker abort failed"),
        };
        defer self.allocator.free(raw);
        const dup = allocator.dupe(u8, raw) catch {
            return boardError(allocator, 500, "500 Internal Server Error", "server_error", "internal error");
        };
        return .{ .status_code = 200, .status_line = "200 OK", .body = dup, .owned = true };
    }

    pub fn handleBoardWorkerLog(
        self: *HttpMcpServer,
        allocator: std.mem.Allocator,
        raw_worker_id: []const u8,
        query: []const u8,
    ) BoardHttpResponse {
        var wid_buf: [128]u8 = undefined;
        const wid_len = decodePercentInto(&wid_buf, raw_worker_id) catch {
            return boardError(allocator, 400, "400 Bad Request", "invalid_request_error", "invalid worker id");
        };
        const wid = wid_buf[0..wid_len];
        if (wid.len == 0) {
            return boardError(allocator, 400, "400 Bad Request", "invalid_request_error", "missing worker id");
        }
        const q = parseWorkerLogQuery(query) catch |err| return switch (err) {
            error.InvalidCategory => boardError(allocator, 400, "400 Bad Request", "invalid_request_error", "invalid category (expected all, lifecycle, thinking, assistant, tool, board, or usage)"),
            else => boardError(allocator, 400, "400 Bad Request", "invalid_request_error", "invalid query parameter"),
        };
        const json = self.ctx.bridge.workerLog(allocator, wid, q.category(), q.since, q.limit) catch |err| return switch (err) {
            error.InvalidCategory => boardError(allocator, 400, "400 Bad Request", "invalid_request_error", "invalid category (expected all, lifecycle, thinking, assistant, tool, board, or usage)"),
            error.WorkerNotFound => boardError(allocator, 404, "404 Not Found", "not_found_error", "worker not found"),
            else => boardError(allocator, 500, "500 Internal Server Error", "server_error", "internal error"),
        };
        return .{ .status_code = 200, .status_line = "200 OK", .body = json, .owned = true };
    }
};

pub const WorkerLogQueryParams = struct {
    since: u64 = 0,
    limit: usize = worker_log.DEFAULT_QUERY_LIMIT,
    category_buf: [32]u8 = undefined,
    category_len: usize = 0,
    has_category: bool = false,

    pub fn category(self: *const WorkerLogQueryParams) ?[]const u8 {
        return if (self.has_category) self.category_buf[0..self.category_len] else null;
    }
};

pub fn extractWorkerLogId(path: []const u8, prefix: []const u8) ?[]const u8 {
    const suffix = "/log";
    if (!std.mem.startsWith(u8, path, prefix)) return null;
    if (!std.mem.endsWith(u8, path, suffix)) return null;
    if (path.len <= prefix.len + suffix.len) return null;
    const id = path[prefix.len .. path.len - suffix.len];
    if (std.mem.indexOfScalar(u8, id, '/') != null) return null;
    return id;
}

pub fn parseWorkerLogQuery(query: []const u8) !WorkerLogQueryParams {
    var params: WorkerLogQueryParams = .{};
    if (query.len == 0) return params;
    var it = std.mem.splitScalar(u8, query, '&');
    while (it.next()) |pair| {
        if (pair.len == 0) continue;
        const eq = std.mem.indexOfScalar(u8, pair, '=');
        const key = if (eq) |e| pair[0..e] else pair;
        const val = if (eq) |e| pair[e + 1 ..] else "";
        if (std.mem.eql(u8, key, "since")) {
            if (val.len > 0) {
                params.since = std.fmt.parseInt(u64, val, 10) catch return error.InvalidQueryParam;
            }
        } else if (std.mem.eql(u8, key, "limit")) {
            if (val.len > 0) {
                const lim = std.fmt.parseInt(usize, val, 10) catch return error.InvalidQueryParam;
                if (lim == 0) return error.InvalidQueryParam;
                params.limit = lim;
            }
        } else if (std.mem.eql(u8, key, "category")) {
            if (val.len > 0) {
                params.category_len = decodePercentInto(&params.category_buf, val) catch return error.InvalidCategory;
                params.has_category = true;
                _ = try worker_log.parseCategoryFilter(params.category());
            } else {
                params.category_len = 0;
                params.has_category = false;
            }
        }
    }
    return params;
}

pub const BoardQueryParams = struct {
    since: u64 = 0,
    limit: usize = mcp_board.DEFAULT_READ_LIMIT,
    timeout_ms: u64 = mcp_board.DEFAULT_WAIT_MS,
    mention_buf: [mcp_board.MAX_AGENT_NAME_BYTES]u8 = undefined,
    mention_len: usize = 0,
    has_mention: bool = false,

    pub fn mention(self: *const BoardQueryParams) ?[]const u8 {
        return if (self.has_mention) self.mention_buf[0..self.mention_len] else null;
    }
};

fn decodePercentInto(dst: []u8, src: []const u8) !usize {
    var out_i: usize = 0;
    var i: usize = 0;
    while (i < src.len) : (i += 1) {
        if (out_i >= dst.len) return error.InvalidAgentName;
        if (src[i] == '%') {
            if (i + 2 >= src.len) return error.InvalidAgentName;
            const hi = std.fmt.charToDigit(src[i + 1], 16) catch return error.InvalidAgentName;
            const lo = std.fmt.charToDigit(src[i + 2], 16) catch return error.InvalidAgentName;
            dst[out_i] = (hi << 4) | lo;
            out_i += 1;
            i += 2;
        } else {
            dst[out_i] = src[i];
            out_i += 1;
        }
    }
    return out_i;
}

pub fn parseBoardQuery(query: []const u8) !BoardQueryParams {
    var params: BoardQueryParams = .{};
    if (query.len == 0) return params;
    var it = std.mem.splitScalar(u8, query, '&');
    while (it.next()) |pair| {
        if (pair.len == 0) continue;
        const eq = std.mem.indexOfScalar(u8, pair, '=');
        const key = if (eq) |e| pair[0..e] else pair;
        const val = if (eq) |e| pair[e + 1 ..] else "";
        if (std.mem.eql(u8, key, "since")) {
            if (val.len > 0) {
                params.since = std.fmt.parseInt(u64, val, 10) catch return error.InvalidQueryParam;
            }
        } else if (std.mem.eql(u8, key, "limit")) {
            if (val.len > 0) {
                const lim = std.fmt.parseInt(usize, val, 10) catch return error.InvalidQueryParam;
                if (lim == 0) return error.InvalidQueryParam;
                params.limit = lim;
            }
        } else if (std.mem.eql(u8, key, "timeout_ms")) {
            if (val.len > 0) {
                params.timeout_ms = std.fmt.parseInt(u64, val, 10) catch return error.InvalidQueryParam;
            }
        } else if (std.mem.eql(u8, key, "mention")) {
            if (val.len > 0) {
                params.mention_len = try decodePercentInto(&params.mention_buf, val);
                params.has_mention = true;
            } else {
                params.mention_len = 0;
                params.has_mention = false;
            }
        }
    }
    return params;
}

const ConnJob = struct {
    server: *HttpMcpServer,
    fd: posix.socket_t,

    fn run(job: *ConnJob) void {
        const self = job.server;
        const fd = job.fd;
        self.allocator.destroy(job);
        defer {
            _ = std.c.close(fd);
            self.connLeave();
        }
        handleConnection(self, fd);
    }
};

/// Returns true iff `host` (from an HTTP `Host` header) is strictly a loopback authority
/// (`localhost[:port]`, `127.0.0.1[:port]`, or `[::1][:port]`).
pub fn isLoopbackHost(host_raw: []const u8) bool {
    const rest = std.mem.trim(u8, host_raw, " \t");
    if (rest.len == 0) return false;
    if (std.mem.indexOfAny(u8, rest, "/?#\\@ \t\r\n") != null) return false;
    if (std.mem.startsWith(u8, rest, "[::1]")) {
        const tail = rest["[::1]".len..];
        if (tail.len == 0) return true;
        if (tail[0] != ':') return false;
        _ = std.fmt.parseInt(u16, tail[1..], 10) catch return false;
        return true;
    }
    const colon = std.mem.indexOfScalar(u8, rest, ':');
    const host = if (colon) |c| rest[0..c] else rest;
    if (!std.mem.eql(u8, host, "localhost") and !std.mem.eql(u8, host, "127.0.0.1")) return false;
    if (colon) |c| {
        _ = std.fmt.parseInt(u16, rest[c + 1 ..], 10) catch return false;
    }
    return true;
}

/// Returns true iff `origin` is a loopback origin (`http(s)://localhost[:port]`, `127.0.0.1[:port]`, `[::1][:port]`).
pub fn isLoopbackOrigin(origin: []const u8) bool {
    const trimmed = std.mem.trim(u8, origin, " \t");
    const rest = if (std.mem.startsWith(u8, trimmed, "http://"))
        trimmed["http://".len..]
    else if (std.mem.startsWith(u8, trimmed, "https://"))
        trimmed["https://".len..]
    else
        return false;
    return isLoopbackHost(rest);
}

fn bearerMatches(expected_key: []const u8, auth_header: ?[]const u8) bool {
    const raw = auth_header orelse return false;
    const trimmed = std.mem.trim(u8, raw, " \t");
    if (trimmed.len < "Bearer ".len) return false;
    if (!std.ascii.eqlIgnoreCase(trimmed[0.."Bearer ".len], "Bearer ")) return false;
    const token = std.mem.trim(u8, trimmed["Bearer ".len..], " \t");
    if (token.len != expected_key.len) return false;
    var diff: u8 = 0;
    for (token, expected_key) |a, b| diff |= a ^ b;
    return diff == 0;
}

fn writeAllSock(fd: posix.socket_t, data: []const u8) void {
    var off: usize = 0;
    while (off < data.len) {
        const n = std.c.write(fd, data[off..].ptr, data.len - off);
        if (n < 0) {
            if (posix.errno(n) == .INTR) continue;
            return;
        }
        if (n == 0) return;
        off += @intCast(n);
    }
}

fn sendSimpleResponse(fd: posix.socket_t, status: []const u8, content_type: []const u8, body: []const u8) void {
    var hdr_buf: [512]u8 = undefined;
    const hdr = std.fmt.bufPrint(
        &hdr_buf,
        "HTTP/1.1 {s}\r\nContent-Type: {s}\r\nContent-Length: {d}\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n",
        .{ status, content_type, body.len },
    ) catch return;
    writeAllSock(fd, hdr);
    if (body.len > 0) writeAllSock(fd, body);
}

/// Interruptible socket read: blocks in kernel `poll([fd, wake_fd], timeout_ms)` at 0% CPU
/// and returns `null` immediately (<1ms) when `stopAndDeinit()` signals `wake_fd` or on timeout/EOF.
fn readInterruptible(fd: posix.socket_t, wake_fd: posix.fd_t, buf: []u8, timeout_ms: c_int) ?usize {
    while (true) {
        var fds = [_]posix.pollfd{
            .{ .fd = fd, .events = posix.POLL.IN, .revents = 0 },
            .{ .fd = wake_fd, .events = posix.POLL.IN, .revents = 0 },
        };
        const rc = std.c.poll(&fds, fds.len, timeout_ms);
        if (rc < 0) {
            if (posix.errno(rc) == .INTR) continue;
            return null;
        }
        if (rc == 0) return null; // timeout
        if ((fds[1].revents & posix.POLL.IN) != 0) return null; // server shutting down
        if ((fds[0].revents & (posix.POLL.IN | posix.POLL.HUP | posix.POLL.ERR)) == 0) continue;

        const n = std.c.read(fd, buf.ptr, buf.len);
        if (n < 0) {
            if (posix.errno(n) == .INTR) continue;
            return null;
        }
        if (n == 0) return null;
        return @intCast(n);
    }
}

fn handleConnection(self: *HttpMcpServer, fd: posix.socket_t) void {
    const a = self.allocator;
    const tv: posix.timeval = .{ .sec = 30, .usec = 0 };
    _ = std.c.setsockopt(fd, posix.SOL.SOCKET, posix.SO.SNDTIMEO, @ptrCast(&tv), @sizeOf(posix.timeval));

    // 1. Read HTTP request headers up to `\r\n\r\n` (strictly capped at MAX_HEADER_BYTES, shutdown-interruptible).
    var raw: std.ArrayList(u8) = .empty;
    defer raw.deinit(a);
    var rbuf: [4096]u8 = undefined;
    var header_end: ?usize = null;
    while (header_end == null) {
        const nu = readInterruptible(fd, self.wake_pipe[0], &rbuf, 30_000) orelse return;
        if (raw.items.len + nu > MAX_HEADER_BYTES + 4096) {
            sendSimpleResponse(fd, "431 Request Header Fields Too Large", "text/plain", "Headers too large");
            return;
        }
        raw.appendSlice(a, rbuf[0..nu]) catch return;
        if (std.mem.indexOf(u8, raw.items, "\r\n\r\n")) |sep| {
            if (sep > MAX_HEADER_BYTES) {
                sendSimpleResponse(fd, "431 Request Header Fields Too Large", "text/plain", "Headers too large");
                return;
            }
            header_end = sep;
        }
    }

    const sep = header_end.?;
    const head = raw.items[0..sep];
    const first_crlf = std.mem.indexOf(u8, head, "\r\n") orelse head.len;
    const req_line = head[0..first_crlf];
    var parts = std.mem.splitScalar(u8, req_line, ' ');
    const method = parts.next() orelse {
        sendSimpleResponse(fd, "400 Bad Request", "text/plain", "Bad request line");
        return;
    };
    const raw_target = parts.next() orelse {
        sendSimpleResponse(fd, "400 Bad Request", "text/plain", "Bad request line");
        return;
    };
    const qpos = std.mem.indexOfScalar(u8, raw_target, '?') orelse raw_target.len;
    const path = raw_target[0..qpos];
    const query = if (qpos < raw_target.len) raw_target[qpos + 1 ..] else "";

    var content_length: usize = 0;
    var has_content_length = false;
    var bad_framing = false;
    var origin_forbidden = false;
    var host_forbidden = false;
    var auth_hdr: ?[]const u8 = null;

    var lines = std.mem.splitSequence(u8, head[first_crlf..], "\r\n");
    while (lines.next()) |line| {
        if (line.len == 0) continue;
        const colon = std.mem.indexOfScalar(u8, line, ':') orelse continue;
        const name = std.mem.trim(u8, line[0..colon], " \t");
        const val = std.mem.trim(u8, line[colon + 1 ..], " \t");
        if (std.ascii.eqlIgnoreCase(name, "content-length")) {
            if (has_content_length) {
                bad_framing = true;
            } else {
                content_length = std.fmt.parseInt(usize, val, 10) catch {
                    sendSimpleResponse(fd, "400 Bad Request", "text/plain", "Invalid Content-Length");
                    return;
                };
                has_content_length = true;
            }
        } else if (std.ascii.eqlIgnoreCase(name, "transfer-encoding")) {
            bad_framing = true;
        } else if (std.ascii.eqlIgnoreCase(name, "origin")) {
            // Validate EVERY Origin header immediately so a trailing loopback Origin cannot mask a malicious one.
            if (!isLoopbackOrigin(val)) origin_forbidden = true;
        } else if (std.ascii.eqlIgnoreCase(name, "host")) {
            // Validate EVERY Host header against loopback to block DNS rebinding even without Origin.
            if (!isLoopbackHost(val)) host_forbidden = true;
        } else if (std.ascii.eqlIgnoreCase(name, "authorization")) {
            auth_hdr = val;
        }
    }

    // 2. Security gates: Origin & Host DNS-rebinding checks + framing guard + optional Bearer API key check.
    if (origin_forbidden) {
        sendSimpleResponse(fd, "403 Forbidden", "text/plain", "Forbidden non-loopback Origin");
        return;
    }
    if (host_forbidden) {
        sendSimpleResponse(fd, "403 Forbidden", "text/plain", "Forbidden non-loopback Host");
        return;
    }
    if (bad_framing) {
        sendSimpleResponse(fd, "400 Bad Request", "text/plain", "Unsupported Transfer-Encoding or duplicate Content-Length");
        return;
    }
    if (self.api_key_owned) |key| {
        if (!bearerMatches(key, auth_hdr)) {
            sendSimpleResponse(fd, "401 Unauthorized", "text/plain", "Unauthorized");
            return;
        }
    }

    // 3. Route dispatch: `POST /mcp` + loopback-guarded `/board/{messages,wait,post,clear,workers,workers/<id>/log}`.
    const is_mcp = std.mem.eql(u8, path, "/mcp");
    const is_board_messages = std.mem.eql(u8, path, "/board/messages");
    const is_board_wait = std.mem.eql(u8, path, "/board/wait");
    const is_board_post = std.mem.eql(u8, path, "/board/post");
    const is_board_clear = std.mem.eql(u8, path, "/board/clear");
    const is_board_workers = std.mem.eql(u8, path, "/board/workers");
    const board_worker_log_id = extractWorkerLogId(path, "/board/workers/");

    if (!is_mcp and !is_board_messages and !is_board_wait and !is_board_post and !is_board_clear and !is_board_workers and board_worker_log_id == null) {
        sendSimpleResponse(fd, "404 Not Found", "text/plain", "Not Found (use POST /mcp or /board/*)");
        return;
    }

    if (is_board_messages or is_board_wait or is_board_workers or board_worker_log_id != null) {
        if (!std.mem.eql(u8, method, "GET")) {
            sendSimpleResponse(fd, "405 Method Not Allowed", "text/plain", "Method Not Allowed (use GET)");
            return;
        }
        const resp = if (is_board_messages)
            self.handleBoardMessages(a, query)
        else if (is_board_wait)
            self.handleBoardWaitWithPeer(a, query, fd, mcp_board.MAX_WAIT_MS)
        else if (board_worker_log_id) |wid|
            self.handleBoardWorkerLog(a, wid, query)
        else
            self.handleBoardWorkers(a);
        defer resp.deinit(a);
        sendSimpleResponse(fd, resp.status_line, "application/json", resp.body);
        return;
    }

    // Remaining routes (`POST /mcp`, `POST /board/post`, `POST /board/clear`) require POST.
    if (!std.mem.eql(u8, method, "POST")) {
        sendSimpleResponse(fd, "405 Method Not Allowed", "text/plain", "Method Not Allowed (use POST)");
        return;
    }
    if (is_board_clear) {
        if (has_content_length and content_length > MAX_BOARD_POST_BYTES) {
            const resp = HttpMcpServer.boardError(a, 413, "413 Payload Too Large", "invalid_request_error", "payload exceeds 64 KiB limit");
            defer resp.deinit(a);
            sendSimpleResponse(fd, resp.status_line, "application/json", resp.body);
            return;
        }
        const resp = self.handleBoardClear(a);
        defer resp.deinit(a);
        sendSimpleResponse(fd, resp.status_line, "application/json", resp.body);
        return;
    }
    if (!has_content_length) {
        sendSimpleResponse(fd, "411 Length Required", "text/plain", "Content-Length required");
        return;
    }
    const max_len: usize = if (is_board_post) MAX_BOARD_POST_BYTES else MAX_BODY_BYTES;
    if (content_length > max_len) {
        if (is_board_post) {
            const resp = HttpMcpServer.boardError(a, 413, "413 Payload Too Large", "invalid_request_error", "payload exceeds 64 KiB limit");
            defer resp.deinit(a);
            sendSimpleResponse(fd, resp.status_line, "application/json", resp.body);
        } else {
            sendSimpleResponse(fd, "413 Payload Too Large", "text/plain", "MCP payload exceeds 4 MiB limit");
        }
        return;
    }

    // 4. Read exact request body (interruptible on server stop).
    const body_start = sep + 4;
    const target_total = body_start + content_length;
    while (raw.items.len < target_total) {
        const want = @min(rbuf.len, target_total - raw.items.len);
        const nu = readInterruptible(fd, self.wake_pipe[0], rbuf[0..want], 30_000) orelse {
            if (!self.stopping.load(.acquire)) {
                sendSimpleResponse(fd, "400 Bad Request", "text/plain", "Truncated request body");
            }
            return;
        };
        raw.appendSlice(a, rbuf[0..nu]) catch return;
    }
    if (self.stopping.load(.acquire)) return;
    const body = raw.items[body_start..target_total];

    if (is_board_post) {
        const resp = self.handleBoardPost(a, body);
        defer resp.deinit(a);
        sendSimpleResponse(fd, resp.status_line, "application/json", resp.body);
        return;
    }

    // 5. Dispatch `POST /mcp` through shared `mcp_stdio.dispatchJsonRpcLineSync`.
    var cancel_slot: mcp_http.CancelSlot = .{};
    self.ctx.registerCall("http-mcp", &cancel_slot) catch {
        const err_line = http.formatJsonRpcError(a, "null", -32603, "Internal MCP server error") catch return;
        defer a.free(err_line);
        sendSimpleResponse(fd, "500 Internal Server Error", "application/json", err_line);
        return;
    };
    defer self.ctx.unregisterCall(&cancel_slot);
    const resp_opt = mcp_stdio.dispatchJsonRpcLineSync(&self.ctx, body, &cancel_slot) catch {
        const err_line = http.formatJsonRpcError(a, "null", -32603, "Internal MCP server error") catch return;
        defer a.free(err_line);
        sendSimpleResponse(fd, "500 Internal Server Error", "application/json", err_line);
        return;
    };
    if (resp_opt) |resp_json| {
        defer a.free(resp_json);
        sendSimpleResponse(fd, "200 OK", "application/json", resp_json);
    } else {
        sendSimpleResponse(fd, "202 Accepted", "application/json", "");
    }
}

// ── Host Unit Tests ─────────────────────────────────────────────────────

test "mcp_http_server: isLoopbackOrigin accepts loopback and rejects remote/smuggled origins" {
    try std.testing.expect(isLoopbackOrigin("http://127.0.0.1:12345"));
    try std.testing.expect(isLoopbackOrigin("http://localhost:12346"));
    try std.testing.expect(isLoopbackOrigin("http://[::1]:8080"));
    try std.testing.expect(isLoopbackOrigin("https://localhost"));
    try std.testing.expect(!isLoopbackOrigin("https://evil.example"));
    try std.testing.expect(!isLoopbackOrigin("http://localhost.evil.example"));
    try std.testing.expect(!isLoopbackOrigin("http://127.0.0.1@evil.example"));
    try std.testing.expect(!isLoopbackOrigin("null"));
}

fn sendRawHttp(allocator: std.mem.Allocator, port_num: u16, raw_req: []const u8) ![]u8 {
    const s_raw = std.c.socket(posix.AF.INET, posix.SOCK.STREAM, 0);
    if (s_raw < 0) return error.SocketFailed;
    const s: posix.socket_t = @intCast(s_raw);
    defer _ = std.c.close(s);

    var addr: posix.sockaddr.in = .{
        .family = posix.AF.INET,
        .port = std.mem.nativeToBig(u16, port_num),
        .addr = @bitCast([4]u8{ 127, 0, 0, 1 }),
    };
    if (std.c.connect(s, @ptrCast(&addr), @sizeOf(posix.sockaddr.in)) != 0) return error.ConnectFailed;
    writeAllSock(s, raw_req);

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    var buf: [4096]u8 = undefined;
    while (true) {
        const n = std.c.read(s, &buf, buf.len);
        if (n < 0) {
            if (posix.errno(n) == .INTR) continue;
            break;
        }
        if (n == 0) break;
        try out.appendSlice(allocator, buf[0..@intCast(n)]);
    }
    return out.toOwnedSlice(allocator);
}

test "mcp_http_server: POST /mcp tools/list, Origin guard, Bearer auth, notification 202, filesystem-blind default, and clean 0-CPU shutdown" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    const srv = try HttpMcpServer.start(a, io, .{
        .listen_port = 0,
        .sushi_url = "http://127.0.0.1:1",
        .api_key = "s3cr3t-tok",
        .mcp_root = null, // default filesystem-blind mode!
    });
    defer srv.stopAndDeinit();
    const p = srv.port();

    // 1. Missing Authorization header -> 401
    {
        const body = "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"ping\"}";
        const req = try std.fmt.allocPrint(a, "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nContent-Length: {d}\r\n\r\n{s}", .{ p, body.len, body });
        defer a.free(req);
        const resp = try sendRawHttp(a, p, req);
        defer a.free(resp);
        try std.testing.expect(std.mem.startsWith(u8, resp, "HTTP/1.1 401 "));
    }

    // 2. Non-loopback Origin, duplicate Origin smuggling, bad Host, and duplicate Content-Length -> 403 / 400.
    {
        const body = "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"ping\"}";
        const req = try std.fmt.allocPrint(a, "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nOrigin: https://evil.example\r\nAuthorization: Bearer s3cr3t-tok\r\nContent-Length: {d}\r\n\r\n{s}", .{ p, body.len, body });
        defer a.free(req);
        const resp = try sendRawHttp(a, p, req);
        defer a.free(resp);
        try std.testing.expect(std.mem.startsWith(u8, resp, "HTTP/1.1 403 "));

        // Duplicate Origin: malicious Origin followed by loopback Origin MUST still be 403!
        const dup_orig = try std.fmt.allocPrint(a, "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nOrigin: https://evil.example\r\nOrigin: http://127.0.0.1:{d}\r\nAuthorization: Bearer s3cr3t-tok\r\nContent-Length: {d}\r\n\r\n{s}", .{ p, p, body.len, body });
        defer a.free(dup_orig);
        const resp_dup = try sendRawHttp(a, p, dup_orig);
        defer a.free(resp_dup);
        try std.testing.expect(std.mem.startsWith(u8, resp_dup, "HTTP/1.1 403 "));

        // Non-loopback Host (DNS rebinding without Origin) -> 403!
        const bad_host = try std.fmt.allocPrint(a, "POST /mcp HTTP/1.1\r\nHost: rebind.evil.example:{d}\r\nAuthorization: Bearer s3cr3t-tok\r\nContent-Length: {d}\r\n\r\n{s}", .{ p, body.len, body });
        defer a.free(bad_host);
        const resp_host = try sendRawHttp(a, p, bad_host);
        defer a.free(resp_host);
        try std.testing.expect(std.mem.startsWith(u8, resp_host, "HTTP/1.1 403 "));

        // Duplicate Content-Length -> 400!
        const dup_cl = try std.fmt.allocPrint(a, "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer s3cr3t-tok\r\nContent-Length: {d}\r\nContent-Length: {d}\r\n\r\n{s}", .{ p, body.len, body.len, body });
        defer a.free(dup_cl);
        const resp_cl = try sendRawHttp(a, p, dup_cl);
        defer a.free(resp_cl);
        try std.testing.expect(std.mem.startsWith(u8, resp_cl, "HTTP/1.1 400 "));
    }

    // 3. Valid Bearer + loopback Origin: tools/list exposes ONLY direct tools (no agent_* when mcp_root == null).
    {
        const body = "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"tools/list\"}";
        const req = try std.fmt.allocPrint(a, "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nOrigin: http://127.0.0.1:12345\r\nAuthorization: Bearer s3cr3t-tok\r\nContent-Length: {d}\r\n\r\n{s}", .{ p, body.len, body });
        defer a.free(req);
        const resp = try sendRawHttp(a, p, req);
        defer a.free(resp);
        try std.testing.expect(std.mem.startsWith(u8, resp, "HTTP/1.1 200 "));
        try std.testing.expect(std.mem.indexOf(u8, resp, "list_models") != null);
        try std.testing.expect(std.mem.indexOf(u8, resp, "server_status") != null);
        try std.testing.expect(std.mem.indexOf(u8, resp, "\"chat\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, resp, "board_post") != null);
        try std.testing.expect(std.mem.indexOf(u8, resp, "board_read") != null);
        try std.testing.expect(std.mem.indexOf(u8, resp, "board_wait") != null);
        try std.testing.expect(std.mem.indexOf(u8, resp, "agent_spawn") == null);
    }

    // 4. chat with `files` refused when mcp_root == null (filesystem-blind default).
    {
        const body = "{\"jsonrpc\":\"2.0\",\"id\":3,\"method\":\"tools/call\",\"params\":{\"name\":\"chat\",\"arguments\":{\"prompt\":\"hi\",\"files\":[\"a.txt\"]}}}";
        const req = try std.fmt.allocPrint(a, "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer s3cr3t-tok\r\nContent-Length: {d}\r\n\r\n{s}", .{ p, body.len, body });
        defer a.free(req);
        const resp = try sendRawHttp(a, p, req);
        defer a.free(resp);
        try std.testing.expect(std.mem.startsWith(u8, resp, "HTTP/1.1 200 "));
        try std.testing.expect(std.mem.indexOf(u8, resp, "\"isError\":true") != null);
        try std.testing.expect(std.mem.indexOf(u8, resp, "--mcp-root") != null);
    }

    // 5. Notification -> 202 Accepted with empty body.
    {
        const body = "{\"jsonrpc\":\"2.0\",\"method\":\"notifications/initialized\"}";
        const req = try std.fmt.allocPrint(a, "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer s3cr3t-tok\r\nContent-Length: {d}\r\n\r\n{s}", .{ p, body.len, body });
        defer a.free(req);
        const resp = try sendRawHttp(a, p, req);
        defer a.free(resp);
        try std.testing.expect(std.mem.startsWith(u8, resp, "HTTP/1.1 202 "));
    }

    // 6. Wrong method & wrong path -> 405 & 404.
    {
        const req_get = try std.fmt.allocPrint(a, "GET /mcp HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer s3cr3t-tok\r\n\r\n", .{p});
        defer a.free(req_get);
        const resp_get = try sendRawHttp(a, p, req_get);
        defer a.free(resp_get);
        try std.testing.expect(std.mem.startsWith(u8, resp_get, "HTTP/1.1 405 "));

        const req_404 = try std.fmt.allocPrint(a, "POST /other HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer s3cr3t-tok\r\nContent-Length: 0\r\n\r\n", .{p});
        defer a.free(req_404);
        const resp_404 = try sendRawHttp(a, p, req_404);
        defer a.free(resp_404);
        try std.testing.expect(std.mem.startsWith(u8, resp_404, "HTTP/1.1 404 "));
    }
}

test "mcp_http_server: open idle TCP client socket exits promptly (<1s) on stopAndDeinit" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    const srv = try HttpMcpServer.start(a, io, .{
        .listen_port = 0,
        .sushi_url = "http://127.0.0.1:1",
    });
    const p = srv.port();

    // Open a TCP connection and send nothing (idle socket sitting in handleConnection).
    const idle_raw = std.c.socket(posix.AF.INET, posix.SOCK.STREAM, 0);
    try std.testing.expect(idle_raw >= 0);
    const idle_fd: posix.socket_t = @intCast(idle_raw);
    defer _ = std.c.close(idle_fd);
    var addr: posix.sockaddr.in = .{
        .family = posix.AF.INET,
        .port = std.mem.nativeToBig(u16, p),
        .addr = @bitCast([4]u8{ 127, 0, 0, 1 }),
    };
    try std.testing.expectEqual(@as(c_int, 0), std.c.connect(idle_fd, @ptrCast(&addr), @sizeOf(posix.sockaddr.in)));
    std.Io.sleep(io, .fromMilliseconds(20), .awake) catch {};

    const t0 = std.Io.Timestamp.now(io, .awake).toNanoseconds();
    srv.stopAndDeinit();
    const dt_ms = @divTrunc(std.Io.Timestamp.now(io, .awake).toNanoseconds() - t0, std.time.ns_per_ms);
    try std.testing.expect(dt_ms < 1000);
}

test "mcp_http_server: /board/{messages,wait,post,workers} security gates, instant wait wakeup, and end-to-end worker auto-steer" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_real = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_real);

    // Mock RPC agent that atomically records SUSHI_AGENT_NAME + SUSHI_MCP_URL and handles prompt/steer.
    const script_path = try std.fs.path.join(a, &.{ root_real, "http_board_agent.py" });
    defer a.free(script_path);
    {
        var f = try std.Io.Dir.createFileAbsolute(io, script_path, .{ .truncate = true });
        defer f.close(io);
        var wbuf: [1024]u8 = undefined;
        var w = f.writer(io, &wbuf);
        try w.interface.writeAll(
            \\#!/usr/bin/env python3
            \\import json, os, sys
            \\name = os.environ.get("SUSHI_AGENT_NAME", "")
            \\if name:
            \\    dst = os.path.join(os.getcwd(), "env_" + name + ".json")
            \\    tmp = dst + ".tmp." + str(os.getpid())
            \\    with open(tmp, "w") as fp:
            \\        json.dump({"name": name, "mcp_url": os.environ.get("SUSHI_MCP_URL")}, fp)
            \\        fp.flush()
            \\    os.replace(tmp, dst)
            \\def emit(o):
            \\    sys.stdout.write(json.dumps(o) + "\n")
            \\    sys.stdout.flush()
            \\for raw in sys.stdin:
            \\    raw = raw.strip()
            \\    if not raw: continue
            \\    c = json.loads(raw)
            \\    t = c.get("type")
            \\    if t == "prompt":
            \\        emit({"id": c.get("id"), "type": "response", "command": "prompt", "success": True, "data": {"disposition": "started"}})
            \\        emit({"type": "agent_start"})
            \\        emit({"type": "turn_start"})
            \\        if c.get("streamingBehavior") == "followUp":
            \\            emit({"type": "message_end", "message": {"role": "assistant", "content": [{"type": "text", "text": "woken:" + c["message"]}]}})
            \\            emit({"type": "turn_end"})
            \\            emit({"type": "agent_end", "willRetry": False})
            \\        else:
            \\            emit({"type": "message_update", "assistantMessageEvent": {"type": "text_delta", "contentIndex": 0, "delta": "running:" + c["message"]}})
            \\    elif t == "steer":
            \\        emit({"id": c.get("id"), "type": "response", "command": "steer", "success": True, "data": {"disposition": "queued"}})
            \\        emit({"type": "message_end", "message": {"role": "assistant", "content": [{"type": "text", "text": "steered:" + c["message"]}]}})
            \\        emit({"type": "turn_end"})
            \\        emit({"type": "agent_end", "willRetry": False})
            \\    elif t == "abort":
            \\        emit({"id": c.get("id"), "type": "response", "command": "abort", "success": True})
            \\
        );
        try w.interface.flush();
    }
    const script_z = try a.dupeSentinel(u8, script_path, 0);
    defer a.free(script_z);
    try std.testing.expectEqual(@as(c_int, 0), std.c.chmod(script_z.ptr, 0o700));

    const srv = try HttpMcpServer.start(a, io, .{
        .listen_port = 0,
        .sushi_url = "http://127.0.0.1:1",
        .api_key = "board-secret",
        .mcp_root = root_real,
        .default_agent = script_path,
    });
    defer srv.stopAndDeinit();
    const p = srv.port();

    // 1. Security gates on `/board/*`: missing auth -> 401, bad Origin -> 403, bad Host -> 403.
    {
        const r_unauth = try std.fmt.allocPrint(a, "GET /board/messages HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\n\r\n", .{p});
        defer a.free(r_unauth);
        const resp_u = try sendRawHttp(a, p, r_unauth);
        defer a.free(resp_u);
        try std.testing.expect(std.mem.startsWith(u8, resp_u, "HTTP/1.1 401 "));

        const r_orig = try std.fmt.allocPrint(a, "GET /board/workers HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nOrigin: https://evil.example\r\nAuthorization: Bearer board-secret\r\n\r\n", .{p});
        defer a.free(r_orig);
        const resp_o = try sendRawHttp(a, p, r_orig);
        defer a.free(resp_o);
        try std.testing.expect(std.mem.startsWith(u8, resp_o, "HTTP/1.1 403 "));

        const r_host = try std.fmt.allocPrint(a, "GET /board/wait?since=0&timeout_ms=10 HTTP/1.1\r\nHost: evil.example:{d}\r\nAuthorization: Bearer board-secret\r\n\r\n", .{p});
        defer a.free(r_host);
        const resp_h = try sendRawHttp(a, p, r_host);
        defer a.free(resp_h);
        try std.testing.expect(std.mem.startsWith(u8, resp_h, "HTTP/1.1 403 "));
    }

    // 2. Validation errors: bad mention -> 400, bad agent -> 400, oversized message -> 413, wrong method -> 405.
    {
        const r_bad_m = try std.fmt.allocPrint(a, "GET /board/wait?mention=BAD%20NAME HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer board-secret\r\n\r\n", .{p});
        defer a.free(r_bad_m);
        const resp_bm = try sendRawHttp(a, p, r_bad_m);
        defer a.free(resp_bm);
        try std.testing.expect(std.mem.startsWith(u8, resp_bm, "HTTP/1.1 400 "));

        const bad_body = "{\"agent\":\"all\",\"text\":\"forbidden\"}";
        const r_bad_a = try std.fmt.allocPrint(a, "POST /board/post HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer board-secret\r\nContent-Length: {d}\r\n\r\n{s}", .{ p, bad_body.len, bad_body });
        defer a.free(r_bad_a);
        const resp_ba = try sendRawHttp(a, p, r_bad_a);
        defer a.free(resp_ba);
        try std.testing.expect(std.mem.startsWith(u8, resp_ba, "HTTP/1.1 400 "));

        const r_big = try std.fmt.allocPrint(a, "POST /board/post HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer board-secret\r\nContent-Length: 70000\r\n\r\n", .{p});
        defer a.free(r_big);
        const resp_big = try sendRawHttp(a, p, r_big);
        defer a.free(resp_big);
        try std.testing.expect(std.mem.startsWith(u8, resp_big, "HTTP/1.1 413 "));

        const r_405 = try std.fmt.allocPrint(a, "GET /board/post HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer board-secret\r\n\r\n", .{p});
        defer a.free(r_405);
        const resp_405 = try sendRawHttp(a, p, r_405);
        defer a.free(resp_405);
        try std.testing.expect(std.mem.startsWith(u8, resp_405, "HTTP/1.1 405 "));
    }

    // 3. Spawn named worker `alice` via POST /mcp -> verify `SUSHI_MCP_URL` auto-injected + listed by GET /board/workers.
    {
        const body = "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_spawn\",\"arguments\":{\"name\":\"alice\",\"prompt\":\"start\",\"model\":\"mock\"}}}";
        const req = try std.fmt.allocPrint(a, "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer board-secret\r\nContent-Length: {d}\r\n\r\n{s}", .{ p, body.len, body });
        defer a.free(req);
        const resp = try sendRawHttp(a, p, req);
        defer a.free(resp);
        try std.testing.expect(std.mem.startsWith(u8, resp, "HTTP/1.1 200 "));
        try std.testing.expect(std.mem.indexOf(u8, resp, "alice") != null);

        // Verify `SUSHI_MCP_URL` equals `http://127.0.0.1:<port>`.
        const expected_url = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}", .{p});
        defer a.free(expected_url);
        const env_path = try std.fs.path.join(a, &.{ root_real, "env_alice.json" });
        defer a.free(env_path);
        var env_body: ?[]u8 = null;
        defer if (env_body) |eb| a.free(eb);
        for (0..100) |_| {
            env_body = std.Io.Dir.cwd().readFileAlloc(io, env_path, a, .limited(4096)) catch null;
            if (env_body != null) break;
            std.Io.sleep(io, .fromMilliseconds(20), .awake) catch {};
        }
        try std.testing.expect(env_body != null);
        try std.testing.expect(std.mem.indexOf(u8, env_body.?, expected_url) != null);

        const req_w = try std.fmt.allocPrint(a, "GET /board/workers HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer board-secret\r\n\r\n", .{p});
        defer a.free(req_w);
        const resp_w = try sendRawHttp(a, p, req_w);
        defer a.free(resp_w);
        try std.testing.expect(std.mem.startsWith(u8, resp_w, "HTTP/1.1 200 "));
        try std.testing.expect(std.mem.indexOf(u8, resp_w, "\"name\":\"alice\"") != null);
    }

    // 4. `POST /board/post` mentioning `@alice` auto-steers running `alice` (`steered: 1`) AND wakes a concurrent `GET /board/wait`!
    {
        const Poster = struct {
            alloc: std.mem.Allocator,
            io: std.Io,
            port: u16,
            fn run(self: @This()) void {
                std.Io.sleep(self.io, .fromMilliseconds(30), .awake) catch {};
                const post_body = "{\"agent\":\"coordinator\",\"text\":\"@alice pivot now\"}";
                const req = std.fmt.allocPrint(self.alloc, "POST /board/post HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer board-secret\r\nContent-Length: {d}\r\n\r\n{s}", .{ self.port, post_body.len, post_body }) catch return;
                defer self.alloc.free(req);
                if (sendRawHttp(self.alloc, self.port, req)) |resp| {
                    defer self.alloc.free(resp);
                } else |_| {}
            }
        };
        const t0 = std.Io.Timestamp.now(io, .awake).toMilliseconds();
        const pt = try std.Thread.spawn(.{}, Poster.run, .{Poster{ .alloc = a, .io = io, .port = p }});
        defer pt.join();

        const req_wait = try std.fmt.allocPrint(a, "GET /board/wait?since=0&mention=alice&timeout_ms=5000 HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer board-secret\r\n\r\n", .{p});
        defer a.free(req_wait);
        const resp_wait = try sendRawHttp(a, p, req_wait);
        defer a.free(resp_wait);
        const elapsed = std.Io.Timestamp.now(io, .awake).toMilliseconds() - t0;
        try std.testing.expect(elapsed < 2_000);
        try std.testing.expect(std.mem.startsWith(u8, resp_wait, "HTTP/1.1 200 "));
        try std.testing.expect(std.mem.indexOf(u8, resp_wait, "\"timed_out\":false") != null);
        try std.testing.expect(std.mem.indexOf(u8, resp_wait, "@alice pivot now") != null);

        // Confirm `alice` received the steer and finished her turn with the board text.
        const st_body = "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_status\",\"arguments\":{\"worker_id\":\"alice\",\"wait_ms\":3000}}}";
        const req_st = try std.fmt.allocPrint(a, "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer board-secret\r\nContent-Length: {d}\r\n\r\n{s}", .{ p, st_body.len, st_body });
        defer a.free(req_st);
        const resp_st = try sendRawHttp(a, p, req_st);
        defer a.free(resp_st);
        try std.testing.expect(std.mem.indexOf(u8, resp_st, "steered:[Board #1 from @coordinator]") != null);
        try std.testing.expect(std.mem.indexOf(u8, resp_st, "@alice pivot now") != null);

        // GET /board/messages returns seq 1.
        const req_m = try std.fmt.allocPrint(a, "GET /board/messages?since=0&limit=10 HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer board-secret\r\n\r\n", .{p});
        defer a.free(req_m);
        const resp_m = try sendRawHttp(a, p, req_m);
        defer a.free(resp_m);
        try std.testing.expect(std.mem.startsWith(u8, resp_m, "HTTP/1.1 200 "));
        try std.testing.expect(std.mem.indexOf(u8, resp_m, "\"head\":1") != null);
    }
}

test "mcp_http_server: blocked GET /board/wait exits promptly (<1s) on stopAndDeinit" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    const srv = try HttpMcpServer.start(a, io, .{
        .listen_port = 0,
        .sushi_url = "http://127.0.0.1:1",
    });
    const p = srv.port();

    const WaitClient = struct {
        alloc: std.mem.Allocator,
        port: u16,
        done: std.atomic.Value(bool) = .init(false),
        got_cancelled: std.atomic.Value(bool) = .init(false),
        fn run(self: *@This()) void {
            const req = std.fmt.allocPrint(self.alloc, "GET /board/wait?since=0&mention=coordinator&timeout_ms=60000 HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\n\r\n", .{self.port}) catch return;
            defer self.alloc.free(req);
            if (sendRawHttp(self.alloc, self.port, req)) |resp| {
                defer self.alloc.free(resp);
                if (std.mem.indexOf(u8, resp, "\"cancelled\":true") != null) {
                    self.got_cancelled.store(true, .release);
                }
            } else |_| {}
            self.done.store(true, .release);
        }
    };
    var client = WaitClient{ .alloc = a, .port = p };
    const wt = try std.Thread.spawn(.{}, WaitClient.run, .{&client});
    std.Io.sleep(io, .fromMilliseconds(40), .awake) catch {};

    const t0 = std.Io.Timestamp.now(io, .awake).toNanoseconds();
    srv.stopAndDeinit();
    const dt_ms = @divTrunc(std.Io.Timestamp.now(io, .awake).toNanoseconds() - t0, std.time.ns_per_ms);
    wt.join();

    try std.testing.expect(dt_ms < 1000);
    try std.testing.expect(client.done.load(.acquire));
    try std.testing.expect(client.got_cancelled.load(.acquire));
}

test "mcp_http_server: disconnected GET /board/wait client releases server slot promptly (<2.5s)" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    const srv = try HttpMcpServer.start(a, io, .{
        .listen_port = 0,
        .sushi_url = "http://127.0.0.1:1",
    });
    defer srv.stopAndDeinit();
    const p = srv.port();

    // Connect and send a 60s wait request, then immediately close the client socket.
    const s_raw = std.c.socket(posix.AF.INET, posix.SOCK.STREAM, 0);
    try std.testing.expect(s_raw >= 0);
    const s: posix.socket_t = @intCast(s_raw);
    var addr: posix.sockaddr.in = .{
        .family = posix.AF.INET,
        .port = std.mem.nativeToBig(u16, p),
        .addr = @bitCast([4]u8{ 127, 0, 0, 1 }),
    };
    try std.testing.expectEqual(@as(c_int, 0), std.c.connect(s, @ptrCast(&addr), @sizeOf(posix.sockaddr.in)));
    const req = try std.fmt.allocPrint(a, "GET /board/wait?since=0&mention=nobody&timeout_ms=60000 HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\n\r\n", .{p});
    defer a.free(req);
    writeAllSock(s, req);

    // Wait briefly until the handler enters waitJsonWithPeer, then close the peer socket.
    for (0..40) |_| {
        srv.conn_mu.lockUncancelable(io);
        const active = srv.active_conns;
        srv.conn_mu.unlock(io);
        if (active > 0) break;
        std.Io.sleep(io, .fromMilliseconds(10), .awake) catch {};
    }
    _ = std.c.close(s);

    // Server connection slot must drain well before the 60s timeout (<= 1s peer-EOF poll cadence).
    const t0 = std.Io.Timestamp.now(io, .awake).toMilliseconds();
    var drained = false;
    while (std.Io.Timestamp.now(io, .awake).toMilliseconds() - t0 < 2_500) {
        srv.conn_mu.lockUncancelable(io);
        const active = srv.active_conns;
        srv.conn_mu.unlock(io);
        if (active == 0) {
            drained = true;
            break;
        }
        std.Io.sleep(io, .fromMilliseconds(25), .awake) catch {};
    }
    try std.testing.expect(drained);
}

test "mcp_http_server: stopAndDeinit unblocks in-flight POST /mcp board_wait in <500ms" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    const srv = try HttpMcpServer.start(a, io, .{
        .listen_port = 0,
        .sushi_url = "http://127.0.0.1:1",
    });
    const p = srv.port();

    const McpWaitClient = struct {
        alloc: std.mem.Allocator,
        port: u16,
        done: std.atomic.Value(bool) = .init(false),
        got_cancelled: std.atomic.Value(bool) = .init(false),
        fn run(self: *@This()) void {
            const body = "{\"jsonrpc\":\"2.0\",\"id\":77,\"method\":\"tools/call\",\"params\":{\"name\":\"board_wait\",\"arguments\":{\"since\":0,\"mention\":\"nobody\",\"timeout_ms\":30000}}}";
            const req = std.fmt.allocPrint(
                self.alloc,
                "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nContent-Type: application/json\r\nContent-Length: {d}\r\n\r\n{s}",
                .{ self.port, body.len, body },
            ) catch return;
            defer self.alloc.free(req);
            if (sendRawHttp(self.alloc, self.port, req)) |resp| {
                defer self.alloc.free(resp);
                if (std.mem.indexOf(u8, resp, "\\\"cancelled\\\":true") != null) {
                    self.got_cancelled.store(true, .release);
                }
            } else |_| {}
            self.done.store(true, .release);
        }
    };

    var client = McpWaitClient{ .alloc = a, .port = p };
    const wt = try std.Thread.spawn(.{}, McpWaitClient.run, .{&client});

    // Wait deterministically until the POST /mcp call is registered in `ctx.active_calls`.
    var registered = false;
    for (0..100) |_| {
        srv.ctx.calls_mu.lockUncancelable(io);
        const n = srv.ctx.active_calls.items.len;
        srv.ctx.calls_mu.unlock(io);
        if (n >= 2) {
            registered = true;
            break;
        }
        std.Io.sleep(io, .fromMilliseconds(10), .awake) catch {};
    }
    try std.testing.expect(registered);
    // Allow handler to enter condvar wait inside `board.waitJson`.
    std.Io.sleep(io, .fromMilliseconds(15), .awake) catch {};

    const t0 = std.Io.Timestamp.now(io, .awake).toNanoseconds();
    srv.stopAndDeinit();
    const dt_ms = @divTrunc(std.Io.Timestamp.now(io, .awake).toNanoseconds() - t0, std.time.ns_per_ms);
    wt.join();

    try std.testing.expect(dt_ms < 500);
    try std.testing.expect(client.done.load(.acquire));
    try std.testing.expect(client.got_cancelled.load(.acquire));
}

test "mcp_http_server: POST /board/post delivery/notify control and worker bin CLI helpers (board-post, board-read, board-wait)" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_real = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_real);

    // Mock agent that settles immediately to idle on prompt and records its PATH/ephemeral bin dir.
    const script_path = try std.fs.path.join(a, &.{ root_real, "cli_board_agent.py" });
    defer a.free(script_path);
    {
        var f = try std.Io.Dir.createFileAbsolute(io, script_path, .{ .truncate = true });
        defer f.close(io);
        var wbuf: [1024]u8 = undefined;
        var w = f.writer(io, &wbuf);
        try w.interface.writeAll(
            \\#!/usr/bin/env python3
            \\import json, os, subprocess, sys
            \\def emit(o):
            \\    sys.stdout.write(json.dumps(o) + "\n")
            \\    sys.stdout.flush()
            \\for raw in sys.stdin:
            \\    raw = raw.strip()
            \\    if not raw: continue
            \\    c = json.loads(raw)
            \\    t = c.get("type")
            \\    if t == "prompt":
            \\        emit({"id": c.get("id"), "type": "response", "command": "prompt", "success": True, "data": {"disposition": "started"}})
            \\        emit({"type": "agent_start"})
            \\        emit({"type": "turn_start"})
            \\        if c["message"] == "run-cli":
            \\            # Exercise board-post via stdin with tricky markdown/quotes/backticks + --no-notify, then board-read & board-wait!
            \\            md = "### Report for @alice\nUse `zig build test-host` and \"double\" + 'single' quotes.\n"
            \\            env = dict(os.environ)
            \\            env["SUSHI_MCP_URL"] = env["SUSHI_MCP_URL"].rstrip("/") + "/mcp"
            \\            p1 = subprocess.run(["board-post", "--no-notify"], input=md, text=True, capture_output=True, env=env, check=True)
            \\            p2 = subprocess.run(["board-post", "--delivery", "none", "@alice", "arg-msg"], text=True, capture_output=True, env=env, check=True)
            \\            p3 = subprocess.run(["board-read", "--since", "0", "--limit", "10"], text=True, capture_output=True, env=env, check=True)
            \\            p4 = subprocess.run(["board-wait", "--since", "0", "--timeout-ms", "200"], text=True, capture_output=True, env=env, check=True)
            \\            out_txt = json.dumps({"p1": json.loads(p1.stdout), "p2": json.loads(p2.stdout), "p3": json.loads(p3.stdout), "p4": json.loads(p4.stdout)})
            \\            emit({"type": "message_end", "message": {"role": "assistant", "content": [{"type": "text", "text": out_txt}]}})
            \\        else:
            \\            emit({"type": "message_end", "message": {"role": "assistant", "content": [{"type": "text", "text": "got:" + c["message"]}]}})
            \\        emit({"type": "turn_end"})
            \\        emit({"type": "agent_end", "willRetry": False})
            \\    elif t == "abort":
            \\        emit({"id": c.get("id"), "type": "response", "command": "abort", "success": True})
            \\
        );
        try w.interface.flush();
    }
    const script_z = try a.dupeSentinel(u8, script_path, 0);
    defer a.free(script_z);
    try std.testing.expectEqual(@as(c_int, 0), std.c.chmod(script_z.ptr, 0o700));

    const srv = try HttpMcpServer.start(a, io, .{
        .listen_port = 0,
        .sushi_url = "http://127.0.0.1:1",
        .mcp_root = root_real,
        .default_agent = script_path,
    });
    defer srv.stopAndDeinit();
    const p = srv.port();

    // 1. Spawn `alice` (settles idle) and `bob` (runs `board-post`, `board-read`, `board-wait` from PATH).
    {
        const spawn_a = "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_spawn\",\"arguments\":{\"name\":\"alice\",\"prompt\":\"boot\",\"model\":\"mock\"}}}";
        const req_a = try std.fmt.allocPrint(a, "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nContent-Length: {d}\r\n\r\n{s}", .{ p, spawn_a.len, spawn_a });
        defer a.free(req_a);
        const resp_a = try sendRawHttp(a, p, req_a);
        defer a.free(resp_a);

        const wait_a = "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_status\",\"arguments\":{\"worker_id\":\"alice\",\"wait_ms\":3000}}}";
        const req_wa = try std.fmt.allocPrint(a, "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nContent-Length: {d}\r\n\r\n{s}", .{ p, wait_a.len, wait_a });
        defer a.free(req_wa);
        const resp_wa = try sendRawHttp(a, p, req_wa);
        defer a.free(resp_wa);
        try std.testing.expect(std.mem.indexOf(u8, resp_wa, "got:boot") != null);
    }

    // 2. HTTP POST /board/post with `notify: false` & `delivery: "none"` records on board without waking idle `alice`.
    {
        const silent1 = "{\"agent\":\"coordinator\",\"text\":\"@alice silent-1\",\"notify\":false}";
        const req1 = try std.fmt.allocPrint(a, "POST /board/post HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nContent-Length: {d}\r\n\r\n{s}", .{ p, silent1.len, silent1 });
        defer a.free(req1);
        const resp1 = try sendRawHttp(a, p, req1);
        defer a.free(resp1);
        try std.testing.expect(std.mem.startsWith(u8, resp1, "HTTP/1.1 200 "));
        try std.testing.expect(std.mem.indexOf(u8, resp1, "\"woken\":0") != null);
        try std.testing.expect(std.mem.indexOf(u8, resp1, "\"steered\":0") != null);

        const bad_del = "{\"agent\":\"coordinator\",\"text\":\"hi\",\"delivery\":\"invalid\"}";
        const req_bd = try std.fmt.allocPrint(a, "POST /board/post HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nContent-Length: {d}\r\n\r\n{s}", .{ p, bad_del.len, bad_del });
        defer a.free(req_bd);
        const resp_bd = try sendRawHttp(a, p, req_bd);
        defer a.free(resp_bd);
        try std.testing.expect(std.mem.startsWith(u8, resp_bd, "HTTP/1.1 400 "));

        const bad_notif = "{\"agent\":\"coordinator\",\"text\":\"hi\",\"notify\":\"nope\"}";
        const req_bn = try std.fmt.allocPrint(a, "POST /board/post HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nContent-Length: {d}\r\n\r\n{s}", .{ p, bad_notif.len, bad_notif });
        defer a.free(req_bn);
        const resp_bn = try sendRawHttp(a, p, req_bn);
        defer a.free(resp_bn);
        try std.testing.expect(std.mem.startsWith(u8, resp_bn, "HTTP/1.1 400 "));
    }

    // 3. Spawn `bob` to run native `board-post`, `board-read`, `board-wait` from its `<ephemeral_dir>/bin` on PATH!
    {
        const spawn_b = "{\"jsonrpc\":\"2.0\",\"id\":3,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_spawn\",\"arguments\":{\"name\":\"bob\",\"prompt\":\"run-cli\",\"model\":\"mock\"}}}";
        const req_b = try std.fmt.allocPrint(a, "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nContent-Length: {d}\r\n\r\n{s}", .{ p, spawn_b.len, spawn_b });
        defer a.free(req_b);
        const resp_b = try sendRawHttp(a, p, req_b);
        defer a.free(resp_b);

        const wait_b = "{\"jsonrpc\":\"2.0\",\"id\":4,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_status\",\"arguments\":{\"worker_id\":\"bob\",\"wait_ms\":5000}}}";
        const req_wb = try std.fmt.allocPrint(a, "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nContent-Length: {d}\r\n\r\n{s}", .{ p, wait_b.len, wait_b });
        defer a.free(req_wb);
        const resp_wb = try sendRawHttp(a, p, req_wb);
        defer a.free(resp_wb);
        const body_sep = std.mem.indexOf(u8, resp_wb, "\r\n\r\n") orelse return error.TestUnexpectedResult;
        var rpc_p = try std.json.parseFromSlice(std.json.Value, a, resp_wb[body_sep + 4 ..], .{});
        defer rpc_p.deinit();
        const status_str = rpc_p.value.object.get("result").?.object.get("content").?.array.items[0].object.get("text").?.string;
        var st_p = try std.json.parseFromSlice(std.json.Value, a, status_str, .{});
        defer st_p.deinit();
        const assistant_txt = st_p.value.object.get("latest_assistant_text").?.string;
        var cli_p = try std.json.parseFromSlice(std.json.Value, a, assistant_txt, .{});
        defer cli_p.deinit();
        const p1 = cli_p.value.object.get("p1").?.object;
        const p2 = cli_p.value.object.get("p2").?.object;
        const p3 = cli_p.value.object.get("p3").?.object;
        const p4 = cli_p.value.object.get("p4").?.object;
        try std.testing.expectEqual(@as(i64, 2), p1.get("seq").?.integer);
        try std.testing.expectEqual(@as(i64, 0), p1.get("woken").?.integer);
        try std.testing.expectEqual(@as(i64, 3), p2.get("seq").?.integer);
        try std.testing.expectEqual(@as(i64, 0), p2.get("woken").?.integer);
        try std.testing.expectEqual(@as(i64, 3), p3.get("head").?.integer);
        const p3_msgs = p3.get("messages").?.array.items;
        try std.testing.expectEqual(@as(usize, 3), p3_msgs.len);
        try std.testing.expectEqualStrings(
            "### Report for @alice\nUse `zig build test-host` and \"double\" + 'single' quotes.",
            p3_msgs[1].object.get("text").?.string,
        );
        try std.testing.expectEqualStrings("@alice arg-msg", p3_msgs[2].object.get("text").?.string);
        try std.testing.expectEqual(@as(i64, 3), p4.get("head").?.integer);
        try std.testing.expect(!p4.get("timed_out").?.bool);
        try std.testing.expectEqual(@as(usize, 3), p4.get("messages").?.array.items.len);

        // Confirm `alice` was NEVER woken by any of the 3 silent posts (`turns == 1`).
        const st_a = "{\"jsonrpc\":\"2.0\",\"id\":5,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_status\",\"arguments\":{\"worker_id\":\"alice\",\"wait_ms\":0}}}";
        const req_sa = try std.fmt.allocPrint(a, "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nContent-Length: {d}\r\n\r\n{s}", .{ p, st_a.len, st_a });
        defer a.free(req_sa);
        const resp_sa = try sendRawHttp(a, p, req_sa);
        defer a.free(resp_sa);
        try std.testing.expect(std.mem.indexOf(u8, resp_sa, "\\\"turns\\\":1") != null);
    }
}

test "mcp_http_server: worker bin CLI helpers authenticate via forwarded SUSHI_API_KEY and receive board CLI prompt hint" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_real = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_real);

    const script_path = try std.fs.path.join(a, &.{ root_real, "auth_cli_agent.py" });
    defer a.free(script_path);
    {
        var f = try std.Io.Dir.createFileAbsolute(io, script_path, .{ .truncate = true });
        defer f.close(io);
        var wbuf: [1024]u8 = undefined;
        var w = f.writer(io, &wbuf);
        try w.interface.writeAll(
            \\#!/usr/bin/env python3
            \\import json, os, subprocess, sys
            \\argv_joined = " ".join(sys.argv)
            \\def emit(o):
            \\    sys.stdout.write(json.dumps(o) + "\n")
            \\    sys.stdout.flush()
            \\for raw in sys.stdin:
            \\    raw = raw.strip()
            \\    if not raw: continue
            \\    c = json.loads(raw)
            \\    if c.get("type") == "prompt":
            \\        emit({"id": c.get("id"), "type": "response", "command": "prompt", "success": True, "data": {"disposition": "started"}})
            \\        emit({"type": "agent_start"})
            \\        emit({"type": "turn_start"})
            \\        # Inherited env must carry forwarded SUSHI_API_KEY so board-{post,read,wait} authenticate automatically.
            \\        p_post = subprocess.run(["board-post", "--no-notify", "auth-ok"], text=True, capture_output=True, check=True)
            \\        p_read = subprocess.run(["board-read", "--since", "0", "--limit", "10"], text=True, capture_output=True, check=True)
            \\        p_wait = subprocess.run(["board-wait", "--since", "0", "--timeout-ms", "200"], text=True, capture_output=True, check=True)
            \\        # Without SUSHI_API_KEY, the same CLI must be rejected with HTTP 401.
            \\        unauth_env = dict(os.environ)
            \\        unauth_env.pop("SUSHI_API_KEY", None)
            \\        p_unauth = subprocess.run(["board-read", "--since", "0"], text=True, capture_output=True, env=unauth_env)
            \\        out_obj = {
            \\            "post": json.loads(p_post.stdout),
            \\            "read": json.loads(p_read.stdout),
            \\            "wait": json.loads(p_wait.stdout),
            \\            "unauth_rc": p_unauth.returncode,
            \\            "unauth_err": p_unauth.stderr,
            \\            "has_hint": ("--append-system-prompt" in sys.argv and "board-post" in argv_joined),
            \\        }
            \\        emit({"type": "message_end", "message": {"role": "assistant", "content": [{"type": "text", "text": json.dumps(out_obj)}]}})
            \\        emit({"type": "turn_end"})
            \\        emit({"type": "agent_end", "willRetry": False})
            \\    elif c.get("type") == "abort":
            \\        emit({"id": c.get("id"), "type": "response", "command": "abort", "success": True})
            \\
        );
        try w.interface.flush();
    }
    const script_z = try a.dupeSentinel(u8, script_path, 0);
    defer a.free(script_z);
    try std.testing.expectEqual(@as(c_int, 0), std.c.chmod(script_z.ptr, 0o700));

    const srv = try HttpMcpServer.start(a, io, .{
        .listen_port = 0,
        .sushi_url = "http://127.0.0.1:1",
        .api_key = "secret",
        .mcp_root = root_real,
        .default_agent = script_path,
    });
    defer srv.stopAndDeinit();
    const p = srv.port();

    const spawn_body = "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_spawn\",\"arguments\":{\"name\":\"authed\",\"prompt\":\"go\",\"model\":\"mock\"}}}";
    const req_sp = try std.fmt.allocPrint(a, "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer secret\r\nContent-Length: {d}\r\n\r\n{s}", .{ p, spawn_body.len, spawn_body });
    defer a.free(req_sp);
    const resp_sp = try sendRawHttp(a, p, req_sp);
    defer a.free(resp_sp);
    try std.testing.expect(std.mem.startsWith(u8, resp_sp, "HTTP/1.1 200 "));

    const wait_body = "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_status\",\"arguments\":{\"worker_id\":\"authed\",\"wait_ms\":5000}}}";
    const req_w = try std.fmt.allocPrint(a, "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer secret\r\nContent-Length: {d}\r\n\r\n{s}", .{ p, wait_body.len, wait_body });
    defer a.free(req_w);
    const resp_w = try sendRawHttp(a, p, req_w);
    defer a.free(resp_w);
    try std.testing.expect(std.mem.startsWith(u8, resp_w, "HTTP/1.1 200 "));

    const body_sep = std.mem.indexOf(u8, resp_w, "\r\n\r\n") orelse return error.TestUnexpectedResult;
    var rpc_p = try std.json.parseFromSlice(std.json.Value, a, resp_w[body_sep + 4 ..], .{});
    defer rpc_p.deinit();
    const status_str = rpc_p.value.object.get("result").?.object.get("content").?.array.items[0].object.get("text").?.string;
    var st_p = try std.json.parseFromSlice(std.json.Value, a, status_str, .{});
    defer st_p.deinit();
    const assistant_txt = st_p.value.object.get("latest_assistant_text").?.string;
    var out_p = try std.json.parseFromSlice(std.json.Value, a, assistant_txt, .{});
    defer out_p.deinit();
    const obj = out_p.value.object;
    try std.testing.expectEqual(@as(i64, 1), obj.get("post").?.object.get("seq").?.integer);
    try std.testing.expectEqual(@as(i64, 1), obj.get("read").?.object.get("head").?.integer);
    try std.testing.expectEqualStrings("auth-ok", obj.get("read").?.object.get("messages").?.array.items[0].object.get("text").?.string);
    try std.testing.expectEqual(@as(i64, 1), obj.get("wait").?.object.get("head").?.integer);
    try std.testing.expect(!obj.get("wait").?.object.get("timed_out").?.bool);
    try std.testing.expect(obj.get("unauth_rc").?.integer != 0);
    try std.testing.expect(std.mem.indexOf(u8, obj.get("unauth_err").?.string, "401") != null);
    try std.testing.expect(obj.get("has_hint").?.bool);

    // POST /board/clear enforces auth, rejects GET with 405, clears messages, and resets head to 0.
    {
        const req_401 = try std.fmt.allocPrint(a, "POST /board/clear HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nContent-Length: 0\r\n\r\n", .{p});
        defer a.free(req_401);
        const r_401 = try sendRawHttp(a, p, req_401);
        defer a.free(r_401);
        try std.testing.expect(std.mem.startsWith(u8, r_401, "HTTP/1.1 401 "));

        const req_405 = try std.fmt.allocPrint(a, "GET /board/clear HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer secret\r\n\r\n", .{p});
        defer a.free(req_405);
        const r_405 = try sendRawHttp(a, p, req_405);
        defer a.free(r_405);
        try std.testing.expect(std.mem.startsWith(u8, r_405, "HTTP/1.1 405 "));

        const req_clr = try std.fmt.allocPrint(a, "POST /board/clear HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer secret\r\nContent-Length: 0\r\n\r\n", .{p});
        defer a.free(req_clr);
        const r_clr = try sendRawHttp(a, p, req_clr);
        defer a.free(r_clr);
        try std.testing.expect(std.mem.startsWith(u8, r_clr, "HTTP/1.1 200 "));
        try std.testing.expect(std.mem.indexOf(u8, r_clr, "\"cleared\":true") != null);
        try std.testing.expect(std.mem.indexOf(u8, r_clr, "\"head\":0") != null);
        try std.testing.expect(std.mem.indexOf(u8, r_clr, "\"dropped\":1") != null);

        const req_msgs = try std.fmt.allocPrint(a, "GET /board/messages?since=0 HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer secret\r\n\r\n", .{p});
        defer a.free(req_msgs);
        const r_msgs = try sendRawHttp(a, p, req_msgs);
        defer a.free(r_msgs);
        try std.testing.expect(std.mem.startsWith(u8, r_msgs, "HTTP/1.1 200 "));
        try std.testing.expect(std.mem.indexOf(u8, r_msgs, "\"head\":0") != null);
        try std.testing.expect(std.mem.indexOf(u8, r_msgs, "\"messages\":[]") != null);
    }
}

test "mcp_http_server: GET /board/workers/<id>/log auth, 400/404/405 validation, name lookup, live snapshot, and log_path" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_real = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_real);

    var log_tmp = std.testing.tmpDir(.{});
    defer log_tmp.cleanup();
    const log_dir = try log_tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(log_dir);

    var env_guard = try worker_log.EnvLogDirGuard.set(a, log_dir);
    defer env_guard.restore();

    const script_path = try std.fs.path.join(a, &.{ root_real, "http_log_agent.py" });
    defer a.free(script_path);
    {
        var f = try std.Io.Dir.createFileAbsolute(io, script_path, .{ .truncate = true });
        defer f.close(io);
        var wbuf: [1024]u8 = undefined;
        var w = f.writer(io, &wbuf);
        try w.interface.writeAll(
            \\#!/usr/bin/env python3
            \\import json, sys
            \\def emit(o):
            \\    sys.stdout.write(json.dumps(o) + "\n")
            \\    sys.stdout.flush()
            \\for raw in sys.stdin:
            \\    raw = raw.strip()
            \\    if not raw: continue
            \\    c = json.loads(raw)
            \\    if c.get("type") == "prompt":
            \\        emit({"id": c.get("id"), "type": "response", "command": "prompt", "success": True, "data": {"disposition": "started"}})
            \\        emit({"type": "agent_start"})
            \\        emit({"type": "turn_start"})
            \\        emit({"type": "message_update", "assistantMessageEvent": {"type": "thinking_delta", "delta": "checking http logs"}})
            \\        emit({"type": "message_update", "assistantMessageEvent": {"type": "thinking_end", "content": "checking http logs"}})
            \\        emit({"type": "tool_execution_start", "toolName": "read_file", "args": {"path": "src/main.zig"}})
            \\        emit({"type": "tool_execution_end", "toolName": "read_file", "isError": False, "result": "1: const std = @import(\"std\");"})
            \\        emit({"type": "message_end", "message": {"role": "assistant", "content": [{"type": "text", "text": "http-log-ready"}]}})
            \\        emit({"type": "turn_end"})
            \\        emit({"type": "agent_end", "willRetry": False})
            \\    elif c.get("type") == "abort":
            \\        emit({"id": c.get("id"), "type": "response", "command": "abort", "success": True})
            \\
        );
        try w.interface.flush();
    }
    const script_z = try a.dupeSentinel(u8, script_path, 0);
    defer a.free(script_z);
    try std.testing.expectEqual(@as(c_int, 0), std.c.chmod(script_z.ptr, 0o700));

    const srv = try HttpMcpServer.start(a, io, .{
        .listen_port = 0,
        .sushi_url = "http://127.0.0.1:1",
        .api_key = "log-secret",
        .mcp_root = root_real,
        .default_agent = script_path,
    });
    defer srv.stopAndDeinit();
    const p = srv.port();

    // 1. Security gates + 405 + 404 + 400 invalid category.
    {
        const r401 = try std.fmt.allocPrint(a, "GET /board/workers/w1/log HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\n\r\n", .{p});
        defer a.free(r401);
        const resp401 = try sendRawHttp(a, p, r401);
        defer a.free(resp401);
        try std.testing.expect(std.mem.startsWith(u8, resp401, "HTTP/1.1 401 "));

        const r403 = try std.fmt.allocPrint(a, "GET /board/workers/w1/log HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nOrigin: https://evil.example\r\nAuthorization: Bearer log-secret\r\n\r\n", .{p});
        defer a.free(r403);
        const resp403 = try sendRawHttp(a, p, r403);
        defer a.free(resp403);
        try std.testing.expect(std.mem.startsWith(u8, resp403, "HTTP/1.1 403 "));

        const r405 = try std.fmt.allocPrint(a, "POST /board/workers/w1/log HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer log-secret\r\nContent-Length: 0\r\n\r\n", .{p});
        defer a.free(r405);
        const resp405 = try sendRawHttp(a, p, r405);
        defer a.free(resp405);
        try std.testing.expect(std.mem.startsWith(u8, resp405, "HTTP/1.1 405 "));

        const r400 = try std.fmt.allocPrint(a, "GET /board/workers/w1/log?category=bogus HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer log-secret\r\n\r\n", .{p});
        defer a.free(r400);
        const resp400 = try sendRawHttp(a, p, r400);
        defer a.free(resp400);
        try std.testing.expect(std.mem.startsWith(u8, resp400, "HTTP/1.1 400 "));

        const r404 = try std.fmt.allocPrint(a, "GET /board/workers/no-such-worker/log HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer log-secret\r\n\r\n", .{p});
        defer a.free(r404);
        const resp404 = try sendRawHttp(a, p, r404);
        defer a.free(resp404);
        try std.testing.expect(std.mem.startsWith(u8, resp404, "HTTP/1.1 404 "));
    }

    // 2. Spawn `logbot`, wait for idle, verify `/board/workers` has `log_path` and `/board/workers/logbot/log` returns categorized JSON!
    {
        const sp_body = "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_spawn\",\"arguments\":{\"name\":\"logbot\",\"prompt\":\"inspect\",\"model\":\"mock\"}}}";
        const req_sp = try std.fmt.allocPrint(a, "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer log-secret\r\nContent-Length: {d}\r\n\r\n{s}", .{ p, sp_body.len, sp_body });
        defer a.free(req_sp);
        const resp_sp = try sendRawHttp(a, p, req_sp);
        defer a.free(resp_sp);
        try std.testing.expect(std.mem.startsWith(u8, resp_sp, "HTTP/1.1 200 "));

        const st_body = "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_status\",\"arguments\":{\"worker_id\":\"logbot\",\"wait_ms\":3000}}}";
        const req_st = try std.fmt.allocPrint(a, "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer log-secret\r\nContent-Length: {d}\r\n\r\n{s}", .{ p, st_body.len, st_body });
        defer a.free(req_st);
        const resp_st = try sendRawHttp(a, p, req_st);
        defer a.free(resp_st);
        try std.testing.expect(std.mem.indexOf(u8, resp_st, "http-log-ready") != null);

        // `/board/workers` exposes `log_path`.
        const req_ws = try std.fmt.allocPrint(a, "GET /board/workers HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer log-secret\r\n\r\n", .{p});
        defer a.free(req_ws);
        const resp_ws = try sendRawHttp(a, p, req_ws);
        defer a.free(resp_ws);
        try std.testing.expect(std.mem.startsWith(u8, resp_ws, "HTTP/1.1 200 "));
        try std.testing.expect(std.mem.indexOf(u8, resp_ws, "\"log_path\":") != null);

        // Lookup by worker NAME with category filter `tool`.
        const req_tool = try std.fmt.allocPrint(a, "GET /board/workers/logbot/log?category=tool&since=0&limit=50 HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer log-secret\r\n\r\n", .{p});
        defer a.free(req_tool);
        const resp_tool = try sendRawHttp(a, p, req_tool);
        defer a.free(resp_tool);
        try std.testing.expect(std.mem.startsWith(u8, resp_tool, "HTTP/1.1 200 "));
        const sep = std.mem.indexOf(u8, resp_tool, "\r\n\r\n") orelse return error.TestUnexpectedResult;
        var parsed = try std.json.parseFromSlice(std.json.Value, a, resp_tool[sep + 4 ..], .{});
        defer parsed.deinit();
        const obj = parsed.value.object;
        try std.testing.expectEqualStrings("w1", obj.get("worker_id").?.string);
        try std.testing.expectEqualStrings("logbot", obj.get("name").?.string);
        try std.testing.expectEqualStrings("idle", obj.get("state").?.string);
        try std.testing.expect(obj.get("log_path") != null);
        try std.testing.expect(obj.get("live") != null);
        const entries = obj.get("entries").?.array.items;
        try std.testing.expectEqual(@as(usize, 2), entries.len);
        try std.testing.expectEqualStrings("tool_start", entries[0].object.get("kind").?.string);
        try std.testing.expectEqualStrings("src/main.zig", entries[0].object.get("summary").?.string);
        try std.testing.expectEqualStrings("tool_end", entries[1].object.get("kind").?.string);
    }
}
