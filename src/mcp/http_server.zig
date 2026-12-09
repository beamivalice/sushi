//! Optional auto-OFF loopback HTTP MCP listener (`--mcp-port <port>` / `server.mcp_port`).
//!
//! Security & resource guarantees:
//! - Default is OFF (`mcp_port == 0` -> zero sockets, zero threads, 0.0% CPU).
//! - When enabled (default suggested port `12346`), binds strictly `127.0.0.1:<port>` on `POST /mcp`.
//! - Enforces `Authorization: Bearer <auth_key>` when `sushi serve` has `--admin-key` or `--api-key` configured.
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
const worker_pool = @import("worker_pool.zig");

/// Default suggested port when the user enables the HTTP MCP server (distinct from `sushi serve`'s 12345).
pub const DEFAULT_ENABLED_PORT: u16 = 12346;

pub const MAX_HEADER_BYTES: usize = 16 * 1024;
pub const MAX_BODY_BYTES: usize = 4 * 1024 * 1024;
pub const MAX_BOARD_POST_BYTES: usize = 64 * 1024;
pub const WEBUI_MAX_WAIT_MS: u64 = mcp_board.DEFAULT_WAIT_MS;
pub const MAX_CONCURRENT_HTTP_CALLS: usize = 64;

pub const ResolvedKeys = struct {
    auth_key: ?[]const u8,
    upstream_api_key: ?[]const u8,
};

/// Resolves inbound MCP control-plane auth and upstream inference API keys from
/// `sushi serve`'s `--api-key` and `--admin-key` flags:
/// - Inbound `/mcp` and `/board/*` require `admin_key` when set, else `api_key`, else open
///   (matching `http_conn.requestAuthorized` for `.admin = true` routes).
/// - Upstream `/v1/*` requests and spawned worker `SUSHI_API_KEY` receive only `api_key`,
///   so `--admin-key` is never leaked into worker `bash` child environments.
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
    /// Optional workspace root (`--mcp-root`). When null, filesystem (`chat.files`) and `agent_*` tools stay disabled.
    mcp_root: ?[]const u8 = null,
};

pub const HttpMcpServer = struct {
    allocator: std.mem.Allocator,
    io: std.Io,
    listen_fd: posix.socket_t,
    bound_port: u16,
    wake_pipe: [2]posix.fd_t,
    auth_key_owned: ?[]u8,
    upstream_api_key_owned: ?[]u8,
    sushi_url_owned: []u8,
    root_owned: []u8,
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

        const auth_key_owned: ?[]u8 = if (cfg.auth_key) |k| (if (k.len > 0) try allocator.dupe(u8, k) else null) else null;
        errdefer if (auth_key_owned) |k| allocator.free(k);

        const upstream_api_key_owned: ?[]u8 = if (cfg.upstream_api_key) |k| (if (k.len > 0) try allocator.dupe(u8, k) else null) else null;
        errdefer if (upstream_api_key_owned) |k| allocator.free(k);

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
            .auth_key_owned = auth_key_owned,
            .upstream_api_key_owned = upstream_api_key_owned,
            .sushi_url_owned = sushi_url_owned,
            .root_owned = root_owned,
            .ctx = try mcp_stdio.ServerCtx.init(
                allocator,
                io,
                sushi_url_owned,
                root_owned,
                upstream_api_key_owned,
                tools,
                has_root,
                null,
            ),
        };
        errdefer self.ctx.deinit();

        // Attach in-process board hooks for native Sushi workers.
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
        self.ctx.pool.shutdownAll();
        self.waitAllConns();

        self.ctx.deinit();
        _ = std.c.close(self.listen_fd);
        _ = std.c.close(self.wake_pipe[0]);
        _ = std.c.close(self.wake_pipe[1]);
        if (self.auth_key_owned) |k| a.free(k);
        if (self.upstream_api_key_owned) |k| a.free(k);
        a.free(self.sushi_url_owned);
        a.free(self.root_owned);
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

    /// `GET /board/workers`: the worker list plus the live `@coordinator` presence flag.
    /// The pool status is `{"workers":[...]}`; we splice `coordinator_online` in right after the brace.
    pub fn handleBoardWorkers(self: *HttpMcpServer, allocator: std.mem.Allocator) BoardHttpResponse {
        var cancel_slot: mcp_http.CancelSlot = .{};
        const raw = self.ctx.pool.status(null, 0, 10, &cancel_slot) catch {
            return boardError(allocator, 500, "500 Internal Server Error", "server_error", "internal error");
        };
        defer self.allocator.free(raw);
        const json = spliceCoordinatorOnline(allocator, raw, self.ctx.board.isCoordinatorOnline()) catch {
            return boardError(allocator, 500, "500 Internal Server Error", "server_error", "internal error");
        };
        return .{ .status_code = 200, .status_line = "200 OK", .body = json, .owned = true };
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
        var terminate = false;
        if (parsed.value.object.get("terminate")) |tv| {
            switch (tv) {
                .null => {},
                .bool => |b| terminate = b,
                else => return boardError(allocator, 400, "400 Bad Request", "invalid_request_error", "'terminate' must be a boolean"),
            }
        }

        const raw = self.ctx.pool.abort(wid_v.string, terminate) catch |err| return switch (err) {
            error.WorkerNotFound => boardError(allocator, 404, "404 Not Found", "not_found_error", "worker not found"),
            error.WorkerNotRunning => boardError(allocator, 409, "409 Conflict", "conflict_error", "worker is not running"),
            else => boardError(allocator, 500, "500 Internal Server Error", "server_error", "worker abort failed"),
        };
        defer self.allocator.free(raw);
        const dup = allocator.dupe(u8, raw) catch {
            return boardError(allocator, 500, "500 Internal Server Error", "server_error", "internal error");
        };
        return .{ .status_code = 200, .status_line = "200 OK", .body = dup, .owned = true };
    }

    pub fn handleBoardWorkerMaxTurns(self: *HttpMcpServer, allocator: std.mem.Allocator, body: []const u8) BoardHttpResponse {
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
        const obj = parsed.value.object;
        const worker_v = obj.get("worker") orelse obj.get("worker_id") orelse {
            return boardError(allocator, 400, "400 Bad Request", "invalid_request_error", "missing string field 'worker'");
        };
        if (worker_v != .string or worker_v.string.len == 0) {
            return boardError(allocator, 400, "400 Bad Request", "invalid_request_error", "'worker' must be a non-empty string");
        }

        var delta: ?u64 = null;
        if (obj.get("delta")) |dv| {
            switch (dv) {
                .null => {},
                .integer => |n| {
                    const u = std.math.cast(u64, n) orelse {
                        return boardError(allocator, 400, "400 Bad Request", "invalid_request_error", "'delta' must be an integer in 1..512");
                    };
                    if (u < 1 or u > worker_pool.MAX_TURNS_TOPUP_LIMIT) {
                        return boardError(allocator, 400, "400 Bad Request", "invalid_request_error", "'delta' must be an integer in 1..512");
                    }
                    delta = u;
                },
                else => return boardError(allocator, 400, "400 Bad Request", "invalid_request_error", "'delta' must be an integer in 1..512"),
            }
        }

        var max_turns: ?u64 = null;
        if (obj.get("max_turns")) |mv| {
            switch (mv) {
                .null => {},
                .integer => |n| {
                    const u = std.math.cast(u64, n) orelse {
                        return boardError(allocator, 400, "400 Bad Request", "invalid_request_error", "'max_turns' must be an integer in 1..512");
                    };
                    if (u < 1 or u > worker_pool.MAX_TURNS_TOPUP_LIMIT) {
                        return boardError(allocator, 400, "400 Bad Request", "invalid_request_error", "'max_turns' must be an integer in 1..512");
                    }
                    max_turns = u;
                },
                else => return boardError(allocator, 400, "400 Bad Request", "invalid_request_error", "'max_turns' must be an integer in 1..512"),
            }
        }

        if ((delta != null) == (max_turns != null)) {
            return boardError(allocator, 400, "400 Bad Request", "invalid_request_error", "specify exactly one of 'delta' or 'max_turns' (1..512)");
        }

        var resume_if_idle = false;
        if (obj.get("resume")) |rv| {
            switch (rv) {
                .null => {},
                .bool => |b| resume_if_idle = b,
                else => return boardError(allocator, 400, "400 Bad Request", "invalid_request_error", "'resume' must be a boolean"),
            }
        }

        const raw = self.ctx.pool.updateTurnBudget(worker_v.string, .{
            .delta = delta,
            .max_turns = max_turns,
            .resume_if_idle = resume_if_idle,
        }) catch |err| return switch (err) {
            error.InvalidTurnBudget => boardError(allocator, 400, "400 Bad Request", "invalid_request_error", "invalid turn budget (must be 1..512)"),
            error.WorkerNotFound => boardError(allocator, 404, "404 Not Found", "not_found_error", "worker not found"),
            error.WorkerNotRunning => boardError(allocator, 409, "409 Conflict", "conflict_error", "worker has exited"),
            else => boardError(allocator, 500, "500 Internal Server Error", "server_error", "worker max_turns update failed"),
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
        const json = self.ctx.pool.workerLog(allocator, wid, q.category(), q.since, q.limit) catch |err| return switch (err) {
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

/// Strict decimal port parser (`1..65535`, no leading zero, no sign or underscores).
fn parseStrictPort(s: []const u8) ?u16 {
    if (s.len == 0 or s.len > 5 or s[0] == '0') return null;
    for (s) |c| if (!std.ascii.isDigit(c)) return null;
    const p = std.fmt.parseInt(u16, s, 10) catch return null;
    return if (p == 0) null else p;
}

/// Strict RFC 9110 §8.6 Content-Length parser (`1*DIGIT`, no sign or underscores).
fn parseStrictContentLength(s: []const u8) ?usize {
    if (s.len == 0) return null;
    for (s) |c| if (!std.ascii.isDigit(c)) return null;
    return std.fmt.parseInt(usize, s, 10) catch null;
}

/// Returns true iff `host` (from an HTTP `Host` header) is strictly a loopback authority
/// (`localhost[:port]` ASCII case-insensitive, `127.0.0.1[:port]`, or `[::1][:port]`).
pub fn isLoopbackHost(host_raw: []const u8) bool {
    const rest = std.mem.trim(u8, host_raw, " \t");
    if (rest.len == 0) return false;
    if (std.mem.indexOfAny(u8, rest, "/?#\\@ \t\r\n") != null) return false;
    if (std.mem.startsWith(u8, rest, "[::1]")) {
        const tail = rest["[::1]".len..];
        if (tail.len == 0) return true;
        if (tail[0] != ':') return false;
        return parseStrictPort(tail[1..]) != null;
    }
    const colon = std.mem.indexOfScalar(u8, rest, ':');
    const host = if (colon) |c| rest[0..c] else rest;
    if (!std.ascii.eqlIgnoreCase(host, "localhost") and !std.mem.eql(u8, host, "127.0.0.1")) return false;
    if (colon) |c| {
        if (parseStrictPort(rest[c + 1 ..]) == null) return false;
    }
    return true;
}

/// Returns true iff `origin` is a loopback origin (`http(s)://localhost[:port]`, `127.0.0.1[:port]`, `[::1][:port]`).
pub fn isLoopbackOrigin(origin: []const u8) bool {
    const trimmed = std.mem.trim(u8, origin, " \t");
    const rest = if (std.ascii.startsWithIgnoreCase(trimmed, "http://"))
        trimmed["http://".len..]
    else if (std.ascii.startsWithIgnoreCase(trimmed, "https://"))
        trimmed["https://".len..]
    else
        return false;
    if (rest.len == 0 or rest[0] == ' ' or rest[0] == '\t') return false;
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
                content_length = parseStrictContentLength(val) orelse {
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
    if (self.auth_key_owned) |key| {
        if (!bearerMatches(key, auth_hdr)) {
            sendSimpleResponse(fd, "401 Unauthorized", "text/plain", "Unauthorized");
            return;
        }
    }

    // 3. Route dispatch: `POST /mcp` + loopback-guarded `/board/{messages,wait,post,clear,workers,workers/abort,workers/max-turns,workers/<id>/log}`.
    const is_mcp = std.mem.eql(u8, path, "/mcp");
    const is_board_messages = std.mem.eql(u8, path, "/board/messages");
    const is_board_wait = std.mem.eql(u8, path, "/board/wait");
    const is_board_post = std.mem.eql(u8, path, "/board/post");
    const is_board_clear = std.mem.eql(u8, path, "/board/clear");
    const is_board_workers = std.mem.eql(u8, path, "/board/workers");
    const is_board_workers_abort = std.mem.eql(u8, path, "/board/workers/abort");
    const is_board_workers_max_turns = std.mem.eql(u8, path, "/board/workers/max-turns");
    const board_worker_log_id = extractWorkerLogId(path, "/board/workers/");

    if (!is_mcp and !is_board_messages and !is_board_wait and !is_board_post and !is_board_clear and !is_board_workers and !is_board_workers_abort and !is_board_workers_max_turns and board_worker_log_id == null) {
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

    // Remaining routes (`POST /mcp`, `POST /board/post`, `POST /board/clear`, `POST /board/workers/abort`) require POST.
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
    const is_board_small_post = is_board_post or is_board_workers_abort or is_board_workers_max_turns;
    const max_len: usize = if (is_board_small_post) MAX_BOARD_POST_BYTES else MAX_BODY_BYTES;
    if (content_length > max_len) {
        if (is_board_small_post) {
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
    if (is_board_workers_abort) {
        const resp = self.handleBoardWorkerAbort(a, body);
        defer resp.deinit(a);
        sendSimpleResponse(fd, resp.status_line, "application/json", resp.body);
        return;
    }
    if (is_board_workers_max_turns) {
        const resp = self.handleBoardWorkerMaxTurns(a, body);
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

/// Splices the `@coordinator` presence flag into the pool's `{"workers":[...]}` status object,
/// yielding `{"coordinator_online":true|false,"workers":[...]}`. Never mutates or frees `raw`.
fn spliceCoordinatorOnline(allocator: std.mem.Allocator, raw: []const u8, online: bool) ![]u8 {
    const flag = if (online) "true" else "false";
    const trimmed = std.mem.trim(u8, raw, " \t\r\n");
    if (trimmed.len >= 2 and trimmed[0] == '{' and trimmed[trimmed.len - 1] == '}') {
        const inner = std.mem.trim(u8, trimmed[1 .. trimmed.len - 1], " \t\r\n");
        if (inner.len > 0) {
            return std.fmt.allocPrint(allocator, "{{\"coordinator_online\":{s},{s}}}", .{ flag, inner });
        }
    }
    return std.fmt.allocPrint(allocator, "{{\"coordinator_online\":{s}}}", .{flag});
}

// ── Host Unit Tests ─────────────────────────────────────────────────────

test "mcp_http_server: spliceCoordinatorOnline preserves workers and yields a valid boolean flag" {
    const a = std.testing.allocator;
    inline for (.{ true, false }) |online| {
        const json = try spliceCoordinatorOnline(a, "{\"workers\":[{\"worker_id\":\"w1\",\"name\":\"alice\"}]}", online);
        defer a.free(json);
        var parsed = try std.json.parseFromSlice(std.json.Value, a, json, .{});
        defer parsed.deinit();
        const obj = parsed.value.object;
        try std.testing.expectEqual(@as(usize, 2), obj.count());
        try std.testing.expectEqual(online, obj.get("coordinator_online").?.bool);
        const workers = obj.get("workers").?.array.items;
        try std.testing.expectEqual(@as(usize, 1), workers.len);
        try std.testing.expectEqualStrings("alice", workers[0].object.get("name").?.string);
        try std.testing.expect(obj.get("worker_id") == null);
    }

    // Empty worker list & surrounding whitespace keep both keys valid.
    const empty_json = try spliceCoordinatorOnline(a, " {\"workers\":[]} ", true);
    defer a.free(empty_json);
    try std.testing.expectEqualStrings("{\"coordinator_online\":true,\"workers\":[]}", empty_json);

    // Empty JSON objects (`{}` / `{ }`), truncated braces, and malformed/empty bodies never emit trailing commas.
    inline for (.{ "{}", "{ }", "{", "{garbage", "workers:[]", "" }) |input| {
        const out = try spliceCoordinatorOnline(a, input, false);
        defer a.free(out);
        try std.testing.expectEqualStrings("{\"coordinator_online\":false}", out);
        var parsed = try std.json.parseFromSlice(std.json.Value, a, out, .{});
        defer parsed.deinit();
        try std.testing.expectEqual(false, parsed.value.object.get("coordinator_online").?.bool);
    }
}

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

test "mcp_http_server: isLoopbackHost/Origin enforces strict port digits and case-insensitive localhost, and rejects non-digit Content-Length" {
    try std.testing.expect(isLoopbackHost("LOCALHOST:8080"));
    try std.testing.expect(isLoopbackHost("Localhost"));
    try std.testing.expect(isLoopbackHost("[::1]:65535"));
    try std.testing.expect(isLoopbackOrigin("http://LOCALHOST"));
    try std.testing.expect(isLoopbackOrigin("http://LOCALHOST:8080"));
    try std.testing.expect(isLoopbackOrigin("HTTP://LOCALHOST:8080"));
    try std.testing.expect(isLoopbackOrigin("HTTPS://[::1]:65535"));
    try std.testing.expect(!isLoopbackOrigin("http:// localhost:8080"));
    try std.testing.expect(!isLoopbackOrigin("https://\t127.0.0.1"));
    try std.testing.expect(!isLoopbackHost("localhost:"));
    try std.testing.expect(!isLoopbackHost("localhost:+80"));
    try std.testing.expect(!isLoopbackHost("localhost:8_0"));
    try std.testing.expect(!isLoopbackHost("localhost:0"));
    try std.testing.expect(!isLoopbackHost("localhost:0080"));
    try std.testing.expect(!isLoopbackHost("localhost:65536"));
    try std.testing.expect(!isLoopbackHost("127.0.0.1:+8080"));
    try std.testing.expect(!isLoopbackHost("127.0.0.1:65536"));
    try std.testing.expect(!isLoopbackHost("[::1]:0"));
    try std.testing.expect(!isLoopbackHost("[::1]:65536"));
    try std.testing.expect(!isLoopbackHost("[::1]:+8080"));
    try std.testing.expect(!isLoopbackHost("[::1]:8_0"));
    try std.testing.expectEqual(@as(?usize, 0), parseStrictContentLength("0"));
    try std.testing.expectEqual(@as(?usize, 0), parseStrictContentLength("00"));
    try std.testing.expectEqual(@as(?usize, null), parseStrictContentLength("99999999999999999999999999999"));

    const a = std.testing.allocator;
    const io = std.testing.io;
    const srv = try HttpMcpServer.start(a, io, .{ .sushi_url = "http://127.0.0.1:1" });
    defer srv.stopAndDeinit();
    const p = srv.port();

    for ([_][]const u8{ "+2", "1_0", "-0", "99999999999999999999999999999" }) |bad_cl| {
        const req = try std.fmt.allocPrint(a, "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nContent-Length: {s}\r\n\r\n{{}}", .{ p, bad_cl });
        defer a.free(req);
        const resp = try sendRawHttp(a, p, req);
        defer a.free(resp);
        try std.testing.expect(std.mem.startsWith(u8, resp, "HTTP/1.1 400 "));
    }

    // Valid Content-Length: 0 and uppercase Host: LOCALHOST:<port> are accepted.
    {
        const req = try std.fmt.allocPrint(a, "POST /board/clear HTTP/1.1\r\nHost: LOCALHOST:{d}\r\nContent-Length: 0\r\n\r\n", .{p});
        defer a.free(req);
        const resp = try sendRawHttp(a, p, req);
        defer a.free(resp);
        try std.testing.expect(std.mem.startsWith(u8, resp, "HTTP/1.1 200 "));
    }
    // Numeric Content-Length exceeding max body returns 413, not 400.
    {
        const req = try std.fmt.allocPrint(a, "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nContent-Length: 99999999\r\n\r\n", .{p});
        defer a.free(req);
        const resp = try sendRawHttp(a, p, req);
        defer a.free(resp);
        try std.testing.expect(std.mem.startsWith(u8, resp, "HTTP/1.1 413 "));
    }
    // Non-loopback Host is still rejected even when Origin is loopback.
    {
        const req = "GET /board/messages HTTP/1.1\r\nHost: evil.example\r\nOrigin: http://LOCALHOST:8080\r\n\r\n";
        const resp = try sendRawHttp(a, p, req);
        defer a.free(resp);
        try std.testing.expect(std.mem.startsWith(u8, resp, "HTTP/1.1 403 "));
    }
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
        .auth_key = "s3cr3t-tok",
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

const TestMockSushiSse = struct {
    lfd: posix.socket_t = -1,
    port: u16 = 0,
    stop: std.atomic.Value(bool) = .init(false),
    paused: std.atomic.Value(bool) = .init(false),
    release_pause: std.atomic.Value(bool) = .init(false),
    thread: ?std.Thread = null,

    fn start(self: *TestMockSushiSse) !void {
        const raw = std.c.socket(posix.AF.INET, posix.SOCK.STREAM, 0);
        if (raw < 0) return error.SocketFailed;
        const lfd: posix.socket_t = @intCast(raw);
        errdefer _ = std.c.close(lfd);
        _ = std.c.fcntl(lfd, std.c.F.SETFD, @as(c_int, std.c.FD_CLOEXEC));
        const one: c_int = 1;
        _ = std.c.setsockopt(lfd, posix.SOL.SOCKET, posix.SO.REUSEADDR, @ptrCast(&one), @sizeOf(c_int));
        var addr: posix.sockaddr.in = .{
            .family = posix.AF.INET,
            .port = 0,
            .addr = @bitCast([4]u8{ 127, 0, 0, 1 }),
        };
        if (std.c.bind(lfd, @ptrCast(&addr), @sizeOf(posix.sockaddr.in)) != 0) return error.BindFailed;
        if (std.c.listen(lfd, 16) != 0) return error.ListenFailed;
        var bound: posix.sockaddr.in = undefined;
        var blen: posix.socklen_t = @sizeOf(posix.sockaddr.in);
        if (std.c.getsockname(lfd, @ptrCast(&bound), &blen) != 0) return error.BindFailed;
        self.lfd = lfd;
        self.port = std.mem.bigToNative(u16, bound.port);
        self.thread = try std.Thread.spawn(.{}, run, .{self});
    }

    fn shutdown(self: *TestMockSushiSse) void {
        self.release_pause.store(true, .release);
        self.stop.store(true, .release);
        _ = std.c.shutdown(self.lfd, std.c.SHUT.RDWR);
        const wake = std.c.socket(posix.AF.INET, posix.SOCK.STREAM, 0);
        if (wake >= 0) {
            var wa: posix.sockaddr.in = .{
                .family = posix.AF.INET,
                .port = std.mem.nativeToBig(u16, self.port),
                .addr = @bitCast([4]u8{ 127, 0, 0, 1 }),
            };
            _ = std.c.connect(wake, @ptrCast(&wa), @sizeOf(posix.sockaddr.in));
            _ = std.c.close(wake);
        }
        if (self.thread) |th| {
            th.join();
            self.thread = null;
        }
        _ = std.c.close(self.lfd);
    }

    fn sendChunk(cfd: posix.socket_t, data: []const u8) bool {
        var hbuf: [64]u8 = undefined;
        const hdr = std.fmt.bufPrint(&hbuf, "{x}\r\n", .{data.len}) catch return false;
        if (std.c.write(cfd, hdr.ptr, hdr.len) <= 0) return false;
        if (data.len > 0 and std.c.write(cfd, data.ptr, data.len) <= 0) return false;
        return std.c.write(cfd, "\r\n", 2) > 0;
    }

    fn handleClient(self: *TestMockSushiSse, cfd: posix.socket_t) void {
        defer _ = std.c.close(cfd);
        const one: c_int = 1;
        _ = std.c.setsockopt(cfd, posix.SOL.SOCKET, posix.SO.NOSIGPIPE, @ptrCast(&one), @sizeOf(c_int));

        var req_buf: [65536]u8 = undefined;
        var total: usize = 0;
        while (total < req_buf.len) {
            const n = std.c.read(cfd, req_buf[total..].ptr, req_buf.len - total);
            if (n <= 0) break;
            total += @intCast(n);
            if (std.mem.indexOf(u8, req_buf[0..total], "\r\n\r\n")) |sep| {
                var cl: usize = 0;
                if (std.ascii.findIgnoreCase(req_buf[0..sep], "content-length:")) |ci| {
                    const rest = req_buf[ci + "content-length:".len .. sep];
                    const eol = std.mem.indexOf(u8, rest, "\r\n") orelse rest.len;
                    cl = std.fmt.parseInt(usize, std.mem.trim(u8, rest[0..eol], " \t"), 10) catch 0;
                }
                if (total >= sep + 4 + cl) break;
            }
        }
        const req = req_buf[0..total];
        if (std.mem.startsWith(u8, req, "GET /v1/models ")) {
            const body = "{\"data\":[{\"id\":\"mock-sushi\",\"loaded\":true}]}";
            var hbuf: [256]u8 = undefined;
            const h = std.fmt.bufPrint(&hbuf, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n", .{body.len}) catch return;
            _ = std.c.write(cfd, h.ptr, h.len);
            _ = std.c.write(cfd, body.ptr, body.len);
            return;
        }
        const sep = std.mem.indexOf(u8, req, "\r\n\r\n") orelse return;
        const body = req[sep + 4 ..];
        const hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n";
        if (std.c.write(cfd, hdr.ptr, hdr.len) <= 0) return;

        var parsed = std.json.parseFromSlice(std.json.Value, std.testing.allocator, body, .{}) catch return;
        defer parsed.deinit();
        if (parsed.value != .object) return;
        const msgs_v = parsed.value.object.get("messages") orelse return;
        if (msgs_v != .array or msgs_v.array.items.len == 0) return;
        const last_v = msgs_v.array.items[msgs_v.array.items.len - 1];
        if (last_v != .object) return;
        const last = last_v.object;
        const last_role = if (last.get("role")) |rv| (if (rv == .string) rv.string else "") else "";
        const last_txt = if (last.get("content")) |cv| (if (cv == .string) cv.string else "") else "";

        if (std.mem.eql(u8, last_role, "user") and std.mem.indexOf(u8, last_txt, "STALL_FOREVER") != null) {
            _ = sendChunk(cfd, "data: {\"choices\":[{\"delta\":{\"content\":\"stalling\"}}]}\n\n");
            self.paused.store(true, .release);
            while (!self.release_pause.load(.acquire) and !self.stop.load(.acquire)) {
                var pfd = [_]posix.pollfd{.{ .fd = cfd, .events = posix.POLL.IN, .revents = 0 }};
                if (std.c.poll(&pfd, 1, 10) > 0 and (pfd[0].revents & (posix.POLL.HUP | posix.POLL.ERR | posix.POLL.IN)) != 0) {
                    var peek: [1]u8 = undefined;
                    if (std.c.recv(cfd, &peek, 1, posix.MSG.PEEK | posix.MSG.DONTWAIT) == 0) return;
                }
            }
            _ = sendChunk(cfd, "data: [DONE]\n\n");
            _ = sendChunk(cfd, "");
            return;
        }

        if (std.mem.eql(u8, last_role, "user") and std.mem.indexOf(u8, last_txt, "RUN_LOG_TOOL") != null) {
            _ = sendChunk(cfd, "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"checking http logs\"}}]}\n\n");
            _ = sendChunk(cfd, "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"rf1\",\"function\":{\"name\":\"read_file\",\"arguments\":\"{\\\"path\\\":\\\"sample.txt\\\"}\"}}]}}]}\n\n");
            _ = sendChunk(cfd, "data: [DONE]\n\n");
            _ = sendChunk(cfd, "");
            return;
        }
        if (std.mem.eql(u8, last_role, "tool") and std.mem.indexOf(u8, body, "RUN_LOG_TOOL") != null) {
            _ = sendChunk(cfd, "data: {\"choices\":[{\"delta\":{\"content\":\"http-log-ready\"}}]}\n\n");
            _ = sendChunk(cfd, "data: [DONE]\n\n");
            _ = sendChunk(cfd, "");
            return;
        }

        if (std.mem.eql(u8, last_role, "user") and std.mem.indexOf(u8, last_txt, "POST_SILENT") != null) {
            _ = sendChunk(cfd, "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"bp1\",\"function\":{\"name\":\"board_post\",\"arguments\":\"{\\\"text\\\":\\\"@alice silent-from-worker\\\",\\\"notify\\\":false}\"}}]}}]}\n\n");
            _ = sendChunk(cfd, "data: [DONE]\n\n");
            _ = sendChunk(cfd, "");
            return;
        }
        if (std.mem.eql(u8, last_role, "tool") and std.mem.indexOf(u8, body, "POST_SILENT") != null) {
            _ = sendChunk(cfd, "data: {\"choices\":[{\"delta\":{\"content\":\"silent-posted-ok\"}}]}\n\n");
            _ = sendChunk(cfd, "data: [DONE]\n\n");
            _ = sendChunk(cfd, "");
            return;
        }

        const json_text = @import("../text/json_text.zig");
        const reply = std.fmt.allocPrint(std.testing.allocator, "got:{s}", .{last_txt}) catch return;
        defer std.testing.allocator.free(reply);
        const ev = std.fmt.allocPrint(std.testing.allocator, "data: {{\"choices\":[{{\"delta\":{{\"content\":{f}}}}}]}}\n\n", .{json_text.Str{ .s = reply }}) catch return;
        defer std.testing.allocator.free(ev);
        _ = sendChunk(cfd, ev);
        _ = sendChunk(cfd, "data: [DONE]\n\n");
        _ = sendChunk(cfd, "");
    }

    fn run(self: *TestMockSushiSse) void {
        while (!self.stop.load(.acquire)) {
            const cfd = std.c.accept(self.lfd, null, null);
            if (cfd < 0) break;
            if (self.stop.load(.acquire)) {
                _ = std.c.close(cfd);
                break;
            }
            const t = std.Thread.spawn(.{}, handleClient, .{ self, @as(posix.socket_t, @intCast(cfd)) }) catch {
                _ = std.c.close(cfd);
                continue;
            };
            t.detach();
        }
    }
};

test "mcp_http_server: /board/{messages,wait,post,workers} security gates, instant wait wakeup, and end-to-end worker auto-wake" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_real = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_real);

    var mock_sse: TestMockSushiSse = .{};
    try mock_sse.start();
    defer mock_sse.shutdown();
    const sushi_url = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}", .{mock_sse.port});
    defer a.free(sushi_url);

    const srv = try HttpMcpServer.start(a, io, .{
        .listen_port = 0,
        .sushi_url = sushi_url,
        .auth_key = "board-secret",
        .mcp_root = root_real,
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

    // 3. Spawn named native worker `alice` via POST /mcp -> listed by GET /board/workers with `flavor: "sushi"`.
    {
        const body = "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_spawn\",\"arguments\":{\"name\":\"alice\",\"prompt\":\"start\",\"model\":\"mock\"}}}";
        const req = try std.fmt.allocPrint(a, "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer board-secret\r\nContent-Length: {d}\r\n\r\n{s}", .{ p, body.len, body });
        defer a.free(req);
        const resp = try sendRawHttp(a, p, req);
        defer a.free(resp);
        try std.testing.expect(std.mem.startsWith(u8, resp, "HTTP/1.1 200 "));
        try std.testing.expect(std.mem.indexOf(u8, resp, "alice") != null);

        // Wait for initial turn to finish.
        const st0_body = "{\"jsonrpc\":\"2.0\",\"id\":11,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_status\",\"arguments\":{\"worker_id\":\"alice\",\"wait_ms\":3000}}}";
        const req_st0 = try std.fmt.allocPrint(a, "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer board-secret\r\nContent-Length: {d}\r\n\r\n{s}", .{ p, st0_body.len, st0_body });
        defer a.free(req_st0);
        const resp_st0 = try sendRawHttp(a, p, req_st0);
        defer a.free(resp_st0);
        try std.testing.expect(std.mem.indexOf(u8, resp_st0, "got:start") != null);

        const req_w = try std.fmt.allocPrint(a, "GET /board/workers HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer board-secret\r\n\r\n", .{p});
        defer a.free(req_w);
        const resp_w = try sendRawHttp(a, p, req_w);
        defer a.free(resp_w);
        try std.testing.expect(std.mem.startsWith(u8, resp_w, "HTTP/1.1 200 "));
        try std.testing.expect(std.mem.indexOf(u8, resp_w, "\"name\":\"alice\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, resp_w, "\"flavor\":\"sushi\"") != null);
    }

    // 4. `POST /board/post` mentioning `@alice` wakes `alice` AND wakes a concurrent `GET /board/wait`!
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

        // Confirm `alice` processed the board mention.
        var saw_pivot = false;
        for (0..40) |_| {
            const st_body = "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_status\",\"arguments\":{\"worker_id\":\"alice\",\"wait_ms\":200}}}";
            const req_st = try std.fmt.allocPrint(a, "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer board-secret\r\nContent-Length: {d}\r\n\r\n{s}", .{ p, st_body.len, st_body });
            defer a.free(req_st);
            const resp_st = try sendRawHttp(a, p, req_st);
            defer a.free(resp_st);
            if (std.mem.indexOf(u8, resp_st, "[Board #1 from @coordinator]") != null and
                std.mem.indexOf(u8, resp_st, "@alice pivot now") != null)
            {
                saw_pivot = true;
                break;
            }
            std.Io.sleep(io, .fromMilliseconds(20), .awake) catch {};
        }
        try std.testing.expect(saw_pivot);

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

test "mcp_http_server: POST /board/post delivery/notify control, native silent board_post, and POST /board/clear" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_real = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_real);

    var mock_sse: TestMockSushiSse = .{};
    try mock_sse.start();
    defer mock_sse.shutdown();
    const sushi_url = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}", .{mock_sse.port});
    defer a.free(sushi_url);

    const srv = try HttpMcpServer.start(a, io, .{
        .listen_port = 0,
        .sushi_url = sushi_url,
        .auth_key = "secret",
        .mcp_root = root_real,
    });
    defer srv.stopAndDeinit();
    const p = srv.port();

    // 1. Spawn `alice` and wait for idle.
    {
        const spawn_a = "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_spawn\",\"arguments\":{\"name\":\"alice\",\"prompt\":\"boot\",\"model\":\"mock\"}}}";
        const req_a = try std.fmt.allocPrint(a, "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer secret\r\nContent-Length: {d}\r\n\r\n{s}", .{ p, spawn_a.len, spawn_a });
        defer a.free(req_a);
        const resp_a = try sendRawHttp(a, p, req_a);
        defer a.free(resp_a);

        const wait_a = "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_status\",\"arguments\":{\"worker_id\":\"alice\",\"wait_ms\":3000}}}";
        const req_wa = try std.fmt.allocPrint(a, "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer secret\r\nContent-Length: {d}\r\n\r\n{s}", .{ p, wait_a.len, wait_a });
        defer a.free(req_wa);
        const resp_wa = try sendRawHttp(a, p, req_wa);
        defer a.free(resp_wa);
        try std.testing.expect(std.mem.indexOf(u8, resp_wa, "got:boot") != null);
    }

    // 2. HTTP POST /board/post with `notify: false` records on board without waking idle `alice`, and invalid delivery/notify -> 400.
    {
        const silent1 = "{\"agent\":\"coordinator\",\"text\":\"@alice silent-1\",\"notify\":false}";
        const req1 = try std.fmt.allocPrint(a, "POST /board/post HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer secret\r\nContent-Length: {d}\r\n\r\n{s}", .{ p, silent1.len, silent1 });
        defer a.free(req1);
        const resp1 = try sendRawHttp(a, p, req1);
        defer a.free(resp1);
        try std.testing.expect(std.mem.startsWith(u8, resp1, "HTTP/1.1 200 "));
        try std.testing.expect(std.mem.indexOf(u8, resp1, "\"woken\":0") != null);

        const bad_del = "{\"agent\":\"coordinator\",\"text\":\"hi\",\"delivery\":\"invalid\"}";
        const req_bd = try std.fmt.allocPrint(a, "POST /board/post HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer secret\r\nContent-Length: {d}\r\n\r\n{s}", .{ p, bad_del.len, bad_del });
        defer a.free(req_bd);
        const resp_bd = try sendRawHttp(a, p, req_bd);
        defer a.free(resp_bd);
        try std.testing.expect(std.mem.startsWith(u8, resp_bd, "HTTP/1.1 400 "));

        const bad_notif = "{\"agent\":\"coordinator\",\"text\":\"hi\",\"notify\":\"nope\"}";
        const req_bn = try std.fmt.allocPrint(a, "POST /board/post HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer secret\r\nContent-Length: {d}\r\n\r\n{s}", .{ p, bad_notif.len, bad_notif });
        defer a.free(req_bn);
        const resp_bn = try sendRawHttp(a, p, req_bn);
        defer a.free(resp_bn);
        try std.testing.expect(std.mem.startsWith(u8, resp_bn, "HTTP/1.1 400 "));
    }

    // 3. Spawn native worker `bob` calling in-process `board_post(notify=false)` mentioning `@alice` -> never wakes `alice`!
    {
        const spawn_b = "{\"jsonrpc\":\"2.0\",\"id\":3,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_spawn\",\"arguments\":{\"name\":\"bob\",\"prompt\":\"POST_SILENT\",\"model\":\"mock\"}}}";
        const req_b = try std.fmt.allocPrint(a, "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer secret\r\nContent-Length: {d}\r\n\r\n{s}", .{ p, spawn_b.len, spawn_b });
        defer a.free(req_b);
        const resp_b = try sendRawHttp(a, p, req_b);
        defer a.free(resp_b);

        const wait_b = "{\"jsonrpc\":\"2.0\",\"id\":4,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_status\",\"arguments\":{\"worker_id\":\"bob\",\"wait_ms\":3000}}}";
        const req_wb = try std.fmt.allocPrint(a, "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer secret\r\nContent-Length: {d}\r\n\r\n{s}", .{ p, wait_b.len, wait_b });
        defer a.free(req_wb);
        const resp_wb = try sendRawHttp(a, p, req_wb);
        defer a.free(resp_wb);
        try std.testing.expect(std.mem.indexOf(u8, resp_wb, "silent-posted-ok") != null);

        // Confirm `alice` was NEVER woken (`turns == 1`).
        const st_a = "{\"jsonrpc\":\"2.0\",\"id\":5,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_status\",\"arguments\":{\"worker_id\":\"alice\",\"wait_ms\":0}}}";
        const req_sa = try std.fmt.allocPrint(a, "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer secret\r\nContent-Length: {d}\r\n\r\n{s}", .{ p, st_a.len, st_a });
        defer a.free(req_sa);
        const resp_sa = try sendRawHttp(a, p, req_sa);
        defer a.free(resp_sa);
        try std.testing.expect(std.mem.indexOf(u8, resp_sa, "\\\"turns\\\":1") != null);
    }

    // 3b. HTTP `@only-actives` with nobody running delivers nowhere; `@only-idlers` wakes idle peers only.
    {
        const act_body = "{\"agent\":\"coordinator\",\"text\":\"@only-actives http actives check\"}";
        const req_act = try std.fmt.allocPrint(a, "POST /board/post HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer secret\r\nContent-Length: {d}\r\n\r\n{s}", .{ p, act_body.len, act_body });
        defer a.free(req_act);
        const resp_act = try sendRawHttp(a, p, req_act);
        defer a.free(resp_act);
        try std.testing.expect(std.mem.startsWith(u8, resp_act, "HTTP/1.1 200 "));
        try std.testing.expect(std.mem.indexOf(u8, resp_act, "\"steered\":0") != null);
        try std.testing.expect(std.mem.indexOf(u8, resp_act, "\"woken\":0") != null);

        const idl_body = "{\"agent\":\"coordinator\",\"text\":\"@only-idlers http idlers check\"}";
        const req_idl = try std.fmt.allocPrint(a, "POST /board/post HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer secret\r\nContent-Length: {d}\r\n\r\n{s}", .{ p, idl_body.len, idl_body });
        defer a.free(req_idl);
        const resp_idl = try sendRawHttp(a, p, req_idl);
        defer a.free(resp_idl);
        try std.testing.expect(std.mem.startsWith(u8, resp_idl, "HTTP/1.1 200 "));
        try std.testing.expect(std.mem.indexOf(u8, resp_idl, "\"woken\":2") != null);
        try std.testing.expect(std.mem.indexOf(u8, resp_idl, "\"steered\":0") != null);

        for ([_][]const u8{ "alice", "bob" }) |wid| {
            const st_body = try std.fmt.allocPrint(a, "{{\"jsonrpc\":\"2.0\",\"id\":6,\"method\":\"tools/call\",\"params\":{{\"name\":\"agent_status\",\"arguments\":{{\"worker_id\":\"{s}\",\"wait_ms\":3000}}}}}}", .{wid});
            defer a.free(st_body);
            const req_st = try std.fmt.allocPrint(a, "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer secret\r\nContent-Length: {d}\r\n\r\n{s}", .{ p, st_body.len, st_body });
            defer a.free(req_st);
            const resp_st = try sendRawHttp(a, p, req_st);
            defer a.free(resp_st);
            try std.testing.expect(std.mem.indexOf(u8, resp_st, "http idlers check") != null);
        }
    }

    // 4. POST /board/clear enforces auth, rejects GET with 405, clears messages, and resets head to 0.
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
        try std.testing.expect(std.mem.indexOf(u8, r_clr, "\"dropped\":4") != null);

        const req_msgs = try std.fmt.allocPrint(a, "GET /board/messages?since=0 HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer secret\r\n\r\n", .{p});
        defer a.free(req_msgs);
        const r_msgs = try sendRawHttp(a, p, req_msgs);
        defer a.free(r_msgs);
        try std.testing.expect(std.mem.startsWith(u8, r_msgs, "HTTP/1.1 200 "));
        try std.testing.expect(std.mem.indexOf(u8, r_msgs, "\"head\":0") != null);
        try std.testing.expect(std.mem.indexOf(u8, r_msgs, "\"messages\":[]") != null);
    }
}

test "mcp_http_server: POST /board/workers/abort enforces auth/origin/root/method gates and performs soft-abort + terminate" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    // 1. Without `--mcp-root`, POST /board/workers/abort returns 403 Forbidden.
    {
        const srv_no_root = try HttpMcpServer.start(a, io, .{
            .listen_port = 0,
            .sushi_url = "http://127.0.0.1:1",
            .auth_key = "abort-key",
        });
        defer srv_no_root.stopAndDeinit();
        const p0 = srv_no_root.port();

        const b0 = "{\"worker_id\":\"w1\"}";
        const r0 = try std.fmt.allocPrint(a, "POST /board/workers/abort HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer abort-key\r\nContent-Length: {d}\r\n\r\n{s}", .{ p0, b0.len, b0 });
        defer a.free(r0);
        const resp0 = try sendRawHttp(a, p0, r0);
        defer a.free(resp0);
        try std.testing.expect(std.mem.startsWith(u8, resp0, "HTTP/1.1 403 "));
    }

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_real = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_real);

    var mock_sse: TestMockSushiSse = .{};
    try mock_sse.start();
    defer mock_sse.shutdown();
    const sushi_url = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}", .{mock_sse.port});
    defer a.free(sushi_url);

    const srv = try HttpMcpServer.start(a, io, .{
        .listen_port = 0,
        .sushi_url = sushi_url,
        .auth_key = "abort-key",
        .mcp_root = root_real,
    });
    defer srv.stopAndDeinit();
    const p = srv.port();

    // 2. Security & method & validation gates: 401, 403 Origin, 405 GET, 400 bad terminate, 404 unknown worker.
    {
        const body = "{\"worker_id\":\"ghost\"}";
        const r401 = try std.fmt.allocPrint(a, "POST /board/workers/abort HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nContent-Length: {d}\r\n\r\n{s}", .{ p, body.len, body });
        defer a.free(r401);
        const resp401 = try sendRawHttp(a, p, r401);
        defer a.free(resp401);
        try std.testing.expect(std.mem.startsWith(u8, resp401, "HTTP/1.1 401 "));

        const r403 = try std.fmt.allocPrint(a, "POST /board/workers/abort HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nOrigin: https://evil.example\r\nAuthorization: Bearer abort-key\r\nContent-Length: {d}\r\n\r\n{s}", .{ p, body.len, body });
        defer a.free(r403);
        const resp403 = try sendRawHttp(a, p, r403);
        defer a.free(resp403);
        try std.testing.expect(std.mem.startsWith(u8, resp403, "HTTP/1.1 403 "));

        const r405 = try std.fmt.allocPrint(a, "GET /board/workers/abort HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer abort-key\r\n\r\n", .{p});
        defer a.free(r405);
        const resp405 = try sendRawHttp(a, p, r405);
        defer a.free(resp405);
        try std.testing.expect(std.mem.startsWith(u8, resp405, "HTTP/1.1 405 "));

        const bad_t = "{\"worker_id\":\"ghost\",\"terminate\":\"yes\"}";
        const r400 = try std.fmt.allocPrint(a, "POST /board/workers/abort HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer abort-key\r\nContent-Length: {d}\r\n\r\n{s}", .{ p, bad_t.len, bad_t });
        defer a.free(r400);
        const resp400 = try sendRawHttp(a, p, r400);
        defer a.free(resp400);
        try std.testing.expect(std.mem.startsWith(u8, resp400, "HTTP/1.1 400 "));

        const r404 = try std.fmt.allocPrint(a, "POST /board/workers/abort HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer abort-key\r\nContent-Length: {d}\r\n\r\n{s}", .{ p, body.len, body });
        defer a.free(r404);
        const resp404 = try sendRawHttp(a, p, r404);
        defer a.free(resp404);
        try std.testing.expect(std.mem.startsWith(u8, resp404, "HTTP/1.1 404 "));
    }

    // 3. Spawn stalled worker, soft-abort via POST /board/workers/abort, then hard-terminate!
    {
        const sp = "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_spawn\",\"arguments\":{\"name\":\"staller\",\"prompt\":\"STALL_FOREVER\",\"model\":\"mock\"}}}";
        const r_sp = try std.fmt.allocPrint(a, "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer abort-key\r\nContent-Length: {d}\r\n\r\n{s}", .{ p, sp.len, sp });
        defer a.free(r_sp);
        const resp_sp = try sendRawHttp(a, p, r_sp);
        defer a.free(resp_sp);
        try std.testing.expect(std.mem.startsWith(u8, resp_sp, "HTTP/1.1 200 "));

        for (0..200) |_| {
            if (mock_sse.paused.load(.acquire)) break;
            std.Io.sleep(io, .fromMilliseconds(10), .awake) catch {};
        }
        try std.testing.expect(mock_sse.paused.load(.acquire));

        const soft_b = "{\"worker_id\":\"staller\",\"terminate\":false}";
        const r_soft = try std.fmt.allocPrint(a, "POST /board/workers/abort HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer abort-key\r\nContent-Length: {d}\r\n\r\n{s}", .{ p, soft_b.len, soft_b });
        defer a.free(r_soft);
        const resp_soft = try sendRawHttp(a, p, r_soft);
        defer a.free(resp_soft);
        try std.testing.expect(std.mem.startsWith(u8, resp_soft, "HTTP/1.1 200 "));
        try std.testing.expect(std.mem.indexOf(u8, resp_soft, "\"terminated\":false") != null);

        const st = "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_status\",\"arguments\":{\"worker_id\":\"staller\",\"wait_ms\":2000}}}";
        const r_st = try std.fmt.allocPrint(a, "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer abort-key\r\nContent-Length: {d}\r\n\r\n{s}", .{ p, st.len, st });
        defer a.free(r_st);
        const resp_st = try sendRawHttp(a, p, r_st);
        defer a.free(resp_st);
        try std.testing.expect(std.mem.indexOf(u8, resp_st, "\\\"state\\\":\\\"idle\\\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, resp_st, "\\\"aborted\\\":true") != null);

        const term_b = "{\"worker_id\":\"staller\",\"terminate\":true}";
        const r_term = try std.fmt.allocPrint(a, "POST /board/workers/abort HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer abort-key\r\nContent-Length: {d}\r\n\r\n{s}", .{ p, term_b.len, term_b });
        defer a.free(r_term);
        const resp_term = try sendRawHttp(a, p, r_term);
        defer a.free(resp_term);
        try std.testing.expect(std.mem.startsWith(u8, resp_term, "HTTP/1.1 200 "));
        try std.testing.expect(std.mem.indexOf(u8, resp_term, "\"terminated\":true") != null);
        try std.testing.expect(std.mem.indexOf(u8, resp_term, "\"state\":\"exited\"") != null);

        // Soft-aborting an already-exited worker returns 409 Conflict (not 500 Internal Server Error).
        const r_409 = try std.fmt.allocPrint(a, "POST /board/workers/abort HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer abort-key\r\nContent-Length: {d}\r\n\r\n{s}", .{ p, soft_b.len, soft_b });
        defer a.free(r_409);
        const resp_409 = try sendRawHttp(a, p, r_409);
        defer a.free(resp_409);
        try std.testing.expect(std.mem.startsWith(u8, resp_409, "HTTP/1.1 409 "));
    }
}

test "mcp_http_server: GET /board/workers/<id>/log auth, 400/404/405 validation, name lookup, live snapshot, and log_path" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_real = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_real);

    // Seed workspace file for native `read_file` tool execution.
    {
        var f = try tmp.dir.createFile(io, "sample.txt", .{});
        defer f.close(io);
        var wbuf: [128]u8 = undefined;
        var w = f.writer(io, &wbuf);
        try w.interface.writeAll("const std = @import(\"std\");\n");
        try w.interface.flush();
    }

    var log_tmp = std.testing.tmpDir(.{});
    defer log_tmp.cleanup();
    const log_dir = try log_tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(log_dir);

    var env_guard = try worker_log.EnvLogDirGuard.set(a, log_dir);
    defer env_guard.restore();

    var mock_sse: TestMockSushiSse = .{};
    try mock_sse.start();
    defer mock_sse.shutdown();
    const sushi_url = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}", .{mock_sse.port});
    defer a.free(sushi_url);

    const srv = try HttpMcpServer.start(a, io, .{
        .listen_port = 0,
        .sushi_url = sushi_url,
        .auth_key = "log-secret",
        .mcp_root = root_real,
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
        const sp_body = "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_spawn\",\"arguments\":{\"name\":\"logbot\",\"prompt\":\"RUN_LOG_TOOL\",\"model\":\"mock\"}}}";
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
        try std.testing.expectEqualStrings("sample.txt", entries[0].object.get("summary").?.string);
        try std.testing.expectEqualStrings("tool_end", entries[1].object.get("kind").?.string);
    }
}

test "mcp_http_server: POST /board/workers/max-turns enforces auth/origin/root/method/bounds and updates live budget" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    // 1. Without `--mcp-root`, POST /board/workers/max-turns returns 403 Forbidden.
    {
        const srv_no_root = try HttpMcpServer.start(a, io, .{
            .listen_port = 0,
            .sushi_url = "http://127.0.0.1:1",
            .auth_key = "mt-key",
        });
        defer srv_no_root.stopAndDeinit();
        const p0 = srv_no_root.port();

        const b0 = "{\"worker\":\"w1\",\"delta\":32}";
        const r0 = try std.fmt.allocPrint(a, "POST /board/workers/max-turns HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer mt-key\r\nContent-Length: {d}\r\n\r\n{s}", .{ p0, b0.len, b0 });
        defer a.free(r0);
        const resp0 = try sendRawHttp(a, p0, r0);
        defer a.free(resp0);
        try std.testing.expect(std.mem.startsWith(u8, resp0, "HTTP/1.1 403 "));
    }

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_real = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_real);

    var mock_sse: TestMockSushiSse = .{};
    try mock_sse.start();
    defer mock_sse.shutdown();
    const sushi_url = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}", .{mock_sse.port});
    defer a.free(sushi_url);

    const srv = try HttpMcpServer.start(a, io, .{
        .listen_port = 0,
        .sushi_url = sushi_url,
        .auth_key = "mt-key",
        .mcp_root = root_real,
    });
    defer srv.stopAndDeinit();
    const p = srv.port();

    // 2. Security, method, validation & 404 checks.
    {
        const body = "{\"worker\":\"ghost\",\"delta\":32}";
        const r401 = try std.fmt.allocPrint(a, "POST /board/workers/max-turns HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nContent-Length: {d}\r\n\r\n{s}", .{ p, body.len, body });
        defer a.free(r401);
        const resp401 = try sendRawHttp(a, p, r401);
        defer a.free(resp401);
        try std.testing.expect(std.mem.startsWith(u8, resp401, "HTTP/1.1 401 "));

        const r403 = try std.fmt.allocPrint(a, "POST /board/workers/max-turns HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nOrigin: https://evil.example\r\nAuthorization: Bearer mt-key\r\nContent-Length: {d}\r\n\r\n{s}", .{ p, body.len, body });
        defer a.free(r403);
        const resp403 = try sendRawHttp(a, p, r403);
        defer a.free(resp403);
        try std.testing.expect(std.mem.startsWith(u8, resp403, "HTTP/1.1 403 "));

        const r405 = try std.fmt.allocPrint(a, "GET /board/workers/max-turns HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer mt-key\r\n\r\n", .{p});
        defer a.free(r405);
        const resp405 = try sendRawHttp(a, p, r405);
        defer a.free(resp405);
        try std.testing.expect(std.mem.startsWith(u8, resp405, "HTTP/1.1 405 "));

        for ([_][]const u8{
            "not-json",
            "{\"worker\":\"ghost\"}",
            "{\"worker\":\"ghost\",\"delta\":0}",
            "{\"worker\":\"ghost\",\"delta\":513}",
            "{\"worker\":\"ghost\",\"max_turns\":0}",
            "{\"worker\":\"ghost\",\"max_turns\":513}",
            "{\"worker\":\"ghost\",\"delta\":16,\"max_turns\":64}",
            "{\"worker\":\"ghost\",\"delta\":16,\"resume\":\"yes\"}",
        }) |bad| {
            const r400 = try std.fmt.allocPrint(a, "POST /board/workers/max-turns HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer mt-key\r\nContent-Length: {d}\r\n\r\n{s}", .{ p, bad.len, bad });
            defer a.free(r400);
            const resp400 = try sendRawHttp(a, p, r400);
            defer a.free(resp400);
            try std.testing.expect(std.mem.startsWith(u8, resp400, "HTTP/1.1 400 "));
        }

        const r404 = try std.fmt.allocPrint(a, "POST /board/workers/max-turns HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer mt-key\r\nContent-Length: {d}\r\n\r\n{s}", .{ p, body.len, body });
        defer a.free(r404);
        const resp404 = try sendRawHttp(a, p, r404);
        defer a.free(resp404);
        try std.testing.expect(std.mem.startsWith(u8, resp404, "HTTP/1.1 404 "));
    }

    // 3. Spawn worker, top-up live while running, then terminate and verify 409 Conflict.
    {
        const sp = "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_spawn\",\"arguments\":{\"name\":\"topper\",\"prompt\":\"STALL_FOREVER\",\"model\":\"mock\",\"max_turns\":16}}}";
        const r_sp = try std.fmt.allocPrint(a, "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer mt-key\r\nContent-Length: {d}\r\n\r\n{s}", .{ p, sp.len, sp });
        defer a.free(r_sp);
        const resp_sp = try sendRawHttp(a, p, r_sp);
        defer a.free(resp_sp);
        try std.testing.expect(std.mem.startsWith(u8, resp_sp, "HTTP/1.1 200 "));

        for (0..200) |_| {
            if (mock_sse.paused.load(.acquire)) break;
            std.Io.sleep(io, .fromMilliseconds(10), .awake) catch {};
        }
        try std.testing.expect(mock_sse.paused.load(.acquire));

        const up_b = "{\"worker\":\"topper\",\"delta\":32}";
        const r_up = try std.fmt.allocPrint(a, "POST /board/workers/max-turns HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer mt-key\r\nContent-Length: {d}\r\n\r\n{s}", .{ p, up_b.len, up_b });
        defer a.free(r_up);
        const resp_up = try sendRawHttp(a, p, r_up);
        defer a.free(resp_up);
        try std.testing.expect(std.mem.startsWith(u8, resp_up, "HTTP/1.1 200 "));
        try std.testing.expect(std.mem.indexOf(u8, resp_up, "\"turn_budget\":48") != null);
        try std.testing.expect(std.mem.indexOf(u8, resp_up, "\"max_turns\":48") != null);
        try std.testing.expect(std.mem.indexOf(u8, resp_up, "\"resumed\":false") != null);

        // Terminate, then verify 409 Conflict on exited worker.
        const term_b = "{\"worker_id\":\"topper\",\"terminate\":true}";
        const r_term = try std.fmt.allocPrint(a, "POST /board/workers/abort HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer mt-key\r\nContent-Length: {d}\r\n\r\n{s}", .{ p, term_b.len, term_b });
        defer a.free(r_term);
        const resp_term = try sendRawHttp(a, p, r_term);
        defer a.free(resp_term);
        try std.testing.expect(std.mem.startsWith(u8, resp_term, "HTTP/1.1 200 "));

        const r_409 = try std.fmt.allocPrint(a, "POST /board/workers/max-turns HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer mt-key\r\nContent-Length: {d}\r\n\r\n{s}", .{ p, up_b.len, up_b });
        defer a.free(r_409);
        const resp_409 = try sendRawHttp(a, p, r_409);
        defer a.free(resp_409);
        try std.testing.expect(std.mem.startsWith(u8, resp_409, "HTTP/1.1 409 "));
    }
}

test "mcp_http_server: ST-1 separates inbound admin/auth key from upstream api key across all 4 key combinations" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    // Empty strings normalize to null so an empty --admin-key never shadows --api-key.
    {
        const k = resolveServeKeys("INFER_KEY", "");
        try std.testing.expectEqualStrings("INFER_KEY", k.auth_key.?);
        try std.testing.expectEqualStrings("INFER_KEY", k.upstream_api_key.?);
        const k2 = resolveServeKeys("", "ADMIN_KEY");
        try std.testing.expectEqualStrings("ADMIN_KEY", k2.auth_key.?);
        try std.testing.expect(k2.upstream_api_key == null);
    }

    const Case = struct {
        api_key: ?[]const u8,
        admin_key: ?[]const u8,
        expect_no_auth: []const u8,
        expect_infer_auth: []const u8,
        expect_admin_auth: []const u8,
        expect_upstream: ?[]const u8,
    };
    const cases = [_]Case{
        // 1. Neither --api-key nor --admin-key: open loopback, no upstream key.
        .{
            .api_key = null,
            .admin_key = null,
            .expect_no_auth = "HTTP/1.1 200 ",
            .expect_infer_auth = "HTTP/1.1 200 ",
            .expect_admin_auth = "HTTP/1.1 200 ",
            .expect_upstream = null,
        },
        // 2. --api-key only: inbound requires INFER_KEY, upstream receives INFER_KEY.
        .{
            .api_key = "INFER_KEY",
            .admin_key = null,
            .expect_no_auth = "HTTP/1.1 401 ",
            .expect_infer_auth = "HTTP/1.1 200 ",
            .expect_admin_auth = "HTTP/1.1 401 ",
            .expect_upstream = "INFER_KEY",
        },
        // 3. --admin-key only: inbound requires ADMIN_KEY (no bypass!), upstream stays null (never leaks ADMIN_KEY).
        .{
            .api_key = null,
            .admin_key = "ADMIN_KEY",
            .expect_no_auth = "HTTP/1.1 401 ",
            .expect_infer_auth = "HTTP/1.1 401 ",
            .expect_admin_auth = "HTTP/1.1 200 ",
            .expect_upstream = null,
        },
        // 4. Split --api-key + --admin-key: inbound rejects INFER_KEY (401) and accepts ADMIN_KEY (200);
        //    upstream ServerCtx/WorkerPool receives only INFER_KEY (never ADMIN_KEY).
        .{
            .api_key = "INFER_KEY",
            .admin_key = "ADMIN_KEY",
            .expect_no_auth = "HTTP/1.1 401 ",
            .expect_infer_auth = "HTTP/1.1 401 ",
            .expect_admin_auth = "HTTP/1.1 200 ",
            .expect_upstream = "INFER_KEY",
        },
    };

    const ping_body = "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"ping\"}";
    for (cases) |c| {
        const keys = resolveServeKeys(c.api_key, c.admin_key);
        const srv = try HttpMcpServer.start(a, io, .{
            .listen_port = 0,
            .sushi_url = "http://127.0.0.1:1",
            .auth_key = keys.auth_key,
            .upstream_api_key = keys.upstream_api_key,
        });
        defer srv.stopAndDeinit();
        const p = srv.port();

        // Verify ServerCtx & WorkerPool received only upstream_api_key (never ADMIN_KEY).
        if (c.expect_upstream) |exp| {
            try std.testing.expectEqualStrings(exp, srv.ctx.api_key.?);
            try std.testing.expectEqualStrings(exp, srv.ctx.pool.api_key.?);
        } else {
            try std.testing.expect(srv.ctx.api_key == null);
            try std.testing.expect(srv.ctx.pool.api_key == null);
        }

        const Probe = struct { hdr: []const u8, expect: []const u8 };
        const probes = [_]Probe{
            .{ .hdr = "", .expect = c.expect_no_auth },
            .{ .hdr = "Authorization: Bearer INFER_KEY\r\n", .expect = c.expect_infer_auth },
            .{ .hdr = "Authorization: Bearer ADMIN_KEY\r\n", .expect = c.expect_admin_auth },
        };
        for (probes) |pr| {
            // Check POST /mcp
            const req_mcp = try std.fmt.allocPrint(
                a,
                "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\n{s}Content-Length: {d}\r\n\r\n{s}",
                .{ p, pr.hdr, ping_body.len, ping_body },
            );
            defer a.free(req_mcp);
            const resp_mcp = try sendRawHttp(a, p, req_mcp);
            defer a.free(resp_mcp);
            try std.testing.expect(std.mem.startsWith(u8, resp_mcp, pr.expect));

            // Check GET /board/messages
            const req_board = try std.fmt.allocPrint(
                a,
                "GET /board/messages HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\n{s}\r\n",
                .{ p, pr.hdr },
            );
            defer a.free(req_board);
            const resp_board = try sendRawHttp(a, p, req_board);
            defer a.free(resp_board);
            try std.testing.expect(std.mem.startsWith(u8, resp_board, pr.expect));
        }
    }
}
