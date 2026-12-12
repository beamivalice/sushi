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
pub const posix = std.posix;
const fast_model = @import("../fast_model.zig");
const http = @import("../http.zig");
const http_head = @import("../http_head.zig");
const json_text = @import("../text/json_text.zig");
const mcp_board = @import("board.zig");
const mcp_http = @import("http_client.zig");
const external_workers = @import("external_workers.zig");
const mcp_stdio = @import("stdio.zig");
const worker_log = @import("worker_log.zig");
const worker_pool = @import("worker_pool.zig");
const worker_types = @import("worker_types.zig");

/// Default suggested port when the user enables the HTTP MCP server (distinct from `sushi serve`'s 12345).
pub const DEFAULT_ENABLED_PORT: u16 = 12346;

pub const MAX_HEADER_BYTES: usize = 16 * 1024;
pub const MAX_BODY_BYTES: usize = 4 * 1024 * 1024;
pub const MAX_BOARD_POST_BYTES: usize = 64 * 1024;
pub const WEBUI_MAX_WAIT_MS: u64 = mcp_board.DEFAULT_WAIT_MS;
pub const MAX_CONCURRENT_HTTP_CALLS: usize = 64;

/// Live board spawn defaults read from `server.board.*` (or fallback defaults in standalone tests).
pub const BoardSpawnDefaults = struct {
    compact_threshold_pct: u8 = worker_types.DEFAULT_COMPACT_THRESHOLD_PCT,
    max_turns: u64 = worker_types.MAX_TURNS_PER_BURST,
    access_mode: worker_types.AccessMode = .read_only,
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

/// Optional host-server callbacks wired by `server.zig` once `ModelRegistry` is live (and cleared before
/// `ModelRegistry` teardown). Keeps `src/mcp/*` 100% MLX-free and host-testable.
pub const ServerHooks = struct {
    ctx: ?*anyopaque = null,
    resolve_fast_model: ?*const fn (ctx: ?*anyopaque, primary_model: []const u8, out_buf: []u8) ?[]const u8 = null,
    fast_model_status: ?*const fn (ctx: ?*anyopaque, cfg_buf: []u8, active_buf: []u8) fast_model.FastModelResolution = null,
    resolve_loaded_model: ?*const fn (ctx: ?*anyopaque, requested: ?[]const u8, out_id_buf: []u8) LoadedModelQuery = null,
    board_defaults: ?*const fn (ctx: ?*anyopaque) BoardSpawnDefaults = null,
};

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
    /// Optional workspace root (`--mcp-root`). When null, filesystem (`chat.files`) and `fleet`/`agent_*` tools stay disabled.
    mcp_root: ?[]const u8 = null,
    /// When true (`--mcp-legacy-tools`), advertise legacy 14-tool names in `tools/list` instead of the lean 2-tool (`board` + `fleet`) surface.
    legacy_tools: bool = false,
    /// Optional server-side registry/settings hooks (or attached later via `setServerHooks`).
    server_hooks: ServerHooks = .{},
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

    hooks_mu: std.Io.Mutex = .init,
    server_hooks: ServerHooks = .{},

    /// Provider-agnostic registry of out-of-process workers (see `external_workers.zig`).
    /// Initialized lazily in `start()` (also zero-value usable via `ensureExtRegistry`).
    ext_workers: external_workers.ExternalWorkerRegistry = undefined,
    ext_workers_inited: bool = false,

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

        const tools: []const mcp_stdio.ToolDef = if (cfg.legacy_tools)
            (if (has_root) &mcp_stdio.builtin_tools else mcp_stdio.direct_only_tools)
        else
            (if (has_root) &mcp_stdio.minimal_tools else mcp_stdio.minimal_direct_tools);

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
            .server_hooks = cfg.server_hooks,
            .ext_workers = external_workers.ExternalWorkerRegistry.init(allocator, io),
            .ext_workers_inited = true,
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

        // Attach in-process board hooks and fast-model compaction resolver for native Sushi workers.
        self.ctx.attachBoardHooks();
        self.ctx.pool.setFastModelResolver(.{
            .ctx = self,
            .resolveFn = fastModelResolverBridge,
        });

        self.accept_thread = try std.Thread.spawn(.{}, acceptLoop, .{self});
        return self;
    }

    /// Attaches live server hooks (fast-model resolver, loaded-model residency check, board defaults).
    pub fn setServerHooks(self: *HttpMcpServer, hooks: ServerHooks) void {
        self.hooks_mu.lockUncancelable(self.io);
        self.server_hooks = hooks;
        self.hooks_mu.unlock(self.io);
    }

    /// Clears live server hooks atomically before `ModelRegistry` teardown so no concurrent worker or
    /// HTTP request can dereference freed registry state.
    pub fn clearServerHooks(self: *HttpMcpServer) void {
        self.hooks_mu.lockUncancelable(self.io);
        self.server_hooks = .{};
        self.hooks_mu.unlock(self.io);
    }

    fn fastModelResolverBridge(raw_ctx: *anyopaque, primary_model: []const u8, out_buf: []u8) ?[]const u8 {
        const self: *HttpMcpServer = @ptrCast(@alignCast(raw_ctx));
        self.hooks_mu.lockUncancelable(self.io);
        defer self.hooks_mu.unlock(self.io);
        const f = self.server_hooks.resolve_fast_model orelse return null;
        return f(self.server_hooks.ctx, primary_model, out_buf);
    }

    fn snapshotFastModelStatus(self: *HttpMcpServer, cfg_buf: []u8, active_buf: []u8) fast_model.FastModelResolution {
        self.hooks_mu.lockUncancelable(self.io);
        defer self.hooks_mu.unlock(self.io);
        if (self.server_hooks.fast_model_status) |f| {
            return f(self.server_hooks.ctx, cfg_buf, active_buf);
        }
        return .{ .configured = null, .active = null, .mode = .default_primary };
    }

    fn snapshotBoardDefaults(self: *HttpMcpServer) BoardSpawnDefaults {
        self.hooks_mu.lockUncancelable(self.io);
        defer self.hooks_mu.unlock(self.io);
        if (self.server_hooks.board_defaults) |f| {
            return f(self.server_hooks.ctx);
        }
        return .{};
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

        if (self.ext_workers_inited) self.ext_workers.deinit();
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

    const ParsedBody = union(enum) {
        ok: struct {
            parsed: std.json.Parsed(std.json.Value),
            obj: std.json.ObjectMap,
        },
        err: BoardHttpResponse,
    };

    fn parseBoardJsonObject(allocator: std.mem.Allocator, body: []const u8, too_large_msg: []const u8) ParsedBody {
        if (body.len > MAX_BOARD_POST_BYTES) {
            return .{ .err = boardError(allocator, 413, "413 Payload Too Large", "invalid_request_error", too_large_msg) };
        }
        const parsed = std.json.parseFromSlice(std.json.Value, allocator, body, .{}) catch {
            return .{ .err = boardError(allocator, 400, "400 Bad Request", "invalid_request_error", "invalid JSON body") };
        };
        if (parsed.value != .object) {
            parsed.deinit();
            return .{ .err = boardError(allocator, 400, "400 Bad Request", "invalid_request_error", "body must be a JSON object") };
        }
        return .{ .ok = .{ .parsed = parsed, .obj = parsed.value.object } };
    }

    pub fn handleBoardPost(self: *HttpMcpServer, allocator: std.mem.Allocator, body: []const u8) BoardHttpResponse {
        var req = switch (parseBoardJsonObject(allocator, body, "payload exceeds 64 KiB limit")) {
            .ok => |p| p,
            .err => |resp| return resp,
        };
        defer req.parsed.deinit();
        const agent_v = req.obj.get("agent") orelse {
            return boardError(allocator, 400, "400 Bad Request", "invalid_request_error", "missing string field 'agent'");
        };
        const text_v = req.obj.get("text") orelse {
            return boardError(allocator, 400, "400 Bad Request", "invalid_request_error", "missing string field 'text'");
        };
        if (agent_v != .string or text_v != .string) {
            return boardError(allocator, 400, "400 Bad Request", "invalid_request_error", "'agent' and 'text' must be strings");
        }
        const mode = mcp_stdio.parseDeliveryOptions(req.obj) catch |err| return switch (err) {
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

    /// `GET /api/board/namer/suggest` (and `/board/namer/suggest`): non-consuming preview of the next
    /// `<adj>-<noun>-<seq>` worker name (does not advance the monotonic sequence counter).
    pub fn handleBoardNamerSuggest(self: *HttpMcpServer, allocator: std.mem.Allocator) BoardHttpResponse {
        const nm = self.ctx.pool.suggestName();
        const json = std.fmt.allocPrint(allocator, "{{\"name\":{f}}}", .{json_text.Str{ .s = nm.slice() }}) catch {
            return boardError(allocator, 500, "500 Internal Server Error", "server_error", "internal error");
        };
        return .{ .status_code = 200, .status_line = "200 OK", .body = json, .owned = true };
    }

    /// `GET /board/workers` (and `GET /api/board/workers`): enriched worker list plus
    /// `coordinator_online`, `fast_model`, and `workspace_root`.
    pub fn handleBoardWorkers(self: *HttpMcpServer, allocator: std.mem.Allocator) BoardHttpResponse {
        var cancel_slot: mcp_http.CancelSlot = .{};
        self.ctx.registerCall("http-board-workers", &cancel_slot) catch {
            return boardError(allocator, 500, "500 Internal Server Error", "server_error", "internal error");
        };
        defer self.ctx.unregisterCall(&cancel_slot);
        const raw = self.ctx.pool.status(null, 0, 10, &cancel_slot) catch {
            return boardError(allocator, 500, "500 Internal Server Error", "server_error", "internal error");
        };
        defer self.allocator.free(raw);
        var cfg_buf: [256]u8 = undefined;
        var active_buf: [256]u8 = undefined;
        const fm = self.snapshotFastModelStatus(&cfg_buf, &active_buf);
        const ws_root: ?[]const u8 = if (self.ctx.allow_files and self.root_owned.len > 0) self.root_owned else null;
        // Merge external rows into the SAME {"workers":[...]} list the WebUI renders.
        var merged_raw: []u8 = raw;
        var merged_owned: ?[]u8 = null;
        defer if (merged_owned) |m| self.allocator.free(m);
        if (self.ext_workers_inited and self.ext_workers.count() > 0) {
            var list: std.ArrayList(u8) = .empty;
            defer list.deinit(self.allocator);
            const trimmed = std.mem.trim(u8, raw, " \t\r\n");
            if (trimmed.len >= 2 and trimmed[0] == '{' and trimmed[trimmed.len - 1] == '}') {
                const inner = std.mem.trim(u8, trimmed[1 .. trimmed.len - 1], " \t\r\n");
                if (std.mem.indexOf(u8, inner, "\"workers\"")) |wp| {
                    if (std.mem.indexOfScalarPos(u8, inner, wp, '[')) |bp| {
                        if (findMatchingJsonArrayEnd(inner, bp)) |ep| {
                            (list.append(self.allocator, '{') catch return boardError(allocator, 500, "500 Internal Server Error", "server_error", "internal error"));
                            (list.appendSlice(self.allocator, inner[0 .. bp + 1]) catch return boardError(allocator, 500, "500 Internal Server Error", "server_error", "internal error"));
                            if (ep > bp + 1) (list.appendSlice(self.allocator, inner[bp + 1 .. ep]) catch return boardError(allocator, 500, "500 Internal Server Error", "server_error", "internal error"));
                            // External rows: leading-comma aware append (uses self.allocator).
                            (self.ext_workers.appendWorkersJson(&list) catch return boardError(allocator, 500, "500 Internal Server Error", "server_error", "internal error"));
                            (list.appendSlice(self.allocator, inner[ep..]) catch return boardError(allocator, 500, "500 Internal Server Error", "server_error", "internal error"));
                            (list.append(self.allocator, '}') catch return boardError(allocator, 500, "500 Internal Server Error", "server_error", "internal error"));
                        }
                    }
                }
            }
            if (list.items.len > 0) {
                merged_raw = list.toOwnedSlice(self.allocator) catch return boardError(allocator, 500, "500 Internal Server Error", "server_error", "internal error");
                merged_owned = merged_raw;
            }
        }
        const json = formatBoardWorkersEnvelope(
            allocator,
            merged_raw,
            self.ctx.board.isCoordinatorOnline(),
            fm,
            ws_root,
        ) catch {
            return boardError(allocator, 500, "500 Internal Server Error", "server_error", "internal error");
        };
        return .{ .status_code = 200, .status_line = "200 OK", .body = json, .owned = true };
    }

    fn resolveLoadedModelForSpawn(
        self: *HttpMcpServer,
        allocator: std.mem.Allocator,
        requested: ?[]const u8,
        out_id_buf: []u8,
        cancel_slot: *mcp_http.CancelSlot,
    ) LoadedModelQuery {
        // 1. Prefer direct in-process `ModelRegistry` hook when hosted inside `sushi serve`.
        {
            self.hooks_mu.lockUncancelable(self.io);
            defer self.hooks_mu.unlock(self.io);
            if (self.server_hooks.resolve_loaded_model) |f| {
                return f(self.server_hooks.ctx, requested, out_id_buf);
            }
        }
        // 2. Fallback: query `/v1/models` on `self.ctx.url` and verify `"loaded": true`.
        const resp = mcp_http.requestWithOptions(
            allocator,
            self.io,
            self.ctx.url,
            "GET",
            "/v1/models",
            null,
            "application/json",
            self.upstream_api_key_owned,
            &.{},
            cancel_slot,
            .{ .send_timeout_sec = 2, .recv_timeout_sec = 3, .max_response_bytes = 2 * 1024 * 1024 },
        ) catch return .no_model_loaded;
        defer resp.deinit(allocator);
        if (resp.status != 200) return .no_model_loaded;
        return parseLoadedModelQuery(allocator, resp.body, requested, out_id_buf);
    }

    fn extractBoardTarget(obj: std.json.ObjectMap) ?[]const u8 {
        for ([_][]const u8{ "target", "worker_id", "worker", "wid" }) |k| {
            if (obj.get(k)) |v| {
                if (v == .string and v.string.len > 0) return v.string;
            }
        }
        return null;
    }

    fn getOptBoardString(obj: std.json.ObjectMap, key: []const u8) error{InvalidType}!?[]const u8 {
        const v = obj.get(key) orelse return null;
        return switch (v) {
            .null => null,
            .string => |s| s,
            else => error.InvalidType,
        };
    }

    pub fn handleBoardWorkerSpawn(self: *HttpMcpServer, allocator: std.mem.Allocator, body: []const u8) BoardHttpResponse {
        if (!self.ctx.allow_files) {
            return boardError(allocator, 403, "403 Forbidden", "permission_error", "worker control requires --mcp-root");
        }
        var req = switch (parseBoardJsonObject(allocator, body, "payload exceeds 64 KiB limit")) {
            .ok => |p| p,
            .err => |resp| return resp,
        };
        defer req.parsed.deinit();
        const obj = req.obj;

        const prompt_v = obj.get("prompt") orelse {
            return boardError(allocator, 400, "400 Bad Request", "invalid_request_error", "missing string field 'prompt'");
        };
        if (prompt_v != .string or prompt_v.string.len == 0) {
            return boardError(allocator, 400, "400 Bad Request", "invalid_request_error", "'prompt' must be a non-empty string");
        }

        const name_opt = getOptBoardString(obj, "name") catch {
            return boardError(allocator, 400, "400 Bad Request", "invalid_request_error", "'name' must be a string");
        };
        const model_req_raw = getOptBoardString(obj, "model") catch {
            return boardError(allocator, 400, "400 Bad Request", "invalid_request_error", "'model' must be a string");
        };
        const model_req: ?[]const u8 = if (model_req_raw) |m| (if (std.mem.trim(u8, m, " \t\r\n").len > 0) std.mem.trim(u8, m, " \t\r\n") else null) else null;
        const cwd_opt = getOptBoardString(obj, "cwd") catch {
            return boardError(allocator, 400, "400 Bad Request", "invalid_request_error", "'cwd' must be a string");
        };
        const tools_opt = getOptBoardString(obj, "tools") catch {
            return boardError(allocator, 400, "400 Bad Request", "invalid_request_error", "'tools' must be a string");
        };
        const thinking_opt = getOptBoardString(obj, "thinking") catch {
            return boardError(allocator, 400, "400 Bad Request", "invalid_request_error", "'thinking' must be a string");
        };
        const sys_prompt_opt = getOptBoardString(obj, "system_prompt") catch {
            return boardError(allocator, 400, "400 Bad Request", "invalid_request_error", "'system_prompt' must be a string");
        };
        const append_sys_opt = getOptBoardString(obj, "append_system_prompt") catch {
            return boardError(allocator, 400, "400 Bad Request", "invalid_request_error", "'append_system_prompt' must be a string");
        };

        var worktree = false;
        if (obj.get("worktree")) |wv| {
            switch (wv) {
                .null => {},
                .bool => |b| worktree = b,
                else => return boardError(allocator, 400, "400 Bad Request", "invalid_request_error", "'worktree' must be a boolean"),
            }
        }

        const defaults = self.snapshotBoardDefaults();

        var preset: ?worker_pool.RolePreset = null;
        switch (mcp_stdio.parsePresetArg(obj)) {
            .ok => |p| preset = p,
            .err => |msg| return boardError(allocator, 400, "400 Bad Request", "invalid_request_error", msg),
        }

        var access_opt: ?worker_types.AccessMode = null;
        switch (mcp_stdio.parseAccessModeArg(obj)) {
            .ok => |m| access_opt = m,
            .err => |msg| return boardError(allocator, 400, "400 Bad Request", "invalid_request_error", msg),
        }
        const effective_access: worker_types.AccessMode = access_opt orelse
            if (preset) |p| p.defaultAccessMode() else defaults.access_mode;

        if (worktree and !effective_access.allowsWriteTools()) {
            return boardError(allocator, 400, "400 Bad Request", "invalid_request_error", "isolated git worktrees require full_access mode");
        }

        var max_turns: u64 = defaults.max_turns;
        switch (mcp_stdio.parseMaxTurnsArg(obj)) {
            .ok => |mt| if (mt) |v| {
                max_turns = v;
            },
            .err => |msg| return boardError(allocator, 400, "400 Bad Request", "invalid_request_error", msg),
        }

        var compact_pct: u8 = defaults.compact_threshold_pct;
        switch (mcp_stdio.parseCompactThresholdArg(obj)) {
            .ok => |cp| if (cp) |v| {
                compact_pct = v;
            },
            .err => |msg| return boardError(allocator, 400, "400 Bad Request", "invalid_request_error", msg),
        }

        var serr: std.ArrayList(u8) = .empty;
        defer serr.deinit(allocator);
        const sampling = mcp_stdio.parseSamplingParams(allocator, obj, &serr) catch {
            return boardError(allocator, 400, "400 Bad Request", "invalid_request_error", if (serr.items.len > 0) serr.items else "invalid sampling parameters");
        };

        var cancel_slot: mcp_http.CancelSlot = .{};
        self.ctx.registerCall("http-board-spawn", &cancel_slot) catch {
            return boardError(allocator, 500, "500 Internal Server Error", "server_error", "internal error");
        };
        defer self.ctx.unregisterCall(&cancel_slot);
        if (cancel_slot.isCancelled(self.io)) {
            return boardError(allocator, 503, "503 Service Unavailable", "server_error", "server shutting down");
        }
        var model_id_buf: [256]u8 = undefined;
        const resolved_model = switch (self.resolveLoadedModelForSpawn(allocator, model_req, &model_id_buf, &cancel_slot)) {
            .ok => |info| info,
            .no_model_loaded => {
                if (cancel_slot.isCancelled(self.io)) {
                    return boardError(allocator, 503, "503 Service Unavailable", "server_error", "server shutting down");
                }
                return boardError(allocator, 409, "409 Conflict", "no_model_loaded", "no model is currently loaded; load a model before spawning a worker");
            },
            .model_not_loaded => return boardError(allocator, 409, "409 Conflict", "model_not_loaded", "requested model is not currently loaded; load it first or select a loaded model"),
        };

        const raw = self.ctx.pool.spawn(.{
            .prompt = prompt_v.string,
            .name = name_opt,
            .cwd = cwd_opt,
            .model = resolved_model.id,
            .tools = tools_opt,
            .access_mode = effective_access,
            .preset = preset,
            .worktree = worktree,
            .thinking = thinking_opt,
            .system_prompt = sys_prompt_opt,
            .append_system_prompt = append_sys_opt,
            .sampling = sampling,
            .max_turns = max_turns,
            .max_context_tokens = resolved_model.max_context_tokens,
            .compact_threshold_pct = compact_pct,
            .post_initial_brief = true,
            .brief_sender = "user",
        }, &cancel_slot) catch |err| return switch (err) {
            error.EmptyPrompt => boardError(allocator, 400, "400 Bad Request", "invalid_request_error", "'prompt' must be a non-empty string"),
            error.InvalidWorkerName => boardError(allocator, 400, "400 Bad Request", "invalid_request_error", "invalid or reserved worker name"),
            error.InvalidMaxTurns => boardError(allocator, 400, "400 Bad Request", "invalid_request_error", "'max_turns' must be an integer in 1..256"),
            error.InvalidCompactThreshold => boardError(allocator, 400, "400 Bad Request", "invalid_request_error", "'compact_threshold_pct' must be 0 or an integer in 50..98"),
            error.WorktreeRequiresFullAccess => boardError(allocator, 400, "400 Bad Request", "invalid_request_error", "isolated git worktrees require full_access mode"),
            error.CwdOutsideWorkspace => boardError(allocator, 400, "400 Bad Request", "invalid_request_error", "'cwd' must stay inside the configured workspace root"),
            error.CwdNotDirectory => boardError(allocator, 400, "400 Bad Request", "invalid_request_error", "'cwd' is not an existing directory"),
            error.NotAGitRepository => boardError(allocator, 400, "400 Bad Request", "invalid_request_error", "isolated git worktrees require the workspace root to be a git repository"),
            error.GitNoCommits => boardError(allocator, 409, "409 Conflict", "conflict_error", "cannot create git worktree: repository has no commits yet"),
            error.WorktreeExists => boardError(allocator, 409, "409 Conflict", "conflict_error", "worktree path already exists for this worker name"),
            error.WorktreeCreateFailed => boardError(allocator, 500, "500 Internal Server Error", "server_error", "failed to create isolated git worktree"),
            error.DuplicateWorkerName => boardError(allocator, 409, "409 Conflict", "conflict_error", "a live worker with that name already exists"),
            error.TooManyWorkers => boardError(allocator, 409, "409 Conflict", "conflict_error", "worker pool is at capacity"),
            error.NameExhausted => boardError(allocator, 409, "409 Conflict", "conflict_error", "unable to allocate a unique worker name"),
            error.ShuttingDown, error.Cancelled => boardError(allocator, 503, "503 Service Unavailable", "server_error", "server shutting down"),
            else => boardError(allocator, 500, "500 Internal Server Error", "server_error", "worker spawn failed"),
        };
        defer self.allocator.free(raw);

        const dup = allocator.dupe(u8, raw) catch {
            return boardError(allocator, 500, "500 Internal Server Error", "server_error", "internal error");
        };
        return .{ .status_code = 200, .status_line = "200 OK", .body = dup, .owned = true };
    }

    pub fn handleBoardWorkerCompact(self: *HttpMcpServer, allocator: std.mem.Allocator, body: []const u8) BoardHttpResponse {
        if (!self.ctx.allow_files) {
            return boardError(allocator, 403, "403 Forbidden", "permission_error", "worker control requires --mcp-root");
        }
        var req = switch (parseBoardJsonObject(allocator, body, "payload too large")) {
            .ok => |p| p,
            .err => |resp| return resp,
        };
        defer req.parsed.deinit();
        const target = extractBoardTarget(req.obj) orelse {
            return boardError(allocator, 400, "400 Bad Request", "invalid_request_error", "missing non-empty string field 'worker_id' (or 'target')");
        };
        if (self.isExternalTarget(target)) {
            const ej = self.ensureExtRegistry().queueCommand(target, .compact, null) catch |err| return extErrorResponse(allocator, err);
            return self.forwardSelfOwnedJson(allocator, ej);
        }
        const raw = self.ctx.pool.compactWorker(target) catch |err| return switch (err) {
            error.WorkerNotFound => boardError(allocator, 404, "404 Not Found", "not_found_error", "worker not found"),
            error.WorkerNotRunning => boardError(allocator, 409, "409 Conflict", "conflict_error", "worker has exited"),
            else => boardError(allocator, 500, "500 Internal Server Error", "server_error", "worker compact failed"),
        };
        defer self.allocator.free(raw);
        const dup = allocator.dupe(u8, raw) catch {
            return boardError(allocator, 500, "500 Internal Server Error", "server_error", "internal error");
        };
        return .{ .status_code = 200, .status_line = "200 OK", .body = dup, .owned = true };
    }

    pub fn handleBoardWorkerPause(self: *HttpMcpServer, allocator: std.mem.Allocator, body: []const u8) BoardHttpResponse {
        if (!self.ctx.allow_files) {
            return boardError(allocator, 403, "403 Forbidden", "permission_error", "worker control requires --mcp-root");
        }
        var req = switch (parseBoardJsonObject(allocator, body, "payload too large")) {
            .ok => |p| p,
            .err => |resp| return resp,
        };
        defer req.parsed.deinit();
        const target = extractBoardTarget(req.obj) orelse {
            return boardError(allocator, 400, "400 Bad Request", "invalid_request_error", "missing non-empty string field 'worker_id' (or 'target')");
        };

        var do_resume = false;
        if (req.obj.get("resume")) |rv| {
            switch (rv) {
                .null => {},
                .bool => |b| do_resume = b,
                else => return boardError(allocator, 400, "400 Bad Request", "invalid_request_error", "'resume' must be a boolean"),
            }
        }
        if (req.obj.get("action")) |av| {
            switch (av) {
                .null => {},
                .string => |s| {
                    if (std.mem.eql(u8, s, "resume")) {
                        do_resume = true;
                    } else if (std.mem.eql(u8, s, "pause")) {
                        do_resume = false;
                    } else {
                        return boardError(allocator, 400, "400 Bad Request", "invalid_request_error", "'action' must be 'pause' or 'resume'");
                    }
                },
                else => return boardError(allocator, 400, "400 Bad Request", "invalid_request_error", "'action' must be 'pause' or 'resume'"),
            }
        }

        if (self.isExternalTarget(target)) {
            const kind: external_workers.CommandKind = if (do_resume) .resume_cmd else .pause;
            const ej = self.ensureExtRegistry().queueCommand(target, kind, null) catch |err| return extErrorResponse(allocator, err);
            return self.forwardSelfOwnedJson(allocator, ej);
        }
        const raw = (if (do_resume) self.ctx.pool.resumeWorker(target) else self.ctx.pool.pauseWorker(target)) catch |err| return switch (err) {
            error.WorkerNotFound => boardError(allocator, 404, "404 Not Found", "not_found_error", "worker not found"),
            error.WorkerNotRunning => boardError(allocator, 409, "409 Conflict", "conflict_error", "worker has exited"),
            error.WorkerNotPaused => boardError(allocator, 409, "409 Conflict", "conflict_error", "worker is not paused"),
            else => boardError(allocator, 500, "500 Internal Server Error", "server_error", "worker pause/resume failed"),
        };
        defer self.allocator.free(raw);
        const dup = allocator.dupe(u8, raw) catch {
            return boardError(allocator, 500, "500 Internal Server Error", "server_error", "internal error");
        };
        return .{ .status_code = 200, .status_line = "200 OK", .body = dup, .owned = true };
    }

    pub fn handleBoardWorkerResume(self: *HttpMcpServer, allocator: std.mem.Allocator, body: []const u8) BoardHttpResponse {
        if (!self.ctx.allow_files) {
            return boardError(allocator, 403, "403 Forbidden", "permission_error", "worker control requires --mcp-root");
        }
        var req = switch (parseBoardJsonObject(allocator, body, "payload too large")) {
            .ok => |p| p,
            .err => |resp| return resp,
        };
        defer req.parsed.deinit();
        const target = extractBoardTarget(req.obj) orelse {
            return boardError(allocator, 400, "400 Bad Request", "invalid_request_error", "missing non-empty string field 'worker_id' (or 'target')");
        };
        if (self.isExternalTarget(target)) {
            const ej = self.ensureExtRegistry().queueCommand(target, .resume_cmd, null) catch |err| return extErrorResponse(allocator, err);
            return self.forwardSelfOwnedJson(allocator, ej);
        }
        const raw = self.ctx.pool.resumeWorker(target) catch |err| return switch (err) {
            error.WorkerNotFound => boardError(allocator, 404, "404 Not Found", "not_found_error", "worker not found"),
            error.WorkerNotRunning => boardError(allocator, 409, "409 Conflict", "conflict_error", "worker has exited"),
            error.WorkerNotPaused => boardError(allocator, 409, "409 Conflict", "conflict_error", "worker is not paused"),
            else => boardError(allocator, 500, "500 Internal Server Error", "server_error", "worker resume failed"),
        };
        defer self.allocator.free(raw);
        const dup = allocator.dupe(u8, raw) catch {
            return boardError(allocator, 500, "500 Internal Server Error", "server_error", "internal error");
        };
        return .{ .status_code = 200, .status_line = "200 OK", .body = dup, .owned = true };
    }

    pub fn handleBoardWorkerAbortAll(self: *HttpMcpServer, allocator: std.mem.Allocator) BoardHttpResponse {
        if (!self.ctx.allow_files) {
            return boardError(allocator, 403, "403 Forbidden", "permission_error", "worker control requires --mcp-root");
        }
        const raw = self.ctx.pool.abortAll() catch {
            return boardError(allocator, 500, "500 Internal Server Error", "server_error", "abort-all failed");
        };
        defer self.allocator.free(raw);
        const ext_aborted: u64 = if (self.ext_workers_inited) self.ext_workers.abortAll() else 0;
        if (ext_aborted == 0) {
            const dup = allocator.dupe(u8, raw) catch {
                return boardError(allocator, 500, "500 Internal Server Error", "server_error", "internal error");
            };
            return .{ .status_code = 200, .status_line = "200 OK", .body = dup, .owned = true };
        }
        var nat_aborted: u64 = 0;
        if (std.json.parseFromSlice(std.json.Value, allocator, raw, .{})) |p| {
            defer p.deinit();
            if (p.value == .object) {
                if (extOptU64(p.value.object, "aborted")) |n| nat_aborted = n;
            }
        } else |_| {}
        const merged = std.fmt.allocPrint(allocator, "{{\"command\":\"abort_all\",\"aborted\":{d}}}", .{nat_aborted + ext_aborted}) catch {
            return boardError(allocator, 500, "500 Internal Server Error", "server_error", "internal error");
        };
        return .{ .status_code = 200, .status_line = "200 OK", .body = merged, .owned = true };
    }

    pub fn handleBoardWorkerDelete(self: *HttpMcpServer, allocator: std.mem.Allocator, body: []const u8) BoardHttpResponse {
        if (!self.ctx.allow_files) {
            return boardError(allocator, 403, "403 Forbidden", "permission_error", "worker control requires --mcp-root");
        }
        var req = switch (parseBoardJsonObject(allocator, body, "payload too large")) {
            .ok => |p| p,
            .err => |resp| return resp,
        };
        defer req.parsed.deinit();
        const target = extractBoardTarget(req.obj) orelse {
            return boardError(allocator, 400, "400 Bad Request", "invalid_request_error", "missing non-empty string field 'target' (or 'worker_id'/'wid')");
        };
        if (std.mem.eql(u8, target, "ended") and self.ext_workers_inited) {
            const raw_nat = self.ctx.pool.deleteWorker(target) catch |err| return switch (err) {
                error.WorkerNotFound => boardError(allocator, 404, "404 Not Found", "not_found_error", "worker not found"),
                error.WorkerStillActive => boardError(allocator, 409, "409 Conflict", "conflict_error", "cannot delete an active or paused worker; abort/terminate it first"),
                else => boardError(allocator, 500, "500 Internal Server Error", "server_error", "worker delete failed"),
            };
            defer self.allocator.free(raw_nat);
            const raw_ext = self.ext_workers.deleteEnded() catch |err| return extErrorResponse(allocator, err);
            defer self.allocator.free(raw_ext);
            var del_total: u64 = 0;
            var rem_total: u64 = 0;
            for ([_][]const u8{ raw_nat, raw_ext }) |part| {
                if (std.json.parseFromSlice(std.json.Value, allocator, part, .{})) |p| {
                    defer p.deinit();
                    if (p.value == .object) {
                        if (extOptU64(p.value.object, "deleted")) |d| del_total += d;
                        if (extOptU64(p.value.object, "remaining")) |r| rem_total += r;
                    }
                } else |_| {}
            }
            const merged = std.fmt.allocPrint(allocator, "{{\"command\":\"delete\",\"target\":\"ended\",\"deleted\":{d},\"remaining\":{d}}}", .{ del_total, rem_total }) catch {
                return boardError(allocator, 500, "500 Internal Server Error", "server_error", "internal error");
            };
            return .{ .status_code = 200, .status_line = "200 OK", .body = merged, .owned = true };
        }
        if (self.isExternalTarget(target)) {
            const ej = self.ensureExtRegistry().deleteWorker(target) catch |err| return extErrorResponse(allocator, err);
            return self.forwardSelfOwnedJson(allocator, ej);
        }
        const raw = self.ctx.pool.deleteWorker(target) catch |err| return switch (err) {
            error.WorkerNotFound => boardError(allocator, 404, "404 Not Found", "not_found_error", "worker not found"),
            error.WorkerStillActive => boardError(allocator, 409, "409 Conflict", "conflict_error", "cannot delete an active or paused worker; abort/terminate it first"),
            else => boardError(allocator, 500, "500 Internal Server Error", "server_error", "worker delete failed"),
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
        var req = switch (parseBoardJsonObject(allocator, body, "payload too large")) {
            .ok => |p| p,
            .err => |resp| return resp,
        };
        defer req.parsed.deinit();
        const wid_v = req.obj.get("worker_id") orelse {
            return boardError(allocator, 400, "400 Bad Request", "invalid_request_error", "missing string field 'worker_id'");
        };
        if (wid_v != .string or wid_v.string.len == 0) {
            return boardError(allocator, 400, "400 Bad Request", "invalid_request_error", "'worker_id' must be a non-empty string");
        }
        var terminate = false;
        if (req.obj.get("terminate")) |tv| {
            switch (tv) {
                .null => {},
                .bool => |b| terminate = b,
                else => return boardError(allocator, 400, "400 Bad Request", "invalid_request_error", "'terminate' must be a boolean"),
            }
        }

        if (self.isExternalTarget(wid_v.string)) {
            const ej = self.ensureExtRegistry().queueCommand(wid_v.string, .abort, null) catch |err| return extErrorResponse(allocator, err);
            return self.forwardSelfOwnedJson(allocator, ej);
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
        var req = switch (parseBoardJsonObject(allocator, body, "payload too large")) {
            .ok => |p| p,
            .err => |resp| return resp,
        };
        defer req.parsed.deinit();
        const obj = req.obj;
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

        if (self.isExternalTarget(worker_v.string)) {
            const ej = self.ensureExtRegistry().updateTurnBudget(worker_v.string, delta, max_turns, resume_if_idle) catch |err| return extErrorResponse(allocator, err);
            return self.forwardSelfOwnedJson(allocator, ej);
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

    /// Transfers a JSON slice allocated with `self.allocator` into `allocator` so
    /// `BoardHttpResponse.deinit(allocator)` always frees with the handler's allocator.
    fn forwardSelfOwnedJson(self: *HttpMcpServer, allocator: std.mem.Allocator, raw: []u8) BoardHttpResponse {
        defer self.allocator.free(raw);
        const dup = allocator.dupe(u8, raw) catch {
            return boardError(allocator, 500, "500 Internal Server Error", "server_error", "internal error");
        };
        return .{ .status_code = 200, .status_line = "200 OK", .body = dup, .owned = true };
    }

    /// Routes `target` to the external registry only when it owns the target:
    /// exact external `id` -> exact native `id` -> live native `name` ->
    /// live external `name` -> exited native `name` -> exited external `name`.
    /// A bare `ext-` prefix never hijacks routing by itself.
    fn isExternalTarget(self: *HttpMcpServer, target: []const u8) bool {
        if (!self.ext_workers_inited) return false;
        if (self.ext_workers.hasWorkerId(target)) return true;
        if (self.ctx.pool.findWorker(target)) |nw| {
            const is_id_match = std.mem.eql(u8, nw.id, target);
            nw.tel.mu.lockUncancelable(self.io);
            const nw_live = nw.tel.state != .exited;
            nw.tel.mu.unlock(self.io);
            nw.release();
            if (is_id_match or nw_live) return false;
            return self.ext_workers.hasLiveWorkerName(target);
        }
        return self.ext_workers.hasWorker(target);
    }

    fn ensureExtRegistry(self: *HttpMcpServer) *external_workers.ExternalWorkerRegistry {
        if (!self.ext_workers_inited) {
            self.ext_workers = external_workers.ExternalWorkerRegistry.init(self.allocator, self.io);
            self.ext_workers_inited = true;
        }
        return &self.ext_workers;
    }

    /// Accessor for tests/host wiring.
    pub fn extRegistry(self: *HttpMcpServer) *external_workers.ExternalWorkerRegistry {
        return self.ensureExtRegistry();
    }

    fn extErrorResponse(allocator: std.mem.Allocator, err: anyerror) BoardHttpResponse {
        return switch (err) {
            error.InvalidWorkerName => boardError(allocator, 400, "400 Bad Request", "invalid_request_error", "invalid worker name (need 1..32 lowercase [a-z0-9_-], not reserved)"),
            error.InvalidWorkerId => boardError(allocator, 400, "400 Bad Request", "invalid_request_error", "invalid worker id (need ext-<suffix>)"),
            error.InvalidWorkerState => boardError(allocator, 400, "400 Bad Request", "invalid_request_error", "'state' must be one of: running, idle, waiting, paused, exited, error"),
            error.InvalidTtl => boardError(allocator, 400, "400 Bad Request", "invalid_request_error", "'ttl_ms' must be a non-negative integer (0 disables expiry)"),
            error.InvalidAccessMode => boardError(allocator, 400, "400 Bad Request", "invalid_request_error", "'access_mode' must be 'read_only' or 'full_access'"),
            error.DuplicateWorkerName => boardError(allocator, 409, "409 Conflict", "conflict_error", "a live external worker with that name already exists"),
            error.DuplicateWorkerId => boardError(allocator, 409, "409 Conflict", "conflict_error", "a worker with that id already exists"),
            error.TooManyWorkers => boardError(allocator, 409, "409 Conflict", "conflict_error", "external worker registry is at capacity"),
            error.WorkerNotFound => boardError(allocator, 404, "404 Not Found", "not_found_error", "worker not found"),
            error.WorkerNotRunning => boardError(allocator, 409, "409 Conflict", "conflict_error", "worker has exited"),
            error.WorkerNotPaused => boardError(allocator, 409, "409 Conflict", "conflict_error", "worker is not paused"),
            error.WorkerStillActive => boardError(allocator, 409, "409 Conflict", "conflict_error", "cannot delete an active worker; abort/unregister it first"),
            error.EmptyMessage => boardError(allocator, 400, "400 Bad Request", "invalid_request_error", "'text' must be a non-empty string for steer commands"),
            error.CommandQueueFull => boardError(allocator, 409, "409 Conflict", "conflict_error", "external worker command queue is full"),
            error.InvalidTurnBudget => boardError(allocator, 400, "400 Bad Request", "invalid_request_error", "'max_turns' must be an integer in 1..512"),
            error.OutOfMemory => boardError(allocator, 500, "500 Internal Server Error", "server_error", "internal error"),
            else => boardError(allocator, 500, "500 Internal Server Error", "server_error", "internal error"),
        };
    }

    fn extOptStr(obj: std.json.ObjectMap, key: []const u8) ?[]const u8 {
        const v = obj.get(key) orelse return null;
        return if (v == .string) v.string else null;
    }

    fn extOptU64(obj: std.json.ObjectMap, key: []const u8) ?u64 {
        const v = obj.get(key) orelse return null;
        if (v == .integer and v.integer >= 0) return @intCast(v.integer);
        return null;
    }

    fn extOptI64(obj: std.json.ObjectMap, key: []const u8) ?i64 {
        const v = obj.get(key) orelse return null;
        return if (v == .integer) v.integer else null;
    }

    fn getOptBoardU64(obj: std.json.ObjectMap, key: []const u8) error{InvalidType}!?u64 {
        const v = obj.get(key) orelse return null;
        return switch (v) {
            .null => null,
            .integer => |n| std.math.cast(u64, n) orelse error.InvalidType,
            else => error.InvalidType,
        };
    }

    fn getOptBoardI64(obj: std.json.ObjectMap, key: []const u8) error{InvalidType}!?i64 {
        const v = obj.get(key) orelse return null;
        return switch (v) {
            .null => null,
            .integer => |n| n,
            else => error.InvalidType,
        };
    }

    /// `POST /api/board/workers/external/register` (and `/board/workers/external/register`).
    pub fn handleBoardWorkerExternalRegister(self: *HttpMcpServer, allocator: std.mem.Allocator, body: []const u8) BoardHttpResponse {
        if (!self.ctx.allow_files) {
            return boardError(allocator, 403, "403 Forbidden", "permission_error", "worker control requires --mcp-root");
        }
        var req = switch (parseBoardJsonObject(allocator, body, "payload too large")) {
            .ok => |p| p,
            .err => |resp| return resp,
        };
        defer req.parsed.deinit();
        const name_v = req.obj.get("name") orelse {
            return boardError(allocator, 400, "400 Bad Request", "invalid_request_error", "missing string field 'name'");
        };
        if (name_v != .string or name_v.string.len == 0) {
            return boardError(allocator, 400, "400 Bad Request", "invalid_request_error", "'name' must be a non-empty string");
        }
        const worker_id_opt = getOptBoardString(req.obj, "worker_id") catch {
            return boardError(allocator, 400, "400 Bad Request", "invalid_request_error", "'worker_id' must be a string");
        };
        const model_opt = getOptBoardString(req.obj, "model") catch {
            return boardError(allocator, 400, "400 Bad Request", "invalid_request_error", "'model' must be a string");
        };
        const access_opt = getOptBoardString(req.obj, "access_mode") catch {
            return boardError(allocator, 400, "400 Bad Request", "invalid_request_error", "'access_mode' must be a string");
        };
        const cwd_opt = getOptBoardString(req.obj, "cwd") catch {
            return boardError(allocator, 400, "400 Bad Request", "invalid_request_error", "'cwd' must be a string");
        };
        const cwd_rel_opt = getOptBoardString(req.obj, "cwd_rel") catch {
            return boardError(allocator, 400, "400 Bad Request", "invalid_request_error", "'cwd_rel' must be a string");
        };
        // Some external harnesses send `subdir` instead of `cwd_rel`.
        const subdir_opt = getOptBoardString(req.obj, "subdir") catch {
            return boardError(allocator, 400, "400 Bad Request", "invalid_request_error", "'subdir' must be a string");
        };
        const state_opt = getOptBoardString(req.obj, "state") catch {
            return boardError(allocator, 400, "400 Bad Request", "invalid_request_error", "'state' must be a string");
        };
        const max_ctx_opt = getOptBoardU64(req.obj, "max_context_tokens") catch {
            return boardError(allocator, 400, "400 Bad Request", "invalid_request_error", "'max_context_tokens' must be a non-negative integer");
        };
        const compact_pct_opt = getOptBoardU64(req.obj, "compact_threshold_pct") catch {
            return boardError(allocator, 400, "400 Bad Request", "invalid_request_error", "'compact_threshold_pct' must be a non-negative integer");
        };
        const max_turns_opt = getOptBoardU64(req.obj, "max_turns") catch {
            return boardError(allocator, 400, "400 Bad Request", "invalid_request_error", "'max_turns' must be an integer in 1..512");
        };
        const ttl_ms_opt = getOptBoardI64(req.obj, "ttl_ms") catch {
            return boardError(allocator, 400, "400 Bad Request", "invalid_request_error", "'ttl_ms' must be an integer");
        };
        const json = self.ensureExtRegistry().register(.{
            .name = name_v.string,
            .worker_id = worker_id_opt,
            .model = model_opt orelse "",
            .access_mode = access_opt orelse "full_access",
            .cwd = cwd_opt orelse "",
            .cwd_rel = cwd_rel_opt orelse "",
            .subdir = subdir_opt orelse "",
            .max_context_tokens = max_ctx_opt orelse worker_types.DEFAULT_MAX_CONTEXT_TOKENS,
            .compact_threshold_pct = blk: {
                const v = compact_pct_opt orelse worker_types.DEFAULT_COMPACT_THRESHOLD_PCT;
                break :blk @as(u8, @intCast(@min(v, 255)));
            },
            .max_turns = max_turns_opt orelse worker_types.MAX_TURNS_PER_BURST,
            .ttl_ms = ttl_ms_opt,
            .state = state_opt,
        }) catch |err| return extErrorResponse(allocator, err);
        return self.forwardSelfOwnedJson(allocator, json);
    }

    /// `POST /api/board/workers/external/{id}/heartbeat` (and `/board/...` form).
    pub fn handleBoardWorkerExternalHeartbeat(self: *HttpMcpServer, allocator: std.mem.Allocator, raw_worker_id: []const u8, body: []const u8) BoardHttpResponse {
        if (!self.ctx.allow_files) {
            return boardError(allocator, 403, "403 Forbidden", "permission_error", "worker control requires --mcp-root");
        }
        var wid_buf: [128]u8 = undefined;
        const wid_len = decodePercentInto(&wid_buf, raw_worker_id) catch {
            return boardError(allocator, 400, "400 Bad Request", "invalid_request_error", "invalid worker id");
        };
        const worker_id = wid_buf[0..wid_len];
        if (worker_id.len == 0) {
            return boardError(allocator, 400, "400 Bad Request", "invalid_request_error", "missing worker id");
        }
        var req = switch (parseBoardJsonObject(allocator, body, "payload too large")) {
            .ok => |p| p,
            .err => |resp| return resp,
        };
        defer req.parsed.deinit();
        const obj = req.obj;
        var input: external_workers.HeartbeatInput = .{
            .state = extOptStr(obj, "state"),
            .model = extOptStr(obj, "model"),
            .turns = extOptU64(obj, "turns"),
            .burst_turns = extOptU64(obj, "burst_turns"),
            .turn_budget = extOptU64(obj, "turn_budget"),
            .max_turns = extOptU64(obj, "max_turns"),
            .tool_calls = extOptU64(obj, "tool_calls"),
            .prompt_tokens = extOptU64(obj, "prompt_tokens"),
            .completion_tokens = extOptU64(obj, "completion_tokens"),
            .cached_tokens = extOptU64(obj, "cached_tokens"),
            .context_tokens = extOptU64(obj, "context_tokens"),
            .max_context_tokens = extOptU64(obj, "max_context_tokens"),
            .ctx_pct = blk: {
                const v = extOptU64(obj, "ctx_pct") orelse break :blk null;
                break :blk @as(u8, @intCast(@min(v, 255)));
            },
            .compact_threshold_pct = blk: {
                const v = extOptU64(obj, "compact_threshold_pct") orelse break :blk null;
                break :blk @as(u8, @intCast(@min(v, 255)));
            },
            .thinking_text = extOptStr(obj, "thinking_text"),
            .thinking_chars = extOptU64(obj, "thinking_chars"),
            .assistant_text = extOptStr(obj, "assistant_text"),
            .latest_assistant_text = extOptStr(obj, "latest_assistant_text"),
        };
        if (extOptU64(obj, "compactions")) |v| input.compactions = @intCast(@min(v, std.math.maxInt(u32)));
        if (extOptU64(obj, "active_sec")) |v| input.active_sec = v;
        if (extOptI64(obj, "exit_code")) |v| input.exit_code = @intCast(std.math.clamp(v, std.math.minInt(i32), std.math.maxInt(i32)));
        if (extOptI64(obj, "ttl_ms")) |v| input.ttl_ms = v;
        if (obj.get("compacting")) |v| if (v == .bool) {
            input.compacting = v.bool;
        };
        if (obj.get("active_tool")) |v| {
            input.has_active_tool = true;
            input.active_tool = if (v == .string) v.string else null;
        }
        if (obj.get("active_tool_args")) |v| {
            input.has_active_tool_args = true;
            input.active_tool_args = if (v == .string) v.string else null;
        }
        if (obj.get("last_error")) |v| {
            input.has_last_error = true;
            input.last_error = if (v == .string) v.string else null;
        }
        // Recent-event JSON objects, kept verbatim (validated + capped in the registry).
        var events_buf: [external_workers.MAX_RECENT_EVENTS][]const u8 = undefined;
        var events_owned: std.ArrayList([]u8) = .empty;
        defer {
            for (events_owned.items) |e| allocator.free(e);
            events_owned.deinit(allocator);
        }
        if (obj.get("recent_events")) |rv| {
            if (rv == .array) {
                var n: usize = 0;
                for (rv.array.items) |item| {
                    if (n >= external_workers.MAX_RECENT_EVENTS) break;
                    const text = std.json.Stringify.valueAlloc(allocator, item, .{}) catch continue;
                    events_owned.append(allocator, text) catch {
                        allocator.free(text);
                        continue;
                    };
                    events_buf[n] = events_owned.items[events_owned.items.len - 1];
                    n += 1;
                }
                input.events = events_buf[0..n];
            }
        }
        // Log entries: [{turn, category, kind, tool?, is_error?, duration_ms?, summary?, text?}]
        var logs_buf: [external_workers.MAX_LOGS_PER_HEARTBEAT]external_workers.LogInput = undefined;
        var logs_n: usize = 0;
        if (obj.get("logs")) |lv| {
            if (lv == .array) {
                for (lv.array.items) |item| {
                    if (logs_n >= external_workers.MAX_LOGS_PER_HEARTBEAT) break;
                    if (item != .object) continue;
                    const lo = item.object;
                    const cat = worker_log.parseCategoryFilter(extOptStr(lo, "category") orelse "lifecycle") catch continue;
                    const kind = extOptStr(lo, "kind") orelse extOptStr(lo, "type") orelse "event";
                    var li: external_workers.LogInput = .{
                        .turn = extOptU64(lo, "turn") orelse 0,
                        .category = cat orelse .lifecycle,
                        .kind = kind,
                        .tool = extOptStr(lo, "tool"),
                        .summary = extOptStr(lo, "summary"),
                        .text = extOptStr(lo, "text"),
                    };
                    if (lo.get("is_error")) |v| if (v == .bool) {
                        li.is_error = v.bool;
                    };
                    if (extOptI64(lo, "duration_ms")) |d| li.duration_ms = d;
                    logs_buf[logs_n] = li;
                    logs_n += 1;
                }
                input.logs = logs_buf[0..logs_n];
            }
        }
        const json = self.ensureExtRegistry().heartbeat(worker_id, input) catch |err| return extErrorResponse(allocator, err);
        return self.forwardSelfOwnedJson(allocator, json);
    }

    /// `DELETE /api/board/workers/external/{id}` (and `/board/...` form): atomic unregister + drop.
    pub fn handleBoardWorkerExternalDelete(self: *HttpMcpServer, allocator: std.mem.Allocator, raw_worker_id: []const u8, body: []const u8) BoardHttpResponse {
        _ = body;
        if (!self.ctx.allow_files) {
            return boardError(allocator, 403, "403 Forbidden", "permission_error", "worker control requires --mcp-root");
        }
        var wid_buf: [128]u8 = undefined;
        const wid_len = decodePercentInto(&wid_buf, raw_worker_id) catch {
            return boardError(allocator, 400, "400 Bad Request", "invalid_request_error", "invalid worker id");
        };
        const worker_id = wid_buf[0..wid_len];
        if (worker_id.len == 0) {
            return boardError(allocator, 400, "400 Bad Request", "invalid_request_error", "missing worker id");
        }
        const json = self.ensureExtRegistry().unregisterAndDelete(worker_id) catch |err| return extErrorResponse(allocator, err);
        return self.forwardSelfOwnedJson(allocator, json);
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
        if (self.isExternalTarget(wid)) {
            const cat = worker_log.parseCategoryFilter(q.category()) catch null;
            const ej = self.ensureExtRegistry().logJson(allocator, wid, cat, q.since, q.limit) catch |err| return extErrorResponse(allocator, err);
            return .{ .status_code = 200, .status_line = "200 OK", .body = ej, .owned = true };
        }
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

/// Finds the matching `]` closing the JSON array starting at `open_pos`, respecting
/// string literals and escape sequences so embedded `]` characters never mis-match.
fn findMatchingJsonArrayEnd(buf: []const u8, open_pos: usize) ?usize {
    if (open_pos >= buf.len or buf[open_pos] != '[') return null;
    var depth: usize = 0;
    var in_string = false;
    var escaped = false;
    var i = open_pos;
    while (i < buf.len) : (i += 1) {
        const c = buf[i];
        if (in_string) {
            if (escaped) {
                escaped = false;
            } else if (c == '\\') {
                escaped = true;
            } else if (c == '"') {
                in_string = false;
            }
            continue;
        }
        if (c == '"') {
            in_string = true;
        } else if (c == '[') {
            depth += 1;
        } else if (c == ']') {
            if (depth == 0) return null;
            depth -= 1;
            if (depth == 0) return i;
        }
    }
    return null;
}

/// Extracts `<id>` from `/board/workers/external/<id>/heartbeat`.
pub fn extractExternalHeartbeatId(path: []const u8) ?[]const u8 {
    const prefix = "/board/workers/external/";
    const suffix = "/heartbeat";
    if (!std.mem.startsWith(u8, path, prefix) or !std.mem.endsWith(u8, path, suffix)) return null;
    if (path.len <= prefix.len + suffix.len) return null;
    const id = path[prefix.len .. path.len - suffix.len];
    if (id.len == 0 or std.mem.indexOfScalar(u8, id, '/') != null) return null;
    return id;
}

/// Extracts `<id>` from `/board/workers/external/<id>` (DELETE + heartbeat share the prefix).
pub fn extractExternalWorkerId(path: []const u8) ?[]const u8 {
    const prefix = "/board/workers/external/";
    if (!std.mem.startsWith(u8, path, prefix)) return null;
    const id = path[prefix.len..];
    if (id.len == 0 or std.mem.indexOfScalar(u8, id, '/') != null) return null;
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
/// (`localhost[:port]` ASCII case-insensitive, `127.0.0.1[:port]`, or `[::1][:port]`).
pub fn isLoopbackHost(host_raw: []const u8) bool {
    const rest = std.mem.trim(u8, host_raw, " \t");
    if (rest.len == 0) return false;
    if (std.mem.indexOfAny(u8, rest, "/?#\\@ \t\r\n") != null) return false;
    if (std.mem.startsWith(u8, rest, "[::1]")) {
        const tail = rest["[::1]".len..];
        if (tail.len == 0) return true;
        if (tail[0] != ':') return false;
        return http_head.parseStrictPort(tail[1..]) != null;
    }
    const colon = std.mem.indexOfScalar(u8, rest, ':');
    const host = if (colon) |c| rest[0..c] else rest;
    if (!std.ascii.eqlIgnoreCase(host, "localhost") and !std.mem.eql(u8, host, "127.0.0.1")) return false;
    if (colon) |c| {
        if (http_head.parseStrictPort(rest[c + 1 ..]) == null) return false;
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

pub fn writeAllSock(fd: posix.socket_t, data: []const u8) void {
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

pub fn handleConnection(self: *HttpMcpServer, fd: posix.socket_t) void {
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
        const prev_len = raw.items.len;
        raw.appendSlice(a, rbuf[0..nu]) catch return;
        if (std.mem.indexOfPos(u8, raw.items, prev_len -| 3, "\r\n\r\n")) |sep| {
            if (sep > MAX_HEADER_BYTES) {
                sendSimpleResponse(fd, "431 Request Header Fields Too Large", "text/plain", "Headers too large");
                return;
            }
            header_end = sep;
        }
    }

    const sep = header_end.?;
    const head = raw.items[0 .. sep + 4];
    const parsed = http_head.parse(head) catch {
        sendSimpleResponse(fd, "400 Bad Request", "text/plain", "Bad request head");
        return;
    };
    const req_line = parsed.request_line;
    const method = req_line.method;
    const raw_target = req_line.target;
    const qpos = std.mem.indexOfScalar(u8, raw_target, '?') orelse raw_target.len;
    const path = raw_target[0..qpos];
    const query = if (qpos < raw_target.len) raw_target[qpos + 1 ..] else "";

    // 2. Security gates: Origin & Host DNS-rebinding checks + strict framing guard + optional Bearer auth.
    if (parsed.origin) |first_origin| {
        if (!parsed.origin_multi) {
            if (!isLoopbackOrigin(first_origin)) {
                sendSimpleResponse(fd, "403 Forbidden", "text/plain", "Forbidden non-loopback Origin");
                return;
            }
        } else {
            var origin_it = http_head.fields(head, "origin");
            while (origin_it.next()) |val| {
                // Validate EVERY Origin header immediately so a trailing loopback Origin cannot mask a malicious one.
                if (!isLoopbackOrigin(val)) {
                    sendSimpleResponse(fd, "403 Forbidden", "text/plain", "Forbidden non-loopback Origin");
                    return;
                }
            }
        }
    }
    if (parsed.host) |val| {
        // `http_head.parse` already rejected duplicate Host headers; validate the single Host against loopback.
        if (!isLoopbackHost(val)) {
            sendSimpleResponse(fd, "403 Forbidden", "text/plain", "Forbidden non-loopback Host");
            return;
        }
    }
    if (parsed.transfer_encoding_count > 0) {
        sendSimpleResponse(fd, "400 Bad Request", "text/plain", "Unsupported Transfer-Encoding or duplicate Content-Length");
        return;
    }
    var content_length: usize = 0;
    var has_content_length = false;
    if (parsed.content_length_first) |cl_val| {
        if (parsed.content_length_count > 1) {
            sendSimpleResponse(fd, "400 Bad Request", "text/plain", "Unsupported Transfer-Encoding or duplicate Content-Length");
            return;
        }
        content_length = http_head.digits(cl_val, 10) orelse {
            sendSimpleResponse(fd, "400 Bad Request", "text/plain", "Invalid Content-Length");
            return;
        };
        has_content_length = true;
    }
    if (self.auth_key_owned) |key| {
        if (parsed.authorization_multi or !bearerMatches(key, parsed.authorization)) {
            sendSimpleResponse(fd, "401 Unauthorized", "text/plain", "Unauthorized");
            return;
        }
    }

    // 3. Route dispatch: `POST /mcp` + loopback-guarded `/board/*` endpoints.
    const is_mcp = std.mem.eql(u8, path, "/mcp");
    const is_board_messages = std.mem.eql(u8, path, "/board/messages");
    const is_board_wait = std.mem.eql(u8, path, "/board/wait");
    const is_board_post = std.mem.eql(u8, path, "/board/post");
    const is_board_clear = std.mem.eql(u8, path, "/board/clear");
    const is_board_namer_suggest = std.mem.eql(u8, path, "/board/namer/suggest");
    const is_board_workers = std.mem.eql(u8, path, "/board/workers");
    const is_board_workers_spawn = std.mem.eql(u8, path, "/board/workers/spawn");
    const is_board_workers_compact = std.mem.eql(u8, path, "/board/workers/compact");
    const is_board_workers_pause = std.mem.eql(u8, path, "/board/workers/pause");
    const is_board_workers_resume = std.mem.eql(u8, path, "/board/workers/resume");
    const is_board_workers_abort = std.mem.eql(u8, path, "/board/workers/abort");
    const is_board_workers_abort_all = std.mem.eql(u8, path, "/board/workers/abort-all");
    const is_board_workers_delete = std.mem.eql(u8, path, "/board/workers/delete");
    const is_board_workers_max_turns = std.mem.eql(u8, path, "/board/workers/max-turns");
    var board_worker_log_id = extractWorkerLogId(path, "/board/workers/");
    // `/board/workers/external/<id>/log` belongs to the external item routes, not a native log lookup.
    if (board_worker_log_id != null and std.mem.startsWith(u8, board_worker_log_id.?, "external/")) board_worker_log_id = null;
    const is_board_ext_register = std.mem.eql(u8, path, "/board/workers/external/register");
    const ext_heartbeat_id = extractExternalHeartbeatId(path);
    const ext_worker_id = extractExternalWorkerId(path);

    if (!is_mcp and !is_board_messages and !is_board_wait and !is_board_post and !is_board_clear and
        !is_board_namer_suggest and !is_board_workers and !is_board_workers_spawn and !is_board_workers_compact and
        !is_board_workers_pause and !is_board_workers_resume and !is_board_workers_abort and
        !is_board_workers_abort_all and !is_board_workers_delete and !is_board_workers_max_turns and
        !is_board_ext_register and ext_heartbeat_id == null and ext_worker_id == null and
        board_worker_log_id == null)
    {
        sendSimpleResponse(fd, "404 Not Found", "text/plain", "Not Found (use POST /mcp or /board/*)");
        return;
    }

    // External-worker DELETE (no body): unregister + drop the row.
    if (ext_worker_id != null and ext_heartbeat_id == null and !is_board_ext_register and std.mem.eql(u8, method, "DELETE")) {
        const resp = self.handleBoardWorkerExternalDelete(a, ext_worker_id.?, "");
        defer resp.deinit(a);
        sendSimpleResponse(fd, resp.status_line, "application/json", resp.body);
        return;
    }

    if (is_board_messages or is_board_wait or is_board_namer_suggest or is_board_workers or board_worker_log_id != null) {
        if (!std.mem.eql(u8, method, "GET")) {
            sendSimpleResponse(fd, "405 Method Not Allowed", "text/plain", "Method Not Allowed (use GET)");
            return;
        }
        const resp = if (is_board_messages)
            self.handleBoardMessages(a, query)
        else if (is_board_wait)
            self.handleBoardWaitWithPeer(a, query, fd, mcp_board.MAX_WAIT_MS)
        else if (is_board_namer_suggest)
            self.handleBoardNamerSuggest(a)
        else if (board_worker_log_id) |wid|
            self.handleBoardWorkerLog(a, wid, query)
        else
            self.handleBoardWorkers(a);
        defer resp.deinit(a);
        sendSimpleResponse(fd, resp.status_line, "application/json", resp.body);
        return;
    }

    // `/board/workers/external/<id>` (item delete route) only allows DELETE (never fall through to POST /mcp).
    if (ext_worker_id != null and ext_heartbeat_id == null and !is_board_ext_register) {
        sendSimpleResponse(fd, "405 Method Not Allowed", "text/plain", "Method Not Allowed (use DELETE)");
        return;
    }

    // Remaining routes require POST.
    if (!std.mem.eql(u8, method, "POST")) {
        sendSimpleResponse(fd, "405 Method Not Allowed", "text/plain", "Method Not Allowed (use POST)");
        return;
    }
    if (is_board_clear or is_board_workers_abort_all) {
        if (has_content_length and content_length > MAX_BOARD_POST_BYTES) {
            const resp = HttpMcpServer.boardError(a, 413, "413 Payload Too Large", "invalid_request_error", "payload exceeds 64 KiB limit");
            defer resp.deinit(a);
            sendSimpleResponse(fd, resp.status_line, "application/json", resp.body);
            return;
        }
        const resp = if (is_board_clear) self.handleBoardClear(a) else self.handleBoardWorkerAbortAll(a);
        defer resp.deinit(a);
        sendSimpleResponse(fd, resp.status_line, "application/json", resp.body);
        return;
    }
    if (!has_content_length) {
        sendSimpleResponse(fd, "411 Length Required", "text/plain", "Content-Length required");
        return;
    }
    const is_board_small_post = is_board_post or is_board_workers_spawn or is_board_workers_compact or
        is_board_workers_pause or is_board_workers_resume or is_board_workers_abort or
        is_board_workers_delete or is_board_workers_max_turns or is_board_ext_register or ext_heartbeat_id != null;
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

    if (is_board_ext_register) {
        const resp = self.handleBoardWorkerExternalRegister(a, body);
        defer resp.deinit(a);
        sendSimpleResponse(fd, resp.status_line, "application/json", resp.body);
        return;
    }
    if (ext_heartbeat_id) |eid| {
        const resp = self.handleBoardWorkerExternalHeartbeat(a, eid, body);
        defer resp.deinit(a);
        sendSimpleResponse(fd, resp.status_line, "application/json", resp.body);
        return;
    }
    if (is_board_post) {
        const resp = self.handleBoardPost(a, body);
        defer resp.deinit(a);
        sendSimpleResponse(fd, resp.status_line, "application/json", resp.body);
        return;
    }
    if (is_board_workers_spawn) {
        const resp = self.handleBoardWorkerSpawn(a, body);
        defer resp.deinit(a);
        sendSimpleResponse(fd, resp.status_line, "application/json", resp.body);
        return;
    }
    if (is_board_workers_compact) {
        const resp = self.handleBoardWorkerCompact(a, body);
        defer resp.deinit(a);
        sendSimpleResponse(fd, resp.status_line, "application/json", resp.body);
        return;
    }
    if (is_board_workers_pause) {
        const resp = self.handleBoardWorkerPause(a, body);
        defer resp.deinit(a);
        sendSimpleResponse(fd, resp.status_line, "application/json", resp.body);
        return;
    }
    if (is_board_workers_resume) {
        const resp = self.handleBoardWorkerResume(a, body);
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
    if (is_board_workers_delete) {
        const resp = self.handleBoardWorkerDelete(a, body);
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
pub fn spliceCoordinatorOnline(allocator: std.mem.Allocator, raw: []const u8, online: bool) ![]u8 {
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

/// Formats the enriched `GET /api/board/workers` envelope:
/// `{"coordinator_online":bool,"fast_model":{configured,active,mode},"workspace_root":str|null,"workers":[...]}`.
pub fn formatBoardWorkersEnvelope(
    allocator: std.mem.Allocator,
    raw_pool_json: []const u8,
    coordinator_online: bool,
    fm: fast_model.FastModelResolution,
    workspace_root: ?[]const u8,
) ![]u8 {
    var out: std.Io.Writer.Allocating = .init(allocator);
    errdefer out.deinit();
    const w = &out.writer;
    try w.print("{{\"coordinator_online\":{s},\"fast_model\":", .{if (coordinator_online) "true" else "false"});
    try fast_model.writeFastModelJson(w, fm);
    try w.writeAll(",\"workspace_root\":");
    if (workspace_root) |ws| {
        try w.print("{f}", .{json_text.Str{ .s = ws }});
    } else {
        try w.writeAll("null");
    }
    const trimmed = std.mem.trim(u8, raw_pool_json, " \t\r\n");
    if (trimmed.len >= 2 and trimmed[0] == '{' and trimmed[trimmed.len - 1] == '}') {
        const inner = std.mem.trim(u8, trimmed[1 .. trimmed.len - 1], " \t\r\n");
        if (inner.len > 0) {
            try w.writeByte(',');
            try w.writeAll(inner);
        }
    }
    try w.writeByte('}');
    return out.toOwnedSlice();
}

/// Validates loaded model residency from a `/v1/models` JSON response body.
pub fn parseLoadedModelQuery(
    allocator: std.mem.Allocator,
    body: []const u8,
    requested: ?[]const u8,
    out_id_buf: []u8,
) LoadedModelQuery {
    var parsed = std.json.parseFromSlice(std.json.Value, allocator, body, .{}) catch return .no_model_loaded;
    defer parsed.deinit();
    return extractLoadedModelFromJson(parsed.value, requested, out_id_buf);
}

fn extractLoadedModelFromJson(val: std.json.Value, requested: ?[]const u8, out_id_buf: []u8) LoadedModelQuery {
    if (val != .object) return .no_model_loaded;
    const data = val.object.get("data") orelse return .no_model_loaded;
    if (data != .array) return .no_model_loaded;

    var any_loaded = false;
    for (data.array.items) |item| {
        if (item != .object) continue;
        const id_v = item.object.get("id") orelse continue;
        if (id_v != .string or id_v.string.len == 0) continue;
        const loaded = if (item.object.get("loaded")) |lv| (lv == .bool and lv.bool) else false;
        if (!loaded) continue;
        any_loaded = true;
        if (requested) |req_id| {
            if (!std.mem.eql(u8, id_v.string, req_id)) continue;
        }
        if (id_v.string.len > out_id_buf.len) return .model_not_loaded;
        @memcpy(out_id_buf[0..id_v.string.len], id_v.string);
        var max_ctx: ?u64 = null;
        for ([_][]const u8{ "max_model_len", "context_length", "max_context_tokens" }) |k| {
            if (item.object.get(k)) |cv| {
                if (cv == .integer and cv.integer > 0) {
                    max_ctx = std.math.cast(u64, cv.integer);
                    break;
                }
            }
        }
        return .{ .ok = .{ .id = out_id_buf[0..id_v.string.len], .max_context_tokens = max_ctx } };
    }
    if (requested != null and any_loaded) return .model_not_loaded;
    return if (requested != null) .model_not_loaded else .no_model_loaded;
}
