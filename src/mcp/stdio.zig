//! `sushi mcp`: Generalized stdio JSON-RPC 2.0 MCP server (and shared JSON-RPC dispatcher for
//! the optional auto-OFF loopback HTTP MCP listener in `src/mcp/http_server.zig`).
//!
//! Architecture:
//! - Stdio NDJSON JSON-RPC 2.0 transport (`initialize`, `notifications/initialized`, `ping`,
//!   `tools/list`, `tools/call`, `notifications/cancelled`), zero GPU wake (`commandUsesGpu=false`).
//! - Extensible `ToolDef` registry + `Responder` sink so future tools (e.g. `image_to_svg`)
//!   plug into both stdio and HTTP transports with zero duplication.
//! - Direct Sushi server tools (`list_models`, `server_status`, `chat` with stateful `session_id`
//!   transcripts for prefix-cache reuse & workspace-confined `files` reads via `repl_tools.confinePath`).
//! - Built-in Sushi coding-agent worker pool tools (`agent_spawn`, `agent_steer`, `agent_follow_up`,
//!   `agent_status`, `agent_log`, `agent_abort`, `agent_set_max_turns`), with automatic worker shutdown on EOF/exit.
const std = @import("std");
const builtin = @import("builtin");
const posix = std.posix;
const http = @import("../http.zig");
const repl_tools = @import("../repl_tools.zig");
const json_text = @import("../text/json_text.zig");
const mcp_board = @import("board.zig");
const mcp_http = @import("http_client.zig");
const native_worker = @import("native_worker.zig");
const worker_pool = @import("worker_pool.zig");

pub const MAX_REQUEST_LINE_BYTES: usize = 4 * 1024 * 1024;
pub const MAX_ACTIVE_WORKERS: usize = 64;
pub const MAX_CHAT_FILE_BYTES: usize = 256 * 1024;
pub const MAX_CHAT_TOTAL_FILE_BYTES: usize = 1024 * 1024;
pub const MAX_CHAT_FILES: usize = 16;
pub const MAX_SESSIONS: usize = 64;
pub const MAX_SESSION_MESSAGES: usize = 256;

pub const McpOptions = struct {
    url: []const u8 = "http://127.0.0.1:12345",
    root: ?[]const u8 = null,
    api_key: ?[]const u8 = null,
};

pub const Responder = struct {
    ctx: *ServerCtx,
    id_json: []const u8,
    /// When non-null (HTTP MCP mode), writes the JSON-RPC response line into this buffer;
    /// when null (stdio MCP mode), writes an NDJSON line to `ctx.stdout_file` under `ctx.stdout_mu`.
    out_buf: ?*std.ArrayList(u8) = null,
    /// Optional tracker set to `true` once a response line is actually emitted.
    replied: ?*bool = null,

    pub fn emit(self: Responder, line: []const u8) void {
        if (self.out_buf) |buf| {
            buf.clearRetainingCapacity();
            buf.appendSlice(self.ctx.allocator, line) catch return;
            if (self.replied) |r| r.* = true;
        } else {
            self.ctx.writeLine(line);
            if (self.replied) |r| r.* = true;
        }
    }

    /// Zero-allocation fallback error line for stdio mode when heap formatting fails under OOM,
    /// so a JSON-RPC client waiting on `id_json` (of any length) never hangs indefinitely.
    pub fn sendFallbackInternalError(self: Responder) void {
        if (self.out_buf) |buf| {
            const msg = http.formatJsonRpcError(self.ctx.allocator, self.id_json, -32603, "Internal server error") catch return;
            defer self.ctx.allocator.free(msg);
            buf.clearRetainingCapacity();
            buf.appendSlice(self.ctx.allocator, msg) catch return;
            if (self.replied) |r| r.* = true;
        } else {
            self.ctx.writeJsonRpcErrorLine(self.id_json, -32603, "Internal server error");
            if (self.replied) |r| r.* = true;
        }
    }

    pub fn sendResult(self: Responder, result_json: []const u8) void {
        const msg = std.fmt.allocPrint(self.ctx.allocator, "{{\"jsonrpc\":\"2.0\",\"id\":{s},\"result\":{s}}}", .{ self.id_json, result_json }) catch return;
        defer self.ctx.allocator.free(msg);
        self.emit(msg);
    }

    pub fn sendError(self: Responder, code: i32, message: []const u8) void {
        const msg = http.formatJsonRpcError(self.ctx.allocator, self.id_json, code, message) catch return;
        defer self.ctx.allocator.free(msg);
        self.emit(msg);
    }

    pub fn sendToolText(self: Responder, text: []const u8, is_error: bool) void {
        const res = std.fmt.allocPrint(
            self.ctx.allocator,
            "{{\"content\":[{{\"type\":\"text\",\"text\":{f}}}],\"isError\":{s}}}",
            .{ json_text.Str{ .s = text }, if (is_error) "true" else "false" },
        ) catch return;
        defer self.ctx.allocator.free(res);
        self.sendResult(res);
    }
};

pub const ToolHandler = *const fn (*ServerCtx, Responder, ?std.json.ObjectMap, *mcp_http.CancelSlot) void;

pub const ToolDef = struct {
    name: []const u8,
    description: []const u8,
    input_schema_json: []const u8,
    handler: ToolHandler,
};

const ChatMessage = struct {
    role: []u8,
    content: []u8,

    fn deinit(self: ChatMessage, allocator: std.mem.Allocator) void {
        allocator.free(self.role);
        allocator.free(self.content);
    }
};

const ChatSession = struct {
    id: []u8,
    messages: std.ArrayList(ChatMessage) = .empty,

    fn deinit(self: *ChatSession, allocator: std.mem.Allocator) void {
        allocator.free(self.id);
        for (self.messages.items) |m| m.deinit(allocator);
        self.messages.deinit(allocator);
    }
};

const ActiveCall = struct {
    id_key: []u8,
    slot: *mcp_http.CancelSlot,
};

pub const ServerCtx = struct {
    allocator: std.mem.Allocator,
    io: std.Io,
    url: []const u8,
    root: []const u8,
    api_key: ?[]const u8,
    stdout_file: ?std.Io.File = null,
    tools: []const ToolDef,
    tools_list_json: []u8,
    /// When false (e.g. HTTP MCP without `--mcp-root`), `chat.files` is disabled to keep the server filesystem-blind.
    allow_files: bool = true,
    board: mcp_board.Board,
    pool: worker_pool.WorkerPool,

    stdout_mu: std.Io.Mutex = .init,
    calls_mu: std.Io.Mutex = .init,
    shutting_down: std.atomic.Value(bool) = .init(false),
    active_calls: std.ArrayList(ActiveCall) = .empty,
    workers_mu: std.Io.Mutex = .init,
    workers_done: std.Io.Condition = .init,
    active_workers: usize = 0,
    sessions_mu: std.Io.Mutex = .init,
    sessions: std.ArrayList(ChatSession) = .empty,

    pub fn init(
        allocator: std.mem.Allocator,
        io: std.Io,
        url: []const u8,
        root: []const u8,
        api_key: ?[]const u8,
        tools: []const ToolDef,
        allow_files: bool,
        stdout_file: ?std.Io.File,
    ) !ServerCtx {
        const tools_json = try formatToolsListJson(allocator, tools);
        errdefer allocator.free(tools_json);
        return .{
            .allocator = allocator,
            .io = io,
            .url = url,
            .root = root,
            .api_key = api_key,
            .stdout_file = stdout_file,
            .tools = tools,
            .tools_list_json = tools_json,
            .allow_files = allow_files,
            .board = mcp_board.Board.init(allocator, io),
            .pool = worker_pool.WorkerPool.init(allocator, io, url, root, api_key),
        };
    }

    pub fn deinit(self: *ServerCtx) void {
        self.cancelAll();
        self.board.shutdown();
        self.pool.shutdownAll();
        self.waitAllWorkers();
        self.board.deinit();
        self.pool.deinit();

        for (self.active_calls.items) |c| self.allocator.free(c.id_key);
        self.active_calls.deinit(self.allocator);

        for (self.sessions.items) |*s| s.deinit(self.allocator);
        self.sessions.deinit(self.allocator);

        self.allocator.free(self.tools_list_json);
    }

    fn tryWorkerEnter(self: *ServerCtx) bool {
        self.workers_mu.lockUncancelable(self.io);
        defer self.workers_mu.unlock(self.io);
        if (self.active_workers >= MAX_ACTIVE_WORKERS) return false;
        self.active_workers += 1;
        return true;
    }

    fn workerLeave(self: *ServerCtx) void {
        self.workers_mu.lockUncancelable(self.io);
        self.active_workers -= 1;
        const done = self.active_workers == 0;
        self.workers_mu.unlock(self.io);
        if (done) self.workers_done.broadcast(self.io);
    }

    fn waitAllWorkers(self: *ServerCtx) void {
        self.workers_mu.lockUncancelable(self.io);
        defer self.workers_mu.unlock(self.io);
        while (self.active_workers > 0) {
            self.workers_done.waitUncancelable(self.io, &self.workers_mu);
        }
    }

    pub fn writeLine(self: *ServerCtx, line: []const u8) void {
        const sf = self.stdout_file orelse return;
        self.stdout_mu.lockUncancelable(self.io);
        defer self.stdout_mu.unlock(self.io);
        var buf: [8192]u8 = undefined;
        var w = sf.writerStreaming(self.io, &buf);
        w.interface.writeAll(line) catch {};
        w.interface.writeByte('\n') catch {};
        w.interface.flush() catch {};
    }

    pub fn writeJsonRpcErrorLine(self: *ServerCtx, id_json: []const u8, code: i32, message: []const u8) void {
        const sf = self.stdout_file orelse return;
        self.stdout_mu.lockUncancelable(self.io);
        defer self.stdout_mu.unlock(self.io);
        var buf: [8192]u8 = undefined;
        var w = sf.writerStreaming(self.io, &buf);
        http.writeJsonRpcError(&w.interface, id_json, code, message) catch {};
        w.interface.writeByte('\n') catch {};
        w.interface.flush() catch {};
    }

    pub fn registerCall(self: *ServerCtx, id_key: []const u8, slot: *mcp_http.CancelSlot) !void {
        self.calls_mu.lockUncancelable(self.io);
        defer self.calls_mu.unlock(self.io);
        if (self.shutting_down.load(.acquire)) {
            slot.cancel(self.io);
        }
        const dup = try self.allocator.dupe(u8, id_key);
        errdefer self.allocator.free(dup);
        try self.active_calls.append(self.allocator, .{ .id_key = dup, .slot = slot });
    }

    /// Unregisters by exact `*CancelSlot` pointer so duplicate request IDs can never
    /// unlink another in-flight worker's slot and leave a dangling stack/heap pointer.
    pub fn unregisterCall(self: *ServerCtx, slot: *mcp_http.CancelSlot) void {
        self.calls_mu.lockUncancelable(self.io);
        defer self.calls_mu.unlock(self.io);
        for (self.active_calls.items, 0..) |c, i| {
            if (c.slot == slot) {
                self.allocator.free(c.id_key);
                _ = self.active_calls.swapRemove(i);
                return;
            }
        }
    }

    /// Cancels ALL active calls matching `id_key`.
    pub fn cancelCall(self: *ServerCtx, id_key: []const u8) void {
        self.calls_mu.lockUncancelable(self.io);
        defer self.calls_mu.unlock(self.io);
        for (self.active_calls.items) |c| {
            if (std.mem.eql(u8, c.id_key, id_key)) {
                c.slot.cancel(self.io);
            }
        }
    }

    pub fn cancelAll(self: *ServerCtx) void {
        self.calls_mu.lockUncancelable(self.io);
        defer self.calls_mu.unlock(self.io);
        self.shutting_down.store(true, .release);
        for (self.active_calls.items) |c| c.slot.cancel(self.io);
    }

    /// Attaches in-process board hooks to `self.pool` once `self` is pinned at its final address.
    pub fn attachBoardHooks(self: *ServerCtx) void {
        self.pool.setBoardHooks(.{
            .ctx = self,
            .postFn = serverCtxBoardPostHook,
            .readFn = serverCtxBoardReadHook,
            .unreadInfoFn = serverCtxBoardUnreadHook,
        });
    }

    fn serverCtxBoardPostHook(
        raw_ctx: *anyopaque,
        allocator: std.mem.Allocator,
        agent: []const u8,
        text: []const u8,
        mode: worker_pool.DeliveryMode,
    ) anyerror![]u8 {
        const self: *ServerCtx = @ptrCast(@alignCast(raw_ctx));
        return self.postToBoardWithMode(allocator, agent, text, mode);
    }

    fn serverCtxBoardReadHook(
        raw_ctx: *anyopaque,
        allocator: std.mem.Allocator,
        since: u64,
        limit: usize,
    ) anyerror![]u8 {
        const self: *ServerCtx = @ptrCast(@alignCast(raw_ctx));
        return self.board.readJson(allocator, since, limit);
    }

    fn serverCtxBoardUnreadHook(
        raw_ctx: *anyopaque,
        since_seq: u64,
        self_agent: []const u8,
    ) native_worker.UnreadInfo {
        const self: *ServerCtx = @ptrCast(@alignCast(raw_ctx));
        const info = self.board.unreadInfo(since_seq, self_agent);
        return .{ .head = info.head, .unread_from_others = info.unread_from_others, .clear_gen = info.clear_gen };
    }

    /// Posts a message to the centralized board and triggers mention delivery according to `mode`
    /// (`.auto`/`.steer`, `.follow_up`, or `.none`).
    ///
    /// Lock hierarchy: `board.post()` releases `board.mu` BEFORE returning, so `board.mu` and
    /// `pool.mu` are NEVER held simultaneously.
    pub fn postToBoardWithMode(
        self: *ServerCtx,
        allocator: std.mem.Allocator,
        agent: []const u8,
        text: []const u8,
        mode: worker_pool.DeliveryMode,
    ) ![]u8 {
        var res = try self.board.post(agent, text);
        defer res.deinit(self.allocator);
        const delivery = self.pool.deliverBoardNotificationWithMode(agent, res.seq, res.clear_gen, text, res.targets, res.mention_all, res.mention_only_actives, res.mention_only_idlers, mode);
        return std.fmt.allocPrint(
            allocator,
            "{{\"seq\":{d},\"head\":{d},\"ts_ms\":{d},\"steered\":{d},\"woken\":{d},\"queued\":{d},\"failed\":{d}}}",
            .{ res.seq, res.head, res.ts_ms, delivery.steered, delivery.woken, delivery.queued, delivery.failed },
        );
    }

    pub fn findTool(self: *const ServerCtx, name: []const u8) ?ToolDef {
        for (self.tools) |tool| {
            if (std.mem.eql(u8, tool.name, name)) return tool;
        }
        return null;
    }

    fn findSessionLocked(self: *ServerCtx, session_id: []const u8) ?*ChatSession {
        for (self.sessions.items) |*s| {
            if (std.mem.eql(u8, s.id, session_id)) return s;
        }
        return null;
    }

    fn snapshotSessionMessages(self: *ServerCtx, allocator: std.mem.Allocator, session_id: []const u8) !std.ArrayList(ChatMessage) {
        var out: std.ArrayList(ChatMessage) = .empty;
        errdefer {
            for (out.items) |m| m.deinit(allocator);
            out.deinit(allocator);
        }
        self.sessions_mu.lockUncancelable(self.io);
        defer self.sessions_mu.unlock(self.io);
        const sess = self.findSessionLocked(session_id) orelse return out;
        for (sess.messages.items) |m| {
            const role_c = try allocator.dupe(u8, m.role);
            errdefer allocator.free(role_c);
            const content_c = try allocator.dupe(u8, m.content);
            errdefer allocator.free(content_c);
            try out.append(allocator, .{ .role = role_c, .content = content_c });
        }
        return out;
    }

    fn commitSessionTurn(
        self: *ServerCtx,
        session_id: []const u8,
        added_messages: []const ChatMessage,
        assistant_reply: []const u8,
    ) !usize {
        const a = self.allocator;
        self.sessions_mu.lockUncancelable(self.io);
        defer self.sessions_mu.unlock(self.io);

        var sess = self.findSessionLocked(session_id);
        // Never partially commit a turn: if the whole turn (delta messages + assistant reply) does not
        // fit, refuse up front instead of silently dropping the tail at MAX_SESSION_MESSAGES.
        const needed = added_messages.len + 1;
        if (needed > MAX_SESSION_MESSAGES) return error.SessionFull;
        if (sess) |s| {
            if (s.messages.items.len + needed > MAX_SESSION_MESSAGES) return error.SessionFull;
        }

        // Stage all message copies and reserve target capacity before mutating `self.sessions`,
        // so any OOM rolls back cleanly with zero partial turns and zero premature session eviction.
        var staged: std.ArrayList(ChatMessage) = .empty;
        errdefer {
            for (staged.items) |m| m.deinit(a);
            staged.deinit(a);
        }
        try staged.ensureTotalCapacity(a, needed);
        for (added_messages) |m| {
            const rc = try a.dupe(u8, m.role);
            errdefer a.free(rc);
            const cc = try a.dupe(u8, m.content);
            staged.appendAssumeCapacity(.{ .role = rc, .content = cc });
        }
        {
            const rc = try a.dupe(u8, "assistant");
            errdefer a.free(rc);
            const cc = try a.dupe(u8, assistant_reply);
            staged.appendAssumeCapacity(.{ .role = rc, .content = cc });
        }

        if (sess == null) {
            const id_copy = try a.dupe(u8, session_id);
            errdefer a.free(id_copy);
            if (self.sessions.items.len < MAX_SESSIONS) {
                try self.sessions.ensureUnusedCapacity(a, 1);
            }
            var new_msgs: std.ArrayList(ChatMessage) = .empty;
            errdefer new_msgs.deinit(a);
            try new_msgs.ensureTotalCapacity(a, needed);
            if (self.sessions.items.len >= MAX_SESSIONS) {
                self.sessions.items[0].deinit(a);
                _ = self.sessions.orderedRemove(0);
            }
            self.sessions.appendAssumeCapacity(.{ .id = id_copy, .messages = new_msgs });
            sess = &self.sessions.items[self.sessions.items.len - 1];
        } else {
            try sess.?.messages.ensureUnusedCapacity(a, needed);
        }
        const s = sess.?;
        s.messages.appendSliceAssumeCapacity(staged.items);
        staged.deinit(a);
        return s.messages.items.len;
    }
};

// ── Extensible Tool Registry ────────────────────────────────────────────

pub const builtin_tools = [_]ToolDef{
    .{
        .name = "list_models",
        .description = "List models available on the connected Sushi server along with load state, capabilities, context length, and reasoning efforts.",
        .input_schema_json = "{\"type\":\"object\",\"properties\":{}}",
        .handler = handleListModels,
    },
    .{
        .name = "server_status",
        .description = "Query the connected Sushi server's /props and /metrics.json endpoints and return compact server status (tolerating disabled optional endpoints).",
        .input_schema_json = "{\"type\":\"object\",\"properties\":{}}",
        .handler = handleServerStatus,
    },
    .{
        .name = "chat",
        .description = "Run a chat completion against the connected Sushi server (/v1/chat/completions). Supports optional session_id for multi-turn KV prefix-cache reuse, optional workspace-confined files, reasoning_effort, and mid-flight cancellation.",
        .input_schema_json = "{\"type\":\"object\",\"properties\":{\"prompt\":{\"type\":\"string\",\"description\":\"User prompt text.\"},\"messages\":{\"type\":\"array\",\"description\":\"Optional explicit OpenAI chat messages array ({role, content}).\",\"items\":{\"type\":\"object\",\"required\":[\"role\",\"content\"],\"properties\":{\"role\":{\"type\":\"string\"},\"content\":{\"type\":\"string\"}}}},\"model\":{\"type\":\"string\",\"description\":\"Optional model id override.\"},\"system\":{\"type\":\"string\",\"description\":\"Optional system prompt (stored once on turn 1 when session_id is set).\"},\"temperature\":{\"type\":\"number\",\"minimum\":0,\"maximum\":2},\"max_tokens\":{\"type\":\"integer\",\"minimum\":1},\"reasoning_effort\":{\"type\":\"string\",\"description\":\"Optional reasoning effort (e.g. off, low, medium, high, xhigh, max).\"},\"session_id\":{\"type\":\"string\",\"description\":\"Optional session id to preserve in-memory message history for Sushi KV prefix-cache reuse.\"},\"files\":{\"type\":\"array\",\"description\":\"Optional list of workspace-relative file paths read safely under --root and prepended to the prompt.\",\"items\":{\"type\":\"string\"}}}}",
        .handler = handleChat,
    },
    .{
        .name = "board_post",
        .description = "Post a message to the centralized Sushi message board and optionally notify mentioned live agent workers (@name, @all, @only-actives = running workers only, or @only-idlers = idle workers only) via auto/steer, follow_up, or none.",
        .input_schema_json = "{\"type\":\"object\",\"required\":[\"agent\",\"text\"],\"properties\":{\"agent\":{\"type\":\"string\",\"description\":\"Sender agent identifier ([a-z0-9][a-z0-9_-]{0,31}, not 'all', 'only-actives', or 'only-idlers').\"},\"text\":{\"type\":\"string\",\"description\":\"Message body (up to 32 KiB; include @name, @all, @only-actives, or @only-idlers to notify other agents).\"},\"delivery\":{\"type\":\"string\",\"enum\":[\"auto\",\"steer\",\"follow_up\",\"none\"],\"default\":\"auto\",\"description\":\"Notification mode for mentioned workers: 'auto'/'steer' steers running and wakes idle, 'follow_up' queues without interrupting running and wakes idle, 'none' records silently without waking workers.\"},\"notify\":{\"type\":\"boolean\",\"default\":true,\"description\":\"Set false as shorthand for delivery='none' (record on board without steering or waking workers).\"}}}",
        .handler = handleBoardPost,
    },
    .{
        .name = "board_read",
        .description = "Read messages from the centralized Sushi message board with sequence number > since (oldest first).",
        .input_schema_json = "{\"type\":\"object\",\"properties\":{\"since\":{\"type\":\"integer\",\"minimum\":0,\"default\":0,\"description\":\"Return messages with seq > since.\"},\"limit\":{\"type\":\"integer\",\"minimum\":1,\"maximum\":100,\"default\":20,\"description\":\"Maximum messages to return (1..100).\"}}}",
        .handler = handleBoardRead,
    },
    .{
        .name = "board_wait",
        .description = "Long-poll the centralized Sushi message board at 0% CPU until a message after since arrives (optionally mentioning a target agent or @all), timeout expires, or the call is cancelled.",
        .input_schema_json = "{\"type\":\"object\",\"properties\":{\"since\":{\"type\":\"integer\",\"minimum\":0,\"default\":0,\"description\":\"Wait for messages with seq > since.\"},\"mention\":{\"type\":\"string\",\"description\":\"Optional target agent name (wakes on @<mention> or @all; @only-actives/@only-idlers group broadcasts never wake a named wait; omit to wake on any message).\"},\"limit\":{\"type\":\"integer\",\"minimum\":1,\"maximum\":100,\"default\":20,\"description\":\"Maximum messages to return (1..100).\"},\"timeout_ms\":{\"type\":\"integer\",\"minimum\":0,\"maximum\":30000,\"default\":30000,\"description\":\"Maximum wait duration in milliseconds (0..30000).\"}}}",
        .handler = handleBoardWait,
    },
    .{
        .name = "board_clear",
        .description = "Clear all messages from the centralized Sushi message board, reset sequence numbers to 0, and wake blocked board_wait listeners.",
        .input_schema_json = "{\"type\":\"object\",\"properties\":{}}",
        .handler = handleBoardClear,
    },
    .{
        .name = "agent_spawn",
        .description = "Spawn a built-in Sushi 6-tool native coding worker (read_file, edit_file, bash, grep, board_post, board_read in-process) pointed at the connected Sushi server.",
        .input_schema_json = "{\"type\":\"object\",\"required\":[\"prompt\"],\"properties\":{\"prompt\":{\"type\":\"string\",\"description\":\"Initial task prompt to send to the worker.\"},\"name\":{\"type\":\"string\",\"description\":\"Optional human-friendly worker name ([a-z0-9][a-z0-9_-]{0,31}, not 'all', 'only-actives', or 'only-idlers') used for @mentions and SUSHI_AGENT_NAME.\"},\"cwd\":{\"type\":\"string\",\"description\":\"Working directory inside the workspace root (defaults to --root).\"},\"model\":{\"type\":\"string\",\"description\":\"Optional Sushi model id (auto-discovers loaded model if omitted).\"},\"tools\":{\"type\":\"string\",\"description\":\"Optional comma-separated tool allowlist (e.g. 'read_file,edit_file,bash,grep,board_post,board_read'; 'grep' may also be named 'search').\"},\"thinking\":{\"type\":\"string\",\"description\":\"Optional thinking/reasoning effort level.\"},\"system_prompt\":{\"type\":\"string\",\"description\":\"Optional full system prompt override.\"},\"append_system_prompt\":{\"type\":\"string\",\"description\":\"Optional appended system prompt.\"},\"temperature\":{\"type\":\"number\",\"minimum\":0,\"maximum\":2,\"description\":\"Optional sampling temperature (0.0..2.0). Omitted = model default.\"},\"top_p\":{\"type\":\"number\",\"exclusiveMinimum\":0,\"maximum\":1,\"description\":\"Optional nucleus sampling probability (0.0 < top_p <= 1.0). Omitted = model default.\"},\"top_k\":{\"type\":\"integer\",\"minimum\":0,\"maximum\":10000,\"description\":\"Optional top-k sampling cutoff (0..10000). Omitted = model default.\"},\"min_p\":{\"type\":\"number\",\"minimum\":0,\"maximum\":1,\"description\":\"Optional min-p sampling floor (0.0..1.0). Omitted = model default.\"},\"max_tokens\":{\"type\":\"integer\",\"minimum\":1,\"maximum\":1000000,\"description\":\"Optional per-turn generation cap (1..1000000). Omitted = model default.\"},\"max_turns\":{\"type\":\"integer\",\"minimum\":1,\"maximum\":256,\"default\":96,\"description\":\"Optional per-burst turn budget (1..256, default 96). A soft wrap-up nudge fires at ~80% of the budget.\"}}}",
        .handler = handleAgentSpawn,
    },
    .{
        .name = "agent_steer",
        .description = "Send a live mid-turn steering message to a Sushi worker (optionally interrupting the active SSE stream or tool immediately when interrupt=true).",
        .input_schema_json = "{\"type\":\"object\",\"required\":[\"worker_id\",\"message\"],\"properties\":{\"worker_id\":{\"type\":\"string\"},\"message\":{\"type\":\"string\"},\"interrupt\":{\"type\":\"boolean\",\"default\":false,\"description\":\"If true and the worker is running, soft-abort its active turn/tool immediately before injecting the steer message.\"}}}",
        .handler = handleAgentSteer,
    },
    .{
        .name = "agent_follow_up",
        .description = "Send a follow-up prompt (starts immediately when idle or queues when busy) to a Sushi worker.",
        .input_schema_json = "{\"type\":\"object\",\"required\":[\"worker_id\",\"message\"],\"properties\":{\"worker_id\":{\"type\":\"string\"},\"message\":{\"type\":\"string\"}}}",
        .handler = handleAgentFollowUp,
    },
    .{
        .name = "agent_status",
        .description = "Inspect a Sushi worker's state (running/idle/exited/error), turn & tool counters, live streaming_text, recent events tail, and latest assistant text (or list all workers if worker_id is omitted).",
        .input_schema_json = "{\"type\":\"object\",\"properties\":{\"worker_id\":{\"type\":\"string\",\"description\":\"Worker id or name from agent_spawn (omit to list all workers).\"},\"wait_ms\":{\"type\":\"integer\",\"minimum\":0,\"maximum\":30000,\"description\":\"Optional wait up to 30000 ms for a running worker to finish its turn.\"},\"max_events\":{\"type\":\"integer\",\"minimum\":1,\"maximum\":64,\"default\":20,\"description\":\"Maximum recent events to include.\"}}}",
        .handler = handleAgentStatus,
    },
    .{
        .name = "agent_log",
        .description = "Inspect a worker's categorized action and thinking log (lifecycle, thinking, assistant, tool, board, usage) plus live in-progress streaming state, looked up by worker_id or name.",
        .input_schema_json = "{\"type\":\"object\",\"required\":[\"worker_id\"],\"properties\":{\"worker_id\":{\"type\":\"string\",\"description\":\"Worker id or name from agent_spawn.\"},\"category\":{\"type\":\"string\",\"enum\":[\"all\",\"lifecycle\",\"thinking\",\"assistant\",\"tool\",\"board\",\"usage\"],\"default\":\"all\",\"description\":\"Optional category filter.\"},\"since\":{\"type\":\"integer\",\"minimum\":0,\"default\":0,\"description\":\"Return log entries with seq > since.\"},\"limit\":{\"type\":\"integer\",\"minimum\":1,\"maximum\":512,\"default\":200,\"description\":\"Maximum entries to return (1..512).\"}}}",
        .handler = handleAgentLog,
    },
    .{
        .name = "agent_abort",
        .description = "Soft-abort a running Sushi worker's active turn, or permanently terminate and join the worker (terminate: true).",
        .input_schema_json = "{\"type\":\"object\",\"required\":[\"worker_id\"],\"properties\":{\"worker_id\":{\"type\":\"string\"},\"terminate\":{\"type\":\"boolean\",\"default\":false,\"description\":\"If true, permanently stop and join the worker thread.\"}}}",
        .handler = handleAgentAbort,
    },
    .{
        .name = "agent_set_max_turns",
        .description = "Live non-interrupting turn-budget adjustment for a Sushi worker: add turns via delta (1..512) or set explicit max_turns (1..512), optionally resuming an idle worker when resume=true.",
        .input_schema_json = "{\"type\":\"object\",\"required\":[\"worker\"],\"properties\":{\"worker\":{\"type\":\"string\",\"description\":\"Worker id or name from agent_spawn.\"},\"delta\":{\"type\":\"integer\",\"minimum\":1,\"maximum\":512,\"description\":\"Add this many turns to the active burst budget (mutually exclusive with max_turns).\"},\"max_turns\":{\"type\":\"integer\",\"minimum\":1,\"maximum\":512,\"description\":\"Set the per-burst turn budget directly (mutually exclusive with delta).\"},\"resume\":{\"type\":\"boolean\",\"default\":false,\"description\":\"If true and the worker is idle (e.g. reached max_turns), wake it with a continue prompt after updating the budget.\"}}}",
        .handler = handleAgentSetMaxTurns,
    },
};

/// Direct server-only subset (no filesystem/agent tools) used by HTTP MCP when `--mcp-root` is not set.
pub const direct_only_tools: []const ToolDef = builtin_tools[0..7];

pub fn formatToolsListJson(allocator: std.mem.Allocator, tools: []const ToolDef) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    try out.appendSlice(allocator, "{\"tools\":[");
    for (tools, 0..) |t, i| {
        if (i > 0) try out.append(allocator, ',');
        try out.print(
            allocator,
            "{{\"name\":{f},\"description\":{f},\"inputSchema\":{s}}}",
            .{ json_text.Str{ .s = t.name }, json_text.Str{ .s = t.description }, t.input_schema_json },
        );
    }
    try out.appendSlice(allocator, "]}");
    return out.toOwnedSlice(allocator);
}

// ── JSON-RPC Framing Helpers ────────────────────────────────────────────

fn formatJsonRpcId(allocator: std.mem.Allocator, val: ?std.json.Value) ![]u8 {
    const v = val orelse return try allocator.dupe(u8, "null");
    return switch (v) {
        .integer => |i| try std.fmt.allocPrint(allocator, "{d}", .{i}),
        .string => |s| try std.fmt.allocPrint(allocator, "{f}", .{json_text.Str{ .s = s }}),
        else => try allocator.dupe(u8, "null"),
    };
}

fn getOptString(args: std.json.ObjectMap, key: []const u8) ?[]const u8 {
    const v = args.get(key) orelse return null;
    return if (v == .string) v.string else null;
}

/// Ignores `SIGPIPE` so writing to a closed stdout/child pipe returns `EPIPE` instead of terminating the process.
pub fn ignoreSigpipe() void {
    const act: posix.Sigaction = .{
        .handler = .{ .handler = posix.SIG.IGN },
        .mask = posix.sigemptyset(),
        .flags = 0,
    };
    posix.sigaction(posix.SIG.PIPE, &act, null);
}

// ── Direct Sushi Server Tools ───────────────────────────────────────────

fn handleListModels(ctx: *ServerCtx, resp_out: Responder, _: ?std.json.ObjectMap, cancel_slot: *mcp_http.CancelSlot) void {
    const a = ctx.allocator;
    const resp = mcp_http.requestWithOptions(
        a,
        ctx.io,
        ctx.url,
        "GET",
        "/v1/models",
        null,
        "application/json",
        ctx.api_key,
        &.{},
        cancel_slot,
        .{ .send_timeout_sec = 5, .recv_timeout_sec = 15 },
    ) catch |err| {
        const msg = std.fmt.allocPrint(a, "Failed to query Sushi server /v1/models at {s}: {s}", .{ ctx.url, @errorName(err) }) catch return;
        defer a.free(msg);
        resp_out.sendToolText(msg, true);
        return;
    };
    defer resp.deinit(a);
    if (resp.status != 200) {
        const msg = std.fmt.allocPrint(a, "Sushi server /v1/models returned HTTP {d}: {s}", .{
            resp.status,
            resp.body[0..@min(resp.body.len, 512)],
        }) catch return;
        defer a.free(msg);
        resp_out.sendToolText(msg, true);
        return;
    }

    var parsed = std.json.parseFromSlice(std.json.Value, a, resp.body, .{}) catch {
        resp_out.sendToolText("Invalid /v1/models JSON from Sushi server", true);
        return;
    };
    defer parsed.deinit();

    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(a);
    out.print(a, "{{\"url\":{f},\"models\":[", .{json_text.Str{ .s = ctx.url }}) catch return;

    var count: usize = 0;
    if (parsed.value == .object) if (parsed.value.object.get("data")) |dv| if (dv == .array) {
        for (dv.array.items) |item| {
            if (item != .object) continue;
            const obj = item.object;
            const mid = if (obj.get("id")) |v| (if (v == .string) v.string else "") else "";
            const state = if (obj.get("state")) |v| (if (v == .string) v.string else "unknown") else "unknown";
            const loaded = if (obj.get("loaded")) |v| (v == .bool and v.bool) else false;
            const bytes_res: i64 = if (obj.get("bytes_resident")) |v| (if (v == .integer) v.integer else 0) else 0;
            const max_ctx: i64 = if (obj.get("max_model_len")) |v|
                (if (v == .integer) v.integer else 0)
            else if (obj.get("context_length")) |v|
                (if (v == .integer) v.integer else 0)
            else
                0;

            if (count > 0) out.append(a, ',') catch return;
            out.print(a, "{{\"id\":{f},\"loaded\":{s},\"state\":{f},\"bytes_resident\":{d}", .{
                json_text.Str{ .s = mid },
                if (loaded) "true" else "false",
                json_text.Str{ .s = state },
                bytes_res,
            }) catch return;
            if (max_ctx > 0) {
                out.print(a, ",\"max_model_len\":{d}", .{max_ctx}) catch return;
            }
            if (obj.get("capabilities")) |caps| if (caps == .array) {
                out.appendSlice(a, ",\"capabilities\":[") catch return;
                var ci: usize = 0;
                for (caps.array.items) |c| {
                    if (c != .string) continue;
                    if (ci > 0) out.append(a, ',') catch return;
                    out.print(a, "{f}", .{json_text.Str{ .s = c.string }}) catch return;
                    ci += 1;
                }
                out.append(a, ']') catch return;
            };
            if (obj.get("reasoning_efforts")) |effs| if (effs == .array) {
                out.appendSlice(a, ",\"reasoning_efforts\":[") catch return;
                var ei: usize = 0;
                for (effs.array.items) |e| {
                    if (e != .string) continue;
                    if (ei > 0) out.append(a, ',') catch return;
                    out.print(a, "{f}", .{json_text.Str{ .s = e.string }}) catch return;
                    ei += 1;
                }
                out.append(a, ']') catch return;
            };
            if (obj.get("default_reasoning_effort")) |def| if (def == .string) {
                out.print(a, ",\"default_reasoning_effort\":{f}", .{json_text.Str{ .s = def.string }}) catch return;
            };
            out.append(a, '}') catch return;
            count += 1;
        }
    };
    out.append(a, ']') catch return;

    // Best-effort `/props` enrichment (gracefully omitted if unavailable).
    if (!cancel_slot.isCancelled(ctx.io)) {
        if (mcp_http.requestWithOptions(
            a,
            ctx.io,
            ctx.url,
            "GET",
            "/props",
            null,
            "application/json",
            ctx.api_key,
            &.{},
            cancel_slot,
            .{ .send_timeout_sec = 2, .recv_timeout_sec = 5, .max_response_bytes = 1024 * 1024 },
        )) |pr| {
            defer pr.deinit(a);
            if (pr.status == 200) {
                var pp = std.json.parseFromSlice(std.json.Value, a, pr.body, .{}) catch null;
                if (pp) |*p| {
                    defer p.deinit();
                    if (p.value == .object) {
                        out.print(a, ",\"props\":{s}", .{std.mem.trim(u8, pr.body, " \t\r\n")}) catch return;
                    }
                }
            }
        } else |_| {}
    }

    out.append(a, '}') catch return;
    resp_out.sendToolText(out.items, false);
}

fn fetchJsonObjectOptional(
    allocator: std.mem.Allocator,
    io: std.Io,
    url: []const u8,
    path: []const u8,
    api_key: ?[]const u8,
    cancel_slot: *mcp_http.CancelSlot,
) !?[]u8 {
    const resp = mcp_http.requestWithOptions(
        allocator,
        io,
        url,
        "GET",
        path,
        null,
        "application/json",
        api_key,
        &.{},
        cancel_slot,
        .{ .send_timeout_sec = 3, .recv_timeout_sec = 10, .max_response_bytes = 2 * 1024 * 1024 },
    ) catch |err| switch (err) {
        error.Cancelled => return error.Cancelled,
        else => return error.Unreachable,
    };
    defer resp.deinit(allocator);
    if (resp.status != 200) return null;
    const trimmed = std.mem.trim(u8, resp.body, " \t\r\n");
    var parsed = std.json.parseFromSlice(std.json.Value, allocator, trimmed, .{}) catch return null;
    defer parsed.deinit();
    if (parsed.value != .object) return null;
    return try allocator.dupe(u8, trimmed);
}

fn handleServerStatus(ctx: *ServerCtx, resp_out: Responder, _: ?std.json.ObjectMap, cancel_slot: *mcp_http.CancelSlot) void {
    const a = ctx.allocator;
    var any_reachable = false;

    const props_json: ?[]u8 = if (fetchJsonObjectOptional(a, ctx.io, ctx.url, "/props", ctx.api_key, cancel_slot)) |opt| blk: {
        any_reachable = true;
        break :blk opt;
    } else |err| switch (err) {
        error.Cancelled => {
            resp_out.sendToolText("server_status cancelled", true);
            return;
        },
        else => null,
    };
    defer if (props_json) |p| a.free(p);

    const metrics_json: ?[]u8 = if (fetchJsonObjectOptional(a, ctx.io, ctx.url, "/metrics.json", ctx.api_key, cancel_slot)) |opt| blk: {
        any_reachable = true;
        break :blk opt;
    } else |err| switch (err) {
        error.Cancelled => {
            resp_out.sendToolText("server_status cancelled", true);
            return;
        },
        else => null,
    };
    defer if (metrics_json) |m| a.free(m);

    if (!any_reachable) {
        if (mcp_http.requestWithOptions(
            a,
            ctx.io,
            ctx.url,
            "GET",
            "/health",
            null,
            "application/json",
            ctx.api_key,
            &.{},
            cancel_slot,
            .{ .send_timeout_sec = 2, .recv_timeout_sec = 5, .max_response_bytes = 64 * 1024 },
        )) |hr| {
            defer hr.deinit(a);
            any_reachable = hr.status > 0;
        } else |_| {}
    }

    if (!any_reachable) {
        const msg = std.fmt.allocPrint(a, "Sushi server at {s} is unreachable", .{ctx.url}) catch return;
        defer a.free(msg);
        resp_out.sendToolText(msg, true);
        return;
    }

    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(a);
    out.print(a, "{{\"url\":{f},\"reachable\":true,\"props\":{s},\"metrics\":{s}}}", .{
        json_text.Str{ .s = ctx.url },
        props_json orelse "null",
        metrics_json orelse "null",
    }) catch return;
    resp_out.sendToolText(out.items, false);
}

fn readConfinedFilesBlock(
    allocator: std.mem.Allocator,
    io: std.Io,
    root: []const u8,
    files_val: std.json.Value,
    err_buf: *std.ArrayList(u8),
) ![]u8 {
    if (files_val != .array) {
        try err_buf.appendSlice(allocator, "'files' must be an array of workspace file paths");
        return error.InvalidFiles;
    }
    if (files_val.array.items.len > MAX_CHAT_FILES) {
        try err_buf.print(allocator, "Too many files in 'files' (max {d})", .{MAX_CHAT_FILES});
        return error.InvalidFiles;
    }
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    var total_bytes: usize = 0;

    for (files_val.array.items) |item| {
        if (item != .string or item.string.len == 0) {
            try err_buf.appendSlice(allocator, "Every entry in 'files' must be a non-empty string path");
            return error.InvalidFiles;
        }
        const user_path = item.string;
        const real_path = switch (repl_tools.confinePath(allocator, io, root, user_path) catch {
            try err_buf.print(allocator, "Failed to resolve file path '{s}'", .{user_path});
            return error.InvalidFiles;
        }) {
            .ok => |p| p,
            .refused => |msg| {
                try err_buf.print(allocator, "File '{s}' refused: {s}", .{ user_path, msg });
                return error.InvalidFiles;
            },
        };
        defer allocator.free(real_path);

        var f = native_worker.openRegularFile(io, real_path) catch |err| switch (err) {
            error.NotRegularFile => {
                try err_buf.print(allocator, "File '{s}' refused: not a regular file", .{user_path});
                return error.InvalidFiles;
            },
            else => {
                try err_buf.print(allocator, "Cannot open file '{s}': {s}", .{ user_path, @errorName(err) });
                return error.InvalidFiles;
            },
        };
        defer f.close(io);

        const remaining_total = MAX_CHAT_TOTAL_FILE_BYTES -| total_bytes;
        const read_cap = @min(MAX_CHAT_FILE_BYTES, remaining_total);
        if (read_cap == 0) {
            try err_buf.print(allocator, "Total attached files size exceeds {d} byte limit", .{MAX_CHAT_TOTAL_FILE_BYTES});
            return error.InvalidFiles;
        }

        var rbuf: [8192]u8 = undefined;
        var r = f.reader(io, &rbuf);
        const contents = r.interface.allocRemaining(allocator, .limited(read_cap)) catch |err| {
            try err_buf.print(allocator, "Cannot read file '{s}' (cap {d} bytes): {s}", .{ user_path, read_cap, @errorName(err) });
            return error.InvalidFiles;
        };
        defer allocator.free(contents);
        total_bytes += contents.len;

        try out.print(allocator, "<file path=\"{s}\">\n{s}\n</file>\n\n", .{ user_path, contents });
    }
    return out.toOwnedSlice(allocator);
}

fn handleChat(ctx: *ServerCtx, resp_out: Responder, args_opt: ?std.json.ObjectMap, cancel_slot: *mcp_http.CancelSlot) void {
    const a = ctx.allocator;
    const args = args_opt orelse {
        resp_out.sendToolText("Missing arguments object ('prompt' or 'messages' is required)", true);
        return;
    };

    const prompt_opt = getOptString(args, "prompt");
    const messages_val = args.get("messages");
    if (prompt_opt == null and messages_val == null) {
        resp_out.sendToolText("Either 'prompt' or 'messages' is required", true);
        return;
    }

    const session_id_opt: ?[]const u8 = if (getOptString(args, "session_id")) |sid|
        (if (sid.len > 0) sid else null)
    else
        null;
    const system_opt = getOptString(args, "system");
    const model_opt = getOptString(args, "model");
    const effort_opt = getOptString(args, "reasoning_effort");

    var temp_opt: ?f64 = null;
    if (args.get("temperature")) |tv| {
        const tf: ?f64 = switch (tv) {
            .float => |f| f,
            .integer => |i| @floatFromInt(i),
            else => null,
        };
        if (tf == null or !std.math.isFinite(tf.?) or tf.? < 0.0 or tf.? > 2.0) {
            resp_out.sendToolText("'temperature' must be a number between 0.0 and 2.0", true);
            return;
        }
        temp_opt = tf;
    }

    var max_tokens_opt: ?u32 = null;
    if (args.get("max_tokens")) |mv| {
        if (mv != .integer or mv.integer <= 0) {
            resp_out.sendToolText("'max_tokens' must be a positive integer", true);
            return;
        }
        max_tokens_opt = std.math.cast(u32, mv.integer) orelse {
            resp_out.sendToolText("'max_tokens' is out of range", true);
            return;
        };
    }

    // Read optional workspace-confined files (refused when `allow_files == false`, e.g. HTTP MCP without `--mcp-root`).
    var files_prefix: []u8 = &.{};
    defer if (files_prefix.len > 0) a.free(files_prefix);
    if (args.get("files")) |fv| {
        if (!ctx.allow_files) {
            resp_out.sendToolText("'files' is disabled on this MCP server (configure --mcp-root to enable confined workspace reads)", true);
            return;
        }
        var ferr: std.ArrayList(u8) = .empty;
        defer ferr.deinit(a);
        files_prefix = readConfinedFilesBlock(a, ctx.io, ctx.root, fv, &ferr) catch {
            resp_out.sendToolText(if (ferr.items.len > 0) ferr.items else "Failed to read attached files", true);
            return;
        };
    }

    // Load prior session messages (if stateful) and construct delta messages for this turn.
    var prior_msgs: std.ArrayList(ChatMessage) = if (session_id_opt) |sid|
        ctx.snapshotSessionMessages(a, sid) catch {
            resp_out.sendToolText("Failed to read session history", true);
            return;
        }
    else
        .empty;
    defer {
        for (prior_msgs.items) |m| m.deinit(a);
        prior_msgs.deinit(a);
    }

    var turn_msgs: std.ArrayList(ChatMessage) = .empty;
    defer {
        for (turn_msgs.items) |m| m.deinit(a);
        turn_msgs.deinit(a);
    }

    // Only prepend system prompt when there is no prior history so prefix cache remains immutable.
    if (prior_msgs.items.len == 0) {
        if (system_opt) |sys| if (sys.len > 0) {
            const rc = a.dupe(u8, "system") catch return;
            const cc = a.dupe(u8, sys) catch {
                a.free(rc);
                return;
            };
            turn_msgs.append(a, .{ .role = rc, .content = cc }) catch {
                a.free(rc);
                a.free(cc);
                return;
            };
        };
    }

    if (messages_val) |mv| {
        if (mv != .array) {
            resp_out.sendToolText("'messages' must be an array of {role, content} objects", true);
            return;
        }
        for (mv.array.items) |item| {
            if (item != .object) {
                resp_out.sendToolText("Each item in 'messages' must be an object", true);
                return;
            }
            const rv = item.object.get("role") orelse {
                resp_out.sendToolText("Each message must have string 'role' and 'content'", true);
                return;
            };
            const cv = item.object.get("content") orelse {
                resp_out.sendToolText("Each message must have string 'role' and 'content'", true);
                return;
            };
            if (rv != .string or cv != .string) {
                resp_out.sendToolText("Each message must have string 'role' and 'content'", true);
                return;
            }
            const rc = a.dupe(u8, rv.string) catch return;
            const cc = a.dupe(u8, cv.string) catch {
                a.free(rc);
                return;
            };
            turn_msgs.append(a, .{ .role = rc, .content = cc }) catch {
                a.free(rc);
                a.free(cc);
                return;
            };
        }
    }

    if (prompt_opt) |prompt| {
        const user_content = if (files_prefix.len > 0)
            std.fmt.allocPrint(a, "{s}{s}", .{ files_prefix, prompt }) catch return
        else
            a.dupe(u8, prompt) catch return;
        const rc = a.dupe(u8, "user") catch {
            a.free(user_content);
            return;
        };
        turn_msgs.append(a, .{ .role = rc, .content = user_content }) catch {
            a.free(rc);
            a.free(user_content);
            return;
        };
    } else if (files_prefix.len > 0) {
        const rc = a.dupe(u8, "user") catch return;
        const cc = a.dupe(u8, files_prefix) catch {
            a.free(rc);
            return;
        };
        turn_msgs.append(a, .{ .role = rc, .content = cc }) catch {
            a.free(rc);
            a.free(cc);
            return;
        };
    }

    // Reject empty message list cleanly (e.g. `messages: []` with no `prompt`).
    if (prior_msgs.items.len == 0 and turn_msgs.items.len == 0) {
        resp_out.sendToolText("At least one message or non-empty 'prompt' is required", true);
        return;
    }

    // Build `/v1/chat/completions` JSON payload.
    var req_body: std.ArrayList(u8) = .empty;
    defer req_body.deinit(a);
    req_body.appendSlice(a, "{\"stream\":false") catch return;
    if (model_opt) |m| if (m.len > 0) {
        req_body.print(a, ",\"model\":{f}", .{json_text.Str{ .s = m }}) catch return;
    };
    if (temp_opt) |t| {
        req_body.print(a, ",\"temperature\":{d:.4}", .{t}) catch return;
    }
    if (max_tokens_opt) |mt| {
        req_body.print(a, ",\"max_tokens\":{d}", .{mt}) catch return;
    }
    if (effort_opt) |ef| if (ef.len > 0) {
        req_body.print(a, ",\"reasoning_effort\":{f}", .{json_text.Str{ .s = ef }}) catch return;
    };
    req_body.appendSlice(a, ",\"messages\":[") catch return;
    var m_idx: usize = 0;
    for (prior_msgs.items) |m| {
        if (m_idx > 0) req_body.append(a, ',') catch return;
        req_body.print(a, "{{\"role\":{f},\"content\":{f}}}", .{
            json_text.Str{ .s = m.role },
            json_text.Str{ .s = m.content },
        }) catch return;
        m_idx += 1;
    }
    for (turn_msgs.items) |m| {
        if (m_idx > 0) req_body.append(a, ',') catch return;
        req_body.print(a, "{{\"role\":{f},\"content\":{f}}}", .{
            json_text.Str{ .s = m.role },
            json_text.Str{ .s = m.content },
        }) catch return;
        m_idx += 1;
    }
    req_body.appendSlice(a, "]}") catch return;

    const resp = mcp_http.request(
        a,
        ctx.io,
        ctx.url,
        "POST",
        "/v1/chat/completions",
        "application/json",
        "application/json",
        ctx.api_key,
        req_body.items,
        cancel_slot,
    ) catch |err| {
        const msg = std.fmt.allocPrint(a, "Sushi /v1/chat/completions failed ({s}): {s}", .{ ctx.url, @errorName(err) }) catch return;
        defer a.free(msg);
        resp_out.sendToolText(msg, true);
        return;
    };
    defer resp.deinit(a);

    if (resp.status != 200) {
        const msg = std.fmt.allocPrint(a, "Sushi /v1/chat/completions returned HTTP {d}: {s}", .{
            resp.status,
            resp.body[0..@min(resp.body.len, 1024)],
        }) catch return;
        defer a.free(msg);
        resp_out.sendToolText(msg, true);
        return;
    }

    var parsed = std.json.parseFromSlice(std.json.Value, a, resp.body, .{}) catch {
        resp_out.sendToolText("Invalid JSON response from /v1/chat/completions", true);
        return;
    };
    defer parsed.deinit();
    if (parsed.value != .object) {
        resp_out.sendToolText("Unexpected non-object response from /v1/chat/completions", true);
        return;
    }
    const root_obj = parsed.value.object;
    const choices_v = root_obj.get("choices") orelse {
        resp_out.sendToolText("Response missing 'choices'", true);
        return;
    };
    if (choices_v != .array or choices_v.array.items.len == 0 or choices_v.array.items[0] != .object) {
        resp_out.sendToolText("Response has empty or malformed 'choices'", true);
        return;
    }
    const ch0 = choices_v.array.items[0].object;
    const msg_obj = if (ch0.get("message")) |mv| (if (mv == .object) mv.object else null) else null;
    const content_str: []const u8 = if (msg_obj) |mo|
        (if (mo.get("content")) |cv| (if (cv == .string) cv.string else "") else "")
    else
        "";
    const reasoning_str: ?[]const u8 = if (msg_obj) |mo|
        (if (mo.get("reasoning_content")) |rv| (if (rv == .string and rv.string.len > 0) rv.string else null) else null)
    else
        null;
    const finish_reason: []const u8 = if (ch0.get("finish_reason")) |fv| (if (fv == .string) fv.string else "unknown") else "unknown";
    const resp_model: []const u8 = if (root_obj.get("model")) |mv| (if (mv == .string) mv.string else "") else "";

    var total_session_msgs: ?usize = null;
    var session_full = false;
    if (session_id_opt) |sid| {
        total_session_msgs = ctx.commitSessionTurn(sid, turn_msgs.items, content_str) catch |err| switch (err) {
            error.SessionFull => blk: {
                session_full = true;
                break :blk null;
            },
            else => null,
        };
    }

    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(a);
    out.print(a, "{{\"content\":{f},\"finish_reason\":{f}", .{
        json_text.Str{ .s = content_str },
        json_text.Str{ .s = finish_reason },
    }) catch return;
    if (resp_model.len > 0) {
        out.print(a, ",\"model\":{f}", .{json_text.Str{ .s = resp_model }}) catch return;
    }
    if (reasoning_str) |rs| {
        out.print(a, ",\"reasoning_content\":{f}", .{json_text.Str{ .s = rs }}) catch return;
    }
    if (root_obj.get("usage")) |uv| if (uv == .object) {
        const usage_json = std.json.Stringify.valueAlloc(a, uv, .{}) catch return;
        defer a.free(usage_json);
        out.print(a, ",\"usage\":{s}", .{usage_json}) catch return;
    };
    if (session_id_opt) |sid| {
        out.print(a, ",\"session_id\":{f}", .{json_text.Str{ .s = sid }}) catch return;
        if (total_session_msgs) |n| {
            out.print(a, ",\"message_count\":{d}", .{n}) catch return;
        }
        if (session_full) out.appendSlice(a, ",\"session_full\":true") catch return;
    }
    out.append(a, '}') catch return;
    resp_out.sendToolText(out.items, false);
}

// ── Centralized Message Board Tools ─────────────────────────────────────

pub fn parseDeliveryOptions(obj: std.json.ObjectMap) error{ InvalidDeliveryMode, InvalidNotifyFlag }!worker_pool.DeliveryMode {
    var mode: worker_pool.DeliveryMode = .auto;
    if (obj.get("delivery")) |dv| {
        switch (dv) {
            .null => {},
            .string => |s| {
                mode = worker_pool.DeliveryMode.parse(s) orelse return error.InvalidDeliveryMode;
            },
            else => return error.InvalidDeliveryMode,
        }
    }
    if (obj.get("notify")) |nv| {
        switch (nv) {
            .null => {},
            .bool => |b| {
                if (!b) mode = .none;
            },
            else => return error.InvalidNotifyFlag,
        }
    }
    return mode;
}

fn handleBoardPost(ctx: *ServerCtx, resp_out: Responder, args_opt: ?std.json.ObjectMap, _: *mcp_http.CancelSlot) void {
    const a = ctx.allocator;
    const args = args_opt orelse {
        resp_out.sendToolText("Missing arguments object ('agent' and 'text' are required)", true);
        return;
    };
    const agent = getOptString(args, "agent") orelse {
        resp_out.sendToolText("'agent' must be a string", true);
        return;
    };
    const text = getOptString(args, "text") orelse {
        resp_out.sendToolText("'text' must be a string", true);
        return;
    };
    const mode = parseDeliveryOptions(args) catch |err| {
        const msg = switch (err) {
            error.InvalidDeliveryMode => "'delivery' must be one of: auto, steer, follow_up, none",
            error.InvalidNotifyFlag => "'notify' must be a boolean",
        };
        resp_out.sendToolText(msg, true);
        return;
    };
    const res_json = ctx.postToBoardWithMode(a, agent, text, mode) catch |err| {
        const msg = std.fmt.allocPrint(a, "board_post failed: {s}", .{@errorName(err)}) catch return;
        defer a.free(msg);
        resp_out.sendToolText(msg, true);
        return;
    };
    defer a.free(res_json);
    resp_out.sendToolText(res_json, false);
}

fn handleBoardRead(ctx: *ServerCtx, resp_out: Responder, args_opt: ?std.json.ObjectMap, _: *mcp_http.CancelSlot) void {
    const a = ctx.allocator;
    var since: u64 = 0;
    var limit: usize = mcp_board.DEFAULT_READ_LIMIT;
    if (args_opt) |args| {
        if (args.get("since")) |sv| {
            if (sv != .integer) {
                resp_out.sendToolText("'since' must be a non-negative integer", true);
                return;
            }
            since = std.math.cast(u64, sv.integer) orelse {
                resp_out.sendToolText("'since' must be a non-negative integer", true);
                return;
            };
        }
        if (args.get("limit")) |lv| {
            if (lv != .integer or lv.integer <= 0) {
                resp_out.sendToolText("'limit' must be a positive integer", true);
                return;
            }
            limit = std.math.cast(usize, lv.integer) orelse mcp_board.MAX_READ_LIMIT;
        }
    }
    const res_json = ctx.board.readJson(a, since, limit) catch |err| {
        const msg = std.fmt.allocPrint(a, "board_read failed: {s}", .{@errorName(err)}) catch return;
        defer a.free(msg);
        resp_out.sendToolText(msg, true);
        return;
    };
    defer a.free(res_json);
    resp_out.sendToolText(res_json, false);
}

fn handleBoardWait(ctx: *ServerCtx, resp_out: Responder, args_opt: ?std.json.ObjectMap, cancel_slot: *mcp_http.CancelSlot) void {
    const a = ctx.allocator;
    var since: u64 = 0;
    var mention: ?[]const u8 = null;
    var limit: usize = mcp_board.DEFAULT_READ_LIMIT;
    var timeout_ms: u64 = mcp_board.DEFAULT_WAIT_MS;
    if (args_opt) |args| {
        if (args.get("since")) |sv| {
            if (sv != .integer) {
                resp_out.sendToolText("'since' must be a non-negative integer", true);
                return;
            }
            since = std.math.cast(u64, sv.integer) orelse {
                resp_out.sendToolText("'since' must be a non-negative integer", true);
                return;
            };
        }
        if (args.get("mention")) |mv| {
            switch (mv) {
                .string => |s| mention = s,
                .null => mention = null,
                else => {
                    resp_out.sendToolText("'mention' must be a string", true);
                    return;
                },
            }
        }
        if (args.get("limit")) |lv| {
            if (lv != .integer or lv.integer <= 0) {
                resp_out.sendToolText("'limit' must be a positive integer", true);
                return;
            }
            limit = std.math.cast(usize, lv.integer) orelse mcp_board.MAX_READ_LIMIT;
        }
        if (args.get("timeout_ms")) |tv| {
            if (tv != .integer) {
                resp_out.sendToolText("'timeout_ms' must be a non-negative integer", true);
                return;
            }
            const parsed = std.math.cast(u64, tv.integer) orelse {
                resp_out.sendToolText("'timeout_ms' must be a non-negative integer", true);
                return;
            };
            // MCP tool calls cap long-poll waits at 30s (HTTP `/board/wait` supports up to 300s).
            timeout_ms = @min(parsed, mcp_board.DEFAULT_WAIT_MS);
        }
    }
    const res_json = ctx.board.waitJson(a, since, mention, limit, timeout_ms, cancel_slot) catch |err| {
        const msg = std.fmt.allocPrint(a, "board_wait failed: {s}", .{@errorName(err)}) catch return;
        defer a.free(msg);
        resp_out.sendToolText(msg, true);
        return;
    };
    defer a.free(res_json);
    resp_out.sendToolText(res_json, false);
}

fn handleBoardClear(ctx: *ServerCtx, resp_out: Responder, _: ?std.json.ObjectMap, _: *mcp_http.CancelSlot) void {
    const a = ctx.allocator;
    const dropped = ctx.board.clear();
    const res_json = std.fmt.allocPrint(a, "{{\"cleared\":true,\"head\":0,\"dropped\":{d}}}", .{dropped}) catch return;
    defer a.free(res_json);
    resp_out.sendToolText(res_json, false);
}

// ── Built-in Sushi Coding Worker Pool Tools ─────────────────────────────

/// Parses one optional bounded float sampling field. `null` JSON values mean "unset".
fn parseSamplingFloat(
    allocator: std.mem.Allocator,
    err_buf: *std.ArrayList(u8),
    key: []const u8,
    v: std.json.Value,
    min: f32,
    max: f32,
    exclusive_min: bool,
) error{InvalidSampling}!?f32 {
    const raw: f64 = switch (v) {
        .null => return null,
        .float => |f| f,
        .integer => |i| @floatFromInt(i),
        else => {
            err_buf.print(allocator, "'{s}' must be a number", .{key}) catch {};
            return error.InvalidSampling;
        },
    };
    if (!std.math.isFinite(raw)) {
        err_buf.print(allocator, "'{s}' must be a finite number", .{key}) catch {};
        return error.InvalidSampling;
    }
    const in_range = if (exclusive_min) (raw > min and raw <= max) else (raw >= min and raw <= max);
    const val: f32 = if (in_range) @floatCast(raw) else 0;
    const f32_ok = in_range and std.math.isFinite(val) and (!exclusive_min or val > min);
    if (!f32_ok) {
        if (exclusive_min) {
            err_buf.print(allocator, "'{s}' must be greater than {d} and at most {d}", .{ key, min, max }) catch {};
        } else {
            err_buf.print(allocator, "'{s}' must be a number between {d} and {d}", .{ key, min, max }) catch {};
        }
        return error.InvalidSampling;
    }
    return val;
}

/// Parses one optional bounded integer sampling field. `null` JSON values mean "unset".
fn parseSamplingU32(
    allocator: std.mem.Allocator,
    err_buf: *std.ArrayList(u8),
    key: []const u8,
    v: std.json.Value,
    min: u32,
    max: u32,
) error{InvalidSampling}!?u32 {
    const raw: i64 = switch (v) {
        .null => return null,
        .integer => |i| i,
        else => {
            err_buf.print(allocator, "'{s}' must be an integer", .{key}) catch {};
            return error.InvalidSampling;
        },
    };
    if (raw < @as(i64, min) or raw > @as(i64, max)) {
        err_buf.print(allocator, "'{s}' must be an integer between {d} and {d}", .{ key, min, max }) catch {};
        return error.InvalidSampling;
    }
    return @intCast(raw);
}

/// Parses the optional `agent_spawn` sampling overrides, rejecting NaN/Inf, wrong types,
/// and out-of-range values with a precise message in `err_buf`.
fn parseSamplingParams(
    allocator: std.mem.Allocator,
    args: std.json.ObjectMap,
    err_buf: *std.ArrayList(u8),
) error{InvalidSampling}!native_worker.SamplingParams {
    var sp: native_worker.SamplingParams = .{};
    if (args.get("temperature")) |v| sp.temperature = try parseSamplingFloat(allocator, err_buf, "temperature", v, 0.0, 2.0, false);
    if (args.get("top_p")) |v| sp.top_p = try parseSamplingFloat(allocator, err_buf, "top_p", v, 0.0, 1.0, true);
    if (args.get("top_k")) |v| sp.top_k = try parseSamplingU32(allocator, err_buf, "top_k", v, 0, 10_000);
    if (args.get("min_p")) |v| sp.min_p = try parseSamplingFloat(allocator, err_buf, "min_p", v, 0.0, 1.0, false);
    if (args.get("max_tokens")) |v| sp.max_tokens = try parseSamplingU32(allocator, err_buf, "max_tokens", v, 1, 1_000_000);
    return sp;
}

const MaxTurnsParse = union(enum) {
    ok: ?u64,
    err: []const u8,
};

/// Parses the optional `agent_spawn` `max_turns` argument (`integer`, `1..256`, default `96`).
fn parseMaxTurnsArg(args: std.json.ObjectMap) MaxTurnsParse {
    const v = args.get("max_turns") orelse return .{ .ok = null };
    switch (v) {
        .null => return .{ .ok = null },
        .integer => |n| {
            const mt = std.math.cast(u64, n) orelse return .{ .err = "'max_turns' must be an integer in 1..256" };
            if (mt < native_worker.MIN_TURNS_PER_BURST or mt > native_worker.MAX_TURNS_LIMIT) {
                return .{ .err = "'max_turns' must be an integer in 1..256" };
            }
            return .{ .ok = mt };
        },
        else => return .{ .err = "'max_turns' must be an integer in 1..256" },
    }
}

fn handleAgentSpawn(ctx: *ServerCtx, resp_out: Responder, args_opt: ?std.json.ObjectMap, cancel_slot: *mcp_http.CancelSlot) void {
    const a = ctx.allocator;
    ctx.attachBoardHooks();
    const args = args_opt orelse {
        resp_out.sendToolText("Missing arguments object ('prompt' is required)", true);
        return;
    };
    const prompt = getOptString(args, "prompt") orelse {
        resp_out.sendToolText("'prompt' must be a non-empty string", true);
        return;
    };
    if (prompt.len == 0) {
        resp_out.sendToolText("'prompt' must be a non-empty string", true);
        return;
    }

    var serr: std.ArrayList(u8) = .empty;
    defer serr.deinit(a);
    const sampling = parseSamplingParams(a, args, &serr) catch {
        resp_out.sendToolText(if (serr.items.len > 0) serr.items else "Invalid sampling parameters", true);
        return;
    };

    var max_turns: ?u64 = null;
    switch (parseMaxTurnsArg(args)) {
        .ok => |mt| max_turns = mt,
        .err => |msg| {
            resp_out.sendToolText(msg, true);
            return;
        },
    }
    const res_json = ctx.pool.spawn(.{
        .prompt = prompt,
        .name = getOptString(args, "name"),
        .cwd = getOptString(args, "cwd"),
        .model = getOptString(args, "model"),
        .tools = getOptString(args, "tools"),
        .thinking = getOptString(args, "thinking"),
        .system_prompt = getOptString(args, "system_prompt"),
        .append_system_prompt = getOptString(args, "append_system_prompt"),
        .sampling = sampling,
        .max_turns = max_turns,
    }, cancel_slot) catch |err| {
        const msg = std.fmt.allocPrint(a, "agent_spawn failed: {s}", .{@errorName(err)}) catch return;
        defer a.free(msg);
        resp_out.sendToolText(msg, true);
        return;
    };
    defer a.free(res_json);
    resp_out.sendToolText(res_json, false);
}

fn handleAgentSteer(ctx: *ServerCtx, resp_out: Responder, args_opt: ?std.json.ObjectMap, _: *mcp_http.CancelSlot) void {
    const a = ctx.allocator;
    const args = args_opt orelse {
        resp_out.sendToolText("Missing arguments object ('worker_id' and 'message' are required)", true);
        return;
    };
    const wid = getOptString(args, "worker_id") orelse {
        resp_out.sendToolText("'worker_id' must be a string", true);
        return;
    };
    const message = getOptString(args, "message") orelse {
        resp_out.sendToolText("'message' must be a string", true);
        return;
    };
    var interrupt = false;
    if (args.get("interrupt")) |iv| {
        switch (iv) {
            .null => {},
            .bool => |b| interrupt = b,
            else => {
                resp_out.sendToolText("'interrupt' must be a boolean", true);
                return;
            },
        }
    }
    const res_json = ctx.pool.steer(wid, message, interrupt) catch |err| {
        const msg = std.fmt.allocPrint(a, "agent_steer failed: {s}", .{@errorName(err)}) catch return;
        defer a.free(msg);
        resp_out.sendToolText(msg, true);
        return;
    };
    defer a.free(res_json);
    resp_out.sendToolText(res_json, false);
}

fn handleAgentFollowUp(ctx: *ServerCtx, resp_out: Responder, args_opt: ?std.json.ObjectMap, _: *mcp_http.CancelSlot) void {
    const a = ctx.allocator;
    const args = args_opt orelse {
        resp_out.sendToolText("Missing arguments object ('worker_id' and 'message' are required)", true);
        return;
    };
    const wid = getOptString(args, "worker_id") orelse {
        resp_out.sendToolText("'worker_id' must be a string", true);
        return;
    };
    const message = getOptString(args, "message") orelse {
        resp_out.sendToolText("'message' must be a string", true);
        return;
    };
    const res_json = ctx.pool.followUp(wid, message) catch |err| {
        const msg = std.fmt.allocPrint(a, "agent_follow_up failed: {s}", .{@errorName(err)}) catch return;
        defer a.free(msg);
        resp_out.sendToolText(msg, true);
        return;
    };
    defer a.free(res_json);
    resp_out.sendToolText(res_json, false);
}

fn handleAgentStatus(ctx: *ServerCtx, resp_out: Responder, args_opt: ?std.json.ObjectMap, cancel_slot: *mcp_http.CancelSlot) void {
    const a = ctx.allocator;
    var wid: ?[]const u8 = null;
    var wait_ms: u64 = 0;
    var max_events: usize = 20;
    if (args_opt) |args| {
        if (args.get("worker_id")) |wv| {
            switch (wv) {
                .null => {},
                .string => |s| wid = s,
                else => {
                    resp_out.sendToolText("'worker_id' must be a string", true);
                    return;
                },
            }
        }
        if (args.get("wait_ms")) |wv| {
            switch (wv) {
                .null => {},
                .integer => |iv| {
                    const u = std.math.cast(u64, iv) orelse {
                        resp_out.sendToolText("'wait_ms' must be an integer between 0 and 30000", true);
                        return;
                    };
                    if (u > worker_pool.MAX_WAIT_MS) {
                        resp_out.sendToolText("'wait_ms' must be an integer between 0 and 30000", true);
                        return;
                    }
                    wait_ms = u;
                },
                else => {
                    resp_out.sendToolText("'wait_ms' must be an integer between 0 and 30000", true);
                    return;
                },
            }
        }
        if (args.get("max_events")) |mv| {
            switch (mv) {
                .null => {},
                .integer => |iv| {
                    if (iv < 1) {
                        resp_out.sendToolText("'max_events' must be an integer between 1 and 64", true);
                        return;
                    }
                    const u = std.math.cast(usize, iv) orelse {
                        resp_out.sendToolText("'max_events' must be an integer between 1 and 64", true);
                        return;
                    };
                    if (u > worker_pool.MAX_RECENT_EVENTS) {
                        resp_out.sendToolText("'max_events' must be an integer between 1 and 64", true);
                        return;
                    }
                    max_events = u;
                },
                else => {
                    resp_out.sendToolText("'max_events' must be an integer between 1 and 64", true);
                    return;
                },
            }
        }
    }

    const res_json = ctx.pool.status(wid, wait_ms, max_events, cancel_slot) catch |err| {
        const msg = std.fmt.allocPrint(a, "agent_status failed: {s}", .{@errorName(err)}) catch return;
        defer a.free(msg);
        resp_out.sendToolText(msg, true);
        return;
    };
    defer a.free(res_json);
    resp_out.sendToolText(res_json, false);
}

fn handleAgentLog(ctx: *ServerCtx, resp_out: Responder, args_opt: ?std.json.ObjectMap, _: *mcp_http.CancelSlot) void {
    const a = ctx.allocator;
    const args = args_opt orelse {
        resp_out.sendToolText("Missing arguments object ('worker_id' is required)", true);
        return;
    };
    const wid = getOptString(args, "worker_id") orelse {
        resp_out.sendToolText("'worker_id' must be a non-empty string", true);
        return;
    };
    if (wid.len == 0) {
        resp_out.sendToolText("'worker_id' must be a non-empty string", true);
        return;
    }

    var category_opt: ?[]const u8 = null;
    if (args.get("category")) |cv| {
        switch (cv) {
            .null => {},
            .string => |s| category_opt = s,
            else => {
                resp_out.sendToolText("'category' must be a string", true);
                return;
            },
        }
    }
    var since: u64 = 0;
    if (args.get("since")) |sv| {
        switch (sv) {
            .null => {},
            .integer => |iv| {
                since = std.math.cast(u64, iv) orelse {
                    resp_out.sendToolText("'since' must be a non-negative integer", true);
                    return;
                };
            },
            else => {
                resp_out.sendToolText("'since' must be a non-negative integer", true);
                return;
            },
        }
    }
    var limit_opt: ?usize = null;
    if (args.get("limit")) |lv| {
        switch (lv) {
            .null => {},
            .integer => |iv| {
                if (iv <= 0) {
                    resp_out.sendToolText("'limit' must be a positive integer", true);
                    return;
                }
                limit_opt = std.math.cast(usize, iv) orelse @import("worker_log.zig").MAX_LOG_ENTRIES;
            },
            else => {
                resp_out.sendToolText("'limit' must be a positive integer", true);
                return;
            },
        }
    }

    const res_json = ctx.pool.workerLog(a, wid, category_opt, since, limit_opt) catch |err| {
        const msg = std.fmt.allocPrint(a, "agent_log failed: {s}", .{@errorName(err)}) catch return;
        defer a.free(msg);
        resp_out.sendToolText(msg, true);
        return;
    };
    defer a.free(res_json);
    resp_out.sendToolText(res_json, false);
}

fn handleAgentAbort(ctx: *ServerCtx, resp_out: Responder, args_opt: ?std.json.ObjectMap, _: *mcp_http.CancelSlot) void {
    const a = ctx.allocator;
    const args = args_opt orelse {
        resp_out.sendToolText("Missing arguments object ('worker_id' is required)", true);
        return;
    };
    const wid = getOptString(args, "worker_id") orelse {
        resp_out.sendToolText("'worker_id' must be a string", true);
        return;
    };
    const terminate = if (args.get("terminate")) |tv| (tv == .bool and tv.bool) else false;
    const res_json = ctx.pool.abort(wid, terminate) catch |err| {
        const msg = std.fmt.allocPrint(a, "agent_abort failed: {s}", .{@errorName(err)}) catch return;
        defer a.free(msg);
        resp_out.sendToolText(msg, true);
        return;
    };
    defer a.free(res_json);
    resp_out.sendToolText(res_json, false);
}

fn handleAgentSetMaxTurns(ctx: *ServerCtx, resp_out: Responder, args_opt: ?std.json.ObjectMap, _: *mcp_http.CancelSlot) void {
    const a = ctx.allocator;
    const args = args_opt orelse {
        resp_out.sendToolText("Missing arguments object ('worker' and one of 'delta' or 'max_turns' are required)", true);
        return;
    };
    const worker_v = args.get("worker") orelse args.get("worker_id") orelse {
        resp_out.sendToolText("'worker' must be a non-empty string", true);
        return;
    };
    if (worker_v != .string or worker_v.string.len == 0) {
        resp_out.sendToolText("'worker' must be a non-empty string", true);
        return;
    }

    var delta: ?u64 = null;
    if (args.get("delta")) |dv| {
        switch (dv) {
            .null => {},
            .integer => |n| {
                const u = std.math.cast(u64, n) orelse {
                    resp_out.sendToolText("'delta' must be an integer in 1..512", true);
                    return;
                };
                if (u < native_worker.MIN_TURNS_PER_BURST or u > native_worker.MAX_TURNS_TOPUP_LIMIT) {
                    resp_out.sendToolText("'delta' must be an integer in 1..512", true);
                    return;
                }
                delta = u;
            },
            else => {
                resp_out.sendToolText("'delta' must be an integer in 1..512", true);
                return;
            },
        }
    }

    var max_turns: ?u64 = null;
    if (args.get("max_turns")) |mv| {
        switch (mv) {
            .null => {},
            .integer => |n| {
                const u = std.math.cast(u64, n) orelse {
                    resp_out.sendToolText("'max_turns' must be an integer in 1..512", true);
                    return;
                };
                if (u < native_worker.MIN_TURNS_PER_BURST or u > native_worker.MAX_TURNS_TOPUP_LIMIT) {
                    resp_out.sendToolText("'max_turns' must be an integer in 1..512", true);
                    return;
                }
                max_turns = u;
            },
            else => {
                resp_out.sendToolText("'max_turns' must be an integer in 1..512", true);
                return;
            },
        }
    }

    if ((delta != null) == (max_turns != null)) {
        resp_out.sendToolText("Specify exactly one of 'delta' or 'max_turns' (1..512)", true);
        return;
    }

    var resume_if_idle = false;
    if (args.get("resume")) |rv| {
        switch (rv) {
            .null => {},
            .bool => |b| resume_if_idle = b,
            else => {
                resp_out.sendToolText("'resume' must be a boolean", true);
                return;
            },
        }
    }

    const res_json = ctx.pool.updateTurnBudget(worker_v.string, .{
        .delta = delta,
        .max_turns = max_turns,
        .resume_if_idle = resume_if_idle,
    }) catch |err| {
        const msg = std.fmt.allocPrint(a, "agent_set_max_turns failed: {s}", .{@errorName(err)}) catch return;
        defer a.free(msg);
        resp_out.sendToolText(msg, true);
        return;
    };
    defer a.free(res_json);
    resp_out.sendToolText(res_json, false);
}

// ── Shared Tool Call Execution & Sync Dispatch (used by both stdio & HTTP MCP) ──

fn executeToolsCall(
    ctx: *ServerCtx,
    resp_out: Responder,
    root: std.json.ObjectMap,
    cancel_slot: *mcp_http.CancelSlot,
) void {
    const params = root.get("params") orelse {
        resp_out.sendError(-32602, "Missing params");
        return;
    };
    if (params != .object) {
        resp_out.sendError(-32602, "params must be an object");
        return;
    }
    const name_val = params.object.get("name") orelse {
        resp_out.sendError(-32602, "Missing tool name");
        return;
    };
    if (name_val != .string) {
        resp_out.sendError(-32602, "Tool name must be a string");
        return;
    }
    var args_obj: ?std.json.ObjectMap = null;
    if (params.object.get("arguments")) |av| {
        switch (av) {
            .object => |o| args_obj = o,
            .null => args_obj = null,
            else => {
                resp_out.sendError(-32602, "arguments must be an object");
                return;
            },
        }
    }

    const tool = ctx.findTool(name_val.string) orelse {
        resp_out.sendError(-32602, "Unknown tool name");
        return;
    };
    tool.handler(ctx, resp_out, args_obj, cancel_slot);
}

/// Synchronously handles one JSON-RPC 2.0 request/notification line and returns an owned JSON
/// response body, or `null` for notifications (JSON-RPC 2.0 §4.1). Used by `src/mcp/http_server.zig`.
pub fn dispatchJsonRpcLineSync(
    ctx: *ServerCtx,
    line: []const u8,
    cancel_slot: *mcp_http.CancelSlot,
) !?[]u8 {
    const a = ctx.allocator;
    var out_buf: std.ArrayList(u8) = .empty;
    errdefer out_buf.deinit(a);

    const trimmed = std.mem.trim(u8, line, " \t\r\n");
    if (trimmed.len == 0) {
        const resp: Responder = .{ .ctx = ctx, .id_json = "null", .out_buf = &out_buf };
        resp.sendError(-32600, "Invalid Request");
        if (out_buf.items.len == 0) return error.OutOfMemory;
        return try out_buf.toOwnedSlice(a);
    }

    var parsed = std.json.parseFromSlice(std.json.Value, a, trimmed, .{}) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        const resp: Responder = .{ .ctx = ctx, .id_json = "null", .out_buf = &out_buf };
        resp.sendError(-32700, "Parse error");
        if (out_buf.items.len == 0) return error.OutOfMemory;
        return try out_buf.toOwnedSlice(a);
    };
    defer parsed.deinit();
    if (parsed.value != .object) {
        const resp: Responder = .{ .ctx = ctx, .id_json = "null", .out_buf = &out_buf };
        resp.sendError(-32600, "Invalid Request");
        if (out_buf.items.len == 0) return error.OutOfMemory;
        return try out_buf.toOwnedSlice(a);
    }
    const root = parsed.value.object;
    const id_val = root.get("id");
    const method_val = root.get("method") orelse {
        const err_id = try formatJsonRpcId(a, id_val);
        defer a.free(err_id);
        const resp: Responder = .{ .ctx = ctx, .id_json = err_id, .out_buf = &out_buf };
        resp.sendError(-32600, "Invalid Request");
        if (out_buf.items.len == 0) return error.OutOfMemory;
        return try out_buf.toOwnedSlice(a);
    };
    if (method_val != .string) {
        const err_id = try formatJsonRpcId(a, id_val);
        defer a.free(err_id);
        const resp: Responder = .{ .ctx = ctx, .id_json = err_id, .out_buf = &out_buf };
        resp.sendError(-32600, "Invalid Request");
        if (out_buf.items.len == 0) return error.OutOfMemory;
        return try out_buf.toOwnedSlice(a);
    }
    const method = method_val.string;

    if (std.mem.eql(u8, method, "notifications/initialized")) {
        out_buf.deinit(a);
        return null;
    }
    if (std.mem.eql(u8, method, "notifications/cancelled")) {
        if (root.get("params")) |pv| if (pv == .object) {
            if (pv.object.get("requestId")) |rv| {
                const rid = formatJsonRpcId(a, rv) catch {
                    out_buf.deinit(a);
                    return null;
                };
                defer a.free(rid);
                ctx.cancelCall(rid);
            }
        };
        out_buf.deinit(a);
        return null;
    }

    // JSON-RPC 2.0 §4.1: notifications (omitted "id") MUST NOT receive a response.
    if (id_val == null) {
        out_buf.deinit(a);
        return null;
    }

    const id_json = try formatJsonRpcId(a, id_val);
    defer a.free(id_json);
    const resp: Responder = .{ .ctx = ctx, .id_json = id_json, .out_buf = &out_buf };

    if (std.mem.eql(u8, method, "initialize")) {
        resp.sendResult("{\"protocolVersion\":\"2024-11-05\",\"capabilities\":{\"tools\":{}},\"serverInfo\":{\"name\":\"sushi-mcp\",\"version\":\"1.0.0\"}}");
    } else if (std.mem.eql(u8, method, "ping")) {
        resp.sendResult("{}");
    } else if (std.mem.eql(u8, method, "tools/list")) {
        resp.sendResult(ctx.tools_list_json);
    } else if (std.mem.eql(u8, method, "tools/call")) {
        try ctx.registerCall(id_json, cancel_slot);
        defer ctx.unregisterCall(cancel_slot);
        executeToolsCall(ctx, resp, root, cancel_slot);
    } else {
        resp.sendError(-32601, "Method not found");
    }

    if (out_buf.items.len == 0) {
        // Non-notification request (`id_val != null`) produced no output (e.g. OOM in tool handler or responder):
        // return OutOfMemory instead of `null` so HTTP MCP never misclassifies it as 202 Accepted.
        return error.OutOfMemory;
    }
    return try out_buf.toOwnedSlice(a);
}

// ── Concurrent Stdio Tool Dispatch & Main Loop ──────────────────────────

const WorkerJob = struct {
    ctx: *ServerCtx,
    id_json: []u8,
    raw_line: []u8,
    /// Embedded directly in `WorkerJob` and registered on the main loop *before* `Thread.spawn`
    /// so immediate `notifications/cancelled` or stdin-EOF `cancelAll()` never misses a worker.
    cancel_slot: mcp_http.CancelSlot = .{},

    fn run(job: *WorkerJob) void {
        const ctx = job.ctx;
        const a = ctx.allocator;
        defer {
            ctx.unregisterCall(&job.cancel_slot);
            a.free(job.id_json);
            a.free(job.raw_line);
            a.destroy(job);
            ctx.workerLeave();
        }
        var replied = false;
        const resp: Responder = .{ .ctx = ctx, .id_json = job.id_json, .replied = &replied };
        defer if (!replied) resp.sendFallbackInternalError();

        var parsed = std.json.parseFromSlice(std.json.Value, a, job.raw_line, .{}) catch |err| {
            if (err == error.OutOfMemory) return;
            resp.sendError(-32700, "Invalid JSON");
            return;
        };
        defer parsed.deinit();
        if (parsed.value != .object) {
            resp.sendError(-32600, "Invalid Request");
            return;
        }
        executeToolsCall(ctx, resp, parsed.value.object, &job.cancel_slot);
    }
};

fn splitFlagEq(arg: []const u8, flag: []const u8) ?[]const u8 {
    if (arg.len > flag.len and std.mem.startsWith(u8, arg, flag) and arg[flag.len] == '=') {
        return arg[flag.len + 1 ..];
    }
    return null;
}

pub fn parseOptions(args: []const []const u8) !McpOptions {
    var opts: McpOptions = .{};
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (std.mem.eql(u8, a, "--url") and i + 1 < args.len) {
            i += 1;
            opts.url = args[i];
        } else if (splitFlagEq(a, "--url")) |v| {
            opts.url = v;
        } else if (std.mem.eql(u8, a, "--root") and i + 1 < args.len) {
            i += 1;
            opts.root = args[i];
        } else if (splitFlagEq(a, "--root")) |v| {
            opts.root = v;
        } else if (std.mem.eql(u8, a, "--api-key") and i + 1 < args.len) {
            i += 1;
            opts.api_key = args[i];
        } else if (splitFlagEq(a, "--api-key")) |v| {
            opts.api_key = v;
        } else if (std.mem.eql(u8, a, "--help") or std.mem.eql(u8, a, "-h")) {
            return error.HelpRequested;
        } else {
            return error.InvalidArgument;
        }
    }
    return opts;
}

pub const usage_text =
    \\Usage: sushi mcp [--url http://127.0.0.1:12345] [--root <dir>] [--api-key <key>]
    \\
    \\Runs a workspace-confined stdio JSON-RPC 2.0 MCP server backed by a running `sushi serve`
    \\instance (zero GPU wake).
    \\
    \\Tools:
    \\  list_models       Query /v1/models (and /props) on --url
    \\  server_status     Query /props and /metrics.json on --url
    \\  chat              Run /v1/chat/completions with optional session_id & confined files
    \\  board_post        Post a message to the centralized board (auto-steers/wakes @mentions)
    \\  board_read        Read messages after a sequence number from the centralized board
    \\  board_wait        Zero-CPU long-poll for new board messages (optional @mention filter)
    \\  board_clear       Clear all board messages, reset head to 0, and wake board_wait listeners
    \\  agent_spawn       Spawn a built-in Sushi 6-tool native coding worker pointed at --url
    \\  agent_steer       Send mid-turn steering (with optional interrupt: true) to a worker
    \\  agent_follow_up   Send a follow-up prompt (immediate when idle, queued when busy)
    \\  agent_status      Poll worker state, counters, streaming_text, events, and latest assistant text
    \\  agent_log         Inspect categorized worker logs and live in-progress streaming state
    \\  agent_abort         Abort a worker turn (or permanently terminate with terminate: true)
    \\  agent_set_max_turns Live non-interrupting turn-budget top-up or max_turns update (optional resume)
    \\
;

pub fn run(allocator: std.mem.Allocator, io: std.Io, args: []const []const u8) !void {
    ignoreSigpipe();
    const opts = parseOptions(args) catch |err| {
        var ebuf: [2048]u8 = undefined;
        var ew = std.Io.File.stderr().writerStreaming(io, &ebuf);
        ew.interface.writeAll(usage_text) catch {};
        ew.interface.flush() catch {};
        if (err == error.HelpRequested) return;
        return err;
    };
    const stdout_f = std.Io.File.stdout();
    if (comptime builtin.os.tag.isDarwin()) {
        _ = std.c.fcntl(stdout_f.handle, std.c.F.SETNOSIGPIPE, @as(c_int, 1));
    }
    try runWithFiles(allocator, io, opts, &builtin_tools, std.Io.File.stdin(), stdout_f);
}

/// Core stdio NDJSON server loop parameterized over `stdin_file`, `stdout_file`, and `tools`
/// for deterministic host testing and clean tool-registry extensions.
pub fn runWithFiles(
    allocator: std.mem.Allocator,
    io: std.Io,
    opts: McpOptions,
    tools: []const ToolDef,
    stdin_file: std.Io.File,
    stdout_file: std.Io.File,
) !void {
    const api_key: ?[]const u8 = opts.api_key orelse blk: {
        if (std.c.getenv("SUSHI_API_KEY")) |v| break :blk std.mem.span(v);
        break :blk null;
    };
    const root_raw: []const u8 = opts.root orelse ".";
    const root_real = try std.Io.Dir.realPathFileAlloc(std.Io.Dir.cwd(), io, root_raw, allocator);
    defer allocator.free(root_real);

    var ctx = try ServerCtx.init(allocator, io, opts.url, root_real, api_key, tools, true, stdout_file);
    defer ctx.deinit();
    ctx.attachBoardHooks();

    var rbuf: [65536]u8 = undefined;
    var stdin_r = stdin_file.readerStreaming(io, &rbuf);
    var line_buf: std.ArrayList(u8) = .empty;
    defer line_buf.deinit(allocator);

    while (true) {
        line_buf.clearRetainingCapacity();
        var got_eof = false;
        var oversized = false;
        while (true) {
            const byte = stdin_r.interface.takeByte() catch |err| switch (err) {
                error.EndOfStream => {
                    got_eof = true;
                    break;
                },
                else => return,
            };
            if (byte == '\n') break;
            if (oversized) continue;
            if (byte != '\r') {
                if (line_buf.items.len >= MAX_REQUEST_LINE_BYTES) {
                    oversized = true;
                } else {
                    try line_buf.append(allocator, byte);
                }
            }
        }
        if (oversized) {
            const resp: Responder = .{ .ctx = &ctx, .id_json = "null" };
            resp.sendError(-32600, "Request exceeds 4 MiB line limit");
            continue;
        }
        if (got_eof and line_buf.items.len == 0) break;

        const line = std.mem.trim(u8, line_buf.items, " \t\r\n");
        if (line.len == 0) continue;

        var parsed = std.json.parseFromSlice(std.json.Value, allocator, line, .{}) catch {
            const resp: Responder = .{ .ctx = &ctx, .id_json = "null" };
            resp.sendError(-32700, "Parse error");
            continue;
        };
        defer parsed.deinit();
        if (parsed.value != .object) {
            const resp: Responder = .{ .ctx = &ctx, .id_json = "null" };
            resp.sendError(-32600, "Invalid Request");
            continue;
        }
        const root = parsed.value.object;
        const id_val = root.get("id");
        const method_val = root.get("method") orelse {
            const err_id = formatJsonRpcId(allocator, id_val) catch continue;
            defer allocator.free(err_id);
            const resp: Responder = .{ .ctx = &ctx, .id_json = err_id };
            resp.sendError(-32600, "Invalid Request");
            continue;
        };
        if (method_val != .string) {
            const err_id = formatJsonRpcId(allocator, id_val) catch continue;
            defer allocator.free(err_id);
            const resp: Responder = .{ .ctx = &ctx, .id_json = err_id };
            resp.sendError(-32600, "Invalid Request");
            continue;
        }
        const method = method_val.string;

        if (std.mem.eql(u8, method, "notifications/initialized")) continue;
        if (std.mem.eql(u8, method, "notifications/cancelled")) {
            if (root.get("params")) |pv| if (pv == .object) {
                if (pv.object.get("requestId")) |rv| {
                    const rid = formatJsonRpcId(allocator, rv) catch continue;
                    defer allocator.free(rid);
                    ctx.cancelCall(rid);
                }
            };
            continue;
        }

        // JSON-RPC 2.0 §4.1: notifications (omitted "id") MUST NOT receive a response.
        if (id_val == null) continue;

        const id_json = try formatJsonRpcId(allocator, id_val);
        if (std.mem.eql(u8, method, "initialize")) {
            defer allocator.free(id_json);
            const resp: Responder = .{ .ctx = &ctx, .id_json = id_json };
            resp.sendResult("{\"protocolVersion\":\"2024-11-05\",\"capabilities\":{\"tools\":{}},\"serverInfo\":{\"name\":\"sushi-mcp\",\"version\":\"1.0.0\"}}");
        } else if (std.mem.eql(u8, method, "ping")) {
            defer allocator.free(id_json);
            const resp: Responder = .{ .ctx = &ctx, .id_json = id_json };
            resp.sendResult("{}");
        } else if (std.mem.eql(u8, method, "tools/list")) {
            defer allocator.free(id_json);
            const resp: Responder = .{ .ctx = &ctx, .id_json = id_json };
            resp.sendResult(ctx.tools_list_json);
        } else if (std.mem.eql(u8, method, "tools/call")) {
            if (!ctx.tryWorkerEnter()) {
                defer allocator.free(id_json);
                const resp: Responder = .{ .ctx = &ctx, .id_json = id_json };
                resp.sendError(-32000, "Server busy: too many concurrent tool calls");
                continue;
            }
            var worker_counted = true;
            errdefer if (worker_counted) ctx.workerLeave();

            var id_owned: ?[]u8 = id_json;
            errdefer if (id_owned) |p| allocator.free(p);
            const raw_line = try allocator.dupe(u8, line);
            errdefer allocator.free(raw_line);
            const job = try allocator.create(WorkerJob);
            errdefer allocator.destroy(job);
            job.* = .{
                .ctx = &ctx,
                .id_json = id_owned.?,
                .raw_line = raw_line,
            };

            // Register `job.cancel_slot` BEFORE spawning the thread so immediate cancellation/EOF never misses it.
            ctx.registerCall(job.id_json, &job.cancel_slot) catch {
                var replied = false;
                const resp: Responder = .{ .ctx = &ctx, .id_json = job.id_json, .replied = &replied };
                resp.sendError(-32603, "Failed to register tool call");
                if (!replied) resp.sendFallbackInternalError();
                allocator.free(job.id_json);
                id_owned = null;
                allocator.free(job.raw_line);
                allocator.destroy(job);
                ctx.workerLeave();
                worker_counted = false;
                continue;
            };

            const t = std.Thread.spawn(.{}, WorkerJob.run, .{job}) catch {
                ctx.unregisterCall(&job.cancel_slot);
                var replied = false;
                const resp: Responder = .{ .ctx = &ctx, .id_json = job.id_json, .replied = &replied };
                resp.sendError(-32603, "Failed to spawn tool worker thread");
                if (!replied) resp.sendFallbackInternalError();
                allocator.free(job.id_json);
                id_owned = null;
                allocator.free(job.raw_line);
                allocator.destroy(job);
                ctx.workerLeave();
                worker_counted = false;
                continue;
            };
            id_owned = null;
            worker_counted = false;
            t.detach();
        } else {
            defer allocator.free(id_json);
            const resp: Responder = .{ .ctx = &ctx, .id_json = id_json };
            resp.sendError(-32601, "Method not found");
        }
    }
}

// ── Host Unit Tests ─────────────────────────────────────────────────────

test "mcp_stdio: agent_spawn max_turns argument validation (0 and 257 rejected, 1..256 accepted)" {
    const a = std.testing.allocator;

    // Default: argument omitted -> `null` (worker falls back to 96).
    {
        var parsed = try std.json.parseFromSlice(std.json.Value, a, "{}", .{});
        defer parsed.deinit();
        const res = parseMaxTurnsArg(parsed.value.object);
        try std.testing.expectEqual(MaxTurnsParse.ok, std.meta.activeTag(res));
        try std.testing.expectEqual(@as(?u64, null), res.ok);
    }

    // Explicit `null` also means "use the default".
    {
        var parsed = try std.json.parseFromSlice(std.json.Value, a, "{\"max_turns\":null}", .{});
        defer parsed.deinit();
        const res = parseMaxTurnsArg(parsed.value.object);
        try std.testing.expectEqual(@as(?u64, null), res.ok);
    }

    // Valid bounds are accepted.
    for ([_][]const u8{ "{\"max_turns\":1}", "{\"max_turns\":96}", "{\"max_turns\":256}" }) |body| {
        var parsed = try std.json.parseFromSlice(std.json.Value, a, body, .{});
        defer parsed.deinit();
        const res = parseMaxTurnsArg(parsed.value.object);
        try std.testing.expectEqual(MaxTurnsParse.ok, std.meta.activeTag(res));
        try std.testing.expect(res.ok.? >= 1 and res.ok.? <= 256);
    }

    // 0 and 257 (and wrong types) are rejected.
    for ([_][]const u8{
        "{\"max_turns\":0}",
        "{\"max_turns\":257}",
        "{\"max_turns\":-1}",
        "{\"max_turns\":\"96\"}",
        "{\"max_turns\":true}",
    }) |body| {
        var parsed = try std.json.parseFromSlice(std.json.Value, a, body, .{});
        defer parsed.deinit();
        const res = parseMaxTurnsArg(parsed.value.object);
        try std.testing.expectEqual(MaxTurnsParse.err, std.meta.activeTag(res));
        try std.testing.expectEqualStrings("'max_turns' must be an integer in 1..256", res.err);
    }

    // The advertised `agent_spawn` schema exposes the `max_turns` knob.
    for (&builtin_tools) |td| {
        if (!std.mem.eql(u8, td.name, "agent_spawn")) continue;
        try std.testing.expect(std.mem.indexOf(u8, td.input_schema_json, "\"max_turns\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, td.input_schema_json, "\"maximum\":256") != null);
        try std.testing.expect(std.mem.indexOf(u8, td.input_schema_json, "\"default\":96") != null);
    }
}

test "mcp_stdio: parseOptions supports space and equals flags and rejects removed --agent" {
    const argv1 = [_][]const u8{ "--url", "http://127.0.0.1:9090", "--root", "/tmp", "--api-key", "secret" };
    const opts1 = try parseOptions(&argv1);
    try std.testing.expectEqualStrings("http://127.0.0.1:9090", opts1.url);
    try std.testing.expectEqualStrings("/tmp", opts1.root.?);
    try std.testing.expectEqualStrings("secret", opts1.api_key.?);

    const argv2 = [_][]const u8{ "--url=http://127.0.0.1:7777", "--root=/var/tmp" };
    const opts2 = try parseOptions(&argv2);
    try std.testing.expectEqualStrings("http://127.0.0.1:7777", opts2.url);
    try std.testing.expectEqualStrings("/var/tmp", opts2.root.?);

    const argv_removed = [_][]const u8{ "--agent", "omp" };
    try std.testing.expectError(error.InvalidArgument, parseOptions(&argv_removed));
}

test "mcp_stdio: unregisterCall by pointer isolates duplicate request ids and cancelCall cancels all matches" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var ctx = try ServerCtx.init(a, io, "http://127.0.0.1:1", "/tmp", null, &builtin_tools, false, null);
    defer ctx.deinit();

    var s1: mcp_http.CancelSlot = .{};
    var s2: mcp_http.CancelSlot = .{};
    try ctx.registerCall("42", &s1);
    try ctx.registerCall("42", &s2);

    // Unregistering s2 must NOT remove s1 (and vice versa).
    ctx.unregisterCall(&s2);
    try std.testing.expectEqual(@as(usize, 1), ctx.active_calls.items.len);
    try std.testing.expectEqual(&s1, ctx.active_calls.items[0].slot);

    try ctx.registerCall("42", &s2);
    ctx.cancelCall("42");
    try std.testing.expect(s1.isCancelled(io));
    try std.testing.expect(s2.isCancelled(io));
    ctx.unregisterCall(&s1);
    ctx.unregisterCall(&s2);
}

fn readLineFromFd(allocator: std.mem.Allocator, fd: posix.fd_t) !?[]u8 {
    var buf: std.ArrayList(u8) = .empty;
    errdefer buf.deinit(allocator);
    var ch: [1]u8 = undefined;
    while (true) {
        const n = std.c.read(fd, &ch, 1);
        if (n < 0) {
            if (posix.errno(n) == .INTR) continue;
            return error.ReadFailed;
        }
        if (n == 0) {
            if (buf.items.len == 0) return null;
            return try buf.toOwnedSlice(allocator);
        }
        if (ch[0] == '\n') return try buf.toOwnedSlice(allocator);
        if (ch[0] != '\r') try buf.append(allocator, ch[0]);
    }
}

fn writeLineToFd(fd: posix.fd_t, line: []const u8) !void {
    var off: usize = 0;
    while (off < line.len) {
        const n = std.c.write(fd, line[off..].ptr, line.len - off);
        if (n < 0) {
            if (posix.errno(n) == .INTR) continue;
            return error.WriteFailed;
        }
        off += @intCast(n);
    }
    const nl = "\n";
    _ = std.c.write(fd, nl.ptr, 1);
}

fn expectContains(haystack: []const u8, needle: []const u8, label: []const u8) !void {
    if (std.mem.indexOf(u8, haystack, needle) == null) {
        std.debug.print("\n[mcp_stdio test FAIL {s}] expected substring '{s}' in:\n{s}\n", .{ label, needle, haystack });
        return error.TestUnexpectedResult;
    }
}

test "mcp_stdio: end-to-end loopback HTTP tools, stateful session_id, confined files, JSON-RPC 2.0 notifications, cancellation, and EOF shutdown" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_real = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_real);

    // Create a workspace file for confined `files` testing.
    {
        var f = try tmp.dir.createFile(io, "notes.txt", .{});
        defer f.close(io);
        var wbuf: [128]u8 = undefined;
        var w = f.writer(io, &wbuf);
        try w.interface.writeAll("hello-from-workspace-file");
        try w.interface.flush();
    }

    // Start a loopback mock Sushi HTTP server handling `/v1/models`, `/props`, `/metrics.json` (404),
    // and `/v1/chat/completions` (both non-streaming `chat` and streaming native workers).
    const listen_raw = std.c.socket(posix.AF.INET, posix.SOCK.STREAM, 0);
    try std.testing.expect(listen_raw >= 0);
    const listen_fd: posix.socket_t = @intCast(listen_raw);
    defer _ = std.c.close(listen_fd);
    _ = std.c.fcntl(listen_fd, std.c.F.SETFD, @as(c_int, std.c.FD_CLOEXEC));

    const one: c_int = 1;
    _ = std.c.setsockopt(listen_fd, posix.SOL.SOCKET, posix.SO.REUSEADDR, @ptrCast(&one), @sizeOf(c_int));
    var bind_addr: posix.sockaddr.in = .{
        .family = posix.AF.INET,
        .port = 0,
        .addr = @bitCast([4]u8{ 127, 0, 0, 1 }),
    };
    try std.testing.expectEqual(@as(c_int, 0), std.c.bind(listen_fd, @ptrCast(&bind_addr), @sizeOf(posix.sockaddr.in)));
    try std.testing.expectEqual(@as(c_int, 0), std.c.listen(listen_fd, 16));
    var bound_addr: posix.sockaddr.in = undefined;
    var addr_len: posix.socklen_t = @sizeOf(posix.sockaddr.in);
    try std.testing.expectEqual(@as(c_int, 0), std.c.getsockname(listen_fd, @ptrCast(&bound_addr), &addr_len));
    const port = std.mem.bigToNative(u16, bound_addr.port);

    const MockHttp = struct {
        lfd: posix.socket_t,
        stop: std.atomic.Value(bool) = .init(false),
        slow_entered: std.atomic.Value(bool) = .init(false),
        release_slow: std.atomic.Value(bool) = .init(false),

        fn sendHttp(cfd: posix.socket_t, status: []const u8, body: []const u8) void {
            var hdr_buf: [256]u8 = undefined;
            const hdr = std.fmt.bufPrint(&hdr_buf, "HTTP/1.1 {s}\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n", .{ status, body.len }) catch return;
            _ = std.c.write(cfd, hdr.ptr, hdr.len);
            if (body.len > 0) _ = std.c.write(cfd, body.ptr, body.len);
        }

        fn run(self: *@This()) void {
            while (!self.stop.load(.acquire)) {
                const cfd = std.c.accept(self.lfd, null, null);
                if (cfd < 0) break;
                var buf: [16384]u8 = undefined;
                var total: usize = 0;
                while (total < buf.len) {
                    const n = std.c.read(cfd, buf[total..].ptr, buf.len - total);
                    if (n <= 0) break;
                    total += @intCast(n);
                    if (std.mem.indexOf(u8, buf[0..total], "\r\n\r\n")) |sep| {
                        var cl: usize = 0;
                        if (std.ascii.findIgnoreCase(buf[0..sep], "content-length:")) |ci| {
                            const rest = buf[ci + "content-length:".len .. sep];
                            const eol = std.mem.indexOf(u8, rest, "\r\n") orelse rest.len;
                            cl = std.fmt.parseInt(usize, std.mem.trim(u8, rest[0..eol], " \t"), 10) catch 0;
                        }
                        if (total >= sep + 4 + cl) break;
                    }
                }
                const req = buf[0..total];
                if (std.mem.startsWith(u8, req, "GET /v1/models ")) {
                    sendHttp(cfd, "200 OK", "{\"data\":[{\"id\":\"test-chat\",\"loaded\":true,\"state\":\"loaded\",\"max_model_len\":65536,\"capabilities\":[\"chat\"],\"reasoning_efforts\":[\"off\",\"high\"]}]}");
                    _ = std.c.close(cfd);
                } else if (std.mem.startsWith(u8, req, "GET /props ")) {
                    sendHttp(cfd, "200 OK", "{\"default_generation_settings\":{\"n_ctx\":65536},\"total_slots\":1}");
                    _ = std.c.close(cfd);
                } else if (std.mem.startsWith(u8, req, "GET /metrics.json ")) {
                    sendHttp(cfd, "404 Not Found", "{\"detail\":\"disabled\"}");
                    _ = std.c.close(cfd);
                } else if (std.mem.startsWith(u8, req, "POST /v1/chat/completions ")) {
                    const sep = std.mem.indexOf(u8, req, "\r\n\r\n") orelse 0;
                    const body = if (sep > 0) req[sep + 4 ..] else "";
                    if (std.mem.indexOf(u8, body, "SLOW_CANCEL") != null) {
                        self.slow_entered.store(true, .release);
                        while (!self.release_slow.load(.acquire) and !self.stop.load(.acquire)) {
                            std.Io.sleep(std.testing.io, .fromMilliseconds(10), .awake) catch {};
                        }
                        _ = std.c.close(cfd);
                        continue;
                    }
                    var parsed_b = std.json.parseFromSlice(std.json.Value, std.testing.allocator, body, .{}) catch {
                        sendHttp(cfd, "400 Bad Request", "{}");
                        _ = std.c.close(cfd);
                        continue;
                    };
                    defer parsed_b.deinit();
                    const msgs = parsed_b.value.object.get("messages").?.array.items;
                    const is_stream = if (parsed_b.value.object.get("stream")) |sv| (sv == .bool and sv.bool) else false;
                    if (is_stream) {
                        const last_txt = if (msgs.len > 0 and msgs[msgs.len - 1] == .object)
                            (if (msgs[msgs.len - 1].object.get("content")) |cv| (if (cv == .string) cv.string else "") else "")
                        else
                            "";
                        const sse_hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n";
                        _ = std.c.write(cfd, sse_hdr.ptr, sse_hdr.len);
                        var ev_buf: [512]u8 = undefined;
                        const ev = std.fmt.bufPrint(&ev_buf, "data: {{\"choices\":[{{\"delta\":{{\"content\":\"agent-ok:{s}\"}}}}]}}\n\ndata: [DONE]\n\n", .{last_txt}) catch "";
                        _ = std.c.write(cfd, ev.ptr, ev.len);
                        _ = std.c.close(cfd);
                        continue;
                    }
                    const has_file = std.mem.indexOf(u8, body, "hello-from-workspace-file") != null;
                    var reply_buf: [512]u8 = undefined;
                    const reply = std.fmt.bufPrint(
                        &reply_buf,
                        "{{\"model\":\"test-chat\",\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":\"msgs={d};file={s}\"}},\"finish_reason\":\"stop\"}}],\"usage\":{{\"prompt_tokens\":12,\"completion_tokens\":4,\"total_tokens\":16}}}}",
                        .{ msgs.len, if (has_file) "yes" else "no" },
                    ) catch "{}";
                    sendHttp(cfd, "200 OK", reply);
                    _ = std.c.close(cfd);
                } else {
                    sendHttp(cfd, "404 Not Found", "{}");
                    _ = std.c.close(cfd);
                }
            }
        }
    };

    var mock_http = MockHttp{ .lfd = listen_fd };
    const http_thread = try std.Thread.spawn(.{}, MockHttp.run, .{&mock_http});
    defer {
        mock_http.stop.store(true, .release);
        mock_http.release_slow.store(true, .release);
        _ = std.c.shutdown(listen_fd, std.c.SHUT.RDWR);
        const wake = std.c.socket(posix.AF.INET, posix.SOCK.STREAM, 0);
        if (wake >= 0) {
            var wa: posix.sockaddr.in = .{
                .family = posix.AF.INET,
                .port = bound_addr.port,
                .addr = @bitCast([4]u8{ 127, 0, 0, 1 }),
            };
            _ = std.c.connect(wake, @ptrCast(&wa), @sizeOf(posix.sockaddr.in));
            _ = std.c.close(wake);
        }
        http_thread.join();
    }

    // Create OS pipes for stdin & stdout of `runWithFiles` (mark CLOEXEC so spawned agent children
    // never inherit the test harness pipe ends and prevent EOF detection!).
    var in_fds: [2]posix.fd_t = undefined;
    var out_fds: [2]posix.fd_t = undefined;
    try std.testing.expectEqual(@as(c_int, 0), std.c.pipe(&in_fds));
    try std.testing.expectEqual(@as(c_int, 0), std.c.pipe(&out_fds));
    for ([_]posix.fd_t{ in_fds[0], in_fds[1], out_fds[0], out_fds[1] }) |fd| {
        _ = std.c.fcntl(fd, std.c.F.SETFD, @as(c_int, std.c.FD_CLOEXEC));
    }
    defer _ = std.c.close(out_fds[0]);

    const url = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}", .{port});
    defer a.free(url);

    const ServerRunner = struct {
        alloc: std.mem.Allocator,
        io: std.Io,
        opts: McpOptions,
        in_fd: posix.fd_t,
        out_fd: posix.fd_t,
        fn run(self: @This()) void {
            const inf: std.Io.File = .{ .handle = self.in_fd, .flags = .{ .nonblocking = false } };
            const outf: std.Io.File = .{ .handle = self.out_fd, .flags = .{ .nonblocking = false } };
            defer _ = std.c.close(self.in_fd);
            defer _ = std.c.close(self.out_fd);
            runWithFiles(self.alloc, self.io, self.opts, &builtin_tools, inf, outf) catch {};
        }
    };

    const srv_thread = try std.Thread.spawn(.{}, ServerRunner.run, .{ServerRunner{
        .alloc = a,
        .io = io,
        .opts = .{ .url = url, .root = root_real },
        .in_fd = in_fds[0],
        .out_fd = out_fds[1],
    }});
    var stdin_closed = false;
    var srv_joined = false;
    defer {
        if (!stdin_closed) _ = std.c.close(in_fds[1]);
        if (!srv_joined) srv_thread.join();
    }

    // 1. Notifications (omitted "id") produce ZERO response; initialize + tools/list respond with their IDs.
    try writeLineToFd(in_fds[1], "{\"jsonrpc\":\"2.0\",\"method\":\"ping\"}");
    try writeLineToFd(in_fds[1], "{\"jsonrpc\":\"2.0\",\"method\":\"notifications/cancelled\",\"params\":{}}");
    try writeLineToFd(in_fds[1], "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\",\"params\":{}}");
    const r1 = (try readLineFromFd(a, out_fds[0])).?;
    defer a.free(r1);
    try expectContains(r1, "\"id\":1", "notification_suppressed");
    try expectContains(r1, "\"sushi-mcp\"", "initialize");

    try writeLineToFd(in_fds[1], "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"tools/list\"}");
    const r2 = (try readLineFromFd(a, out_fds[0])).?;
    defer a.free(r2);
    for ([_][]const u8{ "list_models", "server_status", "chat", "board_post", "board_read", "board_wait", "agent_spawn", "agent_steer", "agent_follow_up", "agent_status", "agent_abort", "agent_set_max_turns" }) |tn| {
        try expectContains(r2, tn, "tools/list");
    }

    // Non-object `arguments` returns JSON-RPC -32602.
    try writeLineToFd(in_fds[1], "{\"jsonrpc\":\"2.0\",\"id\":21,\"method\":\"tools/call\",\"params\":{\"name\":\"chat\",\"arguments\":\"not-an-object\"}}");
    const r21 = (try readLineFromFd(a, out_fds[0])).?;
    defer a.free(r21);
    try expectContains(r21, "-32602", "non_object_arguments");

    // Missing `method` on a JSON-RPC request with `id` MUST return -32600 (Invalid Request), never silently drop!
    try writeLineToFd(in_fds[1], "{\"jsonrpc\":\"2.0\",\"id\":210}");
    const r210 = (try readLineFromFd(a, out_fds[0])).?;
    defer a.free(r210);
    try expectContains(r210, "-32600", "missing_method_code");
    try expectContains(r210, "\"id\":210", "missing_method_id");

    // Strict `agent_status` argument validation rejects non-integer / out-of-range `wait_ms` & `max_events`.
    for ([_][]const u8{
        "{\"jsonrpc\":\"2.0\",\"id\":211,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_status\",\"arguments\":{\"wait_ms\":\"bad\"}}}",
        "{\"jsonrpc\":\"2.0\",\"id\":212,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_status\",\"arguments\":{\"wait_ms\":-1}}}",
        "{\"jsonrpc\":\"2.0\",\"id\":213,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_status\",\"arguments\":{\"wait_ms\":99999}}}",
        "{\"jsonrpc\":\"2.0\",\"id\":214,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_status\",\"arguments\":{\"max_events\":\"bad\"}}}",
        "{\"jsonrpc\":\"2.0\",\"id\":215,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_status\",\"arguments\":{\"max_events\":0}}}",
        "{\"jsonrpc\":\"2.0\",\"id\":216,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_status\",\"arguments\":{\"max_events\":65}}}",
        "{\"jsonrpc\":\"2.0\",\"id\":217,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_status\",\"arguments\":{\"worker_id\":123}}}",
    }) |req_bad| {
        try writeLineToFd(in_fds[1], req_bad);
        const r_bad = (try readLineFromFd(a, out_fds[0])).?;
        defer a.free(r_bad);
        try expectContains(r_bad, "\"isError\":true", "agent_status_strict_arg");
    }

    // Empty `messages: []` without `prompt` returns clean tool error.
    try writeLineToFd(in_fds[1], "{\"jsonrpc\":\"2.0\",\"id\":22,\"method\":\"tools/call\",\"params\":{\"name\":\"chat\",\"arguments\":{\"messages\":[]}}}");
    const r22 = (try readLineFromFd(a, out_fds[0])).?;
    defer a.free(r22);
    try expectContains(r22, "\"isError\":true", "empty_messages");

    // 2. list_models + server_status (tolerating 404 on /metrics.json)
    try writeLineToFd(in_fds[1], "{\"jsonrpc\":\"2.0\",\"id\":3,\"method\":\"tools/call\",\"params\":{\"name\":\"list_models\",\"arguments\":{}}}");
    const r3 = (try readLineFromFd(a, out_fds[0])).?;
    defer a.free(r3);
    try expectContains(r3, "test-chat", "list_models:model");
    try expectContains(r3, "\"isError\":false", "list_models:ok");

    try writeLineToFd(in_fds[1], "{\"jsonrpc\":\"2.0\",\"id\":4,\"method\":\"tools/call\",\"params\":{\"name\":\"server_status\",\"arguments\":{}}}");
    const r4 = (try readLineFromFd(a, out_fds[0])).?;
    defer a.free(r4);
    try expectContains(r4, "reachable", "server_status:reachable");
    try expectContains(r4, "65536", "server_status:props");
    try expectContains(r4, "\"isError\":false", "server_status:ok");

    // 3. Stateful session_id chat with confined file + follow-up turn verifying history accumulation.
    try writeLineToFd(in_fds[1], "{\"jsonrpc\":\"2.0\",\"id\":5,\"method\":\"tools/call\",\"params\":{\"name\":\"chat\",\"arguments\":{\"session_id\":\"s1\",\"system\":\"be terse\",\"prompt\":\"turn1\",\"files\":[\"notes.txt\"]}}}");
    const r5 = (try readLineFromFd(a, out_fds[0])).?;
    defer a.free(r5);
    try expectContains(r5, "msgs=2;file=yes", "chat:turn1");

    try writeLineToFd(in_fds[1], "{\"jsonrpc\":\"2.0\",\"id\":6,\"method\":\"tools/call\",\"params\":{\"name\":\"chat\",\"arguments\":{\"session_id\":\"s1\",\"prompt\":\"turn2\"}}}");
    const r6 = (try readLineFromFd(a, out_fds[0])).?;
    defer a.free(r6);
    try expectContains(r6, "msgs=4;file=yes", "chat:turn2");

    // Stateless chat (no session_id) sends only the single new prompt with no prior history.
    try writeLineToFd(in_fds[1], "{\"jsonrpc\":\"2.0\",\"id\":60,\"method\":\"tools/call\",\"params\":{\"name\":\"chat\",\"arguments\":{\"prompt\":\"stateless\"}}}");
    const r60 = (try readLineFromFd(a, out_fds[0])).?;
    defer a.free(r60);
    try expectContains(r60, "msgs=1;file=no", "chat:stateless");

    // 4. Path escape in `files` MUST be refused.
    try writeLineToFd(in_fds[1], "{\"jsonrpc\":\"2.0\",\"id\":7,\"method\":\"tools/call\",\"params\":{\"name\":\"chat\",\"arguments\":{\"prompt\":\"leak\",\"files\":[\"../etc/passwd\"]}}}");
    const r7 = (try readLineFromFd(a, out_fds[0])).?;
    defer a.free(r7);
    try expectContains(r7, "\"isError\":true", "chat:escape_refused");

    // 5. Mid-flight `notifications/cancelled` aborts blocked chat request cleanly.
    try writeLineToFd(in_fds[1], "{\"jsonrpc\":\"2.0\",\"id\":8,\"method\":\"tools/call\",\"params\":{\"name\":\"chat\",\"arguments\":{\"prompt\":\"SLOW_CANCEL\"}}}");
    while (!mock_http.slow_entered.load(.acquire)) {
        std.Io.sleep(io, .fromMilliseconds(5), .awake) catch {};
    }
    try writeLineToFd(in_fds[1], "{\"jsonrpc\":\"2.0\",\"method\":\"notifications/cancelled\",\"params\":{\"requestId\":8}}");
    const r8 = (try readLineFromFd(a, out_fds[0])).?;
    defer a.free(r8);
    try expectContains(r8, "Cancelled", "chat:cancelled");
    mock_http.release_slow.store(true, .release);

    // 6. Spawn a native Sushi worker via MCP, poll `agent_status(wait_ms=3000)`, then close stdin EOF
    //    to verify clean shutdown stops all workers with zero leaks!
    try writeLineToFd(in_fds[1], "{\"jsonrpc\":\"2.0\",\"id\":9,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_spawn\",\"arguments\":{\"prompt\":\"hello-mcp\"}}}");
    const r9 = (try readLineFromFd(a, out_fds[0])).?;
    defer a.free(r9);
    try expectContains(r9, "\"isError\":false", "agent_spawn:ok");
    try expectContains(r9, "w1", "agent_spawn:w1");
    try std.testing.expect(std.mem.indexOf(u8, r9, "\\\"pid\\\"") == null);

    try writeLineToFd(in_fds[1], "{\"jsonrpc\":\"2.0\",\"id\":10,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_status\",\"arguments\":{\"worker_id\":\"w1\",\"wait_ms\":3000}}}");
    const r10 = (try readLineFromFd(a, out_fds[0])).?;
    defer a.free(r10);
    try expectContains(r10, "agent-ok:hello-mcp", "agent_status:text");
    try expectContains(r10, "idle", "agent_status:idle");

    // Close stdin -> triggers EOF shutdown & cleanup of all workers.
    _ = std.c.close(in_fds[1]);
    stdin_closed = true;
    while (try readLineFromFd(a, out_fds[0])) |extra| a.free(extra);
    srv_thread.join();
    srv_joined = true;
}

test "mcp_stdio: board_post, board_read, board_wait, cancel, agent_spawn(name) wake, and agent_steer(interrupt)" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_real = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_real);

    // Loopback mock Sushi SSE server echoing last user message (and pausing when prompt contains "STALL_FOR_STEER").
    const listen_raw = std.c.socket(posix.AF.INET, posix.SOCK.STREAM, 0);
    try std.testing.expect(listen_raw >= 0);
    const listen_fd: posix.socket_t = @intCast(listen_raw);
    defer _ = std.c.close(listen_fd);
    _ = std.c.fcntl(listen_fd, std.c.F.SETFD, @as(c_int, std.c.FD_CLOEXEC));
    const one: c_int = 1;
    _ = std.c.setsockopt(listen_fd, posix.SOL.SOCKET, posix.SO.REUSEADDR, @ptrCast(&one), @sizeOf(c_int));
    var bind_addr: posix.sockaddr.in = .{
        .family = posix.AF.INET,
        .port = 0,
        .addr = @bitCast([4]u8{ 127, 0, 0, 1 }),
    };
    try std.testing.expectEqual(@as(c_int, 0), std.c.bind(listen_fd, @ptrCast(&bind_addr), @sizeOf(posix.sockaddr.in)));
    try std.testing.expectEqual(@as(c_int, 0), std.c.listen(listen_fd, 16));
    var bound_addr: posix.sockaddr.in = undefined;
    var addr_len: posix.socklen_t = @sizeOf(posix.sockaddr.in);
    try std.testing.expectEqual(@as(c_int, 0), std.c.getsockname(listen_fd, @ptrCast(&bound_addr), &addr_len));
    const port = std.mem.bigToNative(u16, bound_addr.port);

    const BoardMockSrv = struct {
        lfd: posix.socket_t,
        stop: std.atomic.Value(bool) = .init(false),
        paused: std.atomic.Value(bool) = .init(false),
        release: std.atomic.Value(bool) = .init(false),

        fn sendChunk(cfd: posix.socket_t, data: []const u8) bool {
            var hbuf: [64]u8 = undefined;
            const hdr = std.fmt.bufPrint(&hbuf, "{x}\r\n", .{data.len}) catch return false;
            if (std.c.write(cfd, hdr.ptr, hdr.len) <= 0) return false;
            if (data.len > 0 and std.c.write(cfd, data.ptr, data.len) <= 0) return false;
            return std.c.write(cfd, "\r\n", 2) > 0;
        }

        fn handle(self: *@This(), cfd: posix.socket_t) void {
            defer _ = std.c.close(cfd);
            const one_v: c_int = 1;
            _ = std.c.setsockopt(cfd, posix.SOL.SOCKET, posix.SO.NOSIGPIPE, @ptrCast(&one_v), @sizeOf(c_int));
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
            const sep = std.mem.indexOf(u8, req, "\r\n\r\n") orelse return;
            const body = req[sep + 4 ..];
            const hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n";
            if (std.c.write(cfd, hdr.ptr, hdr.len) <= 0) return;

            var parsed = std.json.parseFromSlice(std.json.Value, std.testing.allocator, body, .{}) catch return;
            defer parsed.deinit();
            const msgs = parsed.value.object.get("messages").?.array.items;
            const last_txt = if (msgs.len > 0 and msgs[msgs.len - 1] == .object)
                (if (msgs[msgs.len - 1].object.get("content")) |cv| (if (cv == .string) cv.string else "") else "")
            else
                "";

            if (std.mem.indexOf(u8, last_txt, "STALL_FOR_STEER") != null) {
                _ = sendChunk(cfd, "data: {\"choices\":[{\"delta\":{\"content\":\"stalling\"}}]}\n\n");
                self.paused.store(true, .release);
                while (!self.release.load(.acquire) and !self.stop.load(.acquire)) {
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

            const reply = std.fmt.allocPrint(std.testing.allocator, "got:{s}", .{last_txt}) catch return;
            defer std.testing.allocator.free(reply);
            const ev = std.fmt.allocPrint(std.testing.allocator, "data: {{\"choices\":[{{\"delta\":{{\"content\":{f}}}}}]}}\n\n", .{json_text.Str{ .s = reply }}) catch return;
            defer std.testing.allocator.free(ev);
            _ = sendChunk(cfd, ev);
            _ = sendChunk(cfd, "data: [DONE]\n\n");
            _ = sendChunk(cfd, "");
        }

        fn run(self: *@This()) void {
            while (!self.stop.load(.acquire)) {
                const cfd = std.c.accept(self.lfd, null, null);
                if (cfd < 0) break;
                if (self.stop.load(.acquire)) {
                    _ = std.c.close(cfd);
                    break;
                }
                const t = std.Thread.spawn(.{}, handle, .{ self, @as(posix.socket_t, @intCast(cfd)) }) catch {
                    _ = std.c.close(cfd);
                    continue;
                };
                t.detach();
            }
        }
    };

    var mock = BoardMockSrv{ .lfd = listen_fd };
    const srv_t = try std.Thread.spawn(.{}, BoardMockSrv.run, .{&mock});
    defer {
        mock.release.store(true, .release);
        mock.stop.store(true, .release);
        _ = std.c.shutdown(listen_fd, std.c.SHUT.RDWR);
        const wake = std.c.socket(posix.AF.INET, posix.SOCK.STREAM, 0);
        if (wake >= 0) {
            var wa: posix.sockaddr.in = .{
                .family = posix.AF.INET,
                .port = bound_addr.port,
                .addr = @bitCast([4]u8{ 127, 0, 0, 1 }),
            };
            _ = std.c.connect(wake, @ptrCast(&wa), @sizeOf(posix.sockaddr.in));
            _ = std.c.close(wake);
        }
        srv_t.join();
    }

    const url = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}", .{port});
    defer a.free(url);

    var ctx = try ServerCtx.init(a, io, url, root_real, null, &builtin_tools, true, null);
    defer ctx.deinit();

    // 1. Spawn a named worker `alice` via MCP `agent_spawn` and wait for initial turn to settle idle.
    var cs: mcp_http.CancelSlot = .{};
    const spawn_resp = (try dispatchJsonRpcLineSync(
        &ctx,
        "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_spawn\",\"arguments\":{\"name\":\"alice\",\"prompt\":\"boot\",\"model\":\"mock\"}}}",
        &cs,
    )).?;
    defer a.free(spawn_resp);
    try expectContains(spawn_resp, "\\\"name\\\":\\\"alice\\\"", "spawn:name");

    const st0 = (try dispatchJsonRpcLineSync(
        &ctx,
        "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_status\",\"arguments\":{\"worker_id\":\"alice\",\"wait_ms\":3000}}}",
        &cs,
    )).?;
    defer a.free(st0);
    try expectContains(st0, "got:boot", "status:boot");

    // 2. Post `@alice` via MCP `board_post` -> wakes idle `alice` (`woken: 1`) and stores seq 1.
    const post_resp = (try dispatchJsonRpcLineSync(
        &ctx,
        "{\"jsonrpc\":\"2.0\",\"id\":3,\"method\":\"tools/call\",\"params\":{\"name\":\"board_post\",\"arguments\":{\"agent\":\"coordinator\",\"text\":\"@alice please verify\"}}}",
        &cs,
    )).?;
    defer a.free(post_resp);
    try expectContains(post_resp, "\\\"seq\\\":1", "board_post:seq");
    try expectContains(post_resp, "\\\"woken\\\":1", "board_post:woken");

    const st1 = (try dispatchJsonRpcLineSync(
        &ctx,
        "{\"jsonrpc\":\"2.0\",\"id\":4,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_status\",\"arguments\":{\"worker_id\":\"alice\",\"wait_ms\":3000}}}",
        &cs,
    )).?;
    defer a.free(st1);
    try expectContains(st1, "got:[Board #1 from @coordinator]", "status:woken_by_board_hdr");
    try expectContains(st1, "@alice please verify", "status:woken_by_board_body");

    // 3. `board_read` returns seq 1.
    const read_resp = (try dispatchJsonRpcLineSync(
        &ctx,
        "{\"jsonrpc\":\"2.0\",\"id\":5,\"method\":\"tools/call\",\"params\":{\"name\":\"board_read\",\"arguments\":{\"since\":0,\"limit\":10}}}",
        &cs,
    )).?;
    defer a.free(read_resp);
    try expectContains(read_resp, "\\\"head\\\":1", "board_read:head");
    try expectContains(read_resp, "@alice please verify", "board_read:text");

    // 4. `board_wait` wakes immediately on a concurrent post mentioning `coordinator`.
    const Poster = struct {
        ctx: *ServerCtx,
        fn run(self: @This()) void {
            std.Io.sleep(self.ctx.io, .fromMilliseconds(25), .awake) catch {};
            if (self.ctx.postToBoardWithMode(self.ctx.allocator, "alice", "@coordinator verified!", .auto)) |j| {
                self.ctx.allocator.free(j);
            } else |_| {}
        }
    };
    const pt = try std.Thread.spawn(.{}, Poster.run, .{Poster{ .ctx = &ctx }});
    defer pt.join();

    const wait_resp = (try dispatchJsonRpcLineSync(
        &ctx,
        "{\"jsonrpc\":\"2.0\",\"id\":6,\"method\":\"tools/call\",\"params\":{\"name\":\"board_wait\",\"arguments\":{\"since\":1,\"mention\":\"coordinator\",\"timeout_ms\":5000}}}",
        &cs,
    )).?;
    defer a.free(wait_resp);
    try expectContains(wait_resp, "\\\"timed_out\\\":false", "board_wait:no_timeout");
    try expectContains(wait_resp, "@coordinator verified!", "board_wait:text");

    // 5. Validation errors return clean MCP tool errors (`isError: true`).
    const bad_agent = (try dispatchJsonRpcLineSync(
        &ctx,
        "{\"jsonrpc\":\"2.0\",\"id\":7,\"method\":\"tools/call\",\"params\":{\"name\":\"board_post\",\"arguments\":{\"agent\":\"all\",\"text\":\"nope\"}}}",
        &cs,
    )).?;
    defer a.free(bad_agent);
    try expectContains(bad_agent, "\"isError\":true", "board_post:bad_agent");

    // 6. Silent delivery (`notify: false` and `delivery: "none"`) records on board without waking idle `alice`,
    //    and invalid `delivery`/`notify` returns clean MCP tool errors.
    const silent_notify = (try dispatchJsonRpcLineSync(
        &ctx,
        "{\"jsonrpc\":\"2.0\",\"id\":8,\"method\":\"tools/call\",\"params\":{\"name\":\"board_post\",\"arguments\":{\"agent\":\"coordinator\",\"text\":\"@alice final summary\",\"notify\":false}}}",
        &cs,
    )).?;
    defer a.free(silent_notify);
    try expectContains(silent_notify, "\"isError\":false", "board_post:notify_false_ok");
    try expectContains(silent_notify, "\\\"woken\\\":0", "board_post:notify_false_no_wake");
    try expectContains(silent_notify, "\\\"steered\\\":0", "board_post:notify_false_no_steer");

    const silent_delivery = (try dispatchJsonRpcLineSync(
        &ctx,
        "{\"jsonrpc\":\"2.0\",\"id\":9,\"method\":\"tools/call\",\"params\":{\"name\":\"board_post\",\"arguments\":{\"agent\":\"coordinator\",\"text\":\"@alice archive\",\"delivery\":\"none\"}}}",
        &cs,
    )).?;
    defer a.free(silent_delivery);
    try expectContains(silent_delivery, "\"isError\":false", "board_post:delivery_none_ok");
    try expectContains(silent_delivery, "\\\"woken\\\":0", "board_post:delivery_none_no_wake");

    const bad_delivery = (try dispatchJsonRpcLineSync(
        &ctx,
        "{\"jsonrpc\":\"2.0\",\"id\":10,\"method\":\"tools/call\",\"params\":{\"name\":\"board_post\",\"arguments\":{\"agent\":\"coordinator\",\"text\":\"hi\",\"delivery\":\"bogus\"}}}",
        &cs,
    )).?;
    defer a.free(bad_delivery);
    try expectContains(bad_delivery, "\"isError\":true", "board_post:bad_delivery");

    const bad_notify = (try dispatchJsonRpcLineSync(
        &ctx,
        "{\"jsonrpc\":\"2.0\",\"id\":11,\"method\":\"tools/call\",\"params\":{\"name\":\"board_post\",\"arguments\":{\"agent\":\"coordinator\",\"text\":\"hi\",\"notify\":\"false\"}}}",
        &cs,
    )).?;
    defer a.free(bad_notify);
    try expectContains(bad_notify, "\"isError\":true", "board_post:bad_notify");

    // Confirm `tools/list` advertises `delivery`/`notify` on `board_post`, `board_clear`,
    // `interrupt` on `agent_steer`, and omits removed `omp`/`pi` agent enum.
    const list_resp = (try dispatchJsonRpcLineSync(
        &ctx,
        "{\"jsonrpc\":\"2.0\",\"id\":12,\"method\":\"tools/list\"}",
        &cs,
    )).?;
    defer a.free(list_resp);
    try expectContains(list_resp, "\"delivery\"", "tools/list:board_post_delivery");
    try expectContains(list_resp, "\"notify\"", "tools/list:board_post_notify");
    try expectContains(list_resp, "@only-actives", "tools/list:board_post_only_actives");
    try expectContains(list_resp, "@only-idlers", "tools/list:board_post_only_idlers");
    try expectContains(list_resp, "\"board_clear\"", "tools/list:board_clear");
    try expectContains(list_resp, "\"interrupt\"", "tools/list:agent_steer_interrupt");
    try std.testing.expect(std.mem.indexOf(u8, list_resp, "\"omp\"") == null);

    // 7. `agent_steer` with `interrupt: true` aborts a stalled turn immediately and runs the steer;
    //    invalid `interrupt` type returns clean tool error.
    const bad_int = (try dispatchJsonRpcLineSync(
        &ctx,
        "{\"jsonrpc\":\"2.0\",\"id\":120,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_steer\",\"arguments\":{\"worker_id\":\"alice\",\"message\":\"hi\",\"interrupt\":\"yes\"}}}",
        &cs,
    )).?;
    defer a.free(bad_int);
    try expectContains(bad_int, "\"isError\":true", "agent_steer:bad_interrupt");

    const stall_fu = (try dispatchJsonRpcLineSync(
        &ctx,
        "{\"jsonrpc\":\"2.0\",\"id\":121,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_follow_up\",\"arguments\":{\"worker_id\":\"alice\",\"message\":\"STALL_FOR_STEER\"}}}",
        &cs,
    )).?;
    defer a.free(stall_fu);
    for (0..200) |_| {
        if (mock.paused.load(.acquire)) break;
        std.Io.sleep(io, .fromMilliseconds(10), .awake) catch {};
    }
    try std.testing.expect(mock.paused.load(.acquire));

    // 6b. State-filtered group broadcasts: `@only-actives` reaches running workers
    // only, `@only-idlers` idle workers only; the sender is always skipped and the
    // reserved group names are refused as senders. `alice` is stalled-running above.
    const bad_group_agent = (try dispatchJsonRpcLineSync(
        &ctx,
        "{\"jsonrpc\":\"2.0\",\"id\":30,\"method\":\"tools/call\",\"params\":{\"name\":\"board_post\",\"arguments\":{\"agent\":\"only-idlers\",\"text\":\"nope\"}}}",
        &cs,
    )).?;
    defer a.free(bad_group_agent);
    try expectContains(bad_group_agent, "\"isError\":true", "board_post:group_agent_refused");

    const spawn_bob = (try dispatchJsonRpcLineSync(
        &ctx,
        "{\"jsonrpc\":\"2.0\",\"id\":31,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_spawn\",\"arguments\":{\"name\":\"bob\",\"prompt\":\"boot-bob\",\"model\":\"mock\"}}}",
        &cs,
    )).?;
    defer a.free(spawn_bob);
    try expectContains(spawn_bob, "\"isError\":false", "only_groups:spawn_bob");
    const st_bob0 = (try dispatchJsonRpcLineSync(
        &ctx,
        "{\"jsonrpc\":\"2.0\",\"id\":32,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_status\",\"arguments\":{\"worker_id\":\"bob\",\"wait_ms\":3000}}}",
        &cs,
    )).?;
    defer a.free(st_bob0);
    try expectContains(st_bob0, "\\\"state\\\":\\\"idle\\\"", "only_groups:bob_idle");

    // `@only-actives` steers stalled-running `alice` only; idle `bob` never wakes.
    const act_resp = (try dispatchJsonRpcLineSync(
        &ctx,
        "{\"jsonrpc\":\"2.0\",\"id\":33,\"method\":\"tools/call\",\"params\":{\"name\":\"board_post\",\"arguments\":{\"agent\":\"coordinator\",\"text\":\"@only-actives heads-up\"}}}",
        &cs,
    )).?;
    defer a.free(act_resp);
    try expectContains(act_resp, "\\\"steered\\\":1", "only_groups:actives_steered");
    try expectContains(act_resp, "\\\"woken\\\":0", "only_groups:actives_no_wake");
    const st_bob1 = (try dispatchJsonRpcLineSync(
        &ctx,
        "{\"jsonrpc\":\"2.0\",\"id\":34,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_status\",\"arguments\":{\"worker_id\":\"bob\"}}}",
        &cs,
    )).?;
    defer a.free(st_bob1);
    try expectContains(st_bob1, "\\\"state\\\":\\\"idle\\\"", "only_groups:bob_still_idle");
    try std.testing.expect(std.mem.indexOf(u8, st_bob1, "heads-up") == null);

    // `@only-idlers` wakes idle `bob` only; running `alice` gains no second steer.
    const idl_resp = (try dispatchJsonRpcLineSync(
        &ctx,
        "{\"jsonrpc\":\"2.0\",\"id\":35,\"method\":\"tools/call\",\"params\":{\"name\":\"board_post\",\"arguments\":{\"agent\":\"coordinator\",\"text\":\"@only-idlers free req\"}}}",
        &cs,
    )).?;
    defer a.free(idl_resp);
    try expectContains(idl_resp, "\\\"woken\\\":1", "only_groups:idlers_woken");
    try expectContains(idl_resp, "\\\"steered\\\":0", "only_groups:idlers_no_steer");
    const st_bob2 = (try dispatchJsonRpcLineSync(
        &ctx,
        "{\"jsonrpc\":\"2.0\",\"id\":36,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_status\",\"arguments\":{\"worker_id\":\"bob\",\"wait_ms\":3000}}}",
        &cs,
    )).?;
    defer a.free(st_bob2);
    try expectContains(st_bob2, "@only-idlers free req", "only_groups:bob_got_idlers_post");
    const st_alice_q = (try dispatchJsonRpcLineSync(
        &ctx,
        "{\"jsonrpc\":\"2.0\",\"id\":37,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_status\",\"arguments\":{\"worker_id\":\"alice\"}}}",
        &cs,
    )).?;
    defer a.free(st_alice_q);
    try expectContains(st_alice_q, "\\\"queued_steers\\\":1", "only_groups:alice_one_steer");

    // Sender self-skip: running `alice` posting `@only-actives` reaches nobody.
    const self_resp = (try dispatchJsonRpcLineSync(
        &ctx,
        "{\"jsonrpc\":\"2.0\",\"id\":38,\"method\":\"tools/call\",\"params\":{\"name\":\"board_post\",\"arguments\":{\"agent\":\"alice\",\"text\":\"@only-actives selfcheck\"}}}",
        &cs,
    )).?;
    defer a.free(self_resp);
    try expectContains(self_resp, "\\\"steered\\\":0", "only_groups:self_no_steer");
    try expectContains(self_resp, "\\\"woken\\\":0", "only_groups:self_no_wake");

    const int_steer = (try dispatchJsonRpcLineSync(
        &ctx,
        "{\"jsonrpc\":\"2.0\",\"id\":122,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_steer\",\"arguments\":{\"worker_id\":\"alice\",\"message\":\"urgent-pivot\",\"interrupt\":true}}}",
        &cs,
    )).?;
    defer a.free(int_steer);
    try expectContains(int_steer, "\\\"interrupted\\\":true", "agent_steer:interrupted");

    const st_piv = (try dispatchJsonRpcLineSync(
        &ctx,
        "{\"jsonrpc\":\"2.0\",\"id\":123,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_status\",\"arguments\":{\"worker_id\":\"alice\",\"wait_ms\":3000}}}",
        &cs,
    )).?;
    defer a.free(st_piv);
    try expectContains(st_piv, "got:urgent-pivot", "agent_steer:pivot_result");

    // 8. Missing `method` on `dispatchJsonRpcLineSync` preserves `id` with JSON-RPC -32600.
    const no_meth = (try dispatchJsonRpcLineSync(&ctx, "{\"jsonrpc\":\"2.0\",\"id\":124}", &cs)).?;
    defer a.free(no_meth);
    try expectContains(no_meth, "-32600", "sync:missing_method_code");
    try expectContains(no_meth, "\"id\":124", "sync:missing_method_id");

    // 9. `board_clear` drops all messages and resets head to 0.
    const clear_resp = (try dispatchJsonRpcLineSync(
        &ctx,
        "{\"jsonrpc\":\"2.0\",\"id\":13,\"method\":\"tools/call\",\"params\":{\"name\":\"board_clear\",\"arguments\":{}}}",
        &cs,
    )).?;
    defer a.free(clear_resp);
    try expectContains(clear_resp, "\\\"cleared\\\":true", "board_clear:cleared");
    try expectContains(clear_resp, "\\\"head\\\":0", "board_clear:head");
    try expectContains(clear_resp, "\\\"dropped\\\":7", "board_clear:dropped");
}

test "mcp_stdio: agent_spawn calls board_post in-process to wake a peer worker" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_real = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_real);

    const listen_raw = std.c.socket(posix.AF.INET, posix.SOCK.STREAM, 0);
    try std.testing.expect(listen_raw >= 0);
    const listen_fd: posix.socket_t = @intCast(listen_raw);
    defer _ = std.c.close(listen_fd);
    _ = std.c.fcntl(listen_fd, std.c.F.SETFD, @as(c_int, std.c.FD_CLOEXEC));

    const one: c_int = 1;
    _ = std.c.setsockopt(listen_fd, posix.SOL.SOCKET, posix.SO.REUSEADDR, @ptrCast(&one), @sizeOf(c_int));
    var bind_addr: posix.sockaddr.in = .{
        .family = posix.AF.INET,
        .port = 0,
        .addr = @bitCast([4]u8{ 127, 0, 0, 1 }),
    };
    try std.testing.expectEqual(@as(c_int, 0), std.c.bind(listen_fd, @ptrCast(&bind_addr), @sizeOf(posix.sockaddr.in)));
    try std.testing.expectEqual(@as(c_int, 0), std.c.listen(listen_fd, 16));
    var bound_addr: posix.sockaddr.in = undefined;
    var addr_len: posix.socklen_t = @sizeOf(posix.sockaddr.in);
    try std.testing.expectEqual(@as(c_int, 0), std.c.getsockname(listen_fd, @ptrCast(&bound_addr), &addr_len));
    const port = std.mem.bigToNative(u16, bound_addr.port);

    const PeerMockSrv = struct {
        lfd: posix.socket_t,
        stop: std.atomic.Value(bool) = .init(false),
        caller_turn: std.atomic.Value(u32) = .init(0),

        fn sendChunk(cfd: posix.socket_t, data: []const u8) void {
            var buf: [64]u8 = undefined;
            const hdr = std.fmt.bufPrint(&buf, "{x}\r\n", .{data.len}) catch return;
            _ = std.c.write(cfd, hdr.ptr, hdr.len);
            if (data.len > 0) _ = std.c.write(cfd, data.ptr, data.len);
            _ = std.c.write(cfd, "\r\n", 2);
        }

        fn run(self: *@This()) void {
            while (!self.stop.load(.acquire)) {
                const cfd = std.c.accept(self.lfd, null, null);
                if (cfd < 0) break;
                defer _ = std.c.close(cfd);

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
                    const h = std.fmt.bufPrint(&hbuf, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n", .{body.len}) catch continue;
                    _ = std.c.write(cfd, h.ptr, h.len);
                    _ = std.c.write(cfd, body.ptr, body.len);
                    continue;
                }
                const sep = std.mem.indexOf(u8, req, "\r\n\r\n") orelse continue;
                const body = req[sep + 4 ..];
                const hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n";
                _ = std.c.write(cfd, hdr.ptr, hdr.len);

                if (std.mem.indexOf(u8, body, "You are @peer") != null) {
                    if (std.mem.indexOf(u8, body, "PING_FROM_CALLER") != null) {
                        sendChunk(cfd, "data: {\"choices\":[{\"delta\":{\"content\":\"peer-woken-ok\"}}]}\n\n");
                    } else {
                        sendChunk(cfd, "data: {\"choices\":[{\"delta\":{\"content\":\"peer-boot-ok\"}}]}\n\n");
                    }
                } else {
                    const ct = self.caller_turn.fetchAdd(1, .acq_rel);
                    if (ct == 0) {
                        sendChunk(cfd, "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"bp1\",\"function\":{\"name\":\"board_post\",\"arguments\":\"{\\\"text\\\":\\\"@peer PING_FROM_CALLER\\\"}\"}}]}}]}\n\n");
                    } else {
                        sendChunk(cfd, "data: {\"choices\":[{\"delta\":{\"content\":\"caller-posted-ok\"}}]}\n\n");
                    }
                }
                sendChunk(cfd, "data: [DONE]\n\n");
                sendChunk(cfd, "");
            }
        }
    };

    var mock = PeerMockSrv{ .lfd = listen_fd };
    const srv_t = try std.Thread.spawn(.{}, PeerMockSrv.run, .{&mock});
    defer {
        mock.stop.store(true, .release);
        _ = std.c.shutdown(listen_fd, std.c.SHUT.RDWR);
        const wake = std.c.socket(posix.AF.INET, posix.SOCK.STREAM, 0);
        if (wake >= 0) {
            var wa: posix.sockaddr.in = .{
                .family = posix.AF.INET,
                .port = bound_addr.port,
                .addr = @bitCast([4]u8{ 127, 0, 0, 1 }),
            };
            _ = std.c.connect(wake, @ptrCast(&wa), @sizeOf(posix.sockaddr.in));
            _ = std.c.close(wake);
        }
        srv_t.join();
    }

    const url = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}", .{port});
    defer a.free(url);

    var ctx = try ServerCtx.init(a, io, url, root_real, null, &builtin_tools, true, null);
    defer ctx.deinit();
    var cs: mcp_http.CancelSlot = .{};

    // 1. Spawn idle `@peer` native sushi worker and wait for it to finish boot.
    const sp_peer = (try dispatchJsonRpcLineSync(
        &ctx,
        "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_spawn\",\"arguments\":{\"name\":\"peer\",\"prompt\":\"boot\"}}}",
        &cs,
    )).?;
    defer a.free(sp_peer);
    try expectContains(sp_peer, "\\\"flavor\\\":\\\"sushi\\\"", "spawn_peer:flavor");

    const st_peer0 = (try dispatchJsonRpcLineSync(
        &ctx,
        "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_status\",\"arguments\":{\"worker_id\":\"peer\",\"wait_ms\":3000}}}",
        &cs,
    )).?;
    defer a.free(st_peer0);
    try expectContains(st_peer0, "peer-boot-ok", "peer:boot");

    // 2. Spawn `@caller` native sushi worker which invokes `board_post` in-process mentioning `@peer`!
    const sp_caller = (try dispatchJsonRpcLineSync(
        &ctx,
        "{\"jsonrpc\":\"2.0\",\"id\":3,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_spawn\",\"arguments\":{\"name\":\"caller\",\"prompt\":\"ping peer\"}}}",
        &cs,
    )).?;
    defer a.free(sp_caller);

    const st_caller = (try dispatchJsonRpcLineSync(
        &ctx,
        "{\"jsonrpc\":\"2.0\",\"id\":4,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_status\",\"arguments\":{\"worker_id\":\"caller\",\"wait_ms\":3000}}}",
        &cs,
    )).?;
    defer a.free(st_caller);
    try expectContains(st_caller, "caller-posted-ok", "caller:done");

    // 3. `@peer` was woken automatically by `@caller`'s in-process `board_post` and processed the mention!
    var peer_woken = false;
    for (0..40) |_| {
        const st_peer1 = (try dispatchJsonRpcLineSync(
            &ctx,
            "{\"jsonrpc\":\"2.0\",\"id\":5,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_status\",\"arguments\":{\"worker_id\":\"peer\",\"wait_ms\":200}}}",
            &cs,
        )).?;
        defer a.free(st_peer1);
        if (std.mem.indexOf(u8, st_peer1, "peer-woken-ok") != null) {
            peer_woken = true;
            break;
        }
        std.Io.sleep(io, .fromMilliseconds(25), .awake) catch {};
    }
    try std.testing.expect(peer_woken);
}

test "mcp_stdio: agent_log inspects worker logs by id/name, filters categories, and exposes live stream snapshot" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    // Confirm `agent_log` is registered in `builtin_tools` and NOT in `direct_only_tools`.
    {
        const full_list = try formatToolsListJson(a, &builtin_tools);
        defer a.free(full_list);
        try expectContains(full_list, "\"agent_log\"", "builtin_tools:agent_log");

        const direct_list = try formatToolsListJson(a, direct_only_tools);
        defer a.free(direct_list);
        try std.testing.expect(std.mem.indexOf(u8, direct_list, "\"agent_log\"") == null);
    }

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_real = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_real);

    // Loopback mock Sushi SSE server that pauses mid-thinking, then streams assistant text + tool call, then completes!
    const listen_raw = std.c.socket(posix.AF.INET, posix.SOCK.STREAM, 0);
    try std.testing.expect(listen_raw >= 0);
    const listen_fd: posix.socket_t = @intCast(listen_raw);
    defer _ = std.c.close(listen_fd);
    _ = std.c.fcntl(listen_fd, std.c.F.SETFD, @as(c_int, std.c.FD_CLOEXEC));
    const one: c_int = 1;
    _ = std.c.setsockopt(listen_fd, posix.SOL.SOCKET, posix.SO.REUSEADDR, @ptrCast(&one), @sizeOf(c_int));
    var bind_addr: posix.sockaddr.in = .{
        .family = posix.AF.INET,
        .port = 0,
        .addr = @bitCast([4]u8{ 127, 0, 0, 1 }),
    };
    try std.testing.expectEqual(@as(c_int, 0), std.c.bind(listen_fd, @ptrCast(&bind_addr), @sizeOf(posix.sockaddr.in)));
    try std.testing.expectEqual(@as(c_int, 0), std.c.listen(listen_fd, 8));
    var bound_addr: posix.sockaddr.in = undefined;
    var addr_len: posix.socklen_t = @sizeOf(posix.sockaddr.in);
    try std.testing.expectEqual(@as(c_int, 0), std.c.getsockname(listen_fd, @ptrCast(&bound_addr), &addr_len));
    const port = std.mem.bigToNative(u16, bound_addr.port);

    const LogMockSrv = struct {
        lfd: posix.socket_t,
        stop: std.atomic.Value(bool) = .init(false),
        release_think: std.atomic.Value(bool) = .init(false),
        release_asst: std.atomic.Value(bool) = .init(false),
        turn: std.atomic.Value(u32) = .init(0),

        fn sendChunk(cfd: posix.socket_t, data: []const u8) void {
            var buf: [64]u8 = undefined;
            const hdr = std.fmt.bufPrint(&buf, "{x}\r\n", .{data.len}) catch return;
            _ = std.c.write(cfd, hdr.ptr, hdr.len);
            if (data.len > 0) _ = std.c.write(cfd, data.ptr, data.len);
            _ = std.c.write(cfd, "\r\n", 2);
        }

        fn run(self: *@This()) void {
            while (!self.stop.load(.acquire)) {
                const cfd = std.c.accept(self.lfd, null, null);
                if (cfd < 0) break;
                defer _ = std.c.close(cfd);
                var req_buf: [32768]u8 = undefined;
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
                const hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n";
                _ = std.c.write(cfd, hdr.ptr, hdr.len);
                const t = self.turn.fetchAdd(1, .acq_rel);
                if (t == 0) {
                    sendChunk(cfd, "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"Deep live thought\"}}]}\n\n");
                    while (!self.release_think.load(.acquire) and !self.stop.load(.acquire)) {
                        std.Io.sleep(std.testing.io, .fromMilliseconds(10), .awake) catch {};
                    }
                    sendChunk(cfd, "data: {\"choices\":[{\"delta\":{\"content\":\"Partial stream\"}}]}\n\n");
                    while (!self.release_asst.load(.acquire) and !self.stop.load(.acquire)) {
                        std.Io.sleep(std.testing.io, .fromMilliseconds(10), .awake) catch {};
                    }
                    sendChunk(cfd, "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"tc1\",\"function\":{\"name\":\"bash\",\"arguments\":\"{\\\"command\\\":\\\"echo diff-ok\\\"}\"}}]}}]}\n\n");
                } else {
                    sendChunk(cfd, "data: {\"choices\":[{\"delta\":{\"content\":\"Finished review\"}}]}\n\n");
                }
                sendChunk(cfd, "data: [DONE]\n\n");
                sendChunk(cfd, "");
            }
        }
    };

    var mock = LogMockSrv{ .lfd = listen_fd };
    const srv_t = try std.Thread.spawn(.{}, LogMockSrv.run, .{&mock});
    defer {
        mock.release_think.store(true, .release);
        mock.release_asst.store(true, .release);
        mock.stop.store(true, .release);
        _ = std.c.shutdown(listen_fd, std.c.SHUT.RDWR);
        const wake = std.c.socket(posix.AF.INET, posix.SOCK.STREAM, 0);
        if (wake >= 0) {
            var wa: posix.sockaddr.in = .{
                .family = posix.AF.INET,
                .port = bound_addr.port,
                .addr = @bitCast([4]u8{ 127, 0, 0, 1 }),
            };
            _ = std.c.connect(wake, @ptrCast(&wa), @sizeOf(posix.sockaddr.in));
            _ = std.c.close(wake);
        }
        srv_t.join();
    }

    const url = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}", .{port});
    defer a.free(url);

    var ctx = try ServerCtx.init(a, io, url, root_real, null, &builtin_tools, true, null);
    defer ctx.deinit();
    var cs: mcp_http.CancelSlot = .{};

    const sp = (try dispatchJsonRpcLineSync(
        &ctx,
        "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_spawn\",\"arguments\":{\"name\":\"rev\",\"prompt\":\"review pr\",\"model\":\"mock\"}}}",
        &cs,
    )).?;
    defer a.free(sp);

    // Stage 0: Poll `agent_log` until `live.thinking_text` appears, and confirm `agent_status` exposes `thinking_preview`!
    var saw_live_thinking = false;
    for (0..100) |_| {
        const lg0 = (try dispatchJsonRpcLineSync(
            &ctx,
            "{\"jsonrpc\":\"2.0\",\"id\":10,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_log\",\"arguments\":{\"worker_id\":\"rev\"}}}",
            &cs,
        )).?;
        defer a.free(lg0);
        if (std.mem.indexOf(u8, lg0, "\\\"thinking_text\\\":\\\"Deep live thought\\\"") != null) {
            saw_live_thinking = true;
            break;
        }
        std.Io.sleep(io, .fromMilliseconds(15), .awake) catch {};
    }
    try std.testing.expect(saw_live_thinking);

    const st_mid = (try dispatchJsonRpcLineSync(
        &ctx,
        "{\"jsonrpc\":\"2.0\",\"id\":11,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_status\",\"arguments\":{\"worker_id\":\"rev\",\"wait_ms\":0}}}",
        &cs,
    )).?;
    defer a.free(st_mid);
    try expectContains(st_mid, "\\\"thinking_preview\\\":\\\"Deep live thought\\\"", "agent_status:thinking_preview");

    // Stage 1: Release thinking gate so live assistant text streams, then verify `live.assistant_text` & `streaming_text`!
    mock.release_think.store(true, .release);
    var saw_live_asst = false;
    for (0..100) |_| {
        const lg = (try dispatchJsonRpcLineSync(
            &ctx,
            "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_log\",\"arguments\":{\"worker_id\":\"rev\"}}}",
            &cs,
        )).?;
        defer a.free(lg);
        if (std.mem.indexOf(u8, lg, "\\\"assistant_text\\\":\\\"Partial stream\\\"") != null) {
            saw_live_asst = true;
            break;
        }
        std.Io.sleep(io, .fromMilliseconds(15), .awake) catch {};
    }
    try std.testing.expect(saw_live_asst);

    // Stage 2: Release assistant gate -> executes bash tool + finishes turn 2.
    mock.release_asst.store(true, .release);

    const wait_idle = (try dispatchJsonRpcLineSync(
        &ctx,
        "{\"jsonrpc\":\"2.0\",\"id\":4,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_status\",\"arguments\":{\"worker_id\":\"rev\",\"wait_ms\":3000}}}",
        &cs,
    )).?;
    defer a.free(wait_idle);
    try expectContains(wait_idle, "Finished review", "agent_status:finished");

    // Category filter (`thinking` and `tool`) + lookup by id `w1` + error handling.
    const think_log = (try dispatchJsonRpcLineSync(
        &ctx,
        "{\"jsonrpc\":\"2.0\",\"id\":5,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_log\",\"arguments\":{\"worker_id\":\"w1\",\"category\":\"thinking\"}}}",
        &cs,
    )).?;
    defer a.free(think_log);
    try expectContains(think_log, "\"isError\":false", "agent_log:thinking_ok");
    try expectContains(think_log, "Deep live thought", "agent_log:thinking_text");

    const tool_log = (try dispatchJsonRpcLineSync(
        &ctx,
        "{\"jsonrpc\":\"2.0\",\"id\":51,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_log\",\"arguments\":{\"worker_id\":\"w1\",\"category\":\"tool\"}}}",
        &cs,
    )).?;
    defer a.free(tool_log);
    try expectContains(tool_log, "echo diff-ok", "agent_log:tool_args");

    const bad_cat = (try dispatchJsonRpcLineSync(
        &ctx,
        "{\"jsonrpc\":\"2.0\",\"id\":6,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_log\",\"arguments\":{\"worker_id\":\"rev\",\"category\":\"nope\"}}}",
        &cs,
    )).?;
    defer a.free(bad_cat);
    try expectContains(bad_cat, "\"isError\":true", "agent_log:bad_category");

    const unknown_w = (try dispatchJsonRpcLineSync(
        &ctx,
        "{\"jsonrpc\":\"2.0\",\"id\":7,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_log\",\"arguments\":{\"worker_id\":\"ghost\"}}}",
        &cs,
    )).?;
    defer a.free(unknown_w);
    try expectContains(unknown_w, "\"isError\":true", "agent_log:unknown_worker");
}

test "mcp_stdio: agent_spawn sampling params (valid accepted, invalid bounds rejected, fields reach the request body)" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_real = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_real);

    // Minimal loopback mock Sushi SSE server: replies "ok" and records the last request body.
    const listen_raw = std.c.socket(posix.AF.INET, posix.SOCK.STREAM, 0);
    try std.testing.expect(listen_raw >= 0);
    const listen_fd: posix.socket_t = @intCast(listen_raw);
    defer _ = std.c.close(listen_fd);
    _ = std.c.fcntl(listen_fd, std.c.F.SETFD, @as(c_int, std.c.FD_CLOEXEC));
    const one: c_int = 1;
    _ = std.c.setsockopt(listen_fd, posix.SOL.SOCKET, posix.SO.REUSEADDR, @ptrCast(&one), @sizeOf(c_int));
    var bind_addr: posix.sockaddr.in = .{
        .family = posix.AF.INET,
        .port = 0,
        .addr = @bitCast([4]u8{ 127, 0, 0, 1 }),
    };
    try std.testing.expectEqual(@as(c_int, 0), std.c.bind(listen_fd, @ptrCast(&bind_addr), @sizeOf(posix.sockaddr.in)));
    try std.testing.expectEqual(@as(c_int, 0), std.c.listen(listen_fd, 16));
    var bound_addr: posix.sockaddr.in = undefined;
    var addr_len: posix.socklen_t = @sizeOf(posix.sockaddr.in);
    try std.testing.expectEqual(@as(c_int, 0), std.c.getsockname(listen_fd, @ptrCast(&bound_addr), &addr_len));
    const port = std.mem.bigToNative(u16, bound_addr.port);

    const SamplingMockSrv = struct {
        lfd: posix.socket_t,
        stop: std.atomic.Value(bool) = .init(false),
        last_body: [32768]u8 = undefined,
        last_body_len: usize = 0,
        mu: std.Io.Mutex = .init,

        fn sendChunk(cfd: posix.socket_t, data: []const u8) bool {
            var hbuf: [64]u8 = undefined;
            const hdr = std.fmt.bufPrint(&hbuf, "{x}\r\n", .{data.len}) catch return false;
            if (std.c.write(cfd, hdr.ptr, hdr.len) <= 0) return false;
            if (data.len > 0 and std.c.write(cfd, data.ptr, data.len) <= 0) return false;
            return std.c.write(cfd, "\r\n", 2) > 0;
        }

        fn handle(self: *@This(), cfd: posix.socket_t) void {
            defer _ = std.c.close(cfd);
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
            const sep = std.mem.indexOf(u8, req, "\r\n\r\n") orelse return;
            const body = req[sep + 4 ..];
            self.mu.lockUncancelable(std.testing.io);
            self.last_body_len = @min(body.len, self.last_body.len);
            @memcpy(self.last_body[0..self.last_body_len], body[0..self.last_body_len]);
            self.mu.unlock(std.testing.io);

            const hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n";
            if (std.c.write(cfd, hdr.ptr, hdr.len) <= 0) return;
            _ = sendChunk(cfd, "data: {\"choices\":[{\"delta\":{\"content\":\"ok\"}}]}\n\n");
            _ = sendChunk(cfd, "data: [DONE]\n\n");
            _ = sendChunk(cfd, "");
        }

        fn run(self: *@This()) void {
            while (!self.stop.load(.acquire)) {
                const cfd = std.c.accept(self.lfd, null, null);
                if (cfd < 0) break;
                if (self.stop.load(.acquire)) {
                    _ = std.c.close(cfd);
                    break;
                }
                self.handle(@intCast(cfd));
            }
        }
    };

    var mock = SamplingMockSrv{ .lfd = listen_fd };
    const srv_t = try std.Thread.spawn(.{}, SamplingMockSrv.run, .{&mock});
    defer {
        mock.stop.store(true, .release);
        _ = std.c.shutdown(listen_fd, std.c.SHUT.RDWR);
        // Wake the blocked `accept` with a throwaway connection so the mock thread can exit.
        const wake = std.c.socket(posix.AF.INET, posix.SOCK.STREAM, 0);
        if (wake >= 0) {
            var wa: posix.sockaddr.in = .{
                .family = posix.AF.INET,
                .port = bound_addr.port,
                .addr = @bitCast([4]u8{ 127, 0, 0, 1 }),
            };
            _ = std.c.connect(wake, @ptrCast(&wa), @sizeOf(posix.sockaddr.in));
            _ = std.c.close(wake);
        }
        srv_t.join();
    }

    const url = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}", .{port});
    defer a.free(url);

    var ctx = try ServerCtx.init(a, io, url, root_real, null, &builtin_tools, true, null);
    defer ctx.deinit();
    var cs: mcp_http.CancelSlot = .{};

    // 1. Invalid bounds / wrong types are rejected BEFORE any spawn (clean tool errors).
    for ([_][]const u8{
        "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_spawn\",\"arguments\":{\"prompt\":\"p\",\"temperature\":-0.1}}}",
        "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_spawn\",\"arguments\":{\"prompt\":\"p\",\"temperature\":2.1}}}",
        "{\"jsonrpc\":\"2.0\",\"id\":3,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_spawn\",\"arguments\":{\"prompt\":\"p\",\"top_p\":0}}}",
        "{\"jsonrpc\":\"2.0\",\"id\":4,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_spawn\",\"arguments\":{\"prompt\":\"p\",\"top_p\":1.5}}}",
        "{\"jsonrpc\":\"2.0\",\"id\":5,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_spawn\",\"arguments\":{\"prompt\":\"p\",\"top_k\":-1}}}",
        "{\"jsonrpc\":\"2.0\",\"id\":6,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_spawn\",\"arguments\":{\"prompt\":\"p\",\"top_k\":10001}}}",
        "{\"jsonrpc\":\"2.0\",\"id\":7,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_spawn\",\"arguments\":{\"prompt\":\"p\",\"min_p\":1.5}}}",
        "{\"jsonrpc\":\"2.0\",\"id\":8,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_spawn\",\"arguments\":{\"prompt\":\"p\",\"max_tokens\":0}}}",
        "{\"jsonrpc\":\"2.0\",\"id\":9,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_spawn\",\"arguments\":{\"prompt\":\"p\",\"max_tokens\":1000001}}}",
        "{\"jsonrpc\":\"2.0\",\"id\":10,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_spawn\",\"arguments\":{\"prompt\":\"p\",\"temperature\":\"hot\"}}}",
        "{\"jsonrpc\":\"2.0\",\"id\":11,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_spawn\",\"arguments\":{\"prompt\":\"p\",\"top_k\":1.5}}}",
    }) |bad_req| {
        const resp = (try dispatchJsonRpcLineSync(&ctx, bad_req, &cs)).?;
        defer a.free(resp);
        try expectContains(resp, "\"isError\":true", "agent_spawn:sampling_rejected");
        try expectContains(resp, "must be", "agent_spawn:sampling_message");
    }

    // 2. Valid sampling args are accepted and reach the outgoing chat request body.
    const ok_resp = (try dispatchJsonRpcLineSync(
        &ctx,
        "{\"jsonrpc\":\"2.0\",\"id\":20,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_spawn\",\"arguments\":{\"name\":\"sampler\",\"prompt\":\"hi\",\"model\":\"mock\",\"temperature\":0.6,\"top_p\":0.95,\"top_k\":32,\"min_p\":0.02,\"max_tokens\":512}}}",
        &cs,
    )).?;
    defer a.free(ok_resp);
    try expectContains(ok_resp, "\"isError\":false", "agent_spawn:sampling_ok");

    const st = (try dispatchJsonRpcLineSync(
        &ctx,
        "{\"jsonrpc\":\"2.0\",\"id\":21,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_status\",\"arguments\":{\"worker_id\":\"sampler\",\"wait_ms\":3000}}}",
        &cs,
    )).?;
    defer a.free(st);
    try expectContains(st, "ok", "agent_status:sampling_turn");

    mock.mu.lockUncancelable(io);
    defer mock.mu.unlock(io);
    const body = mock.last_body[0..mock.last_body_len];
    try expectContains(body, "\"temperature\":0.6", "body:temperature");
    try expectContains(body, "\"top_p\":0.95", "body:top_p");
    try expectContains(body, "\"top_k\":32", "body:top_k");
    try expectContains(body, "\"min_p\":0.02", "body:min_p");
    try expectContains(body, "\"max_tokens\":512", "body:max_tokens");
}

extern "c" fn mkfifo(path: [*:0]const u8, mode: std.c.mode_t) c_int;

test "mcp_stdio: readConfinedFilesBlock refuses a FIFO without blocking" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_real = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_real);

    const fifo_path = try std.fs.path.join(a, &.{ root_real, "pipe" });
    defer a.free(fifo_path);
    const fifo_z = try a.dupeSentinel(u8, fifo_path, 0);
    defer a.free(fifo_z);
    try std.testing.expectEqual(@as(c_int, 0), mkfifo(fifo_z.ptr, 0o644));

    var parsed = try std.json.parseFromSlice(std.json.Value, a, "{\"files\":[\"pipe\"]}", .{});
    defer parsed.deinit();
    var err_buf: std.ArrayList(u8) = .empty;
    defer err_buf.deinit(a);
    try std.testing.expectError(
        error.InvalidFiles,
        readConfinedFilesBlock(a, io, root_real, parsed.value.object.get("files").?, &err_buf),
    );
    try std.testing.expect(std.mem.indexOf(u8, err_buf.items, "not a regular file") != null);
}

test "mcp_stdio: commitSessionTurn refuses a partial turn at MAX_SESSION_MESSAGES" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var ctx = try ServerCtx.init(a, io, "http://127.0.0.1:1", "/tmp", null, &builtin_tools, false, null);
    defer ctx.deinit();

    ctx.sessions_mu.lockUncancelable(io);
    const id_copy = try a.dupe(u8, "s1");
    try ctx.sessions.append(a, .{ .id = id_copy });
    const s = &ctx.sessions.items[0];
    for (0..MAX_SESSION_MESSAGES - 1) |_| {
        const rc = try a.dupe(u8, "user");
        const cc = try a.dupe(u8, "x");
        try s.messages.append(a, .{ .role = rc, .content = cc });
    }
    ctx.sessions_mu.unlock(io);

    const msgs = [_]ChatMessage{.{ .role = @constCast("user"), .content = @constCast("hi") }};
    try std.testing.expectError(error.SessionFull, ctx.commitSessionTurn("s1", &msgs, "reply"));
    // No partial mutation: the session still holds exactly the pre-turn messages.
    try std.testing.expectEqual(MAX_SESSION_MESSAGES - 1, ctx.sessions.items[0].messages.items.len);
}

test "mcp_stdio: commitSessionTurn is atomic and leak-free on OOM for new and existing sessions" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    const delta = [_]ChatMessage{
        .{ .role = @constCast("system"), .content = @constCast("sys") },
        .{ .role = @constCast("user"), .content = @constCast("hello") },
    };

    // 1. New session OOM sweep: every failing allocation leaves 0 sessions and 0 leaked bytes.
    const needed_new = blk: {
        var fa = std.testing.FailingAllocator.init(a, .{});
        var ctx = try ServerCtx.init(fa.allocator(), io, "http://127.0.0.1:1", ".", null, &builtin_tools, false, null);
        defer ctx.deinit();
        const start_idx = fa.alloc_index;
        const n = try ctx.commitSessionTurn("s-new", &delta, "reply");
        try std.testing.expectEqual(@as(usize, 3), n);
        break :blk fa.alloc_index - start_idx;
    };
    try std.testing.expect(needed_new >= 6);
    for (0..needed_new) |offset| {
        var fa = std.testing.FailingAllocator.init(a, .{});
        var ctx = try ServerCtx.init(fa.allocator(), io, "http://127.0.0.1:1", ".", null, &builtin_tools, false, null);
        defer ctx.deinit();
        fa.fail_index = fa.alloc_index + offset;
        try std.testing.expectError(error.OutOfMemory, ctx.commitSessionTurn("s-new", &delta, "reply"));
        try std.testing.expectEqual(@as(usize, 0), ctx.sessions.items.len);
    }

    // 2. Existing session OOM sweep: every failing allocation keeps prior message count exact.
    const needed_existing = blk: {
        var fa = std.testing.FailingAllocator.init(a, .{});
        var ctx = try ServerCtx.init(fa.allocator(), io, "http://127.0.0.1:1", ".", null, &builtin_tools, false, null);
        defer ctx.deinit();
        _ = try ctx.commitSessionTurn("s-ex", delta[1..], "first");
        const start_idx = fa.alloc_index;
        const n = try ctx.commitSessionTurn("s-ex", &delta, "second");
        try std.testing.expectEqual(@as(usize, 5), n);
        break :blk fa.alloc_index - start_idx;
    };
    try std.testing.expect(needed_existing >= 6);
    for (0..needed_existing) |offset| {
        var fa = std.testing.FailingAllocator.init(a, .{});
        var ctx = try ServerCtx.init(fa.allocator(), io, "http://127.0.0.1:1", ".", null, &builtin_tools, false, null);
        defer ctx.deinit();
        _ = try ctx.commitSessionTurn("s-ex", delta[1..], "first");
        fa.fail_index = fa.alloc_index + offset;
        try std.testing.expectError(error.OutOfMemory, ctx.commitSessionTurn("s-ex", &delta, "second"));
        try std.testing.expectEqual(@as(usize, 1), ctx.sessions.items.len);
        try std.testing.expectEqual(@as(usize, 2), ctx.sessions.items[0].messages.items.len);
    }
}

test "mcp_stdio: agent_set_max_turns validates bounds, mutual exclusion, worker_id alias, live update, and exited error" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_real = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_real);

    const raw_fd = std.c.socket(posix.AF.INET, posix.SOCK.STREAM, 0);
    if (raw_fd < 0) return error.SocketFailed;
    const listen_fd: posix.socket_t = @intCast(raw_fd);
    defer _ = std.c.close(listen_fd);
    const one: c_int = 1;
    _ = std.c.setsockopt(listen_fd, posix.SOL.SOCKET, posix.SO.REUSEADDR, @ptrCast(&one), @sizeOf(c_int));
    var addr: posix.sockaddr.in = .{
        .family = posix.AF.INET,
        .port = 0,
        .addr = @bitCast([4]u8{ 127, 0, 0, 1 }),
    };
    if (std.c.bind(listen_fd, @ptrCast(&addr), @sizeOf(posix.sockaddr.in)) != 0) return error.BindFailed;
    if (std.c.listen(listen_fd, 8) != 0) return error.ListenFailed;
    var bound_addr: posix.sockaddr.in = undefined;
    var addr_len: posix.socklen_t = @sizeOf(posix.sockaddr.in);
    if (std.c.getsockname(listen_fd, @ptrCast(&bound_addr), &addr_len) != 0) return error.BindFailed;
    const port = std.mem.bigToNative(u16, bound_addr.port);

    const QuickMockSrv = struct {
        lfd: posix.socket_t,
        stop: std.atomic.Value(bool) = .init(false),

        fn run(self: *@This()) void {
            while (!self.stop.load(.acquire)) {
                const cfd_raw = std.c.accept(self.lfd, null, null);
                if (cfd_raw < 0) break;
                const cfd: posix.socket_t = @intCast(cfd_raw);
                defer _ = std.c.close(cfd);
                if (self.stop.load(.acquire)) break;
                if (comptime builtin.os.tag.isDarwin()) {
                    const nosig: c_int = 1;
                    _ = std.c.setsockopt(cfd, posix.SOL.SOCKET, posix.SO.NOSIGPIPE, @ptrCast(&nosig), @sizeOf(c_int));
                }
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
                const sse = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n" ++
                    "data: {\"choices\":[{\"delta\":{\"content\":\"done\"}}]}\n\ndata: [DONE]\n\n";
                _ = std.c.write(cfd, sse.ptr, sse.len);
            }
        }
    };

    var mock = QuickMockSrv{ .lfd = listen_fd };
    const srv_t = try std.Thread.spawn(.{}, QuickMockSrv.run, .{&mock});
    defer {
        mock.stop.store(true, .release);
        _ = std.c.shutdown(listen_fd, std.c.SHUT.RDWR);
        const wake = std.c.socket(posix.AF.INET, posix.SOCK.STREAM, 0);
        if (wake >= 0) {
            var wa: posix.sockaddr.in = .{
                .family = posix.AF.INET,
                .port = bound_addr.port,
                .addr = @bitCast([4]u8{ 127, 0, 0, 1 }),
            };
            _ = std.c.connect(wake, @ptrCast(&wa), @sizeOf(posix.sockaddr.in));
            _ = std.c.close(wake);
        }
        srv_t.join();
    }

    const url = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}", .{port});
    defer a.free(url);

    var ctx = try ServerCtx.init(a, io, url, root_real, null, &builtin_tools, true, null);
    defer ctx.deinit();
    var cs: mcp_http.CancelSlot = .{};

    // 1. Validation rejects missing worker, mutual exclusion, out-of-range 0/513, and bad types.
    for ([_][]const u8{
        "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_set_max_turns\",\"arguments\":{}}}",
        "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_set_max_turns\",\"arguments\":{\"worker\":\"\"}}}",
        "{\"jsonrpc\":\"2.0\",\"id\":3,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_set_max_turns\",\"arguments\":{\"worker\":\"w1\"}}}",
        "{\"jsonrpc\":\"2.0\",\"id\":4,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_set_max_turns\",\"arguments\":{\"worker\":\"w1\",\"delta\":16,\"max_turns\":64}}}",
        "{\"jsonrpc\":\"2.0\",\"id\":5,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_set_max_turns\",\"arguments\":{\"worker\":\"w1\",\"delta\":0}}}",
        "{\"jsonrpc\":\"2.0\",\"id\":6,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_set_max_turns\",\"arguments\":{\"worker\":\"w1\",\"delta\":513}}}",
        "{\"jsonrpc\":\"2.0\",\"id\":7,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_set_max_turns\",\"arguments\":{\"worker\":\"w1\",\"max_turns\":0}}}",
        "{\"jsonrpc\":\"2.0\",\"id\":8,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_set_max_turns\",\"arguments\":{\"worker\":\"w1\",\"max_turns\":513}}}",
        "{\"jsonrpc\":\"2.0\",\"id\":9,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_set_max_turns\",\"arguments\":{\"worker\":\"w1\",\"delta\":16,\"resume\":\"yes\"}}}",
    }) |bad_req| {
        const resp = (try dispatchJsonRpcLineSync(&ctx, bad_req, &cs)).?;
        defer a.free(resp);
        try expectContains(resp, "\"isError\":true", "agent_set_max_turns:bad_arg");
    }

    // Unknown worker returns WorkerNotFound error.
    {
        const resp = (try dispatchJsonRpcLineSync(
            &ctx,
            "{\"jsonrpc\":\"2.0\",\"id\":10,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_set_max_turns\",\"arguments\":{\"worker\":\"ghost\",\"delta\":32}}}",
            &cs,
        )).?;
        defer a.free(resp);
        try expectContains(resp, "\"isError\":true", "agent_set_max_turns:not_found");
        try expectContains(resp, "WorkerNotFound", "agent_set_max_turns:not_found_tag");
    }

    // 2. Spawn worker (`max_turns = 12`), wait for idle, update via `worker` (`delta`) and `worker_id` alias (`max_turns` + `resume`).
    {
        const sp = (try dispatchJsonRpcLineSync(
            &ctx,
            "{\"jsonrpc\":\"2.0\",\"id\":11,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_spawn\",\"arguments\":{\"name\":\"budgetee\",\"prompt\":\"hi\",\"model\":\"mock\",\"max_turns\":12}}}",
            &cs,
        )).?;
        defer a.free(sp);
        try expectContains(sp, "\"isError\":false", "agent_set_max_turns:spawn");

        const st = (try dispatchJsonRpcLineSync(
            &ctx,
            "{\"jsonrpc\":\"2.0\",\"id\":12,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_status\",\"arguments\":{\"worker_id\":\"budgetee\",\"wait_ms\":3000}}}",
            &cs,
        )).?;
        defer a.free(st);
        try expectContains(st, "idle", "agent_set_max_turns:idle1");

        // Update via `worker` + `delta` (12 -> 44, no resume).
        const up1 = (try dispatchJsonRpcLineSync(
            &ctx,
            "{\"jsonrpc\":\"2.0\",\"id\":13,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_set_max_turns\",\"arguments\":{\"worker\":\"budgetee\",\"delta\":32}}}",
            &cs,
        )).?;
        defer a.free(up1);
        try expectContains(up1, "\"isError\":false", "agent_set_max_turns:up1_ok");
        try expectContains(up1, "\\\"turn_budget\\\":44", "agent_set_max_turns:up1_budget");
        try expectContains(up1, "\\\"max_turns\\\":44", "agent_set_max_turns:up1_max");
        try expectContains(up1, "\\\"resumed\\\":false", "agent_set_max_turns:up1_no_resume");

        // Update via `worker_id` alias + explicit `max_turns: 200` + `resume: true`.
        const up2 = (try dispatchJsonRpcLineSync(
            &ctx,
            "{\"jsonrpc\":\"2.0\",\"id\":14,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_set_max_turns\",\"arguments\":{\"worker_id\":\"budgetee\",\"max_turns\":200,\"resume\":true}}}",
            &cs,
        )).?;
        defer a.free(up2);
        try expectContains(up2, "\"isError\":false", "agent_set_max_turns:up2_ok");
        try expectContains(up2, "\\\"turn_budget\\\":200", "agent_set_max_turns:up2_budget");
        try expectContains(up2, "\\\"max_turns\\\":200", "agent_set_max_turns:up2_max");
        try expectContains(up2, "\\\"resumed\\\":true", "agent_set_max_turns:up2_resumed");

        // Wait for resumed turn to settle to idle, terminate worker, and confirm exited error.
        const st2 = (try dispatchJsonRpcLineSync(
            &ctx,
            "{\"jsonrpc\":\"2.0\",\"id\":15,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_status\",\"arguments\":{\"worker_id\":\"budgetee\",\"wait_ms\":3000}}}",
            &cs,
        )).?;
        defer a.free(st2);
        try expectContains(st2, "idle", "agent_set_max_turns:idle2");

        const term = (try dispatchJsonRpcLineSync(
            &ctx,
            "{\"jsonrpc\":\"2.0\",\"id\":16,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_abort\",\"arguments\":{\"worker_id\":\"budgetee\",\"terminate\":true}}}",
            &cs,
        )).?;
        defer a.free(term);
        try expectContains(term, "\"isError\":false", "agent_set_max_turns:term");

        const after_exit = (try dispatchJsonRpcLineSync(
            &ctx,
            "{\"jsonrpc\":\"2.0\",\"id\":17,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_set_max_turns\",\"arguments\":{\"worker\":\"budgetee\",\"delta\":32}}}",
            &cs,
        )).?;
        defer a.free(after_exit);
        try expectContains(after_exit, "\"isError\":true", "agent_set_max_turns:exited_err");
        try expectContains(after_exit, "WorkerNotRunning", "agent_set_max_turns:exited_tag");
    }
}

test "mcp_stdio: dispatchJsonRpcLineSync never drops a JSON-RPC request id into null on OOM" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    const req = "{\"jsonrpc\":\"2.0\",\"id\":42,\"method\":\"tools/call\",\"params\":{\"name\":\"board_read\",\"arguments\":{}}}";
    var saw_ok = false;
    var fail_idx: usize = 0;
    while (fail_idx < 64) : (fail_idx += 1) {
        var ctx = try ServerCtx.init(a, io, "http://127.0.0.1:1", "/tmp", null, &builtin_tools, false, null);
        defer ctx.deinit();

        var fa = std.testing.FailingAllocator.init(a, .{ .fail_index = fail_idx });
        ctx.allocator = fa.allocator();
        defer ctx.allocator = a;

        var cs: mcp_http.CancelSlot = .{};
        if (dispatchJsonRpcLineSync(&ctx, req, &cs)) |resp_opt| {
            // A request with an id MUST NOT return null (notification / 202 Accepted) on OOM!
            const resp = resp_opt orelse return error.TestUnexpectedResult;
            defer fa.allocator().free(resp);
            try expectContains(resp, "\"id\":42", "oom_id_preserved");
            saw_ok = true;
            break;
        } else |err| {
            try std.testing.expectEqual(error.OutOfMemory, err);
        }
    }
    try std.testing.expect(saw_ok and fail_idx >= 2);

    // Notifications must still return null (never an error response).
    {
        var ctx = try ServerCtx.init(a, io, "http://127.0.0.1:1", "/tmp", null, &builtin_tools, false, null);
        defer ctx.deinit();
        var cs: mcp_http.CancelSlot = .{};
        try std.testing.expectEqual(@as(?[]u8, null), try dispatchJsonRpcLineSync(&ctx, "{\"jsonrpc\":\"2.0\",\"method\":\"notifications/initialized\"}", &cs));
        try std.testing.expectEqual(@as(?[]u8, null), try dispatchJsonRpcLineSync(&ctx, "{\"jsonrpc\":\"2.0\",\"method\":\"custom/notify\"}", &cs));
    }

    // Stdio mode fallback: when a Responder never emits (e.g. OOM inside a tool handler),
    // sendFallbackInternalError writes a valid JSON-RPC -32603 line with zero heap allocations,
    // preserving both short and long (>512 byte) JSON-RPC ids intact.
    {
        var pfd: [2]posix.fd_t = undefined;
        try std.testing.expectEqual(@as(c_int, 0), std.c.pipe(&pfd));
        const rfd = pfd[0];
        const wfd = pfd[1];
        defer _ = std.c.close(rfd);
        const wfile: std.Io.File = .{ .handle = wfd, .flags = .{ .nonblocking = false } };

        var ctx = try ServerCtx.init(a, io, "http://127.0.0.1:1", "/tmp", null, &builtin_tools, false, wfile);
        defer ctx.deinit();

        var long_id_buf: [650]u8 = undefined;
        long_id_buf[0] = '"';
        @memset(long_id_buf[1 .. long_id_buf.len - 1], 'x');
        long_id_buf[long_id_buf.len - 1] = '"';
        const long_id = long_id_buf[0..];

        var fa = std.testing.FailingAllocator.init(a, .{ .fail_index = 0 });
        ctx.allocator = fa.allocator();
        defer ctx.allocator = a;

        var replied = false;
        const resp: Responder = .{ .ctx = &ctx, .id_json = "99", .replied = &replied };
        resp.sendToolText("cannot allocate under OOM", false);
        try std.testing.expect(!replied);
        resp.sendFallbackInternalError();
        try std.testing.expect(replied);

        var long_replied = false;
        const long_resp: Responder = .{ .ctx = &ctx, .id_json = long_id, .replied = &long_replied };
        long_resp.sendFallbackInternalError();
        try std.testing.expect(long_replied);
        _ = std.c.close(wfd);

        const line = (try readLineFromFd(a, rfd)) orelse return error.TestUnexpectedResult;
        defer a.free(line);
        try expectContains(line, "\"id\":99", "fallback_id");
        try expectContains(line, "\"code\":-32603", "fallback_code");

        const long_line = (try readLineFromFd(a, rfd)) orelse return error.TestUnexpectedResult;
        defer a.free(long_line);
        try expectContains(long_line, long_id, "fallback_long_id");
        try expectContains(long_line, "\"code\":-32603", "fallback_long_code");
        var parsed = try std.json.parseFromSlice(std.json.Value, a, long_line, .{});
        defer parsed.deinit();
        try std.testing.expectEqualStrings(long_id[1 .. long_id.len - 1], parsed.value.object.get("id").?.string);
    }
}
