//! `sushi mcp`: Generalized stdio JSON-RPC 2.0 MCP server (and shared JSON-RPC dispatcher for
//! the optional auto-OFF loopback HTTP MCP listener in `src/mcp/http_server.zig`).
//!
//! Architecture:
//! - Stdio NDJSON JSON-RPC 2.0 transport (`initialize`, `notifications/initialized`, `ping`,
//!   `tools/list`, `tools/call`, `notifications/cancelled`), zero GPU wake (`commandUsesGpu=false`).
//! - Extensible `ToolDef` registry + `Responder` sink so future tools (e.g. `image_to_svg`)
//!   plug into both stdio and HTTP transports with zero duplication.
//! - Direct Sushi server tools (`list_models`, `server_status`, `chat` with stateful `session_id`
//!   transcripts for prefix-cache reuse & workspace-confined `files` reads via `workspace_fs.confinePath`).
//! - Built-in Sushi coding-agent worker pool tools (`agent_spawn`, `agent_steer`, `agent_follow_up`,
//!   `agent_status`, `agent_log`, `agent_abort`, `agent_set_max_turns`), with automatic worker shutdown on EOF/exit.
const std = @import("std");
const builtin = @import("builtin");
pub const posix = std.posix;
const http = @import("../http.zig");
const workspace_fs = @import("../workspace_fs.zig");
const json_text = @import("../text/json_text.zig");
const tool_syntax = @import("../text_chat.zig").tool_syntax;
const mcp_board = @import("board.zig");
const mcp_http = @import("http_client.zig");
const native_worker = @import("native_worker.zig");
const worker_pool = @import("worker_pool.zig");
const worker_types = @import("worker_types.zig");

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
    /// When true, advertise the full legacy 14-tool list in `tools/list` instead of the lean 2-tool (`board` + `fleet`) surface.
    legacy_tools: bool = false,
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

pub const ChatMessage = struct {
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

pub const ExtBoardDeliverHook = struct {
    ctx: *anyopaque,
    deliverFn: *const fn (
        ctx: *anyopaque,
        sender: []const u8,
        seq: u64,
        text: []const u8,
        targets: []const []const u8,
        mention_all: bool,
        mention_only_actives: bool,
        mention_only_idlers: bool,
        mode: worker_pool.DeliveryMode,
    ) worker_pool.DeliverySummary,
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
    /// Optional external-worker mention/broadcast delivery hook (set by `HttpMcpServer.start`).
    ext_deliver_hook: ?ExtBoardDeliverHook = null,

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

    /// Attaches (or clears) the external-worker board delivery hook (called from `HttpMcpServer.start`).
    pub fn setExtBoardDeliverHook(self: *ServerCtx, hook: ?ExtBoardDeliverHook) void {
        self.ext_deliver_hook = hook;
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
        var delivery = self.pool.deliverBoardNotificationWithMode(agent, res.seq, res.clear_gen, text, res.targets, res.mention_all, res.mention_only_actives, res.mention_only_idlers, mode);
        if (self.ext_deliver_hook) |hook| {
            const ext_d = hook.deliverFn(hook.ctx, agent, res.seq, text, res.targets, res.mention_all, res.mention_only_actives, res.mention_only_idlers, mode);
            delivery.steered += ext_d.steered;
            delivery.woken += ext_d.woken;
            delivery.queued += ext_d.queued;
            delivery.failed += ext_d.failed;
        }
        return std.fmt.allocPrint(
            allocator,
            "{{\"seq\":{d},\"head\":{d},\"ts_ms\":{d},\"steered\":{d},\"woken\":{d},\"queued\":{d},\"failed\":{d}}}",
            .{ res.seq, res.head, res.ts_ms, delivery.steered, delivery.woken, delivery.queued, delivery.failed },
        );
    }

    fn toolsSliceMatches(a: []const ToolDef, b: []const ToolDef) bool {
        if (a.len != b.len) return false;
        for (a, b) |x, y| {
            if (!std.mem.eql(u8, x.name, y.name)) return false;
        }
        return true;
    }

    fn isStandardToolTable(tools: []const ToolDef) bool {
        return toolsSliceMatches(tools, &minimal_tools) or
            toolsSliceMatches(tools, minimal_direct_tools) or
            toolsSliceMatches(tools, &builtin_tools) or
            toolsSliceMatches(tools, direct_only_tools);
    }

    pub fn findTool(self: *const ServerCtx, name: []const u8) ?ToolDef {
        for (self.tools) |tool| {
            if (std.mem.eql(u8, tool.name, name)) return tool;
        }
        // Maintain backwards-compatible `tools/call` dispatch across both the lean 2-tool surface
        // (`board`, `fleet`) and legacy tool names (`board_*`, `agent_*`, `list_models`, `server_status`, `chat`)
        // while strictly enforcing `self.allow_files` so `fleet` and `agent_*` are NEVER callable without `--mcp-root`.
        if (!isStandardToolTable(self.tools)) return null;
        const min_set = if (self.allow_files) minimal_tools[0..] else minimal_direct_tools;
        for (min_set) |tool| {
            if (std.mem.eql(u8, tool.name, name)) return tool;
        }
        const leg_set = if (self.allow_files) builtin_tools[0..] else direct_only_tools;
        for (leg_set) |tool| {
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

    pub fn commitSessionTurn(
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

/// Default lean 2-tool MCP interface (~80% smaller schema footprint, clean privilege split):
/// - `board`: all members (`post`, `read`, `wait`).
/// - `fleet`: admin/coordinator ONLY (never exposed to native workers or when `--mcp-root` is unset).
pub const minimal_tools = [_]ToolDef{
    .{
        .name = "board",
        .description = "Shared message board: post messages (auto-routing @name/@all/@only-actives/@only-idlers), read messages (by since or seqs), or long-poll wait at 0% CPU.",
        .input_schema_json = "{\"type\":\"object\",\"required\":[\"action\"],\"properties\":{\"action\":{\"type\":\"string\",\"enum\":[\"post\",\"read\",\"wait\"],\"description\":\"Board operation to perform.\"},\"agent\":{\"type\":\"string\",\"description\":\"Sender or wait identity (for post, defaults to 'coordinator').\"},\"text\":{\"type\":\"string\",\"description\":\"Message body for action='post' (include @name, @all, @only-actives, or @only-idlers).\"},\"delivery\":{\"type\":\"string\",\"enum\":[\"auto\",\"steer\",\"follow_up\",\"none\"],\"default\":\"auto\",\"description\":\"Notification delivery mode for action='post'.\"},\"notify\":{\"type\":\"boolean\",\"default\":true,\"description\":\"Set false as shorthand for delivery='none' on action='post'.\"},\"since\":{\"type\":\"integer\",\"minimum\":0,\"default\":0,\"description\":\"Return/wait for messages with seq > since.\"},\"limit\":{\"type\":\"integer\",\"minimum\":1,\"maximum\":100,\"default\":20,\"description\":\"Maximum messages to return (1..100).\"},\"seqs\":{\"type\":\"array\",\"items\":{\"type\":\"integer\",\"minimum\":1},\"description\":\"Specific message sequence numbers to fetch for action='read'.\"},\"timeout_ms\":{\"type\":\"integer\",\"minimum\":0,\"maximum\":30000,\"default\":30000,\"description\":\"Maximum wait duration in ms for action='wait' (0..30000).\"},\"mention\":{\"type\":\"string\",\"description\":\"Target agent name to wake for on action='wait'.\"},\"mentions_only\":{\"type\":\"boolean\",\"default\":false,\"description\":\"For action='wait', when true and mention is omitted, wake only for @<agent> (default @coordinator) or @all.\"}}}",
        .handler = handleBoardTool,
    },
    .{
        .name = "fleet",
        .description = "Admin/coordinator fleet control: status, models, spawn confined workers (RO/RW, presets, optional git worktree), steer, budget, compact, pause, resume, abort, delete, and log.",
        .input_schema_json = "{\"type\":\"object\",\"required\":[\"action\"],\"properties\":{\"action\":{\"type\":\"string\",\"enum\":[\"status\",\"models\",\"spawn\",\"steer\",\"budget\",\"compact\",\"pause\",\"resume\",\"abort\",\"delete\",\"log\"],\"description\":\"Fleet management action.\"},\"target\":{\"type\":\"string\",\"description\":\"Worker id or name (or 'all' for abort, 'ended' for delete; omit for status list).\"},\"prompt\":{\"type\":\"string\",\"description\":\"Initial task brief for action='spawn'.\"},\"name\":{\"type\":\"string\",\"description\":\"Optional worker name for action='spawn' (auto-generated <adj>-<noun>-<seq> when omitted).\"},\"model\":{\"type\":\"string\",\"description\":\"Optional model id for action='spawn'.\"},\"access\":{\"type\":\"string\",\"enum\":[\"read_only\",\"full_access\"],\"description\":\"Server-enforced access tier for action='spawn' (read_only blocks edit_file/bash).\"},\"preset\":{\"type\":\"string\",\"enum\":[\"coder\",\"reviewer\",\"researcher\"],\"description\":\"Optional project-agnostic role preset for action='spawn'.\"},\"cwd\":{\"type\":\"string\",\"description\":\"Optional workspace-confined subdirectory for action='spawn'.\"},\"worktree\":{\"type\":\"boolean\",\"default\":false,\"description\":\"Create an isolated git worktree under .sushi-worktrees/<name> (full_access only).\"},\"max_turns\":{\"type\":\"integer\",\"minimum\":1,\"maximum\":512,\"description\":\"Per-burst turn budget (1..256 on spawn; 1..512 on budget).\"},\"compact_at\":{\"type\":\"integer\",\"minimum\":0,\"maximum\":98,\"description\":\"Auto-compaction threshold % for action='spawn' (0=off or 50..98, default 90).\"},\"thinking\":{\"type\":\"string\",\"description\":\"Optional reasoning effort for action='spawn'.\"},\"tools\":{\"type\":\"string\",\"description\":\"Optional comma-separated tool allowlist for action='spawn'.\"},\"system_prompt\":{\"type\":\"string\",\"description\":\"Optional full system prompt override for action='spawn'.\"},\"append_system_prompt\":{\"type\":\"string\",\"description\":\"Optional appended system prompt for action='spawn'.\"},\"text\":{\"type\":\"string\",\"description\":\"Steer or follow-up message text for action='steer'.\"},\"interrupt\":{\"type\":\"boolean\",\"default\":false,\"description\":\"Interrupt active turn immediately before steering on action='steer'.\"},\"follow_up\":{\"type\":\"boolean\",\"default\":false,\"description\":\"Queue as follow-up instead of mid-turn steer on action='steer'.\"},\"delta\":{\"type\":\"integer\",\"minimum\":1,\"maximum\":512,\"description\":\"Turns to add on action='budget' (mutually exclusive with max_turns).\"},\"resume\":{\"type\":\"boolean\",\"default\":false,\"description\":\"Wake idle worker after updating budget on action='budget'.\"},\"terminate\":{\"type\":\"boolean\",\"default\":false,\"description\":\"Permanently stop and join worker on action='abort'.\"},\"wait_ms\":{\"type\":\"integer\",\"minimum\":0,\"maximum\":30000,\"description\":\"Wait up to 30000 ms on action='status'.\"},\"max_events\":{\"type\":\"integer\",\"minimum\":1,\"maximum\":64,\"default\":20,\"description\":\"Max recent events on action='status'.\"},\"category\":{\"type\":\"string\",\"enum\":[\"all\",\"lifecycle\",\"thinking\",\"assistant\",\"tool\",\"board\",\"usage\"],\"default\":\"all\",\"description\":\"Category filter for action='log'.\"},\"since\":{\"type\":\"integer\",\"minimum\":0,\"default\":0,\"description\":\"Return log entries with seq > since on action='log'.\"},\"limit\":{\"type\":\"integer\",\"minimum\":1,\"maximum\":512,\"default\":200,\"description\":\"Max log entries on action='log'.\"}}}",
        .handler = handleFleetTool,
    },
};

/// Minimal direct-only subset (no `fleet` tool when `--mcp-root` is unset).
pub const minimal_direct_tools: []const ToolDef = minimal_tools[0..1];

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
        .input_schema_json = "{\"type\":\"object\",\"required\":[\"prompt\"],\"properties\":{\"prompt\":{\"type\":\"string\",\"description\":\"Initial task prompt to send to the worker.\"},\"name\":{\"type\":\"string\",\"description\":\"Optional human-friendly worker name ([a-z0-9][a-z0-9_-]{0,31}, not 'all', 'only-actives', or 'only-idlers') used for @mentions and SUSHI_AGENT_NAME.\"},\"cwd\":{\"type\":\"string\",\"description\":\"Working directory inside the workspace root (defaults to --root).\"},\"model\":{\"type\":\"string\",\"description\":\"Optional Sushi model id (auto-discovers loaded model if omitted).\"},\"tools\":{\"type\":\"string\",\"description\":\"Optional comma-separated tool allowlist (e.g. 'read_file,edit_file,bash,grep,board_post,board_read'; 'grep' may also be named 'search').\"},\"access\":{\"type\":\"string\",\"enum\":[\"read_only\",\"full_access\"],\"default\":\"read_only\",\"description\":\"Server-enforced access tier (defaults to read_only; read_only blocks edit_file/bash).\"},\"thinking\":{\"type\":\"string\",\"description\":\"Optional thinking/reasoning effort level.\"},\"system_prompt\":{\"type\":\"string\",\"description\":\"Optional full system prompt override.\"},\"append_system_prompt\":{\"type\":\"string\",\"description\":\"Optional appended system prompt.\"},\"temperature\":{\"type\":\"number\",\"minimum\":0,\"maximum\":2,\"description\":\"Optional sampling temperature (0.0..2.0). Omitted = model default.\"},\"top_p\":{\"type\":\"number\",\"exclusiveMinimum\":0,\"maximum\":1,\"description\":\"Optional nucleus sampling probability (0.0 < top_p <= 1.0). Omitted = model default.\"},\"top_k\":{\"type\":\"integer\",\"minimum\":0,\"maximum\":10000,\"description\":\"Optional top-k sampling cutoff (0..10000). Omitted = model default.\"},\"min_p\":{\"type\":\"number\",\"minimum\":0,\"maximum\":1,\"description\":\"Optional min-p sampling floor (0.0..1.0). Omitted = model default.\"},\"max_tokens\":{\"type\":\"integer\",\"minimum\":1,\"maximum\":1000000,\"description\":\"Optional per-turn generation cap (1..1000000). Omitted = model default.\"},\"max_turns\":{\"type\":\"integer\",\"minimum\":1,\"maximum\":256,\"default\":96,\"description\":\"Optional per-burst turn budget (1..256, default 96). A soft wrap-up nudge fires at ~80% of the budget.\"}}}",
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

// The response and cancellation key both use the exact wire spelling of numeric IDs.
const rpc_parse_options: std.json.ParseOptions = .{ .parse_numbers = false };

pub fn formatJsonRpcId(allocator: std.mem.Allocator, val: ?std.json.Value) ![]u8 {
    const v = val orelse return try allocator.dupe(u8, "null");
    return switch (v) {
        .integer => |i| try std.fmt.allocPrint(allocator, "{d}", .{i}),
        .float => |f| {
            if (!std.math.isFinite(f)) return allocator.dupe(u8, "null");
            if (f == 0) return allocator.dupe(u8, "0");
            return std.fmt.allocPrint(allocator, "{d}", .{f});
        },
        .number_string => |s| try allocator.dupe(u8, if (tool_syntax.isJsonNumber(s)) s else "null"),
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

pub fn readConfinedFilesBlock(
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
        const real_path = switch (try workspace_fs.confinePath(allocator, io, root, user_path, workspace_fs.repl_policy)) {
            .ok => |p| p,
            .refused => |reason| {
                try err_buf.print(allocator, "File '{s}' refused: {s}", .{ user_path, @tagName(reason) });
                return error.InvalidFiles;
            },
        };
        defer allocator.free(real_path);

        const remaining_total = MAX_CHAT_TOTAL_FILE_BYTES -| total_bytes;
        const read_cap = @min(MAX_CHAT_FILE_BYTES, remaining_total);
        if (read_cap == 0) {
            try err_buf.print(allocator, "Total attached files size exceeds {d} byte limit", .{MAX_CHAT_TOTAL_FILE_BYTES});
            return error.InvalidFiles;
        }

        const contents = workspace_fs.readRegularFileAlloc(allocator, io, real_path, read_cap) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.IsDir, error.NotRegularFile => {
                try err_buf.print(allocator, "File '{s}' refused: not a regular file", .{user_path});
                return error.InvalidFiles;
            },
            else => {
                try err_buf.print(allocator, "Cannot read file '{s}' (cap {d} bytes): {s}", .{ user_path, read_cap, @errorName(err) });
                return error.InvalidFiles;
            },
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
pub fn parseSamplingParams(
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

pub const MaxTurnsParse = union(enum) {
    ok: ?u64,
    err: []const u8,
};

/// Parses the optional `agent_spawn` `max_turns` argument (`integer`, `1..256`, default `96`).
pub fn parseMaxTurnsArg(args: std.json.ObjectMap) MaxTurnsParse {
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

pub const CompactThresholdParse = union(enum) {
    ok: ?u8,
    err: []const u8,
};

/// Parses optional `compact_threshold_pct` or `compact_at` (`0` = off, or `50..98`).
pub fn parseCompactThresholdArg(args: std.json.ObjectMap) CompactThresholdParse {
    const v = args.get("compact_threshold_pct") orelse args.get("compact_at") orelse return .{ .ok = null };
    switch (v) {
        .null => return .{ .ok = null },
        .integer => |n| {
            const pct = std.math.cast(u8, n) orelse return .{ .err = "'compact_threshold_pct' must be 0 or an integer in 50..98" };
            if (!worker_types.isValidCompactThresholdPct(pct)) {
                return .{ .err = "'compact_threshold_pct' must be 0 or an integer in 50..98" };
            }
            return .{ .ok = pct };
        },
        else => return .{ .err = "'compact_threshold_pct' must be 0 or an integer in 50..98" },
    }
}

pub const AccessModeParse = union(enum) {
    ok: ?worker_types.AccessMode,
    err: []const u8,
};

/// Parses optional `access` or `access_mode` (`"read_only"`/`"ro"` or `"full_access"`/`"rw"`).
pub fn parseAccessModeArg(args: std.json.ObjectMap) AccessModeParse {
    const v = args.get("access") orelse args.get("access_mode") orelse return .{ .ok = null };
    switch (v) {
        .null => return .{ .ok = null },
        .string => |s| {
            const trimmed = std.mem.trim(u8, s, " \t\r\n");
            if (trimmed.len == 0) return .{ .ok = null };
            const parsed = worker_types.AccessMode.parse(trimmed) orelse
                return .{ .err = "'access' must be 'read_only' or 'full_access'" };
            return .{ .ok = parsed };
        },
        else => return .{ .err = "'access' must be 'read_only' or 'full_access'" },
    }
}

pub const PresetParse = union(enum) {
    ok: ?worker_pool.RolePreset,
    err: []const u8,
};

/// Parses optional project-agnostic `preset` (`"coder"`, `"reviewer"`, `"researcher"`).
pub fn parsePresetArg(args: std.json.ObjectMap) PresetParse {
    const v = args.get("preset") orelse return .{ .ok = null };
    switch (v) {
        .null => return .{ .ok = null },
        .string => |s| {
            const trimmed = std.mem.trim(u8, s, " \t\r\n");
            if (trimmed.len == 0) return .{ .ok = null };
            const parsed = worker_pool.RolePreset.parse(trimmed) orelse
                return .{ .err = "'preset' must be one of: coder, reviewer, researcher" };
            return .{ .ok = parsed };
        },
        else => return .{ .err = "'preset' must be one of: coder, reviewer, researcher" },
    }
}

fn spawnWorkerFromArgs(
    ctx: *ServerCtx,
    resp_out: Responder,
    args: std.json.ObjectMap,
    cancel_slot: *mcp_http.CancelSlot,
    default_access: ?worker_types.AccessMode,
    query_model_max_context: bool,
    tool_label: []const u8,
) void {
    const a = ctx.allocator;
    ctx.attachBoardHooks();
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

    var compact_pct: u8 = worker_types.DEFAULT_COMPACT_THRESHOLD_PCT;
    switch (parseCompactThresholdArg(args)) {
        .ok => |p| if (p) |v| {
            compact_pct = v;
        },
        .err => |msg| {
            resp_out.sendToolText(msg, true);
            return;
        },
    }

    var preset: ?worker_pool.RolePreset = null;
    switch (parsePresetArg(args)) {
        .ok => |p| preset = p,
        .err => |msg| {
            resp_out.sendToolText(msg, true);
            return;
        },
    }

    var access_mode: ?worker_types.AccessMode = null;
    switch (parseAccessModeArg(args)) {
        .ok => |m| access_mode = m,
        .err => |msg| {
            resp_out.sendToolText(msg, true);
            return;
        },
    }
    if (access_mode == null and preset == null) access_mode = default_access;

    var worktree = false;
    if (args.get("worktree")) |wv| {
        switch (wv) {
            .null => {},
            .bool => |b| worktree = b,
            else => {
                resp_out.sendToolText("'worktree' must be a boolean", true);
                return;
            },
        }
    }

    const res_json = ctx.pool.spawn(.{
        .prompt = prompt,
        .name = getOptString(args, "name"),
        .cwd = getOptString(args, "cwd"),
        .model = getOptString(args, "model"),
        .tools = getOptString(args, "tools"),
        .access_mode = access_mode,
        .preset = preset,
        .worktree = worktree,
        .thinking = getOptString(args, "thinking"),
        .system_prompt = getOptString(args, "system_prompt"),
        .append_system_prompt = getOptString(args, "append_system_prompt"),
        .sampling = sampling,
        .max_turns = max_turns,
        .query_model_max_context = query_model_max_context,
        .compact_threshold_pct = compact_pct,
    }, cancel_slot) catch |err| {
        const msg = std.fmt.allocPrint(a, "{s} failed: {s}", .{ tool_label, @errorName(err) }) catch return;
        defer a.free(msg);
        resp_out.sendToolText(msg, true);
        return;
    };
    defer a.free(res_json);
    resp_out.sendToolText(res_json, false);
}

fn handleAgentSpawn(ctx: *ServerCtx, resp_out: Responder, args_opt: ?std.json.ObjectMap, cancel_slot: *mcp_http.CancelSlot) void {
    const args = args_opt orelse {
        resp_out.sendToolText("Missing arguments object ('prompt' is required)", true);
        return;
    };
    spawnWorkerFromArgs(ctx, resp_out, args, cancel_slot, .read_only, false, "agent_spawn");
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

// ── Minimal 2-Tool MCP Handlers (`board` + `fleet`) ─────────────────────

fn handleBoardTool(ctx: *ServerCtx, resp_out: Responder, args_opt: ?std.json.ObjectMap, cancel_slot: *mcp_http.CancelSlot) void {
    const a = ctx.allocator;
    const args = args_opt orelse {
        resp_out.sendToolText("Missing arguments object ('action' is required: post, read, or wait)", true);
        return;
    };
    const action = getOptString(args, "action") orelse {
        resp_out.sendToolText("'action' must be one of: post, read, wait", true);
        return;
    };

    if (std.mem.eql(u8, action, "post")) {
        const agent = getOptString(args, "agent") orelse mcp_board.COORDINATOR_NAME;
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
            const msg = std.fmt.allocPrint(a, "board post failed: {s}", .{@errorName(err)}) catch return;
            defer a.free(msg);
            resp_out.sendToolText(msg, true);
            return;
        };
        defer a.free(res_json);
        resp_out.sendToolText(res_json, false);
        return;
    }

    if (std.mem.eql(u8, action, "read")) {
        if (args.get("seqs")) |sv| {
            switch (sv) {
                .null => {},
                .array => |arr| {
                    var seqs_buf: [mcp_board.MAX_READ_LIMIT]u64 = undefined;
                    if (arr.items.len > seqs_buf.len) {
                        resp_out.sendToolText("'seqs' may contain at most 100 sequence numbers", true);
                        return;
                    }
                    for (arr.items, 0..) |item, i| {
                        if (item != .integer or item.integer <= 0) {
                            resp_out.sendToolText("'seqs' must be an array of positive integers", true);
                            return;
                        }
                        seqs_buf[i] = std.math.cast(u64, item.integer) orelse {
                            resp_out.sendToolText("'seqs' must be an array of positive integers", true);
                            return;
                        };
                    }
                    const res_json = ctx.board.readSeqsJson(a, seqs_buf[0..arr.items.len]) catch |err| {
                        const msg = std.fmt.allocPrint(a, "board read failed: {s}", .{@errorName(err)}) catch return;
                        defer a.free(msg);
                        resp_out.sendToolText(msg, true);
                        return;
                    };
                    defer a.free(res_json);
                    resp_out.sendToolText(res_json, false);
                    return;
                },
                else => {
                    resp_out.sendToolText("'seqs' must be an array of positive integers", true);
                    return;
                },
            }
        }
        handleBoardRead(ctx, resp_out, args, cancel_slot);
        return;
    }

    if (std.mem.eql(u8, action, "wait")) {
        var since: u64 = 0;
        var mention: ?[]const u8 = null;
        var mentions_only = false;
        var limit: usize = mcp_board.DEFAULT_READ_LIMIT;
        var timeout_ms: u64 = mcp_board.DEFAULT_WAIT_MS;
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
        if (args.get("mentions_only")) |mv| {
            switch (mv) {
                .null => {},
                .bool => |b| mentions_only = b,
                else => {
                    resp_out.sendToolText("'mentions_only' must be a boolean", true);
                    return;
                },
            }
        }
        if (args.get("mention")) |mv| {
            switch (mv) {
                .string => |s| mention = if (s.len > 0) s else null,
                .null => mention = null,
                else => {
                    resp_out.sendToolText("'mention' must be a string", true);
                    return;
                },
            }
        }
        if (mention == null and mentions_only) {
            const agent_opt = getOptString(args, "agent");
            mention = if (agent_opt) |ag| (if (ag.len > 0) ag else mcp_board.COORDINATOR_NAME) else mcp_board.COORDINATOR_NAME;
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
            timeout_ms = @min(parsed, mcp_board.DEFAULT_WAIT_MS);
        }
        const res_json = ctx.board.waitJson(a, since, mention, limit, timeout_ms, cancel_slot) catch |err| {
            const msg = std.fmt.allocPrint(a, "board wait failed: {s}", .{@errorName(err)}) catch return;
            defer a.free(msg);
            resp_out.sendToolText(msg, true);
            return;
        };
        defer a.free(res_json);
        resp_out.sendToolText(res_json, false);
        return;
    }

    resp_out.sendToolText("Invalid 'action' for board tool (expected one of: post, read, wait)", true);
}

fn getFleetTarget(args: std.json.ObjectMap) ?[]const u8 {
    for ([_][]const u8{ "target", "worker_id", "worker", "wid" }) |k| {
        if (getOptString(args, k)) |s| {
            if (s.len > 0) return s;
        }
    }
    return null;
}

fn handleFleetTool(ctx: *ServerCtx, resp_out: Responder, args_opt: ?std.json.ObjectMap, cancel_slot: *mcp_http.CancelSlot) void {
    const a = ctx.allocator;
    if (!ctx.allow_files) {
        resp_out.sendToolText("fleet tool requires --mcp-root", true);
        return;
    }
    const args = args_opt orelse {
        resp_out.sendToolText("Missing arguments object ('action' is required)", true);
        return;
    };
    const action = getOptString(args, "action") orelse {
        resp_out.sendToolText("'action' must be one of: status, models, spawn, steer, budget, compact, pause, resume, abort, delete, log", true);
        return;
    };

    if (std.mem.eql(u8, action, "models")) {
        handleListModels(ctx, resp_out, args, cancel_slot);
        return;
    }

    if (std.mem.eql(u8, action, "status")) {
        var wid: ?[]const u8 = getFleetTarget(args);
        if (wid) |w| if (std.mem.eql(u8, w, "all")) {
            wid = null;
        };
        var wait_ms: u64 = 0;
        var max_events: usize = 20;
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
        const res_json = ctx.pool.status(wid, wait_ms, max_events, cancel_slot) catch |err| {
            const msg = std.fmt.allocPrint(a, "fleet status failed: {s}", .{@errorName(err)}) catch return;
            defer a.free(msg);
            resp_out.sendToolText(msg, true);
            return;
        };
        defer a.free(res_json);
        resp_out.sendToolText(res_json, false);
        return;
    }

    if (std.mem.eql(u8, action, "spawn")) {
        spawnWorkerFromArgs(ctx, resp_out, args, cancel_slot, .read_only, true, "fleet spawn");
        return;
    }

    if (std.mem.eql(u8, action, "steer")) {
        const target = getFleetTarget(args) orelse {
            resp_out.sendToolText("'target' must be a non-empty string", true);
            return;
        };
        const text = getOptString(args, "text") orelse getOptString(args, "message") orelse {
            resp_out.sendToolText("'text' must be a non-empty string", true);
            return;
        };
        var follow_up = false;
        if (args.get("follow_up")) |fv| {
            switch (fv) {
                .null => {},
                .bool => |b| follow_up = b,
                else => {
                    resp_out.sendToolText("'follow_up' must be a boolean", true);
                    return;
                },
            }
        }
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
        const res_json = (if (follow_up)
            ctx.pool.followUp(target, text)
        else
            ctx.pool.steer(target, text, interrupt)) catch |err| {
            const msg = std.fmt.allocPrint(a, "fleet steer failed: {s}", .{@errorName(err)}) catch return;
            defer a.free(msg);
            resp_out.sendToolText(msg, true);
            return;
        };
        defer a.free(res_json);
        resp_out.sendToolText(res_json, false);
        return;
    }

    if (std.mem.eql(u8, action, "budget")) {
        const target = getFleetTarget(args) orelse {
            resp_out.sendToolText("'target' must be a non-empty string", true);
            return;
        };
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
        const res_json = ctx.pool.updateTurnBudget(target, .{
            .delta = delta,
            .max_turns = max_turns,
            .resume_if_idle = resume_if_idle,
        }) catch |err| {
            const msg = std.fmt.allocPrint(a, "fleet budget failed: {s}", .{@errorName(err)}) catch return;
            defer a.free(msg);
            resp_out.sendToolText(msg, true);
            return;
        };
        defer a.free(res_json);
        resp_out.sendToolText(res_json, false);
        return;
    }

    if (std.mem.eql(u8, action, "compact")) {
        const target = getFleetTarget(args) orelse {
            resp_out.sendToolText("'target' must be a non-empty string", true);
            return;
        };
        const res_json = ctx.pool.compactWorker(target) catch |err| {
            const msg = std.fmt.allocPrint(a, "fleet compact failed: {s}", .{@errorName(err)}) catch return;
            defer a.free(msg);
            resp_out.sendToolText(msg, true);
            return;
        };
        defer a.free(res_json);
        resp_out.sendToolText(res_json, false);
        return;
    }

    if (std.mem.eql(u8, action, "pause")) {
        const target = getFleetTarget(args) orelse {
            resp_out.sendToolText("'target' must be a non-empty string", true);
            return;
        };
        const res_json = ctx.pool.pauseWorker(target) catch |err| {
            const msg = std.fmt.allocPrint(a, "fleet pause failed: {s}", .{@errorName(err)}) catch return;
            defer a.free(msg);
            resp_out.sendToolText(msg, true);
            return;
        };
        defer a.free(res_json);
        resp_out.sendToolText(res_json, false);
        return;
    }

    if (std.mem.eql(u8, action, "resume")) {
        const target = getFleetTarget(args) orelse {
            resp_out.sendToolText("'target' must be a non-empty string", true);
            return;
        };
        const res_json = ctx.pool.resumeWorker(target) catch |err| {
            const msg = std.fmt.allocPrint(a, "fleet resume failed: {s}", .{@errorName(err)}) catch return;
            defer a.free(msg);
            resp_out.sendToolText(msg, true);
            return;
        };
        defer a.free(res_json);
        resp_out.sendToolText(res_json, false);
        return;
    }

    if (std.mem.eql(u8, action, "abort")) {
        const target = getFleetTarget(args) orelse {
            resp_out.sendToolText("'target' must be a non-empty string (worker id/name or 'all')", true);
            return;
        };
        if (std.mem.eql(u8, target, "all")) {
            const res_json = ctx.pool.abortAll() catch |err| {
                const msg = std.fmt.allocPrint(a, "fleet abort failed: {s}", .{@errorName(err)}) catch return;
                defer a.free(msg);
                resp_out.sendToolText(msg, true);
                return;
            };
            defer a.free(res_json);
            resp_out.sendToolText(res_json, false);
            return;
        }
        var terminate = false;
        if (args.get("terminate")) |tv| {
            switch (tv) {
                .null => {},
                .bool => |b| terminate = b,
                else => {
                    resp_out.sendToolText("'terminate' must be a boolean", true);
                    return;
                },
            }
        }
        const res_json = ctx.pool.abort(target, terminate) catch |err| {
            const msg = std.fmt.allocPrint(a, "fleet abort failed: {s}", .{@errorName(err)}) catch return;
            defer a.free(msg);
            resp_out.sendToolText(msg, true);
            return;
        };
        defer a.free(res_json);
        resp_out.sendToolText(res_json, false);
        return;
    }

    if (std.mem.eql(u8, action, "delete")) {
        const target = getFleetTarget(args) orelse {
            resp_out.sendToolText("'target' must be a non-empty string (worker id/name or 'ended')", true);
            return;
        };
        const res_json = ctx.pool.deleteWorker(target) catch |err| {
            const msg = std.fmt.allocPrint(a, "fleet delete failed: {s}", .{@errorName(err)}) catch return;
            defer a.free(msg);
            resp_out.sendToolText(msg, true);
            return;
        };
        defer a.free(res_json);
        resp_out.sendToolText(res_json, false);
        return;
    }

    if (std.mem.eql(u8, action, "log")) {
        const target = getFleetTarget(args) orelse {
            resp_out.sendToolText("'target' must be a non-empty string", true);
            return;
        };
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
        const res_json = ctx.pool.workerLog(a, target, category_opt, since, limit_opt) catch |err| {
            const msg = std.fmt.allocPrint(a, "fleet log failed: {s}", .{@errorName(err)}) catch return;
            defer a.free(msg);
            resp_out.sendToolText(msg, true);
            return;
        };
        defer a.free(res_json);
        resp_out.sendToolText(res_json, false);
        return;
    }

    resp_out.sendToolText("Invalid 'action' for fleet tool (expected one of: status, models, spawn, steer, budget, compact, pause, resume, abort, delete, log)", true);
}

// ── Shared Tool Call Execution & Sync Dispatch (used by both stdio & HTTP MCP) ──

// Sync dispatch reuses the envelope tree. Restore normal JSON types only inside tool
// arguments, using an explicit stack so nested client input cannot exhaust the call stack.
fn parseToolNumbers(a: std.mem.Allocator, root: std.json.ObjectMap) !void {
    const params = root.get("params") orelse return;
    if (params != .object) return;
    const args = params.object.get("arguments") orelse return;
    if (args != .object) return;

    var pending: std.ArrayList([]std.json.Value) = .empty;
    defer pending.deinit(a);
    var values = args.object.values();
    while (true) {
        for (values) |*value| switch (value.*) {
            .number_string => |s| value.* = std.json.Value.parseFromNumberSlice(s),
            .array => |array| try pending.append(a, array.items),
            .object => |obj| try pending.append(a, obj.values()),
            else => {},
        };
        values = pending.pop() orelse break;
    }
}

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

    var parsed = std.json.parseFromSlice(std.json.Value, a, trimmed, rpc_parse_options) catch |err| {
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
        try parseToolNumbers(a, root);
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
        } else if (std.mem.eql(u8, a, "--mcp-legacy-tools")) {
            opts.legacy_tools = true;
        } else if (std.mem.eql(u8, a, "--help") or std.mem.eql(u8, a, "-h")) {
            return error.HelpRequested;
        } else {
            return error.InvalidArgument;
        }
    }
    return opts;
}

pub const usage_text =
    \\Usage: sushi mcp [--url http://127.0.0.1:12345] [--root <dir>] [--api-key <key>] [--mcp-legacy-tools]
    \\
    \\Runs a workspace-confined stdio JSON-RPC 2.0 MCP server backed by a running `sushi serve`
    \\instance (zero GPU wake).
    \\
    \\Default Tools (lean 2-tool interface):
    \\  board             Shared message board: action=post|read|wait (auto-routes @mentions, supports seqs & mentions_only)
    \\  fleet             Admin/coordinator fleet control: action=status|models|spawn|steer|budget|compact|pause|resume|abort|delete|log
    \\
    \\Legacy Tool Dispatch (always accepted on tools/call; pass --mcp-legacy-tools to advertise in tools/list):
    \\  list_models, server_status, chat, board_post, board_read, board_wait, board_clear,
    \\  agent_spawn, agent_steer, agent_follow_up, agent_status, agent_log, agent_abort, agent_set_max_turns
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
    const advertised: []const ToolDef = if (opts.legacy_tools) &builtin_tools else &minimal_tools;
    try runWithFiles(allocator, io, opts, advertised, std.Io.File.stdin(), stdout_f);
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

        var parsed = std.json.parseFromSlice(std.json.Value, allocator, line, rpc_parse_options) catch {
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
