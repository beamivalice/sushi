//! Shared types, constants, turn-budget rules, telemetry, and chat-history primitives
//! for native Sushi MCP workers (MLX-free, host tier).
const std = @import("std");
const workspace_fs = @import("../workspace_fs.zig");
const worker_log = @import("worker_log.zig");

pub const MAX_RECENT_EVENTS: usize = 64;
pub const MAX_EVENT_FIELD_BYTES: usize = 160;
pub const MAX_ASSISTANT_TEXT_BYTES: usize = 128 * 1024;

/// Default per-burst turn budget (`agent_spawn` `max_turns` default).
pub const MAX_TURNS_PER_BURST: u64 = 96;
/// Hard upper bound accepted for `agent_spawn` `max_turns`.
pub const MAX_TURNS_LIMIT: u64 = 256;
/// Hard upper bound accepted for live non-interrupting turn-budget top-ups / `setMaxTurns`.
pub const MAX_TURNS_TOPUP_LIMIT: u64 = 512;
/// Smallest accepted `max_turns` (a burst always gets at least one turn).
pub const MIN_TURNS_PER_BURST: u64 = 1;
/// Fraction of the burst budget after which a one-shot soft wrap-up nudge is injected.
pub const TURNS_NUDGE_NUM: u64 = 4;
pub const TURNS_NUDGE_DEN: u64 = 5;
/// Extra turns granted to a steered worker (bounded, so steers cannot loop forever).
pub const STEER_TURN_EXTENSION: u64 = 8;
pub const MAX_TOOL_CALLS_PER_TURN: usize = 64;

/// Truncates `s` to at most `max_bytes` without splitting a multi-byte UTF-8 codepoint.
pub const truncateUtf8 = workspace_fs.truncateUtf8;

// ── Access Mode & Worker Enums ──────────────────────────────────────────

/// Server-enforced worker privilege tier.
/// - `read_only`: strictly permits ONLY `read_file`, `grep`, `board_post`, `board_read`
///   (blocks `edit_file` and `bash` at both schema-emission and dispatch time).
/// - `full_access`: permits all allowlisted tools including `edit_file` and `bash`.
pub const AccessMode = enum {
    read_only,
    full_access,

    pub fn name(self: AccessMode) []const u8 {
        return switch (self) {
            .read_only => "read_only",
            .full_access => "full_access",
        };
    }

    pub fn parse(s: []const u8) ?AccessMode {
        const trimmed = std.mem.trim(u8, s, " \t\r\n");
        if (std.mem.eql(u8, trimmed, "read_only") or std.mem.eql(u8, trimmed, "ro")) return .read_only;
        if (std.mem.eql(u8, trimmed, "full_access") or std.mem.eql(u8, trimmed, "rw")) return .full_access;
        return null;
    }

    pub fn allowsWriteTools(self: AccessMode) bool {
        return self == .full_access;
    }
};

pub const WorkerState = enum {
    running,
    idle,
    exited,
    @"error",

    pub fn name(self: WorkerState) []const u8 {
        return switch (self) {
            .running => "running",
            .idle => "idle",
            .exited => "exited",
            .@"error" => "error",
        };
    }
};

pub const DeliveryMode = enum {
    auto,
    steer,
    follow_up,
    none,

    pub fn parse(s: []const u8) ?DeliveryMode {
        if (std.mem.eql(u8, s, "auto")) return .auto;
        if (std.mem.eql(u8, s, "steer")) return .steer;
        if (std.mem.eql(u8, s, "follow_up")) return .follow_up;
        if (std.mem.eql(u8, s, "none")) return .none;
        return null;
    }
};

/// Outcome of an atomic board mention delivery (`deliverBoardMessageWithSeq*`).
pub const DeliverOutcome = enum { steered, woken, queued, exited, skipped };

/// State predicate enforced atomically under `mailbox_mu -> tel.mu` during board
/// delivery so concurrent state transitions between pool scan and delivery never
/// wake an idle worker on `@only-actives` or steer a running worker on `@only-idlers`.
pub const StateFilter = enum { any, only_running, only_idle };

// ── Turn Budget Policy ──────────────────────────────────────────────────

/// Turn number (1-based, within the burst) at which the one-shot soft wrap-up nudge fires,
/// or `null` when `max_turns` is too small to be useful (`< 5`).
pub fn nudgeTurnFor(max_turns: u64) ?u64 {
    if (max_turns < 5) return null;
    const at = (max_turns * TURNS_NUDGE_NUM) / TURNS_NUDGE_DEN;
    return @max(@as(u64, 1), @min(at, max_turns));
}

/// Returns true when an already-nudged burst has newly extended runway before the ~80%
/// threshold of `turn_budget`, so `nudged` should reset for a fresh wrap-up notice.
pub fn shouldResetNudge(burst_turns: u64, turn_budget: u64) bool {
    const at = nudgeTurnFor(turn_budget) orelse return false;
    return burst_turns < at;
}

pub const TurnBudgetUpdate = struct {
    delta: ?u64 = null,
    max_turns: ?u64 = null,
    resume_if_idle: bool = false,
};

pub const TurnBudgetResult = struct {
    state: WorkerState,
    burst_turns: u64,
    turn_budget: u64,
    max_turns: u64,
    turns: u64,
    resumed: bool,
};

/// Validates `TurnBudgetUpdate`: requires exactly one of `delta` or `max_turns`, each in
/// `MIN_TURNS_PER_BURST..=MAX_TURNS_TOPUP_LIMIT` (`1..=512`).
pub fn validateTurnBudgetUpdate(opts: TurnBudgetUpdate) error{InvalidTurnBudget}!void {
    const has_delta = opts.delta != null;
    const has_max = opts.max_turns != null;
    if (has_delta == has_max) return error.InvalidTurnBudget;
    if (opts.delta) |d| {
        if (d < MIN_TURNS_PER_BURST or d > MAX_TURNS_TOPUP_LIMIT) return error.InvalidTurnBudget;
    }
    if (opts.max_turns) |mt| {
        if (mt < MIN_TURNS_PER_BURST or mt > MAX_TURNS_TOPUP_LIMIT) return error.InvalidTurnBudget;
    }
}

/// Bounded turn-budget extension granted to a steered worker: steers can never reset the
/// burst budget, so a steered worker cannot loop past `max_turns + STEER_TURN_EXTENSION`.
pub fn extendTurnBudget(budget: u64, max_turns: u64) u64 {
    return @min(budget + STEER_TURN_EXTENSION, max_turns + STEER_TURN_EXTENSION);
}

/// Builds the one-shot soft wrap-up notice injected at `nudgeTurnFor(max_turns)`.
pub fn buildWrapUpNudge(allocator: std.mem.Allocator, max_turns: u64, turns_left: u64) ![]u8 {
    return std.fmt.allocPrint(
        allocator,
        "[wrap-up] You have used ~80% of this burst's turn budget ({d} of {d} turns; ~{d} left). " ++
            "Stop exploring: finish verifying what you have, then post your findings/summary on the board " ++
            "and emit your final answer.",
        .{ max_turns -| turns_left, max_turns, turns_left },
    );
}

// ── Board Hooks ─────────────────────────────────────────────────────────

pub const BoardPostFn = *const fn (
    ctx: *anyopaque,
    allocator: std.mem.Allocator,
    agent: []const u8,
    text: []const u8,
    mode: DeliveryMode,
) anyerror![]u8;

pub const BoardReadFn = *const fn (
    ctx: *anyopaque,
    allocator: std.mem.Allocator,
    since: u64,
    limit: usize,
) anyerror![]u8;

pub const UnreadInfo = struct {
    head: u64 = 0,
    unread_from_others: usize = 0,
    clear_gen: u64 = 0,
};

pub const BoardUnreadFn = *const fn (
    ctx: *anyopaque,
    since_seq: u64,
    self_agent: []const u8,
) UnreadInfo;

pub const BoardHooks = struct {
    ctx: *anyopaque,
    postFn: BoardPostFn,
    readFn: BoardReadFn,
    unreadInfoFn: ?BoardUnreadFn = null,
};

// ── Worker Telemetry ────────────────────────────────────────────────────

/// Shared worker telemetry & status state embedded by `worker_pool.Worker` (and usable standalone in tests).
/// Lock order: `Telemetry.mu` is always a leaf lock (`WorkerPool.mu` -> `mailbox_mu` -> `Telemetry.mu`).
pub const Telemetry = struct {
    allocator: std.mem.Allocator,
    io: std.Io,
    mu: std.Io.Mutex = .init,
    cv: std.Io.Condition = .init,
    state: WorkerState = .running,
    saw_agent_end: bool = false,
    run_had_error: bool = false,
    aborted: bool = false,
    exit_code: ?i32 = null,
    turns: u64 = 0,
    burst_turns: u64 = 0,
    turn_budget: u64 = MAX_TURNS_PER_BURST,
    max_turns: u64 = MAX_TURNS_PER_BURST,
    tool_calls: u64 = 0,
    thinking_chars: usize = 0,
    prompt_tokens: u64 = 0,
    completion_tokens: u64 = 0,
    cached_tokens: u64 = 0,
    last_event_ms: i64 = 0,
    active_tool: ?[]u8 = null,
    active_tool_args: ?[]u8 = null,
    last_error: ?[]u8 = null,
    latest_assistant_text: std.ArrayList(u8) = .empty,
    stream_text_buf: std.ArrayList(u8) = .empty,
    live_thinking_buf: std.ArrayList(u8) = .empty,
    recent_events: std.ArrayList([]u8) = .empty,
    stderr_tail: std.ArrayList(u8) = .empty,
    log: std.atomic.Value(?*worker_log.WorkerLog) = .init(null),

    pub fn getLog(self: *const Telemetry) ?*worker_log.WorkerLog {
        return self.log.load(.acquire);
    }

    pub fn initLog(self: *Telemetry, worker_id: []const u8, worker_name: []const u8) !void {
        if (self.log.load(.acquire) != null) return;
        const wl = try self.allocator.create(worker_log.WorkerLog);
        wl.* = worker_log.WorkerLog.init(self.allocator, self.io, worker_id, worker_name);
        if (self.log.cmpxchgStrong(null, wl, .acq_rel, .acquire) != null) {
            if (wl.logPath()) |lp| {
                if (std.fs.path.isAbsolute(lp)) {
                    std.Io.Dir.deleteFileAbsolute(self.io, lp) catch {};
                } else {
                    std.Io.Dir.cwd().deleteFile(self.io, lp) catch {};
                }
            }
            wl.deinit();
            self.allocator.destroy(wl);
        }
    }

    pub fn appendLog(self: *Telemetry, input: worker_log.AppendInput) void {
        if (self.log.load(.acquire)) |wl| wl.append(input);
    }

    pub fn logPath(self: *const Telemetry) ?[]const u8 {
        return if (self.log.load(.acquire)) |wl| wl.logPath() else null;
    }

    pub fn pushEventLocked(self: *Telemetry, valid_event_json: []const u8) void {
        const copy = self.allocator.dupe(u8, valid_event_json) catch return;
        if (self.recent_events.items.len >= MAX_RECENT_EVENTS) {
            self.allocator.free(self.recent_events.items[0]);
            _ = self.recent_events.orderedRemove(0);
        }
        self.recent_events.append(self.allocator, copy) catch {
            self.allocator.free(copy);
        };
    }

    pub fn setLastErrorLocked(self: *Telemetry, msg: []const u8) void {
        if (self.last_error) |old| self.allocator.free(old);
        const capped = truncateUtf8(msg, 1024);
        self.last_error = self.allocator.dupe(u8, capped) catch null;
    }

    pub fn setActiveToolWithArgsLocked(self: *Telemetry, tool_name: ?[]const u8, args_summary: ?[]const u8) void {
        if (self.active_tool) |old| self.allocator.free(old);
        if (self.active_tool_args) |old| self.allocator.free(old);
        self.active_tool = if (tool_name) |tn| self.allocator.dupe(u8, truncateUtf8(tn, MAX_EVENT_FIELD_BYTES)) catch null else null;
        self.active_tool_args = if (tool_name != null and args_summary != null and args_summary.?.len > 0)
            self.allocator.dupe(u8, worker_log.truncateUtf8(args_summary.?, worker_log.MAX_SUMMARY_BYTES)) catch null
        else
            null;
    }

    pub fn setActiveToolLocked(self: *Telemetry, tool_name: ?[]const u8) void {
        self.setActiveToolWithArgsLocked(tool_name, null);
    }

    /// Maintains a UTF-8-safe rolling tail (up to `MAX_LIVE_STREAM_BYTES = 16 KiB`) of in-progress thinking text.
    pub fn appendLiveThinkingLocked(self: *Telemetry, chunk: []const u8) void {
        const cap = worker_log.MAX_LIVE_STREAM_BYTES;
        if (chunk.len == 0) return;
        if (chunk.len >= cap) {
            self.live_thinking_buf.clearRetainingCapacity();
            const tail = worker_log.tailUtf8(chunk, cap);
            self.live_thinking_buf.appendSlice(self.allocator, tail) catch {};
            return;
        }
        if (self.live_thinking_buf.items.len + chunk.len > cap) {
            const excess = self.live_thinking_buf.items.len + chunk.len - cap;
            var keep_from = excess;
            while (keep_from < self.live_thinking_buf.items.len and
                (self.live_thinking_buf.items[keep_from] & 0xC0) == 0x80) : (keep_from += 1)
            {}
            const remaining = self.live_thinking_buf.items.len - keep_from;
            if (remaining > 0) {
                std.mem.copyForwards(u8, self.live_thinking_buf.items[0..remaining], self.live_thinking_buf.items[keep_from..]);
            }
            self.live_thinking_buf.shrinkRetainingCapacity(remaining);
        }
        self.live_thinking_buf.appendSlice(self.allocator, chunk) catch {};
    }

    pub fn clearLiveThinkingLocked(self: *Telemetry) void {
        self.live_thinking_buf.clearRetainingCapacity();
    }

    pub fn thinkingPreviewLocked(self: *const Telemetry) []const u8 {
        return worker_log.tailUtf8(self.live_thinking_buf.items, worker_log.MAX_THINKING_PREVIEW_BYTES);
    }

    pub fn liveThinkingTextLocked(self: *const Telemetry) []const u8 {
        return worker_log.tailUtf8(self.live_thinking_buf.items, worker_log.MAX_LIVE_STREAM_BYTES);
    }

    pub fn liveAssistantTextLocked(self: *const Telemetry) []const u8 {
        return worker_log.tailUtf8(self.stream_text_buf.items, worker_log.MAX_LIVE_STREAM_BYTES);
    }

    pub fn appendBounded(allocator: std.mem.Allocator, list: *std.ArrayList(u8), chunk: []const u8, cap: usize) void {
        if (list.items.len >= cap) return;
        const take = truncateUtf8(chunk, cap - list.items.len);
        list.appendSlice(allocator, take) catch {};
    }

    pub fn deinit(self: *Telemetry) void {
        const a = self.allocator;
        if (self.active_tool) |t| a.free(t);
        if (self.active_tool_args) |ta| a.free(ta);
        if (self.last_error) |e| a.free(e);
        self.latest_assistant_text.deinit(a);
        self.stream_text_buf.deinit(a);
        self.live_thinking_buf.deinit(a);
        for (self.recent_events.items) |ev| a.free(ev);
        self.recent_events.deinit(a);
        self.stderr_tail.deinit(a);
        if (self.log.swap(null, .acq_rel)) |wl| {
            wl.deinit();
            a.destroy(wl);
        }
    }
};

// ── Append-Only Chat History & Sampling ─────────────────────────────────

pub const ToolCall = struct {
    id: []u8,
    name: []u8,
    arguments: []u8,

    pub fn deinit(self: ToolCall, allocator: std.mem.Allocator) void {
        allocator.free(self.id);
        allocator.free(self.name);
        allocator.free(self.arguments);
    }
};

pub const HistoryMsg = union(enum) {
    system: []u8,
    user: []u8,
    assistant: struct {
        content: ?[]u8,
        tool_calls: []ToolCall,
    },
    tool: struct {
        tool_call_id: []u8,
        content: []u8,
    },

    pub fn deinit(self: HistoryMsg, allocator: std.mem.Allocator) void {
        switch (self) {
            .system => |s| allocator.free(s),
            .user => |s| allocator.free(s),
            .assistant => |asst| {
                if (asst.content) |c| allocator.free(c);
                for (asst.tool_calls) |tc| tc.deinit(allocator);
                allocator.free(asst.tool_calls);
            },
            .tool => |t| {
                allocator.free(t.tool_call_id);
                allocator.free(t.content);
            },
        }
    }
};

/// Unwinds `history` back to `target_len`, freeing every popped message (e.g., an assistant
/// `tool_calls` turn and any partial `.tool` results after a mid-batch OOM).
pub fn rollbackHistoryTo(allocator: std.mem.Allocator, history: *std.ArrayList(HistoryMsg), target_len: usize) void {
    while (history.items.len > target_len) {
        history.pop().?.deinit(allocator);
    }
}

/// Optional per-worker sampling overrides. Every field is `null` by default so the
/// server/model defaults apply and no key is emitted into the chat request body.
pub const SamplingParams = struct {
    temperature: ?f32 = null,
    top_p: ?f32 = null,
    top_k: ?u32 = null,
    min_p: ?f32 = null,
    max_tokens: ?u32 = null,

    /// True when no override is set (request body stays byte-identical to the pre-sampling shape).
    pub fn isEmpty(self: SamplingParams) bool {
        return self.temperature == null and self.top_p == null and self.top_k == null and
            self.min_p == null and self.max_tokens == null;
    }
};

/// Appends only the non-null sampling keys, so omitted fields fall back to server defaults.
/// Rejects non-finite floats so direct Zig callers can never emit invalid JSON.
pub fn appendSamplingJson(allocator: std.mem.Allocator, out: *std.ArrayList(u8), sampling: SamplingParams) !void {
    if (sampling.temperature) |t| {
        if (!std.math.isFinite(t)) return error.InvalidSamplingParam;
        try out.print(allocator, ",\"temperature\":{d}", .{t});
    }
    if (sampling.top_p) |p| {
        if (!std.math.isFinite(p)) return error.InvalidSamplingParam;
        try out.print(allocator, ",\"top_p\":{d}", .{p});
    }
    if (sampling.top_k) |k| try out.print(allocator, ",\"top_k\":{d}", .{k});
    if (sampling.min_p) |m| {
        if (!std.math.isFinite(m)) return error.InvalidSamplingParam;
        try out.print(allocator, ",\"min_p\":{d}", .{m});
    }
    if (sampling.max_tokens) |mt| try out.print(allocator, ",\"max_tokens\":{d}", .{mt});
}

// ── Tool Result, Spawn Config & Mailbox Items ───────────────────────────

pub const ToolExecResult = struct {
    output: []u8,
    is_error: bool,
};

pub const SpawnConfig = struct {
    worker_id: []const u8,
    worker_name: []const u8,
    cwd: []const u8,
    model: []const u8,
    sushi_url: []const u8,
    api_key: ?[]const u8 = null,
    tools: ?[]const u8 = null,
    /// Server-enforced privilege tier (`read_only` strictly blocks `edit_file` & `bash`).
    access_mode: AccessMode = .full_access,
    thinking: ?[]const u8 = null,
    system_prompt: ?[]const u8 = null,
    append_system_prompt: ?[]const u8 = null,
    initial_prompt: []const u8,
    board_hooks: ?BoardHooks = null,
    /// Optional per-worker sampling overrides (all-null = server/model defaults).
    sampling: SamplingParams = .{},
    max_turns: u64 = MAX_TURNS_PER_BURST,
};

pub const QueuedPrompt = struct {
    text: []u8,
    /// `null` for direct user `prompt`/`steer`/`follow_up` commands (NEVER pruned).
    /// `?u64` when delivered verbatim from a board `@mention` at this sequence number, so
    /// (a) `maybeInjectUnreadBoardNotice` never double-notifies for the exact same message and
    /// (b) `pruneStaleBoardMailboxLocked` can drop it once the worker has read past `seq`.
    board_seq: ?u64 = null,
    /// Board `clear_gen` at the time `board_seq` was posted, so stale pre-clear mentions
    /// never advance the post-clear cursor.
    board_clear_gen: u64 = 0,
};

// ── Unit Tests ──────────────────────────────────────────────────────────

test "worker_types: AccessMode parse, name, and allowsWriteTools" {
    try std.testing.expectEqual(AccessMode.read_only, AccessMode.parse("read_only").?);
    try std.testing.expectEqual(AccessMode.read_only, AccessMode.parse(" ro ").?);
    try std.testing.expectEqual(AccessMode.full_access, AccessMode.parse("full_access").?);
    try std.testing.expectEqual(AccessMode.full_access, AccessMode.parse("rw").?);
    try std.testing.expect(AccessMode.parse("admin") == null);
    try std.testing.expect(AccessMode.parse("") == null);
    try std.testing.expectEqualStrings("read_only", AccessMode.read_only.name());
    try std.testing.expectEqualStrings("full_access", AccessMode.full_access.name());
    try std.testing.expect(!AccessMode.read_only.allowsWriteTools());
    try std.testing.expect(AccessMode.full_access.allowsWriteTools());
}
