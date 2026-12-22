//! Shared types, constants, turn-budget rules, telemetry, and chat-history primitives
//! for native Sushi MCP workers (MLX-free, host tier).
const std = @import("std");
const workspace_fs = @import("../workspace_fs.zig");
const worker_log = @import("worker_log.zig");

const runtime_state = @import("../runtime_state.zig");

/// Process-wide Board setting sampled once per native worker turn (backed by `runtime_state.state_cell`).
pub inline fn thinkingWatchdogChars() *std.atomic.Value(usize) {
    return &runtime_state.shared().thinking_watchdog_chars;
}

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

/// Default context window size used when `/v1/models` `max_model_len` is absent or omitted.
pub const DEFAULT_MAX_CONTEXT_TOKENS: u64 = 131_072;
/// Default auto-compaction trigger threshold (% of `max_context_tokens`). `0` disables auto-compact.
pub const DEFAULT_COMPACT_THRESHOLD_PCT: u8 = 90;
pub const MIN_COMPACT_THRESHOLD_PCT: u8 = 50;
pub const MAX_COMPACT_THRESHOLD_PCT: u8 = 98;
/// Default HTTP timeout (seconds) for compaction summarization requests.
pub const DEFAULT_COMPACT_TIMEOUT_SEC: i64 = 30;
pub const MAX_COMPACT_MODEL_BYTES: usize = 128;
pub const MAX_CWD_REL_BYTES: usize = 256;

/// Returns true when `pct` is `0` (disabled) or in `50..=98`.
pub fn isValidCompactThresholdPct(pct: u8) bool {
    return pct == 0 or (pct >= MIN_COMPACT_THRESHOLD_PCT and pct <= MAX_COMPACT_THRESHOLD_PCT);
}

/// Normalizes an auto-compaction threshold percentage (`0` stays `0`, otherwise clamped to `50..=98`).
pub fn normalizeCompactThresholdPct(pct: u8) u8 {
    if (pct == 0) return 0;
    return @min(@max(pct, MIN_COMPACT_THRESHOLD_PCT), MAX_COMPACT_THRESHOLD_PCT);
}

/// Computes `(context_tokens * 100) / max_context_tokens` clamped to `0..=100` (overflow-safe).
pub fn computeCtxPct(context_tokens: u64, max_context_tokens: u64) u8 {
    if (max_context_tokens == 0 or context_tokens == 0) return 0;
    const pct = (@as(u128, context_tokens) * 100) / @as(u128, max_context_tokens);
    return if (pct >= 100) 100 else @intCast(pct);
}

/// Returns true when auto-compaction is enabled (`threshold_pct > 0`) and `context_tokens`
/// has reached or exceeded `threshold_pct`% of `max_context_tokens` (exact `u128` cross-multiply).
pub fn shouldAutoCompact(context_tokens: u64, max_context_tokens: u64, threshold_pct: u8) bool {
    if (threshold_pct == 0 or max_context_tokens == 0 or context_tokens == 0) return false;
    return @as(u128, context_tokens) * 100 >= @as(u128, max_context_tokens) * @as(u128, threshold_pct);
}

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
    paused,
    exited,
    @"error",

    pub fn name(self: WorkerState) []const u8 {
        return switch (self) {
            .running => "running",
            .idle => "idle",
            .paused => "paused",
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

/// Optional resolver callback selecting the compaction model for `primary_model`.
/// Writes the resolved model ID into `out_buf` and returns the active slice, or returns
/// `null` to fall back to `primary_model`. Keeps `compactor.zig` decoupled and MLX-free.
pub const FastModelResolveFn = *const fn (
    ctx: *anyopaque,
    primary_model: []const u8,
    out_buf: []u8,
) ?[]const u8;

pub const FastModelResolver = struct {
    ctx: *anyopaque,
    resolveFn: FastModelResolveFn,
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
    /// Model's maximum context length (`max_model_len` from `/v1/models` or `SpawnConfig`).
    max_context_tokens: u64 = DEFAULT_MAX_CONTEXT_TOKENS,
    /// Active conversation context size (latest turn's prompt tokens or post-compaction estimate).
    context_tokens: u64 = 0,
    /// Active context percentage `(context_tokens * 100) / max_context_tokens`, clamped `0..=100`.
    ctx_pct: u8 = 0,
    /// Auto-compaction threshold (`0` = disabled, else `50..=98`, default `90`).
    compact_threshold_pct: u8 = DEFAULT_COMPACT_THRESHOLD_PCT,
    /// Lifetime completed compaction count (including deterministic fallbacks).
    compactions: u32 = 0,
    /// True while a compaction pass is actively executing.
    compacting: bool = false,
    last_compact_model: [MAX_COMPACT_MODEL_BYTES]u8 = @splat(0),
    last_compact_model_len: usize = 0,
    /// Relative working subdirectory inside the board workspace root (e.g. `"packages/api"`).
    cwd_rel: [MAX_CWD_REL_BYTES]u8 = @splat(0),
    cwd_rel_len: usize = 0,
    /// Monotonic awake timestamp (ms) when `active_tool` started (`null` when no tool is running).
    active_tool_started_ms: ?i64 = null,
    /// Elapsed seconds of the currently running tool (refreshed via `refreshStallSecLocked`).
    stall_sec: u64 = 0,
    /// Accumulated time (ms) spent in `.running` across closed stretches.
    active_ms: u64 = 0,
    /// Monotonic awake timestamp (ms) when the current `.running` stretch started (`null` when not running).
    active_started_ms: ?i64 = null,
    last_event_ms: i64 = 0,
    active_tool: ?[]u8 = null,
    active_tool_args: ?[]u8 = null,
    last_error: ?[]u8 = null,
    latest_assistant_text: std.ArrayList(u8) = .empty,
    stream_text_buf: std.ArrayList(u8) = .empty,
    live_thinking_buf: std.ArrayList(u8) = .empty,
    /// Head offset into `live_thinking_buf` marking the start of the live window.
    live_thinking_start: usize = 0,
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

    pub fn appendCompactionLog(
        self: *Telemetry,
        turn: u64,
        meta: worker_log.CompactionMeta,
        elapsed_ms: i64,
        detail_text: ?[]const u8,
    ) void {
        if (self.log.load(.acquire)) |wl| wl.appendCompaction(turn, meta, elapsed_ms, detail_text);
    }

    pub fn lastCompactModelLocked(self: *const Telemetry) []const u8 {
        return self.last_compact_model[0..self.last_compact_model_len];
    }

    pub fn setLastCompactModelLocked(self: *Telemetry, model: []const u8) void {
        const clean = truncateUtf8(model, self.last_compact_model.len);
        @memcpy(self.last_compact_model[0..clean.len], clean);
        self.last_compact_model_len = clean.len;
    }

    pub fn cwdRelLocked(self: *const Telemetry) []const u8 {
        return self.cwd_rel[0..self.cwd_rel_len];
    }

    pub fn setCwdRelLocked(self: *Telemetry, rel: []const u8) void {
        const clean = truncateUtf8(rel, self.cwd_rel.len);
        @memcpy(self.cwd_rel[0..clean.len], clean);
        self.cwd_rel_len = clean.len;
    }

    pub fn updateContextLocked(self: *Telemetry, cur_context_tokens: u64) void {
        self.context_tokens = cur_context_tokens;
        self.ctx_pct = computeCtxPct(cur_context_tokens, self.max_context_tokens);
    }

    /// Computes live elapsed seconds for the currently running tool (`0` if idle / no tool running).
    pub fn currentStallSecLocked(self: *const Telemetry) u64 {
        if (self.active_tool == null) return 0;
        const started_ms = self.active_tool_started_ms orelse return 0;
        const now_ms = std.Io.Timestamp.now(self.io, .awake).toMilliseconds();
        const elapsed_ms = @max(@as(i64, 0), now_ms - started_ms);
        return @intCast(@divTrunc(elapsed_ms, 1000));
    }

    /// Sets `state`, starting/stopping the active-time stopwatch on `.running` transitions.
    pub fn setStateLocked(self: *Telemetry, next: WorkerState) void {
        const was_running = self.state == .running;
        if (was_running != (next == .running) or self.active_started_ms != null or next == .running) {
            const now_ms = std.Io.Timestamp.now(self.io, .awake).toMilliseconds();
            self.advanceActiveLocked(next, now_ms);
        }
        self.state = next;
    }

    fn advanceActiveLocked(self: *Telemetry, next: WorkerState, now_ms: i64) void {
        if (next == .running) {
            if (self.active_started_ms == null) self.active_started_ms = now_ms;
        } else if (self.active_started_ms) |started_ms| {
            self.active_ms += @intCast(@max(@as(i64, 0), now_ms - started_ms));
            self.active_started_ms = null;
        }
    }

    /// Total active (`.running`) seconds including the live stretch.
    pub fn activeSecLocked(self: *const Telemetry) u64 {
        var live_ms: u64 = 0;
        if (self.state == .running) {
            if (self.active_started_ms) |started_ms| {
                const now_ms = std.Io.Timestamp.now(self.io, .awake).toMilliseconds();
                live_ms = @intCast(@max(@as(i64, 0), now_ms - started_ms));
            }
        }
        return (self.active_ms + live_ms) / 1000;
    }

    /// Refreshes and returns `self.stall_sec` from `active_tool_started_ms`.
    pub fn refreshStallSecLocked(self: *Telemetry) u64 {
        self.stall_sec = self.currentStallSecLocked();
        return self.stall_sec;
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

    pub fn clearLastErrorLocked(self: *Telemetry) void {
        if (self.last_error) |old| {
            self.allocator.free(old);
            self.last_error = null;
        }
    }

    pub fn setActiveToolWithArgsLocked(self: *Telemetry, tool_name: ?[]const u8, args_summary: ?[]const u8) void {
        if (self.active_tool) |old| self.allocator.free(old);
        if (self.active_tool_args) |old| self.allocator.free(old);
        self.active_tool = if (tool_name) |tn| self.allocator.dupe(u8, truncateUtf8(tn, MAX_EVENT_FIELD_BYTES)) catch null else null;
        self.active_tool_args = if (tool_name != null and args_summary != null and args_summary.?.len > 0)
            self.allocator.dupe(u8, worker_log.truncateUtf8(args_summary.?, worker_log.MAX_SUMMARY_BYTES)) catch null
        else
            null;
        if (self.active_tool != null) {
            self.active_tool_started_ms = std.Io.Timestamp.now(self.io, .awake).toMilliseconds();
            self.stall_sec = 0;
        } else {
            self.active_tool_started_ms = null;
            self.stall_sec = 0;
        }
    }

    pub fn setActiveToolLocked(self: *Telemetry, tool_name: ?[]const u8) void {
        self.setActiveToolWithArgsLocked(tool_name, null);
    }

    /// Maintains a UTF-8-safe rolling tail (up to `MAX_LIVE_STREAM_BYTES = 16 KiB`) of in-progress thinking text.
    ///
    /// Appends land at the buffer tail and the window is advanced with the `live_thinking_start`
    /// head offset, so a per-delta append costs only the append instead of a 16 KiB `memmove`.
    /// The buffer is compacted back to `start = 0` only once it reaches 2x the window, which
    /// amortizes the move to roughly one copy per 16 KiB of streamed text.
    pub fn appendLiveThinkingLocked(self: *Telemetry, chunk: []const u8) void {
        const cap = worker_log.MAX_LIVE_STREAM_BYTES;
        if (chunk.len == 0) return;
        if (chunk.len >= cap) {
            self.live_thinking_buf.clearRetainingCapacity();
            self.live_thinking_start = 0;
            const tail = worker_log.tailUtf8(chunk, cap);
            self.live_thinking_buf.appendSlice(self.allocator, tail) catch {};
            return;
        }
        const tail_off = self.live_thinking_start;
        self.live_thinking_buf.appendSlice(self.allocator, chunk) catch {};
        const live_len = self.live_thinking_buf.items.len - tail_off;
        if (live_len <= cap) return;

        // Drop whole UTF-8 sequences only: advance the window start past continuation bytes.
        var start = tail_off + (live_len - cap);
        const items = self.live_thinking_buf.items;
        while (start < items.len and (items[start] & 0xC0) == 0x80) : (start += 1) {}
        self.live_thinking_start = start;

        if (items.len >= 2 * cap) {
            const remaining = items.len - start;
            if (remaining > 0) {
                std.mem.copyForwards(u8, items[0..remaining], items[start..]);
            }
            self.live_thinking_buf.shrinkRetainingCapacity(remaining);
            self.live_thinking_start = 0;
        }
    }

    pub fn clearLiveThinkingLocked(self: *Telemetry) void {
        self.live_thinking_buf.clearRetainingCapacity();
        self.live_thinking_start = 0;
    }

    pub fn thinkingPreviewLocked(self: *const Telemetry) []const u8 {
        return worker_log.tailUtf8(self.liveThinkingLocked(), worker_log.MAX_THINKING_PREVIEW_BYTES);
    }

    pub fn liveThinkingTextLocked(self: *const Telemetry) []const u8 {
        return worker_log.tailUtf8(self.liveThinkingLocked(), worker_log.MAX_LIVE_STREAM_BYTES);
    }

    /// The live thinking window (`items[start..]`) without any further truncation.
    pub fn liveThinkingLocked(self: *const Telemetry) []const u8 {
        return self.live_thinking_buf.items[self.live_thinking_start..];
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
    /// Optional explicit model context limit (`null` -> default 131072, or queried from `/v1/models`
    /// when `query_model_max_context` is true).
    max_context_tokens: ?u64 = null,
    /// When true and `max_context_tokens` is null, query `/v1/models` `max_model_len` at startup.
    query_model_max_context: bool = false,
    /// Auto-compaction threshold percentage (`0` = off, or `50..=98`, default `90`).
    compact_threshold_pct: u8 = DEFAULT_COMPACT_THRESHOLD_PCT,
    /// Relative subdir inside the workspace root for UI telemetry (optional).
    cwd_rel: ?[]const u8 = null,
    /// Optional fast-model resolver hook used by `compactor.zig` (falls back to `model`).
    fast_model_resolver: ?FastModelResolver = null,
    /// HTTP timeout (seconds) for compaction summarization requests (default 30s).
    compact_timeout_sec: i64 = DEFAULT_COMPACT_TIMEOUT_SEC,
};

pub const QueuedPrompt = struct {
    is_watchdog_nudge: bool = false,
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

test "worker_types: WorkerState.paused, context math, compact threshold validation, and telemetry helpers" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    try std.testing.expectEqualStrings("paused", WorkerState.paused.name());

    // Threshold validation & normalization.
    try std.testing.expect(isValidCompactThresholdPct(0));
    try std.testing.expect(isValidCompactThresholdPct(50));
    try std.testing.expect(isValidCompactThresholdPct(90));
    try std.testing.expect(isValidCompactThresholdPct(98));
    try std.testing.expect(!isValidCompactThresholdPct(1));
    try std.testing.expect(!isValidCompactThresholdPct(49));
    try std.testing.expect(!isValidCompactThresholdPct(99));
    try std.testing.expectEqual(@as(u8, 0), normalizeCompactThresholdPct(0));
    try std.testing.expectEqual(@as(u8, 50), normalizeCompactThresholdPct(20));
    try std.testing.expectEqual(@as(u8, 90), normalizeCompactThresholdPct(90));
    try std.testing.expectEqual(@as(u8, 98), normalizeCompactThresholdPct(100));

    // Context percentage clamping & auto-compact trigger math.
    try std.testing.expectEqual(@as(u8, 0), computeCtxPct(0, 1000));
    try std.testing.expectEqual(@as(u8, 0), computeCtxPct(500, 0));
    try std.testing.expectEqual(@as(u8, 89), computeCtxPct(899, 1000));
    try std.testing.expectEqual(@as(u8, 90), computeCtxPct(900, 1000));
    try std.testing.expectEqual(@as(u8, 100), computeCtxPct(2500, 1000));
    try std.testing.expect(!shouldAutoCompact(899, 1000, 90));
    try std.testing.expect(shouldAutoCompact(900, 1000, 90));
    try std.testing.expect(!shouldAutoCompact(999, 1000, 0));
    try std.testing.expect(!shouldAutoCompact(0, 1, 90));
    try std.testing.expect(!shouldAutoCompact(89, 99, 90));
    try std.testing.expect(shouldAutoCompact(90, 99, 90));

    // Telemetry context, model, cwd_rel, and active-tool stall helpers.
    var tel: Telemetry = .{ .allocator = a, .io = io };
    defer tel.deinit();
    tel.max_context_tokens = 1000;
    tel.updateContextLocked(920);
    try std.testing.expectEqual(@as(u64, 920), tel.context_tokens);
    try std.testing.expectEqual(@as(u8, 92), tel.ctx_pct);

    tel.setLastCompactModelLocked("fast-mini-4bpw");
    try std.testing.expectEqualStrings("fast-mini-4bpw", tel.lastCompactModelLocked());
    tel.setCwdRelLocked("services/api");
    try std.testing.expectEqualStrings("services/api", tel.cwdRelLocked());

    try std.testing.expectEqual(@as(u64, 0), tel.currentStallSecLocked());
    tel.setActiveToolWithArgsLocked("bash", "pytest");
    try std.testing.expect(tel.active_tool_started_ms != null);
    tel.active_tool_started_ms = tel.active_tool_started_ms.? - 125_000;
    try std.testing.expect(tel.refreshStallSecLocked() >= 125);
    tel.setActiveToolLocked(null);
    try std.testing.expectEqual(@as(?i64, null), tel.active_tool_started_ms);
    try std.testing.expectEqual(@as(u64, 0), tel.currentStallSecLocked());
    try std.testing.expectEqual(@as(u64, 0), tel.stall_sec);
}

test "worker_types: active time stopwatch accumulates only while running" {
    var tel: Telemetry = .{ .allocator = std.testing.allocator, .io = std.testing.io, .state = .idle };
    try std.testing.expectEqual(@as(u64, 0), tel.activeSecLocked());

    tel.setStateLocked(.running);
    try std.testing.expect(tel.active_started_ms != null);
    // Rewind the stretch start to simulate 90s of running.
    tel.active_started_ms = tel.active_started_ms.? - 90_000;
    try std.testing.expect(tel.activeSecLocked() >= 90);

    tel.setStateLocked(.paused);
    try std.testing.expect(tel.active_started_ms == null);
    const frozen = tel.activeSecLocked();
    try std.testing.expect(frozen >= 90 and frozen < 100);
    try std.testing.expectEqual(frozen, tel.activeSecLocked());

    tel.setStateLocked(.running);
    tel.active_started_ms = tel.active_started_ms.? - 60_000;
    try std.testing.expect(tel.activeSecLocked() >= frozen + 60);

    tel.setStateLocked(.exited);
    const final = tel.activeSecLocked();
    try std.testing.expect(final >= frozen + 60);
    try std.testing.expectEqual(final, tel.activeSecLocked());

    // Future start timestamp (clock skew) clamps to 0.
    var skew: Telemetry = .{ .allocator = std.testing.allocator, .io = std.testing.io, .state = .idle };
    skew.setStateLocked(.running);
    skew.active_started_ms = skew.active_started_ms.? + 1_000_000;
    try std.testing.expectEqual(@as(u64, 0), skew.activeSecLocked());
    skew.setStateLocked(.idle);
    try std.testing.expectEqual(@as(u64, 0), skew.active_ms);
}

test "worker_types: live thinking window keeps only the UTF-8-safe tail" {
    var tel: Telemetry = .{ .allocator = std.testing.allocator, .io = std.testing.io };
    defer tel.deinit();
    const cap = worker_log.MAX_LIVE_STREAM_BYTES;

    tel.appendLiveThinkingLocked("hello");
    try std.testing.expectEqualStrings("hello", tel.liveThinkingTextLocked());
    try std.testing.expectEqualStrings("hello", tel.thinkingPreviewLocked());
    try std.testing.expectEqual(@as(usize, 0), tel.live_thinking_start);

    // Stream 8x cap in 1 KiB deltas: the window must stay bounded and the buffer < 2x cap + 1 delta.
    var chunk: [1024]u8 = undefined;
    @memset(&chunk, 'a');
    for (0..8 * 16) |_| {
        tel.appendLiveThinkingLocked(&chunk);
        try std.testing.expect(tel.liveThinkingLocked().len <= cap);
        try std.testing.expect(tel.live_thinking_buf.items.len < 2 * cap + chunk.len);
    }
    try std.testing.expectEqual(@as(usize, cap), tel.liveThinkingLocked().len);
    try std.testing.expectEqual(@as(usize, cap), tel.liveThinkingTextLocked().len);

    // Multi-byte chunk never leaves a dangling continuation byte at the window start.
    tel.clearLiveThinkingLocked();
    try std.testing.expectEqual(@as(usize, 0), tel.live_thinking_start);
    const euro = "\u{20AC}"; // 3-byte sequence.
    var multi: [cap / 2]u8 = undefined;
    var k: usize = 0;
    while (k + euro.len <= multi.len) : (k += euro.len) @memcpy(multi[k..][0..euro.len], euro);
    tel.appendLiveThinkingLocked(multi[0..k]);
    tel.appendLiveThinkingLocked(multi[0..k]);
    const live = tel.liveThinkingLocked();
    try std.testing.expect(live.len <= cap);
    try std.testing.expect(std.unicode.utf8ValidateSlice(live));

    // A chunk larger than the window replaces the buffer outright.
    var huge: [cap + 512]u8 = undefined;
    @memset(&huge, 'z');
    tel.appendLiveThinkingLocked(&huge);
    try std.testing.expectEqual(@as(usize, cap), tel.liveThinkingTextLocked().len);
    try std.testing.expectEqual(@as(usize, 0), tel.live_thinking_start);
}
