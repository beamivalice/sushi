//! Provider-agnostic registry for external board workers.
//!
//! An external worker is any out-of-process agent (script, CLI, or remote
//! harness) that registers itself over HTTP, sends periodic heartbeats with
//! telemetry + log entries, and drains queued control commands
//! (`pause`/`resume`/`abort`/`steer`) from heartbeat responses. Sushi never
//! launches, authenticates beyond the board's existing gates, or knows
//! anything about the worker's provider/model backend: the worker merely
//! reports its display `model` string in telemetry.
//!
//! Lock order: `ExternalWorkerRegistry.mu` sits below `WorkerPool.mu` (and only
//! calls `WorkerPool`'s `Telemetry.mu` leaf check during `heartbeatWithNameCheck`). Registry rows are
//! rendered with exactly the same JSON shape as `WorkerPool` status rows
//! (with `"flavor":"external"`), and the log renderer mirrors
//! `WorkerLog.queryJsonWithLive`, so the WebUI board renders external rows
//! through the same code paths as native `sushi` workers.
const std = @import("std");
const json_text = @import("../text/json_text.zig");
const mcp_board = @import("board.zig");
const mcp_namer = @import("namer.zig");
const worker_log = @import("worker_log.zig");
const worker_types = @import("worker_types.zig");
const expectError = @import("../test_expect.zig").expectError;

pub const AccessMode = worker_types.AccessMode;
pub const WorkerState = worker_types.WorkerState;
pub const LogCategory = worker_log.LogCategory;

/// Prefix of every server-generated external worker id (`ext-<base36 seq>`).
pub const ID_PREFIX = "ext-";
/// Default heartbeat TTL: a `running`/`idle` worker silent for longer than
/// this transitions to `exited` (see `expireLocked`). 5 min by default so a
/// worker blocked in a long tool/LLM call (with no background heartbeat)
/// does not flicker to `exited` mid-turn.
pub const DEFAULT_TTL_MS: i64 = 300_000;
/// Smallest accepted positive TTL (smaller positive values are clamped up).
pub const MIN_TTL_MS: i64 = 1_000;
/// Largest accepted TTL (larger values are clamped down). `ttl_ms == 0` disables expiry.
pub const MAX_TTL_MS: i64 = 10 * 60 * 1000;
pub const MAX_EXTERNAL_WORKERS: usize = 64;
pub const MAX_PENDING_COMMANDS: usize = 64;
pub const MAX_LOGS_PER_HEARTBEAT: usize = 512;
pub const MAX_RECENT_EVENTS: usize = worker_types.MAX_RECENT_EVENTS;

pub const Errors = error{
    InvalidWorkerName,
    InvalidWorkerId,
    InvalidWorkerState,
    InvalidAccessMode,
    DuplicateWorkerName,
    DuplicateWorkerId,
    TooManyWorkers,
    WorkerNotFound,
    WorkerNotRunning,
    WorkerNotPaused,
    WorkerStillActive,
    EmptyMessage,
    CommandQueueFull,
    InvalidTurnBudget,
    InvalidMaxTurns,
    InvalidCompactThreshold,
    InvalidTtl,
};

/// True when `id` carries the external-worker id prefix.
pub fn isExternalId(id: []const u8) bool {
    return std.mem.startsWith(u8, id, ID_PREFIX);
}

/// Formats `ext-<seq>` (lowercase base-36) into `buf`, returning the slice used.
pub fn formatExternalId(seq: u64, buf: []u8) []const u8 {
    const digits = "0123456789abcdefghijklmnopqrstuvwxyz";
    var tmp: [20]u8 = undefined;
    var n = seq;
    var len: usize = 0;
    if (n == 0) {
        tmp[0] = '0';
        len = 1;
    }
    while (n > 0) : (n /= 36) {
        tmp[len] = digits[@intCast(n % 36)];
        len += 1;
    }
    if (buf.len < ID_PREFIX.len + len) return "";
    @memcpy(buf[0..ID_PREFIX.len], ID_PREFIX);
    for (0..len) |i| buf[ID_PREFIX.len + i] = tmp[len - 1 - i];
    return buf[0 .. ID_PREFIX.len + len];
}

fn isValidExternalId(id: []const u8) bool {
    if (!isExternalId(id) or id.len <= ID_PREFIX.len or id.len > 48) return false;
    for (id[ID_PREFIX.len..]) |c| {
        if (!(std.ascii.isAlphanumeric(c) and !std.ascii.isUpper(c)) and c != '-' and c != '_') return false;
    }
    return true;
}

/// Same name rules as native workers: valid board sender, never reserved.
pub fn isValidWorkerNameExt(name: []const u8) bool {
    return mcp_board.isValidSender(name) and !mcp_namer.isReservedName(name);
}

/// Clamps a non-negative TTL into `MIN_TTL_MS..=MAX_TTL_MS`; `0` disables expiry.
/// Callers reject negative values with `error.InvalidTtl` before clamping.
fn clampTtlMs(ttl_ms: i64) i64 {
    if (ttl_ms == 0) return 0;
    return @min(@max(ttl_ms, MIN_TTL_MS), MAX_TTL_MS);
}

pub const CommandKind = enum {
    pause,
    resume_cmd,
    abort,
    steer,
    compact,

    pub fn name(self: CommandKind) []const u8 {
        return switch (self) {
            .pause => "pause",
            .resume_cmd => "resume",
            .abort => "abort",
            .steer => "steer",
            .compact => "compact",
        };
    }

    pub fn parse(s: []const u8) ?CommandKind {
        const t = std.mem.trim(u8, s, " \t\r\n");
        if (std.mem.eql(u8, t, "pause")) return .pause;
        if (std.mem.eql(u8, t, "resume")) return .resume_cmd;
        if (std.mem.eql(u8, t, "abort")) return .abort;
        if (std.mem.eql(u8, t, "steer")) return .steer;
        if (std.mem.eql(u8, t, "compact")) return .compact;
        return null;
    }
};

const QueuedCommand = struct {
    seq: u64,
    kind: CommandKind,
    text: ?[]u8 = null,

    fn deinit(self: *QueuedCommand, allocator: std.mem.Allocator) void {
        if (self.text) |t| allocator.free(t);
        self.text = null;
    }
};

/// Why a worker reached `.exited` (`ttl` expiry is revivable by a late heartbeat).
const ExitReason = enum { none, ttl, aborted, unregistered, deleted };

pub const RegisterInput = struct {
    name: []const u8,
    /// Optional client-proposed id; must look like `ext-<suffix>` when set.
    worker_id: ?[]const u8 = null,
    model: []const u8 = "",
    access_mode: []const u8 = "read_only",
    cwd: []const u8 = "",
    cwd_rel: []const u8 = "",
    /// Alias for `cwd_rel` used by some external harnesses (e.g. Python workers
    /// send `subdir`); `cwd_rel` wins when both are non-empty.
    subdir: []const u8 = "",
    max_context_tokens: u64 = worker_types.DEFAULT_MAX_CONTEXT_TOKENS,
    compact_threshold_pct: u8 = worker_types.DEFAULT_COMPACT_THRESHOLD_PCT,
    max_turns: u64 = worker_types.MAX_TURNS_PER_BURST,
    /// Positive values clamp to `MIN_TTL_MS..=MAX_TTL_MS`; `0` disables expiry.
    /// Negative values are rejected with `error.InvalidTtl`.
    ttl_ms: ?i64 = null,
    /// Initial state name (`running`/`idle`/`waiting`/`paused`); defaults to `running`.
    /// `waiting` is an alias for `idle` (external harnesses use it for standby).
    state: ?[]const u8 = null,
};

pub const LogInput = struct {
    turn: u64 = 0,
    category: LogCategory,
    kind: []const u8,
    tool: ?[]const u8 = null,
    is_error: ?bool = null,
    duration_ms: ?i64 = null,
    summary: ?[]const u8 = null,
    text: ?[]const u8 = null,
};

pub const HeartbeatInput = struct {
    state: ?[]const u8 = null,
    model: ?[]const u8 = null,
    turns: ?u64 = null,
    burst_turns: ?u64 = null,
    turn_budget: ?u64 = null,
    max_turns: ?u64 = null,
    tool_calls: ?u64 = null,
    prompt_tokens: ?u64 = null,
    completion_tokens: ?u64 = null,
    cached_tokens: ?u64 = null,
    context_tokens: ?u64 = null,
    max_context_tokens: ?u64 = null,
    ctx_pct: ?u8 = null,
    compact_threshold_pct: ?u8 = null,
    compactions: ?u32 = null,
    compacting: ?bool = null,
    /// Lifetime active seconds while running; folded into the stopwatch on apply.
    active_sec: ?u64 = null,
    active_tool: ?[]const u8 = null,
    has_active_tool: bool = false,
    active_tool_args: ?[]const u8 = null,
    has_active_tool_args: bool = false,
    last_error: ?[]const u8 = null,
    has_last_error: bool = false,
    thinking_text: ?[]const u8 = null,
    thinking_chars: ?u64 = null,
    assistant_text: ?[]const u8 = null,
    latest_assistant_text: ?[]const u8 = null,
    exit_code: ?i32 = null,
    /// Optional TTL update: `0` disables expiry, positive values clamp to
    /// `MIN_TTL_MS..=MAX_TTL_MS`, negatives are rejected with `error.InvalidTtl`.
    ttl_ms: ?i64 = null,
    /// Pre-validated one-line event JSON objects appended to `recent_events`.
    events: []const []const u8 = &.{},
    logs: []const LogInput = &.{},
};

const OwnedLogEntry = struct {
    seq: u64,
    ts_ms: i64,
    turn: u64,
    category: LogCategory,
    kind: []u8,
    tool: ?[]u8 = null,
    is_error: ?bool = null,
    duration_ms: ?i64 = null,
    summary: ?[]u8 = null,
    text: ?[]u8 = null,

    fn deinit(self: OwnedLogEntry, allocator: std.mem.Allocator) void {
        if (self.kind.len > 0) allocator.free(self.kind);
        if (self.tool) |t| if (t.len > 0) allocator.free(t);
        if (self.summary) |s| if (s.len > 0) allocator.free(s);
        if (self.text) |t| if (t.len > 0) allocator.free(t);
    }
};

pub const ExternalWorker = struct {
    id: []u8,
    name: []u8,
    model: []u8,
    access_mode: AccessMode = .read_only,
    cwd: []u8,
    cwd_rel: []u8,
    state: WorkerState = .running,
    exit_reason: ExitReason = .none,
    exit_code: ?i32 = null,
    aborted: bool = false,
    turns: u64 = 0,
    burst_turns: u64 = 0,
    turn_budget: u64 = worker_types.MAX_TURNS_PER_BURST,
    max_turns: u64 = worker_types.MAX_TURNS_PER_BURST,
    tool_calls: u64 = 0,
    prompt_tokens: u64 = 0,
    completion_tokens: u64 = 0,
    cached_tokens: u64 = 0,
    max_context_tokens: u64 = worker_types.DEFAULT_MAX_CONTEXT_TOKENS,
    context_tokens: u64 = 0,
    ctx_pct: u8 = 0,
    compact_threshold_pct: u8 = worker_types.DEFAULT_COMPACT_THRESHOLD_PCT,
    compactions: u32 = 0,
    compacting: bool = false,
    last_compact_model: []u8 = &.{},
    thinking_chars: u64 = 0,
    streaming_chars: u64 = 0,
    active_tool: ?[]u8 = null,
    active_tool_args: ?[]u8 = null,
    active_tool_started_ms: ?i64 = null,
    last_error: ?[]u8 = null,
    thinking_text: []u8 = &.{},
    assistant_text: []u8 = &.{},
    latest_assistant_text: []u8 = &.{},
    recent_events: std.ArrayListUnmanaged([]u8) = .empty,
    logs: std.ArrayListUnmanaged(OwnedLogEntry) = .empty,
    log_ring_start: usize = 0,
    next_log_seq: u64 = 0,
    counts: [LogCategory.COUNT]u64 = @splat(0),
    compaction_count: u64 = 0,
    commands: std.ArrayListUnmanaged(QueuedCommand) = .empty,
    next_cmd_seq: u64 = 0,
    registered_ms: i64 = 0,
    last_heartbeat_ms: i64 = 0,
    /// Monotonic awake ms when the current `.running` stretch started.
    active_started_ms: ?i64 = null,
    /// Accumulated ms spent `.running` across closed stretches.
    active_ms: u64 = 0,
    last_event_ms: i64 = 0,
    ttl_ms: i64 = DEFAULT_TTL_MS,

    fn deinit(self: *ExternalWorker, a: std.mem.Allocator) void {
        if (self.id.len > 0) a.free(self.id);
        if (self.name.len > 0) a.free(self.name);
        if (self.model.len > 0) a.free(self.model);
        if (self.cwd.len > 0) a.free(self.cwd);
        if (self.cwd_rel.len > 0) a.free(self.cwd_rel);
        if (self.last_compact_model.len > 0) a.free(self.last_compact_model);
        if (self.active_tool) |t| a.free(t);
        if (self.active_tool_args) |t| a.free(t);
        if (self.last_error) |t| a.free(t);
        if (self.thinking_text.len > 0) a.free(self.thinking_text);
        if (self.assistant_text.len > 0) a.free(self.assistant_text);
        if (self.latest_assistant_text.len > 0) a.free(self.latest_assistant_text);
        for (self.recent_events.items) |ev| a.free(ev);
        self.recent_events.deinit(a);
        for (self.logs.items) |e| e.deinit(a);
        self.logs.deinit(a);
        for (self.commands.items) |*c| c.deinit(a);
        self.commands.deinit(a);
    }

    fn stateName(self: *const ExternalWorker) []const u8 {
        return self.state.name();
    }

    fn activeSec(self: *ExternalWorker, now_ms: i64) u64 {
        var live_ms: u64 = 0;
        if (self.state == .running) {
            if (self.active_started_ms) |started| {
                live_ms = @intCast(@max(@as(i64, 0), now_ms - started));
            }
        }
        return (self.active_ms + live_ms) / 1000;
    }

    fn stallSec(self: *const ExternalWorker, now_ms: i64) u64 {
        if (self.state != .running) return 0;
        if (self.active_tool_started_ms) |started| {
            return @intCast(@max(@as(i64, 0), @divTrunc(now_ms - started, 1000)));
        }
        return 0;
    }

    /// Advances the active stopwatch across a state change. Caller holds registry `mu`.
    fn transitionTo(self: *ExternalWorker, next: WorkerState, now_ms: i64) void {
        if (self.state == next) return;
        if (self.state == .running) {
            if (self.active_started_ms) |started| {
                self.active_ms +%= @intCast(@max(@as(i64, 0), now_ms - started));
            }
            self.active_started_ms = null;
        }
        self.state = next;
        if (next == .running) self.active_started_ms = now_ms;
    }
};

fn dupeCapOrEmpty(a: std.mem.Allocator, s: []const u8, cap: usize) []u8 {
    const t = worker_log.truncateUtf8(s, cap);
    if (t.len == 0) return &.{};
    return a.dupe(u8, t) catch &.{};
}

fn dupeCapAlloc(a: std.mem.Allocator, s: []const u8, cap: usize) error{OutOfMemory}![]u8 {
    const t = worker_log.truncateUtf8(s, cap);
    if (t.len == 0) return &.{};
    return try a.dupe(u8, t);
}

fn replaceOwned(a: std.mem.Allocator, slot: *[]u8, s: []const u8, cap: usize) void {
    const next = a.dupe(u8, worker_log.truncateUtf8(s, cap)) catch return;
    if (slot.len > 0) a.free(slot.*);
    slot.* = next;
}

fn replaceOpt(a: std.mem.Allocator, slot: *?[]u8, s: ?[]const u8, cap: usize) void {
    const next: ?[]u8 = if (s) |v| (if (v.len == 0) null else (a.dupe(u8, worker_log.truncateUtf8(v, cap)) catch null)) else null;
    if (slot.*) |old| a.free(old);
    slot.* = next;
}

fn parseStateName(s: []const u8) ?WorkerState {
    const t = std.mem.trim(u8, s, " \t\r\n");
    if (std.mem.eql(u8, t, "running")) return .running;
    if (std.mem.eql(u8, t, "idle")) return .idle;
    // External harnesses (e.g. the Python standby loop) report `waiting`
    // while blocked on the board; it is semantically `idle` here.
    if (std.mem.eql(u8, t, "waiting")) return .idle;
    if (std.mem.eql(u8, t, "paused")) return .paused;
    if (std.mem.eql(u8, t, "exited")) return .exited;
    if (std.mem.eql(u8, t, "error")) return .@"error";
    return null;
}

pub const ExternalWorkerRegistry = struct {
    allocator: std.mem.Allocator,
    io: std.Io,
    mu: std.Io.Mutex = .init,
    workers: std.ArrayListUnmanaged(ExternalWorker) = .empty,
    next_seq: u64 = 0,
    default_ttl_ms: i64 = DEFAULT_TTL_MS,

    pub fn init(allocator: std.mem.Allocator, io: std.Io) ExternalWorkerRegistry {
        return .{ .allocator = allocator, .io = io };
    }

    pub fn deinit(self: *ExternalWorkerRegistry) void {
        self.mu.lockUncancelable(self.io);
        var list = self.workers;
        self.workers = .empty;
        self.mu.unlock(self.io);
        for (list.items) |*w| w.deinit(self.allocator);
        list.deinit(self.allocator);
    }

    fn nowMs(self: *const ExternalWorkerRegistry) i64 {
        return std.Io.Timestamp.now(self.io, .awake).toMilliseconds();
    }

    fn nowRealMs(self: *const ExternalWorkerRegistry) i64 {
        return std.Io.Timestamp.now(self.io, .real).toMilliseconds();
    }

    /// Caller holds `mu`. Transitions stale `running`/`idle`/`error` workers to `exited`.
    fn expireLocked(self: *ExternalWorkerRegistry, now_ms: i64) void {
        for (self.workers.items) |*w| {
            if ((w.state == .running or w.state == .idle or w.state == .@"error") and w.ttl_ms > 0 and
                now_ms - w.last_heartbeat_ms > w.ttl_ms)
            {
                w.transitionTo(.exited, now_ms);
                w.exit_reason = .ttl;
            }
        }
    }

    /// Caller holds `mu`. Resolves target with `WorkerPool` priority:
    /// exact `id` match -> live (`!= .exited`) `name` match -> latest exited `name` match.
    fn findIndexLocked(self: *const ExternalWorkerRegistry, target: []const u8) ?usize {
        var live_name_idx: ?usize = null;
        var exited_name_idx: ?usize = null;
        for (self.workers.items, 0..) |*w, i| {
            if (std.mem.eql(u8, w.id, target)) return i;
            if (std.mem.eql(u8, w.name, target)) {
                if (w.state != .exited) {
                    live_name_idx = i;
                } else {
                    exited_name_idx = i;
                }
            }
        }
        return live_name_idx orelse exited_name_idx;
    }

    /// Caller holds `mu`; runs TTL expiry first so lookups observe fresh state.
    fn findLocked(self: *ExternalWorkerRegistry, target: []const u8) ?*ExternalWorker {
        self.expireLocked(self.nowMs());
        const idx = self.findIndexLocked(target) orelse return null;
        return &self.workers.items[idx];
    }

    fn isNameTakenLocked(self: *const ExternalWorkerRegistry, name: []const u8, exclude: ?*const ExternalWorker) bool {
        for (self.workers.items) |*w| {
            if (exclude != null and w == exclude.?) continue;
            if (w.state != .exited and std.mem.eql(u8, w.name, name)) return true;
        }
        return false;
    }

    fn isIdTakenLocked(self: *const ExternalWorkerRegistry, id: []const u8) bool {
        for (self.workers.items) |*w| {
            if (std.mem.eql(u8, w.id, id)) return true;
        }
        return false;
    }

    pub fn register(self: *ExternalWorkerRegistry, input: RegisterInput) anyerror![]u8 {
        const a = self.allocator;
        if (!isValidWorkerNameExt(input.name)) return error.InvalidWorkerName;
        const mode = AccessMode.parse(input.access_mode) orelse return error.InvalidAccessMode;
        if (input.worker_id) |wid| {
            if (!isValidExternalId(wid)) return error.InvalidWorkerId;
        }
        if (input.ttl_ms) |t| if (t < 0) return error.InvalidTtl;
        const ttl_ms: i64 = if (input.ttl_ms) |t| clampTtlMs(t) else clampTtlMs(self.default_ttl_ms);
        const init_state: WorkerState = if (input.state) |s| (parseStateName(s) orelse return error.InvalidWorkerState) else .running;
        if (input.max_turns == 0 or input.max_turns > worker_types.MAX_TURNS_LIMIT) return error.InvalidMaxTurns;
        if (!worker_types.isValidCompactThresholdPct(input.compact_threshold_pct)) return error.InvalidCompactThreshold;

        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        const now_ms = self.nowMs();
        self.expireLocked(now_ms);

        if (self.isNameTakenLocked(input.name, null)) return error.DuplicateWorkerName;

        var id_buf: [48]u8 = undefined;
        var id_slice: []const u8 = "";
        if (input.worker_id) |wid| {
            if (self.isIdTakenLocked(wid)) return error.DuplicateWorkerId;
            id_slice = wid;
        } else {
            while (true) {
                self.next_seq += 1;
                id_slice = formatExternalId(self.next_seq, &id_buf);
                if (id_slice.len == 0) return error.InvalidWorkerId;
                if (!self.isIdTakenLocked(id_slice)) break;
            }
        }
        if (self.workers.items.len >= MAX_EXTERNAL_WORKERS) {
            // Reclaim the oldest exited row first; fall back to the oldest error row if none exited.
            var exited_idx: ?usize = null;
            var exited_hb: i64 = 0;
            var err_idx: ?usize = null;
            var err_hb: i64 = 0;
            for (self.workers.items, 0..) |*w, idx| {
                if (w.state == .exited and (exited_idx == null or w.last_heartbeat_ms < exited_hb)) {
                    exited_hb = w.last_heartbeat_ms;
                    exited_idx = idx;
                } else if (w.state == .@"error" and (err_idx == null or w.last_heartbeat_ms < err_hb)) {
                    err_hb = w.last_heartbeat_ms;
                    err_idx = idx;
                }
            }
            if (exited_idx orelse err_idx) |idx| {
                var dead = self.workers.orderedRemove(idx);
                dead.deinit(a);
            } else {
                return error.TooManyWorkers;
            }
        }

        const st_exited = init_state == .exited;
        var w: ExternalWorker = .{
            .id = &.{},
            .name = &.{},
            .model = &.{},
            .access_mode = mode,
            .cwd = &.{},
            .cwd_rel = &.{},
            .state = init_state,
            .exit_reason = if (st_exited) .unregistered else .none,
            .max_context_tokens = if (input.max_context_tokens == 0) worker_types.DEFAULT_MAX_CONTEXT_TOKENS else input.max_context_tokens,
            .compact_threshold_pct = input.compact_threshold_pct,
            .turn_budget = input.max_turns,
            .max_turns = input.max_turns,
            .registered_ms = now_ms,
            .last_heartbeat_ms = now_ms,
            .last_event_ms = now_ms,
            .active_started_ms = if (init_state == .running) now_ms else null,
            .ttl_ms = ttl_ms,
        };
        errdefer w.deinit(a);
        w.id = try a.dupe(u8, id_slice);
        w.name = try a.dupe(u8, input.name);
        w.model = try dupeCapAlloc(a, input.model, 256);
        w.cwd = try dupeCapAlloc(a, input.cwd, 1024);
        w.cwd_rel = try dupeCapAlloc(a, if (input.cwd_rel.len > 0) input.cwd_rel else input.subdir, worker_types.MAX_CWD_REL_BYTES);
        try self.workers.append(a, w);
        // Row is now owned by the list; neutralize the local copy so the
        // errdefer above cannot double-free on a later OOM.
        w.id = &.{};
        w.name = &.{};
        w.model = &.{};
        w.cwd = &.{};
        w.cwd_rel = &.{};

        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(a);
        // Name/id slices live in the stored row (stable until unregister).
        const row = &self.workers.items[self.workers.items.len - 1];
        try out.print(a, "{{\"worker_id\":{f},\"name\":{f},\"flavor\":\"external\",\"model\":{f},\"access_mode\":{f},\"state\":{f},\"ttl_ms\":{d},\"registered_ms\":{d}}}", .{
            json_text.Str{ .s = row.id },
            json_text.Str{ .s = row.name },
            json_text.Str{ .s = row.model },
            json_text.Str{ .s = row.access_mode.name() },
            json_text.Str{ .s = row.stateName() },
            row.ttl_ms,
            row.registered_ms,
        });
        return out.toOwnedSlice(a);
    }

    /// Applies a heartbeat and drains queued commands into the returned JSON.
    /// `events` must already be validated single-line JSON objects.
    pub fn heartbeat(self: *ExternalWorkerRegistry, target: []const u8, input: HeartbeatInput) anyerror![]u8 {
        return self.heartbeatWithNameCheck(target, input, null, null);
    }

    /// Like `heartbeat`, additionally consulting `name_taken_fn` before reviving a
    /// TTL-expired worker so cross-namespace uniqueness holds under `pool.mu -> ext_workers.mu`.
    pub fn heartbeatWithNameCheck(
        self: *ExternalWorkerRegistry,
        target: []const u8,
        input: HeartbeatInput,
        name_ctx: ?*anyopaque,
        name_taken_fn: ?*const fn (ctx: *anyopaque, name: []const u8) bool,
    ) anyerror![]u8 {
        const a = self.allocator;
        if (input.ttl_ms) |t| if (t < 0) return error.InvalidTtl;
        if (input.compact_threshold_pct) |v| {
            if (!worker_types.isValidCompactThresholdPct(v)) return error.InvalidCompactThreshold;
        }
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        const now_ms = self.nowMs();
        const w = self.findLocked(target) orelse return error.WorkerNotFound;

        const req_state: ?WorkerState = if (input.state) |s| parseStateName(s) else null;

        // A late heartbeat revives a TTL-expired (but not aborted/unregistered) worker,
        // unless it reports exited or a replacement live worker has taken its name.
        var revived_from_ttl = false;
        if (w.state == .exited and w.exit_reason == .ttl) {
            if (req_state == .exited) {
                w.exit_reason = .unregistered;
            } else {
                const taken_ext = if (name_taken_fn) |f| f(name_ctx.?, w.name) else false;
                if (self.isNameTakenLocked(w.name, w) or taken_ext) return error.DuplicateWorkerName;
                w.exit_reason = .none;
                w.state = .running;
                w.active_started_ms = now_ms;
                revived_from_ttl = true;
            }
        }
        w.last_heartbeat_ms = now_ms;

        if (input.model) |m| replaceOwned(a, &w.model, m, 256);
        if (input.turns) |v| w.turns = v;
        if (input.burst_turns) |v| w.burst_turns = v;
        if (input.max_turns) |v| {
            w.max_turns = v;
            if (input.turn_budget == null) w.turn_budget = v;
        }
        if (input.turn_budget) |v| w.turn_budget = v;
        if (input.tool_calls) |v| w.tool_calls = v;
        if (input.prompt_tokens) |v| w.prompt_tokens = v;
        if (input.completion_tokens) |v| w.completion_tokens = v;
        if (input.cached_tokens) |v| w.cached_tokens = v;
        if (input.context_tokens) |v| {
            w.context_tokens = v;
            if (w.max_context_tokens > 0) w.ctx_pct = worker_types.computeCtxPct(v, w.max_context_tokens);
        }
        if (input.max_context_tokens) |v| {
            if (v > 0) {
                w.max_context_tokens = v;
                w.ctx_pct = worker_types.computeCtxPct(w.context_tokens, v);
            }
        }
        if (input.ctx_pct) |v| w.ctx_pct = @min(v, 100);
        if (input.compact_threshold_pct) |v| w.compact_threshold_pct = v;
        if (input.compactions) |v| w.compactions = v;
        if (input.compacting) |v| w.compacting = v;
        if (input.active_sec) |v| {
            // Fold reported lifetime active time in without double-counting the live stretch.
            const reported_ms = @min(v, std.math.maxInt(u64) / 1000) * 1000;
            const live_ms: u64 = if (w.state == .running)
                (if (w.active_started_ms) |started| @as(u64, @intCast(@max(@as(i64, 0), now_ms - started))) else 0)
            else
                0;
            if (reported_ms > w.active_ms +| live_ms) {
                w.active_ms = reported_ms;
                if (w.state == .running) w.active_started_ms = now_ms;
            }
        }
        if (input.exit_code) |v| w.exit_code = v;
        if (input.ttl_ms) |v| w.ttl_ms = clampTtlMs(v);

        if (input.has_active_tool) {
            replaceOpt(a, &w.active_tool, input.active_tool, worker_log.MAX_TOOL_BYTES);
            if (w.active_tool != null) {
                if (w.active_tool_started_ms == null) w.active_tool_started_ms = now_ms;
            } else {
                w.active_tool_started_ms = null;
            }
        }
        if (input.has_active_tool_args) replaceOpt(a, &w.active_tool_args, input.active_tool_args, worker_log.MAX_SUMMARY_BYTES);
        if (input.has_last_error) replaceOpt(a, &w.last_error, input.last_error, 1024);

        if (input.thinking_text) |t| {
            replaceOwned(a, &w.thinking_text, t, worker_log.MAX_LIVE_STREAM_BYTES);
        }
        if (input.thinking_chars) |v| w.thinking_chars = v;
        if (input.assistant_text) |t| {
            replaceOwned(a, &w.assistant_text, t, worker_log.MAX_LIVE_STREAM_BYTES);
            w.streaming_chars = w.assistant_text.len;
        }
        if (input.latest_assistant_text) |t| replaceOwned(a, &w.latest_assistant_text, t, worker_log.MAX_MEM_TEXT_BYTES);

        for (input.events) |ev| {
            if (ev.len == 0) continue;
            const copy = dupeCapAlloc(a, ev, 4096) catch break;
            if (w.recent_events.items.len >= MAX_RECENT_EVENTS) {
                const old = w.recent_events.orderedRemove(0);
                a.free(old);
            }
            w.recent_events.append(a, copy) catch {
                a.free(copy);
                break;
            };
        }
        if (input.events.len > 0 or input.logs.len > 0 or input.has_active_tool or input.has_active_tool_args or
            input.has_last_error or input.thinking_text != null or input.assistant_text != null or input.state != null)
        {
            w.last_event_ms = now_ms;
        }

        appendLogsLocked(self, w, input.logs, now_ms);

        if (req_state) |st| {
            if (st == .exited) {
                w.transitionTo(.exited, now_ms);
                if (w.exit_reason == .none) w.exit_reason = .unregistered;
            } else if (w.state != .exited) {
                if (!input.has_last_error and (st == .idle or (st == .running and (revived_from_ttl or w.state != .running)))) {
                    replaceOpt(a, &w.last_error, null, 0);
                }
                w.transitionTo(st, now_ms);
            }
        } else if (revived_from_ttl and !input.has_last_error) {
            replaceOpt(a, &w.last_error, null, 0);
        }

        // Serialize queued commands (FIFO) into the heartbeat response body first,
        // then drain the queue once the response slice is built (atomic on OOM, O(N)).
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(a);
        try out.print(a, "{{\"worker_id\":{f},\"name\":{f},\"flavor\":\"external\",\"state\":{f},\"ttl_ms\":{d},\"last_heartbeat_ms\":{d},\"commands\":[", .{
            json_text.Str{ .s = w.id },
            json_text.Str{ .s = w.name },
            json_text.Str{ .s = w.stateName() },
            w.ttl_ms,
            w.last_heartbeat_ms,
        });
        for (w.commands.items, 0..) |cmd, idx| {
            if (idx > 0) try out.append(a, ',');
            try out.print(a, "{{\"seq\":{d},\"command\":{f}", .{ cmd.seq, json_text.Str{ .s = cmd.kind.name() } });
            if (cmd.text) |t| try out.print(a, ",\"text\":{f}", .{json_text.Str{ .s = t }});
            try out.append(a, '}');
        }
        try out.appendSlice(a, "]}");
        const owned = try out.toOwnedSlice(a);
        for (w.commands.items) |*cmd| cmd.deinit(a);
        w.commands.clearRetainingCapacity();
        return owned;
    }

    fn appendLogsLocked(self: *ExternalWorkerRegistry, w: *ExternalWorker, logs: []const LogInput, now_ms: i64) void {
        const a = self.allocator;
        _ = now_ms;
        const take = @min(logs.len, MAX_LOGS_PER_HEARTBEAT);
        for (logs[0..take]) |inp| {
            w.next_log_seq += 1;
            const entry: OwnedLogEntry = .{
                .seq = w.next_log_seq,
                .ts_ms = self.nowRealMs(),
                .turn = inp.turn,
                .category = inp.category,
                .kind = dupeCapOrEmpty(a, inp.kind, worker_log.MAX_KIND_BYTES),
                .tool = if (inp.tool) |t| (if (t.len > 0) dupeCapOrEmpty(a, t, worker_log.MAX_TOOL_BYTES) else null) else null,
                .is_error = inp.is_error,
                .duration_ms = inp.duration_ms,
                .summary = if (inp.summary) |s| (if (s.len > 0) dupeCapOrEmpty(a, s, worker_log.MAX_SUMMARY_BYTES) else null) else null,
                .text = if (inp.text) |t| (if (t.len > 0) dupeCapOrEmpty(a, t, worker_log.MAX_MEM_TEXT_BYTES) else null) else null,
            };
            w.counts[@backingInt(inp.category)] += 1;
            if (std.mem.eql(u8, entry.kind, worker_log.KIND_COMPACTION)) w.compaction_count += 1;
            if (w.logs.items.len >= worker_log.MAX_LOG_ENTRIES) {
                var old = w.logs.items[w.log_ring_start];
                w.logs.items[w.log_ring_start] = entry;
                w.log_ring_start = (w.log_ring_start + 1) % worker_log.MAX_LOG_ENTRIES;
                old.deinit(a);
            } else {
                w.logs.append(a, entry) catch {
                    var e2 = entry;
                    e2.deinit(a);
                };
            }
        }
    }

    /// Marks a worker `exited` (graceful unregister); the row stays listed
    /// until `deleteWorker`. Late heartbeats do not revive it (reason stays set).
    pub fn unregister(self: *ExternalWorkerRegistry, target: []const u8) anyerror![]u8 {
        const a = self.allocator;
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        const now_ms = self.nowMs();
        const w = self.findLocked(target) orelse return error.WorkerNotFound;
        w.transitionTo(.exited, now_ms);
        w.exit_reason = .unregistered;
        w.last_heartbeat_ms = now_ms;
        return std.fmt.allocPrint(a, "{{\"worker_id\":{f},\"name\":{f},\"flavor\":\"external\",\"command\":\"unregister\",\"state\":\"exited\"}}", .{
            json_text.Str{ .s = w.id },
            json_text.Str{ .s = w.name },
        });
    }

    /// Queues a control command drained by the worker's next heartbeat.
    /// `pause`/`resume` also flip the optimistic state immediately unless exited.
    pub fn queueCommand(self: *ExternalWorkerRegistry, target: []const u8, kind: CommandKind, text_opt: ?[]const u8) anyerror![]u8 {
        const a = self.allocator;
        if (kind == .steer and (text_opt == null or text_opt.?.len == 0)) return error.EmptyMessage;
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        const now_ms = self.nowMs();
        const w = self.findLocked(target) orelse return error.WorkerNotFound;
        if (w.state == .exited) return error.WorkerNotRunning;
        if (kind == .resume_cmd and w.state != .paused) return error.WorkerNotPaused;
        if (w.commands.items.len >= MAX_PENDING_COMMANDS) return error.CommandQueueFull;
        w.next_cmd_seq += 1;
        const seq = w.next_cmd_seq;
        var cmd: QueuedCommand = .{
            .seq = seq,
            .kind = kind,
            .text = if (text_opt) |t| (if (t.len > 0) try dupeCapAlloc(a, t, worker_log.MAX_MEM_TEXT_BYTES) else null) else null,
        };
        errdefer cmd.deinit(a);
        try w.commands.append(a, cmd);
        cmd.text = null; // now owned by the queue; errdefer must not free it
        if (kind == .pause) w.transitionTo(.paused, now_ms);
        if (kind == .resume_cmd) {
            replaceOpt(a, &w.last_error, null, 0);
            w.transitionTo(.running, now_ms);
        }
        if (kind == .abort) {
            w.aborted = true;
            w.transitionTo(.exited, now_ms);
            w.exit_reason = .aborted;
        }
        return std.fmt.allocPrint(a, "{{\"worker_id\":{f},\"name\":{f},\"flavor\":\"external\",\"command\":{f},\"command_id\":{d},\"queued\":true,\"state\":{f}}}", .{
            json_text.Str{ .s = w.id },
            json_text.Str{ .s = w.name },
            json_text.Str{ .s = kind.name() },
            seq,
            json_text.Str{ .s = w.stateName() },
        });
    }

    /// Emergency fleet kill switch for external workers: queues `.abort` on every
    /// non-exited external worker and marks it `.exited` (`exit_reason = .aborted`).
    /// Returns the number of active external workers aborted.
    pub fn abortAll(self: *ExternalWorkerRegistry) usize {
        const a = self.allocator;
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        const now_ms = self.nowMs();
        self.expireLocked(now_ms);
        var aborted_count: usize = 0;
        for (self.workers.items) |*w| {
            if (w.state == .exited) continue;
            if (w.commands.items.len >= MAX_PENDING_COMMANDS) {
                var oldest = w.commands.orderedRemove(0);
                oldest.deinit(a);
            }
            w.next_cmd_seq += 1;
            const cmd: QueuedCommand = .{ .seq = w.next_cmd_seq, .kind = .abort, .text = null };
            w.commands.append(a, cmd) catch {
                // Emergency abort must be delivered even under OOM if any slot already exists.
                if (w.commands.items.len > 0) {
                    var last = &w.commands.items[w.commands.items.len - 1];
                    last.deinit(a);
                    last.* = cmd;
                }
            };
            w.aborted = true;
            w.transitionTo(.exited, now_ms);
            w.exit_reason = .aborted;
            aborted_count += 1;
        }
        return aborted_count;
    }

    /// Updates the turn budget (`delta` or `max_turns` in `1..=MAX_TURNS_TOPUP_LIMIT`)
    /// on a live external worker, returning the same JSON shape as `WorkerPool.updateTurnBudget`.
    pub fn updateTurnBudget(
        self: *ExternalWorkerRegistry,
        target: []const u8,
        delta: ?u64,
        max_turns: ?u64,
        resume_if_idle: bool,
    ) anyerror![]u8 {
        const a = self.allocator;
        if ((delta != null) == (max_turns != null)) return error.InvalidTurnBudget;
        if (delta) |d| if (d < 1 or d > worker_types.MAX_TURNS_TOPUP_LIMIT) return error.InvalidTurnBudget;
        if (max_turns) |m| if (m < 1 or m > worker_types.MAX_TURNS_TOPUP_LIMIT) return error.InvalidTurnBudget;

        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        const now_ms = self.nowMs();
        const w = self.findLocked(target) orelse return error.WorkerNotFound;
        if (w.state == .exited) return error.WorkerNotRunning;

        const next_budget: u64 = if (delta) |d|
            @min(w.turn_budget +| d, worker_types.MAX_TURNS_TOPUP_LIMIT)
        else
            max_turns.?;
        w.turn_budget = next_budget;
        w.max_turns = next_budget;
        var resumed = false;
        if (resume_if_idle and w.state == .idle) {
            replaceOpt(a, &w.last_error, null, 0);
            w.transitionTo(.running, now_ms);
            resumed = true;
        }
        return std.fmt.allocPrint(
            a,
            "{{\"worker_id\":{f},\"name\":{f},\"flavor\":\"external\",\"state\":{f},\"burst_turns\":{d},\"turn_budget\":{d},\"max_turns\":{d},\"turns\":{d},\"resumed\":{s}}}",
            .{
                json_text.Str{ .s = w.id },
                json_text.Str{ .s = w.name },
                json_text.Str{ .s = w.stateName() },
                w.burst_turns,
                w.turn_budget,
                w.max_turns,
                w.turns,
                if (resumed) "true" else "false",
            },
        );
    }

    /// Atomically unregisters and removes one worker (active or exited) under `mu`.
    /// Used by `DELETE /api/board/workers/external/<id>`.
    pub fn unregisterAndDelete(self: *ExternalWorkerRegistry, target: []const u8) anyerror![]u8 {
        const a = self.allocator;
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        self.expireLocked(self.nowMs());
        const at = self.findIndexLocked(target) orelse return error.WorkerNotFound;
        var dead = self.workers.orderedRemove(at);
        const remaining = self.workers.items.len;
        const wid = a.dupe(u8, dead.id) catch "";
        const nm = a.dupe(u8, dead.name) catch "";
        dead.exit_reason = .deleted;
        dead.deinit(a);
        defer if (wid.len > 0) a.free(wid);
        defer if (nm.len > 0) a.free(nm);
        return std.fmt.allocPrint(a, "{{\"command\":\"delete\",\"flavor\":\"external\",\"worker_id\":{f},\"name\":{f},\"deleted\":1,\"remaining\":{d}}}", .{
            json_text.Str{ .s = wid },
            json_text.Str{ .s = nm },
            remaining,
        });
    }

    /// Removes one worker. Refuses live rows with `error.WorkerStillActive`
    /// (mirrors `WorkerPool.deleteWorker`); exited and error rows are freed immediately.
    pub fn deleteWorker(self: *ExternalWorkerRegistry, target: []const u8) anyerror![]u8 {
        const a = self.allocator;
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        self.expireLocked(self.nowMs());
        const at = self.findIndexLocked(target) orelse return error.WorkerNotFound;
        if (self.workers.items[at].state != .exited and self.workers.items[at].state != .@"error") return error.WorkerStillActive;
        var dead = self.workers.orderedRemove(at);
        const remaining = self.workers.items.len;
        const wid = a.dupe(u8, dead.id) catch "";
        const nm = a.dupe(u8, dead.name) catch "";
        dead.exit_reason = .deleted;
        dead.deinit(a);
        defer if (wid.len > 0) a.free(wid);
        defer if (nm.len > 0) a.free(nm);
        return std.fmt.allocPrint(a, "{{\"command\":\"delete\",\"flavor\":\"external\",\"worker_id\":{f},\"name\":{f},\"deleted\":1,\"remaining\":{d}}}", .{
            json_text.Str{ .s = wid },
            json_text.Str{ .s = nm },
            remaining,
        });
    }

    /// Removes every exited/error row (`target == "ended"` bulk semantics).
    pub fn deleteEnded(self: *ExternalWorkerRegistry) anyerror![]u8 {
        const a = self.allocator;
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        self.expireLocked(self.nowMs());
        var write_idx: usize = 0;
        var deleted: usize = 0;
        var i: usize = 0;
        while (i < self.workers.items.len) : (i += 1) {
            if (self.workers.items[i].state == .exited or self.workers.items[i].state == .@"error") {
                var dead = self.workers.items[i];
                dead.exit_reason = .deleted;
                dead.deinit(a);
                deleted += 1;
            } else {
                self.workers.items[write_idx] = self.workers.items[i];
                write_idx += 1;
            }
        }
        self.workers.shrinkRetainingCapacity(write_idx);
        return std.fmt.allocPrint(a, "{{\"command\":\"delete\",\"flavor\":\"external\",\"target\":\"ended\",\"deleted\":{d},\"remaining\":{d}}}", .{ deleted, write_idx });
    }

    pub fn hasWorker(self: *ExternalWorkerRegistry, target: []const u8) bool {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        // Name/id scan without expiry: TTL freshness is applied by the
        // follow-up registry call (queueCommand/logJson/heartbeat) itself.
        for (self.workers.items) |*w| {
            if (std.mem.eql(u8, w.id, target) or std.mem.eql(u8, w.name, target)) return true;
        }
        return false;
    }

    /// True only when `target` exactly matches a stored external worker `id`
    /// (never a bare `ext-` prefix or a name match).
    pub fn hasWorkerId(self: *ExternalWorkerRegistry, target: []const u8) bool {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        for (self.workers.items) |*w| {
            if (std.mem.eql(u8, w.id, target)) return true;
        }
        return false;
    }

    /// True when `target` matches the `name` of a non-exited external worker
    /// after applying TTL expiry.
    pub fn hasLiveWorkerName(self: *ExternalWorkerRegistry, target: []const u8) bool {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        self.expireLocked(self.nowMs());
        for (self.workers.items) |*w| {
            if (w.state != .exited and std.mem.eql(u8, w.name, target)) return true;
        }
        return false;
    }

    /// True when `target` matches any stored external worker `id` or any live
    /// external worker `name` (after TTL expiry).
    pub fn hasLiveNameOrId(self: *ExternalWorkerRegistry, target: []const u8) bool {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        self.expireLocked(self.nowMs());
        for (self.workers.items) |*w| {
            if (std.mem.eql(u8, w.id, target)) return true;
            if (w.state != .exited and std.mem.eql(u8, w.name, target)) return true;
        }
        return false;
    }

    /// Delivers a centralized board notification to matching live external workers
    /// by queuing a `.steer` command drained on each worker's next heartbeat.
    pub fn deliverBoardNotificationWithMode(
        self: *ExternalWorkerRegistry,
        sender: []const u8,
        seq: u64,
        text: []const u8,
        targets: []const []const u8,
        mention_all: bool,
        mention_only_actives: bool,
        mention_only_idlers: bool,
        mode: worker_types.DeliveryMode,
    ) worker_types.DeliverySummary {
        var summary: worker_types.DeliverySummary = .{};
        if (mode == .none) return summary;

        const a = self.allocator;
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        self.expireLocked(self.nowMs());

        var msg_owned: ?[]u8 = null;
        defer if (msg_owned) |m| a.free(m);

        for (self.workers.items) |*w| {
            if (w.state == .exited) continue;
            if (std.mem.eql(u8, w.name, sender) or std.mem.eql(u8, w.id, sender)) continue;

            var explicit_target = false;
            for (targets) |t| {
                if (std.mem.eql(u8, t, w.name) or std.mem.eql(u8, t, w.id)) {
                    explicit_target = true;
                    break;
                }
            }
            const matched = explicit_target or mention_all or
                (mention_only_actives and mention_only_idlers and w.state != .paused) or
                (mention_only_actives and w.state == .running) or
                (mention_only_idlers and (w.state == .idle or w.state == .@"error"));
            if (!matched) continue;

            if (w.commands.items.len >= MAX_PENDING_COMMANDS) {
                summary.failed += 1;
                continue;
            }
            if (msg_owned == null) {
                msg_owned = std.fmt.allocPrint(a, "[Board #{d} from @{s}]\n{s}", .{ seq, sender, text }) catch {
                    summary.failed += 1;
                    continue;
                };
            }
            const copy = dupeCapAlloc(a, msg_owned.?, worker_log.MAX_MEM_TEXT_BYTES) catch {
                summary.failed += 1;
                continue;
            };
            w.next_cmd_seq += 1;
            w.commands.append(a, .{
                .seq = w.next_cmd_seq,
                .kind = .steer,
                .text = copy,
            }) catch {
                a.free(copy);
                summary.failed += 1;
                continue;
            };
            if (w.state == .running) {
                if (mode == .follow_up) {
                    summary.queued += 1;
                } else {
                    summary.steered += 1;
                }
            } else if (w.state == .paused) {
                summary.queued += 1;
            } else {
                summary.woken += 1;
            }
        }
        return summary;
    }

    pub fn count(self: *ExternalWorkerRegistry) usize {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        self.expireLocked(self.nowMs());
        return self.workers.items.len;
    }

    fn appendWorkerRowLocked(self: *ExternalWorkerRegistry, out: *std.ArrayList(u8), w: *ExternalWorker, now_ms: i64) !void {
        const a = self.allocator;
        try out.print(a, "{{\"worker_id\":{f},\"name\":{f},\"flavor\":\"external\",\"model\":{f},\"access_mode\":{f},\"cwd_rel\":{f},\"worktree_rel\":null,\"state\":{f},\"turns\":{d},\"burst_turns\":{d},\"turn_budget\":{d},\"max_turns\":{d},\"tool_calls\":{d},\"thinking_chars\":{d},\"streaming_chars\":{d},\"last_event_ms\":{d},\"queued_steers\":{d},\"queued_follow_ups\":0,\"max_context_tokens\":{d},\"context_tokens\":{d},\"ctx_pct\":{d},\"compact_threshold_pct\":{d},\"compactions\":{d},\"compacting\":{s},\"last_compact_model\":", .{
            json_text.Str{ .s = w.id },
            json_text.Str{ .s = w.name },
            json_text.Str{ .s = w.model },
            json_text.Str{ .s = w.access_mode.name() },
            json_text.Str{ .s = w.cwd_rel },
            json_text.Str{ .s = w.stateName() },
            w.turns,
            w.burst_turns,
            w.turn_budget,
            w.max_turns,
            w.tool_calls,
            w.thinking_chars,
            w.streaming_chars,
            w.last_event_ms,
            w.commands.items.len,
            w.max_context_tokens,
            w.context_tokens,
            w.ctx_pct,
            w.compact_threshold_pct,
            w.compactions,
            if (w.compacting) "true" else "false",
        });
        if (w.last_compact_model.len > 0) {
            try out.print(a, "{f}", .{json_text.Str{ .s = w.last_compact_model }});
        } else {
            try out.appendSlice(a, "null");
        }
        try out.print(a, ",\"stall_sec\":{d},\"active_sec\":{d},\"prompt_tokens\":{d},\"completion_tokens\":{d},\"cached_tokens\":{d}", .{
            w.stallSec(now_ms),
            w.activeSec(now_ms),
            w.prompt_tokens,
            w.completion_tokens,
            w.cached_tokens,
        });
        if (w.active_tool) |at| try out.print(a, ",\"active_tool\":{f}", .{json_text.Str{ .s = at }});
        if (w.active_tool_args) |aa| if (aa.len > 0) try out.print(a, ",\"active_tool_args\":{f}", .{json_text.Str{ .s = aa }});
        if (w.last_error) |le| try out.print(a, ",\"last_error\":{f}", .{json_text.Str{ .s = le }});
        const think_prev = worker_log.tailUtf8(w.thinking_text, worker_log.MAX_THINKING_PREVIEW_BYTES);
        if (think_prev.len > 0) try out.print(a, ",\"thinking_preview\":{f}", .{json_text.Str{ .s = think_prev }});
        try out.print(a, ",\"ttl_ms\":{d},\"last_heartbeat_ms\":{d},\"registered_ms\":{d}", .{ w.ttl_ms, w.last_heartbeat_ms, w.registered_ms });
        if (w.state == .exited) {
            if (w.exit_code) |ec| try out.print(a, ",\"exit_code\":{d}", .{ec});
        }
        try out.append(a, '}');
    }

    /// Runs TTL expiry, then appends external rows as a comma-joined fragment
    /// (no brackets) for splicing into a `{"workers":[...]}` envelope. When the
    /// registry is empty the fragment is empty (caller emits `[]` unchanged).
    /// `out` may be a fresh list or a list already holding prior worker rows.
    pub fn appendWorkersJson(self: *ExternalWorkerRegistry, out: *std.ArrayList(u8)) anyerror!void {
        const a = self.allocator;
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        const now_ms = self.nowMs();
        self.expireLocked(now_ms);
        for (self.workers.items) |*w| {
            if (out.items.len > 0) {
                // Comma unless the buffer ends (ignoring whitespace) with '[' or ','.
                var tail: u8 = 0;
                var ti = out.items.len;
                while (ti > 0) {
                    ti -= 1;
                    const c = out.items[ti];
                    if (c == ' ' or c == '\t' or c == '\r' or c == '\n') continue;
                    tail = c;
                    break;
                }
                if (tail != '[' and tail != ',') try out.append(a, ',');
            }
            try appendWorkerRowLocked(self, out, w, now_ms);
        }
    }

    /// Same shape as appending to a fresh list: `[{...},{...}]` (handles its own expiry).
    pub fn workersJson(self: *ExternalWorkerRegistry) anyerror![]u8 {
        const a = self.allocator;
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(a);
        try out.appendSlice(a, "[");
        try self.appendWorkersJson(&out);
        try out.appendSlice(a, "]");
        return out.toOwnedSlice(a);
    }

    /// Worker log JSON with the same shape as `WorkerLog.queryJsonWithLive`
    /// (including the `live` streaming snapshot the Log drawer polls).
    pub fn logJson(
        self: *ExternalWorkerRegistry,
        allocator: std.mem.Allocator,
        target: []const u8,
        category_filter: ?LogCategory,
        since_seq: u64,
        limit_raw: usize,
    ) anyerror![]u8 {
        const a = allocator;
        const limit = @max(@as(usize, 1), @min(limit_raw, worker_log.MAX_LOG_ENTRIES));
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        const now_ms = self.nowMs();
        const w = self.findLocked(target) orelse return error.WorkerNotFound;
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(a);
        const live_think = worker_log.tailUtf8(w.thinking_text, worker_log.MAX_LIVE_STREAM_BYTES);
        const live_asst = worker_log.tailUtf8(w.assistant_text, worker_log.MAX_LIVE_STREAM_BYTES);
        try out.print(a, "{{\"worker_id\":{f},\"name\":{f},\"flavor\":\"external\",\"state\":{f},\"turns\":{d},\"tool_calls\":{d}", .{
            json_text.Str{ .s = w.id },
            json_text.Str{ .s = w.name },
            json_text.Str{ .s = w.stateName() },
            w.turns,
            w.tool_calls,
        });
        if (w.prompt_tokens > 0 or w.completion_tokens > 0) {
            try out.print(a, ",\"prompt_tokens\":{d},\"completion_tokens\":{d},\"cached_tokens\":{d}", .{ w.prompt_tokens, w.completion_tokens, w.cached_tokens });
        }
        try out.print(a, ",\"head\":{d},\"counts\":{{\"lifecycle\":{d},\"thinking\":{d},\"assistant\":{d},\"tool\":{d},\"board\":{d},\"usage\":{d},\"compaction\":{d}}}", .{
            w.next_log_seq,
            w.counts[@backingInt(LogCategory.lifecycle)],
            w.counts[@backingInt(LogCategory.thinking)],
            w.counts[@backingInt(LogCategory.assistant)],
            w.counts[@backingInt(LogCategory.tool)],
            w.counts[@backingInt(LogCategory.board)],
            w.counts[@backingInt(LogCategory.usage)],
            w.compaction_count,
        });
        try out.print(a, ",\"live\":{{\"turn\":{d},\"thinking_text\":{f},\"thinking_chars\":{d},\"assistant_text\":{f},\"streaming_chars\":{d}", .{
            w.turns,
            json_text.Str{ .s = live_think },
            w.thinking_chars,
            json_text.Str{ .s = live_asst },
            w.streaming_chars,
        });
        if (w.active_tool) |at| if (at.len > 0) {
            try out.print(a, ",\"active_tool\":{f}", .{json_text.Str{ .s = at }});
            if (w.active_tool_args) |ata| if (ata.len > 0) {
                try out.print(a, ",\"active_tool_args\":{f}", .{json_text.Str{ .s = worker_log.truncateUtf8(ata, worker_log.MAX_SUMMARY_BYTES) }});
            };
        };
        try out.appendSlice(a, "},\"entries\":[");

        const total = w.logs.items.len;
        var emitted: usize = 0;
        var i: usize = 0;
        while (i < total and emitted < limit) : (i += 1) {
            const idx = (w.log_ring_start + i) % total;
            const e = w.logs.items[idx];
            if (e.seq <= since_seq) continue;
            if (category_filter) |cf| if (e.category != cf) continue;
            if (emitted > 0) try out.append(a, ',');
            try out.print(a, "{{\"seq\":{d},\"ts_ms\":{d},\"turn\":{d},\"category\":{f},\"kind\":{f}", .{
                e.seq,
                e.ts_ms,
                e.turn,
                json_text.Str{ .s = e.category.name() },
                json_text.Str{ .s = e.kind },
            });
            if (e.tool) |t| if (t.len > 0) try out.print(a, ",\"tool\":{f}", .{json_text.Str{ .s = t }});
            if (e.is_error) |ie| try out.print(a, ",\"is_error\":{s}", .{if (ie) "true" else "false"});
            if (e.duration_ms) |d| try out.print(a, ",\"duration_ms\":{d}", .{d});
            if (e.summary) |s| if (s.len > 0) try out.print(a, ",\"summary\":{f}", .{json_text.Str{ .s = s }});
            if (e.text) |t| if (t.len > 0) try out.print(a, ",\"text\":{f}", .{json_text.Str{ .s = t }});
            try out.append(a, '}');
            emitted += 1;
        }
        _ = now_ms;
        try out.appendSlice(a, "]}");
        return out.toOwnedSlice(a);
    }
};

// ── Host Unit Tests ─────────────────────────────────────────────────────

fn expectContains(haystack: []const u8, needle: []const u8) !void {
    try std.testing.expect(std.mem.indexOf(u8, haystack, needle) != null);
}

test "external_workers: register rejects dup names, ids, bad names, too many" {
    const a = std.testing.allocator;
    var reg = ExternalWorkerRegistry.init(a, std.testing.io);
    defer reg.deinit();

    const j1 = try reg.register(.{ .name = "ext-alpha", .model = "demo/model-1", .access_mode = "full_access" });
    defer a.free(j1);
    try expectContains(j1, "\"flavor\":\"external\"");
    try expectContains(j1, "\"name\":\"ext-alpha\"");
    try expectContains(j1, "\"worker_id\":\"ext-1\"");

    try expectError(error.DuplicateWorkerName, reg.register(.{ .name = "ext-alpha" }));
    try expectError(error.DuplicateWorkerId, reg.register(.{ .name = "ext-beta", .worker_id = "ext-1" }));
    try expectError(error.InvalidWorkerId, reg.register(.{ .name = "ext-beta", .worker_id = "nope-1" }));
    try expectError(error.InvalidWorkerName, reg.register(.{ .name = "Bad Name" }));
    try expectError(error.InvalidWorkerName, reg.register(.{ .name = "all" }));
    try expectError(error.InvalidAccessMode, reg.register(.{ .name = "ext-beta", .access_mode = "root" }));

    const j2 = try reg.register(.{ .name = "ext-beta", .worker_id = "ext-custom1", .state = "idle" });
    defer a.free(j2);
    try expectContains(j2, "\"worker_id\":\"ext-custom1\"");
    try expectContains(j2, "\"state\":\"idle\"");
    try std.testing.expectEqual(@as(usize, 2), reg.count());
}

test "external_workers: merged workers JSON matches native row shape" {
    const a = std.testing.allocator;
    var reg = ExternalWorkerRegistry.init(a, std.testing.io);
    defer reg.deinit();

    const r = try reg.register(.{
        .name = "ext-gamma",
        .model = "meta/muse-ember-1.1:free",
        .access_mode = "read_only",
        .cwd_rel = "packages/api",
        .max_context_tokens = 200_000,
        .max_turns = 42,
    });
    defer a.free(r);
    const hb = try reg.heartbeat("ext-gamma", .{
        .state = "running",
        .turns = 3,
        .burst_turns = 3,
        .turn_budget = 42,
        .tool_calls = 7,
        .prompt_tokens = 1200,
        .completion_tokens = 300,
        .cached_tokens = 50,
        .context_tokens = 50_000,
        .thinking_text = "planning the fix",
        .thinking_chars = 17,
        .assistant_text = "hello",
        .active_tool = "read_file",
        .has_active_tool = true,
    });
    defer a.free(hb);
    try expectContains(hb, "\"commands\":[]");

    const merged = try reg.workersJson();
    defer a.free(merged);
    try expectContains(merged, "\"flavor\":\"external\"");
    try expectContains(merged, "\"worktree_rel\":null");
    try expectContains(merged, "\"turn_budget\":42");
    try expectContains(merged, "\"ctx_pct\":25");
    try expectContains(merged, "\"active_tool\":\"read_file\"");
    try expectContains(merged, "\"thinking_preview\":\"planning the fix\"");
    try expectContains(merged, "\"prompt_tokens\":1200");

    // Fragment splice: appending to a list holding a prior row adds one comma.
    var frag: std.ArrayList(u8) = .empty;
    defer frag.deinit(a);
    try frag.appendSlice(a, "[{\"worker_id\":\"w1\"}");
    try reg.appendWorkersJson(&frag);
    try frag.appendSlice(a, "]");
    try expectContains(frag.items, ",{\"worker_id\":\"ext-1\"");
}

test "external_workers: heartbeat log ring + logJson filtering" {
    const a = std.testing.allocator;
    var reg = ExternalWorkerRegistry.init(a, std.testing.io);
    defer reg.deinit();
    const r = try reg.register(.{ .name = "ext-delta" });
    defer a.free(r);

    const hb = try reg.heartbeat("ext-1", .{
        .turns = 2,
        .logs = &.{
            .{ .turn = 1, .category = .thinking, .kind = "thinking", .text = "pondering", .summary = "pondering" },
            .{ .turn = 2, .category = .tool, .kind = "tool_call", .tool = "bash", .summary = "ls", .duration_ms = 12 },
            .{ .turn = 2, .category = .assistant, .kind = "assistant", .text = "done thinking" },
        },
        .events = &.{"{\"event\":\"turn_end\"}"},
    });
    defer a.free(hb);

    const all = try reg.logJson(a, "ext-delta", null, 0, 200);
    defer a.free(all);
    try expectContains(all, "\"flavor\":\"external\"");
    try expectContains(all, "\"head\":3");
    try expectContains(all, "\"thinking\":1");
    try expectContains(all, "\"tool\":1");
    try expectContains(all, "\"kind\":\"tool_call\"");
    try expectContains(all, "\"summary\":\"ls\"");
    try expectContains(all, "\"duration_ms\":12");
    try expectContains(all, "\"live\":{");

    const tools_only = try reg.logJson(a, "ext-1", .tool, 0, 200);
    defer a.free(tools_only);
    try expectContains(tools_only, "\"tool\":\"bash\"");
    try std.testing.expect(std.mem.indexOf(u8, tools_only, "pondering") == null);

    const since = try reg.logJson(a, "ext-1", null, 1, 200);
    defer a.free(since);
    try std.testing.expect(std.mem.indexOf(u8, since, "\"seq\":1") == null);
    try expectContains(since, "\"seq\":2");

    try expectError(error.WorkerNotFound, reg.logJson(a, "ext-nope", null, 0, 10));
}

test "external_workers: pause/resume/abort/steer command drain on heartbeat" {
    const a = std.testing.allocator;
    var reg = ExternalWorkerRegistry.init(a, std.testing.io);
    defer reg.deinit();
    const r = try reg.register(.{ .name = "ext-epsilon" });
    defer a.free(r);

    const p = try reg.queueCommand("ext-epsilon", .pause, null);
    defer a.free(p);
    try expectContains(p, "\"command\":\"pause\"");
    try expectContains(p, "\"state\":\"paused\"");
    try expectContains(p, "\"queued\":true");

    const s = try reg.queueCommand("ext-1", .steer, "focus on tests");
    defer a.free(s);
    try expectContains(s, "\"command\":\"steer\"");

    try expectError(error.EmptyMessage, reg.queueCommand("ext-1", .steer, ""));
    try expectError(error.WorkerNotFound, reg.queueCommand("ext-nope", .pause, null));

    const hb1 = try reg.heartbeat("ext-1", .{ .state = "paused" });
    defer a.free(hb1);
    try expectContains(hb1, "\"commands\":[{\"seq\":1,\"command\":\"pause\"},{\"seq\":2,\"command\":\"steer\",\"text\":\"focus on tests\"}]");

    // Drained: a second heartbeat sees an empty queue.
    const hb2 = try reg.heartbeat("ext-1", .{});
    defer a.free(hb2);
    try expectContains(hb2, "\"commands\":[]");

    const dup_resume = try reg.queueCommand("ext-1", .resume_cmd, null);
    defer a.free(dup_resume);
    try expectContains(dup_resume, "\"command\":\"resume\"");
    try expectContains(dup_resume, "\"state\":\"running\"");
    // Resume on a now-running worker is rejected.
    try expectError(error.WorkerNotPaused, reg.queueCommand("ext-1", .resume_cmd, null));

    const ab = try reg.queueCommand("ext-1", .abort, null);
    defer a.free(ab);
    try expectContains(ab, "\"state\":\"exited\"");
    try expectError(error.WorkerNotRunning, reg.queueCommand("ext-1", .pause, null));

    const rows = try reg.workersJson();
    defer a.free(rows);
    try expectContains(rows, "\"state\":\"exited\"");
}

test "external_workers: DELETE refuses live rows, frees exited rows, deleteEnded bulk" {
    const a = std.testing.allocator;
    var reg = ExternalWorkerRegistry.init(a, std.testing.io);
    defer reg.deinit();
    const r1 = try reg.register(.{ .name = "ext-zeta" });
    defer a.free(r1);
    const r2 = try reg.register(.{ .name = "ext-eta" });
    defer a.free(r2);

    try expectError(error.WorkerStillActive, reg.deleteWorker("ext-1"));

    const u = try reg.unregister("ext-1");
    defer a.free(u);
    try expectContains(u, "\"state\":\"exited\"");

    const d = try reg.deleteWorker("ext-zeta");
    defer a.free(d);
    try expectContains(d, "\"deleted\":1");
    try expectContains(d, "\"remaining\":1");
    try expectError(error.WorkerNotFound, reg.deleteWorker("ext-1"));

    const d2 = try reg.unregister("ext-eta");
    defer a.free(d2);
    const bulk = try reg.deleteEnded();
    defer a.free(bulk);
    try expectContains(bulk, "\"deleted\":1");
    try std.testing.expectEqual(@as(usize, 0), reg.count());
}

test "external_workers: TTL expiry transitions running/idle to exited and revives" {
    const a = std.testing.allocator;
    var reg = ExternalWorkerRegistry.init(a, std.testing.io);
    defer reg.deinit();
    const r = try reg.register(.{ .name = "ext-theta", .ttl_ms = 1_000 });
    defer a.free(r);

    // Backdate the heartbeat past the TTL, then any read path expires the row.
    {
        reg.mu.lockUncancelable(reg.io);
        reg.workers.items[0].last_heartbeat_ms = reg.nowMs() - 5_000;
        reg.mu.unlock(reg.io);
    }
    const rows = try reg.workersJson();
    defer a.free(rows);
    try expectContains(rows, "\"state\":\"exited\"");

    // A late heartbeat revives a TTL-expired worker (exit_reason is ttl).
    const hb = try reg.heartbeat("ext-1", .{ .turns = 9 });
    defer a.free(hb);
    try expectContains(hb, "\"state\":\"running\"");
    try expectContains(hb, "\"ttl_ms\":1000");

    // Explicit unregister is NOT revived by a late heartbeat.
    const u = try reg.unregister("ext-1");
    defer a.free(u);
    const hb2 = try reg.heartbeat("ext-1", .{});
    defer a.free(hb2);
    try expectContains(hb2, "\"state\":\"exited\"");
}

test "external_workers: formatExternalId + isExternalId" {
    var buf: [48]u8 = undefined;
    try std.testing.expectEqualStrings("ext-0", formatExternalId(0, &buf));
    try std.testing.expectEqualStrings("ext-1", formatExternalId(1, &buf));
    try std.testing.expectEqualStrings("ext-z", formatExternalId(35, &buf));
    try std.testing.expectEqualStrings("ext-10", formatExternalId(36, &buf));
    try std.testing.expect(isExternalId("ext-9"));
    try std.testing.expect(!isExternalId("rev-sushi-1"));
    try std.testing.expect(CommandKind.parse("resume") == .resume_cmd);
    try std.testing.expect(CommandKind.parse("bogus") == null);
}

test "hunt repro: external_workers TTL revival must not duplicate a live worker name" {
    const a = std.testing.allocator;
    var reg = ExternalWorkerRegistry.init(a, std.testing.io);
    defer reg.deinit();

    const r1 = try reg.register(.{ .name = "alpha", .ttl_ms = 1_000 });
    defer a.free(r1);
    try expectContains(r1, "\"worker_id\":\"ext-1\"");

    // Expire ext-1 via TTL.
    {
        reg.mu.lockUncancelable(reg.io);
        reg.workers.items[0].last_heartbeat_ms = reg.nowMs() - 5_000;
        reg.mu.unlock(reg.io);
    }

    // Reusing name "alpha" succeeds because ext-1 expired to .exited.
    const r2 = try reg.register(.{ .name = "alpha", .ttl_ms = 60_000 });
    defer a.free(r2);
    try expectContains(r2, "\"worker_id\":\"ext-2\"");

    // Late revival heartbeat from expired ext-1 must be rejected without mutating ext-1.
    try expectError(error.DuplicateWorkerName, reg.heartbeat("ext-1", .{ .turns = 2 }));
    {
        reg.mu.lockUncancelable(reg.io);
        defer reg.mu.unlock(reg.io);
        try std.testing.expectEqual(@as(u64, 0), reg.workers.items[0].turns);
        try std.testing.expectEqual(WorkerState.exited, reg.workers.items[0].state);
    }

    // A final exited heartbeat from superseded ext-1 succeeds cleanly without reviving it.
    const hb_exit = try reg.heartbeat("ext-1", .{ .state = "exited", .exit_code = 0 });
    defer a.free(hb_exit);
    try expectContains(hb_exit, "\"state\":\"exited\"");

    var live_alpha: usize = 0;
    {
        reg.mu.lockUncancelable(reg.io);
        defer reg.mu.unlock(reg.io);
        for (reg.workers.items) |*w| {
            if (w.state != .exited and std.mem.eql(u8, w.name, "alpha")) live_alpha += 1;
        }
    }
    try std.testing.expectEqual(@as(usize, 1), live_alpha);
}

test "hunt repro: external_workers heartbeat with both turn_budget and max_turns preserves explicit turn_budget" {
    const a = std.testing.allocator;
    var reg = ExternalWorkerRegistry.init(a, std.testing.io);
    defer reg.deinit();

    const r1 = try reg.register(.{ .name = "budget-check", .max_turns = 96 });
    defer a.free(r1);

    const hb = try reg.heartbeat("ext-1", .{ .turn_budget = 20, .max_turns = 96 });
    defer a.free(hb);
    const rows = try reg.workersJson();
    defer a.free(rows);
    try expectContains(rows, "\"turn_budget\":20");
    try expectContains(rows, "\"max_turns\":96");

    // max_turns without turn_budget mirrors into turn_budget.
    const hb2 = try reg.heartbeat("ext-1", .{ .max_turns = 40 });
    defer a.free(hb2);
    const rows2 = try reg.workersJson();
    defer a.free(rows2);
    try expectContains(rows2, "\"turn_budget\":40");
    try expectContains(rows2, "\"max_turns\":40");

    // turn_budget without max_turns preserves max_turns.
    const hb3 = try reg.heartbeat("ext-1", .{ .turn_budget = 15 });
    defer a.free(hb3);
    const rows3 = try reg.workersJson();
    defer a.free(rows3);
    try expectContains(rows3, "\"turn_budget\":15");
    try expectContains(rows3, "\"max_turns\":40");

    // Omitting both preserves existing turn_budget and max_turns.
    const hb4 = try reg.heartbeat("ext-1", .{ .turns = 3 });
    defer a.free(hb4);
    const rows4 = try reg.workersJson();
    defer a.free(rows4);
    try expectContains(rows4, "\"turn_budget\":15");
    try expectContains(rows4, "\"max_turns\":40");
}

test "hunt repro: external_workers error-state worker must TTL-expire or be deletable to avoid permanent slot leak" {
    const a = std.testing.allocator;
    var reg = ExternalWorkerRegistry.init(a, std.testing.io);
    defer reg.deinit();

    const r1 = try reg.register(.{ .name = "err-worker", .ttl_ms = 1_000 });
    defer a.free(r1);
    const hb_run = try reg.heartbeat("ext-1", .{ .active_tool = "bash", .has_active_tool = true });
    defer a.free(hb_run);
    const hb = try reg.heartbeat("ext-1", .{ .state = "error", .last_error = "fatal crash", .has_last_error = true, .exit_code = 1 });
    defer a.free(hb);

    // Before TTL expiry: status reports "error" + last_error, stall_sec is 0 even with a prior active_tool.
    {
        reg.mu.lockUncancelable(reg.io);
        reg.workers.items[0].active_tool_started_ms = reg.nowMs() - 300_000;
        reg.mu.unlock(reg.io);
    }
    const before = try reg.workersJson();
    defer a.free(before);
    try expectContains(before, "\"state\":\"error\"");
    try expectContains(before, "\"last_error\":\"fatal crash\"");
    try expectContains(before, "\"stall_sec\":0");
    try expectError(error.DuplicateWorkerName, reg.register(.{ .name = "err-worker" }));

    // After TTL expiry: transitions to exited, preserves last_error, emits exit_code, and frees the name.
    {
        reg.mu.lockUncancelable(reg.io);
        reg.workers.items[0].last_heartbeat_ms = reg.nowMs() - 5_000;
        reg.mu.unlock(reg.io);
    }
    const after = try reg.workersJson();
    defer a.free(after);
    try expectContains(after, "\"state\":\"exited\"");
    try expectContains(after, "\"last_error\":\"fatal crash\"");
    try expectContains(after, "\"exit_code\":1");

    const r_reuse = try reg.register(.{ .name = "err-worker", .ttl_ms = 0 });
    defer a.free(r_reuse);
    try expectContains(r_reuse, "\"worker_id\":\"ext-2\"");
    const hb_err2 = try reg.heartbeat("ext-2", .{ .state = "error", .last_error = "no-ttl crash", .has_last_error = true });
    defer a.free(hb_err2);

    // Both TTL-expired ext-1 and unexpired ttl_ms=0 error ext-2 are deletable.
    const del1 = try reg.deleteWorker("ext-1");
    defer a.free(del1);
    try expectContains(del1, "\"deleted\":1");

    const del2 = try reg.deleteWorker("ext-2");
    defer a.free(del2);
    try expectContains(del2, "\"deleted\":1");
    try std.testing.expectEqual(@as(usize, 0), reg.count());

    // Bulk deleteEnded clears unexpired error rows too.
    const r3 = try reg.register(.{ .name = "err-bulk", .ttl_ms = 0, .state = "error" });
    defer a.free(r3);
    const bulk = try reg.deleteEnded();
    defer a.free(bulk);
    try expectContains(bulk, "\"deleted\":1");
    try std.testing.expectEqual(@as(usize, 0), reg.count());
}

test "external_workers: capacity eviction prefers exited over error and still evicts error when full" {
    const a = std.testing.allocator;
    var reg = ExternalWorkerRegistry.init(a, std.testing.io);
    defer reg.deinit();

    // Fill registry to capacity: slot 0 is older error, slot 1 is newer exited, rest running.
    const r0 = try reg.register(.{ .name = "slot-err", .ttl_ms = 0, .state = "error" });
    defer a.free(r0);
    const r1 = try reg.register(.{ .name = "slot-exited", .ttl_ms = 0, .state = "exited" });
    defer a.free(r1);
    {
        reg.mu.lockUncancelable(reg.io);
        reg.workers.items[0].last_heartbeat_ms = 100;
        reg.workers.items[1].last_heartbeat_ms = 200;
        reg.mu.unlock(reg.io);
    }
    var nbuf: [32]u8 = undefined;
    for (2..MAX_EXTERNAL_WORKERS) |i| {
        const nm = std.fmt.bufPrint(&nbuf, "run-{d}", .{i}) catch unreachable;
        const r = try reg.register(.{ .name = nm, .ttl_ms = 0 });
        a.free(r);
    }

    // Adding one more evicts the exited row first, keeping the unexpired error row visible.
    const r_over1 = try reg.register(.{ .name = "over-1", .ttl_ms = 0 });
    defer a.free(r_over1);
    try std.testing.expect(reg.hasWorker("slot-err"));
    try std.testing.expect(!reg.hasWorker("slot-exited"));

    // Now zero exited rows remain; adding another evicts the error row instead of failing TooManyWorkers.
    const r_over2 = try reg.register(.{ .name = "over-2", .ttl_ms = 0 });
    defer a.free(r_over2);
    try std.testing.expect(!reg.hasWorker("slot-err"));
    try std.testing.expectEqual(@as(usize, MAX_EXTERNAL_WORKERS), reg.count());

    // With all slots running, capacity rejects with TooManyWorkers.
    try expectError(error.TooManyWorkers, reg.register(.{ .name = "over-3", .ttl_ms = 0 }));
}

test "external_workers: recovery to running or idle clears stale last_error while error/exited preserves it" {
    const a = std.testing.allocator;
    var reg = ExternalWorkerRegistry.init(a, std.testing.io);
    defer reg.deinit();

    const r1 = try reg.register(.{ .name = "ext-rec", .ttl_ms = 0 });
    defer a.free(r1);
    const hb_err = try reg.heartbeat("ext-1", .{
        .state = "error",
        .last_error = "tool call cut before completion: read_file",
        .has_last_error = true,
    });
    defer a.free(hb_err);

    // Keepalive without state/last_error preserves the unrecovered error.
    const hb_keep = try reg.heartbeat("ext-1", .{});
    defer a.free(hb_keep);
    const j_err = try reg.workersJson();
    defer a.free(j_err);
    try expectContains(j_err, "\"state\":\"error\"");
    try expectContains(j_err, "\"last_error\":\"tool call cut before completion: read_file\"");

    // Transitioning back to running clears stale last_error even when last_error is omitted.
    const hb_run = try reg.heartbeat("ext-1", .{ .state = "running" });
    defer a.free(hb_run);
    const j_run = try reg.workersJson();
    defer a.free(j_run);
    try expectContains(j_run, "\"state\":\"running\"");
    try std.testing.expect(std.mem.indexOf(u8, j_run, "\"last_error\"") == null);

    // Explicit last_error while running survives a same-state running keepalive, then clears on idle.
    const hb_warn = try reg.heartbeat("ext-1", .{
        .state = "running",
        .last_error = "transient retry",
        .has_last_error = true,
    });
    defer a.free(hb_warn);
    const hb_run2 = try reg.heartbeat("ext-1", .{ .state = "running" });
    defer a.free(hb_run2);
    const j_warn = try reg.workersJson();
    defer a.free(j_warn);
    try expectContains(j_warn, "\"last_error\":\"transient retry\"");

    const hb_idle = try reg.heartbeat("ext-1", .{ .state = "idle" });
    defer a.free(hb_idle);
    const j_idle = try reg.workersJson();
    defer a.free(j_idle);
    try expectContains(j_idle, "\"state\":\"idle\"");
    try std.testing.expect(std.mem.indexOf(u8, j_idle, "\"last_error\"") == null);

    // Direct error -> idle recovery also clears stale last_error.
    const hb_err2 = try reg.heartbeat("ext-1", .{
        .state = "error",
        .last_error = "tool call cut before completion: read_file",
        .has_last_error = true,
    });
    defer a.free(hb_err2);
    const hb_idle2 = try reg.heartbeat("ext-1", .{ .state = "idle" });
    defer a.free(hb_idle2);
    const j_idle2 = try reg.workersJson();
    defer a.free(j_idle2);
    try expectContains(j_idle2, "\"state\":\"idle\"");
    try std.testing.expect(std.mem.indexOf(u8, j_idle2, "\"last_error\"") == null);

    // Unrecovered error -> exited still preserves last_error.
    const hb_err3 = try reg.heartbeat("ext-1", .{
        .state = "error",
        .last_error = "unrecovered failure",
        .has_last_error = true,
    });
    defer a.free(hb_err3);
    const hb_exit = try reg.heartbeat("ext-1", .{ .state = "exited", .exit_code = 1 });
    defer a.free(hb_exit);
    const j_exit = try reg.workersJson();
    defer a.free(j_exit);
    try expectContains(j_exit, "\"state\":\"exited\"");
    try expectContains(j_exit, "\"last_error\":\"unrecovered failure\"");
}

test "external_workers: queueCommand resume and updateTurnBudget resume clear stale last_error" {
    const a = std.testing.allocator;
    var reg = ExternalWorkerRegistry.init(a, std.testing.io);
    defer reg.deinit();

    // 1. error -> pause -> resume -> heartbeat("running") must clear last_error immediately and keep it cleared.
    const r1 = try reg.register(.{ .name = "ext-pause-res", .ttl_ms = 0 });
    defer a.free(r1);
    const hb_err = try reg.heartbeat("ext-1", .{
        .state = "error",
        .last_error = "tool call cut before completion: read_file",
        .has_last_error = true,
    });
    defer a.free(hb_err);
    const q_pause = try reg.queueCommand("ext-1", .pause, null);
    defer a.free(q_pause);
    const q_res = try reg.queueCommand("ext-1", .resume_cmd, null);
    defer a.free(q_res);
    const j_res = try reg.workersJson();
    defer a.free(j_res);
    try expectContains(j_res, "\"state\":\"running\"");
    try std.testing.expect(std.mem.indexOf(u8, j_res, "\"last_error\"") == null);

    const hb_run = try reg.heartbeat("ext-1", .{ .state = "running" });
    defer a.free(hb_run);
    const j_run = try reg.workersJson();
    defer a.free(j_run);
    try expectContains(j_run, "\"state\":\"running\"");
    try std.testing.expect(std.mem.indexOf(u8, j_run, "\"last_error\"") == null);

    // 2. idle (with explicit last_error) -> updateTurnBudget(resume_if_idle=true) -> heartbeat("running") clears last_error.
    const hb_idle_err = try reg.heartbeat("ext-1", .{
        .state = "idle",
        .last_error = "stale idle err",
        .has_last_error = true,
    });
    defer a.free(hb_idle_err);
    const j_before = try reg.workersJson();
    defer a.free(j_before);
    try expectContains(j_before, "\"last_error\":\"stale idle err\"");

    const tb = try reg.updateTurnBudget("ext-1", 16, null, true);
    defer a.free(tb);
    try expectContains(tb, "\"resumed\":true");
    const j_tb = try reg.workersJson();
    defer a.free(j_tb);
    try expectContains(j_tb, "\"state\":\"running\"");
    try std.testing.expect(std.mem.indexOf(u8, j_tb, "\"last_error\"") == null);

    const hb_run2 = try reg.heartbeat("ext-1", .{ .state = "running" });
    defer a.free(hb_run2);
    const j_run2 = try reg.workersJson();
    defer a.free(j_run2);
    try expectContains(j_run2, "\"state\":\"running\"");
    try std.testing.expect(std.mem.indexOf(u8, j_run2, "\"last_error\"") == null);
}

test "external_workers: TTL revival via running or bare keepalive clears stale last_error while error/paused preserves it" {
    const a = std.testing.allocator;
    var reg = ExternalWorkerRegistry.init(a, std.testing.io);
    defer reg.deinit();

    // Helper setup: worker 1 expires from error and revives with heartbeat("running").
    const r1 = try reg.register(.{ .name = "ext-ttl-run", .ttl_ms = 1_000 });
    defer a.free(r1);
    const hb_err1 = try reg.heartbeat("ext-1", .{
        .state = "error",
        .last_error = "tool call cut before completion: read_file",
        .has_last_error = true,
    });
    defer a.free(hb_err1);
    {
        reg.mu.lockUncancelable(reg.io);
        reg.workers.items[0].last_heartbeat_ms = reg.nowMs() - 5_000;
        reg.mu.unlock(reg.io);
    }
    const j_exp1 = try reg.workersJson();
    defer a.free(j_exp1);
    try expectContains(j_exp1, "\"state\":\"exited\"");
    try expectContains(j_exp1, "\"last_error\":\"tool call cut before completion: read_file\"");

    const hb_rev_run = try reg.heartbeat("ext-1", .{ .state = "running" });
    defer a.free(hb_rev_run);
    const j_rev1 = try reg.workersJson();
    defer a.free(j_rev1);
    try expectContains(j_rev1, "\"state\":\"running\"");
    try std.testing.expect(std.mem.indexOf(u8, j_rev1, "\"last_error\"") == null);

    // Worker 2 expires from error and revives with a bare keepalive {}.
    const r2 = try reg.register(.{ .name = "ext-ttl-keep", .ttl_ms = 1_000 });
    defer a.free(r2);
    const hb_err2 = try reg.heartbeat("ext-2", .{
        .state = "error",
        .last_error = "cut error before ttl",
        .has_last_error = true,
    });
    defer a.free(hb_err2);
    {
        reg.mu.lockUncancelable(reg.io);
        reg.workers.items[1].last_heartbeat_ms = reg.nowMs() - 5_000;
        reg.mu.unlock(reg.io);
    }
    const j_exp2 = try reg.workersJson();
    defer a.free(j_exp2);
    try expectContains(j_exp2, "\"last_error\":\"cut error before ttl\"");

    const hb_rev_keep = try reg.heartbeat("ext-2", .{});
    defer a.free(hb_rev_keep);
    const j_rev2 = try reg.workersJson();
    defer a.free(j_rev2);
    try std.testing.expect(std.mem.indexOf(u8, j_rev2, "\"last_error\"") == null);

    // Worker 3 expires from error and revives explicitly into error -> preserves last_error.
    const r3 = try reg.register(.{ .name = "ext-ttl-err", .ttl_ms = 1_000 });
    defer a.free(r3);
    const hb_err3 = try reg.heartbeat("ext-3", .{
        .state = "error",
        .last_error = "persistent crash",
        .has_last_error = true,
    });
    defer a.free(hb_err3);
    {
        reg.mu.lockUncancelable(reg.io);
        reg.workers.items[2].last_heartbeat_ms = reg.nowMs() - 5_000;
        reg.mu.unlock(reg.io);
    }
    const j_exp3 = try reg.workersJson();
    defer a.free(j_exp3);
    try expectContains(j_exp3, "\"last_error\":\"persistent crash\"");

    const hb_rev_err = try reg.heartbeat("ext-3", .{ .state = "error" });
    defer a.free(hb_rev_err);
    const j_rev3 = try reg.workersJson();
    defer a.free(j_rev3);
    try expectContains(j_rev3, "\"state\":\"error\"");
    try expectContains(j_rev3, "\"last_error\":\"persistent crash\"");
}

test "external_workers: read_only default, compact_threshold_pct validation, max_turns cap, and board mention delivery" {
    const a = std.testing.allocator;
    var reg = ExternalWorkerRegistry.init(a, std.testing.io);
    defer reg.deinit();

    // Omitted access_mode defaults to read_only.
    const r_ro = try reg.register(.{ .name = "ext-ro" });
    defer a.free(r_ro);
    try expectContains(r_ro, "\"access_mode\":\"read_only\"");

    // compact_threshold_pct must be 0 or 50..98.
    try expectError(error.InvalidCompactThreshold, reg.register(.{ .name = "ext-bad-pct", .compact_threshold_pct = 200 }));
    try expectError(error.InvalidCompactThreshold, reg.register(.{ .name = "ext-low-pct", .compact_threshold_pct = 49 }));
    try expectError(error.InvalidCompactThreshold, reg.heartbeat("ext-ro", .{ .compact_threshold_pct = 99 }));

    // Registration enforces MAX_TURNS_LIMIT (256), while updateTurnBudget allows MAX_TURNS_TOPUP_LIMIT (512).
    try expectError(error.InvalidMaxTurns, reg.register(.{ .name = "ext-big-mt", .max_turns = 257 }));
    const up = try reg.updateTurnBudget("ext-ro", null, 512, false);
    defer a.free(up);
    try expectContains(up, "\"max_turns\":512");

    // Board mention/broadcast delivery routes into queued heartbeat commands.
    const r_idle = try reg.register(.{ .name = "ext-idle", .state = "idle" });
    defer a.free(r_idle);
    const d_none = reg.deliverBoardNotificationWithMode("coordinator", 1, "@all silent", &.{}, true, false, false, .none);
    try std.testing.expectEqual(@as(usize, 0), d_none.steered + d_none.woken + d_none.queued);

    const d_mention = reg.deliverBoardNotificationWithMode("coordinator", 2, "@ext-ro hello", &.{"ext-ro"}, false, false, false, .auto);
    try std.testing.expectEqual(@as(usize, 1), d_mention.steered);
    const d_idle = reg.deliverBoardNotificationWithMode("coordinator", 3, "@only-idlers wake", &.{}, false, false, true, .auto);
    try std.testing.expectEqual(@as(usize, 1), d_idle.woken);
    const d_self = reg.deliverBoardNotificationWithMode("ext-ro", 4, "@all self", &.{}, true, false, false, .follow_up);
    try std.testing.expectEqual(@as(usize, 1), d_self.woken); // only ext-idle, sender ext-ro skipped

    // Paused external worker counts explicit mention as queued (matching native_worker), not woken.
    const r_paused = try reg.register(.{ .name = "ext-paused", .state = "paused" });
    defer a.free(r_paused);
    const d_paused = reg.deliverBoardNotificationWithMode("coordinator", 5, "@ext-paused hold", &.{"ext-paused"}, false, false, false, .auto);
    try std.testing.expectEqual(@as(usize, 1), d_paused.queued);
    try std.testing.expectEqual(@as(usize, 0), d_paused.woken);

    const hb_ro = try reg.heartbeat("ext-ro", .{});
    defer a.free(hb_ro);
    try expectContains(hb_ro, "[Board #2 from @coordinator]");
    try expectContains(hb_ro, "@ext-ro hello");
    try std.testing.expect(std.mem.indexOf(u8, hb_ro, "@only-idlers wake") == null);

    const hb_idle = try reg.heartbeat("ext-idle", .{});
    defer a.free(hb_idle);
    try expectContains(hb_idle, "@only-idlers wake");
    try expectContains(hb_idle, "@all self");
}
