//! Built-in minimal 6-tool native coding agent loop (`flavor = .sushi`, Pure Zig, MLX-free).
//!
//! Runs a single dedicated worker thread per active worker talking directly to Sushi's
//! OpenAI-compatible `/v1/chat/completions` (`"stream": true`, `"stream_options": {"include_usage": true}`,
//! `"prompt_cache_key": worker_id`) with strictly append-only message history for maximum KV prefix-cache reuse.
//!
//! Tools (compact OpenAI function schemas, filterable via `SpawnRequest.tools`):
//! - `read_file`: workspace-confined line-numbered reads (<=300 lines, <=24 KiB, allows non-secret dotfiles like `.github/`).
//! - `edit_file`: atomic workspace-confined file creation & unique/replace-all string edits (blocks symlinks & secrets).
//! - `bash`: `/bin/sh -c` in dedicated process group (`pgid = 0`), deadlock-free `poll()` stdout+stderr capture
//!   with 24 KiB head+tail UTF-8-safe bounding, and full process-group kill on timeout/abort/terminate.
//! - `grep`: confined read-only literal substring search (pure `std.Io.Dir` walk, zero subprocesses).
//! - `board_post` / `board_read`: direct in-process `BoardHooks` calls (zero HTTP hops, zero shell quoting bugs).
const std = @import("std");
const builtin = @import("builtin");
const posix = std.posix;
const json_text = @import("../text/json_text.zig");
const repl_tools = @import("../repl_tools.zig");
const mcp_http = @import("http_client.zig");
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
/// Runaway-thinking watchdog: single-turn thinking budget (chars).
pub const MAX_THINKING_CHARS_PER_TURN: usize = 24 * 1024;
/// Runaway-thinking watchdog: tail window (bytes) & consecutive repeat threshold.
pub const THINKING_LOOP_MIN_WINDOW: usize = 24;
pub const THINKING_LOOP_MAX_WINDOW: usize = 64;
pub const THINKING_LOOP_REPEATS: usize = 6;
/// Max automatic watchdog recoveries per burst before settling cleanly.
pub const MAX_WATCHDOG_RECOVERIES: u8 = 2;
/// One-shot recovery prompt injected after a thinking-loop cancellation.
pub const WATCHDOG_RECOVERY_MSG: []const u8 = "[watchdog] Thinking loop/limit reached; stop enumerating and emit your concrete tool call or concise summary now.";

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

/// Detects a repetitive tail loop in a rolling thinking buffer: a `THINKING_LOOP_MIN_WINDOW..THINKING_LOOP_MAX_WINDOW`
/// byte window that repeats `THINKING_LOOP_REPEATS` times consecutively at the tail.
/// Returns the window length that looped, or `null` for normal prose.
pub fn detectThinkingLoop(tail: []const u8) ?usize {
    var win: usize = THINKING_LOOP_MIN_WINDOW;
    while (win <= THINKING_LOOP_MAX_WINDOW) : (win += 1) {
        const need = win * THINKING_LOOP_REPEATS;
        if (tail.len < need) break;
        const start = tail.len - need;
        const pat = tail[start .. start + win];
        var all_same = true;
        var i: usize = 1;
        while (i < THINKING_LOOP_REPEATS) : (i += 1) {
            const seg = tail[start + i * win .. start + (i + 1) * win];
            if (!std.mem.eql(u8, seg, pat)) {
                all_same = false;
                break;
            }
        }
        if (all_same) return win;
    }
    return null;
}

/// Detects an incrementing-counter enumeration loop (`m=856, m=857, m=858, ...`) in the thinking tail:
/// `THINKING_LOOP_REPEATS` consecutive standalone `m=<int>` tokens whose values increase by exactly 1.
pub fn detectCountingLoop(tail: []const u8) bool {
    var vals: [THINKING_LOOP_REPEATS]u64 = @splat(0);
    var n: usize = 0;
    var pos: usize = tail.len;
    while (pos > 0 and n < vals.len) {
        const idx = std.mem.lastIndexOf(u8, tail[0..pos], "m=") orelse break;
        const boundary_ok = (idx == 0) or (!std.ascii.isAlphanumeric(tail[idx - 1]) and tail[idx - 1] != '_');
        if (boundary_ok) {
            const digits_start = idx + "m=".len;
            var end = digits_start;
            while (end < tail.len and std.ascii.isDigit(tail[end])) : (end += 1) {}
            if (end > digits_start) {
                const parsed = std.fmt.parseInt(u64, tail[digits_start..end], 10) catch break;
                vals[n] = parsed;
                n += 1;
            }
        }
        pos = idx;
    }
    if (n < THINKING_LOOP_REPEATS) return false;
    // `vals` is newest-first: each newer value must be exactly one greater than the older one.
    var i: usize = 0;
    while (i + 1 < THINKING_LOOP_REPEATS) : (i += 1) {
        if (vals[i + 1] == std.math.maxInt(u64) or vals[i] != vals[i + 1] + 1) return false;
    }
    return true;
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
pub const MAX_READ_LINES: usize = 300;
pub const MAX_READ_OUTPUT_BYTES: usize = 24 * 1024;
pub const MAX_FILE_LOAD_BYTES: usize = 16 * 1024 * 1024;
pub const BASH_DEFAULT_TIMEOUT_MS: u64 = 60_000;
pub const BASH_MIN_TIMEOUT_MS: u64 = 1_000;
pub const BASH_MAX_TIMEOUT_MS: u64 = 300_000;
pub const BASH_HEAD_BYTES: usize = 12 * 1024;
pub const BASH_TAIL_BYTES: usize = 12 * 1024;
pub const MAX_TOOL_CALLS_PER_TURN: usize = 64;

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

/// Truncates `s` to at most `max_bytes` without splitting a multi-byte UTF-8 codepoint.
pub fn truncateUtf8(s: []const u8, max_bytes: usize) []const u8 {
    if (s.len <= max_bytes) return s;
    var end = max_bytes;
    while (end > 0 and (s[end] & 0xC0) == 0x80) : (end -= 1) {}
    return s[0..end];
}

/// Advances past any leading UTF-8 continuation bytes so a tail slice starts on a valid codepoint boundary.
fn trimLeadingUtf8Continuation(s: []const u8) []const u8 {
    var start: usize = 0;
    while (start < s.len and (s[start] & 0xC0) == 0x80) : (start += 1) {}
    return s[start..];
}

/// Trims any incomplete trailing multi-byte UTF-8 sequence from `s` (for bounded head buffers).
fn trimTrailingIncompleteUtf8(s: []const u8) []const u8 {
    if (s.len == 0) return s;
    var i = s.len;
    var cont: usize = 0;
    while (i > 0 and cont < 3 and (s[i - 1] & 0xC0) == 0x80) : (cont += 1) {
        i -= 1;
    }
    if (i == 0) return s[0..0];
    const lead_idx = i - 1;
    const lead = s[lead_idx];
    const expected: usize = if (lead < 0x80)
        1
    else if ((lead & 0xE0) == 0xC0)
        2
    else if ((lead & 0xF0) == 0xE0)
        3
    else if ((lead & 0xF8) == 0xF0)
        4
    else
        return s[0..lead_idx];
    return if (s.len - lead_idx < expected) s[0..lead_idx] else s;
}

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

// ── Workspace Confinement (Coding-Aware: Allows `.github/`, Blocks Secrets & Escapes) ──

pub const Confined = union(enum) {
    ok: []u8,
    refused: []const u8,
};

const refuse_outside = "refused: path is outside workspace cwd";
const refuse_secret = "refused: path references a secret/credential file or directory";
const refuse_missing = "no such file or directory";
const refuse_symlink_write = "refused: cannot write through a symlink";
const refuse_not_a_file = "refused: path is a directory or invalid file name";

fn withinRoot(root: []const u8, path: []const u8) ?[]const u8 {
    if (std.mem.eql(u8, path, root)) return "";
    if (root.len == 1 and path.len > 0 and path[0] == '/') return path[1..];
    if (path.len > root.len and std.mem.startsWith(u8, path, root) and path[root.len] == '/') {
        return path[root.len + 1 ..];
    }
    return null;
}

fn codingComponentRefusal(rel: []const u8) ?[]const u8 {
    if (std.mem.indexOfScalar(u8, rel, 0) != null) return refuse_outside;
    var it = std.mem.tokenizeScalar(u8, rel, '/');
    while (it.next()) |c| {
        if (std.mem.eql(u8, c, ".")) continue;
        if (std.mem.eql(u8, c, "..")) return refuse_outside;
        if (repl_tools.isSecretName(c)) return refuse_secret;
    }
    return null;
}

/// Resolves an existing file/directory path confined strictly inside `root` (a realpath).
/// Blocks `..`, outside escapes, symlinks resolving outside `root`, and `repl_tools.isSecretName`
/// components while allowing non-secret repo dotfiles such as `.github/` and `.gitignore`.
pub fn confineCodingPath(allocator: std.mem.Allocator, io: std.Io, root: []const u8, user_path: []const u8) !Confined {
    const trimmed = std.mem.trim(u8, user_path, " \t\r\n");
    if (trimmed.len == 0 or std.mem.indexOfScalar(u8, trimmed, 0) != null) return .{ .refused = refuse_outside };
    const rel = if (std.fs.path.isAbsolute(trimmed))
        withinRoot(root, trimmed) orelse return .{ .refused = refuse_outside }
    else
        trimmed;
    if (codingComponentRefusal(rel)) |msg| return .{ .refused = msg };

    const joined = try std.fs.path.join(allocator, &.{ root, rel });
    defer allocator.free(joined);
    const real_z = std.Io.Dir.realPathFileAbsoluteAlloc(io, joined, allocator) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return .{ .refused = refuse_missing },
    };
    defer allocator.free(real_z);

    const real_rel = withinRoot(root, real_z) orelse return .{ .refused = refuse_outside };
    if (codingComponentRefusal(real_rel)) |msg| return .{ .refused = msg };
    return .{ .ok = try allocator.dupe(u8, real_z) };
}

/// Resolves a write target confined strictly inside `root` (a realpath).
/// Rejects outside paths, `..`, secret names, directories, and BOTH existing and dangling symlinks.
/// Permits brand-new files (including inside new non-secret subdirectories under `root`).
pub fn confineCodingWriteTarget(allocator: std.mem.Allocator, io: std.Io, root: []const u8, user_path: []const u8) !Confined {
    const trimmed = std.mem.trim(u8, user_path, " \t\r\n");
    if (trimmed.len == 0 or trimmed[trimmed.len - 1] == '/' or std.mem.indexOfScalar(u8, trimmed, 0) != null) {
        return .{ .refused = refuse_not_a_file };
    }
    const rel = if (std.fs.path.isAbsolute(trimmed))
        withinRoot(root, trimmed) orelse return .{ .refused = refuse_outside }
    else
        trimmed;
    if (rel.len == 0 or rel[rel.len - 1] == '/') return .{ .refused = refuse_not_a_file };
    if (codingComponentRefusal(rel)) |msg| return .{ .refused = msg };

    var comps: std.ArrayList([]const u8) = .empty;
    defer comps.deinit(allocator);
    var it = std.mem.tokenizeScalar(u8, rel, '/');
    while (it.next()) |c| {
        if (std.mem.eql(u8, c, ".")) continue;
        try comps.append(allocator, c);
    }
    if (comps.items.len == 0) return .{ .refused = refuse_not_a_file };

    // Nullable ownership: `cur` is the current path prefix, `next` the candidate extension.
    // Every manual `free` clears the slot first so `errdefer` can never double-free on OOM.
    var cur: ?[]u8 = try allocator.dupe(u8, root);
    defer if (cur) |p| allocator.free(p);

    for (comps.items, 0..) |comp, idx| {
        const is_last = (idx + 1 == comps.items.len);
        const dir = std.Io.Dir.openDirAbsolute(io, cur.?, .{}) catch {
            return .{ .refused = refuse_outside };
        };
        defer dir.close(io);

        var next: ?[]u8 = try std.fs.path.join(allocator, &.{ cur.?, comp });
        defer if (next) |p| allocator.free(p);

        if (dir.statFile(io, comp, .{ .follow_symlinks = false })) |st| {
            if (st.kind == .sym_link) {
                if (is_last) return .{ .refused = refuse_symlink_write };
                // Intermediate symlink: must resolve to an existing non-secret directory inside `root`.
                const resolved = std.Io.Dir.realPathFileAbsoluteAlloc(io, next.?, allocator) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    else => return .{ .refused = refuse_symlink_write },
                };
                defer allocator.free(resolved);
                const res_rel = withinRoot(root, resolved) orelse return .{ .refused = refuse_outside };
                if (codingComponentRefusal(res_rel)) |msg| return .{ .refused = msg };
                var sub_d = std.Io.Dir.openDirAbsolute(io, resolved, .{}) catch {
                    return .{ .refused = refuse_not_a_file };
                };
                sub_d.close(io);
                const dup = try allocator.dupe(u8, resolved);
                allocator.free(cur.?);
                cur = dup;
            } else if (st.kind == .directory) {
                if (is_last) return .{ .refused = refuse_not_a_file };
                allocator.free(cur.?);
                cur = next;
                next = null;
            } else {
                if (!is_last) return .{ .refused = refuse_not_a_file };
                allocator.free(cur.?);
                cur = null;
                const out = next.?;
                next = null;
                return .{ .ok = out };
            }
        } else |err| switch (err) {
            error.FileNotFound => {
                // Remaining components do not exist yet and have already passed `codingComponentRefusal`.
                allocator.free(cur.?);
                cur = next;
                next = null;
                for (comps.items[idx + 1 ..]) |rem_comp| {
                    const extended = try std.fs.path.join(allocator, &.{ cur.?, rem_comp });
                    allocator.free(cur.?);
                    cur = extended;
                }
                const out = cur.?;
                cur = null;
                return .{ .ok = out };
            },
            else => return .{ .refused = refuse_outside },
        }
    }
    const out = cur.?;
    cur = null;
    return .{ .ok = out };
}

// ── Tool Allowlist & Compact OpenAI Schemas ─────────────────────────────

pub const ToolAllowlist = struct {
    read_file: bool = true,
    edit_file: bool = true,
    bash: bool = true,
    grep: bool = true,
    board_post: bool = true,
    board_read: bool = true,

    pub fn parse(tools_opt: ?[]const u8, has_board: bool) ToolAllowlist {
        const raw = if (tools_opt) |s| std.mem.trim(u8, s, " \t\r\n") else "";
        if (raw.len == 0) {
            return .{
                .read_file = true,
                .edit_file = true,
                .bash = true,
                .grep = true,
                .board_post = has_board,
                .board_read = has_board,
            };
        }
        var out: ToolAllowlist = .{
            .read_file = false,
            .edit_file = false,
            .bash = false,
            .grep = false,
            .board_post = false,
            .board_read = false,
        };
        var it = std.mem.splitScalar(u8, raw, ',');
        while (it.next()) |tok| {
            const name = std.mem.trim(u8, tok, " \t\r\n");
            if (std.mem.eql(u8, name, "read_file") or std.mem.eql(u8, name, "read")) {
                out.read_file = true;
            } else if (std.mem.eql(u8, name, "edit_file") or std.mem.eql(u8, name, "edit")) {
                out.edit_file = true;
            } else if (std.mem.eql(u8, name, "bash")) {
                out.bash = true;
            } else if (std.mem.eql(u8, name, "grep") or std.mem.eql(u8, name, "search")) {
                out.grep = true;
            } else if (std.mem.eql(u8, name, "board_post")) {
                out.board_post = has_board;
            } else if (std.mem.eql(u8, name, "board_read")) {
                out.board_read = has_board;
            }
        }
        return out;
    }

    pub fn isAllowed(self: ToolAllowlist, name: []const u8) bool {
        if (std.mem.eql(u8, name, "read_file")) return self.read_file;
        if (std.mem.eql(u8, name, "edit_file")) return self.edit_file;
        if (std.mem.eql(u8, name, "bash")) return self.bash;
        if (std.mem.eql(u8, name, "grep")) return self.grep;
        if (std.mem.eql(u8, name, "board_post")) return self.board_post;
        if (std.mem.eql(u8, name, "board_read")) return self.board_read;
        return false;
    }

    pub fn anyEnabled(self: ToolAllowlist) bool {
        return self.read_file or self.edit_file or self.bash or self.grep or self.board_post or self.board_read;
    }
};

const schema_read_file =
    \\{"type":"function","function":{"name":"read_file","description":"Read a workspace file with 1-based line numbers (<=300 lines, <=24KB per call).","parameters":{"type":"object","required":["path"],"properties":{"path":{"type":"string","description":"Path relative to cwd."},"start_line":{"type":"integer","minimum":1,"description":"First 1-based line to show."},"end_line":{"type":"integer","minimum":1,"description":"Last 1-based line to show."}}}}}
;
const schema_edit_file =
    \\{"type":"function","function":{"name":"edit_file","description":"Edit an existing file by exact string replacement, or create a new file when old_string is empty.","parameters":{"type":"object","required":["path","old_string","new_string"],"properties":{"path":{"type":"string","description":"Path relative to cwd."},"old_string":{"type":"string","description":"Exact text to replace (empty to create a new file)."},"new_string":{"type":"string","description":"Replacement text (or full content for a new file)."},"replace_all":{"type":"boolean","description":"Replace every occurrence when true (default false requires unique match)."}}}}}
;
const schema_bash =
    \\{"type":"function","function":{"name":"bash","description":"Run a shell command via /bin/sh -c in cwd and return exit code and bounded output.","parameters":{"type":"object","required":["command"],"properties":{"command":{"type":"string","description":"Shell command to execute."},"timeout_ms":{"type":"integer","minimum":1000,"maximum":300000,"description":"Timeout in ms (default 60000)."}}}}}
;
const schema_grep =
    \\{"type":"function","function":{"name":"grep","description":"Read-only literal substring search confined to the workspace (no subprocess, no bash). Returns `<rel_path>:<line_no>: <trimmed_line>` for each match.","parameters":{"type":"object","required":["pattern"],"properties":{"pattern":{"type":"string","description":"Literal substring to search for (non-empty, <= 256 bytes)."},"path":{"type":"string","description":"Workspace-relative file or directory to search (default '.')."},"case_insensitive":{"type":"boolean","description":"Case-insensitive match (default false)."},"extension":{"type":"string","description":"Only search files with this extension, e.g. '.zig' or 'zig'."},"max_matches":{"type":"integer","minimum":1,"maximum":200,"description":"Maximum matches to return (default 50)."}}}}}
;
const schema_board_post =
    \\{"type":"function","function":{"name":"board_post","description":"Post a message to the shared swarm board (use @name, @all, @only-actives (running workers only), or @only-idlers (idle workers only) to notify peers; set notify=false for silent summaries).","parameters":{"type":"object","required":["text"],"properties":{"text":{"type":"string","description":"Message text."},"delivery":{"type":"string","enum":["auto","steer","follow_up","none"],"description":"Notification mode for @mentions."},"notify":{"type":"boolean","description":"Set false to post silently without waking/steering peers."}}}}}
;
const schema_board_read =
    \\{"type":"function","function":{"name":"board_read","description":"Read recent messages from the shared swarm board with seq > since.","parameters":{"type":"object","properties":{"since":{"type":"integer","minimum":0,"description":"Return messages with seq > since (default 0)."},"limit":{"type":"integer","minimum":1,"maximum":100,"description":"Maximum messages to return (default 20)."}}}}}
;

fn appendToolsJson(allocator: std.mem.Allocator, out: *std.ArrayList(u8), allow: ToolAllowlist) !void {
    if (!allow.anyEnabled()) return;
    try out.appendSlice(allocator, ",\"tools\":[");
    var first = true;
    const entries = [_]struct { enabled: bool, schema: []const u8 }{
        .{ .enabled = allow.read_file, .schema = schema_read_file },
        .{ .enabled = allow.edit_file, .schema = schema_edit_file },
        .{ .enabled = allow.bash, .schema = schema_bash },
        .{ .enabled = allow.grep, .schema = schema_grep },
        .{ .enabled = allow.board_post, .schema = schema_board_post },
        .{ .enabled = allow.board_read, .schema = schema_board_read },
    };
    for (entries) |e| {
        if (!e.enabled) continue;
        if (!first) try out.append(allocator, ',');
        try out.appendSlice(allocator, e.schema);
        first = false;
    }
    try out.append(allocator, ']');
}

/// Builds the compact (~200-token) default system prompt, or applies caller overrides.
pub fn buildSystemPrompt(
    allocator: std.mem.Allocator,
    worker_name: []const u8,
    cwd: []const u8,
    allow: ToolAllowlist,
    system_prompt_override: ?[]const u8,
    append_system_prompt: ?[]const u8,
) ![]u8 {
    const has_override = system_prompt_override != null and system_prompt_override.?.len > 0;
    const has_append = append_system_prompt != null and append_system_prompt.?.len > 0;
    if (has_override) {
        if (has_append) {
            return std.fmt.allocPrint(allocator, "{s}\n\n{s}", .{ system_prompt_override.?, append_system_prompt.? });
        }
        return allocator.dupe(u8, system_prompt_override.?);
    }

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    try out.print(
        allocator,
        "You are @{s}, a focused coding agent operating in workspace `{s}`.\n" ++
            "Be concise, inspect code before editing, keep changes minimal, and verify your work.\n",
        .{ worker_name, cwd },
    );
    if (allow.read_file and allow.bash) {
        try out.appendSlice(
            allocator,
            "Reading files: prefer the `read_file` tool over bash readers (`cat`, `sed`, `head`, `tail`, `less`, `awk`) —\n" ++
                "it returns line-numbered, size-bounded output that will not truncate in the stream.\n",
        );
    }
    if (allow.grep) {
        try out.appendSlice(
            allocator,
            "Searching code: prefer the `grep` tool over bash `grep`/`rg` — it is read-only, workspace-confined, and spawns no subprocess.\n",
        );
    }
    if (allow.bash) {
        try out.print(
            allocator,
            "Bash already runs in the workspace (`{s}`): never prefix commands with `cd {s} &&`; use paths relative to cwd.\n",
            .{ cwd, cwd },
        );
    }
    if (allow.board_post) {
        try out.appendSlice(
            allocator,
            "Stay focused: pursue one concrete lead at a time, move to edits/answers early instead of long solo reading loops,\n" ++
                "and post concrete progress on the board promptly — avoid 20+ minute rabbit holes; escalate blockers to @coordinator.\n",
        );
    }
    try out.appendSlice(allocator, "Available tools:\n");
    if (allow.read_file) try out.appendSlice(allocator, "- `read_file`: read workspace files with line numbers <=300 lines, <=24 KiB; pass a path relative to cwd.\n");
    if (allow.edit_file) try out.appendSlice(allocator, "- `edit_file`: exact string replacement in existing files, or create new files with empty old_string.\n");
    if (allow.bash) try out.appendSlice(allocator, "- `bash`: run shell commands in cwd (searches, git, tests, builds).\n");
    if (allow.grep) try out.appendSlice(allocator, "- `grep`: read-only literal substring search over workspace files (`pattern` required; optional `path`, `case_insensitive`, `extension`, `max_matches`).\n");
    if (allow.board_post) try out.appendSlice(allocator, "- `board_post`: post updates to the shared board (`delivery`: auto/steer/follow_up/none; `notify: false` records silently; `@only-actives`/`@only-idlers` reach running/idle peers only).\n");
    if (allow.board_read) try out.appendSlice(allocator, "- `board_read`: read messages from the shared board since a sequence number.\n");
    if (allow.board_post or allow.board_read) {
        try out.appendSlice(
            allocator,
            "Team coordination (peer-first):\n" ++
                "- Call `board_read` at startup and post a crisp 1-line plan/claim within your first 3-5 turns so peers see your scope and interfaces.\n" ++
                "- Coordinate peer-to-peer directly: whenever your work touches a shared struct, API schema, or cross-module seam, `@mention` the owning `@peer` via `board_post` early to align contracts — do not wait for `@coordinator` to relay.\n" ++
                "- When notified of unread board traffic (`[board] N unread...`), call `board_read` on your next turn and answer any `@peer` question touching your area.\n" ++
                "- Share verified leads or cross-cutting risks as soon as you find them, escalate sequencing/conflict decisions to `@coordinator`, and set `notify: false` on final summaries that cite peers so you do not re-wake finished peers.\n",
        );
    }

    if (has_append) {
        try out.print(allocator, "\n{s}", .{append_system_prompt.?});
    }
    return out.toOwnedSlice(allocator);
}

// ── Append-Only Chat History ────────────────────────────────────────────

const ToolCall = struct {
    id: []u8,
    name: []u8,
    arguments: []u8,

    fn deinit(self: ToolCall, allocator: std.mem.Allocator) void {
        allocator.free(self.id);
        allocator.free(self.name);
        allocator.free(self.arguments);
    }
};

/// Unwinds `history` back to `target_len`, freeing every popped message (e.g., an assistant
/// `tool_calls` turn and any partial `.tool` results after a mid-batch OOM).
fn rollbackHistoryTo(allocator: std.mem.Allocator, history: *std.ArrayList(HistoryMsg), target_len: usize) void {
    while (history.items.len > target_len) {
        history.pop().?.deinit(allocator);
    }
}

const HistoryMsg = union(enum) {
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

    fn deinit(self: HistoryMsg, allocator: std.mem.Allocator) void {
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
fn appendSamplingJson(allocator: std.mem.Allocator, out: *std.ArrayList(u8), sampling: SamplingParams) !void {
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

fn buildChatRequestJson(
    allocator: std.mem.Allocator,
    model: []const u8,
    worker_id: []const u8,
    thinking: ?[]const u8,
    allow: ToolAllowlist,
    history: []const HistoryMsg,
    sampling: SamplingParams,
) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);

    try out.print(
        allocator,
        "{{\"model\":{f},\"stream\":true,\"stream_options\":{{\"include_usage\":true}},\"prompt_cache_key\":{f}",
        .{ json_text.Str{ .s = model }, json_text.Str{ .s = worker_id } },
    );
    if (thinking) |th| if (th.len > 0) {
        try out.print(allocator, ",\"reasoning_effort\":{f}", .{json_text.Str{ .s = th }});
    };
    try appendSamplingJson(allocator, &out, sampling);
    try appendToolsJson(allocator, &out, allow);
    try out.appendSlice(allocator, ",\"messages\":[");
    for (history, 0..) |msg, idx| {
        if (idx > 0) try out.append(allocator, ',');
        switch (msg) {
            .system => |s| try out.print(allocator, "{{\"role\":\"system\",\"content\":{f}}}", .{json_text.Str{ .s = s }}),
            .user => |s| try out.print(allocator, "{{\"role\":\"user\",\"content\":{f}}}", .{json_text.Str{ .s = s }}),
            .assistant => |asst| {
                if (asst.tool_calls.len == 0) {
                    try out.print(allocator, "{{\"role\":\"assistant\",\"content\":{f}}}", .{
                        json_text.Str{ .s = asst.content orelse "" },
                    });
                } else {
                    try out.appendSlice(allocator, "{\"role\":\"assistant\",\"content\":");
                    if (asst.content) |c| {
                        try out.print(allocator, "{f}", .{json_text.Str{ .s = c }});
                    } else {
                        try out.appendSlice(allocator, "null");
                    }
                    try out.appendSlice(allocator, ",\"tool_calls\":[");
                    for (asst.tool_calls, 0..) |tc, ti| {
                        if (ti > 0) try out.append(allocator, ',');
                        try out.print(
                            allocator,
                            "{{\"id\":{f},\"type\":\"function\",\"function\":{{\"name\":{f},\"arguments\":{f}}}}}",
                            .{
                                json_text.Str{ .s = tc.id },
                                json_text.Str{ .s = tc.name },
                                json_text.Str{ .s = tc.arguments },
                            },
                        );
                    }
                    try out.appendSlice(allocator, "]}");
                }
            },
            .tool => |t| {
                try out.print(allocator, "{{\"role\":\"tool\",\"tool_call_id\":{f},\"content\":{f}}}", .{
                    json_text.Str{ .s = t.tool_call_id },
                    json_text.Str{ .s = t.content },
                });
            },
        }
    }
    try out.appendSlice(allocator, "]}");
    return out.toOwnedSlice(allocator);
}

// ── Tool Implementations ────────────────────────────────────────────────

fn getOptString(obj: std.json.ObjectMap, key: []const u8) ?[]const u8 {
    const v = obj.get(key) orelse return null;
    return if (v == .string) v.string else null;
}

const ToolExecResult = struct {
    output: []u8,
    is_error: bool,
};

/// `openat(2)` flags for `openRegularFile*`: `O_NONBLOCK` makes a writer-less FIFO open return
/// immediately instead of parking the thread; `O_NOFOLLOW` keeps the final component from being
/// swapped for a symlink; `O_NOCTTY` stops a device open from acquiring a controlling terminal;
/// `O_CLOEXEC` keeps the fd out of `bash` children.
const regular_open_flags: posix.O = .{
    .ACCMODE = .RDONLY,
    .NONBLOCK = true,
    .NOFOLLOW = true,
    .NOCTTY = true,
    .CLOEXEC = true,
};

/// Shared tail of `openRegularFile*`: `fstat` the freshly opened fd, refuse (and close) anything that
/// is not `S_ISREG`, then clear `O_NONBLOCK` so subsequent reads use normal blocking semantics.
fn finishRegularFile(io: std.Io, fd: posix.fd_t) !std.Io.File {
    errdefer _ = std.c.close(fd);
    const f: std.Io.File = .{ .handle = fd, .flags = .{ .nonblocking = true } };
    const st = try f.stat(io);
    if (st.kind != .file) return error.NotRegularFile;
    const cur_fl = std.c.fcntl(fd, std.c.F.GETFL, @as(c_int, 0));
    if (cur_fl >= 0) {
        const nonblock: c_int = @bitCast(posix.O{ .NONBLOCK = true });
        _ = std.c.fcntl(fd, std.c.F.SETFL, cur_fl & ~nonblock);
    }
    return .{ .handle = fd, .flags = .{ .nonblocking = false } };
}

pub fn openRegularFile(io: std.Io, abs_path: []const u8) !std.Io.File {
    const fd = try std.posix.openat(std.posix.AT.FDCWD, abs_path, regular_open_flags, 0);
    return finishRegularFile(io, fd);
}

/// Like `openRegularFile`, but relative to an already-open directory handle (used by directory walks).
pub fn openRegularFileAt(io: std.Io, dir: std.Io.Dir, sub_path: []const u8) !std.Io.File {
    const fd = try std.posix.openat(dir.handle, sub_path, regular_open_flags, 0);
    return finishRegularFile(io, fd);
}

fn execReadFile(allocator: std.mem.Allocator, io: std.Io, cwd: []const u8, args: std.json.ObjectMap) !ToolExecResult {
    const path = getOptString(args, "path") orelse {
        return .{ .output = try allocator.dupe(u8, "error: 'path' must be a string"), .is_error = true };
    };
    var start_line: usize = 1;
    if (args.get("start_line")) |sv| {
        switch (sv) {
            .null => {},
            .integer => |iv| {
                if (iv < 1) return .{ .output = try allocator.dupe(u8, "error: 'start_line' must be >= 1"), .is_error = true };
                start_line = std.math.cast(usize, iv) orelse return .{ .output = try allocator.dupe(u8, "error: 'start_line' out of range"), .is_error = true };
            },
            else => return .{ .output = try allocator.dupe(u8, "error: 'start_line' must be an integer"), .is_error = true },
        }
    }
    var end_line_opt: ?usize = null;
    if (args.get("end_line")) |ev| {
        switch (ev) {
            .null => {},
            .integer => |iv| {
                if (iv < 1) return .{ .output = try allocator.dupe(u8, "error: 'end_line' must be >= 1"), .is_error = true };
                end_line_opt = std.math.cast(usize, iv) orelse return .{ .output = try allocator.dupe(u8, "error: 'end_line' out of range"), .is_error = true };
            },
            else => return .{ .output = try allocator.dupe(u8, "error: 'end_line' must be an integer"), .is_error = true },
        }
    }
    if (end_line_opt) |el| if (el < start_line) {
        return .{ .output = try allocator.dupe(u8, "error: 'end_line' must be >= 'start_line'"), .is_error = true };
    };

    const abs_path = switch (try confineCodingPath(allocator, io, cwd, path)) {
        .ok => |p| p,
        .refused => |msg| return .{ .output = try std.fmt.allocPrint(allocator, "error: {s}", .{msg}), .is_error = true },
    };
    defer allocator.free(abs_path);

    // Reject directories, FIFOs, and other non-regular files without ever blocking on open(2).
    var f = openRegularFile(io, abs_path) catch |err| switch (err) {
        error.NotRegularFile => return .{ .output = try allocator.dupe(u8, "error: path is not a regular file"), .is_error = true },
        else => return .{ .output = try std.fmt.allocPrint(allocator, "error: cannot open file: {s}", .{@errorName(err)}), .is_error = true },
    };
    defer f.close(io);

    var rbuf: [8192]u8 = undefined;
    var r = f.reader(io, &rbuf);
    const data = r.interface.allocRemaining(allocator, .limited(MAX_FILE_LOAD_BYTES)) catch |err| {
        return .{ .output = try std.fmt.allocPrint(allocator, "error: cannot read file: {s}", .{@errorName(err)}), .is_error = true };
    };
    defer allocator.free(data);

    if (data.len == 0) {
        return .{ .output = try allocator.dupe(u8, "[empty file: 0 lines]"), .is_error = false };
    }

    // Collect line slices (strip trailing `\r`; ignore a final empty slice after trailing `\n`).
    var lines: std.ArrayList([]const u8) = .empty;
    defer lines.deinit(allocator);
    var pos: usize = 0;
    while (pos < data.len) {
        if (std.mem.indexOfScalarPos(u8, data, pos, '\n')) |nl| {
            const raw_line = data[pos..nl];
            const clean = if (raw_line.len > 0 and raw_line[raw_line.len - 1] == '\r') raw_line[0 .. raw_line.len - 1] else raw_line;
            try lines.append(allocator, clean);
            pos = nl + 1;
        } else {
            const raw_line = data[pos..];
            const clean = if (raw_line.len > 0 and raw_line[raw_line.len - 1] == '\r') raw_line[0 .. raw_line.len - 1] else raw_line;
            try lines.append(allocator, clean);
            break;
        }
    }

    const total_lines = lines.items.len;
    if (start_line > total_lines) {
        return .{
            .output = try std.fmt.allocPrint(allocator, "[start_line {d} exceeds file length ({d} lines)]", .{ start_line, total_lines }),
            .is_error = false,
        };
    }

    const cap_end = @min(total_lines, start_line + MAX_READ_LINES - 1);
    const target_end = if (end_line_opt) |el| @min(cap_end, el) else cap_end;

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);

    var shown_end: usize = start_line - 1;
    var byte_truncated = false;
    var line_no: usize = start_line;
    while (line_no <= target_end) : (line_no += 1) {
        const line_text = lines.items[line_no - 1];
        var prefix_buf: [32]u8 = undefined;
        const prefix = std.fmt.bufPrint(&prefix_buf, "{d}: ", .{line_no}) catch unreachable;
        const needed = prefix.len + line_text.len + 1;
        if (out.items.len + needed > MAX_READ_OUTPUT_BYTES) {
            if (out.items.len == 0) {
                // Single oversized line: emit UTF-8 safe prefix so the call still makes progress.
                const avail = MAX_READ_OUTPUT_BYTES -| (prefix.len + 1);
                try out.appendSlice(allocator, prefix);
                try out.appendSlice(allocator, truncateUtf8(line_text, avail));
                try out.append(allocator, '\n');
                shown_end = line_no;
            }
            byte_truncated = true;
            break;
        }
        try out.appendSlice(allocator, prefix);
        try out.appendSlice(allocator, line_text);
        try out.append(allocator, '\n');
        shown_end = line_no;
    }

    if (start_line > 1 or shown_end < total_lines or byte_truncated) {
        try out.print(
            allocator,
            "[showing lines {d}-{d} of {d}; pass start_line/end_line for more]",
            .{ start_line, shown_end, total_lines },
        );
    }
    return .{ .output = try out.toOwnedSlice(allocator), .is_error = false };
}

// ── Confined Read-Only `grep` ───────────────────────────────────────────

pub const GREP_MAX_PATTERN_BYTES: usize = 256;
pub const GREP_DEFAULT_MATCHES: usize = 50;
pub const GREP_MAX_MATCHES: usize = 200;
pub const GREP_MAX_FILE_BYTES: usize = 1024 * 1024;
pub const GREP_MAX_FILES: usize = 4000;
pub const GREP_MAX_DEPTH: usize = 16;
pub const GREP_MAX_OUTPUT_BYTES: usize = 24 * 1024;
pub const GREP_MAX_LINE_BYTES: usize = 240;

/// Directories never descended into by `grep` (build caches, VCS, vendored trees).
fn grepSkipDir(name: []const u8) bool {
    for ([_][]const u8{ ".git", ".zig-cache", "zig-out", "node_modules", ".mlx-build" }) |d| {
        if (std.mem.eql(u8, name, d)) return true;
    }
    return false;
}

/// Binary sniff: a NUL byte in the first 1024 bytes.
fn grepLooksBinary(data: []const u8) bool {
    return std.mem.indexOfScalar(u8, data[0..@min(data.len, 1024)], 0) != null;
}

/// `extension` filter: accepts `".zig"` or `"zig"`; empty means no filter.
fn grepExtMatches(ext: []const u8, path: []const u8) bool {
    const want = if (ext.len > 0 and ext[0] == '.') ext[1..] else ext;
    if (want.len == 0) return true;
    const have = std.fs.path.extension(path);
    const have_bare = if (have.len > 0 and have[0] == '.') have[1..] else have;
    return std.ascii.eqlIgnoreCase(have_bare, want);
}

fn grepLineMatches(line: []const u8, pattern: []const u8, case_insensitive: bool) bool {
    if (case_insensitive) return std.ascii.findIgnoreCase(line, pattern) != null;
    return std.mem.indexOf(u8, line, pattern) != null;
}

/// Scans `data` for `pattern`, appending `<rel_path>:<line_no>: <trimmed_line>` lines to `out`.
/// Returns true when the caller must stop (match cap or output cap reached).
fn grepScanBytes(
    allocator: std.mem.Allocator,
    out: *std.ArrayList(u8),
    rel_path: []const u8,
    data: []const u8,
    pattern: []const u8,
    case_insensitive: bool,
    max_matches: usize,
    matches: *usize,
) !bool {
    var pos: usize = 0;
    var line_no: usize = 0;
    while (pos < data.len) {
        const nl = std.mem.indexOfScalarPos(u8, data, pos, '\n');
        const end = nl orelse data.len;
        const raw = data[pos..end];
        const line = if (raw.len > 0 and raw[raw.len - 1] == '\r') raw[0 .. raw.len - 1] else raw;
        line_no += 1;
        pos = if (nl) |n| n + 1 else data.len;
        if (!grepLineMatches(line, pattern, case_insensitive)) continue;

        const trimmed = std.mem.trim(u8, line, " \t");
        const shown = truncateUtf8(trimmed, GREP_MAX_LINE_BYTES);
        // `<rel_path>:<line_no>: <shown>\n`
        const needed = rel_path.len + 24 + shown.len + 1;
        if (out.items.len + needed > GREP_MAX_OUTPUT_BYTES) return true;
        try out.print(allocator, "{s}:{d}: {s}\n", .{ rel_path, line_no, shown });
        matches.* += 1;
        if (matches.* >= max_matches) return true;
    }
    return false;
}

fn execGrep(allocator: std.mem.Allocator, io: std.Io, cwd: []const u8, args: std.json.ObjectMap) !ToolExecResult {
    const pattern = getOptString(args, "pattern") orelse {
        return .{ .output = try allocator.dupe(u8, "error: 'pattern' must be a string"), .is_error = true };
    };
    if (pattern.len == 0) {
        return .{ .output = try allocator.dupe(u8, "error: 'pattern' must be non-empty"), .is_error = true };
    }
    if (pattern.len > GREP_MAX_PATTERN_BYTES) {
        return .{
            .output = try std.fmt.allocPrint(allocator, "error: 'pattern' must be <= {d} bytes", .{GREP_MAX_PATTERN_BYTES}),
            .is_error = true,
        };
    }

    const path = if (args.get("path")) |pv| switch (pv) {
        .null => ".",
        .string => |s| s,
        else => return .{ .output = try allocator.dupe(u8, "error: 'path' must be a string"), .is_error = true },
    } else ".";
    var case_insensitive = false;
    if (args.get("case_insensitive")) |cv| {
        switch (cv) {
            .null => {},
            .bool => |b| case_insensitive = b,
            else => return .{ .output = try allocator.dupe(u8, "error: 'case_insensitive' must be a boolean"), .is_error = true },
        }
    }
    const extension = if (args.get("extension")) |ev| switch (ev) {
        .null => "",
        .string => |s| s,
        else => return .{ .output = try allocator.dupe(u8, "error: 'extension' must be a string"), .is_error = true },
    } else "";
    var max_matches: usize = GREP_DEFAULT_MATCHES;
    if (args.get("max_matches")) |mv| {
        switch (mv) {
            .null => {},
            .integer => |iv| {
                const clamped = std.math.clamp(iv, 1, @as(i64, GREP_MAX_MATCHES));
                max_matches = std.math.cast(usize, clamped) orelse GREP_DEFAULT_MATCHES;
            },
            else => return .{ .output = try allocator.dupe(u8, "error: 'max_matches' must be an integer"), .is_error = true },
        }
    }

    const real = switch (try confineCodingPath(allocator, io, cwd, path)) {
        .ok => |p| p,
        .refused => |msg| return .{ .output = try std.fmt.allocPrint(allocator, "error: {s}", .{msg}), .is_error = true },
    };
    defer allocator.free(real);

    const rel_prefix = withinRoot(cwd, real) orelse "";

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    var matches: usize = 0;
    var truncated = false;
    var files_scanned: usize = 0;

    // Single-file search: `path` names a regular file. Non-regular targets (FIFOs, devices) are refused
    // without blocking, and directories fall through to the walk below.
    const as_file: ?std.Io.File = openRegularFile(io, real) catch |err| switch (err) {
        error.NotRegularFile => null,
        else => return .{
            .output = try std.fmt.allocPrint(allocator, "error: cannot open {s}: {s}", .{ path, @errorName(err) }),
            .is_error = true,
        },
    };
    if (as_file) |f| {
        defer f.close(io);
        if (grepExtMatches(extension, real)) {
            var rbuf: [8192]u8 = undefined;
            var fr = f.reader(io, &rbuf);
            const data = fr.interface.allocRemaining(allocator, .limited(GREP_MAX_FILE_BYTES)) catch |err| switch (err) {
                error.StreamTooLong => {
                    out.deinit(allocator);
                    const shown_path = if (rel_prefix.len > 0) rel_prefix else path;
                    return .{
                        .output = try std.fmt.allocPrint(allocator, "skipped {s}: file exceeds {d} byte grep limit", .{ shown_path, GREP_MAX_FILE_BYTES }),
                        .is_error = false,
                    };
                },
                else => return .{
                    .output = try std.fmt.allocPrint(allocator, "error: cannot read {s}: {s}", .{ path, @errorName(err) }),
                    .is_error = true,
                },
            };
            defer allocator.free(data);
            if (!grepLooksBinary(data)) {
                const shown_path = if (rel_prefix.len > 0) rel_prefix else path;
                truncated = try grepScanBytes(allocator, &out, shown_path, data, pattern, case_insensitive, max_matches, &matches);
            }
        }
    } else {
        var dir = std.Io.Dir.openDirAbsolute(io, real, .{ .iterate = true }) catch |err| switch (err) {
            error.NotDir => return .{ .output = try allocator.dupe(u8, "error: path is not a regular file"), .is_error = true },
            else => return .{
                .output = try std.fmt.allocPrint(allocator, "error: cannot open folder {s}: {s}", .{ path, @errorName(err) }),
                .is_error = true,
            },
        };
        defer dir.close(io);

        var walker = try dir.walkSelectively(allocator);
        defer {
            while (walker.stack.items.len > 1) walker.leave(io);
            walker.deinit();
        }
        walk: while (true) {
            const entry_opt = walker.next(io) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => continue :walk,
            };
            const entry = entry_opt orelse break :walk;
            switch (entry.kind) {
                .directory => {
                    if (grepSkipDir(entry.basename) or repl_tools.isSecretName(entry.basename)) continue;
                    if (entry.depth() >= GREP_MAX_DEPTH) continue;
                    walker.enter(io, entry) catch |err| switch (err) {
                        error.OutOfMemory => return error.OutOfMemory,
                        else => {},
                    };
                    continue;
                },
                .file => {},
                // Symlinks (and anything exotic) are skipped outright: no escape, no loop.
                else => continue,
            }
            if (repl_tools.isSecretName(entry.basename)) continue;
            if (!grepExtMatches(extension, entry.basename)) continue;
            files_scanned += 1;
            if (files_scanned > GREP_MAX_FILES) {
                truncated = true;
                break :walk;
            }
            // Never `readFileAlloc` a walk entry directly: a FIFO/device reported as a file (or DT_UNKNOWN)
            // would block. `openRegularFileAt` fstats and refuses anything that is not `S_ISREG`.
            var wf = openRegularFileAt(io, entry.dir, entry.basename) catch continue;
            defer wf.close(io);
            var rbuf: [8192]u8 = undefined;
            var fr = wf.reader(io, &rbuf);
            const data = fr.interface.allocRemaining(allocator, .limited(GREP_MAX_FILE_BYTES)) catch continue;
            if (grepLooksBinary(data)) {
                allocator.free(data);
                continue;
            }

            var rel_buf: std.ArrayList(u8) = .empty;
            if (rel_prefix.len > 0) {
                rel_buf.print(allocator, "{s}/{s}", .{ rel_prefix, entry.path }) catch {
                    rel_buf.deinit(allocator);
                    allocator.free(data);
                    continue;
                };
            } else {
                rel_buf.appendSlice(allocator, entry.path) catch {
                    rel_buf.deinit(allocator);
                    allocator.free(data);
                    continue;
                };
            }
            const stop = grepScanBytes(allocator, &out, rel_buf.items, data, pattern, case_insensitive, max_matches, &matches) catch |err| {
                rel_buf.deinit(allocator);
                allocator.free(data);
                return err;
            };
            rel_buf.deinit(allocator);
            allocator.free(data);
            if (stop) {
                truncated = true;
                break :walk;
            }
        }
    }

    if (matches == 0) {
        out.deinit(allocator);
        return .{
            .output = try std.fmt.allocPrint(allocator, "no matches for \"{s}\" in {s}", .{ pattern, path }),
            .is_error = false,
        };
    }
    if (truncated) {
        try out.appendSlice(allocator, "(truncated)\n");
    }
    return .{ .output = try out.toOwnedSlice(allocator), .is_error = false };
}

fn execEditFile(allocator: std.mem.Allocator, io: std.Io, cwd: []const u8, args: std.json.ObjectMap) !ToolExecResult {
    const path = getOptString(args, "path") orelse {
        return .{ .output = try allocator.dupe(u8, "error: 'path' must be a string"), .is_error = true };
    };
    const old_string = getOptString(args, "old_string") orelse {
        return .{ .output = try allocator.dupe(u8, "error: 'old_string' must be a string"), .is_error = true };
    };
    const new_string = getOptString(args, "new_string") orelse {
        return .{ .output = try allocator.dupe(u8, "error: 'new_string' must be a string"), .is_error = true };
    };
    var replace_all = false;
    if (args.get("replace_all")) |rv| {
        switch (rv) {
            .null => {},
            .bool => |b| replace_all = b,
            else => return .{ .output = try allocator.dupe(u8, "error: 'replace_all' must be a boolean"), .is_error = true },
        }
    }

    const abs_path = switch (try confineCodingWriteTarget(allocator, io, cwd, path)) {
        .ok => |p| p,
        .refused => |msg| return .{ .output = try std.fmt.allocPrint(allocator, "error: {s}", .{msg}), .is_error = true },
    };
    defer allocator.free(abs_path);

    const open_res = openRegularFile(io, abs_path);
    if (old_string.len == 0) {
        if (open_res) |f| {
            f.close(io);
            return .{
                .output = try allocator.dupe(u8, "error: file already exists; pass a non-empty old_string to edit an existing file"),
                .is_error = true,
            };
        } else |err| switch (err) {
            error.FileNotFound => {},
            error.NotRegularFile => return .{
                .output = try allocator.dupe(u8, "error: target exists but is not a regular file"),
                .is_error = true,
            },
            else => return .{
                .output = try std.fmt.allocPrint(allocator, "error: cannot inspect target file: {s}", .{@errorName(err)}),
                .is_error = true,
            },
        }
        mcp_http.writeFileAtomic(allocator, io, abs_path, new_string) catch |err| {
            return .{
                .output = try std.fmt.allocPrint(allocator, "error: failed to create file: {s}", .{@errorName(err)}),
                .is_error = true,
            };
        };
        return .{
            .output = try std.fmt.allocPrint(allocator, "Created {s} ({d} bytes)", .{ path, new_string.len }),
            .is_error = false,
        };
    }

    var f = open_res catch |err| {
        if (err == error.FileNotFound) {
            return .{
                .output = try allocator.dupe(u8, "error: file does not exist (pass empty old_string to create a new file)"),
                .is_error = true,
            };
        }
        if (err == error.NotRegularFile) {
            return .{
                .output = try allocator.dupe(u8, "error: path is not a regular file"),
                .is_error = true,
            };
        }
        return .{
            .output = try std.fmt.allocPrint(allocator, "error: cannot open file: {s}", .{@errorName(err)}),
            .is_error = true,
        };
    };
    defer f.close(io);

    var rbuf: [8192]u8 = undefined;
    var r = f.reader(io, &rbuf);
    const existing = r.interface.allocRemaining(allocator, .limited(MAX_FILE_LOAD_BYTES)) catch |err| {
        return .{
            .output = try std.fmt.allocPrint(allocator, "error: cannot read file: {s}", .{@errorName(err)}),
            .is_error = true,
        };
    };
    defer allocator.free(existing);

    var count: usize = 0;
    var scan: usize = 0;
    while (std.mem.indexOfPos(u8, existing, scan, old_string)) |idx| {
        count += 1;
        scan = idx + old_string.len;
    }

    if (count == 0) {
        return .{
            .output = try std.fmt.allocPrint(allocator, "error: old_string not found in {s}", .{path}),
            .is_error = true,
        };
    }
    if (count > 1 and !replace_all) {
        return .{
            .output = try std.fmt.allocPrint(
                allocator,
                "error: old_string matched {d} times in {s}; add more surrounding context or set replace_all=true",
                .{ count, path },
            ),
            .is_error = true,
        };
    }

    var updated: std.ArrayList(u8) = .empty;
    defer updated.deinit(allocator);
    var cursor: usize = 0;
    var replaced: usize = 0;
    while (std.mem.indexOfPos(u8, existing, cursor, old_string)) |idx| {
        try updated.appendSlice(allocator, existing[cursor..idx]);
        try updated.appendSlice(allocator, new_string);
        cursor = idx + old_string.len;
        replaced += 1;
        if (!replace_all) break;
    }
    try updated.appendSlice(allocator, existing[cursor..]);

    mcp_http.writeFileAtomic(allocator, io, abs_path, updated.items) catch |err| {
        return .{
            .output = try std.fmt.allocPrint(allocator, "error: failed to write file: {s}", .{@errorName(err)}),
            .is_error = true,
        };
    };
    return .{
        .output = try std.fmt.allocPrint(
            allocator,
            "Edited {s}: replaced {d} occurrence(s) ({d} -> {d} bytes)",
            .{ path, replaced, existing.len, updated.items.len },
        ),
        .is_error = false,
    };
}

/// Bounded O(24 KiB) head+tail capture buffer for `bash` stdout+stderr.
const HeadTailCapture = struct {
    allocator: std.mem.Allocator,
    head: std.ArrayList(u8) = .empty,
    tail: [BASH_TAIL_BYTES]u8 = undefined,
    total_bytes: usize = 0,

    fn deinit(self: *HeadTailCapture) void {
        self.head.deinit(self.allocator);
    }

    fn append(self: *HeadTailCapture, chunk: []const u8) void {
        for (chunk) |b| {
            if (self.total_bytes < BASH_HEAD_BYTES) {
                self.head.append(self.allocator, b) catch {};
            } else {
                const off = self.total_bytes - BASH_HEAD_BYTES;
                self.tail[off % BASH_TAIL_BYTES] = b;
            }
            self.total_bytes += 1;
        }
    }

    fn formatInto(self: *const HeadTailCapture, allocator: std.mem.Allocator, out: *std.ArrayList(u8)) !void {
        if (self.total_bytes <= BASH_HEAD_BYTES) {
            try out.appendSlice(allocator, self.head.items);
            return;
        }
        const tail_total = self.total_bytes - BASH_HEAD_BYTES;
        if (tail_total <= BASH_TAIL_BYTES) {
            try out.appendSlice(allocator, self.head.items);
            try out.appendSlice(allocator, self.tail[0..tail_total]);
            return;
        }
        const head_clean = trimTrailingIncompleteUtf8(truncateUtf8(self.head.items, BASH_HEAD_BYTES));
        var tail_linear: [BASH_TAIL_BYTES]u8 = undefined;
        const start_idx = tail_total % BASH_TAIL_BYTES;
        const first_len = BASH_TAIL_BYTES - start_idx;
        @memcpy(tail_linear[0..first_len], self.tail[start_idx..]);
        @memcpy(tail_linear[first_len..], self.tail[0..start_idx]);
        const tail_clean = trimLeadingUtf8Continuation(&tail_linear);
        const omitted = self.total_bytes -| (head_clean.len + tail_clean.len);
        try out.appendSlice(allocator, head_clean);
        try out.print(allocator, "\n...[truncated {d} bytes]...\n", .{omitted});
        try out.appendSlice(allocator, tail_clean);
    }
};

fn decodeWaitStatus(status: c_int) i32 {
    const ustatus: u32 = @bitCast(status);
    if (std.c.W.IFEXITED(ustatus)) {
        return @intCast(std.c.W.EXITSTATUS(ustatus));
    }
    if (std.c.W.IFSIGNALED(ustatus)) {
        return -@as(i32, @intCast(@backingInt(std.c.W.TERMSIG(ustatus))));
    }
    return -1;
}

fn buildBashEnvironMap(
    allocator: std.mem.Allocator,
    worker_name: []const u8,
    sushi_url: []const u8,
    api_key_opt: ?[]const u8,
) !std.process.Environ.Map {
    var env_map = std.process.Environ.Map.init(allocator);
    errdefer env_map.deinit();

    var ep = std.c.environ;
    while (ep[0]) |entry_ptr| : (ep += 1) {
        const entry = std.mem.span(entry_ptr);
        if (std.mem.indexOfScalar(u8, entry, '=')) |eq| {
            if (eq > 0) try env_map.put(entry[0..eq], entry[eq + 1 ..]);
        }
    }
    try env_map.put("SUSHI_AGENT_NAME", worker_name);
    try env_map.put("SUSHI_URL", sushi_url);
    if (api_key_opt) |k| {
        if (k.len > 0) {
            try env_map.put("SUSHI_API_KEY", k);
        } else {
            _ = env_map.swapRemove("SUSHI_API_KEY");
        }
    } else {
        _ = env_map.swapRemove("SUSHI_API_KEY");
    }
    return env_map;
}

fn parseBoardDeliveryOptions(args: std.json.ObjectMap) error{ InvalidDeliveryMode, InvalidNotifyFlag }!DeliveryMode {
    var mode: DeliveryMode = .auto;
    if (args.get("delivery")) |dv| {
        switch (dv) {
            .null => {},
            .string => |s| {
                mode = DeliveryMode.parse(s) orelse return error.InvalidDeliveryMode;
            },
            else => return error.InvalidDeliveryMode,
        }
    }
    if (args.get("notify")) |nv| {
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

// ── SSE Turn Accumulator ────────────────────────────────────────────────

/// Materializes accumulated SSE tool-call deltas into owned `ToolCall` structs (dropping empty slots).
/// Propagates `error.OutOfMemory` with zero leaks if ANY allocation fails so `workerMain` settles the
/// turn with an explicit error instead of silently truncating the batch or completing as empty `.idle`.
fn materializeToolCalls(
    allocator: std.mem.Allocator,
    pending: []const PendingToolCall,
    turn_no: u64,
) error{OutOfMemory}![]ToolCall {
    var calls_list: std.ArrayList(ToolCall) = .empty;
    errdefer {
        for (calls_list.items) |tc| tc.deinit(allocator);
        calls_list.deinit(allocator);
    }
    for (pending, 0..) |*ptc, idx| {
        if (ptc.name.items.len == 0) continue;
        const tc_id = if (ptc.id.items.len > 0)
            try allocator.dupe(u8, ptc.id.items)
        else
            try std.fmt.allocPrint(allocator, "call_{d}_{d}", .{ turn_no, idx });
        errdefer allocator.free(tc_id);
        const tc_name = try allocator.dupe(u8, ptc.name.items);
        errdefer allocator.free(tc_name);
        const tc_args = try allocator.dupe(u8, if (ptc.arguments.items.len > 0) ptc.arguments.items else "{}");
        errdefer allocator.free(tc_args);
        try calls_list.append(allocator, .{ .id = tc_id, .name = tc_name, .arguments = tc_args });
    }
    return calls_list.toOwnedSlice(allocator);
}

const PendingToolCall = struct {
    id: std.ArrayList(u8) = .empty,
    name: std.ArrayList(u8) = .empty,
    arguments: std.ArrayList(u8) = .empty,

    fn deinit(self: *PendingToolCall, allocator: std.mem.Allocator) void {
        self.id.deinit(allocator);
        self.name.deinit(allocator);
        self.arguments.deinit(allocator);
    }
};

const SseTurnAcc = struct {
    allocator: std.mem.Allocator,
    io: std.Io,
    tel: *Telemetry,
    turn_no: u64 = 0,
    thinking: std.ArrayList(u8) = .empty,
    content: std.ArrayList(u8) = .empty,
    tool_calls: std.ArrayList(PendingToolCall) = .empty,
    finish_reason: std.ArrayList(u8) = .empty,
    prompt_tokens: u64 = 0,
    completion_tokens: u64 = 0,
    cached_tokens: u64 = 0,
    /// Set when the runaway-thinking watchdog tripped during this turn.
    watchdog_tripped: bool = false,
    watchdog_reason: []const u8 = "",
    /// Cancels the in-flight SSE turn when the watchdog trips.
    cancel_slot: ?*mcp_http.CancelSlot = null,

    fn deinit(self: *SseTurnAcc) void {
        self.thinking.deinit(self.allocator);
        self.content.deinit(self.allocator);
        for (self.tool_calls.items) |*tc| tc.deinit(self.allocator);
        self.tool_calls.deinit(self.allocator);
        self.finish_reason.deinit(self.allocator);
    }

    fn flushThinking(self: *SseTurnAcc) void {
        if (self.thinking.items.len == 0) return;
        self.tel.mu.lockUncancelable(self.io);
        self.tel.clearLiveThinkingLocked();
        self.tel.mu.unlock(self.io);

        const sum_owned = worker_log.makeCompactSummary(self.allocator, self.thinking.items, worker_log.MAX_SUMMARY_BYTES) catch null;
        defer if (sum_owned) |s| self.allocator.free(s);
        self.tel.appendLog(.{
            .turn = self.turn_no,
            .category = .thinking,
            .kind = "thinking",
            .summary = sum_owned orelse worker_log.truncateUtf8(self.thinking.items, worker_log.MAX_SUMMARY_BYTES),
            .text = self.thinking.items,
        });
        self.thinking.clearRetainingCapacity();
    }

    /// Runaway-thinking watchdog: trips on an oversized single-turn thinking budget or a
    /// repetitive tail loop, cancelling the stuck SSE turn so the worker loop can recover.
    fn checkThinkingWatchdog(self: *SseTurnAcc) void {
        if (self.watchdog_tripped) return;
        const reason: ?[]const u8 = blk: {
            if (self.thinking.items.len >= MAX_THINKING_CHARS_PER_TURN) break :blk "thinking_chars_limit";
            const tail_len = @min(self.thinking.items.len, THINKING_LOOP_MAX_WINDOW * THINKING_LOOP_REPEATS);
            if (tail_len == 0) break :blk null;
            const tail = self.thinking.items[self.thinking.items.len - tail_len ..];
            if (detectThinkingLoop(tail) != null) break :blk "thinking_tail_loop";
            if (detectCountingLoop(tail)) break :blk "thinking_count_loop";
            break :blk null;
        };
        const why = reason orelse return;
        self.watchdog_tripped = true;
        self.watchdog_reason = why;
        if (self.cancel_slot) |cs| cs.cancel(self.io);
    }

    fn onLine(raw_ctx: *anyopaque, line: []const u8) anyerror!bool {
        const self: *@This() = @ptrCast(@alignCast(raw_ctx));
        if (line.len == 0 or line[0] == ':') return true;
        if (!std.mem.startsWith(u8, line, "data:")) return true;
        const payload = std.mem.trim(u8, line["data:".len..], " \t");
        if (payload.len == 0) return true;
        if (std.mem.eql(u8, payload, "[DONE]")) return false;

        var parsed = std.json.parseFromSlice(std.json.Value, self.allocator, payload, .{}) catch return true;
        defer parsed.deinit();
        if (parsed.value != .object) return true;
        const root = parsed.value.object;

        if (root.get("usage")) |uv| if (uv == .object) {
            const uobj = uv.object;
            if (uobj.get("prompt_tokens")) |pv| if (pv == .integer) {
                if (std.math.cast(u64, pv.integer)) |n| self.prompt_tokens = n;
            };
            if (uobj.get("completion_tokens")) |cv| if (cv == .integer) {
                if (std.math.cast(u64, cv.integer)) |n| self.completion_tokens = n;
            };
            if (uobj.get("prompt_tokens_details")) |pdv| if (pdv == .object) {
                if (pdv.object.get("cached_tokens")) |ctv| if (ctv == .integer) {
                    if (std.math.cast(u64, ctv.integer)) |n| self.cached_tokens = n;
                };
            };
            if (self.cached_tokens == 0) {
                if (uobj.get("cached_tokens")) |ctv| if (ctv == .integer) {
                    if (std.math.cast(u64, ctv.integer)) |n| self.cached_tokens = n;
                };
            }
        };

        const choices_v = root.get("choices") orelse return true;
        if (choices_v != .array or choices_v.array.items.len == 0) return true;
        if (choices_v.array.items[0] != .object) return true;
        const ch0 = choices_v.array.items[0].object;
        if (ch0.get("finish_reason")) |frv| if (frv == .string and frv.string.len > 0) {
            self.finish_reason.clearRetainingCapacity();
            try self.finish_reason.appendSlice(self.allocator, frv.string);
        };
        const delta_v = ch0.get("delta") orelse return true;
        if (delta_v != .object) return true;
        const delta = delta_v.object;

        const reasoning_delta: ?[]const u8 = blk: {
            if (delta.get("reasoning_content")) |rv| if (rv == .string and rv.string.len > 0) break :blk rv.string;
            if (delta.get("reasoning")) |rv| if (rv == .string and rv.string.len > 0) break :blk rv.string;
            break :blk null;
        };
        if (reasoning_delta) |rd| {
            Telemetry.appendBounded(self.allocator, &self.thinking, rd, worker_log.MAX_DISK_TEXT_BYTES);
            self.tel.mu.lockUncancelable(self.io);
            self.tel.thinking_chars += rd.len;
            self.tel.appendLiveThinkingLocked(rd);
            self.tel.last_event_ms = std.Io.Timestamp.now(self.io, .real).toMilliseconds();
            self.tel.mu.unlock(self.io);
            self.checkThinkingWatchdog();
            if (self.watchdog_tripped) return false;
        }

        if (delta.get("content")) |cv| if (cv == .string and cv.string.len > 0) {
            self.flushThinking();
            try self.content.appendSlice(self.allocator, cv.string);
            self.tel.mu.lockUncancelable(self.io);
            Telemetry.appendBounded(self.tel.allocator, &self.tel.stream_text_buf, cv.string, MAX_ASSISTANT_TEXT_BYTES);
            self.tel.last_event_ms = std.Io.Timestamp.now(self.io, .real).toMilliseconds();
            self.tel.mu.unlock(self.io);
        };

        if (delta.get("tool_calls")) |tcv| if (tcv == .array) {
            if (tcv.array.items.len > 0) self.flushThinking();
            for (tcv.array.items) |item| {
                if (item != .object) continue;
                const iobj = item.object;
                var idx: usize = 0;
                if (iobj.get("index")) |iv| if (iv == .integer) {
                    idx = std.math.cast(usize, iv.integer) orelse continue;
                };
                if (idx >= MAX_TOOL_CALLS_PER_TURN) continue;
                while (self.tool_calls.items.len <= idx) {
                    try self.tool_calls.append(self.allocator, .{});
                }
                const slot = &self.tool_calls.items[idx];
                if (iobj.get("id")) |idv| if (idv == .string and idv.string.len > 0) {
                    slot.id.clearRetainingCapacity();
                    try slot.id.appendSlice(self.allocator, idv.string);
                };
                if (iobj.get("function")) |fv| if (fv == .object) {
                    if (fv.object.get("name")) |nv| if (nv == .string and nv.string.len > 0) {
                        // Match `id` semantics: a repeated `name` chunk replaces, never appends.
                        slot.name.clearRetainingCapacity();
                        try slot.name.appendSlice(self.allocator, nv.string);
                    };
                    if (fv.object.get("arguments")) |av| if (av == .string and av.string.len > 0) {
                        try slot.arguments.appendSlice(self.allocator, av.string);
                    };
                };
            }
            self.tel.mu.lockUncancelable(self.io);
            self.tel.last_event_ms = std.Io.Timestamp.now(self.io, .real).toMilliseconds();
            self.tel.mu.unlock(self.io);
        };

        return true;
    }
};

// ── NativeWorker ────────────────────────────────────────────────────────

pub const SpawnConfig = struct {
    worker_id: []const u8,
    worker_name: []const u8,
    cwd: []const u8,
    model: []const u8,
    sushi_url: []const u8,
    api_key: ?[]const u8 = null,
    tools: ?[]const u8 = null,
    thinking: ?[]const u8 = null,
    system_prompt: ?[]const u8 = null,
    append_system_prompt: ?[]const u8 = null,
    initial_prompt: []const u8,
    board_hooks: ?BoardHooks = null,
    /// Optional per-worker sampling overrides (all-null = server/model defaults).
    sampling: SamplingParams = .{},
    max_turns: u64 = MAX_TURNS_PER_BURST,
};

const QueuedPrompt = struct {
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

pub const NativeWorker = struct {
    allocator: std.mem.Allocator,
    io: std.Io,
    tel: *Telemetry,

    worker_id: []u8,
    worker_name: []u8,
    cwd: []u8,
    model: []u8,
    sushi_url: []u8,
    api_key: ?[]u8,
    thinking: ?[]u8,
    system_prompt_text: []u8,
    allow: ToolAllowlist,
    board_hooks: ?BoardHooks,
    sampling: SamplingParams = .{},
    max_turns: u64,

    // Worker-thread-only board unread cursor & turn number (no mutex needed).
    last_seen_board_seq: u64 = 0,
    last_notified_board_seq: u64 = 0,
    last_board_clear_gen: u64 = 0,
    current_turn: u64 = 0,
    delivered_mention_seqs: [64]u64 = @splat(0),
    delivered_mention_len: usize = 0,

    // Self-pipe (`abort_pipe[0]` polled inside `bash`, `abort_pipe[1]` poked on abort/terminate).
    abort_pipe: [2]posix.fd_t,
    turn_cancel: mcp_http.CancelSlot = .{},

    // Protects `active_bash_pgid` for immediate `-pgid` process-group signaling.
    proc_mu: std.Io.Mutex = .init,
    active_bash_pgid: posix.pid_t = 0,

    // Serializes `terminateAndJoin` against concurrent `abort(true)` + `shutdownAll()`.
    terminate_mu: std.Io.Mutex = .init,
    thread: ?std.Thread = null,

    // Mailbox (`mailbox_mu` -> `tel.mu` lock order; never reversed).
    mailbox_mu: std.Io.Mutex = .init,
    mailbox_cv: std.Io.Condition = .init,
    steer_queue: std.ArrayList(QueuedPrompt) = .empty,
    follow_up_queue: std.ArrayList(QueuedPrompt) = .empty,
    abort_requested: bool = false,
    terminating: bool = false,
    cmd_seq: u64 = 0,

    /// Constructs a `NativeWorker` and initializes its mailbox and telemetry state without
    /// creating a disk `.jsonl` log or spawning its OS thread yet. Callers (e.g. `WorkerPool.spawn`)
    /// can register the worker atomically first, then call `launch()` to create the log and start
    /// the thread (or `deinit()` on rejection with zero filesystem or thread side effects).
    pub fn create(allocator: std.mem.Allocator, io: std.Io, tel: *Telemetry, cfg: SpawnConfig) !*NativeWorker {
        var abort_pipe: [2]posix.fd_t = undefined;
        if (std.c.pipe(&abort_pipe) != 0) return error.PipeFailed;
        errdefer {
            _ = std.c.close(abort_pipe[0]);
            _ = std.c.close(abort_pipe[1]);
        }
        for (abort_pipe) |fd| {
            _ = std.c.fcntl(fd, std.c.F.SETFD, @as(c_int, std.c.FD_CLOEXEC));
            const cur_fl = std.c.fcntl(fd, std.c.F.GETFL, @as(c_int, 0));
            if (cur_fl >= 0) {
                const nonblock: c_int = @bitCast(posix.O{ .NONBLOCK = true });
                _ = std.c.fcntl(fd, std.c.F.SETFL, cur_fl | nonblock);
            }
        }

        const allow = ToolAllowlist.parse(cfg.tools, cfg.board_hooks != null);
        const sys_prompt = try buildSystemPrompt(
            allocator,
            cfg.worker_name,
            cfg.cwd,
            allow,
            cfg.system_prompt,
            cfg.append_system_prompt,
        );
        errdefer allocator.free(sys_prompt);

        const worker_id = try allocator.dupe(u8, cfg.worker_id);
        errdefer allocator.free(worker_id);
        const worker_name = try allocator.dupe(u8, cfg.worker_name);
        errdefer allocator.free(worker_name);
        const cwd = try allocator.dupe(u8, cfg.cwd);
        errdefer allocator.free(cwd);
        const model = try allocator.dupe(u8, cfg.model);
        errdefer allocator.free(model);
        const sushi_url = try allocator.dupe(u8, cfg.sushi_url);
        errdefer allocator.free(sushi_url);
        const api_key: ?[]u8 = if (cfg.api_key) |k| (if (k.len > 0) try allocator.dupe(u8, k) else null) else null;
        errdefer if (api_key) |k| allocator.free(k);
        const thinking: ?[]u8 = if (cfg.thinking) |t| (if (t.len > 0) try allocator.dupe(u8, t) else null) else null;
        errdefer if (thinking) |t| allocator.free(t);
        const init_prompt = try allocator.dupe(u8, cfg.initial_prompt);
        errdefer allocator.free(init_prompt);

        const self = try allocator.create(NativeWorker);
        errdefer allocator.destroy(self);

        const init_max_turns = @min(@max(MIN_TURNS_PER_BURST, cfg.max_turns), MAX_TURNS_LIMIT);

        self.* = .{
            .allocator = allocator,
            .io = io,
            .tel = tel,
            .worker_id = worker_id,
            .worker_name = worker_name,
            .cwd = cwd,
            .model = model,
            .sushi_url = sushi_url,
            .api_key = api_key,
            .thinking = thinking,
            .system_prompt_text = sys_prompt,
            .allow = allow,
            .board_hooks = cfg.board_hooks,
            .sampling = cfg.sampling,
            .max_turns = init_max_turns,
            .abort_pipe = abort_pipe,
        };
        self.follow_up_queue.append(allocator, .{ .text = init_prompt }) catch |err| {
            // Cleanup handled by outer errdefers; `follow_up_queue` has 0 items.
            return err;
        };

        // Mark running before registration/thread launch so an immediate `status(wait_ms=...)` blocks cleanly.
        tel.mu.lockUncancelable(io);
        tel.state = .running;
        tel.burst_turns = 0;
        tel.turn_budget = init_max_turns;
        tel.max_turns = init_max_turns;
        tel.last_event_ms = std.Io.Timestamp.now(io, .real).toMilliseconds();
        tel.mu.unlock(io);

        return self;
    }

    /// Spawns `workerMain` and initializes the disk `.jsonl` log. Serialized with
    /// `terminateAndJoin()` via `terminate_mu` -> `mailbox_mu` so:
    /// - a concurrent pool shutdown or abort can never race with thread startup,
    /// - a failed `Thread.spawn` leaves zero stray `.jsonl` files and keeps `tel.log == null`
    ///   (no UAF risk with concurrent `status()`/`workerLog()` readers), and
    /// - holding `mailbox_mu` across `initLog` + `"spawn"` guarantees `"spawn"` is strictly
    ///   `seq=1` ahead of `workerMain`'s first `"turn_start"` (which locks `mailbox_mu` first).
    pub fn launch(self: *NativeWorker, initial_prompt: []const u8) !void {
        self.terminate_mu.lockUncancelable(self.io);
        defer self.terminate_mu.unlock(self.io);

        self.mailbox_mu.lockUncancelable(self.io);
        defer self.mailbox_mu.unlock(self.io);

        if (self.terminating) return error.ShuttingDown;
        if (self.thread != null) return;

        self.thread = try std.Thread.spawn(.{}, workerMain, .{self});

        self.tel.initLog(self.worker_id, self.worker_name) catch {};
        {
            const spawn_sum = std.fmt.allocPrint(self.allocator, "spawned sushi worker (model={s} cwd={s})", .{ self.model, self.cwd }) catch null;
            defer if (spawn_sum) |s| self.allocator.free(s);
            self.tel.appendLog(.{
                .turn = 0,
                .category = .lifecycle,
                .kind = "spawn",
                .summary = spawn_sum orelse "spawned sushi worker",
                .text = initial_prompt,
            });
        }
    }

    pub fn start(allocator: std.mem.Allocator, io: std.Io, tel: *Telemetry, cfg: SpawnConfig) !*NativeWorker {
        const self = try create(allocator, io, tel, cfg);
        errdefer self.deinit();
        try self.launch(cfg.initial_prompt);
        return self;
    }

    fn pokeAbortPipe(self: *NativeWorker) void {
        const b = [1]u8{'a'};
        _ = std.c.write(self.abort_pipe[1], &b, 1);
    }

    fn drainAbortPipe(self: *NativeWorker) void {
        var drain: [64]u8 = undefined;
        while (std.c.read(self.abort_pipe[0], &drain, drain.len) > 0) {}
    }

    fn signalActiveBash(self: *NativeWorker, sig: posix.SIG) void {
        self.proc_mu.lockUncancelable(self.io);
        defer self.proc_mu.unlock(self.io);
        const pgid = self.active_bash_pgid;
        if (pgid > 0) {
            _ = std.c.kill(-pgid, sig);
            _ = std.c.kill(pgid, sig);
        }
    }

    fn waitPidGraceNoReap(self: *NativeWorker, pid: posix.pid_t, grace_ms: i64) void {
        if (comptime builtin.os.tag.isDarwin()) {
            const kq = std.c.kqueue();
            if (kq >= 0) {
                defer _ = std.c.close(kq);
                _ = std.c.fcntl(kq, std.c.F.SETFD, @as(c_int, std.c.FD_CLOEXEC));
                var change = [_]std.c.Kevent{.{
                    .ident = @intCast(pid),
                    .filter = std.c.EVFILT.PROC,
                    .flags = std.c.EV.ADD | std.c.EV.ONESHOT,
                    .fflags = std.c.NOTE.EXIT,
                    .data = 0,
                    .udata = 0,
                }};
                const ts: std.c.timespec = .{
                    .sec = @divTrunc(grace_ms, 1000),
                    .nsec = @rem(grace_ms, 1000) * std.time.ns_per_ms,
                };
                var out_ev: [1]std.c.Kevent = undefined;
                _ = std.c.kevent(kq, &change, 1, &out_ev, 1, &ts);
                return;
            }
        }
        std.Io.sleep(self.io, .fromMilliseconds(grace_ms), .awake) catch {};
    }

    /// Attempts a non-blocking reap under `proc_mu`, clearing `active_bash_pgid = 0` atomically
    /// BEFORE unlocking so concurrent `signalActiveBash` can never signal a recycled PID.
    fn tryReapBashChild(self: *NativeWorker, pid: posix.pid_t, wait_status: *c_int) bool {
        self.proc_mu.lockUncancelable(self.io);
        defer self.proc_mu.unlock(self.io);
        const wr = std.c.waitpid(pid, wait_status, std.c.W.NOHANG);
        if (wr == pid or (wr < 0 and posix.errno(wr) != .INTR)) {
            if (self.active_bash_pgid == pid) self.active_bash_pgid = 0;
            return true;
        }
        return false;
    }

    pub fn queuedSteers(self: *NativeWorker) usize {
        self.mailbox_mu.lockUncancelable(self.io);
        defer self.mailbox_mu.unlock(self.io);
        return self.steer_queue.items.len;
    }

    pub fn queuedFollowUps(self: *NativeWorker) usize {
        self.mailbox_mu.lockUncancelable(self.io);
        defer self.mailbox_mu.unlock(self.io);
        return self.follow_up_queue.items.len;
    }

    pub fn steer(self: *NativeWorker, message: []const u8) ![]u8 {
        var msg_owned: ?[]u8 = try self.allocator.dupe(u8, message);
        errdefer if (msg_owned) |m| self.allocator.free(m);

        var cmd_id: []u8 = undefined;
        var turn_snap: u64 = 0;
        {
            self.mailbox_mu.lockUncancelable(self.io);
            defer self.mailbox_mu.unlock(self.io);
            if (self.terminating) return error.WorkerNotRunning;

            self.tel.mu.lockUncancelable(self.io);
            defer self.tel.mu.unlock(self.io);
            if (self.tel.state == .exited) return error.WorkerNotRunning;

            // Pre-allocate command id and queue capacity before mutating any state so an OOM
            // can never leave `mailbox_mu` locked, mutate queues partially, or free `msg_copy` after queuing.
            const next_seq = self.cmd_seq + 1;
            cmd_id = try std.fmt.allocPrint(self.allocator, "steer-{d}", .{next_seq});
            errdefer self.allocator.free(cmd_id);
            try self.steer_queue.ensureUnusedCapacity(self.allocator, 1);

            self.steer_queue.appendAssumeCapacity(.{ .text = msg_owned.? });
            msg_owned = null;
            self.cmd_seq = next_seq;
            turn_snap = self.tel.turns;
            if (self.tel.state == .idle or self.tel.state == .@"error") {
                self.tel.state = .running;
                self.tel.run_had_error = false;
                self.tel.aborted = false;
            }
        }

        self.mailbox_cv.broadcast(self.io);
        {
            const sum = worker_log.makeCompactSummary(self.allocator, message, worker_log.MAX_SUMMARY_BYTES) catch null;
            defer if (sum) |s| self.allocator.free(s);
            self.tel.appendLog(.{
                .turn = turn_snap,
                .category = .board,
                .kind = "steer",
                .summary = sum orelse worker_log.truncateUtf8(message, worker_log.MAX_SUMMARY_BYTES),
                .text = message,
            });
        }
        return cmd_id;
    }

    pub fn followUp(self: *NativeWorker, message: []const u8) ![]u8 {
        var msg_owned: ?[]u8 = try self.allocator.dupe(u8, message);
        errdefer if (msg_owned) |m| self.allocator.free(m);

        var cmd_id: []u8 = undefined;
        var turn_snap: u64 = 0;
        {
            self.mailbox_mu.lockUncancelable(self.io);
            defer self.mailbox_mu.unlock(self.io);
            if (self.terminating) return error.WorkerNotRunning;

            self.tel.mu.lockUncancelable(self.io);
            defer self.tel.mu.unlock(self.io);
            if (self.tel.state == .exited) return error.WorkerNotRunning;

            const next_seq = self.cmd_seq + 1;
            cmd_id = try std.fmt.allocPrint(self.allocator, "prompt-{d}", .{next_seq});
            errdefer self.allocator.free(cmd_id);
            try self.follow_up_queue.ensureUnusedCapacity(self.allocator, 1);

            self.follow_up_queue.appendAssumeCapacity(.{ .text = msg_owned.? });
            msg_owned = null;
            self.cmd_seq = next_seq;
            turn_snap = self.tel.turns;
            if (self.tel.state == .idle or self.tel.state == .@"error") {
                self.tel.state = .running;
                self.tel.run_had_error = false;
                self.tel.aborted = false;
            }
        }

        self.mailbox_cv.broadcast(self.io);
        {
            const sum = worker_log.makeCompactSummary(self.allocator, message, worker_log.MAX_SUMMARY_BYTES) catch null;
            defer if (sum) |s| self.allocator.free(s);
            self.tel.appendLog(.{
                .turn = turn_snap,
                .category = .board,
                .kind = "follow_up",
                .summary = sum orelse worker_log.truncateUtf8(message, worker_log.MAX_SUMMARY_BYTES),
                .text = message,
            });
        }
        return cmd_id;
    }

    /// Delivers a board mention atomically without races (`auto`/`steer` vs `follow_up`),
    /// returning `.steered`, `.woken`, `.queued`, `.exited`, or `.skipped`.
    pub const DeliverOutcome = enum { steered, woken, queued, exited, skipped };

    /// Delivers a board mention atomically and tags the queued message with its board `seq`
    /// and `clear_gen` so `maybeInjectUnreadBoardNotice` never double-notifies for a message
    /// already delivered verbatim and ignores stale pre-clear mentions after `board_clear`.
    pub fn deliverBoardMessageWithSeq(self: *NativeWorker, seq: u64, clear_gen: u64, message: []const u8, mode: DeliveryMode) !DeliverOutcome {
        return self.deliverBoardMessageWithSeqFiltered(seq, clear_gen, message, mode, .any);
    }

    /// State predicate enforced atomically under `mailbox_mu -> tel.mu` during board
    /// delivery so concurrent state transitions between pool scan and delivery never
    /// wake an idle worker on `@only-actives` or steer a running worker on `@only-idlers`.
    pub const StateFilter = enum { any, only_running, only_idle };

    /// Like `deliverBoardMessageWithSeq`, enforcing `filter` atomically under
    /// `mailbox_mu -> tel.mu` (returning `.skipped` without mutating state, queues,
    /// or logs when the worker's live state does not match `filter`).
    pub fn deliverBoardMessageWithSeqFiltered(self: *NativeWorker, seq: u64, clear_gen: u64, message: []const u8, mode: DeliveryMode, filter: StateFilter) !DeliverOutcome {
        var msg_owned: ?[]u8 = try self.allocator.dupe(u8, message);
        defer if (msg_owned) |m| self.allocator.free(m);

        var outcome: DeliverOutcome = .exited;
        var turn_snap: u64 = 0;
        {
            self.mailbox_mu.lockUncancelable(self.io);
            defer self.mailbox_mu.unlock(self.io);
            if (self.terminating) return .exited;

            // Dedup: never leave a duplicate notification for the same board `(seq, clear_gen)` behind (a retried
            // `delivery="auto"` post must not queue/wake the worker twice).
            if (seq != 0) {
                if (self.queuedBoardSeqLocked(seq, clear_gen)) |existing| return existing;
            }

            self.tel.mu.lockUncancelable(self.io);
            defer self.tel.mu.unlock(self.io);
            turn_snap = self.tel.turns;
            outcome = switch (self.tel.state) {
                .exited => .exited,
                .running => if (filter == .only_idle)
                    .skipped
                else if (mode == .follow_up)
                    .queued
                else
                    .steered,
                .idle, .@"error" => if (filter == .only_running)
                    .skipped
                else
                    .woken,
            };

            if (outcome == .exited or outcome == .skipped) return outcome;

            // Pre-allocate queue capacity under `mailbox_mu -> tel.mu` before mutating `tel` so an
            // OOM can never expose a transient `.running` state or clobber `run_had_error`/`aborted`.
            const item: QueuedPrompt = .{
                .text = msg_owned.?,
                .board_seq = if (seq != 0) seq else null,
                .board_clear_gen = clear_gen,
            };
            if (outcome == .steered) {
                try self.steer_queue.ensureUnusedCapacity(self.allocator, 1);
                self.steer_queue.appendAssumeCapacity(item);
            } else {
                try self.follow_up_queue.ensureUnusedCapacity(self.allocator, 1);
                self.follow_up_queue.appendAssumeCapacity(item);
                if (outcome == .woken) {
                    self.tel.state = .running;
                    self.tel.run_had_error = false;
                    self.tel.aborted = false;
                }
            }
            msg_owned = null;
        }

        self.mailbox_cv.broadcast(self.io);
        {
            const sum = worker_log.makeCompactSummary(self.allocator, message, worker_log.MAX_SUMMARY_BYTES) catch null;
            defer if (sum) |s| self.allocator.free(s);
            self.tel.appendLog(.{
                .turn = turn_snap,
                .category = .board,
                .kind = if (outcome == .steered) "steer" else "follow_up",
                .summary = sum orelse worker_log.truncateUtf8(message, worker_log.MAX_SUMMARY_BYTES),
                .text = message,
            });
        }
        return outcome;
    }

    /// Live non-interrupting turn-budget mutation (`delta` top-up or explicit `max_turns`, `1..=512`).
    /// Never cancels/aborts an active turn or injects a prompt into a `.running` worker.
    /// When `resume_if_idle == true` and the worker is `.idle`, enqueues a clean `follow_up` wake prompt.
    pub fn updateTurnBudget(self: *NativeWorker, opts: TurnBudgetUpdate) !TurnBudgetResult {
        try validateTurnBudgetUpdate(opts);

        var wake_msg: ?[]u8 = null;
        errdefer if (wake_msg) |m| self.allocator.free(m);

        var old_budget: u64 = 0;
        var new_budget: u64 = 0;
        var new_max: u64 = 0;
        var should_resume = false;
        var result: TurnBudgetResult = undefined;

        {
            self.mailbox_mu.lockUncancelable(self.io);
            defer self.mailbox_mu.unlock(self.io);
            if (self.terminating) return error.WorkerNotRunning;

            self.tel.mu.lockUncancelable(self.io);
            defer self.tel.mu.unlock(self.io);
            if (self.tel.state == .exited) return error.WorkerNotRunning;

            old_budget = self.tel.turn_budget;
            const old_max = self.tel.max_turns;
            const cur_burst = self.tel.burst_turns;
            const cur_state = self.tel.state;

            if (opts.delta) |d| {
                new_budget = @max(old_budget, @min(MAX_TURNS_TOPUP_LIMIT, old_budget +| d));
                new_max = @min(MAX_TURNS_TOPUP_LIMIT, @max(old_max, new_budget));
            } else {
                const v = opts.max_turns.?;
                new_max = v;
                new_budget = if (cur_state == .running) @max(cur_burst, v) else v;
            }

            should_resume = opts.resume_if_idle and cur_state == .idle;
            if (should_resume) {
                wake_msg = try std.fmt.allocPrint(
                    self.allocator,
                    "Turn budget updated to {d} turns. Continue your task and post your summary when complete.",
                    .{new_max},
                );
                try self.follow_up_queue.ensureUnusedCapacity(self.allocator, 1);
            }

            self.max_turns = new_max;
            self.tel.max_turns = new_max;
            self.tel.turn_budget = new_budget;
            if (should_resume) {
                self.follow_up_queue.appendAssumeCapacity(.{ .text = wake_msg.? });
                wake_msg = null;
                self.tel.burst_turns = 0;
                self.tel.state = .running;
                self.tel.run_had_error = false;
                self.tel.aborted = false;
            }
            self.tel.last_event_ms = std.Io.Timestamp.now(self.io, .real).toMilliseconds();
            const ev = std.fmt.allocPrint(
                self.allocator,
                "{{\"type\":\"max_turns_updated\",\"old_budget\":{d},\"turn_budget\":{d},\"max_turns\":{d},\"resumed\":{s}}}",
                .{ old_budget, new_budget, new_max, if (should_resume) "true" else "false" },
            ) catch null;
            if (ev) |s| {
                defer self.allocator.free(s);
                self.tel.pushEventLocked(s);
            }
            result = .{
                .state = self.tel.state,
                .burst_turns = self.tel.burst_turns,
                .turn_budget = self.tel.turn_budget,
                .max_turns = self.tel.max_turns,
                .turns = self.tel.turns,
                .resumed = should_resume,
            };
        }

        if (should_resume) self.mailbox_cv.broadcast(self.io);
        self.tel.cv.broadcast(self.io);
        {
            var sum_buf: [128]u8 = undefined;
            const sum = std.fmt.bufPrint(
                &sum_buf,
                "turn budget updated: {d} -> {d} (max_turns={d}{s})",
                .{ old_budget, new_budget, new_max, if (should_resume) ", resumed" else "" },
            ) catch "turn budget updated";
            self.tel.appendLog(.{
                .turn = result.turns,
                .category = .lifecycle,
                .kind = "max_turns_updated",
                .summary = sum,
            });
        }
        return result;
    }

    /// Soft abort (`terminate=false`): cancels the active SSE stream and kills any active `bash` process group,
    /// unwinding the current run cleanly to `idle` while keeping the worker alive for future wakes.
    pub fn softAbort(self: *NativeWorker) ![]u8 {
        self.mailbox_mu.lockUncancelable(self.io);
        if (self.terminating) {
            self.mailbox_mu.unlock(self.io);
            return error.WorkerNotRunning;
        }
        self.abort_requested = true;
        // Drop any queued follow-ups/steers from before abort so the worker deterministically settles to `idle`.
        for (self.steer_queue.items) |m| self.allocator.free(m.text);
        self.steer_queue.clearRetainingCapacity();
        for (self.follow_up_queue.items) |m| self.allocator.free(m.text);
        self.follow_up_queue.clearRetainingCapacity();
        self.cmd_seq += 1;
        const seq = self.cmd_seq;
        self.mailbox_mu.unlock(self.io);

        self.turn_cancel.cancel(self.io);
        self.pokeAbortPipe();
        self.signalActiveBash(.TERM);
        self.mailbox_cv.broadcast(self.io);
        return std.fmt.allocPrint(self.allocator, "abort-{d}", .{seq});
    }

    /// Serialized, idempotent hard termination & thread join.
    pub fn terminateAndJoin(self: *NativeWorker) void {
        self.terminate_mu.lockUncancelable(self.io);
        defer self.terminate_mu.unlock(self.io);

        self.mailbox_mu.lockUncancelable(self.io);
        self.terminating = true;
        self.abort_requested = true;
        self.mailbox_mu.unlock(self.io);

        self.turn_cancel.cancel(self.io);
        self.pokeAbortPipe();
        self.signalActiveBash(.TERM);
        self.mailbox_cv.broadcast(self.io);

        if (self.thread) |th| {
            th.join();
            self.thread = null;
        }

        var emitted_exit = false;
        var exit_turn: u64 = 0;
        self.tel.mu.lockUncancelable(self.io);
        exit_turn = self.tel.turns;
        if (self.tel.state != .exited) {
            self.tel.thinking_chars = 0;
            self.tel.clearLiveThinkingLocked();
            self.tel.stream_text_buf.clearRetainingCapacity();
            self.tel.setActiveToolLocked(null);
            self.tel.exit_code = 0;
            self.tel.state = .exited;
            self.tel.last_event_ms = std.Io.Timestamp.now(self.io, .real).toMilliseconds();
            self.tel.pushEventLocked("{\"type\":\"exited\",\"exit_code\":0}");
            emitted_exit = true;
        }
        self.tel.mu.unlock(self.io);
        if (emitted_exit) {
            self.tel.appendLog(.{
                .turn = exit_turn,
                .category = .lifecycle,
                .kind = "exit",
                .summary = "exited (code=0)",
            });
        }
        self.tel.cv.broadcast(self.io);
    }

    pub fn deinit(self: *NativeWorker) void {
        const a = self.allocator;
        self.terminateAndJoin();
        _ = std.c.close(self.abort_pipe[0]);
        _ = std.c.close(self.abort_pipe[1]);
        for (self.steer_queue.items) |m| a.free(m.text);
        self.steer_queue.deinit(a);
        for (self.follow_up_queue.items) |m| a.free(m.text);
        self.follow_up_queue.deinit(a);
        a.free(self.worker_id);
        a.free(self.worker_name);
        a.free(self.cwd);
        a.free(self.model);
        a.free(self.sushi_url);
        if (self.api_key) |k| a.free(k);
        if (self.thinking) |t| a.free(t);
        a.free(self.system_prompt_text);
        a.destroy(self);
    }

    fn isAbortedOrTerminating(self: *NativeWorker) bool {
        self.mailbox_mu.lockUncancelable(self.io);
        defer self.mailbox_mu.unlock(self.io);
        return self.terminating or self.abort_requested;
    }

    fn isTerminating(self: *NativeWorker) bool {
        self.mailbox_mu.lockUncancelable(self.io);
        defer self.mailbox_mu.unlock(self.io);
        return self.terminating;
    }

    fn popNextSteer(self: *NativeWorker) ?QueuedPrompt {
        self.mailbox_mu.lockUncancelable(self.io);
        defer self.mailbox_mu.unlock(self.io);
        if (self.steer_queue.items.len == 0) return null;
        return self.steer_queue.orderedRemove(0);
    }

    fn popNextFollowUp(self: *NativeWorker) ?QueuedPrompt {
        self.mailbox_mu.lockUncancelable(self.io);
        defer self.mailbox_mu.unlock(self.io);
        if (self.follow_up_queue.items.len == 0) return null;
        return self.follow_up_queue.orderedRemove(0);
    }

    /// Caller must hold `mailbox_mu`. Returns where a board-tagged item for `(seq, clear_gen)` is
    /// already queued (`null` when absent), so a retried delivery never duplicates the notification.
    fn queuedBoardSeqLocked(self: *NativeWorker, seq: u64, clear_gen: u64) ?DeliverOutcome {
        for (self.steer_queue.items) |m| {
            if (m.board_seq) |s| if (s == seq and m.board_clear_gen == clear_gen) return .steered;
        }
        for (self.follow_up_queue.items) |m| {
            if (m.board_seq) |s| if (s == seq and m.board_clear_gen == clear_gen) return .queued;
        }
        return null;
    }

    /// Prunes mailbox items whose board `seq` the worker has already read (either from an older
    /// `board_clear_gen` or `board_clear_gen == last_board_clear_gen` with `board_seq <= last_seen_board_seq`),
    /// freeing their owned text. Caller must hold `mailbox_mu`.
    /// Direct user commands (`board_seq == null`) and post-clear items from newer generations are NEVER pruned.
    /// Returns the number of pruned items.
    fn pruneStaleBoardMailboxLocked(self: *NativeWorker) usize {
        const seen = self.last_seen_board_seq;
        const cur_gen = self.last_board_clear_gen;
        var pruned: usize = 0;

        var i: usize = 0;
        while (i < self.steer_queue.items.len) {
            const m = self.steer_queue.items[i];
            if (m.board_seq) |s| {
                const is_stale = (m.board_clear_gen < cur_gen) or (m.board_clear_gen == cur_gen and s <= seen);
                if (is_stale) {
                    self.allocator.free(m.text);
                    _ = self.steer_queue.orderedRemove(i);
                    pruned += 1;
                    continue;
                }
            }
            i += 1;
        }

        i = 0;
        while (i < self.follow_up_queue.items.len) {
            const m = self.follow_up_queue.items[i];
            if (m.board_seq) |s| {
                const is_stale = (m.board_clear_gen < cur_gen) or (m.board_clear_gen == cur_gen and s <= seen);
                if (is_stale) {
                    self.allocator.free(m.text);
                    _ = self.follow_up_queue.orderedRemove(i);
                    pruned += 1;
                    continue;
                }
            }
            i += 1;
        }

        return pruned;
    }

    /// Prunes stale already-read board mailbox items under `mailbox_mu`.
    pub fn pruneStaleBoardMailbox(self: *NativeWorker) usize {
        self.mailbox_mu.lockUncancelable(self.io);
        defer self.mailbox_mu.unlock(self.io);
        return self.pruneStaleBoardMailboxLocked();
    }

    fn execBash(self: *NativeWorker, args: std.json.ObjectMap) !ToolExecResult {
        const a = self.allocator;
        const command = getOptString(args, "command") orelse {
            return .{ .output = try a.dupe(u8, "error: 'command' must be a string"), .is_error = true };
        };
        if (command.len == 0) {
            return .{ .output = try a.dupe(u8, "error: 'command' must be non-empty"), .is_error = true };
        }
        var timeout_ms: u64 = BASH_DEFAULT_TIMEOUT_MS;
        if (args.get("timeout_ms")) |tv| {
            switch (tv) {
                .null => {},
                .integer => |iv| {
                    if (iv <= 0) {
                        timeout_ms = BASH_MIN_TIMEOUT_MS;
                    } else {
                        const raw = std.math.cast(u64, iv) orelse BASH_MAX_TIMEOUT_MS;
                        timeout_ms = @max(BASH_MIN_TIMEOUT_MS, @min(raw, BASH_MAX_TIMEOUT_MS));
                    }
                },
                else => return .{ .output = try a.dupe(u8, "error: 'timeout_ms' must be an integer"), .is_error = true },
            }
        }

        if (self.isAbortedOrTerminating()) {
            return .{ .output = try a.dupe(u8, "error: aborted"), .is_error = true };
        }

        var env_map = try buildBashEnvironMap(a, self.worker_name, self.sushi_url, self.api_key);
        defer env_map.deinit();

        const argv = [_][]const u8{ "/bin/sh", "-c", command };
        var child = std.process.spawn(self.io, .{
            .argv = &argv,
            .cwd = .{ .path = self.cwd },
            .environ_map = &env_map,
            .stdin = .ignore,
            .stdout = .pipe,
            .stderr = .pipe,
            .pgid = 0,
        }) catch |err| {
            return .{
                .output = try std.fmt.allocPrint(a, "error: failed to spawn /bin/sh: {s}", .{@errorName(err)}),
                .is_error = true,
            };
        };

        const pid = child.id orelse {
            child.kill(self.io);
            return .{ .output = try a.dupe(u8, "error: missing child pid"), .is_error = true };
        };
        const out_f = child.stdout orelse {
            child.kill(self.io);
            return .{ .output = try a.dupe(u8, "error: missing child stdout"), .is_error = true };
        };
        const err_f = child.stderr orelse {
            out_f.close(self.io);
            child.kill(self.io);
            return .{ .output = try a.dupe(u8, "error: missing child stderr"), .is_error = true };
        };
        child.stdout = null;
        child.stderr = null;

        // Register child process group so `softAbort` / `terminateAndJoin` can kill `-pgid` immediately.
        self.proc_mu.lockUncancelable(self.io);
        self.active_bash_pgid = pid;
        self.proc_mu.unlock(self.io);

        var reaped = false;
        defer {
            var st: c_int = 0;
            while (!reaped) {
                self.proc_mu.lockUncancelable(self.io);
                if (self.active_bash_pgid == pid) {
                    _ = std.c.kill(-pid, .KILL);
                    _ = std.c.kill(pid, .KILL);
                }
                const wr = std.c.waitpid(pid, &st, std.c.W.NOHANG);
                if (wr == pid or (wr < 0 and posix.errno(wr) != .INTR)) {
                    if (self.active_bash_pgid == pid) self.active_bash_pgid = 0;
                    reaped = true;
                    self.proc_mu.unlock(self.io);
                    break;
                }
                self.proc_mu.unlock(self.io);
                std.Io.sleep(self.io, .fromMilliseconds(5), .awake) catch {};
            }
        }

        // Make stdout/stderr pipes non-blocking so `poll()` never deadlocks on partial writes.
        for ([_]posix.fd_t{ out_f.handle, err_f.handle }) |fd| {
            const cur_fl = std.c.fcntl(fd, std.c.F.GETFL, @as(c_int, 0));
            if (cur_fl >= 0) {
                const nonblock: c_int = @bitCast(posix.O{ .NONBLOCK = true });
                _ = std.c.fcntl(fd, std.c.F.SETFL, cur_fl | nonblock);
            }
        }

        var out_open = true;
        var err_open = true;
        defer {
            if (out_open) out_f.close(self.io);
            if (err_open) err_f.close(self.io);
        }

        var capture: HeadTailCapture = .{ .allocator = a };
        defer capture.deinit();

        const deadline_ns = std.Io.Timestamp.now(self.io, .awake).toNanoseconds() +
            @as(i96, @intCast(timeout_ms)) * std.time.ns_per_ms;
        var timed_out = false;
        var aborted_run = false;
        var rbuf: [4096]u8 = undefined;

        while (out_open or err_open) {
            if (self.isAbortedOrTerminating()) {
                aborted_run = true;
                break;
            }
            const now_ns = std.Io.Timestamp.now(self.io, .awake).toNanoseconds();
            if (now_ns >= deadline_ns) {
                timed_out = true;
                break;
            }
            const rem_ns = deadline_ns - now_ns;
            const rem_ms_i64: i64 = @intCast(@max(@as(i96, 1), @divTrunc(rem_ns + std.time.ns_per_ms - 1, std.time.ns_per_ms)));
            const poll_ms: c_int = @intCast(@min(rem_ms_i64, std.math.maxInt(c_int)));

            var fds: [3]posix.pollfd = undefined;
            var nfds: usize = 0;
            var out_slot: ?usize = null;
            var err_slot: ?usize = null;
            if (out_open) {
                out_slot = nfds;
                fds[nfds] = .{ .fd = out_f.handle, .events = posix.POLL.IN, .revents = 0 };
                nfds += 1;
            }
            if (err_open) {
                err_slot = nfds;
                fds[nfds] = .{ .fd = err_f.handle, .events = posix.POLL.IN, .revents = 0 };
                nfds += 1;
            }
            const wake_slot = nfds;
            fds[nfds] = .{ .fd = self.abort_pipe[0], .events = posix.POLL.IN, .revents = 0 };
            nfds += 1;

            const rc = std.c.poll(&fds, @intCast(nfds), poll_ms);
            if (rc < 0) {
                if (posix.errno(rc) == .INTR) continue;
                break;
            }
            if ((fds[wake_slot].revents & posix.POLL.IN) != 0) {
                self.drainAbortPipe();
                if (self.isAbortedOrTerminating()) {
                    aborted_run = true;
                    break;
                }
            }
            if (out_slot) |si| {
                if (fds[si].revents != 0) {
                    while (true) {
                        const n = std.c.read(out_f.handle, &rbuf, rbuf.len);
                        if (n > 0) {
                            capture.append(rbuf[0..@intCast(n)]);
                        } else if (n == 0) {
                            out_f.close(self.io);
                            out_open = false;
                            break;
                        } else {
                            const e = posix.errno(n);
                            if (e == .INTR) continue;
                            if (e == .AGAIN) break;
                            out_f.close(self.io);
                            out_open = false;
                            break;
                        }
                    }
                }
            }
            if (err_slot) |si| {
                if (fds[si].revents != 0) {
                    while (true) {
                        const n = std.c.read(err_f.handle, &rbuf, rbuf.len);
                        if (n > 0) {
                            capture.append(rbuf[0..@intCast(n)]);
                        } else if (n == 0) {
                            err_f.close(self.io);
                            err_open = false;
                            break;
                        } else {
                            const e = posix.errno(n);
                            if (e == .INTR) continue;
                            if (e == .AGAIN) break;
                            err_f.close(self.io);
                            err_open = false;
                            break;
                        }
                    }
                }
            }
        }

        // If child closed stdout/stderr early (e.g. `exec >/dev/null 2>&1; sleep 30`), wait with
        // bounded deadline & abort_pipe wakeup instead of blocking unboundedly in `waitpid(..., 0)`.
        var wait_status: c_int = 0;
        while (!reaped and !timed_out and !aborted_run) {
            if (self.isAbortedOrTerminating()) {
                aborted_run = true;
                break;
            }
            if (self.tryReapBashChild(pid, &wait_status)) {
                reaped = true;
                break;
            }
            const now_ns = std.Io.Timestamp.now(self.io, .awake).toNanoseconds();
            if (now_ns >= deadline_ns) {
                timed_out = true;
                break;
            }
            const rem_ns = deadline_ns - now_ns;
            const rem_ms_i64: i64 = @intCast(@max(@as(i96, 1), @divTrunc(rem_ns + std.time.ns_per_ms - 1, std.time.ns_per_ms)));
            const step_ms: c_int = @intCast(@min(rem_ms_i64, @as(i64, 25)));
            var pfd = [_]posix.pollfd{.{ .fd = self.abort_pipe[0], .events = posix.POLL.IN, .revents = 0 }};
            const prc = std.c.poll(&pfd, 1, step_ms);
            if (prc > 0 and (pfd[0].revents & posix.POLL.IN) != 0) {
                self.drainAbortPipe();
                if (self.isAbortedOrTerminating()) {
                    aborted_run = true;
                    break;
                }
            }
        }

        // On timeout or abort, terminate the entire process group while `pid` is STILL un-reaped
        // (SIGTERM -> no-reap grace -> SIGKILL(-pid) -> reap under `proc_mu`), eliminating any PID-reuse race.
        if ((timed_out or aborted_run) and !reaped) {
            self.proc_mu.lockUncancelable(self.io);
            if (self.active_bash_pgid == pid) {
                _ = std.c.kill(-pid, .TERM);
                _ = std.c.kill(pid, .TERM);
            }
            self.proc_mu.unlock(self.io);

            self.waitPidGraceNoReap(pid, 150);

            self.proc_mu.lockUncancelable(self.io);
            if (self.active_bash_pgid == pid) {
                _ = std.c.kill(-pid, .KILL);
                _ = std.c.kill(pid, .KILL);
            }
            self.proc_mu.unlock(self.io);
        }

        while (!reaped) {
            if (self.tryReapBashChild(pid, &wait_status)) {
                reaped = true;
                break;
            }
            std.Io.sleep(self.io, .fromMilliseconds(5), .awake) catch {};
        }

        // Drain any final buffered bytes from pipes before closing.
        if (out_open) {
            while (true) {
                const n = std.c.read(out_f.handle, &rbuf, rbuf.len);
                if (n > 0) capture.append(rbuf[0..@intCast(n)]) else break;
            }
        }
        if (err_open) {
            while (true) {
                const n = std.c.read(err_f.handle, &rbuf, rbuf.len);
                if (n > 0) capture.append(rbuf[0..@intCast(n)]) else break;
            }
        }

        const exit_code = decodeWaitStatus(wait_status);
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(a);
        try out.print(a, "exit_code: {d}\n", .{exit_code});
        try capture.formatInto(a, &out);
        if (timed_out) {
            try out.print(a, "\n[command timed out after {d}ms]", .{timeout_ms});
        } else if (aborted_run) {
            try out.appendSlice(a, "\n[command aborted]");
        }
        return .{
            .output = try out.toOwnedSlice(a),
            .is_error = (exit_code != 0) or timed_out or aborted_run,
        };
    }

    fn execBoardPost(self: *NativeWorker, args: std.json.ObjectMap) !ToolExecResult {
        const a = self.allocator;
        const hooks = self.board_hooks orelse {
            return .{ .output = try a.dupe(u8, "error: board is not attached"), .is_error = true };
        };
        const text = getOptString(args, "text") orelse {
            return .{ .output = try a.dupe(u8, "error: 'text' must be a non-empty string"), .is_error = true };
        };
        if (text.len == 0) {
            return .{ .output = try a.dupe(u8, "error: 'text' must be a non-empty string"), .is_error = true };
        }
        const mode = parseBoardDeliveryOptions(args) catch |err| {
            const msg = switch (err) {
                error.InvalidDeliveryMode => "error: 'delivery' must be one of: auto, steer, follow_up, none",
                error.InvalidNotifyFlag => "error: 'notify' must be a boolean",
            };
            return .{ .output = try a.dupe(u8, msg), .is_error = true };
        };
        const res = hooks.postFn(hooks.ctx, a, self.worker_name, text, mode) catch |err| {
            const out_err = try std.fmt.allocPrint(a, "error: board_post failed: {s}", .{@errorName(err)});
            self.tel.appendLog(.{
                .turn = self.current_turn,
                .category = .board,
                .kind = "board_post",
                .is_error = true,
                .summary = out_err,
                .text = text,
            });
            return .{ .output = out_err, .is_error = true };
        };
        // Bug 1 fix: do NOT advance `last_seen_board_seq` to `head` on `board_post`!
        // `Board.unreadInfo` already excludes own messages (`m.agent == self_agent`), so
        // unread peer messages posted before our post stay unread until we actually read them.
        {
            const preview = worker_log.makeCompactSummary(a, text, 180) catch null;
            defer if (preview) |p| a.free(p);
            const sum = std.fmt.allocPrint(a, "[delivery={s} notify={s}] {s}", .{
                @tagName(mode),
                if (mode == .none) "false" else "true",
                preview orelse worker_log.truncateUtf8(text, 180),
            }) catch null;
            defer if (sum) |s| a.free(s);
            self.tel.appendLog(.{
                .turn = self.current_turn,
                .category = .board,
                .kind = "board_post",
                .is_error = false,
                .summary = sum orelse preview orelse worker_log.truncateUtf8(text, worker_log.MAX_SUMMARY_BYTES),
                .text = text,
            });
        }
        return .{ .output = res, .is_error = false };
    }

    fn execBoardRead(self: *NativeWorker, args: std.json.ObjectMap) !ToolExecResult {
        const a = self.allocator;
        const hooks = self.board_hooks orelse {
            return .{ .output = try a.dupe(u8, "error: board is not attached"), .is_error = true };
        };
        var since: u64 = 0;
        var limit: usize = 20;
        if (args.get("since")) |sv| {
            switch (sv) {
                .null => {},
                .integer => |iv| {
                    since = std.math.cast(u64, iv) orelse {
                        return .{ .output = try a.dupe(u8, "error: 'since' must be a non-negative integer"), .is_error = true };
                    };
                },
                else => return .{ .output = try a.dupe(u8, "error: 'since' must be a non-negative integer"), .is_error = true },
            }
        }
        if (args.get("limit")) |lv| {
            switch (lv) {
                .null => {},
                .integer => |iv| {
                    if (iv <= 0) {
                        return .{ .output = try a.dupe(u8, "error: 'limit' must be a positive integer"), .is_error = true };
                    }
                    limit = @min(std.math.cast(usize, iv) orelse 100, 100);
                },
                else => return .{ .output = try a.dupe(u8, "error: 'limit' must be a positive integer"), .is_error = true },
            }
        }
        const res = hooks.readFn(hooks.ctx, a, since, limit) catch |err| {
            const out_err = try std.fmt.allocPrint(a, "error: board_read failed: {s}", .{@errorName(err)});
            self.tel.appendLog(.{
                .turn = self.current_turn,
                .category = .board,
                .kind = "board_read",
                .is_error = true,
                .summary = out_err,
            });
            return .{ .output = out_err, .is_error = true };
        };
        self.observeBoardReadFromJson(res);
        {
            const sum = std.fmt.allocPrint(a, "since={d} limit={d} seen={d}", .{ since, limit, self.last_seen_board_seq }) catch null;
            defer if (sum) |s| a.free(s);
            self.tel.appendLog(.{
                .turn = self.current_turn,
                .category = .board,
                .kind = "board_read",
                .is_error = false,
                .summary = sum orelse "board_read",
                .text = res,
            });
        }
        return .{ .output = res, .is_error = false };
    }

    /// Bug 2 fix: advances `last_seen_board_seq` ONLY to the last returned message's `seq`
    /// (never jumping past unread messages on `limit=N` or empty `messages`), while rebasing
    /// cleanly if `clear_gen` changed.
    fn observeBoardReadFromJson(self: *NativeWorker, json_body: []const u8) void {
        var parsed = std.json.parseFromSlice(std.json.Value, self.allocator, json_body, .{}) catch return;
        defer parsed.deinit();
        if (parsed.value != .object) return;
        const obj = parsed.value.object;

        if (obj.get("clear_gen")) |cgv| if (cgv == .integer) {
            if (std.math.cast(u64, cgv.integer)) |cg| {
                if (cg != self.last_board_clear_gen) {
                    self.last_board_clear_gen = cg;
                    self.last_seen_board_seq = 0;
                    self.last_notified_board_seq = 0;
                    self.delivered_mention_len = 0;
                    _ = self.pruneStaleBoardMailbox();
                }
            }
        };

        const msgs_v = obj.get("messages") orelse return;
        if (msgs_v != .array or msgs_v.array.items.len == 0) return;

        var max_seq: u64 = 0;
        for (msgs_v.array.items) |item| {
            if (item != .object) continue;
            const sv = item.object.get("seq") orelse continue;
            if (sv != .integer) continue;
            if (std.math.cast(u64, sv.integer)) |s| {
                if (s > max_seq) max_seq = s;
            }
        }
        if (max_seq > self.last_seen_board_seq) {
            self.last_seen_board_seq = max_seq;
            self.last_notified_board_seq = @max(self.last_notified_board_seq, max_seq);
            self.compactDeliveredMentionSeqs();
            // The worker just read past these seqs: drop any queued board mention for them so a
            // stale `follow_up` never re-wakes the worker after it finishes.
            _ = self.pruneStaleBoardMailbox();
        }
    }

    fn syncBoardClearGen(self: *NativeWorker) void {
        const hooks = self.board_hooks orelse return;
        const unreadFn = hooks.unreadInfoFn orelse return;
        const info = unreadFn(hooks.ctx, self.last_seen_board_seq, self.worker_name);
        if (info.clear_gen != self.last_board_clear_gen or info.head < self.last_seen_board_seq) {
            self.last_board_clear_gen = info.clear_gen;
            self.last_seen_board_seq = 0;
            self.last_notified_board_seq = 0;
            self.delivered_mention_len = 0;
            _ = self.pruneStaleBoardMailbox();
        }
    }

    fn compactDeliveredMentionSeqs(self: *NativeWorker) void {
        var changed = true;
        while (changed) {
            changed = false;
            var i: usize = 0;
            while (i < self.delivered_mention_len) {
                const s = self.delivered_mention_seqs[i];
                if (s <= self.last_seen_board_seq) {
                    self.delivered_mention_len -= 1;
                    self.delivered_mention_seqs[i] = self.delivered_mention_seqs[self.delivered_mention_len];
                    changed = true;
                } else if (s == self.last_seen_board_seq + 1) {
                    self.last_seen_board_seq = s;
                    self.last_notified_board_seq = @max(self.last_notified_board_seq, s);
                    self.delivered_mention_len -= 1;
                    self.delivered_mention_seqs[i] = self.delivered_mention_seqs[self.delivered_mention_len];
                    changed = true;
                } else {
                    if (s == self.last_notified_board_seq + 1) {
                        self.last_notified_board_seq = s;
                        changed = true;
                    }
                    i += 1;
                }
            }
        }
    }

    /// Bug 3 fix: records a board `seq` delivered verbatim via `@mention` so `maybeInjectUnreadBoardNotice`
    /// never injects a duplicate `[board] N unread peer message(s)` notice for that exact message.
    /// Skips stale mentions from an earlier `clear_gen` after a `board_clear`.
    fn recordDeliveredBoardSeq(self: *NativeWorker, seq: u64, clear_gen: u64) void {
        if (seq == 0) return;
        self.syncBoardClearGen();
        if (clear_gen != self.last_board_clear_gen) return;
        if (seq <= self.last_seen_board_seq) return;
        if (seq == self.last_seen_board_seq + 1) {
            self.last_seen_board_seq = seq;
            self.last_notified_board_seq = @max(self.last_notified_board_seq, seq);
            self.compactDeliveredMentionSeqs();
            return;
        }
        var already = false;
        for (self.delivered_mention_seqs[0..self.delivered_mention_len]) |existing| {
            if (existing == seq) {
                already = true;
                break;
            }
        }
        if (!already) {
            if (self.delivered_mention_len < self.delivered_mention_seqs.len) {
                self.delivered_mention_seqs[self.delivered_mention_len] = seq;
                self.delivered_mention_len += 1;
            } else {
                // Bounded set full: evict oldest slot to make room for the newest seq.
                std.mem.copyForwards(u64, self.delivered_mention_seqs[0 .. self.delivered_mention_seqs.len - 1], self.delivered_mention_seqs[1..]);
                self.delivered_mention_seqs[self.delivered_mention_seqs.len - 1] = seq;
            }
        }
        // If this delivered mention directly extends `last_notified_board_seq`, advance it so
        // older already-notified unread messages are not re-announced just because `head` moved.
        if (seq == self.last_notified_board_seq + 1) {
            self.last_notified_board_seq = seq;
        }
        self.compactDeliveredMentionSeqs();
    }

    /// Injects a compact 1-line unread board notice into the trailing unsent message when peers
    /// have posted since `last_seen_board_seq`, skipping messages already delivered verbatim via
    /// `@mention`, and handles `board_clear` (`clear_gen` change or `head < last_seen_board_seq`).
    fn maybeInjectUnreadBoardNotice(self: *NativeWorker, history: *std.ArrayList(HistoryMsg)) void {
        if (!self.allow.board_read) return;
        const hooks = self.board_hooks orelse return;
        const unreadFn = hooks.unreadInfoFn orelse return;

        var info = unreadFn(hooks.ctx, self.last_seen_board_seq, self.worker_name);
        if (info.clear_gen != self.last_board_clear_gen or info.head < self.last_seen_board_seq) {
            // Board was cleared (`clear_gen` incremented or `head` shrank); rebase cursors cleanly.
            self.last_board_clear_gen = info.clear_gen;
            self.last_seen_board_seq = 0;
            self.last_notified_board_seq = 0;
            self.delivered_mention_len = 0;
            info = unreadFn(hooks.ctx, 0, self.worker_name);
        }
        var already_delivered: usize = 0;
        for (self.delivered_mention_seqs[0..self.delivered_mention_len]) |s| {
            if (s > self.last_seen_board_seq and s <= info.head) {
                already_delivered += 1;
            }
        }
        const effective_unread = info.unread_from_others -| already_delivered;
        if (effective_unread == 0 or info.head <= self.last_notified_board_seq) return;

        const a = self.allocator;
        const notice = std.fmt.allocPrint(
            a,
            "[board] {d} unread peer message(s) (head #{d}) — call board_read(since={d}) if relevant to your task",
            .{ effective_unread, info.head, self.last_seen_board_seq },
        ) catch return;
        defer a.free(notice);

        // Append to the trailing unsent `user` or `tool` message so prior turns remain immutable for KV prefix cache.
        var injected = false;
        if (history.items.len > 0) {
            const last = &history.items[history.items.len - 1];
            switch (last.*) {
                .user => |*u_ptr| {
                    const combined = std.fmt.allocPrint(a, "{s}\n\n{s}", .{ u_ptr.*, notice }) catch return;
                    a.free(u_ptr.*);
                    u_ptr.* = combined;
                    self.last_notified_board_seq = info.head;
                    injected = true;
                },
                .tool => |*t_ptr| {
                    const combined = std.fmt.allocPrint(a, "{s}\n\n{s}", .{ t_ptr.content, notice }) catch return;
                    a.free(t_ptr.content);
                    t_ptr.content = combined;
                    self.last_notified_board_seq = info.head;
                    injected = true;
                },
                else => {},
            }
        }
        if (!injected) {
            const dup = a.dupe(u8, notice) catch return;
            history.append(a, .{ .user = dup }) catch {
                a.free(dup);
                return;
            };
            self.last_notified_board_seq = info.head;
        }
        self.tel.appendLog(.{
            .turn = self.current_turn,
            .category = .board,
            .kind = "unread_notice",
            .summary = notice,
            .text = notice,
        });
    }

    fn dispatchTool(self: *NativeWorker, name: []const u8, arguments_json: []const u8) !ToolExecResult {
        const a = self.allocator;
        if (!self.allow.isAllowed(name)) {
            return .{
                .output = try std.fmt.allocPrint(a, "error: tool '{s}' is not allowed", .{name}),
                .is_error = true,
            };
        }

        const trimmed = std.mem.trim(u8, arguments_json, " \t\r\n");
        const json_src = if (trimmed.len > 0) trimmed else "{}";
        var parsed = std.json.parseFromSlice(std.json.Value, a, json_src, .{}) catch {
            return .{
                .output = try a.dupe(u8, "error: invalid JSON tool arguments"),
                .is_error = true,
            };
        };
        defer parsed.deinit();
        if (parsed.value != .object) {
            return .{
                .output = try a.dupe(u8, "error: tool arguments must be a JSON object"),
                .is_error = true,
            };
        }
        const args = parsed.value.object;

        if (std.mem.eql(u8, name, "read_file")) return execReadFile(a, self.io, self.cwd, args);
        if (std.mem.eql(u8, name, "edit_file")) return execEditFile(a, self.io, self.cwd, args);
        if (std.mem.eql(u8, name, "bash")) return self.execBash(args);
        if (std.mem.eql(u8, name, "grep")) return execGrep(a, self.io, self.cwd, args);
        if (std.mem.eql(u8, name, "board_post")) return self.execBoardPost(args);
        if (std.mem.eql(u8, name, "board_read")) return self.execBoardRead(args);
        return .{
            .output = try std.fmt.allocPrint(a, "error: unknown tool '{s}'", .{name}),
            .is_error = true,
        };
    }

    fn workerMain(self: *NativeWorker) void {
        const a = self.allocator;
        var history: std.ArrayList(HistoryMsg) = .empty;
        defer {
            for (history.items) |m| m.deinit(a);
            history.deinit(a);
        }

        // Seed immutable system prompt once at history[0] for KV prefix-cache stability.
        if (a.dupe(u8, self.system_prompt_text)) |sys_copy| {
            history.append(a, .{ .system = sys_copy }) catch a.free(sys_copy);
        } else |_| {}

        // Initialize board unread cursor to the current board head & clear generation at spawn time.
        if (self.board_hooks) |hooks| {
            if (hooks.unreadInfoFn) |unreadFn| {
                const init_info = unreadFn(hooks.ctx, 0, self.worker_name);
                self.last_seen_board_seq = init_info.head;
                self.last_notified_board_seq = init_info.head;
                self.last_board_clear_gen = init_info.clear_gen;
            }
        }

        outer: while (true) {
            // Wait at 0% CPU on `mailbox_cv` until work arrives or `terminating` is set.
            var next_prompt: ?QueuedPrompt = null;
            self.mailbox_mu.lockUncancelable(self.io);
            while (true) {
                if (self.terminating) {
                    self.mailbox_mu.unlock(self.io);
                    break :outer;
                }
                // Drop any board mention the worker has already read past before popping, so a
                // stale `follow_up` never re-wakes the worker after it finished.
                _ = self.pruneStaleBoardMailboxLocked();
                if (self.steer_queue.items.len > 0) {
                    next_prompt = self.steer_queue.orderedRemove(0);
                    break;
                }
                if (self.follow_up_queue.items.len > 0) {
                    next_prompt = self.follow_up_queue.orderedRemove(0);
                    break;
                }
                if (self.abort_requested) {
                    self.abort_requested = false;
                    var logged_abort = false;
                    self.tel.mu.lockUncancelable(self.io);
                    if (self.tel.state == .running) {
                        self.tel.aborted = true;
                        self.tel.setActiveToolLocked(null);
                        self.tel.thinking_chars = 0;
                        self.tel.clearLiveThinkingLocked();
                        self.tel.state = .idle;
                        self.tel.last_event_ms = std.Io.Timestamp.now(self.io, .real).toMilliseconds();
                        self.tel.pushEventLocked("{\"type\":\"agent_settled\",\"aborted\":true}");
                        logged_abort = true;
                    }
                    self.tel.mu.unlock(self.io);
                    if (logged_abort) {
                        self.tel.appendLog(.{
                            .turn = self.current_turn,
                            .category = .lifecycle,
                            .kind = "abort",
                            .summary = "turn aborted",
                        });
                    }
                    self.tel.cv.broadcast(self.io);
                } else {
                    self.tel.mu.lockUncancelable(self.io);
                    if (self.tel.state == .running) {
                        self.tel.setActiveToolLocked(null);
                        self.tel.clearLiveThinkingLocked();
                        self.tel.state = .idle;
                        self.tel.last_event_ms = std.Io.Timestamp.now(self.io, .real).toMilliseconds();
                    }
                    self.tel.mu.unlock(self.io);
                    self.tel.cv.broadcast(self.io);
                }
                self.mailbox_cv.waitUncancelable(self.io, &self.mailbox_mu);
            }
            self.abort_requested = false;
            self.mailbox_mu.unlock(self.io);

            self.turn_cancel.reset(self.io);
            self.drainAbortPipe();

            const first_item = next_prompt.?;
            if (first_item.board_seq) |bs| self.recordDeliveredBoardSeq(bs, first_item.board_clear_gen);
            history.append(a, .{ .user = first_item.text }) catch {
                a.free(first_item.text);
                continue;
            };

            self.tel.mu.lockUncancelable(self.io);
            self.tel.state = .running;
            self.tel.run_had_error = false;
            self.tel.aborted = false;
            self.tel.thinking_chars = 0;
            self.tel.clearLiveThinkingLocked();
            self.tel.stream_text_buf.clearRetainingCapacity();
            self.tel.burst_turns = 0;
            self.tel.turn_budget = self.max_turns;
            self.tel.max_turns = self.max_turns;
            self.tel.last_event_ms = std.Io.Timestamp.now(self.io, .real).toMilliseconds();
            self.tel.pushEventLocked("{\"type\":\"agent_start\"}");
            self.tel.mu.unlock(self.io);
            self.tel.cv.broadcast(self.io);

            var burst_turns: u64 = 0;
            var watchdog_recoveries: u8 = 0;
            var nudged = false;
            burst: while (true) {
                if (self.isTerminating()) break :outer;
                if (self.isAbortedOrTerminating()) {
                    self.settleAborted();
                    break;
                }
                self.tel.mu.lockUncancelable(self.io);
                const has_budget = burst_turns < self.tel.turn_budget;
                self.tel.mu.unlock(self.io);
                if (!has_budget) {
                    // Reached `turn_budget` safety guard: re-check atomically under `mailbox_mu` -> `tel.mu`
                    // in case a live top-up arrived, and settle cleanly to `idle` only if mailbox is empty.
                    self.mailbox_mu.lockUncancelable(self.io);
                    _ = self.pruneStaleBoardMailboxLocked();
                    const has_queued = self.steer_queue.items.len > 0 or self.follow_up_queue.items.len > 0;
                    self.tel.mu.lockUncancelable(self.io);
                    if (burst_turns < self.tel.turn_budget) {
                        self.tel.mu.unlock(self.io);
                        self.mailbox_mu.unlock(self.io);
                        continue :burst;
                    }
                    const reached_max = self.tel.max_turns;
                    const reached_budget = self.tel.turn_budget;
                    self.tel.thinking_chars = 0;
                    self.tel.clearLiveThinkingLocked();
                    self.tel.setActiveToolLocked(null);
                    self.tel.stream_text_buf.clearRetainingCapacity();
                    const mt_ev = std.fmt.allocPrint(a, "{{\"type\":\"max_turns_reached\",\"max_turns\":{d},\"turn_budget\":{d}}}", .{ reached_max, reached_budget }) catch null;
                    if (mt_ev) |s| {
                        defer a.free(s);
                        self.tel.pushEventLocked(s);
                    }
                    if (self.tel.latest_assistant_text.items.len == 0) {
                        Telemetry.appendBounded(a, &self.tel.latest_assistant_text, "[stopped: reached max_turns limit]", MAX_ASSISTANT_TEXT_BYTES);
                    }
                    if (!has_queued) self.tel.state = .idle;
                    self.tel.last_event_ms = std.Io.Timestamp.now(self.io, .real).toMilliseconds();
                    self.tel.pushEventLocked("{\"type\":\"agent_end\"}");
                    self.tel.mu.unlock(self.io);
                    self.mailbox_mu.unlock(self.io);
                    if (!has_queued) {
                        self.tel.appendLog(.{
                            .turn = self.current_turn,
                            .category = .lifecycle,
                            .kind = "idle",
                            .summary = "worker idle (max_turns reached)",
                        });
                    }
                    self.tel.cv.broadcast(self.io);
                    break :burst;
                }
                burst_turns += 1;
                const turn_start_ms = std.Io.Timestamp.now(self.io, .awake).toMilliseconds();

                self.tel.mu.lockUncancelable(self.io);
                self.tel.turns += 1;
                self.tel.burst_turns = burst_turns;
                const turn_no = self.tel.turns;
                const cur_budget = self.tel.turn_budget;
                self.tel.thinking_chars = 0;
                self.tel.clearLiveThinkingLocked();
                self.tel.stream_text_buf.clearRetainingCapacity();
                self.tel.last_event_ms = std.Io.Timestamp.now(self.io, .real).toMilliseconds();
                const ts_ev = std.fmt.allocPrint(a, "{{\"type\":\"turn_start\",\"turn\":{d}}}", .{turn_no}) catch null;
                if (ts_ev) |s| {
                    defer a.free(s);
                    self.tel.pushEventLocked(s);
                }
                self.tel.mu.unlock(self.io);
                self.tel.cv.broadcast(self.io);

                self.current_turn = turn_no;
                {
                    var ts_buf: [64]u8 = undefined;
                    const ts_sum = std.fmt.bufPrint(&ts_buf, "turn {d} started", .{turn_no}) catch "turn started";
                    self.tel.appendLog(.{
                        .turn = turn_no,
                        .category = .lifecycle,
                        .kind = "turn_start",
                        .summary = ts_sum,
                    });
                }

                self.maybeInjectUnreadBoardNotice(&history);

                // Recalculate nudge state against live `cur_budget` so a top-up gives a fresh 80% notice.
                if (nudged and shouldResetNudge(burst_turns, cur_budget)) {
                    nudged = false;
                }
                // One-shot soft wrap-up nudge at ~80% of the active burst budget.
                if (!nudged) if (nudgeTurnFor(cur_budget)) |at| {
                    if (burst_turns >= at) {
                        nudged = true;
                        const turns_left = cur_budget -| burst_turns;
                        if (buildWrapUpNudge(a, cur_budget, turns_left)) |nudge_text| {
                            history.append(a, .{ .user = nudge_text }) catch a.free(nudge_text);
                        } else |_| {}
                        self.tel.appendLog(.{
                            .turn = turn_no,
                            .category = .lifecycle,
                            .kind = "wrap_up_nudge",
                            .summary = "soft wrap-up nudge injected (80% of max_turns)",
                        });
                        self.tel.mu.lockUncancelable(self.io);
                        self.tel.pushEventLocked("{\"type\":\"wrap_up_nudge\"}");
                        self.tel.mu.unlock(self.io);
                    }
                };

                const req_body = buildChatRequestJson(
                    a,
                    self.model,
                    self.worker_id,
                    self.thinking,
                    self.allow,
                    history.items,
                    self.sampling,
                ) catch |err| {
                    self.settleError("failed to serialize chat request", err);
                    break;
                };
                defer a.free(req_body);

                var acc: SseTurnAcc = .{
                    .allocator = a,
                    .io = self.io,
                    .tel = self.tel,
                    .turn_no = turn_no,
                    .cancel_slot = &self.turn_cancel,
                };
                defer acc.deinit();

                const sse_res = mcp_http.postSseStream(
                    a,
                    self.io,
                    self.sushi_url,
                    "/v1/chat/completions",
                    self.api_key,
                    req_body,
                    &self.turn_cancel,
                    &acc,
                    SseTurnAcc.onLine,
                    .{},
                ) catch |err| {
                    const thinking_len = acc.thinking.items.len;
                    acc.flushThinking();
                    if (err == error.Cancelled) {
                        if (self.isTerminating()) break :outer;
                        if (acc.watchdog_tripped and !self.isAbortedOrTerminating()) {
                            self.turn_cancel.reset(self.io);
                            // Re-check terminate/abort in case an external signal raced with `turn_cancel.reset`.
                            if (self.isTerminating()) break :outer;
                            if (self.isAbortedOrTerminating()) {
                                self.settleAborted();
                                break;
                            }
                            const will_recover = watchdog_recoveries < MAX_WATCHDOG_RECOVERIES;
                            // Runaway-thinking watchdog tripped: log telemetry, then inject a one-shot
                            // recovery prompt (or settle cleanly if recovery budget is exhausted).
                            self.noteWatchdogTrip(turn_no, acc.watchdog_reason, thinking_len, will_recover);
                            if (will_recover) {
                                watchdog_recoveries += 1;
                                const rec = a.dupe(u8, WATCHDOG_RECOVERY_MSG) catch |dupe_err| {
                                    self.settleError("failed to allocate watchdog recovery prompt", dupe_err);
                                    break;
                                };
                                history.append(a, .{ .user = rec }) catch a.free(rec);
                                continue :burst;
                            }
                            self.settleWatchdogExhausted(turn_no);
                            break;
                        }
                        self.settleAborted();
                        break;
                    }
                    self.settleError("chat completion stream failed", err);
                    break;
                };
                defer sse_res.deinit(a);

                // Flush any remaining thinking text before usage/assistant/error handling.
                acc.flushThinking();

                if (sse_res.status < 200 or sse_res.status >= 300) {
                    const detail = sse_res.error_body orelse "";
                    const msg = std.fmt.allocPrint(a, "HTTP {d}: {s}", .{
                        sse_res.status,
                        truncateUtf8(detail, 512),
                    }) catch null;
                    defer if (msg) |m| a.free(m);
                    self.settleErrorMessage(msg orelse "HTTP error from /v1/chat/completions");
                    break;
                }

                // Commit turn token usage telemetry & log `usage` + `assistant` entries.
                const llm_elapsed_ms = @max(@as(i64, 0), std.Io.Timestamp.now(self.io, .awake).toMilliseconds() - turn_start_ms);
                self.tel.mu.lockUncancelable(self.io);
                self.tel.prompt_tokens += acc.prompt_tokens;
                self.tel.completion_tokens += acc.completion_tokens;
                self.tel.cached_tokens += acc.cached_tokens;
                self.tel.last_event_ms = std.Io.Timestamp.now(self.io, .real).toMilliseconds();
                self.tel.mu.unlock(self.io);

                {
                    const finish_label: []const u8 = if (acc.finish_reason.items.len > 0)
                        acc.finish_reason.items
                    else if (acc.tool_calls.items.len > 0)
                        "tool_calls"
                    else
                        "stop";
                    const pct: f64 = if (acc.prompt_tokens > 0)
                        @as(f64, @floatFromInt(acc.cached_tokens)) * 100.0 / @as(f64, @floatFromInt(acc.prompt_tokens))
                    else
                        0.0;
                    const usage_sum = std.fmt.allocPrint(
                        a,
                        "ptok={d} ctok={d} cached={d} ({d:.1}%) finish={s}",
                        .{ acc.prompt_tokens, acc.completion_tokens, acc.cached_tokens, pct, finish_label },
                    ) catch null;
                    defer if (usage_sum) |s| a.free(s);
                    self.tel.appendLog(.{
                        .turn = turn_no,
                        .category = .usage,
                        .kind = "usage",
                        .duration_ms = llm_elapsed_ms,
                        .summary = usage_sum orelse "usage",
                    });
                }

                if (acc.content.items.len > 0) {
                    const asst_sum = worker_log.makeCompactSummary(a, acc.content.items, worker_log.MAX_SUMMARY_BYTES) catch null;
                    defer if (asst_sum) |s| a.free(s);
                    self.tel.appendLog(.{
                        .turn = turn_no,
                        .category = .assistant,
                        .kind = "assistant",
                        .summary = asst_sum orelse worker_log.truncateUtf8(acc.content.items, worker_log.MAX_SUMMARY_BYTES),
                        .text = acc.content.items,
                    });
                }

                // If generation hit max_tokens (`finish_reason == "length"`) mid-tool-call, do NOT execute truncated tool calls.
                if (std.mem.eql(u8, acc.finish_reason.items, "length") and acc.tool_calls.items.len > 0) {
                    self.settleErrorMessage("generation truncated (finish_reason=length) before tool call completed");
                    break;
                }

                // Materialize tool calls (dropping empty slots if any); fail the turn on any OOM
                // rather than silently truncating the batch or settling to empty `.idle`.
                const owned_calls = materializeToolCalls(a, acc.tool_calls.items, turn_no) catch {
                    self.settleErrorMessage("out of memory recording tool calls");
                    break;
                };

                const asst_content: ?[]u8 = if (acc.content.items.len > 0)
                    a.dupe(u8, acc.content.items) catch null
                else if (owned_calls.len == 0)
                    a.dupe(u8, "") catch null
                else
                    null;

                history.append(a, .{ .assistant = .{
                    .content = asst_content,
                    .tool_calls = owned_calls,
                } }) catch {
                    if (asst_content) |c| a.free(c);
                    for (owned_calls) |tc| tc.deinit(a);
                    a.free(owned_calls);
                    self.settleErrorMessage("out of memory appending assistant message");
                    break;
                };

                if (owned_calls.len > 0) {
                    // Execute each tool call in order (without holding `tel.mu` or `mailbox_mu`!).
                    const asst_idx = history.items.len - 1;
                    const saved_calls = history.items[asst_idx].assistant.tool_calls;
                    var aborted_mid_batch = false;
                    // Set when a `tool_call_id`/body dupe or history append hits OOM: the assistant message
                    // already carries this `tool_call_id`, so we must settle the turn instead of silently
                    // leaving an unmatched tool call in history.
                    var history_oom = false;
                    for (saved_calls) |tc| {
                        if (self.isAbortedOrTerminating()) {
                            aborted_mid_batch = true;
                            // Maintain valid OpenAI tool_call_id pairing in history.
                            const id_c = a.dupe(u8, tc.id) catch {
                                history_oom = true;
                                break;
                            };
                            const body_c = a.dupe(u8, "error: aborted") catch {
                                a.free(id_c);
                                history_oom = true;
                                break;
                            };
                            history.append(a, .{ .tool = .{ .tool_call_id = id_c, .content = body_c } }) catch {
                                a.free(id_c);
                                a.free(body_c);
                                history_oom = true;
                                break;
                            };
                            continue;
                        }

                        const args_summary = worker_log.formatToolArgsSummary(a, tc.name, tc.arguments) catch null;
                        defer if (args_summary) |s| a.free(s);

                        // Reset `thinking_chars` on `tool_execution_start` (per #109 UI pill fix).
                        self.tel.mu.lockUncancelable(self.io);
                        self.tel.tool_calls += 1;
                        self.tel.thinking_chars = 0;
                        self.tel.clearLiveThinkingLocked();
                        self.tel.stream_text_buf.clearRetainingCapacity();
                        self.tel.setActiveToolWithArgsLocked(tc.name, args_summary);
                        self.tel.last_event_ms = std.Io.Timestamp.now(self.io, .real).toMilliseconds();
                        const start_ev = std.fmt.allocPrint(a, "{{\"type\":\"tool_execution_start\",\"tool\":{f}}}", .{
                            json_text.Str{ .s = truncateUtf8(tc.name, MAX_EVENT_FIELD_BYTES) },
                        }) catch null;
                        if (start_ev) |s| {
                            defer a.free(s);
                            self.tel.pushEventLocked(s);
                        }
                        self.tel.mu.unlock(self.io);
                        self.tel.cv.broadcast(self.io);

                        self.tel.appendLog(.{
                            .turn = turn_no,
                            .category = .tool,
                            .kind = "tool_start",
                            .tool = tc.name,
                            .summary = args_summary,
                            .text = tc.arguments,
                        });

                        const tool_t0 = std.Io.Timestamp.now(self.io, .awake).toMilliseconds();
                        const exec_res: ToolExecResult = self.dispatchTool(tc.name, tc.arguments) catch |err| blk: {
                            const err_out = std.fmt.allocPrint(a, "error: tool '{s}' failed: {s}", .{ tc.name, @errorName(err) }) catch
                                a.dupe(u8, "error: tool failed") catch {
                                self.tel.mu.lockUncancelable(self.io);
                                self.tel.setActiveToolLocked(null);
                                self.tel.mu.unlock(self.io);
                                history_oom = true;
                                break;
                            };
                            break :blk .{ .output = err_out, .is_error = true };
                        };
                        const tool_dur_ms = @max(@as(i64, 0), std.Io.Timestamp.now(self.io, .awake).toMilliseconds() - tool_t0);

                        self.tel.mu.lockUncancelable(self.io);
                        self.tel.setActiveToolLocked(null);
                        self.tel.last_event_ms = std.Io.Timestamp.now(self.io, .real).toMilliseconds();
                        const end_ev = std.fmt.allocPrint(a, "{{\"type\":\"tool_execution_end\",\"tool\":{f},\"isError\":{s}}}", .{
                            json_text.Str{ .s = truncateUtf8(tc.name, MAX_EVENT_FIELD_BYTES) },
                            if (exec_res.is_error) "true" else "false",
                        }) catch null;
                        if (end_ev) |s| {
                            defer a.free(s);
                            self.tel.pushEventLocked(s);
                        }
                        self.tel.mu.unlock(self.io);
                        self.tel.cv.broadcast(self.io);

                        self.tel.appendLog(.{
                            .turn = turn_no,
                            .category = .tool,
                            .kind = "tool_end",
                            .tool = tc.name,
                            .is_error = exec_res.is_error,
                            .duration_ms = tool_dur_ms,
                            .summary = worker_log.firstLinePreview(exec_res.output, worker_log.MAX_SUMMARY_BYTES),
                            .text = exec_res.output,
                        });

                        const id_c = a.dupe(u8, tc.id) catch {
                            a.free(exec_res.output);
                            history_oom = true;
                            break;
                        };
                        history.append(a, .{ .tool = .{ .tool_call_id = id_c, .content = exec_res.output } }) catch {
                            a.free(id_c);
                            a.free(exec_res.output);
                            history_oom = true;
                            break;
                        };
                    }

                    if (history_oom) {
                        rollbackHistoryTo(a, &history, asst_idx);
                        self.settleErrorMessage("out of memory recording tool result");
                        break;
                    }

                    const tool_turn_dur_ms = @max(@as(i64, 0), std.Io.Timestamp.now(self.io, .awake).toMilliseconds() - turn_start_ms);
                    self.tel.mu.lockUncancelable(self.io);
                    self.tel.thinking_chars = 0;
                    self.tel.clearLiveThinkingLocked();
                    self.tel.stream_text_buf.clearRetainingCapacity();
                    self.tel.pushEventLocked("{\"type\":\"turn_end\"}");
                    self.tel.mu.unlock(self.io);
                    {
                        var te_buf: [64]u8 = undefined;
                        const te_sum = std.fmt.bufPrint(&te_buf, "turn {d} ended", .{turn_no}) catch "turn ended";
                        self.tel.appendLog(.{
                            .turn = turn_no,
                            .category = .lifecycle,
                            .kind = "turn_end",
                            .duration_ms = tool_turn_dur_ms,
                            .summary = te_sum,
                        });
                    }

                    if (self.isTerminating()) break :outer;
                    if (aborted_mid_batch or self.isAbortedOrTerminating()) {
                        self.settleAborted();
                        break;
                    }

                    // Check for live steering messages right after each tool batch, checking
                    // `abort_requested` atomically under `mailbox_mu` so an abort breaks to `outer:`
                    // and resets `turn_cancel` / `abort_pipe` before popping any newly queued message.
                    var steered_any = false;
                    while (true) {
                        self.mailbox_mu.lockUncancelable(self.io);
                        if (self.terminating) {
                            self.mailbox_mu.unlock(self.io);
                            break :outer;
                        }
                        if (self.abort_requested) {
                            self.mailbox_mu.unlock(self.io);
                            self.settleAborted();
                            break :burst;
                        }
                        _ = self.pruneStaleBoardMailboxLocked();
                        // If we are already on the final extended turn (`burst_turns >= max_turns + STEER_TURN_EXTENSION`),
                        // leave pending steers queued so the outer loop runs a fresh burst on them instead of
                        // consuming & marking them delivered right before `burst:` exits to `max_turns_reached`.
                        self.tel.mu.lockUncancelable(self.io);
                        const max_steer_budget = @max(self.tel.turn_budget, extendTurnBudget(self.tel.turn_budget, self.tel.max_turns));
                        self.tel.mu.unlock(self.io);
                        if (self.steer_queue.items.len == 0 or burst_turns >= max_steer_budget) {
                            self.mailbox_mu.unlock(self.io);
                            break;
                        }
                        const steer_item = self.steer_queue.orderedRemove(0);
                        self.mailbox_mu.unlock(self.io);
                        steered_any = true;
                        if (steer_item.board_seq) |bs| self.recordDeliveredBoardSeq(bs, steer_item.board_clear_gen);
                        history.append(a, .{ .user = steer_item.text }) catch a.free(steer_item.text);
                    }
                    if (steered_any) {
                        self.tel.mu.lockUncancelable(self.io);
                        self.tel.turn_budget = @max(self.tel.turn_budget, extendTurnBudget(self.tel.turn_budget, self.tel.max_turns));
                        self.tel.mu.unlock(self.io);
                        self.tel.cv.broadcast(self.io);
                    }
                    continue;
                }

                // Assistant completed without tool calls: finalize assistant text & reset thinking_chars (per #109).
                const final_turn_dur_ms = @max(@as(i64, 0), std.Io.Timestamp.now(self.io, .awake).toMilliseconds() - turn_start_ms);
                self.tel.mu.lockUncancelable(self.io);
                self.tel.thinking_chars = 0;
                self.tel.clearLiveThinkingLocked();
                self.tel.latest_assistant_text.clearRetainingCapacity();
                Telemetry.appendBounded(a, &self.tel.latest_assistant_text, acc.content.items, MAX_ASSISTANT_TEXT_BYTES);
                self.tel.stream_text_buf.clearRetainingCapacity();
                self.tel.setActiveToolLocked(null);
                self.tel.pushEventLocked("{\"type\":\"turn_end\"}");
                self.tel.last_event_ms = std.Io.Timestamp.now(self.io, .real).toMilliseconds();
                self.tel.mu.unlock(self.io);
                {
                    var te_buf: [64]u8 = undefined;
                    const te_sum = std.fmt.bufPrint(&te_buf, "turn {d} ended", .{turn_no}) catch "turn ended";
                    self.tel.appendLog(.{
                        .turn = turn_no,
                        .category = .lifecycle,
                        .kind = "turn_end",
                        .duration_ms = final_turn_dur_ms,
                        .summary = te_sum,
                    });
                }

                if (self.isTerminating()) break :outer;
                if (self.isAbortedOrTerminating()) {
                    self.settleAborted();
                    break;
                }

                // Check for pending steers or follow-ups atomically with transitioning to `.idle`.
                self.mailbox_mu.lockUncancelable(self.io);
                if (self.terminating) {
                    self.mailbox_mu.unlock(self.io);
                    break :outer;
                }
                if (self.abort_requested) {
                    self.mailbox_mu.unlock(self.io);
                    self.settleAborted();
                    break :burst;
                }
                // Prune board mentions already read past BEFORE deciding to wake again, so a stale
                // `follow_up` cannot re-wake the worker after it posts `[DONE]`.
                _ = self.pruneStaleBoardMailboxLocked();
                if (self.steer_queue.items.len > 0) {
                    self.tel.mu.lockUncancelable(self.io);
                    const next_budget = @max(self.tel.turn_budget, extendTurnBudget(self.tel.turn_budget, self.tel.max_turns));
                    const can_continue = burst_turns < next_budget;
                    if (can_continue) self.tel.turn_budget = next_budget;
                    self.tel.mu.unlock(self.io);
                    if (can_continue) {
                        const sm = self.steer_queue.orderedRemove(0);
                        self.mailbox_mu.unlock(self.io);
                        if (sm.board_seq) |bs| self.recordDeliveredBoardSeq(bs, sm.board_clear_gen);
                        history.append(a, .{ .user = sm.text }) catch a.free(sm.text);
                        // A steer extends the budget by a small bounded amount instead of resetting it,
                        // so routine board steers can never loop a worker past `max_turns` indefinitely.
                        self.tel.cv.broadcast(self.io);
                        continue;
                    }
                    // Already on the final extended turn: leave the steer queued so `max_turns_reached`
                    // sees `has_queued == true` and the outer loop runs a fresh burst on it.
                    self.mailbox_mu.unlock(self.io);
                    continue;
                }
                if (self.follow_up_queue.items.len > 0) {
                    const fm = self.follow_up_queue.orderedRemove(0);
                    self.tel.mu.lockUncancelable(self.io);
                    self.tel.burst_turns = 0;
                    self.tel.turn_budget = self.max_turns;
                    self.tel.max_turns = self.max_turns;
                    self.tel.mu.unlock(self.io);
                    self.mailbox_mu.unlock(self.io);
                    if (fm.board_seq) |bs| self.recordDeliveredBoardSeq(bs, fm.board_clear_gen);
                    history.append(a, .{ .user = fm.text }) catch a.free(fm.text);
                    burst_turns = 0;
                    nudged = false;
                    watchdog_recoveries = 0;
                    self.tel.cv.broadcast(self.io);
                    continue;
                }
                self.tel.mu.lockUncancelable(self.io);
                self.tel.state = .idle;
                self.tel.last_event_ms = std.Io.Timestamp.now(self.io, .real).toMilliseconds();
                self.tel.pushEventLocked("{\"type\":\"agent_end\"}");
                self.tel.mu.unlock(self.io);
                self.mailbox_mu.unlock(self.io);
                self.tel.appendLog(.{
                    .turn = turn_no,
                    .category = .lifecycle,
                    .kind = "idle",
                    .summary = "worker idle",
                });
                self.tel.cv.broadcast(self.io);
                break;
            }
        }

        // Clean worker exit.
        self.tel.mu.lockUncancelable(self.io);
        self.tel.thinking_chars = 0;
        self.tel.clearLiveThinkingLocked();
        self.tel.stream_text_buf.clearRetainingCapacity();
        self.tel.setActiveToolLocked(null);
        self.tel.exit_code = 0;
        self.tel.state = .exited;
        self.tel.last_event_ms = std.Io.Timestamp.now(self.io, .real).toMilliseconds();
        self.tel.pushEventLocked("{\"type\":\"exited\",\"exit_code\":0}");
        self.tel.mu.unlock(self.io);
        self.tel.appendLog(.{
            .turn = self.current_turn,
            .category = .lifecycle,
            .kind = "exit",
            .summary = "exited (code=0)",
        });
        self.tel.cv.broadcast(self.io);
    }

    /// Records watchdog telemetry (log entry + recent event) for a tripped thinking watchdog.
    fn noteWatchdogTrip(self: *NativeWorker, turn_no: u64, reason: []const u8, thinking_len: usize, will_recover: bool) void {
        const a = self.allocator;
        const sum = std.fmt.allocPrint(a, "thinking watchdog tripped ({s}, {d} thinking chars)", .{ reason, thinking_len }) catch null;
        defer if (sum) |s| a.free(s);
        self.tel.appendLog(.{
            .turn = turn_no,
            .category = .thinking,
            .kind = "watchdog",
            .summary = sum orelse "thinking watchdog tripped",
        });
        if (!will_recover) return;
        self.tel.mu.lockUncancelable(self.io);
        self.tel.thinking_chars = 0;
        self.tel.clearLiveThinkingLocked();
        self.tel.stream_text_buf.clearRetainingCapacity();
        self.tel.pushEventLocked("{\"type\":\"thinking_watchdog\",\"action\":\"recover\"}");
        self.tel.last_event_ms = std.Io.Timestamp.now(self.io, .real).toMilliseconds();
        self.tel.mu.unlock(self.io);
        self.tel.cv.broadcast(self.io);
    }

    /// Settles cleanly after `MAX_WATCHDOG_RECOVERIES` watchdog trips in a single burst.
    fn settleWatchdogExhausted(self: *NativeWorker, turn_no: u64) void {
        self.mailbox_mu.lockUncancelable(self.io);
        _ = self.pruneStaleBoardMailboxLocked();
        const has_queued = self.steer_queue.items.len > 0 or self.follow_up_queue.items.len > 0;
        self.tel.mu.lockUncancelable(self.io);
        self.tel.thinking_chars = 0;
        self.tel.clearLiveThinkingLocked();
        self.tel.setActiveToolLocked(null);
        self.tel.stream_text_buf.clearRetainingCapacity();
        if (self.tel.latest_assistant_text.items.len == 0) {
            Telemetry.appendBounded(self.allocator, &self.tel.latest_assistant_text, "[stopped: thinking watchdog tripped repeatedly]", MAX_ASSISTANT_TEXT_BYTES);
        }
        self.tel.pushEventLocked("{\"type\":\"thinking_watchdog\",\"action\":\"settled\"}");
        if (!has_queued) self.tel.state = .idle;
        self.tel.last_event_ms = std.Io.Timestamp.now(self.io, .real).toMilliseconds();
        self.tel.pushEventLocked("{\"type\":\"agent_end\"}");
        self.tel.mu.unlock(self.io);
        self.mailbox_mu.unlock(self.io);
        self.tel.appendLog(.{
            .turn = turn_no,
            .category = .lifecycle,
            .kind = "watchdog_settled",
            .summary = "worker settled after repeated thinking watchdog trips",
        });
        self.tel.cv.broadcast(self.io);
    }

    fn settleAborted(self: *NativeWorker) void {
        self.mailbox_mu.lockUncancelable(self.io);
        self.abort_requested = false;
        _ = self.pruneStaleBoardMailboxLocked();
        const has_queued = self.steer_queue.items.len > 0 or self.follow_up_queue.items.len > 0;
        self.tel.mu.lockUncancelable(self.io);
        const turn_snap = self.tel.turns;
        self.tel.thinking_chars = 0;
        self.tel.clearLiveThinkingLocked();
        self.tel.aborted = true;
        self.tel.setActiveToolLocked(null);
        self.tel.stream_text_buf.clearRetainingCapacity();
        if (!has_queued) self.tel.state = .idle;
        self.tel.last_event_ms = std.Io.Timestamp.now(self.io, .real).toMilliseconds();
        self.tel.pushEventLocked("{\"type\":\"agent_settled\",\"aborted\":true}");
        self.tel.mu.unlock(self.io);
        self.mailbox_mu.unlock(self.io);
        self.tel.appendLog(.{
            .turn = turn_snap,
            .category = .lifecycle,
            .kind = "abort",
            .summary = "turn aborted",
        });
        self.tel.cv.broadcast(self.io);
    }

    fn settleError(self: *NativeWorker, prefix: []const u8, err: anyerror) void {
        const msg = std.fmt.allocPrint(self.allocator, "{s}: {s}", .{ prefix, @errorName(err) }) catch null;
        defer if (msg) |m| self.allocator.free(m);
        self.settleErrorMessage(msg orelse prefix);
    }

    fn settleErrorMessage(self: *NativeWorker, msg: []const u8) void {
        self.mailbox_mu.lockUncancelable(self.io);
        _ = self.pruneStaleBoardMailboxLocked();
        const has_queued = self.steer_queue.items.len > 0 or self.follow_up_queue.items.len > 0;
        self.tel.mu.lockUncancelable(self.io);
        const turn_snap = self.tel.turns;
        self.tel.thinking_chars = 0;
        self.tel.clearLiveThinkingLocked();
        self.tel.stream_text_buf.clearRetainingCapacity();
        self.tel.setActiveToolLocked(null);
        self.tel.setLastErrorLocked(msg);
        self.tel.run_had_error = true;
        if (!has_queued) self.tel.state = .@"error";
        self.tel.last_event_ms = std.Io.Timestamp.now(self.io, .real).toMilliseconds();
        const ev = std.fmt.allocPrint(self.allocator, "{{\"type\":\"error\",\"detail\":{f}}}", .{
            json_text.Str{ .s = truncateUtf8(msg, MAX_EVENT_FIELD_BYTES) },
        }) catch null;
        if (ev) |s| {
            defer self.allocator.free(s);
            self.tel.pushEventLocked(s);
        }
        self.tel.mu.unlock(self.io);
        self.mailbox_mu.unlock(self.io);
        self.tel.appendLog(.{
            .turn = turn_snap,
            .category = .lifecycle,
            .kind = "error",
            .is_error = true,
            .summary = msg,
            .text = msg,
        });
        self.tel.cv.broadcast(self.io);
    }
};

// ── Host Unit Tests ─────────────────────────────────────────────────────

fn waitTelNotRunning(tel: *Telemetry, io: std.Io, timeout_ms: u64) WorkerState {
    const deadline_ns = std.Io.Timestamp.now(io, .awake).toNanoseconds() +
        @as(i96, @intCast(timeout_ms)) * std.time.ns_per_ms;
    tel.mu.lockUncancelable(io);
    defer tel.mu.unlock(io);
    while (tel.state == .running) {
        const now_ns = std.Io.Timestamp.now(io, .awake).toNanoseconds();
        if (now_ns >= deadline_ns) break;
        const rem_ns = deadline_ns - now_ns;
        const rem_ms: i64 = @intCast(@max(@as(i96, 1), @divTrunc(rem_ns + std.time.ns_per_ms - 1, std.time.ns_per_ms)));
        tel.cv.waitTimeout(io, &tel.mu, .{
            .duration = .{ .raw = .fromMilliseconds(rem_ms), .clock = .awake },
        }) catch {};
    }
    return tel.state;
}

test "mcp_native_worker: max_turns default 96, nudge math, thinking-loop watchdog detectors" {
    const a = std.testing.allocator;

    // 1. Defaults & bounds.
    try std.testing.expectEqual(@as(u64, 96), MAX_TURNS_PER_BURST);
    try std.testing.expectEqual(@as(u64, 256), MAX_TURNS_LIMIT);
    {
        const cfg: SpawnConfig = .{
            .worker_id = "w",
            .worker_name = "n",
            .cwd = ".",
            .model = "m",
            .sushi_url = "http://127.0.0.1:1",
            .initial_prompt = "p",
        };
        try std.testing.expectEqual(@as(u64, 96), cfg.max_turns);
    }

    // 2. 80% soft wrap-up nudge math.
    try std.testing.expectEqual(@as(?u64, null), nudgeTurnFor(4));
    try std.testing.expectEqual(@as(?u64, 4), nudgeTurnFor(5));
    try std.testing.expectEqual(@as(?u64, 76), nudgeTurnFor(96));
    try std.testing.expectEqual(@as(?u64, 8), nudgeTurnFor(10));
    try std.testing.expectEqual(@as(?u64, 204), nudgeTurnFor(256));

    // 3. Wrap-up nudge text mentions the remaining budget & board summary.
    {
        const txt = try buildWrapUpNudge(a, 96, 20);
        defer a.free(txt);
        try std.testing.expect(std.mem.indexOf(u8, txt, "76 of 96 turns") != null);
        try std.testing.expect(std.mem.indexOf(u8, txt, "~20 left") != null);
        try std.testing.expect(std.mem.indexOf(u8, txt, "board") != null);
    }

    // 4. Repetitive tail loop detector: a synthetic 24-byte window repeated 6 times trips it.
    {
        var buf: [THINKING_LOOP_MIN_WINDOW * THINKING_LOOP_REPEATS]u8 = undefined;
        const win = "the same thought again!!"; // exactly 24 bytes
        try std.testing.expectEqual(THINKING_LOOP_MIN_WINDOW, win.len);
        var i: usize = 0;
        while (i < THINKING_LOOP_REPEATS) : (i += 1) {
            @memcpy(buf[i * win.len ..][0..win.len], win);
        }
        try std.testing.expectEqual(@as(?usize, 24), detectThinkingLoop(&buf));
        // Five repeats are not enough.
        try std.testing.expectEqual(@as(?usize, null), detectThinkingLoop(buf[0 .. win.len * 5]));
    }

    // 5. Counting loop detector on a synthetic `m=856, m=857, ...` tail.
    {
        var list: std.ArrayList(u8) = .empty;
        defer list.deinit(a);
        var n: u64 = 856;
        while (n < 856 + THINKING_LOOP_REPEATS + 2) : (n += 1) {
            try list.print(a, "m={d}, ", .{n});
        }
        try std.testing.expect(detectCountingLoop(list.items));
        // Normal prose with a couple of counters must NOT trip.
        try std.testing.expect(!detectCountingLoop("checked m=12 and m=13 then moved on"));
        try std.testing.expect(!detectCountingLoop(""));
        // Identifiers ending in `m=` (`item=`, `num=`, `param=`, `_m=`) must NOT false-positive.
        try std.testing.expect(!detectCountingLoop("item=1, item=2, item=3, item=4, item=5, item=6, item=7"));
        try std.testing.expect(!detectCountingLoop("num=1, num=2, num=3, num=4, num=5, num=6, num=7"));
        try std.testing.expect(!detectCountingLoop("param=1, param=2, param=3, param=4, param=5, param=6, param=7"));
        try std.testing.expect(!detectCountingLoop("_m=1, _m=2, _m=3, _m=4, _m=5, _m=6, _m=7"));
    }

    // 6. Normal prose never trips the repetition detector.
    {
        const prose = "I inspected the worker loop, then fixed the steer reset and added the nudge.";
        try std.testing.expectEqual(@as(?usize, null), detectThinkingLoop(prose));
        try std.testing.expect(!detectCountingLoop(prose));
    }

    // 7. Thinking length cap constant.
    try std.testing.expectEqual(@as(usize, 24 * 1024), MAX_THINKING_CHARS_PER_TURN);
    try std.testing.expectEqual(@as(u8, 2), MAX_WATCHDOG_RECOVERIES);

    // 8. Steer grants only a bounded extension (never an unbounded reset).
    try std.testing.expectEqual(@as(u64, 96 + STEER_TURN_EXTENSION), extendTurnBudget(96, 96));
    try std.testing.expectEqual(@as(u64, 96 + STEER_TURN_EXTENSION), extendTurnBudget(96 + STEER_TURN_EXTENSION, 96));
    try std.testing.expectEqual(@as(u64, 20), extendTurnBudget(12, 12));
}

test "mcp_native_worker: security confinement allows .github/ and blocks .., symlink escapes, secrets, and symlink writes" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_real = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_real);

    var outside_tmp = std.testing.tmpDir(.{});
    defer outside_tmp.cleanup();
    const outside_real = try outside_tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(outside_real);

    // Create allowed files including `.github/workflows/ci.yml` and `.gitignore`.
    try tmp.dir.createDirPath(io, ".github/workflows");
    const ci_path = try std.fs.path.join(a, &.{ root_real, ".github", "workflows", "ci.yml" });
    defer a.free(ci_path);
    try mcp_http.writeFileAtomic(a, io, ci_path, "name: CI\n");

    const gi_path = try std.fs.path.join(a, &.{ root_real, ".gitignore" });
    defer a.free(gi_path);
    try mcp_http.writeFileAtomic(a, io, gi_path, ".zig-cache/\n");

    // Create secret files/dirs inside workspace.
    const env_path = try std.fs.path.join(a, &.{ root_real, ".env" });
    defer a.free(env_path);
    try mcp_http.writeFileAtomic(a, io, env_path, "SECRET=1\n");

    const env_local = try std.fs.path.join(a, &.{ root_real, ".env.local" });
    defer a.free(env_local);
    try mcp_http.writeFileAtomic(a, io, env_local, "SECRET=2\n");

    const ssh_key = try std.fs.path.join(a, &.{ root_real, ".ssh", "id_rsa" });
    defer a.free(ssh_key);
    try mcp_http.writeFileAtomic(a, io, ssh_key, "KEY\n");

    const outside_file = try std.fs.path.join(a, &.{ outside_real, "secret.txt" });
    defer a.free(outside_file);
    try mcp_http.writeFileAtomic(a, io, outside_file, "outside\n");

    // Create symlink escaping outside workspace + dangling symlink + inside symlink.
    const esc_link = try std.fs.path.join(a, &.{ root_real, "esc_link.txt" });
    defer a.free(esc_link);
    {
        const target_z = try a.dupeSentinel(u8, outside_file, 0);
        defer a.free(target_z);
        const link_z = try a.dupeSentinel(u8, esc_link, 0);
        defer a.free(link_z);
        try std.testing.expectEqual(@as(c_int, 0), std.c.symlink(target_z.ptr, link_z.ptr));
    }

    const dangling_link = try std.fs.path.join(a, &.{ root_real, "dangling.txt" });
    defer a.free(dangling_link);
    {
        const target = try std.fs.path.join(a, &.{ outside_real, "does_not_exist.txt" });
        defer a.free(target);
        const target_z = try a.dupeSentinel(u8, target, 0);
        defer a.free(target_z);
        const link_z = try a.dupeSentinel(u8, dangling_link, 0);
        defer a.free(link_z);
        try std.testing.expectEqual(@as(c_int, 0), std.c.symlink(target_z.ptr, link_z.ptr));
    }

    const inside_link = try std.fs.path.join(a, &.{ root_real, "inside_link.yml" });
    defer a.free(inside_link);
    {
        const target_z = try a.dupeSentinel(u8, ci_path, 0);
        defer a.free(target_z);
        const link_z = try a.dupeSentinel(u8, inside_link, 0);
        defer a.free(link_z);
        try std.testing.expectEqual(@as(c_int, 0), std.c.symlink(target_z.ptr, link_z.ptr));
    }

    // 1. Non-secret repo dotfiles are allowed for read and write.
    switch (try confineCodingPath(a, io, root_real, ".github/workflows/ci.yml")) {
        .ok => |p| a.free(p),
        .refused => return error.TestUnexpectedResult,
    }
    switch (try confineCodingWriteTarget(a, io, root_real, ".github/workflows/new.yml")) {
        .ok => |p| a.free(p),
        .refused => return error.TestUnexpectedResult,
    }
    switch (try confineCodingPath(a, io, root_real, ".gitignore")) {
        .ok => |p| a.free(p),
        .refused => return error.TestUnexpectedResult,
    }

    // 2. Traversal, outside absolute paths, secrets, and escaping symlinks are refused for reads.
    for ([_][]const u8{
        "../outside",
        outside_file,
        ".env",
        ".env.local",
        ".ssh/id_rsa",
        "esc_link.txt",
        "dangling.txt",
    }) |bad| {
        switch (try confineCodingPath(a, io, root_real, bad)) {
            .ok => |p| {
                a.free(p);
                return error.TestUnexpectedResult;
            },
            .refused => {},
        }
    }

    // 3. Writes also refuse traversal, secrets, existing symlinks (even internal), and dangling symlinks.
    for ([_][]const u8{
        "../escape.txt",
        outside_file,
        ".env",
        ".ssh/config",
        "certs/server.key",
        "esc_link.txt",
        "dangling.txt",
        "inside_link.yml",
        ".github/workflows",
    }) |bad| {
        switch (try confineCodingWriteTarget(a, io, root_real, bad)) {
            .ok => |p| {
                a.free(p);
                return error.TestUnexpectedResult;
            },
            .refused => {},
        }
    }
}

test "mcp_native_worker: bash timeout kills entire process group and bounds output with head+tail UTF-8 truncation" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_real = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_real);

    var tel: Telemetry = .{ .allocator = a, .io = io };
    defer tel.deinit();

    // Create a minimal NativeWorker (no thread started) to directly test `execBash`.
    var abort_pipe: [2]posix.fd_t = undefined;
    try std.testing.expectEqual(@as(c_int, 0), std.c.pipe(&abort_pipe));
    for (abort_pipe) |fd| {
        _ = std.c.fcntl(fd, std.c.F.SETFD, @as(c_int, std.c.FD_CLOEXEC));
        const cur_fl = std.c.fcntl(fd, std.c.F.GETFL, @as(c_int, 0));
        if (cur_fl >= 0) {
            const nonblock: c_int = @bitCast(posix.O{ .NONBLOCK = true });
            _ = std.c.fcntl(fd, std.c.F.SETFL, cur_fl | nonblock);
        }
    }
    var nw: NativeWorker = .{
        .allocator = a,
        .io = io,
        .tel = &tel,
        .worker_id = try a.dupe(u8, "w1"),
        .worker_name = try a.dupe(u8, "basher"),
        .cwd = try a.dupe(u8, root_real),
        .model = try a.dupe(u8, "mock"),
        .sushi_url = try a.dupe(u8, "http://127.0.0.1:1"),
        .api_key = null,
        .thinking = null,
        .system_prompt_text = try a.dupe(u8, "sys"),
        .allow = .{},
        .board_hooks = null,
        .max_turns = 8,
        .abort_pipe = abort_pipe,
    };
    defer {
        _ = std.c.close(nw.abort_pipe[0]);
        _ = std.c.close(nw.abort_pipe[1]);
        a.free(nw.worker_id);
        a.free(nw.worker_name);
        a.free(nw.cwd);
        a.free(nw.model);
        a.free(nw.sushi_url);
        a.free(nw.system_prompt_text);
    }

    // 1. Timeout kills both `/bin/sh` AND background grandchild `sleep 30` in its process group!
    {
        const pid_file = try std.fs.path.join(a, &.{ root_real, "grandchild.pid" });
        defer a.free(pid_file);
        const cmd = try std.fmt.allocPrint(a, "sleep 30 & echo $! > \"{s}\"; wait", .{pid_file});
        defer a.free(cmd);
        const args_json = try std.fmt.allocPrint(a, "{{\"command\":{f},\"timeout_ms\":1000}}", .{json_text.Str{ .s = cmd }});
        defer a.free(args_json);

        var parsed = try std.json.parseFromSlice(std.json.Value, a, args_json, .{});
        defer parsed.deinit();
        const res = try nw.execBash(parsed.value.object);
        defer a.free(res.output);
        try std.testing.expect(res.is_error);
        try std.testing.expect(std.mem.indexOf(u8, res.output, "[command timed out after 1000ms]") != null);

        const pid_text = try std.Io.Dir.cwd().readFileAlloc(io, pid_file, a, .limited(64));
        defer a.free(pid_text);
        const gc_pid = try std.fmt.parseInt(posix.pid_t, std.mem.trim(u8, pid_text, " \t\r\n"), 10);
        // Poll briefly for kernel to finish tearing down the SIGKILLed grandchild.
        var dead = false;
        for (0..30) |_| {
            const probe = std.c.kill(gc_pid, @fromBackingInt(@intCast(0)));
            if (probe != 0 and posix.errno(probe) == .SRCH) {
                dead = true;
                break;
            }
            std.Io.sleep(io, .fromMilliseconds(10), .awake) catch {};
        }
        try std.testing.expect(dead);
    }

    // 2. Output >24 KiB is bounded to 12 KiB head + truncation marker + 12 KiB tail (valid UTF-8).
    {
        var parsed = try std.json.parseFromSlice(
            std.json.Value,
            a,
            "{\"command\":\"python3 -c 'import sys; sys.stdout.write(\\\"HEAD-\\\" + (\\\"A\\\" * 15000) + (\\\"B\\\" * 15000) + \\\"-TAIL\\\")'\"}",
            .{},
        );
        defer parsed.deinit();
        const res = try nw.execBash(parsed.value.object);
        defer a.free(res.output);
        try std.testing.expect(!res.is_error);
        try std.testing.expect(std.mem.startsWith(u8, res.output, "exit_code: 0\nHEAD-"));
        try std.testing.expect(std.mem.indexOf(u8, res.output, "...[truncated ") != null);
        try std.testing.expect(std.mem.endsWith(u8, res.output, "-TAIL"));
        try std.testing.expect(res.output.len < 26 * 1024);
    }

    // 3. Environment forwards SUSHI_AGENT_NAME, SUSHI_URL and scrubs unset SUSHI_API_KEY.
    {
        var parsed = try std.json.parseFromSlice(
            std.json.Value,
            a,
            "{\"command\":\"printf '%s|%s|%s' \\\"$SUSHI_AGENT_NAME\\\" \\\"$SUSHI_URL\\\" \\\"${SUSHI_API_KEY:-UNSET}\\\"\"}",
            .{},
        );
        defer parsed.deinit();
        const res = try nw.execBash(parsed.value.object);
        defer a.free(res.output);
        try std.testing.expect(!res.is_error);
        try std.testing.expectEqualStrings("exit_code: 0\nbasher|http://127.0.0.1:1|UNSET", res.output);
    }

    // 4. Child closing stdout/stderr early (`exec >/dev/null 2>&1; sleep 30`) still respects timeout and kills process cleanly.
    {
        var parsed = try std.json.parseFromSlice(
            std.json.Value,
            a,
            "{\"command\":\"exec >/dev/null 2>&1; sleep 30\",\"timeout_ms\":1000}",
            .{},
        );
        defer parsed.deinit();
        const t0 = std.Io.Timestamp.now(io, .awake).toMilliseconds();
        const res = try nw.execBash(parsed.value.object);
        const elapsed = std.Io.Timestamp.now(io, .awake).toMilliseconds() - t0;
        defer a.free(res.output);
        try std.testing.expect(res.is_error);
        try std.testing.expect(std.mem.indexOf(u8, res.output, "[command timed out after 1000ms]") != null);
        try std.testing.expect(elapsed < 3_000);
    }

    // 5. HeadTailCapture with a 4-byte UTF-8 emoji straddling `BASH_HEAD_BYTES` produces 100% valid UTF-8.
    {
        var cap: HeadTailCapture = .{ .allocator = a };
        defer cap.deinit();
        // Place a 4-byte emoji `\xF0\x9F\x98\x80` starting at byte `BASH_HEAD_BYTES - 2` (2 bytes in head, 2 bytes in tail).
        const pad = try a.alloc(u8, BASH_HEAD_BYTES - 2);
        defer a.free(pad);
        @memset(pad, 'x');
        cap.append(pad);
        cap.append("\xF0\x9F\x98\x80");
        const extra = try a.alloc(u8, BASH_TAIL_BYTES + 128);
        defer a.free(extra);
        @memset(extra, 'y');
        cap.append(extra);

        var out: std.ArrayList(u8) = .empty;
        defer out.deinit(a);
        try cap.formatInto(a, &out);
        try std.testing.expect(std.unicode.utf8ValidateSlice(out.items));
        try std.testing.expect(std.mem.indexOf(u8, out.items, "...[truncated ") != null);
    }
}

test "mcp_native_worker: multi-turn 5-tool SSE loop, telemetry, allowlist, steer, follow_up, and <500ms soft/hard abort" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_real = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_real);

    // Seed workspace file for `read_file` & `edit_file`.
    const sample_path = try std.fs.path.join(a, &.{ root_real, "hello.txt" });
    defer a.free(sample_path);
    try mcp_http.writeFileAtomic(a, io, sample_path, "line1\nreplace_me\nline3\n");

    // Loopback mock OpenAI SSE server scripting multi-turn tool calls, allowlist check, steer/follow_up, and slow stream abort.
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

    const MockOpenAi = struct {
        lfd: posix.socket_t,
        stop: std.atomic.Value(bool) = .init(false),
        turn_count: std.atomic.Value(u32) = .init(0),
        pause_stream: std.atomic.Value(bool) = .init(false),
        stream_paused_at_delta: std.atomic.Value(bool) = .init(false),
        release_pause: std.atomic.Value(bool) = .init(false),
        saw_disallowed_schema: std.atomic.Value(bool) = .init(false),
        saw_disallowed_tool_err: std.atomic.Value(bool) = .init(false),
        saw_steer_in_history: std.atomic.Value(bool) = .init(false),

        fn sendChunk(cfd: posix.socket_t, data: []const u8) void {
            var buf: [64]u8 = undefined;
            const hdr = std.fmt.bufPrint(&buf, "{x}\r\n", .{data.len}) catch return;
            _ = std.c.write(cfd, hdr.ptr, hdr.len);
            if (data.len > 0) _ = std.c.write(cfd, data.ptr, data.len);
            _ = std.c.write(cfd, "\r\n", 2);
        }

        fn sendSseHeaders(cfd: posix.socket_t) void {
            const hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n";
            _ = std.c.write(cfd, hdr.ptr, hdr.len);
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
                const sep = std.mem.indexOf(u8, req_buf[0..total], "\r\n\r\n") orelse continue;
                const body = req_buf[sep + 4 .. total];

                // Mode A: Allowlist test worker (`"prompt_cache_key":"allow1"`).
                if (std.mem.indexOf(u8, body, "\"prompt_cache_key\":\"allow1\"") != null) {
                    const msgs_pos = std.mem.indexOf(u8, body, "\"messages\":") orelse body.len;
                    const tools_section = body[0..msgs_pos];
                    if (std.mem.indexOf(u8, tools_section, "\"name\":\"edit_file\"") != null) {
                        self.saw_disallowed_schema.store(true, .release);
                    }
                    sendSseHeaders(cfd);
                    if (std.mem.indexOf(u8, body, "is not allowed") != null) {
                        self.saw_disallowed_tool_err.store(true, .release);
                        sendChunk(cfd, "data: {\"choices\":[{\"delta\":{\"content\":\"blocked-ok\"}}]}\n\n");
                    } else {
                        sendChunk(cfd, "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"tc_bad\",\"function\":{\"name\":\"edit_file\",\"arguments\":\"{\\\"path\\\":\\\"hello.txt\\\",\\\"old_string\\\":\\\"a\\\",\\\"new_string\\\":\\\"b\\\"}\"}}]}}]}\n\n");
                    }
                    sendChunk(cfd, "data: [DONE]\n\n");
                    sendChunk(cfd, "");
                    continue;
                }

                // Mode B: Slow SSE abort test (`"prompt_cache_key":"abort1"`).
                if (std.mem.indexOf(u8, body, "\"prompt_cache_key\":\"abort1\"") != null) {
                    sendSseHeaders(cfd);
                    sendChunk(cfd, "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"thinking-abort\"}}]}\n\n");
                    sendChunk(cfd, "data: {\"choices\":[{\"delta\":{\"content\":\"partial-stream\"}}]}\n\n");
                    self.stream_paused_at_delta.store(true, .release);
                    while (!self.release_pause.load(.acquire) and !self.stop.load(.acquire)) {
                        std.Io.sleep(std.testing.io, .fromMilliseconds(10), .awake) catch {};
                    }
                    continue;
                }

                // Mode C: Full 5-tool + steer + follow_up worker (`"prompt_cache_key":"full1"`).
                if (std.mem.indexOf(u8, body, "STEER_NOW") != null) {
                    self.saw_steer_in_history.store(true, .release);
                }
                const turn = self.turn_count.fetchAdd(1, .acq_rel);
                sendSseHeaders(cfd);
                switch (turn) {
                    0 => {
                        // Turn 1: call `read_file` + `edit_file` (with chunked arguments & reasoning).
                        sendChunk(cfd, "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"plan step 1\"}}]}\n\n");
                        sendChunk(cfd, "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"c1\",\"function\":{\"name\":\"read_file\",\"arguments\":\"{\\\"path\\\":\\\"hello.txt\\\"}\"}}]}}]}\n\n");
                        sendChunk(cfd, "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":1,\"id\":\"c2\",\"function\":{\"name\":\"edit_file\",\"arguments\":\"{\\\"path\\\":\\\"hello.txt\\\",\\\"old_string\\\":\"}}]}}]}\n\n");
                        sendChunk(cfd, "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":1,\"function\":{\"arguments\":\"\\\"replace_me\\\",\\\"new_string\\\":\\\"UPDATED\\\"}\"}}]}}]}\n\n");
                        sendChunk(cfd, "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":100,\"completion_tokens\":25,\"prompt_tokens_details\":{\"cached_tokens\":0}}}\n\n");
                    },
                    1 => {
                        // Turn 2: call `bash`, `board_post`, `board_read`.
                        sendChunk(cfd, "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"c3\",\"function\":{\"name\":\"bash\",\"arguments\":\"{\\\"command\\\":\\\"cat hello.txt\\\"}\"}}]}}]}\n\n");
                        sendChunk(cfd, "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":1,\"id\":\"c4\",\"function\":{\"name\":\"board_post\",\"arguments\":\"{\\\"text\\\":\\\"@peer hello\\\",\\\"notify\\\":false}\"}}]}}]}\n\n");
                        sendChunk(cfd, "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":2,\"id\":\"c5\",\"function\":{\"name\":\"board_read\",\"arguments\":\"{\\\"since\\\":0,\\\"limit\\\":5}\"}}]}}]}\n\n");
                        sendChunk(cfd, "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":220,\"completion_tokens\":30,\"prompt_tokens_details\":{\"cached_tokens\":180}}}\n\n");
                    },
                    2 => {
                        // Turn 3: final assistant text (with live streaming pause so test can inspect thinking_chars & streaming_chars!).
                        sendChunk(cfd, "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"verifying\"}}]}\n\n");
                        sendChunk(cfd, "data: {\"choices\":[{\"delta\":{\"content\":\"all-5-tools-ok\"}}]}\n\n");
                        if (self.pause_stream.load(.acquire)) {
                            self.stream_paused_at_delta.store(true, .release);
                            while (!self.release_pause.load(.acquire) and !self.stop.load(.acquire)) {
                                std.Io.sleep(std.testing.io, .fromMilliseconds(5), .awake) catch {};
                            }
                        }
                        sendChunk(cfd, "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":300,\"completion_tokens\":10,\"prompt_tokens_details\":{\"cached_tokens\":260}}}\n\n");
                    },
                    else => {
                        // Turn 4+: check STEER_NOW first (history is append-only, so FOLLOW_UP_MSG stays in earlier messages).
                        if (std.mem.indexOf(u8, body, "STEER_NOW") != null) {
                            sendChunk(cfd, "data: {\"choices\":[{\"delta\":{\"content\":\"steer-reply-ok\"}}]}\n\n");
                        } else {
                            sendChunk(cfd, "data: {\"choices\":[{\"delta\":{\"content\":\"followup-reply-ok\"}}]}\n\n");
                        }
                        sendChunk(cfd, "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":350,\"completion_tokens\":5,\"prompt_tokens_details\":{\"cached_tokens\":310}}}\n\n");
                    },
                }
                sendChunk(cfd, "data: [DONE]\n\n");
                sendChunk(cfd, "");
            }
        }
    };

    var mock = MockOpenAi{ .lfd = listen_fd };
    mock.pause_stream.store(true, .release);
    const srv_t = try std.Thread.spawn(.{}, MockOpenAi.run, .{&mock});
    defer {
        mock.stop.store(true, .release);
        mock.release_pause.store(true, .release);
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

    // Fake in-process board hooks to verify `board_post` (with `notify:false` -> `.none`) and `board_read`.
    const FakeBoard = struct {
        post_calls: std.atomic.Value(u32) = .init(0),
        read_calls: std.atomic.Value(u32) = .init(0),
        saw_none_mode: std.atomic.Value(bool) = .init(false),

        fn post(raw: *anyopaque, alloc: std.mem.Allocator, agent: []const u8, text: []const u8, mode: DeliveryMode) anyerror![]u8 {
            const self: *@This() = @ptrCast(@alignCast(raw));
            _ = self.post_calls.fetchAdd(1, .acq_rel);
            if (mode == .none) self.saw_none_mode.store(true, .release);
            return std.fmt.allocPrint(alloc, "{{\"seq\":1,\"head\":1,\"agent\":{f},\"len\":{d},\"steered\":0,\"woken\":0,\"queued\":0,\"failed\":0}}", .{
                json_text.Str{ .s = agent },
                text.len,
            });
        }

        fn read(raw: *anyopaque, alloc: std.mem.Allocator, _: u64, _: usize) anyerror![]u8 {
            const self: *@This() = @ptrCast(@alignCast(raw));
            _ = self.read_calls.fetchAdd(1, .acq_rel);
            return alloc.dupe(u8, "{\"head\":1,\"messages\":[{\"seq\":1,\"agent\":\"coder\",\"text\":\"@peer hello\"}]}");
        }
    };
    var fake_board: FakeBoard = .{};
    const hooks: BoardHooks = .{
        .ctx = &fake_board,
        .postFn = FakeBoard.post,
        .readFn = FakeBoard.read,
    };

    // 1. Full 5-tool multi-turn run + live thinking_chars/streaming_chars + token usage + follow_up + steer.
    {
        var tel: Telemetry = .{ .allocator = a, .io = io };
        defer tel.deinit();

        const nw = try NativeWorker.start(a, io, &tel, .{
            .worker_id = "full1",
            .worker_name = "coder",
            .cwd = root_real,
            .model = "mock-model",
            .sushi_url = url,
            .initial_prompt = "run all 5 tools",
            .board_hooks = hooks,
        });
        defer nw.deinit();

        // Wait until turn 3 pauses mid-stream so we can assert live `thinking_chars` & `streaming_chars`.
        for (0..200) |_| {
            if (mock.stream_paused_at_delta.load(.acquire)) break;
            std.Io.sleep(io, .fromMilliseconds(10), .awake) catch {};
        }
        try std.testing.expect(mock.stream_paused_at_delta.load(.acquire));

        var saw_live_stream = false;
        for (0..50) |_| {
            tel.mu.lockUncancelable(io);
            const tc = tel.thinking_chars;
            const sc = tel.stream_text_buf.items.len;
            tel.mu.unlock(io);
            if (tc == "verifying".len and sc == "all-5-tools-ok".len) {
                saw_live_stream = true;
                break;
            }
            std.Io.sleep(io, .fromMilliseconds(5), .awake) catch {};
        }
        try std.testing.expect(saw_live_stream);

        // Release pause -> worker finishes turn 3 and settles to `idle` with thinking_chars reset to 0 (#109).
        mock.release_pause.store(true, .release);
        try std.testing.expectEqual(WorkerState.idle, waitTelNotRunning(&tel, io, 3000));

        {
            tel.mu.lockUncancelable(io);
            defer tel.mu.unlock(io);
            try std.testing.expectEqual(@as(u64, 3), tel.turns);
            try std.testing.expectEqual(@as(u64, 5), tel.tool_calls);
            try std.testing.expectEqual(@as(usize, 0), tel.thinking_chars);
            try std.testing.expectEqual(@as(usize, 0), tel.stream_text_buf.items.len);
            try std.testing.expectEqual(@as(u64, 620), tel.prompt_tokens);
            try std.testing.expectEqual(@as(u64, 65), tel.completion_tokens);
            try std.testing.expectEqual(@as(u64, 440), tel.cached_tokens);
            try std.testing.expectEqualStrings("all-5-tools-ok", tel.latest_assistant_text.items);
        }

        try std.testing.expectEqual(@as(u32, 1), fake_board.post_calls.load(.acquire));
        try std.testing.expectEqual(@as(u32, 1), fake_board.read_calls.load(.acquire));
        try std.testing.expect(fake_board.saw_none_mode.load(.acquire));

        // Verify `edit_file` actually modified `hello.txt` on disk atomically.
        const disk = try std.Io.Dir.cwd().readFileAlloc(io, sample_path, a, .limited(1024));
        defer a.free(disk);
        try std.testing.expectEqualStrings("line1\nUPDATED\nline3\n", disk);

        // Follow-up wakes idle worker cleanly.
        const fu_id = try nw.followUp("FOLLOW_UP_MSG");
        a.free(fu_id);
        try std.testing.expectEqual(WorkerState.idle, waitTelNotRunning(&tel, io, 3000));
        {
            tel.mu.lockUncancelable(io);
            defer tel.mu.unlock(io);
            try std.testing.expectEqualStrings("followup-reply-ok", tel.latest_assistant_text.items);
            try std.testing.expectEqual(@as(u64, 4), tel.turns);
        }

        // Steer wakes idle worker cleanly.
        const st_id = try nw.steer("STEER_NOW");
        a.free(st_id);
        try std.testing.expectEqual(WorkerState.idle, waitTelNotRunning(&tel, io, 3000));
        try std.testing.expect(mock.saw_steer_in_history.load(.acquire));
        {
            tel.mu.lockUncancelable(io);
            defer tel.mu.unlock(io);
            try std.testing.expectEqualStrings("steer-reply-ok", tel.latest_assistant_text.items);
        }
    }

    // 2. Tool allowlist (`read_file,board_post`) omits `edit_file` from schema and rejects runtime dispatch.
    {
        var tel: Telemetry = .{ .allocator = a, .io = io };
        defer tel.deinit();

        const nw = try NativeWorker.start(a, io, &tel, .{
            .worker_id = "allow1",
            .worker_name = "reader",
            .cwd = root_real,
            .model = "mock-model",
            .sushi_url = url,
            .tools = "read_file,board_post",
            .initial_prompt = "try edit",
            .board_hooks = hooks,
        });
        defer nw.deinit();

        try std.testing.expectEqual(WorkerState.idle, waitTelNotRunning(&tel, io, 3000));
        try std.testing.expect(!mock.saw_disallowed_schema.load(.acquire));
        try std.testing.expect(mock.saw_disallowed_tool_err.load(.acquire));
        {
            tel.mu.lockUncancelable(io);
            defer tel.mu.unlock(io);
            try std.testing.expectEqualStrings("blocked-ok", tel.latest_assistant_text.items);
        }
    }

    // 3. Soft abort cancels in-flight SSE stream in <500ms and settles to `idle`; hard terminate exits cleanly.
    {
        mock.stream_paused_at_delta.store(false, .release);
        mock.release_pause.store(false, .release);

        var tel: Telemetry = .{ .allocator = a, .io = io };
        defer tel.deinit();

        const nw = try NativeWorker.start(a, io, &tel, .{
            .worker_id = "abort1",
            .worker_name = "aborter",
            .cwd = root_real,
            .model = "mock-model",
            .sushi_url = url,
            .initial_prompt = "stall",
        });
        defer nw.deinit();

        for (0..200) |_| {
            if (mock.stream_paused_at_delta.load(.acquire)) break;
            std.Io.sleep(io, .fromMilliseconds(10), .awake) catch {};
        }
        try std.testing.expect(mock.stream_paused_at_delta.load(.acquire));

        const t0_ms = std.Io.Timestamp.now(io, .awake).toMilliseconds();
        const ab_id = try nw.softAbort();
        a.free(ab_id);
        try std.testing.expectEqual(WorkerState.idle, waitTelNotRunning(&tel, io, 2000));
        const elapsed_ms = std.Io.Timestamp.now(io, .awake).toMilliseconds() - t0_ms;
        try std.testing.expect(elapsed_ms < 500);

        {
            tel.mu.lockUncancelable(io);
            defer tel.mu.unlock(io);
            try std.testing.expect(tel.aborted);
            try std.testing.expectEqual(@as(usize, 0), tel.thinking_chars);
        }

        nw.terminateAndJoin();
        {
            tel.mu.lockUncancelable(io);
            defer tel.mu.unlock(io);
            try std.testing.expectEqual(WorkerState.exited, tel.state);
            try std.testing.expectEqual(@as(?i32, 0), tel.exit_code);
        }

        mock.release_pause.store(true, .release);
    }
}

test "mcp_native_worker: unread board notice injects on next turn and resets cleanly after board clear" {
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
    try std.testing.expectEqual(@as(c_int, 0), std.c.listen(listen_fd, 8));
    var bound_addr: posix.sockaddr.in = undefined;
    var addr_len: posix.socklen_t = @sizeOf(posix.sockaddr.in);
    try std.testing.expectEqual(@as(c_int, 0), std.c.getsockname(listen_fd, @ptrCast(&bound_addr), &addr_len));
    const port = std.mem.bigToNative(u16, bound_addr.port);

    const SimulatedBoard = struct {
        head: std.atomic.Value(u64) = .init(5),
        unread_count: std.atomic.Value(usize) = .init(0),
        clear_gen: std.atomic.Value(u64) = .init(0),

        fn post(_: *anyopaque, alloc: std.mem.Allocator, _: []const u8, _: []const u8, _: DeliveryMode) anyerror![]u8 {
            return alloc.dupe(u8, "{\"seq\":1,\"head\":1,\"steered\":0,\"woken\":0,\"queued\":0,\"failed\":0}");
        }

        fn read(raw: *anyopaque, alloc: std.mem.Allocator, _: u64, _: usize) anyerror![]u8 {
            const self: *@This() = @ptrCast(@alignCast(raw));
            const h = self.head.load(.acquire);
            const cg = self.clear_gen.load(.acquire);
            return std.fmt.allocPrint(alloc, "{{\"head\":{d},\"clear_gen\":{d},\"messages\":[{{\"seq\":{d},\"agent\":\"peer\",\"text\":\"msg\"}}]}}", .{ h, cg, h });
        }

        fn unreadInfo(raw: *anyopaque, since_seq: u64, _: []const u8) UnreadInfo {
            const self: *@This() = @ptrCast(@alignCast(raw));
            const h = self.head.load(.acquire);
            const cg = self.clear_gen.load(.acquire);
            if (h <= since_seq) return .{ .head = h, .unread_from_others = 0, .clear_gen = cg };
            return .{ .head = h, .unread_from_others = self.unread_count.load(.acquire), .clear_gen = cg };
        }
    };
    var sim_board: SimulatedBoard = .{};

    const MockSrv = struct {
        lfd: posix.socket_t,
        board: *SimulatedBoard,
        stop: std.atomic.Value(bool) = .init(false),
        turn: std.atomic.Value(u32) = .init(0),
        saw_first_notice: std.atomic.Value(bool) = .init(false),
        saw_post_clear_notice: std.atomic.Value(bool) = .init(false),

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
                const sep = std.mem.indexOf(u8, req_buf[0..total], "\r\n\r\n") orelse continue;
                const body = req_buf[sep + 4 .. total];
                const t = self.turn.fetchAdd(1, .acq_rel);

                const hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n";
                _ = std.c.write(cfd, hdr.ptr, hdr.len);
                switch (t) {
                    0 => {
                        // Simulate a peer posting 2 messages while turn 1 runs (`head` advances 5 -> 7).
                        self.board.head.store(7, .release);
                        self.board.unread_count.store(2, .release);
                        sendChunk(cfd, "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"t1\",\"function\":{\"name\":\"bash\",\"arguments\":\"{\\\"command\\\":\\\"true\\\"}\"}}]}}]}\n\n");
                    },
                    1 => {
                        if (std.mem.indexOf(u8, body, "[board] 2 unread peer message(s) (head #7)") != null and
                            std.mem.indexOf(u8, body, "board_read(since=5)") != null)
                        {
                            self.saw_first_notice.store(true, .release);
                        }
                        // Call `board_read` to sync cursor to head 7.
                        sendChunk(cfd, "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"t2\",\"function\":{\"name\":\"board_read\",\"arguments\":\"{\\\"since\\\":5}\"}}]}}]}\n\n");
                    },
                    2 => {
                        sendChunk(cfd, "data: {\"choices\":[{\"delta\":{\"content\":\"done-turn-3\"}}]}\n\n");
                    },
                    else => {
                        if (std.mem.indexOf(u8, body, "[board] 3 unread peer message(s) (head #9)") != null and
                            std.mem.indexOf(u8, body, "board_read(since=0)") != null)
                        {
                            self.saw_post_clear_notice.store(true, .release);
                        }
                        sendChunk(cfd, "data: {\"choices\":[{\"delta\":{\"content\":\"after-clear-ok\"}}]}\n\n");
                    },
                }
                sendChunk(cfd, "data: [DONE]\n\n");
                sendChunk(cfd, "");
            }
        }
    };

    var srv = MockSrv{ .lfd = listen_fd, .board = &sim_board };
    const srv_t = try std.Thread.spawn(.{}, MockSrv.run, .{&srv});
    defer {
        srv.stop.store(true, .release);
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

    var tel: Telemetry = .{ .allocator = a, .io = io };
    defer tel.deinit();

    const nw = try NativeWorker.start(a, io, &tel, .{
        .worker_id = "unread1",
        .worker_name = "alice",
        .cwd = root_real,
        .model = "mock-model",
        .sushi_url = url,
        .initial_prompt = "start",
        .board_hooks = .{
            .ctx = &sim_board,
            .postFn = SimulatedBoard.post,
            .readFn = SimulatedBoard.read,
            .unreadInfoFn = SimulatedBoard.unreadInfo,
        },
    });
    defer nw.deinit();

    try std.testing.expectEqual(WorkerState.idle, waitTelNotRunning(&tel, io, 3000));
    try std.testing.expect(srv.saw_first_notice.load(.acquire));

    // Simulate `board_clear` incrementing `clear_gen` AND new posts reaching `head = 9 >= 7`!
    // Even though `new_head >= last_seen_board_seq`, `clear_gen` rebase forces `since=0`.
    sim_board.clear_gen.store(1, .release);
    sim_board.head.store(9, .release);
    sim_board.unread_count.store(3, .release);

    const fu_id = try nw.followUp("check again");
    a.free(fu_id);
    try std.testing.expectEqual(WorkerState.idle, waitTelNotRunning(&tel, io, 3000));
    try std.testing.expect(srv.saw_post_clear_notice.load(.acquire));
}

test "mcp_native_worker: finish_reason=length does not execute truncated tool calls" {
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
    try std.testing.expectEqual(@as(c_int, 0), std.c.listen(listen_fd, 4));
    var bound_addr: posix.sockaddr.in = undefined;
    var addr_len: posix.socklen_t = @sizeOf(posix.sockaddr.in);
    try std.testing.expectEqual(@as(c_int, 0), std.c.getsockname(listen_fd, @ptrCast(&bound_addr), &addr_len));
    const port = std.mem.bigToNative(u16, bound_addr.port);

    const TruncSrv = struct {
        lfd: posix.socket_t,
        fn run(self: @This()) void {
            const cfd = std.c.accept(self.lfd, null, null);
            if (cfd < 0) return;
            defer _ = std.c.close(cfd);
            var req_buf: [16384]u8 = undefined;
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
            const resp =
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n" ++
                "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"tc1\",\"function\":{\"name\":\"bash\",\"arguments\":\"{\\\"command\\\":\\\"touch should_not_exist\\\"\"}}]}}]}\n\n" ++
                "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"length\"}]}\n\n" ++
                "data: [DONE]\n\n";
            _ = std.c.write(cfd, resp.ptr, resp.len);
        }
    };
    const srv_t = try std.Thread.spawn(.{}, TruncSrv.run, .{TruncSrv{ .lfd = listen_fd }});
    defer srv_t.join();

    const url = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}", .{port});
    defer a.free(url);

    var tel: Telemetry = .{ .allocator = a, .io = io };
    defer tel.deinit();

    const nw = try NativeWorker.start(a, io, &tel, .{
        .worker_id = "trunc1",
        .worker_name = "trunc",
        .cwd = root_real,
        .model = "mock-model",
        .sushi_url = url,
        .initial_prompt = "run bash",
    });
    defer nw.deinit();

    try std.testing.expectEqual(WorkerState.@"error", waitTelNotRunning(&tel, io, 3000));
    {
        tel.mu.lockUncancelable(io);
        defer tel.mu.unlock(io);
        try std.testing.expectEqual(@as(u64, 0), tel.tool_calls);
        try std.testing.expect(tel.last_error != null);
        try std.testing.expect(std.mem.indexOf(u8, tel.last_error.?, "finish_reason=length") != null);
    }
    const sentinel = try std.fs.path.join(a, &.{ root_real, "should_not_exist" });
    defer a.free(sentinel);
    try std.testing.expectError(error.FileNotFound, std.Io.Dir.openFileAbsolute(io, sentinel, .{}));
}

test "mcp_native_worker: emits all 6 worker_log categories, thinking_preview, and durable JSONL log_path" {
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

    const LogSimBoard = struct {
        head: std.atomic.Value(u64) = .init(0),
        unread: std.atomic.Value(usize) = .init(0),

        fn post(raw: *anyopaque, alloc: std.mem.Allocator, _: []const u8, _: []const u8, _: DeliveryMode) anyerror![]u8 {
            const self: *@This() = @ptrCast(@alignCast(raw));
            const h = self.head.fetchAdd(1, .acq_rel) + 1;
            return std.fmt.allocPrint(alloc, "{{\"seq\":{d},\"head\":{d},\"steered\":0,\"woken\":0,\"queued\":0,\"failed\":0}}", .{ h, h });
        }

        fn read(raw: *anyopaque, alloc: std.mem.Allocator, _: u64, _: usize) anyerror![]u8 {
            const self: *@This() = @ptrCast(@alignCast(raw));
            const h = self.head.load(.acquire);
            // Simulate a peer posting right after `board_read` returns so turn 2 gets an `unread_notice`.
            self.head.store(h + 2, .release);
            self.unread.store(2, .release);
            return std.fmt.allocPrint(alloc, "{{\"head\":{d},\"messages\":[]}}", .{h});
        }

        fn unreadInfo(raw: *anyopaque, since_seq: u64, _: []const u8) UnreadInfo {
            const self: *@This() = @ptrCast(@alignCast(raw));
            const h = self.head.load(.acquire);
            if (h <= since_seq) return .{ .head = h, .unread_from_others = 0, .clear_gen = 0 };
            return .{ .head = h, .unread_from_others = self.unread.load(.acquire), .clear_gen = 0 };
        }
    };
    var sim_board: LogSimBoard = .{};

    const LogMockSrv = struct {
        lfd: posix.socket_t,
        io: std.Io,
        board: *LogSimBoard,
        stop: std.atomic.Value(bool) = .init(false),
        turn: std.atomic.Value(u32) = .init(0),
        release_think_gate: std.atomic.Value(bool) = .init(false),
        saw_think_delta_sent: std.atomic.Value(bool) = .init(false),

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
                const t = self.turn.fetchAdd(1, .acq_rel);
                const hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n";
                _ = std.c.write(cfd, hdr.ptr, hdr.len);
                if (t == 0) {
                    // Stream reasoning deltas and pause briefly so test observes live `thinking_preview`.
                    sendChunk(cfd, "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"Analyzing workspace carefully \"}}]}\n\n");
                    sendChunk(cfd, "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"before calling bash.\"}}]}\n\n");
                    self.saw_think_delta_sent.store(true, .release);
                    var spins: usize = 0;
                    while (!self.release_think_gate.load(.acquire) and spins < 200) : (spins += 1) {
                        std.Io.sleep(self.io, .fromMilliseconds(10), .awake) catch {};
                    }
                    // Emit tool calls (bash + board_post + board_read) and usage.
                    sendChunk(cfd, "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"tc0\",\"function\":{\"name\":\"bash\",\"arguments\":\"{\\\"command\\\":\\\"echo hello-log\\\"}\"}},{\"index\":1,\"id\":\"tc1\",\"function\":{\"name\":\"board_post\",\"arguments\":\"{\\\"text\\\":\\\"hello board\\\",\\\"notify\\\":false}\"}},{\"index\":2,\"id\":\"tc2\",\"function\":{\"name\":\"board_read\",\"arguments\":\"{\\\"since\\\":0,\\\"limit\\\":5}\"}}]}}]}\n\n");
                    sendChunk(cfd, "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"tool_calls\"}],\"usage\":{\"prompt_tokens\":1000,\"completion_tokens\":50,\"prompt_tokens_details\":{\"cached_tokens\":900}}}\n\n");
                } else {
                    sendChunk(cfd, "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"Wrapping up.\"}}]}\n\n");
                    sendChunk(cfd, "data: {\"choices\":[{\"delta\":{\"content\":\"all-six-categories-logged\"}}]}\n\n");
                    sendChunk(cfd, "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":1200,\"completion_tokens\":30,\"prompt_tokens_details\":{\"cached_tokens\":1000}}}\n\n");
                }
                sendChunk(cfd, "data: [DONE]\n\n");
                sendChunk(cfd, "");
            }
        }
    };

    var srv = LogMockSrv{ .lfd = listen_fd, .io = io, .board = &sim_board };
    const srv_t = try std.Thread.spawn(.{}, LogMockSrv.run, .{&srv});
    defer {
        srv.release_think_gate.store(true, .release);
        srv.stop.store(true, .release);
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

    var tel: Telemetry = .{ .allocator = a, .io = io };
    defer tel.deinit();

    const nw = try NativeWorker.start(a, io, &tel, .{
        .worker_id = "logw1",
        .worker_name = "log-native",
        .cwd = root_real,
        .model = "mock-model",
        .sushi_url = url,
        .initial_prompt = "inspect logs",
        .board_hooks = .{
            .ctx = &sim_board,
            .postFn = LogSimBoard.post,
            .readFn = LogSimBoard.read,
            .unreadInfoFn = LogSimBoard.unreadInfo,
        },
    });
    defer nw.deinit();

    // Observe live `thinking_preview` while turn 1 is mid-reasoning!
    var saw_preview = false;
    for (0..100) |_| {
        tel.mu.lockUncancelable(io);
        const prev = tel.thinkingPreviewLocked();
        if (std.mem.indexOf(u8, prev, "before calling bash.") != null) {
            saw_preview = true;
        }
        tel.mu.unlock(io);
        if (saw_preview) break;
        std.Io.sleep(io, .fromMilliseconds(10), .awake) catch {};
    }
    srv.release_think_gate.store(true, .release);
    try std.testing.expect(saw_preview);

    try std.testing.expectEqual(WorkerState.idle, waitTelNotRunning(&tel, io, 5000));

    // Verify `log_path` exists on disk and holds valid JSONL.
    const lp = tel.logPath() orelse return error.TestUnexpectedResult;
    try std.testing.expect(std.mem.startsWith(u8, lp, log_dir));
    const disk_data = try std.Io.Dir.cwd().readFileAlloc(io, lp, a, .limited(1024 * 1024));
    defer a.free(disk_data);
    try std.testing.expect(disk_data.len > 0);
    try std.testing.expect(std.mem.indexOf(u8, disk_data, "\"category\":\"thinking\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, disk_data, "\"category\":\"usage\"") != null);

    // Query `WorkerLog` and assert ALL 6 categories are populated!
    const qjson = try tel.getLog().?.queryJsonWithLive(a, "logw1", "log-native", null, 0, 200, null);
    defer a.free(qjson);
    var parsed = try std.json.parseFromSlice(std.json.Value, a, qjson, .{});
    defer parsed.deinit();
    const counts = parsed.value.object.get("counts").?.object;
    try std.testing.expect(counts.get("lifecycle").?.integer >= 4); // spawn, turn_start, turn_end, idle
    try std.testing.expect(counts.get("thinking").?.integer >= 2);
    try std.testing.expect(counts.get("assistant").?.integer >= 1);
    try std.testing.expect(counts.get("tool").?.integer >= 6); // 3 tool_start + 3 tool_end
    try std.testing.expect(counts.get("board").?.integer >= 3); // board_post + board_read + unread_notice
    try std.testing.expect(counts.get("usage").?.integer >= 2);

    try std.testing.expect(std.mem.indexOf(u8, qjson, "ptok=1000 ctok=50 cached=900 (90.0%) finish=tool_calls") != null);
    try std.testing.expect(std.mem.indexOf(u8, qjson, "all-six-categories-logged") != null);
    try std.testing.expect(std.mem.indexOf(u8, qjson, "hello-log") != null);
    try std.testing.expect(std.mem.indexOf(u8, qjson, "\"duration_ms\":") != null);
}

test "mcp_native_worker: board cursor fixes (post preserves unread, limited read advances to last seq, mention dedup)" {
    const mcp_board = @import("board.zig");
    const a = std.testing.allocator;
    const io = std.testing.io;

    var board = mcp_board.Board.init(a, io);
    defer board.deinit();

    const HooksBridge = struct {
        b: *mcp_board.Board,
        fn post(raw: *anyopaque, alloc: std.mem.Allocator, agent: []const u8, text: []const u8, _: DeliveryMode) anyerror![]u8 {
            const self: *@This() = @ptrCast(@alignCast(raw));
            var r = try self.b.post(agent, text);
            defer r.deinit(self.b.allocator);
            return std.fmt.allocPrint(alloc, "{{\"seq\":{d},\"head\":{d},\"steered\":0,\"woken\":0,\"queued\":0,\"failed\":0}}", .{ r.seq, r.head });
        }
        fn read(raw: *anyopaque, alloc: std.mem.Allocator, since: u64, limit: usize) anyerror![]u8 {
            const self: *@This() = @ptrCast(@alignCast(raw));
            return self.b.readJson(alloc, since, limit);
        }
        fn unread(raw: *anyopaque, since_seq: u64, self_agent: []const u8) UnreadInfo {
            const self: *@This() = @ptrCast(@alignCast(raw));
            const info = self.b.unreadInfo(since_seq, self_agent);
            return .{ .head = info.head, .unread_from_others = info.unread_from_others, .clear_gen = info.clear_gen };
        }
    };
    var hb: HooksBridge = .{ .b = &board };
    const hooks: BoardHooks = .{
        .ctx = &hb,
        .postFn = HooksBridge.post,
        .readFn = HooksBridge.read,
        .unreadInfoFn = HooksBridge.unread,
    };

    var abort_pipe: [2]posix.fd_t = undefined;
    try std.testing.expectEqual(@as(c_int, 0), std.c.pipe(&abort_pipe));
    var tel: Telemetry = .{ .allocator = a, .io = io };
    defer tel.deinit();

    var nw: NativeWorker = .{
        .allocator = a,
        .io = io,
        .tel = &tel,
        .worker_id = try a.dupe(u8, "wcur"),
        .worker_name = try a.dupe(u8, "alice"),
        .cwd = try a.dupe(u8, "/tmp"),
        .model = try a.dupe(u8, "mock"),
        .sushi_url = try a.dupe(u8, "http://127.0.0.1:1"),
        .api_key = null,
        .thinking = null,
        .system_prompt_text = try a.dupe(u8, "sys"),
        .allow = .{},
        .board_hooks = hooks,
        .max_turns = 8,
        .abort_pipe = abort_pipe,
    };
    defer {
        _ = std.c.close(nw.abort_pipe[0]);
        _ = std.c.close(nw.abort_pipe[1]);
        for (nw.steer_queue.items) |m| a.free(m.text);
        nw.steer_queue.deinit(a);
        for (nw.follow_up_queue.items) |m| a.free(m.text);
        nw.follow_up_queue.deinit(a);
        a.free(nw.worker_id);
        a.free(nw.worker_name);
        a.free(nw.cwd);
        a.free(nw.model);
        a.free(nw.sushi_url);
        a.free(nw.system_prompt_text);
    }

    var history: std.ArrayList(HistoryMsg) = .empty;
    defer {
        for (history.items) |m| m.deinit(a);
        history.deinit(a);
    }

    // Bug 1 regression: peer posts #1 and #2; alice calls board_post (#3) without reading -> #1 and #2 stay unread!
    {
        var p1 = try board.post("bob", "peer msg 1");
        defer p1.deinit(a);
        var p2 = try board.post("carol", "peer msg 2");
        defer p2.deinit(a);

        var post_args = try std.json.parseFromSlice(std.json.Value, a, "{\"text\":\"my status\",\"notify\":false}", .{});
        defer post_args.deinit();
        const post_res = try nw.execBoardPost(post_args.value.object);
        defer a.free(post_res.output);
        try std.testing.expect(!post_res.is_error);
        try std.testing.expectEqual(@as(u64, 0), nw.last_seen_board_seq);

        try history.append(a, .{ .user = try a.dupe(u8, "turn1") });
        nw.maybeInjectUnreadBoardNotice(&history);
        const msg0 = history.items[history.items.len - 1].user;
        try std.testing.expect(std.mem.indexOf(u8, msg0, "[board] 2 unread peer message(s) (head #3)") != null);
        try std.testing.expect(std.mem.indexOf(u8, msg0, "board_read(since=0)") != null);
    }

    // Bug 2 regression: board_read(since=0, limit=1) returns only #1 (head=3) -> cursor becomes 1, NOT 3; #2 stays unread!
    {
        // Reset notification mark to verify #2 is still unread after partial read.
        nw.last_notified_board_seq = 0;

        var read_args = try std.json.parseFromSlice(std.json.Value, a, "{\"since\":0,\"limit\":1}", .{});
        defer read_args.deinit();
        const read_res = try nw.execBoardRead(read_args.value.object);
        defer a.free(read_res.output);
        try std.testing.expect(!read_res.is_error);
        try std.testing.expectEqual(@as(u64, 1), nw.last_seen_board_seq);

        // Empty read (since=99) must NOT jump cursor past unread #2!
        var empty_args = try std.json.parseFromSlice(std.json.Value, a, "{\"since\":99,\"limit\":10}", .{});
        defer empty_args.deinit();
        const empty_res = try nw.execBoardRead(empty_args.value.object);
        defer a.free(empty_res.output);
        try std.testing.expectEqual(@as(u64, 1), nw.last_seen_board_seq);

        try history.append(a, .{ .user = try a.dupe(u8, "turn2") });
        nw.maybeInjectUnreadBoardNotice(&history);
        const msg1 = history.items[history.items.len - 1].user;
        try std.testing.expect(std.mem.indexOf(u8, msg1, "[board] 1 unread peer message(s) (head #3)") != null);
        try std.testing.expect(std.mem.indexOf(u8, msg1, "board_read(since=1)") != null);

        // Now read the rest (since=1) -> advances to #3.
        var rest_args = try std.json.parseFromSlice(std.json.Value, a, "{\"since\":1,\"limit\":10}", .{});
        defer rest_args.deinit();
        const rest_res = try nw.execBoardRead(rest_args.value.object);
        defer a.free(rest_res.output);
        try std.testing.expectEqual(@as(u64, 3), nw.last_seen_board_seq);
    }

    // Bug 3 regression: @mention delivered verbatim via `deliverBoardMessageWithSeq` does NOT double-notify!
    {
        // Case 3a: contiguous mention #4 delivered verbatim -> zero duplicate unread notice.
        var p4 = try board.post("bob", "@alice check this");
        defer p4.deinit(a);
        try std.testing.expectEqual(@as(u64, 4), p4.seq);
        const out4 = try nw.deliverBoardMessageWithSeq(p4.seq, p4.clear_gen, "[Board #4 from @bob]\n@alice check this", .auto);
        try std.testing.expectEqual(NativeWorker.DeliverOutcome.steered, out4);
        try std.testing.expectEqual(@as(usize, 1), nw.queuedSteers());

        const popped4 = nw.popNextSteer().?;
        try std.testing.expectEqual(@as(u64, 4), popped4.board_seq.?);
        nw.recordDeliveredBoardSeq(popped4.board_seq.?, popped4.board_clear_gen);
        try history.append(a, .{ .user = popped4.text });
        nw.maybeInjectUnreadBoardNotice(&history);
        const msg2 = history.items[history.items.len - 1].user;
        try std.testing.expect(std.mem.indexOf(u8, msg2, "[board] ") == null);
        try std.testing.expectEqual(@as(u64, 4), nw.last_seen_board_seq);

        // Case 3b: gapped mention (#5 peer unmentioned, #6 @alice) -> notice reports ONLY 1 unread (#5), not 2!
        var p5 = try board.post("carol", "general update");
        defer p5.deinit(a);
        var p6 = try board.post("bob", "@alice urgent");
        defer p6.deinit(a);
        const out6 = try nw.deliverBoardMessageWithSeq(p6.seq, p6.clear_gen, "[Board #6 from @bob]\n@alice urgent", .follow_up);
        try std.testing.expectEqual(NativeWorker.DeliverOutcome.queued, out6);
        try std.testing.expectEqual(@as(usize, 1), nw.queuedFollowUps());

        const popped6 = nw.popNextFollowUp().?;
        nw.recordDeliveredBoardSeq(popped6.board_seq.?, popped6.board_clear_gen);
        try history.append(a, .{ .user = popped6.text });
        nw.maybeInjectUnreadBoardNotice(&history);
        const msg3 = history.items[history.items.len - 1].user;
        try std.testing.expect(std.mem.indexOf(u8, msg3, "[board] 1 unread peer message(s) (head #6)") != null);
        try std.testing.expect(std.mem.indexOf(u8, msg3, "board_read(since=4)") != null);

        // Case 3c: another @mention (#7) directly after already-notified head #6 advances `last_notified_board_seq`
        // so already-notified #5 is NOT re-announced!
        var p7 = try board.post("bob", "@alice follow-up ping");
        defer p7.deinit(a);
        const out7 = try nw.deliverBoardMessageWithSeq(p7.seq, p7.clear_gen, "[Board #7 from @bob]\n@alice follow-up ping", .auto);
        try std.testing.expectEqual(NativeWorker.DeliverOutcome.steered, out7);
        const popped7 = nw.popNextSteer().?;
        nw.recordDeliveredBoardSeq(popped7.board_seq.?, popped7.board_clear_gen);
        try history.append(a, .{ .user = popped7.text });
        nw.maybeInjectUnreadBoardNotice(&history);
        const msg4 = history.items[history.items.len - 1].user;
        try std.testing.expect(std.mem.indexOf(u8, msg4, "[board] ") == null);
        try std.testing.expectEqual(@as(u64, 7), nw.last_notified_board_seq);

        // Case 3d: stale pre-clear mention (clear_gen=0, seq=1) arriving AFTER board_clear (clear_gen=1)
        // must NOT poison the new generation's cursor when peer posts new #1!
        const clr = board.clearWithGen();
        try std.testing.expectEqual(@as(u64, 1), clr.clear_gen);
        var p_new1 = try board.post("carol", "fresh post-clear message");
        defer p_new1.deinit(a);
        try std.testing.expectEqual(@as(u64, 1), p_new1.seq);
        try std.testing.expectEqual(@as(u64, 1), p_new1.clear_gen);

        nw.recordDeliveredBoardSeq(1, 0); // stale pre-clear mention!
        try std.testing.expectEqual(@as(u64, 0), nw.last_seen_board_seq);
        try history.append(a, .{ .user = try a.dupe(u8, "post-clear-turn") });
        nw.maybeInjectUnreadBoardNotice(&history);
        const msg5 = history.items[history.items.len - 1].user;
        try std.testing.expect(std.mem.indexOf(u8, msg5, "[board] 1 unread peer message(s) (head #1)") != null);
    }
}

test "mcp_native_worker: buildChatRequestJson omits all-null sampling and emits explicit sampling fields" {
    const a = std.testing.allocator;

    const history = [_]HistoryMsg{
        .{ .user = @constCast("hi") },
    };

    // 1. All-null sampling => byte-identical legacy shape (no sampling keys at all).
    {
        const body = try buildChatRequestJson(a, "m", "w1", null, .{}, &history, .{});
        defer a.free(body);
        for ([_][]const u8{ "temperature", "top_p", "top_k", "min_p", "max_tokens" }) |key| {
            if (std.mem.indexOf(u8, body, key) != null) {
                std.debug.print("\n[buildChatRequestJson FAIL] unexpected '{s}' in:\n{s}\n", .{ key, body });
                return error.TestUnexpectedResult;
            }
        }
        try std.testing.expect(std.mem.indexOf(u8, body, "\"model\":\"m\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, body, "\"prompt_cache_key\":\"w1\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, body, "\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]") != null);
        // Sampling keys must precede `messages` (server-side request shape stays stable).
        try std.testing.expect(std.mem.indexOf(u8, body, "\"messages\"") != null);
    }

    // 2. Explicit sampling => every non-null field emitted exactly once, in a stable order.
    {
        const sp: SamplingParams = .{
            .temperature = 0.7,
            .top_p = 0.9,
            .top_k = 40,
            .min_p = 0.05,
            .max_tokens = 2048,
        };
        const body = try buildChatRequestJson(a, "m", "w1", null, .{}, &history, sp);
        defer a.free(body);
        for ([_][]const u8{ "\"temperature\":", "\"top_p\":", "\"top_k\":", "\"min_p\":", "\"max_tokens\":" }) |key| {
            try std.testing.expect(std.mem.indexOf(u8, body, key) != null);
        }
        // Ordering: temperature < top_p < top_k < min_p < max_tokens < messages.
        const idx_temp = std.mem.indexOf(u8, body, "\"temperature\"").?;
        const idx_top_p = std.mem.indexOf(u8, body, "\"top_p\"").?;
        const idx_top_k = std.mem.indexOf(u8, body, "\"top_k\"").?;
        const idx_min_p = std.mem.indexOf(u8, body, "\"min_p\"").?;
        const idx_max_tokens = std.mem.indexOf(u8, body, "\"max_tokens\"").?;
        const idx_msgs = std.mem.indexOf(u8, body, "\"messages\"").?;
        try std.testing.expect(idx_temp < idx_top_p);
        try std.testing.expect(idx_top_p < idx_top_k);
        try std.testing.expect(idx_top_k < idx_min_p);
        try std.testing.expect(idx_min_p < idx_max_tokens);
        try std.testing.expect(idx_max_tokens < idx_msgs);
        // Valid JSON overall.
        var parsed = try std.json.parseFromSlice(std.json.Value, a, body, .{});
        defer parsed.deinit();
        const obj = parsed.value.object;
        try std.testing.expectApproxEqAbs(@as(f64, 0.7), obj.get("temperature").?.float, 1e-6);
        try std.testing.expectApproxEqAbs(@as(f64, 0.9), obj.get("top_p").?.float, 1e-6);
        try std.testing.expectEqual(@as(i64, 40), obj.get("top_k").?.integer);
        try std.testing.expectApproxEqAbs(@as(f64, 0.05), obj.get("min_p").?.float, 1e-6);
        try std.testing.expectEqual(@as(i64, 2048), obj.get("max_tokens").?.integer);
    }

    // 3. Partial sampling => only the set fields are emitted.
    {
        const body = try buildChatRequestJson(a, "m", "w1", null, .{}, &history, .{ .top_k = 0 });
        defer a.free(body);
        try std.testing.expect(std.mem.indexOf(u8, body, "\"top_k\":0") != null);
        for ([_][]const u8{ "temperature", "top_p", "min_p", "max_tokens" }) |key| {
            if (std.mem.indexOf(u8, body, key) != null) return error.TestUnexpectedResult;
        }
        var parsed = try std.json.parseFromSlice(std.json.Value, a, body, .{});
        defer parsed.deinit();
        try std.testing.expectEqual(@as(i64, 0), parsed.value.object.get("top_k").?.integer);
    }

    // 4. `isEmpty` reflects all-null vs any-set.
    try std.testing.expect((SamplingParams{}).isEmpty());
    try std.testing.expect(!(SamplingParams{ .min_p = 0.0 }).isEmpty());
}

test "mcp_native_worker: stale board follow-ups are pruned once read, newer kept, direct commands never pruned" {
    const mcp_board = @import("board.zig");
    const a = std.testing.allocator;
    const io = std.testing.io;

    var board = mcp_board.Board.init(a, io);
    defer board.deinit();

    const HooksBridge = struct {
        b: *mcp_board.Board,
        fn post(raw: *anyopaque, alloc: std.mem.Allocator, agent: []const u8, text: []const u8, _: DeliveryMode) anyerror![]u8 {
            const self: *@This() = @ptrCast(@alignCast(raw));
            var r = try self.b.post(agent, text);
            defer r.deinit(self.b.allocator);
            return std.fmt.allocPrint(alloc, "{{\"seq\":{d},\"head\":{d},\"steered\":0,\"woken\":0,\"queued\":0,\"failed\":0}}", .{ r.seq, r.head });
        }
        fn read(raw: *anyopaque, alloc: std.mem.Allocator, since: u64, limit: usize) anyerror![]u8 {
            const self: *@This() = @ptrCast(@alignCast(raw));
            return self.b.readJson(alloc, since, limit);
        }
        fn unread(raw: *anyopaque, since_seq: u64, self_agent: []const u8) UnreadInfo {
            const self: *@This() = @ptrCast(@alignCast(raw));
            const info = self.b.unreadInfo(since_seq, self_agent);
            return .{ .head = info.head, .unread_from_others = info.unread_from_others, .clear_gen = info.clear_gen };
        }
    };
    var hb: HooksBridge = .{ .b = &board };
    const hooks: BoardHooks = .{
        .ctx = &hb,
        .postFn = HooksBridge.post,
        .readFn = HooksBridge.read,
        .unreadInfoFn = HooksBridge.unread,
    };

    var abort_pipe: [2]posix.fd_t = undefined;
    try std.testing.expectEqual(@as(c_int, 0), std.c.pipe(&abort_pipe));
    var tel: Telemetry = .{ .allocator = a, .io = io };
    defer tel.deinit();

    var nw: NativeWorker = .{
        .allocator = a,
        .io = io,
        .tel = &tel,
        .worker_id = try a.dupe(u8, "wprune"),
        .worker_name = try a.dupe(u8, "alice"),
        .cwd = try a.dupe(u8, "/tmp"),
        .model = try a.dupe(u8, "mock"),
        .sushi_url = try a.dupe(u8, "http://127.0.0.1:1"),
        .api_key = null,
        .thinking = null,
        .system_prompt_text = try a.dupe(u8, "sys"),
        .allow = .{},
        .board_hooks = hooks,
        .max_turns = 8,
        .abort_pipe = abort_pipe,
    };
    defer {
        _ = std.c.close(nw.abort_pipe[0]);
        _ = std.c.close(nw.abort_pipe[1]);
        for (nw.steer_queue.items) |m| a.free(m.text);
        nw.steer_queue.deinit(a);
        for (nw.follow_up_queue.items) |m| a.free(m.text);
        nw.follow_up_queue.deinit(a);
        a.free(nw.worker_id);
        a.free(nw.worker_name);
        a.free(nw.cwd);
        a.free(nw.model);
        a.free(nw.sushi_url);
        a.free(nw.system_prompt_text);
    }

    // Worker is `.running` by default -> `.follow_up` deliveries queue instead of waking.
    try std.testing.expectEqual(WorkerState.running, tel.state);

    // (a) Stale board follow_up: queued at seq #1, then the worker reads past #1 -> pruned, no re-wake.
    var p1 = try board.post("bob", "@alice stale ping");
    defer p1.deinit(a);
    try std.testing.expectEqual(@as(u64, 1), p1.seq);
    const out1 = try nw.deliverBoardMessageWithSeq(p1.seq, p1.clear_gen, "[Board #1 from @bob]\n@alice stale ping", .follow_up);
    try std.testing.expectEqual(NativeWorker.DeliverOutcome.queued, out1);
    try std.testing.expectEqual(@as(usize, 1), nw.queuedFollowUps());

    // Retried delivery of the SAME seq must not duplicate the queued item.
    const dup1 = try nw.deliverBoardMessageWithSeq(p1.seq, p1.clear_gen, "[Board #1 from @bob]\n@alice stale ping", .follow_up);
    try std.testing.expectEqual(NativeWorker.DeliverOutcome.queued, dup1);
    try std.testing.expectEqual(@as(usize, 1), nw.queuedFollowUps());

    // Worker reads the board (advances `last_seen_board_seq` to #1) -> stale follow_up pruned.
    var read_args = try std.json.parseFromSlice(std.json.Value, a, "{\"since\":0,\"limit\":10}", .{});
    defer read_args.deinit();
    const read_res = try nw.execBoardRead(read_args.value.object);
    defer a.free(read_res.output);
    try std.testing.expectEqual(@as(u64, 1), nw.last_seen_board_seq);
    try std.testing.expectEqual(@as(usize, 0), nw.queuedFollowUps());

    // (b) Newer board follow_up (#2, unread) IS preserved.
    var p2 = try board.post("bob", "@alice fresh ping");
    defer p2.deinit(a);
    try std.testing.expectEqual(@as(u64, 2), p2.seq);
    const out2 = try nw.deliverBoardMessageWithSeq(p2.seq, p2.clear_gen, "[Board #2 from @bob]\n@alice fresh ping", .follow_up);
    try std.testing.expectEqual(NativeWorker.DeliverOutcome.queued, out2);
    try std.testing.expectEqual(@as(usize, 1), nw.queuedFollowUps());
    // Pruning with the current cursor must keep it (2 > 1).
    try std.testing.expectEqual(@as(usize, 0), nw.pruneStaleBoardMailbox());
    try std.testing.expectEqual(@as(usize, 1), nw.queuedFollowUps());

    // (c) Direct (non-board) follow_up / steer are NEVER pruned, even after reading past everything.
    const direct_id = try nw.followUp("direct user follow-up");
    defer a.free(direct_id);
    const direct_steer_id = try nw.steer("direct user steer");
    defer a.free(direct_steer_id);
    try std.testing.expectEqual(@as(usize, 2), nw.queuedFollowUps());
    try std.testing.expectEqual(@as(usize, 1), nw.queuedSteers());

    var read2_args = try std.json.parseFromSlice(std.json.Value, a, "{\"since\":1,\"limit\":10}", .{});
    defer read2_args.deinit();
    const read2_res = try nw.execBoardRead(read2_args.value.object);
    defer a.free(read2_res.output);
    try std.testing.expectEqual(@as(u64, 2), nw.last_seen_board_seq);

    // Board #2 is now read -> pruned; the two direct commands survive untouched.
    try std.testing.expectEqual(@as(usize, 1), nw.queuedFollowUps());
    try std.testing.expectEqual(@as(usize, 1), nw.queuedSteers());

    const popped = nw.popNextFollowUp().?;
    defer a.free(popped.text);
    try std.testing.expect(popped.board_seq == null);
    try std.testing.expectEqualStrings("direct user follow-up", popped.text);

    const popped_steer = nw.popNextSteer().?;
    defer a.free(popped_steer.text);
    try std.testing.expect(popped_steer.board_seq == null);
    try std.testing.expectEqualStrings("direct user steer", popped_steer.text);

    // A board steer tagged at an already-read seq is pruned too.
    const out3 = try nw.deliverBoardMessageWithSeq(1, p1.clear_gen, "[Board #1 from @bob]\n@alice stale ping", .auto);
    try std.testing.expectEqual(NativeWorker.DeliverOutcome.steered, out3);
    try std.testing.expectEqual(@as(usize, 1), nw.queuedSteers());
    try std.testing.expectEqual(@as(usize, 1), nw.pruneStaleBoardMailbox());
    try std.testing.expectEqual(@as(usize, 0), nw.queuedSteers());
}

test "mcp_native_worker: grep allowlist parsing, literal/case-insensitive/extension search, confinement, and truncation" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    // 1. Allowlist: default (empty tools) enables grep; explicit list selects it; `search` is an alias.
    try std.testing.expect(ToolAllowlist.parse(null, false).grep);
    try std.testing.expect(ToolAllowlist.parse("   ", false).grep);
    {
        const allow = ToolAllowlist.parse("read_file,grep,board_post", true);
        try std.testing.expect(allow.read_file);
        try std.testing.expect(allow.grep);
        try std.testing.expect(allow.board_post);
        try std.testing.expect(!allow.bash);
        try std.testing.expect(!allow.edit_file);
        try std.testing.expect(!allow.board_read);
        try std.testing.expect(allow.isAllowed("grep"));
        try std.testing.expect(!allow.isAllowed("bash"));
        try std.testing.expect(allow.anyEnabled());
    }
    {
        const alias = ToolAllowlist.parse("search", false);
        try std.testing.expect(alias.grep);
        try std.testing.expect(!alias.read_file);
        try std.testing.expect(!alias.bash);
    }
    {
        const none = ToolAllowlist.parse("read_file", false);
        try std.testing.expect(!none.grep);
    }
    // grep schema is emitted only when enabled.
    {
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(a);
        try appendToolsJson(a, &buf, ToolAllowlist.parse("grep", false));
        try std.testing.expect(std.mem.indexOf(u8, buf.items, "\"name\":\"grep\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, buf.items, "\"name\":\"bash\"") == null);
        var buf2: std.ArrayList(u8) = .empty;
        defer buf2.deinit(a);
        try appendToolsJson(a, &buf2, ToolAllowlist.parse("read_file", false));
        try std.testing.expect(std.mem.indexOf(u8, buf2.items, "\"name\":\"grep\"") == null);
    }
    // System prompt advertises grep only when enabled.
    {
        const with_grep = try buildSystemPrompt(a, "w", "/ws", ToolAllowlist.parse("grep", false), null, null);
        defer a.free(with_grep);
        try std.testing.expect(std.mem.indexOf(u8, with_grep, "`grep`") != null);
        const without = try buildSystemPrompt(a, "w", "/ws", ToolAllowlist.parse("read_file", false), null, null);
        defer a.free(without);
        try std.testing.expect(std.mem.indexOf(u8, without, "`grep`") == null);
    }

    // 2. Workspace fixture.
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_real = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_real);

    try tmp.dir.createDirPath(io, "src");
    try tmp.dir.createDirPath(io, ".git");
    try tmp.dir.createDirPath(io, ".ssh");
    try tmp.dir.createDirPath(io, "node_modules/pkg");
    const fixtures = [_]struct { parts: []const []const u8, body: []const u8 }{
        .{ .parts = &.{ root_real, "src", "main.zig" }, .body = "const std = @import(\"std\");\nconst needle = 1;\n" },
        .{ .parts = &.{ root_real, "src", "notes.txt" }, .body = "NEEDLE upper\nneedle lower\n" },
        .{ .parts = &.{ root_real, ".git", "config" }, .body = "needle in git\n" },
        .{ .parts = &.{ root_real, ".ssh", "config" }, .body = "needle in ssh\n" },
        .{ .parts = &.{ root_real, "node_modules", "pkg", "index.js" }, .body = "needle in modules\n" },
        .{ .parts = &.{ root_real, "blob.bin" }, .body = "needle\x00binary\n" },
        .{ .parts = &.{ root_real, "many.txt" }, .body = "needle 1\nneedle 2\nneedle 3\nneedle 4\nneedle 5\n" },
    };
    for (fixtures) |fx| {
        const p = try std.fs.path.join(a, fx.parts);
        defer a.free(p);
        try mcp_http.writeFileAtomic(a, io, p, fx.body);
    }

    // 3. Literal directory search: hits real sources, skips `.git`, `.ssh`, `node_modules`, and binary files.
    {
        var parsed = try std.json.parseFromSlice(std.json.Value, a, "{\"pattern\":\"needle\"}", .{});
        defer parsed.deinit();
        const res = try execGrep(a, io, root_real, parsed.value.object);
        defer a.free(res.output);
        try std.testing.expect(!res.is_error);
        try std.testing.expect(std.mem.indexOf(u8, res.output, "src/main.zig:2: const needle = 1;") != null);
        try std.testing.expect(std.mem.indexOf(u8, res.output, "src/notes.txt:2: needle lower") != null);
        try std.testing.expect(std.mem.indexOf(u8, res.output, ".git/config") == null);
        try std.testing.expect(std.mem.indexOf(u8, res.output, ".ssh/config") == null);
        try std.testing.expect(std.mem.indexOf(u8, res.output, "node_modules") == null);
        try std.testing.expect(std.mem.indexOf(u8, res.output, "blob.bin") == null);
    }

    // 4. Case-insensitive search finds the upper-case line too.
    {
        var parsed = try std.json.parseFromSlice(std.json.Value, a, "{\"pattern\":\"needle\",\"case_insensitive\":true,\"path\":\"src/notes.txt\"}", .{});
        defer parsed.deinit();
        const res = try execGrep(a, io, root_real, parsed.value.object);
        defer a.free(res.output);
        try std.testing.expect(!res.is_error);
        try std.testing.expect(std.mem.indexOf(u8, res.output, "src/notes.txt:1: NEEDLE upper") != null);
        try std.testing.expect(std.mem.indexOf(u8, res.output, "src/notes.txt:2: needle lower") != null);
    }

    // 5. Case-sensitive search on the same file only finds the lower-case line.
    {
        var parsed = try std.json.parseFromSlice(std.json.Value, a, "{\"pattern\":\"needle\",\"path\":\"src/notes.txt\"}", .{});
        defer parsed.deinit();
        const res = try execGrep(a, io, root_real, parsed.value.object);
        defer a.free(res.output);
        try std.testing.expect(std.mem.indexOf(u8, res.output, "NEEDLE upper") == null);
        try std.testing.expect(std.mem.indexOf(u8, res.output, "src/notes.txt:2: needle lower") != null);
    }

    // 6. Extension filter (both `.zig` and bare `zig` forms).
    for ([_][]const u8{ ".zig", "zig" }) |ext| {
        const args_json = try std.fmt.allocPrint(a, "{{\"pattern\":\"needle\",\"extension\":\"{s}\"}}", .{ext});
        defer a.free(args_json);
        var parsed = try std.json.parseFromSlice(std.json.Value, a, args_json, .{});
        defer parsed.deinit();
        const res = try execGrep(a, io, root_real, parsed.value.object);
        defer a.free(res.output);
        try std.testing.expect(std.mem.indexOf(u8, res.output, "src/main.zig:2:") != null);
        try std.testing.expect(std.mem.indexOf(u8, res.output, "notes.txt") == null);
        try std.testing.expect(std.mem.indexOf(u8, res.output, "many.txt") == null);
    }

    // 7. Single-file `path` searches only that file.
    {
        var parsed = try std.json.parseFromSlice(std.json.Value, a, "{\"pattern\":\"needle\",\"path\":\"src/main.zig\"}", .{});
        defer parsed.deinit();
        const res = try execGrep(a, io, root_real, parsed.value.object);
        defer a.free(res.output);
        try std.testing.expect(std.mem.indexOf(u8, res.output, "src/main.zig:2: const needle = 1;") != null);
        try std.testing.expect(std.mem.indexOf(u8, res.output, "notes.txt") == null);
    }

    // 8. Path traversal and outside-absolute paths are refused.
    for ([_][]const u8{ "../", "../etc", "/etc/passwd", "src/../../etc" }) |bad| {
        const args_json = try std.fmt.allocPrint(a, "{{\"pattern\":\"needle\",\"path\":\"{s}\"}}", .{bad});
        defer a.free(args_json);
        var parsed = try std.json.parseFromSlice(std.json.Value, a, args_json, .{});
        defer parsed.deinit();
        const res = try execGrep(a, io, root_real, parsed.value.object);
        defer a.free(res.output);
        try std.testing.expect(res.is_error);
        try std.testing.expect(std.mem.indexOf(u8, res.output, "error: refused") != null);
    }

    // 9. `max_matches` truncation with the `(truncated)` footer.
    {
        var parsed = try std.json.parseFromSlice(std.json.Value, a, "{\"pattern\":\"needle\",\"path\":\"many.txt\",\"max_matches\":2}", .{});
        defer parsed.deinit();
        const res = try execGrep(a, io, root_real, parsed.value.object);
        defer a.free(res.output);
        try std.testing.expect(std.mem.indexOf(u8, res.output, "many.txt:1: needle 1") != null);
        try std.testing.expect(std.mem.indexOf(u8, res.output, "many.txt:2: needle 2") != null);
        try std.testing.expect(std.mem.indexOf(u8, res.output, "many.txt:3:") == null);
        try std.testing.expect(std.mem.indexOf(u8, res.output, "(truncated)") != null);
    }

    // 10. Argument validation: missing/empty/oversized pattern and bad types.
    {
        var parsed = try std.json.parseFromSlice(std.json.Value, a, "{}", .{});
        defer parsed.deinit();
        const res = try execGrep(a, io, root_real, parsed.value.object);
        defer a.free(res.output);
        try std.testing.expect(res.is_error);
        try std.testing.expect(std.mem.indexOf(u8, res.output, "'pattern' must be a string") != null);
    }
    {
        var parsed = try std.json.parseFromSlice(std.json.Value, a, "{\"pattern\":\"\"}", .{});
        defer parsed.deinit();
        const res = try execGrep(a, io, root_real, parsed.value.object);
        defer a.free(res.output);
        try std.testing.expect(res.is_error);
        try std.testing.expect(std.mem.indexOf(u8, res.output, "must be non-empty") != null);
    }
    {
        const long = try a.alloc(u8, GREP_MAX_PATTERN_BYTES + 1);
        defer a.free(long);
        @memset(long, 'x');
        const args_json = try std.fmt.allocPrint(a, "{{\"pattern\":\"{s}\"}}", .{long});
        defer a.free(args_json);
        var parsed = try std.json.parseFromSlice(std.json.Value, a, args_json, .{});
        defer parsed.deinit();
        const res = try execGrep(a, io, root_real, parsed.value.object);
        defer a.free(res.output);
        try std.testing.expect(res.is_error);
        try std.testing.expect(std.mem.indexOf(u8, res.output, "<= 256 bytes") != null);
    }
    {
        var parsed = try std.json.parseFromSlice(std.json.Value, a, "{\"pattern\":\"needle\",\"case_insensitive\":\"yes\"}", .{});
        defer parsed.deinit();
        const res = try execGrep(a, io, root_real, parsed.value.object);
        defer a.free(res.output);
        try std.testing.expect(res.is_error);
        try std.testing.expect(std.mem.indexOf(u8, res.output, "'case_insensitive' must be a boolean") != null);
    }

    // 11. No matches reports cleanly (not an error).
    {
        var parsed = try std.json.parseFromSlice(std.json.Value, a, "{\"pattern\":\"zzz_absent_zzz\"}", .{});
        defer parsed.deinit();
        const res = try execGrep(a, io, root_real, parsed.value.object);
        defer a.free(res.output);
        try std.testing.expect(!res.is_error);
        try std.testing.expect(std.mem.indexOf(u8, res.output, "no matches for") != null);
    }

    // 12. Long lines are truncated to GREP_MAX_LINE_BYTES.
    {
        const long_line = try a.alloc(u8, 600);
        defer a.free(long_line);
        @memset(long_line, 'a');
        @memcpy(long_line[0..6], "needle");
        const body = try std.fmt.allocPrint(a, "{s}\n", .{long_line});
        defer a.free(body);
        const wide_path = try std.fs.path.join(a, &.{ root_real, "wide.txt" });
        defer a.free(wide_path);
        try mcp_http.writeFileAtomic(a, io, wide_path, body);

        var parsed = try std.json.parseFromSlice(std.json.Value, a, "{\"pattern\":\"needle\",\"path\":\"wide.txt\"}", .{});
        defer parsed.deinit();
        const res = try execGrep(a, io, root_real, parsed.value.object);
        defer a.free(res.output);
        const first_nl = std.mem.indexOfScalar(u8, res.output, '\n').?;
        try std.testing.expect(first_nl <= GREP_MAX_LINE_BYTES + 32);
    }

    // 13. Single-file `extension` filter is respected, and >1 MiB single files report an explicit skip message.
    {
        var parsed = try std.json.parseFromSlice(std.json.Value, a, "{\"pattern\":\"needle\",\"path\":\"src/main.zig\",\"extension\":\".txt\"}", .{});
        defer parsed.deinit();
        const res = try execGrep(a, io, root_real, parsed.value.object);
        defer a.free(res.output);
        try std.testing.expect(!res.is_error);
        try std.testing.expect(std.mem.indexOf(u8, res.output, "no matches for") != null);
    }
    {
        const huge = try a.alloc(u8, GREP_MAX_FILE_BYTES + 16);
        defer a.free(huge);
        @memset(huge, 'a');
        @memcpy(huge[0..6], "needle");
        const huge_path = try std.fs.path.join(a, &.{ root_real, "huge.txt" });
        defer a.free(huge_path);
        try mcp_http.writeFileAtomic(a, io, huge_path, huge);

        var parsed = try std.json.parseFromSlice(std.json.Value, a, "{\"pattern\":\"needle\",\"path\":\"huge.txt\"}", .{});
        defer parsed.deinit();
        const res = try execGrep(a, io, root_real, parsed.value.object);
        defer a.free(res.output);
        try std.testing.expect(!res.is_error);
        try std.testing.expect(std.mem.indexOf(u8, res.output, "skipped huge.txt: file exceeds") != null);
    }

    // 14. Regression test (P1): repeated truncated nested `execGrep` calls must NEVER leak subdir FDs.
    {
        try tmp.dir.createDirPath(io, "nest/d1/d2/d3/d4");
        const deep_hit = try std.fs.path.join(a, &.{ root_real, "nest", "d1", "d2", "d3", "d4", "hit.txt" });
        defer a.free(deep_hit);
        try mcp_http.writeFileAtomic(a, io, deep_hit, "deep_needle_1\ndeep_needle_2\n");

        var probe_before: [2]posix.fd_t = undefined;
        try std.testing.expectEqual(@as(c_int, 0), std.c.pipe(&probe_before));
        const fd_before = probe_before[0];
        _ = std.c.close(probe_before[0]);
        _ = std.c.close(probe_before[1]);

        var parsed = try std.json.parseFromSlice(std.json.Value, a, "{\"pattern\":\"deep_needle\",\"path\":\"nest\",\"max_matches\":1}", .{});
        defer parsed.deinit();
        for (0..320) |_| {
            const res = try execGrep(a, io, root_real, parsed.value.object);
            defer a.free(res.output);
            try std.testing.expect(!res.is_error);
            try std.testing.expect(std.mem.indexOf(u8, res.output, "(truncated)") != null);
        }

        var probe_after: [2]posix.fd_t = undefined;
        try std.testing.expectEqual(@as(c_int, 0), std.c.pipe(&probe_after));
        const fd_after = probe_after[0];
        _ = std.c.close(probe_after[0]);
        _ = std.c.close(probe_after[1]);
        // Without `while (walker.stack.items.len > 1) walker.leave(io)`, 320 * 4 = 1280 FDs leak here.
        try std.testing.expect(fd_after <= fd_before + 4);
    }
}

extern "c" fn mkfifo(path: [*:0]const u8, mode: std.c.mode_t) c_int;

test "mcp_native_worker: FIFO paths are refused without blocking by read_file, edit_file, grep, and write targets" {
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

    // read_file refuses the FIFO immediately instead of parking on open(2).
    {
        var parsed = try std.json.parseFromSlice(std.json.Value, a, "{\"path\":\"pipe\"}", .{});
        defer parsed.deinit();
        const res = try execReadFile(a, io, root_real, parsed.value.object);
        defer a.free(res.output);
        try std.testing.expect(res.is_error);
        try std.testing.expect(std.mem.indexOf(u8, res.output, "not a regular file") != null);
    }

    // edit_file refuses both the create and the edit paths.
    for ([_][]const u8{
        "{\"path\":\"pipe\",\"old_string\":\"\",\"new_string\":\"x\"}",
        "{\"path\":\"pipe\",\"old_string\":\"a\",\"new_string\":\"b\"}",
    }) |args_json| {
        var parsed = try std.json.parseFromSlice(std.json.Value, a, args_json, .{});
        defer parsed.deinit();
        const res = try execEditFile(a, io, root_real, parsed.value.object);
        defer a.free(res.output);
        try std.testing.expect(res.is_error);
        try std.testing.expect(std.mem.indexOf(u8, res.output, "not a regular file") != null);
    }

    // grep refuses the FIFO as a single-file target and skips it during a directory walk.
    {
        var parsed = try std.json.parseFromSlice(std.json.Value, a, "{\"pattern\":\"needle\",\"path\":\"pipe\"}", .{});
        defer parsed.deinit();
        const res = try execGrep(a, io, root_real, parsed.value.object);
        defer a.free(res.output);
        try std.testing.expect(res.is_error);
        try std.testing.expect(std.mem.indexOf(u8, res.output, "not a regular file") != null);
    }
    {
        const ok_path = try std.fs.path.join(a, &.{ root_real, "ok.txt" });
        defer a.free(ok_path);
        try mcp_http.writeFileAtomic(a, io, ok_path, "needle\n");
        var parsed = try std.json.parseFromSlice(std.json.Value, a, "{\"pattern\":\"needle\"}", .{});
        defer parsed.deinit();
        const res = try execGrep(a, io, root_real, parsed.value.object);
        defer a.free(res.output);
        try std.testing.expect(!res.is_error);
        try std.testing.expect(std.mem.indexOf(u8, res.output, "ok.txt:1: needle") != null);
        try std.testing.expect(std.mem.indexOf(u8, res.output, "pipe") == null);
    }
}

test "mcp_native_worker: confineCodingWriteTarget never double-frees or leaks under OOM" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_real = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_real);

    var fail_index: usize = 0;
    while (fail_index < 24) : (fail_index += 1) {
        var failing = std.testing.FailingAllocator.init(a, .{ .fail_index = fail_index });
        const fa = failing.allocator();
        const res = confineCodingWriteTarget(fa, io, root_real, "newdir/newfile") catch |err| {
            try std.testing.expectEqual(error.OutOfMemory, err);
            try std.testing.expectEqual(failing.allocated_bytes, failing.freed_bytes);
            continue;
        };
        switch (res) {
            .ok => |p| fa.free(p),
            .refused => return error.TestUnexpectedResult,
        }
        try std.testing.expectEqual(failing.allocated_bytes, failing.freed_bytes);
    }
}

test "mcp_native_worker: repeated SSE function.name chunks replace instead of appending" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    var tel: Telemetry = .{ .allocator = a, .io = io };
    defer tel.deinit();
    var acc: SseTurnAcc = .{ .allocator = a, .io = io, .tel = &tel };
    defer acc.deinit();

    const chunk = "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"function\":{\"name\":\"read_file\",\"arguments\":\"{\"}}]}}]}";
    try std.testing.expect(try SseTurnAcc.onLine(@ptrCast(&acc), chunk));
    try std.testing.expect(try SseTurnAcc.onLine(@ptrCast(&acc), chunk));
    try std.testing.expectEqual(@as(usize, 1), acc.tool_calls.items.len);
    try std.testing.expectEqualStrings("read_file", acc.tool_calls.items[0].name.items);
    try std.testing.expectEqualStrings("call_1", acc.tool_calls.items[0].id.items);
}

test "mcp_native_worker: deliverBoardMessageWithSeq frees msg_copy when a queue append hits OOM" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    var abort_pipe: [2]posix.fd_t = undefined;
    try std.testing.expectEqual(@as(c_int, 0), std.c.pipe(&abort_pipe));
    var tel: Telemetry = .{ .allocator = a, .io = io };
    defer tel.deinit();
    var nw: NativeWorker = .{
        .allocator = a,
        .io = io,
        .tel = &tel,
        .worker_id = try a.dupe(u8, "w1"),
        .worker_name = try a.dupe(u8, "alice"),
        .cwd = try a.dupe(u8, "/tmp"),
        .model = try a.dupe(u8, "mock"),
        .sushi_url = try a.dupe(u8, "http://127.0.0.1:1"),
        .system_prompt_text = try a.dupe(u8, "sys"),
        .allow = .{},
        .api_key = null,
        .thinking = null,
        .board_hooks = null,
        .max_turns = 8,
        .abort_pipe = abort_pipe,
    };
    defer {
        _ = std.c.close(nw.abort_pipe[0]);
        _ = std.c.close(nw.abort_pipe[1]);
        for (nw.steer_queue.items) |m| a.free(m.text);
        nw.steer_queue.deinit(a);
        for (nw.follow_up_queue.items) |m| a.free(m.text);
        nw.follow_up_queue.deinit(a);
        a.free(nw.worker_id);
        a.free(nw.worker_name);
        a.free(nw.cwd);
        a.free(nw.model);
        a.free(nw.sushi_url);
        a.free(nw.system_prompt_text);
    }

    // fail_index = 1: the `msg_copy` dupe succeeds, the queue append allocation fails.
    for ([_]DeliveryMode{ .steer, .follow_up }) |mode| {
        tel.state = .running;
        var failing = std.testing.FailingAllocator.init(a, .{ .fail_index = 1 });
        nw.allocator = failing.allocator();
        try std.testing.expectError(error.OutOfMemory, nw.deliverBoardMessageWithSeq(0, 0, "hello", mode));
        nw.allocator = a;
        try std.testing.expectEqual(failing.allocated_bytes, failing.freed_bytes);
        try std.testing.expectEqual(@as(usize, 0), nw.steer_queue.items.len);
        try std.testing.expectEqual(@as(usize, 0), nw.follow_up_queue.items.len);
    }
}

test "mcp_native_worker: deliverBoardMessageWithSeqFiltered enforces StateFilter atomically" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    var abort_pipe: [2]posix.fd_t = undefined;
    try std.testing.expectEqual(@as(c_int, 0), std.c.pipe(&abort_pipe));
    var tel: Telemetry = .{ .allocator = a, .io = io };
    defer tel.deinit();

    var log_tmp = std.testing.tmpDir(.{});
    defer log_tmp.cleanup();
    const log_dir = try log_tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(log_dir);
    var env_guard = try worker_log.EnvLogDirGuard.set(a, log_dir);
    defer env_guard.restore();
    try tel.initLog("w1", "alice");

    var nw: NativeWorker = .{
        .allocator = a,
        .io = io,
        .tel = &tel,
        .worker_id = try a.dupe(u8, "w1"),
        .worker_name = try a.dupe(u8, "alice"),
        .cwd = try a.dupe(u8, "/tmp"),
        .model = try a.dupe(u8, "mock"),
        .sushi_url = try a.dupe(u8, "http://127.0.0.1:1"),
        .system_prompt_text = try a.dupe(u8, "sys"),
        .allow = .{},
        .api_key = null,
        .thinking = null,
        .board_hooks = null,
        .max_turns = 8,
        .abort_pipe = abort_pipe,
    };
    defer {
        _ = std.c.close(nw.abort_pipe[0]);
        _ = std.c.close(nw.abort_pipe[1]);
        for (nw.steer_queue.items) |m| a.free(m.text);
        nw.steer_queue.deinit(a);
        for (nw.follow_up_queue.items) |m| a.free(m.text);
        nw.follow_up_queue.deinit(a);
        a.free(nw.worker_id);
        a.free(nw.worker_name);
        a.free(nw.cwd);
        a.free(nw.model);
        a.free(nw.sushi_url);
        a.free(nw.system_prompt_text);
    }

    // 1. `.only_running` on `.idle` -> `.skipped` (state unchanged, 0 queued, 0 logs, 0 leaks).
    tel.state = .idle;
    try std.testing.expectEqual(NativeWorker.DeliverOutcome.skipped, try nw.deliverBoardMessageWithSeqFiltered(1, 0, "ping", .auto, .only_running));
    try std.testing.expectEqual(NativeWorker.DeliverOutcome.skipped, try nw.deliverBoardMessageWithSeqFiltered(2, 0, "ping", .follow_up, .only_running));
    try std.testing.expectEqual(WorkerState.idle, tel.state);
    try std.testing.expectEqual(@as(usize, 0), nw.steer_queue.items.len);
    try std.testing.expectEqual(@as(usize, 0), nw.follow_up_queue.items.len);

    // 2. `.only_running` on `.@"error"` -> `.skipped` (state and error/abort flags untouched, 0 queued, 0 leaks).
    tel.state = .@"error";
    tel.run_had_error = true;
    tel.aborted = true;
    try std.testing.expectEqual(NativeWorker.DeliverOutcome.skipped, try nw.deliverBoardMessageWithSeqFiltered(3, 0, "ping", .auto, .only_running));
    try std.testing.expectEqual(WorkerState.@"error", tel.state);
    try std.testing.expect(tel.run_had_error);
    try std.testing.expect(tel.aborted);
    try std.testing.expectEqual(@as(usize, 0), nw.steer_queue.items.len);
    try std.testing.expectEqual(@as(usize, 0), nw.follow_up_queue.items.len);

    // 3. `.only_idle` on `.running` -> `.skipped` (never steers or queues a running worker).
    tel.state = .running;
    try std.testing.expectEqual(NativeWorker.DeliverOutcome.skipped, try nw.deliverBoardMessageWithSeqFiltered(4, 0, "ping", .auto, .only_idle));
    try std.testing.expectEqual(NativeWorker.DeliverOutcome.skipped, try nw.deliverBoardMessageWithSeqFiltered(5, 0, "ping", .follow_up, .only_idle));
    try std.testing.expectEqual(WorkerState.running, tel.state);
    try std.testing.expectEqual(@as(usize, 0), nw.steer_queue.items.len);
    try std.testing.expectEqual(@as(usize, 0), nw.follow_up_queue.items.len);

    // 4. `.exited` is never woken or steered under any filter.
    tel.state = .exited;
    for ([_]NativeWorker.StateFilter{ .any, .only_running, .only_idle }) |f| {
        try std.testing.expectEqual(NativeWorker.DeliverOutcome.exited, try nw.deliverBoardMessageWithSeqFiltered(6, 0, "ping", .auto, f));
    }
    try std.testing.expectEqual(WorkerState.exited, tel.state);
    try std.testing.expectEqual(@as(usize, 0), nw.steer_queue.items.len);
    try std.testing.expectEqual(@as(usize, 0), nw.follow_up_queue.items.len);

    // None of the skipped/exited attempts above should have written a board log entry.
    {
        const log_json = try tel.getLog().?.queryJsonWithLive(a, "w1", "alice", .board, 0, 50, null);
        defer a.free(log_json);
        var p = try std.json.parseFromSlice(std.json.Value, a, log_json, .{});
        defer p.deinit();
        try std.testing.expectEqual(@as(usize, 0), p.value.object.get("entries").?.array.items.len);
    }

    // 5. `.only_idle` on `.@"error"` -> `.woken` (resets state/flags and queues follow-up).
    tel.state = .@"error";
    tel.run_had_error = true;
    tel.aborted = true;
    try std.testing.expectEqual(NativeWorker.DeliverOutcome.woken, try nw.deliverBoardMessageWithSeqFiltered(7, 0, "wake-err", .auto, .only_idle));
    try std.testing.expectEqual(WorkerState.running, tel.state);
    try std.testing.expect(!tel.run_had_error);
    try std.testing.expect(!tel.aborted);
    try std.testing.expectEqual(@as(usize, 0), nw.steer_queue.items.len);
    try std.testing.expectEqual(@as(usize, 1), nw.follow_up_queue.items.len);

    // 6. `.only_running` on `.running` steers (`.auto`) / queues (`.follow_up`).
    try std.testing.expectEqual(NativeWorker.DeliverOutcome.steered, try nw.deliverBoardMessageWithSeqFiltered(8, 0, "steer-run", .auto, .only_running));
    try std.testing.expectEqual(NativeWorker.DeliverOutcome.queued, try nw.deliverBoardMessageWithSeqFiltered(9, 0, "queue-run", .follow_up, .only_running));
    try std.testing.expectEqual(@as(usize, 1), nw.steer_queue.items.len);
    try std.testing.expectEqual(@as(usize, 2), nw.follow_up_queue.items.len);
}

test "mcp_native_worker: rollbackHistoryTo unwinds assistant tool_calls and partial tool results without leaking" {
    const a = std.testing.allocator;

    var history: std.ArrayList(HistoryMsg) = .empty;
    defer {
        for (history.items) |m| m.deinit(a);
        history.deinit(a);
    }
    try history.append(a, .{ .system = try a.dupe(u8, "sys") });
    try history.append(a, .{ .user = try a.dupe(u8, "prompt") });

    // Case 1: OOM mid-batch after 1 partial `.tool` result was appended.
    {
        const calls = try a.alloc(ToolCall, 2);
        calls[0] = .{
            .id = try a.dupe(u8, "call_1"),
            .name = try a.dupe(u8, "read_file"),
            .arguments = try a.dupe(u8, "{\"path\":\"a\"}"),
        };
        calls[1] = .{
            .id = try a.dupe(u8, "call_2"),
            .name = try a.dupe(u8, "read_file"),
            .arguments = try a.dupe(u8, "{\"path\":\"b\"}"),
        };
        try history.append(a, .{ .assistant = .{
            .content = try a.dupe(u8, "checking files"),
            .tool_calls = calls,
        } });
        const asst_idx = history.items.len - 1;
        try history.append(a, .{ .tool = .{
            .tool_call_id = try a.dupe(u8, "call_1"),
            .content = try a.dupe(u8, "partial ok"),
        } });

        rollbackHistoryTo(a, &history, asst_idx);
        try std.testing.expectEqual(@as(usize, 2), history.items.len);
        try std.testing.expectEqualStrings("sys", history.items[0].system);
        try std.testing.expectEqualStrings("prompt", history.items[1].user);

        const body = try buildChatRequestJson(a, "m", "w1", null, .{}, history.items, .{});
        defer a.free(body);
        try std.testing.expect(std.mem.indexOf(u8, body, "call_1") == null);
        try std.testing.expect(std.mem.indexOf(u8, body, "call_2") == null);
        try std.testing.expect(std.mem.indexOf(u8, body, "tool_calls") == null);
    }

    // Case 2: OOM on the very first tool call (0 partial `.tool` results appended).
    {
        const calls = try a.alloc(ToolCall, 1);
        calls[0] = .{
            .id = try a.dupe(u8, "call_solo"),
            .name = try a.dupe(u8, "grep"),
            .arguments = try a.dupe(u8, "{\"pattern\":\"x\"}"),
        };
        try history.append(a, .{ .assistant = .{
            .content = null,
            .tool_calls = calls,
        } });
        const asst_idx = history.items.len - 1;

        rollbackHistoryTo(a, &history, asst_idx);
        try std.testing.expectEqual(@as(usize, 2), history.items.len);
    }
}

test "mcp_native_worker: updateTurnBudget live non-interrupting delta, max_turns, bounds, nudge reset, and idle resume" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    // 1. Nudge recalculation helper & top-up limit constant.
    try std.testing.expectEqual(@as(u64, 512), MAX_TURNS_TOPUP_LIMIT);
    try std.testing.expect(!shouldResetNudge(4, 4));
    try std.testing.expect(!shouldResetNudge(8, 10));
    try std.testing.expect(!shouldResetNudge(8, 11));
    try std.testing.expect(shouldResetNudge(9, 42));
    try std.testing.expect(shouldResetNudge(10, 15));

    // 2. Standalone NativeWorker (no thread): test all state transitions & bounds cleanly in <1 ms.
    var abort_pipe: [2]posix.fd_t = undefined;
    try std.testing.expectEqual(@as(c_int, 0), std.c.pipe(&abort_pipe));
    var tel: Telemetry = .{
        .allocator = a,
        .io = io,
        .state = .running,
        .turns = 10,
        .burst_turns = 10,
        .turn_budget = 16,
        .max_turns = 16,
    };
    defer tel.deinit();

    var log_tmp = std.testing.tmpDir(.{});
    defer log_tmp.cleanup();
    const log_dir = try log_tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(log_dir);
    var env_guard = try worker_log.EnvLogDirGuard.set(a, log_dir);
    defer env_guard.restore();
    try tel.initLog("w1", "topup");

    var nw: NativeWorker = .{
        .allocator = a,
        .io = io,
        .tel = &tel,
        .worker_id = try a.dupe(u8, "w1"),
        .worker_name = try a.dupe(u8, "topup"),
        .cwd = try a.dupe(u8, "/tmp"),
        .model = try a.dupe(u8, "mock"),
        .sushi_url = try a.dupe(u8, "http://127.0.0.1:1"),
        .system_prompt_text = try a.dupe(u8, "sys"),
        .allow = .{},
        .api_key = null,
        .thinking = null,
        .board_hooks = null,
        .max_turns = 16,
        .abort_pipe = abort_pipe,
    };
    defer {
        _ = std.c.close(nw.abort_pipe[0]);
        _ = std.c.close(nw.abort_pipe[1]);
        for (nw.steer_queue.items) |m| a.free(m.text);
        nw.steer_queue.deinit(a);
        for (nw.follow_up_queue.items) |m| a.free(m.text);
        nw.follow_up_queue.deinit(a);
        a.free(nw.worker_id);
        a.free(nw.worker_name);
        a.free(nw.cwd);
        a.free(nw.model);
        a.free(nw.sushi_url);
        a.free(nw.system_prompt_text);
    }

    // Invalid bounds & mutually-exclusive validation.
    try std.testing.expectError(error.InvalidTurnBudget, nw.updateTurnBudget(.{}));
    try std.testing.expectError(error.InvalidTurnBudget, nw.updateTurnBudget(.{ .delta = 10, .max_turns = 50 }));
    try std.testing.expectError(error.InvalidTurnBudget, nw.updateTurnBudget(.{ .delta = 0 }));
    try std.testing.expectError(error.InvalidTurnBudget, nw.updateTurnBudget(.{ .delta = 513 }));
    try std.testing.expectError(error.InvalidTurnBudget, nw.updateTurnBudget(.{ .max_turns = 0 }));
    try std.testing.expectError(error.InvalidTurnBudget, nw.updateTurnBudget(.{ .max_turns = 513 }));

    // Live delta while `.running` (even with `resume_if_idle = true`): ZERO interruption, ZERO prompt injection.
    const r1 = try nw.updateTurnBudget(.{ .delta = 32, .resume_if_idle = true });
    try std.testing.expectEqual(WorkerState.running, r1.state);
    try std.testing.expectEqual(@as(u64, 10), r1.burst_turns);
    try std.testing.expectEqual(@as(u64, 48), r1.turn_budget);
    try std.testing.expectEqual(@as(u64, 48), r1.max_turns);
    try std.testing.expect(!r1.resumed);
    try std.testing.expect(!nw.abort_requested);
    try std.testing.expect(!nw.turn_cancel.isCancelled(io));
    try std.testing.expectEqual(@as(usize, 0), nw.steer_queue.items.len);
    try std.testing.expectEqual(@as(usize, 0), nw.follow_up_queue.items.len);

    // Explicit `max_turns` lower than `burst_turns` while running keeps `turn_budget = @max(burst_turns, v)`.
    const r2 = try nw.updateTurnBudget(.{ .max_turns = 6 });
    try std.testing.expectEqual(@as(u64, 6), r2.max_turns);
    try std.testing.expectEqual(@as(u64, 10), r2.turn_budget);
    try std.testing.expectEqual(@as(u64, 6), nw.max_turns);

    // Delta clamps cleanly at `MAX_TURNS_TOPUP_LIMIT` (512).
    const r3 = try nw.updateTurnBudget(.{ .delta = 512 });
    try std.testing.expectEqual(@as(u64, 512), r3.turn_budget);
    try std.testing.expectEqual(@as(u64, 512), r3.max_turns);

    // Positive delta after a steer extension (turn_budget > 512) MUST NEVER shrink turn_budget below old_budget!
    tel.state = .running;
    tel.burst_turns = 515;
    tel.turn_budget = 520;
    tel.max_turns = 512;
    nw.max_turns = 512;
    const r3_ext = try nw.updateTurnBudget(.{ .delta = 32 });
    try std.testing.expectEqual(@as(u64, 520), r3_ext.turn_budget);
    try std.testing.expectEqual(@as(u64, 512), r3_ext.max_turns);
    try std.testing.expectEqual(@as(u64, 515), r3_ext.burst_turns);

    // Idle update without resume sets `turn_budget = v` directly without waking.
    tel.state = .idle;
    tel.burst_turns = 16;
    const r4 = try nw.updateTurnBudget(.{ .max_turns = 12, .resume_if_idle = false });
    try std.testing.expectEqual(WorkerState.idle, r4.state);
    try std.testing.expectEqual(@as(u64, 12), r4.turn_budget);
    try std.testing.expectEqual(@as(u64, 12), r4.max_turns);
    try std.testing.expect(!r4.resumed);
    try std.testing.expectEqual(@as(usize, 0), nw.follow_up_queue.items.len);

    // Idle update WITH `resume_if_idle = true` enqueues wake prompt, resets `burst_turns` to 0 for the fresh burst, and sets `.running`.
    const r5 = try nw.updateTurnBudget(.{ .delta = 64, .resume_if_idle = true });
    try std.testing.expectEqual(WorkerState.running, r5.state);
    try std.testing.expectEqual(@as(u64, 0), r5.burst_turns);
    try std.testing.expectEqual(@as(u64, 76), r5.turn_budget);
    try std.testing.expectEqual(@as(u64, 76), r5.max_turns);
    try std.testing.expect(r5.resumed);
    try std.testing.expectEqual(@as(usize, 1), nw.follow_up_queue.items.len);
    try std.testing.expect(std.mem.indexOf(u8, nw.follow_up_queue.items[0].text, "Turn budget updated to 76 turns.") != null);

    // Lowering `max_turns` below stale `burst_turns` while resuming from `.idle` never leaves `burst_turns > turn_budget`.
    tel.state = .idle;
    tel.burst_turns = 16;
    tel.turn_budget = 16;
    const r5_low = try nw.updateTurnBudget(.{ .max_turns = 10, .resume_if_idle = true });
    try std.testing.expectEqual(WorkerState.running, r5_low.state);
    try std.testing.expectEqual(@as(u64, 0), r5_low.burst_turns);
    try std.testing.expectEqual(@as(u64, 10), r5_low.turn_budget);
    try std.testing.expectEqual(@as(u64, 10), r5_low.max_turns);
    try std.testing.expect(r5_low.resumed);

    // Exited worker returns `error.WorkerNotRunning`.
    tel.state = .exited;
    try std.testing.expectError(error.WorkerNotRunning, nw.updateTurnBudget(.{ .delta = 32 }));

    // Lifecycle log recorded `max_turns_updated`.
    const log_json = try tel.getLog().?.queryJsonWithLive(a, "w1", "topup", .lifecycle, 0, 50, null);
    defer a.free(log_json);
    try std.testing.expect(std.mem.indexOf(u8, log_json, "\"max_turns_updated\"") != null);
}

test "mcp_native_worker: steer and followUp never deadlock, leak, or double-free on OOM and reject exited workers" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    for ([_]bool{ true, false }) |is_steer| {
        const needed = blk: {
            var fa = std.testing.FailingAllocator.init(a, .{});
            var abort_pipe: [2]posix.fd_t = undefined;
            try std.testing.expectEqual(@as(c_int, 0), std.c.pipe(&abort_pipe));
            var tel: Telemetry = .{ .allocator = a, .io = io, .state = .idle };
            defer tel.deinit();
            var nw: NativeWorker = .{
                .allocator = fa.allocator(),
                .io = io,
                .tel = &tel,
                .worker_id = @constCast("w1"),
                .worker_name = @constCast("oom-test"),
                .cwd = @constCast("/tmp"),
                .model = @constCast("mock"),
                .sushi_url = @constCast("http://127.0.0.1:1"),
                .system_prompt_text = @constCast("sys"),
                .allow = .{},
                .api_key = null,
                .thinking = null,
                .board_hooks = null,
                .max_turns = 8,
                .abort_pipe = abort_pipe,
            };
            defer {
                _ = std.c.close(nw.abort_pipe[0]);
                _ = std.c.close(nw.abort_pipe[1]);
                for (nw.steer_queue.items) |m| fa.allocator().free(m.text);
                nw.steer_queue.deinit(fa.allocator());
                for (nw.follow_up_queue.items) |m| fa.allocator().free(m.text);
                nw.follow_up_queue.deinit(fa.allocator());
            }
            const id = if (is_steer) try nw.steer("hello") else try nw.followUp("hello");
            fa.allocator().free(id);
            break :blk fa.alloc_index;
        };
        try std.testing.expect(needed >= 3);

        for (0..needed) |fail_idx| {
            var fa = std.testing.FailingAllocator.init(a, .{ .fail_index = fail_idx });
            var abort_pipe: [2]posix.fd_t = undefined;
            try std.testing.expectEqual(@as(c_int, 0), std.c.pipe(&abort_pipe));
            var tel: Telemetry = .{ .allocator = a, .io = io, .state = .idle };
            defer tel.deinit();
            var nw: NativeWorker = .{
                .allocator = fa.allocator(),
                .io = io,
                .tel = &tel,
                .worker_id = @constCast("w1"),
                .worker_name = @constCast("oom-test"),
                .cwd = @constCast("/tmp"),
                .model = @constCast("mock"),
                .sushi_url = @constCast("http://127.0.0.1:1"),
                .system_prompt_text = @constCast("sys"),
                .allow = .{},
                .api_key = null,
                .thinking = null,
                .board_hooks = null,
                .max_turns = 8,
                .abort_pipe = abort_pipe,
            };
            defer {
                _ = std.c.close(nw.abort_pipe[0]);
                _ = std.c.close(nw.abort_pipe[1]);
                for (nw.steer_queue.items) |m| fa.allocator().free(m.text);
                nw.steer_queue.deinit(fa.allocator());
                for (nw.follow_up_queue.items) |m| fa.allocator().free(m.text);
                nw.follow_up_queue.deinit(fa.allocator());
            }
            const res = if (is_steer) nw.steer("hello") else nw.followUp("hello");
            if (res) |id| {
                // Only `makeCompactSummary` inside appendLog could fail later (non-fatal).
                fa.allocator().free(id);
            } else |err| {
                try std.testing.expectEqual(error.OutOfMemory, err);
                // Must NOT deadlock: `mailbox_mu` and `tel.mu` must both be unlocked, and state untouched.
                nw.mailbox_mu.lockUncancelable(io);
                try std.testing.expectEqual(@as(usize, 0), nw.steer_queue.items.len);
                try std.testing.expectEqual(@as(usize, 0), nw.follow_up_queue.items.len);
                try std.testing.expectEqual(@as(u64, 0), nw.cmd_seq);
                nw.mailbox_mu.unlock(io);
                tel.mu.lockUncancelable(io);
                try std.testing.expectEqual(WorkerState.idle, tel.state);
                tel.mu.unlock(io);
            }
        }

        // Exited worker must return WorkerNotRunning cleanly (even when `terminating == false`).
        {
            var abort_pipe: [2]posix.fd_t = undefined;
            try std.testing.expectEqual(@as(c_int, 0), std.c.pipe(&abort_pipe));
            var tel: Telemetry = .{ .allocator = a, .io = io, .state = .exited };
            defer tel.deinit();
            var nw: NativeWorker = .{
                .allocator = a,
                .io = io,
                .tel = &tel,
                .worker_id = @constCast("w1"),
                .worker_name = @constCast("oom-test"),
                .cwd = @constCast("/tmp"),
                .model = @constCast("mock"),
                .sushi_url = @constCast("http://127.0.0.1:1"),
                .system_prompt_text = @constCast("sys"),
                .allow = .{},
                .api_key = null,
                .thinking = null,
                .board_hooks = null,
                .max_turns = 8,
                .abort_pipe = abort_pipe,
            };
            defer {
                _ = std.c.close(nw.abort_pipe[0]);
                _ = std.c.close(nw.abort_pipe[1]);
                nw.steer_queue.deinit(a);
                nw.follow_up_queue.deinit(a);
            }
            try std.testing.expectError(error.WorkerNotRunning, if (is_steer) nw.steer("late") else nw.followUp("late"));
        }
    }

    // `deliverBoardMessageWithSeqFiltered` OOM on wake must preserve `state`, `run_had_error`,
    // and `aborted` atomically and never leak queued text or leave mutexes locked.
    for (0..2) |fail_idx| {
        var fa = std.testing.FailingAllocator.init(a, .{ .fail_index = fail_idx });
        var abort_pipe: [2]posix.fd_t = undefined;
        try std.testing.expectEqual(@as(c_int, 0), std.c.pipe(&abort_pipe));
        var tel: Telemetry = .{ .allocator = a, .io = io, .state = .@"error", .run_had_error = true, .aborted = true };
        defer tel.deinit();
        var nw: NativeWorker = .{
            .allocator = fa.allocator(),
            .io = io,
            .tel = &tel,
            .worker_id = @constCast("w1"),
            .worker_name = @constCast("oom-test"),
            .cwd = @constCast("/tmp"),
            .model = @constCast("mock"),
            .sushi_url = @constCast("http://127.0.0.1:1"),
            .system_prompt_text = @constCast("sys"),
            .allow = .{},
            .api_key = null,
            .thinking = null,
            .board_hooks = null,
            .max_turns = 8,
            .abort_pipe = abort_pipe,
        };
        defer {
            _ = std.c.close(nw.abort_pipe[0]);
            _ = std.c.close(nw.abort_pipe[1]);
            for (nw.steer_queue.items) |m| fa.allocator().free(m.text);
            nw.steer_queue.deinit(fa.allocator());
            for (nw.follow_up_queue.items) |m| fa.allocator().free(m.text);
            nw.follow_up_queue.deinit(fa.allocator());
        }
        try std.testing.expectError(
            error.OutOfMemory,
            nw.deliverBoardMessageWithSeqFiltered(11, 0, "wake-oom", .auto, .only_idle),
        );
        nw.mailbox_mu.lockUncancelable(io);
        try std.testing.expectEqual(@as(usize, 0), nw.follow_up_queue.items.len);
        nw.mailbox_mu.unlock(io);
        tel.mu.lockUncancelable(io);
        try std.testing.expectEqual(WorkerState.@"error", tel.state);
        try std.testing.expect(tel.run_had_error);
        try std.testing.expect(tel.aborted);
        tel.mu.unlock(io);
    }
}

test "native_worker: ST-3 materializeToolCalls propagates OutOfMemory at idx==0 and idx>0 with zero leaks or truncation" {
    const a = std.testing.allocator;

    var pending: [3]PendingToolCall = .{ .{}, .{}, .{} };
    defer for (&pending) |*p| p.deinit(a);

    // Slot 0: explicit id, name, and arguments.
    try pending[0].id.appendSlice(a, "tc-0");
    try pending[0].name.appendSlice(a, "read_file");
    try pending[0].arguments.appendSlice(a, "{\"path\":\"a.txt\"}");
    // Slot 1: empty slot (must be skipped cleanly).
    // Slot 2: omitted id (synthesizes `call_7_2`) and empty arguments (defaults to `{}`).
    try pending[2].name.appendSlice(a, "bash");

    var oom_count: usize = 0;
    var succeeded = false;
    for (0..32) |fail_idx| {
        var fa = std.testing.FailingAllocator.init(a, .{ .fail_index = fail_idx });
        if (materializeToolCalls(fa.allocator(), &pending, 7)) |calls| {
            defer {
                for (calls) |tc| tc.deinit(fa.allocator());
                fa.allocator().free(calls);
            }
            try std.testing.expectEqual(@as(usize, 2), calls.len);
            try std.testing.expectEqualStrings("tc-0", calls[0].id);
            try std.testing.expectEqualStrings("read_file", calls[0].name);
            try std.testing.expectEqualStrings("{\"path\":\"a.txt\"}", calls[0].arguments);
            try std.testing.expectEqualStrings("call_7_2", calls[1].id);
            try std.testing.expectEqualStrings("bash", calls[1].name);
            try std.testing.expectEqualStrings("{}", calls[1].arguments);
            succeeded = true;
            break;
        } else |err| {
            try std.testing.expectEqual(error.OutOfMemory, err);
            oom_count += 1;
        }
    }
    try std.testing.expect(succeeded);
    // At least 3 allocations for slot 0 (id/name/args) + list grow + 3 allocations for slot 2 (id/name/args).
    try std.testing.expect(oom_count >= 7);
}
