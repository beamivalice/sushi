//! OpenAI-compatible SSE turn client, incremental tool-call accumulator, and runaway-thinking
//! watchdog for native Sushi MCP workers (MLX-free, host tier).
const std = @import("std");
const mcp_http = @import("http_client.zig");
const worker_log = @import("worker_log.zig");
const worker_types = @import("worker_types.zig");

const Telemetry = worker_types.Telemetry;
const ToolCall = worker_types.ToolCall;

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

// ── Runaway-Thinking Watchdog Detectors ─────────────────────────────────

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

// ── SSE Turn Accumulator & Tool-Call Materialization ────────────────────

pub const PendingToolCall = struct {
    id: std.ArrayList(u8) = .empty,
    name: std.ArrayList(u8) = .empty,
    arguments: std.ArrayList(u8) = .empty,

    pub fn deinit(self: *PendingToolCall, allocator: std.mem.Allocator) void {
        self.id.deinit(allocator);
        self.name.deinit(allocator);
        self.arguments.deinit(allocator);
    }
};

/// Materializes accumulated SSE tool-call deltas into owned `ToolCall` structs (dropping empty slots).
/// Propagates `error.OutOfMemory` with zero leaks if ANY allocation fails so `workerMain` settles the
/// turn with an explicit error instead of silently truncating the batch or completing as empty `.idle`.
pub fn materializeToolCalls(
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

pub const SseTurnAcc = struct {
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

    pub fn deinit(self: *SseTurnAcc) void {
        self.thinking.deinit(self.allocator);
        self.content.deinit(self.allocator);
        for (self.tool_calls.items) |*tc| tc.deinit(self.allocator);
        self.tool_calls.deinit(self.allocator);
        self.finish_reason.deinit(self.allocator);
    }

    pub fn flushThinking(self: *SseTurnAcc) void {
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

    pub fn onLine(raw_ctx: *anyopaque, line: []const u8) anyerror!bool {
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
            Telemetry.appendBounded(self.tel.allocator, &self.tel.stream_text_buf, cv.string, worker_types.MAX_ASSISTANT_TEXT_BYTES);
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
                if (idx >= worker_types.MAX_TOOL_CALLS_PER_TURN) continue;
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

/// Posts `req_body` to `/v1/chat/completions` on `sushi_url` and streams SSE chunks into `acc`.
pub fn streamChatTurn(
    allocator: std.mem.Allocator,
    io: std.Io,
    sushi_url: []const u8,
    api_key: ?[]const u8,
    req_body: []const u8,
    cancel_slot: *mcp_http.CancelSlot,
    acc: *SseTurnAcc,
) !mcp_http.SseStreamResult {
    return mcp_http.postSseStream(
        allocator,
        io,
        sushi_url,
        "/v1/chat/completions",
        api_key,
        req_body,
        cancel_slot,
        acc,
        SseTurnAcc.onLine,
        .{},
    );
}

// ── Unit Tests ──────────────────────────────────────────────────────────

test "sse_client: SseTurnAcc parses usage, reasoning, content, and trips watchdog on tail loop" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tel: Telemetry = .{ .allocator = a, .io = io };
    defer tel.deinit();
    var cancel: mcp_http.CancelSlot = .{};

    var acc: SseTurnAcc = .{
        .allocator = a,
        .io = io,
        .tel = &tel,
        .turn_no = 1,
        .cancel_slot = &cancel,
    };
    defer acc.deinit();

    // Usage + content + DONE.
    try std.testing.expect(try SseTurnAcc.onLine(&acc, "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}],\"usage\":{\"prompt_tokens\":42,\"completion_tokens\":7,\"prompt_tokens_details\":{\"cached_tokens\":30}}}"));
    try std.testing.expectEqual(@as(u64, 42), acc.prompt_tokens);
    try std.testing.expectEqual(@as(u64, 7), acc.completion_tokens);
    try std.testing.expectEqual(@as(u64, 30), acc.cached_tokens);
    try std.testing.expectEqualStrings("hi", acc.content.items);
    try std.testing.expect(!(try SseTurnAcc.onLine(&acc, "data: [DONE]")));

    // Repeating 24-byte tail 6 times trips watchdog and cancels `cancel`.
    const chunk = "0123456789abcdef01234567";
    var i: usize = 0;
    while (i < THINKING_LOOP_REPEATS) : (i += 1) {
        const cont = try SseTurnAcc.onLine(&acc, "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"" ++ chunk ++ "\"}}]}");
        if (i + 1 < THINKING_LOOP_REPEATS) {
            try std.testing.expect(cont);
        } else {
            try std.testing.expect(!cont);
        }
    }
    try std.testing.expect(acc.watchdog_tripped);
    try std.testing.expectEqualStrings("thinking_tail_loop", acc.watchdog_reason);
    try std.testing.expect(cancel.isCancelled(io));
}
