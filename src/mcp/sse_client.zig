//! OpenAI-compatible SSE turn client, incremental tool-call accumulator, and runaway-thinking
//! watchdog for native Sushi MCP workers (MLX-free, host tier).
const std = @import("std");
const mcp_http = @import("http_client.zig");
const worker_log = @import("worker_log.zig");
const worker_types = @import("worker_types.zig");

const Telemetry = worker_types.Telemetry;
const ToolCall = worker_types.ToolCall;

/// Runaway-thinking watchdog: single-turn thinking budget (UTF-8 bytes).
pub const MAX_THINKING_CHARS_PER_TURN: usize = @import("../mcp_types.zig").default_thinking_watchdog_chars;
pub const WATCHDOG_SOFT_NUDGE_MSG: []const u8 = "You're thinking too much, act now!";
/// Runaway-thinking watchdog: tail window (bytes) & consecutive repeat threshold.
pub const THINKING_LOOP_MIN_WINDOW: usize = 24;
pub const THINKING_LOOP_MAX_WINDOW: usize = 64;
pub const THINKING_LOOP_REPEATS: usize = 6;
pub const THINKING_LOOP_TAIL_BYTES: usize = THINKING_LOOP_MAX_WINDOW * THINKING_LOOP_REPEATS;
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
            const trail_ok = (end == tail.len) or
                (!std.ascii.isAlphanumeric(tail[end]) and tail[end] != '_' and
                !(tail[end] == '.' and end + 1 < tail.len and std.ascii.isDigit(tail[end + 1])));
            if (end > digits_start and trail_ok) {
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
    cut: bool = false,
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
        if (ptc.cut) continue;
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
    max_thinking_chars: usize = MAX_THINKING_CHARS_PER_TURN,
    thinking: std.ArrayList(u8) = .empty,
    /// Exact cumulative UTF-8 reasoning bytes seen this turn (never capped at `MAX_DISK_TEXT_BYTES`
    /// and never reset by mid-turn `flushThinking`, so limits > 64 KiB and interleaved reasoning
    /// stay exact even under log-buffer truncation or OOM).
    thinking_bytes: usize = 0,
    /// Fixed zero-allocation rolling tail window so repetition/counting loop detection stays live
    /// past `MAX_DISK_TEXT_BYTES` (including when `max_thinking_chars == 0`).
    thinking_tail: [THINKING_LOOP_TAIL_BYTES]u8 = undefined,
    thinking_tail_len: usize = 0,
    content: std.ArrayList(u8) = .empty,
    tool_calls: std.ArrayList(PendingToolCall) = .empty,
    finish_reason: std.ArrayList(u8) = .empty,
    saw_sse_error: bool = false,
    sse_error: std.ArrayList(u8) = .empty,
    tool_call_cut: bool = false,
    cut_tool_name: std.ArrayList(u8) = .empty,
    prompt_tokens: u64 = 0,
    completion_tokens: u64 = 0,
    cached_tokens: u64 = 0,
    /// Set when the runaway-thinking watchdog tripped during this turn.
    watchdog_tripped: bool = false,
    soft_nudge_sent: bool = false,
    on_soft_nudge_ctx: ?*anyopaque = null,
    on_soft_nudge_fn: ?*const fn (ctx: *anyopaque, thinking_len: usize, limit: usize) void = null,
    watchdog_reason: []const u8 = "",
    /// Cancels the in-flight SSE turn when the watchdog trips.
    cancel_slot: ?*mcp_http.CancelSlot = null,

    pub fn deinit(self: *SseTurnAcc) void {
        self.thinking.deinit(self.allocator);
        self.content.deinit(self.allocator);
        for (self.tool_calls.items) |*tc| tc.deinit(self.allocator);
        self.tool_calls.deinit(self.allocator);
        self.finish_reason.deinit(self.allocator);
        self.sse_error.deinit(self.allocator);
        self.cut_tool_name.deinit(self.allocator);
    }

    pub fn flushThinking(self: *SseTurnAcc) void {
        self.thinking_tail_len = 0;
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

    fn appendThinkingTail(self: *SseTurnAcc, chunk: []const u8) void {
        if (chunk.len == 0) return;
        const cap = self.thinking_tail.len;
        if (chunk.len >= cap) {
            @memcpy(&self.thinking_tail, chunk[chunk.len - cap ..]);
            self.thinking_tail_len = cap;
            return;
        }
        const total = self.thinking_tail_len + chunk.len;
        if (total > cap) {
            const drop = total - cap;
            const keep = self.thinking_tail_len - drop;
            std.mem.copyForwards(u8, self.thinking_tail[0..keep], self.thinking_tail[drop..self.thinking_tail_len]);
            self.thinking_tail_len = keep;
        }
        @memcpy(self.thinking_tail[self.thinking_tail_len .. self.thinking_tail_len + chunk.len], chunk);
        self.thinking_tail_len += chunk.len;
    }

    fn recordThinkingDelta(self: *SseTurnAcc, rd: []const u8) void {
        Telemetry.appendBounded(self.allocator, &self.thinking, rd, worker_log.MAX_DISK_TEXT_BYTES);
        self.thinking_bytes +|= rd.len;
        self.appendThinkingTail(rd);
        self.tel.mu.lockUncancelable(self.io);
        self.tel.thinking_chars += rd.len;
        self.tel.appendLiveThinkingLocked(rd);
        self.tel.last_event_ms = std.Io.Timestamp.now(self.io, .real).toMilliseconds();
        self.tel.mu.unlock(self.io);
        self.checkThinkingWatchdog();
    }

    /// Runaway-thinking watchdog: trips on an oversized single-turn thinking budget or a
    /// repetitive tail loop, cancelling the stuck SSE turn so the worker loop can recover.
    fn checkThinkingWatchdog(self: *SseTurnAcc) void {
        if (self.watchdog_tripped) return;
        const reason: ?[]const u8 = blk: {
            if (self.max_thinking_chars > 0 and self.thinking_bytes >= self.max_thinking_chars) break :blk "thinking_chars_limit";
            if (self.thinking_tail_len == 0) break :blk null;
            const tail = self.thinking_tail[0..self.thinking_tail_len];
            if (detectThinkingLoop(tail) != null) break :blk "thinking_tail_loop";
            if (detectCountingLoop(tail)) break :blk "thinking_count_loop";
            break :blk null;
        };
        const why = reason orelse {
            if (!self.soft_nudge_sent and self.max_thinking_chars >= 2 and self.thinking_bytes >= self.max_thinking_chars / 2) {
                self.soft_nudge_sent = true;
                if (self.on_soft_nudge_fn) |cb| if (self.on_soft_nudge_ctx) |ctx| cb(ctx, self.thinking_bytes, self.max_thinking_chars);
            }
            return;
        };
        self.watchdog_tripped = true;
        self.watchdog_reason = why;
        if (self.cancel_slot) |cs| cs.cancel(self.io);
    }

    fn recordStreamError(self: *SseTurnAcc, err: std.json.Value) !void {
        self.saw_sse_error = true;
        var number: [32]u8 = undefined;
        const message: []const u8 = msg: {
            if (err == .object) {
                for ([_][]const u8{ "message", "code", "type" }) |key| {
                    const field = err.object.get(key) orelse continue;
                    if (field == .string and field.string.len > 0) break :msg field.string;
                    if (field == .integer and std.mem.eql(u8, key, "code"))
                        break :msg std.fmt.bufPrint(&number, "{d}", .{field.integer}) catch unreachable;
                }
            }
            if (err == .string and err.string.len > 0) break :msg err.string;
            break :msg "stream error";
        };
        self.sse_error.clearRetainingCapacity();
        try self.sse_error.appendSlice(self.allocator, worker_log.truncateUtf8(message, 512));
    }

    fn markCutCalls(self: *SseTurnAcc) void {
        const reason = self.finish_reason.items;
        const all = std.mem.eql(u8, reason, "stop") or std.mem.eql(u8, reason, "length") or self.cut_tool_name.items.len == 0;
        var it = std.mem.reverseIterator(self.tool_calls.items);
        while (it.nextPtr()) |ptc| {
            if (ptc.arguments.items.len != 0) break;
            if (all or std.mem.eql(u8, ptc.name.items, self.cut_tool_name.items)) ptc.cut = true;
        }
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
        if (root.get("error")) |err| {
            if (err != .null) try self.recordStreamError(err);
        }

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
        if (ch0.get("finish_details")) |details| if (details == .object) {
            if (details.object.get("type")) |kind| if (kind == .string and std.mem.eql(u8, kind.string, "tool_call_cut")) {
                self.tool_call_cut = true;
                self.cut_tool_name.clearRetainingCapacity();
                if (details.object.get("name")) |name| if (name == .string) {
                    try self.cut_tool_name.appendSlice(self.allocator, name.string);
                };
            };
        };
        // The terminal chunk may itself carry a final tool delta.
        defer if (self.tool_call_cut) self.markCutCalls();
        const delta_v = ch0.get("delta") orelse return true;
        if (delta_v != .object) return true;
        const delta = delta_v.object;

        const reasoning_delta: ?[]const u8 = blk: {
            if (delta.get("reasoning_content")) |rv| if (rv == .string and rv.string.len > 0) break :blk rv.string;
            if (delta.get("reasoning")) |rv| if (rv == .string and rv.string.len > 0) break :blk rv.string;
            break :blk null;
        };
        if (reasoning_delta) |rd| {
            self.recordThinkingDelta(rd);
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
            for (tcv.array.items, 0..) |item, item_i| {
                if (item != .object) continue;
                const iobj = item.object;
                var idx: usize = item_i;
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

test "sse_client: disabling the thinking cap preserves loop detection past 64 KiB and custom limits are inclusive" {
    const t = std.testing;
    var tel: Telemetry = .{ .allocator = t.allocator, .io = t.io };
    defer tel.deinit();

    const fillNonRepeating = struct {
        fn fill(buf: []u8, seed: u64) void {
            var x: u64 = seed ^ 0x9e3779b97f4a7c15;
            for (buf) |*b| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                // Lowercase letters only (no '=' so counting loop can never false-positive).
                b.* = @intCast('a' + (x % 26));
            }
        }
    }.fill;

    // 1. max_thinking_chars == 0 streamed via real delta path past 64 KiB MUST keep tail-loop detection alive.
    {
        var acc: SseTurnAcc = .{ .allocator = t.allocator, .io = t.io, .tel = &tel, .max_thinking_chars = 0 };
        defer acc.deinit();

        var pad: [4096]u8 = undefined;
        for (0..17) |i| {
            fillNonRepeating(&pad, i + 1);
            acc.recordThinkingDelta(&pad);
        }
        try t.expect(acc.thinking_bytes > worker_log.MAX_DISK_TEXT_BYTES);
        try t.expectEqual(worker_log.MAX_DISK_TEXT_BYTES, acc.thinking.items.len);
        try t.expect(!acc.watchdog_tripped and !acc.soft_nudge_sent);

        for (0..THINKING_LOOP_REPEATS) |i| {
            const cont = try SseTurnAcc.onLine(&acc, "data: {\"choices\":[{\"delta\":{\"reasoning\":\"abcdefghijklmnopqrstuvwx\"}}]}");
            try t.expectEqual(i + 1 < THINKING_LOOP_REPEATS, cont);
        }
        try t.expect(acc.watchdog_tripped);
        try t.expectEqualStrings("thinking_tail_loop", acc.watchdog_reason);
    }

    // 2. max_thinking_chars == 0 streamed past 64 KiB MUST keep counting-loop detection alive too.
    {
        var counting: SseTurnAcc = .{ .allocator = t.allocator, .io = t.io, .tel = &tel, .max_thinking_chars = 0 };
        defer counting.deinit();
        var pad: [4096]u8 = undefined;
        for (0..17) |i| {
            fillNonRepeating(&pad, i + 100);
            counting.recordThinkingDelta(&pad);
        }
        try t.expect(counting.thinking_bytes > worker_log.MAX_DISK_TEXT_BYTES);
        try t.expect(!counting.watchdog_tripped);
        try t.expect(!try SseTurnAcc.onLine(&counting, "data: {\"choices\":[{\"delta\":{\"reasoning\":\" m=1 m=2 m=3 m=4 m=5 m=6\"}}]}"));
        try t.expectEqualStrings("thinking_count_loop", counting.watchdog_reason);
    }

    // 3. Inclusive custom limit.
    {
        var capped: SseTurnAcc = .{ .allocator = t.allocator, .io = t.io, .tel = &tel, .max_thinking_chars = 4 };
        defer capped.deinit();
        capped.recordThinkingDelta("abc");
        try t.expect(!capped.watchdog_tripped);
        capped.recordThinkingDelta("d");
        try t.expectEqualStrings("thinking_chars_limit", capped.watchdog_reason);
    }

    // 4. Single SSE delta crossing both thresholds skips the nudge, even above 64 KiB with a 4-byte UTF-8 scalar,
    //    while keeping acc.thinking capped at MAX_DISK_TEXT_BYTES.
    {
        var large: SseTurnAcc = .{ .allocator = t.allocator, .io = t.io, .tel = &tel, .max_thinking_chars = worker_log.MAX_DISK_TEXT_BYTES + 1 };
        defer large.deinit();
        large.thinking_bytes = worker_log.MAX_DISK_TEXT_BYTES;
        try large.thinking.appendNTimes(t.allocator, 'x', worker_log.MAX_DISK_TEXT_BYTES);
        try t.expect(!try SseTurnAcc.onLine(&large, "data: {\"choices\":[{\"delta\":{\"reasoning\":\"🙂\"}}]}"));
        try t.expectEqualStrings("thinking_chars_limit", large.watchdog_reason);
        try t.expect(!large.soft_nudge_sent);
        try t.expectEqual(worker_log.MAX_DISK_TEXT_BYTES + 4, large.thinking_bytes);
        try t.expectEqual(worker_log.MAX_DISK_TEXT_BYTES, large.thinking.items.len);
    }

    // 5. Custom limit > 64 KiB (131072): nudges once at 65536 and cancels at 131072 without growing acc.thinking past 64 KiB.
    {
        const Probe = struct {
            calls: usize = 0,
            len: usize = 0,
            limit: usize = 0,
            fn record(ctx: *anyopaque, len: usize, limit: usize) void {
                const p: *@This() = @ptrCast(@alignCast(ctx));
                p.calls += 1;
                p.len = len;
                p.limit = limit;
            }
        };
        var probe: Probe = .{};
        var cancel: mcp_http.CancelSlot = .{};
        var big: SseTurnAcc = .{
            .allocator = t.allocator,
            .io = t.io,
            .tel = &tel,
            .max_thinking_chars = 131_072,
            .cancel_slot = &cancel,
            .on_soft_nudge_ctx = &probe,
            .on_soft_nudge_fn = Probe.record,
        };
        defer big.deinit();
        var chunk: [4096]u8 = undefined;
        for (0..32) |i| {
            fillNonRepeating(&chunk, i + 200);
            big.recordThinkingDelta(&chunk);
            if (i < 15) {
                try t.expect(!big.soft_nudge_sent);
                try t.expect(!big.watchdog_tripped);
            } else if (i < 31) {
                try t.expect(big.soft_nudge_sent);
                try t.expect(!big.watchdog_tripped);
            } else {
                try t.expect(big.watchdog_tripped);
                try t.expectEqualStrings("thinking_chars_limit", big.watchdog_reason);
                try t.expect(cancel.isCancelled(t.io));
            }
        }
        try t.expectEqualDeep(Probe{ .calls = 1, .len = 65_536, .limit = 131_072 }, probe);
        try t.expectEqual(@as(usize, 131_072), big.thinking_bytes);
        try t.expectEqual(worker_log.MAX_DISK_TEXT_BYTES, big.thinking.items.len);
    }

    // 6. Mid-turn flushThinking (interleaved content) must NOT reset cumulative turn thinking_bytes.
    {
        var inter: SseTurnAcc = .{ .allocator = t.allocator, .io = t.io, .tel = &tel, .max_thinking_chars = 10 };
        defer inter.deinit();
        try t.expect(try SseTurnAcc.onLine(&inter, "data: {\"choices\":[{\"delta\":{\"reasoning\":\"123456\"}}]}"));
        try t.expect(inter.soft_nudge_sent and !inter.watchdog_tripped);
        try t.expect(try SseTurnAcc.onLine(&inter, "data: {\"choices\":[{\"delta\":{\"content\":\"mid\"}}]}"));
        try t.expectEqual(@as(usize, 0), inter.thinking.items.len);
        try t.expectEqual(@as(usize, 6), inter.thinking_bytes);
        try t.expect(!try SseTurnAcc.onLine(&inter, "data: {\"choices\":[{\"delta\":{\"reasoning\":\"7890\"}}]}"));
        try t.expectEqualStrings("thinking_chars_limit", inter.watchdog_reason);
    }
}

test "sse_client: thinking watchdog nudges once halfway and cancels only at the limit" {
    const t = std.testing;
    try t.expectEqual(@as(usize, 64_000), MAX_THINKING_CHARS_PER_TURN);
    const Probe = struct {
        calls: usize = 0,
        len: usize = 0,
        limit: usize = 0,

        fn record(ctx: *anyopaque, len: usize, limit: usize) void {
            const p: *@This() = @ptrCast(@alignCast(ctx));
            p.calls += 1;
            p.len = len;
            p.limit = limit;
        }
    };
    var probe: Probe = .{};
    var tel: Telemetry = .{ .allocator = t.allocator, .io = t.io };
    defer tel.deinit();
    var cancel: mcp_http.CancelSlot = .{};
    var acc: SseTurnAcc = .{
        .allocator = t.allocator,
        .io = t.io,
        .tel = &tel,
        .max_thinking_chars = 10,
        .cancel_slot = &cancel,
        .on_soft_nudge_ctx = &probe,
        .on_soft_nudge_fn = Probe.record,
    };
    defer acc.deinit();
    for ("abcdefghi", 1..) |c, len| {
        const one = [_]u8{c};
        acc.recordThinkingDelta(&one);
        try t.expectEqual(len >= 5, acc.soft_nudge_sent);
        try t.expect(!cancel.isCancelled(t.io));
    }
    acc.recordThinkingDelta("j");
    try t.expect(acc.watchdog_tripped and cancel.isCancelled(t.io));
    try t.expectEqualDeep(Probe{ .calls = 1, .len = 5, .limit = 10 }, probe);
}

test "sse_client: tool_call_cut filters only unfinished trailing calls" {
    const t = std.testing;
    var tel: Telemetry = .{ .allocator = t.allocator, .io = t.io };
    defer tel.deinit();
    const complete =
        \\data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"name":"list","arguments":"{}"}}]}}]}
    ;
    const beat =
        \\data: {"choices":[{"delta":{"tool_calls":[{"index":1,"function":{"name":"list","arguments":""}}]}}]}
    ;
    const cut =
        \\data: {"choices":[{"finish_reason":"stop","finish_details":{"type":"tool_call_cut","name":"list"}}]}
    ;
    for ([_][]const []const u8{ &.{ beat, cut }, &.{complete}, &.{ complete, beat, cut } }, 0..) |lines, i| {
        var acc: SseTurnAcc = .{ .allocator = t.allocator, .io = t.io, .tel = &tel };
        defer acc.deinit();
        for (lines) |line| try t.expect(try SseTurnAcc.onLine(&acc, line));
        const calls = try materializeToolCalls(t.allocator, acc.tool_calls.items, 1);
        defer t.allocator.free(calls);
        defer for (calls) |call| call.deinit(t.allocator);
        try t.expectEqual(@as(usize, @intFromBool(i != 0)), calls.len);
        if (calls.len > 0) {
            try t.expectEqualStrings("call_1_0", calls[0].id);
            try t.expectEqualStrings("{}", calls[0].arguments);
        }
    }
}

test "sse_client: terminal SSE errors retain bounded detail and finish reason" {
    const t = std.testing;
    var tel: Telemetry = .{ .allocator = t.allocator, .io = t.io };
    defer tel.deinit();
    var acc: SseTurnAcc = .{ .allocator = t.allocator, .io = t.io, .tel = &tel };
    defer acc.deinit();
    try t.expect(try SseTurnAcc.onLine(&acc, "data: {\"error\":null}"));
    try t.expect(!acc.saw_sse_error);
    try t.expect(try SseTurnAcc.onLine(&acc,
        \\data: {"error":{"message":"failed","code":"bad"},"choices":[{"finish_reason":"error"}]}
    ));
    try t.expect(acc.saw_sse_error);
    try t.expectEqualStrings("failed", acc.sse_error.items);
    try t.expectEqualStrings("error", acc.finish_reason.items);
    const prefix: [511]u8 = @splat('a');
    try t.expect(try SseTurnAcc.onLine(&acc, "data: {\"error\":\"" ++ prefix ++ "🙂\"}"));
    try t.expectEqualStrings(&prefix, acc.sse_error.items);
}

test "sse_client: V1-16 missing index in delta.tool_calls defaults to array position" {
    const t = std.testing;
    var tel: Telemetry = .{ .allocator = t.allocator, .io = t.io };
    defer tel.deinit();
    var acc: SseTurnAcc = .{ .allocator = t.allocator, .io = t.io, .tel = &tel };
    defer acc.deinit();
    const line =
        \\data: {"choices":[{"delta":{"tool_calls":[{"id":"call_a","function":{"name":"read_file","arguments":"{\"path\":\"a\"}"}},{"id":"call_b","function":{"name":"list_dir","arguments":"{\"path\":\".\"}"}}]}}]}
    ;
    try t.expect(try SseTurnAcc.onLine(&acc, line));
    const calls = try materializeToolCalls(t.allocator, acc.tool_calls.items, 1);
    defer t.allocator.free(calls);
    defer for (calls) |call| call.deinit(t.allocator);
    try t.expectEqual(@as(usize, 2), calls.len);
    try t.expectEqualStrings("call_a", calls[0].id);
    try t.expectEqualStrings("read_file", calls[0].name);
    try t.expectEqualStrings("{\"path\":\"a\"}", calls[0].arguments);
    try t.expectEqualStrings("call_b", calls[1].id);
    try t.expectEqualStrings("list_dir", calls[1].name);
    try t.expectEqualStrings("{\"path\":\".\"}", calls[1].arguments);
}

test "sse_client: V1-17 detectCountingLoop enforces trailing boundary on units and decimals" {
    const t = std.testing;
    // Unit-labelled masses and identifier suffixes must NOT trip the counting-loop watchdog.
    try t.expect(!detectCountingLoop("m=1kg, m=2g, m=3mg, m=4lb, m=5oz, m=6t"));
    try t.expect(!detectCountingLoop("m=1a, m=2b, m=3c, m=4d, m=5e, m=6f"));
    try t.expect(!detectCountingLoop("m=1_x, m=2_x, m=3_x, m=4_x, m=5_x, m=6_x"));
    // Decimal numbers must NOT trip the counting-loop watchdog.
    try t.expect(!detectCountingLoop("m=1.5, m=2.5, m=3.5, m=4.5, m=5.5, m=6.5"));
    // Genuine standalone integer counting loops (including sentence-ending `.`) MUST trip.
    try t.expect(detectCountingLoop("m=1, m=2, m=3, m=4, m=5, m=6"));
    try t.expect(detectCountingLoop("try m=10. try m=11. try m=12. try m=13. try m=14. try m=15."));

    var tel: Telemetry = .{ .allocator = t.allocator, .io = t.io };
    defer tel.deinit();
    var cancel: mcp_http.CancelSlot = .{};
    var acc: SseTurnAcc = .{
        .allocator = t.allocator,
        .io = t.io,
        .tel = &tel,
        .cancel_slot = &cancel,
    };
    defer acc.deinit();
    const keep = try SseTurnAcc.onLine(&acc, "data: {\"choices\":[{\"delta\":{\"reasoning\":\"weights: m=1kg, m=2g, m=3mg, m=4lb, m=5oz, m=6t\"}}]}");
    try t.expect(keep);
    try t.expect(!acc.watchdog_tripped);
    try t.expect(!cancel.isCancelled(t.io));
}
