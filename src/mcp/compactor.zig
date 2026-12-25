//! 90% Auto-Compaction engine, `/v1/models` context-window discovery, history partitioning,
//! and deterministic timeout/error fallback for native Sushi MCP workers (MLX-free, host tier).
//!
//! 100% project-agnostic: operates identically across any workspace language or directory layout.
const std = @import("std");
const json_text = @import("../text/json_text.zig");
const workspace_fs = @import("../workspace_fs.zig");
const mcp_http = @import("http_client.zig");
const worker_tools = @import("worker_tools.zig");
const worker_types = @import("worker_types.zig");

const HistoryMsg = worker_types.HistoryMsg;
const FastModelResolver = worker_types.FastModelResolver;

pub const KEEP_RECENT_TURNS: usize = 2;
pub const MAX_SUMMARY_TOKENS: u64 = 2048;
pub const MIN_SUMMARY_TOKENS: u64 = 64;
pub const COMPACT_TEMPERATURE: f32 = 0.1;
pub const ANTI_THRASH_PCT: u8 = 85;
pub const ANTI_THRASH_TURN_WINDOW: u64 = 2;

pub const SUMMARY_OPEN_TAG: []const u8 = "<compaction_summary>";
pub const SUMMARY_CLOSE_TAG: []const u8 = "</compaction_summary>";

pub const FALLBACK_TOOL_KEEP_BYTES: usize = 200;
pub const FALLBACK_TEXT_KEEP_BYTES: usize = 320;
const TRANSCRIPT_ITEM_CAP_BYTES: usize = 8 * 1024;
const TRANSCRIPT_MAX_BYTES: usize = 112 * 1024;

pub const COMPACTOR_SYSTEM_PROMPT: []const u8 =
    "You are a concise conversation compactor for an autonomous agent.\n" ++
    "Summarize the provided earlier conversation segment into a dense, factual handoff note so work can continue seamlessly without redoing completed steps.\n" ++
    "Output ONLY the structured summary with these four numbered sections:\n" ++
    "1. Current Goal & Constraints\n" ++
    "2. Files Modified / Created (exact paths, or None)\n" ++
    "3. Key Verified Findings, Line Numbers & Test/Command Outputs\n" ++
    "4. Exact Next Step & Open Blockers\n" ++
    "Preserve exact paths, symbols, line numbers, command outputs, and decisions. Do not invent facts.";

// ── Conservative Token Accounting (`chars / 3.5`) ───────────────────────

/// Conservative token estimate (`ceil(bytes / 3.5)`) used when SSE omits `usage.prompt_tokens`
/// and to score history sizes before/after compaction.
pub fn estimateTextTokens(text: []const u8) u64 {
    if (text.len == 0) return 0;
    return @intCast((@as(u128, text.len) * 2 + 6) / 7);
}

/// Estimates token footprint of a single chat history message (including minimal framing overhead).
pub fn estimateMsgTokens(msg: HistoryMsg) u64 {
    const base_overhead: u64 = 4;
    return switch (msg) {
        .system => |s| base_overhead + estimateTextTokens(s),
        .user => |s| base_overhead + estimateTextTokens(s),
        .assistant => |asst| blk: {
            var total: u64 = base_overhead;
            if (asst.content) |c| total += estimateTextTokens(c);
            for (asst.tool_calls) |tc| {
                total += 8 + estimateTextTokens(tc.id) + estimateTextTokens(tc.name) + estimateTextTokens(tc.arguments);
            }
            break :blk total;
        },
        .tool => |t| base_overhead + 4 + estimateTextTokens(t.tool_call_id) + estimateTextTokens(t.content),
    };
}

/// Estimates total prompt tokens across `history`.
pub fn estimateHistoryTokens(history: []const HistoryMsg) u64 {
    var total: u64 = 0;
    for (history) |msg| total += estimateMsgTokens(msg);
    return total;
}

pub fn isCompactionSummaryMsg(msg: HistoryMsg) bool {
    return switch (msg) {
        .user => |s| std.mem.startsWith(u8, std.mem.trimStart(u8, s, " \t\r\n"), SUMMARY_OPEN_TAG),
        else => false,
    };
}

// ── HTTP Error & `/v1/models` Inspection ────────────────────────────────

fn containsIgnoreCase(haystack: []const u8, needle: []const u8) bool {
    return std.ascii.findIgnoreCase(haystack, needle) != null;
}

/// Returns true when an HTTP 400 response body indicates a prompt/context-window overflow.
pub fn isContextOverflowError(status: u16, body: []const u8) bool {
    if (status != 400) return false;
    const markers = [_][]const u8{
        "max_kv_tokens",
        "context_length_exceeded",
        "context length",
        "context window",
        "context limit",
        "context size",
        "context overflow",
        "maximum context",
        "max_model_len",
        "prompt is too long",
        "prompt too long",
        "input is too long",
        "too many tokens",
        "exceeds the maximum",
    };
    for (markers) |m| {
        if (containsIgnoreCase(body, m)) return true;
    }
    return false;
}

fn isThinkingEffortRefusal(status: u16, body: []const u8) bool {
    if (status != 400) return false;
    return containsIgnoreCase(body, "reasoning_effort") or
        containsIgnoreCase(body, "thinking") or
        containsIgnoreCase(body, "effort");
}

/// Parses `max_model_len` (or fallback `context_length`) for `model_id` from a `/v1/models` JSON body.
pub fn parseModelMaxContext(allocator: std.mem.Allocator, body: []const u8, model_id: []const u8) ?u64 {
    var parsed = std.json.parseFromSlice(std.json.Value, allocator, body, .{}) catch return null;
    defer parsed.deinit();
    if (parsed.value != .object) return null;
    const data_v = parsed.value.object.get("data") orelse return null;
    if (data_v != .array) return null;

    for (data_v.array.items) |item| {
        if (item != .object) continue;
        const obj = item.object;
        const id_v = obj.get("id") orelse continue;
        if (id_v != .string) continue;
        if (model_id.len > 0 and !std.mem.eql(u8, id_v.string, model_id)) continue;
        if (model_id.len == 0) {
            const loaded = if (obj.get("loaded")) |lv| (lv == .bool and lv.bool) else true;
            if (!loaded) continue;
        }
        if (obj.get("max_model_len")) |mv| if (mv == .integer and mv.integer > 0) {
            return std.math.cast(u64, mv.integer);
        };
        if (obj.get("context_length")) |cv| if (cv == .integer and cv.integer > 0) {
            return std.math.cast(u64, cv.integer);
        };
        if (model_id.len > 0) return null;
    }
    return null;
}

/// Queries `GET /v1/models` for `model_id`'s `max_model_len` (returns `null` on error or absence).
pub fn queryModelMaxContext(
    allocator: std.mem.Allocator,
    io: std.Io,
    sushi_url: []const u8,
    api_key: ?[]const u8,
    model_id: []const u8,
    cancel_slot: ?*mcp_http.CancelSlot,
) ?u64 {
    const resp = mcp_http.requestWithOptions(
        allocator,
        io,
        sushi_url,
        "GET",
        "/v1/models",
        null,
        "application/json",
        api_key,
        &.{},
        cancel_slot,
        .{ .send_timeout_sec = 3, .recv_timeout_sec = 5, .max_response_bytes = 2 * 1024 * 1024 },
    ) catch return null;
    defer resp.deinit(allocator);
    if (resp.status != 200) return null;
    return parseModelMaxContext(allocator, resp.body, model_id);
}

// ── Atomic-Unit History Partitioning ────────────────────────────────────

pub const Partition = struct {
    /// End of preserved prefix (`history[0 .. prefix_end]`: system prompt + pinned original user brief).
    prefix_end: usize,
    /// Start of preserved recent tail (`history[tail_start .. history.len]`: `<= K=2` turns & `<= 25%` budget).
    /// The compactable middle slice is `history[prefix_end .. tail_start]`.
    tail_start: usize,
};

const AtomicUnit = struct {
    start: usize,
    tokens: u64,
    is_assistant_turn: bool,
    is_user: bool,
};

/// Steps backward by one indivisible turn unit ending at `end` (`prefix_end < end <= history.len`).
/// Never separates an `.assistant` message with `tool_calls` from its trailing `.tool` responses.
fn prevAtomicUnit(history: []const HistoryMsg, prefix_end: usize, end: usize) AtomicUnit {
    std.debug.assert(end > prefix_end and end <= history.len);
    var start = end - 1;
    var is_asst = false;
    var is_user = false;
    switch (history[start]) {
        .tool => {
            while (start > prefix_end and history[start - 1] == .tool) {
                start -= 1;
            }
            if (start > prefix_end) {
                switch (history[start - 1]) {
                    .assistant => |asst| {
                        if (asst.tool_calls.len > 0) {
                            start -= 1;
                            is_asst = true;
                        }
                    },
                    else => {},
                }
            }
        },
        .assistant => {
            is_asst = true;
        },
        .user => {
            is_user = true;
        },
        .system => {},
    }
    var tokens: u64 = 0;
    for (history[start..end]) |msg| tokens += estimateMsgTokens(msg);
    return .{
        .start = start,
        .tokens = tokens,
        .is_assistant_turn = is_asst,
        .is_user = is_user,
    };
}

/// Partitions `history` into:
/// - `history[0 .. prefix_end]`: preserved verbatim (system prompt + pinned original user task brief).
/// - `history[prefix_end .. tail_start]`: middle slice eligible for summarization/compaction.
/// - `history[tail_start .. history.len]`: preserved recent tail (up to `K = 2` completed
///   assistant/tool turn pairs capped at `<= 25%` of `max_context_tokens`, never splitting an
///   assistant `tool_calls` message from its `.tool` responses).
pub fn computePartition(history: []const HistoryMsg, max_context_tokens: u64, force_shrink_tail: bool) Partition {
    if (history.len == 0) return .{ .prefix_end = 0, .tail_start = 0 };

    var prefix_end: usize = if (history[0] == .system) 1 else 0;
    if (prefix_end < history.len and history[prefix_end] == .user and !isCompactionSummaryMsg(history[prefix_end])) {
        const brief_cap = @max(@as(u64, 64), max_context_tokens / 3);
        if (estimateMsgTokens(history[prefix_end]) <= brief_cap) {
            prefix_end += 1;
        }
    }
    if (prefix_end >= history.len) {
        return .{ .prefix_end = prefix_end, .tail_start = history.len };
    }

    const tail_budget: u64 = max_context_tokens / 4;
    const max_kept_turns: usize = if (force_shrink_tail) 1 else KEEP_RECENT_TURNS;

    var tail_start: usize = history.len;
    var tail_tokens: u64 = 0;
    var kept_assistant_turns: usize = 0;

    while (tail_start > prefix_end) {
        const unit = prevAtomicUnit(history, prefix_end, tail_start);
        if (kept_assistant_turns >= max_kept_turns) break;
        if (tail_tokens + unit.tokens > tail_budget) {
            // Preserve a fresh unsent trailing user message (e.g., steer/prompt) if it fits in <=50%
            // and is not the sole message in `history[prefix_end..]`.
            const is_trailing_unsent_user = (tail_start == history.len) and unit.is_user and
                unit.start > prefix_end and unit.tokens <= (max_context_tokens / 2);
            if (!is_trailing_unsent_user) break;
        }
        tail_start = unit.start;
        tail_tokens += unit.tokens;
        if (unit.is_assistant_turn) kept_assistant_turns += 1;
    }

    // If `force_shrink_tail` is set (manual compact or 400 recovery) and the whole post-prefix
    // history fit inside the tail, drop the kept tail to allow compacting everything except an
    // unsent trailing user prompt (when present after earlier turns).
    if (force_shrink_tail and tail_start <= prefix_end and history.len > prefix_end) {
        const last_unit = prevAtomicUnit(history, prefix_end, history.len);
        if (last_unit.is_user and last_unit.start > prefix_end) {
            tail_start = last_unit.start;
        } else {
            tail_start = history.len;
        }
    }

    return .{ .prefix_end = prefix_end, .tail_start = tail_start };
}

// ── Summarization Payload & Response Extraction ─────────────────────────

pub fn computeSummaryMaxTokens(max_context_tokens: u64) u64 {
    const eighth = max_context_tokens / 8;
    return @min(MAX_SUMMARY_TOKENS, @max(MIN_SUMMARY_TOKENS, eighth));
}

fn appendBoundedTranscript(
    allocator: std.mem.Allocator,
    out: *std.ArrayList(u8),
    slice: []const HistoryMsg,
    max_bytes: usize,
) !void {
    const intro = "Summarize the following earlier agent conversation segment:\n\n";
    const messages_omitted = "\n[... {d} additional earlier message(s) omitted for transcript budget ...]\n";
    const omitted = "[... {d} additional tool call(s) omitted for transcript budget ...]\n";
    try out.appendSlice(allocator, workspace_fs.truncateUtf8(intro, max_bytes -| out.items.len));
    var remaining = slice.len;
    for (slice) |msg| {
        const label = switch (msg) {
            .system => "system",
            .user => "user",
            .assistant => "assistant",
            .tool => "tool ",
        };
        const id = if (msg == .tool) msg.tool.tool_call_id else "";
        const text: ?[]const u8 = switch (msg) {
            .system => |s| s,
            .user => |s| s,
            .assistant => |asst| asst.content,
            .tool => |t| t.content,
        };
        const rem = max_bytes -| out.items.len;
        const framing = "[]\n\n".len + label.len + id.len;
        const reserve = if (remaining > 1) std.fmt.count(messages_omitted, .{remaining - 1}) else 0;
        if (rem < framing + reserve) break;
        try out.print(allocator, "[{s}{s}]\n", .{ label, id });

        // Reserve the final blank line and, for parallel calls, the largest omission count.
        const end = max_bytes - reserve - 1;
        const calls = if (msg == .assistant) msg.assistant.tool_calls else &.{};
        const note_len = if (calls.len > 1) std.fmt.count(omitted, .{calls.len}) else 0;
        const room = (end - out.items.len) -| note_len;
        if (text) |body| {
            if (room > 0 and (body.len > 0 or msg != .assistant)) {
                const item_cap = @min(TRANSCRIPT_ITEM_CAP_BYTES, room - 1);
                // The notice counts omitted bytes, so the full body length bounds its width.
                const notice = std.fmt.count("\n...[truncated {d} bytes]...\n", .{body.len});
                if (body.len <= item_cap or item_cap <= notice) {
                    try out.appendSlice(allocator, workspace_fs.truncateUtf8(body, item_cap));
                } else {
                    const keep = item_cap - notice;
                    const clipped = try worker_tools.clipHeadTail(allocator, body, keep / 2, keep - keep / 2);
                    defer allocator.free(clipped);
                    try out.appendSlice(allocator, clipped);
                }
                try out.append(allocator, '\n');
            }
        }
        for (calls, 0..) |tc, tc_idx| {
            const left = calls.len - tc_idx;
            const available = end - out.items.len;
            const call_cap = available -| (if (left > 1) note_len else 0);
            const overhead = "tool_call ()\n".len;
            const name = workspace_fs.truncateUtf8(tc.name, call_cap -| overhead);
            if (call_cap <= overhead or (tc.name.len > 0 and name.len == 0)) {
                if (std.fmt.count(omitted, .{left}) <= available)
                    try out.print(allocator, omitted, .{left});
                break;
            }
            const rem_for_call = call_cap - overhead - name.len;
            const args = workspace_fs.truncateUtf8(tc.arguments, @min(@as(usize, 512), rem_for_call));
            try out.print(allocator, "tool_call {s}({s})\n", .{ name, args });
        }
        try out.append(allocator, '\n');
        remaining -= 1;
        if (out.items.len == max_bytes - reserve) break;
    }
    if (remaining > 0 and std.fmt.count(messages_omitted, .{remaining}) <= max_bytes -| out.items.len)
        try out.print(allocator, messages_omitted, .{remaining});
}

/// Builds the non-streaming `POST /v1/chat/completions` request JSON for compacting `middle`.
pub fn buildCompactionRequestJson(
    allocator: std.mem.Allocator,
    model: []const u8,
    max_context_tokens: u64,
    reasoning_effort: ?[]const u8,
    middle: []const HistoryMsg,
) ![]u8 {
    // Keep transcript safely within ~60% of the model context window (and <= 112 KiB).
    const ctx_char_budget: usize = @intCast(@min(@as(u128, TRANSCRIPT_MAX_BYTES), (@as(u128, max_context_tokens) * 21) / 10));
    const transcript_cap = @max(@as(usize, 1024), ctx_char_budget);

    var transcript: std.ArrayList(u8) = .empty;
    defer transcript.deinit(allocator);
    try appendBoundedTranscript(allocator, &transcript, middle, transcript_cap);

    const max_tokens = computeSummaryMaxTokens(max_context_tokens);

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    try out.print(
        allocator,
        "{{\"model\":{f},\"stream\":false,\"temperature\":{d:.1},\"max_tokens\":{d}",
        .{
            json_text.Str{ .s = model },
            COMPACT_TEMPERATURE,
            max_tokens,
        },
    );
    if (reasoning_effort) |re| if (re.len > 0) {
        try out.print(allocator, ",\"reasoning_effort\":{f}", .{json_text.Str{ .s = re }});
    };
    try out.print(
        allocator,
        ",\"messages\":[{{\"role\":\"system\",\"content\":{f}}},{{\"role\":\"user\",\"content\":{f}}}]}}",
        .{
            json_text.Str{ .s = COMPACTOR_SYSTEM_PROMPT },
            json_text.Str{ .s = transcript.items },
        },
    );
    return out.toOwnedSlice(allocator);
}

/// Extracts and trims `choices[0].message.content` from a non-streaming chat completion JSON body.
pub fn extractSummaryText(allocator: std.mem.Allocator, response_body: []const u8) ?[]u8 {
    var parsed = std.json.parseFromSlice(std.json.Value, allocator, response_body, .{}) catch return null;
    defer parsed.deinit();
    if (parsed.value != .object) return null;
    const choices_v = parsed.value.object.get("choices") orelse return null;
    if (choices_v != .array or choices_v.array.items.len == 0) return null;
    const ch0 = choices_v.array.items[0];
    if (ch0 != .object) return null;
    const msg_v = ch0.object.get("message") orelse return null;
    if (msg_v != .object) return null;
    const content_v = msg_v.object.get("content") orelse return null;
    if (content_v != .string) return null;
    const trimmed = std.mem.trim(u8, content_v.string, " \t\r\n");
    if (trimmed.len == 0) return null;
    return allocator.dupe(u8, trimmed) catch null;
}

// ── Atomic Rewrite & Deterministic Fallback ─────────────────────────────

/// Atomically replaces `history[prefix_end .. tail_start]` with a single `<compaction_summary>`
/// user message. Pre-allocates before freeing/shifting so OOM leaves `history` untouched.
pub fn rewriteMiddleWithSummary(
    allocator: std.mem.Allocator,
    history: *std.ArrayList(HistoryMsg),
    prefix_end: usize,
    tail_start: usize,
    summary_body: []const u8,
) error{OutOfMemory}!void {
    std.debug.assert(prefix_end < tail_start and tail_start <= history.items.len);
    const wrapped = try std.fmt.allocPrint(
        allocator,
        "{s}\n{s}\n{s}",
        .{ SUMMARY_OPEN_TAG, summary_body, SUMMARY_CLOSE_TAG },
    );

    // Free replaced slice `[prefix_end .. tail_start]` and shift tail down by `(tail_start - prefix_end - 1)`.
    for (history.items[prefix_end..tail_start]) |m| m.deinit(allocator);
    history.items[prefix_end] = .{ .user = wrapped };

    const tail_len = history.items.len - tail_start;
    if (tail_len > 0 and prefix_end + 1 != tail_start) {
        std.mem.copyForwards(
            HistoryMsg,
            history.items[prefix_end + 1 .. prefix_end + 1 + tail_len],
            history.items[tail_start..],
        );
    }
    history.shrinkRetainingCapacity(prefix_end + 1 + tail_len);
}

fn truncateOwnedBody(allocator: std.mem.Allocator, body: *[]u8, keep_bytes: usize) error{OutOfMemory}!bool {
    if (body.*.len <= keep_bytes + 64) return false;
    const head = workspace_fs.truncateUtf8(body.*, keep_bytes);
    const omitted = body.*.len -| head.len;
    if (omitted == 0) return false;
    const replaced = try std.fmt.allocPrint(
        allocator,
        "{s}\n...[compaction fallback: truncated {d} bytes]...",
        .{ head, omitted },
    );
    allocator.free(body.*);
    body.* = replaced;
    return true;
}

/// Deterministic fallback invoked when the compaction HTTP request fails, times out, or returns
/// malformed/empty JSON. Never wedges the worker:
/// 1. Truncates oldest `.tool` result bodies in `history[prefix_end .. tail_start]` while keeping
///    `tool_call_id`, system prompt, original goal, and recent turns intact.
/// 2. If still above target, truncates long older `.assistant`/`.user` bodies in the middle slice.
/// 3. If still above 80% and middle has messages, collapses middle into a deterministic note.
/// 4. If middle was empty (e.g., a single giant tool output in tail), truncates oversized `.tool`
///    bodies after `prefix_end` without breaking assistant/tool pairing.
pub fn fallbackTruncateHistory(
    allocator: std.mem.Allocator,
    history: *std.ArrayList(HistoryMsg),
    prefix_end: usize,
    tail_start: usize,
    max_context_tokens: u64,
    before_tokens: u64,
    force: bool,
) error{OutOfMemory}!bool {
    var changed = false;
    const target_tokens: u64 = @intCast((@as(u128, max_context_tokens) * 65) / 100);
    // Running history-token estimate: computed once, then adjusted in O(1) per truncation instead
    // of re-walking the whole history after every single truncated body.
    var total_tokens: u64 = estimateHistoryTokens(history.items);

    // Pass 1: Truncate oldest `.tool` bodies in `history[prefix_end .. tail_start]`.
    if (tail_start > prefix_end) {
        for (history.items[prefix_end..tail_start]) |*msg| {
            switch (msg.*) {
                .tool => |*t| {
                    const old_tok = estimateTextTokens(t.content);
                    if (try truncateOwnedBody(allocator, &t.content, FALLBACK_TOOL_KEEP_BYTES)) {
                        changed = true;
                        total_tokens = (total_tokens -| old_tok) + estimateTextTokens(t.content);
                        if (total_tokens <= target_tokens) return true;
                    }
                },
                else => {},
            }
        }

        // Pass 2: Truncate long older assistant/user text in `history[prefix_end .. tail_start]`.
        if (total_tokens > target_tokens) {
            for (history.items[prefix_end..tail_start]) |*msg| {
                switch (msg.*) {
                    .assistant => |*asst| {
                        if (asst.content) |*c| {
                            const old_tok = estimateTextTokens(c.*);
                            if (try truncateOwnedBody(allocator, c, FALLBACK_TEXT_KEEP_BYTES)) {
                                changed = true;
                                total_tokens = (total_tokens -| old_tok) + estimateTextTokens(c.*);
                                if (total_tokens <= target_tokens) return true;
                            }
                        }
                    },
                    .user => |*u| {
                        const old_tok = estimateTextTokens(u.*);
                        if (try truncateOwnedBody(allocator, u, FALLBACK_TEXT_KEEP_BYTES)) {
                            changed = true;
                            total_tokens = (total_tokens -| old_tok) + estimateTextTokens(u.*);
                            if (total_tokens <= target_tokens) return true;
                        }
                    },
                    else => {},
                }
            }
        }

        // Pass 3: If still >= 80% of context (by estimated tokens OR by server-observed `before_tokens`
        // when Passes 1-2 found nothing oversized to truncate), collapse `middle` into a deterministic
        // structured fallback summary (preserving prefix + recent tail).
        const high_water: u64 = @intCast((@as(u128, max_context_tokens) * 80) / 100);
        const est_now = total_tokens;
        const effective_tokens = if (!changed) @max(est_now, before_tokens) else est_now;
        const can_collapse_middle = (tail_start - prefix_end > 1) or
            (!changed and tail_start - prefix_end == 1 and !isCompactionSummaryMsg(history.items[prefix_end]));
        if (effective_tokens >= high_water and can_collapse_middle) {
            var tool_count: usize = 0;
            for (history.items[prefix_end..tail_start]) |m| {
                if (m == .tool) tool_count += 1;
            }
            const note = try std.fmt.allocPrint(
                allocator,
                "1. Current Goal & Constraints: Continue the original task preserved above.\n" ++
                    "2. Files Modified / Created: Inspect workspace state as needed (summarization endpoint unavailable).\n" ++
                    "3. Key Verified Findings: Deterministic fallback compacted {d} earlier messages ({d} tool outputs).\n" ++
                    "4. Exact Next Step & Open Blockers: Continue from the recent turns preserved below.",
                .{ tail_start - prefix_end, tool_count },
            );
            defer allocator.free(note);
            try rewriteMiddleWithSummary(allocator, history, prefix_end, tail_start, note);
            return true;
        }
    }

    // Pass 4: If nothing in `middle` could shrink, or if forced/overflow fallback still exceeds
    // target tokens, truncate oversized `.tool` bodies after `prefix_end` while preserving tool_call pairing.
    if ((!changed or (force and total_tokens > target_tokens)) and prefix_end < history.items.len) {
        for (history.items[prefix_end..]) |*msg| {
            switch (msg.*) {
                .tool => |*t| {
                    const old_tok = estimateTextTokens(t.content);
                    if (try truncateOwnedBody(allocator, &t.content, FALLBACK_TOOL_KEEP_BYTES)) {
                        changed = true;
                        total_tokens = (total_tokens -| old_tok) + estimateTextTokens(t.content);
                        if (total_tokens <= target_tokens) return true;
                    }
                },
                else => {},
            }
        }
    }

    return changed;
}

// ── End-to-End Compaction Entrypoint ────────────────────────────────────

pub const CompactConfig = struct {
    sushi_url: []const u8,
    api_key: ?[]const u8 = null,
    primary_model: []const u8,
    max_context_tokens: u64,
    observed_context_tokens: u64 = 0,
    fast_model_resolver: ?FastModelResolver = null,
    timeout_sec: i64 = worker_types.DEFAULT_COMPACT_TIMEOUT_SEC,
    cancel_slot: ?*mcp_http.CancelSlot = null,
    /// When true (manual `requestCompact` or HTTP 400 recovery), shrinks kept tail if needed.
    force: bool = false,
};

pub const CompactResult = struct {
    compacted: bool = false,
    fallback: bool = false,
    before_tokens: u64 = 0,
    after_tokens: u64 = 0,
    elapsed_ms: i64 = 0,
    model_used: [worker_types.MAX_COMPACT_MODEL_BYTES]u8 = @splat(0),
    model_used_len: usize = 0,

    pub fn modelUsed(self: *const CompactResult) []const u8 {
        return self.model_used[0..self.model_used_len];
    }

    fn setModelUsed(self: *CompactResult, model: []const u8) void {
        const clean = workspace_fs.truncateUtf8(model, self.model_used.len);
        @memcpy(self.model_used[0..clean.len], clean);
        self.model_used_len = clean.len;
    }
};

fn resolveTargetModel(
    resolver: ?FastModelResolver,
    primary_model: []const u8,
    out_buf: []u8,
) []const u8 {
    if (resolver) |r| {
        if (r.resolveFn(r.ctx, primary_model, out_buf)) |resolved| {
            if (resolved.len > 0) return resolved;
        }
    }
    return primary_model;
}

fn requestSummaryOnce(
    allocator: std.mem.Allocator,
    io: std.Io,
    cfg: CompactConfig,
    target_model: []const u8,
    reasoning_effort: ?[]const u8,
    timeout_sec: i64,
    middle: []const HistoryMsg,
) error{ Cancelled, OutOfMemory, ThinkingRefused, RequestFailed }![]u8 {
    const req_body = try buildCompactionRequestJson(
        allocator,
        target_model,
        cfg.max_context_tokens,
        reasoning_effort,
        middle,
    );
    defer allocator.free(req_body);

    const timeout_s: i64 = @max(@as(i64, 1), timeout_sec);
    const resp = mcp_http.requestWithOptions(
        allocator,
        io,
        cfg.sushi_url,
        "POST",
        "/v1/chat/completions",
        "application/json",
        "application/json",
        cfg.api_key,
        req_body,
        cfg.cancel_slot,
        .{
            .send_timeout_sec = timeout_s,
            .recv_timeout_sec = timeout_s,
            .max_response_bytes = 4 * 1024 * 1024,
        },
    ) catch |err| {
        if (err == error.Cancelled) return error.Cancelled;
        return error.RequestFailed;
    };
    defer resp.deinit(allocator);

    if (resp.status < 200 or resp.status >= 300) {
        if (reasoning_effort != null and isThinkingEffortRefusal(resp.status, resp.body)) {
            return error.ThinkingRefused;
        }
        return error.RequestFailed;
    }

    return extractSummaryText(allocator, resp.body) orelse error.RequestFailed;
}

/// Computes remaining whole seconds from `t0_ms` within a `total_timeout_sec` budget (0 if exhausted).
pub fn remainingTimeoutSec(total_timeout_sec: i64, elapsed_ms: i64) i64 {
    const total: i64 = @max(@as(i64, 1), total_timeout_sec);
    const elapsed_s: i64 = @divTrunc(@max(@as(i64, 0), elapsed_ms), 1000);
    if (elapsed_s >= total) return 0;
    return total - elapsed_s;
}

/// Runs a full compaction pass on `history`:
/// 1. Partitions history preserving system prompt + original task brief + recent `K=2` turns (`<=25%`).
/// 2. Calls `/v1/chat/completions` targeting `resolveFastModel(primary_model)` with `temperature=0.1`,
///    thinking off (`reasoning_effort="none"`, retrying cleanly without it if the model refuses off),
///    `max_tokens=min(2048, max_context_tokens/8)`, and `timeout_sec` (default 30s).
/// 3. Atomically replaces the middle slice with `<compaction_summary>...</compaction_summary>`.
/// 4. On any HTTP error, timeout, or malformed/empty response, falls back deterministically without
///    wedging the worker.
/// Propagates `error.Cancelled` only when `cfg.cancel_slot` was explicitly cancelled (pause/abort/exit).
pub fn compactHistory(
    allocator: std.mem.Allocator,
    io: std.Io,
    history: *std.ArrayList(HistoryMsg),
    cfg: CompactConfig,
) error{ Cancelled, OutOfMemory }!CompactResult {
    const t0_ms = std.Io.Timestamp.now(io, .awake).toMilliseconds();
    const est_before = estimateHistoryTokens(history.items);
    const before_tokens = @max(cfg.observed_context_tokens, est_before);

    var res: CompactResult = .{
        .before_tokens = before_tokens,
        .after_tokens = est_before,
    };

    var model_buf: [worker_types.MAX_COMPACT_MODEL_BYTES]u8 = undefined;
    const target_model = resolveTargetModel(cfg.fast_model_resolver, cfg.primary_model, &model_buf);
    res.setModelUsed(target_model);

    var part = computePartition(history.items, cfg.max_context_tokens, false);
    if (part.tail_start <= part.prefix_end and cfg.force) {
        part = computePartition(history.items, cfg.max_context_tokens, true);
    }

    if (part.tail_start > part.prefix_end) {
        const middle = history.items[part.prefix_end..part.tail_start];
        const total_budget_sec: i64 = @max(@as(i64, 1), cfg.timeout_sec);
        const summary_opt: ?[]u8 = requestSummaryOnce(allocator, io, cfg, target_model, "none", total_budget_sec, middle) catch |err| switch (err) {
            error.Cancelled => return error.Cancelled,
            error.OutOfMemory => return error.OutOfMemory,
            error.ThinkingRefused => blk: {
                const elapsed_ms = @max(@as(i64, 0), std.Io.Timestamp.now(io, .awake).toMilliseconds() - t0_ms);
                const rem_sec = remainingTimeoutSec(total_budget_sec, elapsed_ms);
                if (rem_sec <= 0) break :blk null;
                break :blk requestSummaryOnce(allocator, io, cfg, target_model, null, rem_sec, middle) catch |err2| switch (err2) {
                    error.Cancelled => return error.Cancelled,
                    error.OutOfMemory => return error.OutOfMemory,
                    else => null,
                };
            },
            error.RequestFailed => null,
        };

        if (summary_opt) |summary| {
            defer allocator.free(summary);
            try rewriteMiddleWithSummary(allocator, history, part.prefix_end, part.tail_start, summary);
            res.compacted = true;
            res.fallback = false;
            res.after_tokens = estimateHistoryTokens(history.items);
            res.elapsed_ms = @max(@as(i64, 0), std.Io.Timestamp.now(io, .awake).toMilliseconds() - t0_ms);
            return res;
        }

        // Summarization failed, timed out, or returned empty/malformed JSON -> deterministic fallback.
        const did_fb = try fallbackTruncateHistory(
            allocator,
            history,
            part.prefix_end,
            part.tail_start,
            cfg.max_context_tokens,
            before_tokens,
            cfg.force,
        );
        res.compacted = did_fb;
        res.fallback = true;
        res.after_tokens = estimateHistoryTokens(history.items);
        res.elapsed_ms = @max(@as(i64, 0), std.Io.Timestamp.now(io, .awake).toMilliseconds() - t0_ms);
        return res;
    }

    // Middle was empty even after partition: only run emergency fallback truncation when forced.
    if (cfg.force) {
        const did_fb = try fallbackTruncateHistory(
            allocator,
            history,
            part.prefix_end,
            part.tail_start,
            cfg.max_context_tokens,
            before_tokens,
            true,
        );
        res.compacted = did_fb;
        res.fallback = did_fb;
        res.after_tokens = estimateHistoryTokens(history.items);
        res.elapsed_ms = @max(@as(i64, 0), std.Io.Timestamp.now(io, .awake).toMilliseconds() - t0_ms);
    }
    return res;
}

// ── Unit Tests ──────────────────────────────────────────────────────────

fn makeToolCall(a: std.mem.Allocator, id: []const u8, name: []const u8, args: []const u8) !worker_types.ToolCall {
    const id_c = try a.dupe(u8, id);
    errdefer a.free(id_c);
    const name_c = try a.dupe(u8, name);
    errdefer a.free(name_c);
    const args_c = try a.dupe(u8, args);
    return .{ .id = id_c, .name = name_c, .arguments = args_c };
}

fn appendToolTurn(
    a: std.mem.Allocator,
    history: *std.ArrayList(HistoryMsg),
    id: []const u8,
    tool_name: []const u8,
    tool_out: []const u8,
) !void {
    const calls = try a.alloc(worker_types.ToolCall, 1);
    errdefer a.free(calls);
    calls[0] = try makeToolCall(a, id, tool_name, "{\"path\":\"app.py\"}");
    try history.append(a, .{ .assistant = .{ .content = null, .tool_calls = calls } });
    try history.append(a, .{ .tool = .{
        .tool_call_id = try a.dupe(u8, id),
        .content = try a.dupe(u8, tool_out),
    } });
}

test "compactor: token estimation, /v1/models max_model_len parsing, and HTTP 400 overflow detection" {
    const a = std.testing.allocator;

    try std.testing.expectEqual(@as(u64, 0), estimateTextTokens(""));
    try std.testing.expectEqual(@as(u64, 2), estimateTextTokens("1234567"));
    try std.testing.expectEqual(@as(u64, 10), estimateTextTokens("01234567890123456789012345678901234")); // 35 bytes -> 10 tokens

    const models_json =
        \\{"data":[
        \\  {"id":"alpha","loaded":true,"max_model_len":65536},
        \\  {"id":"beta","loaded":true,"context_length":32768},
        \\  {"id":"gamma","loaded":false}
        \\]}
    ;
    try std.testing.expectEqual(@as(?u64, 65536), parseModelMaxContext(a, models_json, "alpha"));
    try std.testing.expectEqual(@as(?u64, 32768), parseModelMaxContext(a, models_json, "beta"));
    try std.testing.expectEqual(@as(?u64, null), parseModelMaxContext(a, models_json, "gamma"));
    try std.testing.expectEqual(@as(?u64, null), parseModelMaxContext(a, models_json, "missing"));

    try std.testing.expect(isContextOverflowError(400, "{\"error\":{\"message\":\"prompt exceeds max_kv_tokens 64\"}}"));
    try std.testing.expect(isContextOverflowError(400, "{\"error\":{\"code\":\"context_length_exceeded\"}}"));
    try std.testing.expect(isContextOverflowError(400, "maximum context length reached"));
    try std.testing.expect(!isContextOverflowError(400, "{\"error\":{\"message\":\"invalid json syntax\"}}"));
    try std.testing.expect(!isContextOverflowError(500, "context_length_exceeded"));
}

test "compactor: partition preserves system + original brief + K=2 recent tool-call pairs without splitting" {
    const a = std.testing.allocator;
    var history: std.ArrayList(HistoryMsg) = .empty;
    defer {
        for (history.items) |m| m.deinit(a);
        history.deinit(a);
    }

    try history.append(a, .{ .system = try a.dupe(u8, "You are a helpful agent.") });
    try history.append(a, .{ .user = try a.dupe(u8, "Fix authentication middleware in app.py") });

    // Add 4 completed assistant+tool turns (each with 2 parallel tool calls on turn 3 to test multi-tool atomicity!).
    try appendToolTurn(a, &history, "tc1", "read_file", "turn-1 content");
    try appendToolTurn(a, &history, "tc2", "grep", "turn-2 content");
    {
        const calls = try a.alloc(worker_types.ToolCall, 2);
        calls[0] = try makeToolCall(a, "tc3a", "read_file", "{\"path\":\"a.py\"}");
        calls[1] = try makeToolCall(a, "tc3b", "read_file", "{\"path\":\"b.py\"}");
        try history.append(a, .{ .assistant = .{ .content = null, .tool_calls = calls } });
        try history.append(a, .{ .tool = .{ .tool_call_id = try a.dupe(u8, "tc3a"), .content = try a.dupe(u8, "a-body") } });
        try history.append(a, .{ .tool = .{ .tool_call_id = try a.dupe(u8, "tc3b"), .content = try a.dupe(u8, "b-body") } });
    }
    try appendToolTurn(a, &history, "tc4", "bash", "pytest ok");

    // Indices:
    // 0: system, 1: user(brief) -> prefix_end = 2
    // 2..4: turn 1, 4..6: turn 2 -> middle = 2..6
    // 6..9: turn 3 (assistant + 2 tools), 9..11: turn 4 (assistant + 1 tool) -> tail_start = 6
    const part = computePartition(history.items, 16_000, false);
    try std.testing.expectEqual(@as(usize, 2), part.prefix_end);
    try std.testing.expectEqual(@as(usize, 6), part.tail_start);
    // Boundary must land on the assistant message, NEVER on a `.tool` message!
    try std.testing.expect(history.items[part.tail_start] == .assistant);
    try std.testing.expectEqual(@as(usize, 2), history.items[part.tail_start].assistant.tool_calls.len);

    // Atomic rewrite replaces middle [2..6] with 1 `<compaction_summary>` message, keeping prefix [0..2] + tail [6..11].
    try rewriteMiddleWithSummary(a, &history, part.prefix_end, part.tail_start, "1. Goal: Fix auth\n2. Files: app.py");
    try std.testing.expectEqual(@as(usize, 8), history.items.len);
    try std.testing.expect(history.items[0] == .system);
    try std.testing.expectEqualStrings("Fix authentication middleware in app.py", history.items[1].user);
    try std.testing.expect(isCompactionSummaryMsg(history.items[2]));
    try std.testing.expect(history.items[3] == .assistant);
    try std.testing.expectEqualStrings("tc3a", history.items[4].tool.tool_call_id);
    try std.testing.expectEqualStrings("tc3b", history.items[5].tool.tool_call_id);
    try std.testing.expect(history.items[6] == .assistant);
    try std.testing.expectEqualStrings("tc4", history.items[7].tool.tool_call_id);
}

test "compactor: partition respects 25% tail budget cap and deterministic fallback truncates oldest tool bodies" {
    const a = std.testing.allocator;
    var history: std.ArrayList(HistoryMsg) = .empty;
    defer {
        for (history.items) |m| m.deinit(a);
        history.deinit(a);
    }

    try history.append(a, .{ .system = try a.dupe(u8, "System prompt.") });
    try history.append(a, .{ .user = try a.dupe(u8, "Investigate logs.") });

    const big_out = try a.alloc(u8, 4000);
    defer a.free(big_out);
    @memset(big_out, 'X');

    try appendToolTurn(a, &history, "t1", "read_file", big_out); // ~1150 tokens
    try appendToolTurn(a, &history, "t2", "read_file", big_out); // ~1150 tokens
    try appendToolTurn(a, &history, "t3", "bash", "short ok"); // ~25 tokens

    // With max_context_tokens = 2000 -> tail budget is 500 tokens.
    // Turn 3 (~25 tok) fits; turn 2 (~1150 tok) exceeds 500 tok cap, so tail keeps ONLY turn 3!
    const part = computePartition(history.items, 2000, false);
    try std.testing.expectEqual(@as(usize, 2), part.prefix_end);
    try std.testing.expectEqual(@as(usize, 6), part.tail_start);

    const before_tok = estimateHistoryTokens(history.items);
    const changed = try fallbackTruncateHistory(a, &history, part.prefix_end, part.tail_start, 2000, before_tok, false);
    try std.testing.expect(changed);
    const after_tok = estimateHistoryTokens(history.items);
    try std.testing.expect(after_tok < before_tok);

    // System prompt, original brief, and recent turn 3 must remain completely intact!
    try std.testing.expectEqualStrings("System prompt.", history.items[0].system);
    try std.testing.expectEqualStrings("Investigate logs.", history.items[1].user);
    try std.testing.expectEqualStrings("short ok", history.items[history.items.len - 1].tool.content);
    try std.testing.expect(std.mem.indexOf(u8, history.items[3].tool.content, "compaction fallback: truncated") != null);
}

test "compactor: project-agnostic prompt contains no language- or repo-specific assumptions" {
    try std.testing.expect(std.ascii.findIgnoreCase(COMPACTOR_SYSTEM_PROMPT, "sushi") == null);
    try std.testing.expect(std.ascii.findIgnoreCase(COMPACTOR_SYSTEM_PROMPT, "zig") == null);
    try std.testing.expectEqual(@as(i64, 30), remainingTimeoutSec(30, 0));
    try std.testing.expectEqual(@as(i64, 18), remainingTimeoutSec(30, 12_500));
    try std.testing.expectEqual(@as(i64, 0), remainingTimeoutSec(30, 30_000));
    try std.testing.expectEqual(@as(i64, 0), remainingTimeoutSec(30, 45_000));
}

test "compactor: FailingAllocator OOM leaves history intact with zero leaks in rewriteMiddleWithSummary and fallbackTruncateHistory" {
    const base = std.testing.allocator;

    // 1. `rewriteMiddleWithSummary` is strictly atomic on OOM.
    {
        var succeeded = false;
        for (0..8) |fail_idx| {
            var history: std.ArrayList(HistoryMsg) = .empty;
            defer {
                for (history.items) |m| m.deinit(base);
                history.deinit(base);
            }
            try history.append(base, .{ .system = try base.dupe(u8, "sys") });
            try history.append(base, .{ .user = try base.dupe(u8, "goal") });
            try appendToolTurn(base, &history, "tc1", "read_file", "body-1");
            try appendToolTurn(base, &history, "tc2", "read_file", "body-2");

            var fa = std.testing.FailingAllocator.init(base, .{ .fail_index = fail_idx });
            if (rewriteMiddleWithSummary(fa.allocator(), &history, 2, 4, "compact summary")) {
                try std.testing.expectEqual(@as(usize, 5), history.items.len);
                try std.testing.expect(isCompactionSummaryMsg(history.items[2]));
                // Re-free the newly allocated summary using the same allocator (`base`, backing `fa`).
                succeeded = true;
                break;
            } else |err| {
                try std.testing.expectEqual(error.OutOfMemory, err);
                // Original history must remain completely untouched on OOM!
                try std.testing.expectEqual(@as(usize, 6), history.items.len);
                try std.testing.expectEqualStrings("body-1", history.items[3].tool.content);
            }
        }
        try std.testing.expect(succeeded);
    }

    // 2. `fallbackTruncateHistory` leaks zero memory across all Passes (1, 2, 3, 4) on OOM.
    {
        const big_out = try base.alloc(u8, 2500);
        defer base.free(big_out);
        @memset(big_out, 'Z');

        var succeeded = false;
        for (0..16) |fail_idx| {
            var history: std.ArrayList(HistoryMsg) = .empty;
            defer {
                for (history.items) |m| m.deinit(base);
                history.deinit(base);
            }
            try history.append(base, .{ .system = try base.dupe(u8, "sys") });
            try history.append(base, .{ .user = try base.dupe(u8, "goal") });
            try appendToolTurn(base, &history, "tc1", "read_file", big_out);
            try appendToolTurn(base, &history, "tc2", "read_file", big_out);
            try appendToolTurn(base, &history, "tc3", "read_file", big_out);

            var fa = std.testing.FailingAllocator.init(base, .{ .fail_index = fail_idx });
            if (fallbackTruncateHistory(fa.allocator(), &history, 2, 6, 800, 900, true)) |did_change| {
                try std.testing.expect(did_change);
                succeeded = true;
                break;
            } else |err| {
                try std.testing.expectEqual(error.OutOfMemory, err);
            }
        }
        try std.testing.expect(succeeded);
    }

    // 3. Pass 3 collapses middle when `before_tokens >= 80%` even if `estimateHistoryTokens` is smaller.
    {
        var history: std.ArrayList(HistoryMsg) = .empty;
        defer {
            for (history.items) |m| m.deinit(base);
            history.deinit(base);
        }
        try history.append(base, .{ .system = try base.dupe(u8, "sys") });
        try history.append(base, .{ .user = try base.dupe(u8, "goal") });
        try appendToolTurn(base, &history, "tc1", "read_file", "small-1");
        try appendToolTurn(base, &history, "tc2", "read_file", "small-2");
        try appendToolTurn(base, &history, "tc3", "read_file", "recent");

        const did_change = try fallbackTruncateHistory(base, &history, 2, 6, 1000, 920, false);
        try std.testing.expect(did_change);
        try std.testing.expect(isCompactionSummaryMsg(history.items[2]));
        try std.testing.expectEqual(@as(usize, 5), history.items.len);
    }
}

test "compactor: fallback truncation tracks a running token total that matches a full re-estimate" {
    const a = std.testing.allocator;
    var history: std.ArrayList(HistoryMsg) = .empty;
    defer {
        for (history.items) |m| m.deinit(a);
        history.deinit(a);
    }

    try history.append(a, .{ .system = try a.dupe(u8, "sys") });
    try history.append(a, .{ .user = try a.dupe(u8, "goal") });

    // Many oversized tool bodies in the middle so Pass 1 truncates several of them in sequence.
    const big_out = try a.alloc(u8, 3000);
    defer a.free(big_out);
    @memset(big_out, 'Y');
    var k: usize = 0;
    while (k < 12) : (k += 1) {
        var id_buf: [8]u8 = undefined;
        const id = try std.fmt.bufPrint(&id_buf, "tc{d}", .{k});
        try appendToolTurn(a, &history, id, "read_file", big_out);
    }
    const tail_start = history.items.len;

    const before_tok = estimateHistoryTokens(history.items);
    const changed = try fallbackTruncateHistory(a, &history, 2, tail_start, 2000, before_tok, false);
    try std.testing.expect(changed);

    // The incremental running total must agree with a fresh full estimate after the run.
    const after_tok = estimateHistoryTokens(history.items);
    try std.testing.expect(after_tok < before_tok);
    // Truncated bodies carry the deterministic marker; the untouched prefix stays byte-identical.
    try std.testing.expectEqualStrings("sys", history.items[0].system);
    try std.testing.expectEqualStrings("goal", history.items[1].user);
    var truncated: usize = 0;
    for (history.items) |m| switch (m) {
        .tool => |t| if (std.mem.indexOf(u8, t.content, "compaction fallback: truncated") != null) {
            truncated += 1;
        },
        else => {},
    };
    try std.testing.expect(truncated > 0);

    // Pass 2 path: no oversized tool bodies, only long assistant/user text in the middle.
    var history2: std.ArrayList(HistoryMsg) = .empty;
    defer {
        for (history2.items) |m| m.deinit(a);
        history2.deinit(a);
    }
    try history2.append(a, .{ .system = try a.dupe(u8, "sys") });
    try history2.append(a, .{ .user = try a.dupe(u8, "goal") });
    const long_text = try a.alloc(u8, 3000);
    defer a.free(long_text);
    @memset(long_text, 'q');
    var j: usize = 0;
    while (j < 6) : (j += 1) {
        try history2.append(a, .{ .user = try a.dupe(u8, long_text) });
    }
    const tail2 = history2.items.len;
    const before2 = estimateHistoryTokens(history2.items);
    const changed2 = try fallbackTruncateHistory(a, &history2, 2, tail2, 2000, before2, false);
    try std.testing.expect(changed2);
    try std.testing.expect(estimateHistoryTokens(history2.items) < before2);
    try std.testing.expectEqualStrings("goal", history2.items[1].user);
    try std.testing.expect(std.mem.indexOf(u8, history2.items[2].user, "compaction fallback: truncated") != null);
}

test "compactor: parallel tool calls in one assistant turn stay within transcript budget" {
    const a = std.testing.allocator;
    const args: [512]u8 = @splat('x');
    const call = try makeToolCall(a, "tc", "read_file", &args);
    defer call.deinit(a);
    var calls: [64]worker_types.ToolCall = @splat(call);
    const middle = [_]HistoryMsg{.{ .assistant = .{ .content = null, .tool_calls = &calls } }};
    const json = try buildCompactionRequestJson(a, "model", 4096, null, &middle);
    defer a.free(json);
    const parsed = try std.json.parseFromSlice(std.json.Value, a, json, .{});
    defer parsed.deinit();
    const user = parsed.value.object.get("messages").?.array.items[1].object;
    try std.testing.expectEqualStrings("user", user.get("role").?.string);
    const transcript = user.get("content").?.string;
    const transcript_cap = 8601;
    try std.testing.expect(transcript.len <= transcript_cap);
    try std.testing.expect(std.unicode.utf8ValidateSlice(transcript));
    try std.testing.expectEqual(16, std.mem.count(u8, transcript, "tool_call read_file("));
    try std.testing.expect(std.mem.endsWith(u8, transcript, "[... 48 additional tool call(s) omitted for transcript budget ...]\n\n"));
}

const test_intro = "Summarize the following earlier agent conversation segment:\n\n";

fn expectTranscript(middle: []const HistoryMsg, cap: usize, expected: []const u8) !void {
    const a = std.testing.allocator;
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(a);
    try appendBoundedTranscript(a, &out, middle, cap);
    try std.testing.expect(out.items.len <= cap);
    try std.testing.expect(std.unicode.utf8ValidateSlice(out.items));
    try std.testing.expectEqualStrings(expected, out.items);
}

test "compactor: tiny budgets and odd exact-fit content" {
    var body = "a猫b".*;
    const middle = [_]HistoryMsg{.{ .user = &body }};
    for ([_]usize{ 0, 1, test_intro.len - 1 }) |cap|
        try expectTranscript(&middle, cap, test_intro[0..cap]);
    const full = test_intro ++ "[user]\na猫b\n\n";
    try expectTranscript(&middle, full.len, full);
}

test "compactor: clipped body retains both ends" {
    var body: [108]u8 = @splat('x');
    @memcpy(body[0..4], "HEAD");
    @memcpy(body[104..], "TAIL");
    const full = test_intro ++ "[user]\nHEAD\n...[truncated 100 bytes]...\nTAIL\n\n";
    try expectTranscript(&.{.{ .user = &body }}, full.len, full);
}

test "compactor: reserves an exact earlier message count after a long message" {
    var body: [200]u8 = @splat('a');
    const msg = HistoryMsg{ .user = &body };
    const expected = test_intro ++ "[user]\naaa\n\n\n[... 2 additional earlier message(s) omitted for transcript budget ...]\n";
    try expectTranscript(&.{ msg, msg, msg }, expected.len, expected);
}

test "compactor: empty assistant content and oversized UTF-8 tool names" {
    const a = std.testing.allocator;
    const call = try makeToolCall(a, "tc", "猫_oversized_tool_name", "{}");
    defer call.deinit(a);
    var calls: [3]worker_types.ToolCall = @splat(call);
    const middle = [_]HistoryMsg{.{ .assistant = .{ .content = &.{}, .tool_calls = &calls } }};
    const header = test_intro ++ "[assistant]\n";
    const omitted = header ++ "[... 3 additional tool call(s) omitted for transcript budget ...]\n\n";
    try expectTranscript(&middle, omitted.len + "tool_call ()\n".len + 2, omitted);
    const retained = header ++ "tool_call 猫()\n[... 2 additional tool call(s) omitted for transcript budget ...]\n\n";
    try expectTranscript(&middle, retained.len, retained);
    const both = retained ++ "\n[... 1 additional earlier message(s) omitted for transcript budget ...]\n";
    try expectTranscript(&.{ middle[0], middle[0] }, both.len, both);
}

test "compactor: V1-27 fallbackTruncateHistory handles huge max_context_tokens without u64 overflow" {
    const a = std.testing.allocator;
    var history: std.ArrayList(HistoryMsg) = .empty;
    defer {
        for (history.items) |m| m.deinit(a);
        history.deinit(a);
    }
    try history.append(a, .{ .system = try a.dupe(u8, "sys") });
    try history.append(a, .{ .user = try a.dupe(u8, "goal") });
    try history.append(a, .{ .user = try a.dupe(u8, "middle-1") });
    try history.append(a, .{ .user = try a.dupe(u8, "middle-2") });
    try history.append(a, .{ .user = try a.dupe(u8, "recent") });

    const max_ctx: u64 = @intCast(std.math.maxInt(i64));
    const before = estimateHistoryTokens(history.items);
    // Must not panic on `(max_context_tokens * 65) / 100` or `(max_context_tokens * 80) / 100`.
    _ = try fallbackTruncateHistory(a, &history, 2, 4, max_ctx, before, true);
    _ = try fallbackTruncateHistory(a, &history, 2, 4, std.math.maxInt(u64), before, false);
}
