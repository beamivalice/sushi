//! Unified, MLX-free host-tier reply state machine for streaming generation across Chat, Anthropic, and Responses.
//! Turns decoded token chunks, idle keepalives, and stream teardown into a deterministic sequence of surface-neutral
//! events (`Event`), while keeping raw buffer / tool-settlement semantics identical to `reply.settle`.
const std = @import("std");
const tokenizer_mod = @import("tokenizer.zig");
const Tokenizer = tokenizer_mod.Tokenizer;
const think_tags = @import("think_tags.zig");
const reply_mod = @import("reply.zig");
const tool_progress = @import("tool_progress.zig");
const tool_calls_mod = @import("tool_calls.zig");
const rp_mod = @import("reasoning_protocol.zig");
const log = @import("log.zig");

pub const ToolBeat = struct {
    beat: tool_progress.Beat,
    opened: tool_progress.Opened,
};

pub const Event = union(enum) {
    reasoning_delta: []const u8,
    reasoning_close,
    budget_exhausted,
    content_delta: []const u8,
    tool_beat: ToolBeat,
};

pub const Config = struct {
    reading: think_tags.Reading,
    prompt_opened_think: bool,
    surface_budget: i32 = -1,
    constrained_proto: ?*const rp_mod.Protocol = null,
    has_tools: bool = false,
    live_tool_gate: bool = true,
    tools_json: ?[]const u8 = null,
    allow_parallel_tools: bool = true,
    dialect: ?tool_calls_mod.Dialect = null,
    tool_progress_policy: tool_progress.Policy = .{},
    stop_sequences: []const []const u8 = &.{},
    capture_raw_text: bool = false,
    capture_delivered_reasoning: bool = false,
};

pub const GatedSettlement = struct {
    settled: ?reply_mod.Settled = null,
    finish_reason: []const u8,
    events: []const Event,

    pub fn deinit(self: *GatedSettlement, allocator: std.mem.Allocator) void {
        if (self.settled) |s| s.deinit(allocator);
    }
};

const Span = struct { off: usize, len: usize };

const PendingEvent = union(enum) {
    reasoning_delta: Span,
    reasoning_close,
    budget_exhausted,
    content_delta: Span,
    tool_beat: tool_progress.Beat,
};

pub const ReplyStream = struct {
    cfg: Config,
    gated_stream: bool,
    opens_think: bool,
    in_think_block: bool,
    think_closed: bool = false,
    skipped_think_open: bool = false,
    thought_shipped: bool = false,
    channel_armed: bool = false,

    delivery: ?rp_mod.Delivery = null,
    content: think_tags.ContentStream,
    thought_mark: think_tags.MarkupCut,
    join: think_tags.ThoughtJoin = .{},
    tool_stream: tool_progress.Progress = .{},

    think_buf: std.ArrayList(u8) = .empty,
    text_buf: std.ArrayList(u8) = .empty,
    token_lens: std.ArrayList(usize) = .empty,
    text_delivered: usize = 0,
    buf_preamble_emitted: usize = 0,
    tail_held_before_buf: bool = false,

    think_scan: think_tags.ThinkScan,
    tool_scan: think_tags.ToolHoldScan,
    thought_scan: think_tags.ThoughtScan,

    reasoning_streamed: usize = 0,
    closed_budget_tokens: usize = 0,
    reasoning_tokens_sent: usize = 0,
    live_hold_tokens: usize = 0,
    think_tokens: i32 = 0,
    budget_exhausted: bool = false,

    raw_text: std.ArrayList(u8) = .empty,
    delivered_reasoning: std.ArrayList(u8) = .empty,

    event_bytes: std.ArrayList(u8) = .empty,
    pending_events: std.ArrayList(PendingEvent) = .empty,
    events: std.ArrayList(Event) = .empty,

    pub fn init(cfg: Config) ReplyStream {
        const gated = cfg.has_tools;
        const constrained = cfg.constrained_proto != null;
        return .{
            .cfg = cfg,
            .gated_stream = gated,
            .opens_think = cfg.prompt_opened_think,
            .in_think_block = cfg.prompt_opened_think and !constrained,
            .delivery = if (cfg.constrained_proto) |p| rp_mod.Delivery.init(p) else null,
            .content = .{ .reading = cfg.reading, .mark = .{ .on = !gated }, .opens_thoughts = !gated },
            .thought_mark = .{ .on = !gated },
            .think_scan = .{ .reading = cfg.reading },
            .tool_scan = .{ .reading = cfg.reading },
            .thought_scan = .{ .think = .{ .reading = cfg.reading } },
        };
    }

    pub fn deinit(self: *ReplyStream, allocator: std.mem.Allocator) void {
        if (self.delivery) |*d| d.deinit(allocator);
        self.content.deinit(allocator);
        self.tool_stream.deinit(allocator);
        self.think_buf.deinit(allocator);
        self.text_buf.deinit(allocator);
        self.token_lens.deinit(allocator);
        self.raw_text.deinit(allocator);
        self.delivered_reasoning.deinit(allocator);
        self.event_bytes.deinit(allocator);
        self.pending_events.deinit(allocator);
        self.events.deinit(allocator);
    }

    pub fn armsWait(self: *const ReplyStream) bool {
        return !self.gated_stream and self.delivery == null and
            (self.content.waiting() or (self.in_think_block and self.think_buf.items.len > 0));
    }

    /// Record raw token payload byte offset before UTF-8 carry / stop-gate withholding.
    pub fn noteToken(self: *ReplyStream, raw_len: usize, span: ?rp_mod.ConstraintSpan) void {
        if (self.delivery) |*d| d.noteToken(raw_len, span);
    }

    /// Push one decoded stop-gate chunk (or empty chunk with `reply_over = true` to settle trailing state).
    pub fn pushChunk(
        self: *ReplyStream,
        allocator: std.mem.Allocator,
        tok: ?*const Tokenizer,
        token_text: []const u8,
        reply_over: bool,
    ) ![]const Event {
        self.beginEvents();
        if (token_text.len > 0 and (self.gated_stream or self.cfg.capture_raw_text)) {
            if (self.gated_stream) {
                try self.text_buf.appendSlice(allocator, token_text);
                if (self.cfg.live_tool_gate and self.tool_stream.opened == null) {
                    try self.token_lens.append(allocator, token_text.len);
                }
            }
            if (self.cfg.capture_raw_text) try self.raw_text.appendSlice(allocator, token_text);
        }

        if (self.delivery) |*d| {
            try d.feed(allocator, token_text);
            try self.emitConstrainedDelivery(allocator, d);
            return self.finishEvents(allocator);
        }

        if (self.gated_stream) {
            if (self.cfg.live_tool_gate and self.tool_stream.opened == null and token_text.len > 0) {
                self.live_hold_tokens += 1;
                try self.stepGatedLive(allocator, tok);
            }
            return self.finishEvents(allocator);
        }

        try self.stepUngated(allocator, token_text, reply_over);
        return self.finishEvents(allocator);
    }

    /// Handle a due keepalive during tool-buffering: opens or ticks a tool progress call, flushing any
    /// unstreamed preamble (and leading closed thought if policy requires) right before `.open`.
    pub fn onKeepalive(self: *ReplyStream, allocator: std.mem.Allocator, io: std.Io, tok: ?*const Tokenizer) ![]const Event {
        self.beginEvents();
        if (!self.gated_stream or self.delivery != null) return self.finishEvents(allocator);
        const origin = self.currentOrigin(false);
        const was_open = self.tool_stream.opened != null;
        if (was_open) {
            if (try self.tool_stream.beat(allocator, io, self.text_buf.items, origin, self.cfg.tools_json, self.cfg.tool_progress_policy)) |b| {
                try self.pending_events.append(allocator, .{ .tool_beat = b });
            }
            return self.finishEvents(allocator);
        }

        const pending = (try reply_mod.pendingCall(allocator, self.text_buf.items, origin, self.cfg.tools_json)) orelse {
            return self.finishEvents(allocator);
        };
        defer pending.deinit(allocator);
        if (pending.finished.len > 0) return self.finishEvents(allocator);

        const b = (try self.tool_stream.beat(allocator, io, self.text_buf.items, origin, self.cfg.tools_json, self.cfg.tool_progress_policy)) orelse {
            return self.finishEvents(allocator);
        };
        if (b == .open) {
            try self.flushPendingPrefix(allocator, tok, self.text_buf.items[0..pending.start]);
            self.text_delivered = @max(self.text_delivered, pending.start);
            self.token_lens.clearRetainingCapacity();
            self.think_scan.reset();
            self.tool_scan.reset();
            self.thought_scan.reset();
        }
        try self.pending_events.append(allocator, .{ .tool_beat = b });
        return self.finishEvents(allocator);
    }

    /// Pre-finalize tail flush: constrained delivery tail, ungated held content, and unclosed ungated think buffer.
    pub fn drainTail(self: *ReplyStream, allocator: std.mem.Allocator, tok: ?*const Tokenizer) ![]const Event {
        _ = tok;
        self.beginEvents();

        if (self.delivery) |*d| {
            d.clearOutput();
            try d.finish(allocator);
            try self.emitConstrainedDelivery(allocator, d);
            return self.finishEvents(allocator);
        }

        if (!self.gated_stream) {
            const held = try self.content.finish(allocator, self.join.closed);
            try self.emitContentRaw(allocator, held);

            if (self.think_buf.items.len > 0) {
                if (self.in_think_block) {
                    const rest = self.join.cutTail(think_tags.cutThoughtDelta(
                        self.cfg.reading,
                        self.think_buf.items,
                        self.skipped_think_open,
                        self.thought_shipped,
                    ));
                    const tail = rest[0..self.thought_mark.final(self.cfg.reading, rest)];
                    if (self.cfg.surface_budget == 0 and !self.budget_exhausted) {
                        self.budget_exhausted = true;
                        try self.pending_events.append(allocator, .budget_exhausted);
                    } else if (!self.budget_exhausted) {
                        try self.emitReasoning(allocator, tail);
                    }
                } else {
                    const lead = think_tags.streamContentLead(self.think_buf.items, self.content.started);
                    const vis_tail = lead[0..self.content.mark.final(self.cfg.reading, lead)];
                    if (vis_tail.len > 0) {
                        self.content.started = true;
                        try self.emitContentRaw(allocator, vis_tail);
                    }
                }
                self.think_buf.clearRetainingCapacity();
            }
        }

        return self.finishEvents(allocator);
    }

    /// Post-finalize gated settlement: runs `reply.settle` on the buffered text, harvests `SUSHI_RAW_DUMP_FILE` when
    /// debug logging is enabled, flushes unstreamed reasoning and Bug #1 preamble before tool calls, or runs the
    /// non-tool fallback split with Bug #3a single-budget accounting.
    pub fn settleGated(
        self: *ReplyStream,
        allocator: std.mem.Allocator,
        tok: ?*const Tokenizer,
        stop_matched: ?[]const u8,
        finish_reason: []const u8,
        finish_details: ?[]const u8,
    ) !GatedSettlement {
        self.beginEvents();
        if (!self.gated_stream) {
            return .{
                .settled = null,
                .finish_reason = finish_reason,
                .events = try self.finishEvents(allocator),
            };
        }

        log.debug("  checking {d} bytes of streamed text for tool calls\n", .{self.text_buf.items.len});
        if (log.isDebug() and self.text_buf.items.len > 0) {
            log.debug("  raw generated text before tool parse ({d}b): {s}\n", .{ self.text_buf.items.len, self.text_buf.items[0..@min(self.text_buf.items.len, 4000)] });
            if (std.c.getenv("SUSHI_RAW_DUMP_FILE")) |dump_path| {
                reply_mod.appendRawToolDump(std.mem.span(dump_path), self.cfg.tools_json, self.text_buf.items);
            }
        }

        const settled = try reply_mod.settle(allocator, .{
            .text = self.text_buf.items,
            .source = .{ .gated = stop_matched },
            .finish_reason = finish_reason,
            .finish_details = finish_details,
        }, .{
            .reading = self.cfg.reading,
            .stops = self.cfg.stop_sequences,
            .normalize = self.cfg.constrained_proto == null,
            .has_tools = self.cfg.has_tools,
            .tools_json = self.cfg.tools_json,
            .allow_parallel = self.cfg.allow_parallel_tools,
            .dialect = self.cfg.dialect,
            .opens_think = self.opens_think and !self.think_closed,
        });
        errdefer settled.deinit(allocator);

        if (settled.reply) |tool_reply| {
            const opened = self.opens_think and !self.think_closed;
            const think_split = think_tags.splitThinkBlock(self.cfg.reading, settled.text, true, opened);
            const has_r = think_split.reasoning_content != null and think_split.reasoning_content.?.len > 0;
            if (has_r) {
                try self.emitCappedReasoningTail(allocator, tok, think_split.reasoning_content.?);
                try self.closeReasoning(allocator);
                self.reasoning_streamed = 0;
                self.content.endPart();
            } else if (think_split.closed) {
                try self.closeReasoning(allocator);
                self.reasoning_streamed = 0;
                self.content.endPart();
            }
            try self.flushUnstreamedToolPreamble(allocator, tool_reply.preamble, settled.text);
            self.tool_stream.settle(if (tool_reply.calls.len > 0) tool_reply.calls[0] else null);
            return .{
                .settled = settled,
                .finish_reason = reply_mod.toolCallFinishReason(finish_reason),
                .events = try self.finishEvents(allocator),
            };
        }

        self.tool_stream.settle(null);
        const ctx = try think_tags.spanContextSlice(self.cfg.reading, allocator, self.text_buf.items, self.text_delivered);
        defer ctx.deinit(allocator);
        const stripped = if (self.think_closed) try think_tags.stripLeadingOrphanClosers(self.cfg.reading, allocator, ctx.text) else null;
        defer if (stripped) |s| allocator.free(s);
        const flush_src = stripped orelse ctx.text;
        const flush_norm = try think_tags.normalizeEmbeddedThinkBlocks(self.cfg.reading, allocator, flush_src, self.opens_think and !self.think_closed);
        defer if (flush_norm) |n| allocator.free(n);
        const flush_text: []const u8 = flush_norm orelse flush_src;
        const opened = self.opens_think and !self.think_closed;
        const think_split = think_tags.splitThinkBlock(self.cfg.reading, flush_text, true, opened);

        if (think_split.closed) {
            const prefix_len = think_tags.firstThoughtPrefixLen(self.cfg.reading, flush_src, opened);
            const pre_raw = if (prefix_len > ctx.pad_len) flush_src[ctx.pad_len..prefix_len] else "";
            const pre_body = think_tags.trimLeakedToolMarkup(self.cfg.reading, std.mem.trimEnd(u8, pre_raw, "\n "));
            try self.emitContentDeliver(allocator, pre_body);
            try self.emitContentRaw(allocator, try self.content.finish(allocator, true));

            const post = flush_src[prefix_len..];
            const post_norm = try think_tags.normalizeEmbeddedThinkBlocks(self.cfg.reading, allocator, post, opened);
            defer if (post_norm) |n| allocator.free(n);
            const post_split = think_tags.splitThinkBlock(self.cfg.reading, post_norm orelse post, true, opened);
            if (post_split.reasoning_content) |reasoning| {
                try self.emitCappedReasoningTail(allocator, tok, reasoning);
            }
            try self.closeReasoning(allocator);
            self.content.endPart();
            try self.emitContentDeliver(allocator, post_split.content);
            try self.emitContentRaw(allocator, try self.content.finish(allocator, self.join.closed));
        } else if (think_split.reasoning_content != null or think_tags.nextThinkOpen(self.cfg.reading, flush_src, 0) != null or opened) {
            if (think_split.content.len > ctx.pad_len) {
                const pre_content = if (!self.content.lead and flush_norm == null)
                    flush_src[ctx.pad_len .. (@intFromPtr(think_split.content.ptr) - @intFromPtr(flush_src.ptr)) + think_split.content.len]
                else
                    think_split.content[ctx.pad_len..];
                try self.emitContentDeliver(allocator, pre_content);
            }
            try self.emitContentRaw(allocator, try self.content.finish(allocator, true));
            const flush_r = self.join.cutTail(think_split.reasoning_content orelse "");
            try self.emitCappedReasoningTail(allocator, tok, flush_r);
            if (flush_r.len > 0) try self.closeReasoning(allocator);
            self.content.endPart();
        } else {
            const tail_content = if (!self.content.lead)
                think_tags.trimLeakedToolMarkup(self.cfg.reading, flush_src[ctx.pad_len..])
            else
                think_split.content[ctx.pad_len..];
            try self.emitContentDeliver(allocator, tail_content);
            try self.emitContentRaw(allocator, try self.content.finish(allocator, self.join.closed));
        }

        return .{
            .settled = settled,
            .finish_reason = finish_reason,
            .events = try self.finishEvents(allocator),
        };
    }

    fn currentOrigin(self: *const ReplyStream, model_ended: bool) reply_mod.Origin {
        return .{
            .reading = self.cfg.reading,
            .dialect = self.cfg.dialect,
            .opens_think = self.opens_think and !self.think_closed,
            .model_ended = model_ended,
        };
    }

    fn stepGatedLive(self: *ReplyStream, allocator: std.mem.Allocator, tok: ?*const Tokenizer) !void {
        const buf = self.text_buf.items;
        const undelivered = buf[self.text_delivered..];
        if (think_tags.streamShouldBufferForToolsScan(buf, &self.tool_scan)) return;

        switch (think_tags.streamThinkGateScan(buf, true, self.think_closed, self.cfg.prompt_opened_think, &self.think_scan)) {
            .hold_thinking => {
                if (self.budget_exhausted or self.think_scan.unresolved) return;
                if (self.cfg.surface_budget == 0) {
                    self.budget_exhausted = true;
                    try self.pending_events.append(allocator, .budget_exhausted);
                    return;
                }
                if (think_tags.heldThoughtSoFarScan(undelivered, self.opens_think, self.think_closed, &self.tool_scan, &self.thought_scan)) |settled| {
                    if (self.cfg.surface_budget < 0) {
                        if (think_tags.unstreamedReasoning(settled, self.reasoning_streamed)) |fresh| {
                            try self.emitReasoning(allocator, fresh);
                            self.reasoning_streamed = settled.len;
                        }
                        self.live_hold_tokens = 0;
                        return;
                    }
                    const cap: usize = @intCast(self.cfg.surface_budget);
                    const held = self.live_hold_tokens;
                    self.live_hold_tokens = 0;
                    if (self.closed_budget_tokens + self.reasoning_tokens_sent >= cap) {
                        self.budget_exhausted = true;
                        try self.pending_events.append(allocator, .budget_exhausted);
                        return;
                    }
                    const rem: i32 = @intCast(cap - self.closed_budget_tokens);
                    if (tok != null and (held > 1 or self.closed_budget_tokens + self.reasoning_tokens_sent + held >= cap)) {
                        const tail = try think_tags.unstreamedBudgetedReasoning(allocator, tok, settled, self.reasoning_streamed, rem);
                        defer if (tail.capped.owned) allocator.free(tail.capped.text);
                        if (tail.rest) |fresh| try self.emitReasoning(allocator, fresh);
                        self.reasoning_streamed = settled.len;
                        self.reasoning_tokens_sent = tail.capped.total_tokens;
                        if (tail.capped.truncated or self.closed_budget_tokens + self.reasoning_tokens_sent >= cap) {
                            self.budget_exhausted = true;
                            try self.pending_events.append(allocator, .budget_exhausted);
                        }
                    } else if (think_tags.unstreamedReasoning(settled, self.reasoning_streamed)) |fresh| {
                        try self.emitReasoning(allocator, fresh);
                        self.reasoning_streamed = settled.len;
                        self.reasoning_tokens_sent += 1;
                        if (self.closed_budget_tokens + self.reasoning_tokens_sent >= cap) {
                            self.budget_exhausted = true;
                            try self.pending_events.append(allocator, .budget_exhausted);
                        }
                    }
                }
            },
            .split_think => {
                const ctx = try think_tags.spanContextSlice(self.cfg.reading, allocator, buf, self.text_delivered);
                defer ctx.deinit(allocator);
                const stripped = if (self.think_closed) try think_tags.stripLeadingOrphanClosers(self.cfg.reading, allocator, ctx.text) else null;
                defer if (stripped) |s| allocator.free(s);
                const split_src = stripped orelse ctx.text;
                const opened = self.opens_think and !self.think_closed;
                const cut_at = think_tags.lastClosedThoughtEnd(self.cfg.reading, split_src, opened) orelse split_src.len;
                const head = split_src[0..cut_at];
                const tail = split_src[cut_at..];

                const prefix_len = think_tags.firstThoughtPrefixLen(self.cfg.reading, head, opened);
                const pre_raw = if (prefix_len > ctx.pad_len) head[ctx.pad_len..prefix_len] else "";
                const pre_body = think_tags.trimLeakedToolMarkup(self.cfg.reading, std.mem.trimEnd(u8, pre_raw, "\n "));
                try self.emitContentDeliver(allocator, pre_body);
                try self.emitContentRaw(allocator, try self.content.finish(allocator, true));

                const post = head[prefix_len..];
                const split_norm = try think_tags.normalizeEmbeddedThinkBlocks(self.cfg.reading, allocator, post, opened);
                defer if (split_norm) |n| allocator.free(n);
                const split = think_tags.splitThinkBlock(self.cfg.reading, split_norm orelse post, true, opened);
                if (split.reasoning_content) |rc| {
                    try self.emitCappedReasoningTail(allocator, tok, rc);
                }
                try self.closeReasoning(allocator);
                self.reasoning_streamed = 0;
                self.reasoning_tokens_sent = 0;
                self.live_hold_tokens = 0;
                self.content.endPart();
                if (split.content.len > 0) {
                    try self.emitContentDeliver(allocator, split.content);
                    self.content.endPart();
                }
                if (tail.len > 0) {
                    const tail_stripped = try think_tags.stripLeadingOrphanClosers(self.cfg.reading, allocator, tail);
                    defer if (tail_stripped) |ts_buf| allocator.free(ts_buf);
                    const tail_clean = think_tags.trimLeakedToolMarkup(self.cfg.reading, tail_stripped orelse tail);
                    try self.emitContentDeliver(allocator, tail_clean);
                }

                self.token_lens.clearRetainingCapacity();
                self.text_buf.clearRetainingCapacity();
                self.text_delivered = 0;
                self.buf_preamble_emitted = 0;
                self.tail_held_before_buf = self.content.held.items.len > 0;
                self.think_scan.reset();
                self.tool_scan.reset();
                self.thought_scan.reset();
                self.think_closed = true;
            },
            .flush_text => {
                var pos = self.text_delivered;
                for (self.token_lens.items) |len| {
                    const tt = self.text_buf.items[pos .. pos + len];
                    pos += len;
                    try self.content.arrive(allocator, tt);
                }
                self.token_lens.clearRetainingCapacity();
                while (true) {
                    const was_lead = self.content.lead;
                    const had_started = self.content.started;
                    const prev_held = self.content.held.items.len;
                    const r = (try self.content.ready(allocator, false, true)) orelse break;
                    switch (r) {
                        .opens => unreachable,
                        .step => |st| switch (st.step) {
                            .marker, .hold, .drop => {},
                            .send => |bytes| {
                                const join_len: usize = if (was_lead and had_started) think_tags.content_join.len else 0;
                                const prior_held: usize = if (self.tail_held_before_buf) blk: {
                                    self.tail_held_before_buf = false;
                                    break :blk prev_held;
                                } else 0;
                                if (bytes.len >= join_len + prior_held) {
                                    self.buf_preamble_emitted += bytes.len - join_len - prior_held;
                                }
                                try self.emitContentRaw(allocator, bytes);
                            },
                        },
                    }
                }
                self.text_delivered = self.text_buf.items.len;
                self.live_hold_tokens = 0;
                self.thought_scan.reset();
            },
        }
    }

    fn stepUngated(self: *ReplyStream, allocator: std.mem.Allocator, token_text: []const u8, reply_over: bool) !void {
        var think_has_token = false;
        var opener_only_token = false;

        if (!self.in_think_block) {
            if (token_text.len > 0) try self.content.arrive(allocator, token_text);
            while (try self.content.ready(allocator, self.channel_armed, reply_over)) |r| switch (r) {
                .opens => |opener| {
                    const part_tail = try self.content.finish(allocator, true);
                    try self.emitContentRaw(allocator, part_tail);
                    self.content.endPart();
                    self.channel_armed = false;
                    self.in_think_block = true;
                    self.skipped_think_open = false;
                    try self.think_buf.appendSlice(allocator, opener);
                    const rest = self.content.takeWaiting();
                    try self.think_buf.appendSlice(allocator, rest.bytes);
                    self.think_tokens += @intCast(rest.tokens);
                    think_has_token = true;
                    break;
                },
                .step => |st| {
                    self.channel_armed = st.step == .marker and std.mem.eql(u8, st.text, "<|channel>");
                    switch (st.step) {
                        .marker, .hold, .drop => {},
                        .send => |bytes| try self.emitContentRaw(allocator, bytes),
                    }
                },
            };
        }

        if (!self.in_think_block) return;

        if (!think_has_token) {
            try self.think_buf.appendSlice(allocator, token_text);
        }

        if (!self.skipped_think_open and (self.think_buf.items.len >= self.cfg.reading.open().len or !think_tags.thinkOpenerPossible(self.cfg.reading, self.think_buf.items))) {
            if (think_tags.thinkOpenLenAt(self.cfg.reading, self.think_buf.items)) |olen| {
                var skip: usize = olen;
                while (skip < self.think_buf.items.len and self.think_buf.items[skip] == '\n') skip += 1;
                self.consumeThinkPrefix(skip);
                self.skipped_think_open = true;
                opener_only_token = self.think_buf.items.len == 0;
            } else if (self.cfg.reading.readsChannel() and self.think_buf.items.len >= 17 and std.mem.startsWith(u8, self.think_buf.items, "<|channel>thought")) {
                var skip: usize = 17;
                while (skip < self.think_buf.items.len and self.think_buf.items[skip] == '\n') skip += 1;
                self.consumeThinkPrefix(skip);
                self.skipped_think_open = true;
                opener_only_token = self.think_buf.items.len == 0;
            } else if (self.cfg.reading.readsChannel() and self.think_buf.items.len < 17 and std.mem.startsWith(u8, "<|channel>thought", self.think_buf.items)) {
                // partial prefix of <|channel>thought — wait
            } else if (self.think_buf.items.len < 32 and think_tags.endsWithPartialThinkOpen(self.cfg.reading, self.think_buf.items)) {
                // partial opener — wait
            } else {
                self.skipped_think_open = true;
            }
        }

        if (!think_has_token and token_text.len > 0 and !opener_only_token and self.skipped_think_open) {
            self.think_tokens += 1;
        }

        if (!self.budget_exhausted and self.cfg.surface_budget >= 0 and self.skipped_think_open) {
            if (self.cfg.surface_budget == 0 or self.think_tokens > self.cfg.surface_budget) {
                self.budget_exhausted = true;
                try self.pending_events.append(allocator, .budget_exhausted);
            }
        }

        if (self.thought_mark.thoughtClose(self.cfg.reading, self.think_buf.items, reply_over)) |m| {
            const closed = think_tags.closedThoughtDelta(self.think_buf.items[0..m.pos], self.thought_shipped);
            const last = closed[0..self.thought_mark.closedThought(self.cfg.reading, closed)];
            self.thought_shipped = false;
            if (!self.budget_exhausted) try self.emitReasoning(allocator, last);
            try self.closeReasoning(allocator);

            const after = m.pos + m.len;
            var close_tail = try think_tags.parseCloseTail(self.cfg.reading, allocator, self.think_buf.items[after..]);
            defer close_tail.deinit(allocator);
            try self.emitContentDeliver(allocator, close_tail.pre_content);
            if (close_tail.had_closed_thought) {
                try self.emitContentRaw(allocator, try self.content.finish(allocator, true));
                if (!self.budget_exhausted and close_tail.closed_reasoning.len > 0) {
                    try self.emitReasoning(allocator, close_tail.closed_reasoning);
                }
                try self.closeReasoning(allocator);
                self.content.endPart();
                if (close_tail.post_content.len > 0) {
                    try self.emitContentDeliver(allocator, close_tail.post_content);
                    self.content.endPart();
                }
            }
            try self.emitContentDeliver(allocator, close_tail.content);
            if (close_tail.open_thought.len > 0) {
                try self.emitContentRaw(allocator, try self.content.finish(allocator, true));
                self.content.endPart();
                const nt = try allocator.dupe(u8, close_tail.open_thought);
                defer allocator.free(nt);
                self.think_buf.clearRetainingCapacity();
                try self.think_buf.appendSlice(allocator, nt);
                self.in_think_block = true;
                self.skipped_think_open = false;
            } else {
                self.think_buf.clearRetainingCapacity();
                self.in_think_block = false;
            }
        } else if (self.skipped_think_open) {
            const flush = think_tags.openThoughtFlush(self.cfg.reading, self.think_buf.items, self.thought_shipped);
            const ship = self.thought_mark.thoughtSendable(self.cfg.reading, self.think_buf.items[flush.skip..][0..flush.ship]);
            const safe_len = flush.skip + ship;
            if (safe_len > 0) {
                if (!self.budget_exhausted) try self.emitReasoning(allocator, self.think_buf.items[flush.skip..safe_len]);
                if (ship > 0) self.thought_shipped = true;
                self.consumeThinkPrefix(safe_len);
            }
        }

        if (!self.budget_exhausted and self.cfg.surface_budget >= 0 and self.skipped_think_open and self.think_tokens >= self.cfg.surface_budget) {
            self.budget_exhausted = true;
            try self.pending_events.append(allocator, .budget_exhausted);
        }
    }

    fn flushPendingPrefix(self: *ReplyStream, allocator: std.mem.Allocator, tok: ?*const Tokenizer, prefix: []const u8) !void {
        const opened = self.opens_think and !self.think_closed;
        const norm = try think_tags.normalizeEmbeddedThinkBlocks(self.cfg.reading, allocator, prefix, opened);
        defer if (norm) |n| allocator.free(n);
        const src = norm orelse prefix;
        const split = think_tags.splitThinkBlock(self.cfg.reading, src, true, opened);
        if (split.reasoning_content) |rc| if (rc.len > 0) {
            try self.emitCappedReasoningTail(allocator, tok, rc);
            if (split.closed) {
                try self.closeReasoning(allocator);
                self.reasoning_streamed = 0;
                self.think_closed = true;
            }
            self.content.endPart();
        };
        const preamble = think_tags.visibleToolPreamble(split.content);
        try self.flushUnstreamedToolPreamble(allocator, preamble, src);
    }

    fn flushUnstreamedToolPreamble(self: *ReplyStream, allocator: std.mem.Allocator, preamble: []const u8, full_src: []const u8) !void {
        if (preamble.len == 0 or self.buf_preamble_emitted >= preamble.len) {
            _ = try self.content.finish(allocator, true);
            self.tail_held_before_buf = false;
            return;
        }
        const rem = preamble[self.buf_preamble_emitted..];
        if (self.buf_preamble_emitted > 0) {
            _ = try self.content.finish(allocator, true);
            self.tail_held_before_buf = false;
            try self.emitContentDeliver(allocator, rem);
        } else if (self.tail_held_before_buf) {
            self.tail_held_before_buf = false;
            try self.emitContentDeliver(allocator, rem);
        } else if (!self.content.lead and hasLeadingWhitespaceGap(full_src, rem)) {
            try self.emitContentRaw(allocator, " ");
            try self.emitContentDeliver(allocator, rem);
        } else {
            try self.emitContentDeliver(allocator, rem);
        }
        self.buf_preamble_emitted = preamble.len;
        _ = try self.content.finish(allocator, true);
    }

    fn hasLeadingWhitespaceGap(full_src: []const u8, sub: []const u8) bool {
        const base = @intFromPtr(full_src.ptr);
        const ptr = @intFromPtr(sub.ptr);
        if (ptr <= base or ptr >= base + full_src.len) return false;
        const off = ptr - base;
        var i = off;
        while (i > 0) {
            i -= 1;
            const c = full_src[i];
            if (c == ' ' or c == '\n' or c == '\r' or c == '\t') continue;
            return false;
        }
        return true;
    }

    fn emitCappedReasoningTail(self: *ReplyStream, allocator: std.mem.Allocator, tok: ?*const Tokenizer, full_reasoning: []const u8) !void {
        if (self.budget_exhausted) return;
        if (self.cfg.surface_budget == 0) {
            self.budget_exhausted = true;
            try self.pending_events.append(allocator, .budget_exhausted);
            return;
        }
        if (full_reasoning.len == 0) return;

        const rem_budget: i32 = if (self.cfg.surface_budget >= 0) blk: {
            const cap: usize = @intCast(self.cfg.surface_budget);
            break :blk if (self.closed_budget_tokens >= cap) 0 else @intCast(cap - self.closed_budget_tokens);
        } else -1;
        const tail = try think_tags.unstreamedBudgetedReasoning(allocator, tok, full_reasoning, self.reasoning_streamed, rem_budget);
        defer if (tail.capped.owned) allocator.free(tail.capped.text);
        if (tail.rest) |fresh| try self.emitReasoning(allocator, fresh);
        if (tail.capped.truncated) {
            self.budget_exhausted = true;
            try self.pending_events.append(allocator, .budget_exhausted);
        } else if (self.cfg.surface_budget >= 0) {
            self.closed_budget_tokens += tail.capped.total_tokens;
        }
    }

    fn consumeThinkPrefix(self: *ReplyStream, n: usize) void {
        const rest = self.think_buf.items.len - n;
        if (rest > 0) std.mem.copyForwards(u8, self.think_buf.items[0..rest], self.think_buf.items[n..]);
        self.think_buf.shrinkRetainingCapacity(rest);
    }

    fn emitConstrainedDelivery(self: *ReplyStream, allocator: std.mem.Allocator, d: *const rp_mod.Delivery) !void {
        if (d.reasoning.items.len > 0) {
            if (self.cfg.capture_delivered_reasoning) {
                try self.delivered_reasoning.appendSlice(allocator, d.reasoning.items);
            }
            try self.appendSpanEvent(allocator, .reasoning_delta, d.reasoning.items);
        }
        if (d.content.items.len > 0) {
            try self.appendSpanEvent(allocator, .content_delta, d.content.items);
        }
    }

    fn emitReasoning(self: *ReplyStream, allocator: std.mem.Allocator, delta: []const u8) !void {
        if (delta.len == 0) return;
        const sep = self.join.lead(delta);
        if (sep.len > 0) {
            if (self.cfg.capture_delivered_reasoning) try self.delivered_reasoning.appendSlice(allocator, sep);
            try self.appendSpanEvent(allocator, .reasoning_delta, sep);
        }
        if (self.cfg.capture_delivered_reasoning) try self.delivered_reasoning.appendSlice(allocator, delta);
        try self.appendSpanEvent(allocator, .reasoning_delta, delta);
    }

    fn closeReasoning(self: *ReplyStream, allocator: std.mem.Allocator) !void {
        self.join.close();
        try self.pending_events.append(allocator, .reasoning_close);
    }

    fn emitContentDeliver(self: *ReplyStream, allocator: std.mem.Allocator, raw: []const u8) !void {
        if (raw.len == 0) return;
        switch (try self.content.deliver(allocator, raw)) {
            .send => |bytes| try self.emitContentRaw(allocator, bytes),
            else => {},
        }
    }

    fn emitContentRaw(self: *ReplyStream, allocator: std.mem.Allocator, bytes: []const u8) !void {
        if (bytes.len == 0) return;
        try self.appendSpanEvent(allocator, .content_delta, bytes);
    }

    fn appendSpanEvent(self: *ReplyStream, allocator: std.mem.Allocator, comptime kind: enum { reasoning_delta, content_delta }, bytes: []const u8) !void {
        const off = self.event_bytes.items.len;
        try self.event_bytes.appendSlice(allocator, bytes);
        const span: Span = .{ .off = off, .len = bytes.len };
        try self.pending_events.append(allocator, switch (kind) {
            .reasoning_delta => .{ .reasoning_delta = span },
            .content_delta => .{ .content_delta = span },
        });
    }

    fn beginEvents(self: *ReplyStream) void {
        self.event_bytes.clearRetainingCapacity();
        self.pending_events.clearRetainingCapacity();
        self.events.clearRetainingCapacity();
    }

    fn finishEvents(self: *ReplyStream, allocator: std.mem.Allocator) ![]const Event {
        for (self.pending_events.items) |pe| {
            const ev: Event = switch (pe) {
                .reasoning_delta => |sp| .{ .reasoning_delta = self.event_bytes.items[sp.off .. sp.off + sp.len] },
                .reasoning_close => .reasoning_close,
                .budget_exhausted => .budget_exhausted,
                .content_delta => |sp| .{ .content_delta = self.event_bytes.items[sp.off .. sp.off + sp.len] },
                .tool_beat => |b| .{ .tool_beat = .{ .beat = b, .opened = self.tool_stream.opened.? } },
            };
            try self.events.append(allocator, ev);
        }
        return self.events.items;
    }
};

const testing = std.testing;

fn collectStream(
    rs: *ReplyStream,
    allocator: std.mem.Allocator,
    tok: ?*const Tokenizer,
    chunks: []const []const u8,
) !struct { reasoning: []u8, content: []u8, closes: usize, exhausts: usize } {
    var reasoning = std.ArrayList(u8).empty;
    errdefer reasoning.deinit(allocator);
    var content = std.ArrayList(u8).empty;
    errdefer content.deinit(allocator);
    var closes: usize = 0;
    var exhausts: usize = 0;

    const record = struct {
        fn add(a: std.mem.Allocator, r: *std.ArrayList(u8), c: *std.ArrayList(u8), cls: *usize, exh: *usize, evs: []const Event) !void {
            for (evs) |ev| switch (ev) {
                .reasoning_delta => |d| try r.appendSlice(a, d),
                .content_delta => |d| try c.appendSlice(a, d),
                .reasoning_close => cls.* += 1,
                .budget_exhausted => exh.* += 1,
                .tool_beat => {},
            };
        }
    }.add;

    for (chunks) |ch| {
        try record(allocator, &reasoning, &content, &closes, &exhausts, try rs.pushChunk(allocator, tok, ch, false));
    }
    if (rs.armsWait()) {
        try record(allocator, &reasoning, &content, &closes, &exhausts, try rs.pushChunk(allocator, tok, "", true));
    }
    try record(allocator, &reasoning, &content, &closes, &exhausts, try rs.drainTail(allocator, tok));
    if (rs.gated_stream) {
        var gs = try rs.settleGated(allocator, tok, null, "stop", null);
        defer gs.deinit(allocator);
        try record(allocator, &reasoning, &content, &closes, &exhausts, gs.events);
    }
    return .{
        .reasoning = try reasoning.toOwnedSlice(allocator),
        .content = try content.toOwnedSlice(allocator),
        .closes = closes,
        .exhausts = exhausts,
    };
}

test "reply_stream: ungated thought and content matches splitThinkBlock" {
    const a = testing.allocator;
    var rs = ReplyStream.init(.{
        .reading = .text,
        .prompt_opened_think = false,
    });
    defer rs.deinit(a);
    const out = try collectStream(&rs, a, null, &.{ "<think>", "p", "lan</th", "ink>\n\nhi", "!" });
    defer a.free(out.reasoning);
    defer a.free(out.content);
    try testing.expectEqualStrings("plan", out.reasoning);
    try testing.expectEqualStrings("hi!", out.content);
    try testing.expectEqual(@as(usize, 1), out.closes);
}

test "reply_stream: Bug #1 flushes unstreamed preamble before tool call and before tool_beat(.open)" {
    const a = testing.allocator;
    const tools = "[{\"type\":\"function\",\"function\":{\"name\":\"get_time\",\"parameters\":{\"type\":\"object\"}}}]";

    // Case A: settlement flushes partial held space + buffered "sure" before tool_calls.
    {
        var rs = ReplyStream.init(.{
            .reading = .text,
            .prompt_opened_think = false,
            .has_tools = true,
            .tools_json = tools,
        });
        defer rs.deinit(a);
        const chunks = [_][]const u8{ "Ok ", "sure<tool_call>{\"name\":\"get_time\",\"arguments\":{}}</tool_call>" };
        const out = try collectStream(&rs, a, null, &chunks);
        defer a.free(out.reasoning);
        defer a.free(out.content);
        try testing.expectEqualStrings("Ok sure", out.content);
    }

    // Case B: keepalive .open beat flushes partial preamble right before .tool_beat, without duplicating at end.
    {
        var rs = ReplyStream.init(.{
            .reading = .text,
            .prompt_opened_think = false,
            .has_tools = true,
            .tools_json = tools,
        });
        defer rs.deinit(a);
        var content = std.ArrayList(u8).empty;
        defer content.deinit(a);
        for (try rs.pushChunk(a, null, "Wait ", false)) |ev| switch (ev) {
            .content_delta => |d| try content.appendSlice(a, d),
            else => {},
        };
        for (try rs.pushChunk(a, null, "ing<tool_call>\n<function=get_time>\n<parameter=x>", false)) |ev| switch (ev) {
            .content_delta => |d| try content.appendSlice(a, d),
            else => {},
        };
        var saw_open = false;
        for (try rs.onKeepalive(a, testing.io, null)) |ev| switch (ev) {
            .content_delta => |d| {
                try testing.expect(!saw_open);
                try content.appendSlice(a, d);
            },
            .tool_beat => |tb| {
                try testing.expectEqual(tool_progress.Beat.open, tb.beat);
                saw_open = true;
            },
            else => {},
        };
        try testing.expect(saw_open);
        for (try rs.pushChunk(a, null, "\n</parameter>\n</function>\n</tool_call>", false)) |ev| switch (ev) {
            .content_delta => |d| try content.appendSlice(a, d),
            else => {},
        };
        var gs = try rs.settleGated(a, null, null, "stop", null);
        defer gs.deinit(a);
        for (gs.events) |ev| switch (ev) {
            .content_delta => |d| try content.appendSlice(a, d),
            else => {},
        };
        try testing.expectEqualStrings("Wait ing", content.items);
        try testing.expectEqualStrings("tool_calls", gs.finish_reason);
    }
}

test "reply_stream: Bug #3a surface_budget never overshoots in split_think, post-loop, zero budget, or multi-thought" {
    const a = testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    var tok = try tokenizer_mod.byteTokenizerForTests(a, arena_state.allocator(), &.{"<|im_end|>"});
    defer tokenizer_mod.deinitTestTokenizer(&tok);

    // Budget = 0 emits zero reasoning and fires budget_exhausted.
    {
        var rs = ReplyStream.init(.{
            .reading = .text,
            .prompt_opened_think = true,
            .surface_budget = 0,
            .has_tools = true,
        });
        defer rs.deinit(a);
        const out = try collectStream(&rs, a, &tok, &.{ "a", "b", "</think>hi" });
        defer a.free(out.reasoning);
        defer a.free(out.content);
        try testing.expectEqualStrings("", out.reasoning);
        try testing.expectEqualStrings("hi", out.content);
        try testing.expect(out.exhausts >= 1);
    }

    // Multi-thought: block 1 consumes 2 of 3 tokens; block 2 receives at most 1 remaining token.
    {
        var rs = ReplyStream.init(.{
            .reading = .text,
            .prompt_opened_think = false,
            .surface_budget = 3,
            .has_tools = true,
        });
        defer rs.deinit(a);
        const out = try collectStream(&rs, a, &tok, &.{ "<think>ab</think>mid", "<think>cdef</think>end" });
        defer a.free(out.reasoning);
        defer a.free(out.content);
        try testing.expectEqualStrings("ab\n\nc", out.reasoning);
        try testing.expectEqualStrings("mid\nend", out.content);
        try testing.expectEqual(@as(usize, 1), out.exhausts);
    }

    // Released hold after `<` clears maybe_tool: caps combined buffered tokens to exact budget.
    {
        var rs = ReplyStream.init(.{
            .reading = .text,
            .prompt_opened_think = false,
            .surface_budget = 3,
            .has_tools = true,
        });
        defer rs.deinit(a);
        const out = try collectStream(&rs, a, &tok, &.{ "<think>", "a", "b", "<", "cdefg" });
        defer a.free(out.reasoning);
        defer a.free(out.content);
        try testing.expectEqualStrings("ab<", out.reasoning);
        try testing.expectEqual(@as(usize, 1), out.exhausts);
    }
}

test "reply_stream: constrained Delivery routes payload and captures delivered reasoning" {
    const a = testing.allocator;
    var proto = rp_mod.Protocol{ .kind = .bare_think, .closer_atomic = 3 };
    try testing.expect(proto.setCloser("</think>"));
    var rs = ReplyStream.init(.{
        .reading = .text,
        .prompt_opened_think = true,
        .constrained_proto = &proto,
        .capture_delivered_reasoning = true,
    });
    defer rs.deinit(a);
    rs.noteToken(3, null);
    _ = try rs.pushChunk(a, null, "why", false);
    rs.noteToken(15, .{ .token_index = 1, .byte_offset = 8 });
    var content = std.ArrayList(u8).empty;
    defer content.deinit(a);
    for (try rs.pushChunk(a, null, "</think>{\"x\":1}", false)) |ev| switch (ev) {
        .content_delta => |d| try content.appendSlice(a, d),
        else => {},
    };
    for (try rs.drainTail(a, null)) |ev| switch (ev) {
        .content_delta => |d| try content.appendSlice(a, d),
        else => {},
    };
    try testing.expectEqualStrings("why", rs.delivered_reasoning.items);
    try testing.expectEqualStrings("{\"x\":1}", content.items);
}
