//! Unified, MLX-free host-tier reply state machine for streaming generation across Chat, Anthropic, and Responses.
//! Turns decoded token chunks, idle keepalives, and stream teardown into a deterministic sequence of surface-neutral
//! events (`Event`), while keeping raw buffer / tool-settlement semantics identical to `reply.settle`.
const std = @import("std");
const tokenizer_mod = @import("text/tokenizer.zig");
const Tokenizer = tokenizer_mod.Tokenizer;
const reply_tags = @import("reply_tags.zig");
const tool_syntax = @import("tool_syntax.zig");
const tool_reading = @import("tool_reading.zig");
const think_tags = @import("think_tags.zig");
const reply_mod = @import("reply.zig");
const tool_progress = @import("tool_progress.zig");
const rp_mod = @import("reasoning_protocol.zig");
const log = @import("log.zig");
const abi = @import("text_chat_abi.zig");

pub const ToolBeat = abi.StreamToolBeat;

pub const Event = abi.StreamEvent;

pub const Config = abi.StreamConfig;

pub const GatedSettlement = abi.GatedSettlement;

const Span = struct { off: usize, len: usize };

const PendingEvent = union(enum) {
    reasoning_delta: Span,
    reasoning_close,
    budget_exhausted,
    content_delta: Span,
    tool_beat: tool_progress.Beat,
};

const RecipientPhase = enum { header, body_self, body_visible, body_tool, between, halted };

const RecipientState = struct {
    phase: RecipientPhase = .header,
    after_start: bool = false,
    ever_saw_marker: bool = false,
    block_started: bool = false,
    any_visible_emitted: bool = false,
    buf: std.ArrayList(u8) = .empty,
    ws_hold: std.ArrayList(u8) = .empty,

    fn deinit(self: *RecipientState, allocator: std.mem.Allocator) void {
        self.buf.deinit(allocator);
        self.ws_hold.deinit(allocator);
    }

    fn consume(self: *RecipientState, n: usize) void {
        const rest = self.buf.items.len - n;
        if (rest > 0) std.mem.copyForwards(u8, self.buf.items[0..rest], self.buf.items[n..]);
        self.buf.shrinkRetainingCapacity(rest);
    }
};

pub const ReplyStream = struct {
    cfg: Config,
    gated_stream: bool,
    opens_think: bool,
    in_think_block: bool,
    think_closed: bool = false,
    buf_think_closed: bool = false,
    skipped_think_open: bool = false,
    thought_shipped: bool = false,
    channel_armed: bool = false,
    thought_style: think_tags.ThoughtStyle = .any,

    delivery: ?rp_mod.Delivery = null,
    content: think_tags.ContentStream,
    thought_mark: think_tags.MarkupCut,
    join: think_tags.ThoughtJoin = .{},
    tool_stream: tool_progress.Progress = .{},
    recip: RecipientState = .{},

    think_buf: std.ArrayList(u8) = .empty,
    text_buf: std.ArrayList(u8) = .empty,
    token_lens: std.ArrayList(usize) = .empty,
    text_delivered: usize = 0,
    buf_preamble_emitted: usize = 0,
    tail_held_len: usize = 0,
    prefixed_closed_reasoning: bool = false,
    prefixed_reasoning_len: usize = 0,

    think_scan: think_tags.ThinkScan,
    tool_scan: think_tags.ToolHoldScan,
    thought_scan: think_tags.ThoughtScan,

    reasoning_streamed: usize = 0,
    closed_budget_tokens: usize = 0,
    reasoning_tokens_sent: usize = 0,
    live_hold_tokens: usize = 0,
    budget_prefix_tokens: usize = 0,
    budget_safe_floor: usize = 0,
    budget_special_tok: ?*const Tokenizer = null,
    budget_has_nl_special: bool = false,
    budget_has_space_special: bool = false,
    think_tokens: i32 = 0,
    pending_open_tokens: i32 = 0,
    budget_exhausted: bool = false,

    raw_text: std.ArrayList(u8) = .empty,
    delivered_reasoning: std.ArrayList(u8) = .empty,

    event_bytes: std.ArrayList(u8) = .empty,
    pending_events: std.ArrayList(PendingEvent) = .empty,
    events: std.ArrayList(Event) = .empty,

    pub fn init(cfg: Config) ReplyStream {
        const constrained = cfg.constrained_proto != null;
        const gated = cfg.has_tools and !constrained;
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
        self.recip.deinit(allocator);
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
        if (self.cfg.reading == .recipient_token) return self.delivery == null and (self.recip.buf.items.len > 0 or self.content.unsent.items.len > 0);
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

        if (self.cfg.reading == .recipient_token) {
            if (!self.gated_stream or self.cfg.live_tool_gate) {
                try self.stepRecipient(allocator, tok, token_text, reply_over);
            }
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
        if (self.cfg.reading == .recipient_token and (!self.cfg.live_tool_gate or (self.recip.phase != .body_tool and self.tool_stream.opened == null))) return self.finishEvents(allocator);
        const origin = self.currentOrigin(false);
        const b = (try self.tool_stream.beatAt(allocator, io, self.text_buf.items, origin, self.cfg.tools_json, self.cfg.tool_progress_policy)) orelse {
            return self.finishEvents(allocator);
        };
        switch (b) {
            .open => |start| {
                if (self.cfg.reading != .recipient_token) {
                    try self.flushPendingPrefix(allocator, tok, self.text_buf.items[0..start]);
                }
                self.text_delivered = @max(self.text_delivered, start);
                self.live_hold_tokens = 0;
                self.token_lens.clearRetainingCapacity();
                self.think_scan.reset();
                self.tool_scan.reset();
                self.thought_scan.reset();
            },
            .tick => {},
        }
        try self.pending_events.append(allocator, .{ .tool_beat = b.beat() });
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

        if (self.cfg.reading == .recipient_token) {
            if (!self.gated_stream or self.cfg.live_tool_gate) {
                try self.stepRecipient(allocator, null, "", true);
            }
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
                    const unresolved_over_budget = !self.skipped_think_open and
                        reply_tags.thinkOpenLenAt(self.cfg.reading, self.think_buf.items) == null and
                        self.think_tokens + self.pending_open_tokens > self.cfg.surface_budget;
                    if (!self.budget_exhausted and self.cfg.surface_budget >= 0 and
                        (self.cfg.surface_budget == 0 or unresolved_over_budget))
                    {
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
        if (!self.gated_stream or self.delivery != null) {
            return .{
                .settled = null,
                .finish_reason = if (stop_matched != null) "stop" else finish_reason,
                .events = try self.finishEvents(allocator),
            };
        }

        if (self.cfg.reading == .recipient_token) {
            log.debug("  checking {d} bytes of streamed text for tool calls\n", .{self.text_buf.items.len});
            if (log.isDebug() and self.text_buf.items.len > 0) {
                log.debug("  raw generated text before tool parse ({d}b): {s}\n", .{ self.text_buf.items.len, self.text_buf.items[0..@min(self.text_buf.items.len, 4000)] });
                if (std.c.getenv("SUSHI_RAW_DUMP_FILE")) |dump_path| {
                    reply_mod.appendRawToolDump(std.mem.span(dump_path), self.cfg.tools_json, self.text_buf.items);
                }
            }
            if (self.cfg.live_tool_gate) {
                try self.stepRecipient(allocator, tok, "", true);
            }
            var settled_r = try reply_mod.settle(allocator, .{
                .text = self.text_buf.items,
                .source = .{ .gated = stop_matched },
                .finish_reason = finish_reason,
                .finish_details = finish_details,
            }, .{
                .reading = .recipient_token,
                .stops = self.cfg.stop_sequences,
                .normalize = self.cfg.constrained_proto == null,
                .has_tools = self.cfg.has_tools,
                .tools_json = self.cfg.tools_json,
                .allow_parallel = self.cfg.allow_parallel_tools,
                .dialect = self.cfg.dialect,
                .opens_think = false,
            });
            errdefer settled_r.deinit(allocator);
            if (!self.cfg.live_tool_gate) {
                // Buffered gated mode: replay the cut buffer through the identical recipient state machine.
                try self.stepRecipient(allocator, tok, self.text_buf.items, true);
            } else if (settled_r.reply) |tr| {
                // Anti-double-emit lock: bare-JSON text already streamed live as visible content
                // must never retroactively re-emit as an untagged tool call.
                var all_bare_json = tr.calls.len > 0;
                for (tr.calls) |tc| all_bare_json = all_bare_json and tc.bare_json;
                if (all_bare_json and think_tags.leakedToolMarkupStart(.recipient_token, settled_r.text) == null and self.recip.any_visible_emitted) {
                    const cut = think_tags.recipientHallucinationCut(.recipient_token, self.text_buf.items);
                    var bare_in_visible = false;
                    var bare_in_tool = false;
                    if (reply_tags.hasRecipientMarkers(cut)) {
                        var it = reply_tags.RecipientBlockIter{ .cut = cut };
                        while (it.next()) |blk| switch (blk.kind) {
                            .visible => if (tool_reading.bareJsonCallStart(blk.body) != null) {
                                bare_in_visible = true;
                            },
                            .tool => if (tool_reading.bareJsonCallStart(blk.body) != null) {
                                bare_in_tool = true;
                            },
                            else => {},
                        };
                    } else {
                        bare_in_visible = tool_reading.bareJsonCallStart(cut) != null;
                    }
                    if (bare_in_visible and !bare_in_tool) {
                        tr.deinit(allocator);
                        settled_r.reply = null;
                    }
                }
            }
            if (settled_r.reply) |tr| {
                self.tool_stream.settle(if (tr.calls.len > 0) tr.calls[0] else null);
                return .{
                    .settled = settled_r,
                    .finish_reason = reply_mod.toolCallFinishReason(settled_r.finish_reason),
                    .events = try self.finishEvents(allocator),
                };
            }
            self.tool_stream.settle(null);
            return .{
                .settled = settled_r,
                .finish_reason = settled_r.finish_reason,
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

        const buf_opened = self.opens_think and !self.buf_think_closed;
        var buf_stripped = if (!buf_opened)
            try think_tags.stripLeadingOrphanClosers(self.cfg.reading, allocator, self.text_buf.items)
        else
            null;
        defer if (buf_stripped) |s| allocator.free(s);

        var settled = try reply_mod.settle(allocator, .{
            .text = buf_stripped orelse self.text_buf.items,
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
            .opens_think = self.opens_think and !self.buf_think_closed,
        });
        // Capture the orphan-stripped source before ownership of `buf_stripped` transfers into `settled.normalized`,
        // so `flushToolPrefix` below inspects the stripped text rather than falling back to raw `self.text_buf.items`.
        const raw_src: []const u8 = buf_stripped orelse self.text_buf.items;
        if (buf_stripped != null and settled.normalized == null) {
            settled.normalized = buf_stripped;
            buf_stripped = null;
        }
        errdefer settled.deinit(allocator);

        if (settled.reply) |tool_reply| {
            // Defense-in-depth anti-double-emit lock: bytes already flushed to the wire as prose
            // can never retroactively re-emit as an untagged bare-JSON tool call.
            // Check `tc.bare_json` (not `tc.inferred`, which is also set on cross-dialect tagged calls like `<tool_write>`).
            var all_bare_json = tool_reply.calls.len > 0;
            for (tool_reply.calls) |tc| all_bare_json = all_bare_json and tc.bare_json;
            if (all_bare_json and think_tags.leakedToolMarkupStart(self.cfg.reading, self.text_buf.items) == null) {
                if (tool_reading.bareJsonCallStart(self.text_buf.items)) |start| {
                    if (start < self.text_delivered) {
                        tool_reply.deinit(allocator);
                        settled.reply = null;
                    }
                }
            }
        }

        if (settled.reply) |tool_reply| {
            const think_split = think_tags.splitThinkBlock(self.cfg.reading, settled.text, true, buf_opened);
            const rem_reasoning: ?[]const u8 = if (self.prefixed_closed_reasoning) blk: {
                const rc = think_split.reasoning_content orelse break :blk null;
                if (rc.len <= self.prefixed_reasoning_len) break :blk null;
                const tail = std.mem.trimStart(u8, rc[self.prefixed_reasoning_len..], "\n ");
                break :blk if (tail.len > 0) tail else null;
            } else think_split.reasoning_content;
            const has_r = rem_reasoning != null and rem_reasoning.?.len > 0;
            const closed_new_thought = think_split.closed and !self.prefixed_closed_reasoning;
            const emitted_tail = if (has_r) try self.emitCappedReasoningTail(allocator, tok, rem_reasoning.?) else false;
            if ((has_r and (!self.prefixed_closed_reasoning or emitted_tail)) or closed_new_thought) {
                try self.closeReasoning(allocator);
                self.reasoning_streamed = 0;
            } else if (has_r) {
                self.reasoning_streamed = 0;
            }
            const had_thought = has_r or closed_new_thought;
            try self.flushToolPrefix(allocator, raw_src, settled.text, buf_opened, had_thought, tool_reply.preamble);
            self.tool_stream.settle(if (tool_reply.calls.len > 0) tool_reply.calls[0] else null);
            return .{
                .settled = settled,
                .finish_reason = reply_mod.toolCallFinishReason(settled.finish_reason),
                .events = try self.finishEvents(allocator),
            };
        }

        self.tool_stream.settle(null);
        const ctx = try think_tags.spanContextSlice(self.cfg.reading, allocator, self.text_buf.items, self.text_delivered);
        defer ctx.deinit(allocator);
        const opened = self.opens_think and !self.think_closed;
        const stripped = if (!opened) try think_tags.stripLeadingOrphanClosers(self.cfg.reading, allocator, ctx.text) else null;
        defer if (stripped) |s| allocator.free(s);
        const flush_src = stripped orelse ctx.text;
        const flush_norm = try think_tags.normalizeEmbeddedThinkBlocks(self.cfg.reading, allocator, flush_src, opened);
        defer if (flush_norm) |n| allocator.free(n);
        const flush_text: []const u8 = flush_norm orelse flush_src;
        const think_split = think_tags.splitThinkBlock(self.cfg.reading, flush_text, true, opened);

        if (think_split.closed) {
            const prefix_len = think_tags.firstThoughtPrefixLen(self.cfg.reading, flush_src, opened);
            const pre_trimmed = think_tags.trimLeakedToolMarkup(self.cfg.reading, std.mem.trimEnd(u8, flush_src[0..prefix_len], "\n "));
            const pre_body = if (pre_trimmed.len > ctx.pad_len) pre_trimmed[ctx.pad_len..] else "";
            try self.emitContentDeliver(allocator, pre_body);
            try self.emitContentRaw(allocator, try self.content.finish(allocator, true));

            const post = flush_src[prefix_len..];
            const post_norm = try think_tags.normalizeEmbeddedThinkBlocks(self.cfg.reading, allocator, post, opened);
            defer if (post_norm) |n| allocator.free(n);
            const post_split = think_tags.splitThinkBlock(self.cfg.reading, post_norm orelse post, true, opened);
            if (post_split.reasoning_content) |reasoning| {
                _ = try self.emitCappedReasoningTail(allocator, tok, reasoning);
            }
            try self.closeReasoning(allocator);
            self.content.endPart();
            try self.emitContentDeliver(allocator, post_split.content);
            try self.emitContentRaw(allocator, try self.content.finish(allocator, self.join.closed));
        } else if (think_split.reasoning_content != null or tool_reading.nextThinkOpen(self.cfg.reading, flush_src, 0) != null or opened) {
            if (think_split.content.len > ctx.pad_len) {
                const pre_content = if (!self.content.lead and flush_norm == null)
                    flush_src[ctx.pad_len .. (@intFromPtr(think_split.content.ptr) - @intFromPtr(flush_src.ptr)) + think_split.content.len]
                else
                    think_split.content[ctx.pad_len..];
                try self.emitContentDeliver(allocator, pre_content);
            }
            try self.emitContentRaw(allocator, try self.content.finish(allocator, true));
            const flush_r = self.join.cutTail(think_split.reasoning_content orelse "");
            _ = try self.emitCappedReasoningTail(allocator, tok, flush_r);
            if (flush_r.len > 0) try self.closeReasoning(allocator);
            self.content.endPart();
        } else {
            const trimmed_src = think_tags.trimLeakedToolMarkup(self.cfg.reading, flush_src);
            const leaked_cut = think_tags.leakedToolMarkupStart(self.cfg.reading, flush_src) != null;
            const tail_content = if (!self.content.lead)
                (if (trimmed_src.len > ctx.pad_len) trimmed_src[ctx.pad_len..] else "")
            else if (think_split.content.len > ctx.pad_len)
                think_split.content[ctx.pad_len..]
            else
                "";
            try self.emitContentDeliver(allocator, tail_content);
            try self.emitContentRaw(allocator, try self.content.finish(allocator, self.join.closed or leaked_cut));
        }

        return .{
            .settled = settled,
            .finish_reason = settled.finish_reason,
            .events = try self.finishEvents(allocator),
        };
    }

    fn emitRecipientBodyChunk(
        self: *ReplyStream,
        allocator: std.mem.Allocator,
        tok: ?*const Tokenizer,
        is_reasoning: bool,
        chunk: []const u8,
        buffered_replay: bool,
        counted_think_token: *bool,
    ) !void {
        if (chunk.len == 0) return;
        var s = chunk;
        if (!self.recip.block_started) {
            s = std.mem.trimStart(u8, s, "\n ");
            if (s.len == 0) return;
        }
        const tail_chars = if (is_reasoning) "\n " else "\n \t\r";
        const trimmed_end = std.mem.trimEnd(u8, s, tail_chars);
        const tail_ws = s[trimmed_end.len..];
        if (trimmed_end.len > 0) {
            if (is_reasoning) {
                if (!self.budget_exhausted) {
                    if (buffered_replay and self.cfg.surface_budget >= 0) {
                        var full = std.ArrayList(u8).empty;
                        defer full.deinit(allocator);
                        if (self.recip.ws_hold.items.len > 0) try full.appendSlice(allocator, self.recip.ws_hold.items);
                        try full.appendSlice(allocator, trimmed_end);
                        self.reasoning_streamed = 0;
                        _ = try self.emitCappedReasoningTail(allocator, tok, full.items);
                    } else if (self.cfg.surface_budget == 0) {
                        self.budget_exhausted = true;
                        try self.pending_events.append(allocator, .budget_exhausted);
                    } else {
                        if (self.cfg.surface_budget > 0 and !counted_think_token.*) {
                            counted_think_token.* = true;
                            self.think_tokens += 1;
                        }
                        if (self.cfg.surface_budget > 0 and self.think_tokens > self.cfg.surface_budget) {
                            self.budget_exhausted = true;
                            try self.pending_events.append(allocator, .budget_exhausted);
                        } else {
                            if (self.recip.ws_hold.items.len > 0) try self.emitReasoning(allocator, self.recip.ws_hold.items);
                            try self.emitReasoning(allocator, trimmed_end);
                            if (self.cfg.surface_budget > 0 and self.think_tokens >= self.cfg.surface_budget) {
                                self.budget_exhausted = true;
                                try self.pending_events.append(allocator, .budget_exhausted);
                            }
                        }
                    }
                }
            } else {
                if (!self.recip.block_started and self.recip.any_visible_emitted) {
                    try self.emitContentRaw(allocator, think_tags.content_join);
                }
                if (self.recip.ws_hold.items.len > 0) try self.emitContentRaw(allocator, self.recip.ws_hold.items);
                try self.emitContentRaw(allocator, trimmed_end);
                self.recip.any_visible_emitted = true;
            }
            self.recip.ws_hold.clearRetainingCapacity();
            self.recip.block_started = true;
        }
        if (tail_ws.len > 0) try self.recip.ws_hold.appendSlice(allocator, tail_ws);
    }

    /// Streams `.body_visible` through `self.content.mark` (`MarkupCut`) + `self.content.unsent` so
    /// inline backtick code spans (`` `<atem:function_calls>` ``) stay intact across arbitrary chunk splits.
    fn emitRecipientVisibleBody(self: *ReplyStream, allocator: std.mem.Allocator, chunk: []const u8, block_end: bool) !void {
        if (!self.content.mark.cut and chunk.len > 0) {
            try self.content.unsent.appendSlice(allocator, chunk);
        }
        if (!self.content.mark.cut and self.content.unsent.items.len > 0) {
            const n = if (block_end)
                self.content.mark.final(.recipient_token, self.content.unsent.items)
            else
                self.content.mark.sendable(.recipient_token, self.content.unsent.items);
            var unused_counted = false;
            if (n > 0) try self.emitRecipientBodyChunk(allocator, null, false, self.content.unsent.items[0..n], false, &unused_counted);
            if (self.content.mark.cut or block_end) {
                self.content.unsent.clearRetainingCapacity();
            } else if (n > 0) {
                self.content.unsent.replaceRangeAssumeCapacity(0, n, &.{});
            }
        }
        if (self.content.mark.cut or block_end) {
            self.recip.ws_hold.clearRetainingCapacity();
            self.content.unsent.clearRetainingCapacity();
        }
    }

    fn stepRecipient(self: *ReplyStream, allocator: std.mem.Allocator, tok: ?*const Tokenizer, token_text: []const u8, reply_over: bool) !void {
        const r_start = reply_tags.recipient_start_mark;
        const r_msg = reply_tags.recipient_message_mark;
        const r_eom = reply_tags.recipient_eom_mark;
        if (self.recip.phase == .halted) return;
        if (token_text.len > 0) try self.recip.buf.appendSlice(allocator, token_text);
        const buffered_replay = self.gated_stream and !self.cfg.live_tool_gate;
        var counted_think_token = false;

        while (true) {
            const buf = self.recip.buf.items;
            switch (self.recip.phase) {
                .halted => {
                    self.recip.buf.clearRetainingCapacity();
                    return;
                },
                .between => {
                    var ws: usize = 0;
                    while (ws < buf.len and std.ascii.isWhitespace(buf[ws])) : (ws += 1) {}
                    if (ws > 0) {
                        self.recip.consume(ws);
                        continue;
                    }
                    if (buf.len == 0) return;
                    if (std.mem.startsWith(u8, buf, r_eom)) {
                        self.recip.consume(r_eom.len);
                        self.recip.ever_saw_marker = true;
                        continue;
                    }
                    if (std.mem.startsWith(u8, buf, r_start)) {
                        self.recip.consume(r_start.len);
                        self.recip.ever_saw_marker = true;
                        self.recip.phase = .header;
                        self.recip.after_start = true;
                        continue;
                    }
                    if (!reply_over and ((buf.len < r_start.len and std.mem.startsWith(u8, r_start, buf)) or
                        (buf.len < r_eom.len and std.mem.startsWith(u8, r_eom, buf))))
                    {
                        return;
                    }
                    self.recip.phase = .header;
                    self.recip.after_start = false;
                },
                .header => {
                    const trimmed_lead = std.mem.trimStart(u8, buf, " \t\r\n");
                    if (!self.recip.after_start and std.mem.startsWith(u8, trimmed_lead, r_start)) {
                        self.recip.consume((buf.len - trimmed_lead.len) + r_start.len);
                        self.recip.ever_saw_marker = true;
                        self.recip.after_start = true;
                        continue;
                    }
                    const msg_at = std.mem.indexOf(u8, buf, r_msg);
                    const eom_at = std.mem.indexOf(u8, buf, r_eom);
                    const start_at = std.mem.indexOf(u8, buf, r_start);
                    const next_delim: ?usize = if (eom_at) |a| (if (start_at) |b| @min(a, b) else a) else start_at;
                    if (self.recip.after_start) {
                        const partial_mark = if (msg_at == null and next_delim == null)
                            reply_tags.partialTagTailLen(buf, &.{ r_msg, r_eom, r_start })
                        else
                            0;
                        const scan_end = if (msg_at) |m|
                            (if (next_delim) |d| @min(m, d) else m)
                        else
                            (next_delim orelse (buf.len - partial_mark));
                        const role_done = msg_at != null or next_delim != null or (reply_over and partial_mark == 0);
                        if (think_tags.recipientRoleInvalid(buf[0..scan_end], role_done)) {
                            self.recip.phase = .halted;
                            self.recip.buf.clearRetainingCapacity();
                            return;
                        }
                    }
                    if (msg_at != null and (next_delim == null or msg_at.? < next_delim.?)) {
                        const kind = think_tags.classifyRecipientHeader(buf[0..msg_at.?], self.recip.after_start);
                        self.recip.consume(msg_at.? + r_msg.len);
                        self.recip.ever_saw_marker = true;
                        self.recip.block_started = false;
                        self.recip.ws_hold.clearRetainingCapacity();
                        self.content.mark = .{ .on = true };
                        self.content.unsent.clearRetainingCapacity();
                        self.recip.phase = switch (kind) {
                            .self => .body_self,
                            .visible => .body_visible,
                            .tool => .body_tool,
                            .invalid_role => .halted,
                        };
                        if (self.recip.phase == .body_self and !self.budget_exhausted and self.cfg.surface_budget == 0) {
                            self.budget_exhausted = true;
                            try self.pending_events.append(allocator, .budget_exhausted);
                        }
                        if (self.recip.phase == .halted) self.recip.buf.clearRetainingCapacity();
                        continue;
                    }
                    if (next_delim) |nd| {
                        const was_first = !self.recip.after_start and !self.recip.ever_saw_marker;
                        self.recip.ever_saw_marker = true;
                        if (was_first and !think_tags.looksLikeRecipientHeaderPrefix(buf[0..nd])) {
                            const plain = try allocator.dupe(u8, buf[0..nd]);
                            defer allocator.free(plain);
                            if (eom_at != null and nd == eom_at.?) {
                                self.recip.consume(nd + r_eom.len);
                                self.recip.phase = .between;
                            } else {
                                self.recip.consume(nd + r_start.len);
                                self.recip.after_start = true;
                            }
                            self.recip.block_started = false;
                            self.recip.ws_hold.clearRetainingCapacity();
                            self.content.mark = .{ .on = true };
                            self.content.unsent.clearRetainingCapacity();
                            try self.emitRecipientVisibleBody(allocator, plain, true);
                            continue;
                        }
                        if (eom_at != null and nd == eom_at.?) {
                            self.recip.consume(nd + r_eom.len);
                            self.recip.phase = .between;
                        } else {
                            self.recip.consume(nd + r_start.len);
                            self.recip.after_start = true;
                        }
                        continue;
                    }
                    if (reply_over) {
                        if (!self.recip.after_start and !self.recip.ever_saw_marker and !think_tags.looksLikeRecipientHeaderPrefix(buf)) {
                            const plain = try allocator.dupe(u8, buf);
                            defer allocator.free(plain);
                            self.recip.buf.clearRetainingCapacity();
                            self.content.mark = .{ .on = true };
                            self.content.unsent.clearRetainingCapacity();
                            try self.emitRecipientVisibleBody(allocator, plain, true);
                        } else {
                            self.recip.buf.clearRetainingCapacity();
                        }
                    }
                    return;
                },
                .body_self, .body_visible, .body_tool => |phase| {
                    const eom_at = std.mem.indexOf(u8, buf, r_eom);
                    const start_at = std.mem.indexOf(u8, buf, r_start);
                    const end_opt: ?usize = if (eom_at) |a| (if (start_at) |b| @min(a, b) else a) else start_at;
                    if (end_opt) |end| {
                        switch (phase) {
                            .body_self => {
                                try self.emitRecipientBodyChunk(allocator, tok, true, buf[0..end], buffered_replay, &counted_think_token);
                                self.recip.ws_hold.clearRetainingCapacity();
                                try self.closeReasoning(allocator);
                            },
                            .body_visible => try self.emitRecipientVisibleBody(allocator, buf[0..end], true),
                            .body_tool => {},
                            else => unreachable,
                        }
                        if (eom_at != null and end == eom_at.?) {
                            self.recip.consume(end + r_eom.len);
                            self.recip.phase = .between;
                        } else {
                            self.recip.consume(end + r_start.len);
                            self.recip.phase = .header;
                            self.recip.after_start = true;
                        }
                        continue;
                    }
                    if (reply_over) {
                        switch (phase) {
                            .body_self => {
                                try self.emitRecipientBodyChunk(allocator, tok, true, buf, buffered_replay, &counted_think_token);
                                self.recip.ws_hold.clearRetainingCapacity();
                            },
                            .body_visible => try self.emitRecipientVisibleBody(allocator, buf, true),
                            .body_tool => {},
                            else => unreachable,
                        }
                        self.recip.buf.clearRetainingCapacity();
                        return;
                    }
                    const hold = reply_tags.partialTagTailLen(buf, &.{ r_eom, r_start });
                    const send_len = buf.len - hold;
                    if (send_len > 0) {
                        switch (phase) {
                            .body_self => try self.emitRecipientBodyChunk(allocator, tok, true, buf[0..send_len], buffered_replay, &counted_think_token),
                            .body_visible => try self.emitRecipientVisibleBody(allocator, buf[0..send_len], false),
                            .body_tool => {},
                            else => unreachable,
                        }
                        self.recip.consume(send_len);
                    }
                    return;
                },
            }
        }
    }

    fn currentOrigin(self: *const ReplyStream, model_ended: bool) reply_mod.Origin {
        return .{
            .reading = self.cfg.reading,
            .dialect = self.cfg.dialect,
            .opens_think = self.opens_think and !self.buf_think_closed,
            .model_ended = model_ended,
        };
    }

    fn stepGatedLive(self: *ReplyStream, allocator: std.mem.Allocator, tok: ?*const Tokenizer) !void {
        const buf = self.text_buf.items;
        const undelivered = buf[self.text_delivered..];
        if (think_tags.streamShouldBufferForToolsScan(buf, &self.tool_scan)) return;

        switch (think_tags.streamThinkGateScan(buf, self.cfg.enable_thinking, self.think_closed, self.cfg.prompt_opened_think, &self.think_scan)) {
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
                    const fresh_opt = think_tags.unstreamedReasoning(settled, self.reasoning_streamed);
                    const fresh = fresh_opt orelse return;
                    const cap: usize = @intCast(self.cfg.surface_budget);
                    const held = self.live_hold_tokens;
                    self.live_hold_tokens = 0;
                    if (self.closed_budget_tokens + self.reasoning_tokens_sent >= cap) {
                        self.budget_exhausted = true;
                        try self.pending_events.append(allocator, .budget_exhausted);
                        return;
                    }
                    if (self.budget_safe_floor > settled.len) {
                        self.budget_safe_floor = 0;
                        self.budget_prefix_tokens = 0;
                    }
                    const upper_tokens = self.budget_prefix_tokens + (settled.len - self.budget_safe_floor);
                    if (tok != null and self.closed_budget_tokens + upper_tokens >= cap) {
                        const t = tok.?;
                        const total_rem = cap - self.closed_budget_tokens;
                        self.checkBudgetSpecialBoundaries(t);
                        const next_floor = lastSafeLineFloor(
                            settled,
                            self.budget_safe_floor,
                            !self.budget_has_nl_special,
                            !self.budget_has_space_special,
                        );
                        if (next_floor > self.budget_safe_floor) {
                            const delta = settled[self.budget_safe_floor..next_floor];
                            const delta_bare = try reply_tags.withoutLead(allocator, delta);
                            defer if (delta_bare) |b| allocator.free(b);
                            const delta_ids = try t.encode(allocator, delta_bare orelse delta);
                            defer allocator.free(delta_ids);
                            if (self.budget_prefix_tokens + delta_ids.len < total_rem) {
                                const old_floor = self.budget_safe_floor;
                                self.budget_prefix_tokens += delta_ids.len;
                                self.budget_safe_floor = next_floor;
                                const upper_after = self.budget_prefix_tokens + (settled.len - self.budget_safe_floor);
                                if (self.closed_budget_tokens + upper_after < cap) {
                                    try self.emitReasoning(allocator, fresh);
                                    self.reasoning_streamed = settled.len;
                                    self.reasoning_tokens_sent = upper_after;
                                    return;
                                }
                                if (self.reasoning_streamed < next_floor) {
                                    const delta_clean = delta_bare orelse delta;
                                    const off = if (delta_bare != null)
                                        reply_tags.bareLen(settled[old_floor..@max(old_floor, self.reasoning_streamed)])
                                    else
                                        self.reasoning_streamed -| old_floor;
                                    if (off < delta_clean.len) try self.emitReasoning(allocator, delta_clean[off..]);
                                    self.reasoning_streamed = next_floor;
                                }
                            }
                        }
                        const floor = self.budget_safe_floor;
                        const suffix = settled[floor..];
                        const suffix_already = self.reasoning_streamed -| floor;
                        const suffix_rem: i32 = if (self.budget_prefix_tokens >= total_rem) 0 else @intCast(total_rem - self.budget_prefix_tokens);
                        const tail = try think_tags.unstreamedBudgetedReasoning(allocator, tok, suffix, suffix_already, suffix_rem);
                        defer if (tail.capped.owned) allocator.free(tail.capped.text);
                        if (tail.rest) |r| try self.emitReasoning(allocator, r);
                        self.reasoning_streamed = settled.len;
                        self.reasoning_tokens_sent = self.budget_prefix_tokens + tail.capped.total_tokens;
                        if (tail.capped.truncated or self.closed_budget_tokens + self.reasoning_tokens_sent >= cap) {
                            self.budget_exhausted = true;
                            try self.pending_events.append(allocator, .budget_exhausted);
                        }
                    } else {
                        try self.emitReasoning(allocator, fresh);
                        self.reasoning_streamed = settled.len;
                        self.reasoning_tokens_sent += if (tok == null) held else fresh.len;
                        if (tok == null and self.closed_budget_tokens + self.reasoning_tokens_sent >= cap) {
                            self.budget_exhausted = true;
                            try self.pending_events.append(allocator, .budget_exhausted);
                        }
                    }
                }
            },
            .split_think => {
                const ctx = try think_tags.spanContextSlice(self.cfg.reading, allocator, buf, self.text_delivered);
                defer ctx.deinit(allocator);
                const opened = self.opens_think and !self.think_closed;
                const stripped = if (!opened) try think_tags.stripLeadingOrphanClosers(self.cfg.reading, allocator, ctx.text) else null;
                defer if (stripped) |s| allocator.free(s);
                const split_src = stripped orelse ctx.text;
                const cut_at = think_tags.lastClosedThoughtEnd(self.cfg.reading, split_src, opened) orelse split_src.len;
                const head = split_src[0..cut_at];
                const tail = split_src[cut_at..];

                const prefix_len = think_tags.firstThoughtPrefixLen(self.cfg.reading, head, opened);
                const pre_trimmed = think_tags.trimLeakedToolMarkup(self.cfg.reading, std.mem.trimEnd(u8, head[0..prefix_len], "\n "));
                const pre_body = if (pre_trimmed.len > ctx.pad_len) pre_trimmed[ctx.pad_len..] else "";
                try self.emitContentDeliver(allocator, pre_body);
                try self.emitContentRaw(allocator, try self.content.finish(allocator, true));

                const post = head[prefix_len..];
                const split_norm = try think_tags.normalizeEmbeddedThinkBlocks(self.cfg.reading, allocator, post, opened);
                defer if (split_norm) |n| allocator.free(n);
                const split = think_tags.splitThinkBlock(self.cfg.reading, split_norm orelse post, true, opened);
                if (split.reasoning_content) |rc| {
                    _ = try self.emitCappedReasoningTail(allocator, tok, rc);
                }
                try self.closeReasoning(allocator);
                self.reasoning_streamed = 0;
                self.reasoning_tokens_sent = 0;
                self.live_hold_tokens = 0;
                self.budget_prefix_tokens = 0;
                self.budget_safe_floor = 0;
                self.content.endPart();
                if (split.content.len > 0) {
                    try self.emitContentDeliver(allocator, split.content);
                    self.content.endPart();
                }
                var pad_buf: [8]u8 = undefined;
                var tail_pad: []const u8 = "";
                if (tail.len > 0) {
                    const tail_stripped = try think_tags.stripLeadingOrphanClosers(self.cfg.reading, allocator, tail);
                    defer if (tail_stripped) |ts_buf| allocator.free(ts_buf);
                    const tail_clean = think_tags.trimLeakedToolMarkup(self.cfg.reading, tail_stripped orelse tail);
                    tail_pad = think_tags.openCodeSpanSeed(self.cfg.reading, tail_clean, &pad_buf);
                    try self.emitContentDeliver(allocator, tail_clean);
                }

                self.token_lens.clearRetainingCapacity();
                self.text_buf.clearRetainingCapacity();
                self.text_delivered = 0;
                self.buf_preamble_emitted = 0;
                self.tail_held_len = self.content.held.items.len;
                self.think_scan.reset();
                self.tool_scan.reset();
                self.thought_scan.reset();
                if (tail_pad.len > 0) {
                    try self.text_buf.appendSlice(allocator, tail_pad);
                    self.text_delivered = tail_pad.len;
                    self.buf_preamble_emitted = tail_pad.len;
                    self.think_scan.span.feed(tail_pad);
                    self.think_scan.span_open = self.think_scan.span.open;
                    self.think_scan.checked_upto = tail_pad.len;
                    self.tool_scan.checked = tail_pad.len;
                    self.tool_scan.brace_scan = tail_pad.len;
                    self.tool_scan.tool_from = tail_pad.len;
                    self.tool_scan.func_from = tail_pad.len;
                    self.tool_scan.invoke_from = tail_pad.len;
                }
                self.think_closed = true;
                self.buf_think_closed = true;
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
                    const r = (try self.content.ready(allocator, false, true)) orelse break;
                    switch (r) {
                        .opens => unreachable,
                        .step => |st| switch (st.step) {
                            .marker, .hold, .drop => {},
                            .send => |bytes| {
                                const join_len: usize = if (was_lead and had_started) think_tags.content_join.len else 0;
                                const prior_held = self.tail_held_len;
                                self.tail_held_len = 0;
                                if (bytes.len >= join_len + prior_held) {
                                    var delta = bytes.len - join_len - prior_held;
                                    if (!was_lead and self.buf_preamble_emitted == 0) {
                                        delta -|= leadingThinkContentTrimLen(self.cfg.reading, self.text_buf.items);
                                    }
                                    self.buf_preamble_emitted += delta;
                                }
                                try self.emitContentRaw(allocator, bytes);
                            },
                        },
                    }
                }
                self.text_delivered = self.text_buf.items.len;
                self.live_hold_tokens = 0;
                self.budget_prefix_tokens = 0;
                self.budget_safe_floor = 0;
                self.thought_scan.reset();
            },
        }
    }

    fn stepUngated(self: *ReplyStream, allocator: std.mem.Allocator, token_text: []const u8, reply_over: bool) !void {
        var think_has_token = false;
        var opener_only_token = false;

        if (!self.in_think_block) {
            if (token_text.len > 0) try self.content.arrive(allocator, token_text);
            if (reply_over) try self.content.flushPartial(allocator);
            while (try self.content.ready(allocator, self.channel_armed, reply_over)) |r| switch (r) {
                .opens => |opener| {
                    try self.content.flushPartial(allocator);
                    const part_tail = try self.content.finish(allocator, true);
                    try self.emitContentRaw(allocator, part_tail);
                    self.content.endPart();
                    self.channel_armed = false;
                    self.in_think_block = true;
                    self.skipped_think_open = false;
                    self.thought_style = if (std.mem.eql(u8, opener, "<|channel>thought")) .channel else .think;
                    self.pending_open_tokens = 0;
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

        var stripped_opener = false;
        if (!self.skipped_think_open and (reply_over or self.think_buf.items.len >= self.cfg.reading.open().len or !think_tags.thinkOpenerPossible(self.cfg.reading, self.think_buf.items))) {
            if (reply_tags.thinkOpenLenAt(self.cfg.reading, self.think_buf.items)) |olen| {
                var skip: usize = olen;
                while (skip < self.think_buf.items.len and self.think_buf.items[skip] == '\n') skip += 1;
                self.consumeThinkPrefix(skip);
                self.skipped_think_open = true;
                self.thought_style = .think;
                stripped_opener = true;
                opener_only_token = self.think_buf.items.len == 0;
            } else if (self.cfg.reading.readsChannel() and self.think_buf.items.len >= 17 and std.mem.startsWith(u8, self.think_buf.items, "<|channel>thought")) {
                var skip: usize = 17;
                while (skip < self.think_buf.items.len and self.think_buf.items[skip] == '\n') skip += 1;
                self.consumeThinkPrefix(skip);
                self.skipped_think_open = true;
                self.thought_style = .channel;
                stripped_opener = true;
                opener_only_token = self.think_buf.items.len == 0;
            } else if (!reply_over and self.cfg.reading.readsChannel() and self.think_buf.items.len < 17 and std.mem.startsWith(u8, "<|channel>thought", self.think_buf.items)) {
                // partial prefix of <|channel>thought — wait
            } else if (!reply_over and self.think_buf.items.len < 32 and think_tags.endsWithPartialThinkOpen(self.cfg.reading, self.think_buf.items)) {
                // partial opener — wait
            } else {
                self.skipped_think_open = true;
            }
        }

        if (self.skipped_think_open) {
            if (!stripped_opener and self.pending_open_tokens > 0) {
                self.think_tokens += self.pending_open_tokens;
            }
            self.pending_open_tokens = 0;
            if (!think_has_token and token_text.len > 0 and !opener_only_token) {
                self.think_tokens += 1;
            }
        } else if (!think_has_token and token_text.len > 0) {
            self.pending_open_tokens += 1;
        }

        if (!self.budget_exhausted and self.cfg.surface_budget >= 0 and self.skipped_think_open) {
            if (self.cfg.surface_budget == 0 or self.think_tokens > self.cfg.surface_budget) {
                self.budget_exhausted = true;
                try self.pending_events.append(allocator, .budget_exhausted);
            }
        }

        if (self.thought_mark.thoughtClose(self.cfg.reading, self.think_buf.items, reply_over, self.thought_style)) |m| {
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
                self.thought_style = if (std.mem.startsWith(u8, nt, "<|channel>thought")) .channel else .think;
                self.pending_open_tokens = 0;
            } else {
                self.think_buf.clearRetainingCapacity();
                self.in_think_block = false;
                self.thought_style = .any;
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
        const stripped = if (!opened) try think_tags.stripLeadingOrphanClosers(self.cfg.reading, allocator, prefix) else null;
        defer if (stripped) |s| allocator.free(s);
        const clean_prefix = stripped orelse prefix;
        const norm = try think_tags.normalizeEmbeddedThinkBlocks(self.cfg.reading, allocator, clean_prefix, opened);
        defer if (norm) |n| allocator.free(n);
        const src = norm orelse clean_prefix;
        const split = think_tags.splitThinkBlock(self.cfg.reading, src, true, opened);
        const has_r = split.reasoning_content != null and split.reasoning_content.?.len > 0;
        if (has_r) {
            _ = try self.emitCappedReasoningTail(allocator, tok, split.reasoning_content.?);
        }
        if (split.closed) {
            try self.closeReasoning(allocator);
            self.reasoning_streamed = 0;
            self.reasoning_tokens_sent = 0;
            self.live_hold_tokens = 0;
            self.budget_prefix_tokens = 0;
            self.budget_safe_floor = 0;
            self.think_closed = true;
            self.prefixed_closed_reasoning = true;
            self.prefixed_reasoning_len = if (has_r) split.reasoning_content.?.len else 0;
        }
        try self.flushToolPrefix(allocator, clean_prefix, src, opened, has_r or split.closed, think_tags.visibleToolPreamble(split.content));
    }

    fn flushToolPrefix(
        self: *ReplyStream,
        allocator: std.mem.Allocator,
        raw_src: []const u8,
        norm_src: []const u8,
        opened: bool,
        had_thought: bool,
        preamble: []const u8,
    ) !void {
        const pre_len = think_tags.firstThoughtPrefixLen(self.cfg.reading, raw_src, opened);
        const had_pre_prose = std.mem.trim(u8, raw_src[0..pre_len], " \t\r\n").len > 0;
        if (had_thought and self.buf_preamble_emitted == 0 and !had_pre_prose) {
            self.content.endPart();
        }
        const trailing_thought = had_thought and !hasPostThoughtProse(self.cfg.reading, raw_src, opened);
        try self.flushUnstreamedToolPreamble(allocator, preamble, norm_src);
        if (trailing_thought) {
            self.content.endPart();
        }
    }

    fn hasPostThoughtProse(reading: reply_tags.Reading, text: []const u8, opened: bool) bool {
        const end = think_tags.lastClosedThoughtEnd(reading, text, opened) orelse return false;
        const tail = text[end..];
        if (tool_reading.nextThinkOpen(reading, tail, 0) != null) return false;
        const cleaned = think_tags.trimLeakedToolMarkup(reading, think_tags.trimTrailingThinkClosers(reading, std.mem.trim(u8, tail, " \t\r\n")));
        return cleaned.len > 0;
    }

    fn flushUnstreamedToolPreamble(self: *ReplyStream, allocator: std.mem.Allocator, preamble: []const u8, full_src: []const u8) !void {
        if (preamble.len == 0 or self.buf_preamble_emitted >= preamble.len) {
            _ = try self.content.finish(allocator, true);
            self.tail_held_len = 0;
            return;
        }
        const rem = preamble[self.buf_preamble_emitted..];
        if (self.buf_preamble_emitted > 0) {
            _ = try self.content.finish(allocator, true);
            self.tail_held_len = 0;
            try self.emitContentDeliver(allocator, rem);
        } else {
            if (self.tail_held_len > 0) {
                const keep = @min(self.content.held.items.len, self.tail_held_len);
                if (keep > 0) try self.emitContentRaw(allocator, self.content.held.items[0..keep]);
            }
            self.tail_held_len = 0;
            _ = try self.content.finish(allocator, true);
            if (!self.content.lead) {
                if (leadingWhitespaceGap(full_src, rem)) |gap| {
                    try self.emitContentRaw(allocator, gap);
                }
            }
            try self.emitContentDeliver(allocator, rem);
        }
        self.buf_preamble_emitted = preamble.len;
        _ = try self.content.finish(allocator, true);
    }

    fn leadingWhitespaceGap(full_src: []const u8, sub: []const u8) ?[]const u8 {
        const base = @intFromPtr(full_src.ptr);
        const ptr = @intFromPtr(sub.ptr);
        if (ptr <= base or ptr >= base + full_src.len) return null;
        const off = ptr - base;
        for (full_src[0..off]) |c| {
            if (c != ' ' and c != '\n' and c != '\r' and c != '\t') return null;
        }
        return full_src[0..off];
    }

    fn leadingThinkContentTrimLen(reading: reply_tags.Reading, text: []const u8) usize {
        var i: usize = 0;
        if (reading.readsChannel() and std.mem.startsWith(u8, text, "<|channel>")) {
            i = "<|channel>".len;
        }
        while (i < text.len and (text[i] == ' ' or text[i] == '\n')) i += 1;
        return if (reading.readsChannel() and std.mem.startsWith(u8, text, "<|channel>"))
            i - "<|channel>".len
        else
            i;
    }

    fn checkBudgetSpecialBoundaries(self: *ReplyStream, tok: *const Tokenizer) void {
        if (self.budget_special_tok == tok) return;
        self.budget_special_tok = tok;
        var has_nl = false;
        var has_space = false;
        var it = tok.special_tokens.keyIterator();
        while (it.next()) |kp| {
            const k = kp.*;
            if (k.len <= 1) continue;
            if (!has_nl and std.mem.indexOfScalar(u8, k, '\n') != null) has_nl = true;
            if (!has_space and std.mem.indexOfScalar(u8, k, ' ') != null) has_space = true;
            if (has_nl and has_space) break;
        }
        self.budget_has_nl_special = has_nl;
        self.budget_has_space_special = has_space;
    }

    fn isSafeAfterNewline(settled: []const u8, p: usize) bool {
        var j = p;
        while (j < settled.len and (settled[j] == ' ' or settled[j] == '\t')) : (j += 1) {}
        if (j >= settled.len) return false;
        const b = settled[j];
        if (b < 0x80) return b > 0x20 and b < 0x7f;
        const seq_len: usize = std.unicode.utf8ByteSequenceLength(b) catch return false;
        if (j + seq_len > settled.len) return false;
        if (reply_tags.hasLead(settled[j .. j + seq_len])) return false;
        return !tokenizer_mod.wsAt(settled, j, .letters_marks);
    }

    fn lastSafeLineFloor(settled: []const u8, min_floor: usize, allow_nl: bool, allow_space: bool) usize {
        if (!allow_nl and !allow_space) return min_floor;
        var i = settled.len;
        const floor_limit = min_floor + 1;
        while (i > floor_limit) {
            i -= 1;
            if (allow_nl and settled[i - 1] == '\n' and isSafeAfterNewline(settled, i)) return i;
            if (allow_space and settled[i] == ' ' and std.ascii.isAlphabetic(settled[i - 1])) return i;
        }
        return min_floor;
    }

    fn emitCappedReasoningTail(self: *ReplyStream, allocator: std.mem.Allocator, tok: ?*const Tokenizer, full_reasoning: []const u8) !bool {
        if (self.budget_exhausted) return false;
        if (self.cfg.surface_budget == 0) {
            self.budget_exhausted = true;
            try self.pending_events.append(allocator, .budget_exhausted);
            return false;
        }
        if (full_reasoning.len == 0) return false;

        const rem_budget: i32 = if (self.cfg.surface_budget >= 0) blk: {
            const cap: usize = @intCast(self.cfg.surface_budget);
            break :blk if (self.closed_budget_tokens >= cap) 0 else @intCast(cap - self.closed_budget_tokens);
        } else -1;
        const tail = try think_tags.unstreamedBudgetedReasoning(allocator, tok, full_reasoning, self.reasoning_streamed, rem_budget);
        defer if (tail.capped.owned) allocator.free(tail.capped.text);
        var emitted = false;
        if (tail.rest) |fresh| {
            try self.emitReasoning(allocator, fresh);
            emitted = fresh.len > 0;
        }
        if (tail.capped.truncated) {
            self.budget_exhausted = true;
            try self.pending_events.append(allocator, .budget_exhausted);
        } else if (self.cfg.surface_budget >= 0) {
            self.closed_budget_tokens += tail.capped.total_tokens;
        }
        return emitted;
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
    var proto = rp_mod.Protocol{ .closer_atomic = 3 };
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

test "reply_stream: Finding #2A/2B keepalive .open with closed thought and empty prompt-opened close" {
    const a = testing.allocator;
    const tools = "[{\"type\":\"function\",\"function\":{\"name\":\"get_time\",\"parameters\":{\"type\":\"object\"}}}]";
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    var tok = try tokenizer_mod.byteTokenizerForTests(a, arena_state.allocator(), &.{"<|im_end|>"});
    defer tokenizer_mod.deinitTestTokenizer(&tok);

    // 2A: closed_thought_first = true must not re-emit "plan", emit a second close, or double-charge closed_budget_tokens.
    {
        var rs = ReplyStream.init(.{
            .reading = .text,
            .prompt_opened_think = false,
            .surface_budget = 6,
            .has_tools = true,
            .tools_json = tools,
            .tool_progress_policy = .{ .closed_thought_first = true },
        });
        defer rs.deinit(a);
        var reasoning = std.ArrayList(u8).empty;
        defer reasoning.deinit(a);
        var content = std.ArrayList(u8).empty;
        defer content.deinit(a);
        var closes: usize = 0;

        for (try rs.pushChunk(a, &tok, "<think>plan</think>\nOk <tool_call>\n<function=get_time>\n<parameter=x>", false)) |ev| switch (ev) {
            .reasoning_delta => |d| try reasoning.appendSlice(a, d),
            .content_delta => |d| try content.appendSlice(a, d),
            .reasoning_close => closes += 1,
            else => {},
        };
        var saw_open = false;
        for (try rs.onKeepalive(a, testing.io, &tok)) |ev| switch (ev) {
            .reasoning_delta => |d| {
                try testing.expect(!saw_open);
                try reasoning.appendSlice(a, d);
            },
            .content_delta => |d| {
                try testing.expect(!saw_open);
                try content.appendSlice(a, d);
            },
            .reasoning_close => {
                try testing.expect(!saw_open);
                closes += 1;
            },
            .tool_beat => |tb| {
                try testing.expectEqual(tool_progress.Beat.open, tb.beat);
                saw_open = true;
            },
            else => {},
        };
        try testing.expect(saw_open);
        try testing.expectEqualStrings("plan", reasoning.items);
        try testing.expectEqualStrings("Ok", content.items);
        try testing.expectEqual(@as(usize, 1), closes);
        try testing.expectEqual(@as(usize, 4), rs.closed_budget_tokens);

        _ = try rs.pushChunk(a, &tok, "\n1\n</parameter>\n</function>\n</tool_call>", false);
        var gs = try rs.settleGated(a, &tok, null, "stop", null);
        defer gs.deinit(a);
        for (gs.events) |ev| switch (ev) {
            .reasoning_delta => |d| try reasoning.appendSlice(a, d),
            .content_delta => |d| try content.appendSlice(a, d),
            .reasoning_close => closes += 1,
            else => {},
        };
        try testing.expect(gs.settled != null and gs.settled.?.reply != null);
        try testing.expectEqualStrings("tool_calls", gs.finish_reason);
        try testing.expectEqualStrings("plan", reasoning.items);
        try testing.expectEqualStrings("Ok", content.items);
        try testing.expectEqual(@as(usize, 1), closes);
        try testing.expectEqual(@as(usize, 4), rs.closed_budget_tokens);
    }

    // 2A variant: second closed thought after the kept-open tool call only emits the new thought within remaining budget.
    {
        var rs = ReplyStream.init(.{
            .reading = .text,
            .prompt_opened_think = false,
            .surface_budget = 6,
            .has_tools = true,
            .tools_json = tools,
            .tool_progress_policy = .{ .closed_thought_first = true },
        });
        defer rs.deinit(a);
        var reasoning = std.ArrayList(u8).empty;
        defer reasoning.deinit(a);
        var content = std.ArrayList(u8).empty;
        defer content.deinit(a);
        var closes: usize = 0;

        _ = try rs.pushChunk(a, &tok, "<think>plan</think>\nOk <tool_call>\n<function=get_time>\n<parameter=x>", false);
        for (try rs.onKeepalive(a, testing.io, &tok)) |ev| switch (ev) {
            .reasoning_delta => |d| try reasoning.appendSlice(a, d),
            .content_delta => |d| try content.appendSlice(a, d),
            .reasoning_close => closes += 1,
            else => {},
        };
        _ = try rs.pushChunk(a, &tok, "\n1\n</parameter>\n</function>\n</tool_call>\n<think>abcdef</think>\n<tool_call>\n<function=get_time>\n<parameter=x>\n2\n</parameter>\n</function>\n</tool_call>", false);
        var gs = try rs.settleGated(a, &tok, null, "stop", null);
        defer gs.deinit(a);
        for (gs.events) |ev| switch (ev) {
            .reasoning_delta => |d| try reasoning.appendSlice(a, d),
            .content_delta => |d| try content.appendSlice(a, d),
            .reasoning_close => closes += 1,
            else => {},
        };
        try testing.expect(gs.settled != null and gs.settled.?.reply != null);
        try testing.expectEqualStrings("plan\n\nab", reasoning.items);
        try testing.expectEqualStrings("Ok", content.items);
        try testing.expectEqual(@as(usize, 2), closes);
    }

    // 2B: empty closed prompt-opened thought (`</think>`) before a cut tool call closes think_closed and never leaks reasoning.
    {
        var rs = ReplyStream.init(.{
            .reading = .text,
            .prompt_opened_think = true,
            .has_tools = true,
            .tools_json = tools,
        });
        defer rs.deinit(a);
        var reasoning = std.ArrayList(u8).empty;
        defer reasoning.deinit(a);
        var content = std.ArrayList(u8).empty;
        defer content.deinit(a);
        var closes: usize = 0;

        _ = try rs.pushChunk(a, null, "</think>Ok <tool_call>\n<function=get_time>\n<parameter=x></think>leak", false);
        var saw_open = false;
        for (try rs.onKeepalive(a, testing.io, null)) |ev| switch (ev) {
            .reasoning_delta => |d| try reasoning.appendSlice(a, d),
            .content_delta => |d| try content.appendSlice(a, d),
            .reasoning_close => closes += 1,
            .tool_beat => |tb| {
                try testing.expectEqual(tool_progress.Beat.open, tb.beat);
                saw_open = true;
            },
            else => {},
        };
        try testing.expect(saw_open);
        try testing.expect(rs.think_closed);
        var gs = try rs.settleGated(a, null, null, "stop", null);
        defer gs.deinit(a);
        for (gs.events) |ev| switch (ev) {
            .reasoning_delta => |d| try reasoning.appendSlice(a, d),
            .content_delta => |d| try content.appendSlice(a, d),
            .reasoning_close => closes += 1,
            else => {},
        };
        try testing.expect(gs.settled != null and gs.settled.?.reply == null);
        try testing.expectEqualStrings("", reasoning.items);
        try testing.expectEqualStrings("Ok", content.items);
        try testing.expectEqual(@as(usize, 1), closes);
    }

    // 2B variant: empty closed prompt-opened thought (`</think>`) followed by completed call does not emit a second close.
    {
        var rs = ReplyStream.init(.{
            .reading = .text,
            .prompt_opened_think = true,
            .has_tools = true,
            .tools_json = tools,
        });
        defer rs.deinit(a);
        var closes: usize = 0;
        var content = std.ArrayList(u8).empty;
        defer content.deinit(a);

        _ = try rs.pushChunk(a, null, "</think>Ok <tool_call>\n<function=get_time>\n<parameter=x>", false);
        for (try rs.onKeepalive(a, testing.io, null)) |ev| switch (ev) {
            .content_delta => |d| try content.appendSlice(a, d),
            .reasoning_close => closes += 1,
            else => {},
        };
        _ = try rs.pushChunk(a, null, "\n1\n</parameter>\n</function>\n</tool_call>", false);
        var gs = try rs.settleGated(a, null, null, "stop", null);
        defer gs.deinit(a);
        for (gs.events) |ev| switch (ev) {
            .content_delta => |d| try content.appendSlice(a, d),
            .reasoning_close => closes += 1,
            else => {},
        };
        try testing.expect(gs.settled != null and gs.settled.?.reply != null);
        try testing.expectEqualStrings("Ok", content.items);
        try testing.expectEqual(@as(usize, 1), closes);
    }
}

test "reply_stream: Finding #3 surface_budget edge cases never overshoot" {
    const a = testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    var tok = try tokenizer_mod.byteTokenizerForTests(a, arena_state.allocator(), &.{"<|im_end|>"});
    defer tokenizer_mod.deinitTestTokenizer(&tok);

    // 3.1: withheld whitespace tokens must not drop live_hold_tokens before emitting "b".
    {
        var rs = ReplyStream.init(.{
            .reading = .text,
            .prompt_opened_think = true,
            .surface_budget = 3,
            .has_tools = true,
        });
        defer rs.deinit(a);
        const out = try collectStream(&rs, a, &tok, &.{ "a", " ", " ", "b" });
        defer a.free(out.reasoning);
        defer a.free(out.content);
        const ids = try tok.encode(a, out.reasoning);
        defer a.free(ids);
        try testing.expect(ids.len <= 3);
        try testing.expectEqualStrings("a  ", out.reasoning);
        try testing.expect(out.exhausts >= 1);
    }

    // 3.2: multi-byte single chunk with held == 1 must not bypass tokenization and overshoot cap.
    {
        var rs = ReplyStream.init(.{
            .reading = .text,
            .prompt_opened_think = true,
            .surface_budget = 4,
            .has_tools = true,
        });
        defer rs.deinit(a);
        const out = try collectStream(&rs, a, &tok, &.{ "a", "abcdef" });
        defer a.free(out.reasoning);
        defer a.free(out.content);
        const ids = try tok.encode(a, out.reasoning);
        defer a.free(ids);
        try testing.expect(ids.len <= 4);
        try testing.expectEqualStrings("aabc", out.reasoning);
        try testing.expect(out.exhausts >= 1);
    }

    // 3.2 variant: multi-byte BPE merges past cap bytes still honor exact token budget across lines.
    {
        var bpe_arena = std.heap.ArenaAllocator.init(a);
        defer bpe_arena.deinit();
        var bpe = try tokenizer_mod.byteTokenizerForTests(a, bpe_arena.allocator(), &.{"<|im_end|>"});
        defer tokenizer_mod.deinitTestTokenizer(&bpe);
        try bpe.vocab.put("ab", 300);
        try bpe.id_to_token.put(300, "ab");
        try bpe.merge_ranks.put(.{ .left = "a", .right = "b" }, 0);

        var rs = ReplyStream.init(.{
            .reading = .text,
            .prompt_opened_think = true,
            .surface_budget = 5,
            .has_tools = true,
        });
        defer rs.deinit(a);
        const out = try collectStream(&rs, a, &bpe, &.{ "ab", "ab", "\n", "ab", "ab", "ab" });
        defer a.free(out.reasoning);
        defer a.free(out.content);
        const ids = try bpe.encode(a, out.reasoning);
        defer a.free(ids);
        try testing.expect(ids.len <= 5);
        try testing.expectEqualStrings("abab\nabab", out.reasoning);
        try testing.expect(out.exhausts >= 1);
    }

    // 3.3: stepUngated must count `<`-prefixed non-opener tokens before skipped_think_open flips.
    {
        var rs = ReplyStream.init(.{
            .reading = .text,
            .prompt_opened_think = true,
            .surface_budget = 1,
            .has_tools = false,
        });
        defer rs.deinit(a);
        const out = try collectStream(&rs, a, &tok, &.{ "<", "a", "b", "c", "d", "e", "f" });
        defer a.free(out.reasoning);
        defer a.free(out.content);
        const ids = try tok.encode(a, out.reasoning);
        defer a.free(ids);
        try testing.expect(ids.len <= 1);
        try testing.expectEqualStrings("", out.reasoning);
        try testing.expect(out.exhausts >= 1);
    }

    // 3.3 variants: truncated `<`-prefixed EOS before 7 bytes, and split `<think>` opener.
    {
        var rs = ReplyStream.init(.{
            .reading = .text,
            .prompt_opened_think = true,
            .surface_budget = 1,
            .has_tools = false,
        });
        defer rs.deinit(a);
        const out = try collectStream(&rs, a, &tok, &.{ "<", "a", "b", "c" });
        defer a.free(out.reasoning);
        defer a.free(out.content);
        try testing.expectEqualStrings("", out.reasoning);
        try testing.expect(out.exhausts >= 1);
    }
    {
        var rs = ReplyStream.init(.{
            .reading = .text,
            .prompt_opened_think = true,
            .surface_budget = 1,
            .has_tools = false,
        });
        defer rs.deinit(a);
        const out = try collectStream(&rs, a, &tok, &.{ "<", "t", "h", "i", "n", "k", ">", "a", "b" });
        defer a.free(out.reasoning);
        defer a.free(out.content);
        try testing.expectEqualStrings("a", out.reasoning);
        try testing.expect(out.exhausts >= 1);
    }
}

test "reply_stream: Finding #4 leadingWhitespaceGap preserves exact whitespace slice" {
    const a = testing.allocator;
    const tools = "[{\"type\":\"function\",\"function\":{\"name\":\"get_time\",\"parameters\":{\"type\":\"object\"}}}]";
    for ([_][]const u8{ "\n", "  " }) |gap| {
        var rs = ReplyStream.init(.{
            .reading = .text,
            .prompt_opened_think = false,
            .has_tools = true,
            .tools_json = tools,
        });
        defer rs.deinit(a);
        const chunk2 = try std.mem.concat(a, u8, &.{ gap, "more<tool_call>{\"name\":\"get_time\",\"arguments\":{}}</tool_call>" });
        defer a.free(chunk2);
        const out = try collectStream(&rs, a, null, &.{ "<think>t</think>A", chunk2 });
        defer a.free(out.reasoning);
        defer a.free(out.content);
        const want = try std.mem.concat(a, u8, &.{ "A", gap, "more" });
        defer a.free(want);
        try testing.expectEqualStrings(want, out.content);
    }

    // Preserves both trailing held space from .split_think AND newline flushed before tool call.
    {
        var rs = ReplyStream.init(.{
            .reading = .text,
            .prompt_opened_think = false,
            .enable_thinking = false,
            .has_tools = true,
            .tools_json = tools,
        });
        defer rs.deinit(a);
        const out = try collectStream(&rs, a, null, &.{
            "<think>t</think>A ",
            "\n",
            "more<tool_call>{\"name\":\"get_time\",\"arguments\":{}}</tool_call>",
        });
        defer a.free(out.reasoning);
        defer a.free(out.content);
        try testing.expectEqualStrings("A \nmore", out.content);
    }
}

test "reply_stream: Finding #5 has_tools with constrained_proto does not double-emit" {
    const a = testing.allocator;
    var proto = rp_mod.Protocol{ .closer_atomic = 3 };
    try testing.expect(proto.setCloser("</think>"));
    var rs = ReplyStream.init(.{
        .reading = .text,
        .prompt_opened_think = true,
        .constrained_proto = &proto,
        .has_tools = true,
    });
    defer rs.deinit(a);
    try testing.expect(!rs.gated_stream);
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
    var gs = try rs.settleGated(a, null, null, "stop", null);
    defer gs.deinit(a);
    try testing.expect(gs.settled == null);
    try testing.expectEqual(@as(usize, 0), gs.events.len);
    try testing.expectEqualStrings("{\"x\":1}", content.items);
}

test "reply_stream: Finding #1 enable_thinking=false flushes live and preserves held gap before tool calls" {
    const a = testing.allocator;
    const tools = "[{\"type\":\"function\",\"function\":{\"name\":\"get_time\",\"parameters\":{\"type\":\"object\"}}}]";

    // 1a: plain answer on tools-enabled Chat stream with enable_thinking=false streams live before EOS.
    {
        var rs = ReplyStream.init(.{
            .reading = .text,
            .prompt_opened_think = false,
            .enable_thinking = false,
            .has_tools = true,
            .tools_json = tools,
        });
        defer rs.deinit(a);
        var live1 = std.ArrayList(u8).empty;
        defer live1.deinit(a);
        for (try rs.pushChunk(a, null, "Hello ", false)) |ev| switch (ev) {
            .content_delta => |d| try live1.appendSlice(a, d),
            else => {},
        };
        try testing.expectEqualStrings("Hello", live1.items);

        var live2 = std.ArrayList(u8).empty;
        defer live2.deinit(a);
        for (try rs.pushChunk(a, null, "world", false)) |ev| switch (ev) {
            .content_delta => |d| try live2.appendSlice(a, d),
            else => {},
        };
        try testing.expectEqualStrings(" world", live2.items);

        var gs = try rs.settleGated(a, null, null, "stop", null);
        defer gs.deinit(a);
        try testing.expectEqual(@as(usize, 0), gs.events.len);
    }

    // 1b: live-flush + content.held + buf_preamble_emitted > 0 followed by " more\n<tool_call>..."
    {
        var rs = ReplyStream.init(.{
            .reading = .text,
            .prompt_opened_think = false,
            .enable_thinking = false,
            .has_tools = true,
            .tools_json = tools,
        });
        defer rs.deinit(a);
        var content = std.ArrayList(u8).empty;
        defer content.deinit(a);
        for (try rs.pushChunk(a, null, "Ok ", false)) |ev| switch (ev) {
            .content_delta => |d| try content.appendSlice(a, d),
            else => {},
        };
        try testing.expectEqualStrings("Ok", content.items);
        try testing.expectEqualStrings(" ", rs.content.held.items);
        try testing.expect(rs.buf_preamble_emitted > 0);

        for (try rs.pushChunk(a, null, " more\n<tool_call>\n<function=get_time>\n<parameter=x>\n1\n</parameter>\n</function>\n</tool_call>", false)) |ev| switch (ev) {
            .content_delta => |d| try content.appendSlice(a, d),
            else => {},
        };
        try testing.expectEqualStrings("Ok", content.items);

        var gs = try rs.settleGated(a, null, null, "stop", null);
        defer gs.deinit(a);
        for (gs.events) |ev| switch (ev) {
            .content_delta => |d| try content.appendSlice(a, d),
            else => {},
        };
        try testing.expect(gs.settled != null and gs.settled.?.reply != null);
        try testing.expectEqual(@as(usize, 1), gs.settled.?.reply.?.calls.len);
        try testing.expectEqualStrings("tool_calls", gs.finish_reason);
        try testing.expectEqualStrings("Ok  more", content.items);
    }

    // 1c: .split_think with tail_held_len followed by live-flushed whitespace + non-ws + tool call.
    {
        var rs = ReplyStream.init(.{
            .reading = .text,
            .prompt_opened_think = false,
            .enable_thinking = false,
            .has_tools = true,
            .tools_json = tools,
        });
        defer rs.deinit(a);
        const out = try collectStream(&rs, a, null, &.{
            "<think>t</think>A ",
            " ",
            "x ",
            "more<tool_call>{\"name\":\"get_time\",\"arguments\":{}}</tool_call>",
        });
        defer a.free(out.reasoning);
        defer a.free(out.content);
        try testing.expectEqualStrings("A  x more", out.content);
    }

    // 1d: live-flushed prose (`buf_preamble_emitted > 0`) followed by `<think>plan</think><tool_call>...`
    // flushes via `onKeepalive` without calling `endPart()` before `flushUnstreamedToolPreamble`.
    {
        var rs = ReplyStream.init(.{
            .reading = .text,
            .prompt_opened_think = false,
            .enable_thinking = false,
            .has_tools = true,
            .tools_json = tools,
            .tool_progress_policy = .{ .closed_thought_first = true },
        });
        defer rs.deinit(a);
        var reasoning = std.ArrayList(u8).empty;
        defer reasoning.deinit(a);
        var content = std.ArrayList(u8).empty;
        defer content.deinit(a);
        var closes: usize = 0;

        for (try rs.pushChunk(a, null, "Ok ", false)) |ev| switch (ev) {
            .reasoning_delta => |d| try reasoning.appendSlice(a, d),
            .content_delta => |d| try content.appendSlice(a, d),
            .reasoning_close => closes += 1,
            else => {},
        };
        try testing.expectEqualStrings("Ok", content.items);
        try testing.expect(rs.buf_preamble_emitted > 0);

        for (try rs.pushChunk(a, null, "world<think>plan</think><tool_call>\n<function=get_time>\n<parameter=x>", false)) |ev| switch (ev) {
            .reasoning_delta => |d| try reasoning.appendSlice(a, d),
            .content_delta => |d| try content.appendSlice(a, d),
            .reasoning_close => closes += 1,
            else => {},
        };
        var saw_open = false;
        for (try rs.onKeepalive(a, testing.io, null)) |ev| switch (ev) {
            .reasoning_delta => |d| try reasoning.appendSlice(a, d),
            .content_delta => |d| try content.appendSlice(a, d),
            .reasoning_close => closes += 1,
            .tool_beat => |tb| {
                try testing.expectEqual(tool_progress.Beat.open, tb.beat);
                saw_open = true;
            },
            else => {},
        };
        try testing.expect(saw_open);
        try testing.expect(rs.content.lead);
        try testing.expectEqualStrings("Ok world", content.items);
        try testing.expectEqualStrings("plan", reasoning.items);
        try testing.expectEqual(@as(usize, 1), closes);

        for (try rs.pushChunk(a, null, "\n1\n</parameter>\n</function>\n</tool_call>", false)) |ev| switch (ev) {
            .reasoning_delta => |d| try reasoning.appendSlice(a, d),
            .content_delta => |d| try content.appendSlice(a, d),
            .reasoning_close => closes += 1,
            else => {},
        };
        var gs = try rs.settleGated(a, null, null, "stop", null);
        defer gs.deinit(a);
        for (gs.events) |ev| switch (ev) {
            .reasoning_delta => |d| try reasoning.appendSlice(a, d),
            .content_delta => |d| try content.appendSlice(a, d),
            .reasoning_close => closes += 1,
            else => {},
        };
        try testing.expect(gs.settled != null and gs.settled.?.reply != null);
        try testing.expectEqual(@as(usize, 1), gs.settled.?.reply.?.calls.len);
        try testing.expectEqualStrings("tool_calls", gs.finish_reason);
        try testing.expectEqualStrings("Ok world", content.items);
        try testing.expectEqualStrings("plan", reasoning.items);
        try testing.expectEqual(@as(usize, 1), closes);
    }

    // 1e: `.split_think` with `tail_held_len > 0` followed by `more<think>t2</think><tool_call>...`
    // flushes via `onKeepalive` preserving `"A more"` rather than breaking with `\n\n`.
    {
        var rs = ReplyStream.init(.{
            .reading = .text,
            .prompt_opened_think = false,
            .enable_thinking = false,
            .has_tools = true,
            .tools_json = tools,
            .tool_progress_policy = .{ .closed_thought_first = true },
        });
        defer rs.deinit(a);
        var reasoning = std.ArrayList(u8).empty;
        defer reasoning.deinit(a);
        var content = std.ArrayList(u8).empty;
        defer content.deinit(a);
        var closes: usize = 0;

        for (try rs.pushChunk(a, null, "<think>t1</think>A ", false)) |ev| switch (ev) {
            .reasoning_delta => |d| try reasoning.appendSlice(a, d),
            .content_delta => |d| try content.appendSlice(a, d),
            .reasoning_close => closes += 1,
            else => {},
        };
        try testing.expectEqualStrings("t1", reasoning.items);
        try testing.expectEqualStrings("A", content.items);
        try testing.expect(rs.tail_held_len > 0);

        for (try rs.pushChunk(a, null, "more<think>t2</think><tool_call>\n<function=get_time>\n<parameter=x>", false)) |ev| switch (ev) {
            .reasoning_delta => |d| try reasoning.appendSlice(a, d),
            .content_delta => |d| try content.appendSlice(a, d),
            .reasoning_close => closes += 1,
            else => {},
        };
        var saw_open = false;
        for (try rs.onKeepalive(a, testing.io, null)) |ev| switch (ev) {
            .reasoning_delta => |d| try reasoning.appendSlice(a, d),
            .content_delta => |d| try content.appendSlice(a, d),
            .reasoning_close => closes += 1,
            .tool_beat => |tb| {
                try testing.expectEqual(tool_progress.Beat.open, tb.beat);
                saw_open = true;
            },
            else => {},
        };
        try testing.expect(saw_open);
        try testing.expect(rs.content.lead);
        try testing.expectEqualStrings("A more", content.items);
        try testing.expectEqualStrings("t1\n\nt2", reasoning.items);

        for (try rs.pushChunk(a, null, "\n1\n</parameter>\n</function>\n</tool_call>", false)) |ev| switch (ev) {
            .reasoning_delta => |d| try reasoning.appendSlice(a, d),
            .content_delta => |d| try content.appendSlice(a, d),
            .reasoning_close => closes += 1,
            else => {},
        };
        var gs = try rs.settleGated(a, null, null, "stop", null);
        defer gs.deinit(a);
        for (gs.events) |ev| switch (ev) {
            .reasoning_delta => |d| try reasoning.appendSlice(a, d),
            .content_delta => |d| try content.appendSlice(a, d),
            .reasoning_close => closes += 1,
            else => {},
        };
        try testing.expect(gs.settled != null and gs.settled.?.reply != null);
        try testing.expectEqual(@as(usize, 1), gs.settled.?.reply.?.calls.len);
        try testing.expectEqualStrings("A more", content.items);
        try testing.expectEqualStrings("t1\n\nt2", reasoning.items);
        try testing.expectEqual(@as(usize, 2), closes);
    }

    // 1f-1h: `.split_think` with `tail_held_len > 0` followed by an orphan closer (`</think>`) before a
    // reopened thought + tool call preserves pre-thought prose, resets `content.lead` only when no post-thought
    // prose follows, and settles cleanly across both tool-call and `repetition_loop` endings.
    const OrphanCloserCase = struct {
        mid: []const u8,
        tail: []const u8,
        settle_finish: []const u8,
        settle_details: ?[]const u8,
        expect_lead: bool,
        expect_call: bool,
        want_content: []const u8,
        want_reasoning: []const u8,
    };
    for ([_]OrphanCloserCase{
        .{
            .mid = "more</think><think>t2</think><tool_call>\n<function=get_time>\n<parameter=x>",
            .tail = "\n1\n</parameter>\n</function>\n</tool_call>",
            .settle_finish = "stop",
            .settle_details = null,
            .expect_lead = true,
            .expect_call = true,
            .want_content = "A more",
            .want_reasoning = "t1\n\nt2",
        },
        .{
            .mid = "more</think><think>t2</think>post<tool_call>\n<function=get_time>\n<parameter=x>",
            .tail = "\n1\n</parameter>\n</function>\n</tool_call>",
            .settle_finish = "stop",
            .settle_details = null,
            .expect_lead = false,
            .expect_call = true,
            .want_content = "A more\npost",
            .want_reasoning = "t1\n\nt2",
        },
        .{
            .mid = "more</think><think>t2</think><tool_call>\n<function=get_time>\n<parameter=x>",
            .tail = "\n1",
            .settle_finish = "length",
            .settle_details = "repetition_loop",
            .expect_lead = true,
            .expect_call = false,
            .want_content = "A more",
            .want_reasoning = "t1\n\nt2",
        },
    }) |tc| {
        var rs = ReplyStream.init(.{
            .reading = .text,
            .prompt_opened_think = false,
            .enable_thinking = false,
            .has_tools = true,
            .tools_json = tools,
            .tool_progress_policy = .{ .closed_thought_first = true },
        });
        defer rs.deinit(a);
        var reasoning = std.ArrayList(u8).empty;
        defer reasoning.deinit(a);
        var content = std.ArrayList(u8).empty;
        defer content.deinit(a);
        var closes: usize = 0;

        for (try rs.pushChunk(a, null, "<think>t1</think>A ", false)) |ev| switch (ev) {
            .reasoning_delta => |d| try reasoning.appendSlice(a, d),
            .content_delta => |d| try content.appendSlice(a, d),
            .reasoning_close => closes += 1,
            else => {},
        };
        try testing.expect(rs.tail_held_len > 0);

        for (try rs.pushChunk(a, null, tc.mid, false)) |ev| switch (ev) {
            .reasoning_delta => |d| try reasoning.appendSlice(a, d),
            .content_delta => |d| try content.appendSlice(a, d),
            .reasoning_close => closes += 1,
            else => {},
        };
        var saw_open = false;
        for (try rs.onKeepalive(a, testing.io, null)) |ev| switch (ev) {
            .reasoning_delta => |d| try reasoning.appendSlice(a, d),
            .content_delta => |d| try content.appendSlice(a, d),
            .reasoning_close => closes += 1,
            .tool_beat => |tb| {
                try testing.expectEqual(tool_progress.Beat.open, tb.beat);
                saw_open = true;
            },
            else => {},
        };
        try testing.expect(saw_open);
        try testing.expectEqual(tc.expect_lead, rs.content.lead);
        try testing.expectEqualStrings(tc.want_content, content.items);
        try testing.expectEqualStrings(tc.want_reasoning, reasoning.items);

        for (try rs.pushChunk(a, null, tc.tail, false)) |ev| switch (ev) {
            .reasoning_delta => |d| try reasoning.appendSlice(a, d),
            .content_delta => |d| try content.appendSlice(a, d),
            .reasoning_close => closes += 1,
            else => {},
        };
        var gs = try rs.settleGated(a, null, null, tc.settle_finish, tc.settle_details);
        defer gs.deinit(a);
        for (gs.events) |ev| switch (ev) {
            .reasoning_delta => |d| try reasoning.appendSlice(a, d),
            .content_delta => |d| try content.appendSlice(a, d),
            .reasoning_close => closes += 1,
            else => {},
        };
        if (tc.expect_call) {
            try testing.expect(gs.settled != null and gs.settled.?.reply != null);
            try testing.expectEqual(@as(usize, 1), gs.settled.?.reply.?.calls.len);
            try testing.expectEqualStrings("tool_calls", gs.finish_reason);
        } else {
            try testing.expect(gs.settled != null and gs.settled.?.reply == null);
            try testing.expectEqualStrings(tc.settle_finish, gs.finish_reason);
        }
        try testing.expectEqualStrings(tc.want_content, content.items);
        try testing.expectEqualStrings(tc.want_reasoning, reasoning.items);
        try testing.expectEqual(@as(usize, 2), closes);
    }
}

test "reply_stream: settleGated preserves held whitespace across tool preamble without onKeepalive" {
    const a = testing.allocator;
    const tools = "[{\"type\":\"function\",\"function\":{\"name\":\"get_time\",\"parameters\":{\"type\":\"object\"}}}]";

    // Case 1: live-flushed prose ("Ok ") + buffered "world<think>plan</think><tool_call>..." settled without keepalive.
    {
        var rs = ReplyStream.init(.{
            .reading = .text,
            .prompt_opened_think = false,
            .enable_thinking = false,
            .has_tools = true,
            .tools_json = tools,
        });
        defer rs.deinit(a);
        const out = try collectStream(&rs, a, null, &.{
            "Ok ",
            "world<think>plan</think><tool_call>\n<function=get_time>\n<parameter=x>\n1\n</parameter>\n</function>\n</tool_call>",
        });
        defer a.free(out.reasoning);
        defer a.free(out.content);
        try testing.expectEqualStrings("Ok world", out.content);
        try testing.expectEqualStrings("plan", out.reasoning);
    }

    // Case 2: .split_think with tail_held_len > 0 + "more</think><think>t2</think>post<tool_call>..." without keepalive.
    {
        var rs = ReplyStream.init(.{
            .reading = .text,
            .prompt_opened_think = false,
            .enable_thinking = false,
            .has_tools = true,
            .tools_json = tools,
        });
        defer rs.deinit(a);
        const out = try collectStream(&rs, a, null, &.{
            "<think>t1</think>A ",
            "more</think><think>t2</think>post<tool_call>\n<function=get_time>\n<parameter=x>\n1\n</parameter>\n</function>\n</tool_call>",
        });
        defer a.free(out.reasoning);
        defer a.free(out.content);
        try testing.expectEqualStrings("A more\npost", out.content);
        try testing.expectEqualStrings("t1\n\nt2", out.reasoning);
    }

    // Case 3: .split_think with tail_held_len > 0 + "<think>t2</think>post<tool_call>..." (no pre-thought prose) still joins with "\n".
    {
        var rs = ReplyStream.init(.{
            .reading = .text,
            .prompt_opened_think = false,
            .enable_thinking = false,
            .has_tools = true,
            .tools_json = tools,
        });
        defer rs.deinit(a);
        const out = try collectStream(&rs, a, null, &.{
            "<think>t1</think>A ",
            "<think>t2</think>post<tool_call>\n<function=get_time>\n<parameter=x>\n1\n</parameter>\n</function>\n</tool_call>",
        });
        defer a.free(out.reasoning);
        defer a.free(out.content);
        try testing.expectEqualStrings("A\npost", out.content);
        try testing.expectEqualStrings("t1\n\nt2", out.reasoning);
    }
}

test "reply_stream: settleGated suppresses held whitespace when leaked tool markup is trimmed" {
    const a = testing.allocator;
    const tools = "[{\"type\":\"function\",\"function\":{\"name\":\"get_time\",\"parameters\":{\"type\":\"object\"}}}]";
    var rs = ReplyStream.init(.{
        .reading = .text,
        .prompt_opened_think = false,
        .enable_thinking = false,
        .has_tools = true,
        .tools_json = tools,
    });
    defer rs.deinit(a);
    const out = try collectStream(&rs, a, null, &.{
        "Ok ",
        " <tool_call>{\"name\":\"get_time\",\"arguments\":{}",
    });
    defer a.free(out.reasoning);
    defer a.free(out.content);
    try testing.expectEqualStrings("Ok", out.content);
}

test "reply_stream: exact surface_budget hit in keepalive flush does not double-close on later thought" {
    const a = testing.allocator;
    const tools = "[{\"type\":\"function\",\"function\":{\"name\":\"get_time\",\"parameters\":{\"type\":\"object\"}}}]";
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    var tok = try tokenizer_mod.byteTokenizerForTests(a, arena_state.allocator(), &.{"<|im_end|>"});
    defer tokenizer_mod.deinitTestTokenizer(&tok);

    var rs = ReplyStream.init(.{
        .reading = .text,
        .prompt_opened_think = false,
        .surface_budget = 4,
        .has_tools = true,
        .tools_json = tools,
        .tool_progress_policy = .{ .closed_thought_first = true },
    });
    defer rs.deinit(a);

    var reasoning = std.ArrayList(u8).empty;
    defer reasoning.deinit(a);
    var closes: usize = 0;
    var exhausts: usize = 0;

    _ = try rs.pushChunk(a, &tok, "<think>plan</think>\n<tool_call>\n<function=get_time>\n<parameter=x>", false);
    for (try rs.onKeepalive(a, testing.io, &tok)) |ev| switch (ev) {
        .reasoning_delta => |d| try reasoning.appendSlice(a, d),
        .reasoning_close => closes += 1,
        .budget_exhausted => exhausts += 1,
        else => {},
    };
    _ = try rs.pushChunk(a, &tok, "\n1\n</parameter>\n</function>\n</tool_call>\n<think>more</think>\n<tool_call>\n<function=get_time>\n<parameter=x>\n2\n</parameter>\n</function>\n</tool_call>", false);
    var gs = try rs.settleGated(a, &tok, null, "stop", null);
    defer gs.deinit(a);
    for (gs.events) |ev| switch (ev) {
        .reasoning_delta => |d| try reasoning.appendSlice(a, d),
        .reasoning_close => closes += 1,
        .budget_exhausted => exhausts += 1,
        else => {},
    };
    try testing.expectEqualStrings("plan", reasoning.items);
    try testing.expectEqual(@as(usize, 1), closes);
    try testing.expectEqual(@as(usize, 1), exhausts);
}

test "reply_stream: settleGated preserves held whitespace after stripping leading orphan closer before unclosed thought and tool call" {
    const a = testing.allocator;
    const tools = "[{\"type\":\"function\",\"function\":{\"name\":\"get_time\",\"parameters\":{\"type\":\"object\"}}}]";
    var rs = ReplyStream.init(.{
        .reading = .text,
        .prompt_opened_think = false,
        .enable_thinking = false,
        .has_tools = true,
        .tools_json = tools,
    });
    defer rs.deinit(a);
    const out = try collectStream(&rs, a, null, &.{
        "<think>t1</think>A ",
        "</think>more<think>t2<tool_call>\n<function=get_time>\n<parameter=x>\n1\n</parameter>\n</function>\n</tool_call>",
    });
    defer a.free(out.reasoning);
    defer a.free(out.content);
    try testing.expectEqualStrings("A more", out.content);
    try testing.expectEqualStrings("t1\n\nt2", out.reasoning);
}

test "reply_stream Rule 3 (M-54): reversed-key 10 KiB bare JSON buffers cleanly and settleGated never double-emits flushed prose" {
    const a = testing.allocator;
    const tools =
        \\[{"type":"function","function":{"name":"write_file","parameters":{"type":"object","properties":{"content":{"type":"string"}},"required":["content"]}}},
        \\ {"type":"function","function":{"name":"Bash","parameters":{"type":"object","properties":{"command":{"type":"string"}},"required":["command"]}}}]
    ;

    // 1. 10 KiB reversed-key bare JSON (`{"arguments":...,"name":"write_file"}`) never flushes as prose and settles as a tool call.
    {
        const payload = try a.alloc(u8, 10 * 1024);
        defer a.free(payload);
        @memset(payload, 'k');
        const full = try std.fmt.allocPrint(a, "{{\"arguments\":{{\"content\":\"{s}\"}},\"name\":\"write_file\"}}", .{payload});
        defer a.free(full);

        var rs = ReplyStream.init(.{
            .reading = .text,
            .prompt_opened_think = false,
            .enable_thinking = false,
            .has_tools = true,
            .tools_json = tools,
        });
        defer rs.deinit(a);

        var streamed_content: std.ArrayList(u8) = .empty;
        defer streamed_content.deinit(a);
        var off: usize = 0;
        while (off < full.len) {
            const end = @min(off + 257, full.len);
            for (try rs.pushChunk(a, null, full[off..end], false)) |ev| switch (ev) {
                .content_delta => |d| try streamed_content.appendSlice(a, d),
                else => {},
            };
            off = end;
        }
        try testing.expectEqualStrings("", streamed_content.items);
        var gs = try rs.settleGated(a, null, null, "stop", null);
        defer gs.deinit(a);
        const tool_reply = gs.settled.?.reply orelse return error.TestUnexpectedResult;
        try testing.expectEqual(@as(usize, 1), tool_reply.calls.len);
        try testing.expectEqualStrings("write_file", tool_reply.calls[0].name);
        try testing.expectEqualStrings("tool_calls", gs.finish_reason);
    }

    // 2. Leading bare-args JSON (`{"command":"ls"}`) without a `"name"` key is NOT inferred as a tool call;
    //    streaming and batch settlement both keep it as visible content.
    {
        var rs = ReplyStream.init(.{
            .reading = .text,
            .prompt_opened_think = false,
            .enable_thinking = false,
            .has_tools = true,
            .tools_json = tools,
        });
        defer rs.deinit(a);

        var streamed_content: std.ArrayList(u8) = .empty;
        defer streamed_content.deinit(a);
        for ([_][]const u8{ "{", "\"command\":", "\"ls\"", "}" }) |tok| {
            for (try rs.pushChunk(a, null, tok, false)) |ev| switch (ev) {
                .content_delta => |d| try streamed_content.appendSlice(a, d),
                else => {},
            };
        }
        var gs = try rs.settleGated(a, null, null, "stop", null);
        defer gs.deinit(a);
        for (gs.events) |ev| switch (ev) {
            .content_delta => |d| try streamed_content.appendSlice(a, d),
            else => {},
        };
        try testing.expect(gs.settled.?.reply == null);
        try testing.expectEqualStrings("stop", gs.finish_reason);
        try testing.expectEqualStrings("{\"command\":\"ls\"}", streamed_content.items);
    }

    // 3. Defense-in-depth anti-double-emit lock: when earlier prose `{x}` caused `ToolHoldScan` to flush
    //    both the prose and a later bare-JSON call (`bareJsonCallStart < text_delivered`), `settleGated`
    //    MUST discard `settled.reply` so already-flushed bytes never retroactively re-emit as a tool call.
    {
        var rs = ReplyStream.init(.{
            .reading = .text,
            .prompt_opened_think = false,
            .enable_thinking = false,
            .has_tools = true,
            .tools_json = tools,
        });
        defer rs.deinit(a);

        var streamed_content: std.ArrayList(u8) = .empty;
        defer streamed_content.deinit(a);
        for ([_][]const u8{ "Note {x}.\n", "{\"name\":\"Bash\",\"arguments\":{\"command\":\"ls\"}}" }) |tok| {
            for (try rs.pushChunk(a, null, tok, false)) |ev| switch (ev) {
                .content_delta => |d| try streamed_content.appendSlice(a, d),
                else => {},
            };
        }
        try testing.expect(rs.text_delivered > 0);
        var gs = try rs.settleGated(a, null, null, "stop", null);
        defer gs.deinit(a);
        for (gs.events) |ev| switch (ev) {
            .content_delta => |d| try streamed_content.appendSlice(a, d),
            else => {},
        };
        try testing.expect(gs.settled.?.reply == null);
        try testing.expectEqualStrings("stop", gs.finish_reason);
        try testing.expectEqualStrings("Note {x}.\n{\"name\":\"Bash\",\"arguments\":{\"command\":\"ls\"}}", streamed_content.items);
    }
}

test "reply_stream Issue #391: backticked unfinished tool/DSML mentions stream live without dropping content or reasoning" {
    const a = testing.allocator;
    const tk_close = reply_tags.Reading.dsml.close();

    const SplitCase = struct {
        chunks: []const []const u8,
        want: []const u8,
    };
    const cases = [_]SplitCase{
        .{ .chunks = &.{ "A ", "`", "<tool_call>", "`", " B 끝." }, .want = "A `<tool_call>` B 끝." },
        .{ .chunks = &.{ "A `", "<tool_call", ">` B 끝." }, .want = "A `<tool_call>` B 끝." },
        .{ .chunks = &.{ "A ", "`", "<tool_call|>", "`", " B 끝." }, .want = "A `<tool_call|>` B 끝." },
        .{ .chunks = &.{ "A `", "<", "｜DSML｜", "` B 끝." }, .want = "A `<｜DSML｜` B 끝." },
        .{ .chunks = &.{ "A ", "`", "</", "｜DSML｜", "`", " B 끝." }, .want = "A `</｜DSML｜` B 끝." },
    };

    for (cases) |c| {
        // 1. reasoning_effort = "off" (ungated content stream, DeepSeek-V4.1 Reading.dsml).
        {
            var rs = ReplyStream.init(.{
                .reading = .dsml,
                .prompt_opened_think = false,
                .enable_thinking = false,
                .has_tools = false,
            });
            defer rs.deinit(a);
            const out = try collectStream(&rs, a, null, c.chunks);
            defer a.free(out.reasoning);
            defer a.free(out.content);
            try testing.expectEqualStrings("", out.reasoning);
            try testing.expectEqualStrings(c.want, out.content);
        }

        // 2. reasoning_effort = "low" with open thought hitting max_tokens (no </think>):
        //    must stream reasoning LIVE after the closing backtick (not stall until drainTail).
        {
            var rs = ReplyStream.init(.{
                .reading = .dsml,
                .prompt_opened_think = true,
                .enable_thinking = true,
                .has_tools = false,
            });
            defer rs.deinit(a);
            var live_reasoning = std.ArrayList(u8).empty;
            defer live_reasoning.deinit(a);
            for (c.chunks) |ch| {
                for (try rs.pushChunk(a, null, ch, false)) |ev| switch (ev) {
                    .reasoning_delta => |d| try live_reasoning.appendSlice(a, d),
                    else => {},
                };
            }
            // The closing backtick + " B 끝." already settled live before drainTail.
            try testing.expectEqualStrings(c.want, live_reasoning.items);
            for (try rs.drainTail(a, null)) |ev| switch (ev) {
                .reasoning_delta => |d| try live_reasoning.appendSlice(a, d),
                else => {},
            };
            try testing.expectEqualStrings(c.want, live_reasoning.items);
        }

        // 3. reasoning_effort = "low" with closed thought followed by the same mention in content.
        {
            var rs = ReplyStream.init(.{
                .reading = .dsml,
                .prompt_opened_think = true,
                .enable_thinking = true,
                .has_tools = false,
            });
            defer rs.deinit(a);
            var all_chunks = std.ArrayList([]const u8).empty;
            defer all_chunks.deinit(a);
            try all_chunks.appendSlice(a, c.chunks);
            try all_chunks.append(a, tk_close);
            try all_chunks.appendSlice(a, c.chunks);
            const out = try collectStream(&rs, a, null, all_chunks.items);
            defer a.free(out.reasoning);
            defer a.free(out.content);
            try testing.expectEqualStrings(c.want, out.reasoning);
            try testing.expectEqualStrings(c.want, out.content);
            try testing.expectEqual(@as(usize, 1), out.closes);
        }

        // 4. Gated stream (has_tools = true, tools declared, no call parses): opening backtick flushed
        //    before `<tool_call>` / `<｜DSML｜` triggers ToolHoldScan; settleGated must preserve full line.
        {
            const tools = "[{\"type\":\"function\",\"function\":{\"name\":\"noop\",\"parameters\":{\"type\":\"object\"}}}]";
            var rs = ReplyStream.init(.{
                .reading = .dsml,
                .prompt_opened_think = false,
                .enable_thinking = false,
                .has_tools = true,
                .tools_json = tools,
            });
            defer rs.deinit(a);
            const out = try collectStream(&rs, a, null, c.chunks);
            defer a.free(out.reasoning);
            defer a.free(out.content);
            try testing.expectEqualStrings("", out.reasoning);
            try testing.expectEqualStrings(c.want, out.content);
        }
    }

    // 5. Unpaired backtick in ungated content and open thought still cuts at `<tool_call>` identically to non-stream.
    {
        var rs_content = ReplyStream.init(.{
            .reading = .dsml,
            .prompt_opened_think = false,
            .enable_thinking = false,
            .has_tools = false,
        });
        defer rs_content.deinit(a);
        const out_c = try collectStream(&rs_content, a, null, &.{ "A ", "`", "<tool_call>", "{\"name\":\"foo\",\"arguments\":{}}" });
        defer a.free(out_c.reasoning);
        defer a.free(out_c.content);
        try testing.expectEqualStrings("A `", out_c.content);

        var rs_thought = ReplyStream.init(.{
            .reading = .dsml,
            .prompt_opened_think = true,
            .enable_thinking = true,
            .has_tools = false,
        });
        defer rs_thought.deinit(a);
        const out_t = try collectStream(&rs_thought, a, null, &.{ "A ", "`", "<tool_call>", "{\"name\":\"foo\",\"arguments\":{}}" });
        defer a.free(out_t.reasoning);
        defer a.free(out_t.content);
        try testing.expectEqualStrings("A `", out_t.reasoning);
    }
}

test "R5C-08: settleGated must return settled.finish_reason (stop/tool_calls) when stop_matched coincides with length limit" {
    const a = testing.allocator;
    const tools = "[{\"type\":\"function\",\"function\":{\"name\":\"get_time\",\"parameters\":{\"type\":\"object\",\"properties\":{}}}}]";

    // Case 1: Stop sequence matched on the exact last token (`finish_reason = "length"`, `stop_matched != null`) with a tool call.
    // Non-streaming `reply.settle` returns `finish_reason = "stop"` -> `toolCallFinishReason("stop") = "tool_calls"`.
    // Streaming `settleGated` must agree and report `"tool_calls"`, not `"length"`.
    {
        const raw = "<tool_call>{\"name\":\"get_time\",\"arguments\":{}}</tool_call>STOP";
        const non_stream = try reply_mod.settle(a, .{
            .text = raw,
            .source = .whole,
            .finish_reason = "length",
            .finish_details = null,
        }, .{
            .reading = .text,
            .stops = &.{"STOP"},
            .normalize = true,
            .has_tools = true,
            .tools_json = tools,
            .allow_parallel = true,
            .dialect = null,
            .opens_think = false,
        });
        defer non_stream.deinit(a);
        try testing.expectEqualStrings("stop", non_stream.finish_reason);
        try testing.expectEqualStrings("tool_calls", reply_mod.toolCallFinishReason(non_stream.finish_reason));

        var rs = ReplyStream.init(.{
            .reading = .text,
            .prompt_opened_think = false,
            .enable_thinking = false,
            .has_tools = true,
            .tools_json = tools,
            .stop_sequences = &.{"STOP"},
        });
        defer rs.deinit(a);
        _ = try rs.pushChunk(a, null, "<tool_call>{\"name\":\"get_time\",\"arguments\":{}}</tool_call>", false);
        _ = try rs.drainTail(a, null);
        var settled = try rs.settleGated(a, null, "STOP", "length", null);
        defer settled.deinit(a);
        try testing.expectEqualStrings("tool_calls", settled.finish_reason);
    }

    // Case 2: Plain text (no tool calls) where stop sequence matched on the exact last token (`finish_reason = "length"`).
    {
        var rs = ReplyStream.init(.{
            .reading = .text,
            .prompt_opened_think = false,
            .enable_thinking = false,
            .has_tools = true,
            .tools_json = tools,
            .stop_sequences = &.{"STOP"},
        });
        defer rs.deinit(a);
        _ = try rs.pushChunk(a, null, "Done.", false);
        _ = try rs.drainTail(a, null);
        var settled = try rs.settleGated(a, null, "STOP", "length", null);
        defer settled.deinit(a);
        try testing.expectEqualStrings("stop", settled.finish_reason);
    }
}

test "reply_stream: onKeepalive opens once with flushed thought+preamble and then ticks" {
    const a = testing.allocator;
    const tools =
        \\[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"},"notes":{"type":"string"}},"required":["city"]}}}]
    ;
    const raw =
        "<think>Check weather.</think>\nLet me check.\n" ++
        "<tool_call>\n<function=get_weather>\n<parameter=city>\nTokyo\n</parameter>\n<parameter=notes>\nstill writing";

    // With closed_thought_first = false, closed thought blocks opening.
    {
        var rs = ReplyStream.init(.{
            .reading = .text,
            .prompt_opened_think = false,
            .enable_thinking = true,
            .has_tools = true,
            .live_tool_gate = false,
            .tools_json = tools,
            .dialect = .function_tag,
            .tool_progress_policy = .{ .closed_thought_first = false },
        });
        defer rs.deinit(a);
        _ = try rs.pushChunk(a, null, raw, false);
        const evs = try rs.onKeepalive(a, testing.io, null);
        try testing.expectEqual(@as(usize, 0), evs.len);
        try testing.expect(rs.tool_stream.opened == null);
    }

    // With closed_thought_first = true, first keepalive flushes thought + preamble then opens; second only ticks.
    {
        var rs = ReplyStream.init(.{
            .reading = .text,
            .prompt_opened_think = false,
            .enable_thinking = true,
            .has_tools = true,
            .live_tool_gate = false,
            .tools_json = tools,
            .dialect = .function_tag,
            .tool_progress_policy = .{ .closed_thought_first = true },
        });
        defer rs.deinit(a);
        _ = try rs.pushChunk(a, null, raw, false);

        var saw_reasoning = false;
        var saw_close = false;
        var saw_content = false;
        var saw_open = false;
        for (try rs.onKeepalive(a, testing.io, null)) |ev| switch (ev) {
            .reasoning_delta => |r| {
                try testing.expectEqualStrings("Check weather.", r);
                saw_reasoning = true;
            },
            .reasoning_close => saw_close = true,
            .content_delta => |c| {
                try testing.expectEqualStrings("Let me check.", c);
                saw_content = true;
            },
            .tool_beat => |tb| {
                try testing.expectEqual(tool_progress.Beat.open, tb.beat);
                try testing.expectEqualStrings("get_weather", tb.opened.name);
                saw_open = true;
            },
            .budget_exhausted => return error.UnexpectedBudgetExhausted,
        };
        try testing.expect(saw_reasoning and saw_close and saw_content and saw_open);

        const tick_evs = try rs.onKeepalive(a, testing.io, null);
        try testing.expectEqual(@as(usize, 1), tick_evs.len);
        try testing.expect(tick_evs[0] == .tool_beat);
        try testing.expectEqual(tool_progress.Beat.tick, tick_evs[0].tool_beat.beat);
    }
}

test "reply_stream: H1 incremental surface_budget matches full-buffer unstreamedBudgetedReasoning bit-for-bit" {
    const a = testing.allocator;

    const Check = struct {
        fn run(allocator: std.mem.Allocator, tok: *const Tokenizer, full_text: []const u8, chunk_size: usize, cap: i32) !void {
            var chunks = std.ArrayList([]const u8).empty;
            defer chunks.deinit(allocator);
            var pos: usize = 0;
            while (pos < full_text.len) {
                const end = @min(pos + chunk_size, full_text.len);
                try chunks.append(allocator, full_text[pos..end]);
                pos = end;
            }
            var rs = ReplyStream.init(.{
                .reading = .text,
                .prompt_opened_think = true,
                .enable_thinking = true,
                .surface_budget = cap,
                .has_tools = true,
            });
            defer rs.deinit(allocator);
            const out = try collectStream(&rs, allocator, tok, chunks.items);
            defer allocator.free(out.reasoning);
            defer allocator.free(out.content);

            const got_bare = try reply_tags.withoutLead(allocator, out.reasoning);
            defer if (got_bare) |b| allocator.free(b);
            const got_clean = got_bare orelse out.reasoning;

            // Exact streaming differential oracle: runs full-buffer `unstreamedBudgetedReasoning`
            // on every chunk (the pre-H1 ground truth, without incremental floor caching).
            var ref_buf = std.ArrayList(u8).empty;
            defer ref_buf.deinit(allocator);
            var ref_out = std.ArrayList(u8).empty;
            defer ref_out.deinit(allocator);
            var ref_streamed: usize = 0;
            var ref_exhausted = false;
            const cap_u: usize = @intCast(cap);
            for (chunks.items) |ch| {
                try ref_buf.appendSlice(allocator, ch);
                if (ref_exhausted) continue;
                if (cap == 0) {
                    ref_exhausted = true;
                    continue;
                }
                if (ref_buf.items.len < cap_u) {
                    try ref_out.appendSlice(allocator, ref_buf.items[ref_streamed..]);
                    ref_streamed = ref_buf.items.len;
                    continue;
                }
                const tail = try think_tags.unstreamedBudgetedReasoning(allocator, tok, ref_buf.items, ref_streamed, cap);
                defer if (tail.capped.owned) allocator.free(tail.capped.text);
                if (tail.rest) |r| try ref_out.appendSlice(allocator, r);
                ref_streamed = ref_buf.items.len;
                if (tail.capped.truncated or tail.capped.total_tokens >= cap_u) {
                    ref_exhausted = true;
                }
            }
            if (!ref_exhausted and ref_buf.items.len > ref_streamed) {
                const tail = try think_tags.unstreamedBudgetedReasoning(allocator, tok, ref_buf.items, ref_streamed, cap);
                defer if (tail.capped.owned) allocator.free(tail.capped.text);
                if (tail.rest) |r| try ref_out.appendSlice(allocator, r);
                if (tail.capped.truncated) ref_exhausted = true;
            }
            const ref_bare = try reply_tags.withoutLead(allocator, ref_out.items);
            defer if (ref_bare) |b| allocator.free(b);
            const ref_clean = ref_bare orelse ref_out.items;

            try testing.expectEqualStrings(ref_clean, got_clean);
            try testing.expectEqual(ref_exhausted, out.exhausts >= 1);
            const got_ids = try tok.encode(allocator, got_clean);
            defer allocator.free(got_ids);
            try testing.expect(got_ids.len <= cap_u);
        }
    };

    // 1. BPE tokenizer with multi-byte merges across bulleted, indented, blank-ws, UTF-8/CJK, single-paragraph, and tag_lead inputs.
    {
        var arena = std.heap.ArenaAllocator.init(a);
        defer arena.deinit();
        var bpe = try tokenizer_mod.byteTokenizerForTests(a, arena.allocator(), &.{"<|im_end|>"});
        defer tokenizer_mod.deinitTestTokenizer(&bpe);
        const merges = [_][2][]const u8{
            .{ "s", "t" },
            .{ "e", "p" },
            .{ "st", "ep" },
            .{ "i", "t" },
            .{ "e", "m" },
            .{ "it", "em" },
            .{ "a", "b" },
            .{ "c", "d" },
            .{ "ab", "cd" },
        };
        for (merges, 0..) |m, idx| {
            const joined = try std.mem.concat(arena.allocator(), u8, &.{ m[0], m[1] });
            const id: u32 = @intCast(300 + idx);
            try bpe.vocab.put(joined, id);
            try bpe.id_to_token.put(id, joined);
            try bpe.merge_ranks.put(.{ .left = m[0], .right = m[1] }, @intCast(idx));
        }

        const bulleted =
            "- step 01: check item abcd\n" ++
            "- step 02: check item abcd\n" ++
            "* step 03: verify item abcd\n" ++
            "- step 04: verify item abcd\n" ++
            "- step 05: final item abcd\n";
        const indented_and_blank =
            "plan:\n" ++
            "  - step item one\n" ++
            "   \n" ++
            "\t* step item two\n" ++
            "    abcd step item three\n" ++
            "  \n" ++
            "  - step item four\n";
        const utf8_cjk =
            "思考step第一行\n" ++
            "思考item第二行\n" ++
            "\u{3000}缩进step行\n" ++
            "思考abcd第三行\n" ++
            "思考item第四行\n";
        const single_paragraph =
            "step item abcd step item abcd step item abcd step item abcd step item abcd step item abcd";
        const with_tag_lead = (try reply_tags.tokenOpenersAsText(
            a,
            "- step 01: check item\n<tool_call>literal step item\n- step 02: check abcd item\n",
        )).?;
        defer a.free(with_tag_lead);

        for ([_][]const u8{ bulleted, indented_and_blank, single_paragraph, with_tag_lead }) |sample| {
            for ([_]usize{ 1, 4, 13 }) |cs| {
                for ([_]i32{ 0, 1, 12, 32, 64, 256 }) |cap| {
                    try Check.run(a, &bpe, sample, cs, cap);
                }
            }
        }
        // UTF-8 CJK chunks aligned on 3-byte codepoints (matching runtime utf8_carry).
        for ([_]usize{ 3, 6 }) |cs| {
            for ([_]i32{ 8, 24, 48, 256 }) |cap| {
                try Check.run(a, &bpe, utf8_cjk, cs, cap);
            }
        }
    }

    // 2. Adversarial tokenizer with newline- and space-containing special tokens must disable unsafe splits and keep exact parity.
    {
        var arena = std.heap.ArenaAllocator.init(a);
        defer arena.deinit();
        var sp_tok = try tokenizer_mod.byteTokenizerForTests(a, arena.allocator(), &.{ "<|im_end|>", "\n<|nl|>", " <|sp|>" });
        defer tokenizer_mod.deinitTestTokenizer(&sp_tok);
        const text = "alpha <|sp|> beta\n<|nl|>gamma <|sp|> delta\n<|nl|>epsilon";
        for ([_]usize{ 2, 5 }) |cs| {
            for ([_]i32{ 5, 12, 24, 64 }) |cap| {
                try Check.run(a, &sp_tok, text, cs, cap);
            }
        }
    }
}

test "bracket call token: live tool calls stream only the preamble" {
    const a = testing.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    var tok = try tokenizer_mod.byteTokenizerForTests(a, arena.allocator(), &.{
        "[THINK]", "[/THINK]", "[TOOL_CALLS]", "[CALL_ID]", "[ARGS]",
    });
    defer tokenizer_mod.deinitTestTokenizer(&tok);

    const reading = reply_tags.readingOf(&tok);
    try testing.expectEqual(reply_tags.Reading.call_token, reading);

    const ids = try tok.encode(a, "[THINK]plan[/THINK]Checking.[TOOL_CALLS]find[CALL_ID]abc[ARGS]{\"q\":\"hi\"}");
    defer a.free(ids);

    const tools_json =
        \\[{"type":"function","function":{"name":"find","parameters":{"type":"object"}}}]
    ;

    var rs = ReplyStream.init(.{
        .reading = reading,
        .prompt_opened_think = false,
        .enable_thinking = true,
        .has_tools = true,
        .live_tool_gate = true,
        .tools_json = tools_json,
        .allow_parallel_tools = true,
        .dialect = .mistral,
    });
    defer rs.deinit(a);

    var dec: reply_tags.ReplyDecoder = .{ .reading = reading };
    var tok_buf: std.ArrayList(u8) = .empty;
    defer tok_buf.deinit(a);
    var streamed_content: std.ArrayList(u8) = .empty;
    defer streamed_content.deinit(a);

    for (ids) |id| {
        const piece = try dec.decodeInto(a, &tok, id, &tok_buf);
        const evs = try rs.pushChunk(a, &tok, piece, false);
        for (evs) |ev| switch (ev) {
            .content_delta => |s| try streamed_content.appendSlice(a, s),
            else => {},
        };
    }
    var g = try rs.settleGated(a, &tok, null, "stop", null);
    defer g.deinit(a);
    for (g.events) |ev| switch (ev) {
        .content_delta => |s| try streamed_content.appendSlice(a, s),
        else => {},
    };

    try testing.expectEqualStrings("Checking.", streamed_content.items);
}

test "bracket call token: thought tags inside tool arguments stay in the call" {
    const a = testing.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    var tok = try tokenizer_mod.byteTokenizerForTests(a, arena.allocator(), &.{
        "[THINK]", "[/THINK]", "[TOOL_CALLS]", "[CALL_ID]", "[ARGS]",
    });
    defer tokenizer_mod.deinitTestTokenizer(&tok);

    const reading = reply_tags.readingOf(&tok);
    var scan: think_tags.ThinkScan = .{ .reading = reading };
    const ids = try tok.encode(a, "[TOOL_CALLS]write_file[ARGS]{\"text\":\"[THINK]inner[/THINK]\"}");
    defer a.free(ids);
    const decoded = try reply_tags.decodeReply(a, &tok, reading, ids);
    defer a.free(decoded);

    const gate = think_tags.streamThinkGateScan(decoded, true, false, false, &scan);
    try testing.expect(scan.saw_tool_marker);
    try testing.expectEqual(think_tags.StreamThinkGate.flush_text, gate);
    const bare = (try reply_tags.withoutLead(a, decoded)) orelse decoded;
    defer if (bare.ptr != decoded.ptr) a.free(bare);
    try testing.expectEqualStrings("[TOOL_CALLS]write_file[ARGS]{\"text\":\"[THINK]inner[/THINK]\"}", bare);
    const stop_mod = @import("stop_sequences.zig");
    const hit = stop_mod.earliest(decoded, &.{"[/THINK]"}).?;
    try testing.expectEqualStrings("[/THINK]", hit.stop);
}

test "bracket call token: stream holds every split of the call token and releases plain mentions" {
    const marked = comptime reply_tags.Reading.call_token.lead() ++ tool_syntax.MISTRAL_CALL_OPEN;
    var scan: think_tags.ToolHoldScan = .{ .reading = .call_token };
    for (1..marked.len + 1) |end| try testing.expect(think_tags.streamShouldBufferForToolsScan(marked[0..end], &scan));
    try testing.expect(!think_tags.streamShouldBufferForTools(.call_token, "say [TOOL_CALLS]"));
}

test "text_chat seam: disabled cache puts no-op safely and ReplyStream frees box with creating allocator" {
    const tc = @import("text_chat.zig");
    const a = testing.allocator;

    // Putting into disabled segment/prompt caches must not panic on null unwrap.
    var tok = tc.tokenizer.Tokenizer.initEmpty(a);
    defer tok.deinit();
    try tok.segmentCachePut("hello", &.{ 1, 2 });
    try tok.promptTokCachePut(42, "hello", &.{ 1, 2 });
    try testing.expectEqual(@as(usize, 0), tok.segmentCacheBytes());
    try testing.expectEqual(@as(usize, 0), tok.promptTokCacheBytes());

    // ReplyStream created with allocator A and deinitialized with allocator B must not mismatch-free the box.
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    var stream = try tc.reply_stream.ReplyStream.init(a, .{
        .reading = .text,
        .prompt_opened_think = false,
        .capture_raw_text = true,
    });
    _ = try stream.pushChunk(arena.allocator(), null, "hi", false);
    stream.deinit(arena.allocator());
}
