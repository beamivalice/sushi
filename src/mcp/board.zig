//! Centralized in-process message board for `sushi mcp`: a bounded FIFO ring of agent
//! messages with monotonic sequence numbers, a boundary-safe `@mention` parser, and
//! zero-CPU long-poll waiters (`waitJson`) that sleep on a condvar until a matching
//! message arrives, the deadline expires, the caller cancels, or the board shuts down.
const std = @import("std");
const json_text = @import("../text/json_text.zig");
const mcp_http = @import("http_client.zig");

/// Bounded FIFO ring; posting past this evicts (and frees) the oldest message.
pub const MAX_MESSAGES: usize = 1024;
pub const MAX_TEXT_BYTES: usize = 32 * 1024;
pub const MAX_AGENT_NAME_BYTES: usize = 32;
pub const MAX_READ_LIMIT: usize = 100;
pub const DEFAULT_READ_LIMIT: usize = 20;
pub const MAX_WAIT_MS: u64 = 300_000;
pub const DEFAULT_WAIT_MS: u64 = 30_000;

/// `all` is reserved for `@all` broadcasts, so no agent may claim it.
const BROADCAST_NAME = "all";

/// `only-actives`/`only-idlers` are reserved for state-filtered group broadcasts
/// (`@only-actives` reaches running native workers only, `@only-idlers` idle
/// ones), so no agent may claim them either.
const ONLY_ACTIVES_NAME = "only-actives";
const ONLY_IDLERS_NAME = "only-idlers";

/// The shared coordinator/client presence name; a client blocked waiting on it is the `@coordinator` pill.
pub const COORDINATOR_NAME = "coordinator";

fn isNameStart(c: u8) bool {
    return (c >= 'a' and c <= 'z') or (c >= '0' and c <= '9');
}

fn isNameByte(c: u8) bool {
    return isNameStart(c) or c == '-' or c == '_';
}

/// Mention identifiers are scanned case-insensitively (`[A-Za-z0-9_-]`) and lowercased
/// afterwards, so `@Bob` notifies `bob` while `@bobX` stays a mention of `bobx`.
fn isMentionStart(c: u8) bool {
    return std.ascii.isAlphanumeric(c);
}

fn isMentionByte(c: u8) bool {
    return isMentionStart(c) or c == '-' or c == '_';
}

/// A valid agent name is 1..=MAX_AGENT_NAME_BYTES lowercase ASCII bytes: a `[a-z0-9]` lead
/// followed by `[a-z0-9_-]`.
pub fn isValidName(name: []const u8) bool {
    if (name.len == 0 or name.len > MAX_AGENT_NAME_BYTES) return false;
    if (!isNameStart(name[0])) return false;
    for (name[1..]) |c| if (!isNameByte(c)) return false;
    return true;
}

/// A valid sender is a valid name that is not a reserved broadcast target
/// (`all`, `only-actives`, or `only-idlers`).
pub fn isValidSender(name: []const u8) bool {
    return isValidName(name) and !std.mem.eql(u8, name, BROADCAST_NAME) and
        !std.mem.eql(u8, name, ONLY_ACTIVES_NAME) and !std.mem.eql(u8, name, ONLY_IDLERS_NAME);
}

/// A mention may only start at the beginning of the text or after a byte that cannot
/// continue an identifier, a dotted name, or an email local part.
fn mentionStartsAt(text: []const u8, at: usize) bool {
    if (at == 0) return true;
    const prev = text[at - 1];
    return !std.ascii.isAlphanumeric(prev) and prev != '_' and prev != '.' and prev != '-' and prev != '+';
}

/// A mention identifier must end at end-of-text or before a byte that is neither an
/// identifier byte nor `'('`, so Zig builtins (`@import("std")`, `@as(u32, x)`) never match.
fn mentionEndsAt(text: []const u8, end: usize) bool {
    if (end >= text.len) return true;
    const next = text[end];
    return !isMentionByte(next) and next != '(';
}

/// Scans `text` for `@ident` mentions with the shared boundary rules, lowercasing each
/// identifier into a stack buffer and handing it to `ctx.visit`, which returns `false` to stop.
fn scanMentions(text: []const u8, ctx: anytype) !void {
    var buf: [MAX_AGENT_NAME_BYTES]u8 = undefined;
    var i: usize = 0;
    while (i < text.len) : (i += 1) {
        if (text[i] != '@') continue;
        if (!mentionStartsAt(text, i)) continue;
        const start = i + 1;
        var end = start;
        while (end < text.len and isMentionByte(text[end])) : (end += 1) {}
        const len = end - start;
        if (len == 0 or len > MAX_AGENT_NAME_BYTES) continue;
        if (!isMentionStart(text[start])) continue;
        if (!mentionEndsAt(text, end)) continue;
        for (text[start..end], 0..) |c, k| buf[k] = std.ascii.toLower(c);
        if (!try ctx.visit(buf[0..len])) return;
        i = end - 1;
    }
}

pub const ParsedMentions = struct {
    mention_all: bool = false,
    mention_only_actives: bool = false,
    mention_only_idlers: bool = false,
    targets: [][]u8,

    pub fn deinit(self: *ParsedMentions, allocator: std.mem.Allocator) void {
        for (self.targets) |t| allocator.free(t);
        allocator.free(self.targets);
    }
};

const ExtractCtx = struct {
    allocator: std.mem.Allocator,
    sender: []const u8,
    list: *std.ArrayList([]u8),
    mention_all: bool = false,
    mention_only_actives: bool = false,
    mention_only_idlers: bool = false,

    fn visit(self: *ExtractCtx, ident: []const u8) !bool {
        if (std.mem.eql(u8, ident, BROADCAST_NAME)) {
            self.mention_all = true;
            return true;
        }
        if (std.mem.eql(u8, ident, ONLY_ACTIVES_NAME)) {
            self.mention_only_actives = true;
            return true;
        }
        if (std.mem.eql(u8, ident, ONLY_IDLERS_NAME)) {
            self.mention_only_idlers = true;
            return true;
        }
        if (std.mem.eql(u8, ident, self.sender)) return true;
        for (self.list.items) |existing| {
            if (std.mem.eql(u8, existing, ident)) return true;
        }
        const copy = try self.allocator.dupe(u8, ident);
        errdefer self.allocator.free(copy);
        try self.list.append(self.allocator, copy);
        return true;
    }
};

/// Collects the unique lowercased mention targets in `text`, suppressing self-mentions.
pub fn extractMentions(allocator: std.mem.Allocator, text: []const u8, sender: []const u8) !ParsedMentions {
    var list: std.ArrayList([]u8) = .empty;
    errdefer {
        for (list.items) |t| allocator.free(t);
        list.deinit(allocator);
    }
    var ctx: ExtractCtx = .{ .allocator = allocator, .sender = sender, .list = &list };
    try scanMentions(text, &ctx);
    return .{
        .mention_all = ctx.mention_all,
        .mention_only_actives = ctx.mention_only_actives,
        .mention_only_idlers = ctx.mention_only_idlers,
        .targets = try list.toOwnedSlice(allocator),
    };
}

const MatchCtx = struct {
    sender: []const u8,
    target: []const u8,
    matched: bool = false,

    fn visit(self: *MatchCtx, ident: []const u8) !bool {
        if (std.mem.eql(u8, ident, self.sender)) return true;
        if (std.mem.eql(u8, ident, BROADCAST_NAME) or std.mem.eql(u8, ident, self.target)) {
            self.matched = true;
            return false;
        }
        return true;
    }
};

/// Zero-allocation check: does `text` mention `target` (or `@all`)? Self-mentions never count.
/// `@only-actives`/`@only-idlers` match only a target literally naming the group: they
/// address native workers by state (pool delivery), never a specific named waiter.
pub fn textMentionsAgent(text: []const u8, sender: []const u8, target: []const u8) bool {
    if (std.mem.eql(u8, sender, target)) return false;
    var ctx: MatchCtx = .{ .sender = sender, .target = target };
    scanMentions(text, &ctx) catch return false;
    return ctx.matched;
}

fn clampLimit(limit_raw: usize) usize {
    if (limit_raw == 0) return DEFAULT_READ_LIMIT;
    return @max(@as(usize, 1), @min(limit_raw, MAX_READ_LIMIT));
}

pub const Message = struct {
    seq: u64,
    ts_ms: i64,
    agent: []u8,
    text: []u8,
};

pub const PostResult = struct {
    seq: u64,
    head: u64,
    clear_gen: u64 = 0,
    ts_ms: i64,
    mention_all: bool,
    mention_only_actives: bool,
    mention_only_idlers: bool,
    targets: [][]u8,

    pub fn deinit(self: *PostResult, allocator: std.mem.Allocator) void {
        for (self.targets) |t| allocator.free(t);
        allocator.free(self.targets);
    }
};

pub const Board = struct {
    allocator: std.mem.Allocator,
    io: std.Io,
    mu: std.Io.Mutex = .init,
    cv: std.Io.Condition = .init,
    shutting_down: std.atomic.Value(bool) = .init(false),
    next_seq: u64 = 1,
    head_seq: u64 = 0,
    clear_gen: u64 = 0,
    messages: std.Deque(Message) = .empty,

    /// Clients currently blocked inside `waitJson`/`waitJsonWithPeer` awaiting `@coordinator`.
    /// Both fields are only mutated and read under `mu`.
    coordinator_waiters: u32 = 0,
    /// Last wall-clock ms at which a coordinator wait started or a coordinator post landed.
    coordinator_last_seen_ms: i64 = 0,

    pub fn init(allocator: std.mem.Allocator, io: std.Io) Board {
        return .{ .allocator = allocator, .io = io };
    }

    /// True when at least one client is blocked in a board wait for `@coordinator` right now,
    /// i.e. the `@coordinator` presence pill in the worker board UI should be live.
    pub fn isCoordinatorOnline(self: *Board) bool {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        return self.coordinator_waiters > 0;
    }

    /// Wall-clock ms at which a coordinator wait/post was last observed, or 0 if never.
    pub fn coordinatorLastSeenMs(self: *Board) i64 {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        return self.coordinator_last_seen_ms;
    }

    /// Caller holds `mu`. Tracks a client entering (`entering = true`) or leaving a wait for `mention`:
    /// only `@coordinator` waits feed the presence counter and the last-seen stamp.
    fn accountWaiterLocked(self: *Board, mention: ?[]const u8, entering: bool) void {
        const m = mention orelse return;
        if (!std.mem.eql(u8, m, COORDINATOR_NAME)) return;
        if (entering) {
            self.coordinator_waiters += 1;
            self.coordinator_last_seen_ms = std.Io.Timestamp.now(self.io, .real).toMilliseconds();
        } else if (self.coordinator_waiters > 0) {
            self.coordinator_waiters -= 1;
        }
    }

    /// Wakes every blocked `waitJson` waiter so they observe `shutting_down` and return.
    pub fn shutdown(self: *Board) void {
        self.mu.lockUncancelable(self.io);
        self.shutting_down.store(true, .release);
        self.mu.unlock(self.io);
        self.cv.broadcast(self.io);
    }

    pub fn deinit(self: *Board) void {
        self.shutdown();
        while (self.messages.popFront()) |m| {
            self.allocator.free(m.agent);
            self.allocator.free(m.text);
        }
        self.messages.deinit(self.allocator);
    }

    pub fn post(self: *Board, agent: []const u8, text: []const u8) !PostResult {
        if (!isValidSender(agent)) return error.InvalidAgentName;
        if (text.len == 0) return error.EmptyMessage;
        if (text.len > MAX_TEXT_BYTES) return error.MessageTooLarge;

        var mentions = try extractMentions(self.allocator, text, agent);
        errdefer mentions.deinit(self.allocator);

        const agent_copy = try self.allocator.dupe(u8, agent);
        errdefer self.allocator.free(agent_copy);
        const text_copy = try self.allocator.dupe(u8, text);
        errdefer self.allocator.free(text_copy);

        const posted = blk: {
            self.mu.lockUncancelable(self.io);
            defer self.mu.unlock(self.io);
            if (self.shutting_down.load(.acquire)) return error.ShuttingDown;
            const seq = self.next_seq;
            const ts_ms = std.Io.Timestamp.now(self.io, .real).toMilliseconds();
            try self.messages.pushBack(self.allocator, .{
                .seq = seq,
                .ts_ms = ts_ms,
                .agent = agent_copy,
                .text = text_copy,
            });
            // Commit the sequence only once the message is stored, so an allocation failure
            // never reports a `head` for a message that was not kept or skips a sequence number.
            self.next_seq += 1;
            self.head_seq = seq;
            // `coordinator` activity is a presence hint too (post/wait both count).
            if (std.mem.eql(u8, agent, COORDINATOR_NAME)) {
                self.coordinator_last_seen_ms = std.Io.Timestamp.now(self.io, .real).toMilliseconds();
            }
            const clear_gen = self.clear_gen;
            if (self.messages.len > MAX_MESSAGES) {
                const oldest = self.messages.popFront().?;
                self.allocator.free(oldest.agent);
                self.allocator.free(oldest.text);
            }
            break :blk .{ .seq = seq, .ts_ms = ts_ms, .clear_gen = clear_gen };
        };
        self.cv.broadcast(self.io);
        return .{
            .seq = posted.seq,
            .head = posted.seq,
            .clear_gen = posted.clear_gen,
            .ts_ms = posted.ts_ms,
            .mention_all = mentions.mention_all,
            .mention_only_actives = mentions.mention_only_actives,
            .mention_only_idlers = mentions.mention_only_idlers,
            .targets = mentions.targets,
        };
    }

    pub const ClearResult = struct {
        dropped: usize,
        clear_gen: u64,
    };

    /// Drops all stored messages, resets `next_seq = 1` / `head_seq = 0`, increments `clear_gen`,
    /// and broadcasts `cv` so blocked `waitJson` long-pollers wake immediately with `head: 0`.
    /// Returns both the dropped count and the new `clear_gen`.
    pub fn clearWithGen(self: *Board) ClearResult {
        self.mu.lockUncancelable(self.io);
        const dropped = self.messages.len;
        while (self.messages.popFront()) |m| {
            self.allocator.free(m.agent);
            self.allocator.free(m.text);
        }
        self.next_seq = 1;
        self.head_seq = 0;
        self.clear_gen += 1;
        const clear_gen = self.clear_gen;
        self.mu.unlock(self.io);
        self.cv.broadcast(self.io);
        return .{ .dropped = dropped, .clear_gen = clear_gen };
    }

    /// Drops all stored messages, resets `next_seq = 1` / `head_seq = 0`, and broadcasts `cv`
    /// so blocked `waitJson` long-pollers wake immediately with `head: 0`. Returns dropped count.
    pub fn clear(self: *Board) usize {
        return self.clearWithGen().dropped;
    }

    pub const UnreadSummary = struct {
        head: u64 = 0,
        unread_from_others: usize = 0,
        clear_gen: u64 = 0,
    };

    /// Lightweight unread summary for cooperative workers: counts messages with `seq > since_seq`
    /// authored by any agent other than `self_agent`.
    pub fn unreadInfo(self: *Board, since_seq: u64, self_agent: []const u8) UnreadSummary {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        var unread: usize = 0;
        var i = self.firstIndexAfterLocked(since_seq);
        while (i < self.messages.len) : (i += 1) {
            const m = self.messages.at(i);
            if (std.mem.eql(u8, m.agent, self_agent)) continue;
            unread += 1;
        }
        return .{ .head = self.head_seq, .unread_from_others = unread, .clear_gen = self.clear_gen };
    }

    /// Messages with `seq > since`, oldest first, capped at the clamped `limit`.
    pub fn readJson(self: *Board, allocator: std.mem.Allocator, since: u64, limit_raw: usize) ![]u8 {
        const limit = clampLimit(limit_raw);
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);

        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(allocator);
        try out.print(allocator, "{{\"head\":{d},\"clear_gen\":{d},\"messages\":[", .{
            self.head_seq,
            self.clear_gen,
        });
        var emitted: usize = 0;
        var i = self.firstIndexAfterLocked(since);
        while (i < self.messages.len) : (i += 1) {
            if (emitted >= limit) break;
            if (emitted > 0) try out.append(allocator, ',');
            try appendMessageJson(allocator, &out, self.messages.at(i));
            emitted += 1;
        }
        try out.appendSlice(allocator, "]}");
        return out.toOwnedSlice(allocator);
    }

    /// Returns stored messages whose `seq` appears in `seqs`, oldest first (missing/evicted seqs skipped).
    pub fn readSeqsJson(self: *Board, allocator: std.mem.Allocator, seqs: []const u64) ![]u8 {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);

        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(allocator);
        try out.print(allocator, "{{\"head\":{d},\"clear_gen\":{d},\"messages\":[", .{
            self.head_seq,
            self.clear_gen,
        });
        var emitted: usize = 0;
        var last_seq: ?u64 = null;
        // Sort a bounded copy of the requested seqs, then merge-walk them against the (already
        // seq-ordered) deque: `O(S log S + S log N)` instead of `O(N * S)`.
        const sorted = try allocator.alloc(u64, seqs.len);
        defer allocator.free(sorted);
        @memcpy(sorted, seqs);
        std.mem.sortUnstable(u64, sorted, {}, std.sort.asc(u64));
        for (sorted) |seq| {
            if (last_seq) |prev| if (prev == seq) continue;
            last_seq = seq;
            const i = self.firstIndexAfterLocked(seq -| 1);
            if (i >= self.messages.len) break;
            const m = self.messages.at(i);
            if (m.seq != seq) continue;
            if (emitted >= MAX_READ_LIMIT) break;
            if (emitted > 0) try out.append(allocator, ',');
            try appendMessageJson(allocator, &out, m);
            emitted += 1;
        }
        try out.appendSlice(allocator, "]}");
        return out.toOwnedSlice(allocator);
    }

    /// Long-polls at 0% CPU until a message after `since` mentions `mention_opt` (or `@all`;
    /// `@only-actives`/`@only-idlers` match only a wait naming that group),
    /// the deadline expires, `cancel_slot` fires, or the board shuts down.
    pub fn waitJson(
        self: *Board,
        allocator: std.mem.Allocator,
        since: u64,
        mention_opt: ?[]const u8,
        limit_raw: usize,
        timeout_ms_raw: u64,
        cancel_slot: ?*mcp_http.CancelSlot,
    ) ![]u8 {
        return self.waitJsonWithPeer(allocator, since, mention_opt, limit_raw, timeout_ms_raw, cancel_slot, null);
    }

    /// Like `waitJson`, additionally checking `peer_fd` (when non-null) on a 1s cadence so
    /// disconnected HTTP long-poll clients release their server thread/FD promptly instead of
    /// staying pinned in `CLOSE_WAIT` for the full `timeout_ms`.
    pub fn waitJsonWithPeer(
        self: *Board,
        allocator: std.mem.Allocator,
        since: u64,
        mention_opt: ?[]const u8,
        limit_raw: usize,
        timeout_ms_raw: u64,
        cancel_slot: ?*mcp_http.CancelSlot,
        peer_fd: ?std.posix.socket_t,
    ) ![]u8 {
        const mention: ?[]const u8 = if (mention_opt) |m| (if (m.len == 0) null else m) else null;
        if (mention) |m| if (!isValidName(m)) return error.InvalidAgentName;

        const limit = clampLimit(limit_raw);
        const timeout_ms = @min(timeout_ms_raw, MAX_WAIT_MS);
        const deadline_ns = std.Io.Timestamp.now(self.io, .awake).toNanoseconds() +
            @as(i96, @intCast(timeout_ms)) * std.time.ns_per_ms;

        // Bind `cancel_slot` to our condvar so cancellation wakes us immediately without polling.
        const wake_bound = if (cancel_slot) |cs| cs.bindWake(self.io, &self.mu, &self.cv) else true;
        defer if (cancel_slot) |cs| cs.clearWake(self.io);

        var timed_out = false;
        var cancelled = !wake_bound;

        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        const start_clear_gen = self.clear_gen;

        // Coordinator presence: count a *blocking* waiter only once we know we are actually
        // going to sleep on `cv`, so immediate exits (timeout_ms=0, stale cursor, cancelled)
        // never flicker the pill on. `defer` runs before `self.mu.unlock` (LIFO).
        var presence_held = false;
        defer if (presence_held) self.accountWaiterLocked(mention, false);

        if (wake_bound) {
            while (!self.hasMatchingAfterLocked(since, mention)) {
                if (self.clear_gen != start_clear_gen or since > self.head_seq) {
                    break;
                }
                if (self.shutting_down.load(.acquire)) {
                    // The board is gone: report the wait as cancelled so callers stop polling.
                    cancelled = true;
                    break;
                }
                if (cancel_slot) |cs| if (cs.isCancelled(self.io)) {
                    cancelled = true;
                    break;
                };
                if (peer_fd) |pfd| if (isPeerSocketClosed(pfd)) {
                    cancelled = true;
                    break;
                };
                const now_ns = std.Io.Timestamp.now(self.io, .awake).toNanoseconds();
                if (now_ns >= deadline_ns) {
                    timed_out = true;
                    break;
                }
                if (!presence_held) {
                    self.accountWaiterLocked(mention, true);
                    presence_held = true;
                }
                const rem_ns = deadline_ns - now_ns;
                const rem_ms: i64 = @intCast(@max(@as(i96, 1), @divTrunc(rem_ns + std.time.ns_per_ms - 1, std.time.ns_per_ms)));
                const step_ms: i64 = if (peer_fd != null) @min(rem_ms, 1_000) else rem_ms;
                self.cv.waitTimeout(self.io, &self.mu, .{
                    .duration = .{ .raw = .fromMilliseconds(step_ms), .clock = .awake },
                }) catch |err| switch (err) {
                    error.Timeout => {},
                    error.Canceled => {
                        cancelled = true;
                        break;
                    },
                };
            }
        }

        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(allocator);
        try out.print(allocator, "{{\"head\":{d},\"clear_gen\":{d},\"timed_out\":{s},\"cancelled\":{s},\"messages\":[", .{
            self.head_seq,
            self.clear_gen,
            if (timed_out) "true" else "false",
            if (cancelled) "true" else "false",
        });
        var emitted: usize = 0;
        var i = self.firstIndexAfterLocked(since);
        while (i < self.messages.len) : (i += 1) {
            if (emitted >= limit) break;
            if (emitted > 0) try out.append(allocator, ',');
            try appendMessageJson(allocator, &out, self.messages.at(i));
            emitted += 1;
        }
        try out.appendSlice(allocator, "]}");
        return out.toOwnedSlice(allocator);
    }

    /// Caller holds `mu`. True when some message after `since` matches `mention` (any message
    /// when `mention` is null).
    pub fn hasMatchingAfterLocked(self: *Board, since: u64, mention: ?[]const u8) bool {
        var i = self.firstIndexAfterLocked(since);
        while (i < self.messages.len) : (i += 1) {
            const m = self.messages.at(i);
            if (mention) |target| {
                if (!textMentionsAgent(m.text, m.agent, target)) continue;
            }
            return true;
        }
        return false;
    }

    /// Caller holds `mu`. Index (into `messages`) of the first stored message with `seq > since_seq`.
    /// Stored seqs are strictly contiguous and monotonic (`messages[i].seq == messages[0].seq + i`,
    /// maintained by `post` appending `next_seq` and `clear`/`deinit` emptying the deque), so the
    /// position is a plain O(1) subtraction. The binary-search fallback keeps the lookup correct
    /// even if a future edit ever introduces a gap.
    pub fn firstIndexAfterLocked(self: *const Board, since_seq: u64) usize {
        const front_seq = (self.messages.front() orelse return 0).seq;
        if (since_seq < front_seq) return 0;
        const delta = since_seq - front_seq;
        if (delta >= self.messages.len) return self.messages.len;
        if (self.messages.at(delta).seq == since_seq) return delta + 1;
        // Gap detected: binary search for the first message with `seq > since_seq`.
        var lo: usize = 0;
        var hi: usize = self.messages.len;
        while (lo < hi) {
            const mid = lo + (hi - lo) / 2;
            if (self.messages.at(mid).seq <= since_seq) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        return lo;
    }
};

/// Non-blocking peer disconnect probe for HTTP long-poll sockets: returns true on peer EOF (FIN),
/// socket reset/error (`POLLERR`/`POLLNVAL`/non-`EAGAIN` `recv`), leaving unread bytes untouched.
pub fn isPeerSocketClosed(fd: std.posix.socket_t) bool {
    var pfd = [_]std.posix.pollfd{.{
        .fd = fd,
        .events = std.posix.POLL.IN,
        .revents = 0,
    }};
    const rc = std.c.poll(&pfd, 1, 0);
    if (rc <= 0) return false;
    const revents = pfd[0].revents;
    if ((revents & (std.posix.POLL.ERR | std.posix.POLL.NVAL | std.posix.POLL.HUP)) != 0) return true;
    if ((revents & std.posix.POLL.IN) != 0) {
        var peek: [1]u8 = undefined;
        const flags: c_int = std.posix.MSG.PEEK | std.posix.MSG.DONTWAIT;
        const n = std.c.recv(fd, &peek, peek.len, flags);
        if (n == 0) return true;
        if (n < 0) {
            const err = std.posix.errno(n);
            if (err != .AGAIN and err != .INTR) return true;
        }
    }
    return false;
}

fn appendMessageJson(allocator: std.mem.Allocator, out: *std.ArrayList(u8), m: Message) !void {
    try out.print(allocator, "{{\"seq\":{d},\"agent\":{f},\"ts_ms\":{d},\"text\":{f}}}", .{
        m.seq,
        json_text.Str{ .s = m.agent },
        m.ts_ms,
        json_text.Str{ .s = m.text },
    });
}
