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
    return !std.ascii.isAlphanumeric(prev) and prev != '_' and prev != '.';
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
        var it = self.messages.iterator();
        while (it.next()) |m| {
            if (m.seq <= since_seq) continue;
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
        var it = self.messages.iterator();
        while (it.next()) |m| {
            if (m.seq <= since) continue;
            if (emitted >= limit) break;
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
        var it = self.messages.iterator();
        while (it.next()) |m| {
            if (m.seq <= since) continue;
            if (emitted >= limit) break;
            if (emitted > 0) try out.append(allocator, ',');
            try appendMessageJson(allocator, &out, m);
            emitted += 1;
        }
        try out.appendSlice(allocator, "]}");
        return out.toOwnedSlice(allocator);
    }

    /// Caller holds `mu`. True when some message after `since` matches `mention` (any message
    /// when `mention` is null).
    fn hasMatchingAfterLocked(self: *Board, since: u64, mention: ?[]const u8) bool {
        var it = self.messages.iterator();
        while (it.next()) |m| {
            if (m.seq <= since) continue;
            if (mention) |target| {
                if (!textMentionsAgent(m.text, m.agent, target)) continue;
            }
            return true;
        }
        return false;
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

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

const testing = std.testing;

fn parseJson(allocator: std.mem.Allocator, json: []const u8) !std.json.Parsed(std.json.Value) {
    return std.json.parseFromSlice(std.json.Value, allocator, json, .{});
}

test "mcp_board: name validation accepts lowercase identifiers and rejects reserved or malformed names" {
    try testing.expect(isValidName("worker-1"));
    try testing.expect(isValidName("alice"));
    try testing.expect(isValidName("a"));
    try testing.expect(isValidName("0"));
    try testing.expect(isValidName("a_b-c9"));

    var max_name: [MAX_AGENT_NAME_BYTES]u8 = undefined;
    @memset(&max_name, 'x');
    try testing.expect(isValidName(&max_name));

    var too_long: [MAX_AGENT_NAME_BYTES + 1]u8 = undefined;
    @memset(&too_long, 'x');
    try testing.expect(!isValidName(&too_long));

    try testing.expect(!isValidName(""));
    try testing.expect(isValidName("all"));
    try testing.expect(!isValidName("Alice"));
    try testing.expect(!isValidName("WORKER"));
    try testing.expect(!isValidName("-lead"));
    try testing.expect(!isValidName("_lead"));
    try testing.expect(!isValidName("has space"));
    try testing.expect(!isValidName("dot.ted"));

    try testing.expect(isValidSender("worker-1"));
    try testing.expect(!isValidSender("all"));
    // The state-filtered broadcast names are reserved exactly like `all`.
    try testing.expect(isValidName("only-actives"));
    try testing.expect(isValidName("only-idlers"));
    try testing.expect(!isValidSender("only-actives"));
    try testing.expect(!isValidSender("only-idlers"));
    try testing.expect(!isValidSender("Alice"));
}

test "mcp_board: mention extraction honors boundaries, broadcasts, self-suppression, and dedup" {
    const a = testing.allocator;

    var one = try extractMentions(a, "hey @bob and @carol-2", "alice");
    defer one.deinit(a);
    try testing.expect(!one.mention_all);
    try testing.expectEqual(@as(usize, 2), one.targets.len);
    try testing.expectEqualStrings("bob", one.targets[0]);
    try testing.expectEqualStrings("carol-2", one.targets[1]);

    var all = try extractMentions(a, "@all standup in 5", "alice");
    defer all.deinit(a);
    try testing.expect(all.mention_all);
    try testing.expectEqual(@as(usize, 0), all.targets.len);

    var punct = try extractMentions(a, "@bob, ping @carol.", "alice");
    defer punct.deinit(a);
    try testing.expectEqual(@as(usize, 2), punct.targets.len);
    try testing.expectEqualStrings("bob", punct.targets[0]);
    try testing.expectEqualStrings("carol", punct.targets[1]);

    var email = try extractMentions(a, "mail user@bob.com or a.b@worker", "alice");
    defer email.deinit(a);
    try testing.expectEqual(@as(usize, 0), email.targets.len);

    var builtins = try extractMentions(a, "use @import(\"std\") and @as(u32, x)", "alice");
    defer builtins.deinit(a);
    try testing.expectEqual(@as(usize, 0), builtins.targets.len);

    var self = try extractMentions(a, "@alice @ALICE note to self", "alice");
    defer self.deinit(a);
    try testing.expectEqual(@as(usize, 0), self.targets.len);

    var dup = try extractMentions(a, "@bob @Bob @bob", "alice");
    defer dup.deinit(a);
    try testing.expectEqual(@as(usize, 1), dup.targets.len);
    try testing.expectEqualStrings("bob", dup.targets[0]);

    // Uppercase identifiers are lowercased, not dropped: `@Bob` must notify `bob`.
    var upper = try extractMentions(a, "@Bob hi", "alice");
    defer upper.deinit(a);
    try testing.expectEqual(@as(usize, 1), upper.targets.len);
    try testing.expectEqualStrings("bob", upper.targets[0]);

    // ...and a trailing uppercase letter keeps the identifier intact: `@bobX` is not `bob`.
    var trailing = try extractMentions(a, "@bobX please review", "alice");
    defer trailing.deinit(a);
    try testing.expectEqual(@as(usize, 1), trailing.targets.len);
    try testing.expectEqualStrings("bobx", trailing.targets[0]);

    try testing.expect(textMentionsAgent("@bob hi", "alice", "bob"));
    try testing.expect(textMentionsAgent("@Bob hi", "alice", "bob"));
    try testing.expect(textMentionsAgent("@ALL hi", "alice", "bob"));
    try testing.expect(!textMentionsAgent("@bobX hi", "alice", "bob"));
    try testing.expect(textMentionsAgent("@all hi", "alice", "bob"));
    try testing.expect(!textMentionsAgent("@all hi", "alice", "alice"));
    try testing.expect(!textMentionsAgent("user@bob.com", "alice", "bob"));
    try testing.expect(!textMentionsAgent("foo_@bob", "alice", "bob"));
    try testing.expect(!textMentionsAgent("foo.@bob", "alice", "bob"));
    try testing.expect(!textMentionsAgent("@-bob @_bob", "alice", "bob"));
    try testing.expect(!textMentionsAgent("@aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", "alice", "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"));
    try testing.expect(!textMentionsAgent("@import(\"std\")", "alice", "import"));
    try testing.expect(!textMentionsAgent("@alice hi", "alice", "alice"));
}

test "mcp_board: @only-actives and @only-idlers are state-filtered broadcast flags, never named targets" {
    const a = testing.allocator;

    var act = try extractMentions(a, "@only-actives heads up", "alice");
    defer act.deinit(a);
    try testing.expect(act.mention_only_actives);
    try testing.expect(!act.mention_only_idlers);
    try testing.expect(!act.mention_all);
    try testing.expectEqual(@as(usize, 0), act.targets.len);

    var idl = try extractMentions(a, "@only-idlers free workers?", "alice");
    defer idl.deinit(a);
    try testing.expect(!idl.mention_only_actives);
    try testing.expect(idl.mention_only_idlers);
    try testing.expectEqual(@as(usize, 0), idl.targets.len);

    // Case-insensitive like every mention; both flags may coexist with named targets.
    var both = try extractMentions(a, "@ONLY-ACTIVES and @Only-Idlers, plus @bob", "alice");
    defer both.deinit(a);
    try testing.expect(both.mention_only_actives);
    try testing.expect(both.mention_only_idlers);
    try testing.expectEqual(@as(usize, 1), both.targets.len);
    try testing.expectEqualStrings("bob", both.targets[0]);

    // A longer identifier is a plain (if unclaimable) target, not the group broadcast.
    var longer = try extractMentions(a, "@only-activesx hi", "alice");
    defer longer.deinit(a);
    try testing.expect(!longer.mention_only_actives);
    try testing.expectEqual(@as(usize, 1), longer.targets.len);
    try testing.expectEqualStrings("only-activesx", longer.targets[0]);

    // Email-style tokens never parse as mentions, group broadcasts included.
    var email = try extractMentions(a, "mail user@only-actives.com", "alice");
    defer email.deinit(a);
    try testing.expect(!email.mention_only_actives);
    try testing.expect(!email.mention_only_idlers);
    try testing.expectEqual(@as(usize, 0), email.targets.len);

    // Group broadcasts must not wake a wait for a specific named agent...
    try testing.expect(!textMentionsAgent("@only-actives hi", "alice", "bob"));
    try testing.expect(!textMentionsAgent("@only-idlers hi", "alice", "bob"));
    // ...only a wait explicitly naming the group (self-mentions still never count).
    try testing.expect(textMentionsAgent("@only-actives hi", "alice", "only-actives"));
    try testing.expect(textMentionsAgent("@only-idlers hi", "alice", "only-idlers"));
    try testing.expect(!textMentionsAgent("@only-actives hi", "only-actives", "only-actives"));

    // `post` surfaces the flags and reserves the sender names.
    var board = Board.init(a, testing.io);
    defer board.deinit();
    var r = try board.post("alice", "@only-idlers ping");
    defer r.deinit(a);
    try testing.expect(r.mention_only_idlers);
    try testing.expect(!r.mention_only_actives);
    try testing.expect(!r.mention_all);
    try testing.expectEqual(@as(usize, 0), r.targets.len);

    // A named wait does not wake on a group broadcast; a group-named wait does, at once.
    const named = try board.waitJson(a, 0, "bob", 10, 20, null);
    defer a.free(named);
    var p_named = try parseJson(a, named);
    defer p_named.deinit();
    try testing.expect(p_named.value.object.get("timed_out").?.bool);
    const grouped = try board.waitJson(a, 0, "only-idlers", 10, 5_000, null);
    defer a.free(grouped);
    var p_grouped = try parseJson(a, grouped);
    defer p_grouped.deinit();
    try testing.expect(!p_grouped.value.object.get("timed_out").?.bool);
    try testing.expectEqual(@as(usize, 1), p_grouped.value.object.get("messages").?.array.items.len);
}

test "mcp_board: monotonic seq, readJson pagination, and FIFO eviction past MAX_MESSAGES" {
    const a = testing.allocator;
    const io = testing.io;

    var board = Board.init(a, io);
    defer board.deinit();

    var r1 = try board.post("alice", "first");
    defer r1.deinit(a);
    var r2 = try board.post("bob", "second @alice");
    defer r2.deinit(a);
    var r3 = try board.post("carol", "third");
    defer r3.deinit(a);

    try testing.expectEqual(@as(u64, 1), r1.seq);
    try testing.expectEqual(@as(u64, 2), r2.seq);
    try testing.expectEqual(@as(u64, 3), r3.seq);
    try testing.expectEqual(@as(u64, 3), r3.head);
    try testing.expectEqual(@as(usize, 1), r2.targets.len);
    try testing.expectEqualStrings("alice", r2.targets[0]);

    const page = try board.readJson(a, 0, 2);
    defer a.free(page);
    var parsed = try parseJson(a, page);
    defer parsed.deinit();
    try testing.expectEqual(@as(i64, 3), parsed.value.object.get("head").?.integer);
    const msgs = parsed.value.object.get("messages").?.array.items;
    try testing.expectEqual(@as(usize, 2), msgs.len);
    try testing.expectEqual(@as(i64, 1), msgs[0].object.get("seq").?.integer);
    try testing.expectEqual(@as(i64, 2), msgs[1].object.get("seq").?.integer);
    try testing.expectEqualStrings("bob", msgs[1].object.get("agent").?.string);

    const rest = try board.readJson(a, 2, 0);
    defer a.free(rest);
    var parsed_rest = try parseJson(a, rest);
    defer parsed_rest.deinit();
    const rest_msgs = parsed_rest.value.object.get("messages").?.array.items;
    try testing.expectEqual(@as(usize, 1), rest_msgs.len);
    try testing.expectEqual(@as(i64, 3), rest_msgs[0].object.get("seq").?.integer);

    const empty = try board.readJson(a, 3, 5);
    defer a.free(empty);
    var parsed_empty = try parseJson(a, empty);
    defer parsed_empty.deinit();
    try testing.expectEqual(@as(usize, 0), parsed_empty.value.object.get("messages").?.array.items.len);

    var i: usize = 0;
    while (i < MAX_MESSAGES) : (i += 1) {
        var r = try board.post("worker-1", "tick");
        r.deinit(a);
    }
    const head = MAX_MESSAGES + 3;
    const ring = try board.readJson(a, 0, MAX_READ_LIMIT);
    defer a.free(ring);
    var parsed_ring = try parseJson(a, ring);
    defer parsed_ring.deinit();
    try testing.expectEqual(@as(i64, @intCast(head)), parsed_ring.value.object.get("head").?.integer);
    const ring_msgs = parsed_ring.value.object.get("messages").?.array.items;
    try testing.expectEqual(MAX_READ_LIMIT, ring_msgs.len);
    // The oldest three messages (seq 1..3) were evicted by the ring.
    try testing.expectEqual(@as(i64, 4), ring_msgs[0].object.get("seq").?.integer);
    try testing.expectEqual(@as(i64, 103), ring_msgs[ring_msgs.len - 1].object.get("seq").?.integer);
}

test "mcp_board: post rejects invalid senders, empty text, and oversized text" {
    const a = testing.allocator;
    var board = Board.init(a, testing.io);
    defer board.deinit();

    try testing.expectError(error.InvalidAgentName, board.post("all", "hi"));
    try testing.expectError(error.InvalidAgentName, board.post("only-actives", "hi"));
    try testing.expectError(error.InvalidAgentName, board.post("only-idlers", "hi"));
    try testing.expectError(error.InvalidAgentName, board.post("Alice", "hi"));
    try testing.expectError(error.EmptyMessage, board.post("alice", ""));

    const big = try a.alloc(u8, MAX_TEXT_BYTES + 1);
    defer a.free(big);
    @memset(big, 'x');
    try testing.expectError(error.MessageTooLarge, board.post("alice", big));

    try testing.expectError(error.InvalidAgentName, board.waitJson(a, 0, "ALL", 10, 0, null));
}

test "mcp_board: waitJson wakes on a matching mention and returns both messages after since" {
    const a = testing.allocator;
    const io = testing.io;

    var board = Board.init(a, io);
    defer board.deinit();

    var first = try board.post("worker-1", "unrelated status update");
    defer first.deinit(a);
    const since = first.seq;

    const Poster = struct {
        board: *Board,
        io: std.Io,
        fn run(self: @This()) void {
            std.Io.sleep(self.io, .fromMilliseconds(20), .awake) catch {};
            var unrelated = self.board.post("worker-2", "still no mention") catch return;
            unrelated.deinit(self.board.allocator);
            std.Io.sleep(self.io, .fromMilliseconds(20), .awake) catch {};
            var hit = self.board.post("worker-2", "@coordinator hi") catch return;
            hit.deinit(self.board.allocator);
        }
    };
    const t0 = std.Io.Timestamp.now(io, .awake).toMilliseconds();
    const t = try std.Thread.spawn(.{}, Poster.run, .{Poster{ .board = &board, .io = io }});
    defer t.join();

    const json = try board.waitJson(a, since, "coordinator", 10, 5_000, null);
    defer a.free(json);
    const elapsed = std.Io.Timestamp.now(io, .awake).toMilliseconds() - t0;
    try testing.expect(elapsed < 2_000);

    var parsed = try parseJson(a, json);
    defer parsed.deinit();
    try testing.expect(!parsed.value.object.get("timed_out").?.bool);
    try testing.expect(!parsed.value.object.get("cancelled").?.bool);
    const msgs = parsed.value.object.get("messages").?.array.items;
    try testing.expectEqual(@as(usize, 2), msgs.len);
    try testing.expectEqualStrings("still no mention", msgs[0].object.get("text").?.string);
    try testing.expectEqualStrings("@coordinator hi", msgs[1].object.get("text").?.string);
}

test "mcp_board: waitJson reports timed_out after the clamped deadline with no matching message" {
    const a = testing.allocator;
    const io = testing.io;

    var board = Board.init(a, io);
    defer board.deinit();

    const t0 = std.Io.Timestamp.now(io, .awake).toMilliseconds();
    const json = try board.waitJson(a, 0, "coordinator", 10, 20, null);
    const elapsed = std.Io.Timestamp.now(io, .awake).toMilliseconds() - t0;
    defer a.free(json);
    try testing.expect(elapsed >= 20);
    try testing.expect(elapsed < 2_000);

    var parsed = try parseJson(a, json);
    defer parsed.deinit();
    try testing.expect(parsed.value.object.get("timed_out").?.bool);
    try testing.expect(!parsed.value.object.get("cancelled").?.bool);
    try testing.expectEqual(@as(usize, 0), parsed.value.object.get("messages").?.array.items.len);

    // A matching message already after `since` returns at once even with an oversized timeout.
    var hit = try board.post("worker-2", "@coordinator ready");
    defer hit.deinit(a);
    const t1 = std.Io.Timestamp.now(io, .awake).toMilliseconds();
    const immediate = try board.waitJson(a, 0, "coordinator", 10, MAX_WAIT_MS * 2, null);
    const immediate_elapsed = std.Io.Timestamp.now(io, .awake).toMilliseconds() - t1;
    defer a.free(immediate);
    try testing.expect(immediate_elapsed < 2_000);
    var parsed_immediate = try parseJson(a, immediate);
    defer parsed_immediate.deinit();
    try testing.expect(!parsed_immediate.value.object.get("timed_out").?.bool);
    try testing.expectEqual(@as(usize, 1), parsed_immediate.value.object.get("messages").?.array.items.len);
}

test "mcp_board: waitJson matches an uppercase mention of the target" {
    const a = testing.allocator;
    const io = testing.io;

    var board = Board.init(a, io);
    defer board.deinit();

    var hit = try board.post("worker-2", "@Coordinator hi");
    defer hit.deinit(a);

    const json = try board.waitJson(a, 0, "coordinator", 10, 30_000, null);
    defer a.free(json);
    var parsed = try parseJson(a, json);
    defer parsed.deinit();
    try testing.expect(!parsed.value.object.get("timed_out").?.bool);
    try testing.expectEqual(@as(usize, 1), parsed.value.object.get("messages").?.array.items.len);
}

fn postWithFailures(allocator: std.mem.Allocator) !void {
    var board = Board.init(allocator, testing.io);
    defer board.deinit();
    var r = board.post("alice", "hello @bob") catch |err| {
        // A failed post must not consume a sequence number, report a head, or keep a message.
        try testing.expectEqual(@as(u64, 0), board.head_seq);
        try testing.expectEqual(@as(u64, 1), board.next_seq);
        try testing.expectEqual(@as(usize, 0), board.messages.len);
        return err;
    };
    r.deinit(allocator);
    try testing.expectEqual(@as(u64, 1), board.head_seq);
    try testing.expectEqual(@as(u64, 2), board.next_seq);
}

test "mcp_board: a failed post commits no sequence number or head" {
    try testing.checkAllAllocationFailures(testing.allocator, postWithFailures, .{});
}

test "mcp_board: CancelSlot.cancel and shutdown wake a blocked waitJson promptly" {
    const a = testing.allocator;
    const io = testing.io;

    const Canceller = struct {
        slot: *mcp_http.CancelSlot,
        io: std.Io,
        fn run(self: @This()) void {
            std.Io.sleep(self.io, .fromMilliseconds(20), .awake) catch {};
            self.slot.cancel(self.io);
        }
    };
    const Shutter = struct {
        board: *Board,
        io: std.Io,
        fn run(self: @This()) void {
            std.Io.sleep(self.io, .fromMilliseconds(20), .awake) catch {};
            self.board.shutdown();
        }
    };

    var board = Board.init(a, io);
    defer board.deinit();

    {
        var slot: mcp_http.CancelSlot = .{};
        const t0 = std.Io.Timestamp.now(io, .awake).toMilliseconds();
        const ct = try std.Thread.spawn(.{}, Canceller.run, .{Canceller{ .slot = &slot, .io = io }});
        defer ct.join();
        const cancelled_json = try board.waitJson(a, 0, "coordinator", 10, 30_000, &slot);
        const cancel_elapsed = std.Io.Timestamp.now(io, .awake).toMilliseconds() - t0;
        defer a.free(cancelled_json);
        try testing.expect(cancel_elapsed < 2_000);
        var parsed_cancel = try parseJson(a, cancelled_json);
        defer parsed_cancel.deinit();
        try testing.expect(parsed_cancel.value.object.get("cancelled").?.bool);
        try testing.expect(!parsed_cancel.value.object.get("timed_out").?.bool);

        // Pre-cancelled slot returns immediately with `cancelled: true`.
        const pre_json = try board.waitJson(a, 0, null, MAX_READ_LIMIT + 50, 30_000, &slot);
        defer a.free(pre_json);
        var parsed_pre = try parseJson(a, pre_json);
        defer parsed_pre.deinit();
        try testing.expect(parsed_pre.value.object.get("cancelled").?.bool);
    }

    // Zero timeout + null/empty mention returns timed_out immediately without sleeping.
    {
        const zero_json = try board.waitJson(a, 0, "", 10, 0, null);
        defer a.free(zero_json);
        var parsed_zero = try parseJson(a, zero_json);
        defer parsed_zero.deinit();
        try testing.expect(parsed_zero.value.object.get("timed_out").?.bool);
        try testing.expect(!parsed_zero.value.object.get("cancelled").?.bool);
    }

    // JSON escaping for quotes, backslashes, and control bytes in `readJson`.
    {
        var esc = try board.post("alice", "quote \" and slash \\ and newline\n\t\x01");
        defer esc.deinit(a);
        const esc_json = try board.readJson(a, 0, 10);
        defer a.free(esc_json);
        var parsed_esc = try parseJson(a, esc_json);
        defer parsed_esc.deinit();
        const msgs = parsed_esc.value.object.get("messages").?.array.items;
        try testing.expectEqual(@as(usize, 1), msgs.len);
        try testing.expectEqualStrings("quote \" and slash \\ and newline\n\t\x01", msgs[0].object.get("text").?.string);
    }

    {
        const t1 = std.Io.Timestamp.now(io, .awake).toMilliseconds();
        const st = try std.Thread.spawn(.{}, Shutter.run, .{Shutter{ .board = &board, .io = io }});
        defer st.join();
        const shutdown_json = try board.waitJson(a, 1, "coordinator", 10, 30_000, null);
        const shutdown_elapsed = std.Io.Timestamp.now(io, .awake).toMilliseconds() - t1;
        defer a.free(shutdown_json);
        try testing.expect(shutdown_elapsed < 2_000);
        var parsed_shutdown = try parseJson(a, shutdown_json);
        defer parsed_shutdown.deinit();
        try testing.expect(parsed_shutdown.value.object.get("cancelled").?.bool);
        try testing.expect(!parsed_shutdown.value.object.get("timed_out").?.bool);
        try testing.expectEqual(@as(usize, 0), parsed_shutdown.value.object.get("messages").?.array.items.len);
    }

    // Post after shutdown returns `error.ShuttingDown`.
    try testing.expectError(error.ShuttingDown, board.post("alice", "after shutdown"));
}

test "mcp_board: clear resets head to 0, wakes blocked waitJson immediately, and unreadInfo excludes self" {
    const a = testing.allocator;
    const io = testing.io;

    var board = Board.init(a, io);
    defer board.deinit();

    var p1 = try board.post("alice", "hello");
    p1.deinit(a);
    var p2 = try board.post("bob", "world");
    p2.deinit(a);

    const u_alice = board.unreadInfo(0, "alice");
    try testing.expectEqual(@as(u64, 2), u_alice.head);
    try testing.expectEqual(@as(usize, 1), u_alice.unread_from_others);
    const u_bob = board.unreadInfo(1, "bob");
    try testing.expectEqual(@as(usize, 0), u_bob.unread_from_others);

    const Clearer = struct {
        board: *Board,
        io: std.Io,
        dropped: std.atomic.Value(usize) = .init(0),
        fn run(self: *@This()) void {
            std.Io.sleep(self.io, .fromMilliseconds(25), .awake) catch {};
            self.dropped.store(self.board.clear(), .release);
        }
    };
    var clearer: Clearer = .{ .board = &board, .io = io };
    const t0 = std.Io.Timestamp.now(io, .awake).toMilliseconds();
    const ct = try std.Thread.spawn(.{}, Clearer.run, .{&clearer});
    var ct_joined = false;
    defer if (!ct_joined) ct.join();

    const wait_json = try board.waitJson(a, 2, "alice", 10, 30_000, null);
    const elapsed = std.Io.Timestamp.now(io, .awake).toMilliseconds() - t0;
    defer a.free(wait_json);
    try testing.expect(elapsed < 2_000);
    ct.join();
    ct_joined = true;
    try testing.expectEqual(@as(usize, 2), clearer.dropped.load(.acquire));

    var parsed = try parseJson(a, wait_json);
    defer parsed.deinit();
    try testing.expectEqual(@as(i64, 0), parsed.value.object.get("head").?.integer);
    try testing.expectEqual(@as(i64, 1), parsed.value.object.get("clear_gen").?.integer);
    try testing.expect(!parsed.value.object.get("timed_out").?.bool);
    try testing.expect(!parsed.value.object.get("cancelled").?.bool);
    try testing.expectEqual(@as(usize, 0), parsed.value.object.get("messages").?.array.items.len);

    // Wait with stale `since > head_seq` AFTER clear returns immediately with `head: 0` (does not block full timeout).
    {
        const t1 = std.Io.Timestamp.now(io, .awake).toMilliseconds();
        const stale_json = try board.waitJson(a, 5, "alice", 10, 30_000, null);
        const stale_elapsed = std.Io.Timestamp.now(io, .awake).toMilliseconds() - t1;
        defer a.free(stale_json);
        try testing.expect(stale_elapsed < 1_000);
        var sp = try parseJson(a, stale_json);
        defer sp.deinit();
        try testing.expectEqual(@as(i64, 0), sp.value.object.get("head").?.integer);
        try testing.expectEqual(@as(i64, 1), sp.value.object.get("clear_gen").?.integer);
        try testing.expect(!sp.value.object.get("timed_out").?.bool);
        try testing.expect(!sp.value.object.get("cancelled").?.bool);
    }

    // `unreadInfo` reports updated `clear_gen` after clear.
    try testing.expectEqual(@as(u64, 1), board.unreadInfo(0, "alice").clear_gen);

    // Next post starts fresh at seq 1.
    var p3 = try board.post("alice", "fresh");
    defer p3.deinit(a);
    try testing.expectEqual(@as(u64, 1), p3.seq);
    try testing.expectEqual(@as(u64, 1), p3.head);
}

test "mcp_board: clear_gen starts at 0, increments on clear, and appears in readJson and waitJson across clear plus reposts" {
    const a = testing.allocator;
    const io = testing.io;

    var board = Board.init(a, io);
    defer board.deinit();

    // Initial clear_gen is 0 in both readJson and waitJson.
    {
        const r0 = try board.readJson(a, 0, 10);
        defer a.free(r0);
        var pr0 = try parseJson(a, r0);
        defer pr0.deinit();
        try testing.expectEqual(@as(i64, 0), pr0.value.object.get("head").?.integer);
        try testing.expectEqual(@as(i64, 0), pr0.value.object.get("clear_gen").?.integer);
        try testing.expectEqual(@as(usize, 0), pr0.value.object.get("messages").?.array.items.len);

        const w0 = try board.waitJson(a, 0, null, 10, 0, null);
        defer a.free(w0);
        var pw0 = try parseJson(a, w0);
        defer pw0.deinit();
        try testing.expectEqual(@as(i64, 0), pw0.value.object.get("head").?.integer);
        try testing.expectEqual(@as(i64, 0), pw0.value.object.get("clear_gen").?.integer);
        try testing.expect(pw0.value.object.get("timed_out").?.bool);
        try testing.expect(!pw0.value.object.get("cancelled").?.bool);
    }

    var p1 = try board.post("alice", "old-1");
    p1.deinit(a);
    var p2 = try board.post("bob", "old-2");
    p2.deinit(a);

    // Before clear: head == 2, clear_gen == 0.
    {
        const r_pre = try board.readJson(a, 0, 10);
        defer a.free(r_pre);
        var pr = try parseJson(a, r_pre);
        defer pr.deinit();
        try testing.expectEqual(@as(i64, 2), pr.value.object.get("head").?.integer);
        try testing.expectEqual(@as(i64, 0), pr.value.object.get("clear_gen").?.integer);
        try testing.expectEqual(@as(usize, 2), pr.value.object.get("messages").?.array.items.len);
    }

    // Clear + immediate 2 reposts while a waiter is polling `since=2`:
    // waiter wakes promptly with `clear_gen == 1` even when `head` returns to 2.
    const ClearAndRepost = struct {
        board: *Board,
        io: std.Io,
        dropped: std.atomic.Value(usize) = .init(0),
        clear_gen: std.atomic.Value(u64) = .init(0),
        fn run(self: *@This()) void {
            std.Io.sleep(self.io, .fromMilliseconds(25), .awake) catch {};
            const res = self.board.clearWithGen();
            self.dropped.store(res.dropped, .release);
            self.clear_gen.store(res.clear_gen, .release);
            var n1 = self.board.post("carol", "new-1") catch return;
            n1.deinit(self.board.allocator);
            var n2 = self.board.post("dave", "new-2") catch return;
            n2.deinit(self.board.allocator);
        }
    };
    var worker: ClearAndRepost = .{ .board = &board, .io = io };
    const t0 = std.Io.Timestamp.now(io, .awake).toMilliseconds();
    const th = try std.Thread.spawn(.{}, ClearAndRepost.run, .{&worker});
    var th_joined = false;
    defer if (!th_joined) th.join();

    const w_clear = try board.waitJson(a, 2, "alice", 10, 30_000, null);
    const elapsed = std.Io.Timestamp.now(io, .awake).toMilliseconds() - t0;
    defer a.free(w_clear);
    try testing.expect(elapsed < 2_000);
    th.join();
    th_joined = true;

    try testing.expectEqual(@as(usize, 2), worker.dropped.load(.acquire));
    try testing.expectEqual(@as(u64, 1), worker.clear_gen.load(.acquire));
    {
        var pw = try parseJson(a, w_clear);
        defer pw.deinit();
        try testing.expectEqual(@as(i64, 1), pw.value.object.get("clear_gen").?.integer);
        try testing.expect(!pw.value.object.get("timed_out").?.bool);
        try testing.expect(!pw.value.object.get("cancelled").?.bool);
    }

    // After clear + 2 reposts, head == 2 and clear_gen == 1:
    // a client still polling `since=2` sees `messages == []` and `head == 2`,
    // yet detects the clear via `clear_gen == 1` in both `readJson` and `waitJson`.
    {
        const r_post = try board.readJson(a, 2, 10);
        defer a.free(r_post);
        var pr = try parseJson(a, r_post);
        defer pr.deinit();
        try testing.expectEqual(@as(i64, 2), pr.value.object.get("head").?.integer);
        try testing.expectEqual(@as(i64, 1), pr.value.object.get("clear_gen").?.integer);
        try testing.expectEqual(@as(usize, 0), pr.value.object.get("messages").?.array.items.len);

        const w_post = try board.waitJson(a, 2, "alice", 10, 0, null);
        defer a.free(w_post);
        var pw = try parseJson(a, w_post);
        defer pw.deinit();
        try testing.expectEqual(@as(i64, 2), pw.value.object.get("head").?.integer);
        try testing.expectEqual(@as(i64, 1), pw.value.object.get("clear_gen").?.integer);
        try testing.expect(pw.value.object.get("timed_out").?.bool);
        try testing.expect(!pw.value.object.get("cancelled").?.bool);
        try testing.expectEqual(@as(usize, 0), pw.value.object.get("messages").?.array.items.len);
    }

    // Subsequent clear() increments clear_gen to 2.
    try testing.expectEqual(@as(usize, 2), board.clear());
    {
        const r2 = try board.readJson(a, 0, 10);
        defer a.free(r2);
        var pr2 = try parseJson(a, r2);
        defer pr2.deinit();
        try testing.expectEqual(@as(i64, 0), pr2.value.object.get("head").?.integer);
        try testing.expectEqual(@as(i64, 2), pr2.value.object.get("clear_gen").?.integer);
        try testing.expectEqual(@as(usize, 0), pr2.value.object.get("messages").?.array.items.len);

        const w2 = try board.waitJson(a, 0, null, 10, 0, null);
        defer a.free(w2);
        var pw2 = try parseJson(a, w2);
        defer pw2.deinit();
        try testing.expectEqual(@as(i64, 0), pw2.value.object.get("head").?.integer);
        try testing.expectEqual(@as(i64, 2), pw2.value.object.get("clear_gen").?.integer);
    }
}
test "mcp_board: coordinator presence is online while a client is blocked on a coordinator wait" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    var board = Board.init(a, io);
    defer board.deinit();

    try std.testing.expect(!board.isCoordinatorOnline());
    try std.testing.expectEqual(@as(i64, 0), board.coordinatorLastSeenMs());

    // A non-coordinator mention wait never marks coordinator presence, even while blocking.
    {
        const other = try board.waitJson(a, 0, "alice", 10, 20, null);
        defer a.free(other);
        try std.testing.expect(!board.isCoordinatorOnline());
        try std.testing.expectEqual(@as(u32, 0), board.coordinator_waiters);
        try std.testing.expectEqual(@as(i64, 0), board.coordinatorLastSeenMs());
    }

    // A timeout_ms=0 coordinator wait returns immediately without flickering presence or last-seen.
    {
        const zero_wait = try board.waitJson(a, 0, "coordinator", 10, 0, null);
        defer a.free(zero_wait);
        try std.testing.expect(!board.isCoordinatorOnline());
        try std.testing.expectEqual(@as(u32, 0), board.coordinator_waiters);
        try std.testing.expectEqual(@as(i64, 0), board.coordinatorLastSeenMs());
    }

    // Spawn a real thread blocked on `@coordinator` wait and verify `isCoordinatorOnline() == true`
    // while it is parked, then wake it via a `@coordinator` post and confirm clean release.
    const Waiter = struct {
        board: *Board,
        a: std.mem.Allocator,
        ok: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),

        fn run(self: *@This()) void {
            const out = self.board.waitJson(self.a, 0, "coordinator", 10, 5_000, null) catch return;
            defer self.a.free(out);
            const parsed = parseJson(self.a, out) catch return;
            defer parsed.deinit();
            const timed_out = parsed.value.object.get("timed_out").?.bool;
            const cancelled = parsed.value.object.get("cancelled").?.bool;
            const msgs = parsed.value.object.get("messages").?.array.items;
            if (!timed_out and !cancelled and msgs.len == 1) {
                self.ok.store(true, .release);
            }
        }
    };

    var waiter = Waiter{ .board = &board, .a = a };
    const t = try std.Thread.spawn(.{}, Waiter.run, .{&waiter});

    // Wait up to 2s for the waiter thread to enter the condvar sleep.
    var saw_online = false;
    var wait_iters: usize = 0;
    while (wait_iters < 400) : (wait_iters += 1) {
        if (board.isCoordinatorOnline()) {
            saw_online = true;
            break;
        }
        std.Io.sleep(io, .fromMilliseconds(5), .awake) catch {};
    }
    try std.testing.expect(saw_online);
    try std.testing.expect(board.coordinatorLastSeenMs() > 0);
    const seen_while_waiting = board.coordinatorLastSeenMs();

    // Wake the coordinator waiter by posting a `@coordinator` mention.
    var wake = try board.post("alice", "@coordinator wake");
    defer wake.deinit(a);
    t.join();

    try std.testing.expect(waiter.ok.load(.acquire));
    try std.testing.expect(!board.isCoordinatorOnline());
    try std.testing.expectEqual(@as(u32, 0), board.coordinator_waiters);
    try std.testing.expect(board.coordinatorLastSeenMs() >= seen_while_waiting);

    // Posting as `coordinator` also updates the last-seen stamp without marking online.
    var p1 = try board.post("coordinator", "ack");
    defer p1.deinit(a);
    try std.testing.expect(board.coordinatorLastSeenMs() >= seen_while_waiting);
    try std.testing.expect(!board.isCoordinatorOnline());
}
