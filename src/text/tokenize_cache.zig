//! Per-LoadedModel LRU cache for `chat_mod.formatChat` results.
//!
//! Phase 4 #3 win: the long-prompt warm-reuse case spends ~240 ms re-
//! rendering and re-tokenizing a 1813-token prompt on every turn, only to
//! discover the KV cache already has it. The Metal prefill on a full hit
//! is ~30 ms, so tokenize is 7× the actual work. Memoizing the tokenize
//! result over a small LRU drops the second hit to a clone of the cached
//! buffer — sub-millisecond regardless of prompt length.
//!
//! The key is the rendered chat-template inputs written as bytes, found by their Wyhash digest and matched by the
//! bytes themselves, so two prompts whose digests collide never share tokens:
//!     - per message: role, content
//!     - per tool_call: name + arguments
//!     - tools_json (raw bytes; null contributes a sentinel)
//!     - tool_choice_instruction
//!     - enable_thinking flag
//!     - reasoning_effort string (dsv4 templates render it)
//!     - preserve_thinking (Qwen3.8 drops prior-turn thinking when false)
//! Image-bearing messages are intentionally excluded — the vision pipeline
//! re-injects per-request token positions and any cache hit there would
//! point at stale token IDs.
//!
//! Thread safety: a single mutex guards entries. HTTP handlers each run
//! on their own thread; lookups + inserts are short (memcpy + map ops),
//! so a coarse-grained lock is fine.

const std = @import("std");
const chat_mod = @import("../chat.zig");

pub const TokenizeCache = struct {
    /// Default cap on a single cached entry (key bytes + token IDs). Oversized prompts skip caching.
    pub const DEFAULT_MAX_ENTRY_BYTES: usize = 8 * 1024 * 1024;
    /// Default cap on serialized key bytes so multi-MB multi-turn misses abort in O(N_messages)
    /// with zero heap allocation or Wyhash churn (long prompts use `PromptTokCache` + `SegmentCache`).
    pub const DEFAULT_MAX_KEY_BYTES: usize = 512 * 1024;
    /// Default cap on total bytes retained across all resident entries.
    pub const DEFAULT_MAX_TOTAL_BYTES: usize = 16 * 1024 * 1024;

    allocator: std.mem.Allocator,
    /// Maximum entries kept resident. Past this, the least-recently-used
    /// entry is evicted on the next insert. 0 disables the cache entirely.
    capacity: u32,
    /// Maximum bytes for any single entry (key_bytes.len + tokens.len * @sizeOf(u32)).
    max_entry_bytes: usize = DEFAULT_MAX_ENTRY_BYTES,
    /// Maximum serialized key bytes built by callers before skipping exact-match lookup.
    max_key_bytes: usize = DEFAULT_MAX_KEY_BYTES,
    /// Maximum aggregate bytes across all resident entries.
    max_total_bytes: usize = DEFAULT_MAX_TOTAL_BYTES,
    /// Current aggregate bytes of all resident entries.
    total_bytes: usize = 0,
    /// `std.Io.Mutex` — the codebase uses this everywhere for cross-thread
    /// locking (HTTP request threads consult the cache while the inference
    /// thread services them). `.init` is the default unlocked state.
    mutex: std.Io.Mutex = .init,
    entries: std.ArrayListUnmanaged(Entry) = .empty,
    /// Monotonic counter; each lookup/insert bumps the matching entry's
    /// `last_used` so LRU eviction is well-defined under any ordering.
    counter: u64 = 0,

    pub const Entry = struct {
        key: u64,
        key_bytes: []u8,
        tokens: []u32,
        last_used: u64,
    };

    /// A render's inputs as bytes (`keyFor`), and their digest.
    pub const Key = struct {
        hash: u64,
        bytes: []u8,

        fn matches(self: Key, e: *const Entry) bool {
            return e.key == self.hash and std.mem.eql(u8, e.key_bytes, self.bytes);
        }
    };

    pub fn init(allocator: std.mem.Allocator, capacity: u32) TokenizeCache {
        return .{ .allocator = allocator, .capacity = capacity };
    }

    pub fn initWithBudget(allocator: std.mem.Allocator, capacity: u32, max_entry_bytes: usize, max_total_bytes: usize) TokenizeCache {
        return .{
            .allocator = allocator,
            .capacity = capacity,
            .max_entry_bytes = max_entry_bytes,
            .max_key_bytes = @min(DEFAULT_MAX_KEY_BYTES, max_entry_bytes),
            .max_total_bytes = max_total_bytes,
        };
    }

    pub fn entryBytes(key_len: usize, token_count: usize) usize {
        return key_len +| (token_count *| @sizeOf(u32));
    }

    pub fn deinit(self: *TokenizeCache) void {
        for (self.entries.items) |*e| {
            self.allocator.free(e.tokens);
            self.allocator.free(e.key_bytes);
        }
        self.entries.deinit(self.allocator);
        self.total_bytes = 0;
    }

    /// Compute the cache key for a chat-template render. Media pixels never
    /// reach the rendered text; where each media part renders does. The caller
    /// frees `bytes`.
    pub fn keyFor(
        allocator: std.mem.Allocator,
        messages: []const chat_mod.Message,
        tools_json: ?[]const u8,
        tool_choice_instruction: ?[]const u8,
        enable_thinking: bool,
        reasoning_effort: ?[]const u8,
        continue_final: bool,
        preserve_thinking: ?bool,
    ) error{OutOfMemory}!Key {
        return (try keyForCapped(allocator, messages, tools_json, tool_choice_instruction, enable_thinking, reasoning_effort, continue_final, preserve_thinking, std.math.maxInt(usize))).?;
    }

    /// Exact serialized key byte length computed in O(messages) with zero heap allocation,
    /// returning `null` if it would exceed `max_bytes`.
    fn serializedKeyLenCapped(
        messages: []const chat_mod.Message,
        tools_json: ?[]const u8,
        tool_choice_instruction: ?[]const u8,
        enable_thinking: bool,
        reasoning_effort: ?[]const u8,
        continue_final: bool,
        preserve_thinking: ?bool,
        max_bytes: usize,
    ) ?usize {
        var total: usize = 0;
        const add = struct {
            inline fn bytes(acc: *usize, n: usize, limit: usize) bool {
                if (n > limit or acc.* > limit - n) return false;
                acc.* += n;
                return true;
            }
            inline fn field(acc: *usize, s: []const u8, limit: usize) bool {
                return bytes(acc, @sizeOf(u64), limit) and bytes(acc, s.len, limit);
            }
        };
        for (messages) |m| {
            if (!add.field(&total, m.role, max_bytes)) return null;
            if (!add.bytes(&total, 1, max_bytes)) return null;
            if (!add.field(&total, m.content, max_bytes)) return null;
            if (!add.bytes(&total, 1, max_bytes)) return null;
            if (m.tool_call_id) |id| if (!add.field(&total, id, max_bytes)) return null;
            if (!add.bytes(&total, 1, max_bytes)) return null;
            if (m.reasoning_content) |rc| if (!add.field(&total, rc, max_bytes)) return null;
            if (!add.bytes(&total, 1, max_bytes)) return null;
            if (m.task) |task| if (!add.field(&total, task, max_bytes)) return null;
            if (!add.bytes(&total, 1, max_bytes)) return null;
            if (m.media_parts) |parts| for (parts) |part| {
                if (!add.bytes(&total, @sizeOf(@TypeOf(part.at)), max_bytes)) return null;
                if (!add.field(&total, @tagName(part.kind), max_bytes)) return null;
            };
            if (!add.bytes(&total, 1, max_bytes)) return null;
            if (m.tool_calls) |tcs| {
                for (tcs) |tc| {
                    if (!add.field(&total, tc.id, max_bytes)) return null;
                    if (!add.field(&total, tc.name, max_bytes)) return null;
                    if (!add.bytes(&total, 1, max_bytes)) return null;
                    if (!add.field(&total, tc.arguments, max_bytes)) return null;
                    if (!add.bytes(&total, 1, max_bytes)) return null;
                }
            }
            if (!add.bytes(&total, 1, max_bytes)) return null;
        }
        if (tools_json) |t| {
            if (!add.field(&total, t, max_bytes)) return null;
        } else if (!add.bytes(&total, "(no-tools)".len, max_bytes)) return null;
        if (!add.bytes(&total, 1, max_bytes)) return null;
        if (tool_choice_instruction) |t| {
            if (!add.field(&total, t, max_bytes)) return null;
        } else if (!add.bytes(&total, "(no-tc)".len, max_bytes)) return null;
        if (!add.bytes(&total, 1, max_bytes)) return null;
        if (!add.bytes(&total, if (enable_thinking) "thinking=on".len else "thinking=off".len, max_bytes)) return null;
        if (!add.bytes(&total, 1, max_bytes)) return null;
        if (reasoning_effort) |e| {
            if (!add.field(&total, e, max_bytes)) return null;
        } else if (!add.bytes(&total, "(no-effort)".len, max_bytes)) return null;
        if (!add.bytes(&total, 1, max_bytes)) return null;
        if (!add.bytes(&total, if (continue_final) "continue=on".len else "continue=off".len, max_bytes)) return null;
        if (!add.bytes(&total, 1, max_bytes)) return null;
        if (!add.bytes(&total, if (preserve_thinking) |p| (if (p) "preserve=on".len else "preserve=off".len) else "(no-preserve)".len, max_bytes)) return null;
        return total;
    }

    /// Like `keyFor`, but aborts in O(messages) with zero allocations if the serialized key would exceed `max_bytes`.
    pub fn keyForCapped(
        allocator: std.mem.Allocator,
        messages: []const chat_mod.Message,
        tools_json: ?[]const u8,
        tool_choice_instruction: ?[]const u8,
        enable_thinking: bool,
        reasoning_effort: ?[]const u8,
        continue_final: bool,
        preserve_thinking: ?bool,
        max_bytes: usize,
    ) error{OutOfMemory}!?Key {
        const exact_len = serializedKeyLenCapped(messages, tools_json, tool_choice_instruction, enable_thinking, reasoning_effort, continue_final, preserve_thinking, max_bytes) orelse return null;
        var list = std.ArrayList(u8).empty;
        errdefer list.deinit(allocator);
        try list.ensureTotalCapacityPrecise(allocator, exact_len);
        const h: Writer = .{ .list = &list, .allocator = allocator, .max_bytes = max_bytes };
        for (messages) |m| {
            h.field(m.role) catch |err| return if (err == error.KeyTooLarge) blk: {
                list.deinit(allocator);
                break :blk null;
            } else error.OutOfMemory;
            h.update("\x1f") catch |err| return if (err == error.KeyTooLarge) blk: {
                list.deinit(allocator);
                break :blk null;
            } else error.OutOfMemory;
            h.field(m.content) catch |err| return if (err == error.KeyTooLarge) blk: {
                list.deinit(allocator);
                break :blk null;
            } else error.OutOfMemory;
            h.update("\x1e") catch |err| return if (err == error.KeyTooLarge) blk: {
                list.deinit(allocator);
                break :blk null;
            } else error.OutOfMemory;
            if (m.tool_call_id) |id| h.field(id) catch |err| return if (err == error.KeyTooLarge) blk: {
                list.deinit(allocator);
                break :blk null;
            } else error.OutOfMemory;
            h.update("\x1e") catch |err| return if (err == error.KeyTooLarge) blk: {
                list.deinit(allocator);
                break :blk null;
            } else error.OutOfMemory;
            if (m.reasoning_content) |rc| h.field(rc) catch |err| return if (err == error.KeyTooLarge) blk: {
                list.deinit(allocator);
                break :blk null;
            } else error.OutOfMemory;
            h.update("\x1e") catch |err| return if (err == error.KeyTooLarge) blk: {
                list.deinit(allocator);
                break :blk null;
            } else error.OutOfMemory;
            // A task is a header token in some templates (V4.1): absent and
            // present must key apart, and so must two different tasks.
            if (m.task) |task| h.field(task) catch |err| return if (err == error.KeyTooLarge) blk: {
                list.deinit(allocator);
                break :blk null;
            } else error.OutOfMemory;
            h.update("\x1e") catch |err| return if (err == error.KeyTooLarge) blk: {
                list.deinit(allocator);
                break :blk null;
            } else error.OutOfMemory;
            if (m.media_parts) |parts| for (parts) |part| {
                h.update(std.mem.asBytes(&part.at)) catch |err| return if (err == error.KeyTooLarge) blk: {
                    list.deinit(allocator);
                    break :blk null;
                } else error.OutOfMemory;
                h.field(@tagName(part.kind)) catch |err| return if (err == error.KeyTooLarge) blk: {
                    list.deinit(allocator);
                    break :blk null;
                } else error.OutOfMemory;
            };
            h.update("\x1e") catch |err| return if (err == error.KeyTooLarge) blk: {
                list.deinit(allocator);
                break :blk null;
            } else error.OutOfMemory;
            if (m.tool_calls) |tcs| {
                for (tcs) |tc| {
                    h.field(tc.id) catch |err| return if (err == error.KeyTooLarge) blk: {
                        list.deinit(allocator);
                        break :blk null;
                    } else error.OutOfMemory;
                    h.field(tc.name) catch |err| return if (err == error.KeyTooLarge) blk: {
                        list.deinit(allocator);
                        break :blk null;
                    } else error.OutOfMemory;
                    h.update("\x1f") catch |err| return if (err == error.KeyTooLarge) blk: {
                        list.deinit(allocator);
                        break :blk null;
                    } else error.OutOfMemory;
                    h.field(tc.arguments) catch |err| return if (err == error.KeyTooLarge) blk: {
                        list.deinit(allocator);
                        break :blk null;
                    } else error.OutOfMemory;
                    h.update("\x1f") catch |err| return if (err == error.KeyTooLarge) blk: {
                        list.deinit(allocator);
                        break :blk null;
                    } else error.OutOfMemory;
                }
            }
            h.update("\x1d") catch |err| return if (err == error.KeyTooLarge) blk: {
                list.deinit(allocator);
                break :blk null;
            } else error.OutOfMemory;
        }
        h.appendTail(tools_json, tool_choice_instruction, enable_thinking, reasoning_effort, continue_final, preserve_thinking) catch |err| return if (err == error.KeyTooLarge) blk: {
            list.deinit(allocator);
            break :blk null;
        } else error.OutOfMemory;
        const bytes = try list.toOwnedSlice(allocator);
        return .{ .hash = std.hash.Wyhash.hash(0xC0DEC0DE, bytes), .bytes = bytes };
    }

    const Writer = struct {
        list: *std.ArrayList(u8),
        allocator: std.mem.Allocator,
        max_bytes: usize,

        const WriteError = error{ OutOfMemory, KeyTooLarge };

        fn update(w: Writer, bytes: []const u8) WriteError!void {
            if (bytes.len > w.max_bytes or w.list.items.len > w.max_bytes - bytes.len) return error.KeyTooLarge;
            try w.list.appendSlice(w.allocator, bytes);
        }

        fn field(w: Writer, value: []const u8) WriteError!void {
            const len: u64 = value.len;
            try w.update(std.mem.asBytes(&len));
            try w.update(value);
        }

        fn appendTail(
            h: Writer,
            tools_json: ?[]const u8,
            tool_choice_instruction: ?[]const u8,
            enable_thinking: bool,
            reasoning_effort: ?[]const u8,
            continue_final: bool,
            preserve_thinking: ?bool,
        ) WriteError!void {
            if (tools_json) |t| try h.field(t) else try h.update("(no-tools)");
            try h.update("\x1e");
            if (tool_choice_instruction) |t| try h.field(t) else try h.update("(no-tc)");
            try h.update("\x1e");
            try h.update(if (enable_thinking) "thinking=on" else "thinking=off");
            try h.update("\x1e");
            if (reasoning_effort) |e| try h.field(e) else try h.update("(no-effort)");
            try h.update("\x1e");
            try h.update(if (continue_final) "continue=on" else "continue=off");
            try h.update("\x1e");
            try h.update(if (preserve_thinking) |p| (if (p) "preserve=on" else "preserve=off") else "(no-preserve)");
        }
    };

    /// Return a freshly-allocated clone of the cached token IDs for `key`,
    /// or null on miss. Caller frees the returned slice.
    pub fn get(self: *TokenizeCache, io: std.Io, key: Key, allocator: std.mem.Allocator) !?[]u32 {
        if (self.capacity == 0) return null;
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        for (self.entries.items) |*e| {
            if (key.matches(e)) {
                self.counter += 1;
                e.last_used = self.counter;
                return try allocator.dupe(u32, e.tokens);
            }
        }
        return null;
    }

    /// Insert `tokens` under `key`, evicting LRU entries if at entry capacity or byte budget.
    /// Entries exceeding `max_entry_bytes` or `max_total_bytes` are skipped without evicting existing entries.
    /// The cache makes its own copy of `tokens` — caller retains ownership of the input slice.
    pub fn put(self: *TokenizeCache, io: std.Io, key: Key, tokens: []const u32) !void {
        if (self.capacity == 0) return;
        const size = entryBytes(key.bytes.len, tokens.len);
        if (size > self.max_entry_bytes or size > self.max_total_bytes) return;
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        // Skip if already present (rare race: two requests with same key
        // both miss + both put). Either copy is fine; keep the first.
        for (self.entries.items) |*e| {
            if (key.matches(e)) {
                self.counter += 1;
                e.last_used = self.counter;
                return;
            }
        }
        const owned = try self.allocator.dupe(u32, tokens);
        errdefer self.allocator.free(owned);
        const key_bytes = try self.allocator.dupe(u8, key.bytes);
        errdefer self.allocator.free(key_bytes);
        while (self.entries.items.len > 0 and
            (self.entries.items.len >= self.capacity or self.total_bytes +| size > self.max_total_bytes))
        {
            var lru_idx: usize = 0;
            var lru_used: u64 = self.entries.items[0].last_used;
            for (self.entries.items, 0..) |*e, i| {
                if (e.last_used < lru_used) {
                    lru_used = e.last_used;
                    lru_idx = i;
                }
            }
            const victim = self.entries.swapRemove(lru_idx);
            self.total_bytes -|= entryBytes(victim.key_bytes.len, victim.tokens.len);
            self.allocator.free(victim.tokens);
            self.allocator.free(victim.key_bytes);
        }
        try self.entries.ensureUnusedCapacity(self.allocator, 1);
        self.counter += 1;
        self.entries.appendAssumeCapacity(.{ .key = key.hash, .key_bytes = key_bytes, .tokens = owned, .last_used = self.counter });
        self.total_bytes += size;
    }
};

test "TokenizeCache key stability" {
    const allocator = std.testing.allocator;
    const m1 = [_]chat_mod.Message{
        .{ .role = "user", .content = "hello world" },
    };
    const m2 = [_]chat_mod.Message{
        .{ .role = "user", .content = "hello world" },
    };
    const m3 = [_]chat_mod.Message{
        .{ .role = "user", .content = "hello world!" }, // different content
    };
    const k1 = (try testKey(&m1, null, null, false, null, false, null));
    const k2 = (try testKey(&m2, null, null, false, null, false, null));
    const k3 = (try testKey(&m3, null, null, false, null, false, null));
    try std.testing.expectEqual(k1, k2);
    try std.testing.expect(k1 != k3);
    _ = allocator;
}

test "TokenizeCache key distinguishes assistant reasoning_content" {
    // reasoning_content changes the rendered prompt for templates that
    // persist reasoning across turns — two histories differing
    // only in reasoning must not collide on one cached tokenization.
    const m1 = [_]chat_mod.Message{
        .{ .role = "assistant", .content = "4" },
    };
    const m2 = [_]chat_mod.Message{
        .{ .role = "assistant", .content = "4", .reasoning_content = "two plus two is four" },
    };
    const k1 = (try testKey(&m1, null, null, true, null, false, null));
    const k2 = (try testKey(&m2, null, null, true, null, false, null));
    try std.testing.expect(k1 != k2);
}

test "TokenizeCache key distinguishes a message's task" {
    // The V4.1 template renders a task as its own header token: two histories
    // differing only in the task must not share a cached tokenization.
    const plain = [_]chat_mod.Message{
        .{ .role = "user", .content = "hello" },
    };
    const query = [_]chat_mod.Message{
        .{ .role = "user", .content = "hello", .task = "query" },
    };
    const domain = [_]chat_mod.Message{
        .{ .role = "user", .content = "hello", .task = "domain" },
    };
    const k_plain = (try testKey(&plain, null, null, false, null, false, null));
    const k_query = (try testKey(&query, null, null, false, null, false, null));
    const k_domain = (try testKey(&domain, null, null, false, null, false, null));
    try std.testing.expect(k_plain != k_query);
    // Six instructions render six different prompts.
    try std.testing.expect(k_query != k_domain);
}

test "TokenizeCache key distinguishes reasoning_effort" {
    // dsv4 templates render the mapped effort (high/max prepend a preamble) —
    // a request at effort "high" must never hit the tokenization cached for
    // the same messages at the default effort.
    const m = [_]chat_mod.Message{
        .{ .role = "user", .content = "prove it rigorously" },
    };
    const k_default = (try testKey(&m, null, null, true, null, false, null));
    const k_high = (try testKey(&m, null, null, true, "high", false, null));
    const k_max = (try testKey(&m, null, null, true, "max", false, null));
    try std.testing.expect(k_default != k_high);
    try std.testing.expect(k_high != k_max);
}

test "keyFor: a continuation does not share a key with the same messages as history" {
    // The trailing assistant renders as a PREFILL under continuation and as
    // history without it — same messages, different prompt. Colliding here
    // serves one request the other's tokens.
    const m = [_]chat_mod.Message{
        .{ .role = "user", .content = "count to three" },
        .{ .role = "assistant", .content = "one, two," },
    };
    const plain = (try testKey(&m, null, null, true, null, false, null));
    const cont = (try testKey(&m, null, null, true, null, true, null));
    try std.testing.expect(plain != cont);
}

test "TokenizeCache.keyFor separates the preserve_thinking arms" {
    // Off drops prior-turn thinking from the prompt: the same messages render
    // three ways, and each must keep its own tokens.
    const m = [_]chat_mod.Message{
        .{ .role = "user", .content = "q1" },
        .{ .role = "assistant", .content = "a1", .reasoning_content = "r1" },
        .{ .role = "user", .content = "q2" },
    };
    const absent = (try testKey(&m, null, null, true, null, false, null));
    const on = (try testKey(&m, null, null, true, null, false, true));
    const off = (try testKey(&m, null, null, true, null, false, false));
    try std.testing.expect(absent != on and absent != off and on != off);
}

test "TokenizeCache get/put + LRU eviction" {
    // Use the test-driver's io. std.Io.Threaded(.init) is the standard
    // single-threaded test rig that backs the std.Io.Mutex futex.
    var io_impl: std.Io.Threaded = .init(std.testing.allocator, .{});
    defer io_impl.deinit();
    const io = io_impl.io();

    var c = TokenizeCache.init(std.testing.allocator, 2);
    defer c.deinit();
    const a = [_]u32{ 1, 2, 3 };
    const b = [_]u32{ 4, 5, 6 };
    const cc = [_]u32{ 7, 8, 9 };
    try c.put(io, keyOf("A"), &a);
    try c.put(io, keyOf("B"), &b);
    // touch A so B is LRU
    if (try c.get(io, keyOf("A"), std.testing.allocator)) |got| std.testing.allocator.free(got);
    try c.put(io, keyOf("C"), &cc);
    // B evicted, A and C present
    try std.testing.expectEqual(@as(usize, 2), c.entries.items.len);
    const got_a = try c.get(io, keyOf("A"), std.testing.allocator) orelse return error.TestExpectedHit;
    defer std.testing.allocator.free(got_a);
    try std.testing.expectEqualSlices(u32, &a, got_a);
    try std.testing.expect((try c.get(io, keyOf("B"), std.testing.allocator)) == null);
}

test "TokenizeCache key keeps separator bytes inside their fields" {
    const a = [_]chat_mod.Message{.{ .role = "assistant", .content = "x\x1ey", .tool_call_id = "z" }};
    const b = [_]chat_mod.Message{.{ .role = "assistant", .content = "x", .tool_call_id = "y\x1ez" }};
    try std.testing.expect((try testKey(&a, null, null, false, null, false, null)) !=
        (try testKey(&b, null, null, false, null, false, null)));
}

test "TokenizeCache key includes tool call IDs" {
    const calls_a = [_]chat_mod.ToolCall{.{ .id = "call_a", .name = "lookup", .arguments = "{}" }};
    const calls_b = [_]chat_mod.ToolCall{.{ .id = "call_b", .name = "lookup", .arguments = "{}" }};
    const a = [_]chat_mod.Message{.{ .role = "assistant", .content = "", .tool_calls = &calls_a }};
    const b = [_]chat_mod.Message{.{ .role = "assistant", .content = "", .tool_calls = &calls_b }};
    try std.testing.expect((try testKey(&a, null, null, false, null, false, null)) !=
        (try testKey(&b, null, null, false, null, false, null)));
}

test "TokenizeCache: a hit is the same key bytes, never only the same hash" {
    const a = std.testing.allocator;
    var cache = TokenizeCache.init(a, 4);
    defer cache.deinit();
    const io = std.testing.io;
    var put_bytes = "first prompt".*;
    var other_bytes = "other prompt".*;
    try cache.put(io, .{ .hash = 7, .bytes = &put_bytes }, &.{ 1, 2, 3 });
    try std.testing.expectEqual(@as(?[]u32, null), try cache.get(io, .{ .hash = 7, .bytes = &other_bytes }, a));
    const hit = (try cache.get(io, .{ .hash = 7, .bytes = &put_bytes }, a)).?;
    defer a.free(hit);
    try std.testing.expectEqualSlices(u32, &.{ 1, 2, 3 }, hit);
}

test "M-47: TokenizeCache bounds per-entry and total byte usage and keyForCapped aborts oversized keys" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    // Budget: max 32 bytes per entry, max 48 bytes total across up to 4 entries.
    var cache = TokenizeCache.initWithBudget(a, 4, 32, 48);
    defer cache.deinit();

    const k1 = keyOf("12345678"); // 8 key bytes + 4*4 = 24 bytes
    const k2 = keyOf("abcdefgh"); // 8 key bytes + 4*4 = 24 bytes -> total 48 bytes
    const k3 = keyOf("ijklmnop"); // 8 key bytes + 4*4 = 24 bytes -> must evict k1
    const big_tokens = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9 }; // 36 token bytes > 32 max_entry_bytes

    try cache.put(io, k1, &.{ 1, 2, 3, 4 });
    try cache.put(io, k2, &.{ 5, 6, 7, 8 });
    try std.testing.expectEqual(@as(usize, 2), cache.entries.items.len);
    try std.testing.expectEqual(@as(usize, 48), cache.total_bytes);

    // Oversized entry is skipped without evicting k1 or k2.
    try cache.put(io, keyOf("big"), &big_tokens);
    try std.testing.expectEqual(@as(usize, 2), cache.entries.items.len);
    try std.testing.expectEqual(@as(usize, 48), cache.total_bytes);

    // Touch k1 so k2 becomes LRU; inserting k3 must evict k2 to stay within max_total_bytes.
    const hit1 = (try cache.get(io, k1, a)).?;
    defer a.free(hit1);
    try cache.put(io, k3, &.{ 9, 10, 11, 12 });
    try std.testing.expectEqual(@as(usize, 2), cache.entries.items.len);
    try std.testing.expect(cache.total_bytes <= 48);
    try std.testing.expectEqual(@as(?[]u32, null), try cache.get(io, k2, a));
    const hit3 = (try cache.get(io, k3, a)).?;
    defer a.free(hit3);
    try std.testing.expectEqualSlices(u32, &.{ 9, 10, 11, 12 }, hit3);

    // keyForCapped returns null with ZERO allocations when serialized key exceeds max_bytes.
    const long_msg = [_]chat_mod.Message{.{ .role = "user", .content = "this message easily exceeds a tiny cap" }};
    var failing = std.testing.FailingAllocator.init(a, .{ .fail_index = 0 });
    const capped = try TokenizeCache.keyForCapped(failing.allocator(), &long_msg, null, null, false, null, false, null, 16);
    try std.testing.expectEqual(@as(?TokenizeCache.Key, null), capped);
}

test "C7: TokenizeCache DEFAULT_MAX_KEY_BYTES skips multi-MB miss key copy with zero heap allocations" {
    const a = std.testing.allocator;
    const big = try a.alloc(u8, TokenizeCache.DEFAULT_MAX_KEY_BYTES + 1024);
    defer a.free(big);
    @memset(big, 'x');
    const msgs = [_]chat_mod.Message{.{ .role = "user", .content = big }};
    var failing = std.testing.FailingAllocator.init(a, .{ .fail_index = 0 });
    const res = try TokenizeCache.keyForCapped(failing.allocator(), &msgs, null, null, true, "high", false, false, TokenizeCache.DEFAULT_MAX_KEY_BYTES);
    try std.testing.expectEqual(@as(?TokenizeCache.Key, null), res);

    // Keys within DEFAULT_MAX_KEY_BYTES still serialize with exact length and bit-exact round-trip.
    const small_msgs = [_]chat_mod.Message{.{ .role = "user", .content = "exact key parity check" }};
    const k_uncapped = try TokenizeCache.keyFor(a, &small_msgs, "{\"a\":1}", "auto", true, "low", false, true);
    defer a.free(k_uncapped.bytes);
    const k_capped = (try TokenizeCache.keyForCapped(a, &small_msgs, "{\"a\":1}", "auto", true, "low", false, true, TokenizeCache.DEFAULT_MAX_KEY_BYTES)).?;
    defer a.free(k_capped.bytes);
    try std.testing.expectEqual(k_uncapped.hash, k_capped.hash);
    try std.testing.expectEqualSlices(u8, k_uncapped.bytes, k_capped.bytes);
}

pub fn testKey(messages: []const chat_mod.Message, tools_json: ?[]const u8, tool_choice_instruction: ?[]const u8, enable_thinking: bool, reasoning_effort: ?[]const u8, continue_final: bool, preserve_thinking: ?bool) !u64 {
    const key = try TokenizeCache.keyFor(std.testing.allocator, messages, tools_json, tool_choice_instruction, enable_thinking, reasoning_effort, continue_final, preserve_thinking);
    defer std.testing.allocator.free(key.bytes);
    return key.hash;
}

fn keyOf(comptime name: []const u8) TokenizeCache.Key {
    const bytes = struct {
        var b = name.*;
    };
    return .{ .hash = name[0], .bytes = &bytes.b };
}

test "ChatConfig.compile leaves compiled null and leaks nothing on OOM" {
    const Runner = struct {
        fn run(gpa: std.mem.Allocator) !void {
            var cfg = chat_mod.ChatConfig{
                .chat_template = "{% for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor %}{% if add_generation_prompt %}assistant: {% endif %}",
                .bos_token = null,
                .eos_token = null,
                .add_bos_token = false,
                .allocator = gpa,
            };
            cfg.compile() catch |e| {
                try std.testing.expectEqual(@as(?*chat_mod.Compiled, null), cfg.compiled);
                return e;
            };
            cfg.dropCompiled();
        }
    };
    try std.testing.checkAllAllocationFailures(std.testing.allocator, Runner.run, .{});
}
