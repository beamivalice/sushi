//! Token ids of prompt segments, per loaded model. A segment is the text between two specials the encoder
//! recognised (`Tokenizer.encodeSpans`): its ids are a function of its bytes alone, so an agent turn, which renders
//! every earlier turn again, encodes only what it has not seen. Bounded in bytes, least recently used out first;
//! every thread that formats a prompt shares it under one lock. Pageable host memory: reported in `cache_stats`,
//! never billed against the wired limit (docs/engine-memory-admission.md).
const std = @import("std");
const cache_stats = @import("../cache_stats.zig");

/// What one model's cache may hold: segment bytes, their ids and each entry's bookkeeping.
pub const default_budget: usize = 64 << 20;
/// A shorter segment encodes faster than a lookup costs.
pub const min_segment: usize = 32;
/// One map slot: the key slice, the node pointer and the slot's metadata byte.
const slot_bytes: usize = @sizeOf([]const u8) + @sizeOf(*anyopaque) + 1;
/// Bookkeeping per entry, billed beside its bytes and ids: its node, and eight map slots. The map keeps at most
/// four slots per entry (it grows at 80% load to a power of two, and `rebuild` shrinks it), and while it grows or is
/// rebuilt the old and new slot arrays live together.
const entry_overhead: usize = @sizeOf(SegmentCache.Node) + 8 * slot_bytes;

pub const SegmentCache = struct {
    gpa: std.mem.Allocator,
    budget: usize,
    mu: std.Io.Mutex = .init,
    map: std.StringHashMapUnmanaged(*Node) = .empty,
    /// SLRU probationary tier (1-hit segments, MRU at `prob_head`, LRU at `prob_tail`).
    prob_head: ?*Node = null,
    prob_tail: ?*Node = null,
    prob_used: usize = 0,
    /// SLRU protected tier (segments hit >= 2 times, capped at 75% of `budget`, MRU at `prot_head`, LRU at `prot_tail`).
    prot_head: ?*Node = null,
    prot_tail: ?*Node = null,
    prot_used: usize = 0,
    used: usize = 0,
    /// Entries removed since the map was last built: each left a tombstone that a miss probes past.
    dead: usize = 0,

    const Node = struct {
        key: []u8,
        ids: []u32,
        prev: ?*Node = null,
        next: ?*Node = null,
        protected: bool = false,
    };

    pub fn init(gpa: std.mem.Allocator, budget: usize) SegmentCache {
        return .{ .gpa = gpa, .budget = budget };
    }

    pub fn deinit(self: *SegmentCache) void {
        self.dropAll();
        self.map.deinit(self.gpa);
    }

    fn lock(self: *SegmentCache) std.Io {
        const io = std.Io.Threaded.global_single_threaded.io();
        self.mu.lockUncancelable(io);
        return io;
    }

    fn cost(key_len: usize, ids_len: usize) usize {
        return key_len + ids_len * @sizeOf(u32) + entry_overhead;
    }

    /// Maximum single-entry byte budget: up to a quarter of the cache (16 MiB at default 64 MiB),
    /// allowing large system prompts / repo dumps to cache while still preventing one segment from emptying the cache.
    pub fn maxEntryBytes(self: *const SegmentCache) usize {
        return self.budget / 4;
    }

    fn protectedCap(self: *const SegmentCache) usize {
        return (self.budget * 3) / 4;
    }

    /// Appends the ids of `segment` to `out` and says so, or leaves `out` as it was on a miss.
    pub fn appendIds(self: *SegmentCache, out_gpa: std.mem.Allocator, out: *std.ArrayList(u32), segment: []const u8) !bool {
        // Never kept, so never looked up or counted.
        if (cost(segment.len, 0) > self.maxEntryBytes()) return false;
        const io = self.lock();
        defer self.mu.unlock(io);
        const node = self.map.get(segment) orelse {
            cache_stats.shared().process.recordTokenLookup(false);
            return false;
        };
        try out.appendSlice(out_gpa, node.ids);
        self.touchHitLocked(node);
        cache_stats.shared().process.recordTokenLookup(true);
        return true;
    }

    /// Keeps `segment`'s `ids`; a segment already held, or one too large for the budget, is left out.
    pub fn put(self: *SegmentCache, segment: []const u8, ids: []const u32) !void {
        const need = cost(segment.len, ids.len);
        if (need > self.maxEntryBytes()) return;
        const io = self.lock();
        defer self.mu.unlock(io);
        if (self.map.contains(segment)) return;
        while (self.used + need > self.budget) {
            const victim = self.prob_tail orelse self.prot_tail orelse break;
            self.drop(victim, true);
        }
        if (self.dead > self.map.count() / 4 + 32 or self.map.capacity() > 4 * self.map.count() + 64) self.rebuild();
        const node = try self.gpa.create(Node);
        errdefer self.gpa.destroy(node);
        const key = try self.gpa.dupe(u8, segment);
        errdefer self.gpa.free(key);
        const owned = try self.gpa.dupe(u32, ids);
        errdefer self.gpa.free(owned);
        try self.map.put(self.gpa, key, node);
        node.* = .{ .key = key, .ids = owned, .protected = false };
        self.pushFrontProb(node);
        self.prob_used += need;
        self.grow(need);
    }

    /// The map built again from the live entries: no tombstones, and no more slots than they need.
    fn rebuild(self: *SegmentCache) void {
        var fresh: std.StringHashMapUnmanaged(*Node) = .empty;
        // Short of memory, the old map serves on; the next put tries again.
        fresh.ensureTotalCapacity(self.gpa, self.map.count() + 1) catch return;
        var it = self.prot_head;
        while (it) |node| : (it = node.next) fresh.putAssumeCapacityNoClobber(node.key, node);
        it = self.prob_head;
        while (it) |node| : (it = node.next) fresh.putAssumeCapacityNoClobber(node.key, node);
        self.map.deinit(self.gpa);
        self.map = fresh;
        self.dead = 0;
    }

    /// Forgets every segment, beside threads that are encoding through the cache.
    pub fn clear(self: *SegmentCache) void {
        const io = self.lock();
        defer self.mu.unlock(io);
        self.dropAll();
    }

    fn dropAll(self: *SegmentCache) void {
        while (self.prob_tail) |node| self.drop(node, false);
        while (self.prot_tail) |node| self.drop(node, false);
    }

    /// Bytes held now.
    pub fn bytes(self: *SegmentCache) usize {
        const io = self.lock();
        defer self.mu.unlock(io);
        return self.used;
    }

    fn grow(self: *SegmentCache, n: usize) void {
        self.used += n;
        cache_stats.shared().process.addTokenBytes(@intCast(n));
    }

    fn touchHitLocked(self: *SegmentCache, node: *Node) void {
        const n = cost(node.key.len, node.ids.len);
        if (node.protected) {
            self.unlinkProt(node);
            self.pushFrontProt(node);
            return;
        }
        const prot_cap = self.protectedCap();
        if (n <= prot_cap) {
            self.unlinkProb(node);
            self.prob_used -= n;
            node.protected = true;
            self.pushFrontProt(node);
            self.prot_used += n;
            while (self.prot_used > prot_cap) {
                const demoted = self.prot_tail orelse break;
                if (demoted == node) break;
                const dn = cost(demoted.key.len, demoted.ids.len);
                self.unlinkProt(demoted);
                self.prot_used -= dn;
                demoted.protected = false;
                self.pushFrontProb(demoted);
                self.prob_used += dn;
            }
        } else {
            self.unlinkProb(node);
            self.pushFrontProb(node);
        }
    }

    fn drop(self: *SegmentCache, node: *Node, evicted: bool) void {
        const n = cost(node.key.len, node.ids.len);
        _ = self.map.remove(node.key);
        self.dead += 1;
        if (node.protected) {
            self.unlinkProt(node);
            self.prot_used -= n;
        } else {
            self.unlinkProb(node);
            self.prob_used -= n;
        }
        self.used -= n;
        cache_stats.shared().process.addTokenBytes(-@as(i64, @intCast(n)));
        if (evicted) cache_stats.shared().process.recordTokenEviction();
        self.gpa.free(node.key);
        self.gpa.free(node.ids);
        self.gpa.destroy(node);
    }

    fn unlinkProb(self: *SegmentCache, node: *Node) void {
        if (node.prev) |p| p.next = node.next else self.prob_head = node.next;
        if (node.next) |nx| nx.prev = node.prev else self.prob_tail = node.prev;
        node.prev = null;
        node.next = null;
    }

    fn pushFrontProb(self: *SegmentCache, node: *Node) void {
        node.next = self.prob_head;
        if (self.prob_head) |h| h.prev = node else self.prob_tail = node;
        self.prob_head = node;
    }

    fn unlinkProt(self: *SegmentCache, node: *Node) void {
        if (node.prev) |p| p.next = node.next else self.prot_head = node.next;
        if (node.next) |nx| nx.prev = node.prev else self.prot_tail = node.prev;
        node.prev = null;
        node.next = null;
    }

    fn pushFrontProt(self: *SegmentCache, node: *Node) void {
        node.next = self.prot_head;
        if (self.prot_head) |h| h.prev = node else self.prot_tail = node;
        self.prot_head = node;
    }
};

const testing = std.testing;

fn idsOf(c: *SegmentCache, segment: []const u8) !?[]u32 {
    var out = std.ArrayList(u32).empty;
    errdefer out.deinit(testing.allocator);
    if (!try c.appendIds(testing.allocator, &out, segment)) return null;
    return try out.toOwnedSlice(testing.allocator);
}

test "segment cache: what it holds never passes its budget, whatever the client sends" {
    const one = SegmentCache.cost(40, 10);
    var c = SegmentCache.init(testing.allocator, one * 16);
    defer c.deinit();
    var key: [40]u8 = undefined;
    for (0..1000) |i| {
        @memset(&key, 'a');
        _ = std.fmt.bufPrint(&key, "{d}", .{i}) catch unreachable;
        try c.put(&key, &(@as([10]u32, @splat(@intCast(i)))));
        try testing.expect(c.bytes() <= c.budget);
    }
    // A segment past a quarter of the budget is not kept, and pushes nothing out.
    const held = c.bytes();
    const huge = try testing.allocator.alloc(u8, one * 4 + 1);
    defer testing.allocator.free(huge);
    @memset(huge, 'z');
    try c.put(huge, &.{1});
    try testing.expectEqual(held, c.bytes());
    try testing.expect((try idsOf(&c, huge)) == null);
}

test "segment cache: a full cache drops the segment used least recently, and a hit counts as a use" {
    const one = SegmentCache.cost(2, 1);
    var c = SegmentCache.init(testing.allocator, one * 16);
    defer c.deinit();
    var keys: [17][2]u8 = undefined;
    for (&keys, 0..) |*k, i| k.* = .{ 'k', @intCast('A' + i) };
    for (keys[0..16], 0..) |*k, i| try c.put(k, &.{@intCast(i)});
    const first = (try idsOf(&c, &keys[0])).?;
    defer testing.allocator.free(first);
    try testing.expectEqualSlices(u32, &.{0}, first);
    try c.put(&keys[16], &.{16});
    // The second was used least recently: it goes; the first, touched by the hit, stays, and so does the rest.
    try testing.expect((try idsOf(&c, &keys[1])) == null);
    for ([_]usize{ 0, 2, 15, 16 }) |i| {
        const got = (try idsOf(&c, &keys[i])).?;
        defer testing.allocator.free(got);
        try testing.expectEqualSlices(u32, &.{@intCast(i)}, got);
    }
}

test "segment cache: clear drops everything and gives the bytes back to the gauge" {
    const before = cache_stats.shared().process.snapshot().token_bytes;
    var c = SegmentCache.init(testing.allocator, 1 << 20);
    try c.put("segment one", &.{ 1, 2 });
    try c.put("segment two", &.{3});
    try testing.expect(cache_stats.shared().process.snapshot().token_bytes > before);
    c.deinit();
    try testing.expectEqual(before, cache_stats.shared().process.snapshot().token_bytes);
}

test "segment cache: a miss stays a short probe after the cache has turned over many times" {
    const one = SegmentCache.cost(32, 1);
    var c = SegmentCache.init(testing.allocator, one * 256);
    defer c.deinit();
    var key: [32]u8 = undefined;
    for (0..12_500) |i| {
        _ = std.fmt.bufPrint(&key, "{d:0>32}", .{i}) catch unreachable;
        try c.put(&key, &.{@intCast(i & 0xffff)});
    }
    // A lookup probes until a free slot: a map whose removals left only tombstones scans all of it on every miss.
    const cap = c.map.capacity();
    var free: usize = 0;
    for (c.map.metadata.?[0..cap]) |m| free += @intFromBool(m.isFree());
    try testing.expect(free >= cap / 4);
}

/// Counts the bytes its child holds for the cache, as requested.
const Counting = struct {
    child: std.mem.Allocator,
    live: usize = 0,
    peak: usize = 0,

    fn allocator(self: *Counting) std.mem.Allocator {
        return .{ .ptr = self, .vtable = &.{ .alloc = alloc, .resize = resize, .remap = remap, .free = free } };
    }
    fn note(self: *Counting, add: usize, sub: usize) void {
        self.live = self.live + add - sub;
        self.peak = @max(self.peak, self.live);
    }
    fn alloc(ctx: *anyopaque, len: usize, al: std.mem.Alignment, ra: usize) ?[*]u8 {
        const self: *Counting = @ptrCast(@alignCast(ctx));
        const p = self.child.rawAlloc(len, al, ra) orelse return null;
        self.note(len, 0);
        return p;
    }
    fn resize(ctx: *anyopaque, mem: []u8, al: std.mem.Alignment, new_len: usize, ra: usize) bool {
        const self: *Counting = @ptrCast(@alignCast(ctx));
        if (!self.child.rawResize(mem, al, new_len, ra)) return false;
        self.note(new_len, mem.len);
        return true;
    }
    fn remap(ctx: *anyopaque, mem: []u8, al: std.mem.Alignment, new_len: usize, ra: usize) ?[*]u8 {
        const self: *Counting = @ptrCast(@alignCast(ctx));
        const p = self.child.rawRemap(mem, al, new_len, ra) orelse return null;
        self.note(new_len, mem.len);
        return p;
    }
    fn free(ctx: *anyopaque, mem: []u8, al: std.mem.Alignment, ra: usize) void {
        const self: *Counting = @ptrCast(@alignCast(ctx));
        self.child.rawFree(mem, al, ra);
        self.note(0, mem.len);
    }
};

test "segment cache: everything it allocates stays within its budget, the map's own slots included" {
    var counting: Counting = .{ .child = testing.allocator };
    const budget: usize = 256 << 10;
    var c = SegmentCache.init(counting.allocator(), budget);
    // Many short segments grow the map; long ones after them must not find the map's slots unbilled.
    var key: [32]u8 = undefined;
    for (0..4_000) |i| {
        _ = std.fmt.bufPrint(&key, "{d:0>32}", .{i}) catch unreachable;
        try c.put(&key, &.{@intCast(i & 0xffff)});
    }
    var big: [3072]u8 = undefined;
    const ids: [768]u32 = @splat(7);
    for (0..250) |i| {
        @memset(&big, 'x');
        _ = std.fmt.bufPrint(&big, "{d}", .{i}) catch unreachable;
        try c.put(&big, &ids);
    }
    const peak = counting.peak;
    c.deinit();
    try testing.expectEqual(@as(usize, 0), counting.live);
    try testing.expect(peak <= budget);
}

/// Fails each allocation and growing remap with odds 1 in `rate` (0: never).
const RandomFail = struct {
    child: std.mem.Allocator,
    rng: std.Random.DefaultPrng,
    rate: u32 = 0,

    fn allocator(self: *RandomFail) std.mem.Allocator {
        return .{ .ptr = self, .vtable = &.{ .alloc = alloc, .resize = resize, .remap = remap, .free = free } };
    }
    fn fails(self: *RandomFail) bool {
        return self.rate > 0 and self.rng.random().uintLessThan(u32, self.rate) == 0;
    }
    fn alloc(ctx: *anyopaque, len: usize, al: std.mem.Alignment, ra: usize) ?[*]u8 {
        const self: *RandomFail = @ptrCast(@alignCast(ctx));
        return if (self.fails()) null else self.child.rawAlloc(len, al, ra);
    }
    fn resize(ctx: *anyopaque, mem: []u8, al: std.mem.Alignment, new_len: usize, ra: usize) bool {
        const self: *RandomFail = @ptrCast(@alignCast(ctx));
        return self.child.rawResize(mem, al, new_len, ra);
    }
    fn remap(ctx: *anyopaque, mem: []u8, al: std.mem.Alignment, new_len: usize, ra: usize) ?[*]u8 {
        const self: *RandomFail = @ptrCast(@alignCast(ctx));
        if (new_len > mem.len and self.fails()) return null;
        return self.child.rawRemap(mem, al, new_len, ra);
    }
    fn free(ctx: *anyopaque, mem: []u8, al: std.mem.Alignment, ra: usize) void {
        const self: *RandomFail = @ptrCast(@alignCast(ctx));
        self.child.rawFree(mem, al, ra);
    }
};

/// Both SLRU lists run both ways, every node is the map's, and the bytes add up within the budget.
fn expectConsistent(c: *SegmentCache) !void {
    var n: usize = 0;
    var prob_sum: usize = 0;
    var prot_sum: usize = 0;
    {
        var it = c.prob_head;
        var prev: ?*SegmentCache.Node = null;
        while (it) |node| : (it = node.next) {
            try testing.expect(!node.protected);
            try testing.expect(node.prev == prev);
            try testing.expect(c.map.get(node.key).? == node);
            prob_sum += SegmentCache.cost(node.key.len, node.ids.len);
            n += 1;
            prev = node;
        }
        try testing.expect(c.prob_tail == prev);
    }
    {
        var it = c.prot_head;
        var prev: ?*SegmentCache.Node = null;
        while (it) |node| : (it = node.next) {
            try testing.expect(node.protected);
            try testing.expect(node.prev == prev);
            try testing.expect(c.map.get(node.key).? == node);
            prot_sum += SegmentCache.cost(node.key.len, node.ids.len);
            n += 1;
            prev = node;
        }
        try testing.expect(c.prot_tail == prev);
    }
    try testing.expectEqual(prob_sum, c.prob_used);
    try testing.expectEqual(prot_sum, c.prot_used);
    try testing.expectEqual(n, c.map.count());
    try testing.expectEqual(prob_sum + prot_sum, c.used);
    try testing.expect(c.used <= c.budget);
}

test "segment cache: under random allocation failure its list, map, bytes and gauge stay in step" {
    var fa = RandomFail{ .child = testing.allocator, .rng = .init(42) };
    const gauge0 = cache_stats.shared().process.snapshot().token_bytes;
    var c = SegmentCache.init(fa.allocator(), SegmentCache.cost(40, 8) * 64);
    var prng = std.Random.DefaultPrng.init(7);
    const rnd = prng.random();
    var key: [40]u8 = undefined;
    var ids: [8]u32 = undefined;
    for (0..8_000) |i| {
        fa.rate = if (i % 400 < 200) 0 else 3;
        const k = rnd.uintLessThan(u32, 400);
        @memset(&key, 'k');
        _ = std.fmt.bufPrint(&key, "{d}", .{k}) catch unreachable;
        for (&ids, 0..) |*x, j| x.* = k * 8 + @as(u32, @intCast(j));
        if (rnd.boolean()) {
            c.put(&key, &ids) catch {};
        } else {
            var out = std.ArrayList(u32).empty;
            defer out.deinit(fa.allocator());
            if (c.appendIds(fa.allocator(), &out, &key)) |hit| {
                if (hit) try testing.expectEqualSlices(u32, &ids, out.items);
            } else |_| {}
        }
        if (i % 97 == 0) try expectConsistent(&c);
        try testing.expectEqual(@as(u64, c.used), cache_stats.shared().process.snapshot().token_bytes - gauge0);
    }
    fa.rate = 0;
    c.deinit();
    try testing.expectEqual(gauge0, cache_stats.shared().process.snapshot().token_bytes);
}

test "C7: SegmentCache accepts up to budget/4 (large repo segments) and SLRU protects 2-hit segments from 1-shot bursts" {
    // 1. A segment between budget/16 (4 MiB) and budget/4 (16 MiB) — scaled down cleanly — hits 100% instead of 0%.
    {
        const budget: usize = 64 * 1024; // 64 KiB scaled mirror of 64 MiB
        var c = SegmentCache.init(testing.allocator, budget);
        defer c.deinit();
        // ~6 KiB total cost (exceeds old budget/16 = 4 KiB, fits new budget/4 = 16 KiB).
        const big_seg = try testing.allocator.alloc(u8, 4500);
        defer testing.allocator.free(big_seg);
        @memset(big_seg, 'R');
        const big_ids: [256]u32 = @splat(10);
        try c.put(big_seg, &big_ids);
        var hits: usize = 0;
        for (0..20) |_| {
            if (try idsOf(&c, big_seg)) |got| {
                defer testing.allocator.free(got);
                try testing.expectEqualSlices(u32, &big_ids, got);
                hits += 1;
            }
        }
        try testing.expectEqual(@as(usize, 20), hits);
    }

    // 2. SLRU 2-hit frequency protection: hot shared system prompt survives a burst of 200 unique 1-shot tool outputs.
    {
        const one = SegmentCache.cost(64, 16);
        var c = SegmentCache.init(testing.allocator, one * 16);
        defer c.deinit();
        const sys_seg: [64]u8 = @splat('S');
        const sys_ids: [16]u32 = @splat(7);
        try c.put(&sys_seg, &sys_ids);
        // 2nd sighting promotes `sys_seg` into the SLRU protected tier.
        const warm = (try idsOf(&c, &sys_seg)).?;
        testing.allocator.free(warm);

        var tool_seg: [64]u8 = undefined;
        const tool_ids: [16]u32 = @splat(9);
        for (0..200) |i| {
            @memset(&tool_seg, 't');
            _ = std.fmt.bufPrint(&tool_seg, "tool-output-{d}", .{i}) catch unreachable;
            try c.put(&tool_seg, &tool_ids);
        }
        try expectConsistent(&c);
        // `sys_seg` must still be cached with bit-exact token IDs!
        const after = (try idsOf(&c, &sys_seg)).?;
        defer testing.allocator.free(after);
        try testing.expectEqualSlices(u32, &sys_ids, after);
    }
}
