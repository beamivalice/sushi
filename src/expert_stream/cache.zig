//! Pure MLX-free host-tier LRU cache, routing scratch, cache undo snapshots,
//! speculative cache-map helpers, and ready-slot clamping for expert streaming.
//!
//! Kept strictly acyclic under `src/expert_stream/`: imports only `std`.
const std = @import("std");

pub const Binding = struct {
    expert: u16,
    slot: ?u16,
    hit: bool,
};

pub const GroupResolution = struct {
    union_ids: []u16,
    remapped: []u16,
    bindings: []Binding,
    hits: usize,
    misses: usize,
    declined: usize,
    workspace: bool,

    pub fn deinit(self: *GroupResolution, allocator: std.mem.Allocator) void {
        allocator.free(self.union_ids);
        allocator.free(self.remapped);
        allocator.free(self.bindings);
        self.* = undefined;
    }
};

pub const RouteScratch = struct {
    // Indexed by expert count (grown up to `max_experts = self.geometry.experts`, never sized by `picks`).
    last: []usize = &.{},
    counts: []u32 = &.{},
    union_slots: []u16 = &.{},
    position: []i32 = &.{},
    to_slot: []u16 = &.{},
    // Append-only regions sized by `picks` across rate groups.
    local: std.ArrayList(u16) = .empty,
    order: std.ArrayList(usize) = .empty,
    union_ids: std.ArrayList(u16) = .empty,
    bindings: std.ArrayList(Binding) = .empty,
    remapped: std.ArrayList(u16) = .empty,
    in_route: bool = false,

    fn ensureSlice(comptime T: type, allocator: std.mem.Allocator, buf: *[]T, need: usize) !void {
        if (buf.*.len >= need) return;
        const fresh = try allocator.alloc(T, need);
        if (buf.*.len != 0) allocator.free(buf.*);
        buf.* = fresh;
    }

    /// Resets scratch cursors and reserves worst-case capacities so `resolveInto` never resizes or fails mid-route.
    pub fn begin(self: *RouteScratch, allocator: std.mem.Allocator, picks: usize, max_experts: usize) !void {
        std.debug.assert(!self.in_route);
        self.local.clearRetainingCapacity();
        self.order.clearRetainingCapacity();
        self.union_ids.clearRetainingCapacity();
        self.bindings.clearRetainingCapacity();
        self.remapped.clearRetainingCapacity();

        try ensureSlice(usize, allocator, &self.last, max_experts);
        try ensureSlice(u32, allocator, &self.counts, max_experts);
        try ensureSlice(u16, allocator, &self.union_slots, max_experts);
        try ensureSlice(i32, allocator, &self.position, max_experts);
        try ensureSlice(u16, allocator, &self.to_slot, max_experts);

        try self.local.ensureTotalCapacity(allocator, picks);
        try self.order.ensureTotalCapacity(allocator, picks);
        try self.union_ids.ensureTotalCapacity(allocator, picks);
        try self.bindings.ensureTotalCapacity(allocator, picks);
        try self.remapped.ensureTotalCapacity(allocator, picks);

        self.in_route = true;
    }

    pub fn end(self: *RouteScratch) void {
        std.debug.assert(self.in_route);
        self.in_route = false;
    }

    pub fn deinit(self: *RouteScratch, allocator: std.mem.Allocator) void {
        if (self.last.len != 0) allocator.free(self.last);
        if (self.counts.len != 0) allocator.free(self.counts);
        if (self.union_slots.len != 0) allocator.free(self.union_slots);
        if (self.position.len != 0) allocator.free(self.position);
        if (self.to_slot.len != 0) allocator.free(self.to_slot);
        self.local.deinit(allocator);
        self.order.deinit(allocator);
        self.union_ids.deinit(allocator);
        self.bindings.deinit(allocator);
        self.remapped.deinit(allocator);
        self.* = undefined;
    }
};

pub const GroupCache = struct {
    allocator: std.mem.Allocator,
    expert_to_slot: []i32,
    slot_to_expert: []u16,
    ages: []u64,
    ready: []bool,
    swap_starved: []u8,
    tick: u64 = 0,

    pub fn empty(allocator: std.mem.Allocator) GroupCache {
        return .{
            .allocator = allocator,
            .expert_to_slot = &.{},
            .slot_to_expert = &.{},
            .ages = &.{},
            .ready = &.{},
            .swap_starved = &.{},
        };
    }

    pub fn init(allocator: std.mem.Allocator, capacity: u16, expert_count: u16) !GroupCache {
        if (capacity == 0 or capacity > expert_count) return error.InvalidCacheCapacity;
        const expert_to_slot = try allocator.alloc(i32, expert_count);
        errdefer allocator.free(expert_to_slot);
        const slot_to_expert = try allocator.alloc(u16, capacity);
        errdefer allocator.free(slot_to_expert);
        const ages = try allocator.alloc(u64, capacity);
        errdefer allocator.free(ages);
        const ready = try allocator.alloc(bool, capacity);
        errdefer allocator.free(ready);
        const swap_starved = try allocator.alloc(u8, expert_count);
        @memset(swap_starved, 0);
        @memset(expert_to_slot, -1);
        @memset(slot_to_expert, std.math.maxInt(u16));
        @memset(ages, 0);
        @memset(ready, false);
        return .{ .allocator = allocator, .expert_to_slot = expert_to_slot, .slot_to_expert = slot_to_expert, .ages = ages, .ready = ready, .swap_starved = swap_starved };
    }

    pub fn deinit(self: *GroupCache) void {
        self.allocator.free(self.expert_to_slot);
        self.allocator.free(self.slot_to_expert);
        self.allocator.free(self.ages);
        self.allocator.free(self.ready);
        self.allocator.free(self.swap_starved);
        self.* = undefined;
    }

    pub fn reset(self: *GroupCache) void {
        self.tick = 0;
        @memset(self.expert_to_slot, -1);
        @memset(self.slot_to_expert, std.math.maxInt(u16));
        @memset(self.ages, 0);
        @memset(self.ready, false);
        @memset(self.swap_starved, 0);
    }

    pub fn cachedMask(self: *const GroupCache, out: []bool) void {
        for (out, 0..) |*flag, expert| {
            const raw_slot = if (expert < self.expert_to_slot.len) self.expert_to_slot[expert] else -1;
            flag.* = raw_slot >= 0 and self.ready[@intCast(raw_slot)];
        }
    }

    pub fn markReady(self: *GroupCache, slot: u16) void {
        self.ready[slot] = true;
    }

    pub fn collectReady(self: *const GroupCache, out: []u16) []u16 {
        var n: usize = 0;
        for (self.slot_to_expert, self.ready) |e, r| {
            if (r and e != std.math.maxInt(u16) and n < out.len) {
                out[n] = e;
                n += 1;
            }
        }
        return out[0..n];
    }

    pub fn invalidateUnready(self: *GroupCache) void {
        for (self.ready, 0..) |flag, i| {
            if (!flag) self.evict(@intCast(i));
        }
    }

    pub fn evict(self: *GroupCache, slot: u16) void {
        const old = self.slot_to_expert[slot];
        if (old != std.math.maxInt(u16)) self.expert_to_slot[old] = -1;
        self.slot_to_expert[slot] = std.math.maxInt(u16);
        self.ready[slot] = false;
        self.ages[slot] = 0;
    }

    fn touch(self: *GroupCache, slot: u16) void {
        self.tick +%= 1;
        if (self.tick == 0) self.tick = 1;
        self.ages[slot] = self.tick;
    }

    fn victim(self: *const GroupCache) u16 {
        var best: u16 = 0;
        for (self.slot_to_expert, 0..) |expert, i| {
            if (expert == std.math.maxInt(u16)) return @intCast(i);
            if (self.ages[i] < self.ages[best]) best = @intCast(i);
        }
        return best;
    }

    fn admit(self: *GroupCache, expert: u16) u16 {
        const slot = self.victim();
        const old = self.slot_to_expert[slot];
        if (old != std.math.maxInt(u16)) self.expert_to_slot[old] = -1;
        self.slot_to_expert[slot] = expert;
        self.expert_to_slot[expert] = slot;
        self.ready[slot] = false;
        self.touch(slot);
        return slot;
    }

    const RemapMode = enum { none, workspace_only, always };

    /// Valid until the scratch's next `begin`. When `write_remapped` is true, populates `remapped` only when
    /// `workspace` is true; when false, skips `union_slots` memset and `remapped` population unconditionally.
    pub fn resolveInto(self: *GroupCache, scratch: *RouteScratch, occurrences: []const u16, comptime write_remapped: bool) error{ExpertOutOfRange}!GroupResolution {
        return self.resolveIntoImpl(scratch, occurrences, if (write_remapped) .workspace_only else .none);
    }

    fn resolveIntoImpl(self: *GroupCache, scratch: *RouteScratch, occurrences: []const u16, comptime remap: RemapMode) error{ExpertOutOfRange}!GroupResolution {
        std.debug.assert(scratch.in_route);
        const expert_count = self.expert_to_slot.len;
        std.debug.assert(scratch.last.len >= expert_count);
        std.debug.assert(scratch.counts.len >= expert_count);
        std.debug.assert(scratch.union_ids.capacity - scratch.union_ids.items.len >= occurrences.len);
        std.debug.assert(scratch.bindings.capacity - scratch.bindings.items.len >= occurrences.len);
        std.debug.assert(scratch.order.capacity >= occurrences.len);

        const last = scratch.last[0..expert_count];
        @memset(last, std.math.maxInt(usize));
        const counts = scratch.counts[0..expert_count];
        @memset(counts, 0);
        for (occurrences, 0..) |expert, i| {
            if (expert >= expert_count) return error.ExpertOutOfRange;
            last[expert] = i;
            counts[expert] += 1;
        }

        const union_start = scratch.union_ids.items.len;
        for (occurrences, 0..) |expert, i| {
            if (last[expert] == i) scratch.union_ids.appendAssumeCapacity(expert);
        }
        const union_ids = scratch.union_ids.items[union_start..];

        const bindings_start = scratch.bindings.items.len;
        var hits: usize = 0;
        var misses: usize = 0;
        for (union_ids) |expert| {
            const raw_slot = self.expert_to_slot[expert];
            if (raw_slot >= 0 and self.ready[@intCast(raw_slot)]) {
                const slot: u16 = @intCast(raw_slot);
                scratch.bindings.appendAssumeCapacity(.{ .expert = expert, .slot = slot, .hit = true });
                self.touch(slot);
                hits += 1;
            } else {
                if (raw_slot >= 0) self.evict(@intCast(raw_slot));
                scratch.bindings.appendAssumeCapacity(.{ .expert = expert, .slot = null, .hit = false });
                misses += 1;
            }
        }
        const bindings = scratch.bindings.items[bindings_start..];

        const workspace = union_ids.len > self.slot_to_expert.len;
        const admission_cap = self.slot_to_expert.len - hits;
        const admit_count = @min(admission_cap, misses);
        scratch.order.clearRetainingCapacity();
        for (bindings, 0..) |binding, i| {
            if (binding.hit) continue;
            scratch.order.appendAssumeCapacity(i);
        }
        const order = scratch.order.items;
        if (workspace) {
            const Sorter = struct {
                counts: []const u32,
                bindings: []const Binding,
                fn less(ctx: @This(), a: usize, b: usize) bool {
                    const ca = ctx.counts[ctx.bindings[a].expert];
                    const cb = ctx.counts[ctx.bindings[b].expert];
                    if (ca != cb) return ca > cb;
                    return a < b;
                }
            };
            std.sort.pdq(usize, order, Sorter{ .counts = counts, .bindings = bindings }, Sorter.less);
        }
        if (workspace) {
            var taken = admit_count;
            while (taken > 0) {
                taken -= 1;
                const i = order[taken];
                bindings[i].slot = self.admit(bindings[i].expert);
            }
        } else {
            for (order[0..admit_count]) |i| bindings[i].slot = self.admit(bindings[i].expert);
        }

        var remapped: []u16 = &.{};
        if (switch (remap) {
            .none => false,
            .workspace_only => workspace,
            .always => true,
        }) {
            std.debug.assert(scratch.union_slots.len >= expert_count);
            std.debug.assert(scratch.remapped.capacity - scratch.remapped.items.len >= occurrences.len);
            const union_slots = scratch.union_slots[0..expert_count];
            @memset(union_slots, std.math.maxInt(u16));
            for (union_ids, 0..) |expert, i| union_slots[expert] = @intCast(i);
            const remapped_start = scratch.remapped.items.len;
            for (occurrences) |expert| scratch.remapped.appendAssumeCapacity(union_slots[expert]);
            remapped = scratch.remapped.items[remapped_start..];
        }

        return .{
            .union_ids = union_ids,
            .remapped = remapped,
            .bindings = bindings,
            .hits = hits,
            .misses = misses,
            .declined = misses - admit_count,
            .workspace = workspace,
        };
    }

    pub fn resolve(self: *GroupCache, allocator: std.mem.Allocator, occurrences: []const u16) !GroupResolution {
        var scratch: RouteScratch = .{};
        defer scratch.deinit(allocator);
        try scratch.begin(allocator, occurrences.len, self.expert_to_slot.len);
        defer scratch.end();
        const borrowed = try self.resolveIntoImpl(&scratch, occurrences, .always);
        const union_ids = try allocator.dupe(u16, borrowed.union_ids);
        errdefer allocator.free(union_ids);
        const remapped = try allocator.dupe(u16, borrowed.remapped);
        errdefer allocator.free(remapped);
        const bindings = try allocator.dupe(Binding, borrowed.bindings);
        return .{
            .union_ids = union_ids,
            .remapped = remapped,
            .bindings = bindings,
            .hits = borrowed.hits,
            .misses = borrowed.misses,
            .declined = borrowed.declined,
            .workspace = borrowed.workspace,
        };
    }
};

pub const CacheSnapshot = struct {
    expert_to_slot: []i32,
    slot_to_expert: []u16,
    ages: []u64,
    ready: []bool,
    tick: u64,

    pub fn take(allocator: std.mem.Allocator, cache: *const GroupCache) !CacheSnapshot {
        const expert_to_slot = try allocator.dupe(i32, cache.expert_to_slot);
        errdefer allocator.free(expert_to_slot);
        const slot_to_expert = try allocator.dupe(u16, cache.slot_to_expert);
        errdefer allocator.free(slot_to_expert);
        const ages = try allocator.dupe(u64, cache.ages);
        errdefer allocator.free(ages);
        return .{ .expert_to_slot = expert_to_slot, .slot_to_expert = slot_to_expert, .ages = ages, .ready = try allocator.dupe(bool, cache.ready), .tick = cache.tick };
    }

    pub fn restore(self: *const CacheSnapshot, cache: *GroupCache) void {
        @memcpy(cache.expert_to_slot, self.expert_to_slot);
        @memcpy(cache.slot_to_expert, self.slot_to_expert);
        @memcpy(cache.ages, self.ages);
        @memcpy(cache.ready, self.ready);
        cache.tick = self.tick;
    }

    pub fn deinit(self: *CacheSnapshot, allocator: std.mem.Allocator) void {
        allocator.free(self.expert_to_slot);
        allocator.free(self.slot_to_expert);
        allocator.free(self.ages);
        allocator.free(self.ready);
        self.* = undefined;
    }
};

pub const AgedSlot = struct { slot: u16, age: u64 };

/// What puts a cache back as it was before a `resolve`. Experts that all sit ready only touch their slots' ages and
/// the tick, which a log of those ages undoes; a miss can move any slot and takes a full copy.
pub const CacheUndo = union(enum) {
    touched: struct { tick: u64, first: usize, end: usize },
    full: CacheSnapshot,

    /// The log is the caller's, kept across routes; `experts` are the group-local ids about to be resolved.
    pub fn begin(allocator: std.mem.Allocator, aged: *std.ArrayList(AgedSlot), cache: *const GroupCache, experts: []const u16) !CacheUndo {
        if (allReady(cache, experts) and experts.len <= cache.ages.len) {
            const first = aged.items.len;
            for (experts) |expert| {
                const slot: u16 = @intCast(cache.expert_to_slot[expert]);
                try aged.append(allocator, .{ .slot = slot, .age = cache.ages[slot] });
            }
            return .{ .touched = .{ .tick = cache.tick, .first = first, .end = aged.items.len } };
        }
        return .{ .full = try CacheSnapshot.take(allocator, cache) };
    }

    pub fn allReady(cache: *const GroupCache, experts: []const u16) bool {
        for (experts) |expert| {
            if (expert >= cache.expert_to_slot.len) return false;
            const raw = cache.expert_to_slot[expert];
            if (raw < 0 or !cache.ready[@intCast(raw)]) return false;
        }
        return true;
    }

    pub fn restore(self: *const CacheUndo, aged: []const AgedSlot, cache: *GroupCache) void {
        switch (self.*) {
            .touched => |t| {
                for (aged[t.first..t.end]) |entry| cache.ages[entry.slot] = entry.age;
                cache.tick = t.tick;
            },
            .full => |*snapshot| snapshot.restore(cache),
        }
    }

    pub fn deinit(self: *CacheUndo, allocator: std.mem.Allocator) void {
        switch (self.*) {
            .touched => {},
            .full => |*snapshot| snapshot.deinit(allocator),
        }
    }
};

/// Writes the slot each expert reads from as the cache stands (-1 = not a ready
/// hit) into `out`; returns whether any entry changed.
pub fn refreshSpecMap(expert_to_slot: []const i32, ready: []const bool, out: []i32) bool {
    var changed = false;
    for (out, expert_to_slot) |*cached, raw| {
        const now: i32 = if (raw >= 0 and ready[@intCast(raw)]) raw else -1;
        if (cached.* != now) {
            cached.* = now;
            changed = true;
        }
    }
    return changed;
}

/// A speculative expert result is exact only when the host resolution read
/// every routed id from the slot the GPU gathered for it.
pub fn specMatches(map: []const i32, ids: []const u16, remapped: []const u16, workspace: bool) bool {
    if (workspace or ids.len != remapped.len) return false;
    for (ids, remapped) |expert, slot| if (!specPickHeld(map, expert, slot)) return false;
    return true;
}

/// Whether the GPU read `expert` from `slot`, the slot the host resolved it to.
pub fn specPickHeld(map: []const i32, expert: u16, slot: u16) bool {
    return expert < map.len and map[expert] >= 0 and map[expert] == slot;
}

/// Remaps uncached expert ids in `src` deterministically to ready cached experts in `cache`, preserving hits and
/// passing picks through unchanged when `cache` has zero ready slots.
pub fn clampCacheToReady(allocator: std.mem.Allocator, cache: *const GroupCache, src: []const u16, dst: []u16) !void {
    std.debug.assert(src.len == dst.len);
    const pool = try allocator.alloc(u16, cache.slot_to_expert.len);
    defer allocator.free(pool);
    const list = cache.collectReady(pool);
    for (src, dst) |expert, *out| {
        if (expert >= cache.expert_to_slot.len) return error.ExpertOutOfRange;
        if (list.len == 0) {
            out.* = expert;
            continue;
        }
        const raw = cache.expert_to_slot[expert];
        if (raw >= 0 and cache.ready[@intCast(raw)]) {
            out.* = expert;
        } else {
            out.* = list[@as(usize, expert) % list.len];
        }
    }
}

fn markResolvedReady(cache: *GroupCache, resolution: *const GroupResolution) void {
    for (resolution.bindings) |binding| {
        if (binding.hit) continue;
        if (binding.slot) |slot| cache.markReady(slot);
    }
}

fn expectCacheIs(want: *const CacheSnapshot, cache: *const GroupCache) !void {
    const t = std.testing;
    try t.expectEqualSlices(i32, want.expert_to_slot, cache.expert_to_slot);
    try t.expectEqualSlices(u16, want.slot_to_expert, cache.slot_to_expert);
    try t.expectEqualSlices(u64, want.ages, cache.ages);
    try t.expectEqualSlices(bool, want.ready, cache.ready);
    try t.expectEqual(want.tick, cache.tick);
}

test "expert stream group exact LRU matches replay counts" {
    const t = std.testing;
    var cache = try GroupCache.init(t.allocator, 2, 4);
    defer cache.deinit();

    var r1 = try cache.resolve(t.allocator, &.{ 0, 1 });
    defer r1.deinit(t.allocator);
    markResolvedReady(&cache, &r1);
    try t.expectEqual(@as(usize, 0), r1.hits);
    try t.expectEqual(@as(usize, 2), r1.misses);
    try t.expectEqual(@as(usize, 0), r1.declined);

    var r2 = try cache.resolve(t.allocator, &.{ 0, 2 });
    defer r2.deinit(t.allocator);
    markResolvedReady(&cache, &r2);
    try t.expectEqual(@as(usize, 1), r2.hits);
    try t.expectEqual(@as(usize, 1), r2.misses);
    try t.expectEqual(@as(usize, 0), r2.declined);

    var r3 = try cache.resolve(t.allocator, &.{ 1, 0, 2 });
    defer r3.deinit(t.allocator);
    try t.expectEqual(@as(usize, 2), r3.hits);
    try t.expectEqual(@as(usize, 1), r3.misses);
    try t.expectEqual(@as(usize, 1), r3.declined);
    try t.expect(r3.workspace);
    try t.expectEqualSlices(u16, &.{ 1, 0, 2 }, r3.union_ids);
    try t.expectEqualSlices(u16, &.{ 0, 1, 2 }, r3.remapped);
}

test "expert stream union orders experts by last occurrence and remaps rows" {
    const t = std.testing;
    var cache = try GroupCache.init(t.allocator, 4, 8);
    defer cache.deinit();
    var result = try cache.resolve(t.allocator, &.{ 1, 2, 1, 3, 2 });
    defer result.deinit(t.allocator);
    markResolvedReady(&cache, &result);
    try t.expectEqualSlices(u16, &.{ 1, 3, 2 }, result.union_ids);
    try t.expectEqualSlices(u16, &.{ 0, 2, 0, 1, 2 }, result.remapped);
    try t.expect(!result.workspace);

    var reordered = try cache.resolve(t.allocator, &.{ 1, 2, 3 });
    defer reordered.deinit(t.allocator);
    try t.expectEqualSlices(u16, &.{ 1, 2, 3 }, reordered.union_ids);
    try t.expectEqualSlices(u16, &.{ 0, 1, 2 }, reordered.remapped);
    try t.expectEqual(@as(usize, 3), reordered.hits);
}

test "a cache undo puts a cache back after a resolve of hits or of misses, and copies the cache only for the misses" {
    const t = std.testing;
    var cache = try GroupCache.init(t.allocator, 3, 6);
    defer cache.deinit();
    var warm = try cache.resolve(t.allocator, &.{ 0, 1, 2 });
    defer warm.deinit(t.allocator);
    markResolvedReady(&cache, &warm);
    var aged: std.ArrayList(AgedSlot) = .empty;
    defer aged.deinit(t.allocator);
    try aged.ensureTotalCapacity(t.allocator, 8);

    var before = try CacheSnapshot.take(t.allocator, &cache);
    defer before.deinit(t.allocator);
    // Hits need no allocation at all, repeats of an expert included.
    var failing = std.testing.FailingAllocator.init(t.allocator, .{ .fail_index = 0 });
    const hit_undo = try CacheUndo.begin(failing.allocator(), &aged, &cache, &.{ 2, 0, 2 });
    try t.expect(hit_undo == .touched);
    var hit = try cache.resolve(t.allocator, &.{ 2, 0, 2 });
    hit.deinit(t.allocator);
    try t.expect(!std.mem.eql(u64, before.ages, cache.ages));
    hit_undo.restore(aged.items, &cache);
    try expectCacheIs(&before, &cache);

    var miss_undo = try CacheUndo.begin(t.allocator, &aged, &cache, &.{ 0, 4 });
    defer miss_undo.deinit(t.allocator);
    try t.expect(miss_undo == .full);
    var miss = try cache.resolve(t.allocator, &.{ 0, 4 });
    miss.deinit(t.allocator);
    try t.expect(cache.expert_to_slot[4] >= 0);
    miss_undo.restore(aged.items, &cache);
    try expectCacheIs(&before, &cache);
}

test "group cache reports only ready residents as cached" {
    const t = std.testing;
    var cache = try GroupCache.init(t.allocator, 3, 8);
    defer cache.deinit();
    var first = try cache.resolve(t.allocator, &.{ 0, 1, 2 });
    defer first.deinit(t.allocator);
    var mask: [8]bool = undefined;
    cache.cachedMask(&mask);
    try t.expectEqualSlices(bool, &@as([8]bool, @splat(false)), &mask);
    cache.markReady(first.bindings[0].slot.?);
    cache.markReady(first.bindings[1].slot.?);
    cache.cachedMask(&mask);
    try t.expect(mask[0] and mask[1] and !mask[2] and !mask[3]);
}

test "spec map follows the ready cache slots and reports changes" {
    const t = std.testing;
    const expert_to_slot = [_]i32{ 2, -1, 0, 1 };
    const ready = [_]bool{ true, false, true };
    var out = [_]i32{ -2, -2, -2, -2 };
    try t.expect(refreshSpecMap(&expert_to_slot, &ready, &out));
    try t.expectEqualSlices(i32, &.{ 2, -1, 0, -1 }, &out);
    try t.expect(!refreshSpecMap(&expert_to_slot, &ready, &out));
}

test "spec result is kept only when every id resolved to its gathered slot" {
    const t = std.testing;
    const map = [_]i32{ 3, -1, 0, 7 };
    try t.expect(specMatches(&map, &.{ 0, 2, 3 }, &.{ 3, 0, 7 }, false));
    try t.expect(!specMatches(&map, &.{ 0, 2, 3 }, &.{ 3, 0, 7 }, true));
    try t.expect(!specMatches(&map, &.{ 0, 1 }, &.{ 3, 5 }, false));
    try t.expect(!specMatches(&map, &.{ 0, 2 }, &.{ 3, 1 }, false));
    try t.expect(!specMatches(&map, &.{9}, &.{0}, false));
}

test "expert stream GroupCache.resolve characterization over empty, misses, hits, duplicates, and overflowing union" {
    const t = std.testing;
    const Case = struct {
        occurrences: []const u16,
        mark_ready: bool = true,
        union_ids: []const u16,
        remapped: []const u16,
        bindings: []const Binding,
        hits: usize,
        misses: usize,
        declined: usize,
        workspace: bool,
        expert_to_slot: [5]i32,
        slot_to_expert: [2]u16,
        ages: [2]u64,
        ready: [2]bool,
        tick: u64,
    };
    const max_u16 = std.math.maxInt(u16);
    const cases = [_]Case{
        .{
            .occurrences = &.{},
            .union_ids = &.{},
            .remapped = &.{},
            .bindings = &.{},
            .hits = 0,
            .misses = 0,
            .declined = 0,
            .workspace = false,
            .expert_to_slot = .{ -1, -1, -1, -1, -1 },
            .slot_to_expert = .{ max_u16, max_u16 },
            .ages = .{ 0, 0 },
            .ready = .{ false, false },
            .tick = 0,
        },
        .{
            .occurrences = &.{ 1, 3, 1 },
            .union_ids = &.{ 3, 1 },
            .remapped = &.{ 1, 0, 1 },
            .bindings = &.{
                .{ .expert = 3, .slot = 0, .hit = false },
                .{ .expert = 1, .slot = 1, .hit = false },
            },
            .hits = 0,
            .misses = 2,
            .declined = 0,
            .workspace = false,
            .expert_to_slot = .{ -1, 1, -1, 0, -1 },
            .slot_to_expert = .{ 3, 1 },
            .ages = .{ 1, 2 },
            .ready = .{ true, true },
            .tick = 2,
        },
        .{
            .occurrences = &.{ 3, 1, 3 },
            .union_ids = &.{ 1, 3 },
            .remapped = &.{ 1, 0, 1 },
            .bindings = &.{
                .{ .expert = 1, .slot = 1, .hit = true },
                .{ .expert = 3, .slot = 0, .hit = true },
            },
            .hits = 2,
            .misses = 0,
            .declined = 0,
            .workspace = false,
            .expert_to_slot = .{ -1, 1, -1, 0, -1 },
            .slot_to_expert = .{ 3, 1 },
            .ages = .{ 4, 3 },
            .ready = .{ true, true },
            .tick = 4,
        },
        .{
            .occurrences = &.{2},
            .union_ids = &.{2},
            .remapped = &.{0},
            .bindings = &.{
                .{ .expert = 2, .slot = 1, .hit = false },
            },
            .hits = 0,
            .misses = 1,
            .declined = 0,
            .workspace = false,
            .expert_to_slot = .{ -1, -1, 1, 0, -1 },
            .slot_to_expert = .{ 3, 2 },
            .ages = .{ 4, 5 },
            .ready = .{ true, true },
            .tick = 5,
        },
        .{
            .occurrences = &.{ 0, 3, 4, 0, 4, 1, 4 },
            .union_ids = &.{ 3, 0, 1, 4 },
            .remapped = &.{ 1, 0, 3, 1, 3, 2, 3 },
            .bindings = &.{
                .{ .expert = 3, .slot = 0, .hit = true },
                .{ .expert = 0, .slot = null, .hit = false },
                .{ .expert = 1, .slot = null, .hit = false },
                .{ .expert = 4, .slot = 1, .hit = false },
            },
            .hits = 1,
            .misses = 3,
            .declined = 2,
            .workspace = true,
            .expert_to_slot = .{ -1, -1, -1, 0, 1 },
            .slot_to_expert = .{ 3, 4 },
            .ages = .{ 6, 7 },
            .ready = .{ true, true },
            .tick = 7,
        },
        .{
            .occurrences = &.{0},
            .mark_ready = false,
            .union_ids = &.{0},
            .remapped = &.{0},
            .bindings = &.{
                .{ .expert = 0, .slot = 0, .hit = false },
            },
            .hits = 0,
            .misses = 1,
            .declined = 0,
            .workspace = false,
            .expert_to_slot = .{ 0, -1, -1, -1, 1 },
            .slot_to_expert = .{ 0, 4 },
            .ages = .{ 8, 7 },
            .ready = .{ false, true },
            .tick = 8,
        },
        .{
            .occurrences = &.{0},
            .union_ids = &.{0},
            .remapped = &.{0},
            .bindings = &.{
                .{ .expert = 0, .slot = 0, .hit = false },
            },
            .hits = 0,
            .misses = 1,
            .declined = 0,
            .workspace = false,
            .expert_to_slot = .{ 0, -1, -1, -1, 1 },
            .slot_to_expert = .{ 0, 4 },
            .ages = .{ 9, 7 },
            .ready = .{ true, true },
            .tick = 9,
        },
    };

    var cache = try GroupCache.init(t.allocator, 2, 5);
    defer cache.deinit();

    for (cases) |c| {
        var res = try cache.resolve(t.allocator, c.occurrences);
        defer res.deinit(t.allocator);
        if (c.mark_ready) markResolvedReady(&cache, &res);

        try t.expectEqualSlices(u16, c.union_ids, res.union_ids);
        try t.expectEqualSlices(u16, c.remapped, res.remapped);
        try t.expectEqualSlices(Binding, c.bindings, res.bindings);
        try t.expectEqual(c.hits, res.hits);
        try t.expectEqual(c.misses, res.misses);
        try t.expectEqual(c.declined, res.declined);
        try t.expectEqual(c.workspace, res.workspace);

        try t.expectEqualSlices(i32, &c.expert_to_slot, cache.expert_to_slot);
        try t.expectEqualSlices(u16, &c.slot_to_expert, cache.slot_to_expert);
        try t.expectEqualSlices(u64, &c.ages, cache.ages);
        try t.expectEqualSlices(bool, &c.ready, cache.ready);
        try t.expectEqual(c.tick, cache.tick);
    }

    var before_err = try CacheSnapshot.take(t.allocator, &cache);
    defer before_err.deinit(t.allocator);
    try t.expectError(error.ExpertOutOfRange, cache.resolve(t.allocator, &.{ 0, 5 }));
    try expectCacheIs(&before_err, &cache);
}

test "expert cache: resolveInto skips union_slots and remapped when !workspace or !write_remapped and preserves cache on ExpertOutOfRange" {
    const t = std.testing;
    var cache = try GroupCache.init(t.allocator, 2, 5);
    defer cache.deinit();
    var scratch: RouteScratch = .{};
    defer scratch.deinit(t.allocator);

    {
        try scratch.begin(t.allocator, 2, 5);
        defer scratch.end();
        @memset(scratch.union_slots, 0xAA55);
        const non_union = try cache.resolveInto(&scratch, &.{ 1, 3 }, true);
        try t.expect(!non_union.workspace);
        try t.expectEqual(@as(usize, 0), non_union.remapped.len);
        for (scratch.union_slots) |v| try t.expectEqual(@as(u16, 0xAA55), v);
        markResolvedReady(&cache, &non_union);
    }

    {
        try scratch.begin(t.allocator, 4, 5);
        defer scratch.end();
        @memset(scratch.union_slots, 0xAA55);
        const no_remap = try cache.resolveInto(&scratch, &.{ 0, 3, 4, 0 }, false);
        try t.expect(no_remap.workspace);
        try t.expectEqual(@as(usize, 0), no_remap.remapped.len);
        try t.expectEqual(@as(usize, 0), scratch.remapped.items.len);
        for (scratch.union_slots) |v| try t.expectEqual(@as(u16, 0xAA55), v);
        try t.expectEqualSlices(u16, &.{ 3, 4, 0 }, no_remap.union_ids);
        markResolvedReady(&cache, &no_remap);
    }

    {
        try scratch.begin(t.allocator, 4, 5);
        defer scratch.end();
        const union_res = try cache.resolveInto(&scratch, &.{ 0, 3, 4, 0 }, true);
        try t.expect(union_res.workspace);
        try t.expectEqualSlices(u16, &.{ 2, 0, 1, 2 }, union_res.remapped);
        try t.expectEqualSlices(u16, &.{ 3, 4, 0 }, union_res.union_ids);

        var snap = try CacheSnapshot.take(t.allocator, &cache);
        defer snap.deinit(t.allocator);
        try t.expectError(error.ExpertOutOfRange, cache.resolveInto(&scratch, &.{ 1, 5 }, true));
        try expectCacheIs(&snap, &cache);
    }
}

test "expert cache: clampCacheToReady preserves hits, spreads misses deterministically, handles empty cache, and rejects out-of-range" {
    const t = std.testing;
    var cache = try GroupCache.init(t.allocator, 2, 6);
    defer cache.deinit();
    var dst: [6]u16 = undefined;
    const src = [_]u16{ 0, 1, 2, 3, 4, 5 };

    // Empty cache passes picks through unchanged and still rejects out-of-range expert ids.
    try clampCacheToReady(t.allocator, &cache, &src, &dst);
    try t.expectEqualSlices(u16, &src, &dst);
    try t.expectError(error.ExpertOutOfRange, clampCacheToReady(t.allocator, &cache, &.{6}, dst[0..1]));

    // Populate slots with experts 1 and 4 and mark them ready.
    var r = try cache.resolve(t.allocator, &.{ 1, 4 });
    defer r.deinit(t.allocator);
    markResolvedReady(&cache, &r);

    try clampCacheToReady(t.allocator, &cache, &src, &dst);
    try t.expectEqual(@as(u16, 1), dst[1]);
    try t.expectEqual(@as(u16, 4), dst[4]);
    for (dst) |e| try t.expect(e == 1 or e == 4);
    try t.expect(dst[0] != dst[3]);
    try t.expectError(error.ExpertOutOfRange, clampCacheToReady(t.allocator, &cache, &.{6}, dst[0..1]));
}

test "expert cache: invalidateUnready, reset, and tick wraparound preserve LRU invariants" {
    const t = std.testing;
    try t.expectError(error.InvalidCacheCapacity, GroupCache.init(t.allocator, 0, 4));
    try t.expectError(error.InvalidCacheCapacity, GroupCache.init(t.allocator, 5, 4));

    var cache = try GroupCache.init(t.allocator, 2, 4);
    defer cache.deinit();
    cache.tick = std.math.maxInt(u64);
    var r1 = try cache.resolve(t.allocator, &.{ 0, 1 });
    defer r1.deinit(t.allocator);
    // Wraparound skips 0 so ages stay strictly positive.
    try t.expectEqual(@as(u64, 1), cache.ages[0]);
    try t.expectEqual(@as(u64, 2), cache.ages[1]);
    cache.markReady(0);

    // invalidateUnready drops slot 1 (unready) while preserving ready slot 0.
    cache.invalidateUnready();
    try t.expectEqual(@as(i32, 0), cache.expert_to_slot[0]);
    try t.expectEqual(@as(i32, -1), cache.expert_to_slot[1]);
    try t.expect(cache.ready[0]);
    try t.expect(!cache.ready[1]);
    try t.expectEqual(std.math.maxInt(u16), cache.slot_to_expert[1]);

    // reset clears all maps, ages, ready flags, starvation counts, and tick.
    cache.swap_starved[2] = 3;
    cache.reset();
    try t.expectEqual(@as(u64, 0), cache.tick);
    for (cache.expert_to_slot) |s| try t.expectEqual(@as(i32, -1), s);
    for (cache.slot_to_expert) |e| try t.expectEqual(std.math.maxInt(u16), e);
    for (cache.ages) |a| try t.expectEqual(@as(u64, 0), a);
    for (cache.ready) |f| try t.expect(!f);
    for (cache.swap_starved) |s| try t.expectEqual(@as(u8, 0), s);
}
