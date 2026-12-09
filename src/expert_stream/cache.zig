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
        return victimSlot(self.slot_to_expert, self.ages);
    }

    fn victimSlot(slot_to_expert: []const u16, ages: []const u64) u16 {
        const n = slot_to_expert.len;
        std.debug.assert(ages.len == n);
        if (n == 0) return 0;

        // First scan for the lowest-index empty slot (`maxInt(u16)`), 8 lanes at a time.
        const V8u16 = @Vector(8, u16);
        const empty_v: V8u16 = @splat(std.math.maxInt(u16));
        var i: usize = 0;
        while (i + 8 <= n) : (i += 8) {
            const v: V8u16 = slot_to_expert[i..][0..8].*;
            const eq = v == empty_v;
            if (@reduce(.Or, eq)) return @intCast(i + std.simd.firstTrue(eq).?);
        }
        while (i < n) : (i += 1) {
            if (slot_to_expert[i] == std.math.maxInt(u16)) return @intCast(i);
        }

        // All slots occupied: find lowest-index minimum age, 4 u64 lanes at a time.
        if (n >= 4) {
            const V4u64 = @Vector(4, u64);
            const V4u32 = @Vector(4, u32);
            const iota4: V4u32 = .{ 0, 1, 2, 3 };
            var best_age_v: V4u64 = ages[0..4].*;
            var best_idx_v: V4u32 = iota4;
            var j: usize = 4;
            while (j + 4 <= n) : (j += 4) {
                const av: V4u64 = ages[j..][0..4].*;
                const iv: V4u32 = @as(V4u32, @splat(@as(u32, @intCast(j)))) + iota4;
                const lt = av < best_age_v;
                best_age_v = @select(u64, lt, av, best_age_v);
                best_idx_v = @select(u32, lt, iv, best_idx_v);
            }
            var best_age: u64 = best_age_v[0];
            var best_idx: u32 = best_idx_v[0];
            inline for (1..4) |lane| {
                const a = best_age_v[lane];
                const idx = best_idx_v[lane];
                if (a < best_age or (a == best_age and idx < best_idx)) {
                    best_age = a;
                    best_idx = idx;
                }
            }
            while (j < n) : (j += 1) {
                if (ages[j] < best_age) {
                    best_age = ages[j];
                    best_idx = @intCast(j);
                }
            }
            return @intCast(best_idx);
        }

        var best: u16 = 0;
        for (1..n) |k| {
            if (ages[k] < ages[best]) best = @intCast(k);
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

/// Counts how many times each physical layer appears in `visit_layers` (defaulting to 1 when `visit_layers == null` or
/// a layer is absent). Returns `true` iff at least one layer is visited more often than another (e.g. `--loop` depth >= 2).
pub fn visitWeightsFromSchedule(out: []u32, visit_layers: ?[]const u16) bool {
    if (out.len == 0) return false;
    const vl = visit_layers orelse {
        @memset(out, 1);
        return false;
    };
    @memset(out, 0);
    for (vl) |li| {
        if (li < out.len) out[li] +|= 1;
    }
    var min_v: u32 = std.math.maxInt(u32);
    var max_v: u32 = 0;
    for (out) |*v| {
        if (v.* == 0) v.* = 1;
        min_v = @min(min_v, v.*);
        max_v = @max(max_v, v.*);
    }
    return max_v > min_v;
}

/// Splits `total` cache bytes across routed layers using per-layer visit weights (`visits[i]` = times layer `i` runs
/// per forward; e.g. `depth` for `--loop` core layers, `1` for prelude/coda).
///
/// - When all `visits` are equal (`depth <= 1`): the plain hits-per-byte greedy split when `counts != null`,
///   or returns `false` (uniform split) when `counts == null`.
/// - When `visits` differ (`depth >= 2`):
///   1. Weights marginal hits/byte by `visits[i]` when `counts != null`, or water-fills proportionally to `visits[i]`
///      when no profile exists (`counts == null`), keeping every layer in `[min(floor[i], full[i]), full[i]]` and
///      total bytes `<= total`.
///   2. Atomically promotes hot loop layers (`visits[i] > min_v`) to `full[i]` (unlocking per-layer GPU resident
///      dispatch with zero CPU `idswait` syncs) whenever slack plus cooler-layer bytes above a safe reserve
///      (`max(floor[j], uniform / 2)`) covers the remaining gap.
pub fn visitWeightedAllot(
    out: []u64,
    counts: ?[]const []const u64,
    visits: []const u32,
    mean: []const u64,
    full: []const u64,
    floor: []const u64,
    uniform: u64,
    total: u64,
) bool {
    const n = out.len;
    if (n == 0 or visits.len != n or mean.len != n or full.len != n or floor.len != n) return false;
    if (counts) |c| if (c.len != n) return false;

    var min_v: u32 = std.math.maxInt(u32);
    var max_v: u32 = 0;
    for (visits) |v| {
        const w = @max(v, 1);
        min_v = @min(min_v, w);
        max_v = @max(max_v, w);
    }
    if (max_v <= min_v) {
        const rows = counts orelse return false;
        var spent_u: u64 = 0;
        for (out, floor, full) |*o, f, cap| {
            o.* = @min(f, cap);
            spent_u = std.math.add(u64, spent_u, o.*) catch return false;
        }
        if (spent_u > total) return false;
        while (true) {
            var best: ?usize = null;
            var best_gain: f64 = -1;
            for (out, rows, mean, full, 0..) |o, row, m, cap, i| {
                if (o >= cap or m == 0 or row.len < 2) continue;
                const step = @min(m, cap - o);
                if (spent_u +| step > total or step > total - spent_u) continue;
                const slot: usize = @intCast(o / m);
                const hits = row[@min(slot, row.len - 2)];
                const gain = @as(f64, @floatFromInt(hits)) / @as(f64, @floatFromInt(step));
                if (gain > best_gain) {
                    best = i;
                    best_gain = gain;
                }
            }
            const i = best orelse return true;
            const step = @min(mean[i], full[i] - out[i]);
            out[i] += step;
            spent_u +|= step;
        }
    }

    var spent: u64 = 0;
    for (out, floor, full) |*o, f, cap| {
        o.* = @min(f, cap);
        spent = std.math.add(u64, spent, o.*) catch return false;
    }
    if (spent > total) return false;

    // 1. Visit-weighted greedy allocation (profiled hits/byte * visits, or proportional water-fill when unprofiled).
    if (counts) |rows| {
        while (true) {
            var best: ?usize = null;
            var best_gain: f64 = -1;
            for (out, rows, visits, mean, full, 0..) |o, row, v, m, cap, i| {
                if (o >= cap or m == 0 or row.len < 2) continue;
                const step = @min(m, cap - o);
                if (step > total - spent) continue;
                const slot: usize = @intCast(o / m);
                const hits = row[@min(slot, row.len - 2)];
                const gain = (@as(f64, @floatFromInt(hits)) * @as(f64, @floatFromInt(@max(v, 1)))) / @as(f64, @floatFromInt(step));
                if (gain > best_gain) {
                    best = i;
                    best_gain = gain;
                }
            }
            const i = best orelse break;
            const step = @min(mean[i], full[i] - out[i]);
            out[i] += step;
            spent += step;
        }
    } else {
        while (true) {
            var best: ?usize = null;
            var best_gain: f64 = -1;
            var best_v: u32 = 0;
            for (out, visits, mean, full, 0..) |o, v, m, cap, i| {
                if (o >= cap or m == 0) continue;
                const step = @min(m, cap - o);
                if (step > total - spent) continue;
                const w = @max(v, 1);
                const gain = (@as(f64, @floatFromInt(w)) * @as(f64, @floatFromInt(m))) / @as(f64, @floatFromInt(o +| step));
                if (best == null or gain > best_gain or (gain == best_gain and w > best_v)) {
                    best = i;
                    best_gain = gain;
                    best_v = w;
                }
            }
            const i = best orelse break;
            const step = @min(mean[i], full[i] - out[i]);
            out[i] += step;
            spent += step;
        }
    }

    // 2. Atomic resident promotion: top off hot loop layers (`visits[i] > min_v`) to exact `full[i]` when
    //    unspent slack + cooler layers' bytes above a safe reserve (`max(floor[j], uniform / 2)`) cover the gap.
    while (true) {
        const slack = total - spent;
        var cand: ?usize = null;
        var cand_gap: u64 = std.math.maxInt(u64);
        var cand_v: u32 = 0;
        for (out, visits, full, 0..) |o, v, cap, i| {
            const w = @max(v, 1);
            if (w <= min_v or o >= cap) continue;
            const gap = cap - o;
            if (cand != null and (gap > cand_gap or (gap == cand_gap and w <= cand_v))) continue;
            var avail: u64 = 0;
            for (out, visits, floor, full) |do, dv, df, dcap| {
                if (@max(dv, 1) >= w) continue;
                const reserve = @min(@max(df, uniform / 2), dcap);
                avail +|= do -| reserve;
            }
            if (slack +| avail < gap) continue;
            cand = i;
            cand_gap = gap;
            cand_v = w;
        }
        const ci = cand orelse break;
        const target_v = @max(visits[ci], 1);
        var need = full[ci] - out[ci];

        const from_slack = @min(need, slack);
        spent += from_slack;
        need -= from_slack;

        while (need > 0) {
            var donor: ?usize = null;
            var donor_metric: f64 = 0;
            var donor_spare: u64 = 0;
            for (out, visits, mean, floor, full, 0..) |o, v, m, f, cap, j| {
                const w = @max(v, 1);
                if (w >= target_v) continue;
                const reserve = @min(@max(f, uniform / 2), cap);
                if (o <= reserve) continue;
                const spare = o - reserve;
                if (counts) |rows| {
                    const row = rows[j];
                    const loss: f64 = if (row.len >= 2 and m > 0) blk: {
                        const top_slot: usize = @intCast((o -| 1) / m);
                        const hits = row[@min(top_slot, row.len - 2)];
                        break :blk (@as(f64, @floatFromInt(hits)) * @as(f64, @floatFromInt(w))) / @as(f64, @floatFromInt(m));
                    } else 0;
                    if (donor == null or loss < donor_metric or (loss == donor_metric and spare > donor_spare)) {
                        donor = j;
                        donor_metric = loss;
                        donor_spare = spare;
                    }
                } else {
                    const denom = @as(f64, @floatFromInt(w)) * @as(f64, @floatFromInt(@max(m, 1)));
                    const fill = @as(f64, @floatFromInt(o)) / denom;
                    if (donor == null or fill > donor_metric or (fill == donor_metric and spare > donor_spare)) {
                        donor = j;
                        donor_metric = fill;
                        donor_spare = spare;
                    }
                }
            }
            const dj = donor orelse break;
            const reserve = @min(@max(floor[dj], uniform / 2), full[dj]);
            const take = @min(need, @min(@max(mean[dj], 1), out[dj] - reserve));
            out[dj] -= take;
            need -= take;
        }
        if (need != 0) break;
        out[ci] = full[ci];
    }

    return true;
}

test "expert_stream profile visitWeightedAllot: depth <= 1 preserves exact non-loop behavior" {
    const t = std.testing;
    var w: [4]u32 = undefined;
    try t.expect(!visitWeightsFromSchedule(&w, null));
    try t.expectEqualSlices(u32, &.{ 1, 1, 1, 1 }, &w);
    try t.expect(!visitWeightsFromSchedule(&w, &.{ 0, 1, 2, 3 }));
    try t.expectEqualSlices(u32, &.{ 1, 1, 1, 1 }, &w);

    const mean = [_]u64{ 10, 10, 10 };
    const full = [_]u64{ 80, 80, 80 };
    const floor = [_]u64{ 10, 10, 10 };
    const visits = [_]u32{ 1, 1, 1 };
    var out: [3]u64 = undefined;

    // Unprofiled depth <= 1 returns false (falls back to uniform).
    try t.expect(!visitWeightedAllot(&out, null, &visits, &mean, &full, &floor, 40, 120));

    // Profiled depth <= 1 is the plain hits-per-byte greedy split:
    // floor = {10,10,10} starts every layer at slot 1 (10/10), so r1's next slot has hits=1 while r0 takes slots 1..4
    // (40,30,20,10) and r2 takes slots 1..7 (25 each) -> {50, 10, 80}.
    const r0 = [_]u64{ 50, 40, 30, 20, 10, 5, 1, 1, 0 };
    const r1 = [_]u64{ 100, 1, 1, 1, 1, 1, 1, 1, 0 };
    const r2 = [_]u64{ 25, 25, 25, 25, 25, 25, 25, 25, 0 };
    const counts = [_][]const u64{ &r0, &r1, &r2 };
    try t.expect(visitWeightedAllot(&out, &counts, &visits, &mean, &full, &floor, 46, 140));
    try t.expectEqualSlices(u64, &.{ 50, 10, 80 }, &out);
}

test "expert_stream profile visitWeightedAllot: short rows are skipped and a near-maxInt budget cannot overflow" {
    const t = std.testing;
    const visits = [_]u32{ 1, 1, 1 };

    // 0- and 1-element rows must be skipped cleanly instead of underflowing `row.len - 2`.
    const empty_row = [_]u64{};
    const one_row = [_]u64{100};
    const good_row = [_]u64{ 50, 10, 1 };
    const counts = [_][]const u64{ &empty_row, &one_row, &good_row };
    var out = [_]u64{ 0, 0, 0 };
    const mean = [_]u64{ 1024, 1024, 1024 };
    const full = [_]u64{ 4096, 4096, 4096 };
    const floor = [_]u64{ 0, 0, 0 };
    try t.expect(visitWeightedAllot(&out, &counts, &visits, &mean, &full, &floor, 1024, 4096));
    try t.expectEqualSlices(u64, &.{ 0, 0, 4096 }, &out);

    // Near-maxInt(u64) budget must not overflow `spent + step`.
    const visits_hi = [_]u32{1};
    var out_hi = [_]u64{0};
    const counts_hi = [_][]const u64{&good_row};
    const mean_hi = [_]u64{100};
    const full_hi = [_]u64{std.math.maxInt(u64)};
    const floor_hi = [_]u64{std.math.maxInt(u64) - 50};
    try t.expect(visitWeightedAllot(&out_hi, &counts_hi, &visits_hi, &mean_hi, &full_hi, &floor_hi, 100, std.math.maxInt(u64)));
    try t.expectEqual(std.math.maxInt(u64), out_hi[0]);
}

test "expert_stream profile visitWeightedAllot: DSv4.1 Loop-3 [24..36) promotes core to full 384/384 within budget and floor" {
    const t = std.testing;
    const layers = 40;
    const experts = 384;
    const expert_bytes: u64 = 1000;
    const pad_bytes: u64 = 64;
    const core_start = 24;
    const core_end = 36;
    const depth = 3;

    // Build exact Loop-3 visit schedule (64 visits: prelude 24 + 3*12 core + coda 4).
    var sched: [layers + (depth - 1) * (core_end - core_start)]u16 = undefined;
    var vi: usize = 0;
    for (0..core_start) |li| {
        sched[vi] = @intCast(li);
        vi += 1;
    }
    for (0..depth) |_| {
        for (core_start..core_end) |li| {
            sched[vi] = @intCast(li);
            vi += 1;
        }
    }
    for (core_end..layers) |li| {
        sched[vi] = @intCast(li);
        vi += 1;
    }
    try t.expectEqual(@as(usize, 64), vi);

    var visits: [layers]u32 = undefined;
    try t.expect(visitWeightsFromSchedule(&visits, &sched));
    for (0..layers) |li| {
        const want: u32 = if (li >= core_start and li < core_end) depth else 1;
        try t.expectEqual(want, visits[li]);
    }

    var mean: [layers]u64 = @splat(expert_bytes);
    var full: [layers]u64 = @splat(experts * expert_bytes + pad_bytes);
    const uniform_250: u64 = 250 * expert_bytes;
    const budget_250: u64 = uniform_250 * layers;
    var floor_250: [layers]u64 = @splat(@max(expert_bytes + pad_bytes, uniform_250 / 4));

    // 1. Unprofiled Loop-3 at 250/384: all 12 core layers hit exact full (384/384 + pad), non-core >= floor, total <= budget.
    var out_unprof: [layers]u64 = undefined;
    try t.expect(visitWeightedAllot(&out_unprof, null, &visits, &mean, &full, &floor_250, uniform_250, budget_250));
    var sum_unprof: u64 = 0;
    for (0..layers) |li| {
        try t.expect(out_unprof[li] >= floor_250[li]);
        try t.expect(out_unprof[li] <= full[li]);
        sum_unprof += out_unprof[li];
        if (li >= core_start and li < core_end) {
            try t.expectEqual(full[li], out_unprof[li]);
        } else {
            try t.expect(out_unprof[li] >= uniform_250 / 2);
        }
    }
    try t.expect(sum_unprof <= budget_250);

    // 2. Profiled Loop-3 at 250/384 with steep Zipf tail (0 hits on last 30 experts): atomic promotion still pins all 12 core layers at full!
    var prof_rows: [layers][experts + 1]u64 = undefined;
    var prof_slices: [layers][]const u64 = undefined;
    for (0..layers) |li| {
        for (0..experts) |s| {
            prof_rows[li][s] = if (s >= experts - 30) 0 else @as(u64, 10000) / @as(u64, @intCast(s + 1));
        }
        prof_rows[li][experts] = 0;
        prof_slices[li] = &prof_rows[li];
    }
    var out_prof: [layers]u64 = undefined;
    try t.expect(visitWeightedAllot(&out_prof, &prof_slices, &visits, &mean, &full, &floor_250, uniform_250, budget_250));
    var sum_prof: u64 = 0;
    for (0..layers) |li| {
        try t.expect(out_prof[li] >= floor_250[li]);
        try t.expect(out_prof[li] <= full[li]);
        sum_prof += out_prof[li];
        if (li >= core_start and li < core_end) {
            try t.expectEqual(full[li], out_prof[li]);
        } else {
            try t.expect(out_prof[li] >= uniform_250 / 2);
        }
    }
    try t.expect(sum_prof <= budget_250);

    // 3. Tight budget (100/384): core layers still get boosted above non-core without starving non-core below reserve/floor.
    const uniform_100: u64 = 100 * expert_bytes;
    const budget_100: u64 = uniform_100 * layers;
    var floor_100: [layers]u64 = @splat(@max(expert_bytes + pad_bytes, uniform_100 / 4));
    var out_tight: [layers]u64 = undefined;
    try t.expect(visitWeightedAllot(&out_tight, null, &visits, &mean, &full, &floor_100, uniform_100, budget_100));
    var sum_tight: u64 = 0;
    for (0..layers) |li| {
        try t.expect(out_tight[li] >= floor_100[li]);
        try t.expect(out_tight[li] <= full[li]);
        sum_tight += out_tight[li];
        if (li >= core_start and li < core_end) {
            try t.expect(out_tight[li] > uniform_100);
        } else {
            try t.expect(out_tight[li] >= uniform_100 / 2);
        }
    }
    try t.expect(sum_tight <= budget_100);
}

test "expert_stream: full-capacity GroupCache verifies non-identity slot mapping with zero evictions" {
    const t = std.testing;
    // Simulate a layer whose pool holds all 6 experts, pre-populated out of order (partial hits then remaining experts).
    var cache = try GroupCache.init(t.allocator, 6, 6);
    defer cache.deinit();

    var r1 = try cache.resolve(t.allocator, &.{ 4, 1 });
    defer r1.deinit(t.allocator);
    try t.expect(!r1.workspace);
    markResolvedReady(&cache, &r1);

    // Full warm loads all experts 0..5 without evicting 4 or 1; slots are NOT identity (expert 4 is in slot 0, expert 1 in slot 1).
    var r2 = try cache.resolve(t.allocator, &.{ 0, 1, 2, 3, 4, 5 });
    defer r2.deinit(t.allocator);
    try t.expect(!r2.workspace);
    try t.expectEqual(@as(usize, 2), r2.hits);
    try t.expectEqual(@as(usize, 4), r2.misses);
    markResolvedReady(&cache, &r2);

    try t.expectEqual(@as(i32, 0), cache.expert_to_slot[4]);
    try t.expectEqual(@as(i32, 1), cache.expert_to_slot[1]);
    var seen_slots: [6]bool = @splat(false);
    for (0..6) |e| {
        const slot = cache.expert_to_slot[e];
        try t.expect(slot >= 0 and slot < 6);
        try t.expect(cache.ready[@intCast(slot)]);
        try t.expectEqual(@as(u16, @intCast(e)), cache.slot_to_expert[@intCast(slot)]);
        try t.expect(!seen_slots[@intCast(slot)]);
        seen_slots[@intCast(slot)] = true;
    }
}

test "expert_stream profile visitWeightedAllot: unpromotable middle tier does not block hotter tier promotion" {
    const t = std.testing;
    const visits = [_]u32{ 1, 2, 3 };
    const mean = [_]u64{ 10, 10, 10 };
    const full = [_]u64{ 80, 70, 95 };
    const floor = [_]u64{ 10, 10, 10 };
    var out: [3]u64 = undefined;

    // After Phase 1 (`total = 140`, `uniform = 40` -> reserve = 20): out = {20, 50, 70}.
    // Tier-2 layer 1 has smaller gap (20) than tier-3 layer 2 (25), but tier-1 layer 0 has 0 spare above
    // reserve so layer 1 cannot promote; tier-3 layer 2 CAN borrow 25 from layer 1 (spare 30) and reach full 95.
    try t.expect(visitWeightedAllot(&out, null, &visits, &mean, &full, &floor, 40, 140));
    try t.expectEqual(@as(u64, 95), out[2]);
    try t.expectEqual(@as(u64, 25), out[1]);
    try t.expectEqual(@as(u64, 20), out[0]);
}

test "expert_stream GroupCache.victimSlot: SIMD matches scalar across empty, sub-vector, tails, lanes, and tie-breaks" {
    const t = std.testing;
    const scalar = struct {
        fn run(slot_to_expert: []const u16, ages: []const u64) u16 {
            var best: u16 = 0;
            for (slot_to_expert, 0..) |expert, i| {
                if (expert == std.math.maxInt(u16)) return @intCast(i);
                if (ages[i] < ages[best]) best = @intCast(i);
            }
            return best;
        }
    }.run;

    // Empty slice
    try t.expectEqual(@as(u16, 0), GroupCache.victimSlot(&.{}, &.{}));

    const lengths = [_]usize{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 31, 32, 35, 64, 129 };
    var prng = std.Random.DefaultPrng.init(0xCAC4_E001);
    const rnd = prng.random();
    for (lengths) |n| {
        const s2e = try t.allocator.alloc(u16, n);
        defer t.allocator.free(s2e);
        const ages = try t.allocator.alloc(u64, n);
        defer t.allocator.free(ages);

        // 1. All occupied, random ages with ties + boundary values (0 and maxInt(u64)).
        for (0..n) |i| {
            s2e[i] = @intCast(i % 1000);
            ages[i] = switch (i % 7) {
                0 => std.math.maxInt(u64),
                1 => 10,
                2 => 10,
                else => rnd.uintLessThan(u64, 50) + 1,
            };
        }
        try t.expectEqual(scalar(s2e, ages), GroupCache.victimSlot(s2e, ages));

        // 2. Place unique minimum at every lane position in first chunk and tail.
        for (0..@min(n, 17)) |pos| {
            @memset(ages, std.math.maxInt(u64));
            ages[pos] = 0;
            try t.expectEqual(scalar(s2e, ages), GroupCache.victimSlot(s2e, ages));
            // Also test equal minimum tie-break with a later duplicate.
            if (pos + 1 < n) {
                ages[n - 1] = 0;
                try t.expectEqual(scalar(s2e, ages), GroupCache.victimSlot(s2e, ages));
            }
        }

        // 3. Place empty slot (`maxInt(u16)`) at every lane position (including tail & multiple empties).
        for (0..@min(n, 17)) |pos| {
            for (0..n) |i| s2e[i] = @intCast(i % 1000);
            s2e[pos] = std.math.maxInt(u16);
            if (pos + 3 < n) s2e[pos + 3] = std.math.maxInt(u16);
            try t.expectEqual(scalar(s2e, ages), GroupCache.victimSlot(s2e, ages));
        }
    }
}
