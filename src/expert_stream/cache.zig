//! Pure MLX-free host-tier LRU / 2-segment SLRU cache, routing scratch, cache undo snapshots,
//! speculative cache-map helpers, and ready-slot clamping for expert streaming.
//!
//! Kept strictly acyclic under `src/expert_stream/`: imports only `std`.
const std = @import("std");

fn expectError(expected: anyerror, actual: anytype) !void {
    if (actual) |_| {
        const Payload = @typeInfo(@TypeOf(actual)).error_union.payload;
        std.debug.print("expected error.{s}, found a {s}\n", .{ @errorName(expected), @typeName(Payload) });
        return error.TestExpectedError;
    } else |err| if (err != expected) {
        std.debug.print("expected error.{s}, found error.{s}\n", .{ @errorName(expected), @errorName(err) });
        return error.TestUnexpectedError;
    }
}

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
    evictions: usize = 0,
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

    fn ensureSliceFilled(comptime T: type, allocator: std.mem.Allocator, buf: *[]T, need: usize, comptime fill: T) !void {
        if (buf.*.len >= need) return;
        const fresh = try allocator.alloc(T, need);
        @memset(fresh, fill);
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

        try ensureSliceFilled(usize, allocator, &self.last, max_experts, std.math.maxInt(usize));
        try ensureSliceFilled(u32, allocator, &self.counts, max_experts, 0);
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

pub const EvictionPolicy = enum(u8) {
    lru,
    slru,
};

pub const EnvPolicy = struct {
    policy: EvictionPolicy,
    explicit: bool,
    unknown: ?[]const u8 = null,
};

/// Parses `SUSHI_EXPERT_CACHE_POLICY` (`""` or `"slru"` -> `.slru`, `"lru"` -> `.lru`; `null` if unknown).
pub fn parseEvictionPolicy(raw: []const u8) ?EvictionPolicy {
    const s = std.mem.trim(u8, raw, " \t\r\n");
    if (s.len == 0 or std.ascii.eqlIgnoreCase(s, "slru")) return .slru;
    if (std.ascii.eqlIgnoreCase(s, "lru")) return .lru;
    return null;
}

/// Reads `SUSHI_EXPERT_CACHE_POLICY` (`lru` or `slru`; default `slru`).
pub fn policyFromEnv() EnvPolicy {
    const raw = std.c.getenv("SUSHI_EXPERT_CACHE_POLICY") orelse return .{ .policy = .slru, .explicit = false };
    const s = std.mem.span(raw);
    if (parseEvictionPolicy(s)) |p| return .{ .policy = p, .explicit = true };
    return .{ .policy = .slru, .explicit = true, .unknown = s };
}

/// Computes the protected-segment slot cap for `GroupCache`:
/// 75% protected / 25% probationary when `policy == .slru`, `capacity >= 4`, and `capacity < expert_count`,
/// always leaving at least 1 probationary slot (`1 <= protected_cap <= capacity - 1`).
/// Returns `0` (cleanly degrading to pure LRU) for `.lru`, tiny pools (`capacity < 4`), or full residency.
pub fn defaultProtectedCap(policy: EvictionPolicy, capacity: u16, expert_count: u16) u16 {
    if (policy != .slru or capacity < 4 or capacity >= expert_count) return 0;
    const raw: u32 = (@as(u32, capacity) * 3) / 4;
    return @intCast(@min(@max(@as(u32, 1), raw), @as(u32, capacity - 1)));
}

pub const GroupCache = struct {
    allocator: std.mem.Allocator,
    expert_to_slot: []i32,
    slot_to_expert: []u16,
    ages: []u64,
    ready: []bool,
    prefetch_seq: []u64,
    segments: []u8,
    swap_starved: []u8,
    /// Starts at `1` so demand ages produced by `nextTick()` are always `>= 2`, leaving age `1` exclusively
    /// for speculative `lru_tail` prefetches (avoiding a cold-start age-1 tie on the first demand resident).
    tick: u64 = 1,
    next_prefetch_seq: u64 = 0,
    protected_cap: u16 = 0,
    protected_count: u16 = 0,
    policy: EvictionPolicy = .slru,

    pub fn empty(allocator: std.mem.Allocator) GroupCache {
        return .{
            .allocator = allocator,
            .expert_to_slot = &.{},
            .slot_to_expert = &.{},
            .ages = &.{},
            .ready = &.{},
            .prefetch_seq = &.{},
            .segments = &.{},
            .swap_starved = &.{},
        };
    }

    pub fn init(allocator: std.mem.Allocator, capacity: u16, expert_count: u16) !GroupCache {
        return initWithPolicy(allocator, capacity, expert_count, .slru);
    }

    pub fn initWithPolicy(allocator: std.mem.Allocator, capacity: u16, expert_count: u16, policy: EvictionPolicy) !GroupCache {
        if (capacity == 0 or capacity > expert_count) return error.InvalidCacheCapacity;
        const expert_to_slot = try allocator.alloc(i32, expert_count);
        errdefer allocator.free(expert_to_slot);
        const slot_to_expert = try allocator.alloc(u16, capacity);
        errdefer allocator.free(slot_to_expert);
        const ages = try allocator.alloc(u64, capacity);
        errdefer allocator.free(ages);
        const ready = try allocator.alloc(bool, capacity);
        errdefer allocator.free(ready);
        const prefetch_seq = try allocator.alloc(u64, capacity);
        errdefer allocator.free(prefetch_seq);
        const segments = try allocator.alloc(u8, capacity);
        errdefer allocator.free(segments);
        const swap_starved = try allocator.alloc(u8, expert_count);
        @memset(swap_starved, 0);
        @memset(expert_to_slot, -1);
        @memset(slot_to_expert, std.math.maxInt(u16));
        @memset(ages, 0);
        @memset(ready, false);
        @memset(prefetch_seq, 0);
        @memset(segments, 0);
        return .{
            .allocator = allocator,
            .expert_to_slot = expert_to_slot,
            .slot_to_expert = slot_to_expert,
            .ages = ages,
            .ready = ready,
            .prefetch_seq = prefetch_seq,
            .segments = segments,
            .swap_starved = swap_starved,
            .protected_cap = defaultProtectedCap(policy, capacity, expert_count),
            .protected_count = 0,
            .policy = policy,
        };
    }

    pub fn deinit(self: *GroupCache) void {
        self.allocator.free(self.expert_to_slot);
        self.allocator.free(self.slot_to_expert);
        self.allocator.free(self.ages);
        self.allocator.free(self.ready);
        self.allocator.free(self.prefetch_seq);
        self.allocator.free(self.segments);
        self.allocator.free(self.swap_starved);
        self.* = undefined;
    }

    pub fn reset(self: *GroupCache) void {
        self.tick = 1;
        self.next_prefetch_seq = 0;
        self.protected_count = 0;
        @memset(self.expert_to_slot, -1);
        @memset(self.slot_to_expert, std.math.maxInt(u16));
        @memset(self.ages, 0);
        @memset(self.ready, false);
        @memset(self.prefetch_seq, 0);
        @memset(self.segments, 0);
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
        if (self.segments[slot] != 0) {
            std.debug.assert(self.protected_count > 0);
            self.segments[slot] = 0;
            self.protected_count -= 1;
        }
        self.slot_to_expert[slot] = std.math.maxInt(u16);
        self.ready[slot] = false;
        self.ages[slot] = 0;
        self.prefetch_seq[slot] = 0;
    }

    inline fn nextTick(self: *GroupCache) u64 {
        self.tick +%= 1;
        if (self.tick <= 1) self.tick = 2;
        return self.tick;
    }

    inline fn nextPrefetchSeq(self: *GroupCache) u64 {
        self.next_prefetch_seq +%= 1;
        if (self.next_prefetch_seq == 0) self.next_prefetch_seq = 1;
        return self.next_prefetch_seq;
    }

    /// True while `slot` holds a freshly prefetched entry not yet promoted by a demand hit.
    /// `touchHit` leaves `prefetch_seq` untouched (advancing `ages[slot]` past 1 and, under SLRU,
    /// promoting `segments[slot]` to 1), so `CacheUndo.touched` restores unconsumed-prefetch
    /// protection automatically with zero extra undo state.
    inline fn isUnconsumedPrefetch(self: *const GroupCache, slot: usize) bool {
        return self.segments[slot] == 0 and self.prefetch_seq[slot] != 0 and self.ages[slot] == 1;
    }

    fn findOldestProtected(self: *const GroupCache, exclude: u16) ?u16 {
        var best: ?u16 = null;
        var best_age: u64 = std.math.maxInt(u64);
        for (self.segments, self.ages, 0..) |seg, age, i| {
            if (seg != 1 or i == exclude) continue;
            if (best == null or age < best_age) {
                best = @intCast(i);
                best_age = age;
            }
        }
        return best;
    }

    /// Hot-path demand hit update.
    /// - Pure LRU (`.lru` or `protected_cap == 0`): bumps `ages[slot] = nextTick()`.
    /// - 2-segment SLRU: if `slot` is `ready` and probationary (`segments[slot] == 0`), promotes it
    ///   to protected (`segments[slot] = 1`) at protected MRU. If `protected_count > protected_cap`,
    ///   demotes the oldest protected slot (excluding `slot`) back to probationary MRU (Karedla SLRU).
    ///   Never promotes an unready slot.
    pub fn touchHit(self: *GroupCache, slot: u16) void {
        if (self.protected_cap == 0 or !self.ready[slot]) {
            self.ages[slot] = self.nextTick();
            return;
        }
        if (self.segments[slot] == 1) {
            self.ages[slot] = self.nextTick();
            return;
        }
        self.segments[slot] = 1;
        self.protected_count += 1;
        self.ages[slot] = self.nextTick();
        if (self.protected_count > self.protected_cap) {
            if (self.findOldestProtected(slot)) |demote_slot| {
                self.segments[demote_slot] = 0;
                self.protected_count -= 1;
                self.ages[demote_slot] = self.nextTick();
            }
        }
    }

    inline fn findEmptySlot(slot_to_expert: []const u16) ?u16 {
        const n = slot_to_expert.len;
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
        return null;
    }

    inline fn isPinned(self: *const GroupCache, slot: usize, pinned_last: []const usize) bool {
        const e = self.slot_to_expert[slot];
        return e != std.math.maxInt(u16) and pinned_last[e] != std.math.maxInt(usize);
    }

    /// Picks the oldest unpinned slot (optionally skipping `!ready` slots for speculative prefetch).
    /// Under SLRU (`protected_cap > 0`), prefers the oldest probationary (`segments[i] == 0`) slot
    /// and falls back to the oldest protected (`segments[i] == 1`) slot only when no eligible
    /// probationary slot exists.
    fn pickLruVictim(self: *const GroupCache, pinned_last: []const usize, skip_unready: bool) ?u16 {
        const n = self.slot_to_expert.len;
        if (self.protected_cap > 0) {
            var best_prob: ?u16 = null;
            var best_prob_age: u64 = std.math.maxInt(u64);
            var best_prob_pf: bool = false;
            var best_prot: ?u16 = null;
            var best_prot_age: u64 = std.math.maxInt(u64);
            for (0..n) |i| {
                if (self.isPinned(i, pinned_last)) continue;
                if (skip_unready and !self.ready[i]) continue;
                const a = self.ages[i];
                if (self.segments[i] == 0) {
                    const pf = self.isUnconsumedPrefetch(i);
                    if (best_prob == null or a < best_prob_age or (a == best_prob_age and pf and !best_prob_pf)) {
                        best_prob = @intCast(i);
                        best_prob_age = a;
                        best_prob_pf = pf;
                    }
                } else {
                    if (best_prot == null or a < best_prot_age) {
                        best_prot = @intCast(i);
                        best_prot_age = a;
                    }
                }
            }
            return best_prob orelse best_prot;
        }
        var best: ?u16 = null;
        var best_age: u64 = std.math.maxInt(u64);
        var best_pf: bool = false;
        for (0..n) |i| {
            if (self.isPinned(i, pinned_last)) continue;
            if (skip_unready and !self.ready[i]) continue;
            const a = self.ages[i];
            const pf = self.isUnconsumedPrefetch(i);
            if (best == null or a < best_age or (a == best_age and pf and !best_pf)) {
                best = @intCast(i);
                best_age = a;
                best_pf = pf;
            }
        }
        return best;
    }

    /// Picks a victim for speculative prefetch: skips pinned and `!ready` slots, prefers the oldest
    /// probationary non-prefetch (or already-consumed) resident so back-to-back unpinned prefetch jobs
    /// do not needlessly evict freshly prefetched entries before consumption when older probationary
    /// victims exist, next recycles the oldest unconsumed probationary prefetch (FIFO by `prefetch_seq`)
    /// so speculative mispredictions never flush the SLRU protected segment, and falls back to the oldest
    /// unpinned ready protected slot only when no probationary slot is eligible.
    fn pickPrefetchVictim(self: *const GroupCache, pinned_last: []const usize) ?u16 {
        const n = self.slot_to_expert.len;
        var best_prob: ?u16 = null;
        var best_prob_age: u64 = std.math.maxInt(u64);
        var best_prot: ?u16 = null;
        var best_prot_age: u64 = std.math.maxInt(u64);
        var best_pf: ?u16 = null;
        var best_pf_seq: u64 = std.math.maxInt(u64);
        for (0..n) |i| {
            if (self.isPinned(i, pinned_last)) continue;
            if (!self.ready[i]) continue;
            if (self.isUnconsumedPrefetch(i)) {
                const seq = self.prefetch_seq[i];
                if (best_pf == null or seq < best_pf_seq) {
                    best_pf = @intCast(i);
                    best_pf_seq = seq;
                }
            } else if (self.protected_cap > 0 and self.segments[i] != 0) {
                const a = self.ages[i];
                if (best_prot == null or a < best_prot_age) {
                    best_prot = @intCast(i);
                    best_prot_age = a;
                }
            } else {
                const a = self.ages[i];
                if (best_prob == null or a < best_prob_age) {
                    best_prob = @intCast(i);
                    best_prob_age = a;
                }
            }
        }
        return best_prob orelse best_pf orelse best_prot;
    }

    fn victim(self: *const GroupCache, pinned_last: []const usize) u16 {
        if (findEmptySlot(self.slot_to_expert)) |empty_slot| return empty_slot;
        if (self.pickLruVictim(pinned_last, false)) |slot| return slot;
        if (self.protected_cap > 0) {
            var best_prob: ?u16 = null;
            var best_prob_age: u64 = std.math.maxInt(u64);
            for (self.segments, self.ages, 0..) |seg, age, i| {
                if (seg != 0) continue;
                if (best_prob == null or age < best_prob_age) {
                    best_prob = @intCast(i);
                    best_prob_age = age;
                }
            }
            if (best_prob) |slot| return slot;
        }
        return victimSlot(self.slot_to_expert, self.ages);
    }

    fn victimSlot(slot_to_expert: []const u16, ages: []const u64) u16 {
        const n = slot_to_expert.len;
        std.debug.assert(ages.len == n);
        if (n == 0) return 0;
        if (findEmptySlot(slot_to_expert)) |empty_slot| return empty_slot;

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

    fn installSlot(self: *GroupCache, slot: u16, expert: u16, lru_tail: bool) u16 {
        const old = self.slot_to_expert[slot];
        if (old != std.math.maxInt(u16)) self.expert_to_slot[old] = -1;
        if (self.segments[slot] != 0) {
            std.debug.assert(self.protected_count > 0);
            self.segments[slot] = 0;
            self.protected_count -= 1;
        }
        self.slot_to_expert[slot] = expert;
        self.expert_to_slot[expert] = slot;
        self.ready[slot] = false;
        if (lru_tail) {
            // Speculative prefetches enter probationary at the LRU tail so unused mispredictions are evicted
            // first by demand misses, while `prefetch_seq` protects them against back-to-back unpinned
            // prefetch cannibalization when older non-prefetch victims exist.
            self.ages[slot] = 1;
            if (self.tick == 0) self.tick = 1;
            self.prefetch_seq[slot] = self.nextPrefetchSeq();
        } else {
            self.ages[slot] = self.nextTick();
            self.prefetch_seq[slot] = 0;
        }
        return slot;
    }

    fn admitEx(self: *GroupCache, expert: u16, pinned_last: []const usize) struct { slot: u16, evicted: bool } {
        const slot = self.victim(pinned_last);
        const evicted = self.slot_to_expert[slot] != std.math.maxInt(u16);
        return .{ .slot = self.installSlot(slot, expert, false), .evicted = evicted };
    }

    fn admit(self: *GroupCache, expert: u16, pinned_last: []const usize) u16 {
        return self.admitEx(expert, pinned_last).slot;
    }

    /// Speculative prefetch admission: fills empty slots first, skips current-batch pinned slots and
    /// pre-existing `!ready` slots, prefers older non-prefetch victims over freshly prefetched entries,
    /// and installs at the LRU tail so mispredictions evict before warm demand hits.
    fn admitPrefetch(self: *GroupCache, expert: u16, pinned_last: []const usize) ?u16 {
        if (findEmptySlot(self.slot_to_expert)) |empty_slot| {
            return self.installSlot(empty_slot, expert, true);
        }
        const slot = self.pickPrefetchVictim(pinned_last) orelse return null;
        return self.installSlot(slot, expert, true);
    }

    const RemapMode = enum { none, workspace_only, always };

    /// Valid until the scratch's next `begin`. When `write_remapped` is true, populates `remapped` only when
    /// `workspace` is true; when false, skips `union_slots` memset and `remapped` population unconditionally.
    pub fn resolveInto(self: *GroupCache, scratch: *RouteScratch, occurrences: []const u16, comptime write_remapped: bool) error{ExpertOutOfRange}!GroupResolution {
        return self.resolveIntoPinned(scratch, occurrences, &.{}, write_remapped);
    }

    /// `resolveInto` additionally protecting every expert in `pinned` (e.g. slots an in-flight GPU wave reads) from eviction.
    pub fn resolveIntoPinned(self: *GroupCache, scratch: *RouteScratch, occurrences: []const u16, pinned: []const u16, comptime write_remapped: bool) error{ExpertOutOfRange}!GroupResolution {
        return self.resolveIntoImpl(scratch, occurrences, pinned, if (write_remapped) .workspace_only else .none);
    }

    fn resolveIntoImpl(self: *GroupCache, scratch: *RouteScratch, occurrences: []const u16, pinned: []const u16, comptime remap: RemapMode) error{ExpertOutOfRange}!GroupResolution {
        std.debug.assert(scratch.in_route);
        const expert_count = self.expert_to_slot.len;
        std.debug.assert(scratch.last.len >= expert_count);
        std.debug.assert(scratch.counts.len >= expert_count);
        std.debug.assert(scratch.union_ids.capacity - scratch.union_ids.items.len >= occurrences.len);
        std.debug.assert(scratch.bindings.capacity - scratch.bindings.items.len >= occurrences.len);
        std.debug.assert(scratch.order.capacity >= occurrences.len);

        // `scratch.last` and `scratch.counts` are persistently maintained clean (`maxInt` / `0`)
        // via sparse-clear of only `union_ids` on exit, eliminating full-`expert_count` `@memset`.
        const last = scratch.last[0..expert_count];
        const counts = scratch.counts[0..expert_count];
        for (occurrences, 0..) |expert, i| {
            if (expert >= expert_count) {
                for (occurrences[0..i]) |prev| {
                    last[prev] = std.math.maxInt(usize);
                    counts[prev] = 0;
                }
                return error.ExpertOutOfRange;
            }
            last[expert] = i;
            counts[expert] += 1;
        }

        const union_start = scratch.union_ids.items.len;
        for (occurrences, 0..) |expert, i| {
            if (last[expert] == i) scratch.union_ids.appendAssumeCapacity(expert);
        }
        const union_ids = scratch.union_ids.items[union_start..];
        defer for (union_ids) |expert| {
            last[expert] = std.math.maxInt(usize);
            counts[expert] = 0;
        };
        var pinned_resident: usize = 0;
        for (pinned) |expert| {
            if (expert < expert_count and last[expert] == std.math.maxInt(usize)) {
                last[expert] = occurrences.len;
                if (self.expert_to_slot[expert] >= 0) pinned_resident += 1;
            }
        }
        defer for (pinned) |expert| {
            if (expert < expert_count and last[expert] == occurrences.len) {
                last[expert] = std.math.maxInt(usize);
            }
        };

        const workspace = union_ids.len + pinned_resident > self.slot_to_expert.len;
        const bindings_start = scratch.bindings.items.len;
        var hits: usize = 0;
        var misses: usize = 0;
        for (union_ids) |expert| {
            const raw_slot = self.expert_to_slot[expert];
            if (raw_slot >= 0 and self.ready[@intCast(raw_slot)]) {
                const slot: u16 = @intCast(raw_slot);
                scratch.bindings.appendAssumeCapacity(.{ .expert = expert, .slot = slot, .hit = true });
                self.touchHit(slot);
                hits += 1;
            } else {
                if (raw_slot >= 0) self.evict(@intCast(raw_slot));
                scratch.bindings.appendAssumeCapacity(.{ .expert = expert, .slot = null, .hit = false });
                misses += 1;
            }
        }
        const bindings = scratch.bindings.items[bindings_start..];

        const admission_cap = self.slot_to_expert.len -| (hits + pinned_resident);
        const admit_count = @min(admission_cap, misses);
        scratch.order.clearRetainingCapacity();
        for (bindings, 0..) |binding, i| {
            if (binding.hit) continue;
            scratch.order.appendAssumeCapacity(i);
        }
        const order = scratch.order.items;
        var admitted: usize = 0;
        var evictions: usize = 0;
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
                const adm = self.admitEx(bindings[i].expert, last);
                bindings[i].slot = adm.slot;
                if (adm.evicted) evictions += 1;
                admitted += 1;
            }
        } else {
            for (order[0..admit_count]) |i| {
                const adm = self.admitEx(bindings[i].expert, last);
                bindings[i].slot = adm.slot;
                if (adm.evicted) evictions += 1;
                admitted += 1;
            }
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
            .declined = misses - admitted,
            .evictions = evictions,
            .workspace = workspace,
        };
    }

    /// Speculative prefetch resolution: never promotes unconfirmed predictions, never evicts current-batch
    /// pinned or `!ready` slots, and inserts prefetched experts at the LRU tail so unused mispredictions are
    /// evicted before warm demand experts.
    pub fn resolvePrefetch(self: *GroupCache, allocator: std.mem.Allocator, occurrences: []const u16) !GroupResolution {
        return self.resolvePrefetchPinned(allocator, occurrences, &.{});
    }

    /// Like `resolvePrefetch`, additionally pinning every expert in `pinned` (e.g. active foreground route picks)
    /// so harvesting a parked prefetch can never evict an expert required by the imminent route.
    pub fn resolvePrefetchPinned(self: *GroupCache, allocator: std.mem.Allocator, occurrences: []const u16, pinned: []const u16) !GroupResolution {
        var scratch: RouteScratch = .{};
        defer scratch.deinit(allocator);
        try scratch.begin(allocator, occurrences.len, self.expert_to_slot.len);
        defer scratch.end();

        const expert_count = self.expert_to_slot.len;
        const last = scratch.last[0..expert_count];
        for (occurrences, 0..) |expert, i| {
            if (expert >= expert_count) return error.ExpertOutOfRange;
            last[expert] = i;
        }
        for (occurrences, 0..) |expert, i| {
            if (last[expert] == i) scratch.union_ids.appendAssumeCapacity(expert);
        }
        for (pinned) |expert| {
            if (expert < expert_count and last[expert] == std.math.maxInt(usize)) {
                last[expert] = occurrences.len;
            }
        }
        const union_ids_borrowed = scratch.union_ids.items;
        const workspace = union_ids_borrowed.len > self.slot_to_expert.len;
        if (workspace) {
            return .{
                .union_ids = try allocator.dupe(u16, union_ids_borrowed),
                .remapped = try allocator.alloc(u16, 0),
                .bindings = try allocator.alloc(Binding, 0),
                .hits = 0,
                .misses = union_ids_borrowed.len,
                .declined = union_ids_borrowed.len,
                .workspace = true,
            };
        }

        var hits: usize = 0;
        var misses: usize = 0;
        var admitted: usize = 0;
        // Pass 1: record ready hits and clear any stale `!ready` slots for misses in this batch before admitting.
        for (union_ids_borrowed) |expert| {
            const raw_slot = self.expert_to_slot[expert];
            if (raw_slot >= 0 and self.ready[@intCast(raw_slot)]) {
                scratch.bindings.appendAssumeCapacity(.{ .expert = expert, .slot = @intCast(raw_slot), .hit = true });
                hits += 1;
            } else {
                if (raw_slot >= 0) self.evict(@intCast(raw_slot));
                scratch.bindings.appendAssumeCapacity(.{ .expert = expert, .slot = null, .hit = false });
                misses += 1;
            }
        }
        // Pass 2: admit misses into oldest unpinned ready slots at the LRU tail.
        for (scratch.bindings.items) |*b| {
            if (b.hit) continue;
            if (self.admitPrefetch(b.expert, last)) |slot| {
                b.slot = slot;
                admitted += 1;
            }
        }
        const union_ids = try allocator.dupe(u16, union_ids_borrowed);
        errdefer allocator.free(union_ids);
        const remapped = try allocator.alloc(u16, 0);
        errdefer allocator.free(remapped);
        const bindings = try allocator.dupe(Binding, scratch.bindings.items);
        return .{
            .union_ids = union_ids,
            .remapped = remapped,
            .bindings = bindings,
            .hits = hits,
            .misses = misses,
            .declined = misses - admitted,
            .workspace = false,
        };
    }

    pub fn resolve(self: *GroupCache, allocator: std.mem.Allocator, occurrences: []const u16) !GroupResolution {
        var scratch: RouteScratch = .{};
        defer scratch.deinit(allocator);
        try scratch.begin(allocator, occurrences.len, self.expert_to_slot.len);
        defer scratch.end();
        const borrowed = try self.resolveIntoImpl(&scratch, occurrences, &.{}, .always);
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
    prefetch_seq: []u64,
    segments: []u8,
    tick: u64,
    next_prefetch_seq: u64,
    protected_count: u16,

    pub fn take(allocator: std.mem.Allocator, cache: *const GroupCache) !CacheSnapshot {
        const expert_to_slot = try allocator.dupe(i32, cache.expert_to_slot);
        errdefer allocator.free(expert_to_slot);
        const slot_to_expert = try allocator.dupe(u16, cache.slot_to_expert);
        errdefer allocator.free(slot_to_expert);
        const ages = try allocator.dupe(u64, cache.ages);
        errdefer allocator.free(ages);
        const ready = try allocator.dupe(bool, cache.ready);
        errdefer allocator.free(ready);
        const prefetch_seq = try allocator.dupe(u64, cache.prefetch_seq);
        errdefer allocator.free(prefetch_seq);
        const segments = try allocator.dupe(u8, cache.segments);
        return .{
            .expert_to_slot = expert_to_slot,
            .slot_to_expert = slot_to_expert,
            .ages = ages,
            .ready = ready,
            .prefetch_seq = prefetch_seq,
            .segments = segments,
            .tick = cache.tick,
            .next_prefetch_seq = cache.next_prefetch_seq,
            .protected_count = cache.protected_count,
        };
    }

    pub fn restore(self: *const CacheSnapshot, cache: *GroupCache) void {
        @memcpy(cache.expert_to_slot, self.expert_to_slot);
        @memcpy(cache.slot_to_expert, self.slot_to_expert);
        @memcpy(cache.ages, self.ages);
        @memcpy(cache.ready, self.ready);
        @memcpy(cache.prefetch_seq, self.prefetch_seq);
        @memcpy(cache.segments, self.segments);
        cache.tick = self.tick;
        cache.next_prefetch_seq = self.next_prefetch_seq;
        cache.protected_count = self.protected_count;
    }

    pub fn deinit(self: *CacheSnapshot, allocator: std.mem.Allocator) void {
        allocator.free(self.expert_to_slot);
        allocator.free(self.slot_to_expert);
        allocator.free(self.ages);
        allocator.free(self.ready);
        allocator.free(self.prefetch_seq);
        allocator.free(self.segments);
        self.* = undefined;
    }
};

pub const AgedSlot = struct { slot: u16, seg: u8 = 0, age: u64 };

/// What puts a cache back as it was before a `resolve`. Experts that all sit ready only touch their slots' ages,
/// segments, `protected_count`, and the tick (plus at most `demote_cap` oldest protected slots demoted by SLRU
/// promotions), which a log of those entries undoes with zero heap allocations on the hot path; a miss can move
/// any slot and takes a full copy.
pub const CacheUndo = union(enum) {
    touched: struct { tick: u64, protected_count: u16, first: usize, end: usize },
    full: CacheSnapshot,

    /// The log is the caller's, kept across routes; `experts` are the group-local ids about to be resolved.
    pub fn begin(allocator: std.mem.Allocator, aged: *std.ArrayList(AgedSlot), cache: *const GroupCache, experts: []const u16) !CacheUndo {
        if (allReady(cache, experts) and experts.len <= cache.ages.len) {
            var prob_hits: usize = 0;
            if (cache.protected_cap > 0) {
                for (experts, 0..) |expert, i| {
                    const slot: u16 = @intCast(cache.expert_to_slot[expert]);
                    if (cache.segments[slot] == 0 and std.mem.indexOfScalar(u16, experts[0..i], expert) == null) {
                        prob_hits += 1;
                    }
                }
            }
            const will_have = @as(usize, cache.protected_count) + prob_hits;
            const demote_cap = will_have -| @as(usize, cache.protected_cap);
            const max_ticks = experts.len +| demote_cap;
            if (demote_cap == 0 or (demote_cap <= 16 and cache.tick <= std.math.maxInt(u64) -| max_ticks -| 16)) {
                var dem_slot: [16]u16 = undefined;
                var dem_age: [16]u64 = undefined;
                var dem_len: usize = 0;
                if (demote_cap > 0) {
                    // Record up to `demote_cap` oldest protected slots NOT in `experts` (those in `experts` are
                    // already logged below), guaranteeing every slot that could be demoted is restored bit-for-bit.
                    for (cache.segments, cache.ages, 0..) |seg, age, idx| {
                        if (seg != 1) continue;
                        const s: u16 = @intCast(idx);
                        const e = cache.slot_to_expert[s];
                        if (e != std.math.maxInt(u16) and std.mem.indexOfScalar(u16, experts, e) != null) continue;
                        if (dem_len == demote_cap and age >= dem_age[dem_len - 1]) continue;
                        var pos = if (dem_len < demote_cap) dem_len else dem_len - 1;
                        while (pos > 0 and age < dem_age[pos - 1]) : (pos -= 1) {
                            dem_slot[pos] = dem_slot[pos - 1];
                            dem_age[pos] = dem_age[pos - 1];
                        }
                        dem_slot[pos] = s;
                        dem_age[pos] = age;
                        if (dem_len < demote_cap) dem_len += 1;
                    }
                }
                try aged.ensureUnusedCapacity(allocator, experts.len + dem_len);
                const first = aged.items.len;
                for (experts) |expert| {
                    const slot: u16 = @intCast(cache.expert_to_slot[expert]);
                    aged.appendAssumeCapacity(.{ .slot = slot, .seg = cache.segments[slot], .age = cache.ages[slot] });
                }
                for (dem_slot[0..dem_len], dem_age[0..dem_len]) |s, age| {
                    aged.appendAssumeCapacity(.{ .slot = s, .seg = 1, .age = age });
                }
                return .{ .touched = .{ .tick = cache.tick, .protected_count = cache.protected_count, .first = first, .end = aged.items.len } };
            }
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
                for (aged[t.first..t.end]) |entry| {
                    cache.ages[entry.slot] = entry.age;
                    cache.segments[entry.slot] = entry.seg;
                }
                cache.protected_count = t.protected_count;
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
    try t.expectEqualSlices(u64, want.prefetch_seq, cache.prefetch_seq);
    try t.expectEqualSlices(u8, want.segments, cache.segments);
    try t.expectEqual(want.tick, cache.tick);
    try t.expectEqual(want.next_prefetch_seq, cache.next_prefetch_seq);
    try t.expectEqual(want.protected_count, cache.protected_count);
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
            .tick = 1,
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
            .ages = .{ 2, 3 },
            .ready = .{ true, true },
            .tick = 3,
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
            .ages = .{ 5, 4 },
            .ready = .{ true, true },
            .tick = 5,
        },
        .{
            // Pure LRU evicts oldest slot 1 (age 4 < age 5).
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
            .ages = .{ 5, 6 },
            .ready = .{ true, true },
            .tick = 6,
        },
        .{
            // Workspace burst: expert 3 hits (slot 0); highest-count miss expert 4 (count=3) is admitted
            // into oldest unpinned slot 1, while lower-count misses (0, 1) spill to workspace (`declined = 2`).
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
            .ages = .{ 7, 8 },
            .ready = .{ true, true },
            .tick = 8,
        },
        .{
            // Demand miss on expert 0 evicts oldest slot 0 (age 7 < age 8).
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
            .ages = .{ 9, 8 },
            .ready = .{ false, true },
            .tick = 9,
        },
        .{
            // Unready slot 0 is evicted first -> re-admitted into empty slot 0.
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
            .ages = .{ 10, 8 },
            .ready = .{ true, true },
            .tick = 10,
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
    try expectError(error.ExpertOutOfRange, cache.resolve(t.allocator, &.{ 0, 5 }));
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
        try expectError(error.ExpertOutOfRange, cache.resolveInto(&scratch, &.{ 1, 5 }, true));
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
    try expectError(error.ExpertOutOfRange, clampCacheToReady(t.allocator, &cache, &.{6}, dst[0..1]));

    // Populate slots with experts 1 and 4 and mark them ready.
    var r = try cache.resolve(t.allocator, &.{ 1, 4 });
    defer r.deinit(t.allocator);
    markResolvedReady(&cache, &r);

    try clampCacheToReady(t.allocator, &cache, &src, &dst);
    try t.expectEqual(@as(u16, 1), dst[1]);
    try t.expectEqual(@as(u16, 4), dst[4]);
    for (dst) |e| try t.expect(e == 1 or e == 4);
    try t.expect(dst[0] != dst[3]);
    try expectError(error.ExpertOutOfRange, clampCacheToReady(t.allocator, &cache, &.{6}, dst[0..1]));
}

test "expert cache: invalidateUnready, reset, and tick wraparound preserve LRU invariants" {
    const t = std.testing;
    try expectError(error.InvalidCacheCapacity, GroupCache.init(t.allocator, 0, 4));
    try expectError(error.InvalidCacheCapacity, GroupCache.init(t.allocator, 5, 4));

    var cache = try GroupCache.init(t.allocator, 2, 4);
    defer cache.deinit();
    cache.tick = std.math.maxInt(u64);
    var r1 = try cache.resolve(t.allocator, &.{ 0, 1 });
    defer r1.deinit(t.allocator);
    // Wraparound skips 0 and 1 (reserved for empty and lru_tail prefetch) so demand ages stay >= 2.
    try t.expectEqual(@as(u64, 2), cache.ages[0]);
    try t.expectEqual(@as(u64, 3), cache.ages[1]);
    cache.markReady(0);

    // invalidateUnready drops slot 1 (unready) while preserving ready slot 0.
    cache.invalidateUnready();
    try t.expectEqual(@as(i32, 0), cache.expert_to_slot[0]);
    try t.expectEqual(@as(i32, -1), cache.expert_to_slot[1]);
    try t.expect(cache.ready[0]);
    try t.expect(!cache.ready[1]);
    try t.expectEqual(std.math.maxInt(u16), cache.slot_to_expert[1]);

    // reset clears all maps, ages, ready flags, starvation counts, and restores tick baseline to 1.
    cache.swap_starved[2] = 3;
    cache.reset();
    try t.expectEqual(@as(u64, 1), cache.tick);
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
///      dispatch with zero CPU `idswait` syncs) only when unspent slack plus cooler layers' bytes above a
///      high-residency safety reserve (`max(floor[j], uniform / 2, full[j] / 2)`) cover the gap AND (when profiled)
///      the net extra expected misses stay within `promote_max_extra_miss_frac` (3%) of a layer's profiled accesses.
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
                const slot: usize = @intCast(@min(o / m, @as(u64, row.len - 2)));
                const hits = row[slot];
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
                const slot: usize = @intCast(@min(o / m, @as(u64, row.len - 2)));
                const hits = row[slot];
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

    // 2. Atomic resident promotion: top off hot loop layers (`visits[i] > min_v`) to exact `full[i]` only when
    //    unspent slack + cooler layers' bytes above a high-residency reserve (`max(floor[j], uniform / 2, full[j] / 2)`)
    //    cover the gap AND (when profiled) the net miss-rate increase stays bounded. Never starving donors below 50%
    //    residency prevents tight streamed `--loop` budgets (e.g. 96 GB + 2.7bpw ~117/384 slots) from collapsing
    //    prelude/coda rate-group pools into union spills and 4x SSD miss storms, while high-headroom loads (250–300/384)
    //    still pin all core layers on GPU.
    const donorReserve = struct {
        fn of(f: u64, unif: u64, cap: u64) u64 {
            return @min(@max(f, @max(unif / 2, cap / 2)), cap);
        }
    }.of;
    const byteRangeHits = struct {
        fn of(row: []const u64, m: u64, lo: u64, hi: u64) f64 {
            if (row.len < 2 or m == 0 or lo >= hi) return 0;
            const max_slot: usize = row.len - 2;
            const tracked_bytes: u64 = @as(u64, row.len - 1) *| m;
            const tracked_hi = @min(hi, tracked_bytes);
            var sum: f64 = 0;
            var pos = lo;
            while (pos < tracked_hi) {
                const slot: usize = @intCast(pos / m);
                const rem = m - (pos % m);
                const step = @min(tracked_hi - pos, rem);
                sum += (@as(f64, @floatFromInt(row[slot])) * @as(f64, @floatFromInt(step))) / @as(f64, @floatFromInt(m));
                pos += step;
            }
            if (hi > tracked_hi) {
                const tail = hi - @max(lo, tracked_hi);
                sum += (@as(f64, @floatFromInt(row[max_slot])) * @as(f64, @floatFromInt(tail))) / @as(f64, @floatFromInt(m));
            }
            return sum;
        }
    }.of;
    const promote_max_extra_miss_frac: f64 = 0.03;
    const trial_cap = 512;
    var trial_buf: [trial_cap]u64 = undefined;
    var rejected_buf: [trial_cap]bool = @splat(false);
    const avg_layer_hits: f64 = if (counts) |rows| blk: {
        var total_hits: f64 = 0;
        var valid_rows: usize = 0;
        for (rows) |row| {
            if (row.len < 2) continue;
            var s: u128 = 0;
            for (row[0 .. row.len - 1]) |h| s += h;
            total_hits += @floatFromInt(s);
            valid_rows += 1;
        }
        break :blk if (valid_rows > 0) total_hits / @as(f64, @floatFromInt(valid_rows)) else 0;
    } else 0;

    while (true) {
        const slack = total - spent;
        var cand: ?usize = null;
        var cand_gap: u64 = std.math.maxInt(u64);
        var cand_v: u32 = 0;
        for (out, visits, full, 0..) |o, v, cap, i| {
            const w = @max(v, 1);
            if (w <= min_v or o >= cap) continue;
            if (i < trial_cap and rejected_buf[i]) continue;
            const gap = cap - o;
            if (cand != null and (gap > cand_gap or (gap == cand_gap and w <= cand_v))) continue;
            var avail: u64 = 0;
            for (out, visits, floor, full) |do, dv, df, dcap| {
                if (@max(dv, 1) >= w) continue;
                const reserve = donorReserve(df, uniform, dcap);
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

        const can_trial = counts != null and avg_layer_hits > 0 and n <= trial_cap;
        const work = if (can_trial) blk: {
            @memcpy(trial_buf[0..n], out);
            break :blk trial_buf[0..n];
        } else out;

        const from_slack = @min(need, slack);
        const next_spent = spent + from_slack;
        need -= from_slack;

        var donor_loss_hits: f64 = 0;
        while (need > 0) {
            var donor: ?usize = null;
            var donor_metric: f64 = 0;
            var donor_spare: u64 = 0;
            for (work, visits, mean, floor, full, 0..) |o, v, m, f, cap, j| {
                const w = @max(v, 1);
                if (w >= target_v) continue;
                const reserve = donorReserve(f, uniform, cap);
                if (o <= reserve) continue;
                const spare = o - reserve;
                if (counts) |rows| {
                    const row = rows[j];
                    const step_take = @min(need, @min(@max(m, 1), spare));
                    const loss: f64 = if (row.len >= 2 and m > 0)
                        (byteRangeHits(row, m, o - step_take, o) * @as(f64, @floatFromInt(w))) / @as(f64, @floatFromInt(step_take))
                    else
                        0;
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
            const reserve = donorReserve(floor[dj], uniform, full[dj]);
            const take = @min(need, @min(@max(mean[dj], 1), work[dj] - reserve));
            if (can_trial) {
                donor_loss_hits += byteRangeHits(counts.?[dj], mean[dj], work[dj] - take, work[dj]) * @as(f64, @floatFromInt(@max(visits[dj], 1)));
            }
            work[dj] -= take;
            need -= take;
        }
        if (need != 0) break;

        if (can_trial) {
            const cand_gain_hits = byteRangeHits(counts.?[ci], mean[ci], out[ci], full[ci]) * @as(f64, @floatFromInt(target_v));
            const net_extra = @max(0.0, donor_loss_hits - cand_gain_hits);
            if (net_extra > avg_layer_hits * promote_max_extra_miss_frac) {
                rejected_buf[ci] = true;
                continue;
            }
            @memcpy(out, work);
        }
        spent = next_spent;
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
    const full = [_]u64{ 80, 70, 105 };
    const floor = [_]u64{ 10, 10, 10 };
    var out: [3]u64 = undefined;

    // After Phase 1 (`total = 180`, `uniform = 60`): out = {30, 60, 90}.
    // Reserves are `max(floor, uniform/2, full/2)` = {40, 35, 52}.
    // Tier-2 layer 1 has smaller gap (10) than tier-3 layer 2 (15), but tier-1 layer 0 (30 <= 40) has 0 spare
    // above its 50%-of-full reserve so layer 1 cannot promote; tier-3 layer 2 CAN borrow 15 from layer 1
    // (spare 60 - 35 = 25) and reach full 105 while keeping layer 1 at 45 >= 35.
    try t.expect(visitWeightedAllot(&out, null, &visits, &mean, &full, &floor, 60, 180));
    try t.expectEqual(@as(u64, 105), out[2]);
    try t.expectEqual(@as(u64, 45), out[1]);
    try t.expectEqual(@as(u64, 30), out[0]);
}

test "expert_stream profile visitWeightedAllot: tight streamed loop (117/384) refuses donor starvation below 50% full" {
    const t = std.testing;
    const layers = 40;
    const experts = 384;
    const expert_bytes: u64 = 1000;
    const pad_bytes: u64 = 64;
    const core_start = 24;
    const core_end = 36;
    const uniform_117: u64 = 117 * expert_bytes;
    const budget_117: u64 = uniform_117 * layers;

    var visits: [layers]u32 = @splat(1);
    for (core_start..core_end) |li| visits[li] = 2;
    var mean: [layers]u64 = @splat(expert_bytes);
    var full: [layers]u64 = @splat(experts * expert_bytes + pad_bytes);
    var floor: [layers]u64 = @splat(@max(expert_bytes + pad_bytes, uniform_117 / 4));

    // Realistic heavy-tailed Zipf profile across all 384 experts (no zero tail).
    var prof_rows: [layers][experts + 1]u64 = undefined;
    var prof_slices: [layers][]const u64 = undefined;
    for (0..layers) |li| {
        for (0..experts) |s| {
            prof_rows[li][s] = @as(u64, 100_000) / @as(u64, @intCast(s + 4));
        }
        prof_rows[li][experts] = 0;
        prof_slices[li] = &prof_rows[li];
    }

    // 1. Plain non-loop baseline (`depth = 1`) vs visit-weighted loop (`depth = 2`) at 117/384.
    var visits_plain: [layers]u32 = @splat(1);
    var out_plain: [layers]u64 = undefined;
    try t.expect(visitWeightedAllot(&out_plain, &prof_slices, &visits_plain, &mean, &full, &floor, uniform_117, budget_117));

    var out_loop: [layers]u64 = undefined;
    try t.expect(visitWeightedAllot(&out_loop, &prof_slices, &visits, &mean, &full, &floor, uniform_117, budget_117));

    // Phase 2 must NOT raid prelude/coda layers down to uniform/2 (58 slots) to force partial core layers to 384.
    var hits_plain: u128 = 0;
    var hits_loop: u128 = 0;
    for (0..layers) |li| {
        if (li < core_start or li >= core_end) {
            try t.expect(out_loop[li] >= 75 * expert_bytes);
        } else {
            try t.expect(out_loop[li] > uniform_117);
            try t.expect(out_loop[li] < full[li]);
        }
        const sp: usize = @intCast(@min(out_plain[li] / expert_bytes, experts));
        const sl: usize = @intCast(@min(out_loop[li] / expert_bytes, experts));
        for (0..sp) |s| hits_plain += @as(u128, prof_rows[li][s]) * visits[li];
        for (0..sl) |s| hits_loop += @as(u128, prof_rows[li][s]) * visits[li];
    }
    // Visit-weighted loop allotment must strictly improve (not regress!) expected hits vs plain depth=1 allotment.
    try t.expect(hits_loop > hits_plain);

    // 2. Even when a donor is above 50% of full, a profiled promotion whose net extra donor misses exceed 3%
    //    of a layer's profiled accesses is rejected without mutating `out`.
    const v2 = [_]u32{ 1, 2 };
    const m2 = [_]u64{ 10, 10 };
    const full2 = [_]u64{ 100, 100 };
    const floor2 = [_]u64{ 10, 10 };
    // Layer 0 has uniform high hits across slots 0..9 (1000 each = 10000 total); layer 1 has 1000 on 0..5 and 0 on 6..9.
    // Total budget = 140 (uniform 70): Phase 1 allocates layer 1 = 60, layer 0 = 80 (above full/2 = 50 -> spare 30,
    // plus slack 0; gap for layer 1 is 40 > 30 so let total = 150 -> Phase 1 allocates layer 1 = 60, layer 0 = 90,
    // spare above 50 is 40 == gap 40!). Raiding 40 bytes (4 slots * 1000 = 4000 hits, 50% of avg layer hits 8000!)
    // to buy 4 zero-hit slots in layer 1 MUST be rejected by the net-miss cost gate.
    const row_hi = [_]u64{ 1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000, 0 };
    const row_tail0 = [_]u64{ 1000, 1000, 1000, 1000, 1000, 1000, 0, 0, 0, 0, 0 };
    const c2 = [_][]const u64{ &row_hi, &row_tail0 };
    var out2: [2]u64 = undefined;
    try t.expect(visitWeightedAllot(&out2, &c2, &v2, &m2, &full2, &floor2, 75, 150));
    try t.expectEqualSlices(u64, &.{ 90, 60 }, &out2);
}

test "expert_stream profile visitWeightedAllot: Phase-2 slot-boundary straddling, full-cap gain bound, and multi-candidate skip" {
    const t = std.testing;

    // 1. Donor straddling a slot boundary (e.g. `pad_bytes = 64`, `work[0] = 6064 -> 5064` with `row0[5] = 1000` and
    //    `row0[6] = 0`) loses 936/1000 of slot 5 (12.5% of avg_layer_hits 7500 >> 3%) and MUST be rejected rather than
    //    mis-priced at `top_slot = 6` (`0` hits).
    {
        const v = [_]u32{ 1, 2 };
        const m = [_]u64{ 1000, 1000 };
        const full = [_]u64{ 10064, 10064 };
        const floor = [_]u64{ 1064, 1064 };
        const row0 = [_]u64{ 1000, 1000, 1000, 1000, 1000, 1000, 0, 0, 0, 0, 0 };
        const row1 = [_]u64{ 1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000, 0, 0 };
        const counts = [_][]const u64{ &row0, &row1 };
        var out: [2]u64 = undefined;
        // Phase 1 spends 2128 (floor) + 8000 (layer 1 -> 9064) + 5000 (layer 0 -> 6064) = 15128.
        try t.expect(visitWeightedAllot(&out, &counts, &v, &m, &full, &floor, 7564, 15128));
        try t.expectEqualSlices(u64, &.{ 6064, 9064 }, &out);
    }

    // 2. Donor selection must price the full `step_take` interval, choosing donor 1 (`8000 -> 7000`, losing 50 hits)
    //    instead of donor 0 (`6064 -> 5064`, whose top byte is in 0-hit slot 6 but 936 bytes sit in 1000-hit slot 5).
    {
        const v = [_]u32{ 1, 1, 2 };
        const m = [_]u64{ 1000, 1000, 1000 };
        const full = [_]u64{ 10064, 10064, 10064 };
        const floor = [_]u64{ 1064, 1064, 1064 };
        const row0 = [_]u64{ 1000, 1000, 1000, 1000, 1000, 1000, 0, 0, 0, 0, 0 };
        const row1 = [_]u64{ 1000, 1000, 1000, 1000, 1000, 1000, 50, 50, 0, 0, 0 };
        const row2 = [_]u64{ 1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000, 0, 0 };
        const counts = [_][]const u64{ &row0, &row1, &row2 };
        var out: [3]u64 = undefined;
        // Phase 1: floor 3192 + layer 2 (8000 -> 9064) + layer 0 (5000 -> 6064) + layer 1 (7000 -> 8064) = 23192.
        // Phase 2 promotes layer 2 (+1000 -> 10064) by taking 1000 from donor 1 (loss = 46.8 hits <= 3% of ~7033),
        // leaving donor 0 completely untouched at 6064.
        try t.expect(visitWeightedAllot(&out, &counts, &v, &m, &full, &floor, 7730, 23192));
        try t.expectEqualSlices(u64, &.{ 6064, 7064, 10064 }, &out);
    }

    // 3. `cand_gain_hits` must stop at `full[ci]` when `full[ci] < (row.len - 1) * m` (e.g. dropped experts) so hits
    //    in unallocated slots beyond `full[ci]` cannot disguise an expensive raid.
    {
        const v = [_]u32{ 1, 2 };
        const m = [_]u64{ 10, 10 };
        const full = [_]u64{ 100, 60 };
        const floor = [_]u64{ 10, 10 };
        const row0 = [_]u64{ 1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000, 0 };
        // Layer 1 has full = 60 (slots 0..5), with 0 hits on slots 4..5 and huge hits on unreachable slots 6..9.
        const row1 = [_]u64{ 1000, 1000, 1000, 1000, 0, 0, 9000, 9000, 9000, 9000, 0 };
        const counts = [_][]const u64{ &row0, &row1 };
        var out: [2]u64 = undefined;
        // Phase 1: floor 20 + layer 1 (30 -> 40) + layer 0 (80 -> 90) = 130.
        // Phase 2 gap for layer 1 is 20 (slots 4..5, 0 hits); raiding 20 from donor 0 loses 2000 hits (> 3% of 25000 = 750).
        try t.expect(visitWeightedAllot(&out, &counts, &v, &m, &full, &floor, 65, 130));
        try t.expectEqualSlices(u64, &.{ 90, 40 }, &out);
    }

    // 4. Rejecting one hot candidate (`rejected_buf[ci] = true`) must NOT block another promotable core candidate.
    {
        const v = [_]u32{ 1, 2, 2 };
        const m = [_]u64{ 10, 10, 10 };
        const full = [_]u64{ 100, 100, 100 };
        const floor = [_]u64{ 10, 10, 10 };
        // Phase 1 (total 240, uniform 80): donor 0 -> 90 (900 > 420*2=840 on slots 6..8), core 1 -> 80 (gap 20), core 2 -> 70 (gap 30).
        // Phase 2 tries core 1 first (smaller gap 20): donor loss 1800, gain 0 -> rejected (1800 > 3% of ~8620 = 258.6).
        // Phase 2 then tries core 2 (gap 30): donor loss 2700, gain 3*420*2 = 2520 -> net_extra 180 <= 258.6 -> promoted!
        const row0 = [_]u64{ 1000, 1000, 1000, 1000, 1000, 1000, 900, 900, 900, 900, 0 };
        const row1 = [_]u64{ 1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000, 0, 0, 0 };
        const row2 = [_]u64{ 1000, 1000, 1000, 1000, 1000, 1000, 1000, 420, 420, 420, 0 };
        const counts = [_][]const u64{ &row0, &row1, &row2 };
        var out: [3]u64 = undefined;
        try t.expect(visitWeightedAllot(&out, &counts, &v, &m, &full, &floor, 80, 240));
        try t.expectEqualSlices(u64, &.{ 60, 80, 100 }, &out);
    }

    // 5. Boundary safety: near-maxInt(u64) hit counts, `floor > full` / `full == 0` / `uniform/2 > full`, and
    //    `n > trial_cap` fallback (`520` layers) must never overflow, panic, or violate reserve/budget invariants.
    {
        const v = [_]u32{ 1, 2, 1 };
        const m = [_]u64{ 10, 10, 10 };
        const full = [_]u64{ 50, 100, 0 };
        const floor = [_]u64{ 80, 10, 10 };
        const hi = std.math.maxInt(u64);
        const row_max = [_]u64{ hi, hi, hi, hi, hi, hi, hi, hi, hi, hi, 0 };
        const row_zero = [_]u64{ hi, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 };
        const counts = [_][]const u64{ &row_max, &row_zero, &row_max };
        var out: [3]u64 = undefined;
        try t.expect(visitWeightedAllot(&out, &counts, &v, &m, &full, &floor, 120, 110));
        try t.expectEqualSlices(u64, &.{ 50, 60, 0 }, &out);

        const big_n = 520;
        var v_big: [big_n]u32 = @splat(1);
        v_big[big_n - 1] = 2;
        var m_big: [big_n]u64 = @splat(10);
        var full_big: [big_n]u64 = @splat(100);
        var floor_big: [big_n]u64 = @splat(10);
        const row_donor = [_]u64{ 1000, 900, 800, 700, 600, 500, 400, 300, 200, 100, 0 };
        const row_core = [_]u64{ 1000, 900, 800, 700, 600, 500, 400, 300, 0, 0, 0 };
        var counts_big: [big_n][]const u64 = @splat(&row_donor);
        counts_big[big_n - 1] = &row_core;
        var out_big: [big_n]u64 = undefined;
        const uniform_big: u64 = 60;
        const total_big: u64 = uniform_big * big_n;
        try t.expect(visitWeightedAllot(&out_big, &counts_big, &v_big, &m_big, &full_big, &floor_big, uniform_big, total_big));
        var sum_big: u64 = 0;
        for (out_big, 0..) |o, idx| {
            try t.expect(o <= full_big[idx]);
            if (idx + 1 < big_n) try t.expect(o >= 50) else try t.expectEqual(@as(u64, 100), o);
            sum_big += o;
        }
        try t.expect(sum_big <= total_big);
    }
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

test "GroupCache: prefill workspace chunks admit hot prompt experts and LRU-tail prefetch evicts mispredictions first" {
    const t = std.testing;
    const E: u16 = 64;
    const cap: u16 = 32;
    var cache = try GroupCache.init(t.allocator, cap, E);
    defer cache.deinit();
    var scratch: RouteScratch = .{};
    defer scratch.deinit(t.allocator);

    // Preload warm-cache experts 0..31.
    var init_ids: [cap]u16 = undefined;
    for (&init_ids, 0..) |*id, i| id.* = @intCast(i);
    try scratch.begin(t.allocator, cap, E);
    const warm = try cache.resolveInto(&scratch, &init_ids, false);
    for (warm.bindings) |b| cache.markReady(b.slot.?);
    scratch.end();

    // Prompt working set uses experts 32..55 heavily (5x each) plus 8 warm experts (1x each) + 8 cold tail (1x each).
    var chunk: [5 * 24 + 8 + 8]u16 = undefined;
    var pos: usize = 0;
    for (32..56) |e| {
        for (0..5) |_| {
            chunk[pos] = @intCast(e);
            pos += 1;
        }
    }
    for (0..8) |e| {
        chunk[pos] = @intCast(e);
        pos += 1;
    }
    for (56..64) |e| {
        chunk[pos] = @intCast(e);
        pos += 1;
    }

    // Chunk 1 hits only the 8 warm experts and must admit all 24 hot prompt experts (32..55) into cache.
    try scratch.begin(t.allocator, chunk.len, E);
    const c1 = try cache.resolveInto(&scratch, &chunk, false);
    try t.expect(c1.workspace);
    try t.expectEqual(@as(usize, 8), c1.hits);
    try t.expectEqual(@as(usize, 8), c1.declined); // 32 misses, 24 slots free after 8 hits -> 24 admitted, 8 declined
    for (c1.bindings) |b| if (!b.hit) if (b.slot) |sl| cache.markReady(sl);
    scratch.end();

    // Chunk 2 on the same prompt working set must hit all 32 active experts (8 warm + 24 hot prompt experts).
    try scratch.begin(t.allocator, chunk.len, E);
    const c2 = try cache.resolveInto(&scratch, &chunk, false);
    try t.expectEqual(@as(usize, 32), c2.hits);
    for (c2.bindings) |b| if (!b.hit) if (b.slot) |sl| cache.markReady(sl);
    scratch.end();

    // Speculative prefetch inserts mispredicted expert 63 at the LRU tail (age = 1), so the very next
    // demand miss evicts expert 63 before any warm demand resident.
    var pf = try cache.resolvePrefetch(t.allocator, &.{63});
    defer pf.deinit(t.allocator);
    try t.expectEqual(@as(usize, 0), pf.declined);
    const pf_slot = pf.bindings[0].slot.?;
    try t.expectEqual(@as(u64, 1), cache.ages[pf_slot]);
    cache.markReady(pf_slot);

    try scratch.begin(t.allocator, 1, E);
    const dm = try cache.resolveInto(&scratch, &.{62}, false);
    try t.expectEqual(pf_slot, dm.bindings[0].slot.?);
    try t.expectEqual(@as(i32, -1), cache.expert_to_slot[63]);
    cache.markReady(dm.bindings[0].slot.?);
    scratch.end();
}

fn assertSlruInvariants(cache: *const GroupCache) !void {
    const t = std.testing;
    var prot: usize = 0;
    for (cache.segments, 0..) |seg, s| {
        try t.expect(seg <= 1);
        if (seg == 1) {
            try t.expect(cache.slot_to_expert[s] != std.math.maxInt(u16));
            try t.expect(cache.ready[s]);
            prot += 1;
        }
    }
    try t.expectEqual(prot, @as(usize, cache.protected_count));
    try t.expect(cache.protected_count <= cache.protected_cap);
}

fn assertBindingInvariants(cache: *const GroupCache, bindings: []const Binding) !void {
    const t = std.testing;
    const n = cache.slot_to_expert.len;
    // 1. Bijection between `slot_to_expert` and `expert_to_slot`.
    for (cache.slot_to_expert, 0..) |e, s| {
        if (e != std.math.maxInt(u16)) {
            try t.expectEqual(@as(i32, @intCast(s)), cache.expert_to_slot[e]);
        }
    }
    for (cache.expert_to_slot, 0..) |raw, e| {
        if (raw >= 0) {
            try t.expectEqual(@as(u16, @intCast(e)), cache.slot_to_expert[@intCast(raw)]);
        }
    }
    try assertSlruInvariants(cache);
    // 2. Every bound slot in this step is unique, maps back to its binding's expert, and hits stay ready.
    var seen_slots: [64]bool = @splat(false);
    try t.expect(n <= seen_slots.len);
    for (bindings) |b| {
        if (b.slot) |slot| {
            try t.expect(!seen_slots[slot]);
            seen_slots[slot] = true;
            try t.expectEqual(b.expert, cache.slot_to_expert[slot]);
            try t.expectEqual(@as(i32, @intCast(slot)), cache.expert_to_slot[b.expert]);
            if (b.hit) try t.expect(cache.ready[slot]);
        } else {
            try t.expect(!b.hit);
        }
    }
}

test "C4 regression: GroupCache never evicts or aliases current-step hits or admissions across !workspace, workspace, and resolvePrefetch" {
    const t = std.testing;

    // 1. Concrete cap=3 counterexamples: hits and earlier admissions in the same step stay pinned.
    {
        var cache = try GroupCache.init(t.allocator, 3, 8);
        defer cache.deinit();
        var scratch: RouteScratch = .{};
        defer scratch.deinit(t.allocator);

        for (0..4) |_| {
            try scratch.begin(t.allocator, 2, 8);
            const r = try cache.resolveInto(&scratch, &.{ 3, 4 }, false);
            for (r.bindings) |b| if (!b.hit) if (b.slot) |sl| cache.markReady(sl);
            scratch.end();
        }
        try scratch.begin(t.allocator, 1, 8);
        const r0 = try cache.resolveInto(&scratch, &.{0}, false);
        cache.markReady(r0.bindings[0].slot.?);
        scratch.end();

        // Resolving {0, 1, 2} (!workspace) keeps 0 pinned and assigns distinct slots to 1 & 2.
        try scratch.begin(t.allocator, 3, 8);
        const r = try cache.resolveInto(&scratch, &.{ 0, 1, 2 }, false);
        try assertBindingInvariants(&cache, r.bindings);
        try t.expectEqual(@as(usize, 1), r.hits);
        try t.expectEqual(@as(usize, 2), r.misses);
        try t.expectEqual(@as(usize, 0), r.declined);
        for (r.bindings) |b| if (!b.hit) cache.markReady(b.slot.?);
        scratch.end();

        // Workspace burst {0, 5, 6, 7, 3}: 0 hits and stays pinned while top misses fill remaining slots.
        try scratch.begin(t.allocator, 5, 8);
        const rw = try cache.resolveInto(&scratch, &.{ 0, 5, 6, 7, 3 }, false);
        try assertBindingInvariants(&cache, rw.bindings);
        for (rw.bindings) |b| if (!b.hit) if (b.slot) |sl| cache.markReady(sl);
        scratch.end();

        // resolvePrefetch counterexample: oldest slot holding current-batch hit 0 must NOT be evicted by miss 5.
        var pf_cache = try GroupCache.init(t.allocator, 3, 8);
        defer pf_cache.deinit();
        try scratch.begin(t.allocator, 3, 8);
        const init_r = try pf_cache.resolveInto(&scratch, &.{ 0, 1, 2 }, false);
        for (init_r.bindings) |b| pf_cache.markReady(b.slot.?);
        scratch.end();
        pf_cache.ages[@intCast(pf_cache.expert_to_slot[0])] = 1;
        pf_cache.ages[@intCast(pf_cache.expert_to_slot[1])] = 100;
        pf_cache.ages[@intCast(pf_cache.expert_to_slot[2])] = 200;
        const slot0 = pf_cache.expert_to_slot[0];
        var pfr = try pf_cache.resolvePrefetch(t.allocator, &.{ 5, 0 });
        defer pfr.deinit(t.allocator);
        try assertBindingInvariants(&pf_cache, pfr.bindings);
        try t.expectEqual(@as(usize, 1), pfr.hits);
        try t.expectEqual(@as(usize, 0), pfr.declined);
        try t.expectEqual(slot0, pf_cache.expert_to_slot[0]);
        // Slot holding 1 (age 100) was evicted for 5, not slot holding current-batch hit 0 (age 1).
        try t.expectEqual(@as(i32, -1), pf_cache.expert_to_slot[1]);
    }

    // 2. Randomized invariant fuzz across capacities 1..16, .lru and .slru, !workspace, workspace, and resolvePrefetch.
    var prng = std.Random.DefaultPrng.init(0xC4_F022);
    const rng = prng.random();
    for ([_]EvictionPolicy{ .lru, .slru }) |policy| {
        for ([_]u16{ 1, 2, 3, 4, 6, 8, 12, 16 }) |cap| {
            const E: u16 = cap * 3 + 2;
            var cache = try GroupCache.initWithPolicy(t.allocator, cap, E, policy);
            defer cache.deinit();
            var scratch: RouteScratch = .{};
            defer scratch.deinit(t.allocator);
            var occ: [32]u16 = undefined;

            for (0..120) |step| {
                const kind = step % 3;
                const len: usize = switch (kind) {
                    0 => 1 + rng.uintLessThan(usize, cap), // !workspace (distinct <= cap)
                    1 => cap + 1 + rng.uintLessThan(usize, @min(@as(usize, 12), @as(usize, E))), // workspace
                    else => 1 + rng.uintLessThan(usize, cap + 1), // resolvePrefetch
                };
                for (occ[0..len]) |*e| e.* = rng.uintLessThan(u16, E);

                if (kind == 2) {
                    var pfr = try cache.resolvePrefetch(t.allocator, occ[0..len]);
                    defer pfr.deinit(t.allocator);
                    try assertBindingInvariants(&cache, pfr.bindings);
                    for (pfr.bindings) |b| if (!b.hit) if (b.slot) |sl| cache.markReady(sl);
                } else {
                    try scratch.begin(t.allocator, len, E);
                    const r = try cache.resolveInto(&scratch, occ[0..len], true);
                    try assertBindingInvariants(&cache, r.bindings);
                    if (!r.workspace) {
                        try t.expectEqual(@as(usize, 0), r.declined);
                    }
                    for (r.bindings) |b| if (!b.hit) if (b.slot) |sl| cache.markReady(sl);
                    scratch.end();
                }
            }
        }
    }
}

test "GroupCache.resolveInto sparse-clear: scratch.last and scratch.counts stay clean across hits, misses, and ExpertOutOfRange" {
    const t = std.testing;
    const E: u16 = 64;
    var cache = try GroupCache.init(t.allocator, 4, E);
    defer cache.deinit();
    var scratch: RouteScratch = .{};
    defer scratch.deinit(t.allocator);

    // Trigger an out-of-range error mid-slice and verify all prior touched entries are cleaned.
    try scratch.begin(t.allocator, 8, E);
    try expectError(error.ExpertOutOfRange, cache.resolveInto(&scratch, &.{ 3, 17, 3, E, 5 }, false));
    for (scratch.last[0..E]) |v| try t.expectEqual(std.math.maxInt(usize), v);
    for (scratch.counts[0..E]) |c| try t.expectEqual(@as(u32, 0), c);
    scratch.end();

    // Repeated valid resolves (including workspace spill and duplicates) always restore clean invariant.
    for ([_][]const u16{
        &.{ 1, 5, 1, 9 },
        &.{ 0, 1, 2, 3, 4, 5, 6 },
        &.{},
        &.{ 63, 63, 0 },
    }) |occ| {
        try scratch.begin(t.allocator, occ.len, E);
        const r = try cache.resolveInto(&scratch, occ, true);
        for (r.bindings) |b| if (!b.hit) if (b.slot) |sl| cache.markReady(sl);
        for (scratch.last[0..E]) |v| try t.expectEqual(std.math.maxInt(usize), v);
        for (scratch.counts[0..E]) |c| try t.expectEqual(@as(u32, 0), c);
        scratch.end();
    }
}

test "GroupCache.resolveInto sparse-clear stress across random expert sets, spills, empties, and errors" {
    const t = std.testing;
    const E: u16 = 256;
    var cache = try GroupCache.init(t.allocator, 16, E);
    defer cache.deinit();
    var scratch: RouteScratch = .{};
    defer scratch.deinit(t.allocator);

    var rng: u64 = 0x9E37_79B9_7F4A_7C15;
    var occ_buf: [64]u16 = undefined;
    for (0..200) |round| {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        const len: usize = @intCast(rng % 40);
        for (0..len) |j| {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            occ_buf[j] = @intCast(rng % E);
        }
        try scratch.begin(t.allocator, len, E);
        if (round % 17 == 0 and len > 0) {
            // Inject ExpertOutOfRange at first, middle, or last index.
            const bad_pos = (round / 17) % len;
            occ_buf[bad_pos] = E + @as(u16, @intCast(round % 5));
            const res_err = if ((round & 1) == 0)
                cache.resolveInto(&scratch, occ_buf[0..len], true)
            else
                cache.resolveInto(&scratch, occ_buf[0..len], false);
            try expectError(error.ExpertOutOfRange, res_err);
        } else {
            const res = if ((round & 1) == 0)
                try cache.resolveInto(&scratch, occ_buf[0..len], true)
            else
                try cache.resolveInto(&scratch, occ_buf[0..len], false);
            for (res.bindings) |b| if (!b.hit) if (b.slot) |sl| cache.markReady(sl);
        }
        for (scratch.last[0..E]) |v| try t.expectEqual(std.math.maxInt(usize), v);
        for (scratch.counts[0..E]) |c| try t.expectEqual(@as(u32, 0), c);
        scratch.end();
    }
}

test "GroupCache resolvePrefetchPinned never evicts pinned experts even when oldest LRU" {
    const t = std.testing;
    var cache = try GroupCache.init(t.allocator, 2, 6);
    defer cache.deinit();

    // Populate slots with experts 1 (older) and 2 (newer).
    var r0 = try cache.resolve(t.allocator, &.{ 1, 2 });
    defer r0.deinit(t.allocator);
    for (r0.bindings) |b| if (!b.hit) cache.markReady(b.slot.?);

    // Pin expert 1 (the oldest LRU slot!) while prefetching expert 3 -> MUST evict 2, NEVER 1.
    var r1 = try cache.resolvePrefetchPinned(t.allocator, &.{3}, &.{1});
    defer r1.deinit(t.allocator);
    try t.expectEqual(@as(usize, 0), r1.declined);
    try t.expect(r1.bindings[0].slot != null);
    cache.markReady(r1.bindings[0].slot.?);
    try t.expect(cache.expert_to_slot[1] >= 0);
    try t.expect(cache.expert_to_slot[3] >= 0);
    try t.expectEqual(@as(i32, -1), cache.expert_to_slot[2]);

    // When ALL slots are pinned (1 and 3), prefetching expert 4 MUST decline cleanly without evicting 1 or 3.
    var r2 = try cache.resolvePrefetchPinned(t.allocator, &.{4}, &.{ 1, 3 });
    defer r2.deinit(t.allocator);
    try t.expectEqual(@as(usize, 1), r2.declined);
    try t.expectEqual(@as(?u16, null), r2.bindings[0].slot);
    try t.expect(cache.expert_to_slot[1] >= 0);
    try t.expect(cache.expert_to_slot[3] >= 0);
}

// Proof anchor: `proof/expert-stream/ExpertRingSlabs.lean` (`prefetch_can_replace`, `pin_excluded`, `prefetch_excludes_unready`).
test "GroupCache back-to-back unpinned prefetch protects freshly prefetched entries while older victims exist" {
    const t = std.testing;
    var cache = try GroupCache.init(t.allocator, 3, 8);
    defer cache.deinit();

    // Seed 3 warm demand residents: 0 (oldest), 1 (middle), 2 (newest).
    var r0 = try cache.resolve(t.allocator, &.{ 0, 1, 2 });
    defer r0.deinit(t.allocator);
    for (r0.bindings) |b| cache.markReady(b.slot.?);

    // Back-to-back unpinned prefetch job 1 admits 3 (evicts oldest demand 0) at LRU tail age 1.
    var pf1 = try cache.resolvePrefetch(t.allocator, &.{3});
    defer pf1.deinit(t.allocator);
    try t.expectEqual(@as(usize, 0), pf1.declined);
    const s3 = pf1.bindings[0].slot.?;
    try t.expectEqual(@as(u64, 1), cache.ages[s3]);
    cache.markReady(s3);
    try t.expectEqual(@as(i32, -1), cache.expert_to_slot[0]);

    // Unpinned prefetch job 2 arrives before 3 is consumed: MUST evict older demand 1, NOT freshly prefetched 3.
    var pf2 = try cache.resolvePrefetch(t.allocator, &.{4});
    defer pf2.deinit(t.allocator);
    try t.expectEqual(@as(usize, 0), pf2.declined);
    const s4 = pf2.bindings[0].slot.?;
    cache.markReady(s4);
    try t.expect(cache.expert_to_slot[3] >= 0);
    try t.expect(cache.expert_to_slot[4] >= 0);
    try t.expectEqual(@as(i32, -1), cache.expert_to_slot[1]);

    // Prefetch job 3 evicts last demand resident 2, keeping both 3 and 4 resident.
    var pf3 = try cache.resolvePrefetch(t.allocator, &.{5});
    defer pf3.deinit(t.allocator);
    cache.markReady(pf3.bindings[0].slot.?);
    try t.expect(cache.expert_to_slot[3] >= 0);
    try t.expect(cache.expert_to_slot[4] >= 0);
    try t.expect(cache.expert_to_slot[5] >= 0);

    // Prefetch job 4 when all slots hold unconsumed prefetches falls back FIFO to oldest prefetch (3).
    var pf4 = try cache.resolvePrefetch(t.allocator, &.{6});
    defer pf4.deinit(t.allocator);
    cache.markReady(pf4.bindings[0].slot.?);
    try t.expectEqual(@as(i32, -1), cache.expert_to_slot[3]);
    try t.expect(cache.expert_to_slot[4] >= 0);
    try t.expect(cache.expert_to_slot[5] >= 0);
    try t.expect(cache.expert_to_slot[6] >= 0);

    // CacheUndo.touched on a demand hit on prefetched expert 4 restores its unconsumed-prefetch protection on rollback.
    var aged: std.ArrayList(AgedSlot) = .empty;
    defer aged.deinit(t.allocator);
    var undo = try CacheUndo.begin(t.allocator, &aged, &cache, &.{4});
    defer undo.deinit(t.allocator);
    cache.touchHit(@intCast(cache.expert_to_slot[4]));
    try t.expect(!cache.isUnconsumedPrefetch(@intCast(cache.expert_to_slot[4])));
    undo.restore(aged.items, &cache);
    try t.expect(cache.isUnconsumedPrefetch(@intCast(cache.expert_to_slot[4])));
}

test "SLRU: defaultProtectedCap, promotion, demotion to probationary MRU, eviction/reset/invalidateUnready invariants" {
    const t = std.testing;

    // Capacity policy checks: <4 and full-residency degrade cleanly to 0; >=4 keeps at least 1 probationary slot.
    try t.expectEqual(@as(u16, 0), defaultProtectedCap(.lru, 32, 128));
    try t.expectEqual(@as(u16, 0), defaultProtectedCap(.slru, 1, 8));
    try t.expectEqual(@as(u16, 0), defaultProtectedCap(.slru, 3, 8));
    try t.expectEqual(@as(u16, 3), defaultProtectedCap(.slru, 4, 8));
    try t.expectEqual(@as(u16, 12), defaultProtectedCap(.slru, 16, 64));
    try t.expectEqual(@as(u16, 24), defaultProtectedCap(.slru, 32, 128));
    try t.expectEqual(@as(u16, 0), defaultProtectedCap(.slru, 16, 16));

    // cap=4, E=16 -> protected_cap=3, prob=1.
    var cache = try GroupCache.init(t.allocator, 4, 16);
    defer cache.deinit();
    try t.expectEqual(EvictionPolicy.slru, cache.policy);
    try t.expectEqual(@as(u16, 3), cache.protected_cap);

    // First admission enters probationary (segment 0); unready touchHit MUST NOT promote.
    var r0 = try cache.resolve(t.allocator, &.{ 0, 1, 2, 3 });
    defer r0.deinit(t.allocator);
    cache.touchHit(@intCast(cache.expert_to_slot[0]));
    try t.expectEqual(@as(u8, 0), cache.segments[@intCast(cache.expert_to_slot[0])]);
    try t.expectEqual(@as(u16, 0), cache.protected_count);
    markResolvedReady(&cache, &r0);
    try assertSlruInvariants(&cache);

    // Second demand hit promotes 0, 1, 2 into protected (filling protected_cap = 3).
    var r1 = try cache.resolve(t.allocator, &.{ 0, 1, 2 });
    defer r1.deinit(t.allocator);
    try t.expectEqual(@as(u16, 3), cache.protected_count);
    for ([_]u16{ 0, 1, 2 }) |e| try t.expectEqual(@as(u8, 1), cache.segments[@intCast(cache.expert_to_slot[e])]);
    try t.expectEqual(@as(u8, 0), cache.segments[@intCast(cache.expert_to_slot[3])]);

    // Promoting 3 demotes oldest protected (0) back to probationary MRU (age > 3's promoted age).
    const slot0 = cache.expert_to_slot[0];
    const age0_before = cache.ages[@intCast(slot0)];
    var r2 = try cache.resolve(t.allocator, &.{3});
    defer r2.deinit(t.allocator);
    try t.expectEqual(@as(u16, 3), cache.protected_count);
    try t.expectEqual(@as(u8, 1), cache.segments[@intCast(cache.expert_to_slot[3])]);
    try t.expectEqual(@as(u8, 0), cache.segments[@intCast(slot0)]);
    try t.expect(cache.ages[@intCast(slot0)] > age0_before);
    try t.expect(cache.ages[@intCast(slot0)] > cache.ages[@intCast(cache.expert_to_slot[3])]);

    // Demand miss 4 evicts demoted probationary 0, keeping protected 1, 2, 3 intact.
    var r3 = try cache.resolve(t.allocator, &.{4});
    defer r3.deinit(t.allocator);
    markResolvedReady(&cache, &r3);
    try t.expectEqual(@as(i32, -1), cache.expert_to_slot[0]);
    try t.expectEqual(@as(u8, 0), cache.segments[@intCast(cache.expert_to_slot[4])]);
    for ([_]u16{ 1, 2, 3 }) |e| try t.expectEqual(@as(u8, 1), cache.segments[@intCast(cache.expert_to_slot[e])]);
    try assertSlruInvariants(&cache);

    // Explicit evict on a protected slot decrements protected_count cleanly.
    cache.evict(@intCast(cache.expert_to_slot[1]));
    try t.expectEqual(@as(u16, 2), cache.protected_count);
    try assertSlruInvariants(&cache);

    // invalidateUnready drops only unready slots and leaves protected_count intact.
    cache.ready[@intCast(cache.expert_to_slot[4])] = false;
    cache.invalidateUnready();
    try t.expectEqual(@as(i32, -1), cache.expert_to_slot[4]);
    try t.expectEqual(@as(u16, 2), cache.protected_count);
    try assertSlruInvariants(&cache);

    // reset zeroes segments and protected_count.
    cache.reset();
    try t.expectEqual(@as(u16, 0), cache.protected_count);
    for (cache.segments) |seg| try t.expectEqual(@as(u8, 0), seg);

    // Full-capacity cache never sets protected_cap.
    var full = try GroupCache.init(t.allocator, 6, 6);
    defer full.deinit();
    try t.expectEqual(@as(u16, 0), full.protected_cap);
    var rf = try full.resolve(t.allocator, &.{ 0, 1, 2, 3, 4, 5 });
    defer rf.deinit(t.allocator);
    markResolvedReady(&full, &rf);
    var rf2 = try full.resolve(t.allocator, &.{ 0, 1, 2, 3 });
    defer rf2.deinit(t.allocator);
    try t.expectEqual(@as(u16, 0), full.protected_count);
}

test "SLRU: scan-resistance retains hot decode set across repeated one-off prefill scans that flush pure LRU" {
    const t = std.testing;
    const cap: u16 = 16;
    const E: u16 = 256;

    const runScenario = struct {
        fn run(allocator: std.mem.Allocator, policy: EvictionPolicy) !struct { hits: usize, prot: u16 } {
            var cache = try GroupCache.initWithPolicy(allocator, cap, E, policy);
            defer cache.deinit();
            var scratch: RouteScratch = .{};
            defer scratch.deinit(allocator);

            // Fill cache with 16 experts and hit 0..11 a second time (promoting them to protected in SLRU).
            var warm: [16]u16 = undefined;
            for (&warm, 0..) |*e, i| e.* = @intCast(i);
            try scratch.begin(allocator, warm.len, E);
            const rw = try cache.resolveInto(&scratch, &warm, false);
            for (rw.bindings) |b| if (!b.hit) cache.markReady(b.slot.?);
            scratch.end();

            try scratch.begin(allocator, 12, E);
            const rp = try cache.resolveInto(&scratch, warm[0..12], false);
            for (rp.bindings) |b| if (!b.hit) cache.markReady(b.slot.?);
            scratch.end();

            // One-off prefill scan: 64 cold experts arriving 4 unique experts per chunk, each duplicated 3x
            // within the chunk (intra-chunk dedup must NOT promote one-off experts into protected).
            var next_cold: u16 = 16;
            for (0..16) |_| {
                var chunk: [12]u16 = undefined;
                for (0..4) |k| {
                    const id = next_cold + @as(u16, @intCast(k));
                    chunk[k * 3 + 0] = id;
                    chunk[k * 3 + 1] = id;
                    chunk[k * 3 + 2] = id;
                }
                next_cold += 4;
                try scratch.begin(allocator, chunk.len, E);
                const rc = try cache.resolveInto(&scratch, &chunk, false);
                for (rc.bindings) |b| if (!b.hit) cache.markReady(b.slot.?);
                scratch.end();
                try assertSlruInvariants(&cache);
            }

            // Probe the 12 hot decode experts after the scan.
            try scratch.begin(allocator, 12, E);
            const check = try cache.resolveInto(&scratch, warm[0..12], false);
            const hits = check.hits;
            scratch.end();
            return .{ .hits = hits, .prot = cache.protected_count };
        }
    }.run;

    const lru_res = try runScenario(t.allocator, .lru);
    const slru_res = try runScenario(t.allocator, .slru);
    try t.expectEqual(@as(usize, 0), lru_res.hits);
    try t.expectEqual(@as(usize, 12), slru_res.hits);
    try t.expectEqual(@as(u16, 12), slru_res.prot);
}

test "SLRU: lru_tail speculative prefetch misprediction evicts before warm probationary and protected slots" {
    const t = std.testing;
    var cache = try GroupCache.initWithPolicy(t.allocator, 8, 32, .slru);
    defer cache.deinit();
    try t.expectEqual(@as(u16, 6), cache.protected_cap);

    // Seed 8 experts, promote 0..5 to protected, leave 6..7 warm in probationary.
    var r0 = try cache.resolve(t.allocator, &.{ 0, 1, 2, 3, 4, 5, 6, 7 });
    defer r0.deinit(t.allocator);
    markResolvedReady(&cache, &r0);
    var r1 = try cache.resolve(t.allocator, &.{ 0, 1, 2, 3, 4, 5 });
    defer r1.deinit(t.allocator);
    try t.expectEqual(@as(u16, 6), cache.protected_count);

    // Prefetch 8 evicts oldest probationary (6), keeping all 6 protected experts intact, at segment 0 / age 1.
    var pf = try cache.resolvePrefetch(t.allocator, &.{8});
    defer pf.deinit(t.allocator);
    const pf_slot = pf.bindings[0].slot.?;
    try t.expectEqual(@as(u8, 0), cache.segments[pf_slot]);
    try t.expectEqual(@as(u64, 1), cache.ages[pf_slot]);
    try t.expectEqual(@as(i32, -1), cache.expert_to_slot[6]);
    for (0..6) |e| try t.expectEqual(@as(u8, 1), cache.segments[@intCast(cache.expert_to_slot[e])]);
    cache.markReady(pf_slot);

    // Demand miss 9 evicts unconsumed prefetch 8 (age 1) before warm probationary 7 or protected 0..5.
    var dm = try cache.resolve(t.allocator, &.{9});
    defer dm.deinit(t.allocator);
    try t.expectEqual(pf_slot, dm.bindings[0].slot.?);
    try t.expectEqual(@as(i32, -1), cache.expert_to_slot[8]);
    try t.expect(cache.expert_to_slot[7] >= 0);
    for (0..6) |e| try t.expect(cache.expert_to_slot[e] >= 0);
    try assertSlruInvariants(&cache);
}

test "SLRU: Zipfian decode + periodic prefill-scan replay outperforms pure LRU" {
    const t = std.testing;
    const E: u16 = 128;
    const cap: u16 = 32; // protected_cap = 24, prob = 8

    // Precompute deterministic Zipf(s=1.2) CDF over 0..E-1.
    var cdf: [E]f64 = undefined;
    var sum: f64 = 0;
    for (0..E) |i| {
        sum += 1.0 / std.math.pow(f64, @as(f64, @floatFromInt(i + 1)), 1.2);
        cdf[i] = sum;
    }
    for (&cdf) |*c| c.* /= sum;

    const ReplayStats = struct { hits: usize, misses: usize, evictions: usize };
    const replay = struct {
        fn run(allocator: std.mem.Allocator, policy: EvictionPolicy, dist: *const [E]f64) !ReplayStats {
            var cache = try GroupCache.initWithPolicy(allocator, cap, E, policy);
            defer cache.deinit();
            var scratch: RouteScratch = .{};
            defer scratch.deinit(allocator);
            var prng = std.Random.DefaultPrng.init(0x51A0_2EED);
            const rng = prng.random();

            var hits: usize = 0;
            var misses: usize = 0;
            var evictions: usize = 0;
            var scan_cursor: u16 = 48;

            for (0..400) |step| {
                // Zipfian decode step (6 picks).
                var picks: [6]u16 = undefined;
                for (&picks) |*p| {
                    const u = rng.float(f64);
                    var lo: usize = 0;
                    var hi: usize = E - 1;
                    while (lo < hi) {
                        const mid = (lo + hi) / 2;
                        if (dist[mid] < u) lo = mid + 1 else hi = mid;
                    }
                    p.* = @intCast(lo);
                }
                try scratch.begin(allocator, picks.len, E);
                const r = try cache.resolveInto(&scratch, &picks, false);
                hits += r.hits;
                misses += r.misses;
                evictions += r.evictions;
                for (r.bindings) |b| if (!b.hit) if (b.slot) |sl| cache.markReady(sl);
                scratch.end();

                // Every 25 decode steps, run a 16-expert one-off scan in two 8-expert chunks (2x intra-chunk dup).
                if ((step + 1) % 25 == 0) {
                    for (0..2) |_| {
                        var chunk: [16]u16 = undefined;
                        for (0..8) |k| {
                            const id: u16 = 48 + ((scan_cursor - 48 + @as(u16, @intCast(k))) % (E - 48));
                            chunk[k * 2] = id;
                            chunk[k * 2 + 1] = id;
                        }
                        scan_cursor = 48 + ((scan_cursor - 48 + 8) % (E - 48));
                        try scratch.begin(allocator, chunk.len, E);
                        const rc = try cache.resolveInto(&scratch, &chunk, false);
                        for (rc.bindings) |b| if (!b.hit) if (b.slot) |sl| cache.markReady(sl);
                        scratch.end();
                    }
                }
                try assertSlruInvariants(&cache);
            }
            return .{ .hits = hits, .misses = misses, .evictions = evictions };
        }
    }.run;

    const lru_s = try replay(t.allocator, .lru, &cdf);
    const slru_s = try replay(t.allocator, .slru, &cdf);
    try t.expect(slru_s.hits > lru_s.hits);
    try t.expect(slru_s.evictions < lru_s.evictions);
}

test "SLRU: CacheUndo.touched restores exact promotion+demotion state with zero heap allocs including {oldest_protected, prob}" {
    const t = std.testing;
    var cache = try GroupCache.initWithPolicy(t.allocator, 4, 8, .slru);
    defer cache.deinit();
    var warm = try cache.resolve(t.allocator, &.{ 0, 1, 2, 3 });
    defer warm.deinit(t.allocator);
    markResolvedReady(&cache, &warm);
    var promote = try cache.resolve(t.allocator, &.{ 0, 1, 2 });
    defer promote.deinit(t.allocator);
    var before = try CacheSnapshot.take(t.allocator, &cache);
    defer before.deinit(t.allocator);

    var aged: std.ArrayList(AgedSlot) = .empty;
    defer aged.deinit(t.allocator);
    try aged.ensureTotalCapacity(t.allocator, 16);
    var failing = std.testing.FailingAllocator.init(t.allocator, .{ .fail_index = 0 });

    const undo = try CacheUndo.begin(failing.allocator(), &aged, &cache, &.{ 0, 3 });
    try t.expect(undo == .touched);
    var r = try cache.resolve(t.allocator, &.{ 0, 3 });
    r.deinit(t.allocator);
    try t.expectEqual(@as(u8, 0), cache.segments[@intCast(cache.expert_to_slot[1])]);
    undo.restore(aged.items, &cache);
    try expectCacheIs(&before, &cache);
    // Restoring twice is strictly idempotent.
    undo.restore(aged.items, &cache);
    try expectCacheIs(&before, &cache);
}

test "SLRU: speculative prefetch mispredictions recycle probationary FIFO without flushing protected, and fall back to protected when probationary is pinned" {
    const t = std.testing;
    // cap=8, E=32 -> protected_cap=6, probationary=2.
    var cache = try GroupCache.initWithPolicy(t.allocator, 8, 32, .slru);
    defer cache.deinit();
    try t.expectEqual(@as(u16, 6), cache.protected_cap);

    var r0 = try cache.resolve(t.allocator, &.{ 0, 1, 2, 3, 4, 5, 6, 7 });
    defer r0.deinit(t.allocator);
    markResolvedReady(&cache, &r0);
    var r1 = try cache.resolve(t.allocator, &.{ 0, 1, 2, 3, 4, 5 });
    defer r1.deinit(t.allocator);
    try t.expectEqual(@as(u16, 6), cache.protected_count);

    // 1. Two unconsumed prefetches fill the 2 probationary slots (evicting warm probationary 6 and 7).
    for ([_]u16{ 10, 11 }) |e| {
        var pf = try cache.resolvePrefetch(t.allocator, &.{e});
        defer pf.deinit(t.allocator);
        try t.expectEqual(@as(usize, 0), pf.declined);
        cache.markReady(pf.bindings[0].slot.?);
    }
    try t.expectEqual(@as(i32, -1), cache.expert_to_slot[6]);
    try t.expectEqual(@as(i32, -1), cache.expert_to_slot[7]);
    for (0..6) |e| try t.expectEqual(@as(u8, 1), cache.segments[@intCast(cache.expert_to_slot[e])]);

    // 2. Repeated unconsumed prefetches MUST recycle oldest unconsumed prefetch FIFO (10, then 11, then 12...)
    //    and NEVER evict any of the 6 hot protected experts (0..5)!
    for ([_]struct { add: u16, evicted: u16 }{
        .{ .add = 12, .evicted = 10 },
        .{ .add = 13, .evicted = 11 },
        .{ .add = 14, .evicted = 12 },
        .{ .add = 15, .evicted = 13 },
    }) |step| {
        var pf = try cache.resolvePrefetch(t.allocator, &.{step.add});
        defer pf.deinit(t.allocator);
        try t.expectEqual(@as(usize, 0), pf.declined);
        cache.markReady(pf.bindings[0].slot.?);
        try t.expectEqual(@as(i32, -1), cache.expert_to_slot[step.evicted]);
        try t.expect(cache.expert_to_slot[step.add] >= 0);
        try t.expectEqual(@as(u16, 6), cache.protected_count);
        for (0..6) |e| try t.expectEqual(@as(u8, 1), cache.segments[@intCast(cache.expert_to_slot[e])]);
        try assertSlruInvariants(&cache);
    }

    // 3. When BOTH probationary slots (14, 15) are pinned, prefetch falls back cleanly to oldest unpinned protected (0).
    var pf_fallback = try cache.resolvePrefetchPinned(t.allocator, &.{16}, &.{ 14, 15 });
    defer pf_fallback.deinit(t.allocator);
    try t.expectEqual(@as(usize, 0), pf_fallback.declined);
    cache.markReady(pf_fallback.bindings[0].slot.?);
    try t.expectEqual(@as(i32, -1), cache.expert_to_slot[0]);
    try t.expect(cache.expert_to_slot[14] >= 0 and cache.expert_to_slot[15] >= 0);
    try t.expect(cache.expert_to_slot[16] >= 0);
    try t.expectEqual(@as(u16, 5), cache.protected_count);
    try assertSlruInvariants(&cache);

    // 4. Demand miss when all probationary slots (14, 15, 16) are pinned evicts oldest unpinned protected (1) cleanly.
    var dm_fallback = try cache.resolve(t.allocator, &.{ 14, 15, 16, 17 });
    defer dm_fallback.deinit(t.allocator);
    markResolvedReady(&cache, &dm_fallback);
    try t.expectEqual(@as(i32, -1), cache.expert_to_slot[1]);
    try t.expect(cache.expert_to_slot[17] >= 0);
    try assertSlruInvariants(&cache);
}

test "SLRU: CacheUndo.touched multi-demotion with duplicates, shifted protected touches, and demote_cap > 16 fallback" {
    const t = std.testing;
    // cap=8, E=16 -> protected_cap=6, prob=2.
    var cache = try GroupCache.initWithPolicy(t.allocator, 8, 16, .slru);
    defer cache.deinit();
    var r0 = try cache.resolve(t.allocator, &.{ 0, 1, 2, 3, 4, 5, 6, 7 });
    defer r0.deinit(t.allocator);
    markResolvedReady(&cache, &r0);
    var r1 = try cache.resolve(t.allocator, &.{ 0, 1, 2, 3, 4, 5 });
    defer r1.deinit(t.allocator);
    try t.expectEqual(@as(u16, 6), cache.protected_count);

    var before = try CacheSnapshot.take(t.allocator, &cache);
    defer before.deinit(t.allocator);
    var aged: std.ArrayList(AgedSlot) = .empty;
    defer aged.deinit(t.allocator);
    try aged.ensureTotalCapacity(t.allocator, 32);
    var failing = std.testing.FailingAllocator.init(t.allocator, .{ .fail_index = 0 });

    // Duplicates + oldest protected {0, 1} touched alongside BOTH probationary {6, 7}:
    // 0 & 1 bump ages first, so 2 & 3 demote instead; zero heap allocs via `.touched` restores bit-for-bit.
    const batch = [_]u16{ 0, 6, 1, 7, 0, 6 };
    const undo = try CacheUndo.begin(failing.allocator(), &aged, &cache, &batch);
    try t.expect(undo == .touched);
    var res = try cache.resolve(t.allocator, &batch);
    res.deinit(t.allocator);
    try t.expectEqual(@as(u8, 0), cache.segments[@intCast(cache.expert_to_slot[2])]);
    try t.expectEqual(@as(u8, 0), cache.segments[@intCast(cache.expert_to_slot[3])]);
    try t.expectEqual(@as(u8, 1), cache.segments[@intCast(cache.expert_to_slot[6])]);
    try t.expectEqual(@as(u8, 1), cache.segments[@intCast(cache.expert_to_slot[7])]);
    try assertSlruInvariants(&cache);
    undo.restore(aged.items, &cache);
    try expectCacheIs(&before, &cache);

    // demote_cap > 16 falls back cleanly to `.full` snapshot and restores exact state.
    var big = try GroupCache.initWithPolicy(t.allocator, 80, 128, .slru);
    defer big.deinit();
    try t.expectEqual(@as(u16, 60), big.protected_cap);
    var all80: [80]u16 = undefined;
    for (&all80, 0..) |*e, i| e.* = @intCast(i);
    var b0 = try big.resolve(t.allocator, &all80);
    defer b0.deinit(t.allocator);
    markResolvedReady(&big, &b0);
    var b1 = try big.resolve(t.allocator, all80[0..60]);
    defer b1.deinit(t.allocator);
    var big_before = try CacheSnapshot.take(t.allocator, &big);
    defer big_before.deinit(t.allocator);

    var big_undo = try CacheUndo.begin(t.allocator, &aged, &big, all80[60..80]); // 20 prob hits -> demote_cap = 20 > 16
    defer big_undo.deinit(t.allocator);
    try t.expect(big_undo == .full);
    var b2 = try big.resolve(t.allocator, all80[60..80]);
    b2.deinit(t.allocator);
    try assertSlruInvariants(&big);
    big_undo.restore(aged.items, &big);
    try expectCacheIs(&big_before, &big);
}

test "SLRU: parseEvictionPolicy handles empty, case-insensitive lru/slru, whitespace, and unknown values" {
    const t = std.testing;
    try t.expectEqual(@as(?EvictionPolicy, .slru), parseEvictionPolicy(""));
    try t.expectEqual(@as(?EvictionPolicy, .slru), parseEvictionPolicy("  "));
    try t.expectEqual(@as(?EvictionPolicy, .slru), parseEvictionPolicy("slru"));
    try t.expectEqual(@as(?EvictionPolicy, .slru), parseEvictionPolicy(" SLRU\n"));
    try t.expectEqual(@as(?EvictionPolicy, .lru), parseEvictionPolicy("lru"));
    try t.expectEqual(@as(?EvictionPolicy, .lru), parseEvictionPolicy("\tLRU "));
    try t.expectEqual(@as(?EvictionPolicy, null), parseEvictionPolicy("fifo"));
}

test "SLRU: cold-start demand miss evicts unused prefetch before first demand resident" {
    const t = std.testing;
    for ([_]EvictionPolicy{ .slru, .lru }) |policy| {
        var cache = try GroupCache.initWithPolicy(t.allocator, 4, 16, policy);
        defer cache.deinit();

        // Run both on fresh init and after reset() to verify both paths preserve tick >= 1 baseline.
        for (0..2) |_| {
            // First demand resident takes slot 0 with age >= 2 (strictly newer than lru_tail prefetch age 1).
            var d0 = try cache.resolve(t.allocator, &.{0});
            defer d0.deinit(t.allocator);
            markResolvedReady(&cache, &d0);
            try t.expectEqual(@as(i32, 0), cache.expert_to_slot[0]);
            try t.expect(cache.ages[0] >= 2);

            // Fill remaining 3 empty slots with speculative prefetches at lru_tail (age 1).
            var pf = try cache.resolvePrefetch(t.allocator, &.{ 1, 2, 3 });
            defer pf.deinit(t.allocator);
            try t.expectEqual(@as(usize, 0), pf.declined);
            markResolvedReady(&cache, &pf);
            for ([_]u16{ 1, 2, 3 }) |e| try t.expectEqual(@as(u64, 1), cache.ages[@intCast(cache.expert_to_slot[e])]);

            // Demand miss on expert 4 MUST evict an unused prefetch (slot 1 / expert 1), NOT first demand resident 0!
            var d1 = try cache.resolve(t.allocator, &.{4});
            defer d1.deinit(t.allocator);
            markResolvedReady(&cache, &d1);
            try t.expectEqual(@as(i32, 0), cache.expert_to_slot[0]);
            try t.expectEqual(@as(i32, -1), cache.expert_to_slot[1]);
            try t.expect(cache.expert_to_slot[4] >= 0);

            cache.reset();
        }

        // Equal-age tiebreaker: even if a non-prefetch slot shares age 1, pickLruVictim prefers unconsumed prefetch.
        var d0 = try cache.resolve(t.allocator, &.{0});
        defer d0.deinit(t.allocator);
        markResolvedReady(&cache, &d0);
        var pf = try cache.resolvePrefetch(t.allocator, &.{ 1, 2, 3 });
        defer pf.deinit(t.allocator);
        markResolvedReady(&cache, &pf);
        cache.ages[0] = 1; // synthetic tie on lower-index non-prefetch slot 0
        var d2 = try cache.resolve(t.allocator, &.{5});
        defer d2.deinit(t.allocator);
        try t.expectEqual(@as(i32, 0), cache.expert_to_slot[0]);
        try t.expectEqual(@as(i32, -1), cache.expert_to_slot[1]);
    }
}

test "GroupCache.resolveIntoPinned protects pinned experts from eviction" {
    const t = std.testing;
    for ([_]EvictionPolicy{ .lru, .slru }) |policy| {
        var cache = try GroupCache.initWithPolicy(t.allocator, 4, 16, policy);
        defer cache.deinit();
        var first = try cache.resolve(t.allocator, &.{ 0, 1, 2, 3 });
        defer first.deinit(t.allocator);
        markResolvedReady(&cache, &first);
        var scratch: RouteScratch = .{};
        defer scratch.deinit(t.allocator);
        try scratch.begin(t.allocator, 4, 16);
        defer scratch.end();
        const res = try cache.resolveIntoPinned(&scratch, &.{ 4, 5 }, &.{0}, false);
        try t.expect(!res.workspace);
        try t.expectEqual(@as(usize, 0), res.declined);
        markResolvedReady(&cache, &res);
        try t.expect(cache.expert_to_slot[0] >= 0);
        try t.expect(cache.expert_to_slot[4] >= 0);
        try t.expect(cache.expert_to_slot[5] >= 0);
        try t.expectEqual(@as(i32, -1), cache.expert_to_slot[1]);
        try t.expectEqual(@as(i32, -1), cache.expert_to_slot[2]);
        try t.expect(cache.expert_to_slot[3] >= 0);
    }
}

test "GroupCache.resolveIntoPinned caps admission and enters workspace when hits + pinned + misses exceed slots" {
    const t = std.testing;
    for ([_]EvictionPolicy{ .lru, .slru }) |policy| {
        var cache = try GroupCache.initWithPolicy(t.allocator, 4, 16, policy);
        defer cache.deinit();
        var first = try cache.resolve(t.allocator, &.{ 0, 1, 2, 3 });
        defer first.deinit(t.allocator);
        markResolvedReady(&cache, &first);
        const slot0 = cache.expert_to_slot[0];
        const slot1 = cache.expert_to_slot[1];
        const slot2 = cache.expert_to_slot[2];
        var scratch: RouteScratch = .{};
        defer scratch.deinit(t.allocator);
        try scratch.begin(t.allocator, 3, 16);
        defer scratch.end();
        // 1 hit (2) + 2 distinct pinned residents (0, 1; with dup 0 and overlap 2) + 2 misses (4, 5) = 5 > 4 slots.
        const res = try cache.resolveIntoPinned(&scratch, &.{ 2, 4, 5 }, &.{ 0, 1, 0, 2 }, true);
        try t.expect(res.workspace);
        try t.expectEqual(@as(usize, 1), res.hits);
        try t.expectEqual(@as(usize, 2), res.misses);
        try t.expectEqual(@as(usize, 1), res.declined);
        try t.expectEqual(slot0, cache.expert_to_slot[0]);
        try t.expectEqual(slot1, cache.expert_to_slot[1]);
        try t.expectEqual(slot2, cache.expert_to_slot[2]);
        try t.expectEqual(@as(i32, -1), cache.expert_to_slot[3]);
        var admitted: usize = 0;
        if (cache.expert_to_slot[4] >= 0) admitted += 1;
        if (cache.expert_to_slot[5] >= 0) admitted += 1;
        try t.expectEqual(@as(usize, 1), admitted);
        // Verify scratch.last was cleanly restored for pinned entries.
        try t.expectEqual(std.math.maxInt(usize), scratch.last[0]);
        try t.expectEqual(std.math.maxInt(usize), scratch.last[1]);
        try t.expectEqual(std.math.maxInt(usize), scratch.last[2]);
    }
}
