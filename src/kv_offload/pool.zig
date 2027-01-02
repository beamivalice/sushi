//! The KV slab pool: one flat page-aligned buffer cut into `page_bytes` slabs, a global scan/loop-resistant
//! SLRU (`probation` + `protected` with frequency-gated promotion and adaptive MRU eviction under cyclic scans)
//! over every offloaded layer and request, and the pins that keep a slab off the evictor.
//!
//! * One backing slice (`[]align(4096) u8`): host-allocated, or an external `MTLStorageModeShared` buffer's
//!   memory, so a Metal kernel indexes `pool + slab_id * page_bytes` with no argument-buffer indirection.
//! * Lookup is a power-of-2 open-addressed table (`>= 2 x n_slabs`, linear probe, backward-shift delete) and
//!   recency is two intrusive doubly-linked lists (`probation` + `protected`, using `prev`/`next` slab indices).
//!   Nothing allocates after `init`.
//! * `pin_count` is atomic and `unpinSlab` is a lone atomic decrement: the GPU-completion observer never waits
//!   on the pool mutex, so it cannot deadlock against an allocation that is waiting for a free slab. Pins are only
//!   *taken* under the mutex, so the evictor's `pin_count == 0` check cannot race a new pin.
//! * A slab is `free`, a `pinned_tail` frame (the per-`(req_slot, layer)` sink/active/verify page, never evicted
//!   and not in either tier), `filling` (a read is landing in it), `resident`, or `soft_pinned` (resident but off
//!   the evictor, e.g. a pinned sink page). A dirty page (sealed, not yet on SSD) is never evicted: the flush path
//!   writes it first, so eviction itself never writes.
//! * Invalidation (`invalidateFromPage`, `invalidateRequest`) unhashes the slab at once; a still-pinned one is
//!   marked `stale` and goes to `prob_tail`, where the evictor takes it the moment its pins drain.
//! Admission (`minRequiredSlabs`) guarantees the evictor always finds an unpinned victim.
//! MLX-free and arch-free.

const std = @import("std");
const builtin = @import("builtin");
const build_options = @import("build_options");
const types = @import("types.zig");
const timeline = @import("../timeline_trace.zig");
const expectError = @import("../test_expect.zig").expectError;

pub const ReqSlot = types.ReqSlot;
pub const LayerOrd = types.LayerOrd;
pub const PageId = types.PageId;
pub const PageKey = types.PageKey;
pub const SlabId = types.SlabId;
pub const invalid_slab = types.invalid_slab;

pub const State = types.PoolState;
pub const Tier = enum(u8) { none, spec_quarantine, probation, protected };

const nil: u32 = SlabId.invalid.raw();
const max_hit_count: u8 = 4;
const scan_trigger: u32 = 8;
const age_stride: u32 = 2;
pub const max_layers: usize = 256;
const fairness_walk_cap: u32 = 512;

pub const Slab = struct {
    key: PageKey = .fromRaw(0, 0, 0, 0),
    /// Tier list links (`probation` or `protected`; free list uses `next` only).
    prev: u32 = nil,
    next: u32 = nil,
    /// Dirty-queue links.
    dprev: u32 = nil,
    dnext: u32 = nil,
    pin_count: std.atomic.Value(u16) = .init(0),
    state: State = .free,
    tier: Tier = .none,
    /// Saturating reuse frequency (`0..max_hit_count`), gently decayed by the O(1) clock hand.
    hit_count: u8 = 0,
    /// Sealed page whose bytes are not yet on SSD: never evicted.
    dirty: bool = false,
    /// Unhashed by an invalidation while still pinned: evictable the moment pins drain, never found by `lookupPin`.
    stale: bool = false,
    /// Loaded speculatively by P1 prefetch and not yet consumed by a P0 demand access.
    prefetched: bool = false,
    /// Sealed from a tail frame (e.g. prefill write) and not yet read by a demand access.
    sealed: bool = false,
    /// Loaded solely by an MTP draft token (`spec_quarantine`): evicted ahead of committed probation slabs.
    speculative: bool = false,
    in_dirty: bool = false,
    in_hash: bool = false,
    /// Per-`(req_slot, layer)` owner list links: every live (hashed or tail-frame) slab is on exactly one, so
    /// rollbacks and request teardown walk only that layer's pages instead of every slab in the pool.
    oprev: u32 = nil,
    onext: u32 = nil,
    in_owner: bool = false,
};

/// Head of one `(req_slot, layer)` owner list and an upper bound (`max page_id + 1`) of its members' page ids:
/// a truncation at or above the bound returns in O(1) without touching a single slab.
const OwnerHead = struct {
    head: u32 = nil,
    hi: u32 = 0,
};
const owner_slots: usize = 1 << 16; // u8 req_slot x u8 layer

pub const Error = types.PoolError;

pub const Acquired = struct {
    slab: SlabId,
    /// The page was already resident (or being filled): the slab is pinned for the caller, nothing to read.
    hit: bool,
    /// Another caller's read is still landing in this slab; wait for `fillDone` before the GPU reads it.
    filling: bool = false,
    /// The page that held this slab and is now gone.
    evicted: ?PageKey = null,
};

pub const Options = struct {
    n_slabs: u32,
    page_bytes: u32 = 16384,
    /// When `> 1`, caps any single layer's `protected` share at `max(1.25 * prot_cap / offloaded_layers, 64)`.
    offloaded_layers: u16 = 0,
};

pub const Counters = struct {
    hits: u64 = 0,
    misses: u64 = 0,
    evictions: u64 = 0,
    invalidated: u64 = 0,
    protected_hits: u64 = 0,
    probation_hits: u64 = 0,
    quarantine_hits: u64 = 0,
    pinned_hits: u64 = 0,
    pf_issued: u64 = 0,
    pf_hit: u64 = 0,
    pf_evicted_unused: u64 = 0,
    spec_rejected_bytes: u64 = 0,
    spec_unaccepted_write_bytes: u64 = 0,
};

pub const Census = types.PoolCensus;

pub const Pool = struct {
    gpa: std.mem.Allocator,
    backing: []align(4096) u8,
    owns_backing: bool,
    page_bytes: u32,
    n_slabs: u32,
    slabs: []Slab,
    table: []u32,
    mask: usize,
    owners: []OwnerHead,
    mu: std.Io.Mutex = .init,
    /// FIFO quarantine list for MTP speculative-draft pages (evicted from `spec_tail` ahead of committed probation).
    spec_head: u32 = nil,
    spec_tail: u32 = nil,
    spec_n: u32 = 0,
    prob_head: u32 = nil,
    prob_tail: u32 = nil,
    prob_n: u32 = 0,
    prob_cap: u32 = 0,
    /// O(1) cursor into `probation` for MRU eviction across batched pinned misses.
    prob_cursor: u32 = nil,
    prot_head: u32 = nil,
    prot_tail: u32 = nil,
    prot_n: u32 = 0,
    prot_cap: u32 = 0,
    offloaded_layers: u16 = 0,
    layer_prot_cap: u32 = std.math.maxInt(u32),
    layer_prot_n: [max_layers]u32 = @splat(0),
    free_head: u32 = nil,
    dirty_head: u32 = nil,
    dirty_tail: u32 = nil,
    /// Slabs on the free list / dirty queue / stale / unread-sealed (kept in step with the lists; `verify` checks them).
    free_n: u32 = 0,
    dirty_n: u32 = 0,
    stale_n: u32 = 0,
    sealed_n: u32 = 0,
    /// Dirty pages popped by `takeDirty*` and not yet through `finishFlush`.
    flushing_n: u32 = 0,
    /// Adaptive scan/loop-thrash detector: switches probation victim selection from LRU to MRU under cyclic overflow.
    consecutive_evicts: u32 = 0,
    consecutive_hits: u32 = 0,
    scan_mode: bool = false,
    /// O(1) incremental clock-hand aging over `0..n_slabs`.
    age_ops: u32 = 0,
    age_hand: u32 = 0,
    counters: Counters = .{},

    /// Plan §4.1 static admission bound (`PageGeometry.requiredSlabs`): pool size at which the evictor can never
    /// find every slab pinned.
    pub fn minRequiredSlabs(geom: types.PageGeometry, max_c: u32, lru_headroom_slabs: u32) u64 {
        return geom.requiredSlabs(max_c, lru_headroom_slabs);
    }

    /// A pool over host memory it allocates and owns.
    pub fn init(gpa: std.mem.Allocator, opts: Options) Error!Pool {
        if (opts.n_slabs == 0 or opts.page_bytes < 4096 or opts.page_bytes % 4096 != 0) return error.InvalidGeometry;
        const bytes = std.math.mul(usize, opts.n_slabs, opts.page_bytes) catch return error.InvalidGeometry;
        const backing = try gpa.alignedAlloc(u8, .fromByteUnits(4096), bytes);
        errdefer gpa.free(backing);
        var pool = try build(gpa, backing, true, opts.page_bytes);
        pool.setOffloadedLayers(opts.offloaded_layers);
        _ = types.slab_bytes.fetchAdd(backing.len, .monotonic);
        return pool;
    }

    /// Configures the soft per-layer `protected` fairness cap (`max(1.25 * prot_cap / offloaded_layers, 64)`
    /// when `offloaded_layers > 1`, unlimited otherwise). Call before traffic begins.
    pub fn setOffloadedLayers(self: *Pool, layers: u16) void {
        self.lock();
        defer self.unlock();
        self.offloaded_layers = layers;
        if (layers > 1) {
            const nl: u32 = layers;
            const base = self.prot_cap / nl;
            self.layer_prot_cap = @max(base + base / 4, 64);
        } else {
            self.layer_prot_cap = std.math.maxInt(u32);
        }
    }

    /// A pool over caller-owned memory (a `MTLStorageModeShared` buffer's contents). The caller keeps ownership
    /// and frees it after `deinit`.
    pub fn initExternal(gpa: std.mem.Allocator, backing: []align(4096) u8, page_bytes: u32) Error!Pool {
        if (page_bytes < 4096 or page_bytes % 4096 != 0 or backing.len / page_bytes == 0) return error.InvalidGeometry;
        if (backing.len / page_bytes >= nil) return error.InvalidGeometry;
        return build(gpa, backing, false, page_bytes);
    }

    fn build(gpa: std.mem.Allocator, backing: []align(4096) u8, owns: bool, page_bytes: u32) Error!Pool {
        const n: u32 = @intCast(backing.len / page_bytes);
        const slabs = try gpa.alloc(Slab, n);
        errdefer gpa.free(slabs);
        const table_len = std.math.ceilPowerOfTwo(usize, @as(usize, n) * 2) catch return error.InvalidGeometry;
        const table = try gpa.alloc(u32, table_len);
        errdefer gpa.free(table);
        @memset(table, nil);
        const owners = try gpa.alloc(OwnerHead, owner_slots);
        @memset(owners, .{});
        const prob_cap: u32 = if (n < 32)
            @max(@as(u32, 1), n - n / 2)
        else
            @min(n, @max(@as(u32, @intCast(@as(u64, n) * 15 / 100)), 32));
        const prot_cap: u32 = n - prob_cap;
        var p: Pool = .{
            .gpa = gpa,
            .backing = backing,
            .owns_backing = owns,
            .page_bytes = page_bytes,
            .n_slabs = n,
            .slabs = slabs,
            .table = table,
            .mask = table_len - 1,
            .owners = owners,
            .prob_cap = prob_cap,
            .prot_cap = prot_cap,
        };
        for (slabs, 0..) |*s, i| {
            s.* = .{};
            s.next = if (i + 1 < n) @intCast(i + 1) else nil;
        }
        p.free_head = 0;
        p.free_n = n;
        return p;
    }

    pub fn deinit(self: *Pool) void {
        self.gpa.free(self.owners);
        self.gpa.free(self.table);
        self.gpa.free(self.slabs);
        if (self.owns_backing) {
            _ = types.slab_bytes.fetchSub(self.backing.len, .monotonic);
            self.gpa.free(self.backing);
        }
        self.* = undefined;
    }

    fn io() std.Io {
        return std.Io.Threaded.global_single_threaded.io();
    }

    fn lock(self: *Pool) void {
        self.mu.lockUncancelable(io());
    }

    fn unlock(self: *Pool) void {
        self.mu.unlock(io());
    }

    /// The `page_bytes` of slab `id` inside the flat buffer.
    pub fn slabBytes(self: *Pool, id: SlabId) []u8 {
        const idx = id.raw();
        std.debug.assert(idx < self.n_slabs);
        const off = @as(usize, idx) * self.page_bytes;
        return self.backing[off..][0..self.page_bytes];
    }

    // ---------------------------------------------------------------- hash table

    fn home(self: *const Pool, key: PageKey) usize {
        return @intCast(key.hash() & @as(u64, self.mask));
    }

    fn tableFind(self: *const Pool, key: PageKey) ?usize {
        var i = self.home(key);
        while (true) : (i = (i + 1) & self.mask) {
            const e = self.table[i];
            if (e == nil) return null;
            if (self.slabs[e].key.eql(key)) return i;
        }
    }

    fn tableInsert(self: *Pool, id: u32) void {
        var i = self.home(self.slabs[id].key);
        while (self.table[i] != nil) : (i = (i + 1) & self.mask) {}
        self.table[i] = id;
        self.slabs[id].in_hash = true;
    }

    /// Backward-shift deletion keeps probe chains intact without tombstones.
    fn tableRemoveAt(self: *Pool, pos: usize) void {
        const id = self.table[pos];
        self.slabs[id].in_hash = false;
        var i = pos;
        var j = pos;
        while (true) {
            self.table[i] = nil;
            while (true) {
                j = (j + 1) & self.mask;
                const e = self.table[j];
                if (e == nil) return;
                const k = self.home(self.slabs[e].key);
                const between = if (i <= j) (i < k and k <= j) else (i < k or k <= j);
                if (between) continue;
                self.table[i] = e;
                i = j;
                break;
            }
        }
    }

    fn unhash(self: *Pool, id: u32) void {
        if (!self.slabs[id].in_hash) return;
        const pos = self.tableFind(self.slabs[id].key).?;
        std.debug.assert(self.table[pos] == id);
        self.tableRemoveAt(pos);
    }

    // ---------------------------------------------------------------- owner lists

    fn ownerIdx(key: PageKey) usize {
        return (@as(usize, key.req_slot.raw()) << 8) | key.layer.raw();
    }

    /// Links `id` (key already set) into its `(req_slot, layer)` owner list.
    fn ownerLink(self: *Pool, id: u32) void {
        const s = &self.slabs[id];
        std.debug.assert(!s.in_owner);
        const o = &self.owners[ownerIdx(s.key)];
        s.oprev = nil;
        s.onext = o.head;
        if (o.head != nil) self.slabs[o.head].oprev = id;
        o.head = id;
        o.hi = @max(o.hi, s.key.page_id.raw() +| 1);
        s.in_owner = true;
    }

    fn ownerUnlink(self: *Pool, id: u32) void {
        const s = &self.slabs[id];
        if (!s.in_owner) return;
        const o = &self.owners[ownerIdx(s.key)];
        if (s.oprev != nil) self.slabs[s.oprev].onext = s.onext else o.head = s.onext;
        if (s.onext != nil) self.slabs[s.onext].oprev = s.oprev;
        if (o.head == nil) o.hi = 0;
        s.oprev = nil;
        s.onext = nil;
        s.in_owner = false;
    }

    // ---------------------------------------------------------------- lists

    const EvictKind = enum(u8) { demand, prefill, prefetch };

    fn useMru(self: *const Pool) bool {
        if (self.n_slabs < 32) return false;
        if (self.prot_n == 0) return self.scan_mode or self.consecutive_evicts >= scan_trigger;
        // While `protected` is growing (`0 < prot_n < prot_cap`), stay in exact LRU for normal
        // decode miss bursts, only engaging transient MRU on a large unbroken burst (`>= 64`)
        // so a massive working-set shift does not Belady-wipe itself on Round 0.
        if (self.prot_n < self.prot_cap) return self.consecutive_evicts >= 64;
        return self.scan_mode or self.consecutive_evicts >= @max(self.prob_cap, scan_trigger);
    }

    fn tierUnlink(self: *Pool, id: u32) void {
        const s = &self.slabs[id];
        switch (s.tier) {
            .none => return,
            .spec_quarantine => {
                if (s.prev != nil) self.slabs[s.prev].next = s.next else self.spec_head = s.next;
                if (s.next != nil) self.slabs[s.next].prev = s.prev else self.spec_tail = s.prev;
                self.spec_n -= 1;
                s.speculative = false;
            },
            .probation => {
                if (self.prob_cursor == id) self.prob_cursor = s.next;
                if (s.prev != nil) self.slabs[s.prev].next = s.next else self.prob_head = s.next;
                if (s.next != nil) self.slabs[s.next].prev = s.prev else self.prob_tail = s.prev;
                self.prob_n -= 1;
            },
            .protected => {
                if (s.prev != nil) self.slabs[s.prev].next = s.next else self.prot_head = s.next;
                if (s.next != nil) self.slabs[s.next].prev = s.prev else self.prot_tail = s.prev;
                self.prot_n -= 1;
                self.layer_prot_n[s.key.layer.raw()] -= 1;
            },
        }
        s.prev = nil;
        s.next = nil;
        s.tier = .none;
    }

    fn specPushHead(self: *Pool, id: u32) void {
        const s = &self.slabs[id];
        std.debug.assert(s.tier == .none);
        s.prev = nil;
        s.next = self.spec_head;
        if (self.spec_head != nil) self.slabs[self.spec_head].prev = id else self.spec_tail = id;
        self.spec_head = id;
        s.tier = .spec_quarantine;
        s.speculative = true;
        self.spec_n += 1;
    }

    fn probPushHead(self: *Pool, id: u32) void {
        const s = &self.slabs[id];
        std.debug.assert(s.tier == .none);
        s.prev = nil;
        s.next = self.prob_head;
        if (self.prob_head != nil) self.slabs[self.prob_head].prev = id else self.prob_tail = id;
        self.prob_head = id;
        s.tier = .probation;
        self.prob_n += 1;
    }

    fn probPushTail(self: *Pool, id: u32) void {
        const s = &self.slabs[id];
        std.debug.assert(s.tier == .none);
        s.next = nil;
        s.prev = self.prob_tail;
        if (self.prob_tail != nil) self.slabs[self.prob_tail].next = id else self.prob_head = id;
        self.prob_tail = id;
        s.tier = .probation;
        self.prob_n += 1;
    }

    fn protPushHead(self: *Pool, id: u32) void {
        const s = &self.slabs[id];
        std.debug.assert(s.tier == .none);
        s.prev = nil;
        s.next = self.prot_head;
        if (self.prot_head != nil) self.slabs[self.prot_head].prev = id else self.prot_tail = id;
        self.prot_head = id;
        s.tier = .protected;
        self.prot_n += 1;
        self.layer_prot_n[s.key.layer.raw()] += 1;
    }

    /// Bounded tail walk finding the oldest `protected` slab belonging to `layer` (falls back to `prot_tail`).
    fn findLayerProtTail(self: *const Pool, layer: LayerOrd) u32 {
        var cur = self.prot_tail;
        var steps: u32 = 0;
        while (cur != nil and steps < fairness_walk_cap) : (steps += 1) {
            const prev = self.slabs[cur].prev;
            if (prev != nil) @prefetch(&self.slabs[prev], .{ .rw = .read, .locality = 3, .cache = .data });
            if (self.slabs[cur].key.layer == layer) return cur;
            cur = prev;
        }
        return self.prot_tail;
    }

    /// Demotes one `protected` slab `victim_id` into `probation` according to the active SLRU/MRU regime.
    fn demoteProtVictim(self: *Pool, victim_id: u32) void {
        self.tierUnlink(victim_id);
        if (self.useMru()) {
            const h = @min(self.slabs[victim_id].hit_count, 2);
            self.slabs[victim_id].hit_count = h;
            if (h == 0) self.probPushHead(victim_id) else self.probPushTail(victim_id);
        } else {
            self.slabs[victim_id].hit_count = 0;
            self.probPushTail(victim_id);
        }
    }

    /// O(1) incremental clock-hand aging: gently decays `hit_count` across the pool so working-set shifts
    /// reclaim unreferenced `protected` and `probation` pages while actively cyclic pages stay hot.
    fn ageStep(self: *Pool) void {
        self.age_ops += 1;
        if (self.age_ops < age_stride) return;
        self.age_ops = 0;
        const id = self.age_hand;
        self.age_hand = if (id + 1 < self.n_slabs) id + 1 else 0;
        const s = &self.slabs[id];
        if (s.tier == .none or s.tier == .spec_quarantine or s.stale) return;
        if (s.prefetched and s.pin_count.load(.acquire) == 0) s.prefetched = false;
        if (s.hit_count == 0) return;
        // When `protected` still has empty capacity and we are not in a miss burst, do not needlessly
        // decay or demote warm working-set pages out of `protected`.
        if (self.prot_n < self.prot_cap and self.consecutive_evicts < scan_trigger) return;
        s.hit_count -= 1;
        if (s.hit_count == 0) {
            self.tierUnlink(id);
            if (self.useMru()) self.probPushHead(id) else self.probPushTail(id);
        }
    }

    fn touchOnHit(self: *Pool, id: u32) void {
        const s = &self.slabs[id];
        if (s.tier == .none) return;
        if (s.sealed) {
            s.sealed = false;
            self.sealed_n -= 1;
        }
        if (s.prefetched) {
            // First P0 demand use of a P1-prefetched page: clear the prefetch tag without inflating
            // frequency so speculative cold pages do not displace genuinely reused working-set pages.
            s.prefetched = false;
            self.counters.pf_hit += 1;
            return;
        }
        s.hit_count = if (s.hit_count == 0) 2 else @min(s.hit_count + 1, max_hit_count);
        if (s.tier == .protected) {
            if (self.prot_head != id) {
                self.tierUnlink(id);
                self.protPushHead(id);
            }
            return;
        }
        if (self.prot_cap > 0) {
            const layer = s.key.layer;
            if (self.layer_prot_n[layer.raw()] >= self.layer_prot_cap) {
                // Soft per-layer fairness cap: keep this layer within 1.25x fair share by demoting
                // the oldest protected slab of *this same layer* instead of starving peer layers.
                const victim = self.findLayerProtTail(layer);
                if (victim != nil) {
                    self.demoteProtVictim(victim);
                    self.tierUnlink(id);
                    self.protPushHead(id);
                    return;
                }
            }
            if (self.prot_n < self.prot_cap) {
                self.tierUnlink(id);
                self.protPushHead(id);
                return;
            }
            // True SLRU: unconditionally promote a 2nd-touch probation/quarantine page to `prot_head`,
            // demoting the least-recently-used `prot_tail` slab into `probation`.
            if (self.prot_tail != nil) {
                self.demoteProtVictim(self.prot_tail);
                self.tierUnlink(id);
                self.protPushHead(id);
                return;
            }
        }
        // If `prot_cap == 0` and this was a confirmed speculative slab, move it into normal probation.
        if (s.tier == .spec_quarantine) {
            self.tierUnlink(id);
            self.probPushHead(id);
            return;
        }
        // Remains in probation with hit_count >= 2 (protected from hit_count == 0 eviction).
        if (self.useMru()) {
            if (self.prob_head == id and self.stale_n == 0 and self.prob_n > 1) {
                self.tierUnlink(id);
                self.probPushTail(id);
            }
        } else if (self.prob_head != id) {
            self.tierUnlink(id);
            self.probPushHead(id);
        }
    }

    fn noteHit(self: *Pool) void {
        self.consecutive_evicts = 0;
        self.consecutive_hits +|= 1;
        if (self.consecutive_hits >= self.n_slabs) self.scan_mode = false;
        self.prob_cursor = nil;
    }

    fn dirtyUnlink(self: *Pool, id: u32) void {
        const s = &self.slabs[id];
        if (!s.in_dirty) return;
        if (s.dprev != nil) self.slabs[s.dprev].dnext = s.dnext else self.dirty_head = s.dnext;
        if (s.dnext != nil) self.slabs[s.dnext].dprev = s.dprev else self.dirty_tail = s.dprev;
        s.dprev = nil;
        s.dnext = nil;
        s.in_dirty = false;
        self.dirty_n -= 1;
    }

    fn dirtyPushTail(self: *Pool, id: u32) void {
        const s = &self.slabs[id];
        std.debug.assert(!s.in_dirty);
        s.dnext = nil;
        s.dprev = self.dirty_tail;
        if (self.dirty_tail != nil) self.slabs[self.dirty_tail].dnext = id else self.dirty_head = id;
        self.dirty_tail = id;
        s.in_dirty = true;
        self.dirty_n += 1;
    }

    fn dirtyPushHead(self: *Pool, id: u32) void {
        const s = &self.slabs[id];
        std.debug.assert(!s.in_dirty);
        s.dprev = nil;
        s.dnext = self.dirty_head;
        if (self.dirty_head != nil) self.slabs[self.dirty_head].dprev = id else self.dirty_tail = id;
        self.dirty_head = id;
        s.in_dirty = true;
        self.dirty_n += 1;
    }

    fn freeSlab(self: *Pool, id: u32) void {
        const s = &self.slabs[id];
        self.unhash(id);
        self.ownerUnlink(id);
        self.tierUnlink(id);
        self.dirtyUnlink(id);
        if (s.stale) {
            s.stale = false;
            self.stale_n -= 1;
        }
        if (s.sealed) {
            s.sealed = false;
            self.sealed_n -= 1;
        }
        s.state = .free;
        s.dirty = false;
        s.hit_count = 0;
        s.prefetched = false;
        s.speculative = false;
        s.pin_count.store(0, .monotonic);
        s.prev = nil;
        s.next = self.free_head;
        self.free_head = id;
        self.free_n += 1;
    }

    fn evictVictim(self: *Pool, cur: u32, evicted: *?PageKey, kind: EvictKind) u32 {
        const s = &self.slabs[cur];
        const was_sealed = s.sealed;
        const was_spec = s.speculative;
        if (s.prefetched) self.counters.pf_evicted_unused += 1;
        if (was_spec) self.counters.spec_rejected_bytes += self.page_bytes;
        if (was_sealed) {
            s.sealed = false;
            self.sealed_n -= 1;
        }
        evicted.* = s.key;
        self.unhash(cur);
        self.ownerUnlink(cur);
        self.tierUnlink(cur);
        self.counters.evictions += 1;
        // Only demand decode evictions of live committed non-sealed pages advance scan/loop detection.
        // Prefill (`acquireNoPromote` / `allocTail`), speculative draft quarantine, and P1 prefetch never latch `scan_mode`.
        if (kind == .demand and !was_sealed and !was_spec) {
            self.consecutive_hits = 0;
            self.consecutive_evicts +|= 1;
            const latch_trig: u32 = if (self.prot_n == 0) scan_trigger else @max(self.prob_cap, scan_trigger);
            if (self.n_slabs >= 32 and (self.prot_n == 0 or self.prot_n >= self.prot_cap) and self.consecutive_evicts >= latch_trig) {
                self.scan_mode = true;
            }
        }
        s.state = .free;
        s.hit_count = 0;
        s.prefetched = false;
        s.speculative = false;
        return cur;
    }

    /// A slab for a new page: free list first, then unpinned stale slabs, then unread sealed pages
    /// oldest-first, then `probation` (exact LRU normally, MRU under cyclic scan overflow for `.demand`),
    /// and finally `protected` fallback for `.demand`/`.prefill`.
    /// For `.prefetch`, `hint_layer` prevents a layer's micro-batches from evicting each other while
    /// strictly refusing to evict demand-fetched (`!sealed and !prefetched`) or `protected` pages.
    fn takeSlab(self: *Pool, evicted: *?PageKey, kind: EvictKind, hint_layer: LayerOrd) Error!u32 {
        if (self.free_head != nil) {
            const id = self.free_head;
            self.free_head = self.slabs[id].next;
            self.slabs[id].next = nil;
            self.free_n -= 1;
            return id;
        }
        if (self.stale_n > 0) {
            var cur = self.prob_tail;
            while (cur != nil) : (cur = self.slabs[cur].prev) {
                const s = &self.slabs[cur];
                if (!s.stale) continue;
                if (s.pin_count.load(.acquire) != 0) continue;
                self.tierUnlink(cur);
                s.stale = false;
                self.stale_n -= 1;
                if (s.sealed) {
                    s.sealed = false;
                    self.sealed_n -= 1;
                }
                s.state = .free;
                s.dirty = false;
                s.hit_count = 0;
                s.prefetched = false;
                return cur;
            }
        }
        // Evict MTP speculative-draft quarantine slabs oldest-first (`spec_tail`) ahead of committed
        // probation slabs so rejected draft tokens never displace committed working-set pages.
        if (self.spec_n > 0) {
            var cur = self.spec_tail;
            while (cur != nil) : (cur = self.slabs[cur].prev) {
                const s = &self.slabs[cur];
                if (s.stale or s.state != .resident or s.dirty) continue;
                if (s.pin_count.load(.acquire) != 0) continue;
                return self.evictVictim(cur, evicted, kind);
            }
        }
        // Evict unread sealed pages (e.g. prefill residue) oldest-first from `prob_tail` before
        // touching fetched decode pages, so prefill retains a clean sliding tail and decode
        // transitions cleanly into steady-state SLRU on Round 1.
        if (self.sealed_n > 0) {
            var cur = self.prob_tail;
            while (cur != nil) : (cur = self.slabs[cur].prev) {
                const s = &self.slabs[cur];
                if (!s.sealed or s.stale or s.state != .resident or s.dirty) continue;
                if (s.pin_count.load(.acquire) != 0) continue;
                return self.evictVictim(cur, evicted, kind);
            }
        }
        if (kind == .prefetch) {
            // Speculative P1 prefetch: after `free`/`stale`/`sealed`, evict from `prob_tail` (oldest
            // probation slab first, preferring `hit_count == 0`, skipping same-layer in-flight `prefetched`
            // slabs so micro-batches never evict each other). NEVER evicts `protected`!
            var best_id: u32 = nil;
            var best_hits: u8 = std.math.maxInt(u8);
            var cur = self.prob_tail;
            while (cur != nil) : (cur = self.slabs[cur].prev) {
                const s = &self.slabs[cur];
                if (s.stale or s.state != .resident or s.dirty) continue;
                if (s.prefetched and s.key.layer == hint_layer) continue;
                if (s.pin_count.load(.acquire) != 0) continue;
                if (s.hit_count == 0) return self.evictVictim(cur, evicted, .prefetch);
                if (s.hit_count < best_hits) {
                    best_hits = s.hit_count;
                    best_id = cur;
                }
            }
            if (best_id != nil) return self.evictVictim(best_id, evicted, .prefetch);
            return error.PoolExhausted;
        }
        if (kind == .demand and self.useMru()) {
            // Fast O(1) MRU check at prob_head for single-page sequential cyclic scans.
            if (self.prob_head != nil) {
                const head = self.prob_head;
                const sh = &self.slabs[head];
                if (!sh.stale and sh.state == .resident and !sh.dirty and sh.hit_count == 0 and sh.pin_count.load(.acquire) == 0) {
                    return self.evictVictim(head, evicted, .demand);
                }
            }
            // Batched scan walk starting from O(1) cursor (skips pinned batches once per layer).
            var best_id: u32 = nil;
            var best_hits: u8 = std.math.maxInt(u8);
            const start = if (self.prob_cursor != nil) self.prob_cursor else self.prob_head;
            var cur = start;
            var wrapped = false;
            while (cur != nil) {
                const s = &self.slabs[cur];
                const next = s.next;
                if (!s.stale and s.state == .resident and !s.dirty and s.pin_count.load(.acquire) == 0) {
                    if (s.hit_count == 0) {
                        self.prob_cursor = next;
                        return self.evictVictim(cur, evicted, .demand);
                    }
                    if (s.hit_count < best_hits) {
                        best_hits = s.hit_count;
                        best_id = cur;
                    }
                }
                cur = next;
                if (cur == nil and !wrapped and start != self.prob_head) {
                    wrapped = true;
                    cur = self.prob_head;
                } else if (wrapped and cur == start) {
                    break;
                }
            }
            if (best_id != nil) {
                self.prob_cursor = self.slabs[best_id].next;
                return self.evictVictim(best_id, evicted, .demand);
            }
        } else {
            // Exact LRU walk on probation, preferring hit_count == 0 first, else lowest hit_count.
            var best_id: u32 = nil;
            var best_hits: u8 = std.math.maxInt(u8);
            var cur = self.prob_tail;
            while (cur != nil) : (cur = self.slabs[cur].prev) {
                const s = &self.slabs[cur];
                if (s.stale or s.state != .resident or s.dirty) continue;
                if (s.pin_count.load(.acquire) != 0) continue;
                if (s.hit_count == 0) return self.evictVictim(cur, evicted, kind);
                if (s.hit_count < best_hits) {
                    best_hits = s.hit_count;
                    best_id = cur;
                }
            }
            if (best_id != nil) return self.evictVictim(best_id, evicted, kind);
        }
        // Protected fallback (only if probation has zero evictable slabs).
        var best_id: u32 = nil;
        var best_hits: u8 = std.math.maxInt(u8);
        var cur = self.prot_tail;
        while (cur != nil) : (cur = self.slabs[cur].prev) {
            const s = &self.slabs[cur];
            if (s.stale or s.state != .resident or s.dirty) continue;
            if (s.pin_count.load(.acquire) != 0) continue;
            if (s.hit_count == 0) return self.evictVictim(cur, evicted, kind);
            if (s.hit_count < best_hits) {
                best_hits = s.hit_count;
                best_id = cur;
            }
        }
        if (best_id != nil) return self.evictVictim(best_id, evicted, kind);
        return error.PoolExhausted;
    }

    fn arm(self: *Pool, id: u32, key: PageKey, state: State) void {
        const s = &self.slabs[id];
        s.key = key;
        s.state = state;
        s.dirty = false;
        s.stale = false;
        s.hit_count = 0;
        s.prefetched = false;
        s.sealed = false;
        s.speculative = false;
        s.pin_count.store(1, .monotonic);
        self.tableInsert(id);
        self.ownerLink(id);
    }

    // ---------------------------------------------------------------- page access

    inline fn countTierHit(self: *Pool, s: *const Slab) void {
        if (s.state == .pinned_tail) {
            self.counters.pinned_hits += 1;
        } else switch (s.tier) {
            .protected => self.counters.protected_hits += 1,
            .probation => self.counters.probation_hits += 1,
            .spec_quarantine => self.counters.quarantine_hits += 1,
            .none => self.counters.pinned_hits += 1,
        }
    }

    /// Pins the page's slab if it is resident. The pin outlives the call; release it with `unpinSlab`.
    pub fn lookupPin(self: *Pool, key: PageKey) ?SlabId {
        self.lock();
        defer self.unlock();
        self.ageStep();
        const pos = self.tableFind(key) orelse return null;
        const id = self.table[pos];
        const s = &self.slabs[id];
        if (s.state == .filling) return null;
        _ = s.pin_count.fetchAdd(1, .acq_rel);
        if (timeline.enabled()) self.countTierHit(s);
        self.noteHit();
        self.touchOnHit(id);
        self.counters.hits += 1;
        return SlabId.fromInt(id);
    }

    /// Fast resident check without pinning or modifying tier/frequency state (used by P1 prefetch filtering).
    pub fn isResident(self: *Pool, key: PageKey) bool {
        self.lock();
        defer self.unlock();
        const pos = self.tableFind(key) orelse return false;
        return self.slabs[self.table[pos]].state != .filling;
    }

    /// Batched `isResident` for `pages` of `(req_slot, req_gen, layer)` under ONE mutex hold: `out[i]` is true when
    /// page `pages[i]` is resident (not filling). The hash-table home slot of the page `prefetch_ahead` entries
    /// ahead is prefetched while the current one probes, hiding the cache miss of the open-addressed lookup.
    /// Touches no tier/frequency state and allocates nothing. Returns the resident count.
    pub fn residentBatch(self: *Pool, req_slot: u8, req_gen: u32, layer: u8, pages: []const u32, out: []bool) u32 {
        std.debug.assert(out.len >= pages.len);
        const prefetch_ahead = 8;
        self.lock();
        defer self.unlock();
        var n: u32 = 0;
        for (pages, 0..) |pg, i| {
            if (i + prefetch_ahead < pages.len) {
                const ahead: PageKey = .fromRaw(req_slot, layer, req_gen, pages[i + prefetch_ahead]);
                @prefetch(&self.table[self.home(ahead)], .{ .rw = .read, .locality = 3, .cache = .data });
            }
            const key: PageKey = .fromRaw(req_slot, layer, req_gen, pg);
            const hit = if (self.tableFind(key)) |pos| self.slabs[self.table[pos]].state != .filling else false;
            out[i] = hit;
            if (hit) n += 1;
        }
        return n;
    }

    pub const BatchResult = struct {
        hits: u32 = 0,
        misses: u32 = 0,
        filling_hits: u32 = 0,
        acquired: usize = 0,
    };

    /// Zero-miss fast path: checks if ALL `pages` of `(req_slot, req_gen, layer)` are already
    /// resident (not `.filling`) under ONE `pool.mu` lock with 8-ahead hash prefetch. If all hit,
    /// pins & touches every slab in the same lock hold and returns `true`; if ANY page misses or
    /// is `.filling`, returns `false` with zero mutations and zero rollback.
    pub fn tryAcquireBatchResident(
        self: *Pool,
        req_slot: u8,
        req_gen: u32,
        layer: u8,
        pages: []const u32,
        phys_out: []SlabId,
        promote: bool,
    ) bool {
        std.debug.assert(phys_out.len >= pages.len);
        const prefetch_ahead = 8;
        self.lock();
        defer self.unlock();
        for (pages, 0..) |pg, i| {
            if (i + prefetch_ahead < pages.len) {
                const ahead: PageKey = .fromRaw(req_slot, layer, req_gen, pages[i + prefetch_ahead]);
                @prefetch(&self.table[self.home(ahead)], .{ .rw = .read, .locality = 3, .cache = .data });
            }
            const key: PageKey = .fromRaw(req_slot, layer, req_gen, pg);
            const pos = self.tableFind(key) orelse return false;
            const id = self.table[pos];
            if (self.slabs[id].state == .filling) return false;
            phys_out[i] = SlabId.fromInt(id);
        }
        const tl_on = timeline.enabled();
        for (phys_out[0..pages.len], 0..) |sid, i| {
            const id = sid.raw();
            const s = &self.slabs[id];
            _ = s.pin_count.fetchAdd(1, .acq_rel);
            if (tl_on) self.countTierHit(s);
            if (promote) {
                if ((i & 7) == 0) self.ageStep();
                self.noteHit();
                if (!(s.tier == .protected and s.prev == nil)) {
                    self.touchOnHit(id);
                }
            }
        }
        self.counters.hits += pages.len;
        return true;
    }

    /// Batched acquire for all `pages` under ONE `pool.mu` lock with 8-ahead hash prefetch.
    /// Records miss indices into `miss_indices[0..res.misses]`. On error (`PoolExhausted`),
    /// rolls back every pin and `.filling` slab claimed so far atomically before unlocking.
    pub fn acquireBatch(
        self: *Pool,
        req_slot: u8,
        req_gen: u32,
        layer: u8,
        pages: []const u32,
        phys_out: []SlabId,
        miss_indices: []u32,
        promote: bool,
        committed_count: usize,
    ) Error!BatchResult {
        std.debug.assert(phys_out.len >= pages.len and miss_indices.len >= pages.len);
        const prefetch_ahead = 8;
        self.lock();
        defer self.unlock();
        const tl_on = timeline.enabled();
        var res: BatchResult = .{};
        for (pages, 0..) |pg, i| {
            if (i + prefetch_ahead < pages.len) {
                const ahead: PageKey = .fromRaw(req_slot, layer, req_gen, pages[i + prefetch_ahead]);
                @prefetch(&self.table[self.home(ahead)], .{ .rw = .read, .locality = 3, .cache = .data });
            }
            const key: PageKey = .fromRaw(req_slot, layer, req_gen, pg);
            const is_committed = promote and i < committed_count;
            if (is_committed and (i & 7) == 0) self.ageStep();
            if (self.tableFind(key)) |pos| {
                const id = self.table[pos];
                const s = &self.slabs[id];
                _ = s.pin_count.fetchAdd(1, .acq_rel);
                if (tl_on) self.countTierHit(s);
                if (is_committed) {
                    self.noteHit();
                    if (!(s.tier == .protected and s.prev == nil)) {
                        self.touchOnHit(id);
                    }
                }
                self.counters.hits += 1;
                phys_out[i] = SlabId.fromInt(id);
                res.hits += 1;
                if (s.state == .filling) res.filling_hits += 1;
                res.acquired = i + 1;
                continue;
            }
            var evicted: ?PageKey = null;
            const kind: EvictKind = if (!promote) .prefill else .demand;
            const id = self.takeSlab(&evicted, kind, .fromInt(layer)) catch |err| {
                // Roll back all non-miss pins first, then free every `.filling` miss slab we claimed.
                var m_cur: usize = 0;
                for (0..i) |j| {
                    if (m_cur < res.misses and miss_indices[m_cur] == j) {
                        m_cur += 1;
                        continue;
                    }
                    _ = self.slabs[phys_out[j].raw()].pin_count.fetchSub(1, .acq_rel);
                }
                for (miss_indices[0..res.misses]) |mi| {
                    self.freeSlab(phys_out[mi].raw());
                }
                return err;
            };
            self.arm(id, key, .filling);
            if (!promote or is_committed) {
                self.probPushHead(id);
            } else {
                self.specPushHead(id);
            }
            self.counters.misses += 1;
            phys_out[i] = SlabId.fromInt(id);
            miss_indices[res.misses] = @intCast(i);
            res.misses += 1;
            res.acquired = i + 1;
        }
        return res;
    }

    /// Pins the page's slab, claiming one when it is absent. A miss comes back in state `filling` inside
    /// `probation` (`hit_count = 0`): read the page into `slabBytes(slab)`, then `fillDone`.
    pub fn acquire(self: *Pool, key: PageKey) Error!Acquired {
        self.lock();
        defer self.unlock();
        self.ageStep();
        if (self.tableFind(key)) |pos| {
            const id = self.table[pos];
            const s = &self.slabs[id];
            _ = s.pin_count.fetchAdd(1, .acq_rel);
            if (timeline.enabled()) self.countTierHit(s);
            self.noteHit();
            self.touchOnHit(id);
            self.counters.hits += 1;
            return .{ .slab = SlabId.fromInt(id), .hit = true, .filling = s.state == .filling };
        }
        var evicted: ?PageKey = null;
        const id = try self.takeSlab(&evicted, .demand, key.layer);
        self.arm(id, key, .filling);
        self.probPushHead(id);
        self.counters.misses += 1;
        return .{ .slab = SlabId.fromInt(id), .hit = false, .evicted = evicted };
    }

    /// MTP speculative-draft acquisition: hits pin the slab without promoting to `protected` or bumping
    /// `hit_count`; misses land in `spec_quarantine` (`speculative = true`) so rejected draft pages are
    /// evicted FIRST ahead of committed `probation` slabs.
    pub fn acquireSpeculative(self: *Pool, key: PageKey) Error!Acquired {
        self.lock();
        defer self.unlock();
        if (self.tableFind(key)) |pos| {
            const id = self.table[pos];
            const s = &self.slabs[id];
            _ = s.pin_count.fetchAdd(1, .acq_rel);
            self.counters.hits += 1;
            return .{ .slab = SlabId.fromInt(id), .hit = true, .filling = s.state == .filling };
        }
        var evicted: ?PageKey = null;
        const id = try self.takeSlab(&evicted, .demand, key.layer);
        self.arm(id, key, .filling);
        self.specPushHead(id);
        self.counters.misses += 1;
        return .{ .slab = SlabId.fromInt(id), .hit = false, .evicted = evicted };
    }

    /// Prefill acquisition: hits do NOT promote `probation -> protected`, bump `hit_count`, or clear `sealed`;
    /// misses enter `probation` as `sealed = true, hit_count = 0` without latching `scan_mode`, so multi-chunk
    /// prefill reads never clog `protected` or trigger MRU thrashing ahead of decode.
    pub fn acquireNoPromote(self: *Pool, key: PageKey) Error!Acquired {
        self.lock();
        defer self.unlock();
        if (self.tableFind(key)) |pos| {
            const id = self.table[pos];
            const s = &self.slabs[id];
            _ = s.pin_count.fetchAdd(1, .acq_rel);
            self.counters.hits += 1;
            return .{ .slab = SlabId.fromInt(id), .hit = true, .filling = s.state == .filling };
        }
        var evicted: ?PageKey = null;
        const id = try self.takeSlab(&evicted, .prefill, key.layer);
        self.arm(id, key, .filling);
        self.slabs[id].sealed = true;
        self.sealed_n += 1;
        self.probPushHead(id);
        self.counters.misses += 1;
        return .{ .slab = SlabId.fromInt(id), .hit = false, .evicted = evicted };
    }

    /// Promotes already-resident pages of `(req_slot, req_gen, layer)` into `protected` up to `prot_cap`
    /// under a single mutex hold (zero I/O, `< 5 us` for 512 pages). Used to keep the final prefill tile's
    /// hot sink/needle/tail pages warm across prefill chunks into Decode Round 1.
    pub fn promoteResidentBatch(self: *Pool, req_slot: u8, req_gen: u32, layer: u8, pages: []const u32) u32 {
        self.lock();
        defer self.unlock();
        var promoted: u32 = 0;
        for (pages) |page| {
            const key: PageKey = .fromRaw(req_slot, layer, req_gen, page);
            const pos = self.tableFind(key) orelse continue;
            const id = self.table[pos];
            const s = &self.slabs[id];
            if (s.state == .filling or s.stale or s.tier == .none) continue;
            if (s.sealed) {
                s.sealed = false;
                self.sealed_n -= 1;
            }
            s.prefetched = false;
            if (s.hit_count < 2) s.hit_count = 2;
            if (s.tier == .protected) {
                if (self.prot_head != id) {
                    self.tierUnlink(id);
                    self.protPushHead(id);
                }
                promoted += 1;
                continue;
            }
            if (self.prot_cap > 0 and self.prot_n < self.prot_cap and self.layer_prot_n[layer] < self.layer_prot_cap) {
                self.tierUnlink(id);
                self.protPushHead(id);
                promoted += 1;
            }
        }
        return promoted;
    }

    /// Demotes all `protected` slabs back to `probation` (`hit_count = 0`) so a new decode phase starts clean.
    pub fn demoteAllToProbation(self: *Pool) void {
        self.lock();
        defer self.unlock();
        while (self.prot_tail != nil) {
            const id = self.prot_tail;
            self.tierUnlink(id);
            self.slabs[id].hit_count = 0;
            self.probPushTail(id);
        }
        var cur = self.prob_head;
        while (cur != nil) : (cur = self.slabs[cur].next) {
            self.slabs[cur].hit_count = 0;
        }
        self.consecutive_evicts = 0;
        self.consecutive_hits = 0;
        self.scan_mode = false;
        self.prob_cursor = nil;
    }

    /// Speculative P1 prefetch acquisition: inserts misses into `probation` with `hit_count = 0` and
    /// `prefetched = true`, never evicting `protected` or proven-hot pages, and never inflating frequency
    /// on already-resident hits.
    pub fn acquirePrefetch(self: *Pool, key: PageKey) Error!Acquired {
        self.lock();
        defer self.unlock();
        if (self.tableFind(key)) |pos| {
            const id = self.table[pos];
            const s = &self.slabs[id];
            _ = s.pin_count.fetchAdd(1, .acq_rel);
            self.counters.hits += 1;
            return .{ .slab = SlabId.fromInt(id), .hit = true, .filling = s.state == .filling };
        }
        var evicted: ?PageKey = null;
        const id = try self.takeSlab(&evicted, .prefetch, key.layer);
        self.arm(id, key, .filling);
        self.slabs[id].prefetched = true;
        self.probPushHead(id);
        self.counters.misses += 1;
        self.counters.pf_issued += 1;
        return .{ .slab = SlabId.fromInt(id), .hit = false, .evicted = evicted };
    }

    /// The read into a `filling` slab landed.
    pub fn fillDone(self: *Pool, id: SlabId) void {
        self.lock();
        defer self.unlock();
        const s = &self.slabs[id.raw()];
        std.debug.assert(s.state == .filling);
        s.state = .resident;
    }

    /// The read into a `filling` slab failed: drop the page and the caller's pin.
    pub fn fillFailed(self: *Pool, id: SlabId) void {
        self.lock();
        defer self.unlock();
        const raw = id.raw();
        const s = &self.slabs[raw];
        std.debug.assert(s.state == .filling);
        if (s.pin_count.load(.acquire) <= 1) {
            self.freeSlab(raw);
            return;
        }
        // Other waiters hold pins: unhash and mark stale/resident so waiters stop spinning and notice the failure,
        // and let the evictor reclaim the slab once every waiter releases its pin.
        s.state = .resident;
        self.dropLocked(raw);
        _ = s.pin_count.fetchSub(1, .acq_rel);
    }

    /// Releases one pin. Lock-free: the completion observer calls this and never blocks on the pool.
    pub fn unpinSlab(self: *Pool, id: SlabId) void {
        const prev = self.slabs[id.raw()].pin_count.fetchSub(1, .acq_rel);
        std.debug.assert(prev > 0);
    }

    pub fn pinCount(self: *const Pool, id: SlabId) u16 {
        return self.slabs[id.raw()].pin_count.load(.acquire);
    }

    pub fn stateOf(self: *Pool, id: SlabId) State {
        self.lock();
        defer self.unlock();
        return self.slabs[id.raw()].state;
    }

    pub fn isStale(self: *Pool, id: SlabId) bool {
        self.lock();
        defer self.unlock();
        return self.slabs[id.raw()].stale;
    }

    pub fn keyOf(self: *Pool, id: SlabId) PageKey {
        self.lock();
        defer self.unlock();
        return self.slabs[id.raw()].key;
    }

    /// Keeps a resident page off the evictor (a pinned sink page) or hands it back.
    pub fn setSoftPin(self: *Pool, id: SlabId, on: bool) void {
        self.lock();
        defer self.unlock();
        const s = &self.slabs[id.raw()];
        switch (s.state) {
            .resident => if (on) {
                s.state = .soft_pinned;
            },
            .soft_pinned => if (!on) {
                s.state = .resident;
            },
            else => {},
        }
    }

    // ---------------------------------------------------------------- tail frames

    /// Removes any existing table entry for `key` other than `except` before inserting a new key.
    fn detachKeyLocked(self: *Pool, key: PageKey, except: u32) void {
        while (self.tableFind(key)) |pos| {
            const existing = self.table[pos];
            if (existing == except) break;
            if (self.slabs[existing].state == .pinned_tail) {
                // Keep tail state/owner intact so its holder can still retag, seal, or release it.
                self.unhash(existing);
            } else {
                self.dropLocked(existing);
            }
        }
    }

    /// A permanently pinned in-pool frame for the active page of `(req_slot, layer)`: never evicted, not in the
    /// LRU, written in place by the append path. It leaves via `sealTail`, `retagTail` or `releaseTail`.
    pub fn allocTail(self: *Pool, key: PageKey) Error!SlabId {
        self.lock();
        defer self.unlock();
        var evicted: ?PageKey = null;
        const id = try self.takeSlab(&evicted, .prefill, key.layer);
        self.detachKeyLocked(key, id);
        self.arm(id, key, .pinned_tail);
        return SlabId.fromInt(id);
    }

    /// The tail page is full and immutable: it becomes a dirty resident page (pin from the frame released) that
    /// the flush path writes to SSD and `finishFlush` then marks clean.
    pub fn sealTail(self: *Pool, id: SlabId) void {
        self.lock();
        defer self.unlock();
        const raw = id.raw();
        const s = &self.slabs[raw];
        std.debug.assert(s.state == .pinned_tail);
        const prev = s.pin_count.fetchSub(1, .acq_rel);
        std.debug.assert(prev > 0);
        s.state = .resident;
        if (!s.in_hash) {
            // Detached by a superseding tail key: drop instead of flushing stale bytes over the newer key.
            if (prev == 1) {
                self.freeSlab(raw);
            } else {
                self.dropLocked(raw);
            }
            return;
        }
        s.dirty = true;
        s.hit_count = 0;
        s.prefetched = false;
        if (!s.sealed) {
            s.sealed = true;
            self.sealed_n += 1;
        }
        self.probPushHead(raw);
        self.dirtyPushTail(raw);
    }

    /// Re-keys a tail frame after a rollback moved the active page (the frame's bytes are rewritten by the caller).
    pub fn retagTail(self: *Pool, id: SlabId, new_key: PageKey) void {
        self.lock();
        defer self.unlock();
        const raw = id.raw();
        const s = &self.slabs[raw];
        std.debug.assert(s.state == .pinned_tail);
        self.unhash(raw);
        self.ownerUnlink(raw);
        self.detachKeyLocked(new_key, raw);
        s.key = new_key;
        self.tableInsert(raw);
        self.ownerLink(raw);
    }

    /// The request ended without sealing this tail frame: free it (a window pin still on it defers the free).
    pub fn releaseTail(self: *Pool, id: SlabId) void {
        self.lock();
        defer self.unlock();
        const raw = id.raw();
        const s = &self.slabs[raw];
        std.debug.assert(s.state == .pinned_tail);
        const remaining = s.pin_count.fetchSub(1, .acq_rel) - 1;
        if (remaining == 0) {
            self.freeSlab(raw);
        } else {
            s.state = .resident;
            self.dropLocked(raw);
        }
    }

    // ---------------------------------------------------------------- dirty queue (flush path)

    /// Pops up to `out.len` dirty slabs (oldest first), pinning each for the flusher. Each must come back through
    /// `finishFlush`.
    pub fn takeDirty(self: *Pool, out: []SlabId) usize {
        self.lock();
        defer self.unlock();
        var n: usize = 0;
        while (n < out.len and self.dirty_head != nil) {
            const id = self.dirty_head;
            self.dirtyUnlink(id);
            _ = self.slabs[id].pin_count.fetchAdd(1, .acq_rel);
            out[n] = SlabId.fromInt(id);
            n += 1;
        }
        self.flushing_n += @intCast(n);
        return n;
    }

    /// A slab from `takeDirty` is written (`ok`) or was not (`!ok`, requeued at the head). Returns true only when
    /// the write succeeded and the page is still valid: false for `!ok`, or when an invalidation dropped the page
    /// mid-flush (its SSD copy must not be indexed).
    pub fn finishFlush(self: *Pool, id: SlabId, ok: bool) bool {
        self.lock();
        defer self.unlock();
        const raw = id.raw();
        const s = &self.slabs[raw];
        var valid = !s.stale;
        if (s.stale) {
            s.dirty = false;
        } else if (ok) {
            s.dirty = false;
        } else {
            self.dirtyPushHead(raw);
            valid = true;
        }
        const prev = s.pin_count.fetchSub(1, .acq_rel);
        std.debug.assert(prev > 0);
        self.flushing_n -= 1;
        return valid and ok;
    }

    /// Like `takeDirty`, restricted to one request's pages (the commit path flushes only its own).
    pub fn takeDirtyFor(self: *Pool, req_slot: u8, req_gen: u32, out: []SlabId) usize {
        self.lock();
        defer self.unlock();
        var n: usize = 0;
        var cur = self.dirty_head;
        while (cur != nil and n < out.len) {
            const id = cur;
            cur = self.slabs[id].dnext;
            const k = self.slabs[id].key;
            if (k.req_slot.raw() != req_slot or k.req_gen != req_gen) continue;
            self.dirtyUnlink(id);
            _ = self.slabs[id].pin_count.fetchAdd(1, .acq_rel);
            out[n] = SlabId.fromInt(id);
            n += 1;
        }
        self.flushing_n += @intCast(n);
        return n;
    }

    /// Pages still owed to the SSD: queued dirty pages plus those a flusher holds mid-write.
    pub fn dirtyCount(self: *Pool) u32 {
        self.lock();
        defer self.unlock();
        return self.dirty_n + self.flushing_n;
    }

    /// Slabs not on the free list (resident, filling, tail frames, stale): the occupancy flushing is paced by.
    pub fn occupiedCount(self: *Pool) u32 {
        self.lock();
        defer self.unlock();
        return self.n_slabs - self.free_n;
    }

    pub inline fn nSlabs(self: *const Pool) u32 {
        return self.n_slabs;
    }

    // ---------------------------------------------------------------- invalidation

    /// Unhashes a slab that must no longer be found. Free if unpinned, else stale at `prob_tail`.
    fn dropLocked(self: *Pool, id: u32) void {
        const s = &self.slabs[id];
        self.unhash(id);
        self.dirtyUnlink(id);
        s.dirty = false;
        if (s.pin_count.load(.acquire) == 0 and s.state != .pinned_tail) {
            self.freeSlab(id);
            return;
        }
        if (!s.stale) {
            s.stale = true;
            self.stale_n += 1;
        }
        if (s.sealed) {
            s.sealed = false;
            self.sealed_n -= 1;
        }
        s.hit_count = 0;
        s.prefetched = false;
        self.ownerUnlink(id);
        self.tierUnlink(id);
        self.probPushTail(id);
    }

    /// Drops every page of `(req_slot, req_gen)` with `page_id >= first_page` (a rollback or truncation). Pinned
    /// tail frames survive (the caller `retagTail`s or `releaseTail`s them); other pinned pages turn stale.
    /// Returns the pages dropped.
    pub fn invalidateFromPage(self: *Pool, req_slot: u8, req_gen: u32, first_page: u32) u32 {
        self.lock();
        defer self.unlock();
        return self.invalidateLocked(req_slot, req_gen, null, first_page, false);
    }

    /// Per-layer variant of `invalidateFromPage`: drops ONLY pages of `(req_slot, req_gen, layer)` with
    /// `page_id >= first_page`, leaving every other layer on `(req_slot, req_gen)` untouched.
    pub fn invalidateFromPageLayer(self: *Pool, req_slot: u8, req_gen: u32, layer: u8, first_page: u32) u32 {
        self.lock();
        defer self.unlock();
        return self.invalidateLocked(req_slot, req_gen, layer, first_page, false);
    }

    /// Single-page variant of `invalidateFromPageLayer`: drops ONLY `page_id` of `(req_slot, req_gen, layer)`
    /// (pinned tail frames survive), leaving pages `< page_id` and `> page_id` (including dirty unflushed pages)
    /// untouched.
    pub fn invalidatePage(self: *Pool, req_slot: u8, req_gen: u32, layer: u8, page_id: u32) u32 {
        self.lock();
        defer self.unlock();
        const oi = (@as(usize, req_slot) << 8) | layer;
        if (page_id >= self.owners[oi].hi) return 0;
        var n: u32 = 0;
        var cur = self.owners[oi].head;
        while (cur != nil) {
            const id = cur;
            const s = &self.slabs[id];
            cur = s.onext;
            if (s.state == .free or s.stale) continue;
            if (s.key.req_gen != req_gen or s.key.page_id.raw() != page_id) continue;
            if (s.state == .pinned_tail) continue;
            if (s.speculative) self.counters.spec_rejected_bytes += self.page_bytes;
            self.dropLocked(id);
            n += 1;
        }
        self.counters.invalidated += n;
        return n;
    }

    /// Drops every page of `(req_slot, req_gen)`, tail frames included (request end, or a bumped generation).
    pub fn invalidateRequest(self: *Pool, req_slot: u8, req_gen: u32) u32 {
        self.lock();
        defer self.unlock();
        const n = self.invalidateLocked(req_slot, req_gen, null, 0, true);
        if (self.prot_n < self.prot_cap) {
            self.scan_mode = false;
            self.consecutive_evicts = 0;
            self.consecutive_hits = 0;
            self.prob_cursor = nil;
        }
        return n;
    }

    fn invalidateLocked(self: *Pool, req_slot: u8, req_gen: u32, layer_filter: ?u8, first_page: u32, tails: bool) u32 {
        var n: u32 = 0;
        if (layer_filter) |lf| {
            n += self.invalidateOwner(req_slot, lf, req_gen, first_page, tails);
        } else {
            for (0..256) |l| n += self.invalidateOwner(req_slot, @intCast(l), req_gen, first_page, tails);
        }
        self.counters.invalidated += n;
        return n;
    }

    /// Walks ONLY the `(req_slot, layer)` owner list (O(resident pages of that layer), and O(1) when nothing sits
    /// at or above `first_page`) instead of every slab in the pool.
    fn invalidateOwner(self: *Pool, req_slot: u8, layer: u8, req_gen: u32, first_page: u32, tails: bool) u32 {
        const oi = (@as(usize, req_slot) << 8) | layer;
        if (first_page >= self.owners[oi].hi) return 0;
        var n: u32 = 0;
        var cur = self.owners[oi].head;
        while (cur != nil) {
            const id = cur;
            const s = &self.slabs[id];
            cur = s.onext;
            if (s.state == .free or s.stale) continue;
            if (s.key.req_gen != req_gen or s.key.page_id.raw() < first_page) continue;
            if (s.state == .pinned_tail) {
                if (!tails) continue;
                // The frame's own pin goes; a window pin keeps it stale until the GPU is done.
                s.state = .resident;
                _ = s.pin_count.fetchSub(1, .acq_rel);
                self.unhash(id);
                self.dirtyUnlink(id);
                s.dirty = false;
                if (s.pin_count.load(.acquire) == 0) {
                    self.freeSlab(id);
                } else {
                    s.stale = true;
                    self.stale_n += 1;
                    s.hit_count = 0;
                    s.prefetched = false;
                    self.ownerUnlink(id);
                    self.probPushTail(id);
                }
            } else {
                if (!tails and s.speculative) self.counters.spec_rejected_bytes += self.page_bytes;
                self.dropLocked(id);
            }
            n += 1;
        }
        return n;
    }

    // ---------------------------------------------------------------- introspection

    pub fn census(self: *Pool) Census {
        self.lock();
        defer self.unlock();
        var c: Census = .{};
        for (self.slabs) |*s| {
            switch (s.state) {
                .free => c.free += 1,
                .pinned_tail => c.pinned_tail += 1,
                .filling => c.filling += 1,
                .resident => c.resident += 1,
                .soft_pinned => c.soft_pinned += 1,
            }
            if (s.dirty) c.dirty += 1;
            if (s.stale) c.stale += 1;
            if (s.state != .free and s.pin_count.load(.acquire) > 0) c.pinned += 1;
        }
        c.prot_n = self.prot_n;
        c.prob_n = self.prob_n;
        c.spec_n = self.spec_n;
        c.prot_cap = self.prot_cap;
        c.scan_mode = self.scan_mode;
        return c;
    }

    pub fn noteSpecUnacceptedWriteBytes(self: *Pool, bytes: u64) void {
        if (bytes == 0) return;
        self.lock();
        defer self.unlock();
        self.counters.spec_unaccepted_write_bytes += bytes;
    }

    pub fn traceSnap(self: *Pool) timeline.KvPoolTraceSnap {
        self.lock();
        defer self.unlock();
        var pinned_tail: u64 = 0;
        var dirty: u64 = 0;
        for (self.slabs) |*s| {
            if (s.state == .pinned_tail) pinned_tail += 1;
            if (s.dirty) dirty += 1;
        }
        const c = self.counters;
        return .{
            .protected_pages = self.prot_n,
            .probation_pages = self.prob_n,
            .spec_quarantine_pages = self.spec_n,
            .pinned_tail_pages = pinned_tail,
            .dirty_pages = dirty,
            .total_pages = self.n_slabs,
            .protected_hits = c.protected_hits,
            .probation_hits = c.probation_hits,
            .quarantine_hits = c.quarantine_hits,
            .pinned_hits = c.pinned_hits,
            .misses = c.misses,
            .evictions = c.evictions,
            .scan_mode = self.scan_mode,
            .pf_issued = c.pf_issued,
            .pf_hit = c.pf_hit,
            .pf_evicted_unused = c.pf_evicted_unused,
            .spec_rejected_bytes = c.spec_rejected_bytes,
            .spec_unaccepted_write_bytes = c.spec_unaccepted_write_bytes,
        };
    }

    pub fn countersSnapshot(self: *Pool) Counters {
        self.lock();
        defer self.unlock();
        return self.counters;
    }

    /// Checks every structural invariant (tests and debug builds): hash/LRU/free/dirty agree with slab state.
    pub fn verify(self: *Pool) !void {
        if (!build_options.test_seams and builtin.mode == .fast) return;
        self.lock();
        defer self.unlock();
        var hashed: u32 = 0;
        for (self.table) |e| {
            if (e == nil) continue;
            hashed += 1;
            if (!self.slabs[e].in_hash) return error.TableSlabMismatch;
            if (self.tableFind(self.slabs[e].key) == null) return error.UnreachableKey;
        }
        var in_hash_flag: u32 = 0;
        var free_n: u32 = 0;
        var slab_prob_n: u32 = 0;
        var slab_prot_n: u32 = 0;
        var slab_spec_n: u32 = 0;
        var slab_stale_n: u32 = 0;
        var slab_sealed_n: u32 = 0;
        var slab_owner_n: u32 = 0;
        var slab_layer_prot_n: [max_layers]u32 = @splat(0);
        for (self.slabs) |*s| {
            if (s.in_hash) in_hash_flag += 1;
            if (s.in_owner) slab_owner_n += 1;
            if ((s.state != .free and !s.stale) != s.in_owner) return error.OwnerLinkMismatch;
            if (s.state == .free) free_n += 1;
            if (s.state == .free and (s.in_hash or s.tier != .none or s.in_dirty or s.stale or s.hit_count != 0 or s.prefetched or s.sealed or s.speculative)) return error.FreeSlabLinked;
            if (s.state == .pinned_tail and s.tier != .none) return error.TailInTier;
            if (s.in_dirty and !s.dirty) return error.DirtyListMismatch;
            if (s.stale) {
                slab_stale_n += 1;
                if (s.tier != .probation or s.in_hash or s.in_dirty or s.dirty or s.sealed or s.speculative) return error.StaleSlabInvariant;
            }
            if (s.sealed) {
                slab_sealed_n += 1;
                if (s.tier != .probation) return error.SealedTierInvariant;
            }
            if (s.speculative != (s.tier == .spec_quarantine)) return error.SpecFlagMismatch;
            switch (s.tier) {
                .none => {},
                .spec_quarantine => slab_spec_n += 1,
                .probation => slab_prob_n += 1,
                .protected => {
                    slab_prot_n += 1;
                    slab_layer_prot_n[s.key.layer.raw()] += 1;
                },
            }
        }
        if (hashed != in_hash_flag) return error.HashCountMismatch;
        if (slab_stale_n != self.stale_n) return error.StaleCountMismatch;
        if (slab_sealed_n != self.sealed_n) return error.SealedCountMismatch;
        for (0..max_layers) |l| {
            if (slab_layer_prot_n[l] != self.layer_prot_n[l]) return error.LayerProtCountMismatch;
        }
        var walk_owner_n: u32 = 0;
        for (self.owners, 0..) |o, oi| {
            var olast: u32 = nil;
            var ocur = o.head;
            while (ocur != nil) : (ocur = self.slabs[ocur].onext) {
                const os = &self.slabs[ocur];
                if (!os.in_owner or os.oprev != olast) return error.OwnerBackLink;
                if (ownerIdx(os.key) != oi) return error.OwnerListKey;
                if (os.key.page_id.raw() >= o.hi) return error.OwnerHiBound;
                olast = ocur;
                walk_owner_n += 1;
            }
        }
        if (walk_owner_n != slab_owner_n) return error.OwnerCountMismatch;
        var walk: u32 = 0;
        var cur = self.free_head;
        while (cur != nil) : (cur = self.slabs[cur].next) {
            if (self.slabs[cur].state != .free) return error.FreeListNotFree;
            walk += 1;
        }
        // A stale slab found by the evictor is retyped free without touching the free list, so it is counted as
        // free only once it is linked: the free list holds exactly the slabs that were `freeSlab`ed.
        if (walk > free_n) return error.FreeListTooLong;
        if (walk != self.free_n) return error.FreeCountMismatch;
        var dn: u32 = 0;
        var dcur = self.dirty_head;
        while (dcur != nil) : (dcur = self.slabs[dcur].dnext) dn += 1;
        if (dn != self.dirty_n) return error.DirtyCountMismatch;
        var walk_prob_n: u32 = 0;
        var cursor_seen = (self.prob_cursor == nil);
        cur = self.prob_head;
        var last: u32 = nil;
        while (cur != nil) : (cur = self.slabs[cur].next) {
            if (self.slabs[cur].prev != last) return error.ProbBackLink;
            if (self.slabs[cur].tier != .probation) return error.ProbTierFlag;
            if (cur == self.prob_cursor) cursor_seen = true;
            last = cur;
            walk_prob_n += 1;
        }
        if (last != self.prob_tail) return error.ProbTail;
        if (walk_prob_n != self.prob_n or walk_prob_n != slab_prob_n) return error.ProbCountMismatch;
        if (!cursor_seen) return error.ProbCursorDangling;
        var walk_prot_n: u32 = 0;
        cur = self.prot_head;
        last = nil;
        while (cur != nil) : (cur = self.slabs[cur].next) {
            if (self.slabs[cur].prev != last) return error.ProtBackLink;
            if (self.slabs[cur].tier != .protected) return error.ProtTierFlag;
            if (self.slabs[cur].stale) return error.ProtStale;
            last = cur;
            walk_prot_n += 1;
        }
        if (last != self.prot_tail) return error.ProtTail;
        if (walk_prot_n != self.prot_n or walk_prot_n != slab_prot_n) return error.ProtCountMismatch;
        var walk_spec_n: u32 = 0;
        cur = self.spec_head;
        last = nil;
        while (cur != nil) : (cur = self.slabs[cur].next) {
            if (self.slabs[cur].prev != last) return error.SpecBackLink;
            if (self.slabs[cur].tier != .spec_quarantine or !self.slabs[cur].speculative) return error.SpecTierFlag;
            if (self.slabs[cur].stale) return error.SpecStale;
            last = cur;
            walk_spec_n += 1;
        }
        if (last != self.spec_tail) return error.SpecTail;
        if (walk_spec_n != self.spec_n or walk_spec_n != slab_spec_n) return error.SpecCountMismatch;
    }
};

// ------------------------------------------------------------------------ tests

const testing = std.testing;

fn pk(slot: u8, layer: u8, gen: u32, page: u32) PageKey {
    return .fromRaw(slot, layer, gen, page);
}

fn fill(p: *Pool, id: SlabId, byte: u8) void {
    @memset(p.slabBytes(id), byte);
}

test "pool: one flat 4096-aligned buffer, slabs index it, minRequiredSlabs matches the plan" {
    var p = try Pool.init(testing.allocator, .{ .n_slabs = 8 });
    defer p.deinit();
    try testing.expect(@intFromPtr(p.backing.ptr) % 4096 == 0);
    try testing.expectEqual(@as(usize, 8 * 16384), p.backing.len);
    try testing.expectEqual(@intFromPtr(p.backing.ptr) + 3 * 16384, @intFromPtr(p.slabBytes(SlabId.fromInt(3)).ptr));
    const g: types.PageGeometry = .{ .offloaded_layers = 4, .pinned_tail_slabs_per_layer = 3, .max_unique_pages_per_window = 10, .max_pinned_windows = 2 };
    try testing.expectEqual(@as(u64, 2 * 4 * 3 + 2 * 10 * 2 + 5), Pool.minRequiredSlabs(g, 2, 5));
    try expectError(error.InvalidGeometry, Pool.init(testing.allocator, .{ .n_slabs = 0 }));
    try expectError(error.InvalidGeometry, Pool.init(testing.allocator, .{ .n_slabs = 4, .page_bytes = 5000 }));
}

test "pool: exact LRU evicts the least recently used unpinned resident page" {
    var p = try Pool.init(testing.allocator, .{ .n_slabs = 4 });
    defer p.deinit();
    var ids: [4]SlabId = undefined;
    for (0..4) |i| {
        const a = try p.acquire(pk(0, 0, 1, @intCast(i)));
        try testing.expect(!a.hit);
        try testing.expect(a.evicted == null);
        fill(&p, a.slab, @intCast(i + 1));
        p.fillDone(a.slab);
        p.unpinSlab(a.slab);
        ids[i] = a.slab;
    }
    // Recency now (old -> new): 0 1 2 3. Touch 0 and 1: 2 3 0 1.
    for ([_]u32{ 0, 1 }) |pg| {
        const s = p.lookupPin(pk(0, 0, 1, pg)).?;
        p.unpinSlab(s);
    }
    const a = try p.acquire(pk(0, 0, 1, 10));
    try testing.expectEqual(pk(0, 0, 1, 2).page_id, a.evicted.?.page_id);
    try testing.expectEqual(ids[2], a.slab);
    p.fillDone(a.slab);
    p.unpinSlab(a.slab);
    const b = try p.acquire(pk(0, 0, 1, 11));
    try testing.expectEqual(PageId.fromInt(3), b.evicted.?.page_id);
    p.fillDone(b.slab);
    p.unpinSlab(b.slab);
    try testing.expect(p.lookupPin(pk(0, 0, 1, 2)) == null);
    try testing.expect(p.lookupPin(pk(0, 0, 1, 3)) == null);
    try p.verify();
    try testing.expectEqual(@as(u64, 2), p.countersSnapshot().evictions);
}

test "pool: pinned, filling, soft-pinned and dirty slabs are never evicted; exhaustion is an error" {
    var p = try Pool.init(testing.allocator, .{ .n_slabs = 4 });
    defer p.deinit();
    const a = try p.acquire(pk(0, 0, 1, 0)); // stays pinned
    const b = try p.acquire(pk(0, 0, 1, 1)); // stays filling + pinned
    p.fillDone(a.slab);
    const c = try p.acquire(pk(0, 0, 1, 2));
    p.fillDone(c.slab);
    p.unpinSlab(c.slab);
    p.setSoftPin(c.slab, true);
    try testing.expectEqual(State.soft_pinned, p.stateOf(c.slab));
    const t = try p.allocTail(pk(0, 0, 1, 3));
    try expectError(error.PoolExhausted, p.acquire(pk(0, 0, 1, 99)));
    // Releasing the soft pin and the pin makes room, in LRU order.
    p.setSoftPin(c.slab, false);
    const d = try p.acquire(pk(0, 0, 1, 50));
    try testing.expectEqual(PageId.fromInt(2), d.evicted.?.page_id);
    p.fillDone(d.slab);
    p.unpinSlab(d.slab);
    // A sealed (dirty) tail cannot be evicted until flushed.
    p.sealTail(t);
    p.unpinSlab(a.slab);
    p.fillDone(b.slab);
    p.unpinSlab(b.slab);
    try testing.expectEqual(@as(u32, 1), p.census().dirty);
    // Four slabs: a(0), b(1) unpinned resident, d(50), t(3 dirty). Evict 0, 1, 50 only.
    var evicted_pages: [3]u32 = undefined;
    for (&evicted_pages, 0..) |*e, i| {
        const x = try p.acquire(pk(0, 0, 1, @intCast(100 + i)));
        e.* = x.evicted.?.page_id.raw();
        p.fillDone(x.slab);
        p.unpinSlab(x.slab);
    }
    try testing.expect(std.mem.indexOfScalar(u32, &evicted_pages, 3) == null);
    try p.verify();
}

test "pool: unpinSlab is lock-free and safe from other threads while the pool mutex is held elsewhere" {
    var p = try Pool.init(testing.allocator, .{ .n_slabs = 16 });
    defer p.deinit();
    var ids: [8]SlabId = undefined;
    for (&ids, 0..) |*id, i| {
        const a = try p.acquire(pk(1, 2, 3, @intCast(i)));
        p.fillDone(a.slab);
        // Extra pins: 4 per slab, 5 total.
        for (0..4) |_| _ = (try p.acquire(pk(1, 2, 3, @intCast(i))));
        id.* = a.slab;
    }
    const Unpinner = struct {
        fn run(pool: *Pool, slabs: []const SlabId) void {
            for (slabs) |s| for (0..5) |_| pool.unpinSlab(s);
        }
    };
    // Hold the mutex for the whole unpin: lock-free unpin must still finish.
    p.lock();
    var ts: [2]std.Thread = undefined;
    ts[0] = try std.Thread.spawn(.{}, Unpinner.run, .{ &p, ids[0..4] });
    ts[1] = try std.Thread.spawn(.{}, Unpinner.run, .{ &p, ids[4..8] });
    for (ts) |t| t.join();
    p.unlock();
    for (ids) |id| try testing.expectEqual(@as(u16, 0), p.pinCount(id));
    try p.verify();
}

test "pool: req_gen invalidation hides old pages and reuses their slabs; other requests are untouched" {
    var p = try Pool.init(testing.allocator, .{ .n_slabs = 8 });
    defer p.deinit();
    for (0..4) |i| {
        const a = try p.acquire(pk(0, 1, 7, @intCast(i)));
        p.fillDone(a.slab);
        p.unpinSlab(a.slab);
        const b = try p.acquire(pk(1, 1, 5, @intCast(i)));
        p.fillDone(b.slab);
        p.unpinSlab(b.slab);
    }
    try testing.expectEqual(@as(u32, 4), p.invalidateRequest(0, 7));
    for (0..4) |i| {
        try testing.expect(p.lookupPin(pk(0, 1, 7, @intCast(i))) == null);
        const s = p.lookupPin(pk(1, 1, 5, @intCast(i))).?;
        p.unpinSlab(s);
    }
    // Same slot, new generation: same page ids are fresh misses.
    const a = try p.acquire(pk(0, 1, 8, 0));
    try testing.expect(!a.hit and a.evicted == null);
    try testing.expectEqual(@as(u32, 3), p.census().free);
    p.fillDone(a.slab);
    p.unpinSlab(a.slab);
    try p.verify();
}

test "pool: invalidateFromPage keeps lower pages and tail frames, stales pinned pages until unpinned" {
    var p = try Pool.init(testing.allocator, .{ .n_slabs = 8 });
    defer p.deinit();
    var pinned: SlabId = undefined;
    for (0..5) |i| {
        const a = try p.acquire(pk(2, 3, 1, @intCast(i)));
        p.fillDone(a.slab);
        if (i == 4) pinned = a.slab else p.unpinSlab(a.slab);
    }
    const tail = try p.allocTail(pk(2, 3, 1, 5));
    try testing.expectEqual(@as(u32, 3), p.invalidateFromPage(2, 1, 2));
    // Pages 0 and 1 stay; 2,3 freed; 4 pinned -> stale; the tail frame survives.
    for ([_]u32{ 0, 1 }) |pg| p.unpinSlab(p.lookupPin(pk(2, 3, 1, pg)).?);
    try testing.expect(p.lookupPin(pk(2, 3, 1, 2)) == null);
    try testing.expect(p.lookupPin(pk(2, 3, 1, 4)) == null);
    try testing.expect(p.isStale(pinned));
    try testing.expectEqual(State.pinned_tail, p.stateOf(tail));
    p.retagTail(tail, pk(2, 3, 1, 2));
    try testing.expectEqual(tail, p.lookupPin(pk(2, 3, 1, 2)).?);
    p.unpinSlab(tail);
    // The stale slab becomes the next victim once unpinned, ahead of the live pages 0 and 1.
    p.unpinSlab(pinned);
    try testing.expectEqual(@as(u32, 1), p.census().stale);
    var n: u32 = 0;
    while (p.census().free > 0) : (n += 1) {
        const a = try p.acquire(pk(3, 0, 1, n));
        p.fillDone(a.slab);
        p.unpinSlab(a.slab);
    }
    const next = try p.acquire(pk(3, 0, 1, 1000));
    try testing.expect(next.evicted == null);
    try testing.expectEqual(pinned, next.slab);
    p.fillDone(next.slab);
    p.unpinSlab(next.slab);
    for ([_]u32{ 0, 1 }) |pg| p.unpinSlab(p.lookupPin(pk(2, 3, 1, pg)).?);
    try p.verify();
}

test "pool: tail frame lifecycle - seal makes a dirty page, flush marks clean and makes it evictable" {
    var p = try Pool.init(testing.allocator, .{ .n_slabs = 3 });
    defer p.deinit();
    const t0 = try p.allocTail(pk(0, 0, 1, 0));
    fill(&p, t0, 0xAB);
    p.sealTail(t0);
    try testing.expectEqual(@as(u32, 1), p.dirtyCount());
    var out: [4]SlabId = undefined;
    const n = p.takeDirty(&out);
    try testing.expectEqual(@as(usize, 1), n);
    try testing.expectEqual(t0, out[0]);
    try testing.expectEqual(@as(u32, 1), p.dirtyCount()); // mid-write: still owed to the SSD
    try testing.expectEqual(@as(u32, 0), p.dirty_n); // but off the queue
    // Failed write: requeued, still dirty, still unevictable.
    try testing.expect(!p.finishFlush(t0, false));
    try testing.expectEqual(@as(u32, 1), p.dirtyCount());
    _ = p.takeDirty(&out);
    try testing.expect(p.finishFlush(t0, true));
    try testing.expectEqual(@as(u32, 0), p.census().dirty);
    try testing.expectEqual(@as(u32, 0), p.dirtyCount());
    // Fill the other two slabs, then t0 is the LRU victim.
    for (1..3) |i| {
        const a = try p.acquire(pk(0, 0, 1, @intCast(i)));
        p.fillDone(a.slab);
        p.unpinSlab(a.slab);
    }
    const a = try p.acquire(pk(0, 0, 1, 9));
    try testing.expectEqual(PageId.fromInt(0), a.evicted.?.page_id);
    p.fillDone(a.slab);
    p.unpinSlab(a.slab);
    try p.verify();
}

test "pool: an invalidation during a flush reports the page invalid and never marks it clean-resident" {
    var p = try Pool.init(testing.allocator, .{ .n_slabs = 3 });
    defer p.deinit();
    const t = try p.allocTail(pk(4, 0, 9, 0));
    p.sealTail(t);
    var out: [1]SlabId = undefined;
    try testing.expectEqual(@as(usize, 1), p.takeDirty(&out));
    try testing.expectEqual(@as(u32, 1), p.invalidateRequest(4, 9));
    try testing.expect(p.isStale(t));
    try testing.expect(!p.finishFlush(t, true));
    // The stale slab has no pins left, so all three slabs are claimable.
    for (0..3) |i| {
        const x = try p.acquire(pk(0, 0, 1, @intCast(i)));
        p.fillDone(x.slab);
        p.unpinSlab(x.slab);
    }
    try testing.expectEqual(@as(u32, 0), p.census().free);
    try p.verify();
}

test "pool: fillFailed frees the slab and a waiter keeps theirs stale" {
    var p = try Pool.init(testing.allocator, .{ .n_slabs = 2 });
    defer p.deinit();
    const a = try p.acquire(pk(0, 0, 1, 0));
    p.fillFailed(a.slab);
    try testing.expectEqual(@as(u32, 2), p.census().free);
    const b = try p.acquire(pk(0, 0, 1, 0));
    const w = try p.acquire(pk(0, 0, 1, 0)); // a second caller waits on the same fill
    try testing.expect(w.hit and w.filling);
    p.fillFailed(b.slab);
    try testing.expect(p.lookupPin(pk(0, 0, 1, 0)) == null);
    p.unpinSlab(w.slab);
    try p.verify();
}

test "pool: host-owned backing is billed in types.slab_bytes and released on deinit" {
    const before = types.slab_bytes.load(.monotonic);
    var p = try Pool.init(testing.allocator, .{ .n_slabs = 3 });
    try testing.expectEqual(before + 3 * 16384, types.slab_bytes.load(.monotonic));
    p.deinit();
    try testing.expectEqual(before, types.slab_bytes.load(.monotonic));
}

test "pool: external backing is used in place and not freed by deinit" {
    const mem = try testing.allocator.alignedAlloc(u8, .fromByteUnits(4096), 4 * 8192);
    defer testing.allocator.free(mem);
    var p = try Pool.initExternal(testing.allocator, mem, 8192);
    defer p.deinit();
    try testing.expectEqual(@as(u32, 4), p.n_slabs);
    const a = try p.acquire(pk(0, 0, 1, 0));
    @memset(p.slabBytes(a.slab), 0x5A);
    try testing.expectEqual(@as(u8, 0x5A), mem[@as(usize, a.slab.raw()) * 8192]);
    p.fillDone(a.slab);
    p.unpinSlab(a.slab);
}

test "pool: randomized acquire/invalidate/unpin stress agrees with a reference model and keeps invariants" {
    var p = try Pool.init(testing.allocator, .{ .n_slabs = 48 });
    defer p.deinit();
    var prng = std.Random.DefaultPrng.init(0x4b56);
    const rnd = prng.random();
    var model = std.AutoHashMap(u64, u8).init(testing.allocator); // page -> pattern byte
    defer model.deinit();
    var held: std.ArrayList(SlabId) = .empty;
    defer held.deinit(testing.allocator);
    for (0..20000) |step| {
        const page = rnd.uintLessThan(u32, 200);
        const k = pk(0, @intCast(page % 3), 1, page);
        switch (rnd.uintLessThan(u8, 10)) {
            0...6 => {
                const a = p.acquire(k) catch |e| {
                    try testing.expectEqual(error.PoolExhausted, e);
                    // Free the held pins and go on.
                    for (held.items) |s| p.unpinSlab(s);
                    held.clearRetainingCapacity();
                    continue;
                };
                const pattern: u8 = @truncate(page *% 31 +% 7);
                if (a.hit) {
                    if (!a.filling) try testing.expectEqual(pattern, p.slabBytes(a.slab)[0]);
                } else {
                    @memset(p.slabBytes(a.slab), pattern);
                    p.fillDone(a.slab);
                }
                if (rnd.boolean() or held.items.len > 20) p.unpinSlab(a.slab) else try held.append(testing.allocator, a.slab);
            },
            7 => {
                if (held.items.len > 0) p.unpinSlab(held.pop().?);
            },
            8 => {
                const n = p.invalidateFromPage(0, 1, rnd.uintLessThan(u32, 200));
                _ = n;
                // Pages that were invalidated while we hold a pin stay stale-but-valid bytes: nothing to check.
            },
            else => {},
        }
        if (step % 500 == 0) try p.verify();
    }
    for (held.items) |s| p.unpinSlab(s);
    try p.verify();
}

test "pool: cyclic working set W=110 over N=100 avoids Belady thrashing (>= 85% hit rate)" {
    var p = try Pool.init(testing.allocator, .{ .n_slabs = 100, .page_bytes = 4096 });
    defer p.deinit();
    const w: u32 = 110;
    const rounds: u32 = 20;
    var steady_hits: u64 = 0;
    var steady_total: u64 = 0;
    for (0..rounds) |r| {
        for (0..w) |pg| {
            const a = try p.acquire(pk(0, @intCast(pg % 11), 1, @intCast(pg)));
            if (!a.hit) p.fillDone(a.slab);
            p.unpinSlab(a.slab);
            if (r >= 2) {
                steady_total += 1;
                if (a.hit) steady_hits += 1;
            }
        }
        try p.verify();
    }
    const pct = steady_hits * 100 / steady_total;
    try testing.expect(pct >= 85);
}

test "pool: cyclic 11-layer W=6820 over N=6553 achieves >= 85% hit rate (single-page and batched 2-window pinned)" {
    // Part 1: 11-layer sparse decode working-set / pool ratio (W = 6,820, N = 6,553) single-page cycling.
    {
        var p = try Pool.init(testing.allocator, .{ .n_slabs = 6553, .page_bytes = 4096 });
        defer p.deinit();
        const layers: u32 = 11;
        const per_layer: u32 = 620; // 11 * 620 = 6,820
        var steady_hits: u64 = 0;
        var steady_total: u64 = 0;
        for (0..6) |r| {
            for (0..layers) |l| {
                for (0..per_layer) |pg| {
                    const a = try p.acquire(pk(0, @intCast(l), 1, @intCast(pg)));
                    if (!a.hit) p.fillDone(a.slab);
                    p.unpinSlab(a.slab);
                    if (r >= 2) {
                        steady_total += 1;
                        if (a.hit) steady_hits += 1;
                    }
                }
            }
        }
        try p.verify();
        const pct = steady_hits * 100 / steady_total;
        try testing.expect(pct >= 85);
    }
    // Part 2: batched multi-layer decode pattern (620 pages pinned per layer, 2 overlapping GPU windows).
    {
        var p = try Pool.init(testing.allocator, .{ .n_slabs = 6553, .page_bytes = 4096 });
        defer p.deinit();
        const layers: u32 = 11;
        const per_layer: u32 = 620;
        var win_buf: [2][per_layer]SlabId = undefined;
        var win_live = [2]bool{ false, false };
        var win_idx: usize = 0;
        var steady_hits: u64 = 0;
        var steady_total: u64 = 0;
        for (0..6) |r| {
            for (0..layers) |l| {
                if (win_live[win_idx]) {
                    for (win_buf[win_idx]) |s| p.unpinSlab(s);
                    win_live[win_idx] = false;
                }
                for (0..per_layer) |pg| {
                    const a = try p.acquire(pk(0, @intCast(l), 1, @intCast(pg)));
                    if (!a.hit) p.fillDone(a.slab);
                    win_buf[win_idx][pg] = a.slab;
                    if (r >= 2) {
                        steady_total += 1;
                        if (a.hit) steady_hits += 1;
                    }
                }
                win_live[win_idx] = true;
                win_idx ^= 1;
            }
        }
        for (0..2) |w| {
            if (win_live[w]) for (win_buf[w]) |s| p.unpinSlab(s);
        }
        try p.verify();
        const pct = steady_hits * 100 / steady_total;
        try testing.expect(pct >= 85);
    }
}

test "pool: working-set shift adapts cleanly via incremental clock-hand aging" {
    var p = try Pool.init(testing.allocator, .{ .n_slabs = 100, .page_bytes = 4096 });
    defer p.deinit();
    // Phase 1: heat up W_old = 110 pages for 10 rounds so protected + probation are full of hot W_old pages.
    for (0..10) |_| {
        for (0..110) |pg| {
            const a = try p.acquire(pk(0, 0, 1, @intCast(pg)));
            if (!a.hit) p.fillDone(a.slab);
            p.unpinSlab(a.slab);
        }
    }
    // Phase 2: shift completely to disjoint W_new = 95 pages (fits in N = 100).
    var late_hits: u64 = 0;
    var late_total: u64 = 0;
    for (0..25) |r| {
        for (1000..1095) |pg| {
            const a = try p.acquire(pk(0, 0, 1, @intCast(pg)));
            if (!a.hit) p.fillDone(a.slab);
            p.unpinSlab(a.slab);
            if (r >= 15) {
                late_total += 1;
                if (a.hit) late_hits += 1;
            }
        }
    }
    try p.verify();
    try testing.expect(late_hits * 100 / late_total >= 95);
}

test "pool: P1 acquirePrefetch evicts probation oldest-first without touching protected or same-layer micro-batches" {
    var p = try Pool.init(testing.allocator, .{ .n_slabs = 64, .page_bytes = 4096 });
    defer p.deinit();
    // Fill protected tier with 32 hot pages (prot_cap = 32 for n_slabs = 64).
    for (0..32) |pg| {
        const a = try p.acquire(pk(0, 0, 1, @intCast(pg)));
        p.fillDone(a.slab);
        p.unpinSlab(a.slab);
        const h = p.lookupPin(pk(0, 0, 1, @intCast(pg))).?;
        p.unpinSlab(h);
    }
    try testing.expectEqual(@as(u32, 32), p.prot_n);
    // Fill remaining 32 probation slots with cold pages.
    for (100..132) |pg| {
        const a = try p.acquire(pk(0, 1, 1, @intCast(pg)));
        p.fillDone(a.slab);
        p.unpinSlab(a.slab);
    }
    // Two consecutive P1 micro-batches of 16 speculative pages each for layer 2 (32 total) evict
    // probation slabs without touching protected or the first micro-batch.
    for (0..2) |batch| {
        var held_pf: [16]SlabId = undefined;
        for (0..16) |i| {
            const pg: u32 = @intCast(500 + batch * 16 + i);
            const a = try p.acquirePrefetch(pk(0, 2, 1, pg));
            try testing.expect(!a.hit);
            p.fillDone(a.slab);
            held_pf[i] = a.slab;
        }
        for (held_pf) |s| p.unpinSlab(s);
    }
    // A 3rd P1 micro-batch for the SAME layer 2 refuses (never self-cannibalizes layer 2 or evicts protected!).
    try expectError(error.PoolExhausted, p.acquirePrefetch(pk(0, 2, 1, 999)));
    // All 32 protected hot pages and all 32 layer-2 prefetched pages remain 100% resident.
    for (0..32) |pg| {
        const s = p.lookupPin(pk(0, 0, 1, @intCast(pg))) orelse return error.ProtectedEvictedByPrefetch;
        p.unpinSlab(s);
    }
    for (500..532) |pg| {
        try testing.expect(p.isResident(pk(0, 2, 1, @intCast(pg))));
    }
    // P1 for a DIFFERENT layer (layer 3) CAN recycle an older-layer (layer 2) unconsumed prefetched slab.
    const recycled = try p.acquirePrefetch(pk(0, 3, 1, 777));
    try testing.expect(!recycled.hit);
    try testing.expectEqual(LayerOrd.fromInt(2), recycled.evicted.?.layer);
    p.fillDone(recycled.slab);
    p.unpinSlab(recycled.slab);
    try p.verify();
}

test "pool: prefill sealTail residue transitions immediately to >= 85% cyclic decode hit rate" {
    var p = try Pool.init(testing.allocator, .{ .n_slabs = 100, .page_bytes = 4096 });
    defer p.deinit();
    // Simulate a long prefill (300 sealed & flushed pages across 10 layers) filling probation with unread sealed pages.
    var dirty_buf: [32]SlabId = undefined;
    for (0..30) |pg| {
        for (0..10) |l| {
            const t = try p.allocTail(pk(0, @intCast(l), 1, @intCast(pg)));
            p.sealTail(t);
        }
        while (true) {
            const n = p.takeDirty(&dirty_buf);
            if (n == 0) break;
            for (dirty_buf[0..n]) |id| _ = p.finishFlush(id, true);
        }
    }
    try testing.expectEqual(@as(u32, 100), p.sealed_n);
    // Decode accesses 110 pages (11 per layer) in cycles: Round 0 evicts unread sealed pages,
    // so Round 1+ hits >= 85% immediately instead of thrashing against sealed prefill residue.
    var r1_hits: u64 = 0;
    var steady_hits: u64 = 0;
    var steady_total: u64 = 0;
    for (0..6) |r| {
        for (0..10) |l| {
            for (0..11) |pg| {
                const a = try p.acquire(pk(0, @intCast(l), 1, @intCast(pg)));
                if (!a.hit) p.fillDone(a.slab);
                p.unpinSlab(a.slab);
                if (r == 1 and a.hit) r1_hits += 1;
                if (r >= 1) {
                    steady_total += 1;
                    if (a.hit) steady_hits += 1;
                }
            }
        }
        try p.verify();
    }
    try testing.expectEqual(@as(u32, 0), p.sealed_n);
    try testing.expect(r1_hits * 100 / 110 >= 85);
    try testing.expect(steady_hits * 100 / steady_total >= 85);
}

test "pool: acquireNoPromote keeps prefill pages in probation; demoteAllToProbation resets protected" {
    var p = try Pool.init(testing.allocator, .{ .n_slabs = 64, .page_bytes = 4096 });
    defer p.deinit();
    // Multi-chunk prefill accesses pages 0..31 repeatedly without promoting into protected.
    for (0..4) |_| {
        for (0..32) |pg| {
            const a = try p.acquireNoPromote(pk(0, 0, 1, @intCast(pg)));
            if (!a.hit) p.fillDone(a.slab);
            p.unpinSlab(a.slab);
        }
    }
    try testing.expectEqual(@as(u32, 0), p.prot_n);
    try testing.expectEqual(@as(u32, 32), p.sealed_n);
    // Normal decode accesses promote into protected, and demoteAllToProbation clears protected cleanly.
    for (0..16) |pg| {
        const a = try p.acquire(pk(0, 0, 1, @intCast(pg)));
        try testing.expect(a.hit);
        p.unpinSlab(a.slab);
    }
    try testing.expectEqual(@as(u32, 16), p.prot_n);
    p.demoteAllToProbation();
    try testing.expectEqual(@as(u32, 0), p.prot_n);
    try p.verify();
}

test "pool: 16K non-promoted prefill -> 7000-page decode on N=13107 achieves >= 98% hit rate from Round 2" {
    var p = try Pool.init(testing.allocator, .{ .n_slabs = 13107, .page_bytes = 4096 });
    defer p.deinit();
    // Simulate a 16K-context multi-chunk prefill: 15,000 pages across 11 layers sealed + flushed,
    // plus non-promoting prefill reads over earlier chunks (protected stays empty).
    var dirty_buf: [64]SlabId = undefined;
    const prefill_per_layer: u32 = 1364; // 11 * 1364 = 15,004 pages
    for (0..prefill_per_layer) |pg| {
        for (0..11) |l| {
            const t = try p.allocTail(pk(0, @intCast(l), 1, @intCast(pg)));
            p.sealTail(t);
        }
        while (true) {
            const n = p.takeDirty(&dirty_buf);
            if (n == 0) break;
            for (dirty_buf[0..n]) |id| _ = p.finishFlush(id, true);
        }
    }
    // Multi-chunk prefill reads over early evicted pages (~4,000 misses via acquireNoPromote, matching real
    // 16K multi-chunk prefill) must neither promote into protected nor latch `scan_mode = true`.
    for (0..364) |pg| {
        for (0..11) |l| {
            const a = try p.acquireNoPromote(pk(0, @intCast(l), 1, @intCast(pg)));
            if (!a.hit) p.fillDone(a.slab);
            p.unpinSlab(a.slab);
        }
    }
    try testing.expectEqual(@as(u32, 0), p.prot_n);
    try testing.expect(!p.scan_mode);
    // Decode accesses a 7,007-page working set (11 layers x 637 pages, including early evicted pages 0..300
    // and tail pages 1027..1363) with 2-window concurrent pinning across 6 rounds.
    const per_layer: u32 = 637; // 11 * 637 = 7,007 pages
    var win_buf: [2][per_layer]SlabId = undefined;
    var win_live = [2]bool{ false, false };
    var win_idx: usize = 0;
    var r2_plus_hits: u64 = 0;
    var r2_plus_total: u64 = 0;
    for (0..6) |r| {
        for (0..11) |l| {
            if (win_live[win_idx]) {
                for (win_buf[win_idx]) |s| p.unpinSlab(s);
                win_live[win_idx] = false;
            }
            for (0..per_layer) |i| {
                const pg: u32 = if (i < 300) @intCast(i) else @intCast(1027 + (i - 300));
                const a = try p.acquire(pk(0, @intCast(l), 1, pg));
                if (!a.hit) p.fillDone(a.slab);
                win_buf[win_idx][i] = a.slab;
                if (r >= 1) {
                    r2_plus_total += 1;
                    if (a.hit) r2_plus_hits += 1;
                }
            }
            win_live[win_idx] = true;
            win_idx ^= 1;
        }
        if (r == 0) try testing.expect(!p.scan_mode);
    }
    for (0..2) |w| if (win_live[w]) for (win_buf[w]) |s| p.unpinSlab(s);
    try p.verify();
    try testing.expect(!p.scan_mode);
    try testing.expect(r2_plus_hits * 100 / r2_plus_total >= 98);
}

test "pool: promoteResidentBatch promotes only resident pages up to prot_cap and census reports tier state" {
    var p = try Pool.init(testing.allocator, .{ .n_slabs = 64, .page_bytes = 4096 });
    defer p.deinit();
    for (0..40) |pg| {
        const a = try p.acquireNoPromote(pk(0, 0, 1, @intCast(pg)));
        p.fillDone(a.slab);
        p.unpinSlab(a.slab);
    }
    const before = p.census();
    try testing.expectEqual(@as(u32, 0), before.prot_n);
    try testing.expectEqual(@as(u32, 40), before.prob_n);
    try testing.expectEqual(@as(u32, 32), before.prot_cap);
    try testing.expect(!before.scan_mode);
    // Ask to promote 10 resident pages + 2 absent pages (999, 1000).
    const req = [_]u32{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 999, 1000 };
    try testing.expectEqual(@as(u32, 10), p.promoteResidentBatch(0, 1, 0, &req));
    const after = p.census();
    try testing.expectEqual(@as(u32, 10), after.prot_n);
    try testing.expectEqual(@as(u32, 30), after.prob_n);
    try testing.expectEqual(@as(u32, 30), p.sealed_n);
    try p.verify();
}

test "pool: owner lists scope rollbacks to one layer, skip untouched ranges in O(1), and stay consistent" {
    var p = try Pool.init(testing.allocator, .{ .n_slabs = 256, .page_bytes = 4096 });
    defer p.deinit();
    for (0..3) |layer| {
        for (0..40) |pg| {
            const a = try p.acquire(pk(0, @intCast(layer), 1, @intCast(pg)));
            p.fillDone(a.slab);
            p.unpinSlab(a.slab);
        }
    }
    // A second request slot shares layer 1.
    for (0..10) |pg| {
        const a = try p.acquire(pk(1, 1, 1, @intCast(pg)));
        p.fillDone(a.slab);
        p.unpinSlab(a.slab);
    }
    try p.verify();
    // Pages at or above 20 of layer 1 only: 20 pages dropped, layers 0 and 2 and slot 1 untouched.
    try testing.expectEqual(@as(u32, 20), p.invalidateFromPageLayer(0, 1, 1, 20));
    for (0..40) |pg| {
        try testing.expectEqual(pg < 20, p.isResident(pk(0, 1, 1, @intCast(pg))));
        try testing.expect(p.isResident(pk(0, 0, 1, @intCast(pg))));
        try testing.expect(p.isResident(pk(0, 2, 1, @intCast(pg))));
    }
    for (0..10) |pg| try testing.expect(p.isResident(pk(1, 1, 1, @intCast(pg))));
    // Nothing sits at or above the bound: O(1) no-op that touches no slab.
    try testing.expectEqual(@as(u32, 0), p.invalidateFromPageLayer(0, 1, 1, 20));
    try testing.expectEqual(@as(u32, 0), p.invalidateFromPageLayer(0, 1, 2, 40));
    // A different generation matches nothing.
    try testing.expectEqual(@as(u32, 0), p.invalidateFromPageLayer(0, 9, 0, 0));
    // Whole-slot invalidation walks the 256 layer lists and spares the other slot.
    try testing.expectEqual(@as(u32, 20 + 40 + 40), p.invalidateFromPage(0, 1, 0));
    for (0..10) |pg| try testing.expect(p.isResident(pk(1, 1, 1, @intCast(pg))));
    try testing.expectEqual(@as(u32, 10), p.invalidateRequest(1, 1));
    try testing.expectEqual(@as(u32, 256), p.census().free);
    try p.verify();
}

test "pool: residentBatch matches isResident without touching tier state" {
    var p = try Pool.init(testing.allocator, .{ .n_slabs = 128, .page_bytes = 4096 });
    defer p.deinit();
    for (0..64) |pg| {
        if (pg % 3 == 0) continue;
        const a = try p.acquire(pk(2, 4, 7, @intCast(pg)));
        p.fillDone(a.slab);
        p.unpinSlab(a.slab);
    }
    // A page still being filled is not resident.
    const f = try p.acquire(pk(2, 4, 7, 100));
    var pages: [70]u32 = undefined;
    for (&pages, 0..) |*v, i| v.* = @intCast(if (i >= 64) i + 36 else i);
    var out: [70]bool = undefined;
    const before = p.census();
    const n = p.residentBatch(2, 7, 4, &pages, &out);
    var want: u32 = 0;
    for (pages, out) |pg, got| {
        const expect = pg < 64 and pg % 3 != 0;
        try testing.expectEqual(expect, got);
        if (expect) want += 1;
    }
    try testing.expectEqual(want, n);
    const after = p.census();
    try testing.expectEqual(before.prot_n, after.prot_n);
    try testing.expectEqual(before.prob_n, after.prob_n);
    p.fillDone(f.slab);
    p.unpinSlab(f.slab);
    try p.verify();
}

test "pool: true SLRU adapts to 16K prefill -> 7K working set A -> 7K new working set B on N=13107 in <= 3 rounds (>= 98%)" {
    var p = try Pool.init(testing.allocator, .{ .n_slabs = 13107, .page_bytes = 4096 });
    defer p.deinit();
    // Phase 0: 16K non-promoted prefill (15,004 sealed pages across 11 layers).
    var dirty_buf: [64]SlabId = undefined;
    for (0..1364) |pg| {
        for (0..11) |l| {
            const t = try p.allocTail(pk(0, @intCast(l), 1, @intCast(pg)));
            p.sealTail(t);
        }
        while (true) {
            const n = p.takeDirty(&dirty_buf);
            if (n == 0) break;
            for (dirty_buf[0..n]) |id| _ = p.finishFlush(id, true);
        }
    }
    // Phase 1: 7,000-page working set A heats up to hit_count = 4 in protected (plus 4,141 more earlier
    // pages to saturate protected 100% full at 11,141 slabs, then shifts to 7,000-page working set B).
    for (0..4) |_| {
        for (0..7000) |i| {
            const a = try p.acquire(pk(0, @intCast(i % 11), 1, @intCast(20000 + i)));
            if (!a.hit) p.fillDone(a.slab);
            p.unpinSlab(a.slab);
        }
    }
    try testing.expectEqual(@as(u32, 7000), p.prot_n);
    // Phase 2: shift completely to disjoint 7,000-page working set B on N=13,107 (requires demoting
    // stale A pages out of protected since 7,000 + 7,000 = 14,000 > prot_cap = 11,141).
    var r2_hits: u64 = 0;
    const w_b: u32 = 7000;
    for (0..3) |r| {
        for (0..w_b) |i| {
            const pg: u32 = 50000 + @as(u32, @intCast(i));
            const a = try p.acquire(pk(0, @intCast(i % 11), 1, pg));
            if (!a.hit) p.fillDone(a.slab);
            p.unpinSlab(a.slab);
            if (r == 2 and a.hit) r2_hits += 1;
        }
    }
    try p.verify();
    try testing.expect(r2_hits * 100 / w_b >= 98);
}

test "pool: MTP spec_quarantine evicts ahead of committed probation and promotes on committed confirmation" {
    var p = try Pool.init(testing.allocator, .{ .n_slabs = 16, .page_bytes = 4096 });
    defer p.deinit();
    // Fill 12 committed probation slabs (0..11) and 4 speculative-draft slabs (100..103).
    for (0..12) |pg| {
        const a = try p.acquire(pk(0, 0, 1, @intCast(pg)));
        p.fillDone(a.slab);
        p.unpinSlab(a.slab);
    }
    for (100..104) |pg| {
        const a = try p.acquireSpeculative(pk(0, 0, 1, @intCast(pg)));
        try testing.expect(!a.hit);
        p.fillDone(a.slab);
        p.unpinSlab(a.slab);
    }
    try testing.expectEqual(@as(u32, 4), p.census().spec_n);
    try testing.expectEqual(@as(u32, 0), p.census().prot_n);
    // Repeated speculative hits NEVER promote either committed probation or quarantined slabs into protected.
    for ([_]u32{ 0, 1, 100, 101 }) |pg| {
        const h = try p.acquireSpeculative(pk(0, 0, 1, pg));
        try testing.expect(h.hit);
        p.unpinSlab(h.slab);
    }
    try testing.expectEqual(@as(u32, 0), p.census().prot_n);
    try testing.expectEqual(@as(u32, 4), p.census().spec_n);
    // Confirm draft page 103 via a committed demand hit: clears speculative and promotes to protected!
    const confirmed = try p.acquire(pk(0, 0, 1, 103));
    try testing.expect(confirmed.hit);
    p.unpinSlab(confirmed.slab);
    try testing.expectEqual(@as(u32, 3), p.census().spec_n);
    try testing.expectEqual(@as(u32, 1), p.census().prot_n);
    // Next 3 misses MUST evict the remaining quarantined draft slabs (100, 101, 102 FIFO) ahead of committed 0..11!
    for ([_]u32{ 100, 101, 102 }, 0..) |want_evict, i| {
        const a = try p.acquire(pk(0, 0, 1, @intCast(200 + i)));
        try testing.expectEqual(PageId.fromInt(want_evict), a.evicted.?.page_id);
        p.fillDone(a.slab);
        p.unpinSlab(a.slab);
    }
    try testing.expectEqual(@as(u32, 0), p.census().spec_n);
    // Every committed probation page 0..11 and confirmed page 103 survived untouched.
    for (0..12) |pg| try testing.expect(p.isResident(pk(0, 0, 1, @intCast(pg))));
    try testing.expect(p.isResident(pk(0, 0, 1, 103)));
    try p.verify();
}

test "pool: per-layer protected fairness cap prevents one hot layer from starving peer layers" {
    // 1000 slabs, 10 offloaded layers -> prot_cap = 850, layer_prot_cap = max(85 + 21, 64) = 106.
    var p = try Pool.init(testing.allocator, .{ .n_slabs = 1000, .page_bytes = 4096, .offloaded_layers = 10 });
    defer p.deinit();
    try testing.expectEqual(@as(u32, 106), p.layer_prot_cap);
    // Hammer layer 9 with 300 distinct pages (2 touches each) trying to monopolize `protected`.
    for (0..2) |_| {
        for (0..300) |pg| {
            const a = try p.acquire(pk(0, 9, 1, @intCast(pg)));
            if (!a.hit) p.fillDone(a.slab);
            p.unpinSlab(a.slab);
        }
    }
    // Layer 9 MUST stay capped at <= 106 protected slabs instead of claiming all 300!
    try testing.expect(p.layer_prot_n[9] <= p.layer_prot_cap);
    // Now layers 0..8 each heat 80 pages (720 total): all 9 peer layers fit cleanly alongside layer 9.
    for (0..2) |_| {
        for (0..9) |l| {
            for (0..80) |pg| {
                const a = try p.acquire(pk(0, @intCast(l), 1, @intCast(pg)));
                if (!a.hit) p.fillDone(a.slab);
                p.unpinSlab(a.slab);
            }
        }
    }
    for (0..9) |l| try testing.expectEqual(@as(u32, 80), p.layer_prot_n[l]);
    try testing.expect(p.layer_prot_n[9] <= p.layer_prot_cap);
    try p.verify();
}

test "pool: invalidatePage drops only target page and preserves dirty neighbors and tails" {
    var p = try Pool.init(testing.allocator, .{ .n_slabs = 16, .page_bytes = 4096 });
    defer p.deinit();

    // Seed sealed dirty pages 0, 1, 2 on (slot=0, layer=0, gen=1) and page 1 on layer 1.
    for (0..3) |pg| {
        const s = try p.allocTail(pk(0, 0, 1, @intCast(pg)));
        p.sealTail(s);
    }
    const other_layer = try p.allocTail(pk(0, 1, 1, 1));
    p.sealTail(other_layer);
    // Keep a pinned tail at page 3 on layer 0.
    const pinned_tail = try p.allocTail(pk(0, 0, 1, 3));
    defer p.releaseTail(pinned_tail);

    // Wrong gen drops nothing.
    try testing.expectEqual(@as(u32, 0), p.invalidatePage(0, 99, 0, 1));
    // Target page 1 on layer 0 drops only page 1; pages 0, 2 (dirty), tail 3, and layer 1 page 1 survive.
    try testing.expectEqual(@as(u32, 1), p.invalidatePage(0, 1, 0, 1));
    try testing.expect(p.isResident(pk(0, 0, 1, 0)));
    try testing.expect(!p.isResident(pk(0, 0, 1, 1)));
    try testing.expect(p.isResident(pk(0, 0, 1, 2)));
    try testing.expect(p.isResident(pk(0, 0, 1, 3)));
    try testing.expect(p.isResident(pk(0, 1, 1, 1)));
    try testing.expectEqual(@as(u32, 3), p.dirtyCount());
    // Pinned tail is never dropped by invalidatePage.
    try testing.expectEqual(@as(u32, 0), p.invalidatePage(0, 1, 0, 3));
    try testing.expect(p.isResident(pk(0, 0, 1, 3)));
    try p.verify();
}

test "pool: allocTail and retagTail never leave duplicate keys in the hash table" {
    var p = try Pool.init(testing.allocator, .{ .n_slabs = 8, .page_bytes = 4096 });
    defer p.deinit();

    const k0 = pk(0, 0, 1, 7);
    const k1 = pk(0, 0, 1, 8);
    const countKey = struct {
        fn run(pool: *Pool, key: PageKey) usize {
            var n: usize = 0;
            for (pool.table) |e| {
                if (e != nil and pool.slabs[e].key.eql(key)) n += 1;
            }
            return n;
        }
    }.run;

    const a = try p.allocTail(k0);
    const b = try p.allocTail(k0);
    try testing.expectEqual(@as(usize, 1), countKey(&p, k0));
    try testing.expectEqual(b, p.lookupPin(k0).?);
    p.unpinSlab(b);
    p.releaseTail(b);
    p.releaseTail(a);
    try testing.expectEqual(@as(usize, 0), countKey(&p, k0));
    try p.verify();

    const c = try p.allocTail(k0);
    const d = try p.allocTail(k1);
    p.retagTail(d, k0);
    try testing.expectEqual(@as(usize, 1), countKey(&p, k0));
    try testing.expectEqual(@as(usize, 0), countKey(&p, k1));
    try testing.expectEqual(d, p.lookupPin(k0).?);
    // Sealing a tail detached by retagTail must drop it rather than enqueue stale dirty bytes.
    p.sealTail(c);
    var dirty: [4]SlabId = undefined;
    try testing.expectEqual(@as(usize, 0), p.takeDirty(&dirty));
    p.unpinSlab(d);
    p.releaseTail(d);
    try p.verify();

    // Same when the detached tail still carries an extra window pin: turn stale, not dirty.
    const e = try p.allocTail(k0);
    const ep = p.lookupPin(k0).?;
    const f = try p.allocTail(k0);
    p.sealTail(e);
    try testing.expectEqual(@as(usize, 0), p.takeDirty(&dirty));
    try testing.expect(p.isStale(ep));
    p.unpinSlab(ep);
    p.releaseTail(f);
    try p.verify();

    // Retagging a tail to its own current key stays uniquely hashed and linked.
    const g = try p.allocTail(k1);
    p.retagTail(g, k1);
    try testing.expectEqual(@as(usize, 1), countKey(&p, k1));
    try testing.expectEqual(g, p.lookupPin(k1).?);
    p.unpinSlab(g);
    p.releaseTail(g);
    try p.verify();
}
