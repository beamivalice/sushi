//! Unified small-row SSD table offload primitives (`EngramStore`):
//! - Scan-resistant 8-way `RowCache` with a 2-hit Bloom/doorkeeper admission filter (fills cold `EMPTY`
//!   slots immediately on 1st sighting and gates full-set evictions on 2nd sighting, with 50%-fill aging reset)
//!   and optional zero-allocation scale omission (`sl == 0`) when scales are RAM-resident.
//! - Ref-counted `ScaleBuf` for RAM-resident scale sidecars safe across quarantined/detached workers.
//! - Shared exact-count `ReadPool` / `PoolCore` (`part_cv.signal` + `wake_budget`, zero busy-spin, lazy worker
//!   spawn, quarantine recovery, batched `InFlightDiag`, and uniform `SUSHI_ENGRAM_THREADS` concurrency cap).
//! - Smooth headroom-gated host memory planning (`HostPlan`, `1M -> 4M -> 8M -> 16M` rows/table + resident
//!   scales + `SUSHI_ENGRAM_CACHE_ROWS` / `SUSHI_ENGRAM_RESIDENT_SCALES` / `SUSHI_ENGRAM_NOCACHE` controls).
//!
//! Strictly MLX-free and architecture-agnostic so host billing, table loaders, and every model family
//! share one implementation.
const std = @import("std");
const builtin = @import("builtin");
const status = @import("status.zig");

pub const EngramStore = @This();

/// The most Engram modules a model carries, the longest n-gram and the most hash heads an n-gram size takes.
pub const max_modules = 4;
pub const max_ngram = 8;
pub const max_heads = 16;
pub const MAX_COLS = (max_ngram - 1) * max_heads;

/// A model's Engram modules: the layer each sits at, the id its hash multipliers are drawn with, its table's rows, and
/// the hash's shape.
pub const Geometry = struct {
    n: u32 = 0,
    layers: [max_modules]u32 = @splat(0),
    /// The multipliers of module i are numpy `default_rng(seed + 10007 * hash_ids[i])` draws.
    hash_ids: [max_modules]u32 = @splat(0),
    seed: u32 = 0,
    rows: [max_modules]u64 = @splat(0),
    max_ngram: u32 = 0,
    vocab_size: u64 = 0,
    heads: u32 = 0,
    head_dim: u32 = 0,
    pad_id: u32 = 0,
    compressed_vocab: u32 = 0,

    pub fn cols(self: Geometry) u32 {
        return (self.max_ngram - 1) * self.heads;
    }

    pub fn layerAt(self: Geometry, layer: usize) ?usize {
        for (self.layers[0..self.n], 0..) |l, i| if (l == layer) return i;
        return null;
    }
};

/// Ref-counted host buffer holding an Engram table's full `[rows, sdim]` e8m0 scales in RAM so
/// quarantined/detached prefetch workers can safely outlive `Table.close()` without UAF.
pub const ScaleBuf = struct {
    gpa: std.mem.Allocator,
    refs: std.atomic.Value(u32) = .init(1),
    data: []u8,

    pub fn create(gpa: std.mem.Allocator, len: usize) !*ScaleBuf {
        const self = try gpa.create(ScaleBuf);
        errdefer gpa.destroy(self);
        const data = try gpa.alloc(u8, len);
        self.* = .{ .gpa = gpa, .data = data };
        return self;
    }

    pub fn retain(self: *ScaleBuf) void {
        const prev = self.refs.fetchAdd(1, .monotonic);
        std.debug.assert(prev > 0);
    }

    pub fn release(self: *ScaleBuf) void {
        if (self.refs.fetchSub(1, .acq_rel) == 1) {
            const gpa = self.gpa;
            gpa.free(self.data);
            gpa.destroy(self);
        }
    }
};

/// Baseline rows each table's cache holds when RAM headroom is tight.
pub const cache_rows: u64 = 1 << 20;
/// Expanded rows each table's cache holds when RAM headroom is moderate (`4M` rows/table).
pub const expanded_cache_rows: u64 = 4 << 20;
/// Large-tier rows each table's cache holds when RAM headroom is 36–47 GiB (`8M` rows/table ≈ `4.4 GB` total without `RowCache.s`).
pub const large_cache_rows: u64 = 8 << 20;
/// Max-tier rows each table's cache holds on 256/512 GiB class Macs (`16M` rows/table ≈ `8.9 GB` total without `RowCache.s`).
pub const max_cache_rows: u64 = 16 << 20;
/// Conservative full-model resident floor used when billing Engram host memory from machine RAM alone (`200 GiB`),
/// ensuring 48–192 GiB Macs keep the baseline `1M` RowCache + disk scales while 256/512 GiB Macs enable upgrades.
pub const assumed_model_bill_bytes: u64 = 200 << 30;
/// Minimum RAM headroom above the model bill required to expand `RowCache` from `1M` to `4M` rows/table.
pub const expanded_cache_min_headroom: u64 = 12 << 30;
/// Minimum RAM headroom above the model bill required to keep full `e8m0` scale tables resident in RAM.
pub const resident_scales_min_headroom: u64 = 24 << 30;
/// Minimum RAM headroom above the model bill required to expand `RowCache` to `8M` rows/table (e.g. `--memory-budget-gb 240`: 40 GiB headroom).
pub const large_cache_min_headroom: u64 = 36 << 30;
/// Minimum RAM headroom above the model bill required to expand `RowCache` to `16M` rows/table (256 GiB Macs: 56 GiB headroom; 512 GiB: 312 GiB).
pub const max_cache_min_headroom: u64 = 48 << 30;

/// Optional A/B environment overrides (`SUSHI_ENGRAM_RESIDENT_SCALES=0|1`, `SUSHI_ENGRAM_CACHE_ROWS=<n>[K|M]`,
/// `SUSHI_ENGRAM_NOCACHE=0|1`).
pub const EnvOverrides = struct {
    resident_scales: ?bool = null,
    cache_rows: ?u64 = null,
    nocache: ?bool = null,
};

/// Planned host memory for a model's Engram tables (RowCaches + optional RAM-resident e8m0 scale tables).
pub const HostPlan = struct {
    cache_rows_per_table: u64 = cache_rows,
    resident_scales: bool = false,
    row_cache_bytes: u64 = 0,
    scale_bytes: u64 = 0,

    pub fn totalBytes(self: HostPlan) u64 {
        return self.row_cache_bytes +| self.scale_bytes;
    }

    /// Scale bytes stored inside each `RowCache` entry (`0` when scales are RAM-resident so `RowCache.s` is omitted).
    pub fn cacheSdim(self: HostPlan, head_dim: u32) u32 {
        return if (self.resident_scales) 0 else head_dim / 32;
    }
};

/// Total host bytes of all e8m0 scale tables across `e`'s modules (0 for tables without scales).
pub fn scaleBytes(e: Geometry) u64 {
    const sdim: u64 = e.head_dim / 32;
    if (sdim == 0) return 0;
    var total: u64 = 0;
    for (e.rows[0..e.n]) |rows| total +|= rows *| sdim;
    return total;
}

pub fn parseEnvBool(raw: []const u8) ?bool {
    if (std.ascii.eqlIgnoreCase(raw, "1") or std.ascii.eqlIgnoreCase(raw, "true") or
        std.ascii.eqlIgnoreCase(raw, "on") or std.ascii.eqlIgnoreCase(raw, "yes")) return true;
    if (std.ascii.eqlIgnoreCase(raw, "0") or std.ascii.eqlIgnoreCase(raw, "false") or
        std.ascii.eqlIgnoreCase(raw, "off") or std.ascii.eqlIgnoreCase(raw, "no")) return false;
    return null;
}

pub fn parseEnvRows(raw: []const u8) ?u64 {
    if (raw.len == 0) return null;
    var mult: u64 = 1;
    var digits = raw;
    const last = raw[raw.len - 1];
    if (last == 'k' or last == 'K') {
        mult = 1 << 10;
        digits = raw[0 .. raw.len - 1];
    } else if (last == 'm' or last == 'M') {
        mult = 1 << 20;
        digits = raw[0 .. raw.len - 1];
    }
    if (digits.len == 0) return null;
    const base = std.fmt.parseInt(u64, digits, 10) catch return null;
    const rows = std.math.mul(u64, base, mult) catch return null;
    if (rows < RowCache.WAYS) return null;
    return rows;
}

pub fn envOverrides() EnvOverrides {
    var out: EnvOverrides = .{};
    if (std.c.getenv("SUSHI_ENGRAM_RESIDENT_SCALES")) |p| {
        out.resident_scales = parseEnvBool(std.mem.sliceTo(p, 0));
    }
    if (std.c.getenv("SUSHI_ENGRAM_CACHE_ROWS")) |p| {
        out.cache_rows = parseEnvRows(std.mem.sliceTo(p, 0));
    }
    if (std.c.getenv("SUSHI_ENGRAM_NOCACHE")) |p| {
        out.nocache = parseEnvBool(std.mem.sliceTo(p, 0));
    }
    if (comptime builtin.is_test) {
        if (cache_rows_override) |v| out.cache_rows = v;
        if (nocache_override) |v| out.nocache = v;
    }
    return out;
}

/// Estimated RAM headroom above a full Engram model's resident bill, derived from static total RAM so
/// pre-flight billing (`cacheBytes`) and post-load checks stay invariant across load phases.
pub fn defaultHeadroomBytes() u64 {
    return status.getTotalMemBytes() -| assumed_model_bill_bytes;
}

/// Estimated RAM headroom above a full Engram model's resident bill, honoring an optional `--memory-budget-gb` cap.
pub fn headroomBytesForBudget(total_mem: u64, budget_bytes: u64) u64 {
    const effective = if (budget_bytes == 0) total_mem else if (total_mem > 0) @min(total_mem, budget_bytes) else budget_bytes;
    return effective -| assumed_model_bill_bytes;
}

fn computeRowCacheBytes(e: Geometry, cap_rows: u64, resident_scales: bool) u64 {
    const sdim: u32 = if (resident_scales) 0 else e.head_dim / 32;
    var row_cache_bytes: u64 = 0;
    for (e.rows[0..e.n]) |rows| {
        row_cache_bytes +|= RowCache.bytesFor(@min(cap_rows, rows), e.head_dim, sdim);
    }
    return row_cache_bytes;
}

/// Pure headroom-gated host memory plan for `e` given `free_above_bill` bytes above the model bill and `env`.
/// Tables that fit entirely inside `RowCache` (`rows <= cache_rows`) never allocate a separate resident scale
/// buffer automatically (since `RowCache` already holds every row). When `resident_scales` is enabled,
/// `RowCache.s` is omitted (`sl = 0`), saving 64–256 MiB of duplicate scale RAM.
pub fn hostPlanWith(e: Geometry, free_above_bill: u64, env: EnvOverrides) HostPlan {
    if (e.n == 0) return .{};
    const sdim: u32 = e.head_dim / 32;
    const s_bytes = scaleBytes(e);
    var spills_base_cache = false;
    for (e.rows[0..e.n]) |rows| {
        if (rows > cache_rows) {
            spills_base_cache = true;
            break;
        }
    }
    const chosen_cache_rows: u64 = env.cache_rows orelse blk: {
        if (!spills_base_cache) break :blk cache_rows;
        if (free_above_bill >= max_cache_min_headroom) break :blk max_cache_rows;
        if (free_above_bill >= large_cache_min_headroom) break :blk large_cache_rows;
        if (free_above_bill >= expanded_cache_min_headroom) break :blk expanded_cache_rows;
        break :blk cache_rows;
    };

    var spills_chosen_cache = false;
    for (e.rows[0..e.n]) |rows| {
        if (rows > chosen_cache_rows) {
            spills_chosen_cache = true;
            break;
        }
    }
    const resident_scales: bool = if (sdim == 0 or s_bytes == 0)
        false
    else if (env.resident_scales) |forced|
        forced
    else
        spills_chosen_cache and free_above_bill >= resident_scales_min_headroom and
            free_above_bill >= s_bytes +| expanded_cache_min_headroom;

    return .{
        .cache_rows_per_table = chosen_cache_rows,
        .resident_scales = resident_scales,
        .row_cache_bytes = computeRowCacheBytes(e, chosen_cache_rows, resident_scales),
        .scale_bytes = if (resident_scales) s_bytes else 0,
    };
}

/// Pure headroom-gated host memory plan for `e` using current environment overrides.
pub fn hostPlanForHeadroom(e: Geometry, free_above_bill: u64) HostPlan {
    return hostPlanWith(e, free_above_bill, envOverrides());
}

/// Host memory plan for `e` on this machine (`defaultHeadroomBytes` + env overrides).
pub fn hostPlan(e: Geometry) HostPlan {
    return hostPlanWith(e, defaultHeadroomBytes(), envOverrides());
}

fn nextLowerCacheRung(rows: u64) u64 {
    if (rows > large_cache_rows) return large_cache_rows;
    if (rows > expanded_cache_rows) return expanded_cache_rows;
    return cache_rows;
}

/// Load-time host plan: starts from `hostPlanWith` and smoothly downgrades unforced upgrades if
/// live free RAM (`live_avail`, 0 = unknown) is too tight, guaranteeing allocated bytes never exceed billed bytes.
pub fn hostPlanForLoadWith(e: Geometry, free_above_bill: u64, live_avail: u64, env: EnvOverrides) HostPlan {
    const billed = hostPlanWith(e, free_above_bill, env);
    var plan = billed;
    if (live_avail == 0) return plan;
    if (plan.resident_scales and env.resident_scales == null) {
        // Under moderate live RAM pressure, step RowCache down first to keep RAM-resident e8m0 scales
        // alive (scales eliminate 50% of all SSD IOPS / 2048x read amplification).
        if (env.cache_rows == null) {
            while (plan.cache_rows_per_table > cache_rows and
                live_avail < plan.scale_bytes +| plan.row_cache_bytes +| (12 << 30))
            {
                plan.cache_rows_per_table = nextLowerCacheRung(plan.cache_rows_per_table);
                plan.row_cache_bytes = computeRowCacheBytes(e, plan.cache_rows_per_table, true);
            }
        }
        if (live_avail < plan.scale_bytes +| plan.row_cache_bytes +| (12 << 30)) {
            plan.resident_scales = false;
            plan.scale_bytes = 0;
            if (env.cache_rows == null) plan.cache_rows_per_table = billed.cache_rows_per_table;
            plan.row_cache_bytes = computeRowCacheBytes(e, plan.cache_rows_per_table, false);
        }
    }
    if (plan.cache_rows_per_table > cache_rows and env.cache_rows == null) {
        while (plan.cache_rows_per_table > cache_rows and
            (live_avail < plan.scale_bytes +| plan.row_cache_bytes +| (8 << 30) or
                plan.totalBytes() > billed.totalBytes()))
        {
            plan.cache_rows_per_table = nextLowerCacheRung(plan.cache_rows_per_table);
            plan.row_cache_bytes = computeRowCacheBytes(e, plan.cache_rows_per_table, plan.resident_scales);
        }
    }
    return plan;
}

pub fn hostPlanForLoad(e: Geometry, live_avail: u64) HostPlan {
    return hostPlanForLoadWith(e, defaultHeadroomBytes(), live_avail, envOverrides());
}

/// Host bytes the row caches (and optional RAM-resident e8m0 scale tables) of `e`'s tables hold,
/// which a load bills beside the trunk.
pub fn cacheBytes(e: Geometry) u64 {
    return hostPlan(e).totalBytes();
}

/// Scan-resistant rows held in RAM by row id: 8-way set-associative LRU with a compact 1-bit
/// 2-hit Bloom/doorkeeper admission filter.
///
/// Cold `EMPTY` slots are filled immediately on 1st sighting (zero cold-start / `1x` regression).
/// Once a set is full, a missed row must pass the doorkeeper (2nd sighting) before evicting the
/// set's LRU victim, preventing 8,192-tok prefill bursts of one-hit-wonder n-grams from flushing
/// hot decode rows. The doorkeeper resets cleanly when its fill ratio reaches 50%.
///
/// When `sl == 0` (scales are RAM-resident or absent), `s` is left empty (`&.{}`), saving RAM
/// and avoiding redundant per-hit/per-insert copies.
pub const RowCache = struct {
    pub const WAYS = 8;
    pub const EMPTY = std.math.maxInt(u32);
    pub const DOORKEEPER_MIN_BITS: u64 = 1024;
    pub const DOORKEEPER_MAX_BITS: u64 = 64 << 20;

    gpa: std.mem.Allocator,
    mu: std.Io.Mutex = .init,
    keys: []u32,
    ages: []u32,
    w: []u8,
    s: []u8,
    filter: []u64,
    filter_mask: u64,
    filter_bits_set: u64 = 0,
    filter_resets: u64 = 0,
    admit_rejects: u64 = 0,
    wl: u32,
    sl: u32,
    tick: u32 = 0,
    hits: u64 = 0,
    misses: u64 = 0,

    /// Power-of-two doorkeeper bit width scaled cleanly with `rows` (`4M–64M` bits = `0.5–8 MiB` for `1M–16M` rows).
    pub fn doorkeeperBitsFor(rows: u64) u64 {
        const n = rows / WAYS * WAYS;
        if (n == 0) return 0;
        const clamped = std.math.clamp(n *| 4, DOORKEEPER_MIN_BITS, DOORKEEPER_MAX_BITS);
        return std.math.ceilPowerOfTwo(u64, clamped) catch DOORKEEPER_MAX_BITS;
    }

    /// Host bytes held by the compact doorkeeper bitset for `rows`.
    pub fn doorkeeperBytesFor(rows: u64) u64 {
        return doorkeeperBitsFor(rows) / 8;
    }

    /// Host bytes a cache of `rows` rows holds for keys, ages, weight payload, optional scale payload,
    /// and the compact doorkeeper bitset.
    pub fn bytesFor(rows: u64, wl: u32, sl: u32) u64 {
        const n = rows / WAYS * WAYS;
        if (n == 0) return 0;
        return n *| (@as(u64, wl) + @as(u64, sl) + 8) +| doorkeeperBytesFor(n);
    }

    pub fn init(gpa: std.mem.Allocator, rows: u64, wl: u32, sl: u32) !RowCache {
        const n: usize = @intCast(rows / WAYS * WAYS);
        if (n == 0) return error.EngramRowCacheEmpty;
        const filter_bits = doorkeeperBitsFor(n);
        const filter_words: usize = @intCast(filter_bits / 64);
        var self: RowCache = .{
            .gpa = gpa,
            .keys = &.{},
            .ages = &.{},
            .w = &.{},
            .s = &.{},
            .filter = &.{},
            .filter_mask = filter_bits - 1,
            .wl = wl,
            .sl = sl,
        };
        errdefer self.deinit();
        self.keys = try gpa.alloc(u32, n);
        @memset(self.keys, EMPTY);
        self.ages = try gpa.alloc(u32, n);
        @memset(self.ages, 0);
        if (wl > 0) self.w = try gpa.alloc(u8, n * @as(usize, wl));
        if (sl > 0) self.s = try gpa.alloc(u8, n * @as(usize, sl));
        self.filter = try gpa.alloc(u64, filter_words);
        @memset(self.filter, 0);
        return self;
    }

    pub fn create(gpa: std.mem.Allocator, rows: u64, wl: u32, sl: u32) !*RowCache {
        const self = try gpa.create(RowCache);
        errdefer gpa.destroy(self);
        self.* = try init(gpa, rows, wl, sl);
        return self;
    }

    pub fn destroy(self: *RowCache) void {
        const gpa = self.gpa;
        self.deinit();
        gpa.destroy(self);
    }

    pub fn deinit(self: *RowCache) void {
        if (self.keys.len > 0) self.gpa.free(self.keys);
        if (self.ages.len > 0) self.gpa.free(self.ages);
        if (self.w.len > 0) self.gpa.free(self.w);
        if (self.s.len > 0) self.gpa.free(self.s);
        if (self.filter.len > 0) self.gpa.free(self.filter);
    }

    pub fn lock(self: *RowCache) void {
        self.mu.lockUncancelable(std.Io.Threaded.global_single_threaded.io());
    }

    pub fn unlock(self: *RowCache) void {
        self.mu.unlock(std.Io.Threaded.global_single_threaded.io());
    }

    fn set(self: *const RowCache, id: u32) usize {
        return (id % (self.keys.len / WAYS)) * WAYS;
    }

    fn find(self: *const RowCache, id: u32) ?usize {
        if (id == EMPTY) return null;
        const base = self.set(id);
        for (self.keys[base..][0..WAYS], base..) |k, slot| if (k == id) return slot;
        return null;
    }

    fn bump(self: *RowCache, slot: usize) void {
        self.tick +%= 1;
        self.ages[slot] = self.tick;
    }

    fn doorkeeperMix(id: u32) struct { b0: u64, b1: u64 } {
        var h: u64 = @as(u64, id) +% 0x9E37_79B9_7F4A_7C15;
        h = (h ^ (h >> 30)) *% 0xBF58_476D_1CE4_E5B9;
        h = (h ^ (h >> 27)) *% 0x94D0_49BB_1331_11EB;
        h = h ^ (h >> 31);
        const b0 = h;
        const b1 = (h >> 32) ^ (h *% 0x517C_C1B7_2722_0A95);
        return .{ .b0 = b0, .b1 = b1 };
    }

    /// Returns `true` if `id` was already sighted in the doorkeeper (allowing eviction on a full set).
    /// Otherwise records `id`'s 1st sighting, resets the filter once fill ratio crosses 50%, and returns `false`.
    fn doorkeeperTestAndSet(self: *RowCache, id: u32) bool {
        if (self.filter.len == 0) return true;
        const m = doorkeeperMix(id);
        const bit0 = m.b0 & self.filter_mask;
        const bit1 = m.b1 & self.filter_mask;
        const wi0: usize = @intCast(bit0 >> 6);
        const wi1: usize = @intCast(bit1 >> 6);
        const m0: u64 = @as(u64, 1) << @intCast(bit0 & 63);
        const m1: u64 = @as(u64, 1) << @intCast(bit1 & 63);
        if ((self.filter[wi0] & m0) != 0 and (self.filter[wi1] & m1) != 0) return true;
        if ((self.filter[wi0] & m0) == 0) {
            self.filter[wi0] |= m0;
            self.filter_bits_set += 1;
        }
        if ((self.filter[wi1] & m1) == 0) {
            self.filter[wi1] |= m1;
            self.filter_bits_set += 1;
        }
        const total_bits: u64 = @as(u64, self.filter.len) * 64;
        if (self.filter_bits_set * 2 >= total_bits) {
            @memset(self.filter, 0);
            self.filter_bits_set = 0;
            self.filter_resets += 1;
            self.filter[wi0] |= m0;
            self.filter_bits_set += 1;
            if ((self.filter[wi1] & m1) == 0) {
                self.filter[wi1] |= m1;
                self.filter_bits_set += 1;
            }
        }
        return false;
    }

    /// Lock-held check for whether every row id in `ids` is currently cached (no mutation or stat updates).
    pub fn hasAll(self: *RowCache, ids: []const u32) bool {
        self.lock();
        defer self.unlock();
        const parts = hostParts(ids.len);
        if (parts <= 1) {
            for (ids) |id| if (self.find(id) == null) return false;
            return true;
        }
        const Probe = struct {
            cache: *const RowCache,
            ids: []const u32,
            missed: std.atomic.Value(bool) = .init(false),
            fn run(p: *@This(), part: usize, nparts: usize) void {
                const lo = part * p.ids.len / nparts;
                const hi = (part + 1) * p.ids.len / nparts;
                for (p.ids[lo..hi]) |id| {
                    if (p.missed.load(.monotonic)) return;
                    if (p.cache.find(id) == null) return p.missed.store(true, .monotonic);
                }
            }
        };
        var probe: Probe = .{ .cache = self, .ids = ids };
        fanOut(parts, &probe, Probe.run);
        return !probe.missed.load(.monotonic);
    }

    /// Copies all rows of `ids` into `w` and `s` iff every id is resident in the cache; on any miss returns `false`
    /// with zero stat mutation so the caller can fall back to `Table.read` without double-counting.
    pub fn tryLookupAll(self: *RowCache, ids: []const u32, w: []u8, s: []u8) bool {
        return self.tryLookupAllWithScales(ids, w, s, null, 0);
    }

    /// Like `tryLookupAll`, sourcing scale bytes from `scales_ram` when `self.sl == 0` and `sdim > 0`.
    pub fn tryLookupAllWithScales(self: *RowCache, ids: []const u32, w: []u8, s: []u8, scales_ram: ?[]const u8, sdim: u32) bool {
        if (sdim > 0 and self.sl == 0 and scales_ram == null) return false;
        self.lock();
        defer self.unlock();
        const parts = hostParts(ids.len);
        if (parts <= 1) {
            for (ids) |id| {
                if (self.find(id) == null) return false;
                if (sdim > 0 and self.sl == 0) {
                    const need_end = (@as(u64, id) + 1) * @as(u64, sdim);
                    if (need_end > scales_ram.?.len) return false;
                }
            }
            for (ids, 0..) |id, i| {
                const slot = self.find(id).?;
                self.bump(slot);
                if (self.wl > 0) @memcpy(w[i * self.wl ..][0..self.wl], self.w[slot * self.wl ..][0..self.wl]);
                if (self.sl > 0) {
                    @memcpy(s[i * self.sl ..][0..self.sl], self.s[slot * self.sl ..][0..self.sl]);
                } else if (sdim > 0) {
                    @memcpy(s[i * sdim ..][0..sdim], scales_ram.?[@as(usize, id) * sdim ..][0..sdim]);
                }
            }
            self.hits += ids.len;
            return true;
        }
        const Probe = struct {
            cache: *const RowCache,
            ids: []const u32,
            scales_ram: ?[]const u8,
            sdim: u32,
            missed: std.atomic.Value(bool) = .init(false),
            fn run(p: *@This(), part: usize, nparts: usize) void {
                const lo = part * p.ids.len / nparts;
                const hi = (part + 1) * p.ids.len / nparts;
                for (p.ids[lo..hi]) |id| {
                    if (p.missed.load(.monotonic)) return;
                    if (p.cache.find(id) == null) return p.missed.store(true, .monotonic);
                    if (p.sdim > 0 and p.cache.sl == 0) {
                        const need_end = (@as(u64, id) + 1) * @as(u64, p.sdim);
                        if (need_end > p.scales_ram.?.len) return p.missed.store(true, .monotonic);
                    }
                }
            }
        };
        var probe: Probe = .{ .cache = self, .ids = ids, .scales_ram = scales_ram, .sdim = sdim };
        fanOut(parts, &probe, Probe.run);
        if (probe.missed.load(.monotonic)) return false;

        const base_tick = self.tick;
        const Copy = struct {
            cache: *RowCache,
            ids: []const u32,
            w: []u8,
            s: []u8,
            scales_ram: ?[]const u8,
            sdim: u32,
            base_tick: u32,
            fn run(c: *const @This(), part: usize, nparts: usize) void {
                const lo = part * c.ids.len / nparts;
                const hi = (part + 1) * c.ids.len / nparts;
                const wl = c.cache.wl;
                const sl = c.cache.sl;
                for (c.ids[lo..hi], lo..) |id, i| {
                    const slot = c.cache.find(id).?;
                    if (wl > 0) @memcpy(c.w[i * wl ..][0..wl], c.cache.w[slot * wl ..][0..wl]);
                    if (sl > 0) {
                        @memcpy(c.s[i * sl ..][0..sl], c.cache.s[slot * sl ..][0..sl]);
                    } else if (c.sdim > 0) {
                        @memcpy(c.s[i * c.sdim ..][0..c.sdim], c.scales_ram.?[@as(usize, id) * c.sdim ..][0..c.sdim]);
                    }
                }
                const nsets = c.cache.keys.len / WAYS;
                for (c.ids, 1..) |id, step| {
                    const si = id % nsets;
                    if (si % nparts != part) continue;
                    if (c.cache.find(id)) |slot| c.cache.ages[slot] = c.base_tick +% @as(u32, @truncate(step));
                }
            }
        };
        const copy: Copy = .{ .cache = self, .ids = ids, .w = w, .s = s, .scales_ram = scales_ram, .sdim = sdim, .base_tick = base_tick };
        fanOut(parts, &copy, Copy.run);
        self.tick = base_tick +% @as(u32, @truncate(ids.len));
        self.hits += ids.len;
        return true;
    }

    /// Copies each cached row of `ids` into its row of `w` and `s`; the positions of the others go to `missed`, whose
    /// count it returns.
    pub fn lookup(self: *RowCache, ids: []const u32, w: []u8, s: []u8, missed: []u32) usize {
        return self.lookupWithScales(ids, w, s, missed, null, 0);
    }

    /// Like `lookup`, sourcing scale bytes for hits from `scales_ram` when `self.sl == 0` and `sdim > 0`.
    pub fn lookupWithScales(self: *RowCache, ids: []const u32, w: []u8, s: []u8, missed: []u32, scales_ram: ?[]const u8, sdim: u32) usize {
        self.lock();
        defer self.unlock();
        var k: usize = 0;
        for (ids, 0..) |id, i| {
            const slot = self.find(id) orelse {
                missed[k] = @intCast(i);
                k += 1;
                continue;
            };
            if (sdim > 0 and self.sl == 0) {
                const ram = scales_ram orelse {
                    missed[k] = @intCast(i);
                    k += 1;
                    continue;
                };
                const need_end = (@as(u64, id) + 1) * @as(u64, sdim);
                if (need_end > ram.len) {
                    missed[k] = @intCast(i);
                    k += 1;
                    continue;
                }
                @memcpy(s[i * sdim ..][0..sdim], ram[@as(usize, id) * sdim ..][0..sdim]);
            } else if (self.sl > 0) {
                @memcpy(s[i * self.sl ..][0..self.sl], self.s[slot * self.sl ..][0..self.sl]);
            }
            self.bump(slot);
            if (self.wl > 0) @memcpy(w[i * self.wl ..][0..self.wl], self.w[slot * self.wl ..][0..self.wl]);
        }
        self.hits += ids.len - k;
        self.misses += k;
        return k;
    }

    fn insertPairLocked(self: *RowCache, id: u32, w_src: []const u8, s_src: []const u8) void {
        if (id == EMPTY or self.find(id) != null) return;
        const base = self.set(id);
        var empty_slot: ?usize = null;
        var victim = base;
        // Ages wrap with the tick: the oldest is the one furthest behind it.
        for (base..base + WAYS) |j| {
            if (self.keys[j] == EMPTY) {
                empty_slot = j;
                break;
            }
            if (self.tick -% self.ages[j] > self.tick -% self.ages[victim]) victim = j;
        }
        const slot = empty_slot orelse blk: {
            if (!self.doorkeeperTestAndSet(id)) {
                self.admit_rejects += 1;
                return;
            }
            break :blk victim;
        };
        self.keys[slot] = id;
        self.bump(slot);
        if (self.wl > 0) @memcpy(self.w[slot * self.wl ..][0..self.wl], w_src[0..self.wl]);
        if (self.sl > 0) @memcpy(self.s[slot * self.sl ..][0..self.sl], s_src[0..self.sl]);
    }

    /// Keeps the rows just read (positions `missed` of `ids`), filling cold `EMPTY` slots immediately on 1st sighting
    /// and gating evictions of full sets on the 2-hit doorkeeper. Partitions `EMPTY`-slot inserts across `hostParts`
    /// disjoint set stripes in parallel and finishes any full-set doorkeeper evictions serially under the lock.
    pub fn insert(self: *RowCache, ids: []const u32, missed: []const u32, w: []const u8, s: []const u8) void {
        self.lock();
        defer self.unlock();
        const parts = hostParts(missed.len);
        if (parts <= 1) {
            for (missed) |i| {
                const id = ids[i];
                const w_slice = if (self.wl > 0) w[i * self.wl ..][0..self.wl] else &.{};
                const s_slice = if (self.sl > 0) s[i * self.sl ..][0..self.sl] else &.{};
                self.insertPairLocked(id, w_slice, s_slice);
            }
            return;
        }
        const nsets = self.keys.len / WAYS;
        const base_tick = self.tick;
        const Par = struct {
            cache: *RowCache,
            ids: []const u32,
            missed: []const u32,
            w: []const u8,
            s: []const u8,
            nsets: usize,
            base_tick: u32,
            any_full: std.atomic.Value(bool) = .init(false),
            fn run(p: *@This(), part: usize, nparts: usize) void {
                const wl = p.cache.wl;
                const sl = p.cache.sl;
                var local_full = false;
                for (p.missed, 1..) |i, step| {
                    const id = p.ids[i];
                    if (id == EMPTY) continue;
                    const si = id % p.nsets;
                    if (si % nparts != part) continue;
                    const base = si * WAYS;
                    var empty_slot: ?usize = null;
                    var exists = false;
                    for (base..base + WAYS) |j| {
                        const k = p.cache.keys[j];
                        if (k == id) {
                            exists = true;
                            break;
                        }
                        if (k == EMPTY and empty_slot == null) empty_slot = j;
                    }
                    if (exists) continue;
                    if (empty_slot) |slot| {
                        p.cache.keys[slot] = id;
                        p.cache.ages[slot] = p.base_tick +% @as(u32, @truncate(step));
                        if (wl > 0) @memcpy(p.cache.w[slot * wl ..][0..wl], p.w[i * wl ..][0..wl]);
                        if (sl > 0) @memcpy(p.cache.s[slot * sl ..][0..sl], p.s[i * sl ..][0..sl]);
                    } else {
                        local_full = true;
                    }
                }
                if (local_full) p.any_full.store(true, .monotonic);
            }
        };
        var par: Par = .{ .cache = self, .ids = ids, .missed = missed, .w = w, .s = s, .nsets = nsets, .base_tick = base_tick };
        fanOut(parts, &par, Par.run);
        self.tick = base_tick +% @as(u32, @truncate(missed.len));
        if (par.any_full.load(.monotonic)) {
            for (missed) |i| {
                const id = ids[i];
                const w_slice = if (self.wl > 0) w[i * self.wl ..][0..self.wl] else &.{};
                const s_slice = if (self.sl > 0) s[i * self.sl ..][0..self.sl] else &.{};
                self.insertPairLocked(id, w_slice, s_slice);
            }
        }
    }

    /// Caller holds `mu`. Looks up a single raw-payload row (`sl == 0`), updating LRU age and hit/miss counters.
    pub fn lookupRawLocked(self: *RowCache, id: u32) ?[]const u8 {
        const slot = self.find(id) orelse {
            self.misses += 1;
            return null;
        };
        self.bump(slot);
        self.hits += 1;
        return self.w[slot * self.wl ..][0..self.wl];
    }

    /// Caller holds `mu`. Looks up a signed `i64` row id (bounds-checked against `[0, EMPTY)`).
    pub fn lookupI64Locked(self: *RowCache, row: i64) ?[]const u8 {
        if (row < 0 or row >= EMPTY) {
            self.misses += 1;
            return null;
        }
        return self.lookupRawLocked(@intCast(row));
    }

    /// Caller holds `mu`. Inserts a single raw-payload row with 2-hit doorkeeper scan resistance on full sets.
    /// Only valid on scale-free (`sl == 0`) caches.
    pub fn insertRawLocked(self: *RowCache, id: u32, raw: []const u8) void {
        if (self.sl != 0 or raw.len < self.wl) return;
        self.insertPairLocked(id, raw[0..self.wl], &.{});
    }

    /// Caller holds `mu`. Inserts a signed `i64` raw-payload row (ignoring negative / `>= EMPTY` ids).
    pub fn insertI64Locked(self: *RowCache, row: i64, raw: []const u8) void {
        if (row < 0 or row >= EMPTY) return;
        self.insertRawLocked(@intCast(row), raw);
    }

    /// Acquires `mu` and inserts a single signed `i64` raw-payload row.
    pub fn insertOneI64(self: *RowCache, row: i64, raw: []const u8) void {
        self.lock();
        defer self.unlock();
        self.insertI64Locked(row, raw);
    }

    /// Acquires `mu` once and inserts `rows.len` packed raw-payload rows (`raw` laid out with stride `stride >= self.wl`).
    /// Preserves exact 2-hit doorkeeper / 8-way LRU semantics while amortizing lock contention across concurrent workers.
    pub fn insertBatchI64(self: *RowCache, rows: []const i64, raw: []const u8, stride: usize) void {
        if (rows.len == 0 or self.sl != 0 or stride < self.wl) return;
        self.lock();
        defer self.unlock();
        for (rows, 0..) |row, idx| {
            const off = std.math.mul(usize, idx, stride) catch break;
            if (self.wl > raw.len or off > raw.len - self.wl) break;
            self.insertI64Locked(row, raw[off..][0..self.wl]);
        }
    }
};

/// Sets `first[i]` to the earliest position holding `ids[i]` and returns how many positions repeat an earlier one.
pub fn firstOccurrences(gpa: std.mem.Allocator, ids: []const u32, first: []u32) !usize {
    var seen: std.AutoHashMapUnmanaged(u32, u32) = .empty;
    defer seen.deinit(gpa);
    try seen.ensureTotalCapacity(gpa, @intCast(ids.len));
    var repeats: usize = 0;
    for (ids, first, 0..) |id, *f, i| {
        const slot = seen.getOrPutAssumeCapacity(id);
        if (slot.found_existing) repeats += 1 else slot.value_ptr.* = @intCast(i);
        f.* = slot.value_ptr.*;
    }
    return repeats;
}

/// Sorts index positions `pos` by ascending `ids[p]` so shard `pread`s stream in ascending file-offset order.
pub fn sortPositionsByRowId(ids: []const u32, pos: []u32) void {
    if (pos.len <= 1) return;
    const Ctx = struct {
        ids: []const u32,
        fn lessThan(ctx: @This(), a: u32, b: u32) bool {
            const ra = ctx.ids[a];
            const rb = ctx.ids[b];
            return if (ra != rb) ra < rb else a < b;
        }
    };
    std.mem.sortUnstable(u32, pos, Ctx{ .ids = ids }, Ctx.lessThan);
}

/// Default slow-read diagnostic heartbeat interval in `Prefetch.take`.
pub const default_heartbeat_ns: u64 = 5 * std.time.ns_per_s;
/// Default bounded wait deadline in `Prefetch.take` / `Prefetch.finish` before quarantining a wedged worker.
pub const default_timeout_ns: u64 = 30 * std.time.ns_per_s;

pub fn awakeNowNs(io: std.Io) u64 {
    const ns: i96 = std.Io.Timestamp.now(io, .awake).nanoseconds;
    return @intCast(@max(@as(i96, 0), ns));
}

pub fn elapsedSince(io: std.Io, start: std.Io.Timestamp) u64 {
    const ns: i96 = start.untilNow(io, .awake).nanoseconds;
    return @intCast(@max(@as(i96, 0), ns));
}

pub const DiagSnap = struct {
    layer: u32,
    offset: u64,
    len: u32,
    elapsed_ms: u64,
    in_flight: u32,
};

/// Relaxed-atomic in-flight `pread` metadata per worker slot (cache-line isolated; zero hot-path locks,
/// allocations, or shared atomic RMWs).
pub const InFlightDiag = struct {
    const Slot = struct {
        active: std.atomic.Value(bool) align(std.atomic.cache_line) = .init(false),
        layer: std.atomic.Value(u32) = .init(0),
        offset: std.atomic.Value(u64) = .init(0),
        len: std.atomic.Value(u32) = .init(0),
        start_ns: std.atomic.Value(u64) = .init(0),
    };

    slots: [PAR_THREADS_MAX]Slot = @splat(.{}),

    pub fn beginBatch(self: *InFlightDiag, slot_idx: usize, layer: usize) void {
        const slot = &self.slots[slot_idx % PAR_THREADS_MAX];
        const io = std.Io.Threaded.global_single_threaded.io();
        slot.layer.store(@intCast(layer), .monotonic);
        slot.offset.store(0, .monotonic);
        slot.len.store(0, .monotonic);
        slot.start_ns.store(awakeNowNs(io), .monotonic);
        slot.active.store(true, .release);
    }

    pub fn trackOp(self: *InFlightDiag, slot_idx: usize, off: u64, len: usize, refresh_clock: bool) void {
        const slot = &self.slots[slot_idx % PAR_THREADS_MAX];
        slot.offset.store(off, .monotonic);
        slot.len.store(@intCast(@min(len, std.math.maxInt(u32))), .monotonic);
        if (refresh_clock) {
            const io = std.Io.Threaded.global_single_threaded.io();
            slot.start_ns.store(awakeNowNs(io), .monotonic);
        }
    }

    pub fn end(self: *InFlightDiag, slot_idx: usize) void {
        self.slots[slot_idx % PAR_THREADS_MAX].active.store(false, .release);
    }

    pub fn snapshot(self: *const InFlightDiag, fallback_layer: usize, wait_elapsed_ns: u64, for_timeout: bool) DiagSnap {
        const io = std.Io.Threaded.global_single_threaded.io();
        const now_ns = awakeNowNs(io);
        var active_count: u32 = 0;
        var best: ?DiagSnap = null;
        var best_start: u64 = std.math.maxInt(u64);
        for (&self.slots) |*slot| {
            if (!slot.active.load(.acquire)) continue;
            active_count += 1;
            const s_start = slot.start_ns.load(.monotonic);
            const s_layer = slot.layer.load(.monotonic);
            const s_off = slot.offset.load(.monotonic);
            const s_len = slot.len.load(.monotonic);
            if (!slot.active.load(.acquire)) continue;
            if (s_start < best_start) {
                best_start = s_start;
                const age_ns = now_ns -| s_start;
                const report_ns = if (for_timeout) @max(age_ns, wait_elapsed_ns) else age_ns;
                best = .{
                    .layer = s_layer,
                    .offset = s_off,
                    .len = s_len,
                    .elapsed_ms = report_ns / std.time.ns_per_ms,
                    .in_flight = 0,
                };
            }
        }
        if (best) |*b| {
            b.in_flight = @max(active_count, 1);
            return b.*;
        }
        return .{
            .layer = @intCast(fallback_layer),
            .offset = 0,
            .len = 0,
            .elapsed_ms = wait_elapsed_ns / std.time.ns_per_ms,
            .in_flight = active_count,
        };
    }
};

/// Type-erased callback table for intrusive async prefetch jobs queued onto `PoolCore`.
pub const PrefetchVTable = struct {
    run_body: *const fn (node: *PrefetchNode, core: *PoolCore) void,
    retain: *const fn (node: *PrefetchNode) void,
    release: *const fn (node: *PrefetchNode) void,
    mark_ended: *const fn (node: *PrefetchNode) void,
    request_stop: *const fn (node: *PrefetchNode) void,
    is_ended: *const fn (node: *const PrefetchNode) bool,
};

/// Intrusive queue node embedded in `engram.Prefetch` so `PoolCore` stays decoupled and MLX-free.
pub const PrefetchNode = struct {
    vtable: *const PrefetchVTable,
    next: ?*PrefetchNode = null,
    pool: ?*ReadPool = null,
    core: ?*PoolCore = null,
};

/// Generic per-part worker callback for `PoolCore.runTasks` / `ReadPool.runTasks`.
pub const TaskFn = *const fn (ctx: *anyopaque, part_idx: usize, parts: usize, slot_idx: usize) bool;
pub const StopFn = *const fn (ctx: *anyopaque) bool;

/// Ref-counted worker group behind `ReadPool`. Swapped out on timeout so a Darwin kernel-blocked
/// `pread` can be quarantined without wedging callers, `Prefetch.finish`, or `ReadPool.destroy`.
/// Both the async prefetch thread and parallel part workers spawn lazily on first demand.
pub const PoolCore = struct {
    gpa: std.mem.Allocator,
    refs: std.atomic.Value(u32),
    quarantined: std.atomic.Value(bool) = .init(false),

    pf_mu: std.Io.Mutex = .init,
    pf_cv: std.Io.Condition = .init,
    pf_done_cv: std.Io.Condition = .init,
    pf_head: ?*PrefetchNode = null,
    pf_tail: ?*PrefetchNode = null,
    pf_stop: bool = false,
    pf_thread: ?std.Thread = null,

    part_mu: std.Io.Mutex = .init,
    part_cv: std.Io.Condition = .init,
    part_done_cv: std.Io.Condition = .init,
    batch: ?*PartBatch = null,
    batch_seq: u64 = 0,
    part_busy: bool = false,
    part_stop: bool = false,
    workers: [PAR_THREADS_MAX - 1]?std.Thread = @splat(null),
    n_workers: usize = 0,
    /// Tests: total worker entries into batches on this core (asserts exact-count wakeups).
    workers_entered_for_test: std.atomic.Value(u64) = .init(0),

    const PartBatch = struct {
        ctx: *anyopaque,
        run_part: TaskFn,
        is_stopped: ?StopFn = null,
        parts: usize,
        next_part: std.atomic.Value(usize),
        wake_budget: usize = 0,
        active_workers: usize = 0,
        failed: std.atomic.Value(bool) = .init(false),

        fn stopped(self: *const PartBatch) bool {
            return if (self.is_stopped) |f| f(self.ctx) else false;
        }
    };

    pub fn create(gpa: std.mem.Allocator) !*PoolCore {
        const self = try gpa.create(PoolCore);
        // 1 ref for `ReadPool`; `pf_thread` and part workers each retain their own ref when lazily spawned.
        self.* = .{ .gpa = gpa, .refs = .init(1) };
        return self;
    }

    pub fn retain(self: *PoolCore) void {
        const prev = self.refs.fetchAdd(1, .monotonic);
        std.debug.assert(prev > 0);
    }

    pub fn release(self: *PoolCore) void {
        if (self.refs.fetchSub(1, .acq_rel) == 1) {
            const gpa = self.gpa;
            const was_quarantined = self.quarantined.load(.acquire);
            gpa.destroy(self);
            if (comptime builtin.is_test) if (test_hooks.on_core_destroyed) |cb| cb(was_quarantined);
        }
    }

    /// Caller holds `self.pf_mu`. Marks every queued (not-yet-started) prefetch ended and detaches the list.
    fn drainQueueLocked(self: *PoolCore) ?*PrefetchNode {
        const head = self.pf_head;
        self.pf_head = null;
        self.pf_tail = null;
        var cur = head;
        while (cur) |node| : (cur = node.next) node.vtable.mark_ended(node);
        return head;
    }

    fn releaseDrained(head: ?*PrefetchNode) void {
        var cur = head;
        while (cur) |node| {
            const next = node.next;
            node.next = null;
            node.vtable.release(node);
            cur = next;
        }
    }

    pub fn shutdownAndJoin(self: *PoolCore) void {
        const io = std.Io.Threaded.global_single_threaded.io();
        var drained: ?*PrefetchNode = null;
        const pf_t: ?std.Thread = blk: {
            self.pf_mu.lockUncancelable(io);
            defer self.pf_mu.unlock(io);
            self.pf_stop = true;
            drained = self.drainQueueLocked();
            const t = self.pf_thread;
            self.pf_thread = null;
            self.pf_cv.broadcast(io);
            self.pf_done_cv.broadcast(io);
            break :blk t;
        };
        releaseDrained(drained);
        if (pf_t) |t| t.join();

        var to_join: [PAR_THREADS_MAX - 1]?std.Thread = @splat(null);
        const n: usize = blk: {
            self.part_mu.lockUncancelable(io);
            defer self.part_mu.unlock(io);
            self.part_stop = true;
            to_join = self.workers;
            self.workers = @splat(null);
            self.part_cv.broadcast(io);
            self.part_done_cv.broadcast(io);
            break :blk self.n_workers;
        };
        for (to_join[0..n]) |w| if (w) |t| t.join();
        self.release();
    }

    pub fn detachAndShutdown(self: *PoolCore) void {
        const io = std.Io.Threaded.global_single_threaded.io();
        self.quarantined.store(true, .release);
        var drained: ?*PrefetchNode = null;
        const pf_t: ?std.Thread = blk: {
            self.pf_mu.lockUncancelable(io);
            defer self.pf_mu.unlock(io);
            self.pf_stop = true;
            drained = self.drainQueueLocked();
            const t = self.pf_thread;
            self.pf_thread = null;
            self.pf_cv.broadcast(io);
            self.pf_done_cv.broadcast(io);
            break :blk t;
        };
        releaseDrained(drained);
        if (pf_t) |t| t.detach();

        var to_detach: [PAR_THREADS_MAX - 1]?std.Thread = @splat(null);
        const n: usize = blk: {
            self.part_mu.lockUncancelable(io);
            defer self.part_mu.unlock(io);
            self.part_stop = true;
            to_detach = self.workers;
            self.workers = @splat(null);
            self.part_cv.broadcast(io);
            self.part_done_cv.broadcast(io);
            break :blk self.n_workers;
        };
        for (to_detach[0..n]) |w| if (w) |t| t.detach();
        self.release();
    }

    /// Submits `node` to this core's async prefetch queue, lazily spawning `pf_thread` on first use.
    /// Returns `false` if `pf_thread` could not be spawned (caller falls back to standalone).
    pub fn submitPrefetch(self: *PoolCore, node: *PrefetchNode) bool {
        const io = std.Io.Threaded.global_single_threaded.io();
        self.pf_mu.lockUncancelable(io);
        if (self.pf_stop) {
            self.pf_mu.unlock(io);
            node.vtable.mark_ended(node);
            return true;
        }
        if (self.pf_thread == null) {
            self.retain();
            self.pf_thread = std.Thread.spawn(.{}, pfWorkerMain, .{self}) catch {
                self.pf_mu.unlock(io);
                self.release();
                return false;
            };
        }
        node.vtable.retain(node);
        self.retain();
        node.core = self;
        node.next = null;
        if (self.pf_tail) |t| t.next = node else self.pf_head = node;
        self.pf_tail = node;
        self.pf_cv.signal(io);
        self.pf_mu.unlock(io);
        return true;
    }

    /// Cancels `node` if still queued or waits up to `timeout_ns` for it to end. Returns `false` on timeout.
    pub fn cancelOrWaitPrefetch(self: *PoolCore, node: *PrefetchNode, timeout_ns: u64) bool {
        const io = std.Io.Threaded.global_single_threaded.io();
        node.vtable.request_stop(node);
        self.pf_mu.lockUncancelable(io);
        var prev: ?*PrefetchNode = null;
        var cur = self.pf_head;
        while (cur) |it| : ({
            prev = it;
            cur = it.next;
        }) {
            if (it == node) {
                if (prev) |p| p.next = it.next else self.pf_head = it.next;
                if (self.pf_tail == it) self.pf_tail = prev;
                it.next = null;
                node.vtable.mark_ended(node);
                self.pf_mu.unlock(io);
                node.vtable.release(node);
                return true;
            }
        }
        const start = std.Io.Timestamp.now(io, .awake);
        while (!node.vtable.is_ended(node)) {
            const elapsed_ns = elapsedSince(io, start);
            if (elapsed_ns >= timeout_ns) {
                self.pf_mu.unlock(io);
                return false;
            }
            const left = timeout_ns - elapsed_ns;
            self.pf_done_cv.waitTimeout(io, &self.pf_mu, .{ .duration = .{
                .raw = .fromNanoseconds(@intCast(left)),
                .clock = .awake,
            } }) catch {};
        }
        self.pf_mu.unlock(io);
        return true;
    }

    fn pfWorkerMain(self: *PoolCore) void {
        defer self.release();
        const io = std.Io.Threaded.global_single_threaded.io();
        while (true) {
            self.pf_mu.lockUncancelable(io);
            while (self.pf_head == null and !self.pf_stop) self.pf_cv.wait(io, &self.pf_mu) catch {};
            if (self.pf_stop) {
                const drained = self.drainQueueLocked();
                self.pf_done_cv.broadcast(io);
                self.pf_mu.unlock(io);
                releaseDrained(drained);
                return;
            }
            const node = self.pf_head.?;
            self.pf_head = node.next;
            if (self.pf_head == null) self.pf_tail = null;
            node.next = null;
            self.pf_mu.unlock(io);

            node.vtable.run_body(node, self);

            self.pf_mu.lockUncancelable(io);
            node.vtable.mark_ended(node);
            self.pf_done_cv.broadcast(io);
            self.pf_mu.unlock(io);

            node.vtable.release(node);
        }
    }

    /// Runs `parts` parallel tasks on this core's exact-count worker pool (`part_cv.signal` + `wake_budget`).
    /// When `caller_participates` is true, the caller executes part 0 and wakes at most `parts - 1` workers.
    /// When false, up to `parts` workers claim parts `0..parts` while the caller sleeps on `part_done_cv`.
    pub fn runTasks(
        self: *PoolCore,
        ctx: *anyopaque,
        run_part: TaskFn,
        is_stopped: ?StopFn,
        parts: usize,
        caller_participates: bool,
        condvar_waits: ?*std.atomic.Value(u64),
    ) bool {
        if (parts == 0) return true;
        if (is_stopped) |stop_fn| if (stop_fn(ctx)) return false;
        const io = std.Io.Threaded.global_single_threaded.io();
        var batch: PartBatch = .{
            .ctx = ctx,
            .run_part = run_part,
            .is_stopped = is_stopped,
            .parts = parts,
            .next_part = .init(if (caller_participates) 1 else 0),
        };
        var fallback_inline = false;
        var woke_any = false;
        {
            self.part_mu.lockUncancelable(io);
            defer self.part_mu.unlock(io);
            while (self.part_busy and !self.part_stop and !batch.stopped()) {
                self.part_done_cv.wait(io, &self.part_mu) catch {};
            }
            if (batch.stopped()) return false;
            if (self.part_stop) {
                fallback_inline = true;
            } else {
                const want_workers = @min(if (caller_participates) parts -| 1 else parts, self.workers.len);
                while (self.n_workers < want_workers) : (self.n_workers += 1) {
                    const slot_idx = self.n_workers + 1;
                    self.retain();
                    self.workers[self.n_workers] = std.Thread.spawn(.{}, partWorkerMain, .{ self, slot_idx }) catch {
                        self.release();
                        break;
                    };
                }
                const wake_n = @min(want_workers, self.n_workers);
                if (!caller_participates and wake_n == 0) {
                    fallback_inline = true;
                } else {
                    woke_any = wake_n > 0;
                    batch.wake_budget = wake_n;
                    self.batch = &batch;
                    self.batch_seq +%= 1;
                    self.part_busy = true;
                    for (0..wake_n) |_| self.part_cv.signal(io);
                }
            }
        }
        if (fallback_inline) {
            var ok = true;
            for (0..parts) |k| {
                if (batch.stopped()) return false;
                ok = run_part(ctx, k, parts, 0) and ok;
            }
            return ok and !batch.failed.load(.acquire) and !batch.stopped();
        }
        var failed = false;
        if (caller_participates) {
            if (!run_part(ctx, 0, parts, 0)) failed = true;
            while (!batch.stopped()) {
                const k = batch.next_part.fetchAdd(1, .monotonic);
                if (k >= parts) break;
                if (!run_part(ctx, k, parts, 0)) failed = true;
            }
        }
        self.part_mu.lockUncancelable(io);
        if (caller_participates) {
            if (self.batch == &batch) self.batch = null;
            while (batch.active_workers > 0) {
                if (condvar_waits) |c| _ = c.fetchAdd(1, .monotonic);
                self.part_done_cv.wait(io, &self.part_mu) catch {};
            }
        } else {
            // Wait until every dispatched part has been claimed and all workers exit (even if a worker
            // has not yet entered before the caller acquires `part_mu`).
            while (woke_any and !self.part_stop and (batch.active_workers > 0 or (batch.next_part.load(.acquire) < parts and !batch.stopped()))) {
                if (condvar_waits) |c| _ = c.fetchAdd(1, .monotonic);
                self.part_done_cv.wait(io, &self.part_mu) catch {};
            }
            if (self.batch == &batch) self.batch = null;
            while (batch.active_workers > 0) {
                if (condvar_waits) |c| _ = c.fetchAdd(1, .monotonic);
                self.part_done_cv.wait(io, &self.part_mu) catch {};
            }
        }
        self.part_busy = false;
        self.part_done_cv.broadcast(io);
        self.part_mu.unlock(io);
        if (!caller_participates and !batch.stopped()) {
            // If `part_stop` interrupted mid-wait before workers claimed every part, finish any
            // unclaimed parts inline so `runTasks` never reports partial execution as success.
            while (!batch.stopped()) {
                const k = batch.next_part.fetchAdd(1, .monotonic);
                if (k >= parts) break;
                if (!run_part(ctx, k, parts, 0)) failed = true;
            }
        }
        return !failed and !batch.failed.load(.acquire) and !batch.stopped();
    }

    fn partWorkerMain(self: *PoolCore, slot_idx: usize) void {
        defer self.release();
        const io = std.Io.Threaded.global_single_threaded.io();
        var seen_seq: u64 = 0;
        while (true) {
            self.part_mu.lockUncancelable(io);
            while (!self.part_stop and (self.batch == null or self.batch_seq == seen_seq or self.batch.?.wake_budget == 0)) {
                self.part_cv.wait(io, &self.part_mu) catch {};
            }
            if (self.part_stop) {
                self.part_mu.unlock(io);
                return;
            }
            seen_seq = self.batch_seq;
            const b = self.batch.?;
            b.wake_budget -= 1;
            b.active_workers += 1;
            if (comptime builtin.is_test) _ = self.workers_entered_for_test.fetchAdd(1, .monotonic);
            self.part_mu.unlock(io);

            while (!b.stopped()) {
                const k = b.next_part.fetchAdd(1, .monotonic);
                if (k >= b.parts) break;
                if (!b.run_part(b.ctx, k, b.parts, slot_idx)) b.failed.store(true, .release);
            }

            self.part_mu.lockUncancelable(io);
            b.active_workers -= 1;
            if (b.active_workers == 0) self.part_done_cv.broadcast(io);
            self.part_mu.unlock(io);
        }
    }
};

/// Persistent worker pool handle for Engram prefetch and multi-part shard preads.
/// Holds a swappable ref-counted `PoolCore` so callers keep a stable `*ReadPool` even across quarantine.
pub const ReadPool = struct {
    gpa: std.mem.Allocator,
    core_mu: std.Io.Mutex = .init,
    core: ?*PoolCore = null,
    destroyed: bool = false,
    heartbeat_ns: u64 = default_heartbeat_ns,
    timeout_ns: u64 = default_timeout_ns,

    pub fn create(gpa: std.mem.Allocator) !*ReadPool {
        const self = try gpa.create(ReadPool);
        errdefer gpa.destroy(self);
        const core = try PoolCore.create(gpa);
        self.* = .{ .gpa = gpa, .core = core };
        return self;
    }

    pub fn destroy(self: *ReadPool) void {
        const io = std.Io.Threaded.global_single_threaded.io();
        const cur: ?*PoolCore = blk: {
            self.core_mu.lockUncancelable(io);
            defer self.core_mu.unlock(io);
            self.destroyed = true;
            const c = self.core;
            self.core = null;
            break :blk c;
        };
        if (cur) |c| c.shutdownAndJoin();
        self.gpa.destroy(self);
    }

    /// Quarantines `expected` if it is still the active core, swapping in a fresh core (or `null` on spawn error).
    pub fn quarantine(self: *ReadPool, expected: *PoolCore) void {
        const io = std.Io.Threaded.global_single_threaded.io();
        var to_detach: ?*PoolCore = null;
        {
            self.core_mu.lockUncancelable(io);
            defer self.core_mu.unlock(io);
            if (!self.destroyed and self.core == expected) {
                to_detach = expected;
                self.core = PoolCore.create(self.gpa) catch null;
            }
        }
        if (to_detach) |old| {
            if (comptime builtin.is_test) if (test_hooks.on_quarantine) |cb| cb();
            old.detachAndShutdown();
        }
    }

    /// Submits `node` to the active core; returns `false` if no core/worker could be spawned.
    pub fn submitPrefetch(self: *ReadPool, node: *PrefetchNode) bool {
        const io = std.Io.Threaded.global_single_threaded.io();
        const core: *PoolCore = blk: {
            self.core_mu.lockUncancelable(io);
            defer self.core_mu.unlock(io);
            if (self.destroyed) {
                node.vtable.mark_ended(node);
                return true;
            }
            if (self.core == null) self.core = PoolCore.create(self.gpa) catch null;
            const c = self.core orelse return false;
            c.retain();
            break :blk c;
        };
        defer core.release();
        node.pool = self;
        if (!core.submitPrefetch(node)) {
            node.pool = null;
            return false;
        }
        return true;
    }

    pub fn runTasksIfActive(
        self: *ReadPool,
        ctx: *anyopaque,
        run_part: TaskFn,
        is_stopped: ?StopFn,
        parts: usize,
        caller_participates: bool,
        condvar_waits: ?*std.atomic.Value(u64),
    ) ?bool {
        const io = std.Io.Threaded.global_single_threaded.io();
        const core: *PoolCore = blk: {
            self.core_mu.lockUncancelable(io);
            defer self.core_mu.unlock(io);
            if (self.destroyed) return null;
            const c = self.core orelse return null;
            c.retain();
            break :blk c;
        };
        defer core.release();
        return core.runTasks(ctx, run_part, is_stopped, parts, caller_participates, condvar_waits);
    }

    pub fn runTasks(
        self: *ReadPool,
        ctx: *anyopaque,
        run_part: TaskFn,
        is_stopped: ?StopFn,
        parts: usize,
        caller_participates: bool,
        condvar_waits: ?*std.atomic.Value(u64),
    ) bool {
        if (parts == 0) return true;
        if (self.runTasksIfActive(ctx, run_part, is_stopped, parts, caller_participates, condvar_waits)) |ok| return ok;
        var ok = true;
        for (0..parts) |k| {
            if (is_stopped) |stop_fn| if (stop_fn(ctx)) return false;
            ok = run_part(ctx, k, parts, 0) and ok;
        }
        return ok;
    }
};

pub const WIDE_READ_ROWS = 4096;
/// Target max serial `pread` ops per worker thread on latency-critical batches (each disk-scale row = 2 ops,
/// each resident-scale / BF16 row = 1 op). Keeps `n = 48..144` disk-scale decode/verify misses at `<= 6` ops/thread
/// across 16–32 parallel workers instead of 3–6 threads doing 32 serial random SSD reads.
pub const PAR_OPS_PER_THREAD = 6;
pub const PAR_THREADS_MAX = 64;
/// Default thread cap (`64`): keeps full QD=64 on 2048-row disk-scale prefill while `PoolCore`'s
/// exact-count `wake_budget` + `signal` costs zero extra wakeups on narrow decode batches.
pub const DEFAULT_PAR_THREADS = 64;
var cached_par_threads: std.atomic.Value(u8) = .init(0);
var cached_nocache: std.atomic.Value(u8) = .init(0);
/// Tests only: override `maxParThreads()` without mutating process environment.
pub var par_threads_override: ?usize = null;
/// Tests only: override `noCacheEnabled()` without mutating process environment.
pub var nocache_override: ?bool = null;
/// Tests only: override `envOverrides().cache_rows` without mutating process environment.
pub var cache_rows_override: ?u64 = null;
/// Smart `F_RDADVISE` cutoffs:
/// - Disk-backed scales (2 preads/row): fire async read-ahead whenever `n < 256` (no `parts` cap).
/// - RAM-resident scales / BF16 (1 pread/row): fire only on narrow batches (`parts <= 4` and `n < 48`),
///   skipping `__fcntl` overhead on wide parallel batches (`>= 8` parts) that saturate NVMe queue depth.
pub const ADVISE_BELOW = 48;
pub const ADVISE_BELOW_DISK = 256;
pub const ADVISE_MAX_PARTS = 4;

pub fn partBounds(start: usize, end: usize, k: usize, parts: usize) struct { lo: usize, hi: usize } {
    const total = end - start;
    const base = total / parts;
    const rem = total % parts;
    const lo = start + k * base + @min(k, rem);
    const hi = lo + base + @intFromBool(k < rem);
    return .{ .lo = lo, .hi = hi };
}

/// Most threads a host pass over one chunk's rows takes, and the rows that earn each one past the caller's.
pub const HOST_PARTS_MAX = 8;
pub const HOST_PART_ROWS = 16384;

pub fn hostParts(rows: usize) usize {
    return std.math.clamp(rows / HOST_PART_ROWS, 1, HOST_PARTS_MAX);
}

/// Runs `run(ctx, part, parts)` for every part: the caller takes part 0, a thread of its own each of the rest (or the
/// caller, when one does not start). Returns once every part is done.
pub fn fanOut(parts: usize, ctx: anytype, comptime run: fn (@TypeOf(ctx), usize, usize) void) void {
    var threads: [HOST_PARTS_MAX]?std.Thread = @splat(null);
    for (threads[1..parts], 1..) |*thread, part| thread.* = std.Thread.spawn(.{ .stack_size = 256 << 10 }, run, .{ ctx, part, parts }) catch null;
    run(ctx, 0, parts);
    for (threads[1..parts], 1..) |thread, part| if (thread) |t| t.join() else run(ctx, part, parts);
}

pub fn parseParThreads(raw: []const u8) ?usize {
    const n = std.fmt.parseInt(usize, raw, 10) catch return null;
    if (n == 0) return null;
    return std.math.clamp(n, 1, PAR_THREADS_MAX);
}

/// Active thread cap for multi-part Engram / PLE reads (`SUSHI_ENGRAM_THREADS` clamped `1..64`, default `64`).
pub fn maxParThreads() usize {
    if (comptime builtin.is_test) {
        if (par_threads_override) |v| return std.math.clamp(v, 1, PAR_THREADS_MAX);
    }
    const cached = cached_par_threads.load(.monotonic);
    if (cached != 0) return cached;
    const val: usize = if (std.c.getenv("SUSHI_ENGRAM_THREADS")) |p|
        parseParThreads(std.mem.sliceTo(p, 0)) orelse DEFAULT_PAR_THREADS
    else
        DEFAULT_PAR_THREADS;
    cached_par_threads.store(@intCast(val), .monotonic);
    return val;
}

/// A/B control for bypassing the OS page cache (`F_NOCACHE=1`) on random weight `pread`s.
/// Default `false` (`0`) so cold `1x` runs keep page-cache assist until A/B-proven; set `SUSHI_ENGRAM_NOCACHE=1` to enable.
pub fn noCacheEnabled() bool {
    if (comptime builtin.is_test) {
        if (nocache_override) |v| return v;
    }
    const cached = cached_nocache.load(.monotonic);
    if (cached != 0) return cached == 2;
    const val: bool = if (std.c.getenv("SUSHI_ENGRAM_NOCACHE")) |p|
        parseEnvBool(std.mem.sliceTo(p, 0)) orelse false
    else
        false;
    cached_nocache.store(if (val) 2 else 1, .monotonic);
    return val;
}

/// Threads a read of `n` rows takes, caller included: targets `<= PAR_OPS_PER_THREAD` (6) `pread` ops/thread
/// (`2` ops/row when `disk_scales` is true, `1` op/row when scales are RAM-resident or absent), capped at
/// `@min(n, maxParThreads())`.
pub fn readPartsFor(n: usize, disk_scales: bool) usize {
    if (n <= 1) return 1;
    const ops_per_row: usize = if (disk_scales) 2 else 1;
    const total_ops = n *| ops_per_row;
    const want = (total_ops +| (PAR_OPS_PER_THREAD - 1)) / PAR_OPS_PER_THREAD;
    return std.math.clamp(want, 1, @min(n, maxParThreads()));
}

/// Threads a 1-op/row read of `n` rows takes, caller included.
pub fn readParts(n: usize) usize {
    return readPartsFor(n, false);
}

/// Whether a read of `n` rows across `parts` threads should issue Darwin `F_RDADVISE` async read-ahead.
pub fn shouldAdvise(n: usize, parts: usize, disk_scales: bool) bool {
    if (disk_scales) return n < ADVISE_BELOW_DISK;
    return n < ADVISE_BELOW and parts <= ADVISE_MAX_PARTS;
}

/// Sets or clears `F_NOCACHE` on `fd` on Darwin (notifying `test_hooks.on_fcntl_nocache` in test builds).
pub fn setFdNoCache(fd: c_int, enable: bool) void {
    if (comptime builtin.is_test) {
        if (test_hooks.on_fcntl_nocache) |cb| cb(fd, enable);
    }
    if (comptime builtin.os.tag.isDarwin()) {
        _ = std.c.fcntl(fd, std.c.F.NOCACHE, @as(c_int, if (enable) 1 else 0));
    }
}

/// Sets or clears `F_RDAHEAD` on `fd` on Darwin.
pub fn setFdReadahead(fd: c_int, enable: bool) void {
    if (comptime builtin.os.tag.isDarwin()) {
        _ = std.c.fcntl(fd, std.c.F.RDAHEAD, @as(c_int, if (enable) 1 else 0));
    }
}

/// macOS `struct radvisory`.
const Radvisory = extern struct { ra_offset: i64, ra_count: c_int };

pub fn rdadvise(fd: c_int, off: u64, len: usize) void {
    if (comptime !builtin.os.tag.isDarwin()) return;
    var ra: Radvisory = .{ .ra_offset = @intCast(off), .ra_count = @intCast(len) };
    _ = std.c.fcntl(fd, std.c.F.RDADVISE, &ra);
}

pub const TestHooks = struct {
    pread_fn: ?*const fn (fd: c_int, dst: []u8, off: u64) bool = null,
    on_slow_read: ?*const fn (ev: DiagSnap) void = null,
    on_timeout: ?*const fn (ev: DiagSnap) void = null,
    on_quarantine: ?*const fn () void = null,
    on_prefetch_destroyed: ?*const fn () void = null,
    on_core_destroyed: ?*const fn (was_quarantined: bool) void = null,
    on_fcntl_nocache: ?*const fn (fd: c_int, enable: bool) void = null,
};
pub var test_hooks: TestHooks = .{};
