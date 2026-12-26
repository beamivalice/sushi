//! Vocabulary of the KV offload core. Strictly MLX-free and arch-free: `std` only, so lint, billing and every arch
//! can import it. Nothing here allocates or does I/O.

const std = @import("std");
const shared_cell = @import("../shared_cell.zig");

/// Process-wide bytes of live KV slab-pool backing, the figure D97 bills as `kv_slab` (symmetric with
/// `expert_io.slab_bytes`). A host-allocated `Pool` adds its backing on init and subtracts it on deinit; whoever
/// allocates an external `MTLBuffer` for a pool adds and subtracts that buffer's length the same way.
pub const slab_bytes_cell = shared_cell.SharedOwned(.shared_cells, std.atomic.Value(u64), "kv_offload_slab_bytes", .init(0));
pub const next_live_instance_id_cell = shared_cell.SharedOwned(.shared_cells, std.atomic.Value(u64), "kv_offload_next_live_instance_id", .init(1));
pub const slab_bytes = struct {
    pub inline fn load(order: std.builtin.AtomicOrder) u64 {
        return slab_bytes_cell.get().load(order);
    }
    pub inline fn fetchAdd(delta: u64, order: std.builtin.AtomicOrder) u64 {
        return slab_bytes_cell.get().fetchAdd(delta, order);
    }
    pub inline fn fetchSub(delta: u64, order: std.builtin.AtomicOrder) u64 {
        return slab_bytes_cell.get().fetchSub(delta, order);
    }
};

/// `--kv-offload on|off` (default `off`). With `on` the D97 plan sizes the slab pool itself (`autoSlabPoolBytes`);
/// there is no user-facing pool size.
pub const Mode = enum(u8) { off, on };

/// How a sparse layer's page set reaches the slab pool before its attention reads it (plan §5).
pub const Policy = enum(u8) { exact_lookahead, host_predictive_exact, inline_cached };

/// Branded request slot ordinal (`0..max_slots - 1`).
pub const ReqSlot = enum(u8) {
    _,

    pub inline fn fromInt(v: u8) ReqSlot {
        return @fromBackingInt(@intCast(v));
    }

    pub inline fn raw(self: ReqSlot) u8 {
        return @backingInt(self);
    }
};

/// Branded offloaded-layer ordinal (`0..offloaded_layers - 1`).
pub const LayerOrd = enum(u8) {
    _,

    pub inline fn fromInt(v: u8) LayerOrd {
        return @fromBackingInt(@intCast(v));
    }

    pub inline fn raw(self: LayerOrd) u8 {
        return @backingInt(self);
    }
};

/// Branded logical page index within `(req_slot, layer)`.
pub const PageId = enum(u32) {
    _,

    pub inline fn fromInt(v: u32) PageId {
        return @fromBackingInt(@intCast(v));
    }

    pub inline fn raw(self: PageId) u32 {
        return @backingInt(self);
    }
};

/// Index of a slab inside the pool's single flat buffer.
pub const SlabId = enum(u32) {
    invalid = std.math.maxInt(u32),
    _,

    pub inline fn fromInt(v: u32) SlabId {
        return @fromBackingInt(@intCast(v));
    }

    pub inline fn raw(self: SlabId) u32 {
        return @backingInt(self);
    }

    pub inline fn isValid(self: SlabId) bool {
        return self != .invalid;
    }
};
pub const invalid_slab: SlabId = .invalid;

/// Identity of one KV page. `req_gen` is a monotonic per-slot request generation: bumping it invalidates every page
/// of the slot's previous request without touching the pool (4 B requests before wrap).
pub const PageKey = extern struct {
    req_slot: ReqSlot,
    layer: LayerOrd,
    _pad: u16 = 0,
    req_gen: u32,
    page_id: PageId,

    pub inline fn init(req_slot: ReqSlot, layer: LayerOrd, req_gen: u32, page_id: PageId) PageKey {
        return .{ .req_slot = req_slot, .layer = layer, .req_gen = req_gen, .page_id = page_id };
    }

    pub inline fn fromRaw(req_slot: u8, layer: u8, req_gen: u32, page_id: u32) PageKey {
        return .{
            .req_slot = .fromInt(req_slot),
            .layer = .fromInt(layer),
            .req_gen = req_gen,
            .page_id = .fromInt(page_id),
        };
    }

    pub fn eql(a: PageKey, b: PageKey) bool {
        return a.req_slot == b.req_slot and a.layer == b.layer and a.req_gen == b.req_gen and a.page_id == b.page_id;
    }

    /// 64-bit mix of the four fields (splitmix-style finalizer; the pool masks it to its table size).
    pub fn hash(k: PageKey) u64 {
        var x: u64 = (@as(u64, k.req_slot.raw()) << 56) ^ (@as(u64, k.layer.raw()) << 48) ^ (@as(u64, k.req_gen) << 16) ^ @as(u64, k.page_id.raw()) *% 0x9E3779B97F4A7C15;
        x ^= x >> 30;
        x *%= 0xBF58476D1CE4E5B9;
        x ^= x >> 27;
        x *%= 0x94D049BB133111EB;
        x ^= x >> 31;
        return x;
    }
};

comptime {
    std.debug.assert(@sizeOf(PageKey) == 12);
    std.debug.assert(@sizeOf(ReqSlot) == 1);
    std.debug.assert(@sizeOf(LayerOrd) == 1);
    std.debug.assert(@sizeOf(PageId) == 4);
    std.debug.assert(@sizeOf(SlabId) == 4);
    std.debug.assert(@offsetOf(PageKey, "req_slot") == 0);
    std.debug.assert(@offsetOf(PageKey, "layer") == 1);
    std.debug.assert(@offsetOf(PageKey, "req_gen") == 4);
    std.debug.assert(@offsetOf(PageKey, "page_id") == 8);
    std.debug.assert(ReqSlot != LayerOrd);
    std.debug.assert(PageId != SlabId);
    std.debug.assert(SlabId.invalid.raw() == std.math.maxInt(u32));
}

/// Per-arch page geometry; the offload core treats a page as `page_bytes` opaque interleaved bytes.
pub const PageGeometry = struct {
    /// Native Apple NVMe quantum: every plane of a page is interleaved into one `page_bytes` read.
    page_bytes: u32 = 16384,
    page_tokens: u16 = 8,
    offloaded_layers: u16 = 0,
    /// Sink + active tail + verify overflow slabs pinned in-pool per `(req_slot, layer)`.
    pinned_tail_slabs_per_layer: u8 = 3,
    max_unique_pages_per_window: u32 = 0,
    max_pinned_windows: u16 = 2,
    /// RAM-resident per-token side state, billed by the arch, carried for the plan.
    page_index_bytes_per_token: u32 = 0,
    summary_bytes_per_token: u32 = 0,

    /// Slabs permanently pinned as tails across `c` concurrent requests.
    pub fn activeTailSlabs(g: PageGeometry, c: u32) u64 {
        return @as(u64, c) *| g.offloaded_layers *| g.pinned_tail_slabs_per_layer;
    }

    /// Plan §4.1 static admission: `active_tail + c * unique_pages_per_window * pinned_windows + lru_headroom`.
    /// With this many slabs the evictor can never find every slab pinned, so allocation cannot deadlock.
    pub fn requiredSlabs(g: PageGeometry, c: u32, lru_headroom_slabs: u32) u64 {
        const window = @as(u64, c) *| g.max_unique_pages_per_window *| g.max_pinned_windows;
        return g.activeTailSlabs(c) +| window +| lru_headroom_slabs;
    }

    pub fn valid(g: PageGeometry) bool {
        return g.page_bytes >= 4096 and g.page_bytes % 4096 == 0 and g.page_tokens > 0 and g.pinned_tail_slabs_per_layer > 0;
    }

    /// Exact worst-case `.kvp` file size for one active request at `ctx_tokens` when every offloaded layer
    /// shares this uniform geometry (`4096 B` header + `offloaded_layers * ceil(ctx / page_tokens) * page_bytes`).
    pub fn spillBytesPerRequest(g: PageGeometry, ctx_tokens: u64) u64 {
        if (g.offloaded_layers == 0 or g.page_bytes == 0 or g.page_tokens == 0 or ctx_tokens == 0) return 0;
        const pages = (ctx_tokens - 1) / g.page_tokens + 1;
        return kvp_header_bytes +| (@as(u64, g.offloaded_layers) *| pages *| @as(u64, g.page_bytes));
    }
};

/// Maximum single-page gap bridged with a thread-local discard iovec inside one `preadv` syscall.
pub const W_INFLIGHT: usize = 32;
pub const default_workers: usize = 16;

pub const WindowHealth = enum { running, poisoned, aborted };
pub const WindowSlotState = enum { free, encoding, committed };

pub const WindowError = error{
    Poisoned,
    Timeout,
    WindowStillEncoding,
    UnpinNotCommitted,
    CommitSeqNotMonotonic,
    TooManyPins,
    TooManyPhys,
    OutOfMemory,
};

pub const WindowSlot = struct {
    index: u32 = 0,
    state: WindowSlotState = .free,
    commit_seq: u64 = 0,
    unpin_seq: u64 = 0,
    /// Slabs pinned for this window (released together).
    pins: []SlabId = &.{},
    n_pins: u32 = 0,
    /// The remapped physical slab ids the layer's kernel reads.
    phys: []u32 = &.{},
    n_phys: u32 = 0,
};

pub const PoolState = enum(u8) { free, pinned_tail, filling, resident, soft_pinned };
pub const PoolError = error{ PoolExhausted, InvalidGeometry, OutOfMemory };

pub const PoolCensus = struct {
    free: u32 = 0,
    pinned_tail: u32 = 0,
    filling: u32 = 0,
    resident: u32 = 0,
    soft_pinned: u32 = 0,
    dirty: u32 = 0,
    pinned: u32 = 0,
    stale: u32 = 0,
    prot_n: u32 = 0,
    prob_n: u32 = 0,
    spec_n: u32 = 0,
    prot_cap: u32 = 0,
    scan_mode: bool = false,
};

pub const ReadReq = struct {
    fd: c_int,
    offset: u64,
    dst: []u8,
    tag: u32 = 0,
};

pub const Prio = enum { p0, bg };
pub const BatchResult = enum { ok, io_error, busy };
pub const FlushStatus = enum { idle, more, blocked };

pub const StoreError = error{
    DirInvalid,
    SymlinkRejected,
    FileExists,
    NotFound,
    NameTooLong,
    InvalidArgument,
    BadMagic,
    BadVersion,
    BadPageBytes,
    BadChecksum,
    Truncated,
    ChainTooDeep,
    PageNotOnDisk,
    IoFailed,
    OutOfMemory,
};

pub const StoreLoc = struct {
    fd: c_int,
    offset: u64,
    crc: u32,
};

pub const StoreWriteResult = struct {
    written: usize = 0,
    first_file_idx: u32 = 0,
    yielded: bool = false,
};

pub const ManagerBase = struct { entry_id: u64, prefix_pages: u32 };

pub const FetchResult = struct {
    hits: u32 = 0,
    misses: u32 = 0,
    /// Background batch refused by the governor: nothing was read, nothing is pinned.
    busy: bool = false,
};

pub const Hydrated = enum { pool, disk, absent };

pub const ManagerError = error{
    NoStore,
    PoolTooSmall,
    SlotInactive,
    SlotBusy,
    InvalidSlot,
    PageNotOnDisk,
    ReadFailed,
    FillTimeout,
    TooManyMisses,
    OutOfMemory,
} || StoreError || PoolError || WindowError;

pub const TailPlan = struct {
    first_page: u32,
    pages_per_layer: u32,

    pub fn total(p: TailPlan, layers: u32) u64 {
        return @as(u64, p.pages_per_layer) * layers;
    }
};

pub const warmup_budget_percent: u64 = 15;

pub fn warmupBudgetSlabs(n_slabs: u32, active_reqs: u32) u32 {
    const cap = @as(u64, n_slabs) * warmup_budget_percent / 100;
    return @intCast(cap / @max(active_reqs, 1));
}

pub fn warmupTailPlan(total_pages: u32, layers: u32, n_slabs: u32, active_reqs: u32) TailPlan {
    const budget = warmupBudgetSlabs(n_slabs, active_reqs);
    const per_layer: u32 = if (layers == 0) 0 else @min(total_pages, budget / layers);
    return .{ .first_page = total_pages - per_layer, .pages_per_layer = per_layer };
}

pub const WarmupTouch = enum { touched, absent, capped };

/// Leading 4 KiB header of every `.kvp` file (`store.header_bytes`).
pub const kvp_header_bytes: u64 = 4096;
/// Free space left untouched on the SSD volume beside live `.kvp` spills (matches `disk_placement.DISK_FREE_RESERVE`).
pub const disk_free_reserve_bytes: u64 = 4 * 1024 * 1024 * 1024;

/// Worst-case SSD spill bill for `--kv-offload on` at `(context_tokens, max_concurrent)`.
/// Pure data: shared across startup CLI preflight, `sushi memory-bill`, `/v1/models/load-preview`, and WebUI.
pub const SsdSpillBill = struct {
    active: bool = false,
    /// Worst-case `.kvp` bytes for a single slot at `context_tokens`.
    per_request_bytes: u64 = 0,
    /// Worst-case `.kvp` bytes across all `max_concurrent` slots (`max_concurrent * per_request_bytes`).
    total_bytes: u64 = 0,
    /// Worst-case bytes that actually spill to SSD (`0` when `total_bytes <= slab_pool_bytes`, i.e. stays Direct-LUT in RAM).
    live_spill_bytes: u64 = 0,
    slab_pool_bytes: u64 = 0,
    context_tokens: u32 = 0,
    max_concurrent: u32 = 1,
    /// Raw volume free bytes before the 4 GiB reserve (`null` when volume space could not be probed).
    free_bytes: ?u64 = null,
    /// Usable volume bytes after subtracting the 4 GiB reserve (`null` when unreadable).
    avail_bytes: ?u64 = null,
    /// Largest context token count that fits in `max(avail_bytes, slab_pool_bytes)` at `max_concurrent`.
    max_fitting_context: u32 = 0,
    fits: bool = true,
};

pub const Config = struct {
    mode: Mode = .off,
    /// Sidecar root (`<dir>/kvp/` holds the page files); null keeps pages RAM-only.
    dir: ?[]const u8 = null,
};

/// Slabs of headroom the evictor keeps beyond the pinned tails and windows (`PageGeometry.requiredSlabs`).
pub const auto_lru_headroom_slabs: u32 = 4;
/// The auto pool targets `auto_working_set_num / auto_working_set_den` (`12x`) times the summed per-layer unique
/// pages of one resolution window, sizing cleanly to ~1 GiB on Qwen4-35B-A3B c=1 when RAM allows so 64K stays
/// near-0-miss and 800K retains a much larger hot working set while leaving >2 GiB headroom for 1M auto-context.
pub const auto_working_set_num: u64 = 12;
pub const auto_working_set_den: u64 = 1;
/// The auto pool is rounded up to this granule.
pub const auto_pool_granule_bytes: u64 = 64 << 20;
/// Maximum per-seat auto slab pool target (`1 GiB` per concurrent seat, leaving >= 2 GiB headroom
/// for 1M auto-context on a 32 GB Mac while keeping 64K 100% RAM-resident at c=1).
pub const auto_seat_cap_bytes: u64 = 1024 << 20;
/// The auto pool never exceeds `avail_room / auto_room_divisor` (a 6th of the room the plan may use,
/// leaving >= 83% of remaining headroom for per-token context growth).
pub const auto_room_divisor: u64 = 6;

/// D97's deterministic slab-pool size for `--kv-offload on`: `12x` the summed unique pages of one window across
/// `max_conc` requests and every offloaded layer, plus the pinned tails and LRU headroom, rounded up to
/// `auto_pool_granule_bytes`, clamped between the static admission minimum (`PageGeometry.requiredSlabs`: the evictor
/// can never find every slab pinned) and `min(conc * auto_seat_cap_bytes, avail_room / auto_room_divisor)`
/// (page-aligned; the minimum wins when the room is smaller). `override_bytes != 0` (the internal
/// `SUSHI_KV_OFFLOAD_RAM_MB` benchmark knob) replaces the target but is still raised to the minimum.
pub fn autoSlabPoolBytes(g: PageGeometry, max_conc: u32, avail_room: u64, override_bytes: u64) u64 {
    if (g.offloaded_layers == 0 or g.page_bytes == 0) return 0;
    const conc: u32 = @max(max_conc, 1);
    const page: u64 = g.page_bytes;
    const min_bytes: u64 = g.requiredSlabs(conc, auto_lru_headroom_slabs) *| page;
    if (override_bytes != 0) return @max(override_bytes -| (override_bytes % page), min_bytes);
    const window: u64 = @as(u64, conc) *| g.offloaded_layers *| g.max_unique_pages_per_window;
    const ws_num: u64 = window *| auto_working_set_num;
    const ws_slabs: u64 = if (ws_num == 0) 0 else (ws_num - 1) / auto_working_set_den + 1;
    const wanted: u64 = (ws_slabs +| g.activeTailSlabs(conc) +| auto_lru_headroom_slabs) *| page;
    const seat_cap: u64 = @as(u64, conc) *| auto_seat_cap_bytes;
    const cap_raw: u64 = @min(avail_room / auto_room_divisor, seat_cap);
    const cap: u64 = cap_raw -| (cap_raw % page);
    const max_granule_aligned: u64 = std.math.maxInt(u64) - (auto_pool_granule_bytes - 1);
    const rounded: u64 = if (wanted > max_granule_aligned)
        std.math.maxInt(u64)
    else
        std.mem.alignForward(u64, wanted, auto_pool_granule_bytes);
    return @max(min_bytes, @min(rounded, cap));
}

/// Counters snapshot (`KvOffloadManager.stats`).
pub const OffloadStats = struct {
    pool_hits: u64 = 0,
    pool_misses: u64 = 0,
    evictions: u64 = 0,
    /// Pages invalidated by truncation or a generation bump.
    invalidated: u64 = 0,
    preads: u64 = 0,
    pread_bytes: u64 = 0,
    pwrites: u64 = 0,
    pwrite_bytes: u64 = 0,
    /// Flushes deferred because the governor reported a P0/expert read in flight.
    pwrite_yields: u64 = 0,
    dirty_pages: u32 = 0,
    resident_pages: u32 = 0,
    pinned_pages: u32 = 0,
    free_slabs: u32 = 0,

    pub fn hitRate(s: OffloadStats) f64 {
        const total = s.pool_hits + s.pool_misses;
        if (total == 0) return 1.0;
        return @as(f64, @floatFromInt(s.pool_hits)) / @as(f64, @floatFromInt(total));
    }
};

/// The static pool plan for one load: how many slabs fit, whether `max_c` requests are admitted.
pub const HostPlan = struct {
    geometry: PageGeometry = .{},
    n_slabs: u64 = 0,
    pool_bytes: u64 = 0,
    lru_headroom_slabs: u32 = 0,
    /// Concurrency asked for / largest concurrency the pool statically admits (`0` if even one is refused).
    requested_c: u32 = 0,
    admitted_c: u32 = 0,
    required_slabs: u64 = 0,

    pub fn admitsRequested(p: HostPlan) bool {
        return p.admitted_c >= p.requested_c and p.requested_c > 0;
    }

    /// Sizes the plan for `ram_bytes` of pool RAM.
    pub fn compute(geometry: PageGeometry, ram_bytes: u64, requested_c: u32, lru_headroom_slabs: u32) HostPlan {
        const n_slabs = if (geometry.page_bytes == 0) 0 else ram_bytes / geometry.page_bytes;
        var admitted: u32 = 0;
        if (requested_c > 0 and geometry.requiredSlabs(1, lru_headroom_slabs) <= n_slabs) {
            var lo: u32 = 1;
            var hi: u32 = requested_c;
            while (lo < hi) {
                const mid: u32 = lo + (hi - lo + 1) / 2;
                if (geometry.requiredSlabs(mid, lru_headroom_slabs) <= n_slabs) {
                    lo = mid;
                } else {
                    hi = mid - 1;
                }
            }
            admitted = lo;
        }
        return .{
            .geometry = geometry,
            .n_slabs = n_slabs,
            .pool_bytes = n_slabs * geometry.page_bytes,
            .lru_headroom_slabs = lru_headroom_slabs,
            .requested_c = requested_c,
            .admitted_c = admitted,
            .required_slabs = geometry.requiredSlabs(requested_c, lru_headroom_slabs),
        };
    }
};

test "PageKey is 12 bytes, hashes all four fields, and compares field-wise" {
    const a: PageKey = .fromRaw(1, 2, 3, 4);
    try std.testing.expect(a.eql(a));
    try std.testing.expectEqual(@as(usize, 12), @sizeOf(PageKey));
    try std.testing.expect(!SlabId.invalid.isValid());
    try std.testing.expect(SlabId.fromInt(0).isValid());
    const variants = [_]PageKey{
        .fromRaw(2, 2, 3, 4),
        .fromRaw(1, 3, 3, 4),
        .fromRaw(1, 2, 4, 4),
        .fromRaw(1, 2, 3, 5),
    };
    for (variants) |b| {
        try std.testing.expect(!a.eql(b));
        try std.testing.expect(a.hash() != b.hash());
    }
}

test "geometry required slabs matches plan 4.1 and HostPlan admits the largest fitting concurrency" {
    const g: PageGeometry = .{ .offloaded_layers = 23, .max_unique_pages_per_window = 100, .max_pinned_windows = 2 };
    // tails: c*23*3 = 69c ; windows: c*100*2 = 200c ; headroom 10.
    try std.testing.expectEqual(@as(u64, 69 + 200 + 10), g.requiredSlabs(1, 10));
    try std.testing.expectEqual(@as(u64, 4 * 269 + 10), g.requiredSlabs(4, 10));
    const plan = HostPlan.compute(g, (3 * 269 + 10) * 16384, 4, 10);
    try std.testing.expectEqual(@as(u32, 3), plan.admitted_c);
    try std.testing.expect(!plan.admitsRequested());
    const plan2 = HostPlan.compute(g, (4 * 269 + 10) * 16384, 4, 10);
    try std.testing.expect(plan2.admitsRequested());
    try std.testing.expectEqual(@as(u32, 0), HostPlan.compute(g, 1024, 2, 0).admitted_c);
}

test "autoSlabPoolBytes: deterministic, granule-rounded, clamped between the static minimum and the room cap, and honors the override above the minimum" {
    const t = std.testing;
    const MiB: u64 = 1 << 20;
    const GiB: u64 = 1 << 30;
    // Qwen4-35B-A3B resident: 10 trunk QSA layers, 513 unique pages per window -> 12x = ~962 MiB -> 1024 MiB granule.
    const g10: PageGeometry = .{ .offloaded_layers = 10, .max_unique_pages_per_window = 513, .max_pinned_windows = 2 };
    try t.expectEqual(@as(u64, 1024) * MiB, autoSlabPoolBytes(g10, 1, 32 * GiB, 0));
    // Qwen4 + MTP: 11 offloaded layers, 513 unique pages per window, 3 pinned tails, 2 pinned windows.
    const g: PageGeometry = .{ .offloaded_layers = 11, .max_unique_pages_per_window = 513, .max_pinned_windows = 2 };
    const min1 = g.requiredSlabs(1, auto_lru_headroom_slabs) * g.page_bytes;
    // 12 x (11 * 513) slabs + tails + headroom = ~1058 MiB, capped at 1024 MiB/seat.
    const auto1 = autoSlabPoolBytes(g, 1, 32 * GiB, 0);
    try t.expectEqual(@as(u64, 1024) * MiB, auto1);
    try t.expectEqual(auto1, autoSlabPoolBytes(g, 1, 32 * GiB, 0));
    try t.expect(auto1 >= min1 and auto1 % auto_pool_granule_bytes == 0 and auto1 % g.page_bytes == 0);
    // More concurrency, more pool, never below the static admission minimum for that concurrency.
    const auto4 = autoSlabPoolBytes(g, 4, 128 * GiB, 0);
    try t.expect(auto4 > auto1);
    try t.expect(auto4 >= g.requiredSlabs(4, auto_lru_headroom_slabs) * g.page_bytes);
    // The room cap (avail_room / 6, page-aligned) shrinks the pool, and the admission minimum always wins.
    const cap_1g = (1 * GiB / auto_room_divisor) - ((1 * GiB / auto_room_divisor) % g.page_bytes);
    try t.expectEqual(cap_1g, autoSlabPoolBytes(g, 1, 1 * GiB, 0));
    try t.expectEqual(@as(u64, 0), autoSlabPoolBytes(g, 1, 1 * GiB, 0) % g.page_bytes);
    try t.expectEqual(min1, autoSlabPoolBytes(g, 1, 64 * MiB, 0));
    // The benchmark override replaces the target (page aligned) but is raised to the minimum.
    try t.expectEqual(@as(u64, 100) * MiB, autoSlabPoolBytes(g, 1, 32 * GiB, 100 * MiB));
    try t.expectEqual(min1, autoSlabPoolBytes(g, 1, 32 * GiB, 1 * MiB));
    // Nothing offloadable, nothing pooled.
    try t.expectEqual(@as(u64, 0), autoSlabPoolBytes(.{}, 1, 32 * GiB, 0));
    try t.expectEqual(@as(u64, 0), autoSlabPoolBytes(.{ .offloaded_layers = 4, .page_bytes = 0 }, 1, 32 * GiB, 0));
}

test "OffloadStats hit rate" {
    var s: OffloadStats = .{};
    try std.testing.expectEqual(@as(f64, 1.0), s.hitRate());
    s.pool_hits = 9;
    s.pool_misses = 1;
    try std.testing.expectApproxEqAbs(@as(f64, 0.9), s.hitRate(), 1e-9);
}

// Regression witnesses for proof/bill-qwen4/KvOffloadSlab.lean counterexamples:
// `requiredSlabs_u64_overflow_counterexample`, `spillBytesPerRequest_sat_undercount_counterexample`,
// `autoSlabPoolBytes_alignForward_u64_overflow_counterexample`, `hostPlan_u32_max_wrap_counterexample`.
test "kv_offload/types: overflow-free requiredSlabs, spillBytesPerRequest, autoSlabPoolBytes, and HostPlan at u32/u64 boundaries" {
    const t = std.testing;

    // 1. `requiredSlabs` saturates cleanly instead of overflowing u64 (`2^31 * 2^31 * 4 == 2^64`).
    const g_ovf: PageGeometry = .{
        .offloaded_layers = 12,
        .pinned_tail_slabs_per_layer = 3,
        .max_unique_pages_per_window = @as(u32, 1) << 31,
        .max_pinned_windows = 4,
    };
    try t.expectEqual(std.math.maxInt(u64), g_ovf.requiredSlabs(@as(u32, 1) << 31, 4));

    // 2. `spillBytesPerRequest` has zero saturation undercount at `maxInt(u64)` (`ceil((2^64 - 1) / 8) == 2^61`, not `2^61 - 1`).
    const g_unit: PageGeometry = .{ .page_bytes = 1, .page_tokens = 8, .offloaded_layers = 1 };
    const exact_pages: u64 = @as(u64, 1) << 61;
    try t.expectEqual(kvp_header_bytes + exact_pages, g_unit.spillBytesPerRequest(std.math.maxInt(u64)));
    const g_tok1: PageGeometry = .{ .page_bytes = 1, .page_tokens = 1, .offloaded_layers = 1 };
    try t.expectEqual(std.math.maxInt(u64), g_tok1.spillBytesPerRequest(std.math.maxInt(u64)));
    // Normal page-size spill saturates cleanly at `maxInt(u64)` without panic.
    const g_16k: PageGeometry = .{ .page_bytes = 16384, .page_tokens = 8, .offloaded_layers = 12 };
    try t.expectEqual(std.math.maxInt(u64), g_16k.spillBytesPerRequest(std.math.maxInt(u64)));

    // 3. `autoSlabPoolBytes` never panics when `wanted` saturates past `maxInt(u64) - (64 MiB - 1)`.
    const g_huge: PageGeometry = .{
        .page_bytes = 16384,
        .page_tokens = 8,
        .offloaded_layers = 65535,
        .pinned_tail_slabs_per_layer = 3,
        .max_unique_pages_per_window = std.math.maxInt(u32),
        .max_pinned_windows = 2,
    };
    const huge_pool = autoSlabPoolBytes(g_huge, std.math.maxInt(u32), std.math.maxInt(u64), 0);
    const huge_min = g_huge.requiredSlabs(std.math.maxInt(u32), auto_lru_headroom_slabs) *| g_huge.page_bytes;
    try t.expect(huge_pool >= huge_min);
    // Also exercise `wanted` saturating while `min_bytes` stays well below `cap` (so `@min(rounded, cap)` picks `cap`).
    const g_ws_sat: PageGeometry = .{
        .page_bytes = 16384,
        .page_tokens = 8,
        .offloaded_layers = 65535,
        .pinned_tail_slabs_per_layer = 1,
        .max_unique_pages_per_window = 1_000_000_000,
        .max_pinned_windows = 0,
    };
    const cap_room: u64 = 128 << 30;
    const pool_sat = autoSlabPoolBytes(g_ws_sat, 1_000_000, cap_room, 0);
    const expected_cap = (cap_room / auto_room_divisor) - ((cap_room / auto_room_divisor) % g_ws_sat.page_bytes);
    const min_ws = g_ws_sat.requiredSlabs(1_000_000, auto_lru_headroom_slabs) *| g_ws_sat.page_bytes;
    try t.expectEqual(@max(min_ws, expected_cap), pool_sat);
    try t.expectEqual(@as(u64, 0), pool_sat % g_ws_sat.page_bytes);

    // 4. `HostPlan.compute` handles `requested_c == maxInt(u32)` without u32 wrap or hang.
    const g_zero_cost: PageGeometry = .{
        .page_bytes = 16384,
        .page_tokens = 8,
        .offloaded_layers = 0,
        .max_unique_pages_per_window = 0,
        .max_pinned_windows = 2,
    };
    const plan_max = HostPlan.compute(g_zero_cost, 64 * 16384, std.math.maxInt(u32), 4);
    try t.expectEqual(std.math.maxInt(u32), plan_max.admitted_c);
    try t.expect(plan_max.admitsRequested());

    // Exact boundary admission at large `requested_c`.
    const g_lin: PageGeometry = .{
        .page_bytes = 16384,
        .page_tokens = 8,
        .offloaded_layers = 0,
        .max_unique_pages_per_window = 1,
        .max_pinned_windows = 1,
    };
    const plan_lin = HostPlan.compute(g_lin, 100 * 16384, std.math.maxInt(u32), 4);
    try t.expectEqual(@as(u32, 96), plan_lin.admitted_c);
    try t.expect(!plan_lin.admitsRequested());
    // `requested_c == 0` stays 0.
    try t.expectEqual(@as(u32, 0), HostPlan.compute(g_lin, 100 * 16384, 0, 4).admitted_c);
}
