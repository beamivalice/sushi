const std = @import("std");
const cells = @import("expert_io_tp_cells.zig");
const expert_stats = @import("expert_stats.zig");
const mlx = @import("tensor.zig");
const tp = @import("tp.zig");
const gpu_mem = @import("gpu_mem.zig");
const log = @import("log.zig");
const bias_auto_mod = @import("expert_stream/bias_auto.zig");
const expert_bias_math = @import("expert_bias/math.zig");
const expert_bias_preset = @import("expert_bias/preset.zig");
const expert_bias_ctrl = @import("expert_bias/controller.zig");
const io_mod = @import("expert_io.zig");
pub const quant = @import("expert_store.zig");
const plan_mod = @import("expert_plan.zig");
const sushi_trellis = @import("sushi_trellis");
const expert_usage = @import("expert_usage.zig");
const prefetch_plan = @import("prefetch_plan.zig");
const catalog_mod = @import("checkpoint_catalog.zig");
const cache_mod = @import("expert_stream/cache.zig");
const metrics = @import("expert_stream/metrics.zig");
const store_mod = @import("expert_stream/store.zig");
const slabs_mod = @import("expert_stream/slabs.zig");
const txn_mod = @import("expert_stream/txn.zig");
const prefetch_mod = @import("expert_stream/prefetch.zig");
const spec_mod = @import("expert_stream/spec.zig");
const decode_overlap_mod = @import("expert_stream/decode_overlap.zig");
const prepare_mod = @import("expert_stream/prepare.zig");
const prefetch_ctl_mod = @import("expert_stream/prefetch_ctl.zig");
const bulk_mod = @import("expert_stream/bulk.zig");
const borrow_mod = @import("expert_stream/borrow.zig");

const CheckpointCatalog = catalog_mod.CheckpointCatalog;
pub const PrefetchCredit = prefetch_plan.PrefetchCredit;
const Ragged = sushi_trellis.Ragged;
pub const Geometry = quant.Geometry;
pub const GroupCache = cache_mod.GroupCache;
pub const GroupResolution = cache_mod.GroupResolution;
pub const RouteScratch = cache_mod.RouteScratch;
pub const CacheSnapshot = cache_mod.CacheSnapshot;
const AgedSlot = cache_mod.AgedSlot;
const Clock = metrics.Clock;
const RouteDetail = metrics.RouteDetail;
const RouteClass = metrics.RouteClass;
const Breakdown = metrics.Breakdown;
pub const BREAKDOWN_EVERY = metrics.BREAKDOWN_EVERY;
pub const Component = store_mod.Component;
pub const ExpertStore = store_mod.ExpertStore;
const SlabOperand = slabs_mod.SlabOperand;
const HeldLease = slabs_mod.HeldLease;
const KeptScales = slabs_mod.KeptScales;
const GroupedLayer = slabs_mod.GroupedLayer;
pub const LayerState = slabs_mod.LayerState;
const HELD_MAX = slabs_mod.HELD_MAX;
const PENDING_READERS_MAX = slabs_mod.PENDING_READERS_MAX;
const FillScratch = txn_mod.FillScratch;
pub const Staged = txn_mod.Staged;
pub const Prefetcher = prefetch_mod.Prefetcher;
const PrefillTask = prefetch_mod.PrefillTask;
pub const AsyncTask = prefetch_mod.AsyncTask;
const ProbeReading = prefetch_mod.ProbeReading;
pub const FILL_WORKERS = prefetch_mod.FILL_WORKERS;
const COALESCE_MAX = prefetch_mod.COALESCE_MAX;

pub const FillWaitHook = prepare_mod.FillWaitHook;
pub const FillWaitGuard = prepare_mod.FillWaitGuard;
pub const armFillWaitHook = prepare_mod.armFillWaitHook;
pub const activeFillWaitHook = prepare_mod.activeFillWaitHook;

pub const Options = struct {
    io_workers: usize = prefetch_mod.SERVE_FILL_WORKERS,
    bounce_size: usize = 16 * 1024 * 1024,
    layout: quant.Layout = .bf16_fused,
    /// A drop the engine frees with itself once `initWithOptions` returns; `geometry.drop` must point at it.
    drop_owned: ?*expert_usage.Drop = null,
    /// Rate-grouped trellis tiles land in the pools in `layout.tileMajor` order, which the rate-group kernels read.
    tile_major: bool = false,
    /// Decode-width picks score an expert the layer's cache lacks this much lower (`ModelConfig.expertCacheBias`, 0 =
    /// exact), in the router's own score units; an arch whose `ExpertStreamTraits.cache_bias` is set reads it. The weights
    /// stay the unbiased scores.
    cache_bias: f32 = 0,
    /// Optional preset name (`low|medium|high|max`) that produced `cache_bias`, for the engagement log line.
    cache_bias_label: ?[]const u8 = null,
    /// When true on a resident pack, skip the synchronous `loadResident()` during `initWithOptions` so the caller can
    /// overlap it via `startAsyncResidentLoad()` / `awaitAsyncResidentLoad()`.
    defer_resident_load: bool = false,
    /// `--expert-cache-bias auto`: calibrate a per-layer penalty from the router's decode-width gaps, then apply
    /// and cache it. The scalar `cache_bias` serves until the profile lands.
    cache_bias_auto: bool = false,
    /// `--expert-cache-bias auto`: walk the target mean from decode-width cache hit rates instead of pinning
    /// a fixed preset (see `bias_auto_mod.Adaptive`); needs `cache_bias_auto` and a positive `cache_bias` start.
    cache_bias_adaptive: bool = false,
    /// Pre-opened checkpoint catalog to avoid re-reading `index.json` and shard headers.
    catalog: ?*const CheckpointCatalog = null,
    /// Optional visit-to-physical-layer schedule (`visit_layers[visit] = physical_layer`).
    /// When null (default), visits map 1:1 to physical layers (`0..layers.len - 1`) with zero extra allocations.
    visit_layers: ?[]const u16 = null,
    /// Router pick-key space classification for v4 `bias_auto` gap calibration and profile keying.
    score_kind: expert_bias_math.RouterScoreKind = .pre_softmax_logit,
    /// Preset-to-delta scale for `Adaptive.initForScale` (strictly `[verylow, high]`, never `max`).
    bias_scale: expert_bias_preset.CacheBiasScale = expert_bias_preset.CacheBiasScale.unified,
};

/// Every engine's lent decoder pools (`Engine.lentOutstanding`), the process's: a promise that outlives a lease counts
/// them in use (`gpu_mem.lentBytes`). Written only by `Engine.publishLent`.
pub const SharedState = cells.ExpertStreamSharedState;
pub const state_cell = cells.expert_stream_state_cell;
pub inline fn shared() *SharedState {
    return state_cell.get();
}
pub inline fn lentTotal() *std.atomic.Value(u64) {
    return &gpu_mem.shared().lent_total;
}
fn lentTotalPtr() *std.atomic.Value(u64) {
    return lentTotal();
}

/// Admission's own reading of what a release frees (`bills.admissionAvailableFor`), on either engine: the active bytes,
/// MLX's and the engine's, and the engine's free buffers it credits. A buffer that leaves those in use for the free ones
/// counts twice, since the read-back reuses it.
fn lentReading() i64 {
    return -@as(i64, @intCast(gpu_mem.activeBytes())) + @as(i64, @intCast(gpu_mem.engineFree()));
}

pub const Prepared = struct {
    allocator: std.mem.Allocator,
    gate: mlx.mlx_array = .{ .ctx = null },
    up: mlx.mlx_array = .{ .ctx = null },
    down: mlx.mlx_array = .{ .ctx = null },
    remapped: []u16,
    /// Pool slot index in `remapped_owner.remapped_pool` when `remapped` was served inline
    /// (zero heap allocation for `K <= 32`); `null` when heap-allocated via `allocator`.
    remapped_slot: ?u8 = null,
    remapped_owner: ?*Engine = null,
    raw_gate_up: mlx.mlx_array = .{ .ctx = null },
    raw_down: mlx.mlx_array = .{ .ctx = null },
    quant_raw: [quant.component_count]mlx.mlx_array = @splat(.{ .ctx = null }),
    quantized: bool = false,
    owns_quant_views: bool = false,
    workspace: bool = false,
    /// A rate-grouped layer's bank over the slabs, indexed by the global slot ids in `remapped`.
    ragged: ?*const Ragged = null,
    held: [HELD_MAX]?HeldLease = @splat(null),
    defer_to: ?*Engine = null,
    /// A split route's own bank (`ragged` points at it), freed with the route.
    split: ?*Ragged = null,
    /// A wide route's fill, read by `Engine.fillStaged`; one dropped before it ends is aborted.
    staged: ?*Staged = null,

    pub fn quantOperand(self: *const Prepared, c: quant.Component) mlx.mlx_array {
        return self.quant_raw[@backingInt(c)];
    }

    /// Releases all held slab leases immediately (retiring them to `.reclaimable`) instead of
    /// deferring them into `Engine.pending`. Use on synchronous CPU-only slab refill paths where
    /// no GPU kernel reads `self`.
    pub fn deinitImmediate(self: *Prepared) void {
        std.debug.assert(self.staged == null);
        self.defer_to = null;
        self.deinit();
    }

    pub fn freeRemapped(self: *Prepared) void {
        if (self.remapped_slot) |slot| {
            self.remapped_owner.?.releaseRemappedSlot(slot);
            self.remapped_slot = null;
            self.remapped_owner = null;
        } else {
            self.allocator.free(self.remapped);
        }
        self.remapped = &.{};
    }

    pub fn deinit(self: *Prepared) void {
        if (self.gate.ctx != null) _ = mlx.mlx_array_free(self.gate);
        if (self.up.ctx != null) _ = mlx.mlx_array_free(self.up);
        if (self.down.ctx != null) _ = mlx.mlx_array_free(self.down);
        if (self.raw_gate_up.ctx != null) _ = mlx.mlx_array_free(self.raw_gate_up);
        if (self.raw_down.ctx != null) _ = mlx.mlx_array_free(self.raw_down);
        if (self.owns_quant_views) for (self.quant_raw) |arr| {
            if (arr.ctx != null) _ = mlx.mlx_array_free(arr);
        };
        for (self.held) |entry| {
            const held = entry orelse continue;
            if (self.defer_to) |engine| {
                if (engine.deferReader(held)) continue;
            }
            held.slab.release(held.lease) catch {};
            held.slab.retire() catch {};
        }
        if (self.staged) |st| {
            if (!st.ended) if (self.defer_to) |engine| st.abort(engine.layers[st.layer].slabs, engine.grouped_union);
            st.destroy(self.allocator);
        }
        if (self.split) |bank| {
            bank.deinit();
            self.allocator.destroy(bank);
        }
        self.freeRemapped();
        self.* = undefined;
    }
};

/// Below this share of the routed rows kept, a drop's answers say nothing of the model's quality (`kept_share`).
const drop_quality_floor = 0.5;

pub const PickScore = prefetch_mod.PickScore;
pub const rankPicks = prefetch_mod.rankPicks;
pub const rankPicksBiased = prefetch_mod.rankPicksBiased;
pub const VisitTarget = prefetch_mod.VisitTarget;
pub const VisitSchedule = prefetch_mod.VisitSchedule;
pub const VisitSpecCache = prefetch_mod.VisitSpecCache;

pub const BiasSource = prefetch_ctl_mod.BiasSource;
pub const initPrefetchBiases = prefetch_ctl_mod.initPrefetchBiases;
pub const initPrefetchBiasesWithAnchors = prefetch_ctl_mod.initPrefetchBiasesWithAnchors;
pub const freePrefetchBiases = prefetch_ctl_mod.freePrefetchBiases;
pub const RouterScoreKind = expert_bias_math.RouterScoreKind;
pub const CacheBiasScale = expert_bias_preset.CacheBiasScale;
pub const BiasController = expert_bias_ctrl.BiasController;
pub const BiasReconfigureOptions = expert_bias_ctrl.ReconfigureOptions;

pub const Engine = struct {
    /// Cross-thread cooperative hosted decode tick counter, isolated on its own cache line.
    hosted_ticks_total: std.atomic.Value(u64) align(std.atomic.cache_line) = .init(0),

    allocator: std.mem.Allocator align(std.atomic.cache_line),
    geometry: Geometry,
    kept: ?KeptScales = null,
    drop_owned: ?*expert_usage.Drop = null,
    /// Per routed layer, the `[experts]` row a router adds to its logits so it never picks a dropped expert
    /// (`dropMask`), made on the first forward that asks.
    drop_masks: []mlx.mlx_array = &.{},
    /// The pack's `expert_usage.json` counts, `[routed layer][expert id]`: ranks what `warmCache` preloads.
    warm_usage: ?expert_usage.Usage = null,
    /// Kept scales already read from the SSD for every routed expert (`kept_scales_preloaded`).
    kept_scales_preloaded: bool = false,
    plan: plan_mod.CachePlan,
    /// `fillStats().bytes_read` already added to `expert_stats.process`.
    read_reported: u64 = 0,
    store: ExpertStore,
    layers: []LayerState,
    /// Optional owned visit-to-physical-layer schedule (`null` when visits map 1:1 to `layers`).
    visit_layers: ?[]u16 = null,
    /// Per-visit speculative pick cache (allocated only when `visit_layers != null`).
    visit_spec: VisitSpecCache = .{},
    s: mlx.mlx_stream,
    forward_count: u64 = 0,
    io_pool: ?*io_mod.FillPool = null,
    prefetcher: ?*Prefetcher = null,
    fds: []std.c.fd_t = &.{},
    union_slabs: []SlabOperand = &.{},
    /// The union workspace of the rate-grouped layers: sized for the largest of them. A resident pack makes it only
    /// while a layer is released (`borrowLayer`), sized for the layers that may be.
    grouped_union: []SlabOperand = &.{},
    union_elems: [3]usize = @splat(0),
    slab_imports: u64 = 0,
    fallback_imports: u64 = 0,
    fill_experts_total: u64 = 0,
    fill_bytes_total: u64 = 0,
    bulk_bytes_read: u64 = 0,
    fill_ns_total: u64 = 0,
    hosted_ns_forward: u64 = 0,
    hosted_overshoot_ns_forward: u64 = 0,
    hosted_ns_total: u64 = 0,
    /// Full cache copies a route took to be able to undo itself (`CacheUndo`).
    cache_snapshots: u64 = 0,
    /// The ages a hit-only resolve overwrote, kept between routes.
    age_log: std.ArrayList(AgedSlot) = .empty,
    /// Reused per-route buffers for host routes (`prepareSlab`, `prepareGrouped`, `prepareSplit`, `prepareBorrowed`).
    route_scratch: RouteScratch = .{},
    fill_scratch: FillScratch = .{},
    /// Inline fixed pool for decode `Prepared.remapped` (`K <= 32`), avoiding per-layer heap alloc/free.
    remapped_pool: [remapped_pool_slots][remapped_inline_cap]u16 = undefined,
    remapped_pool_free: std.atomic.Value(u32) = .init(std.math.maxInt(u32)),
    copy_ns_total: u64 = 0,
    copy_bytes_total: u64 = 0,
    /// Wide routes whose fill the caller staged (`prepareHostStaged`).
    staged_routes: u64 = 0,
    /// Last cumulative prefetch-claim counters handed to `refillCredit` and logged as per-forward `pfq=` deltas.
    pfq_last_total: u64 = 0,
    pfq_last_nowork: u64 = 0,
    pfq_last_fast: u64 = 0,
    pfq_last_inflight: u64 = 0,
    pfq_last_queued: u64 = 0,
    /// The next staged route marks the ranges its stages write instead of the slabs whole (`prepareHostStagedRanged`).
    range_marks: bool = false,
    /// Defer `splitBank` until `finishPrefillSplit` so `fill_marks` clear before `concatenate` reads the scale slabs.
    defer_split_bank: bool = false,
    /// When true (during `cooler_warm.warmServed` outside the billed `longest` request), routes remap uncached
    /// expert ids on the host to ready cached experts inside the same rate-group pool (or layer cache) and suppress
    /// speculative prefetch fills, eliminating throwaway SSD reads while keeping GPU kernels unchanged.
    warm_cache_only: bool = false,
    forward_clock: Clock,
    last: Breakdown = .{},
    route_linear: RouteClass = .{},
    route_full: RouteClass = .{},
    pending: [PENDING_READERS_MAX]?HeldLease = @splat(null),
    /// The first layer whose pool a prefill may release (`borrowLayer`), and where the bytes still lendable are
    /// published (`ModelConfig.expert_borrow_bytes`, read by admission on other threads).
    borrow_from: u16 = std.math.maxInt(u16),
    borrow_publish: ?*u64 = null,
    /// Where this engine's share of `lent_total` is published (`ModelConfig.expert_lent_bytes`).
    lent_publish: ?*u64 = null,
    /// This engine's share of `lent_total`, as last published.
    lent_published: u64 = 0,
    /// Routed ids the lossy pick replaced on rate-grouped layers, of the ids it saw (`swapGroupedMisses`).
    swapped_ids: u64 = 0,
    swap_seen_ids: u64 = 0,
    swap_reported_at: u64 = 0,
    /// Unified per-layer `bias_auto` v4 + `Adaptive` + `SUSHI_BIAS_PROFILE` controller.
    bias_ctrl: expert_bias_ctrl.BiasController = .{
        .allocator = std.heap.c_allocator,
        .layers = 0,
        .experts = 0,
        .score_kind = .pre_softmax_logit,
    },
    /// Lazily-cached per-layer `q05` bias anchors `(bias.ptr, b0)` for `issueRankedPrefetch`.
    prefetch_b0_ptrs: []usize = &.{},
    prefetch_b0_vals: []f32 = &.{},
    bias_logged: bool = false,
    /// `Options.cache_bias`: this load's, never another's (kept in sync with `bias_ctrl`).
    cache_bias: f32 = 0,
    cache_bias_label: ?[]const u8 = null,
    /// Optional per-layer override of `cache_bias` (mirror of `bias_ctrl.per_layer`, owned by `bias_ctrl`).
    cache_bias_per_layer: ?[]f32 = null,
    /// Model-intrinsic normalized router-gap ratios (`mean == 1.0`, mirror of `bias_ctrl.ratios`, owned by `bias_ctrl`).
    bias_auto_ratios: ?[]f32 = null,
    /// Live per-layer gap calibration (mirror of `bias_ctrl.calibrator`, owned by `bias_ctrl`).
    bias_auto: ?*bias_auto_mod.Calibrator = null,
    bias_auto_tick: u64 = 0,
    /// `--expert-cache-bias auto`: live target-mean controller fed by decode-width forwards (mirror of `bias_ctrl.adaptive`).
    bias_adaptive: ?bias_auto_mod.Adaptive = null,
    /// Set across load-time warmup (`model_load/warmup.zig`): synthetic warmup forwards never feed `bias_adaptive`.
    warming: bool = false,
    /// The auto profile's v4 cache key (`~/.sushi/cache/bias-auto/<key>.json`).
    bias_auto_key: u64 = 0,
    /// Active background load (`startAsyncResidentLoad` or `startAsyncWarmCache`); joined before use or in `deinit`.
    async_task: ?*AsyncTask = null,
    resident_pending: bool = false,
    warm_done_async: bool = false,
    /// Persistent background coordinator for overlapping prefill SSD fills (`startPrefillSplit` / `finishPrefillSplit`).
    prefill_task: ?*PrefillTask = null,
    prefill_prep: ?Prepared = null,
    prefill_spans: ?[]io_mod.FillSpan = null,

    pub const remapped_inline_cap: usize = 32;
    pub const remapped_pool_slots: usize = 32;

    pub const RemappedBuf = struct {
        slice: []u16,
        slot: ?u8,
    };

    pub fn allocRemapped(self: *Engine, len: usize) !RemappedBuf {
        if (len <= remapped_inline_cap) {
            var free = self.remapped_pool_free.load(.acquire);
            while (free != 0) {
                const slot: u5 = @intCast(@ctz(free));
                const next = free & ~(@as(u32, 1) << slot);
                if (self.remapped_pool_free.cmpxchgWeak(free, next, .acq_rel, .acquire)) |actual| {
                    free = actual;
                } else {
                    return .{ .slice = self.remapped_pool[slot][0..len], .slot = slot };
                }
            }
        }
        return .{ .slice = try self.allocator.alloc(u16, len), .slot = null };
    }

    pub fn releaseRemappedBuf(self: *Engine, buf: RemappedBuf) void {
        if (buf.slot) |slot| {
            self.releaseRemappedSlot(slot);
        } else {
            self.allocator.free(buf.slice);
        }
    }

    pub fn releaseRemappedSlot(self: *Engine, slot: u8) void {
        std.debug.assert(slot < remapped_pool_slots);
        const bit: u32 = @as(u32, 1) << @intCast(slot);
        const prev = self.remapped_pool_free.fetchOr(bit, .release);
        std.debug.assert((prev & bit) == 0);
    }

    pub const SpecRoute = spec_mod.SpecRoute;
    pub const GroupedSpec = spec_mod.GroupedSpec;
    pub const LayerPools = spec_mod.LayerPools;
    pub const DecodeOverlap = decode_overlap_mod.DecodeOverlap;
    pub const ResidentRoute = spec_mod.ResidentRoute;
    pub const AliasPlan = borrow_mod.AliasPlan;

    const Self = @This();
    const Prep = Prepared;
    const readLent = lentReading;
    const lent_ptr_fn = lentTotalPtr;

    const spec_ops = spec_mod.SpecFor(Self);
    const bulk_ops = bulk_mod.BulkFor(Self);
    const prepare_ops = prepare_mod.PrepareFor(struct {
        pub const Engine = Self;
        pub const Prepared = Prep;
        pub const copyKeptScale = bulk_ops.copyKeptScale;
        pub const keepRead = bulk_ops.keepRead;
    });
    const decode_overlap_ops = decode_overlap_mod.DecodeOverlapFor(struct {
        pub const Engine = Self;
        pub const Prepared = Prep;
        pub const ensurePrefillTask = prepare_ops.ensurePrefillTask;
        pub const copyKeptScale = bulk_ops.copyKeptScale;
        pub const keepRead = bulk_ops.keepRead;
    });
    const prefetch_ops = prefetch_ctl_mod.PrefetchCtlFor(Self);
    const borrow_ops = borrow_mod.BorrowFor(struct {
        pub const Engine = Self;
        pub const lentReading = readLent;
        pub const lentTotal = lent_ptr_fn;
        pub const buildResidentMap = bulk_ops.buildResidentMap;
    });

    pub fn pendingReaders(self: *const Engine) usize {
        var n: usize = 0;
        for (self.pending) |entry| {
            if (entry != null) n += 1;
        }
        return n;
    }

    pub fn drainPendingReaders(self: *Engine) void {
        for (&self.pending) |*entry| {
            const held = entry.* orelse continue;
            held.slab.release(held.lease) catch {};
            held.slab.retire() catch {};
            entry.* = null;
        }
    }

    fn deferReader(self: *Engine, held: HeldLease) bool {
        for (&self.pending) |*entry| {
            if (entry.* != null) continue;
            entry.* = held;
            return true;
        }
        return false;
    }

    pub fn initWithOptions(allocator: std.mem.Allocator, model_dir: []const u8, geometry: Geometry, requested_bytes: u64, s: mlx.mlx_stream, opts: Options) !Engine {
        const cat = opts.catalog orelse CheckpointCatalog.currentFor(model_dir);
        var store = if (cat) |c|
            try ExpertStore.openLayoutFromCatalog(allocator, c, geometry, opts.layout)
        else
            try ExpertStore.openLayout(allocator, model_dir, geometry, opts.layout);
        errdefer store.deinit();
        // Pair-major tiles are the pools' tile-major order; the pack order's pools cannot take them without a reshuffle back.
        if (store.quantized) |q| if (q.tile_order == .pair_major and !opts.tile_major) return error.TrellisTileOrderNeedsTileMajor;
        var sized = geometry;
        if (store.quantized) |*q| sized.shape = q.shape();
        const plan = try plan_mod.cachePlanBytesForGeometry(requested_bytes, sized, store.perExpertBytes());
        const auto_key = biasAutoKeyV4(model_dir, opts.score_kind, geometry.layers, geometry.experts, store.perExpertBytes());
        const allow_auto = !plan.resident and plan_mod.shared().pick_tolerance == 0;
        const allow_adaptive = !tp.on();
        var engine = Engine{
            .allocator = allocator,
            .geometry = geometry,
            .plan = plan,
            .store = store,
            .layers = &.{},
            .s = s,
            .forward_clock = Clock.init(),
            .bias_ctrl = expert_bias_ctrl.BiasController.init(allocator, .{
                .layers = geometry.layers,
                .experts = geometry.experts,
                .score_kind = opts.score_kind,
                .scale = opts.bias_scale,
                .target_delta = opts.cache_bias,
                .label = opts.cache_bias_label,
                .auto_calibrate = opts.cache_bias_auto,
                .adaptive = opts.cache_bias_adaptive,
                .auto_key = auto_key,
                .allow_auto = allow_auto,
                .allow_adaptive = allow_adaptive,
            }),
        };
        engine.syncMirrorsFromCtrl();
        errdefer {
            engine.syncCtrlFromMirrors();
            engine.bias_ctrl.deinit();
            engine.syncMirrorsFromCtrl();
        }
        if (engine.bias_ctrl.isEnvLocked()) {
            if (engine.bias_ctrl.per_layer) |pl| {
                log.info("expert-stream: per-layer cache bias profile from SUSHI_BIAS_PROFILE ({d} layers)\n", .{pl.len});
            }
        } else {
            if (opts.cache_bias_adaptive and opts.cache_bias_auto and allow_auto and opts.cache_bias > 0) {
                if (!allow_adaptive) {
                    log.warn("expert-stream: cache bias adaptive disabled under tensor parallelism; keeping fixed target {d:.2}\n", .{engine.cache_bias});
                } else if (engine.bias_ctrl.adaptive) |ad| {
                    log.info("expert-stream: cache bias adaptive: start target {d:.2}, bounds [{d:.2}, {d:.2}]\n", .{ ad.target, ad.floor, ad.ceiling });
                }
            }
            if (engine.bias_ctrl.ratios) |ratios| {
                log.info("expert-stream: cache bias auto ({s}): loaded cached v4 per-layer ratio profile ({d} layers, target mean {d:.2})\n", .{ engine.cache_bias_label orelse "preset", ratios.len, engine.cache_bias });
            } else if (engine.bias_ctrl.calibrator != null) {
                log.info("expert-stream: cache bias auto ({s}): calibrating v4 per-layer router gaps ({d} layers x {d} samples)\n", .{ engine.cache_bias_label orelse "preset", geometry.layers, bias_auto_mod.samples_per_layer });
            }
        }
        errdefer engine.releaseSlabs();
        errdefer engine.age_log.deinit(allocator);
        errdefer engine.route_scratch.deinit(allocator);
        errdefer engine.fill_scratch.deinit(allocator);
        errdefer if (engine.visit_layers) |vl| allocator.free(vl);
        errdefer engine.visit_spec.deinit(allocator);
        const fds = try allocator.alloc(std.c.fd_t, engine.store.fileCount());
        for (fds, 0..) |*fd, i| fd.* = engine.store.fdAt(i);
        engine.fds = fds;
        const max_span_padded = try std.math.add(u64, engine.store.maxSpanBytes(), @as(u64, @intCast(io_mod.pageSize())));
        const min_bounce: usize = std.math.cast(usize, try io_mod.checkedPageRoundUp(max_span_padded)) orelse return error.Overflow;
        const bounce_cap = @max(opts.bounce_size, min_bounce);
        const coalesce_max = @max(COALESCE_MAX, @as(u64, bounce_cap));
        engine.io_pool = try io_mod.FillPool.create(allocator, .{
            .workers = opts.io_workers,
            .bounce_cap = bounce_cap,
            .coalesce_max = coalesce_max,
        });
        const before_fallback = io_mod.shared().fallback_imports.load(.monotonic);
        const layers = try allocator.alloc(LayerState, geometry.layers);
        for (layers) |*layer| layer.* = .{ .cache = GroupCache.empty(allocator) };
        engine.layers = layers;
        var initialized: usize = 0;
        errdefer {
            // The layers' slabs go before the layers: the outer `releaseSlabs` finds none left.
            engine.releaseSlabs();
            for (layers[0..initialized]) |*layer| if (layer.active) layer.cache.deinit();
            engine.layers = &.{};
            allocator.free(layers);
        }
        if (opts.visit_layers) |vl| {
            if (vl.len > std.math.maxInt(u16) + 1) return error.InvalidVisitSchedule;
            for (vl) |layer_idx| if (layer_idx >= geometry.layers) return error.InvalidVisitSchedule;
            engine.visit_layers = try allocator.dupe(u16, vl);
            engine.visit_spec = try VisitSpecCache.init(allocator, vl.len);
        }
        const allot = if (plan.resident) null else try store_mod.profiledAllotForVisits(allocator, model_dir, &engine.store, geometry, plan, opts.visit_layers);
        defer if (allot) |bytes| allocator.free(bytes);
        const policy_env = cache_mod.policyFromEnv();
        if (policy_env.unknown) |bad| {
            log.warn("expert-stream: unknown SUSHI_EXPERT_CACHE_POLICY={s}, using slru\n", .{bad});
        }
        const cache_policy = policy_env.policy;
        if (!plan.resident and policy_env.explicit) {
            log.info("[expert-stream] cache eviction policy: {s}\n", .{@tagName(cache_policy)});
        }
        var any_uniform = false;
        for (layers, 0..) |*layer, layer_index| {
            initialized += 1;
            if (!engine.store.hasExpertLayer(@intCast(layer_index))) continue;
            if (engine.store.quantized) |*q| if (q.groupsOf(@intCast(layer_index))) |groups| {
                const grouped = try allocator.create(GroupedLayer);
                const layer_allot = if (plan.resident)
                    groups.allBytes(geometry.hidden, geometry.intermediate)
                else if (allot) |bytes| bytes[layer_index] else @as(u64, plan.slots_per_layer) * plan.expert_bytes;
                grouped.* = GroupedLayer.initWithPolicy(allocator, groups.*, geometry.hidden, geometry.intermediate, layer_allot, opts.tile_major, q.tile_order == .pair_major, cache_policy) catch |err| {
                    allocator.destroy(grouped);
                    return err;
                };
                layer.* = .{ .cache = GroupCache.empty(allocator), .grouped = grouped, .active = true };
                var per_group: [quant.rate_group_limit]u32 = undefined;
                @memcpy(per_group[0..groups.count], grouped.slots[0..groups.count]);
                layer.slabs = try slabs_mod.createGroupedSlabs(allocator, grouped, per_group[0..groups.count], grouped.cache_slots, s, null);
                engine.slab_imports += slabs_mod.presentSlabCount(layer.slabs);
                continue;
            };
            any_uniform = true;
            const cache = try GroupCache.initWithPolicy(allocator, plan.slots_per_layer, geometry.experts, cache_policy);
            layer.* = .{ .cache = cache, .active = true };
            layer.slabs = try slabs_mod.createSlabSetAt(allocator, &engine.store, @intCast(layer_index), plan.slots_per_layer, s);
            engine.slab_imports += slabs_mod.presentSlabCount(layer.slabs);
        }
        // The grouped layers share one union workspace, each projection sized for the layer that needs most of it.
        var widest: ?*const GroupedLayer = null;
        var union_elems: [3]usize = @splat(0);
        for (layers) |*layer| if (layer.grouped) |g| {
            widest = g;
            var every: [quant.rate_group_limit]u32 = undefined;
            for (every[0..g.groups.count], 0..) |*dst, gi| dst.* = g.groups.keptOf(gi);
            for (0..3) |pi| union_elems[pi] = @max(union_elems[pi], g.trellisElems(pi, every[0..g.groups.count]));
        };
        if ((any_uniform or widest == null) and !geometry.union_within_cache) {
            engine.union_slabs = try slabs_mod.createSlabSet(allocator, &engine.store, geometry.kept(), s);
            engine.slab_imports += slabs_mod.presentSlabCount(engine.union_slabs);
        }
        engine.union_elems = union_elems;
        if (widest != null and !plan_mod.makesGroupedUnion(geometry, plan.resident)) {
            for (layers) |*layer| if (layer.grouped) |g| try g.buildCacheBank(s, layer.slabs);
        } else if (widest) |shape| {
            engine.grouped_union = try slabs_mod.createGroupedSlabs(allocator, shape, null, geometry.kept(), s, union_elems);
            engine.slab_imports += slabs_mod.presentSlabCount(engine.grouped_union);
            for (layers) |*layer| if (layer.grouped) |g| try g.buildBanks(s, layer.slabs, engine.grouped_union);
        }
        engine.fallback_imports = io_mod.shared().fallback_imports.load(.monotonic) - before_fallback;
        var min_slots: u32 = plan.slots_per_layer;
        var max_slots: u32 = plan.slots_per_layer;
        if (allot != null) {
            min_slots = std.math.maxInt(u32);
            max_slots = 0;
            for (layers) |*layer| if (layer.grouped) |g| {
                min_slots = @min(min_slots, g.cache_slots);
                max_slots = @max(max_slots, g.cache_slots);
            };
        }
        if (plan.resident) {
            if (opts.defer_resident_load) {
                engine.resident_pending = true;
            } else {
                const load_clock = @import("load_clock.zig");
                const cache_t0 = load_clock.now();
                defer load_clock.cacheDone(cache_t0);
                try bulk_ops.loadResident(&engine);
            }
        }
        if (plan_mod.pickInertLine(plan.resident, plan_mod.shared().pick_tolerance)) |line| log.warn("{s}\n", .{line});
        var split_buf: [96]u8 = undefined;
        log.info("{s}", .{plan_mod.cacheSplitLine(&split_buf, allot != null, min_slots, max_slots)});
        if (geometry.drop) |d| {
            engine.drop_owned = opts.drop_owned;
            log.info("[expert-drop] n={d} per layer, {d} experts, {d:.2} GB not loaded, list from {s}\n", .{
                d.n, @as(u64, d.n) * plan_mod.moeLayerCount(geometry), @as(f64, @floatFromInt(engine.droppedBytes())) / 1e9, d.source,
            });
            const speed_only = d.kept_share < drop_quality_floor;
            log.info("[expert-drop] the kept experts held {d:.1}% of the routed rows the list counts{s}; a layer past its {d} keeps every expert\n", .{
                d.kept_share * 100, if (speed_only) ": its answers are a speed reading only, never a quality one" else "", d.rows.len,
            });
            if (d.moved != 0) log.info("[expert-drop] {d} experts kept to leave each rate group one, a less-used expert dropped in each place\n", .{d.moved});
        } else engine.drop_owned = opts.drop_owned;
        if (!plan.resident) engine.warm_usage = plan_mod.readWarmUsage(allocator, model_dir, plan_mod.moeLayerCount(geometry), geometry.experts);
        log.info("[expert-stream] cache {d:.3} GB, {d} slots/layer, workspace {d:.3} GB, bounce {d:.3} GB, fallback_imports={d}\n", .{
            @as(f64, @floatFromInt(plan.cache_bytes)) / 1e9,
            plan.slots_per_layer,
            @as(f64, @floatFromInt(plan.workspace_bytes)) / 1e9,
            @as(f64, @floatFromInt(plan.bounce_bytes)) / 1e9,
            engine.fallback_imports,
        });
        expert_stats.shared().process.engine(true, plan.cache_bytes);
        return engine;
    }

    fn releaseSlabs(self: *Engine) void {
        // A bank's arrays alias the slabs, so they go first.
        for (self.layers) |*layer| if (layer.grouped) |grouped| {
            grouped.deinitBanks();
            grouped.deinitCaches();
            self.allocator.destroy(grouped);
            layer.grouped = null;
        };
        for (self.layers) |*layer| {
            layer.freeSpecMaps();
            if (layer.resident_map.ctx != null) _ = mlx.mlx_array_free(layer.resident_map);
            layer.resident_map = .{ .ctx = null };
            if (layer.starved.len != 0) self.allocator.free(layer.starved);
            layer.starved = &.{};
            if (layer.spec_host.len != 0) self.allocator.free(layer.spec_host);
            layer.spec_host = &.{};
            for (layer.slabs) |*operand| operand.destroy(self.allocator, self.s);
            if (layer.slabs.len != 0) self.allocator.free(layer.slabs);
            layer.slabs = &.{};
            if (layer.alias_slices.len != 0) self.allocator.free(layer.alias_slices);
            layer.alias_slices = &.{};
            layer.aliased = false;
            if (layer.saved.len != 0) self.allocator.free(layer.saved);
            layer.saved = &.{};
        }
        for (self.union_slabs) |*operand| operand.destroy(self.allocator, self.s);
        if (self.union_slabs.len != 0) self.allocator.free(self.union_slabs);
        self.union_slabs = &.{};
        for (self.grouped_union) |*operand| operand.destroy(self.allocator, self.s);
        if (self.grouped_union.len != 0) self.allocator.free(self.grouped_union);
        self.grouped_union = &.{};
        if (self.io_pool) |pool| pool.destroy();
        self.io_pool = null;
        if (self.fds.len != 0) self.allocator.free(self.fds);
        self.fds = &.{};
    }

    fn abortAsyncTask(self: *Engine) void {
        const task = self.async_task orelse return;
        task.thread.join();
        if (!task.err.ok) log.warn("[expert-stream] background {s} fill ended in {s}; the engine is being torn down\n", .{ @tagName(task.kind), task.err.err_ptr[0..task.err.err_len] });
        self.allocator.destroy(task);
        self.async_task = null;
    }

    /// Mirrors `bias_ctrl` into legacy compatibility fields kept for untouched Wave B3 callers.
    fn syncMirrorsFromCtrl(self: *Engine) void {
        self.cache_bias = self.bias_ctrl.target_delta;
        self.cache_bias_label = self.bias_ctrl.label;
        self.cache_bias_per_layer = self.bias_ctrl.per_layer;
        self.bias_auto_ratios = self.bias_ctrl.ratios;
        self.bias_auto = self.bias_ctrl.calibrator;
        self.bias_auto_tick = self.bias_ctrl.auto_tick;
        self.bias_adaptive = self.bias_ctrl.adaptive;
        self.warming = self.bias_ctrl.warming;
        self.bias_auto_key = self.bias_ctrl.auto_key;
        self.bias_logged = self.bias_ctrl.engaged_logged;
    }

    /// Pulls any direct legacy mirror writes (e.g. `settings_api.zig` prior to Wave B3 or unit tests)
    /// back into `bias_ctrl` so ownership and state stay single-sourced with zero double-free.
    fn syncCtrlFromMirrors(self: *Engine) void {
        if (self.bias_ctrl.layers == 0 and self.geometry.layers > 0) {
            self.bias_ctrl.allocator = self.allocator;
            self.bias_ctrl.layers = self.geometry.layers;
            self.bias_ctrl.experts = self.geometry.experts;
        }
        self.bias_ctrl.target_delta = self.cache_bias;
        self.bias_ctrl.label = self.cache_bias_label;
        self.bias_ctrl.per_layer = self.cache_bias_per_layer;
        self.bias_ctrl.ratios = self.bias_auto_ratios;
        self.bias_ctrl.calibrator = self.bias_auto;
        self.bias_ctrl.auto_tick = self.bias_auto_tick;
        self.bias_ctrl.adaptive = self.bias_adaptive;
        self.bias_ctrl.warming = self.warming;
        self.bias_ctrl.auto_key = self.bias_auto_key;
        self.bias_ctrl.engaged_logged = self.bias_logged;
    }

    /// Effective dimensionless cache-bias tolerance `delta >= 0` for `layer_index` (`0` when bias is off).
    pub fn layerDelta(self: *const Engine, layer_index: usize) f32 {
        if (self.bias_ctrl.isEnvLocked()) {
            if (self.cache_bias_per_layer) |bl| {
                if (layer_index < bl.len) return bl[layer_index];
            }
            return self.bias_ctrl.layerDelta(layer_index);
        }
        if (!(self.cache_bias > 0)) return 0;
        if (self.cache_bias_per_layer) |bl| {
            if (layer_index < bl.len) return bl[layer_index];
        }
        return self.cache_bias;
    }

    /// Legacy alias of `layerDelta` for existing callers.
    pub fn layerBias(self: *const Engine, layer_index: usize) f32 {
        return self.layerDelta(layer_index);
    }

    /// Transactional, OOM-safe cache-bias reconfiguration delegating to `BiasController.reconfigure`.
    pub fn reconfigureCacheBias(self: *Engine, opts: expert_bias_ctrl.ReconfigureOptions) error{ EnvProfileLocked, OutOfMemory }!void {
        self.syncCtrlFromMirrors();
        var eff = opts;
        if (self.plan.resident or plan_mod.shared().pick_tolerance > 0) eff.allow_auto = false;
        if (tp.on()) eff.allow_adaptive = false;
        try self.bias_ctrl.reconfigure(eff);
        self.syncMirrorsFromCtrl();
    }

    /// Records decode-width router scores (`scores`, optional `bias` + `b0`) into `BiasController` v4
    /// using dimensionless `math.criticalDeltaGap`.
    pub fn biasAutoSampleDelta(self: *Engine, layer: usize, scores: []const f32, bias: ?[]const f32, b0: f32, experts: usize) void {
        self.syncCtrlFromMirrors();
        self.bias_ctrl.recordSamples(layer, scores, bias, b0, experts);
        self.syncMirrorsFromCtrl();
    }

    /// Router sample for `--expert-cache-bias auto` (`Hook.gap_sample`): delegates to `biasAutoSampleDelta`
    /// with `bias = null, b0 = 0` (exact for `.pre_softmax_logit` routers such as Qwen 4).
    pub fn biasAutoSample(self: *Engine, layer: usize, values: []const f32, experts: usize) void {
        self.biasAutoSampleDelta(layer, values, null, 0.0, experts);
    }

    fn biasAutoKeyV4(model_dir: []const u8, score_kind: expert_bias_math.RouterScoreKind, layers: u16, experts: u16, per_expert_bytes: u64) u64 {
        const io = std.Io.Threaded.global_single_threaded.io();
        var path: [std.fs.max_path_bytes]u8 = undefined;
        if (std.Io.Dir.cwd().realPathFile(io, model_dir, &path)) |n| {
            return bias_auto_mod.keyV4(path[0..n], score_kind, layers, experts, per_expert_bytes);
        } else |_| {
            var trimmed = model_dir;
            while (trimmed.len > 1 and trimmed[trimmed.len - 1] == '/') trimmed = trimmed[0 .. trimmed.len - 1];
            return bias_auto_mod.keyV4(trimmed, score_kind, layers, experts, per_expert_bytes);
        }
    }

    pub fn biasAutoActive(self: *Engine, layer: usize) bool {
        self.syncCtrlFromMirrors();
        const had_cal = self.bias_ctrl.calibrator != null;
        const layer_full = layer >= self.layers.len or !self.layers[layer].active or self.layers[layer].resident_map.ctx != null;
        const active = self.bias_ctrl.shouldSample(layer, layer_full);
        if (had_cal and self.bias_ctrl.calibrator == null) {
            log.warn("expert-stream: --expert-cache-bias auto: router gaps never completed, keeping the scalar penalty\n", .{});
        }
        self.syncMirrorsFromCtrl();
        return active;
    }

    /// Applies the calibrated v4 per-layer ratio profile once every routed layer is full; keeps the scalar otherwise.
    pub fn applyBiasAuto(self: *Engine) void {
        self.syncCtrlFromMirrors();
        const applied = self.bias_ctrl.tryApplyCalibrated(true);
        self.syncMirrorsFromCtrl();
        if (applied) {
            if (self.cache_bias_per_layer) |scaled| {
                var mean: f32 = 0;
                for (scaled) |v| mean += v;
                log.info("expert-stream: cache bias auto ({s}): applied v4 per-layer profile ({d} layers, mean {d:.2})\n", .{ self.cache_bias_label orelse "preset", scaled.len, mean / @as(f32, @floatFromInt(scaled.len)) });
            }
        }
    }

    pub fn deinit(self: *Engine) void {
        self.abortAsyncTask();
        prepare_ops.stopPrefillTask(self);
        expert_stats.shared().process.engine(false, self.plan.cache_bytes);
        borrow_ops.publishLent(self, 0);
        prefetch_ops.stopPrefetch(self);
        self.syncCtrlFromMirrors();
        self.bias_ctrl.deinit();
        self.syncMirrorsFromCtrl();
        if (self.prefetch_b0_ptrs.len != 0) self.allocator.free(self.prefetch_b0_ptrs);
        self.prefetch_b0_ptrs = &.{};
        if (self.prefetch_b0_vals.len != 0) self.allocator.free(self.prefetch_b0_vals);
        self.prefetch_b0_vals = &.{};
        self.drainPendingReaders();
        self.releaseSlabs();
        for (self.layers) |*layer| if (layer.active) layer.cache.deinit();
        self.allocator.free(self.layers);
        if (self.visit_layers) |vl| self.allocator.free(vl);
        self.visit_layers = null;
        self.visit_spec.deinit(self.allocator);
        self.age_log.deinit(self.allocator);
        self.route_scratch.deinit(self.allocator);
        self.fill_scratch.deinit(self.allocator);
        self.store.deinit();
        for (self.drop_masks) |m| if (m.ctx != null) {
            _ = mlx.mlx_array_free(m);
        };
        if (self.drop_masks.len != 0) self.allocator.free(self.drop_masks);
        if (self.drop_owned) |d| {
            d.deinit();
            self.allocator.destroy(d);
        }
        if (self.warm_usage) |*u| u.deinit();
        if (self.kept) |*k| k.deinit(self.allocator);
        self.* = undefined;
    }

    pub fn keepScales(self: *Engine) !void {
        return bulk_ops.keepScales(self);
    }

    pub fn preloadKeptScales(self: *Engine) !void {
        return bulk_ops.preloadKeptScales(self);
    }

    pub fn droppedBytes(self: *const Engine) u64 {
        return spec_ops.droppedBytes(self);
    }

    pub fn cacheSlotBytes(self: *const Engine, layer: u16, slot: u16, component: Component) []u8 {
        return self.cacheSlotBytesAt(layer, slot, @backingInt(component));
    }

    pub fn cacheSlotBytesAt(self: *const Engine, layer: u16, slot: u16, ci: usize) []u8 {
        if (layer >= self.layers.len or !self.layers[layer].active or self.layers[layer].grouped != null or ci >= self.layers[layer].slabs.len)
            return &.{};
        return self.layers[layer].slabs[ci].slotBytes(slot);
    }

    pub fn unionSlotBytes(self: *const Engine, position: u16, component: Component) []u8 {
        return self.unionSlotBytesAt(position, @backingInt(component));
    }

    pub fn unionSlotBytesAt(self: *const Engine, position: u16, ci: usize) []u8 {
        return self.union_slabs[ci].slotBytes(position);
    }

    pub fn slotReady(self: *const Engine, layer: u16, slot: u16) bool {
        return layer < self.layers.len and self.layers[layer].active and self.layers[layer].grouped == null and self.layers[layer].cache.ready[slot];
    }

    pub fn warmSlotsPerLayer(self: *const Engine) u16 {
        return plan_mod.warmSlotCount(self.plan.slots_per_layer);
    }

    pub fn noteRoute(self: *Engine, layer: u16, full_attn: bool, detail: RouteDetail) void {
        if (layer < self.layers.len) {
            self.layers[layer].stats.host_sync_ns +|= detail.totalNs();
            self.layers[layer].stats.host_routes += 1;
        }
        if (full_attn) self.route_full.add(detail) else self.route_linear.add(detail);
    }

    pub fn routeProbeActive(self: *const Engine) bool {
        const next = self.forward_count + 1;
        return next <= 3 or next % BREAKDOWN_EVERY == BREAKDOWN_EVERY / 2;
    }

    /// Routes of every layer whose picks the host read (`noteRoute`) since the engine began.
    pub fn hostRoutes(self: *const Engine) u64 {
        var n: u64 = 0;
        for (self.layers) |*layer| n += layer.stats.host_routes;
        return n;
    }

    pub fn setIoPoolJobHookForTest(self: *Engine, hook: ?*const anyopaque) void {
        comptime std.debug.assert(@import("build_options").test_seams);
        self.io_pool.?.job_hook = if (hook) |p| @ptrCast(@alignCast(p)) else null;
    }

    pub fn noteExpertCompute(self: *Engine, layer: u16, nanoseconds: u64) void {
        if (layer < self.layers.len) self.layers[layer].stats.compute_ns += nanoseconds;
    }

    pub fn pickState(self: *Engine, layer: u16, cached_out: []bool) ?[]u8 {
        if (layer >= self.layers.len or self.layers[layer].grouped != null) return null;
        const cache = &self.layers[layer].cache;
        cache.cachedMask(cached_out);
        return cache.swap_starved;
    }

    pub fn layerHits(self: *const Engine, layer: u16) u64 {
        return if (layer < self.layers.len) self.layers[layer].stats.hits else 0;
    }

    pub fn layerUnionMembers(self: *const Engine, layer: u16) u64 {
        return if (layer < self.layers.len) self.layers[layer].stats.union_members else 0;
    }

    pub fn beginForward(self: *Engine) void {
        // Reset per-forward traces before `clearEncodeHolds`: the waste an aborted forward's unharvested
        // parked reads leave behind must land in this forward's trace, not leak from the previous one.
        for (self.layers) |*layer| {
            layer.stats = .{};
            layer.route_trace = .{};
        }
        if (self.prefetcher) |pf| {
            pf.clearEncodeHolds();
            pf.resetClaimed();
        }
        self.route_linear = .{};
        self.route_full = .{};
        self.hosted_ns_forward = 0;
        self.hosted_overshoot_ns_forward = 0;
        self.forward_clock = Clock.init();
    }

    /// Every fill since boot, the serving pool's and the prefetcher's.
    pub fn fillStats(self: *const Engine) io_mod.FillStats {
        var out: io_mod.FillStats = if (self.io_pool) |p| p.stats() else .{};
        if (self.prefetcher) |pf| {
            out.addInPlace(pf.pool.stats());
        }
        out.addInPlace(.{
            .bytes_read = self.bulk_bytes_read,
            .bytes_issued = self.bulk_bytes_read,
        });
        return out;
    }

    pub fn breakdown(self: *const Engine) Breakdown {
        return self.last;
    }

    pub fn finishForward(self: *Engine, rows: usize) void {
        self.forward_count += 1;
        const wall_ns = self.forward_clock.lap() -| self.hosted_overshoot_ns_forward;
        // Drop encode holds and drain Phase-2 unadmitted waste before harvesting so both land in this
        // forward's signals before the next beginForward clears the traces.
        if (self.prefetcher) |pf| {
            pf.clearEncodeHolds();
            pf.drainLandedWaste();
        }
        var acc = Breakdown{
            .forward = self.forward_count,
            .rows = rows,
            .wall_ns = wall_ns,
            .hosted_ns = self.hosted_ns_forward,
            .route_linear = self.route_linear,
            .route_full = self.route_full,
            .probe = self.route_full.x_wait_ns + self.route_linear.x_wait_ns > 0,
        };
        for (self.layers) |layer| {
            acc.fill_bytes += layer.stats.fill_bytes;
            acc.route_ns += layer.stats.host_sync_ns;
            acc.fill_ns += layer.stats.fill_ns;
            acc.compute_ns += layer.stats.compute_ns;
            acc.hits += layer.stats.hits;
            acc.union_members += layer.stats.union_members;
            acc.copy_ns += layer.stats.copy_ns;
            acc.unions += layer.stats.unions;
            acc.pf_hit += layer.stats.pf_hit;
            acc.pf_wasted += layer.stats.pf_wasted;
            acc.pf_late += layer.stats.pf_late;
        }
        // Anything still sitting in a route trace at forward end (unrouted layers' claims, the encode-hold
        // waste above) belongs to this forward's prefetch signals — not to the next forward's harvest.
        for (self.layers) |*layer| {
            const tr = layer.route_trace.take();
            acc.pf_hit += tr.pf_hit;
            acc.pf_wasted += tr.pf_wasted;
            acc.pf_late += tr.pf_late;
        }
        self.last = acc;
        const read_total = self.fillStats().bytes_read;
        expert_stats.shared().process.recordForward(.{ .wall_ns = wall_ns, .routes = acc.union_members, .hits = acc.hits, .fill_bytes = acc.fill_bytes, .fill_ns = acc.fill_ns, .ssd_read_bytes = read_total -| self.read_reported });
        self.read_reported = read_total;
        // `--expert-cache-bias auto`: feed decode-width hit accounting (`decode_max_rows` = `DECODE_ROWS_MAX`)
        // into `BiasController` and walk the target mean strictly inside `[verylow, high]`.
        // Warmup and warm-clamped forwards are synthetic, so their rates must never mutate or log adjustments.
        self.syncCtrlFromMirrors();
        if (!self.warm_cache_only) {
            if (self.bias_ctrl.onDecodeForward(rows, acc.hits, acc.union_members)) |new_target| {
                self.syncMirrorsFromCtrl();
                const ema_pct = if (self.bias_ctrl.adaptive) |ad| ad.ema * 100 else 0;
                log.info("expert-stream: cache bias adaptive: target mean {d:.2} (hits EMA {d:.1}%)\n", .{ new_target, ema_pct });
            } else {
                self.syncMirrorsFromCtrl();
            }
        }
        var pfq_fast: u64 = 0;
        var pfq_inflight: u64 = 0;
        var pfq_nowork: u64 = 0;
        if (self.prefetcher) |pf| {
            const claims_total_now = pf.claims_total.load(.monotonic);
            const claims_nowork_now = pf.claims_nowork.load(.monotonic);
            const claims_fast_now = pf.claims_fast_hit.load(.monotonic);
            const claims_inflight_now = pf.claims_hit_inflight.load(.monotonic);
            const jobs_queued_now = pf.jobs_queued.load(.monotonic);
            pfq_fast = claims_fast_now -| self.pfq_last_fast;
            pfq_inflight = claims_inflight_now -| self.pfq_last_inflight;
            pfq_nowork = claims_nowork_now -| self.pfq_last_nowork;
            if (pf.refillCredit(wall_ns, acc.fill_bytes, .{
                .hit = acc.pf_hit,
                .wasted = acc.pf_wasted,
                .late = acc.pf_late,
                .claims = claims_total_now -| self.pfq_last_total,
                .nowork = pfq_nowork,
                .jobs_queued = jobs_queued_now -| self.pfq_last_queued,
            })) |adj| {
                log.info("[expert-stream] prefetch auto: credit {d:.0}% -> {d:.0}% (waste {d:.1}%, late {d:.2}%, cover {d:.0}%)\n", .{ adj.from, adj.to, adj.waste * 100, adj.late * 100, adj.cover * 100 });
            }
            self.pfq_last_total = claims_total_now;
            self.pfq_last_nowork = claims_nowork_now;
            self.pfq_last_fast = claims_fast_now;
            self.pfq_last_inflight = claims_inflight_now;
            self.pfq_last_queued = jobs_queued_now;
        }
        // A load whose every expert is resident streams nothing: its breakdown is all zeros, shown only at debug level.
        if (!log.isDebug() and self.allResident()) return;
        const scheduled = self.forward_count <= 2 or self.forward_count % BREAKDOWN_EVERY == 0;
        // At debug level every prefill chunk gets its line: a chunk is one forward, so the schedule would skip them.
        if (!scheduled and !acc.probe and !(rows > 64 and log.isDebug())) return;
        const fill_seconds = @as(f64, @floatFromInt(acc.fill_ns)) / 1e9;
        const fills = self.fillStats();
        log.info("[expert-stream] forward={d} rows={d} wall_ms={d:.1} route_ms={d:.1} fill_ms={d:.1} compute_ms={d:.1} other_ms={d:.1} fill_gb={d:.3} fill_gbps={d:.2} fill_bytes_per_row={d} hits={d}/{d} slab_leaks={d} copy_ms={d:.1} unions={d} staged_routes={d} bounced_gb={d:.3} reshuffled_gb={d:.3} reads={d} reads_direct={d} issued_gb={d:.3} pread_s={d:.2} fill_s={d:.2} pf={d}/{d}/{d} pfq={d}/{d}/{d}\n", .{
            acc.forward,
            acc.rows,
            @as(f64, @floatFromInt(acc.wall_ns)) / 1e6,
            @as(f64, @floatFromInt(acc.route_ns)) / 1e6,
            @as(f64, @floatFromInt(acc.fill_ns)) / 1e6,
            @as(f64, @floatFromInt(acc.compute_ns)) / 1e6,
            @as(f64, @floatFromInt(acc.otherNs())) / 1e6,
            @as(f64, @floatFromInt(acc.fill_bytes)) / 1e9,
            if (fill_seconds > 0) @as(f64, @floatFromInt(acc.fill_bytes)) / 1e9 / fill_seconds else 0,
            acc.fill_bytes / @max(rows, 1),
            acc.hits,
            acc.union_members,
            slabs_mod.shared().slab_release_timeouts.load(.monotonic),
            @as(f64, @floatFromInt(acc.copy_ns)) / 1e6,
            acc.unions,
            self.staged_routes,
            @as(f64, @floatFromInt(fills.bytes_bounced)) / 1e9,
            @as(f64, @floatFromInt(fills.bytes_reshuffled)) / 1e9,
            fills.reads_issued,
            fills.reads_direct,
            @as(f64, @floatFromInt(fills.bytes_issued)) / 1e9,
            @as(f64, @floatFromInt(fills.pread_ns)) / 1e9,
            @as(f64, @floatFromInt(self.fill_ns_total)) / 1e9,
            acc.pf_hit,
            acc.pf_wasted,
            acc.pf_late,
            pfq_fast,
            pfq_inflight,
            pfq_nowork,
        });
        log.info("[expert-stream] route forward={d} rows={d} probe={} linear n={d} build_ms={d:.2} xwait_ms={d:.2} idswait_ms={d:.2} read_ms={d:.2} full n={d} build_ms={d:.2} xwait_ms={d:.2} idswait_ms={d:.2} read_ms={d:.2}\n", .{
            acc.forward,
            acc.rows,
            acc.probe,
            acc.route_linear.layers,
            @as(f64, @floatFromInt(acc.route_linear.build_ns)) / 1e6,
            @as(f64, @floatFromInt(acc.route_linear.x_wait_ns)) / 1e6,
            @as(f64, @floatFromInt(acc.route_linear.ids_wait_ns)) / 1e6,
            @as(f64, @floatFromInt(acc.route_linear.read_ns)) / 1e6,
            acc.route_full.layers,
            @as(f64, @floatFromInt(acc.route_full.build_ns)) / 1e6,
            @as(f64, @floatFromInt(acc.route_full.x_wait_ns)) / 1e6,
            @as(f64, @floatFromInt(acc.route_full.ids_wait_ns)) / 1e6,
            @as(f64, @floatFromInt(acc.route_full.read_ns)) / 1e6,
        });
    }

    pub fn specRoute(self: *Engine, layer_index: u16) !?SpecRoute {
        return spec_ops.specRoute(self, layer_index);
    }

    pub fn specGrouped(self: *Engine, layer_index: u16) !?GroupedSpec {
        return spec_ops.specGrouped(self, layer_index);
    }

    pub fn tryConfirmSpecHit(self: *Engine, layer_index: u16, occurrences: []const u16, map: []const i32) bool {
        return spec_ops.tryConfirmSpecHit(self, layer_index, occurrences, map);
    }

    pub fn fixSpecMaps(self: *Engine) !void {
        return spec_ops.fixSpecMaps(self);
    }

    pub fn cacheMapHost(self: *Engine, layer_index: u16) !?[]const i32 {
        return spec_ops.cacheMapHost(self, layer_index);
    }

    pub fn fillPackedBiasHost(self: *Engine, layer_index: u16, base_bias: []const f32, b0: f32, out_packed: []f32) !bool {
        return spec_ops.fillPackedBiasHost(self, layer_index, base_bias, b0, out_packed);
    }

    pub fn cachePenalty(self: *Engine, layer_index: u16) !?mlx.mlx_array {
        return spec_ops.cachePenalty(self, layer_index);
    }

    pub fn cachePenaltyHost(self: *Engine, layer_index: u16, out: []f32) !bool {
        return spec_ops.cachePenaltyHost(self, layer_index, out);
    }

    /// The distinct experts one route may ask for: a layer's cache slots.
    pub fn slotsPerLayer(self: *const Engine) u16 {
        return self.plan.slots_per_layer;
    }

    pub fn layerPools(self: *const Engine, layer_index: u16) LayerPools {
        return spec_ops.layerPools(self, layer_index);
    }

    pub fn routeMayOverflow(self: *const Engine, layer_index: u16, picks: usize) bool {
        return spec_ops.routeMayOverflow(self, layer_index, picks);
    }

    pub fn prepareDry(self: *Engine, layer_index: u16, occurrences: []const u16, workspace: bool) !Prepared {
        return prepare_ops.prepareDry(self, layer_index, occurrences, workspace);
    }

    pub fn prepareDrySplit(self: *Engine, layer_index: u16, occurrences: []const u16) !Prepared {
        return prepare_ops.prepareDrySplit(self, layer_index, occurrences);
    }

    pub fn prepareHost(self: *Engine, layer_index: u16, occurrences: []const u16) !Prepared {
        return prepare_ops.prepareHost(self, layer_index, occurrences);
    }

    pub fn canDecodeOverlap(self: *const Engine, layer_index: u16) bool {
        return decode_overlap_ops.canDecodeOverlap(self, layer_index);
    }

    pub fn beginDecodeOverlap(self: *Engine, layer_index: u16, occurrences: []const u16) !?DecodeOverlap {
        return decode_overlap_ops.beginDecodeOverlap(self, layer_index, occurrences);
    }

    pub fn finishDecodeOverlap(self: *Engine, ov: *DecodeOverlap) !Prepared {
        return decode_overlap_ops.finishDecodeOverlap(self, ov);
    }

    pub fn prepareHostWide(self: *Engine, layer_index: u16, occurrences: []const u16) !Prepared {
        return prepare_ops.prepareHostWide(self, layer_index, occurrences);
    }

    pub fn startPrefillSplit(self: *Engine, layer_index: u16) !void {
        return prepare_ops.startPrefillSplit(self, layer_index);
    }

    pub fn finishPrefillSplit(self: *Engine, occurrences: []const u16) !Prepared {
        return prepare_ops.finishPrefillSplit(self, occurrences);
    }

    pub fn finishPrefillSplitOn(self: *Engine, occurrences: []const u16, s: mlx.mlx_stream) !Prepared {
        return prepare_ops.finishPrefillSplitOn(self, occurrences, s);
    }

    pub fn cancelPrefillSplit(self: *Engine) void {
        prepare_ops.cancelPrefillSplit(self);
    }

    pub fn startPrefetch(self: *Engine, credit: PrefetchCredit) !void {
        return prefetch_ops.startPrefetch(self, credit);
    }

    pub fn startPrefetchWithProbe(
        self: *Engine,
        tag: []const u8,
        pct: u8,
        auto: bool,
        lead_rows: u8,
        check_targets_zero: bool,
    ) ?ProbeReading {
        return prefetch_ops.startPrefetchWithProbe(self, tag, pct, auto, lead_rows, check_targets_zero);
    }

    pub const logPrefetchOn = prefetch_ctl_mod.logPrefetchOn;

    pub fn visitSchedule(self: *const Engine) VisitSchedule {
        return prefetch_ops.visitSchedule(self);
    }

    pub fn visitCount(self: *const Engine) usize {
        return prefetch_ops.visitCount(self);
    }

    pub fn visitLayer(self: *const Engine, visit: usize) ?u16 {
        return prefetch_ops.visitLayer(self, visit);
    }

    pub fn setVisitSchedule(self: *Engine, visit_layers: ?[]const u16) !void {
        return prefetch_ops.setVisitSchedule(self, visit_layers);
    }

    pub fn issueRankedPrefetch(
        self: *Engine,
        comptime mode: PickScore,
        s: mlx.mlx_stream,
        pred_layer: usize,
        pred_logits: mlx.mlx_array,
        bias: []const f32,
        top_k: usize,
        prefetch_n: u8,
        prefetch_m: u8,
    ) void {
        prefetch_ops.issueRankedPrefetch(self, mode, s, pred_layer, pred_logits, bias, top_k, prefetch_n, prefetch_m);
    }

    pub fn canPrefetch(self: *const Engine, layer: u16) bool {
        return prefetch_ops.canPrefetch(self, layer);
    }

    pub fn prefetchable(self: *const Engine, layer: u16) bool {
        return prefetch_ops.prefetchable(self, layer);
    }

    pub fn prefetchTargets(self: *const Engine, lead: usize) usize {
        return prefetch_ops.prefetchTargets(self, lead);
    }

    /// Drops every sample synthetic warm forwards fed: user traffic restarts learning from the configured target.
    pub fn resetBiasAdaptive(self: *Engine) void {
        self.syncCtrlFromMirrors();
        self.bias_ctrl.resetAdaptive();
        self.syncMirrorsFromCtrl();
    }

    /// Suppresses `bias_adaptive` and gap sampling while load-time warmup runs synthetic forwards; leaving warmup
    /// resets the controller and per-layer profile back to the configured starting target.
    pub fn setWarming(self: *Engine, on: bool) void {
        self.syncCtrlFromMirrors();
        self.bias_ctrl.setWarmup(on);
        self.syncMirrorsFromCtrl();
    }

    /// Canonical warmup-guard alias (`BiasController.setWarmup`).
    pub fn setBiasWarmup(self: *Engine, on: bool) void {
        self.setWarming(on);
    }

    pub fn setWarmCacheOnly(self: *Engine, on: bool) void {
        // Leaving the warm clamp restarts the adaptive controller: warmup's decode-width rounds run on
        // synthetic prompts whose hit rates must not seed the live EMA.
        if (!on and self.warm_cache_only) {
            self.resetBiasAdaptive();
        }
        prefetch_ops.setWarmCacheOnly(self, on);
    }

    pub fn prefetch(self: *Engine, layer: u16, cand: []const u16, score: []const f32, rows: usize, n: usize, m: usize) void {
        prefetch_ops.prefetch(self, layer, cand, score, rows, n, m);
    }

    pub fn prefetchVisit(self: *Engine, visit: usize, cand: []const u16, score: []const f32, rows: usize, n: usize, m: usize) void {
        prefetch_ops.prefetchVisit(self, visit, cand, score, rows, n, m);
    }

    pub fn prefetchPending(self: *const Engine, layer: u16) bool {
        return prefetch_ops.prefetchPending(self, layer);
    }

    pub fn prefetchWait(self: *Engine, layer: u16) void {
        prefetch_ops.prefetchWait(self, layer);
    }

    pub fn prefetchDetachForEncode(self: *Engine, layer: u16) void {
        prefetch_ops.prefetchDetachForEncode(self, layer);
    }

    pub fn prefetchClaimSpec(self: *Engine, layer: u16, occurrences: []const u16, map: []const i32) void {
        prefetch_ops.prefetchClaimSpec(self, layer, occurrences, map);
    }

    pub fn prefetchClaimRoute(self: *Engine, layer: u16, occurrences: []const u16) void {
        prefetch_ops.prefetchClaimRoute(self, layer, occurrences);
    }

    pub fn prefetchQuiesce(self: *Engine) void {
        prefetch_ops.prefetchQuiesce(self);
    }

    pub fn prefetchCacheMap(self: *Engine, layer_index: u16, delta_out: *f32) ?[]const i32 {
        return prefetch_ops.prefetchCacheMap(self, layer_index, delta_out);
    }

    pub fn prefetchPenalty(self: *Engine, layer_index: u16, out: []f32) bool {
        return prefetch_ops.prefetchPenalty(self, layer_index, out);
    }

    pub fn expertReadBytes(self: *const Engine, layer: u16, expert: u16) u64 {
        return prefetch_ops.expertReadBytes(self, layer, expert);
    }

    pub fn cancelFills(self: *Engine) void {
        prefetch_ops.cancelFills(self);
    }

    pub fn probeReadRate(self: *Engine) !ProbeReading {
        return prefetch_ops.probeReadRate(self);
    }

    pub fn canBulkFillGrouped(self: *const Engine) bool {
        return bulk_ops.canBulkFillGrouped(self);
    }

    pub fn startAsyncWarmCache(self: *Engine) !void {
        return bulk_ops.startAsyncWarmCache(self);
    }

    pub fn awaitAsyncWarmCache(self: *Engine) !void {
        return bulk_ops.awaitAsyncWarmCache(self);
    }

    pub fn startAsyncResidentLoad(self: *Engine) !void {
        return bulk_ops.startAsyncResidentLoad(self);
    }

    pub fn awaitAsyncResidentLoad(self: *Engine) !void {
        return bulk_ops.awaitAsyncResidentLoad(self);
    }

    pub fn warmCache(self: *Engine) !void {
        return bulk_ops.warmCache(self);
    }

    pub fn logPrefetchStats(self: *const Engine) void {
        if (self.prefetcher) |pf| {
            log.info("[expert-stream] prefetch: {d} jobs queued, {d} read {d} experts ({d} skipped, {d} stale-dropped, {d} detached, {d} fast-hit, {d} joined [{d} parked]) in {d:.1} ms, the host waited {d:.1} ms for them\n", .{ pf.jobs_queued.load(.monotonic), pf.jobs_run.load(.monotonic), pf.experts_read.load(.monotonic), pf.experts_skipped.load(.monotonic), pf.jobs_stale_dropped.load(.monotonic), pf.claims_detached_encode.load(.monotonic), pf.claims_fast_hit.load(.monotonic), pf.claims_hit_inflight.load(.monotonic), pf.claims_parked_harvest.load(.monotonic), @as(f64, @floatFromInt(pf.job_ns.load(.monotonic))) / 1e6, @as(f64, @floatFromInt(pf.host_wait_ns.load(.monotonic))) / 1e6 });
        }
    }

    pub fn stopPrefetcher(self: *Engine) void {
        if (self.prefetcher) |pf| {
            pf.stop();
            self.prefetcher = null;
        }
    }

    /// Replaces the running prefetcher's credit. When `credit.max_bps <= 0`, reuses the existing
    /// finite positive `max_bps` probed at load time (returns `false` when no prefetcher or valid
    /// `max_bps` exists).
    pub fn setPrefetchCredit(self: *Engine, credit: PrefetchCredit) bool {
        const pf = self.prefetcher orelse return false;
        const io = std.Io.Threaded.global_single_threaded.io();
        pf.mu.lockUncancelable(io);
        defer pf.mu.unlock(io);
        var next = credit;
        if (!(next.max_bps > 0)) {
            if (!(pf.credit.max_bps > 0 and std.math.isFinite(pf.credit.max_bps))) return false;
            next.max_bps = pf.credit.max_bps;
        }
        pf.credit = next;
        return true;
    }

    /// Thread-safe snapshot of the running prefetcher's credit, or `null` when stopped.
    pub fn prefetchCredit(self: *const Engine) ?PrefetchCredit {
        const pf = self.prefetcher orelse return null;
        const io = std.Io.Threaded.global_single_threaded.io();
        pf.mu.lockUncancelable(io);
        defer pf.mu.unlock(io);
        return pf.credit;
    }

    pub fn attachTestFillPool(self: *Engine) !void {
        std.debug.assert(self.io_pool == null);
        self.io_pool = try io_mod.FillPool.create(self.allocator, .{ .workers = 1, .bounce_cap = 64 * 1024, .coalesce_max = prefetch_mod.COALESCE_MAX });
    }

    pub fn destroyTestFillPool(self: *Engine) void {
        if (self.io_pool) |pool| {
            pool.destroy();
            self.io_pool = null;
        }
    }

    pub fn poolBytes(self: *const Engine, li: u16) u64 {
        return borrow_ops.poolBytes(self, li);
    }

    pub fn isBorrowed(self: *const Engine, li: u16) bool {
        return borrow_ops.isBorrowed(self, li);
    }

    pub fn borrowableBytes(self: *const Engine) u64 {
        return borrow_ops.borrowableBytes(self);
    }

    pub fn unionBytes(self: *const Engine) u64 {
        return borrow_ops.unionBytes(self);
    }

    pub fn unionPending(self: *const Engine) u64 {
        return borrow_ops.unionPending(self);
    }

    pub fn dropUnion(self: *Engine) void {
        borrow_ops.dropUnion(self);
    }

    pub fn swapGroupedMisses(self: *Engine, li: u16, ids: []u16, scores: []const f32, tolerance: f32, k: usize) !u32 {
        return spec_ops.swapGroupedMisses(self, li, ids, scores, tolerance, k);
    }

    pub fn layerFitsAll(self: *const Engine, li: u16) bool {
        return spec_ops.layerFitsAll(self, li);
    }

    pub fn layerAllKeptReady(self: *const Engine, li: u16) bool {
        return spec_ops.layerAllKeptReady(self, li);
    }

    pub fn layerResident(self: *const Engine, li: u16) bool {
        return spec_ops.layerResident(self, li);
    }

    pub fn allResident(self: *const Engine) bool {
        return spec_ops.allResident(self);
    }

    pub fn residentRoute(self: *const Engine, li: u16) ?ResidentRoute {
        return spec_ops.residentRoute(self, li);
    }

    pub fn publishBorrowable(self: *Engine) void {
        borrow_ops.publishBorrowable(self);
    }

    pub fn lentOutstanding(self: *const Engine) u64 {
        return borrow_ops.lentOutstanding(self);
    }

    pub fn borrowLayer(self: *Engine, li: u16) !u64 {
        return borrow_ops.borrowLayer(self, li);
    }

    pub fn healReleased(self: *Engine) !void {
        return borrow_ops.healReleased(self);
    }

    pub fn lentBytes(self: *const Engine, li: u16) u64 {
        return borrow_ops.lentBytes(self, li);
    }

    pub fn restoreLayer(self: *Engine, li: u16) !void {
        return borrow_ops.restoreLayer(self, li);
    }

    pub fn aliasPlan(self: *const Engine, borrow_from: u16, budget: ?u64) AliasPlan {
        return borrow_ops.aliasPlan(self, borrow_from, budget);
    }

    pub fn installAliasedLayers(self: *Engine, borrow_from: u16, tail: []align(io_mod.align_bytes) u8) !usize {
        return borrow_ops.installAliasedLayers(self, borrow_from, tail);
    }

    pub fn acquireAliasLease(self: *Engine) !void {
        return borrow_ops.acquireAliasLease(self);
    }

    pub fn releaseAliasLease(self: *Engine) !void {
        return borrow_ops.releaseAliasLease(self);
    }

    pub fn unaliasToOwnedPools(self: *Engine) !void {
        return borrow_ops.unaliasToOwnedPools(self);
    }

    pub fn releaseAliasedLayers(self: *Engine) void {
        borrow_ops.releaseAliasedLayers(self);
    }

    pub fn dropMask(self: *Engine, layer: u16, dtype: mlx.mlx_dtype) !?mlx.mlx_array {
        return spec_ops.dropMask(self, layer, dtype);
    }

    pub fn isDropped(self: *const Engine, layer: u16, expert: u16) bool {
        return spec_ops.isDropped(self, layer, expert);
    }

    pub fn prepareHostStaged(self: *Engine, layer_index: u16, occurrences: []const u16) !Prepared {
        return prepare_ops.prepareHostStaged(self, layer_index, occurrences);
    }

    pub fn fillStaged(self: *Engine, p: *Prepared, ctx: *anyopaque, ready: *const fn (ctx: *anyopaque, group: usize) anyerror!void) !void {
        return prepare_ops.fillStaged(self, p, ctx, ready);
    }

    pub fn prepareHostStagedRanged(self: *Engine, layer_index: u16, occurrences: []const u16) !Prepared {
        return prepare_ops.prepareHostStagedRanged(self, layer_index, occurrences);
    }

    pub fn stageScales(self: *Engine, p: *Prepared) !void {
        return prepare_ops.stageScales(self, p);
    }

    pub fn stageBank(self: *Engine, p: *Prepared) !*const Ragged {
        return prepare_ops.stageBank(self, p);
    }

    pub fn stageBankOn(self: *Engine, p: *Prepared, s: mlx.mlx_stream) !*const Ragged {
        if (p.ragged) |bank| return bank;
        const st = p.staged orelse return error.Dsv41StqLayerNotGrouped;
        const bank = try prepare_ops.splitBank(self, st.gl, st.overflow[0..st.groups], s);
        p.ragged = bank;
        p.split = bank;
        return bank;
    }

    pub fn stageGroup(self: *Engine, p: *Prepared, g: usize) !void {
        return prepare_ops.stageGroup(self, p, g);
    }

    /// Publishes and leases a staged route once all required scale and group stages have completed;
    /// aborts cleanly with `error.StagedFillIncomplete` if called prematurely.
    pub fn stageEnd(self: *Engine, p: *Prepared) !void {
        return prepare_ops.stageEnd(self, p);
    }

    pub const noReady = prepare_mod.noReady;
};
