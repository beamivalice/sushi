const std = @import("std");
const test_note = @import("test_note.zig");
const fixtures = @import("expert_stream_fixtures_test.zig");
const expert_stats = @import("expert_stats.zig");
const fill_marks = @import("fill_marks.zig");
const mlx = @import("mlx.zig");
const core = @import("tensor/core.zig");
const gpu_mem = @import("gpu_mem.zig");
const log = @import("log.zig");
const io_mod = @import("expert_io.zig");
const io_util = @import("io_util.zig");
const kernels = @import("expert_bf16_kernels.zig");
pub const quant = @import("expert_quant.zig");
const plan_mod = @import("expert_plan.zig");
const sushi_exl3 = @import("sushi_exl3");
const expert_usage = @import("expert_usage.zig");
const prefetch_plan = @import("prefetch_plan.zig");
const catalog_mod = @import("checkpoint_catalog.zig");
const cache_mod = @import("expert_stream/cache.zig");
const metrics = @import("expert_stream/metrics.zig");
const store_mod = @import("expert_stream/store.zig");
const slabs_mod = @import("expert_stream/slabs.zig");
const txn_mod = @import("expert_stream/txn.zig");
const prefetch_mod = @import("expert_stream/prefetch.zig");

const CheckpointCatalog = catalog_mod.CheckpointCatalog;
const PrefetchCredit = prefetch_plan.PrefetchCredit;
const Ragged = sushi_exl3.Ragged;
const Geometry = quant.Geometry;
const GroupCache = cache_mod.GroupCache;
const GroupResolution = cache_mod.GroupResolution;
const RouteScratch = cache_mod.RouteScratch;
const CacheSnapshot = cache_mod.CacheSnapshot;
const AgedSlot = cache_mod.AgedSlot;
const Clock = metrics.Clock;
const RouteDetail = metrics.RouteDetail;
const RouteClass = metrics.RouteClass;
const Breakdown = metrics.Breakdown;
const LayerStats = metrics.LayerStats;
const BREAKDOWN_EVERY = metrics.BREAKDOWN_EVERY;
const Component = store_mod.Component;
const ExpertStore = store_mod.ExpertStore;
const SlabOperand = slabs_mod.SlabOperand;
const HeldLease = slabs_mod.HeldLease;
const ScaleRead = slabs_mod.ScaleRead;
const KeptScales = slabs_mod.KeptScales;
const GroupedLayer = slabs_mod.GroupedLayer;
const LayerState = slabs_mod.LayerState;
const FusedViews = slabs_mod.FusedViews;
const rate_groups_pool = slabs_mod.rate_groups_pool;
const HELD_MAX = slabs_mod.HELD_MAX;
const PENDING_READERS_MAX = slabs_mod.PENDING_READERS_MAX;
const FillScratch = txn_mod.FillScratch;
const Staged = txn_mod.Staged;
const FillTxn = txn_mod.FillTxn;
const AliasTransaction = txn_mod.AliasTransaction;
const Prefetcher = prefetch_mod.Prefetcher;
const PrefillTask = prefetch_mod.PrefillTask;
const AsyncTask = prefetch_mod.AsyncTask;
const ProbeReading = prefetch_mod.ProbeReading;
const FILL_WORKERS = prefetch_mod.FILL_WORKERS;
const COALESCE_MAX = prefetch_mod.COALESCE_MAX;
const probe_widths = prefetch_mod.probe_widths;
const probe_ns = prefetch_mod.probe_ns;

/// Cooperative fill-wait yield hook armed by the scheduler around a streamed model's prefill or decode forward.
/// When an SSD fill is in flight and another resident model has ready narrow decoding slots, the inference thread
/// suspends the active execution context and runs hosted narrow decode ticks of that other model until the fill
/// completes or no ready hosted slots remain. Zero overhead when unarmed or when `has_ready` returns false.
pub const FillWaitHook = struct {
    ctx: *anyopaque,
    host_model: usize,
    has_ready: *const fn (*anyopaque, usize) bool,
    /// Runs one hosted narrow decode tick of another model and returns its wall-clock duration in nanoseconds,
    /// or null if no eligible hosted slot ran.
    yield_tick: *const fn (*anyopaque, usize) ?u64,
    /// Reports wall-clock nanoseconds by which hosted ticks extended a fill wait past the background SSD read.
    note_overshoot: ?*const fn (*anyopaque, u64) void = null,
};

pub const FillWaitGuard = struct {
    prev: ?FillWaitHook,

    pub fn end(self: FillWaitGuard) void {
        active_fill_wait_hook = self.prev;
    }
};

threadlocal var active_fill_wait_hook: ?FillWaitHook = null;

pub fn armFillWaitHook(hook: FillWaitHook) FillWaitGuard {
    const prev = active_fill_wait_hook;
    active_fill_wait_hook = hook;
    return .{ .prev = prev };
}

pub fn activeFillWaitHook() ?FillWaitHook {
    return active_fill_wait_hook;
}

pub const Options = struct {
    io_workers: usize = FILL_WORKERS,
    bounce_size: usize = 64 * 1024 * 1024,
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
    /// Pre-opened checkpoint catalog to avoid re-reading `index.json` and shard headers.
    catalog: ?*const CheckpointCatalog = null,
    /// Optional visit-to-physical-layer schedule (`visit_layers[visit] = physical_layer`).
    /// When null (default), visits map 1:1 to physical layers (`0..layers.len - 1`) with zero extra allocations.
    visit_layers: ?[]const u16 = null,
};

/// Every engine's lent decoder pools (`Engine.lentOutstanding`), the process's: a promise that outlives a lease counts
/// them in use (`gpu_mem.lentBytes`). Written only by `Engine.publishLent`.
pub var lent_total: std.atomic.Value(u64) align(std.atomic.cache_line) = .init(0);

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
        self.allocator.free(self.remapped);
        self.* = undefined;
    }
};

/// Below this share of the routed rows kept, a drop's answers say nothing of the model's quality (`kept_share`).
const drop_quality_floor = 0.5;

pub const PickScore = prefetch_mod.PickScore;
pub const rankPicks = prefetch_mod.rankPicks;
pub const VisitTarget = prefetch_mod.VisitTarget;
pub const VisitSchedule = prefetch_mod.VisitSchedule;
pub const VisitSpecCache = prefetch_mod.VisitSpecCache;

/// Host bias source for `initPrefetchBiases`.
pub const BiasSource = union(enum) {
    skip,
    tensor: mlx.mlx_array,
    zeros: usize,
};

/// Evaluates per-layer router bias tensors into contiguous host `[]f32` slices in `out`,
/// skipping already-populated entries and zero-filling `.zeros` entries.
pub fn initPrefetchBiases(
    gpa: std.mem.Allocator,
    s: mlx.mlx_stream,
    sources: []const BiasSource,
    out: []?[]f32,
) !void {
    std.debug.assert(sources.len == out.len);
    const layer_ids = try gpa.alloc(usize, sources.len);
    defer gpa.free(layer_ids);
    const bfs = try gpa.alloc(mlx.mlx_array, sources.len);
    defer gpa.free(bfs);
    var count: usize = 0;
    defer for (bfs[0..count]) |a| {
        _ = mlx.mlx_array_free(a);
    };

    for (sources, 0..) |src, l| {
        if (out[l] != null) continue;
        switch (src) {
            .skip => {},
            .zeros => |n| {
                const z = try gpa.alloc(f32, n);
                @memset(z, 0);
                out[l] = z;
            },
            .tensor => |arr| {
                var casted = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(casted);
                try mlx.check(mlx.mlx_astype(&casted, arr, .float32, s));
                var contig = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(contig);
                try mlx.check(mlx.mlx_contiguous(&contig, casted, false, s));
                bfs[count] = contig;
                layer_ids[count] = l;
                count += 1;
            },
        }
    }
    if (count == 0) return;
    const vec = mlx.mlx_vector_array_new_data(bfs.ptr, count);
    defer _ = mlx.mlx_vector_array_free(vec);
    try mlx.check(mlx.mlx_eval(vec));
    for (layer_ids[0..count], bfs[0..count]) |l, bf| {
        const raw = try mlx.hostResult(f32, bf, null);
        out[l] = try gpa.dupe(f32, raw);
    }
}

/// Frees all host router-bias slices allocated by `initPrefetchBiases`.
pub fn freePrefetchBiases(gpa: std.mem.Allocator, biases: []?[]f32) void {
    for (biases) |*slot| {
        if (slot.*) |b| gpa.free(b);
        slot.* = null;
    }
}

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
    copy_ns_total: u64 = 0,
    copy_bytes_total: u64 = 0,
    /// Wide routes whose fill the caller staged (`prepareHostStaged`).
    staged_routes: u64 = 0,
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
    bias_logged: bool = false,
    /// `Options.cache_bias`: this load's, never another's.
    cache_bias: f32 = 0,
    cache_bias_label: ?[]const u8 = null,
    /// Active background load (`startAsyncResidentLoad` or `startAsyncWarmCache`); joined before use or in `deinit`.
    async_task: ?*AsyncTask = null,
    resident_pending: bool = false,
    warm_done_async: bool = false,
    /// Persistent background coordinator for overlapping prefill SSD fills (`startPrefillSplit` / `finishPrefillSplit`).
    prefill_task: ?*PrefillTask = null,
    prefill_prep: ?Prepared = null,
    prefill_spans: ?[]io_mod.FillSpan = null,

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
        if (store.quantized) |q| if (q.tile_order == .pair_major and !opts.tile_major) return error.Exl3TileOrderNeedsTileMajor;
        var sized = geometry;
        if (store.quantized) |*q| sized.shape = q.shape();
        const plan = try plan_mod.cachePlanBytesForGeometry(requested_bytes, sized, store.perExpertBytes());
        var engine = Engine{
            .allocator = allocator,
            .geometry = geometry,
            .plan = plan,
            .store = store,
            .layers = &.{},
            .s = s,
            .forward_clock = Clock.init(),
            .cache_bias = opts.cache_bias,
            .cache_bias_label = opts.cache_bias_label,
        };
        errdefer engine.releaseSlabs();
        errdefer engine.age_log.deinit(allocator);
        errdefer engine.route_scratch.deinit(allocator);
        errdefer engine.fill_scratch.deinit(allocator);
        errdefer if (engine.visit_layers) |vl| allocator.free(vl);
        errdefer engine.visit_spec.deinit(allocator);
        const fds = try allocator.alloc(std.c.fd_t, engine.store.fileCount());
        for (fds, 0..) |*fd, i| fd.* = engine.store.fdAt(i);
        engine.fds = fds;
        engine.io_pool = try io_mod.FillPool.create(allocator, .{
            .workers = opts.io_workers,
            .bounce_cap = opts.bounce_size,
            .coalesce_max = COALESCE_MAX,
        });
        const before_fallback = io_mod.fallback_imports.load(.monotonic);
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
        var any_uniform = false;
        for (layers, 0..) |*layer, layer_index| {
            initialized += 1;
            if (!engine.store.hasExpertLayer(@intCast(layer_index))) continue;
            if (engine.store.quantized) |*q| if (q.groupsOf(@intCast(layer_index))) |groups| {
                const grouped = try allocator.create(GroupedLayer);
                const layer_allot = if (plan.resident)
                    groups.allBytes(geometry.hidden, geometry.intermediate)
                else if (allot) |bytes| bytes[layer_index] else @as(u64, plan.slots_per_layer) * plan.expert_bytes;
                grouped.* = GroupedLayer.init(allocator, groups.*, geometry.hidden, geometry.intermediate, layer_allot, opts.tile_major, q.tile_order == .pair_major) catch |err| {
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
            layer.* = .{ .cache = try GroupCache.init(allocator, plan.slots_per_layer, geometry.experts), .active = true };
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
        engine.fallback_imports = io_mod.fallback_imports.load(.monotonic) - before_fallback;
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
                try engine.loadResident();
            }
        }
        if (plan_mod.pickInertLine(plan.resident, plan_mod.pick_tolerance)) |line| log.warn("{s}\n", .{line});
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
        expert_stats.process.engine(true, plan.cache_bytes);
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
        if (task.err) |e| log.warn("[expert-stream] background {s} fill ended in {s}; the engine is being torn down\n", .{ @tagName(task.kind), @errorName(e) });
        self.allocator.destroy(task);
        self.async_task = null;
    }

    pub fn deinit(self: *Engine) void {
        self.abortAsyncTask();
        self.stopPrefillTask();
        expert_stats.process.engine(false, self.plan.cache_bytes);
        self.publishLent(0);
        self.stopPrefetch();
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

    /// From here on the scales of an expert read from the SSD stay in host memory (`KeptScales`).
    pub fn keepScales(self: *Engine) !void {
        if (self.kept != null) return;
        const entries = try self.allocator.alloc(?[]u8, @as(usize, self.geometry.layers) * self.geometry.experts);
        @memset(entries, null);
        self.kept = .{ .entries = entries, .experts = self.geometry.experts };
    }

    /// Copies scale component `ci` of `expert` to `dst` from the kept ones; false where none is kept, and the
    /// caller reads it. Marks `txn.markIoStarted()` before writing whenever `writes_cache` is true so rollback
    /// never restores the pre-fill cache map over overwritten bytes.
    fn copyKeptScale(self: *Engine, txn: *FillTxn, writes_cache: bool, layer: u16, expert: u16, ci: usize, dst: []u8) bool {
        const k = &(self.kept orelse return false);
        const entry = k.at(layer, expert).* orelse return false;
        if (writes_cache) txn.markIoStarted();
        var at: usize = 0;
        for (0..ci) |cj| {
            if (cj % 3 != 0) at += self.store.spanAt(layer, expert, cj).len;
        }
        io_util.fastCopy(dst, entry[at..][0..dst.len]);
        if (ci == 1) k.served += 1;
        return true;
    }

    /// Preloads every routed grouped expert's scale vectors into `kept` once (`0.68 GB` of the streamed budget), so a
    /// streamed decode's misses copy them from host memory instead of reading them off the SSD. Resident packs never
    /// miss, so this is a no-op for them; an entry is kept only where the store holds each scale component on its own
    /// contiguous offset. Atomic on error: OOM or I/O failure leaves `kept` and its counters untouched.
    pub fn preloadKeptScales(self: *Engine) !void {
        const k = &(self.kept orelse return);
        if (self.kept_scales_preloaded or self.plan.resident) return;
        if (self.store.quantized == null or self.fds.len == 0) {
            self.kept_scales_preloaded = true;
            return;
        }
        const Owned = struct { bytes: []u8, entry: *?[]u8 };
        var owners: std.ArrayList(Owned) = .empty;
        defer owners.deinit(self.allocator);
        var reads: std.ArrayList(io_mod.BatchRead) = .empty;
        defer reads.deinit(self.allocator);
        errdefer for (owners.items) |owned| self.allocator.free(owned.bytes);

        for (self.layers, 0..) |layer, li| {
            if (!layer.active or layer.grouped == null) continue;
            const layer_index: u16 = @intCast(li);
            for (0..self.geometry.experts) |e| {
                const expert: u16 = @intCast(e);
                if (self.isDropped(layer_index, expert)) continue;
                const entry = k.at(layer_index, expert);
                if (entry.* != null) continue;
                var lens: [quant.component_count]usize = @splat(0);
                var total: usize = 0;
                var usable = true;
                for (0..quant.component_count) |ci| {
                    if (ci % 3 == 0) continue;
                    if (!self.store.componentPresent(ci)) continue;
                    const source = self.store.spanAt(layer_index, expert, ci);
                    if (source.strided != null) {
                        usable = false;
                        break;
                    }
                    lens[ci] = @intCast(source.len);
                    total += @intCast(source.len);
                }
                if (!usable or total == 0) continue;
                const bytes = try self.allocator.alloc(u8, total);
                owners.append(self.allocator, .{ .bytes = bytes, .entry = entry }) catch |err| {
                    self.allocator.free(bytes);
                    return err;
                };
                var at: usize = 0;
                for (0..quant.component_count) |ci| {
                    if (ci % 3 == 0 or lens[ci] == 0) continue;
                    const source = self.store.spanAt(layer_index, expert, ci);
                    try reads.append(self.allocator, .{
                        .fd = self.fds[source.file],
                        .offset = source.offset,
                        .dst = bytes[at..][0..lens[ci]],
                    });
                    at += lens[ci];
                }
            }
        }
        if (reads.items.len != 0) {
            const batchReadLess = struct {
                fn less(_: void, a: io_mod.BatchRead, b: io_mod.BatchRead) bool {
                    if (a.fd != b.fd) return a.fd < b.fd;
                    return a.offset < b.offset;
                }
            }.less;
            std.mem.sort(io_mod.BatchRead, reads.items, {}, batchReadLess);
            const workers = if (self.io_pool) |p| p.opts.workers else FILL_WORKERS;
            try io_mod.preadBatch(self.allocator, reads.items, workers);
        }
        for (owners.items) |owned| {
            owned.entry.* = owned.bytes;
            k.bytes += owned.bytes.len;
            k.read += 1;
        }
        self.kept_scales_preloaded = true;
    }

    /// Keeps the scales `reads` name, which have landed.
    fn keepRead(self: *Engine, layer: u16, reads: []const ScaleRead) !void {
        const k = &(self.kept orelse return);
        for (reads) |r| {
            const entry = k.at(layer, r.expert);
            if (entry.* != null) continue;
            var total: usize = 0;
            for (r.dst) |d| total += d.len;
            const bytes = try self.allocator.alloc(u8, total);
            var at: usize = 0;
            for (r.dst) |d| {
                @memcpy(bytes[at..][0..d.len], d);
                at += d.len;
            }
            entry.* = bytes;
            k.bytes += total;
            k.read += 1;
        }
    }

    /// Bytes `--drop-expert` leaves unloaded: each dropped expert at its own rate group's size.
    pub fn droppedBytes(self: *const Engine) u64 {
        const d = self.geometry.drop orelse return 0;
        var total: u64 = 0;
        for (self.layers) |layer| {
            if (!layer.active) continue;
            if (layer.grouped) |gl| {
                for (0..gl.groups.count) |g| total += @as(u64, gl.groups.dropped[g]) * gl.expertBytes(g);
            } else total += @as(u64, d.n) * self.plan.expert_bytes;
        }
        return total;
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
        for (self.layers) |*layer| layer.stats = .{};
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
            const more = pf.pool.stats();
            out.bytes_read += more.bytes_read;
            out.bytes_bounced += more.bytes_bounced;
            out.bytes_reshuffled += more.bytes_reshuffled;
        }
        out.bytes_read += self.bulk_bytes_read;
        out.bytes_issued += self.bulk_bytes_read;
        return out;
    }

    pub fn breakdown(self: *const Engine) Breakdown {
        return self.last;
    }

    pub fn finishForward(self: *Engine, rows: usize) void {
        self.forward_count += 1;
        const wall_ns = self.forward_clock.lap() -| self.hosted_overshoot_ns_forward;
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
        }
        self.last = acc;
        const read_total = self.fillStats().bytes_read;
        expert_stats.process.recordForward(.{ .wall_ns = wall_ns, .routes = acc.union_members, .hits = acc.hits, .fill_bytes = acc.fill_bytes, .fill_ns = acc.fill_ns, .ssd_read_bytes = read_total -| self.read_reported });
        self.read_reported = read_total;
        if (self.prefetcher) |pf| pf.refillCredit(wall_ns, acc.fill_bytes);
        // A load whose every expert is resident streams nothing: its breakdown is all zeros, shown only at debug level.
        if (!log.isDebug() and self.allResident()) return;
        const scheduled = self.forward_count <= 2 or self.forward_count % BREAKDOWN_EVERY == 0;
        // At debug level every prefill chunk gets its line: a chunk is one forward, so the schedule would skip them.
        if (!scheduled and !acc.probe and !(rows > 64 and log.isDebug())) return;
        const fill_seconds = @as(f64, @floatFromInt(acc.fill_ns)) / 1e9;
        const fills = self.fillStats();
        log.info("[expert-stream] forward={d} rows={d} wall_ms={d:.1} route_ms={d:.1} fill_ms={d:.1} compute_ms={d:.1} other_ms={d:.1} fill_gb={d:.3} fill_gbps={d:.2} fill_bytes_per_row={d} hits={d}/{d} slab_leaks={d} copy_ms={d:.1} unions={d} staged_routes={d} bounced_gb={d:.3} reshuffled_gb={d:.3} reads={d} reads_direct={d} issued_gb={d:.3} pread_s={d:.2} fill_s={d:.2}\n", .{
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
            slabs_mod.slab_release_timeouts.load(.monotonic),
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

    fn splitViews(self: *Engine, gate_up: mlx.mlx_array, down_raw: mlx.mlx_array, slots: c_int) !FusedViews {
        const inter: c_int = @intCast(self.geometry.intermediate);
        const hidden: c_int = @intCast(self.geometry.hidden);
        const strides = [_]c_int{ 1, 1, 1 };
        const axes = [_]c_int{ 0, 2, 1 };
        var gate_raw = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(gate_raw);
        try mlx.check(mlx.mlx_slice(&gate_raw, gate_up, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ slots, inter, hidden }, 3, &strides, 3, self.s));
        var up_raw = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(up_raw);
        try mlx.check(mlx.mlx_slice(&up_raw, gate_up, &[_]c_int{ 0, inter, 0 }, 3, &[_]c_int{ slots, 2 * inter, hidden }, 3, &strides, 3, self.s));
        var gate = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(gate);
        try mlx.check(mlx.mlx_transpose_axes(&gate, gate_raw, &axes, 3, self.s));
        var up = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(up);
        try mlx.check(mlx.mlx_transpose_axes(&up, up_raw, &axes, 3, self.s));
        var down = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(down);
        try mlx.check(mlx.mlx_transpose_axes(&down, down_raw, &axes, 3, self.s));
        return .{ .gate = gate, .up = up, .down = down };
    }

    pub const SpecRoute = struct {
        /// int32 [experts]: the slot per expert, 0 where the host map says -1.
        slots: mlx.mlx_array,
        /// int32 [experts]: the host map itself, -1 where an expert is not ready.
        raw: mlx.mlx_array,
        /// Per-expert swap starvation counts (`substituteMisses` state).
        starved: []const u8,
        host: []const i32,
        operands: [quant.component_count]mlx.mlx_array,
    };

    /// The layer's cache map and slab operands, so a decode forward can queue
    /// the expert compute before the host reads the router ids. Null when the
    /// store is not quantized.
    pub fn specRoute(self: *Engine, layer_index: u16) !?SpecRoute {
        const layer = self.routeLayer(layer_index) orelse return null;
        try layer.refreshSpec(self.allocator, self.s, self.cache_bias);
        var operands: [quant.component_count]mlx.mlx_array = @splat(.{ .ctx = null });
        for (layer.slabs, 0..) |operand, ci| operands[ci] = operand.array;
        return .{ .slots = layer.spec_slots, .raw = layer.spec_raw, .starved = layer.cache.swap_starved, .host = layer.spec_host, .operands = operands };
    }

    /// `specRoute` resolved through the optional visit schedule (`visitLayer(visit)`).
    pub fn specRouteVisit(self: *Engine, visit: usize) !?SpecRoute {
        const layer = self.visitLayer(visit) orelse return null;
        return self.specRoute(layer);
    }

    pub const GroupedSpec = struct {
        /// int32 [experts]: the global slot per expert, 0 where the host map says -1.
        slots: mlx.mlx_array,
        /// The host map the check reads: -1 where an expert is not a ready hit of its pool.
        host: []const i32,
        bank: *const Ragged,
    };

    /// A rate-grouped layer's cache map on the GPU and the bank it indexes, so a decode forward can queue the routed
    /// chain before the host reads the router ids (`specMatches` checks it). Null for a layer that is released,
    /// resident (its own GPU map) or not rate-grouped.
    pub fn specGrouped(self: *Engine, layer_index: u16) !?GroupedSpec {
        const layer = self.groupedLayer(layer_index) orelse return null;
        try layer.refreshSpec(self.allocator, self.s, self.cache_bias);
        return .{ .slots = layer.spec_slots, .host = layer.spec_host, .bank = &layer.grouped.?.cache_ragged };
    }

    /// `specGrouped` resolved through the optional visit schedule (`visitLayer(visit)`).
    pub fn specGroupedVisit(self: *Engine, visit: usize) !?GroupedSpec {
        const layer = self.visitLayer(visit) orelse return null;
        return self.specGrouped(layer);
    }

    fn touchCacheSlot(cache: *GroupCache, slot: u16) void {
        cache.tick +%= 1;
        if (cache.tick == 0) cache.tick = 1;
        cache.ages[slot] = cache.tick;
    }

    /// Zero-lock, zero-`fill_marks`, zero-allocation fast path confirming a speculative route hit on a rate-grouped
    /// layer. Waits only for any active prefetch on `layer_index`, verifies every pick in `occurrences` sits ready
    /// in its rate-group cache at the exact flat slot recorded in `map` (`specPickHeld`), updates LRU ages and
    /// layer hit/group stats identically to `prepareGrouped`, and returns `true`. Returns `false` (leaving caches
    /// and stats completely untouched) on any miss, stale map entry, borrowed/inactive/non-grouped layer, or
    /// dropped/out-of-range pick so the caller falls back to `prepareHost`.
    pub fn tryConfirmSpecHit(self: *Engine, layer_index: u16, occurrences: []const u16, map: []const i32) bool {
        if (layer_index >= self.layers.len) return false;
        const layer = &self.layers[layer_index];
        if (!layer.active) return false;
        self.prefetchWait(layer_index);
        if (fill_marks.live.load(.acquire) != 0) return false;
        if (layer.borrowed or (self.warm_cache_only and !self.plan.resident)) return false;
        const gl = layer.grouped orelse return false;
        if (layer.slabs.len != quant.component_count) return false;

        for (occurrences) |expert| {
            if (expert >= self.geometry.experts or self.isDropped(layer_index, expert)) return false;
            const g = gl.groups.groupOf(expert);
            const local = expert - gl.groups.base[g];
            const cache = &gl.caches[g];
            if (local >= cache.expert_to_slot.len) return false;
            const raw = cache.expert_to_slot[local];
            if (raw < 0 or !cache.ready[@intCast(raw)]) return false;
            const global_slot: u16 = @intCast(gl.slot_base[g] + @as(u32, @intCast(raw)));
            if (!cache_mod.specPickHeld(map, expert, global_slot)) return false;
        }

        // Touch each distinct expert's slot once in last-occurrence order (exact equivalence to `GroupCache.resolveInto`).
        var distinct: u64 = 0;
        if (self.geometry.experts <= 2048 and occurrences.len <= 256) {
            var seen: [32]u64 = @splat(0);
            var is_last: [256]bool = undefined;
            var i: usize = occurrences.len;
            while (i > 0) {
                i -= 1;
                const e = occurrences[i];
                const bit = @as(u64, 1) << @intCast(e & 63);
                if ((seen[e >> 6] & bit) == 0) {
                    seen[e >> 6] |= bit;
                    is_last[i] = true;
                } else {
                    is_last[i] = false;
                }
            }
            for (occurrences, is_last[0..occurrences.len]) |expert, last| {
                if (!last) continue;
                const g = gl.groups.groupOf(expert);
                const slot: u16 = @intCast(gl.caches[g].expert_to_slot[expert - gl.groups.base[g]]);
                touchCacheSlot(&gl.caches[g], slot);
                distinct += 1;
            }
        } else {
            for (occurrences, 0..) |expert, i| {
                if (std.mem.indexOfScalar(u16, occurrences[i + 1 ..], expert) != null) continue;
                const g = gl.groups.groupOf(expert);
                const slot: u16 = @intCast(gl.caches[g].expert_to_slot[expert - gl.groups.base[g]]);
                touchCacheSlot(&gl.caches[g], slot);
                distinct += 1;
            }
        }
        layer.stats.union_members += distinct;
        layer.stats.hits += distinct;
        layer.stats.groups += 1;
        // Mirror `prepareHost`'s pending-reader drain: callers only confirm a spec hit after waiting on
        // this layer's router ids, so any deferred reader leases from an earlier missed layer are retired
        // instead of lingering in `.leased` across a streak of hits and blocking `Prefetcher.fillJob`.
        self.drainPendingReaders();
        return true;
    }

    /// Pre-allocates and fixes every active layer's GPU cache map at load so planned decode executions overwrite it in
    /// place (`hostWritable`) without touching the arena or pool.
    pub fn fixSpecMaps(self: *Engine) !void {
        if (!mlx.engine.isStream(self.s)) return;
        const owned = mlx.engine.widePhase();
        defer owned.end();
        for (self.layers, 0..) |*layer, li| {
            const target = self.groupedLayer(@intCast(li)) orelse self.routeLayer(@intCast(li)) orelse (if (self.cache_bias > 0 and !self.plan.resident) self.uniformLayer(@intCast(li)) else null) orelse continue;
            target.spec_fixed = true;
            const missing_idle = target.spec_slots_idle.ctx == null or target.spec_raw_idle.ctx == null;
            const missing_pen = self.cache_bias > 0 and (target.spec_pen.ctx == null or target.spec_pen_idle.ctx == null);
            if (target.spec_slots.ctx != null and (missing_idle or missing_pen)) {
                target.freeSpecMaps();
            } else if (target.spec_slots.ctx != null) {
                target.spec_dirty = true;
            }
            try target.refreshSpec(self.allocator, self.s, self.cache_bias);
            _ = layer;
        }
    }

    /// The layer `specRoute` maps: an active layer of a quantized store, not rate-grouped, its slabs all there.
    fn routeLayer(self: *Engine, layer_index: u16) ?*LayerState {
        if (self.store.quantized == null or self.store.layout() == .bf16_individual) return null;
        return self.uniformLayer(layer_index);
    }

    /// An active uniform (non-rate-grouped) layer whose cache map is live, regardless of expert storage layout
    /// (including `bf16_fused` and `bf16_individual`).
    fn uniformLayer(self: *Engine, layer_index: u16) ?*LayerState {
        if (layer_index >= self.layers.len) return null;
        const layer = &self.layers[layer_index];
        if (!layer.active or layer.grouped != null or layer.slabs.len != self.store.componentCount()) return null;
        return layer;
    }

    /// The layer `specGrouped` maps, once the prefetch that touches it is done: an active rate-grouped layer, neither
    /// lent nor resident, its slabs all there.
    fn groupedLayer(self: *Engine, layer_index: u16) ?*LayerState {
        if (layer_index >= self.layers.len) return null;
        self.prefetchWait(layer_index);
        const layer = &self.layers[layer_index];
        if (layer.grouped == null) return null;
        if (!layer.active or layer.borrowed or layer.resident_map.ctx != null or layer.slabs.len != quant.component_count) return null;
        return layer;
    }

    /// The layer whose cache map `--expert-cache-bias` scores; null where the bias is off, the engine is resident,
    /// `--expert-pick-tolerance` is set (it swaps on the host and keeps nothing queued), or the layer has no live
    /// cache map (`groupedLayer` for rate-grouped layers, `uniformLayer` for uniform layers of any layout).
    fn biasedLayer(self: *Engine, layer_index: u16) ?*LayerState {
        if (!(self.cache_bias > 0) or self.plan.resident) return null;
        if (plan_mod.pick_tolerance > 0) {
            if (!self.bias_logged) log.warn("[expert-bias] --expert-cache-bias is ignored: --expert-pick-tolerance is set\n", .{});
            self.bias_logged = true;
            return null;
        }
        const grouped = layer_index < self.layers.len and self.layers[layer_index].grouped != null;
        return if (grouped) self.groupedLayer(layer_index) else self.uniformLayer(layer_index);
    }

    fn biasEngaged(self: *Engine) void {
        if (!self.bias_logged) {
            if (self.cache_bias_label) |label| {
                log.info("[expert-bias] engaged: {s} (bias={d:.2}, lossy: an expert the cache lacks scores that much lower at decode widths)\n", .{ label, self.cache_bias });
            } else {
                log.info("[expert-bias] engaged: bias={d:.2} (lossy: an expert the cache lacks scores that much lower at decode widths)\n", .{self.cache_bias});
            }
        }
        self.bias_logged = true;
    }

    /// The pick-score penalty `--expert-cache-bias` gives a layer's decode-width router (f32 `[experts]`); null where
    /// `biasedLayer` is.
    pub fn cachePenalty(self: *Engine, layer_index: u16) !?mlx.mlx_array {
        const layer = self.biasedLayer(layer_index) orelse return null;
        try layer.refreshSpec(self.allocator, self.s, self.cache_bias);
        if (layer.spec_pen.ctx == null) return null;
        self.biasEngaged();
        return layer.spec_pen;
    }

    /// `cachePenalty`'s scores written into `out` (f32 `[experts]`) for a forward that makes its own array of them, a
    /// planned forward's host ask (D102); false where `biasedLayer` is null. No GPU map is made.
    pub fn cachePenaltyHost(self: *Engine, layer_index: u16, out: []f32) !bool {
        const layer = self.biasedLayer(layer_index) orelse return false;
        try layer.refreshSpecHost(self.allocator);
        if (out.len != layer.spec_host.len) return error.ExpertPenaltyWidth;
        plan_mod.biasPenalty(layer.spec_host, self.cache_bias, out);
        self.biasEngaged();
        return true;
    }

    /// The distinct experts one route may ask for: a layer's cache slots.
    pub fn slotsPerLayer(self: *const Engine) u16 {
        return self.plan.slots_per_layer;
    }

    /// Read-only view of one layer's per-pool expert capacities and rate-group membership (`layerPools`).
    /// For a rate-grouped layer, each pool `g` in `0..groupCount()` holds at most `slotsOf(g)` distinct experts
    /// from its rate group (of `keptOf(g)` kept experts). For a uniform layer, `groupCount() == 1` with
    /// `slotsOf(0) == slotsPerLayer()`.
    pub const LayerPools = struct {
        groups: quant.LayerGroups = .{},
        slots: [quant.rate_group_limit]u32 = @splat(0),

        pub fn groupCount(self: *const LayerPools) usize {
            return self.groups.count;
        }

        pub fn groupOf(self: *const LayerPools, expert: u16) u8 {
            return if (self.groups.count <= 1) 0 else self.groups.groupOf(expert);
        }

        pub fn slotsOf(self: *const LayerPools, g: usize) u32 {
            return self.slots[g];
        }

        pub fn keptOf(self: *const LayerPools, g: usize) u16 {
            return self.groups.keptOf(g);
        }

        /// The smallest pool capacity across all active groups on this layer.
        pub fn minSlots(self: *const LayerPools) u32 {
            var m: u32 = std.math.maxInt(u32);
            for (0..self.groups.count) |g| m = @min(m, self.slots[g]);
            return if (m == std.math.maxInt(u32)) 0 else m;
        }
    };

    /// Per-pool capacity and rate-group membership for `layer_index`.
    pub fn layerPools(self: *const Engine, layer_index: u16) LayerPools {
        if (layer_index < self.layers.len) {
            if (self.layers[layer_index].grouped) |gl| {
                var p: LayerPools = .{ .groups = gl.groups };
                @memcpy(p.slots[0..gl.groups.count], gl.slots[0..gl.groups.count]);
                return p;
            }
        }
        var p: LayerPools = .{};
        p.groups.count = 1;
        p.groups.experts[0] = self.geometry.experts;
        p.groups.dropped[0] = if (self.geometry.drop) |d| d.n else 0;
        p.slots[0] = self.plan.slots_per_layer;
        return p;
    }

    /// Whether a route of `picks` distinct experts on `layer_index` can overflow a rate group's pool, so that it reads
    /// the union workspace (`prepareGrouped`): a rate-grouped layer with a union workspace and a group whose pool holds
    /// fewer slots than both `picks` and its kept experts. Never true when `union_within_cache` is set or no union
    /// workspace exists.
    pub fn routeMayOverflow(self: *const Engine, layer_index: u16, picks: usize) bool {
        if (self.geometry.union_within_cache or self.grouped_union.len == 0) return false;
        if (layer_index >= self.layers.len) return false;
        const layer = &self.layers[layer_index];
        const gl = layer.grouped orelse return false;
        if (self.grouped_union.len != layer.slabs.len) return false;
        for (gl.caches[0..gl.caches_made], 0..) |c, g| {
            if (c.slot_to_expert.len < @min(picks, @as(usize, gl.groups.keptOf(g)))) return true;
        }
        return false;
    }

    /// A dry recording's `prepareHost` (the static bill, `plan_api`): what a route whose experts all hit the layer's
    /// cache gives, its slot ids in the right rate groups and the cache's operands, or with `workspace` what a route
    /// whose group overflows its pool gives, the union workspace's; no fill, no lease and the cache untouched. A dry
    /// recording runs no kernel, so no slot's bytes are read. A layer lent to a prefill, a store of quantized slabs, or
    /// a workspace the engine does not hold, has no dry route: refused by name.
    pub fn prepareDry(self: *Engine, layer_index: u16, occurrences: []const u16, workspace: bool) !Prepared {
        if (layer_index >= self.layers.len) return error.ExpertLayerOutOfRange;
        const layer = &self.layers[layer_index];
        if (!layer.active) return error.ExpertLayerAbsent;
        if (layer.borrowed) return error.ExpertDryBorrowed;
        const remapped = try self.allocator.alloc(u16, occurrences.len);
        errdefer self.allocator.free(remapped);
        if (layer.grouped) |gl| {
            if (workspace and (self.grouped_union.len == 0 or self.grouped_union.len != layer.slabs.len)) return error.ExpertDryNoWorkspace;
            for (occurrences, remapped) |expert, *d| {
                const g = gl.groups.groupOf(expert);
                d.* = @intCast(if (workspace) gl.union_base[g] else gl.slot_base[g]);
            }
            return .{ .allocator = self.allocator, .remapped = remapped, .quantized = true, .workspace = workspace, .ragged = if (workspace) &gl.union_ragged else &gl.cache_ragged };
        }
        if (self.store.quantized != null) {
            if (self.store.layout() == .bf16_individual) return error.ExpertDryUnsupported;
            const n = self.store.componentCount();
            if (workspace and self.union_slabs.len != n) return error.ExpertDryNoWorkspace;
            const read_set = if (workspace) self.union_slabs else layer.slabs;
            if (read_set.len < n or layer.slabs.len < n) return error.ExpertDryUnsupported;
            @memset(remapped, 0);
            var quant_raw: [quant.component_count]mlx.mlx_array = @splat(.{ .ctx = null });
            errdefer if (workspace) for (quant_raw) |arr| if (arr.ctx != null) {
                _ = mlx.mlx_array_free(arr);
            };
            for (0..n) |ci| {
                if (!read_set[ci].present) continue;
                var op = read_set[ci];
                if (workspace) op.stride = layer.slabs[ci].stride;
                quant_raw[ci] = if (workspace) try op.viewAs(layer.slabs[ci].array, self.s) else op.array;
            }
            return .{
                .allocator = self.allocator,
                .remapped = remapped,
                .quant_raw = quant_raw,
                .quantized = true,
                .owns_quant_views = workspace,
                .workspace = workspace,
            };
        }
        if (workspace) return error.ExpertDryNoWorkspace;
        if (layer.slabs.len < 2) return error.ExpertDryUnsupported;
        @memset(remapped, 0);
        const gate_up = try layer.slabs[0].borrow();
        errdefer _ = mlx.mlx_array_free(gate_up);
        const down = try layer.slabs[1].borrow();
        errdefer _ = mlx.mlx_array_free(down);
        const views = try self.splitViews(gate_up, down, @intCast(layer.slabs[0].count));
        return .{ .allocator = self.allocator, .gate = views.gate, .up = views.up, .down = views.down, .remapped = remapped, .raw_gate_up = gate_up, .raw_down = down };
    }

    /// A dry recording's split bank for a staged wide route: cache + upper-bound spill pools per rate group.
    pub fn prepareDrySplit(self: *Engine, layer_index: u16, occurrences: []const u16) !Prepared {
        if (layer_index >= self.layers.len) return error.ExpertLayerOutOfRange;
        const layer = &self.layers[layer_index];
        if (!layer.active) return error.ExpertLayerAbsent;
        if (layer.borrowed) return error.ExpertDryBorrowed;
        const gl = layer.grouped orelse return self.prepareDry(layer_index, occurrences, true);
        if (self.grouped_union.len != layer.slabs.len) return error.ExpertDryNoWorkspace;
        var overflow: [quant.rate_group_limit]u32 = @splat(0);
        var cache_base: [quant.rate_group_limit]u32 = @splat(0);
        var at: u32 = 0;
        var spills = false;
        for (0..gl.groups.count) |g| {
            const ov = gl.groups.keptOf(g) -| gl.slots[g];
            overflow[g] = ov;
            spills = spills or ov > 0;
            cache_base[g] = at;
            at += gl.slots[g] + ov;
        }
        if (!spills) return self.prepareDry(layer_index, occurrences, false);
        const remapped = try self.allocator.alloc(u16, occurrences.len);
        errdefer self.allocator.free(remapped);
        for (occurrences, remapped) |expert, *d| d.* = @intCast(cache_base[gl.groups.groupOf(expert)]);
        const bank = try self.splitBank(gl, overflow[0..gl.groups.count], self.s);
        return .{ .allocator = self.allocator, .remapped = remapped, .quantized = true, .workspace = true, .ragged = bank, .split = bank };
    }

    pub fn prepareHost(self: *Engine, layer_index: u16, occurrences: []const u16) !Prepared {
        if (layer_index >= self.layers.len) return error.ExpertLayerOutOfRange;
        if (!self.layers[layer_index].active) return error.ExpertLayerAbsent;
        self.prefetchWait(layer_index);
        self.drainPendingReaders();
        return self.prepareSlab(layer_index, occurrences, false);
    }

    /// In-flight non-speculative decode HIT/MISS overlap state (`beginDecodeOverlap` -> GPU HITs on `cache_ragged`
    /// -> `finishDecodeOverlap` -> GPU MISS redo on `union_ragged`). Keeps `layer.slabs` completely unmarked while
    /// `FillPool` reads misses asynchronously into disjoint `grouped_union` slabs (zero `ReadsFillingSlab` collision).
    pub const DecodeOverlap = struct {
        pub const max_picks: usize = 256;

        const AdmittedMiss = struct {
            g: u8,
            cache_slot: u16,
            union_pos: u16,
        };

        layer_index: u16,
        gl: *GroupedLayer,
        txn: FillTxn,
        union_set_idx: usize = 0,
        task: *PrefillTask,
        joined: bool = true,
        hit_slots: [max_picks]u16 = undefined,
        union_slots: [max_picks]u16 = undefined,
        cache_slots: [max_picks]u16 = undefined,
        miss_positions: [max_picks]u32 = undefined,
        n_picks: usize = 0,
        n_miss_positions: usize = 0,
        admitted: [max_picks]AdmittedMiss = undefined,
        n_admitted: usize = 0,
        scale_reads: [max_picks]ScaleRead = undefined,
        n_scale_reads: usize = 0,
        total_hits: u64 = 0,
        total_misses: u64 = 0,
        total_union_members: u64 = 0,
        fill_bytes: u64 = 0,

        pub fn cacheBank(self: *const DecodeOverlap) *const Ragged {
            return &self.gl.cache_ragged;
        }

        pub fn hitSlots(self: *const DecodeOverlap) []const u16 {
            return self.hit_slots[0..self.n_picks];
        }

        pub fn cacheSlots(self: *const DecodeOverlap) []const u16 {
            return self.cache_slots[0..self.n_picks];
        }

        pub fn missPositions(self: *const DecodeOverlap) []const u32 {
            return self.miss_positions[0..self.n_miss_positions];
        }

        pub fn deinit(self: *DecodeOverlap) void {
            if (!self.joined) {
                _ = self.task.waitAndTake();
                self.joined = true;
            }
            self.txn.deinit();
        }
    };

    /// Whether `layer_index` is eligible for non-speculative decode HIT/MISS async `pread` overlap using the
    /// pre-allocated `grouped_union` slabs (zero runtime Metal allocation, Cooler D97 static-bill safe).
    pub fn canDecodeOverlap(self: *const Engine, layer_index: u16) bool {
        if (self.plan.resident or self.warm_cache_only or self.geometry.union_within_cache) return false;
        if (layer_index >= self.layers.len) return false;
        const layer = &self.layers[layer_index];
        if (!layer.active or layer.borrowed or layer.resident_map.ctx != null) return false;
        if (layer.grouped == null) return false;
        const n = quant.component_count;
        return layer.slabs.len == n and self.grouped_union.len == n;
    }

    /// Starts an asynchronous `FillPool` read of ONLY the missed experts in `occurrences` into `self.grouped_union`
    /// when `0 < misses < occurrences.len` and no rate group overflows its pool. `layer.slabs` is neither locked
    /// nor marked in `fill_marks`, so the caller can immediately dispatch HITs on `ov.cacheBank()` (`cache_ragged`)
    /// without triggering `error.ReadsFillingSlab`. Returns `null` (leaving caches untouched) when all picks hit,
    /// all picks miss, any group overflows, `grouped_union` is absent, or the async coordinator is busy.
    pub fn beginDecodeOverlap(self: *Engine, layer_index: u16, occurrences: []const u16) !?DecodeOverlap {
        if (!self.canDecodeOverlap(layer_index)) return null;
        if (occurrences.len < 2 or occurrences.len > DecodeOverlap.max_picks) return null;
        if (self.io_pool == null or self.prefill_prep != null) return null;
        self.prefetchWait(layer_index);
        self.drainPendingReaders();

        const layer = &self.layers[layer_index];
        if (!layer.active or layer.borrowed or layer.resident_map.ctx != null) return null;
        const gl = layer.grouped orelse return null;
        const n = quant.component_count;
        const count: usize = gl.groups.count;
        if (layer.slabs.len != n or self.grouped_union.len != n) return null;
        for (layer.slabs) |op| {
            const slab = op.slab orelse return null;
            const st = slab.stateOf();
            if (st != .free and st != .reclaimable) return null;
        }
        for (self.grouped_union) |op| {
            const slab = op.slab orelse return null;
            const st = slab.stateOf();
            if (st != .free and st != .reclaimable) return null;
        }

        // Read-only pre-partition: bail out cleanly before mutating any cache when 0 misses, 0 hits,
        // dropped/out-of-range picks, or any rate group would overflow into `use_union`.
        var first_hit_slot: ?u16 = null;
        var n_hit_picks: usize = 0;
        var n_miss_picks: usize = 0;
        var distinct_per_group: [quant.rate_group_limit]usize = @splat(0);
        for (occurrences, 0..) |expert, i| {
            if (expert >= self.geometry.experts or self.isDropped(layer_index, expert)) return null;
            const g = gl.groups.groupOf(expert);
            const local = expert - gl.groups.base[g];
            const cache = &gl.caches[g];
            if (local >= cache.expert_to_slot.len) return null;
            const raw = cache.expert_to_slot[local];
            if (raw >= 0 and cache.ready[@intCast(raw)]) {
                const slot: u16 = @intCast(gl.slot_base[g] + @as(u32, @intCast(raw)));
                if (first_hit_slot == null) first_hit_slot = slot;
                n_hit_picks += 1;
            } else {
                n_miss_picks += 1;
            }
            if (std.mem.indexOfScalar(u16, occurrences[0..i], expert) == null) {
                distinct_per_group[g] += 1;
            }
        }
        if (n_hit_picks == 0 or n_miss_picks == 0) return null;
        for (0..count) |g| {
            if (distinct_per_group[g] > gl.caches[g].slot_to_expert.len) return null;
        }

        const task = self.ensurePrefillTask() catch return null;
        var ov: DecodeOverlap = .{
            .layer_index = layer_index,
            .gl = gl,
            .txn = FillTxn.init(self.allocator, &self.age_log),
            .task = task,
            .joined = true,
            .n_picks = occurrences.len,
        };
        errdefer ov.deinit();

        // Record `hit_slots` (using `fallback_hit` for miss positions so GPU HIT dispatch NEVER reads an evicted
        // victim slot!) and `miss_positions` before `resolveInto` assigns victim slots.
        const fallback_hit = first_hit_slot.?;
        for (occurrences, 0..) |expert, i| {
            const g = gl.groups.groupOf(expert);
            const local = expert - gl.groups.base[g];
            const cache = &gl.caches[g];
            const raw = cache.expert_to_slot[local];
            if (raw >= 0 and cache.ready[@intCast(raw)]) {
                ov.hit_slots[i] = @intCast(gl.slot_base[g] + @as(u32, @intCast(raw)));
            } else {
                ov.hit_slots[i] = fallback_hit;
                ov.miss_positions[ov.n_miss_positions] = @intCast(i);
                ov.n_miss_positions += 1;
            }
        }

        self.age_log.clearRetainingCapacity();
        try self.route_scratch.begin(self.allocator, occurrences.len, self.geometry.experts);
        defer self.route_scratch.end();
        self.fill_scratch.clear();

        var resolutions: [quant.rate_group_limit]GroupResolution = undefined;
        var resolved: usize = 0;
        var use_union = false;
        while (resolved < count) {
            self.route_scratch.local.clearRetainingCapacity();
            for (occurrences) |expert| {
                if (gl.groups.groupOf(expert) == resolved) {
                    self.route_scratch.local.appendAssumeCapacity(expert - gl.groups.base[resolved]);
                }
            }
            try ov.txn.captureUndo(&gl.caches[resolved], self.route_scratch.local.items, &self.cache_snapshots);
            resolutions[resolved] = try gl.caches[resolved].resolveInto(&self.route_scratch, self.route_scratch.local.items, false);
            use_union = use_union or resolutions[resolved].workspace;
            resolved += 1;
        }
        std.debug.assert(!use_union);

        // Mark ONLY `grouped_union` as filling — `layer.slabs` stays unmarked and readable by GPU HIT kernels!
        ov.union_set_idx = try ov.txn.beginSlabs(self.grouped_union, .all);

        // Component index of `down.svh` (`slabs_mod.slabTriple(..., 2)[2]`, part 2 = svh, projection 2 = down).
        const down_svh_ci: usize = 6 + 2;
        const position = self.route_scratch.position[0..self.geometry.experts];
        var copy_clock = Clock.init();
        for (resolutions[0..count], 0..) |resolution, g| {
            ov.total_hits += resolution.hits;
            ov.total_misses += resolution.misses;
            ov.total_union_members += resolution.union_ids.len;
            for (resolution.bindings, 0..) |binding, pos| {
                const global = gl.groups.base[g] + binding.expert;
                position[global] = @intCast(gl.union_base[g] + pos);
                const cache_slot = binding.slot orelse return error.ExpertBindingMissing;
                if (binding.hit) {
                    // `stqRoutedRedo` (`reduceFused`) reads `union_ragged.svh[2]` for every pick (including HITs
                    // whose down-inner plane comes from `kept.down`); copy only that small scale vector.
                    const dst = gl.unionRegion(&self.grouped_union[down_svh_ci], g, down_svh_ci, pos);
                    @memcpy(dst, gl.cacheRegion(&layer.slabs[down_svh_ci], g, down_svh_ci, cache_slot));
                    self.copy_bytes_total += dst.len;
                    continue;
                }
                ov.admitted[ov.n_admitted] = .{ .g = @intCast(g), .cache_slot = cache_slot, .union_pos = @intCast(pos) };
                ov.n_admitted += 1;
                var read: ScaleRead = .{ .expert = global };
                for (0..n) |ci| {
                    const source = self.store.spanAt(layer_index, global, ci);
                    const dst = gl.unionRegion(&self.grouped_union[ci], g, ci, pos);
                    if (ci % 3 != 0) {
                        if (self.copyKeptScale(&ov.txn, false, layer_index, global, ci, dst[0..source.len])) continue;
                        read.dst[ci] = dst[0..source.len];
                    }
                    try self.fill_scratch.spans.append(self.allocator, gl.fillSpan(source, dst, g, ci));
                }
                if (self.kept != null and read.dst[1].len > 0) {
                    ov.scale_reads[ov.n_scale_reads] = read;
                    ov.n_scale_reads += 1;
                }
            }
        }
        const copied = copy_clock.lap();
        layer.stats.copy_ns += copied;
        self.copy_ns_total += copied;

        for (occurrences, 0..) |expert, i| {
            ov.union_slots[i] = @intCast(position[expert]);
            const g = gl.groups.groupOf(expert);
            const local = expert - gl.groups.base[g];
            const raw = gl.caches[g].expert_to_slot[local];
            if (raw < 0) return error.ExpertBindingMissing;
            ov.cache_slots[i] = @intCast(gl.slot_base[g] + @as(u32, @intCast(raw)));
        }
        for (self.fill_scratch.spans.items) |span_value| ov.fill_bytes += span_value.len;
        std.debug.assert(self.fill_scratch.spans.items.len > 0);

        const pool = self.io_pool orelse return error.MissingFillPool;
        var plan = try io_mod.FillPlan.init(self.allocator, self.fill_scratch.spans.items, COALESCE_MAX, pool.opts.workers, false);
        if (!task.trySubmitIfIdle(plan)) {
            plan.deinit();
            ov.deinit();
            return null;
        }
        ov.joined = false;
        return ov;
    }

    /// Joins the background miss `pread` started by `beginDecodeOverlap`, publishes and leases `self.grouped_union`
    /// (`gl.union_ragged`), admits the newly read misses into `layer.slabs` (safe because GPU HITs only indexed
    /// non-victim HIT slots), and returns a `Prepared` over `&gl.union_ragged` for `stqRoutedRedo`.
    pub fn finishDecodeOverlap(self: *Engine, ov: *DecodeOverlap) !Prepared {
        const layer = &self.layers[ov.layer_index];
        const gl = ov.gl;
        const n = quant.component_count;

        var wait_clock = Clock.init();
        const res = ov.task.waitAndTake();
        ov.joined = true;
        const wait_wall = wait_clock.lap();
        self.fill_ns_total += res.elapsed_ns;
        layer.stats.fill_ns += res.elapsed_ns;
        layer.stats.fill_wait_ns += wait_wall;
        if (res.err) |e| return e;

        try self.keepRead(ov.layer_index, ov.scale_reads[0..ov.n_scale_reads]);
        try ov.txn.publishAndLease(ov.union_set_idx);

        var copy_clock = Clock.init();
        const cache_set_idx = try ov.txn.beginSlabs(layer.slabs, .all);
        ov.txn.markIoStarted();
        for (ov.admitted[0..ov.n_admitted]) |entry| {
            for (0..n) |ci| {
                const dst = gl.cacheRegion(&layer.slabs[ci], entry.g, ci, entry.cache_slot);
                @memcpy(dst, gl.unionRegion(&self.grouped_union[ci], entry.g, ci, entry.union_pos));
                self.copy_bytes_total += dst.len;
            }
            gl.caches[entry.g].markReady(entry.cache_slot);
        }
        try ov.txn.retireSet(cache_set_idx);
        const back = copy_clock.lap();
        layer.stats.copy_ns += back;
        self.copy_ns_total += back;

        const remapped = try self.allocator.alloc(u16, ov.n_picks);
        @memcpy(remapped, ov.union_slots[0..ov.n_picks]);

        self.fill_experts_total += ov.total_misses;
        self.fill_bytes_total += ov.fill_bytes;
        layer.stats.union_members += ov.total_union_members;
        layer.stats.hits += ov.total_hits;
        layer.stats.misses += ov.total_misses;
        layer.stats.groups += 1;
        layer.stats.fill_bytes += ov.fill_bytes;
        return .{
            .allocator = self.allocator,
            .remapped = remapped,
            .quantized = true,
            .workspace = true,
            .ragged = &gl.union_ragged,
            .held = ov.txn.commit(),
            .defer_to = self,
        };
    }

    /// `prepareHost` for a route only the per-group prefill GEMMs read (`rate_groups.moePrefill`): a rate-grouped layer
    /// whose group overflows its pool then reads its cached experts in place instead of copying them into the union.
    pub fn prepareHostWide(self: *Engine, layer_index: u16, occurrences: []const u16) !Prepared {
        self.defer_split_bank = true;
        var prepared = blk: {
            defer self.defer_split_bank = false;
            break :blk try self.prepareWide(layer_index, occurrences);
        };
        errdefer prepared.deinit();
        var unused: u8 = 0;
        try self.fillStaged(&prepared, &unused, noReady);
        if (prepared.staged != null and prepared.ragged == null) _ = try self.stageBankOn(&prepared, self.s);
        return prepared;
    }

    fn ensurePrefillTask(self: *Engine) !*PrefillTask {
        if (self.prefill_task) |task| return task;
        const pool = self.io_pool orelse return error.MissingFillPool;
        const task = try PrefillTask.create(self.allocator, pool, self.fds);
        self.prefill_task = task;
        return task;
    }

    fn stopPrefillTask(self: *Engine) void {
        self.cancelPrefillSplit();
        const task = self.prefill_task orelse return;
        task.stop(self.allocator);
        self.prefill_task = null;
    }

    /// Resolves all `kept` experts of `layer_index` against its cache/union split bank and launches a non-blocking
    /// background `FillPool` read for all missing experts while the layer's attention/trunk execute on GPU.
    pub fn startPrefillSplit(self: *Engine, layer_index: u16) !void {
        self.cancelPrefillSplit();
        if (self.geometry.drop != null) return error.ExpertDropped;
        self.defer_split_bank = true;
        defer self.defer_split_bank = false;
        const kept = self.geometry.kept();
        const all = try self.allocator.alloc(u16, kept);
        defer self.allocator.free(all);
        for (all, 0..) |*d, i| d.* = @intCast(i);
        var prepared = self.prepareWide(layer_index, all) catch |e| switch (e) {
            error.SlabLeased => blk: {
                _ = mlx.mlx_synchronize(self.s);
                self.drainPendingReaders();
                break :blk try self.prepareWide(layer_index, all);
            },
            else => return e,
        };
        errdefer prepared.deinit();
        const st = prepared.staged orelse {
            self.prefill_prep = prepared;
            return;
        };
        var total_spans: usize = 0;
        for (st.spans[0..st.stages()]) |list| total_spans += list.items.len;
        if (total_spans == 0) {
            self.prefill_prep = prepared;
            return;
        }
        const spans = try self.allocator.alloc(io_mod.FillSpan, total_spans);
        errdefer self.allocator.free(spans);
        var at: usize = 0;
        for (st.spans[0..st.stages()]) |list| {
            @memcpy(spans[at..][0..list.items.len], list.items);
            at += list.items.len;
        }
        const task = try self.ensurePrefillTask();
        var plan = try io_mod.FillPlan.init(self.allocator, spans, COALESCE_MAX, task.pool.opts.workers, false);
        errdefer plan.deinit();
        self.prefill_spans = spans;
        self.prefill_prep = prepared;
        task.submit(plan);
    }

    const TaskWaitResult = struct {
        elapsed_ns: u64,
        wait_wall_ns: u64,
        overshoot_ns: u64,
        err: ?anyerror,
    };

    fn yieldWhileTaskRuns(self: *Engine, task: *PrefillTask, hook: FillWaitHook, layer_index: ?u16) u64 {
        if (mlx.errorPending()) return 0;
        const saved_exec = core.suspendExecution() catch return 0;
        const saved_gemm = sushi_exl3.linear.GemmScope.suspendScope();
        const saved_decode = sushi_exl3.kernels.activeDecode();
        const saved_hook = active_fill_wait_hook;
        active_fill_wait_hook = null;
        defer {
            active_fill_wait_hook = saved_hook;
            if (core.hasOpenPass()) core.submit() catch core.close();
            sushi_exl3.kernels.setDecodeParams(saved_decode);
            sushi_exl3.linear.GemmScope.resumeScope(saved_gemm);
            core.resumeExecution(saved_exec);
        }

        var hosted_ns: u64 = 0;
        var hosted_ticks: u64 = 0;
        while (!task.done.load(.acquire) and hook.has_ready(hook.ctx, hook.host_model)) {
            const tick_ns = hook.yield_tick(hook.ctx, hook.host_model) orelse break;
            hosted_ns +|= tick_ns;
            hosted_ticks += 1;
            _ = self.hosted_ticks_total.fetchAdd(1, .release);
        }
        self.hosted_ns_forward +|= hosted_ns;
        self.hosted_ns_total +|= hosted_ns;
        if (layer_index) |li| if (li < self.layers.len) {
            self.layers[li].stats.hosted_ns +|= hosted_ns;
        };
        return hosted_ticks;
    }

    fn waitPrefillTaskWithYield(self: *Engine, task: *PrefillTask, layer_index: ?u16) TaskWaitResult {
        var wait_clock = Clock.init();
        var yielded_hook: ?FillWaitHook = null;
        if (!task.done.load(.acquire)) {
            if (active_fill_wait_hook) |hook| {
                if (core.canSuspendExecution() and hook.has_ready(hook.ctx, hook.host_model)) {
                    if (self.yieldWhileTaskRuns(task, hook, layer_index) > 0) yielded_hook = hook;
                }
            }
        }
        const out = task.waitAndTake();
        const wait_wall_ns = wait_clock.lap();
        // Only the wall-clock extension past the background SSD read counts as overshoot; completely overlapped
        // hosted ticks that finished before the SSD read (`out.waited`) add 0 ns of wall-clock extension.
        const overshoot_ns: u64 = if (yielded_hook != null and !out.waited) wait_wall_ns -| out.elapsed_ns else 0;
        self.hosted_overshoot_ns_forward +|= overshoot_ns;
        if (overshoot_ns > 0) {
            if (yielded_hook) |hook| if (hook.note_overshoot) |cb| cb(hook.ctx, overshoot_ns);
        }
        return .{ .elapsed_ns = out.elapsed_ns, .wait_wall_ns = wait_wall_ns, .overshoot_ns = overshoot_ns, .err = out.err };
    }

    /// Joins an active `startPrefillSplit`, publishes filled slabs, and remaps `occurrences` via the split map.
    pub fn finishPrefillSplit(self: *Engine, occurrences: []const u16) !Prepared {
        if (self.prefill_task) |task| {
            const layer_idx: ?u16 = if (self.prefill_prep) |*prep| if (prep.staged) |st| st.layer else null else null;
            const res = self.waitPrefillTaskWithYield(task, layer_idx);
            if (self.prefill_spans) |spans| {
                var bytes: u64 = 0;
                for (spans) |sv| bytes += sv.len;
                self.fill_ns_total += res.elapsed_ns;
                if (layer_idx) |li| {
                    self.layers[li].stats.fill_ns += res.elapsed_ns;
                    self.layers[li].stats.fill_wait_ns += res.wait_wall_ns;
                }
                self.fill_bytes_total += bytes;
                self.allocator.free(spans);
                self.prefill_spans = null;
            }
            if (res.err) |e| {
                self.cancelPrefillSplit();
                return e;
            }
        }
        var prepared = self.prefill_prep orelse return error.MissingExpertSlab;
        self.prefill_prep = null;
        errdefer prepared.deinit();
        if (prepared.staged) |st| {
            try self.keepRead(st.layer, st.scale_reads.items);
            st.scale_reads.clearRetainingCapacity();
            try self.stageEnd(&prepared);
            if (prepared.ragged == null) _ = try self.stageBankOn(&prepared, self.s);
        }
        const mapped = try self.allocator.alloc(u16, occurrences.len);
        errdefer self.allocator.free(mapped);
        for (occurrences, mapped) |e, *d| d.* = prepared.remapped[e];
        self.allocator.free(prepared.remapped);
        prepared.remapped = mapped;
        return prepared;
    }

    pub fn cancelPrefillSplit(self: *Engine) void {
        if (self.prefill_task) |task| task.cancel();
        if (self.prefill_spans) |spans| {
            self.allocator.free(spans);
            self.prefill_spans = null;
        }
        if (self.prefill_prep) |*prep| {
            prep.deinit();
            self.prefill_prep = null;
        }
    }

    fn snapshotCache(self: *Engine, cache: *const GroupCache) !CacheSnapshot {
        _ = @atomicRmw(u64, &self.cache_snapshots, .Add, 1, .monotonic);
        return CacheSnapshot.take(self.allocator, cache);
    }

    fn runFill(self: *Engine, layer_index: u16, spans: []const io_mod.FillSpan) !void {
        if (spans.len == 0) return;
        const pool = self.io_pool orelse return error.MissingFillPool;
        var plan = try io_mod.FillPlan.init(self.allocator, spans, COALESCE_MAX, pool.opts.workers, false);
        var plan_owned = true;
        defer if (plan_owned) plan.deinit();
        var bytes: u64 = 0;
        for (spans) |span_value| bytes += span_value.len;
        const can_yield = blk: {
            const hook = active_fill_wait_hook orelse break :blk false;
            if (self.prefill_prep != null) break :blk false;
            if (mlx.errorPending() or !core.canSuspendExecution()) break :blk false;
            break :blk hook.has_ready(hook.ctx, hook.host_model);
        };
        if (can_yield) {
            if (self.ensurePrefillTask()) |task| {
                if (task.trySubmitIfIdle(plan)) {
                    plan_owned = false;
                    const res = self.waitPrefillTaskWithYield(task, layer_index);
                    self.fill_ns_total += res.elapsed_ns;
                    self.layers[layer_index].stats.fill_ns += res.elapsed_ns;
                    self.layers[layer_index].stats.fill_wait_ns += res.wait_wall_ns;
                    if (res.err) |e| return e;
                    self.fill_bytes_total += bytes;
                    return;
                }
            } else |_| {}
        }
        var clock = Clock.init();
        try pool.submit(self.fds, &plan);
        const outcome = pool.join();
        const elapsed = clock.lap();
        self.fill_ns_total += elapsed;
        self.layers[layer_index].stats.fill_ns += elapsed;
        self.layers[layer_index].stats.fill_wait_ns += elapsed;
        try outcome;
        self.fill_bytes_total += bytes;
    }

    /// Starts the prefetch thread, reading within `credit`; a no-op where one runs already.
    pub fn startPrefetch(self: *Engine, credit: PrefetchCredit) !void {
        if (self.prefetcher != null) return;
        const serving = (self.io_pool orelse return error.MissingFillPool).opts;
        const host: Prefetcher.Host = .{
            .allocator = self.allocator,
            .store = &self.store,
            .fds = self.fds,
            .layers = self.layers,
            .drop = self.geometry.drop,
            .cache_snapshots = &self.cache_snapshots,
        };
        self.prefetcher = try Prefetcher.create(host, serving, credit, self.smallestExpertBytes());
    }

    /// Probes SSD read rate and starts the expert prefetcher at `pct`% of measured bandwidth for
    /// predictions `lead_rows` layers ahead. Returns the probe reading when started, or `null` when
    /// disabled, resident, targetless (when `check_targets_zero`), or when probe/start fails (logged).
    pub fn startPrefetchWithProbe(
        self: *Engine,
        tag: []const u8,
        pct: u8,
        lead_rows: u8,
        check_targets_zero: bool,
    ) ?ProbeReading {
        if (pct == 0) {
            log.info("{s} expert prefetch off (--ssd-prefetch 0)\n", .{tag});
            return null;
        }
        if (self.plan.resident) {
            log.info("{s} expert prefetch off (every routed expert is resident)\n", .{tag});
            return null;
        }
        const targets = self.prefetchTargets(lead_rows);
        if (check_targets_zero and targets == 0) {
            log.info("{s} expert prefetch off (no rate-grouped streamed layers)\n", .{tag});
            return null;
        }
        const probe = self.probeReadRate() catch |e| {
            log.warn("{s} expert prefetch off: the read-rate probe failed ({s})\n", .{ tag, @errorName(e) });
            return null;
        };
        if (probe.max_bps <= 0) {
            log.warn("{s} expert prefetch off: the read-rate probe read nothing\n", .{tag});
            return null;
        }
        const credit = PrefetchCredit.init(pct, probe.max_bps, targets);
        self.startPrefetch(credit) catch |e| {
            log.warn("{s} expert prefetch off: {s}\n", .{ tag, @errorName(e) });
            return null;
        };
        return probe;
    }

    /// Logs the standard startup banner once `startPrefetchWithProbe` and model bias init succeed.
    pub fn logPrefetchOn(tag: []const u8, pct: u8, probe: ProbeReading, lead_rows: ?u8) void {
        if (lead_rows) |lead| {
            log.info("{s} expert prefetch on: {d}% of {d:.1} GB/s (probe k2/k4/k8 {d:.1}/{d:.1}/{d:.1} GB/s, lead={d})\n", .{
                tag,
                pct,
                probe.max_bps / 1e9,
                probe.bps[0] / 1e9,
                probe.bps[1] / 1e9,
                probe.bps[2] / 1e9,
                lead,
            });
        } else {
            log.info("{s} expert prefetch on: {d}% of {d:.1} GB/s (probe k2/k4/k8 {d:.1}/{d:.1}/{d:.1} GB/s)\n", .{
                tag,
                pct,
                probe.max_bps / 1e9,
                probe.bps[0] / 1e9,
                probe.bps[1] / 1e9,
                probe.bps[2] / 1e9,
            });
        }
    }

    /// Active visit-to-physical-layer schedule (`visit_layers == null` maps 1:1 to `0..layers.len - 1`).
    pub fn visitSchedule(self: *const Engine) VisitSchedule {
        return .{ .layer_count = self.layers.len, .visit_layers = self.visit_layers };
    }

    /// Number of logical visits in one forward (`layers.len` when no visit schedule is set).
    pub fn visitCount(self: *const Engine) usize {
        return self.visitSchedule().visitCount();
    }

    /// Physical layer executed at logical `visit` (`visit` itself when no visit schedule is set).
    pub fn visitLayer(self: *const Engine, visit: usize) ?u16 {
        return self.visitSchedule().visitLayer(visit);
    }

    /// Installs or clears an optional visit-to-physical-layer schedule. Quiesces in-flight prefetch jobs first
    /// and allocates per-visit speculative pick storage only when `visit_layers != null`.
    pub fn setVisitSchedule(self: *Engine, visit_layers: ?[]const u16) !void {
        if (self.async_task != null) return error.AsyncLoadActive;
        self.prefetchQuiesce();
        if (visit_layers) |vl| {
            if (vl.len > std.math.maxInt(u16) + 1) return error.InvalidVisitSchedule;
            for (vl) |layer_idx| if (layer_idx >= self.layers.len) return error.InvalidVisitSchedule;
            const duped = try self.allocator.dupe(u16, vl);
            errdefer self.allocator.free(duped);
            const cache = try VisitSpecCache.init(self.allocator, vl.len);
            if (self.visit_layers) |old| self.allocator.free(old);
            self.visit_spec.deinit(self.allocator);
            self.visit_layers = duped;
            self.visit_spec = cache;
            return;
        }
        if (self.visit_layers) |old| self.allocator.free(old);
        self.visit_layers = null;
        self.visit_spec.deinit(self.allocator);
    }

    /// Lookahead visit and physical layer targeted `lead` visits ahead of `visit`.
    pub fn prefetchLookaheadTarget(self: *const Engine, visit: usize, lead: usize) ?VisitTarget {
        return self.visitSchedule().lookaheadTarget(visit, lead);
    }

    /// Records speculative ranked candidates for `visit` in the per-visit cache (no-op when no visit schedule is set).
    pub fn recordVisitPicks(self: *Engine, visit: usize, cand: []const u16, score: []const f32, rows: usize, n: usize) void {
        const layer = self.visitLayer(visit) orelse return;
        self.visit_spec.record(visit, layer, cand, score, rows, n);
    }

    /// Returns the last recorded speculative candidates for `visit`, or null if none exist.
    pub fn visitSpecPicks(self: *const Engine, visit: usize) ?*const VisitSpecCache.Entry {
        return self.visit_spec.get(visit);
    }

    /// Ranks speculative router predictions `pred_logits` on the host using `mode` + `bias` + optional
    /// cache-bias penalty and submits the resulting prefetch job for `pred_layer`. Best-effort: drops
    /// any newly latched MLX error on host readback.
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
        self.issueRankedPrefetchImpl(mode, s, pred_layer, null, pred_logits, bias, top_k, prefetch_n, prefetch_m);
    }

    /// `issueRankedPrefetch` addressed by logical `pred_visit` through the active visit schedule: resolves
    /// `pred_visit -> physical_layer`, records the ranked picks under `pred_visit`, and queues the prefetch.
    pub fn issueRankedPrefetchVisit(
        self: *Engine,
        comptime mode: PickScore,
        s: mlx.mlx_stream,
        pred_visit: usize,
        pred_logits: mlx.mlx_array,
        bias: []const f32,
        top_k: usize,
        prefetch_n: u8,
        prefetch_m: u8,
    ) void {
        const pred_layer = self.visitLayer(pred_visit) orelse return;
        self.issueRankedPrefetchImpl(mode, s, pred_layer, pred_visit, pred_logits, bias, top_k, prefetch_n, prefetch_m);
    }

    fn issueRankedPrefetchImpl(
        self: *Engine,
        comptime mode: PickScore,
        s: mlx.mlx_stream,
        pred_layer: usize,
        pred_visit: ?usize,
        pred_logits: mlx.mlx_array,
        bias: []const f32,
        top_k: usize,
        prefetch_n: u8,
        prefetch_m: u8,
    ) void {
        if (mlx.engine.dryOn()) return;
        const had_error = mlx.errorPending();
        defer mlx.dropLatchedErrorUnless(had_error);
        if (!mlx.engine.isStream(s)) mlx.check(mlx.mlx_array_eval(pred_logits)) catch return;
        const logits = mlx.hostResult(f32, pred_logits, null) catch return;
        const rows: usize = @intCast(mlx.getShape(pred_logits)[0]);
        const e_num = bias.len;
        const max_rows: usize = Prefetcher.rows_max;
        if (rows == 0 or rows > max_rows or logits.len != rows * e_num) return;
        var pen_stack: [1024]f32 = undefined;
        const pen: ?[]const f32 = if (e_num <= pen_stack.len and self.prefetchPenalty(@intCast(pred_layer), pen_stack[0..e_num])) pen_stack[0..e_num] else null;
        const cand_max: usize = Prefetcher.cand_max;
        const n: usize = @min(if (pen != null) @min(@as(usize, prefetch_n), top_k) else @as(usize, prefetch_n), cand_max, e_num);
        if (n == 0) return;
        var cand: [max_rows * cand_max]u16 = undefined;
        var score: [max_rows * cand_max]f32 = undefined;
        for (0..rows) |r| rankPicks(mode, logits[r * e_num ..][0..e_num], bias, pen, cand[r * n ..][0..n], score[r * n ..][0..n]);
        if (pred_visit) |visit| {
            self.prefetchVisit(visit, cand[0 .. rows * n], score[0 .. rows * n], rows, n, prefetch_m);
        } else {
            self.prefetch(@intCast(pred_layer), cand[0 .. rows * n], score[0 .. rows * n], rows, n, prefetch_m);
        }
    }

    fn stopPrefetch(self: *Engine) void {
        const pf = self.prefetcher orelse return;
        pf.stop();
        self.prefetcher = null;
    }

    /// Whether `layer` can be prefetched: a rate-grouped pool that is neither released nor resident.
    /// Not while the credit and the next job's slice cannot cover one whole expert; when credit covers one whole
    /// expert but this layer's slice plus its share falls short, its unspent share carries into `slice`. Takes the
    /// prefetch mutex, so a caller holding it must not call this.
    pub fn canPrefetch(self: *const Engine, layer: u16) bool {
        const pf = self.prefetcher orelse return false;
        if (!self.prefetchable(layer)) return false;
        return pf.nextAffords();
    }

    /// `canPrefetch` resolved through the active visit schedule (`visitLayer(visit)`).
    pub fn canPrefetchVisit(self: *const Engine, visit: usize) bool {
        const layer = self.visitLayer(visit) orelse return false;
        return self.canPrefetch(layer);
    }

    fn smallestExpertBytes(self: *const Engine) u64 {
        var least: u64 = std.math.maxInt(u64);
        for (self.layers, 0..) |*layer, li| {
            const gl = layer.grouped orelse continue;
            if (!layer.active) continue;
            for (0..gl.expertCount()) |e| {
                if (self.isDropped(@intCast(li), @intCast(e))) continue;
                least = @min(least, self.expertReadBytes(@intCast(li), @intCast(e)));
            }
        }
        return if (least == std.math.maxInt(u64)) 0 else least;
    }

    fn prefetchable(self: *const Engine, layer: u16) bool {
        if (layer >= self.layers.len) return false;
        const state = &self.layers[layer];
        return state.grouped != null and state.active and !state.borrowed and state.resident_map.ctx == null and state.slabs.len == quant.component_count;
    }

    /// The visits/layers a prediction made `lead` steps ahead can fill. Identical to `lead..layers.len` when
    /// `visit_layers == null`.
    pub fn prefetchTargets(self: *const Engine, lead: usize) usize {
        const sched = self.visitSchedule();
        if (sched.visit_layers == null) {
            var count: usize = 0;
            for (lead..self.layers.len) |layer| count += @intFromBool(self.prefetchable(@intCast(layer)));
            return count;
        }
        var count: usize = 0;
        const n_visits = sched.visitCount();
        for (0..n_visits) |v| {
            const target = sched.lookaheadTarget(v, lead) orelse continue;
            count += @intFromBool(self.prefetchable(target.layer));
        }
        return count;
    }

    /// Enables or disables host-side cached-only warm clamping. Turning it on quiesces any in-flight background
    /// prefetch so no speculative SSD fill races with clamped warm forwards.
    pub fn setWarmCacheOnly(self: *Engine, on: bool) void {
        if (on and !self.warm_cache_only) self.prefetchQuiesce();
        self.warm_cache_only = on;
    }

    /// Queues the experts `layer` is expected to pick: for each of `rows` rows, the first `m` of its `n` ranked candidates
    /// (`cand`, `n` per row, with the predicted pick `score` of each) that the pool does not hold. Best effort and never
    /// blocking; a full queue drops the job.
    pub fn prefetch(self: *Engine, layer: u16, cand: []const u16, score: []const f32, rows: usize, n: usize, m: usize) void {
        if (self.warm_cache_only) return;
        const pf = self.prefetcher orelse return;
        if (!self.prefetchable(layer) or rows == 0 or rows > Prefetcher.rows_max or n == 0 or n > Prefetcher.cand_max or cand.len != rows * n or score.len != cand.len) return;
        pf.tryEnqueue(layer, cand, score, rows, n, m);
    }

    /// Records speculative picks under logical `visit` (when a visit schedule is active) and queues a prefetch job
    /// for `visitLayer(visit)`.
    pub fn prefetchVisit(self: *Engine, visit: usize, cand: []const u16, score: []const f32, rows: usize, n: usize, m: usize) void {
        const layer = self.visitLayer(visit) orelse return;
        if (rows == 0 or rows > Prefetcher.rows_max or n == 0 or n > Prefetcher.cand_max or cand.len != rows * n or score.len != cand.len) return;
        self.visit_spec.record(visit, layer, cand, score, rows, n);
        if (self.warm_cache_only) return;
        const pf = self.prefetcher orelse return;
        if (!self.prefetchable(layer)) return;
        pf.tryEnqueueForVisit(@intCast(visit), layer, cand, score, rows, n, m);
    }

    /// Resolves `lookaheadTarget(visit, lead)` and submits `cand`/`score` for the target visit's physical layer,
    /// returning that physical layer or `null` when no safe lookahead target exists.
    pub fn prefetchLookahead(self: *Engine, visit: usize, lead: usize, cand: []const u16, score: []const f32, rows: usize, n: usize, m: usize) ?u16 {
        const target = self.prefetchLookaheadTarget(visit, lead) orelse return null;
        self.prefetchVisit(target.visit, cand, score, rows, n, m);
        return target.layer;
    }

    /// Submits a prefetch for the lookahead visit `visit + lead` using previously recorded per-visit speculative picks,
    /// returning the target physical layer or `null` when no target or cached entry exists.
    pub fn prefetchFromVisitCache(self: *Engine, visit: usize, lead: usize, m: usize) ?u16 {
        const target = self.prefetchLookaheadTarget(visit, lead) orelse return null;
        const entry = self.visit_spec.get(target.visit) orelse return null;
        if (entry.layer != target.layer) return null;
        if (!self.warm_cache_only) {
            if (self.prefetcher) |pf| {
                if (self.prefetchable(target.layer)) {
                    pf.tryEnqueueForVisit(@intCast(target.visit), target.layer, entry.candidates(), entry.scores(), entry.rows, entry.n, m);
                }
            }
        }
        return target.layer;
    }

    /// Blocks until no prefetch job reads or writes `layer`'s cache.
    pub fn prefetchPending(self: *const Engine, layer: u16) bool {
        const pf = self.prefetcher orelse return false;
        return pf.pending(layer);
    }

    pub fn prefetchWait(self: *Engine, layer: u16) void {
        const pf = self.prefetcher orelse return;
        pf.waitLayer(layer);
    }

    /// `prefetchWait` resolved through the active visit schedule (`visitLayer(visit)`).
    pub fn prefetchWaitVisit(self: *Engine, visit: usize) void {
        const layer = self.visitLayer(visit) orelse return;
        self.prefetchWait(layer);
    }

    /// Blocks until every prefetch job is done.
    pub fn prefetchQuiesce(self: *Engine) void {
        const pf = self.prefetcher orelse return;
        pf.quiesce();
    }

    /// Pick-score penalty (`--expert-cache-bias`) for prefetch ranking; false when bias is off or a job owns the layer.
    pub fn prefetchPenalty(self: *Engine, layer_index: u16, out: []f32) bool {
        if (!(self.cache_bias > 0) or layer_index >= self.layers.len) return false;
        if (self.prefetcher) |pf| {
            if (pf.isLayerBusy(layer_index)) return false;
        }
        return self.cachePenaltyHost(layer_index, out) catch false;
    }

    pub fn expertReadBytes(self: *const Engine, layer: u16, expert: u16) u64 {
        var bytes: u64 = 0;
        for (0..quant.component_count) |ci| bytes += self.store.spanAt(layer, expert, ci).len;
        return bytes;
    }

    pub fn cancelFills(self: *Engine) void {
        if (self.io_pool) |pool| pool.requestCancel();
    }

    /// The read rate the serving pool reaches on this machine: random uncached experts read a layer after another, `k`
    /// to a layer at each of `probe_widths`, for `probe_ns` each. The caches and counters are put back as they were.
    pub fn probeReadRate(self: *Engine) !ProbeReading {
        try self.awaitAsyncWarmCache();
        self.prefetchQuiesce();
        var out: ProbeReading = .{ .bps = @splat(0), .max_bps = 0 };
        if (self.plan.resident) return out;
        const Held = struct { layer: u16, caches: [quant.rate_group_limit]CacheSnapshot, count: usize, stats: LayerStats };
        var held: std.ArrayList(Held) = .empty;
        var h0_empty = true;
        defer {
            for (held.items, 0..) |*h, hi| {
                const gl = self.layers[h.layer].grouped.?;
                for (h.caches[0..h.count], gl.caches[0..h.count]) |*snapshot, *cache| {
                    // Never restore stale cache metadata onto `h0` if it already held warmed/cached experts
                    // whose slab bytes `prepareHost` may have evicted and overwritten.
                    if (h0_empty or hi != 0) snapshot.restore(cache);
                    snapshot.deinit(self.allocator);
                }
                self.layers[h.layer].stats = h.stats;
            }
            held.deinit(self.allocator);
        }
        for (self.layers, 0..) |*layer, li| {
            const gl = layer.grouped orelse continue;
            if (!layer.active or layer.borrowed or layer.resident_map.ctx != null) continue;
            var entry: Held = .{ .layer = @intCast(li), .caches = undefined, .count = 0, .stats = layer.stats };
            errdefer for (entry.caches[0..entry.count]) |*snapshot| snapshot.deinit(self.allocator);
            while (entry.count < gl.groups.count) : (entry.count += 1) entry.caches[entry.count] = try self.snapshotCache(&gl.caches[entry.count]);
            try held.append(self.allocator, entry);
        }
        if (held.items.len != 0) {
            const h0 = &held.items[0];
            outer: for (h0.caches[0..h0.count]) |*snap| {
                for (snap.ready) |r| if (r) {
                    h0_empty = false;
                    break :outer;
                };
            }
            if (!h0_empty) self.warm_done_async = false;
        }
        const totals = .{ self.fill_experts_total, self.fill_bytes_total, self.fill_ns_total, @atomicLoad(u64, &self.cache_snapshots, .monotonic), self.copy_ns_total, self.copy_bytes_total };
        defer {
            self.fill_experts_total = totals[0];
            self.fill_bytes_total = totals[1];
            self.fill_ns_total = totals[2];
            @atomicStore(u64, &self.cache_snapshots, totals[3], .monotonic);
            self.copy_ns_total = totals[4];
            self.copy_bytes_total = totals[5];
        }
        var prng = std.Random.DefaultPrng.init(0x5eed);
        const rnd = prng.random();
        const pickUncached = struct {
            fn pick(eng: *const Engine, layer: u16, gl: *const GroupedLayer, r: std.Random, buf: []u16) usize {
                const limit = @min(buf.len, gl.cache_slots);
                var per_group: [quant.rate_group_limit]u32 = @splat(0);
                var got: usize = 0;
                var tries: usize = 0;
                while (got < limit and tries < 1000) : (tries += 1) {
                    const e: u16 = @intCast(r.uintLessThan(usize, gl.expertCount()));
                    if (eng.isDropped(layer, e) or std.mem.indexOfScalar(u16, buf[0..got], e) != null) continue;
                    const g = gl.groups.groupOf(e);
                    if (per_group[g] >= gl.slots[g]) continue;
                    if (gl.caches[g].expert_to_slot[e - gl.groups.base[g]] >= 0) continue;
                    buf[got] = e;
                    per_group[g] += 1;
                    got += 1;
                }
                return got;
            }
        }.pick;
        var picks: [probe_widths[probe_widths.len - 1]]u16 = undefined;
        // Pre-fault one layer's probe slots so timing reflects SSD throughput, not first-touch zero-fill page faults.
        if (held.items.len != 0) {
            const h0 = held.items[0];
            const gl0 = self.layers[h0.layer].grouped.?;
            const wgot = pickUncached(self, h0.layer, gl0, rnd, &picks);
            if (wgot != 0) {
                var prepared = try self.prepareHost(h0.layer, picks[0..wgot]);
                prepared.deinit();
                if (h0_empty) for (h0.caches[0..h0.count], gl0.caches[0..h0.count]) |*snapshot, *cache| snapshot.restore(cache);
            }
        }
        for (probe_widths, &out.bps) |k, *bps| {
            const bytes0 = self.fill_bytes_total;
            const ns0 = self.fill_ns_total;
            var clock = Clock.init();
            var elapsed: u64 = 0;
            var visits: usize = 0;
            while (held.items.len != 0 and elapsed < probe_ns and visits < 4 * held.items.len) : (visits += 1) {
                const h = held.items[0];
                const gl = self.layers[h.layer].grouped.?;
                const got = pickUncached(self, h.layer, gl, rnd, picks[0..k]);
                if (got != 0) {
                    var prepared = try self.prepareHost(h.layer, picks[0..got]);
                    prepared.deinit();
                    if (h0_empty) for (h.caches[0..h.count], gl.caches[0..h.count]) |*snapshot, *cache| snapshot.restore(cache);
                }
                elapsed += clock.lap();
            }
            bps.* = prefetch_plan.readRate(self.fill_bytes_total - bytes0, self.fill_ns_total - ns0);
        }
        out.max_bps = prefetch_plan.probeMax(&out.bps);
        return out;
    }

    /// True when every active layer is rate-grouped, not borrowed, needs no CPU tile reshuffle, and uses contiguous
    /// un-sliced spans (no intra-expert `strided` TP slices), so `bulkFillGrouped` can read straight into `PageSlab`s.
    fn canBulkFillGrouped(self: *const Engine) bool {
        if (self.geometry.tp_moe_slice != null) return false;
        var any = false;
        for (self.layers) |*layer| {
            if (!layer.active) continue;
            any = true;
            const gl = layer.grouped orelse return false;
            if (layer.borrowed or layer.slabs.len != quant.component_count) return false;
            if (gl.tile_major and !gl.source_tile_major) return false;
        }
        return any;
    }

    fn groupedWarmPicks(self: *const Engine, out: *std.ArrayList(u16), gl: *const GroupedLayer, routed: usize, layer_index: u16, warm_count: usize) !void {
        out.clearRetainingCapacity();
        if (self.layerFitsAll(layer_index)) {
            for (0..self.geometry.experts) |e| {
                if (self.isDropped(layer_index, @intCast(e))) continue;
                try out.append(self.allocator, @intCast(e));
            }
            return;
        }
        if (self.warm_usage) |u| {
            try plan_mod.rankedWarm(self.allocator, out, gl.groups, &gl.slots, u.counts[routed], self.geometry.drop, layer_index);
            if (out.items.len != 0) return;
        }
        try plan_mod.unrankedGroupedWarm(self.allocator, out, gl.groups, &gl.slots, warm_count, self.geometry.drop, layer_index);
    }

    const BulkMode = enum { resident, warm_cache };

    /// Cross-layer direct-IO bulk loader for `loadResident()` and `warmCache()` on rate-grouped engines.
    /// Resolves every active layer's picks, coalesces contiguous `(fd, offset, dst)` runs up to 16 MiB, sorts by
    /// `(fd, offset)`, and reads directly into `PageSlab`s via `expert_io.preadBatch` with zero bounce copies and one
    /// thread-pool barrier. Returns `false` (leaving all caches untouched) when a fallback to per-layer `prepareHost`
    /// is required (e.g. non-grouped engine, tile reshuffle, or a warm-cache pick overflowing a rate group).
    fn bulkFillGrouped(self: *Engine, mode: BulkMode) !bool {
        if (!self.canBulkFillGrouped()) return false;
        const n = quant.component_count;
        const warm_count = if (mode == .warm_cache) self.warmSlotsPerLayer() else 0;
        if (mode == .warm_cache and warm_count == 0 and !self.hasAnyFullLayer()) return true;

        var active_count: usize = 0;
        for (self.layers) |*layer| {
            if (layer.active) active_count += 1;
        }
        if (active_count == 0) return false;

        const LayerWork = struct {
            layer_index: u16,
            gl: *GroupedLayer,
            resolutions: [quant.rate_group_limit]GroupResolution = undefined,
            resolved: usize = 0,
            txn: FillTxn,
            slab_set: ?usize = null,
            has_misses: bool = false,
            has_reads: bool = false,
            scale_reads: std.ArrayList(ScaleRead) = .empty,
        };

        const work = try self.allocator.alloc(LayerWork, active_count);
        defer self.allocator.free(work);
        var age_log: std.ArrayList(AgedSlot) = .empty;
        defer age_log.deinit(self.allocator);

        var prepared_layers: usize = 0;
        defer {
            for (work[0..prepared_layers]) |*w| {
                w.txn.deinit();
                for (w.resolutions[0..w.resolved]) |*res| res.deinit(self.allocator);
                w.scale_reads.deinit(self.allocator);
            }
        }

        const occurrences = try self.allocator.alloc(u16, if (mode == .resident) self.geometry.kept() else 0);
        defer self.allocator.free(occurrences);
        var ranked: std.ArrayList(u16) = .empty;
        defer ranked.deinit(self.allocator);
        var local: std.ArrayList(u16) = .empty;
        defer local.deinit(self.allocator);

        var routed: usize = 0;
        for (self.layers, 0..) |*layer, li| {
            if (!layer.active) continue;
            defer routed += 1;
            const gl = layer.grouped.?;
            const layer_index: u16 = @intCast(li);

            const picks: []const u16 = switch (mode) {
                .resident => blk: {
                    var next: usize = 0;
                    for (0..self.geometry.experts) |e| {
                        if (self.isDropped(layer_index, @intCast(e))) continue;
                        occurrences[next] = @intCast(e);
                        next += 1;
                    }
                    break :blk occurrences[0..next];
                },
                .warm_cache => blk: {
                    try self.groupedWarmPicks(&ranked, gl, routed, layer_index, warm_count);
                    break :blk ranked.items;
                },
            };

            const w = &work[prepared_layers];
            w.* = .{ .layer_index = layer_index, .gl = gl, .txn = FillTxn.init(self.allocator, &age_log) };
            prepared_layers += 1;

            const count: usize = gl.groups.count;
            while (w.resolved < count) {
                local.clearRetainingCapacity();
                for (picks) |expert| {
                    if (gl.groups.groupOf(expert) == w.resolved) {
                        try local.append(self.allocator, expert - gl.groups.base[w.resolved]);
                    }
                }
                try w.txn.captureUndo(&gl.caches[w.resolved], local.items, &self.cache_snapshots);
                w.resolutions[w.resolved] = try gl.caches[w.resolved].resolve(self.allocator, local.items);
                const res = &w.resolutions[w.resolved];
                w.resolved += 1;
                if (res.workspace) return false;
                if (res.misses > 0) w.has_misses = true;
            }
        }

        // Acquire fill locks on all layers with misses before writing any kept scales or reading from disk.
        for (work[0..prepared_layers]) |*w| {
            if (!w.has_misses) continue;
            const layer = &self.layers[w.layer_index];
            w.slab_set = try w.txn.beginSlabs(layer.slabs, .all);
        }

        var raw_reads: std.ArrayList(io_mod.BatchRead) = .empty;
        defer raw_reads.deinit(self.allocator);
        var total_misses: u64 = 0;
        var total_bytes: u64 = 0;

        for (work[0..prepared_layers]) |*w| {
            if (!w.has_misses) continue;
            const layer = &self.layers[w.layer_index];
            const gl = w.gl;
            for (w.resolutions[0..w.resolved], 0..) |resolution, g| {
                for (resolution.bindings) |binding| {
                    if (binding.hit) continue;
                    total_misses += 1;
                    const global = gl.groups.base[g] + binding.expert;
                    const slot = binding.slot orelse return error.ExpertBindingMissing;
                    var scale_read: ScaleRead = .{ .expert = global };
                    for (0..n) |ci| {
                        const source = self.store.spanAt(w.layer_index, global, ci);
                        const dst = gl.cacheRegion(&layer.slabs[ci], g, ci, slot);
                        const slen: usize = @intCast(source.len);
                        if (ci % 3 != 0) {
                            if (self.copyKeptScale(&w.txn, true, w.layer_index, global, ci, dst[0..slen])) continue;
                            scale_read.dst[ci] = dst[0..slen];
                        }
                        try raw_reads.append(self.allocator, .{
                            .fd = self.fds[source.file],
                            .offset = source.offset,
                            .dst = dst[0..slen],
                        });
                        w.has_reads = true;
                        total_bytes += source.len;
                    }
                    if (self.kept != null and scale_read.dst[1].len > 0) {
                        try w.scale_reads.append(self.allocator, scale_read);
                    }
                }
            }
        }

        const batchReadLess = struct {
            fn less(_: void, a: io_mod.BatchRead, b: io_mod.BatchRead) bool {
                if (a.fd != b.fd) return a.fd < b.fd;
                return a.offset < b.offset;
            }
        }.less;
        std.mem.sort(io_mod.BatchRead, raw_reads.items, {}, batchReadLess);

        var coalesced: std.ArrayList(io_mod.BatchRead) = .empty;
        defer coalesced.deinit(self.allocator);
        try coalesced.ensureTotalCapacity(self.allocator, raw_reads.items.len);
        const max_coalesce: usize = 16 << 20;
        for (raw_reads.items) |r| {
            if (r.dst.len == 0) continue;
            if (coalesced.items.len > 0) {
                const prev = &coalesced.items[coalesced.items.len - 1];
                const prev_end = std.math.add(u64, prev.offset, prev.dst.len) catch null;
                if (prev.fd == r.fd and
                    prev_end != null and prev_end.? == r.offset and
                    @intFromPtr(prev.dst.ptr) + prev.dst.len == @intFromPtr(r.dst.ptr) and
                    r.dst.len <= max_coalesce - prev.dst.len)
                {
                    prev.dst = prev.dst.ptr[0 .. prev.dst.len + r.dst.len];
                    continue;
                }
            }
            try coalesced.append(self.allocator, r);
        }

        var fill_clock = Clock.init();
        if (coalesced.items.len > 0) {
            for (work[0..prepared_layers]) |*w| {
                if (w.has_reads) w.txn.markIoStarted();
            }
            const workers = if (self.io_pool) |p| p.opts.workers else FILL_WORKERS;
            io_mod.preadBatch(self.allocator, coalesced.items, workers) catch |e| {
                return if (e == error.FillShortRead) error.FillSpanPastEof else e;
            };
        }
        const elapsed = fill_clock.lap();

        for (work[0..prepared_layers]) |*w| {
            if (w.scale_reads.items.len > 0) try self.keepRead(w.layer_index, w.scale_reads.items);
        }
        for (work[0..prepared_layers]) |*w| {
            if (w.slab_set) |set_idx| try w.txn.retireSet(set_idx);
        }
        for (work[0..prepared_layers]) |*w| {
            if (w.has_misses) {
                for (w.resolutions[0..w.resolved], 0..) |resolution, g| {
                    for (resolution.bindings) |binding| {
                        if (!binding.hit) w.gl.caches[g].markReady(binding.slot.?);
                    }
                }
            }
            _ = w.txn.commit();
        }
        self.fill_experts_total += total_misses;
        self.fill_bytes_total += total_bytes;
        self.bulk_bytes_read += total_bytes;
        self.fill_ns_total += elapsed;
        return true;
    }

    fn asyncBulkMain(self: *Engine, task: *AsyncTask) void {
        const io = std.Io.Threaded.global_single_threaded.io();
        const t0 = std.Io.Timestamp.now(io, .awake);
        const before = self.fill_bytes_total;
        const mode: BulkMode = switch (task.kind) {
            .resident => .resident,
            .warm_cache => .warm_cache,
        };
        task.handled = self.bulkFillGrouped(mode) catch |e| {
            task.err = e;
            return;
        };
        if (task.handled and task.kind == .warm_cache) {
            self.preloadKeptScales() catch |e| {
                task.err = e;
                return;
            };
        }
        task.bytes = self.fill_bytes_total - before;
        task.elapsed_ns = @intCast(@max(@as(i96, 0), t0.untilNow(io, .awake).nanoseconds));
    }

    /// Starts `bulkFillGrouped(.warm_cache)` on a background thread so SSD reads overlap with pipeline preload,
    /// model init, and vision encoder init. Joined by `warmCache()`, `awaitAsyncWarmCache()`, or `deinit()`.
    pub fn startAsyncWarmCache(self: *Engine) !void {
        if (self.plan.resident or self.async_task != null or self.warm_done_async or (self.warmSlotsPerLayer() == 0 and !self.hasAnyFullLayer()) or !self.canBulkFillGrouped()) return;
        const task = try self.allocator.create(AsyncTask);
        errdefer self.allocator.destroy(task);
        task.* = .{ .thread = undefined, .kind = .warm_cache };
        task.thread = try std.Thread.spawn(.{ .stack_size = 512 * 1024 }, asyncBulkMain, .{ self, task });
        self.async_task = task;
    }

    fn awaitAsyncWarmCacheUntimed(self: *Engine) !void {
        const task = self.async_task orelse return;
        if (task.kind != .warm_cache) return;
        task.thread.join();
        const err = task.err;
        const handled = task.handled;
        self.allocator.destroy(task);
        self.async_task = null;
        if (err) |e| return e;
        if (handled) {
            try self.buildFullLayerResidentMaps();
            self.warm_done_async = true;
        }
    }

    pub fn awaitAsyncWarmCache(self: *Engine) !void {
        const task = self.async_task orelse return;
        if (task.kind != .warm_cache) return;
        const load_clock = @import("load_clock.zig");
        const cache_t0 = load_clock.now();
        defer load_clock.cacheDone(cache_t0);
        try self.awaitAsyncWarmCacheUntimed();
    }

    /// Starts `bulkFillGrouped(.resident)` on a background thread when the engine was created with
    /// `defer_resident_load = true`. Joined by `awaitAsyncResidentLoad()` (which builds the GPU resident maps on the
    /// inference thread) or `deinit()`.
    pub fn startAsyncResidentLoad(self: *Engine) !void {
        if (!self.resident_pending or self.async_task != null or !self.canBulkFillGrouped()) return;
        const task = try self.allocator.create(AsyncTask);
        errdefer self.allocator.destroy(task);
        task.* = .{ .thread = undefined, .kind = .resident };
        task.thread = try std.Thread.spawn(.{ .stack_size = 512 * 1024 }, asyncBulkMain, .{ self, task });
        self.async_task = task;
    }

    pub fn awaitAsyncResidentLoad(self: *Engine) !void {
        const has_resident_task = if (self.async_task) |task| task.kind == .resident else false;
        if (!has_resident_task and !self.resident_pending) return;
        // What the load waits here for a resident pack's experts is its `[load]` line's expert cache time.
        const load_clock = @import("load_clock.zig");
        const cache_t0 = load_clock.now();
        defer load_clock.cacheDone(cache_t0);
        if (self.async_task) |task| if (task.kind == .resident) {
            task.thread.join();
            const err = task.err;
            const handled = task.handled;
            const bytes = task.bytes;
            const elapsed_ns = task.elapsed_ns;
            self.allocator.destroy(task);
            self.async_task = null;
            self.resident_pending = false;
            if (err) |e| return e;
            if (handled) {
                try self.finishResidentMaps(bytes, elapsed_ns);
                return;
            }
            return self.loadResident();
        };
        self.resident_pending = false;
        try self.loadResident();
    }

    pub fn warmCache(self: *Engine) !void {
        try self.awaitAsyncWarmCacheUntimed();
        if (self.warm_done_async) {
            self.warm_done_async = false;
            self.prefetchQuiesce();
            try self.preloadKeptScales();
            return;
        }
        self.prefetchQuiesce();
        const warm_count = self.warmSlotsPerLayer();
        if (warm_count == 0 and !self.hasAnyFullLayer()) {
            try self.preloadKeptScales();
            return;
        }
        self.drainPendingReaders();
        if (try self.bulkFillGrouped(.warm_cache)) {
            try self.preloadKeptScales();
            try self.buildFullLayerResidentMaps();
            return;
        }

        const occurrences = try self.allocator.alloc(u16, warm_count);
        defer self.allocator.free(occurrences);
        var ranked: std.ArrayList(u16) = .empty;
        defer ranked.deinit(self.allocator);
        var routed: usize = 0;

        for (self.layers, 0..) |*layer, layer_index| {
            if (!layer.active) continue;
            defer routed += 1;
            const picks: []const u16 = if (layer.grouped) |gl| blk: {
                try self.groupedWarmPicks(&ranked, gl, routed, @intCast(layer_index), warm_count);
                break :blk ranked.items;
            } else blk: {
                var next: u16 = 0;
                for (occurrences) |*expert| {
                    while (self.isDropped(@intCast(layer_index), next)) next += 1;
                    expert.* = next;
                    next += 1;
                }
                break :blk occurrences;
            };
            if (picks.len == 0) continue;
            const saved_stats = layer.stats;
            defer layer.stats = saved_stats;
            var prepared = try self.prepareHost(@intCast(layer_index), picks);
            prepared.deinit();
        }
        try self.preloadKeptScales();
        try self.buildFullLayerResidentMaps();
    }

    /// MLX bytes of layer `li`'s pool (its slabs and its bank's meta table), 0 when it is released or not rate-grouped.
    pub fn poolBytes(self: *const Engine, li: u16) u64 {
        const layer = &self.layers[li];
        const gl = layer.grouped orelse return 0;
        if (layer.borrowed) return 0;
        var bytes: u64 = 0;
        for (layer.slabs) |operand| {
            if (operand.present) bytes += operand.stride * operand.count;
        }
        const meta = gl.cache_ragged.meta;
        if (meta.ctx != null) bytes += mlx.mlx_array_size(meta) * mlx.mlx_array_itemsize(meta);
        return bytes;
    }

    pub fn isBorrowed(self: *const Engine, li: u16) bool {
        return self.layers[li].borrowed;
    }

    /// The pool bytes a prefill can still release: every resident pool from `borrow_from` on, less the union workspace
    /// a resident pack must make before its first release.
    pub fn borrowableBytes(self: *const Engine) u64 {
        var bytes: u64 = 0;
        var li: usize = self.borrow_from;
        while (li < self.layers.len) : (li += 1) bytes += self.poolBytes(@intCast(li));
        return bytes -| self.unionPending();
    }

    /// The bytes the union workspace takes: its nine slabs and the meta table of each layer that may be released.
    pub fn unionBytes(self: *const Engine) u64 {
        const parts = self.unionParts();
        return parts.slabs + parts.metas * parts.meta;
    }

    /// What making the union workspace may take from `lentReading`: its slabs, and each meta table at its pool class
    /// twice, since one the engine takes from its free buffers leaves their credit too.
    fn unionReadBound(self: *const Engine) u64 {
        const parts = self.unionParts();
        return parts.slabs + parts.metas * 2 * @import("tensor/pool_class.zig").poolBytes(parts.meta);
    }

    fn unionParts(self: *const Engine) struct { slabs: u64, meta: u64, metas: u64 } {
        var slabs: u64 = 0;
        var metas: u64 = 0;
        for (self.layers, 0..) |*layer, li| {
            const gl = layer.grouped orelse continue;
            if (slabs == 0) {
                for (self.union_elems) |elems| slabs += elems * 2;
                for (0..quant.component_count) |ci| {
                    if (ci % 3 != 0) slabs += @as(u64, self.geometry.kept()) * gl.pieceBytes(0, ci);
                }
            }
            if (li >= self.borrow_from) metas += 1;
        }
        return .{ .slabs = slabs, .meta = @as(u64, self.geometry.kept()) * sushi_exl3.rate_groups.META_WORDS * 4, .metas = metas };
    }

    /// What a resident pack's first release must first pay for the union workspace; 0 once it exists.
    pub fn unionPending(self: *const Engine) u64 {
        return if (self.plan.resident and self.grouped_union.len == 0) self.unionBytes() else 0;
    }

    /// A resident pack makes the union workspace for its released layers, sized for the widest of all of them.
    fn ensureUnion(self: *Engine) !void {
        return self.ensureUnionFrom(self.borrow_from);
    }

    fn ensureUnionFrom(self: *Engine, from: u16) !void {
        if (self.grouped_union.len != 0) return;
        var widest: ?*const GroupedLayer = null;
        for (self.layers) |*layer| if (layer.grouped) |g| {
            widest = g;
        };
        const shape = widest orelse return error.ExpertLayerNotGrouped;
        self.grouped_union = try slabs_mod.createGroupedSlabs(self.allocator, shape, null, self.geometry.kept(), self.s, self.union_elems);
        errdefer self.dropUnion();
        var pool_buf: [quant.rate_group_limit]rate_groups_pool = undefined;
        const start: usize = @min(@as(usize, from), self.layers.len);
        for (self.layers[start..]) |*layer| if (layer.grouped) |g| {
            g.union_ragged = try Ragged.initPoolsAligned(self.s, g.hidden, g.inter, g.pools(true, &pool_buf), g.alignWords(), slabs_mod.slabTriple(self.grouped_union, 0), slabs_mod.slabTriple(self.grouped_union, 1), slabs_mod.slabTriple(self.grouped_union, 2));
            g.union_ragged.tile_major = g.tile_major;
        };
    }

    fn dropUnion(self: *Engine) void {
        for (self.layers) |*layer| if (layer.grouped) |g| g.union_ragged.deinit();
        for (self.grouped_union) |*operand| operand.destroy(self.allocator, self.s);
        if (self.grouped_union.len != 0) self.allocator.free(self.grouped_union);
        self.grouped_union = &.{};
    }

    fn finishResidentMaps(self: *Engine, bytes: u64, elapsed_ns: u64) !void {
        for (self.layers, 0..) |*layer, li| {
            if (layer.grouped == null) continue;
            try self.buildResidentMap(@intCast(li));
        }
        const ms: u64 = elapsed_ns / std.time.ns_per_ms;
        log.info("[expert-stream] resident: read {d:.3} GB of routed experts in {d} ms; routes read no SSD\n", .{ @as(f64, @floatFromInt(bytes)) / 1e9, ms });
    }

    /// Reads every routed expert of a resident pack into its pool and maps each expert to its slot.
    fn loadResident(self: *Engine) !void {
        const io = std.Io.Threaded.global_single_threaded.io();
        const t0 = std.Io.Timestamp.now(io, .awake);
        const before = self.fill_bytes_total;
        self.drainPendingReaders();
        if (try self.bulkFillGrouped(.resident)) {
            const elapsed_ns: u64 = @intCast(@max(@as(i96, 0), t0.untilNow(io, .awake).nanoseconds));
            try self.finishResidentMaps(self.fill_bytes_total - before, elapsed_ns);
            return;
        }
        const all = try self.allocator.alloc(u16, self.geometry.kept());
        defer self.allocator.free(all);
        for (self.layers, 0..) |*layer, li| {
            if (layer.grouped == null) continue;
            const stats = layer.stats;
            defer layer.stats = stats;
            var next: usize = 0;
            for (0..self.geometry.experts) |e| {
                if (self.isDropped(@intCast(li), @intCast(e))) continue;
                all[next] = @intCast(e);
                next += 1;
            }
            var prepared = try self.prepareHost(@intCast(li), all);
            prepared.deinit();
            try self.buildResidentMap(@intCast(li));
        }
        const ms: u64 = @intCast(@divTrunc(t0.untilNow(io, .awake).nanoseconds, std.time.ns_per_ms));
        log.info("[expert-stream] resident: read {d:.3} GB of routed experts in {d} ms; routes read no SSD\n", .{ @as(f64, @floatFromInt(self.fill_bytes_total - before)) / 1e9, ms });
    }

    fn buildResidentMap(self: *Engine, li: u16) !void {
        const layer = &self.layers[li];
        const gl = layer.grouped orelse return error.ExpertLayerNotGrouped;
        const host = try self.allocator.alloc(i32, self.geometry.experts);
        defer self.allocator.free(host);
        for (host, 0..) |*slot, e| {
            // A dropped expert has no slot; the router never picks it.
            if (self.isDropped(li, @intCast(e))) {
                slot.* = -1;
                continue;
            }
            const g = gl.groups.groupOf(@intCast(e));
            const local = gl.caches[g].expert_to_slot[e - gl.groups.base[g]];
            if (local < 0 or !gl.caches[g].ready[@intCast(local)]) return error.ResidentExpertMissing;
            slot.* = @as(i32, @intCast(gl.slot_base[g])) + local;
        }
        const scope = mlx.engine.enter(self.s);
        defer scope.end();
        const map = try mlx.newData(host.ptr, &[_]c_int{@intCast(host.len)}, .int32);
        if (layer.resident_map.ctx != null) _ = mlx.mlx_array_free(layer.resident_map);
        layer.resident_map = map;
    }

    /// The lossy pick on a rate-grouped layer: a missed expert may take any expert already in one of the layer's pools,
    /// read through that expert's own group, with the missed expert's weight (`substituteMisses`). Returns the swaps.
    pub fn swapGroupedMisses(self: *Engine, li: u16, ids: []u16, scores: []const f32, tolerance: f32, k: usize) !u32 {
        self.prefetchWait(li);
        const layer = &self.layers[li];
        const gl = layer.grouped orelse return 0;
        if (layer.borrowed) return 0;
        const experts: usize = self.geometry.experts;
        if (k == 0 or scores.len != ids.len / k * experts) return 0;
        if (layer.starved.len != experts) {
            if (layer.starved.len != 0) self.allocator.free(layer.starved);
            layer.starved = &.{};
            layer.starved = try self.allocator.alloc(u8, experts);
            @memset(layer.starved, 0);
        }
        const flags = try self.allocator.alloc(bool, experts * 3);
        defer self.allocator.free(flags);
        for (flags[0..experts], 0..) |*cached, e| {
            const g = gl.groups.groupOf(@intCast(e));
            const slot = gl.caches[g].expert_to_slot[e - gl.groups.base[g]];
            cached.* = slot >= 0 and gl.caches[g].ready[@intCast(slot)];
        }
        const swapped = plan_mod.substituteMisses(ids, scores, flags[0..experts], tolerance, k, flags[experts .. 2 * experts], flags[2 * experts ..], layer.starved);
        if (self.swap_seen_ids == 0) log.info("[expert-swap] engaged on rate-grouped layers: tolerance={d:.2} (lossy: a missed expert is replaced by a pooled one within that relative score)\n", .{tolerance});
        const first = swapped > 0 and self.swapped_ids == 0;
        self.swapped_ids += swapped;
        self.swap_seen_ids += ids.len;
        if (first or self.swap_seen_ids -% self.swap_reported_at >= 100_000) {
            self.swap_reported_at = self.swap_seen_ids;
            log.info("[expert-swap] swapped {d} of {d} routed ids so far\n", .{ self.swapped_ids, self.swap_seen_ids });
        }
        return swapped;
    }

    /// True when active rate-grouped layer `li` has cache pool slots for every kept (non-dropped) expert in every
    /// rate group, so once warmed no expert of `li` can ever be evicted.
    pub fn layerFitsAll(self: *const Engine, li: u16) bool {
        if (li >= self.layers.len) return false;
        const layer = &self.layers[li];
        if (!layer.active or layer.borrowed) return false;
        const gl = layer.grouped orelse return false;
        if (layer.slabs.len != quant.component_count) return false;
        for (0..gl.groups.count) |g| {
            if (gl.slots[g] < gl.groups.keptOf(g)) return false;
        }
        return true;
    }

    fn hasAnyFullLayer(self: *const Engine) bool {
        for (0..self.layers.len) |li| {
            if (self.layerFitsAll(@intCast(li))) return true;
        }
        return false;
    }

    /// True when active rate-grouped layer `li` fits all kept experts AND every kept expert is loaded and marked ready
    /// in its pool cache, guaranteeing `buildResidentMap(li)` has exact verified slots for every non-dropped expert.
    pub fn layerAllKeptReady(self: *const Engine, li: u16) bool {
        if (!self.layerFitsAll(li)) return false;
        const gl = self.layers[li].grouped.?;
        for (0..self.geometry.experts) |e| {
            const eid: u16 = @intCast(e);
            if (self.isDropped(li, eid)) continue;
            const g = gl.groups.groupOf(eid);
            const local = gl.caches[g].expert_to_slot[eid - gl.groups.base[g]];
            if (local < 0 or !gl.caches[g].ready[@intCast(local)]) return false;
        }
        return true;
    }

    /// Builds GPU `resident_map` tables on the inference thread for any streamed rate-grouped layer whose pools hold
    /// every kept expert loaded and ready, enabling zero-`idswait` GPU-only routing on those layers while keeping
    /// partial layers on the streamed path.
    fn buildFullLayerResidentMaps(self: *Engine) !void {
        var promoted: usize = 0;
        for (self.layers, 0..) |*layer, li| {
            const idx: u16 = @intCast(li);
            if (layer.resident_map.ctx != null) continue;
            if (!self.layerAllKeptReady(idx)) continue;
            try self.buildResidentMap(idx);
            promoted += 1;
        }
        if (promoted > 0) {
            log.info("[expert-stream] per-layer resident bypass: {d}/{d} active layers pinned on GPU (zero idswait)\n", .{
                promoted, plan_mod.moeLayerCount(self.geometry),
            });
        }
    }

    /// Whether active layer `li` routes through its GPU resident map (`residentRoute`), bypassing CPU `idswait` and
    /// host routing even when the engine as a whole is streamed (`!plan.resident`).
    pub fn layerResident(self: *const Engine, li: u16) bool {
        return li < self.layers.len and self.layers[li].active and self.residentRoute(li) != null;
    }

    /// Every active layer routes through its resident map (`residentRoute`): no route fills a slab from the SSD.
    pub fn allResident(self: *const Engine) bool {
        for (self.layers, 0..) |*layer, li| {
            if (layer.active and self.residentRoute(@intCast(li)) == null) return false;
        }
        return true;
    }

    pub const ResidentRoute = struct { map: mlx.mlx_array, bank: *const Ragged };

    /// A resident layer's route needs no host read: the GPU maps the router's ids through `map` into `bank`. Null for a
    /// streamed or released layer.
    pub fn residentRoute(self: *const Engine, li: u16) ?ResidentRoute {
        const layer = &self.layers[li];
        if (layer.borrowed or layer.resident_map.ctx == null) return null;
        return .{ .map = layer.resident_map, .bank = &layer.grouped.?.cache_ragged };
    }

    /// Publishes what a prefill may still borrow (`ModelConfig.expert_borrow_bytes`) and what is lent (`lent_total`,
    /// this engine's share in `ModelConfig.expert_lent_bytes`).
    pub fn publishBorrowable(self: *Engine) void {
        if (self.borrow_publish) |dst| @atomicStore(u64, dst, self.borrowableBytes(), .monotonic);
        self.publishLent(self.lentOutstanding());
        if (self.lent_publish) |dst| @atomicStore(u64, dst, self.lent_published, .monotonic);
    }

    fn publishLent(self: *Engine, lent: u64) void {
        _ = lent_total.fetchAdd(lent, .monotonic);
        _ = lent_total.fetchSub(self.lent_published, .monotonic);
        self.lent_published = lent;
    }

    /// What the released pools' read-back takes back from admission's reading: what each pool's release moved in
    /// `lentReading`. A resident pack's union workspace is in the active bytes until the last read-back drops it, so a
    /// promise holds it beside every pool the read-back takes back.
    pub fn lentOutstanding(self: *const Engine) u64 {
        var lent: i64 = 0;
        var any = false;
        for (self.layers) |*layer| if (layer.borrowed) {
            lent += layer.lent_read;
            any = true;
        };
        // A layer released with no union workspace (its workspace and take-back both failed) is healed before the next
        // forward, which makes the workspace: held back before it is made.
        if (any and self.grouped_union.len == 0) lent += @intCast(self.unionReadBound());
        return @intCast(@max(lent, 0));
    }

    /// Releases rate-grouped layer `li`'s pool: its experts are remembered, its bank dropped and its slabs unmapped
    /// once MLX lets go of them. Until `restoreLayer` its routes read through the union workspace. Returns the bytes
    /// MLX gave back (a slab whose release timed out stays mapped and is not counted).
    pub fn borrowLayer(self: *Engine, li: u16) !u64 {
        self.prefetchWait(li);
        const layer = &self.layers[li];
        const gl = layer.grouped orelse return error.ExpertLayerNotGrouped;
        if (layer.borrowed) return 0;
        self.drainPendingReaders();
        _ = mlx.mlx_synchronize(self.s);
        var saved: std.ArrayList(u16) = .empty;
        errdefer saved.deinit(self.allocator);
        for (gl.caches[0..gl.caches_made], 0..) |*cache, g| {
            for (cache.slot_to_expert, cache.ready) |expert, ready| {
                if (ready and expert != std.math.maxInt(u16)) try saved.append(self.allocator, @intCast(gl.groups.base[g] + expert));
            }
        }
        layer.saved = try saved.toOwnedSlice(self.allocator);
        const before = lentReading();
        const freed = self.dropPool(layer, gl);
        // Measured as the pool leaves, so every exit that leaves the layer released publishes it, stranded included.
        layer.lent_read = lentReading() - before;
        layer.borrowed = true;
        layer.lent = freed;
        defer self.publishBorrowable();
        // Released first, so the workspace comes out of the pool it replaces; without one the layer takes its pool back.
        self.ensureUnion() catch |e| {
            self.restoreLayer(li) catch |re| log.err("[expert-stream] layer {d} stays released with no union workspace until the next forward: {s}\n", .{ li, @errorName(re) });
            return e;
        };
        return freed;
    }

    /// A released layer reads its picks through the union workspace. One left without it (a release whose take-back
    /// failed too) gets the workspace, else its pool back; when neither can be made the forward is refused.
    pub fn healReleased(self: *Engine) !void {
        if (self.grouped_union.len != 0) return;
        for (self.layers) |*layer| {
            if (layer.borrowed) break;
        } else return;
        if (self.ensureUnion()) |_| {
            self.publishBorrowable();
            return;
        } else |union_err| for (self.layers, 0..) |*layer, li| {
            if (!layer.borrowed) continue;
            self.restoreLayer(@intCast(li)) catch |e| {
                log.err("[expert-stream] layer {d} is released with no union workspace: the workspace failed ({s}), and its pool ({s})\n", .{ li, @errorName(union_err), @errorName(e) });
                return error.ReleasedLayerHasNoUnion;
            };
        }
    }

    /// Drops a layer's bank, caches, slabs and resident map once no reader holds them; returns the bytes MLX gave back.
    fn dropPool(self: *Engine, layer: *LayerState, gl: *GroupedLayer) u64 {
        const meta = gl.cache_ragged.meta;
        var freed: u64 = if (meta.ctx != null) mlx.mlx_array_size(meta) * mlx.mlx_array_itemsize(meta) else 0;
        gl.cache_ragged.deinit();
        gl.deinitCaches();
        for (layer.slabs) |*operand| {
            if (!operand.present) continue;
            const bytes = operand.stride * operand.count;
            if (operand.release(self.allocator, self.s)) freed += bytes;
        }
        if (layer.slabs.len != 0) self.allocator.free(layer.slabs);
        layer.slabs = &.{};
        if (layer.resident_map.ctx != null) _ = mlx.mlx_array_free(layer.resident_map);
        layer.resident_map = .{ .ctx = null };
        return freed;
    }

    pub fn lentBytes(self: *const Engine, li: u16) u64 {
        return if (self.layers[li].borrowed) self.layers[li].lent else 0;
    }

    /// Gives a released layer its pool back and reads into it the experts it held when released. A restore that fails
    /// leaves the layer released, as it was.
    pub fn restoreLayer(self: *Engine, li: u16) !void {
        self.prefetchWait(li);
        const layer = &self.layers[li];
        const gl = layer.grouped orelse return error.ExpertLayerNotGrouped;
        if (!layer.borrowed) return;
        try self.rebuildPool(layer, gl);
        errdefer {
            self.drainPendingReaders();
            _ = mlx.mlx_synchronize(self.s);
            _ = self.dropPool(layer, gl);
        }
        // The refill reads into the pool, which only a layer that is not released has.
        layer.borrowed = false;
        errdefer layer.borrowed = true;
        if (layer.saved.len != 0) {
            const stats = layer.stats;
            defer layer.stats = stats;
            var prepared = try self.prepareHost(li, layer.saved);
            prepared.deinit();
        }
        if (self.plan.resident or self.layerAllKeptReady(li)) try self.buildResidentMap(li);
        self.allocator.free(layer.saved);
        layer.saved = &.{};
        self.publishBorrowable();
        if (!self.plan.resident) return;
        for (self.layers) |*other| if (other.borrowed) return;
        self.drainPendingReaders();
        _ = mlx.mlx_synchronize(self.s);
        self.dropUnion();
        self.publishBorrowable();
    }

    fn rebuildPool(self: *Engine, layer: *LayerState, gl: *GroupedLayer) !void {
        layer.slabs = try slabs_mod.createGroupedSlabs(self.allocator, gl, gl.slots[0..gl.groups.count], gl.cache_slots, self.s, null);
        errdefer {
            for (layer.slabs) |*operand| operand.destroy(self.allocator, self.s);
            self.allocator.free(layer.slabs);
            layer.slabs = &.{};
        }
        try gl.buildCacheBank(self.s, layer.slabs);
        errdefer gl.cache_ragged.deinit();
        try gl.initCaches(self.allocator);
    }

    pub const AliasPlan = struct {
        borrow_from: u16,
        layer_count: u16,
        total_bytes: u64,
    };

    /// Computes how many active rate-grouped layers from `borrow_from` upward fit within `budget` (or all if null).
    pub fn aliasPlan(self: *const Engine, borrow_from: u16, budget: ?u64) AliasPlan {
        var total: u64 = 0;
        var count: u16 = 0;
        for (self.layers, 0..) |*layer, li| {
            if (li < borrow_from or !layer.active) continue;
            if (!self.plan.resident and layer.resident_map.ctx != null) continue;
            const gl = layer.grouped orelse continue;
            const need = slabs_mod.layerSlabBytes(gl);
            if (budget) |cap| if (total + need > cap) break;
            total += need;
            count += 1;
        }
        return .{ .borrow_from = borrow_from, .layer_count = count, .total_bytes = total };
    }

    fn aliasHasUnion(ctx: *anyopaque) bool {
        const self: *const Engine = @ptrCast(@alignCast(ctx));
        return self.grouped_union.len != 0;
    }

    fn aliasEnsureUnionFrom(ctx: *anyopaque, from: u16) anyerror!void {
        const self: *Engine = @ptrCast(@alignCast(ctx));
        try self.ensureUnionFrom(from);
    }

    fn aliasDropUnion(ctx: *anyopaque) void {
        const self: *Engine = @ptrCast(@alignCast(ctx));
        self.dropUnion();
    }

    fn aliasPrefetchWait(ctx: *anyopaque, li: u16) void {
        const self: *Engine = @ptrCast(@alignCast(ctx));
        self.prefetchWait(li);
    }

    /// Replaces pool slabs for active grouped layers `[borrow_from..)` that fit in `tail` with aliases over `tail`,
    /// preserving any already-warm slab contents and caches while keeping Metal wrappers fixed for zero-churn leasing.
    pub fn installAliasedLayers(self: *Engine, borrow_from: u16, tail: []align(io_mod.align_bytes) u8) !usize {
        var txn = AliasTransaction.Install.init(self.allocator, self.s, self.layers, .{
            .ctx = self,
            .has_union = aliasHasUnion,
            .ensure_union_from = aliasEnsureUnionFrom,
            .drop_union = aliasDropUnion,
        });
        defer txn.deinit();
        try txn.ensureUnion(@min(self.borrow_from, borrow_from));
        self.drainPendingReaders();
        _ = mlx.mlx_synchronize(self.s);
        var offset: usize = 0;
        for (self.layers, 0..) |*layer, li| {
            if (li < borrow_from or !layer.active or layer.borrowed or layer.aliased) continue;
            if (!self.plan.resident and layer.resident_map.ctx != null) continue;
            const gl = layer.grouped orelse continue;
            const need: usize = @intCast(slabs_mod.layerSlabBytes(gl));
            if (need > tail.len - offset) break;
            self.prefetchWait(@intCast(li));
            offset = try txn.stageLayer(@intCast(li), gl, tail, offset);
        }
        return txn.commit();
    }

    /// Saves cached experts, clears aliased group caches in CPU memory without freeing Metal buffers, marks them
    /// borrowed (routing wide calls to `grouped_union`), and hands the arena tail lease to the GPU.
    pub fn acquireAliasLease(self: *Engine) !void {
        if (core.arenaLeaseHeld()) return;
        self.drainPendingReaders();
        _ = mlx.mlx_synchronize(self.s);
        var txn = AliasTransaction.Lease.init(self.allocator, self.layers, self, aliasPrefetchWait);
        defer txn.deinit();
        try txn.stageLayers();
        try txn.takeAndCommit();
    }

    /// Waits for GPU passes touching the arena tail, returns the tail lease, and refills aliased layers in-place
    /// via `prepareHost` without Metal buffer allocations (safe under `closePool(.refuse)`).
    pub fn releaseAliasLease(self: *Engine) !void {
        var any_borrowed = false;
        for (self.layers) |*layer| if (layer.aliased and layer.borrowed) {
            any_borrowed = true;
            break;
        };
        if (!any_borrowed and !core.arenaLeaseHeld()) return;
        try core.arenaReturnLease();
        for (self.layers, 0..) |*layer, li| {
            if (!layer.aliased or !layer.active or !layer.borrowed) continue;
            self.prefetchWait(@intCast(li));
            layer.borrowed = false;
            errdefer layer.borrowed = true;
            if (layer.saved.len != 0) {
                const stats = layer.stats;
                defer layer.stats = stats;
                var prepared = try self.prepareHost(@intCast(li), layer.saved);
                prepared.deinit();
                self.allocator.free(layer.saved);
                layer.saved = &.{};
            }
            layer.spec_dirty = true;
        }
    }

    /// Migrates all aliased layers back onto owned pool slabs before a co-resident load grows the shared wide arena,
    /// preserving warm slab contents (when not borrowed) or refilling saved experts (when the tail lease was held)
    /// and leaving every migrated layer live (`aliased = false`, `borrowed = false`).
    /// Atomic against staging/allocation failures: if allocating owned slabs or cache banks fails, zero layers are mutated.
    pub fn unaliasToOwnedPools(self: *Engine) !void {
        var any_aliased = false;
        for (self.layers) |*layer| if (layer.aliased) {
            any_aliased = true;
            break;
        };
        if (!any_aliased) {
            if (core.arenaLeaseHeld()) try core.arenaReturnLease();
            return;
        }
        try core.arenaReturnLease();
        self.drainPendingReaders();
        _ = mlx.mlx_synchronize(self.s);

        const Entry = struct {
            layer_index: u16,
            slabs: []SlabOperand,
            bank: Ragged,
            was_borrowed: bool,
        };
        var entries: std.ArrayList(Entry) = .empty;
        var committed = false;
        defer {
            if (!committed) {
                for (entries.items) |*entry| {
                    entry.bank.deinit();
                    for (entry.slabs) |*operand| operand.destroy(self.allocator, self.s);
                    self.allocator.free(entry.slabs);
                }
            }
            entries.deinit(self.allocator);
        }

        for (self.layers, 0..) |*layer, li| {
            if (!layer.aliased) continue;
            self.prefetchWait(@intCast(li));
            const gl = layer.grouped orelse continue;
            try entries.ensureUnusedCapacity(self.allocator, 1);
            const new_slabs = try slabs_mod.createGroupedSlabs(self.allocator, gl, gl.slots[0..gl.groups.count], gl.cache_slots, self.s, null);
            errdefer {
                for (new_slabs) |*operand| operand.destroy(self.allocator, self.s);
                self.allocator.free(new_slabs);
            }
            const new_bank = try gl.makeCacheBank(self.s, new_slabs);
            entries.appendAssumeCapacity(.{
                .layer_index = @intCast(li),
                .slabs = new_slabs,
                .bank = new_bank,
                .was_borrowed = layer.borrowed,
            });
        }

        // Infallibly swap all aliased layers to their newly allocated owned pools so no reference to the arena tail remains.
        for (entries.items) |entry| {
            const layer = &self.layers[entry.layer_index];
            const gl = layer.grouped.?;
            if (!entry.was_borrowed and layer.slabs.len == quant.component_count) {
                for (layer.slabs, entry.slabs) |old, new| {
                    if (!old.present or !new.present) continue;
                    const ob = (old.slab orelse continue).bytes;
                    const nb = (new.slab orelse continue).bytes;
                    const copy_len = @min(ob.len, nb.len);
                    @memcpy(nb[0..copy_len], ob[0..copy_len]);
                }
            }
            gl.cache_ragged.deinit();
            for (layer.slabs) |*operand| operand.destroy(self.allocator, self.s);
            if (layer.slabs.len != 0) self.allocator.free(layer.slabs);
            if (layer.alias_slices.len != 0) self.allocator.free(layer.alias_slices);
            layer.alias_slices = &.{};
            layer.slabs = entry.slabs;
            gl.cache_ragged = entry.bank;
            layer.aliased = false;
            layer.borrowed = false;
            layer.spec_dirty = true;
            if (entry.was_borrowed and layer.resident_map.ctx != null) {
                _ = mlx.mlx_array_free(layer.resident_map);
                layer.resident_map = .{ .ctx = null };
            }
            if (!entry.was_borrowed and layer.saved.len != 0) {
                self.allocator.free(layer.saved);
                layer.saved = &.{};
            }
        }
        for (self.layers) |*layer| {
            if (!layer.aliased) continue;
            if (layer.alias_slices.len != 0) self.allocator.free(layer.alias_slices);
            layer.alias_slices = &.{};
            if (layer.saved.len != 0) {
                self.allocator.free(layer.saved);
                layer.saved = &.{};
            }
            if (layer.borrowed and layer.resident_map.ctx != null) {
                _ = mlx.mlx_array_free(layer.resident_map);
                layer.resident_map = .{ .ctx = null };
            }
            layer.aliased = false;
            layer.borrowed = false;
        }
        committed = true;

        // Refill layers whose tail lease was held when unaliasing began (best-effort warm restore onto live owned pools).
        for (entries.items) |entry| {
            if (!entry.was_borrowed) continue;
            const layer = &self.layers[entry.layer_index];
            var refilled = true;
            if (layer.saved.len != 0) {
                const stats = layer.stats;
                defer layer.stats = stats;
                if (self.prepareHost(entry.layer_index, layer.saved)) |prepared_val| {
                    var prepared = prepared_val;
                    prepared.deinit();
                } else |e| {
                    refilled = false;
                    log.warn("[expert-stream] layer {d} warm refill after unaliasToOwnedPools failed ({s}); experts will load on demand\n", .{ entry.layer_index, @errorName(e) });
                }
                self.allocator.free(layer.saved);
                layer.saved = &.{};
            }
            if ((self.plan.resident or self.layerAllKeptReady(entry.layer_index)) and refilled) {
                self.buildResidentMap(entry.layer_index) catch |e| {
                    log.warn("[expert-stream] layer {d} resident map rebuild after unaliasToOwnedPools failed ({s})\n", .{ entry.layer_index, @errorName(e) });
                };
            }
        }
        self.publishBorrowable();
        if (self.plan.resident) blk: {
            for (self.layers) |*other| if (other.borrowed) break :blk;
            self.drainPendingReaders();
            _ = mlx.mlx_synchronize(self.s);
            self.dropUnion();
            self.publishBorrowable();
        }
    }

    /// Tears down all aliased slabs and tail lease references before `core.arenaRelease()` unmaps the arena on unload.
    /// Leaves torn-down layers with dropped slabs and `borrowed = true`; use `unaliasToOwnedPools()` for live unaliasing.
    pub fn releaseAliasedLayers(self: *Engine) void {
        core.arenaReturnLease() catch {};
        self.drainPendingReaders();
        _ = mlx.mlx_synchronize(self.s);
        for (self.layers, 0..) |*layer, li| {
            if (!layer.aliased) continue;
            self.prefetchWait(@intCast(li));
            if (layer.grouped) |gl| _ = self.dropPool(layer, gl);
            if (layer.alias_slices.len != 0) self.allocator.free(layer.alias_slices);
            layer.alias_slices = &.{};
            if (layer.saved.len != 0) {
                self.allocator.free(layer.saved);
                layer.saved = &.{};
            }
            layer.aliased = false;
            layer.borrowed = true;
        }
    }

    /// A released layer's route: each distinct pick is read into the union workspace at its group position and the
    /// union bank serves the route.
    fn prepareBorrowed(self: *Engine, layer_index: u16, gl: *GroupedLayer, occurrences: []const u16) !Prepared {
        const layer = &self.layers[layer_index];
        const n = quant.component_count;
        if (self.grouped_union.len != n) return error.MissingExpertSlab;
        for (occurrences) |expert| if (expert >= self.geometry.experts) return error.ExpertOutOfRange;
        try self.route_scratch.begin(self.allocator, occurrences.len, self.geometry.experts);
        defer self.route_scratch.end();
        self.fill_scratch.clear();
        const position = self.route_scratch.position[0..self.geometry.experts];
        @memset(position, -1);

        var txn = FillTxn.init(self.allocator, null);
        defer txn.deinit();
        const union_set = try txn.beginSlabs(self.grouped_union, .all);

        var next: [quant.rate_group_limit]u32 = @splat(0);
        for (occurrences) |expert| {
            if (position[expert] >= 0) continue;
            const g = gl.groups.groupOf(expert);
            position[expert] = @intCast(next[g]);
            for (0..n) |ci| {
                const source = self.store.spanAt(layer_index, expert, ci);
                const dst = gl.unionRegion(&self.grouped_union[ci], g, ci, next[g]);
                try self.fill_scratch.spans.append(self.allocator, gl.fillSpan(source, dst, g, ci));
            }
            next[g] += 1;
        }
        txn.markIoStarted();
        try self.runFill(layer_index, self.fill_scratch.spans.items);
        var distinct: u64 = 0;
        for (next[0..gl.groups.count]) |count| distinct += count;

        try txn.publishAndLease(union_set);
        const remapped = try self.allocator.alloc(u16, occurrences.len);
        for (occurrences, remapped) |expert, *slot| {
            const g = gl.groups.groupOf(expert);
            slot.* = @intCast(gl.union_base[g] + @as(u32, @intCast(position[expert])));
        }

        self.fill_experts_total += distinct;
        layer.stats.unions += 1;
        layer.stats.union_members += distinct;
        layer.stats.misses += distinct;
        layer.stats.groups += 1;
        for (self.fill_scratch.spans.items) |span_value| layer.stats.fill_bytes += span_value.len;
        return .{
            .allocator = self.allocator,
            .remapped = remapped,
            .quantized = true,
            .workspace = true,
            .ragged = &gl.union_ragged,
            .held = txn.commit(),
            .defer_to = self,
        };
    }

    /// `prepareSlab` for a rate-grouped layer: each group resolves against its own pool, and one group overflowing
    /// its pool sends the whole layer through the union workspace. Ids in `remapped` are global slot ids of the
    /// layer's `Ragged` bank: pool g's slots, or its union positions, follow those of group g-1.
    fn prepareGrouped(self: *Engine, layer_index: u16, gl: *GroupedLayer, occurrences: []const u16, wide: bool) !Prepared {
        const layer = &self.layers[layer_index];
        const n = quant.component_count;
        const count: usize = gl.groups.count;
        if (layer.slabs.len != n) return error.MissingExpertSlab;

        self.age_log.clearRetainingCapacity();
        var txn = FillTxn.init(self.allocator, &self.age_log);
        defer txn.deinit();

        try self.route_scratch.begin(self.allocator, occurrences.len, self.geometry.experts);
        defer self.route_scratch.end();
        self.fill_scratch.clear();

        var resolutions: [quant.rate_group_limit]GroupResolution = undefined;
        var resolved: usize = 0;
        var use_union = false;
        while (resolved < count) {
            self.route_scratch.local.clearRetainingCapacity();
            for (occurrences) |expert| {
                if (gl.groups.groupOf(expert) == resolved) {
                    self.route_scratch.local.appendAssumeCapacity(expert - gl.groups.base[resolved]);
                }
            }
            try txn.captureUndo(&gl.caches[resolved], self.route_scratch.local.items, &self.cache_snapshots);
            resolutions[resolved] = try gl.caches[resolved].resolveInto(&self.route_scratch, self.route_scratch.local.items, false);
            use_union = use_union or resolutions[resolved].workspace;
            resolved += 1;
        }
        if ((use_union or wide) and self.geometry.union_within_cache) return error.RouteWiderThanCache;
        if (use_union and self.grouped_union.len != n) return error.MissingExpertSlab;
        if (wide) return self.prepareSplit(&txn, layer_index, gl, occurrences, resolutions[0..count]);

        var misses: u64 = 0;
        for (resolutions[0..count]) |resolution| misses += resolution.misses;

        // Defer slab fill-locks and `fill_marks` until a miss, union spill, or active fill mark requires them,
        // so steady-state 0-miss non-speculative routes skip all `PageSlab.mu` locks and `fill_marks` traffic
        // while still rejecting currently `.filling` slabs with `error.SlabFilling`.
        if (use_union or misses > 0 or fill_marks.live.load(.acquire) != 0) {
            const read_set = if (use_union) self.grouped_union else layer.slabs;
            const read_set_idx = try txn.beginSlabs(read_set, .all);
            const cache_set_idx: ?usize = if (use_union) try txn.beginSlabs(layer.slabs, .all) else null;

            var copy_clock = Clock.init();
            for (resolutions[0..count], 0..) |resolution, g| {
                for (resolution.bindings, 0..) |binding, position| {
                    if (binding.hit and use_union) {
                        const slot = binding.slot orelse return error.ExpertBindingMissing;
                        for (0..n) |ci| {
                            const dst = gl.unionRegion(&read_set[ci], g, ci, position);
                            @memcpy(dst, gl.cacheRegion(&layer.slabs[ci], g, ci, slot));
                            self.copy_bytes_total += dst.len;
                        }
                        continue;
                    }
                    if (binding.hit) continue;
                    const global = gl.groups.base[g] + binding.expert;
                    var read: ScaleRead = .{ .expert = global };
                    for (0..n) |ci| {
                        const source = self.store.spanAt(layer_index, global, ci);
                        const dst = if (use_union)
                            gl.unionRegion(&read_set[ci], g, ci, position)
                        else
                            gl.cacheRegion(&layer.slabs[ci], g, ci, binding.slot orelse return error.ExpertBindingMissing);
                        if (ci % 3 != 0) {
                            if (self.copyKeptScale(&txn, !use_union, layer_index, global, ci, dst[0..source.len])) continue;
                            read.dst[ci] = dst[0..source.len];
                        }
                        try self.fill_scratch.spans.append(self.allocator, gl.fillSpan(source, dst, g, ci));
                    }
                    if (self.kept != null and read.dst[1].len > 0) try self.fill_scratch.scale_reads.append(self.allocator, read);
                }
            }
            const copied = copy_clock.lap();
            layer.stats.copy_ns += copied;
            self.copy_ns_total += copied;
            if (!use_union and self.fill_scratch.spans.items.len > 0) txn.markIoStarted();
            try self.runFill(layer_index, self.fill_scratch.spans.items);
            try self.keepRead(layer_index, self.fill_scratch.scale_reads.items);

            if (use_union) {
                _ = copy_clock.lap();
                defer {
                    const back = copy_clock.lap();
                    layer.stats.copy_ns += back;
                    self.copy_ns_total += back;
                }
                for (resolutions[0..count], 0..) |resolution, g| {
                    for (resolution.bindings, 0..) |binding, position| {
                        if (binding.hit) continue;
                        const slot = binding.slot orelse continue;
                        txn.markIoStarted();
                        for (0..n) |ci| {
                            const dst = gl.cacheRegion(&layer.slabs[ci], g, ci, slot);
                            @memcpy(dst, gl.unionRegion(&read_set[ci], g, ci, position));
                            self.copy_bytes_total += dst.len;
                        }
                        gl.caches[g].markReady(slot);
                    }
                }
                try txn.retireSet(cache_set_idx.?);
            }

            try txn.publishAndLease(read_set_idx);
        }

        const remapped = try self.allocator.alloc(u16, occurrences.len);
        errdefer self.allocator.free(remapped);
        if (use_union) {
            const position = self.route_scratch.position[0..self.geometry.experts];
            for (resolutions[0..count], 0..) |resolution, g| {
                for (resolution.union_ids, 0..) |local, pos| {
                    position[gl.groups.base[g] + local] = @intCast(gl.union_base[g] + pos);
                }
            }
            for (occurrences, remapped) |expert, *slot| slot.* = @intCast(position[expert]);
        } else {
            for (occurrences, 0..) |expert, i| {
                const g = gl.groups.groupOf(expert);
                const local = expert - gl.groups.base[g];
                const raw = gl.caches[g].expert_to_slot[local];
                if (raw < 0) return error.ExpertBindingMissing;
                remapped[i] = @intCast(gl.slot_base[g] + @as(u32, @intCast(raw)));
            }
        }

        if (!use_union) {
            for (resolutions[0..count], 0..) |resolution, g| {
                for (resolution.bindings) |binding| {
                    if (!binding.hit) gl.caches[g].markReady(binding.slot.?);
                }
            }
        }
        self.fill_experts_total += misses;
        if (use_union) layer.stats.unions += 1;
        for (resolutions[0..count]) |resolution| {
            layer.stats.union_members += resolution.union_ids.len;
            layer.stats.hits += resolution.hits;
            layer.stats.misses += resolution.misses;
        }
        layer.stats.groups += 1;
        for (self.fill_scratch.spans.items) |span_value| layer.stats.fill_bytes += span_value.len;
        return .{
            .allocator = self.allocator,
            .remapped = remapped,
            .quantized = true,
            .workspace = use_union,
            .ragged = if (use_union) &gl.union_ragged else &gl.cache_ragged,
            .held = txn.commit(),
            .defer_to = self,
        };
    }

    /// A wide route: each group keeps its hits and admitted misses in its pool, its declined misses (a group that
    /// overflows) are read into the union workspace, and `Ragged.initSplit` serves both where they lie. Nothing is
    /// read yet: `fillStaged` reads it, `Prepared.staged` says how. The caller's `FillTxn` owns rollback on error.
    fn prepareSplit(self: *Engine, txn: *FillTxn, layer_index: u16, gl: *GroupedLayer, occurrences: []const u16, resolutions: []const GroupResolution) !Prepared {
        const layer = &self.layers[layer_index];
        const n = quant.component_count;
        var overflow: [quant.rate_group_limit]u32 = @splat(0);
        var cache_base: [quant.rate_group_limit]u32 = @splat(0);
        var spill_base: [quant.rate_group_limit]u32 = @splat(0);
        var at: u32 = 0;
        var experts: usize = 0;
        var spills = false;
        for (resolutions, 0..) |resolution, g| {
            overflow[g] = @intCast(resolution.declined);
            spills = spills or overflow[g] > 0;
        }
        for (resolutions, 0..) |_, g| {
            // Keep every spillable rate group structural when any group spills so `splitBank` always produces the same
            // pool count as `prepareDrySplit` (1 unused union slot if this chunk had 0 misses in group `g`).
            if (spills and overflow[g] == 0 and gl.groups.keptOf(g) > gl.slots[g]) overflow[g] = 1;
            cache_base[g] = at;
            spill_base[g] = at + gl.slots[g];
            at += gl.slots[g] + overflow[g];
            experts += gl.groups.experts[g];
        }
        const st = try self.allocator.create(Staged);
        st.* = .{ .layer = layer_index, .gl = gl, .groups = resolutions.len, .sets = if (spills) 2 else 1 };
        errdefer st.destroy(self.allocator);
        const sets: [2][]SlabOperand = .{ layer.slabs, self.grouped_union };
        for (sets[0..st.sets]) |set| {
            if (set.len != n) return error.MissingExpertSlab;
            _ = try txn.beginSlabs(set[0..n], .all);
        }

        std.debug.assert(self.route_scratch.in_route);
        std.debug.assert(self.route_scratch.to_slot.len >= experts);
        const to_slot = self.route_scratch.to_slot[0..experts];
        // What each stage writes in each slab, as one range: a group's pool is its own region of the slab.
        var cover: [1 + quant.rate_group_limit][2][n]?[2]usize = @splat(@splat(@splat(null)));
        for (resolutions, 0..) |resolution, g| {
            var spilled: u32 = 0;
            for (resolution.bindings) |binding| {
                const global = gl.groups.base[g] + binding.expert;
                to_slot[global] = @intCast(if (binding.slot) |slot| cache_base[g] + slot else spill_base[g] + spilled);
                if (binding.hit) continue;
                st.misses += 1;
                if (binding.slot) |slot| try st.admitted.append(self.allocator, .{ @intCast(g), slot });
                var read: ScaleRead = .{ .expert = global };
                for (0..n) |ci| {
                    const source = self.store.spanAt(layer_index, global, ci);
                    const dst = if (binding.slot) |slot| gl.cacheRegion(&layer.slabs[ci], g, ci, slot) else gl.unionRegion(&self.grouped_union[ci], g, ci, spilled);
                    if (ci % 3 != 0) {
                        if (self.copyKeptScale(txn, binding.slot != null, layer_index, global, ci, dst[0..source.len])) continue;
                        read.dst[ci] = dst[0..source.len];
                    }
                    // The scales go first: every group's GEMM prepares its rows with all of them.
                    const stage = if (ci % 3 == 0) 1 + g else 0;
                    try st.spans[stage].append(self.allocator, gl.fillSpan(source, dst, g, ci));
                    const at_dst = @intFromPtr(dst.ptr);
                    const seen = &cover[stage][if (binding.slot != null) 0 else 1][ci];
                    seen.* = if (seen.*) |r| .{ @min(r[0], at_dst), @max(r[1], at_dst + dst.len) } else .{ at_dst, at_dst + dst.len };
                }
                if (self.kept != null and read.dst[1].len > 0) try st.scale_reads.append(self.allocator, read);
                if (binding.slot == null) spilled += 1;
            }
        }

        if (self.range_marks) {
            for (0..st.stages()) |stage| {
                var needed: usize = 0;
                for (cover[stage]) |per_set| for (per_set) |range| {
                    if (range != null) needed += 1;
                };
                try st.marks[stage].ensureUnusedCapacity(self.allocator, needed);
            }
            txn.dropWholeMarks();
            for (0..st.stages()) |stage| for (cover[stage]) |per_set| for (per_set) |range| if (range) |r| {
                st.markAssumeCapacity(stage, r);
            };
        }

        st.overflow = overflow;
        // A ranged or deferred-bank route builds its bank once scales land (`stageBank`): the bank concatenates them.
        const bank: ?*Ragged = if (self.range_marks or self.defer_split_bank) null else try self.splitBank(gl, overflow[0..resolutions.len], self.s);
        errdefer if (bank) |b| {
            b.deinit();
            self.allocator.destroy(b);
        };
        const remapped = try self.allocator.alloc(u16, occurrences.len);
        for (occurrences, remapped) |expert, *slot| slot.* = to_slot[expert];

        txn.commitToStaged(st);
        if (spills) layer.stats.unions += 1;
        for (resolutions) |resolution| {
            layer.stats.union_members += resolution.union_ids.len;
            layer.stats.hits += resolution.hits;
            layer.stats.misses += resolution.misses;
        }
        layer.stats.groups += 1;
        return .{
            .allocator = self.allocator,
            .remapped = remapped,
            .quantized = true,
            .workspace = spills,
            .ragged = bank,
            .split = bank,
            .staged = st,
            .defer_to = self,
        };
    }

    fn splitBank(self: *Engine, gl: *GroupedLayer, overflow: []const u32, s: mlx.mlx_stream) !*Ragged {
        const bank = try self.allocator.create(Ragged);
        errdefer self.allocator.destroy(bank);
        bank.* = try Ragged.initSplit(s, &gl.cache_ragged, &gl.union_ragged, overflow);
        return bank;
    }

    /// `0` for a kept expert and `-inf` for a dropped one, in the router logits' `dtype`, for a router that picks by
    /// softmax and renormalizes over its picks: added to the logits, the kept picks and their weights stay the
    /// unmasked ones. Null where layer `layer` drops nothing (no drop, or a layer the list does not cover).
    pub fn dropMask(self: *Engine, layer: u16, dtype: mlx.mlx_dtype) !?mlx.mlx_array {
        const d = self.geometry.drop orelse return null;
        if (layer < d.first_layer or layer - d.first_layer >= d.rows.len) return null;
        const row = layer - d.first_layer;
        if (self.drop_masks.len == 0) {
            self.drop_masks = try self.allocator.alloc(mlx.mlx_array, d.rows.len);
            @memset(self.drop_masks, .{ .ctx = null });
        }
        if (self.drop_masks[row].ctx == null) {
            const experts = self.geometry.experts;
            var mask: [expert_usage.max_experts]f32 = undefined;
            for (mask[0..experts], 0..) |*v, e| v.* = if (d.isDropped(layer, e)) -std.math.inf(f32) else 0;
            const f = try mlx.newData(&mask, &[_]c_int{@intCast(experts)}, .float32);
            defer _ = mlx.mlx_array_free(f);
            var typed = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(typed);
            try mlx.check(mlx.mlx_astype(&typed, f, dtype, self.s));
            try mlx.check(mlx.mlx_array_eval(typed));
            self.drop_masks[row] = typed;
        }
        return self.drop_masks[row];
    }

    /// Whether `--drop-expert` left this layer's expert unloaded: it has no slot and no bytes are ever read for it.
    pub fn isDropped(self: *const Engine, layer: u16, expert: u16) bool {
        const d = self.geometry.drop orelse return false;
        return d.isDropped(layer, expert);
    }

    /// `prepareHostWide` with the fill left to `fillStaged`, which hands each rate group to the caller as its experts
    /// land: the caller can run a group's GEMMs while the next group is read.
    pub fn prepareHostStaged(self: *Engine, layer_index: u16, occurrences: []const u16) !Prepared {
        const prepared = try self.prepareWide(layer_index, occurrences);
        if (prepared.staged != null) self.staged_routes += 1;
        return prepared;
    }

    /// Reads a staged route: the scales of every miss, then each rate group's trellis in turn. `ready(ctx, g)` runs
    /// once a group's experts are all in place (those with no misses right after the scales), then the slabs are
    /// published and leased for the route.
    pub fn fillStaged(self: *Engine, p: *Prepared, ctx: *anyopaque, ready: *const fn (ctx: *anyopaque, group: usize) anyerror!void) !void {
        const st = p.staged orelse return;
        try self.stageScales(p);
        for (0..st.groups) |g| if (st.spans[1 + g].items.len == 0) try ready(ctx, g);
        for (0..st.groups) |g| {
            if (st.spans[1 + g].items.len == 0) continue;
            try self.stageGroup(p, g);
            try ready(ctx, g);
        }
        try self.stageEnd(p);
    }

    /// `prepareHostStaged` for a caller on the engine of our own, which reads the route stage by stage (`stageScales`,
    /// `stageGroup`, `stageEnd`) and encodes each group's GEMMs between them: the stages' ranges are marked, not the
    /// slabs, so a pass that binds a group whose experts have landed may commit while the next group is read.
    pub fn prepareHostStagedRanged(self: *Engine, layer_index: u16, occurrences: []const u16) !Prepared {
        self.range_marks = true;
        defer self.range_marks = false;
        return self.prepareHostStaged(layer_index, occurrences);
    }

    /// Reads stage 0 of a staged route: the scales of every miss.
    pub fn stageScales(self: *Engine, p: *Prepared) !void {
        const st = p.staged orelse return;
        if (st.done >= 1) return;
        try self.runFill(st.layer, st.spans[0].items);
        try self.keepRead(st.layer, st.scale_reads.items);
        st.scale_reads.clearRetainingCapacity();
        st.done = 1;
        st.unmark(0);
    }

    /// The bank of a ranged route, made on the engine from the slab views and the scales that have landed: its slices and
    /// reshapes are views of the engine's, its concatenation of the scales one dispatch. Once per route.
    pub fn stageBank(self: *Engine, p: *Prepared) !*const Ragged {
        return self.stageBankOn(p, mlx.engine.stream());
    }

    fn stageBankOn(self: *Engine, p: *Prepared, s: mlx.mlx_stream) !*const Ragged {
        if (p.ragged) |bank| return bank;
        const st = p.staged orelse return error.Dsv41StqLayerNotGrouped;
        const bank = try self.splitBank(st.gl, st.overflow[0..st.groups], s);
        p.ragged = bank;
        p.split = bank;
        return bank;
    }

    /// Reads rate group `g`'s trellis of a staged route.
    pub fn stageGroup(self: *Engine, p: *Prepared, g: usize) !void {
        const st = p.staged orelse return;
        if (st.spans[1 + g].items.len > 0) try self.runFill(st.layer, st.spans[1 + g].items);
        st.done = 2 + g;
        st.unmark(1 + g);
    }

    /// Every stage has landed: the admitted misses are ready, the slabs published and leased for the route.
    pub fn stageEnd(self: *Engine, p: *Prepared) !void {
        const st = p.staged orelse return;
        if (st.ended) return;
        st.done = st.stages();
        const layer = &self.layers[st.layer];
        var held: [HELD_MAX]?HeldLease = @splat(null);
        var leased: usize = 0;
        errdefer {
            slabs_mod.releaseHeld(held[0..leased]);
            st.abort(layer.slabs, self.grouped_union);
            st.ended = true;
        }
        const sets: [2][]SlabOperand = .{ layer.slabs, self.grouped_union };
        for (sets[0..st.sets], st.begun[0..st.sets]) |set, begun| for (set[0..begun]) |operand| {
            const slab = operand.slab orelse return error.MissingExpertSlab;
            _ = try slab.publish();
            held[leased] = .{ .slab = slab, .lease = try slab.lease() };
            leased += 1;
        };
        for (st.admitted.items) |pair| st.gl.caches[pair[0]].markReady(pair[1]);
        p.held = held;
        st.ended = true;
        self.fill_experts_total += st.misses;
        for (st.spans[0..st.stages()]) |list| for (list.items) |span_value| {
            layer.stats.fill_bytes += span_value.len;
        };
    }

    fn noReady(_: *anyopaque, _: usize) anyerror!void {}

    /// A wide grouped route through `prepareSplit`; any other layer as `prepareSlab` serves it.
    fn prepareWide(self: *Engine, layer_index: u16, occurrences: []const u16) !Prepared {
        if (layer_index >= self.layers.len) return error.ExpertLayerOutOfRange;
        if (!self.layers[layer_index].active) return error.ExpertLayerAbsent;
        self.prefetchWait(layer_index);
        self.drainPendingReaders();
        return self.prepareSlab(layer_index, occurrences, true);
    }

    fn prepareSlab(self: *Engine, layer_index: u16, occurrences: []const u16, wide: bool) !Prepared {
        const layer = &self.layers[layer_index];
        if (!layer.active) return error.ExpertLayerAbsent;
        for (occurrences) |expert| if (self.isDropped(layer_index, expert)) return error.ExpertDropped;
        if (layer.grouped) |grouped| {
            if (layer.borrowed) return self.prepareBorrowed(layer_index, grouped, occurrences);
            if (self.warm_cache_only and !self.plan.resident) {
                const clamped = try self.allocator.alloc(u16, occurrences.len);
                defer self.allocator.free(clamped);
                try slabs_mod.clampGroupedToReady(self.allocator, grouped, occurrences, clamped);
                return self.prepareGrouped(layer_index, grouped, clamped, wide);
            }
            return self.prepareGrouped(layer_index, grouped, occurrences, wide);
        }
        const n = self.store.componentCount();
        if (layer.slabs.len != n) return error.MissingExpertSlab;

        var clamped_buf: ?[]u16 = null;
        defer if (clamped_buf) |b| self.allocator.free(b);
        const eff_occurrences: []const u16 = if (self.warm_cache_only and !self.plan.resident) blk: {
            const b = try self.allocator.alloc(u16, occurrences.len);
            clamped_buf = b;
            try cache_mod.clampCacheToReady(self.allocator, &layer.cache, occurrences, b);
            break :blk b;
        } else occurrences;

        var txn = FillTxn.init(self.allocator, null);
        defer txn.deinit();
        try txn.captureSnapshot(&layer.cache, &self.cache_snapshots);

        try self.route_scratch.begin(self.allocator, eff_occurrences.len, self.geometry.experts);
        defer self.route_scratch.end();
        self.fill_scratch.clear();

        const resolution = try layer.cache.resolveInto(&self.route_scratch, eff_occurrences, true);
        const use_union = resolution.workspace;
        // A store with no union workspace serves routes of at most its cache's slots (`Geometry.union_within_cache`).
        if (use_union and self.geometry.union_within_cache) return error.RouteWiderThanCache;
        if (use_union and self.union_slabs.len != n) return error.MissingExpertSlab;
        const read_set = if (use_union) self.union_slabs else layer.slabs;

        const read_set_idx = try txn.beginSlabs(read_set, .present_only);
        const cache_set_idx: ?usize = if (use_union) try txn.beginSlabs(layer.slabs, .present_only) else null;

        if (use_union) for (read_set, layer.slabs) |*operand, cached| {
            operand.stride = cached.stride;
        };

        var misses: u64 = 0;
        for (resolution.bindings, 0..) |binding, position| {
            if (binding.hit and use_union) {
                const slot = binding.slot orelse return error.ExpertBindingMissing;
                for (0..n) |ci| {
                    if (!read_set[ci].present) continue;
                    @memcpy(read_set[ci].slotBytes(position), layer.slabs[ci].slotBytes(slot));
                }
                continue;
            }
            if (binding.hit) continue;
            misses += 1;
            for (0..n) |ci| {
                if (!read_set[ci].present) continue;
                const source = self.store.spanAt(layer_index, binding.expert, ci);
                const dst = if (use_union)
                    read_set[ci].slotBytes(position)
                else
                    layer.slabs[ci].slotBytes(binding.slot orelse return error.ExpertBindingMissing);
                try self.fill_scratch.spans.append(self.allocator, .{ .file = source.file, .offset = source.offset, .len = source.len, .dst = dst.ptr });
            }
        }
        if (!use_union and self.fill_scratch.spans.items.len > 0) txn.markIoStarted();
        try self.runFill(layer_index, self.fill_scratch.spans.items);

        if (use_union) {
            for (resolution.bindings, 0..) |binding, position| {
                if (binding.hit) continue;
                const slot = binding.slot orelse continue;
                txn.markIoStarted();
                for (0..n) |ci| {
                    if (!layer.slabs[ci].present) continue;
                    @memcpy(layer.slabs[ci].slotBytes(slot), read_set[ci].slotBytes(position));
                }
                layer.cache.markReady(slot);
            }
            try txn.retireSet(cache_set_idx.?);
        }

        try txn.publishAndLease(read_set_idx);

        const remapped = try self.allocator.alloc(u16, eff_occurrences.len);
        errdefer self.allocator.free(remapped);
        if (use_union) {
            @memcpy(remapped, resolution.remapped);
        } else {
            for (eff_occurrences, 0..) |expert, i| {
                const raw = layer.cache.expert_to_slot[expert];
                if (raw < 0) return error.ExpertBindingMissing;
                remapped[i] = @intCast(raw);
            }
        }

        const individual_bf16 = self.store.layout() == .bf16_individual;
        const quantized = self.store.quantized != null and !individual_bf16;
        var raws: [quant.component_count]mlx.mlx_array = @splat(.{ .ctx = null });
        var views: FusedViews = .{ .gate = .{ .ctx = null }, .up = .{ .ctx = null }, .down = .{ .ctx = null } };
        if (quantized) {
            errdefer if (use_union) for (raws) |arr| {
                if (arr.ctx != null) _ = mlx.mlx_array_free(arr);
            };
            for (0..n) |ci| {
                raws[ci] = if (use_union and read_set[ci].present)
                    try read_set[ci].viewAs(layer.slabs[ci].array, self.s)
                else
                    read_set[ci].array;
            }
        } else if (individual_bf16) {
            const axes = [_]c_int{ 0, 2, 1 };
            views.gate = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(views.gate);
            try mlx.check(mlx.mlx_transpose_axes(&views.gate, read_set[@backingInt(quant.Component.gate_w)].array, &axes, 3, self.s));
            views.up = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(views.up);
            try mlx.check(mlx.mlx_transpose_axes(&views.up, read_set[@backingInt(quant.Component.up_w)].array, &axes, 3, self.s));
            views.down = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(views.down);
            try mlx.check(mlx.mlx_transpose_axes(&views.down, read_set[@backingInt(quant.Component.down_w)].array, &axes, 3, self.s));
        } else {
            raws[0] = try read_set[0].borrow();
            errdefer _ = mlx.mlx_array_free(raws[0]);
            raws[1] = try read_set[1].borrow();
            errdefer _ = mlx.mlx_array_free(raws[1]);
            views = try self.splitViews(raws[0], raws[1], @intCast(read_set[0].count));
        }

        if (!use_union) {
            for (resolution.bindings) |binding| {
                if (binding.hit) continue;
                layer.cache.markReady(binding.slot.?);
            }
        }
        self.fill_experts_total += misses;
        layer.stats.groups += 1;
        layer.stats.union_members += resolution.union_ids.len;
        layer.stats.hits += resolution.hits;
        layer.stats.misses += resolution.misses;
        for (self.fill_scratch.spans.items) |span_value| layer.stats.fill_bytes += span_value.len;
        return .{
            .allocator = self.allocator,
            .gate = views.gate,
            .up = views.up,
            .down = views.down,
            .remapped = remapped,
            .raw_gate_up = if (quantized) .{ .ctx = null } else raws[0],
            .raw_down = if (quantized) .{ .ctx = null } else raws[1],
            .quant_raw = if (quantized) raws else @splat(.{ .ctx = null }),
            .quantized = quantized,
            .owns_quant_views = quantized and use_union,
            .workspace = resolution.workspace,
            .held = txn.commit(),
            .defer_to = self,
        };
    }
};

const expectError = @import("test_expect.zig").expectError;

fn markResolvedReady(cache: *GroupCache, resolution: *const GroupResolution) void {
    for (resolution.bindings) |binding| {
        if (binding.hit) continue;
        if (binding.slot) |slot| cache.markReady(slot);
    }
}

test "expert stream slab operand preserves direct gather output" {
    try mlx.requireGpu();
    const t = std.testing;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const gate_key = "model.language_model.layers.0.mlp.experts.gate_up_proj";
    const down_key = "model.language_model.layers.0.mlp.experts.down_proj";
    const header = try std.fmt.allocPrint(t.allocator, "{{\"{s}\":{{\"dtype\":\"BF16\",\"shape\":[2,2,2],\"data_offsets\":[0,16]}},\"{s}\":{{\"dtype\":\"BF16\",\"shape\":[2,2,1],\"data_offsets\":[16,24]}}}}", .{ gate_key, down_key });
    defer t.allocator.free(header);
    const file_bytes = try t.allocator.alloc(u8, 8 + header.len + 24);
    defer t.allocator.free(file_bytes);
    std.mem.writeInt(u64, file_bytes[0..8], header.len, .little);
    @memcpy(file_bytes[8 .. 8 + header.len], header);
    const weights = [_]u16{ 0x3f80, 0x4000, 0x4040, 0x4080, 0x4100, 0x4110, 0x4120, 0x4130, 0x40a0, 0x40c0, 0x4140, 0x4150 };
    @memcpy(file_bytes[8 + header.len ..], std.mem.sliceAsBytes(&weights));
    try tmp.dir.writeFile(io, .{ .sub_path = "experts.safetensors", .data = file_bytes });
    const index = try std.fmt.allocPrint(t.allocator, "{{\"weight_map\":{{\"{s}\":\"experts.safetensors\",\"{s}\":\"experts.safetensors\"}}}}", .{ gate_key, down_key });
    defer t.allocator.free(index);
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = index });
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path_len = try tmp.dir.realPath(io, &path_buf);
    const s = mlx.gpuStream();
    var engine = try Engine.initWithOptions(t.allocator, path_buf[0..path_len], .{ .layers = 1, .experts = 2, .hidden = 2, .intermediate = 1 }, 12, s, .{ .bounce_size = 1 << 20 });
    defer engine.deinit();
    {
        var prepared = try engine.prepareHost(0, &.{0});
        defer prepared.deinit();
        const x_data = [_]u16{ 0x3f80, 0x3f80 };
        const x = mlx.mlx_array_new_data(&x_data, &[_]c_int{ 1, 1, 1, 1, 2 }, 5, .bfloat16);
        defer _ = mlx.mlx_array_free(x);
        const ids_data = [_]u32{0};
        const ids = mlx.mlx_array_new_data(&ids_data, &[_]c_int{ 1, 1, 1 }, 3, .uint32);
        defer _ = mlx.mlx_array_free(ids);
        const no_idx = mlx.mlx_array{ .ctx = null };
        var streamed = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(streamed);
        try mlx.check(mlx.mlx_gather_mm(&streamed, x, prepared.gate, no_idx, ids, false, s));
        const direct_raw = mlx.mlx_array_new_data(std.mem.sliceAsBytes(weights[0..2]).ptr, &[_]c_int{ 1, 1, 2 }, 3, .bfloat16);
        defer _ = mlx.mlx_array_free(direct_raw);
        var direct_w = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(direct_w);
        try mlx.check(mlx.mlx_transpose_axes(&direct_w, direct_raw, &[_]c_int{ 0, 2, 1 }, 3, s));
        var direct = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(direct);
        try mlx.check(mlx.mlx_gather_mm(&direct, x, direct_w, no_idx, ids, false, s));
        try mlx.check(mlx.mlx_array_eval(streamed));
        try mlx.check(mlx.mlx_array_eval(direct));
        const direct_bytes = mlx.mlx_array_size(direct) * @sizeOf(u16);
        const streamed_bytes = mlx.mlx_array_size(streamed) * @sizeOf(u16);
        try t.expectEqual(direct_bytes, streamed_bytes);
        try t.expectEqualSlices(u8, @as([*]const u8, @ptrCast(mlx.mlx_array_data_bfloat16(direct).?))[0..direct_bytes], @as([*]const u8, @ptrCast(mlx.mlx_array_data_bfloat16(streamed).?))[0..streamed_bytes]);
    }
    var workspace = try engine.prepareHost(0, &.{ 0, 1 });
    defer workspace.deinit();
    try t.expect(workspace.workspace);
    try t.expectEqualSlices(u16, &.{ 0, 1 }, workspace.remapped);
    var workspace_gate = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(workspace_gate);
    try mlx.check(mlx.mlx_contiguous(&workspace_gate, workspace.gate, false, s));
    try mlx.check(mlx.mlx_array_eval(workspace_gate));
    try t.expectEqualSlices(u16, &.{ 0x3f80, 0x4000, 0x4100, 0x4110 }, mlx.mlx_array_data_bfloat16(workspace_gate).?[0..4]);
}

fn writeTinyExpertCheckpointLayers(allocator: std.mem.Allocator, dir: std.Io.Dir, layers: u16, experts: u16, hidden: u32, inter: u32) ![]u8 {
    const io = std.testing.io;
    if (layers == 0 or experts == 0 or hidden == 0 or inter == 0) return error.InvalidTestGeometry;
    const gate_bytes = @as(usize, experts) * 2 * @as(usize, inter) * @as(usize, hidden) * 2;
    const down_bytes = @as(usize, experts) * @as(usize, hidden) * @as(usize, inter) * 2;
    const per_layer = gate_bytes + down_bytes;

    var header: std.ArrayList(u8) = .empty;
    defer header.deinit(allocator);
    try header.append(allocator, '{');
    for (0..layers) |layer_usize| {
        if (layer_usize != 0) try header.append(allocator, ',');
        const layer = @as(u16, @intCast(layer_usize));
        const layer_offset = layer_usize * per_layer;
        const piece = try std.fmt.allocPrint(
            allocator,
            "\"model.language_model.layers.{d}.mlp.experts.gate_up_proj\":{{\"dtype\":\"BF16\",\"shape\":[{d},{d},{d}],\"data_offsets\":[{d},{d}]}},\"model.language_model.layers.{d}.mlp.experts.down_proj\":{{\"dtype\":\"BF16\",\"shape\":[{d},{d},{d}],\"data_offsets\":[{d},{d}]}}",
            .{
                layer,
                experts,
                2 * inter,
                hidden,
                layer_offset,
                layer_offset + gate_bytes,
                layer,
                experts,
                hidden,
                inter,
                layer_offset + gate_bytes,
                layer_offset + per_layer,
            },
        );
        defer allocator.free(piece);
        try header.appendSlice(allocator, piece);
    }
    try header.append(allocator, '}');

    const payload_bytes = @as(usize, layers) * per_layer;
    const file_bytes = try allocator.alloc(u8, 8 + header.items.len + payload_bytes);
    errdefer allocator.free(file_bytes);
    std.mem.writeInt(u64, file_bytes[0..8], header.items.len, .little);
    @memcpy(file_bytes[8..][0..header.items.len], header.items);
    for (file_bytes[8 + header.items.len ..], 0..) |*b, i| b.* = @intCast(i % 251);
    try dir.writeFile(io, .{ .sub_path = "experts.safetensors", .data = file_bytes });

    var index: std.ArrayList(u8) = .empty;
    defer index.deinit(allocator);
    try index.appendSlice(allocator, "{\"weight_map\":{");
    for (0..layers) |layer_usize| {
        if (layer_usize != 0) try index.append(allocator, ',');
        const layer = @as(u16, @intCast(layer_usize));
        const piece = try std.fmt.allocPrint(
            allocator,
            "\"model.language_model.layers.{d}.mlp.experts.gate_up_proj\":\"experts.safetensors\",\"model.language_model.layers.{d}.mlp.experts.down_proj\":\"experts.safetensors\"",
            .{ layer, layer },
        );
        defer allocator.free(piece);
        try index.appendSlice(allocator, piece);
    }
    try index.appendSlice(allocator, "}}");
    try dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = index.items });
    return file_bytes;
}

test "expert stream zero copy hit refills nothing and keeps the slab operand" {
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const raw = try fixtures.writeTinyExpertCheckpoint(t.allocator, tmp.dir, 4, 64, 64);
    defer t.allocator.free(raw);
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path_len = try tmp.dir.realPath(t.io, &path_buf);
    const path = path_buf[0..path_len];
    const geom = Geometry{ .layers = 1, .experts = 4, .hidden = 64, .intermediate = 64 };
    const s = mlx.gpuStream();
    var zero = try Engine.initWithOptions(t.allocator, path, geom, 2 * 24576, s, .{ .bounce_size = 1 << 20 });
    defer zero.deinit();
    try t.expectEqual(@as(u64, 0), zero.fallback_imports);
    try t.expectEqual(@as(u64, 2 * @as(u64, geom.layers) + 2), zero.slab_imports);

    var first = try zero.prepareHost(0, &.{1});
    const slot = first.remapped[0];
    try t.expect(slot < 2);
    const slab_ptr = zero.cacheSlotBytes(0, slot, .gate_up).ptr;
    first.deinit();
    try t.expectEqual(@as(u64, 1), zero.fill_experts_total);
    try t.expect(zero.slotReady(0, slot));

    var second = try zero.prepareHost(0, &.{1});
    defer second.deinit();
    try t.expectEqual(@as(u64, 1), zero.fill_experts_total);
    try t.expectEqual(slot, second.remapped[0]);
    try t.expectEqual(slab_ptr, zero.cacheSlotBytes(0, slot, .gate_up).ptr);

    const gate_span = zero.store.span(0, 1, .gate_up);
    try t.expectEqualSlices(u8, raw[@intCast(gate_span.offset)..][0..@intCast(gate_span.len)], zero.cacheSlotBytes(0, slot, .gate_up));
    const down_span = zero.store.span(0, 1, .down);
    try t.expectEqualSlices(u8, raw[@intCast(down_span.offset)..][0..@intCast(down_span.len)], zero.cacheSlotBytes(0, slot, .down));
    try t.expectEqual(@as(u64, 0), slabs_mod.slab_release_timeouts.load(.monotonic));
}

const TinyEngine = struct {
    tmp: std.testing.TmpDir,
    raw: []u8,
    engine: Engine,

    fn open(slots: u16, experts: u16) !TinyEngine {
        const t = std.testing;
        var tmp = t.tmpDir(.{});
        errdefer tmp.cleanup();
        const raw = try fixtures.writeTinyExpertCheckpoint(t.allocator, tmp.dir, experts, 64, 64);
        errdefer t.allocator.free(raw);
        var path_buf: [std.fs.max_path_bytes]u8 = undefined;
        const path_len = try tmp.dir.realPath(t.io, &path_buf);
        const geom = Geometry{ .layers = 1, .experts = experts, .hidden = 64, .intermediate = 64 };
        const engine = try Engine.initWithOptions(t.allocator, path_buf[0..path_len], geom, @as(u64, slots) * 24576, mlx.gpuStream(), .{ .io_workers = 2, .bounce_size = 1 << 20 });
        return .{ .tmp = tmp, .raw = raw, .engine = engine };
    }

    fn close(self: *TinyEngine) void {
        self.engine.deinit();
        std.testing.allocator.free(self.raw);
        self.tmp.cleanup();
    }

    fn anyReady(self: *const TinyEngine) bool {
        for (self.engine.layers[0].cache.ready) |flag| {
            if (flag) return true;
        }
        return false;
    }
};

const TinyLayersEngine = struct {
    tmp: std.testing.TmpDir,
    raw: []u8,
    engine: Engine,

    fn open(slots: u16, layers: u16, first_moe_layer: u16, experts: u16) !TinyLayersEngine {
        const t = std.testing;
        var tmp = t.tmpDir(.{});
        errdefer tmp.cleanup();
        const raw = try writeTinyExpertCheckpointLayers(t.allocator, tmp.dir, layers, experts, 64, 64);
        errdefer t.allocator.free(raw);
        var path_buf: [std.fs.max_path_bytes]u8 = undefined;
        const path_len = try tmp.dir.realPath(t.io, &path_buf);
        const geom = Geometry{
            .layers = layers,
            .experts = experts,
            .hidden = 64,
            .intermediate = 64,
            .first_moe_layer = first_moe_layer,
        };
        const requested = @as(u64, slots) * @as(u64, plan_mod.moeLayerCount(geom)) * 24576;
        const engine = try Engine.initWithOptions(t.allocator, path_buf[0..path_len], geom, requested, mlx.gpuStream(), .{ .io_workers = 2, .bounce_size = 1 << 20 });
        return .{ .tmp = tmp, .raw = raw, .engine = engine };
    }

    fn close(self: *TinyLayersEngine) void {
        self.engine.deinit();
        std.testing.allocator.free(self.raw);
        self.tmp.cleanup();
    }
};

test "expert stream warm cache floors 80 percent, including zero and one slot" {
    const t = std.testing;
    try t.expectEqual(@as(u16, 0), plan_mod.warmSlotCount(0));
    try t.expectEqual(@as(u16, 0), plan_mod.warmSlotCount(1));
    try t.expectEqual(@as(u16, 1), plan_mod.warmSlotCount(2));
    try t.expectEqual(@as(u16, 3), plan_mod.warmSlotCount(4));
    try t.expectEqual(@as(u16, 4), plan_mod.warmSlotCount(5));

    var fixture = try TinyEngine.open(1, 4);
    defer fixture.close();
    try t.expectEqual(@as(u16, 0), fixture.engine.warmSlotsPerLayer());
    try fixture.engine.warmCache();
    try t.expectEqual(@as(u64, 0), fixture.engine.fill_experts_total);
    for (fixture.engine.layers[0].cache.ready) |ready| try t.expect(!ready);
}

test "expert stream warm cache fills lowest experts in every active layer and is a hit thereafter" {
    const t = std.testing;
    var fixture = try TinyLayersEngine.open(5, 3, 1, 8);
    defer fixture.close();
    const engine = &fixture.engine;
    try t.expectEqual(@as(u16, 5), engine.plan.slots_per_layer);
    const warm_count = plan_mod.warmSlotCount(engine.plan.slots_per_layer);
    try t.expectEqual(warm_count, engine.warmSlotsPerLayer());
    try t.expectEqual(@as(u16, 4), warm_count);

    engine.layers[1].stats = .{ .groups = 71, .hits = 72, .misses = 73, .fill_bytes = 74, .host_sync_ns = 75, .fill_ns = 76, .compute_ns = 77 };
    try engine.warmCache();
    try t.expectEqual(@as(u64, 8), engine.fill_experts_total);
    try t.expectEqual(@as(usize, 0), engine.layers[0].slabs.len);
    try t.expect(!engine.layers[0].active);
    try t.expectEqual(@as(u64, 0), engine.layers[0].cache.tick);
    try t.expectEqual(@as(u64, 71), engine.layers[1].stats.groups);
    try t.expectEqual(@as(u64, 72), engine.layers[1].stats.hits);
    try t.expectEqual(@as(u64, 73), engine.layers[1].stats.misses);
    try t.expectEqual(@as(u64, 74), engine.layers[1].stats.fill_bytes);
    try t.expectEqual(@as(u64, 75), engine.layers[1].stats.host_sync_ns);
    try t.expectEqual(@as(u64, 76), engine.layers[1].stats.fill_ns);
    try t.expectEqual(@as(u64, 77), engine.layers[1].stats.compute_ns);

    for (1..3) |layer_usize| {
        const layer: u16 = @intCast(layer_usize);
        try t.expectEqual(@as(u64, warm_count), engine.layers[layer].cache.tick);
        for (0..warm_count) |expert_usize| {
            const expert: u16 = @intCast(expert_usize);
            const raw_slot = engine.layers[layer].cache.expert_to_slot[expert];
            try t.expect(raw_slot >= 0);
            const slot: u16 = @intCast(raw_slot);
            try t.expect(engine.slotReady(layer, slot));
            for ([_]Component{ .gate_up, .down }) |component| {
                const source = engine.store.span(layer, expert, component);
                const want = fixture.raw[@intCast(source.offset)..][0..@intCast(source.len)];
                try t.expectEqualSlices(u8, want, engine.cacheSlotBytes(layer, slot, component));
            }
        }
        try t.expectEqual(std.math.maxInt(u16), engine.layers[layer].cache.slot_to_expert[4]);
        try t.expect(!engine.layers[layer].cache.ready[4]);
    }

    const fills = engine.fill_experts_total;
    const fill_bytes = engine.fill_bytes_total;
    var hit = try engine.prepareHost(1, &.{ 0, 1, 2, 3 });
    hit.deinit();
    try engine.warmCache();
    try t.expectEqual(fills, engine.fill_experts_total);
    try t.expectEqual(fill_bytes, engine.fill_bytes_total);
}

test "expert stream warm cache leaves an active layer reusable after a fill error" {
    const t = std.testing;
    var fixture = try TinyLayersEngine.open(5, 3, 1, 8);
    defer fixture.close();
    const engine = &fixture.engine;
    const bad_index = (1 * @as(usize, 8) + 0) * 2 + @backingInt(Component.down);
    const good = engine.store.spans[bad_index];
    engine.store.spans[bad_index] = .{ .file = good.file, .offset = 1 << 40, .len = good.len };
    try t.expectError(error.FillSpanPastEof, engine.warmCache());
    engine.store.spans[bad_index] = good;

    try t.expectEqual(@as(u64, 0), engine.fill_experts_total);
    for (engine.layers[1].cache.ready) |ready| try t.expect(!ready);
    for (engine.layers[1].cache.expert_to_slot) |slot| try t.expectEqual(@as(i32, -1), slot);

    try engine.warmCache();
    try t.expectEqual(@as(u64, 8), engine.fill_experts_total);
}

test "expert stream a failed component fill leaves no ready slot" {
    const t = std.testing;
    var fixture = try TinyEngine.open(2, 4);
    defer fixture.close();
    const engine = &fixture.engine;

    const down_index = (0 * @as(usize, 4) + 1) * 2 + 1;
    const good = engine.store.spans[down_index];
    engine.store.spans[down_index] = .{ .file = good.file, .offset = 1 << 40, .len = good.len };
    try expectError(error.FillSpanPastEof, engine.prepareHost(0, &.{1}));
    try t.expect(!fixture.anyReady());
    try t.expectEqual(@as(i32, -1), engine.layers[0].cache.expert_to_slot[1]);

    engine.store.spans[down_index] = good;
    var recovered = try engine.prepareHost(0, &.{1});
    defer recovered.deinit();
    const slot = recovered.remapped[0];
    try t.expect(engine.slotReady(0, slot));
    try t.expectEqualSlices(u8, fixture.raw[@intCast(good.offset)..][0..@intCast(good.len)], engine.cacheSlotBytes(0, slot, .down));
}

test "expert stream a failed fill never serves the expert whose slot it took" {
    const t = std.testing;
    var fixture = try TinyEngine.open(2, 4);
    defer fixture.close();
    const engine = &fixture.engine;

    var warm = try engine.prepareHost(0, &.{ 0, 1 });
    warm.deinit();
    try t.expectEqual(@as(u64, 2), engine.fill_experts_total);
    const victim_slot: u16 = @intCast(engine.layers[0].cache.expert_to_slot[0]);
    try t.expect(engine.slotReady(0, victim_slot));

    const down_index = (0 * @as(usize, 4) + 2) * 2 + 1;
    const good = engine.store.spans[down_index];
    engine.store.spans[down_index] = .{ .file = good.file, .offset = 1 << 40, .len = good.len };
    try expectError(error.FillSpanPastEof, engine.prepareHost(0, &.{2}));
    engine.store.spans[down_index] = good;

    try t.expect(!engine.slotReady(0, victim_slot));
    try t.expectEqual(@as(i32, -1), engine.layers[0].cache.expert_to_slot[0]);

    var again = try engine.prepareHost(0, &.{0});
    defer again.deinit();
    try t.expectEqual(@as(u64, 3), engine.fill_experts_total);
    const gate_span = engine.store.span(0, 0, .gate_up);
    try t.expectEqualSlices(u8, fixture.raw[@intCast(gate_span.offset)..][0..@intCast(gate_span.len)], engine.cacheSlotBytes(0, again.remapped[0], .gate_up));
}

test "expert stream never serves a hit from a slab that is still filling" {
    const t = std.testing;
    var fixture = try TinyEngine.open(2, 4);
    defer fixture.close();
    const engine = &fixture.engine;

    var warm = try engine.prepareHost(0, &.{1});
    const slot = warm.remapped[0];
    warm.deinit();
    try t.expectEqual(@as(u64, 1), engine.fill_experts_total);

    engine.layers[0].cache.ready[slot] = false;
    var refilled = try engine.prepareHost(0, &.{1});
    try t.expectEqual(@as(u64, 2), engine.fill_experts_total);
    refilled.deinit();
    engine.drainPendingReaders();

    _ = try engine.layers[0].slabs[0].slab.?.tryBeginFill();
    try expectError(error.SlabFilling, engine.prepareHost(0, &.{2}));
    slabs_mod.abortFill(&engine.layers[0].slabs[0]);
}

test "expert stream a failure after the first lease leaves every slab reusable" {
    const t = std.testing;
    var fixture = try TinyEngine.open(2, 4);
    defer fixture.close();
    const engine = &fixture.engine;

    var failing = std.testing.FailingAllocator.init(t.allocator, .{ .fail_index = 0 });
    const real = engine.layers[0].slabs[1].slab.?.allocator;
    engine.layers[0].slabs[1].slab.?.allocator = failing.allocator();
    try expectError(error.OutOfMemory, engine.prepareHost(0, &.{1}));
    engine.layers[0].slabs[1].slab.?.allocator = real;

    var after = try engine.prepareHost(0, &.{2});
    defer after.deinit();
    const slot = after.remapped[0];
    const gate_span = engine.store.span(0, 2, .gate_up);
    try t.expectEqualSlices(u8, fixture.raw[@intCast(gate_span.offset)..][0..@intCast(gate_span.len)], engine.cacheSlotBytes(0, slot, .gate_up));
}

test "expert stream union workspace refuses reuse while the previous reader holds it" {
    const t = std.testing;
    var fixture = try TinyEngine.open(2, 4);
    defer fixture.close();
    const engine = &fixture.engine;

    var held = try engine.prepareHost(0, &.{ 0, 1, 2 });
    defer held.deinit();
    try t.expect(held.workspace);
    try expectError(error.SlabLeased, engine.prepareHost(0, &.{ 0, 1, 3 }));
}

test "expert stream a cancelled fill drains before the slab is reused" {
    const t = std.testing;
    var fixture = try TinyEngine.open(2, 4);
    defer fixture.close();
    const engine = &fixture.engine;

    const canceller = try std.Thread.spawn(.{}, struct {
        fn call(e: *Engine) void {
            e.cancelFills();
        }
    }.call, .{engine});
    const outcome = engine.prepareHost(0, &.{ 0, 1, 2 });
    canceller.join();
    if (outcome) |ok| {
        var prepared = ok;
        defer prepared.deinit();
    } else |err| {
        try t.expect(err == error.FillCancelled);
        try t.expect(!fixture.anyReady());
    }

    var after = try engine.prepareHost(0, &.{3});
    defer after.deinit();
    const slot = after.remapped[0];
    const gate_span = engine.store.span(0, 3, .gate_up);
    try t.expectEqualSlices(u8, fixture.raw[@intCast(gate_span.offset)..][0..@intCast(gate_span.len)], engine.cacheSlotBytes(0, slot, .gate_up));
}

test "expert stream prefill union copies hits and fills only the misses" {
    const t = std.testing;
    var fixture = try TinyEngine.open(4, 8);
    defer fixture.close();
    const engine = &fixture.engine;

    var warm = try engine.prepareHost(0, &.{ 0, 1, 2 });
    try t.expect(!warm.workspace);
    warm.deinit();
    try t.expectEqual(@as(u64, 3), engine.fill_experts_total);

    var chunk = try engine.prepareHost(0, &.{ 0, 1, 2, 3, 4, 4 });
    defer chunk.deinit();
    try t.expect(chunk.workspace);
    try t.expectEqual(@as(u64, 5), engine.fill_experts_total);
    try t.expectEqualSlices(u16, &.{ 0, 1, 2, 3, 4, 4 }, chunk.remapped);

    for ([_]u16{ 0, 1, 2 }) |expert| {
        const slot: u16 = @intCast(engine.layers[0].cache.expert_to_slot[expert]);
        try t.expectEqualSlices(u8, engine.cacheSlotBytes(0, slot, .gate_up), engine.unionSlotBytes(expert, .gate_up));
        try t.expectEqualSlices(u8, engine.cacheSlotBytes(0, slot, .down), engine.unionSlotBytes(expert, .down));
    }
    for ([_]u16{ 3, 4 }) |expert| {
        const source = engine.store.span(0, expert, .gate_up);
        try t.expectEqualSlices(u8, fixture.raw[@intCast(source.offset)..][0..@intCast(source.len)], engine.unionSlotBytes(expert, .gate_up));
    }

    try t.expect(engine.layers[0].cache.expert_to_slot[4] >= 0);
    try t.expectEqual(@as(i32, -1), engine.layers[0].cache.expert_to_slot[3]);
    const admitted: u16 = @intCast(engine.layers[0].cache.expert_to_slot[4]);
    try t.expect(engine.slotReady(0, admitted));
    try t.expectEqualSlices(u8, engine.unionSlotBytes(4, .gate_up), engine.cacheSlotBytes(0, admitted, .gate_up));
}

fn bf16Of(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

test "expert stream bf16 kernels read the imported slab operand" {
    try mlx.requireGpu();
    const t = std.testing;
    var fixture = try TinyEngine.open(2, 4);
    defer fixture.close();
    const engine = &fixture.engine;
    const s = engine.s;

    var prepared = try engine.prepareHost(0, &.{ 1, 2, 2, 1 });
    defer prepared.deinit();
    try t.expect(!prepared.workspace);

    var x_bits: [128]u16 = undefined;
    for (&x_bits, 0..) |*v, i| v.* = 0x3f00 +% @as(u16, @intCast(i % 97));
    const x2 = mlx.mlx_array_new_data(&x_bits, &[_]c_int{ 2, 64 }, 2, .bfloat16);
    defer _ = mlx.mlx_array_free(x2);
    const x5 = mlx.mlx_array_new_data(&x_bits, &[_]c_int{ 1, 2, 1, 1, 64 }, 5, .bfloat16);
    defer _ = mlx.mlx_array_free(x5);
    var ids: [4]i32 = undefined;
    for (prepared.remapped, 0..) |slot, i| ids[i] = slot;
    const slots2 = mlx.mlx_array_new_data(&ids, &[_]c_int{ 2, 2 }, 2, .int32);
    defer _ = mlx.mlx_array_free(slots2);
    const ids3 = mlx.mlx_array_new_data(&ids, &[_]c_int{ 1, 2, 2 }, 3, .int32);
    defer _ = mlx.mlx_array_free(ids3);
    const weights: [4]f32 = .{ 0.75, 0.25, 0.4, 0.6 };
    const w2 = mlx.mlx_array_new_data(&weights, &[_]c_int{ 2, 2 }, 2, .float32);
    defer _ = mlx.mlx_array_free(w2);

    const h = try kernels.gateUpSwiglu(s, x2, prepared.raw_gate_up, slots2);
    defer _ = mlx.mlx_array_free(h);
    const y = try kernels.downReduce(s, h, prepared.raw_down, slots2, w2);
    defer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_array_eval(y));

    const no_idx = mlx.mlx_array{ .ctx = null };
    var gate = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gate);
    try mlx.check(mlx.mlx_gather_mm(&gate, x5, prepared.gate, no_idx, ids3, false, s));
    var up = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(up);
    try mlx.check(mlx.mlx_gather_mm(&up, x5, prepared.up, no_idx, ids3, false, s));
    var act = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(act);
    try mlx.check(mlx.mlx_sigmoid(&act, gate, s));
    var silu = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(silu);
    try mlx.check(mlx.mlx_multiply(&silu, act, gate, s));
    var hidden_ref = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(hidden_ref);
    try mlx.check(mlx.mlx_multiply(&hidden_ref, silu, up, s));
    var down_ref = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(down_ref);
    try mlx.check(mlx.mlx_gather_mm(&down_ref, hidden_ref, prepared.down, no_idx, ids3, false, s));
    var squeezed = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(squeezed);
    try mlx.check(mlx.mlx_squeeze(&squeezed, down_ref, s));
    const wexp = mlx.mlx_array_new_data(&weights, &[_]c_int{ 2, 2, 1 }, 3, .float32);
    defer _ = mlx.mlx_array_free(wexp);
    var weighted = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(weighted);
    try mlx.check(mlx.mlx_multiply(&weighted, squeezed, wexp, s));
    var reference = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(reference);
    try mlx.check(mlx.mlx_sum_axis(&reference, weighted, -2, false, s));
    try mlx.check(mlx.mlx_array_eval(reference));

    const got = mlx.mlx_array_data_bfloat16(y) orelse return error.KernelOutputUnreadable;
    var ref_f32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ref_f32);
    try mlx.check(mlx.mlx_astype(&ref_f32, reference, .float32, s));
    try mlx.check(mlx.mlx_array_eval(ref_f32));
    const want = mlx.mlx_array_data_float32(ref_f32) orelse return error.KernelOutputUnreadable;
    var num: f64 = 0;
    var den: f64 = 0;
    for (0..128) |i| {
        const diff = @as(f64, bf16Of(got[i])) - @as(f64, want[i]);
        num += diff * diff;
        den += @as(f64, want[i]) * @as(f64, want[i]);
    }
    try t.expect(den > 0);
    const rel = @sqrt(num / den);
    try t.expect(rel < 0.01);
}

test "expert stream route detail buckets by attention class and probes off the print cadence" {
    const t = std.testing;
    var fixture = try TinyEngine.open(2, 4);
    defer fixture.close();
    const engine = &fixture.engine;

    engine.beginForward();
    try t.expect(engine.routeProbeActive());
    engine.noteRoute(0, false, .{ .build_ns = 1, .x_wait_ns = 2, .ids_wait_ns = 3, .read_ns = 4 });
    engine.noteRoute(0, true, .{ .build_ns = 10, .x_wait_ns = 20, .ids_wait_ns = 30, .read_ns = 40 });
    engine.finishForward(1);
    const first = engine.breakdown();
    try t.expectEqual(@as(u32, 1), first.route_linear.layers);
    try t.expectEqual(@as(u64, 3), first.route_linear.ids_wait_ns);
    try t.expectEqual(@as(u64, 2), first.route_linear.x_wait_ns);
    try t.expectEqual(@as(u32, 1), first.route_full.layers);
    try t.expectEqual(@as(u64, 30), first.route_full.ids_wait_ns);
    try t.expectEqual(@as(u64, 110), first.route_ns);
    try t.expect(first.probe);

    engine.beginForward();
    engine.noteRoute(0, false, .{ .ids_wait_ns = 7 });
    engine.finishForward(1);
    const second = engine.breakdown();
    try t.expectEqual(@as(u64, 7), second.route_linear.ids_wait_ns);
    try t.expectEqual(@as(u32, 0), second.route_full.layers);

    engine.forward_count = BREAKDOWN_EVERY - 1;
    try t.expect(!engine.routeProbeActive());
    engine.forward_count = BREAKDOWN_EVERY + BREAKDOWN_EVERY / 2 - 1;
    try t.expect(engine.routeProbeActive());
}

test "expert stream: every forward and the engine's cache reach the process counters" {
    const t = std.testing;
    const before = expert_stats.process.snapshot();
    var fixture = try TinyEngine.open(2, 4);
    errdefer fixture.close();
    const engine = &fixture.engine;
    const open = expert_stats.process.snapshot();
    try t.expectEqual(before.engines + 1, open.engines);
    try t.expectEqual(before.cache_bytes + engine.plan.cache_bytes, open.cache_bytes);

    engine.beginForward();
    var cold = try engine.prepareHost(0, &.{ 0, 2 });
    cold.deinit();
    engine.finishForward(1);
    const after_cold = expert_stats.process.snapshot();
    try t.expectEqual(open.forwards + 1, after_cold.forwards);
    try t.expectEqual(open.routes + 2, after_cold.routes);
    try t.expectEqual(open.hits, after_cold.hits);
    try t.expect(after_cold.fill_bytes > open.fill_bytes);
    try t.expect(after_cold.ssd_read_bytes - open.ssd_read_bytes >= after_cold.fill_bytes - open.fill_bytes);

    engine.beginForward();
    var warm = try engine.prepareHost(0, &.{ 0, 2 });
    warm.deinit();
    engine.finishForward(1);
    const after_warm = expert_stats.process.snapshot();
    try t.expectEqual(after_cold.routes + 2, after_warm.routes);
    try t.expectEqual(after_cold.hits + 2, after_warm.hits);
    try t.expectEqual(after_cold.fill_bytes, after_warm.fill_bytes);

    fixture.close();
    const closed = expert_stats.process.snapshot();
    try t.expectEqual(before.engines, closed.engines);
    try t.expectEqual(before.cache_bytes, closed.cache_bytes);
}

test "expert stream a streamed reader holds its slab lease until the next route readback" {
    const t = std.testing;
    var fixture = try TinyEngine.open(2, 4);
    defer fixture.close();
    const engine = &fixture.engine;
    const slab = engine.layers[0].slabs[0].slab.?;

    var first = try engine.prepareHost(0, &.{1});
    first.deinit();
    try t.expectEqual(@as(usize, 2), engine.pendingReaders());
    try t.expectEqual(@as(usize, 1), slab.readerCount());
    try t.expectError(error.SlabLeased, slab.tryBeginFill());

    var second = try engine.prepareHost(0, &.{2});
    try t.expectEqual(@as(usize, 0), engine.pendingReaders());
    try t.expectEqual(@as(usize, 1), slab.readerCount());
    second.deinit();
    try t.expectEqual(@as(usize, 2), engine.pendingReaders());
    engine.drainPendingReaders();
    try t.expectEqual(@as(usize, 0), engine.pendingReaders());
    try t.expectEqual(@as(usize, 0), slab.readerCount());
}

test "expert stream original MiMo source warms exact MXFP4 bytes" {
    const t = std.testing;
    try mlx.requireGpu();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const raw = try quant.writeTinyMxfp4IndividualCheckpoint(t.allocator, tmp.dir, 2, 32, 32);
    defer t.allocator.free(raw);
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const n = try tmp.dir.realPath(t.io, &path_buf);
    const geometry = Geometry{ .layers = 2, .experts = 2, .hidden = 32, .intermediate = 32, .first_moe_layer = 1 };
    const per_expert = try plan_mod.mxfp4ExpertBytes(32, 32);
    var engine = try Engine.initWithOptions(t.allocator, path_buf[0..n], geometry, 2 * per_expert, mlx.gpuStream(), .{
        .io_workers = 1,
        .bounce_size = 1 << 20,
        .layout = .mxfp4_individual,
    });
    defer engine.deinit();
    try engine.warmCache();
    try t.expectEqual(@as(u64, 1), engine.fill_experts_total);
    try t.expectEqual(@as(u64, 12), engine.slab_imports);
    try t.expectEqual(@as(usize, 0), engine.layers[0].slabs.len);
    var prepared = try engine.prepareHost(1, &.{0});
    defer prepared.deinit();
    try t.expectEqual(@as(u64, 1), engine.fill_experts_total);
    for (0..quant.component_count) |ci| {
        if (!engine.store.componentPresent(ci)) continue;
        const source = engine.store.spanAt(1, 0, ci);
        try t.expectEqualSlices(u8, raw[@intCast(source.offset)..][0..@intCast(source.len)], engine.cacheSlotBytesAt(1, prepared.remapped[0], ci));
    }
}

test "expert stream MXFP4 keeps nine component ids but imports and leases only six" {
    const t = std.testing;
    try mlx.requireGpu();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const raw = try fixtures.writeTinyMxfp4Checkpoint(t.allocator, tmp.dir, 2, 32, 32);
    defer t.allocator.free(raw);

    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path_len = try tmp.dir.realPath(t.io, &path_buf);
    const geometry = Geometry{
        .layers = 2,
        .experts = 2,
        .hidden = 32,
        .intermediate = 32,
        .first_moe_layer = 1,
    };
    const per_expert = try plan_mod.expertBytesFor(t.allocator, path_buf[0..path_len], geometry, .mxfp4_split);
    var engine = try Engine.initWithOptions(t.allocator, path_buf[0..path_len], geometry, 2 * per_expert, mlx.gpuStream(), .{
        .io_workers = 1,
        .bounce_size = 1 << 20,
        .layout = .mxfp4_split,
    });
    defer engine.deinit();

    try t.expectEqual(@as(u64, 12), engine.slab_imports);
    try t.expectEqual(@as(usize, 0), engine.layers[0].slabs.len);
    try t.expectEqual(@as(usize, quant.component_count), engine.layers[1].slabs.len);
    try expectError(error.ExpertLayerAbsent, engine.prepareHost(0, &.{1}));

    try engine.warmCache();
    try t.expectEqual(@as(u64, 1), engine.fill_experts_total);
    try t.expect(engine.slotReady(1, 0));
    try t.expect(!engine.slotReady(1, 1));
    var warm_hit = try engine.prepareHost(1, &.{0});
    warm_hit.deinit();
    try t.expectEqual(@as(u64, 1), engine.fill_experts_total);
    for (0..quant.component_count) |ci| {
        if (!engine.store.componentPresent(ci)) continue;
        const source = engine.store.spanAt(1, 0, ci);
        try t.expectEqualSlices(u8, raw[@intCast(source.offset)..][0..@intCast(source.len)], engine.cacheSlotBytesAt(1, 0, ci));
    }

    var prepared = try engine.prepareHost(1, &.{1});
    const slot = prepared.remapped[0];
    try t.expect(prepared.quantized);
    for (0..quant.component_count) |ci| {
        const c: quant.Component = @fromBackingInt(@intCast(ci));
        const operand = prepared.quantOperand(c);
        if (quant.partOf(c) == .biases) {
            try t.expect(operand.ctx == null);
            try t.expect(!engine.layers[1].slabs[ci].present);
        } else {
            try t.expect(operand.ctx != null);
            try t.expect(engine.layers[1].slabs[ci].present);
        }
    }
    prepared.deinit();
    try t.expectEqual(@as(usize, 6), engine.pendingReaders());
    engine.drainPendingReaders();
    for (0..quant.component_count) |ci| {
        if (!engine.store.componentPresent(ci)) continue;
        const source = engine.store.spanAt(1, 1, ci);
        try t.expectEqualSlices(
            u8,
            raw[@intCast(source.offset)..][0..@intCast(source.len)],
            engine.cacheSlotBytesAt(1, slot, ci),
        );
    }
}

test "expert stream quantized slabs alias the nine pack tensors and remap ids" {
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var pack = try fixtures.writeTinyQuantCheckpoint(t.allocator, tmp.dir, 0x51ab, 4, 64, 64, 32, .{ 4, 8, 4 });
    defer pack.deinit();
    const raw = pack.file;
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path_len = try tmp.dir.realPath(t.io, &path_buf);
    const path = path_buf[0..path_len];
    const geom = Geometry{ .layers = 1, .experts = 4, .hidden = 64, .intermediate = 64 };
    const s = mlx.gpuStream();

    const per_expert = try plan_mod.expertBytesFor(t.allocator, path, geom, .quantized_split);
    try t.expectEqual(@as(u64, 2 * (64 * 8 * 4 + 2 * 64 * 2 * 2) + (64 * 16 * 4 + 2 * 64 * 2 * 2)), per_expert);

    var engine = try Engine.initWithOptions(t.allocator, path, geom, 2 * per_expert, s, .{
        .bounce_size = 1 << 20,
        .layout = .quantized_split,
    });
    defer engine.deinit();
    try t.expectEqual(@as(u64, 0), engine.fallback_imports);
    try t.expectEqual(@as(u64, quant.component_count * (@as(usize, geom.layers) + 1)), engine.slab_imports);

    var prepared = try engine.prepareHost(0, &.{ 0, 2 });
    try t.expect(prepared.quantized);
    try t.expect(prepared.gate.ctx == null);
    try t.expectEqual(@as(u64, 2), engine.fill_experts_total);
    for (0..quant.component_count) |ci| {
        const operand = prepared.quantOperand(@fromBackingInt(@intCast(ci)));
        try t.expect(operand.ctx != null);
        const shape = mlx.getShape(operand);
        try t.expectEqual(@as(usize, 3), shape.len);
        try t.expectEqual(@as(c_int, 2), shape[0]);
        const spec = engine.store.slabSpec(ci);
        try t.expectEqual(@as(c_int, @intCast(spec.rows)), shape[1]);
        try t.expectEqual(@as(c_int, @intCast(spec.cols)), shape[2]);
        try t.expectEqual(spec.dtype, mlx.mlx_array_dtype(operand));
    }
    for ([_]u16{ 0, 2 }, 0..) |expert, i| {
        const slot = prepared.remapped[i];
        for (0..quant.component_count) |ci| {
            const source = engine.store.spanAt(0, expert, ci);
            try t.expectEqualSlices(
                u8,
                raw[@intCast(source.offset)..][0..@intCast(source.len)],
                engine.cacheSlotBytesAt(0, slot, ci),
            );
        }
    }

    var handles: [quant.component_count]?*anyopaque = undefined;
    for (&handles, 0..) |*handle, ci| handle.* = prepared.quantOperand(@fromBackingInt(@intCast(ci))).ctx;
    prepared.deinit();
    try t.expectEqual(quant.component_count, engine.pendingReaders());
    engine.beginForward();
    var again = try engine.prepareHost(0, &.{ 0, 2 });
    defer again.deinit();
    try t.expectEqual(@as(u64, 2), engine.fill_experts_total);
    for (handles, 0..) |handle, ci| try t.expectEqual(handle, again.quantOperand(@fromBackingInt(@intCast(ci))).ctx);
}

fn writeMimoExl3StreamFixture(dir: std.Io.Dir) !void {
    const a = std.testing.allocator;
    var header: std.ArrayList(u8) = .empty;
    defer header.deinit(a);
    var index: std.ArrayList(u8) = .empty;
    defer index.deinit(a);
    try header.append(a, '{');
    try index.appendSlice(a, "{\"weight_map\":{");
    var offset: usize = 0;
    for (1..3) |layer| {
        for (0..9) |ci| {
            const c: quant.Component = @fromBackingInt(@intCast(ci));
            const weight = ci % 3 == 0;
            const n: usize = if (layer == 1) 36 else 64;
            const bytes: usize = 4 * (if (weight) 8 * 8 * n * 2 else 128 * 2);
            const key = try std.fmt.allocPrint(a, "model.layers.{d}.mlp.switch_mlp.{s}_proj.{s}", .{ layer, @tagName(quant.projectionOf(c)), if (weight) "trellis" else if (ci % 3 == 1) "suh" else "svh" });
            defer a.free(key);
            const shape = if (weight) try std.fmt.allocPrint(a, "4,8,8,{d}", .{n}) else try a.dupe(u8, "4,128");
            defer a.free(shape);
            const sep = if (offset == 0) "" else ",";
            const item = try std.fmt.allocPrint(a, "{s}\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[{s}],\"data_offsets\":[{d},{d}]}}", .{ sep, key, if (weight) "U16" else "F16", shape, offset, offset + bytes });
            defer a.free(item);
            try header.appendSlice(a, item);
            const entry = try std.fmt.allocPrint(a, "{s}\"{s}\":\"experts.safetensors\"", .{ sep, key });
            defer a.free(entry);
            try index.appendSlice(a, entry);
            offset += bytes;
        }
    }
    try header.append(a, '}');
    try index.appendSlice(a, "}}");
    const file = try a.alloc(u8, 8 + header.items.len + offset);
    defer a.free(file);
    std.mem.writeInt(u64, file[0..8], header.items.len, .little);
    @memcpy(file[8..][0..header.items.len], header.items);
    for (file[8 + header.items.len ..], 0..) |*byte, i| byte.* = @truncate(i *% 13 +% i / 251);
    try dir.writeFile(std.testing.io, .{ .sub_path = "experts.safetensors", .data = file });
    try dir.writeFile(std.testing.io, .{ .sub_path = "model.safetensors.index.json", .data = index.items });
}

fn checkMimoExl3Streaming(model_type: []const u8, runtime: bool) !void {
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try writeMimoExl3StreamFixture(tmp.dir);
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const len = try tmp.dir.realPath(t.io, &buf);
    const path = buf[0..len];
    const geometry: Geometry = .{ .layers = 3, .experts = 4, .hidden = 128, .intermediate = 128, .first_moe_layer = 1, .exl3_n = 64 };
    try t.expectEqual(quant.Layout.exl3_k4, try quant.streamingLayoutOfDir(t.allocator, t.io, model_type, path, 3, 1));
    const per = try plan_mod.expertBytesFor(t.allocator, path, geometry, .exl3_k4);
    try t.expectEqual(try plan_mod.exl3ExpertBytes(geometry), per);
    const fixed = (1 << 20) + 4 * per + 2 * per + plan_mod.BOUNCE_BYTES;
    const ledger = try plan_mod.budgetLedger(fixed + 4 * per, 1 << 20, 0, 0, plan_mod.moeLayerCount(geometry), 4, 2, per, plan_mod.BOUNCE_BYTES, .{});
    try t.expectEqual(@as(u16, 2), ledger.slots_per_layer);
    try t.expectEqual(fixed + ledger.cache_bytes, ledger.budget_bytes);
    var store = try ExpertStore.openLayout(t.allocator, path, geometry, .exl3_k4);
    defer store.deinit();
    try t.expect(!store.hasExpertLayer(0));
    const source_file = try tmp.dir.readFileAlloc(t.io, "experts.safetensors", t.allocator, .limited(1 << 20));
    defer t.allocator.free(source_file);
    for (1..3) |layer| {
        var cache = try GroupCache.init(t.allocator, 2, 4);
        defer cache.deinit();
        const routes = [_]u16{ 3, 0, 3, 2, 1 };
        var resolved = try cache.resolve(t.allocator, &routes);
        defer resolved.deinit(t.allocator);
        for (routes, resolved.remapped) |expert, slot| try t.expectEqual(expert, resolved.union_ids[slot]);
        for (0..9) |ci| {
            const spec = store.slabSpecAt(@intCast(layer), ci);
            if (ci % 3 == 0) try t.expectEqual(@as(u32, if (layer == 1) 36 else 64), spec.packed_n);
            for (0..4) |expert| {
                const span_value = store.spanAt(@intCast(layer), @intCast(expert), ci);
                try t.expectEqual(spec.slot_bytes, span_value.len);
                const bytes = try t.allocator.alloc(u8, @intCast(span_value.len));
                defer t.allocator.free(bytes);
                try io_mod.readExact(store.fdAt(span_value.file), bytes, span_value.offset);
                try t.expectEqualSlices(u8, source_file[@intCast(span_value.offset)..][0..bytes.len], bytes);
            }
        }
    }
    if (!runtime) return;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var engine = try Engine.initWithOptions(t.allocator, path, geometry, ledger.cache_bytes, s, .{ .layout = .exl3_k4, .bounce_size = 1 << 20 });
    defer engine.deinit();
    try t.expect(!engine.layers[0].active);
    try t.expectEqual(@as(usize, 0), engine.layers[0].slabs.len);
    try t.expectEqual(@as(u64, 0), engine.fallback_imports);
    try expectError(error.ExpertLayerAbsent, engine.prepareHost(0, &.{0}));
    try engine.warmCache();
    for ([_]u16{ 1, 2 }) |layer| {
        const before = engine.fill_bytes_total;
        var warm = try engine.prepareHost(layer, &.{0});
        warm.deinit();
        try t.expectEqual(before, engine.fill_bytes_total);
    }
    for ([_]u16{ 1, 2, 1 }) |layer| {
        for ([_][]const u16{ &.{ 3, 0, 3 }, &.{ 0, 2, 3, 1, 2 } }) |routes| {
            var prepared = try engine.prepareHost(layer, routes);
            defer prepared.deinit();
            try t.expectEqual(routes.len > 3, prepared.workspace);
            for (0..9) |ci| {
                const arr = prepared.quantOperand(@fromBackingInt(@intCast(ci)));
                const shape = mlx.getShape(arr);
                if (ci % 3 == 0) try t.expectEqual(@as(c_int, if (layer == 1) 36 else 64), shape[3]);
                try mlx.check(mlx.mlx_array_eval(arr));
                const data: [*]const u8 = if (ci % 3 == 0) @ptrCast(mlx.mlx_array_data_uint16(arr).?) else @ptrCast(mlx.mlx_array_data_float16(arr).?);
                for (routes, prepared.remapped) |expert, slot| {
                    const source = engine.store.spanAt(layer, expert, ci);
                    const bytes = try t.allocator.alloc(u8, @intCast(source.len));
                    defer t.allocator.free(bytes);
                    try io_mod.readExact(engine.store.fdAt(source.file), bytes, source.offset);
                    const actual = if (prepared.workspace) engine.unionSlotBytesAt(slot, ci) else engine.cacheSlotBytesAt(layer, slot, ci);
                    try t.expectEqualSlices(u8, bytes, actual);
                    try t.expectEqualSlices(u8, bytes, data[@as(usize, slot) * bytes.len ..][0..bytes.len]);
                }
            }
        }
    }
    var allocated: u64 = 0;
    for (engine.layers) |layer| for (layer.slabs) |slab| {
        allocated += slab.slab.?.bytes.len;
    };
    for (engine.union_slabs) |slab| allocated += slab.slab.?.bytes.len;
    try t.expect(allocated <= ledger.cache_bytes + ledger.workspace_bytes + ledger.selected_bytes + ledger.bounce_bytes - 4 * (1 << 20));
}

test "MiMo EXL3 streaming CPU geometry ledger and slab ids cross the dense prefix" {
    try test_note.needArchs(&.{"mimo2"});
    try checkMimoExl3Streaming("mimo_v2", false);
}

test "MiMo EXL3 streaming imported slabs warm and reuse different layer rates" {
    try test_note.needArchs(&.{"mimo2"});
    try checkMimoExl3Streaming("mimo_v2", true);
}

fn expectCacheIs(want: *const CacheSnapshot, cache: *const GroupCache) !void {
    const t = std.testing;
    try t.expectEqualSlices(i32, want.expert_to_slot, cache.expert_to_slot);
    try t.expectEqualSlices(u16, want.slot_to_expert, cache.slot_to_expert);
    try t.expectEqualSlices(u64, want.ages, cache.ages);
    try t.expectEqualSlices(bool, want.ready, cache.ready);
    try t.expectEqual(want.tick, cache.tick);
}

fn writeGroupedExl3Fixture(dir: std.Io.Dir) !void {
    try writeGroupedExl3FixtureWith(dir, 2);
}

fn writeGroupedExl3FixtureWith(dir: std.Io.Dir, experts_per_group: usize) !void {
    const a = std.testing.allocator;
    var header: std.ArrayList(u8) = .empty;
    defer header.deinit(a);
    var index: std.ArrayList(u8) = .empty;
    defer index.deinit(a);
    try header.append(a, '{');
    try index.appendSlice(a, "{\"weight_map\":{");
    var offset: usize = 0;
    // 2 active layers (layers 1..2), 2 rate groups per layer (group 0: n=32, group 1: n=48).
    const group_n = [_]usize{ 32, 48 };
    for (1..3) |layer| {
        for (0..2) |g| {
            for (0..9) |ci| {
                const c: quant.Component = @fromBackingInt(@intCast(ci));
                const weight = ci % 3 == 0;
                const n = group_n[g];
                const bytes: usize = experts_per_group * (if (weight) 8 * 8 * n * 2 else 128 * 2);
                const key = try std.fmt.allocPrint(a, "model.layers.{d}.mlp.switch_mlp.{s}_proj.g{d}.{s}", .{
                    layer,
                    @tagName(quant.projectionOf(c)),
                    g,
                    if (weight) "trellis" else if (ci % 3 == 1) "suh" else "svh",
                });
                defer a.free(key);
                const shape = if (weight)
                    try std.fmt.allocPrint(a, "{d},8,8,{d}", .{ experts_per_group, n })
                else
                    try std.fmt.allocPrint(a, "{d},128", .{experts_per_group});
                defer a.free(shape);
                const sep = if (offset == 0) "" else ",";
                const item = try std.fmt.allocPrint(a, "{s}\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[{s}],\"data_offsets\":[{d},{d}]}}", .{
                    sep,
                    key,
                    if (weight) "U16" else "F16",
                    shape,
                    offset,
                    offset + bytes,
                });
                defer a.free(item);
                try header.appendSlice(a, item);
                const entry = try std.fmt.allocPrint(a, "{s}\"{s}\":\"grouped.safetensors\"", .{ sep, key });
                defer a.free(entry);
                try index.appendSlice(a, entry);
                offset += bytes;
            }
        }
    }
    try header.append(a, '}');
    try index.appendSlice(a, "}}");
    const file = try a.alloc(u8, 8 + header.items.len + offset);
    defer a.free(file);
    std.mem.writeInt(u64, file[0..8], header.items.len, .little);
    @memcpy(file[8..][0..header.items.len], header.items);
    for (file[8 + header.items.len ..], 0..) |*byte, i| byte.* = @truncate((i *% 37) +% (i / 19) +% 7);
    try dir.writeFile(std.testing.io, .{ .sub_path = "grouped.safetensors", .data = file });
    try dir.writeFile(std.testing.io, .{ .sub_path = "model.safetensors.index.json", .data = index.items });
}

test "expert stream bulkFillGrouped: resident and async warm fill byte-identical grouped slabs with zero bounce" {
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try writeGroupedExl3Fixture(tmp.dir);
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = buf[0..try tmp.dir.realPath(t.io, &buf)];
    const source_file = try tmp.dir.readFileAlloc(t.io, "grouped.safetensors", t.allocator, .limited(1 << 20));
    defer t.allocator.free(source_file);

    const geometry: Geometry = .{ .layers = 3, .experts = 4, .hidden = 128, .intermediate = 128, .first_moe_layer = 1, .exl3_n = 48 };
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);

    // 1. Deferred async resident load via bulkFillGrouped.
    var eng = try Engine.initWithOptions(t.allocator, path, geometry, 64 << 20, s, .{ .layout = .exl3_k4, .defer_resident_load = true });
    defer eng.deinit();
    try t.expect(eng.plan.resident);
    try t.expect(eng.canBulkFillGrouped());
    try t.expect(!eng.allResident());
    try eng.startAsyncResidentLoad();
    try eng.awaitAsyncResidentLoad();
    try t.expect(eng.allResident());
    try t.expectEqual(@as(u64, 0), eng.fillStats().bytes_bounced);
    for ([_]u16{ 1, 2 }) |li| {
        const layer = &eng.layers[li];
        const gl = layer.grouped.?;
        for (0..4) |e| {
            const g = gl.groups.groupOf(@intCast(e));
            const local = gl.caches[g].expert_to_slot[e - gl.groups.base[g]];
            try t.expect(local >= 0 and gl.caches[g].ready[@intCast(local)]);
            for (0..quant.component_count) |ci| {
                const span = eng.store.spanAt(li, @intCast(e), ci);
                const got = gl.cacheRegion(&layer.slabs[ci], g, ci, @intCast(local));
                const want = source_file[@intCast(span.offset)..][0..@intCast(span.len)];
                try t.expectEqualSlices(u8, want, got);
            }
        }
    }

    // 2. Async warmCache on a streamed budget with keepScales enabled.
    const streamed_budget = eng.plan.cache_bytes / 2;
    var streamed = try Engine.initWithOptions(t.allocator, path, geometry, streamed_budget, s, .{ .layout = .exl3_k4 });
    defer streamed.deinit();
    try t.expect(!streamed.plan.resident);
    try streamed.keepScales();
    try streamed.startAsyncWarmCache();
    try streamed.warmCache();
    try t.expect(streamed.fill_experts_total > 0);
    try t.expect(streamed.kept.?.read > 0);
    try t.expectEqual(@as(u64, 0), streamed.fillStats().bytes_bounced);
}

test "expert stream: a streamed warm preloads every routed expert's kept scales, a resident pack's never misses so keeps none" {
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try writeGroupedExl3Fixture(tmp.dir);
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = buf[0..try tmp.dir.realPath(t.io, &buf)];

    const geometry: Geometry = .{ .layers = 3, .experts = 4, .hidden = 128, .intermediate = 128, .first_moe_layer = 1, .exl3_n = 48 };
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);

    // 1. Resident pack: preloadKeptScales is a strict no-op even if keepScales() was called.
    var full = try Engine.initWithOptions(t.allocator, path, geometry, 64 << 20, s, .{ .layout = .exl3_k4, .defer_resident_load = true });
    const streamed_budget = full.plan.cache_bytes / 2;
    try t.expect(full.plan.resident);
    try full.keepScales();
    try full.preloadKeptScales();
    try t.expect(!full.kept_scales_preloaded);
    try t.expectEqual(@as(u64, 0), full.kept.?.bytes);
    try t.expectEqual(@as(u64, 0), full.kept.?.read);
    full.deinit();

    const source_file = try tmp.dir.readFileAlloc(t.io, "grouped.safetensors", t.allocator, .limited(1 << 20));
    defer t.allocator.free(source_file);

    // 2. Async streamed warm preloads every routed expert's scales inside the background warm thread.
    var async_streamed = try Engine.initWithOptions(t.allocator, path, geometry, streamed_budget, s, .{ .layout = .exl3_k4 });
    defer async_streamed.deinit();
    try t.expect(!async_streamed.plan.resident);
    try async_streamed.keepScales();
    try async_streamed.startAsyncWarmCache();
    try async_streamed.awaitAsyncWarmCache();
    try t.expect(async_streamed.kept_scales_preloaded);
    try t.expectEqual(@as(u64, 8), async_streamed.kept.?.read);

    // 3. Sync streamed warm preloads byte-identical scales, and a second call is an idempotent no-op.
    var streamed = try Engine.initWithOptions(t.allocator, path, geometry, streamed_budget, s, .{ .layout = .exl3_k4 });
    defer streamed.deinit();
    try t.expect(!streamed.plan.resident);
    try streamed.keepScales();
    try streamed.warmCache();
    try t.expect(streamed.kept_scales_preloaded);
    var want: u64 = 0;
    for ([_]u16{ 1, 2 }) |li| {
        for (0..4) |e| {
            const entry = streamed.kept.?.at(li, e).* orelse return error.TestUnexpectedResult;
            var expected: usize = 0;
            for (0..quant.component_count) |ci| {
                if (ci % 3 == 0) continue;
                const span = streamed.store.spanAt(li, @intCast(e), ci);
                const got = entry[expected..][0..@intCast(span.len)];
                const want_bytes = source_file[@intCast(span.offset)..][0..@intCast(span.len)];
                try t.expectEqualSlices(u8, want_bytes, got);
                expected += @intCast(span.len);
            }
            try t.expectEqual(expected, entry.len);
            want += entry.len;
        }
    }
    try t.expectEqual(want, streamed.kept.?.bytes);
    try t.expectEqual(@as(u64, 8), streamed.kept.?.read);
    try streamed.preloadKeptScales();
    try t.expectEqual(want, streamed.kept.?.bytes);
    try t.expectEqual(@as(u64, 8), streamed.kept.?.read);

    // 4. OOM sweep across every allocation in preloadKeptScales: zero double-frees, zero leaks, atomic rollback.
    var failing = std.testing.FailingAllocator.init(t.allocator, .{});
    var oom_eng = try Engine.initWithOptions(failing.allocator(), path, geometry, streamed_budget, s, .{ .layout = .exl3_k4 });
    defer oom_eng.deinit();
    try oom_eng.keepScales();
    var k: usize = 0;
    while (true) : (k += 1) {
        failing.has_induced_failure = false;
        failing.resize_fail_index = failing.resize_index;
        failing.fail_index = failing.alloc_index + k;
        const res = oom_eng.preloadKeptScales();
        failing.fail_index = std.math.maxInt(usize);
        failing.resize_fail_index = std.math.maxInt(usize);
        if (res) |_| {
            try t.expect(oom_eng.kept_scales_preloaded);
            try t.expectEqual(want, oom_eng.kept.?.bytes);
            try t.expectEqual(@as(u64, 8), oom_eng.kept.?.read);
            break;
        } else |err| {
            try t.expectEqual(error.OutOfMemory, err);
            try t.expect(!oom_eng.kept_scales_preloaded);
            try t.expectEqual(@as(u64, 0), oom_eng.kept.?.bytes);
            try t.expectEqual(@as(u64, 0), oom_eng.kept.?.read);
            for (oom_eng.kept.?.entries) |entry| try t.expect(entry == null);
        }
        if (!failing.has_induced_failure) break;
    }
    try t.expect(k > 0);
}

test "awaitAsyncWarmCache charges load_clock.cache_ns without double-counting warmCache" {
    const t = std.testing;
    const load_clock = @import("load_clock.zig");
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try writeGroupedExl3Fixture(tmp.dir);
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = buf[0..try tmp.dir.realPath(t.io, &buf)];

    const geometry: Geometry = .{ .layers = 3, .experts = 4, .hidden = 128, .intermediate = 128, .first_moe_layer = 1, .exl3_n = 48 };
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);

    var full = try Engine.initWithOptions(t.allocator, path, geometry, 64 << 20, s, .{ .layout = .exl3_k4, .defer_resident_load = true });
    const streamed_budget = full.plan.cache_bytes / 2;
    full.deinit();

    const saved = load_clock.load;
    defer load_clock.load = saved;

    // 1. awaitAsyncWarmCache charges load_clock.cache_ns when joining an active async warm task.
    var eng1 = try Engine.initWithOptions(t.allocator, path, geometry, streamed_budget, s, .{ .layout = .exl3_k4 });
    defer eng1.deinit();
    load_clock.begin();
    try eng1.startAsyncWarmCache();
    try eng1.awaitAsyncWarmCache();
    load_clock.end();
    try t.expect(load_clock.load.cache_ns > 0);

    // 2. No-op awaitAsyncWarmCache and no-op awaitAsyncResidentLoad on a streamed engine charge nothing.
    load_clock.begin();
    try eng1.awaitAsyncWarmCache();
    try eng1.awaitAsyncResidentLoad();
    load_clock.end();
    try t.expectEqual(@as(u64, 0), load_clock.load.cache_ns);

    // 3. warmCache() itself uses the untimed join so callers wrapping warmCache() in load_clock.cacheDone do not double-count.
    var eng2 = try Engine.initWithOptions(t.allocator, path, geometry, streamed_budget, s, .{ .layout = .exl3_k4 });
    defer eng2.deinit();
    load_clock.begin();
    try eng2.startAsyncWarmCache();
    try eng2.warmCache();
    load_clock.end();
    try t.expectEqual(@as(u64, 0), load_clock.load.cache_ns);
}

/// Every slot a rate-grouped pool's map calls ready holds the file's bytes of the expert the map names there.
fn expectReadySlotsHoldTheirExperts(eng: *Engine, source_file: []const u8) !void {
    for (eng.layers, 0..) |*layer, li| {
        if (!layer.active) continue;
        const gl = layer.grouped orelse continue;
        for (0..gl.groups.count) |g| for (gl.caches[g].slot_to_expert, 0..) |local, slot| {
            if (local == std.math.maxInt(u16) or !gl.caches[g].ready[slot]) continue;
            for (0..quant.component_count) |ci| {
                const span = eng.store.spanAt(@intCast(li), gl.groups.base[g] + local, ci);
                const want = source_file[@intCast(span.offset)..][0..@intCast(span.len)];
                try std.testing.expectEqualSlices(u8, want, gl.cacheRegion(&layer.slabs[ci], g, ci, slot)[0..want.len]);
            }
        };
    }
}

/// The grouped fixture streamed with one slot a pool, each pool of both layers holding its group's second expert.
const OneSlotPools = struct {
    tmp: std.testing.TmpDir,
    source_file: []u8,
    s: mlx.mlx_stream,
    eng: Engine,

    fn open(self: *OneSlotPools, allocator: std.mem.Allocator) !void {
        const t = std.testing;
        self.tmp = t.tmpDir(.{});
        errdefer self.tmp.cleanup();
        try writeGroupedExl3Fixture(self.tmp.dir);
        var buf: [std.fs.max_path_bytes]u8 = undefined;
        const path = buf[0..try self.tmp.dir.realPath(t.io, &buf)];
        self.source_file = try self.tmp.dir.readFileAlloc(t.io, "grouped.safetensors", t.allocator, .limited(1 << 20));
        errdefer t.allocator.free(self.source_file);
        const geometry: Geometry = .{ .layers = 3, .experts = 4, .hidden = 128, .intermediate = 128, .first_moe_layer = 1, .exl3_n = 48 };
        self.s = mlx.mlx_default_cpu_stream_new();
        errdefer _ = mlx.mlx_stream_free(self.s);
        const whole = blk: {
            var resident = try Engine.initWithOptions(t.allocator, path, geometry, 64 << 20, self.s, .{ .layout = .exl3_k4, .defer_resident_load = true });
            defer resident.deinit();
            break :blk resident.plan.cache_bytes;
        };
        self.eng = try Engine.initWithOptions(allocator, path, geometry, whole / 2, self.s, .{ .layout = .exl3_k4 });
        errdefer self.eng.deinit();
        for ([_]u16{ 1, 2 }) |li| {
            const gl = self.eng.layers[li].grouped.?;
            for (gl.slots[0..gl.groups.count]) |slots| try t.expectEqual(@as(u32, 1), slots);
            var p = try self.eng.prepareHost(li, &.{ 1, 3 });
            p.deinit();
        }
        self.eng.drainPendingReaders();
    }

    fn close(self: *OneSlotPools) void {
        self.eng.deinit();
        _ = mlx.mlx_stream_free(self.s);
        std.testing.allocator.free(self.source_file);
        self.tmp.cleanup();
    }
};

test "expert stream: multi-rate-group routeMayOverflow reads only active caches, declines under union_within_cache, and prepareHost refuses wide routes" {
    const t = std.testing;
    // 1. union_within_cache = true: no union workspace is created, routeMayOverflow is false without reading
    // uninitialized cache slots past caches_made, prepareDry(..., false) succeeds, and a route overflowing a
    // rate group's pool fails with RouteWiderThanCache.
    {
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        try writeGroupedExl3Fixture(tmp.dir);
        var buf: [std.fs.max_path_bytes]u8 = undefined;
        const path = buf[0..try tmp.dir.realPath(t.io, &buf)];
        const s = mlx.mlx_default_cpu_stream_new();
        defer _ = mlx.mlx_stream_free(s);
        const geometry: Geometry = .{
            .layers = 3,
            .experts = 4,
            .hidden = 128,
            .intermediate = 128,
            .first_moe_layer = 1,
            .exl3_n = 48,
            .union_within_cache = true,
        };
        const whole = blk: {
            var resident = try Engine.initWithOptions(t.allocator, path, geometry, 64 << 20, s, .{ .layout = .exl3_k4, .defer_resident_load = true });
            defer resident.deinit();
            break :blk resident.plan.cache_bytes;
        };
        var eng = try Engine.initWithOptions(t.allocator, path, geometry, whole / 2, s, .{ .layout = .exl3_k4 });
        defer eng.deinit();

        try t.expectEqual(@as(usize, 0), eng.grouped_union.len);
        const gl = eng.layers[1].grouped.?;
        try t.expectEqual(@as(usize, 2), gl.caches_made);
        for (gl.caches[gl.caches_made..]) |*uninit| uninit.slot_to_expert = &.{};

        try t.expect(!eng.routeMayOverflow(1, 1));
        try t.expect(!eng.routeMayOverflow(1, 2));

        var dry = try eng.prepareDry(1, &.{ 0, 2 }, false);
        defer dry.deinit();
        try t.expect(!dry.workspace);
        try t.expectEqualSlices(u16, &.{ 0, 1 }, dry.remapped);
        try t.expectError(error.ExpertDryNoWorkspace, eng.prepareDry(1, &.{ 0, 2 }, true));

        // Fitting route (1 expert per 1-slot group) succeeds; wide route (2 experts in 1-slot group 0) fails.
        var ok = try eng.prepareHost(1, &.{ 0, 2 });
        ok.deinit();
        eng.drainPendingReaders();
        try t.expectError(error.RouteWiderThanCache, eng.prepareHost(1, &.{ 0, 1 }));

        // layerPools exposes exact per-group capacity and membership.
        const pools = eng.layerPools(1);
        try t.expectEqual(@as(usize, 2), pools.groupCount());
        try t.expectEqual(@as(u32, 1), pools.slotsOf(0));
        try t.expectEqual(@as(u32, 1), pools.slotsOf(1));
        try t.expectEqual(@as(u32, 1), pools.minSlots());
        try t.expectEqual(@as(u8, 0), pools.groupOf(0));
        try t.expectEqual(@as(u8, 0), pools.groupOf(1));
        try t.expectEqual(@as(u8, 1), pools.groupOf(2));
        try t.expectEqual(@as(u8, 1), pools.groupOf(3));
    }

    // 2. union_within_cache = false with grouped_union present: routeMayOverflow must not inspect uninitialized
    // gl.caches[caches_made..] slots, and must report overflow only when picks can exceed a group's pool.
    {
        var fx: OneSlotPools = undefined;
        try fx.open(t.allocator);
        defer fx.close();
        const gl = fx.eng.layers[1].grouped.?;
        try t.expectEqual(@as(usize, 2), gl.caches_made);
        for (gl.caches[gl.caches_made..]) |*uninit| uninit.slot_to_expert = &.{};
        // Both active pools hold 1 slot, so 1 pick cannot overflow either pool; poisoned tail has len 0.
        try t.expect(!fx.eng.routeMayOverflow(1, 1));
        try t.expect(fx.eng.routeMayOverflow(1, 2));

        // prepareDry remaps cache routes with gl.slot_base and workspace routes with gl.union_base.
        try t.expectEqual(@as(u32, 0), gl.slot_base[0]);
        try t.expectEqual(@as(u32, 1), gl.slot_base[1]);
        try t.expectEqual(@as(u32, 0), gl.union_base[0]);
        try t.expectEqual(@as(u32, 2), gl.union_base[1]);

        var dry_cache = try fx.eng.prepareDry(1, &.{ 0, 2 }, false);
        defer dry_cache.deinit();
        try t.expect(!dry_cache.workspace);
        try t.expectEqualSlices(u16, &.{ 0, 1 }, dry_cache.remapped);

        var dry_union = try fx.eng.prepareDry(1, &.{ 0, 2 }, true);
        defer dry_union.deinit();
        try t.expect(dry_union.workspace);
        try t.expectEqualSlices(u16, &.{ 0, 2 }, dry_union.remapped);
    }
}

test "expert stream a warm that fails before its read leaves each ready slot the bytes of its expert, kept scales included" {
    const t = std.testing;
    var fx: OneSlotPools = undefined;
    try fx.open(t.allocator);
    defer fx.close();
    const eng = &fx.eng;
    // The scales of the experts the next warm picks are kept, so that warm copies them into the slots it takes.
    try eng.keepScales();
    for ([_]u16{ 1, 2 }) |li| {
        var p = try eng.prepareHost(li, &.{ 0, 2 });
        p.deinit();
        p = try eng.prepareHost(li, &.{ 1, 3 });
        p.deinit();
    }
    eng.drainPendingReaders();
    try expectReadySlotsHoldTheirExperts(eng, fx.source_file);

    // Layer 2 cannot begin its fill: the warm ends after layer 1's slots are taken and before anything is read.
    _ = try eng.layers[2].slabs[0].slab.?.tryBeginFill();
    try t.expectError(error.SlabFilling, eng.warmCache());
    slabs_mod.abortFill(&eng.layers[2].slabs[0]);
    try expectReadySlotsHoldTheirExperts(eng, fx.source_file);
}

test "expert stream a route that runs out of memory at any allocation leaves each ready slot the bytes of its expert" {
    const t = std.testing;
    var failing = std.testing.FailingAllocator.init(t.allocator, .{});
    var fx: OneSlotPools = undefined;
    try fx.open(failing.allocator());
    defer fx.close();
    const eng = &fx.eng;
    try eng.keepScales();
    var k: usize = 0;
    while (true) : (k += 1) {
        // Each pool holds its group's second expert and both experts' scales are kept, so the route to the first
        // ones copies their scales into the slots it takes.
        for ([_][]const u16{ &.{ 0, 2 }, &.{ 1, 3 } }) |held| {
            var p = try eng.prepareHost(1, held);
            p.deinit();
        }
        eng.drainPendingReaders();
        // No list grows in place, so each growth is one of the allocations that fail.
        failing.has_induced_failure = false;
        failing.resize_fail_index = failing.resize_index;
        failing.fail_index = failing.alloc_index + k;
        var route = eng.prepareHost(1, &.{ 0, 2 });
        failing.fail_index = std.math.maxInt(usize);
        failing.resize_fail_index = std.math.maxInt(usize);
        if (route) |*p| p.deinit() else |_| {}
        eng.drainPendingReaders();
        try expectReadySlotsHoldTheirExperts(eng, fx.source_file);
        if (!failing.has_induced_failure) break;
    }
    try t.expect(k > 0);
}

test "expert stream a prefetch whose read fails leaves each ready slot the bytes of its expert" {
    const t = std.testing;
    var fx: OneSlotPools = undefined;
    try fx.open(t.allocator);
    defer fx.close();
    const eng = &fx.eng;
    try eng.startPrefetch(PrefetchCredit.unmetered);
    const layer: u16 = 1;
    // The rows want experts 0 and 2: each takes its pool's one slot. Expert 0 is read, and expert 2's read fails.
    const bad_index = (@as(usize, layer) * 4 + 2) * quant.component_count;
    const spans = eng.store.quantized.?.spans;
    const good = spans[bad_index];
    spans[bad_index] = .{ .file = good.file, .offset = 1 << 40, .len = good.len };
    eng.prefetch(layer, &.{ 0, 2 }, &.{ 2, 1 }, 1, 2, 2);
    eng.prefetchWait(layer);
    spans[bad_index] = good;
    const pf = eng.prefetcher.?;
    try t.expectEqual(@as(u64, 1), pf.jobs_queued.load(.monotonic));
    try t.expectEqual(@as(u64, 0), pf.jobs_run.load(.monotonic));
    try expectReadySlotsHoldTheirExperts(eng, fx.source_file);
}

test "expert stream prepareDry: quantized uniform MXFP4 supports cache and workspace slabs with zero fills" {
    const t = std.testing;
    try mlx.requireGpu();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const raw = try quant.writeTinyMxfp4IndividualCheckpoint(t.allocator, tmp.dir, 2, 32, 32);
    defer t.allocator.free(raw);
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const n = try tmp.dir.realPath(t.io, &path_buf);
    const geometry = Geometry{ .layers = 2, .experts = 2, .hidden = 32, .intermediate = 32, .first_moe_layer = 1 };
    const per_expert = try plan_mod.mxfp4ExpertBytes(32, 32);
    var engine = try Engine.initWithOptions(t.allocator, path_buf[0..n], geometry, per_expert, mlx.gpuStream(), .{
        .io_workers = 1,
        .bounce_size = 1 << 20,
        .layout = .mxfp4_individual,
    });
    defer engine.deinit();

    var cache_route = try engine.prepareDry(1, &.{ 0, 1 }, false);
    defer cache_route.deinit();
    try t.expect(cache_route.quantized);
    try t.expect(!cache_route.workspace);
    try t.expect(!cache_route.owns_quant_views);
    try t.expectEqual(@as(u64, 0), engine.fill_bytes_total);
    for ([_]quant.Component{ .gate_w, .gate_s, .up_w, .up_s, .down_w, .down_s }) |c| {
        try t.expect(cache_route.quantOperand(c).ctx != null);
    }

    var union_route = try engine.prepareDry(1, &.{ 0, 1 }, true);
    defer union_route.deinit();
    try t.expect(union_route.quantized);
    try t.expect(union_route.workspace);
    try t.expect(union_route.owns_quant_views);
    try t.expectEqual(@as(u64, 0), engine.fill_bytes_total);
    for ([_]quant.Component{ .gate_w, .gate_s, .up_w, .up_s, .down_w, .down_s }) |c| {
        try t.expect(union_route.quantOperand(c).ctx != null);
    }
}

test "expert stream stageEnd partial lease OOM releases leases, aborts remaining slabs, and does not double-abort on deinit" {
    const t = std.testing;
    const base_marks = fill_marks.live.load(.acquire);
    var failing = std.testing.FailingAllocator.init(t.allocator, .{});
    var fx: OneSlotPools = undefined;
    try fx.open(failing.allocator());
    defer fx.close();
    const eng = &fx.eng;
    const layer = &eng.layers[1];
    const gl = layer.grouped.?;

    // Fresh grouped_union slabs have zero live-lease capacity, so failing the 3rd allocation in stageEnd fails
    // PageSlab.lease() mid-loop after layer.slabs and the first 2 grouped_union slabs are already leased.
    try t.expectEqual(@as(usize, 0), eng.grouped_union[0].slab.?.live.capacity);

    // Reset caches so requesting all 4 experts both admits misses into layer.slabs (st.admitted.len == 2)
    // and spills into grouped_union (st.sets == 2).
    gl.resetCaches();
    var p = try eng.prepareHostStagedRanged(1, &.{ 0, 1, 2, 3 });
    defer p.deinit();
    try t.expectEqual(@as(usize, 2), p.staged.?.sets);
    try t.expectEqual(@as(usize, 2), p.staged.?.admitted.items.len);
    try eng.stageScales(&p);
    for (0..p.staged.?.groups) |g| try eng.stageGroup(&p, g);

    failing.fail_index = failing.alloc_index + 2;
    const end_res = eng.stageEnd(&p);
    failing.fail_index = std.math.maxInt(usize);
    try t.expectError(error.OutOfMemory, end_res);

    // stageEnd must mark Staged as ended so p.deinit() does not double-abort, release all partial leases,
    // abort remaining filling slabs, and never promote unready slots on error.
    try t.expect(p.staged.?.ended);
    for (layer.slabs) |op| {
        try t.expectEqual(io_mod.SlabState.reclaimable, op.slab.?.stateOf());
        try t.expectEqual(@as(usize, 0), op.slab.?.readerCount());
    }
    for (eng.grouped_union) |op| {
        try t.expectEqual(io_mod.SlabState.reclaimable, op.slab.?.stateOf());
        try t.expectEqual(@as(usize, 0), op.slab.?.readerCount());
    }
    try t.expectEqual(base_marks, fill_marks.live.load(.acquire));
    for (gl.caches[0..gl.groups.count]) |*cache| {
        for (cache.ready) |flag| try t.expect(!flag);
    }
    try expectReadySlotsHoldTheirExperts(eng, fx.source_file);

    // Calling stageEnd again is a no-op, and subsequent wide routes work cleanly.
    try eng.stageEnd(&p);
    var ok = try eng.prepareHostWide(1, &.{ 0, 1, 2, 3 });
    ok.deinit();
    eng.drainPendingReaders();
    try t.expectEqual(base_marks, fill_marks.live.load(.acquire));
    try expectReadySlotsHoldTheirExperts(eng, fx.source_file);
}

test "expert stream prepareSplit hitting SlabLeased mid-acquisition wedges zero slabs and preserves caches" {
    const t = std.testing;
    const base_marks = fill_marks.live.load(.acquire);
    var fx: OneSlotPools = undefined;
    try fx.open(t.allocator);
    defer fx.close();
    const eng = &fx.eng;
    const layer = &eng.layers[1];
    const gl = layer.grouped.?;

    // Snapshot layer 1's warm caches (holding experts 1 and 3) before inducing SlabLeased on sets[1].
    var snap0 = try CacheSnapshot.take(t.allocator, &gl.caches[0]);
    defer snap0.deinit(t.allocator);
    var snap1 = try CacheSnapshot.take(t.allocator, &gl.caches[1]);
    defer snap1.deinit(t.allocator);

    // Lease grouped_union[3] directly (not in eng.pending, so drainPendingReaders won't drop it).
    // Requesting all 4 experts overflows both 1-slot pools -> prepareSplit needs sets[0] (layer.slabs) and sets[1] (grouped_union).
    const blocker_slab = eng.grouped_union[3].slab.?;
    _ = try blocker_slab.tryBeginFill();
    _ = try blocker_slab.publish();
    const blocker_lease = try blocker_slab.lease();

    try t.expectError(error.SlabLeased, eng.prepareHostStaged(1, &.{ 0, 1, 2, 3 }));

    // ZERO slabs in sets[0] or sets[1] may remain wedged in .filling, and zero fill_marks may leak!
    for (layer.slabs) |op| try t.expect(op.slab.?.stateOf() != .filling);
    for (eng.grouped_union) |op| try t.expect(op.slab.?.stateOf() != .filling);
    try t.expectEqual(io_mod.SlabState.leased, blocker_slab.stateOf());
    try t.expectEqual(base_marks, fill_marks.live.load(.acquire));
    // Nothing was written to cache slabs before SlabLeased, so pre-call caches stay intact!
    try expectCacheIs(&snap0, &gl.caches[0]);
    try expectCacheIs(&snap1, &gl.caches[1]);
    try expectReadySlotsHoldTheirExperts(eng, fx.source_file);

    // Release the blocker and confirm subsequent wide fills succeed cleanly.
    try blocker_slab.release(blocker_lease);
    try blocker_slab.retire();
    var p = try eng.prepareHostWide(1, &.{ 0, 1, 2, 3 });
    p.deinit();
    eng.drainPendingReaders();
    try t.expectEqual(base_marks, fill_marks.live.load(.acquire));
    try expectReadySlotsHoldTheirExperts(eng, fx.source_file);
}

test "expert stream prepareHostStagedRanged OOM sweep leaves zero wedged slabs, zero leaked marks, and consistent ready slots" {
    const t = std.testing;
    const base_marks = fill_marks.live.load(.acquire);
    var failing = std.testing.FailingAllocator.init(t.allocator, .{});
    var fx: OneSlotPools = undefined;
    try fx.open(failing.allocator());
    defer fx.close();
    const eng = &fx.eng;
    try eng.keepScales();
    var k: usize = 0;
    while (true) : (k += 1) {
        for ([_][]const u16{ &.{ 0, 2 }, &.{ 1, 3 } }) |held| {
            var p = try eng.prepareHost(1, held);
            p.deinit();
        }
        eng.drainPendingReaders();
        failing.has_induced_failure = false;
        failing.resize_fail_index = failing.resize_index;
        failing.fail_index = failing.alloc_index + k;
        var route = eng.prepareHostStagedRanged(1, &.{ 0, 1, 2, 3 });
        failing.fail_index = std.math.maxInt(usize);
        failing.resize_fail_index = std.math.maxInt(usize);
        if (route) |*p| p.deinit() else |_| {}
        eng.drainPendingReaders();
        for (eng.layers[1].slabs) |op| try t.expect(op.slab.?.stateOf() != .filling);
        for (eng.grouped_union) |op| try t.expect(op.slab.?.stateOf() != .filling);
        try t.expectEqual(base_marks, fill_marks.live.load(.acquire));
        try expectReadySlotsHoldTheirExperts(eng, fx.source_file);
        if (!failing.has_induced_failure) break;
    }
    try t.expect(k > 0);
}

test "expert stream installAliasedLayers rolls back cleanly on buildCacheBank failure and OOM with zero UAF or double-free" {
    const t = std.testing;
    const plan_bytes = blk: {
        var probe: OneSlotPools = undefined;
        try probe.open(t.allocator);
        defer probe.close();
        break :blk probe.eng.aliasPlan(1, null).total_bytes;
    };
    const tail_raw = try std.posix.mmap(
        null,
        @intCast(io_mod.pageRoundUp(plan_bytes)),
        .{ .READ = true, .WRITE = true },
        .{ .TYPE = .PRIVATE, .ANONYMOUS = true },
        -1,
        0,
    );
    defer std.posix.munmap(tail_raw);
    const tail: []align(io_mod.align_bytes) u8 = @alignCast(tail_raw);

    // 1. Fail buildCacheBank on layer 1 (0th staged) and on layer 2 (after layer 1 staged) -> all layers untouched.
    {
        var fx: OneSlotPools = undefined;
        try fx.open(t.allocator);
        defer fx.close();
        const eng = &fx.eng;
        for ([_]usize{ 0, 1 }) |fail_after| {
            const orig_slabs_1 = eng.layers[1].slabs.ptr;
            const orig_slabs_2 = eng.layers[2].slabs.ptr;
            slabs_mod.alias_bank_fail_after_for_test = fail_after;
            defer slabs_mod.alias_bank_fail_after_for_test = null;
            try t.expectError(error.AliasCacheBankFailed, eng.installAliasedLayers(1, tail));
            for ([_]u16{ 1, 2 }) |li| {
                try t.expect(!eng.layers[li].aliased);
                try t.expectEqual(@as(usize, 0), eng.layers[li].alias_slices.len);
            }
            try t.expectEqual(orig_slabs_1, eng.layers[1].slabs.ptr);
            try t.expectEqual(orig_slabs_2, eng.layers[2].slabs.ptr);
            try expectReadySlotsHoldTheirExperts(eng, fx.source_file);
        }
        // Subsequent install succeeds and preserves all warm slab bytes in the aliased tail.
        try t.expectEqual(@as(usize, 2), try eng.installAliasedLayers(1, tail));
        for ([_]u16{ 1, 2 }) |li| try t.expect(eng.layers[li].aliased);
        try expectReadySlotsHoldTheirExperts(eng, fx.source_file);
        eng.releaseAliasedLayers();
    }

    // 2. OOM sweep across every allocation in installAliasedLayers under std.testing.allocator leak/double-free checks.
    {
        var failing = std.testing.FailingAllocator.init(t.allocator, .{});
        var fx: OneSlotPools = undefined;
        try fx.open(failing.allocator());
        defer fx.close();
        const eng = &fx.eng;
        var k: usize = 0;
        while (true) : (k += 1) {
            failing.has_induced_failure = false;
            failing.resize_fail_index = failing.resize_index;
            failing.fail_index = failing.alloc_index + k;
            const res = eng.installAliasedLayers(1, tail);
            failing.fail_index = std.math.maxInt(usize);
            failing.resize_fail_index = std.math.maxInt(usize);
            if (res) |installed| {
                try t.expectEqual(@as(usize, 2), installed);
                try expectReadySlotsHoldTheirExperts(eng, fx.source_file);
                eng.releaseAliasedLayers();
                break;
            } else |_| {
                for ([_]u16{ 1, 2 }) |li| {
                    try t.expect(!eng.layers[li].aliased);
                    try t.expectEqual(@as(usize, 0), eng.layers[li].alias_slices.len);
                }
                try expectReadySlotsHoldTheirExperts(eng, fx.source_file);
            }
            if (!failing.has_induced_failure) break;
        }
        try t.expect(k > 0);
    }

    // 3. When grouped_union did not exist beforehand, both 0-layer fit and buildCacheBank failure roll back created_union.
    {
        var fx: OneSlotPools = undefined;
        try fx.open(t.allocator);
        defer fx.close();
        const eng = &fx.eng;
        eng.dropUnion();
        try t.expectEqual(@as(usize, 0), eng.grouped_union.len);

        // Tail smaller than one layer installs 0 layers and tears down the union created by the transaction.
        try t.expectEqual(@as(usize, 0), try eng.installAliasedLayers(1, tail[0..io_mod.align_bytes]));
        try t.expectEqual(@as(usize, 0), eng.grouped_union.len);

        // buildCacheBank failure after staging layer 1 tears down both layer 1's staging and created_union.
        slabs_mod.alias_bank_fail_after_for_test = 1;
        defer slabs_mod.alias_bank_fail_after_for_test = null;
        try t.expectError(error.AliasCacheBankFailed, eng.installAliasedLayers(1, tail));
        try t.expectEqual(@as(usize, 0), eng.grouped_union.len);
        for ([_]u16{ 1, 2 }) |li| try t.expect(!eng.layers[li].aliased);
    }
}

test "expert stream acquireAliasLease leaves zero layers borrowed or wiped on arenaTakeLease failure or OOM" {
    const t = std.testing;
    var failing = std.testing.FailingAllocator.init(t.allocator, .{});
    const plan_bytes = blk: {
        var probe: OneSlotPools = undefined;
        try probe.open(t.allocator);
        defer probe.close();
        break :blk probe.eng.aliasPlan(1, null).total_bytes;
    };
    const tail_raw = try std.posix.mmap(
        null,
        @intCast(io_mod.pageRoundUp(plan_bytes)),
        .{ .READ = true, .WRITE = true },
        .{ .TYPE = .PRIVATE, .ANONYMOUS = true },
        -1,
        0,
    );
    defer std.posix.munmap(tail_raw);
    const tail: []align(io_mod.align_bytes) u8 = @alignCast(tail_raw);

    var fx: OneSlotPools = undefined;
    try fx.open(failing.allocator());
    defer {
        fx.eng.releaseAliasedLayers();
        fx.close();
    }
    const eng = &fx.eng;
    try t.expectEqual(@as(usize, 2), try eng.installAliasedLayers(1, tail));

    // Snapshot every group's cache across both aliased layers.
    var snaps: [2][2]CacheSnapshot = undefined;
    for ([_]u16{ 1, 2 }, 0..) |li, idx| {
        const gl = eng.layers[li].grouped.?;
        snaps[idx][0] = try CacheSnapshot.take(t.allocator, &gl.caches[0]);
        snaps[idx][1] = try CacheSnapshot.take(t.allocator, &gl.caches[1]);
        eng.layers[li].spec_dirty = false;
    }
    defer for (&snaps) |*pair| {
        pair[0].deinit(t.allocator);
        pair[1].deinit(t.allocator);
    };

    // 1. Direct arenaTakeLease failure (no static arena mapped -> error.TensorUnsupported): zero layers mutated.
    try t.expect(!core.arenaLeaseHeld());
    try t.expectError(error.TensorUnsupported, eng.acquireAliasLease());
    for ([_]u16{ 1, 2 }, 0..) |li, idx| {
        const layer = &eng.layers[li];
        const gl = layer.grouped.?;
        try t.expect(!layer.borrowed);
        try t.expect(!layer.spec_dirty);
        try t.expectEqual(@as(usize, 0), layer.saved.len);
        try expectCacheIs(&snaps[idx][0], &gl.caches[0]);
        try expectCacheIs(&snaps[idx][1], &gl.caches[1]);
    }
    try expectReadySlotsHoldTheirExperts(eng, fx.source_file);

    // 2. OOM at every allocation during acquireAliasLease (including mid-way after layer 1's saved slice): zero layers mutated.
    var k: usize = 0;
    while (true) : (k += 1) {
        failing.has_induced_failure = false;
        failing.resize_fail_index = failing.resize_index;
        failing.fail_index = failing.alloc_index + k;
        const outcome = eng.acquireAliasLease();
        failing.fail_index = std.math.maxInt(usize);
        failing.resize_fail_index = std.math.maxInt(usize);
        if (failing.has_induced_failure) {
            try t.expectError(error.OutOfMemory, outcome);
        } else {
            try t.expectError(error.TensorUnsupported, outcome);
        }
        for ([_]u16{ 1, 2 }, 0..) |li, idx| {
            const layer = &eng.layers[li];
            const gl = layer.grouped.?;
            try t.expect(!layer.borrowed);
            try t.expect(!layer.spec_dirty);
            try t.expectEqual(@as(usize, 0), layer.saved.len);
            try expectCacheIs(&snaps[idx][0], &gl.caches[0]);
            try expectCacheIs(&snaps[idx][1], &gl.caches[1]);
        }
        if (!failing.has_induced_failure) break;
    }
    try t.expect(k > 0);
}

test "expert stream unaliasToOwnedPools migrates warm and borrowed aliased layers back to live owned pools with atomic rollback" {
    const t = std.testing;
    const plan_bytes = blk: {
        var probe: OneSlotPools = undefined;
        try probe.open(t.allocator);
        defer probe.close();
        break :blk probe.eng.aliasPlan(1, null).total_bytes;
    };
    const tail_bytes: u64 = io_mod.pageRoundUp(plan_bytes);

    // 1. Warm unleased migration + makeCacheBank failure rollback: warm slab contents stay intact, aliased=false, borrowed=false.
    {
        const tail_raw = try std.posix.mmap(
            null,
            @intCast(tail_bytes),
            .{ .READ = true, .WRITE = true },
            .{ .TYPE = .PRIVATE, .ANONYMOUS = true },
            -1,
            0,
        );
        defer std.posix.munmap(tail_raw);
        const tail: []align(io_mod.align_bytes) u8 = @alignCast(tail_raw);

        var fx: OneSlotPools = undefined;
        try fx.open(t.allocator);
        defer fx.close();
        const eng = &fx.eng;
        try t.expectEqual(@as(usize, 2), try eng.installAliasedLayers(1, tail));

        // Failure in makeCacheBank mid-way leaves BOTH layers aliased and warm.
        for ([_]usize{ 0, 1 }) |fail_after| {
            slabs_mod.alias_bank_fail_after_for_test = fail_after;
            defer slabs_mod.alias_bank_fail_after_for_test = null;
            try t.expectError(error.AliasCacheBankFailed, eng.unaliasToOwnedPools());
            for ([_]u16{ 1, 2 }) |li| {
                try t.expect(eng.layers[li].aliased);
                try t.expect(!eng.layers[li].borrowed);
            }
            try expectReadySlotsHoldTheirExperts(eng, fx.source_file);
        }

        // Successful warm migration moves slabs off `tail` onto owned pools with zero SSD loss.
        try eng.unaliasToOwnedPools();
        for ([_]u16{ 1, 2 }) |li| {
            try t.expect(!eng.layers[li].aliased);
            try t.expect(!eng.layers[li].borrowed);
            try t.expectEqual(@as(usize, 0), eng.layers[li].alias_slices.len);
            try t.expectEqual(@as(usize, quant.component_count), eng.layers[li].slabs.len);
            var dry = try eng.prepareDry(li, &.{0}, false);
            dry.deinit();
        }
        // Overwriting the old `tail` must not affect the migrated owned slabs.
        @memset(tail, 0xCC);
        try expectReadySlotsHoldTheirExperts(eng, fx.source_file);
    }

    // 2. Borrowed (tail-leased) migration over a real static arena tail: returns lease, rebuilds owned slabs,
    //    refills saved experts, clears borrowed=false so prepareDry() and serving continue cleanly.
    {
        try mlx.requireGpu();
        try core.sync();
        if (core.arenaLayout() == null) {
            const page: u64 = @max(std.heap.pageSize(), std.heap.page_size_max);
            try core.arenaFor(.{ .g = page + tail_bytes, .h = page, .replicas = 2, .alignment = 256, .keep = page });
            defer core.arenaRelease() catch {};
            const tail = try core.arenaBindTail();
            var tail_bound = true;
            defer if (tail_bound) core.arenaUnbindTail();

            var fx: OneSlotPools = undefined;
            try fx.open(t.allocator);
            defer {
                fx.eng.releaseAliasedLayers();
                fx.close();
            }
            const eng = &fx.eng;
            try t.expectEqual(@as(usize, 2), try eng.installAliasedLayers(1, tail));
            try eng.acquireAliasLease();
            try t.expect(core.arenaLeaseHeld());
            for ([_]u16{ 1, 2 }) |li| {
                try t.expect(eng.layers[li].borrowed);
                try t.expectError(error.ExpertDryBorrowed, eng.prepareDry(li, &.{0}, false));
            }
            // Simulate wide forward overwriting the leased tail.
            @memset(tail, 0xEE);

            try eng.unaliasToOwnedPools();
            core.arenaUnbindTail();
            tail_bound = false;
            try t.expect(!core.arenaLeaseHeld());
            for ([_]u16{ 1, 2 }) |li| {
                try t.expect(!eng.layers[li].aliased);
                try t.expect(!eng.layers[li].borrowed);
                try t.expectEqual(@as(usize, 0), eng.layers[li].saved.len);
                var dry = try eng.prepareDry(li, &.{0}, false);
                dry.deinit();
            }
            try expectReadySlotsHoldTheirExperts(eng, fx.source_file);
        }
    }

    // 3. OOM sweep across every allocation in unaliasToOwnedPools: zero layers mutated on failure, zero leaks.
    {
        const tail_raw = try std.posix.mmap(
            null,
            @intCast(tail_bytes),
            .{ .READ = true, .WRITE = true },
            .{ .TYPE = .PRIVATE, .ANONYMOUS = true },
            -1,
            0,
        );
        defer std.posix.munmap(tail_raw);
        const tail: []align(io_mod.align_bytes) u8 = @alignCast(tail_raw);

        var failing = std.testing.FailingAllocator.init(t.allocator, .{});
        var fx: OneSlotPools = undefined;
        try fx.open(failing.allocator());
        defer {
            fx.eng.releaseAliasedLayers();
            fx.close();
        }
        const eng = &fx.eng;
        try t.expectEqual(@as(usize, 2), try eng.installAliasedLayers(1, tail));

        var k: usize = 0;
        while (true) : (k += 1) {
            failing.has_induced_failure = false;
            failing.resize_fail_index = failing.resize_index;
            failing.fail_index = failing.alloc_index + k;
            const res = eng.unaliasToOwnedPools();
            failing.fail_index = std.math.maxInt(usize);
            failing.resize_fail_index = std.math.maxInt(usize);
            if (res) |_| {
                for ([_]u16{ 1, 2 }) |li| {
                    try t.expect(!eng.layers[li].aliased);
                    try t.expect(!eng.layers[li].borrowed);
                }
                try expectReadySlotsHoldTheirExperts(eng, fx.source_file);
                break;
            } else |_| {
                for ([_]u16{ 1, 2 }) |li| {
                    try t.expect(eng.layers[li].aliased);
                    try t.expect(!eng.layers[li].borrowed);
                }
                try expectReadySlotsHoldTheirExperts(eng, fx.source_file);
            }
            if (!failing.has_induced_failure) break;
        }
        try t.expect(k > 0);
    }

    // 4. Borrowed layer with a pre-lease resident_map whose warm refill fails MUST clear resident_map so
    //    residentRoute(li) returns null (loads on demand) instead of serving unpopulated owned slabs.
    {
        const tail_raw = try std.posix.mmap(
            null,
            @intCast(tail_bytes),
            .{ .READ = true, .WRITE = true },
            .{ .TYPE = .PRIVATE, .ANONYMOUS = true },
            -1,
            0,
        );
        defer std.posix.munmap(tail_raw);
        const tail: []align(io_mod.align_bytes) u8 = @alignCast(tail_raw);

        var fx: OneSlotPools = undefined;
        try fx.open(t.allocator);
        defer fx.close();
        const eng = &fx.eng;
        try t.expectEqual(@as(usize, 2), try eng.installAliasedLayers(1, tail));

        // Simulate a resident layer that held a pre-lease resident_map, got borrowed, and whose refill fails.
        var dummy: [1]i32 = .{0};
        eng.plan.resident = true;
        eng.layers[1].resident_map = try mlx.newData(&dummy, &.{1}, .int32);
        eng.layers[1].grouped.?.resetCaches();
        eng.layers[1].saved = try t.allocator.dupe(u16, &.{std.math.maxInt(u16)});
        eng.layers[1].borrowed = true;

        try eng.unaliasToOwnedPools();
        try t.expect(!eng.layers[1].aliased);
        try t.expect(!eng.layers[1].borrowed);
        try t.expectEqual(@as(usize, 0), eng.layers[1].saved.len);
        try t.expect(eng.layers[1].resident_map.ctx == null);
        try t.expect(eng.residentRoute(1) == null);
    }
}

test "expert stream probeReadRate on a warmed cache never restores stale metadata over overwritten slabs" {
    const t = std.testing;
    var fx: OneSlotPools = undefined;
    try fx.open(t.allocator);
    defer fx.close();
    const eng = &fx.eng;
    eng.warm_done_async = true;
    try expectReadySlotsHoldTheirExperts(eng, fx.source_file);
    const probe = try eng.probeReadRate();
    try t.expect(probe.max_bps > 0);
    try t.expect(!eng.warm_done_async);
    try expectReadySlotsHoldTheirExperts(eng, fx.source_file);
    try eng.warmCache();
    try expectReadySlotsHoldTheirExperts(eng, fx.source_file);
}

test "expert stream: unranked warmCache and probeReadRate fit within rate-group pools under union_within_cache" {
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try writeGroupedExl3FixtureWith(tmp.dir, 4);
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = buf[0..try tmp.dir.realPath(t.io, &buf)];
    const source_file = try tmp.dir.readFileAlloc(t.io, "grouped.safetensors", t.allocator, .limited(2 << 20));
    defer t.allocator.free(source_file);

    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const geometry: Geometry = .{
        .layers = 3,
        .experts = 8,
        .hidden = 128,
        .intermediate = 128,
        .first_moe_layer = 1,
        .exl3_n = 48,
        .union_within_cache = true,
    };
    const whole = blk: {
        var resident = try Engine.initWithOptions(t.allocator, path, geometry, 64 << 20, s, .{ .layout = .exl3_k4, .defer_resident_load = true });
        defer resident.deinit();
        break :blk resident.plan.cache_bytes;
    };
    const streamed_budget = whole / 2;

    // 1. Bulk warm path (sync warmCache + probeReadRate before warm): warm_count (3) > gl.slots[0] (2) and probe width (8) > gl.slots[g].
    {
        var eng = try Engine.initWithOptions(t.allocator, path, geometry, streamed_budget, s, .{ .layout = .exl3_k4 });
        defer eng.deinit();
        try t.expect(eng.warm_usage == null);
        try t.expect(eng.canBulkFillGrouped());
        const gl1 = eng.layers[1].grouped.?;
        try t.expectEqual(@as(u16, 3), eng.warmSlotsPerLayer());
        try t.expectEqual(@as(u32, 2), gl1.slots[0]);
        try t.expectEqual(@as(u32, 2), gl1.slots[1]);

        const probe = try eng.probeReadRate();
        try t.expect(probe.max_bps > 0);
        // Probe on an empty cache restores all slots to empty.
        for (0..gl1.groups.count) |g| {
            for (gl1.caches[g].ready) |r| try t.expect(!r);
        }

        const bounced_before = eng.fillStats().bytes_bounced;
        try eng.warmCache();
        try t.expect(eng.bulk_bytes_read > 0);
        try t.expectEqual(bounced_before, eng.fillStats().bytes_bounced);
        try expectReadySlotsHoldTheirExperts(&eng, source_file);
        for ([_]u16{ 1, 2 }) |li| {
            const gl = eng.layers[li].grouped.?;
            // 2 slots in group 0 (experts 0, 1) and 1 slot in group 1 (expert 4).
            try t.expect(gl.caches[0].expert_to_slot[0] >= 0 and gl.caches[0].ready[@intCast(gl.caches[0].expert_to_slot[0])]);
            try t.expect(gl.caches[0].expert_to_slot[1] >= 0 and gl.caches[0].ready[@intCast(gl.caches[0].expert_to_slot[1])]);
            try t.expect(gl.caches[1].expert_to_slot[0] >= 0 and gl.caches[1].ready[@intCast(gl.caches[1].expert_to_slot[0])]);
            // Hits without any SSD read.
            const before = eng.fill_bytes_total;
            var hit = try eng.prepareHost(li, &.{ 0, 1, 4 });
            hit.deinit();
            try t.expectEqual(before, eng.fill_bytes_total);
        }
    }

    // 2. Async bulk warm path (startAsyncWarmCache + warmCache).
    {
        var eng = try Engine.initWithOptions(t.allocator, path, geometry, streamed_budget, s, .{ .layout = .exl3_k4 });
        defer eng.deinit();
        try eng.startAsyncWarmCache();
        try eng.warmCache();
        try t.expect(eng.bulk_bytes_read > 0);
        try expectReadySlotsHoldTheirExperts(&eng, source_file);
    }

    // 3. Per-layer warmCache fallback loop (canBulkFillGrouped() == false via tile_major on a non-pair-major fixture).
    {
        var eng = try Engine.initWithOptions(t.allocator, path, geometry, streamed_budget, s, .{ .layout = .exl3_k4, .tile_major = true });
        defer eng.deinit();
        try t.expect(!eng.canBulkFillGrouped());
        try eng.warmCache();
        try t.expectEqual(@as(u64, 0), eng.bulk_bytes_read);
        for ([_]u16{ 1, 2 }) |li| {
            const before = eng.fill_bytes_total;
            var hit = try eng.prepareHost(li, &.{ 0, 1, 4 });
            hit.deinit();
            try t.expectEqual(before, eng.fill_bytes_total);
        }
    }
}

test "expert stream: warm_cache_only clamps uncached picks per rate group with zero SSD fills and restores normal fills when off" {
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try writeGroupedExl3FixtureWith(tmp.dir, 4);
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = buf[0..try tmp.dir.realPath(t.io, &buf)];
    const source_file = try tmp.dir.readFileAlloc(t.io, "grouped.safetensors", t.allocator, .limited(2 << 20));
    defer t.allocator.free(source_file);

    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const geometry: Geometry = .{
        .layers = 3,
        .experts = 8,
        .hidden = 128,
        .intermediate = 128,
        .first_moe_layer = 1,
        .exl3_n = 48,
        .union_within_cache = true,
    };
    const whole = blk: {
        var resident = try Engine.initWithOptions(t.allocator, path, geometry, 64 << 20, s, .{ .layout = .exl3_k4, .defer_resident_load = true });
        defer resident.deinit();
        break :blk resident.plan.cache_bytes;
    };
    const streamed_budget = whole / 2;

    // 1. Grouped union_within_cache engine: clamping keeps every pick inside its rate-group pool with 0 SSD reads.
    {
        var eng = try Engine.initWithOptions(t.allocator, path, geometry, streamed_budget, s, .{ .layout = .exl3_k4 });
        defer eng.deinit();
        try eng.warmCache();

        eng.setWarmCacheOnly(true);
        defer eng.setWarmCacheOnly(false);

        const all_experts = [_]u16{ 0, 1, 2, 3, 4, 5, 6, 7 };
        for ([_]u16{ 1, 2 }) |li| {
            const gl = eng.layers[li].grouped.?;
            const fill_before = eng.fill_bytes_total;
            const misses_before = eng.layers[li].stats.misses;
            var prep = try eng.prepareHost(li, &all_experts);
            defer prep.deinit();
            try t.expectEqual(fill_before, eng.fill_bytes_total);
            try t.expectEqual(misses_before, eng.layers[li].stats.misses);
            try t.expect(!prep.workspace);
            for (all_experts, prep.remapped) |orig, slot| {
                const g = gl.groups.groupOf(orig);
                const lo = gl.slot_base[g];
                const hi = lo + gl.slots[g];
                try t.expect(slot >= lo and slot < hi);
                try t.expect(gl.caches[g].ready[slot - lo]);
            }
            // Already-cached experts keep their exact slots.
            try t.expectEqual(@as(u16, @intCast(gl.slot_base[0] + @as(u32, @intCast(gl.caches[0].expert_to_slot[0])))), prep.remapped[0]);
            try t.expectEqual(@as(u16, @intCast(gl.slot_base[0] + @as(u32, @intCast(gl.caches[0].expert_to_slot[1])))), prep.remapped[1]);
            try t.expectEqual(@as(u16, @intCast(gl.slot_base[1] + @as(u32, @intCast(gl.caches[1].expert_to_slot[0])))), prep.remapped[4]);
        }
        try expectReadySlotsHoldTheirExperts(&eng, source_file);

        // Out-of-range expert ids are still rejected instead of clamped to a cached expert.
        try t.expectError(error.ExpertOutOfRange, eng.prepareHost(1, &.{8}));

        // Speculative route map rejects uncached picks even after clamping, and matches when all picks are ready.
        const spec = (try eng.specGrouped(1)).?;
        var mixed = try eng.prepareHost(1, &.{ 0, 2, 4 });
        try t.expect(!cache_mod.specMatches(spec.host, &.{ 0, 2, 4 }, mixed.remapped, mixed.workspace));
        mixed.deinit();
        var hit_only = try eng.prepareHost(1, &.{ 0, 1, 4 });
        try t.expect(cache_mod.specMatches(spec.host, &.{ 0, 1, 4 }, hit_only.remapped, hit_only.workspace));
        hit_only.deinit();

        // Background prefetch is suppressed while warm_cache_only is enabled and resumes when disabled.
        try eng.startPrefetch(PrefetchCredit.unmetered);
        const pf = eng.prefetcher.?;
        const queued_before = pf.jobs_queued.load(.monotonic);
        eng.prefetch(1, &.{ 2, 5 }, &.{ 2, 1 }, 1, 2, 2);
        try t.expectEqual(queued_before, pf.jobs_queued.load(.monotonic));
        eng.setWarmCacheOnly(false);
        eng.prefetch(1, &.{ 2, 5 }, &.{ 2, 1 }, 1, 2, 2);
        eng.prefetchWait(1);
        try t.expect(pf.jobs_queued.load(.monotonic) > queued_before);
        eng.setWarmCacheOnly(true);

        // Turning warm_cache_only off resumes normal SSD fills.
        eng.setWarmCacheOnly(false);
        const fill_before = eng.fill_bytes_total;
        var miss = try eng.prepareHost(1, &.{ 3, 6 });
        miss.deinit();
        try t.expect(eng.fill_bytes_total > fill_before);
    }

    // 2. Grouped engine with union workspace (`prepareHostWide`, `prepareHostStaged`, `prepareHostStagedRanged`):
    //    warm_cache_only avoids union spill and SSD reads.
    {
        var geo_union = geometry;
        geo_union.union_within_cache = false;
        var eng = try Engine.initWithOptions(t.allocator, path, geo_union, streamed_budget, s, .{ .layout = .exl3_k4 });
        defer eng.deinit();
        try eng.warmCache();

        eng.setWarmCacheOnly(true);
        defer eng.setWarmCacheOnly(false);

        const fill_before = eng.fill_bytes_total;
        {
            var wide_prep = try eng.prepareHostWide(1, &.{ 0, 1, 2, 3, 4, 5, 6, 7 });
            defer wide_prep.deinit();
            try t.expectEqual(fill_before, eng.fill_bytes_total);
            try t.expect(!wide_prep.workspace);
        }

        {
            var staged_prep = try eng.prepareHostStaged(1, &.{ 0, 1, 2, 3, 4, 5, 6, 7 });
            defer staged_prep.deinit();
            try t.expect(!staged_prep.workspace);
            try t.expectEqual(@as(u64, 0), staged_prep.staged.?.misses);
            var unused_ctx: u8 = 0;
            try eng.fillStaged(&staged_prep, &unused_ctx, Engine.noReady);
            try t.expectEqual(fill_before, eng.fill_bytes_total);
        }

        {
            var ranged_prep = try eng.prepareHostStagedRanged(1, &.{ 0, 1, 2, 3, 4, 5, 6, 7 });
            defer ranged_prep.deinit();
            try t.expect(!ranged_prep.workspace);
            try t.expectEqual(@as(u64, 0), ranged_prep.staged.?.misses);
            try eng.stageScales(&ranged_prep);
            for (0..ranged_prep.staged.?.groups) |g| try eng.stageGroup(&ranged_prep, g);
            _ = try eng.stageBankOn(&ranged_prep, eng.s);
            try eng.stageEnd(&ranged_prep);
            try t.expectEqual(fill_before, eng.fill_bytes_total);
        }
    }

    // 3. Unwarmed (empty) cache under warm_cache_only falls back cleanly to normal fill without panic.
    {
        var eng = try Engine.initWithOptions(t.allocator, path, geometry, streamed_budget, s, .{ .layout = .exl3_k4 });
        defer eng.deinit();
        eng.setWarmCacheOnly(true);
        defer eng.setWarmCacheOnly(false);
        const fill_before = eng.fill_bytes_total;
        var prep = try eng.prepareHost(1, &.{ 0, 4 });
        prep.deinit();
        try t.expect(eng.fill_bytes_total > fill_before);
    }

    // 4. Non-grouped GroupCache clamping spreads uncached ids across ready experts, preserves empty fallback,
    //    and rejects out-of-range expert ids.
    {
        var cache = try GroupCache.init(t.allocator, 2, 6);
        defer cache.deinit();
        var dst: [6]u16 = undefined;
        const src = [_]u16{ 0, 1, 2, 3, 4, 5 };
        // Empty cache -> unchanged, and out-of-range fails.
        try cache_mod.clampCacheToReady(t.allocator, &cache, &src, &dst);
        try t.expectEqualSlices(u16, &src, &dst);
        try t.expectError(error.ExpertOutOfRange, cache_mod.clampCacheToReady(t.allocator, &cache, &.{6}, dst[0..1]));
        // Mark experts 1 and 4 ready.
        cache.slot_to_expert[0] = 1;
        cache.expert_to_slot[1] = 0;
        cache.ready[0] = true;
        cache.slot_to_expert[1] = 4;
        cache.expert_to_slot[4] = 1;
        cache.ready[1] = true;
        try cache_mod.clampCacheToReady(t.allocator, &cache, &src, &dst);
        try t.expectEqual(@as(u16, 1), dst[1]);
        try t.expectEqual(@as(u16, 4), dst[4]);
        for (dst) |e| try t.expect(e == 1 or e == 4);
        // Deterministic spread hits both ready experts across uncached ids.
        try t.expect(dst[0] != dst[3]);
        try t.expectError(error.ExpertOutOfRange, cache_mod.clampCacheToReady(t.allocator, &cache, &.{6}, dst[0..1]));
    }
}

test "expert stream: FillWaitHook bypasses when idle and yields hosted ticks during runFill while excluding hosted_ns from fill_ns and wall_ns" {
    const t = std.testing;
    try mlx.requireGpu();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try writeGroupedExl3FixtureWith(tmp.dir, 4);
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = buf[0..try tmp.dir.realPath(t.io, &buf)];
    const source_file = try tmp.dir.readFileAlloc(t.io, "grouped.safetensors", t.allocator, .limited(2 << 20));
    defer t.allocator.free(source_file);

    const was_enabled = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer {
        mlx.engine.close();
        mlx.engine.enabled = was_enabled;
    }
    const s = mlx.engine.stream();
    const geometry: Geometry = .{
        .layers = 3,
        .experts = 8,
        .hidden = 128,
        .intermediate = 128,
        .first_moe_layer = 1,
        .exl3_n = 48,
        .union_within_cache = true,
    };
    const whole = blk: {
        var resident = try Engine.initWithOptions(t.allocator, path, geometry, 64 << 20, s, .{ .layout = .exl3_k4, .defer_resident_load = true });
        defer resident.deinit();
        break :blk resident.plan.cache_bytes;
    };
    var eng = try Engine.initWithOptions(t.allocator, path, geometry, whole / 2, s, .{ .layout = .exl3_k4 });
    defer eng.deinit();

    // Mount a tiny shared wide arena so `core.beginWide()` is suspendable during fill waits.
    try core.arenaFor(.{ .g = 256 << 10, .h = 64 << 10, .replicas = 2, .alignment = 256 });
    defer core.arenaRelease() catch {};

    // 1. Hook armed with has_ready == false: zero yield calls, synchronous path runs untouched.
    const IdleCtx = struct {
        has_calls: u64 = 0,
        yield_calls: u64 = 0,
        fn hasReady(p: *anyopaque, _: usize) bool {
            const self: *@This() = @ptrCast(@alignCast(p));
            self.has_calls += 1;
            return false;
        }
        fn yieldTick(p: *anyopaque, _: usize) ?u64 {
            const self: *@This() = @ptrCast(@alignCast(p));
            self.yield_calls += 1;
            return 1_000_000;
        }
    };
    {
        var idle: IdleCtx = .{};
        const guard = armFillWaitHook(.{
            .ctx = &idle,
            .host_model = 0x1111,
            .has_ready = IdleCtx.hasReady,
            .yield_tick = IdleCtx.yieldTick,
        });
        defer guard.end();
        try core.beginWide();
        defer core.abortWide();
        var prep = try eng.prepareHost(1, &.{ 0, 1 });
        prep.deinit();
        try t.expect(idle.has_calls > 0);
        try t.expectEqual(@as(u64, 0), idle.yield_calls);
        try t.expectEqual(@as(u64, 0), eng.hosted_ticks_total.load(.acquire));
    }
    try t.expectEqual(@as(?FillWaitHook, null), activeFillWaitHook());

    // 2. Hook armed with has_ready == true and FillPool.job_hook holding the read open until 2 hosted ticks run,
    //    then waiting an extra 15ms so hosted work is strictly overlapped (`hosted_ns <= fill_ns`, 0 overshoot).
    const ActiveCtx = struct {
        var gate_release: std.atomic.Value(bool) = .init(false);
        var post_release_sleep_ms: std.atomic.Value(u64) = .init(0);
        var tick_sleep_ms: u64 = 0;
        ticks: u64 = 0,
        max_ticks: u64 = 2,
        overshoot_ns: u64 = 0,
        saw_suspended: bool = true,
        saw_hook_cleared: bool = true,
        saw_gemm_detached: bool = true,
        host_model_seen: usize = 0,

        fn holdJob(_: *io_mod.FillPool, idx: usize) void {
            if (idx != 0) return;
            var spins: usize = 0;
            while (!gate_release.load(.acquire) and spins < 500) : (spins += 1) {
                var ts: std.c.timespec = .{ .sec = 0, .nsec = 1_000_000 };
                _ = std.c.nanosleep(&ts, null);
            }
            const extra = post_release_sleep_ms.load(.acquire);
            if (extra > 0) {
                var ts: std.c.timespec = .{ .sec = 0, .nsec = @intCast(extra * std.time.ns_per_ms) };
                _ = std.c.nanosleep(&ts, null);
            }
        }
        fn hasReady(p: *anyopaque, _: usize) bool {
            const self: *@This() = @ptrCast(@alignCast(p));
            return self.ticks < self.max_ticks;
        }
        fn yieldTick(p: *anyopaque, host_model: usize) ?u64 {
            const self: *@This() = @ptrCast(@alignCast(p));
            self.host_model_seen = host_model;
            if (!core.isSuspended()) self.saw_suspended = false;
            if (activeFillWaitHook() != null) self.saw_hook_cleared = false;
            // Opening a fresh GemmScope inside hosted tick succeeds only because suspended GemmScope was detached!
            if (sushi_exl3.linear.GemmScope.begin()) |gs| {
                gs.end();
            } else |_| {
                self.saw_gemm_detached = false;
            }
            // Mutate decode params inside hosted tick; outer decode params must be restored on resume.
            sushi_exl3.kernels.setDecodeParams(.{ .codebook = .pair1, .window = .w16 });
            self.ticks += 1;
            if (self.ticks >= self.max_ticks) gate_release.store(true, .release);
            if (tick_sleep_ms > 0) {
                var ts: std.c.timespec = .{ .sec = 0, .nsec = @intCast(tick_sleep_ms * std.time.ns_per_ms) };
                _ = std.c.nanosleep(&ts, null);
                return tick_sleep_ms * std.time.ns_per_ms;
            }
            // Report 5 ms hosted tick (independent of SSD fill_ns).
            return 5 * std.time.ns_per_ms;
        }
        fn noteOvershoot(p: *anyopaque, ns: u64) void {
            const self: *@This() = @ptrCast(@alignCast(p));
            self.overshoot_ns +|= ns;
        }
    };
    ActiveCtx.gate_release.store(false, .release);
    ActiveCtx.post_release_sleep_ms.store(15, .release);
    ActiveCtx.tick_sleep_ms = 0;
    eng.io_pool.?.job_hook = ActiveCtx.holdJob;
    defer eng.io_pool.?.job_hook = null;

    var active_ctx: ActiveCtx = .{};
    const guard = armFillWaitHook(.{
        .ctx = &active_ctx,
        .host_model = 0x2222,
        .has_ready = ActiveCtx.hasReady,
        .yield_tick = ActiveCtx.yieldTick,
        .note_overshoot = ActiveCtx.noteOvershoot,
    });
    defer guard.end();

    const outer_decode: @TypeOf(sushi_exl3.kernels.activeDecode()) = .{ .codebook = .alpha, .window = .w15 };
    sushi_exl3.kernels.setDecodeParams(outer_decode);
    defer sushi_exl3.kernels.setDecodeParams(.mul1);

    eng.beginForward();
    try core.beginWide();
    {
        defer core.abortWide();
        const outer_gs = try sushi_exl3.linear.GemmScope.begin();
        defer outer_gs.end();
        // Evict/miss experts 2, 3 on layer 1 to force an SSD fill through `runFill`.
        var prep = try eng.prepareHost(1, &.{ 2, 3 });
        prep.deinit();
        // Verify suspended context, GemmScope, decode params, and hook are restored intact.
        try t.expect(!core.isSuspended());
        try t.expect(activeFillWaitHook() != null);
        try t.expectEqual(outer_decode, sushi_exl3.kernels.activeDecode());
    }
    eng.finishForward(4);

    try t.expectEqual(@as(u64, 2), active_ctx.ticks);
    try t.expectEqual(@as(usize, 0x2222), active_ctx.host_model_seen);
    try t.expect(active_ctx.saw_suspended);
    try t.expect(active_ctx.saw_hook_cleared);
    try t.expect(active_ctx.saw_gemm_detached);
    try t.expectEqual(@as(u64, 2), eng.hosted_ticks_total.load(.acquire));
    try t.expectEqual(@as(u64, 10 * std.time.ns_per_ms), eng.hosted_ns_total);
    try t.expectEqual(@as(u64, 10 * std.time.ns_per_ms), eng.breakdown().hosted_ns);
    // Overlapped case (`hosted_ns <= fill_ns`): 0 overshoot, wall_ns >= fill_ns, fill_wait_ns >= fill_ns.
    try t.expectEqual(@as(u64, 0), active_ctx.overshoot_ns);
    try t.expectEqual(@as(u64, 0), eng.hosted_overshoot_ns_forward);
    try t.expect(eng.breakdown().wall_ns >= eng.breakdown().fill_ns);
    try t.expect(eng.layers[1].stats.fill_wait_ns >= eng.layers[1].stats.fill_ns);

    // 3. Overshot case (`hosted_ns > fill_ns`): hosted tick sleeps 25ms after releasing the fast SSD read.
    //    Overshoot must be > 0, reported via `note_overshoot`, subtracted from `wall_ns`, while `wall_ns >= fill_ns`.
    ActiveCtx.gate_release.store(false, .release);
    ActiveCtx.post_release_sleep_ms.store(0, .release);
    ActiveCtx.tick_sleep_ms = 25;
    active_ctx = .{ .max_ticks = 1 };

    eng.beginForward();
    try core.beginWide();
    {
        defer core.abortWide();
        var prep = try eng.prepareHost(1, &.{ 4, 5 });
        prep.deinit();
    }
    eng.finishForward(4);

    try t.expectEqual(@as(u64, 1), active_ctx.ticks);
    try t.expect(active_ctx.overshoot_ns > 0);
    try t.expectEqual(active_ctx.overshoot_ns, eng.hosted_overshoot_ns_forward);
    try t.expect(eng.breakdown().wall_ns >= eng.breakdown().fill_ns);
    try t.expect(eng.layers[1].stats.fill_wait_ns >= eng.layers[1].stats.fill_ns + active_ctx.overshoot_ns);
    try t.expectEqual(@as(u64, 3), eng.hosted_ticks_total.load(.acquire));
    try expectReadySlotsHoldTheirExperts(&eng, source_file);
}

test "expert stream hit-only host route on OneSlotPools makes at most 1 allocation and zero scratch resizes" {
    const t = std.testing;
    var failing = std.testing.FailingAllocator.init(t.allocator, .{});
    var fx: OneSlotPools = undefined;
    try fx.open(failing.allocator());
    defer fx.close();

    var first = try fx.eng.prepareHost(1, &.{ 1, 3 });
    first.deinit();

    const allocs_before = failing.alloc_index;
    const resizes_before = failing.resize_index;
    var second = try fx.eng.prepareHost(1, &.{ 1, 3 });
    const alloc_delta = failing.alloc_index - allocs_before;
    const resize_delta = failing.resize_index - resizes_before;
    defer second.deinit();

    try t.expect(!second.workspace);
    try t.expectEqual(@as(usize, 1), alloc_delta);
    try t.expectEqual(@as(usize, 0), resize_delta);
}

test "expert stream GroupCache.resolveInto skips union_slots and remapped when !workspace or !write_remapped and remaps partial-group union/borrowed routes" {
    const t = std.testing;
    // 1. resolveInto skips union_slots memset and remapped when !workspace or !write_remapped,
    //    populates remapped when workspace and write_remapped, and leaves the cache untouched on ExpertOutOfRange.
    {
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

    // 2. Partial-group overflow in prepareGrouped (group 0 overflows, group 1 fits -> use_union == true while
    //    group 1's resolution has !workspace) skips scratch.remapped and remaps correctly via RouteScratch,
    //    and prepareBorrowed remaps cleanly via RouteScratch.
    {
        var fx: OneSlotPools = undefined;
        try fx.open(t.allocator);
        defer fx.close();

        const gl = fx.eng.layers[1].grouped.?;
        // Route {0, 1, 2}: group 0 has {0, 1} (overflows 1 slot), group 1 has {2} (fits 1 slot).
        {
            var partial = try fx.eng.prepareHost(1, &.{ 0, 1, 2 });
            defer partial.deinit();
            try t.expect(partial.workspace);
            try t.expectEqual(@as(usize, 0), fx.eng.route_scratch.remapped.items.len);
            try t.expectEqualSlices(u16, &.{ @intCast(gl.union_base[0] + 0), @intCast(gl.union_base[0] + 1), @intCast(gl.union_base[1] + 0) }, partial.remapped);
        }
        fx.eng.drainPendingReaders();

        // Borrow layer 1 and verify prepareBorrowed uses RouteScratch cleanly.
        _ = try fx.eng.borrowLayer(1);
        var borrowed = try fx.eng.prepareHost(1, &.{ 0, 2, 1, 2 });
        defer borrowed.deinit();
        try t.expect(borrowed.workspace);
        try t.expectEqualSlices(u16, &.{ @intCast(gl.union_base[0] + 0), @intCast(gl.union_base[1] + 0), @intCast(gl.union_base[0] + 1), @intCast(gl.union_base[1] + 0) }, borrowed.remapped);
    }
}

test "expert stream bf16_split skips dense prefix and trailing dense layer, imports three slabs, and reads back exact bytes" {
    const t = std.testing;
    try mlx.requireGpu();
    const expert_store_mod = @import("expert_store.zig");

    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    // 5 layers: dense prefix layer 0, MoE layers 1..3, trailing dense layer 4.
    const geometry = Geometry{
        .layers = 5,
        .experts = 4,
        .hidden = 32,
        .intermediate = 16,
        .first_moe_layer = 1,
        .last_moe_layer_excl = 4,
    };
    const raw = try expert_store_mod.writeTinyBf16SplitCheckpoint(t.allocator, tmp.dir, geometry);
    defer t.allocator.free(raw);

    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = path_buf[0..try tmp.dir.realPath(t.io, &path_buf)];
    const per_expert = try plan_mod.expertBytesFor(t.allocator, path, geometry, .bf16_split);
    try t.expectEqual(@as(u64, 3 * 16 * 32 * 2), per_expert);

    // 2 slots per active MoE layer (3 active layers -> 6 slots total + 1 union workspace).
    var engine = try Engine.initWithOptions(t.allocator, path, geometry, 3 * 2 * per_expert, mlx.gpuStream(), .{
        .io_workers = 1,
        .bounce_size = 1 << 20,
        .layout = .bf16_split,
    });
    defer engine.deinit();

    // 3 active layers * 3 slabs + 1 union set * 3 slabs = 12 slab imports; layers 0 and 4 have no slabs.
    try t.expectEqual(@as(u64, 12), engine.slab_imports);
    try t.expect(!engine.layers[0].active);
    try t.expectEqual(@as(usize, 0), engine.layers[0].slabs.len);
    try t.expect(!engine.layers[4].active);
    try t.expectEqual(@as(usize, 0), engine.layers[4].slabs.len);
    for ([_]u16{ 1, 2, 3 }) |l| {
        try t.expect(engine.layers[l].active);
        try t.expectEqual(@as(usize, quant.component_count), engine.layers[l].slabs.len);
    }
    try expectError(error.ExpertLayerAbsent, engine.prepareHost(0, &.{0}));
    try expectError(error.ExpertLayerAbsent, engine.prepareHost(4, &.{0}));
    try expectError(error.ExpertLayerAbsent, engine.prepareDry(0, &.{0}, false));
    try expectError(error.ExpertLayerAbsent, engine.prepareDry(4, &.{0}, false));

    // Cache-resident route on layer 2: exact 3 present BF16 operands, scales/biases null, bytes identical to shard.
    {
        var prepared = try engine.prepareHost(2, &.{ 1, 3 });
        defer prepared.deinit();
        try t.expect(prepared.quantized);
        try t.expect(!prepared.workspace);
        for (0..quant.component_count) |ci| {
            const c: quant.Component = @fromBackingInt(@intCast(ci));
            const operand = prepared.quantOperand(c);
            if (quant.partOf(c) == .weight) {
                try t.expect(operand.ctx != null);
                try t.expect(engine.layers[2].slabs[ci].present);
                for ([_]usize{ 0, 1 }) |idx| {
                    const eid: u16 = if (idx == 0) 1 else 3;
                    const slot = prepared.remapped[idx];
                    const span_v = engine.store.spanAt(2, eid, ci);
                    try t.expectEqualSlices(u8, raw[@intCast(span_v.offset)..][0..@intCast(span_v.len)], engine.cacheSlotBytesAt(2, slot, ci));
                }
            } else {
                try t.expect(operand.ctx == null);
                try t.expect(!engine.layers[2].slabs[ci].present);
            }
        }
    }

    // Overflow route (3 distinct experts > 2 cache slots) uses union workspace cleanly and preserves bytes.
    {
        var wide = try engine.prepareHost(3, &.{ 0, 2, 3 });
        defer wide.deinit();
        try t.expect(wide.quantized);
        try t.expect(wide.workspace);
        for ([_]quant.Component{ .gate_w, .up_w, .down_w }) |c| {
            const ci = @backingInt(c);
            try t.expect(wide.quantOperand(c).ctx != null);
            const shape = mlx.getShape(wide.quantOperand(c));
            try t.expectEqual(@as(usize, 3), shape.len);
            try t.expectEqual(@as(c_int, 4), shape[0]);
            for ([_]u16{ 0, 2, 3 }, 0..) |eid, idx| {
                const slot = wide.remapped[idx];
                const span_v = engine.store.spanAt(3, eid, ci);
                const got = engine.union_slabs[ci].slotBytes(slot);
                try t.expectEqualSlices(u8, raw[@intCast(span_v.offset)..][0..@intCast(span_v.len)], got);
            }
        }
    }

    // Dry planning works for both cache and workspace modes with zero SSD fills.
    const fills_before = engine.fill_experts_total;
    {
        var dry_cache = try engine.prepareDry(1, &.{ 0, 2 }, false);
        defer dry_cache.deinit();
        try t.expect(dry_cache.quantized);
        try t.expect(!dry_cache.workspace);
        try t.expect(dry_cache.quantOperand(.gate_w).ctx != null);
        try t.expect(dry_cache.quantOperand(.up_w).ctx != null);
        try t.expect(dry_cache.quantOperand(.down_w).ctx != null);
        try t.expect(dry_cache.quantOperand(.gate_s).ctx == null);
    }
    {
        var dry_ws = try engine.prepareDry(1, &.{ 0, 1, 2 }, true);
        defer dry_ws.deinit();
        try t.expect(dry_ws.quantized);
        try t.expect(dry_ws.workspace);
        try t.expect(dry_ws.quantOperand(.down_w).ctx != null);
    }
    try t.expectEqual(fills_before, engine.fill_experts_total);
}

test "expert stream: visit schedule isolates per-visit speculative picks and prefetches repeated layers without thrashing" {
    const t = std.testing;
    var pools: OneSlotPools = undefined;
    try pools.open(t.allocator);
    defer pools.close();
    const eng = &pools.eng;

    // Default (visit_layers == null): 1:1 with physical layers, zero visit_spec allocations.
    try t.expectEqual(@as(?[]u16, null), eng.visit_layers);
    try t.expectEqual(@as(usize, 0), eng.visit_spec.entries.len);
    try t.expectEqual(@as(usize, 3), eng.visitCount());
    try t.expectEqual(@as(?u16, 1), eng.visitLayer(1));
    try t.expectEqual(@as(?u16, null), eng.visitLayer(3));
    try t.expectEqual(@as(usize, 2), eng.prefetchTargets(1));

    // Invalid physical layer or > 65536 visits in schedule is refused without mutating state.
    try expectError(error.InvalidVisitSchedule, eng.setVisitSchedule(&.{ 0, 1, 9 }));
    const too_many = try t.allocator.alloc(u16, @as(usize, std.math.maxInt(u16)) + 2);
    defer t.allocator.free(too_many);
    @memset(too_many, 0);
    try expectError(error.InvalidVisitSchedule, eng.setVisitSchedule(too_many));
    try t.expectEqual(@as(?[]u16, null), eng.visit_layers);

    // Install repeated-layer visit schedule: physical layers 1 and 2 each run twice.
    const sched = [_]u16{ 0, 1, 2, 1, 2 };
    try eng.setVisitSchedule(&sched);
    try t.expectEqual(@as(usize, 5), eng.visitCount());
    try t.expectEqual(@as(?u16, 1), eng.visitLayer(1));
    try t.expectEqual(@as(?u16, 1), eng.visitLayer(3));
    try t.expectEqual(@as(usize, 4), eng.prefetchTargets(1));
    // With lead = 2 only visit 0 -> visit 2 (L2) avoids active-layer collision.
    try t.expectEqual(@as(usize, 1), eng.prefetchTargets(2));

    // Record distinct speculative picks for L1 pass 0 (visit 1) vs L1 pass 1 (visit 3).
    eng.recordVisitPicks(1, &.{0}, &.{0.9}, 1, 1);
    eng.recordVisitPicks(3, &.{2}, &.{0.8}, 1, 1);
    try t.expectEqualSlices(u16, &.{0}, eng.visitSpecPicks(1).?.candidates());
    try t.expectEqualSlices(u16, &.{2}, eng.visitSpecPicks(3).?.candidates());

    // Lookahead prefetch from visit 0 loads pass 0's pick (expert 0) into L1;
    // lookahead from visit 2 loads pass 1's distinct pick (expert 2) into L1.
    try eng.startPrefetch(PrefetchCredit.unmetered);
    const l_pass0 = eng.prefetchFromVisitCache(0, 1, 1);
    try t.expectEqual(@as(?u16, 1), l_pass0);
    eng.prefetchWaitVisit(1);
    const gl1 = eng.layers[1].grouped.?;
    try t.expect(gl1.caches[gl1.groups.groupOf(0)].expert_to_slot[0 - gl1.groups.base[gl1.groups.groupOf(0)]] >= 0);

    const l_pass1 = eng.prefetchFromVisitCache(2, 1, 1);
    try t.expectEqual(@as(?u16, 1), l_pass1);
    eng.prefetchWaitVisit(3);
    try t.expect(gl1.caches[gl1.groups.groupOf(2)].expert_to_slot[2 - gl1.groups.base[gl1.groups.groupOf(2)]] >= 0);

    // Clearing the schedule frees visit_layers & visit_spec cleanly and restores 1:1 behavior.
    try eng.setVisitSchedule(null);
    try t.expectEqual(@as(?[]u16, null), eng.visit_layers);
    try t.expectEqual(@as(usize, 0), eng.visit_spec.entries.len);
    try t.expectEqual(@as(usize, 3), eng.visitCount());
    try t.expectEqual(@as(usize, 2), eng.prefetchTargets(1));
}

test "expert stream: bf16_fused cachePenalty and cachePenaltyHost score cached vs uncached experts" {
    const t = std.testing;
    const cpu = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(cpu);
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const raw = try fixtures.writeTinyExpertCheckpoint(t.allocator, tmp.dir, 6, 32, 16);
    defer t.allocator.free(raw);
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = path_buf[0..try tmp.dir.realPath(t.io, &path_buf)];
    const geom: Geometry = .{ .layers = 1, .experts = 6, .hidden = 32, .intermediate = 16 };
    const per_expert = try plan_mod.expertBytes(2 * geom.intermediate, geom.hidden, geom.intermediate);
    const bias: f32 = 0.5;
    const saved_tol = plan_mod.pick_tolerance;
    defer plan_mod.pick_tolerance = saved_tol;
    plan_mod.pick_tolerance = 0;

    // Non-resident bf16_fused engine (2 slots of 6 experts): warmCache fills 1 slot (expert 0).
    var eng = try Engine.initWithOptions(t.allocator, path, geom, 2 * per_expert, cpu, .{
        .io_workers = 1,
        .bounce_size = 1 << 20,
        .layout = .bf16_fused,
        .cache_bias = bias,
    });
    defer eng.deinit();
    try t.expect(eng.store.quantized == null);
    try t.expect(!eng.plan.resident);
    try eng.warmCache();

    var host_pen: [6]f32 = undefined;
    try t.expect(try eng.cachePenaltyHost(0, &host_pen));
    try t.expectEqualSlices(f32, &.{ 0, -bias, -bias, -bias, -bias, -bias }, &host_pen);

    const gpu_pen = (try eng.cachePenalty(0)) orelse return error.TestUnexpectedResult;
    try mlx.check(mlx.mlx_array_eval(gpu_pen));
    try t.expectEqualSlices(f32, &host_pen, mlx.mlx_array_data_float32(gpu_pen).?[0..6]);

    // Filling expert 3 into the second slot updates both host and GPU penalties.
    var prep = try eng.prepareHost(0, &.{3});
    prep.deinit();
    eng.drainPendingReaders();
    try t.expect(try eng.cachePenaltyHost(0, &host_pen));
    try t.expectEqualSlices(f32, &.{ 0, -bias, -bias, 0, -bias, -bias }, &host_pen);
    const gpu_pen2 = (try eng.cachePenalty(0)) orelse return error.TestUnexpectedResult;
    try mlx.check(mlx.mlx_array_eval(gpu_pen2));
    try t.expectEqualSlices(f32, &host_pen, mlx.mlx_array_data_float32(gpu_pen2).?[0..6]);

    // Pick tolerance and bias == 0 both turn off the penalty.
    plan_mod.pick_tolerance = 0.2;
    try t.expect((try eng.cachePenalty(0)) == null);
    try t.expect(!try eng.cachePenaltyHost(0, &host_pen));
    plan_mod.pick_tolerance = 0;
    eng.cache_bias = 0;
    try t.expect((try eng.cachePenalty(0)) == null);
    try t.expect(!try eng.cachePenaltyHost(0, &host_pen));

    // Resident bf16_fused engine never applies cache bias.
    var res_geom = geom;
    res_geom.shape.all_bytes = 6 * per_expert;
    var res = try Engine.initWithOptions(t.allocator, path, res_geom, 6 * per_expert, cpu, .{
        .io_workers = 1,
        .bounce_size = 1 << 20,
        .layout = .bf16_fused,
        .cache_bias = bias,
    });
    defer res.deinit();
    try t.expect(res.plan.resident);
    try t.expect((try res.cachePenalty(0)) == null);
    try t.expect(!try res.cachePenaltyHost(0, &host_pen));
}

test "expert stream: Cooler fixSpecMaps pins bf16_fused spec_pen in place only when bias is active and non-resident" {
    const t = std.testing;
    try mlx.requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer mlx.engine.enabled = was;
    const s = mlx.engine.stream();

    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const raw = try fixtures.writeTinyExpertCheckpoint(t.allocator, tmp.dir, 6, 32, 16);
    defer t.allocator.free(raw);
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = path_buf[0..try tmp.dir.realPath(t.io, &path_buf)];
    const geom: Geometry = .{ .layers = 1, .experts = 6, .hidden = 32, .intermediate = 16 };
    const per_expert = try plan_mod.expertBytes(2 * geom.intermediate, geom.hidden, geom.intermediate);
    const bias: f32 = 0.5;
    const saved_tol = plan_mod.pick_tolerance;
    defer plan_mod.pick_tolerance = saved_tol;
    plan_mod.pick_tolerance = 0;

    // 1. Active bias + non-resident bf16_fused: fixSpecMaps pins spec_pen and subsequent cachePenalty updates in place.
    var eng = try Engine.initWithOptions(t.allocator, path, geom, 2 * per_expert, s, .{
        .io_workers = 1,
        .bounce_size = 1 << 20,
        .layout = .bf16_fused,
        .cache_bias = bias,
    });
    defer eng.deinit();
    try eng.warmCache();
    try eng.fixSpecMaps();
    try t.expect(eng.layers[0].spec_fixed);
    try t.expect(eng.layers[0].spec_pen.ctx != null);
    try t.expect(eng.layers[0].spec_pen_idle.ctx != null);
    const pen1 = (try eng.cachePenalty(0)) orelse return error.TestUnexpectedResult;
    const pen_ctx = pen1.ctx;
    const pen_idle_ctx = eng.layers[0].spec_pen_idle.ctx;
    try t.expect(pen_ctx != pen_idle_ctx);
    try t.expectEqualSlices(f32, &.{ 0, -bias, -bias, -bias, -bias, -bias }, std.mem.bytesAsSlice(f32, @as([]align(4) u8, @alignCast(try mlx.engine.hostWritable(pen1)))));

    var prep = try eng.prepareHost(0, &.{3});
    prep.deinit();
    eng.drainPendingReaders();
    const pen2 = blk: {
        mlx.engine.gatePool(.refuse);
        defer mlx.engine.gatePool(.open);
        break :blk (try eng.cachePenalty(0)) orelse return error.TestUnexpectedResult;
    };
    try t.expectEqual(pen_idle_ctx, pen2.ctx);
    try t.expectEqual(pen_ctx, eng.layers[0].spec_pen_idle.ctx);
    try t.expectEqualSlices(f32, &.{ 0, -bias, -bias, 0, -bias, -bias }, std.mem.bytesAsSlice(f32, @as([]align(4) u8, @alignCast(try mlx.engine.hostWritable(pen2)))));

    // 2. bias == 0 on bf16_fused: fixSpecMaps leaves spec_fixed false and allocates no spec_pen.
    var exact = try Engine.initWithOptions(t.allocator, path, geom, 2 * per_expert, s, .{
        .io_workers = 1,
        .bounce_size = 1 << 20,
        .layout = .bf16_fused,
        .cache_bias = 0,
    });
    defer exact.deinit();
    try exact.fixSpecMaps();
    try t.expect(!exact.layers[0].spec_fixed);
    try t.expect(exact.layers[0].spec_pen.ctx == null);

    // 3. Resident bf16_fused with bias > 0: fixSpecMaps leaves spec_fixed false and allocates no spec_pen.
    var res_geom = geom;
    res_geom.shape.all_bytes = 6 * per_expert;
    var res = try Engine.initWithOptions(t.allocator, path, res_geom, 6 * per_expert, s, .{
        .io_workers = 1,
        .bounce_size = 1 << 20,
        .layout = .bf16_fused,
        .cache_bias = bias,
    });
    defer res.deinit();
    try t.expect(res.plan.resident);
    try res.fixSpecMaps();
    try t.expect(!res.layers[0].spec_fixed);
    try t.expect(res.layers[0].spec_pen.ctx == null);
}

test "expert stream isolates lent_total and Engine.hosted_ticks_total on dedicated cache lines" {
    const t = std.testing;
    const cl = std.atomic.cache_line;

    try t.expectEqual(@as(usize, 0), @intFromPtr(&lent_total) % cl);
    try t.expect(@alignOf(Engine) >= cl);
    const ticks_line = @offsetOf(Engine, "hosted_ticks_total") / cl;
    inline for (.{
        "allocator",
        "hosted_ns_forward",
        "hosted_overshoot_ns_forward",
        "hosted_ns_total",
        "fill_ns_total",
        "layers",
        "io_pool",
        "prefetcher",
        "prefill_task",
    }) |field_name| {
        try t.expect(ticks_line != @offsetOf(Engine, field_name) / cl);
    }
}

test "expert stream: loop visit_layers allotment promotes core layer to per-layer resident bypass with exact GPU slot map" {
    const t = std.testing;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try writeGroupedExl3FixtureWith(tmp.dir, 4);
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = path_buf[0..try tmp.dir.realPath(io, &path_buf)];

    const s = mlx.gpuStream();
    const geometry: Geometry = .{ .layers = 3, .experts = 8, .hidden = 128, .intermediate = 128, .first_moe_layer = 1, .exl3_n = 48 };
    const resident_bytes = blk: {
        var full = try Engine.initWithOptions(t.allocator, path, geometry, 64 << 20, s, .{ .layout = .exl3_k4, .defer_resident_load = true });
        defer full.deinit();
        try t.expect(full.plan.resident);
        break :blk full.plan.cache_bytes;
    };
    const streamed_budget = (resident_bytes * 3) / 4;

    // 1. Non-loop (`visit_layers == null`): uniform split keeps both active layers partial and non-resident.
    {
        var non_loop = try Engine.initWithOptions(t.allocator, path, geometry, streamed_budget, s, .{ .layout = .exl3_k4 });
        defer non_loop.deinit();
        try t.expect(!non_loop.plan.resident);
        try t.expect(!non_loop.layerFitsAll(1));
        try t.expect(!non_loop.layerFitsAll(2));
        try non_loop.warmCache();
        try t.expect(!non_loop.layerResident(1));
        try t.expect(!non_loop.layerResident(2));
        try t.expect(!non_loop.allResident());
        try t.expectEqual(@as(u16, 2), non_loop.aliasPlan(1, null).layer_count);
    }

    // 2. Loop-3 schedule (layer 2 visited 3x, layer 1 visited 1x): sync and async warm both pin layer 2 on GPU.
    const visit_sched = [_]u16{ 1, 2, 2, 2 };
    for ([_]bool{ false, true }) |use_async| {
        const leaks0 = slabs_mod.slab_release_timeouts.load(.monotonic);
        var eng = try Engine.initWithOptions(t.allocator, path, geometry, streamed_budget, s, .{
            .layout = .exl3_k4,
            .visit_layers = &visit_sched,
        });
        defer {
            eng.deinit();
            std.debug.assert(slabs_mod.slab_release_timeouts.load(.monotonic) == leaks0);
        }
        try t.expect(!eng.plan.resident);
        try t.expect(!eng.layerFitsAll(1));
        try t.expect(eng.layerFitsAll(2));
        // Must NEVER report resident before warm loads all experts.
        try t.expect(!eng.layerResident(2));
        try t.expect(eng.residentRoute(2) == null);

        if (use_async) {
            try eng.startAsyncWarmCache();
            try eng.awaitAsyncWarmCache();
            try eng.warmCache();
        } else {
            try eng.warmCache();
        }

        // Layer 2 is 100% resident on GPU; layer 1 remains streamed.
        try t.expect(!eng.layerResident(1));
        try t.expect(eng.residentRoute(1) == null);
        try t.expect(eng.prefetchable(1));
        try t.expect((try eng.specGrouped(1)) != null);
        try t.expect(eng.layerResident(2));
        try t.expect(eng.residentRoute(2) != null);
        try t.expect(!eng.prefetchable(2));
        try t.expect((try eng.specGrouped(2)) == null);
        try t.expect(!eng.allResident());
        // Wide-arena tail aliasing must skip per-layer resident layer 2 so wide prefill never wipes it off GPU.
        const ap = eng.aliasPlan(1, null);
        try t.expectEqual(@as(u16, 1), ap.layer_count);
        try t.expectEqual(slabs_mod.layerSlabBytes(eng.layers[1].grouped.?), ap.total_bytes);

        // Verify GPU resident_map on layer 2 matches the exact verified pool slots (never assuming identity blindly).
        const rr = eng.residentRoute(2).?;
        const gl = eng.layers[2].grouped.?;
        const host_map = try mlx.hostResult(i32, rr.map, null);
        try t.expectEqual(@as(usize, geometry.experts), host_map.len);
        for (0..geometry.experts) |e| {
            const eid: u16 = @intCast(e);
            const g = gl.groups.groupOf(eid);
            const local = gl.caches[g].expert_to_slot[eid - gl.groups.base[g]];
            try t.expect(local >= 0);
            try t.expect(gl.caches[g].ready[@intCast(local)]);
            try t.expectEqual(@as(i32, @intCast(gl.slot_base[g])) + local, host_map[e]);
        }
    }
}

test "expert stream: non-loop profiled allotment includes padBytes and triggers per-layer resident GPU bypass" {
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try writeGroupedExl3Fixture(tmp.dir);
    try tmp.dir.writeFile(t.io, .{
        .sub_path = plan_mod.cache_profile_file,
        .data = "{\"version\":1,\"layers\":[[1000,1000,1000,1000,0],[10,1,0,0,0]]}",
    });
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = buf[0..try tmp.dir.realPath(t.io, &buf)];
    const geometry: Geometry = .{ .layers = 3, .experts = 4, .hidden = 128, .intermediate = 128, .first_moe_layer = 1, .exl3_n = 48 };
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);

    var full = try Engine.initWithOptions(t.allocator, path, geometry, 64 << 20, s, .{ .layout = .exl3_k4, .defer_resident_load = true });
    const full_bytes = full.plan.cache_bytes;
    full.deinit();

    // 75% streamed budget with visit_layers = null (non-loop): skewed profile promotes layer 1 to 100% resident.
    const streamed_budget = full_bytes * 3 / 4;
    var eng = try Engine.initWithOptions(t.allocator, path, geometry, streamed_budget, s, .{ .layout = .exl3_k4 });
    defer eng.deinit();
    try t.expect(!eng.plan.resident);
    try t.expect(eng.layerFitsAll(1));
    try t.expect(!eng.layerFitsAll(2));
    try eng.warmCache();
    try t.expect(eng.layerResident(1));
    try t.expect(!eng.layerResident(2));
}

test "expert stream: tryConfirmSpecHit and prepareGrouped zero-miss route skip fill_marks and preserve exact LRU/stats" {
    const t = std.testing;
    const base_marks = fill_marks.live.load(.acquire);
    var failing = std.testing.FailingAllocator.init(t.allocator, .{});
    var fx: OneSlotPools = undefined;
    try fx.open(failing.allocator());
    defer fx.close();
    const eng = &fx.eng;
    const layer = &eng.layers[1];
    const gl = layer.grouped.?;

    // Warm experts 1 (group 0) and 3 (group 1) and drain any pending readers.
    {
        var p = try eng.prepareHost(1, &.{ 1, 3 });
        p.deinit();
    }
    eng.drainPendingReaders();
    try t.expectEqual(@as(usize, 0), eng.pendingReaders());
    try t.expectEqual(base_marks, fill_marks.live.load(.acquire));

    // Build exact flat slot map matching `refreshGroupedSpecMap`.
    var map = [_]i32{ -1, -1, -1, -1 };
    const slot1: u16 = @intCast(gl.slot_base[0] + @as(u32, @intCast(gl.caches[0].expert_to_slot[1])));
    const slot3: u16 = @intCast(gl.slot_base[1] + @as(u32, @intCast(gl.caches[1].expert_to_slot[1])));
    map[1] = slot1;
    map[3] = slot3;

    // 1. Confirmed spec hit with duplicates: 0 heap allocations, 0 fill_marks, 0 pendingReaders, exact LRU & stats.
    const stats_before = layer.stats;
    const tick0_before = gl.caches[0].tick;
    const tick1_before = gl.caches[1].tick;
    const allocs_before = failing.alloc_index;
    failing.fail_index = failing.alloc_index;
    const confirmed = eng.tryConfirmSpecHit(1, &.{ 1, 3, 1 }, &map);
    failing.fail_index = std.math.maxInt(usize);
    try t.expect(confirmed);
    try t.expectEqual(allocs_before, failing.alloc_index);
    try t.expectEqual(base_marks, fill_marks.live.load(.acquire));
    try t.expectEqual(@as(usize, 0), eng.pendingReaders());
    try t.expectEqual(stats_before.hits + 2, layer.stats.hits);
    try t.expectEqual(stats_before.union_members + 2, layer.stats.union_members);
    try t.expectEqual(stats_before.groups + 1, layer.stats.groups);
    try t.expectEqual(tick0_before + 1, gl.caches[0].tick);
    try t.expectEqual(tick1_before + 1, gl.caches[1].tick);

    // 2. Stale map entry, miss, out-of-range, and borrowed layer all return false without mutating stats or ticks.
    const stats_mid = layer.stats;
    const t0_mid = gl.caches[0].tick;
    var stale_map = map;
    stale_map[1] = slot1 + 1;
    try t.expect(!eng.tryConfirmSpecHit(1, &.{ 1, 3 }, &stale_map));
    try t.expect(!eng.tryConfirmSpecHit(1, &.{ 0, 3 }, &map));
    try t.expect(!eng.tryConfirmSpecHit(1, &.{ 99 }, &map));
    try t.expect(!eng.tryConfirmSpecHit(99, &.{ 1 }, &map));
    try t.expectEqual(stats_mid.groups, layer.stats.groups);
    try t.expectEqual(t0_mid, gl.caches[0].tick);

    // 3. prepareGrouped 0-miss non-spec route skips beginSlabs/publishAndLease (0 pendingReaders, 0 fill_marks).
    {
        var hit = try eng.prepareHost(1, &.{ 1, 3 });
        defer hit.deinit();
        try t.expect(!hit.workspace);
        try t.expectEqualSlices(u16, &.{ slot1, slot3 }, hit.remapped);
        try t.expectEqual(base_marks, fill_marks.live.load(.acquire));
    }
    try t.expectEqual(@as(usize, 0), eng.pendingReaders());
    try t.expectEqual(base_marks, fill_marks.live.load(.acquire));

    // 4. Active `.filling` slab causes tryConfirmSpecHit to bail out (no stat/tick mutation) and
    //    0-miss prepareHost to return error.SlabFilling with zero extra CacheSnapshots.
    {
        const stats_pre = layer.stats;
        const tick_pre = gl.caches[0].tick;
        const snaps_pre = eng.cache_snapshots;
        const slab = layer.slabs[0].slab.?;
        _ = try slab.tryBeginFill();
        defer {
            _ = slab.publish() catch {};
            slab.retire() catch {};
        }
        try t.expect(!eng.tryConfirmSpecHit(1, &.{ 1, 3 }, &map));
        try t.expectEqual(stats_pre.groups, layer.stats.groups);
        try t.expectEqual(tick_pre, gl.caches[0].tick);
        try t.expectError(error.SlabFilling, eng.prepareHost(1, &.{ 1, 3 }));
        try t.expectEqual(snaps_pre, eng.cache_snapshots);
        try t.expectEqual(tick_pre, gl.caches[0].tick);
    }
    try t.expectEqual(base_marks, fill_marks.live.load(.acquire));

    // 5. Confirmed spec hit drains deferred reader leases left by an earlier miss (so slabs return to
    //    reclaimable and Prefetcher/tryBeginFill is never blocked by stale `.leased` leases) with 0 allocs.
    {
        var missed = try eng.prepareHost(1, &.{ 0, 2 });
        missed.deinit();
        try t.expect(eng.pendingReaders() > 0);
        try t.expect(layer.slabs[0].slab.?.stateOf() == .leased);
        var map02 = [_]i32{ -1, -1, -1, -1 };
        map02[0] = @intCast(gl.slot_base[0] + @as(u32, @intCast(gl.caches[0].expert_to_slot[0])));
        map02[2] = @intCast(gl.slot_base[1] + @as(u32, @intCast(gl.caches[1].expert_to_slot[0])));
        const allocs_pre = failing.alloc_index;
        failing.fail_index = failing.alloc_index;
        const ok = eng.tryConfirmSpecHit(1, &.{ 0, 2 }, &map02);
        failing.fail_index = std.math.maxInt(usize);
        try t.expect(ok);
        try t.expectEqual(allocs_pre, failing.alloc_index);
        try t.expectEqual(@as(usize, 0), eng.pendingReaders());
        try t.expect(layer.slabs[0].slab.?.stateOf() != .leased);
        try t.expectEqual(base_marks, fill_marks.live.load(.acquire));
    }

    // 6. Borrowed layer returns false from tryConfirmSpecHit.
    _ = try eng.borrowLayer(1);
    try t.expect(!eng.tryConfirmSpecHit(1, &.{ 1, 3 }, &map));
}

test "expert stream: DecodeOverlap keeps layer.slabs unmarked during async union pread, admits misses, and rolls back cleanly" {
    const t = std.testing;
    const base_marks = fill_marks.live.load(.acquire);
    var fx: OneSlotPools = undefined;
    try fx.open(t.allocator);
    defer fx.close();
    const eng = &fx.eng;
    const layer = &eng.layers[1];
    const gl = layer.grouped.?;

    // Warm experts 0 (g0) and 2 (g1).
    {
        var p = try eng.prepareHost(1, &.{ 0, 2 });
        p.deinit();
    }
    eng.drainPendingReaders();
    try t.expectEqual(base_marks, fill_marks.live.load(.acquire));

    // All-hit, all-miss, and overflowing routes cleanly return null from beginDecodeOverlap.
    try t.expect((try eng.beginDecodeOverlap(1, &.{ 0, 2 })) == null);
    try t.expect((try eng.beginDecodeOverlap(1, &.{ 1, 3 })) == null);
    try t.expect((try eng.beginDecodeOverlap(1, &.{ 0, 1, 2 })) == null);

    // Partial hit+miss route with duplicate hits and misses {0 (HIT g0), 3 (MISS g1), 0 (HIT g0), 3 (MISS g1)}:
    {
        var ov = (try eng.beginDecodeOverlap(1, &.{ 0, 3, 0, 3 })).?;
        defer ov.deinit();

        // CRITICAL INVARIANT: grouped_union is marked filling, while layer.slabs has ZERO fill_marks (ReadsFillingSlab-safe!).
        const snap = fill_marks.snapshot();
        for (eng.grouped_union) |op| try t.expect(snap.meets(@intFromPtr(op.slab.?.bytes.ptr), op.slab.?.bytes.len));
        for (layer.slabs) |op| try t.expect(!snap.meets(@intFromPtr(op.slab.?.bytes.ptr), op.slab.?.bytes.len));

        // Both miss positions (1 and 3) use hit slot 0 in hitSlots() (never a victim slot!) and appear in missPositions().
        try t.expectEqualSlices(u32, &.{ 1, 3 }, ov.missPositions());
        try t.expectEqual(ov.hitSlots()[0], ov.hitSlots()[1]);
        try t.expectEqual(ov.hitSlots()[0], ov.hitSlots()[2]);
        try t.expectEqual(ov.hitSlots()[0], ov.hitSlots()[3]);

        var prepared = try eng.finishDecodeOverlap(&ov);
        defer prepared.deinit();
        try t.expect(prepared.workspace);
        try t.expectEqual(&gl.union_ragged, prepared.ragged.?);
        try t.expectEqual(prepared.remapped[0], prepared.remapped[2]);
        try t.expectEqual(prepared.remapped[1], prepared.remapped[3]);
        try t.expectEqual(base_marks, fill_marks.live.load(.acquire));

        // Verify missed expert 3 landed byte-exact in both grouped_union and admitted layer.slabs, and cache is ready.
        const g1_slot = gl.caches[1].expert_to_slot[1];
        try t.expect(g1_slot >= 0 and gl.caches[1].ready[@intCast(g1_slot)]);
        for (0..quant.component_count) |ci| {
            const sp = eng.store.spanAt(1, 3, ci);
            const want = fx.source_file[@intCast(sp.offset)..][0..@intCast(sp.len)];
            try t.expectEqualSlices(u8, want, gl.cacheRegion(&layer.slabs[ci], 1, ci, @intCast(g1_slot)));
        }
        // Verify HIT expert 0's down_svh (ci == 8) was copied to grouped_union for stqRoutedRedo's reduceFused.
        const svh_ci: usize = 6 + 2;
        const g0_slot = gl.caches[0].expert_to_slot[0];
        const u0_pos = prepared.remapped[0] - gl.union_base[0];
        try t.expectEqualSlices(
            u8,
            gl.cacheRegion(&layer.slabs[svh_ci], 0, svh_ci, @intCast(g0_slot)),
            gl.unionRegion(&eng.grouped_union[svh_ci], 0, svh_ci, u0_pos),
        );
    }
    eng.drainPendingReaders();
    try t.expectEqual(base_marks, fill_marks.live.load(.acquire));

    // Filling slab in layer.slabs causes beginDecodeOverlap to return null cleanly without mutating caches.
    {
        const slab = layer.slabs[0].slab.?;
        _ = try slab.tryBeginFill();
        defer {
            _ = slab.publish() catch {};
            slab.retire() catch {};
        }
        try t.expect((try eng.beginDecodeOverlap(1, &.{ 0, 2 })) == null);
    }
    try t.expectEqual(base_marks, fill_marks.live.load(.acquire));

    // Leased or filling slab in grouped_union also causes beginDecodeOverlap to return null cleanly
    // (allowing applyScored to fall back to prepareHost on layer.slabs) instead of failing with SlabLeased.
    {
        const uslab = eng.grouped_union[0].slab.?;
        _ = try uslab.tryBeginFill();
        _ = try uslab.publish();
        const lease = try uslab.lease();
        defer {
            uslab.release(lease) catch {};
            uslab.retire() catch {};
        }
        try t.expect((try eng.beginDecodeOverlap(1, &.{ 0, 2 })) == null);
        // Non-overflowing prepareHost fallback on layer.slabs still succeeds while grouped_union is leased.
        var fb = try eng.prepareHost(1, &.{ 0, 2 });
        fb.deinit();
        eng.drainPendingReaders();
    }
    {
        // Re-warm {0, 3} so {0, 2} is a partial hit+miss again before testing grouped_union `.filling`.
        var p = try eng.prepareHost(1, &.{ 0, 3 });
        p.deinit();
        eng.drainPendingReaders();
        const uslab = eng.grouped_union[0].slab.?;
        _ = try uslab.tryBeginFill();
        defer {
            _ = uslab.publish() catch {};
            uslab.retire() catch {};
        }
        try t.expect((try eng.beginDecodeOverlap(1, &.{ 0, 2 })) == null);
    }
    try t.expectEqual(base_marks, fill_marks.live.load(.acquire));

    // Abort before finishDecodeOverlap: joins background task, clears all fill_marks, and restores GroupCache.
    var snap0 = try CacheSnapshot.take(t.allocator, &gl.caches[0]);
    defer snap0.deinit(t.allocator);
    var snap1 = try CacheSnapshot.take(t.allocator, &gl.caches[1]);
    defer snap1.deinit(t.allocator);
    {
        var ov = (try eng.beginDecodeOverlap(1, &.{ 0, 2 })).?;
        ov.deinit();
    }
    try expectCacheIs(&snap0, &gl.caches[0]);
    try expectCacheIs(&snap1, &gl.caches[1]);
    for (eng.grouped_union) |op| try t.expect(op.slab.?.stateOf() != .filling);
    for (layer.slabs) |op| try t.expect(op.slab.?.stateOf() != .filling);
    try t.expectEqual(base_marks, fill_marks.live.load(.acquire));

    // setVisitSchedule must refuse concurrent mutation while an async bulk load/warm task is active.
    var dummy_task: AsyncTask = undefined;
    dummy_task.kind = .warm_cache;
    eng.async_task = &dummy_task;
    defer eng.async_task = null;
    try t.expectError(error.AsyncLoadActive, eng.setVisitSchedule(&.{ 0, 1 }));
    eng.async_task = null;
    try eng.setVisitSchedule(&.{ 0, 1 });
    try eng.setVisitSchedule(null);
}
