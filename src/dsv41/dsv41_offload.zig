//! DeepSeek-V4.1 SSD KV-offload runtime: thin MLA compressed-KV layout & unpack adapter over the
//! shared `src/arch/kv_offload.zig` runtime engine (`SlabPool`, `OffloadEngine`, `JobQueue`,
//! `DedupTable`, `DeferredSealQueue`).
//!
//! Two read paths, seamless at runtime:
//! - **Direct LUT (zero-event):** while `direct_lut_enabled` (opts + env) and the manager
//!   has never evicted, appended pages stay pinned tails recorded in `page_lut` and
//!   `unpackPicks` reads them with a single in-place Metal launch — no events, no worker, no SSD.
//! - **Split-CB SSD:** once the pool fills, `transitionDirectToSsd` seals pages beyond
//!   `keep_unsealed_tails`, and reads resolve logical rows on the CPU listener thread
//!   (`ev_gpu_step` -> dedup fetch -> remap into per-window `phys` slab -> `ev_cpu_ready`).
//!
//! `plan.Mode.dry` (`api.core_mod.dryOn()`) is a strict no-op in `appendComp`/`unpackPicks`.
const std = @import("std");
const api = @import("../tensor/api.zig");
const arch_kv = @import("../arch/kv_offload.zig");
const kv_offload = @import("../kv_offload/mod.zig");
const governor_mod = @import("../ssd_io_governor.zig");
const mlx = @import("../mlx.zig");
const metal_def = @import("../metal_def.zig");
const dsv41_config = @import("dsv41_config.zig");
const dsv41_slab_layout = @import("dsv41_slab_layout.zig");
const qat_mod = @import("dsv41_qat.zig");
const sc_mod = @import("dsv41_scope.zig");

pub const SlabLayout = dsv41_slab_layout.SlabLayout;
const Arr = sc_mod.A;
const SlabId = kv_offload.SlabId;
const ci = sc_mod.ci;
const dim = sc_mod.dim;

pub const max_slots_cap: usize = @import("dsv41_store.zig").max_joined_slots;
pub const max_kv_sources: usize = 16;
pub const max_tail_frames: usize = arch_kv.max_tail_frames;
pub const max_batch_pages: usize = arch_kv.max_batch_pages;
pub const default_keep_unsealed_tails: u8 = arch_kv.default_keep_unsealed_tails;

pub const TailFrame = arch_kv.TailFrame;
pub const TailTracker = arch_kv.TailTracker(error.Dsv41TailOverflow);
pub const LayerState = arch_kv.LayerState(error.Dsv41TailOverflow);
pub const KvpPinGuard = arch_kv.KvpPinGuard;

/// Compact `0..n_kv-1` ordinal of decoder layer `layer_idx` among `isKvSource` layers.
pub fn kvSourceOrdinal(cfg: *const dsv41_config.Config, layer_idx: usize) ?u8 {
    if (!cfg.isKvSource(layer_idx)) return null;
    var ord: u8 = 0;
    for (0..layer_idx) |l| {
        if (cfg.isKvSource(l)) ord += 1;
    }
    return ord;
}

/// Number of `isKvSource` layers (the manager's `offloaded_layers`).
pub fn kvSourceCount(cfg: *const dsv41_config.Config) u32 {
    var n: u32 = 0;
    for (0..@as(usize, cfg.layers)) |l| {
        if (cfg.isKvSource(l)) n += 1;
    }
    return n;
}

pub const RuntimeOptions = struct {
    cfg: dsv41_config.Config,
    geometry: kv_offload.PageGeometry,
    n_slabs: u32,
    max_slots: u8 = 4,
    max_pages: u32 = 32768,
    dir: []const u8,
    lru_headroom_slabs: u32 = 4,
    flush_watermark_percent: u8 = 75,
    verify_reads: bool = false,
    max_window_rows: u32 = 16,
    /// Cap on prefill materialized SLABS (pages staged in `prefill_slab_ext`).
    prefill_entries: u32 = 2048,
    keep_unsealed_tails: u8 = default_keep_unsealed_tails,
    w_max: usize = kv_offload.io_engine.default_workers,
    gov: ?*governor_mod.Governor = null,
    register_cooler_hooks: bool = true,
    allow_direct_lut: bool = true,
};

pub const RuntimeCounters = struct {
    jobs_resolved: u64 = 0,
    direct_lut_hits: u64 = 0,
    prefetches_issued: u64 = 0,
    prefetches_skipped_expert: u64 = 0,
    aborts: u64 = 0,
    worker_errors: u64 = 0,
    direct_to_ssd_transitions: u64 = 0,
};

// ── Slab Metal kernels ───────────────────────────────────────────────────────────────────────────

var append_comp_slab_def = metal_def.Def{
    .name = "dsv41_append_comp_slab",
    .ins = &.{ "codes", "scales", "phys_pages", "meta" },
    .outs = &.{"slab_pool"},
    .source = @embedFile("../kernels/dsv41/dsv41_append_comp_slab.metal"),
};
var unpack_picks_slab_def = metal_def.Def{
    .name = "dsv41_unpack_picks_slab",
    .ins = &.{ "slab_pool", "lut", "topk", "meta" },
    .outs = &.{ "y", "ids" },
    .source = @embedFile("../kernels/dsv41/dsv41_unpack_picks_slab.metal"),
    .header = qat_mod.PACK_HEADER,
};

const QueuedJob = struct {
    seq: u64 = 0,
    win_idx: u32 = 0,
    win_slot: ?*kv_offload.window.Slot = null,
    /// Sentinel job used by `flushEpoch` to drain window unpins without fetching pages.
    drain_only: bool = false,
    req_slot: u8 = 0,
    layer_ord: u8 = 0,
    nc: usize = 0,
    topk_ptr: usize = 0,
    topk_elems: u32 = 0,
    is_prefill: bool = false,
    page_count: u32 = 0,
    use_prefill_slab: bool = false,
};

pub const Runtime = struct {
    pub const Job = QueuedJob;
    pub const engine_cfg: arch_kv.EngineConfig = .{
        .max_slots_cap = max_slots_cap,
        .max_layers_cap = max_kv_sources,
        .tail_overflow_err = error.Dsv41TailOverflow,
        .worker_err = error.Dsv41OffloadWorkerError,
        .fast_tail_truncate = false,
        .write_host_keep_all_tails = false,
        .write_host_check_transition = false,
        .has_prefill_retain_seq = true,
    };
    const Engine = arch_kv.OffloadEngine(Runtime);

    kvp_pins: [max_slots_cap]?KvpPinGuard = @splat(null),
    gpa: std.mem.Allocator,
    cfg: dsv41_config.Config,
    geometry: kv_offload.PageGeometry,
    layout: SlabLayout,
    n_slabs: u32,
    n_layers: u32,
    max_slots: u8,
    max_pages: u32,
    max_window_rows: u32,
    prefill_slab_cap: u32,
    keep_unsealed_tails: u8,
    register_cooler_hooks: bool,
    cooler_hook: api.OffloadRegistration = undefined,
    lru_headroom_slabs: u32,
    gov: *governor_mod.Governor,

    /// Shared GPU-visible slab pool, direct-LUT page table, and decode/prefill phys/topk rings.
    slabs: arch_kv.SlabPool,
    /// Template view over `slabs.phys_ext` (window 0) and dedicated prefill materialized slab.
    phys_arr_template: Arr,
    prefill_phys_arr: Arr,
    prefill_slab_ext: *api.ExternalSlab,
    prefill_slab_arr: Arr,

    manager: *kv_offload.Manager,
    ev_gpu_step: api.SharedEvent,
    ev_cpu_ready: api.SharedEvent,
    listener: api.SharedEventListener,

    next_seq: u64 = 0,
    next_seq_atomic: std.atomic.Value(u64) = .init(0),
    test_exhaust_page: if (@import("builtin").is_test) ?u32 else void = if (@import("builtin").is_test) null else {},
    layers: []LayerState,
    slot_free: [max_slots_cap]bool = @splat(true),
    slot_req_gen: [max_slots_cap]u32 = @splat(0),
    next_req_gen: u32 = 1,

    direct_lut_enabled: bool = false,
    allow_direct_lut: bool = true,

    q: arch_kv.JobQueue(QueuedJob) = .{},
    seals: arch_kv.DeferredSealQueue = .{},
    poisoned: std.atomic.Value(bool) = .init(false),

    /// Seq of the in-flight prefill staged job (0 = idle); guards `drainPrefillWindow`.
    prefill_retain_seq: u64 = 0,
    /// Last prefill job seq using the single-slot `prefill_*_ext` buffers (0 = none).
    last_prefill_seq: u64 = 0,

    /// Worker-exclusive scratch (zero heap allocs after create).
    dedup_pages: []u32,
    dedup_phys: []SlabId,
    dedup_remap: []i32,
    upage_list: []u32,
    upage_phys: []SlabId,
    upage_rowidx: []u32,
    dedup: arch_kv.DedupTable,
    predict_scratch: []u32,
    prev_cap: u32,

    worker_errors: std.atomic.Value(u64) = .init(0),
    ctr: arch_kv.AtomicCounters = .{},
    tl: arch_kv.TimelineRing = .{},
    worker: ?std.Thread = null,

    // ── Arch Hooks for `arch_kv.OffloadEngine` ───────────────────────────────────────────────

    pub fn rowsPerSlab(self: *const Runtime, _: u8) usize {
        return self.layout.rows_per_slab;
    }

    pub fn prefetchNextLayer(self: *const Runtime, job: QueuedJob) ?u8 {
        if (self.n_layers <= 1) return null;
        return @intCast((@as(usize, job.layer_ord) + 1) % @as(usize, self.n_layers));
    }

    pub fn shouldInjectPoolExhausted(self: *const Runtime, page: u32) bool {
        if (@import("builtin").is_test) {
            return self.test_exhaust_page == page and self.direct_lut_enabled;
        }
        return false;
    }

    pub fn layerState(self: *Runtime, req_slot: u8, kv_src_ord: u8) *LayerState {
        return Engine.layerState(self, req_slot, kv_src_ord);
    }

    // ── Lifecycle ────────────────────────────────────────────────────────────────────────────────

    pub fn create(gpa: std.mem.Allocator, opts: RuntimeOptions) !*Runtime {
        if (opts.max_slots == 0 or opts.max_slots > max_slots_cap) return error.InvalidSlot;
        if (opts.geometry.offloaded_layers == 0 or opts.geometry.offloaded_layers > max_kv_sources) return error.InvalidSlot;
        if (opts.n_slabs == 0 or opts.max_pages == 0) return error.InvalidSlot;

        const n_kv: u32 = opts.geometry.offloaded_layers;
        const head_dim: u32 = if (opts.cfg.head_dim != 0) opts.cfg.head_dim else 512;
        const layout = try SlabLayout.init(head_dim, 16);
        if (layout.page_bytes != opts.geometry.page_bytes) return error.InvalidGeometry;

        const max_window_rows: u32 = @max(opts.max_window_rows, 1);
        const phys_per_window: u32 = max_window_rows * @max(opts.cfg.index_topk, 1);
        const prefill_slab_cap: u32 = @max(opts.prefill_entries, 1);
        const prefill_phys_cap: u32 = @max(prefill_slab_cap, @as(u32, 16) * @max(opts.cfg.index_topk, 1));
        const max_elems: u32 = @max(phys_per_window, prefill_phys_cap);
        const manager_max_fetch: u32 = @max(opts.geometry.max_unique_pages_per_window, @max(prefill_slab_cap, 1));
        const max_fetch: u32 = @max(opts.geometry.max_unique_pages_per_window, max_elems);
        const dedup_cap: u32 = @max(max_fetch, prefill_phys_cap);

        var slabs = try arch_kv.SlabPool.init(
            opts.n_slabs,
            opts.geometry.page_bytes,
            opts.max_slots,
            n_kv,
            opts.max_pages,
            phys_per_window,
            prefill_phys_cap,
        );
        errdefer slabs.deinit(true);

        const phys_arr_template = try api.wrapExternalSlab(slabs.phys_ext, 0, &.{ci(phys_per_window)}, .int32);
        errdefer api.free(phys_arr_template);
        const prefill_phys_arr = try api.wrapExternalSlab(slabs.prefill_phys_ext, 0, &.{ci(prefill_phys_cap)}, .int32);
        errdefer api.free(prefill_phys_arr);

        const prefill_slab_bytes: usize = @as(usize, prefill_slab_cap) * @as(usize, opts.geometry.page_bytes);
        const prefill_slab_ext = try api.allocExternalSlab(@max(prefill_slab_bytes, 4096));
        errdefer api.freeExternalSlab(prefill_slab_ext);
        const prefill_slab_arr = try api.wrapExternalSlab(prefill_slab_ext, 0, &.{ ci(prefill_slab_cap), ci(opts.geometry.page_bytes) }, .uint8);
        errdefer api.free(prefill_slab_arr);

        const gov = arch_kv.resolveGovernor(opts.gov);
        var sync_bundle = try arch_kv.SyncBundle.init(gpa, .{
            .geometry = opts.geometry,
            .n_slabs = opts.n_slabs,
            .max_slots = opts.max_slots,
            .max_pages = opts.max_pages,
            .dir = opts.dir,
            .w_max = opts.w_max,
            .lru_headroom_slabs = opts.lru_headroom_slabs,
            .flush_watermark_percent = opts.flush_watermark_percent,
            .verify_reads = opts.verify_reads,
            .max_fetch = manager_max_fetch,
            .gov = gov,
            .backing = slabs.slab_pool_ext.alignedBytes(),
        });
        errdefer sync_bundle.deinit();

        const prev_cap: u32 = @max(max_fetch, phys_per_window);
        const layers = try Engine.initLayers(gpa, @as(usize, opts.max_slots) * @as(usize, n_kv), prev_cap);
        errdefer Engine.deinitLayers(gpa, layers);

        const dedup_pages = try gpa.alloc(u32, dedup_cap);
        errdefer gpa.free(dedup_pages);
        const dedup_phys = try gpa.alloc(SlabId, dedup_cap);
        errdefer gpa.free(dedup_phys);
        const dedup_remap = try gpa.alloc(i32, max_elems);
        errdefer gpa.free(dedup_remap);
        const upage_list = try gpa.alloc(u32, dedup_cap);
        errdefer gpa.free(upage_list);
        const upage_phys = try gpa.alloc(SlabId, dedup_cap);
        errdefer gpa.free(upage_phys);
        const upage_rowidx = try gpa.alloc(u32, dedup_cap);
        errdefer gpa.free(upage_rowidx);
        var dedup = try arch_kv.DedupTable.init(gpa, dedup_cap);
        errdefer dedup.deinit(gpa);
        const predict_scratch = try gpa.alloc(u32, @min(@as(usize, prev_cap) * 2, @as(usize, manager_max_fetch) + 2));
        errdefer gpa.free(predict_scratch);

        const self = try gpa.create(Runtime);
        errdefer gpa.destroy(self);
        self.* = .{
            .gpa = gpa,
            .cfg = opts.cfg,
            .geometry = opts.geometry,
            .layout = layout,
            .n_slabs = opts.n_slabs,
            .n_layers = n_kv,
            .max_slots = opts.max_slots,
            .max_pages = opts.max_pages,
            .max_window_rows = max_window_rows,
            .prefill_slab_cap = prefill_slab_cap,
            .keep_unsealed_tails = opts.keep_unsealed_tails,
            .register_cooler_hooks = opts.register_cooler_hooks,
            .lru_headroom_slabs = opts.lru_headroom_slabs,
            .gov = gov,
            .slabs = slabs,
            .phys_arr_template = phys_arr_template,
            .prefill_phys_arr = prefill_phys_arr,
            .prefill_slab_ext = prefill_slab_ext,
            .prefill_slab_arr = prefill_slab_arr,
            .manager = sync_bundle.manager,
            .ev_gpu_step = sync_bundle.ev_gpu_step,
            .ev_cpu_ready = sync_bundle.ev_cpu_ready,
            .listener = sync_bundle.listener,
            .layers = layers,
            .direct_lut_enabled = opts.allow_direct_lut and !arch_kv.directLutEnvOff(),
            .allow_direct_lut = opts.allow_direct_lut,
            .dedup_pages = dedup_pages,
            .dedup_phys = dedup_phys,
            .dedup_remap = dedup_remap,
            .upage_list = upage_list,
            .upage_phys = upage_phys,
            .upage_rowidx = upage_rowidx,
            .dedup = dedup,
            .predict_scratch = predict_scratch,
            .prev_cap = prev_cap,
        };

        try Engine.startWorkerAndHooks(self);
        return self;
    }

    fn deinit(self: *Runtime) void {
        api.synchronize(api.stream()) catch {};
        if (self.register_cooler_hooks) self.cooler_hook.unregister();
        Engine.stopWorker(self);
        if (self.ctr.jobs_resolved.load(.acquire) > 0 or self.ctr.direct_lut_hits.load(.acquire) > 0 or self.stats().pwrites > 0) self.logStats();
        Engine.deinitManagerAndEvents(self);
        api.free(self.phys_arr_template);
        api.free(self.prefill_phys_arr);
        api.free(self.prefill_slab_arr);
        api.freeExternalSlabNoSync(self.prefill_slab_ext);
        self.slabs.deinit(false);
        api.synchronize(api.stream()) catch {};
        const gpa = self.gpa;
        Engine.deinitLayers(gpa, self.layers);
        gpa.free(self.dedup_pages);
        gpa.free(self.dedup_phys);
        gpa.free(self.dedup_remap);
        gpa.free(self.upage_list);
        gpa.free(self.upage_phys);
        gpa.free(self.upage_rowidx);
        self.dedup.deinit(gpa);
        gpa.free(self.predict_scratch);
        self.* = undefined;
    }

    pub fn destroy(self: *Runtime) void {
        const gpa = self.gpa;
        self.deinit();
        gpa.destroy(self);
    }

    // ── Shared Engine Public Surface ─────────────────────────────────────────────────────────

    pub fn allocSlot(self: *Runtime) !u8 {
        return Engine.allocSlot(self);
    }
    pub fn freeSlot(self: *Runtime, req_slot: u8) void {
        Engine.freeSlot(self, req_slot);
    }
    pub fn resetSlot(self: *Runtime, req_slot: u8) !void {
        return Engine.resetSlot(self, req_slot);
    }
    pub fn resetAllSlots(self: *Runtime) void {
        Engine.resetAllSlots(self);
    }
    pub fn setKvpPin(self: *Runtime, slot: u8, pin: ?KvpPinGuard) void {
        Engine.setKvpPin(self, slot, pin);
    }
    pub fn resetAfterAbort(self: *Runtime) void {
        Engine.resetAfterAbort(self);
    }
    pub fn transitionDirectToSsd(self: *Runtime) void {
        Engine.transitionDirectToSsd(self);
    }
    /// Flushes deferred seals (caller synced GPU first) so host reads see every appended page.
    pub fn flushSeals(self: *Runtime) void {
        self.seals.flushAll(self.manager);
    }
    pub fn canDirectLut(self: *const Runtime, req_slot: u8, kv_src_ord: u8, nc: usize) bool {
        return Engine.canDirectLut(self, req_slot, kv_src_ord, nc);
    }
    pub fn waitReady(self: *Runtime, seq: u64) !void {
        return Engine.waitReady(self, seq);
    }
    pub fn flushEpoch(self: *Runtime) !void {
        return Engine.flushEpoch(self);
    }
    pub fn truncateLayer(self: *Runtime, req_slot: u8, kv_src_ord: u8, new_rows: usize) !void {
        return Engine.truncateLayer(self, req_slot, kv_src_ord, new_rows);
    }
    pub fn snapshotSlotToKvp(self: *Runtime, req_slot: u8, kvp_dir: []const u8, entry_id: u64, row_counts: []const usize) !bool {
        return Engine.snapshotSlotToKvp(self, req_slot, kvp_dir, entry_id, row_counts);
    }
    pub fn restoreSlotFromKvp(self: *Runtime, req_slot: u8, kvp_dir: []const u8, entry_id: u64, row_counts: []const usize) !void {
        _ = try Engine.restoreSlotFromKvp(self, req_slot, kvp_dir, entry_id, row_counts);
    }

    // ── Append path ────────────────────────────────────────────────────────────────────────────

    /// Appends `n_rows` packed compressed rows (`codes [n, head_dim/2]`, `scales [n, head_dim/group]`)
    /// at logical rows `[start_row, start_row+n_rows)` of `(req_slot, kv_src_ord)`.
    pub fn appendComp(self: *Runtime, sc: *sc_mod.Scope, req_slot: u8, kv_src_ord: u8, codes: Arr, scales: Arr, start_row: usize) !void {
        if (req_slot >= self.max_slots or kv_src_ord >= self.n_layers) return error.InvalidSlot;
        const n_rows = dim(codes, 0);
        if (n_rows == 0 or api.core_mod.dryOn()) return;

        var phys_pages: [max_batch_pages]i32 = @splat(0);
        var n_phys: usize = 0;
        var transition = false;
        const chunk_rows = try Engine.collectTailPages(self, req_slot, kv_src_ord, start_row, n_rows, &phys_pages, &n_phys, &transition);
        try self.launchAppendChunk(sc, codes, scales, start_row, chunk_rows, phys_pages[0..n_phys]);
        const rest_row = start_row + chunk_rows;
        Engine.finishAppendTails(self, req_slot, kv_src_ord, rest_row);
        if (transition) Engine.transitionDirectToSsd(self);
        if (chunk_rows < n_rows) {
            const rest_codes = try sc.slice(codes, 0, chunk_rows, n_rows);
            const rest_scales = try sc.slice(scales, 0, chunk_rows, n_rows);
            return self.appendComp(sc, req_slot, kv_src_ord, rest_codes, rest_scales, rest_row);
        }
    }

    fn launchAppendChunk(self: *Runtime, sc: *sc_mod.Scope, codes: Arr, scales: Arr, start_row: usize, n_rows: usize, phys_pages: []const i32) !void {
        const codes_bytes: usize = self.layout.codes_bytes;
        const scales_bytes: usize = self.layout.scales_bytes;
        const page_bytes: usize = self.layout.page_bytes;
        const phys_arr = try sc.ints(phys_pages, &.{ci(phys_pages.len)});
        const meta_v = [_]i32{
            ci(start_row),
            ci(n_rows),
            ci(self.layout.page_bytes),
            ci(self.layout.row_bytes),
            ci(self.layout.rows_per_slab),
            ci(self.layout.codes_bytes),
            ci(self.layout.scales_off),
            ci(self.layout.scales_bytes),
            ci(self.n_slabs),
        };
        const meta_arr = try sc.ints(&meta_v, &.{meta_v.len});
        _ = try metal_def.launchInPlace(sc.s, &append_comp_slab_def, &.{ codes, scales, phys_arr, meta_arr }, &.{.{ .shape = &.{ ci(self.n_slabs), ci(page_bytes) }, .dt = .uint8 }}, .{ @max(n_rows * (codes_bytes + scales_bytes), 1), 1, 1 }, .{ 256, 1, 1 }, &.{}, &.{}, &.{self.slabs.slab_pool_arr});
    }

    /// Widest Split-CB prefill sub-span (query rows/job, <= 16).
    pub fn maxPrefillSubSpan(self: *const Runtime, topk: usize, nc: usize) usize {
        if (self.direct_lut_enabled) return 16;
        const k = @max(topk, 1);
        const by_phys = @max(@as(usize, self.slabs.prefill_phys_cap) / k, 1);
        const total_pages: usize = if (nc == 0) 1 else (nc + self.layout.rows_per_slab - 1) / self.layout.rows_per_slab;
        const tails = self.geometry.activeTailSlabs(self.max_slots);
        const usable: usize = @intCast(self.n_slabs -| @as(u32, @intCast(@min(tails, self.n_slabs))) -| self.lru_headroom_slabs);
        const page_budget: usize = @min(@as(usize, self.prefill_slab_cap), usable);
        if (total_pages <= page_budget) return @min(by_phys, 16);
        const by_pages = @max(page_budget / k, 1);
        return @min(@min(by_phys, by_pages), 16);
    }

    // ── Unpack path ─────────────────────────────────────────────────────────────────────────────

    pub fn unpackPicks(self: *Runtime, sc: *sc_mod.Scope, req_slot: u8, kv_src_ord: u8, topk_i32: Arr, nc: usize, mode: qat_mod.Qat, group: usize, dt: mlx.mlx_dtype, is_prefill: bool) !qat_mod.UnpackedPicks {
        if (req_slot >= self.max_slots or kv_src_ord >= self.n_layers) return error.InvalidSlot;
        const rows = dim(topk_i32, 0);
        const k = dim(topk_i32, 1);
        const budget = @max(self.geometry.max_unique_pages_per_window, 1);
        const span = @max(budget / @max(k, 1), 1);
        const exceeds_window = nc > @as(usize, budget) * self.layout.rows_per_slab;
        if (!is_prefill and rows > span and (api.core_mod.dryOn() or
            (exceeds_window and !self.canDirectLut(req_slot, kv_src_ord, nc))))
        {
            const y = try sc.keep(try api.zerosOnGpu(&.{ ci(rows * k), ci(self.layout.head_dim) }, dt));
            const ids = try sc.keep(try api.zerosOnGpu(mlx.getShape(topk_i32), .int32));
            var a: usize = 0;
            while (a < rows) : (a += span) {
                const b = @min(rows, a + span);
                var sub = sc.child();
                defer sub.deinit();
                const picks = try sub.slice(topk_i32, 0, a, b);
                const u = try self.unpackWindow(&sub, req_slot, kv_src_ord, picks, nc, mode, group, dt, false);
                try api.copyInto(try sub.slice(y, 0, a * k, b * k), u.rows);
                const global = if (a == 0) u.ids else try sub.where(try sub.lt(u.ids, try sub.i(0)), u.ids, try sub.add(u.ids, try sub.i(ci(a * k))));
                try api.copyInto(try sub.slice(ids, 0, a, b), global);
            }
            return .{ .rows = y, .ids = ids };
        }
        return self.unpackWindow(sc, req_slot, kv_src_ord, topk_i32, nc, mode, group, dt, is_prefill);
    }

    fn launchUnpack(
        self: *const Runtime,
        sc: *sc_mod.Scope,
        pool_arg: Arr,
        pool_slabs: u32,
        topk_arg: Arr,
        topk_shape: []const c_int,
        n: usize,
        nc: usize,
        use_lut: i32,
        lut_off: i32,
        mode: qat_mod.Qat,
        group: usize,
        dt: mlx.mlx_dtype,
    ) !qat_mod.UnpackedPicks {
        const meta_v = [_]i32{
            ci(pool_slabs),
            ci(self.layout.page_bytes),
            ci(self.layout.row_bytes),
            ci(self.layout.rows_per_slab),
            ci(self.layout.codes_bytes),
            ci(self.layout.scales_off),
            ci(nc),
            use_lut,
            lut_off,
            ci(self.max_pages),
        };
        const meta_arr = try sc.ints(&meta_v, &.{meta_v.len});
        var outs: [2]Arr = undefined;
        try metal_def.launch(sc.s, &unpack_picks_slab_def, &.{ pool_arg, self.slabs.page_lut_arr, topk_arg, meta_arr }, &.{ .{ .shape = &.{ ci(n), ci(self.layout.head_dim) }, .dt = dt }, .{ .shape = topk_shape, .dt = .int32 } }, .{ @max(n * (self.layout.codes_bytes / 4), 1), 1, 1 }, .{ 256, 1, 1 }, &.{ .{ .name = "G", .v = ci(group) }, .{ .name = "MODE", .v = qat_mod.packMode(mode) } }, &.{.{ .name = "T", .dt = dt }}, &outs);
        const y = try sc.keep(outs[0]);
        errdefer _ = mlx.mlx_array_free(outs[1]);
        const ids = try sc.keep(outs[1]);
        return .{ .rows = y, .ids = ids };
    }

    fn unpackWindow(self: *Runtime, sc: *sc_mod.Scope, req_slot: u8, kv_src_ord: u8, topk_i32: Arr, nc: usize, mode: qat_mod.Qat, group: usize, dt: mlx.mlx_dtype, is_prefill: bool) !qat_mod.UnpackedPicks {
        const topk_shape = mlx.getShape(topk_i32);
        const n: usize = mlx.mlx_array_size(topk_i32);

        if (api.core_mod.dryOn()) {
            return self.launchUnpack(sc, self.slabs.slab_pool_arr, self.n_slabs, topk_i32, topk_shape, n, nc, 1, 0, mode, group, dt);
        }

        const direct = self.canDirectLut(req_slot, kv_src_ord, nc);
        if (!direct and is_prefill) try self.drainPrefillWindow();
        var phys_arr: Arr = self.phys_arr_template;
        var phys_owned: bool = false;
        defer {
            if (phys_owned and phys_arr.ctx != null) _ = mlx.mlx_array_free(phys_arr);
        }
        if (!direct) {
            const res = try self.scheduleResolve(req_slot, kv_src_ord, topk_i32, nc, is_prefill);
            phys_arr = res.phys;
            phys_owned = true;
            try self.waitReady(res.seq);
        } else {
            Engine.recordDirectHit(self, kv_src_ord);
        }

        const use_prefill_pool = !direct and is_prefill;
        const pool_arg = if (use_prefill_pool) self.prefill_slab_arr else self.slabs.slab_pool_arr;
        const pool_slabs: u32 = if (use_prefill_pool) self.prefill_slab_cap else self.n_slabs;
        const use_lut: i32 = if (direct) 1 else 0;
        const lut_off: i32 = if (direct) @intCast(Engine.lutBase(self, req_slot, kv_src_ord)) else 0;
        return self.launchUnpack(sc, pool_arg, pool_slabs, if (direct) topk_i32 else phys_arr, topk_shape, n, nc, use_lut, lut_off, mode, group, dt);
    }

    fn drainPrefillWindow(self: *Runtime) !void {
        if (self.prefill_retain_seq == 0) return;
        try self.flushEpoch();
        self.prefill_retain_seq = 0;
    }

    // ── Split-CB Resolve Scheduling & Worker Job Body ────────────────────────────────────────

    const ResolveOut = struct {
        seq: u64 = 0,
        win_idx: u32 = 0,
        phys: Arr = api.none,
    };

    fn scheduleResolve(self: *Runtime, req_slot: u8, kv_src_ord: u8, topk_i32: Arr, nc: usize, is_prefill: bool) !ResolveOut {
        if (self.poisoned.load(.acquire)) return error.Poisoned;
        const n: usize = mlx.mlx_array_size(topk_i32);
        const topk_shape = mlx.getShape(topk_i32);

        const use_prefill = is_prefill;
        const cap: u32 = if (use_prefill) self.slabs.prefill_phys_cap else self.slabs.phys_per_window;
        if (n > cap) return error.TooManyPhys;
        const elems: u32 = @intCast(n);

        var job: QueuedJob = .{
            .req_slot = req_slot,
            .layer_ord = kv_src_ord,
            .nc = nc,
            .topk_elems = elems,
            .is_prefill = is_prefill,
            .use_prefill_slab = use_prefill,
            .page_count = @intCast((nc + self.layout.rows_per_slab - 1) / self.layout.rows_per_slab),
        };

        var win_slot: ?*kv_offload.window.Slot = null;
        var win_idx: u32 = 0;
        var need_abort = false;
        errdefer if (need_abort) Engine.abortCallback(self, 0);
        if (!use_prefill) {
            const ws = try self.manager.ring.acquire(10_000 * std.time.ns_per_ms);
            need_abort = true;
            win_slot = ws;
            win_idx = ws.index;
        }

        if (use_prefill and self.last_prefill_seq != 0) try self.waitReady(self.last_prefill_seq);

        const staged = try self.slabs.stageTopkAndWrapPhys(use_prefill, win_idx, topk_shape, topk_i32);
        job.topk_ptr = staged.topk_ptr;
        var out: ResolveOut = .{ .phys = staged.phys };
        errdefer _ = mlx.mlx_array_free(out.phys);

        const seq = self.next_seq + 1;
        if (win_slot) |ws| {
            try self.manager.ring.commit(ws, seq, seq + 1);
        }
        need_abort = true;
        self.next_seq = seq;
        self.next_seq_atomic.store(seq, .release);
        job.seq = seq;
        job.win_idx = win_idx;
        job.win_slot = win_slot;
        out.seq = seq;
        out.win_idx = win_idx;

        if (use_prefill) {
            self.prefill_retain_seq = seq;
            self.last_prefill_seq = seq;
        }

        try self.q.enqueue(&self.poisoned, job);
        try api.encodeExternalSignal(self.ev_gpu_step, seq);
        return out;
    }

    pub fn resolveJob(self: *Runtime, job: QueuedJob) !kv_offload.FetchResult {
        const rps: usize = self.layout.rows_per_slab;
        const topk_src: [*]const i32 = @ptrFromInt(job.topk_ptr);
        const n_elems: usize = job.topk_elems;

        // 1. Dedup valid logical rows (generation-stamped open addressing, zero allocs).
        const epoch = self.dedup.nextEpoch();
        var n_unique: u32 = 0;
        for (0..n_elems) |i| {
            const row_id = topk_src[i];
            if (row_id < 0 or @as(usize, @intCast(row_id)) >= job.nc) {
                self.dedup_remap[i] = -1;
                continue;
            }
            const reg: u32 = @intCast(row_id);
            const res = try self.dedup.intern(epoch, reg, &n_unique, self.dedup_pages.len);
            if (res.inserted) self.dedup_pages[res.idx] = reg / @as(u32, @intCast(rps));
            self.dedup_remap[i] = @intCast(res.idx);
        }

        // 2. Compact unique PAGES (first-appearance order) via the same epoch table.
        var n_pages_u32: u32 = 0;
        {
            const epoch2 = self.dedup.nextEpoch();
            for (0..n_unique) |v| {
                const pid = self.dedup_pages[v];
                const res = try self.dedup.intern(epoch2, pid, &n_pages_u32, self.dedup_phys.len);
                if (res.inserted) self.upage_list[res.idx] = pid;
                self.upage_rowidx[v] = res.idx;
            }
        }
        const n_pages: usize = n_pages_u32;
        if (job.use_prefill_slab and n_pages > self.prefill_slab_cap) return error.TooManyMisses;

        // 3. Fetch compact pages (prefill: stage into dedicated slab; decode: pool + pins).
        var fres: kv_offload.FetchResult = .{};
        if (job.use_prefill_slab) {
            if (n_pages > 0) {
                fres = try self.manager.fetchPrefill(job.req_slot, job.layer_ord, self.upage_list[0..n_pages], self.upage_phys[0..n_pages], null);
                const dst_all: [*]u8 = self.prefill_slab_ext.ptr;
                for (0..n_pages) |pi| {
                    const src = self.manager.pool.slabBytes(self.upage_phys[pi]);
                    @memcpy(dst_all[pi * @as(usize, self.geometry.page_bytes) ..][0..src.len], src);
                }
                for (self.upage_phys[0..n_pages]) |s| self.manager.pool.unpinSlab(s);
            }
        } else if (n_pages > 0) {
            fres = try self.manager.fetch(job.req_slot, job.layer_ord, self.upage_list[0..n_pages], self.upage_phys[0..n_pages], job.win_slot);
        }

        // 4. Remap rows -> packed phys rows (or -1) via unique-row -> compact-page index.
        const phys_dst: [*]i32 = blk: {
            if (job.use_prefill_slab) {
                break :blk @as([*]i32, @ptrCast(@alignCast(self.slabs.prefill_phys_ext.ptr)));
            }
            const base: usize = @as(usize, job.win_idx) * @as(usize, self.slabs.phys_per_window);
            const all: [*]i32 = @ptrCast(@alignCast(self.slabs.phys_ext.ptr));
            break :blk all + base;
        };
        for (0..n_elems) |i| {
            const u = self.dedup_remap[i];
            if (u < 0) {
                phys_dst[i] = -1;
                continue;
            }
            const row_id: u32 = @intCast(topk_src[i]);
            const sub_row: u32 = row_id % @as(u32, @intCast(rps));
            const k: usize = self.upage_rowidx[@intCast(u)];
            phys_dst[i] = if (job.use_prefill_slab)
                SlabLayout.packPhysRow(@intCast(k), sub_row)
            else
                SlabLayout.packPhysRow(self.upage_phys[k], sub_row);
        }

        // 5. Record compact unique pages as this layer's prev-step history for Phase-1 prefetch.
        const ls = self.layerState(job.req_slot, job.layer_ord);
        const save_n: u32 = @min(n_pages_u32, self.prev_cap);
        if (save_n > 0) @memcpy(ls.prev_pages[0..save_n], self.upage_list[0..save_n]);
        ls.prev_pages_len = save_n;
        return fres;
    }

    // ── Host Row Read/Write ──────────────────────────────────────────────────────────────────

    pub fn readRowsHost(self: *Runtime, req_slot: u8, kv_src_ord: u8, n_rows: usize, dst_codes: []u8, dst_scales: []u8) !void {
        if (api.core_mod.dryOn()) {
            @memset(dst_codes, 0);
            @memset(dst_scales, 0);
            return;
        }
        const Ctx = struct {
            layout: SlabLayout,
            dst_codes: []u8,
            dst_scales: []u8,
        };
        try Engine.readPagesHost(self, req_slot, kv_src_ord, n_rows, Ctx{
            .layout = self.layout,
            .dst_codes = dst_codes,
            .dst_scales = dst_scales,
        }, struct {
            fn copy(ctx: Ctx, src: []const u8, row0: usize, rows_here: usize) void {
                for (0..rows_here) |r| {
                    const srow = row0 + r;
                    const soff = r * ctx.layout.row_bytes;
                    @memcpy(ctx.dst_codes[srow * ctx.layout.codes_bytes ..][0..ctx.layout.codes_bytes], src[soff..][0..ctx.layout.codes_bytes]);
                    @memcpy(ctx.dst_scales[srow * ctx.layout.scales_bytes ..][0..ctx.layout.scales_bytes], src[soff + ctx.layout.scales_off ..][0..ctx.layout.scales_bytes]);
                }
            }
        }.copy);
    }

    pub fn writeRowsHost(self: *Runtime, req_slot: u8, kv_src_ord: u8, n_rows: usize, src_codes: []const u8, src_scales: []const u8) !void {
        const Ctx = struct {
            layout: SlabLayout,
            src_codes: []const u8,
            src_scales: []const u8,
        };
        try Engine.writePagesHost(self, req_slot, kv_src_ord, n_rows, Ctx{
            .layout = self.layout,
            .src_codes = src_codes,
            .src_scales = src_scales,
        }, struct {
            fn copy(ctx: Ctx, dst: []u8, row0: usize, rows_here: usize) void {
                for (0..rows_here) |r| {
                    const srow = row0 + r;
                    const doff = r * ctx.layout.row_bytes;
                    @memcpy(dst[doff..][0..ctx.layout.codes_bytes], ctx.src_codes[srow * ctx.layout.codes_bytes ..][0..ctx.layout.codes_bytes]);
                    @memcpy(dst[doff + ctx.layout.scales_off ..][0..ctx.layout.scales_bytes], ctx.src_scales[srow * ctx.layout.scales_bytes ..][0..ctx.layout.scales_bytes]);
                }
            }
        }.copy);
    }

    // ── Warm & Stats ─────────────────────────────────────────────────────────────────────────

    /// Compiles both slab kernels on `act`'s dtype via one-row dummy launches (no state mutated).
    pub fn warmKernels(self: *Runtime, sc: *sc_mod.Scope, act: mlx.mlx_dtype) !void {
        if (api.core_mod.dryOn()) return;
        {
            const codes = try sc.zeros(&.{ 1, ci(self.layout.codes_bytes) }, .uint8);
            const scales = try sc.zeros(&.{ 1, ci(self.layout.scales_bytes) }, .uint8);
            const phys_zero = [_]i32{0};
            const phys_arr = try sc.ints(&phys_zero, &.{1});
            const meta_v = [_]i32{
                0,
                1,
                ci(self.layout.page_bytes),
                ci(self.layout.row_bytes),
                ci(self.layout.rows_per_slab),
                ci(self.layout.codes_bytes),
                ci(self.layout.scales_off),
                ci(self.layout.scales_bytes),
                ci(self.n_slabs),
            };
            const meta_arr = try sc.ints(&meta_v, &.{meta_v.len});
            _ = try metal_def.launchInPlace(sc.s, &append_comp_slab_def, &.{ codes, scales, phys_arr, meta_arr }, &.{.{ .shape = &.{ ci(self.n_slabs), ci(self.layout.page_bytes) }, .dt = .uint8 }}, .{ @max(self.layout.codes_bytes + self.layout.scales_bytes, 1), 1, 1 }, .{ 256, 1, 1 }, &.{}, &.{}, &.{self.slabs.slab_pool_arr});
        }
        {
            const topk = try sc.zeros(&.{ 1, 1 }, .int32);
            const meta_v = [_]i32{
                ci(self.n_slabs),
                ci(self.layout.page_bytes),
                ci(self.layout.row_bytes),
                ci(self.layout.rows_per_slab),
                ci(self.layout.codes_bytes),
                ci(self.layout.scales_off),
                1,
                1,
                0,
                ci(self.max_pages),
            };
            const meta_arr = try sc.ints(&meta_v, &.{meta_v.len});
            var outs: [2]Arr = undefined;
            try metal_def.launch(sc.s, &unpack_picks_slab_def, &.{ self.slabs.slab_pool_arr, self.slabs.page_lut_arr, topk, meta_arr }, &.{ .{ .shape = &.{ ci(1), ci(self.layout.head_dim) }, .dt = act }, .{ .shape = &.{ 1, 1 }, .dt = .int32 } }, .{ @max(self.layout.codes_bytes / 4, 1), 1, 1 }, .{ 256, 1, 1 }, &.{ .{ .name = "G", .v = ci(self.layout.group) }, .{ .name = "MODE", .v = qat_mod.packMode(.fp4_e4m3) } }, &.{.{ .name = "T", .dt = act }}, &outs);
            _ = try sc.keep(outs[0]);
            errdefer _ = mlx.mlx_array_free(outs[1]);
            _ = try sc.keep(outs[1]);
        }
    }

    pub fn stats(self: *Runtime) kv_offload.OffloadStats {
        return self.manager.stats();
    }

    pub fn counters(self: *const Runtime) RuntimeCounters {
        return .{
            .jobs_resolved = self.ctr.jobs_resolved.load(.acquire),
            .direct_lut_hits = self.ctr.direct_lut_hits.load(.acquire),
            .prefetches_issued = self.ctr.prefetches_issued.load(.acquire),
            .prefetches_skipped_expert = self.ctr.prefetches_skipped_expert.load(.acquire),
            .aborts = self.ctr.aborts.load(.acquire),
            .worker_errors = self.worker_errors.load(.acquire),
            .direct_to_ssd_transitions = self.ctr.direct_to_ssd_transitions.load(.acquire),
        };
    }

    pub fn logStats(self: *Runtime) void {
        const s = self.stats();
        const c = self.counters();
        std.debug.print("[dsv41-offload] hits={d} misses={d} evictions={d} preads={d} pwrites={d} free_slabs={d} jobs={d} direct_hits={d} transitions={d} errors={d}\n", .{ s.pool_hits, s.pool_misses, s.evictions, s.preads, s.pwrites, s.free_slabs, c.jobs_resolved, c.direct_lut_hits, c.direct_to_ssd_transitions, c.worker_errors });
    }
};

comptime {
    std.debug.assert(@sizeOf(Runtime) > 0);
}
