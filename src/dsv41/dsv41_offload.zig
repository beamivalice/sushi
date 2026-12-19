//! DeepSeek-V4.1 SSD KV-offload runtime: bridges the compressed-KV slab pool (16 KiB
//! `dsv41_slab_layout` pages, `ls.comp` of the `isKvSource` layers only) with Cooler's
//! dual-path `MTLSharedEvent` sync (`src/tensor/api.zig`) and the engine-neutral
//! `kv_offload.Manager` (`src/kv_offload/mod.zig`).
//!
//! Two read paths, seamless at runtime:
//! - **Direct LUT (zero-event):** while `direct_lut_enabled` (opts + env) and the manager
//!   has never evicted, appended pages stay pinned tails recorded in the GPU-visible
//!   `page_lut[slot, kv_src, page] = slab_id` (`-1` absent) and `unpackPicks` reads them
//!   with a single in-place Metal launch — no events, no worker, no SSD.
//! - **Split-CB SSD:** once the pool fills (`free_slabs <= headroom` or evictions > 0) the
//!   runtime transitions (`transitionDirectToSsd`): GPU writes are flushed, sealed pages
//!   beyond `keep_unsealed_tails` are pushed to the manager, and every later read resolves
//!   logical rows on the CPU listener thread (`ev_gpu_step` -> dedup fetch -> remap into
//!   the per-window `phys` slab -> `ev_cpu_ready`), exactly like `step5_offload`.
//!
//! `plan.Mode.dry` (`api.core_mod.dryOn()`) is a strict no-op in `appendComp`/`unpackPicks`:
//! kernels launch against scratch slab 0 / LUT offset 0 with zero allocs, events or I/O.
const std = @import("std");
const api = @import("../tensor/api.zig");
const kv_offload = @import("../kv_offload/mod.zig");
const governor_mod = @import("../ssd_io_governor.zig");
const timeline = @import("../timeline_trace.zig");
const mlx = @import("../mlx.zig");
const metal_def = @import("../metal_def.zig");
const dsv41_config = @import("dsv41_config.zig");
const dsv41_slab_layout = @import("dsv41_slab_layout.zig");
const qat_mod = @import("dsv41_qat.zig");
const sc_mod = @import("dsv41_scope.zig");

pub const SlabLayout = dsv41_slab_layout.SlabLayout;
const Arr = sc_mod.A;
const SlabId = kv_offload.SlabId;
const W_INFLIGHT = kv_offload.window.W_INFLIGHT;
const ci = sc_mod.ci;
const dim = sc_mod.dim;

pub const max_slots_cap: usize = @import("dsv41_store.zig").max_joined_slots;
pub const max_kv_sources: usize = 16;
pub const max_tail_frames: usize = 128;
pub const max_batch_pages: usize = 128;
pub const default_keep_unsealed_tails: u8 = 2;

/// Pinned tail slabs kept per `(req_slot, kv_src_ord)`.
pub const TailFrame = struct {
    page_id: u32 = 0,
    slab: SlabId = kv_offload.types.invalid_slab,
    mode: enum { sealed_file, pinned_direct } = .sealed_file,
};

pub const TailTracker = struct {
    frames: [max_tail_frames]TailFrame = @splat(.{}),
    len: u8 = 0,

    pub fn find(self: *const TailTracker, page_id: u32) ?usize {
        for (0..self.len) |i| {
            if (self.frames[i].page_id == page_id) return i;
        }
        return null;
    }

    pub fn append(self: *TailTracker, frame: TailFrame) !void {
        if (self.len >= max_tail_frames) return error.Dsv41TailOverflow;
        self.frames[self.len] = frame;
        self.len += 1;
    }

    pub fn orderedRemove(self: *TailTracker, idx: usize) TailFrame {
        const out = self.frames[idx];
        var i = idx;
        while (i + 1 < self.len) : (i += 1) {
            self.frames[i] = self.frames[i + 1];
        }
        self.len -= 1;
        self.frames[self.len] = .{};
        return out;
    }
};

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
    /// The phys/topk staging cap derives from `16 * index_topk` in `create`
    /// (see `prefill_phys_cap`), so this no longer also sizes the i32 buffers.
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

// ── Slab Metal kernels (sources supplied by the kernels owner; `source = ""` for now) ──────────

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

const job_queue_cap: usize = W_INFLIGHT * 2;
const max_deferred_seals: usize = 256;

const QueuedJob = struct {
    seq: u64 = 0,
    win_idx: u32 = 0,
    win_slot: ?*kv_offload.window.Slot = null,
    /// Sentinel job used by `flushEpoch` to drain window unpins without fetching pages.
    drain_only: bool = false,
    req_slot: u8 = 0,
    kv_src_ord: u8 = 0,
    nc: usize = 0,
    topk_ptr: usize = 0,
    topk_elems: u32 = 0,
    is_prefill: bool = false,
    page_count: u32 = 0,
    use_prefill_slab: bool = false,
};

const DeferredSeal = struct {
    slab: SlabId = kv_offload.types.invalid_slab,
    ready_seq: u64 = 0,
    req_slot: u8 = 0,
    kv_src_ord: u8 = 0,
    page_id: u32 = 0,
};

/// Per-(req_slot, kv_src_ord) bookkeeping. `tails` is the source of truth for pinned
/// append frames; `direct_unsealed_hi` is the first page NOT in the direct LUT (pages
/// `[0, hi)` are pinned tails recorded in `page_lut` while direct mode is live).
pub const LayerState = struct {
    used_rows: usize = 0,
    direct_unsealed_hi: u32 = 0,
    active: bool = false,
    tails: TailTracker = .{},
    // prev-step unique pages (host-predictive Phase-1 prefetch history)
    prev_pages: []u32 = &.{},
    prev_pages_len: u32 = 0,
};

/// `SUSHI_KV_OFFLOAD_DIRECT_LUT=0` forces Split-CB mode; any other value (or unset) allows it.
fn directLutEnvOff() bool {
    const v = std.c.getenv("SUSHI_KV_OFFLOAD_DIRECT_LUT") orelse return false;
    return v[0] == '0' and v[1] == 0;
}

pub const KvpPinGuard = struct {
    ctx: ?*anyopaque,
    entry_id: u64,
    unpin_fn: *const fn (?*anyopaque, u64) void,
};

pub const Runtime = struct {
    kvp_pins: [max_slots_cap]?KvpPinGuard = @splat(null),
    gpa: std.mem.Allocator,
    cfg: dsv41_config.Config,
    geometry: kv_offload.PageGeometry,
    layout: SlabLayout,
    n_slabs: u32,
    n_kv_sources: u32,
    max_slots: u8,
    max_pages: u32,
    max_window_rows: u32,
    prefill_slab_cap: u32, // = @max(opts.prefill_entries, 1) (default 2048 slabs = 32 MiB)
    prefill_phys_cap: u32, // = @max(prefill_slab_cap, 16 * @max(opts.cfg.index_topk, 1)) (32768 i32s = 128 KiB!)
    keep_unsealed_tails: u8,
    register_cooler_hooks: bool,
    cooler_hook: api.OffloadRegistration = undefined,
    lru_headroom_slabs: u32,
    gov: *governor_mod.Governor,

    /// Single contiguous GPU-visible `MTLStorageModeShared` slab pool (`.arena` set).
    slab_pool_ext: *api.ExternalSlab,
    slab_pool_arr: Arr,
    /// GPU-visible direct-LUT page table `int32[max_slots * n_kv * max_pages]`, `-1` absent.
    page_lut_ext: *api.ExternalSlab,
    page_lut_arr: Arr,
    /// Per-window remapped `phys_row[w]` indirection for Split-CB reads.
    phys_ext: *api.ExternalSlab,
    phys_arr_template: Arr,
    phys_per_window: u32,
    /// Dedicated single-slot phys slab for prefill windows (not multiplied by `W_INFLIGHT`).
    prefill_phys_ext: *api.ExternalSlab,
    prefill_phys_arr: Arr,
    /// Dedicated single-slot materialized slab for prefill fetches (`prefill_slab_cap` pages' worth).
    prefill_slab_ext: *api.ExternalSlab,
    prefill_slab_arr: Arr,
    /// Persistent `.mapped` GPU->CPU staging rings for `topk_i32` so `scheduleResolve`
    /// never retains plan-arena tensors across `endExec` (zero `PlanEscape`), mirroring
    /// `qwen4_offload`'s `blocks_slab_ext` pattern.
    topk_stage_ext: *api.ExternalSlab,
    prefill_topk_stage_ext: *api.ExternalSlab,

    manager: *kv_offload.Manager,
    ev_gpu_step: api.SharedEvent,
    ev_cpu_ready: api.SharedEvent,
    listener: api.SharedEventListener,

    next_seq: u64 = 0,
    next_seq_atomic: std.atomic.Value(u64) = .init(0),
    test_exhaust_page: if (@import("builtin").is_test) ?u32 else void = if (@import("builtin").is_test) null else {},
    layers: []LayerState,
    slot_gen: [max_slots_cap]u32 = @splat(0),
    slot_free: [max_slots_cap]bool = @splat(true),
    slot_req_gen: [max_slots_cap]u32 = @splat(0),
    next_req_gen: u32 = 1,

    direct_lut_enabled: bool = false,
    allow_direct_lut: bool = true,

    q_mu: std.Io.Mutex = .init,
    q_cv: std.Io.Condition = .init,
    q_buf: [job_queue_cap]QueuedJob = @splat(.{}),
    q_head: usize = 0,
    q_tail: usize = 0,
    q_len: usize = 0,
    q_done_seq: u64 = 0,
    stop: bool = false,
    worker_busy: std.atomic.Value(bool) = .init(false),
    poisoned: std.atomic.Value(bool) = .init(false),

    seal_mu: std.Io.Mutex = .init,
    deferred_seals: [max_deferred_seals]DeferredSeal = @splat(.{}),
    deferred_seals_n: usize = 0,
    deferred_seals_count: std.atomic.Value(usize) = .init(0),

    /// Seq of the in-flight prefill staged job (0 = idle); guards `drainPrefillWindow`.
    prefill_retain_seq: u64 = 0,
    /// Last prefill job seq using the single-slot `prefill_*_ext` buffers (0 = none).
    /// `prefill_retain_seq` alone is cleared by `drainPrefillWindow` *before* the GPU
    /// unpack CB consuming the staged pages is guaranteed retired, so the next prefill
    /// `scheduleResolve` must still `waitReady(last_prefill_seq)` before overwriting
    /// `prefill_phys_ext`/`prefill_slab_ext` at offset 0 (PR #848 `last_prefill_seq` port).
    last_prefill_seq: u64 = 0,

    /// Worker-exclusive scratch (zero heap allocs after create).
    dedup_pages: []u32,
    dedup_phys: []SlabId,
    dedup_remap: []i32,
    /// Compact unique-page list / phys / unique-row->page-index maps (worker-exclusive).
    upage_list: []u32,
    upage_phys: []SlabId,
    upage_rowidx: []u32,
    dedup_ht_keys: []u32,
    dedup_ht_vals: []u32,
    dedup_ht_gen: []u32,
    dedup_ht_mask: u32,
    dedup_epoch: u32 = 0,
    predict_scratch: []u32,
    prev_cap: u32,

    jobs_resolved: std.atomic.Value(u64) = .init(0),
    direct_lut_hits: std.atomic.Value(u64) = .init(0),
    prefetches_issued: std.atomic.Value(u64) = .init(0),
    prefetches_skipped_expert: std.atomic.Value(u64) = .init(0),
    aborts: std.atomic.Value(u64) = .init(0),
    worker_errors: std.atomic.Value(u64) = .init(0),
    direct_to_ssd_transitions: std.atomic.Value(u64) = .init(0),
    tl_signal_ts: [64]std.atomic.Value(u64) = @splat(.init(0)),
    tl_signal_seq: [64]std.atomic.Value(u64) = @splat(.init(0)),
    tl_signal_layer: [64]std.atomic.Value(i32) = @splat(.init(-1)),

    worker: ?std.Thread = null,

    fn io() std.Io {
        return std.Io.Threaded.global_single_threaded.io();
    }

    /// Number of currently allocated request slots (at least 1 for headroom math).
    fn activeSlotCount(self: *const Runtime) u32 {
        var n: u32 = 0;
        for (self.slot_free[0..self.max_slots]) |free| {
            if (!free) n += 1;
        }
        return @max(n, 1);
    }

    fn lutIndex(self: *const Runtime, req_slot: u8, kv_src_ord: u8, page: u32) usize {
        return ((@as(usize, req_slot) * @as(usize, self.n_kv_sources)) + kv_src_ord) * @as(usize, self.max_pages) + page;
    }

    pub fn layerState(self: *Runtime, req_slot: u8, kv_src_ord: u8) *LayerState {
        return &self.layers[@as(usize, req_slot) * @as(usize, self.n_kv_sources) + kv_src_ord];
    }

    fn lutPtr(self: *Runtime, req_slot: u8, kv_src_ord: u8, page: u32) *i32 {
        const all: [*]i32 = @ptrCast(@alignCast(self.page_lut_ext.ptr));
        return &all[self.lutIndex(req_slot, kv_src_ord, page)];
    }

    fn releaseDirectUnsealedPages(self: *Runtime, req_slot: u8, kv_src_ord: u8, from_page: u32, commit_seal: bool) void {
        const ls = self.layerState(req_slot, kv_src_ord);
        const lut_base = self.lutBase(req_slot, kv_src_ord);
        const all_lut: [*]i32 = @ptrCast(@alignCast(self.page_lut_ext.ptr));
        const hi: usize = @min(@as(usize, ls.direct_unsealed_hi), @as(usize, self.max_pages));
        if (@as(usize, from_page) < hi) {
            var pg: usize = from_page;
            while (pg < hi) : (pg += 1) {
                const raw_id = all_lut[lut_base + pg];
                if (raw_id >= 0 and ls.tails.find(@intCast(pg)) == null) {
                    if (commit_seal) self.manager.sealTail(@intCast(raw_id)) else self.manager.releaseTail(@intCast(raw_id));
                }
                all_lut[lut_base + pg] = -1;
            }
        }
        if (from_page < ls.direct_unsealed_hi) ls.direct_unsealed_hi = from_page;
    }

    fn ageDirectTails(ls: *LayerState, before_page: u32, keep: usize) void {
        var i: usize = 0;
        while (i < ls.tails.len and @as(usize, ls.tails.len) > keep) {
            const f = ls.tails.frames[i];
            if (f.page_id < before_page) {
                const removed = ls.tails.orderedRemove(i);
                ls.direct_unsealed_hi = @max(ls.direct_unsealed_hi, removed.page_id + 1);
            } else {
                i += 1;
            }
        }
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

        const rows_per_slab: usize = layout.rows_per_slab;
        const need_rows: usize = @max(@as(usize, opts.geometry.page_tokens), rows_per_slab);
        _ = need_rows;
        const max_window_rows: u32 = @max(opts.max_window_rows, 1);
        const phys_per_window: u32 = max_window_rows * @max(opts.cfg.index_topk, 1);
        // Decoupled prefill caps (16x wider Split-CB sub-tiles at zero extra slab RAM):
        // - `prefill_slab_cap` bounds unique PAGES staged in `prefill_slab_ext`
        //   (16 KiB each) and the Manager's fetch batch. It is the ONLY cap the
        //   slab buffer needs: a wide sub-tile's picks touch at most
        //   `total_pages(nc)` distinct pages, and `maxPrefillSubSpan` widens only
        //   while that stays within the pool-usable slab budget.
        // - `prefill_phys_cap` bounds topk ELEMENTS (4 B i32s) per prefill job:
        //   16 query rows * `index_topk` picks. Coupled sizing forced
        //   `prefill_entries/topk` = 1 row/job; decoupling admits 16 rows/job.
        const prefill_slab_cap: u32 = @max(opts.prefill_entries, 1);
        const prefill_phys_cap: u32 = @max(prefill_slab_cap, @as(u32, 16) * @max(opts.cfg.index_topk, 1));
        const max_elems: u32 = @max(phys_per_window, prefill_phys_cap);
        // Manager fetch scratch (`reqs`/`miss_*`/ring pins) holds UNIQUE PAGES only:
        // decode pages <= `max_unique_pages_per_window`, prefill pages <=
        // `prefill_slab_cap` (`resolveJob` guards the latter before fetching).
        // Never size it by `prefill_phys_cap` (32768) -- unique pages never reach it.
        const manager_max_fetch: u32 = @max(opts.geometry.max_unique_pages_per_window, @max(prefill_slab_cap, 1));
        // Worker scratch: unique ROWS (`dedup_pages`, `dedup_phys`, `upage_rowidx`)
        // can reach `max_elems` = `prefill_phys_cap` on a 16-row sub-tile, while
        // unique PAGES (`upage_list`, `upage_phys`) stay <= pages bound. Sizing
        // every parallel array (and the dedup hash table) from `max_fetch =
        // @max(max_unique_pages_per_window, max_elems)` guarantees zero overflow.
        const max_fetch: u32 = @max(opts.geometry.max_unique_pages_per_window, max_elems);
        const dedup_cap: u32 = @max(max_fetch, prefill_phys_cap);

        const pool_bytes: usize = @as(usize, opts.n_slabs) * @as(usize, opts.geometry.page_bytes);
        const slab_pool_ext = try api.allocExternalSlab(pool_bytes);
        errdefer api.freeExternalSlab(slab_pool_ext);
        const slab_pool_arr = try api.wrapExternalSlab(slab_pool_ext, 0, &.{ ci(opts.n_slabs), ci(opts.geometry.page_bytes) }, .uint8);
        errdefer api.free(slab_pool_arr);

        const lut_elems: usize = @as(usize, opts.max_slots) * @as(usize, n_kv) * @as(usize, opts.max_pages);
        const lut_bytes: usize = lut_elems * @sizeOf(i32);
        const page_lut_ext = try api.allocExternalSlab(lut_bytes);
        errdefer api.freeExternalSlab(page_lut_ext);
        @memset(page_lut_ext.bytes(), 0xFF);
        const page_lut_arr = try api.wrapExternalSlab(page_lut_ext, 0, &.{ci(lut_elems)}, .int32);
        errdefer api.free(page_lut_arr);

        const phys_bytes: usize = @as(usize, W_INFLIGHT) * @as(usize, phys_per_window) * @sizeOf(i32);
        const phys_ext = try api.allocExternalSlab(@max(phys_bytes, 4096));
        errdefer api.freeExternalSlab(phys_ext);
        @memset(phys_ext.bytes(), 0xFF);
        const phys_arr_template = try api.wrapExternalSlab(phys_ext, 0, &.{ci(phys_per_window)}, .int32);
        errdefer api.free(phys_arr_template);

        const prefill_phys_bytes: usize = @as(usize, prefill_phys_cap) * @sizeOf(i32);
        const prefill_phys_ext = try api.allocExternalSlab(@max(prefill_phys_bytes, 4096));
        errdefer api.freeExternalSlab(prefill_phys_ext);
        @memset(prefill_phys_ext.bytes(), 0xFF);
        const prefill_phys_arr = try api.wrapExternalSlab(prefill_phys_ext, 0, &.{ci(prefill_phys_cap)}, .int32);
        errdefer api.free(prefill_phys_arr);

        const prefill_slab_bytes: usize = @as(usize, prefill_slab_cap) * @as(usize, opts.geometry.page_bytes);
        const prefill_slab_ext = try api.allocExternalSlab(@max(prefill_slab_bytes, 4096));
        errdefer api.freeExternalSlab(prefill_slab_ext);
        const prefill_slab_arr = try api.wrapExternalSlab(prefill_slab_ext, 0, &.{ ci(prefill_slab_cap), ci(opts.geometry.page_bytes) }, .uint8);
        errdefer api.free(prefill_slab_arr);

        const topk_stage_ext = try api.allocExternalSlab(@max(phys_bytes, 4096));
        errdefer api.freeExternalSlab(topk_stage_ext);
        @memset(topk_stage_ext.bytes(), 0xFF);
        const prefill_topk_stage_ext = try api.allocExternalSlab(@max(prefill_phys_bytes, 4096));
        errdefer api.freeExternalSlab(prefill_topk_stage_ext);
        @memset(prefill_topk_stage_ext.bytes(), 0xFF);

        const gov = opts.gov orelse governor_mod.global();
        const manager = try kv_offload.Manager.create(gpa, .{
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
            .backing = slab_pool_ext.alignedBytes(),
        });
        errdefer manager.destroy();

        const ev_gpu_step = try api.newSharedEvent();
        errdefer ev_gpu_step.release();
        const ev_cpu_ready = try api.newSharedEvent();
        errdefer ev_cpu_ready.release();
        var listener = try api.SharedEventListener.init();
        errdefer listener.deinit();

        const prev_cap: u32 = @max(max_fetch, phys_per_window);
        const n_pairs: usize = @as(usize, opts.max_slots) * @as(usize, n_kv);
        const layers = try gpa.alloc(LayerState, n_pairs);
        errdefer gpa.free(layers);
        for (layers) |*ls| ls.* = .{};
        errdefer for (layers) |*ls| if (ls.prev_pages.len != 0) gpa.free(ls.prev_pages);
        for (layers) |*ls| {
            ls.prev_pages = gpa.alloc(u32, prev_cap) catch |e| return e;
            @memset(ls.prev_pages, 0);
        }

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
        var ht_cap: usize = 64;
        while (ht_cap < @as(usize, dedup_cap) * 2) ht_cap *= 2;
        const dedup_ht_keys = try gpa.alloc(u32, ht_cap);
        errdefer gpa.free(dedup_ht_keys);
        const dedup_ht_vals = try gpa.alloc(u32, ht_cap);
        errdefer gpa.free(dedup_ht_vals);
        const dedup_ht_gen = try gpa.alloc(u32, ht_cap);
        errdefer gpa.free(dedup_ht_gen);
        @memset(dedup_ht_gen, 0);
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
            .n_kv_sources = n_kv,
            .max_slots = opts.max_slots,
            .max_pages = opts.max_pages,
            .max_window_rows = max_window_rows,
            .prefill_slab_cap = prefill_slab_cap,
            .prefill_phys_cap = prefill_phys_cap,
            .keep_unsealed_tails = opts.keep_unsealed_tails,
            .register_cooler_hooks = opts.register_cooler_hooks,
            .lru_headroom_slabs = opts.lru_headroom_slabs,
            .gov = gov,
            .slab_pool_ext = slab_pool_ext,
            .slab_pool_arr = slab_pool_arr,
            .page_lut_ext = page_lut_ext,
            .page_lut_arr = page_lut_arr,
            .phys_ext = phys_ext,
            .phys_arr_template = phys_arr_template,
            .phys_per_window = phys_per_window,
            .prefill_phys_ext = prefill_phys_ext,
            .prefill_phys_arr = prefill_phys_arr,
            .prefill_slab_ext = prefill_slab_ext,
            .prefill_slab_arr = prefill_slab_arr,
            .topk_stage_ext = topk_stage_ext,
            .prefill_topk_stage_ext = prefill_topk_stage_ext,
            .manager = manager,
            .ev_gpu_step = ev_gpu_step,
            .ev_cpu_ready = ev_cpu_ready,
            .listener = listener,
            .layers = layers,
            .direct_lut_enabled = opts.allow_direct_lut and !directLutEnvOff(),
            .allow_direct_lut = opts.allow_direct_lut,
            .dedup_pages = dedup_pages,
            .dedup_phys = dedup_phys,
            .dedup_remap = dedup_remap,
            .upage_list = upage_list,
            .upage_phys = upage_phys,
            .upage_rowidx = upage_rowidx,
            .dedup_ht_keys = dedup_ht_keys,
            .dedup_ht_vals = dedup_ht_vals,
            .dedup_ht_gen = dedup_ht_gen,
            .dedup_ht_mask = @intCast(ht_cap - 1),
            .predict_scratch = predict_scratch,
            .prev_cap = prev_cap,
        };

        self.worker = try std.Thread.spawn(.{}, workerMain, .{self});
        errdefer self.stopWorker();

        if (opts.register_cooler_hooks) {
            self.cooler_hook.register(.{
                .abort_fn = abortCallback,
                .reset_fn = resetCallback,
                .inflight_fn = inflightCallback,
                .drain_fn = drainCallback,
                .ctx = self,
            });
        }
        return self;
    }

    fn deinit(self: *Runtime) void {
        // Keep abort callbacks live until the last GPU wait has retired.
        api.synchronize(api.stream()) catch {};
        if (self.register_cooler_hooks) self.cooler_hook.unregister();
        self.stopWorker();
        if (self.jobs_resolved.load(.acquire) > 0 or self.direct_lut_hits.load(.acquire) > 0 or self.stats().pwrites > 0) self.logStats();
        self.manager.destroy();
        for (0..self.max_slots) |slot| self.setKvpPin(@intCast(slot), null);
        self.listener.deinit();
        self.ev_cpu_ready.release();
        self.ev_gpu_step.release();
        api.free(self.slab_pool_arr);
        api.free(self.page_lut_arr);
        api.free(self.phys_arr_template);
        api.free(self.prefill_phys_arr);
        api.free(self.prefill_slab_arr);
        // PR #848 batch teardown: one sync above covers the whole batch (no per-slab
        // `syncState` stalls); a single trailing sync guards the last frees.
        api.freeExternalSlabNoSync(self.prefill_slab_ext);
        api.freeExternalSlabNoSync(self.prefill_topk_stage_ext);
        api.freeExternalSlabNoSync(self.topk_stage_ext);
        api.freeExternalSlabNoSync(self.prefill_phys_ext);
        api.freeExternalSlabNoSync(self.phys_ext);
        api.freeExternalSlabNoSync(self.page_lut_ext);
        api.freeExternalSlabNoSync(self.slab_pool_ext);
        api.synchronize(api.stream()) catch {};
        const gpa = self.gpa;
        for (self.layers) |*ls| if (ls.prev_pages.len != 0) gpa.free(ls.prev_pages);
        gpa.free(self.layers);
        gpa.free(self.dedup_pages);
        gpa.free(self.dedup_phys);
        gpa.free(self.dedup_remap);
        gpa.free(self.upage_list);
        gpa.free(self.upage_phys);
        gpa.free(self.upage_rowidx);
        gpa.free(self.dedup_ht_keys);
        gpa.free(self.dedup_ht_vals);
        gpa.free(self.dedup_ht_gen);
        gpa.free(self.predict_scratch);
        self.* = undefined;
    }

    pub fn destroy(self: *Runtime) void {
        const gpa = self.gpa;
        self.deinit();
        gpa.destroy(self);
    }

    fn stopWorker(self: *Runtime) void {
        const io_ = io();
        self.q_mu.lockUncancelable(io_);
        self.stop = true;
        self.q_cv.broadcast(io_);
        self.q_mu.unlock(io_);
        self.listener.abort();
        if (self.worker) |th| {
            th.join();
            self.worker = null;
        }
    }

    // ── Slot lifecycle ─────────────────────────────────────────────────────────────────────────

    pub fn allocSlot(self: *Runtime) !u8 {
        for (0..@as(usize, self.max_slots)) |i| {
            if (self.slot_free[i]) {
                self.slot_free[i] = false;
                const slot: u8 = @intCast(i);
                const gen = self.next_req_gen;
                self.next_req_gen +%= 1;
                if (self.next_req_gen == 0) self.next_req_gen = 1;
                self.slot_req_gen[i] = gen;
                self.slot_gen[i] = gen;
                self.manager.beginRequest(slot, gen, null) catch |e| {
                    self.slot_free[i] = true;
                    return e;
                };
                for (0..@as(usize, self.n_kv_sources)) |k| {
                    const ls = self.layerState(slot, @intCast(k));
                    ls.used_rows = 0;
                    ls.direct_unsealed_hi = 0;
                    ls.active = true;
                    ls.tails = .{};
                    ls.prev_pages_len = 0;
                }
                return slot;
            }
        }
        return error.NoSlots;
    }

    pub fn freeSlot(self: *Runtime, req_slot: u8) void {
        if (req_slot >= self.max_slots) return;
        self.flushEpoch() catch {};
        self.flushDeferredSealsForSlot(req_slot, null, true);
        for (0..@as(usize, self.n_kv_sources)) |k| {
            const ord: u8 = @intCast(k);
            self.releaseDirectUnsealedPages(req_slot, ord, 0, false);
            const ls = self.layerState(req_slot, ord);
            for (ls.tails.frames[0..ls.tails.len]) |f| {
                if (f.mode == .pinned_direct) self.manager.releaseTail(f.slab) else self.manager.releaseTail(f.slab);
            }
            ls.tails = .{};
            ls.used_rows = 0;
            ls.direct_unsealed_hi = 0;
            ls.active = false;
            ls.prev_pages_len = 0;
            const lut = self.lutBase(req_slot, @intCast(k));
            const all: [*]i32 = @ptrCast(@alignCast(self.page_lut_ext.ptr));
            @memset(all[lut..][0..self.max_pages], -1);
        }
        _ = self.manager.endRequest(req_slot, null) catch {};
        self.setKvpPin(req_slot, null);
        self.slot_free[req_slot] = true;
    }

    fn lutBase(self: *const Runtime, req_slot: u8, kv_src_ord: u8) usize {
        return ((@as(usize, req_slot) * @as(usize, self.n_kv_sources)) + kv_src_ord) * @as(usize, self.max_pages);
    }

    pub fn resetSlot(self: *Runtime, req_slot: u8) !void {
        if (api.core_mod.dryOn()) return;
        if (req_slot >= self.max_slots) return error.InvalidSlot;
        if (!self.slot_free[req_slot]) {
            try self.truncateSlotInternal(req_slot);
            self.setKvpPin(req_slot, null);
        } else {
            for (0..@as(usize, self.n_kv_sources)) |k| {
                const ls = self.layerState(req_slot, @intCast(k));
                ls.used_rows = 0;
                ls.direct_unsealed_hi = 0;
                ls.prev_pages_len = 0;
            }
        }
    }

    pub fn resetAllSlots(self: *Runtime) void {
        for (0..@as(usize, self.max_slots)) |i| {
            const slot: u8 = @intCast(i);
            if (!self.slot_free[i]) self.resetSlot(slot) catch {};
        }
    }

    fn truncateSlotInternal(self: *Runtime, req_slot: u8) !void {
        self.flushEpoch() catch {};
        self.flushDeferredSealsForSlot(req_slot, null, true);
        for (0..@as(usize, self.n_kv_sources)) |k| {
            const ord: u8 = @intCast(k);
            self.releaseDirectUnsealedPages(req_slot, ord, 0, false);
            const ls = self.layerState(req_slot, ord);
            for (ls.tails.frames[0..ls.tails.len]) |f| self.manager.releaseTail(f.slab);
            ls.tails = .{};
            _ = self.manager.truncateLayer(req_slot, ord, 0) catch 0;
            const lut = self.lutBase(req_slot, ord);
            const all: [*]i32 = @ptrCast(@alignCast(self.page_lut_ext.ptr));
            @memset(all[lut..][0..self.max_pages], -1);
            ls.used_rows = 0;
            ls.direct_unsealed_hi = 0;
            ls.prev_pages_len = 0;
        }
    }

    pub fn setKvpPin(self: *Runtime, slot: u8, pin: ?KvpPinGuard) void {
        const previous = self.kvp_pins[slot];
        self.kvp_pins[slot] = pin;
        if (previous) |old| old.unpin_fn(old.ctx, old.entry_id);
    }

    // ── Cooler hooks (abort / inflight / drain) ────────────────────────────────────────────────

    fn resetCallback(raw: ?*anyopaque) void {
        const self: *Runtime = @ptrCast(@alignCast(raw.?));
        if (self.poisoned.load(.acquire)) self.resetAfterAbort();
    }

    fn abortCallback(raw: *anyopaque, failed_seq: u64) void {
        const self: *Runtime = @ptrCast(@alignCast(raw));
        self.poisoned.store(true, .release);
        _ = self.aborts.fetchAdd(1, .acq_rel);
        self.manager.poison();
        const io_ = io();
        self.q_mu.lockUncancelable(io_);
        const watermark = @max(failed_seq, self.next_seq_atomic.load(.acquire), self.ev_gpu_step.signaledValue(), self.ev_cpu_ready.signaledValue());
        const target_ready = watermark + 65536;
        if (target_ready > self.ev_cpu_ready.signaledValue()) {
            self.ev_cpu_ready.setSignaledValue(target_ready);
        }
        self.listener.abort();
        if (!self.worker_busy.load(.acquire) and self.q_len == 0) {
            self.manager.abort();
        }
        self.q_cv.broadcast(io_);
        self.q_mu.unlock(io_);
    }

    fn inflightCallback(raw: *anyopaque) bool {
        const self: *Runtime = @ptrCast(@alignCast(raw));
        const io_ = io();
        self.q_mu.lockUncancelable(io_);
        defer self.q_mu.unlock(io_);
        if (self.worker_busy.load(.acquire) or self.q_len > 0) return true;
        return self.manager.ring.heldPins() > 0;
    }

    fn drainCallback(raw: *anyopaque) void {
        const self: *Runtime = @ptrCast(@alignCast(raw));
        self.flushEpoch() catch {};
    }

    pub fn resetAfterAbort(self: *Runtime) void {
        const io_ = io();
        self.q_mu.lockUncancelable(io_);
        self.q_head = 0;
        self.q_tail = 0;
        self.q_len = 0;
        while (self.worker_busy.load(.acquire)) {
            self.q_cv.waitTimeout(io_, &self.q_mu, .{ .duration = .{
                .raw = .fromNanoseconds(50 * std.time.ns_per_ms),
                .clock = .awake,
            } }) catch {};
        }
        // Release every pending deferred seal (per slot) BEFORE `manager.abort()`
        // nulls the ring: seal/release on a poisoned/aborted ring would assert or
        // live-lock, and stale seals must never survive into the restarted epoch.
        for (0..@as(usize, self.max_slots)) |slot| {
            self.flushDeferredSealsForSlot(@intCast(slot), null, true);
        }
        self.manager.abort();
        self.last_prefill_seq = 0;
        self.prefill_retain_seq = 0;
        // Shared events cannot move backwards, including after the abort wakeup.
        const base_seq = @max(self.next_seq, self.ev_gpu_step.signaledValue(), self.ev_cpu_ready.signaledValue()) + 1;
        self.next_seq = base_seq;
        self.next_seq_atomic.store(base_seq, .release);
        self.ev_gpu_step.setSignaledValue(base_seq);
        self.ev_cpu_ready.setSignaledValue(base_seq);
        self.worker_errors.store(0, .release);
        self.manager.ring.reset(base_seq);
        self.listener.resetAbort();
        self.poisoned.store(false, .release);
        self.q_done_seq = base_seq;
        self.q_mu.unlock(io_);
    }

    // ── Deferred seals ─────────────────────────────────────────────────────────────────────────

    fn deferSeal(self: *Runtime, req_slot: u8, kv_src_ord: u8, page_id: u32, slab: SlabId, ready_seq: u64) void {
        if (ready_seq == 0 or self.ev_gpu_step.signaledValue() >= ready_seq) {
            self.manager.sealTail(slab);
            return;
        }
        const io_ = io();
        self.seal_mu.lockUncancelable(io_);
        if (self.deferred_seals_n < max_deferred_seals) {
            self.deferred_seals[self.deferred_seals_n] = .{
                .slab = slab,
                .ready_seq = ready_seq,
                .req_slot = req_slot,
                .kv_src_ord = kv_src_ord,
                .page_id = page_id,
            };
            self.deferred_seals_n += 1;
            self.deferred_seals_count.store(self.deferred_seals_n, .release);
            self.seal_mu.unlock(io_);
            return;
        }
        self.seal_mu.unlock(io_);
        // First drain any entries whose `ev_gpu_step` already signaled before blocking.
        self.drainReadyDeferredSeals(self.ev_gpu_step.signaledValue());
        self.seal_mu.lockUncancelable(io_);
        if (self.deferred_seals_n < max_deferred_seals) {
            self.deferred_seals[self.deferred_seals_n] = .{
                .slab = slab,
                .ready_seq = ready_seq,
                .req_slot = req_slot,
                .kv_src_ord = kv_src_ord,
                .page_id = page_id,
            };
            self.deferred_seals_n += 1;
            self.deferred_seals_count.store(self.deferred_seals_n, .release);
            self.seal_mu.unlock(io_);
            return;
        }
        self.seal_mu.unlock(io_);
        // Never wait on an unencoded sequence: if `ready_seq > self.next_seq`, encode it now.
        if (ready_seq > self.next_seq) {
            self.next_seq = ready_seq;
            self.next_seq_atomic.store(ready_seq, .release);
            api.encodeExternalSignal(self.ev_gpu_step, ready_seq) catch {};
        }
        _ = self.ev_gpu_step.waitHybrid(ready_seq, api.SharedEvent.default_spin_us, 5000, &self.poisoned);
        self.drainReadyDeferredSeals(self.ev_gpu_step.signaledValue());
        self.manager.sealTail(slab);
    }

    fn drainReadyDeferredSeals(self: *Runtime, observed_seq: u64) void {
        if (self.deferred_seals_count.load(.acquire) == 0) return;
        const io_ = io();
        var to_seal: [32]SlabId = undefined;
        while (true) {
            var n: usize = 0;
            self.seal_mu.lockUncancelable(io_);
            var i: usize = 0;
            while (i < self.deferred_seals_n and n < to_seal.len) {
                if (self.deferred_seals[i].ready_seq <= observed_seq) {
                    to_seal[n] = self.deferred_seals[i].slab;
                    n += 1;
                    self.deferred_seals_n -= 1;
                    self.deferred_seals[i] = self.deferred_seals[self.deferred_seals_n];
                } else {
                    i += 1;
                }
            }
            self.deferred_seals_count.store(self.deferred_seals_n, .release);
            self.seal_mu.unlock(io_);
            if (n == 0) break;
            for (to_seal[0..n]) |id| self.manager.sealTail(id);
        }
    }

    fn hasDeferredSeals(self: *Runtime, req_slot: u8) bool {
        if (self.deferred_seals_count.load(.acquire) == 0) return false;
        const io_ = io();
        self.seal_mu.lockUncancelable(io_);
        defer self.seal_mu.unlock(io_);
        for (self.deferred_seals[0..self.deferred_seals_n]) |ds| {
            if (ds.req_slot == req_slot) return true;
        }
        return false;
    }

    fn flushDeferredSealsForSlot(self: *Runtime, req_slot: u8, drop_from_page: ?u32, release_all: bool) void {
        if (self.deferred_seals_count.load(.acquire) == 0) return;
        const io_ = io();
        var batch: [32]DeferredSeal = undefined;
        while (true) {
            var n: usize = 0;
            self.seal_mu.lockUncancelable(io_);
            var i: usize = 0;
            while (i < self.deferred_seals_n and n < batch.len) {
                if (self.deferred_seals[i].req_slot == req_slot) {
                    batch[n] = self.deferred_seals[i];
                    n += 1;
                    self.deferred_seals_n -= 1;
                    self.deferred_seals[i] = self.deferred_seals[self.deferred_seals_n];
                } else {
                    i += 1;
                }
            }
            self.deferred_seals_count.store(self.deferred_seals_n, .release);
            self.seal_mu.unlock(io_);
            if (n == 0) break;
            for (batch[0..n]) |ds| {
                const drop = release_all or (if (drop_from_page) |p| ds.page_id >= p else false);
                if (drop) self.manager.releaseTail(ds.slab) else self.manager.sealTail(ds.slab);
            }
        }
    }

    fn flushAllDeferredSeals(self: *Runtime) void {
        if (self.deferred_seals_count.load(.acquire) == 0) return;
        const io_ = io();
        var batch: [32]DeferredSeal = undefined;
        while (true) {
            var n: usize = 0;
            self.seal_mu.lockUncancelable(io_);
            while (self.deferred_seals_n > 0 and n < batch.len) {
                self.deferred_seals_n -= 1;
                batch[n] = self.deferred_seals[self.deferred_seals_n];
                n += 1;
            }
            self.deferred_seals_count.store(self.deferred_seals_n, .release);
            self.seal_mu.unlock(io_);
            if (n == 0) break;
            for (batch[0..n]) |ds| self.manager.sealTail(ds.slab);
        }
    }

    // ── Direct-LUT transition ──────────────────────────────────────────────────────────────────

    fn minHeadroom(self: *const Runtime) u32 {
        return @max(self.lru_headroom_slabs, 4) + @as(u32, self.n_kv_sources) * @as(u32, self.max_slots);
    }

    fn shouldTransition(self: *Runtime) bool {
        if (!self.direct_lut_enabled) return false;
        if (self.manager.stats().evictions > 0) return true;
        return self.manager.stats().free_slabs <= self.minHeadroom();
    }

    /// Cleanly leaves direct-LUT mode: flushes pending GPU appends, seals every pinned page
    /// beyond the unsealed tail window into the manager, and clears the LUT high-water marks.
    /// After this `canDirectLut` is false and reads use Split-CB SSD resolution.
    fn sealOldestFullTail(self: *Runtime, ls: *LayerState, full_pages: u32) bool {
        var i: usize = 0;
        while (i < ls.tails.len) : (i += 1) {
            if (ls.tails.frames[i].page_id < full_pages) {
                const removed = ls.tails.orderedRemove(i);
                self.manager.sealTail(removed.slab);
                return true;
            }
        }
        return false;
    }

    pub fn transitionDirectToSsd(self: *Runtime) void {
        if (!self.direct_lut_enabled) return;
        // Flip-after-sync: keep `direct_lut_enabled` true (and the page LUT intact)
        // until the GPU queue is drained, so no in-flight Direct-LUT kernel can read
        // a cleared LUT. Only then seal tails, clear LUT entries and flip the flag.
        self.flushEpoch() catch {};
        self.flushAllDeferredSeals();
        const keep: u32 = self.keep_unsealed_tails;
        for (0..@as(usize, self.max_slots)) |slot| {
            const slot_u8: u8 = @intCast(slot);
            for (0..@as(usize, self.n_kv_sources)) |k| {
                const ord: u8 = @intCast(k);
                const ls = self.layerState(slot_u8, ord);
                const lut = self.lutBase(slot_u8, ord);
                const all_lut: [*]i32 = @ptrCast(@alignCast(self.page_lut_ext.ptr));
                if (self.slot_free[slot]) {
                    @memset(all_lut[lut..][0..self.max_pages], -1);
                    ls.direct_unsealed_hi = 0;
                    continue;
                }
                if (ls.direct_unsealed_hi == 0 and ls.tails.len == 0) {
                    @memset(all_lut[lut..][0..self.max_pages], -1);
                    ls.direct_unsealed_hi = 0;
                    continue;
                }
                const orig_hi = ls.direct_unsealed_hi;
                const rps: usize = self.layout.rows_per_slab;
                const full_pages: u32 = @intCast(ls.used_rows / rps);
                const hi: usize = @min(@as(usize, orig_hi), @as(usize, self.max_pages));
                var pg: usize = 0;
                while (pg < hi) : (pg += 1) {
                    const raw_id = all_lut[lut + pg];
                    if (raw_id >= 0 and ls.tails.find(@intCast(pg)) == null) {
                        if (pg < full_pages) {
                            self.manager.sealTail(@intCast(raw_id));
                        } else if (ls.used_rows > 0 and pg == (ls.used_rows - 1) / rps) {
                            if (@as(usize, ls.tails.len) >= max_tail_frames) {
                                _ = self.sealOldestFullTail(ls, full_pages);
                            }
                            // Keep partial boundary page unsealed in `ls.tails` so future appends do not split it.
                            ls.tails.append(.{ .page_id = @intCast(pg), .slab = @intCast(raw_id), .mode = .sealed_file }) catch {
                                self.manager.sealTail(@intCast(raw_id));
                            };
                        } else if (@as(u64, pg) * rps >= ls.used_rows) {
                            // Never seal an unwritten slab pre-allocated before `appendComp` ran.
                            self.manager.releaseTail(@intCast(raw_id));
                        } else {
                            self.manager.sealTail(@intCast(raw_id));
                        }
                    }
                    all_lut[lut + pg] = -1;
                }
                const seal_below: u32 = @min(if (orig_hi > keep) orig_hi - keep else 0, full_pages);
                var i: usize = 0;
                while (i < ls.tails.len) {
                    const f = ls.tails.frames[i];
                    if (f.page_id < seal_below) {
                        const removed = ls.tails.orderedRemove(i);
                        self.manager.sealTail(removed.slab);
                    } else {
                        ls.tails.frames[i].mode = .sealed_file;
                        i += 1;
                    }
                }
                @memset(all_lut[lut..][0..self.max_pages], -1);
                ls.direct_unsealed_hi = 0;
            }
        }
        self.direct_lut_enabled = false;
        _ = self.direct_to_ssd_transitions.fetchAdd(1, .acq_rel);
    }

    /// Flushes deferred seals (caller synced GPU first) so host reads see every appended page.
    pub fn flushSeals(self: *Runtime) void {
        self.flushAllDeferredSeals();
    }

    // ── Append path ────────────────────────────────────────────────────────────────────────────

    /// Appends `n_rows` packed compressed rows (`codes [n, head_dim/2]`, `scales [n, head_dim/group]`)
    /// at logical rows `[used_rows, used_rows+n_rows)` of `(req_slot, kv_src_ord)`, scattering them
    /// into pinned/in-pool slabs via `dsv41_append_comp_slab` (in-place over `slab_pool`).
    /// Strict no-op bookkeeping in dry mode: launches on scratch slab 0 with zero allocs/IO.
    pub fn appendComp(self: *Runtime, sc: *sc_mod.Scope, req_slot: u8, kv_src_ord: u8, codes: Arr, scales: Arr, start_row: usize) !void {
        if (req_slot >= self.max_slots or kv_src_ord >= self.n_kv_sources) return error.InvalidSlot;
        const n_rows = dim(codes, 0);
        if (n_rows == 0) return;
        const codes_bytes: usize = self.layout.codes_bytes;
        const scales_bytes: usize = self.layout.scales_bytes;
        const page_bytes: usize = self.layout.page_bytes;
        const rps: usize = self.layout.rows_per_slab;

        if (api.core_mod.dryOn()) {
            // Never launch in-place onto `self.slab_pool_arr` during dry recording:
            // Cooler marks any in-place output `store.dry_written = true`, which would
            // panic on the first live dispatch after `dsv41_plan` finishes.
            // `dsv41_append_comp_slab` has zero arena outputs (writes external slab only).
            _ = codes_bytes;
            _ = scales_bytes;
            _ = page_bytes;
            return;
        }

        if (self.shouldTransition()) self.transitionDirectToSsd();

        const start_page: u32 = @intCast(start_row / rps);
        const end_row: usize = start_row + n_rows;
        const end_page: u32 = @intCast((end_row - 1) / rps);
        if (end_page >= self.max_pages) return error.PageOutOfRange;
        const ls = self.layerState(req_slot, kv_src_ord);

        // Pre-allocation pressure handling:
        // - Direct-LUT -> Split-CB: if this append would leave the pool at/below the minimum
        //   headroom (window pins + LRU), transition BEFORE allocating so pinned tails seal
        //   into the manager and the evictor can reclaim slabs (clean transition, no OOM).
        // - Split-CB: deferred seals only drain when `ev_gpu_step` advances; on long append
        //   streams with no intervening reads (no `unpackPicks`), flush the epoch first when
        //   the pool is tight so GPU writes land and sealed slabs become evictable.
        {
            var need_new: u32 = 0;
            var pp: u32 = start_page;
            while (pp <= end_page) : (pp += 1) {
                if (ls.tails.find(pp) != null) continue;
                if (self.direct_lut_enabled and pp < self.max_pages and self.lutPtr(req_slot, kv_src_ord, pp).* >= 0) continue;
                need_new += 1;
            }
            const stats_now = self.manager.stats();
            // Multi-slot headroom: reserve window pins for EVERY active concurrent
            // slot, so a c=4 pool transitions Direct-LUT -> Split-CB cleanly
            // (sealing tails while slabs remain for all slots' windows) instead
            // of starving late slots mid-append.
            const active_slots: u64 = @max(@as(u64, self.activeSlotCount()), 1);
            const window_slabs: u64 = active_slots * @as(u64, self.geometry.max_unique_pages_per_window) * @as(u64, self.geometry.max_pinned_windows);
            const headroom: u64 = @as(u64, need_new) + window_slabs + @as(u64, self.lru_headroom_slabs);
            if (self.direct_lut_enabled) {
                if (@as(u64, stats_now.free_slabs) <= headroom) self.transitionDirectToSsd();
            } else if (self.deferred_seals_count.load(.acquire) > 0 and @as(u64, stats_now.free_slabs) < headroom) {
                try self.flushEpoch();
            }
        }

        // Ensure a pinned tail exists for every spanned page; collect pinned slabs in page order.
        var phys_pages: [max_batch_pages]i32 = @splat(0);
        var n_phys: usize = 0;
        var transition = false;
        var p: u32 = start_page;
        while (p <= end_page) : (p += 1) {
            const split_for_tails = !self.direct_lut_enabled and @as(usize, ls.tails.len) >= max_tail_frames and ls.tails.find(p) == null and n_phys > 0;
            if (n_phys >= max_batch_pages or split_for_tails) break;
            if (ls.tails.find(p)) |idx| {
                phys_pages[n_phys] = @intCast(ls.tails.frames[idx].slab);
            } else if (self.direct_lut_enabled and p < self.max_pages and self.lutPtr(req_slot, kv_src_ord, p).* >= 0) {
                phys_pages[n_phys] = self.lutPtr(req_slot, kv_src_ord, p).*;
            } else {
                const allocation = if (@import("builtin").is_test and self.test_exhaust_page == p and self.direct_lut_enabled)
                    error.PoolExhausted
                else
                    self.manager.allocTail(req_slot, kv_src_ord, p);
                const slab = allocation catch |e| blk: {
                    if (e != error.PoolExhausted) return e;
                    if (self.direct_lut_enabled and n_phys > 0) {
                        transition = true;
                        break;
                    }
                    // Pool ran dry mid-append: leave direct-LUT mode (seals pinned tails so
                    // the evictor can reclaim) and retry exactly once.
                    if (self.direct_lut_enabled) self.transitionDirectToSsd();
                    break :blk try self.manager.allocTail(req_slot, kv_src_ord, p);
                };
                errdefer self.manager.releaseTail(slab);
                if (self.direct_lut_enabled and @as(usize, ls.tails.len) >= max_tail_frames) {
                    ageDirectTails(ls, start_page, @min(@as(usize, self.keep_unsealed_tails), max_tail_frames - 1));
                }
                try ls.tails.append(.{ .page_id = p, .slab = slab, .mode = if (self.direct_lut_enabled) .pinned_direct else .sealed_file });
                phys_pages[n_phys] = @intCast(slab);
                if (self.direct_lut_enabled) {
                    self.lutPtr(req_slot, kv_src_ord, p).* = @intCast(slab);
                    ls.direct_unsealed_hi = @max(ls.direct_unsealed_hi, p + 1);
                }
            }
            n_phys += 1;
        }

        // Submit every collected page while it is still pinned. The transition drains
        // the GPU before handing aged direct pages to the evictor.
        const chunk_rows = @min(n_phys * rps - start_row % rps, n_rows);
        try self.launchAppendChunk(sc, codes, scales, start_row, chunk_rows, phys_pages[0..n_phys], start_page);
        const rest_row = start_row + chunk_rows;
        ls.used_rows = @max(ls.used_rows, rest_row);
        self.finishAppendTails(req_slot, kv_src_ord, ls, @intCast((rest_row - 1) / rps));
        if (transition) self.transitionDirectToSsd();
        if (chunk_rows < n_rows) {
            const rest_codes = try sc.slice(codes, 0, chunk_rows, n_rows);
            const rest_scales = try sc.slice(scales, 0, chunk_rows, n_rows);
            return self.appendComp(sc, req_slot, kv_src_ord, rest_codes, rest_scales, rest_row);
        }
    }

    fn finishAppendTails(self: *Runtime, req_slot: u8, kv_src_ord: u8, ls: *LayerState, end_page: u32) void {
        if (self.direct_lut_enabled) {
            const keep: u32 = self.keep_unsealed_tails;
            const age_below: u32 = if (end_page + 1 > keep) end_page + 1 - keep else 0;
            ageDirectTails(ls, age_below, keep);
            return;
        }
        // Seal completed pages beyond the unsealed tail window (Split-CB mode only; in direct
        // mode pages stay pinned in the LUT until transition/truncate).
        const keep: u32 = self.keep_unsealed_tails;
        const seal_below: u32 = if (end_page + 1 > keep) end_page + 1 - keep else 0;
        // ready_seq: appends already encoded; sealTail is deferred until ev_gpu_step passes
        // `next_seq + 1` so GPU writes have landed before any flush reads the slab.
        const ready_seq = self.next_seq + 1;
        var i: usize = 0;
        while (i < ls.tails.len) {
            const f = ls.tails.frames[i];
            if (f.page_id < seal_below and f.mode == .sealed_file) {
                const removed = ls.tails.orderedRemove(i);
                self.deferSeal(req_slot, kv_src_ord, removed.page_id, removed.slab, ready_seq);
            } else {
                i += 1;
            }
        }
    }

    fn launchAppendChunk(self: *Runtime, sc: *sc_mod.Scope, codes: Arr, scales: Arr, start_row: usize, n_rows: usize, phys_pages: []const i32, start_page: u32) !void {
        const codes_bytes: usize = self.layout.codes_bytes;
        const scales_bytes: usize = self.layout.scales_bytes;
        const page_bytes: usize = self.layout.page_bytes;
        const rps: usize = self.layout.rows_per_slab;
        var phys_arr = try sc.ints(phys_pages, &.{ci(phys_pages.len)});
        _ = &phys_arr;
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
        _ = rps;
        _ = start_page;
        const meta_arr = try sc.ints(&meta_v, &.{meta_v.len});
        const ok = try metal_def.launchInPlace(sc.s, &append_comp_slab_def, &.{ codes, scales, phys_arr, meta_arr }, &.{.{ .shape = &.{ ci(self.n_slabs), ci(page_bytes) }, .dt = .uint8 }}, .{ @max(n_rows * (codes_bytes + scales_bytes), 1), 1, 1 }, .{ 256, 1, 1 }, &.{}, &.{}, &.{self.slab_pool_arr});
        _ = ok;
    }

    pub fn canDirectLut(self: *const Runtime, req_slot: u8, kv_src_ord: u8, nc: usize) bool {
        if (!self.direct_lut_enabled) return false;
        if (req_slot >= self.max_slots or kv_src_ord >= self.n_kv_sources) return false;
        // `nc` is compressed ROWS, not pages: the LUT is indexed by page, so convert first.
        const pages = (nc + self.layout.rows_per_slab - 1) / self.layout.rows_per_slab;
        if (nc == 0 or pages > self.max_pages) return false;
        const ls = &self.layers[@as(usize, req_slot) * @as(usize, self.n_kv_sources) + kv_src_ord];
        // Every page in [0, pages) must be pinned in the direct LUT (single contiguous
        // tail run recorded at append time): the kernel masks absent pages to zero rows,
        // so a short LUT would silently blank valid picks instead of resolving them.
        if (@as(usize, ls.direct_unsealed_hi) < pages) return false;
        return true;
    }

    /// Widest Split-CB prefill sub-span (query rows/job, <= 16). The phys budget
    /// admits `prefill_phys_cap/topk` rows; pages touched cannot exceed
    /// `total_pages(nc)`, so when the whole compressed context fits the usable
    /// slab budget (`min(prefill_slab_cap, usable)`) the span is phys-bounded
    /// (16 rows) -- otherwise it is additionally page-bounded by `page_budget/k`
    /// (worst case: every pick lands on a distinct page).
    pub fn maxPrefillSubSpan(self: *const Runtime, topk: usize, nc: usize) usize {
        if (self.direct_lut_enabled) return 16;
        const k = @max(topk, 1);
        const by_phys = @max(@as(usize, self.prefill_phys_cap) / k, 1);
        const total_pages: usize = if (nc == 0) 1 else (nc + self.layout.rows_per_slab - 1) / self.layout.rows_per_slab;
        const tails = self.geometry.activeTailSlabs(self.max_slots);
        const usable: usize = @intCast(self.n_slabs -| @as(u32, @intCast(@min(tails, self.n_slabs))) -| self.lru_headroom_slabs);
        const page_budget: usize = @min(@as(usize, self.prefill_slab_cap), usable);
        if (total_pages <= page_budget) return @min(by_phys, 16);
        const by_pages = @max(page_budget / k, 1);
        return @min(@min(by_phys, by_pages), 16);
    }

    // ── Unpack path ─────────────────────────────────────────────────────────────────────────────

    /// Unpacks the compressed rows `topk_i32` `[L, K]` picks of `(req_slot, kv_src_ord)` (row ids in
    /// `[0, nc)`, `-1` = none) via `dsv41_unpack_picks_slab` over `slab_pool`/`page_lut`.
    /// Direct mode reads the LUT with zero events; Split-CB mode resolves on the CPU worker first
    /// (`scheduleResolve` -> `ev_gpu_step`/`ev_cpu_ready` -> `waitReady`).
    pub fn unpackPicks(self: *Runtime, sc: *sc_mod.Scope, req_slot: u8, kv_src_ord: u8, topk_i32: Arr, nc: usize, mode: qat_mod.Qat, group: usize, dt: mlx.mlx_dtype, is_prefill: bool) !qat_mod.UnpackedPicks {
        if (req_slot >= self.max_slots or kv_src_ord >= self.n_kv_sources) return error.InvalidSlot;
        const rows = dim(topk_i32, 0);
        const k = dim(topk_i32, 1);
        const budget = @max(self.geometry.max_unique_pages_per_window, 1);
        const span = @max(budget / @max(k, 1), 1);
        // Record the split path even on a fresh direct-LUT runtime: it may spill later.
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
                // The kernel numbers valid picks from zero within each window.
                const global = if (a == 0) u.ids else try sub.where(try sub.lt(u.ids, try sub.i(0)), u.ids, try sub.add(u.ids, try sub.i(ci(a * k))));
                try api.copyInto(try sub.slice(ids, 0, a, b), global);
            }
            return .{ .rows = y, .ids = ids };
        }
        return self.unpackWindow(sc, req_slot, kv_src_ord, topk_i32, nc, mode, group, dt, is_prefill);
    }

    fn unpackWindow(self: *Runtime, sc: *sc_mod.Scope, req_slot: u8, kv_src_ord: u8, topk_i32: Arr, nc: usize, mode: qat_mod.Qat, group: usize, dt: mlx.mlx_dtype, is_prefill: bool) !qat_mod.UnpackedPicks {
        const topk_shape = mlx.getShape(topk_i32);
        const n: usize = mlx.mlx_array_size(topk_i32);
        const head_dim: usize = self.layout.head_dim;
        const codes_bytes: usize = self.layout.codes_bytes;

        if (api.core_mod.dryOn()) {
            const meta_v = [_]i32{
                ci(self.n_slabs),
                ci(self.layout.page_bytes),
                ci(self.layout.row_bytes),
                ci(self.layout.rows_per_slab),
                ci(self.layout.codes_bytes),
                ci(self.layout.scales_off),
                ci(nc),
                1,
                0,
                ci(self.max_pages),
            };
            const meta_arr = try sc.ints(&meta_v, &.{meta_v.len});
            var outs: [2]Arr = undefined;
            try metal_def.launch(sc.s, &unpack_picks_slab_def, &.{ self.slab_pool_arr, self.page_lut_arr, topk_i32, meta_arr }, &.{ .{ .shape = &.{ ci(n), ci(head_dim) }, .dt = dt }, .{ .shape = topk_shape, .dt = .int32 } }, .{ @max(n * (codes_bytes / 4), 1), 1, 1 }, .{ 256, 1, 1 }, &.{ .{ .name = "G", .v = ci(group) }, .{ .name = "MODE", .v = qat_mod.packMode(mode) } }, &.{.{ .name = "T", .dt = dt }}, &outs);
            const y = try sc.keep(outs[0]);
            errdefer _ = mlx.mlx_array_free(outs[1]);
            const ids = try sc.keep(outs[1]);
            return .{ .rows = y, .ids = ids };
        }

        const direct = self.canDirectLut(req_slot, kv_src_ord, nc);
        if (!direct and is_prefill) try self.drainPrefillWindow();
        var phys_arr: Arr = self.phys_arr_template;
        var phys_owned: bool = false;
        defer {
            if (phys_owned and phys_arr.ctx != null) _ = mlx.mlx_array_free(phys_arr);
        }
        if (!direct) {
            const res = try self.scheduleResolve(sc, req_slot, kv_src_ord, topk_i32, nc, is_prefill);
            phys_arr = res.phys;
            phys_owned = true;
            try self.waitReady(res.seq);
        } else {
            _ = self.direct_lut_hits.fetchAdd(1, .acq_rel);
            if (timeline.enabled()) {
                const now = timeline.nowNs();
                timeline.recordKvResolve(now, 0, @intCast(kv_src_ord), true, 0, 0, now);
            }
        }

        // Kernel (`dsv41_unpack_picks_slab.metal`) binding contract:
        //   [0] slab_pool: shared pool (or prefill_slab_arr when Split-CB prefill staged pages).
        //   [1] lut: ALWAYS the page LUT buffer (read only when use_lut != 0).
        //   [2] topk: direct mode binds the logical picks; Split-CB binds the resolved
        //       packed-phys array (2D topk_shape so shape[0]*shape[1] == n in-kernel).
        //   [3] meta: 10 int32 (see `dsv41_unpack_picks_slab.metal`).
        const use_prefill_pool = !direct and is_prefill;
        const pool_arg = if (use_prefill_pool) self.prefill_slab_arr else self.slab_pool_arr;
        const pool_slabs: u32 = if (use_prefill_pool) self.prefill_slab_cap else self.n_slabs;
        const use_lut: i32 = if (direct) 1 else 0;
        const lut_off: i32 = if (direct) @intCast(self.lutBase(req_slot, kv_src_ord)) else 0;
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
        const topk_arg = if (direct) topk_i32 else phys_arr;
        var outs: [2]Arr = undefined;
        try metal_def.launch(sc.s, &unpack_picks_slab_def, &.{ pool_arg, self.page_lut_arr, topk_arg, meta_arr }, &.{ .{ .shape = &.{ ci(n), ci(head_dim) }, .dt = dt }, .{ .shape = topk_shape, .dt = .int32 } }, .{ @max(n * (codes_bytes / 4), 1), 1, 1 }, .{ 256, 1, 1 }, &.{ .{ .name = "G", .v = ci(group) }, .{ .name = "MODE", .v = qat_mod.packMode(mode) } }, &.{.{ .name = "T", .dt = dt }}, &outs);
        const y = try sc.keep(outs[0]);
        errdefer _ = mlx.mlx_array_free(outs[1]);
        const ids = try sc.keep(outs[1]);
        return .{ .rows = y, .ids = ids };
    }

    fn drainPrefillWindow(self: *Runtime) !void {
        if (self.prefill_retain_seq == 0) return;
        try self.flushEpoch();
        self.prefill_retain_seq = 0;
    }

    // ── Split-CB resolve (schedule / wait / flush) ─────────────────────────────────────────────

    const ResolveOut = struct {
        seq: u64 = 0,
        win_idx: u32 = 0,
        phys: Arr = api.none,
    };

    /// Enqueues a CPU-worker resolution job for `topk_i32`, commits the window ring slot, wraps the
    /// per-window `phys` view BEFORE bumping `next_seq`, and emits `ev_gpu_step = seq`.
    /// Order (mirrors `qwen4_offload.scheduleResolve`): validate BEFORE `ring.acquire`,
    /// stage `topk_i32` into the persistent `.mapped` staging slab + wrap `phys` BEFORE
    /// `ring.commit`/`next_seq`, `errdefer abortCallback` after acquire. The GPU copy is
    /// ordered before the CPU worker reads `job.topk_ptr` by the `ev_gpu_step` signal.
    fn scheduleResolve(self: *Runtime, sc: *sc_mod.Scope, req_slot: u8, kv_src_ord: u8, topk_i32: Arr, nc: usize, is_prefill: bool) !ResolveOut {
        if (self.poisoned.load(.acquire)) return error.Poisoned;
        _ = sc;
        const n: usize = mlx.mlx_array_size(topk_i32);
        const topk_shape = mlx.getShape(topk_i32);

        const use_prefill = is_prefill;
        const cap: u32 = if (use_prefill) self.prefill_phys_cap else self.phys_per_window;
        // Checked cast: validate `n <= cap` BEFORE `@intCast(n)` to u32 so an oversized
        // `n` returns `error.TooManyPhys` instead of panicking in ReleaseSafe.
        if (n > cap) return error.TooManyPhys;
        const elems: u32 = @intCast(n);

        var job: QueuedJob = .{
            .req_slot = req_slot,
            .kv_src_ord = kv_src_ord,
            .nc = nc,
            .topk_elems = elems,
            .is_prefill = is_prefill,
            .use_prefill_slab = use_prefill,
            .page_count = @intCast((nc + self.layout.rows_per_slab - 1) / self.layout.rows_per_slab),
        };

        // 1. Acquire the next window slot first (prefill shares the single dedicated slot).
        var win_slot: ?*kv_offload.window.Slot = null;
        var win_idx: u32 = 0;
        var need_abort = false;
        errdefer if (need_abort) abortCallback(self, 0);
        if (!use_prefill) {
            const ws = try self.manager.ring.acquire(10_000 * std.time.ns_per_ms);
            need_abort = true;
            win_slot = ws;
            win_idx = ws.index;
        }

        // 1b. Prefill reuses the single-slot `prefill_*_ext` buffers at offset 0: the prior
        //     prefill job must be fully resolved (CPU-ready) before staging overwrites them.
        if (use_prefill and self.last_prefill_seq != 0) try self.waitReady(self.last_prefill_seq);

        // 2. Stage `topk_i32` into the persistent `.mapped` staging slab on GPU (ephemeral
        //    wrapper freed immediately -> zero arena retains, no `PlanEscape` across
        //    `endExec`) and wrap output `phys` views BEFORE committing the ring slot /
        //    bumping `next_seq`.
        var out: ResolveOut = .{};
        const phys_slab_ptr = if (use_prefill) self.prefill_phys_ext else self.phys_ext;
        const stage_ext = if (use_prefill) self.prefill_topk_stage_ext else self.topk_stage_ext;
        const win_base_elems: usize = @as(usize, win_idx) * @as(usize, self.phys_per_window);
        const byte_off: usize = if (use_prefill) 0 else win_base_elems * @sizeOf(i32);
        const dst_topk = try api.wrapExternalSlab(stage_ext, byte_off, topk_shape, .int32);
        defer api.free(dst_topk);
        try api.copyInto(dst_topk, topk_i32);
        job.topk_ptr = @intFromPtr(stage_ext.ptr) + byte_off;
        // Wrap with the 2D `topk_shape`: the unpack kernel derives `n = shape[0] * shape[1]`
        // from the bound `topk` array, so a 1D `[elems]` wrap would make shape[1] garbage.
        out.phys = try api.wrapExternalSlab(phys_slab_ptr, byte_off, topk_shape, .int32);
        errdefer _ = mlx.mlx_array_free(out.phys);

        // 3. Commit ring slot, bump seq, enqueue, signal GPU (the copyInto above is ordered
        //    before the CPU worker reads `job.topk_ptr` by this signal).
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

        try self.enqueueJob(job);
        try api.encodeExternalSignal(self.ev_gpu_step, seq);
        return out;
    }

    pub fn waitReady(self: *Runtime, seq: u64) !void {
        if (self.poisoned.load(.acquire)) return error.Poisoned;
        if (api.core_mod.dryOn() or seq == 0) return;
        const tl_on = timeline.enabled();
        const tl_t0 = if (tl_on) timeline.nowNs() else 0;
        try api.flushEncoderAndWaitEvent(self.ev_cpu_ready, seq);
        if (tl_on) {
            const tl_end = timeline.nowNs();
            const idx = seq & 63;
            const matched = self.tl_signal_seq[idx].load(.acquire) == seq;
            const sig_ts: ?u64 = if (matched) self.tl_signal_ts[idx].load(.monotonic) else null;
            const layer_id: i32 = if (matched) self.tl_signal_layer[idx].load(.monotonic) else -1;
            const dur = if (tl_end > tl_t0) tl_end - tl_t0 else 0;
            timeline.recordKvWaitReady(tl_t0, dur, layer_id, sig_ts);
        }
        if (self.poisoned.load(.acquire)) return error.Poisoned;
    }

    pub fn flushEpoch(self: *Runtime) !void {
        if (api.core_mod.dryOn()) return;
        if (self.poisoned.load(.acquire)) {
            api.synchronize(api.stream()) catch {};
            return error.Poisoned;
        }
        const seq = self.next_seq + 1;
        try self.enqueueJob(.{ .seq = seq, .drain_only = true });
        self.next_seq = seq;
        self.next_seq_atomic.store(seq, .release);
        api.encodeExternalSignal(self.ev_gpu_step, seq) catch |e| {
            abortCallback(self, seq);
            return e;
        };
        try api.synchronize(api.stream());
        const io_ = io();
        self.q_mu.lockUncancelable(io_);
        defer self.q_mu.unlock(io_);
        while (self.q_done_seq < seq and !self.stop and !self.poisoned.load(.acquire)) {
            self.q_cv.waitTimeout(io_, &self.q_mu, .{ .duration = .{
                .raw = .fromNanoseconds(50 * std.time.ns_per_ms),
                .clock = .awake,
            } }) catch {};
        }
        if (self.poisoned.load(.acquire)) return error.Poisoned;
        if (self.worker_errors.load(.acquire) != 0) return error.Dsv41OffloadWorkerError;
        if (timeline.enabled()) timeline.recordKvPoolSnapshot(-1, self.manager.pool.traceSnap());
    }

    fn enqueueJob(self: *Runtime, job: QueuedJob) !void {
        const io_ = io();
        self.q_mu.lockUncancelable(io_);
        defer self.q_mu.unlock(io_);
        while (self.q_len == job_queue_cap) {
            if (self.stop or self.poisoned.load(.acquire)) return error.Poisoned;
            self.q_cv.wait(io_, &self.q_mu) catch {};
        }
        self.q_buf[self.q_tail] = job;
        self.q_tail = (self.q_tail + 1) % job_queue_cap;
        self.q_len += 1;
        self.q_cv.broadcast(io_);
    }

    // ── CPU listener thread ────────────────────────────────────────────────────────────────────

    fn workerMain(self: *Runtime) void {
        kv_offload.io_engine.setThreadUserInteractiveQos();
        const io_ = io();
        while (true) {
            self.q_mu.lockUncancelable(io_);
            while (self.q_len == 0 and !self.stop) {
                self.q_cv.wait(io_, &self.q_mu) catch {};
            }
            if (self.stop) {
                self.q_mu.unlock(io_);
                return;
            }
            const job = self.q_buf[self.q_head];
            self.q_head = (self.q_head + 1) % job_queue_cap;
            self.q_len -= 1;
            self.worker_busy.store(true, .release);
            self.q_cv.broadcast(io_);
            self.q_mu.unlock(io_);

            self.processJob(job);

            self.q_mu.lockUncancelable(io_);
            if (self.poisoned.load(.acquire)) {
                self.manager.abort();
            }
            if (job.seq > self.q_done_seq) self.q_done_seq = job.seq;
            self.worker_busy.store(false, .release);
            self.q_cv.broadcast(io_);
            self.q_mu.unlock(io_);
        }
    }

    fn signalCpuReadyMonotonic(self: *Runtime, seq: u64) void {
        const io_ = io();
        self.q_mu.lockUncancelable(io_);
        defer self.q_mu.unlock(io_);
        if (seq > self.ev_cpu_ready.signaledValue()) {
            self.ev_cpu_ready.setSignaledValue(seq);
        }
    }

    fn processJob(self: *Runtime, job: QueuedJob) void {
        const outcome = self.listener.waitHybrid(self.ev_gpu_step, job.seq, api.SharedEvent.default_spin_us, 10_000);
        if (outcome != .signaled) {
            if (!self.poisoned.load(.acquire)) {
                _ = self.worker_errors.fetchAdd(1, .acq_rel);
            }
            self.signalCpuReadyMonotonic(job.seq);
            return;
        }

        self.manager.ring.observeGpuStep(job.seq);
        self.drainReadyDeferredSeals(job.seq);

        if (job.drain_only) return;

        const tl_on = timeline.enabled();
        const tl_t0 = if (tl_on) timeline.nowNs() else 0;
        var ok = true;
        const fres: kv_offload.FetchResult = self.resolveJob(job) catch blk: {
            // Poison BEFORE signaling CPU-ready so `waitReady`/`flushEpoch` never
            // consume garbage phys buffers silently on a failed resolve.
            self.poisoned.store(true, .release);
            self.manager.poison();
            _ = self.worker_errors.fetchAdd(1, .acq_rel);
            ok = false;
            break :blk .{};
        };

        self.signalCpuReadyMonotonic(job.seq);
        if (tl_on) {
            const tl_sig_ts = timeline.nowNs();
            const layer_id: i32 = @intCast(job.kv_src_ord);
            const idx = job.seq & 63;
            self.tl_signal_ts[idx].store(tl_sig_ts, .monotonic);
            self.tl_signal_layer[idx].store(layer_id, .monotonic);
            self.tl_signal_seq[idx].store(job.seq, .release);
            const dur = if (tl_sig_ts > tl_t0) tl_sig_ts - tl_t0 else 0;
            timeline.recordKvResolve(tl_t0, dur, layer_id, false, fres.hits, fres.misses, tl_sig_ts);
            if (job.kv_src_ord + 1 == self.n_kv_sources) {
                timeline.recordKvPoolSnapshot(layer_id, self.manager.pool.traceSnap());
            }
        }
        _ = self.jobs_resolved.fetchAdd(1, .acq_rel);

        if (!ok or self.poisoned.load(.acquire)) return;
        if (job.is_prefill) return;

        // Phase-1 host-predictive prefetch (skipped while expert reads are in flight).
        if (self.gov.expert_active.load(.acquire) > 0) {
            _ = self.prefetches_skipped_expert.fetchAdd(1, .acq_rel);
            if (tl_on) timeline.recordKvP1Prefetch(timeline.nowNs(), 0, @intCast(job.kv_src_ord), 0, 0, self.manager.st.devLabel(), "expert_active");
            return;
        }
        self.predictPrefetch(job);
    }

    fn predictPrefetch(self: *Runtime, job: QueuedJob) void {
        if (self.n_kv_sources <= 1) return;
        const next_ord: u8 = @intCast((@as(usize, job.kv_src_ord) + 1) % @as(usize, self.n_kv_sources));
        const ls = self.layerState(job.req_slot, next_ord);
        const prev_n = ls.prev_pages_len;
        if (prev_n == 0) return;
        const prev_slice = ls.prev_pages[0..prev_n];
        const n_pred = kv_offload.hostPredict(prev_slice, job.page_count, self.predict_scratch);
        if (n_pred == 0) return;
        _ = self.manager.prefetch(job.req_slot, next_ord, self.predict_scratch[0..n_pred]) catch return;
        _ = self.prefetches_issued.fetchAdd(1, .acq_rel);
    }

    inline fn nextDedupEpoch(self: *Runtime) u32 {
        self.dedup_epoch +%= 1;
        if (self.dedup_epoch == 0) {
            @memset(self.dedup_ht_gen, 0);
            self.dedup_epoch = 1;
        }
        return self.dedup_epoch;
    }

    /// Worker body: dedup logical rows -> unique pages -> `manager.fetch` -> remap to packed
    /// phys rows in the window slab. Prefill jobs fetch into `prefill_slab_ext` (single slot)
    /// instead of the pool; decode jobs pin via the ring window slot.
    fn resolveJob(self: *Runtime, job: QueuedJob) !kv_offload.FetchResult {
        const rps: usize = self.layout.rows_per_slab;
        const topk_src: [*]const i32 = @ptrFromInt(job.topk_ptr);
        const n_elems: usize = job.topk_elems;
        const n_rows: usize = if (job.nc == 0) 0 else n_elems;

        // 1. Dedup valid logical rows (generation-stamped open addressing, zero allocs).
        //    `dedup_pages[v]` = page of the v-th unique ROW (first-appearance order).
        const epoch = self.nextDedupEpoch();
        var n_unique: u32 = 0;
        const mask = self.dedup_ht_mask;
        const sentinel: i32 = -1;
        for (0..n_elems) |i| {
            const row_id = topk_src[i];
            if (row_id < 0 or @as(usize, @intCast(row_id)) >= job.nc) {
                self.dedup_remap[i] = sentinel;
                continue;
            }
            const reg: u32 = @intCast(row_id);
            var slot = (reg *% 0x9E37_79B1) & mask;
            while (true) {
                if (self.dedup_ht_gen[slot] != epoch) {
                    if (n_unique >= self.dedup_pages.len) return error.TooManyMisses;
                    self.dedup_ht_gen[slot] = epoch;
                    self.dedup_ht_keys[slot] = reg;
                    self.dedup_ht_vals[slot] = n_unique;
                    self.dedup_pages[n_unique] = reg / @as(u32, @intCast(rps));
                    self.dedup_remap[i] = @intCast(n_unique);
                    n_unique += 1;
                    break;
                }
                if (self.dedup_ht_keys[slot] == reg) {
                    self.dedup_remap[i] = @intCast(self.dedup_ht_vals[slot]);
                    break;
                }
                slot = (slot + 1) & mask;
            }
        }
        _ = n_rows;

        // 2. Compact unique PAGES (first-appearance order, deduped via the same epoch table
        //    re-keyed on page id in a second pass over the unique rows) and fetch them.
        //    `page_list[k]` / `page_phys[k]` are parallel; `row_page_idx[v]` maps unique-row
        //    v -> compact page index k. All storage is pre-allocated worker scratch.
        var n_pages: usize = 0;
        {
            const epoch2 = self.nextDedupEpoch();
            for (0..n_unique) |v| {
                const pid = self.dedup_pages[v];
                var slot = (pid *% 0x9E37_79B1) & mask;
                while (true) {
                    if (self.dedup_ht_gen[slot] != epoch2) {
                        if (n_pages >= self.dedup_phys.len) return error.TooManyMisses;
                        self.dedup_ht_gen[slot] = epoch2;
                        self.dedup_ht_keys[slot] = pid;
                        self.dedup_ht_vals[slot] = @intCast(n_pages);
                        self.upage_list[n_pages] = pid;
                        self.upage_rowidx[v] = @intCast(n_pages);
                        n_pages += 1;
                        break;
                    }
                    if (self.dedup_ht_keys[slot] == pid) {
                        self.upage_rowidx[v] = self.dedup_ht_vals[slot];
                        break;
                    }
                    slot = (slot + 1) & mask;
                }
            }
        }
        if (job.use_prefill_slab and n_pages > self.prefill_slab_cap) return error.TooManyMisses;

        // 3. Fetch compact pages (prefill: stage into dedicated slab; decode: pool + pins).
        var fres: kv_offload.FetchResult = .{};
        if (job.use_prefill_slab) {
            if (n_pages > 0) {
                fres = try self.manager.fetchPrefill(job.req_slot, job.kv_src_ord, self.upage_list[0..n_pages], self.upage_phys[0..n_pages], null);
                const dst_all: [*]u8 = self.prefill_slab_ext.ptr;
                for (0..n_pages) |pi| {
                    const src = self.manager.pool.slabBytes(self.upage_phys[pi]);
                    @memcpy(dst_all[pi * @as(usize, self.geometry.page_bytes) ..][0..src.len], src);
                }
                for (self.upage_phys[0..n_pages]) |s| self.manager.pool.unpinSlab(s);
            }
        } else {
            if (n_pages > 0) {
                fres = try self.manager.fetch(job.req_slot, job.kv_src_ord, self.upage_list[0..n_pages], self.upage_phys[0..n_pages], job.win_slot);
            }
        }

        // 4. Remap rows -> packed phys rows (or -1) via unique-row -> compact-page index.
        const phys_dst: [*]i32 = blk: {
            if (job.use_prefill_slab) {
                break :blk @as([*]i32, @ptrCast(@alignCast(self.prefill_phys_ext.ptr)));
            } else {
                const base: usize = @as(usize, job.win_idx) * @as(usize, self.phys_per_window);
                const all: [*]i32 = @ptrCast(@alignCast(self.phys_ext.ptr));
                break :blk all + base;
            }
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
            if (job.use_prefill_slab) {
                phys_dst[i] = SlabLayout.packPhysRow(@intCast(k), sub_row);
            } else {
                phys_dst[i] = SlabLayout.packPhysRow(self.upage_phys[k], sub_row);
            }
        }

        // 5. Record compact unique pages as this layer's prev-step history for Phase-1 prefetch.
        const ls = self.layerState(job.req_slot, job.kv_src_ord);
        const save_n: u32 = @min(@as(u32, @intCast(n_pages)), self.prev_cap);
        if (save_n > 0) {
            @memcpy(ls.prev_pages[0..save_n], self.upage_list[0..save_n]);
        }
        ls.prev_pages_len = save_n;
        return fres;
    }

    // ── Truncate (DSpark verify rollback) ──────────────────────────────────────────────────────

    /// Rolls `(req_slot, kv_src_ord)` back to `new_rows` logical rows. Drains GPU first, drops
    /// deferred seals >= boundary, invalidates manager pages, clears LUT entries and tails, and
    /// re-hydrates a partial boundary page (fetched BEFORE any new `allocTail` so the pool
    /// lookup cannot alias the fresh tail) when `new_rows % rows_per_slab != 0`.
    pub fn truncateLayer(self: *Runtime, req_slot: u8, kv_src_ord: u8, new_rows: usize) !void {
        if (api.core_mod.dryOn()) return;
        if (req_slot >= self.max_slots or kv_src_ord >= self.n_kv_sources) return error.InvalidSlot;
        try self.flushEpoch();
        self.flushAllDeferredSeals();

        const rps: usize = self.layout.rows_per_slab;
        const ls = self.layerState(req_slot, kv_src_ord);
        const lut = self.lutBase(req_slot, kv_src_ord);
        const all_lut: [*]i32 = @ptrCast(@alignCast(self.page_lut_ext.ptr));

        if (new_rows == 0) {
            self.releaseDirectUnsealedPages(req_slot, kv_src_ord, 0, false);
            for (ls.tails.frames[0..ls.tails.len]) |f| self.manager.releaseTail(f.slab);
            ls.tails = .{};
            _ = try self.manager.truncateLayer(req_slot, kv_src_ord, 0);
            @memset(all_lut[lut..][0..self.max_pages], -1);
            ls.used_rows = 0;
            ls.direct_unsealed_hi = 0;
            ls.prev_pages_len = 0;
            return;
        }

        const last_page: u32 = @intCast((new_rows - 1) / rps);
        const rem: usize = new_rows % rps;

        // Drop tails strictly past the boundary page.
        var i: usize = 0;
        while (i < ls.tails.len) {
            const f = ls.tails.frames[i];
            if (f.page_id > last_page) {
                const removed = ls.tails.orderedRemove(i);
                if (removed.page_id < self.max_pages) all_lut[lut + removed.page_id] = -1;
                self.manager.releaseTail(removed.slab);
            } else {
                i += 1;
            }
        }

        if (self.direct_lut_enabled) {
            self.releaseDirectUnsealedPages(req_slot, kv_src_ord, last_page + 1, false);
        }

        if (self.direct_lut_enabled and rem != 0 and ls.tails.find(last_page) == null and last_page < self.max_pages) {
            const raw_id = all_lut[lut + last_page];
            if (raw_id >= 0) {
                if (@as(usize, ls.tails.len) >= max_tail_frames) ageDirectTails(ls, last_page, max_tail_frames - 1);
                try ls.tails.append(.{ .page_id = last_page, .slab = @intCast(raw_id), .mode = .pinned_direct });
            }
        }

        const need_hydrate = (rem != 0 and ls.tails.find(last_page) == null);

        // Partial boundary page not currently pinned: hydrate BEFORE
        // manager.truncateLayer drops it, so hydrateBoundary can read
        // last_page from pool or disk first.
        var hydrated_buf: ?[]u8 = null;
        defer if (hydrated_buf) |b| self.gpa.free(b);
        if (need_hydrate) {
            const tmp = try self.gpa.alloc(u8, self.geometry.page_bytes);
            const h = self.manager.hydrateBoundary(req_slot, kv_src_ord, last_page, tmp) catch |e| {
                self.gpa.free(tmp);
                return e;
            };
            if (h != .absent) {
                hydrated_buf = tmp;
            } else {
                self.gpa.free(tmp);
            }
        }

        // Invalidate manager pages >= trunc_from and clear their LUT
        // entries. When need_hydrate, trunc_from == last_page cleanly
        // unhashes any old resident/dirty copy of last_page (and drops
        // it from delta) BEFORE allocTail inserts a fresh tail.
        const trunc_from: u32 = if (need_hydrate) last_page else last_page + 1;
        _ = try self.manager.truncateLayer(req_slot, kv_src_ord, trunc_from);
        var pg: u32 = last_page + 1;
        while (pg < self.max_pages) : (pg += 1) {
            all_lut[lut + pg] = -1;
        }
        if (need_hydrate) {
            all_lut[lut + last_page] = -1;
        }
        ls.direct_unsealed_hi = @min(ls.direct_unsealed_hi, trunc_from);

        if (hydrated_buf) |tmp| {
            const slab = try self.manager.allocTail(req_slot, kv_src_ord, last_page);
            errdefer self.manager.releaseTail(slab);
            @memcpy(self.manager.pool.slabBytes(slab), tmp);
            try ls.tails.append(.{ .page_id = last_page, .slab = slab, .mode = if (self.direct_lut_enabled) .pinned_direct else .sealed_file });
            if (self.direct_lut_enabled) {
                all_lut[lut + last_page] = @intCast(slab);
                ls.direct_unsealed_hi = @max(ls.direct_unsealed_hi, last_page + 1);
            }
        }

        ls.used_rows = new_rows;
        ls.prev_pages_len = 0;
    }

    // ── Host row read/write (state restore / snapshot paths) ───────────────────────────────────

    /// Copies the first `n_rows` packed rows of `(req_slot, kv_src_ord)` into host buffers
    /// (`dst_codes` `[n_rows, codes_bytes]`, `dst_scales` `[n_rows, scales_bytes]`).
    pub fn readRowsHost(self: *Runtime, req_slot: u8, kv_src_ord: u8, n_rows: usize, dst_codes: []u8, dst_scales: []u8) !void {
        if (api.core_mod.dryOn()) {
            @memset(dst_codes, 0);
            @memset(dst_scales, 0);
            return;
        }
        if (req_slot >= self.max_slots or kv_src_ord >= self.n_kv_sources) return error.InvalidSlot;
        try self.flushEpoch();
        self.flushAllDeferredSeals();

        const rps: usize = self.layout.rows_per_slab;
        const row_bytes: usize = self.layout.row_bytes;
        const codes_bytes: usize = self.layout.codes_bytes;
        const scales_off: usize = self.layout.scales_off;
        const scales_bytes: usize = self.layout.scales_bytes;
        const n_pages: usize = (n_rows + rps - 1) / rps;
        if (n_pages > self.max_pages) return error.PageOutOfRange;
        const ls = self.layerState(req_slot, kv_src_ord);

        var page: u32 = 0;
        while (page < n_pages) : (page += 1) {
            var slab_opt: ?SlabId = null;
            var pinned_tail = false;
            if (ls.tails.find(page)) |idx| {
                slab_opt = ls.tails.frames[idx].slab;
                pinned_tail = true;
            } else if (self.direct_lut_enabled and page < self.max_pages and self.lutPtr(req_slot, kv_src_ord, page).* >= 0) {
                slab_opt = @intCast(self.lutPtr(req_slot, kv_src_ord, page).*);
                pinned_tail = true;
            }
            var fetched: [1]SlabId = undefined;
            if (slab_opt == null) {
                _ = try self.manager.fetch(req_slot, kv_src_ord, &.{page}, &fetched, null);
                slab_opt = fetched[0];
            }
            const slab = slab_opt.?;
            const src = self.manager.pool.slabBytes(slab);
            const row0: usize = @as(usize, page) * rps;
            const rows_here: usize = @min(rps, n_rows - row0);
            for (0..rows_here) |r| {
                const srow = row0 + r;
                const soff = r * row_bytes;
                @memcpy(dst_codes[srow * codes_bytes ..][0..codes_bytes], src[soff..][0..codes_bytes]);
                @memcpy(dst_scales[srow * scales_bytes ..][0..scales_bytes], src[soff + scales_off ..][0..scales_bytes]);
            }
            if (!pinned_tail) self.manager.pool.unpinSlab(slab);
        }
    }

    /// Replaces `(req_slot, kv_src_ord)` content with `n_rows` host packed rows, sealing completed
    /// pages beyond the tail window (or pinning them in the LUT while direct mode is live).
    pub fn writeRowsHost(self: *Runtime, req_slot: u8, kv_src_ord: u8, n_rows: usize, src_codes: []const u8, src_scales: []const u8) !void {
        if (api.core_mod.dryOn()) return;
        if (req_slot >= self.max_slots or kv_src_ord >= self.n_kv_sources) return error.InvalidSlot;
        try self.truncateLayer(req_slot, kv_src_ord, 0);

        const rps: usize = self.layout.rows_per_slab;
        const row_bytes: usize = self.layout.row_bytes;
        const codes_bytes: usize = self.layout.codes_bytes;
        const scales_off: usize = self.layout.scales_off;
        const scales_bytes: usize = self.layout.scales_bytes;
        const n_pages: usize = (n_rows + rps - 1) / rps;
        if (n_pages > self.max_pages) return error.PageOutOfRange;
        const ls = self.layerState(req_slot, kv_src_ord);
        const lut = self.lutBase(req_slot, kv_src_ord);
        const all_lut: [*]i32 = @ptrCast(@alignCast(self.page_lut_ext.ptr));

        var page: u32 = 0;
        while (page < n_pages) : (page += 1) {
            const slab = try self.manager.allocTail(req_slot, kv_src_ord, page);
            errdefer self.manager.releaseTail(slab);
            const dst = self.manager.pool.slabBytes(slab);
            @memset(dst, 0);
            const row0: usize = @as(usize, page) * rps;
            const rows_here: usize = @min(rps, n_rows - row0);
            for (0..rows_here) |r| {
                const srow = row0 + r;
                const doff = r * row_bytes;
                @memcpy(dst[doff..][0..codes_bytes], src_codes[srow * codes_bytes ..][0..codes_bytes]);
                @memcpy(dst[doff + scales_off ..][0..scales_bytes], src_scales[srow * scales_bytes ..][0..scales_bytes]);
            }
            const is_last = page + 1 == n_pages;
            const keep_tail = is_last or (page + 1 > n_pages -| @as(usize, self.keep_unsealed_tails) and !self.direct_lut_enabled);
            _ = keep_tail;
            if (self.direct_lut_enabled) {
                if (@as(u32, page) + self.keep_unsealed_tails >= n_pages) {
                    try ls.tails.append(.{ .page_id = page, .slab = slab, .mode = .pinned_direct });
                }
                all_lut[lut + page] = @intCast(slab);
                ls.direct_unsealed_hi = @max(ls.direct_unsealed_hi, page + 1);
            } else if (is_last) {
                try ls.tails.append(.{ .page_id = page, .slab = slab, .mode = .sealed_file });
            } else {
                self.manager.sealTail(slab);
            }
        }
        ls.used_rows = n_rows;
        ls.prev_pages_len = 0;
    }

    // ── Warm / stats ─────────────────────────────────────────────────────────────────────────────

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
            const ok = try metal_def.launchInPlace(sc.s, &append_comp_slab_def, &.{ codes, scales, phys_arr, meta_arr }, &.{.{ .shape = &.{ ci(self.n_slabs), ci(self.layout.page_bytes) }, .dt = .uint8 }}, .{ @max(self.layout.codes_bytes + self.layout.scales_bytes, 1), 1, 1 }, .{ 256, 1, 1 }, &.{}, &.{}, &.{self.slab_pool_arr});
            _ = ok;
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
            try metal_def.launch(sc.s, &unpack_picks_slab_def, &.{ self.slab_pool_arr, self.page_lut_arr, topk, meta_arr }, &.{ .{ .shape = &.{ ci(1), ci(self.layout.head_dim) }, .dt = act }, .{ .shape = &.{ 1, 1 }, .dt = .int32 } }, .{ @max(self.layout.codes_bytes / 4, 1), 1, 1 }, .{ 256, 1, 1 }, &.{ .{ .name = "G", .v = ci(self.layout.group) }, .{ .name = "MODE", .v = qat_mod.packMode(.fp4_e4m3) } }, &.{.{ .name = "T", .dt = act }}, &outs);
            const y = try sc.keep(outs[0]);
            _ = y;
            errdefer _ = mlx.mlx_array_free(outs[1]);
            const ids = try sc.keep(outs[1]);
            _ = ids;
        }
    }

    pub fn stats(self: *Runtime) kv_offload.OffloadStats {
        return self.manager.stats();
    }

    pub fn counters(self: *const Runtime) RuntimeCounters {
        return .{
            .jobs_resolved = self.jobs_resolved.load(.acquire),
            .direct_lut_hits = self.direct_lut_hits.load(.acquire),
            .prefetches_issued = self.prefetches_issued.load(.acquire),
            .prefetches_skipped_expert = self.prefetches_skipped_expert.load(.acquire),
            .aborts = self.aborts.load(.acquire),
            .worker_errors = self.worker_errors.load(.acquire),
            .direct_to_ssd_transitions = self.direct_to_ssd_transitions.load(.acquire),
        };
    }

    // ── Two-FD .kvp sidecar snapshot / restore ───────────────────────────────────────────────────
    // Mirrors `qwen4_offload.snapshotSlotToKvp/restoreSlotFromKvp`, adapted to DSv41's
    // per-`kv_src_ord` row counts, `direct_lut_enabled` bool and `TailTracker` tails.

    /// Streams `min(row_counts[ord], ls.used_rows)` rows of every kv source of `req_slot` into a
    /// sealed `e<entry_id>.kvp` + `e<entry_id>.kvi` sidecar in `kvp_dir`, in 16-page (256 KiB)
    /// batches so the full KV is never copied into RAM. Never leaves Direct-LUT mode and never
    /// mutates the live request. Returns `false` on dry mode / free slot / short `row_counts` / empty.
    pub fn snapshotSlotToKvp(self: *Runtime, req_slot: u8, kvp_dir: []const u8, entry_id: u64, row_counts: []const usize) !bool {
        if (api.core_mod.dryOn() or req_slot >= self.max_slots or self.slot_free[req_slot] or row_counts.len < self.n_kv_sources) return false;
        try self.flushEpoch();
        self.flushAllDeferredSeals();

        const rps: usize = self.layout.rows_per_slab;
        var n_pages: [max_kv_sources]u32 = @splat(0);
        var max_pages_snap: u32 = 0;
        for (0..@as(usize, self.n_kv_sources)) |ord| {
            const ls = self.layerState(req_slot, @intCast(ord));
            const rows = @min(row_counts[ord], ls.used_rows);
            if (rows > 0) {
                n_pages[ord] = @intCast((rows + rps - 1) / rps);
                max_pages_snap = @max(max_pages_snap, n_pages[ord]);
            }
        }
        if (max_pages_snap == 0) return false;

        try @import("../io_util.zig").makeDirPath(io(), kvp_dir);
        var snap_store = try kv_offload.store.Store.openAtDir(self.gpa, kvp_dir, .{
            .page_bytes = self.geometry.page_bytes,
            .layers = self.n_kv_sources,
            .max_pages = max_pages_snap,
            .gov = self.gov,
            .verify_reads = false,
        });
        defer snap_store.close();

        // Reserve a filename outside the live slot range even if `kvp_dir` coincides with the offload store.
        const snap_gen: u32 = @truncate(entry_id +% 1);
        const delta = try snap_store.createDelta(std.math.maxInt(u8), if (snap_gen == 0) 1 else snap_gen, null, 0);
        var sealed = false;
        errdefer if (!sealed) delta.abandon();

        const page_bytes: usize = self.geometry.page_bytes;
        const batch_cap: usize = 16;
        const scratch = try self.gpa.alloc(u8, batch_cap * page_bytes);
        defer self.gpa.free(scratch);
        var slices: [batch_cap][]const u8 = undefined;
        var crcs: [batch_cap]u32 = undefined;
        var batch_l: [batch_cap]u32 = undefined;
        var batch_pg: [batch_cap]u32 = undefined;
        var n_batch: usize = 0;

        for (0..@as(usize, self.n_kv_sources)) |ord| {
            const ord8: u8 = @intCast(ord);
            const ls = self.layerState(req_slot, ord8);
            var pg: u32 = 0;
            while (pg < n_pages[ord]) : (pg += 1) {
                const dst = scratch[n_batch * page_bytes ..][0..page_bytes];
                if (self.direct_lut_enabled and pg < self.max_pages and self.lutPtr(req_slot, ord8, pg).* >= 0) {
                    @memcpy(dst, self.manager.pool.slabBytes(@intCast(self.lutPtr(req_slot, ord8, pg).*)));
                } else if (ls.tails.find(pg)) |idx| {
                    @memcpy(dst, self.manager.pool.slabBytes(ls.tails.frames[idx].slab));
                } else {
                    const h = try self.manager.hydrateBoundary(req_slot, ord8, pg, dst);
                    if (h == .absent) return error.PageNotOnDisk;
                }
                slices[n_batch] = dst;
                batch_l[n_batch] = @intCast(ord);
                batch_pg[n_batch] = pg;
                n_batch += 1;
                if (n_batch == batch_cap) {
                    const wres = try delta.appendPages(slices[0..n_batch], crcs[0..n_batch], true);
                    if (wres.written != n_batch) return error.IoFailed;
                    for (0..n_batch) |k| {
                        delta.commit(batch_l[k], batch_pg[k], wres.first_file_idx + @as(u32, @intCast(k)), crcs[k]);
                    }
                    n_batch = 0;
                }
            }
        }
        if (n_batch > 0) {
            const wres = try delta.appendPages(slices[0..n_batch], crcs[0..n_batch], true);
            if (wres.written != n_batch) return error.IoFailed;
            for (0..n_batch) |k| {
                delta.commit(batch_l[k], batch_pg[k], wres.first_file_idx + @as(u32, @intCast(k)), crcs[k]);
            }
        }
        _ = try delta.seal(entry_id);
        sealed = true;
        delta.destroy();
        return true;
    }

    /// Restores sealed `e<entry_id>.kvp` + `e<entry_id>.kvi` from `kvp_dir` into allocated `req_slot`.
    /// - Direct-LUT fast path (fits pool AND every layer fits `max_tail_frames` in `ls.tails`):
    ///   `preadBatch` straight into tail slabs + `page_lut`, staying in zero-event Direct-LUT mode.
    ///   The tail-capacity gate matters: in Direct-LUT mode `appendComp` puts EVERY page in
    ///   `ls.tails` and `freeSlot`/`transitionDirectToSsd` iterate it, so a layer over
    ///   `max_tail_frames` taken here would later hit `Dsv41TailOverflow` — the Two-FD path avoids it.
    /// - Zero-copy overflow path: transitions to Split-CB, `attachExternalBase` reads prefix pages
    ///   straight from the `.kvp` FD on demand, partial boundary page hydrated into a pinned tail.
    pub fn restoreSlotFromKvp(self: *Runtime, req_slot: u8, kvp_dir: []const u8, entry_id: u64, row_counts: []const usize) !void {
        if (api.core_mod.dryOn() or req_slot >= self.max_slots or self.slot_free[req_slot] or row_counts.len < self.n_kv_sources) return error.InvalidSlot;
        const base = try kv_offload.store.Store.openBaseAtDir(self.gpa, kvp_dir, entry_id);
        var base_owned = true;
        errdefer if (base_owned) base.close();
        if (base.page_bytes != self.geometry.page_bytes or base.layers != self.n_kv_sources) return error.InvalidGeometry;

        const rps: usize = self.layout.rows_per_slab;
        var n_pages: [max_kv_sources]u32 = @splat(0);
        var total_pages: usize = 0;
        var max_page_id: u32 = 0;
        var max_layer_pages: u32 = 0;
        for (0..@as(usize, self.n_kv_sources)) |ord| {
            const rows = row_counts[ord];
            if (rows == 0) continue;
            const np: u32 = @intCast((rows + rps - 1) / rps);
            var pg: u32 = 0;
            while (pg < np) : (pg += 1) {
                if (base.locate(@intCast(ord), pg) == null) return error.PageNotOnDisk;
            }
            n_pages[ord] = np;
            total_pages += np;
            max_layer_pages = @max(max_layer_pages, np);
            if (np > 0) max_page_id = @max(max_page_id, np - 1);
        }
        if (total_pages == 0) {
            base.close();
            base_owned = false;
            try self.resetSlot(req_slot);
            return;
        }
        if (max_page_id >= self.max_pages) return error.PageOutOfRange;

        try self.resetSlot(req_slot);

        // Direct-LUT fast path: every restored page becomes a pinned-direct tail + LUT entry.
        const direct_fits = self.direct_lut_enabled and max_page_id < self.max_pages and
            self.manager.stats().free_slabs > total_pages + @max(@as(u64, self.activeSlotCount()), 1) * @as(u64, self.geometry.max_unique_pages_per_window) * @as(u64, self.geometry.max_pinned_windows) + @as(u64, self.lru_headroom_slabs);
        if (direct_fits) {
            errdefer self.resetSlot(req_slot) catch {};
            const read_batch_cap: usize = 64;
            var reqs: [read_batch_cap]kv_offload.io_engine.ReadReq = undefined;
            var req_crcs: [read_batch_cap]u32 = undefined;
            var n_req: usize = 0;
            for (0..@as(usize, self.n_kv_sources)) |ord| {
                const ord8: u8 = @intCast(ord);
                const np = n_pages[ord];
                if (np == 0) continue;
                const ls = self.layerState(req_slot, ord8);
                var pg: u32 = 0;
                while (pg < np) : (pg += 1) {
                    const loc = base.locate(@intCast(ord), pg).?;
                    const slab = try self.manager.allocTail(req_slot, ord8, pg);
                    ls.direct_unsealed_hi = pg + 1;
                    self.lutPtr(req_slot, ord8, pg).* = @intCast(slab);
                    if (pg + self.keep_unsealed_tails >= np) {
                        try ls.tails.append(.{ .page_id = pg, .slab = slab, .mode = .pinned_direct });
                    }
                    reqs[n_req] = .{ .fd = loc.fd, .offset = loc.offset, .dst = self.manager.pool.slabBytes(slab) };
                    req_crcs[n_req] = loc.crc;
                    n_req += 1;
                    if (n_req == read_batch_cap) {
                        const r = self.manager.engine.preadBatch(reqs[0..n_req], .p0);
                        if (r != .ok) return error.IoFailed;
                        if (self.manager.st.verify_reads) {
                            for (reqs[0..n_req], req_crcs[0..n_req]) |req, want_crc| {
                                if (kv_offload.store.crc32c(req.dst) != want_crc) return error.BadChecksum;
                            }
                        }
                        n_req = 0;
                    }
                }
                ls.used_rows = row_counts[ord];
                ls.direct_unsealed_hi = np;
                ls.prev_pages_len = 0;
            }
            if (n_req > 0) {
                const r = self.manager.engine.preadBatch(reqs[0..n_req], .p0);
                if (r != .ok) return error.IoFailed;
                if (self.manager.st.verify_reads) {
                    for (reqs[0..n_req], req_crcs[0..n_req]) |req, want_crc| {
                        if (kv_offload.store.crc32c(req.dst) != want_crc) return error.BadChecksum;
                    }
                }
            }
            base.close();
            base_owned = false;
            return;
        }

        // Zero-copy Two-FD overflow path: prefix pages stay on the read-only base FD.
        // Per-layer base limits use floor full-page counts (excluding partial tail pages and
        // respecting differing per-layer `compress_ratios`).
        if (self.direct_lut_enabled) self.transitionDirectToSsd();
        var layer_limits: [max_kv_sources]u32 = @splat(0);
        for (0..@as(usize, self.n_kv_sources)) |ord| {
            layer_limits[ord] = @intCast(row_counts[ord] / rps);
        }
        try self.manager.attachExternalBase(req_slot, base, layer_limits[0..self.n_kv_sources]);
        base_owned = false;
        errdefer self.resetSlot(req_slot) catch {};
        for (0..@as(usize, self.n_kv_sources)) |ord| {
            const ord8: u8 = @intCast(ord);
            const rows = row_counts[ord];
            const ls = self.layerState(req_slot, ord8);
            ls.used_rows = rows;
            ls.direct_unsealed_hi = 0;
            ls.prev_pages_len = 0;
            if (rows > 0 and rows % rps != 0) {
                const partial_pg: u32 = @intCast(rows / rps);
                const tmp = try self.gpa.alloc(u8, self.geometry.page_bytes);
                defer self.gpa.free(tmp);
                const h = try self.manager.hydrateBoundary(req_slot, ord8, partial_pg, tmp);
                if (h == .absent) return error.PageNotOnDisk;
                const slab = try self.manager.allocTail(req_slot, ord8, partial_pg);
                errdefer self.manager.releaseTail(slab);
                @memcpy(self.manager.pool.slabBytes(slab), tmp);
                try ls.tails.append(.{ .page_id = partial_pg, .slab = slab, .mode = .sealed_file });
            }
        }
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
