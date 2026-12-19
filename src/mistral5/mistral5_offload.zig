//! Mistral 5 SSD KV-offload runtime: thin Mistral 5 layout & attention adapter over the shared
//! `src/arch/kv_offload.zig` runtime engine (`SlabPool`, `OffloadEngine`, `JobQueue`, `DedupTable`,
//! `DeferredSealQueue`).
//!
//! Strictly MLX-free (`cooler-no-mlx-import` compliant):
//! - Supports both FP8 (`528 B/tok`, 31 rows/slab) and BF16 (`1024 B/tok`, 16 rows/slab) DSA
//!   layers simultaneously in one 16 KiB slab pool and `.kvp` store (trunk + optional MTP).
//! - Two seamless read paths at runtime: zero-event Direct-LUT while pages fit in RAM, and
//!   Split-CB SSD (`dense_lut` / `packed_phys` / `prefill_phys`) with `projectQkv` overlap.
//! - Honors `plan.Mode.dry` (`api.core_mod.dryOn()`) as strict no-ops.
const std = @import("std");
const api = @import("../tensor/api.zig");
const arch_kv = @import("../arch/kv_offload.zig");
const kv_offload = @import("../kv_offload/mod.zig");
const governor_mod = @import("../ssd_io_governor.zig");
const cfg_mod = @import("mistral5_config.zig");
const slab_layout = @import("mistral5_slab_layout.zig");
const attn_mod = @import("mistral5_attn.zig");
const idx_mod = @import("mistral5_index.zig");

pub const SlabLayout = slab_layout.SlabLayout;
const Arr = api.Arr;
const SlabId = kv_offload.SlabId;
pub const W_INFLIGHT = arch_kv.W_INFLIGHT;

pub const max_slots_cap: usize = 64;
pub const max_dsa_layers: usize = 33; // max_dsa (32) + 1 MTP
pub const max_tail_frames: usize = arch_kv.max_tail_frames;
pub const max_batch_pages: usize = arch_kv.max_batch_pages;
pub const default_keep_unsealed_tails: u8 = arch_kv.default_keep_unsealed_tails;
/// Single-window decode/verify row ceiling (covers T=1 decode and T=2..8 MTP verify).
pub const default_max_window_rows: u32 = 16;
/// Wide Split-CB prefill tile row ceiling (64 * 2048 * 4 B = 512 KiB staging; full GPU saturation).
pub const prefill_max_rows: u32 = 64;
/// Compact LUT entries for `visible <= 2048` in Split-CB mode (`ceil(2048 / 16) = 128`).
pub const dense_lut_entries: u32 = 128;

pub const TailFrame = arch_kv.TailFrame;
pub const TailTracker = arch_kv.TailTracker(error.Mistral5TailOverflow);
pub const KvpPinGuard = arch_kv.KvpPinGuard;
pub const LayerState = arch_kv.LayerState(error.Mistral5TailOverflow);

pub const RuntimeOptions = struct {
    cfg: cfg_mod.Config,
    mtp_enabled: bool = false,
    geometry: kv_offload.PageGeometry,
    n_slabs: u32,
    max_slots: u8 = 4,
    max_pages: u32 = 32768,
    dir: []const u8,
    lru_headroom_slabs: u32 = 4,
    flush_watermark_percent: u8 = 75,
    verify_reads: bool = false,
    max_window_rows: u32 = default_max_window_rows,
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
    tail_warmups: u64 = 0,
};

const ResolveKind = enum(u8) {
    /// `visible <= 2048`: fetch `0..page_count-1` (<= 128 pages) into `win_lut_ext[win_idx]`.
    dense_lut,
    /// `visible > 2048` single-window decode/verify: dedup & remap `picks` into `phys_ext[win_idx]`.
    packed_phys,
    /// `visible > 2048` wide prefill tile: dedup & remap `picks` into `prefill_phys_ext[0]`.
    prefill_phys,
};

const QueuedJob = struct {
    seq: u64 = 0,
    win_idx: u32 = 0,
    win_slot: ?*kv_offload.window.Slot = null,
    drain_only: bool = false,
    kind: ResolveKind = .packed_phys,
    req_slot: u8 = 0,
    layer_ord: u8 = 0,
    p0: u32 = 0,
    rows: u32 = 0,
    page_count: u32 = 0,
    topk_ptr: usize = 0,
    is_prefill: bool = false,
    is_verify: bool = false,
};

/// Prepared attention handle returned BEFORE `projectQkv` so CPU `pread` + remap runs in parallel
/// with QKV projection and `writeKvSlab`.
pub const PreparedAttn = struct {
    req_slot: u8 = 0,
    layer_ord: u8 = 0,
    p0: usize = 0,
    rows: usize = 0,
    /// True when Split-CB resolution was already scheduled for the entire `rows` batch.
    resolved_single: bool = false,
    /// True when Direct-LUT handles the entire `rows` batch with zero events.
    direct: bool = false,
    /// Mode passed to `attentionSlab`: 0 = LUT (`page_lut` or `win_lut`), 1 = packed-phys `ids`.
    mode: i32 = 0,
    lut_off: i32 = 0,
    max_pages: i32 = 0,
    seq: u64 = 0,
    use_win_lut: bool = false,
    phys_arr: Arr = api.none,
    /// Pinned physical slab IDs for `writeKvSlab` when `append_single == true`.
    append_single: bool = false,
    phys_pages: [max_batch_pages]i32 = @splat(0),
    n_phys_pages: usize = 0,
    transition_after_append: bool = false,

    /// Non-null when this window was committed with `defer_unpin` and awaits `releaseBatchWindows`.
    win_slot: ?*kv_offload.window.Slot = null,

    pub fn deinit(self: *PreparedAttn) void {
        api.free(self.phys_arr);
        self.phys_arr = api.none;
    }
};

pub const Runtime = struct {
    pub const Job = QueuedJob;
    pub const engine_cfg: arch_kv.EngineConfig = .{
        .max_slots_cap = max_slots_cap,
        .max_layers_cap = max_dsa_layers,
        .tail_overflow_err = error.Mistral5TailOverflow,
        .worker_err = error.Mistral5OffloadWorkerError,
        .fast_tail_truncate = true,
        .write_host_keep_all_tails = true,
        .write_host_check_transition = true,
        .has_prefill_retain_seq = false,
    };
    const Engine = arch_kv.OffloadEngine(Runtime);

    kvp_pins: [max_slots_cap]?KvpPinGuard = @splat(null),
    gpa: std.mem.Allocator,
    cfg: cfg_mod.Config,
    mtp_enabled: bool,
    geometry: kv_offload.PageGeometry,
    n_trunk: u32,
    n_layers: u32,
    layer_fp8: [max_dsa_layers]bool = @splat(true),
    n_slabs: u32,
    max_slots: u8,
    max_pages: u32,
    max_window_rows: u32,
    keep_unsealed_tails: u8,
    register_cooler_hooks: bool,
    cooler_hook: api.OffloadRegistration = undefined,
    lru_headroom_slabs: u32,
    gov: *governor_mod.Governor,

    /// Shared GPU-visible slab pool, direct-LUT page table, and decode/prefill phys/topk rings.
    slabs: arch_kv.SlabPool,
    /// Compact Split-CB dense LUT (`W_INFLIGHT * 128` ints = 16 KiB) for `visible <= 2048`.
    win_lut_ext: *api.ExternalSlab,
    win_lut_arr: Arr,
    /// Persistent zeroed `[16, 256]` bf16 slab for zero-sync GPU `clearRows` on small ranges (`discardHandover`).
    zero_kv_ext: *api.ExternalSlab,
    zero_kv_arr: Arr,
    /// Per-window unique-page fetch ceiling (`<= manager_max_fetch`).
    prefill_page_budget: u32,
    decode_page_budget: u32,

    manager: *kv_offload.Manager,
    ev_gpu_step: api.SharedEvent,
    ev_cpu_ready: api.SharedEvent,
    listener: api.SharedEventListener,

    next_seq: u64 = 0,
    next_seq_atomic: std.atomic.Value(u64) = .init(0),
    layers: []LayerState,
    slot_free: [max_slots_cap]bool = @splat(true),
    slot_req_gen: [max_slots_cap]u32 = @splat(0),
    next_req_gen: u32 = 1,

    direct_lut_enabled: bool = false,
    allow_direct_lut: bool = true,

    q: arch_kv.JobQueue(QueuedJob) = .{},
    seals: arch_kv.DeferredSealQueue = .{},
    poisoned: std.atomic.Value(bool) = .init(false),
    last_prefill_seq: u64 = 0,

    /// Worker-exclusive dedup scratch (zero heap allocations after `create`).
    upage_list: []u32,
    upage_phys: []SlabId,
    dedup_remap: []u32,
    dedup: arch_kv.DedupTable,
    predict_scratch: []u32,
    prev_cap: u32,

    worker_errors: std.atomic.Value(u64) = .init(0),
    ctr: arch_kv.AtomicCounters = .{},
    tl: arch_kv.TimelineRing = .{},
    worker: ?std.Thread = null,

    // ── Arch Hooks for `arch_kv.OffloadEngine` ───────────────────────────────────────────────

    pub fn layoutOf(self: *const Runtime, layer_ord: u8) SlabLayout {
        return SlabLayout.init(self.layer_fp8[layer_ord]);
    }

    pub fn rowsPerSlab(self: *const Runtime, layer_ord: u8) usize {
        return self.layoutOf(layer_ord).rows_per_slab;
    }

    pub fn prefetchNextLayer(self: *const Runtime, job: QueuedJob) ?u8 {
        if (self.n_trunk <= 1 or job.layer_ord >= self.n_trunk) return null;
        return @intCast((@as(usize, job.layer_ord) + 1) % @as(usize, self.n_trunk));
    }

    pub fn layerState(self: *Runtime, req_slot: u8, layer_ord: u8) *LayerState {
        return Engine.layerState(self, req_slot, layer_ord);
    }

    // ── Lifecycle ────────────────────────────────────────────────────────────────────────────

    pub fn create(gpa: std.mem.Allocator, opts: RuntimeOptions) !*Runtime {
        if (opts.max_slots == 0 or opts.max_slots > max_slots_cap) return error.InvalidSlot;
        const n_trunk: u32 = opts.cfg.num_dsa_blocks;
        const has_mtp = opts.mtp_enabled and opts.cfg.mtp != null;
        const n_layers: u32 = n_trunk + @as(u32, @intFromBool(has_mtp));
        if (n_layers == 0 or n_layers > max_dsa_layers or n_layers != opts.geometry.offloaded_layers) return error.InvalidSlot;
        if (opts.n_slabs == 0 or opts.max_pages == 0) return error.InvalidSlot;
        if (opts.geometry.page_bytes != SlabLayout.default_page_bytes) return error.InvalidGeometry;

        var layer_fp8: [max_dsa_layers]bool = @splat(true);
        for (0..n_trunk) |i| layer_fp8[i] = opts.cfg.dsa.fp8_kv_cache;
        if (has_mtp) layer_fp8[n_trunk] = opts.cfg.mtp.?.dsa.fp8_kv_cache;

        const topk: u32 = @max(opts.cfg.dsa.topk, 1);
        const max_window_rows: u32 = @max(opts.max_window_rows, 1);
        const phys_per_window: u32 = max_window_rows * topk;
        const prefill_phys_cap: u32 = prefill_max_rows * topk;
        const max_elems: u32 = @max(phys_per_window, prefill_phys_cap);

        const tails = opts.geometry.activeTailSlabs(opts.max_slots);
        const usable: u64 = @as(u64, opts.n_slabs) -| tails -| opts.lru_headroom_slabs;
        const win_div: u64 = @as(u64, opts.max_slots) * @max(@as(u64, opts.geometry.max_pinned_windows), 1);
        const decode_page_budget: u32 = @intCast(@max(
            @as(u64, opts.geometry.max_unique_pages_per_window),
            @min(usable / @max(win_div, 1), 16384),
        ));
        const prefill_div: u64 = @max(@as(u64, opts.max_slots) * 2, 2);
        const prefill_page_budget: u32 = @intCast(@max(
            @as(u64, opts.geometry.max_unique_pages_per_window),
            @min(usable / prefill_div, 16384),
        ));
        const manager_max_fetch: u32 = @max(@max(decode_page_budget, prefill_page_budget), dense_lut_entries);

        var slabs = try arch_kv.SlabPool.init(
            opts.n_slabs,
            opts.geometry.page_bytes,
            opts.max_slots,
            n_layers,
            opts.max_pages,
            phys_per_window,
            prefill_phys_cap,
        );
        errdefer slabs.deinit(true);

        const win_lut_elems: usize = W_INFLIGHT * dense_lut_entries;
        const win_lut_ext = try api.allocExternalSlab(@max(win_lut_elems * @sizeOf(i32), 4096));
        errdefer api.freeExternalSlab(win_lut_ext);
        @memset(win_lut_ext.bytes(), 0xFF);
        const win_lut_arr = try api.wrapExternalSlab(win_lut_ext, 0, &.{@intCast(win_lut_elems)}, .int32);
        errdefer api.free(win_lut_arr);

        const zero_kv_ext = try api.allocExternalSlab(16 * 256 * @sizeOf(u16));
        errdefer api.freeExternalSlab(zero_kv_ext);
        @memset(zero_kv_ext.bytes(), 0);
        const zero_kv_arr = try api.wrapExternalSlab(zero_kv_ext, 0, &.{ 16, 256 }, .bfloat16);
        errdefer api.free(zero_kv_arr);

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

        const prev_cap: u32 = @max(opts.geometry.max_unique_pages_per_window, topk);
        const layers = try Engine.initLayers(gpa, @as(usize, opts.max_slots) * @as(usize, n_layers), prev_cap);
        errdefer Engine.deinitLayers(gpa, layers);

        const upage_list = try gpa.alloc(u32, manager_max_fetch);
        errdefer gpa.free(upage_list);
        const upage_phys = try gpa.alloc(SlabId, manager_max_fetch);
        errdefer gpa.free(upage_phys);
        const dedup_remap = try gpa.alloc(u32, max_elems);
        errdefer gpa.free(dedup_remap);
        var dedup = try arch_kv.DedupTable.init(gpa, manager_max_fetch);
        errdefer dedup.deinit(gpa);
        const predict_scratch = try gpa.alloc(u32, @min(@as(usize, prev_cap) * 2, @as(usize, manager_max_fetch)));
        errdefer gpa.free(predict_scratch);

        const self = try gpa.create(Runtime);
        errdefer gpa.destroy(self);
        self.* = .{
            .gpa = gpa,
            .cfg = opts.cfg,
            .mtp_enabled = has_mtp,
            .geometry = opts.geometry,
            .n_trunk = n_trunk,
            .n_layers = n_layers,
            .layer_fp8 = layer_fp8,
            .n_slabs = opts.n_slabs,
            .max_slots = opts.max_slots,
            .max_pages = opts.max_pages,
            .max_window_rows = max_window_rows,
            .keep_unsealed_tails = @min(opts.keep_unsealed_tails, @as(u8, max_tail_frames - 2)),
            .register_cooler_hooks = opts.register_cooler_hooks,
            .lru_headroom_slabs = opts.lru_headroom_slabs,
            .gov = gov,
            .slabs = slabs,
            .win_lut_ext = win_lut_ext,
            .win_lut_arr = win_lut_arr,
            .zero_kv_ext = zero_kv_ext,
            .zero_kv_arr = zero_kv_arr,
            .prefill_page_budget = prefill_page_budget,
            .decode_page_budget = decode_page_budget,
            .manager = sync_bundle.manager,
            .ev_gpu_step = sync_bundle.ev_gpu_step,
            .ev_cpu_ready = sync_bundle.ev_cpu_ready,
            .listener = sync_bundle.listener,
            .layers = layers,
            .direct_lut_enabled = opts.allow_direct_lut and !arch_kv.directLutEnvOff(),
            .allow_direct_lut = opts.allow_direct_lut,
            .upage_list = upage_list,
            .upage_phys = upage_phys,
            .dedup_remap = dedup_remap,
            .dedup = dedup,
            .predict_scratch = predict_scratch,
            .prev_cap = prev_cap,
        };

        try Engine.startWorkerAndHooks(self);
        return self;
    }

    pub fn destroy(self: *Runtime) void {
        const gpa = self.gpa;
        self.deinit();
        gpa.destroy(self);
    }

    fn deinit(self: *Runtime) void {
        api.synchronize(api.stream()) catch {};
        if (self.register_cooler_hooks) self.cooler_hook.unregister();
        Engine.stopWorker(self);
        Engine.deinitManagerAndEvents(self);
        api.free(self.win_lut_arr);
        api.free(self.zero_kv_arr);
        api.freeExternalSlabNoSync(self.zero_kv_ext);
        api.freeExternalSlabNoSync(self.win_lut_ext);
        self.slabs.deinit(false);
        api.synchronize(api.stream()) catch {};
        const gpa = self.gpa;
        Engine.deinitLayers(gpa, self.layers);
        gpa.free(self.upage_list);
        gpa.free(self.upage_phys);
        gpa.free(self.dedup_remap);
        self.dedup.deinit(gpa);
        gpa.free(self.predict_scratch);
        self.* = undefined;
    }

    // ── Shared Engine Public Surface ─────────────────────────────────────────────────────────

    pub fn setKvpPin(self: *Runtime, slot: u8, pin: ?KvpPinGuard) void {
        Engine.setKvpPin(self, slot, pin);
    }
    pub fn resetAfterAbort(self: *Runtime) void {
        Engine.resetAfterAbort(self);
    }
    pub fn canAccommodateConcurrency(self: *const Runtime, new_conc: u32) bool {
        return Engine.canAccommodateConcurrency(self, new_conc);
    }
    pub fn maxAdmittedConcurrency(self: *const Runtime) u32 {
        return Engine.maxAdmittedConcurrency(self);
    }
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
    pub fn transitionDirectToSsd(self: *Runtime) void {
        Engine.transitionDirectToSsd(self);
    }
    pub fn canDirectLut(self: *const Runtime, req_slot: u8, layer_ord: u8, end_row: usize) bool {
        return Engine.canDirectLut(self, req_slot, layer_ord, end_row);
    }
    pub fn waitReady(self: *Runtime, seq: u64) !void {
        return Engine.waitReady(self, seq);
    }
    pub fn flushEpoch(self: *Runtime) !void {
        return Engine.flushEpoch(self);
    }
    pub fn truncateLayer(self: *Runtime, req_slot: u8, layer_ord: u8, new_rows: usize) !void {
        return Engine.truncateLayer(self, req_slot, layer_ord, new_rows);
    }
    pub fn snapshotSlotToKvp(self: *Runtime, req_slot: u8, kvp_dir: []const u8, entry_id: u64, row_counts: []const usize) !bool {
        return Engine.snapshotSlotToKvp(self, req_slot, kvp_dir, entry_id, row_counts);
    }
    pub fn restoreSlotFromKvp(self: *Runtime, req_slot: u8, kvp_dir: []const u8, entry_id: u64, row_counts: []const usize) !bool {
        return Engine.restoreSlotFromKvp(self, req_slot, kvp_dir, entry_id, row_counts);
    }

    // ── Append KV & Clear Rows ───────────────────────────────────────────────────────────────

    /// Appends `k` and `v` (`[t, 256]` bf16) into `(req_slot, layer_ord)` starting at `start_row`.
    /// Used by MTP `prime` and multi-chunk Split-CB prefill. Strict dry-mode no-op.
    pub fn appendKv(self: *Runtime, req_slot: u8, layer_ord: u8, k: Arr, v: Arr, start_row: usize) !void {
        if (req_slot >= self.max_slots or layer_ord >= self.n_layers) return error.InvalidSlot;
        const k_dims = api.getShape(k);
        if (k_dims.len != 2 or k_dims[0] <= 0) return error.TensorShape;
        const n_rows: usize = @intCast(k_dims[0]);
        if (api.core_mod.dryOn()) return;

        const layout = self.layoutOf(layer_ord);
        var phys_pages: [max_batch_pages]i32 = @splat(0);
        var n_phys: usize = 0;
        var transition = false;
        const chunk_rows = try Engine.collectTailPages(self, req_slot, layer_ord, start_row, n_rows, &phys_pages, &n_phys, &transition);
        const k_chunk = if (chunk_rows == n_rows) try api.retain(k) else try api.slice(k, &.{ 0, 0 }, &.{ @intCast(chunk_rows), 256 }, &.{ 1, 1 });
        defer api.free(k_chunk);
        const v_chunk = if (chunk_rows == n_rows) try api.retain(v) else try api.slice(v, &.{ 0, 0 }, &.{ @intCast(chunk_rows), 256 }, &.{ 1, 1 });
        defer api.free(v_chunk);
        try attn_mod.writeKvSlab(
            k_chunk,
            v_chunk,
            self.slabs.slab_pool_arr,
            phys_pages[0..n_phys],
            @intCast(start_row),
            @intCast(layout.rows_per_slab),
            @intCast(self.n_slabs),
            layout.fp8,
        );
        const rest_row = start_row + chunk_rows;
        Engine.finishAppendTails(self, req_slot, layer_ord, rest_row);
        if (transition) Engine.transitionDirectToSsd(self);
        if (chunk_rows < n_rows) {
            const k_rest = try api.slice(k, &.{ @intCast(chunk_rows), 0 }, &.{ @intCast(n_rows), 256 }, &.{ 1, 1 });
            defer api.free(k_rest);
            const v_rest = try api.slice(v, &.{ @intCast(chunk_rows), 0 }, &.{ @intCast(n_rows), 256 }, &.{ 1, 1 });
            defer api.free(v_rest);
            return self.appendKv(req_slot, layer_ord, k_rest, v_rest, rest_row);
        }
    }

    /// Zeroes logical rows `[start, end)` in `(req_slot, layer_ord)` (used for skipped MTP priming rows).
    pub fn clearRows(self: *Runtime, req_slot: u8, layer_ord: u8, start: usize, end: usize) !void {
        if (start >= end or api.core_mod.dryOn()) return;
        if (req_slot >= self.max_slots or layer_ord >= self.n_layers) return error.InvalidSlot;
        const layout = self.layoutOf(layer_ord);
        const rps: usize = layout.rows_per_slab;
        const row_bytes: usize = layout.row_bytes;
        const start_page: u32 = @intCast(start / rps);
        const end_page: u32 = @intCast((end - 1) / rps);
        if (end_page >= self.max_pages) return error.PageOutOfRange;

        const ls = self.layerState(req_slot, layer_ord);
        const n_rows = end - start;
        // Fast async GPU zeroing for small in-place clears (`discardHandover` / recovery `primeAt` 1-row clear):
        // avoids stalling GPU + waking the Split-CB worker thread on every `plain` round!
        if (n_rows <= 16 and start_page >= ls.max_sealed_page and (start < ls.used_rows or ls.tails.find(start_page) != null)) {
            const z = if (n_rows == 16)
                try api.retain(self.zero_kv_arr)
            else
                try api.slice(self.zero_kv_arr, &.{ 0, 0 }, &.{ @intCast(n_rows), 256 }, &.{ 1, 1 });
            defer api.free(z);
            return self.appendKv(req_slot, layer_ord, z, z, start);
        }
        // If any existing slab is being partially overwritten on host, sync GPU first so host memset never races GPU writes.
        if (start < ls.used_rows or ls.tails.find(start_page) != null) {
            if (!self.direct_lut_enabled or self.next_seq > self.ev_gpu_step.signaledValue()) {
                try self.flushEpoch();
            } else {
                try api.synchronize(api.stream());
            }
        }

        var pg: u32 = start_page;
        while (pg <= end_page) : (pg += 1) {
            const row0 = @as(usize, pg) * rps;
            const lo = @max(start, row0) - row0;
            const hi = @min(end, row0 + rps) - row0;
            if (Engine.shouldTransition(self)) Engine.transitionDirectToSsd(self);

            var slab_opt: ?SlabId = null;
            var is_new = false;
            if (ls.tails.find(pg)) |idx| {
                slab_opt = ls.tails.frames[idx].slab;
            } else if (self.direct_lut_enabled and pg < self.max_pages and Engine.lutPtr(self, req_slot, layer_ord, pg).* >= 0) {
                slab_opt = @intCast(Engine.lutPtr(self, req_slot, layer_ord, pg).*);
            } else if (pg < ls.max_sealed_page) {
                var tmp = try self.gpa.alloc(u8, self.geometry.page_bytes);
                defer self.gpa.free(tmp);
                const h = try self.manager.hydrateBoundary(req_slot, layer_ord, pg, tmp);
                if (h == .absent) @memset(tmp, 0);
                @memset(tmp[lo * row_bytes .. hi * row_bytes], 0);
                if (!self.manager.flushAll(5000)) return error.IoFailed;
                const slab = try self.manager.allocTail(req_slot, layer_ord, std.math.maxInt(u32));
                errdefer self.manager.releaseTail(slab);
                @memcpy(self.manager.pool.slabBytes(slab), tmp);
                {
                    const io_ = arch_kv.runtimeIo();
                    self.manager.flush_mu.lockUncancelable(io_);
                    defer self.manager.flush_mu.unlock(io_);
                    self.manager.mu.lockUncancelable(io_);
                    defer self.manager.mu.unlock(io_);
                    if (self.manager.slots[req_slot].delta) |d| {
                        try d.lowerBaseLimit(layer_ord, pg);
                    }
                    _ = self.manager.pool.invalidateFromPageLayer(req_slot, self.slot_req_gen[req_slot], layer_ord, pg);
                    self.manager.retagTail(slab, pg);
                }
                self.manager.sealTail(slab);
                continue;
            } else {
                const slab = self.manager.allocTail(req_slot, layer_ord, pg) catch |e| blk: {
                    if (e != error.PoolExhausted) return e;
                    if (self.direct_lut_enabled) Engine.transitionDirectToSsd(self);
                    break :blk try self.manager.allocTail(req_slot, layer_ord, pg);
                };
                slab_opt = slab;
                is_new = true;
            }

            const slab = slab_opt.?;
            const bytes = self.manager.pool.slabBytes(slab);
            if (is_new) {
                errdefer self.manager.releaseTail(slab);
                @memset(bytes, 0);
                if (self.direct_lut_enabled) {
                    if (@as(usize, ls.tails.len) >= max_tail_frames) {
                        Engine.ageDirectTails(ls, pg, @min(@as(usize, self.keep_unsealed_tails), max_tail_frames - 1));
                    }
                    try ls.tails.append(.{ .page_id = pg, .slab = slab, .mode = .pinned_direct });
                    Engine.lutPtr(self, req_slot, layer_ord, pg).* = @intCast(slab);
                    ls.direct_unsealed_hi = @max(ls.direct_unsealed_hi, pg + 1);
                } else if (pg + self.keep_unsealed_tails > end_page) {
                    if (@as(usize, ls.tails.len) >= max_tail_frames) {
                        const old = ls.tails.orderedRemove(0);
                        self.manager.sealTail(old.slab);
                        ls.max_sealed_page = @max(ls.max_sealed_page, old.page_id + 1);
                    }
                    try ls.tails.append(.{ .page_id = pg, .slab = slab, .mode = .sealed_file });
                } else {
                    self.manager.sealTail(slab);
                    ls.max_sealed_page = @max(ls.max_sealed_page, pg + 1);
                }
            } else {
                @memset(bytes[lo * row_bytes .. hi * row_bytes], 0);
            }
            ls.used_rows = @max(ls.used_rows, @min(end, row0 + rps));
        }
        ls.used_rows = @max(ls.used_rows, end);
    }

    // ── Overlapped Attention Preparation & Execution ─────────────────────────────────────────

    pub fn safeSubSpan(self: *const Runtime, layer_ord: u8, end_row: usize, is_prefill: bool) usize {
        if (self.direct_lut_enabled) return if (is_prefill) prefill_max_rows else self.max_window_rows;
        const rps = self.layoutOf(layer_ord).rows_per_slab;
        const total_pages: usize = if (end_row == 0) 1 else (end_row - 1) / rps + 1;
        const k: usize = @max(self.cfg.dsa.topk, 1);
        const cap_rows: usize = if (is_prefill) prefill_max_rows else self.max_window_rows;
        const page_budget: usize = if (is_prefill) self.prefill_page_budget else self.decode_page_budget;
        if (total_pages <= page_budget) return cap_rows;
        const by_pages = @max(page_budget / k, 1);
        return @min(by_pages, cap_rows);
    }

    /// Stage 1 (called BEFORE `projectQkv`): allocates pinned tail slabs for `[p0, p0 + n_rows)`
    /// and, when in Split-CB single-window mode, immediately emits `ev_gpu_step` so the CPU
    /// listener runs `pread` + remap in parallel with `projectQkv` and `writeKvSlab`.
    pub fn prepareAttention(
        self: *Runtime,
        req_slot: u8,
        layer_ord: u8,
        p0: usize,
        n_rows: usize,
        picks: ?Arr,
        is_prefill: bool,
        is_verify: bool,
    ) !PreparedAttn {
        return self.prepareAttentionDeferred(req_slot, layer_ord, p0, n_rows, picks, is_prefill, is_verify, false);
    }

    /// Like `prepareAttention`, but when `defer_unpin == true` (Pass 1/Pass 2 batched attention),
    /// holds the window slot pinned until `releaseBatchWindows` commits a single post-Pass-2 signal.
    pub fn prepareAttentionDeferred(
        self: *Runtime,
        req_slot: u8,
        layer_ord: u8,
        p0: usize,
        n_rows: usize,
        picks: ?Arr,
        is_prefill: bool,
        is_verify: bool,
        defer_unpin: bool,
    ) !PreparedAttn {
        if (req_slot >= self.max_slots or layer_ord >= self.n_layers) return error.InvalidSlot;
        var out: PreparedAttn = .{
            .req_slot = req_slot,
            .layer_ord = layer_ord,
            .p0 = p0,
            .rows = n_rows,
        };
        if (api.core_mod.dryOn()) {
            out.direct = true;
            out.mode = 0;
            out.lut_off = 0;
            out.max_pages = @intCast(self.max_pages);
            return out;
        }

        const prev_used = self.layerState(req_slot, layer_ord).used_rows;
        var need_tail_cleanup = false;
        errdefer if (need_tail_cleanup) {
            self.truncateLayer(req_slot, layer_ord, prev_used) catch {};
        };

        const end_row = p0 + n_rows;
        const rps: usize = self.layoutOf(layer_ord).rows_per_slab;
        const spans_pages = (end_row - 1) / rps - (p0 / rps) + 1;

        if (spans_pages <= max_batch_pages) {
            need_tail_cleanup = true;
            const chunk_rows = try Engine.collectTailPages(
                self,
                req_slot,
                layer_ord,
                p0,
                n_rows,
                &out.phys_pages,
                &out.n_phys_pages,
                &out.transition_after_append,
            );
            if (chunk_rows == n_rows) {
                out.append_single = true;
            }
        }

        // Direct-LUT fast path (zero events, zero CPU wakeups, zero staging!).
        if (out.append_single and self.canDirectLut(req_slot, layer_ord, end_row)) {
            out.direct = true;
            out.mode = 0;
            out.lut_off = @intCast(Engine.lutBase(self, req_slot, layer_ord));
            out.max_pages = @intCast(self.max_pages);
            Engine.recordDirectHit(self, layer_ord);
            need_tail_cleanup = false;
            return out;
        }

        // Split-CB Regime A: `visible <= 2048` (`end_row <= topk`) -> single compact dense LUT job!
        if (out.append_single and end_row <= idx_mod.topk) {
            const res = try self.scheduleResolve(.dense_lut, req_slot, layer_ord, p0, n_rows, null, is_prefill, is_verify, defer_unpin);
            out.resolved_single = true;
            out.mode = 0;
            out.use_win_lut = true;
            out.lut_off = @intCast(res.win_idx * dense_lut_entries);
            out.max_pages = @intCast(dense_lut_entries);
            out.seq = res.seq;
            out.win_slot = res.win_slot;
            need_tail_cleanup = false;
            return out;
        }

        // Split-CB Regime B: `visible > 2048` and fits in one single overlapped window!
        const single_span = self.safeSubSpan(layer_ord, end_row, false);
        if (out.append_single and !is_prefill and n_rows <= single_span and picks != null) {
            const res = try self.scheduleResolve(.packed_phys, req_slot, layer_ord, p0, n_rows, picks.?, false, is_verify, defer_unpin);
            out.resolved_single = true;
            out.mode = 1;
            out.seq = res.seq;
            out.phys_arr = res.phys;
            out.win_slot = res.win_slot;
            need_tail_cleanup = false;
            return out;
        }

        // Split-CB Regime C (wide prefill or multi-window decode): resolved in `finishAttention` after `appendKv`.
        need_tail_cleanup = false;
        return out;
    }

    /// Commits a single post-Pass-2 GPU signal (`unpin_seq`) for all batched windows that were
    /// held pinned with `defer_unpin == true`, preventing group `i+1`'s Pass 1 signal from
    /// retiring group `i`'s slabs before Pass 2 `attentionSlab` runs.
    pub fn releaseBatchWindows(self: *Runtime, preps: []PreparedAttn) void {
        var any = false;
        for (preps) |*p| {
            if (p.win_slot != null) any = true;
        }
        if (!any) return;
        if (api.core_mod.dryOn() or self.poisoned.load(.acquire)) {
            for (preps) |*p| p.win_slot = null;
            return;
        }
        const unpin_seq = self.next_seq + 1;
        {
            const io_ = arch_kv.runtimeIo();
            self.manager.ring.mu.lockUncancelable(io_);
            defer self.manager.ring.mu.unlock(io_);
            for (preps) |*p| {
                if (p.win_slot) |ws| {
                    if (ws.state == .committed and ws.unpin_seq == std.math.maxInt(u64)) {
                        ws.unpin_seq = unpin_seq;
                    }
                    p.win_slot = null;
                }
            }
            if (unpin_seq > self.manager.ring.last_commit_seq) {
                self.manager.ring.last_commit_seq = unpin_seq;
            }
            self.manager.ring.cv.broadcast(io_);
        }
        self.next_seq = unpin_seq;
        self.next_seq_atomic.store(unpin_seq, .release);
        self.q.enqueue(&self.poisoned, .{ .seq = unpin_seq, .drain_only = true }) catch {
            Engine.abortCallback(self, unpin_seq);
            return;
        };
        api.encodeExternalSignal(self.ev_gpu_step, unpin_seq) catch {
            Engine.abortCallback(self, unpin_seq);
        };
    }

    fn launchAttn(
        self: *const Runtime,
        q: Arr,
        lut_arr: Arr,
        ids: ?Arr,
        p0: usize,
        mode: i32,
        lut_off: i32,
        max_pages: i32,
        fp8: bool,
        dst: Arr,
    ) !Arr {
        return attn_mod.attentionSlab(
            q,
            self.slabs.slab_pool_arr,
            lut_arr,
            ids,
            @intCast(p0),
            mode,
            lut_off,
            max_pages,
            @intCast(self.n_slabs),
            fp8,
            dst,
        );
    }

    /// Stage 2 (called AFTER `projectQkv`): writes new K/V rows into pinned slabs, waits for
    /// `ev_cpu_ready` if Split-CB, launches paged attention (single-shot or tiled for wide prefill),
    /// and defers sealing aged pages.
    pub fn finishAttention(
        self: *Runtime,
        prep: *PreparedAttn,
        q: Arr,
        k: Arr,
        v: Arr,
        picks: ?Arr,
        dst: Arr,
        is_prefill: bool,
        is_verify: bool,
    ) !Arr {
        const layout = self.layoutOf(prep.layer_ord);
        if (api.core_mod.dryOn()) {
            return self.launchAttn(q, self.slabs.page_lut_arr, picks, prep.p0, 0, 0, @intCast(self.max_pages), layout.fp8, dst);
        }

        // 1. Write new K/V rows into slabs.
        if (prep.append_single) {
            try attn_mod.writeKvSlab(
                k,
                v,
                self.slabs.slab_pool_arr,
                prep.phys_pages[0..prep.n_phys_pages],
                @intCast(prep.p0),
                @intCast(layout.rows_per_slab),
                @intCast(self.n_slabs),
                layout.fp8,
            );
            Engine.finishAppendTails(self, prep.req_slot, prep.layer_ord, prep.p0 + prep.rows);
            if (prep.transition_after_append) Engine.transitionDirectToSsd(self);
        } else {
            try self.appendKv(prep.req_slot, prep.layer_ord, k, v, prep.p0);
        }

        // 2. Direct-LUT or already-scheduled single-window Split-CB.
        if (prep.direct and self.direct_lut_enabled) {
            return self.launchAttn(q, self.slabs.page_lut_arr, picks, prep.p0, 0, prep.lut_off, prep.max_pages, layout.fp8, dst);
        }
        if (prep.resolved_single) {
            try self.waitReady(prep.seq);
            const lut_arr = if (prep.use_win_lut) self.win_lut_arr else self.slabs.page_lut_arr;
            const id_arr: ?Arr = if (prep.mode == 1) prep.phys_arr else null;
            return self.launchAttn(q, lut_arr, id_arr, prep.p0, prep.mode, prep.lut_off, prep.max_pages, layout.fp8, dst);
        }

        // 3. Re-check Direct-LUT after multi-chunk append (e.g. a 4096-row prefill that stayed RAM-resident).
        const end_row = prep.p0 + prep.rows;
        if (self.canDirectLut(prep.req_slot, prep.layer_ord, end_row)) {
            _ = self.ctr.direct_lut_hits.fetchAdd(1, .acq_rel);
            return self.launchAttn(q, self.slabs.page_lut_arr, picks, prep.p0, 0, @intCast(Engine.lutBase(self, prep.req_slot, prep.layer_ord)), @intCast(self.max_pages), layout.fp8, dst);
        }

        // 4. Split-CB dense (`end_row <= 2048`): one compact dense LUT job covers the entire chunk.
        if (end_row <= idx_mod.topk) {
            const res = try self.scheduleResolve(.dense_lut, prep.req_slot, prep.layer_ord, prep.p0, prep.rows, null, is_prefill, is_verify, false);
            try self.waitReady(res.seq);
            return self.launchAttn(q, self.win_lut_arr, null, prep.p0, 0, @intCast(res.win_idx * dense_lut_entries), @intCast(dense_lut_entries), layout.fp8, dst);
        }

        // 5. Split-CB wide tiled attention (`end_row > 2048`, `picks != null`).
        const picks_arr = picks orelse return error.MissingIndices;
        const q_dims = api.getShape(q);
        const owned_out = dst.ctx == null;
        const out_arr = if (owned_out)
            api.core_mod.handle(try api.core_mod.fresh(.bfloat16, q_dims))
        else
            try api.retain(dst);
        errdefer api.free(out_arr);

        const sub_span = self.safeSubSpan(prep.layer_ord, end_row, is_prefill);
        const kind: ResolveKind = if (is_prefill) .prefill_phys else .packed_phys;
        var a: usize = 0;
        while (a < prep.rows) {
            const b = @min(prep.rows, a + sub_span);
            const t_sub = b - a;
            const q_sub = try api.slice(q, &.{ @intCast(a), 0 }, &.{ @intCast(b), q_dims[1] }, &.{ 1, 1 });
            defer api.free(q_sub);
            const p_sub = try api.slice(picks_arr, &.{ @intCast(a), 0 }, &.{ @intCast(b), idx_mod.topk }, &.{ 1, 1 });
            defer api.free(p_sub);
            const dst_sub = try api.slice(out_arr, &.{ @intCast(a), 0 }, &.{ @intCast(b), q_dims[1] }, &.{ 1, 1 });
            defer api.free(dst_sub);

            const res = try self.scheduleResolve(kind, prep.req_slot, prep.layer_ord, prep.p0 + a, t_sub, p_sub, is_prefill, is_verify and a == 0, false);
            defer api.free(res.phys);
            try self.waitReady(res.seq);
            const y_sub = try self.launchAttn(q_sub, self.slabs.page_lut_arr, res.phys, prep.p0 + a, 1, 0, @intCast(self.max_pages), layout.fp8, dst_sub);
            api.free(y_sub);
            a = b;
        }
        return out_arr;
    }

    // ── Split-CB Resolve Scheduling & Worker Job Body ────────────────────────────────────────

    const ResolveOut = struct {
        seq: u64 = 0,
        win_idx: u32 = 0,
        phys: Arr = api.none,
        win_slot: ?*kv_offload.window.Slot = null,
    };

    /// Acquires the next ring slot not held by a deferred-unpin Pass 1 window (`unpin_seq == maxInt(u64)`),
    /// so a Regime C multi-window resolve in Pass 2 never collides with a sibling Regime A/B group's
    /// pinned window in the same sub-batch.
    fn acquireNonDeferredRingSlot(self: *Runtime) !*kv_offload.window.Slot {
        const ring = &self.manager.ring;
        const io_ = arch_kv.runtimeIo();
        var need_flush = false;
        {
            ring.mu.lockUncancelable(io_);
            defer ring.mu.unlock(io_);
            const start: usize = @intCast(ring.next_window % W_INFLIGHT);
            const s0 = &ring.slots[start];
            if (s0.state == .committed and s0.unpin_seq == std.math.maxInt(u64)) {
                var free_idx: ?usize = null;
                var retired_idx: ?usize = null;
                var flush_idx: ?usize = null;
                const now_gpu = ring.gpu_step.load(.acquire);
                for (1..W_INFLIGHT) |off| {
                    const idx = (start + off) % W_INFLIGHT;
                    const cand = &ring.slots[idx];
                    switch (cand.state) {
                        .free => {
                            free_idx = idx;
                            break;
                        },
                        .committed => {
                            if (cand.unpin_seq == std.math.maxInt(u64)) continue;
                            if (cand.unpin_seq <= now_gpu) {
                                if (retired_idx == null) retired_idx = idx;
                            } else if (flush_idx == null) {
                                flush_idx = idx;
                            }
                        },
                        .encoding => {},
                    }
                }
                if (free_idx) |idx| {
                    ring.next_window = idx;
                } else if (retired_idx) |idx| {
                    ring.next_window = idx;
                } else if (flush_idx) |idx| {
                    ring.next_window = idx;
                    need_flush = true;
                } else {
                    return error.UnpinNotCommitted;
                }
            }
        }
        if (need_flush) {
            try self.flushEpoch();
            ring.mu.lockUncancelable(io_);
            defer ring.mu.unlock(io_);
            const start: usize = @intCast(ring.next_window % W_INFLIGHT);
            if (ring.slots[start].state == .committed and ring.slots[start].unpin_seq == std.math.maxInt(u64)) {
                for (1..W_INFLIGHT) |off| {
                    const idx = (start + off) % W_INFLIGHT;
                    if (ring.slots[idx].state == .free) {
                        ring.next_window = idx;
                        break;
                    }
                }
            }
        }
        return ring.acquire(10_000 * std.time.ns_per_ms);
    }

    fn scheduleResolve(
        self: *Runtime,
        kind: ResolveKind,
        req_slot: u8,
        layer_ord: u8,
        p0: usize,
        rows: usize,
        picks_opt: ?Arr,
        is_prefill: bool,
        is_verify: bool,
        defer_unpin: bool,
    ) !ResolveOut {
        if (self.poisoned.load(.acquire)) return error.Poisoned;
        const topk: usize = idx_mod.topk;
        const elems = rows * topk;
        if (kind == .packed_phys and elems > self.slabs.phys_per_window) return error.TooManyPhys;
        if (kind == .prefill_phys and elems > self.slabs.prefill_phys_cap) return error.TooManyPhys;

        const layout = self.layoutOf(layer_ord);
        const page_count: u32 = @intCast(layout.pagesForRows(p0 + rows));

        const win_slot = if (!defer_unpin)
            try self.acquireNonDeferredRingSlot()
        else
            try self.manager.ring.acquire(10_000 * std.time.ns_per_ms);
        var need_abort = true;
        errdefer if (need_abort) {
            Engine.abortCallback(self, 0);
            api.synchronize(api.stream()) catch {};
        };
        const win_idx = win_slot.index;

        if (kind == .prefill_phys and self.last_prefill_seq != 0) {
            try self.flushEpoch();
            self.last_prefill_seq = 0;
        }

        var job: QueuedJob = .{
            .kind = kind,
            .req_slot = req_slot,
            .layer_ord = layer_ord,
            .p0 = @intCast(p0),
            .rows = @intCast(rows),
            .page_count = page_count,
            .is_prefill = is_prefill,
            .is_verify = is_verify,
        };
        var out: ResolveOut = .{ .win_idx = win_idx };
        errdefer api.free(out.phys);

        if (kind != .dense_lut) {
            const picks = picks_opt orelse return error.MissingIndices;
            const shape = [_]c_int{ @intCast(rows), @intCast(topk) };
            const staged = try self.slabs.stageTopkAndWrapPhys(kind == .prefill_phys, win_idx, &shape, picks);
            job.topk_ptr = staged.topk_ptr;
            out.phys = staged.phys;
        }

        const seq = self.next_seq + 1;
        const unpin_seq: u64 = if (defer_unpin) std.math.maxInt(u64) else seq + 1;
        try self.manager.ring.commit(win_slot, seq, unpin_seq);
        self.next_seq = seq;
        self.next_seq_atomic.store(seq, .release);
        job.seq = seq;
        job.win_idx = win_idx;
        job.win_slot = win_slot;
        out.seq = seq;
        if (defer_unpin) out.win_slot = win_slot;
        if (kind == .prefill_phys) self.last_prefill_seq = seq;

        try self.q.enqueue(&self.poisoned, job);
        try api.encodeExternalSignal(self.ev_gpu_step, seq);
        need_abort = false;
        return out;
    }

    pub fn resolveJob(self: *Runtime, job: QueuedJob) !kv_offload.FetchResult {
        const layout = self.layoutOf(job.layer_ord);
        const rps: u32 = layout.rows_per_slab;

        // Regime A: dense LUT (`visible <= 2048`): fetch `0 .. page_count - 1` into `win_lut_ext[win_idx]`.
        if (job.kind == .dense_lut) {
            const np: usize = @min(@as(usize, job.page_count), dense_lut_entries);
            for (0..np) |p| self.upage_list[p] = @intCast(p);
            var fres: kv_offload.FetchResult = .{};
            if (np > 0) {
                fres = if (job.is_prefill)
                    try self.manager.fetchPrefill(job.req_slot, job.layer_ord, self.upage_list[0..np], self.upage_phys[0..np], job.win_slot)
                else
                    try self.manager.fetch(job.req_slot, job.layer_ord, self.upage_list[0..np], self.upage_phys[0..np], job.win_slot);
            }
            const lut_all: [*]i32 = @ptrCast(@alignCast(self.win_lut_ext.ptr));
            const dst = lut_all + @as(usize, job.win_idx) * dense_lut_entries;
            for (0..np) |p| dst[p] = @intCast(self.upage_phys[p]);
            if (np < dense_lut_entries) @memset(dst[np..dense_lut_entries], -1);
            return fres;
        }

        // Regime B & C: `packed_phys` / `prefill_phys` (`visible > 2048`).
        const topk: usize = idx_mod.topk;
        const n_rows: usize = job.rows;
        const topk_src: [*]const i32 = @ptrFromInt(job.topk_ptr);
        const sentinel = std.math.maxInt(u32);
        const epoch = self.dedup.nextEpoch();
        var n_pages: u32 = 0;
        var committed_pages: usize = 0;

        for (0..n_rows) |r| {
            const row_visible: u32 = job.p0 + @as(u32, @intCast(r)) + 1;
            const row_off = r * topk;
            const is_dense_row = row_visible <= topk;
            const count: usize = if (is_dense_row) row_visible else topk;
            for (0..count) |c| {
                const raw_id: i32 = if (is_dense_row) @intCast(c) else topk_src[row_off + c];
                if (raw_id < 0 or @as(u32, @intCast(raw_id)) >= row_visible) {
                    self.dedup_remap[row_off + c] = sentinel;
                    continue;
                }
                const pg: u32 = @as(u32, @intCast(raw_id)) / rps;
                const res = try self.dedup.intern(epoch, pg, &n_pages, self.upage_list.len);
                if (res.inserted) self.upage_list[res.idx] = pg;
                self.dedup_remap[row_off + c] = res.idx;
            }
            if (count < topk) @memset(self.dedup_remap[row_off + count .. row_off + topk], sentinel);
            if (r == 0) committed_pages = n_pages;
        }

        var fres: kv_offload.FetchResult = .{};
        if (n_pages > 0) {
            if (job.is_prefill) {
                fres = try self.manager.fetchPrefill(job.req_slot, job.layer_ord, self.upage_list[0..n_pages], self.upage_phys[0..n_pages], job.win_slot);
            } else if (job.is_verify and n_rows > 1) {
                fres = try self.manager.fetchSpeculative(job.req_slot, job.layer_ord, self.upage_list[0..n_pages], committed_pages, self.upage_phys[0..n_pages], job.win_slot);
            } else {
                fres = try self.manager.fetch(job.req_slot, job.layer_ord, self.upage_list[0..n_pages], self.upage_phys[0..n_pages], job.win_slot);
            }
        }

        const phys_dst: [*]i32 = blk: {
            if (job.kind == .prefill_phys) {
                break :blk @as([*]i32, @ptrCast(@alignCast(self.slabs.prefill_phys_ext.ptr)));
            }
            const all: [*]i32 = @ptrCast(@alignCast(self.slabs.phys_ext.ptr));
            break :blk all + @as(usize, job.win_idx) * @as(usize, self.slabs.phys_per_window);
        };
        for (0..n_rows) |r| {
            const row_visible: u32 = job.p0 + @as(u32, @intCast(r)) + 1;
            const row_off = r * topk;
            const is_dense_row = row_visible <= topk;
            const count: usize = if (is_dense_row) row_visible else topk;
            for (0..count) |c| {
                const u = self.dedup_remap[row_off + c];
                if (u == sentinel) {
                    phys_dst[row_off + c] = -1;
                    continue;
                }
                const row_id: u32 = if (is_dense_row) @intCast(c) else @intCast(topk_src[row_off + c]);
                const sub_row: u32 = row_id % rps;
                phys_dst[row_off + c] = SlabLayout.packPhysRow(self.upage_phys[u], sub_row);
            }
            if (count < topk) @memset(phys_dst[row_off + count .. row_off + topk], -1);
        }

        if (!job.is_prefill) {
            const ls = self.layerState(job.req_slot, job.layer_ord);
            const save_n: u32 = @min(n_pages, self.prev_cap);
            if (save_n > 0) @memcpy(ls.prev_pages[0..save_n], self.upage_list[0..save_n]);
            ls.prev_pages_len = save_n;
        }
        return fres;
    }

    // ── Truncation, Warm-Up & Host Row I/O ───────────────────────────────────────────────────

    /// Rolls back all trunk DSA layers to `trunk_pos` and optional MTP layer to `mtp_pos`.
    pub fn truncateSlot(self: *Runtime, req_slot: u8, trunk_pos: usize, mtp_pos: usize) !void {
        if (api.core_mod.dryOn()) return;
        if (req_slot >= self.max_slots or self.slot_free[req_slot]) return;
        for (0..self.n_trunk) |i| {
            try self.truncateLayer(req_slot, @intCast(i), trunk_pos);
        }
        if (self.mtp_enabled) {
            try self.truncateLayer(req_slot, @intCast(self.n_trunk), mtp_pos);
        }
    }

    /// Promotes the resident tail pages of each offloaded layer to the LRU head after a long prefill.
    pub fn warmPrefillTail(self: *Runtime, req_slot: u8, trunk_pos: usize, mtp_pos: usize) void {
        var rows: [max_dsa_layers]usize = @splat(0);
        for (0..@as(usize, self.n_layers)) |k| {
            rows[k] = if (k < self.n_trunk) trunk_pos else mtp_pos;
        }
        Engine.warmPrefillTail(self, req_slot, rows[0..self.n_layers]);
    }

    pub fn readRowsHost(self: *Runtime, req_slot: u8, layer_ord: u8, n_rows: usize, dst: []u8) !void {
        if (n_rows == 0) return;
        if (api.core_mod.dryOn()) {
            @memset(dst, 0);
            return;
        }
        if (req_slot >= self.max_slots or layer_ord >= self.n_layers) return error.InvalidSlot;
        const row_bytes: usize = self.layoutOf(layer_ord).row_bytes;
        if (dst.len < n_rows * row_bytes) return error.TensorShape;
        const Ctx = struct { dst: []u8, row_bytes: usize };
        try Engine.readPagesHost(self, req_slot, layer_ord, n_rows, Ctx{ .dst = dst, .row_bytes = row_bytes }, struct {
            fn copy(ctx: Ctx, src: []const u8, row0: usize, rows_here: usize) void {
                @memcpy(ctx.dst[row0 * ctx.row_bytes ..][0 .. rows_here * ctx.row_bytes], src[0 .. rows_here * ctx.row_bytes]);
            }
        }.copy);
    }

    pub fn writeRowsHost(self: *Runtime, req_slot: u8, layer_ord: u8, n_rows: usize, src: []const u8) !void {
        if (api.core_mod.dryOn()) return;
        if (req_slot >= self.max_slots or layer_ord >= self.n_layers) return error.InvalidSlot;
        const row_bytes: usize = self.layoutOf(layer_ord).row_bytes;
        if (n_rows > 0 and src.len < n_rows * row_bytes) return error.TensorShape;
        const Ctx = struct { src: []const u8, row_bytes: usize };
        try Engine.writePagesHost(self, req_slot, layer_ord, n_rows, Ctx{ .src = src, .row_bytes = row_bytes }, struct {
            fn copy(ctx: Ctx, dst_bytes: []u8, row0: usize, rows_here: usize) void {
                @memcpy(dst_bytes[0 .. rows_here * ctx.row_bytes], ctx.src[row0 * ctx.row_bytes ..][0 .. rows_here * ctx.row_bytes]);
            }
        }.copy);
    }

    // ── Warm & Stats ─────────────────────────────────────────────────────────────────────────

    pub fn warmKernels(self: *const Runtime, s: api.Stream) !void {
        var has_fp8 = false;
        var has_bf16 = false;
        for (0..@as(usize, self.n_layers)) |i| {
            if (self.layer_fp8[i]) has_fp8 = true else has_bf16 = true;
        }
        try attn_mod.warmSlabPipelines(s, self.cfg.n_heads, has_fp8, has_bf16);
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
            .tail_warmups = self.ctr.tail_warmups.load(.acquire),
        };
    }
};

comptime {
    std.debug.assert(@sizeOf(Runtime) > 0);
}
