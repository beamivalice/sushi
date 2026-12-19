//! Mistral 5 SSD KV-offload runtime bridging Cooler's dual-path `MTLSharedEvent` sync
//! (`src/tensor/api.zig`) with the engine-neutral `kv_offload.Manager` (`src/kv_offload/mod.zig`).
//!
//! Strictly MLX-free (`cooler-no-mlx-import` compliant):
//! - Owns one contiguous `MTLStorageModeShared` 16 KiB `slab_pool` (`api.ExternalSlab`, wired-pinned,
//!   tracked in `kv_offload/types.slab_bytes`) supporting both FP8 (`528 B/tok`, 31 rows/slab) and
//!   BF16 (`1024 B/tok`, 16 rows/slab) layers simultaneously in the same pool and `.kvp` store.
//! - Keeps 32 GDP layers and tiny FP8 DSA index keys (`132 B/tok`) resident; offloads ONLY DSA KV
//!   (trunk layers + optional MTP layer).
//! - Two seamless read paths at runtime:
//!   1. **Direct-LUT (zero-event):** while pages fit in the RAM slab pool, appended pages stay pinned
//!      in `page_lut[slot, layer, page] = slab_id` and paged Metal kernels read them with zero events,
//!      zero staging copies, and zero SSD I/O.
//!   2. **Split-CB SSD:** once pool headroom tightens, `transitionDirectToSsd` drains GPU, seals pages
//!      beyond `keep_unsealed_tails`, and overlaps CPU `pread` + remap behind `projectQkv` + `writeKvSlab`
//!      via `ev_gpu_step` / `ev_cpu_ready`, `W_INFLIGHT = 32` ring, `SharedEventListener` hybrid 50us
//!      spin+sleep, `ExternalEventAbort` watchdog protection, and `ssd_io_governor` coordination for
//!      PAIR1/MXFP4 expert streaming.
//! - Honors `plan.Mode.dry` (`api.core_mod.dryOn()`) as strict no-ops.
const std = @import("std");
const api = @import("../tensor/api.zig");
const kv_offload = @import("../kv_offload/mod.zig");
const governor_mod = @import("../ssd_io_governor.zig");
const timeline = @import("../timeline_trace.zig");
const io_util = @import("../io_util.zig");
const cfg_mod = @import("mistral5_config.zig");
const slab_layout = @import("mistral5_slab_layout.zig");
const attn_mod = @import("mistral5_attn.zig");
const idx_mod = @import("mistral5_index.zig");

pub const SlabLayout = slab_layout.SlabLayout;
const Arr = api.Arr;
const SlabId = kv_offload.SlabId;
pub const W_INFLIGHT = kv_offload.window.W_INFLIGHT;

pub const max_slots_cap: usize = 64;
pub const max_dsa_layers: usize = 33; // max_dsa (32) + 1 MTP
pub const max_tail_frames: usize = 128;
pub const max_batch_pages: usize = 128;
pub const default_keep_unsealed_tails: u8 = 2;
/// Single-window decode/verify row ceiling (covers T=1 decode and T=2..8 MTP verify).
pub const default_max_window_rows: u32 = 16;
/// Wide Split-CB prefill tile row ceiling (64 * 2048 * 4 B = 512 KiB staging; full GPU saturation).
pub const prefill_max_rows: u32 = 64;
/// Compact LUT entries for `visible <= 2048` in Split-CB mode (`ceil(2048 / 16) = 128`).
pub const dense_lut_entries: u32 = 128;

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
        if (self.len >= max_tail_frames) return error.Mistral5TailOverflow;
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

pub const KvpPinGuard = struct {
    ctx: ?*anyopaque,
    entry_id: u64,
    unpin_fn: *const fn (?*anyopaque, u64) void,
};

pub const LayerState = struct {
    used_rows: usize = 0,
    direct_unsealed_hi: u32 = 0,
    max_sealed_page: u32 = 0,
    active: bool = false,
    tails: TailTracker = .{},
    prev_pages: []u32 = &.{},
    prev_pages_len: u32 = 0,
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

const DeferredSeal = struct {
    slab: SlabId = kv_offload.types.invalid_slab,
    ready_seq: u64 = 0,
    req_slot: u8 = 0,
    layer_ord: u8 = 0,
    page_id: u32 = 0,
};

const job_queue_cap: usize = W_INFLIGHT * 2;
const max_deferred_seals: usize = 256;

fn directLutEnvOff() bool {
    const v = std.c.getenv("SUSHI_KV_OFFLOAD_DIRECT_LUT") orelse return false;
    return v[0] == '0' and v[1] == 0;
}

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

    /// Single contiguous GPU-visible `MTLStorageModeShared` 16 KiB slab pool (`.arena` set).
    slab_pool_ext: *api.ExternalSlab,
    slab_pool_arr: Arr,
    /// GPU-visible direct-LUT page table `int32[max_slots * n_layers * max_pages]`, `-1` absent.
    page_lut_ext: *api.ExternalSlab,
    page_lut_arr: Arr,
    /// Compact Split-CB dense LUT (`W_INFLIGHT * 128` ints = 16 KiB) for `visible <= 2048`.
    win_lut_ext: *api.ExternalSlab,
    win_lut_arr: Arr,
    /// Persistent zeroed `[16, 256]` bf16 slab for zero-sync GPU `clearRows` on small ranges (`discardHandover`).
    zero_kv_ext: *api.ExternalSlab,
    zero_kv_arr: Arr,
    /// Per-window remapped `phys_row[w]` indirection (`W_INFLIGHT * max_window_rows * 2048` ints).
    phys_ext: *api.ExternalSlab,
    phys_per_window: u32,
    /// Persistent `.mapped` GPU->CPU staging ring for `picks` (`W_INFLIGHT * max_window_rows * 2048`).
    topk_stage_ext: *api.ExternalSlab,
    /// Dedicated single-slot wide prefill staging & phys buffers (`prefill_max_rows * 2048` = 512 KiB each).
    prefill_phys_ext: *api.ExternalSlab,
    prefill_topk_stage_ext: *api.ExternalSlab,
    prefill_phys_cap: u32,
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

    last_prefill_seq: u64 = 0,

    /// Worker-exclusive dedup scratch (zero heap allocations after `create`).
    upage_list: []u32,
    upage_phys: []SlabId,
    dedup_remap: []u32,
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
    tail_warmups: std.atomic.Value(u64) = .init(0),
    tl_signal_ts: [64]std.atomic.Value(u64) = @splat(.init(0)),
    tl_signal_seq: [64]std.atomic.Value(u64) = @splat(.init(0)),
    tl_signal_layer: [64]std.atomic.Value(i32) = @splat(.init(-1)),

    worker: ?std.Thread = null,

    fn io() std.Io {
        return std.Io.Threaded.global_single_threaded.io();
    }

    pub fn layoutOf(self: *const Runtime, layer_ord: u8) SlabLayout {
        return SlabLayout.init(self.layer_fp8[layer_ord]);
    }

    fn activeSlotCount(self: *const Runtime) u32 {
        var n: u32 = 0;
        for (self.slot_free[0..self.max_slots]) |free| {
            if (!free) n += 1;
        }
        return @max(n, 1);
    }

    fn lutBase(self: *const Runtime, req_slot: u8, layer_ord: u8) usize {
        return ((@as(usize, req_slot) * @as(usize, self.n_layers)) + layer_ord) * @as(usize, self.max_pages);
    }

    fn lutPtr(self: *Runtime, req_slot: u8, layer_ord: u8, page: u32) *i32 {
        const all: [*]i32 = @ptrCast(@alignCast(self.page_lut_ext.ptr));
        return &all[self.lutBase(req_slot, layer_ord) + page];
    }

    pub fn layerState(self: *Runtime, req_slot: u8, layer_ord: u8) *LayerState {
        return &self.layers[@as(usize, req_slot) * @as(usize, self.n_layers) + layer_ord];
    }

    fn layerStateConst(self: *const Runtime, req_slot: u8, layer_ord: u8) *const LayerState {
        return &self.layers[@as(usize, req_slot) * @as(usize, self.n_layers) + layer_ord];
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

        const pool_bytes: usize = @as(usize, opts.n_slabs) * @as(usize, opts.geometry.page_bytes);
        const slab_pool_ext = try api.allocExternalSlab(pool_bytes);
        errdefer api.freeExternalSlab(slab_pool_ext);
        const slab_pool_arr = try api.wrapExternalSlab(
            slab_pool_ext,
            0,
            &.{ @intCast(opts.n_slabs), @intCast(opts.geometry.page_bytes) },
            .uint8,
        );
        errdefer api.free(slab_pool_arr);

        const lut_elems: usize = @as(usize, opts.max_slots) * @as(usize, n_layers) * @as(usize, opts.max_pages);
        const lut_bytes: usize = @max(lut_elems * @sizeOf(i32), 4096);
        const page_lut_ext = try api.allocExternalSlab(lut_bytes);
        errdefer api.freeExternalSlab(page_lut_ext);
        @memset(page_lut_ext.bytes(), 0xFF);
        const page_lut_arr = try api.wrapExternalSlab(page_lut_ext, 0, &.{@intCast(lut_elems)}, .int32);
        errdefer api.free(page_lut_arr);

        const win_lut_elems: usize = W_INFLIGHT * dense_lut_entries;
        const win_lut_bytes: usize = @max(win_lut_elems * @sizeOf(i32), 4096);
        const win_lut_ext = try api.allocExternalSlab(win_lut_bytes);
        errdefer api.freeExternalSlab(win_lut_ext);
        @memset(win_lut_ext.bytes(), 0xFF);
        const win_lut_arr = try api.wrapExternalSlab(win_lut_ext, 0, &.{@intCast(win_lut_elems)}, .int32);
        errdefer api.free(win_lut_arr);

        const zero_kv_ext = try api.allocExternalSlab(16 * 256 * @sizeOf(u16));
        errdefer api.freeExternalSlab(zero_kv_ext);
        @memset(zero_kv_ext.bytes(), 0);
        const zero_kv_arr = try api.wrapExternalSlab(zero_kv_ext, 0, &.{ 16, 256 }, .bfloat16);
        errdefer api.free(zero_kv_arr);

        const phys_bytes: usize = @max(@as(usize, W_INFLIGHT) * @as(usize, phys_per_window) * @sizeOf(i32), 4096);
        const phys_ext = try api.allocExternalSlab(phys_bytes);
        errdefer api.freeExternalSlab(phys_ext);
        @memset(phys_ext.bytes(), 0xFF);

        const topk_stage_ext = try api.allocExternalSlab(phys_bytes);
        errdefer api.freeExternalSlab(topk_stage_ext);
        @memset(topk_stage_ext.bytes(), 0xFF);

        const prefill_bytes: usize = @max(@as(usize, prefill_phys_cap) * @sizeOf(i32), 4096);
        const prefill_phys_ext = try api.allocExternalSlab(prefill_bytes);
        errdefer api.freeExternalSlab(prefill_phys_ext);
        @memset(prefill_phys_ext.bytes(), 0xFF);

        const prefill_topk_stage_ext = try api.allocExternalSlab(prefill_bytes);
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

        const prev_cap: u32 = @max(opts.geometry.max_unique_pages_per_window, topk);
        const n_pairs: usize = @as(usize, opts.max_slots) * @as(usize, n_layers);
        const layers = try gpa.alloc(LayerState, n_pairs);
        errdefer gpa.free(layers);
        for (layers) |*ls| ls.* = .{};
        errdefer for (layers) |*ls| if (ls.prev_pages.len != 0) gpa.free(ls.prev_pages);
        for (layers) |*ls| {
            ls.prev_pages = try gpa.alloc(u32, prev_cap);
            @memset(ls.prev_pages, 0);
        }

        const upage_list = try gpa.alloc(u32, manager_max_fetch);
        errdefer gpa.free(upage_list);
        const upage_phys = try gpa.alloc(SlabId, manager_max_fetch);
        errdefer gpa.free(upage_phys);
        const dedup_remap = try gpa.alloc(u32, max_elems);
        errdefer gpa.free(dedup_remap);
        var ht_cap: usize = 64;
        while (ht_cap < @as(usize, manager_max_fetch) * 2) ht_cap *= 2;
        const dedup_ht_keys = try gpa.alloc(u32, ht_cap);
        errdefer gpa.free(dedup_ht_keys);
        const dedup_ht_vals = try gpa.alloc(u32, ht_cap);
        errdefer gpa.free(dedup_ht_vals);
        const dedup_ht_gen = try gpa.alloc(u32, ht_cap);
        errdefer gpa.free(dedup_ht_gen);
        @memset(dedup_ht_gen, 0);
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
            .slab_pool_ext = slab_pool_ext,
            .slab_pool_arr = slab_pool_arr,
            .page_lut_ext = page_lut_ext,
            .page_lut_arr = page_lut_arr,
            .win_lut_ext = win_lut_ext,
            .win_lut_arr = win_lut_arr,
            .zero_kv_ext = zero_kv_ext,
            .zero_kv_arr = zero_kv_arr,
            .phys_ext = phys_ext,
            .phys_per_window = phys_per_window,
            .topk_stage_ext = topk_stage_ext,
            .prefill_phys_ext = prefill_phys_ext,
            .prefill_topk_stage_ext = prefill_topk_stage_ext,
            .prefill_phys_cap = prefill_phys_cap,
            .prefill_page_budget = prefill_page_budget,
            .decode_page_budget = decode_page_budget,
            .manager = manager,
            .ev_gpu_step = ev_gpu_step,
            .ev_cpu_ready = ev_cpu_ready,
            .listener = listener,
            .layers = layers,
            .direct_lut_enabled = opts.allow_direct_lut and !directLutEnvOff(),
            .allow_direct_lut = opts.allow_direct_lut,
            .upage_list = upage_list,
            .upage_phys = upage_phys,
            .dedup_remap = dedup_remap,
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

    pub fn destroy(self: *Runtime) void {
        const gpa = self.gpa;
        self.deinit();
        gpa.destroy(self);
    }

    fn deinit(self: *Runtime) void {
        api.synchronize(api.stream()) catch {};
        if (self.register_cooler_hooks) self.cooler_hook.unregister();
        self.stopWorker();
        self.manager.destroy();
        for (0..self.max_slots) |slot| self.setKvpPin(@intCast(slot), null);
        self.listener.deinit();
        self.ev_cpu_ready.release();
        self.ev_gpu_step.release();
        api.free(self.slab_pool_arr);
        api.free(self.page_lut_arr);
        api.free(self.win_lut_arr);
        api.free(self.zero_kv_arr);
        api.freeExternalSlabNoSync(self.zero_kv_ext);
        api.freeExternalSlabNoSync(self.prefill_topk_stage_ext);
        api.freeExternalSlabNoSync(self.prefill_phys_ext);
        api.freeExternalSlabNoSync(self.topk_stage_ext);
        api.freeExternalSlabNoSync(self.phys_ext);
        api.freeExternalSlabNoSync(self.win_lut_ext);
        api.freeExternalSlabNoSync(self.page_lut_ext);
        api.freeExternalSlabNoSync(self.slab_pool_ext);
        api.synchronize(api.stream()) catch {};
        const gpa = self.gpa;
        for (self.layers) |*ls| if (ls.prev_pages.len != 0) gpa.free(ls.prev_pages);
        gpa.free(self.layers);
        gpa.free(self.upage_list);
        gpa.free(self.upage_phys);
        gpa.free(self.dedup_remap);
        gpa.free(self.dedup_ht_keys);
        gpa.free(self.dedup_ht_vals);
        gpa.free(self.dedup_ht_gen);
        gpa.free(self.predict_scratch);
        self.* = undefined;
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

    pub fn setKvpPin(self: *Runtime, slot: u8, pin: ?KvpPinGuard) void {
        const previous = self.kvp_pins[slot];
        self.kvp_pins[slot] = pin;
        if (previous) |old| old.unpin_fn(old.ctx, old.entry_id);
    }

    // ── Cooler ExternalEventAbort & Concurrency Gate ─────────────────────────────────────────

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
        for (0..@as(usize, self.max_slots)) |slot| self.flushDeferredSealsForSlot(@intCast(slot), null, true);
        self.manager.abort();
        self.last_prefill_seq = 0;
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

    pub fn canAccommodateConcurrency(self: *const Runtime, new_conc: u32) bool {
        if (new_conc == 0 or new_conc > max_slots_cap or new_conc > self.max_slots) return false;
        return @as(u64, self.n_slabs) >= self.geometry.requiredSlabs(new_conc, self.lru_headroom_slabs);
    }

    pub fn maxAdmittedConcurrency(self: *const Runtime) u32 {
        var admitted: u32 = 0;
        var c: u32 = 1;
        while (c <= self.max_slots) : (c += 1) {
            if (!self.canAccommodateConcurrency(c)) break;
            admitted = c;
        }
        return admitted;
    }

    // ── Slot Lifecycle ───────────────────────────────────────────────────────────────────────

    pub fn allocSlot(self: *Runtime) !u8 {
        for (0..@as(usize, self.max_slots)) |i| {
            if (self.slot_free[i]) {
                self.slot_free[i] = false;
                const slot: u8 = @intCast(i);
                const gen = self.next_req_gen;
                self.next_req_gen +%= 1;
                if (self.next_req_gen == 0) self.next_req_gen = 1;
                self.slot_req_gen[i] = gen;
                self.manager.beginRequest(slot, gen, null) catch |e| {
                    self.slot_free[i] = true;
                    return e;
                };
                for (0..@as(usize, self.n_layers)) |k| {
                    const ls = self.layerState(slot, @intCast(k));
                    ls.used_rows = 0;
                    ls.direct_unsealed_hi = 0;
                    ls.max_sealed_page = 0;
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
        if (req_slot >= self.max_slots or self.slot_free[req_slot]) return;
        self.flushEpoch() catch {};
        self.flushDeferredSealsForSlot(req_slot, null, true);
        for (0..@as(usize, self.n_layers)) |k| {
            const ord: u8 = @intCast(k);
            self.releaseDirectUnsealedPages(req_slot, ord, 0, false);
            const ls = self.layerState(req_slot, ord);
            for (ls.tails.frames[0..ls.tails.len]) |f| self.manager.releaseTail(f.slab);
            ls.tails = .{};
            ls.used_rows = 0;
            ls.direct_unsealed_hi = 0;
            ls.max_sealed_page = 0;
            ls.active = false;
            ls.prev_pages_len = 0;
            const lut = self.lutBase(req_slot, ord);
            const all: [*]i32 = @ptrCast(@alignCast(self.page_lut_ext.ptr));
            @memset(all[lut..][0..self.max_pages], -1);
        }
        _ = self.manager.endRequest(req_slot, null) catch {};
        self.setKvpPin(req_slot, null);
        self.slot_free[req_slot] = true;
    }

    pub fn resetSlot(self: *Runtime, req_slot: u8) !void {
        if (api.core_mod.dryOn()) return;
        if (req_slot >= self.max_slots) return error.InvalidSlot;
        if (self.slot_free[req_slot]) return;
        self.flushEpoch() catch {};
        self.flushDeferredSealsForSlot(req_slot, null, true);
        for (0..@as(usize, self.n_layers)) |k| {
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
            ls.max_sealed_page = 0;
            ls.prev_pages_len = 0;
        }
        self.setKvpPin(req_slot, null);
    }

    pub fn resetAllSlots(self: *Runtime) void {
        for (0..@as(usize, self.max_slots)) |i| {
            if (!self.slot_free[i]) self.resetSlot(@intCast(i)) catch {};
        }
    }

    // ── Direct-LUT Helpers & Transition ──────────────────────────────────────────────────────

    fn releaseDirectUnsealedPages(self: *Runtime, req_slot: u8, layer_ord: u8, from_page: u32, commit_seal: bool) void {
        const ls = self.layerState(req_slot, layer_ord);
        const lut_base = self.lutBase(req_slot, layer_ord);
        const all_lut: [*]i32 = @ptrCast(@alignCast(self.page_lut_ext.ptr));
        const hi: usize = @min(@as(usize, ls.direct_unsealed_hi), @as(usize, self.max_pages));
        if (@as(usize, from_page) < hi) {
            var pg: usize = from_page;
            while (pg < hi) : (pg += 1) {
                const raw_id = all_lut[lut_base + pg];
                if (raw_id >= 0 and ls.tails.find(@intCast(pg)) == null) {
                    if (commit_seal) {
                        self.manager.sealTail(@intCast(raw_id));
                        ls.max_sealed_page = @max(ls.max_sealed_page, @as(u32, @intCast(pg + 1)));
                    } else {
                        self.manager.releaseTail(@intCast(raw_id));
                    }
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

    fn minHeadroom(self: *const Runtime) u32 {
        return @max(self.lru_headroom_slabs, 4) + @as(u32, self.n_layers) * @as(u32, self.max_slots);
    }

    fn shouldTransition(self: *Runtime) bool {
        if (!self.direct_lut_enabled) return false;
        if (self.manager.stats().evictions > 0) return true;
        return self.manager.stats().free_slabs <= self.minHeadroom();
    }

    fn sealOldestFullTail(self: *Runtime, ls: *LayerState, full_pages: u32) bool {
        var i: usize = 0;
        while (i < ls.tails.len) : (i += 1) {
            if (ls.tails.frames[i].page_id < full_pages) {
                const removed = ls.tails.orderedRemove(i);
                self.manager.sealTail(removed.slab);
                ls.max_sealed_page = @max(ls.max_sealed_page, removed.page_id + 1);
                return true;
            }
        }
        return false;
    }

    pub fn transitionDirectToSsd(self: *Runtime) void {
        if (!self.direct_lut_enabled) return;
        self.flushEpoch() catch {};
        self.flushAllDeferredSeals();
        const keep: u32 = self.keep_unsealed_tails;
        for (0..@as(usize, self.max_slots)) |slot| {
            const slot_u8: u8 = @intCast(slot);
            for (0..@as(usize, self.n_layers)) |k| {
                const ord: u8 = @intCast(k);
                const ls = self.layerState(slot_u8, ord);
                const lut = self.lutBase(slot_u8, ord);
                const all_lut: [*]i32 = @ptrCast(@alignCast(self.page_lut_ext.ptr));
                if (self.slot_free[slot] or (ls.direct_unsealed_hi == 0 and ls.tails.len == 0)) {
                    @memset(all_lut[lut..][0..self.max_pages], -1);
                    ls.direct_unsealed_hi = 0;
                    continue;
                }
                const orig_hi = ls.direct_unsealed_hi;
                const rps: usize = self.layoutOf(ord).rows_per_slab;
                const full_pages: u32 = @intCast(ls.used_rows / rps);
                const hi: usize = @min(@as(usize, orig_hi), @as(usize, self.max_pages));
                var pg: usize = 0;
                while (pg < hi) : (pg += 1) {
                    const raw_id = all_lut[lut + pg];
                    if (raw_id >= 0 and ls.tails.find(@intCast(pg)) == null) {
                        if (pg < full_pages) {
                            self.manager.sealTail(@intCast(raw_id));
                            ls.max_sealed_page = @max(ls.max_sealed_page, @as(u32, @intCast(pg + 1)));
                        } else if (ls.used_rows > 0 and pg == (ls.used_rows - 1) / rps) {
                            if (@as(usize, ls.tails.len) >= max_tail_frames) {
                                _ = self.sealOldestFullTail(ls, full_pages);
                            }
                            // Keep partial boundary page unsealed in `ls.tails` so future appends do not split it.
                            ls.tails.append(.{ .page_id = @intCast(pg), .slab = @intCast(raw_id), .mode = .sealed_file }) catch {
                                self.manager.sealTail(@intCast(raw_id));
                                ls.max_sealed_page = @max(ls.max_sealed_page, @as(u32, @intCast(pg + 1)));
                            };
                        } else if (@as(u64, pg) * rps >= ls.used_rows) {
                            // Never seal an unwritten slab pre-allocated before `writeKvSlab` ran.
                            self.manager.releaseTail(@intCast(raw_id));
                        } else {
                            self.manager.sealTail(@intCast(raw_id));
                            ls.max_sealed_page = @max(ls.max_sealed_page, @as(u32, @intCast(pg + 1)));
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
                        ls.max_sealed_page = @max(ls.max_sealed_page, removed.page_id + 1);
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

    pub fn canDirectLut(self: *const Runtime, req_slot: u8, layer_ord: u8, end_row: usize) bool {
        if (!self.direct_lut_enabled) return false;
        if (req_slot >= self.max_slots or layer_ord >= self.n_layers) return false;
        const layout = self.layoutOf(layer_ord);
        const pages = layout.pagesForRows(end_row);
        if (end_row == 0 or pages > self.max_pages) return false;
        const ls = self.layerStateConst(req_slot, layer_ord);
        return @as(u64, ls.direct_unsealed_hi) >= pages;
    }

    // ── Deferred Seals ───────────────────────────────────────────────────────────────────────

    fn deferSeal(self: *Runtime, req_slot: u8, layer_ord: u8, page_id: u32, slab: SlabId, ready_seq: u64) void {
        const ls = self.layerState(req_slot, layer_ord);
        ls.max_sealed_page = @max(ls.max_sealed_page, page_id + 1);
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
                .layer_ord = layer_ord,
                .page_id = page_id,
            };
            self.deferred_seals_n += 1;
            self.deferred_seals_count.store(self.deferred_seals_n, .release);
            self.seal_mu.unlock(io_);
            return;
        }
        self.seal_mu.unlock(io_);
        self.drainReadyDeferredSeals(self.ev_gpu_step.signaledValue());
        self.seal_mu.lockUncancelable(io_);
        if (self.deferred_seals_n < max_deferred_seals) {
            self.deferred_seals[self.deferred_seals_n] = .{
                .slab = slab,
                .ready_seq = ready_seq,
                .req_slot = req_slot,
                .layer_ord = layer_ord,
                .page_id = page_id,
            };
            self.deferred_seals_n += 1;
            self.deferred_seals_count.store(self.deferred_seals_n, .release);
            self.seal_mu.unlock(io_);
            return;
        }
        self.seal_mu.unlock(io_);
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

    // ── Append KV & Clear Rows ───────────────────────────────────────────────────────────────

    fn collectTailPages(
        self: *Runtime,
        req_slot: u8,
        layer_ord: u8,
        start_row: usize,
        n_rows: usize,
        phys_pages_out: *[max_batch_pages]i32,
        n_phys_out: *usize,
        transition_out: *bool,
    ) !usize {
        const layout = self.layoutOf(layer_ord);
        const rps: usize = layout.rows_per_slab;
        const start_page: u32 = @intCast(start_row / rps);
        const end_row: usize = start_row + n_rows;
        const end_page: u32 = @intCast((end_row - 1) / rps);
        if (end_page >= self.max_pages) return error.PageOutOfRange;
        if (self.shouldTransition()) self.transitionDirectToSsd();
        const ls = self.layerState(req_slot, layer_ord);

        // Pre-allocation pressure check: leave Direct-LUT or drain deferred seals BEFORE allocating.
        {
            var need_new: u32 = 0;
            var pp: u32 = start_page;
            while (pp <= end_page) : (pp += 1) {
                if (ls.tails.find(pp) != null) continue;
                if (self.direct_lut_enabled and pp < self.max_pages and self.lutPtr(req_slot, layer_ord, pp).* >= 0) continue;
                need_new += 1;
            }
            const stats_now = self.manager.stats();
            const active_slots: u64 = @max(@as(u64, self.activeSlotCount()), 1);
            const window_slabs: u64 = active_slots * @as(u64, self.geometry.max_unique_pages_per_window) * @as(u64, self.geometry.max_pinned_windows);
            const headroom: u64 = @as(u64, need_new) + window_slabs + @as(u64, self.lru_headroom_slabs);
            if (self.direct_lut_enabled) {
                if (@as(u64, stats_now.free_slabs) <= headroom) self.transitionDirectToSsd();
            } else if (self.deferred_seals_count.load(.acquire) > 0 and @as(u64, stats_now.free_slabs) < headroom) {
                try self.flushEpoch();
            }
        }

        var n_phys: usize = 0;
        var transition = false;
        var p: u32 = start_page;
        while (p <= end_page) : (p += 1) {
            const split_for_tails = !self.direct_lut_enabled and @as(usize, ls.tails.len) >= max_tail_frames and ls.tails.find(p) == null and n_phys > 0;
            if (n_phys >= max_batch_pages or split_for_tails) break;
            if (ls.tails.find(p)) |idx| {
                phys_pages_out[n_phys] = @intCast(ls.tails.frames[idx].slab);
            } else if (self.direct_lut_enabled and p < self.max_pages and self.lutPtr(req_slot, layer_ord, p).* >= 0) {
                phys_pages_out[n_phys] = self.lutPtr(req_slot, layer_ord, p).*;
            } else {
                const slab = self.manager.allocTail(req_slot, layer_ord, p) catch |e| blk: {
                    if (e != error.PoolExhausted) return e;
                    if (self.direct_lut_enabled and n_phys > 0) {
                        transition = true;
                        break;
                    }
                    if (self.direct_lut_enabled) self.transitionDirectToSsd();
                    break :blk try self.manager.allocTail(req_slot, layer_ord, p);
                };
                errdefer self.manager.releaseTail(slab);
                if (self.direct_lut_enabled and @as(usize, ls.tails.len) >= max_tail_frames) {
                    ageDirectTails(ls, p, @min(@as(usize, self.keep_unsealed_tails), max_tail_frames - 1));
                }
                try ls.tails.append(.{
                    .page_id = p,
                    .slab = slab,
                    .mode = if (self.direct_lut_enabled) .pinned_direct else .sealed_file,
                });
                phys_pages_out[n_phys] = @intCast(slab);
                if (self.direct_lut_enabled) {
                    self.lutPtr(req_slot, layer_ord, p).* = @intCast(slab);
                    ls.direct_unsealed_hi = @max(ls.direct_unsealed_hi, p + 1);
                }
            }
            n_phys += 1;
        }
        n_phys_out.* = n_phys;
        transition_out.* = transition;
        return @min(n_phys * rps - start_row % rps, n_rows);
    }

    fn finishAppendTails(self: *Runtime, req_slot: u8, layer_ord: u8, end_row: usize) void {
        const ls = self.layerState(req_slot, layer_ord);
        ls.used_rows = @max(ls.used_rows, end_row);
        if (end_row == 0) return;
        const rps: usize = self.layoutOf(layer_ord).rows_per_slab;
        const end_page: u32 = @intCast((end_row - 1) / rps);
        const keep: u32 = self.keep_unsealed_tails;
        if (self.direct_lut_enabled) {
            const age_below: u32 = if (end_page + 1 > keep) end_page + 1 - keep else 0;
            ageDirectTails(ls, age_below, keep);
            return;
        }
        const seal_below: u32 = if (end_page + 1 > keep) end_page + 1 - keep else 0;
        const ready_seq = self.next_seq + 1;
        var i: usize = 0;
        while (i < ls.tails.len) {
            const f = ls.tails.frames[i];
            if (f.page_id < seal_below and f.mode == .sealed_file) {
                const removed = ls.tails.orderedRemove(i);
                self.deferSeal(req_slot, layer_ord, removed.page_id, removed.slab, ready_seq);
            } else {
                i += 1;
            }
        }
    }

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
        const chunk_rows = try self.collectTailPages(req_slot, layer_ord, start_row, n_rows, &phys_pages, &n_phys, &transition);
        const k_chunk = if (chunk_rows == n_rows) try api.retain(k) else try api.slice(k, &.{ 0, 0 }, &.{ @intCast(chunk_rows), 256 }, &.{ 1, 1 });
        defer api.free(k_chunk);
        const v_chunk = if (chunk_rows == n_rows) try api.retain(v) else try api.slice(v, &.{ 0, 0 }, &.{ @intCast(chunk_rows), 256 }, &.{ 1, 1 });
        defer api.free(v_chunk);
        try attn_mod.writeKvSlab(
            k_chunk,
            v_chunk,
            self.slab_pool_arr,
            phys_pages[0..n_phys],
            @intCast(start_row),
            @intCast(layout.rows_per_slab),
            @intCast(self.n_slabs),
            layout.fp8,
        );
        const rest_row = start_row + chunk_rows;
        self.finishAppendTails(req_slot, layer_ord, rest_row);
        if (transition) self.transitionDirectToSsd();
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
            if (self.shouldTransition()) self.transitionDirectToSsd();

            var slab_opt: ?SlabId = null;
            var is_new = false;
            if (ls.tails.find(pg)) |idx| {
                slab_opt = ls.tails.frames[idx].slab;
            } else if (self.direct_lut_enabled and pg < self.max_pages and self.lutPtr(req_slot, layer_ord, pg).* >= 0) {
                slab_opt = @intCast(self.lutPtr(req_slot, layer_ord, pg).*);
            } else if (pg < ls.max_sealed_page) {
                // Previously sealed page being partially zeroed: hydrate, flush any dirty/flushing
                // writes, materialize inherited base pages above `pg` (respecting `base_limit`),
                // invalidate the old pool entry (never mutate a clean/flushing/filling slab in place),
                // then allocate a fresh tail, copy, and seal.
                var tmp = try self.gpa.alloc(u8, self.geometry.page_bytes);
                defer self.gpa.free(tmp);
                const h = try self.manager.hydrateBoundary(req_slot, layer_ord, pg, tmp);
                if (h == .absent) @memset(tmp, 0);
                @memset(tmp[lo * row_bytes .. hi * row_bytes], 0);
                if (!self.manager.flushAll(5000)) return error.IoFailed;
                // Allocate and fill the replacement tail under a sentinel page_id BEFORE mutating
                // `base_limit` or invalidating the pool, so `PoolExhausted` never drops page `pg`
                // and `Pool.unhash` never sees duplicate `(req_slot, gen, layer_ord, pg)` keys.
                const slab = try self.manager.allocTail(req_slot, layer_ord, std.math.maxInt(u32));
                errdefer self.manager.releaseTail(slab);
                @memcpy(self.manager.pool.slabBytes(slab), tmp);
                {
                    const io_ = io();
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
                    if (self.direct_lut_enabled) self.transitionDirectToSsd();
                    break :blk try self.manager.allocTail(req_slot, layer_ord, pg);
                };
                slab_opt = slab;
                is_new = true;
            }

            const slab = slab_opt.?;
            const bytes = self.manager.pool.slabBytes(slab);
            if (is_new) {
                @memset(bytes, 0);
                if (self.direct_lut_enabled) {
                    if (@as(usize, ls.tails.len) >= max_tail_frames) {
                        ageDirectTails(ls, pg, @min(@as(usize, self.keep_unsealed_tails), max_tail_frames - 1));
                    }
                    try ls.tails.append(.{ .page_id = pg, .slab = slab, .mode = .pinned_direct });
                    self.lutPtr(req_slot, layer_ord, pg).* = @intCast(slab);
                    ls.direct_unsealed_hi = @max(ls.direct_unsealed_hi, pg + 1);
                } else if (pg + self.keep_unsealed_tails > end_page) {
                    if (@as(usize, ls.tails.len) >= max_tail_frames) {
                        const old = ls.tails.orderedRemove(0);
                        self.manager.sealTail(old.slab);
                        ls.max_sealed_page = @max(ls.max_sealed_page, old.page_id + 1);
                    }
                    try ls.tails.append(.{ .page_id = pg, .slab = slab, .mode = .sealed_file });
                } else {
                    // Brand-new CPU-zeroed page well behind end_page: seal immediately (0 GPU races!).
                    self.manager.sealTail(slab);
                    ls.max_sealed_page = @max(ls.max_sealed_page, pg + 1);
                }
            } else {
                @memset(bytes[lo * row_bytes .. hi * row_bytes], 0);
            }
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
        const layout = self.layoutOf(layer_ord);
        const rps: usize = layout.rows_per_slab;
        const spans_pages = (end_row - 1) / rps - (p0 / rps) + 1;

        // Allocate pinned tails for single-chunk append when small enough to overlap directly.
        if (spans_pages <= max_batch_pages) {
            need_tail_cleanup = true;
            const chunk_rows = try self.collectTailPages(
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
            out.lut_off = @intCast(self.lutBase(req_slot, layer_ord));
            out.max_pages = @intCast(self.max_pages);
            _ = self.direct_lut_hits.fetchAdd(1, .acq_rel);
            if (timeline.enabled()) {
                const now = timeline.nowNs();
                timeline.recordKvResolve(now, 0, @intCast(layer_ord), true, 0, 0, now);
            }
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
            const io_ = io();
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
        self.enqueueJob(.{ .seq = unpin_seq, .drain_only = true }) catch {
            abortCallback(self, unpin_seq);
            return;
        };
        api.encodeExternalSignal(self.ev_gpu_step, unpin_seq) catch {
            abortCallback(self, unpin_seq);
        };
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
            return attn_mod.attentionSlab(
                q,
                self.slab_pool_arr,
                self.page_lut_arr,
                picks,
                @intCast(prep.p0),
                0,
                0,
                @intCast(self.max_pages),
                @intCast(self.n_slabs),
                layout.fp8,
                dst,
            );
        }

        // 1. Write new K/V rows into slabs.
        if (prep.append_single) {
            try attn_mod.writeKvSlab(
                k,
                v,
                self.slab_pool_arr,
                prep.phys_pages[0..prep.n_phys_pages],
                @intCast(prep.p0),
                @intCast(layout.rows_per_slab),
                @intCast(self.n_slabs),
                layout.fp8,
            );
            self.finishAppendTails(prep.req_slot, prep.layer_ord, prep.p0 + prep.rows);
            if (prep.transition_after_append) self.transitionDirectToSsd();
        } else {
            try self.appendKv(prep.req_slot, prep.layer_ord, k, v, prep.p0);
        }

        // 2. Direct-LUT or already-scheduled single-window Split-CB.
        // Re-check `self.direct_lut_enabled` in case a sibling group or `transition_after_append`
        // wiped `page_lut` after `prepareAttention` returned `prep.direct = true`.
        if (prep.direct and self.direct_lut_enabled) {
            return attn_mod.attentionSlab(
                q,
                self.slab_pool_arr,
                self.page_lut_arr,
                picks,
                @intCast(prep.p0),
                0,
                prep.lut_off,
                prep.max_pages,
                @intCast(self.n_slabs),
                layout.fp8,
                dst,
            );
        }
        if (prep.resolved_single) {
            try self.waitReady(prep.seq);
            const lut_arr = if (prep.use_win_lut) self.win_lut_arr else self.page_lut_arr;
            const id_arr: ?Arr = if (prep.mode == 1) prep.phys_arr else null;
            return attn_mod.attentionSlab(
                q,
                self.slab_pool_arr,
                lut_arr,
                id_arr,
                @intCast(prep.p0),
                prep.mode,
                prep.lut_off,
                prep.max_pages,
                @intCast(self.n_slabs),
                layout.fp8,
                dst,
            );
        }

        // 3. Re-check Direct-LUT after multi-chunk append (e.g. a 4096-row prefill that stayed RAM-resident).
        const end_row = prep.p0 + prep.rows;
        if (self.canDirectLut(prep.req_slot, prep.layer_ord, end_row)) {
            _ = self.direct_lut_hits.fetchAdd(1, .acq_rel);
            return attn_mod.attentionSlab(
                q,
                self.slab_pool_arr,
                self.page_lut_arr,
                picks,
                @intCast(prep.p0),
                0,
                @intCast(self.lutBase(prep.req_slot, prep.layer_ord)),
                @intCast(self.max_pages),
                @intCast(self.n_slabs),
                layout.fp8,
                dst,
            );
        }

        // 4. Split-CB dense (`end_row <= 2048`): one compact dense LUT job covers the entire chunk.
        if (end_row <= idx_mod.topk) {
            const res = try self.scheduleResolve(.dense_lut, prep.req_slot, prep.layer_ord, prep.p0, prep.rows, null, is_prefill, is_verify, false);
            try self.waitReady(res.seq);
            return attn_mod.attentionSlab(
                q,
                self.slab_pool_arr,
                self.win_lut_arr,
                null,
                @intCast(prep.p0),
                0,
                @intCast(res.win_idx * dense_lut_entries),
                @intCast(dense_lut_entries),
                @intCast(self.n_slabs),
                layout.fp8,
                dst,
            );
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
            const y_sub = try attn_mod.attentionSlab(
                q_sub,
                self.slab_pool_arr,
                self.page_lut_arr,
                res.phys,
                @intCast(prep.p0 + a),
                1,
                0,
                @intCast(self.max_pages),
                @intCast(self.n_slabs),
                layout.fp8,
                dst_sub,
            );
            api.free(y_sub);
            a = b;
        }
        return out_arr;
    }

    // ── Split-CB Resolve Scheduling & Synchronization ────────────────────────────────────────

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
        const io_ = io();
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
        if (kind == .packed_phys and elems > self.phys_per_window) return error.TooManyPhys;
        if (kind == .prefill_phys and elems > self.prefill_phys_cap) return error.TooManyPhys;

        const layout = self.layoutOf(layer_ord);
        const page_count: u32 = @intCast(layout.pagesForRows(p0 + rows));

        // 1. Acquire a ring window slot (even for prefill, so fetched slabs stay pinned in `slab_pool`
        //    until GPU passes `unpin_seq` with zero extra 32 MiB staging buffer or memcpy!).
        const win_slot = if (!defer_unpin)
            try self.acquireNonDeferredRingSlot()
        else
            try self.manager.ring.acquire(10_000 * std.time.ns_per_ms);
        var need_abort = true;
        errdefer if (need_abort) {
            abortCallback(self, 0);
            api.synchronize(api.stream()) catch {};
        };
        const win_idx = win_slot.index;

        // Single-slot `prefill_*_ext` reuse guard: drain prior prefill GPU read before overwriting offset 0.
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

        if (kind != .dense_lut) {
            const picks = picks_opt orelse return error.MissingIndices;
            const use_pf = (kind == .prefill_phys);
            const stage_ext = if (use_pf) self.prefill_topk_stage_ext else self.topk_stage_ext;
            const phys_ext = if (use_pf) self.prefill_phys_ext else self.phys_ext;
            const byte_off: usize = if (use_pf) 0 else @as(usize, win_idx) * @as(usize, self.phys_per_window) * @sizeOf(i32);
            const shape = [_]c_int{ @intCast(rows), @intCast(topk) };
            const dst_stage = try api.wrapExternalSlab(stage_ext, byte_off, &shape, .int32);
            defer api.free(dst_stage);
            try api.copyInto(dst_stage, picks);
            job.topk_ptr = @intFromPtr(stage_ext.ptr) + byte_off;
            out.phys = try api.wrapExternalSlab(phys_ext, byte_off, &shape, .int32);
            errdefer api.free(out.phys);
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

        try self.enqueueJob(job);
        try api.encodeExternalSignal(self.ev_gpu_step, seq);
        need_abort = false;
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
        if (self.worker_errors.load(.acquire) != 0) return error.Mistral5OffloadWorkerError;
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

    // ── CPU Listener & Resolver Thread ───────────────────────────────────────────────────────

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
            if (!self.poisoned.load(.acquire)) _ = self.worker_errors.fetchAdd(1, .acq_rel);
            self.signalCpuReadyMonotonic(job.seq);
            return;
        }

        // (A) Lock-free unpin of prior completed windows + seal ready deferred tail slabs.
        self.manager.ring.observeGpuStep(job.seq);
        self.drainReadyDeferredSeals(job.seq);
        if (job.drain_only) return;

        // (B) Resolve logical rows/pages -> LRU hits + P0 pread-W16 misses -> write physical indirection.
        const tl_on = timeline.enabled();
        const tl_t0 = if (tl_on) timeline.nowNs() else 0;
        var ok = true;
        const fres: kv_offload.FetchResult = self.resolveJob(job) catch blk: {
            self.poisoned.store(true, .release);
            self.manager.poison();
            _ = self.worker_errors.fetchAdd(1, .acq_rel);
            ok = false;
            break :blk .{};
        };

        // (C) Signal GPU Encoder 2 unconditionally so Metal never hits watchdog timeout.
        self.signalCpuReadyMonotonic(job.seq);
        if (tl_on) {
            const tl_sig_ts = timeline.nowNs();
            const layer_id: i32 = @intCast(job.layer_ord);
            const idx = job.seq & 63;
            self.tl_signal_ts[idx].store(tl_sig_ts, .monotonic);
            self.tl_signal_layer[idx].store(layer_id, .monotonic);
            self.tl_signal_seq[idx].store(job.seq, .release);
            const dur = if (tl_sig_ts > tl_t0) tl_sig_ts - tl_t0 else 0;
            timeline.recordKvResolve(tl_t0, dur, layer_id, false, fres.hits, fres.misses, tl_sig_ts);
            if (job.layer_ord + 1 == self.n_layers) {
                timeline.recordKvPoolSnapshot(layer_id, self.manager.pool.traceSnap());
            }
        }
        _ = self.jobs_resolved.fetchAdd(1, .acq_rel);

        if (!ok or self.poisoned.load(.acquire) or job.is_prefill) return;

        // (D) Phase-1 host-predictive prefetch for next DSA layer (yields immediately to PAIR1/MXFP4 expert streaming!).
        if (self.gov.expert_active.load(.acquire) > 0) {
            _ = self.prefetches_skipped_expert.fetchAdd(1, .acq_rel);
            if (tl_on) timeline.recordKvP1Prefetch(timeline.nowNs(), 0, @intCast(job.layer_ord), 0, 0, self.manager.st.devLabel(), "expert_active");
            return;
        }
        if (self.n_trunk <= 1) return;
        // Predict next trunk DSA layer (only trunk layers form a decode ring).
        if (job.layer_ord >= self.n_trunk) return;
        const next_ord: u8 = @intCast((@as(usize, job.layer_ord) + 1) % @as(usize, self.n_trunk));
        const ls = self.layerState(job.req_slot, next_ord);
        const prev_n = ls.prev_pages_len;
        if (prev_n == 0) return;
        const n_pred = kv_offload.hostPredict(ls.prev_pages[0..prev_n], job.page_count, self.predict_scratch);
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

    fn resolveJob(self: *Runtime, job: QueuedJob) !kv_offload.FetchResult {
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
        const mask = self.dedup_ht_mask;
        const sentinel = std.math.maxInt(u32);
        const epoch = self.nextDedupEpoch();
        var n_pages: u32 = 0;
        var committed_pages: usize = 0;

        // 1. Single-pass deduplication directly by `page_id = row_id / rps` (saving a whole hash pass!).
        //    Handles boundary-crossing rows (`row_visible <= 2048`) by scanning `0..row_visible-1` directly.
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
                var slot = (pg *% 0x9E37_79B1) & mask;
                while (true) {
                    if (self.dedup_ht_gen[slot] != epoch) {
                        if (n_pages >= self.upage_list.len) return error.TooManyMisses;
                        self.dedup_ht_gen[slot] = epoch;
                        self.dedup_ht_keys[slot] = pg;
                        self.dedup_ht_vals[slot] = n_pages;
                        self.upage_list[n_pages] = pg;
                        self.dedup_remap[row_off + c] = n_pages;
                        n_pages += 1;
                        break;
                    }
                    if (self.dedup_ht_keys[slot] == pg) {
                        self.dedup_remap[row_off + c] = self.dedup_ht_vals[slot];
                        break;
                    }
                    slot = (slot + 1) & mask;
                }
            }
            if (count < topk) @memset(self.dedup_remap[row_off + count .. row_off + topk], sentinel);
            if (r == 0) committed_pages = n_pages;
        }

        // 2. Fetch unique pages via `kv_offload.Manager` (prefill stays in probation; verify quarantines drafts).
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

        // 3. Remap every entry to bit-packed `(slab_id << 5) | sub_row` (or `-1` sentinel).
        const phys_dst: [*]i32 = blk: {
            if (job.kind == .prefill_phys) {
                break :blk @as([*]i32, @ptrCast(@alignCast(self.prefill_phys_ext.ptr)));
            }
            const all: [*]i32 = @ptrCast(@alignCast(self.phys_ext.ptr));
            break :blk all + @as(usize, job.win_idx) * @as(usize, self.phys_per_window);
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

        // 4. Record unique pages as `prev_step` for next step's Phase-1 host prefetch.
        if (!job.is_prefill) {
            const ls = self.layerState(job.req_slot, job.layer_ord);
            const save_n: u32 = @min(n_pages, self.prev_cap);
            if (save_n > 0) @memcpy(ls.prev_pages[0..save_n], self.upage_list[0..save_n]);
            ls.prev_pages_len = save_n;
        }
        return fres;
    }

    // ── Truncation & MTP Verify Rollback ─────────────────────────────────────────────────────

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

    /// Rolls `(req_slot, layer_ord)` back to `new_rows`.
    /// Fast path: when all truncated rows sit in unsealed tail frames (the 100% case for MTP verify
    /// rollbacks of `<= 8` rows!), releases only unsealed tail frames `> last_page` with ZERO SSD I/O.
    /// Slow path: drains GPU, hydrates any partial boundary page BEFORE `manager.truncateLayer`, then re-pins it.
    pub fn truncateLayer(self: *Runtime, req_slot: u8, layer_ord: u8, new_rows: usize) !void {
        if (api.core_mod.dryOn()) return;
        if (req_slot >= self.max_slots or layer_ord >= self.n_layers) return error.InvalidSlot;
        const ls = self.layerState(req_slot, layer_ord);
        const target_pages: u32 = @intCast(self.layoutOf(layer_ord).pagesForRows(new_rows));
        const has_uncommitted_tails = blk: {
            if (self.direct_lut_enabled and ls.direct_unsealed_hi > target_pages) break :blk true;
            for (ls.tails.frames[0..ls.tails.len]) |f| {
                if (f.page_id >= target_pages) break :blk true;
            }
            break :blk false;
        };
        if (new_rows >= ls.used_rows and !has_uncommitted_tails) return;

        const rps: usize = self.layoutOf(layer_ord).rows_per_slab;
        const lut = self.lutBase(req_slot, layer_ord);
        const all_lut: [*]i32 = @ptrCast(@alignCast(self.page_lut_ext.ptr));

        if (new_rows == 0) {
            try self.flushEpoch();
            self.flushDeferredSealsForSlot(req_slot, 0, false);
            self.releaseDirectUnsealedPages(req_slot, layer_ord, 0, false);
            for (ls.tails.frames[0..ls.tails.len]) |f| self.manager.releaseTail(f.slab);
            ls.tails = .{};
            _ = try self.manager.truncateLayer(req_slot, layer_ord, 0);
            @memset(all_lut[lut..][0..self.max_pages], -1);
            ls.used_rows = 0;
            ls.direct_unsealed_hi = 0;
            ls.max_sealed_page = 0;
            ls.prev_pages_len = 0;
            return;
        }

        const last_page: u32 = @intCast((new_rows - 1) / rps);
        const rem: usize = new_rows % rps;

        // Fast path: nothing at or past `last_page + 1` was ever sealed to `manager`, AND if `rem != 0`,
        // `last_page` is already pinned in `ls.tails` (or `direct_lut`). Zero SSD I/O!
        const boundary_in_tail = (rem == 0) or (ls.tails.find(last_page) != null) or
            (self.direct_lut_enabled and last_page < self.max_pages and all_lut[lut + last_page] >= 0);
        if (ls.max_sealed_page <= last_page + 1 and boundary_in_tail and (rem == 0 or ls.max_sealed_page <= last_page)) {
            var any_released = false;
            for (ls.tails.frames[0..ls.tails.len]) |f| {
                if (f.page_id > last_page) {
                    any_released = true;
                    break;
                }
            }
            if (self.direct_lut_enabled and ls.used_rows > new_rows and rem != 0 and
                ls.direct_unsealed_hi <= last_page + 1 + self.keep_unsealed_tails)
            {
                // Direct-LUT small rollback (MTP verify/draft crossing 1..keep_unsealed_tails pages):
                // keep those unsealed tail slabs mapped without GPU sync or CPU-GPU page_lut mutation!
                // `attentionSlab` masks `raw_id < visible` and the next decode step overwrites them in place.
                ls.used_rows = new_rows;
                return;
            }
            if (any_released or (self.direct_lut_enabled and ls.direct_unsealed_hi > last_page + 1)) {
                if (!self.direct_lut_enabled or self.next_seq > self.ev_gpu_step.signaledValue()) {
                    try self.flushEpoch();
                } else {
                    try api.synchronize(api.stream());
                }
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
                if (self.direct_lut_enabled) self.releaseDirectUnsealedPages(req_slot, layer_ord, last_page + 1, false);
            }
            ls.used_rows = @min(ls.used_rows, new_rows);
            return;
        }

        // Full rollback path (crosses into sealed pages).
        try self.flushEpoch();
        self.flushAllDeferredSeals();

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
            self.releaseDirectUnsealedPages(req_slot, layer_ord, last_page + 1, false);
            if (rem != 0 and ls.tails.find(last_page) == null and last_page < self.max_pages) {
                const raw_id = all_lut[lut + last_page];
                if (raw_id >= 0) {
                    if (@as(usize, ls.tails.len) >= max_tail_frames) ageDirectTails(ls, last_page, max_tail_frames - 1);
                    try ls.tails.append(.{ .page_id = last_page, .slab = @intCast(raw_id), .mode = .pinned_direct });
                }
            }
        }

        const need_hydrate = (rem != 0 and ls.tails.find(last_page) == null);
        var hydrated_buf: ?[]u8 = null;
        defer if (hydrated_buf) |b| self.gpa.free(b);
        if (need_hydrate) {
            const tmp = try self.gpa.alloc(u8, self.geometry.page_bytes);
            const h = self.manager.hydrateBoundary(req_slot, layer_ord, last_page, tmp) catch |e| {
                self.gpa.free(tmp);
                return e;
            };
            if (h != .absent) {
                hydrated_buf = tmp;
            } else {
                self.gpa.free(tmp);
            }
        }

        const trunc_from: u32 = if (need_hydrate) last_page else last_page + 1;
        _ = try self.manager.truncateLayer(req_slot, layer_ord, trunc_from);
        var pg: u32 = trunc_from;
        while (pg < self.max_pages) : (pg += 1) all_lut[lut + pg] = -1;
        ls.direct_unsealed_hi = @min(ls.direct_unsealed_hi, trunc_from);
        ls.max_sealed_page = @min(ls.max_sealed_page, trunc_from);

        if (hydrated_buf) |tmp| {
            const slab = try self.manager.allocTail(req_slot, layer_ord, last_page);
            errdefer self.manager.releaseTail(slab);
            @memcpy(self.manager.pool.slabBytes(slab), tmp);
            try ls.tails.append(.{
                .page_id = last_page,
                .slab = slab,
                .mode = if (self.direct_lut_enabled) .pinned_direct else .sealed_file,
            });
            if (self.direct_lut_enabled) {
                all_lut[lut + last_page] = @intCast(slab);
                ls.direct_unsealed_hi = @max(ls.direct_unsealed_hi, last_page + 1);
            }
        }
        ls.used_rows = new_rows;
        ls.prev_pages_len = 0;
    }

    // ── Prefill Tail Warm-Up (`kv_offload/warmup.zig`) ───────────────────────────────────────

    /// Promotes the resident tail pages of each offloaded layer to the LRU head after a long prefill
    /// (zero SSD I/O, capped at `15% * n_slabs / active_reqs` so peers at `c > 1` are never evicted).
    pub fn warmPrefillTail(self: *Runtime, req_slot: u8, trunk_pos: usize, mtp_pos: usize) void {
        if (api.core_mod.dryOn() or self.direct_lut_enabled) return;
        if (req_slot >= self.max_slots or self.slot_free[req_slot]) return;
        const active = self.activeSlotCount();
        var warmer = kv_offload.warmup.Warmer.init(&self.manager.pool, active);
        if (warmer.budget == 0) return;
        const gen = self.slot_req_gen[req_slot];
        var touched: u32 = 0;
        for (0..@as(usize, self.n_layers)) |k| {
            const ord: u8 = @intCast(k);
            const pos = if (k < self.n_trunk) trunk_pos else mtp_pos;
            const total_pages: u32 = @intCast(self.layoutOf(ord).pagesForRows(pos));
            if (total_pages == 0) continue;
            const plan = kv_offload.warmup.tailPlan(total_pages, self.n_layers, self.n_slabs, active);
            touched += warmer.warmLayer(req_slot, gen, ord, plan);
            if (warmer.remaining() == 0) break;
        }
        if (touched > 0) _ = self.tail_warmups.fetchAdd(1, .acq_rel);
    }

    // ── Host Row Read/Write (RAM prefix cache / stateDigest / tests) ─────────────────────────

    pub fn readRowsHost(self: *Runtime, req_slot: u8, layer_ord: u8, n_rows: usize, dst: []u8) !void {
        if (n_rows == 0) return;
        if (api.core_mod.dryOn()) {
            @memset(dst, 0);
            return;
        }
        if (req_slot >= self.max_slots or layer_ord >= self.n_layers) return error.InvalidSlot;
        try self.flushEpoch();
        self.flushAllDeferredSeals();

        const layout = self.layoutOf(layer_ord);
        const rps: usize = layout.rows_per_slab;
        const row_bytes: usize = layout.row_bytes;
        if (dst.len < n_rows * row_bytes) return error.TensorShape;
        const n_pages: usize = @intCast(layout.pagesForRows(n_rows));
        if (n_pages > self.max_pages) return error.PageOutOfRange;
        const ls = self.layerState(req_slot, layer_ord);

        var page: u32 = 0;
        while (page < n_pages) : (page += 1) {
            var slab_opt: ?SlabId = null;
            var pinned_tail = false;
            if (ls.tails.find(page)) |idx| {
                slab_opt = ls.tails.frames[idx].slab;
                pinned_tail = true;
            } else if (self.direct_lut_enabled and page < self.max_pages and self.lutPtr(req_slot, layer_ord, page).* >= 0) {
                slab_opt = @intCast(self.lutPtr(req_slot, layer_ord, page).*);
                pinned_tail = true;
            }
            var fetched: [1]SlabId = undefined;
            if (slab_opt == null) {
                _ = try self.manager.fetch(req_slot, layer_ord, &.{page}, &fetched, null);
                slab_opt = fetched[0];
            }
            const slab = slab_opt.?;
            const src = self.manager.pool.slabBytes(slab);
            const row0: usize = @as(usize, page) * rps;
            const rows_here: usize = @min(rps, n_rows - row0);
            @memcpy(dst[row0 * row_bytes ..][0 .. rows_here * row_bytes], src[0 .. rows_here * row_bytes]);
            if (!pinned_tail) self.manager.pool.unpinSlab(slab);
        }
    }

    pub fn writeRowsHost(self: *Runtime, req_slot: u8, layer_ord: u8, n_rows: usize, src: []const u8) !void {
        if (api.core_mod.dryOn()) return;
        if (req_slot >= self.max_slots or layer_ord >= self.n_layers) return error.InvalidSlot;
        try self.truncateLayer(req_slot, layer_ord, 0);
        if (n_rows == 0) return;

        const layout = self.layoutOf(layer_ord);
        const rps: usize = layout.rows_per_slab;
        const row_bytes: usize = layout.row_bytes;
        if (src.len < n_rows * row_bytes) return error.TensorShape;
        const n_pages: usize = @intCast(layout.pagesForRows(n_rows));
        if (n_pages > self.max_pages) return error.PageOutOfRange;
        const ls = self.layerState(req_slot, layer_ord);
        const lut = self.lutBase(req_slot, layer_ord);
        const all_lut: [*]i32 = @ptrCast(@alignCast(self.page_lut_ext.ptr));

        var page: u32 = 0;
        while (page < n_pages) : (page += 1) {
            if (self.shouldTransition()) self.transitionDirectToSsd();
            const slab = self.manager.allocTail(req_slot, layer_ord, page) catch |e| blk: {
                if (e != error.PoolExhausted) return e;
                if (self.direct_lut_enabled) self.transitionDirectToSsd();
                break :blk try self.manager.allocTail(req_slot, layer_ord, page);
            };
            errdefer self.manager.releaseTail(slab);
            const dst_bytes = self.manager.pool.slabBytes(slab);
            @memset(dst_bytes, 0);
            const row0: usize = @as(usize, page) * rps;
            const rows_here: usize = @min(rps, n_rows - row0);
            @memcpy(dst_bytes[0 .. rows_here * row_bytes], src[row0 * row_bytes ..][0 .. rows_here * row_bytes]);
            const keep_tail = page + self.keep_unsealed_tails >= n_pages;
            if (self.direct_lut_enabled) {
                if (keep_tail) try ls.tails.append(.{ .page_id = page, .slab = slab, .mode = .pinned_direct });
                all_lut[lut + page] = @intCast(slab);
                ls.direct_unsealed_hi = @max(ls.direct_unsealed_hi, page + 1);
            } else if (keep_tail) {
                try ls.tails.append(.{ .page_id = page, .slab = slab, .mode = .sealed_file });
            } else {
                self.manager.sealTail(slab);
                ls.max_sealed_page = @max(ls.max_sealed_page, page + 1);
            }
        }
        ls.used_rows = n_rows;
        ls.prev_pages_len = 0;
    }

    // ── Two-FD `.kvp` Sidecar Snapshot & Restore ─────────────────────────────────────────────

    pub fn snapshotSlotToKvp(self: *Runtime, req_slot: u8, kvp_dir: []const u8, entry_id: u64, row_counts: []const usize) !bool {
        if (api.core_mod.dryOn() or req_slot >= self.max_slots or self.slot_free[req_slot] or row_counts.len < self.n_layers) return false;
        try self.flushEpoch();
        self.flushAllDeferredSeals();

        var n_pages: [max_dsa_layers]u32 = @splat(0);
        var max_pages_snap: u32 = 0;
        for (0..@as(usize, self.n_layers)) |ord| {
            const ord8: u8 = @intCast(ord);
            const ls = self.layerState(req_slot, ord8);
            const rows = @min(row_counts[ord], ls.used_rows);
            if (rows > 0) {
                n_pages[ord] = @intCast(self.layoutOf(ord8).pagesForRows(rows));
                max_pages_snap = @max(max_pages_snap, n_pages[ord]);
            }
        }
        if (max_pages_snap == 0) return false;

        try io_util.makeDirPath(io(), kvp_dir);
        var snap_store = try kv_offload.store.Store.openAtDir(self.gpa, kvp_dir, .{
            .page_bytes = self.geometry.page_bytes,
            .layers = self.n_layers,
            .max_pages = max_pages_snap,
            .gov = self.gov,
            .verify_reads = false,
        });
        defer snap_store.close();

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

        for (0..@as(usize, self.n_layers)) |ord| {
            const ord8: u8 = @intCast(ord);
            const ls = self.layerState(req_slot, ord8);
            var pg: u32 = 0;
            while (pg < n_pages[ord]) : (pg += 1) {
                const dst_slice = scratch[n_batch * page_bytes ..][0..page_bytes];
                if (self.direct_lut_enabled and pg < self.max_pages and self.lutPtr(req_slot, ord8, pg).* >= 0) {
                    @memcpy(dst_slice, self.manager.pool.slabBytes(@intCast(self.lutPtr(req_slot, ord8, pg).*)));
                } else if (ls.tails.find(pg)) |idx| {
                    @memcpy(dst_slice, self.manager.pool.slabBytes(ls.tails.frames[idx].slab));
                } else {
                    const h = try self.manager.hydrateBoundary(req_slot, ord8, pg, dst_slice);
                    if (h == .absent) return error.PageNotOnDisk;
                }
                slices[n_batch] = dst_slice;
                batch_l[n_batch] = @intCast(ord);
                batch_pg[n_batch] = pg;
                n_batch += 1;
                if (n_batch == batch_cap) {
                    const wres = try delta.appendPages(slices[0..n_batch], crcs[0..n_batch], true);
                    if (wres.written != n_batch) return error.IoFailed;
                    for (0..n_batch) |k| delta.commit(batch_l[k], batch_pg[k], wres.first_file_idx + @as(u32, @intCast(k)), crcs[k]);
                    n_batch = 0;
                }
            }
        }
        if (n_batch > 0) {
            const wres = try delta.appendPages(slices[0..n_batch], crcs[0..n_batch], true);
            if (wres.written != n_batch) return error.IoFailed;
            for (0..n_batch) |k| delta.commit(batch_l[k], batch_pg[k], wres.first_file_idx + @as(u32, @intCast(k)), crcs[k]);
        }
        _ = try delta.seal(entry_id);
        sealed = true;
        delta.destroy();
        return true;
    }

    /// Restores sealed `e<entry_id>.kvp` + `e<entry_id>.kvi` from `kvp_dir` into `req_slot`.
    /// Returns `true` if a read-only Two-FD base remains attached (caller should retain `KvpPinGuard`),
    /// or `false` if all pages fit into RAM via Direct-LUT (base file already closed).
    pub fn restoreSlotFromKvp(self: *Runtime, req_slot: u8, kvp_dir: []const u8, entry_id: u64, row_counts: []const usize) !bool {
        if (api.core_mod.dryOn() or req_slot >= self.max_slots or self.slot_free[req_slot] or row_counts.len < self.n_layers) return error.InvalidSlot;
        const base = try kv_offload.store.Store.openBaseAtDir(self.gpa, kvp_dir, entry_id);
        var base_owned = true;
        errdefer if (base_owned) base.close();
        if (base.page_bytes != self.geometry.page_bytes or base.layers != self.n_layers) return error.InvalidGeometry;

        var n_pages: [max_dsa_layers]u32 = @splat(0);
        var total_pages: usize = 0;
        var max_page_id: u32 = 0;
        for (0..@as(usize, self.n_layers)) |ord| {
            const ord8: u8 = @intCast(ord);
            const rows = row_counts[ord];
            if (rows == 0) continue;
            const np: u32 = @intCast(self.layoutOf(ord8).pagesForRows(rows));
            var pg: u32 = 0;
            while (pg < np) : (pg += 1) {
                if (base.locate(@intCast(ord), pg) == null) return error.PageNotOnDisk;
            }
            n_pages[ord] = np;
            total_pages += np;
            if (np > 0) max_page_id = @max(max_page_id, np - 1);
        }
        if (total_pages == 0) {
            base.close();
            base_owned = false;
            try self.resetSlot(req_slot);
            return false;
        }
        if (max_page_id >= self.max_pages) return error.PageOutOfRange;

        try self.resetSlot(req_slot);

        // Direct-LUT fast path: fits in RAM pool -> `preadBatch` straight into pinned-direct slabs!
        const direct_fits = self.direct_lut_enabled and max_page_id < self.max_pages and
            self.manager.stats().free_slabs > total_pages +
                @max(@as(u64, self.activeSlotCount()), 1) * @as(u64, self.geometry.max_unique_pages_per_window) * @as(u64, self.geometry.max_pinned_windows) +
                @as(u64, self.lru_headroom_slabs);
        if (direct_fits) {
            errdefer self.resetSlot(req_slot) catch {};
            const read_batch_cap: usize = 64;
            var reqs: [read_batch_cap]kv_offload.io_engine.ReadReq = undefined;
            var req_crcs: [read_batch_cap]u32 = undefined;
            var n_req: usize = 0;
            for (0..@as(usize, self.n_layers)) |ord| {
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
                        if (self.manager.engine.preadBatch(reqs[0..n_req], .p0) != .ok) return error.IoFailed;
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
                ls.max_sealed_page = 0;
                ls.prev_pages_len = 0;
            }
            if (n_req > 0) {
                if (self.manager.engine.preadBatch(reqs[0..n_req], .p0) != .ok) return error.IoFailed;
                if (self.manager.st.verify_reads) {
                    for (reqs[0..n_req], req_crcs[0..n_req]) |req, want_crc| {
                        if (kv_offload.store.crc32c(req.dst) != want_crc) return error.BadChecksum;
                    }
                }
            }
            base.close();
            base_owned = false;
            return false;
        }

        // Zero-copy Two-FD overflow path: prefix pages stay on read-only base FD; partial boundary hydrated.
        if (self.direct_lut_enabled) self.transitionDirectToSsd();
        var layer_limits: [max_dsa_layers]u32 = @splat(0);
        for (0..@as(usize, self.n_layers)) |ord| {
            const rps: usize = self.layoutOf(@intCast(ord)).rows_per_slab;
            layer_limits[ord] = @intCast(row_counts[ord] / rps);
        }
        try self.manager.attachExternalBase(req_slot, base, layer_limits[0..self.n_layers]);
        base_owned = false;
        errdefer self.resetSlot(req_slot) catch {};
        for (0..@as(usize, self.n_layers)) |ord| {
            const ord8: u8 = @intCast(ord);
            const rps: usize = self.layoutOf(ord8).rows_per_slab;
            const rows = row_counts[ord];
            const ls = self.layerState(req_slot, ord8);
            ls.used_rows = rows;
            ls.direct_unsealed_hi = 0;
            ls.max_sealed_page = layer_limits[ord];
            ls.prev_pages_len = 0;
            if (rows > 0 and rows % rps != 0) {
                const partial_pg: u32 = @intCast(rows / rps);
                const tmp = try self.gpa.alloc(u8, self.geometry.page_bytes);
                defer self.gpa.free(tmp);
                if (try self.manager.hydrateBoundary(req_slot, ord8, partial_pg, tmp) == .absent) return error.PageNotOnDisk;
                const slab = try self.manager.allocTail(req_slot, ord8, partial_pg);
                errdefer self.manager.releaseTail(slab);
                @memcpy(self.manager.pool.slabBytes(slab), tmp);
                try ls.tails.append(.{ .page_id = partial_pg, .slab = slab, .mode = .sealed_file });
            }
        }
        return true;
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
            .jobs_resolved = self.jobs_resolved.load(.acquire),
            .direct_lut_hits = self.direct_lut_hits.load(.acquire),
            .prefetches_issued = self.prefetches_issued.load(.acquire),
            .prefetches_skipped_expert = self.prefetches_skipped_expert.load(.acquire),
            .aborts = self.aborts.load(.acquire),
            .worker_errors = self.worker_errors.load(.acquire),
            .direct_to_ssd_transitions = self.direct_to_ssd_transitions.load(.acquire),
            .tail_warmups = self.tail_warmups.load(.acquire),
        };
    }
};

comptime {
    std.debug.assert(@sizeOf(Runtime) > 0);
}
