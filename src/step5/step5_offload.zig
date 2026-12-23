//! Step-5 SSD-offload KV runtime bridging Cooler's dual-path `MTLSharedEvent` sync (`src/tensor/api.zig`)
//! with the engine-neutral `kv_offload.Manager` (`src/kv_offload/mod.zig`).
//!
//! Strictly MLX-free (`cooler-no-mlx-import` compliant):
//! - Owns the single contiguous `MTLStorageModeShared` `slab_pool` (`api.ExternalSlab` on `.arena` set,
//!   checked against `Device.maxBufferLength()`, wired-pinned, tracked in `kv_offload/types.slab_bytes`)
//!   and the `W_INFLIGHT = 32` encode-ahead `phys_ids` indirection ring (`api.ExternalSlab`).
//! - Runs a persistent CPU listener thread (`api.SharedEventListener` hybrid 50 us spin + zero-CPU sleep)
//!   that on `ev_gpu_step(seq)` wake:
//!     (A) Calls `ring.observeGpuStep(seq)` + seals ready deferred tail slabs (lock-free unpin).
//!     (B) Deduplicates logical `region_id = entry & 0x00FF_FFFF` from `step5_index` `packed` entries
//!         (preserving `-1` sentinel and `entry & 0xFF00_0000` valid token count), runs `manager.fetch`
//!         (LRU hit + P0 `pread-W16` residual misses into `slab_pool`), and writes remapped
//!         `phys_slab | (entry & 0xFF00_0000)` into `phys_slab[w]`.
//!     (C) Signals `ev_cpu_ready.setSignaledValue(seq)`.
//!     (D) Launches zero-GPU-cost Phase-1 host-predictive prefetch (`prev_step(t-1, next_sparse) + 1`)
//!         unless `ssd_io_governor` reports active `expert_io` reads.
//! - Wires `api.ExternalEventAbort` (`abort_fn`, `inflight_fn`, `drain_fn`) so GPU/Cooler errors poison
//!   the engine and advance `ev_cpu_ready` past all encoded waits without Metal's 5-10s watchdog hang.
//! - Honors `plan.Mode.dry` (`api.core_mod.dryOn()`) as strict no-ops.
const std = @import("std");
const api = @import("../tensor/api.zig");
const kv_offload = @import("../kv_offload_client.zig");
const kv_quant = @import("../kv_quant.zig");
const governor_mod = @import("../ssd_io_governor.zig");
const timeline = @import("../timeline_trace.zig");
const step5_config = @import("step5_config.zig");
const step5_slab_layout = @import("step5_slab_layout.zig");
const types = @import("step5_types.zig");
pub const SlabLayout = step5_slab_layout.SlabLayout;
const Arr = api.Arr;
const SlabId = kv_offload.SlabId;
const W_INFLIGHT = kv_offload.window.W_INFLIGHT;

pub const max_joined_reqs: usize = 16;
pub const max_sparse_layers = types.max_sparse_layers;
pub const max_slots_cap = types.max_slots_cap;
pub const max_tail_frames = types.max_tail_frames;
/// Maximum query rows taking the single-shot Indexer->QKV/appendKv->Wait->Attn overlap path.
/// Decode (`T=1`) and MTP-3 verify (`T=2..4`) always take this path; wider prefills chunk cleanly.
pub const max_overlap_tokens: usize = 8;
/// Keep at least 2 unsealed tail frames (16 tokens) pinned in-pool per `(req_slot, sparse_layer)`
/// so unaccepted MTP-3 speculative verify drafts (`T <= 4..8`) never spill to SSD.
pub const default_keep_unsealed_tails = types.default_keep_unsealed_tails;

/// Extracts the 24-bit logical region ID from a Step-5 `step5_index` packed entry,
/// returning `null` for `-1` sentinel padding entries.
pub inline fn extractLogicalRegion(entry: i32) ?u32 {
    if (entry < 0) return null;
    return @as(u32, @bitCast(entry)) & 0x00FF_FFFF;
}

/// Re-packs `phys_slab` with the exact high-8-bit `valid_tokens` count from `orig_entry`.
pub inline fn repackPhysicalEntry(orig_entry: i32, phys_slab: SlabId) i32 {
    if (orig_entry < 0) return -1;
    const raw: u32 = @bitCast(orig_entry);
    return @bitCast((phys_slab & 0x00FF_FFFF) | (raw & 0xFF00_0000));
}

/// Computes the compact `0..offloaded_layers-1` sparse layer ordinal for decoder layer `layer_idx`.
pub fn sparseOrdinal(cfg: *const step5_config.Config, layer_idx: usize) ?u8 {
    if (!cfg.isSparseLayer(layer_idx)) return null;
    var ord: u8 = 0;
    for (0..layer_idx) |l| {
        if (cfg.isSparseLayer(l)) ord += 1;
    }
    return ord;
}

pub const TailFrame = types.TailFrame;
pub const TailTracker = types.TailTracker;
pub const RuntimeOptions = types.RuntimeOptions;

pub const ResolveReq = struct {
    req_slot: u8,
    sparse_layer: u8,
    rows: u32,
    /// Total valid pages (`(pos + T + rsize - 1) / rsize`) for Phase-1 predictive clamp.
    page_count: u32,
    /// GPU-produced `packed_regions` `[G * rows, topk + 1]` int32 (`MTLStorageModeShared`).
    tap_arr: Arr,
    /// GPU-produced `counts` `[G * rows]` int32 (`MTLStorageModeShared`).
    counts_arr: Arr,
    /// Offset in elements inside `phys_slab` window `w` where this request's remapped entries land.
    phys_elem_offset: u32 = 0,
};

pub const ResolvedWindow = struct {
    seq: u64 = 0,
    win_idx: u32 = 0,
    n_reqs: u8 = 0,
    phys_arrs: [max_joined_reqs]Arr = @splat(api.none),

    pub fn deinit(self: *ResolvedWindow) void {
        for (self.phys_arrs[0..self.n_reqs]) |a| api.free(a);
        self.n_reqs = 0;
    }
};

const QueuedReq = struct {
    req_slot: u8 = 0,
    sparse_layer: u8 = 0,
    rows: u32 = 0,
    page_count: u32 = 0,
    tap_ptr: usize = 0,
    tap_elems: u32 = 0,
    counts_ptr: usize = 0,
    counts_elems: u32 = 0,
    phys_elem_offset: u32 = 0,
};

const ResolveJob = struct {
    seq: u64 = 0,
    win_idx: u32 = 0,
    win_slot: ?*kv_offload.window.Slot = null,
    n_reqs: u8 = 0,
    /// Sentinel job used by `flushEpoch` to drain window unpins without fetching pages.
    drain_only: bool = false,
    reqs: [max_joined_reqs]QueuedReq = @splat(.{}),
};

const DeferredSeal = struct {
    slab: SlabId = kv_offload.types.invalid_slab,
    ready_seq: u64 = 0,
    req_slot: u8 = 0,
    page_id: u32 = 0,
};

const PendingBoundary = struct {
    page_id: u32 = 0,
    bytes: ?[]u8 = null,
    tails: ?*TailTracker = null,
};

const max_deferred_seals: usize = 256;
const job_queue_cap: usize = W_INFLIGHT * 2;

pub const RuntimeCounters = struct {
    jobs_resolved: u64 = 0,
    prefetches_issued: u64 = 0,
    prefetches_skipped_expert: u64 = 0,
    aborts: u64 = 0,
    worker_errors: u64 = 0,
};

pub const KvpPinGuard = struct {
    ctx: ?*anyopaque,
    entry_id: u64,
    unpin_fn: *const fn (?*anyopaque, u64) callconv(.c) void,
};

/// Step-5 SSD-offload GPU<->CPU runtime.
pub const Runtime = struct {
    kvp_pins: [max_slots_cap]?KvpPinGuard = @splat(null),
    gpa: std.mem.Allocator,
    cfg: step5_config.Config,
    kv_cfg: kv_quant.KVQuantConfig,
    geometry: kv_offload.PageGeometry,
    layout: SlabLayout,
    n_slabs: u32,
    max_slots: u8,
    lru_headroom_slabs: u32,
    keep_unsealed_tails: u8,
    register_cooler_hooks: bool,
    cooler_hook: api.OffloadRegistration = undefined,
    gov: *governor_mod.Governor,

    /// Single contiguous GPU-visible `MTLStorageModeShared` slab pool (`.arena` residency set).
    slab_pool_ext: *api.ExternalSlab,
    slab_pool_arr: Arr,

    /// Persistent `W_INFLIGHT = 32` remapped physical index indirection slab (`int32`).
    phys_slab_ext: *api.ExternalSlab,
    entries_per_window: u32,
    stride_out: u32, // topk + 1
    g_groups: u32,

    manager: *kv_offload.Manager,
    ev_gpu_step: api.SharedEvent,
    ev_cpu_ready: api.SharedEvent,
    listener: api.SharedEventListener,

    /// CPU jobs may outlive the forward arena. Only mapped storage crosses the signal.
    tap_stage_ext: *api.ExternalSlab,
    counts_stage_ext: *api.ExternalSlab,

    /// Monotonic signal counter for `ev_gpu_step` / `ev_cpu_ready`.
    next_seq: u64 = 0,
    next_seq_atomic: std.atomic.Value(u64) = .init(0),

    /// Per-(req_slot, sparse_layer) previous step's unique logical pages for zero-GPU Phase-1 prefetch.
    prev_pages_buf: []u32,
    prev_pages_len: []u32,
    prev_cap: u32,
    predict_scratch: []u32,

    /// Scratch buffers owned exclusively by the CPU listener thread (zero per-step heap allocs).
    dedup_pages: []u32,
    dedup_phys: []SlabId,
    dedup_remap: []u32,
    dedup_ht_keys: []u32,
    dedup_ht_vals: []u32,
    dedup_ht_gen: []u32,
    dedup_ht_mask: u32,
    dedup_epoch: u32 = 0,

    /// Per-(req_slot, sparse_layer) logical positions for multi-layer rollback coordination.
    layer_pos: [max_slots_cap][max_sparse_layers]usize = @splat(@splat(0)),
    layer_attached: [max_slots_cap][max_sparse_layers]bool = @splat(@splat(false)),
    pending_boundaries: [max_slots_cap][max_sparse_layers]PendingBoundary = @splat(@splat(.{})),
    slot_active: [max_slots_cap]bool = @splat(false),
    slot_gen: [max_slots_cap]u32 = @splat(0),

    /// FIFO job queue from inference thread -> CPU listener thread.
    q_mu: std.Io.Mutex = .init,
    q_cv: std.Io.Condition = .init,
    q_buf: [job_queue_cap]ResolveJob = @splat(.{}),
    q_head: usize = 0,
    q_tail: usize = 0,
    q_len: usize = 0,
    q_done_seq: u64 = 0,
    stop: bool = false,
    worker_busy: std.atomic.Value(bool) = .init(false),
    poisoned: std.atomic.Value(bool) = .init(false),

    /// Deferred `sealTail` queue for slabs written by an in-flight GPU `appendKvSlab`.
    seal_mu: std.Io.Mutex = .init,
    deferred_seals: [max_deferred_seals]DeferredSeal = @splat(.{}),
    deferred_seals_n: usize = 0,
    deferred_seals_count: std.atomic.Value(usize) = .init(0),

    /// Diagnostic counters.
    jobs_resolved: std.atomic.Value(u64) = .init(0),
    prefetches_issued: std.atomic.Value(u64) = .init(0),
    prefetches_skipped_expert: std.atomic.Value(u64) = .init(0),
    aborts: std.atomic.Value(u64) = .init(0),
    worker_errors: std.atomic.Value(u64) = .init(0),
    tl_signal_ts: [64]std.atomic.Value(u64) = @splat(.init(0)),
    tl_signal_seq: [64]std.atomic.Value(u64) = @splat(.init(0)),
    tl_signal_layer: [64]std.atomic.Value(i32) = @splat(.init(-1)),

    worker: ?std.Thread = null,

    fn io() std.Io {
        return std.Io.Threaded.global_single_threaded.io();
    }

    pub fn create(gpa: std.mem.Allocator, opts: RuntimeOptions) !*Runtime {
        if (opts.max_slots == 0 or opts.max_slots > max_slots_cap) return error.InvalidSlot;
        if (opts.geometry.offloaded_layers == 0 or opts.geometry.offloaded_layers > max_sparse_layers) return error.InvalidSlot;

        if (opts.kv_cfg.scheme == .sym_i8) return error.Step5OffloadSymI8Unsupported;
        const kv_bits: u8 = if (opts.kv_cfg.isQuant()) opts.kv_cfg.bits else 16;
        const layout = try SlabLayout.init(opts.cfg.num_attention_groups, opts.cfg.head_dim, kv_bits);
        if (layout.page_bytes != opts.geometry.page_bytes) return error.InvalidGeometry;

        const g_groups: u32 = opts.cfg.num_attention_groups;
        const stride_out: u32 = opts.cfg.sparse_config.topk + 1;
        const max_rows = @max(opts.max_window_rows, 1);
        const entries_per_window: u32 = g_groups * stride_out * max_rows;
        const max_fetch: u32 = @max(opts.geometry.max_unique_pages_per_window, entries_per_window);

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

        const phys_total_elems: usize = W_INFLIGHT * @as(usize, entries_per_window);
        const phys_bytes: usize = @max(phys_total_elems * @sizeOf(i32), 4096);
        const phys_slab_ext = try api.allocExternalSlab(phys_bytes);
        errdefer api.freeExternalSlab(phys_slab_ext);
        @memset(phys_slab_ext.bytes(), 0xFF);
        const tap_stage_ext = try api.allocExternalSlab(phys_bytes);
        errdefer api.freeExternalSlab(tap_stage_ext);
        const counts_stage_ext = try api.allocExternalSlab(@max(4096, phys_total_elems / stride_out * @sizeOf(i32)));
        errdefer api.freeExternalSlab(counts_stage_ext);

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
            .max_fetch = max_fetch,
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

        const prev_cap: u32 = @max(opts.geometry.max_unique_pages_per_window, g_groups * stride_out);
        const n_pairs: usize = @as(usize, opts.max_slots) * @as(usize, opts.geometry.offloaded_layers);
        const prev_pages_buf = try gpa.alloc(u32, n_pairs * prev_cap);
        errdefer gpa.free(prev_pages_buf);
        const prev_pages_len = try gpa.alloc(u32, n_pairs);
        errdefer gpa.free(prev_pages_len);
        @memset(prev_pages_len, 0);
        const predict_scratch = try gpa.alloc(u32, @min(@as(usize, prev_cap) * 2, @as(usize, max_fetch)));
        errdefer gpa.free(predict_scratch);

        const dedup_pages = try gpa.alloc(u32, max_fetch);
        errdefer gpa.free(dedup_pages);
        const dedup_phys = try gpa.alloc(SlabId, max_fetch);
        errdefer gpa.free(dedup_phys);
        const dedup_remap = try gpa.alloc(u32, entries_per_window);
        errdefer gpa.free(dedup_remap);

        var ht_cap: usize = 64;
        while (ht_cap < @as(usize, max_fetch) * 2) ht_cap *= 2;
        const dedup_ht_keys = try gpa.alloc(u32, ht_cap);
        errdefer gpa.free(dedup_ht_keys);
        const dedup_ht_vals = try gpa.alloc(u32, ht_cap);
        errdefer gpa.free(dedup_ht_vals);
        const dedup_ht_gen = try gpa.alloc(u32, ht_cap);
        errdefer gpa.free(dedup_ht_gen);
        @memset(dedup_ht_gen, 0);

        const self = try gpa.create(Runtime);
        errdefer gpa.destroy(self);
        self.* = .{
            .gpa = gpa,
            .cfg = opts.cfg,
            .kv_cfg = opts.kv_cfg,
            .geometry = opts.geometry,
            .layout = layout,
            .n_slabs = opts.n_slabs,
            .max_slots = opts.max_slots,
            .lru_headroom_slabs = opts.lru_headroom_slabs,
            .keep_unsealed_tails = opts.keep_unsealed_tails,
            .register_cooler_hooks = opts.register_cooler_hooks,
            .gov = gov,
            .slab_pool_ext = slab_pool_ext,
            .slab_pool_arr = slab_pool_arr,
            .phys_slab_ext = phys_slab_ext,
            .tap_stage_ext = tap_stage_ext,
            .counts_stage_ext = counts_stage_ext,
            .entries_per_window = entries_per_window,
            .stride_out = stride_out,
            .g_groups = g_groups,
            .manager = manager,
            .ev_gpu_step = ev_gpu_step,
            .ev_cpu_ready = ev_cpu_ready,
            .listener = listener,
            .prev_pages_buf = prev_pages_buf,
            .prev_pages_len = prev_pages_len,
            .prev_cap = prev_cap,
            .predict_scratch = predict_scratch,
            .dedup_pages = dedup_pages,
            .dedup_phys = dedup_phys,
            .dedup_remap = dedup_remap,
            .dedup_ht_keys = dedup_ht_keys,
            .dedup_ht_vals = dedup_ht_vals,
            .dedup_ht_gen = dedup_ht_gen,
            .dedup_ht_mask = @intCast(ht_cap - 1),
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

    /// Destroys the runtime, joining the listener thread and releasing all GPU slabs and hooks.
    pub fn deinit(self: *Runtime) void {
        // Keep abort callbacks live until the last GPU wait has retired.
        api.synchronize(api.stream()) catch {};
        if (self.register_cooler_hooks) self.cooler_hook.unregister();
        self.stopWorker();
        self.freeAllPendingBoundaries();
        self.manager.destroy();
        for (0..self.max_slots) |slot| self.setKvpPin(@intCast(slot), null);
        self.listener.deinit();
        self.ev_cpu_ready.release();
        self.ev_gpu_step.release();
        api.free(self.slab_pool_arr);
        api.freeExternalSlabNoSync(self.counts_stage_ext);
        api.freeExternalSlabNoSync(self.tap_stage_ext);
        api.freeExternalSlabNoSync(self.phys_slab_ext);
        api.freeExternalSlabNoSync(self.slab_pool_ext);
        api.synchronize(api.stream()) catch {};
        const gpa = self.gpa;
        gpa.free(self.prev_pages_buf);
        gpa.free(self.prev_pages_len);
        gpa.free(self.predict_scratch);
        gpa.free(self.dedup_pages);
        gpa.free(self.dedup_phys);
        gpa.free(self.dedup_remap);
        gpa.free(self.dedup_ht_keys);
        gpa.free(self.dedup_ht_vals);
        gpa.free(self.dedup_ht_gen);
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

    pub fn setKvpPin(self: *Runtime, slot: u8, pin: ?KvpPinGuard) void {
        const previous = self.kvp_pins[slot];
        self.kvp_pins[slot] = pin;
        if (previous) |old| old.unpin_fn(old.ctx, old.entry_id);
    }

    // ── Cooler ExternalEventAbort & Suspend Hooks ────────────────────────────────────────────────

    fn resetCallback(raw: ?*anyopaque) void {
        const self: *Runtime = @ptrCast(@alignCast(raw.?));
        if (self.poisoned.load(.acquire)) self.resetAfterAbort();
    }

    fn abortCallback(raw: *anyopaque, failed_seq: u64) void {
        const self: *Runtime = @ptrCast(@alignCast(raw));
        self.poisoned.store(true, .release);
        _ = self.aborts.fetchAdd(1, .acq_rel);
        self.manager.poison();
        // Advance ev_cpu_ready past all encoded waits immediately so flying GPU CBs complete
        // cleanly without waiting on Metal's 5-10s watchdog.
        const watermark = @max(failed_seq, self.next_seq_atomic.load(.acquire), self.ev_gpu_step.signaledValue(), self.ev_cpu_ready.signaledValue());
        self.ev_cpu_ready.setSignaledValue(watermark + 65536);
        self.listener.abort();
        const io_ = io();
        self.q_mu.lockUncancelable(io_);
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
        return self.manager.ringPtr().heldPins() > 0;
    }

    fn drainCallback(raw: *anyopaque) void {
        const self: *Runtime = @ptrCast(@alignCast(raw));
        self.flushEpoch(api.stream()) catch {};
    }

    /// Re-arms the runtime after an abort once the caller has synced/recovered the GPU queue.
    pub fn resetAfterAbort(self: *Runtime) void {
        const io_ = io();
        self.q_mu.lockUncancelable(io_);
        // Drop queued unstarted jobs and wait under `q_mu` until worker exits any in-progress fetch.
        self.q_head = 0;
        self.q_tail = 0;
        self.q_len = 0;
        while (self.worker_busy.load(.acquire)) {
            self.q_cv.waitTimeout(io_, &self.q_mu, .{ .duration = .{
                .raw = .fromNanoseconds(50 * std.time.ns_per_ms),
                .clock = .awake,
            } }) catch {};
        }
        for (0..self.max_slots) |slot| self.flushDeferredSealsForSlot(@intCast(slot), null, true);
        self.freeAllPendingBoundaries();
        self.manager.abort();
        // Shared events cannot move backwards, including after the abort wakeup.
        const base_seq = @max(self.next_seq, self.ev_gpu_step.signaledValue(), self.ev_cpu_ready.signaledValue()) + 1;
        self.next_seq = base_seq;
        self.next_seq_atomic.store(base_seq, .release);
        self.ev_gpu_step.setSignaledValue(base_seq);
        self.ev_cpu_ready.setSignaledValue(base_seq);
        self.worker_errors.store(0, .release);
        self.manager.ringPtr().reset(base_seq);
        self.listener.resetAbort();
        self.poisoned.store(false, .release);
        self.q_done_seq = base_seq;
        self.q_mu.unlock(io_);
    }

    // ── Concurrency / Live Hot-Reconfig Admission Gate ───────────────────────────────────────────

    /// Static D97 pin-headroom capacity check for live `reconfig_seats` (`step5/arch.zig:556`).
    /// Returns false (forcing reload) if `new_conc` exceeds the fixed `slab_pool`'s capacity.
    pub fn canAccommodateConcurrency(self: *const Runtime, new_conc: u32) bool {
        if (new_conc == 0 or new_conc > max_slots_cap) return false;
        if (new_conc > self.max_slots) return false;
        const required = self.geometry.requiredSlabs(new_conc, self.lru_headroom_slabs);
        return @as(u64, self.n_slabs) >= required;
    }

    /// Maximum concurrency statically supported by this fixed `slab_pool`.
    pub fn maxAdmittedConcurrency(self: *const Runtime) u32 {
        var admitted: u32 = 0;
        var c: u32 = 1;
        while (c <= self.max_slots) : (c += 1) {
            if (!self.canAccommodateConcurrency(c)) break;
            admitted = c;
        }
        return admitted;
    }

    /// Dynamic prefill span cap keeping the G-group query-tile union `<= 25%` of `N_SLABS`
    /// and within `max_window_rows` (`step5_forward.zig` prefill path).
    pub fn cappedPrefillSpan(self: *const Runtime, base_span: usize) usize {
        const quarter_slabs: usize = @max(@as(usize, self.n_slabs) / 4, 1);
        const per_tok_pages: usize = @max(@as(usize, self.g_groups) * @as(usize, self.stride_out), 1);
        const slab_cap_span: usize = @max(quarter_slabs / per_tok_pages, 1);
        const win_cap_span: usize = @max(@as(usize, self.entries_per_window) / per_tok_pages, 1);
        return @min(base_span, @min(slab_cap_span, win_cap_span));
    }

    // ── Request Lifecycle & Tail Slabs ───────────────────────────────────────────────────────────

    pub fn beginRequest(self: *Runtime, req_slot: u8, req_gen: u32, base: ?kv_offload.Manager.Base) !void {
        if (req_slot >= self.max_slots) return error.InvalidSlot;
        self.manager.beginRequest(req_slot, req_gen, base) catch |e| {
            if (!@import("build_options").test_seams) {
                @import("../log.zig").err("[kv-offload] beginRequest(slot={d}, gen={d}, dir={s}) failed: {s}\n", .{
                    req_slot, req_gen, self.manager.dir() orelse "<none>", @errorName(e),
                });
            }
            return e;
        };
        self.slot_active[req_slot] = true;
        self.slot_gen[req_slot] = req_gen;
        @memset(&self.layer_pos[req_slot], 0);
        const off_l: usize = self.geometry.offloaded_layers;
        for (0..off_l) |l| {
            self.prev_pages_len[@as(usize, req_slot) * off_l + l] = 0;
        }
    }

    pub fn endRequest(self: *Runtime, req_slot: u8, commit_entry: ?u64) !u64 {
        if (req_slot >= self.max_slots) return error.InvalidSlot;
        try self.flushEpoch(api.stream());
        self.freeSlotPendingBoundaries(req_slot);
        // When committing, seal any remaining deferred tail slabs so they flush into the sealed entry;
        // when discarding, release them without writing to SSD.
        self.flushDeferredSealsForSlot(req_slot, null, commit_entry == null);
        const result = self.manager.endRequest(req_slot, commit_entry);
        self.setKvpPin(req_slot, null);
        self.slot_active[req_slot] = false;
        @memset(&self.layer_pos[req_slot], 0);
        @memset(&self.layer_attached[req_slot], false);
        return result;
    }

    fn freeSlotPendingBoundaries(self: *Runtime, req_slot: u8) void {
        for (&self.pending_boundaries[req_slot]) |*pb| {
            if (pb.bytes) |b| self.gpa.free(b);
            pb.* = .{};
        }
    }

    fn freeAllPendingBoundaries(self: *Runtime) void {
        for (0..max_slots_cap) |slot| self.freeSlotPendingBoundaries(@intCast(slot));
    }

    pub fn attachLayer(self: *Runtime, req_slot: u8, sparse_layer: u8) void {
        if (req_slot < self.max_slots and sparse_layer < self.geometry.offloaded_layers) {
            self.layer_attached[req_slot][sparse_layer] = true;
        }
    }

    pub fn detachLayer(self: *Runtime, req_slot: u8, sparse_layer: u8) void {
        if (req_slot < self.max_slots and sparse_layer < self.geometry.offloaded_layers) {
            self.layer_attached[req_slot][sparse_layer] = false;
            self.layer_pos[req_slot][sparse_layer] = 0;
        }
    }

    pub fn noteLayerPos(self: *Runtime, req_slot: u8, sparse_layer: u8, pos: usize) void {
        if (req_slot < self.max_slots and sparse_layer < self.geometry.offloaded_layers) {
            self.layer_pos[req_slot][sparse_layer] = pos;
        }
    }

    pub fn allocTail(self: *Runtime, req_slot: u8, sparse_layer: u8, page_id: u32) !SlabId {
        return self.manager.allocTail(req_slot, sparse_layer, page_id);
    }

    pub fn sealTailNow(self: *Runtime, slab: SlabId) void {
        self.manager.sealTail(slab);
    }

    pub fn releaseTail(self: *Runtime, slab: SlabId) void {
        self.manager.releaseTail(slab);
    }

    /// Queues a completed tail slab to be sealed once `ev_gpu_step >= ready_seq` (guaranteeing
    /// `appendKvSlab`'s GPU writes have landed in `MTLStorageModeShared` before `pwrite` reads it).
    pub fn deferSeal(self: *Runtime, req_slot: u8, page_id: u32, slab: SlabId, ready_seq: u64) void {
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

    pub fn hasDeferredSeals(self: *Runtime, req_slot: u8) bool {
        if (self.deferred_seals_count.load(.acquire) == 0) return false;
        const io_ = io();
        self.seal_mu.lockUncancelable(io_);
        defer self.seal_mu.unlock(io_);
        for (self.deferred_seals[0..self.deferred_seals_n]) |ds| {
            if (ds.req_slot == req_slot) return true;
        }
        return false;
    }

    /// Flushes deferred seals for `req_slot` (caller must have synced GPU first).
    /// When `drop_from_page` is non-null, any slab with `page_id >= drop_from_page.?` is released
    /// (zero SSD writes) while older slabs are sealed.
    pub fn flushDeferredSealsForSlot(self: *Runtime, req_slot: u8, drop_from_page: ?u32, release_all: bool) void {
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

    /// Coordinates per-layer truncation & rollback across all attached sparse layers of `req_slot`:
    /// 1. Ensures GPU work touching `req_slot` is drained before mutating tail frames or `delta`.
    /// 2. Releases any tail frames above `new_pos` (and releases rolled-back deferred seals with 0 SSD writes).
    /// 3. If `new_pos % page_tokens != 0` and the boundary page is not already pinned in `tails`, hydrates
    ///    the boundary page from pool/delta/base into a temporary per-layer buffer BEFORE `manager.truncate`.
    /// 4. Once all attached sparse layers of `req_slot` have truncated to `<= new_pos`, invokes
    ///    `manager.truncate(req_slot, max_pages)` across all layers (preserving surviving `.pinned_tail` frames!)
    ///    and then allocates fresh pinned tail slabs for every layer's hydrated boundary buffer.
    pub fn truncateLayer(
        self: *Runtime,
        req_slot: u8,
        sparse_layer: u8,
        new_pos: usize,
        tails: *TailTracker,
        s: api.Stream,
    ) !void {
        if (req_slot >= self.max_slots) return error.InvalidSlot;
        try self.flushEpoch(s);

        const rsize: usize = self.geometry.page_tokens;
        const keep_pages: u32 = @intCast(new_pos / rsize);
        const rem: usize = new_pos % rsize;
        const drop_from: u32 = if (rem == 0) keep_pages else keep_pages + 1;

        // Drop deferred seals for rolled-back pages without sealing to SSD; seal older ready pages.
        self.flushDeferredSealsForSlot(req_slot, drop_from, false);

        // Release tail frames strictly past the target page (or >= keep_pages when aligned).
        var i: usize = 0;
        while (i < tails.len) {
            const f = tails.frames[i];
            const drop = if (rem == 0) f.page_id >= keep_pages else f.page_id > keep_pages;
            if (drop) {
                const removed = tails.orderedRemove(i);
                self.manager.releaseTail(removed.slab);
            } else {
                i += 1;
            }
        }

        // If rolling back into a partial boundary page not currently pinned as a tail frame,
        // hydrate its bytes BEFORE `manager.truncate` drops `pool`/`delta` entries >= `keep_pages`.
        if (rem > 0 and tails.find(keep_pages) == null) {
            const tmp = try self.gpa.alloc(u8, self.geometry.page_bytes);
            errdefer self.gpa.free(tmp);
            const hydrated = try self.manager.hydrateBoundary(req_slot, sparse_layer, keep_pages, tmp);
            if (hydrated != .absent) {
                const pb = &self.pending_boundaries[req_slot][sparse_layer];
                if (pb.bytes) |old| self.gpa.free(old);
                pb.* = .{
                    .page_id = keep_pages,
                    .bytes = tmp,
                    .tails = tails,
                };
            } else {
                self.gpa.free(tmp);
            }
        }

        self.layer_pos[req_slot][sparse_layer] = new_pos;

        // Truncate `manager` once every attached sparse layer of `req_slot` is at or below `new_pos`.
        var all_at_or_below = true;
        var max_pages: u32 = keep_pages;
        for (0..self.geometry.offloaded_layers) |l| {
            if (!self.layer_attached[req_slot][l]) continue;
            const lp = self.layer_pos[req_slot][l];
            if (lp > new_pos) {
                all_at_or_below = false;
                break;
            }
            max_pages = @max(max_pages, @as(u32, @intCast(lp / rsize)));
        }
        if (all_at_or_below) {
            _ = try self.manager.truncate(req_slot, max_pages);
            // Re-materialize hydrated boundary pages into fresh pinned tail frames now that old
            // resident/dirty copies >= `max_pages` have been unhashed by `manager.truncate`.
            for (0..self.geometry.offloaded_layers) |l| {
                const pb = &self.pending_boundaries[req_slot][l];
                const buf = pb.bytes orelse continue;
                defer {
                    self.gpa.free(buf);
                    pb.* = .{};
                }
                const slab = try self.manager.allocTail(req_slot, @intCast(l), pb.page_id);
                errdefer self.manager.releaseTail(slab);
                @memcpy(self.manager.poolPtr().slabBytes(slab), buf);
                try pb.tails.?.append(.{ .page_id = pb.page_id, .slab = slab, .write_seq = 0 });
            }
        }
    }

    /// Hydrates the partial boundary page of `(req_slot, sparse_layer)` after a Two-FD Base+Delta restore
    /// into a pinned tail slab inside `slab_pool` and appends it to `tails`.
    pub fn hydrateBoundaryTail(
        self: *Runtime,
        req_slot: u8,
        sparse_layer: u8,
        page_id: u32,
        tails: *TailTracker,
    ) !bool {
        if (tails.find(page_id) != null) return true;
        // Hydrate BEFORE `allocTail` so `pool.lookupPin` cannot alias the freshly allocated empty tail slab.
        const tmp = try self.gpa.alloc(u8, self.geometry.page_bytes);
        defer self.gpa.free(tmp);
        const h = try self.manager.hydrateBoundary(req_slot, sparse_layer, page_id, tmp);
        if (h == .absent) return false;
        const slab = try self.manager.allocTail(req_slot, sparse_layer, page_id);
        errdefer self.manager.releaseTail(slab);
        @memcpy(self.manager.poolPtr().slabBytes(slab), tmp);
        try tails.append(.{ .page_id = page_id, .slab = slab, .write_seq = 0 });
        return true;
    }

    // ── Encode-Ahead GPU <-> CPU Window Resolution ───────────────────────────────────────────────

    /// Enqueues a single- or multi-request resolution job after `ExactIndexer` wrote `tap_arr`/`counts_arr`,
    /// emits `api.encodeExternalSignal(ev_gpu_step, seq)`, and returns wrapped `phys_arr` views over `phys_slab`.
    /// Strict no-op during `plan.Mode.dry` (`api.core_mod.dryOn()`).
    pub fn scheduleResolve(self: *Runtime, reqs: []const ResolveReq) !ResolvedWindow {
        if (reqs.len == 0 or reqs.len > max_joined_reqs) return error.InvalidSlot;
        var out: ResolvedWindow = .{ .n_reqs = @intCast(reqs.len) };
        errdefer out.deinit();

        if (api.core_mod.dryOn()) {
            // Strict dry-mode no-op: return valid shaped views over slot 0 without signaling GPU/CPU.
            var elem_off: u32 = 0;
            for (reqs, 0..) |r, i| {
                const rows_g: c_int = @intCast(self.g_groups * r.rows);
                const cols: c_int = @intCast(self.stride_out);
                const byte_off = @as(usize, elem_off) * @sizeOf(i32);
                out.phys_arrs[i] = try api.wrapExternalSlab(self.phys_slab_ext, byte_off, &.{ rows_g, cols }, .int32);
                elem_off += self.g_groups * r.rows * self.stride_out;
            }
            return out;
        }

        if (self.poisoned.load(.acquire)) return error.Poisoned;

        var job: ResolveJob = .{ .n_reqs = @intCast(reqs.len) };
        var elem_off: u32 = 0;
        for (reqs, 0..) |r, i| {
            const elems: u32 = self.g_groups * r.rows * self.stride_out;
            if (elem_off + elems > self.entries_per_window) return error.TooManyPhys;

            if (api.size(r.tap_arr) != elems or api.size(r.counts_arr) != self.g_groups * r.rows) return error.InvalidShape;
            job.reqs[i] = .{
                .req_slot = r.req_slot,
                .sparse_layer = r.sparse_layer,
                .rows = r.rows,
                .page_count = r.page_count,
                .tap_elems = elems,
                .counts_elems = self.g_groups * r.rows,
                .phys_elem_offset = elem_off,
            };
            elem_off += elems;
        }

        // 2. Acquire the next window slot from `W_INFLIGHT = 32` (blocks only if all 32 windows are in flight).
        const win_slot = try self.manager.ringPtr().acquire(10_000 * std.time.ns_per_ms);
        errdefer abortCallback(self, 0);
        const win_idx = win_slot.index;

        // 3. Wrap output `phys_slab` views BEFORE committing the ring slot or bumping `next_seq`.
        const win_base_elems: usize = @as(usize, win_idx) * @as(usize, self.entries_per_window);
        for (reqs, 0..) |r, i| {
            const byte_off = (win_base_elems + job.reqs[i].phys_elem_offset) * @sizeOf(i32);
            const count_off = byte_off / self.stride_out;
            const taps = try api.wrapExternalSlab(self.tap_stage_ext, byte_off, api.getShape(r.tap_arr), .int32);
            defer api.free(taps);
            const counts = try api.wrapExternalSlab(self.counts_stage_ext, count_off, api.getShape(r.counts_arr), .int32);
            defer api.free(counts);
            try api.copyInto(taps, r.tap_arr);
            try api.copyInto(counts, r.counts_arr);
            job.reqs[i].tap_ptr = @intFromPtr(self.tap_stage_ext.ptr) + byte_off;
            job.reqs[i].counts_ptr = @intFromPtr(self.counts_stage_ext.ptr) + count_off;
            out.phys_arrs[i] = try api.wrapExternalSlab(
                self.phys_slab_ext,
                byte_off,
                &.{ @intCast(self.g_groups * r.rows), @intCast(self.stride_out) },
                .int32,
            );
        }

        // 4. Commit ring slot, enqueue job, and emit `ev_gpu_step = seq`.
        const seq = self.next_seq + 1;
        // Pins taken for window `seq` remain pinned until `ev_gpu_step` reaches `seq + 1`
        // (guaranteed strictly after Encoder 2 of this layer finishes on the FIFO GPU queue).
        try self.manager.ringPtr().commit(win_slot, seq, seq + 1);
        self.next_seq = seq;
        self.next_seq_atomic.store(seq, .release);

        job.seq = seq;
        job.win_idx = win_idx;
        job.win_slot = win_slot;
        out.seq = seq;
        out.win_idx = win_idx;

        // Publish job to CPU listener BEFORE encoding `ev_gpu_step` so the worker never misses it.
        try self.enqueueJob(job);
        // Commit `ExactIndexer` CB with `ev_gpu_step = seq`; on failure `errdefer abortCallback` wakes worker immediately.
        try api.encodeExternalSignal(self.ev_gpu_step, seq);
        return out;
    }

    /// Dual-path GPU wait for `ev_cpu_ready >= win.seq` preserving Encoder 1 overlap:
    /// - Metal 4 (default): commits `CB_a` (Encoder 1) and queues `waitForEvent` on `CB_b`.
    /// - Metal 3: flushes Encoder 1, updates `mid_fence`, ends Encoder 1, encodes same-CB wait.
    /// Strict no-op during `plan.Mode.dry`.
    pub fn waitReady(self: *Runtime, win: *const ResolvedWindow) !void {
        if (api.core_mod.dryOn() or win.seq == 0) return;
        if (self.poisoned.load(.acquire)) return error.Poisoned;
        const tl_on = timeline.enabled();
        const tl_t0 = if (tl_on) timeline.nowNs() else 0;
        try api.flushEncoderAndWaitEvent(self.ev_cpu_ready, win.seq);
        if (tl_on) {
            const tl_end = timeline.nowNs();
            const idx = win.seq & 63;
            const matched = self.tl_signal_seq[idx].load(.acquire) == win.seq;
            const sig_ts: ?u64 = if (matched) self.tl_signal_ts[idx].load(.monotonic) else null;
            const layer_id: i32 = if (matched) self.tl_signal_layer[idx].load(.monotonic) else -1;
            const dur = if (tl_end > tl_t0) tl_end - tl_t0 else 0;
            timeline.recordKvWaitReady(tl_t0, dur, layer_id, sig_ts);
        }
        if (self.poisoned.load(.acquire)) return error.Poisoned;
    }

    /// Emits a barrier signal `ev_gpu_step` + syncs the GPU + waits for the CPU listener to
    /// observe it, draining all held window pins and ready deferred seals to 0.
    pub fn flushEpoch(self: *Runtime, s: api.Stream) !void {
        if (api.core_mod.dryOn()) return;
        if (self.poisoned.load(.acquire)) {
            try api.synchronize(s);
            return;
        }
        const seq = self.next_seq + 1;
        try self.enqueueJob(.{ .seq = seq, .drain_only = true });
        self.next_seq = seq;
        self.next_seq_atomic.store(seq, .release);
        api.encodeExternalSignal(self.ev_gpu_step, seq) catch |e| {
            abortCallback(self, seq);
            return e;
        };
        try api.synchronize(s);
        // Wait for CPU listener to finish observing `seq` (and unpinning all windows <= seq).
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
        if (self.worker_errors.load(.acquire) != 0) return error.Step5OffloadWorkerError;
        if (timeline.enabled()) timeline.recordKvPoolSnapshot(-1, self.manager.poolPtr().traceSnap());
    }

    pub fn stats(self: *Runtime) kv_offload.OffloadStats {
        return self.manager.stats();
    }

    pub fn counters(self: *const Runtime) RuntimeCounters {
        return .{
            .jobs_resolved = self.jobs_resolved.load(.acquire),
            .prefetches_issued = self.prefetches_issued.load(.acquire),
            .prefetches_skipped_expert = self.prefetches_skipped_expert.load(.acquire),
            .aborts = self.aborts.load(.acquire),
            .worker_errors = self.worker_errors.load(.acquire),
        };
    }

    fn enqueueJob(self: *Runtime, job: ResolveJob) !void {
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

    // ── CPU Listener & Resolver Thread ───────────────────────────────────────────────────────────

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

    fn processJob(self: *Runtime, job: ResolveJob) void {
        // Hybrid 50 us spin + zero-CPU MTLSharedEventListener blocking wait with instant abort wake.
        const outcome = self.listener.waitHybrid(self.ev_gpu_step, job.seq, api.SharedEvent.default_spin_us, 10_000);
        if (outcome != .signaled) {
            if (!self.poisoned.load(.acquire)) {
                _ = self.worker_errors.fetchAdd(1, .acq_rel);
            }
            // Unblock any GPU wait on `job.seq` so Metal never hangs.
            self.ev_cpu_ready.setSignaledValue(job.seq);
            return;
        }

        // (A) Lock-free unpin of prior completed windows & seal any ready deferred tail slabs.
        self.manager.ringPtr().observeGpuStep(job.seq);
        self.drainReadyDeferredSeals(job.seq);

        if (job.drain_only) return;

        // (B) Resolve tap_ids -> LRU + P0 pread-W16 residual misses -> write remapped phys_ids[w].
        const tl_on = timeline.enabled();
        const tl_t0 = if (tl_on) timeline.nowNs() else 0;
        const phys_all: [*]i32 = @ptrCast(@alignCast(self.phys_slab_ext.ptr));
        const win_base: usize = @as(usize, job.win_idx) * @as(usize, self.entries_per_window);

        var ok = true;
        var job_hits_tl: u64 = 0;
        var job_misses_tl: u64 = 0;
        for (job.reqs[0..job.n_reqs]) |r| {
            const fres = self.resolveOneReq(r, phys_all + win_base + r.phys_elem_offset, job.win_slot) catch {
                _ = self.worker_errors.fetchAdd(1, .acq_rel);
                ok = false;
                break;
            };
            job_hits_tl += fres.hits;
            job_misses_tl += fres.misses;
        }

        if (!ok) {
            self.poisoned.store(true, .release);
            self.manager.poison();
        }
        // (C) Signal GPU Encoder 2 unconditionally (even on error, so Metal never hangs!).
        self.ev_cpu_ready.setSignaledValue(job.seq);
        if (tl_on) {
            const tl_sig_ts = timeline.nowNs();
            const layer_id: i32 = if (job.n_reqs > 0) @intCast(job.reqs[0].sparse_layer) else -1;
            const idx = job.seq & 63;
            self.tl_signal_ts[idx].store(tl_sig_ts, .monotonic);
            self.tl_signal_layer[idx].store(layer_id, .monotonic);
            self.tl_signal_seq[idx].store(job.seq, .release);
            const dur = if (tl_sig_ts > tl_t0) tl_sig_ts - tl_t0 else 0;
            timeline.recordKvResolve(tl_t0, dur, layer_id, false, job_hits_tl, job_misses_tl, tl_sig_ts);
            if (job.n_reqs > 0 and job.reqs[0].sparse_layer + 1 == self.geometry.offloaded_layers) {
                timeline.recordKvPoolSnapshot(layer_id, self.manager.poolPtr().traceSnap());
            }
        }
        _ = self.jobs_resolved.fetchAdd(1, .acq_rel);

        if (!ok or self.poisoned.load(.acquire)) return;

        // (D) Zero-GPU-cost Phase-1 host-predictive prefetch for next sparse layer (skipped when expert_io active!).
        if (self.gov.expert_active.load(.acquire) > 0) {
            _ = self.prefetches_skipped_expert.fetchAdd(1, .acq_rel);
            if (tl_on) {
                const layer_id: i32 = if (job.n_reqs > 0) @intCast(job.reqs[0].sparse_layer) else -1;
                timeline.recordKvP1Prefetch(timeline.nowNs(), 0, layer_id, 0, 0, self.manager.devLabel(), "expert_active");
            }
            return;
        }
        const off_l: usize = self.geometry.offloaded_layers;
        if (off_l <= 1) return;
        for (job.reqs[0..job.n_reqs]) |r| {
            const next_layer: u8 = @intCast((@as(usize, r.sparse_layer) + 1) % off_l);
            const idx = @as(usize, r.req_slot) * off_l + next_layer;
            const prev_n = self.prev_pages_len[idx];
            if (prev_n == 0) continue;
            const prev_slice = self.prev_pages_buf[idx * self.prev_cap ..][0..prev_n];
            const n_pred = kv_offload.hostPredict(prev_slice, r.page_count, self.predict_scratch);
            if (n_pred == 0) continue;
            _ = self.manager.prefetch(r.req_slot, next_layer, self.predict_scratch[0..n_pred]) catch continue;
            _ = self.prefetches_issued.fetchAdd(1, .acq_rel);
        }
    }

    inline fn nextDedupEpoch(self: *Runtime) u32 {
        self.dedup_epoch +%= 1;
        if (self.dedup_epoch == 0) {
            @memset(self.dedup_ht_gen, 0);
            self.dedup_epoch = 1;
        }
        return self.dedup_epoch;
    }

    const Vec8I32 = @Vector(8, i32);
    const Vec8U32 = @Vector(8, u32);

    fn resolveOneReq(self: *Runtime, r: QueuedReq, phys_dst: [*]i32, win_slot: ?*kv_offload.window.Slot) !kv_offload.FetchResult {
        const tap_src: [*]const i32 = @ptrFromInt(r.tap_ptr);
        const counts_src: [*]const i32 = @ptrFromInt(r.counts_ptr);
        const rows_g: usize = @as(usize, self.g_groups) * @as(usize, r.rows);
        const stride: usize = self.stride_out;

        // 1. Deduplicate all valid logical region IDs across `G * rows` using O(1) epoch-stamped table + SIMD extract.
        const epoch = self.nextDedupEpoch();
        var n_unique: u32 = 0;
        const mask = self.dedup_ht_mask;
        const sentinel = std.math.maxInt(u32);
        const zero_i: Vec8I32 = @splat(0);
        const low24_u: Vec8U32 = @splat(0x00FF_FFFF);
        const hi8_u: Vec8U32 = @splat(0xFF00_0000);
        const sent_v: Vec8U32 = @splat(sentinel);
        const neg1_v: Vec8I32 = @splat(-1);

        for (0..rows_g) |row| {
            const row_off = row * stride;
            const cnt_raw = counts_src[row];
            const cnt: usize = if (cnt_raw <= 0) 0 else @min(@as(usize, @intCast(cnt_raw)), stride);
            var c: usize = 0;
            while (c + 8 <= cnt) : (c += 8) {
                if (c + 24 <= cnt) {
                    @prefetch(&tap_src[row_off + c + 16], .{ .rw = .read, .locality = 1 });
                }
                const entries_v: Vec8I32 = tap_src[row_off + c ..][0..8].*;
                const valid_v = entries_v >= zero_i;
                const regs_v: Vec8U32 = @as(Vec8U32, @bitCast(entries_v)) & low24_u;
                const valid_arr: [8]bool = valid_v;
                const reg_arr: [8]u32 = regs_v;
                inline for (0..8) |k| {
                    if (k + 2 < 8 and valid_arr[k + 2]) {
                        const pf_slot = (reg_arr[k + 2] *% 0x9E37_79B1) & mask;
                        @prefetch(&self.dedup_ht_gen[pf_slot], .{ .rw = .read, .locality = 3 });
                    }
                    if (!valid_arr[k]) {
                        self.dedup_remap[row_off + c + k] = sentinel;
                    } else {
                        const reg = reg_arr[k];
                        var slot = (reg *% 0x9E37_79B1) & mask;
                        while (true) {
                            if (self.dedup_ht_gen[slot] != epoch) {
                                if (n_unique >= self.dedup_pages.len) return error.TooManyMisses;
                                self.dedup_ht_gen[slot] = epoch;
                                self.dedup_ht_keys[slot] = reg;
                                self.dedup_ht_vals[slot] = n_unique;
                                self.dedup_pages[n_unique] = reg;
                                self.dedup_remap[row_off + c + k] = n_unique;
                                n_unique += 1;
                                break;
                            }
                            if (self.dedup_ht_keys[slot] == reg) {
                                self.dedup_remap[row_off + c + k] = self.dedup_ht_vals[slot];
                                break;
                            }
                            slot = (slot + 1) & mask;
                        }
                    }
                }
            }
            while (c < cnt) : (c += 1) {
                const entry = tap_src[row_off + c];
                const reg = extractLogicalRegion(entry) orelse {
                    self.dedup_remap[row_off + c] = sentinel;
                    continue;
                };
                var slot = (reg *% 0x9E37_79B1) & mask;
                while (true) {
                    if (self.dedup_ht_gen[slot] != epoch) {
                        if (n_unique >= self.dedup_pages.len) return error.TooManyMisses;
                        self.dedup_ht_gen[slot] = epoch;
                        self.dedup_ht_keys[slot] = reg;
                        self.dedup_ht_vals[slot] = n_unique;
                        self.dedup_pages[n_unique] = reg;
                        self.dedup_remap[row_off + c] = n_unique;
                        n_unique += 1;
                        break;
                    }
                    if (self.dedup_ht_keys[slot] == reg) {
                        self.dedup_remap[row_off + c] = self.dedup_ht_vals[slot];
                        break;
                    }
                    slot = (slot + 1) & mask;
                }
            }
            if (cnt < stride) {
                @memset(self.dedup_remap[row_off + cnt .. row_off + stride], sentinel);
            }
        }

        // 2. Pin hits + batch P0 pread-W16 misses into `slab_pool`.
        var fres: kv_offload.FetchResult = .{};
        if (n_unique > 0) {
            fres = try self.manager.fetch(
                r.req_slot,
                r.sparse_layer,
                self.dedup_pages[0..n_unique],
                self.dedup_phys[0..n_unique],
                win_slot,
            );
        }

        // 3. Write remapped physical entries via 8-wide `@Vector` SIMD preserving `-1` sentinel and `valid_tokens << 24`.
        for (0..rows_g) |row| {
            const row_off = row * stride;
            const cnt_raw = counts_src[row];
            const cnt: usize = if (cnt_raw <= 0) 0 else @min(@as(usize, @intCast(cnt_raw)), stride);
            var c: usize = 0;
            while (c + 8 <= cnt) : (c += 8) {
                const idx = row_off + c;
                if (c + 24 <= cnt) {
                    @prefetch(&self.dedup_remap[idx + 16], .{ .rw = .read, .locality = 1 });
                    @prefetch(&phys_dst[idx + 16], .{ .rw = .write, .locality = 0 });
                }
                const uids: Vec8U32 = self.dedup_remap[idx..][0..8].*;
                const orig_i: Vec8I32 = tap_src[idx..][0..8].*;
                const orig_u: Vec8U32 = @bitCast(orig_i);
                const is_bad = (uids == sent_v) | (orig_i < zero_i);
                const uid_arr: [8]u32 = uids;
                var slab_arr: [8]u32 = undefined;
                inline for (0..8) |k| {
                    const u = uid_arr[k];
                    slab_arr[k] = if (u == sentinel) 0 else self.dedup_phys[u];
                }
                const packed_u: Vec8U32 = (@as(Vec8U32, slab_arr) & low24_u) | (orig_u & hi8_u);
                const packed_i: Vec8I32 = @bitCast(packed_u);
                phys_dst[idx..][0..8].* = @select(i32, is_bad, neg1_v, packed_i);
            }
            while (c < cnt) : (c += 1) {
                const idx = self.dedup_remap[row_off + c];
                if (idx == sentinel) {
                    phys_dst[row_off + c] = -1;
                } else {
                    phys_dst[row_off + c] = repackPhysicalEntry(tap_src[row_off + c], self.dedup_phys[idx]);
                }
            }
            if (cnt < stride) {
                @memset(phys_dst[row_off + cnt .. row_off + stride], -1);
            }
        }

        // 4. Record unique logical IDs as `prev_step(t, layer)` for next step's Phase-1 host prefetch.
        const off_l: usize = self.geometry.offloaded_layers;
        const hist_idx = @as(usize, r.req_slot) * off_l + r.sparse_layer;
        const save_n: u32 = @min(n_unique, self.prev_cap);
        @memcpy(self.prev_pages_buf[hist_idx * self.prev_cap ..][0..save_n], self.dedup_pages[0..save_n]);
        self.prev_pages_len[hist_idx] = save_n;
        return fres;
    }
};

// ── Per-Model Runtime Registry (avoids mutating Trunk / step5_model.Model layout) ────────────────

const ModelSlot = struct {
    key: usize = 0,
    rt: ?*Runtime = null,
};

var model_reg_mu: std.Io.Mutex = .init;
var model_reg: [16]ModelSlot = @splat(.{});

fn regIo() std.Io {
    return std.Io.Threaded.global_single_threaded.io();
}

pub fn registerForModel(model_ptr: *const anyopaque, rt: *Runtime) !void {
    const key = @intFromPtr(model_ptr);
    const io_ = regIo();
    model_reg_mu.lockUncancelable(io_);
    defer model_reg_mu.unlock(io_);
    for (&model_reg) |*slot| {
        if (slot.key == key) {
            slot.rt = rt;
            return;
        }
    }
    for (&model_reg) |*slot| {
        if (slot.rt == null) {
            slot.key = key;
            slot.rt = rt;
            return;
        }
    }
    return error.OutOfMemory;
}

pub fn runtimeForModel(model_ptr: *const anyopaque) ?*Runtime {
    const key = @intFromPtr(model_ptr);
    const io_ = regIo();
    model_reg_mu.lockUncancelable(io_);
    defer model_reg_mu.unlock(io_);
    for (&model_reg) |*slot| {
        if (slot.key == key and slot.rt != null) return slot.rt;
    }
    return null;
}

pub fn unregisterForModel(model_ptr: *const anyopaque) ?*Runtime {
    const key = @intFromPtr(model_ptr);
    const io_ = regIo();
    model_reg_mu.lockUncancelable(io_);
    defer model_reg_mu.unlock(io_);
    for (&model_reg) |*slot| {
        if (slot.key == key and slot.rt != null) {
            const rt = slot.rt;
            slot.* = .{};
            return rt;
        }
    }
    return null;
}

// ── Request Attachment & `.kvp` Sidecar Helpers (Single-Owner in `step5_forward.o`) ──────────────

/// Attaches every sparse layer of `req` to `rt` under `req_slot`, starting the slot if inactive.
pub fn attachRequestOffload(req: *types.Request, rt: *Runtime, req_slot: u8) !void {
    const step5_store = @import("step5_store.zig");
    if (req_slot >= rt.max_slots) return error.InvalidSlot;
    if (!rt.slot_active[req_slot]) {
        const next_gen = rt.slot_gen[req_slot] +% 1;
        try rt.beginRequest(req_slot, if (next_gen == 0) 1 else next_gen, null);
    }
    var ord: u8 = 0;
    for (0..req.num_layers) |l| {
        if (!req.config.isSparseLayer(l)) continue;
        defer ord += 1;
        if (req.state[l] == .dsa) {
            step5_store.dsaAttachOffload(&req.state[l].dsa, rt, req_slot, ord);
        }
    }
}

pub fn attachModelRequests(m: *types.Model, rt: *Runtime) !void {
    if (m.seats.len == 0) {
        try attachRequestOffload(&m.own, rt, 0);
        return;
    }
    for (m.seats, 0..) |*seat, i| {
        if (i >= rt.max_slots) break;
        try attachRequestOffload(&seat.req, rt, @intCast(i));
    }
}

fn unpinKvpBridge(ctx: ?*anyopaque, entry_id: u64) callconv(.c) void {
    types.callUpper("unpinKvp", .{ ctx, entry_id });
}

pub fn snapshotRequest(m: *types.Model, tier_root: []const u8, id: u64, pos: usize) !bool {
    const rt = runtimeForModel(m) orelse return false;
    const r = m.req();
    const slot = r.seat orelse 0;
    if (pos == 0 or pos > r.pos or slot >= rt.max_slots or !rt.slot_active[slot]) return false;
    try snapshotSlot(rt, tier_root, slot, id, pos);
    return true;
}

fn snapshotSlot(rt: *Runtime, tier_root: []const u8, slot: u8, id: u64, pos: usize) !void {
    const Store = @import("../kv_offload_client.zig").store.Store;
    try rt.flushEpoch(api.stream());
    const g = rt.geometry;
    const pages: u32 = @intCast((pos + g.page_tokens - 1) / g.page_tokens);
    var store = try Store.open(rt.gpa, tier_root, .{
        .page_bytes = g.page_bytes,
        .layers = g.offloaded_layers,
        .max_pages = pages,
        .gov = rt.gov,
        .live_instance_id = @import("../kv_offload_client.zig").store.nextLiveInstanceId(),
    });
    defer store.close();
    const delta = try store.createDelta(std.math.maxInt(u8), 1, null, 0);
    defer if (delta.sealed) delta.destroy() else delta.abandon();
    const batch = 16;
    const scratch = try rt.gpa.alloc(u8, batch * @as(usize, g.page_bytes));
    defer rt.gpa.free(scratch);
    var bufs: [batch][]const u8 = undefined;
    var crcs: [batch]u32 = undefined;
    for (0..g.offloaded_layers) |l| {
        if (rt.layer_pos[slot][l] < pos) return error.Step5PointMismatch;
        var first: u32 = 0;
        while (first < pages) {
            const n = @min(pages - first, batch);
            for (0..n) |i| {
                const dst = scratch[i * g.page_bytes ..][0..g.page_bytes];
                if (try rt.manager.hydrateBoundary(slot, @intCast(l), first + @as(u32, @intCast(i)), dst) == .absent) return error.PageNotOnDisk;
                bufs[i] = dst;
            }
            const result = try delta.appendPages(bufs[0..n], crcs[0..n], true);
            if (result.written != n) return error.IoFailed;
            for (0..n) |i| delta.commit(@intCast(l), first + @as(u32, @intCast(i)), result.first_file_idx + @as(u32, @intCast(i)), crcs[i]);
            first += n;
        }
    }
    _ = try delta.seal(id);
}

pub fn restoreSidecar(m: *types.Model, kvp_dir: []const u8, tier_ctx: ?*anyopaque, id: u64, pos: usize, out_pin_owned: *bool) !bool {
    const Store = @import("../kv_offload_client.zig").store.Store;
    const rt = runtimeForModel(m) orelse return false;
    const slot = m.restored_offload_slot orelse return false;
    m.restored_offload_slot = null;
    if (slot >= rt.max_slots or !rt.slot_active[slot]) return false;
    const r = if (m.serves_requests) blk: {
        if (slot >= m.seats.len) return false;
        break :blk m.seats[slot].holder orelse return false;
    } else m.req();
    if (r.pos != pos or pos == 0) return false;
    errdefer {
        r.reset();
        _ = rt.endRequest(slot, null) catch {};
    }
    const base = try Store.openBaseAtDir(rt.gpa, kvp_dir, id);
    var base_owned = true;
    errdefer if (base_owned) base.close();
    const g = rt.geometry;
    if (base.page_bytes != g.page_bytes or base.layers != g.offloaded_layers) return error.InvalidGeometry;
    const full: u32 = @intCast(pos / g.page_tokens);
    const partial = pos % g.page_tokens != 0;
    for (0..g.offloaded_layers) |l| {
        for (0..full + @as(u32, @intFromBool(partial))) |p| {
            if (base.locate(@intCast(l), @intCast(p)) == null) return error.PageNotOnDisk;
        }
    }
    const limits: [max_sparse_layers]u32 = @splat(full);
    try rt.manager.attachExternalBase(slot, base, limits[0..g.offloaded_layers]);
    base_owned = false;
    rt.setKvpPin(slot, .{ .ctx = tier_ctx, .entry_id = id, .unpin_fn = unpinKvpBridge });
    out_pin_owned.* = true;
    for (r.state[0..r.num_layers], 0..) |*st, l| {
        if (!r.config.isSparseLayer(l)) continue;
        const off = if (st.dsa.offload) |*o| o else return error.Step5OffloadInactive;
        if (off.req_slot != slot or @as(*Runtime, @ptrCast(@alignCast(off.rt))) != rt) return error.InvalidSlot;
        if (partial and !try rt.hydrateBoundaryTail(slot, off.sparse_layer, full, &off.tails)) return error.PageNotOnDisk;
        rt.noteLayerPos(slot, off.sparse_layer, pos);
    }
    return true;
}

pub fn commitOffloadKvp(
    rt: *Runtime,
    states: []types.LayerState,
    cfg: *const step5_config.Config,
    req_slot: u8,
    entry_id: u64,
    s: api.Stream,
) !u64 {
    const step5_store = @import("step5_store.zig");
    for (states, 0..) |*st, l| {
        if (!cfg.isSparseLayer(l)) continue;
        if (st.* == .dsa) {
            if (st.dsa.offload) |off| {
                if (@as(*Runtime, @ptrCast(@alignCast(off.rt))) == rt and off.req_slot == req_slot) {
                    try step5_store.dsaSealAllTails(&st.dsa, s);
                }
            }
        }
    }
    return rt.endRequest(req_slot, entry_id);
}

pub fn restoreOffloadKvp(
    rt: *Runtime,
    states: []types.LayerState,
    cfg: *const step5_config.Config,
    req_slot: u8,
    req_gen: u32,
    entry_id: u64,
    prefix_tokens: usize,
    out_pages: *u32,
    out_hydrated: *u32,
) !void {
    const step5_store = @import("step5_store.zig");
    const rsize: usize = rt.geometry.page_tokens;
    const prefix_pages: u32 = @intCast(prefix_tokens / rsize);
    const rem: usize = prefix_tokens % rsize;

    try rt.beginRequest(req_slot, req_gen, .{
        .entry_id = entry_id,
        .prefix_pages = prefix_pages,
    });
    errdefer _ = rt.endRequest(req_slot, null) catch {};

    var hydrated: u32 = 0;
    var ord: u8 = 0;
    for (states, 0..) |*st, l| {
        if (!cfg.isSparseLayer(l)) continue;
        defer ord += 1;
        if (st.* != .dsa) continue;
        step5_store.dsaAttachOffload(&st.dsa, rt, req_slot, ord);
        st.dsa.pos = prefix_tokens;
        rt.noteLayerPos(req_slot, ord, prefix_tokens);
        if (rem > 0) {
            if (try rt.hydrateBoundaryTail(req_slot, ord, prefix_pages, &st.dsa.offload.?.tails)) {
                hydrated += 1;
            }
        }
    }
    out_pages.* = prefix_pages;
    out_hydrated.* = hydrated;
}
