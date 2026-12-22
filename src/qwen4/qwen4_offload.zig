//! Qwen4 (QSA + MTP head + Looped) SSD KV-offload runtime: QSA slab layout, multi-request
//! resolve, Early-Residual Lookahead, and dedicated Phase-1 prefetch over the shared
//! `src/arch/kv_offload.zig` runtime core (`OffloadEngine`, `SlabPool`, `SyncBundle`, `JobQueue`,
//! `DeferredSealQueueOf`, `DedupTable`, `EpochSet`, `TimelineRing`, and `.kvp` sidecar primitives).
//!
//! Architecture & Concurrency Invariants:
//! - Owns ONE contiguous `16 KiB`-paged `MTLStorageModeShared` `slab_pool` (`api.ExternalSlab` on `.arena`,
//!   wired-pinned, checked against `Device.maxBufferLength()`) shared across all offloaded QSA layers
//!   (trunk QSA layers, MTP head QSA layer even when BF16 beside kv8/kv4 trunk, and Looped extra-pass QSA layers)
//!   plus a `W_INFLIGHT = 32` remapped physical-block (`(slab_id << 4) | sub_blk`) & `tail_phys` indirection ring.
//! - Hardened concurrency/abort invariants:
//!   - `worker_busy` transitions strictly under `q.mu`; `abortCallback` checks `!worker_busy and q.len == 0` under
//!     `q.mu`; `inflightCallback` holds `q.mu` across `worker_busy`, `q.len`, `la_win_pins_active`, and `ring.heldPins()`.
//!   - `scheduleResolve` pre-validates bounds BEFORE `ring.acquire`, stages taps & wraps output views BEFORE
//!     `ring.commit`/`next_seq`, and arms `errdefer abortCallback` after `ring.acquire`.
//!   - `hydrateBoundaryTail` hydrates into a temporary buffer BEFORE `allocTail` (zero `@memcpy` alias).
//!   - `plan.Mode.dry` (`api.core_mod.dryOn()`) is a strict no-op (zero signals, zero SSD I/O).
const std = @import("std");
const api = @import("../tensor/api.zig");
const arch_kv = @import("../arch/kv_offload.zig");
const kv_offload = @import("../kv_offload/mod.zig");
const kv_quant = @import("../kv_quant.zig");
const governor_mod = @import("../ssd_io_governor.zig");
const log = @import("../log.zig");
const timeline = @import("../timeline_trace.zig");
const model_mod = @import("../model.zig");
const qwen4_slab_layout = @import("qwen4_slab_layout.zig");
pub const SlabLayout = qwen4_slab_layout.SlabLayout;
const Arr = api.Arr;
const SlabId = kv_offload.SlabId;
const W_INFLIGHT = arch_kv.W_INFLIGHT;

pub const max_slots_cap: usize = @import("../kv_cache.zig").MAX_BATCH_ROWS;
pub const max_joined_reqs: usize = max_slots_cap;
pub const max_offload_layers: usize = 64;
pub const max_tail_frames: usize = arch_kv.max_tail_frames;
/// Maximum consecutive QSA blocks prepared in one `appendKvSlab` launch.
pub const max_tail_blocks: usize = 384;
/// Keep 2 unsealed tail pages pinned per `(req_slot, layer_ord)` so unaccepted MTP drafts write 0 SSD bytes.
pub const default_keep_unsealed_tails: u8 = arch_kv.default_keep_unsealed_tails;

/// Unified invalid physical-block sentinel (`-1`, never `0` which aliases slab 0 / `packPhysBlk(0,0)`).
pub const invalid_block: i32 = -1;

/// Computes the compact `0..n_trunk_qsa-1` ordinal for trunk full-attention (QSA) layer `layer_idx`.
pub fn trunkQsaOrdinal(cfg: *const model_mod.ModelConfig, layer_idx: u32) ?u8 {
    if (layer_idx >= cfg.num_hidden_layers or cfg.isLinearLayer(layer_idx)) return null;
    var ord: u8 = 0;
    for (0..layer_idx) |l| {
        if (!cfg.isLinearLayer(@intCast(l))) ord += 1;
    }
    return ord;
}

/// Ordinal of the MTP head QSA layer (`n_trunk_qsa`), right after all trunk QSA layers.
pub fn mtpQsaOrdinal(cfg: *const model_mod.ModelConfig) u8 {
    return @intCast(cfg.attnCacheLayerCount());
}

/// Ordinal of an extra-pass Looped QSA layer (`pass_idx >= 1`, `core_qsa_idx` in `0..core_qsa_count-1`).
pub fn loopExtraQsaOrdinal(cfg: *const model_mod.ModelConfig, has_mtp: bool, core_qsa_count: u8, pass_idx: u8, core_qsa_idx: u8) u8 {
    const base: u8 = @intCast(cfg.attnCacheLayerCount() + @as(usize, if (has_mtp) 1 else 0));
    return base + (pass_idx - 1) * core_qsa_count + core_qsa_idx;
}

pub const TailFrame = struct {
    page_id: u32 = 0,
    slab: SlabId = kv_offload.types.invalid_slab,
    write_seq: u64 = 0,
};

pub const TailTracker = arch_kv.TailTrackerOf(TailFrame, error.Qwen4TailOverflow);

pub const PreparedBlocks = struct {
    first_blk: u32 = 0,
    n_blks: u16 = 0,
    /// Bit-packed `(slab_id << 4) | sub_blk` for blocks `[first_blk .. first_blk + n_blks)`.
    phys: [max_tail_blocks]i32 = @splat(-1),
};

/// Per-`(req_slot, layer_ord)` mutable state owned by `Runtime` (zero external heap allocation).
pub const LayerSlotState = struct {
    attached: bool = false,
    /// Logical token count stored in `slab_pool` / SSD for this layer (relative to `pos_base` for MTP head).
    pos: usize = 0,
    /// Absolute token origin (`0` for trunk/looped layers, first draft position for MTP head).
    pos_base: i32 = 0,
    /// True once context crossed the dense threshold and any initial dense staging buffer was retired.
    dense_retired: bool = false,
    /// Exclusive upper bound of completed pages left `.pinned_tail` in `page_lut` during Direct LUT mode.
    direct_unsealed_hi: u32 = 0,
    tails: TailTracker = .{},
};

pub const RuntimeOptions = struct {
    hkv: u32 = 2,
    head_dim: u32 = 256,
    ratio: u32 = SlabLayout.default_ratio,
    trunk_kv: kv_quant.KVQuantConfig = .dense,
    mtp_kv: ?kv_quant.KVQuantConfig = null,
    /// Total offloaded layers (trunk QSA + optional 1 MTP head + optional looped extra QSA layers).
    offloaded_layers: u16,
    /// Index of the MTP head layer if `mtp_kv != null` (defaults to `offloaded_layers - 1`).
    mtp_layer_ord: ?u8 = null,
    geometry: kv_offload.PageGeometry,
    n_slabs: u32,
    max_slots: u8 = 4,
    max_pages: u32 = 262_144,
    dir: []const u8,
    lru_headroom_slabs: u32 = 4,
    flush_watermark_percent: u8 = 75,
    verify_reads: bool = false,
    /// Maximum remapped `i32` block entries per window (covers `S * KB` or `n_tiles * max_u`).
    entries_per_window: u32 = 4096,
    /// Maximum query rows `S` per window (sizes per-row `tail_phys[S]`).
    max_tail_rows_per_window: u32 = 64,
    /// Optional dedicated single-slot wide-prefill tiled staging capacity (`n_tiles * u_max`),
    /// avoiding `W_INFLIGHT = 32` replication while enabling 512..2048-row tiled prefill chunks.
    prefill_entries: u32 = 0,
    prefill_max_tiles: u32 = 0,
    keep_unsealed_tails: u8 = default_keep_unsealed_tails,
    w_max: usize = kv_offload.io_engine.default_workers,
    gov: ?*governor_mod.Governor = null,
    register_cooler_hooks: bool = true,
    allow_direct_lut: bool = true,
};

pub const ResolveKind = enum(u8) { rows, tiled };

pub const ResolveReq = struct {
    req_slot: u8,
    layer_ord: u8,
    kind: ResolveKind = .rows,
    /// For `.rows`: query rows `S`; for `.tiled`: number of 4-query tiles `n_tiles`.
    rows: u32,
    /// For `.rows`: `KB` (`blocks_shape[2]`); for `.tiled`: `max_u` (`unique_blocks_shape[2]`).
    cols: u32,
    /// Logical KV length `kL` (for `.rows`, computes per-row `tail_blk = (kL - S + s + 1) / ratio`;
    /// also clamps Phase-1 predictive prefetch to valid page count).
    logical_kL: u32,
    /// GPU-produced logical blocks (`[1, S, KB]` for `.rows`, `[1, n_tiles, max_u]` for `.tiled`), int32.
    blocks_arr: Arr,
    /// For `.tiled` only: `tile_counts [1, n_tiles]` int32; `api.none` for `.rows`.
    counts_arr: Arr = api.none,
    /// True for wide prefill (`seq_len >= 16`); disables P1 prefetch and separates prefill vs decode telemetry.
    is_prefill: bool = false,
};

pub const ResolvedWindow = struct {
    seq: u64 = 0,
    win_idx: u32 = 0,
    n_reqs: u8 = 0,
    /// Remapped bit-packed `(slab_id << 4) | sub_blk` physical block arrays matching `blocks_arr` shape.
    phys_arrs: [max_joined_reqs]Arr = @splat(api.none),
    /// Per-row bit-packed `(slab_id << 4) | sub_blk` active tail block array `[S]` int32 (for `.rows`).
    tail_arrs: [max_joined_reqs]Arr = @splat(api.none),

    pub fn deinit(self: *ResolvedWindow) void {
        for (self.phys_arrs[0..self.n_reqs]) |a| api.free(a);
        for (self.tail_arrs[0..self.n_reqs]) |a| api.free(a);
        self.n_reqs = 0;
    }
};

const QueuedReq = struct {
    req_slot: u8 = 0,
    layer_ord: u8 = 0,
    kind: ResolveKind = .rows,
    rows: u32 = 0,
    cols: u32 = 0,
    logical_kL: u32 = 0,
    blocks_ptr: usize = 0,
    counts_ptr: usize = 0,
    phys_elem_offset: u32 = 0,
    tail_elem_offset: u32 = 0,
    is_prefill: bool = false,
};

const ResolveJob = struct {
    seq: u64 = 0,
    win_idx: u32 = 0,
    win_slot: ?*kv_offload.window.Slot = null,
    n_reqs: u8 = 0,
    drain_only: bool = false,
    is_lookahead: bool = false,
    is_prefill: bool = false,
    use_prefill_slab: bool = false,
    reqs: [max_joined_reqs]QueuedReq = @splat(.{}),
};

fn parseLookaheadK() u8 {
    const raw = std.c.getenv("SUSHI_QSA_LOOKAHEAD_K") orelse return 0;
    const v = std.fmt.parseInt(u8, std.mem.sliceTo(raw, 0), 10) catch return 0;
    return @min(v, 3);
}

fn parseLookaheadRows() u8 {
    const raw = std.c.getenv("SUSHI_QSA_LOOKAHEAD_ROWS") orelse return 1;
    const v = std.fmt.parseInt(u8, std.mem.sliceTo(raw, 0), 10) catch return 1;
    return @max(@min(v, 16), 1);
}

const p1_max_hint_pages: usize = 1024;
const p1_max_misses_per_layer: usize = 96;
const p1_micro_batch: usize = 16;
const p1_max_fresh_neighbors: usize = 32;

const P1Hint = struct {
    valid: bool = false,
    gen: u64 = 0,
    req_slot: u8 = 0,
    next_layer: u8 = 0,
    req_gen: u32 = 0,
    n_pages: u16 = 0,
    pages: [p1_max_hint_pages]u32 = @splat(0),
    /// Secondary cascade target (`L+2`) scanned when `next_layer` (`L+1`) already has 0 misses.
    alt_layer: u8 = 0,
    alt_n_pages: u16 = 0,
    alt_pages: [p1_max_hint_pages]u32 = @splat(0),
};

const P1Yield = enum { none, superseded, busy };

const max_deferred_seals: usize = 1024;

pub const RuntimeCounters = struct {
    jobs_resolved: u64 = 0,
    decode_jobs: u64 = 0,
    prefill_jobs: u64 = 0,
    p0_requests: u64 = 0,
    p0_lru_hits: u64 = 0,
    p0_residual_misses: u64 = 0,
    decode_p0_hits: u64 = 0,
    decode_p0_misses: u64 = 0,
    decode_early_misses: u64 = 0,
    decode_steady_misses: u64 = 0,
    decode_trunk_misses: u64 = 0,
    decode_mtp_misses: u64 = 0,
    prefill_p0_hits: u64 = 0,
    prefill_p0_misses: u64 = 0,
    prefill_promoted: u64 = 0,
    p1_prefetches: u64 = 0,
    p1_hits: u64 = 0,
    p1_fetched: u64 = 0,
    p1_dropped_busy: u64 = 0,
    la_jobs: u64 = 0,
    la_fetched: u64 = 0,
    la_recall_hits: u64 = 0,
    la_recall_total: u64 = 0,
    la_pread_ns_total: u64 = 0,
    prefetches_issued: u64 = 0,
    prefetches_skipped_expert: u64 = 0,
    preads: u64 = 0,
    pwrites: u64 = 0,
    evictions: u64 = 0,
    aborts: u64 = 0,
    worker_errors: u64 = 0,
    wait_ready_calls: u64 = 0,
    direct_lut_dispatches: u64 = 0,
    direct_lut_transitions: u64 = 0,
    cpu_resolve_ns_total: u64 = 0,
    cpu_resolve_ns_max: u64 = 0,
    decode_resolve_ns_total: u64 = 0,
    decode_resolve_ns_max: u64 = 0,
    p0_pread_ns_total: u64 = 0,
    decode_p0_pread_ns_total: u64 = 0,
    p1_prefetch_ns_total: u64 = 0,
};

pub const KvpPinGuard = arch_kv.KvpPinGuard;

pub const Runtime = struct {
    pub const Job = ResolveJob;
    pub const engine_cfg: arch_kv.EngineConfig = .{
        .max_slots_cap = max_slots_cap,
        .max_layers_cap = max_offload_layers,
        .tail_overflow_err = error.Qwen4TailOverflow,
        .worker_err = error.Qwen4OffloadWorkerError,
        .flush_returns_ok_when_poisoned = true,
    };
    const Engine = arch_kv.OffloadEngine(Runtime);

    pub const Prepared = PreparedBlocks;
    pub const Resolved = ResolvedWindow;
    pub const Req = ResolveReq;
    pub const SlabPoolView = arch_kv.SlabPoolView;
    pub const joined_reqs_max = max_joined_reqs;
    pub const tail_blocks_max = max_tail_blocks;
    pub const tail_frames_max = max_tail_frames;
    pub const trunkOrdinal = trunkQsaOrdinal;

    gpa: std.mem.Allocator,
    geometry: kv_offload.PageGeometry,
    trunk_layout: SlabLayout,
    layer_layouts: [max_offload_layers]SlabLayout,
    offloaded_layers: u16,
    n_slabs: u32,
    max_slots: u8,
    lru_headroom_slabs: u32,
    keep_unsealed_tails: u8,
    register_cooler_hooks: bool,
    cooler_hook: api.OffloadRegistration = undefined,
    gov: *governor_mod.Governor,

    /// Shared GPU-visible slab pool, Direct-LUT `page_lut`, decode/prefill `phys` + `blocks` rings.
    slabs: arch_kv.SlabPool,
    /// Borrowed view of `slabs.slab_pool_arr` (freed by `slabs.deinit`).
    slab_pool_arr: Arr,
    lut_stride: u32,
    allow_direct_lut: bool = true,
    direct_lut_active: std.atomic.Value(bool) = .init(false),

    entries_per_window: u32,
    /// Persistent `W_INFLIGHT = 32` per-row tail physical block ID ring (`[S]` int32).
    tail_slab_ext: *api.ExternalSlab,
    max_tail_rows_per_window: u32,
    /// Persistent `W_INFLIGHT = 32` GPU->CPU staging ring for tiled `counts_arr`.
    counts_slab_ext: *api.ExternalSlab,
    /// Dedicated `W_INFLIGHT = 32` ring buffer for Early-Residual QSA Lookahead logical blocks (`int32`).
    la_blocks_ext: *api.ExternalSlab,
    la_ring_next: u64 = 0,
    fail_lookahead_signal: bool = false,
    /// Only the producer reads scheduled sequences. The worker publishes completion by job index.
    la_slot_seq: [W_INFLIGHT]u64 = @splat(0),
    la_slot_done: [W_INFLIGHT]std.atomic.Value(u64) = @splat(.init(0)),
    /// Last prefill job seq using the single-slot `prefill_*_ext` buffers (0 = none).
    last_prefill_seq: u64 = 0,
    lookahead_k: u8 = 1,
    lookahead_rows: u8 = 1,
    /// Dedicated lookahead pin window holding freshly fetched pages until `ExactResolve(L)` acquires them.
    la_mu: std.Io.Mutex = .init,
    la_win: kv_offload.window.Slot = .{},
    la_win_pins: []SlabId,
    la_win_phys: []u32,
    la_win_pins_active: std.atomic.Value(u32) = .init(0),
    la_win_active: bool = false,
    la_win_req_slot: u8 = 0,
    la_win_layer: u8 = std.math.maxInt(u8),
    /// O(1) generation-stamped hash set of lookahead-predicted pages for exact recall telemetry.
    la_pred_set: arch_kv.EpochSet,
    /// Optional dedicated single-slot wide-prefill tiled staging (`prefill_entries > 0`).
    prefill_entries: u32 = 0,
    prefill_max_tiles: u32 = 0,
    prefill_counts_ext: ?*api.ExternalSlab = null,

    manager: *kv_offload.Manager,
    ev_gpu_step: api.SharedEvent,
    ev_cpu_ready: api.SharedEvent,
    listener: api.SharedEventListener,

    next_seq: u64 = 0,
    next_seq_atomic: std.atomic.Value(u64) = .init(0),

    /// Per-(req_slot, layer_ord) previous step's unique pages for zero-GPU Phase-1 host-predictive prefetch.
    prev_pages_buf: []u32,
    prev_pages_len: []u32,
    prev_cap: u32,
    predict_scratch: []u32,
    /// Spatial `+/-1` neighbors of freshly missed pages on the current step (owned by `workerMain`).
    fresh_miss_neighbors: [p1_max_fresh_neighbors]u32 = @splat(0),
    fresh_miss_neighbors_n: usize = 0,

    /// Scratch buffers owned exclusively by the CPU listener thread (zero per-step heap allocs).
    dedup_pages: []u32,
    dedup_phys: []SlabId,
    dedup_remap: []u32,
    dedup_sub: []u8,
    dedup_tail_remap: []u32,
    dedup_tail_sub: []u8,
    dedup: arch_kv.DedupTable,
    /// Persistent O(1) generation-stamped hash set for `fresh_miss_neighbors` (zero stack `@splat`).
    prev_set: arch_kv.EpochSet,

    /// Per-(req_slot, layer_ord) offload state & rollback coordination.
    // Allocate tail trackers only for admitted slots. At 64 slots the full table exceeds 8 MiB.
    layers: [][max_offload_layers]LayerSlotState,
    kvp_pins: [max_slots_cap]?KvpPinGuard = @splat(null),
    slot_active: [max_slots_cap]bool = @splat(false),
    slot_gen: [max_slots_cap]u32 = @splat(0),
    slot_keys: [max_slots_cap]usize = @splat(0),
    mtp_keys: [max_slots_cap]usize = @splat(0),
    pending_mtp_pairs: [max_slots_cap * 2]struct { trunk_key: usize = 0, mtp_key: usize = 0 } = @splat(.{}),
    pending_mtp_next: usize = 0,
    bound_mask: [max_slots_cap]u64 = @splat(0),
    /// First-teardown live SLRU census captured before `releaseLayer` truncates layers `0..L-2`.
    slot_teardown_census: [max_slots_cap]?kv_offload.pool.Census = @splat(null),
    last_trunk_slot: ?u8 = null,
    next_req_gen: u32 = 1,
    mtp_layer_ord: ?u8 = null,

    /// Shared bounded job queue, deferred seal queue, and poison flag.
    q: arch_kv.JobQueue(ResolveJob) = .{},
    seals: arch_kv.DeferredSealQueueOf(max_deferred_seals) = .{},
    p0_resolving: std.atomic.Value(bool) = .init(false),
    poisoned: std.atomic.Value(bool) = .init(false),
    last_decode_layer: [max_slots_cap]u8 = @splat(std.math.maxInt(u8)),
    last_layer_misses: [max_slots_cap][max_offload_layers]u32 = @splat(@splat(1)),

    /// Dedicated low-priority Phase-1 prefetch thread + per-slot mailbox (16 slots so `mc=8..16` never overwrites siblings).
    p1_mu: std.Io.Mutex = .init,
    p1_cv: std.Io.Condition = .init,
    p1_queue: [16]P1Hint = @splat(.{}),
    p1_rr: u8 = 0,
    p1_hint_gen: std.atomic.Value(u64) = .init(0),
    p1_busy: std.atomic.Value(bool) = .init(false),
    p1_stop: std.atomic.Value(bool) = .init(false),

    worker_errors: std.atomic.Value(u64) = .init(0),
    ctr: arch_kv.AtomicCounters = .{},
    tl: arch_kv.TimelineRing = .{},

    decode_jobs: std.atomic.Value(u64) = .init(0),
    prefill_jobs: std.atomic.Value(u64) = .init(0),
    p0_requests: std.atomic.Value(u64) = .init(0),
    p0_lru_hits: std.atomic.Value(u64) = .init(0),
    p0_residual_misses: std.atomic.Value(u64) = .init(0),
    decode_p0_hits: std.atomic.Value(u64) = .init(0),
    decode_p0_misses: std.atomic.Value(u64) = .init(0),
    req_decode_jobs: std.atomic.Value(u64) = .init(0),
    decode_early_misses: std.atomic.Value(u64) = .init(0),
    decode_steady_misses: std.atomic.Value(u64) = .init(0),
    decode_trunk_misses: std.atomic.Value(u64) = .init(0),
    decode_mtp_misses: std.atomic.Value(u64) = .init(0),
    /// Per-round P0 miss outlier tracking for MTP `mtp_group_cost` guard (skips early cold-warmup spikes).
    cold_round_misses: std.atomic.Value(u32) = .init(0),
    cold_round_early: std.atomic.Value(bool) = .init(false),
    cold_round_ema: u32 = 0,
    cold_round_consec_skips: u8 = 0,
    prefill_p0_hits: std.atomic.Value(u64) = .init(0),
    prefill_p0_misses: std.atomic.Value(u64) = .init(0),
    prefill_promoted: std.atomic.Value(u64) = .init(0),
    p1_prefetches: std.atomic.Value(u64) = .init(0),
    p1_hits: std.atomic.Value(u64) = .init(0),
    p1_fetched: std.atomic.Value(u64) = .init(0),
    p1_dropped_busy: std.atomic.Value(u64) = .init(0),
    la_jobs: std.atomic.Value(u64) = .init(0),
    la_fetched: std.atomic.Value(u64) = .init(0),
    la_recall_hits: std.atomic.Value(u64) = .init(0),
    la_recall_total: std.atomic.Value(u64) = .init(0),
    la_pread_ns_total: std.atomic.Value(u64) = .init(0),
    cpu_resolve_ns_total: std.atomic.Value(u64) = .init(0),
    cpu_resolve_ns_max: std.atomic.Value(u64) = .init(0),
    decode_resolve_ns_total: std.atomic.Value(u64) = .init(0),
    decode_resolve_ns_max: std.atomic.Value(u64) = .init(0),
    p0_pread_ns_total: std.atomic.Value(u64) = .init(0),
    decode_p0_pread_ns_total: std.atomic.Value(u64) = .init(0),
    p1_prefetch_ns_total: std.atomic.Value(u64) = .init(0),

    worker: ?std.Thread = null,
    p1_worker: ?std.Thread = null,

    // ── Arch Hooks for `arch_kv.OffloadEngine` ───────────────────────────────────────────────

    pub fn startExtraWorkers(self: *Runtime) !void {
        self.p1_worker = try std.Thread.spawn(.{}, p1WorkerMain, .{self});
    }

    pub fn stopExtraWorkers(self: *Runtime) void {
        const io_ = arch_kv.runtimeIo();
        self.p1_stop.store(true, .release);
        self.p1_mu.lockUncancelable(io_);
        for (&self.p1_queue) |*q| q.valid = false;
        self.p1_cv.broadcast(io_);
        self.p1_mu.unlock(io_);
        if (self.p1_worker) |th| {
            th.join();
            self.p1_worker = null;
        }
    }

    pub fn onAbortLocked(self: *Runtime) void {
        self.releaseLookaheadPins();
    }

    pub fn hasExtraInflight(self: *const Runtime) bool {
        return self.la_win_pins_active.load(.acquire) > 0;
    }

    pub fn onResetAfterAbort(self: *Runtime, base_seq: u64) void {
        for (&self.la_slot_seq) |*v| v.* = 0;
        for (&self.la_slot_done) |*d| d.store(base_seq, .release);
    }

    pub fn onFlushEpochDone(self: *Runtime) void {
        self.releaseLookaheadPins();
    }

    pub fn processCustomJob(self: *Runtime, job: ResolveJob) void {
        self.processJob(job);
    }

    pub fn onJobFinished(self: *Runtime, job: ResolveJob) void {
        if (job.is_lookahead) self.la_slot_done[job.win_idx].store(job.seq, .release);
    }

    pub fn create(gpa: std.mem.Allocator, opts: RuntimeOptions) !*Runtime {
        if (opts.max_slots == 0 or opts.max_slots > max_slots_cap) return error.InvalidSlot;
        if (opts.offloaded_layers == 0 or opts.offloaded_layers > max_offload_layers) return error.InvalidSlot;

        const trunk_bits: u8 = if (opts.trunk_kv.isQuant()) opts.trunk_kv.bits else 16;
        const trunk_layout = try SlabLayout.init(opts.hkv, opts.head_dim, trunk_bits, opts.ratio);
        if (trunk_layout.page_bytes != opts.geometry.page_bytes) return error.InvalidGeometry;

        var layer_layouts: [max_offload_layers]SlabLayout = @splat(trunk_layout);
        if (opts.mtp_kv) |mkv| {
            const mtp_bits: u8 = if (mkv.isQuant()) mkv.bits else 16;
            const mtp_layout = try SlabLayout.init(opts.hkv, opts.head_dim, mtp_bits, opts.ratio);
            if (mtp_layout.page_bytes != opts.geometry.page_bytes) return error.InvalidGeometry;
            const mtp_ord: usize = opts.mtp_layer_ord orelse (opts.offloaded_layers - 1);
            if (mtp_ord < opts.offloaded_layers) layer_layouts[mtp_ord] = mtp_layout;
        }

        const entries_per_window: u32 = @max(opts.entries_per_window, 64);
        const max_tail_rows: u32 = @max(opts.max_tail_rows_per_window, 16);
        const joined_win_pages: u64 = @min(
            @as(u64, opts.geometry.max_unique_pages_per_window) *| @as(u64, opts.max_slots),
            @as(u64, opts.n_slabs),
        );
        const max_fetch: u32 = @intCast(@max(joined_win_pages +| max_tail_rows, 64));

        const lut_stride: u32 = @max(@min(opts.n_slabs, @min(opts.max_pages, @as(u32, 32_768))), 64);
        const allow_direct_lut = opts.allow_direct_lut and !arch_kv.directLutEnvOff();
        const prefill_entries: u32 = if (opts.prefill_entries > entries_per_window) opts.prefill_entries else 0;
        const prefill_max_tiles: u32 = if (prefill_entries > 0) @max(opts.prefill_max_tiles, max_tail_rows) else 0;

        var slabs = try arch_kv.SlabPool.init(
            opts.n_slabs,
            opts.geometry.page_bytes,
            opts.max_slots,
            opts.offloaded_layers,
            lut_stride,
            entries_per_window,
            prefill_entries,
        );
        errdefer slabs.deinit(true);

        const phys_bytes: usize = @max(W_INFLIGHT * @as(usize, entries_per_window) * @sizeOf(i32), 4096);
        const tail_bytes: usize = @max(W_INFLIGHT * @as(usize, max_tail_rows) * @sizeOf(i32), 4096);
        const tail_slab_ext = try api.allocExternalSlab(tail_bytes);
        errdefer api.freeExternalSlab(tail_slab_ext);
        @memset(tail_slab_ext.bytes(), 0xFF);

        const la_blocks_ext = try api.allocExternalSlab(phys_bytes);
        errdefer api.freeExternalSlab(la_blocks_ext);
        @memset(la_blocks_ext.bytes(), 0);

        const counts_slab_ext = try api.allocExternalSlab(tail_bytes);
        errdefer api.freeExternalSlab(counts_slab_ext);
        @memset(counts_slab_ext.bytes(), 0);

        var prefill_counts_ext: ?*api.ExternalSlab = null;
        errdefer if (prefill_counts_ext) |s_| api.freeExternalSlab(s_);
        if (prefill_entries > 0) {
            const pf_cnt_bytes: usize = @max(@as(usize, prefill_max_tiles) * @sizeOf(i32), 4096);
            prefill_counts_ext = try api.allocExternalSlab(pf_cnt_bytes);
            @memset(prefill_counts_ext.?.bytes(), 0);
        }

        const gov = arch_kv.resolveGovernor(opts.gov);
        var sync_bundle = try arch_kv.SyncBundle.init(gpa, .{
            .geometry = opts.geometry,
            .offloaded_layers = opts.offloaded_layers,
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
            .backing = slabs.slab_pool_ext.alignedBytes(),
        });
        errdefer sync_bundle.deinit();

        const prev_cap: u32 = @min(@max(opts.geometry.max_unique_pages_per_window, 64), @as(u32, p1_max_hint_pages));
        const n_pairs: usize = @as(usize, opts.max_slots) * @as(usize, opts.offloaded_layers);
        const prev_pages_buf = try gpa.alloc(u32, n_pairs * prev_cap);
        errdefer gpa.free(prev_pages_buf);
        const prev_pages_len = try gpa.alloc(u32, n_pairs);
        errdefer gpa.free(prev_pages_len);
        @memset(prev_pages_len, 0);
        const predict_scratch = try gpa.alloc(u32, @min(@as(usize, prev_cap) * 2, @as(usize, max_fetch)));
        errdefer gpa.free(predict_scratch);

        const dedup_cap: usize = @max(@as(usize, max_fetch), @as(usize, prefill_entries));
        const dedup_pages = try gpa.alloc(u32, dedup_cap);
        errdefer gpa.free(dedup_pages);
        const dedup_phys = try gpa.alloc(SlabId, dedup_cap);
        errdefer gpa.free(dedup_phys);
        const max_dedup_entries: usize = @max(@as(usize, entries_per_window), @as(usize, prefill_entries));
        const dedup_remap = try gpa.alloc(u32, max_dedup_entries);
        errdefer gpa.free(dedup_remap);
        const dedup_sub = try gpa.alloc(u8, max_dedup_entries);
        errdefer gpa.free(dedup_sub);
        const max_dedup_tails: usize = @max(@as(usize, max_tail_rows), @as(usize, prefill_max_tiles));
        const dedup_tail_remap = try gpa.alloc(u32, max_dedup_tails);
        errdefer gpa.free(dedup_tail_remap);
        const dedup_tail_sub = try gpa.alloc(u8, max_dedup_tails);
        errdefer gpa.free(dedup_tail_sub);

        var dedup = try arch_kv.DedupTable.init(gpa, dedup_cap);
        errdefer dedup.deinit(gpa);
        var la_pred_set = try arch_kv.EpochSet.init(gpa, dedup_cap);
        errdefer la_pred_set.deinit(gpa);
        var prev_set = try arch_kv.EpochSet.init(gpa, 1024);
        errdefer prev_set.deinit(gpa);

        const la_win_pins = try gpa.alloc(SlabId, dedup_cap);
        errdefer gpa.free(la_win_pins);
        const la_win_phys = try gpa.alloc(u32, dedup_cap);
        errdefer gpa.free(la_win_phys);

        const layers = try gpa.alloc([max_offload_layers]LayerSlotState, opts.max_slots);
        errdefer gpa.free(layers);
        for (layers) |*row| @memset(row, .{});
        const self = try gpa.create(Runtime);
        errdefer gpa.destroy(self);
        self.* = .{
            .gpa = gpa,
            .layers = layers,
            .geometry = opts.geometry,
            .trunk_layout = trunk_layout,
            .layer_layouts = layer_layouts,
            .offloaded_layers = opts.offloaded_layers,
            .n_slabs = opts.n_slabs,
            .max_slots = opts.max_slots,
            .lru_headroom_slabs = opts.lru_headroom_slabs,
            .keep_unsealed_tails = opts.keep_unsealed_tails,
            .register_cooler_hooks = opts.register_cooler_hooks,
            .gov = gov,
            .slabs = slabs,
            .slab_pool_arr = slabs.slab_pool_arr,
            .lut_stride = lut_stride,
            .allow_direct_lut = allow_direct_lut,
            .direct_lut_active = .init(allow_direct_lut),
            .entries_per_window = entries_per_window,
            .tail_slab_ext = tail_slab_ext,
            .max_tail_rows_per_window = max_tail_rows,
            .counts_slab_ext = counts_slab_ext,
            .la_blocks_ext = la_blocks_ext,
            .lookahead_k = parseLookaheadK(),
            .lookahead_rows = parseLookaheadRows(),
            .la_win = .{ .index = W_INFLIGHT, .pins = la_win_pins, .phys = la_win_phys },
            .la_win_pins = la_win_pins,
            .la_win_phys = la_win_phys,
            .la_pred_set = la_pred_set,
            .prefill_entries = prefill_entries,
            .prefill_max_tiles = prefill_max_tiles,
            .prefill_counts_ext = prefill_counts_ext,
            .manager = sync_bundle.manager,
            .ev_gpu_step = sync_bundle.ev_gpu_step,
            .ev_cpu_ready = sync_bundle.ev_cpu_ready,
            .listener = sync_bundle.listener,
            .prev_pages_buf = prev_pages_buf,
            .prev_pages_len = prev_pages_len,
            .prev_cap = prev_cap,
            .predict_scratch = predict_scratch,
            .dedup_pages = dedup_pages,
            .dedup_phys = dedup_phys,
            .dedup_remap = dedup_remap,
            .dedup_sub = dedup_sub,
            .dedup_tail_remap = dedup_tail_remap,
            .dedup_tail_sub = dedup_tail_sub,
            .dedup = dedup,
            .prev_set = prev_set,
            .mtp_layer_ord = if (opts.mtp_kv != null)
                (opts.mtp_layer_ord orelse @as(u8, @intCast(opts.offloaded_layers - 1)))
            else
                null,
        };

        try Engine.startWorkerAndHooks(self);
        return self;
    }

    pub fn deinit(self: *Runtime) void {
        if (self.ctr.jobs_resolved.load(.acquire) > 0 or self.ctr.direct_lut_hits.load(.acquire) > 0) self.logTelemetry("shutdown");
        // Keep abort callbacks live until the last GPU wait has retired.
        api.synchronize(api.stream()) catch {};
        if (self.register_cooler_hooks) self.cooler_hook.unregister();
        Engine.stopWorker(self);
        self.releaseLookaheadPins();
        Engine.deinitManagerAndEvents(self);
        if (self.prefill_counts_ext) |s_| api.freeExternalSlabNoSync(s_);
        api.freeExternalSlabNoSync(self.counts_slab_ext);
        api.freeExternalSlabNoSync(self.la_blocks_ext);
        api.freeExternalSlabNoSync(self.tail_slab_ext);
        self.slabs.deinit(false);
        api.synchronize(api.stream()) catch {};
        const gpa = self.gpa;
        gpa.free(self.layers);
        self.la_pred_set.deinit(gpa);
        gpa.free(self.la_win_phys);
        gpa.free(self.la_win_pins);
        gpa.free(self.prev_pages_buf);
        gpa.free(self.prev_pages_len);
        gpa.free(self.predict_scratch);
        gpa.free(self.dedup_pages);
        gpa.free(self.dedup_phys);
        gpa.free(self.dedup_remap);
        gpa.free(self.dedup_sub);
        gpa.free(self.dedup_tail_remap);
        gpa.free(self.dedup_tail_sub);
        self.dedup.deinit(gpa);
        self.prev_set.deinit(gpa);
        self.* = undefined;
    }

    pub fn destroy(self: *Runtime) void {
        const gpa = self.gpa;
        self.deinit();
        gpa.destroy(self);
    }

    /// Returns `self.slab_pool_arr` on live dispatches, or an ephemeral `wrapExternalSlab`
    /// wrapper during `plan.Mode.dry` so dry `bindOut` never taints `self.slab_pool_arr`'s
    /// persistent `Store` with `dry_written = true`.
    pub fn slabPoolForDispatch(self: *const Runtime) !SlabPoolView {
        return self.slabs.slabPoolForDispatch();
    }

    pub fn isDirectLutActive(self: *const Runtime) bool {
        return self.direct_lut_active.load(.acquire);
    }

    pub fn recordDirectLutDispatch(self: *Runtime) void {
        _ = self.ctr.direct_lut_hits.fetchAdd(1, .monotonic);
        if (timeline.enabled()) {
            const now = timeline.nowNs();
            timeline.recordKvResolve(now, 0, -1, true, 0, 0, now);
        }
    }

    inline fn directLutMargin(self: *const Runtime) u32 {
        return @min(@as(u32, 256), self.n_slabs / 4);
    }

    fn pageLutSlice(self: *const Runtime, req_slot: u8, layer_ord: u8) []i32 {
        return self.slabs.pageLutSlice(req_slot, layer_ord);
    }

    /// Returns an ephemeral GPU tensor view over `(req_slot, layer_ord)`'s flat `page_lut` slice
    /// (`[lut_stride]` int32). Ephemeral per-dispatch wrapper is safe in both `dryOn()` and live mode.
    pub fn pageLutForDispatch(self: *const Runtime, req_slot: u8, layer_ord: u8) !SlabPoolView {
        return self.slabs.pageLutForDispatch(req_slot, layer_ord);
    }

    fn canKeepDirectLut(self: *const Runtime, extra_slabs: usize, last_page: u32) bool {
        if (!self.direct_lut_active.load(.acquire)) return false;
        if (last_page >= self.lut_stride) return false;
        return self.manager.pool.occupiedCount() + extra_slabs + self.directLutMargin() < self.n_slabs;
    }

    /// One-shot race-free fence transitioning from Zero-Event Direct `page_lut` mode to full
    /// Split-CB SSD offload: syncs GPU once so every in-flight Direct LUT CB finishes before any
    /// slab can be evicted, seals all completed unsealed pages to SLRU/SSD, and flushes dirty batches.
    pub fn transitionFromDirectLut(self: *Runtime, s: api.Stream) !void {
        if (!self.direct_lut_active.load(.acquire)) return;
        _ = self.ctr.direct_to_ssd_transitions.fetchAdd(1, .acq_rel);
        // Flip only AFTER sync: in-flight Direct-LUT CBs must drain before any slab can be evicted.
        try api.synchronize(s);
        self.direct_lut_active.store(false, .release);
        for (0..self.max_slots) |slot| {
            if (!self.slot_active[slot]) continue;
            for (0..self.offloaded_layers) |l| {
                const st = &self.layers[slot][l];
                if (st.direct_unsealed_hi == 0) continue;
                const lut = self.pageLutSlice(@intCast(slot), @intCast(l));
                const hi: usize = @min(st.direct_unsealed_hi, self.lut_stride);
                for (0..hi) |pg| {
                    const raw_id = lut[pg];
                    if (raw_id >= 0 and st.tails.find(@intCast(pg)) == null) {
                        self.manager.sealTail(@intCast(raw_id));
                    }
                }
                st.direct_unsealed_hi = 0;
            }
        }
        for (0..16) |_| {
            if (self.manager.flushStep(true) == .idle) break;
        }
    }

    fn releaseDirectUnsealedPages(self: *Runtime, req_slot: u8, layer_ord: u8, from_page: u32, commit_seal: bool) void {
        const st = &self.layers[req_slot][layer_ord];
        arch_kv.releaseDirectUnsealedSlice(self.manager, self.pageLutSlice(req_slot, layer_ord), &st.tails, &st.direct_unsealed_hi, null, from_page, commit_seal);
    }

    pub fn layoutFor(self: *const Runtime, layer_ord: u8) SlabLayout {
        return self.layer_layouts[layer_ord];
    }

    pub fn layerState(self: *Runtime, req_slot: u8, layer_ord: u8) *LayerSlotState {
        return &self.layers[req_slot][layer_ord];
    }

    // ── Shared Engine Public Surface ─────────────────────────────────────────────────────────

    pub fn resetAfterAbort(self: *Runtime) void {
        Engine.resetAfterAbort(self);
    }

    pub fn canAccommodateConcurrency(self: *const Runtime, new_conc: u32) bool {
        return Engine.canAccommodateConcurrency(self, new_conc);
    }

    pub fn maxAdmittedConcurrency(self: *const Runtime) u32 {
        return Engine.maxAdmittedConcurrency(self);
    }

    /// Transfer ownership only after restore succeeds. Close the old base before dropping its pin.
    pub fn setKvpPin(self: *Runtime, req_slot: u8, pin: ?KvpPinGuard) void {
        Engine.setKvpPin(self, req_slot, pin);
    }

    /// Emits a lightweight `ev_gpu_step` signal fencing a GPU `appendKvSlab` before its completed page may be sealed.
    pub fn signalAppendFence(self: *Runtime) !u64 {
        return Engine.signalGpuStep(self);
    }

    pub fn waitReady(self: *Runtime, seq: u64) !void {
        return Engine.waitReady(self, seq);
    }

    pub fn flushEpoch(self: *Runtime, s: api.Stream) !void {
        return Engine.flushEpochOnStream(self, s);
    }

    // ── Request Lifecycle & Tail Slabs ───────────────────────────────────────────────────────────

    /// Consumes the just-finished decode round's cold-offload P0 miss tally and returns `true`
    /// if the round incurred a cold-warmup outlier spike (so `mtp_tick` skips folding that
    /// outlier wall time into `mtp_group_cost`). Capped at 4 consecutive skips so sustained
    /// high-offload steady-state workloads always converge normally.
    pub fn consumeColdRoundFlag(self: *Runtime) bool {
        const misses = self.cold_round_misses.swap(0, .acq_rel);
        const was_early = self.cold_round_early.swap(false, .acq_rel);
        const ema = self.cold_round_ema;
        const is_outlier = misses > 64 and (was_early or ema == 0 or misses > ema *| 2 +| 128);
        if (!was_early or self.cold_round_consec_skips >= 4) {
            if (ema == 0) {
                if (misses > 0) self.cold_round_ema = misses;
            } else {
                self.cold_round_ema = @intCast(@min((@as(u64, ema) * 3 + misses) / 4, @as(u64, std.math.maxInt(u32))));
            }
        }
        if (is_outlier and self.cold_round_consec_skips < 4) {
            self.cold_round_consec_skips += 1;
            return true;
        }
        self.cold_round_consec_skips = 0;
        return false;
    }

    pub fn beginRequest(self: *Runtime, req_slot: u8, req_gen: u32, base: ?kv_offload.Manager.Base) !void {
        if (req_slot >= self.max_slots) return error.InvalidSlot;
        if (base != null and self.direct_lut_active.load(.acquire)) {
            try self.transitionFromDirectLut(api.stream());
        }
        self.manager.beginRequest(req_slot, req_gen, base) catch |e| {
            if (!@import("build_options").test_seams) {
                @import("../log.zig").err("[kv-offload] beginRequest(slot={d}, gen={d}, dir={s}) failed: {s}\n", .{
                    req_slot, req_gen, self.manager.opts.dir orelse "<none>", @errorName(e),
                });
            }
            return e;
        };
        self.slot_active[req_slot] = true;
        self.slot_gen[req_slot] = req_gen;
        self.last_decode_layer[req_slot] = std.math.maxInt(u8);
        @memset(&self.last_layer_misses[req_slot], 1);
        self.req_decode_jobs.store(0, .monotonic);
        self.cold_round_misses.store(0, .release);
        self.cold_round_early.store(false, .release);
        self.cold_round_ema = 0;
        self.cold_round_consec_skips = 0;
        self.decode_early_misses.store(0, .monotonic);
        self.decode_steady_misses.store(0, .monotonic);
        self.decode_trunk_misses.store(0, .monotonic);
        self.decode_mtp_misses.store(0, .monotonic);
        const off_l: usize = self.offloaded_layers;
        for (0..off_l) |l| {
            self.layers[req_slot][l] = .{ .attached = true };
            self.prev_pages_len[@as(usize, req_slot) * off_l + l] = 0;
            @memset(self.pageLutSlice(req_slot, @intCast(l)), -1);
        }
    }

    pub fn endRequest(self: *Runtime, req_slot: u8, commit_entry: ?u64) !u64 {
        if (req_slot >= self.max_slots) return error.InvalidSlot;
        try self.flushEpoch(api.stream());
        // Capture live SLRU tier census BEFORE releasing tails / invalidating the request slot!
        // When `releaseLayer` tears down layers sequentially, prefer the pre-teardown snapshot
        // taken before layer 0..L-2 were truncated so telemetry reflects full multi-layer occupancy.
        const live_census = self.slot_teardown_census[req_slot] orelse self.manager.pool.census();
        self.slot_teardown_census[req_slot] = null;
        // Release or seal any live Direct LUT pages & tails before ending request.
        for (0..self.offloaded_layers) |l| {
            const lo: u8 = @intCast(l);
            self.releaseDirectUnsealedPages(req_slot, lo, 0, commit_entry != null);
            const st = &self.layers[req_slot][l];
            if (commit_entry != null) st.tails.sealAll(self.manager) else st.tails.releaseAll(self.manager);
            @memset(self.pageLutSlice(req_slot, lo), -1);
            st.* = .{};
        }
        self.flushDeferredSealsForSlot(req_slot, null, null, commit_entry == null);
        // The manager closes the delta and its base even if committing fails.
        defer self.setKvpPin(req_slot, null);
        defer {
            const old_trunk_key = self.slot_keys[req_slot];
            const old_mtp_key = self.mtp_keys[req_slot];
            for (&self.pending_mtp_pairs) |*p| {
                if ((old_trunk_key != 0 and p.trunk_key == old_trunk_key) or
                    (old_mtp_key != 0 and p.mtp_key == old_mtp_key))
                {
                    p.* = .{};
                }
            }
            self.slot_active[req_slot] = false;
            self.slot_keys[req_slot] = 0;
            self.mtp_keys[req_slot] = 0;
            self.bound_mask[req_slot] = 0;
            self.slot_teardown_census[req_slot] = null;
            self.last_decode_layer[req_slot] = std.math.maxInt(u8);
            if (self.last_trunk_slot == req_slot) self.last_trunk_slot = null;
            if (self.allow_direct_lut and !self.direct_lut_active.load(.acquire) and self.manager.pool.occupiedCount() == 0) {
                var any_active = false;
                for (0..self.max_slots) |i| {
                    if (self.slot_active[i]) {
                        any_active = true;
                        break;
                    }
                }
                if (!any_active) self.direct_lut_active.store(true, .release);
            }
        }
        const bytes = try self.manager.endRequest(req_slot, commit_entry);
        if (self.ctr.jobs_resolved.load(.acquire) > 0 or self.ctr.direct_lut_hits.load(.acquire) > 0) self.logTelemetryWithCensus("req", live_census);
        return bytes;
    }

    /// Binds (or looks up) an active request slot keyed by a request's trunk cache identity (`@intFromPtr(cache)`).
    pub fn bindSlotForKey(self: *Runtime, cache_key: usize) !u8 {
        if (cache_key != 0) {
            for (0..self.max_slots) |i| {
                if (self.slot_active[i] and self.slot_keys[i] == cache_key) {
                    const s: u8 = @intCast(i);
                    self.last_trunk_slot = s;
                    return s;
                }
            }
        }
        for (0..self.max_slots) |i| {
            if (!self.slot_active[i]) {
                const slot: u8 = @intCast(i);
                const gen = self.next_req_gen;
                self.next_req_gen +%= 1;
                if (self.next_req_gen == 0) self.next_req_gen = 1;
                try self.beginRequest(slot, gen, null);
                self.slot_keys[i] = cache_key;
                self.mtp_keys[i] = 0;
                if (cache_key != 0) {
                    for (&self.pending_mtp_pairs) |*p| {
                        if (p.trunk_key == cache_key and p.mtp_key != 0) {
                            self.mtp_keys[i] = p.mtp_key;
                            break;
                        }
                    }
                }
                self.last_trunk_slot = slot;
                return slot;
            }
        }
        return error.NoFreeSlot;
    }

    /// Pairs an MTP head's `KVCache` identity with the active (or not-yet-bound) request slot of its trunk `KVCache`.
    pub fn pairMtpKey(self: *Runtime, trunk_cache_key: usize, mtp_cache_key: usize) void {
        if (api.core_mod.dryOn() or trunk_cache_key == 0 or mtp_cache_key == 0) return;
        for (0..self.max_slots) |i| {
            if (self.slot_active[i] and self.slot_keys[i] == trunk_cache_key) {
                self.mtp_keys[i] = mtp_cache_key;
            }
        }
        var free_idx: ?usize = null;
        for (&self.pending_mtp_pairs, 0..) |*p, idx| {
            if (p.trunk_key == trunk_cache_key or p.mtp_key == mtp_cache_key) {
                p.* = .{ .trunk_key = trunk_cache_key, .mtp_key = mtp_cache_key };
                return;
            }
            if (free_idx == null and p.trunk_key == 0) free_idx = idx;
        }
        const dst = free_idx orelse blk: {
            const idx = self.pending_mtp_next % self.pending_mtp_pairs.len;
            self.pending_mtp_next +%= 1;
            break :blk idx;
        };
        self.pending_mtp_pairs[dst] = .{ .trunk_key = trunk_cache_key, .mtp_key = mtp_cache_key };
    }

    /// Binds an MTP head layer to its paired trunk request slot so MTP never consumes a second slot.
    pub fn bindSlotForMtp(self: *Runtime, mtp_cache_key: usize) !u8 {
        if (mtp_cache_key != 0) {
            for (0..self.max_slots) |i| {
                if (self.slot_active[i] and self.mtp_keys[i] == mtp_cache_key) return @intCast(i);
            }
            for (self.pending_mtp_pairs) |p| {
                if (p.mtp_key == mtp_cache_key and p.trunk_key != 0) {
                    for (0..self.max_slots) |i| {
                        if (self.slot_active[i] and self.slot_keys[i] == p.trunk_key) {
                            self.mtp_keys[i] = mtp_cache_key;
                            return @intCast(i);
                        }
                    }
                }
            }
        }
        if (self.last_trunk_slot) |s| {
            if (s < self.max_slots and self.slot_active[s] and self.mtp_keys[s] == 0) {
                self.mtp_keys[s] = mtp_cache_key;
                return s;
            }
        }
        for (0..self.max_slots) |i| {
            if (self.slot_active[i] and self.mtp_keys[i] == 0) {
                self.mtp_keys[i] = mtp_cache_key;
                return @intCast(i);
            }
        }
        if (self.last_trunk_slot) |s| {
            if (s < self.max_slots and self.slot_active[s]) return s;
        }
        return self.bindSlotForKey(mtp_cache_key);
    }

    /// Releases all active request slots (used on `Trunk.resetCache`).
    pub fn resetAllSlots(self: *Runtime) void {
        for (0..self.max_slots) |i| {
            if (self.slot_active[i]) {
                _ = self.endRequest(@intCast(i), null) catch {};
            }
        }
    }

    /// Marks `(req_slot, layer_ord)` as actively bound to an `SSMCacheEntry` so `releaseLayer`
    /// can automatically recycle `req_slot` once all bound layers detach.
    pub fn markLayerBound(self: *Runtime, req_slot: u8, layer_ord: u8) void {
        if (api.core_mod.dryOn()) return;
        if (req_slot < self.max_slots and layer_ord < 64) {
            self.bound_mask[req_slot] |= (@as(u64, 1) << @intCast(layer_ord));
        }
    }

    /// Releases a single layer's tails/pages (e.g. MTP reset or SSM entry teardown).
    pub fn releaseLayer(self: *Runtime, req_slot: u8, layer_ord: u8) void {
        if (api.core_mod.dryOn()) return;
        if (req_slot >= self.max_slots or layer_ord >= self.offloaded_layers) return;
        if (!self.slot_active[req_slot]) return;
        self.flushEpoch(api.stream()) catch {};
        if (self.slot_teardown_census[req_slot] == null and self.bound_mask[req_slot] != 0) {
            self.slot_teardown_census[req_slot] = self.manager.pool.census();
        }
        const st = &self.layers[req_slot][layer_ord];
        self.releaseDirectUnsealedPages(req_slot, layer_ord, 0, false);
        st.tails.releaseAll(self.manager);
        @memset(self.pageLutSlice(req_slot, layer_ord), -1);
        self.flushDeferredSealsForSlot(req_slot, layer_ord, null, true);
        st.pos = 0;
        st.dense_retired = false;
        const off_l: usize = self.offloaded_layers;
        self.prev_pages_len[@as(usize, req_slot) * off_l + layer_ord] = 0;
        if (layer_ord < 64) {
            self.bound_mask[req_slot] &= ~(@as(u64, 1) << @intCast(layer_ord));
        }
        if (self.slot_keys[req_slot] != 0 and self.bound_mask[req_slot] == 0) {
            _ = self.endRequest(req_slot, null) catch {};
            return;
        }
        _ = self.manager.truncateLayer(req_slot, layer_ord, 0) catch {};
    }

    /// Promotes recent prefill-tail pages for `(req_slot, layer_ord)` within the 15% pool cap.
    pub fn warmPrefillTail(self: *Runtime, req_slot: u8, layer_ord: u8, logical_kL: u32) void {
        if (api.core_mod.dryOn()) return;
        if (req_slot >= self.max_slots or layer_ord >= self.offloaded_layers) return;
        if (!self.slot_active[req_slot] or logical_kL == 0) return;
        const layout = self.layer_layouts[layer_ord];
        const total_pages: u32 = @intCast((@as(usize, logical_kL) + layout.page_tokens - 1) / layout.page_tokens);
        var active_reqs: u32 = 0;
        for (0..self.max_slots) |i| {
            if (self.slot_active[i]) active_reqs += 1;
        }
        _ = arch_kv.warmLayerTail(
            &self.manager.pool,
            req_slot,
            self.slot_gen[req_slot],
            layer_ord,
            self.offloaded_layers,
            self.n_slabs,
            active_reqs,
            total_pages,
        );
    }

    pub fn truncateCallback(raw: *anyopaque, req_slot: u8, layer_ord: u8, keep_pos: usize) anyerror!void {
        const self: *Runtime = @ptrCast(@alignCast(raw));
        try self.truncateLayer(req_slot, layer_ord, keep_pos, api.stream());
    }

    pub fn releaseCallback(raw: *anyopaque, req_slot: u8, layer_ord: u8) void {
        const self: *Runtime = @ptrCast(@alignCast(raw));
        self.releaseLayer(req_slot, layer_ord);
    }

    pub fn hasDeferredSeals(self: *Runtime, req_slot: u8) bool {
        return self.seals.hasForSlot(req_slot);
    }

    pub fn deferSeal(self: *Runtime, req_slot: u8, layer_ord: u8, page_id: u32, slab: SlabId, ready_seq: u64) void {
        self.seals.deferSeal(self.manager, self.ev_gpu_step, &self.next_seq, &self.next_seq_atomic, &self.poisoned, .{
            .slab = slab,
            .ready_seq = ready_seq,
            .req_slot = req_slot,
            .layer_ord = layer_ord,
            .page_id = page_id,
        });
    }

    pub fn flushDeferredSealsForSlot(self: *Runtime, req_slot: u8, layer_filter: ?u8, drop_from_page: ?u32, release_all: bool) void {
        self.seals.flushForSlotFiltered(self.manager, req_slot, layer_filter, drop_from_page, release_all);
    }

    /// Pre-allocates pinned tail slabs for tokens `[pos0 .. pos0 + t)` of `(req_slot, layer_ord)`
    /// BEFORE `encodeExternalSignal`, returning bit-packed `(slab_id << 4) | sub_blk` per QSA block.
    pub fn prepareTailBlocks(self: *Runtime, req_slot: u8, layer_ord: u8, pos0: usize, t: usize, s: api.Stream) !PreparedBlocks {
        if (req_slot >= self.max_slots or layer_ord >= self.offloaded_layers) return error.InvalidSlot;
        if (t == 0) return .{};
        const layout = self.layer_layouts[layer_ord];
        const first_blk: u32 = @intCast(pos0 / layout.ratio);
        const last_blk: u32 = @intCast((pos0 + t - 1) / layout.ratio);
        const n_blks_u32: u32 = last_blk - first_blk + 1;
        if (n_blks_u32 > max_tail_blocks) return error.Qwen4TailOverflow;
        const first_page: u32 = first_blk / layout.blocks_per_slab;
        const last_page: u32 = last_blk / layout.blocks_per_slab;
        if (last_page - first_page + 1 > max_tail_frames) return error.Qwen4TailOverflow;

        var out: PreparedBlocks = .{
            .first_blk = first_blk,
            .n_blks = @intCast(n_blks_u32),
        };
        if (api.core_mod.dryOn()) {
            for (0..out.n_blks) |i| {
                const sub = (first_blk + @as(u32, @intCast(i))) % layout.blocks_per_slab;
                out.phys[i] = SlabLayout.packPhysBlk(0, sub);
            }
            return out;
        }

        const st = &self.layers[req_slot][layer_ord];

        var missing: usize = 0;
        var p: u32 = first_page;
        while (p <= last_page) : (p += 1) {
            if (st.tails.find(p) == null) missing += 1;
        }
        if (self.direct_lut_active.load(.acquire) and !self.canKeepDirectLut(missing, last_page)) {
            try self.transitionFromDirectLut(s);
        }
        if (@as(usize, st.tails.len) + missing > max_tail_frames) {
            if (self.direct_lut_active.load(.acquire)) {
                arch_kv.ageDirectTails(&st.tails, &st.direct_unsealed_hi, first_page, 0);
            } else {
                try self.flushEpoch(s);
                self.sealCompletedTailsNow(st, first_page, 0);
            }
        }

        // Proactively seal any completed deferred tail slabs BEFORE `allocTail` so the background
        // flusher receives dirty pages continuously and `Manager.allocTail` never stalls waiting
        // on unsealed `pinned_tail` frames!
        if (missing > 0 and !self.direct_lut_active.load(.acquire)) {
            self.seals.drainReady(self.manager, self.ev_gpu_step.signaledValue());
            if (self.manager.pool.occupiedCount() + missing >= self.n_slabs and self.hasDeferredSeals(req_slot)) {
                try self.flushEpoch(s);
                self.flushDeferredSealsForSlot(req_slot, null, null, false);
            }
        }

        p = first_page;
        while (p <= last_page) : (p += 1) {
            if (st.tails.find(p) == null) {
                const slab = self.manager.allocTail(req_slot, layer_ord, p) catch |e| retry: {
                    if (e == error.PoolExhausted) {
                        if (self.direct_lut_active.load(.acquire)) try self.transitionFromDirectLut(s);
                        try self.flushEpoch(s);
                        self.flushDeferredSealsForSlot(req_slot, null, null, false);
                        for (0..8) |_| {
                            if (self.manager.flushStep(true) == .idle) break;
                        }
                        break :retry try self.manager.allocTail(req_slot, layer_ord, p);
                    }
                    return e;
                };
                errdefer self.manager.releaseTail(slab);
                if (self.direct_lut_active.load(.acquire) and p < self.lut_stride) {
                    self.pageLutSlice(req_slot, layer_ord)[p] = @intCast(slab);
                }
                try st.tails.append(.{ .page_id = p, .slab = slab, .write_seq = 0 });
            }
        }

        var b: u32 = first_blk;
        while (b <= last_blk) : (b += 1) {
            const ps = layout.logicalToPageSub(b);
            const idx = st.tails.find(ps.page_id).?;
            out.phys[b - first_blk] = SlabLayout.packPhysBlk(st.tails.frames[idx].slab, ps.sub_blk);
        }
        return out;
    }

    /// Updates layer position and defers sealing of aged completed tail pages strictly past `keep_unsealed_tails`.
    /// `signal_seq` is the PRE-append `ev_gpu_step` sequence (`rw.seq`), so completion is safe at `signal_seq + 1`.
    pub fn commitAppend(self: *Runtime, req_slot: u8, layer_ord: u8, old_pos: usize, added: usize, signal_seq: u64) void {
        const safe_seq: u64 = if (signal_seq > 0) signal_seq + 1 else 0;
        self.commitAppendAtSeq(req_slot, layer_ord, old_pos, added, safe_seq);
    }

    /// Variant for a POST-append fence (`signalAppendFence()`), where `ev_gpu_step >= fence_seq`
    /// already proves the `appendKvSlab` GPU write has completed (no `+ 1`!).
    pub fn commitAppendFenced(self: *Runtime, req_slot: u8, layer_ord: u8, old_pos: usize, added: usize, fence_seq: u64) void {
        self.commitAppendAtSeq(req_slot, layer_ord, old_pos, added, fence_seq);
    }

    fn commitAppendAtSeq(self: *Runtime, req_slot: u8, layer_ord: u8, old_pos: usize, added: usize, safe_seq: u64) void {
        if (api.core_mod.dryOn()) return;
        const st = &self.layers[req_slot][layer_ord];
        st.pos = old_pos + added;
        if (added == 0) return;

        const layout = self.layer_layouts[layer_ord];
        const first_page: u32 = @intCast((old_pos / layout.ratio) / layout.blocks_per_slab);
        const last_page: u32 = @intCast(((st.pos - 1) / layout.ratio) / layout.blocks_per_slab);

        for (0..st.tails.len) |i| {
            const f = &st.tails.frames[i];
            if (f.page_id >= first_page and f.page_id <= last_page) {
                f.write_seq = @max(f.write_seq, safe_seq);
            }
        }
        const cur_page: u32 = @intCast((st.pos / layout.ratio) / layout.blocks_per_slab);
        const keep: usize = self.keep_unsealed_tails;
        if (self.direct_lut_active.load(.acquire)) {
            arch_kv.ageDirectTails(&st.tails, &st.direct_unsealed_hi, cur_page, keep);
            return;
        }
        var i: usize = 0;
        while (i < st.tails.len and @as(usize, st.tails.len) > keep) {
            const f = st.tails.frames[i];
            if (f.page_id < cur_page) {
                const removed = st.tails.orderedRemove(i);
                self.deferSeal(req_slot, layer_ord, removed.page_id, removed.slab, removed.write_seq);
            } else {
                i += 1;
            }
        }
    }

    fn sealCompletedTailsNow(self: *Runtime, st: *LayerSlotState, before_page: u32, keep: usize) void {
        var i: usize = 0;
        while (i < st.tails.len and @as(usize, st.tails.len) > keep) {
            const f = st.tails.frames[i];
            if (f.page_id < before_page) {
                const removed = st.tails.orderedRemove(i);
                self.manager.sealTail(removed.slab);
            } else {
                i += 1;
            }
        }
    }

    /// Seals all pinned tail slabs of `(req_slot, layer_ord)` after GPU sync (used prior to `.kvp` commit).
    pub fn sealAllLayerTails(self: *Runtime, req_slot: u8, layer_ord: u8, s: api.Stream) !void {
        if (api.core_mod.dryOn()) return;
        if (self.direct_lut_active.load(.acquire)) try self.transitionFromDirectLut(s);
        try self.flushEpoch(s);
        self.layers[req_slot][layer_ord].tails.sealAll(self.manager);
    }

    /// Bulk-hydrates `(req_slot, layer_ord)` from its already-prefilled seed pages up to `target_tokens`
    /// directly onto SSD via `Manager.hydrateFrozenLayerFrom` (cycling up to 32 real seed KV pages in
    /// coalesced 256 KiB `pwritev`s), allocating a pinned partial tail slab when `target_tokens % page_tokens != 0`.
    /// Benchmark-only path gated by `SUSHI_KV_OFFLOAD_BENCH_HYDRATE_TOKENS`. Returns bytes written to `.kvp`.
    pub fn hydrateBenchLayer(self: *Runtime, req_slot: u8, layer_ord: u8, target_tokens: usize, s: api.Stream) !u64 {
        if (api.core_mod.dryOn()) return 0;
        if (req_slot >= self.max_slots or layer_ord >= self.offloaded_layers) return error.InvalidSlot;
        const st = &self.layers[req_slot][layer_ord];
        if (target_tokens <= st.pos) return 0;
        const layout = self.layer_layouts[layer_ord];
        const seed_full_pages: u32 = @intCast(st.pos / layout.page_tokens);
        const target_full_pages: u32 = @intCast(target_tokens / layout.page_tokens);
        const rem_tok: usize = target_tokens % layout.page_tokens;
        if (seed_full_pages == 0 or target_full_pages <= seed_full_pages) return 0;

        try self.transitionFromDirectLut(s);
        try self.sealAllLayerTails(req_slot, layer_ord, s);
        while (self.manager.flushStep(true) != .idle) {}

        const n_tpl: usize = @min(@as(usize, seed_full_pages), 32);
        const page_bytes: usize = self.geometry.page_bytes;
        const tpl_backing = try self.gpa.alloc(u8, n_tpl * page_bytes);
        defer self.gpa.free(tpl_backing);
        var tpl_slices: [32][]const u8 = undefined;
        var valid_tpl: usize = 0;
        for (0..n_tpl) |pi| {
            const dst = tpl_backing[valid_tpl * page_bytes ..][0..page_bytes];
            const h = try self.manager.hydrateBoundary(req_slot, layer_ord, @intCast(pi), dst);
            if (h != .absent) {
                tpl_slices[valid_tpl] = dst;
                valid_tpl += 1;
            }
        }
        if (valid_tpl == 0) return error.PageNotOnDisk;

        const written = try self.manager.hydrateFrozenLayerFrom(
            req_slot,
            layer_ord,
            seed_full_pages,
            target_full_pages,
            tpl_slices[0..valid_tpl],
        );
        if (rem_tok > 0) {
            const slab = try self.manager.allocTail(req_slot, layer_ord, target_full_pages);
            errdefer self.manager.releaseTail(slab);
            @memcpy(self.manager.pool.slabBytes(slab), tpl_slices[0]);
            try st.tails.append(.{ .page_id = target_full_pages, .slab = slab, .write_seq = 0 });
        }
        st.pos = target_tokens;
        return written;
    }

    /// Atomic per-layer rollback/truncation (hooked alongside `rollbackQsaAux` and `qwen4MtpTruncate`):
    /// - Fast path (normal MTP partial-accept rollback inside pinned unsealed tail slabs): ZERO `flushEpoch`
    ///   syncs, ZERO SSD writes, and ZERO `manager.truncateLayer` calls!
    /// - Slow path (deep rollback past unsealed tails into sealed/SSD pages): hydrates any unpinned partial
    ///   boundary page (`new_pos % page_tokens != 0`) BEFORE per-layer `manager.truncateLayer(req_slot, layer_ord, keep_pages)`,
    ///   leaving every other layer on `req_slot` (including mixed `page_tokens` kv8 trunk vs BF16 MTP) completely untouched.
    pub fn truncateLayer(self: *Runtime, req_slot: u8, layer_ord: u8, new_pos: usize, s: api.Stream) !void {
        if (api.core_mod.dryOn()) return;
        if (req_slot >= self.max_slots or layer_ord >= self.offloaded_layers) return error.InvalidSlot;

        const st = &self.layers[req_slot][layer_ord];
        defer if (st.pos == 0) {
            st.dense_retired = false;
        };
        if (new_pos >= st.pos) return;

        const layout = self.layer_layouts[layer_ord];
        const keep_pages: u32 = @intCast(new_pos / layout.page_tokens);
        const rem: usize = new_pos % layout.page_tokens;
        const drop_from: u32 = if (rem == 0) keep_pages else keep_pages + 1;

        // Direct LUT path: every page is `.pinned_tail` in RAM & `page_lut` (zero SSD I/O, zero `hydrateBoundary`).
        if (self.direct_lut_active.load(.acquire)) {
            var need_drop = drop_from < st.direct_unsealed_hi;
            for (0..st.tails.len) |ti| {
                if (st.tails.frames[ti].page_id >= drop_from) {
                    need_drop = true;
                    break;
                }
            }
            if (need_drop) {
                try api.synchronize(s);
                st.tails.dropFrom(self.manager, self.pageLutSlice(req_slot, layer_ord), drop_from);
                self.releaseDirectUnsealedPages(req_slot, layer_ord, drop_from, false);
            }
            if (rem > 0 and st.tails.find(keep_pages) == null and keep_pages < st.direct_unsealed_hi and keep_pages < self.lut_stride) {
                const raw_id = self.pageLutSlice(req_slot, layer_ord)[keep_pages];
                if (raw_id >= 0) {
                    if (@as(usize, st.tails.len) >= max_tail_frames) {
                        arch_kv.ageDirectTails(&st.tails, &st.direct_unsealed_hi, keep_pages, max_tail_frames - 1);
                    }
                    try st.tails.append(.{ .page_id = keep_pages, .slab = @intCast(raw_id), .write_seq = 0 });
                }
            }
            st.pos = new_pos;
            return;
        }

        // Fast path: rollback stays strictly inside this layer's pinned unsealed tail slabs
        // (no sealed/SSD pages affected and no deferred seals >= keep_pages).
        if (st.tails.len > 0) {
            var min_tail_page: u32 = st.tails.frames[0].page_id;
            for (1..st.tails.len) |ti| {
                min_tail_page = @min(min_tail_page, st.tails.frames[ti].page_id);
            }
            if (min_tail_page <= keep_pages and !self.seals.hasForLayerFrom(req_slot, layer_ord, keep_pages)) {
                var need_drop = false;
                var need_sync = false;
                const observed_seq = self.ev_gpu_step.signaledValue();
                for (0..st.tails.len) |ti| {
                    const f = st.tails.frames[ti];
                    if (f.page_id >= drop_from) {
                        need_drop = true;
                        if (f.write_seq != 0 and observed_seq < f.write_seq) need_sync = true;
                    }
                }
                if (need_drop) {
                    if (need_sync) try self.flushEpoch(s);
                    st.tails.dropFrom(self.manager, null, drop_from);
                }
                st.pos = new_pos;
                return;
            }
        }

        // Slow path: rollback reaches sealed or SSD-backed pages on THIS layer only.
        try self.flushEpoch(s);
        self.flushDeferredSealsForSlot(req_slot, layer_ord, drop_from, false);
        st.tails.dropFrom(self.manager, null, drop_from);

        // Hydrate any unpinned partial boundary page into a temporary buffer BEFORE `truncateLayer` (zero alias!).
        const boundary_buf: ?[]u8 = if (rem > 0 and st.tails.find(keep_pages) == null)
            try arch_kv.hydrateBoundaryBuf(self.gpa, self.manager, req_slot, layer_ord, keep_pages)
        else
            null;
        defer if (boundary_buf) |b| self.gpa.free(b);

        _ = try self.manager.truncateLayer(req_slot, layer_ord, keep_pages);

        if (boundary_buf) |buf| {
            const slab = try arch_kv.allocTailFromBuf(self.manager, req_slot, layer_ord, keep_pages, buf);
            errdefer self.manager.releaseTail(slab);
            try st.tails.append(.{ .page_id = keep_pages, .slab = slab, .write_seq = 0 });
        }
        st.pos = new_pos;
    }

    /// Hydrates a partial boundary page after a Two-FD `.kvp` restore (hydrates BEFORE `allocTail` — zero alias!).
    pub fn hydrateBoundaryTail(self: *Runtime, req_slot: u8, layer_ord: u8, page_id: u32) !bool {
        const st = &self.layers[req_slot][layer_ord];
        if (st.tails.find(page_id) != null) return true;
        const slab = (try arch_kv.hydrateBoundaryToSlab(self.gpa, self.manager, req_slot, layer_ord, page_id)) orelse return false;
        errdefer self.manager.releaseTail(slab);
        try st.tails.append(.{ .page_id = page_id, .slab = slab, .write_seq = 0 });
        return true;
    }

    /// Snapshots all offloaded pages of `trunk_cache_key`'s active request slot into a sealed
    /// `e<entry_id>.kvp` + `e<entry_id>.kvi` sidecar in `kvp_dir` (for `DiskTier.adoptSealedKvp`),
    /// without transitioning out of Direct LUT mode or mutating the live request.
    /// Returns `false` if no offload slot is bound to `trunk_cache_key` or no pages are present.
    pub fn snapshotSlotToKvp(
        self: *Runtime,
        trunk_cache_key: usize,
        kvp_dir: []const u8,
        entry_id: u64,
        limit_pos: usize,
        mtp_pos_opt: ?usize,
        s: api.Stream,
    ) !bool {
        if (api.core_mod.dryOn() or trunk_cache_key == 0 or limit_pos == 0) return false;
        const req_slot: u8 = blk: {
            for (0..self.max_slots) |i| {
                if (self.slot_active[i] and self.slot_keys[i] == trunk_cache_key) break :blk @intCast(i);
            }
            return false;
        };

        try api.synchronize(s);
        if (!self.direct_lut_active.load(.acquire)) {
            self.seals.drainReady(self.manager, self.ev_gpu_step.signaledValue());
        }

        var n_pages: [max_offload_layers]u32 = @splat(0);
        var max_pages_snap: u32 = 0;
        for (0..self.offloaded_layers) |l| {
            const st = &self.layers[req_slot][l];
            const layout = self.layer_layouts[l];
            const is_mtp = self.mtp_layer_ord != null and l == self.mtp_layer_ord.?;
            const layer_tokens: usize = if (is_mtp)
                (if (mtp_pos_opt) |mp| @min(st.pos, mp) else 0)
            else
                @min(st.pos, limit_pos);
            if (layer_tokens > 0) {
                const np: u32 = @intCast((layer_tokens + layout.page_tokens - 1) / layout.page_tokens);
                n_pages[l] = np;
                max_pages_snap = @max(max_pages_snap, np);
            }
        }
        if (max_pages_snap == 0) return false;

        const Ctx = struct { rt: *Runtime, req_slot: u8 };
        try arch_kv.kvpSnapshotPages(
            self.gpa,
            self.gov,
            kvp_dir,
            entry_id,
            self.geometry.page_bytes,
            self.offloaded_layers,
            n_pages[0..self.offloaded_layers],
            max_pages_snap,
            Ctx{ .rt = self, .req_slot = req_slot },
            struct {
                fn readPage(ctx: Ctx, lo: u8, pg: u32, dst: []u8) anyerror!void {
                    if (ctx.rt.direct_lut_active.load(.acquire) and pg < ctx.rt.lut_stride) {
                        const raw_slab = ctx.rt.pageLutSlice(ctx.req_slot, lo)[pg];
                        if (raw_slab < 0) return error.PageNotOnDisk;
                        @memcpy(dst, ctx.rt.manager.pool.slabBytes(@intCast(raw_slab)));
                    } else {
                        const h = try ctx.rt.manager.hydrateBoundary(ctx.req_slot, lo, pg, dst);
                        if (h == .absent) return error.PageNotOnDisk;
                    }
                }
            }.readPage,
        );
        return true;
    }

    /// Restores a sealed `e<entry_id>.kvp` + `e<entry_id>.kvi` sidecar from `kvp_dir` into a freshly
    /// bound request slot for `trunk_cache_key` (and optional `mtp_cache_key`).
    /// - Fast path (Direct LUT fits): parallel `W=16` `preadBatch` straight into `slab_pool` + `page_lut`,
    ///   staying in Zero-Event Direct LUT mode (`direct_lut_active == true`)!
    /// - Overflow path (> slab pool): one-shot `transitionFromDirectLut`, attaches `base` zero-copy for
    ///   on-demand SSD paging, and hydrates partial boundary tails.
    pub fn restoreSlotFromKvp(
        self: *Runtime,
        trunk_cache_key: usize,
        mtp_cache_key: usize,
        kvp_dir: []const u8,
        entry_id: u64,
        restored_tokens: usize,
        mtp_restored_tokens: usize,
        s: api.Stream,
    ) !u8 {
        if (api.core_mod.dryOn() or trunk_cache_key == 0 or restored_tokens == 0) return error.InvalidSlot;
        var layer_tokens: [max_offload_layers]usize = @splat(0);
        for (0..self.offloaded_layers) |l| {
            const is_mtp = self.mtp_layer_ord != null and l == self.mtp_layer_ord.?;
            layer_tokens[l] = if (is_mtp) mtp_restored_tokens else restored_tokens;
        }
        const val = try arch_kv.openAndValidateKvpBase(
            max_offload_layers,
            self.gpa,
            kvp_dir,
            entry_id,
            self.geometry.page_bytes,
            self.offloaded_layers,
            layer_tokens[0..self.offloaded_layers],
            self,
            struct {
                fn rps(rt: *const Runtime, ord: u8) usize {
                    return rt.layer_layouts[ord].page_tokens;
                }
            }.rps,
        );
        const base = val.base;
        var base_owned = true;
        errdefer if (base_owned) base.close();
        if (val.total_pages == 0) return error.PageNotOnDisk;
        if (val.max_page_id >= self.manager.st.max_pages) return error.PageOutOfRange;

        const req_slot = try self.bindSlotForKey(trunk_cache_key);
        errdefer _ = self.endRequest(req_slot, null) catch {};
        if (mtp_cache_key != 0) self.pairMtpKey(trunk_cache_key, mtp_cache_key);

        if (self.direct_lut_active.load(.acquire) and self.canKeepDirectLut(val.total_pages, val.max_page_id)) {
            errdefer {
                for (0..self.offloaded_layers) |el| {
                    self.releaseDirectUnsealedPages(req_slot, @intCast(el), 0, false);
                    self.layers[req_slot][el].tails.releaseAll(self.manager);
                }
            }
            const Ctx = struct { rt: *Runtime, req_slot: u8 };
            try arch_kv.kvpReadDirectPages(
                self.manager,
                base,
                req_slot,
                self.offloaded_layers,
                val.n_pages[0..self.offloaded_layers],
                self.keep_unsealed_tails,
                Ctx{ .rt = self, .req_slot = req_slot },
                struct {
                    fn onPage(ctx: Ctx, lo: u8, pg: u32, slab: SlabId, keep_tail: bool) anyerror!void {
                        const st = &ctx.rt.layers[ctx.req_slot][lo];
                        st.direct_unsealed_hi = pg + 1;
                        ctx.rt.pageLutSlice(ctx.req_slot, lo)[pg] = @intCast(slab);
                        if (keep_tail) try st.tails.append(.{ .page_id = pg, .slab = slab, .write_seq = 0 });
                    }
                }.onPage,
            );
            for (0..self.offloaded_layers) |l| {
                if (val.n_pages[l] == 0) continue;
                const st = &self.layers[req_slot][l];
                st.direct_unsealed_hi = val.n_pages[l];
                st.pos = layer_tokens[l];
                st.dense_retired = true;
            }
            base.close();
            base_owned = false;
            return req_slot;
        }

        // Overflow path: transition to Split-CB SSD offload and attach `base` zero-copy.
        try self.transitionFromDirectLut(s);
        var layer_limits: [max_offload_layers]u32 = @splat(0);
        for (0..self.offloaded_layers) |l| {
            layer_limits[l] = @intCast(layer_tokens[l] / self.layer_layouts[l].page_tokens);
        }
        try self.manager.attachExternalBase(req_slot, base, layer_limits[0..self.offloaded_layers]);
        self.setKvpPin(req_slot, null);
        base_owned = false;
        for (0..self.offloaded_layers) |l| {
            const lo: u8 = @intCast(l);
            const tok = layer_tokens[l];
            if (tok == 0) continue;
            const layout = self.layer_layouts[l];
            const st = &self.layers[req_slot][l];
            st.pos = tok;
            st.dense_retired = true;
            if (tok % layout.page_tokens != 0) {
                const partial_pg: u32 = @intCast(tok / layout.page_tokens);
                _ = try self.hydrateBoundaryTail(req_slot, lo, partial_pg);
            }
        }
        return req_slot;
    }

    // ── Encode-Ahead GPU <-> CPU Window Resolution ───────────────────────────────────────────────

    /// Enqueues a single- or multi-request QSA block resolution job (`blocks` -> `(slab_id << 4) | sub_blk`),
    /// stages `blocks_arr` (and tiled `counts_arr`) into persistent `.mapped` external ring buffers on GPU so
    /// zero plan-arena tensors are ever retained past `scheduleResolve`, emits `ev_gpu_step = seq`, and returns
    /// wrapped `phys_arrs` + `tail_arrs`. Strict no-op during `plan.Mode.dry`.
    pub fn scheduleResolve(self: *Runtime, reqs: []const ResolveReq) !ResolvedWindow {
        if (reqs.len == 0 or reqs.len > max_joined_reqs) return error.InvalidSlot;
        var out: ResolvedWindow = .{ .n_reqs = @intCast(reqs.len) };
        errdefer out.deinit();

        if (api.core_mod.dryOn()) {
            var elem_off: u32 = 0;
            var tail_off: u32 = 0;
            for (reqs, 0..) |r, i| {
                const elems: u32 = std.math.mul(u32, r.rows, r.cols) catch continue;
                const use_pf = reqs.len == 1 and self.prefill_entries > 0 and
                    (elems > self.entries_per_window or r.rows > self.max_tail_rows_per_window) and
                    elems <= self.prefill_entries and r.rows <= self.prefill_max_tiles;
                const byte_off = if (use_pf) @as(usize, 0) else @as(usize, elem_off) * @sizeOf(i32);
                const slab_ext = if (use_pf) self.slabs.prefill_phys_ext else self.slabs.phys_ext;
                out.phys_arrs[i] = try api.wrapExternalSlab(
                    slab_ext,
                    byte_off,
                    &.{ 1, @intCast(r.rows), @intCast(r.cols) },
                    .int32,
                );
                if (r.kind == .rows) {
                    const tail_ext = if (use_pf) self.prefill_counts_ext.? else self.tail_slab_ext;
                    const tail_off_b = if (use_pf) @as(usize, 0) else @as(usize, tail_off) * @sizeOf(i32);
                    out.tail_arrs[i] = try api.wrapExternalSlab(
                        tail_ext,
                        tail_off_b,
                        &.{@intCast(r.rows)},
                        .int32,
                    );
                    tail_off += r.rows;
                }
                elem_off += elems;
            }
            return out;
        }

        if (self.poisoned.load(.acquire)) return error.Poisoned;

        // 1. Pre-validate bounds BEFORE acquiring a window slot or mutating `next_seq`.
        // Supports BOTH `.tiled` (non-NAX) and `.rows` (M5 Max NAX) wide prefill via the dedicated
        // single-slot `prefill_*_ext` buffers (`prefill_counts_ext` carries `.rows` `tail_phys`).
        const use_prefill_slab = reqs.len == 1 and self.prefill_entries > 0 and
            ((std.math.mul(u32, reqs[0].rows, reqs[0].cols) catch std.math.maxInt(u32)) > self.entries_per_window or reqs[0].rows > self.max_tail_rows_per_window);
        // Single-slot prefill buffers: drain the prior prefill job before overwriting at win_base=0.
        if (use_prefill_slab and self.last_prefill_seq > 0) try self.waitReady(self.last_prefill_seq);
        var job: ResolveJob = .{
            .n_reqs = @intCast(reqs.len),
            .is_prefill = true,
            .use_prefill_slab = use_prefill_slab,
        };
        var elem_off: u32 = 0;
        var tail_off: u32 = 0;
        const max_e: u32 = if (use_prefill_slab) self.prefill_entries else self.entries_per_window;
        const max_r: u32 = if (use_prefill_slab) self.prefill_max_tiles else self.max_tail_rows_per_window;
        for (reqs, 0..) |r, i| {
            const elems: u32 = std.math.mul(u32, r.rows, r.cols) catch return error.TooManyPhys;
            if ((std.math.add(u32, elem_off, elems) catch std.math.maxInt(u32)) > max_e) return error.TooManyPhys;
            if ((std.math.add(u32, tail_off, r.rows) catch std.math.maxInt(u32)) > max_r) return error.TooManyPhys;
            if (!r.is_prefill) job.is_prefill = false;
            job.reqs[i] = .{
                .req_slot = r.req_slot,
                .layer_ord = r.layer_ord,
                .kind = r.kind,
                .rows = r.rows,
                .cols = r.cols,
                .logical_kL = r.logical_kL,
                .blocks_ptr = 0,
                .counts_ptr = 0,
                .phys_elem_offset = elem_off,
                .tail_elem_offset = tail_off,
                .is_prefill = r.is_prefill,
            };
            elem_off += elems;
            tail_off += r.rows;
        }

        // 2. Acquire window slot (arm `errdefer abortCallback` so any later error never hangs worker).
        const win_slot = try self.manager.ring.acquire(10_000 * std.time.ns_per_ms);
        errdefer Engine.abortCallback(self, 0);
        const win_idx = win_slot.index;

        // 3. Stage `blocks_arr` (and tiled `counts_arr`) into persistent `.mapped` slabs on GPU
        //    (ephemeral wrappers freed immediately -> zero arena retains) and wrap output `phys_arrs`/`tail_arrs`.
        const cnt_ext = if (use_prefill_slab) self.prefill_counts_ext.? else self.counts_slab_ext;
        const win_base_elems: usize = if (use_prefill_slab) 0 else @as(usize, win_idx) * @as(usize, self.entries_per_window);
        const tail_base_elems: usize = if (use_prefill_slab) 0 else @as(usize, win_idx) * @as(usize, self.max_tail_rows_per_window);
        for (reqs, 0..) |r, i| {
            const byte_off = (win_base_elems + job.reqs[i].phys_elem_offset) * @sizeOf(i32);
            const staged = try self.slabs.stageTopkAndWrapPhysAt(
                use_prefill_slab,
                byte_off,
                &.{ 1, @intCast(r.rows), @intCast(r.cols) },
                r.blocks_arr,
            );
            job.reqs[i].blocks_ptr = staged.topk_ptr;
            out.phys_arrs[i] = staged.phys;
            const t_off = (tail_base_elems + job.reqs[i].tail_elem_offset) * @sizeOf(i32);
            if (r.kind == .rows) {
                const tail_ext = if (use_prefill_slab) self.prefill_counts_ext.? else self.tail_slab_ext;
                out.tail_arrs[i] = try api.wrapExternalSlab(
                    tail_ext,
                    t_off,
                    &.{@intCast(r.rows)},
                    .int32,
                );
            } else {
                job.reqs[i].counts_ptr = try arch_kv.stageInt32(cnt_ext, t_off, r.rows, r.counts_arr);
            }
        }

        // 4. Commit ring slot, enqueue job, emit `ev_gpu_step = seq` (orders GPU copies before CPU read).
        job.win_idx = win_idx;
        job.win_slot = win_slot;
        const seq = try Engine.commitAndSignal(self, win_slot, null, job);
        if (use_prefill_slab) self.last_prefill_seq = seq;
        out.seq = seq;
        out.win_idx = win_idx;
        return out;
    }

    pub fn lookaheadK(self: *const Runtime) u8 {
        return self.lookahead_k;
    }

    pub fn lookaheadRows(self: *const Runtime) u8 {
        return self.lookahead_rows;
    }

    /// Returns whether Early-Residual QSA Lookahead should fire for `(layer_ord, logical_pos)`:
    /// true during `dryOn()` (so arena probes size cleanly) or when `lookahead_k > 0` and pages
    /// actually spilled to SSD (skipping 4K in-RAM workloads with zero overhead).
    pub fn shouldLookahead(self: *const Runtime, layer_ord: u8, logical_pos: usize) bool {
        if (api.core_mod.dryOn()) return self.lookahead_k > 0;
        if (self.direct_lut_active.load(.acquire) or self.lookahead_k == 0 or layer_ord >= self.offloaded_layers) return false;
        const layout = self.layer_layouts[layer_ord];
        const layer_pages: usize = logical_pos / layout.page_tokens;
        const est_total_pages: usize = layer_pages * @as(usize, self.offloaded_layers);
        const usable_slabs: usize = self.n_slabs -| (@as(usize, self.offloaded_layers) * 2);
        return est_total_pages > usable_slabs or self.manager.engine.reads.load(.monotonic) > 0;
    }

    fn releaseLookaheadPinsLocked(self: *Runtime) void {
        if (self.la_win.n_pins > 0) {
            for (self.la_win.pins[0..self.la_win.n_pins]) |id| {
                self.manager.pool.unpinSlab(id);
            }
            self.la_win.n_pins = 0;
            self.la_win.n_phys = 0;
            self.la_win_pins_active.store(0, .release);
        }
        self.la_win.n_phys = 0;
        self.la_win_active = false;
        self.la_win_layer = std.math.maxInt(u8);
    }

    pub fn releaseLookaheadPins(self: *Runtime) void {
        const io_ = arch_kv.runtimeIo();
        self.la_mu.lockUncancelable(io_);
        defer self.la_mu.unlock(io_);
        self.releaseLookaheadPinsLocked();
    }

    /// Enqueues an Early-Residual QSA Lookahead prefetch job for a downstream sparse layer (`L`).
    /// Stages `r.blocks_arr` into `la_blocks_ext` (zero arena retain), emits `ev_gpu_step = seq`
    /// with NO `waitReady` stall, and wakes `workerMain` to fetch + pin `la_pages` via full `W=16`
    /// P0 `preadBatch` behind the intervening GDN+MoE layers. Strict no-op during `plan.Mode.dry`.
    pub fn scheduleLookahead(self: *Runtime, r: ResolveReq) !u64 {
        if (api.core_mod.dryOn()) return 0;
        if (self.poisoned.load(.acquire)) return error.Poisoned;
        if (r.req_slot >= self.max_slots or r.layer_ord >= self.offloaded_layers) return error.InvalidSlot;
        const elems: u32 = std.math.mul(u32, r.rows, r.cols) catch return 0;
        if (elems == 0 or elems > self.entries_per_window or r.rows > self.max_tail_rows_per_window) return 0;

        const la_idx: usize = @intCast(self.la_ring_next % W_INFLIGHT);
        // Ring-reuse race: never overwrite a lookahead slot the worker may still be reading.
        if (self.la_slot_seq[la_idx] != 0 and self.la_slot_done[la_idx].load(.acquire) < self.la_slot_seq[la_idx]) return 0;
        self.la_ring_next += 1;
        const byte_off: usize = la_idx * @as(usize, self.entries_per_window) * @sizeOf(i32);
        const blocks_ptr = try arch_kv.stageInt32(self.la_blocks_ext, byte_off, elems, r.blocks_arr);

        const seq = self.next_seq + 1;
        Engine.advanceSeq(self, seq);

        var job: ResolveJob = .{
            .seq = seq,
            .n_reqs = 1,
            .is_lookahead = true,
            .win_idx = @intCast(la_idx),
            .is_prefill = false,
        };
        job.reqs[0] = .{
            .req_slot = r.req_slot,
            .layer_ord = r.layer_ord,
            .kind = .rows,
            .rows = r.rows,
            .cols = r.cols,
            .logical_kL = r.logical_kL,
            .blocks_ptr = blocks_ptr,
            .is_prefill = false,
        };
        self.la_slot_seq[la_idx] = seq;
        try self.q.enqueue(&self.poisoned, job);
        errdefer Engine.abortCallback(self, seq);
        if (@import("build_options").test_seams and self.fail_lookahead_signal) return error.InjectedSignalFailure;
        try api.encodeExternalSignal(self.ev_gpu_step, seq);
        return seq;
    }

    pub fn stats(self: *const Runtime) RuntimeCounters {
        return self.counters();
    }

    pub fn counters(self: *const Runtime) RuntimeCounters {
        const ms = self.manager.stats();
        return .{
            .jobs_resolved = self.ctr.jobs_resolved.load(.acquire),
            .decode_jobs = self.decode_jobs.load(.acquire),
            .prefill_jobs = self.prefill_jobs.load(.acquire),
            .p0_requests = self.p0_requests.load(.acquire),
            .p0_lru_hits = self.p0_lru_hits.load(.acquire),
            .p0_residual_misses = self.p0_residual_misses.load(.acquire),
            .decode_p0_hits = self.decode_p0_hits.load(.acquire),
            .decode_p0_misses = self.decode_p0_misses.load(.acquire),
            .decode_early_misses = self.decode_early_misses.load(.acquire),
            .decode_steady_misses = self.decode_steady_misses.load(.acquire),
            .decode_trunk_misses = self.decode_trunk_misses.load(.acquire),
            .decode_mtp_misses = self.decode_mtp_misses.load(.acquire),
            .prefill_p0_hits = self.prefill_p0_hits.load(.acquire),
            .prefill_p0_misses = self.prefill_p0_misses.load(.acquire),
            .prefill_promoted = self.prefill_promoted.load(.acquire),
            .p1_prefetches = self.p1_prefetches.load(.acquire),
            .p1_hits = self.p1_hits.load(.acquire),
            .p1_fetched = self.p1_fetched.load(.acquire),
            .p1_dropped_busy = self.p1_dropped_busy.load(.acquire),
            .la_jobs = self.la_jobs.load(.acquire),
            .la_fetched = self.la_fetched.load(.acquire),
            .la_recall_hits = self.la_recall_hits.load(.acquire),
            .la_recall_total = self.la_recall_total.load(.acquire),
            .la_pread_ns_total = self.la_pread_ns_total.load(.acquire),
            .prefetches_issued = self.ctr.prefetches_issued.load(.acquire),
            .prefetches_skipped_expert = self.ctr.prefetches_skipped_expert.load(.acquire),
            .preads = ms.preads,
            .pwrites = ms.pwrites,
            .evictions = ms.evictions,
            .aborts = self.ctr.aborts.load(.acquire),
            .worker_errors = self.worker_errors.load(.acquire),
            .wait_ready_calls = self.ctr.wait_ready_calls.load(.acquire),
            .direct_lut_dispatches = self.ctr.direct_lut_hits.load(.acquire),
            .direct_lut_transitions = self.ctr.direct_to_ssd_transitions.load(.acquire),
            .cpu_resolve_ns_total = self.cpu_resolve_ns_total.load(.acquire),
            .cpu_resolve_ns_max = self.cpu_resolve_ns_max.load(.acquire),
            .decode_resolve_ns_total = self.decode_resolve_ns_total.load(.acquire),
            .decode_resolve_ns_max = self.decode_resolve_ns_max.load(.acquire),
            .p0_pread_ns_total = self.p0_pread_ns_total.load(.acquire),
            .decode_p0_pread_ns_total = self.decode_p0_pread_ns_total.load(.acquire),
            .p1_prefetch_ns_total = self.p1_prefetch_ns_total.load(.acquire),
        };
    }

    pub fn logTelemetry(self: *const Runtime, tag: []const u8) void {
        self.logTelemetryWithCensus(tag, self.manager.pool.census());
    }

    pub fn logTelemetryWithCensus(self: *const Runtime, tag: []const u8, pc: kv_offload.pool.Census) void {
        const st = self.counters();
        const dj_f: f64 = @floatFromInt(@max(st.decode_jobs, 1));
        const d_p0_tot = st.decode_p0_hits + st.decode_p0_misses;
        const d_hit_pct: f64 = if (d_p0_tot > 0)
            (@as(f64, @floatFromInt(st.decode_p0_hits)) * 100.0) / @as(f64, @floatFromInt(d_p0_tot))
        else
            100.0;
        const d_res_mean: f64 = @as(f64, @floatFromInt(st.decode_resolve_ns_total)) / (dj_f * 1000.0);
        const d_res_max: f64 = @as(f64, @floatFromInt(st.decode_resolve_ns_max)) / 1000.0;
        const d_p0_us: f64 = @as(f64, @floatFromInt(st.decode_p0_pread_ns_total)) / (dj_f * 1000.0);
        const p1_f: f64 = @floatFromInt(@max(st.prefetches_issued, 1));
        const p1_us: f64 = @floatFromInt(st.p1_prefetch_ns_total);
        const p1_us_mean: f64 = p1_us / (p1_f * 1000.0);
        const la_f: f64 = @floatFromInt(@max(st.la_jobs, 1));
        const la_recall_pct: f64 = if (st.la_recall_total > 0)
            (@as(f64, @floatFromInt(st.la_recall_hits)) * 100.0) / @as(f64, @floatFromInt(st.la_recall_total))
        else
            0.0;
        const la_pread_us: f64 = @as(f64, @floatFromInt(st.la_pread_ns_total)) / (la_f * 1000.0);
        var la_buf: [192]u8 = undefined;
        const la_str = std.fmt.bufPrint(&la_buf, "la(jobs={d} recall={d:.1}% fetched={d} pread_us={d:.1}) lut(disp={d} trans={d})", .{
            st.la_jobs,
            la_recall_pct,
            st.la_fetched,
            la_pread_us,
            st.direct_lut_dispatches,
            st.direct_lut_transitions,
        }) catch "la(...)";
        log.info(
            "[qwen4-offload] {s}: decode(jobs={d} p0_hits={d} ({d:.1}%) p0_misses={d} early_m={d} steady_m={d} trunk_m={d} mtp_m={d} resolve_us(mean={d:.1},max={d:.1}) p0_pread_us={d:.1}) {s} prefill(jobs={d} p0_hits={d} p0_misses={d} promo={d}) p1(hints={d} hits={d} fetched={d} dropped_busy={d} us={d:.1}) pool(prot={d}/{d} prob={d} scan={}) io(preads={d} pwrites={d} evictions={d} waits={d})\n",
            .{
                tag,
                st.decode_jobs,
                st.decode_p0_hits,
                d_hit_pct,
                st.decode_p0_misses,
                st.decode_early_misses,
                st.decode_steady_misses,
                st.decode_trunk_misses,
                st.decode_mtp_misses,
                d_res_mean,
                d_res_max,
                d_p0_us,
                la_str,
                st.prefill_jobs,
                st.prefill_p0_hits,
                st.prefill_p0_misses,
                st.prefill_promoted,
                st.p1_prefetches,
                st.p1_hits,
                st.p1_fetched,
                st.p1_dropped_busy,
                p1_us_mean,
                pc.prot_n,
                pc.prot_cap,
                pc.prob_n,
                pc.scan_mode,
                st.preads,
                st.pwrites,
                st.evictions,
                st.wait_ready_calls,
            },
        );
    }

    // ── CPU Listener & Resolver Thread (P0) + Dedicated P1 Prefetch Thread ────────────────────────

    inline fn p1YieldReason(self: *const Runtime, my_gen: u64) P1Yield {
        if (self.p1_stop.load(.acquire) or
            self.poisoned.load(.acquire) or
            self.p0_resolving.load(.acquire) or
            self.gov.inflight_p0.load(.acquire) > 0 or
            self.gov.expert_active.load(.acquire) > 0)
        {
            return .busy;
        }
        if (self.p1_hint_gen.load(.acquire) != my_gen) return .superseded;
        return .none;
    }

    fn postP1Hint(
        self: *Runtime,
        batch_gen: u64,
        req_slot: u8,
        next_layer: u8,
        req_gen: u32,
        pages: []const u32,
        extra_neighbors: []const u32,
        alt_layer: u8,
        alt_pages: []const u32,
    ) void {
        if (pages.len == 0 and alt_pages.len == 0) return;
        // Never drop on `worker_busy`, `p1_busy`, or `q.len > 0` (encode-ahead keeps `q.len > 0`
        // across all trunk layers while `workerMain` sleeps on `ev_gpu_step` for ~2–3 ms!).
        if (self.p1_stop.load(.acquire) or self.poisoned.load(.acquire) or
            self.gov.expert_active.load(.acquire) > 0)
        {
            _ = self.p1_dropped_busy.fetchAdd(1, .monotonic);
            if (timeline.enabled() and self.gov.expert_active.load(.acquire) > 0) {
                timeline.recordKvP1Prefetch(timeline.nowNs(), 0, @intCast(next_layer), 0, 0, self.manager.st.devLabel(), "expert_active");
            }
            return;
        }
        const io_ = arch_kv.runtimeIo();
        // `p1_mu` is NEVER held across I/O or pool lookups — only guards this per-request mailbox.
        self.p1_mu.lockUncancelable(io_);
        defer self.p1_mu.unlock(io_);
        const n_base: usize = @min(pages.len, p1_max_hint_pages);
        const n_extra: usize = @min(extra_neighbors.len, p1_max_hint_pages - n_base);
        const n_alt: usize = @min(alt_pages.len, p1_max_hint_pages);
        var dst_idx: usize = @as(usize, req_slot) % self.p1_queue.len;
        for (&self.p1_queue, 0..) |*q, idx| {
            if (q.valid and q.req_slot == req_slot) {
                dst_idx = idx;
                break;
            }
        } else {
            for (&self.p1_queue, 0..) |*q, idx| {
                if (!q.valid) {
                    dst_idx = idx;
                    break;
                }
            }
        }
        const dst = &self.p1_queue[dst_idx];
        dst.gen = batch_gen;
        dst.req_slot = req_slot;
        dst.next_layer = next_layer;
        dst.req_gen = req_gen;
        dst.n_pages = @intCast(n_base + n_extra);
        if (n_base > 0) @memcpy(dst.pages[0..n_base], pages[0..n_base]);
        if (n_extra > 0) @memcpy(dst.pages[n_base..][0..n_extra], extra_neighbors[0..n_extra]);
        dst.alt_layer = alt_layer;
        dst.alt_n_pages = @intCast(n_alt);
        if (n_alt > 0) @memcpy(dst.alt_pages[0..n_alt], alt_pages[0..n_alt]);
        dst.valid = true;
        self.p1_cv.signal(io_);
    }

    fn p1PopLocked(self: *Runtime) ?P1Hint {
        const n = self.p1_queue.len;
        for (0..n) |off| {
            const idx = (@as(usize, self.p1_rr) + off) % n;
            if (self.p1_queue[idx].valid) {
                const h = self.p1_queue[idx];
                self.p1_queue[idx].valid = false;
                self.p1_rr = @intCast((idx + 1) % n);
                return h;
            }
        }
        return null;
    }

    fn filterP1Misses(
        self: *Runtime,
        req_slot: u8,
        req_gen: u32,
        layer: u8,
        cands: []const u32,
        res_buf: []bool,
        miss_buf: *[p1_max_misses_per_layer]u32,
        n_hits: *u64,
    ) usize {
        if (cands.len == 0) return 0;
        const hits = self.manager.pool.residentBatch(req_slot, req_gen, layer, cands, res_buf[0..cands.len]);
        n_hits.* += hits;
        if (hits == cands.len) return 0;
        var n_miss: usize = 0;
        for (cands, 0..) |pg, pi| {
            if (!res_buf[pi]) {
                miss_buf[n_miss] = pg;
                n_miss += 1;
                if (n_miss >= p1_max_misses_per_layer) break;
            }
        }
        return n_miss;
    }

    fn p1WorkerMain(self: *Runtime) void {
        const io_ = arch_kv.runtimeIo();
        var miss_buf: [p1_max_misses_per_layer]u32 = undefined;
        var res_buf: [p1_max_hint_pages]bool = undefined;
        while (true) {
            self.p1_mu.lockUncancelable(io_);
            var opt_hint = self.p1PopLocked();
            while (opt_hint == null and !self.p1_stop.load(.acquire)) {
                self.p1_cv.wait(io_, &self.p1_mu) catch {};
                opt_hint = self.p1PopLocked();
            }
            if (self.p1_stop.load(.acquire)) {
                self.p1_mu.unlock(io_);
                return;
            }
            const hint = opt_hint.?;
            self.p1_busy.store(true, .release);
            self.p1_mu.unlock(io_);
            defer self.p1_busy.store(false, .release);

            const my_gen = hint.gen;
            switch (self.p1YieldReason(my_gen)) {
                .none => {},
                .superseded => continue,
                .busy => {
                    _ = self.p1_dropped_busy.fetchAdd(1, .monotonic);
                    if (timeline.enabled()) {
                        const reason: []const u8 = if (self.gov.expert_active.load(.acquire) > 0)
                            "expert_active"
                        else if (self.gov.inflight_p0.load(.acquire) > 0 or self.p0_resolving.load(.acquire))
                            "inflight_p0"
                        else
                            "busy";
                        timeline.recordKvP1Prefetch(timeline.nowNs(), 0, @intCast(hint.next_layer), 0, 0, self.manager.st.devLabel(), reason);
                    }
                    continue;
                },
            }

            // Pre-filter candidate pages in ONE `pool.mu` hold via `Pool.residentBatch` (`@prefetch` 8 ahead).
            // If primary `next_layer` (`L+1`) has 0 misses, cascade immediately to `alt_layer` (`L+2`).
            var fetch_layer = hint.next_layer;
            var n_hits: u64 = 0;
            var n_cand: usize = hint.n_pages;
            var n_miss = self.filterP1Misses(hint.req_slot, hint.req_gen, hint.next_layer, hint.pages[0..hint.n_pages], &res_buf, &miss_buf, &n_hits);
            if (n_miss == 0 and hint.alt_n_pages > 0 and self.p1YieldReason(my_gen) == .none) {
                fetch_layer = hint.alt_layer;
                n_cand += hint.alt_n_pages;
                n_miss = self.filterP1Misses(hint.req_slot, hint.req_gen, hint.alt_layer, hint.alt_pages[0..hint.alt_n_pages], &res_buf, &miss_buf, &n_hits);
            }
            _ = self.p1_prefetches.fetchAdd(n_cand, .monotonic);
            if (n_hits > 0) _ = self.p1_hits.fetchAdd(n_hits, .monotonic);
            if (n_miss == 0) continue;

            // Fetch actual misses in lock-free parallel QD=4 (`p1_micro_batch = 16`, 4×4 coalesced runs)
            // batches (never holding `fetch_mu` / `part_mu` so P0 never waits behind P1),
            // yielding immediately if P0 wakes up or a newer layer hint supersedes `my_gen`.
            const t_p1_start = std.Io.Clock.awake.now(io_).nanoseconds;
            var fetched: u64 = 0;
            var off: usize = 0;
            while (off < n_miss) {
                const yr = self.p1YieldReason(my_gen);
                if (yr != .none) {
                    if (yr == .busy) _ = self.p1_dropped_busy.fetchAdd(1, .monotonic);
                    break;
                }
                const step = @min(p1_micro_batch, n_miss - off);
                const p1_res = self.manager.prefetch(hint.req_slot, fetch_layer, miss_buf[off..][0..step]) catch break;
                fetched += p1_res.misses;
                if (p1_res.hits > 0) _ = self.p1_hits.fetchAdd(p1_res.hits, .monotonic);
                if (p1_res.busy) {
                    _ = self.p1_dropped_busy.fetchAdd(1, .monotonic);
                    break;
                }
                off += step;
            }
            const t_p1_end = std.Io.Clock.awake.now(io_).nanoseconds;
            if (fetched > 0) {
                _ = self.p1_fetched.fetchAdd(fetched, .monotonic);
                _ = self.p1_prefetch_ns_total.fetchAdd(@intCast(@max(t_p1_end - t_p1_start, 0)), .monotonic);
                _ = self.ctr.prefetches_issued.fetchAdd(1, .acq_rel);
            }
        }
    }

    fn processJob(self: *Runtime, job: ResolveJob) void {
        const outcome = self.listener.waitHybrid(self.ev_gpu_step, job.seq, api.SharedEvent.default_spin_us, 10_000);
        if (outcome != .signaled) {
            if (!self.poisoned.load(.acquire)) {
                _ = self.worker_errors.fetchAdd(1, .acq_rel);
            }
            Engine.signalCpuReadyMonotonic(self, job.seq);
            return;
        }

        // (A) Lock-free unpin of prior completed windows & seal ready deferred tail slabs.
        const io_ = arch_kv.runtimeIo();
        const tl_on = timeline.enabled();
        const tl_t0 = if (tl_on) timeline.nowNs() else 0;
        const t_resolve_start = std.Io.Clock.awake.now(io_).nanoseconds;
        self.manager.ring.observeGpuStep(job.seq);
        self.seals.drainReady(self.manager, job.seq);
        if (job.drain_only) return;
        if (job.is_lookahead) {
            self.p0_resolving.store(true, .release);
            self.processLookaheadReq(job.reqs[0], job.seq);
            Engine.signalCpuReadyMonotonic(self, job.seq);
            self.p0_resolving.store(false, .release);
            return;
        }

        // Mark P0 active ONLY across the actual resolve window (NOT while waiting on `ev_gpu_step`),
        // so `p1Worker` can prefetch at full QD=16 across the ~2–3 ms inter-layer GPU compute gap.
        self.p0_resolving.store(true, .release);

        // (B) Resolve logical QSA blocks -> SLRU + P0 pread-W16 misses -> bit-packed `(slab_id << 4) | sub_blk`.
        const phys_base = self.slabs.physBasePtr(job.use_prefill_slab, job.win_idx);
        const tail_all: [*]i32 = @ptrCast(@alignCast(if (job.use_prefill_slab) self.prefill_counts_ext.?.ptr else self.tail_slab_ext.ptr));
        const tail_base: usize = if (job.use_prefill_slab) 0 else @as(usize, job.win_idx) * @as(usize, self.max_tail_rows_per_window);

        var ok = true;
        var req_misses: [max_joined_reqs]u32 = @splat(0);
        var job_hits_tl: u64 = 0;
        var job_misses_tl: u64 = 0;
        for (job.reqs[0..job.n_reqs], 0..) |r, ri| {
            const rr = self.resolveOneReq(
                r,
                phys_base + r.phys_elem_offset,
                tail_all + tail_base + r.tail_elem_offset,
                job.win_slot,
            ) catch |err| {
                log.err("[qwen4-offload] worker error req={d} layer={d} kind={s} rows={d} cols={d} kL={d}: {s}\n", .{
                    r.req_slot, r.layer_ord, @tagName(r.kind), r.rows, r.cols, r.logical_kL, @errorName(err),
                });
                _ = self.worker_errors.fetchAdd(1, .acq_rel);
                ok = false;
                break;
            };
            req_misses[ri] = rr.misses;
            job_hits_tl += rr.hits;
            job_misses_tl += rr.misses;
        }
        if (!ok) {
            // Poison BEFORE signaling ev_cpu_ready: waitReady/next scheduleResolve must see
            // Poisoned instead of silently consuming stale/0xFF phys entries.
            self.poisoned.store(true, .release);
            self.manager.poison();
        }

        // (C) Signal GPU Encoder 2 unconditionally so Metal never hangs on error, then release P1 gate.
        Engine.signalCpuReadyMonotonic(self, job.seq);
        const tl_sig_ts = if (tl_on) timeline.nowNs() else 0;
        self.p0_resolving.store(false, .release);
        if (tl_on) {
            const layer_id: i32 = if (job.n_reqs > 0) @intCast(job.reqs[0].layer_ord) else -1;
            self.tl.recordSignal(job.seq, layer_id, tl_sig_ts);
            const dur = if (tl_sig_ts > tl_t0) tl_sig_ts - tl_t0 else 0;
            timeline.recordKvResolve(tl_t0, dur, layer_id, false, job_hits_tl, job_misses_tl, tl_sig_ts);
            if (job.n_reqs > 0 and job.reqs[0].layer_ord + 1 == self.offloaded_layers) {
                timeline.recordKvPoolSnapshot(layer_id, self.manager.pool.traceSnap());
            }
        }
        const t_resolve_end = std.Io.Clock.awake.now(io_).nanoseconds;
        const resolve_ns: u64 = @intCast(@max(t_resolve_end - t_resolve_start, 0));
        _ = self.cpu_resolve_ns_total.fetchAdd(resolve_ns, .monotonic);
        arch_kv.atomicFetchMax(&self.cpu_resolve_ns_max, resolve_ns);
        _ = self.ctr.jobs_resolved.fetchAdd(1, .acq_rel);
        if (job.is_prefill) {
            _ = self.prefill_jobs.fetchAdd(1, .monotonic);
        } else {
            _ = self.decode_jobs.fetchAdd(1, .monotonic);
            const dj_idx = self.req_decode_jobs.fetchAdd(1, .monotonic);
            var job_m: u64 = 0;
            for (req_misses[0..job.n_reqs]) |m| job_m += m;
            if (job_m > 0) {
                const add_m: u32 = @intCast(@min(job_m, std.math.maxInt(u32)));
                _ = self.cold_round_misses.fetchAdd(add_m, .release);
                if (dj_idx < 50) {
                    self.cold_round_early.store(true, .release);
                    _ = self.decode_early_misses.fetchAdd(job_m, .monotonic);
                } else {
                    _ = self.decode_steady_misses.fetchAdd(job_m, .monotonic);
                }
            }
            _ = self.decode_resolve_ns_total.fetchAdd(resolve_ns, .monotonic);
            arch_kv.atomicFetchMax(&self.decode_resolve_ns_max, resolve_ns);
        }

        if (!ok or job.is_prefill or self.poisoned.load(.acquire)) return;
        // Zero-miss RAM-resident fast exit: skip all P1 work when no SSD reads have ever occurred.
        if (self.manager.engine.reads.load(.monotonic) == 0) return;

        // (D) Non-blocking Phase-1 hint handoff to dedicated `p1Worker` (NEVER runs SSD I/O on `workerMain`!).
        if (self.gov.expert_active.load(.acquire) > 0) {
            _ = self.ctr.prefetches_skipped_expert.fetchAdd(1, .acq_rel);
            if (tl_on) {
                const layer_id: i32 = if (job.n_reqs > 0) @intCast(job.reqs[0].layer_ord) else -1;
                timeline.recordKvP1Prefetch(timeline.nowNs(), 0, layer_id, 0, 0, self.manager.st.devLabel(), "expert_active");
            }
            return;
        }
        const off_l: usize = self.offloaded_layers;
        if (off_l <= 1) return;
        const trunk_count: usize = if (self.mtp_layer_ord) |mo| @min(@as(usize, mo), off_l) else off_l;
        // One shared epoch per joined resolve batch so all `mc=4` slots in `p1_queue` stay valid together.
        const batch_p1_gen = self.p1_hint_gen.fetchAdd(1, .acq_rel) + 1;
        for (job.reqs[0..job.n_reqs], 0..) |r, ri| {
            if (r.is_prefill) continue;
            const prev_layer = self.last_decode_layer[r.req_slot];
            self.last_decode_layer[r.req_slot] = r.layer_ord;

            // On the first MTP draft step (`prev_layer != mtp_ord`), warm trunk Layer 0 with its exact
            // previous working set ahead of the next verify round; on repeated MTP draft steps
            // (`prev_layer == mtp_ord`), predict `+1` stride neighbors on the MTP layer itself instead
            // of redundantly re-scanning Layer 0 six times.
            var target_layer: u8 = @intCast((@as(usize, r.layer_ord) + 1) % off_l);
            var use_stride = false;
            var is_mtp_repeat = false;
            if (self.mtp_layer_ord) |mtp_ord| {
                if (r.layer_ord == mtp_ord) {
                    if (prev_layer != mtp_ord) {
                        target_layer = 0;
                        use_stride = false;
                    } else {
                        target_layer = mtp_ord;
                        use_stride = true;
                        is_mtp_repeat = true;
                    }
                }
            }
            // When Early-Residual QSA Lookahead is active on trunk layers, suppress P1 on trunk targets
            // so `p1WorkerMain` never competes for NVMe bandwidth or causes extra evictions.
            if (self.lookahead_k > 0 and self.la_jobs.load(.monotonic) > 0 and target_layer < trunk_count) continue;
            const cur_m = req_misses[ri];
            const prev_target_m = self.last_layer_misses[r.req_slot][target_layer];
            self.last_layer_misses[r.req_slot][r.layer_ord] = cur_m;
            // On trunk layers, always scan `L+1` (and cascade to `L+2` when `L+1` has 0 misses) via
            // cheap `pool.isResident` on the P1 thread; only skip repeated MTP steps when both had 0 misses.
            if (is_mtp_repeat and cur_m == 0 and prev_target_m == 0) continue;

            const idx = @as(usize, r.req_slot) * off_l + target_layer;
            const prev_n = self.prev_pages_len[idx];
            const prev_slice: []const u32 = if (prev_n > 0)
                self.prev_pages_buf[idx * self.prev_cap ..][0..prev_n]
            else
                &.{};

            // Cascade target `L+2` on trunk layers so P1 keeps prefetching ahead when `L+1` is already warm.
            var alt_layer: u8 = 0;
            var alt_slice: []const u32 = &.{};
            if (!use_stride and trunk_count >= 3 and r.layer_ord < trunk_count) {
                alt_layer = @intCast((@as(usize, r.layer_ord) + 2) % trunk_count);
                if (alt_layer != target_layer) {
                    const alt_idx = @as(usize, r.req_slot) * off_l + alt_layer;
                    const alt_n = self.prev_pages_len[alt_idx];
                    if (alt_n > 0) alt_slice = self.prev_pages_buf[alt_idx * self.prev_cap ..][0..alt_n];
                }
            }

            if (use_stride) {
                if (prev_slice.len == 0) continue;
                const next_layout = self.layer_layouts[target_layer];
                const page_count: u32 = @intCast((@as(usize, r.logical_kL) + next_layout.page_tokens - 1) / next_layout.page_tokens);
                const n_pred = kv_offload.hostPredict(prev_slice, page_count, self.predict_scratch);
                if (n_pred == 0) continue;
                self.postP1Hint(batch_p1_gen, r.req_slot, target_layer, self.slot_gen[r.req_slot], self.predict_scratch[0..n_pred], &.{}, 0, &.{});
            } else {
                const extra_nb: []const u32 = if (self.fresh_miss_neighbors_n > 0)
                    self.fresh_miss_neighbors[0..self.fresh_miss_neighbors_n]
                else
                    &.{};
                if (prev_slice.len == 0 and alt_slice.len == 0) continue;
                // Prioritize exact previous working-set pages for `L+1`, followed by `+/-1` spatial
                // neighbors of fresh P0 misses, cascading to `L+2` if `L+1` is already 100% resident.
                self.postP1Hint(batch_p1_gen, r.req_slot, target_layer, self.slot_gen[r.req_slot], prev_slice, extra_nb, alt_layer, alt_slice);
            }
        }
    }

    inline fn dedupInsert(self: *Runtime, page_id: u32, epoch: u32, n_unique: *u32) !u32 {
        const res = try self.dedup.intern(epoch, page_id, n_unique, self.dedup_pages.len);
        if (res.inserted) self.dedup_pages[res.idx] = page_id;
        return res.idx;
    }

    const Vec8I32 = @Vector(8, i32);
    const Vec8U32 = @Vector(8, u32);
    const Vec8U64 = @Vector(8, u64);

    /// SIMD 8-wide division-free block -> (page_id, sub_blk, valid) for Qwen4 quant widths
    /// (`bps = 2` BF16, `3` kv8, `4` kv6, `6`, `7` kv4), with exact scalar fallback for other `bps`.
    pub inline fn blockToPageSubVec8(raw: Vec8I32, max_valid_blk: u32, bps: u32) struct {
        pages: [8]u32,
        subs: [8]u8,
        valid: [8]bool,
    } {
        const zero_i: Vec8I32 = @splat(0);
        const inv_i: Vec8I32 = @splat(invalid_block);
        const max_u: Vec8U32 = @splat(max_valid_blk);
        const raw_u: Vec8U32 = @bitCast(raw);
        const valid_v = (raw >= zero_i) & (raw != inv_i) & (raw_u < max_u);
        const safe_u: Vec8U32 = @select(u32, valid_v, raw_u, @as(Vec8U32, @splat(0)));

        var pages_v: Vec8U32 = undefined;
        var subs_v: Vec8U32 = undefined;
        switch (bps) {
            2 => {
                pages_v = safe_u >> @splat(1);
                subs_v = safe_u & @as(Vec8U32, @splat(1));
            },
            3 => {
                // Exact for all u32: floor(x / 3) == (x * 0xAAAAAAAB) >> 33.
                const wide: Vec8U64 = safe_u;
                const q64: Vec8U64 = (wide *% @as(Vec8U64, @splat(0xAAAA_AAAB))) >> @splat(33);
                pages_v = @truncate(q64);
                subs_v = safe_u -% (pages_v *% @as(Vec8U32, @splat(3)));
            },
            4 => {
                pages_v = safe_u >> @splat(2);
                subs_v = safe_u & @as(Vec8U32, @splat(3));
            },
            6 => {
                const wide: Vec8U64 = safe_u;
                const q64: Vec8U64 = (wide *% @as(Vec8U64, @splat(0xAAAA_AAAB))) >> @splat(34);
                pages_v = @truncate(q64);
                subs_v = safe_u -% (pages_v *% @as(Vec8U32, @splat(6)));
            },
            7 => {
                // Exact for all non-negative i32 (`x < 2^31`): floor(x / 7) == (x * 0x124924925) >> 35.
                const wide: Vec8U64 = safe_u;
                const q64: Vec8U64 = (wide *% @as(Vec8U64, @splat(0x1_2492_4925))) >> @splat(35);
                pages_v = @truncate(q64);
                subs_v = safe_u -% (pages_v *% @as(Vec8U32, @splat(7)));
            },
            else => {
                const safe_arr: [8]u32 = safe_u;
                var p_arr: [8]u32 = undefined;
                var s_arr: [8]u8 = undefined;
                for (0..8) |k| {
                    p_arr[k] = safe_arr[k] / bps;
                    s_arr[k] = @intCast(safe_arr[k] % bps);
                }
                return .{ .pages = p_arr, .subs = s_arr, .valid = valid_v };
            },
        }
        const subs_u32: [8]u32 = subs_v;
        var subs_u8: [8]u8 = undefined;
        inline for (0..8) |k| subs_u8[k] = @intCast(subs_u32[k]);
        return .{ .pages = pages_v, .subs = subs_u8, .valid = valid_v };
    }

    inline fn packRemapRangeSimd(
        remap: [*]const u32,
        subs: [*]const u8,
        dedup_phys: [*]const SlabId,
        dst: [*]i32,
        start: usize,
        count: usize,
    ) void {
        const sentinel = std.math.maxInt(u32);
        const inv_v: Vec8I32 = @splat(invalid_block);
        const sent_v: Vec8U32 = @splat(sentinel);
        const shift_v: @Vector(8, u5) = @splat(4);
        var i: usize = 0;
        while (i + 8 <= count) : (i += 8) {
            const idx = start + i;
            if (i + 24 <= count) {
                @prefetch(&remap[idx + 16], .{ .rw = .read, .locality = 1 });
                @prefetch(&dst[idx + 16], .{ .rw = .write, .locality = 0 });
            }
            const uids: Vec8U32 = remap[idx..][0..8].*;
            const is_sent = uids == sent_v;
            const uid_arr: [8]u32 = uids;
            var slab_arr: [8]u32 = undefined;
            var sub_arr: [8]u32 = undefined;
            inline for (0..8) |k| {
                const u = uid_arr[k];
                slab_arr[k] = if (u == sentinel) 0 else dedup_phys[u];
                sub_arr[k] = subs[idx + k];
            }
            const packed_u: Vec8U32 = (@as(Vec8U32, slab_arr) << shift_v) | @as(Vec8U32, sub_arr);
            const packed_i: Vec8I32 = @bitCast(packed_u);
            const out_v: Vec8I32 = @select(i32, is_sent, inv_v, packed_i);
            dst[idx..][0..8].* = out_v;
        }
        while (i < count) : (i += 1) {
            const idx = start + i;
            const uid = remap[idx];
            dst[idx] = if (uid == sentinel)
                invalid_block
            else
                SlabLayout.packPhysBlk(dedup_phys[uid], subs[idx]);
        }
    }

    inline fn dedupRowRangeSimd(
        self: *Runtime,
        blk_src: [*]const i32,
        row_off: usize,
        count: usize,
        max_valid_blk: u32,
        bps: u32,
        epoch: u32,
        n_unique: *u32,
    ) !void {
        const sentinel = std.math.maxInt(u32);
        const ht_mask = self.dedup.mask;
        var c: usize = 0;
        while (c + 8 <= count) : (c += 8) {
            if (c + 24 <= count) {
                @prefetch(&blk_src[row_off + c + 16], .{ .rw = .read, .locality = 1 });
            }
            const raw: Vec8I32 = blk_src[row_off + c ..][0..8].*;
            const dec = blockToPageSubVec8(raw, max_valid_blk, bps);
            inline for (0..8) |k| {
                if (k + 2 < 8 and dec.valid[k + 2]) {
                    const pf_slot = (dec.pages[k + 2] *% 0x9E37_79B1) & ht_mask;
                    @prefetch(&self.dedup.gen[pf_slot], .{ .rw = .read, .locality = 3 });
                }
                if (!dec.valid[k]) {
                    self.dedup_remap[row_off + c + k] = sentinel;
                } else {
                    self.dedup_remap[row_off + c + k] = try self.dedupInsert(dec.pages[k], epoch, n_unique);
                    self.dedup_sub[row_off + c + k] = dec.subs[k];
                }
            }
        }
        while (c < count) : (c += 1) {
            const raw_blk = blk_src[row_off + c];
            if (raw_blk < 0 or raw_blk == invalid_block or @as(u32, @intCast(raw_blk)) >= max_valid_blk) {
                self.dedup_remap[row_off + c] = sentinel;
                continue;
            }
            const b_u: u32 = @intCast(raw_blk);
            const pg: u32 = b_u / bps;
            const sb: u8 = @intCast(b_u % bps);
            self.dedup_remap[row_off + c] = try self.dedupInsert(pg, epoch, n_unique);
            self.dedup_sub[row_off + c] = sb;
        }
    }

    /// Runs an Early-Residual QSA Lookahead fetch on `workerMain` using the full `W=16` P0 `preadBatch`
    /// pool, pinning all predicted pages in `self.la_win` until `ExactResolve(L)` acquires them.
    fn processLookaheadReq(self: *Runtime, r: QueuedReq, job_seq: u64) void {
        if (self.poisoned.load(.acquire)) return;
        // If GPU has already signaled `ExactResolve` (`> job_seq`), skip stale lookahead in 10 ns
        // so `ExactResolve` never queues behind lookahead I/O.
        if (self.ev_gpu_step.signaledValue() > job_seq) return;
        const blk_src: [*]const i32 = @ptrFromInt(r.blocks_ptr);
        const layout = self.layer_layouts[r.layer_ord];
        const rows: usize = r.rows;
        const cols: usize = r.cols;
        const max_valid_blk: u32 = @intCast((@as(usize, r.logical_kL) + layout.ratio - 1) / layout.ratio);
        const bps: u32 = layout.blocks_per_slab;

        const io_ = arch_kv.runtimeIo();
        self.la_mu.lockUncancelable(io_);
        defer self.la_mu.unlock(io_);
        self.releaseLookaheadPinsLocked();

        const epoch = self.dedup.nextEpoch();
        var n_unique: u32 = 0;
        for (0..rows) |s_row| {
            self.dedupRowRangeSimd(blk_src, s_row * cols, cols, max_valid_blk, bps, epoch, &n_unique) catch return;
        }
        if (n_unique == 0) return;

        const pred_ep = self.la_pred_set.nextEpoch();
        for (self.dedup_pages[0..n_unique]) |pg| {
            self.la_pred_set.insert(pred_ep, pg);
        }

        const t0 = std.Io.Clock.awake.now(io_).nanoseconds;
        const fres = self.manager.fetch(
            r.req_slot,
            r.layer_ord,
            self.dedup_pages[0..n_unique],
            self.dedup_phys[0..n_unique],
            &self.la_win,
        ) catch |err| retry: {
            if (err != error.PoolExhausted) {
                self.releaseLookaheadPinsLocked();
                return;
            }
            // Release any partial pins from the failed fetch and flush dirty slabs once before retrying.
            self.releaseLookaheadPinsLocked();
            self.seals.drainReady(self.manager, self.ev_gpu_step.signaledValue());
            for (0..8) |_| {
                if (self.manager.flushStep(true) == .idle) break;
            }
            break :retry self.manager.fetch(
                r.req_slot,
                r.layer_ord,
                self.dedup_pages[0..n_unique],
                self.dedup_phys[0..n_unique],
                &self.la_win,
            ) catch {
                self.releaseLookaheadPinsLocked();
                return;
            };
        };
        const t1 = std.Io.Clock.awake.now(io_).nanoseconds;
        const la_ns: u64 = @intCast(@max(t1 - t0, 0));

        self.la_win_pins_active.store(self.la_win.n_pins, .release);
        self.la_win_active = true;
        self.la_win_req_slot = r.req_slot;
        self.la_win_layer = r.layer_ord;

        _ = self.la_jobs.fetchAdd(1, .monotonic);
        if (fres.misses > 0) {
            _ = self.la_fetched.fetchAdd(fres.misses, .monotonic);
            _ = self.la_pread_ns_total.fetchAdd(la_ns, .monotonic);
        }
    }

    fn fetchLayerPages(self: *Runtime, r: QueuedReq, n_unique: u32, win_slot: ?*kv_offload.window.Slot) !kv_offload.FetchResult {
        const pages = self.dedup_pages[0..n_unique];
        const phys = self.dedup_phys[0..n_unique];
        return if (r.is_prefill)
            self.manager.fetchPrefill(r.req_slot, r.layer_ord, pages, phys, win_slot)
        else
            self.manager.fetch(r.req_slot, r.layer_ord, pages, phys, win_slot);
    }

    fn resolveOneReq(self: *Runtime, r: QueuedReq, phys_dst: [*]i32, tail_dst: [*]i32, win_slot: ?*kv_offload.window.Slot) !kv_offload.FetchResult {
        const blk_src: [*]const i32 = @ptrFromInt(r.blocks_ptr);
        const layout = self.layer_layouts[r.layer_ord];
        const rows: usize = r.rows;
        const cols: usize = r.cols;
        const sentinel = std.math.maxInt(u32);
        const max_valid_blk: u32 = @intCast((@as(usize, r.logical_kL) + layout.ratio - 1) / layout.ratio);
        const bps: u32 = layout.blocks_per_slab;

        // O(1) epoch bump replaces O(ht_cap) `@memset` on every layer!
        const epoch = self.dedup.nextEpoch();
        var n_unique: u32 = 0;
        var out_hits: u32 = 0;
        var out_misses: u32 = 0;

        if (r.kind == .rows) {
            for (0..rows) |s_row| {
                const row_off = s_row * cols;
                const p: usize = (@as(usize, r.logical_kL) - rows) + s_row;
                const complete: u32 = @intCast((p + 1) / layout.ratio);
                const valid_cnt: usize = @min(@as(usize, complete), cols);
                try self.dedupRowRangeSimd(blk_src, row_off, valid_cnt, max_valid_blk, bps, epoch, &n_unique);
                if (valid_cnt < cols) {
                    @memset(self.dedup_remap[row_off + valid_cnt .. row_off + cols], sentinel);
                }
                // Always resolve row `s_row`'s active incomplete tail block (`complete`) if `ntail > 0`.
                const ntail: usize = (p + 1) - @as(usize, complete) * layout.ratio;
                if (ntail > 0 and complete < max_valid_blk) {
                    const ps = layout.logicalToPageSub(complete);
                    self.dedup_tail_remap[s_row] = try self.dedupInsert(ps.page_id, epoch, &n_unique);
                    self.dedup_tail_sub[s_row] = @intCast(ps.sub_blk);
                } else {
                    self.dedup_tail_remap[s_row] = sentinel;
                }
            }
        } else {
            const counts_src: [*]const i32 = @ptrFromInt(r.counts_ptr);
            for (0..rows) |t_idx| {
                const row_off = t_idx * cols;
                const cnt_raw = counts_src[t_idx];
                const cnt: usize = if (cnt_raw <= 0) 0 else @min(@as(usize, @intCast(cnt_raw)), cols);
                try self.dedupRowRangeSimd(blk_src, row_off, cnt, max_valid_blk, bps, epoch, &n_unique);
            }
        }

        // Measure exact Lookahead recall when `la_win` holds predicted pages for this `(req_slot, layer_ord)`,
        // and guarantee `la_win` pins are released immediately after `fetch` (zero-eviction handoff!).
        const had_la_match = (!r.is_prefill) and self.la_win_active and
            self.la_win_req_slot == r.req_slot and self.la_win_layer == r.layer_ord;
        if (had_la_match and n_unique > 0) {
            const pred_ep = self.la_pred_set.epoch;
            var matched: u64 = 0;
            for (self.dedup_pages[0..n_unique]) |pg| {
                if (self.la_pred_set.contains(pred_ep, pg)) matched += 1;
            }
            _ = self.la_recall_hits.fetchAdd(matched, .monotonic);
            _ = self.la_recall_total.fetchAdd(n_unique, .monotonic);
        }
        defer if (had_la_match) self.releaseLookaheadPins();

        if (n_unique > 0) {
            const io_ = arch_kv.runtimeIo();
            const t_p0_start = std.Io.Clock.awake.now(io_).nanoseconds;
            // Route all decode/MTP-verify rows through normal committed `fetch` (proven faster than
            // `spec_quarantine` at 64K where MTP draft acceptance is ~77%).
            const fres = self.fetchLayerPages(r, n_unique, win_slot) catch |err| retry: {
                if (err != error.PoolExhausted) return err;
                // Release lookahead pins if held so tiny pools never deadlock on residual miss retries.
                if (self.la_win_pins_active.load(.acquire) > 0) self.releaseLookaheadPins();
                // Dirty slabs from a just-finished prefill append may still be flushing to SSD;
                // drain ready deferred seals, help flush dirty batches, and retry cleanly.
                var attempt: usize = 0;
                while (attempt < 64) : (attempt += 1) {
                    if (self.poisoned.load(.acquire)) return error.Poisoned;
                    self.seals.drainReady(self.manager, self.ev_gpu_step.signaledValue());
                    var flushed: usize = 0;
                    for (0..16) |_| {
                        if (self.manager.flushStep(true) == .idle) break;
                        flushed += 1;
                    }
                    if (self.fetchLayerPages(r, n_unique, win_slot)) |ok_res| {
                        break :retry ok_res;
                    } else |retry_err| {
                        if (retry_err != error.PoolExhausted) return retry_err;
                        if (flushed == 0) {
                            std.Io.sleep(io_, .{ .nanoseconds = 200 * std.time.ns_per_us }, .awake) catch {};
                        }
                    }
                }
                return error.PoolExhausted;
            };
            const t_p0_end = std.Io.Clock.awake.now(io_).nanoseconds;
            const p0_ns: u64 = @intCast(@max(t_p0_end - t_p0_start, 0));
            out_hits = fres.hits;
            out_misses = fres.misses;
            _ = self.p0_requests.fetchAdd(n_unique, .monotonic);
            _ = self.p0_lru_hits.fetchAdd(fres.hits, .monotonic);
            _ = self.p0_residual_misses.fetchAdd(fres.misses, .monotonic);
            if (r.is_prefill) {
                _ = self.prefill_p0_hits.fetchAdd(fres.hits, .monotonic);
                _ = self.prefill_p0_misses.fetchAdd(fres.misses, .monotonic);
            } else {
                _ = self.decode_p0_hits.fetchAdd(fres.hits, .monotonic);
                _ = self.decode_p0_misses.fetchAdd(fres.misses, .monotonic);
                if (fres.misses > 0) {
                    if (self.mtp_layer_ord != null and r.layer_ord == self.mtp_layer_ord.?) {
                        _ = self.decode_mtp_misses.fetchAdd(fres.misses, .monotonic);
                    } else {
                        _ = self.decode_trunk_misses.fetchAdd(fres.misses, .monotonic);
                    }
                    _ = self.decode_p0_pread_ns_total.fetchAdd(p0_ns, .monotonic);
                }
            }
            if (fres.misses > 0) {
                _ = self.p0_pread_ns_total.fetchAdd(p0_ns, .monotonic);
            }
        }

        // Write bit-packed `(slab_id << 4) | sub_blk` into `phys_dst` via 8-wide `@Vector` SIMD + `@prefetch`.
        if (r.kind == .rows) {
            packRemapRangeSimd(self.dedup_remap.ptr, self.dedup_sub.ptr, self.dedup_phys.ptr, phys_dst, 0, rows * cols);
            for (0..rows) |s_row| {
                const uid = self.dedup_tail_remap[s_row];
                tail_dst[s_row] = if (uid == sentinel)
                    invalid_block
                else
                    SlabLayout.packPhysBlk(self.dedup_phys[uid], self.dedup_tail_sub[s_row]);
            }
        } else {
            // Tiled kernel only reads `0 .. tile_counts[t]` per tile -> skip ~70% unused trailing writes!
            const counts_src: [*]const i32 = @ptrFromInt(r.counts_ptr);
            for (0..rows) |t_idx| {
                const row_off = t_idx * cols;
                const cnt_raw = counts_src[t_idx];
                const cnt: usize = if (cnt_raw <= 0) 0 else @min(@as(usize, @intCast(cnt_raw)), cols);
                packRemapRangeSimd(self.dedup_remap.ptr, self.dedup_sub.ptr, self.dedup_phys.ptr, phys_dst, row_off, cnt);
            }
        }

        // Record unique pages for next step's Phase-1 host-predictive prefetch, and capture `+/-1`
        // spatial neighbors of newly-attended pages via O(1) generation-stamped `prev_set` (zero `@splat`).
        const off_l: usize = self.offloaded_layers;
        const hist_idx = @as(usize, r.req_slot) * off_l + r.layer_ord;
        self.fresh_miss_neighbors_n = 0;
        if (!r.is_prefill and out_misses > 0 and n_unique > 0) {
            const old_n = @min(self.prev_pages_len[hist_idx], 1024);
            const old_slice = self.prev_pages_buf[hist_idx * self.prev_cap ..][0..old_n];
            const prev_ep = self.prev_set.nextEpoch();
            for (old_slice) |op| self.prev_set.insert(prev_ep, op);
            const page_count: u32 = @intCast((@as(usize, r.logical_kL) + layout.page_tokens - 1) / layout.page_tokens);
            for (self.dedup_pages[0..n_unique]) |pg| {
                if (self.prev_set.contains(prev_ep, pg)) continue;
                inline for ([_]i32{ -1, 1 }) |delta| {
                    if (self.fresh_miss_neighbors_n >= p1_max_fresh_neighbors) break;
                    const cand_i: i64 = @as(i64, pg) + delta;
                    if (cand_i >= 0 and cand_i < @as(i64, page_count)) {
                        const cand: u32 = @intCast(cand_i);
                        var dup = false;
                        for (self.fresh_miss_neighbors[0..self.fresh_miss_neighbors_n]) |e| {
                            if (e == cand) {
                                dup = true;
                                break;
                            }
                        }
                        if (!dup) {
                            self.fresh_miss_neighbors[self.fresh_miss_neighbors_n] = cand;
                            self.fresh_miss_neighbors_n += 1;
                        }
                    }
                }
                if (self.fresh_miss_neighbors_n >= p1_max_fresh_neighbors) break;
            }
        }
        const save_n: u32 = @min(n_unique, self.prev_cap);
        @memcpy(self.prev_pages_buf[hist_idx * self.prev_cap ..][0..save_n], self.dedup_pages[0..save_n]);
        self.prev_pages_len[hist_idx] = save_n;
        return .{ .hits = out_hits, .misses = out_misses };
    }
};

// ── Per-Trunk Runtime Registry ──────────────────────────────────────────────────────────────────

const TrunkSlot = struct {
    key: usize = 0,
    rt: ?*Runtime = null,
};

var trunk_reg_mu: std.Io.Mutex = .init;
var trunk_reg: [16]TrunkSlot = @splat(.{});

pub fn registerForTrunk(trunk_ptr: *const anyopaque, rt: *Runtime) !void {
    const key = @intFromPtr(trunk_ptr);
    const io_ = arch_kv.runtimeIo();
    trunk_reg_mu.lockUncancelable(io_);
    defer trunk_reg_mu.unlock(io_);
    for (&trunk_reg) |*slot| {
        if (slot.key == key) {
            slot.rt = rt;
            return;
        }
    }
    for (&trunk_reg) |*slot| {
        if (slot.rt == null) {
            slot.key = key;
            slot.rt = rt;
            return;
        }
    }
    return error.OutOfMemory;
}

pub fn runtimeForTrunk(trunk_ptr: *const anyopaque) ?*Runtime {
    const key = @intFromPtr(trunk_ptr);
    const io_ = arch_kv.runtimeIo();
    trunk_reg_mu.lockUncancelable(io_);
    defer trunk_reg_mu.unlock(io_);
    for (&trunk_reg) |*slot| {
        if (slot.key == key and slot.rt != null) return slot.rt;
    }
    return null;
}

pub fn unregisterForTrunk(trunk_ptr: *const anyopaque) ?*Runtime {
    const key = @intFromPtr(trunk_ptr);
    const io_ = arch_kv.runtimeIo();
    trunk_reg_mu.lockUncancelable(io_);
    defer trunk_reg_mu.unlock(io_);
    for (&trunk_reg) |*slot| {
        if (slot.key == key and slot.rt != null) {
            const rt = slot.rt;
            slot.* = .{};
            return rt;
        }
    }
    return null;
}
