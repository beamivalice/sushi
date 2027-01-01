const mlx_util = @import("tensor_util.zig");
const runtime_cells = @import("runtime_cells.zig");
const ssm_cache = @import("ssm_cache.zig");
const std = @import("std");
const mlx = @import("tensor.zig");
const kv_quant = @import("kv_quant.zig");
const mlx_pages = @import("tensor_pages.zig");
const KVQuantConfig = kv_quant.KVQuantConfig;
const prefix_policy = @import("prefix_policy.zig");
const log = @import("log.zig");
const SWA_RING_SLACK: u64 = 512;
const SWA_RING_CHECKPOINT_BACKOFF: u64 = prefix_policy.SWA_RING_CHECKPOINT_BACKOFF;
const kvEntriesBytes = ssm_cache.kvEntriesBytes;
const materializedOwnedCopy = mlx_util.materializedOwnedCopy;
const sliceAttentionSeq = mlx_util.sliceAttentionSeq;

pub const KvPrefixView = struct {
    view: DenseKVView,
    owned: [8]mlx.mlx_array = @splat(.{}),

    pub fn init(s: mlx.mlx_stream, source: DenseKVView, length: c_int) !KvPrefixView {
        return initRange(s, source, 0, length);
    }

    /// Rows `[start, end)` of `source`: the view a decode tick saw when `end` was its last key.
    pub fn initRange(s: mlx.mlx_stream, source: DenseKVView, start: c_int, end: c_int) !KvPrefixView {
        var result = KvPrefixView{ .view = source };
        errdefer result.deinit();
        switch (source.storage) {
            .borrowed, .owned_dense => |pair| {
                result.owned[0] = try sliceAttentionSeq(s, pair.k, start, end);
                result.owned[1] = try sliceAttentionSeq(s, pair.v, start, end);
                result.view.storage = .{ .borrowed = .{ .k = result.owned[0], .v = result.owned[1] } };
            },
            .deferred_affine => |aff| {
                var dense_out: ?DenseKVView.KvPair = null;
                if (aff.dense) |pair| {
                    result.owned[0] = try sliceAttentionSeq(s, pair.k, start, end);
                    result.owned[1] = try sliceAttentionSeq(s, pair.v, start, end);
                    dense_out = .{ .k = result.owned[0], .v = result.owned[1] };
                }
                var out_t: DenseKVView.QuantTriples = .{ .owns_handles = false };
                inline for (.{ "k_q", "k_scales", "k_biases", "v_q", "v_scales", "v_biases" }, 2..) |name, i| {
                    const src_arr = @field(aff.triples, name);
                    if (src_arr.ctx != null) {
                        result.owned[i] = try sliceAttentionSeq(s, src_arr, start, end);
                        @field(out_t, name) = result.owned[i];
                    }
                }
                result.view.storage = .{ .deferred_affine = .{
                    .triples = out_t,
                    .dense = dense_out,
                    .owns_dense = false,
                } };
            },
        }
        return result;
    }
    pub fn deinit(self: *KvPrefixView) void {
        for (&self.owned) |*value| if (value.ctx != null) {
            _ = mlx.mlx_array_free(value.*);
            value.* = .{};
        };
    }
};

pub const KVCacheEntry = struct {
    // Storage. In `off` (dense bf16) mode `keys`/`values` are the full
    // [B,H,T,D] buffers and the `*_scales`/`*_biases` fields stay null. In
    // `affine` mode `keys`/`values` hold packed uint32 codes
    // ([B,H,T, D*bits/32]) and the matching scales/biases hold
    // [B,H,T, D/group_size] bf16. Switched on `KVCache.config.scheme`.
    keys: mlx_pages.InPlace,
    values: mlx_pages.InPlace,
    keys_scales: mlx_pages.InPlace,
    keys_biases: mlx_pages.InPlace,
    values_scales: mlx_pages.InPlace,
    values_biases: mlx_pages.InPlace,

    // Views: same layout as the storage fields above but trimmed to
    // [..., offset, ...] (or last `sw` entries during sliding-window decode).
    // SDPA reads dense arrays via `KVCache.denseView`; in `off` mode the
    // dense pair aliases `key_view`/`value_view`, in `affine` mode the
    // dense pair is freshly dequantized from these triples on read.
    key_view: mlx.mlx_array,
    value_view: mlx.mlx_array,
    key_scales_view: mlx.mlx_array,
    key_biases_view: mlx.mlx_array,
    value_scales_view: mlx.mlx_array,
    value_biases_view: mlx.mlx_array,

    offset: usize, // rows STORED (may be < buffer capacity)
    initialized: bool,
    shared_view: bool = false,
    /// Rows dropped off the FRONT by the sliding ring. The absolute token count
    /// this entry describes is `base + offset`; every caller that speaks in
    /// prompt positions (truncate, trimmedCopy) goes through `base`.
    base: usize = 0,
    /// This layer's storage is a ring: its attention reads the tail only, so
    /// rows below the window were dropped and no rewind can reach them.
    ringed: bool = false,
    /// Output dtype restored by `denseView` under `.sym_i8` (scales are always float16).
    dense_dtype: mlx.mlx_dtype = .bfloat16,
};

/// View over a layer's K/V state handed to attention arms. Ownership and
/// storage mode live in the exhaustive tagged union `storage`:
///   * `.borrowed`        — dense K/V aliasing `KVCacheEntry`'s views (no-op `deinit`).
///   * `.owned_dense`     — owned dense K/V handed off by ring compaction.
///   * `.deferred_affine` — quantized K/V triples (`.affine` or `.sym_i8`), either
///                          borrowed from the cache or owned from ring compaction,
///                          with an optional materialized dense K/V pair built
///                          eagerly (`update`/`denseView`) or on demand (`dense`).
pub const DenseKVView = struct {
    pub const KvPair = struct {
        k: mlx.mlx_array = .{ .ctx = null },
        v: mlx.mlx_array = .{ .ctx = null },
    };

    pub const QuantTriples = struct {
        k_q: mlx.mlx_array = .{ .ctx = null },
        k_scales: mlx.mlx_array = .{ .ctx = null },
        k_biases: mlx.mlx_array = .{ .ctx = null },
        v_q: mlx.mlx_array = .{ .ctx = null },
        v_scales: mlx.mlx_array = .{ .ctx = null },
        v_biases: mlx.mlx_array = .{ .ctx = null },
        /// True iff the triples slice a ring's pre-compaction buffer and are
        /// this view's to free (`KVCache.handOffRingViews`); otherwise they are the cache's.
        owns_handles: bool = false,

        pub fn asArray(self: QuantTriples) [6]mlx.mlx_array {
            return .{ self.k_q, self.k_scales, self.k_biases, self.v_q, self.v_scales, self.v_biases };
        }
    };

    pub const AffineTriplePair = struct {
        triples: QuantTriples,
        /// Materialized dense `[B,H,T,D]` pair; `null` while deferred (`updatePacked`).
        dense: ?KvPair = null,
        /// True when `dense` handles are owned by this view and freed by `deinit`
        /// (`false` only for non-owning `KvPrefixView` slices whose backing lives in `KvPrefixView.owned`).
        owns_dense: bool = true,
    };

    pub const Storage = union(enum) {
        borrowed: KvPair,
        owned_dense: KvPair,
        deferred_affine: AffineTriplePair,
    };

    storage: Storage,

    /// Quant params copied off the cache config so call sites don't need
    /// a pointer to it.
    scheme: kv_quant.Scheme = .off,
    bits: u8 = 0,
    group_size: u32 = 0,
    /// Output dtype for `dense()` under `.sym_i8`.
    dense_dtype: mlx.mlx_dtype = .bfloat16,

    /// Buffer capacity along the kv axis of the triples this view borrows
    /// (0 = unknown: a hand-built fixture view). The batched slots split-K
    /// launch derives every stride from it; the solo arm reads real strides.
    kv_cap: c_int = 0,

    comptime {
        std.debug.assert(@hasField(DenseKVView, "storage"));
        for ([_][]const u8{
            "k",
            "v",
            "owned",
            "owns_triple",
            "has_quant_triple",
            "deferred",
            "k_triple_q",
            "k_triple_scales",
            "k_triple_biases",
            "v_triple_q",
            "v_triple_scales",
            "v_triple_biases",
        }) |old_field| {
            if (@hasField(DenseKVView, old_field)) {
                @compileError("DenseKVView must not retain legacy flat field: " ++ old_field);
            }
        }
    }

    pub fn borrowed(k: mlx.mlx_array, v: mlx.mlx_array) DenseKVView {
        return .{ .storage = .{ .borrowed = .{ .k = k, .v = v } } };
    }

    pub fn ownedDense(k: mlx.mlx_array, v: mlx.mlx_array) DenseKVView {
        return .{ .storage = .{ .owned_dense = .{ .k = k, .v = v } } };
    }

    pub fn emptyBorrowed() DenseKVView {
        return .{ .storage = .{ .borrowed = .{} } };
    }

    /// Dense K/V pair when materialized (borrowed or owned), or null handles when deferred.
    pub fn densePair(self: *const DenseKVView) KvPair {
        return switch (self.storage) {
            .borrowed, .owned_dense => |pair| pair,
            .deferred_affine => |aff| aff.dense orelse .{},
        };
    }

    pub fn kArr(self: *const DenseKVView) mlx.mlx_array {
        return self.densePair().k;
    }

    pub fn vArr(self: *const DenseKVView) mlx.mlx_array {
        return self.densePair().v;
    }

    pub fn hasQuantTriple(self: *const DenseKVView) bool {
        return self.storage == .deferred_affine;
    }

    pub fn quantTriples(self: *const DenseKVView) ?QuantTriples {
        return switch (self.storage) {
            .deferred_affine => |aff| aff.triples,
            .borrowed, .owned_dense => null,
        };
    }

    pub fn isDeferred(self: *const DenseKVView) bool {
        return switch (self.storage) {
            .deferred_affine => |aff| aff.dense == null,
            .borrowed, .owned_dense => false,
        };
    }

    /// Builds the dense pair of a deferred view; a view that has it is left as it is. MLX would skip an unread dequant;
    /// the engine runs every op it is given, so a reader that needs the pair asks for it here.
    pub fn dense(self: *DenseKVView, s: mlx.mlx_stream) !void {
        switch (self.storage) {
            .borrowed, .owned_dense => return,
            .deferred_affine => |*aff| {
                if (aff.dense != null) return;
                const t = aff.triples;
                const k = if (self.scheme == .sym_i8)
                    try kv_quant.dequantizeSymI8(s, t.k_q, t.k_scales, self.group_size, self.dense_dtype)
                else
                    try kv_quant.dequantizeAffine(s, t.k_q, t.k_scales, t.k_biases, self.group_size, self.bits);
                errdefer _ = mlx.mlx_array_free(k);
                const v = if (self.scheme == .sym_i8)
                    try kv_quant.dequantizeSymI8(s, t.v_q, t.v_scales, self.group_size, self.dense_dtype)
                else
                    try kv_quant.dequantizeAffine(s, t.v_q, t.v_scales, t.v_biases, self.group_size, self.bits);
                aff.dense = .{ .k = k, .v = v };
                aff.owns_dense = true;
            },
        }
    }

    /// The dense K's shape `[B, heads, len, dim]`, built or not.
    pub fn kShape(self: *const DenseKVView) [4]c_int {
        return switch (self.storage) {
            .borrowed, .owned_dense => |pair| mlx.getShape(pair.k)[0..4].*,
            .deferred_affine => |aff| if (aff.dense) |pair|
                mlx.getShape(pair.k)[0..4].*
            else
                denseShapeOf(aff.triples.k_q, aff.triples.k_scales, self.group_size),
        };
    }

    pub fn vShape(self: *const DenseKVView) [4]c_int {
        return switch (self.storage) {
            .borrowed, .owned_dense => |pair| mlx.getShape(pair.v)[0..4].*,
            .deferred_affine => |aff| if (aff.dense) |pair|
                mlx.getShape(pair.v)[0..4].*
            else
                denseShapeOf(aff.triples.v_q, aff.triples.v_scales, self.group_size),
        };
    }

    fn denseShapeOf(q: mlx.mlx_array, scales: mlx.mlx_array, group_size: u32) [4]c_int {
        const qs = mlx.getShape(q);
        return .{ qs[0], qs[1], qs[2], mlx.getShape(scales)[3] * @as(c_int, @intCast(group_size)) };
    }

    fn freeMlxArray(_: void, arr: mlx.mlx_array) void {
        _ = mlx.mlx_array_free(arr);
    }

    /// Exhaustive ownership teardown parameterized over the free hook (used by `deinit` and pure-CPU unit tests).
    pub fn deinitWith(self: *DenseKVView, ctx: anytype, comptime freeFn: fn (@TypeOf(ctx), mlx.mlx_array) void) void {
        switch (self.storage) {
            .borrowed => {},
            .owned_dense => |pair| {
                if (pair.k.ctx != null) freeFn(ctx, pair.k);
                if (pair.v.ctx != null) freeFn(ctx, pair.v);
                self.storage = .{ .borrowed = .{} };
            },
            .deferred_affine => |aff| {
                if (aff.dense) |pair| {
                    if (aff.owns_dense) {
                        if (pair.k.ctx != null) freeFn(ctx, pair.k);
                        if (pair.v.ctx != null) freeFn(ctx, pair.v);
                    }
                }
                if (aff.triples.owns_handles) {
                    for (aff.triples.asArray()) |a| {
                        if (a.ctx != null) freeFn(ctx, a);
                    }
                }
                self.storage = .{ .borrowed = .{} };
            },
        }
    }

    pub fn deinit(self: *DenseKVView) void {
        self.deinitWith({}, freeMlxArray);
    }
};

pub fn newEmptyKVEntry() KVCacheEntry {
    return .{
        .keys = .none,
        .values = .none,
        .keys_scales = .none,
        .keys_biases = .none,
        .values_scales = .none,
        .values_biases = .none,
        .key_view = mlx.mlx_array_new(),
        .value_view = mlx.mlx_array_new(),
        .key_scales_view = mlx.mlx_array_new(),
        .key_biases_view = mlx.mlx_array_new(),
        .value_scales_view = mlx.mlx_array_new(),
        .value_biases_view = mlx.mlx_array_new(),
        .offset = 0,
        .initialized = false,
    };
}

/// Can this entry still show the window a query at `len` reads? A ringed entry's `base`
/// rows are gone for good; every other entry holds a prefix and clamps anywhere.
fn ringEntryServes(e: *const KVCacheEntry, window: u32, len: usize) bool {
    if (!e.initialized or !e.ringed) return true;
    if (len < e.base) return false;
    return len - e.base >= @min(len, @as(usize, window));
}

/// Reset a cache entry to the empty state, freeing all storage + view
/// handles. Mirror of the per-entry reset in `KVCache.restore`; used by the
/// disk tier (kv_disk_cache.zig) when installing restored buffers.
pub fn resetKVEntry(e: *KVCacheEntry) void {
    freeKVEntry(e);
    e.* = newEmptyKVEntry();
}

pub fn freeKVEntry(e: *KVCacheEntry) void {
    _ = mlx.mlx_array_free(e.keys.array);
    _ = mlx.mlx_array_free(e.values.array);
    _ = mlx.mlx_array_free(e.keys_scales.array);
    _ = mlx.mlx_array_free(e.keys_biases.array);
    _ = mlx.mlx_array_free(e.values_scales.array);
    _ = mlx.mlx_array_free(e.values_biases.array);
    _ = mlx.mlx_array_free(e.key_view);
    _ = mlx.mlx_array_free(e.value_view);
    _ = mlx.mlx_array_free(e.key_scales_view);
    _ = mlx.mlx_array_free(e.key_biases_view);
    _ = mlx.mlx_array_free(e.value_scales_view);
    _ = mlx.mlx_array_free(e.value_biases_view);
}

/// "No width bound" for `slidingTailSpan`: every consumer derives its query offset as
/// `kv_len - q_len`, so width needs no bound.
pub const SLIDING_TRIM_UNBOUNDED: usize = std.math.maxInt(usize);

/// How many TAIL KV entries a forward of `q_len` queries needs from a SLIDING
/// layer. The last query reaches back `window`; the first of the block reaches
/// back `window + q_len - 1`, so the block's union is that many entries.
/// Returns 0 — meaning "hand back the whole cache, no trim" — when the layer
/// does not slide or the block is wider than `max_width`.
///
/// This is what makes a spec verify cost what a decode step costs on a sliding
/// layer: at width 1 it has always returned `window`, but a block-wide verify
/// used to fall through untrimmed and read the ENTIRE cache on every sliding
/// layer, so a 3:1 local:global model paid full attention on 75% of its layers
/// once past the window.
pub fn slidingTailSpan(window: u32, q_len: usize, max_width: usize) u32 {
    if (window == 0 or q_len == 0 or q_len > max_width) return 0;
    return window + @as(u32, @intCast(q_len)) - 1;
}

/// What a sliding layer's K/V view looks like for THIS forward: the `max_kv`
/// to hand `KVCache.update` and the length the view will actually have.
///
/// ONE chokepoint for the policy — every arch path asks it rather than
/// re-deriving the predicate, which is how the standard and MoE paths drifted
/// apart in the first place.
pub const SlidingView = struct {
    /// `max_kv` for `KVCache.update`; 0 = hand back the whole cache.
    span: u32,
    /// The K/V length a sliding layer will see. EVERY mask builder must be
    /// handed this, not `total_kv`: they derive the query offset relatively
    /// (`offset_val = kv_len - q_len`), so a trimmed view with the trimmed
    /// length is correct and a trimmed view with the full length is not.
    kv_len: c_int,
};

var sliding_block_trim_logged: bool = false; // one-shot log guard

pub var row_axis_verify_logged: bool = false;
pub var verify_fail_after_flush: ?usize = null;
pub var deferred_ple_group_syncs: u64 = 0;
/// Slots one batched forward carries (twin of `sched_policy.MAX_BATCH_GROUP`).
pub const MAX_BATCH_ROWS = 64;
pub fn slidingViewFor(cfg: anytype, total_kv: c_int, seq_len: c_int) SlidingView {
    const span: u32 = if (cfg.has_sliding_window)
        slidingTailSpan(cfg.sliding_window, @intCast(seq_len), SLIDING_TRIM_UNBOUNDED)
    else
        0;
    const kv_len: c_int = if (span > 0) @min(total_kv, @as(c_int, @intCast(span))) else total_kv;
    // One-shot: fires only when the BLOCK half of the trim did something — decode has always
    // trimmed to the window.
    if (!sliding_block_trim_logged and span > cfg.sliding_window and kv_len < total_kv) {
        sliding_block_trim_logged = true;
        log.info("[sliding] block trim engaged: window={d} q_len={d} span={d} kv={d} of {d}\n", .{ cfg.sliding_window, seq_len, span, kv_len, total_kv });
    }
    return .{ .span = span, .kv_len = kv_len };
}

/// What a request asks of a cache buffer's growth (`KVCache.heldRows`).
pub const Hold = struct {
    /// Physical reservation in rows. Zero leaves growth to the append policy.
    reserve: u64 = 0,
    /// The request's last row (`KVCache.requestEnd`): no grow passes it. Every hold names one; a buffer no request
    /// has bound has no hold and cannot grow (`KVCache.hold`, `qwen4_qsa_state.qsaHold`).
    end: u64,

    pub const INITIAL_DECODE_SLACK = 512;

    /// Cooler capacity is rounded only after selecting the physical goal.
    pub fn fixedRows(self: Hold, live: u64) u64 {
        return KVCache.heldRows(0, @max(self.reserve, live), self, &.{});
    }

    pub fn reservationFor(self: Hold, needed: u64) u64 {
        if (needed <= self.reserve) return @min(self.reserve, self.end);
        const step = @min(@max(self.reserve / 4, INITIAL_DECODE_SLACK), KVCache.max_grow_tokens);
        return @min(self.end, @max(needed, self.reserve +| step));
    }

    /// The hold of a buffer whose rows each hold `ratio` tokens (a QSA bank's pooled blocks).
    pub fn per(self: Hold, ratio: u64) Hold {
        const r = @max(ratio, 1);
        return .{ .reserve = (self.reserve +| r - 1) / r, .end = (self.end +| r - 1) / r };
    }
};

/// Cache layers whose own row stores a `Room` reports (`Room.rows`): DeepSeek's backbone layers.
pub const store_layers_max = 64;

/// What a prefill chunk finds in the cache it grows (`KVCache.roomAt`), which `bills.chunkGrowthBytes` prices the growth
/// from. The default is a full cache no request has bound: the growth the policy makes from the rows stored.
pub const Room = struct {
    /// The `hold.end` of a room no request has bound.
    pub const unbound_end = std.math.maxInt(u32);

    /// KV rows the buffers hold past the rows stored; 0 = full.
    kv_free: u64 = 0,
    /// History rows (one per `indexer_compress_ratio` tokens) the buffers hold past those the stored tokens fill.
    state_free: u64 = 0,
    hold: Hold = .{ .end = unbound_end },
    /// Rows each layer's own row stores hold (an arch that keeps them beside the KV cache: DeepSeek's compressed rows),
    /// by layer; 0 where a layer has none or none is made yet. The arch's bill grows them by the rule they grow by.
    rows: [store_layers_max]u32 = @splat(0),
};

pub const KVCache = struct {
    entries: []KVCacheEntry,
    step: usize, // absolute sequence position (not affected by sliding window trimming)
    allocator: std.mem.Allocator,
    config: KVQuantConfig,
    /// Physical goal for global layers, independent of the billed request end.
    reserve_tokens: usize = 0,
    /// History can outgrow dense staging under SSD offload.
    history_reserve: usize = 0,
    request_bound: bool = false,
    /// The request's last row (`requestEnd`): no grow passes it (`heldRows`). 0 = no request has bound this cache yet,
    /// and it cannot grow (`grownCapacity`): a request binds it before its first write (`generate.reserveRequestCapacity`).
    end_tokens: usize = 0,
    /// Window a sliding layer's storage rings at (`ModelConfig.sliding_window`);
    /// 0 = every layer stores the whole sequence. A layer rings only on a
    /// forward that hands `update` a non-zero `max_seq` — the one predicate
    /// that says its attention reads the tail and nothing below it.
    swa_ring_window: u32 = 0,
    /// Restore points (`ringMark`) each ringed write fills once it reaches their `step`, before
    /// its compaction drops the rows. Caller-owned; empty outside a prefill.
    ring_marks: []KVCacheSnapshot = &.{},

    pub fn setSwaRing(self: *KVCache, window: u32) void {
        self.swa_ring_window = window;
    }

    /// Rows a ringed entry may hold before it compacts.
    pub fn ringCap(window: u32) usize {
        return @as(usize, window) + SWA_RING_SLACK;
    }

    /// Rows a compaction keeps. The gap below `ringCap` is rewind headroom:
    /// a full-reuse restore clamps back a token and a prefix match lands
    /// wherever the histories diverged, and neither may fall off the ring.
    pub fn ringKeep(window: u32) usize {
        return @as(usize, window) + SWA_RING_SLACK / 2;
    }

    /// Absolute tokens this layer's state describes, rings included.
    pub fn absSeqLen(self: *const KVCache, layer: u32) usize {
        const entry = &self.entries[layer];
        if (!entry.initialized) return 0;
        return entry.base + entry.offset;
    }

    pub fn init(allocator: std.mem.Allocator, num_layers: u32) !KVCache {
        return initWithConfig(allocator, num_layers, KVQuantConfig.dense);
    }

    pub fn initWithConfig(allocator: std.mem.Allocator, num_layers: u32, config: KVQuantConfig) !KVCache {
        const entries = try allocator.alloc(KVCacheEntry, num_layers);
        errdefer allocator.free(entries);
        for (entries) |*e| {
            e.* = newEmptyKVEntry();
        }
        return .{ .entries = entries, .step = 0, .allocator = allocator, .config = config };
    }

    pub fn deinit(self: *KVCache) void {
        for (self.entries) |*e| {
            freeKVEntry(e);
        }
        self.allocator.free(self.entries);
    }

    /// Swap this cache for a freshly-built one under `config`. BUILD FIRST,
    /// then free: `initWithConfig` is fallible, and a caller that reached it
    /// through `cache.deinit(); cache = try init(...)` left a FREED cache
    /// installed on the Trunk on the error path, whose own `deinit`
    /// then freed every handle a second time. The class is "a fallible
    /// re-init behind a deinit"; keeping the order inside ONE helper is what
    /// stops it recurring: every live re-init goes through here, never `.cache = try init` behind a deinit.
    /// Re-initializes the cache to empty entries with `(num_layers, config)` without leaving freed handles on error.
    /// Preserves model-lifetime `swa_ring_window`; intentionally resets per-request holds (`end_tokens`,
    /// `reserve_tokens`) to 0 so the next request must explicitly bind its own capacity.
    pub fn reinit(self: *KVCache, num_layers: u32, config: KVQuantConfig) !void {
        var fresh = try initWithConfig(self.allocator, num_layers, config);
        fresh.swa_ring_window = self.swa_ring_window;
        self.deinit();
        self.* = fresh;
    }

    /// GPU bytes of the buffers this cache owns, at their capacity (a ringed layer's ring). A
    /// restored share is billed to the hot-cache entry that owns its buffers (`shared_view`); the
    /// COW grow that materializes the slot's own copy clears the flag and bills here.
    pub fn residentBytes(self: *const KVCache) u64 {
        return kvEntriesBytes(self.entries);
    }

    /// Capture cache state for speculative-decoding rollback (PLD/drafter).
    /// Snapshots own array handles that share the underlying buffer with the
    /// source via refcount — cheap (no data copy) and immune to subsequent
    /// `update()` calls (which create new buffer handles when growing).
    /// `*_view` fields are excluded because `update()` recreates them every
    /// call.
    pub fn snapshot(self: *const KVCache) !KVCacheSnapshot {
        const out = try self.allocator.alloc(KVCacheEntry, self.entries.len);
        var built: usize = 0;
        errdefer {
            for (out[0..built]) |*e| freeKVEntry(e);
            self.allocator.free(out);
        }
        for (self.entries, 0..) |src, i| {
            out[i] = newEmptyKVEntry();
            built = i + 1;
            out[i].offset = src.offset;
            out[i].base = src.base;
            out[i].ringed = src.ringed;
            out[i].initialized = src.initialized;
            out[i].dense_dtype = src.dense_dtype;
            if (src.initialized) {
                out[i].keys = src.keys.share();
                out[i].values = src.values.share();
                if (self.config.scheme != .off) {
                    out[i].keys_scales = src.keys_scales.share();
                    out[i].values_scales = src.values_scales.share();
                    if (self.config.hasBiases()) {
                        out[i].keys_biases = src.keys_biases.share();
                        out[i].values_biases = src.values_biases.share();
                    }
                }
            }
        }
        return .{ .entries = out, .step = self.step, .allocator = self.allocator, .config = self.config, .swa_ring_window = self.swa_ring_window };
    }

    /// The retention snapshot: `snapshot`, but a ringed entry's storage is
    /// copied down to the rows it actually holds. A ring buffer is allocated at
    /// `ringCap` from its first token, so the refcount share billed — and
    /// pinned — the dead capacity too (a 25-token MiMo prompt cost a full
    /// 640-row ring per sliding layer). The retained rows are unchanged, so
    /// `base`, `offset` and every rewind the ring's slack allows are as well.
    pub fn snapshotRetained(self: *const KVCache, s: mlx.mlx_stream) !KVCacheSnapshot {
        const owned_wide = if (mlx.engine.isStream(s)) mlx.engine.widePhase() else null;
        defer if (owned_wide) |w| w.end();
        var snap = try self.snapshot();
        errdefer snap.deinit();
        const scope = mlx.engine.enter(s);
        defer scope.end();
        const vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(vec);
        var copied: usize = 0;
        for (snap.entries) |*e| {
            if (!e.initialized or !e.ringed) continue;
            if (e.offset >= bufferCapacity(e.keys.array)) continue;
            var bufs: [6]*mlx_pages.InPlace = undefined;
            var n: usize = 2;
            bufs[0] = &e.keys;
            bufs[1] = &e.values;
            if (self.config.scheme != .off) {
                bufs[2] = &e.keys_scales;
                bufs[3] = &e.values_scales;
                n = 4;
                if (self.config.hasBiases()) {
                    bufs[4] = &e.keys_biases;
                    bufs[5] = &e.values_biases;
                    n = 6;
                }
            }
            for (bufs[0..n]) |buf| {
                const owned = try trimRowsOwned(buf.array, e.offset, s);
                buf.deinit();
                buf.* = mlx_pages.InPlace.adopt(owned, .ring);
                _ = mlx.mlx_vector_array_append_value(vec, owned);
            }
            copied += 1;
        }
        // Without the eval the lazy copies pin the ring buffers this exists to release.
        if (copied > 0) try mlx.check(mlx.mlx_eval(vec));
        return snap;
    }

    /// Replace cache state with `snap`. Frees current entries' arrays first;
    /// re-binds via refcount-share from snapshot. After restore, the next
    /// `update()` will recreate `*_view` fields from the restored buffers.
    pub fn restore(self: *KVCache, snap: *const KVCacheSnapshot) !void {
        if (!std.meta.eql(snap.config, self.config)) return error.KvCacheConfigMismatch;
        std.debug.assert(self.entries.len == snap.entries.len);
        for (self.entries, snap.entries) |*dst, src| try self.bindEntry(dst, src);
        self.step = snap.step;
    }

    fn bindEntry(self: *const KVCache, dst: *KVCacheEntry, src: KVCacheEntry) !void {
        freeKVEntry(dst);
        dst.* = newEmptyKVEntry();
        dst.offset = src.offset;
        dst.base = src.base;
        dst.ringed = src.ringed;
        dst.initialized = src.initialized;
        dst.dense_dtype = src.dense_dtype;
        if (src.initialized) {
            dst.keys = src.keys.share();
            dst.values = src.values.share();
            if (self.config.scheme != .off) {
                dst.keys_scales = src.keys_scales.share();
                dst.values_scales = src.values_scales.share();
                if (self.config.hasBiases()) {
                    dst.keys_biases = src.keys_biases.share();
                    dst.values_biases = src.values_biases.share();
                }
            }
            dst.shared_view = true;
        }
    }

    /// A restore point of a ringed cache: each ringed layer's rows `[pos - n, pos)` as owned
    /// copies, n = window + `SWA_RING_CHECKPOINT_BACKOFF`, or as many as the ring holds down to
    /// the window (a ring restored off a checkpoint holds no more). The global layers stay
    /// empty: they hold a prefix and clamp anywhere. Null when no layer rings.
    pub fn ringCheckpoint(self: *const KVCache, pos: usize, s: mlx.mlx_stream) !?KVCacheSnapshot {
        if (self.swa_ring_window == 0) return null;
        var cp = try self.ringMark(pos);
        errdefer cp.deinit();
        const vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(vec);
        for (self.entries, cp.entries) |*src, *dst| {
            if (!src.initialized or !src.ringed) continue;
            const rows = self.ringRowsAt(src, pos) orelse return error.SlidingRingRewindPastWindow;
            try self.copyRingRows(src, dst, pos, rows, s, vec);
        }
        if (mlx.mlx_vector_array_size(vec) == 0) {
            cp.deinit();
            return null;
        }
        // Without the eval the lazy copies pin the ring buffers they were sliced from.
        try mlx.check(mlx.mlx_eval(vec));
        return cp;
    }

    /// An empty restore point at `pos`, for `ring_marks` to fill.
    pub fn ringMark(self: *const KVCache, pos: usize) !KVCacheSnapshot {
        const out = try self.allocator.alloc(KVCacheEntry, self.entries.len);
        for (out) |*e| e.* = newEmptyKVEntry();
        return .{ .entries = out, .step = pos, .allocator = self.allocator, .config = self.config, .swa_ring_window = self.swa_ring_window };
    }

    /// Did every ringed layer fill `mark`? Only then does it restore.
    pub fn ringMarkComplete(self: *const KVCache, mark: *const KVCacheSnapshot) bool {
        var any = false;
        for (self.entries, mark.entries) |*e, *m| {
            if (!e.initialized or !e.ringed) continue;
            if (!m.initialized) return false;
            any = true;
        }
        return any;
    }

    /// Rows a restore point of `src` at `pos` holds: window + backoff at most, at least the window
    /// (or every row from 0). Null when the ring does not hold them (yet, or any more).
    fn ringRowsAt(self: *const KVCache, src: *const KVCacheEntry, pos: usize) ?usize {
        if (pos < src.base or pos > src.base + src.offset) return null;
        const want: usize = @as(usize, self.swa_ring_window) + SWA_RING_CHECKPOINT_BACKOFF;
        const rows = @min(pos - src.base, want);
        if (rows < @min(pos, @as(usize, self.swa_ring_window))) return null;
        return rows;
    }

    /// Owned copies of `src`'s rows `[pos - rows, pos)` into the empty `dst`, each appended to `vec`.
    fn copyRingRows(self: *const KVCache, src: *const KVCacheEntry, dst: *KVCacheEntry, pos: usize, rows: usize, s: mlx.mlx_stream, vec: mlx.mlx_vector_array) !void {
        const from = pos - rows - src.base;
        dst.initialized = true;
        dst.ringed = true;
        dst.dense_dtype = src.dense_dtype;
        dst.base = pos - rows;
        dst.offset = rows;
        const pairs = if (self.config.scheme == .sym_i8) [_]struct { *mlx_pages.InPlace, mlx.mlx_array }{
            .{ &dst.keys, src.keys.array },               .{ &dst.values, src.values.array },
            .{ &dst.keys_scales, src.keys_scales.array }, .{ &dst.values_scales, src.values_scales.array },
            .{ &dst.keys_biases, src.keys_biases.array }, .{ &dst.values_biases, src.values_biases.array },
        } else [_]struct { *mlx_pages.InPlace, mlx.mlx_array }{
            .{ &dst.keys, src.keys.array },                   .{ &dst.values, src.values.array },
            .{ &dst.keys_scales, src.keys_scales.array },     .{ &dst.keys_biases, src.keys_biases.array },
            .{ &dst.values_scales, src.values_scales.array }, .{ &dst.values_biases, src.values_biases.array },
        };
        const n: usize = self.config.bufferCount();
        var staged: [6]mlx.mlx_array = undefined;
        for (pairs[0..n], 0..) |p, idx| {
            const owned = try rowsOwned(p[1], from, from + rows, s);
            p[0].deinit();
            p[0].* = mlx_pages.InPlace.adopt(owned, .ring);
            staged[idx] = owned;
        }
        // Only append to `vec` once all `n` tensors succeeded so a partial failure never leaves freed handles in `vec`.
        for (staged[0..n]) |owned| _ = mlx.mlx_vector_array_append_value(vec, owned);
    }

    /// Fill each ring mark this layer's write has reached, from rows the ring still holds. Reads
    /// only; a failed copy leaves its mark incomplete, and an incomplete mark is never kept.
    pub fn captureRingMarks(self: *KVCache, layer: u32, s: mlx.mlx_stream) void {
        const src = &self.entries[layer];
        const vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(vec);
        const had_error = mlx.errorPending();
        for (self.ring_marks) |*m| {
            const dst = &m.entries[layer];
            if (dst.initialized) continue;
            const rows = self.ringRowsAt(src, m.step) orelse continue;
            self.copyRingRows(src, dst, m.step, rows, s, vec) catch {
                mlx.dropLatchedErrorUnless(had_error);
                freeKVEntry(dst);
                dst.* = newEmptyKVEntry();
            };
        }
        // Left lazy, the copies would pin the pre-compaction buffer until the chunk's eval.
        if (mlx.mlx_vector_array_size(vec) > 0) _ = mlx.mlx_async_eval(vec);
    }

    /// Put a ring checkpoint's rows under the ringed layers of a cache restored from the
    /// same entry. `step` and the global layers stay; the caller's `truncate` clamps both.
    pub fn restoreRing(self: *KVCache, cp: *const KVCacheSnapshot) !void {
        if (!std.meta.eql(cp.config, self.config)) return error.KvCacheConfigMismatch;
        std.debug.assert(self.entries.len == cp.entries.len);
        for (self.entries, cp.entries) |*dst, src| {
            if (src.initialized) try self.bindEntry(dst, src);
        }
    }

    /// The rows a cache buffer's capacity moves in.
    pub const chunk_step = 256;

    /// Cap on the slack a single growth event adds, in tokens. Keeps the
    /// proportional term from over-allocating at very long context (25% of
    /// 200 K would be 50 K tokens of headroom).
    pub const max_grow_tokens = 8192;

    /// PURE: the capacity the K/V buffers must be grown to so `needed` tokens
    /// fit.
    ///
    /// Growing by a fixed `chunk_step` (the pre-#110 policy) means one grow-copy-free every 256 tokens, and
    /// every superseded buffer is orphaned: MLX only reuses a cached buffer
    /// when `cached_size < requested + 2*page_size` (`buffer_cache.h`), and the
    /// next KV buffer is a full chunk past that ~32 KB tolerance. On a 64
    /// KiB/token model at 89 K context that strands ~5.6 GB per 256 generated
    /// tokens in MLX's allocator pool — invisible to `active_bytes`, which is
    /// how the reporter's process reached 81 GB while the panel read 19.6.
    ///
    /// Proportional growth (+25%, floored at one chunk, capped at
    /// `max_grow_tokens`) turns that into ~27 growth events over a 100 K-token
    /// walk instead of 391.
    pub fn nextCapacityPolicy(current_cap: usize, needed: usize) usize {
        if (needed <= current_cap) return current_cap;
        const grow = @min(@max(current_cap / 4, chunk_step), max_grow_tokens);
        const target = @max(needed, current_cap + grow);
        const n_chunks = (target + chunk_step - 1) / chunk_step;
        return n_chunks * chunk_step;
    }

    fn nextCapacity(current_cap: usize, needed: usize) usize {
        return nextCapacityPolicy(current_cap, needed);
    }

    /// PURE: the rows a growing cache buffer holds once it grows from `cur_cap` to take `needed`: the +25% policy,
    /// raised to the reservation and capped at the request's end, on MLX's page grid for buffers of `parts` bytes a row
    /// (none: any rows). The allocators grow to it and the bills price it at the request's end, so from any start,
    /// restored or cold, a cache holds at most `heldRows(0, asked.end, asked, parts)`.
    pub fn heldRows(cur_cap: u64, needed: u64, asked: Hold, parts: []const u64) u64 {
        std.debug.assert(asked.end > 0);
        var rows: u64 = nextCapacityPolicy(@intCast(cur_cap), @intCast(needed));
        if (asked.reserve > rows) rows = roundToStep(asked.reserve);
        rows = @min(rows, roundToStep(@max(asked.end, asked.reserve)));
        rows = @max(rows, roundToStep(needed));
        return if (parts.len == 0) rows else mlx_pages.pagedRows(rows, parts);
    }

    fn roundToStep(rows: u64) u64 {
        return (rows +| chunk_step - 1) / chunk_step * chunk_step;
    }

    /// The request's last row: its prompt, the reply the context leaves it (at least one token, as
    /// `request_policy.clampMaxTokens` grants) and the rows a speculative round writes past it.
    pub fn requestEnd(seq: u64, max_tokens: u64, ctx: u64, past_end: u64) u64 {
        const reply = if (ctx > seq) @min(max_tokens, ctx - seq) else @min(max_tokens, 1);
        return seq +| reply +| past_end;
    }

    /// What a request asks of a cache's growth: its physical reservation and its last row (`requestEnd`);
    /// null until a request binds it (`bound`).
    pub fn hold(self: *const KVCache) ?Hold {
        if (self.end_tokens == 0) return null;
        return .{ .reserve = self.reserve_tokens, .end = self.end_tokens };
    }

    /// Bound every later grow at the request's last row. A cache outlives its request in the hot cache: a new
    /// request sets its own.
    pub fn bound(self: *KVCache, end: usize) void {
        self.end_tokens = end;
    }

    pub fn bindRequest(self: *KVCache, asked: Hold, dense_limit: usize) void {
        self.request_bound = true;
        self.setReservation(asked, dense_limit);
    }

    fn setReservation(self: *KVCache, asked: Hold, dense_limit: usize) void {
        self.history_reserve = @intCast(asked.reserve);
        self.reserve_tokens = if (dense_limit == 0) self.history_reserve else @min(self.history_reserve, dense_limit);
        self.bound(@intCast(asked.end));
    }

    /// Warmup and dry probes may extend their own pass. A served request has a hard ceiling.
    pub fn forwardHold(self: *KVCache, needed: usize, dense_limit: usize) !Hold {
        var asked = Hold{ .reserve = @max(self.history_reserve, self.reserve_tokens), .end = self.end_tokens };
        if (self.request_bound) {
            if (needed > asked.end) return error.FixedBlocksHeld;
            asked.reserve = asked.reservationFor(needed);
        } else {
            asked.reserve = @max(asked.reserve, needed);
            asked.end = @max(asked.end, needed);
        }
        self.setReservation(asked, dense_limit);
        return asked;
    }

    /// Tokens of capacity a request reserves: prompt + allowed generation + one chunk of slack.
    /// The one definition; `server.reservedCacheTokens` delegates here.
    pub fn reservedTokens(seq: u64, max_tokens: u64, chunk: u64, ctx: u64) u64 {
        // Short prompts keep the proportional policy: their whole cache is still billed (`bills.cacheCapacityTokens`),
        // but allocating `max_tokens` of KV up front costs every short request it.
        if (seq < RESERVE_MIN_TOKENS) return 0;
        // Admission covers the full reply even when decode acquires its capacity incrementally.
        const generation: u64 = if (ctx > seq) @min(max_tokens, ctx - seq) else 0;
        return seq +| generation +| @max(chunk, 1);
    }

    /// Prompt length at or above which a request reserves its capacity; below it the flat
    /// runtime floor already covers the transient.
    pub const RESERVE_MIN_TOKENS: u64 = 32768;

    /// How many times a KV capacity buffer actually grew (the moments a second copy of the whole cache exists).
    pub const kv_cap_buf_grows_cell = runtime_cells.kv_cache_cap_buf_grows_cell;
    pub inline fn kvCapBufGrows() *usize {
        return kv_cap_buf_grows_cell.get();
    }

    /// Ask this cache to hold `tokens` up front. Idempotent and monotone.
    pub fn reserve(self: *KVCache, tokens: usize) void {
        if (tokens > self.reserve_tokens) self.reserve_tokens = tokens;
    }

    /// Grow every restored non-ringed layer below the reservation to it, one layer per eval.
    /// Called before a warm prefill writes: left to the decode, the first step past the restored
    /// capacity grows every layer inside one forward, all the old buffers alive beside the new.
    fn entryActiveBufPtrs(entry: *KVCacheEntry, scheme: kv_quant.Scheme) [6]*mlx_pages.InPlace {
        return if (scheme == .sym_i8)
            .{ &entry.keys, &entry.values, &entry.keys_scales, &entry.values_scales, &entry.keys_biases, &entry.values_biases }
        else
            .{ &entry.keys, &entry.values, &entry.keys_scales, &entry.keys_biases, &entry.values_scales, &entry.values_biases };
    }

    fn entryActiveBufs(entry: *const KVCacheEntry, scheme: kv_quant.Scheme) [6]mlx_pages.InPlace {
        return if (scheme == .sym_i8)
            .{ entry.keys, entry.values, entry.keys_scales, entry.values_scales, entry.keys_biases, entry.values_biases }
        else
            .{ entry.keys, entry.values, entry.keys_scales, entry.keys_biases, entry.values_scales, entry.values_biases };
    }

    fn entryActiveViews(entry: *const KVCacheEntry, scheme: kv_quant.Scheme) [6]mlx.mlx_array {
        return if (scheme == .sym_i8)
            .{ entry.key_view, entry.value_view, entry.key_scales_view, entry.value_scales_view, entry.key_biases_view, entry.value_biases_view }
        else
            .{ entry.key_view, entry.value_view, entry.key_scales_view, entry.key_biases_view, entry.value_scales_view, entry.value_biases_view };
    }

    fn entryHasNonSole(entry: *const KVCacheEntry, scheme: kv_quant.Scheme, n: usize, s: mlx.mlx_stream) !bool {
        if (!mlx.engine.isStream(s)) return false;
        const bufs = entryActiveBufs(entry, scheme);
        const views = entryActiveViews(entry, scheme);
        for (bufs[0..n], views[0..n]) |buf, view| {
            if (buf.array.ctx == null) continue;
            if (!mlx.engine.isOurs(buf.array) or !(try mlx.engine.soleWithView(buf.array, view))) return true;
        }
        return false;
    }

    fn bufNeedsDetach(buf: mlx_pages.InPlace, shared_view: bool, s: mlx.mlx_stream) !bool {
        if (shared_view) return true;
        if (!mlx.engine.isStream(s) or buf.array.ctx == null) return false;
        return !mlx.engine.isOurs(buf.array) or !(try mlx.engine.sole(buf.array));
    }

    pub fn growToReservation(self: *KVCache, s: mlx.mlx_stream) !void {
        if (self.reserve_tokens == 0) return;
        if (mlx.engine.isStream(s) and mlx.engine.arenaActive()) {
            mlx.engine.setRefusal("kv_cache.growToReservation: refused during an active arena execution");
            return error.FixedBlocksHeld;
        }
        const owned_wide = if (mlx.engine.isStream(s)) mlx.engine.widePhase() else null;
        defer if (owned_wide) |w| w.end();
        const n: usize = self.config.bufferCount();
        for (self.entries) |*entry| {
            if (!entry.initialized or entry.ringed) continue;
            const min_cap = inPlaceCapacity(entry);
            const cur_cap = maxBufferCapacity(entry);
            const shared_shrink = self.copiesSharedRestore(entry, self.reserve_tokens);
            const need_grow = shared_shrink or min_cap < self.reserve_tokens or min_cap < cur_cap;
            const need_detach = entry.shared_view or try entryHasNonSole(entry, self.config.scheme, n, s);
            if (!need_grow and !need_detach) continue;
            const new_cap: c_int = @intCast(if (need_grow)
                try self.grownCapacity(entry, if (shared_shrink) 0 else cur_cap, @max(entry.offset, self.reserve_tokens), &entryRowBytes(entry, self.config.scheme, n), s)
            else
                cur_cap);
            const views = [_]*mlx.mlx_array{ &entry.key_view, &entry.value_view, &entry.key_scales_view, &entry.key_biases_view, &entry.value_scales_view, &entry.value_biases_view };
            for (views) |view| {
                _ = mlx.mlx_array_free(view.*);
                view.* = mlx.mlx_array_new();
            }
            const bufs = entryActiveBufPtrs(entry, self.config.scheme);
            // Grow payload buffers one at a time and settle each old copy before the next (matching `growAhead`)
            // so replaced buffers return to Metal instead of accumulating in Cooler's free list across layers.
            for (bufs[0..2]) |buf| {
                if (!bufNeedsGrow(buf.*, try bufNeedsDetach(buf.*, entry.shared_view, s), false, new_cap)) continue;
                const sh = mlx.getShape(buf.array);
                try growQuantBuf(s, buf, true, false, entry.offset, new_cap, sh[0], sh[1], sh[3], mlx.mlx_array_dtype(buf.array));
                try mlx.check(mlx.mlx_array_eval(buf.array));
                try mlx_pages.settleGrown(s);
            }
            if (n > 2) {
                const vec = mlx.mlx_vector_array_new();
                defer _ = mlx.mlx_vector_array_free(vec);
                for (bufs[2..n]) |buf| {
                    if (!bufNeedsGrow(buf.*, try bufNeedsDetach(buf.*, entry.shared_view, s), false, new_cap)) continue;
                    const sh = mlx.getShape(buf.array);
                    try growQuantBuf(s, buf, true, false, entry.offset, new_cap, sh[0], sh[1], sh[3], mlx.mlx_array_dtype(buf.array));
                    _ = mlx.mlx_vector_array_append_value(vec, buf.array);
                }
                if (mlx.mlx_vector_array_size(vec) > 0) {
                    try mlx.check(mlx.mlx_eval(vec));
                    try mlx_pages.settleGrown(s);
                }
            }
            // The grown buffers are this cache's own; a shared restore's rows stay with the entry.
            entry.shared_view = false;
            kvCapBufGrows().* += 1;
        }
    }

    /// Pre-allocate a non-ringed attention layer's capacity buffers to the physical reservation
    /// under `widePhase()` so static-bill Cooler forwards can write KV entries in place with pool closed.
    pub fn preallocateGlobalLayer(
        self: *KVCache,
        layer: u32,
        B: c_int,
        heads: c_int,
        k_dim: c_int,
        v_dim: c_int,
        dtype: mlx.mlx_dtype,
        s: mlx.mlx_stream,
    ) !void {
        if (mlx.engine.isStream(s) and mlx.engine.arenaActive()) {
            mlx.engine.setRefusal("kv_cache.preallocateGlobalLayer: refused during an active arena execution");
            return error.FixedBlocksHeld;
        }
        const entry = &self.entries[layer];
        if (entry.ringed) return;
        if (!self.config.validWidth(k_dim) or !self.config.validWidth(v_dim)) return error.TensorShape;
        const asked = self.hold() orelse return error.KvCacheUnbound;
        const goal = if (self.request_bound or self.reserve_tokens > 0) self.reserve_tokens else asked.end;
        const target = @max(goal, entry.offset, 1);
        const n: usize = self.config.bufferCount();
        const min_cap = if (entry.initialized) inPlaceCapacity(entry) else 0;
        const cur_cap = if (entry.initialized) maxBufferCapacity(entry) else 0;
        const shared_shrink = self.copiesSharedRestore(entry, target);
        const need_grow = !entry.initialized or shared_shrink or min_cap < target or min_cap < cur_cap;
        const need_detach = entry.shared_view or (entry.initialized and try entryHasNonSole(entry, self.config.scheme, n, s));
        if (!need_grow and !need_detach) return;
        const new_cap: c_int = @intCast(if (!need_grow)
            cur_cap
        else if (entry.initialized) blk: {
            const parts = entryRowBytes(entry, self.config.scheme, n);
            break :blk try self.grownCapacity(entry, if (shared_shrink) 0 else cur_cap, target, &parts, s);
        } else blk: {
            var cold_parts: [6]u64 = @splat(0);
            if (!mlx.engine.isStream(s)) {
                if (self.config.scheme == .off) {
                    cold_parts[0] = rowBytes(B, heads, k_dim, dtype);
                    cold_parts[1] = rowBytes(B, heads, v_dim, dtype);
                } else if (self.config.scheme == .sym_i8) {
                    const gs: c_int = @intCast(self.config.group_size);
                    cold_parts[0] = rowBytes(B, heads, kv_quant.packedWords(k_dim, 8), .uint32);
                    cold_parts[1] = rowBytes(B, heads, kv_quant.packedWords(v_dim, 8), .uint32);
                    cold_parts[2] = rowBytes(B, heads, @divExact(k_dim, gs), .float16);
                    cold_parts[3] = rowBytes(B, heads, @divExact(v_dim, gs), .float16);
                } else {
                    const bits = self.config.bits;
                    const gs: c_int = @intCast(self.config.group_size);
                    cold_parts[0] = rowBytes(B, heads, kv_quant.packedWords(k_dim, bits), .uint32);
                    cold_parts[1] = rowBytes(B, heads, @divExact(k_dim, gs), dtype);
                    cold_parts[2] = cold_parts[1];
                    cold_parts[3] = rowBytes(B, heads, kv_quant.packedWords(v_dim, bits), .uint32);
                    cold_parts[4] = rowBytes(B, heads, @divExact(v_dim, gs), dtype);
                    cold_parts[5] = cold_parts[4];
                }
            }
            break :blk @as(usize, @intCast(if (mlx.engine.isStream(s)) asked.fixedRows(target) else heldRows(0, target, asked, cold_parts[0..n])));
        });

        const was_init = entry.initialized;
        if (was_init) {
            const views = [_]*mlx.mlx_array{ &entry.key_view, &entry.value_view, &entry.key_scales_view, &entry.key_biases_view, &entry.value_scales_view, &entry.value_biases_view };
            for (views) |view| {
                _ = mlx.mlx_array_free(view.*);
                view.* = mlx.mlx_array_new();
            }
        }

        if (self.config.scheme == .off) {
            if (was_init) {
                if (bufNeedsGrow(entry.keys, try bufNeedsDetach(entry.keys, entry.shared_view, s), false, new_cap)) {
                    try growQuantBuf(s, &entry.keys, true, false, entry.offset, new_cap, B, heads, k_dim, dtype);
                    try mlx.check(mlx.mlx_array_eval(entry.keys.array));
                    try mlx_pages.settleGrown(s);
                }
                if (bufNeedsGrow(entry.values, try bufNeedsDetach(entry.values, entry.shared_view, s), false, new_cap)) {
                    try growQuantBuf(s, &entry.values, true, false, entry.offset, new_cap, B, heads, v_dim, dtype);
                    try mlx.check(mlx.mlx_array_eval(entry.values.array));
                    try mlx_pages.settleGrown(s);
                }
            } else {
                const vec = mlx.mlx_vector_array_new();
                defer _ = mlx.mlx_vector_array_free(vec);
                try growQuantBuf(s, &entry.keys, false, false, entry.offset, new_cap, B, heads, k_dim, dtype);
                try growQuantBuf(s, &entry.values, false, false, entry.offset, new_cap, B, heads, v_dim, dtype);
                _ = mlx.mlx_vector_array_append_value(vec, entry.keys.array);
                _ = mlx.mlx_vector_array_append_value(vec, entry.values.array);
                try mlx.check(mlx.mlx_eval(vec));
            }
        } else if (self.config.scheme == .sym_i8) {
            const gs: c_int = @intCast(self.config.group_size);
            const k_words = kv_quant.packedWords(k_dim, 8);
            const v_words = kv_quant.packedWords(v_dim, 8);
            const k_groups = @divExact(k_dim, gs);
            const v_groups = @divExact(v_dim, gs);
            entry.dense_dtype = dtype;
            if (was_init) {
                if (bufNeedsGrow(entry.keys, try bufNeedsDetach(entry.keys, entry.shared_view, s), false, new_cap)) {
                    try growQuantBuf(s, &entry.keys, true, false, entry.offset, new_cap, B, heads, k_words, .uint32);
                    try mlx.check(mlx.mlx_array_eval(entry.keys.array));
                    try mlx_pages.settleGrown(s);
                }
                if (bufNeedsGrow(entry.values, try bufNeedsDetach(entry.values, entry.shared_view, s), false, new_cap)) {
                    try growQuantBuf(s, &entry.values, true, false, entry.offset, new_cap, B, heads, v_words, .uint32);
                    try mlx.check(mlx.mlx_array_eval(entry.values.array));
                    try mlx_pages.settleGrown(s);
                }
                const vec = mlx.mlx_vector_array_new();
                defer _ = mlx.mlx_vector_array_free(vec);
                const meta_bufs = [_]*mlx_pages.InPlace{ &entry.keys_scales, &entry.values_scales };
                const meta_dims = [_]c_int{ k_groups, v_groups };
                for (meta_bufs, meta_dims) |buf, dim| {
                    if (!bufNeedsGrow(buf.*, try bufNeedsDetach(buf.*, entry.shared_view, s), false, new_cap)) continue;
                    try growQuantBuf(s, buf, true, false, entry.offset, new_cap, B, heads, dim, .float16);
                    _ = mlx.mlx_vector_array_append_value(vec, buf.array);
                }
                if (mlx.mlx_vector_array_size(vec) > 0) {
                    try mlx.check(mlx.mlx_eval(vec));
                    try mlx_pages.settleGrown(s);
                }
            } else {
                const vec = mlx.mlx_vector_array_new();
                defer _ = mlx.mlx_vector_array_free(vec);
                try growQuantBuf(s, &entry.keys, false, false, entry.offset, new_cap, B, heads, k_words, .uint32);
                try growQuantBuf(s, &entry.keys_scales, false, false, entry.offset, new_cap, B, heads, k_groups, .float16);
                try growQuantBuf(s, &entry.values, false, false, entry.offset, new_cap, B, heads, v_words, .uint32);
                try growQuantBuf(s, &entry.values_scales, false, false, entry.offset, new_cap, B, heads, v_groups, .float16);
                _ = mlx.mlx_vector_array_append_value(vec, entry.keys.array);
                _ = mlx.mlx_vector_array_append_value(vec, entry.keys_scales.array);
                _ = mlx.mlx_vector_array_append_value(vec, entry.values.array);
                _ = mlx.mlx_vector_array_append_value(vec, entry.values_scales.array);
                try mlx.check(mlx.mlx_eval(vec));
            }
        } else {
            const bits = self.config.bits;
            const gs: c_int = @intCast(self.config.group_size);
            const k_words = kv_quant.packedWords(k_dim, bits);
            const v_words = kv_quant.packedWords(v_dim, bits);
            const k_groups = @divExact(k_dim, gs);
            const v_groups = @divExact(v_dim, gs);
            if (was_init) {
                if (bufNeedsGrow(entry.keys, try bufNeedsDetach(entry.keys, entry.shared_view, s), false, new_cap)) {
                    try growQuantBuf(s, &entry.keys, true, false, entry.offset, new_cap, B, heads, k_words, .uint32);
                    try mlx.check(mlx.mlx_array_eval(entry.keys.array));
                    try mlx_pages.settleGrown(s);
                }
                if (bufNeedsGrow(entry.values, try bufNeedsDetach(entry.values, entry.shared_view, s), false, new_cap)) {
                    try growQuantBuf(s, &entry.values, true, false, entry.offset, new_cap, B, heads, v_words, .uint32);
                    try mlx.check(mlx.mlx_array_eval(entry.values.array));
                    try mlx_pages.settleGrown(s);
                }
                const vec = mlx.mlx_vector_array_new();
                defer _ = mlx.mlx_vector_array_free(vec);
                const meta_bufs = [_]*mlx_pages.InPlace{ &entry.keys_scales, &entry.keys_biases, &entry.values_scales, &entry.values_biases };
                const meta_dims = [_]c_int{ k_groups, k_groups, v_groups, v_groups };
                for (meta_bufs, meta_dims) |buf, dim| {
                    if (!bufNeedsGrow(buf.*, try bufNeedsDetach(buf.*, entry.shared_view, s), false, new_cap)) continue;
                    try growQuantBuf(s, buf, true, false, entry.offset, new_cap, B, heads, dim, dtype);
                    _ = mlx.mlx_vector_array_append_value(vec, buf.array);
                }
                if (mlx.mlx_vector_array_size(vec) > 0) {
                    try mlx.check(mlx.mlx_eval(vec));
                    try mlx_pages.settleGrown(s);
                }
            } else {
                const vec = mlx.mlx_vector_array_new();
                defer _ = mlx.mlx_vector_array_free(vec);
                try growQuantBuf(s, &entry.keys, false, false, entry.offset, new_cap, B, heads, k_words, .uint32);
                try growQuantBuf(s, &entry.keys_scales, false, false, entry.offset, new_cap, B, heads, k_groups, dtype);
                try growQuantBuf(s, &entry.keys_biases, false, false, entry.offset, new_cap, B, heads, k_groups, dtype);
                try growQuantBuf(s, &entry.values, false, false, entry.offset, new_cap, B, heads, v_words, .uint32);
                try growQuantBuf(s, &entry.values_scales, false, false, entry.offset, new_cap, B, heads, v_groups, dtype);
                try growQuantBuf(s, &entry.values_biases, false, false, entry.offset, new_cap, B, heads, v_groups, dtype);
                _ = mlx.mlx_vector_array_append_value(vec, entry.keys.array);
                _ = mlx.mlx_vector_array_append_value(vec, entry.keys_scales.array);
                _ = mlx.mlx_vector_array_append_value(vec, entry.keys_biases.array);
                _ = mlx.mlx_vector_array_append_value(vec, entry.values.array);
                _ = mlx.mlx_vector_array_append_value(vec, entry.values_scales.array);
                _ = mlx.mlx_vector_array_append_value(vec, entry.values_biases.array);
                try mlx.check(mlx.mlx_eval(vec));
            }
        }

        entry.shared_view = false;
        entry.initialized = true;
    }

    /// Cut every owned, non-ringed layer to the rows it holds (capacity == rows), for a cache about to be committed to the hot
    /// cache: a request can reserve beyond its live rows, and a hot-cache entry bills
    /// the capacity of its buffers (`prefix_cache.snapshotBytes`). A buffer at a time, each evaluated and its old copy released
    /// before the next, so the copy beside the cache is the widest buffer's rows (`bills.commitTrimBytes`). A shared restore's
    /// buffers are the entry's, not this cache's to cut.
    pub fn shrinkToRows(self: *KVCache, s: mlx.mlx_stream) !void {
        const owned_wide = if (mlx.engine.isStream(s)) mlx.engine.widePhase() else null;
        defer if (owned_wide) |w| w.end();
        const n: usize = self.config.bufferCount();
        for (self.entries) |*entry| {
            if (!entry.initialized or entry.ringed or entry.shared_view or entry.offset == 0) continue;
            if (maxBufferCapacity(entry) <= entry.offset) continue;
            const views = [_]*mlx.mlx_array{ &entry.key_view, &entry.value_view, &entry.key_scales_view, &entry.key_biases_view, &entry.value_scales_view, &entry.value_biases_view };
            for (views) |view| {
                _ = mlx.mlx_array_free(view.*);
                view.* = mlx.mlx_array_new();
            }
            const bufs = entryActiveBufPtrs(entry, self.config.scheme);
            for (bufs[0..n]) |buf| {
                if (bufferCapacity(buf.array) <= entry.offset) continue;
                try cutBuf(s, buf, entry.offset);
                try mlx.check(mlx.mlx_array_eval(buf.array));
                try mlx_pages.settleGrown(s);
            }
        }
    }

    /// Replace `buf` with a copy of its first `rows` rows; the slice that names them is released on return, with the old buffer.
    fn cutBuf(s: mlx.mlx_stream, buf: *mlx_pages.InPlace, rows: usize) !void {
        const sh = mlx.getShape(buf.array);
        const start = [_]c_int{ 0, 0, 0, 0 };
        const stop = [_]c_int{ sh[0], sh[1], @intCast(rows), sh[3] };
        const strides = [_]c_int{ 1, 1, 1, 1 };
        var kept = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(kept);
        try mlx.check(mlx.mlx_slice(&kept, buf.array, &start, 4, &stop, 4, &strides, 4, s));
        const cut = try mlx_pages.cutBuffer(kept, s);
        buf.deinit();
        buf.* = cut;
    }

    /// Grow every initialized, unshared, non-ringed layer whose next `rows` would pass its capacity, one layer per
    /// eval, before a forward builds. Left to the forward, a decode step past the capacity grew every layer inside its
    /// lazy graph, each old buffer alive beside its new one until the step ran: the whole cache twice, unbilled.
    pub fn growAhead(self: *KVCache, rows: usize, s: mlx.mlx_stream) !void {
        const owned_wide = if (mlx.engine.isStream(s)) mlx.engine.widePhase() else null;
        defer if (owned_wide) |w| w.end();
        const n: usize = self.config.bufferCount();
        for (self.entries) |*entry| {
            if (!entry.initialized or entry.ringed or entry.shared_view) continue;
            const min_cap = inPlaceCapacity(entry);
            const cur_cap = maxBufferCapacity(entry);
            const needed = entry.offset + rows;
            if (needed <= min_cap and min_cap >= cur_cap) continue;
            const new_cap: c_int = @intCast(try self.grownCapacity(entry, cur_cap, needed, &entryRowBytes(entry, self.config.scheme, n), s));
            const views = [_]*mlx.mlx_array{ &entry.key_view, &entry.value_view, &entry.key_scales_view, &entry.key_biases_view, &entry.value_scales_view, &entry.value_biases_view };
            for (views) |view| {
                _ = mlx.mlx_array_free(view.*);
                view.* = mlx.mlx_array_new();
            }
            const bufs = entryActiveBufPtrs(entry, self.config.scheme);
            // Grow payload buffers one at a time (each evaluated and its old copy released before the next)
            // so transient peak stays bounded by one payload buffer; batch the 4 tiny scale/bias buffers
            // (combined <= 1/4 of a single payload buffer) into one eval to halve GPU drains per layer.
            for (bufs[0..2]) |buf| {
                if (!bufNeedsGrow(buf.*, false, false, new_cap)) continue;
                const sh = mlx.getShape(buf.array);
                try growQuantBuf(s, buf, true, false, entry.offset, new_cap, sh[0], sh[1], sh[3], mlx.mlx_array_dtype(buf.array));
                try mlx.check(mlx.mlx_array_eval(buf.array));
                try mlx_pages.settleGrown(s);
            }
            if (n > 2) {
                const vec = mlx.mlx_vector_array_new();
                defer _ = mlx.mlx_vector_array_free(vec);
                for (bufs[2..n]) |buf| {
                    if (!bufNeedsGrow(buf.*, false, false, new_cap)) continue;
                    const sh = mlx.getShape(buf.array);
                    try growQuantBuf(s, buf, true, false, entry.offset, new_cap, sh[0], sh[1], sh[3], mlx.mlx_array_dtype(buf.array));
                    _ = mlx.mlx_vector_array_append_value(vec, buf.array);
                }
                if (mlx.mlx_vector_array_size(vec) > 0) {
                    try mlx.check(mlx.mlx_eval(vec));
                    try mlx_pages.settleGrown(s);
                }
            }
            kvCapBufGrows().* += 1;
        }
    }

    /// `update` for a reader of the quant triples: a quantized view's dense pair is built only when the reader asks
    /// (`DenseKVView.dense`).
    pub fn updatePacked(self: *KVCache, layer: u32, new_k: mlx.mlx_array, new_v: mlx.mlx_array, s: mlx.mlx_stream, max_seq: u32) !DenseKVView {
        switch (self.config.scheme) {
            .off => return self.updateDense(layer, new_k, new_v, s, max_seq),
            .sym_i8 => return self.updateSymI8(layer, new_k, new_v, s, max_seq, true),
            .affine => return self.updateAffine(layer, new_k, new_v, s, max_seq, true),
        }
    }

    pub fn update(self: *KVCache, layer: u32, new_k: mlx.mlx_array, new_v: mlx.mlx_array, s: mlx.mlx_stream, max_seq: u32) !DenseKVView {
        switch (self.config.scheme) {
            .off => return self.updateDense(layer, new_k, new_v, s, max_seq),
            .sym_i8 => return self.updateSymI8(layer, new_k, new_v, s, max_seq, false),
            .affine => return self.updateAffine(layer, new_k, new_v, s, max_seq, false),
        }
    }

    pub fn appendBatched(
        stacked_k: mlx.mlx_array,
        stacked_v: mlx.mlx_array,
        caches: []const *KVCache,
        layer: u32,
        s: mlx.mlx_stream,
        max_seq: u32,
        scheme: KVQuantConfig,
    ) !void {
        if (scheme.scheme == .sym_i8 and kv_quant.appendSymI8Applies(s, stacked_k, stacked_v, scheme.group_size)) {
            for (caches, 0..) |cache, i| {
                const k_slot = try sliceStackedRow(s, stacked_k, i);
                defer _ = mlx.mlx_array_free(k_slot);
                const v_slot = try sliceStackedRow(s, stacked_v, i);
                defer _ = mlx.mlx_array_free(v_slot);
                var view = try cache.updatePacked(layer, k_slot, v_slot, s, max_seq);
                view.deinit();
            }
            return;
        }
        if (scheme.scheme == .affine and kv_quant.appendAffineApplies(s, stacked_k, stacked_v, scheme.group_size, scheme.bits)) {
            for (caches, 0..) |cache, i| {
                const k_slot = try sliceStackedRow(s, stacked_k, i);
                defer _ = mlx.mlx_array_free(k_slot);
                const v_slot = try sliceStackedRow(s, stacked_v, i);
                defer _ = mlx.mlx_array_free(v_slot);
                var view = try cache.updatePacked(layer, k_slot, v_slot, s, max_seq);
                view.deinit();
            }
            return;
        }
        if (scheme.scheme == .affine and (scheme.bits == 8 or scheme.bits == 6)) {
            const Once = struct {
                var logged: bool = false;
            };
            if (!Once.logged) {
                Once.logged = true;
                log.info("[batched] affine-{d} kv append engaged (slots={d}) (batched_kv_append_override=false restores per-slot appends)\n", .{ scheme.bits, caches.len });
            }
            try appendAffineBatched(stacked_k, stacked_v, caches, layer, s, max_seq, scheme);
            return;
        }
        try appendBatchedPerSlot(stacked_k, stacked_v, caches, layer, s, max_seq);
    }

    pub fn appendFromStacked(
        stacked_k: mlx.mlx_array,
        stacked_v: mlx.mlx_array,
        caches: []const *KVCache,
        layer: u32,
        s: mlx.mlx_stream,
        max_seq: u32,
        use_batched: bool,
    ) !void {
        if (use_batched and caches.len > 0 and sameConfig(caches)) {
            try appendBatched(stacked_k, stacked_v, caches, layer, s, max_seq, caches[0].config);
            return;
        }
        try appendBatchedPerSlot(stacked_k, stacked_v, caches, layer, s, max_seq);
    }

    fn sameConfig(caches: []const *KVCache) bool {
        for (caches[1..]) |c| if (!std.meta.eql(c.config, caches[0].config)) return false;
        return true;
    }

    fn appendBatchedPerSlot(
        stacked_k: mlx.mlx_array,
        stacked_v: mlx.mlx_array,
        caches: []const *KVCache,
        layer: u32,
        s: mlx.mlx_stream,
        max_seq: u32,
    ) !void {
        for (caches, 0..) |cache, i| {
            const k_slot = try sliceStackedRow(s, stacked_k, i);
            defer _ = mlx.mlx_array_free(k_slot);
            const v_slot = try sliceStackedRow(s, stacked_v, i);
            defer _ = mlx.mlx_array_free(v_slot);
            var view = try cache.update(layer, k_slot, v_slot, s, max_seq);
            view.deinit();
        }
    }

    pub fn sliceStackedRow(s: mlx.mlx_stream, stacked: mlx.mlx_array, i: usize) !mlx.mlx_array {
        const sh = mlx.getShape(stacked);
        const i_c: c_int = @intCast(i);
        const start = [_]c_int{ i_c, 0, 0, 0 };
        const stop = [_]c_int{ i_c + 1, sh[1], sh[2], sh[3] };
        const strides = [_]c_int{ 1, 1, 1, 1 };
        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_slice(&out, stacked, &start, 4, &stop, 4, &strides, 4, s));
        return out;
    }

    fn appendAffineBatched(
        stacked_k: mlx.mlx_array,
        stacked_v: mlx.mlx_array,
        caches: []const *KVCache,
        layer: u32,
        s: mlx.mlx_stream,
        max_seq: u32,
        scheme: KVQuantConfig,
    ) !void {
        var new_kq = try kv_quant.quantizeAffine(s, stacked_k, scheme.group_size, scheme.bits);
        defer new_kq.deinit();
        var new_vq = try kv_quant.quantizeAffine(s, stacked_v, scheme.group_size, scheme.bits);
        defer new_vq.deinit();
        for (caches, 0..) |cache, i| {
            var row_kq: kv_quant.QuantizedKV = .{
                .q = mlx.mlx_array_new(),
                .scales = mlx.mlx_array_new(),
                .biases = mlx.mlx_array_new(),
            };
            defer row_kq.deinit();
            _ = mlx.mlx_array_free(row_kq.q);
            row_kq.q = try sliceStackedRow(s, new_kq.q, i);
            _ = mlx.mlx_array_free(row_kq.scales);
            row_kq.scales = try sliceStackedRow(s, new_kq.scales, i);
            _ = mlx.mlx_array_free(row_kq.biases);
            row_kq.biases = try sliceStackedRow(s, new_kq.biases, i);
            var row_vq: kv_quant.QuantizedKV = .{
                .q = mlx.mlx_array_new(),
                .scales = mlx.mlx_array_new(),
                .biases = mlx.mlx_array_new(),
            };
            defer row_vq.deinit();
            _ = mlx.mlx_array_free(row_vq.q);
            row_vq.q = try sliceStackedRow(s, new_vq.q, i);
            _ = mlx.mlx_array_free(row_vq.scales);
            row_vq.scales = try sliceStackedRow(s, new_vq.scales, i);
            _ = mlx.mlx_array_free(row_vq.biases);
            row_vq.biases = try sliceStackedRow(s, new_vq.biases, i);
            if (try cache.writeAffineChunk(layer, row_kq, row_vq, s, max_seq)) {
                const old = try handOffRingViews(&cache.entries[layer], s, 6, max_seq);
                for (old) |a| _ = mlx.mlx_array_free(a);
            }
        }
    }

    fn updateSymI8(self: *KVCache, layer: u32, new_k: mlx.mlx_array, new_v: mlx.mlx_array, s: mlx.mlx_stream, max_seq: u32, deferred: bool) !DenseKVView {
        const entry = &self.entries[layer];
        const group_size: u32 = self.config.group_size;
        const k_shape = mlx.getShape(new_k);
        const v_shape = mlx.getShape(new_v);
        if (k_shape.len != 4 or v_shape.len != 4 or !std.mem.eql(c_int, k_shape[0..3], v_shape[0..3]) or
            !self.config.validWidth(k_shape[3]) or !self.config.validWidth(v_shape[3])) return error.TensorShape;
        if (mlx.mlx_array_dtype(new_k) != mlx.mlx_array_dtype(new_v)) return error.TensorDtype;
        const new_len: usize = @intCast(k_shape[2]);
        const B = k_shape[0];
        const heads = k_shape[1];
        const dt = mlx.mlx_array_dtype(new_k);
        const gs: c_int = @intCast(group_size);
        const q_last = kv_quant.packedWords(k_shape[3], 8);
        const vq_last = kv_quant.packedWords(v_shape[3], 8);
        const sc_last = @divExact(k_shape[3], gs);
        const vsc_last = @divExact(v_shape[3], gs);

        const will_ring = entry.ringed or (self.swa_ring_window > 0 and max_seq > 0);
        const shared = !will_ring and self.copiesSharedRestore(entry, entry.offset + new_len);
        const min_cap = inPlaceCapacity(entry);
        const max_cap = maxBufferCapacity(entry);
        const will_grow = !entry.initialized or shared or entry.offset + new_len > min_cap or min_cap < max_cap;
        if (mlx.engine.isStream(s) and mlx.engine.arenaActive()) {
            if (will_grow or (entry.initialized and entry.shared_view)) {
                mlx.engine.setRefusal("kv_cache.updateSymI8: buffer grow or shared-view CoW refused during an active arena execution");
                return error.FixedBlocksHeld;
            }
            if (try entryHasNonSole(entry, .sym_i8, 4, s)) {
                mlx.engine.setRefusal("kv_cache.updateSymI8: buffer is held by another live view during an active arena execution");
                return error.FixedBlocksHeld;
            }
        }
        if (will_ring) entry.ringed = true;
        for ([_]*mlx.mlx_array{ &entry.key_view, &entry.value_view, &entry.key_scales_view, &entry.key_biases_view, &entry.value_scales_view, &entry.value_biases_view }) |v| {
            _ = mlx.mlx_array_free(v.*);
            v.* = mlx.mlx_array_new();
        }
        if (entry.initialized and entry.shared_view and !will_grow) try cowSymI8Buffers(s, entry);

        if (will_grow) {
            const needed = entry.offset + new_len;
            const cur_cap = if (entry.initialized and !shared) max_cap else 0;
            const parts = [_]u64{
                rowBytes(B, heads, q_last, .uint32),   rowBytes(B, heads, vq_last, .uint32),
                rowBytes(B, heads, sc_last, .float16), rowBytes(B, heads, vsc_last, .float16),
            };
            const new_cap: c_int = @intCast(try self.grownCapacity(entry, cur_cap, needed, &parts, s));
            kvCapBufGrows().* += 1;
            const initialized = entry.initialized;
            if (!initialized or bufNeedsGrow(entry.keys, entry.shared_view, entry.ringed, new_cap))
                try growQuantBuf(s, &entry.keys, initialized, entry.ringed, entry.offset, new_cap, B, heads, q_last, .uint32);
            if (!initialized or bufNeedsGrow(entry.values, entry.shared_view, entry.ringed, new_cap))
                try growQuantBuf(s, &entry.values, initialized, entry.ringed, entry.offset, new_cap, B, heads, vq_last, .uint32);
            if (!initialized or bufNeedsGrow(entry.keys_scales, entry.shared_view, entry.ringed, new_cap))
                try growQuantBuf(s, &entry.keys_scales, initialized, entry.ringed, entry.offset, new_cap, B, heads, sc_last, .float16);
            if (!initialized or bufNeedsGrow(entry.values_scales, entry.shared_view, entry.ringed, new_cap))
                try growQuantBuf(s, &entry.values_scales, initialized, entry.ringed, entry.offset, new_cap, B, heads, vsc_last, .float16);
            entry.initialized = true;
        }
        entry.shared_view = false;
        entry.dense_dtype = dt;

        const dsts = [4]mlx.mlx_array{
            entry.keys.array,
            entry.keys_scales.array,
            entry.values.array,
            entry.values_scales.array,
        };
        const exp_last = [4]c_int{ q_last, sc_last, vq_last, vsc_last };
        const exp_dt = [4]mlx.mlx_dtype{ .uint32, .float16, .uint32, .float16 };
        const dst_cap = bufferCapacity(entry.keys.array);
        const can_in_place = blk: {
            if (!kv_quant.appendSymI8Applies(s, new_k, new_v, group_size)) break :blk false;
            if (dst_cap > std.math.maxInt(i32) or entry.offset > dst_cap or new_len > dst_cap - entry.offset) break :blk false;
            const cap_c: c_int = @intCast(dst_cap);
            for (dsts, 0..) |d, i| {
                if (!mlx.engine.isOurs(d) or mlx.mlx_array_ndim(d) != 4 or mlx.mlx_array_dtype(d) != exp_dt[i]) break :blk false;
                const sh = mlx.getShape(d);
                if (sh[0] != B or sh[1] != heads or sh[2] != cap_c or sh[3] != exp_last[i]) break :blk false;
            }
            break :blk true;
        };
        if (can_in_place) {
            try kv_quant.appendSymI8InPlace(s, new_k, new_v, &dsts, entry.offset, dst_cap, group_size);
        } else {
            var new_kq = try kv_quant.quantizeSymI8(s, new_k, group_size);
            defer new_kq.deinit();
            var new_vq = try kv_quant.quantizeSymI8(s, new_v, group_size);
            defer new_vq.deinit();
            try writeAtOffset(s, &entry.keys, entry.offset, new_kq.q);
            try writeAtOffset(s, &entry.values, entry.offset, new_vq.q);
            try writeAtOffset(s, &entry.keys_scales, entry.offset, new_kq.scales);
            try writeAtOffset(s, &entry.values_scales, entry.offset, new_vq.scales);
        }

        entry.offset += new_len;
        if (layer == 0) self.step += new_len;
        const total: c_int = @intCast(entry.offset);
        const view_start: c_int = if (max_seq > 0 and entry.offset > max_seq)
            total - @as(c_int, @intCast(max_seq))
        else
            0;
        try buildSliceView(s, &entry.key_view, entry.keys.array, total, view_start);
        try buildSliceView(s, &entry.value_view, entry.values.array, total, view_start);
        try buildSliceView(s, &entry.key_scales_view, entry.keys_scales.array, total, view_start);
        try buildSliceView(s, &entry.value_scales_view, entry.values_scales.array, total, view_start);
        const compacted = try self.ringCompact(layer, s);
        var trip: [4]mlx.mlx_array = .{ entry.key_view, entry.key_scales_view, entry.value_view, entry.value_scales_view };
        if (compacted) trip = try handOffRingViews(entry, s, 4, max_seq);
        errdefer if (compacted) for (trip) |a| {
            _ = mlx.mlx_array_free(a);
        };
        const kv_cap: c_int = if (compacted) 0 else sharedQuantBufferCap(entry, .sym_i8);
        const triples: DenseKVView.QuantTriples = .{
            .k_q = trip[0],
            .k_scales = trip[1],
            .v_q = trip[2],
            .v_scales = trip[3],
            .owns_handles = compacted,
        };
        if (deferred) return .{
            .storage = .{ .deferred_affine = .{ .triples = triples, .dense = null } },
            .kv_cap = kv_cap,
            .scheme = .sym_i8,
            .bits = 8,
            .group_size = group_size,
            .dense_dtype = dt,
        };
        const dense_k = try kv_quant.dequantizeSymI8(s, trip[0], trip[1], group_size, dt);
        errdefer _ = mlx.mlx_array_free(dense_k);
        const dense_v = try kv_quant.dequantizeSymI8(s, trip[2], trip[3], group_size, dt);
        return .{
            .storage = .{ .deferred_affine = .{
                .triples = triples,
                .dense = .{ .k = dense_k, .v = dense_v },
            } },
            .kv_cap = kv_cap,
            .scheme = .sym_i8,
            .bits = 8,
            .group_size = group_size,
            .dense_dtype = dt,
        };
    }

    fn cowSymI8Buffers(s: mlx.mlx_stream, entry: *KVCacheEntry) !void {
        const bufs = [_]*mlx_pages.InPlace{
            &entry.keys,
            &entry.values,
            &entry.keys_scales,
            &entry.values_scales,
        };
        for (bufs) |buf| {
            const owned = try materializedOwnedCopy(s, buf.array);
            _ = mlx.mlx_array_free(buf.array);
            buf.* = buf.replaced(owned);
        }
    }

    fn updateAffine(self: *KVCache, layer: u32, new_k: mlx.mlx_array, new_v: mlx.mlx_array, s: mlx.mlx_stream, max_seq: u32, deferred: bool) !DenseKVView {
        const cfg = self.config;
        const group_size: u32 = cfg.group_size;
        const bits: u8 = cfg.bits;

        if (kv_quant.appendAffineApplies(s, new_k, new_v, group_size, bits)) {
            return self.updateAffineFused(layer, new_k, new_v, s, max_seq, deferred);
        }

        // 1. Free stale views (6 of them — dense + 4 quant scale/bias views).
        // 2. Quantize incoming K/V.
        var new_kq = try kv_quant.quantizeAffine(s, new_k, group_size, bits);
        defer new_kq.deinit();
        var new_vq = try kv_quant.quantizeAffine(s, new_v, group_size, bits);
        defer new_vq.deinit();

        // 3. Shape info: new_k is [B, heads, new_len, head_dim]. The V widths
        //    are solved from new_v's OWN head dim, not K's: an MLA arch scores
        //    over nope+rope (192) and stores values at v_head_dim (128), so a
        //    K-derived packed width writes a 16-u32 chunk into a 24-u32 window
        //    (an mlx slice_update mismatch we cannot catch). Identical on every
        //    symmetric arch — the same generalization `updateDense` carries.
        return self.appendQuantizedMode(layer, new_kq, new_vq, s, max_seq, deferred);
    }

    /// Single-dispatch Cooler fast path for `updateAffine`: quantizes strided `new_k`/`new_v`
    /// directly into the entry's 6 cache buffers at `entry.offset` (zero contiguous copies,
    /// zero temporary quantized triples, zero slice_updates).
    fn updateAffineFused(self: *KVCache, layer: u32, new_k: mlx.mlx_array, new_v: mlx.mlx_array, s: mlx.mlx_stream, max_seq: u32, deferred: bool) !DenseKVView {
        const entry = &self.entries[layer];
        const group_size: u32 = self.config.group_size;
        const bits: u8 = self.config.bits;

        const k_shape = mlx.getShape(new_k);
        const v_shape = mlx.getShape(new_v);
        const new_len: usize = @intCast(k_shape[2]);
        const B = k_shape[0];
        const heads = k_shape[1];
        const dt = mlx.mlx_array_dtype(new_k);
        const gs: c_int = @intCast(group_size);
        const q_last = kv_quant.packedWords(k_shape[3], bits);
        const vq_last = kv_quant.packedWords(v_shape[3], bits);
        const sc_last = @divExact(k_shape[3], gs);
        const vsc_last = @divExact(v_shape[3], gs);

        const will_ring = entry.ringed or (self.swa_ring_window > 0 and max_seq > 0);
        const shared = !will_ring and self.copiesSharedRestore(entry, entry.offset + new_len);
        const min_cap = inPlaceCapacity(entry);
        const max_cap = maxBufferCapacity(entry);
        const will_grow = !entry.initialized or shared or entry.offset + new_len > min_cap or min_cap < max_cap;
        if (mlx.engine.isStream(s) and mlx.engine.arenaActive()) {
            if (will_grow or (entry.initialized and entry.shared_view)) {
                mlx.engine.setRefusal("kv_cache.updateAffine: buffer grow or shared-view CoW refused during an active arena execution");
                return error.FixedBlocksHeld;
            }
            if (try entryHasNonSole(entry, .affine, 6, s)) {
                mlx.engine.setRefusal("kv_cache.updateAffine: buffer is held by another live view during an active arena execution");
                return error.FixedBlocksHeld;
            }
        }
        if (will_ring) entry.ringed = true;
        _ = mlx.mlx_array_free(entry.key_view);
        _ = mlx.mlx_array_free(entry.value_view);
        _ = mlx.mlx_array_free(entry.key_scales_view);
        _ = mlx.mlx_array_free(entry.key_biases_view);
        _ = mlx.mlx_array_free(entry.value_scales_view);
        _ = mlx.mlx_array_free(entry.value_biases_view);
        entry.key_view = mlx.mlx_array_new();
        entry.value_view = mlx.mlx_array_new();
        entry.key_scales_view = mlx.mlx_array_new();
        entry.key_biases_view = mlx.mlx_array_new();
        entry.value_scales_view = mlx.mlx_array_new();
        entry.value_biases_view = mlx.mlx_array_new();
        if (entry.initialized and entry.shared_view and !will_grow) try cowAffineBuffers(s, entry);

        if (will_grow) {
            const needed = entry.offset + new_len;
            const cur_cap = if (entry.initialized and !shared) max_cap else 0;
            const parts = [_]u64{
                rowBytes(B, heads, q_last, .uint32), rowBytes(B, heads, vq_last, .uint32),
                rowBytes(B, heads, sc_last, dt),     rowBytes(B, heads, vsc_last, dt),
            };
            const new_cap: c_int = @intCast(try self.grownCapacity(entry, cur_cap, needed, &parts, s));
            kvCapBufGrows().* += 1;
            const initialized = entry.initialized;
            if (!initialized or bufNeedsGrow(entry.keys, entry.shared_view, entry.ringed, new_cap))
                try growQuantBuf(s, &entry.keys, initialized, entry.ringed, entry.offset, new_cap, B, heads, q_last, .uint32);
            if (!initialized or bufNeedsGrow(entry.values, entry.shared_view, entry.ringed, new_cap))
                try growQuantBuf(s, &entry.values, initialized, entry.ringed, entry.offset, new_cap, B, heads, vq_last, .uint32);
            if (!initialized or bufNeedsGrow(entry.keys_scales, entry.shared_view, entry.ringed, new_cap))
                try growQuantBuf(s, &entry.keys_scales, initialized, entry.ringed, entry.offset, new_cap, B, heads, sc_last, dt);
            if (!initialized or bufNeedsGrow(entry.keys_biases, entry.shared_view, entry.ringed, new_cap))
                try growQuantBuf(s, &entry.keys_biases, initialized, entry.ringed, entry.offset, new_cap, B, heads, sc_last, dt);
            if (!initialized or bufNeedsGrow(entry.values_scales, entry.shared_view, entry.ringed, new_cap))
                try growQuantBuf(s, &entry.values_scales, initialized, entry.ringed, entry.offset, new_cap, B, heads, vsc_last, dt);
            if (!initialized or bufNeedsGrow(entry.values_biases, entry.shared_view, entry.ringed, new_cap))
                try growQuantBuf(s, &entry.values_biases, initialized, entry.ringed, entry.offset, new_cap, B, heads, vsc_last, dt);
            entry.initialized = true;
        }
        entry.shared_view = false;

        const dsts = [6]mlx.mlx_array{
            entry.keys.array,
            entry.keys_scales.array,
            entry.keys_biases.array,
            entry.values.array,
            entry.values_scales.array,
            entry.values_biases.array,
        };
        const exp_last = [6]c_int{ q_last, sc_last, sc_last, vq_last, vsc_last, vsc_last };
        const exp_dt = [6]mlx.mlx_dtype{ .uint32, dt, dt, .uint32, dt, dt };
        const dst_cap = bufferCapacity(entry.keys.array);
        const can_in_place = blk: {
            if (dst_cap > std.math.maxInt(i32) or entry.offset > dst_cap or new_len > dst_cap - entry.offset) break :blk false;
            const cap_c: c_int = @intCast(dst_cap);
            for (dsts, 0..) |d, i| {
                if (!mlx.engine.isOurs(d) or mlx.mlx_array_ndim(d) != 4 or mlx.mlx_array_dtype(d) != exp_dt[i]) break :blk false;
                const sh = mlx.getShape(d);
                if (sh[0] != B or sh[1] != heads or sh[2] != cap_c or sh[3] != exp_last[i]) break :blk false;
            }
            break :blk true;
        };
        if (can_in_place) {
            try kv_quant.appendAffineInPlace(s, new_k, new_v, &dsts, entry.offset, dst_cap, group_size, bits);
        } else {
            var new_kq = try kv_quant.quantizeAffine(s, new_k, group_size, bits);
            defer new_kq.deinit();
            var new_vq = try kv_quant.quantizeAffine(s, new_v, group_size, bits);
            defer new_vq.deinit();
            try writeAtOffset(s, &entry.keys, entry.offset, new_kq.q);
            try writeAtOffset(s, &entry.values, entry.offset, new_vq.q);
            try writeAtOffset(s, &entry.keys_scales, entry.offset, new_kq.scales);
            try writeAtOffset(s, &entry.keys_biases, entry.offset, new_kq.biases);
            try writeAtOffset(s, &entry.values_scales, entry.offset, new_vq.scales);
            try writeAtOffset(s, &entry.values_biases, entry.offset, new_vq.biases);
        }

        entry.offset += new_len;
        if (layer == 0) self.step += new_len;
        const total: c_int = @intCast(entry.offset);
        const view_start: c_int = if (max_seq > 0 and entry.offset > max_seq)
            total - @as(c_int, @intCast(max_seq))
        else
            0;
        try buildSliceView(s, &entry.key_view, entry.keys.array, total, view_start);
        try buildSliceView(s, &entry.value_view, entry.values.array, total, view_start);
        try buildSliceView(s, &entry.key_scales_view, entry.keys_scales.array, total, view_start);
        try buildSliceView(s, &entry.key_biases_view, entry.keys_biases.array, total, view_start);
        try buildSliceView(s, &entry.value_scales_view, entry.values_scales.array, total, view_start);
        try buildSliceView(s, &entry.value_biases_view, entry.values_biases.array, total, view_start);
        const compacted = try self.ringCompact(layer, s);
        return self.finishAffineMode(entry, compacted, s, max_seq, deferred);
    }

    /// `update` for rows the caller already quantized with this cache's scheme.
    pub fn appendQuantized(self: *KVCache, layer: u32, new_kq: kv_quant.QuantizedKV, new_vq: kv_quant.QuantizedKV, s: mlx.mlx_stream, max_seq: u32) !DenseKVView {
        return self.appendQuantizedMode(layer, new_kq, new_vq, s, max_seq, false);
    }

    fn appendQuantizedMode(self: *KVCache, layer: u32, new_kq: kv_quant.QuantizedKV, new_vq: kv_quant.QuantizedKV, s: mlx.mlx_stream, max_seq: u32, deferred: bool) !DenseKVView {
        const entry = &self.entries[layer];
        const compacted = try self.writeAffineChunk(layer, new_kq, new_vq, s, max_seq);
        return self.finishAffineMode(entry, compacted, s, max_seq, deferred);
    }

    fn finishAffineMode(self: *KVCache, entry: *KVCacheEntry, compacted: bool, s: mlx.mlx_stream, max_seq: u32, deferred: bool) !DenseKVView {
        const group_size: u32 = self.config.group_size;
        const bits: u8 = self.config.bits;
        var trip = [6]mlx.mlx_array{ entry.key_view, entry.key_scales_view, entry.key_biases_view, entry.value_view, entry.value_scales_view, entry.value_biases_view };
        if (compacted) trip = try handOffRingViews(entry, s, 6, max_seq);
        errdefer if (compacted) for (trip) |a| {
            _ = mlx.mlx_array_free(a);
        };

        // 8. Dequantize K/V for SDPA. Owner of these dense arrays is the
        //    DenseKVView returned to the caller. The quant triples ride along
        //    as borrows so fused call sites can skip the dense read — mlx is
        //    lazy, so the dequant graph below costs nothing unless SDPA
        //    actually reads `.k`/`.v`; the engine is not, so a reader of the
        //    triples defers the pair (`updatePacked`). (Engagement bug class: the decode
        //    forward calls update(), not denseView() — omitting the triples
        //    here made the packed arms a silent no-op.)
        const kv_cap: c_int = if (compacted) 0 else sharedQuantBufferCap(entry, .affine);
        const triples: DenseKVView.QuantTriples = .{
            .k_q = trip[0],
            .k_scales = trip[1],
            .k_biases = trip[2],
            .v_q = trip[3],
            .v_scales = trip[4],
            .v_biases = trip[5],
            .owns_handles = compacted,
        };
        if (deferred) return .{
            .storage = .{ .deferred_affine = .{ .triples = triples, .dense = null } },
            .kv_cap = kv_cap,
            .scheme = .affine,
            .bits = bits,
            .group_size = group_size,
        };
        const dense_k = try kv_quant.dequantizeAffine(s, trip[0], trip[1], trip[2], group_size, bits);
        errdefer _ = mlx.mlx_array_free(dense_k);
        const dense_v = try kv_quant.dequantizeAffine(s, trip[3], trip[4], trip[5], group_size, bits);
        return .{
            .storage = .{ .deferred_affine = .{
                .triples = triples,
                .dense = .{ .k = dense_k, .v = dense_v },
            } },
            .kv_cap = kv_cap,
            .scheme = .affine,
            .bits = bits,
            .group_size = group_size,
        };
    }

    /// A compaction leaves the entry's views slicing the pre-compaction buffer, which this
    /// forward still reads. Hand them to the forward (the caller frees them) and re-point the
    /// entry at its ring, so only the forward's graph keeps the old buffer alive.
    fn handOffRingViews(entry: *KVCacheEntry, s: mlx.mlx_stream, comptime n: usize, max_seq: u32) ![n]mlx.mlx_array {
        const views = [6]*mlx.mlx_array{ &entry.key_view, &entry.key_scales_view, &entry.key_biases_view, &entry.value_view, &entry.value_scales_view, &entry.value_biases_view };
        const bufs = [6]mlx.mlx_array{ entry.keys.array, entry.keys_scales.array, entry.keys_biases.array, entry.values.array, entry.values_scales.array, entry.values_biases.array };
        const pick = switch (n) {
            2 => [2]usize{ 0, 3 },
            4 => [4]usize{ 0, 1, 3, 4 },
            else => [6]usize{ 0, 1, 2, 3, 4, 5 },
        };
        var out: [n]mlx.mlx_array = undefined;
        for (pick, 0..) |vi, i| {
            out[i] = views[vi].*;
            views[vi].* = mlx.mlx_array_new();
        }
        errdefer for (out) |a| {
            _ = mlx.mlx_array_free(a);
        };
        const total: c_int = @intCast(entry.offset);
        const view_start: c_int = if (max_seq > 0 and entry.offset > max_seq)
            total - @as(c_int, @intCast(max_seq))
        else
            0;
        for (pick) |vi| try buildSliceView(s, views[vi], bufs[vi], total, view_start);
        return out;
    }

    fn writeAffineChunk(
        self: *KVCache,
        layer: u32,
        new_kq: kv_quant.QuantizedKV,
        new_vq: kv_quant.QuantizedKV,
        s: mlx.mlx_stream,
        max_seq: u32,
    ) !bool {
        const entry = &self.entries[layer];

        const q_shape = mlx.getShape(new_kq.q);
        const vq_shape = mlx.getShape(new_vq.q);
        const sc_shape = mlx.getShape(new_kq.scales);
        const vsc_shape = mlx.getShape(new_vq.scales);
        const new_len: usize = @intCast(q_shape[2]);
        const B = q_shape[0];
        const heads = q_shape[1];
        const q_last = q_shape[3];
        const vq_last = vq_shape[3];
        const sc_last = sc_shape[3];
        const vsc_last = vsc_shape[3];

        const will_ring = entry.ringed or (self.swa_ring_window > 0 and max_seq > 0);
        const shared = !will_ring and self.copiesSharedRestore(entry, entry.offset + new_len);
        const min_cap = inPlaceCapacity(entry);
        const max_cap = maxBufferCapacity(entry);
        const will_grow = !entry.initialized or shared or entry.offset + new_len > min_cap or min_cap < max_cap;
        if (mlx.engine.isStream(s) and mlx.engine.arenaActive()) {
            if (will_grow or (entry.initialized and entry.shared_view)) {
                mlx.engine.setRefusal("kv_cache.updateAffine: buffer grow or shared-view CoW refused during an active arena execution");
                return error.FixedBlocksHeld;
            }
            if (try entryHasNonSole(entry, .affine, 6, s)) {
                mlx.engine.setRefusal("kv_cache.updateAffine: buffer is held by another live view during an active arena execution");
                return error.FixedBlocksHeld;
            }
        }
        // A non-zero `max_seq` IS the ring predicate: it says this forward will
        // only ever read the tail of this layer.
        if (will_ring) entry.ringed = true;
        _ = mlx.mlx_array_free(entry.key_view);
        _ = mlx.mlx_array_free(entry.value_view);
        _ = mlx.mlx_array_free(entry.key_scales_view);
        _ = mlx.mlx_array_free(entry.key_biases_view);
        _ = mlx.mlx_array_free(entry.value_scales_view);
        _ = mlx.mlx_array_free(entry.value_biases_view);
        entry.key_view = mlx.mlx_array_new();
        entry.value_view = mlx.mlx_array_new();
        entry.key_scales_view = mlx.mlx_array_new();
        entry.key_biases_view = mlx.mlx_array_new();
        entry.value_scales_view = mlx.mlx_array_new();
        entry.value_biases_view = mlx.mlx_array_new();
        if (entry.initialized and entry.shared_view and !will_grow) try cowAffineBuffers(s, entry);

        // 4. Grow buffers if needed (6 of them, in lockstep on the seq axis).
        if (will_grow) {
            const needed = entry.offset + new_len;
            const cur_cap = if (entry.initialized and !shared) max_cap else 0;
            const ksc_dt = mlx.mlx_array_dtype(new_kq.scales);
            const vsc_dt = mlx.mlx_array_dtype(new_vq.scales);
            const parts = [_]u64{
                rowBytes(B, heads, q_last, .uint32), rowBytes(B, heads, vq_last, .uint32),
                rowBytes(B, heads, sc_last, ksc_dt), rowBytes(B, heads, vsc_last, vsc_dt),
            };
            const new_cap: c_int = @intCast(try self.grownCapacity(entry, cur_cap, needed, &parts, s));
            kvCapBufGrows().* += 1;
            const initialized = entry.initialized;
            if (!initialized or bufNeedsGrow(entry.keys, entry.shared_view, entry.ringed, new_cap))
                try growQuantBuf(s, &entry.keys, initialized, entry.ringed, entry.offset, new_cap, B, heads, q_last, .uint32);
            if (!initialized or bufNeedsGrow(entry.values, entry.shared_view, entry.ringed, new_cap))
                try growQuantBuf(s, &entry.values, initialized, entry.ringed, entry.offset, new_cap, B, heads, vq_last, .uint32);
            // Quantizer scales retain the activation dtype through allocation and growth.
            if (!initialized or bufNeedsGrow(entry.keys_scales, entry.shared_view, entry.ringed, new_cap))
                try growQuantBuf(s, &entry.keys_scales, initialized, entry.ringed, entry.offset, new_cap, B, heads, sc_last, ksc_dt);
            if (!initialized or bufNeedsGrow(entry.keys_biases, entry.shared_view, entry.ringed, new_cap))
                try growQuantBuf(s, &entry.keys_biases, initialized, entry.ringed, entry.offset, new_cap, B, heads, sc_last, ksc_dt);
            if (!initialized or bufNeedsGrow(entry.values_scales, entry.shared_view, entry.ringed, new_cap))
                try growQuantBuf(s, &entry.values_scales, initialized, entry.ringed, entry.offset, new_cap, B, heads, vsc_last, vsc_dt);
            if (!initialized or bufNeedsGrow(entry.values_biases, entry.shared_view, entry.ringed, new_cap))
                try growQuantBuf(s, &entry.values_biases, initialized, entry.ringed, entry.offset, new_cap, B, heads, vsc_last, vsc_dt);
            entry.initialized = true;
        }
        entry.shared_view = false;

        // 5. slice_update each buffer at offset.
        try writeAtOffset(s, &entry.keys, entry.offset, new_kq.q);
        try writeAtOffset(s, &entry.values, entry.offset, new_vq.q);
        try writeAtOffset(s, &entry.keys_scales, entry.offset, new_kq.scales);
        try writeAtOffset(s, &entry.keys_biases, entry.offset, new_kq.biases);
        try writeAtOffset(s, &entry.values_scales, entry.offset, new_vq.scales);
        try writeAtOffset(s, &entry.values_biases, entry.offset, new_vq.biases);

        // 6. Update offset / step.
        entry.offset += new_len;
        if (layer == 0) self.step += new_len;

        // 7. Build views for all 6 buffers.
        const total: c_int = @intCast(entry.offset);
        // `max_seq` is the TAIL SPAN this forward needs, not the raw window:
        // the caller sizes it with `slidingTailSpan` so a block-wide verify
        // gets `window + q_len - 1` and decode still gets `window`. 0 = keep
        // the whole cache. Honored at EVERY width — the old `new_len == 1`
        // gate is what silently made every spec verify read the full cache on
        // sliding layers.
        const view_start: c_int = if (max_seq > 0 and entry.offset > max_seq)
            total - @as(c_int, @intCast(max_seq))
        else
            0;
        try buildSliceView(s, &entry.key_view, entry.keys.array, total, view_start);
        try buildSliceView(s, &entry.value_view, entry.values.array, total, view_start);
        try buildSliceView(s, &entry.key_scales_view, entry.keys_scales.array, total, view_start);
        try buildSliceView(s, &entry.key_biases_view, entry.keys_biases.array, total, view_start);
        try buildSliceView(s, &entry.value_scales_view, entry.values_scales.array, total, view_start);
        try buildSliceView(s, &entry.value_biases_view, entry.values_biases.array, total, view_start);
        return self.ringCompact(layer, s);
    }

    /// Does a shared restore's first append copy its rows into a buffer sized for THIS request? Yes
    /// when the donor's buffer is longer than the request reserves (or its rows, unreserved): the
    /// admission bills the copy at that, never at the donor's capacity. A ringed layer keeps its
    /// ring; a donated checkout owns its buffers (`adoptRestored`) and appends in place.
    fn copiesSharedRestore(self: *const KVCache, entry: *const KVCacheEntry, needed: usize) bool {
        if (!entry.initialized or !entry.shared_view or entry.ringed) return false;
        return maxBufferCapacity(entry) > @max(self.reserve_tokens, needed);
    }

    /// The restored buffers are this cache's alone now (a donated checkout): append in place.
    pub fn adoptRestored(self: *KVCache) void {
        for (self.entries) |*e| e.shared_view = false;
    }

    /// True while any layer still holds refcount-shared handles restored from a hot-cache snapshot.
    pub fn hasSharedView(self: *const KVCache) bool {
        for (self.entries) |e| {
            if (e.initialized and e.shared_view) return true;
        }
        return false;
    }

    /// Drop any remaining refcount-shared restored layer handles before `Slot.deinit` so an ended
    /// slot cannot pin a hot-cache snapshot while awaiting cleanup.
    pub fn releaseSharedViews(self: *KVCache) void {
        for (self.entries) |*e| {
            if (!e.initialized or !e.shared_view) continue;
            freeKVEntry(e);
            e.* = newEmptyKVEntry();
        }
    }

    fn cowAffineBuffers(s: mlx.mlx_stream, entry: *KVCacheEntry) !void {
        const bufs = [_]*mlx_pages.InPlace{
            &entry.keys,
            &entry.values,
            &entry.keys_scales,
            &entry.keys_biases,
            &entry.values_scales,
            &entry.values_biases,
        };
        for (bufs) |buf| {
            // A copy of the whole buffer keeps its bytes, so its record stands.
            const owned = try materializedOwnedCopy(s, buf.array);
            _ = mlx.mlx_array_free(buf.array);
            buf.* = buf.replaced(owned);
        }
    }

    fn updateDense(self: *KVCache, layer: u32, new_k: mlx.mlx_array, new_v: mlx.mlx_array, s: mlx.mlx_stream, max_seq: u32) !DenseKVView {
        const entry = &self.entries[layer];

        // 1. Get shape info from new_k: [B, heads, new_len, head_dim]. The V
        //    head dim is read off new_v, NOT new_k: an MLA arch scores over
        //    nope+rope (192) but stores values at v_head_dim (128), and MLX's
        //    SDPA serves exactly that pair with a fused vector kernel. Every
        //    buffer below is sized from its own operand; the two are identical
        //    on every symmetric arch, so this is a strict generalization.
        const new_shape = mlx.getShape(new_k);
        const new_len: usize = @intCast(new_shape[2]);
        const v_head_dim = mlx.getShape(new_v)[3];

        const will_ring = entry.ringed or (self.swa_ring_window > 0 and max_seq > 0);
        const shared = !will_ring and self.copiesSharedRestore(entry, entry.offset + new_len);
        const min_cap = inPlaceCapacity(entry);
        const max_cap = maxBufferCapacity(entry);
        const will_grow = !entry.initialized or shared or entry.offset + new_len > min_cap or min_cap < max_cap;
        if (mlx.engine.isStream(s) and mlx.engine.arenaActive()) {
            if (will_grow or (entry.initialized and entry.shared_view)) {
                mlx.engine.setRefusal("kv_cache.updateDense: buffer grow or shared-view CoW refused during an active arena execution");
                return error.FixedBlocksHeld;
            }
            if (try entryHasNonSole(entry, .off, 2, s)) {
                mlx.engine.setRefusal("kv_cache.updateDense: buffer is held by another live view during an active arena execution");
                return error.FixedBlocksHeld;
            }
        }
        // A non-zero `max_seq` IS the ring predicate: it says this forward will
        // only ever read the tail of this layer.
        if (will_ring) entry.ringed = true;

        // 2. Free stale views — drops refcount on buffer → enables buffer donation.
        //    Reset the handles at once: a failing op below must not leave freed
        //    handles for `freeKVEntry` to free again.
        _ = mlx.mlx_array_free(entry.key_view);
        _ = mlx.mlx_array_free(entry.value_view);
        entry.key_view = mlx.mlx_array_new();
        entry.value_view = mlx.mlx_array_new();
        if (entry.initialized and entry.shared_view and !will_grow) {
            const k_owned = try materializedOwnedCopy(s, entry.keys.array);
            _ = mlx.mlx_array_free(entry.keys.array);
            entry.keys = entry.keys.replaced(k_owned);
            const v_owned = try materializedOwnedCopy(s, entry.values.array);
            _ = mlx.mlx_array_free(entry.values.array);
            entry.values = entry.values.replaced(v_owned);
        }

        // 3. Grow buffer if needed
        if (will_grow) {
            const B = new_shape[0];
            const heads = new_shape[1];
            const head_dim = new_shape[3];
            const k_dtype = mlx.mlx_array_dtype(new_k);
            const v_dtype = mlx.mlx_array_dtype(new_v);
            const needed = entry.offset + new_len;
            const cur_cap = if (entry.initialized and !shared) max_cap else 0;
            const parts = [_]u64{ rowBytes(B, heads, head_dim, k_dtype), rowBytes(B, heads, v_head_dim, v_dtype) };
            const new_cap: c_int = @intCast(try self.grownCapacity(entry, cur_cap, needed, &parts, s));
            kvCapBufGrows().* += 1;
            const initialized = entry.initialized;
            if (!initialized or bufNeedsGrow(entry.keys, entry.shared_view, entry.ringed, new_cap))
                try growQuantBuf(s, &entry.keys, initialized, entry.ringed, entry.offset, new_cap, B, heads, head_dim, k_dtype);
            if (!initialized or bufNeedsGrow(entry.values, entry.shared_view, entry.ringed, new_cap))
                try growQuantBuf(s, &entry.values, initialized, entry.ringed, entry.offset, new_cap, B, heads, v_head_dim, v_dtype);
            entry.initialized = true;
        }
        entry.shared_view = false;

        // 4. slice_update — write new_k/new_v into buffer at offset
        try writeAtOffset(s, &entry.keys, entry.offset, new_k);
        try writeAtOffset(s, &entry.values, entry.offset, new_v);

        // 5. Update offset and absolute step
        entry.offset += new_len;
        if (layer == 0) self.step += new_len;

        // 6. Create views for attention.
        //    Skip slicing when the view covers the entire buffer — just reference it directly.
        //    This saves 2 C API calls per layer per token (84 calls/token for 42-layer models).
        const total: c_int = @intCast(entry.offset);
        // `max_seq` is the TAIL SPAN this forward needs, not the raw window:
        // the caller sizes it with `slidingTailSpan` so a block-wide verify
        // gets `window + q_len - 1` and decode still gets `window`. 0 = keep
        // the whole cache. Honored at EVERY width — the old `new_len == 1`
        // gate is what silently made every spec verify read the full cache on
        // sliding layers.
        const view_start: c_int = if (max_seq > 0 and entry.offset > max_seq)
            total - @as(c_int, @intCast(max_seq))
        else
            0;

        // buildSliceView takes the whole-buffer shortcut itself (mlx-lm's
        // optimization: no slice when the view covers the buffer) and reads
        // each buffer's own last dim, so K and V may differ in width.
        try buildSliceView(s, &entry.key_view, entry.keys.array, total, view_start);
        try buildSliceView(s, &entry.value_view, entry.values.array, total, view_start);
        if (try self.ringCompact(layer, s)) {
            const kv = try handOffRingViews(entry, s, 2, max_seq);
            return DenseKVView.ownedDense(kv[0], kv[1]);
        }

        return DenseKVView.borrowed(entry.key_view, entry.value_view);
    }

    /// Read-side accessor: return a dense `[B,H,T,D]` K/V pair for the layer.
    /// In dense mode this aliases `key_view`/`value_view` (no-op deinit).
    /// In quant mode this dequantizes on the fly from the cache's stored
    /// triples (the returned arrays are owned and freed by `deinit`).
    /// SDPA call sites use this so they don't have to know the scheme.
    pub fn denseView(self: *KVCache, layer: u32, s: mlx.mlx_stream) !DenseKVView {
        return self.denseViewMode(layer, s, false);
    }

    /// `denseView` for a reader of the quant triples: the dense pair is built when it asks (`DenseKVView.dense`).
    pub fn denseViewPacked(self: *KVCache, layer: u32, s: mlx.mlx_stream) !DenseKVView {
        return self.denseViewMode(layer, s, true);
    }

    fn denseViewMode(self: *KVCache, layer: u32, s: mlx.mlx_stream, deferred: bool) !DenseKVView {
        const entry = &self.entries[layer];
        switch (self.config.scheme) {
            .off => return DenseKVView.borrowed(entry.key_view, entry.value_view),
            .sym_i8 => {
                if (!entry.initialized) {
                    return DenseKVView.borrowed(entry.key_view, entry.value_view);
                }
                const dt = entry.dense_dtype;
                const triples: DenseKVView.QuantTriples = .{
                    .k_q = entry.key_view,
                    .k_scales = entry.key_scales_view,
                    .v_q = entry.value_view,
                    .v_scales = entry.value_scales_view,
                };
                if (deferred) return .{
                    .storage = .{ .deferred_affine = .{ .triples = triples, .dense = null } },
                    .kv_cap = sharedQuantBufferCap(entry, .sym_i8),
                    .scheme = .sym_i8,
                    .bits = 8,
                    .group_size = self.config.group_size,
                    .dense_dtype = dt,
                };
                const dense_k = try kv_quant.dequantizeSymI8(s, entry.key_view, entry.key_scales_view, self.config.group_size, dt);
                errdefer _ = mlx.mlx_array_free(dense_k);
                const dense_v = try kv_quant.dequantizeSymI8(s, entry.value_view, entry.value_scales_view, self.config.group_size, dt);
                return .{
                    .storage = .{ .deferred_affine = .{
                        .triples = triples,
                        .dense = .{ .k = dense_k, .v = dense_v },
                    } },
                    .kv_cap = sharedQuantBufferCap(entry, .sym_i8),
                    .scheme = .sym_i8,
                    .bits = 8,
                    .group_size = self.config.group_size,
                    .dense_dtype = dt,
                };
            },
            .affine => {
                if (!entry.initialized) {
                    return DenseKVView.borrowed(entry.key_view, entry.value_view);
                }
                const triples: DenseKVView.QuantTriples = .{
                    .k_q = entry.key_view,
                    .k_scales = entry.key_scales_view,
                    .k_biases = entry.key_biases_view,
                    .v_q = entry.value_view,
                    .v_scales = entry.value_scales_view,
                    .v_biases = entry.value_biases_view,
                };
                if (deferred) return .{
                    .storage = .{ .deferred_affine = .{ .triples = triples, .dense = null } },
                    .kv_cap = sharedQuantBufferCap(entry, .affine),
                    .scheme = .affine,
                    .bits = self.config.bits,
                    .group_size = self.config.group_size,
                };
                const dense_k = try kv_quant.dequantizeAffine(s, entry.key_view, entry.key_scales_view, entry.key_biases_view, self.config.group_size, self.config.bits);
                errdefer _ = mlx.mlx_array_free(dense_k);
                const dense_v = try kv_quant.dequantizeAffine(s, entry.value_view, entry.value_scales_view, entry.value_biases_view, self.config.group_size, self.config.bits);
                return .{
                    .storage = .{ .deferred_affine = .{
                        .triples = triples,
                        .dense = .{ .k = dense_k, .v = dense_v },
                    } },
                    .kv_cap = sharedQuantBufferCap(entry, .affine),
                    .scheme = .affine,
                    .bits = self.config.bits,
                    .group_size = self.config.group_size,
                };
            },
        }
    }

    pub fn bufferCapacity(arr: mlx.mlx_array) usize {
        const shape = mlx.getShape(arr);
        if (shape.len < 3) return 0;
        return @intCast(shape[2]);
    }

    /// Buffer capacity along axis 2 shared identically by all quant buffers of `entry`
    /// (4 for `sym_i8`, 6 for `affine`; 0 when ringed, incomplete, or mismatched).
    fn sharedQuantBufferCap(entry: *const KVCacheEntry, scheme: kv_quant.Scheme) c_int {
        if (entry.ringed) return 0;
        const all = entryActiveBufs(entry, scheme);
        const n: usize = switch (scheme) {
            .off => 2,
            .sym_i8 => 4,
            .affine => 6,
        };
        if (all[0].array.ctx == null) return 0;
        const cap0 = bufferCapacity(all[0].array);
        if (cap0 == 0) return 0;
        for (all[1..n]) |b| {
            if (b.array.ctx == null or bufferCapacity(b.array) != cap0) return 0;
        }
        return @intCast(cap0);
    }

    /// Rows an entry takes in place: the minimum capacity across all present buffers (so a partial grow
    /// fault on values/scales/biases never masquerades as full capacity), capped at `entry.offset` when
    /// any non-ringed MLX buffer sits off the page grid (`trimmedCopy`).
    pub fn inPlaceCapacity(entry: *const KVCacheEntry) usize {
        if (entry.keys.array.ctx == null or entry.values.array.ctx == null) return 0;
        var cap = @min(bufferCapacity(entry.keys.array), bufferCapacity(entry.values.array));
        var off_grid = entry.keys.offGrid() or entry.values.offGrid();
        for ([_]mlx_pages.InPlace{ entry.keys_scales, entry.keys_biases, entry.values_scales, entry.values_biases }) |buf| {
            if (buf.array.ctx == null) continue;
            cap = @min(cap, bufferCapacity(buf.array));
            if (buf.offGrid()) off_grid = true;
        }
        if (!entry.ringed and off_grid) return @min(cap, entry.offset);
        return cap;
    }

    fn maxBufferCapacity(entry: *const KVCacheEntry) usize {
        var cap: usize = 0;
        for ([_]mlx_pages.InPlace{ entry.keys, entry.values, entry.keys_scales, entry.keys_biases, entry.values_scales, entry.values_biases }) |buf| {
            if (buf.array.ctx == null) continue;
            cap = @max(cap, bufferCapacity(buf.array));
        }
        return cap;
    }

    fn bufNeedsGrow(buf: mlx_pages.InPlace, shared_view: bool, ring: bool, new_cap: c_int) bool {
        if (buf.array.ctx == null) return true;
        if (shared_view) return true;
        if (!ring and buf.offGrid()) return true;
        return bufferCapacity(buf.array) != @as(usize, @intCast(new_cap));
    }

    /// Pure half of `residentCapacityTokens`: the minimum capacity across the entries that
    /// hold one, 0 when none does. An uninitialized entry is skipped, never a veto: on a
    /// hybrid trunk only the attention layers ever call `update` (12 of 48 on qwen4_exp).
    pub const CapacityFold = struct {
        cap: usize = std.math.maxInt(usize),
        seen: usize = 0,

        /// `null` = this layer holds no buffer (a linear layer, or a cold cache).
        pub fn add(self: *CapacityFold, entry_cap: ?usize) void {
            const v = entry_cap orelse return;
            self.seen += 1;
            self.cap = @min(self.cap, v);
        }

        pub fn result(self: CapacityFold) usize {
            return if (self.seen == 0) 0 else self.cap;
        }
    };

    /// Tokens of capacity every caching layer's buffer already holds: the warm bill's one
    /// gate. Restored rows are free only while the buffer is reused in place; past this
    /// capacity a grow allocates a whole new buffer beside the old one. The MINIMUM across
    /// layers, since the credit must be provable for every buffer the prefill writes.
    pub fn residentCapacityTokens(self: *const KVCache) usize {
        var fold = CapacityFold{};
        for (self.entries) |*e| fold.add(if (e.initialized and !e.ringed) inPlaceCapacity(e) else null);
        return fold.result();
    }

    /// The room the KV buffers give a chunk that starts `kv_len` rows in: the rows they hold past those stored (the
    /// fewest across the layers, `residentCapacityTokens`) and what the request asks of their growth. The history's
    /// rows are the arch's own to read (`state_free`).
    pub fn roomAt(self: *const KVCache, kv_len: u64) Room {
        var room: Room = .{ .kv_free = @as(u64, self.residentCapacityTokens()) -| kv_len };
        if (self.hold()) |h| room.hold = h;
        return room;
    }

    /// Buffer-grow / slice-update / view-build, parameterized over the
    /// buffer's last dim and dtype: six calls per `updateAffine` (3 buffers ×
    /// K and V) and two per `updateDense`. Every caller passes the width of
    /// the operand it is writing, which is what lets K and V differ.
    /// `ring`: a ring's fixed rows, which take no page grid (`pagedCapacity`).
    pub fn growQuantBuf(s: mlx.mlx_stream, buf: *mlx_pages.InPlace, initialized: bool, ring: bool, offset: usize, new_cap: c_int, B: c_int, heads: c_int, last_dim: c_int, dtype: mlx.mlx_dtype) !void {
        const buf_shape = [_]c_int{ B, heads, new_cap, last_dim };
        // A cold prefill's first chunk grows each layer to the whole reservation inside its forward.
        const new_buf = if (initialized and offset > 0) blk: {
            const su_start = [_]c_int{ 0, 0, 0, 0 };
            const su_stop = [_]c_int{ B, heads, @intCast(offset), last_dim };
            const su_strides = [_]c_int{ 1, 1, 1, 1 };
            var old_data = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(old_data);
            try mlx.check(mlx.mlx_slice(&old_data, buf.array, &su_start, 4, &su_stop, 4, &su_strides, 4, s));
            break :blk try mlx_pages.grownBuffer(old_data, &buf_shape, 2, dtype, ring, s);
        } else if (ring) try mlx_pages.ringBuffer(&buf_shape, dtype, s) else try mlx_pages.inPlaceBuffer(&buf_shape, dtype, s);
        buf.deinit();
        buf.* = new_buf;
    }

    /// Replace `buf` with a fresh `cap`-row buffer holding rows `[drop, offset)`
    /// at its front. A real copy, not a slice: the point is to release the
    /// buffer the dropped rows live in.
    fn ringTailBuf(s: mlx.mlx_stream, buf: *mlx_pages.InPlace, drop: usize, offset: usize, cap: usize) !void {
        const sh = mlx.getShape(buf.array);
        if (sh.len < 4) return;
        const keep: c_int = @intCast(offset - drop);
        const buf_shape = [_]c_int{ sh[0], sh[1], @intCast(cap), sh[3] };
        var fresh = try mlx_pages.ringBuffer(&buf_shape, mlx.mlx_array_dtype(buf.array), s);
        errdefer fresh.deinit();
        const strides = [_]c_int{ 1, 1, 1, 1 };
        const tail_start = [_]c_int{ 0, 0, @intCast(drop), 0 };
        const tail_stop = [_]c_int{ sh[0], sh[1], @intCast(offset), sh[3] };
        var tail = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(tail);
        try mlx.check(mlx.mlx_slice(&tail, buf.array, &tail_start, 4, &tail_stop, 4, &strides, 4, s));
        const head_start = [_]c_int{ 0, 0, 0, 0 };
        const head_stop = [_]c_int{ sh[0], sh[1], keep, sh[3] };
        var updated = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(updated);
        const next = try fresh.write(&updated, tail, &head_start, &head_stop, s);
        fresh.deinit();
        buf.deinit();
        buf.* = next;
    }

    /// Drop the rows below the retained window once a ringed entry passes its
    /// cap. Runs AFTER this forward's view is built: the view slices the
    /// pre-compaction buffer and holds it alive, so the rows it reads are never
    /// the rows this drops.
    fn ringCompact(self: *KVCache, layer: u32, s: mlx.mlx_stream) !bool {
        const entry = &self.entries[layer];
        if (self.swa_ring_window == 0 or !entry.ringed) return false;
        if (self.ring_marks.len > 0) self.captureRingMarks(layer, s);
        if (entry.offset <= ringCap(self.swa_ring_window)) return false;
        const keep = ringKeep(self.swa_ring_window);
        const drop = entry.offset - keep;
        const cap = ringCap(self.swa_ring_window);
        try ringTailBuf(s, &entry.keys, drop, entry.offset, cap);
        try ringTailBuf(s, &entry.values, drop, entry.offset, cap);
        if (self.config.scheme != .off) {
            try ringTailBuf(s, &entry.keys_scales, drop, entry.offset, cap);
            try ringTailBuf(s, &entry.values_scales, drop, entry.offset, cap);
            if (self.config.hasBiases()) {
                try ringTailBuf(s, &entry.keys_biases, drop, entry.offset, cap);
                try ringTailBuf(s, &entry.values_biases, drop, entry.offset, cap);
            }
        }
        entry.base += drop;
        entry.offset = keep;
        // Nothing in this forward's output reads the ring, so left lazy it would hold the
        // pre-compaction buffer until the next forward. Evaluated now, it lets go of it.
        const n_bufs = self.config.bufferCount();
        const bufs = if (self.config.scheme == .sym_i8)
            [6]mlx.mlx_array{ entry.keys.array, entry.values.array, entry.keys_scales.array, entry.values_scales.array, entry.keys_biases.array, entry.values_biases.array }
        else
            [6]mlx.mlx_array{ entry.keys.array, entry.values.array, entry.keys_scales.array, entry.keys_biases.array, entry.values_scales.array, entry.values_biases.array };
        const vec = mlx.mlx_vector_array_new_data(&bufs, n_bufs);
        defer _ = mlx.mlx_vector_array_free(vec);
        try mlx.check(mlx.mlx_async_eval(vec));
        return true;
    }

    /// The capacity a grow takes for THIS entry (`heldRows`): on MLX on its page grid for buffers of `parts` bytes a
    /// row, so every write lands in place; the engine of our own appends in place at any size. A ringed entry holds a
    /// window, not a context: it keeps its fixed rows, floored at the ring cap so a cold decode does not grow twice.
    fn grownCapacity(self: *const KVCache, entry: *const KVCacheEntry, cur_cap: usize, needed: usize, parts: []const u64, s: mlx.mlx_stream) error{KvCacheUnbound}!usize {
        if (entry.ringed) return @max(nextCapacity(cur_cap, needed), ringCap(self.swa_ring_window));
        const asked = self.hold() orelse return error.KvCacheUnbound;
        // The request goal already includes growth slack. Preserve larger owned planes on a partial retry.
        if (self.request_bound and mlx.engine.isStream(s) and needed <= asked.reserve)
            return @intCast(asked.fixedRows(@max(needed, cur_cap)));
        return @intCast(heldRows(cur_cap, needed, asked, if (mlx.engine.isStream(s)) &.{} else parts));
    }

    /// One cache row's bytes in a `[B, heads, rows, last]` buffer of `dtype`.
    /// Widens each factor to `u64` before multiplying so `B * heads * last` cannot overflow `c_int`.
    pub fn rowBytes(B: c_int, heads: c_int, last: c_int, dtype: mlx.mlx_dtype) u64 {
        return @as(u64, @intCast(B)) * @as(u64, @intCast(heads)) * @as(u64, @intCast(last)) * @import("tensor/core.zig").itemSize(dtype);
    }

    /// One cache row's bytes in each of an entry's buffers.
    fn entryRowBytes(entry: *const KVCacheEntry, scheme: kv_quant.Scheme, n: usize) [6]u64 {
        const bufs = entryActiveBufs(entry, scheme);
        var parts: [6]u64 = @splat(0);
        for (bufs[0..n], parts[0..n]) |buf, *part| {
            const sh = mlx.getShape(buf.array);
            part.* = rowBytes(sh[0], sh[1], sh[3], mlx.mlx_array_dtype(buf.array));
        }
        return parts;
    }

    pub fn writeAtOffset(s: mlx.mlx_stream, buf: *mlx_pages.InPlace, offset: usize, new_chunk: mlx.mlx_array) !void {
        if (mlx.engine.isStream(s) and mlx.engine.arenaActive()) {
            if (buf.array.ctx == null or !mlx.engine.isOurs(buf.array) or !(try mlx.engine.sole(buf.array))) {
                mlx.engine.setRefusal("kv_cache.writeAtOffset: buffer is missing or held by another live view during an active arena execution");
                return error.FixedBlocksHeld;
            }
        }
        const new_shape = mlx.getShape(new_chunk);
        const new_len: c_int = new_shape[2];
        const buf_shape = mlx.getShape(buf.array);
        const off: c_int = @intCast(offset);
        const off_end: c_int = off + new_len;
        const su_start = [_]c_int{ 0, 0, off, 0 };
        const su_stop = [_]c_int{ buf_shape[0], buf_shape[1], off_end, buf_shape[3] };
        const next = blk: {
            var updated = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(updated);
            break :blk try buf.write(&updated, new_chunk, &su_start, &su_stop, s);
        };
        _ = mlx.mlx_array_free(buf.array);
        buf.* = next;
        try buf.landed(s);
    }

    fn buildSliceView(s: mlx.mlx_stream, view: *mlx.mlx_array, buf: mlx.mlx_array, total: c_int, view_start: c_int) !void {
        const buf_cap = bufferCapacity(buf);
        if (view_start == 0 and @as(usize, @intCast(total)) == buf_cap) {
            try mlx.check(mlx.mlx_array_set(view, buf));
        } else {
            const cur_shape = mlx.getShape(buf);
            const v_start = [_]c_int{ 0, 0, view_start, 0 };
            const v_stop = [_]c_int{ cur_shape[0], cur_shape[1], total, cur_shape[3] };
            const v_strides = [_]c_int{ 1, 1, 1, 1 };
            try mlx.check(mlx.mlx_slice(view, buf, &v_start, 4, &v_stop, 4, &v_strides, 4, s));
        }
    }

    pub fn seqLen(self: *const KVCache, layer: u32) usize {
        const entry = &self.entries[layer];
        if (!entry.initialized) return 0;
        return entry.offset;
    }

    pub fn appendEvalArrays(self: *const KVCache, vec: mlx.mlx_vector_array) void {
        const quant = self.config.scheme != .off;
        const has_biases = self.config.hasBiases();
        for (self.entries) |*entry| {
            if (!entry.initialized) continue;
            _ = mlx.mlx_vector_array_append_value(vec, entry.keys.array);
            _ = mlx.mlx_vector_array_append_value(vec, entry.values.array);
            if (quant) {
                _ = mlx.mlx_vector_array_append_value(vec, entry.keys_scales.array);
                _ = mlx.mlx_vector_array_append_value(vec, entry.values_scales.array);
                if (has_biases) {
                    _ = mlx.mlx_vector_array_append_value(vec, entry.keys_biases.array);
                    _ = mlx.mlx_vector_array_append_value(vec, entry.values_biases.array);
                }
            }
        }
    }

    /// Evaluate all KV cache entries to materialize them on GPU.
    /// Called after prefill to ensure the cache is in optimal memory layout for decode.
    pub fn evalState(self: *KVCache) !void {
        // Collect all initialized entries into a vector and batch-eval them.
        // This matches mlx_lm's `mx.eval([c.state for c in cache])` pattern.
        const vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(vec);
        self.appendEvalArrays(vec);
        if (mlx.mlx_vector_array_size(vec) > 0) {
            try mlx.check(mlx.mlx_eval(vec));
        }
    }

    /// The sequence length of the attention state this cache holds. `step` is maintained by
    /// `update` on layer 0 only: the absolute position on an attention-first trunk, a
    /// permanent zero on a linear-layer-0 trunk (GDN, Mamba2, gated-conv, KDA), where the
    /// first initialized entry's `offset` is the KV length. Attention-first trunks keep `step`.
    pub fn kvLenForBatching(self: *const KVCache) usize {
        if (self.entries.len > 0 and self.entries[0].initialized) return self.step;
        for (self.entries) |*e| {
            if (e.initialized) return e.base + e.offset;
        }
        return self.step;
    }

    /// Can every ringed entry still show the window a query at `len` reads?
    /// `base` rows are gone for good, so the answer is a property of what the
    /// ring kept, not of the request.
    fn ringServesClamp(self: *const KVCache, len: usize) !void {
        for (self.entries) |*entry| {
            if (!ringEntryServes(entry, self.swa_ring_window, len)) return error.SlidingRingRewindPastWindow;
        }
    }

    /// Truncate the KV cache to keep only the first `len` tokens on the sequence axis.
    pub fn truncate(self: *KVCache, len: usize, s: mlx.mlx_stream) !void {
        var stored: usize = 0;
        var has_initialized = false;
        for (self.entries) |e| if (e.initialized) {
            has_initialized = true;
            stored = @max(stored, e.base + e.offset);
        };
        const clamped = @min(len, if (has_initialized) stored else self.step);
        // A ringed layer holds a window, not a prefix: a clamp below the rows it
        // kept cannot be served. Decide BEFORE mutating anything — a half-clamped
        // cache is a state no caller can hand back.
        if (clamped > 0) try self.ringServesClamp(clamped);
        self.step = clamped;
        for (self.entries) |*entry| {
            if (!entry.initialized) continue;
            const local: usize = clamped -| entry.base;
            if (local >= entry.offset) continue;

            // Free stale views (all 6: dense + 4 quant scale/bias views)
            _ = mlx.mlx_array_free(entry.key_view);
            _ = mlx.mlx_array_free(entry.value_view);
            entry.key_view = mlx.mlx_array_new();
            entry.value_view = mlx.mlx_array_new();
            if (self.config.scheme != .off) {
                _ = mlx.mlx_array_free(entry.key_scales_view);
                _ = mlx.mlx_array_free(entry.key_biases_view);
                _ = mlx.mlx_array_free(entry.value_scales_view);
                _ = mlx.mlx_array_free(entry.value_biases_view);
                entry.key_scales_view = mlx.mlx_array_new();
                entry.key_biases_view = mlx.mlx_array_new();
                entry.value_scales_view = mlx.mlx_array_new();
                entry.value_biases_view = mlx.mlx_array_new();
            }

            if (local == 0) {
                entry.keys.deinit();
                entry.values.deinit();
                if (self.config.scheme != .off) {
                    entry.keys_scales.deinit();
                    entry.keys_biases.deinit();
                    entry.values_scales.deinit();
                    entry.values_biases.deinit();
                }
                entry.initialized = false;
                entry.shared_view = false;
                entry.offset = 0;
                entry.base = 0;
                continue;
            }

            // Just update offset — the buffer still holds data but views will
            // only expose [0:local]. No need to shrink the pre-allocated buffer.
            entry.offset = local;

            // Recreate views for the truncated range. Each buffer is sliced
            // against its OWN shape — an MLA cache's V is narrower than its K.
            const shape = mlx.getShape(entry.keys.array);
            if (shape.len < 4) continue;
            const seq_end: c_int = @intCast(local);
            const v_start = [_]c_int{ 0, 0, 0, 0 };
            const v_stop = [_]c_int{ shape[0], shape[1], seq_end, shape[3] };
            const v_strides = [_]c_int{ 1, 1, 1, 1 };
            try mlx.check(mlx.mlx_slice(&entry.key_view, entry.keys.array, &v_start, 4, &v_stop, 4, &v_strides, 4, s));
            const val_shape = mlx.getShape(entry.values.array);
            const val_stop = [_]c_int{ val_shape[0], val_shape[1], seq_end, val_shape[3] };
            try mlx.check(mlx.mlx_slice(&entry.value_view, entry.values.array, &v_start, 4, &val_stop, 4, &v_strides, 4, s));
            if (self.config.scheme != .off) {
                // K and V scale/bias groups are as wide as their OWN payload —
                // an MLA cache's V is narrower than its K, so the value views
                // cannot be sliced against the key scales' shape.
                const sc_shape = mlx.getShape(entry.keys_scales.array);
                const sv_stop = [_]c_int{ sc_shape[0], sc_shape[1], seq_end, sc_shape[3] };
                try mlx.check(mlx.mlx_slice(&entry.key_scales_view, entry.keys_scales.array, &v_start, 4, &sv_stop, 4, &v_strides, 4, s));
                const vsc_shape = mlx.getShape(entry.values_scales.array);
                const vsv_stop = [_]c_int{ vsc_shape[0], vsc_shape[1], seq_end, vsc_shape[3] };
                try mlx.check(mlx.mlx_slice(&entry.value_scales_view, entry.values_scales.array, &v_start, 4, &vsv_stop, 4, &v_strides, 4, s));
                if (self.config.hasBiases()) {
                    try mlx.check(mlx.mlx_slice(&entry.key_biases_view, entry.keys_biases.array, &v_start, 4, &sv_stop, 4, &v_strides, 4, s));
                    try mlx.check(mlx.mlx_slice(&entry.value_biases_view, entry.values_biases.array, &v_start, 4, &vsv_stop, 4, &v_strides, 4, s));
                }
            }
        }
    }
};

/// Snapshot of a `KVCache` at a point in time. Owns its array handles (which
/// share buffers with the source via refcount) and frees them in `deinit`.
/// Created by `KVCache.snapshot()` and consumed by `KVCache.restore()`.
pub const KVCacheSnapshot = struct {
    entries: []KVCacheEntry,
    step: usize,
    allocator: std.mem.Allocator,
    config: KVQuantConfig,
    /// The ring window the source cache held, so a trim can ask whether the
    /// rows it would keep still cover a query at the trimmed length.
    swa_ring_window: u32 = 0,

    pub fn deinit(self: *KVCacheSnapshot) void {
        for (self.entries) |*e| {
            freeKVEntry(e);
        }
        self.allocator.free(self.entries);
    }

    /// A second snapshot holding the same buffers by refcount (no data copy).
    pub fn share(self: *const KVCacheSnapshot) !KVCacheSnapshot {
        const view: KVCache = .{ .entries = self.entries, .step = self.step, .allocator = self.allocator, .config = self.config, .swa_ring_window = self.swa_ring_window };
        return view.snapshot();
    }

    /// Could a cache restored from this snapshot clamp to `len` (`KVCache.truncate`)?
    pub fn ringServes(self: *const KVCacheSnapshot, len: usize) bool {
        for (self.entries) |*e| {
            if (!ringEntryServes(e, self.swa_ring_window, len)) return false;
        }
        return true;
    }

    /// Give up every array handle this snapshot holds, leaving it empty but deinit-able. The
    /// second half of restore by move: `KVCache.restore` binds through `mlx_array_set`, so the
    /// snapshot's second reference made `is_donatable()` fail and the first `writeAtOffset`
    /// privatised the whole prefix (5.13 GB / ~110 ms at 393k, 45% of the warm TTFT). Called
    /// only from `donateCheckout`, right before the slot's first write, so a request refused
    /// before then still hands back an intact entry.
    pub fn releaseHandles(self: *KVCacheSnapshot) void {
        for (self.entries) |*e| {
            freeKVEntry(e);
            e.* = newEmptyKVEntry();
        }
        self.step = 0;
    }

    /// Issue #330: a materialized copy of the first `len` tokens (sequence
    /// axis 2). `KVCache.truncate` is offset-only — the views shrink but a
    /// refcount-shared snapshot keeps the full buffer alive and
    /// `snapshotBytes` keeps billing its capacity — so a byte-budget trim
    /// must be a real slice + copy into fresh buffers. Each array is sliced
    /// against its OWN shape (affine scales/biases are [B,H,T,D/gs]; the
    /// packed codes [B,H,T,D*bits/32] — all carry T at axis 2).
    /// `ring_cp` (`KVCache.ringCheckpoint`) supplies the ringed layers' rows below the ring.
    pub fn trimmedCopy(self: *const KVCacheSnapshot, len: usize, ring_cp: ?*const KVCacheSnapshot, s: mlx.mlx_stream) !KVCacheSnapshot {
        const owned_wide = if (mlx.engine.isStream(s)) mlx.engine.widePhase() else null;
        defer if (owned_wide) |w| w.end();
        if (ring_cp) |cp| {
            std.debug.assert(cp.entries.len == self.entries.len);
            if (cp.step < len) return error.SlidingRingRewindPastWindow;
        }
        const out = try self.allocator.alloc(KVCacheEntry, self.entries.len);
        var built: usize = 0;
        errdefer {
            for (out[0..built]) |*e| freeKVEntry(e);
            self.allocator.free(out);
        }
        for (self.entries, 0..) |own, i| {
            const src = if (ring_cp != null and own.ringed and ring_cp.?.entries[i].initialized) ring_cp.?.entries[i] else own;
            out[i] = newEmptyKVEntry();
            built = i + 1;
            out[i].initialized = src.initialized;
            out[i].base = src.base;
            out[i].ringed = src.ringed;
            out[i].dense_dtype = src.dense_dtype;
            out[i].offset = @min(src.offset, len -| src.base);
            // A ringed entry keeps a window, so a trim below what it retained
            // has nothing to hand the restore. Declining is the contract: the
            // caller retries at a shorter candidate or keeps the resident one.
            if (src.ringed and src.initialized and
                out[i].offset < @min(len, @as(usize, self.swa_ring_window)))
                return error.SlidingRingRewindPastWindow;
            out[i].dense_dtype = src.dense_dtype;
            if (src.initialized) {
                const keep = out[i].offset;
                const grid: mlx_pages.Grid = if (src.ringed) .ring else .paged;
                out[i].keys = mlx_pages.InPlace.adopt(try trimRowsOwned(src.keys.array, keep, s), grid);
                out[i].values = mlx_pages.InPlace.adopt(try trimRowsOwned(src.values.array, keep, s), grid);
                if (self.config.scheme != .off) {
                    out[i].keys_scales = mlx_pages.InPlace.adopt(try trimRowsOwned(src.keys_scales.array, keep, s), grid);
                    out[i].values_scales = mlx_pages.InPlace.adopt(try trimRowsOwned(src.values_scales.array, keep, s), grid);
                    if (self.config.hasBiases()) {
                        out[i].keys_biases = mlx_pages.InPlace.adopt(try trimRowsOwned(src.keys_biases.array, keep, s), grid);
                        out[i].values_biases = mlx_pages.InPlace.adopt(try trimRowsOwned(src.values_biases.array, keep, s), grid);
                    }
                }
            }
        }
        // One batched eval, like `captureSsmCheckpoint`: without it the lazy
        // copy nodes pin the parent buffers — the capacity the trim exists
        // to release.
        {
            const vec = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(vec);
            var count: usize = 0;
            for (out) |*e| {
                inline for (.{ e.keys.array, e.values.array, e.keys_scales.array, e.keys_biases.array, e.values_scales.array, e.values_biases.array }) |arr| {
                    if (arr.ctx != null) {
                        _ = mlx.mlx_vector_array_append_value(vec, arr);
                        count += 1;
                    }
                }
            }
            if (count > 0) try mlx.check(mlx.mlx_eval(vec));
        }
        return .{ .entries = out, .step = @min(self.step, len), .allocator = self.allocator, .config = self.config, .swa_ring_window = self.swa_ring_window };
    }
};

/// Slice `[0:rows]` on axis 2 and force a real copy (see
/// `materializedOwnedCopy` for why a plain slice keeps the parent alive).
fn trimRowsOwned(x: mlx.mlx_array, rows: usize, s: mlx.mlx_stream) !mlx.mlx_array {
    return rowsOwned(x, 0, rows, s);
}

/// An owned copy of sequence rows `[from, to)` (axis 2).
fn rowsOwned(x: mlx.mlx_array, from: usize, to: usize, s: mlx.mlx_stream) !mlx.mlx_array {
    const sh = mlx.mlx_array_shape(x);
    var sliced = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sliced);
    const start = [_]c_int{ 0, 0, @intCast(from), 0 };
    const stop = [_]c_int{ sh[0], sh[1], @intCast(to), sh[3] };
    const strides = [_]c_int{ 1, 1, 1, 1 };
    try mlx.check(mlx.mlx_slice(&sliced, x, &start, 4, &stop, 4, &strides, 4, s));
    return materializedOwnedCopy(s, sliced);
}
