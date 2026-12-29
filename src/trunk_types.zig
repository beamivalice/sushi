//! Zero-behavior trunk ABI handles, forward-context data layouts, and leaf re-exports
//! (`TrunkOpaque`, `ForwardCtx`, `CaptureLayers`, `PrefilledRow`, `KVCache`, `KVQuantConfig`,
//! `SSMCacheEntry`, `SSMCheckpoint`, `Hold`, `Room`).
//!
//! Breaks `arch/vtable.zig -> trunk.zig -> expert_stream.zig` while keeping concrete
//! `kv_cache` / `ssm_cache` / `ForwardCtx` value layouts directly available to callers.
const std = @import("std");
const mlx = @import("tensor.zig");
const kv_cache = @import("kv_cache.zig");
const kv_quant_config = @import("kv_quant_config.zig");
const ssm_cache = @import("ssm_cache.zig");
const handles = @import("arch/handles.zig");
const prefix_aux = @import("arch/prefix_aux_types.zig");
const expert_geometry = @import("expert_geometry.zig");
const imatrix_types = @import("imatrix_types.zig");

/// Type-erased handle to `trunk.Trunk` across vtable and unit boundaries.
pub const TrunkOpaque = handles.TrunkOpaque;

pub const ShapeKey = struct {
    dims: [8]c_int = @splat(0),
    len: u8 = 0,
    pub fn from(sh: []const c_int) ShapeKey {
        var key = ShapeKey{};
        for (sh, 0..) |d, i| key.dims[i] = d;
        key.len = @intCast(sh.len);
        return key;
    }
};

pub const MoeRouting = struct {
    inds: mlx.mlx_array,
    norm_scores: mlx.mlx_array,
    gate_logit: mlx.mlx_array = .{ .ctx = null },
};

/// Type-erased carrier returned by `StateVTable.init_state` (same layout as `arch/host.ExpertStreamParts`).
pub const ExpertStreamPartsOpaque = struct {
    engine: *expert_geometry.EngineOpaque,
    imatrix: ?*imatrix_types.CollectorOpaque,
};

pub const DenseKVView = kv_cache.DenseKVView;
pub const KVCache = kv_cache.KVCache;
pub const Hold = kv_cache.Hold;
pub const Room = kv_cache.Room;
pub const KVCacheEntry = kv_cache.KVCacheEntry;
pub const KVCacheSnapshot = kv_cache.KVCacheSnapshot;
pub const KvPrefixView = kv_cache.KvPrefixView;
pub const MAX_BATCH_ROWS = kv_cache.MAX_BATCH_ROWS;
pub const SLIDING_TRIM_UNBOUNDED = kv_cache.SLIDING_TRIM_UNBOUNDED;
pub const KVQuantConfig = kv_quant_config.KVQuantConfig;

pub const SSMCacheEntry = ssm_cache.SSMCacheEntry;
pub const SSMCacheEntrySnapshot = ssm_cache.SSMCacheEntrySnapshot;
pub const SSMCheckpoint = ssm_cache.SSMCheckpoint;
pub const SSM_RESIDENT_MAX = ssm_cache.SSM_RESIDENT_MAX;
pub const SsmMergeKind = ssm_cache.SsmMergeKind;
pub const ThinPolicy = ssm_cache.ThinPolicy;
pub const PersistentSsmGroup = ssm_cache.PersistentSsmGroup;

pub const QsaHeadMark = prefix_aux.QsaHeadMark;
pub const QsaHeadMarkSet = prefix_aux.QsaHeadMarkSet;
pub const QSA_MAX_COMPRESS_RATIO = prefix_aux.QSA_MAX_COMPRESS_RATIO;
pub const QSA_RING_ROWS = prefix_aux.QSA_RING_ROWS;

/// Where a hybrid restore puts its recurrent state: the slot's SSM entries, or the state an arch owns.
pub const Recurrent = @import("arch/prefix_vtable.zig").Recurrent;

/// Layer-output capture request: intermediate layer OUTPUTS, `hidden_states[i+1]`
/// semantics (the residual stream AFTER layer `ids[k]` completes, before the
/// next layer's input norm).
pub const CaptureLayers = struct {
    /// Trunk layer indices to capture, ascending.
    ids: []const u32,
    /// Filled per forward: `out[k]` = h after layer `ids[k]`, ALL positions
    /// `[B, L, H]`, refcount-shared with the live graph.
    out: []mlx.mlx_array,
    /// The residual entering the first layer (`hidden_states[0]`), same
    /// ownership as `out`. Honored by `forwardMoeWith` only.
    input: ?*mlx.mlx_array = null,
    /// qwen4_exp: average the layer output over this many hyper-connection
    /// streams, giving `[B, L, H]` taps (0 = the raw `[B, L, hc*H]` stream).
    hc_mean: u32 = 0,
};

pub const ForwardCtx = struct {
    cache: *KVCache,
    moe_seq_offset: *usize,
    ssm_entries: ?[]SSMCacheEntry,
    ssm_member_gen: u64 = 0,
    /// The arch's own per-forward context (`arch/handles.CtxBox`): a field per enabled arch.
    arch_ctx: handles.CtxBox = .{},
    capture_hidden: ?*mlx.mlx_array,
    capture_hidden_all: ?*mlx.mlx_array = null,
    capture_layers: ?*CaptureLayers = null,
    capture_ssm_seq: bool = false,
    vision_embeddings: ?mlx.mlx_array,
    vision_splice_offset: usize = 0,
    ahead_ids: []const i32 = &.{},
    ahead_ids_warmed: bool = false,
    beside_decode: bool = false,
    ahead_min_rows: usize = 0,
    prefill_rest: usize = 0,
    holds_point: bool = false,
    skip_lm_head: bool = false,
    argmax_only: bool = false,
    allow_suppress: bool = true,
    lazy_logits: bool = false,
    want_logprobs: bool = false,
    batch_slots: ?[]const *ForwardCtx = null,
    batch_rope_offsets: ?mlx.mlx_array = null,
    lazy_ids: bool = false,
    enable_thinking: ?bool = null,
    prefilled: ?*PrefilledRow = null,
    /// What a macro prefill keeps per sub-batch (`RuntimeTraits.macro_prefill_captures`); null keeps nothing.
    macro_capture: ?*MacroCapture = null,
};

/// Per sub-batch output of one macro prefill, in order.
pub const MacroCapture = struct {
    allocator: std.mem.Allocator,
    /// Pre-mixer hidden of every sub-batch, for a draft head's prompt history.
    want_hidden: bool,
    hidden: std.ArrayList(mlx.mlx_array) = .empty,
    /// Restore points at each interior sub-batch end on this absolute grid; 0 takes none.
    point_grid: usize,
    /// Absolute position of the group's first row.
    base: usize,
    /// True when the caller immediately persists `points` via an SSD write-through hook (which releases
    /// zero-copy row views before the next forward); false means RAM-only, so restore-point models must
    /// release row views immediately to keep growable row stores sole under D97 arenas.
    to_ssd: bool = false,
    points: std.ArrayList(ssm_cache.SSMCheckpoint) = .empty,

    pub fn clearHidden(self: *MacroCapture) void {
        for (self.hidden.items) |a| _ = mlx.mlx_array_free(a);
        self.hidden.clearRetainingCapacity();
    }

    pub fn deinit(self: *MacroCapture) void {
        self.clearHidden();
        self.hidden.deinit(self.allocator);
        for (self.points.items) |*p| p.deinit(self.allocator);
        self.points.deinit(self.allocator);
    }
};

/// One prompt's spans inside a packed prefill group, after the joint forwards ran.
pub const PrefilledRow = struct {
    pub const Span = struct {
        len: usize = 0,
        logits: mlx.mlx_array = .{ .ctx = null },
        last: mlx.mlx_array = .{ .ctx = null },
        all: mlx.mlx_array = .{ .ctx = null },

        pub fn deinit(span: *Span) void {
            inline for (.{ &span.logits, &span.last, &span.all }) |a| {
                if (a.ctx != null) _ = mlx.mlx_array_free(a.*);
                a.* = .{ .ctx = null };
            }
            span.* = .{};
        }
    };

    spans: [2]Span = .{ .{}, .{} },
    n_spans: usize = 0,
    next: usize = 0,

    pub fn take(row: *PrefilledRow, ctx: *ForwardCtx, seq: usize) !mlx.mlx_array {
        if (row.next >= row.n_spans) return error.PrefilledSpanMismatch;
        const span = &row.spans[row.next];
        if (seq != span.len) return error.PrefilledSpanMismatch;
        row.next += 1;
        if (row.next == row.n_spans) ctx.prefilled = null;
        if (ctx.capture_hidden) |target| {
            if (span.last.ctx == null) return error.PrefilledSpanMismatch;
            try mlx.check(mlx.mlx_array_set(target, span.last));
        }
        if (ctx.capture_hidden_all) |target| {
            if (span.all.ctx == null) return error.PrefilledSpanMismatch;
            try mlx.check(mlx.mlx_array_set(target, span.all));
        }
        if (span.last.ctx != null) {
            _ = mlx.mlx_array_free(span.last);
            span.last = .{ .ctx = null };
        }
        if (span.all.ctx != null) {
            _ = mlx.mlx_array_free(span.all);
            span.all = .{ .ctx = null };
        }
        const out = if (span.logits.ctx != null) blk: {
            const lg = span.logits;
            span.logits = .{ .ctx = null };
            break :blk lg;
        } else if (ctx.skip_lm_head)
            mlx.mlx_array_new()
        else
            return error.PrefilledSpanMismatch;
        return out;
    }

    pub fn deinit(row: *PrefilledRow) void {
        for (&row.spans) |*span| span.deinit();
        row.* = .{};
    }
};
