//! What a Flash-Next model owns beyond the trunk: the n-gram hash and table, the final hyper-connection mixer, the MTP
//! head, the QSA scratch, the GDN constants and the persistent SSM group. It lives in `Trunk.arch_state.qwen4`
//! (`arch/arch_state.zig`), loaded after the trunk's own weights and freed before them.
//!
//! Acyclic Tier-0b leaf: imports only `qwen4_common.zig`, `qwen4_exp.zig`, `qwen4_loop_rt.zig`, and
//! `qwen4_offload.zig` inside `src/qwen4/` — never any forward, QSA, MTP, GDN, HC, or plan module.
const std = @import("std");
const mlx = @import("../tensor.zig");
const log = @import("../log.zig");
const mrope_mod = @import("../mrope.zig");
const layer_weights = @import("../layer_weights.zig");
const linear_mod = @import("../linear.zig");
const kv_quant = @import("../kv_quant.zig");
const mtp_mod = @import("../mtp.zig");
const prefix_aux_types = @import("../arch/prefix_aux_types.zig");
const core = @import("../tensor/core.zig");
const plan = @import("../tensor/plan/plan_api.zig");
const plan_host = @import("../tensor/plan/plan_host.zig");
const fixed_ring = plan_host.fixed_ring;
const sushi_trellis = @import("sushi_trellis");
const trunk = @import("../trunk.zig");
const arch_state = @import("../arch/handle.zig");
const unit_call = @import("../unit_call.zig");
const qwen4_mod = @import("qwen4_exp.zig");
const qwen4_common = @import("qwen4_common.zig");
const qwen4_loop_rt = @import("qwen4_loop_rt.zig");
const qwen4_offload = @import("qwen4_offload.zig");
const model = @import("../model.zig");

const Trunk = trunk.Trunk;
const ForwardCtx = trunk.ForwardCtx;
const Linear = linear_mod.Linear;
const HcWeights = trunk.HcWeights;
const KVCache = trunk.KVCache;
const KVQuantConfig = kv_quant.KVQuantConfig;
const MAX_BATCH_ROWS = trunk.MAX_BATCH_ROWS;
const MoeLayerWeights = trunk.MoeLayerWeights;
const SSMCacheEntry = trunk.SSMCacheEntry;
const QsaHeadMarkSet = prefix_aux_types.QsaHeadMarkSet;
const FUSED256_MIN_Q_LEN = trunk.FUSED256_MIN_Q_LEN;
const Arr = mlx.mlx_array;

// ── Shared QSA / MTP / Plans leaf data structures ──

pub const GDN_MAX_SEQ: c_int = 9;
pub const GdnGeometry = struct { hk: c_int, hv: c_int, dk: c_int, dv: c_int };
pub const QSA_ATTN_PACKED_MAX_S: c_int = 40;
pub const QSA_DENSE_REBUILD_MAX_KV: c_int = 65_536;
pub const QSA_GATHER_MIN_KV_DEFAULT: c_int = 8192;
pub const QSA_GATHER_MIN_KV_NAX: c_int = 2052;

/// Maximum speculative verify width for a Qwen4 config (`mtp.MAX_DEPTH + 1`).
pub fn maxSpecVerifyRowsFor(_: *const model.ModelConfig) usize {
    return @intCast(mtp_mod.MAX_DEPTH + 1);
}

pub fn offloadDeferTokens(cfg: *const model.ModelConfig, is_mtp: bool) usize {
    if (std.c.getenv("SUSHI_KV_OFFLOAD_BENCH_HYDRATE_TOKENS")) |raw| {
        const s = std.mem.sliceTo(raw, 0);
        if (s.len > 0 and !std.mem.eql(u8, s, "0")) return 256;
    }
    const budget: usize = cfg.indexer_budget;
    if (budget == 0) return 256;
    const margin: usize = if (is_mtp) 64 else 128;
    return budget -| margin;
}

pub const Qwen4MtpOut = struct {
    logits: mlx.mlx_array,
    stream: mlx.mlx_array,
    mixed: mlx.mlx_array = .{ .ctx = null },
};

pub const Qwen4MtpProject = enum {
    /// Every row's logits + the full `[B,S,hc*H]` stream (fixture oracles).
    all_rows,
    /// The LAST row only: `h` is sliced BEFORE the mixer, so `logits` is
    /// `[B,1,V]` and `stream` is that one row.
    last_row,
    /// No logits at all (history append): mixer + lm_head are skipped and
    /// `logits` comes back null; `stream` is the full `[B,S,hc*H]`.
    none,
    /// The LAST row's mixer output in `mixed`, and NO lm_head: the draft
    /// rerank path shortlists through its own coarse head, so the 248320-
    /// wide projection — 675 MB, the single biggest read in a draft step —
    /// never runs. `logits` comes back null; `stream` is the last row.
    mixed_last_row,
};

pub const Qwen4MtpBatchRow = struct {
    st: *Qwen4MtpState,
    stream: mlx.mlx_array,
    token_ids: mlx.mlx_array,
    pos_offset: c_int,
    mrope_ctx: ?mrope_mod.PositionContext = null,
};

/// Which arm served one qwen4_exp full-attention call.
pub const QsaArm = enum(u2) { mask = 0, decode_gather = 1, verify_gather = 2, prefill_gather = 3 };

/// Query-width bucket: decode (1), verify (2 .. FUSED256_MIN_Q_LEN-1),
/// prefill (>= FUSED256_MIN_Q_LEN).
pub fn qsaWidthBucket(seq_len: c_int) u2 {
    if (seq_len <= 1) return 0;
    if (seq_len < FUSED256_MIN_Q_LEN) return 1;
    return 2;
}

/// Per-request tally of which arm served each full-attention call.
pub const QsaArmCounts = struct {
    mask: u32 = 0,
    decode: u32 = 0,
    verify: u32 = 0,
    prefill: u32 = 0,

    pub fn note(self: *QsaArmCounts, arm: QsaArm) void {
        switch (arm) {
            .mask => self.mask +|= 1,
            .decode_gather => self.decode +|= 1,
            .verify_gather => self.verify +|= 1,
            .prefill_gather => self.prefill +|= 1,
        }
    }
    /// A gather served the call: which gather is the query WIDTH's business.
    pub fn noteGather(self: *QsaArmCounts, seq_len: c_int) void {
        self.note(switch (qsaWidthBucket(seq_len)) {
            0 => .decode_gather,
            1 => .verify_gather,
            else => .prefill_gather,
        });
    }
    pub fn total(self: QsaArmCounts) u32 {
        return self.mask +| self.decode +| self.verify +| self.prefill;
    }
    pub fn take(self: *QsaArmCounts) ?QsaArmCounts {
        const c = self.*;
        self.reset();
        if (c.total() == 0) return null;
        return c;
    }
    pub fn majority(self: QsaArmCounts) ?QsaArm {
        if (self.total() == 0) return null;
        var best: QsaArm = .mask;
        var best_n: u32 = self.mask;
        if (self.decode >= best_n) {
            best = .decode_gather;
            best_n = self.decode;
        }
        if (self.verify >= best_n) {
            best = .verify_gather;
            best_n = self.verify;
        }
        if (self.prefill >= best_n) {
            best = .prefill_gather;
            best_n = self.prefill;
        }
        return best;
    }
    pub fn reset(self: *QsaArmCounts) void {
        self.* = .{};
    }
};

/// Free and null a live entry's whole QSA state: the history, its capacity buffer and the pooled bank move together.
pub fn ssmFreeQsaState(e: *SSMCacheEntry) void {
    if (e.aux_state.ctx != null) _ = mlx.mlx_array_free(e.aux_state);
    if (e.qsa_pooled.ctx != null) _ = mlx.mlx_array_free(e.qsa_pooled);
    e.aux_ext.freeState();
    e.aux_state = .{ .ctx = null };
    e.qsa_hist_rows = 0;
    e.qsa_pooled = .{ .ctx = null };
}

/// QSA pooled-block cos/sin, cached on `State.qsa_pooled_rope` and reused across layers and
/// forwards while the key holds.
pub const QsaPooledRope = struct {
    base: c_int = 0,
    step: c_int = 0,
    n: c_int = 0,
    dtype: mlx.mlx_dtype = .float32,
    mrope: bool = false,
    mrope_pos: ?[]const i32 = null,
    mrope_total: usize = 0,
    mrope_delta: i32 = 0,
    mrope_base: usize = 0,
    cos: mlx.mlx_array = .{ .ctx = null },
    sin: mlx.mlx_array = .{ .ctx = null },
    /// Rebuild counter.
    builds: usize = 0,
    stale: std.atomic.Value(bool) = .init(false),

    pub fn deinit(self: *QsaPooledRope) void {
        if (self.cos.ctx != null) _ = mlx.mlx_array_free(self.cos);
        if (self.sin.ctx != null) _ = mlx.mlx_array_free(self.sin);
        self.cos = .{ .ctx = null };
        self.sin = .{ .ctx = null };
        self.mrope_pos = null;
        self.stale.store(false, .monotonic);
    }
};

/// The nb-keyed constants of the QSA block selection, built once per (nb, ratio) instead of
/// once per full-attention layer. A key mismatch rebuilds.
pub const QsaBlockConsts = struct {
    nb: c_int = 0,
    ratio: c_int = 0,
    /// int32 `[1, nb]`: the last cache position of each complete block.
    blk_end2: mlx.mlx_array = .{ .ctx = null },
    /// f32 `[nb]`: `b * 1e-7`, the index-descending bias reproducing torch.topk's lower-index-wins.
    tie_bias: mlx.mlx_array = .{ .ctx = null },
    /// Rebuild counter.
    builds: usize = 0,

    pub fn deinit(self: *QsaBlockConsts) void {
        if (self.blk_end2.ctx != null) _ = mlx.mlx_array_free(self.blk_end2);
        if (self.tie_bias.ctx != null) _ = mlx.mlx_array_free(self.tie_bias);
        self.blk_end2 = .{ .ctx = null };
        self.tie_bias = .{ .ctx = null };
        self.nb = 0;
        self.ratio = 0;
    }

    pub const Temp = struct {
        blk_end2: mlx.mlx_array,
        tie_bias: mlx.mlx_array,
        owned: bool,

        pub fn deinit(t: Temp) void {
            if (!t.owned) return;
            if (t.blk_end2.ctx != null) _ = mlx.mlx_array_free(t.blk_end2);
            if (t.tie_bias.ctx != null) _ = mlx.mlx_array_free(t.tie_bias);
        }
    };

    /// Returns `{ blk_end2, tie_bias }` cached when `transient == false`, or freshly built
    /// temporary arrays that `Temp.deinit` frees inside the current scope when `transient == true`.
    pub fn acquire(self: *QsaBlockConsts, s: mlx.mlx_stream, nb: c_int, ratio: c_int, transient: bool) !Temp {
        if (!transient) {
            try self.ensure(s, nb, ratio);
            return .{ .blk_end2 = self.blk_end2, .tie_bias = self.tie_bias, .owned = false };
        }
        var blk_end = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(blk_end);
        try mlx.check(mlx.mlx_arange(&blk_end, @floatFromInt(ratio - 1), @floatFromInt(nb * ratio), @floatFromInt(ratio), .int32, s));
        var blk_end2 = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(blk_end2);
        try mlx.check(mlx.mlx_reshape(&blk_end2, blk_end, &[_]c_int{ 1, nb }, 2, s));
        var blk_idx_f = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(blk_idx_f);
        try mlx.check(mlx.mlx_arange(&blk_idx_f, 0, @floatFromInt(nb), 1.0, .float32, s));
        const tie_eps = try mlx.newFloat(1e-7);
        defer _ = mlx.mlx_array_free(tie_eps);
        var tie_bias = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(tie_bias);
        try mlx.check(mlx.mlx_multiply(&tie_bias, blk_idx_f, tie_eps, s));
        return .{ .blk_end2 = blk_end2, .tie_bias = tie_bias, .owned = true };
    }

    /// After this returns, `blk_end2`/`tie_bias` are borrowed handles valid until the next `ensure` with a different key.
    pub fn ensure(self: *QsaBlockConsts, s: mlx.mlx_stream, nb: c_int, ratio: c_int) !void {
        if (self.blk_end2.ctx != null and self.nb == nb and self.ratio == ratio) return;
        self.deinit();
        errdefer self.deinit();
        var blk_end = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(blk_end);
        try mlx.check(mlx.mlx_arange(&blk_end, @floatFromInt(ratio - 1), @floatFromInt(nb * ratio), @floatFromInt(ratio), .int32, s));
        self.blk_end2 = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_reshape(&self.blk_end2, blk_end, &[_]c_int{ 1, nb }, 2, s));
        var blk_idx_f = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(blk_idx_f);
        try mlx.check(mlx.mlx_arange(&blk_idx_f, 0, @floatFromInt(nb), 1.0, .float32, s));
        const tie_eps = try mlx.newFloat(1e-7);
        defer _ = mlx.mlx_array_free(tie_eps);
        self.tie_bias = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_multiply(&self.tie_bias, blk_idx_f, tie_eps, s));
        self.nb = nb;
        self.ratio = ratio;
        self.builds += 1;
    }
};

/// qwen4_exp MTP head (vLLM #53896 / SGLang #36497 `residual_linear_shared`).
pub const Qwen4Mtp = struct {
    layer: MoeLayerWeights,
    pre_norm_emb: mlx.mlx_array,
    pre_norm_hidden: mlx.mlx_array,
    fc_emb: Linear,
    fc_hid: Linear,
    mixer: HcWeights,
    owned: []mlx.mlx_array,
    cache: KVCache,
    entry: SSMCacheEntry,
    seq_offset: usize = 0,
    qsa_marks: QsaHeadMarkSet = .{},
    pos_base: c_int = 0,
    ev_seed_accept: ?[mtp_mod.MAX_DEPTH]f32 = null,
    ev_seed_m_lo: u32 = 1,
    rerank: ?mtp_mod.RerankCoarse = null,
    rerank_logged: bool = false,
    rerank_tried: bool = false,

    /// `allocator` is the one `loadQwen4Mtp` took; the layer's weights are the trunk's `Weights`.
    pub fn deinit(self: *Qwen4Mtp, allocator: std.mem.Allocator) void {
        for (self.owned) |a| _ = mlx.mlx_array_free(a);
        allocator.free(self.owned);
        self.cache.deinit();
        trunk.ssm_cache.ssmFreeFixed(&self.entry);
        _ = mlx.mlx_array_free(self.entry.conv_state);
        _ = mlx.mlx_array_free(self.entry.ssm_state);
        ssmFreeQsaState(&self.entry);
        self.qsa_marks.deinit();
        if (self.rerank) |*rc| rc.deinit();
    }
};

/// The head's PER-REQUEST half.
pub const Qwen4MtpState = struct {
    cache: KVCache,
    entry: SSMCacheEntry,
    seq_offset: usize = 0,
    qsa_marks: QsaHeadMarkSet = .{},
    pos_base: c_int = -1,

    pub const Meta = struct {
        stash_len: usize,
        origin: c_int,
        cache_step: usize,
    };

    pub fn meta(self: *const Qwen4MtpState) Meta {
        return .{
            .stash_len = self.seq_offset,
            .origin = self.pos_base,
            .cache_step = self.cache.step,
        };
    }

    pub fn restoreMeta(self: *Qwen4MtpState, m: Meta) void {
        self.seq_offset = m.stash_len;
        self.pos_base = m.origin;
        self.cache.step = m.cache_step;
    }

    pub fn deinit(self: *Qwen4MtpState) void {
        self.cache.deinit();
        trunk.ssm_cache.ssmFreeFixed(&self.entry);
        ssmFreeQsaState(&self.entry);
        self.qsa_marks.deinit();
    }
};

/// Maximum concurrent request slots in MTP/verify-only fixed rings when decoupling them from the
/// 64-row joined decode/verify ceiling; explicit `max_concurrent > 16` still scales per-slot rings to match.
pub const max_mtp_joined_slots: usize = 16;

pub const ids_slots = 16;
pub const verify_logits_slots = MAX_BATCH_ROWS + 2;
pub const hidden_slots = 2 * MAX_BATCH_ROWS + 4;
pub const hidden_all_slots = MAX_BATCH_ROWS + max_mtp_joined_slots + 4;
pub const capture_layers_slots = 8;
pub const mtp_stream_slots = 4;
pub const draft_tok_slots = 128;
pub const shortlist_slots = 128;
pub const glue_i32_slots = 128;
pub const glue_i64_slots = 128;
pub const glue_u32_slots = 128;
pub const glue_f32_small_slots = 128;
pub const glue_f32_vocab_slots = 96;
pub const glue_f32_verify_slots = MAX_BATCH_ROWS + 4;
pub const glue_bf16_small_slots = 128;
pub const glue_bf16_slots = MAX_BATCH_ROWS + 4;

const arena_host = plan_host.arena_host;
pub const ArenaHost = arena_host.ArenaHost;
pub const BorrowMode = arena_host.BorrowMode;
pub const SampleState = plan_host.sample_arena.State;

pub const Plans = struct {
    gpa: std.mem.Allocator,
    alignment: u64 = plan.region.default_alignment,
    guard: u64 = plan.region.test_guard,
    reach: usize,
    joined: usize = 0,
    kv: KVQuantConfig = KVQuantConfig.dense,
    has_mtp: bool = false,
    ids_cap: c_int = 8192,
    logits_rows: c_int = 1,
    wide_rows_cap: c_int = 0,
    narrow: plan.region.Need = .{},
    encode: plan.region.Need = .{},
    region: plan.region.Need = .{},
    region_rows: usize = 0,
    wide_cache: plan.probe.WideCache = .empty,
    sample: SampleState = .{},
    host: ArenaHost = .{},
    glue_guard: ArenaHost.NarrowGuard = .{},
    envelope_key: ?[32]u8 = null,
    envelope_dirty: bool = false,

    // Persistent fixed output & glue owners keeping all live values outside the scratch arena.
    wide_final_fixed: ?Arr = null,
    final_span_logits_fixed: ?Arr = null,
    decode_logits_fixed: [MAX_BATCH_ROWS + 4]?Arr = @splat(null),
    decode_logits_turn: usize = 0,
    verify_logits_fixed: [verify_logits_slots]?Arr = @splat(null),
    verify_logits_turn: usize = 0,
    hidden_fixed: [hidden_slots]?Arr = @splat(null),
    hidden_turn: usize = 0,
    hidden_all_fixed: [hidden_all_slots]?Arr = @splat(null),
    hidden_all_turn: usize = 0,
    wide_hidden_all_fixed: [2]?Arr = @splat(null),
    wide_hidden_all_turn: u1 = 0,
    capture_layers_fixed: [capture_layers_slots]?Arr = @splat(null),
    capture_layers_turn: usize = 0,
    stream_fixed: [4]?Arr = @splat(null),
    stream_turn: usize = 0,
    verify_joined_fixed: [2]?Arr = @splat(null),
    verify_joined_turn: u1 = 0,
    ids_fixed: [ids_slots]?Arr = @splat(null),
    ids_turn: usize = 0,

    mtp_logits_fixed: [MAX_BATCH_ROWS][2]?Arr = @splat(@splat(null)),
    mtp_logits_turn: [MAX_BATCH_ROWS]u1 = @splat(0),
    mtp_stream_fixed: [MAX_BATCH_ROWS][mtp_stream_slots]?Arr = @splat(@splat(null)),
    mtp_stream_turn: [MAX_BATCH_ROWS]usize = @splat(0),
    mtp_mixed_fixed: [MAX_BATCH_ROWS][4]?Arr = @splat(@splat(null)),
    mtp_mixed_turn: [MAX_BATCH_ROWS]usize = @splat(0),

    draft_tok_fixed: [draft_tok_slots]?Arr = @splat(null),
    draft_tok_turn: usize = 0,
    shortlist_idx_fixed: [shortlist_slots]?Arr = @splat(null),
    shortlist_lp_fixed: [shortlist_slots]?Arr = @splat(null),
    shortlist_turn: usize = 0,

    glue_i32: [glue_i32_slots]?Arr = @splat(null),
    glue_i32_turn: usize = 0,
    glue_i64: [glue_i64_slots]?Arr = @splat(null),
    glue_i64_turn: usize = 0,
    glue_u32: [glue_u32_slots]?Arr = @splat(null),
    glue_u32_turn: usize = 0,
    glue_f32_small: [glue_f32_small_slots]?Arr = @splat(null),
    glue_f32_small_turn: usize = 0,
    glue_f32_vocab: [glue_f32_vocab_slots]?Arr = @splat(null),
    glue_f32_vocab_turn: usize = 0,
    glue_f32_verify: [glue_f32_verify_slots]?Arr = @splat(null),
    glue_f32_verify_turn: usize = 0,
    glue_bf16_small: [glue_bf16_small_slots]?Arr = @splat(null),
    glue_bf16_small_turn: usize = 0,
    glue_bf16: [glue_bf16_slots]?Arr = @splat(null),
    glue_bf16_turn: usize = 0,

    pub fn deinit(p: *Plans) void {
        p.host.deinit();
        p.freeFixedBlocks();
        p.sample.deinit();
        p.wide_cache.deinit(p.gpa);
    }

    pub fn freeFixedBlocks(p: *Plans) void {
        fixed_ring.freeOne(&p.wide_final_fixed);
        fixed_ring.freeOne(&p.final_span_logits_fixed);
        fixed_ring.freeSlice(&p.decode_logits_fixed);
        fixed_ring.freeSlice(&p.verify_logits_fixed);
        fixed_ring.freeSlice(&p.hidden_fixed);
        fixed_ring.freeSlice(&p.hidden_all_fixed);
        fixed_ring.freeSlice(&p.wide_hidden_all_fixed);
        fixed_ring.freeSlice(&p.capture_layers_fixed);
        fixed_ring.freeSlice(&p.stream_fixed);
        fixed_ring.freeSlice(&p.verify_joined_fixed);
        fixed_ring.freeSlice(&p.ids_fixed);
        for (&p.mtp_logits_fixed) |*row| fixed_ring.freeSlice(row);
        for (&p.mtp_stream_fixed) |*row| fixed_ring.freeSlice(row);
        for (&p.mtp_mixed_fixed) |*row| fixed_ring.freeSlice(row);
        fixed_ring.freeSlice(&p.draft_tok_fixed);
        fixed_ring.freeSlice(&p.shortlist_idx_fixed);
        fixed_ring.freeSlice(&p.shortlist_lp_fixed);
        fixed_ring.freeSlice(&p.glue_i32);
        fixed_ring.freeSlice(&p.glue_i64);
        fixed_ring.freeSlice(&p.glue_u32);
        fixed_ring.freeSlice(&p.glue_f32_small);
        fixed_ring.freeSlice(&p.glue_f32_vocab);
        fixed_ring.freeSlice(&p.glue_f32_verify);
        fixed_ring.freeSlice(&p.glue_bf16_small);
        fixed_ring.freeSlice(&p.glue_bf16);
    }

    pub const FixedSnapshot = struct {
        logits_rows: c_int,
        wide_rows_cap: c_int,
        wide_final_fixed: ?Arr,
        final_span_logits_fixed: ?Arr,
        decode_logits_fixed: [MAX_BATCH_ROWS + 4]?Arr,
        decode_logits_turn: usize,
        verify_logits_fixed: [verify_logits_slots]?Arr,
        verify_logits_turn: usize,
        hidden_fixed: [hidden_slots]?Arr,
        hidden_turn: usize,
        hidden_all_fixed: [hidden_all_slots]?Arr,
        hidden_all_turn: usize,
        wide_hidden_all_fixed: [2]?Arr,
        wide_hidden_all_turn: u1,
        capture_layers_fixed: [capture_layers_slots]?Arr,
        capture_layers_turn: usize,
        stream_fixed: [4]?Arr,
        stream_turn: usize,
        verify_joined_fixed: [2]?Arr,
        verify_joined_turn: u1,
        ids_fixed: [ids_slots]?Arr,
        ids_turn: usize,
        mtp_logits_fixed: [MAX_BATCH_ROWS][2]?Arr,
        mtp_logits_turn: [MAX_BATCH_ROWS]u1,
        mtp_stream_fixed: [MAX_BATCH_ROWS][mtp_stream_slots]?Arr,
        mtp_stream_turn: [MAX_BATCH_ROWS]usize,
        mtp_mixed_fixed: [MAX_BATCH_ROWS][4]?Arr,
        mtp_mixed_turn: [MAX_BATCH_ROWS]usize,
        draft_tok_fixed: [draft_tok_slots]?Arr,
        draft_tok_turn: usize,
        shortlist_idx_fixed: [shortlist_slots]?Arr,
        shortlist_lp_fixed: [shortlist_slots]?Arr,
        shortlist_turn: usize,
        glue_i32: [glue_i32_slots]?Arr,
        glue_i32_turn: usize,
        glue_i64: [glue_i64_slots]?Arr,
        glue_i64_turn: usize,
        glue_u32: [glue_u32_slots]?Arr,
        glue_u32_turn: usize,
        glue_f32_small: [glue_f32_small_slots]?Arr,
        glue_f32_small_turn: usize,
        glue_f32_vocab: [glue_f32_vocab_slots]?Arr,
        glue_f32_vocab_turn: usize,
        glue_f32_verify: [glue_f32_verify_slots]?Arr,
        glue_f32_verify_turn: usize,
        glue_bf16_small: [glue_bf16_small_slots]?Arr,
        glue_bf16_small_turn: usize,
        glue_bf16: [glue_bf16_slots]?Arr,
        glue_bf16_turn: usize,
    };

    pub fn takeFixedSnapshot(p: *Plans) FixedSnapshot {
        const snap: FixedSnapshot = .{
            .logits_rows = p.logits_rows,
            .wide_rows_cap = p.wide_rows_cap,
            .wide_final_fixed = p.wide_final_fixed,
            .final_span_logits_fixed = p.final_span_logits_fixed,
            .decode_logits_fixed = p.decode_logits_fixed,
            .decode_logits_turn = p.decode_logits_turn,
            .verify_logits_fixed = p.verify_logits_fixed,
            .verify_logits_turn = p.verify_logits_turn,
            .hidden_fixed = p.hidden_fixed,
            .hidden_turn = p.hidden_turn,
            .hidden_all_fixed = p.hidden_all_fixed,
            .hidden_all_turn = p.hidden_all_turn,
            .wide_hidden_all_fixed = p.wide_hidden_all_fixed,
            .wide_hidden_all_turn = p.wide_hidden_all_turn,
            .capture_layers_fixed = p.capture_layers_fixed,
            .capture_layers_turn = p.capture_layers_turn,
            .stream_fixed = p.stream_fixed,
            .stream_turn = p.stream_turn,
            .verify_joined_fixed = p.verify_joined_fixed,
            .verify_joined_turn = p.verify_joined_turn,
            .ids_fixed = p.ids_fixed,
            .ids_turn = p.ids_turn,
            .mtp_logits_fixed = p.mtp_logits_fixed,
            .mtp_logits_turn = p.mtp_logits_turn,
            .mtp_stream_fixed = p.mtp_stream_fixed,
            .mtp_stream_turn = p.mtp_stream_turn,
            .mtp_mixed_fixed = p.mtp_mixed_fixed,
            .mtp_mixed_turn = p.mtp_mixed_turn,
            .draft_tok_fixed = p.draft_tok_fixed,
            .draft_tok_turn = p.draft_tok_turn,
            .shortlist_idx_fixed = p.shortlist_idx_fixed,
            .shortlist_lp_fixed = p.shortlist_lp_fixed,
            .shortlist_turn = p.shortlist_turn,
            .glue_i32 = p.glue_i32,
            .glue_i32_turn = p.glue_i32_turn,
            .glue_i64 = p.glue_i64,
            .glue_i64_turn = p.glue_i64_turn,
            .glue_u32 = p.glue_u32,
            .glue_u32_turn = p.glue_u32_turn,
            .glue_f32_small = p.glue_f32_small,
            .glue_f32_small_turn = p.glue_f32_small_turn,
            .glue_f32_vocab = p.glue_f32_vocab,
            .glue_f32_vocab_turn = p.glue_f32_vocab_turn,
            .glue_f32_verify = p.glue_f32_verify,
            .glue_f32_verify_turn = p.glue_f32_verify_turn,
            .glue_bf16_small = p.glue_bf16_small,
            .glue_bf16_small_turn = p.glue_bf16_small_turn,
            .glue_bf16 = p.glue_bf16,
            .glue_bf16_turn = p.glue_bf16_turn,
        };
        p.wide_final_fixed = null;
        p.final_span_logits_fixed = null;
        p.decode_logits_fixed = @splat(null);
        p.decode_logits_turn = 0;
        p.verify_logits_fixed = @splat(null);
        p.verify_logits_turn = 0;
        p.hidden_fixed = @splat(null);
        p.hidden_turn = 0;
        p.hidden_all_fixed = @splat(null);
        p.hidden_all_turn = 0;
        p.wide_hidden_all_fixed = @splat(null);
        p.wide_hidden_all_turn = 0;
        p.capture_layers_fixed = @splat(null);
        p.capture_layers_turn = 0;
        p.stream_fixed = @splat(null);
        p.stream_turn = 0;
        p.verify_joined_fixed = @splat(null);
        p.verify_joined_turn = 0;
        p.ids_fixed = @splat(null);
        p.ids_turn = 0;
        p.mtp_logits_fixed = @splat(@splat(null));
        p.mtp_logits_turn = @splat(0);
        p.mtp_stream_fixed = @splat(@splat(null));
        p.mtp_stream_turn = @splat(0);
        p.mtp_mixed_fixed = @splat(@splat(null));
        p.mtp_mixed_turn = @splat(0);
        p.draft_tok_fixed = @splat(null);
        p.draft_tok_turn = 0;
        p.shortlist_idx_fixed = @splat(null);
        p.shortlist_lp_fixed = @splat(null);
        p.shortlist_turn = 0;
        p.glue_i32 = @splat(null);
        p.glue_i32_turn = 0;
        p.glue_i64 = @splat(null);
        p.glue_i64_turn = 0;
        p.glue_u32 = @splat(null);
        p.glue_u32_turn = 0;
        p.glue_f32_small = @splat(null);
        p.glue_f32_small_turn = 0;
        p.glue_f32_vocab = @splat(null);
        p.glue_f32_vocab_turn = 0;
        p.glue_f32_verify = @splat(null);
        p.glue_f32_verify_turn = 0;
        p.glue_bf16_small = @splat(null);
        p.glue_bf16_small_turn = 0;
        p.glue_bf16 = @splat(null);
        p.glue_bf16_turn = 0;
        return snap;
    }

    pub fn restoreFixedSnapshot(p: *Plans, snap: FixedSnapshot) void {
        p.logits_rows = snap.logits_rows;
        p.wide_rows_cap = snap.wide_rows_cap;
        p.wide_final_fixed = snap.wide_final_fixed;
        p.final_span_logits_fixed = snap.final_span_logits_fixed;
        p.decode_logits_fixed = snap.decode_logits_fixed;
        p.decode_logits_turn = snap.decode_logits_turn;
        p.verify_logits_fixed = snap.verify_logits_fixed;
        p.verify_logits_turn = snap.verify_logits_turn;
        p.hidden_fixed = snap.hidden_fixed;
        p.hidden_turn = snap.hidden_turn;
        p.hidden_all_fixed = snap.hidden_all_fixed;
        p.hidden_all_turn = snap.hidden_all_turn;
        p.wide_hidden_all_fixed = snap.wide_hidden_all_fixed;
        p.wide_hidden_all_turn = snap.wide_hidden_all_turn;
        p.capture_layers_fixed = snap.capture_layers_fixed;
        p.capture_layers_turn = snap.capture_layers_turn;
        p.stream_fixed = snap.stream_fixed;
        p.stream_turn = snap.stream_turn;
        p.verify_joined_fixed = snap.verify_joined_fixed;
        p.verify_joined_turn = snap.verify_joined_turn;
        p.ids_fixed = snap.ids_fixed;
        p.ids_turn = snap.ids_turn;
        p.mtp_logits_fixed = snap.mtp_logits_fixed;
        p.mtp_logits_turn = snap.mtp_logits_turn;
        p.mtp_stream_fixed = snap.mtp_stream_fixed;
        p.mtp_stream_turn = snap.mtp_stream_turn;
        p.mtp_mixed_fixed = snap.mtp_mixed_fixed;
        p.mtp_mixed_turn = snap.mtp_mixed_turn;
        p.draft_tok_fixed = snap.draft_tok_fixed;
        p.draft_tok_turn = snap.draft_tok_turn;
        p.shortlist_idx_fixed = snap.shortlist_idx_fixed;
        p.shortlist_lp_fixed = snap.shortlist_lp_fixed;
        p.shortlist_turn = snap.shortlist_turn;
        p.glue_i32 = snap.glue_i32;
        p.glue_i32_turn = snap.glue_i32_turn;
        p.glue_i64 = snap.glue_i64;
        p.glue_i64_turn = snap.glue_i64_turn;
        p.glue_u32 = snap.glue_u32;
        p.glue_u32_turn = snap.glue_u32_turn;
        p.glue_f32_small = snap.glue_f32_small;
        p.glue_f32_small_turn = snap.glue_f32_small_turn;
        p.glue_f32_vocab = snap.glue_f32_vocab;
        p.glue_f32_vocab_turn = snap.glue_f32_vocab_turn;
        p.glue_f32_verify = snap.glue_f32_verify;
        p.glue_f32_verify_turn = snap.glue_f32_verify_turn;
        p.glue_bf16_small = snap.glue_bf16_small;
        p.glue_bf16_small_turn = snap.glue_bf16_small_turn;
        p.glue_bf16 = snap.glue_bf16;
        p.glue_bf16_turn = snap.glue_bf16_turn;
    }

    pub fn layout(p: *const Plans) plan.region.Layout {
        return p.layoutWith(p.region);
    }

    pub fn layoutWith(p: *const Plans, wide_need: plan.region.Need) plan.region.Layout {
        return p.host.layoutFor(p.narrow, wide_need.max(p.encode), p.alignment, p.guard);
    }

    pub fn billedArenaBytesWith(p: *const Plans, wide_need: plan.region.Need) u64 {
        return p.host.billedArenaBytes(p.narrow, wide_need.max(p.encode), p.alignment, p.guard);
    }

    pub fn acquireAliasLease(p: *const Plans) !void {
        try p.host.acquireAliasLease();
    }

    pub fn releaseAliasLease(p: *const Plans) !void {
        try p.host.releaseAliasLease();
    }

    pub fn makeLogitsBlocks(p: *Plans, xfm: *Trunk) !void {
        const wide = core.widePhase();
        defer wide.end();
        const vocab: c_int = @intCast(xfm.config.vocab_size);
        const hidden: c_int = @intCast(xfm.config.hidden_size);
        const verify_max: c_int = @intCast(@min(mtp_mod.MAX_DEPTH + 1, 17));
        const wide_rows: c_int = @max(p.wide_rows_cap, @as(c_int, @intCast(p.region_rows)));
        try fixed_ring.ensureCap(&p.wide_final_fixed, wide_rows * hidden, .bfloat16, xfm.s);
        const d_slots: usize = @min(p.decode_logits_fixed.len, @max(@max(p.joined, @as(usize, xfm.config.max_concurrent)) * 2, 16));
        try fixed_ring.ensureSlice(p.decode_logits_fixed[0..d_slots], vocab, .bfloat16, xfm.s);
        if (p.logits_rows > verify_max) {
            try fixed_ring.ensureCap(&p.final_span_logits_fixed, p.logits_rows * vocab, .bfloat16, xfm.s);
        }
        const mtp_joined: usize = @min(p.joined, max_mtp_joined_slots);
        const v_slots: usize = if (p.has_mtp)
            @min(verify_logits_slots, @max(@max(mtp_joined, @as(usize, xfm.config.max_concurrent)), 8) + 2)
        else if (p.joined > 1)
            @min(verify_logits_slots, mtp_joined + 2)
        else
            2;
        try fixed_ring.ensureSlice(p.verify_logits_fixed[0..v_slots], verify_max * vocab, .bfloat16, xfm.s);
    }

    pub fn makeIdsBlock(p: *Plans, xfm: *Trunk) !void {
        const wide = core.widePhase();
        defer wide.end();
        try fixed_ring.ensureSlice(&p.ids_fixed, p.ids_cap, .int32, xfm.s);
    }

    pub fn makePassFixed(p: *Plans, xfm: *Trunk) !void {
        const wide = core.widePhase();
        defer wide.end();
        const cfg = &xfm.config;
        const s = xfm.s;
        const vocab: c_int = @intCast(cfg.vocab_size);
        const hc_hidden: c_int = @intCast(cfg.hc_count * cfg.hidden_size);
        const verify_max: c_int = @intCast(@min(mtp_mod.MAX_DEPTH + 1, 17));
        const stream_rows: c_int = @max(@as(c_int, 64), verify_max);
        const wide_cap: c_int = @max(p.wide_rows_cap, @max(@as(c_int, @intCast(p.region_rows)), @as(c_int, 64)));
        const mtp_joined: usize = @min(p.joined, max_mtp_joined_slots);

        const h_slots: usize = @min(hidden_slots, @max(@as(usize, cfg.max_concurrent) + @max(p.joined, 1) + 4, 16));
        try fixed_ring.ensureSlice(p.hidden_fixed[0..h_slots], hc_hidden, .bfloat16, s);
        const ha_slots: usize = if (p.has_mtp)
            @min(hidden_all_slots, @max(@as(usize, cfg.max_concurrent) + @max(mtp_joined, 1) + 4, 16))
        else
            4;
        try fixed_ring.ensureSlice(p.hidden_all_fixed[0..ha_slots], verify_max * hc_hidden, .bfloat16, s);
        try fixed_ring.ensureSlice(&p.capture_layers_fixed, verify_max * hc_hidden, .bfloat16, s);
        try fixed_ring.ensureSlice(&p.stream_fixed, stream_rows * hc_hidden, .bfloat16, s);
        if (p.has_mtp) {
            try fixed_ring.ensureSlice(&p.wide_hidden_all_fixed, wide_cap * hc_hidden, .bfloat16, s);
        }
        if (p.joined > 1) {
            const joined_verify_rows: c_int = @min(qwen4_common.joinedMaxRows(s), @max(@as(c_int, @intCast(p.joined)), verify_max));
            try fixed_ring.ensureSlice(&p.verify_joined_fixed, joined_verify_rows * vocab, .bfloat16, s);
        }
        const small_cap: c_int = @intCast(@max(MAX_BATCH_ROWS * 16, 128));
        try fixed_ring.ensureSlice(&p.glue_u32, small_cap, .uint32, s);
        if (p.has_mtp) {
            const mtp_head_max: c_int = @intCast(@min(mtp_mod.MAX_DEPTH + 2, 18));
            const mtp_rows: usize = @max(@min(@max(mtp_joined, @as(usize, cfg.max_concurrent)), MAX_BATCH_ROWS), 8);
            for (0..mtp_rows) |ri| {
                try fixed_ring.ensureSlice(&p.mtp_logits_fixed[ri], vocab, .bfloat16, s);
                try fixed_ring.ensureSlice(&p.mtp_stream_fixed[ri], mtp_head_max * hc_hidden, .bfloat16, s);
                try fixed_ring.ensureSlice(&p.mtp_mixed_fixed[ri], @intCast(cfg.hidden_size), .bfloat16, s);
            }
            try fixed_ring.ensureSlice(&p.draft_tok_fixed, @intCast(MAX_BATCH_ROWS), .int32, s);
            const sl_k: c_int = 32;
            try fixed_ring.ensureSlice(&p.shortlist_idx_fixed, sl_k, .uint32, s);
            try fixed_ring.ensureSlice(&p.shortlist_lp_fixed, sl_k, .bfloat16, s);
            try fixed_ring.ensureSlice(&p.glue_i32, small_cap, .int32, s);
            try fixed_ring.ensureSlice(&p.glue_i64, small_cap, .int64, s);
            try fixed_ring.ensureSlice(&p.glue_f32_small, small_cap, .float32, s);
            const f32_rows: usize = @max(@max(mtp_joined, @as(usize, cfg.max_concurrent)), 1);
            const f32_vocab_slots: usize = @min(glue_f32_vocab_slots, f32_rows * mtp_mod.MAX_DEPTH);
            try fixed_ring.ensureSlice(p.glue_f32_vocab[0..f32_vocab_slots], vocab, .float32, s);
            const f32_v_slots: usize = @min(glue_f32_verify_slots, @max(f32_rows, 2));
            try fixed_ring.ensureSlice(p.glue_f32_verify[0..f32_v_slots], verify_max * vocab, .float32, s);
            try fixed_ring.ensureSlice(&p.glue_bf16_small, small_cap, .bfloat16, s);
            const bf16_slots: usize = @min(glue_bf16_slots, @max(@max(mtp_joined, @as(usize, cfg.max_concurrent)) + 4, 12));
            try fixed_ring.ensureSlice(p.glue_bf16[0..bf16_slots], mtp_head_max * hc_hidden, .bfloat16, s);
        }
    }
};

// ── Type-only C-ABI hook signatures exported by `src/qwen4/arch.zig` ──

pub const HookSigs = struct {
    pub const init = fn (*State, arch_state.InitArgs) anyerror!?Trunk.ExpertStreamParts;
    pub const verifyRowsGrouped = fn (*Trunk, []const mlx.mlx_array, []const *ForwardCtx) bool;
    pub const forwardVerifyRowsGrouped = fn (*Trunk, []const mlx.mlx_array, []const *ForwardCtx, []mlx.mlx_array, []mlx.mlx_array, []mlx.mlx_array) anyerror!void;
    pub const applyHeadKvQuant = fn (*Trunk, KVQuantConfig) anyerror!void;
    pub const buildDraftRerank = fn (*Trunk) anyerror!bool;
    pub const draftShortlists = fn (*Trunk, mlx.mlx_array, ?mlx.mlx_array, []mtp_mod.Shortlist) anyerror!bool;
    pub const markHeadCheckpoint = fn (*Trunk, usize) anyerror!void;
    pub const releaseGroup = fn (*Trunk, *ForwardCtx) anyerror!void;
    pub const dropGroup = fn (*Trunk, []SSMCacheEntry) anyerror!void;
    pub const warmDraftTokens = fn (*Trunk, []const *ForwardCtx, []const []const u32) void;
};

/// The model-lifetime state.
pub const State = struct {
    /// The n-gram hash and mmapped table; non-null exactly when a Flash-Next model is loaded.
    model: ?*qwen4_mod.Qwen4State = null,
    /// Run the residual streams in f32 (set by the oracle test): the checkpoint is bf16 end to end, the f32 fixture
    /// is the tighter bar for the math.
    stream_f32: bool = false,
    /// The final hyper-connection read that replaces `model.norm`.
    mixer: ?layer_weights.HcWeights = null,
    /// nb-keyed QSA block constants.
    qsa_consts: QsaBlockConsts = .{},
    /// QSA pooled-block cos/sin, built once per forward.
    qsa_pooled_rope: QsaPooledRope = .{},
    /// True while `qwen4_plan` owns the active execution/dry-probe scope and will call `clearExecCaches`
    /// before that execution ends; false when an external arena/recording wraps a Qwen4 forward.
    exec_caches_owned: bool = false,
    /// Test meter: how many times `qsaScoreBank` built or extended the transposed f32 operand.
    qsa_score_bank_builds: usize = 0,
    /// The MTP head, loaded when the pack carries `mtp.*`.
    mtp: ?Qwen4Mtp = null,
    /// Whose per-request state the head currently holds (`qwen4MtpActivate`).
    mtp_owner: ?*Qwen4MtpState = null,
    /// GatedDeltaNet decode constants, built on first use.
    gdn_ones_w: ?mlx.mlx_array = null,
    gdn_q_scale: ?mlx.mlx_array = null,
    gdn_k_scale: ?mlx.mlx_array = null,
    gdn_eps: ?mlx.mlx_array = null,
    gdn_zero_state: ?mlx.mlx_array = null,
    gdn_zero_conv: ?mlx.mlx_array = null,
    ssm_group: trunk.PersistentSsmGroup = .{},
    /// The batched decode's async-eval layer stride (0 = off); serial decode uses the trunk's `decode_async_ladder`.
    decode_async_ladder: u32 = 0,
    /// D97 static-bill arena plans (`qwen4_plan`): `recorded` between `planRecord` and `planBuild`; `plans` once live.
    recorded: ?*Plans = null,
    plans: ?*Plans = null,
    /// Cooler-native looped reasoning runtime (`qwen4_loop_rt`); null when loop is off (`T = 1` stock bypass).
    loop: ?*qwen4_loop_rt.LoopRuntime = null,
    /// Cooler-native regular (`T = 1`) LoRA runtime (`qwen4_lora_rt`); null when `--lora` is off.
    lora: ?*qwen4_common.Qwen4LoraRuntime = null,
    /// SSD KV-offload runtime (`qwen4_offload.Runtime`); null when `--kv-offload` is off.
    kv_offload: ?*qwen4_offload.Runtime = null,
    ones_hidden: ?mlx.mlx_array = null,
    /// Test seam only (no env): `false` runs the old per-tick merge/split path so the
    /// transition tests can compare bytes. The persistent group is an exact change.
    persistent_group_state_override: ?bool = null,
    /// Test seam only (no env): `false` runs the old per-slot KV update for byte comparisons.
    batched_kv_append_override: ?bool = null,

    pub fn sharesReadonly(self: *const State) bool {
        return self.model != null;
    }

    pub fn specRollsBack(self: *const State) bool {
        return self.mtp != null;
    }

    pub fn rowVerify(self: *const State) bool {
        return self.model != null;
    }

    pub fn headCache(self: *const State) ?*const trunk.KVCache {
        return if (self.mtp) |*m| &m.cache else null;
    }

    /// Only the swapped-in module cache takes the owner's identity. Batched peers keep their own.
    pub fn mtpCacheKey(self: *const State, cache: ?*const trunk.KVCache) usize {
        const kv = cache orelse return 0;
        if (kv == self.headCache()) {
            if (self.mtp_owner) |owner| return @intFromPtr(&owner.cache);
        }
        return @intFromPtr(kv);
    }

    pub fn headEntry(self: *State) ?*trunk.SSMCacheEntry {
        return if (self.mtp) |*m| &m.entry else null;
    }

    pub fn verifyRowsGrouped(t: *Trunk, token_rows: []const mlx.mlx_array, ctxs: []const *ForwardCtx) bool {
        return unit_call.callTyped("sushi_qwen4_state_verifyRowsGrouped", HookSigs.verifyRowsGrouped, .{ t, token_rows, ctxs });
    }

    pub fn forwardVerifyRowsGrouped(t: *Trunk, token_rows: []const mlx.mlx_array, ctxs: []const *ForwardCtx, out_logits: []mlx.mlx_array, out_last: []mlx.mlx_array, out_all: []mlx.mlx_array) !void {
        return unit_call.callTyped("sushi_qwen4_state_forwardVerifyRowsGrouped", HookSigs.forwardVerifyRowsGrouped, .{ t, token_rows, ctxs, out_logits, out_last, out_all });
    }

    pub fn applyHeadKvQuant(t: *Trunk, kv: KVQuantConfig) !void {
        return unit_call.callTyped("sushi_qwen4_state_applyHeadKvQuant", HookSigs.applyHeadKvQuant, .{ t, kv });
    }

    pub fn buildDraftRerank(t: *Trunk) !bool {
        return unit_call.callTyped("sushi_qwen4_state_buildDraftRerank", HookSigs.buildDraftRerank, .{t});
    }

    pub fn draftShortlists(t: *Trunk, x: mlx.mlx_array, suppress: ?mlx.mlx_array, out: []mtp_mod.Shortlist) !bool {
        return unit_call.callTyped("sushi_qwen4_state_draftShortlists", HookSigs.draftShortlists, .{ t, x, suppress, out });
    }

    pub fn markHeadCheckpoint(t: *Trunk, row: usize) !void {
        return unit_call.callTyped("sushi_qwen4_state_markHeadCheckpoint", HookSigs.markHeadCheckpoint, .{ t, row });
    }

    pub fn logHeadCheckpointFailure(err_str: []const u8) void {
        log.debug("[qwen4] MTP head leftover mark failed: {s}\n", .{err_str});
    }

    pub const markTablesStale = markQsaPooledRopeStale;
    pub const resetTables = resetQsaPooledRope;

    pub fn releaseGroup(t: *Trunk, ctx: *ForwardCtx) !void {
        return unit_call.callTyped("sushi_qwen4_state_releaseGroup", HookSigs.releaseGroup, .{ t, ctx });
    }

    pub fn dropGroup(t: *Trunk, entries: []SSMCacheEntry) !void {
        return unit_call.callTyped("sushi_qwen4_state_dropGroup", HookSigs.dropGroup, .{ t, entries });
    }

    pub fn warmDraftTokens(t: *Trunk, ctxs: []const *ForwardCtx, tokens: []const []const u32) void {
        unit_call.callTyped("sushi_qwen4_state_warmDraftTokens", HookSigs.warmDraftTokens, .{ t, ctxs, tokens });
    }

    pub fn init(self: *State, args: arch_state.InitArgs) !?Trunk.ExpertStreamParts {
        return unit_call.callTyped("sushi_qwen4_state_init", HookSigs.init, .{ self, args });
    }

    pub fn scanAffinePrefill(self: *const State, config: *model.ModelConfig) !void {
        const hidden = Trunk.dimHint(config.hidden_size);
        if (self.mixer) |*mx| try Trunk.scanHcLinears(config, mx);
        if (self.mtp) |*mtp| {
            try Trunk.recordAffineLinear(config, &mtp.fc_emb, hidden);
            try Trunk.recordAffineLinear(config, &mtp.fc_hid, hidden);
            try Trunk.scanHcLinears(config, &mtp.mixer);
            try Trunk.scanLayerLinears(config, &mtp.layer, config.num_hidden_layers);
        }
    }

    /// No-op on Sushi Cooler (zero MLX JIT closures).
    pub fn clearCompiled(_: *State) void {}

    /// Frees what `init` made and what the forward grew beside it; safe to call twice.
    pub fn deinit(self: *State, allocator: std.mem.Allocator) void {
        if (self.plans) |p| {
            p.deinit();
            allocator.destroy(p);
            self.plans = null;
        }
        if (self.recorded) |p| {
            p.deinit();
            allocator.destroy(p);
            self.recorded = null;
        }
        if (self.loop) |lp| {
            lp.deinit();
            allocator.destroy(lp);
            self.loop = null;
        }
        if (self.lora) |lr| {
            lr.deinit();
            allocator.destroy(lr);
            self.lora = null;
        }
        self.qsa_consts.deinit();
        self.qsa_pooled_rope.deinit();
        if (self.mtp) |*m| m.deinit(allocator);
        self.mtp = null;
        self.mtp_owner = null;
        self.mixer = null;
        if (self.model) |st| {
            st.deinit();
            allocator.destroy(st);
            self.model = null;
        }
        self.clearCompiled();
        inline for (.{ &self.gdn_ones_w, &self.gdn_q_scale, &self.gdn_k_scale, &self.gdn_eps, &self.gdn_zero_state, &self.gdn_zero_conv, &self.ones_hidden }) |a| {
            if (a.*) |arr| _ = mlx.mlx_array_free(arr);
            a.* = null;
        }
        self.ssm_group.deinit();
        if (self.kv_offload) |rt| {
            self.kv_offload = null;
            rt.destroy();
        }
    }
};

const empty_state: State = .{};
const empty_ctx: Ctx = .{};

/// Flash-Next's state on `t` (lazily initialized on first mutable access).
pub fn of(t: *Trunk) *State {
    return t.arch_state.ensure(.qwen4, State);
}

pub fn ofConst(t: *const Trunk) *const State {
    return t.arch_state.get(State) orelse &empty_state;
}

/// Flash-Next's state on `t`.
pub fn stateOf(t: *Trunk) *State {
    return of(t);
}

pub fn stateOfConst(t: *const Trunk) *const State {
    return ofConst(t);
}

/// Flash-Next's part of a forward context.
pub fn ctxOf(c: *trunk.ForwardCtx) *Ctx {
    return c.arch_ctx.ensure(.qwen4, Ctx);
}

pub fn ctxOfConst(c: *const trunk.ForwardCtx) *const Ctx {
    return c.arch_ctx.get(Ctx) orelse &empty_ctx;
}

/// Builds a `CtxBox` initialized with `val` for inline `ForwardCtx` struct literals.
pub fn ctxBox(val: Ctx) arch_state.Ctx {
    var box: arch_state.Ctx = .{};
    box.set(.qwen4, val);
    return box;
}

/// Whether `t` holds a loaded Flash-Next model.
pub fn isLoaded(t: *const Trunk) bool {
    return stateOfConst(t).model != null;
}

/// The loaded MTP head; null without one.
pub fn mtpOf(t: *Trunk) ?*Qwen4Mtp {
    return if (stateOf(t).mtp) |*m| m else null;
}

pub fn mtpOfConst(t: *const Trunk) ?*const Qwen4Mtp {
    return if (stateOfConst(t).mtp) |*m| m else null;
}

pub fn resetQsaPooledRope(self: *Trunk) void {
    if (self.arch_state.getMut(State)) |st| st.qsa_pooled_rope.deinit();
}

pub fn markQsaPooledRopeStale(self: *Trunk) void {
    if (self.arch_state.getMut(State)) |st| st.qsa_pooled_rope.stale.store(true, .release);
}

/// Per-prefill-chunk M-RoPE cos/sin on the ctx, built once per forward (freed by `endMropeChunk`).
pub fn beginMropeChunk(self: *Trunk, ctx: *ForwardCtx, offset: usize, seq_len: usize, dtype: mlx.mlx_dtype) !void {
    const q = ctxOf(ctx);
    const positions = q.mrope() orelse return;
    if (seq_len <= 1 or positions.base + offset + seq_len > positions.total) return;
    const cs = try self.mropeCosSinAt(positions, offset, 1, seq_len, dtype);
    q.mrope_cos_cur = cs.cos;
    q.mrope_sin_cur = cs.sin;
}

pub fn endMropeChunk(ctx: *ForwardCtx) void {
    const q = ctxOf(ctx);
    if (q.mrope_cos_cur) |c| _ = mlx.mlx_array_free(c);
    if (q.mrope_sin_cur) |sn| _ = mlx.mlx_array_free(sn);
    q.mrope_cos_cur = null;
    q.mrope_sin_cur = null;
}

/// What a forward context carries for Flash-Next (`ForwardCtx.arch_ctx.qwen4`).
pub const Ctx = struct {
    mrope_pos: ?[]const i32 = null,
    mrope_total: usize = 0,
    mrope_delta: i32 = 0,
    mrope_base: usize = 0,
    mrope_cos_cur: ?mlx.mlx_array = null,
    mrope_sin_cur: ?mlx.mlx_array = null,
    qsa_mask: mlx.mlx_array = .{ .ctx = null },
    qsa_blocks: mlx.mlx_array = .{ .ctx = null },
    qsa_arms: QsaArmCounts = .{},
    qsa_entry: ?*trunk.SSMCacheEntry = null,
    qsa_pos_base: c_int = 0,
    capture_stream_all: ?*mlx.mlx_array = null,
    stream_in: ?mlx.mlx_array = null,
    skip_ple: bool = false,
    verify_rows: bool = false,

    /// Marks the forward a speculative verify block (`on`) or not.
    pub fn setVerifyRows(self: *Ctx, on: bool) void {
        self.verify_rows = on;
    }

    pub fn mrope(self: *const Ctx) ?mrope_mod.PositionContext {
        const pos = self.mrope_pos orelse return null;
        return .{ .pos = pos, .total = self.mrope_total, .delta = self.mrope_delta, .base = self.mrope_base };
    }

    /// Scalar decode RoPE shift on an M-RoPE request (`mrope_base + mrope_delta`), or 0 for text-only.
    pub fn mropeScalarShift(self: *const Ctx) c_int {
        if (self.mrope_pos == null) return 0;
        return @as(c_int, @intCast(self.mrope_base)) + self.mrope_delta;
    }

    pub fn setLayerCapture(self: *Ctx, input: ?mlx.mlx_array, skip_ple: bool) void {
        self.skip_ple = skip_ple;
        if (input) |i| self.stream_in = i;
    }

    pub fn setMrope(self: *Ctx, pos: ?[]const i32, total: usize, delta: i32) void {
        self.mrope_pos = pos;
        self.mrope_total = total;
        self.mrope_delta = delta;
        self.mrope_base = 0;
    }

    /// The `[qsa-arms]` line: which QSA arm served this request's calls. Resets the tally.
    pub fn logMeters(self: *Ctx) void {
        const c = self.qsa_arms.take() orelse return;
        const arm = c.majority() orelse return;
        log.info(
            "  [qsa-arms] qsa={s} calls={d} mask={d} decode={d} verify={d} prefill={d}\n",
            .{ @tagName(arm), c.total(), c.mask, c.decode, c.verify, c.prefill },
        );
    }

    /// The widest verify block whose rows keep their decode tick's arithmetic: a trellis trunk's linears keep a row's
    /// one-row arm only to `exactRowsMax` rows (`16` NAX, `8` SIMD); an affine trunk's, at every width.
    pub fn verifyRowsMax(config: *const model.ModelConfig) ?usize {
        if (config.trunk_quant == null) return null;
        const rows = sushi_trellis.project_rows.exactRowsMax();
        return @min(mtp_mod.MAX_DEPTH + 1, @as(usize, @intCast(rows)));
    }
};

test "Flash-Next state: an empty state releases as a no-op, twice" {
    var state: State = .{};
    state.deinit(std.testing.allocator);
    state.deinit(std.testing.allocator);
    try std.testing.expect(state.model == null and state.mtp == null);
}

test "Flash-Next state: a speculative verify marks the forward's context, and only for its span" {
    var cfg = model.ModelConfig{};
    cfg.model_type = "qwen4_exp"; // arch-scan-exempt: test fixture, not a gate
    var c: arch_state.Ctx = .{};
    arch_state.setVerifyRows(&cfg, &c, true);
    try std.testing.expect((c.get(Ctx) orelse &empty_ctx).verify_rows);
    arch_state.setVerifyRows(&cfg, &c, false);
    try std.testing.expect(!(c.get(Ctx) orelse &empty_ctx).verify_rows);
}

test "Flash-Next state: M-RoPE context propagates mrope_base into PositionContext and scalar shift" {
    const pos = [_]i32{ 0, 1, 2, 0, 1, 2, 0, 1, 2 };
    var c: Ctx = .{};
    try std.testing.expectEqual(@as(c_int, 0), c.mropeScalarShift());
    c.setMrope(&pos, 3, -552);
    try std.testing.expectEqual(@as(usize, 0), c.mrope().?.base);
    try std.testing.expectEqual(@as(c_int, -552), c.mropeScalarShift());
    c.mrope_base = 1024;
    try std.testing.expectEqual(@as(usize, 1024), c.mrope().?.base);
    try std.testing.expectEqual(@as(c_int, 472), c.mropeScalarShift());
    // `setMrope` resets `mrope_base` back to 0 for trunk contexts.
    c.setMrope(&pos, 3, -10);
    try std.testing.expectEqual(@as(usize, 0), c.mrope().?.base);
    try std.testing.expectEqual(@as(c_int, -10), c.mropeScalarShift());
}

test "qwen4_state: scanAffinePrefill scans mixer affine linears through StateBox" {
    try mlx.requireGpu();
    const s = mlx.engine.stream();
    defer _ = mlx.mlx_stream_free(s);
    var w = mlx.mlx_array_new();
    var sc = mlx.mlx_array_new();
    var b = mlx.mlx_array_new();
    defer {
        _ = mlx.mlx_array_free(w);
        _ = mlx.mlx_array_free(sc);
        _ = mlx.mlx_array_free(b);
    }
    try mlx.check(mlx.mlx_zeros(&w, &[_]c_int{ 64, 4 }, 2, .uint32, s));
    try mlx.check(mlx.mlx_zeros(&sc, &[_]c_int{ 64, 1 }, 2, .bfloat16, s));
    try mlx.check(mlx.mlx_zeros(&b, &[_]c_int{ 64, 1 }, 2, .bfloat16, s));

    var box: arch_state.State = .{};
    var st: State = .{};
    var solved: @import("../linear.zig").Affine.Solved = .{ .bits = 2, .group = 64, .mode = .affine };
    const empty: mlx.mlx_array = .{ .ctx = null };
    const hc: layer_weights.HcWeights = .{
        .norm_w = empty,
        .down_w = w,
        .down_s = sc,
        .down_b = b,
        .up_w = empty,
        .up_s = empty,
        .up_b = empty,
        .down = .{ .affine = .{ .w = w, .s = sc, .b = b, .solved = &solved } },
    };
    st.mixer = hc;
    box.set(.qwen4, st);

    var cfg: model.ModelConfig = .{ .model_type = "qwen4_exp", .hidden_size = 64, .hc_count = 1 };
    try arch_state.scanAffinePrefill(&box, &cfg);
    try std.testing.expect(cfg.affine_prefill.has_dq_fallback);
    try std.testing.expect(cfg.affine_prefill.max_dq_weight_bytes > 0);
}
