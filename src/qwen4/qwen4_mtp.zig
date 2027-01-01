//! Tier 2 MTP leaf for Flash-Next (`qwen4_exp`): native MTP head weights/state lifecycle,
//! QSA/KV truncation & prefix adoption, solo & batched MTP forward, and coarse draft reranking.
//! Never imports `qwen4_forward.zig`.

const std = @import("std");
const mlx = @import("../tensor.zig");
const mlx_pages = @import("../tensor_pages.zig");
const trunk_mod = @import("../trunk.zig");
const trunk_ops = @import("../trunk_ops.zig");
const layer_weights = @import("../layer_weights.zig");
const linear_mod = @import("../linear.zig");
const mrope = @import("../mrope.zig");
const model_weights = @import("../model_weights.zig");
const kv_quant = @import("../kv_quant.zig");
const mtp_mod = @import("../mtp.zig");
const core = @import("../tensor/core.zig");
const plan_api = @import("../tensor/plan/plan_api.zig");
const qwen4_common = @import("qwen4_common.zig");
const qwen4_attn = @import("qwen4_attn_call.zig");
const qwen4_moe = @import("qwen4_moe.zig");
const qwen4_hc = @import("qwen4_hc.zig");
const qwen4_qsa_state = @import("qwen4_qsa_state.zig");
const qwen4_store = @import("qwen4_store.zig");
const qwen4_plan = @import("qwen4_plan_exec.zig");
const qwen4_state = @import("qwen4_state.zig");

const Trunk = trunk_mod.Trunk;
const Linear = linear_mod.Linear;
const ForwardCtx = trunk_mod.ForwardCtx;
const HcPending = qwen4_hc.HcPending;
const KVCache = trunk_mod.KVCache;
const KVCacheSnapshot = trunk_mod.KVCacheSnapshot;
const KVQuantConfig = kv_quant.KVQuantConfig;
const MAX_BATCH_ROWS = trunk_mod.MAX_BATCH_ROWS;
const ModelConfig = trunk_mod.ModelConfig;
const QsaHeadMark = qwen4_qsa_state.QsaHeadMark;
const QsaHeadMarkSet = qwen4_qsa_state.QsaHeadMarkSet;
const SSMCacheEntry = trunk_mod.SSMCacheEntry;
const SSMCacheEntrySnapshot = trunk_mod.SSMCacheEntrySnapshot;
const Weights = trunk_mod.Weights;

const appendFullAttnWeights = trunk_mod.appendFullAttnWeights;
const appendHybridMlpWeights = trunk_mod.appendHybridMlpWeights;
const appendLinearAttnWeights = trunk_mod.appendLinearAttnWeights;
const appendStructArrays = trunk_mod.appendStructArrays;
const initMoeLayers = trunk_mod.initMoeLayers;
const loadHcWeights = trunk_mod.loadHcWeights;
const log = trunk_mod.log;
const materializedOwnedCopy = trunk_mod.materializedOwnedCopy;
const ssmRestore = trunk_mod.ssmRestore;
const truncatePooled = trunk_mod.truncatePooled;

const Qwen4MtpLive = qwen4_common.Qwen4MtpLive;
const beginMropeChunk = qwen4_state.beginMropeChunk;
const endMropeChunk = qwen4_state.endMropeChunk;
const qwen4MtpHeadKvConfig = qwen4_common.qwen4MtpHeadKvConfig;

const qsaHistoryRows = qwen4_qsa_state.qsaHistoryRows;
const qsaLeftoverAt = qwen4_qsa_state.qsaLeftoverAt;
const ssmFreeQsaState = qwen4_qsa_state.ssmFreeQsaState;

/// qwen4_exp MTP head (vLLM #53896 / SGLang #36497 `residual_linear_shared`):
///   x = fc_hidden(rms_{4H}(stream)) per stream + fc_embedding(rms_H(embed))
///   → one full-attention decoder layer (own hc/QSA/MoE) → mixer → lm_head.
/// Keeps its own KV cache (index `num_hidden_layers`) + indexer key history.
pub const Qwen4Mtp = qwen4_state.Qwen4Mtp;

var test_fc_q8: ?bool = null;

const Projection = struct {
    w: mlx.mlx_array,
    sc: mlx.mlx_array,
    bi: mlx.mlx_array,
    quantized: bool,
    gs: u32,

    fn bind(p: Projection, cfg: *const ModelConfig) !Linear {
        if (!p.quantized) return Linear.bind(cfg, p.w, p.sc, p.bi);
        // Already solved at quantization. Share one immutable geometry per group size.
        inline for (.{ 32, 64, 128 }) |group| {
            if (p.gs == group) {
                const Cell = struct {
                    var solved: linear_mod.Affine.Solved = .{ .bits = 8, .group = group };
                };
                return .{ .affine = .{ .w = p.w, .s = p.sc, .b = p.bi, .solved = &Cell.solved } };
            }
        }
        return error.TensorShape;
    }
};

fn loadMtpFc(comptime name: []const u8, config: *const ModelConfig, weights: *Weights, owned: *std.ArrayList(mlx.mlx_array), allocator: std.mem.Allocator, s: mlx.mlx_stream) !Projection {
    // Affine banks use checkpoint [out,in]. Only the dense fallback needs [in,out].
    const w = weights.get(name ++ ".weight") orelse return error.MissingWeight;
    const sc = weights.get(name ++ ".scales") orelse mlx.mlx_array_new();
    const bi = weights.get(name ++ ".biases") orelse mlx.mlx_array_new();
    var result = try maybeQuantizeMtpFcQ8(config, w, sc, bi, owned, allocator, s);
    if (result.quantized) {
        weights.drop(name ++ ".weight");
    } else try layer_weights.maybeTransposeForBf16(&result.w, sc, owned, allocator, s);
    return result;
}

/// Quantizes a BF16/FP16 MTP `fc_embedding` / `fc_hidden` projection to affine Q8 at load
/// (`SUSHI_QWEN4_MTP_FC_Q8=0` opts out). Packs that already store quantized weights are left untouched.
/// Shared by both `qwen4_exp` (Flash-Next) and `qwen4_moe`.
pub fn maybeQuantizeMtpFcQ8(
    config: *const ModelConfig,
    w: mlx.mlx_array,
    sc: mlx.mlx_array,
    bi: mlx.mlx_array,
    owned: *std.ArrayList(mlx.mlx_array),
    allocator: std.mem.Allocator,
    s: mlx.mlx_stream,
) !Projection {
    if (sc.ctx != null or bi.ctx != null) return .{ .w = w, .sc = sc, .bi = bi, .quantized = false, .gs = 0 };
    if (!(test_fc_q8 orelse qwen4_common.fcQ8Enabled())) {
        return .{ .w = w, .sc = sc, .bi = bi, .quantized = false, .gs = 0 };
    }
    if (!mlx.streamIsGpu(s) or !mlx.engine.isActive() or plan_api.planned() or w.ctx == null) {
        return .{ .w = w, .sc = sc, .bi = bi, .quantized = false, .gs = 0 };
    }
    const dt = mlx.mlx_array_dtype(w);
    if (dt != .bfloat16 and dt != .float16) {
        return .{ .w = w, .sc = sc, .bi = bi, .quantized = false, .gs = 0 };
    }
    const shape = mlx.getShape(w);
    const gs: u32 = switch (config.quant_group_size) {
        32, 64, 128 => config.quant_group_size,
        else => 64,
    };
    if (shape.len != 2 or shape[0] <= 0 or shape[1] <= 0 or (@as(u32, @intCast(shape[1])) % gs) != 0) {
        return .{ .w = w, .sc = sc, .bi = bi, .quantized = false, .gs = 0 };
    }
    var out_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(out_vec);
    const rc = mlx.mlx_quantize(
        &out_vec,
        w,
        .{ .value = @intCast(gs), .has_value = true },
        .{ .value = 8, .has_value = true },
        "affine",
        .{ .ctx = null },
        s,
    );
    try mlx.check(rc);
    var qw = mlx.mlx_array_new();
    var qsc = mlx.mlx_array_new();
    var qbi = mlx.mlx_array_new();
    errdefer {
        if (qw.ctx != null) _ = mlx.mlx_array_free(qw);
        if (qsc.ctx != null) _ = mlx.mlx_array_free(qsc);
        if (qbi.ctx != null) _ = mlx.mlx_array_free(qbi);
    }
    try mlx.check(mlx.mlx_vector_array_get(&qw, out_vec, 0));
    try mlx.check(mlx.mlx_vector_array_get(&qsc, out_vec, 1));
    try mlx.check(mlx.mlx_vector_array_get(&qbi, out_vec, 2));
    try owned.ensureUnusedCapacity(allocator, 3);
    owned.appendAssumeCapacity(qw);
    qw = .{ .ctx = null };
    owned.appendAssumeCapacity(qsc);
    qsc = .{ .ctx = null };
    owned.appendAssumeCapacity(qbi);
    qbi = .{ .ctx = null };
    const n = owned.items.len;
    return .{
        .w = owned.items[n - 3],
        .sc = owned.items[n - 2],
        .bi = owned.items[n - 1],
        .quantized = true,
        .gs = gs,
    };
}

/// Load the qwen4_exp / qwen4_moe MTP head when the pack ships `mtp.*` (null otherwise).
pub fn loadQwen4Mtp(allocator: std.mem.Allocator, config: ModelConfig, weights: *Weights, name_buf: *[256]u8, s: mlx.mlx_stream) !?Qwen4Mtp {
    const mtp_prefix = "language_model.mtp";
    if (weights.get(mtp_prefix ++ ".fc_hidden.weight") == null) return null;
    var mcfg = config.withMtpExpertQuant();
    mcfg.weight_prefix = mtp_prefix;
    mcfg.num_hidden_layers = 1;
    mcfg.full_attention_interval = 1; // layer 0 is the full-attention layer
    mcfg.ple_layer_idx = -1;
    mcfg.expert_streaming = false;
    const ml = try initMoeLayers(allocator, mcfg, weights, name_buf, s);
    const layer = ml.moe_layers[0];
    allocator.free(ml.moe_layers);
    var entry = ml.ssm_entries[0];
    allocator.free(ml.ssm_entries);
    var owned: std.ArrayList(mlx.mlx_array) = .fromOwnedSlice(ml.owned_bf16);
    errdefer {
        for (owned.items) |a| _ = mlx.mlx_array_free(a);
        owned.deinit(allocator);
        _ = mlx.mlx_array_free(entry.conv_state);
        _ = mlx.mlx_array_free(entry.ssm_state);
        ssmFreeQsaState(&entry);
    }
    const fe = try loadMtpFc(mtp_prefix ++ ".fc_embedding", &config, weights, &owned, allocator, s);
    const fh = try loadMtpFc(mtp_prefix ++ ".fc_hidden", &config, weights, &owned, allocator, s);
    if (fe.quantized or fh.quantized) {
        log.info("[qwen4] MTP draft projections quantized to affine Q8 (emb={}, hid={}, gs={d})\n", .{ fe.quantized, fh.quantized, if (fe.quantized) fe.gs else fh.gs });
    }
    var mixer = try loadHcWeights(weights, &config, mtp_prefix ++ ".hyper_connection_mixer", false, config.hc_count, config.hidden_size, &owned, allocator, s);
    try layer_weights.bindHcLinears(&mixer, &config);
    const pne = weights.get(mtp_prefix ++ ".pre_fc_norm_embedding.weight") orelse return error.MissingWeight;
    const pnh = weights.get(mtp_prefix ++ ".pre_fc_norm_hidden.weight") orelse return error.MissingWeight;
    var cache = try KVCache.init(allocator, config.num_hidden_layers + 1);
    errdefer cache.deinit();
    log.info("[qwen4] MTP head loaded (1 hyper-connected QSA+MoE layer; drafts armed by --mtp)\n", .{});
    return .{
        .layer = layer,
        .pre_norm_emb = pne,
        .pre_norm_hidden = pnh,
        .fc_emb = try fe.bind(&config),
        .fc_hid = try fh.bind(&config),
        .mixer = mixer,
        .owned = try owned.toOwnedSlice(allocator),
        .cache = cache,
        .entry = entry,
    };
}

pub fn evalQwen4MtpResident(mtp_head: *const Qwen4Mtp) !void {
    const vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(vec);
    const layer = &mtp_head.layer;
    if (layer.hc_attn) |*weights| appendStructArrays(vec, weights);
    if (layer.hc_mlp) |*weights| appendStructArrays(vec, weights);
    appendHybridMlpWeights(vec, &layer.mlp);
    switch (layer.attn) {
        .full => |*weights| appendFullAttnWeights(vec, weights),
        .linear => |*weights| appendLinearAttnWeights(vec, weights),
    }
    inline for (.{
        mtp_head.pre_norm_emb,
        mtp_head.pre_norm_hidden,
    }) |array| {
        if (array.ctx != null) _ = mlx.mlx_vector_array_append_value(vec, array);
    }
    layer_weights.appendLinearArrays(vec, &mtp_head.fc_emb);
    layer_weights.appendLinearArrays(vec, &mtp_head.fc_hid);
    appendStructArrays(vec, &mtp_head.mixer);
    try mlx.check(mlx.mlx_eval(vec));
}

/// The head's PER-REQUEST half. Every request owns one and installs it on the
/// module (`qwen4MtpActivate`) before any head operation; the module's own copy
/// is whatever the last owner swapped out.
pub const Qwen4MtpState = qwen4_state.Qwen4MtpState;

pub fn qwen4MtpLiveState(st: *Qwen4MtpState) Qwen4MtpLive {
    return .{
        .cache = &st.cache,
        .entry = &st.entry,
        .seq_offset = &st.seq_offset,
        .pos_base = &st.pos_base,
        .qsa_marks = &st.qsa_marks,
    };
}

pub fn qwen4MtpLiveModule(m: *Qwen4Mtp) Qwen4MtpLive {
    return .{
        .cache = &m.cache,
        .entry = &m.entry,
        .seq_offset = &m.seq_offset,
        .pos_base = &m.pos_base,
        .qsa_marks = &m.qsa_marks,
    };
}

/// A fresh, empty per-request head state (what `qwen4MtpReset` leaves behind).
pub fn qwen4MtpStateNew(self: *Trunk) !Qwen4MtpState {
    const m = &(qwen4_state.of(self).mtp orelse return error.NoMtpHead);
    // Build a clean entry carrying only `qsa_ratio`: `m.entry` holds whichever slot is currently active, so copying
    // it would leak that slot's `qsa_reserve_rows` / `qsa_end_rows` (and any future per-request fields) into the new one.
    const entry: SSMCacheEntry = .{
        .conv_state = .{ .ctx = null },
        .ssm_state = .{ .ctx = null },
        .initialized = false,
        .qsa_ratio = m.entry.qsa_ratio,
    };
    const cache = try KVCache.initWithConfig(self.allocator, self.config.num_hidden_layers + 1, m.cache.config);
    return .{ .cache = cache, .entry = entry };
}

pub fn qwen4MtpSwapState(m: *Qwen4Mtp, st: *Qwen4MtpState) void {
    std.mem.swap(KVCache, &m.cache, &st.cache);
    std.mem.swap(SSMCacheEntry, &m.entry, &st.entry);
    std.mem.swap(usize, &m.seq_offset, &st.seq_offset);
    std.mem.swap(QsaHeadMarkSet, &m.qsa_marks, &st.qsa_marks);
    std.mem.swap(c_int, &m.pos_base, &st.pos_base);
}

/// Install `st` as the head's live state (swapping the previous owner's out). Idempotent.
pub fn qwen4MtpActivate(self: *Trunk, st: *Qwen4MtpState) void {
    const m = &(qwen4_state.of(self).mtp orelse return);
    if (qwen4_state.ofConst(self).mtp_owner == st) return;
    if (qwen4_state.of(self).mtp_owner) |prev| qwen4MtpSwapState(m, prev);
    qwen4MtpSwapState(m, st);
    qwen4_state.of(self).mtp_owner = st;
}

/// Take `st` back off the module before it is freed.
pub fn qwen4MtpRelease(self: *Trunk, st: *Qwen4MtpState) void {
    const m = &(qwen4_state.of(self).mtp orelse return);
    if (qwen4_state.ofConst(self).mtp_owner != st) return;
    qwen4MtpSwapState(m, st);
    qwen4_state.of(self).mtp_owner = null;
}

/// Reset the MTP head's per-request state (KV, indexer keys, position).
pub fn qwen4MtpReset(self: *Trunk) !void {
    const m = &(qwen4_state.of(self).mtp orelse return);
    const wide: ?core.Wide = if (qwen4_state.ofConst(self).plans != null) core.widePhase() else null;
    defer if (wide) |w| w.end();
    // A head reset inside a request keeps the request's end bound, while resetting the physical
    // reservation back to initial decode slack so an empty head never re-allocates peak history.
    const requested = m.cache.request_bound;
    const history = m.cache.history_reserve;
    const asked = m.cache.hold();
    try m.cache.reinit(self.config.num_hidden_layers + 1, m.cache.config);
    const reset_reserve: u64 = if (asked) |h| blk: {
        const base_res = @max(history, h.reserve);
        break :blk if (requested)
            @min(if (base_res > 0) base_res else h.end, trunk_mod.Hold.INITIAL_DECODE_SLACK)
        else
            base_res;
    } else 0;
    if (asked) |h| {
        if (requested) {
            const offload_rt = qwen4_state.ofConst(self).kv_offload;
            const local_only = if (offload_rt) |rt| rt.mtp_layer_ord == null else false;
            const dense_limit: usize = if (!local_only and offload_rt != null and self.config.indexer_budget > 0)
                @as(usize, self.config.indexer_budget) + @as(usize, @max(self.config.indexer_compress_ratio, 1))
            else
                0;
            m.cache.bindRequest(.{ .reserve = reset_reserve, .end = h.end }, dense_limit);
        } else {
            m.cache.history_reserve = @intCast(reset_reserve);
            m.cache.reserve(@intCast(h.reserve));
            m.cache.bound(@intCast(h.end));
        }
    }
    trunk_mod.ssm_cache.ssmFreeFixed(&m.entry);
    ssmFreeQsaState(&m.entry);
    m.qsa_marks.deinit();
    mlx.engine.trim();
    m.seq_offset = 0;
    m.pos_base = -1;
    if (asked) |h| {
        if (qwen4_state.ofConst(self).plans != null) {
            var live = qwen4MtpLiveModule(m);
            try qwen4_store.reserveMtpLive(self, &live, @intCast(reset_reserve));
        } else {
            qwen4_qsa_state.reserveQsaHistory((&m.entry)[0..1], .{ .reserve = reset_reserve, .end = h.end });
        }
    }
}

pub fn qwen4MtpResetOwned(self: *Trunk, enable_mtp: bool) void {
    if (enable_mtp and qwen4_state.ofConst(self).mtp_owner == null) qwen4MtpReset(self) catch {};
}

/// Re-creates the head cache under the chosen scheme with the HEAD's own geometry
/// (layers + 1, its key head dim). Acceptance measured within noise of dense at
/// 4k-128k; 960 B/token saved with MTP on.
pub fn qwen4MtpApplyKvQuant(self: *Trunk, trunk: KVQuantConfig) !void {
    const m = &(qwen4_state.of(self).mtp orelse return);
    const cfg = qwen4MtpHeadKvConfig(trunk);
    const n_layers: u32 = self.config.num_hidden_layers + 1;
    if (std.meta.eql(m.cache.config, cfg) and m.cache.entries.len == n_layers) return;
    try m.cache.reinit(n_layers, cfg);
}

/// Record the head's QSA leftover at `row`, the trunk's checkpoint position in the head's
/// own row space (absolute minus the head's base): a warm restore clamps the head to
/// exactly that row, by then a whole generated tail below its ring. A head that is not at
/// `row` — one whose history window skipped these chunks — marks nothing. Best effort; a
/// missing mark is a blind head, never a wrong one.
pub fn qwen4MtpMarkQsaLeftover(self: *Trunk, row: usize) !void {
    const wide: ?core.Wide = if (qwen4_state.ofConst(self).plans != null) core.widePhase() else null;
    defer if (wide) |w| w.end();
    const m = &(qwen4_state.of(self).mtp orelse return);
    if (row != m.seq_offset) return;
    const pos: c_int = @intCast(m.seq_offset);
    const ratio = @max(m.entry.qsa_ratio, 1);
    // An aligned position needs no rows at all: the pooled bank is the whole history there.
    if (pos == 0 or @mod(pos, ratio) == 0 or m.entry.aux_state.ctx == null) return;
    const rows = try qsaLeftoverAt(m.entry.aux_state, qsaHistoryRows(&m.entry), pos, ratio, self.s);
    if (rows.ctx == null) return;
    errdefer _ = mlx.mlx_array_free(rows);
    // The copy is lazy and its parent is the ring the next append rewrites.
    {
        const vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(vec);
        _ = mlx.mlx_vector_array_append_value(vec, rows);
        try mlx.check(mlx.mlx_eval(vec));
    }
    m.qsa_marks.put(pos, rows);
}

/// The marks a commit stores beside the head's QSA half.
pub fn qwen4MtpMarks(self: *const Trunk) []const QsaHeadMark {
    if (qwen4_state.ofConst(self).mtp) |*m| return m.qsa_marks.slice();
    return &.{};
}

/// MTP draft logits: `stream_prev` `[B,S,hc*H]` is the trunk's pre-mixer
/// stream at positions p.., `token_ids` `[B,S]` the tokens at p+1.., and
/// `pos_offset` = p+1 of the first row (the draft query's own position).
/// Returns `[B,S,V]` logits for positions p+2... Caller frees.
/// `logits` is the last-row projection (null unless `.all_rows`/`.last_row`),
/// `stream` the pre-mixer hyper-connection stream the next chain step reads,
/// and `mixed` the MIXER output — the vector the lm_head consumes — which
/// only `.mixed_last_row` fills. The three are distinct spaces: `stream` is
/// `[B,S,hc*H]`, `mixed` is `[B,1,H]`, and handing the wrong one to the
/// lm_head is a silent shape error, not a wrong answer.
pub const Qwen4MtpOut = qwen4_state.Qwen4MtpOut;

/// Owns the rows built so far, so a failure part-way frees exactly them.
pub const Qwen4MtpOutBuf = struct {
    items: []Qwen4MtpOut,
    built: usize = 0,
    allocator: std.mem.Allocator,

    pub fn init(allocator: std.mem.Allocator, n: usize) !Qwen4MtpOutBuf {
        return .{ .items = try allocator.alloc(Qwen4MtpOut, n), .allocator = allocator };
    }

    pub fn deinit(self: *Qwen4MtpOutBuf) void {
        for (self.items[0..self.built]) |o| {
            if (o.logits.ctx != null) _ = mlx.mlx_array_free(o.logits);
            if (o.stream.ctx != null) _ = mlx.mlx_array_free(o.stream);
            if (o.mixed.ctx != null) _ = mlx.mlx_array_free(o.mixed);
        }
        self.allocator.free(self.items);
    }

    pub fn abandon(self: *Qwen4MtpOutBuf) []Qwen4MtpOut {
        return self.items;
    }
};

/// What `qwen4MtpForward` owes its caller past the head's own layer. The
/// mixer read + the 248320-wide lm_head run over whatever rows `stream`
/// carries, so a caller that consumes ONE row says so instead of paying
/// for `S` of them and slicing (the merged history step after a partial
/// accept is `1 + accepted` rows wide, of which the drafter wants the
/// last).
pub const Qwen4MtpProject = qwen4_state.Qwen4MtpProject;

/// Shrink the MTP head's pooled QSA bank to its live rows so committing a short reply
/// does not pin the full pre-reserved capacity buffer in the prefix cache
/// (`KVCache.shrinkToRows` is the KV's half, `commitQsaHistoryToLatest` the trunk's).
pub fn qwen4MtpShrinkToRows(self: *Trunk) !void {
    const m = &(qwen4_state.of(self).mtp orelse return);
    const e = &m.entry;
    if (e.qsa_pooled.ctx == null) return;
    const qa = qwen4_qsa_state.qsaAccel(e);
    const ps = mlx.getShape(e.qsa_pooled);
    if (ps.len < 2 or ps[1] <= 0) {
        _ = mlx.mlx_array_free(e.qsa_pooled);
        e.qsa_pooled = .{ .ctx = null };
        qa.pooled_buf.deinit();
        qa.pooled_buf = .none;
        qa.pooled_blocks = 0;
        return;
    }
    const has_slack = if (mlx.engine.isOurs(e.qsa_pooled))
        core.of(e.qsa_pooled).store.len > core.of(e.qsa_pooled).nbytes()
    else if (qa.pooled_buf.array.ctx != null) blk: {
        const bs = mlx.getShape(qa.pooled_buf.array);
        break :blk bs.len >= 2 and bs[1] > ps[1];
    } else true;
    if (!has_slack) return;
    const owned_wide = mlx.engine.widePhase();
    defer owned_wide.end();
    const own = blk: {
        var cut = try mlx_pages.cutBuffer(e.qsa_pooled, self.s);
        errdefer cut.deinit();
        try mlx.check(mlx.mlx_array_eval(cut.array));
        break :blk cut.array;
    };
    _ = mlx.mlx_array_free(e.qsa_pooled);
    e.qsa_pooled = own;
    qa.pooled_buf.deinit();
    qa.pooled_buf = .none;
    try mlx_pages.settleGrown(self.s);
}

/// Truncate the head's committed history to `len` rows.
pub fn qwen4MtpTruncate(self: *Trunk, len: usize) !void {
    const m = &(qwen4_state.of(self).mtp orelse return);
    var live = qwen4MtpLiveModule(m);
    try qwen4MtpTruncateLive(self, &live, len);
}

pub fn qwen4MtpTruncateOn(self: *Trunk, st: *Qwen4MtpState, len: usize) !void {
    var live = qwen4MtpLiveState(st);
    try qwen4MtpTruncateLive(self, &live, len);
}

const PreparedQsaTruncate = struct {
    aux: mlx.mlx_array = .{ .ctx = null },
    key_rows: c_int = 0,
    hist_rows: c_int = 0,
    pooled: mlx.mlx_array = .{ .ctx = null },
    pooled_blocks: c_int = 0,

    fn deinit(self: *const PreparedQsaTruncate) void {
        if (self.aux.ctx != null) _ = mlx.mlx_array_free(self.aux);
        if (self.pooled.ctx != null) _ = mlx.mlx_array_free(self.pooled);
    }

    fn commit(self: PreparedQsaTruncate, entry: *SSMCacheEntry) void {
        const prev = qwen4_qsa_state.qsaAccelConst(entry);
        const saved_bound = prev.offload_bound;
        const saved_ctx = prev.offload_ctx;
        const saved_vt = prev.offload_vt;
        const saved_slot = prev.offload_slot;
        const saved_ord = prev.offload_ord;
        if (saved_bound) {
            const qa_pre = qwen4_qsa_state.qsaAccel(entry);
            qa_pre.offload_bound = false;
            qa_pre.offload_ctx = null;
            qa_pre.offload_vt = null;
        }
        ssmFreeQsaState(entry);
        const qa = qwen4_qsa_state.qsaAccel(entry);
        if (saved_bound) qa.bindOffload(saved_ctx.?, saved_vt.?, saved_slot, saved_ord);
        entry.aux_state = self.aux;
        qa.key_rows = self.key_rows;
        entry.qsa_hist_rows = self.hist_rows;
        entry.qsa_pooled = self.pooled;
        qa.pooled_blocks = self.pooled_blocks;
    }
};

pub fn qwen4MtpTruncateLive(self: *Trunk, live: *Qwen4MtpLive, len: usize) !void {
    if (len >= live.seq_offset.*) return;
    const has_qsa = live.entry.aux_state.ctx != null or live.entry.qsa_pooled.ctx != null;
    if (len == 0 or !has_qsa) {
        try live.cache.truncate(len, self.s);
        if (len == 0 and has_qsa) {
            ssmFreeQsaState(live.entry);
        } else {
            try qwen4_qsa_state.qsaAccelConst(live.entry).truncateOffload(len);
        }
        live.qsa_marks.dropAbove(@intCast(len));
        live.seq_offset.* = len;
        return;
    }
    const keep: c_int = @intCast(len);
    if (try qwen4_qsa_state.qsaPrepareResliceToKeep(live.entry, keep, self.s)) |prep| {
        errdefer prep.deinit();
        try live.cache.truncate(len, self.s);
        qwen4_qsa_state.qsaCommitReslice(live.entry, prep, self.s);
    } else {
        const prep = try prepareQsaTruncateFallback(live, keep, self.s);
        errdefer prep.deinit();
        try live.cache.truncate(len, self.s);
        prep.commit(live.entry);
    }
    try qwen4_qsa_state.qsaAccelConst(live.entry).truncateOffload(len);
    live.qsa_marks.dropAbove(keep);
    live.seq_offset.* = len;
}

fn prepareQsaTruncateFallback(live: *const Qwen4MtpLive, keep: c_int, s: mlx.mlx_stream) !PreparedQsaTruncate {
    if (live.entry.aux_state.ctx == null) {
        const ratio = @max(live.entry.qsa_ratio, 1);
        if (@mod(keep, ratio) != 0) return prepareTruncateToMarkLive(live, keep, s);
        return prepareCompletePooledPrefix(live, keep, s);
    }
    const hist = qsaHistoryRows(live.entry);
    const drop_tail = hist - keep;
    const ks = mlx.getShape(live.entry.aux_state);
    const new_held = ks[1] - drop_tail;
    if (new_held < @mod(keep, @max(live.entry.qsa_ratio, 1))) {
        return prepareTruncateToMarkLive(live, keep, s);
    }
    const start = [_]c_int{ 0, 0, 0 };
    const stop = [_]c_int{ ks[0], new_held, ks[2] };
    const strides = [_]c_int{ 1, 1, 1 };
    var view = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(view);
    try mlx.check(mlx.mlx_slice(&view, live.entry.aux_state, &start, 3, &stop, 3, &strides, 3, s));
    const owned = try materializedOwnedCopy(s, view);
    errdefer _ = mlx.mlx_array_free(owned);
    const next_pooled = try prepareTruncatedPooled(live.entry.qsa_pooled, keep, live.entry.qsa_ratio, s);
    return .{
        .aux = owned,
        .key_rows = new_held,
        .hist_rows = keep,
        .pooled = next_pooled,
        .pooled_blocks = if (next_pooled.ctx != null) mlx.getShape(next_pooled)[1] else 0,
    };
}

fn prepareTruncateToMarkLive(live: *const Qwen4MtpLive, keep: c_int, s: mlx.mlx_stream) !PreparedQsaTruncate {
    const want_lv = @mod(keep, @max(live.entry.qsa_ratio, 1));
    var rows: mlx.mlx_array = .{ .ctx = null };
    errdefer if (rows.ctx != null) {
        _ = mlx.mlx_array_free(rows);
    };
    if (want_lv > 0) {
        const marked = live.qsa_marks.find(keep) orelse return error.MtpHeadQsaRingGap;
        if (mlx.getShape(marked)[1] != want_lv) return error.MtpHeadQsaRingGap;
        rows = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_array_set(&rows, marked));
    }
    var prep = try prepareCompletePooledPrefix(live, keep, s);
    prep.aux = rows;
    prep.key_rows = want_lv;
    return prep;
}

fn prepareCompletePooledPrefix(live: *const Qwen4MtpLive, keep: c_int, s: mlx.mlx_stream) !PreparedQsaTruncate {
    const next_pooled = try prepareTruncatedPooled(live.entry.qsa_pooled, keep, live.entry.qsa_ratio, s);
    errdefer if (next_pooled.ctx != null) {
        _ = mlx.mlx_array_free(next_pooled);
    };
    const want_blocks = qwen4_qsa_state.keptPooledBlocks(keep, live.entry.qsa_ratio);
    const got_blocks: c_int = if (next_pooled.ctx != null) mlx.getShape(next_pooled)[1] else 0;
    if (got_blocks < want_blocks) return error.MtpHeadQsaRingGap;
    return .{ .hist_rows = keep, .pooled = next_pooled, .pooled_blocks = got_blocks };
}

/// The pooled bank clamped to the blocks `keep` completes. The shared snapshot's bank is
/// read-only here: when blocks actually drop, slice the kept prefix through a READ-ONLY VIEW
/// and materialize exactly those rows ONCE (`#1654`); the previous detach-copy-then-truncate
/// passed over the whole (mostly dead) bank before copying its prefix again — two full
/// allocations and GPU passes per rollback/adopt clamp of the MTP head's QSA history. With no
/// block dropping, a single owned detach is what the caller needs.
fn prepareTruncatedPooled(pooled: mlx.mlx_array, keep: c_int, ratio: c_int, s: mlx.mlx_stream) !mlx.mlx_array {
    if (pooled.ctx == null) return .{ .ctx = null };
    const ps = mlx.getShape(pooled);
    const keep_blocks = qwen4_qsa_state.keptPooledBlocks(keep, ratio);
    if (keep_blocks >= ps[1]) {
        var next = mlx.mlx_array_new();
        errdefer if (next.ctx != null) {
            _ = mlx.mlx_array_free(next);
        };
        try mlx.check(mlx.mlx_array_set(&next, pooled));
        return next;
    }
    if (keep_blocks <= 0) return .{ .ctx = null };
    const start = [_]c_int{ 0, 0, 0 };
    const stop = [_]c_int{ ps[0], keep_blocks, ps[2] };
    const strides = [_]c_int{ 1, 1, 1 };
    var view = mlx.mlx_array_new();
    errdefer if (view.ctx != null) {
        _ = mlx.mlx_array_free(view);
    };
    try mlx.check(mlx.mlx_slice(&view, pooled, &start, 3, &stop, 3, &strides, 3, s));
    const owned = try materializedOwnedCopy(s, view);
    _ = mlx.mlx_array_free(view);
    view = .{ .ctx = null };
    return owned;
}

/// Adopt a committed head history from the prefix cache: the head's KV plus the QSA aux
/// entry it is only valid with, trimmed to `want` rows. Any failure resets the head to blank.
pub fn qwen4MtpAdopt(
    self: *Trunk,
    kv_snap: *const KVCacheSnapshot,
    aux: *const SSMCacheEntrySnapshot,
    marks: []const QsaHeadMark,
    pos_base: c_int,
    want: usize,
) !void {
    const m = &(qwen4_state.of(self).mtp orelse return error.NoMtpHead);
    if (kv_snap.step > 0 and pos_base < 0) return error.MtpHeadInvalidOrigin;
    // The head's row count IS its cache's step (`qwen4MtpAdvance`).
    if (m.cache.step != m.seq_offset) return error.MtpHeadStepGap;
    // A history that is not exactly as long as the KV is not adoptable at any length.
    if (aux.aux_state.ctx == null and aux.qsa_pooled.ctx == null) return error.MtpHeadNoQsaHistory;
    const hist: c_int = if (aux.qsa_rows > 0) aux.qsa_rows else blk: {
        if (aux.aux_state.ctx == null) break :blk 0;
        const sh = mlx.getShape(aux.aux_state);
        break :blk if (sh.len >= 2) sh[1] else 0;
    };
    if (hist != @as(c_int, @intCast(kv_snap.step))) return error.MtpHeadQsaHistoryGap;
    errdefer qwen4MtpReset(self) catch {};
    const wide: ?core.Wide = if (qwen4_state.ofConst(self).plans != null) core.widePhase() else null;
    defer if (wide) |w| w.end();
    try m.cache.restore(kv_snap);
    // `ssmRestore` replaces the aux state, so a stale history cannot survive.
    try ssmRestore(&m.entry, aux, self.s);
    // Same discipline for the marks: the clamp below reads the committed set, never a
    // previous request's.
    m.qsa_marks.deinit();
    m.qsa_marks = QsaHeadMarkSet.share(marks);
    m.seq_offset = kv_snap.step;
    m.pos_base = pos_base;
    // Unconditional clamp: a snapshot's buffer can be longer than the matched prefix.
    try qwen4MtpTruncate(self, want);
    if (m.seq_offset != want) return error.MtpHeadTrimGap;
}

/// Commit a forward's `seq_len` rows to the head's own bookkeeping: `KVCache.update`
/// advances `step` only at layer 0, and the head's layer is `num_hidden_layers`. Without
/// this the committed snapshot's step disagreed with its QSA history and every restore declined.
pub fn qwen4MtpAdvance(cache: *KVCache, seq_offset: *usize, seq_len: c_int) void {
    seq_offset.* += @intCast(seq_len);
    cache.step = seq_offset.*;
}

/// `mrope_ctx` (image turns): the head's rows sit at ABSOLUTE positions
/// `pos_base + seq_offset ..`, so its attention + QSA indexer read the
/// slot's 3-D table there (prompt rows spanning the image) and the
/// scalar `offset + delta` past it — the same two arms as the trunk.
pub fn qwen4MtpForward(self: *Trunk, stream_prev: mlx.mlx_array, token_ids_in: mlx.mlx_array, pos_offset: c_int, mrope_ctx: ?mrope.PositionContext, project: Qwen4MtpProject) !Qwen4MtpOut {
    const m = &(qwen4_state.of(self).mtp orelse return error.NoMtpHead);
    var live = qwen4MtpLiveModule(m);
    return qwen4MtpForwardLive(self, m, &live, stream_prev, token_ids_in, pos_offset, mrope_ctx, project);
}

pub fn qwen4MtpForwardOn(self: *Trunk, st: *Qwen4MtpState, stream_prev: mlx.mlx_array, token_ids_in: mlx.mlx_array, pos_offset: c_int, mrope_ctx: ?mrope.PositionContext, project: Qwen4MtpProject) !Qwen4MtpOut {
    const m = &(qwen4_state.of(self).mtp orelse return error.NoMtpHead);
    var live = qwen4MtpLiveState(st);
    return qwen4MtpForwardLive(self, m, &live, stream_prev, token_ids_in, pos_offset, mrope_ctx, project);
}

pub const Qwen4MtpBatchRow = qwen4_state.Qwen4MtpBatchRow;

pub fn mtpHeadRowsFit(widths: []const c_int, hc: u32) bool {
    if (widths.len == 0 or widths.len > 16 or hc == 0) return false;
    for (widths) |width| if (width != 1) return false;
    return true;
}

pub fn mtpPadSeq(self: *Trunk, arr: mlx.mlx_array, want: c_int) !mlx.mlx_array {
    const sh = mlx.getShape(arr);
    if (sh[1] == want) {
        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_array_set(&out, arr));
        return out;
    }
    const high = [_]c_int{want - sh[1]};
    const z = try mlx.newInt(0);
    defer _ = mlx.mlx_array_free(z);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_pad(&out, arr, &[_]c_int{1}, 1, &[_]c_int{0}, 1, &high, 1, z, "constant", self.s));
    return out;
}

pub fn mtpHeadForceBatched() bool {
    return qwen4_common.mtp_head_force_batched_override orelse false;
}

fn mixedOffloadRows(cfg: *const trunk_mod.ModelConfig, rows: []const Qwen4MtpBatchRow, seqs: []const c_int) bool {
    const mtp_layer: u32 = cfg.num_hidden_layers;
    const first = qwen4_attn.needsOffloadAt(cfg, &rows[0].st.entry, mtp_layer, rows[0].st.seq_offset, @intCast(@max(seqs[0], 0)));
    for (rows[1..], seqs[1..]) |r, sq| {
        if (qwen4_attn.needsOffloadAt(cfg, &r.st.entry, mtp_layer, r.st.seq_offset, @intCast(@max(sq, 0))) != first) return true;
    }
    return false;
}

pub fn qwen4MtpForwardBatched(
    self: *Trunk,
    rows: []const Qwen4MtpBatchRow,
    project: Qwen4MtpProject,
    depth: u32,
) ![]Qwen4MtpOut {
    const m = &(qwen4_state.of(self).mtp orelse return error.NoMtpHead);
    if (rows.len == 0) return error.EmptyMtpBatch;
    if (rows.len > MAX_BATCH_ROWS) return error.MtpBatchTooWide;
    var any_mrope = false;
    var widths: [MAX_BATCH_ROWS]c_int = undefined;
    const narrow_max: c_int = qwen4_plan.narrowMaxRows(self);
    var any_wide = false;
    for (rows, 0..) |r, i| {
        const shape = mlx.getShape(r.stream);
        if (shape.len != 3) return error.MtpHeadStreamShape;
        widths[i] = shape[1];
        if (widths[i] > narrow_max) any_wide = true;
        if (r.mrope_ctx != null) any_mrope = true;
    }
    const fits = mtpHeadRowsFit(widths[0..rows.len], self.config.hc_count);
    const use_batch = fits and !any_mrope and (rows.len > 1 or mtpHeadForceBatched());
    if (!use_batch) {
        var buf = try Qwen4MtpOutBuf.init(self.allocator, rows.len);
        errdefer buf.deinit();
        for (rows, 0..) |r, i| {
            var live = qwen4MtpLiveState(r.st);
            buf.items[i] = try qwen4MtpForwardSlot(self, m, &live, r.stream, r.token_ids, r.pos_offset, r.mrope_ctx, project, i);
            buf.built = i + 1;
        }
        return buf.abandon();
    }
    const wide_was = self.wide_rows;
    self.wide_rows = rows.len > 1;
    defer self.wide_rows = wide_was;
    if (qwen4_state.ofConst(self).plans != null and plan_api.current().mode == .off) {
        for (rows, 0..) |r, i| {
            var live = qwen4MtpLiveState(r.st);
            try qwen4_store.reserveMtpLive(self, &live, live.seq_offset.* + @as(usize, @intCast(widths[i])));
        }
    }
    var ex = try qwen4_plan.beginExec(self, any_wide);
    errdefer qwen4_plan.abortExec(&ex);

    const Once = struct {
        var logged: bool = false;
    };
    if (!Once.logged) {
        Once.logged = true;
        log.info("[batched] mtp head engaged (slots={d} depth={d})\n", .{ rows.len, depth });
    }

    qwen4_common.qwen4_mtp_head_graphs += 1;
    self.fwd_gen +%= 1;
    const cfg = &self.config;
    const hc: c_int = @intCast(cfg.hc_count);
    const hidden: c_int = @intCast(cfg.hidden_size);
    const N: c_int = @intCast(rows.len);
    var buf = try Qwen4MtpOutBuf.init(self.allocator, rows.len);
    errdefer buf.deinit();
    {
        var seqs: [MAX_BATCH_ROWS]c_int = undefined;
        var s_max: c_int = 0;
        for (rows, 0..) |r, i| {
            const sh = mlx.getShape(r.stream);
            seqs[i] = sh[1];
            if (seqs[i] > s_max) s_max = seqs[i];
            if (r.st.seq_offset == 0) r.st.pos_base = r.pos_offset;
            if (r.pos_offset != r.st.pos_base + @as(c_int, @intCast(r.st.seq_offset))) return error.MtpPositionGap;
        }

        var tok_parts: [MAX_BATCH_ROWS]mlx.mlx_array = undefined;
        var str_parts: [MAX_BATCH_ROWS]mlx.mlx_array = undefined;
        for (tok_parts[0..rows.len], 0..) |*p, i| {
            p.* = .{ .ctx = null };
            str_parts[i] = .{ .ctx = null };
        }
        defer for (tok_parts[0..rows.len], 0..) |p, i| {
            if (p.ctx != null) _ = mlx.mlx_array_free(p);
            if (str_parts[i].ctx != null) _ = mlx.mlx_array_free(str_parts[i]);
        };
        for (rows, 0..) |r, i| {
            var tok2 = mlx.mlx_array_new();
            errdefer if (tok2.ctx != null) {
                _ = mlx.mlx_array_free(tok2);
            };
            try mlx.check(mlx.mlx_reshape(&tok2, r.token_ids, &[_]c_int{ 1, seqs[i] }, 2, self.s));
            tok_parts[i] = try mtpPadSeq(self, tok2, s_max);
            _ = mlx.mlx_array_free(tok2);
            tok2 = .{ .ctx = null };
            str_parts[i] = try mtpPadSeq(self, r.stream, s_max);
        }
        const token_ids = try Trunk.concatAxis0(self.s, tok_parts[0..rows.len]);
        defer _ = mlx.mlx_array_free(token_ids);
        const stream_prev = try Trunk.concatAxis0(self.s, str_parts[0..rows.len]);
        defer _ = mlx.mlx_array_free(stream_prev);

        const e = try self.embedding(token_ids);
        defer _ = mlx.mlx_array_free(e);
        const en = try self.rmsNorm(e, m.pre_norm_emb);
        defer _ = mlx.mlx_array_free(en);
        const ep = try self.mtpProjectionRows(en, &m.fc_emb, false);
        defer _ = mlx.mlx_array_free(ep);
        const hn = try self.rmsNorm(stream_prev, m.pre_norm_hidden);
        defer _ = mlx.mlx_array_free(hn);
        var hn4 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(hn4);
        try mlx.check(mlx.mlx_reshape(&hn4, hn, &[_]c_int{ N, s_max, hc, hidden }, 4, self.s));
        const hp = try self.mtpProjectionRows(hn4, &m.fc_hid, false);
        defer _ = mlx.mlx_array_free(hp);
        var ep4 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ep4);
        try mlx.check(mlx.mlx_reshape(&ep4, ep, &[_]c_int{ N, s_max, 1, hidden }, 4, self.s));
        var x4 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x4);
        try mlx.check(mlx.mlx_add(&x4, hp, ep4, self.s));
        var h = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(h);
        try mlx.check(mlx.mlx_reshape(&h, x4, &[_]c_int{ N, s_max, hc * hidden }, 3, self.s));

        var slot_ctxs: [MAX_BATCH_ROWS]ForwardCtx = undefined;
        var slot_ptrs: [MAX_BATCH_ROWS]*ForwardCtx = undefined;
        for (rows, 0..) |r, i| {
            slot_ctxs[i] = .{
                .cache = &r.st.cache,
                .moe_seq_offset = &r.st.seq_offset,
                .ssm_entries = null,
                .capture_hidden = null,
                .vision_embeddings = null,
                .arch_ctx = qwen4_state.ctxBox(.{ .qsa_entry = &r.st.entry, .qsa_pos_base = r.st.pos_base }),
            };
            slot_ptrs[i] = &slot_ctxs[i];
        }

        const li: u32 = cfg.num_hidden_layers;
        const lw = &m.layer;
        const fa = switch (lw.attn) {
            .full => |*w| w,
            .linear => return error.MtpLayerNotAttention,
        };

        var h_parts: [MAX_BATCH_ROWS]mlx.mlx_array = undefined;
        var mlp_mix: [MAX_BATCH_ROWS]mlx.mlx_array = undefined;
        var mlp_inj: [MAX_BATCH_ROWS]mlx.mlx_array = undefined;
        for (h_parts[0..rows.len], 0..) |*p, i| {
            p.* = .{ .ctx = null };
            mlp_mix[i] = .{ .ctx = null };
            mlp_inj[i] = .{ .ctx = null };
        }
        defer for (h_parts[0..rows.len], 0..) |p, i| {
            if (p.ctx != null) _ = mlx.mlx_array_free(p);
            if (mlp_mix[i].ctx != null) _ = mlx.mlx_array_free(mlp_mix[i]);
            if (mlp_inj[i].ctx != null) _ = mlx.mlx_array_free(mlp_inj[i]);
        };

        const equal_seq = for (seqs[1..rows.len]) |sq| {
            if (sq != seqs[0]) break false;
        } else true;
        // A short prompt may have no trunk slot to pair with an MTP slab. Keep
        // mixed eligibility on the per-slot attention path while joining the MLP.
        const mtp_offloaded = if (qwen4_state.ofConst(self).kv_offload) |rt| rt.mtp_layer_ord != null else false;
        const mixed_offload = mtp_offloaded and mixedOffloadRows(&self.config, rows, seqs[0..rows.len]);
        const batch_attn = equal_seq and rows.len > 1 and !mixed_offload and
            @import("../nax_gate.zig").verifyQmmNaxAvailable();

        var fused_mixer_h: mlx.mlx_array = .{ .ctx = null };
        defer if (fused_mixer_h.ctx != null) {
            _ = mlx.mlx_array_free(fused_mixer_h);
        };
        var fused_mix: ?qwen4_hc.HcRead = null;
        defer if (fused_mix) |*fm| fm.deinit();

        if (batch_attn) {
            var off_buf: [MAX_BATCH_ROWS]i32 = undefined;
            for (rows, 0..) |r, i| {
                off_buf[i] = r.st.pos_base + @as(c_int, @intCast(r.st.seq_offset));
            }
            const off_shape = [_]c_int{N};
            const rope_offset_arr = try mlx.newData(&off_buf, &off_shape, .int32);
            defer _ = mlx.mlx_array_free(rope_offset_arr);

            var scratch_off: usize = rows[0].st.seq_offset;
            var bctx: ForwardCtx = .{
                .cache = &rows[0].st.cache,
                .moe_seq_offset = &scratch_off,
                .ssm_entries = null,
                .capture_hidden = null,
                .vision_embeddings = null,
                .batch_slots = slot_ptrs[0..rows.len],
                .batch_rope_offsets = rope_offset_arr,
                .arch_ctx = qwen4_state.ctxBox(.{ .qsa_entry = &rows[0].st.entry, .qsa_pos_base = rows[0].st.pos_base }),
            };

            var pre = try qwen4_hc.hcRead(self, h, &lw.hc_attn.?, N, s_max);
            defer pre.deinit();
            const ao = try qwen4_attn.qwen4AttnWith(self, &bctx, pre.mixed, fa, &rows[0].st.entry, li, 0, 0, N, s_max, s_max > 1);
            defer _ = mlx.mlx_array_free(ao);

            var pending: ?HcPending = null;
            defer if (pending) |*pd| pd.deinit();
            try qwen4_hc.hcWriteOrDefer(self, &h, ao, pre.inj, N, s_max, lw.hc_mlp.?.inject_flat, &pending);

            var pre2 = try qwen4_hc.hcReadPending(self, &h, &lw.hc_mlp.?, N, s_max, &pending);
            defer pre2.deinit();

            const mo_all = switch (lw.mlp) {
                .moe => |*mw| try qwen4_moe.mtpMoeRows(self, pre2.mixed, mw),
                .dense => |*dw| try self.denseMLP(pre2.mixed, dw),
            };
            defer _ = mlx.mlx_array_free(mo_all);

            if (project != .none and s_max == 1) {
                // Keep the post-MLP stream + mixer read alive in one batched
                // pass so the projection below skips the slice/concat round trip.
                try qwen4_hc.hcWriteOrDefer(self, &h, mo_all, pre2.inj, N, 1, m.mixer.inject_flat, &pending);
                fused_mix = try qwen4_hc.hcReadPending(self, &h, &m.mixer, N, 1, &pending);
                fused_mixer_h = h;
                h = .{ .ctx = null };
            } else {
                h = try qwen4_hc.hcWrite(self, h, mo_all, pre2.inj, N, s_max);
                const hsh = mlx.getShape(h);
                for (0..rows.len) |i| {
                    const i_c: c_int = @intCast(i);
                    var h_i = mlx.mlx_array_new();
                    errdefer _ = mlx.mlx_array_free(h_i);
                    try mlx.check(mlx.mlx_slice(&h_i, h, &[_]c_int{ i_c, 0, 0 }, 3, &[_]c_int{ i_c + 1, s_max, hsh[2] }, 3, &[_]c_int{ 1, 1, 1 }, 3, self.s));
                    h_parts[i] = h_i;
                }
                _ = mlx.mlx_array_free(h);
                h = .{ .ctx = null };
            }
        } else {
            {
                const hsh = mlx.getShape(h);
                for (rows, 0..) |r, i| {
                    const i_c: c_int = @intCast(i);
                    var h_i = mlx.mlx_array_new();
                    errdefer _ = mlx.mlx_array_free(h_i);
                    try mlx.check(mlx.mlx_slice(&h_i, h, &[_]c_int{ i_c, 0, 0 }, 3, &[_]c_int{ i_c + 1, seqs[i], hsh[2] }, 3, &[_]c_int{ 1, 1, 1 }, 3, self.s));
                    var pre = try qwen4_hc.hcRead(self, h_i, &lw.hc_attn.?, 1, seqs[i]);
                    defer pre.deinit();
                    const ao = try qwen4_attn.qwen4AttnWith(self, slot_ptrs[i], pre.mixed, fa, &r.st.entry, li, @intCast(r.st.seq_offset), r.st.pos_base, 1, seqs[i], seqs[i] > 1);
                    defer _ = mlx.mlx_array_free(ao);
                    var slot_pending: ?HcPending = null;
                    defer if (slot_pending) |*pd| pd.deinit();
                    try qwen4_hc.hcWriteOrDefer(self, &h_i, ao, pre.inj, 1, seqs[i], lw.hc_mlp.?.inject_flat, &slot_pending);
                    const pre2 = try qwen4_hc.hcReadPending(self, &h_i, &lw.hc_mlp.?, 1, seqs[i], &slot_pending);
                    mlp_mix[i] = pre2.mixed;
                    mlp_inj[i] = pre2.inj;
                    h_parts[i] = h_i;
                }
            }
            _ = mlx.mlx_array_free(h);
            h = .{ .ctx = null };
            const mix_all = try Trunk.concatAxis0(self.s, mlp_mix[0..rows.len]);
            defer _ = mlx.mlx_array_free(mix_all);
            const mo_all = switch (lw.mlp) {
                .moe => |*mw| try qwen4_moe.mtpMoeRows(self, mix_all, mw),
                .dense => |*dw| try self.denseMLP(mix_all, dw),
            };
            defer _ = mlx.mlx_array_free(mo_all);
            const msh = mlx.getShape(mo_all);
            for (0..rows.len) |i| {
                const i_c: c_int = @intCast(i);
                var mo_i = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(mo_i);
                try mlx.check(mlx.mlx_slice(&mo_i, mo_all, &[_]c_int{ i_c, 0, 0 }, 3, &[_]c_int{ i_c + 1, seqs[i], msh[2] }, 3, &[_]c_int{ 1, 1, 1 }, 3, self.s));
                h_parts[i] = try qwen4_hc.hcWrite(self, h_parts[i], mo_i, mlp_inj[i], 1, seqs[i]);
            }
        }
        for (rows, 0..) |r, i| {
            qwen4MtpAdvance(&r.st.cache, &r.st.seq_offset, seqs[i]);
        }

        if (project == .none) {
            for (0..rows.len) |i| {
                var stream_keep = h_parts[i];
                h_parts[i] = .{ .ctx = null };
                errdefer _ = mlx.mlx_array_free(stream_keep);
                if (ex.plans) |p| try qwen4_plan.keepMtpStream(p, i, &stream_keep, self.s);
                buf.items[i] = .{ .logits = .{ .ctx = null }, .stream = stream_keep };
                buf.built = i + 1;
            }
        } else {
            const n_rows: c_int = @intCast(rows.len);
            var last_h: mlx.mlx_array = .{ .ctx = null };
            defer if (last_h.ctx != null) {
                _ = mlx.mlx_array_free(last_h);
            };
            var mix: qwen4_hc.HcRead = undefined;
            if (fused_mix) |*fm| {
                // Batched path already wrote + re-read the mixer stream for this
                // step; take ownership so the outer defers don't double-free.
                last_h = fused_mixer_h;
                fused_mixer_h = .{ .ctx = null };
                mix = fm.*;
                fused_mix = null;
            } else {
                var last_parts: [MAX_BATCH_ROWS]mlx.mlx_array = undefined;
                for (last_parts[0..rows.len]) |*p| p.* = .{ .ctx = null };
                defer for (last_parts[0..rows.len]) |p| {
                    if (p.ctx != null) _ = mlx.mlx_array_free(p);
                };
                for (0..rows.len) |i| {
                    var stream_i = h_parts[i];
                    h_parts[i] = .{ .ctx = null };
                    errdefer _ = mlx.mlx_array_free(stream_i);
                    const ssh = mlx.getShape(stream_i);
                    if ((project == .last_row or project == .mixed_last_row) and ssh[1] > 1) {
                        var last = mlx.mlx_array_new();
                        errdefer _ = mlx.mlx_array_free(last);
                        try mlx.check(mlx.mlx_slice(&last, stream_i, &[_]c_int{ 0, ssh[1] - 1, 0 }, 3, &[_]c_int{ 1, ssh[1], ssh[2] }, 3, &[_]c_int{ 1, 1, 1 }, 3, self.s));
                        _ = mlx.mlx_array_free(stream_i);
                        stream_i = last;
                    }
                    last_parts[i] = stream_i;
                }
                last_h = try Trunk.concatAxis0(self.s, last_parts[0..rows.len]);
                for (last_parts[0..rows.len]) |*part| {
                    if (part.ctx != null) _ = mlx.mlx_array_free(part.*);
                    part.* = .{ .ctx = null };
                }
                mix = try qwen4_hc.hcRead(self, last_h, &m.mixer, n_rows, 1);
            }
            if (mix.inj.ctx != null) _ = mlx.mlx_array_free(mix.inj);
            defer if (mix.mixed.ctx != null) {
                _ = mlx.mlx_array_free(mix.mixed);
            };
            var logits_all: mlx.mlx_array = .{ .ctx = null };
            defer if (logits_all.ctx != null) {
                _ = mlx.mlx_array_free(logits_all);
            };
            if (project != .mixed_last_row) {
                logits_all = try self.mtpProjectionRows(mix.mixed, &self.head.linear, true);
            }
            const lsh = if (logits_all.ctx != null) mlx.getShape(logits_all) else mlx.getShape(mix.mixed);
            for (0..rows.len) |i| {
                const i_c: c_int = @intCast(i);
                var stream_i = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(stream_i);
                try mlx.check(mlx.mlx_slice(&stream_i, last_h, &[_]c_int{ i_c, 0, 0 }, 3, &[_]c_int{ i_c + 1, 1, mlx.getShape(last_h)[2] }, 3, &[_]c_int{ 1, 1, 1 }, 3, self.s));
                if (project == .mixed_last_row) {
                    var mixed_i = mlx.mlx_array_new();
                    errdefer _ = mlx.mlx_array_free(mixed_i);
                    try mlx.check(mlx.mlx_slice(&mixed_i, mix.mixed, &[_]c_int{ i_c, 0, 0 }, 3, &[_]c_int{ i_c + 1, 1, mlx.getShape(mix.mixed)[2] }, 3, &[_]c_int{ 1, 1, 1 }, 3, self.s));
                    if (ex.plans) |p| {
                        try qwen4_plan.keepMtpStream(p, i, &stream_i, self.s);
                        try qwen4_plan.keepMtpMixed(p, i, &mixed_i, self.s);
                    }
                    buf.items[i] = .{ .logits = .{ .ctx = null }, .stream = stream_i, .mixed = mixed_i };
                } else {
                    var logits = mlx.mlx_array_new();
                    errdefer _ = mlx.mlx_array_free(logits);
                    try mlx.check(mlx.mlx_slice(&logits, logits_all, &[_]c_int{ i_c, 0, 0 }, 3, &[_]c_int{ i_c + 1, 1, lsh[lsh.len - 1] }, 3, &[_]c_int{ 1, 1, 1 }, 3, self.s));
                    if (ex.plans) |p| {
                        try qwen4_plan.keepMtpLogits(p, i, &logits, self.s);
                        try qwen4_plan.keepMtpStream(p, i, &stream_i, self.s);
                    }
                    buf.items[i] = .{ .logits = logits, .stream = stream_i };
                }
                buf.built = i + 1;
            }
        }
    }
    try qwen4_plan.endExec(&ex);
    return buf.abandon();
}

pub var mtp_pre_norm_emb_int8_calls: u64 = 0;

pub fn qwen4MtpForwardLive(self: *Trunk, m: *Qwen4Mtp, live: *Qwen4MtpLive, stream_prev: mlx.mlx_array, token_ids_in: mlx.mlx_array, pos_offset: c_int, mrope_ctx: ?mrope.PositionContext, project: Qwen4MtpProject) !Qwen4MtpOut {
    return qwen4MtpForwardSlot(self, m, live, stream_prev, token_ids_in, pos_offset, mrope_ctx, project, 0);
}

fn qwen4MtpForwardSlot(self: *Trunk, m: *Qwen4Mtp, live: *Qwen4MtpLive, stream_prev: mlx.mlx_array, token_ids_in: mlx.mlx_array, pos_offset: c_int, mrope_ctx: ?mrope.PositionContext, project: Qwen4MtpProject, slot_idx: usize) !Qwen4MtpOut {
    const in_seq: c_int = mlx.getShape(stream_prev)[1];
    if (qwen4_state.ofConst(self).plans != null and plan_api.current().mode == .off) {
        try qwen4_store.reserveMtpLive(self, live, live.seq_offset.* + @as(usize, @intCast(in_seq)));
    }
    const narrow_max: c_int = qwen4_plan.narrowMaxRows(self);
    const active_mrope_chunk = in_seq > 1 and if (mrope_ctx) |mc|
        mc.base + @as(usize, @intCast(@max(pos_offset, 0))) + @as(usize, @intCast(in_seq)) <= mc.total
    else
        false;
    var ex = try qwen4_plan.beginExec(self, in_seq > narrow_max or active_mrope_chunk);
    errdefer qwen4_plan.abortExec(&ex);
    const out: Qwen4MtpOut = blk: {
        qwen4_common.qwen4_mtp_head_graphs += 1;
        self.fwd_gen +%= 1; // per-forward QSA scratch key
        const cfg = &self.config;
        const hc: c_int = @intCast(cfg.hc_count);
        const hidden: c_int = @intCast(cfg.hidden_size);
        const shape = mlx.getShape(stream_prev);
        const batch: c_int = shape[0];
        const seq_len: c_int = shape[1];
        const is_prefill = seq_len > 1;
        if (live.seq_offset.* == 0) live.pos_base.* = pos_offset;
        if (pos_offset != live.pos_base.* + @as(c_int, @intCast(live.seq_offset.*))) return error.MtpPositionGap;

        var h = blk_in: {
            var token_ids = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(token_ids);
            try mlx.check(mlx.mlx_reshape(&token_ids, token_ids_in, &[_]c_int{ batch, seq_len }, 2, self.s));
            const e = try self.embedding(token_ids);
            defer _ = mlx.mlx_array_free(e);
            const ep = blk_ep: {
                if (trunk_mod.shared().linear_tap == null and batch > 0 and seq_len > 0) {
                    const rows: usize = @as(usize, @intCast(batch)) * @as(usize, @intCast(seq_len));
                    const lctx = self.linearCtx();
                    const plan = m.fc_emb.preQuantPlan(lctx, rows, hidden, mlx.mlx_array_dtype(e), false);
                    if (plan != .none) {
                        if (try plan.quantizeRmsNorm(self.s, e, m.pre_norm_emb, cfg.rms_norm_eps, false)) |qa| {
                            defer qa.deinit();
                            mtp_pre_norm_emb_int8_calls +%= 1;
                            const e_shape = [_]c_int{ batch, seq_len, hidden };
                            break :blk_ep (try m.fc_emb.applyPreQuant(lctx, qa, &e_shape)) orelse return error.PreQuantApplyFailed;
                        }
                    }
                }
                const en = try self.rmsNorm(e, m.pre_norm_emb);
                defer _ = mlx.mlx_array_free(en);
                break :blk_ep try self.qmatmul(en, &m.fc_emb);
            };
            defer _ = mlx.mlx_array_free(ep);
            const hn = try self.rmsNorm(stream_prev, m.pre_norm_hidden); // ONE rms over all hc*H
            defer _ = mlx.mlx_array_free(hn);
            const shape4 = [_]c_int{ batch, seq_len, hc, hidden };
            var hn4 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(hn4);
            try mlx.check(mlx.mlx_reshape(&hn4, hn, &shape4, 4, self.s));
            const hp = try self.qmatmul(hn4, &m.fc_hid);
            defer _ = mlx.mlx_array_free(hp);
            var ep4 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(ep4);
            try mlx.check(mlx.mlx_reshape(&ep4, ep, &[_]c_int{ batch, seq_len, 1, hidden }, 4, self.s));
            var x4 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(x4);
            try mlx.check(mlx.mlx_add(&x4, hp, ep4, self.s));
            var reshaped = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(reshaped);
            try mlx.check(mlx.mlx_reshape(&reshaped, x4, &[_]c_int{ batch, seq_len, hc * hidden }, 3, self.s));
            break :blk_in reshaped;
        };
        errdefer _ = mlx.mlx_array_free(h);

        var ctx: ForwardCtx = .{ .cache = live.cache, .moe_seq_offset = live.seq_offset, .ssm_entries = null, .capture_hidden = null, .vision_embeddings = null };
        if (mrope_ctx) |mc| {
            const q = qwen4_state.ctxOf(&ctx);
            q.mrope_pos = mc.pos;
            q.mrope_total = mc.total;
            q.mrope_delta = mc.delta;
            q.mrope_base = mc.base;
        }
        try beginMropeChunk(self, &ctx, @intCast(live.pos_base.* + @as(c_int, @intCast(live.seq_offset.*))), @intCast(seq_len), mlx.mlx_array_dtype(h));
        defer endMropeChunk(&ctx);
        const li: u32 = cfg.num_hidden_layers;
        const lw = &m.layer;
        var pending: ?HcPending = null;
        defer if (pending) |*pd| pd.deinit();
        {
            const fa = switch (lw.attn) {
                .full => |*f| f,
                .linear => return error.MtpLayerNotAttention,
            };
            const attn_plan = qwen4_attn.attnInputPreQuantPlan(self, fa, batch, seq_len, mlx.mlx_array_dtype(h));
            var did_attn_pq = false;
            if (attn_plan != .none) blk_mtp_attn_pq: {
                var pre_pq = (try qwen4_hc.hcReadPendingPreQuant(self, &h, &lw.hc_attn.?, batch, seq_len, &pending, attn_plan)) orelse break :blk_mtp_attn_pq;
                defer pre_pq.deinit();
                const attn_out = try qwen4_attn.qwen4AttnPreQuant(self, &ctx, &pre_pq.qa, fa, live.entry, li, @intCast(live.seq_offset.*), live.pos_base.*, batch, seq_len, is_prefill);
                defer _ = mlx.mlx_array_free(attn_out);
                try qwen4_hc.hcWriteOrDefer(self, &h, attn_out, pre_pq.inj, batch, seq_len, lw.hc_mlp.?.inject_flat, &pending);
                did_attn_pq = true;
            }
            if (!did_attn_pq) {
                var pre = try qwen4_hc.hcReadPending(self, &h, &lw.hc_attn.?, batch, seq_len, &pending);
                defer pre.deinit();
                const attn_out = try qwen4_attn.qwen4AttnWith(self, &ctx, pre.mixed, fa, live.entry, li, @intCast(live.seq_offset.*), live.pos_base.*, batch, seq_len, is_prefill);
                defer _ = mlx.mlx_array_free(attn_out);
                try qwen4_hc.hcWriteOrDefer(self, &h, attn_out, pre.inj, batch, seq_len, lw.hc_mlp.?.inject_flat, &pending);
            }
        }
        {
            const dense_plan: linear_mod.PreQuantPlan = if (lw.mlp == .dense and trunk_mod.shared().linear_tap == null and batch > 0 and seq_len > 0)
                Linear.sharedPreQuantPlan(self.linearCtx(), &.{ &lw.mlp.dense.gate, &lw.mlp.dense.up }, @as(usize, @intCast(batch)) * @as(usize, @intCast(seq_len)), hidden, mlx.mlx_array_dtype(h))
            else
                .none;
            var did_dense_pq = false;
            if (dense_plan != .none) blk_mtp_dense_pq: {
                var pre2_pq = (try qwen4_hc.hcReadPendingPreQuant(self, &h, &lw.hc_mlp.?, batch, seq_len, &pending, dense_plan)) orelse break :blk_mtp_dense_pq;
                defer pre2_pq.deinit();
                const mixed_shape = [_]c_int{ batch, seq_len, hidden };
                const mlp_out = try trunk_ops.denseMLPPreQuant(self, pre2_pq.qa.?, &mixed_shape, &lw.mlp.dense);
                defer _ = mlx.mlx_array_free(mlp_out);
                pre2_pq.qa.?.deinit();
                pre2_pq.qa = null;
                try qwen4_hc.hcWriteOrDefer(self, &h, mlp_out, pre2_pq.inj, batch, seq_len, .{ .ctx = null }, &pending);
                did_dense_pq = true;
            }
            if (!did_dense_pq) {
                var pre2 = try qwen4_hc.hcReadPending(self, &h, &lw.hc_mlp.?, batch, seq_len, &pending);
                defer pre2.deinit();
                const mlp_out = switch (lw.mlp) {
                    .moe => |*mw| try self.moeMLP(pre2.mixed, mw),
                    .dense => |*dw| try self.denseMLP(pre2.mixed, dw),
                };
                defer _ = mlx.mlx_array_free(mlp_out);
                try qwen4_hc.hcWriteOrDefer(self, &h, mlp_out, pre2.inj, batch, seq_len, .{ .ctx = null }, &pending);
            }
        }
        qwen4MtpAdvance(live.cache, live.seq_offset, seq_len);

        // History append wants the KV/QSA update and nothing else: at wide widths (`appendHistory`)
        // the caller immediately discards `stream`, so drop `h` inside the wide scope without a fixed copy.
        if (project == .none) {
            if (ex.plans != null and seq_len > narrow_max) {
                _ = mlx.mlx_array_free(h);
                h = .{ .ctx = null };
            } else {
                try qwen4_hc.hcFlush(self, &h, batch, seq_len, &pending);
                if (ex.plans) |p| {
                    try qwen4_plan.keepMtpStream(p, slot_idx, &h, self.s);
                }
            }
            break :blk .{ .logits = .{ .ctx = null }, .stream = h };
        }
        // Last-row-only: cut `h` HERE, so the mixer + lm_head see one row
        // instead of S. Same values as slicing the outputs afterwards.
        var out_seq: c_int = seq_len;
        if ((project == .last_row or project == .mixed_last_row) and seq_len > 1) {
            if (batch != 1) try qwen4_hc.hcFlush(self, &h, batch, seq_len, &pending);
            const hs = mlx.getShape(h);
            var h_last = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(h_last);
            try mlx.check(mlx.mlx_slice(
                &h_last,
                h,
                &[_]c_int{ 0, seq_len - 1, 0 },
                3,
                &[_]c_int{ hs[0], seq_len, hs[2] },
                3,
                &[_]c_int{ 1, 1, 1 },
                3,
                self.s,
            ));
            if (pending) |*pd| {
                const osh = mlx.getShape(pd.out);
                var out_last = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(out_last);
                try mlx.check(mlx.mlx_slice(&out_last, pd.out, &[_]c_int{ 0, seq_len - 1, 0 }, 3, &[_]c_int{ osh[0], seq_len, osh[2] }, 3, &[_]c_int{ 1, 1, 1 }, 3, self.s));
                const ish = mlx.getShape(pd.inj);
                var inj_last = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(inj_last);
                try mlx.check(mlx.mlx_slice(&inj_last, pd.inj, &[_]c_int{ 0, seq_len - 1, 0, 0 }, 4, &[_]c_int{ ish[0], seq_len, ish[2], ish[3] }, 4, &[_]c_int{ 1, 1, 1, 1 }, 4, self.s));
                _ = mlx.mlx_array_free(pd.out);
                _ = mlx.mlx_array_free(pd.inj);
                pd.out = out_last;
                pd.inj = inj_last;
            }
            _ = mlx.mlx_array_free(h);
            h = h_last;
            out_seq = 1;
        }

        const mix = try qwen4_hc.hcReadPending(self, &h, &m.mixer, batch, out_seq, &pending);
        if (mix.inj.ctx != null) _ = mlx.mlx_array_free(mix.inj);
        // Rerank draft: the mixer output IS the answer. Skipping
        // `lmHeadProject` here is the whole point — the 248320-wide 8-bit
        // projection is 675 MB, more than every other read in a draft step put
        // together, and a greedy draft only ever needed its argmax.
        if (project == .mixed_last_row) {
            var mixed_keep = mix.mixed;
            errdefer _ = mlx.mlx_array_free(mixed_keep);
            if (ex.plans) |p| {
                try qwen4_plan.keepMtpStream(p, slot_idx, &h, self.s);
                try qwen4_plan.keepMtpMixed(p, slot_idx, &mixed_keep, self.s);
            }
            break :blk .{ .logits = .{ .ctx = null }, .stream = h, .mixed = mixed_keep };
        }
        defer _ = mlx.mlx_array_free(mix.mixed);
        var logits = try self.lmHeadProject(mix.mixed, false);
        errdefer _ = mlx.mlx_array_free(logits);
        if (ex.plans) |p| {
            try qwen4_plan.keepMtpLogits(p, slot_idx, &logits, self.s);
            try qwen4_plan.keepMtpStream(p, slot_idx, &h, self.s);
        }
        break :blk .{ .logits = logits, .stream = h };
    };
    errdefer {
        if (out.logits.ctx != null) _ = mlx.mlx_array_free(out.logits);
        if (out.stream.ctx != null) _ = mlx.mlx_array_free(out.stream);
        if (out.mixed.ctx != null) _ = mlx.mlx_array_free(out.mixed);
    }
    try qwen4_plan.endExec(&ex);
    return out;
}

/// Build the qwen4_exp head's coarse rerank head. ONE-SHOT (`rerank_tried`
/// caches the refusal too) and infallible — false keeps the full-vocab
/// draft projection.
///
/// Called at LOAD (`model_load.doLoadOnInferenceThread`, the site both the
/// boot load and the `/v1/load` cold load route through), the sidecar
/// arm's `maybeBuildDraftRerank`-at-bind twin: a full `requantizeRows` of
/// the trunk lm_head plus a synchronous eval of its ~240 MB is a LOAD
/// cost, and inside the first request's draft chain it was first-token
/// latency on the inference thread with the stream drained mid-round.
pub fn qwen4BuildDraftRerank(self: *Trunk) !bool {
    const m = &(qwen4_state.of(self).mtp orelse return false);
    if (m.rerank_tried) return m.rerank != null;
    m.rerank_tried = true;
    const io = std.Io.Threaded.global_single_threaded.io();
    const t0 = std.Io.Timestamp.now(io, .awake);
    // The ONE env read: the built head carries its width from here on.
    var rc = (try mtp_mod.buildRerankCoarse(self.s, self, mtp_mod.rerankCoarseBits())) orelse return false;
    errdefer rc.deinit();
    try model_weights.ownInPlace(rc.q.w);
    try model_weights.ownInPlace(rc.q.s);
    try model_weights.ownInPlace(rc.q.b);
    mlx.engine.close();
    mlx.engine.trim();
    m.rerank = rc;
    const bytes = mtp_mod.rerankCoarseBytes(rc.rows, @intCast(self.config.hidden_size), rc.bits);
    const ms: u64 = @intCast(@divTrunc(t0.untilNow(io, .awake).nanoseconds, std.time.ns_per_ms));
    log.info(
        "[qwen4] MTP draft rerank: coarse lm_head {d}-bit ({d} MB, {d} ms) + exact top-32 rescoring\n",
        .{ rc.bits, bytes / (1024 * 1024), ms },
    );
    return true;
}

/// Is the qwen4_exp head's draft rerank available? A pure read once the
/// load-time build has run; the build is only reached here when it did
/// NOT (an offline path, a directly-constructed Trunk), and it is
/// one-shot either way.
pub fn qwen4DraftRerankReady(self: *Trunk) bool {
    const m = &(qwen4_state.of(self).mtp orelse return false);
    if (m.rerank_tried) return m.rerank != null;
    // A load builds it (`arch_state.buildDraftRerank`) and fails by a refusal there; this ask is off the load path.
    return qwen4BuildDraftRerank(self) catch false;
}

/// One greedy draft id from the mixer output `x` `[B,1,H]`. Shares the
/// sidecar head's scheme verbatim; a coarse-head absence or a shortlist
/// failure falls through to the full trunk-head readout, which is exactly
/// what this path replaced.
pub fn qwen4DraftSelect(self: *Trunk, x: mlx.mlx_array, suppress_mask: ?mlx.mlx_array) !mlx.mlx_array {
    const m = &(qwen4_state.of(self).mtp orelse return error.NoMtpHead);
    var ex = try qwen4_plan.beginExec(self, false);
    errdefer qwen4_plan.abortExec(&ex);
    var tok = (try mtp_mod.rerankSelect(self.s, self, &m.rerank, &m.rerank_logged, x, suppress_mask)) orelse
        try mtp_mod.fullReadoutArgmax(self.s, self, x, suppress_mask);
    errdefer _ = mlx.mlx_array_free(tok);
    if (ex.plans) |p| try qwen4_plan.keepInFixedSlice(&p.draft_tok_fixed, &p.draft_tok_turn, &tok, 1, self.s);
    try qwen4_plan.endExec(&ex);
    return tok;
}

/// The exact re-scored top-32 shortlist for a SAMPLED draft. Null = the
/// coarse head is unavailable and the caller falls back to a greedy draft.
pub fn qwen4DraftShortlist(self: *Trunk, x: mlx.mlx_array, suppress_mask: ?mlx.mlx_array) !?mtp_mod.Shortlist {
    const m = &(qwen4_state.of(self).mtp orelse return error.NoMtpHead);
    var ex = try qwen4_plan.beginExec(self, false);
    errdefer qwen4_plan.abortExec(&ex);
    var res = try mtp_mod.rerankShortlist(self.s, self, &m.rerank, &m.rerank_logged, x, suppress_mask);
    errdefer if (res) |*sl| sl.deinit();
    if (res) |*sl| try qwen4_plan.keepShortlist(self, sl);
    try qwen4_plan.endExec(&ex);
    return res;
}

/// Per-row exact re-scored shortlists for a batched SAMPLED draft step.
/// False = no coarse head; the caller drafts greedily instead.
pub fn qwen4DraftShortlistsBatched(
    self: *Trunk,
    x: mlx.mlx_array,
    suppress_mask: ?mlx.mlx_array,
    out: []mtp_mod.Shortlist,
) !bool {
    const m = &(qwen4_state.of(self).mtp orelse return error.NoMtpHead);
    var ex = try qwen4_plan.beginExec(self, false);
    errdefer qwen4_plan.abortExec(&ex);
    const ok = try mtp_mod.rerankShortlistsBatched(self.s, self, &m.rerank, &m.rerank_logged, x, suppress_mask, out);
    errdefer if (ok) for (out) |*sl| sl.deinit();
    if (ok) for (out) |*sl| try qwen4_plan.keepShortlist(self, sl);
    try qwen4_plan.endExec(&ex);
    return ok;
}

// `#1654`: the read-only-view clamp of the MTP head's pooled bank equals the previous
// detach-then-truncate result at every width (rollback/adopt correctness), allocates its
// output once, and keeps a full-length bank by detach alone.
test "qwen4 MTP head: pooled-bank clamp slices once and matches truncatePooled" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    const al = std.testing.allocator;

    // A pooled bank: [1, blocks, dim] rows with recognizable content (block b is all (b+1)*7).
    const ratio: c_int = 4;
    const blocks: c_int = 16;
    const dim: c_int = 8;
    var host: [128]f32 = undefined;
    const n_blocks: usize = @intCast(blocks);
    const n_dim: usize = @intCast(dim);
    for (0..n_blocks) |b| for (0..n_dim) |d| {
        host[b * n_dim + d] = @floatFromInt((b + 1) * 7);
    };
    const shape = [_]c_int{ 1, blocks, dim };
    const pooled = try mlx.newData(&host, &shape, .float32);
    defer _ = mlx.mlx_array_free(pooled);

    for ([_]c_int{ 0, 3, 4, 8, 15, 16, 64 }) |keep| {
        const got = try prepareTruncatedPooled(pooled, keep, ratio, s);
        defer if (got.ctx != null) {
            _ = mlx.mlx_array_free(got);
        };
        const want_blocks = qwen4_qsa_state.keptPooledBlocks(keep, ratio);
        if (want_blocks <= 0) {
            try std.testing.expect(got.ctx == null);
            continue;
        }
        const gsh = mlx.getShape(got);
        try std.testing.expectEqual(@as(usize, 3), gsh.len);
        try std.testing.expectEqual(want_blocks, gsh[1]);
        // Bit-parity against the reference: detach copy + materializing truncatePooled.
        var ref = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ref);
        try mlx.check(mlx.mlx_array_set(&ref, pooled));
        try truncatePooled(&ref, keep, ratio, s, true);
        if (want_blocks >= blocks) {
            // No block drops: a detach keeps the whole bank with exact value parity.
            try std.testing.expectEqual(blocks, gsh[1]);
        }
        var diff = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(diff);
        var abs = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(abs);
        var sum = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sum);
        try mlx.check(mlx.mlx_subtract(&diff, got, ref, s));
        try mlx.check(mlx.mlx_abs(&abs, diff, s));
        try mlx.check(mlx.mlx_sum(&sum, abs, false, s));
        const ts = @import("../test_support.zig");
        const total = try ts.evalToF32(al, sum, 1, s);
        defer al.free(total);
        try std.testing.expectEqual(@as(f32, 0), total[0]);
    }
}

pub fn qwen4DraftSelectBatched(self: *Trunk, x: mlx.mlx_array, suppress_mask: ?mlx.mlx_array) !mlx.mlx_array {
    const m = &(qwen4_state.of(self).mtp orelse return error.NoMtpHead);
    var ex = try qwen4_plan.beginExec(self, false);
    errdefer qwen4_plan.abortExec(&ex);
    var tok = (try mtp_mod.rerankSelectBatched(self.s, self, &m.rerank, &m.rerank_logged, x, suppress_mask)) orelse
        try mtp_mod.fullReadoutArgmax(self.s, self, x, suppress_mask);
    errdefer _ = mlx.mlx_array_free(tok);
    if (ex.plans) |p| try qwen4_plan.keepInFixedSlice(&p.draft_tok_fixed, &p.draft_tok_turn, &tok, @intCast(MAX_BATCH_ROWS), self.s);
    try qwen4_plan.endExec(&ex);
    return tok;
}

test "qwen4 MTP head: pooled-only truncate needs complete blocks and exact leftover rows" {
    try mlx.requireGpu();
    const t = std.testing;
    const expectError = @import("../test_expect.zig").expectError;
    var xfm = @import("../test_support.zig").testTrunk("qwen4_exp");
    xfm.s = mlx.gpuStream();
    xfm.allocator = t.allocator;

    for ([_]c_int{ 4, 1 }) |blocks| for ([_]usize{ 10, 8 }) |keep| {
        var st: Qwen4MtpState = .{
            .cache = try KVCache.init(t.allocator, 1),
            .seq_offset = 16,
            .entry = .{
                .conv_state = .{ .ctx = null },
                .ssm_state = .{ .ctx = null },
                .initialized = true,
                .qsa_ratio = 4,
                .qsa_hist_rows = 16,
            },
        };
        defer st.deinit();
        st.cache.step = 16;
        const e = &st.entry;
        const bank = [_]f32{ 1, 2, 3, 4 };
        e.qsa_pooled = try mlx.newData(&bank, &.{ 1, blocks, 1 }, .float32);
        qwen4_qsa_state.qsaAccel(e).pooled_blocks = blocks;
        if (keep == 10 and blocks == 4) {
            const original = e.qsa_pooled.ctx;
            try expectError(error.MtpHeadQsaRingGap, qwen4MtpTruncateOn(&xfm, &st, keep));
            try t.expectEqual(16, st.seq_offset);
            try t.expectEqual(16, st.cache.step);
            try t.expectEqual(16, e.qsa_hist_rows);
            try t.expect(e.aux_state.ctx == null and e.qsa_pooled.ctx == original);
            try t.expectEqual(4, mlx.getShape(e.qsa_pooled)[1]);
        }
        if (keep == 10) st.qsa_marks.put(10, try mlx.newData(&[_]f32{ 9, 10 }, &.{ 1, 2, 1 }, .float32));
        if (blocks == 1) {
            try expectError(error.MtpHeadQsaRingGap, qwen4MtpTruncateOn(&xfm, &st, keep));
            continue;
        }
        try qwen4MtpTruncateOn(&xfm, &st, keep);
        try t.expectEqual(keep, st.seq_offset);
        try t.expectEqual(keep, st.cache.step);
        try t.expectEqual(2, mlx.getShape(e.qsa_pooled)[1]);
        if (keep == 10) {
            try t.expect(e.aux_state.ctx != null);
            try t.expectEqual(2, mlx.getShape(e.aux_state)[1]);
        } else {
            try t.expect(e.aux_state.ctx == null);
        }
        try t.expect(qwen4_qsa_state.qsaEntrySatisfiesForward(e, @intCast(keep)));
    };
}

test "maybeQuantizeMtpFcQ8 skips pre-quantized and non-GPU inputs for both qwen4_exp and qwen4_moe" {
    const t = std.testing;
    const dummy_w = mlx.mlx_array{ .ctx = null };
    const dummy_sc = mlx.mlx_array{ .ctx = @ptrFromInt(16) };
    var owned: std.ArrayList(mlx.mlx_array) = .empty;
    defer owned.deinit(t.allocator);

    inline for (.{ "qwen4_exp", "qwen4_moe" }) |mt| {
        const cfg: ModelConfig = .{ .model_type = mt, .quant_group_size = 64 };
        // Already quantized (scales non-null): untouched.
        const r_pre = try maybeQuantizeMtpFcQ8(&cfg, dummy_w, dummy_sc, dummy_w, &owned, t.allocator, .{ .ctx = null });
        try t.expect(!r_pre.quantized);
        try t.expectEqual(@as(usize, 0), owned.items.len);

        // Non-GPU stream: untouched.
        const r_cpu = try maybeQuantizeMtpFcQ8(&cfg, dummy_w, dummy_w, dummy_w, &owned, t.allocator, .{ .ctx = null });
        try t.expect(!r_cpu.quantized);
        try t.expectEqual(@as(usize, 0), owned.items.len);
    }
}

test "Q8 MTP projections round trip both dense types, reject ragged rows and unwind ownership failure" {
    const api = @import("../tensor/api.zig");
    try api.requireGpu();
    const was = mlx.engine.setEnabled(true);
    defer @import("../test_support.zig").restoreEngine(was);
    const s = api.stream();
    const scope = api.enter(s);
    defer scope.end();
    const saved = test_fc_q8;
    defer test_fc_q8 = saved;
    test_fc_q8 = true;
    const t = std.testing;
    var owned: std.ArrayList(mlx.mlx_array) = .empty;
    defer {
        for (owned.items) |v| api.free(v);
        owned.deinit(t.allocator);
    }
    var vals: [192]f32 = undefined;
    for (&vals, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 64)) / 64 - 0.5;
    const src = try api.newData(&vals, &.{ 3, 64 }, .float32);
    defer api.free(src);
    inline for (.{ "qwen4_exp", "qwen4_moe" }, .{ mlx.mlx_dtype.bfloat16, mlx.mlx_dtype.float16 }) |mt, dt| {
        const cfg: ModelConfig = .{ .model_type = mt, .quant_group_size = 64 };
        const w = try api.astype(src, dt);
        defer api.free(w);
        const odd = try api.reshape(w, &.{ 64, 3 });
        defer api.free(odd);
        try t.expect(!(try maybeQuantizeMtpFcQ8(&cfg, odd, api.none, api.none, &owned, t.allocator, s)).quantized);
        var empty: std.ArrayList(mlx.mlx_array) = .empty;
        var fail = t.FailingAllocator.init(t.allocator, .{ .fail_index = 0 });
        try @import("../test_expect.zig").expectError(error.OutOfMemory, maybeQuantizeMtpFcQ8(&cfg, w, api.none, api.none, &empty, fail.allocator(), s));
        try t.expectEqual(0, empty.items.len);
        var weights = Weights.init(t.allocator);
        defer weights.deinit();
        const name = if (dt == .bfloat16) "fc_embedding" else "fc_hidden";
        try weights.map.put(try t.allocator.dupe(u8, name ++ ".weight"), try api.retain(w));
        const q = try loadMtpFc(name, &cfg, &weights, &owned, t.allocator, s);
        try t.expect(weights.get(name ++ ".weight") == null);
        try t.expect(q.quantized);
        const lin = try q.bind(&cfg);
        const params = lin.affine.solvedParams().?;
        try t.expectEqual(8, params.bits);
        try t.expectEqual(64, params.group_size);
        try t.expectEqualSlices(c_int, &.{ 3, 16 }, api.getShape(q.w));
        var out = mlx.mlx_array_new();
        defer api.free(out);
        try mlx.check(mlx.mlx_dequantize(&out, q.w, q.sc, q.bi, .{ .value = 64, .has_value = true }, .{ .value = 8, .has_value = true }, "affine", api.none, .{ .value = .float32, .has_value = true }, s));
        for (vals, try api.data(f32, out)) |want, got| try t.expectApproxEqAbs(want, got, 0.006);
    }
    try t.expectEqual(6, owned.items.len);
}
