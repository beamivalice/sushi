//! Tier 3 QSA orchestrator: Flash-Next indexer mask/block-selection forward path
//! (`qsaMask*`, `qsaSelectBlocks`, `qsaBatchedAttn`) and pooled-key RoPE caching.
//! Inside `src/qwen4/`, imports only Tiers 0-2 (`qwen4_qsa_{state,select,gather,attn}`) and `qwen4_common`.

const trunk_mod = @import("../trunk.zig");
const qwen4_qsa_attn = @import("qwen4_qsa_attn.zig");
const qwen4_qsa_state = @import("qwen4_qsa_state.zig");
const qwen4_qsa_select = @import("qwen4_qsa_select.zig");
const qwen4_qsa_gather = @import("qwen4_qsa_gather.zig");
const Trunk = trunk_mod.Trunk;
const std = @import("std");
const mlx = @import("../mlx.zig");
const qwen4_common = @import("qwen4_common.zig");
const testing = std.testing;
const test_support = @import("../test_support.zig");
const testTrunk = test_support.testTrunk;
const attn256MaxDiff = test_support.attn256MaxDiff;

const DenseKVView = trunk_mod.DenseKVView;
const FUSED256_MIN_Q_LEN = trunk_mod.FUSED256_MIN_Q_LEN;
const ForwardCtx = trunk_mod.ForwardCtx;
const FullAttnWeights = trunk_mod.FullAttnWeights;
const KVCache = trunk_mod.KVCache;
const ProfClock = trunk_mod.ProfClock;
const SSMCacheEntry = trunk_mod.SSMCacheEntry;
const diagEnvOnCached = trunk_mod.diagEnvOnCached;
const log = trunk_mod.log;
const qsaNaxOsOk = trunk_mod.qsaNaxOsOk;
const verifyQmmNaxAvailable = trunk_mod.verifyQmmNaxAvailable;
// Tier 0 (`qwen4_qsa_state`)
pub const OffloadVTable = qwen4_qsa_state.OffloadVTable;
pub const warmScatter = qwen4_qsa_state.warmScatter;
pub const scatterDense = qwen4_qsa_state.scatterDense;
pub const qsaAccel = qwen4_qsa_state.qsaAccel;
pub const qsaAccelConst = qwen4_qsa_state.qsaAccelConst;
const QsaArm = qwen4_qsa_state.QsaArm;
const qsaAppendKeys = qwen4_qsa_state.qsaAppendKeys;
const qsaAppendPooled = qwen4_qsa_state.qsaAppendPooled;
const qsaAttnKernelEnabled = qwen4_qsa_state.qsaAttnKernelEnabled;
const qsaEntrySatisfiesForward = qwen4_qsa_state.qsaEntrySatisfiesForward;
const qsaScoreOperand = qwen4_qsa_state.qsaScoreOperand;
// Tier 1a (`qwen4_qsa_select`)
const qsaAllBlocksVisible = qwen4_qsa_select.qsaAllBlocksVisible;
const qsaDumpQsaBlocks = qwen4_qsa_select.qsaDumpQsaBlocks;
const qsaPoolNorm = qwen4_qsa_select.qsaPoolNorm;
const qsaPoolNormRopeFused = qwen4_qsa_select.qsaPoolNormRopeFused;
const qsaPoolRopeFusedEnabled = qwen4_qsa_select.qsaPoolRopeFusedEnabled;
const qsaPooledRopeComposed = qwen4_qsa_select.qsaPooledRopeComposed;
const qsaPooledRowContiguous = qwen4_qsa_select.qsaPooledRowContiguous;
const qsaScoreFusedEligibleFrom = qwen4_qsa_select.qsaScoreFusedEligibleFrom;
const qsaScoreRowsPerChunkFused = qwen4_qsa_select.qsaScoreRowsPerChunkFused;
const qsaScoreSheet = qwen4_qsa_select.qsaScoreSheet;
const qsaSelectComposedOps = qwen4_qsa_select.qsaSelectComposedOps;
const qsaSelectKernelEnabled = qwen4_qsa_select.qsaSelectKernelEnabled;
const qsaSelectTopBlocks = qwen4_qsa_select.qsaSelectTopBlocks;
const qsaSortWithInvisible = qwen4_qsa_select.qsaSortWithInvisible;
const qsaTopBlocksOps = qwen4_qsa_select.qsaTopBlocksOps;
const qsaVisibleBoundsHost = qwen4_qsa_select.qsaVisibleBoundsHost;
// Tier 1b (`qwen4_qsa_gather`)
const qsaBatchedGatherEnabled = qwen4_qsa_gather.qsaBatchedGatherEnabled;
const qsaDecodeGatherEnabled = qwen4_qsa_gather.qsaDecodeGatherEnabled;
const qsaGatherEnabled = qwen4_qsa_gather.qsaGatherEnabled;
const qsaGatherMinKv = qwen4_qsa_gather.qsaGatherMinKv;
const qsaNaxEnabled = qwen4_qsa_gather.qsaNaxEnabled;
const qsaPrefillGatherMinKvFrom = qwen4_qsa_gather.qsaPrefillGatherMinKvFrom;
// Tier 2 (`qwen4_qsa_attn`)
const qsaBatchedGatherAttnWith = qwen4_qsa_attn.qsaBatchedGatherAttnWith;
const qsaMaskFromBlockSel = qwen4_qsa_attn.qsaMaskFromBlockSel;
const qsaMaskFromBlocks = qwen4_qsa_attn.qsaMaskFromBlocks;
const qsaPackedGatherServes = qwen4_qsa_attn.qsaPackedGatherServes;
const qsaSparseAttnServes = qwen4_qsa_attn.qsaSparseAttnServes;
const qsaVerifyGatherEnabled = qwen4_qsa_attn.qsaVerifyGatherEnabled;
const qsaVerifyGatherMinKvFor = qwen4_qsa_attn.qsaVerifyGatherMinKvFor;

pub fn qsaPrefillGatherMinKv() c_int {
    if (qwen4_qsa_gather.qsa_gather_min_kv_override != null) return qsaGatherMinKv();
    const serving = qsaNaxEnabled() and qsaNaxOsOk() and verifyQmmNaxAvailable();
    return qsaPrefillGatherMinKvFrom(FUSED256_MIN_Q_LEN, serving, null);
}

pub var qsa_batched_gather_logged: bool = false;
var qsa_engaged_logged: bool = false;

/// The narrowest prefill tail past the indexer's budget that gathers the cache's packed keys in place, and the keys it
/// must find cached: past `QSA_ATTN_PACKED_MAX_S` rows the aligned kernel declines, and the packed gather serves only
/// where `qsaPackedGatherServes` does. A cold chunk never reads packed keys; a prompt restored from the prefix cache does.
pub fn packedGatherTail(budget: u64, ratio: u64) ?[2]usize {
    if (budget == 0 or ratio == 0) return null;
    const max_kv: u64 = @intCast(std.math.maxInt(c_int));
    if (ratio > max_kv) return null;
    const topk: u64 = budget / ratio;
    if (topk == 0) return null;
    const rows: u64 = @max(@as(u64, @intCast(qwen4_qsa_attn.QSA_ATTN_PACKED_MAX_S)) + 1, FUSED256_MIN_Q_LEN);
    var kv: u64 = std.math.add(u64, budget, rows) catch return null;
    while (kv <= max_kv and !qsaPackedGatherServes(@intCast(rows), @intCast(kv), @intCast(@min(kv / ratio, topk)), @intCast(ratio))) {
        kv = std.math.add(u64, kv, ratio) catch return null;
    }
    if (kv > max_kv) return null;
    return .{ @intCast(kv - rows), @intCast(rows) };
}

/// The served warm's make of the prefill block-gather kernels (packed and dense) a follow-up prefill or restored tail
/// past `QSA_GATHER_MIN_KV_DEFAULT` / `indexer_budget` takes (`packedGatherTail`): the calls a request makes over a
/// full-attention layer's keys as the cache holds them, at the tail's width. Their pipelines follow the model's geometry
/// and the cache's quantization, not how many keys there are, so they need no long prefill.
pub fn warmPackedGather(xfm: *Trunk) !void {
    if (xfm.arch_state.qwen4.kv_offload != null) return;
    const cfg = &xfm.config;
    if (cfg.indexer_n_heads == 0 or cfg.indexer_head_dim == 0) return;
    const tail = packedGatherTail(cfg.indexer_budget, cfg.indexer_compress_ratio) orelse return;
    var layer: u32 = 0;
    while (layer < cfg.num_hidden_layers and cfg.isLinearLayer(layer)) layer += 1;
    if (layer == cfg.num_hidden_layers) return;
    var view = try xfm.cache.denseViewPacked(layer, xfm.s);
    defer view.deinit();
    const rows: c_int = @intCast(tail[1]);
    const ratio: c_int = @intCast(cfg.indexer_compress_ratio);
    const kv = view.kShape()[2];
    if (kv < rows) return error.WarmCacheTooShort;
    const block_topk: c_int = @intCast(cfg.indexer_budget / cfg.indexer_compress_ratio);
    const kb: c_int = @max(block_topk, 1);
    var q = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(q);
    try mlx.check(mlx.mlx_zeros(&q, &[_]c_int{ 1, @intCast(cfg.num_attention_heads), rows, @intCast(cfg.head_dim) }, 4, .bfloat16, xfm.s));
    // Block 0 for every row: an index the cache holds, as a selection's are.
    var blocks = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(blocks);
    try mlx.check(mlx.mlx_zeros(&blocks, &[_]c_int{ 1, rows, kb }, 3, .int32, xfm.s));
    if (view.has_quant_triple) {
        const out = (try qwen4_qsa_gather.gatherQsa256Packed(xfm.s, q, &view, 1.0, blocks, ratio)) orelse return error.WarmPackedGatherDeclined;
        defer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_array_eval(out));
    }
    try view.dense(xfm.s);
    if (try qwen4_qsa_gather.gatherQsa256(xfm.s, q, view.k, view.v, 1.0, blocks, ratio)) |dense_out| {
        defer _ = mlx.mlx_array_free(dense_out);
        try mlx.check(mlx.mlx_array_eval(dense_out));
    }
}

pub fn qsaPooledTableEq(a: ?[]const i32, b: ?[]const i32) bool {
    const aa = a orelse return b == null;
    const bb = b orelse return false;
    return aa.ptr == bb.ptr and aa.len == bb.len;
}

/// The pooled-block cos/sin for this forward, built on first ask. Borrowed handles.
pub fn qsaPooledCosSin(self: *Trunk, ctx: *ForwardCtx, rope_dims: c_int, base: c_int, step: c_int, n: c_int, dt: mlx.mlx_dtype) !Trunk.MropeCosSin {
    const is_mrope = ctx.arch_ctx.qwen4.mrope_pos != null;
    const c = &self.arch_state.qwen4.qsa_pooled_rope;
    if (c.stale.load(.acquire)) c.deinit();
    if (c.cos.ctx != null and
        c.base == base and c.step == step and c.n == n and
        c.dtype == dt and c.mrope == is_mrope and
        qsaPooledTableEq(c.mrope_pos, ctx.arch_ctx.qwen4.mrope_pos) and
        c.mrope_total == ctx.arch_ctx.qwen4.mrope_total and c.mrope_delta == ctx.arch_ctx.qwen4.mrope_delta and
        c.mrope_base == ctx.arch_ctx.qwen4.mrope_base)
        return .{ .cos = c.cos, .sin = c.sin };
    c.deinit();
    const cs = if (is_mrope)
        try self.mropeCosSinAt(ctx.arch_ctx.qwen4.mrope().?, @intCast(base), @intCast(step), @intCast(n), dt)
    else
        try self.ropeCosSinFromFreqs(rope_dims, try self.ropeInvFreq(rope_dims, self.config.rope_theta), @floatFromInt(base), @floatFromInt(step), n, dt);
    c.cos = cs.cos;
    c.sin = cs.sin;
    c.base = base;
    c.step = step;
    c.n = n;
    c.dtype = dt;
    c.mrope = is_mrope;
    c.mrope_pos = ctx.arch_ctx.qwen4.mrope_pos;
    c.mrope_total = ctx.arch_ctx.qwen4.mrope_total;
    c.mrope_delta = ctx.arch_ctx.qwen4.mrope_delta;
    c.mrope_base = ctx.arch_ctx.qwen4.mrope_base;
    c.builds += 1;
    return cs;
}

/// Pooled block keys `[B, nb, D]` from raw index keys `kb4 [B, nb, ratio, D]`: f32 block mean,
/// bf16, idx_k_norm, then partial RoPE at the block starts `base + i*ratio`. Text turns take
/// one fused kernel, bit-identical to the chain; M-RoPE and other shapes keep the chain.
pub fn qsaPooledKeys(self: *Trunk, ctx: *ForwardCtx, kb4: mlx.mlx_array, norm_w: mlx.mlx_array, rope_dims: c_int, base: c_int) !mlx.mlx_array {
    const sh = mlx.getShape(kb4);
    // Only cache `qsa_pooled_rope` inside an active plan/arena execution when `qwen4_plan` owns
    // that execution (`exec_caches_owned`) and is guaranteed to call `clearExecCaches` before it ends
    // (including dry probes). External recordings/arenas stay transient so no arena store escapes.
    const transient = !self.arch_state.qwen4.exec_caches_owned and @import("../tensor/plan/plan_api.zig").session.mode != .off;
    const is_mrope = ctx.arch_ctx.qwen4.mrope_pos != null;
    if (!is_mrope and qsaPoolRopeFusedEnabled() and mlx.mlx_array_dtype(norm_w) == .bfloat16) {
        const cs = if (transient)
            try self.ropeCosSinFromFreqs(rope_dims, try self.ropeInvFreq(rope_dims, self.config.rope_theta), @floatFromInt(base), @floatFromInt(sh[2]), sh[1], .bfloat16)
        else
            try qsaPooledCosSin(self, ctx, rope_dims, base, sh[2], sh[1], .bfloat16);
        defer if (transient) {
            _ = mlx.mlx_array_free(cs.cos);
            _ = mlx.mlx_array_free(cs.sin);
        };
        if (try qsaPoolNormRopeFused(self.s, kb4, norm_w, self.config.rms_norm_eps, cs.cos, cs.sin, rope_dims)) |out| return out;
    }
    const pn = try qsaPoolNorm(self, kb4, norm_w);
    defer _ = mlx.mlx_array_free(pn);
    const dt = mlx.mlx_array_dtype(pn);
    const cs = if (transient)
        if (is_mrope)
            try self.mropeCosSinAt(ctx.arch_ctx.qwen4.mrope().?, @intCast(base), @intCast(sh[2]), @intCast(sh[1]), dt)
        else
            try self.ropeCosSinFromFreqs(rope_dims, try self.ropeInvFreq(rope_dims, self.config.rope_theta), @floatFromInt(base), @floatFromInt(sh[2]), sh[1], dt)
    else
        try qsaPooledCosSin(self, ctx, rope_dims, base, sh[2], sh[1], dt);
    defer if (transient) {
        _ = mlx.mlx_array_free(cs.cos);
        _ = mlx.mlx_array_free(cs.sin);
    };
    if (!is_mrope) return qsaPooledRopeComposed(self, pn, rope_dims, cs.cos, cs.sin);
    var pn4 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(pn4);
    try mlx.check(mlx.mlx_expand_dims(&pn4, pn, 1, self.s));
    const roped = try self.applyMrope(pn4, cs.cos, cs.sin, rope_dims);
    defer _ = mlx.mlx_array_free(roped);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_reshape(&out, roped, &[_]c_int{ sh[0], sh[1], sh[3] }, 3, self.s));
    return out;
}

/// QSA: append this chunk's raw index keys to the layer's history and,
/// past the token budget, build the block-selection mask. Returns the
/// bool `[B,1,S,kv]` mask or null-ctx for dense attention.
/// `cache_len` = key rows already in the history, `pos_base` = absolute
/// position of key row 0 (0 for the trunk; the MTP head's cache starts at
/// the first draft position). Block/tail/causal arithmetic is in cache
/// coordinates; RoPE angles use absolute positions — the SAME M-RoPE table
/// as attention on an image request (queries from the chunk's cos/sin,
/// pooled block keys at 3-D block-start positions), scalar rope otherwise.
pub fn qsaSlotEntry(sc: *ForwardCtx, layer: u32) *SSMCacheEntry {
    if (sc.arch_ctx.qwen4.qsa_entry) |e| return e;
    return &sc.ssm_entries.?[layer];
}

pub fn qsaMaskWithQk(self: *Trunk, ctx: *ForwardCtx, qk: mlx.mlx_array, fa: *const FullAttnWeights, entry: *SSMCacheEntry, layer: u32, cache_len: c_int, pos_base: c_int, batch: c_int, seq_len: c_int) !mlx.mlx_array {
    if (ctx.batch_slots) |slots| return qsaMaskBatched(self, slots, qk, fa, layer);
    return qsaMaskFromQk(self, ctx, qk, fa, entry, cache_len, pos_base, batch, seq_len, layer);
}

pub fn qsaMask(self: *Trunk, ctx: *ForwardCtx, x: mlx.mlx_array, fa: *const FullAttnWeights, entry: *SSMCacheEntry, layer: u32, cache_len: c_int, pos_base: c_int, batch: c_int, seq_len: c_int) !mlx.mlx_array {
    const qk = try self.qmatmul(x, &fa.idx_qk); // [B,S,(n+1)*hd]
    defer _ = mlx.mlx_array_free(qk);
    return qsaMaskWithQk(self, ctx, qk, fa, entry, layer, cache_len, pos_base, batch, seq_len);
}

/// Pool from each old ring before scattering the new history. Selection uses
/// each slot's own position and bank. Dense masks pad to the longest prefix.
pub fn qsaMaskBatched(self: *Trunk, slots: []const *ForwardCtx, qk: mlx.mlx_array, fa: *const FullAttnWeights, layer: u32) !mlx.mlx_array {
    const N = slots.len;
    // The per-slot ctxs have no other net: without this one throw orphaned a slot's selection.
    errdefer for (slots) |sc| {
        if (sc.arch_ctx.qwen4.qsa_blocks.ctx != null) _ = mlx.mlx_array_free(sc.arch_ctx.qwen4.qsa_blocks);
        sc.arch_ctx.qwen4.qsa_blocks = .{ .ctx = null };
    };
    const qk_sh = mlx.getShape(qk);
    const seq_len: c_int = qk_sh[1];
    const w: c_int = qk_sh[2];
    const masks = try self.allocator.alloc(mlx.mlx_array, N);
    defer self.allocator.free(masks);
    for (masks) |*m| m.* = .{ .ctx = null };
    defer for (masks) |m| {
        if (m.ctx != null) _ = mlx.mlx_array_free(m);
    };
    const kv_lens = try self.allocator.alloc(c_int, N);
    defer self.allocator.free(kv_lens);
    var kv_max: c_int = 0;
    var any = false;
    var any_blocks = false;
    const ratio: c_int = @intCast(self.config.indexer_compress_ratio);
    const scatter = N >= 2 and N <= 8 and seq_len < qwen4_qsa_state.QSA_RING_ROWS and mlx.engine.isStream(self.s) and mlx.engine.isOurs(qk);
    var rows: [8]mlx.mlx_array = @splat(.{ .ctx = null });
    defer for (rows) |row| {
        if (row.ctx != null) _ = mlx.mlx_array_free(row);
    };
    if (scatter) {
        var history: HistoryBatch = .{};
        defer history.deinit();
        for (slots, 0..) |sc, i| {
            const idx: c_int = @intCast(i);
            const row = try @import("../tensor/api.zig").slice(qk, &.{ idx, 0, 0 }, &.{ idx + 1, seq_len, w }, &.{ 1, 1, 1 });
            rows[i] = row;
            try prepareHistory(self, sc, row, fa, qsaSlotEntry(sc, layer), @intCast(sc.moe_seq_offset.*), sc.arch_ctx.qwen4.qsa_pos_base, 1, seq_len, &history, i);
        }
        try history.append(self, N);
    }
    for (slots, 0..) |sc, i| {
        const e = qsaSlotEntry(sc, layer);
        const cache_len: c_int = @intCast(sc.moe_seq_offset.*);
        if (scatter) {
            masks[i] = try scoreHistory(self, sc, rows[i], fa, e, cache_len, sc.arch_ctx.qwen4.qsa_pos_base, 1, seq_len, layer);
        } else {
            const i_c: c_int = @intCast(i);
            var qk_i = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(qk_i);
            try mlx.check(mlx.mlx_slice(&qk_i, qk, &[_]c_int{ i_c, 0, 0 }, 3, &[_]c_int{ i_c + 1, seq_len, w }, 3, &[_]c_int{ 1, 1, 1 }, 3, self.s));
            masks[i] = try qsaMaskFromQk(self, sc, qk_i, fa, e, cache_len, sc.arch_ctx.qwen4.qsa_pos_base, 1, seq_len, layer);
        }
        kv_lens[i] = cache_len + seq_len;
        if (kv_lens[i] > kv_max) kv_max = kv_lens[i];
        if (masks[i].ctx != null) any = true;
        if (sc.arch_ctx.qwen4.qsa_blocks.ctx != null) any_blocks = true;
    }
    const keep_blocks = any_blocks and (self.arch_state.qwen4.kv_offload != null or
        (qsaBatchedGatherEnabled() and self.arch_state.qwen4.model != null));
    if (keep_blocks) {
        for (slots, 0..) |sc, i| {
            if (sc.arch_ctx.qwen4.qsa_blocks.ctx == null and masks[i].ctx != null) {
                sc.arch_ctx.qwen4.qsa_mask = masks[i];
                masks[i] = .{ .ctx = null };
            }
        }
        return mlx.mlx_array_new();
    }
    for (slots, 0..) |sc, i| {
        if (sc.arch_ctx.qwen4.qsa_blocks.ctx != null) {
            // Decode-width selection is per-slot unusable in the stacked
            // mask path — expand it to the equivalent dense mask (the same
            // fallback the serial arm uses when its gatherer declines).
            const m = try qsaMaskFromBlocks(self.s, sc.arch_ctx.qwen4.qsa_blocks, kv_lens[i], ratio);
            _ = mlx.mlx_array_free(sc.arch_ctx.qwen4.qsa_blocks);
            sc.arch_ctx.qwen4.qsa_blocks = .{ .ctx = null };
            _ = mlx.mlx_array_free(masks[i]);
            masks[i] = m;
            any = true;
        }
    }
    if (!any) return mlx.mlx_array_new();
    const padded = try self.allocator.alloc(mlx.mlx_array, N);
    defer self.allocator.free(padded);
    for (padded) |*m| m.* = .{ .ctx = null };
    defer for (padded) |m| {
        if (m.ctx != null) _ = mlx.mlx_array_free(m);
    };
    const false_v = try mlx.newBool(false);
    defer _ = mlx.mlx_array_free(false_v);
    for (0..N) |i| {
        var row = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(row);
        if (masks[i].ctx != null) {
            try mlx.check(mlx.mlx_array_set(&row, masks[i]));
        } else {
            try mlx.check(mlx.mlx_ones(&row, &[_]c_int{ 1, 1, seq_len, kv_lens[i] }, 4, .bool_, self.s));
        }
        const pad_axes = [_]c_int{3};
        const low = [_]c_int{0};
        const high = [_]c_int{kv_max - kv_lens[i]};
        try mlx.check(mlx.mlx_pad(&padded[i], row, &pad_axes, 1, &low, 1, &high, 1, false_v, "constant", self.s));
    }
    return Trunk.concatAxis0(self.s, padded);
}

const HistoryBatch = struct {
    entries: [8]*SSMCacheEntry = undefined,
    keys: [8]mlx.mlx_array = @splat(.{ .ctx = null }),
    offsets: [8]c_int = undefined,
    pool_entries: [8]*SSMCacheEntry = undefined,
    pooled: [8]mlx.mlx_array = @splat(.{ .ctx = null }),
    cached: [8]c_int = undefined,
    blocks: usize = 0,

    fn deinit(h: *HistoryBatch) void {
        for (h.keys) |x| {
            if (x.ctx != null) _ = mlx.mlx_array_free(x);
        }
        for (h.pooled) |x| {
            if (x.ctx != null) _ = mlx.mlx_array_free(x);
        }
    }

    fn append(h: *HistoryBatch, self: *Trunk, n: usize) !void {
        const m = h.blocks;
        if (!try qwen4_qsa_state.scatterHistory(self, h.pool_entries[0..m], h.pooled[0..m], h.cached[0..m], true)) {
            for (0..m) |i| try qsaAppendPooled(self, h.pool_entries[i], h.pooled[i], h.cached[i]);
        }
        if (!try qwen4_qsa_state.scatterHistory(self, h.entries[0..n], h.keys[0..n], h.offsets[0..n], false)) {
            for (0..n) |i| try qsaAppendKeys(self, h.entries[i], h.keys[i], h.offsets[i]);
        }
    }
};

fn prepareHistory(self: *Trunk, ctx: *ForwardCtx, qk: mlx.mlx_array, fa: *const FullAttnWeights, entry: *SSMCacheEntry, cache_len: c_int, pos_base: c_int, batch: c_int, seq_len: c_int, history: ?*HistoryBatch, i: usize) !void {
    const offset = cache_len;
    const cfg = &self.config;
    const n_idx: c_int = @intCast(cfg.indexer_n_heads);
    const idx_hd: c_int = @intCast(cfg.indexer_head_dim);
    const ratio: c_int = @intCast(cfg.indexer_compress_ratio);
    const rope_dims: c_int = @intFromFloat(@as(f32, @floatFromInt(cfg.head_dim)) * cfg.partial_rotary_factor);
    const strides3 = [_]c_int{ 1, 1, 1 };
    var k_raw = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(k_raw);
    try mlx.check(mlx.mlx_slice(&k_raw, qk, &[_]c_int{ 0, 0, n_idx * idx_hd }, 3, &[_]c_int{ batch, seq_len, (n_idx + 1) * idx_hd }, 3, &strides3, 3, self.s));

    const kv: c_int = offset + seq_len;
    entry.qsa_ratio = ratio;
    if (!qsaEntrySatisfiesForward(entry, offset)) return error.QsaHistoryGap;
    if (diagEnvOnCached(&qwen4_common.qwen4_no_pooled_env, "QWEN4_NO_POOLED")) return error.QsaPooledRequired;
    const nb: c_int = @divTrunc(kv, ratio);
    const nb_cached: c_int = if (entry.qsa_pooled.ctx != null) mlx.getShape(entry.qsa_pooled)[1] else 0;
    if (nb > nb_cached) {
        const leftover_n = offset - nb_cached * ratio;
        if (leftover_n < 0) return error.QsaHistoryGap;
        const held: c_int = if (entry.aux_state.ctx != null) mlx.getShape(entry.aux_state)[1] else 0;
        if (leftover_n > held) return error.QsaHistoryGap;
        const n_new = nb - nb_cached;
        const need = n_new * ratio;
        const from_k = need - leftover_n;
        if (from_k < 0 or from_k > seq_len) return error.QsaHistoryGap;
        var kb_flat = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(kb_flat);
        if (leftover_n == 0) {
            try mlx.check(mlx.mlx_slice(&kb_flat, k_raw, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ batch, need, idx_hd }, 3, &strides3, 3, self.s));
        } else {
            const ash = mlx.getShape(entry.aux_state);
            var leftover = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(leftover);
            try mlx.check(mlx.mlx_slice(&leftover, entry.aux_state, &[_]c_int{ 0, held - leftover_n, 0 }, 3, &[_]c_int{ ash[0], held, ash[2] }, 3, &strides3, 3, self.s));
            var k_part = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(k_part);
            try mlx.check(mlx.mlx_slice(&k_part, k_raw, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ batch, from_k, idx_hd }, 3, &strides3, 3, self.s));
            const parts = [_]mlx.mlx_array{ leftover, k_part };
            const vec = mlx.mlx_vector_array_new_data(&parts, 2);
            defer _ = mlx.mlx_vector_array_free(vec);
            try mlx.check(mlx.mlx_concatenate_axis(&kb_flat, vec, 1, self.s));
        }
        const kb_shape = [_]c_int{ batch, n_new, ratio, idx_hd };
        const want: usize = @as(usize, @intCast(batch)) * @as(usize, @intCast(n_new)) * @as(usize, @intCast(ratio)) * @as(usize, @intCast(idx_hd));
        if (mlx.mlx_array_size(kb_flat) != want) return error.QsaHistoryGap;
        var kb4 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(kb4);
        try mlx.check(mlx.mlx_reshape(&kb4, kb_flat, &kb_shape, 4, self.s));
        const new3 = try qsaPooledKeys(self, ctx, kb4, fa.idx_k_norm, rope_dims, pos_base + nb_cached * ratio);
        if (history) |h| {
            h.pool_entries[h.blocks] = entry;
            h.cached[h.blocks] = nb_cached;
            h.pooled[h.blocks] = new3;
            h.blocks += 1;
        } else {
            defer _ = mlx.mlx_array_free(new3);
            try qsaAppendPooled(self, entry, new3, nb_cached);
        }
    }
    if (history) |h| {
        h.entries[i] = entry;
        h.offsets[i] = offset;
        h.keys[i] = k_raw;
        k_raw = .{ .ctx = null };
    } else try qsaAppendKeys(self, entry, k_raw, offset);
}

/// Serial per-slot body of `qsaMask` over the projected `qk` rows.
pub fn qsaMaskFromQk(self: *Trunk, ctx: *ForwardCtx, qk: mlx.mlx_array, fa: *const FullAttnWeights, entry: *SSMCacheEntry, cache_len: c_int, pos_base: c_int, batch: c_int, seq_len: c_int, layer: u32) !mlx.mlx_array {
    try prepareHistory(self, ctx, qk, fa, entry, cache_len, pos_base, batch, seq_len, null, 0);
    return scoreHistory(self, ctx, qk, fa, entry, cache_len, pos_base, batch, seq_len, layer);
}

fn scoreHistory(self: *Trunk, ctx: *ForwardCtx, qk: mlx.mlx_array, fa: *const FullAttnWeights, entry: *SSMCacheEntry, cache_len: c_int, pos_base: c_int, batch: c_int, seq_len: c_int, layer: u32) !mlx.mlx_array {
    const offset = cache_len;
    const cfg = &self.config;
    const n_idx: c_int = @intCast(cfg.indexer_n_heads);
    const idx_hd: c_int = @intCast(cfg.indexer_head_dim);
    const ratio: c_int = @intCast(cfg.indexer_compress_ratio);
    const budget: c_int = @intCast(cfg.indexer_budget);
    const block_topk: c_int = @divTrunc(budget, ratio);
    const rope_dims: c_int = @intFromFloat(@as(f32, @floatFromInt(cfg.head_dim)) * cfg.partial_rotary_factor);
    const strides3 = [_]c_int{ 1, 1, 1 };
    const kv = offset + seq_len;
    const nb = @divTrunc(kv, ratio);
    var keys = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(keys);
    try mlx.check(mlx.mlx_array_set(&keys, entry.aux_state));

    if (kv <= budget + ratio - 1) return mlx.mlx_array_new();
    std.debug.assert(batch == 1);
    if (!qsa_engaged_logged) {
        qsa_engaged_logged = true;
        log.info("[qsa] sparse attention engaged: kv={d} blocks={d} top-{d} (budget {d}, ratio {d})\n", .{ kv, @divTrunc(kv, ratio), block_topk, budget, ratio });
    }

    // Index queries: per-head norm → [B, n, S, hd] → partial RoPE at the
    // chunk's positions (with optional YaRN mscale). Fast path fuses all 5 ops into 1 kernel.
    var q_rope = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(q_rope);
    var fused_idx_q = false;
    if ((idx_hd == 128 or idx_hd == 256) and ctx.arch_ctx.qwen4.mrope_cos_cur == null and
        qwen4_qsa_select.fusedIdxQNormRopeApplies(self.s, qk, fa.idx_q_norm, self.scalars.rms_eps_arr, n_idx, seq_len, idx_hd, rope_dims))
    blk: {
        const use_yarn = self.yarnActive();
        const eff_off: c_int = pos_base + offset + ctx.arch_ctx.qwen4.mropeScalarShift();
        const rope_family: usize = if (use_yarn) 1 else 0;
        const rope_base = mlx.mlx_optional_float{ .value = cfg.rope_theta, .has_value = !use_yarn };
        const rope_freqs: mlx.mlx_array = if (use_yarn) self.yarn.freqs.? else .{ .ctx = null };
        const rope_mscale: f32 = if (use_yarn) cfg.yarn_attention_factor else 1.0;
        const angles = try self.qkAngleRowsFor(rope_family, rope_dims, rope_base, rope_freqs, eff_off, seq_len, rope_mscale);
        defer angles.deinit();
        const fused_q = (try qwen4_qsa_select.fusedIdxQNormRope(
            self.s,
            qk,
            fa.idx_q_norm,
            angles.arr,
            self.scalars.rms_eps_arr,
            n_idx,
            seq_len,
            idx_hd,
            rope_dims,
        )) orelse break :blk;
        _ = mlx.mlx_array_free(q_rope);
        q_rope = fused_q;
        fused_idx_q = true;
    }
    if (!fused_idx_q) {
        var q = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(q);
        try mlx.check(mlx.mlx_slice(&q, qk, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ batch, seq_len, n_idx * idx_hd }, 3, &strides3, 3, self.s));
        const q_shape = [_]c_int{ batch, seq_len, n_idx, idx_hd };
        var q4 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(q4);
        try mlx.check(mlx.mlx_reshape(&q4, q, &q_shape, 4, self.s));
        const qn = try self.rmsNorm(q4, fa.idx_q_norm);
        defer _ = mlx.mlx_array_free(qn);
        const perm = [_]c_int{ 0, 2, 1, 3 };
        var qt = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(qt);
        try mlx.check(mlx.mlx_transpose_axes(&qt, qn, &perm, 4, self.s));
        if (ctx.arch_ctx.qwen4.mrope_cos_cur) |cos| {
            _ = mlx.mlx_array_free(q_rope);
            q_rope = try self.applyMrope(qt, cos, ctx.arch_ctx.qwen4.mrope_sin_cur.?, rope_dims);
        } else {
            const eff_off: c_int = pos_base + offset + ctx.arch_ctx.qwen4.mropeScalarShift();
            const use_yarn = self.yarnActive();
            try mlx.check(mlx.mlx_fast_rope(&q_rope, qt, rope_dims, false, mlx.mlx_optional_float{
                .value = cfg.rope_theta,
                .has_value = !use_yarn,
            }, 1.0, eff_off, if (use_yarn) self.yarn.freqs.? else .{ .ctx = null }, self.s));
            if (use_yarn) {
                if (self.yarn.mscale != null and rope_dims == @as(c_int, @intCast(cfg.yarnRotaryDim())) and idx_hd <= @as(c_int, @intCast(cfg.head_dim))) {
                    const ms_full = try trunk_mod.constTableAs(self.yarn.mscale.?, mlx.mlx_array_dtype(q_rope), &self.yarn.mscale_cast, self.s);
                    if (idx_hd <= mlx.getShape(ms_full)[0]) {
                        var ms_idx = mlx.mlx_array_new();
                        defer _ = mlx.mlx_array_free(ms_idx);
                        try mlx.check(mlx.mlx_slice(&ms_idx, ms_full, &[_]c_int{0}, 1, &[_]c_int{idx_hd}, 1, &[_]c_int{1}, 1, self.s));
                        var scaled = mlx.mlx_array_new();
                        try mlx.check(mlx.mlx_multiply(&scaled, q_rope, ms_idx, self.s));
                        _ = mlx.mlx_array_free(q_rope);
                        q_rope = scaled;
                    } else {
                        try qwen4_common.yarnScaleRotated(self, &q_rope, rope_dims);
                    }
                } else {
                    try qwen4_common.yarnScaleRotated(self, &q_rope, rope_dims);
                }
            }
        }
    }

    // Pooled block keys: mean of leftover + this chunk, already appended above.
    if (diagEnvOnCached(&qwen4_common.qwen4_debug_scores_env, "QWEN4_DEBUG_SCORES")) {
        const qs = mlx.getShape(entry.qsa_pooled);
        std.debug.print("[qsa] kv={d} nb={d} pooled shape {any} keys {any}\n", .{ kv, nb, qs, mlx.getShape(keys) });
    }
    // scores[b, s, blk] = sum_h relu(q_h . k_blk) in f32 like the reference; the 1/sqrt(hd)
    // scale is dropped because it is monotone for the top-k. Borrowed from the entry.
    const fused = qsaScoreFusedEligibleFrom(q_rope, entry.qsa_pooled) and
        qsaPooledRowContiguous(entry.qsa_pooled) and mlx.streamIsGpu(self.s);
    const k32 = try qsaScoreOperand(self, entry, batch, nb, idx_hd, fused);

    // A packed cache gathers at every width (split-K, packed, or from its rebuild), never the mask arm.
    const quantized = ctx.cache.config.scheme == .affine;
    const row_sparse = qsaAttnKernelEnabled() and
        (qsaSparseAttnServes(quantized, seq_len) or (quantized and seq_len >= FUSED256_MIN_Q_LEN));
    const gqa_ok = cfg.num_key_value_heads > 0 and
        cfg.num_attention_heads % cfg.num_key_value_heads == 0 and
        cfg.num_attention_heads / cfg.num_key_value_heads >= 8 and
        cfg.num_attention_heads / cfg.num_key_value_heads <= 16;
    const nax_geometry = seq_len >= FUSED256_MIN_Q_LEN and ratio == 4 and block_topk > 0 and cfg.head_dim == 256 and
        gqa_ok and mlx.mlx_array_dtype(qk) == .bfloat16;
    const gather_floor = if (nax_geometry) qsaPrefillGatherMinKv() else qsaGatherMinKv();
    const legacy_blocks = kv > gather_floor and
        (seq_len >= FUSED256_MIN_Q_LEN or (seq_len == 1 and qsaDecodeGatherEnabled()) or
            (seq_len >= 2 and seq_len < FUSED256_MIN_Q_LEN and qsaVerifyGatherEnabled() and kv > qsaVerifyGatherMinKvFor(quantized)));
    const want_blocks = batch == 1 and (self.arch_state.qwen4.kv_offload != null or (qsaGatherEnabled() and (row_sparse or legacy_blocks)));
    if (want_blocks) {
        // Prefill: sorted per-row block indices for the gather kernel;
        // the dense [S, kv] mask is never built. Decode (S==1): the same
        // single-row selection for the decode gatherer.
        const prof = diagEnvOnCached(&qwen4_common.qwen4_profile_qsa_env, "QWEN4_PROFILE_QSA");
        var clk: ProfClock = undefined;
        if (prof) {
            if (k32.ctx != null) try mlx.check(mlx.mlx_array_eval(k32));
            clk = ProfClock.init();
        }
        // Free before assign: a `defer` registered below a fallible call leaked a handle per tick.
        if (ctx.arch_ctx.qwen4.qsa_blocks.ctx != null) _ = mlx.mlx_array_free(ctx.arch_ctx.qwen4.qsa_blocks);
        ctx.arch_ctx.qwen4.qsa_blocks = .{ .ctx = null };
        ctx.arch_ctx.qwen4.qsa_blocks = try qsaSelectBlocks(self, q_rope, k32, entry.qsa_pooled, offset, seq_len, nb, block_topk, fused);
        if (ctx.arch_ctx.qwen4.qsa_blocks.ctx != null) {
            const kb_dim: c_int = if (mlx.mlx_array_ndim(ctx.arch_ctx.qwen4.qsa_blocks) == 3) mlx.getShape(ctx.arch_ctx.qwen4.qsa_blocks)[2] else block_topk;
            qsaDumpQsaBlocks(layer, offset, seq_len, kb_dim, ctx.arch_ctx.qwen4.qsa_blocks);
        }
        if (prof) {
            try mlx.check(mlx.mlx_array_eval(ctx.arch_ctx.qwen4.qsa_blocks));
            log.info("[qsa-prof] select S={d} nb={d}: {d:.2} ms\n", .{ seq_len, nb, @as(f64, @floatFromInt(clk.lap())) / 1e6 });
        }
        return mlx.mlx_array_new();
    }

    const scores = try qsaScoreSheet(self.s, q_rope, entry.qsa_pooled, k32, fused);
    defer _ = mlx.mlx_array_free(scores);

    if (diagEnvOnCached(&qwen4_common.qwen4_debug_scores_env, "QWEN4_DEBUG_SCORES")) {
        var f = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(f);
        try mlx.check(mlx.mlx_astype(&f, scores, .float32, self.s));
        try mlx.check(mlx.mlx_array_eval(f));
        const d = mlx.mlx_array_data_float32(f).?;
        const nbu: usize = @intCast(nb);
        for (0..@intCast(seq_len)) |r| {
            std.debug.print("[qsa scores] row {d}:", .{r});
            for (0..nbu) |c| std.debug.print(" {d:.4}", .{d[r * nbu + c]});
            std.debug.print("\n", .{});
        }
    }
    // Past the budget an all-visible call skips the sheet; the `nb <= block_topk` arm always builds it.
    const all_vis = qsaAllBlocksVisible(offset, nb, ratio);
    var vis3 = mlx.mlx_array{ .ctx = null };
    defer if (vis3.ctx != null) {
        _ = mlx.mlx_array_free(vis3);
    };
    if (!all_vis or nb <= block_topk) vis3 = try qsaBlockVisibility(self, offset, seq_len, nb, ratio);

    const transient = self.arch_state.qwen4.plans != null or @import("../tensor/plan/plan_api.zig").session.mode != .off;
    const qconsts = try self.arch_state.qwen4.qsa_consts.acquire(self.s, nb, ratio, transient);
    defer qconsts.deinit();
    return qsaSelectMaskOps(self.allocator, self.s, scores, vis3, qconsts.tie_bias, offset, seq_len, kv, nb, ratio, block_topk, batch);
}

/// Block selection -> dense `[B,1,S,kv]` QSA mask, as pure ops. `vis3` may be null-ctx
/// (every block complete); every consumer must then skip its own op, since mlx-c aborts
/// on a null handle. Split out so the all-visible claim is testable without a Trunk.
pub fn qsaSelectMaskOps(
    alloc: std.mem.Allocator,
    s: mlx.mlx_stream,
    scores: mlx.mlx_array,
    vis3: mlx.mlx_array,
    tie_bias: mlx.mlx_array,
    offset: c_int,
    seq_len: c_int,
    kv: c_int,
    nb: c_int,
    ratio: c_int,
    block_topk: c_int,
    batch: c_int,
) !mlx.mlx_array {
    const strides3 = [_]c_int{ 1, 1, 1 };
    var blk_sel = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(blk_sel);
    if (nb <= block_topk) {
        // This arm is the sheet; a null sheet means every block is both visible and selected.
        if (vis3.ctx == null) {
            try mlx.check(mlx.mlx_ones(&blk_sel, &[_]c_int{ batch, seq_len, nb }, 3, .bool_, s));
        } else {
            try mlx.check(mlx.mlx_array_set(&blk_sel, vis3));
        }
    } else {
        // One tie rule: the gather path selects with the exact radix-select kernel, so this
        // arm prefers the same kernel and keeps the argpartition chain as its decline path.
        var top_idx = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(top_idx);
        var have_exact = false;
        if (batch == 1) {
            const bounds_host = try alloc.alloc(i32, @intCast(seq_len));
            defer alloc.free(bounds_host);
            qsaVisibleBoundsHost(bounds_host, offset, seq_len, nb, ratio, vis3.ctx == null);
            const bounds = try mlx.newData(bounds_host.ptr, &[_]c_int{seq_len}, .int32);
            defer _ = mlx.mlx_array_free(bounds);
            if (qsaSelectTopBlocks(s, scores, bounds, block_topk) catch null) |picks| {
                defer _ = mlx.mlx_array_free(picks);
                // The kernel pads a short row with INT_MAX; clamping those to 0 is safe because
                // the `logical_and` with the sheet below clears block 0 when it is not visible.
                const nb_v = try mlx.newInt(nb);
                defer _ = mlx.mlx_array_free(nb_v);
                var valid = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(valid);
                try mlx.check(mlx.mlx_less(&valid, picks, nb_v, s));
                const zero_i = try mlx.newInt(0);
                defer _ = mlx.mlx_array_free(zero_i);
                try mlx.check(mlx.mlx_where(&top_idx, valid, picks, zero_i, s));
                have_exact = true;
            }
        }
        var part = mlx.mlx_array{ .ctx = null };
        defer if (part.ctx != null) {
            _ = mlx.mlx_array_free(part);
        };
        if (!have_exact) {
            part = try qsaTopBlocksOps(s, scores, vis3, tie_bias, nb, block_topk);
            try mlx.check(mlx.mlx_slice(&top_idx, part, &[_]c_int{ 0, 0, nb - block_topk }, 3, &[_]c_int{ batch, seq_len, nb }, 3, &strides3, 3, s));
        }
        var falses = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(falses);
        try mlx.check(if (mlx.engine.isStream(s)) mlx.engine.zerosOnGpu(&falses, &[_]c_int{ batch, seq_len, nb }, .bool_) else mlx.mlx_zeros(&falses, &[_]c_int{ batch, seq_len, nb }, 3, .bool_, s));
        const true_v = try mlx.newBool(true);
        defer _ = mlx.mlx_array_free(true_v);
        var picked = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(picked);
        try mlx.check(mlx.mlx_put_along_axis(&picked, falses, top_idx, true_v, -1, s));
        if (vis3.ctx == null) {
            // `picked AND all-true` is `picked`; passing the null handle to mlx aborted the process.
            try mlx.check(mlx.mlx_array_set(&blk_sel, picked));
        } else {
            try mlx.check(mlx.mlx_logical_and(&blk_sel, picked, vis3, s));
        }
    }
    return qsaMaskFromBlockSel(s, blk_sel, offset, seq_len, kv, nb, ratio, batch);
}

/// Block visibility [1,S,nb]: block blk is complete for the query at
/// cache position p iff blk*ratio + ratio - 1 <= p. The block-end column comes from `qsa_consts`.
pub fn qsaBlockVisibility(self: *Trunk, offset: c_int, seq_len: c_int, nb: c_int, ratio: c_int) !mlx.mlx_array {
    const s = self.s;
    const transient = self.arch_state.qwen4.plans != null or @import("../tensor/plan/plan_api.zig").session.mode != .off;
    const qconsts = try self.arch_state.qwen4.qsa_consts.acquire(s, nb, ratio, transient);
    defer qconsts.deinit();
    var pos_col = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(pos_col);
    try mlx.check(mlx.mlx_arange(&pos_col, @floatFromInt(offset), @floatFromInt(offset + seq_len), 1.0, .int32, s));
    var pos2 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(pos2);
    try mlx.check(mlx.mlx_reshape(&pos2, pos_col, &[_]c_int{ seq_len, 1 }, 2, s));
    var vis = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(vis);
    try mlx.check(mlx.mlx_less_equal(&vis, qconsts.blk_end2, pos2, s)); // [S, nb]
    var vis3 = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(vis3);
    try mlx.check(mlx.mlx_expand_dims(&vis3, vis, 0, s)); // [1,S,nb]
    return vis3;
}

/// One row-chunk of the block selection: the top-`kb` visible blocks per row, ascending,
/// INT_MAX past the row's count. Under `all_vis` the visibility sheet and both `where`s are
/// identities and are skipped; the fused arm reads the same claim through `qsaVisibleBoundsHost`.
pub fn qsaChunkSelect(self: *Trunk, scores: mlx.mlx_array, canonical: mlx.mlx_array, row0: c_int, rows: c_int, nb: c_int, ratio: c_int, kb: c_int, block_topk: c_int, all_vis: bool) !mlx.mlx_array {
    if (canonical.ctx == null and qsaSelectKernelEnabled() and mlx.streamIsGpu(self.s)) {
        // The whole composed tail in one dispatch; bounds are host arithmetic.
        const bounds_host = try self.allocator.alloc(i32, @intCast(rows));
        defer self.allocator.free(bounds_host);
        qsaVisibleBoundsHost(bounds_host, row0, rows, nb, ratio, all_vis);
        const bounds = try mlx.newData(bounds_host.ptr, &[_]c_int{rows}, .int32);
        defer _ = mlx.mlx_array_free(bounds);
        if (try qsaSelectTopBlocks(self.s, scores, bounds, kb)) |fused| return fused;
    }
    var vis3 = mlx.mlx_array{ .ctx = null };
    defer if (vis3.ctx != null) {
        _ = mlx.mlx_array_free(vis3);
    };
    if (!all_vis) vis3 = try qsaBlockVisibility(self, row0, rows, nb, ratio);
    if (canonical.ctx == null) {
        const transient = self.arch_state.qwen4.plans != null or @import("../tensor/plan/plan_api.zig").session.mode != .off;
        const qconsts = try self.arch_state.qwen4.qsa_consts.acquire(self.s, nb, ratio, transient);
        defer qconsts.deinit();
        return qsaSelectComposedOps(self.s, scores, vis3, qconsts.tie_bias, rows, nb, kb, block_topk, all_vis);
    }
    // `nb <= block_topk`: every block is a pick, only visibility can remove one.
    var top_idx = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(top_idx);
    try mlx.check(mlx.mlx_broadcast_to(&top_idx, canonical, &[_]c_int{ 1, rows, nb }, 3, self.s));
    return qsaSortWithInvisible(self.s, top_idx, vis3, all_vis);
}

/// Prefill block selection for the gather kernel: per row the top-k
/// visible blocks ascending, INT_MAX past the row's count ([1,S,kb]
/// int32). Row-chunked so the [n_idx, rows, nb] f32 score sheet stays
/// under `qsaScoreSheetBudget()`. `k32t` is the pooled key bank
/// [1,1,hd,nb] f32.
pub fn qsaSelectBlocks(self: *Trunk, q_rope: mlx.mlx_array, k32t: mlx.mlx_array, pooled: mlx.mlx_array, offset: c_int, seq_len: c_int, nb: c_int, block_topk: c_int, fused: bool) !mlx.mlx_array {
    const n_idx: c_int = @intCast(self.config.indexer_n_heads);
    const idx_hd: c_int = @intCast(self.config.indexer_head_dim);
    const ratio: c_int = @intCast(self.config.indexer_compress_ratio);
    const kb: c_int = @min(nb, block_topk);
    const rows_per: c_int = @intCast(qsaScoreRowsPerChunkFused(@intCast(n_idx), @intCast(nb), @intCast(seq_len), fused));
    const strides4 = [_]c_int{ 1, 1, 1, 1 };
    var canonical = mlx.mlx_array{ .ctx = null };
    defer if (canonical.ctx != null) {
        _ = mlx.mlx_array_free(canonical);
    };
    if (nb <= block_topk) {
        var ar = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ar);
        try mlx.check(mlx.mlx_arange(&ar, 0, @floatFromInt(nb), 1.0, .int32, self.s));
        canonical = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_reshape(&canonical, ar, &[_]c_int{ 1, 1, nb }, 3, self.s));
    }

    var parts: std.ArrayList(mlx.mlx_array) = .empty;
    defer {
        for (parts.items) |a| _ = mlx.mlx_array_free(a);
        parts.deinit(self.allocator);
    }
    var r0: c_int = 0;
    while (r0 < seq_len) : (r0 += rows_per) {
        const r1: c_int = @min(r0 + rows_per, seq_len);
        const rows = r1 - r0;
        var q_chunk = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(q_chunk);
        try mlx.check(mlx.mlx_slice(&q_chunk, q_rope, &[_]c_int{ 0, 0, r0, 0 }, 4, &[_]c_int{ 1, n_idx, r1, idx_hd }, 4, &strides4, 4, self.s));
        qwen4_qsa_select.qsa_index_score_graphs += 1;
        const scores = try qsaScoreSheet(self.s, q_chunk, pooled, k32t, fused);
        defer _ = mlx.mlx_array_free(scores);
        const sorted = try qsaChunkSelect(self, scores, canonical, offset + r0, rows, nb, ratio, kb, block_topk, qsaAllBlocksVisible(offset + r0, nb, ratio));
        errdefer _ = mlx.mlx_array_free(sorted);
        try parts.append(self.allocator, sorted);
    }
    if (parts.items.len == 1) return parts.pop().?;
    const vec = mlx.mlx_vector_array_new_data(parts.items.ptr, parts.items.len);
    defer _ = mlx.mlx_vector_array_free(vec);
    var merged = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(merged);
    try mlx.check(mlx.mlx_concatenate_axis(&merged, vec, 1, self.s));
    return merged;
}

pub fn qsaBatchedAttn(
    self: *Trunk,
    ctx: *ForwardCtx,
    slots: []const *ForwardCtx,
    q_rope: mlx.mlx_array,
    layer: u32,
    seq_len: c_int,
    attn_scale: f32,
) !?mlx.mlx_array {
    if (!qsaBatchedGatherEnabled()) return null;
    if (self.arch_state.qwen4.model == null) return null;
    if (ctx.arch_ctx.qwen4.qsa_mask.ctx != null) return null;
    var any_blocks = false;
    for (slots) |sc| if (sc.arch_ctx.qwen4.qsa_blocks.ctx != null) {
        any_blocks = true;
    };
    if (!any_blocks) return null;
    const ratio: c_int = @intCast(self.config.indexer_compress_ratio);
    var views = try self.allocator.alloc(DenseKVView, slots.len);
    var views_inited: usize = 0;
    defer {
        for (views[0..views_inited]) |*dv| dv.deinit();
        self.allocator.free(views);
    }
    var blks = try self.allocator.alloc(mlx.mlx_array, slots.len);
    defer self.allocator.free(blks);
    var slot_masks = try self.allocator.alloc(mlx.mlx_array, slots.len);
    defer self.allocator.free(slot_masks);
    const arms = try self.allocator.alloc(QsaArm, slots.len);
    defer self.allocator.free(arms);
    for (slots, 0..) |slot_ctx, i| {
        views[i] = try slot_ctx.cache.denseViewPacked(layer, self.s);
        views_inited += 1;
        blks[i] = slot_ctx.arch_ctx.qwen4.qsa_blocks;
        slot_masks[i] = slot_ctx.arch_ctx.qwen4.qsa_mask;
    }
    if (!qsa_batched_gather_logged) {
        qsa_batched_gather_logged = true;
        log.info("[qsa-batched-gather] engaged (slots={d} S={d})\n", .{ slots.len, seq_len });
    }
    var adaptive_nsplit = qsaAdaptiveNsplit(self, ctx);
    if (adaptive_nsplit) {
        for (slots) |slot_ctx| {
            if (!qsaAdaptiveNsplit(self, slot_ctx)) {
                adaptive_nsplit = false;
                break;
            }
        }
    }
    const stacked = try qsaBatchedGatherAttnWith(self.allocator, self.s, q_rope, views, blks, slot_masks, ratio, attn_scale, arms, @intCast(self.config.indexer_budget), adaptive_nsplit, slots[0].cache.config.scheme == .off);
    for (slots, arms) |slot_ctx, arm| {
        slot_ctx.arch_ctx.qwen4.qsa_arms.note(arm);
        if (self.spec.cost_trace.active) self.spec.cost_trace.attention |= switch (arm) {
            .mask => @as(u8, 16),
            .decode_gather => 2,
            .verify_gather => 4,
            .prefill_gather => 8,
        };
    }
    return stacked;
}

/// Whether fused QSA split-K attention may vary `nsplit` with query width `S`.
/// Disabled whenever speculative verification (MTP, DFlash2, or an active verify/capture pass)
/// can compare multi-token verify blocks against serial `S = 1` ticks.
pub fn qsaAdaptiveNsplit(self: *const Trunk, ctx: ?*const ForwardCtx) bool {
    if (self.arch_state.qwen4.mtp != null) return false;
    if (self.config.dflash.loaded) return false;
    if (self.spec_capture_ssm) return false;
    if (ctx) |c| {
        if (c.capture_ssm_seq or c.capture_layers != null) return false;
    }
    return true;
}

pub fn resetQsaPooledRope(self: *Trunk) void {
    self.arch_state.qwen4.qsa_pooled_rope.deinit();
}

pub fn markQsaPooledRopeStale(self: *Trunk) void {
    self.arch_state.qwen4.qsa_pooled_rope.stale.store(true, .release);
}

test "qsa pooled rope: one cos/sin build per forward, not one per full-attention layer" {
    // The tables are a property of the forward, not of the layer.
    try mlx.requireGpu();
    const s = mlx.gpuStream();

    var t = testTrunk("qwen4_exp");
    t.s = s;
    t.allocator = testing.allocator;
    t.config.head_dim = 256;
    t.config.partial_rotary_factor = 0.5;
    t.config.rope_theta = 10_000_000.0;
    t.config.mrope_section = .{ 11, 11, 10 };
    t.yarn = .{};
    t.fwd_gen = 0;
    t.cells = .{};
    t.arch_state.qwen4.qsa_pooled_rope = .{};
    defer t.arch_state.qwen4.qsa_pooled_rope.deinit();

    var cache = try KVCache.init(testing.allocator, 1);
    defer cache.deinit();
    var seq_off: usize = 0;
    var ctx: ForwardCtx = .{ .cache = &cache, .moe_seq_offset = &seq_off, .ssm_entries = null, .capture_hidden = null, .vision_embeddings = null };

    const rope_dims: c_int = 128;
    const base: c_int = 96;
    const step: c_int = 4; // = indexer_compress_ratio
    const n: c_int = 5;

    const cs = try qsaPooledCosSin(&t, &ctx, rope_dims, base, step, n, .bfloat16);
    try testing.expectEqual(@as(usize, 1), t.arch_state.qwen4.qsa_pooled_rope.builds);
    for (0..11) |_| {
        const again = try qsaPooledCosSin(&t, &ctx, rope_dims, base, step, n, .bfloat16);
        try testing.expect(again.cos.ctx == cs.cos.ctx and again.sin.ctx == cs.sin.ctx);
    }
    try testing.expectEqual(@as(usize, 1), t.arch_state.qwen4.qsa_pooled_rope.builds);

    var data: [@as(usize, @intCast(n)) * 128]f32 = undefined;
    for (&data, 0..) |*d, i| d.* = @floatFromInt((i % 37) + 1);
    const xshape = [_]c_int{ 1, 1, n, 128 };
    const xf = mlx.mlx_array_new_data(&data, &xshape, 4, .float32);
    defer _ = mlx.mlx_array_free(xf);
    var x = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x);
    try mlx.check(mlx.mlx_astype(&x, xf, .bfloat16, s));
    const hoisted = try t.ropeApplyCosSin(x, rope_dims, cs.cos, cs.sin);
    defer _ = mlx.mlx_array_free(hoisted);
    const per_layer = try t.ropeAtPositions(x, rope_dims, t.config.rope_theta, @floatFromInt(base), @floatFromInt(step), n);
    defer _ = mlx.mlx_array_free(per_layer);
    try testing.expectEqual(@as(f32, 0.0), try attn256MaxDiff(hoisted, per_layer, s));

    // A new forward at the same position hits: the forward counter is not in the key.
    t.fwd_gen += 1;
    _ = try qsaPooledCosSin(&t, &ctx, rope_dims, base, step, n, .bfloat16);
    try testing.expectEqual(@as(usize, 1), t.arch_state.qwen4.qsa_pooled_rope.builds);
    _ = try qsaPooledCosSin(&t, &ctx, rope_dims, base + step, step, n, .bfloat16);
    try testing.expectEqual(@as(usize, 2), t.arch_state.qwen4.qsa_pooled_rope.builds);

    // The M-RoPE arm is a different table at the same (base, step, n).
    const pos = try testing.allocator.alloc(i32, 3 * 256);
    defer testing.allocator.free(pos);
    for (pos, 0..) |*p, i| p.* = @intCast(i % 256);
    ctx.arch_ctx.qwen4.mrope_pos = pos;
    ctx.arch_ctx.qwen4.mrope_total = 256;
    const m = try qsaPooledCosSin(&t, &ctx, rope_dims, base + step, step, n, .bfloat16);
    try testing.expectEqual(@as(usize, 3), t.arch_state.qwen4.qsa_pooled_rope.builds);
    const direct = try t.mropeCosSinAt(.{ .pos = pos, .total = 256, .delta = 0 }, @intCast(base + step), @intCast(step), @intCast(n), .bfloat16);
    defer _ = mlx.mlx_array_free(direct.cos);
    defer _ = mlx.mlx_array_free(direct.sin);
    try testing.expectEqual(@as(f32, 0.0), try attn256MaxDiff(m.cos, direct.cos, s));
    try testing.expectEqual(@as(f32, 0.0), try attn256MaxDiff(m.sin, direct.sin, s));
    for (0..11) |_| _ = try qsaPooledCosSin(&t, &ctx, rope_dims, base + step, step, n, .bfloat16);
    try testing.expectEqual(@as(usize, 3), t.arch_state.qwen4.qsa_pooled_rope.builds);
}

test "qsa pooled rope: a mark from another thread is observed by the next lookup" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();

    var t = testTrunk("qwen4_exp");
    t.s = s;
    t.allocator = testing.allocator;
    t.config.head_dim = 256;
    t.config.partial_rotary_factor = 0.5;
    t.config.rope_theta = 10_000_000.0;
    t.config.mrope_section = .{ 11, 11, 10 };
    t.yarn = .{};
    t.fwd_gen = 0;
    t.cells = .{};
    t.arch_state.qwen4.qsa_pooled_rope = .{};
    defer t.arch_state.qwen4.qsa_pooled_rope.deinit();

    var cache = try KVCache.init(testing.allocator, 1);
    defer cache.deinit();
    var seq_off: usize = 0;
    var ctx: ForwardCtx = .{ .cache = &cache, .moe_seq_offset = &seq_off, .ssm_entries = null, .capture_hidden = null, .vision_embeddings = null };

    const rope_dims: c_int = 128;
    const base: c_int = 96;
    const step: c_int = 4;
    const n: c_int = 5;

    _ = try qsaPooledCosSin(&t, &ctx, rope_dims, base, step, n, .bfloat16);
    try testing.expectEqual(@as(usize, 1), t.arch_state.qwen4.qsa_pooled_rope.builds);

    const Worker = struct {
        fn run(xfm: *Trunk) void {
            markQsaPooledRopeStale(xfm);
        }
    };
    const th = try std.Thread.spawn(.{}, Worker.run, .{&t});
    th.join();
    try testing.expect(t.arch_state.qwen4.qsa_pooled_rope.stale.load(.acquire));
    _ = try qsaPooledCosSin(&t, &ctx, rope_dims, base, step, n, .bfloat16);
    try testing.expectEqual(@as(usize, 2), t.arch_state.qwen4.qsa_pooled_rope.builds);
}

test "the warm's packed tail is the narrowest past the aligned kernel, over the fewest keys the packed gather serves" {
    const t = std.testing;
    for ([_][2]u64{ .{ 2048, 4 }, .{ 8, 4 } }) |geo| {
        const tail = packedGatherTail(geo[0], geo[1]).?;
        const rows: c_int = @intCast(tail[1]);
        const kv: u64 = tail[0] + tail[1];
        const kb = struct {
            fn at(k: u64, g: [2]u64) c_int {
                return @intCast(@min(k / g[1], g[0] / g[1]));
            }
        }.at;
        try t.expect(!qwen4_qsa_attn.qsaSparseAttnServes(true, rows));
        try t.expect(qsaPackedGatherServes(rows, @intCast(kv), kb(kv, geo), @intCast(geo[1])));
        try t.expect(!qsaPackedGatherServes(rows, @intCast(kv - geo[1]), kb(kv - geo[1], geo), @intCast(geo[1])));
        try t.expect(tail[0] > geo[0]);
    }
    try t.expectEqual(@as(?[2]usize, null), packedGatherTail(0, 4));
}

test "qsaAdaptiveNsplit disables width-dependent split-K for MTP, DFlash2, and active verify/capture" {
    var tr = testTrunk("qwen4_exp");
    tr.spec_capture_ssm = false;
    var cache = try KVCache.init(testing.allocator, 1);
    defer cache.deinit();
    var seq_off: usize = 0;
    var ctx: ForwardCtx = .{
        .cache = &cache,
        .moe_seq_offset = &seq_off,
        .ssm_entries = null,
        .capture_hidden = null,
        .vision_embeddings = null,
    };

    // Plain decode/prefill with no speculative drafter or capture: adaptive split-K allowed.
    try testing.expect(qsaAdaptiveNsplit(&tr, &ctx));
    try testing.expect(qsaAdaptiveNsplit(&tr, null));

    // DFlash2 loaded: keep nsplit width-invariant across serial and verify widths.
    tr.config.dflash.loaded = true;
    try testing.expect(!qsaAdaptiveNsplit(&tr, &ctx));
    try testing.expect(!qsaAdaptiveNsplit(&tr, null));
    tr.config.dflash.loaded = false;

    // Active speculative verify pass (`spec_capture_ssm` or `ctx.capture_ssm_seq`): width-invariant.
    tr.spec_capture_ssm = true;
    try testing.expect(!qsaAdaptiveNsplit(&tr, &ctx));
    tr.spec_capture_ssm = false;

    ctx.capture_ssm_seq = true;
    try testing.expect(!qsaAdaptiveNsplit(&tr, &ctx));
    ctx.capture_ssm_seq = false;

    // Legacy DFlash capture (`ctx.capture_layers != null`): width-invariant.
    var cap: trunk_mod.CaptureLayers = .{ .ids = &.{}, .out = &.{} };
    ctx.capture_layers = &cap;
    try testing.expect(!qsaAdaptiveNsplit(&tr, &ctx));
    ctx.capture_layers = null;

    // MTP loaded: width-invariant.
    const dummy_mtp: @TypeOf(tr.arch_state.qwen4.mtp.?) = undefined;
    tr.arch_state.qwen4.mtp = dummy_mtp;
    defer tr.arch_state.qwen4.mtp = null;
    try testing.expect(!qsaAdaptiveNsplit(&tr, &ctx));
}

test "qsa scatter batched decode matches solo history across a pool boundary" {
    try mlx.requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer mlx.engine.enabled = was;
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();
    var tr: qwen4_qsa_select.QsaPoolTestTrunk = undefined;
    try tr.init(s, true);
    defer tr.deinit();
    tr.t.arch_state.qwen4.exec_caches_owned = false;
    var rng = std.Random.DefaultPrng.init(473);
    var fa: FullAttnWeights = undefined;
    fa.idx_k_norm = try test_support.testRandUniformBf16(rng.random(), &.{128}, 0.25, 1.75, s);
    defer _ = mlx.mlx_array_free(fa.idx_k_norm);
    var cache = try KVCache.init(testing.allocator, 1);
    defer cache.deinit();
    var offset: usize = 0;
    var entries: [4]SSMCacheEntry = @splat(.{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = true, .aux_ext = qwen4_qsa_state.qsaAccelSlot(.{ .end_rows = 128, .reserve_rows = 128 }) });
    defer for (&entries) |*e| qwen4_qsa_state.ssmFreeQsaState(e);
    var ctxs: [2]ForwardCtx = @splat(.{ .cache = &cache, .moe_seq_offset = &offset, .ssm_entries = null, .capture_hidden = null, .vision_embeddings = null });
    for (&ctxs, 0..) |*ctx, i| ctx.arch_ctx.qwen4.qsa_entry = &entries[i];
    for ([_]c_int{ 34, 1, 1 }) |width| {
        const qk = try test_support.attn256RandBf16(rng.random(), &.{ 2, width, 640 }, s);
        defer _ = mlx.mlx_array_free(qk);
        const before = mlx.engine.stats().dispatches;
        const mask = try qsaMaskBatched(&tr.t, &.{ &ctxs[0], &ctxs[1] }, qk, &fa, 0);
        defer _ = mlx.mlx_array_free(mask);
        if (offset == 34) try testing.expectEqual(before + 1, mlx.engine.stats().dispatches);
        for (&ctxs, 0..) |*ctx, i| {
            const j: c_int = @intCast(i);
            const row = try @import("../tensor/api.zig").slice(qk, &.{ j, 0, 0 }, &.{ j + 1, width, 640 }, &.{ 1, 1, 1 });
            defer _ = mlx.mlx_array_free(row);
            const ref = &entries[i + 2];
            const m = try qsaMaskFromQk(&tr.t, ctx, row, &fa, ref, @intCast(offset), 0, 1, width, 0);
            defer _ = mlx.mlx_array_free(m);
            if (offset != 0) {
                try testing.expectEqual(0, try qwen4_qsa_select.qsaPoolBitMismatches(ref.aux_state, entries[i].aux_state, s));
                try testing.expectEqual(0, try qwen4_qsa_select.qsaPoolBitMismatches(ref.qsa_pooled, entries[i].qsa_pooled, s));
            }
        }
        offset += @intCast(width);
    }
}

test "qwen4 packedGatherTail rejects unrepresentable geometry and empty selections" {
    const huge = @as(u64, std.math.maxInt(c_int)) + 1;
    try std.testing.expect(packedGatherTail(huge, huge) == null);
    try std.testing.expect(packedGatherTail(std.math.maxInt(u64), 4) == null);
    try std.testing.expect(packedGatherTail(1, 4) == null);
    try std.testing.expect(packedGatherTail(3, 4) == null);
    try std.testing.expect(packedGatherTail(2048, 4) != null);
}
