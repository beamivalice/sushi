//! Isolated legacy dynamic / off-ledger MLX bill estimator (host tier). Rank 4 leaf in the
//! bills DAG: imports Ranks 0..3 (`bills_machine.zig`, `bills_policy.zig`, `bills_ledger.zig`),
//! never `streaming_budget.zig` or `bills.zig`. Preserves 1.x behavior (`--ssd-budget-gb`,
//! `--ds41-mlx-engine`, `--qwen-mlx-engine`, dynamic MLX pool formulas, per-request/adaptive
//! prefill chunking, and warm/load bills) cleanly isolated for removal in Sushi 2.0.
const std = @import("std");
const arch_config = @import("arch/config.zig");
const settings_resolve = @import("settings_resolve.zig");
const cooler_side = @import("cooler_side.zig");
const trunk = @import("trunk.zig");
const sushi_exl3 = @import("sushi_exl3");
const model_mod = @import("model.zig");
const log = @import("log.zig");
const prefix_cache_mod = @import("prefix_cache.zig");
const metrics = @import("status.zig");
const mtp_plan = @import("mtp_plan.zig");
const prefill_plan = @import("prefill_plan.zig");
const mtp_mod = @import("mtp.zig");
const gpu_mem = @import("gpu_mem.zig");
const launch_state = @import("server_state.zig");
const bills_machine = @import("bills_machine.zig");
const bills_policy = @import("bills_policy.zig");
const bills_ledger = @import("bills_ledger.zig");
const pool_class = @import("tensor/pool_class.zig");
const testing = std.testing;

pub fn autoContextFor(config: *const model_mod.ModelConfig) u32 {
    if (bills_policy.billedAutoContext(config)) return bills_policy.billedAdvertisedContext(config, computeMemoryContext(config));
    return bills_policy.autoContextFrom(computeMemoryContext(config), config.contextCap(), config.defaultContext());
}

pub fn getEffectiveContextLength(config: *const model_mod.ModelConfig) u32 {
    if (bills_policy.manualContext(config) > 0) return bills_policy.manualContext(config);
    if (config.pinned_context > 0) return config.pinned_context;
    // Not pinned yet (a discovery stub that was never loaded): compute from
    // current GPU memory rather than a fixed 16K cap.
    return autoContextFor(config);
}

/// The KV a streamed load plans to hold: the second term of the
/// budget-vs-wired-limit admission.
pub fn expertStreamingPlannedKvBytes(config: *const model_mod.ModelConfig) u64 {
    if (bills_ledger.ledgerRequestBeforeLoad(config, bills_ledger.expertStreamingPlannedSeq(config))) |bill| return bill;
    const kv_bits = bills_policy.defaultKvBits(config);
    return bills_policy.sessionBytesPerToken(config, kv_bits) *| bills_ledger.expertStreamingPlannedSeq(config) +| bills_policy.slotRingBytes(config, kv_bits);
}

pub fn expertStreamingServingBytes(config: *const model_mod.ModelConfig) u64 {
    const seq: u64 = bills_ledger.expertStreamingPlannedSeq(config);
    if (bills_ledger.ledgerRequestBeforeLoad(config, seq)) |bill| return bill;
    // A request picks its own rung against free memory, and an unpinned arch's load-time pin is memory-sized after
    // this check, so the load must only prove the ladder's floor fits — or the max a bound named.
    const b = bills_ledger.chunkBoundsOf(config);
    const chunk: u64 = if (config.pinned_prefill_chunk > 0) config.pinned_prefill_chunk else perRequestFloorWidth(config) orelse
        (if (b.max_given) b.max else b.min);
    // The load's own staging term already holds the decode pool.
    return prefillNeededAtChunk(config, @max(seq, chunk), 2048, bills_policy.defaultKvBits(config), chunk, .{}) -| config.expert_fill_peak_bytes -| config.expertPoolBytes();
}

/// What a load on the ledger commits beside its weights and slots that is known before it loads: the bill's margin,
/// its fixed held-restore-points host line (`heldPointsBill`), and the lower bound of its arena, the forward of the
/// narrowest chunk it may fix (`warmFloorChunkBytes`, respecting `--prefill-chunk-min` since an arena only grows with
/// the chunk). The pool's kept buffers and the pipelines are known only once the load made them: the ledger, held to
/// the same budget (`static_bill.budgetWithin`), refuses a load whose measured bill is past it. 0 for a load off the ledger.
pub fn ledgerBesideLoadBytes(config: *const model_mod.ModelConfig) u64 {
    return bills_ledger.ledgerBesideLoadBytesFor(config, warmFloorChunkBytes(config));
}

/// The prefill working set that is NOT the KV cache: score scratch, the
/// quantized-KV dequant, and the QKV/MLP transient envelope — all bounded by
/// the prefill CHUNK, at the widest chunk any prompt on this model can run.
///
/// It is a one-off reserve, not a per-token cost. `computeMemoryContext` used
/// to bill the MLP envelope (`8 × max(hidden, ffn) × 2`) against every token of
/// CONTEXT: 272 KB/token beside a 64 KB/token KV cache, i.e.
/// 81% of the budget spent on a transient that never scales with the context
/// length, which caps a 16 GB Mac under 4k tokens whatever the weights cost.
/// The peak above steady state is flat in prompt length and tracks the chunk.
///
/// Same estimator as the admission guard with the KV term zeroed, because the
/// KV cache is exactly what the sizer is solving for.
pub fn prefillTransientReserve(config: *const model_mod.ModelConfig, kv_bits: u64, chunk: u64) u64 {
    return prefillTransientReserveAtKv(config, kv_bits, chunk, chunk);
}

/// `prefillTransientReserve` with the KV length made explicit. The load-time sizer asks at
/// `kv = chunk`; a per-chunk decision has a KV, and the attention score sheet and the QSA
/// sheet are linear in it (~0.5 GB under-billed at the default sheet, ~9 GB at 4096 MB).
pub fn prefillTransientReserveAtKv(
    config: *const model_mod.ModelConfig,
    kv_bits: u64,
    chunk: u64,
    kv_len: u64,
) u64 {
    const seq: u64 = @max(kv_len, chunk);
    if (bills_policy.archHook("transientReserve", u64, config, .{ kv_bits, chunk, seq })) |reserve| return reserve;
    return prefillMemoryNeeded(
        seq,
        config.num_attention_heads,
        config.num_key_value_heads,
        0,
        config.head_dim,
        config.prefillScoreHeadDim(),
        config.hidden_size,
        prefillFfnWidth(config),
        kv_bits,
        chunk,
        config.prefillAttnKeys(seq),
        prefillStreamBytesPerToken(config),
        prefillDequantWeightBytes(config),
        .{
            .state_bytes = if (bills_policy.mtpHeadDefaultOn(config)) bills_policy.mtpHeadRingBytes(config) else 0,
            .qsa_ring_bytes = bills_policy.slotRingBytes(config, kv_bits),
            .dequant_scratch_bytes = kvDequantScratchBytes(config, seq, @min(chunk, seq)),
            .uplift_16ths = fittedNet16ths(config, seq),
        },
    ) + forwardWidthBytes(config, kv_bits, @min(chunk, @max(seq, 1)), seq, false) +
        (if (config.expert_streaming) config.expert_fill_peak_bytes else 0) +
        bills_machine.cadenceInflightBytes(bills_machine.mlx_mb_per_buffer);
}

/// The composed score sheet a ringed arch's SLIDING layers build where
/// `sushi_attn_pd` does not serve their band + sink attention. Their attention
/// is a band, so one layer's sheet is `[heads, fwd, window + fwd - 1]` whatever
/// the prompt length. Billed at `MOE_PREFILL_COEXIST` layers, the same
/// coexistence the other per-layer prefill transients are billed at. Where the
/// dispatch's own predicate (`slidingPrefillFused`) holds there is no sheet, but a
/// width under the fused kernel's floor builds one: a fused width bills the widest
/// composed one, so the bill never falls as the prompt grows.
pub fn slidingBandScoreBytes(config: *const model_mod.ModelConfig, fwd: u64) u64 {
    if (config.swaRingTokens() == 0) return 0;
    const rows: u64 = if (trunk.slidingPrefillFused(config, fwd)) @as(u64, @intCast(trunk.FUSED256_MIN_Q_LEN)) - 1 else fwd;
    const keys: u64 = @as(u64, config.sliding_window) +| rows -| 1;
    return MOE_PREFILL_COEXIST *| @as(u64, config.num_attention_heads) *| rows *| keys *| 2;
}

/// The bf16 copy a source FP8 linear dequantizes into when a forward is wider than its GEMV.
pub fn fp8DequantScratchBytes(config: *const model_mod.ModelConfig, fwd: u64) u64 {
    return bills_policy.archHook("fp8Scratch", u64, config, .{fwd}) orelse 0;
}

/// Whether zero-middleman INT8 NAX prefill serves every trellis trunk linear in `config`,
/// eliminating the decoded f16 weight scratch (`DECODED_SCRATCH_BYTES`).
fn trunkInt8ServesConfig(config: *const model_mod.ModelConfig) bool {
    const dec = config.trunk_quant orelse return false;
    if (!sushi_exl3.kernels.int8PrefillActive()) return false;
    const rate: sushi_exl3.format.Rate = config.trunk_quant_rate orelse blk: {
        if (dec.table) |ti| if (ti < sushi_exl3.codebook_tables.tables.len) break :blk sushi_exl3.codebook_tables.tables[ti].rateOf(0);
        break :blk .{ .n = 64 };
    };
    if (sushi_exl3.format.int8WeightScale(dec, rate) == null) return false;
    const h: u64 = config.hidden_size;
    if (h == 0 or @rem(h, 128) != 0) return false;
    const v_hd: u64 = if (config.v_head_dim != 0) config.v_head_dim else config.head_dim;
    const g_hd: u64 = if (config.global_head_dim != 0) config.global_head_dim else config.head_dim;
    const g_vhd: u64 = if (config.global_v_head_dim != 0) config.global_v_head_dim else if (config.global_head_dim != 0) config.global_head_dim else v_hd;
    const dims = [_]u64{
        h,
        @as(u64, config.num_attention_heads) * config.head_dim,
        @as(u64, config.num_key_value_heads) * config.head_dim,
        @as(u64, config.num_key_value_heads) * v_hd,
        @as(u64, config.num_global_key_value_heads) * g_hd,
        @as(u64, config.num_global_key_value_heads) * g_vhd,
        if (config.intermediate_size_declared) @as(u64, config.intermediate_size) else 0,
        config.shared_expert_intermediate_size,
        @as(u64, config.linear_num_key_heads) * config.linear_key_head_dim,
        @as(u64, config.linear_num_value_heads) * config.linear_value_head_dim,
    };
    for (dims) |d| {
        if (d == 0) continue;
        const dc = std.math.cast(c_int, d) orelse return false;
        if (!sushi_exl3.kernels.int8NaxServes(dec, rate, dc)) return false;
    }
    return true;
}

/// The f16 weight a trellis trunk linear decodes into when a forward is wide enough for MLX's GEMM
/// (`trunk_gemm.decodedServes`).
pub fn trunkDecodeScratchBytes(config: *const model_mod.ModelConfig, fwd: u64) u64 {
    if (config.trunk_quant == null or fwd < @as(u64, @intCast(sushi_exl3.trunk_gemm.DECODED_MIN_ROWS))) return 0;
    if (!sushi_exl3.trunk_gemm.decodedCanServe()) return 0;
    if (trunkInt8ServesConfig(config)) return 0;
    return sushi_exl3.trunk_gemm.DECODED_SCRATCH_BYTES;
}

/// The most keys a decode tick rebuilds dense, below the packed decode arms' floor; each arch whose decode kernels
/// have such a floor pins its own against it.
pub const DECODE_REBUILD_KEYS_MAX: u64 = 4095;

/// Dense bytes ONE layer's `KVCache.denseView` rebuild costs at this prompt
/// length — the quantized-KV prefill transient, which the eval cadence bounds
/// to a layer at a time. Zero unless the generic `2 · seq · kv_heads · hdim ·
/// 2` cannot say it: on a ringed arch the sliding layers rebuild a WINDOW, and
/// the layers that rebuild the sequence have their own head count and two
/// different K and V widths (mimo_v2: 4 heads of 192+128, against the generic
/// 8 heads of 192 twice — 2.4x).
pub fn kvDequantScratchBytes(config: *const model_mod.ModelConfig, seq: u64, fwd: u64) u64 {
    if (kvRebuildRowsCap(config, fwd) == null) return 0;
    return kvRebuildDenseBytes(config, seq, fwd);
}

/// The dense KV one layer rebuilds at a forward of `fwd` rows: its rows (`kvRebuildRowsCap`, the whole sequence where
/// the arch names no cap) at its K and V widths.
pub fn kvRebuildDenseBytes(config: *const model_mod.ModelConfig, seq: u64, fwd: u64) u64 {
    const seq_rows = kvRebuildRowsCap(config, fwd) orelse std.math.maxInt(u64);
    var widest: u64 = 0;
    var li: u32 = 0;
    while (li < config.num_hidden_layers) : (li += 1) widest = @max(widest, kvRebuildRows(config, seq, seq_rows, li) *| config.layerKvBytes(li));
    return widest;
}

/// The most one layer holds while it rebuilds its dense KV on Sushi Cooler: the engine's dequantize copies the packed
/// codes, scales and biases (bf16, one per group) of the half it reads contiguous from the cache's strided slice, so K's
/// copy sits beside K and V's beside both. A slice that fills its buffer is shared, not copied: then this is over.
pub fn kvRebuildPeakBytes(config: *const model_mod.ModelConfig, kv_bits: u64, seq: u64, fwd: u64) u64 {
    const seq_rows = kvRebuildRowsCap(config, fwd) orelse std.math.maxInt(u64);
    // A bill asked at packed bits for a load configured dense prices the affine cache those bits store.
    const kv = bills_policy.configuredKvQuantFor(config);
    const group: u64 = if (kv.isQuant()) kv.group_size else trunk.KVQuantConfig.engine_default.group_size;
    var widest: u64 = 0;
    var li: u32 = 0;
    while (li < config.num_hidden_layers) : (li += 1) {
        const rows = kvRebuildRows(config, seq, seq_rows, li);
        const heads: u64 = config.layerKVHeads(li);
        const k: u64 = config.layerHeadDim(li);
        const v: u64 = config.layerVHeadDim(li);
        const packed_k = heads * (k * kv_bits / 8 + k / group * 2 * 2);
        const packed_v = heads * (v * kv_bits / 8 + v / group * 2 * 2);
        widest = @max(widest, rows *| @max(heads * k * 2 + packed_k, heads * (k + v) * 2 + packed_v));
    }
    return widest;
}

/// The rows a layer of the sequence's rebuilds dense at a forward of `fwd` rows, at most; null where the arch names no
/// cap, and every caching layer rebuilds the whole sequence.
fn kvRebuildRowsCap(config: *const model_mod.ModelConfig, fwd: u64) ?u64 {
    // A QSA layer rebuilds only what a forward of this width cannot gather in place.
    const qsa_rows: ?u64 = bills_policy.archHook("denseRebuildRows", u64, config, .{fwd});
    if (config.swaRingTokens() == 0 and qsa_rows == null) return null;
    // A layer whose prefill attention reads the PACKED cache one dispatch at a
    // time (`transformer.fusedSdpaPrefillKv`) never rebuilds more than a
    // dispatch's keys, at `MOE_PREFILL_COEXIST` of them — the dispatches are
    // serially dependent through the softmax carry, so this is the ceiling.
    // The kill switch takes the width off `prefillHeadDimFused` and the whole
    // rebuild comes back with it. A decode rebuilds whole below the packed arms' floor.
    return if (qsa_rows) |rows| rows else if (trunk.prefillHeadDimFused(config.prefillScoreHeadDim()))
        @max(MOE_PREFILL_COEXIST *| @as(u64, @intCast(trunk.PACKED_KV_SLICE_MAX)), DECODE_REBUILD_KEYS_MAX)
    else
        std.math.maxInt(u64);
}

fn kvRebuildRows(config: *const model_mod.ModelConfig, seq: u64, seq_rows: u64, li: u32) u64 {
    return if (config.isKvPerTokenLayer(li)) @min(seq, seq_rows) else @min(seq, config.swaRingTokens());
}

/// Bytes per (query, key) the QSA prefill holds for ONE live layer past the
/// indexer budget: the `[S, kv]` bool mask, its additive copy for the sdpa
/// arm, and the f32 indexer scores over kv/4 blocks (4 bytes/block = 1/key).
const QSA_MASK_BYTES_PER_KEY: u64 = 4;

/// qwen4_exp sparse attention materializes a `[S, kv]` mask per layer that
/// no envelope term models: 4096 x 25k keys = 410 MB, and a tight box met it
/// as a Metal OOM at 25k+. Zero for every arch without an indexer. The sizer
/// bills it at kv = chunk (no prompt yet); the admission guard at the real
/// prompt length.
pub fn qsaMaskBytes(config: *const model_mod.ModelConfig, fwd: u64, kv: u64) u64 {
    if (config.indexer_budget == 0) return 0;
    // Prefill widths gather by block index (row-chunked score sheet, no
    // [S, kv] mask); decode/verify widths still build the dense mask.
    if (bills_policy.archHook("gatheredMaskBytes", u64, config, .{ fwd, kv })) |bytes| return bytes;
    const mask = QSA_MASK_BYTES_PER_KEY * fwd * kv;
    return if (cooler_side.onEngine(config)) mask else mask * 5 / 4;
}

/// How much of the post-weights serving budget a ONE-OFF prefill transient may
/// claim before the chunk steps down. A quarter: past that the machine is
/// trading the whole session's context for one forward's speed, which is the
/// trade that reported a 1024-token context on a 16 GB Mac.
pub const PREFILL_RESERVE_BUDGET_SHARE: u64 = 4;

/// PURE: the widest prefill chunk THIS machine can afford for THIS model.
///
/// The chunk multiplies the biggest term in the memory bill, so a small Mac
/// cannot afford the envelope a large one reserves; this ties the chunk to the
/// machine's memory.
///
/// Never raises anything: `effectivePrefillChunk` takes the MIN of this and the
/// model's `--prefill-chunk-max`, and a given `--prefill-chunk-min` it cannot reach refuses the load.
///
/// It does not read the hot-cache ask: the clamp downstream subtracts this chunk's reserve
/// from the cache's headroom, so feeding the ask in here was non-monotone (a bigger
/// `--prefix-cache-mem` stepped the chunk down and handed the cache MORE bytes). The chunk is
/// sized against the serving budget alone; the cache is the residual claimant. `ctx_kv_bytes`
/// is the KV a pinned context has already spoken for (0 under auto-context).
/// The byte cap one prefill forward's transient may claim, and the one place the sizer's two
/// changes (dropping the ask, adding the ctx bar) are gated by arch; every other arch keeps
/// the previous arithmetic.
pub fn prefillChunkCap(
    config: *const model_mod.ModelConfig,
    ceiling: u64,
    active_mem: u64,
    ctx_kv_bytes: u64,
    hot_cache_ask: u64,
) u64 {
    if (!config.longCtxGated()) {
        // Ungated: the ask is spoken for, and a quarter of what is left is the whole cap.
        const spoken_for: u64 = active_mem +| hot_cache_ask;
        return (ceiling -| spoken_for) / PREFILL_RESERVE_BUDGET_SHARE;
    }
    const serving_budget: u64 = ceiling -| active_mem;
    // Two ask-independent bars: a share of the serving budget, and whatever the pinned context leaves less a cache worth having.
    const share_bar: u64 = serving_budget / PREFILL_RESERVE_BUDGET_SHARE;
    // The ctx bar can only ever narrow; `--ctx-size` is a cap, not an allocation, so it can pin
    // chunk 512 for the life of a process. The narrowing is logged.
    const ctx_bar: u64 = (serving_budget -| ctx_kv_bytes) -| bills_policy.HOT_CACHE_FLOOR_BYTES;
    return @min(share_bar, ctx_bar);
}

pub fn resolvePrefillChunk(
    config: *const model_mod.ModelConfig,
    kv_bits: u64,
    ceiling: u64,
    active_mem: u64,
    ctx_kv_bytes: u64,
    hot_cache_ask: u64,
) u32 {
    if (bills_policy.archHook("neutralChunkWidth", u32, config, .{})) |width| return contextNeutralChunk(config, kv_bits, ceiling, active_mem, width);
    const cap: u64 = prefillChunkCap(config, ceiling, active_mem, ctx_kv_bytes, hot_cache_ask);
    for (bills_policy.PREFILL_CHUNK_LADDER) |chunk| {
        if (prefillTransientReserve(config, kv_bits, chunk) <= cap) return chunk;
    }
    // Nothing fits the share — the model barely fits at all. Take the narrowest
    // rung: it is the smallest bill this box can be asked for, and returning 0
    // would read as "not pinned" and hand the forward the launch width.
    return bills_policy.PREFILL_CHUNK_LADDER[bills_policy.PREFILL_CHUNK_LADDER.len - 1];
}

/// The widest rung, at most `width` (the arch's numerics width), that advertises the same auto context as the
/// narrowest: the bill `max_safe_context` and admission charge decides, not a share of free memory. GLM and DeepSeek,
/// whose per-token state is small beside their prefill transient.
pub fn contextNeutralChunk(config: *const model_mod.ModelConfig, kv_bits: u64, ceiling: u64, active_mem: u64, width: u32) u32 {
    const narrowest = bills_policy.PREFILL_CHUNK_LADDER[bills_policy.PREFILL_CHUNK_LADDER.len - 1];
    const floor = advertisedContextAt(config, kv_bits, ceiling, active_mem, narrowest);
    for (bills_policy.PREFILL_CHUNK_LADDER) |chunk| {
        if (chunk > width) continue;
        if (advertisedContextAt(config, kv_bits, ceiling, active_mem, chunk) >= floor) return chunk;
    }
    return narrowest;
}

pub fn advertisedContextAt(config: *const model_mod.ModelConfig, kv_bits: u64, ceiling: u64, active_mem: u64, chunk: u64) u32 {
    return bills_policy.autoContextFrom(memoryContextAtChunk(config, kv_bits, ceiling, active_mem, chunk), config.contextCap(), config.defaultContext());
}

/// The chunk this model is billed at, and therefore runs at. `chunk_override` (0 = none)
/// mirrors `prefill_plan.effectivePrefillChunk`'s precedence.
pub fn billedPrefillChunk(
    config: *const model_mod.ModelConfig,
    kv_bits: u64,
    ceiling: u64,
    active_mem: u64,
    ctx_kv_bytes: u64,
    hot_cache_ask: u64,
    chunk_override: u32,
) u32 {
    if (chunk_override > 0) return chunk_override;
    return resolvePrefillChunk(config, kv_bits, ceiling, active_mem, ctx_kv_bytes, hot_cache_ask);
}

/// The context KV the chunk sizer must leave standing: the pinned context's bill under an
/// explicit `--ctx-size`, 0 while the context is auto (the auto sizer adapts to the rung).
pub fn sizerCtxKvBytes(config: *const model_mod.ModelConfig, kv_bits: u64) u64 {
    if (bills_policy.manualContext(config) == 0) return 0;
    return bills_policy.sessionBytesPerToken(config, kv_bits) *| bills_policy.manualContext(config) +| bills_policy.slotRingBytes(config, kv_bits);
}

/// The full-context admission bill at the width a requested launch can run.
/// An explicit launch width is priced as requested; auto picks the per-request floor.
pub fn sushiContextBytesAt(config: *const model_mod.ModelConfig, context: u32, kv_bits: u64) struct { bytes: u64, chunk: u64 } {
    const chunk = sushiContextWidth(config, context);
    return .{
        .bytes = contextNeed(config, context, kv_bits, chunk, .{ .mtp_on = bills_policy.mtpHeadDefaultOn(config) }),
        .chunk = chunk,
    };
}

/// The width the max-context search prices a context at: the per-request floor, else the load's pin, else the max.
pub fn sushiContextWidth(config: *const model_mod.ModelConfig, context: u32) u64 {
    if (config.static_prefill_chunk != 0) return config.static_prefill_chunk;
    const b = bills_ledger.chunkBoundsOf(config);
    const rung: u32 = perRequestFloorWidth(config) orelse
        (if (config.pinned_prefill_chunk > 0) config.pinned_prefill_chunk else b.max);
    return rungWidth(config, context, rung, config.longCtxGated());
}

/// The dearest request a context of `ctx` tokens can be asked for, over every split of it between prompt and reply: what
/// every context the server names (advertised, admitted at load, or in a refusal) is priced at. On Sushi Cooler a split's
/// bill never falls as its prompt grows (the cache holds the request's last row from its first chunk, so nothing regrows in
/// decode), and the prompt alone is the dearest. On MLX it grows with its prompt except where its cache stops needing a decode
/// regrow (the longest prompt that still regrows is the dearest below it, `longestRegrowingPrompt`) and where a reservation
/// starts holding the reply, so those splits are priced beside the prompt alone: no other split is dearer.
pub fn contextNeed(config: *const model_mod.ModelConfig, ctx: u64, kv_bits: u64, chunk: u64, warm: WarmPrefix) u64 {
    const alone = splitNeed(config, ctx, ctx, kv_bits, chunk, warm);
    if (!config.reservesKvCapacity() or cooler_side.onEngine(config)) return alone;
    const edge = trunk.KVCache.RESERVE_MIN_TOKENS;
    var most = alone;
    if (ctx >= edge) most = @max(most, splitNeed(config, ctx, edge - 1, kv_bits, chunk, warm));
    if (longestRegrowingPrompt(config, ctx, kv_bits, chunk, warm)) |p| {
        if (p != edge - 1 or ctx < edge) most = @max(most, splitNeed(config, ctx, p, kv_bits, chunk, warm));
    }
    return most;
}

/// The longest prompt of a `ctx`-token context whose request still regrows its cache in decode (`decodeRegrowBytes`): a
/// longer prompt's own capacity holds its reply, and no prompt under the reservation edge regrows past it. Null where none
/// does. A request's capacity after its prefill never falls as its prompt grows, so one bisection finds it.
fn longestRegrowingPrompt(config: *const model_mod.ModelConfig, ctx: u64, kv_bits: u64, chunk: u64, warm: WarmPrefix) ?u64 {
    const Regrows = struct {
        config: *const model_mod.ModelConfig,
        ctx: u64,
        kv_bits: u64,
        chunk: u64,
        warm: WarmPrefix,
        fn at(self: @This(), prompt: u64) bool {
            return decodeRegrowBytes(self.config, prompt, self.ctx - prompt, self.kv_bits, self.chunk, self.warm) > 0;
        }
    };
    const r = Regrows{ .config = config, .ctx = ctx, .kv_bits = kv_bits, .chunk = chunk, .warm = warm };
    var low: u64 = 1;
    var high: u64 = @min(ctx -| 1, trunk.KVCache.RESERVE_MIN_TOKENS - 1);
    if (high < low or !r.at(low)) return null;
    while (low < high) {
        const mid = low + (high - low + 1) / 2;
        if (r.at(mid)) low = mid else high = mid - 1;
    }
    return low;
}

fn splitNeed(config: *const model_mod.ModelConfig, ctx: u64, prompt: u64, kv_bits: u64, chunk: u64, warm: WarmPrefix) u64 {
    _ = context_bills_priced.fetchAdd(1, .monotonic);
    return prefillNeededAtChunk(config, prompt, @intCast(ctx - prompt), kv_bits, chunk, warm);
}

/// PURE with respect to memory: solve the same admission bill used to check the requested context.
pub fn maxSushiContextForBudget(config: *const model_mod.ModelConfig, kv_bits: u64, budget: u64) u32 {
    return maxSushiContextAtWidth(config, kv_bits, budget, null, .{ .mtp_on = bills_policy.mtpHeadDefaultOn(config) });
}

pub fn maxSushiContextAtWidth(config: *const model_mod.ModelConfig, kv_bits: u64, budget: u64, fixed_chunk: ?u64, warm: WarmPrefix) u32 {
    return maxSushiContextUpTo(config, if (config.contextCap() > 0) config.contextCap() else std.math.maxInt(u32), kv_bits, budget, fixed_chunk, warm);
}

pub fn maxSushiContextUpTo(config: *const model_mod.ModelConfig, upper: u32, kv_bits: u64, budget: u64, fixed_chunk: ?u64, warm: WarmPrefix) u32 {
    // `contextNeed` never falls as the context grows (a longer context holds each split's reply one token longer), so
    // one binary search over it names the largest context that fits.
    var low: u32 = 0;
    var high: u32 = upper;
    while (low < high) {
        const mid = low + @as(u32, @intCast((@as(u64, high) - low + 1) / 2));
        if (contextFits(config, mid, kv_bits, budget, fixed_chunk, warm)) low = mid else high = mid - 1;
    }
    return low;
}

/// Bills the max-context search has priced (`contextNeed`'s): each walks a request's cache growth, so the test that
/// holds the search's cost counts them.
pub var context_bills_priced = std.atomic.Value(u64).init(0);

fn contextFits(config: *const model_mod.ModelConfig, ctx: u32, kv_bits: u64, budget: u64, fixed_chunk: ?u64, warm: WarmPrefix) bool {
    // Before the auto context is pinned the bill's reservation reads `getEffectiveContextLength`,
    // which is this very search: bill each probe as the context it is asking about.
    var probe = config.*;
    if (bills_policy.manualContext(config) == 0 and config.pinned_context == 0) probe.pinned_context = ctx;
    const chunk = fixed_chunk orelse sushiContextWidth(&probe, ctx);
    return contextNeed(&probe, ctx, kv_bits, chunk, warm) <= budget;
}

/// What a prefill's checkpoint stride covers at `chunk`: the chunk and the load's hold grid (`checkpointStrideBase`,
/// `model_load.ssdHoldStride`), so a chunk narrower than the grid neither splits on its own boundaries nor takes a
/// point the SSD tier would hold off its grid. Only a per-request loop that cannot widen (`widens` false) strides at
/// its chunk alone.
pub fn walkStrideBase(config: *const model_mod.ModelConfig, chunk: usize, widens: bool) usize {
    if (perRequestPrefillChunkEnabled(config) and !widens) return chunk;
    return @max(chunk, bills_ledger.checkpointStrideBase(config));
}

/// The stride a prefill at `chunk` walks and checkpoints at from the launch's `stride` (`Generator.PrefillJob`), which
/// every bill of its checkpoints mirrors; 0 when it takes none.
pub fn walkStride(config: *const model_mod.ModelConfig, stride: usize, chunk: u64) u64 {
    return prefill_plan.effectiveSsmCheckpointStride(stride, walkStrideBase(config, @intCast(chunk), adaptivePrefillChunkEnabled(config)));
}

/// The sizer's width for this model right now, without pinning it: the same inputs `pinPrefillChunk` reads.
pub fn sizerPrefillChunkNow(config: *const model_mod.ModelConfig) u32 {
    const active_now: usize = gpu_mem.activeBytes();
    const ceiling = bills_machine.currentGpuMemoryCeiling(active_now);
    const active_mem: usize = bills_machine.promisedActive(active_now, config);
    const kv_bits: u64 = bills_policy.defaultKvBits(config);
    const hot_cache_ask = if (config.longCtxGated()) bills_policy.resolvedPrefixCacheMem() else bills_policy.legacyPrefixCacheAsk(config);
    return billedPrefillChunk(config, kv_bits, ceiling, active_mem, sizerCtxKvBytes(config, kv_bits), hot_cache_ask, 0);
}

/// Budget an unbudgeted ledger load desires when opening beside ready ledger donors:
/// held bytes + ledger margin/heldPointsBill/arena floor (`ledgerBesideLoadBytes`) + `max(1, max_concurrent)`
/// requests at its window (or pinned context when fixed).
pub fn ledgerDesiredBudget(config: *const model_mod.ModelConfig, held_bytes: u64) u64 {
    return bills_ledger.ledgerDesiredBudgetFor(config, held_bytes, warmFloorChunkBytes(config));
}

/// Freeze this model's prefill chunk at load, from live memory. Idempotent.
/// Must run BEFORE the auto-context sizer: the sizer bills this chunk's
/// transient reserve, and `checkAttentionMemory` and
/// `prefill_plan.effectivePrefillChunk` then read the same frozen value, so the
/// bill and the forward cannot drift.
pub fn pinPrefillChunk(config: *model_mod.ModelConfig) u32 {
    if (config.pinned_prefill_chunk == 0) {
        const active_now: usize = gpu_mem.activeBytes();
        const ceiling = bills_machine.currentGpuMemoryCeiling(active_now);
        // A pin outlives any lease: the lent decoder pools are in use (`promisedActive`).
        const active_mem: usize = bills_machine.promisedActive(active_now, config);
        const kv_bits: u64 = bills_policy.defaultKvBits(config);
        // Which ask: the gated arch reads the resolved budget; every other arch reads the raw
        // ask as before (the accessor would pin a second model against the first's budget).
        const hot_cache_ask = if (config.longCtxGated()) bills_policy.resolvedPrefixCacheMem() else bills_policy.legacyPrefixCacheAsk(config);
        const b = bills_ledger.chunkBoundsOf(config);
        // The sizer's width inside the bounds the load was given: the max caps it, and the floor never bills under a
        // width the sizer proved this machine holds (a given min it cannot hold refuses the load, `refuseLoadChunkBelowMin`).
        const sized = billedPrefillChunk(
            config,
            kv_bits,
            ceiling,
            active_mem,
            sizerCtxKvBytes(config, kv_bits),
            hot_cache_ask,
            0,
        );
        config.pinned_prefill_chunk = switch (bills_ledger.loadChunkWithin(b, sized)) {
            .chunk => |c| c,
            .refused => |r| r.min,
        };
        {
            const cache_mem: usize = gpu_mem.cacheBytes();
            log.debug("[prefill] pinned {d}: ceiling {d} MB, active {d} MB, mlx cache {d} MB, system available {d} MB, working set {d} MB\n", .{
                config.pinned_prefill_chunk,
                ceiling >> 20,
                active_mem >> 20,
                cache_mem >> 20,
                metrics.getAvailableMemBytes() >> 20,
                bills_machine.ceilingNow().working_set >> 20,
            });
        }
        // Say when the ctx bar is the binding one.
        if (config.longCtxGated() and !b.max_given) {
            const share_only = resolvePrefillChunk(config, kv_bits, ceiling, active_mem, 0, hot_cache_ask);
            if (share_only > config.pinned_prefill_chunk) {
                log.info("[prefill] chunk {d} (ctx bar: the --ctx-size KV bill; share-only would allow {d})\n", .{ config.pinned_prefill_chunk, share_only });
            }
        }
        // Say it once per model, wherever the model was pinned from (startup
        // primary or on-demand load) — a narrowed prefill otherwise reads as an
        // unexplained slowdown.
        if (b.raised_by_min) log.info("[prefill] the given prefill chunk min {d} is above the model's default max {d}: the max is {d}\n", .{ b.min, settings_resolve.defaultChunkMax(config), b.max });
        var buf: [256]u8 = undefined;
        if (prefillChunkLoadLine(&buf, config, config.pinned_prefill_chunk, b.max)) |line| log.info("{s}", .{line});
        const beside = bills_ledger.fixInterleaveChunk(config, config.pinned_prefill_chunk);
        if (beside != 0 and beside < config.pinned_prefill_chunk) log.info("[prefill] a chunk beside a decoding request runs {d} rows\n", .{beside});
    }
    return config.pinned_prefill_chunk;
}

/// The load line for the frozen width, null when there is nothing to say. On a per-request arch every
/// request prices its own rung against live memory, so the pin is only the fallback.
pub fn prefillChunkLoadLine(buf: []u8, config: *const model_mod.ModelConfig, pinned: u32, max: u32) ?[]const u8 {
    if (perRequestPrefillChunkEnabled(config)) {
        const widest = widestServedRung(config);
        return std.fmt.bufPrint(buf, "Prefill chunk: per request, up to {d} at a short prompt (the widest rung each request's bill admits); load-time fallback {d}\n", .{ widest, pinned }) catch null;
    }
    if (bills_policy.archHook("prefillChunkLoadLine", []const u8, config, .{ buf, pinned, @as(usize, max) })) |line| return line;
    if (pinned >= max) return null;
    return std.fmt.bufPrint(buf, "Prefill chunk: {d} tokens (memory-sized down from {d}; --prefill-chunk-max sets the most)\n", .{ pinned, max }) catch null;
}

/// The whole chain in the one order that is monotone in the ask: chunk first
/// (ask-independent), then the cache takes the residual.
/// The prefill width the load-time clamp reserves for: the ladder floor on an arch that
/// re-bills its width per request (the load-time reserve is a promise to the first request
/// only). Billing the sizer's rung made the clamp non-monotone in the ceiling (a bigger
/// ceiling bought a wider rung and a smaller cache: 3873 vs 1076 MB). A given min raises that
/// floor; ungated archs keep the sizer's rung.
pub fn clampReserveWidth(config: *const model_mod.ModelConfig, pinned_width: u32) u32 {
    return perRequestFloorWidth(config) orelse pinned_width;
}

/// The narrowest width a request can step down to on the per-request ladder: its floor. Null where the width is pinned
/// (no ladder).
pub fn perRequestFloorWidth(config: *const model_mod.ModelConfig) ?u32 {
    if (!perRequestPrefillChunkEnabled(config)) return null;
    return bills_ledger.chunkBoundsOf(config).min;
}

pub fn planHotCache(
    config: *const model_mod.ModelConfig,
    kv_bits: u64,
    ceiling: u64,
    active_weights: u64,
    ctx_tokens: u64,
    sizer_ctx_kv: u64,
    requested: u64,
    chunk_override: u32,
) bills_policy.HotCachePlan {
    const chunk = billedPrefillChunk(config, kv_bits, ceiling, active_weights, sizer_ctx_kv, requested, chunk_override);
    const reserve_chunk = clampReserveWidth(config, chunk);
    const reserve = prefillTransientReserve(config, kv_bits, reserve_chunk);
    const ctx_kv: u64 = bills_policy.sessionBytesPerToken(config, kv_bits) *| ctx_tokens +| bills_policy.slotRingBytes(config, kv_bits);
    return .{
        .chunk = chunk,
        .reserve_chunk = reserve_chunk,
        .reserve = reserve,
        .ctx_kv = ctx_kv,
        .budget = bills_policy.clampedPrefixCacheMem(requested, ceiling, active_weights, ctx_kv, reserve),
    };
}

/// The SSD-first call site. Takes the static ceiling (the budget is a property of the machine),
/// the same reserve constant the RAM arm and `computeMemoryContext` pass, and the boot's
/// configured KV width (billing at bf16 on a `--kv-quant 8` boot was the 22,464-vs-13,824 MB defect).
pub fn ssdFirstSessionTokensNow(config: *const model_mod.ModelConfig, kv_bits: u64, ceiling: u64, active_mem: u64, chunk: u32) u32 {
    if (bills_policy.billedAutoContext(config)) return bills_policy.billedAdvertisedContext(config, memoryContextAtChunk(config, kv_bits, ceiling, active_mem, chunk));
    return bills_policy.resolvedContextForLoad(
        bills_policy.manualContext(config),
        config.pinned_context,
        ceiling,
        active_mem,
        bills_policy.ctxCacheShare(ceiling, active_mem, bills_policy.ctxSizingCacheReserve(config)),
        prefillTransientReserve(config, kv_bits, chunk),
        bills_policy.sessionBytesPerToken(config, kv_bits),
        config.contextCap(),
        config.defaultContext(),
    );
}

/// The bytes the SSD-first budget floors at: one session at the working context, at the width the cache stores.
pub fn ssdFirstSessionKvBytes(config: *const model_mod.ModelConfig, kv_bits: u64, ceiling: u64, active_mem: u64, chunk: u32) u64 {
    return bills_policy.sessionBytesPerToken(config, kv_bits) *|
        ssdFirstSessionTokensNow(config, kv_bits, ceiling, active_mem, chunk) +| bills_policy.slotRingBytes(config, kv_bits);
}

/// The context the RAM-first clamp bills, through the one shared pure resolver.
pub fn ramFirstContextForLoad(config: *const model_mod.ModelConfig, kv_bits: u64, active_mem: u64, chunk: u32) u32 {
    // The reading the advertised context is priced on (`computeMemoryContext`).
    const ceiling = bills_machine.currentGpuMemoryCeiling(active_mem);
    if (bills_policy.billedAutoContext(config)) return bills_policy.billedAdvertisedContext(config, memoryContextAtChunk(config, kv_bits, ceiling, active_mem, chunk));
    return bills_policy.resolvedContextForLoad(
        bills_policy.manualContext(config),
        config.pinned_context,
        ceiling,
        active_mem,
        bills_policy.ctxCacheShare(ceiling, active_mem, bills_policy.ctxSizingCacheReserve(config)),
        prefillTransientReserve(config, kv_bits, chunk),
        bills_policy.sessionBytesPerToken(config, kv_bits),
        config.contextCap(),
        config.defaultContext(),
    );
}

/// Bytes one cached session at `ctx_tokens` holds: the capacity a request there reserves (one
/// widest rung past it, `reservedCacheTokens`), the rings, every ring checkpoint an entry keeps,
/// and the SSM checkpoints a cold prefill of that length retains.
pub fn oneSessionEntryBytes(config: *const model_mod.ModelConfig, kv_bits: u64, ctx_tokens: u64, chunk: u64) u64 {
    const ring = config.swaRingBytes() +| @as(u64, prefix_cache_mod.RING_CHECKPOINT_MAX) *| config.swaRingCheckpointBytes();
    return bills_policy.sessionBytesPerToken(config, kv_bits) *| (ctx_tokens +| @as(u64, bills_policy.PREFILL_CHUNK_LADDER[0])) +|
        config.qsaRingBytes() +| bills_policy.kvBytesPerTokenAtBits(ring, kv_bits) +| retainedSsmCheckpointBytes(config, ctx_tokens, 0, chunk);
}

/// `claim` (`pageCacheClaims`) is billed as GPU memory: the
/// wired KV would otherwise evict the rows every decode step gathers. `chunk` is the width the
/// clamp reserves, so a full cache still admits a cold full-context prompt there.
pub fn oneSessionFor(config: *const model_mod.ModelConfig, kv_bits: u64, ceiling: u64, active_mem: u64, claim: u64, ctx_tokens: u64, chunk: u64) bills_policy.OneSession {
    const bill = prefillNeededAtChunk(config, ctx_tokens, 0, kv_bits, chunk, .{ .mtp_on = bills_policy.mtpHeadDefaultOn(config) });
    return .{
        .session = oneSessionEntryBytes(config, kv_bits, ctx_tokens, chunk),
        .room = ceiling -| (active_mem +| claim +| bill),
        .bill = bill,
        .claim = claim,
    };
}

/// The width a ladder rung actually forwards at for this prompt.
pub fn widthForRung(cfg: *const model_mod.ModelConfig, seq: u64, rung: u32) u32 {
    return @intCast(rungWidth(cfg, seq, rung, cfg.longCtxGated()));
}

/// The largest context this model's per-token footprint fits under the ceiling now (`currentGpuMemoryCeiling`), ignoring the
/// checkpoint's own maximum.
/// A context pinned at load outlives any lease: the lent decoder pools are in use (`promisedActive`).
pub fn computeMemoryContext(config: *const model_mod.ModelConfig) u32 {
    const active_mem: usize = gpu_mem.activeBytes();
    return memoryContextAt(config, bills_machine.currentGpuMemoryCeiling(active_mem), bills_machine.promisedActive(active_mem, config));
}

/// `computeMemoryContext` at one reading of the ceiling and MLX's active memory.
pub fn memoryContextAt(config: *const model_mod.ModelConfig, ceiling: u64, active_mem: u64) u32 {
    // `total_ctx = 0` asks for the unshrunk cap: the widest forward any prompt can run.
    const chunk: u64 = if (config.static_prefill_chunk != 0) config.static_prefill_chunk else blk: {
        const b = bills_ledger.chunkBoundsOf(config);
        break :blk @intCast(prefill_plan.effectivePrefillChunk(
            config.prefillScoreHeadDim(),
            config.num_attention_heads,
            0,
            config.has_sliding_window,
            config.isMoe(),
            config.longCtxGated(),
            config.pinned_prefill_chunk,
            bills_ledger.checkpointStrideBase(config),
            b.max_given,
        ));
    };
    return memoryContextAtChunk(config, bills_policy.defaultKvBits(config), ceiling, active_mem, chunk);
}

/// `memoryContextAt` for a given prefill width, before the checkpoint's position cap.
pub fn memoryContextAtChunk(config: *const model_mod.ModelConfig, kv_bits: u64, ceiling: u64, active_mem: u64, chunk: u64) u32 {
    if (config.num_attention_heads == 0) return 16384;
    // A load on the ledger reads no allocator: the context its seal fixed in closed form (0 before it).
    if (config.static_ledger) |l| if (bills_ledger.ledgerArch(config)) return l.context.load(.acquire);
    // Flash-Next advertises the context its own request bill admits at the floor rung, from the
    // headroom admission reads (the writers' host bytes included), so the two cannot disagree.
    if (config.longCtxGated()) {
        return maxSushiContextAtWidth(config, kv_bits, contextBudget(config, ceiling, active_mem), null, .{ .mtp_on = bills_policy.mtpHeadDefaultOn(config) });
    }
    if (bills_policy.archHook("memoryContext", u32, config, .{ kv_bits, ceiling, active_mem, chunk })) |ctx| return ctx;
    //   KV cache: the arch's own caching-layer count and K/V widths, billed at the active kv-quant width.
    const per_tok: u64 = bills_policy.sessionBytesPerToken(config, kv_bits);
    return bills_policy.safeContextForBudget(
        // Real reachable ceiling, so auto-context shrinks under external memory pressure (#64).
        ceiling,
        active_mem,
        // The hot prefix cache fills to this cap over a session, and a prefill has to land on
        // top of whatever context we report. `CTX_SIZING_CACHE_RESERVE`, not the resolved
        // budget and not the ask: the ask starved the context, the resolved budget was a
        // one-step loop. Gated: off the gate this is the raw ask, so `/v1/models` is unchanged.
        bills_policy.ctxCacheShare(ceiling, active_mem, bills_policy.ctxSizingCacheReserve(config)) +| prefillTransientReserve(config, kv_bits, chunk),
        per_tok,
        // 0 = do not clamp to the checkpoint's max here; the caller applies it after the margin.
        0,
    );
}

/// The chunk-independent floor every prefill pays: MLX runtime scratch, the
/// KV cache's proportional capacity growth (old + new buffer coexist across a
/// grow), and the graph live-set no other term models. MEASURED as the
/// intercept of peak-above-steady-state against the chunk. It
/// does NOT scale with the weights — a dense bf16 checkpoint pays it too — so
/// it is billed as what it measures as: a constant.
pub const PREFILL_RUNTIME_FLOOR_BYTES: u64 = 512 * 1024 * 1024;

/// The net the bill adds over its summed terms, in sixteenths (16 = none, 20 = the quarter). Sushi Cooler owns its
/// memory, so its bill is the exact bytes plus `BILL_MARGIN_BYTES`, never a net.
pub fn billUplift16ths(config: *const model_mod.ModelConfig, seq: u64) u64 {
    if (cooler_side.onEngine(config)) return 16;
    return fittedNet16ths(config, seq);
}

/// The net the fitted transient terms were measured under; a chunk's cost keeps it until those terms are exact.
pub fn fittedNet16ths(config: *const model_mod.ModelConfig, seq: u64) u64 {
    return if (config.longCtxGated() and seq <= bills_policy.MEASURED_NET_MAX_TOKENS) 16 else 20;
}

/// The one safety margin a Sushi Cooler bill carries, added once to its exact bytes: allocator granularity and the
/// small tensors no term names. Fixed, since none of that scales with the context.
pub const BILL_MARGIN_BYTES: u64 = bills_machine.DEFAULT_BILL_MARGIN_BYTES;

/// The margin a request's or a chunk's bill adds: Cooler's one named margin; an MLX bill's net is inside its terms.
pub fn billMargin(config: *const model_mod.ModelConfig) u64 {
    return if (cooler_side.onEngine(config)) BILL_MARGIN_BYTES else 0;
}

/// How many MoE layers' gather-sort expansions coexist between eval points.
/// Mirrors `Trunk.MOE_EVAL_EVERY_N_LAYERS` — the MoE prefill loop evals
/// every 4th layer, so 4 layers' worth is what the peak holds.
pub const MOE_PREFILL_COEXIST: u64 = trunk.Trunk.PREFILL_EVAL_CADENCE_DEFAULT;

/// What a warm turn already holds. A RAM hot-cache restore hands the slot the entry's KV
/// buffers without allocating another copy, so `available` is already net of them and
/// billing them again refused a 786k warm turn whose own entry was resident. KV only: the
/// QSA history is privatised on restore. Credited only while the prefix fits the destination
/// capacity (a grow allocates a fresh buffer beside the protected entry).
pub const WarmPrefix = struct {
    /// Prompt rows the hot cache restored. 0 = cold.
    matched_tokens: u64 = 0,
    /// Tokens of capacity the restored buffers hold (`KVCache.residentCapacityTokens`). The
    /// connection thread passes 0 and defers the warm decision to the inference thread.
    capacity_tokens: u64 = 0,
    /// Did the restore check out its entry (`prefix_cache.upFrontTakeEligible`, or `checkoutRestored`)? A shared restore
    /// is copied whole by the first append, so crediting it is an under-bill.
    will_donate: bool = false,
    mtp_on: bool = false,
    /// KDA checkpoints a GLM request keeps for the prefix cache. Only the inference thread's
    /// admission pass bills them, and it keeps fewer rather than refuse.
    checkpoints: u32 = 0,
    /// The prefill moves each checkpoint to SSD as it is produced and frees the RAM copy, so at most
    /// `glm5_prefix.checkpoint_ram_held` states are in RAM at once.
    released: bool = false,
    /// The request takes a thought point mid-decode: one more checkpoint state, held to its commit.
    thought: bool = false,

    /// Rows of KV this request will not allocate: the capacity of the buffers it takes over, which it writes in place
    /// past the rows it shares (a partial take's too: the record drops the rows past its keep, the slot keeps the
    /// buffers), up to its reservation. The cache bills those buffers until the slot ends. The grow's own cost is
    /// `reserved - credited` plus `PrefillRequestTerms.grow_coexist_bytes`. `will_donate` gates the whole credit.
    pub fn creditedRows(self: WarmPrefix, reserved: u64) u64 {
        if (!self.will_donate) return 0;
        if (self.matched_tokens == 0) return 0;
        return @min(self.capacity_tokens, reserved);
    }

    /// Does this append grow the buffers at all? The per-layer grow fires on `offset + new_len
    /// > capacity`; a reservation above the prompt allocates nothing by itself.
    pub fn grows(self: WarmPrefix, seq: u64) bool {
        if (!self.will_donate or self.matched_tokens == 0) return false;
        return seq > self.capacity_tokens;
    }

    /// Does the reservation outgrow restored buffers that hold the whole prompt? Then no append
    /// in the prefill grows them; `KVCache.growToReservation` does, before the first chunk.
    pub fn decodeOutgrows(self: WarmPrefix, seq: u64, reserved: u64) bool {
        if (self.matched_tokens == 0) return false;
        return seq <= self.capacity_tokens and reserved > self.capacity_tokens;
    }
};

/// PURE: the most KV-caching layers that fall inside one window of `window` consecutive layers,
/// i.e. how many old buffers can be alive at once at that eval cadence.
pub fn attnLayersPerEvalWindow(config: *const model_mod.ModelConfig, window: u32) u32 {
    const n = config.num_hidden_layers;
    if (window == 0 or n == 0) return 0;
    if (window >= n) return config.attnCacheLayerCount();
    var best: u32 = 0;
    var start: u32 = 0;
    while (start + window <= n) : (start += 1) {
        var count: u32 = 0;
        var i: u32 = start;
        while (i < start + window) : (i += 1) {
            if (config.isKvPerTokenLayer(i)) count += 1;
        }
        if (count > best) best = count;
    }
    return @min(best, config.kvPerTokenLayerCount());
}

/// PURE: bytes of OLD KV buffer alive beside the new ones while a warm append grows the cache.
/// `growQuantBuf` drops our reference to the old buffer at once, but the graph node holds it
/// until it EVALUATES, so the coexistence window is the prefill loop's eval cadence rather than
/// the size of the cache. A forward narrower than `prefillEvalCadenceApplies` runs one eval for
/// the whole layer loop and therefore does pay the whole old cache.
pub fn growCoexistBytes(config: *const model_mod.ModelConfig, warm: WarmPrefix, seq: u64, reserved: u64, kv_per_tok: u64) u64 {
    if (warm.grows(seq)) return oldBuffersInEvalWindow(config, warm.capacity_tokens, seq -| warm.matched_tokens, kv_per_tok);
    if (warm.decodeOutgrows(seq, reserved)) {
        // The prefill grows each layer first (`KVCache.growToReservation`), one eval at a
        // time; a share's old rows stay the entry's.
        return if (warm.will_donate) oldBuffersInEvalWindow(config, warm.capacity_tokens, 1 << 20, kv_per_tok) else 0;
    }
    // An SSD restore installs each layer at exactly its restored rows, so the first append grows
    // it beside the restored buffer. A ringed arch's admission never sees the restore (it bills a
    // warm request cold), so with a disk tier it bills that coexistence at the prompt's length.
    if (bills_policy.diskTierOn(config) and config.swaRingTokens() > 0 and !config.longCtxGated())
        return oldBuffersInEvalWindow(config, seq, seq, kv_per_tok);
    return 0;
}

/// Bytes of `tokens`-row old buffers alive beside their grown copies: one eval window of the
/// caching layers when a `span`-wide forward runs the cadence, every caching layer otherwise.
pub fn oldBuffersInEvalWindow(config: *const model_mod.ModelConfig, tokens: u64, span: u64, kv_per_tok: u64) u64 {
    // The layers `kv_per_tok` is the sum over, not every caching layer: on a
    // ringed arch those are nine of forty-eight.
    const attn = config.kvPerTokenLayerCount();
    if (attn == 0) return 0;
    const window: u32 = if (trunk.Trunk.prefillEvalCadenceApplies(@intCast(@min(span, 1 << 20))))
        attnLayersPerEvalWindow(config, trunk.Trunk.MOE_EVAL_EVERY_N_LAYERS)
    else
        attn;
    if (window == 0) return 0;
    // The old buffer's own size, spread over the layers that cache.
    return tokens *| kv_per_tok / attn *| window;
}

/// Per-request bytes that scale with the prompt rather than the chunk. Each says the phase that holds it
/// (`requestPhases`): both, the prefill chunk's alone, or the decode step's alone.
pub const PrefillRequestTerms = struct {
    /// Both phases. Cache capacity reserved at admission beyond `seq * kv_per_tok`: the generation headroom
    /// plus a chunk of slack, so no buffer grows during the prefill (#353).
    reserved_kv_bytes: u64 = 0,
    /// Both phases. Per-request state the arch keeps outside the KV cache (the qwen4_exp QSA indexer history), at its reserved size.
    state_bytes: u64 = 0,
    /// Both phases (the checkpoints go to the prefix cache with the request's end). SSM checkpoints the prefill is still
    /// holding when it reaches its last chunk.
    checkpoint_bytes: u64 = 0,
    /// Bytes of the KV terms above already resident in the buffer the restore handed this slot
    /// (`WarmPrefix`). KV only; subtracted once, in `prefillMemoryNeeded`.
    shared_resident_bytes: u64 = 0,
    /// The prefill phase's. Old KV buffers that coexist with the new ones while a warm append, or the grow to the
    /// reservation before it, GROWS the cache. Zero when nothing grows, and on every arch that
    /// does not reserve its capacity.
    grow_coexist_bytes: u64 = 0,
    /// The decode phase's. What a decode step's regrow holds beside the grown cache at its peak (`decodeRegrowBytes`), read
    /// from the capacity the restore holds: MLX, where a request under the reservation floor does not reserve its whole reply.
    decode_regrow_bytes: u64 = 0,
    /// The decode phase's. What the request's commit holds beside its cache when it cuts every buffer to the rows it used
    /// (`commitTrimBytes`): Sushi Cooler.
    commit_trim_bytes: u64 = 0,
    /// Both phases.
    qsa_ring_bytes: u64 = 0,
    /// Both phases.
    mtp_head_kv_bytes: u64 = 0,
    /// Both phases. The DFlash2 assistant's window and capture rows (`dflashRequestBytes`).
    dflash_bytes: u64 = 0,
    /// The bill's net over the summed terms, in sixteenths (20 = the historical quarter; 16, none, on Sushi Cooler).
    uplift_16ths: u64 = 20,
    /// The dense rebuild ONE quantized-KV layer really makes at this prompt
    /// length (`kvDequantScratchBytes`). Zero = the generic
    /// `2 · seq · kv_heads · hdim · 2` below, which is exact for every arch
    /// whose caching layers share one head count and one width.
    dequant_scratch_bytes: u64 = 0,
    /// The decode phase's. The request's last key, which a decode step's dense KV rebuild reads up to.
    decode_keys: u64 = 0,
    /// The decode phase's. The dense rebuild of a packed cache one decode forward makes (`decodeForwardRows` wide), priced
    /// as the prefill's is (`kvDequantScratchBytes`); zero = the generic rebuild of the keys below
    /// `DECODE_REBUILD_KEYS_MAX`.
    decode_dequant_scratch_bytes: u64 = 0,
};

/// What a request holds at the peak of each of its two phases, each phase's bytes whole (the terms both hold included).
/// The prefill never coexists with a decode regrow or round: the chunk's buffers are freed before the first decode step,
/// which grows the cache ahead of its forward (`KVCache.growAhead`). The request needs the larger of the two.
pub const RequestPhases = struct {
    prefill: u64,
    decode: u64,

    pub fn peak(self: RequestPhases) u64 {
        return @max(self.prefill, self.decode);
    }

    /// The decode phase is the dearer one (a tie is the prefill's).
    pub fn decodeWins(self: RequestPhases) bool {
        return self.decode > self.prefill;
    }
};

/// Bytes added to a request's phases after the net (`PrefillRequestTerms.uplift_16ths`): what the forward-width terms
/// `requestHeldBytes` prices past `prefillMemoryNeeded` hold in the prefill chunk alone, and what both phases hold.
pub const PhaseExtras = struct {
    prefill: u64 = 0,
    decode: u64 = 0,
    both: u64 = 0,
};

/// The request's bill by phase, the one owner of the split. Held through both phases: the cache at its last row
/// (`kv`, `reserved_kv_bytes`), the out-of-cache state, the SSM checkpoints, the QSA rings, the MTP head's cache, DFlash2's
/// window and MLX's runtime floor. The prefill phase adds what a chunk holds: its forward's envelope, the score sheet,
/// the dense KV rebuild, the dequantized GEMM weights and the old cache buffers a warm grow holds (`grow_coexist_bytes`).
/// The decode phase adds the larger of the cache's regrow (`decode_regrow_bytes`, MLX) or its commit's trim copy
/// (`commit_trim_bytes`, Sushi Cooler) and a decode forward: a speculative
/// round's transient (`round_bytes`) or a one-row envelope, with the forward-width terms (`forwardWidthBytes`, the dense KV
/// rebuild among them) at the request's last key. The trunk's regrow finishes before the step's forward is built and the
/// head's runs in the draft that precedes the verify, so neither holds the other's buffers.
pub fn requestPhases(seq: u64, heads: u64, kv_heads: u64, kv_per_tok: u64, hdim: u64, score_hdim: u64, hidden: u64, ffn: u64, kv_bits: u64, chunk: u64, attn_keys: u64, stream_per_tok: u64, dequant_weights: u64, req: PrefillRequestTerms, extra: PhaseExtras) RequestPhases {
    // A forward is never wider than the prompt: a prompt shorter than the
    // chunk runs ONE seq-wide forward, so the per-chunk transient envelope
    // scales with min(chunk, seq) — billing the raw chunk cap rejected a
    // 31-token prompt for "needing" 6.2 GB on a memory-squeezed host
    // (live 2026-07-14). No-op for prompts >= one chunk.
    const fwd: u64 = @min(chunk, @max(seq, 1));
    const kv_bytes: u64 = seq * bills_policy.kvBytesPerTokenAtBits(kv_per_tok, kv_bits);
    const scores: u64 = if (!trunk.prefillHeadDimFused(@intCast(score_hdim))) heads * fwd * @min(attn_keys, seq) * 2 else 0;
    const dequant: u64 = if (kv_bits >= 16) 0 else if (req.dequant_scratch_bytes > 0)
        req.dequant_scratch_bytes
    else
        2 * seq * kv_heads * hdim * 2;
    const mlp_row: u64 = 8 * @max(hidden, ffn) * 2;
    const mlp: u64 = fwd * mlp_row;
    // The MLP envelope alone is not the whole per-token working set: an arch
    // with its own prefill streams (linear-attention layers, MoE gather-sort
    // expansion — `prefillStreamBytesPerToken`) adds to it. Floored at the
    // historical 3-envelope bill so no arch's admission ever LOOSENS: that
    // figure is conservative on plain attention archs and would be a 33%
    // UNDER-bill on a GatedDeltaNet hybrid.
    const envelope: u64 = @max(3 * mlp, mlp + fwd * stream_per_tok);
    const runtime_floor: u64 = PREFILL_RUNTIME_FLOOR_BYTES;
    // The dequant+GEMM prefill route (verify_moe.prefillDqGemm) materializes
    // a bf16 copy of the weight it is about to multiply plus its transpose,
    // and only at forwards wide enough to take that route. Measured against
    // the route off: ~0 at chunk 8192 where the envelope already dominates.
    const dq_weights: u64 = if (fwd >= trunk.PREFILL_DQ_GEMM_MIN_M) dequant_weights else 0;
    // A decode step is a forward of one row.
    const decode_envelope: u64 = @max(3 * mlp_row, mlp_row + stream_per_tok);
    const common: u64 = kv_bytes + req.reserved_kv_bytes + req.state_bytes + req.checkpoint_bytes +
        req.qsa_ring_bytes + req.mtp_head_kv_bytes + req.dflash_bytes + runtime_floor;
    const chunk_transient: u64 = req.grow_coexist_bytes + scores + dequant + envelope + dq_weights;
    const decode_dequant: u64 = if (kv_bits >= 16) 0 else if (req.decode_dequant_scratch_bytes > 0)
        req.decode_dequant_scratch_bytes
    else
        2 * @as(u64, @min(req.decode_keys, DECODE_REBUILD_KEYS_MAX)) * kv_heads * hdim * 2;
    const decode_forward: u64 = decode_envelope + decode_dequant;
    // The one place a warm turn's resident rows leave the bill, inside the net.
    const phases: RequestPhases = .{
        .prefill = (common + chunk_transient -| req.shared_resident_bytes) * req.uplift_16ths / 16 + extra.prefill + extra.both,
        .decode = @max(
            (common + @max(req.decode_regrow_bytes, req.commit_trim_bytes) -| req.shared_resident_bytes) * req.uplift_16ths / 16,
            (common + decode_forward -| req.shared_resident_bytes) * req.uplift_16ths / 16 + extra.decode,
        ) + extra.both,
    };
    // The one place a budget is argued about: every term, so `--log-level debug` on a live box
    // names what a chunk's bill is made of instead of leaving it to be re-derived by hand.
    if (log.enabled(.debug)) log.debug("[bill] prefill seq={d} fwd={d} kv={d} reserved={d} state={d} ckpt={d} coexist={d} regrow={d} trim={d} ring={d} mtpkv={d} dflash={d} scores={d} dequant={d} envelope={d} dq={d} floor={d} shared={d} extra={d}/{d}+{d} | prefill phase={d} decode phase={d} won={s}\n", .{
        seq,                    fwd,                     kv_bytes,              req.reserved_kv_bytes, req.state_bytes,       req.checkpoint_bytes,
        req.grow_coexist_bytes, req.decode_regrow_bytes, req.commit_trim_bytes, req.qsa_ring_bytes,    req.mtp_head_kv_bytes, req.dflash_bytes,
        scores,                 dequant,                 envelope,              dq_weights,            runtime_floor,         req.shared_resident_bytes,
        extra.prefill,          extra.decode,            extra.both,            phases.prefill,        phases.decode,         if (phases.decodeWins()) "decode" else "prefill",
    });
    return phases;
}

/// A request's bill: the larger of its two phases (`requestPhases`), with nothing past the forward-width terms
/// `requestHeldBytes` adds.
pub fn prefillMemoryNeeded(seq: u64, heads: u64, kv_heads: u64, kv_per_tok: u64, hdim: u64, score_hdim: u64, hidden: u64, ffn: u64, kv_bits: u64, chunk: u64, attn_keys: u64, stream_per_tok: u64, dequant_weights: u64, req: PrefillRequestTerms) u64 {
    return requestPhases(seq, heads, kv_heads, kv_per_tok, hdim, score_hdim, hidden, ffn, kv_bits, chunk, attn_keys, stream_per_tok, dequant_weights, req, .{}).peak();
}

/// Per-TOKEN bytes of prefill working set that live OUTSIDE the MLP envelope,
/// because the arch runs streams the envelope does not model. MEASURED as the
/// slope of peak-above-steady-state against the prefill chunk.
///
/// Two families need it. A linear-attention hybrid holds one chunk-wide q/k/v
/// stream per LINEAR layer — all of them, not the ~3 the eval cadence bounds.
/// A MoE prefill sorts and gathers,
/// which replicates the hidden stream `top_k` times per layer alongside the
/// expert rows, for the 4 layers the MoE eval cadence lets coexist.
///
/// The linear term bills only `cadence + 1` layers: since the conv_state tail is
/// an owned copy evaluated at each cadence point, older layers' chunk inputs are
/// released inside the loop (the old all-layers figure WAS that pin).
///
/// Attention-only archs return 0 and keep exactly the bill they had.
pub fn prefillStreamBytesPerToken(config: *const model_mod.ModelConfig) u64 {
    var per_tok: u64 = 0;
    const linear_layers: u64 = @as(u64, config.num_hidden_layers) -| config.attnCacheLayerCount();
    if (config.linear_num_value_heads > 0 and linear_layers > 0) {
        const qkv: u64 = 2 * @as(u64, config.linear_num_key_heads) * config.linear_key_head_dim +
            @as(u64, config.linear_num_value_heads) * config.linear_value_head_dim;
        const cadence_window: u64 = @as(u64, trunk.Trunk.PREFILL_EVAL_CADENCE_DEFAULT) + 1;
        per_tok += @min(linear_layers, cadence_window) * qkv * 2;
    }
    if (config.isMoe()) {
        const top_k: u64 = @max(@as(u64, config.num_experts_per_tok), 1);
        const expansion = MOE_PREFILL_COEXIST * top_k * 2 *
            (@as(u64, config.hidden_size) + config.moe_intermediate_size) * 2;
        // A rate-grouped layer's planes, each as tall as every sorted row, can outgrow the fitted expansion.
        per_tok += @max(expansion, rateGroupedPrefillBytesPerRow(config));
    }
    // A ringed sliding layer stages the WHOLE chunk before it compacts back to
    // its window, so the rows exist for the width of the forward and the
    // per-token KV term (global layers only) does not carry them. Bounded by
    // the same eval-cadence window as the linear term above: older layers'
    // staging is released inside the loop, so five coexist, not thirty-nine.
    per_tok += config.swaStreamBytesPerToken(
        @as(u64, trunk.Trunk.PREFILL_EVAL_CADENCE_DEFAULT) + 1,
    );
    return per_tok;
}

/// What the adaptive sizer asks the headroom for a chunk of `cost`: the quarter the fitted terms were measured under.
pub fn chunkAsk(_: *const model_mod.ModelConfig, cost: u64) u64 {
    return cost *| 5 / 4;
}

/// Bytes per prefill row an EXL3 MoE layer holds at its down projection (`rate_groups.moePrefill`), f16 over every
/// sorted row: the gate and up inputs, the gate, up and SwiGLU planes, and the down plane, each as tall as every
/// sorted row. MLX, or a streamed bank, holds a down plane per pool and their combine where there is more than one;
/// a streamed bank serves a group as two pools.
pub fn rateGroupedPrefillBytesPerRow(config: *const model_mod.ModelConfig) u64 {
    if (config.expert_layout != .exl3_k4) return 0;
    const groups: u64 = config.expert_rate_groups;
    const pools: u64 = if (config.expert_streaming) @min(2 * groups, sushi_exl3.group_layout.max_groups) else groups;
    // On the engine a resident bank's groups write one plane (`rate_groups.groupedGemm`); a streamed bank's are planes.
    const one_plane = cooler_side.onEngine(config) and !config.expert_streaming;
    const down: u64 = if (one_plane or pools == 1) 1 else pools + 1;
    const top_k: u64 = @max(@as(u64, config.num_experts_per_tok), 1);
    const h: u64 = config.hidden_size;
    const i: u64 = config.moe_intermediate_size;
    if (sushi_exl3.kernels.int8MoeActive() and @rem(h, 128) == 0 and @rem(i, 128) == 0) {
        return top_k * (2 * (h + h / 32) + down * h * 2 + 2 * i * 2 + (i + i / 32));
    }
    return top_k * 2 * (h * (2 + down) + 3 * i);
}

/// Whether `affine_int8_nax` is enabled and supported on the active hardware.
pub fn affineInt8NaxAvailable() bool {
    return @import("affine_int8_nax.zig").enabled() and @import("nax_gate.zig").verifyQmmNaxAvailable();
}

/// Widest input dimension of any dense affine projection that may enter `affine_int8_nax`.
pub fn maxDenseAffineInDim(config: *const model_mod.ModelConfig) u64 {
    if (config.affine_prefill.scanned) return config.affine_prefill.max_int8_dense_in;
    const hidden: u64 = config.hidden_size;
    const hc_dim: u64 = if (config.hc_count > 1) @as(u64, config.hc_count) *| hidden else 0;
    const gdn_out_dim: u64 = @as(u64, config.linear_num_value_heads) *| @as(u64, config.linear_value_head_dim);
    const heads: u64 = config.num_attention_heads;
    const attn_o_dim: u64 = heads *| @as(u64, config.head_dim);
    const attn_v_dim: u64 = heads *| @as(u64, config.v_head_dim);
    const attn_gv_dim: u64 = heads *| @as(u64, config.global_v_head_dim);
    return @max(
        @max(hidden, prefillFfnWidth(config)),
        @max(@max(hc_dim, gdn_out_dim), @max(attn_o_dim, @max(attn_v_dim, attn_gv_dim))),
    );
}

/// Whether `affine_int8_nax` handles every affine projection of this model on the active machine,
/// unpacking weights in threadgroup SRAM with zero decoded BF16 weight matrix.
pub fn affineInt8NaxCoversConfig(config: *const model_mod.ModelConfig) bool {
    const affine_int8 = @import("affine_int8_nax.zig");
    if (!affineInt8NaxAvailable() or config.affine_prefill.has_dq_fallback) return false;
    if (config.affine_prefill.scanned) return config.affine_prefill.has_int8_dense;
    return config.quant_mode == .affine and affine_int8.covers(config.quant_bits, config.quant_group_size);
}

/// Quantized activation scratch (`xq` + `xs`, plus grouped MoE `offsets`) held by
/// `affine_int8_nax` on NAX-eligible prefill forwards (`fwd >= MIN_M`).
pub fn affineInt8ScratchBytes(config: *const model_mod.ModelConfig, fwd: u64) u64 {
    const affine_int8 = @import("affine_int8_nax.zig");
    if (!affineInt8NaxAvailable()) return 0;

    var dense_possible = false;
    var moe_possible = false;
    var dense_in: u64 = 0;
    var moe_in: u64 = 0;

    if (config.affine_prefill.scanned) {
        dense_possible = config.affine_prefill.has_int8_dense;
        moe_possible = config.affine_prefill.has_int8_moe;
        dense_in = config.affine_prefill.max_int8_dense_in;
        moe_in = config.affine_prefill.max_int8_moe_in;
    } else {
        const base_int8 = (config.quant_mode == .affine and affine_int8.covers(config.quant_bits, config.quant_group_size)) or config.affine_prefill.has_int8_dense;
        dense_possible = base_int8;
        moe_possible = base_int8 and config.isMoe() and !config.expert_streaming and config.expert_layout != .exl3_k4;
        if (dense_possible) dense_in = maxDenseAffineInDim(config);
        if (moe_possible) moe_in = @max(@max(@as(u64, config.hidden_size), @as(u64, config.expert_hidden)), @as(u64, config.moe_intermediate_size));
    }

    const dense_gs: u32 = if (config.affine_prefill.scanned)
        (if (config.affine_prefill.min_int8_dense_gs != 0) config.affine_prefill.min_int8_dense_gs else 64)
    else if (config.quant_mode == .affine and config.quant_group_size == 128 and !config.affine_prefill.has_int8_gs64)
        128
    else
        64;
    const moe_gs: u32 = if (config.affine_prefill.scanned)
        (if (config.affine_prefill.min_int8_moe_gs != 0) config.affine_prefill.min_int8_moe_gs else 64)
    else if (config.quant_mode == .affine and config.quant_group_size == 128 and !config.affine_prefill.has_int8_gs64)
        128
    else
        64;

    var bytes: u64 = 0;
    if (dense_possible and fwd >= affine_int8.MIN_M and dense_in >= dense_gs) {
        bytes +|= affine_int8.scratchBytesForGroup(fwd, dense_in, dense_gs);
    }
    if (moe_possible and config.num_experts > 0 and moe_in >= moe_gs) {
        const top_k: u64 = @max(@as(u64, config.num_experts_per_tok), 1);
        const sorted_rows = fwd *| top_k;
        if (sorted_rows >= 64 and sorted_rows / @as(u64, config.num_experts) >= affine_int8.GATHER_MIN_AVG_ROWS) {
            bytes +|= affine_int8.groupedScratchBytesForGroup(sorted_rows, moe_in, config.num_experts, moe_gs);
        }
    }
    return bytes;
}

/// The dequantized-weight working set `verify_moe.prefillDqGemm` materializes
/// (a bf16 copy of the weight plus its transpose, ~3 alive across the layer
/// loop). Chunk-INDEPENDENT — it is weights, not activations — and billed only
/// where the route can fire: affine-quantized weights when INT8 NAX does not
/// cover the tensor, and (inside `prefillMemoryNeeded`) forwards at least
/// `PREFILL_DQ_GEMM_MIN_M` wide. Reads the same kill switches the routes do,
/// so an A/B with a route off reflects its real allocation.
pub fn prefillDequantWeightBytes(config: *const model_mod.ModelConfig) u64 {
    if (!trunk.prefillDqGemmEnabled()) return 0;
    const affine_int8 = @import("affine_int8_nax.zig");
    const fallback = 3 * prefillFfnWidth(config) * @as(u64, config.hidden_size) * 2;
    if (config.affine_prefill.scanned) {
        if (affineInt8NaxAvailable()) {
            if (!config.affine_prefill.has_dq_fallback) return 0;
            return if (config.affine_prefill.max_dq_weight_bytes > 0) 3 *| config.affine_prefill.max_dq_weight_bytes else fallback;
        }
        return if (config.affine_prefill.has_int8_dense or config.affine_prefill.has_dq_fallback) fallback else 0;
    }
    const has_any_affine = (config.quant_bits > 0 and config.quant_mode == .affine) or
        config.affine_prefill.has_int8_dense or
        config.affine_prefill.has_dq_fallback;
    if (!has_any_affine) return 0;
    if (affineInt8NaxAvailable() and !config.affine_prefill.has_dq_fallback) {
        if (config.quant_mode != .affine or affine_int8.covers(config.quant_bits, config.quant_group_size)) return 0;
    }
    return fallback;
}

pub fn prefillFfnWidth(config: *const model_mod.ModelConfig) u64 {
    const per_tok: u64 = @max(@as(u64, config.num_experts_per_tok), 1);
    const moe_w: u64 = @as(u64, config.moe_intermediate_size) * per_tok +
        config.shared_expert_intermediate_size;
    const dense_w: u64 = if (config.intermediate_size_declared) config.intermediate_size else 0;
    const w = @max(dense_w, moe_w);
    return if (w > 0) w else config.intermediate_size;
}

/// Tokens of capacity a request's cache holds by its last row (`KVCache.heldRows` at the request's end, the bound every
/// grow lands under from any start, restored or cold): its reservation (a long prompt's prompt, reply and a chunk; a
/// shorter one of several chunks its own length, `prefill_plan.reservedPrefillTokens`), else the prompt, its reply and
/// the `past_end` rows a speculative round writes past the reply's last (`speculativeRowsPastEnd`). Null `paged_bits`:
/// the QSA history, which grows on the policy alone in pooled rows. What the bill and the commit count.
pub fn cacheCapacityTokens(config: *const model_mod.ModelConfig, seq: u64, max_tokens: u64, chunk: u64, ctx: u64, past_end: u64, paged_bits: ?u64) u64 {
    return cacheCapacityTokensForHold(config, requestHold(config, seq, max_tokens, chunk, ctx, past_end), paged_bits);
}

fn cacheCapacityTokensForHold(config: *const model_mod.ModelConfig, hold: trunk.Hold, paged_bits: ?u64) u64 {
    const KV = trunk.KVCache;
    // The QSA history grows in pooled rows of `indexer_compress_ratio` tokens (`qsaKeyAppendPlan`).
    const ratio: u64 = @max(config.indexer_compress_ratio, 1);
    const kv_bits = paged_bits orelse return KV.heldRows(0, (hold.end +| ratio - 1) / ratio, hold.per(ratio), &.{}) *| ratio;
    if (cooler_side.onEngine(config)) return KV.heldRows(0, hold.end, hold, &.{});
    var most: u64 = KV.heldRows(0, hold.end, hold, &.{});
    var seen: [4][4]u64 = undefined;
    var n_seen: usize = 0;
    var li: u32 = 0;
    while (li < config.num_hidden_layers) : (li += 1) {
        if (!config.isGlobalLayer(li)) continue;
        const parts = layerBufferRowBytes(config, li, kv_bits);
        var dup = false;
        for (seen[0..n_seen]) |p| if (std.mem.eql(u64, &p, &parts)) {
            dup = true;
            break;
        };
        if (dup) continue;
        if (n_seen < seen.len) {
            seen[n_seen] = parts;
            n_seen += 1;
        }
        most = @max(most, KV.heldRows(0, hold.end, hold, &parts));
    }
    return most;
}

/// What the request asks of its cache's growth: its reservation and its last row. On Sushi Cooler the reservation is the
/// last row (`prefill_plan.reservedPrefillTokens`), whatever the prompt; on MLX a long prompt's prompt, reply and a chunk,
/// a shorter one of several chunks its own length. The one hold `cacheCapacityTokens` and `decodeRegrowBytes` price.
pub fn requestHold(config: *const model_mod.ModelConfig, seq: u64, max_tokens: u64, chunk: u64, ctx: u64, past_end: u64) trunk.Hold {
    const reserves = config.reservesKvCapacity();
    // An empty request still runs a one-row forward, and every hold names an end (`trunk.Hold`).
    const end = @max(trunk.KVCache.requestEnd(seq, max_tokens, ctx, past_end), seq, 1);
    if (reserves and cooler_side.onEngine(config)) return .{ .reserve = end, .end = end };
    const long = if (reserves) reservedCacheTokens(seq, max_tokens, chunk, ctx) else 0;
    return .{
        .reserve = if (long > 0) long else if (reserves and seq > chunk) seq else 0,
        .end = end,
    };
}

/// The bytes one row takes in each buffer of attention layer `li`'s cache, at `kv_bits`: K and V (codes), then the BF16
/// scales and biases of each group of 64 (`kvBytesPerTokenAtBits`).
pub fn layerBufferRowBytes(config: *const model_mod.ModelConfig, li: u32, kv_bits: u64) [4]u64 {
    const k: u64 = @as(u64, config.layerKVHeads(li)) * config.layerHeadDim(li) * 2;
    const v: u64 = @as(u64, config.layerKVHeads(li)) * config.layerVHeadDim(li) * 2;
    return if (kv_bits >= 16) .{ k, v, 0, 0 } else .{ k * kv_bits / 16, v * kv_bits / 16, k / 64, v / 64 };
}

/// What a decode step's regrow holds past the grown cache the request's storage prices at its last row (`cacheStorage`).
/// The trunk's (`KVCache.growAhead`) rebuilds one buffer at a time, the kept rows joined to a zero tail of the rows it adds,
/// so at its peak the widest buffer's old copy and that tail are alive beside the new buffer; the MTP head's rebuilds inside
/// its forward's graph, so its whole cache's old copies and tails are. Old copy and tail make up the new buffer whole, so
/// the dearest regrow of a request is its last, whatever capacity the cache grew from: a buffer of the request's final
/// capacity (`KVCache.heldRows`, the one rule the cache grows by, from the capacity a restore holds, `warm.capacity_tokens`,
/// else none). Each buffer takes the rows its side allows: any on the engine, the page grid of its layer's buffers on MLX.
/// Nothing where the prompt's own capacity already holds the reply, as a reservation or a restore leaves it, and for an arch
/// whose requests reserve no capacity.
pub fn decodeRegrowBytes(config: *const model_mod.ModelConfig, seq: u64, max_tokens: u64, kv_bits: u64, chunk: u64, warm: WarmPrefix) u64 {
    if (!config.reservesKvCapacity()) return 0;
    const hold = requestHold(config, seq, max_tokens, chunk, getEffectiveContextLength(config), speculativeRowsPastEnd(config, warm));
    const head = headBilled(config, warm);
    const head_bits = if (head) bills_policy.archHook("headKvBits", u64, config, .{}) orelse bills_policy.defaultKvBits(config) else 0;
    return decodeRegrowBytesForHold(config, seq, kv_bits, warm, hold, head, head_bits);
}

fn decodeRegrowBytesForHold(config: *const model_mod.ModelConfig, seq: u64, kv_bits: u64, warm: WarmPrefix, hold: trunk.Hold, head: bool, head_bits: u64) u64 {
    if (!config.reservesKvCapacity()) return 0;
    const start = if (warm.matched_tokens > 0) warm.capacity_tokens else 0;
    var most: u64 = ringCompactionBytes(config, kv_bits);
    // `pagedRows(rows, grid) >= rows`, so once the unpaged policy already holds `hold.end`, every buffer's regrow is 0.
    if (hold.end > 0 and trunk.KVCache.heldRows(start, seq, hold, &.{}) >= hold.end) return most;
    // The head's cache grows inside its forward's graph, which keeps every buffer's old copy and tail beside the new; it holds
    // the shape of the trunk's first attention layer. The two never coexist: the trunk's grows ahead of its forward.
    var head_row: u64 = if (head) bills_policy.mtpHeadKvBytesPerToken(config) else 0;
    const on_engine = cooler_side.onEngine(config);
    var last: ?[4]u64 = null;
    var li: u32 = 0;
    while (li < config.num_hidden_layers) : (li += 1) {
        if (!config.isKvPerTokenLayer(li)) continue;
        const parts = layerBufferRowBytes(config, li, kv_bits);
        if (head_row > 0) {
            const head_parts = layerBufferRowBytes(config, li, head_bits);
            most = @max(most, lastRegrowBytes(config, start, seq, hold, if (on_engine) &.{} else &head_parts, head_row));
            head_row = 0;
        }
        if (last) |p| if (std.mem.eql(u64, &p, &parts)) continue;
        last = parts;
        most = @max(most, lastRegrowBytes(config, start, seq, hold, if (on_engine) &.{} else &parts, std.mem.max(u64, &parts)));
    }
    return most;
}

/// What a Sushi Cooler request's commit holds past the state it has, at its dearest copy. The cut of its cache
/// (`KVCache.shrinkToRows`) rebuilds a buffer at a time, its old copy released before the next, so the most alive is the widest
/// buffer's copy, at most a row short of the request's capacity (a buffer already at its rows is not copied); the trunk's
/// buffers, the MTP head's KV, and the MTP head's pooled QSA bank (`qwen4MtpShrinkToRows`, one bank settled before handoff)
/// run serially and never coexist. The trunk QSA history's handoff (`commitQsaHistoryToLatest`) runs last and copies the
/// pooled banks of every layer at once, at the most rows a checkpoint can keep (`commitQsaCopyBytes`).
/// Nothing on MLX, which commits the capacity it holds.
pub fn commitTrimBytes(config: *const model_mod.ModelConfig, seq: u64, max_tokens: u64, kv_bits: u64, chunk: u64, warm: WarmPrefix) u64 {
    if (!config.reservesKvCapacity() or !cooler_side.onEngine(config)) return 0;
    const hold = requestHold(config, seq, max_tokens, chunk, getEffectiveContextLength(config), speculativeRowsPastEnd(config, warm));
    const head = headBilled(config, warm);
    const head_bits = if (head) bills_policy.archHook("headKvBits", u64, config, .{}) orelse bills_policy.defaultKvBits(config) else 0;
    return commitTrimBytesForHold(config, kv_bits, hold, head, head_bits);
}

pub fn commitTrimBytesForHold(config: *const model_mod.ModelConfig, kv_bits: u64, hold: trunk.Hold, head_init: bool, head_bits: u64) u64 {
    if (!config.reservesKvCapacity() or !cooler_side.onEngine(config)) return 0;
    const rows = trunk.KVCache.heldRows(0, hold.end, hold, &.{}) -| 1;
    var head = head_init;
    var widest: u64 = 0;
    var li: u32 = 0;
    while (li < config.num_hidden_layers) : (li += 1) {
        if (!config.isKvPerTokenLayer(li)) continue;
        widest = @max(widest, std.mem.max(u64, &layerBufferRowBytes(config, li, kv_bits)));
        if (head) {
            widest = @max(widest, std.mem.max(u64, &layerBufferRowBytes(config, li, head_bits)));
            head = false;
        }
    }
    const qsa_head = head_init and bills_policy.mtpHeadQsaRingBytes(config) > 0;
    return @max(pooledCacheBytes(config, rows *| widest), commitQsaCopyBytesFor(config, hold.end, qsa_head));
}

/// The pooled QSA banks a commit copies into its checkpoint for a history of `keep_rows` rows (the blocks
/// `ssm_cache.truncatePooled` keeps), a bank per layer, each at the pool's size class. Zero where the arch keeps no such history.
pub fn commitQsaCopyBytes(config: *const model_mod.ModelConfig, keep_rows: u64) u64 {
    return commitQsaCopyBytesFor(config, keep_rows, false);
}

pub fn commitQsaCopyBytesFor(config: *const model_mod.ModelConfig, keep_rows: u64, with_head: bool) u64 {
    const trunk_banks: u64 = if (config.qsaHistoryBytesPerToken() > 0) config.attnCacheLayerCount() else 0;
    const head_banks: u64 = if (with_head and config.indexer_head_dim > 0) 1 else 0;
    const banks: u64 = @max(trunk_banks, head_banks);
    if (banks == 0) return 0;
    // `keptPooledBlocks` in u64: the max-context search asks rows past a c_int.
    const blocks: u64 = keep_rows / @max(config.indexer_compress_ratio, 1);
    return banks *| pooledCacheBytes(config, blocks *| config.qsaPooledRowBytes());
}

/// What a decode step that passes the cap of a ringed arch's sliding layers holds beside their live rings: every layer's ring
/// grows past its cap by the cache's rule, then compacts into a fresh ring of its cap that the kept rows are copied into, in
/// the one graph of the forward, so the old ring, the grown buffer, the fresh ring, the kept rows and the row the step appends
/// are alive at once, less the live ring they settle to. The most MLX can hold: it frees a layer's old rings as its command buffers complete. Each
/// step passes the cap again, so a ringed arch bills it at every prompt; zero for an arch that rings nothing.
pub fn ringCompactionBytes(config: *const model_mod.ModelConfig, kv_bits: u64) u64 {
    const rows = config.swaRingTokens();
    if (rows == 0) return 0;
    const KV = trunk.KVCache;
    // The old ring, the grown buffer (the row the step appends is in it), the fresh ring and the kept rows, and the appended row's own rows.
    const alive = rows +| KV.nextCapacityPolicy(@intCast(rows), @intCast(rows + 1)) +| KV.ringKeep(config.sliding_window) +| 1;
    return bills_policy.kvBytesPerTokenAtBits(config.swaRingBytes(), kv_bits) / rows *| alive;
}

/// A buffer of `row` bytes a row that must still grow after the prompt's prefill rebuilds, at its last regrow, a buffer of its
/// final capacity from its old rows and a zero tail; none where the prompt's capacity holds the request's last row. `grid`:
/// the page grid its rows land on (none: any rows).
pub fn lastRegrowBytes(config: *const model_mod.ModelConfig, start: u64, seq: u64, hold: trunk.Hold, grid: []const u64, row: u64) u64 {
    const KV = trunk.KVCache;
    if (KV.heldRows(start, seq, hold, grid) >= hold.end) return 0;
    return pooledCacheBytes(config, KV.heldRows(0, hold.end, hold, grid) *| row);
}

/// On a Cooler load each cache buffer is held at its pool size class: at least a 16 KiB page for small buffers
/// (`pool_class.poolBytes`) and at most a sixteenth over its bytes for multi-buffer sums or large buffers.
pub fn pooledCacheBytes(config: *const model_mod.ModelConfig, bytes: u64) u64 {
    if (!cooler_side.onEngine(config)) return bytes;
    const class_bytes: u64 = if (std.math.cast(usize, bytes)) |n|
        pool_class.poolBytes(n)
    else
        bytes;
    return @max(bytes +| bytes / 16, class_bytes);
}

/// Rows a speculative round writes past the reply's last row: the drafts of its widest verify, the MTP head's depth or
/// a block drafter's block less its anchor. The trunk's cache, its history and the head's grow to them.
pub fn speculativeRowsPastEnd(config: *const model_mod.ModelConfig, warm: WarmPrefix) u64 {
    if (headBilled(config, warm)) return mtp_mod.MAX_DEPTH;
    if (config.dflash.loaded and !arch_config.fact(config, "own_dflash_bill")) return @import("sampler_draw.zig").max_rows - 1;
    return 0;
}

/// Whether a request's bill holds the MTP head's cache: it runs MTP, or MTP is forced and no DFlash2 drafter outranks it.
pub fn headBilled(config: *const model_mod.ModelConfig, warm: WarmPrefix) bool {
    return warm.mtp_on or (bills_policy.forceMtpFor(config) and !config.dflash.loaded);
}

/// The per-token storage of a request's cache at the rows it holds by its last (`cacheCapacityTokens`), each buffer at
/// the pool's size class: what the bill prices and what admission commits (`cacheCommitBytes`) are these terms.
pub const CacheStorage = struct {
    rows: u64,
    kv: u64,
    /// The out-of-cache history (`statePerTokenBilled`) and, where the head is billed, the head's.
    state: u64,
    head_kv: u64,
    /// What a decode regrow of the KV holds past the cache at its last row (`decodeRegrowBytes`).
    regrow: u64,
};

pub fn cacheStorage(config: *const model_mod.ModelConfig, seq: u64, max_tokens: u64, kv_bits: u64, chunk: u64, warm: WarmPrefix) CacheStorage {
    const ctx = getEffectiveContextLength(config);
    const past = speculativeRowsPastEnd(config, warm);
    const hold = requestHold(config, seq, max_tokens, chunk, ctx, past);
    const head = headBilled(config, warm);
    const head_bits = if (head) bills_policy.archHook("headKvBits", u64, config, .{}) orelse bills_policy.defaultKvBits(config) else 0;
    const kv_per_tok = bills_policy.kvBytesPerTokenAtBits(config.kvBytesPerToken(), kv_bits);
    return cacheStorageForHold(config, seq, kv_bits, warm, hold, head, head_bits, kv_per_tok);
}

fn cacheStorageForHold(config: *const model_mod.ModelConfig, seq: u64, kv_bits: u64, warm: WarmPrefix, hold: trunk.Hold, head: bool, head_bits: u64, kv_per_tok: u64) CacheStorage {
    // Each buffer grows on its own steps: the KV and the head's on MLX's page grid at their bits, the history on the policy.
    const rows = @max(cacheCapacityTokensForHold(config, hold, kv_bits), seq);
    const head_state: u64 = if (head) bills_policy.mtpHeadStateBytesPerToken(config) else 0;
    const state_per_tok = bills_policy.statePerTokenBilled(config) +| head_state;
    const state_rows = if (state_per_tok > 0) @max(cacheCapacityTokensForHold(config, hold, null), seq) else 0;
    const head_kv_per_tok: u64 = if (head) bills_policy.mtpHeadKvBytesPerToken(config) else 0;
    const head_rows = if (head_kv_per_tok > 0)
        (if (head_bits == kv_bits) rows else @max(cacheCapacityTokensForHold(config, hold, head_bits), seq))
    else
        0;
    return .{
        .rows = rows,
        .kv = pooledCacheBytes(config, rows *| kv_per_tok),
        .state = if (state_per_tok > 0) pooledCacheBytes(config, state_rows *| state_per_tok) else 0,
        .head_kv = if (head_kv_per_tok > 0) pooledCacheBytes(config, head_rows *| head_kv_per_tok) else 0,
        .regrow = decodeRegrowBytesForHold(config, seq, kv_bits, warm, hold, head, head_bits),
    };
}

/// What a request commits at admission where its arch's bill opts in (`commitsCache`): its cache's storage as its bill
/// prices it (`cacheStorage`), the MTP head's where the request runs it, drained as the cache becomes resident.
pub fn cacheCommitBytes(config: *const model_mod.ModelConfig, prompt_len: u64, max_tokens: u64, kv_bits: u64, chunk: u64, mtp_on: bool) u64 {
    const st = cacheStorage(config, prompt_len, max_tokens, kv_bits, chunk, .{ .mtp_on = mtp_on });
    return st.kv +| st.state +| st.head_kv;
}

/// Tokens of cache capacity a request reserves at admission (prompt + generation + one chunk
/// of slack); `KVCache.reserve_tokens` allocates it on the first grow so the prefill never
/// runs a second grow. The guard and the allocator are the same number by construction.
pub fn reservedCacheTokens(seq: u64, max_tokens: u64, chunk: u64, ctx: u64) u64 {
    return trunk.KVCache.reservedTokens(seq, max_tokens, chunk, ctx);
}

/// Bytes of SSM checkpoints a prefill is still holding at its last chunk (~1.9 GB on a 36-layer
/// GDN trunk, billed at zero before #353). Mirrors the prefill loop's stride. `matched` is the
/// restored prefix: a warm prefill captures only over `seq - matched` (the entry's own
/// checkpoints are already resident and merged, never re-allocated).
pub fn retainedSsmCheckpointBytes(config: *const model_mod.ModelConfig, seq: u64, matched: u64, chunk: u64) u64 {
    const per_cp = config.ssmCheckpointBytes();
    const launch_stride = bills_policy.launchCheckpointStride(config);
    if (per_cp == 0 or launch_stride == 0) return 0;
    if (bills_policy.archHook("retainedCheckpoints", u64, config, .{ seq, matched })) |bytes| return bytes;
    const stride: u64 = walkStride(config, launch_stride, chunk);
    if (stride == 0) return 0;
    // Stride-aligned capture positions in `(matched, seq]` plus the always-on end-of-prompt
    // snapshot, the only capture a warm append shorter than one stride makes.
    const span: u64 = seq -| @min(matched, seq);
    var n: u64 = seq / stride -| @min(matched, seq) / stride;
    if (prefill_plan.endSnapshotTaken(@intCast(span), matched > 0, prefill_plan.SSM_SNAPSHOT_BACKOFF)) n += 1;
    if (launch_state.ssm_checkpoint_max > 0) n = @min(n, launch_state.ssm_checkpoint_max);
    if (ssmResidentCap(config)) |cap| n = @min(n, cap);
    return n * per_cp;
}

/// The checkpoint state a thinking request holds past its prefill's, for the arch that takes one.
pub fn thoughtPointBytes(config: *const model_mod.ModelConfig, warm: WarmPrefix) u64 {
    return bills_policy.archHook("thoughtPoint", u64, config, .{warm}) orelse 0;
}

/// The most checkpoint states a request holds at once when its arch runs an SSD tier; null = every one stays in RAM.
pub fn ssmResidentCap(config: *const model_mod.ModelConfig) ?u64 {
    return bills_policy.archHook("residentCheckpointCap", u64, config, .{});
}

/// The sliding DFlash2 assistant's per-request bytes on a non-GLM target: the physical window and
/// its trim copies, plus the tap and encoder rows of one prefill chunk.
pub fn dflashRequestBytes(config: *const model_mod.ModelConfig, chunk: u64) u64 {
    if (!config.dflash.loaded or arch_config.fact(config, "own_dflash_bill")) return 0;
    return config.dflash.window_bytes *| 4 +| config.dflash.capture_bytes_per_token *| chunk +| 64 * 1024 * 1024;
}

pub fn prefillRequestTermsWith(
    config: *const model_mod.ModelConfig,
    seq: u64,
    max_tokens: u64,
    kv_bits: u64,
    chunk: u64,
    warm: WarmPrefix,
    fwd: u64,
    past: u64,
    mtp_on: bool,
    kv_dense_per_tok: u64,
) PrefillRequestTerms {
    // Arch gate for every term (all new, all measured on qwen4_exp alone; the reservation's
    // allocator twin is gated too, so an ungated guard billed memory never reserved). `.{}` is
    // the identity: `prefillMemoryNeeded` then reduces to the previous expression. A ringed arch
    // joins through the narrower `reservesKvCapacity`; every term it does not have stays zero on
    // its own (no QSA history, no SSM checkpoints); its MTP heads bill `mimo_mtp.State.billedBytes`.
    if (!config.reservesKvCapacity()) return .{};
    const kv_per_tok = bills_policy.kvBytesPerTokenAtBits(kv_dense_per_tok, kv_bits);
    const hold = requestHold(config, seq, max_tokens, chunk, getEffectiveContextLength(config), past);
    const head_bits = if (mtp_on) bills_policy.archHook("headKvBits", u64, config, .{}) orelse bills_policy.defaultKvBits(config) else 0;
    // The whole cache the request holds by its last row, reserved up front or grown to (`cacheCapacityTokens`).
    const storage = cacheStorageForHold(config, seq, kv_bits, warm, hold, mtp_on, head_bits, kv_per_tok);
    const reserved = storage.rows;
    const head_qsa_ring: u64 = if (mtp_on) bills_policy.mtpHeadQsaRingBytes(config) else 0;
    // Rows the restore hands over without allocating another copy. KV only: the history is
    // privatised on restore (`seedCapBuf`), so crediting it cancelled the one-copy bill outright.
    const credited = warm.creditedRows(reserved);
    const decode_keys = hold.end;
    const decode_rows = decodeForwardRows(past);
    return .{
        // The pool holds each layer's whole cache at its size class, the prompt's rows with the reply's: this prices
        // it whole, less the prompt's raw rows `prefillMemoryNeeded` bills.
        .reserved_kv_bytes = storage.kv -| seq * kv_per_tok,
        .state_bytes = storage.state +| (if (mtp_on) bills_policy.mtpHeadRingBytes(config) else 0),
        // The warm span, not the prompt; read regardless of `will_donate` (a shared restore skips the same rows).
        .checkpoint_bytes = retainedSsmCheckpointBytes(config, seq, warm.matched_tokens, chunk) +| thoughtPointBytes(config, warm),
        .shared_resident_bytes = credited *| kv_per_tok,
        .grow_coexist_bytes = growCoexistBytes(config, warm, seq, reserved, kv_per_tok),
        .decode_regrow_bytes = storage.regrow,
        .commit_trim_bytes = commitTrimBytesForHold(config, kv_bits, hold, mtp_on, head_bits),
        .qsa_ring_bytes = bills_policy.slotRingBytes(config, kv_bits) +| head_qsa_ring,
        .mtp_head_kv_bytes = storage.head_kv,
        .dflash_bytes = dflashRequestBytes(config, fwd),
        .dequant_scratch_bytes = kvDequantScratchBytes(config, seq, @min(fwd, seq)),
        .uplift_16ths = billUplift16ths(config, seq),
        .decode_keys = decode_keys,
        .decode_dequant_scratch_bytes = kvDequantScratchBytes(config, decode_keys, decode_rows),
    };
}

/// Rows a speculative round's verify forward is billed at: a verify block's.
const ROUND_ROWS: u64 = @import("sampler_draw.zig").max_rows;

/// The recurrent states a speculative round's capture keeps past the new state, by the arch's rule.
pub fn roundCaptureBytes(config: *const model_mod.ModelConfig) u64 {
    return (bills_policy.archHook("roundCaptureStates", u64, config, .{}) orelse 0) *| config.ssmCheckpointBytes();
}

/// Everything the admission guard bills for one request at one prefill width, so the
/// per-request chunk chooser prices a rung with the same function that admits it. `chunk` is
/// the width the forward will run, already through `prefill_plan.effectivePrefillChunk`.
pub fn prefillNeededAtChunk(
    config: *const model_mod.ModelConfig,
    seq: u64,
    max_tokens: u32,
    kv_bits: u64,
    chunk: u64,
    warm: WarmPrefix,
) u64 {
    return requestHeldBytes(config, seq, max_tokens, kv_bits, chunk, warm) +| billMargin(config);
}

/// The bill with no decoder pool lent (`borrowableBytes` 0): what a request's forwards take from the pool themselves.
/// Admission nets out the pools a prefill may release, since a forward the live headroom cannot hold releases them
/// first; a forward the headroom holds releases none, so a check of what a forward asks (the served warm) reads this.
pub fn prefillNeededAtChunkUnlent(
    config: *const model_mod.ModelConfig,
    seq: u64,
    max_tokens: u32,
    kv_bits: u64,
    chunk: u64,
    warm: WarmPrefix,
) u64 {
    var own = config.*;
    own.expert_borrow_bytes = 0;
    own.expert_lent_bytes = 0;
    return prefillNeededAtChunk(&own, seq, max_tokens, kv_bits, chunk, warm);
}

/// What a request holds at its peak, its storage and its widest forward's transients: exact on Sushi Cooler (the bill
/// adds `billMargin`), with the calibrated net on MLX. An arch's own `requestBill` replaces `requestPhasesFor`, so
/// it restates every term of it that is not zero for the arch (each arch's bill test holds it to that).
pub fn requestHeldBytes(
    config: *const model_mod.ModelConfig,
    seq: u64,
    max_tokens: u32,
    kv_bits: u64,
    chunk: u64,
    warm: WarmPrefix,
) u64 {
    if (bills_policy.archHook("requestBill", u64, config, .{ seq, max_tokens, kv_bits, chunk, warm })) |bill| return bill;
    return requestPhasesFor(config, seq, max_tokens, kv_bits, chunk, warm).peak();
}

/// The generic request bill by phase (`requestPhases`), the one every reader of the bill takes its figure from. The
/// forward-width terms past `prefillMemoryNeeded` (the QSA select's mask, a ringed arch's band sheet, the FP8 and trellis
/// weight copies, the forward's moments) are the chunk's alone: a decode step is one row, which holds none of them. The
/// streamed experts' fill and the in-flight buffers of the eval cadence are held by every forward.
pub fn requestPhasesFor(
    config: *const model_mod.ModelConfig,
    seq: u64,
    max_tokens: u32,
    kv_bits: u64,
    chunk: u64,
    warm: WarmPrefix,
) RequestPhases {
    // The forward terms price the widest forward; the reservation keeps the chunk.
    const fwd = requestForwardRows(config, seq, chunk, warm.matched_tokens);
    const past = speculativeRowsPastEnd(config, warm);
    const head = headBilled(config, warm);
    const kv_dense = config.kvBytesPerToken();
    const terms = prefillRequestTermsWith(config, seq, max_tokens, kv_bits, chunk, warm, fwd, past, head, kv_dense);
    return requestPhasesWith(config, seq, kv_bits, fwd, terms, past, head, kv_dense);
}

/// `requestPhasesFor` reusing already-computed `terms` for the same `(config, seq, max_tokens, kv_bits, chunk, warm)`.
pub fn requestPhasesForTerms(
    config: *const model_mod.ModelConfig,
    seq: u64,
    kv_bits: u64,
    chunk: u64,
    warm: WarmPrefix,
    terms: PrefillRequestTerms,
) RequestPhases {
    const fwd = requestForwardRows(config, seq, chunk, warm.matched_tokens);
    const past = speculativeRowsPastEnd(config, warm);
    const head = headBilled(config, warm);
    return requestPhasesWith(config, seq, kv_bits, fwd, terms, past, head, config.kvBytesPerToken());
}

fn requestPhasesWith(
    config: *const model_mod.ModelConfig,
    seq: u64,
    kv_bits: u64,
    fwd: u64,
    terms: PrefillRequestTerms,
    past: u64,
    head: bool,
    kv_dense: u64,
) RequestPhases {
    const heads: u64 = config.num_attention_heads;
    const kv_heads: u64 = config.num_key_value_heads;
    const hdim: u64 = config.head_dim;
    const hidden: u64 = config.hidden_size;
    const ffn: u64 = prefillFfnWidth(config);
    // A decode forward: the verify block's rows where the request speculates, else one.
    const rows = decodeForwardRows(past);
    return requestPhases(seq, heads, kv_heads, kv_dense, hdim, config.prefillScoreHeadDim(), hidden, ffn, kv_bits, fwd, config.prefillAttnKeys(seq), prefillStreamBytesPerToken(config), prefillDequantWeightBytes(config), terms, .{
        .prefill = forwardWidthBytes(config, kv_bits, fwd, seq, head),
        .decode = forwardWidthBytes(config, kv_bits, rows, terms.decode_keys, head),
        .both = (if (config.expert_streaming) config.expert_fill_peak_bytes else 0) +
            bills_machine.cadenceInflightBytes(bills_machine.mlx_mb_per_buffer),
    });
}

/// What a forward of `fwd` rows over `keys` holds past `prefillMemoryNeeded`'s terms: the QSA select's mask, a ringed arch's
/// band sheet, the FP8 and trellis weight copies, and the INT8 NAX activation scratch.
/// The prefill chunk, the load-time sizer, and the decode step are priced by it alike.
pub fn forwardWidthBytes(config: *const model_mod.ModelConfig, _: u64, fwd: u64, keys: u64, _: bool) u64 {
    return qsaMaskBytes(config, fwd, keys) +
        slidingBandScoreBytes(config, fwd) +
        fp8DequantScratchBytes(config, fwd) +
        trunkDecodeScratchBytes(config, fwd) +
        affineInt8ScratchBytes(config, fwd);
}

/// The rows a decode step's forward carries: a speculative round's verify block, else one.
fn decodeForwardRows(past: u64) u64 {
    return if (past > 0) ROUND_ROWS else 1;
}

/// The widest forward a request of `seq` tokens, `matched` of them restored, runs at `chunk` (`prefill_plan.widestForward`:
/// the chunk loop's own cut, a tail it absorbs included), never under the chunk: the rows every forward-width term of
/// its bill prices.
pub fn requestForwardRows(config: *const model_mod.ModelConfig, seq: u64, chunk: u64, matched: u64) u64 {
    // A fixed chunk merges no tail (`prefill_plan.chunkEndFor`).
    if (config.static_prefill_chunk != 0) return @min(chunk, @max(seq, 1));
    const widest = prefill_plan.widestForward(@intCast(seq -| matched -| 1), @intCast(@max(chunk, 1)), adaptivePrefillChunkEnabled(config));
    return @max(@min(chunk, @max(seq, 1)), widest);
}

/// Headroom a rung must clear beyond its own bill when the long-context gate is what widened
/// it: past that width the machine cap frozen at load no longer bounds the forward, and
/// `prefillMemoryNeeded` is documented to UNDER-bill quantized prefill by about this much.
/// Narrower rungs keep the plain bill, so no other admission decision moves.
pub const PREFILL_WIDE_RUNG_MARGIN_PCT: u64 = 22;

/// Test seam: false makes the load-time pin the width again.
pub var per_request_chunk_override: ?bool = null;

pub fn perRequestPrefillChunkEnabled(config: *const model_mod.ModelConfig) bool {
    if (!config.perRequestPrefillChunk()) return false;
    return per_request_chunk_override orelse true;
}

/// The widest ladder rung this request can afford, priced by the same estimator that admits
/// it against post-eviction memory. Candidates are priced at the width the forward will run
/// (`effectivePrefillChunk` caps by arch), and the width is returned, not the rung. The ladder
/// runs from the model's max down to its min; nothing fitting runs the min.
pub fn chooseRequestPrefillChunk(
    config: *const model_mod.ModelConfig,
    seq: u64,
    max_tokens: u32,
    kv_bits: u64,
    available: u64,
    load_time_pin: u32,
    warm: WarmPrefix,
) u32 {
    // The arch gate first: an ungated arch's answer is the load-time pin, as before.
    if (!perRequestPrefillChunkEnabled(config)) return load_time_pin;
    const b = bills_ledger.chunkBoundsOf(config);
    // GLM's checkpoints yield to the width: a request keeps those the chosen width leaves room for.
    var rung_warm = warm;
    rung_warm.checkpoints = 0;
    for (bills_policy.PREFILL_CHUNK_LADDER) |r| {
        if (r > b.max or r < b.min) continue;
        const width: u64 = rungWidth(config, seq, r, config.longCtxGated());
        const bill = prefillNeededAtChunk(config, seq, max_tokens, kv_bits, width, rung_warm);
        const needed = if (width > rungWidth(config, seq, r, false))
            bill *| (100 + PREFILL_WIDE_RUNG_MARGIN_PCT) / 100
        else
            bill;
        if (needed <= available) return @intCast(width);
    }
    return @intCast(rungWidth(config, seq, b.min, config.longCtxGated()));
}

/// The widest width a served request's ladder forwards at a short prompt: the model's max, bounded as a request's rung
/// is. A load's served warm takes this width, not the global default.
pub fn widestServedRung(config: *const model_mod.ModelConfig) u32 {
    if (config.static_prefill_chunk != 0) return config.static_prefill_chunk;
    return @intCast(rungWidth(config, 1, bills_ledger.chunkBoundsOf(config).max, config.longCtxGated()));
}

/// The widest rung a request may take.
pub fn ladderTop(config: *const model_mod.ModelConfig) u32 {
    return bills_ledger.chunkBoundsOf(config).max;
}

/// The width one ladder rung forwards at. `long_ctx_gated = false` asks what the rung would be
/// without the long-context gate, i.e. the width the load-time machine cap still bounds.
pub fn rungWidth(config: *const model_mod.ModelConfig, seq: u64, rung: u32, long_ctx_gated: bool) u64 {
    const b = bills_ledger.chunkBoundsOf(config);
    return @min(
        @as(u64, prefill_plan.requestPrefillChunk(
            config.prefillScoreHeadDim(),
            config.num_attention_heads,
            @intCast(seq),
            config.has_sliding_window,
            config.isMoe(),
            long_ctx_gated,
            rung,
            bills_ledger.checkpointStrideBase(config),
            b.max_given,
        )),
        @as(u64, std.math.maxInt(u32)),
    );
}

/// The width handed to the forward (`Generator.pinned_prefill_chunk`): one rule for the
/// connection thread's bill and the scheduler's pick. Off the ladder (the vision kill switch, an
/// arch that does not pick per request) the load-time pin is used inside the model's bounds.
pub fn requestPrefillPick(config: *const model_mod.ModelConfig, seq: u64, max_tokens: u32, kv_bits: u64, available: u64, unchunked_prefill: bool, warm: WarmPrefix) u32 {
    if (config.static_prefill_chunk != 0) return config.static_prefill_chunk;
    if (unchunked_prefill or !perRequestPrefillChunkEnabled(config)) {
        const b = bills_ledger.chunkBoundsOf(config);
        const width = if (config.pinned_prefill_chunk > 0) config.pinned_prefill_chunk else bills_ledger.checkpointStrideBase(config);
        if (!b.max_given and !b.min_given) return width;
        return std.math.clamp(width, if (b.min_given) b.min else 0, if (b.max_given) b.max else std.math.maxInt(u32));
    }
    return chooseRequestPrefillChunk(config, seq, max_tokens, kv_bits, available, config.pinned_prefill_chunk, warm);
}

/// Test seam: false turns the per-chunk adaptive width off.
pub var adaptive_chunk_override: ?bool = null;

/// The per-chunk adaptive width: subordinate to the per-request gate, and only where the bounds leave the width a
/// choice: min == max pins it and turns widening off.
pub fn adaptivePrefillChunkEnabled(config: *const model_mod.ModelConfig) bool {
    // Arch first: the cheapest and most selective, and this runs once per chunk boundary.
    if (!config.perRequestPrefillChunk()) return false;
    if (!perRequestPrefillChunkEnabled(config)) return false;
    const b = bills_ledger.chunkBoundsOf(config);
    if (b.min >= b.max) return false;
    return adaptive_chunk_override orelse true;
}

/// Consecutive supporting probes a widening needs: the probe is taken after `mlx_clear_cache`
/// and never contains a chunk's own peak, so the second reading pays for that blind spot.
pub const PREFILL_WIDEN_PROBES: u8 = 2;

/// What one chunk of `width` costs beyond what is already resident: its transient envelope
/// plus the per-token state the chunk is about to write. The growth term is billed even under
/// the reservation (short prompts do grow per chunk).
pub fn prefillChunkCost(
    config: *const model_mod.ModelConfig,
    kv_bits: u64,
    width: u64,
    kv_len: u64,
    room: trunk.Room,
) u64 {
    return chunkCostLending(config, kv_bits, width, kv_len, room, lendableBytes(config));
}

fn chunkCostLending(config: *const model_mod.ModelConfig, kv_bits: u64, width: u64, kv_len: u64, room: trunk.Room, lent: u64) u64 {
    // An arch whose forward's cap grows with the position it ends at prices the chunk as the forward it becomes.
    const transient = bills_policy.archHook("chunkTransientAt", u64, config, .{ kv_bits, width, kv_len }) orelse prefillTransientReserveAtKv(config, kv_bits, width, kv_len);
    return (transient -| lent) +| chunkGrowthBytes(config, kv_bits, width, kv_len, room);
}

/// The rows each cache buffer is regrown to when a chunk of `width` rows at `kv_len` passes what the cache holds (`room`):
/// the allocators' own growth rule (`KVCache.heldRows`), the KV's in tokens and the history's in rows of
/// `indexer_compress_ratio` tokens, as tokens. 0 where the buffer has the rows already, or where the request's commit holds them.
const ChunkGrowth = struct { kv_rows: u64, state_rows: u64 };

fn chunkGrowth(config: *const model_mod.ModelConfig, width: u64, kv_len: u64, room: trunk.Room) ChunkGrowth {
    const KV = trunk.KVCache;
    const ratio: u64 = @max(config.indexer_compress_ratio, 1);
    const end = kv_len +| width;
    const kv_cap = kv_len +| room.kv_free;
    const state_cap = (kv_len +| ratio - 1) / ratio +| room.state_free;
    const state_need = (end +| ratio - 1) / ratio;
    const state_hold = room.hold.per(ratio);
    // A reserved request's admission commit (`cacheCommitBytes`) already holds the rows its reservation grows the cache
    // to: only a regrow past them is the chunk's.
    const kv_commit: u64 = if (room.hold.reserve > 0) KV.heldRows(0, room.hold.reserve, room.hold, &.{}) else 0;
    const state_commit: u64 = if (room.hold.reserve > 0) KV.heldRows(0, state_hold.reserve, state_hold, &.{}) else 0;
    const kv_rows = if (end <= kv_cap) 0 else KV.heldRows(kv_cap, end, room.hold, &.{});
    const state_rows = if (state_need <= state_cap) 0 else KV.heldRows(state_cap, state_need, state_hold, &.{});
    return .{
        .kv_rows = if (kv_rows <= kv_commit) 0 else kv_rows,
        .state_rows = if (state_rows <= state_commit) 0 else state_rows *| ratio,
    };
}

/// What a chunk's rows add to the cache. On a Cooler load a buffer that outgrows its capacity is replaced by one of the
/// rows the allocators' growth rule makes of it from the capacity it holds now (`room`), held at its pool size class
/// (`pooledCacheBytes`) beside the old one, which the pool's in-use reading already counts: the whole new buffer is
/// what the chunk takes. A cache with the rows to spare grows nothing.
pub fn chunkGrowthBytes(config: *const model_mod.ModelConfig, kv_bits: u64, width: u64, kv_len: u64, room: trunk.Room) u64 {
    // An arch whose rows are not the KV cache's grows them by its own rule, from the capacity it holds.
    if (bills_policy.archHook("chunkGrowthBytes", u64, config, .{ kv_bits, width, kv_len, room })) |bytes| return bytes;
    const kv_tok = bills_policy.kvBytesPerTokenAtBits(config.kvBytesPerToken(), kv_bits);
    const state_tok = bills_policy.statePerTokenBilled(config);
    if (!cooler_side.onEngine(config)) return width *| (kv_tok +| state_tok);
    const grown = chunkGrowth(config, width, kv_len, room);
    return pooledCacheBytes(config, grown.kv_rows *| kv_tok) +| pooledCacheBytes(config, grown.state_rows *| state_tok);
}

/// The room a cache gives the chunk after the one `chunkGrowth` priced, which grew it to those rows: a cold cache's, which the
/// policy alone grows (a reservation's rows are its commit's, which this does not walk).
fn roomAfter(config: *const model_mod.ModelConfig, width: u64, kv_len: u64, room: trunk.Room) trunk.Room {
    if (bills_policy.archHook("roomAfter", trunk.Room, config, .{ width, kv_len, room })) |after| return after;
    const ratio: u64 = @max(config.indexer_compress_ratio, 1);
    const grown = chunkGrowth(config, width, kv_len, room);
    const end = kv_len +| width;
    const kv_cap = if (grown.kv_rows > 0) grown.kv_rows else kv_len +| room.kv_free;
    const state_cap = if (grown.state_rows > 0) grown.state_rows / ratio else (kv_len +| ratio - 1) / ratio +| room.state_free;
    return .{ .kv_free = kv_cap -| end, .state_free = state_cap -| (end +| ratio - 1) / ratio, .hold = room.hold };
}

/// The widest ladder width, at most `top`, whose first chunk fits `headroom` with no decoder pool borrowed: a load's
/// served warm runs before the server installs the borrow. 0 when none does.
pub fn widestChunkAdmitted(config: *const model_mod.ModelConfig, kv_bits: u64, top: u64, headroom: u64) u32 {
    for (bills_policy.PREFILL_CHUNK_LADDER) |w| {
        if (w <= top and chunkCostLending(config, kv_bits, w, 0, .{}, 0) <= headroom) return w;
    }
    return 0;
}

/// The dearest forward of the served warm's longest prompt at `chunk`-row chunks, as its prefill runs it (the pinned
/// width, a merged tail of up to `TAIL_MERGE_MAX`, with and without the checkpoint stride), lending no decoder pool: the
/// warm runs before the server installs the borrow.
pub fn warmChunkPeakBytes(config: *const model_mod.ModelConfig, kv_bits: u64, chunk: u64) u64 {
    const prefix_len: usize = @intCast(bills_policy.warmLongestPrompt(config, chunk) - 1);
    var peak: u64 = 0;
    for ([_]usize{ 0, launch_state.ssm_checkpoint_stride }) |stride| {
        var walk = prefill_plan.ForwardWalk.init(prefix_len, @intCast(chunk), stride, false);
        // A cold cache: each forward finds what the ones before it grew it to.
        var room: trunk.Room = .{};
        while (walk.next()) |f| {
            peak = @max(peak, chunkCostLending(config, kv_bits, f.end - f.pos, f.pos, room, 0));
            room = roomAfter(config, f.end - f.pos, f.pos, room);
        }
    }
    return peak;
}

/// The widest rung up to `top` whose served warm fits `headroom` (`warmChunkPeakBytes`); 0 when none does.
pub fn warmChunkAdmitted(config: *const model_mod.ModelConfig, kv_bits: u64, top: u64, headroom: u64) u32 {
    for (bills_policy.PREFILL_CHUNK_LADDER) |w| {
        if (w <= top and warmChunkPeakBytes(config, kv_bits, w) <= headroom) return w;
    }
    return 0;
}

/// What a load's served warm needs free beside the load at its narrowest admissible chunk (`chunkBoundsOf(config).min`,
/// defaulting to the ladder's narrowest rung when `--prefill-chunk-min` is unset).
pub fn warmFloorChunkBytes(config: *const model_mod.ModelConfig) u64 {
    const min_chunk: u64 = switch (settings_resolve.chunkBounds(config)) {
        .bounds => |b| b.min,
        .refused => bills_policy.PREFILL_CHUNK_LADDER[bills_policy.PREFILL_CHUNK_LADDER.len - 1],
    };
    return warmChunkPeakBytes(config, bills_policy.defaultKvBits(config), min_chunk);
}

/// The decoder pools a prefill may still release for its working set (`ModelConfig.expert_borrow_bytes`); 0 where the arch lends none.
pub fn borrowableBytes(config: *const model_mod.ModelConfig) u64 {
    return @atomicLoad(u64, &config.expert_borrow_bytes, .monotonic);
}

/// What this model's next prefill takes its working set from: the pools it may still release and those already lent out
/// of it, whose lessee it becomes (`leaseHolderHeadroomNow` counts them free). A request bill and a chunk's width cost
/// net this out, and the live reading they are compared with holds the lent pools off (`promisedActive`): each pool is
/// moved once.
pub fn lendableBytes(config: *const model_mod.ModelConfig) u64 {
    return borrowableBytes(config) +| @atomicLoad(u64, &config.expert_lent_bytes, .monotonic);
}

/// The width the next chunk runs at. Asymmetric because a Metal abort is uncatchable: HOLD
/// while `headroom >= cost(current)` (the estimator carries its own 5/4); STEP DOWN at once,
/// by as many rungs as it takes, floored at `PREFILL_CHUNK_FLOOR`; WIDEN one rung only at
/// 1.25x its cost, after `PREFILL_WIDEN_PROBES` supporting probes, up to `cap`, never after a
/// step-down. `cap` is the widest width this arch forwards for this prompt, not a raw rung.
pub fn adaptivePrefillWidth(
    config: *const model_mod.ModelConfig,
    kv_bits: u64,
    kv_len: u64,
    headroom: u64,
    current: u32,
    cap: u32,
    st: *mtp_plan.AdaptiveWidthState,
) u32 {
    if (cap == 0 or current == 0) return current;
    const floor: u32 = @min(cap, bills_ledger.chunkBoundsOf(config).min);

    if (adaptiveChunkCost(config, kv_bits, current, kv_len, st.room, st.loop_end) > headroom) {
        st.supporting = 0;
        st.ratcheted = true;
        var best: u32 = floor;
        for (bills_policy.PREFILL_CHUNK_LADDER) |rung| {
            const w: u32 = @min(rung, cap);
            if (w >= current or w < floor) continue;
            if (adaptiveChunkCost(config, kv_bits, w, kv_len, st.room, st.loop_end) <= headroom) {
                best = w;
                break;
            }
        }
        return @min(best, current);
    }

    var next: u32 = 0;
    for (bills_policy.PREFILL_CHUNK_LADDER) |rung| {
        const w: u32 = @min(rung, cap);
        if (w > current and w >= floor and (next == 0 or w < next)) next = w;
    }
    if (next == 0 or st.ratcheted) {
        st.supporting = 0;
        return current;
    }
    const asked: u64 = chunkAsk(config, adaptiveChunkCost(config, kv_bits, next, kv_len, st.room, st.loop_end));
    if (asked > headroom) {
        st.supporting = 0;
        return current;
    }
    st.supporting +|= 1;
    if (st.supporting < PREFILL_WIDEN_PROBES) return current;
    st.supporting = 0;
    return next;
}

/// What an arch keeps parked beside its active bytes that no forward of it may take (DeepSeek's decode pool and the
/// engine's free buffers); 0 elsewhere.
fn parkedBytes(config: *const model_mod.ModelConfig, engine_free: u64) u64 {
    return bills_policy.archHook("parkedBytes", u64, config, .{engine_free}) orelse 0;
}

/// One reading of the memory a forward, an encode or a pool's read-back may take now. `live` is the ceiling less the
/// bytes in use, staged and parked; `reusable` the engine's free buffers `live` counted out as parked, which a forward
/// or an encode under its own cap on the engine reuses before it asks for more (`reusableUnderCap`).
pub const Headroom = struct {
    live: u64,
    reusable: u64 = 0,

    /// What a forward or an encode of `need` bytes may take.
    pub fn forNeed(self: Headroom, need: u64) u64 {
        return self.live +| @min(self.reusable, need);
    }

    /// The bound a need is compared against: a need fits exactly when it is at most this (`forNeed`'s fixed point).
    pub fn bound(self: Headroom) u64 {
        return self.live +| self.reusable;
    }
};

/// PURE: the one `Headroom` every live check reads, over the readings.
pub fn headroomFrom(config: *const model_mod.ModelConfig, ceiling: u64, active: u64, staged_host: u64, engine_free: u64) Headroom {
    return .{
        .live = liveHeadroomFrom(config, ceiling, active, staged_host, engine_free),
        .reusable = bills_policy.archHook("reusableUnderCap", u64, config, .{engine_free}) orelse 0,
    };
}

/// `headroomFrom` over the live readings, the lent decoder pools held off (`promisedActive`).
pub fn headroomNow(config: *const model_mod.ModelConfig, staged_host: u64) Headroom {
    const active_mem: usize = gpu_mem.activeBytes();
    return headroomFrom(config, bills_machine.currentGpuMemoryCeiling(active_mem), bills_machine.promisedActive(active_mem, config), staged_host, gpu_mem.engineFree());
}

/// The one reading that counts lent decoder pools free: their lessee's (DeepSeek's borrow, for its prefill's releases
/// and its read-back), and only its OWN (`ModelConfig.expert_lent_bytes`), whose own forwards take them back. Another
/// model's stay in use, as for every promise.
pub fn leaseHolderHeadroomNow(config: *const model_mod.ModelConfig) Headroom {
    const active_mem: usize = gpu_mem.activeBytes();
    const own = @atomicLoad(u64, &config.expert_lent_bytes, .monotonic);
    return headroomFrom(config, bills_machine.currentGpuMemoryCeiling(active_mem), bills_machine.promisedActive(active_mem, config) -| own, 0, gpu_mem.engineFree());
}

/// PURE half of `prefillHeadroomNow`.
pub fn liveHeadroomFrom(config: *const model_mod.ModelConfig, ceiling: u64, active: u64, staged_host: u64, engine_free: u64) u64 {
    return prefillHeadroomFrom(ceiling, active, staged_host) -| parkedBytes(config, engine_free);
}

/// What admission compares a request's bill against: the live headroom, plus the parked bytes the bill holds itself
/// (an arch's `billedParkedBytes`: DeepSeek's decode pool on MLX, none on Cooler) and the engine's free buffers its
/// forwards reuse under their caps (`Headroom.bound`), so admission and every live check read one number.
pub fn admissionAvailableFor(config: *const model_mod.ModelConfig, ceiling: u64, active: u64, engine_free: u64) u64 {
    const billed = bills_policy.archHook("billedParkedBytes", u64, config, .{}) orelse 0;
    const reusable = bills_policy.archHook("reusableUnderCap", u64, config, .{engine_free}) orelse 0;
    return bills_policy.admissionAvailable(ceiling, active) -| (parkedBytes(config, engine_free) -| billed -| reusable);
}

/// What a context is priced against at a reading (`memoryContextAtChunk`, an arch's `memoryContext`): admission's own
/// available with no engine buffer free, the least it reads at that ceiling, less the cache's share.
pub fn contextBudget(config: *const model_mod.ModelConfig, ceiling: u64, active: u64) u64 {
    return admissionAvailableFor(config, ceiling, active, 0) -| bills_policy.ctxCacheShare(ceiling, active, bills_policy.ctxSizingCacheReserve(config));
}

/// The ceiling less what is in use and staged, before an arch's parked bytes (`liveHeadroomFrom`).
pub fn prefillHeadroomFrom(ceiling: u64, active: u64, staged_host: u64) u64 {
    return ceiling -| active -| staged_host;
}

/// `prefillChunkCost` of the forward a chunk of `width` at `kv_len` runs, a tail the loop absorbs at `loop_end` included
/// (`prefill_plan.adaptiveForwardRows`); the width alone where the end is not known.
pub fn adaptiveChunkCost(config: *const model_mod.ModelConfig, kv_bits: u64, width: u64, kv_len: u64, room: trunk.Room, loop_end: ?usize) u64 {
    const rows: u64 = if (loop_end) |e| prefill_plan.adaptiveForwardRows(@intCast(kv_len), e, @intCast(width)) else width;
    return prefillChunkCost(config, kv_bits, rows, kv_len, room);
}

/// Bytes the bill prices for a request's cache that it allocates AFTER admission. A native GLM
/// MLA cache grows row by row (a DFlash2 request reserves it after prefill); a Qwen or MiMo
/// request takes its reserved capacity at its first grow, so it is resident before the next admission. `chunk` is the
/// width the request is admitted and reserved at. It is the decode phase's cache part, never a bill: the storage still
/// to come and the regrow's transient, which a later admission leaves free beside its own `needed` (its larger phase)
/// because the regrow lands while that request is resident. The prefill chunk's transient is not in it.
pub fn admissionCommitBytes(config: *const model_mod.ModelConfig, prompt_len: usize, max_tokens: u32, kv_bits: u64, chunk: u64, warm: WarmPrefix) u64 {
    const stored = bills_policy.archHook("commitBytes", u64, config, .{ prompt_len, max_tokens, kv_bits, chunk, warm.mtp_on }) orelse return 0;
    // The decode regrow (`decodeRegrowBytes`) starts from the capacity a restore holds, which the arch's hook is not given.
    // A request's end holds either the regrow's transient (MLX) or its commit's trim copy (Sushi Cooler), never both.
    return stored +| @max(decodeRegrowBytes(config, prompt_len, max_tokens, kv_bits, chunk, warm), commitTrimBytes(config, prompt_len, max_tokens, kv_bits, chunk, warm));
}

/// What a load's served warm needs free past what the load holds: its dearest forward as it runs, lending no pool
/// (`warmFloorChunkBytes`). The resident and the streamed
/// requirement read it, and through them the cold-load gate (`residentColdLoadBillBytes`) and a refusal.
pub fn warmNeedBytes(config: *const model_mod.ModelConfig) u64 {
    if (bills_ledger.ledgerRequestBeforeLoad(config, bills_policy.warmReach(config, bills_ledger.chunkBeforeLoad(config)))) |bill| return if (cooler_side.onEngine(config)) bill else 0;
    const floor: u64 = bills_policy.PREFILL_CHUNK_LADDER[bills_policy.PREFILL_CHUNK_LADDER.len - 1];
    const request = if (cooler_side.onEngine(config)) warmRequestBill(config, bills_policy.defaultKvBits(config), floor, bills_policy.mtpHeadDefaultOn(config) or config.drafterOn()) else 0;
    return @max(warmFloorChunkBytes(config), request);
}

/// The bill the served warm's longest request is held to at `chunk`-row chunks, its drafter's round with it when
/// `mtp_on`: the whole request, its storage and its dearest phase, lending no decoder pool. An arch on the ledger holds it
/// to its closed-form terms at the request's reach (`ledgerTermsAt`): its forwards run on its plans and in its region.
pub fn warmRequestBill(config: *const model_mod.ModelConfig, kv_bits: u64, chunk: u64, mtp_on: bool) u64 {
    const longest = bills_policy.warmLongestPrompt(config, chunk);
    if (bills_ledger.ledgerTermsAt(config, kv_bits, chunk)) |t| return t.at(bills_policy.warmReach(config, chunk));
    // A load's preflight runs before its auto context is pinned: the warm's request is billed as the context it fills.
    var probe = config.*;
    if (bills_policy.manualContext(config) == 0 and config.pinned_context == 0) probe.pinned_context = @intCast(longest + bills_policy.WARM_REPLY_TOKENS);
    return prefillNeededAtChunkUnlent(&probe, longest, bills_policy.WARM_REPLY_TOKENS, kv_bits, chunk, .{ .mtp_on = mtp_on });
}

/// Free memory a load demands: its billed weights, then the larger of the warmup transient and
/// the requested context's admission bill (the warmup ends before any request allocates).
pub fn loadRequirementBytes(config: *const model_mod.ModelConfig, weights_bytes: u64, mtp_on: bool, context_bill: u64) u64 {
    const held = weights_bytes;
    if (config.expert_streaming) return bills_policy.streamedLoadRequirementBytes(held, config.expert_cache_bytes, bills_policy.loadStagingBytes(config, config.expert_fill_peak_bytes, config.expert_workspace_bytes), config.expert_bounce_bytes, warmNeedBytes(config));
    // A load on Sushi Cooler runs its served warm once the load's own transient is gone.
    const warm = if (@import("cooler_side.zig").onEngine(config)) warmNeedBytes(config) else 0;
    return held +| @max(@max(bills_policy.loadWarmupBytes(config, mtp_on), context_bill), warm);
}

test "the effective context is never 0: a request always runs against a concrete window" {
    // `getEffectiveContextLength` returns the manual context when set, else the pinned one when set,
    // else `autoContextFor`, whose two arms bottom out in `safeAutoContext` (at least 1) and a
    // positive checkpoint cap or default.
    try testing.expect(bills_policy.safeAutoContext(0) > 0);
    try testing.expect(bills_policy.autoContextFrom(0, 0, 0) > 0);
    try testing.expect(bills_policy.autoContextFrom(0, 131_072, 0) > 0);
    try testing.expect(bills_policy.autoContextFrom(0, 0, 262_144) > 0);
    try testing.expect(bills_policy.autoContextFrom(0, 131_072, 262_144) > 0);
    const original = launch_state.server_config.max_context_size;
    defer launch_state.server_config.max_context_size = original;
    launch_state.server_config.max_context_size = 0;
    try testing.expectEqual(@as(u32, 4096), getEffectiveContextLength(&model_mod.ModelConfig{ .pinned_context = 4096 }));
}

test "auto-context on a 16 GB profile: activations are a chunk reserve, not a per-token multiplier" {
    const t = std.testing;
    // Qwen3.8-27B on a 16 GB Mac: ~10.6 GB reachable Metal working set, an
    // 8.6 GB iQ-MLX pack resident, --kv-quant 4, and the small prefill chunk
    // the machine can actually afford.
    const ceiling: u64 = 10_600 * 1000 * 1000;
    const weights: u64 = 8_600 * 1000 * 1000;
    const dense_kv: u64 = 16 * 4 * 256 * 2 * 2;
    const per_tok = bills_policy.kvBytesPerTokenAtBits(dense_kv, 4);

    var cfg = model_mod.ModelConfig{ .model_type = "not_a_served_arch" };
    cfg.num_attention_heads = 24;
    cfg.num_key_value_heads = 4;
    cfg.head_dim = 256;
    cfg.hidden_size = 5120;
    cfg.intermediate_size = 17408;
    cfg.intermediate_size_declared = true;
    // The real checkpoint's hybrid geometry: 64 layers, every 4th full
    // attention, 48 GatedDeltaNet layers whose chunk-wide q/k/v streams are
    // two thirds of this model's measured prefill transient.
    cfg.num_hidden_layers = 64;
    cfg.full_attention_interval = 4;
    cfg.linear_num_key_heads = 16;
    cfg.linear_num_value_heads = 48;

    const reserve = prefillTransientReserve(&cfg, 4, 512);
    const got = bills_policy.safeContextForBudget(ceiling, weights, reserve, per_tok, 262144);

    // The pre-fix formula billed 8 x max(hidden, ffn) x 2 = 272 KB PER TOKEN on
    // top of a 64 KB/token dense KV — 344 KB/token, which caps this machine at
    // under 4k tokens no matter what the weights cost.
    const old_per_tok: u64 = dense_kv + 8 * 17408 * 2;
    const old = bills_policy.safeContextForBudget(ceiling, weights, 0, old_per_tok, 262144);
    try t.expect(old < 4096);

    // Corrected, the same machine holds a real working context. The band is
    // what the RESERVE is worth, and the reserve is measured: this checkpoint
    // peaks 1.06 GB above steady state at chunk 512 (M4 Max, 2026-08-14), so
    // a sizer that reported the ~51k tokens the first cut of this fix did was
    // spending memory the prefill needs. Halve the chunk and it comes back.
    try t.expect(got > 15_000);
    try t.expect(got < 40_000);

    // The reserve is a CONSTANT of the chunk, so halving the chunk buys context
    // back rather than being invisible.
    const narrow = bills_policy.safeContextForBudget(ceiling, weights, prefillTransientReserve(&cfg, 4, 256), per_tok, 262144);
    try t.expect(narrow > got);
}

test "auto-context never sizes past the ceiling as weights grow" {
    const t = std.testing;
    const ceiling: u64 = 10_600 * 1000 * 1000;
    const dense_kv: u64 = 16 * 4 * 256 * 2 * 2;
    const per_tok = bills_policy.kvBytesPerTokenAtBits(dense_kv, 4);
    var cfg = model_mod.ModelConfig{};
    cfg.num_attention_heads = 24;
    cfg.num_key_value_heads = 4;
    cfg.head_dim = 256;
    cfg.hidden_size = 5120;
    cfg.intermediate_size = 17408;
    cfg.intermediate_size_declared = true;
    const reserve = prefillTransientReserve(&cfg, 4, 512);

    // Under-billing here ends in an uncatchable Metal OOM, not a 400: at every
    // weight size the reported context plus what is already spoken for has to
    // stay inside the ceiling, and the reported figure must fall as the pack
    // grows rather than staying pinned to the checkpoint's max.
    var prev: u32 = std.math.maxInt(u32);
    var weights: u64 = 2_000 * 1000 * 1000;
    while (weights < ceiling) : (weights += 1_000 * 1000 * 1000) {
        const ctx = bills_policy.safeContextForBudget(ceiling, weights, reserve, per_tok, 262144);
        try t.expect(weights + reserve + @as(u64, ctx) * per_tok <= ceiling or ctx == 1024);
        try t.expect(ctx <= prev);
        prev = ctx;
    }
    // Squeezed to nothing it floors rather than reporting a context that cannot exist.
    try t.expectEqual(@as(u32, 1024), bills_policy.safeContextForBudget(ceiling, ceiling, reserve, per_tok, 262144));
}

test "prefillMemoryNeeded: a prompt shorter than the chunk bills the prompt-width forward, not the chunk cap" {
    // Live 2026-07-14: with 111 GB of weights resident (~4 GB headroom),
    // a 31-TOKEN prompt was rejected "needs ~6246MB" — the MLP envelope was
    // billed at the hd-128 8192 chunk cap while the actual prefill runs ONE
    // 31-token forward (~25 MB). A forward is never wider than the prompt:
    // the envelope must use min(chunk, seq). Guard-tracks-reality rule.
    const small = prefillMemoryNeeded(31, 64, 8, 327680, 128, 128, 4096, 13312, 8, 31, 31, 0, 0, .{});
    const capped = prefillMemoryNeeded(31, 64, 8, 327680, 128, 128, 4096, 13312, 8, 8192, 31, 0, 0, .{});
    try std.testing.expectEqual(small, capped);
    // Sanity: the clamped estimate for the live 31-token case sits far below
    // the ~4 GB that was actually available. It is not zero — every prefill
    // pays PREFILL_RUNTIME_FLOOR_BYTES — but a tiny prompt pays little else,
    // and the dequant-weight term never fires this far under the route's
    // minimum forward width.
    try std.testing.expect(capped < 1024 * 1024 * 1024);
}

test "resolvePrefillChunk: a squeezed box steps the chunk down; a roomy one keeps it" {
    // The reserve at the widest chunk must never claim more than a quarter of
    // what is left after the weights. Numbers are the measured 16 GB profile: Metal's working
    // set ~11.9 GiB, Mistral-7B-4bit 3.80 GiB resident. The hot-cache budget is no longer an
    // input; the former `2 * GiB` argument is the pinned-context KV bar and is 0 under auto-context.
    const t = std.testing;
    const GiB: u64 = 1024 * 1024 * 1024;
    var mistral = model_mod.ModelConfig{};
    mistral.num_hidden_layers = 32;
    mistral.num_attention_heads = 32;
    mistral.num_key_value_heads = 8;
    mistral.head_dim = 128;
    mistral.hidden_size = 4096;
    mistral.intermediate_size = 14336;
    mistral.intermediate_size_declared = true;
    mistral.quant_bits = 4;
    mistral.max_position_embeddings = 32768;

    const ceiling_16: u64 = 11_918_000_000;
    const weights: u64 = 4_080_000_000;
    const narrowed = resolvePrefillChunk(&mistral, 16, ceiling_16, weights, 0, 0);
    try t.expect(narrowed < 8192);
    try t.expect(narrowed >= 512);
    // It is the WIDEST rung that fits, not simply the floor.
    try t.expect(prefillTransientReserve(&mistral, 16, narrowed) <=
        (ceiling_16 - weights) / 4);
    for (bills_policy.PREFILL_CHUNK_LADDER) |c| {
        if (c <= narrowed) break;
        try t.expect(prefillTransientReserve(&mistral, 16, c) > (ceiling_16 - weights) / 4);
    }

    // Same model, a machine with room: nothing narrows.
    try t.expectEqual(@as(u32, 8192), resolvePrefillChunk(&mistral, 16, 95 * GiB, weights, 0, 0));

    // A model that barely fits gets the narrowest rung rather than a wide one
    // it cannot pay for — and never 0, which would read as "not pinned".
    try t.expectEqual(@as(u32, 512), resolvePrefillChunk(&mistral, 16, weights + 64 * 1024 * 1024, weights, 0, 0));

    // Every rung is a real ladder entry, descending, floored at generate's own
    // minimum — a chunk generate would refuse is a chunk the bill cannot model.
    var prev: u32 = std.math.maxInt(u32);
    for (bills_policy.PREFILL_CHUNK_LADDER) |c| {
        try t.expect(c < prev);
        try t.expect(c >= prefill_plan.PREFILL_CHUNK_FLOOR);
        prev = c;
    }
}

test "resolvePrefillChunk: the sizer and the guard bill the chunk that was pinned" {
    // The whole point of pinning: `prefillTransientReserve` (sizer) and
    // `prefillMemoryNeeded` (guard) must move together with the resolved width.
    // A narrower pin has to produce a SMALLER bill for the same prompt, or the
    // step-down bought nothing; and generate must resolve to the same width or
    // the forward runs wider than the bill and the Metal OOM is uncatchable.
    const t = std.testing;
    var cfg = model_mod.ModelConfig{};
    cfg.num_hidden_layers = 32;
    cfg.num_attention_heads = 32;
    cfg.num_key_value_heads = 8;
    cfg.head_dim = 128;
    cfg.hidden_size = 4096;
    cfg.intermediate_size = 14336;
    cfg.intermediate_size_declared = true;

    const wide = prefillTransientReserve(&cfg, 16, 8192);
    const narrow = prefillTransientReserve(&cfg, 16, 512);
    try t.expect(narrow * 2 < wide);

    cfg.pinned_prefill_chunk = 512;
    try t.expectEqual(@as(usize, 512), prefill_plan.effectivePrefillChunk(
        cfg.prefillScoreHeadDim(),
        cfg.num_attention_heads,
        40_000,
        cfg.has_sliding_window,
        cfg.isMoe(),
        cfg.longCtxGated(),
        cfg.pinned_prefill_chunk,
        bills_ledger.chunkBoundsOf(&cfg).max,
        bills_ledger.chunkBoundsOf(&cfg).max_given,
    ));
    // Unpinned keeps the model's max — a model the sizer never ran on must
    // not silently get a narrower forward than the guard bills.
    const unpinned_prefill_chunk: usize = 0;
    try t.expectEqual(@as(usize, 8192), prefill_plan.effectivePrefillChunk(
        cfg.prefillScoreHeadDim(),
        cfg.num_attention_heads,
        40_000,
        cfg.has_sliding_window,
        cfg.isMoe(),
        cfg.longCtxGated(),
        unpinned_prefill_chunk,
        bills_ledger.chunkBoundsOf(&cfg).max,
        bills_ledger.chunkBoundsOf(&cfg).max_given,
    ));
    // A given max caps the width; the load-time pin still narrows it further.
    const launch_was = settings_resolve.launch;
    defer settings_resolve.launch = launch_was;
    settings_resolve.launch = .{ .prefill_chunk_max = 2048 };
    try t.expectEqual(@as(usize, 2048), prefill_plan.effectivePrefillChunk(
        cfg.prefillScoreHeadDim(),
        cfg.num_attention_heads,
        40_000,
        cfg.has_sliding_window,
        cfg.isMoe(),
        cfg.longCtxGated(),
        unpinned_prefill_chunk,
        bills_ledger.chunkBoundsOf(&cfg).max,
        bills_ledger.chunkBoundsOf(&cfg).max_given,
    ));
    try t.expectEqual(@as(usize, 512), prefill_plan.effectivePrefillChunk(
        cfg.prefillScoreHeadDim(),
        cfg.num_attention_heads,
        40_000,
        cfg.has_sliding_window,
        cfg.isMoe(),
        cfg.longCtxGated(),
        cfg.pinned_prefill_chunk,
        bills_ledger.chunkBoundsOf(&cfg).max,
        bills_ledger.chunkBoundsOf(&cfg).max_given,
    ));
}

test "prefillStreamBytesPerToken: keyed on the arch's own geometry, zero for plain attention" {
    const t = std.testing;
    // 64 layers, every 4th full — 48 GatedDeltaNet layers, each
    // holding a chunk-wide q/k/v stream (2 x 16 x 128 key + 48 x 128 value).
    var q27 = model_mod.ModelConfig{ .model_type = "not_a_served_arch" };
    q27.num_hidden_layers = 64;
    q27.full_attention_interval = 4;
    q27.linear_num_key_heads = 16;
    q27.linear_num_value_heads = 48;
    try t.expectEqual(@as(u64, 5 * (2 * 16 * 128 + 48 * 128) * 2), prefillStreamBytesPerToken(&q27));

    var q4 = model_mod.ModelConfig{ .model_type = "not_a_served_arch" };
    q4.num_hidden_layers = 32;
    q4.full_attention_interval = 4;
    q4.linear_num_key_heads = 16;
    q4.linear_num_value_heads = 32;
    try t.expectEqual(@as(u64, 5 * (2 * 16 * 128 + 32 * 128) * 2), prefillStreamBytesPerToken(&q4));

    // No linear layers, but a MoE prefill gathers a top_k-fold
    // copy of the hidden stream beside the expert rows, for the 4 layers the
    // MoE eval cadence lets coexist.
    var g4 = model_mod.ModelConfig{ .model_type = "not_a_served_arch" };
    g4.num_hidden_layers = 30;
    g4.hidden_size = 2816;
    g4.num_experts = 128;
    g4.num_experts_per_tok = 8;
    g4.moe_intermediate_size = 704;
    try t.expectEqual(@as(u64, 4 * 8 * 2 * (2816 + 704) * 2), prefillStreamBytesPerToken(&g4));

    // A plain attention arch declares neither and is
    // billed exactly what it was billed before this term existed.
    var dense = model_mod.ModelConfig{ .model_type = "not_a_served_arch" };
    dense.num_hidden_layers = 52;
    dense.hidden_size = 6656;
    try t.expectEqual(@as(u64, 0), prefillStreamBytesPerToken(&dense));

    // Non-attention layers without linear head geometry are NOT
    // linear-attention layers: the term must not invent a stream for them.
    var conv = model_mod.ModelConfig{ .model_type = "not_a_served_arch" };
    conv.num_hidden_layers = 30;
    conv.full_attention_interval = 4;
    conv.hidden_size = 2048;
    try t.expectEqual(@as(u64, 0), prefillStreamBytesPerToken(&conv));
}

test "resolvePrefillChunk: the 16 GB tier gets a working context instead of the 1024 floor" {
    // The reported bug, end to end. Mistral-7B-4bit on a 16 GB Mac: ~11.9 GiB
    // Metal working set, 3.80 GiB of weights (measured), the hot prefix cache
    // at its 2 GB default. At the launch chunk the transient reserve alone is
    // larger than what is left, so the sizer floored the advertised context at
    // 1024 and the guard 400'd a 10,348-token prompt for "needing" 9.18 GiB —
    // a prompt whose peak measures 2.391 GiB (M4 Max, one request per boot).
    const t = std.testing;
    const GiB: u64 = 1024 * 1024 * 1024;
    const ceiling: u64 = 11_918_000_000;
    const weights: u64 = 4_080_000_000;
    var cfg = model_mod.ModelConfig{};
    cfg.num_hidden_layers = 32;
    cfg.num_attention_heads = 32;
    cfg.num_key_value_heads = 8;
    cfg.head_dim = 128;
    cfg.hidden_size = 4096;
    cfg.intermediate_size = 14336;
    cfg.intermediate_size_declared = true;
    cfg.quant_bits = 4;
    cfg.max_position_embeddings = 32768;
    const per_tok = bills_policy.kvBytesPerTokenAtBits(cfg.kvBytesPerToken(), 16);

    const launch = bills_policy.safeContextForBudget(ceiling, weights, 2 * GiB +| prefillTransientReserve(&cfg, 16, 8192), per_tok, 32768);
    try t.expectEqual(@as(u32, 1024), launch); // the floor: nothing fits

    // The hot-cache budget is no longer an input; auto-context means the pinned-context bar is 0.
    const chunk = resolvePrefillChunk(&cfg, 16, ceiling, weights, 0, 0);
    const sized = bills_policy.safeContextForBudget(ceiling, weights, 2 * GiB +| prefillTransientReserve(&cfg, 16, chunk), per_tok, 32768);
    try t.expect(sized > 12_000);

    // And the guard now admits a real agent prompt at that context, billed
    // against the same chunk. 8.10 GiB is what a 16 GB Mac has free with only
    // the weights resident.
    const needed = prefillMemoryNeeded(
        10_348,
        cfg.num_attention_heads,
        cfg.num_key_value_heads,
        cfg.kvBytesPerToken(),
        cfg.head_dim,
        cfg.prefillScoreHeadDim(),
        cfg.hidden_size,
        prefillFfnWidth(&cfg),
        16,
        chunk,
        cfg.prefillAttnKeys(10_348),
        prefillStreamBytesPerToken(&cfg),
        prefillDequantWeightBytes(&cfg),
        .{},
    );
    try t.expect(needed < ceiling - weights);
    // Still comfortably above the measured 2.391 GiB peak — narrowing the chunk
    // must not turn a conservative bill into an optimistic one.
    try t.expect(needed > 2_391_000_000);
}

test "prefillFfnWidth: a declared MoE width beats the struct default, which is only a fallback" {
    const t = std.testing;
    // DSV4's config ships NO intermediate_size at all, so the struct default
    // (15360) was billed as though declared. The width the config DOES state is
    // top_k(6) x moe_intermediate(2048) — a chunk gathers that many expert rows
    // per token, so billing the bare 2048 would UNDER-bill 3x, and under-
    // billing ends in an uncatchable Metal OOM rather than a 400.
    var moe = model_mod.ModelConfig{};
    moe.intermediate_size = 15360; // struct default, never seen in the JSON
    moe.intermediate_size_declared = false;
    moe.moe_intermediate_size = 2048;
    moe.num_experts_per_tok = 6;
    moe.shared_expert_intermediate_size = 0;
    try t.expectEqual(@as(u64, 12288), prefillFfnWidth(&moe));

    // The shared expert runs on every token too, so it adds rather than maxes.
    var shared = moe;
    shared.shared_expert_intermediate_size = 1024;
    try t.expectEqual(@as(u64, 13312), prefillFfnWidth(&shared));

    // A dense checkpoint is unaffected: no MoE width, declared ffn wins.
    var dense = model_mod.ModelConfig{};
    dense.intermediate_size = 13312;
    dense.intermediate_size_declared = true;
    dense.moe_intermediate_size = 0;
    dense.num_experts_per_tok = 0;
    try t.expectEqual(@as(u64, 13312), prefillFfnWidth(&dense));

    // A checkpoint that DECLARES a dense ffn keeps the conservative @max — a
    // hybrid with dense layers really does run the wider one.
    var declared = moe;
    declared.intermediate_size_declared = true;
    try t.expectEqual(@as(u64, 15360), prefillFfnWidth(&declared));

    // Declares nothing: the struct default is all we have, so it still wins.
    var bare = model_mod.ModelConfig{};
    bare.intermediate_size = 15360;
    bare.intermediate_size_declared = false;
    bare.moe_intermediate_size = 0;
    bare.shared_expert_intermediate_size = 0;
    try t.expectEqual(@as(u64, 15360), prefillFfnWidth(&bare));
}

test "bill: a decode step's dense KV rebuild prices every key up to its cap, past 2,047 keys too" {
    const kv_heads: u64 = 8;
    const hdim: u64 = 128;
    const at = struct {
        fn decode(keys: u64) u64 {
            return requestPhases(1, 8, kv_heads, kv_heads * hdim * 4, hdim, hdim, 1024, 1024, 8, 1, 1, 0, 0, .{ .uplift_16ths = 16, .decode_keys = keys }, .{}).decode;
        }
    };
    const none = at.decode(0);
    for ([_]u64{ 1, 2047, 2048, 3000, DECODE_REBUILD_KEYS_MAX, 1 << 20 }) |keys| {
        try testing.expectEqual(2 * @as(u64, @min(keys, DECODE_REBUILD_KEYS_MAX)) * kv_heads * hdim * 2, at.decode(keys) - none);
    }
}

test "getEffectiveContextLength returns the PINNED value, not a fresh memory reading" {
    const original = launch_state.server_config.max_context_size;
    defer launch_state.server_config.max_context_size = original;
    launch_state.server_config.max_context_size = 0; // auto

    var config = model_mod.ModelConfig{};
    config.max_position_embeddings = 131072;
    config.num_attention_heads = 8;
    config.num_hidden_layers = 42;
    config.num_key_value_heads = 2;
    config.head_dim = 256;

    // Once pinned, the advertised context must NOT move — clients budget
    // against it, and a fresh memory reading drifts with system load.
    config.pinned_context = 12345;
    try testing.expectEqual(@as(u32, 12345), getEffectiveContextLength(&config));
    try testing.expectEqual(@as(u32, 12345), getEffectiveContextLength(&config));

    // ...but an explicit --ctx-size still wins.
    launch_state.server_config.max_context_size = 4096;
    try testing.expectEqual(@as(u32, 4096), getEffectiveContextLength(&config));
}

test "getEffectiveContextLength uses ctx_size override" {
    const original = launch_state.server_config.max_context_size;
    defer launch_state.server_config.max_context_size = original;

    launch_state.server_config.max_context_size = 4096;
    var config = model_mod.ModelConfig{};
    config.max_position_embeddings = 32768;
    try testing.expectEqual(@as(u32, 4096), getEffectiveContextLength(&config));
}

test "a takeover's warm credit is the capacity it writes in place, up to the reservation, and a share's is none" {
    const t = std.testing;
    // The taken buffers hold the last turn's reservation past the rows this prompt shares: none of it is asked again.
    const taken = WarmPrefix{ .matched_tokens = 2_985, .capacity_tokens = 3_840, .will_donate = true };
    try t.expectEqual(@as(u64, 3_840), taken.creditedRows(4_096));
    // A reservation inside the buffers is the whole credit.
    try t.expectEqual(@as(u64, 3_500), taken.creditedRows(3_500));
    const shared = WarmPrefix{ .matched_tokens = 2_985, .capacity_tokens = 3_840, .will_donate = false };
    try t.expectEqual(@as(u64, 0), shared.creditedRows(4_096));
    const cold = WarmPrefix{ .matched_tokens = 0, .capacity_tokens = 3_840, .will_donate = true };
    try t.expectEqual(@as(u64, 0), cold.creditedRows(4_096));
}

test "max_kv_tokens is a token pool, never a bill: the same request holds the same bytes at any cap" {
    var cfg = model_mod.ModelConfig{
        .model_type = "not_a_served_arch",
        .num_hidden_layers = 4,
        .hidden_size = 512,
        .num_attention_heads = 8,
        .num_key_value_heads = 2,
        .head_dim = 64,
        .num_experts = 8,
        .num_experts_per_tok = 2,
        .moe_intermediate_size = 256,
        .intermediate_size = 1024,
        .vocab_size = 1000,
    };
    const off = requestHeldBytes(&cfg, 1000, 100, 8, 512, .{});
    try testing.expect(off > 0);
    for ([_]u64{ 1, 4096, 1 << 20 }) |cap| {
        cfg.max_kv_tokens = cap;
        try testing.expectEqual(off, requestHeldBytes(&cfg, 1000, 100, 8, 512, .{}));
    }
}

test "BILL_MARGIN_BYTES stays unified with bills_machine.DEFAULT_BILL_MARGIN_BYTES and pooledCacheBytes covers pool size classes" {
    try testing.expectEqual(bills_machine.DEFAULT_BILL_MARGIN_BYTES, BILL_MARGIN_BYTES);

    var cooler_cfg = model_mod.ModelConfig{ .model_type = "hy_v4_flash" };
    cooler_side.forTest(&cooler_cfg, true);
    var mlx_cfg = model_mod.ModelConfig{ .model_type = "qwen3_moe" };
    cooler_side.forTest(&mlx_cfg, false);

    try testing.expectEqual(@as(u64, 0), pooledCacheBytes(&cooler_cfg, 0));
    try testing.expectEqual(@as(u64, 0), pooledCacheBytes(&mlx_cfg, 0));

    // Sub-256 KiB Cooler buffers must never under-bill their actual 16 KiB-paged pool size class, while
    // large/multi-buffer totals retain their +1/16 headroom and MLX bills remain exact.
    const samples = [_]u64{
        1,
        1024,
        15_419,
        15_420,
        16_383,
        16_384,
        16_385,
        66_560,
        131_072,
        131_073,
        262_143,
        262_144,
        262_145,
        1 << 20,
        32 << 20,
    };
    var prev: u64 = 0;
    for (samples) |bytes| {
        const billed = pooledCacheBytes(&cooler_cfg, bytes);
        const class_bytes: u64 = pool_class.poolBytes(@intCast(bytes));
        try testing.expect(billed >= class_bytes);
        try testing.expect(billed >= bytes +| bytes / 16);
        try testing.expect(billed >= prev);
        prev = billed;
        try testing.expectEqual(bytes, pooledCacheBytes(&mlx_cfg, bytes));
    }
    try testing.expectEqual(@as(u64, 16_384), pooledCacheBytes(&cooler_cfg, 1));
    try testing.expectEqual(@as(u64, 81_920), pooledCacheBytes(&cooler_cfg, 66_560));
    try testing.expectEqual(@as(u64, (32 << 20) + ((32 << 20) / 16)), pooledCacheBytes(&cooler_cfg, 32 << 20));
    try testing.expectEqual(std.math.maxInt(u64), pooledCacheBytes(&cooler_cfg, std.math.maxInt(u64)));
}
