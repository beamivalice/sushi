//! Flash-Next's own terms of the bill: the MTP head's KV, ring and state, the thought-point checkpoint, and
//! closed-form static-ledger request terms (`ledgerTerms`).
const std = @import("std");
const qwen4_forward = @import("qwen4_forward.zig");
const model_mod = @import("../model.zig");
const bills = @import("../bills.zig");
const trunk_mod = @import("../trunk.zig");
const qwen4_exp = @import("qwen4_exp.zig");
const qwen4_qsa_attn = @import("qwen4_qsa_attn.zig");
const qwen4_qsa_gather = @import("qwen4_qsa_gather.zig");
const qwen4_gdn = @import("qwen4_gdn.zig");
const ledger = @import("../ledger.zig");
const kv_cache = @import("../kv_cache.zig");
const round_cost = @import("../round_cost.zig");
const prefill_plan = @import("../prefill_plan.zig");
const pool_class = @import("../tensor/pool_class.zig");

// Hooks: bills.zig reaches these through the arch's `bill` declaration; a hook returns null where it has no say.

/// The mapped n-gram table's GPU bytes, billed as taken whichever model asks.
/// A Qwen request commits its whole cache at admission (`bills.cacheCommitBytes`), as GLM's does: admission counts
/// what it is still to grow beside the requests it admits after it.
pub fn commitBytes(config: *const model_mod.ModelConfig, prompt_len: usize, max_tokens: u32, kv_bits: u64, chunk: u64, mtp_on: bool) ?u64 {
    return bills.cacheCommitBytes(config, prompt_len, max_tokens, kv_bits, chunk, mtp_on);
}

/// The recurrent state sets a speculative round keeps past its new state from the verify to the rollback, at its
/// dearest verify width: a fold verify's per-row states (`qwen4_gdn.gdnVerifyFoldFor`), else the replay's pre-state.
/// A round of joined rows also holds each row's state in the group's merged state and that state's successor.
pub fn roundCaptureStates(config: *const model_mod.ModelConfig) ?u64 {
    var solo: u64 = 1;
    var rows: c_int = 2;
    while (rows <= 1 + @as(c_int, @intCast(@import("../mtp.zig").MAX_DEPTH))) : (rows += 1) {
        if (qwen4_gdn.gdnVerifyFoldFor(rows)) solo = @max(solo, @as(u64, @intCast(rows)));
    }
    const joins = @import("../cooler_side.zig").onEngine(config) and @import("qwen4_config.zig").supportsBatchedRows(config);
    return solo + (if (joins) joined_round_states else 0);
}

/// The states a round of joined rows holds a row past a solo round's (`qwen4_forward.forwardMoeBatchedRows` keeps the
/// group's merged state and its captures beside the rows'): two, measured at depths 1 and 6 by the contract cell
/// `a served request, plain or speculative, solo or joined...`.
pub const joined_round_states: u64 = 2;

/// Request terms on the static ledger for Flash-Next (`bills.ledgerArch`).
pub fn ledgerTerms(config: *const model_mod.ModelConfig, kv_bits: u64, chunk: u64) ?ledger.RequestTerms {
    const attn_layers: u64 = config.attnCacheLayerCount();
    const linear_layers: u64 = @as(u64, config.num_hidden_layers) -| attn_layers;
    const trunk_kv = bills.kvBytesPerTokenAtBits(config.kvBytesPerToken(), kv_bits);
    const has_qsa = config.indexer_budget > 0 and config.indexer_head_dim > 0;
    // `qwen4_store.ensureQsaLayerFixed` allocates primary + alt QSA pooled banks and raw key rings per layer.
    const trunk_qsa = 2 *| config.qsaHistoryBytesPerToken() +| config.qsaScoreBankBytesPerToken();
    const has_mtp = bills.mtpHeadDefaultOn(config);
    const head_bits: u64 = if (has_mtp and qwen4_forward.mtpHeadKvQuantEnabled()) kv_bits else 16;
    const head_kv = if (has_mtp and attn_layers > 0) bills.kvBytesPerTokenAtBits(config.kvBytesPerToken() / attn_layers, head_bits) else 0;
    const head_qsa = if (has_mtp and attn_layers > 0) trunk_qsa / attn_layers else 0;

    const raw_rate = trunk_kv +| trunk_qsa +| head_kv +| head_qsa;
    const rate = @max(raw_rate +| (std.math.divCeil(u64, raw_rate, pool_class.steps) catch unreachable), 1);

    const kv_floor = kv_cache.KVCache.chunk_step *| (trunk_kv +| head_kv);
    const has_score = config.qsaScoreBankBytesPerToken() > 0;
    const qsa_blk_row = if (has_qsa) 2 *| config.qsaPooledRowBytes() +| (if (has_score) @as(u64, config.indexer_head_dim) * 4 else 0) else 0;
    const qsa_layers = attn_layers + @as(u64, if (has_mtp) 1 else 0);
    const qsa_floor = kv_cache.KVCache.chunk_step *| qsa_layers *| qsa_blk_row;
    const qsa_rings = 2 *| (config.qsaRingBytes() +| (if (has_mtp) headQsaRing(config) orelse 0 else 0));

    const dk: u64 = config.linear_key_head_dim;
    const dv: u64 = config.linear_value_head_dim;
    const hk: u64 = config.linear_num_key_heads;
    const hv: u64 = config.linear_num_value_heads;
    const kernel: u64 = @max(config.linear_conv_kernel_dim, 1);
    const conv_dim: u64 = dk * hk * 2 + dv * hv;
    const conv_bytes: u64 = (kernel - 1) * conv_dim * 2;
    const state_bytes: u64 = hv * dv * dk * (if (config.gdn_state_f32) @as(u64, 4) else 2);
    const ssm_pairs: u64 = 2 *| linear_layers *| (conv_bytes +| state_bytes);
    const ple_state_len: u64 = (config.ple_conv_kernel -| 1) *| config.ngram_size;
    const ple_width: u64 = @as(u64, config.hc_count) *| config.hidden_size;
    const ple_bytes: u64 = if (config.ple_layer_idx >= 0) ple_state_len *| ple_width *| 2 else 0;
    const ple_pairs: u64 = 2 *| ple_bytes;
    const max_verify: u64 = @intCast(round_cost.MAX_WIDTH);
    const spec_bytes: u64 = if (!has_mtp) 0 else linear_layers *| (max_verify *| state_bytes +| (kernel - 1 + max_verify) *| conv_dim *| 2 +| 2 *| max_verify *| hv *| 2) +|
        (if (config.ple_layer_idx >= 0) (ple_state_len + max_verify) *| ple_width *| 2 else 0);

    const kv_bufs: u64 = @as(u64, if (kv_bits >= 16) 2 else 6) * attn_layers +
        (if (has_mtp) @as(u64, if (head_bits >= 16) 2 else 6) else 0);
    const qsa_bufs: u64 = if (has_qsa)
        qsa_layers * (4 + @as(u64, if (has_score) 1 else 0))
    else
        0;
    const ssm_bufs: u64 = linear_layers * (4 + @as(u64, if (has_mtp) 4 else 0)) +
        (if (config.ple_layer_idx >= 0) @as(u64, if (has_mtp) 3 else 2) else 0);

    const fixed_raw = kv_floor +| qsa_floor +| qsa_rings +| ssm_pairs +| ple_pairs +| spec_bytes +| max_verify *| raw_rate;
    const fixed = fixed_raw +| (std.math.divCeil(u64, fixed_raw, pool_class.steps) catch unreachable) +|
        (kv_bufs +| qsa_bufs +| ssm_bufs) *| pool_class.page_bytes;

    const per_cp = config.ssmCheckpointBytes();
    const base = bills.launchCheckpointStride(config);
    const widen_cap: usize = if (bills.adaptivePrefillChunkEnabled(config)) bills.checkpointStrideBase(config) else 0;
    const stride: u64 = prefill_plan.effectiveSsmCheckpointStride(base, @max(@as(usize, @intCast(chunk)), widen_cap));
    const disk_on = stride > 0 and bills.diskTierOn(config) and !bills.launch_state.prefix_cache_ram_enabled;
    const copy_cap: u64 = if (disk_on) bills.launch_state.disk_writer_permit_bytes else 0;
    const cp_max: u64 = if (per_cp == 0 or stride == 0) 0 else if (residentCheckpointCap(config)) |cap| cap + 1 else if (bills.launch_state.ssm_checkpoint_max > 0) @as(u64, bills.launch_state.ssm_checkpoint_max) + 1 else 0;
    const points = cp_max *| per_cp +| (if (per_cp > 0 and stride > 0) config.qsaRingBytes() else 0);

    return .{
        .per_token = rate,
        .fixed = fixed,
        .points = points,
        .copy_cap = copy_cap,
    };
}

pub fn pageCacheClaim() u64 {
    return qwen4_exp.page_cache_claim.load(.acquire);
}

/// The keys one QSA layer rebuilds dense from a quantized cache: what a forward of `fwd` rows cannot gather in place.
pub fn denseRebuildRows(config: *const model_mod.ModelConfig, fwd: u64) ?u64 {
    return qwen4_qsa_attn.qsaDenseRebuildRows(config.indexer_budget, config.indexer_compress_ratio, fwd);
}

/// A prefill width that gathers by block index holds a row-chunked score sheet, never the `[S, kv]` mask.
pub fn gatheredMaskBytes(config: *const model_mod.ModelConfig, fwd: u64, kv: u64) ?u64 {
    if (fwd < trunk_mod.FUSED256_MIN_Q_LEN or !qwen4_qsa_gather.qsaGatherEnabled()) return null;
    if (@import("../cooler_side.zig").onEngine(config))
        return qwen4_qsa_attn.qsaPrefillTransientBytesEngine(config.indexer_n_heads, fwd, kv, config.indexer_compress_ratio, config.indexer_head_dim);
    return qwen4_qsa_attn.qsaPrefillTransientBytes(config.indexer_n_heads, fwd, kv, config.indexer_compress_ratio, config.indexer_head_dim);
}

/// Per-token bytes of the MTP head's own KV at the scheme it was LOADED with, billed once per request when MTP is on.
pub fn headKvPerToken(config: *const model_mod.ModelConfig) ?u64 {
    const n = config.attnCacheLayerCount();
    if (n == 0) return 0;
    return bills.kvBytesPerTokenAtBits(config.kvBytesPerToken() / n, headKvBits(config).?);
}

/// The bits the MTP head's cache stores at (16: dense), which its rows grow on (`bills.cacheStorage`).
pub fn headKvBits(config: *const model_mod.ModelConfig) ?u64 {
    const head_cfg = qwen4_forward.qwen4MtpHeadKvConfig(bills.configuredKvQuantFor(config));
    return if (head_cfg.scheme == .off) 16 else head_cfg.bits;
}

pub fn headQsaRing(config: *const model_mod.ModelConfig) ?u64 {
    const n = config.attnCacheLayerCount();
    if (n == 0) return 0;
    return config.qsaRingBytes() / n;
}

pub fn headStatePerToken(config: *const model_mod.ModelConfig) ?u64 {
    const n = config.attnCacheLayerCount();
    if (n == 0) return 0;
    return bills.statePerTokenBilled(config) / n;
}

/// The checkpoint state a thinking request holds past its prefill's: the restore point behind its thought's closer, taken
/// mid-decode and held to the commit (`generate.ThoughtPoint`).
pub fn thoughtPoint(config: *const model_mod.ModelConfig, warm: bills.WarmPrefix) ?u64 {
    if (!warm.thought or bills.launchCheckpointStride(config) == 0) return 0;
    return config.ssmCheckpointBytes();
}

/// The most checkpoint states a request holds at once when its model runs an SSD tier: the write-through
/// frees each one once its file is written, and a request it cannot serve is thinned to the same number
/// (`scheduler.ssmCheckpointCap`). Null = every checkpoint stays in RAM.
pub fn residentCheckpointCap(config: *const model_mod.ModelConfig) ?u64 {
    if (!bills.diskTierOn(config)) return null;
    return trunk_mod.SSM_RESIDENT_MAX;
}
