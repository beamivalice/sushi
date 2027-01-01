//! Flash-Next's own terms of the bill: the MTP head's KV, ring and state, the thought-point checkpoint, and
//! closed-form static-ledger request terms (`ledgerTerms`).
const std = @import("std");
const qwen4_common = @import("qwen4_common.zig");
const model_mod = @import("../model.zig");
const bills_policy = @import("../billing/policy.zig");
const bills_ledger = @import("../billing/ledger_plan.zig");
const bills_server_state = @import("../runtime_state.zig");
const affine_int8 = @import("../affine_int8_nax.zig");
const fp8_block = @import("../fp8_block.zig");
const fp8_int8 = @import("../fp8_int8_nax.zig");
const prefill_plan = @import("../prefill_plan.zig");
const trunk_mod = @import("../trunk.zig");
const qwen4_fwd = @import("qwen4_forward_call.zig");
const qwen4_qsa_attn = qwen4_fwd;
const qwen4_qsa_gather = qwen4_fwd;
const qwen4_qsa_select = qwen4_fwd;
const qwen4_gdn = qwen4_fwd;
const ledger = @import("../billing/ledger.zig");
const kv_cache = @import("../kv_cache.zig");
const kv_disk_cache = @import("../kv_disk_client.zig");
const pool_class = @import("../tensor/pool_class.zig");
const plan_region = @import("../tensor/plan/plan_region.zig");
const mtp_depth_bounds = @import("../mtp_depth_bounds.zig");
const transient_peak = @import("../transient_peak.zig");
const kv_offload_types = @import("../kv_offload/types.zig");
const slab_layout = @import("qwen4_slab_layout.zig");

// Hooks: bills.zig reaches these through the arch's `bill` declaration; a hook returns null where it has no say.

/// The mapped n-gram table's GPU bytes, billed as taken whichever model asks.
/// A Qwen request commits its whole cache at admission (`bills_policy.cacheCommitBytesAt`), as GLM's does: admission counts
/// what it is still to grow beside the requests it admits after it.
pub fn commitBytes(config: *const model_mod.ModelConfig, prompt_len: usize, max_tokens: u32, kv_bits: u64, chunk: u64, mtp_on: bool, get_ctx: *const fn (*const model_mod.ModelConfig) u32) ?u64 {
    return bills_policy.cacheCommitBytesAt(config, prompt_len, max_tokens, kv_bits, chunk, get_ctx(config), mtp_on);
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
    const joins = @import("qwen4_config.zig").supportsBatchedRows(config);
    return solo + (if (joins) joined_round_states else 0);
}

/// The states a round of joined rows holds a row past a solo round's (`qwen4_forward.forwardMoeBatchedRows` keeps the
/// group's merged state and its captures beside the rows'): two, measured at depths 1 and 6 by the contract cell
/// `a served request, plain or speculative, solo or joined...`.
pub const joined_round_states: u64 = 2;

/// Extra core (QSA full-attention, GDN linear-attention) layer slots added by looped reasoning
/// (`(depth - 1) * core_len`), returning `{0, 0}` when loop is off so stock bills stay bit-exact.
/// Uses explicit `core_start_opt`/`core_end_opt` when given, else `config.loop.core_start..core_end`
/// when stamped by `stampLoopAvailability` / `loadForConfig`, else the architecture default span.
pub fn loopExtraLayerCounts(config: *const model_mod.ModelConfig, core_start_opt: ?u32, core_end_opt: ?u32) struct { attn: u64, linear: u64 } {
    const depth = config.loop.billedDepth();
    if (!config.loop.billedActive() or depth <= 1 or config.num_hidden_layers == 0) return .{ .attn = 0, .linear = 0 };
    const extra_passes: u64 = depth - 1;
    const cs_eff: ?u32 = core_start_opt orelse if (config.loop.core_end > config.loop.core_start) config.loop.core_start else null;
    const ce_eff: ?u32 = core_end_opt orelse if (config.loop.core_end > config.loop.core_start) config.loop.core_end else null;
    if (cs_eff != null and ce_eff != null) {
        const cs: u32 = @min(cs_eff.?, config.num_hidden_layers);
        const ce: u32 = @min(ce_eff.?, config.num_hidden_layers);
        var core_attn: u64 = 0;
        var core_lin: u64 = 0;
        var li: u32 = cs;
        while (li < ce) : (li += 1) {
            if (!config.isLinearLayer(li)) core_attn += 1 else core_lin += 1;
        }
        return .{ .attn = extra_passes *| core_attn, .linear = extra_passes *| core_lin };
    }
    // Default core span: `[12, 28)` (4 QSA + 12 GDN) on 40L `qwen4_moe` (`Looped-Qwen4-35B-A3B`),
    // otherwise `[L/3, 2L/3)` (e.g. `16..32` on 48L Flash-Next = 4 QSA + 12 GDN).
    const is_qwen4_moe_40 = config.num_hidden_layers == 40 and std.mem.eql(u8, config.model_type, "qwen4_moe");
    const cs: u32 = if (is_qwen4_moe_40) 12 else config.num_hidden_layers / 3;
    const ce: u32 = if (is_qwen4_moe_40) 28 else @min(cs + @max(config.num_hidden_layers / 3, 1), config.num_hidden_layers);
    var core_attn: u64 = 0;
    var core_lin: u64 = 0;
    var li: u32 = cs;
    while (li < ce) : (li += 1) {
        if (!config.isLinearLayer(li)) core_attn += 1 else core_lin += 1;
    }
    return .{ .attn = extra_passes *| core_attn, .linear = extra_passes *| core_lin };
}

/// Request terms on the static ledger for Flash-Next (`bills.ledgerArch`).
/// Byte-exact unchanged when `config.loop.active == false` or `depth <= 1`.
pub fn ledgerTerms(config: *const model_mod.ModelConfig, kv_bits: u64, chunk: u64) ?ledger.RequestTerms {
    return ledgerTermsWithCore(config, kv_bits, chunk, null, null);
}

/// Pure `TermsEnv` variant of `ledgerTerms` (zero process global reads for MTP/head-KV-quant/context).
pub fn ledgerTermsEnv(config: *const model_mod.ModelConfig, kv_bits: u64, chunk: u64, tenv: ledger.TermsEnv) ?ledger.RequestTerms {
    return ledgerTermsWithCoreEnv(config, kv_bits, chunk, null, null, tenv);
}

fn kvOffloadEffective(config: *const model_mod.ModelConfig) bool {
    return config.kv_offload_active;
}

/// Overflow-free exact `ceil(num / den)` for `den > 0`.
fn divCeilSat(num: u64, den: u64) u64 {
    std.debug.assert(den > 0);
    if (num == 0) return 0;
    return (num - 1) / den + 1;
}

/// Per-token QSA pooled block-key history bytes for `layers` QSA layers, rounded up so non-divisible
/// `indexer_compress_ratio` never under-bills (bit-exact when `ratio | 2 * indexer_head_dim`).
fn qsaHistoryBytesForLayers(config: *const model_mod.ModelConfig, layers: u64) u64 {
    if (layers == 0 or config.indexer_budget == 0 or config.indexer_head_dim == 0) return 0;
    const ratio = @max(@as(u64, config.indexer_compress_ratio), 1);
    return divCeilSat(layers *| config.qsaPooledRowBytes(), ratio);
}

/// Per-token QSA pooled history + score-bank bytes for `layers` QSA layers, rounded up so non-divisible
/// `indexer_compress_ratio` never under-bills (bit-exact when `ratio | 2 * indexer_head_dim`).
fn qsaStateBytesForLayers(config: *const model_mod.ModelConfig, layers: u64) u64 {
    if (layers == 0 or config.indexer_budget == 0 or config.indexer_head_dim == 0) return 0;
    const has_score = config.qsaScoreBankBytesPerToken() > 0;
    const row_bytes = config.qsaPooledRowBytes() +| (if (has_score) @as(u64, config.indexer_head_dim) *| 4 else 0);
    const ratio = @max(@as(u64, config.indexer_compress_ratio), 1);
    return divCeilSat(layers *| row_bytes, ratio);
}

/// Effective per-token multiplier for packed extra-pass K/V held across all checkpoints when
/// `unlimited_cp` is active (`ssm_checkpoint_max == 0` without a disk cap).
/// Stride checkpoints sit at `stride, 2*stride, ..., m*stride` (`m = floor(reach / stride) <= M`),
/// each packing `[0..cp.pos)` rows (NOT `[0..reach)`), plus at most 2 tail checkpoints (end-of-prompt
/// + decode thought point) at `<= reach`:
///   sum_{j=1..m} j*stride + 2*reach = (m*stride)*(m+1)/2 + 2*reach <= reach * (M + 5) / 2.
/// For `M == 0` (`window < stride`), only the 2 tail checkpoints can exist -> `2`.
fn unlimitedLoopCpKvCap(config: *const model_mod.ModelConfig, stride: u64, tenv: ?ledger.TermsEnv) u64 {
    std.debug.assert(stride > 0);
    const grid_cps = effectiveLoopCheckpointTokens(config, tenv) / stride;
    if (grid_cps == 0) return 2;
    return divCeilSat(grid_cps +| 5, 2);
}

pub fn ledgerTermsWithCore(config: *const model_mod.ModelConfig, kv_bits: u64, chunk: u64, core_start: ?u32, core_end: ?u32) ?ledger.RequestTerms {
    return ledgerTermsWithCoreEnv(config, kv_bits, chunk, core_start, core_end, null);
}

fn ledgerTermsWithCoreEnv(config: *const model_mod.ModelConfig, kv_bits: u64, chunk: u64, core_start: ?u32, core_end: ?u32, tenv: ?ledger.TermsEnv) ?ledger.RequestTerms {
    if (kvOffloadEffective(config) and pageGeometryFor(config, slabBits(kv_bits)).offloaded_layers > 0) return ledgerTermsOffloadedEnv(config, kv_bits, chunk, core_start, core_end, tenv);
    const base_attn_layers: u64 = config.attnCacheLayerCount();
    const base_linear_layers: u64 = @as(u64, config.num_hidden_layers) -| base_attn_layers;
    const loop_extra = loopExtraLayerCounts(config, core_start, core_end);
    const attn_layers: u64 = base_attn_layers +| loop_extra.attn;
    const linear_layers: u64 = base_linear_layers +| loop_extra.linear;

    const base_trunk_kv = bills_policy.kvBytesPerTokenAtBits(config.kvBytesPerToken(), kv_bits);
    const extra_trunk_kv: u64 = if (loop_extra.attn > 0 and base_attn_layers > 0)
        bills_policy.kvBytesPerTokenAtBits((config.kvBytesPerToken() / base_attn_layers) *| loop_extra.attn, kv_bits)
    else
        0;
    const trunk_kv = base_trunk_kv +| extra_trunk_kv;

    const has_qsa = config.indexer_budget > 0 and config.indexer_head_dim > 0;
    // `qwen4_store.ensureQsaLayerFixed` allocates one sole `qsa_pooled_buf` per layer (no `qsa_pooled_alt`)
    // plus primary and alt raw key rings (`qsa_key_buf` + `qsa_key_alt`).
    const base_trunk_qsa = qsaStateBytesForLayers(config, base_attn_layers);
    const extra_trunk_qsa: u64 = if (loop_extra.attn > 0 and base_attn_layers > 0)
        qsaStateBytesForLayers(config, loop_extra.attn)
    else
        0;
    const trunk_qsa = base_trunk_qsa +| extra_trunk_qsa;

    const has_mtp = if (tenv) |e|
        bills_policy.mtpHeadDefaultOnEnv(config, .{ .mtp_flag = e.mtp_flag })
    else
        bills_policy.mtpHeadDefaultOn(config);
    const head_kv_quant = if (tenv) |e| e.mtp_head_kv_quant else qwen4_common.mtpHeadKvQuantEnabled();
    const head_bits: u64 = if (has_mtp and head_kv_quant) kv_bits else 16;
    const head_kv = if (has_mtp and base_attn_layers > 0) bills_policy.kvBytesPerTokenAtBits(config.kvBytesPerToken() / base_attn_layers, head_bits) else 0;
    const head_qsa = if (has_mtp and base_attn_layers > 0) qsaStateBytesForLayers(config, 1) else 0;

    const dk: u64 = config.linear_key_head_dim;
    const dv: u64 = config.linear_value_head_dim;
    const hk: u64 = config.linear_num_key_heads;
    const hv: u64 = config.linear_num_value_heads;
    const kernel: u64 = @max(config.linear_conv_kernel_dim, 1);
    const conv_dim: u64 = dk *| hk *| 2 +| dv *| hv;
    const conv_bytes: u64 = (kernel - 1) *| conv_dim *| 2;
    const state_bytes: u64 = hv *| dv *| dk *| (if (config.gdn_state_f32) @as(u64, 4) else 2);

    const per_cp = config.ssmCheckpointBytes() +| config.pleCheckpointBytes() +| loop_extra.linear *| (conv_bytes +| state_bytes);
    const base = bills_policy.launchCheckpointStride(config);
    const stride: u64 = bills_ledger.walkStride(config, base, chunk);
    const disk_on = stride > 0 and bills_policy.ssdFirstActive(config, bills_policy.diskTierOn(config), bills_policy.ramTierOn(config));
    const copy_cap: u64 = if (!disk_on) 0 else if (tenv) |e| e.disk_writer_permit_bytes orelse bills_server_state.shared().disk_writer_permit_bytes else bills_server_state.shared().disk_writer_permit_bytes;
    // With a disk tier, `ssmCheckpointCap` caps prefill retention to `SSM_RESIDENT_MAX - 1`, so peak simultaneous
    // checkpoints (pre-thin or with 1 thought point during decode) is `SSM_RESIDENT_MAX`, never `SSM_RESIDENT_MAX + 1`.
    // Without a disk tier, `ssm_checkpoint_max == 0` means unlimited in the engine (`thinHeldCheckpoints` never drops),
    // so a request at `reach` tokens holds up to `reach / stride + 2` checkpoints (stride captures + end-of-prompt +
    // thought point): bill `divCeil(per_cp, stride)` per token plus 2 fixed checkpoints in `points`.
    const unlimited_cp = per_cp > 0 and stride > 0 and residentCheckpointCap(config) == null and bills_server_state.shared().ssm_checkpoint_max == 0;
    const cp_max: u64 = if (per_cp == 0 or stride == 0)
        0
    else if (residentCheckpointCap(config)) |cap|
        cap
    else if (bills_server_state.shared().ssm_checkpoint_max > 0)
        @as(u64, bills_server_state.shared().ssm_checkpoint_max) +| 1
    else
        2;
    const unlimited_stride: u64 = if (unlimited_cp)
        @min(stride, @max(@as(u64, base), @as(u64, @import("../prefix_policy.zig").unlimited_cp_stride_floor)))
    else
        stride;
    const unlimited_cp_rate: u64 = if (unlimited_cp) divCeilSat(per_cp, unlimited_stride) else 0;
    const cp_kv_cap: u64 = if (!unlimited_cp) cp_max else unlimitedLoopCpKvCap(config, unlimited_stride, tenv);
    // Packed extra-pass QSA K/V in each retained `SSMCheckpoint` holds `[0..cp.pos)` rows (triangular-bounded
    // across stride captures in `unlimited_cp` mode, `cp_max` when bounded), plus stacked extra-pass QSA pooled
    // history on the latest checkpoint (`extra_qsa_hist_rate`).
    const extra_qsa_hist_rate: u64 = if (cp_kv_cap > 0 and loop_extra.attn > 0 and base_attn_layers > 0)
        qsaHistoryBytesForLayers(config, loop_extra.attn)
    else
        0;
    const cp_extra_kv_rate: u64 = (if (cp_kv_cap > 0 and extra_trunk_kv > 0) cp_kv_cap *| extra_trunk_kv else 0) +| extra_qsa_hist_rate;

    const raw_rate = trunk_kv +| trunk_qsa +| head_kv +| head_qsa +| cp_extra_kv_rate +| unlimited_cp_rate;
    const rate = @max(raw_rate +| (std.math.divCeil(u64, raw_rate, pool_class.steps) catch unreachable), 1);

    const kv_floor = kv_cache.KVCache.chunk_step *| (trunk_kv +| head_kv);
    const has_score = config.qsaScoreBankBytesPerToken() > 0;
    const qsa_blk_row = if (has_qsa) config.qsaPooledRowBytes() +| (if (has_score) @as(u64, config.indexer_head_dim) *| 4 else 0) else 0;
    const qsa_layers = attn_layers +| @as(u64, if (has_mtp) 1 else 0);
    const qsa_floor = kv_cache.KVCache.chunk_step *| qsa_layers *| qsa_blk_row;
    const extra_qsa_ring: u64 = if (loop_extra.attn > 0 and base_attn_layers > 0) (config.qsaRingBytes() / base_attn_layers) *| loop_extra.attn else 0;
    const qsa_rings = 2 *| (config.qsaRingBytes() +| extra_qsa_ring +| (if (has_mtp) headQsaRing(config) orelse 0 else 0));

    const ssm_pairs: u64 = 2 *| linear_layers *| (conv_bytes +| state_bytes);
    const ple_state_len: u64 = (config.ple_conv_kernel -| 1) *| config.ngram_size;
    const ple_width: u64 = @as(u64, config.hc_count) *| config.hidden_size;
    const ple_bytes: u64 = if (config.ple_layer_idx >= 0) ple_state_len *| ple_width *| 2 else 0;
    const ple_pairs: u64 = 2 *| ple_bytes;
    const has_spec = has_mtp;
    const max_verify: u64 = @intCast(qwen4_gdn.maxSpecVerifyRowsFor(config));
    const spec_state_slots: u64 = if (has_spec) qwen4_gdn.specStateSlotsFor(config) else 0;
    // `qwen4_store` allocates `spec_ab_fixed` (2*max_verify*hv) + `spec_b_fixed` (max_verify*hv) when `ab` is stacked
    // (or `spec_a_fixed` + `spec_b_fixed` = 2*max_verify*hv otherwise); bill the 3*max_verify*hv upper bound.
    const spec_bytes: u64 = if (!has_spec) 0 else linear_layers *| (spec_state_slots *| state_bytes +| (kernel - 1 + max_verify) *| conv_dim *| 2 +| 3 *| max_verify *| hv *| 2) +|
        (if (config.ple_layer_idx >= 0) (ple_state_len + max_verify) *| ple_width *| 2 else 0);

    const kv_bufs: u64 = @as(u64, if (kv_bits >= 16) 2 else 6) *| attn_layers +|
        (if (has_mtp) @as(u64, if (head_bits >= 16) 2 else 6) else 0);
    const qsa_bufs: u64 = if (has_qsa)
        qsa_layers *| (3 + @as(u64, if (has_score) 1 else 0))
    else
        0;
    const ssm_bufs: u64 = linear_layers *| (4 + (if (has_spec) @as(u64, 3) + @intFromBool(spec_state_slots > 0) else @as(u64, 0))) +|
        (if (config.ple_layer_idx >= 0) @as(u64, if (has_spec) 3 else 2) else 0);

    const fixed_raw = kv_floor +| qsa_floor +| qsa_rings +| ssm_pairs +| ple_pairs +| spec_bytes +| max_verify *| (trunk_kv +| trunk_qsa +| head_kv +| head_qsa);
    const fixed = fixed_raw +| (std.math.divCeil(u64, fixed_raw, pool_class.steps) catch unreachable) +|
        (kv_bufs +| qsa_bufs +| ssm_bufs) *| pool_class.page_bytes;

    const points = cp_max *| per_cp +| (if (per_cp > 0 and stride > 0) config.qsaRingBytes() +| extra_qsa_ring else 0);
    const persist_from: u64 = if (disk_on) kv_disk_cache.MIN_PERSIST_TOKENS else 0;

    return .{
        .per_token = rate,
        .fixed = fixed,
        .points = points,
        .copy_cap = copy_cap,
        .persist_from = persist_from,
    };
}

/// The keys one QSA layer rebuilds dense from a quantized cache: what a forward of `fwd` rows cannot gather in place.
pub fn denseRebuildRows(config: *const model_mod.ModelConfig, fwd: u64) ?u64 {
    return qwen4_qsa_attn.qsaDenseRebuildRows(config.indexer_budget, config.indexer_compress_ratio, fwd);
}

/// A prefill width that gathers by block index holds a row-chunked score sheet, never the `[S, kv]` mask.
pub fn gatheredMaskBytes(config: *const model_mod.ModelConfig, fwd: u64, kv: u64) ?u64 {
    if (fwd < trunk_mod.FUSED256_MIN_Q_LEN or !qwen4_qsa_gather.qsaGatherEnabled()) return null;
    return qwen4_qsa_select.qsaPrefillTransientBytesEngineFor(config.indexer_n_heads, fwd, kv, config.indexer_compress_ratio, config.indexer_head_dim, config.indexer_budget);
}

/// Per-token bytes of the MTP head's own KV at the scheme it was LOADED with, billed once per request when MTP is on.
pub fn headKvPerToken(config: *const model_mod.ModelConfig) ?u64 {
    const n = config.attnCacheLayerCount();
    if (n == 0) return 0;
    return bills_policy.kvBytesPerTokenAtBits(config.kvBytesPerToken() / n, headKvBits(config).?);
}

/// The bits the MTP head's cache stores at (16: dense), which its rows grow on (`bills.cacheStorage`).
pub fn headKvBits(config: *const model_mod.ModelConfig) ?u64 {
    const head_cfg = qwen4_common.qwen4MtpHeadKvConfig(bills_policy.configuredKvQuantFor(config));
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
    return bills_policy.statePerTokenBilled(config) / n;
}

fn effectiveLoopCheckpointTokens(config: *const model_mod.ModelConfig, tenv: ?ledger.TermsEnv) u64 {
    const win = if (tenv) |e|
        bills_ledger.ledgerWindowEnv(config, .{ .ctx_size = e.ctx_size })
    else
        bills_ledger.ledgerWindow(config);
    const flag_ctx: u32 = if (tenv) |e| e.ctx_size else bills_server_state.shared().server_config.max_context_size;
    const manual = @import("../model_settings.zig").contextPick(flag_ctx, config.overrides.ctx).value;
    if (manual > 0) return if (win > 0) @min(manual, win) else manual;
    if (config.pinned_context > 0) return if (win > 0) @min(config.pinned_context, win) else config.pinned_context;
    return if (win > 0) win else config.max_position_embeddings;
}

/// The checkpoint state a thinking request holds past its prefill's: the restore point behind its thought's closer, taken
/// mid-decode and held to the commit (`generate.ThoughtPoint`).
pub fn thoughtPoint(config: *const model_mod.ModelConfig, warm: bills_policy.WarmPrefix) ?u64 {
    if (!warm.thought or bills_policy.launchCheckpointStride(config) == 0) return 0;
    const base_cp = config.ssmCheckpointBytes() +| config.pleCheckpointBytes();
    const loop_extra = loopExtraLayerCounts(config, null, null);
    if (loop_extra.linear == 0 and loop_extra.attn == 0) return base_cp;
    const dk: u64 = config.linear_key_head_dim;
    const dv: u64 = config.linear_value_head_dim;
    const hk: u64 = config.linear_num_key_heads;
    const hv: u64 = config.linear_num_value_heads;
    const kernel: u64 = @max(config.linear_conv_kernel_dim, 1);
    const conv_dim: u64 = dk *| hk *| 2 +| dv *| hv;
    const conv_bytes: u64 = (kernel - 1) *| conv_dim *| 2;
    const state_bytes: u64 = hv *| dv *| dk *| (if (config.gdn_state_f32) @as(u64, 4) else 2);
    const extra_gdn = loop_extra.linear *| (conv_bytes +| state_bytes);
    var extra_attn: u64 = 0;
    if (loop_extra.attn > 0) {
        const base_attn_layers = config.attnCacheLayerCount();
        if (base_attn_layers > 0) {
            const eff_tokens = effectiveLoopCheckpointTokens(config, null);
            const kv_bits = bills_policy.defaultKvBits(config);
            const extra_kv_per_tok = bills_policy.kvBytesPerTokenAtBits((config.kvBytesPerToken() / base_attn_layers) *| loop_extra.attn, kv_bits);
            const extra_qsa_hist_per_tok = qsaHistoryBytesForLayers(config, loop_extra.attn);
            const extra_qsa_ring = (config.qsaRingBytes() / base_attn_layers) *| loop_extra.attn;
            const qsa_blk_row = if (config.indexer_budget > 0 and config.indexer_head_dim > 0) config.qsaPooledRowBytes() else 0;
            // Include packed extra-pass QSA K/V (`attachLoopExtraToCheckpoint`), stacked extra-pass QSA
            // raw-key leftover (`aux_state`) + pooled block-key history (`qsa_pooled`), and quant pack headers.
            extra_attn = eff_tokens *| (extra_kv_per_tok +| extra_qsa_hist_per_tok) +|
                extra_qsa_ring +| loop_extra.attn *| (qsa_blk_row +| 64);
        }
    }
    return base_cp +| extra_gdn +| extra_attn;
}

/// The most checkpoint states a request holds at once when its model runs an SSD tier: the write-through
/// frees each one once its file is written, and a request it cannot serve is thinned to the same number
/// (`scheduler.ssmCheckpointCap`). Null = every checkpoint stays in RAM.
pub fn residentCheckpointCap(config: *const model_mod.ModelConfig) ?u64 {
    if (!bills_policy.diskTierOn(config)) return null;
    return trunk_mod.SSM_RESIDENT_MAX;
}

/// Widest dense input dimension that may still hold INT8 activation scratch beside a live BF16
/// activation after Qwen4 producer -> `int8` fusion (`sushi_gdn_normgate_int8`,
/// `sushi_qwen4_attn_gate_int8`, `sushi_qwen4_hc_mix_int8`, and `swigluDownPreQuant`).
/// Falls back conservatively to include any projection whose exact fusion precondition is unmet.
pub fn qwen4UnfusedDenseInDim(config: *const model_mod.ModelConfig, for_fp8_block: bool) u64 {
    var widest: u64 = @max(
        @as(u64, config.hidden_size),
        @max(@as(u64, config.ple_embed_dim), @as(u64, config.hc_lowrank)),
    );
    // `hc.down` (`in = hc*hidden`, `out = hc_lowrank`) enters unshared affine INT8 when
    // `hc_lowrank >= MIN_UNSHARED_N` (or unspecified); FP8 block has no `MIN_UNSHARED_N` floor.
    // On MTP-enabled loads, `qwen4_mtp` runs unfused `fc_hid` (`[hc*fwd, hidden]`, `n = hidden`)
    // simultaneously beside live BF16 `hn` (`[1, fwd, hc*hidden]`), whose INT8 scratch matches
    // `scratchBytesForGroup(fwd, hc*hidden, gs)` (<= at non-64-aligned `fwd`).
    if (config.hc_count > 1 and (for_fp8_block or bills_policy.mtpHeadDefaultOn(config) or config.hc_lowrank == 0 or config.hc_lowrank >= affine_int8.MIN_UNSHARED_N)) {
        widest = @max(widest, @as(u64, config.hc_count) *| config.hidden_size);
    }
    // `gdnNormGatePreQuant` and `attnGatePreQuant` require `.bfloat16` activations (decline `.float16`);
    // `affine_prefill.int8_dense_mask` flags `.float16` dense specs in bits `16..31` and `gs == 128`
    // specs in bit 1 of each 4-bit nibble (`0xCCCC_CCCC`).
    const has_f16_dense = config.affine_prefill.scanned and (config.affine_prefill.int8_dense_mask & 0xFFFF_0000) != 0;
    const has_gs128_dense = if (config.affine_prefill.scanned)
        (config.affine_prefill.int8_dense_mask & 0xCCCC_CCCC) != 0 or config.affine_prefill.min_int8_dense_gs == 128
    else
        config.quant_group_size == 128;
    // `sushi_gdn_normgate_int8` requires `.bfloat16` and `dv == 128`.
    if (config.linear_num_value_heads > 0 and (has_f16_dense or config.linear_value_head_dim != 128)) {
        widest = @max(widest, @as(u64, config.linear_num_value_heads) *| config.linear_value_head_dim);
    }
    // `sushi_qwen4_attn_gate_int8` requires `.bfloat16`, `head_dim % 8 == 0`, and `(heads * head_dim) % gs == 0`.
    if (config.num_attention_heads > 0) {
        const attn_k = @as(u64, config.num_attention_heads) *| config.head_dim;
        const attn_k_align: u64 = if (for_fp8_block or has_gs128_dense) 128 else 64;
        if (has_f16_dense or config.head_dim == 0 or config.head_dim % 8 != 0 or attn_k % attn_k_align != 0) {
            widest = @max(widest, attn_k);
        }
    }
    // `swigluDownPreQuant` requires `hidden_act == .silu`.
    if (config.hidden_act != .silu) {
        widest = @max(widest, bills_policy.prefillFfnWidth(config));
    }
    // Live LoRA (`--lora` or `--loop`) declines producer -> INT8 pre-quantization fusion on
    // `gdn_out` (`gdnNormGatePreQuant`), `attn_o` (`attnGatePreQuant`), and `shared_down`
    // (`swigluDownPreQuant`), so keep their unfused INT8 scratch widths billed (`0` dense fusion credit).
    if (config.lora.billedActive() or config.loop.billedActive()) {
        widest = @max(widest, @as(u64, config.linear_num_value_heads) *| config.linear_value_head_dim);
        widest = @max(widest, @as(u64, config.num_attention_heads) *| config.head_dim);
        widest = @max(widest, bills_policy.prefillFfnWidth(config));
    }
    return widest;
}

/// Over-billed INT8 activation scratch bytes offset by Qwen4 producer -> `int8` fusion at `fwd`
/// prefill rows: fused `gdn_out`, `attn_o`, dense/shared `down`, and routed `switch_down` replace
/// their live BF16 intermediates (~1.06-1.125 B/elem vs 2.0 B/elem) instead of holding `(xq, xs)`
/// beside a live BF16 buffer. Strictly 0 on non-NAX hardware, under `affine_int8.override = false`,
/// or below INT8 NAX row floors, and strictly bounded by `bills_policy.affineInt8ScratchBytes` so
/// prompt-growth monotonicity holds everywhere.
pub fn qwen4ProducerFusionSavedBytes(config: *const model_mod.ModelConfig, fwd: u64) u64 {
    if (!bills_policy.affineInt8NaxAvailable() or fwd == 0) return 0;
    const unfused = bills_policy.affineInt8ScratchBytes(config, fwd);
    if (unfused == 0) return 0;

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
        moe_possible = base_int8 and config.isMoe() and !config.expert_streaming and config.expert_layout != .trellis_k4;
        if (dense_possible) dense_in = bills_policy.maxDenseAffineInDim(config);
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

    const fused_dense_in = @min(dense_in, qwen4UnfusedDenseInDim(config, false));
    const fused_moe_in = if (config.hidden_act == .silu)
        @min(moe_in, @max(@as(u64, config.hidden_size), @as(u64, config.expert_hidden)))
    else
        moe_in;

    var fused: u64 = 0;
    if (dense_possible and fwd >= affine_int8.MIN_M and fused_dense_in >= dense_gs) {
        fused +|= affine_int8.scratchBytesForGroup(fwd, fused_dense_in, dense_gs);
    }
    if (moe_possible and config.num_experts > 0 and fused_moe_in >= moe_gs) {
        const top_k: u64 = @max(@as(u64, config.num_experts_per_tok), 1);
        const sorted_rows = fwd *| top_k;
        if (sorted_rows >= 64 and sorted_rows / @as(u64, config.num_experts) >= affine_int8.GATHER_MIN_AVG_ROWS) {
            fused +|= affine_int8.groupedScratchBytesForGroup(sorted_rows, fused_moe_in, config.num_experts, moe_gs);
        }
    }
    return unfused -| fused;
}

/// Prefill transient reserve credit hook: credits `qwen4ProducerFusionSavedBytes` on NAX+INT8 while
/// returning `null` (byte-identical generic reserve) whenever fusion savings are zero.
pub fn transientReserveCredit(config: *const model_mod.ModelConfig, fwd: u64) ?u64 {
    const saved = qwen4ProducerFusionSavedBytes(config, fwd);
    return if (saved == 0) null else saved;
}

/// The arena a streamed STQ load runs in and the blocks made beside it, priced before its plans are recorded. Null
/// (the generic reserve) for a load whose arena also holds an image encode (resident or dynamic tower), and under an adapter.
pub fn transientReserve(config: *const model_mod.ModelConfig, kv_bits: u64, chunk: u64, seq: u64) ?u64 {
    return streamedArenaBytes(config, kv_bits, chunk, seq, bills_ledger.expertStreamingPlannedSeq(config), bills_policy.mtpHeadDefaultOn(config));
}

/// Pure `TermsEnv` variant of `transientReserve`.
pub fn transientReserveEnv(config: *const model_mod.ModelConfig, kv_bits: u64, chunk: u64, seq: u64, tenv: ledger.TermsEnv) ?u64 {
    const env: bills_policy.BillingEnv = .{ .ctx_size = tenv.ctx_size, .mtp_flag = tenv.mtp_flag };
    return streamedArenaBytes(config, kv_bits, chunk, seq, bills_ledger.expertStreamingPlannedSeqEnv(config, env), bills_policy.mtpHeadDefaultOnEnv(config, env));
}

/// f32 planes over the verified rows' logits the sampler and the draft gate hold at once.
const SAMPLER_LOGIT_PLANES: u64 = 7;

/// One layer's scratch, not a window of layers': Cooler hands a layer's bytes to the next one. The rows are never fewer
/// than the narrowest rung, and the keys are the context's, because a plan records its forwards to the end of it.
fn streamedArenaBytes(config: *const model_mod.ModelConfig, kv_bits: u64, chunk: u64, seq: u64, context: u64, mtp_on: bool) ?u64 {
    if (!config.expert_streaming or config.expert_layout != .trellis_k4 or config.visionEnabled()) return null;
    if (config.lora.billedActive() or config.loop.billedActive()) return null;
    const ladder = bills_policy.PREFILL_CHUNK_LADDER;
    const rows = @max(@min(chunk, @max(seq, 1)), ladder[ladder.len - 1]);
    const keys = @max(@max(seq, context), rows);
    const row_bytes = @as(u64, config.hidden_size) *| 2;

    // The hyper-connection streams entering and leaving the layer, and the row it computes.
    const streams = rows *| (2 *| @max(@as(u64, config.hc_count), 1) +| 1) *| row_bytes;
    // f32 q and gate, and bf16 q and output; the keys and values rebuilt dense; the indexer's score sheet.
    const attention = rows *| 6 *| @as(u64, config.num_attention_heads) *| config.head_dim *| 2 +|
        (if (kv_bits < 16) bills_policy.kvDequantScratchBytes(config, keys, rows) else 0) +|
        plannedSheetBytes(config, rows, keys);
    // Over every routed row in f16: the gate and up inputs and the one down plane all rate groups write, then the gate, up
    // and SwiGLU planes. The INT8 route holds less, but a narrow tail of any chunk may not take it.
    const experts = rows *| @max(@as(u64, config.num_experts_per_tok), 1) *| 3 *| (@as(u64, config.hidden_size) +| config.moe_intermediate_size) *| 2;
    const wide = plan_region.withWideHeadroom(.{
        .scratch = streams +| @max(attention, experts),
        // The embedding rows, and as much again for ids, positions and routes.
        .host = rows *| 2 *| row_bytes,
    }, plan_region.default_alignment);

    const logits = @as(u64, if (mtp_on) mtp_depth_bounds.MAX_DEPTH + 1 else 1) *| config.vocab_size *| 4;
    const narrow = plan_region.withNarrowHeadroom(.{ .scratch = SAMPLER_LOGIT_PLANES *| logits, .host = logits }, plan_region.default_alignment);
    const narrow_layout: plan_region.Layout = .{ .g = narrow.scratch, .h = narrow.host };
    const wide_layout: plan_region.Layout = .{ .g = @max(narrow.scratch, wide.scratch), .h = @max(narrow.host, wide.host) };
    return narrow_layout.arenaBytes() +| wide_layout.arenaBytes() +| config.expert_fill_peak_bytes +|
        passBlockBytes(config, rows, mtp_on) +| wideBlockBytes(config, rows, mtp_on);
}

/// `qsaMaskBytes` as the solver asks it, before the load has probed the score kernel.
fn plannedSheetBytes(config: *const model_mod.ModelConfig, rows: u64, keys: u64) u64 {
    if (config.indexer_budget == 0 or !qwen4_qsa_gather.qsaGatherEnabled()) return bills_policy.qsaMaskBytes(config, rows, keys);
    return qwen4_qsa_select.qsaPlannedTransientBytes(config.indexer_n_heads, rows, keys, config.indexer_compress_ratio, config.indexer_head_dim, config.indexer_budget);
}

fn poolBytes(bytes: u64) u64 {
    return pool_class.poolBytes(std.math.cast(usize, bytes) orelse return bytes);
}

fn streamRowBytes(config: *const model_mod.ModelConfig) u64 {
    return @max(@as(u64, config.hc_count), 1) *| config.hidden_size *| 2;
}

/// The blocks a wide forward of `rows` leaves its output in, made with the arena at the chunk the load fixes: the final
/// rows, and both turns of the streams the MTP head reads (`Plans.wide_final_fixed`, `wide_hidden_all_fixed`).
fn wideBlockBytes(config: *const model_mod.ModelConfig, rows: u64, mtp_on: bool) u64 {
    const streams = if (mtp_on) 2 *| poolBytes(rows *| streamRowBytes(config)) else 0;
    return poolBytes(rows *| config.hidden_size *| 2) +| streams;
}

/// `wideBlockBytes` as the chunk chooser asks it (`BillingTraits.chunk_block_bytes`).
pub fn chunkBlockBytes(config: *const model_mod.ModelConfig, chunk: u64) ?u64 {
    return wideBlockBytes(config, chunk, bills_policy.mtpHeadDefaultOn(config));
}

/// The blocks every other pass leaves its output in, whatever the chunk (`Plans.makeLogitsBlocks`, `makeIdsBlock` and
/// `makePassFixed`, whose slot counts these are). Recording the plans makes them.
fn passBlockBytes(config: *const model_mod.ModelConfig, rows: u64, mtp_on: bool) u64 {
    const requests: u64 = @max(config.max_concurrent, 1);
    const verify: u64 = mtp_depth_bounds.MAX_DEPTH + 1;
    const span: u64 = @max(prefill_plan.final_span_rows, 2 * transient_peak.max_verify_rows + 1);
    const logits = @as(u64, config.vocab_size) *| 2;
    const stream = streamRowBytes(config);
    const small_ring: u64 = 128 * pool_class.page_bytes;

    var bytes = @max(2 *| requests, 16) *| poolBytes(logits) +| poolBytes(span *| logits) +|
        (if (mtp_on) @max(requests, 8) +| 2 else 2) *| poolBytes(verify *| logits);
    bytes +|= @max(requests +| 5, 16) *| poolBytes(stream) +| 4 *| poolBytes(64 *| stream) +|
        ((if (mtp_on) @max(requests +| 5, 16) else 4) +| 8) *| poolBytes(verify *| stream);
    bytes +|= 16 *| poolBytes(@max(rows, 8192) *| 4) +| small_ring;
    if (!mtp_on) return bytes;
    const head_streams = poolBytes((verify + 1) *| stream);
    bytes +|= @max(requests, 8) *| (2 *| poolBytes(logits) +| 4 *| head_streams +| 4 *| poolBytes(@as(u64, config.hidden_size) *| 2));
    bytes +|= @min(requests *| mtp_depth_bounds.MAX_DEPTH, 96) *| poolBytes(2 *| logits) +|
        @max(requests, 2) *| poolBytes(2 *| verify *| logits);
    return bytes +| @max(requests +| 4, 12) *| head_streams +| 7 *| small_ring;
}

/// FP8 block dequant/activation scratch hook for FP8-trunk Qwen4 checkpoints.
/// Returns 0 on affine/STQ checkpoints (`!config.fp8_block128_trunk`); on NAX+INT8 FP8 checkpoints,
/// bills only unfused residual `fp8_block` activation scratch after producer fusion.
pub fn fp8Scratch(config: *const model_mod.ModelConfig, fwd: u64) ?u64 {
    if (!config.fp8_block128_trunk or fwd <= @as(u64, @intCast(fp8_block.gemv_max_rows))) return 0;
    const fwd_usize = std.math.cast(usize, fwd) orelse std.math.maxInt(usize);
    if (!fp8_block.shared().reference_route and
        fp8_int8.takesBlock(fwd_usize) and
        fp8_int8.takesBlock(fwd_usize +| prefill_plan.TAIL_MERGE_MAX))
    {
        return fp8_int8.scratchBytesBlock(fwd, qwen4UnfusedDenseInDim(config, true));
    }
    const gdn_qkv: u64 = 2 *| @as(u64, config.linear_num_key_heads) *| config.linear_key_head_dim +|
        @as(u64, config.linear_num_value_heads) *| config.linear_value_head_dim;
    const attn_qkv: u64 = 2 *| @as(u64, config.num_attention_heads) *| config.head_dim;
    const widest: u64 = @max(bills_policy.prefillFfnWidth(config), @max(gdn_qkv, attn_qkv));
    return 2 *| widest *| @as(u64, config.hidden_size) *| 2;
}

// ── SSD KV-offload (docs: plan-ssd-kv-offload §7.2, §8.2) ────────────────────────────────────────

/// Maximum offloaded QSA layers supported by `qwen4_offload.Runtime` (comptime-checked in `arch.zig`).
pub const max_offload_layers: u32 = 64;
/// Slabs pinned in the pool per `(request, offloaded QSA layer)`: active incomplete tail + verify overflow.
pub const offload_pinned_tail_slabs: u8 = 3;
/// Encode-ahead windows whose slabs stay pinned at once (executing + resolving).
pub const offload_max_pinned_windows: u16 = 2;

fn slabBits(kv_bits: u64) u8 {
    return if (kv_bits >= 16) 16 else @intCast(kv_bits);
}

/// The 16 KiB multi-block interleaved slab layout for Qwen4 QSA at `kv_bits`, or null when unsupported.
pub fn slabLayoutOf(config: *const model_mod.ModelConfig, kv_bits: u64) ?slab_layout.SlabLayout {
    if (config.indexer_budget == 0 or config.indexer_compress_ratio == 0) return null;
    if (config.attnCacheLayerCount() == 0 or config.head_dim == 0 or config.num_key_value_heads == 0) return null;
    if (kv_bits != 16 and kv_bits != 8 and kv_bits != 6 and kv_bits != 4 and kv_bits < 16) return null;
    return slab_layout.SlabLayout.init(
        config.num_key_value_heads,
        config.head_dim,
        slabBits(kv_bits),
        config.indexer_compress_ratio,
    ) catch null;
}

/// RAM-resident page-table bytes per token (`u32` SSD offset per slab per offloaded layer).
pub fn pageIndexBytesPerToken(config: *const model_mod.ModelConfig, kv_bits: u64, offloaded_layers: u64) u64 {
    const layout = slabLayoutOf(config, kv_bits) orelse return 0;
    const per_page: u64 = offloaded_layers *| @sizeOf(u32);
    return std.math.divCeil(u64, per_page, layout.page_tokens) catch unreachable;
}

/// Strictly MLX-free host-tier `PageGeometry` for Qwen4 (trunk QSA layers only; MTP stays RAM-only).
pub fn pageGeometryFor(config: *const model_mod.ModelConfig, kv_bits: u8) kv_offload_types.PageGeometry {
    const layout = slabLayoutOf(config, kv_bits) orelse return .{};
    const base_attn: u64 = config.attnCacheLayerCount();
    const offloaded = base_attn;
    if (offloaded == 0 or offloaded > max_offload_layers or layout.page_tokens > std.math.maxInt(u16)) return .{};
    const topk_blocks: u32 = @intCast(config.indexer_budget / @max(config.indexer_compress_ratio, 1));
    const qsa_per_tok: u64 = qsaStateBytesForLayers(config, offloaded);
    return .{
        .page_bytes = layout.page_bytes,
        .page_tokens = @intCast(layout.page_tokens),
        .offloaded_layers = @intCast(offloaded),
        .pinned_tail_slabs_per_layer = offload_pinned_tail_slabs,
        .max_unique_pages_per_window = topk_blocks +| 1,
        .max_pinned_windows = offload_max_pinned_windows,
        .page_index_bytes_per_token = @intCast(@min(pageIndexBytesPerToken(config, kv_bits, offloaded), std.math.maxInt(u32))),
        .summary_bytes_per_token = @intCast(@min(qsa_per_tok, std.math.maxInt(u32))),
    };
}

/// Minimum `slab_pool` bytes required to statically admit `conc` concurrent requests without evictor deadlock.
pub fn offloadRequiredPoolBytes(config: *const model_mod.ModelConfig, kv_bits: u64, conc: u32, lru_headroom_slabs: u32) u64 {
    const g = pageGeometryFor(config, slabBits(kv_bits));
    if (g.offloaded_layers == 0) return 0;
    return g.requiredSlabs(@max(conc, 1), lru_headroom_slabs) *| g.page_bytes;
}

/// Largest concurrency statically admitted by `pool_bytes` (D97 pin-headroom cap enforced by `reconfigSeats`).
pub fn offloadAdmittedConcurrency(config: *const model_mod.ModelConfig, kv_bits: u64, pool_bytes: u64, max_conc: u32, lru_headroom_slabs: u32) u32 {
    const g = pageGeometryFor(config, slabBits(kv_bits));
    if (g.offloaded_layers == 0) return 0;
    return kv_offload_types.HostPlan.compute(g, pool_bytes, max_conc, lru_headroom_slabs).admitted_c;
}

/// Host-tier MLX-free KV-offload hook re-exported by `src/qwen4/arch.zig` for `src/arch/kv_offload.zig`.
pub const kv_offload = struct {
    pub const policy: kv_offload_types.Policy = .host_predictive_exact;

    pub fn pageGeometry(config: *const model_mod.ModelConfig, kv_bits: u8) kv_offload_types.PageGeometry {
        return pageGeometryFor(config, kv_bits);
    }

    /// Exact worst-case `.kvp` bytes for one Qwen4 slot at `ctx_tokens`: trunk QSA layers at `kv_bits`
    /// only (the optional MTP head stays strictly RAM-only in a bounded local window).
    pub fn spillBytesPerRequest(config: *const model_mod.ModelConfig, kv_bits: u8, ctx_tokens: u64) u64 {
        if (ctx_tokens == 0) return 0;
        const trunk_layout = slabLayoutOf(config, kv_bits) orelse return 0;
        const trunk_layers: u64 = config.attnCacheLayerCount();
        if (trunk_layers == 0 or trunk_layers > max_offload_layers or trunk_layout.page_tokens > std.math.maxInt(u16)) return 0;
        const trunk_pages = divCeilSat(ctx_tokens, trunk_layout.page_tokens);
        return kv_offload_types.kvp_header_bytes +| (trunk_layers *| trunk_pages *| @as(u64, trunk_layout.page_bytes));
    }
};

/// Closed-form static-ledger request terms with SSD KV-offload active:
/// drops trunk QSA KV and `kv_floor` from per-token RAM (offloaded into the upfront `ModelBill.kv_slab` pool,
/// which already contains every pinned active tail slab); keeps MTP's bounded local window and short-context
/// trunk dense staging in `fixed` (allocated alongside full `qsa_end` in `qwen4_store.reserveFor` before
/// dense->sparse retirement), retains QSA pooled/score_bank/rings, SSM/GDN/PLE/spec fixed state, page index,
/// and dense looped extra-pass KV (including triangular-bounded checkpoint clones).
pub fn ledgerTermsOffloaded(
    config: *const model_mod.ModelConfig,
    kv_bits: u64,
    chunk: u64,
    core_start: ?u32,
    core_end: ?u32,
) ?ledger.RequestTerms {
    return ledgerTermsOffloadedEnv(config, kv_bits, chunk, core_start, core_end, null);
}

fn ledgerTermsOffloadedEnv(
    config: *const model_mod.ModelConfig,
    kv_bits: u64,
    chunk: u64,
    core_start: ?u32,
    core_end: ?u32,
    tenv: ?ledger.TermsEnv,
) ?ledger.RequestTerms {
    if (pageGeometryFor(config, slabBits(kv_bits)).offloaded_layers == 0) {
        var fallback_cfg = config.*;
        fallback_cfg.kv_offload_active = false;
        return ledgerTermsWithCoreEnv(&fallback_cfg, kv_bits, chunk, core_start, core_end, tenv);
    }
    const base_attn_layers: u64 = config.attnCacheLayerCount();
    const base_linear_layers: u64 = @as(u64, config.num_hidden_layers) -| base_attn_layers;
    const loop_extra = loopExtraLayerCounts(config, core_start, core_end);
    const attn_layers: u64 = base_attn_layers +| loop_extra.attn;
    const linear_layers: u64 = base_linear_layers +| loop_extra.linear;

    const has_qsa = config.indexer_budget > 0 and config.indexer_head_dim > 0;
    const base_trunk_qsa = qsaStateBytesForLayers(config, base_attn_layers);
    const extra_trunk_qsa: u64 = if (loop_extra.attn > 0 and base_attn_layers > 0)
        qsaStateBytesForLayers(config, loop_extra.attn)
    else
        0;
    const trunk_qsa = base_trunk_qsa +| extra_trunk_qsa;

    const has_mtp = if (tenv) |e|
        bills_policy.mtpHeadDefaultOnEnv(config, .{ .mtp_flag = e.mtp_flag })
    else
        bills_policy.mtpHeadDefaultOn(config);
    // Trunk QSA layers offload to SSD; MTP stays strictly RAM-only in a bounded `<= indexer_budget`
    // local window, so MTP's KV + pooled QSA bank sit in `fixed` instead of per-token `raw_rate`.
    const offloaded_layers = base_attn_layers;
    const trunk_qsa_layers = offloaded_layers +| loop_extra.attn;
    const qsa_buf_layers = trunk_qsa_layers +| @as(u64, @intFromBool(has_mtp));
    const page_idx_rate = pageIndexBytesPerToken(config, kv_bits, offloaded_layers);

    const dk: u64 = config.linear_key_head_dim;
    const dv: u64 = config.linear_value_head_dim;
    const hk: u64 = config.linear_num_key_heads;
    const hv: u64 = config.linear_num_value_heads;
    const kernel: u64 = @max(config.linear_conv_kernel_dim, 1);
    const conv_dim: u64 = dk *| hk *| 2 +| dv *| hv;
    const conv_bytes: u64 = (kernel - 1) *| conv_dim *| 2;
    const state_bytes: u64 = hv *| dv *| dk *| (if (config.gdn_state_f32) @as(u64, 4) else 2);

    const per_cp = config.ssmCheckpointBytes() +| config.pleCheckpointBytes() +| loop_extra.linear *| (conv_bytes +| state_bytes);
    const base = bills_policy.launchCheckpointStride(config);
    const stride: u64 = bills_ledger.walkStride(config, base, chunk);
    const disk_on = stride > 0 and bills_policy.ssdFirstActive(config, bills_policy.diskTierOn(config), bills_policy.ramTierOn(config));
    const copy_cap: u64 = if (!disk_on) 0 else if (tenv) |e| e.disk_writer_permit_bytes orelse bills_server_state.shared().disk_writer_permit_bytes else bills_server_state.shared().disk_writer_permit_bytes;
    const unlimited_cp = per_cp > 0 and stride > 0 and residentCheckpointCap(config) == null and bills_server_state.shared().ssm_checkpoint_max == 0;
    const cp_max: u64 = if (per_cp == 0 or stride == 0)
        0
    else if (residentCheckpointCap(config)) |cap|
        cap
    else if (bills_server_state.shared().ssm_checkpoint_max > 0)
        @as(u64, bills_server_state.shared().ssm_checkpoint_max) +| 1
    else
        2;
    const unlimited_stride: u64 = if (unlimited_cp)
        @min(stride, @max(@as(u64, base), @as(u64, @import("../prefix_policy.zig").unlimited_cp_stride_floor)))
    else
        stride;
    const unlimited_cp_rate: u64 = if (unlimited_cp) divCeilSat(per_cp, unlimited_stride) else 0;
    const cp_kv_cap: u64 = if (!unlimited_cp) cp_max else unlimitedLoopCpKvCap(config, unlimited_stride, tenv);
    const extra_qsa_hist_rate: u64 = if (cp_kv_cap > 0 and loop_extra.attn > 0 and base_attn_layers > 0)
        qsaHistoryBytesForLayers(config, loop_extra.attn)
    else
        0;

    // Extra loop passes use their own dense cache, including a packed copy per checkpoint.
    const extra_trunk_kv: u64 = if (loop_extra.attn > 0 and base_attn_layers > 0)
        bills_policy.kvBytesPerTokenAtBits((config.kvBytesPerToken() / base_attn_layers) *| loop_extra.attn, kv_bits)
    else
        0;
    const raw_rate = extra_trunk_kv *| (1 +| cp_kv_cap) +| trunk_qsa +| page_idx_rate +| extra_qsa_hist_rate +| unlimited_cp_rate;
    const rate = @max(raw_rate +| (std.math.divCeil(u64, raw_rate, pool_class.steps) catch unreachable), 1);

    const has_score = config.qsaScoreBankBytesPerToken() > 0;
    const qsa_blk_row = if (has_qsa) config.qsaPooledRowBytes() +| (if (has_score) @as(u64, config.indexer_head_dim) *| 4 else 0) else 0;
    const qsa_floor = kv_cache.KVCache.chunk_step *| trunk_qsa_layers *| qsa_blk_row;
    const extra_qsa_ring: u64 = if (loop_extra.attn > 0 and base_attn_layers > 0) (config.qsaRingBytes() / base_attn_layers) *| loop_extra.attn else 0;
    const qsa_rings = 2 *| (config.qsaRingBytes() +| extra_qsa_ring +| (if (has_mtp) headQsaRing(config) orelse 0 else 0));

    const ssm_pairs: u64 = 2 *| linear_layers *| (conv_bytes +| state_bytes);
    const ple_state_len: u64 = (config.ple_conv_kernel -| 1) *| config.ngram_size;
    const ple_width: u64 = @as(u64, config.hc_count) *| config.hidden_size;
    const ple_bytes: u64 = if (config.ple_layer_idx >= 0) ple_state_len *| ple_width *| 2 else 0;
    const ple_pairs: u64 = 2 *| ple_bytes;
    const has_spec = has_mtp;
    const max_verify: u64 = @intCast(qwen4_gdn.maxSpecVerifyRowsFor(config));
    const spec_state_slots: u64 = if (has_spec) qwen4_gdn.specStateSlotsFor(config) else 0;
    const spec_bytes: u64 = if (!has_spec) 0 else linear_layers *| (spec_state_slots *| state_bytes +| (kernel - 1 + max_verify) *| conv_dim *| 2 +| 3 *| max_verify *| hv *| 2) +|
        (if (config.ple_layer_idx >= 0) (ple_state_len + max_verify) *| ple_width *| 2 else 0);

    const qsa_bufs: u64 = if (has_qsa)
        qsa_buf_layers *| (3 + @as(u64, if (has_score) 1 else 0))
    else
        0;
    const ssm_bufs: u64 = linear_layers *| (4 + (if (has_spec) @as(u64, 3) + @intFromBool(spec_state_slots > 0) else @as(u64, 0))) +|
        (if (config.ple_layer_idx >= 0) @as(u64, if (has_spec) 3 else 2) else 0);
    // Pinned active-tail slabs live strictly inside the pre-allocated slab pool (`ModelBill.kv_slab`,
    // sized >= `requiredSlabs * page_bytes`), so they are NOT charged a second time in per-request `fixed`.
    // Temporary short-context dense staging (`<= indexer_budget + ratio`, allocated alongside full `qsa_end`
    // in `qwen4_store.reserveFor` before dense->sparse retirement) plus the bounded local-window MTP head KV
    // and pooled QSA bank (always RAM-resident) MUST remain in `fixed`.
    const base_trunk_kv = bills_policy.kvBytesPerTokenAtBits(config.kvBytesPerToken(), kv_bits);
    const head_kv_quant = if (tenv) |e| e.mtp_head_kv_quant else qwen4_common.mtpHeadKvQuantEnabled();
    const head_bits: u64 = if (has_mtp and head_kv_quant) kv_bits else 16;
    const head_kv: u64 = if (has_mtp and base_attn_layers > 0) bills_policy.kvBytesPerTokenAtBits(config.kvBytesPerToken() / base_attn_layers, head_bits) else 0;
    const dense_cap: u64 = if (config.indexer_budget > 0)
        std.mem.alignForward(u64, @as(u64, config.indexer_budget) +| @max(config.indexer_compress_ratio, 1), kv_cache.KVCache.chunk_step)
    else
        0;
    const ratio_u64: u64 = @max(@as(u64, config.indexer_compress_ratio), 1);
    const mtp_qsa_blocks: u64 = if (has_mtp and has_qsa)
        std.mem.alignForward(u64, @max(divCeilSat(@as(u64, config.indexer_budget), ratio_u64), 1), kv_cache.KVCache.chunk_step)
    else
        0;
    const mtp_qsa_fixed: u64 = mtp_qsa_blocks *| qsa_blk_row;
    const dense_staging = dense_cap *| (base_trunk_kv +| head_kv) +| kv_cache.KVCache.chunk_step *| extra_trunk_kv;
    const kv_bufs: u64 = if (dense_staging > 0)
        @as(u64, if (kv_bits >= 16) 2 else 6) *| attn_layers +|
            (if (has_mtp) @as(u64, if (head_bits >= 16) 2 else 6) else 0)
    else
        0;

    const fixed_raw = qsa_floor +| mtp_qsa_fixed +| qsa_rings +| ssm_pairs +| ple_pairs +| spec_bytes +| dense_staging +| max_verify *| (extra_trunk_kv +| trunk_qsa +| page_idx_rate);
    const fixed = fixed_raw +| (std.math.divCeil(u64, fixed_raw, pool_class.steps) catch unreachable) +|
        (kv_bufs +| qsa_bufs +| ssm_bufs) *| pool_class.page_bytes;

    const points = cp_max *| per_cp +| (if (per_cp > 0 and stride > 0) config.qsaRingBytes() +| extra_qsa_ring else 0);
    const persist_from: u64 = if (disk_on) kv_disk_cache.MIN_PERSIST_TOKENS else 0;

    return .{
        .per_token = rate,
        .fixed = fixed,
        .points = points,
        .copy_cap = copy_cap,
        .persist_from = persist_from,
    };
}
