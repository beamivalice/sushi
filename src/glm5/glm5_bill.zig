//! GLM-5.3's own terms of the bill: the latent cache, the KDA checkpoints, the DFlash2 window and the native prefill's scratch.
const std = @import("std");
const arch_config = @import("../arch/config.zig");
const model_mod = @import("../model.zig");
const model_parse = @import("../model_parse.zig");
const fixtures = @import("../billing/fixtures_test.zig");
const bills = @import("../billing/root.zig");
const bills_machine = @import("../billing/machine.zig");
const bills_policy = @import("../billing/policy.zig");
const bills_ledger = @import("../billing/ledger_plan.zig");
const bills_mlx = @import("../billing/legacy_mlx.zig");
const server_state = @import("../server_state.zig");
const PinCfg = fixtures.PinCfg;
const fp8_block = @import("../fp8_block.zig");
const affine_int8_nax = @import("../affine_int8_nax.zig");
const glm5_model = @import("glm5_model.zig");
const glm5_generate = @import("glm5_generate.zig");
const glm5_prefix = @import("glm5_prefix.zig");
const prefix_cache_mod = @import("../prefix_cache.zig");

/// Most MLA layers among any `pending` consecutive layers: MLA-only prefill scratch is held
/// once per MLA layer in flight, not per pending layer.
fn glmMlaLayersPending(config: *const model_mod.ModelConfig, pending: u32) u32 {
    var most: u32 = 0;
    var start: u32 = 0;
    while (start + pending <= config.num_hidden_layers) : (start += 1) {
        var count: u32 = 0;
        for (start..start + pending) |i| count += @intFromBool(!config.isLinearLayer(@intCast(i)));
        most = @max(most, count);
    }
    return most;
}

/// Transient prefill scratch for GLM's affine trunk projections across `pending` in-flight layers:
/// zero-copy INT8 quantized-activation scratch (group-128) when INT8 NAX is active, using
/// `mla_pending` so MLA-only `q_lora` and `mla_v_width` are not billed on KDA layers; otherwise
/// the A6 dense-once BF16 weight expansion budget.
pub fn glm5AffinePrefillTransientBytes(config: *const model_mod.ModelConfig, rows: usize, pending: usize) !u64 {
    if (glm5_model.int8NaxEnabled()) {
        if (config.fp8_block128_trunk or rows < affine_int8_nax.MIN_M or pending == 0) return 0;
        const r: u64 = rows;
        const hidden: u64 = config.hidden_size;
        const q_lora: u64 = config.mla_q_lora_rank;
        const kda_width: u64 = @as(u64, config.linear_num_value_heads) * config.linear_value_head_dim;
        const mla_v_width: u64 = @as(u64, config.num_attention_heads) * config.mla_v_head_dim;
        const ffn_down_k = @max(@as(u64, config.intermediate_size), @as(u64, config.moe_intermediate_size));
        // Common to every pending layer: shared attn input (x), shared FFN input (x), FFN down.
        const common_per_layer = affine_int8_nax.scratchBytesForGroup(r, hidden, 128) +|
            affine_int8_nax.scratchBytesForGroup(r, hidden, 128) +|
            affine_int8_nax.scratchBytesForGroup(r, ffn_down_k, 128);
        // MLA layer adds qr (q_lora) and mla o_proj (mla_v_width); KDA layer adds kda o_proj (kda_width).
        const mla_extra = affine_int8_nax.scratchBytesForGroup(r, q_lora, 128) +|
            affine_int8_nax.scratchBytesForGroup(r, mla_v_width, 128);
        const kda_extra = affine_int8_nax.scratchBytesForGroup(r, kda_width, 128);
        const p32 = std.math.cast(u32, pending) orelse return error.Overflow;
        const mla_pending: u64 = if (p32 <= config.num_hidden_layers)
            glmMlaLayersPending(config, p32)
        else blk: {
            var total: u64 = 0;
            for (0..config.num_hidden_layers) |i| total += @intFromBool(!config.isLinearLayer(@intCast(i)));
            break :blk total;
        };
        const kda_pending: u64 = pending - mla_pending;
        const attn_extra: u64 = if (mla_extra >= kda_extra)
            try std.math.add(u64, try std.math.mul(u64, mla_extra, mla_pending), try std.math.mul(u64, kda_extra, kda_pending))
        else
            try std.math.mul(u64, kda_extra, pending);
        return try std.math.add(u64, try std.math.mul(u64, common_per_layer, pending), attn_extra);
    }
    return try @import("glm5_a6_dense_once.zig").transientBudget(rows, pending);
}

/// Live BF16 intermediate activation bytes eliminated across `pending` in-flight prefill layers
/// by Wave-3 producer -> `int8` fusion (clamped `SwiGLU -> int8` before dense/shared/routed down_proj,
/// `KDA norm-gate -> int8` before KDA `o_proj`, and `RMSNorm -> int8` before MLA `qb`/`iq`).
/// Returns 0 on non-NAX hardware, under reference/teacher fallbacks, or below INT8 NAX row floors.
pub fn glm5ProducerFusionSavedBytes(config: *const model_mod.ModelConfig, rows: u64, pending: u64) u64 {
    if (rows == 0 or pending == 0) return 0;
    const p32 = std.math.cast(u32, pending) orelse return 0;
    const mla_pending: u64 = if (p32 <= config.num_hidden_layers)
        glmMlaLayersPending(config, p32)
    else blk: {
        var total: u64 = 0;
        for (0..config.num_hidden_layers) |i| total += @intFromBool(!config.isLinearLayer(@intCast(i)));
        break :blk total;
    };
    const kda_pending: u64 = pending -| mla_pending;
    const kda_width: u64 = @as(u64, config.linear_num_value_heads) *| config.linear_value_head_dim;
    const q_lora: u64 = config.mla_q_lora_rank;
    const ffn_k: u64 = if (config.moe_intermediate_size > 0 and config.intermediate_size > 0)
        @min(@as(u64, config.moe_intermediate_size), @as(u64, config.intermediate_size))
    else
        @max(@as(u64, config.moe_intermediate_size), @as(u64, config.intermediate_size));

    if (config.fp8_block128_trunk) {
        const fp8_int8_nax = @import("../fp8_int8_nax.zig");
        const prefill_plan = @import("../prefill_plan.zig");
        const rows_usize = std.math.cast(usize, rows) orelse return 0;
        const tail_rows_usize = rows_usize +| prefill_plan.TAIL_MERGE_MAX;
        if (fp8_block.reference_route or glm5_model.reference_numerics or glm5_model.teacher or
            !fp8_int8_nax.takesBlock(rows_usize) or !fp8_int8_nax.takesBlock(tail_rows_usize))
        {
            return 0;
        }
        var saved: u64 = pending *| rows *| ffn_k *| 2;
        saved +|= kda_pending *| rows *| kda_width *| 2;
        saved +|= mla_pending *| rows *| q_lora *| 2;
        if (config.expert_layout == .fp8_individual and
            config.num_experts > 0 and config.num_experts_per_tok > 0 and config.moe_intermediate_size > 0)
        {
            const routed_rows = rows_usize *| config.num_experts_per_tok;
            const tail_routed_rows = tail_rows_usize *| config.num_experts_per_tok;
            if (fp8_int8_nax.takesBlockGather(routed_rows, config.num_experts, true) and
                fp8_int8_nax.takesBlockGather(tail_routed_rows, config.num_experts, true))
            {
                const pool = @import("../tensor/pool_class.zig").poolBytes;
                const bf16_act: u64 = @as(u64, routed_rows) *| @as(u64, config.moe_intermediate_size) *| 2;
                // Net out the replacement INT8 activation (`qa_act`, grouped_pad=+16) + shared `offsets`
                // since `glmFp8DequantScratchBytes` does not separately bill routed-MoE `qa_act`.
                const qa_act: u64 = fp8_int8_nax.scratchBytesBlock(@as(u64, routed_rows) +| 16, config.moe_intermediate_size) +|
                    pool((@as(u64, config.num_experts) +| 1) *| 4);
                saved +|= pending *| (bf16_act -| qa_act);
            }
        }
        return saved;
    }

    if (!glm5_model.int8NaxEnabled() or rows < affine_int8_nax.MIN_M) return 0;
    var saved: u64 = pending *| rows *| ffn_k *| 2;
    saved +|= kda_pending *| rows *| kda_width *| 2;
    saved +|= mla_pending *| rows *| q_lora *| 2;
    return saved;
}

/// Native MLA fuses attention and bounds index scores internally. It stores no
/// per-head K/V, affine rebuild, QSA score bank or generic SSM checkpoints.
pub fn glm5TransientBytes(config: *const model_mod.ModelConfig, seq: u64, chunk: u64, kv_bits: u64) u64 {
    const rows = @min(chunk, @max(seq, 1));
    const width = @as(u64, config.linear_num_value_heads) * config.linear_value_head_dim;
    const per_row = @as(u64, config.hidden_size) * 64 + width * 64 +
        @as(u64, config.num_experts_per_tok) * (@as(u64, config.moe_intermediate_size) * 8 + @as(u64, config.hidden_size) * 4);
    // A growing latent/pool layer retains its old allocation through evaluation.
    const latent_row = bills_policy.kvBytesPerTokenAtBits(@as(u64, config.mla_kv_lora_rank) * 2, kv_bits);
    const grow = seq * (latent_row + @as(u64, config.indexer_head_dim) * 2 / @max(config.indexer_compress_ratio, 1));
    const pending = 2; // glm5_forward.Request.prefill_sync_layers
    const mla_pending = glmMlaLayersPending(config, pending);
    const n = std.math.cast(usize, rows) orelse return std.math.maxInt(u64);
    const quant_scratch: u64 = if (kv_bits < 16) @import("glm5_latent.zig").scratchBytes(config.mla_kv_lora_rank, n, mla_pending, @intCast(kv_bits)) else 0;
    const native = (glm5AffinePrefillTransientBytes(config, n, pending) catch return std.math.maxInt(u64)) +|
        (@import("glm5_mla_prefill_batch.zig").transientBudget(n, mla_pending) catch return std.math.maxInt(u64)) +|
        (@import("glm5_attention_nax_packed.zig").transientBudget(n, mla_pending) catch return std.math.maxInt(u64)) +|
        (@import("glm5_attention.zig").packedCadenceTransientBudget(n, mla_pending) catch return std.math.maxInt(u64)) +|
        (@import("glm5_indexpool_nax.zig").transientBudget(n, mla_pending) catch return std.math.maxInt(u64)) +|
        (@import("glm5_kda_prefill_cluster.zig").transientBudget(n, pending) catch return std.math.maxInt(u64)) +|
        (@import("glm5_attention_decode_batch.zig").transientBudget(4) catch return std.math.maxInt(u64));
    const dflash = if (config.dflash.loaded) glmDflashRequestBytes(config, rows) else 0;
    const attention = @import("glm5_attention.zig");
    const history = std.math.cast(usize, seq) orelse return std.math.maxInt(u64);
    const selection = @max(attention.score_scratch_bytes, attention.selectionScratchBytes(history) catch return std.math.maxInt(u64));
    const act_bytes = (rows *| per_row) -| glm5ProducerFusionSavedBytes(config, rows, pending);
    return act_bytes +| grow +| quant_scratch +| bills_policy.slotRingBytes(config, 16) +| native +| dflash +| glmFp8DequantScratchBytes(config, rows, pending) +|
        selection +| attention.attention_scratch_bytes +| bills_mlx.PREFILL_RUNTIME_FLOOR_BYTES;
}

/// Raw-FP8 prefill route retains BF16 dequant scratch (or zero-copy INT8 activation scratch when
/// `fp8_int8_nax` serves both the chunk width and any tail-merged chunk) until the pending layer
/// graph is evaluated. Decode uses its direct GEMV, with none.
pub fn glmFp8DequantScratchBytes(config: *const model_mod.ModelConfig, rows: u64, pending_layers: u64) u64 {
    if (!config.fp8_block128_trunk or rows <= @as(u64, @intCast(fp8_block.gemv_max_rows))) return 0;
    const fp8_int8_nax = @import("../fp8_int8_nax.zig");
    const prefill_plan = @import("../prefill_plan.zig");
    const hidden: u64 = config.hidden_size;
    const rows_usize = std.math.cast(usize, rows) orelse std.math.maxInt(usize);
    const tail_rows_usize = rows_usize +| prefill_plan.TAIL_MERGE_MAX;
    if (!fp8_block.reference_route and !glm5_model.reference_numerics and !glm5_model.teacher and
        fp8_int8_nax.takesBlock(rows_usize) and fp8_int8_nax.takesBlock(tail_rows_usize))
    {
        const mla_v_width: u64 = @as(u64, config.num_attention_heads) *| config.mla_v_head_dim;
        const kda_d: u64 = config.linear_key_head_dim;
        const kda_width: u64 = @as(u64, config.linear_num_value_heads) *| kda_d;
        const s_hidden = fp8_int8_nax.scratchBytesBlock(rows, hidden);
        // Shared-input FP8 quantization (`applyShared`) and fused producers (`RMSNorm/SwiGLU/KDA-post -> int8`):
        // KDA shares `x` across q/k/v (1x) while fa/beta/ga remain 3 separate projections on FP8 (4x total),
        // MLA shares `x` across qa/kva/ik/iw (1x) and `qr` across qb/iq (1x), and FFN shares `fx` across gate/up (1x).
        const kda_attn: u64 = if (kda_width > 0)
            4 *| s_hidden +|
                (if (kda_d > 0) 2 *| fp8_int8_nax.scratchBytesBlock(rows, kda_d) else 0) +|
                fp8_int8_nax.scratchBytesBlock(rows, kda_width)
        else
            0;
        const mla_attn: u64 = if (mla_v_width > 0)
            s_hidden +|
                (if (config.mla_q_lora_rank > 0) fp8_int8_nax.scratchBytesBlock(rows, config.mla_q_lora_rank) else 0) +|
                fp8_int8_nax.scratchBytesBlock(rows, mla_v_width)
        else
            0;
        const dense_ffn: u64 = if (config.intermediate_size > 0)
            s_hidden +| fp8_int8_nax.scratchBytesBlock(rows, config.intermediate_size)
        else
            0;
        const shared_ffn: u64 = if (config.moe_intermediate_size > 0)
            s_hidden +| fp8_int8_nax.scratchBytesBlock(rows, config.moe_intermediate_size)
        else
            0;
        const p32 = std.math.cast(u32, pending_layers) orelse return std.math.maxInt(u64);
        const mla_pending: u64 = if (p32 <= config.num_hidden_layers)
            glmMlaLayersPending(config, p32)
        else blk: {
            var total: u64 = 0;
            for (0..config.num_hidden_layers) |i| total += @intFromBool(!config.isLinearLayer(@intCast(i)));
            break :blk total;
        };
        const kda_pending: u64 = pending_layers -| mla_pending;
        const attn_total: u64 = if (mla_attn >= kda_attn)
            mla_attn *| mla_pending +| kda_attn *| kda_pending
        else
            kda_attn *| pending_layers;
        return attn_total +| @max(dense_ffn, shared_ffn) *| pending_layers;
    }
    const dense = 3 *| hidden *| config.intermediate_size;
    const shared = 3 *| hidden *| config.moe_intermediate_size;
    const mla = @as(u64, config.mla_q_lora_rank) *| (hidden +| @as(u64, config.num_attention_heads) *| config.mla_qk_nope_head_dim) +|
        @as(u64, config.mla_kv_lora_rank) *| hidden +| hidden *| config.num_attention_heads *| config.mla_v_head_dim +| shared;
    return @max(dense, mla) *| 2 *| pending_layers;
}

/// Dense sliding assistant window, capture/encoder/projection rows, target
/// replay states and the native verifier's bounded MLA work. Model weights
/// are already resident and are never charged again per request.
pub fn glmDflashRequestBytes(config: *const model_mod.ModelConfig, chunk: u64) u64 {
    if (!config.dflash.loaded) return 0;
    return config.dflash.window_bytes *| 4 +|
        config.dflash.capture_bytes_per_token *| chunk +|
        config.ssmCheckpointBytes() *| 3 +|
        @import("glm5_dflash_memory.zig").limit_bytes +| 64 * 1024 * 1024;
}

/// The checkpoints a GLM prefill of `seq` tokens takes after restoring `matched`: the one schedule the generator runs.
pub fn glmPrefillSchedule(seq: u64, matched: u64, cap: u32) glm5_generate.GlmCaptureSchedule {
    const offset: usize = @intCast(@min(matched, seq));
    return glm5_generate.glmCaptureSchedule(glm5_generate.glm_capture_stride, cap, offset, @as(usize, @intCast(seq)) - offset);
}

/// GLM's twin: held from the closer to the commit beside the checkpoints the commit lists, only for a request that keeps any.
pub fn glmThoughtPointBytes(config: *const model_mod.ModelConfig, warm: bills_policy.WarmPrefix) u64 {
    if (!warm.thought or bills_policy.launchCheckpointStride(config) == 0 or warm.checkpoints == 0) return 0;
    return config.ssmCheckpointBytes();
}

/// What a GLM request holds for the prefix cache while it runs: its prefill's KDA checkpoints (at
/// most `warm.checkpoints`, plus the copy taken before each thin; a released prefill holds
/// `glm5_prefix.checkpoint_ram_held`) and the assistant window it keeps from prefill end.
pub fn glmPrefixStateBytes(config: *const model_mod.ModelConfig, seq: u64, warm: bills_policy.WarmPrefix) u64 {
    if (bills_policy.launchCheckpointStride(config) == 0) return 0;
    if (warm.checkpoints == 0) return 0;
    const window: u64 = if (config.dflash.loaded) config.dflash.window_bytes else 0;
    const peak = glmPrefillSchedule(seq, warm.matched_tokens, warm.checkpoints).peak;
    const held = @as(u64, if (warm.released) @min(peak, glm5_prefix.checkpoint_ram_held) else peak) * config.ssmCheckpointBytes();
    return held +| window;
}

/// What the finished request holds while its commit runs, beside its live cache: the MLA rows copied, the
/// checkpoints, the window and the SSD writer's staged flush. Only the RAM tier copies rows, at most its
/// budget (`HotPrefixCache.glmCommitLen`); the SSD flush reads the request's own (`glmDiskLen`).
pub fn glmCommitStateBytes(config: *const model_mod.ModelConfig, seq: u64, warm: bills_policy.WarmPrefix, kv_bits: u64) u64 {
    if (bills_policy.launchCheckpointStride(config) == 0 or warm.checkpoints == 0) return 0;
    const sched = glmPrefillSchedule(seq, warm.matched_tokens, warm.checkpoints);
    const rows = @as(u64, sched.newest) * bills_policy.sessionBytesPerToken(config, kv_bits);
    const bound = bills_policy.resolvedPrefixCacheMemFor(config);
    const copied: u64 = if (!bills_policy.ramTierOn(config)) 0 else if (bound == 0) rows else @min(rows, bound);
    const window: u64 = if (config.dflash.loaded) config.dflash.window_bytes else 0;
    const listed = @min(sched.events, warm.checkpoints);
    const kept = @as(u64, if (warm.released) @min(listed, glm5_prefix.checkpoint_ram_held) else listed) * config.ssmCheckpointBytes();
    return copied +| kept +| window;
}

/// PURE: a stored latent row's bytes in each part: kv8 or kv6 codes and their BF16 scales and biases (group 64), or the
/// one dense part of `itemsize`-byte values (`bits` 0).
pub fn latentPartBytes(width: u64, bits: u8, itemsize: u64) [3]u64 {
    if (bits == 0) return .{ width * itemsize, 0, 0 };
    return .{ width * bits / 8, width / 64 * 2, width / 64 * 2 };
}

/// Rows a DFlash2 request's verifier capacity holds past its reply's last (`glm5_dflash_reserve.reserve`).
pub const dflash_rows_past_end: u64 = 3;

/// The latent rows a native GLM request holds at its eventual length, a DFlash2 reservation's rows past the reply
/// included.
pub fn glmCacheRows(config: *const model_mod.ModelConfig, prompt_len: u64, max_tokens: u32, kv_bits: u64) u64 {
    const ctx = bills_mlx.getEffectiveContextLength(config);
    const past: u64 = if (config.dflash.loaded) dflash_rows_past_end else 0;
    const reserved = @max(prompt_len, @min(prompt_len +| max_tokens, ctx)) +| past;
    // Native appendRows steps the latent and the pooled index (a row per four) separately in 256 rows, the latent's
    // on MLX's pages.
    const parts = latentPartBytes(config.mla_kv_lora_rank, if (kv_bits >= 16) 0 else @intCast(kv_bits), 2);
    return @max((reserved +| 1023) / 1024 * 1024, @import("../mlx_pages.zig").pagedRows(reserved, &parts));
}

/// A native GLM request's latent and pooled-index capacity at its eventual length.
pub fn glmCacheBytes(config: *const model_mod.ModelConfig, prompt_len: u64, max_tokens: u32, kv_bits: u64) u64 {
    return bills_policy.sessionBytesPerToken(config, kv_bits) *| glmCacheRows(config, prompt_len, max_tokens, kv_bits);
}

// Hooks: bills leaf modules reach these through the arch's `bill` declaration; a hook returns null where it has no say.

pub fn requestBill(config: *const model_mod.ModelConfig, seq: u64, max_tokens: u32, kv_bits: u64, chunk: u64, warm: bills_policy.WarmPrefix) ?u64 {
    return (glmCacheBytes(config, seq, max_tokens, kv_bits) +| @max(
        glm5TransientBytes(config, seq, bills_ledger.requestForwardRows(config, seq, chunk, warm.matched_tokens), kv_bits) +| glmPrefixStateBytes(config, seq, warm),
        glmCommitStateBytes(config, seq, warm, kv_bits) +| glmThoughtPointBytes(config, warm),
    )) *| 5 / 4 +|
        (if (config.expert_streaming) config.expert_fill_peak_bytes else 0) +|
        bills_machine.cadenceInflightBytes(bills_machine.mlx_mb_per_buffer);
}

pub fn transientReserve(config: *const model_mod.ModelConfig, kv_bits: u64, chunk: u64, seq: u64) ?u64 {
    return glm5TransientBytes(config, seq, chunk, kv_bits);
}

pub fn sessionBytes(config: *const model_mod.ModelConfig, kv_bits: u64) ?u64 {
    return bills_policy.kvBytesPerTokenAtBits(config.kvBytesPerToken(), kv_bits) + config.qsaHistoryBytesPerToken();
}

pub fn slotRing(config: *const model_mod.ModelConfig, kv_bits: u64) ?u64 {
    _ = kv_bits;
    return config.qsaRingBytes() + config.ssmCheckpointBytes();
}

pub fn stateBilled(config: *const model_mod.ModelConfig) ?u64 {
    return config.qsaHistoryBytesPerToken();
}

pub fn retainedCheckpoints(config: *const model_mod.ModelConfig, seq: u64, matched: u64) ?u64 {
    return glmPrefillSchedule(seq, matched, glm5_prefix.checkpointMax(server_state.ssm_checkpoint_max)).peak * config.ssmCheckpointBytes();
}

pub fn commitBytes(config: *const model_mod.ModelConfig, prompt_len: usize, max_tokens: u32, kv_bits: u64, chunk: u64, mtp_on: bool, get_ctx: *const fn (*const model_mod.ModelConfig) u32) ?u64 {
    _ = chunk;
    _ = mtp_on;
    _ = get_ctx;
    return glmCacheBytes(config, prompt_len, max_tokens, kv_bits) +| bills_policy.slotRingBytes(config, kv_bits);
}

pub fn neutralChunkWidth(config: *const model_mod.ModelConfig) ?u32 {
    _ = config;
    return @import("glm5_forward.zig").prefill_chunk;
}

/// A load that starts at the width GLM's kernels are built for says so, instead of the memory-sized-down line.
pub fn prefillChunkLoadLine(config: *const model_mod.ModelConfig, buf: []u8, pinned: u32, launch: usize) ?[]const u8 {
    _ = config;
    if (pinned >= launch or pinned != @import("glm5_forward.zig").prefill_chunk) return null;
    return std.fmt.bufPrint(buf, "Prefill chunk: {d} tokens (GLM's numerics width; --prefill-chunk-max sets the most)\n", .{pinned}) catch null;
}

/// GLM warms T=1 and T=8, then resets; its KDA state, rings and first latent rows exist from then on.
pub fn loadWarmup(config: *const model_mod.ModelConfig, mtp_on: bool) ?u64 {
    _ = mtp_on;
    const gib: u64 = 1 << 30;
    return config.ssmCheckpointBytes() +| config.qsaRingBytes() +|
        (config.kvBytesPerToken() +| config.qsaHistoryBytesPerToken()) *| 1024 +| gib * 3 / 8;
}

/// GLM's admission evicts its RAM tier and prices each request's checkpoints instead.
pub fn cacheReserve(config: *const model_mod.ModelConfig) ?u64 {
    _ = config;
    return 0;
}

/// GLM's unnamed RAM tier: the last few turns, given back to a long prefill by admission.
/// Long reuse belongs on the SSD tier (`--prefix-cache-disk`).
pub const PREFIX_CACHE_MEM_DEFAULT: u64 = 1 << 30;

pub fn unnamedCacheAsk(config: *const model_mod.ModelConfig, requested: u64, explicit: bool) ?u64 {
    _ = config;
    if (!explicit and requested == server_state.PREFIX_CACHE_MEM_DEFAULT) return PREFIX_CACHE_MEM_DEFAULT;
    return null;
}

/// What a DFlash2 request may still allocate when it reserves its verifier capacity right after
/// prefill: its admission bill at the narrowest width (no width bills less) less what it holds.
pub fn dflashReserveBudget(config: *const model_mod.ModelConfig, seq: u64, max_tokens: u32, kv_bits: u64, held: u64) u64 {
    // `max_tokens` is already clamped to admission's context; the caller's config copy is not pinned to it.
    var sized = config.*;
    sized.pinned_context = @intCast(@min(seq +| max_tokens, std.math.maxInt(u32)));
    return bills_mlx.prefillNeededAtChunk(&sized, seq, max_tokens, kv_bits, 1, .{}) -| held;
}

test "GLM sizes its context with no cache reserve; its unnamed ask is its 1 GiB tier and a named one stands" {
    var glm = try model_parse.parseConfigFromJson(std.testing.allocator, @embedFile("../fixtures/glm5_config.json"));
    defer glm.deinit(std.testing.allocator);
    try std.testing.expectEqual(@as(u64, 0), bills_policy.ctxSizingCacheReserve(&glm));
    try std.testing.expectEqual(PREFIX_CACHE_MEM_DEFAULT, bills_policy.defaultPrefixCacheAskFor(&glm, server_state.PREFIX_CACHE_MEM_DEFAULT, false, 8 << 30));
    try std.testing.expectEqual(server_state.PREFIX_CACHE_MEM_DEFAULT, bills_policy.defaultPrefixCacheAskFor(&glm, server_state.PREFIX_CACHE_MEM_DEFAULT, true, 8 << 30));
    try std.testing.expectEqual(@as(u64, 6 << 30), bills_policy.defaultPrefixCacheAskFor(&glm, 6 << 30, true, 8 << 30));
}

test "a model whose SSD tier did not come up bills and budgets as with --prefix-cache-disk off" {
    const t = std.testing;
    var glm = try model_parse.parseConfigFromJson(t.allocator, @embedFile("../fixtures/glm5_config.json"));
    glm.dflash.loaded = true;
    glm.dflash.window_bytes = 5 * 8 * 128 * 4 * 2304;
    const saved = .{ server_state.ssm_checkpoint_stride, server_state.ssm_checkpoint_max };
    defer {
        server_state.ssm_checkpoint_stride = saved[0];
        server_state.ssm_checkpoint_max = saved[1];
    }
    server_state.ssm_checkpoint_stride = 256;
    server_state.ssm_checkpoint_max = 16;
    const warm: bills_policy.WarmPrefix = .{ .checkpoints = 4 };

    // RAM off: the SSD tier is the only retention, so with it GLM keeps checkpoints and without it none.
    const tiers = fixtures.TierGuard.pin(false, 20 << 30);
    defer tiers.restore();
    try t.expect(bills_policy.diskTierOn(&glm));
    const with_tier = glmCommitStateBytes(&glm, 65536, warm, 8);
    try t.expect(with_tier > 0);
    // Declined at load (no room, a failed init): the same answers as an explicit `--prefix-cache-disk off`.
    glm.prefix_cache.setDiskDeclined(true);
    try t.expect(!bills_policy.diskTierOn(&glm));
    server_state.prefix_cache_disk_flag = .{ .mode = .off, .bytes = 0, .source = .flag };
    glm.prefix_cache.setDiskDeclined(false);
    const off_flag = .{ glmCommitStateBytes(&glm, 65536, warm, 8), glmPrefixStateBytes(&glm, 65536, warm) };
    server_state.prefix_cache_disk_flag = .{ .mode = .cap, .bytes = 20 << 30, .source = .flag };
    glm.prefix_cache.setDiskDeclined(true);
    try t.expectEqual(off_flag[0], glmCommitStateBytes(&glm, 65536, warm, 8));
    try t.expectEqual(off_flag[1], glmPrefixStateBytes(&glm, 65536, warm));
    try t.expectEqual(@as(u64, 0), off_flag[0]);
    // The RAM sizing no longer takes the SSD-first arm for this model either; the probe config is Qwen's.
    if (!fixtures.archBuilt("qwen4")) return;
    var cfg = fixtures.qwen4DeployedTestConfig();
    const saved_over = prefix_cache_mod.ssd_first_override;
    defer prefix_cache_mod.ssd_first_override = saved_over;
    prefix_cache_mod.ssd_first_override = true;
    server_state.prefix_cache_mem_flag = .{ .enabled = true, .bytes = server_state.PREFIX_CACHE_MEM_DEFAULT, .source = .flag };
    var idle: u64 = 0;
    try t.expect(bills.ssdFirstBudgetForLoad(&cfg, 1 << 30, 100 << 30, 40 << 30, 4 << 30, 1 << 30, &idle, true) != null);
    cfg.prefix_cache.setDiskDeclined(true);
    try t.expect(bills.ssdFirstBudgetForLoad(&cfg, 1 << 30, 100 << 30, 40 << 30, 4 << 30, 1 << 30, &idle, true) == null);
}

test "GLM MLA prefill scratch is held by the MLA layers a pending window can contain" {
    const cfg = try fixtures.glmAssistantFixture();
    // Layers 3, 7, ..., 43: two consecutive layers never hold two of them.
    try std.testing.expectEqual(@as(u32, 1), glmMlaLayersPending(&cfg, 2));
    try std.testing.expectEqual(@as(u32, 2), glmMlaLayersPending(&cfg, 5));
    var adjacent = cfg;
    adjacent.full_attention_interval = 1;
    try std.testing.expectEqual(@as(u32, 2), glmMlaLayersPending(&adjacent, 2));
}

test "GLM serving DFlash2 bill includes the bounded window captures replay and scratch" {
    var cfg = try model_parse.parseConfigFromJson(std.testing.allocator, @embedFile("../fixtures/glm5_config.json"));
    try std.testing.expectEqual(@as(u64, 0), glmDflashRequestBytes(&cfg, 2048));
    cfg.dflash.loaded = true;
    cfg.dflash.window_bytes = 5 * 8 * 128 * 4 * 2304;
    cfg.dflash.capture_bytes_per_token = (5 * 4096 + 2 * 4096) * 2 + 5 * 8 * 128 * 4;
    const needed = glmDflashRequestBytes(&cfg, 2048);
    try std.testing.expect(needed >= cfg.dflash.window_bytes * 4 + 256 * 1024 * 1024);
    try std.testing.expect(needed >= cfg.ssmCheckpointBytes() * 3);
    try std.testing.expect(needed < 2 * 1024 * 1024 * 1024);
    try std.testing.expect(glmDflashRequestBytes(&cfg, 1024) < needed);
}

test "GLM prefill transient bill follows the latent width: kv6 sheds 128 bytes per latent row against kv8" {
    const cfg = try model_parse.parseConfigFromJson(std.testing.allocator, @embedFile("../fixtures/glm5_config.json"));
    const seq: u64 = 4096;
    const chunk: u64 = 2048;
    const kv8 = glm5TransientBytes(&cfg, seq, chunk, 8);
    const kv6 = glm5TransientBytes(&cfg, seq, chunk, 6);
    const pending: u64 = glmMlaLayersPending(&cfg, 2);
    try std.testing.expectEqual(seq * 128 + pending * chunk * 128, kv8 - kv6);
}

test "GLM raw FP8 scratch bills all pending projections only beyond direct decode" {
    const fp8_int8_nax = @import("../fp8_int8_nax.zig");
    const prev_ov = fp8_int8_nax.block_override;
    defer fp8_int8_nax.block_override = prev_ov;
    var cfg = try model_parse.parseConfigFromJson(std.testing.allocator, @embedFile("../fixtures/glm5_config.json"));
    try std.testing.expectEqual(@as(u64, 0), glmFp8DequantScratchBytes(&cfg, 2048, 2));
    cfg.fp8_block128_trunk = true;
    try std.testing.expectEqual(@as(u64, 0), glmFp8DequantScratchBytes(&cfg, @intCast(fp8_block.gemv_max_rows), 2));
    fp8_int8_nax.block_override = false;
    try std.testing.expectEqual(@as(u64, 576 * 1024 * 1024), glmFp8DequantScratchBytes(&cfg, 2048, 2));
    try std.testing.expectEqual(glmFp8DequantScratchBytes(&cfg, 17, 1) * 2, glmFp8DequantScratchBytes(&cfg, 2048, 2));
}

test "GLM billed checkpoint peak equals the checkpoints its prefill captures, whatever stride is configured" {
    var cfg = try model_parse.parseConfigFromJson(std.testing.allocator, @embedFile("../fixtures/glm5_config.json"));
    cfg.dflash.loaded = false;
    const saved = .{ server_state.ssm_checkpoint_stride, server_state.prefix_cache_disk_flag, server_state.prefix_cache_mem_flag };
    defer {
        server_state.ssm_checkpoint_stride = saved[0];
        server_state.prefix_cache_disk_flag = saved[1];
        server_state.prefix_cache_mem_flag = saved[2];
    }
    server_state.prefix_cache_disk_flag = .{ .mode = .off, .bytes = 0, .source = .flag };
    server_state.prefix_cache_mem_flag = .{ .enabled = true, .bytes = server_state.PREFIX_CACHE_MEM_DEFAULT, .source = .flag };
    const per_cp = cfg.ssmCheckpointBytes();
    const Case = struct { seq: u64, matched: u64 };
    const cases = [_]Case{
        .{ .seq = 16, .matched = 0 },      .{ .seq = 31, .matched = 0 },        .{ .seq = 40, .matched = 0 },
        .{ .seq = 2049, .matched = 0 },    .{ .seq = 5000, .matched = 0 },      .{ .seq = 18432, .matched = 0 },
        .{ .seq = 70000, .matched = 0 },   .{ .seq = 65536, .matched = 61440 }, .{ .seq = 18432, .matched = 16384 },
        .{ .seq = 9000, .matched = 8188 }, .{ .seq = 9100, .matched = 8188 },
    };
    for ([_]u32{ 256, 2048, 8192, 65536 }) |stride| {
        server_state.ssm_checkpoint_stride = stride;
        for (cases) |c| for (0..9) |cap_usize| {
            const cap: u32 = @intCast(cap_usize);
            const oracle = glm5_generate.glmCaptureOracle(glm5_generate.glm_checkpoint_stride, glm5_generate.glm_capture_stride, cap, c.matched, c.seq - c.matched, 2048);
            const billed = glmPrefixStateBytes(&cfg, c.seq, .{ .matched_tokens = c.matched, .checkpoints = cap });
            const want: u64 = if (cap == 0) 0 else @as(u64, oracle.peak) * per_cp;
            std.testing.expectEqual(want, billed) catch |e| {
                std.debug.print("stride {d} seq {d} matched {d} cap {d}: billed {d} cps, captured {d}\n", .{ stride, c.seq, c.matched, cap, billed / per_cp, want / per_cp });
                return e;
            };
            // A prefill that releases landed states holds the newest two, or all it captures if fewer.
            const released = glmPrefixStateBytes(&cfg, c.seq, .{ .matched_tokens = c.matched, .checkpoints = cap, .released = true });
            try std.testing.expectEqual(@min(want, 2 * per_cp), released);
        };
    }
}

test "GLM SSD-only bills its checkpoints and window, no writer term (the shared admission headroom has it), and sizes no cache" {
    var cfg = try model_parse.parseConfigFromJson(std.testing.allocator, @embedFile("../fixtures/glm5_config.json"));
    cfg.dflash.loaded = true;
    cfg.dflash.window_bytes = 5 * 8 * 128 * 4 * 2304;
    const saved = .{ server_state.ssm_checkpoint_stride, server_state.ssm_checkpoint_max, server_state.prefix_cache_disk_flag, server_state.prefix_cache_mem_flag };
    defer {
        server_state.ssm_checkpoint_stride = saved[0];
        server_state.ssm_checkpoint_max = saved[1];
        server_state.prefix_cache_disk_flag = saved[2];
        server_state.prefix_cache_mem_flag = saved[3];
    }
    server_state.ssm_checkpoint_stride = 256;
    server_state.ssm_checkpoint_max = 16;
    server_state.prefix_cache_disk_flag = .{ .mode = .off, .bytes = 0, .source = .flag };
    server_state.prefix_cache_mem_flag = .{ .enabled = false, .bytes = 0, .source = .flag };
    const sizer_off = bills_mlx.prefillTransientReserve(&cfg, 8, 2048);
    server_state.prefix_cache_disk_flag = .{ .mode = .cap, .bytes = 12 << 30, .source = .flag };
    server_state.prefix_cache_mem_flag = .{ .enabled = false, .bytes = 0, .source = .flag };
    const held = @as(u64, glmPrefillSchedule(65536, 0, glm5_prefix.checkpointMax(16)).peak) * cfg.ssmCheckpointBytes() + cfg.dflash.window_bytes;
    try std.testing.expectEqual(held, glmPrefixStateBytes(&cfg, 65536, .{ .checkpoints = glm5_prefix.checkpointMax(16) }));
    try std.testing.expectEqual(@as(u64, 0), glmPrefixStateBytes(&cfg, 65536, .{}));
    try std.testing.expectEqual(@as(u64, 0), bills_policy.ctxSizingCacheReserve(&cfg));
    try std.testing.expectEqual(@as(u64, 0), bills_policy.resolvedPrefixCacheMemFor(&cfg));
    try std.testing.expectEqual(sizer_off, bills_mlx.prefillTransientReserve(&cfg, 8, 2048));
}

test "bill pin: the checkpoint and thought-point terms" {
    try fixtures.pinConfigs("checkpointTerms", &.{
        115458048,  0,         0,         0,         0,         0,         0,          0,
        115458048,  115458048, 115458048, 0,         0,         0,         0,          0,
        0,          0,         115458048, 115458048, 346374144, 0,         0,          0,
        0,          0,         0,         0,         230916096, 230916096, 346374144,  0,
        0,          0,         0,         0,         0,         0,         230916096,  230916096,
        0,          0,         0,         0,         0,         0,         115458048,  115458048,
        3,          0,         0,         0,         0,         0,         0,          0,
        0,          0,         0,         0,         0,         0,         0,          0,
        0,          0,         0,         0,         0,         0,         0,          0,
        0,          0,         0,         0,         0,         0,         0,          0,
        0,          0,         0,         0,         0,         0,         0,          0,
        0,          0,         0,         0,         0,         0,         0,          0,
        0,          0,         147619840, 0,         0,         0,         0,          0,
        0,          0,         147619840, 147619840, 147619840, 0,         0,          0,
        0,          0,         0,         0,         147619840, 147619840, 1328578560, 0,
        0,          0,         0,         0,         0,         0,         295239680,  295239680,
        1328578560, 0,         0,         0,         0,         0,         0,          0,
        295239680,  295239680, 0,         0,         0,         0,         0,          0,
        0,          147619840, 0,         0,         67487440,  0,         0,          0,
        0,          0,         0,         0,         0,         0,         67487440,   0,
        0,          0,         0,         0,         0,         0,         0,          0,
        169837440,  0,         0,         0,         0,         0,         0,          0,
        0,          0,         169837440, 0,         0,         0,         0,          0,
        0,          0,         0,         0,         0,         0,         0,          0,
        0,          0,         0,         0,
    }, struct {
        fn run(c: *const PinCfg, g: *fixtures.PinGot) void {
            for ([_]u64{ 5000, 120_000 }) |seq| for ([_]u64{ 0, 3000 }) |matched| {
                g.add(bills_ledger.retainedSsmCheckpointBytes(c, seq, matched, 2048));
                g.add(bills.checkpointReserve(c, seq, 2048));
                for (fixtures.pinWarms()) |w| {
                    g.add(glmPrefixStateBytes(c, seq, w));
                    g.add(glmCommitStateBytes(c, seq, w, 8));
                }
            };
            for (fixtures.pinWarms()) |w| {
                g.add(bills_policy.thoughtPointBytes(c, w));
                g.add(glmThoughtPointBytes(c, w));
            }
            g.add(bills_policy.ssmResidentCap(c));
        }
    }.run);
}

test "bill pin: the GLM terms" {
    try fixtures.pinConfigsRagged("glmTerms", &.{
        1,          0,         0,          0, 0, 0,          0,        2,
        0,          0,         0,          0, 0, 0,          1,        0,
        0,          0,         0,          0, 0, 3251384576, 61636608, 1120247784,
        3250570240, 110297088, 1181447424, 2, 0, 0,          0,        0,
        0,          0,
    }, .{ 7, 7, 13, 7 }, struct {
        fn run(c: *const PinCfg, g: *fixtures.PinGot) void {
            g.add(glmMlaLayersPending(c, 2));
            for ([_]u64{ 1, 5000 }) |rows| {
                g.add(glmFp8DequantScratchBytes(c, rows, 2));
                g.add(glmDflashRequestBytes(c, rows));
                g.add(bills_mlx.dflashRequestBytes(c, rows));
            }
            if (arch_config.isOf(c, "glm5")) {
                for (fixtures.pin_bits) |b| {
                    g.add(glm5TransientBytes(c, 5000, 2048, b));
                    g.add(glmCacheBytes(c, 5000, 4096, b));
                    g.add(dflashReserveBudget(c, 5000, 4096, b, 1 << 20));
                }
            }
        }
    }.run);
}

test "glm5: chunkCeiling caps at 2048 (glm5_forward.prefill_chunk) and refuses prefill_chunk_min = 4096" {
    const a = std.testing.allocator;
    const settings_resolve = @import("../settings_resolve.zig");
    const arch_flags = @import("../arch/flags.zig");
    const model_settings = @import("../model_settings.zig");
    const saved = settings_resolve.launch;
    defer settings_resolve.launch = saved;
    settings_resolve.launch = .{};

    const json = arch_config.fixtureConfig("glm5") orelse return error.MissingGlm5Fixture;
    var cfg = try model_parse.parseConfigFromJson(a, json);
    defer cfg.deinit(a);

    try std.testing.expectEqual(@as(u32, 2048), settings_resolve.chunkCeiling(&cfg));
    try std.testing.expectEqual(@as(?u32, 2048), neutralChunkWidth(&cfg));

    // prefill_chunk_min = 4096 must be refused cleanly by chunkBounds (min_above_arch_ceiling), not at load time.
    cfg.overrides.prefill_chunk_min = 4096;
    const refused = settings_resolve.chunkBounds(&cfg);
    try std.testing.expect(refused == .refused);
    try std.testing.expect(refused.refused == .min_above_arch_ceiling);
    try std.testing.expectEqual(@as(u32, 2048), refused.refused.min_above_arch_ceiling.ceiling);
    try std.testing.expectEqual(@as(u32, 4096), refused.refused.min_above_arch_ceiling.min);

    // prefill_chunk_min = 2048 is accepted cleanly.
    cfg.overrides.prefill_chunk_min = 2048;
    const accepted = settings_resolve.chunkBounds(&cfg);
    try std.testing.expect(accepted == .bounds);
    try std.testing.expectEqual(@as(u32, 2048), accepted.bounds.min);
    try std.testing.expectEqual(@as(u32, 2048), accepted.bounds.max);

    // WebUI / model-settings.json validation agrees on prefill_chunk_ceiling == 2048.
    var buf: [200]u8 = undefined;
    const fit = arch_flags.settingsFit(&cfg);
    try std.testing.expectEqual(@as(u32, 2048), fit.prefill_chunk_ceiling);
    const edit_refusal = model_settings.refuseEdits(fit, null, &.{.{ .key = "prefill_chunk_min", .value = .{ .integer = 4096 } }}, &buf);
    try std.testing.expect(edit_refusal != null);
    try std.testing.expectEqualStrings("prefill_chunk_min", edit_refusal.?.key);
    try std.testing.expect(model_settings.refuseEdits(fit, null, &.{.{ .key = "prefill_chunk_min", .value = .{ .integer = 2048 } }}, &buf) == null);
}
