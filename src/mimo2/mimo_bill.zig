//! MiMo's own terms of the bill: the batched decode rows, the FP8 dequant scratch and the load warmup.
const std = @import("std");
const mimo_config = @import("mimo_config.zig");
const model_mod = @import("../model.zig");
const bills_mlx = @import("../billing/legacy_mlx.zig");
const fp8_block = @import("../fp8_block.zig");
const mimo_mtp = @import("mimo_mtp.zig");
const mtp_mod = @import("../mtp.zig");
const slot_admission = @import("../slot_admission.zig");
const mimo_forward = @import("mimo_forward.zig");

// Hooks: bills.zig reaches these through the arch's `bill` declaration; a hook returns null where it has no say.

/// The 2-bit lm_head copy a source trunk keeps, resident or streamed.
pub fn coarseHead(config: *const model_mod.ModelConfig) ?u64 {
    if (!mimo_config.usesSourceTrunk(config) or mimo_mtp.rerankBits() == 0) return 0;
    return mtp_mod.rerankCoarseBytes(@intCast(config.vocab_size), @intCast(config.hidden_size), mimo_mtp.rerankBits());
}

/// The head's rings and catch-up rows.
pub fn headRings(config: *const model_mod.ModelConfig) ?u64 {
    return mimo_mtp.State.billedBytes(config);
}

/// What the other rows of a batched decode hold beside this slot's tick: each row rebuilds one global layer
/// dense below the packed arms' floor, where a solo tick's rebuild was alone. Zero where decode does not batch.
pub fn decodeRows(config: *const model_mod.ModelConfig) ?u64 {
    if (!mimo_config.supportsBatchedDecode(config)) return 0;
    const keys = mimo_forward.mimoGlobalDecodeRebuildMaxKeys();
    var widest: u64 = 0;
    var li: u32 = 0;
    while (li < config.num_hidden_layers) : (li += 1) {
        if (config.isKvPerTokenLayer(li)) widest = @max(widest, config.layerKvBytes(li));
    }
    return @as(u64, slot_admission.batchGroupCap(config) - 1) *| keys *| widest;
}

/// The bf16 copy `fp8_block.project` dequantizes a source FP8 linear into when a forward is wider than its GEMV:
/// the widest linear's, and one more for the copy MLX's buffer cache still holds when the next linear dequantizes.
/// On NAX with Wave-3 producer fusion (`SwiGLU -> int8`, `RMSNorm/Add+RMSNorm -> int8`), dense FFN and QKV replace
/// their live BF16 intermediates (~1.03 B/elem vs 2.0 + 1.03 B/elem), leaving only unfused `o_proj` holding INT8
/// scratch beside a live BF16 activation.
pub fn fp8Scratch(config: *const model_mod.ModelConfig, fwd: u64) ?u64 {
    if (!mimo_config.usesSourceTrunk(config) or fwd <= @as(u64, @intCast(fp8_block.gemv_max_rows))) return 0;
    const fp8_int8_nax = @import("../fp8_int8_nax.zig");
    const prefill_plan = @import("../prefill_plan.zig");
    const fwd_usize = std.math.cast(usize, fwd) orelse std.math.maxInt(usize);
    if (!fp8_block.reference_route and
        fp8_int8_nax.takesBlock(fwd_usize) and
        fp8_int8_nax.takesBlock(fwd_usize +| prefill_plan.TAIL_MERGE_MAX))
    {
        var widest_unfused: u64 = config.hidden_size;
        for (0..config.num_hidden_layers) |i| {
            const l: u32 = @intCast(i);
            const o_in: u64 = @as(u64, config.layerNumHeads(l)) *| config.layerVHeadDim(l);
            widest_unfused = @max(widest_unfused, o_in);
        }
        return fp8_int8_nax.scratchBytesBlock(fwd, widest_unfused);
    }
    var widest: u64 = config.intermediate_size;
    for (0..config.num_hidden_layers) |i| {
        const l: u32 = @intCast(i);
        const qkv: u64 = @as(u64, config.layerNumHeads(l)) * config.layerHeadDim(l) +
            @as(u64, config.layerKVHeads(l)) * (config.layerHeadDim(l) + config.layerVHeadDim(l));
        widest = @max(widest, qkv);
    }
    return 2 *| widest *| config.hidden_size *| 2;
}

pub fn loadWarmup(config: *const model_mod.ModelConfig, mtp_on: bool) ?u64 {
    _ = config;
    _ = mtp_on;
    return (1 << 30) / 4;
}

test "the bill's dense-rebuild key count is the MiMo decode arms' floor" {
    try std.testing.expectEqual(bills_mlx.DECODE_REBUILD_KEYS_MAX, mimo_forward.mimoGlobalDecodeRebuildMaxKeys());
}
