//! Unlimited-SVG memory bill hooks (standard KV + DeepEncoder scratch; no latent/SSM state).
const model = @import("../model.zig");

pub fn prefillScratchBytes(config: *const model.ModelConfig, rows: usize) u64 {
    const own = config.unlimited_svg orelse return 0;
    const r: u64 = rows;
    const hidden: u64 = own.hidden_size;
    // Conservative transient for 12L MHA + top-6 MoE prefill (~64 MiB at 1063 rows).
    const moe_act = r * own.num_experts_per_tok * own.moe_intermediate_size * 4;
    const attn_act = r * hidden * 8;
    return @max(moe_act, attn_act) + 32 * 1024 * 1024;
}
