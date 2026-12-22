//! Pure prefill chunk ceiling formula (`boundedPrefillChunk`), shared by
//! `settings_resolve.zig` and `prefill_plan.zig` without a cycle between them.
const setting_source = @import("setting_source.zig");
const attn_kernels = @import("attn_kernels.zig");

/// One layer's materialized-score budget for unfused-SDPA prefill.
pub const PREFILL_SCORES_BUDGET_BYTES: u64 = 4 << 30;

/// Lower bound for the auto-capped prefill chunk; also its rounding grain.
pub const PREFILL_CHUNK_FLOOR: usize = 512;

pub const max_chunk_rung: u32 = setting_source.static_chunk_rungs[0];

pub fn boundedPrefillChunk(base_chunk: usize, score_head_dim: u32, n_heads: u32, total_ctx: usize, sliding_band_arch: bool, is_moe: bool, long_ctx_gated: bool) usize {
    const head_dim = score_head_dim;
    if (head_dim <= 128 or n_heads == 0 or total_ctx == 0) return base_chunk;
    if (head_dim == 192 and attn_kernels.prefillHeadDimFused(head_dim)) {
        return @min(base_chunk, @as(usize, 4096));
    }
    if (head_dim == 256 and !sliding_band_arch and attn_kernels.fused256CausalMode() == .all) {
        return @min(base_chunk, if (is_moe and !long_ctx_gated) @as(usize, 4096) else @as(usize, max_chunk_rung));
    }
    const causal_cap: usize = if (sliding_band_arch or head_dim != 256) base_chunk else @min(base_chunk, 2048);
    const per_row: u64 = @as(u64, n_heads) * @as(u64, total_ctx) * 2;
    const max_chunk: u64 = PREFILL_SCORES_BUDGET_BYTES / per_row;
    if (max_chunk >= causal_cap) return causal_cap;
    const floored = @max(
        @as(u64, PREFILL_CHUNK_FLOOR),
        max_chunk - (max_chunk % PREFILL_CHUNK_FLOOR),
    );
    return @intCast(@min(floored, @as(u64, causal_cap)));
}
