//! GLM's trunk-level drafter face behind Rank 1 `arch/drafter.zig`. Generator-level native
//! DFlash2 rounds live in `glm5_generate.zig` (`spec_rounds` in `glm5/arch.zig`) so
//! `arch/drafter.zig` stays strictly below `generate.zig`.
const mlx = @import("../mlx.zig");
const model_mod = @import("../model.zig");
const mtp_plan = @import("../mtp_plan.zig");
const sampler = @import("../sampler.zig");
const spec_kind = @import("../spec_kind.zig");
const trunk = @import("../trunk.zig");
const glm5_bill = @import("glm5_bill.zig");
const glm5_dflash_reserve = @import("glm5_dflash_reserve.zig");
const glm5_state = @import("glm5_state.zig");

pub const kinds = [_]spec_kind.Kind{.dflash2};

pub const inDirCacheValid = @import("glm5_dflash_cache.zig").cacheValid;
pub const shipped_subdir = @import("glm5_dflash_cache.zig").shipped_subdir;

pub fn glmDflashEligible(sampling: sampler.SamplingParams) bool {
    return !mtp_plan.specDecodeUnsupported(sampling) and sampling.think_bound == null;
}

/// The native model runs the rounds when it is loaded and the sampling allows speculation.
pub fn nativeEligible(xfm: *const trunk.Trunk, sampling: sampler.SamplingParams) bool {
    return glm5_state.modelOf(xfm) != null and glmDflashEligible(sampling);
}

/// Takes the verifier's MLA capacity right after prefill, inside the request's admission bill: no
/// round grows a buffer, and a later admission already sees the capacity as live memory.
pub fn reserveNative(
    config: *const model_mod.ModelConfig,
    ctx: trunk.ForwardCtx,
    assistant_cache: *const trunk.KVCache,
    max_tokens: u32,
    s: mlx.mlx_stream,
) !void {
    const request = glm5_state.requestOf(&ctx) orelse return error.GlmRequestMissing;
    const kv = ctx.cache.config;
    const kv_bits: u64 = if (kv.scheme == .off) 16 else kv.bits;
    const held = request.residentBytes() +| assistant_cache.residentBytes();
    const budget = glm5_bill.dflashReserveBudget(config, request.offset, max_tokens, kv_bits, held);
    _ = try glm5_dflash_reserve.reserve(request, request.offset + max_tokens + glm5_bill.dflash_rows_past_end, budget, s);
}
