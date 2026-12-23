//! Step-5 (`step5_vl` / `step5`) standalone forward-compute compilation unit (`step5_forward.o`)
//! under `-Dunits=true`.
//!
//! Owns the 16 lower compute/forward/kernel/vision/mtp/store/offload/layer-major files
//! (`step5_embed`, `step5_norm`, `step5_rope`, `step5_route`, `step5_kv`, `step5_expert_mv`,
//! `step5_index`, `step5_attn`, `step5_forward`, `step5_vision`, `step5_mtp`, `step5_stq`,
//! `step5_model`, `step5_store`, `step5_offload`, `step5_layer_major`), exporting hidden
//! C-ABI `sushi_step5_forward_*` and `sushi_step5_policy_*` symbols consumed by `step5.o`.
pub const sushi_unit = .step5_forward;

comptime {
    @import("forward_exports.zig").exportAll();
}
