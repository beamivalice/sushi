//! Mistral 5 (`mistral5` / `mistral_large5`) standalone forward-compute compilation unit
//! (`mistral5_forward.o`) under `-Dunits=true`.
//!
//! Owns the forward/kernel/weights/stream/vision/MTP/offload/load/calib compute implementation
//! files and exports hidden C-ABI `sushi_mistral5_forward_*` and `sushi_mistral5_policy_*`
//! symbols consumed by `mistral5.o` (`src/mistral5/unit.zig`).
pub const sushi_unit = .mistral5_forward;

comptime {
    @import("forward_exports.zig").exportAll();
}
