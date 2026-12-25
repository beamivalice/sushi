//! Hy4.1-Flash (`hy_v4_flash`) standalone forward-compute compilation unit (`hy4flash_forward.o`)
//! under `-Dunits=true`.
//!
//! Owns the lower compute/forward/kernel/weight/DFly2.1/vision files and exports hidden C-ABI
//! `sushi_hy4flash_forward_*` and `sushi_hy4flash_policy_*` symbols consumed by `hy4flash.o`.
pub const sushi_unit = .hy4flash_forward;

comptime {
    @import("forward_exports.zig").exportAll();
}
