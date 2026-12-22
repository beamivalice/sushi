//! DeepSeek-V4.1 (`deepseek_v41`) standalone forward-compute compilation unit (`dsv41_forward.o`)
//! under `-Dunits=true`.
//!
//! Owns the 14 lower compute/forward/kernel/stream files (`dsv41_kernels`, `dsv41_weights`,
//! `dsv41_mla_joined`, `dsv41_mla`, `dsv41_moe`, `dsv41_model`, `dsv41_forward`, `dsv41_mode`,
//! `dsv41_snapshot`, `dsv41_projection`, `dsv41_stream`, `dsv41_macro`, `dsv41_packed_prefill`,
//! `dsv41_warm`) and the 8 lower `SharedOwned(.dsv41_forward, ...)` cells, exporting hidden C-ABI
//! `sushi_dsv41_forward_*` symbols consumed by `dsv41.o` (`src/dsv41/unit.zig`).
pub const sushi_unit = .dsv41_forward;

comptime {
    @import("forward_exports.zig").exportAll();
}
