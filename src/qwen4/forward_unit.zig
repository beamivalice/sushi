//! Qwen4 (`qwen4_exp` / `qwen4_moe`) standalone forward-compute compilation unit (`qwen4_forward.o`)
//! under `-Dunits=true`.
//!
//! Owns the 14 per-layer forward/kernel files (`qwen4_forward`, `qwen4_attn`, `qwen4_attn_kernels`,
//! `qwen4_moe`, `qwen4_mtp`, `qwen4_mtp_batch`, `qwen4_hc`, `qwen4_hc_pick`, `qwen4_gdn`,
//! `gdn_decode`, `qwen4_qsa`, `qwen4_qsa_attn`, `qwen4_qsa_gather`, `qwen4_qsa_select`) and
//! exports hidden C-ABI `sushi_qwen4_forward_*` and `sushi_qwen4_policy_*` symbols consumed by
//! `qwen4.o` (`src/qwen4/unit.zig`).
pub const sushi_unit = .qwen4_forward;

comptime {
    @import("forward_exports.zig").exportAll();
}
