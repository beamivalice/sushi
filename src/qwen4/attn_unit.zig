//! Qwen4 (`qwen4_exp` / `qwen4_moe`) standalone full-attention & QSA compilation unit (`qwen4_attn.o`)
//! under `-Dunits=true`.
//!
//! Owns `qwen4_attn`, `qwen4_attn_kernels`, `qwen4_qsa`, `qwen4_qsa_attn`, `qwen4_qsa_gather`,
//! `qwen4_qsa_select` (+ `attn_kernels` and `kv_cache`), plus `qwen4_qsa_state.state_cell`, and
//! exports hidden C-ABI `sushi_qwen4_attn_*` and `sushi_qwen4_attn_policy_*` symbols consumed by
//! `qwen4_forward.o` and `qwen4.o`.
pub const sushi_unit = .qwen4_attn;

comptime {
    @import("attn_exports.zig").exportAll();
}
