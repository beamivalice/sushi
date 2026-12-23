//! Pure-CPU Qwen4 GDN policy C-ABI exports (`sushi_qwen4_policy_*`).
//!
//! Exported by `qwen4_forward.o` under `-Dunits=true`, by `arch/registry.zig`'s `vtableFor(.qwen4)`
//! in monolithic/GPU tests, and by `arch/registry.zig`'s `hostVtableFor(.qwen4)` in MLX-free
//! host tests (`test-host-bills`, `test-host-core`). Pure-CPU QSA policies are exported by
//! `attn_host_policy_exports.zig` (`qwen4_attn.o`).
const model_mod = @import("../model.zig");
const unit_call = @import("../unit_call.zig");
const fwd_call = @import("qwen4_forward_call.zig");
const qwen4_gdn = @import("qwen4_gdn.zig");

const ModelConfig = model_mod.ModelConfig;

pub const fns = struct {
    pub fn gdnVerifyFoldFor(seq_len: c_int) bool {
        return qwen4_gdn.gdnVerifyFoldFor(seq_len);
    }
    pub fn specStateSlotsFor(cfg: *const ModelConfig) u64 {
        return qwen4_gdn.specStateSlotsFor(cfg);
    }
};

pub fn exportAll() void {
    unit_call.verifySigs(fwd_call.HostPolicySigs, fns);
    unit_call.exportAll("sushi_qwen4_policy_", fns);
}
