//! Pure-CPU DeepSeek-V4.1 policy C-ABI exports (`sushi_dsv41_policy_*`).
//!
//! Exported by `dsv41_forward.o` under `-Dunits=true`, by `arch/registry.zig`'s `exportAlways()`
//! in monolithic/GPU tests, and by `arch/registry.zig`'s `exportHostAlways()` in MLX-free
//! host tests (`test-host-bills`, `test-host-core`).
const mlx = @import("../tensor.zig");
const unit_call = @import("../unit_call.zig");
const cfg_mod = @import("dsv41_config.zig");
const fwd_call = @import("dsv41_forward_call.zig");
const dsv41_kernels = @import("dsv41_kernels.zig");
const dsv41_moe = @import("dsv41_moe.zig");
const dsv41_stream = @import("dsv41_stream.zig");

const Config = cfg_mod.Config;

pub const fns = struct {
    pub fn attnSmatOn() bool {
        return dsv41_kernels.attnSmatOn();
    }
    pub fn indexSmatOn() bool {
        return dsv41_kernels.indexSmatOn();
    }
    pub fn attnSmatOverridePtr() *?bool {
        return &dsv41_kernels.shared().attn_smat_override;
    }
    pub fn indexSmatOverridePtr() *?bool {
        return &dsv41_kernels.shared().index_smat_override;
    }
    pub fn isTightResidency(slots_per_layer: u32, experts: u32) bool {
        return dsv41_moe.isTightResidency(slots_per_layer, experts);
    }
    pub fn prefetchRow1OnFor(cache_bias_on: bool, tight_residency: bool) bool {
        return dsv41_moe.prefetchRow1OnFor(cache_bias_on, tight_residency);
    }
    pub fn prefetchRow1Early() bool {
        return dsv41_moe.prefetchRow1Early();
    }
    pub fn effectivePrefetchLead(base_lead: u8, rows: usize, cache_bias_on: bool, tight_residency: bool) u8 {
        return dsv41_moe.effectivePrefetchLead(base_lead, rows, cache_bias_on, tight_residency);
    }
    pub fn engramPackedCols(d: usize, hc: usize, kv_dt: mlx.mlx_dtype, ablated: bool) usize {
        return dsv41_moe.engramPackedCols(d, hc, kv_dt, ablated);
    }
    pub fn streamExpertBytes(cfg: *const Config) anyerror!u64 {
        return dsv41_stream.expertBytes(cfg);
    }
};

pub fn exportAll() void {
    comptime {
        unit_call.verifySigs(fwd_call.HostPolicySigs, fns);
        unit_call.exportAll("sushi_dsv41_policy_", fns);
    }
}
