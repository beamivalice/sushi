//! Pure-CPU Qwen4 policy C-ABI exports (`sushi_qwen4_policy_*`).
//!
//! Exported by `qwen4_forward.o` under `-Dunits=true`, by `arch/registry.zig`'s `vtableFor(.qwen4)`
//! in monolithic/GPU tests, and by `arch/registry.zig`'s `hostVtableFor(.qwen4)` in MLX-free
//! host tests (`test-host-bills`, `test-host-core`).
const model_mod = @import("../model.zig");
const unit_call = @import("../unit_call.zig");
const fwd_call = @import("qwen4_forward_call.zig");
const qwen4_gdn = @import("qwen4_gdn.zig");
const qwen4_qsa_attn = @import("qwen4_qsa_attn.zig");
const qwen4_qsa_gather = @import("qwen4_qsa_gather.zig");
const qwen4_qsa_select = @import("qwen4_qsa_select.zig");

const ModelConfig = model_mod.ModelConfig;

pub const fns = struct {
    pub fn gdnVerifyFoldFor(seq_len: c_int) bool {
        return qwen4_gdn.gdnVerifyFoldFor(seq_len);
    }
    pub fn specStateSlotsFor(cfg: *const ModelConfig) u64 {
        return qwen4_gdn.specStateSlotsFor(cfg);
    }
    pub fn qsaDenseRebuildRows(budget: u32, ratio: u32, fwd: u64) ?u64 {
        return qwen4_qsa_attn.qsaDenseRebuildRows(budget, ratio, fwd);
    }
    pub fn qsaGatherEnabled() bool {
        return qwen4_qsa_gather.qsaGatherEnabled();
    }
    pub fn qsaBatchedGatherOn(seq_len: c_int) bool {
        return qwen4_qsa_attn.qsaBatchedGatherOn(seq_len);
    }
    pub fn qsaBatchedGatherFloor(seq_len: c_int, quantized: bool) c_int {
        return qwen4_qsa_attn.qsaBatchedGatherFloor(seq_len, quantized);
    }
    pub fn qsaNaxEnabled() bool {
        return qwen4_qsa_gather.qsaNaxEnabled();
    }
    pub fn qsaScoreFusedActiveFor(batch: c_int, n_idx: c_int, idx_hd: c_int) bool {
        return qwen4_qsa_select.qsaScoreFusedActiveFor(batch, n_idx, idx_hd);
    }
    pub fn qsaScoreFusedConfigured() bool {
        return qwen4_qsa_select.qsaScoreFusedConfigured();
    }
    pub fn qsaScoreSheetBudget() u64 {
        return qwen4_qsa_select.qsaScoreSheetBudget();
    }
    pub fn qsaScorePeakBlocks(n_idx: u64, rows: u64, nb_max: u64, fused: bool, buf: *[4]u64) []const u64 {
        return qwen4_qsa_select.qsaScorePeakBlocks(n_idx, rows, nb_max, fused, buf);
    }
    pub fn qsaPrefillTransientBytesEngineFor(n_idx: u64, fwd: u64, kv: u64, ratio: u64, idx_hd: u64, budget: u64) u64 {
        return qwen4_qsa_select.qsaPrefillTransientBytesEngineFor(n_idx, fwd, kv, ratio, idx_hd, budget);
    }
    pub fn warmQsaEnvCaches() void {
        qwen4_qsa_attn.warmQsaEnvCaches();
    }
    pub fn qsaScoreFusedOverridePtr() *?bool {
        return &qwen4_qsa_select.qsa_score_fused_override;
    }
    pub fn qsaScoreSheetMbOverridePtr() *?u64 {
        return &qwen4_qsa_select.qsa_score_sheet_mb_override;
    }
};

pub fn exportAll() void {
    unit_call.verifySigs(fwd_call.HostPolicySigs, fns);
    unit_call.exportAll("sushi_qwen4_policy_", fns);
}
