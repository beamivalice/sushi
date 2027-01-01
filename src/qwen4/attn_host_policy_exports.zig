//! Pure-CPU Qwen4 QSA policy C-ABI exports (`sushi_qwen4_attn_policy_*`).
//!
//! Exported by `qwen4_attn.o` under `-Dunits=true`, by `arch/registry.zig`'s `vtableFor(.qwen4)`
//! in monolithic/GPU tests, and by `arch/registry.zig`'s `hostVtableFor(.qwen4)` in MLX-free
//! host tests (`test-host-bills`, `test-host-core`).
const std = @import("std");
const model_mod = @import("../model.zig");
const unit_call = @import("../unit_call.zig");
const attn_call = @import("qwen4_attn_call.zig");
const qwen4_lora = @import("qwen4_lora.zig");
const qwen4_qsa_attn = @import("qwen4_qsa_attn.zig");
const qwen4_qsa_gather = @import("qwen4_qsa_gather.zig");
const qwen4_qsa_select = @import("qwen4_qsa_select.zig");

pub const fns = struct {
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
    pub fn qsaNaxSymI8Enabled() bool {
        return qwen4_qsa_gather.qsaNaxSymI8Enabled();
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
    pub fn qsaPlannedTransientBytes(n_idx: u64, fwd: u64, kv: u64, ratio: u64, idx_hd: u64, budget: u64) u64 {
        return qwen4_qsa_select.qsaPlannedTransientBytes(n_idx, fwd, kv, ratio, idx_hd, budget);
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
    pub fn probeLoraHeader(gpa: std.mem.Allocator, io: std.Io, config: *const model_mod.ModelConfig, dir_path: []const u8) anyerror!model_mod.LoraProbeResult {
        const pr = try qwen4_lora.probeHeader(gpa, io, config, dir_path);
        return .{
            .rank = pr.rank,
            .scale = pr.scale,
            .resident_bytes = pr.resident_bytes,
            .digest = pr.digest,
            .w_dtype_tag = pr.w_dtype.tag(),
            .round_tag = pr.round.roundTag(),
        };
    }
};

pub fn exportAll() void {
    unit_call.verifySigs(attn_call.HostPolicySigs, fns);
    unit_call.exportAll("sushi_qwen4_attn_policy_", fns);
}
