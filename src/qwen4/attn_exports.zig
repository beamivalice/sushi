//! Qwen4 full-attention & QSA C-ABI exports (`sushi_qwen4_attn_*` + `sushi_qwen4_attn_policy_*`).
//!
//! Compiled exclusively inside `qwen4_attn.o` (`src/qwen4/attn_unit.zig`) under `-Dunits=true`,
//! and via `src/arch/registry.zig` under `-Dunits=false` and GPU tests.
const std = @import("std");
const mlx = @import("../tensor.zig");
const trunk_mod = @import("../trunk.zig");
const model_mod = @import("../model.zig");
const linear_mod = @import("../linear.zig");
const kv_quant = @import("../kv_quant.zig");
const kd = @import("../kv_disk_client.zig");
const err_name = @import("../err_name.zig");
const shared_cell = @import("../shared_cell.zig");
const unit_call = @import("../unit_call.zig");
const attn_call = @import("qwen4_attn_call.zig");
const policy_exports = @import("attn_host_policy_exports.zig");
const qwen4_common = @import("qwen4_common.zig");
const qwen4_attn = @import("qwen4_attn.zig");
const qwen4_disk_qsa = @import("qwen4_disk_qsa.zig");
const qwen4_lora_rt = @import("qwen4_lora_rt.zig");
const qwen4_qsa = @import("qwen4_qsa.zig");
const qwen4_qsa_attn = @import("qwen4_qsa_attn.zig");
const qwen4_qsa_gather = @import("qwen4_qsa_gather.zig");
const qwen4_qsa_select = @import("qwen4_qsa_select.zig");
const qwen4_qsa_state = @import("qwen4_qsa_state.zig");

const Trunk = trunk_mod.Trunk;
const ForwardCtx = trunk_mod.ForwardCtx;
const FullAttnWeights = trunk_mod.FullAttnWeights;
const SSMCacheEntry = trunk_mod.SSMCacheEntry;
const ModelConfig = model_mod.ModelConfig;
const KVQuantConfig = kv_quant.KVQuantConfig;
const PreQuantPlan = linear_mod.PreQuantPlan;
const PreQuantActivation = linear_mod.PreQuantActivation;

pub const qwen4_attn_cells = .{
    qwen4_qsa_state.state_cell,
};

pub const fns = struct {
    // qwen4_attn
    pub fn attnInputPreQuantPlan(self: *const Trunk, fa: *const FullAttnWeights, batch: c_int, seq_len: c_int, dt: mlx.mlx_dtype, lora: ?*const attn_call.LayerLoraGpu) PreQuantPlan {
        shared_cell.keepAll(qwen4_attn_cells);
        return qwen4_attn.attnInputPreQuantPlanWithLora(self, fa, batch, seq_len, dt, lora);
    }
    pub fn qwen4AttnPreQuant(self: *Trunk, ctx: *ForwardCtx, qa: *?PreQuantActivation, fa: *const FullAttnWeights, entry: *SSMCacheEntry, layer: u32, cache_len: c_int, pos_base: c_int, batch: c_int, seq_len: c_int, is_prefill: bool, lora: ?*const attn_call.LayerLoraGpu) anyerror!mlx.mlx_array {
        return qwen4_attn.qwen4AttnPreQuantWithLora(self, ctx, qa, fa, entry, layer, cache_len, pos_base, batch, seq_len, is_prefill, lora);
    }
    pub fn qwen4AttnWith(self: *Trunk, ctx: *ForwardCtx, x: mlx.mlx_array, fa: *const FullAttnWeights, entry: *SSMCacheEntry, layer: u32, cache_len: c_int, pos_base: c_int, batch: c_int, seq_len: c_int, is_prefill: bool, lora: ?*const attn_call.LayerLoraGpu) anyerror!mlx.mlx_array {
        shared_cell.keepAll(qwen4_attn_cells);
        return qwen4_attn.qwen4AttnWithLora(self, ctx, x, fa, entry, layer, cache_len, pos_base, batch, seq_len, is_prefill, lora);
    }
    pub fn qwen4AttnProjectedSubBatched(self: *Trunk, ctxs: []const *ForwardCtx, inputs: []const mlx.mlx_array, fa: *const FullAttnWeights, entries: []const *SSMCacheEntry, generations: []const u64, widths: []const c_int, layer: u32, projections: *const attn_call.AttnVerifyInputs, is_prefill_override: ?bool, out_flat: []mlx.mlx_array) anyerror!void {
        return qwen4_attn.qwen4AttnProjectedSubBatched(self, ctxs, inputs, fa, entries, generations, widths, layer, projections, is_prefill_override, out_flat);
    }
    pub fn attnDecodeRows(self: *Trunk, inputs: []const mlx.mlx_array, entries: []const *SSMCacheEntry, ctxs: []const *ForwardCtx, generations: []const u64, layer: usize, fa: *const FullAttnWeights, lora: ?*const attn_call.LayerLoraGpu) anyerror!?[]mlx.mlx_array {
        return qwen4_attn.attnDecodeRows(self, inputs, entries, ctxs, generations, layer, fa, lora);
    }
    pub fn attnVerifyRows(self: *Trunk, inputs: []const mlx.mlx_array, entries: []const *SSMCacheEntry, ctxs: []const *ForwardCtx, generations: []const u64, layer: usize, fa: *const FullAttnWeights, lora: ?*const attn_call.LayerLoraGpu) anyerror!?[]mlx.mlx_array {
        return qwen4_attn.attnVerifyRows(self, inputs, entries, ctxs, generations, layer, fa, lora);
    }
    pub fn needsOffloadAt(cfg: *const ModelConfig, entry: *const SSMCacheEntry, layer: u32, pos0: usize, seq_len: usize) bool {
        return qwen4_attn.needsOffloadAt(cfg, entry, layer, pos0, seq_len);
    }

    // qwen4_qsa*
    pub fn qsaPooledRowContiguous(pooled: mlx.mlx_array) bool {
        return qwen4_qsa_select.qsaPooledRowContiguous(pooled);
    }
    pub fn fusedIdxQNormRopeApplies(s: mlx.mlx_stream, qk: mlx.mlx_array, q_norm_w: mlx.mlx_array, eps_arr: mlx.mlx_array, nh: c_int, seq: c_int, hd: c_int, rd: c_int) bool {
        return qwen4_qsa_select.fusedIdxQNormRopeApplies(s, qk, q_norm_w, eps_arr, nh, seq, hd, rd);
    }
    pub fn fusedIdxQNormRope(s: mlx.mlx_stream, qk: mlx.mlx_array, q_norm_w: mlx.mlx_array, angles: mlx.mlx_array, eps_arr: mlx.mlx_array, nh: c_int, seq: c_int, hd: c_int, rd: c_int) anyerror!?mlx.mlx_array {
        return qwen4_qsa_select.fusedIdxQNormRope(s, qk, q_norm_w, angles, eps_arr, nh, seq, hd, rd);
    }
    pub fn qsaScoreFusedEligibleFrom(q: mlx.mlx_array, pooled: mlx.mlx_array) bool {
        return qwen4_qsa_select.qsaScoreFusedEligibleFrom(q, pooled);
    }
    pub fn qsaSelectBlocks(self: *Trunk, q_rope: mlx.mlx_array, k32t: mlx.mlx_array, pooled: mlx.mlx_array, offset: c_int, seq_len: c_int, nb: c_int, block_topk: c_int, fused: bool) anyerror!mlx.mlx_array {
        return qwen4_qsa.qsaSelectBlocks(self, q_rope, k32t, pooled, offset, seq_len, nb, block_topk, fused);
    }
    pub fn warmPackedGather(xfm: *Trunk) anyerror!void {
        return qwen4_qsa.warmPackedGather(xfm);
    }
    pub fn settleQsaAttnWidth(s: mlx.mlx_stream, cfg: *const ModelConfig, kv: KVQuantConfig) anyerror!void {
        return qwen4_qsa_attn.settleQsaAttnWidth(s, cfg, kv);
    }
    pub fn settleQsaAttnSlabWidth(s: mlx.mlx_stream, cfg: *const ModelConfig, kv: KVQuantConfig) anyerror!void {
        return qwen4_qsa_attn.settleQsaAttnSlabWidth(s, cfg, kv);
    }
    pub fn qsaNaxArm(s: mlx.mlx_stream) anyerror!void {
        return qwen4_qsa_gather.qsaNaxArm(s);
    }
    pub fn qsaScoreFusedArm(s: mlx.mlx_stream) anyerror!void {
        return qwen4_qsa_select.qsaScoreFusedArm(s);
    }
    pub fn makeSelectAhead(s: mlx.mlx_stream, kb: c_int) anyerror!void {
        return qwen4_qsa_select.makeSelectAhead(s, kb);
    }

    // qwen4_lora_rt
    pub fn loadLoraForConfig(io: std.Io, allocator: std.mem.Allocator, config: *ModelConfig, s: mlx.mlx_stream) anyerror!?*qwen4_common.Qwen4LoraRuntime {
        return qwen4_lora_rt.loadForConfig(io, allocator, config, s);
    }
    pub fn warmLoraPipelines(rt: *const qwen4_common.Qwen4LoraRuntime, s: mlx.mlx_stream, act_dtype: mlx.mlx_dtype) anyerror!void {
        return qwen4_lora_rt.warmPipelines(rt, s, act_dtype);
    }

    // qwen4_disk_qsa
    pub fn diskQsaHistoryRowsOf(cp: *const trunk_mod.SSMCheckpoint) c_int {
        return qwen4_disk_qsa.qsaHistoryRowsOf(cp);
    }
    pub fn diskNewestQsaCheckpoint(cps: []const trunk_mod.SSMCheckpoint) ?*const trunk_mod.SSMCheckpoint {
        return qwen4_disk_qsa.newestQsaCheckpoint(cps);
    }
    pub fn diskWriteQsaHistoryFile(self: *kd.DiskTier, dir_rel: []const u8, cp: *const trunk_mod.SSMCheckpoint, s: mlx.mlx_stream) anyerror!u64 {
        return qwen4_disk_qsa.writeQsaHistoryFile(self, dir_rel, cp, s);
    }
    pub fn diskLoadQsaHistoryFile(self: *kd.DiskTier, id: u64, n_layers: usize) anyerror!trunk_mod.SSMCheckpoint {
        return qwen4_disk_qsa.loadQsaHistoryFile(self, id, n_layers);
    }
    pub fn diskPersistQsaHistory(self: *kd.DiskTier, dir_rel: []const u8, cps_opt: ?[]const trunk_mod.SSMCheckpoint, inherited: bool, inherited_rows: u32, held_bytes: u64, held_has_pooled: bool, prefix_rows: u32, s: mlx.mlx_stream, prev: kd.DiskTier.SegPrev) anyerror!kd.DiskTier.QsaHistoryResult {
        return qwen4_disk_qsa.persistQsaHistory(self, dir_rel, cps_opt, inherited, inherited_rows, held_bytes, held_has_pooled, prefix_rows, s, prev);
    }
    pub fn diskLinkInheritedQsa(self: *kd.DiskTier, d: kd.DiskTier.ChunkDonor, id: u64) bool {
        return qwen4_disk_qsa.linkInheritedQsa(self, d, id);
    }

    // qwen4_qsa_state
    pub fn qsaEntryAuxBytes(e: *const SSMCacheEntry) u64 {
        return qwen4_qsa_state.qsaEntryAuxBytes(e);
    }
    pub fn restoreQsaAux(dst: *SSMCacheEntry, snap: *const trunk_mod.SSMCacheEntrySnapshot) void {
        qwen4_qsa_state.restoreQsaAux(dst, snap);
    }
    pub fn rollbackQsaAuxResult(entry: *SSMCacheEntry, accepted: u32, verify_len: u32, s: mlx.mlx_stream) err_name.Result(void) {
        return qwen4_qsa_state.rollbackQsaAuxResult(entry, accepted, verify_len, s);
    }
    pub fn captureQsaAuxHistoryResult(src: *const SSMCacheEntry, pos: usize, s: mlx.mlx_stream) err_name.Result(mlx.mlx_array) {
        return qwen4_qsa_state.captureQsaAuxHistoryResult(src, pos, s);
    }
    pub fn attachQsaHistoryToLatest(cps: []trunk_mod.SSMCheckpoint, live: []const SSMCacheEntry, s: mlx.mlx_stream) anyerror!void {
        return qwen4_qsa_state.attachQsaHistoryToLatest(cps, live, s);
    }
    pub fn handoffQsaHistoryToLatest(cps: []trunk_mod.SSMCheckpoint, live: []const SSMCacheEntry, s: mlx.mlx_stream) anyerror!void {
        return qwen4_qsa_state.handoffQsaHistoryToLatest(cps, live, s);
    }
    pub fn commitQsaHistoryToLatest(cps: []trunk_mod.SSMCheckpoint, live: []const SSMCacheEntry, s: mlx.mlx_stream) anyerror!void {
        return qwen4_qsa_state.commitQsaHistoryToLatest(cps, live, s);
    }
    pub fn lendQsaHistoryToLatest(cps: []trunk_mod.SSMCheckpoint, live: []const SSMCacheEntry, s: mlx.mlx_stream) anyerror!void {
        return qwen4_qsa_state.lendQsaHistoryToLatest(cps, live, s);
    }
    pub fn keepOnlyLatestQsaHistory(cps: []trunk_mod.SSMCheckpoint) void {
        qwen4_qsa_state.keepOnlyLatestQsaHistory(cps);
    }
    pub fn dropQsaHistory(cp: *trunk_mod.SSMCheckpoint) void {
        qwen4_qsa_state.dropQsaHistory(cp);
    }
    pub fn applyQsaHistoryAt(entries: []SSMCacheEntry, src_cp: *const trunk_mod.SSMCheckpoint, pos: usize, s: mlx.mlx_stream, materialize: bool) anyerror!void {
        return qwen4_qsa_state.applyQsaHistoryAt(entries, src_cp, pos, s, materialize);
    }
    pub fn sliceQsaHistoryOntoCheckpoint(dst: *trunk_mod.SSMCheckpoint, src: *const trunk_mod.SSMCheckpoint, pos: usize, s: mlx.mlx_stream) anyerror!void {
        return qwen4_qsa_state.sliceQsaHistoryOntoCheckpoint(dst, src, pos, s);
    }
    pub fn qsaResliceToKeep(entry: *SSMCacheEntry, keep: c_int, s: mlx.mlx_stream) anyerror!bool {
        return qwen4_qsa_state.qsaResliceToKeep(entry, keep, s);
    }
    pub fn growQsaHistoryAhead(entries: ?[]SSMCacheEntry, rows: usize, s: mlx.mlx_stream) anyerror!void {
        return qwen4_qsa_state.growQsaHistoryAhead(entries, rows, s);
    }
};

pub fn exportAll() void {
    comptime {
        shared_cell.validateRegistry(qwen4_attn_cells);
        policy_exports.exportAll();
        unit_call.verifySigs(attn_call.Sigs, fns);
        unit_call.exportAll("sushi_qwen4_attn_", fns);
    }
}
