//! Type-only C-ABI client for `qwen4_attn.o` (`src/qwen4/attn_unit.zig`).
//!
//! Deliberately imports ONLY lightweight shared leaf modules (`qwen4_common`, `qwen4_state`,
//! `qwen4_qsa_state`, `trunk`, `tensor`, `linear`, `kv_quant`, `model`, `unit_call`) — NEVER
//! `qwen4_attn`, `qwen4_attn_kernels`, `qwen4_qsa`, `qwen4_qsa_attn`, `qwen4_qsa_gather`, or
//! `qwen4_qsa_select`.
//!
//! Every signature in `Sigs` and `HostPolicySigs` is comptime-checked via `unit_call.verifySigs`
//! inside `attn_exports.zig` and `attn_host_policy_exports.zig`.
const std = @import("std");
const mlx = @import("../tensor.zig");
const trunk_mod = @import("../trunk.zig");
const model_mod = @import("../model.zig");
const linear_mod = @import("../linear.zig");
const kv_quant = @import("../kv_quant.zig");
const kd = @import("../kv_disk_client.zig");
const err_name = @import("../err_name.zig");
const unit_call = @import("../unit_call.zig");
const qwen4_common = @import("qwen4_common.zig");
const qwen4_state = @import("qwen4_state.zig");
const qwen4_qsa_state = @import("qwen4_qsa_state.zig");

const Trunk = trunk_mod.Trunk;
const ForwardCtx = trunk_mod.ForwardCtx;
const FullAttnWeights = trunk_mod.FullAttnWeights;
const SSMCacheEntry = trunk_mod.SSMCacheEntry;
const ModelConfig = model_mod.ModelConfig;
const KVQuantConfig = kv_quant.KVQuantConfig;
const PreQuantPlan = linear_mod.PreQuantPlan;
const PreQuantActivation = linear_mod.PreQuantActivation;
pub const AttnVerifyInputs = qwen4_common.AttnVerifyInputs;
pub const LayerLoraGpu = qwen4_common.LayerLoraGpu;
pub const VerifyRowsKind = qwen4_common.VerifyRowsKind;
pub const offloadDeferTokens = qwen4_state.offloadDeferTokens;

/// Pure-CPU QSA billing/policy queries also available in `host_tier == true` (`test-host-bills`).
pub const HostPolicySigs = struct {
    pub const qsaDenseRebuildRows = fn (u32, u32, u64) ?u64;
    pub const qsaGatherEnabled = fn () bool;
    pub const qsaBatchedGatherOn = fn (c_int) bool;
    pub const qsaBatchedGatherFloor = fn (c_int, bool) c_int;
    pub const qsaNaxEnabled = fn () bool;
    pub const qsaNaxSymI8Enabled = fn () bool;
    pub const qsaScoreFusedActiveFor = fn (c_int, c_int, c_int) bool;
    pub const qsaScoreFusedConfigured = fn () bool;
    pub const qsaScoreSheetBudget = fn () u64;
    pub const qsaScorePeakBlocks = fn (u64, u64, u64, bool, *[4]u64) []const u64;
    pub const qsaPrefillTransientBytesEngineFor = fn (u64, u64, u64, u64, u64, u64) u64;
    pub const qsaPlannedTransientBytes = fn (u64, u64, u64, u64, u64, u64) u64;
    pub const warmQsaEnvCaches = fn () void;
    pub const qsaScoreFusedOverridePtr = fn () *?bool;
    pub const qsaScoreSheetMbOverridePtr = fn () *?u64;
    pub const probeLoraHeader = fn (std.mem.Allocator, std.Io, *const ModelConfig, []const u8) anyerror!model_mod.LoraProbeResult;
};

/// GPU full-attention, QSA, QSA SSD disk history, and regular (`T=1`) LoRA entrypoints exported by `qwen4_attn.o`.
pub const Sigs = struct {
    // qwen4_attn
    pub const attnInputPreQuantPlan = fn (*const Trunk, *const FullAttnWeights, c_int, c_int, mlx.mlx_dtype, ?*const LayerLoraGpu) PreQuantPlan;
    pub const qwen4AttnPreQuant = fn (*Trunk, *ForwardCtx, *?PreQuantActivation, *const FullAttnWeights, *SSMCacheEntry, u32, c_int, c_int, c_int, c_int, bool, ?*const LayerLoraGpu) anyerror!mlx.mlx_array;
    pub const qwen4AttnWith = fn (*Trunk, *ForwardCtx, mlx.mlx_array, *const FullAttnWeights, *SSMCacheEntry, u32, c_int, c_int, c_int, c_int, bool, ?*const LayerLoraGpu) anyerror!mlx.mlx_array;
    pub const qwen4AttnProjectedSubBatched = fn (*Trunk, []const *ForwardCtx, []const mlx.mlx_array, *const FullAttnWeights, []const *SSMCacheEntry, []const u64, []const c_int, u32, *const AttnVerifyInputs, ?bool, []mlx.mlx_array) anyerror!void;
    pub const attnDecodeRows = fn (*Trunk, []const mlx.mlx_array, []const *SSMCacheEntry, []const *ForwardCtx, []const u64, usize, *const FullAttnWeights, ?*const LayerLoraGpu) anyerror!?[]mlx.mlx_array;
    pub const attnVerifyRows = fn (*Trunk, []const mlx.mlx_array, []const *SSMCacheEntry, []const *ForwardCtx, []const u64, usize, *const FullAttnWeights, ?*const LayerLoraGpu) anyerror!?[]mlx.mlx_array;
    pub const needsOffloadAt = fn (*const ModelConfig, *const SSMCacheEntry, u32, usize, usize) bool;

    // qwen4_qsa* (lookahead & warmup)
    pub const qsaPooledRowContiguous = fn (mlx.mlx_array) bool;
    pub const fusedIdxQNormRopeApplies = fn (mlx.mlx_stream, mlx.mlx_array, mlx.mlx_array, mlx.mlx_array, c_int, c_int, c_int, c_int) bool;
    pub const fusedIdxQNormRope = fn (mlx.mlx_stream, mlx.mlx_array, mlx.mlx_array, mlx.mlx_array, mlx.mlx_array, c_int, c_int, c_int, c_int) anyerror!?mlx.mlx_array;
    pub const qsaScoreFusedEligibleFrom = fn (mlx.mlx_array, mlx.mlx_array) bool;
    pub const qsaSelectBlocks = fn (*Trunk, mlx.mlx_array, mlx.mlx_array, mlx.mlx_array, c_int, c_int, c_int, c_int, bool) anyerror!mlx.mlx_array;
    pub const warmPackedGather = fn (*Trunk) anyerror!void;
    pub const settleQsaAttnWidth = fn (mlx.mlx_stream, *const ModelConfig, KVQuantConfig) anyerror!void;
    pub const settleQsaAttnSlabWidth = fn (mlx.mlx_stream, *const ModelConfig, KVQuantConfig) anyerror!void;
    pub const qsaNaxArm = fn (mlx.mlx_stream) anyerror!void;
    pub const qsaScoreFusedArm = fn (mlx.mlx_stream) anyerror!void;
    pub const makeSelectAhead = fn (mlx.mlx_stream, c_int) anyerror!void;

    // qwen4_lora_rt
    pub const loadLoraForConfig = fn (std.Io, std.mem.Allocator, *ModelConfig, mlx.mlx_stream) anyerror!?*qwen4_common.Qwen4LoraRuntime;
    pub const warmLoraPipelines = fn (*const qwen4_common.Qwen4LoraRuntime, mlx.mlx_stream, mlx.mlx_dtype) anyerror!void;

    // qwen4_disk_qsa
    pub const diskQsaHistoryRowsOf = fn (*const trunk_mod.SSMCheckpoint) c_int;
    pub const diskNewestQsaCheckpoint = fn ([]const trunk_mod.SSMCheckpoint) ?*const trunk_mod.SSMCheckpoint;
    pub const diskWriteQsaHistoryFile = fn (*kd.DiskTier, []const u8, *const trunk_mod.SSMCheckpoint, mlx.mlx_stream) anyerror!u64;
    pub const diskLoadQsaHistoryFile = fn (*kd.DiskTier, u64, usize) anyerror!trunk_mod.SSMCheckpoint;
    pub const diskPersistQsaHistory = fn (*kd.DiskTier, []const u8, ?[]const trunk_mod.SSMCheckpoint, bool, u32, u64, bool, u32, mlx.mlx_stream, kd.DiskTier.SegPrev) anyerror!kd.DiskTier.QsaHistoryResult;
    pub const diskLinkInheritedQsa = fn (*kd.DiskTier, kd.DiskTier.ChunkDonor, u64) bool;

    // qwen4_qsa_state (ssm_hooks + heavy prefix aux hooks)
    pub const qsaEntryAuxBytes = fn (*const SSMCacheEntry) u64;
    pub const restoreQsaAux = fn (*SSMCacheEntry, *const trunk_mod.SSMCacheEntrySnapshot) void;
    pub const rollbackQsaAuxResult = fn (*SSMCacheEntry, u32, u32, mlx.mlx_stream) err_name.Result(void);
    pub const captureQsaAuxHistoryResult = fn (*const SSMCacheEntry, usize, mlx.mlx_stream) err_name.Result(mlx.mlx_array);
    pub const attachQsaHistoryToLatest = fn ([]trunk_mod.SSMCheckpoint, []const SSMCacheEntry, mlx.mlx_stream) anyerror!void;
    pub const handoffQsaHistoryToLatest = fn ([]trunk_mod.SSMCheckpoint, []const SSMCacheEntry, mlx.mlx_stream) anyerror!void;
    pub const commitQsaHistoryToLatest = fn ([]trunk_mod.SSMCheckpoint, []const SSMCacheEntry, mlx.mlx_stream) anyerror!void;
    pub const lendQsaHistoryToLatest = fn ([]trunk_mod.SSMCheckpoint, []const SSMCacheEntry, mlx.mlx_stream) anyerror!void;
    pub const keepOnlyLatestQsaHistory = fn ([]trunk_mod.SSMCheckpoint) void;
    pub const dropQsaHistory = fn (*trunk_mod.SSMCheckpoint) void;
    pub const applyQsaHistoryAt = fn ([]SSMCacheEntry, *const trunk_mod.SSMCheckpoint, usize, mlx.mlx_stream, bool) anyerror!void;
    pub const sliceQsaHistoryOntoCheckpoint = fn (*trunk_mod.SSMCheckpoint, *const trunk_mod.SSMCheckpoint, usize, mlx.mlx_stream) anyerror!void;
    pub const qsaResliceToKeep = fn (*SSMCacheEntry, c_int, mlx.mlx_stream) anyerror!bool;
    pub const growQsaHistoryAhead = fn (?[]SSMCacheEntry, usize, mlx.mlx_stream) anyerror!void;
};

inline fn callPolicy(comptime name: []const u8, args: std.meta.ArgsTuple(@field(HostPolicySigs, name))) @typeInfo(@field(HostPolicySigs, name)).@"fn".return_type.? {
    return unit_call.callTyped("sushi_qwen4_attn_policy_" ++ name, @field(HostPolicySigs, name), args);
}

inline fn call(comptime name: []const u8, args: std.meta.ArgsTuple(@field(Sigs, name))) @typeInfo(@field(Sigs, name)).@"fn".return_type.? {
    return unit_call.callTyped("sushi_qwen4_attn_" ++ name, @field(Sigs, name), args);
}

// ── Host-safe QSA policy queries ──
pub fn qsaDenseRebuildRows(budget: u32, ratio: u32, fwd: u64) ?u64 {
    return callPolicy("qsaDenseRebuildRows", .{ budget, ratio, fwd });
}
pub fn qsaGatherEnabled() bool {
    return callPolicy("qsaGatherEnabled", .{});
}
pub fn qsaBatchedGatherOn(seq_len: c_int) bool {
    return callPolicy("qsaBatchedGatherOn", .{seq_len});
}
pub fn qsaBatchedGatherFloor(seq_len: c_int, quantized: bool) c_int {
    return callPolicy("qsaBatchedGatherFloor", .{ seq_len, quantized });
}
pub fn qsaNaxEnabled() bool {
    return callPolicy("qsaNaxEnabled", .{});
}
pub fn qsaNaxSymI8Enabled() bool {
    return callPolicy("qsaNaxSymI8Enabled", .{});
}
pub fn qsaScoreFusedActiveFor(batch: c_int, n_idx: c_int, idx_hd: c_int) bool {
    return callPolicy("qsaScoreFusedActiveFor", .{ batch, n_idx, idx_hd });
}
pub fn qsaScoreFusedConfigured() bool {
    return callPolicy("qsaScoreFusedConfigured", .{});
}
pub fn qsaScoreSheetBudget() u64 {
    return callPolicy("qsaScoreSheetBudget", .{});
}
pub fn qsaScorePeakBlocks(n_idx: u64, rows: u64, nb_max: u64, fused: bool, buf: *[4]u64) []const u64 {
    return callPolicy("qsaScorePeakBlocks", .{ n_idx, rows, nb_max, fused, buf });
}
pub fn qsaPrefillTransientBytesEngineFor(n_idx: u64, fwd: u64, kv: u64, ratio: u64, idx_hd: u64, budget: u64) u64 {
    return callPolicy("qsaPrefillTransientBytesEngineFor", .{ n_idx, fwd, kv, ratio, idx_hd, budget });
}
pub fn qsaPlannedTransientBytes(n_idx: u64, fwd: u64, kv: u64, ratio: u64, idx_hd: u64, budget: u64) u64 {
    return callPolicy("qsaPlannedTransientBytes", .{ n_idx, fwd, kv, ratio, idx_hd, budget });
}
pub fn warmQsaEnvCaches() void {
    return callPolicy("warmQsaEnvCaches", .{});
}
pub fn qsaScoreFusedOverridePtr() *?bool {
    return callPolicy("qsaScoreFusedOverridePtr", .{});
}
pub fn qsaScoreSheetMbOverridePtr() *?u64 {
    return callPolicy("qsaScoreSheetMbOverridePtr", .{});
}

// ── GPU attention & QSA entrypoints ──
pub fn attnInputPreQuantPlan(self: *const Trunk, fa: *const FullAttnWeights, batch: c_int, seq_len: c_int, dt: mlx.mlx_dtype) PreQuantPlan {
    return call("attnInputPreQuantPlan", .{ self, fa, batch, seq_len, dt, null });
}
pub fn attnInputPreQuantPlanWithLora(self: *const Trunk, fa: *const FullAttnWeights, batch: c_int, seq_len: c_int, dt: mlx.mlx_dtype, lora: ?*const LayerLoraGpu) PreQuantPlan {
    return call("attnInputPreQuantPlan", .{ self, fa, batch, seq_len, dt, lora });
}
pub fn qwen4AttnPreQuant(self: *Trunk, ctx: *ForwardCtx, qa: *?PreQuantActivation, fa: *const FullAttnWeights, entry: *SSMCacheEntry, layer: u32, cache_len: c_int, pos_base: c_int, batch: c_int, seq_len: c_int, is_prefill: bool) anyerror!mlx.mlx_array {
    return call("qwen4AttnPreQuant", .{ self, ctx, qa, fa, entry, layer, cache_len, pos_base, batch, seq_len, is_prefill, null });
}
pub fn qwen4AttnPreQuantWithLora(self: *Trunk, ctx: *ForwardCtx, qa: *?PreQuantActivation, fa: *const FullAttnWeights, entry: *SSMCacheEntry, layer: u32, cache_len: c_int, pos_base: c_int, batch: c_int, seq_len: c_int, is_prefill: bool, lora: ?*const LayerLoraGpu) anyerror!mlx.mlx_array {
    return call("qwen4AttnPreQuant", .{ self, ctx, qa, fa, entry, layer, cache_len, pos_base, batch, seq_len, is_prefill, lora });
}
pub fn qwen4AttnWith(self: *Trunk, ctx: *ForwardCtx, x: mlx.mlx_array, fa: *const FullAttnWeights, entry: *SSMCacheEntry, layer: u32, cache_len: c_int, pos_base: c_int, batch: c_int, seq_len: c_int, is_prefill: bool) anyerror!mlx.mlx_array {
    return call("qwen4AttnWith", .{ self, ctx, x, fa, entry, layer, cache_len, pos_base, batch, seq_len, is_prefill, null });
}
pub fn qwen4AttnWithLora(self: *Trunk, ctx: *ForwardCtx, x: mlx.mlx_array, fa: *const FullAttnWeights, entry: *SSMCacheEntry, layer: u32, cache_len: c_int, pos_base: c_int, batch: c_int, seq_len: c_int, is_prefill: bool, lora: ?*const LayerLoraGpu) anyerror!mlx.mlx_array {
    return call("qwen4AttnWith", .{ self, ctx, x, fa, entry, layer, cache_len, pos_base, batch, seq_len, is_prefill, lora });
}
pub fn qwen4AttnProjectedSubBatched(self: *Trunk, ctxs: []const *ForwardCtx, inputs: []const mlx.mlx_array, fa: *const FullAttnWeights, entries: []const *SSMCacheEntry, generations: []const u64, widths: []const c_int, layer: u32, projections: *const AttnVerifyInputs, is_prefill_override: ?bool, out_flat: []mlx.mlx_array) anyerror!void {
    return call("qwen4AttnProjectedSubBatched", .{ self, ctxs, inputs, fa, entries, generations, widths, layer, projections, is_prefill_override, out_flat });
}
pub fn attnDecodeRows(self: *Trunk, inputs: []const mlx.mlx_array, entries: []const *SSMCacheEntry, ctxs: []const *ForwardCtx, generations: []const u64, layer: usize, fa: *const FullAttnWeights, lora: ?*const LayerLoraGpu) anyerror!?[]mlx.mlx_array {
    return call("attnDecodeRows", .{ self, inputs, entries, ctxs, generations, layer, fa, lora });
}
pub fn attnVerifyRows(self: *Trunk, inputs: []const mlx.mlx_array, entries: []const *SSMCacheEntry, ctxs: []const *ForwardCtx, generations: []const u64, layer: usize, fa: *const FullAttnWeights, lora: ?*const LayerLoraGpu) anyerror!?[]mlx.mlx_array {
    return call("attnVerifyRows", .{ self, inputs, entries, ctxs, generations, layer, fa, lora });
}
pub fn needsOffloadAt(cfg: *const ModelConfig, entry: *const SSMCacheEntry, layer: u32, pos0: usize, seq_len: usize) bool {
    return call("needsOffloadAt", .{ cfg, entry, layer, pos0, seq_len });
}

pub fn qsaPooledRowContiguous(pooled: mlx.mlx_array) bool {
    return call("qsaPooledRowContiguous", .{pooled});
}
pub fn fusedIdxQNormRopeApplies(s: mlx.mlx_stream, qk: mlx.mlx_array, q_norm_w: mlx.mlx_array, eps_arr: mlx.mlx_array, nh: c_int, seq: c_int, hd: c_int, rd: c_int) bool {
    return call("fusedIdxQNormRopeApplies", .{ s, qk, q_norm_w, eps_arr, nh, seq, hd, rd });
}
pub fn fusedIdxQNormRope(s: mlx.mlx_stream, qk: mlx.mlx_array, q_norm_w: mlx.mlx_array, angles: mlx.mlx_array, eps_arr: mlx.mlx_array, nh: c_int, seq: c_int, hd: c_int, rd: c_int) anyerror!?mlx.mlx_array {
    return call("fusedIdxQNormRope", .{ s, qk, q_norm_w, angles, eps_arr, nh, seq, hd, rd });
}
pub fn qsaScoreFusedEligibleFrom(q: mlx.mlx_array, pooled: mlx.mlx_array) bool {
    return call("qsaScoreFusedEligibleFrom", .{ q, pooled });
}
pub fn qsaSelectBlocks(self: *Trunk, q_rope: mlx.mlx_array, k32t: mlx.mlx_array, pooled: mlx.mlx_array, offset: c_int, seq_len: c_int, nb: c_int, block_topk: c_int, fused: bool) anyerror!mlx.mlx_array {
    return call("qsaSelectBlocks", .{ self, q_rope, k32t, pooled, offset, seq_len, nb, block_topk, fused });
}
pub fn warmPackedGather(xfm: *Trunk) anyerror!void {
    return call("warmPackedGather", .{xfm});
}
pub fn settleQsaAttnWidth(s: mlx.mlx_stream, cfg: *const ModelConfig, kv: KVQuantConfig) anyerror!void {
    return call("settleQsaAttnWidth", .{ s, cfg, kv });
}
pub fn settleQsaAttnSlabWidth(s: mlx.mlx_stream, cfg: *const ModelConfig, kv: KVQuantConfig) anyerror!void {
    return call("settleQsaAttnSlabWidth", .{ s, cfg, kv });
}
pub fn qsaNaxArm(s: mlx.mlx_stream) anyerror!void {
    return call("qsaNaxArm", .{s});
}
pub fn qsaScoreFusedArm(s: mlx.mlx_stream) anyerror!void {
    return call("qsaScoreFusedArm", .{s});
}
pub fn makeSelectAhead(s: mlx.mlx_stream, kb: c_int) anyerror!void {
    return call("makeSelectAhead", .{ s, kb });
}

pub fn probeLoraHeader(gpa: std.mem.Allocator, io: std.Io, config: *const ModelConfig, dir_path: []const u8) anyerror!model_mod.LoraProbeResult {
    return callPolicy("probeLoraHeader", .{ gpa, io, config, dir_path });
}

pub fn loadLoraForConfig(io: std.Io, allocator: std.mem.Allocator, config: *ModelConfig, s: mlx.mlx_stream) anyerror!?*qwen4_common.Qwen4LoraRuntime {
    return call("loadLoraForConfig", .{ io, allocator, config, s });
}

pub fn warmLoraPipelines(rt: *const qwen4_common.Qwen4LoraRuntime, s: mlx.mlx_stream, act_dtype: mlx.mlx_dtype) anyerror!void {
    return call("warmLoraPipelines", .{ rt, s, act_dtype });
}

pub const disk = struct {
    pub fn qsaHistoryRowsOf(cp: *const trunk_mod.SSMCheckpoint) c_int {
        return call("diskQsaHistoryRowsOf", .{cp});
    }
    pub fn newestQsaCheckpoint(cps: []const trunk_mod.SSMCheckpoint) ?*const trunk_mod.SSMCheckpoint {
        return call("diskNewestQsaCheckpoint", .{cps});
    }
    pub fn writeQsaHistoryFile(self: *kd.DiskTier, dir_rel: []const u8, cp: *const trunk_mod.SSMCheckpoint, s: mlx.mlx_stream) anyerror!u64 {
        return call("diskWriteQsaHistoryFile", .{ self, dir_rel, cp, s });
    }
    pub fn loadQsaHistoryFile(self: *kd.DiskTier, id: u64, n_layers: usize) anyerror!trunk_mod.SSMCheckpoint {
        return call("diskLoadQsaHistoryFile", .{ self, id, n_layers });
    }
    pub fn persistQsaHistory(self: *kd.DiskTier, dir_rel: []const u8, cps_opt: ?[]const trunk_mod.SSMCheckpoint, inherited: bool, inherited_rows: u32, held_bytes: u64, held_has_pooled: bool, prefix_rows: u32, s: mlx.mlx_stream, prev: kd.DiskTier.SegPrev) anyerror!kd.DiskTier.QsaHistoryResult {
        return call("diskPersistQsaHistory", .{ self, dir_rel, cps_opt, inherited, inherited_rows, held_bytes, held_has_pooled, prefix_rows, s, prev });
    }
    pub fn linkInheritedQsa(self: *kd.DiskTier, d: kd.DiskTier.ChunkDonor, id: u64) bool {
        return call("diskLinkInheritedQsa", .{ self, d, id });
    }
};

pub fn qsaEntryAuxBytes(e: *const SSMCacheEntry) u64 {
    return call("qsaEntryAuxBytes", .{e});
}
pub fn restoreQsaAux(dst: *SSMCacheEntry, snap: *const trunk_mod.SSMCacheEntrySnapshot) void {
    call("restoreQsaAux", .{ dst, snap });
}
pub fn rollbackQsaAuxResult(entry: *SSMCacheEntry, accepted: u32, verify_len: u32, s: mlx.mlx_stream) err_name.Result(void) {
    return call("rollbackQsaAuxResult", .{ entry, accepted, verify_len, s });
}
pub fn captureQsaAuxHistoryResult(src: *const SSMCacheEntry, pos: usize, s: mlx.mlx_stream) err_name.Result(mlx.mlx_array) {
    return call("captureQsaAuxHistoryResult", .{ src, pos, s });
}
pub const ssm_hooks: trunk_mod.ssm_cache.AuxHooks = .{
    .history_rows = qwen4_qsa_state.qsaHistoryRows,
    .is_aux_history = qwen4_qsa_state.ssmAuxIsQsaHistory,
    .free_aux_state = qwen4_qsa_state.ssmFreeQsaState,
    .entry_aux_bytes = qsaEntryAuxBytes,
    .restore_aux = restoreQsaAux,
    .rollback_aux = rollbackQsaAuxResult,
    .capture_aux_history = captureQsaAuxHistoryResult,
};

pub fn attachQsaHistoryToLatest(cps: []trunk_mod.SSMCheckpoint, live: []const SSMCacheEntry, s: mlx.mlx_stream) anyerror!void {
    return call("attachQsaHistoryToLatest", .{ cps, live, s });
}
pub fn handoffQsaHistoryToLatest(cps: []trunk_mod.SSMCheckpoint, live: []const SSMCacheEntry, s: mlx.mlx_stream) anyerror!void {
    return call("handoffQsaHistoryToLatest", .{ cps, live, s });
}
pub fn commitQsaHistoryToLatest(cps: []trunk_mod.SSMCheckpoint, live: []const SSMCacheEntry, s: mlx.mlx_stream) anyerror!void {
    return call("commitQsaHistoryToLatest", .{ cps, live, s });
}
pub fn lendQsaHistoryToLatest(cps: []trunk_mod.SSMCheckpoint, live: []const SSMCacheEntry, s: mlx.mlx_stream) anyerror!void {
    return call("lendQsaHistoryToLatest", .{ cps, live, s });
}
pub fn keepOnlyLatestQsaHistory(cps: []trunk_mod.SSMCheckpoint) void {
    call("keepOnlyLatestQsaHistory", .{cps});
}
pub fn dropQsaHistory(cp: *trunk_mod.SSMCheckpoint) void {
    call("dropQsaHistory", .{cp});
}
pub fn applyQsaHistoryAt(entries: []SSMCacheEntry, src_cp: *const trunk_mod.SSMCheckpoint, pos: usize, s: mlx.mlx_stream, materialize: bool) anyerror!void {
    return call("applyQsaHistoryAt", .{ entries, src_cp, pos, s, materialize });
}
pub fn sliceQsaHistoryOntoCheckpoint(dst: *trunk_mod.SSMCheckpoint, src: *const trunk_mod.SSMCheckpoint, pos: usize, s: mlx.mlx_stream) anyerror!void {
    return call("sliceQsaHistoryOntoCheckpoint", .{ dst, src, pos, s });
}
pub fn qsaResliceToKeep(entry: *SSMCacheEntry, keep: c_int, s: mlx.mlx_stream) anyerror!bool {
    return call("qsaResliceToKeep", .{ entry, keep, s });
}
pub fn growQsaHistoryAhead(entries: ?[]SSMCacheEntry, rows: usize, s: mlx.mlx_stream) anyerror!void {
    return call("growQsaHistoryAhead", .{ entries, rows, s });
}
