//! Type-only C-ABI client for `qwen4_forward.o` (`src/qwen4/forward_unit.zig`).
//!
//! Deliberately imports ONLY lightweight shared leaf modules (`qwen4_common`, `qwen4_state`,
//! `qwen4_qsa_state`, `trunk`, `tensor`, etc.) — NEVER any of the 14 heavy forward/kernel
//! implementation files (`qwen4_forward`, `qwen4_attn`, `qwen4_attn_kernels`, `qwen4_moe`,
//! `qwen4_mtp`, `qwen4_mtp_batch`, `qwen4_hc`, `qwen4_hc_pick`, `qwen4_gdn`, `gdn_decode`,
//! `qwen4_qsa`, `qwen4_qsa_attn`, `qwen4_qsa_gather`, `qwen4_qsa_select`).
//!
//! Every signature in `Sigs` and `HostPolicySigs` is comptime-checked via `unit_call.verifySigs`
//! inside `forward_exports.zig` and `forward_host_policy_exports.zig`.
const std = @import("std");
const mlx = @import("../tensor.zig");
const trunk_mod = @import("../trunk.zig");
const model_mod = @import("../model.zig");
const model_handle = @import("../model_handle.zig");
const mrope = @import("../mrope.zig");
const kv_quant = @import("../kv_quant.zig");
const mtp_mod = @import("../mtp.zig");
const spec_types = @import("../spec_types.zig");
const unit_call = @import("../unit_call.zig");
const qwen4_common = @import("qwen4_common.zig");
const qwen4_state = @import("qwen4_state.zig");
const qwen4_qsa_state = @import("qwen4_qsa_state.zig");

const Trunk = trunk_mod.Trunk;
const ForwardCtx = trunk_mod.ForwardCtx;
const ModelConfig = model_mod.ModelConfig;
const KVQuantConfig = kv_quant.KVQuantConfig;
const KVCacheSnapshot = trunk_mod.KVCacheSnapshot;
const SSMCacheEntrySnapshot = trunk_mod.SSMCacheEntrySnapshot;
const Weights = trunk_mod.Weights;
const QsaHeadMark = qwen4_qsa_state.QsaHeadMark;

pub const GDN_MAX_SEQ = qwen4_state.GDN_MAX_SEQ;
pub const GdnGeometry = qwen4_state.GdnGeometry;
pub const QSA_ATTN_PACKED_MAX_S = qwen4_state.QSA_ATTN_PACKED_MAX_S;
pub const QSA_DENSE_REBUILD_MAX_KV = qwen4_state.QSA_DENSE_REBUILD_MAX_KV;
pub const QSA_GATHER_MIN_KV_DEFAULT = qwen4_state.QSA_GATHER_MIN_KV_DEFAULT;
pub const QSA_GATHER_MIN_KV_NAX = qwen4_state.QSA_GATHER_MIN_KV_NAX;
pub const maxSpecVerifyRowsFor = qwen4_state.maxSpecVerifyRowsFor;
pub const offloadDeferTokens = qwen4_state.offloadDeferTokens;

pub const Qwen4Mtp = qwen4_state.Qwen4Mtp;
pub const Qwen4MtpState = qwen4_state.Qwen4MtpState;
pub const Qwen4MtpLive = qwen4_common.Qwen4MtpLive;
pub const Qwen4MtpOut = qwen4_state.Qwen4MtpOut;
pub const Qwen4MtpProject = qwen4_state.Qwen4MtpProject;
pub const Qwen4MtpBatchRow = qwen4_state.Qwen4MtpBatchRow;

/// Pure-CPU billing/policy queries also available in `host_tier == true` (`test-host-bills`).
pub const HostPolicySigs = struct {
    pub const gdnVerifyFoldFor = fn (c_int) bool;
    pub const specStateSlotsFor = fn (*const ModelConfig) u64;
    pub const qsaDenseRebuildRows = fn (u32, u32, u64) ?u64;
    pub const qsaGatherEnabled = fn () bool;
    pub const qsaBatchedGatherOn = fn (c_int) bool;
    pub const qsaBatchedGatherFloor = fn (c_int, bool) c_int;
    pub const qsaNaxEnabled = fn () bool;
    pub const qsaScoreFusedActiveFor = fn (c_int, c_int, c_int) bool;
    pub const qsaScoreFusedConfigured = fn () bool;
    pub const qsaScoreSheetBudget = fn () u64;
    pub const qsaScorePeakBlocks = fn (u64, u64, u64, bool, *[4]u64) []const u64;
    pub const qsaPrefillTransientBytesEngineFor = fn (u64, u64, u64, u64, u64, u64) u64;
    pub const warmQsaEnvCaches = fn () void;
    pub const qsaScoreFusedOverridePtr = fn () *?bool;
    pub const qsaScoreSheetMbOverridePtr = fn () *?u64;
};

/// Coarse-grained GPU forward, MTP, HC, GDN, and QSA entrypoints (zero per-layer trampolines).
pub const Sigs = struct {
    // qwen4_forward
    pub const forwardQwen4With = fn (*Trunk, *ForwardCtx, mlx.mlx_array) anyerror!mlx.mlx_array;
    pub const forwardQwen4DecodeRows = fn (*Trunk, []const u32, []const *ForwardCtx, ?*?[]mlx.mlx_array) anyerror![]mlx.mlx_array;
    pub const forwardQwen4PrefillRows = fn (*Trunk, []const mlx.mlx_array, []const *ForwardCtx, []const *model_handle.PrefilledRow) anyerror!void;
    pub const forwardQwen4VerifyRows = fn (*Trunk, []const mlx.mlx_array, []const *ForwardCtx, []mlx.mlx_array, []mlx.mlx_array, []mlx.mlx_array) anyerror!void;
    pub const forwardMoeBatchedDecode = fn (*Trunk, []const u32, []const *ForwardCtx, []const u32, ?*?[]mlx.mlx_array) anyerror![]mlx.mlx_array;
    pub const qwen4VerifyRowsEligible = fn (*Trunk, []const mlx.mlx_array, []const *ForwardCtx) bool;
    pub const batchedGdnReady = fn (*const Trunk, []const *ForwardCtx) bool;
    pub const supportsBatchedGdnDecode = fn (*const Trunk) bool;
    pub const supportsBatchedQwen4Rows = fn (*const Trunk) bool;

    // qwen4_mtp + qwen4_mtp_batch
    pub const loadQwen4Mtp = fn (std.mem.Allocator, ModelConfig, *Weights, *[256]u8, mlx.mlx_stream) anyerror!?Qwen4Mtp;
    pub const evalQwen4MtpResident = fn (*const Qwen4Mtp) anyerror!void;
    pub const qwen4MtpLiveState = fn (*Qwen4MtpState) Qwen4MtpLive;
    pub const qwen4MtpLiveModule = fn (*Qwen4Mtp) Qwen4MtpLive;
    pub const qwen4MtpStateNew = fn (*Trunk) anyerror!Qwen4MtpState;
    pub const qwen4MtpActivate = fn (*Trunk, *Qwen4MtpState) void;
    pub const qwen4MtpRelease = fn (*Trunk, *Qwen4MtpState) void;
    pub const qwen4MtpReset = fn (*Trunk) anyerror!void;
    pub const qwen4MtpResetOwned = fn (*Trunk, bool) void;
    pub const qwen4MtpApplyKvQuant = fn (*Trunk, KVQuantConfig) anyerror!void;
    pub const qwen4MtpMarkQsaLeftover = fn (*Trunk, usize) anyerror!void;
    pub const qwen4MtpMarks = fn (*const Trunk) []const QsaHeadMark;
    pub const qwen4MtpShrinkToRows = fn (*Trunk) anyerror!void;
    pub const qwen4MtpTruncate = fn (*Trunk, usize) anyerror!void;
    pub const qwen4MtpAdopt = fn (*Trunk, *const KVCacheSnapshot, *const SSMCacheEntrySnapshot, []const QsaHeadMark, c_int, usize) anyerror!void;
    pub const qwen4MtpForward = fn (*Trunk, mlx.mlx_array, mlx.mlx_array, c_int, ?mrope.PositionContext, Qwen4MtpProject) anyerror!Qwen4MtpOut;
    pub const qwen4MtpForwardOn = fn (*Trunk, *Qwen4MtpState, mlx.mlx_array, mlx.mlx_array, c_int, ?mrope.PositionContext, Qwen4MtpProject) anyerror!Qwen4MtpOut;
    pub const qwen4MtpForwardBatched = fn (*Trunk, []const Qwen4MtpBatchRow, Qwen4MtpProject, u32) anyerror![]Qwen4MtpOut;
    pub const qwen4BuildDraftRerank = fn (*Trunk) anyerror!bool;
    pub const qwen4DraftRerankReady = fn (*Trunk) bool;
    pub const qwen4DraftSelect = fn (*Trunk, mlx.mlx_array, ?mlx.mlx_array) anyerror!mlx.mlx_array;
    pub const qwen4DraftShortlist = fn (*Trunk, mlx.mlx_array, ?mlx.mlx_array) anyerror!?mtp_mod.Shortlist;
    pub const qwen4DraftShortlistsBatched = fn (*Trunk, mlx.mlx_array, ?mlx.mlx_array, []mtp_mod.Shortlist) anyerror!bool;
    pub const qwen4DraftSelectBatched = fn (*Trunk, mlx.mlx_array, ?mlx.mlx_array) anyerror!mlx.mlx_array;
    pub const mtpBatchForwardStep = fn (*Trunk, []const *Qwen4MtpState, []const spec_types.MtpBatchRowView, u32, u32, mtp_mod.StepWant, []mtp_mod.StepOut) anyerror!void;

    // qwen4_hc
    pub const warmDraftPle = fn (*Trunk, []const *ForwardCtx, []const []const u32) void;
    pub const prepareSharedCache = fn (mlx.mlx_stream, f32) anyerror!void;
    pub const settleHcFused8D = fn (*Trunk) anyerror!void;

    // qwen4_gdn + gdn_decode
    pub const prepareSharedConstants = fn (*Trunk) anyerror!void;
    pub const prepareFoldAndReplay = fn (GdnGeometry, c_int, mlx.mlx_dtype, mlx.mlx_dtype, mlx.mlx_dtype, bool, mlx.mlx_array, mlx.mlx_array, mlx.mlx_array, mlx.mlx_stream) anyerror!void;

    // qwen4_qsa*
    pub const warmPackedGather = fn (*Trunk) anyerror!void;
    pub const settleQsaAttnWidth = fn (mlx.mlx_stream, *const ModelConfig, KVQuantConfig) anyerror!void;
    pub const settleQsaAttnSlabWidth = fn (mlx.mlx_stream, *const ModelConfig, KVQuantConfig) anyerror!void;
    pub const qsaNaxArm = fn (mlx.mlx_stream) anyerror!void;
    pub const qsaScoreFusedArm = fn (mlx.mlx_stream) anyerror!void;
    pub const makeSelectAhead = fn (mlx.mlx_stream, c_int) anyerror!void;
};

inline fn callPolicy(comptime name: []const u8, args: std.meta.ArgsTuple(@field(HostPolicySigs, name))) @typeInfo(@field(HostPolicySigs, name)).@"fn".return_type.? {
    return unit_call.callTyped("sushi_qwen4_policy_" ++ name, @field(HostPolicySigs, name), args);
}

inline fn call(comptime name: []const u8, args: std.meta.ArgsTuple(@field(Sigs, name))) @typeInfo(@field(Sigs, name)).@"fn".return_type.? {
    return unit_call.callTyped("sushi_qwen4_forward_" ++ name, @field(Sigs, name), args);
}

// ── Host-safe policy queries ──
pub fn gdnVerifyFoldFor(seq_len: c_int) bool {
    return callPolicy("gdnVerifyFoldFor", .{seq_len});
}
pub fn specStateSlotsFor(cfg: *const ModelConfig) u64 {
    return callPolicy("specStateSlotsFor", .{cfg});
}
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
pub fn warmQsaEnvCaches() void {
    return callPolicy("warmQsaEnvCaches", .{});
}
pub fn qsaScoreFusedOverridePtr() *?bool {
    return callPolicy("qsaScoreFusedOverridePtr", .{});
}
pub fn qsaScoreSheetMbOverridePtr() *?u64 {
    return callPolicy("qsaScoreSheetMbOverridePtr", .{});
}

// ── GPU forward entrypoints ──
pub fn forwardQwen4With(self: *Trunk, ctx: *ForwardCtx, token_ids: mlx.mlx_array) anyerror!mlx.mlx_array {
    return call("forwardQwen4With", .{ self, ctx, token_ids });
}
pub fn forwardQwen4DecodeRows(self: *Trunk, next_tokens: []const u32, ctxs: []const *ForwardCtx, hidden_rows: ?*?[]mlx.mlx_array) anyerror![]mlx.mlx_array {
    return call("forwardQwen4DecodeRows", .{ self, next_tokens, ctxs, hidden_rows });
}
pub fn forwardQwen4PrefillRows(self: *Trunk, token_rows: []const mlx.mlx_array, ctxs: []const *ForwardCtx, rows: []const *model_handle.PrefilledRow) anyerror!void {
    return call("forwardQwen4PrefillRows", .{ self, token_rows, ctxs, rows });
}
pub fn forwardQwen4VerifyRows(self: *Trunk, token_rows: []const mlx.mlx_array, ctxs: []const *ForwardCtx, out_logits: []mlx.mlx_array, out_last: []mlx.mlx_array, out_all: []mlx.mlx_array) anyerror!void {
    return call("forwardQwen4VerifyRows", .{ self, token_rows, ctxs, out_logits, out_last, out_all });
}
pub fn forwardMoeBatchedDecode(self: *Trunk, next_tokens: []const u32, ctxs: []const *ForwardCtx, rope_offsets: []const u32, hidden_rows: ?*?[]mlx.mlx_array) anyerror![]mlx.mlx_array {
    return call("forwardMoeBatchedDecode", .{ self, next_tokens, ctxs, rope_offsets, hidden_rows });
}
pub fn qwen4VerifyRowsEligible(self: *Trunk, token_rows: []const mlx.mlx_array, ctxs: []const *ForwardCtx) bool {
    return call("qwen4VerifyRowsEligible", .{ self, token_rows, ctxs });
}
pub fn batchedGdnReady(self: *const Trunk, ctxs: []const *ForwardCtx) bool {
    return call("batchedGdnReady", .{ self, ctxs });
}
pub fn supportsBatchedGdnDecode(self: *const Trunk) bool {
    return call("supportsBatchedGdnDecode", .{self});
}
pub fn supportsBatchedQwen4Rows(self: *const Trunk) bool {
    return call("supportsBatchedQwen4Rows", .{self});
}

// ── MTP entrypoints ──
pub fn loadQwen4Mtp(allocator: std.mem.Allocator, config: ModelConfig, weights: *Weights, name_buf: *[256]u8, s: mlx.mlx_stream) anyerror!?Qwen4Mtp {
    return call("loadQwen4Mtp", .{ allocator, config, weights, name_buf, s });
}
pub fn evalQwen4MtpResident(mtp_head: *const Qwen4Mtp) anyerror!void {
    return call("evalQwen4MtpResident", .{mtp_head});
}
pub fn qwen4MtpLiveState(st: *Qwen4MtpState) Qwen4MtpLive {
    return call("qwen4MtpLiveState", .{st});
}
pub fn qwen4MtpLiveModule(m: *Qwen4Mtp) Qwen4MtpLive {
    return call("qwen4MtpLiveModule", .{m});
}
pub fn qwen4MtpStateNew(self: *Trunk) anyerror!Qwen4MtpState {
    return call("qwen4MtpStateNew", .{self});
}
pub fn qwen4MtpActivate(self: *Trunk, st: *Qwen4MtpState) void {
    return call("qwen4MtpActivate", .{ self, st });
}
pub fn qwen4MtpRelease(self: *Trunk, st: *Qwen4MtpState) void {
    return call("qwen4MtpRelease", .{ self, st });
}
pub fn qwen4MtpReset(self: *Trunk) anyerror!void {
    return call("qwen4MtpReset", .{self});
}
pub fn qwen4MtpResetOwned(self: *Trunk, enable_mtp: bool) void {
    return call("qwen4MtpResetOwned", .{ self, enable_mtp });
}
pub fn qwen4MtpApplyKvQuant(self: *Trunk, kv: KVQuantConfig) anyerror!void {
    return call("qwen4MtpApplyKvQuant", .{ self, kv });
}
pub fn qwen4MtpMarkQsaLeftover(self: *Trunk, row: usize) anyerror!void {
    return call("qwen4MtpMarkQsaLeftover", .{ self, row });
}
pub fn qwen4MtpMarks(self: *const Trunk) []const QsaHeadMark {
    return call("qwen4MtpMarks", .{self});
}
pub fn qwen4MtpShrinkToRows(self: *Trunk) anyerror!void {
    return call("qwen4MtpShrinkToRows", .{self});
}
pub fn qwen4MtpTruncate(self: *Trunk, len: usize) anyerror!void {
    return call("qwen4MtpTruncate", .{ self, len });
}
pub fn qwen4MtpAdopt(self: *Trunk, kv_snap: *const KVCacheSnapshot, aux: *const SSMCacheEntrySnapshot, marks: []const QsaHeadMark, pos_base: c_int, want: usize) anyerror!void {
    return call("qwen4MtpAdopt", .{ self, kv_snap, aux, marks, pos_base, want });
}
pub fn qwen4MtpForward(self: *Trunk, stream_prev: mlx.mlx_array, token_ids_in: mlx.mlx_array, pos_offset: c_int, mrope_ctx: ?mrope.PositionContext, project: Qwen4MtpProject) anyerror!Qwen4MtpOut {
    return call("qwen4MtpForward", .{ self, stream_prev, token_ids_in, pos_offset, mrope_ctx, project });
}
pub fn qwen4MtpForwardOn(self: *Trunk, st: *Qwen4MtpState, stream_prev: mlx.mlx_array, token_ids_in: mlx.mlx_array, pos_offset: c_int, mrope_ctx: ?mrope.PositionContext, project: Qwen4MtpProject) anyerror!Qwen4MtpOut {
    return call("qwen4MtpForwardOn", .{ self, st, stream_prev, token_ids_in, pos_offset, mrope_ctx, project });
}
pub fn qwen4MtpForwardBatched(self: *Trunk, rows: []const Qwen4MtpBatchRow, project: Qwen4MtpProject, depth: u32) anyerror![]Qwen4MtpOut {
    return call("qwen4MtpForwardBatched", .{ self, rows, project, depth });
}
pub fn qwen4BuildDraftRerank(self: *Trunk) anyerror!bool {
    return call("qwen4BuildDraftRerank", .{self});
}
pub fn qwen4DraftRerankReady(self: *Trunk) bool {
    return call("qwen4DraftRerankReady", .{self});
}
pub fn qwen4DraftSelect(self: *Trunk, x: mlx.mlx_array, suppress_mask: ?mlx.mlx_array) anyerror!mlx.mlx_array {
    return call("qwen4DraftSelect", .{ self, x, suppress_mask });
}
pub fn qwen4DraftShortlist(self: *Trunk, x: mlx.mlx_array, suppress_mask: ?mlx.mlx_array) anyerror!?mtp_mod.Shortlist {
    return call("qwen4DraftShortlist", .{ self, x, suppress_mask });
}
pub fn qwen4DraftShortlistsBatched(self: *Trunk, x: mlx.mlx_array, suppress_mask: ?mlx.mlx_array, out: []mtp_mod.Shortlist) anyerror!bool {
    return call("qwen4DraftShortlistsBatched", .{ self, x, suppress_mask, out });
}
pub fn qwen4DraftSelectBatched(self: *Trunk, x: mlx.mlx_array, suppress_mask: ?mlx.mlx_array) anyerror!mlx.mlx_array {
    return call("qwen4DraftSelectBatched", .{ self, x, suppress_mask });
}
pub fn mtpBatchForwardStep(xfm: *Trunk, states: []const *Qwen4MtpState, rows_in: []const spec_types.MtpBatchRowView, step: u32, to: u32, want: mtp_mod.StepWant, outs: []mtp_mod.StepOut) anyerror!void {
    return call("mtpBatchForwardStep", .{ xfm, states, rows_in, step, to, want, outs });
}

// ── HC / GDN / QSA warmup & settle entrypoints ──
pub fn warmDraftPle(self: *Trunk, ctxs: []const *ForwardCtx, tokens: []const []const u32) void {
    return call("warmDraftPle", .{ self, ctxs, tokens });
}
pub fn prepareSharedCache(s: mlx.mlx_stream, eps: f32) anyerror!void {
    return call("prepareSharedCache", .{ s, eps });
}
pub fn settleHcFused8D(xfm: *Trunk) anyerror!void {
    return call("settleHcFused8D", .{xfm});
}
pub fn prepareSharedConstants(self: *Trunk) anyerror!void {
    return call("prepareSharedConstants", .{self});
}
pub fn prepareFoldAndReplay(g: GdnGeometry, max_seq: c_int, state_dtype: mlx.mlx_dtype, gate_dtype: mlx.mlx_dtype, a_log_dtype: mlx.mlx_dtype, swish: bool, q_scale: mlx.mlx_array, k_scale: mlx.mlx_array, eps: mlx.mlx_array, s: mlx.mlx_stream) anyerror!void {
    return call("prepareFoldAndReplay", .{ g, max_seq, state_dtype, gate_dtype, a_log_dtype, swish, q_scale, k_scale, eps, s });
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
