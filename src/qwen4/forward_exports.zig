//! Qwen4 forward-compute C-ABI exports (`sushi_qwen4_forward_*` + `sushi_qwen4_policy_*`).
//!
//! Compiled exclusively inside `qwen4_forward.o` (`src/qwen4/forward_unit.zig`) under
//! `-Dunits=true`, and via `src/arch/registry.zig` under `-Dunits=false` and GPU tests.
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
const fwd_call = @import("qwen4_forward_call.zig");
const policy_exports = @import("forward_host_policy_exports.zig");
const qwen4_forward = @import("qwen4_forward.zig");
const qwen4_mtp = @import("qwen4_mtp.zig");
const qwen4_mtp_batch = @import("qwen4_mtp_batch.zig");
const qwen4_hc = @import("qwen4_hc.zig");
const qwen4_gdn = @import("qwen4_gdn.zig");
const gdn_decode = @import("gdn_decode.zig");
const qwen4_qsa = @import("qwen4_qsa.zig");
const qwen4_qsa_attn = @import("qwen4_qsa_attn.zig");
const qwen4_qsa_gather = @import("qwen4_qsa_gather.zig");
const qwen4_qsa_select = @import("qwen4_qsa_select.zig");
const qwen4_qsa_state = @import("qwen4_qsa_state.zig");

const Trunk = trunk_mod.Trunk;
const ForwardCtx = trunk_mod.ForwardCtx;
const ModelConfig = model_mod.ModelConfig;
const KVQuantConfig = kv_quant.KVQuantConfig;
const KVCacheSnapshot = trunk_mod.KVCacheSnapshot;
const SSMCacheEntrySnapshot = trunk_mod.SSMCacheEntrySnapshot;
const Weights = trunk_mod.Weights;
const QsaHeadMark = qwen4_qsa_state.QsaHeadMark;

pub const fns = struct {
    // qwen4_forward
    pub fn forwardQwen4With(self: *Trunk, ctx: *ForwardCtx, token_ids: mlx.mlx_array) anyerror!mlx.mlx_array {
        return qwen4_forward.forwardQwen4With(self, ctx, token_ids);
    }
    pub fn forwardQwen4DecodeRows(self: *Trunk, next_tokens: []const u32, ctxs: []const *ForwardCtx, hidden_rows: ?*?[]mlx.mlx_array) anyerror![]mlx.mlx_array {
        return qwen4_forward.forwardQwen4DecodeRows(self, next_tokens, ctxs, hidden_rows);
    }
    pub fn forwardQwen4PrefillRows(self: *Trunk, token_rows: []const mlx.mlx_array, ctxs: []const *ForwardCtx, rows: []const *model_handle.PrefilledRow) anyerror!void {
        return qwen4_forward.forwardQwen4PrefillRows(self, token_rows, ctxs, rows);
    }
    pub fn forwardQwen4VerifyRows(self: *Trunk, token_rows: []const mlx.mlx_array, ctxs: []const *ForwardCtx, out_logits: []mlx.mlx_array, out_last: []mlx.mlx_array, out_all: []mlx.mlx_array) anyerror!void {
        return qwen4_forward.forwardQwen4VerifyRows(self, token_rows, ctxs, out_logits, out_last, out_all);
    }
    pub fn forwardMoeBatchedDecode(self: *Trunk, next_tokens: []const u32, ctxs: []const *ForwardCtx, rope_offsets: []const u32, hidden_rows: ?*?[]mlx.mlx_array) anyerror![]mlx.mlx_array {
        return qwen4_forward.forwardMoeBatchedDecode(self, next_tokens, ctxs, rope_offsets, hidden_rows);
    }
    pub fn qwen4VerifyRowsEligible(self: *Trunk, token_rows: []const mlx.mlx_array, ctxs: []const *ForwardCtx) bool {
        return qwen4_forward.qwen4VerifyRowsEligible(self, token_rows, ctxs);
    }
    pub fn batchedGdnReady(self: *const Trunk, ctxs: []const *ForwardCtx) bool {
        return qwen4_forward.batchedGdnReady(self, ctxs);
    }
    pub fn supportsBatchedGdnDecode(self: *const Trunk) bool {
        return qwen4_forward.supportsBatchedGdnDecode(self);
    }
    pub fn supportsBatchedQwen4Rows(self: *const Trunk) bool {
        return qwen4_forward.supportsBatchedQwen4Rows(self);
    }

    // qwen4_mtp + qwen4_mtp_batch
    pub fn loadQwen4Mtp(allocator: std.mem.Allocator, config: ModelConfig, weights: *Weights, name_buf: *[256]u8, s: mlx.mlx_stream) anyerror!?fwd_call.Qwen4Mtp {
        return qwen4_mtp.loadQwen4Mtp(allocator, config, weights, name_buf, s);
    }
    pub fn evalQwen4MtpResident(mtp_head: *const fwd_call.Qwen4Mtp) anyerror!void {
        return qwen4_mtp.evalQwen4MtpResident(mtp_head);
    }
    pub fn qwen4MtpLiveState(st: *fwd_call.Qwen4MtpState) fwd_call.Qwen4MtpLive {
        return qwen4_mtp.qwen4MtpLiveState(st);
    }
    pub fn qwen4MtpLiveModule(m: *fwd_call.Qwen4Mtp) fwd_call.Qwen4MtpLive {
        return qwen4_mtp.qwen4MtpLiveModule(m);
    }
    pub fn qwen4MtpStateNew(self: *Trunk) anyerror!fwd_call.Qwen4MtpState {
        return qwen4_mtp.qwen4MtpStateNew(self);
    }
    pub fn qwen4MtpActivate(self: *Trunk, st: *fwd_call.Qwen4MtpState) void {
        qwen4_mtp.qwen4MtpActivate(self, st);
    }
    pub fn qwen4MtpRelease(self: *Trunk, st: *fwd_call.Qwen4MtpState) void {
        qwen4_mtp.qwen4MtpRelease(self, st);
    }
    pub fn qwen4MtpReset(self: *Trunk) anyerror!void {
        return qwen4_mtp.qwen4MtpReset(self);
    }
    pub fn qwen4MtpResetOwned(self: *Trunk, enable_mtp: bool) void {
        qwen4_mtp.qwen4MtpResetOwned(self, enable_mtp);
    }
    pub fn qwen4MtpApplyKvQuant(self: *Trunk, kv: KVQuantConfig) anyerror!void {
        return qwen4_mtp.qwen4MtpApplyKvQuant(self, kv);
    }
    pub fn qwen4MtpMarkQsaLeftover(self: *Trunk, row: usize) anyerror!void {
        return qwen4_mtp.qwen4MtpMarkQsaLeftover(self, row);
    }
    pub fn qwen4MtpMarks(self: *const Trunk) []const QsaHeadMark {
        return qwen4_mtp.qwen4MtpMarks(self);
    }
    pub fn qwen4MtpShrinkToRows(self: *Trunk) anyerror!void {
        return qwen4_mtp.qwen4MtpShrinkToRows(self);
    }
    pub fn qwen4MtpTruncate(self: *Trunk, len: usize) anyerror!void {
        return qwen4_mtp.qwen4MtpTruncate(self, len);
    }
    pub fn qwen4MtpAdopt(self: *Trunk, kv_snap: *const KVCacheSnapshot, aux: *const SSMCacheEntrySnapshot, marks: []const QsaHeadMark, pos_base: c_int, want: usize) anyerror!void {
        return qwen4_mtp.qwen4MtpAdopt(self, kv_snap, aux, marks, pos_base, want);
    }
    pub fn qwen4MtpForward(self: *Trunk, stream_prev: mlx.mlx_array, token_ids_in: mlx.mlx_array, pos_offset: c_int, mrope_ctx: ?mrope.PositionContext, project: fwd_call.Qwen4MtpProject) anyerror!fwd_call.Qwen4MtpOut {
        return qwen4_mtp.qwen4MtpForward(self, stream_prev, token_ids_in, pos_offset, mrope_ctx, project);
    }
    pub fn qwen4MtpForwardOn(self: *Trunk, st: *fwd_call.Qwen4MtpState, stream_prev: mlx.mlx_array, token_ids_in: mlx.mlx_array, pos_offset: c_int, mrope_ctx: ?mrope.PositionContext, project: fwd_call.Qwen4MtpProject) anyerror!fwd_call.Qwen4MtpOut {
        return qwen4_mtp.qwen4MtpForwardOn(self, st, stream_prev, token_ids_in, pos_offset, mrope_ctx, project);
    }
    pub fn qwen4MtpForwardBatched(self: *Trunk, rows: []const fwd_call.Qwen4MtpBatchRow, project: fwd_call.Qwen4MtpProject, depth: u32) anyerror![]fwd_call.Qwen4MtpOut {
        return qwen4_mtp.qwen4MtpForwardBatched(self, rows, project, depth);
    }
    pub fn qwen4BuildDraftRerank(self: *Trunk) anyerror!bool {
        return qwen4_mtp.qwen4BuildDraftRerank(self);
    }
    pub fn qwen4DraftRerankReady(self: *Trunk) bool {
        return qwen4_mtp.qwen4DraftRerankReady(self);
    }
    pub fn qwen4DraftSelect(self: *Trunk, x: mlx.mlx_array, suppress_mask: ?mlx.mlx_array) anyerror!mlx.mlx_array {
        return qwen4_mtp.qwen4DraftSelect(self, x, suppress_mask);
    }
    pub fn qwen4DraftShortlist(self: *Trunk, x: mlx.mlx_array, suppress_mask: ?mlx.mlx_array) anyerror!?mtp_mod.Shortlist {
        return qwen4_mtp.qwen4DraftShortlist(self, x, suppress_mask);
    }
    pub fn qwen4DraftShortlistsBatched(self: *Trunk, x: mlx.mlx_array, suppress_mask: ?mlx.mlx_array, out: []mtp_mod.Shortlist) anyerror!bool {
        return qwen4_mtp.qwen4DraftShortlistsBatched(self, x, suppress_mask, out);
    }
    pub fn qwen4DraftSelectBatched(self: *Trunk, x: mlx.mlx_array, suppress_mask: ?mlx.mlx_array) anyerror!mlx.mlx_array {
        return qwen4_mtp.qwen4DraftSelectBatched(self, x, suppress_mask);
    }
    pub fn mtpBatchForwardStep(xfm: *Trunk, states: []const *fwd_call.Qwen4MtpState, rows_in: []const spec_types.MtpBatchRowView, step: u32, to: u32, want: mtp_mod.StepWant, outs: []mtp_mod.StepOut) anyerror!void {
        return qwen4_mtp_batch.forwardStep(xfm, states, rows_in, step, to, want, outs);
    }

    // qwen4_hc
    pub fn warmDraftPle(self: *Trunk, ctxs: []const *ForwardCtx, tokens: []const []const u32) void {
        qwen4_hc.warmDraftPle(self, ctxs, tokens);
    }
    pub fn prepareSharedCache(s: mlx.mlx_stream, eps: f32) anyerror!void {
        return qwen4_hc.prepareSharedCache(s, eps);
    }
    pub fn settleHcFused8D(xfm: *Trunk) anyerror!void {
        return qwen4_hc.settleHcFused8D(xfm);
    }

    // qwen4_gdn + gdn_decode
    pub fn prepareSharedConstants(self: *Trunk) anyerror!void {
        return qwen4_gdn.prepareSharedConstants(self);
    }
    pub fn prepareFoldAndReplay(g: fwd_call.GdnGeometry, max_seq: c_int, state_dtype: mlx.mlx_dtype, gate_dtype: mlx.mlx_dtype, a_log_dtype: mlx.mlx_dtype, swish: bool, q_scale: mlx.mlx_array, k_scale: mlx.mlx_array, eps: mlx.mlx_array, s: mlx.mlx_stream) anyerror!void {
        return gdn_decode.prepareFoldAndReplay(g, max_seq, state_dtype, gate_dtype, a_log_dtype, swish, q_scale, k_scale, eps, s);
    }

    // qwen4_qsa*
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
};

pub fn exportAll() void {
    policy_exports.exportAll();
    unit_call.verifySigs(fwd_call.Sigs, fns);
    unit_call.exportAll("sushi_qwen4_forward_", fns);
}
