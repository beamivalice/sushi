//! Exported C-ABI entrypoints for `hy4flash_forward.o` (`src/hy4flash/forward_unit.zig`).
//!
//! Comptime-verified against `hy4_forward_call.Sigs` via `unit_call.verifySigs`.
//! Linked as hidden symbols from `hy4flash_forward.o` under `-Dunits=true`, and exported directly
//! from `src/arch/registry.zig` under `-Dunits=false` and GPU tests.
const std = @import("std");
const api = @import("../tensor/api.zig");
const Ops = @import("../tensor_ops.zig").Ops;
const kv_quant = @import("../kv_quant.zig");
const model_weights = @import("../model_weights.zig");
const engram_mod = @import("../engram_types.zig");
const trellis = @import("sushi_trellis");
const unit_call = @import("../unit_call.zig");

const hy4_config = @import("hy4_config.zig");
const types = @import("hy4_forward_types.zig");
const fwd_call = @import("hy4_forward_call.zig");
const policy_exports = @import("forward_host_policy_exports.zig");

const hy4_forward = @import("hy4_forward.zig");
const hy4_stq = @import("hy4_stq.zig");
const hy4_latent = @import("hy4_latent.zig");
const hy4_hc = @import("hy4_hc.zig");
const hy4_absorb = @import("hy4_absorb.zig");
const hy4_chain = @import("hy4_chain.zig");
const hy4_index = @import("hy4_index.zig");
const hy4_row = @import("hy4_row.zig");
const hy4_vision = @import("hy4_vision.zig");
const hy4_weights = @import("hy4_weights.zig");
const hy4_moe = @import("hy4_moe.zig");

const Arr = api.Arr;
const max_layers = hy4_config.max_layers;
const sym_i8_gs: u64 = 16;

pub const fns = struct {
    // ── Geometry & KV summary helpers ──
    pub fn dflyQueryWidth() u32 {
        return hy4_config.verify_rows_max - 1;
    }
    pub fn dflyVerifyWidth() u32 {
        return hy4_config.verify_rows_max;
    }
    pub fn kvBytesPerSparseToken(kv: kv_quant.KVQuantConfig) u64 {
        const lat: u64 = 512;
        const rope: u64 = 64;
        const latent: u64 = switch (kv.scheme) {
            .sym_i8 => lat + (lat / sym_i8_gs) * 2,
            else => lat * 2,
        };
        return latent + rope * 2;
    }

    // ── hy4_forward mutable policy readers ──
    pub fn fwdBackMixOn() bool {
        return hy4_forward.back_mix_on;
    }
    pub fn fwdCoreKernelOn() bool {
        return hy4_forward.core_kernel_on;
    }
    pub fn fwdWidenBlockBytes() u64 {
        return hy4_forward.widen_block_bytes;
    }

    // ── hy4_forward ──
    pub fn fwdAbsorbQueryRows(o: *Ops, q_raw: Arr, w: types.Attn, g: types.AttnGeometry) anyerror!Arr {
        return hy4_forward.absorbQueryRows(o, q_raw, w, g);
    }
    pub fn fwdAbsorbServes(s: api.Stream, kv_b: Arr, g: types.AttnGeometry, rows: c_int) bool {
        return hy4_forward.absorbServes(s, kv_b, g, rows);
    }
    pub fn fwdAbsorbValueGatedRows(o: *Ops, u_rows: Arr, gate_rows: Arr, w: types.Attn, g: types.AttnGeometry) anyerror!Arr {
        return hy4_forward.absorbValueGatedRows(o, u_rows, gate_rows, w, g);
    }
    pub fn fwdAdditive(o: *Ops, keep: Arr) anyerror!Arr {
        return hy4_forward.additive(o, keep);
    }
    pub fn fwdAttend(o: *Ops, x: Arr, q: Arr, c: Arr, k_pe: Arr, w: types.Attn, g: types.AttnGeometry, mask: Arr, at: ?types.At) anyerror!Arr {
        return hy4_forward.attend(o, x, q, c, k_pe, w, g, mask, at);
    }
    pub fn fwdAttendCoreGated(o: *Ops, in: types.SpanIn, q: Arr, core: types.CoreKeys, w: types.Attn, g: types.AttnGeometry, at: ?types.At) anyerror!Arr {
        return hy4_forward.attendCoreGated(o, in, q, core, w, g, at);
    }
    pub fn fwdAttendDirectGated(o: *Ops, in: types.SpanIn, q: Arr, keys: types.DirectKeys, keep_mask: ?Arr, w: types.Attn, g: types.AttnGeometry, at: ?types.At) anyerror!Arr {
        return hy4_forward.attendDirectGated(o, in, q, keys, keep_mask, w, g, at);
    }
    pub fn fwdAttendDrafter(o: *Ops, in: types.SpanIn, q: Arr, c: Arr, k_pe: Arr, w: types.Attn, g: types.AttnGeometry, mask: Arr) anyerror!Arr {
        return hy4_forward.attendDrafter(o, in, q, c, k_pe, w, g, mask);
    }
    pub fn fwdAttendGated(o: *Ops, in: types.SpanIn, q: Arr, c: Arr, k_pe: Arr, w: types.Attn, g: types.AttnGeometry, mask: Arr, at: ?types.At) anyerror!Arr {
        return hy4_forward.attendGated(o, in, q, c, k_pe, w, g, mask, at);
    }
    pub fn fwdAttendGatedCausal(o: *Ops, in: types.SpanIn, q: Arr, c: Arr, k_pe: Arr, w: types.Attn, g: types.AttnGeometry, p0: c_int, window: c_int, at: ?types.At) anyerror!Arr {
        return hy4_forward.attendGatedCausal(o, in, q, c, k_pe, w, g, p0, window, at);
    }
    pub fn fwdAttendGatedFull(o: *Ops, in: types.SpanIn, q: Arr, c: Arr, k_pe: Arr, w: types.Attn, g: types.AttnGeometry, p0: c_int, at: ?types.At) anyerror!Arr {
        return hy4_forward.attendGatedFull(o, in, q, c, k_pe, w, g, p0, at);
    }
    pub fn fwdAttendGatedRing(o: *Ops, in: types.SpanIn, q: Arr, c: Arr, k_pe: Arr, w: types.Attn, g: types.AttnGeometry, p0: c_int, window: c_int, ring_p0: c_int, at: ?types.At) anyerror!Arr {
        return hy4_forward.attendGatedRing(o, in, q, c, k_pe, w, g, p0, window, ring_p0, at);
    }
    pub fn fwdAttendJoinedGated(gpa: std.mem.Allocator, o: *Ops, out: []Arr, qs: []const Arr, q_raws: []const ?Arr, gates: []const Arr, cs: []const Arr, pes: []const Arr, w: types.Attn, g: types.AttnGeometry) anyerror!void {
        return hy4_forward.attendJoinedGated(gpa, o, out, qs, q_raws, gates, cs, pes, w, g);
    }
    pub fn fwdAttendJoinedLatent(gpa: std.mem.Allocator, o: *Ops, q_lat_rows: Arr, q_pe_rows: Arr, cs: []const Arr, pes: []const Arr, w: types.Attn, g: types.AttnGeometry) anyerror!Arr {
        return hy4_forward.attendJoinedLatent(gpa, o, q_lat_rows, q_pe_rows, cs, pes, w, g);
    }
    pub fn fwdAttendJoinedLatentStacked(o: *Ops, q_lat_rows: Arr, q_pe_rows: Arr, c_l: Arr, pe_l: Arr, w: types.Attn, g: types.AttnGeometry) anyerror!Arr {
        return hy4_forward.attendJoinedLatentStacked(o, q_lat_rows, q_pe_rows, c_l, pe_l, w, g);
    }
    pub fn fwdAttendRowsGated(o: *Ops, in: types.SpanIn, q: Arr, c_g_flat: Arr, pe_g_flat: Arr, keep: Arr, w: types.Attn, g: types.AttnGeometry, at: ?types.At) anyerror!Arr {
        return hy4_forward.attendRowsGated(o, in, q, c_g_flat, pe_g_flat, keep, w, g, at);
    }
    pub fn fwdAttendStraddleGated(o: *Ops, in: types.SpanIn, q: Arr, cut: c_int, c: Arr, k_pe: Arr, p0: c_int, c_g_flat: Arr, pe_g_flat: Arr, keep: Arr, w: types.Attn, g: types.AttnGeometry, at: ?types.At) anyerror!Arr {
        return hy4_forward.attendStraddleGated(o, in, q, cut, c, k_pe, p0, c_g_flat, pe_g_flat, keep, w, g, at);
    }
    pub fn fwdCacheBiased(o: *Ops, w: types.Router, pen: ?Arr) anyerror!types.Router {
        return hy4_forward.cacheBiased(o, w, pen);
    }
    pub fn fwdCausalLatent(o: *Ops, q_lat: Arr, q_pe: Arr, c: Arr, k_pe: Arr, w: types.Attn, g: types.AttnGeometry, mask_spec: types.MaskSpec) anyerror!Arr {
        return hy4_forward.causalLatent(o, q_lat, q_pe, c, k_pe, w, g, mask_spec);
    }
    pub fn fwdCausalMask(o: *Ops, t: c_int, n: c_int, p0: c_int, window: c_int) anyerror!Arr {
        return hy4_forward.causalMask(o, t, n, p0, window);
    }
    pub fn fwdCoreAbsorbServes(s: api.Stream, kv_b: Arr, g: types.AttnGeometry, rows: c_int) bool {
        return hy4_forward.coreAbsorbServes(s, kv_b, g, rows);
    }
    pub fn fwdCoreServes(s: api.Stream, w: types.Attn, g: types.AttnGeometry, rows: c_int) bool {
        return hy4_forward.coreServes(s, w, g, rows);
    }
    pub fn fwdDirectAttnFits(s: api.Stream, w: types.Attn, g: types.AttnGeometry, n: c_int, rows: c_int, kv_off: bool, kv_bits: u8, kv_group_size: u32) bool {
        return hy4_forward.directAttnFits(s, w, g, n, rows, kv_off, kv_bits, kv_group_size);
    }
    pub fn fwdEngramAdd(o: *Ops, h: Arr, rows: Arr, live: Arr, w: types.Engram, at: ?types.At) anyerror!Arr {
        return hy4_forward.engramAdd(o, h, rows, live, w, at);
    }
    pub fn fwdExpand(o: *Ops, h: Arr, post: Arr, y: Arr) anyerror!Arr {
        return hy4_forward.expand(o, h, post, y);
    }
    pub fn fwdExpandNormMixNorm(o: *Ops, h: Arr, post: Arr, y: Arr, y_norm_w: Arr, y_eps: f32, w: types.Mix, n: c_int, magnitude: f32, eps: f32, norm_eps: f32, norm_w: Arr) anyerror!types.Expanded {
        return hy4_forward.expandNormMixNorm(o, h, post, y, y_norm_w, y_eps, w, n, magnitude, eps, norm_eps, norm_w);
    }
    pub fn fwdExpandWhole(o: *Ops, h: Arr, post: Arr, y: Arr, o_left: types.OLeft, attn_w: types.Attn, o_eps: f32, w: types.Mix, hc_n: c_int, magnitude: f32, eps: f32, norm_eps: f32, norm_w: Arr) anyerror!types.Expanded {
        return hy4_forward.expandWhole(o, h, post, y, o_left, attn_w, o_eps, w, hc_n, magnitude, eps, norm_eps, norm_w);
    }
    pub fn fwdExpertLatent(o: *Ops, x: Arr, w: types.Lin, at: ?types.At) anyerror!Arr {
        return hy4_forward.expertLatent(o, x, w, at);
    }
    pub fn fwdHead(o: *Ops, h: Arr, w: types.Mix, n: c_int, eps: f32, norm_eps: f32) anyerror!Arr {
        return hy4_forward.head(o, h, w, n, eps, norm_eps);
    }
    pub fn fwdHeadNorm(o: *Ops, h: Arr, w: types.Mix, n: c_int, eps: f32, norm_eps: f32, norm_w: Arr) anyerror!Arr {
        return hy4_forward.headNorm(o, h, w, n, eps, norm_eps, norm_w);
    }
    pub fn fwdHostPicks(gpa: std.mem.Allocator, o: *Ops, picks: Arr, result: ?u32) anyerror![]u32 {
        return hy4_forward.hostPicks(gpa, o, picks, result);
    }
    pub fn fwdHostPicksAsyncInto(gpa: std.mem.Allocator, out: *std.ArrayList(u32), o: *Ops, picks: Arr, result: ?u32) anyerror![]u32 {
        return hy4_forward.hostPicksAsyncInto(gpa, out, o, picks, result);
    }
    pub fn fwdHostPicksInto(gpa: std.mem.Allocator, out: *std.ArrayList(u32), o: *Ops, picks: Arr, result: ?u32) anyerror![]u32 {
        return hy4_forward.hostPicksInto(gpa, out, o, picks, result);
    }
    pub fn fwdIndexPrepare(o: *Ops, x: Arr, q_resid: Arr, pooled: Arr, w: types.Indexer, g: types.IndexerGeometry, p0: c_int, r0: c_int, span: c_int) anyerror!?types.IndexIn {
        return hy4_forward.indexPrepare(o, x, q_resid, pooled, w, g, p0, r0, span);
    }
    pub fn fwdIsVerifyBlock(rows: c_int) bool {
        return hy4_forward.isVerifyBlock(rows);
    }
    pub fn fwdLandRows(o: *Ops, sum: *Arr, value: Arr, ids: []const u32) anyerror!void {
        return hy4_forward.landRows(o, sum, value, ids);
    }
    pub fn fwdLandRowsAsync(o: *Ops, sum: *Arr, value: Arr, ids: []const u32) anyerror!void {
        return hy4_forward.landRowsAsync(o, sum, value, ids);
    }
    pub fn fwdLinear(o: *Ops, x: Arr, lin: types.Lin) anyerror!Arr {
        return hy4_forward.linear(o, x, lin);
    }
    pub fn fwdLinearF32(o: *Ops, x: Arr, w: Arr) anyerror!Arr {
        return hy4_forward.linearF32(o, x, w);
    }
    pub fn fwdLinearInputDtype(lin: types.Lin) api.Dtype {
        return hy4_forward.linearInputDtype(lin);
    }
    pub fn fwdLinearSpans(o: *Ops, x: Arr, lin: types.Lin, span: c_int) anyerror!Arr {
        return hy4_forward.linearSpans(o, x, lin, span);
    }
    pub fn fwdLinearStored(o: *Ops, x: Arr, lin: types.Lin) anyerror!Arr {
        return hy4_forward.linearStored(o, x, lin);
    }
    pub fn fwdMixNorm(o: *Ops, h: Arr, w: types.Mix, n: c_int, magnitude: f32, eps: f32, norm_eps: f32, norm_w: Arr) anyerror!types.Mixed {
        return hy4_forward.mixNorm(o, h, w, n, magnitude, eps, norm_eps, norm_w);
    }
    pub fn fwdMoe(gpa: std.mem.Allocator, o: *Ops, x: Arr, w: types.Moe, g: types.MoeGeometry, at: ?types.At) anyerror!types.MoeOut {
        return hy4_forward.moe(gpa, o, x, w, g, at);
    }
    pub fn fwdMoeFinish(o: *Ops, x: Arr, w: types.Moe, g: types.MoeGeometry, routed: Arr, at: ?types.At) anyerror!Arr {
        return hy4_forward.moeFinish(o, x, w, g, routed, at);
    }
    pub fn fwdMoeFinishBack(o: *Ops, x: Arr, w: types.Moe, g: types.MoeGeometry, routed: Arr, at: ?types.At, back: ?types.Back) anyerror!types.Fin {
        return hy4_forward.moeFinishBack(o, x, w, g, routed, at, back);
    }
    pub fn fwdMoeFinishWithShared(o: *Ops, x: Arr, w: types.Moe, g: types.MoeGeometry, routed: Arr, shared: Arr, at: ?types.At) anyerror!Arr {
        return hy4_forward.moeFinishWithShared(o, x, w, g, routed, shared, at);
    }
    pub fn fwdMoeShared(o: *Ops, x: Arr, w: types.Moe, at: ?types.At) anyerror!Arr {
        return hy4_forward.moeShared(o, x, w, at);
    }
    pub fn fwdNorm(o: *Ops, x: Arr, w: Arr, eps: f32) anyerror!Arr {
        return hy4_forward.norm(o, x, w, eps);
    }
    pub fn fwdOPartsReady(o: *Ops, h: Arr, w: types.Mix, attn_w: types.Attn) bool {
        return hy4_forward.oPartsReady(o, h, w, attn_w);
    }
    pub fn fwdOutput(o: *Ops, gated: Arr, w: types.Attn, g: types.AttnGeometry, span: ?c_int) anyerror!Arr {
        return hy4_forward.output(o, gated, w, g, span);
    }
    pub fn fwdOutputWhole(o: *Ops, gated: Arr, w: types.Attn, g: types.AttnGeometry, o_left: ?*types.OLeft) anyerror!Arr {
        return hy4_forward.outputWhole(o, gated, w, g, o_left);
    }
    pub fn fwdPlaceExperts(gpa: std.mem.Allocator, s: api.Stream, placed: *Arr, lat: Arr, weights: Arr, picks: ?[]const u32, rows: []const u32, g: types.MoeGeometry, gate_up_bank: Arr, down_bank: Arr, tap: ?types.ExpertTap) anyerror!void {
        return hy4_forward.placeExperts(gpa, s, placed, lat, weights, picks, rows, g, gate_up_bank, down_bank, tap);
    }
    pub fn fwdPlacedZeros(s: api.Stream, t: c_int, k: c_int, l: c_int) anyerror!Arr {
        return hy4_forward.placedZeros(s, t, k, l);
    }
    pub fn fwdPool(o: *Ops, keys: Arr, w: types.Indexer, g: types.IndexerGeometry) anyerror!Arr {
        return hy4_forward.pool(o, keys, w, g);
    }
    pub fn fwdProject(o: *Ops, x: Arr, w: types.Attn, g: types.AttnGeometry, pos0: c_int) anyerror!types.Projected {
        return hy4_forward.project(o, x, w, g, pos0);
    }
    pub fn fwdProjectAsQInto(o: *Ops, x: Arr, w: types.Attn, g: types.AttnGeometry, pos0: c_int, c_dt: api.Dtype, q_dt: api.Dtype, into: ?types.FrontInto) anyerror!types.Projected {
        return hy4_forward.projectAsQInto(o, x, w, g, pos0, c_dt, q_dt, into);
    }
    pub fn fwdProjectRowsJoined(o: *Ops, x: Arr, w: types.Attn, g: types.AttnGeometry, positions: []const c_int, c_dt: api.Dtype, q_dt: api.Dtype) anyerror!types.ProjectedJoined {
        return hy4_forward.projectRowsJoined(o, x, w, g, positions, c_dt, q_dt);
    }
    pub fn fwdProjectRowsJoinedFull(o: *Ops, x: Arr, w: types.Attn, g: types.AttnGeometry, positions: []const c_int, c_dt: api.Dtype, q_dt: api.Dtype) anyerror!types.ProjectedJoined {
        return hy4_forward.projectRowsJoinedFull(o, x, w, g, positions, c_dt, q_dt);
    }
    pub fn fwdRecalledAt(o: *Ops, x: Arr, q_resid: Arr, pooled: Arr, w: types.Indexer, g: types.IndexerGeometry, p0: c_int, n: c_int) anyerror!types.Recalled {
        return hy4_forward.recalledAt(o, x, q_resid, pooled, w, g, p0, n);
    }
    pub fn fwdRecalledFromProjected(o: *Ops, q_rows: Arr, hw: Arr, pooled: Arr, g: types.IndexerGeometry, p0: c_int, n: c_int) anyerror!types.Recalled {
        return hy4_forward.recalledFromProjected(o, q_rows, hw, pooled, g, p0, n);
    }
    pub fn fwdRecalledPrepared(o: *Ops, idx: types.IndexIn, r0: c_int, r1: c_int, pooled_groups: c_int, g: types.IndexerGeometry, p0: c_int, n: c_int) anyerror!types.Recalled {
        return hy4_forward.recalledPrepared(o, idx, r0, r1, pooled_groups, g, p0, n);
    }
    pub fn fwdRoute(o: *Ops, x: Arr, w: types.Router, k: c_int, scale: f32) anyerror!types.Routed {
        return hy4_forward.route(o, x, w, k, scale);
    }
    pub fn fwdRouteMapped(o: *Ops, x: Arr, w: types.Router, k: c_int, scale: f32, map: ?Arr) anyerror!types.MappedRoute {
        return hy4_forward.routeMapped(o, x, w, k, scale, map);
    }
    pub fn fwdRoutedBatched(gpa: std.mem.Allocator, s: api.Stream, lat: []const Arr, weights: []const Arr, bank_rows: []const u32, experts: []const u32, g: types.MoeGeometry, gate_up_bank: Arr, down_bank: Arr, at: ?types.At, sums: []Arr) anyerror!void {
        return hy4_forward.routedBatched(gpa, s, lat, weights, bank_rows, experts, g, gate_up_bank, down_bank, at, sums);
    }
    pub fn fwdRoutedExperts(gpa: std.mem.Allocator, s: api.Stream, lat: Arr, weights: Arr, picks: ?[]const u32, rows: []const u32, g: types.MoeGeometry, gate_up_bank: Arr, down_bank: Arr, tap: ?types.ExpertTap) anyerror!Arr {
        return hy4_forward.routedExperts(gpa, s, lat, weights, picks, rows, g, gate_up_bank, down_bank, tap);
    }
    pub fn fwdRowsLatent(o: *Ops, q_lat_h: Arr, q_pe_h: Arr, c_g_flat: Arr, pe_g_flat: Arr, keep: Arr, w: types.Attn, g: types.AttnGeometry) anyerror!Arr {
        return hy4_forward.rowsLatent(o, q_lat_h, q_pe_h, c_g_flat, pe_g_flat, keep, w, g);
    }
    pub fn fwdSelectedWidth(rows: Arr) c_int {
        return hy4_forward.selectedWidth(rows);
    }
    pub fn fwdSelectionSplits(g: types.IndexerGeometry, p0: c_int, t: c_int) bool {
        return hy4_forward.selectionSplits(g, p0, t);
    }
    pub fn fwdSumPlaced(s: api.Stream, placed: Arr, t: c_int, k: c_int) anyerror!Arr {
        return hy4_forward.sumPlaced(s, placed, t, k);
    }
    pub fn fwdSwiglu(o: *Ops, x: Arr, w: types.Swiglu, at: ?types.At) anyerror!Arr {
        return hy4_forward.swiglu(o, x, w, at);
    }
    pub fn fwdSwigluNormed(o: *Ops, x: Arr, w: types.Swiglu, norm_w: Arr, eps: f32, at: ?types.At) anyerror!Arr {
        return hy4_forward.swigluNormed(o, x, w, norm_w, eps, at);
    }
    pub fn fwdTokenKeys(o: *Ops, x: Arr, w: types.Indexer, g: types.IndexerGeometry) anyerror!Arr {
        return hy4_forward.tokenKeys(o, x, w, g);
    }

    // ── hy4_stq ──
    pub fn stqApplyPreparedStored(o: *Ops, prepared: Arr, b: types.Bank) anyerror!Arr {
        return hy4_stq.applyPreparedStored(o, prepared, b);
    }
    pub fn stqApplyWith(o: *Ops, x: Arr, b: types.Bank, lm_head_nax: bool) anyerror!Arr {
        return hy4_stq.applyWith(o, x, b, lm_head_nax);
    }
    pub fn stqLoad(w: *const model_weights.Weights, base: []const u8, dec: ?trellis.format.Decode, owned: *std.ArrayList(Arr), gpa: std.mem.Allocator, s: api.Stream) anyerror!?types.Bank {
        return hy4_stq.load(w, base, dec, owned, gpa, s);
    }
    pub fn stqLoadExperts(w: *model_weights.Weights, l: usize, s: api.Stream, gpa: std.mem.Allocator) anyerror!?trellis.Ragged {
        return hy4_stq.loadExperts(w, l, s, gpa);
    }
    pub fn stqMakeIdentityBf16(gpa: std.mem.Allocator, s: api.Stream, in: usize) anyerror!Arr {
        return hy4_stq.makeIdentityBf16(gpa, s, in);
    }
    pub fn stqReadQuant(io: std.Io, gpa: std.mem.Allocator, dir: []const u8) anyerror!types.Quant {
        return hy4_stq.readQuant(io, gpa, dir);
    }
    pub fn stqRouted(s: api.Stream, dec: trellis.format.Decode, limit: f32, rb: *const trellis.Ragged, lat: Arr, picks: Arr, weights: Arr) anyerror!Arr {
        return hy4_stq.routed(s, dec, limit, rb, lat, picks, weights);
    }
    pub fn stqRoutedAsWith(s: api.Stream, dec: trellis.format.Decode, limit: f32, rb: *const trellis.Ragged, lat: Arr, picks: Arr, weights: Arr, out_dt: api.Dtype, routed_nax: bool) anyerror!Arr {
        return hy4_stq.routedAsWith(s, dec, limit, rb, lat, picks, weights, out_dt, routed_nax);
    }

    // ── hy4_latent ──
    pub fn latentAppend(s: api.Stream, c: Arr, k_pe: Arr, dsts: []const Arr, start_row: c_int, ring_len: c_int) anyerror!void {
        return hy4_latent.append(s, c, k_pe, dsts, start_row, ring_len);
    }
    pub fn latentAppendApplies(s: api.Stream, c: Arr, k_pe: Arr, gs: u32, bits: u8, ring_len: c_int) bool {
        return hy4_latent.appendApplies(s, c, k_pe, gs, bits, ring_len);
    }
    pub fn latentAppendFits(s: api.Stream, rows: c_int, width: c_int, rope: c_int, gs: u32, bits: u8, ring_len: c_int) bool {
        return hy4_latent.appendFits(s, rows, width, rope, gs, bits, ring_len);
    }
    pub fn latentCopyRing(s: api.Stream, srcs: [3]Arr, dsts: [3]Arr, rows: c_int, src_start: c_int, dst_start: c_int, src_ring: c_int, dst_ring: c_int) anyerror!void {
        return hy4_latent.copyRing(s, srcs, dsts, rows, src_start, dst_start, src_ring, dst_ring);
    }
    pub fn latentCopyRingApplies(s: api.Stream, c_src: Arr, s_src: Arr, pe_src: Arr, rows: c_int) bool {
        return hy4_latent.copyRingApplies(s, c_src, s_src, pe_src, rows);
    }
    pub fn latentGather(s: api.Stream, codes: Arr, scales: Arr, idx: Arr, gs: u32) anyerror!Arr {
        return hy4_latent.gather(s, codes, scales, idx, gs);
    }
    pub fn latentPackSymI8(s: api.Stream, x: Arr, gs: u32) anyerror!types.LatentPacked {
        return hy4_latent.packSymI8(s, x, gs);
    }
    pub fn latentRange(s: api.Stream, codes: Arr, scales: Arr, gs: u32) anyerror!Arr {
        return hy4_latent.range(s, codes, scales, gs);
    }
    pub fn latentRangeBf16(s: api.Stream, codes: Arr, scales: Arr, gs: u32) anyerror!Arr {
        return hy4_latent.rangeBf16(s, codes, scales, gs);
    }
    pub fn latentRingWindows(s: api.Stream, codes: Arr, scales: Arr, k_pe: Arr, saved_c: Arr, saved_pe: Arr, p0: c_int, rows: c_int, win: c_int, gs: u32) anyerror!types.RingWindowsOut {
        return hy4_latent.ringWindows(s, codes, scales, k_pe, saved_c, saved_pe, p0, rows, win, gs);
    }
    pub fn latentRingWindowsFits(s: api.Stream, width: c_int, rope: c_int, gs: u32, bits: u8) bool {
        return hy4_latent.ringWindowsFits(s, width, rope, gs, bits);
    }

    // ── hy4_hc ──
    pub fn hcWideOn() bool {
        return hy4_hc.wide_on;
    }
    pub fn hcBeginCensus() void {
        hy4_hc.beginCensus();
    }
    pub fn hcStopCensus() void {
        hy4_hc.stopCensus();
    }
    pub fn hcProbeAndEndCensus(s: api.Stream) anyerror!void {
        return hy4_hc.probeAndEndCensus(s);
    }
    pub fn hcAbortCensus() void {
        hy4_hc.abortCensus();
    }
    pub fn hcDecodeGrantsFor(bytes: []const u8, hc_n: c_int, d: c_int) anyerror!bool {
        return hy4_hc.decodeGrantsFor(bytes, hc_n, d);
    }
    pub fn hcEncodeGrants(a: std.mem.Allocator, hc_n: c_int, d: c_int) anyerror![]u8 {
        return hy4_hc.encodeGrants(a, hc_n, d);
    }
    pub fn hcProbeForms(s: api.Stream, d: c_int) anyerror!void {
        return hy4_hc.probeForms(s, d);
    }
    pub fn hcProbeIdentity(s: api.Stream, hc_n: usize, d: usize) anyerror!void {
        return hy4_hc.probeIdentity(s, hc_n, d);
    }

    // ── hy4_absorb ──
    pub fn absorbApplies(s: api.Stream, kv_b: Arr, g: types.AbsorbGeometry, rows: c_int) bool {
        return hy4_absorb.applies(s, kv_b, g, rows);
    }
    pub fn absorbValueOut(s: api.Stream, u_lat: Arr, kv_b: Arr, g: types.AbsorbGeometry) anyerror!Arr {
        return hy4_absorb.valueOut(s, u_lat, kv_b, g);
    }
    pub fn absorbValueOutWideSgGated(s: api.Stream, u_lat: Arr, kv_b: Arr, g: types.AbsorbGeometry, gate: Arr) anyerror!Arr {
        return hy4_absorb.valueOutWideSgGated(s, u_lat, kv_b, g, gate);
    }
    pub fn absorbValueOutWideSgGatedInto(s: api.Stream, u_lat: Arr, kv_b: Arr, g: types.AbsorbGeometry, gate: Arr, dst: Arr, r0: c_int) anyerror!void {
        return hy4_absorb.valueOutWideSgGatedInto(s, u_lat, kv_b, g, gate, dst, r0);
    }
    pub fn absorbValueOutWideSgPreparedInto(s: api.Stream, u_lat: Arr, kv_b: Arr, g: types.AbsorbGeometry, gate: Arr, suh: Arr, dst: Arr, r0: c_int) anyerror!void {
        return hy4_absorb.valueOutWideSgPreparedInto(s, u_lat, kv_b, g, gate, suh, dst, r0);
    }
    pub fn absorbWideSgGatedApplies(s: api.Stream, u_lat: Arr, kv_b: Arr, g: types.AbsorbGeometry, gate: Arr, dst: ?Arr) bool {
        return hy4_absorb.wideSgGatedApplies(s, u_lat, kv_b, g, gate, dst);
    }
    pub fn absorbWideSgPreparedIntoApplies(s: api.Stream, u_lat: Arr, kv_b: Arr, g: types.AbsorbGeometry, gate: Arr, suh: Arr, dst: Arr) bool {
        return hy4_absorb.wideSgPreparedIntoApplies(s, u_lat, kv_b, g, gate, suh, dst);
    }

    // ── hy4_chain ──
    pub fn chainBlockMask(s: api.Stream, t: c_int, p0: c_int, keep: ?Arr) anyerror!Arr {
        return hy4_chain.blockMask(s, t, p0, keep);
    }
    pub fn chainGatedInto(s: api.Stream, u: Arr, gate: Arr, dst: Arr, r0: c_int) anyerror!void {
        return hy4_chain.gatedInto(s, u, gate, dst, r0);
    }
    pub fn chainGatedIntoApplies(s: api.Stream, u: Arr, gate: Arr, dst: Arr) bool {
        return hy4_chain.gatedIntoApplies(s, u, gate, dst);
    }
    pub fn chainGatedPreparedInto(s: api.Stream, u: Arr, gate: Arr, suh: Arr, dst: Arr, r0: c_int) anyerror!void {
        return hy4_chain.gatedPreparedInto(s, u, gate, suh, dst, r0);
    }
    pub fn chainGatedPreparedIntoApplies(s: api.Stream, u: Arr, gate: Arr, suh: Arr, dst: Arr) bool {
        return hy4_chain.gatedPreparedIntoApplies(s, u, gate, suh, dst);
    }
    pub fn chainSteelDirectKeysValid(s: api.Stream, keys: types.DirectKeys, lat: c_int, rope: c_int, groups: c_int) bool {
        return hy4_chain.steelDirectKeysValid(s, keys, lat, rope, groups);
    }
    pub fn chainSteelScoresGroupsFits(h: c_int, n: c_int, lat: c_int, rope: c_int) bool {
        return hy4_chain.steelScoresGroupsFits(h, n, lat, rope);
    }
    pub fn chainSteelValuesGroupsFits(h: c_int, n: c_int, lat: c_int) bool {
        return hy4_chain.steelValuesGroupsFits(h, n, lat);
    }

    // ── hy4_index ──
    pub fn indexPickTg() ?usize {
        return hy4_index.pick_tg;
    }
    pub fn indexProbeTopk(s: api.Stream) anyerror!void {
        return hy4_index.probeTopk(s);
    }
    pub fn indexWideScoresNax(s: api.Stream, q: Arr, keys: Arr, w: Arr, wscale: f32, p0: i32, ratio: usize) anyerror!Arr {
        return hy4_index.wideScoresNax(s, q, keys, w, wscale, p0, ratio);
    }
    pub fn indexWideScoresNaxApply(s: api.Stream, q: Arr, keys: Arr, w: Arr) bool {
        return hy4_index.wideScoresNaxApply(s, q, keys, w);
    }

    // ── hy4_row ──
    pub fn rowAppliesStored(s: api.Stream, x: Arr, w: Arr) bool {
        return hy4_row.appliesStored(s, x, w);
    }

    // ── hy4_vision ──
    pub fn visionTowerInit(gpa: std.mem.Allocator, v: hy4_config.Vision, w: *const model_weights.Weights) anyerror!types.VisionTower {
        return hy4_vision.towerInit(gpa, v, w);
    }
    pub fn visionTowerForward(self: *const types.VisionTower, o: *Ops, patches: Arr, grid_h: u32, grid_w: u32, stages: ?*types.VisionStages) anyerror!Arr {
        return hy4_vision.towerForward(self, o, patches, grid_h, grid_w, stages);
    }
    pub fn visionTowerEncodeHost(self: *const types.VisionTower, o: *Ops, pixels: []const u8, grid_h: u32, grid_w: u32) anyerror!Arr {
        return hy4_vision.towerEncodeHost(self, o, pixels, grid_h, grid_w);
    }
    pub fn visionTowerCodecTag(self: *const types.VisionTower) []const u8 {
        return hy4_vision.towerCodecTag(self);
    }
    pub fn visionTowerWarmEngine(self: *const types.VisionTower) anyerror!void {
        return hy4_vision.towerWarmEngine(self);
    }

    // ── hy4_weights ──
    pub fn weightsGetByName(w: *const model_weights.Weights, name: []const u8) anyerror!Arr {
        return hy4_weights.getByName(w, name);
    }
    pub fn weightsFreeDecodeEye(decode_eye: *?Arr, decode_eye_dim: *usize) void {
        hy4_weights.freeDecodeEye(decode_eye, decode_eye_dim);
    }
    pub fn weightsBankOf(ctx: types.LoadCtx, w: *const model_weights.Weights, base: []const u8) anyerror!?types.Bank {
        return hy4_weights.bankOf(ctx, w, base);
    }
    pub fn weightsGatherOf(ctx: types.LoadCtx, w: *model_weights.Weights, base: []const u8) anyerror!?types.EmbedGather {
        return hy4_weights.gatherOf(ctx, w, base);
    }
    pub fn weightsLinByName(ctx: types.LoadCtx, w: *const model_weights.Weights, base: []const u8) anyerror!types.Lin {
        return hy4_weights.linByName(ctx, w, base);
    }
    pub fn weightsDenseOfByName(ctx: types.LoadCtx, w: *model_weights.Weights, base: []const u8) anyerror!Arr {
        return hy4_weights.denseOfByName(ctx, w, base);
    }
    pub fn weightsFreeStq(gpa: std.mem.Allocator, served: bool, quant: types.Quant, embed_gather: *?types.EmbedGather, stq_experts: *[max_layers]?trellis.Ragged, stq_owned: *std.ArrayList(Arr)) void {
        hy4_weights.freeStq(gpa, served, quant, embed_gather, stq_experts, stq_owned);
    }
    pub fn weightsResolveLayer(ctx: types.LoadCtx, w: *model_weights.Weights, l: usize) anyerror!types.Layer {
        return hy4_weights.resolveLayer(ctx, w, l);
    }
    pub fn weightsInitEngram(ctx: types.EngramCtx, w: *const model_weights.Weights, dir: ?[]const u8) anyerror!void {
        return hy4_weights.initEngram(ctx, w, dir);
    }
    pub fn weightsFreeEngram(gpa: std.mem.Allocator, engram_pool: *?*engram_mod.ReadPool, token_map: *[]u32, engram_store: *[]types.EngramW) void {
        hy4_weights.freeEngram(gpa, engram_pool, token_map, engram_store);
    }
    pub fn weightsInitPrefetchBias(gpa: std.mem.Allocator, s: api.Stream, config: hy4_config.Config, layers: *const [max_layers]types.Layer, router_bias_host: *[max_layers]?[]f32) anyerror!void {
        return hy4_weights.initPrefetchBias(gpa, s, config, layers, router_bias_host);
    }
    pub fn weightsFreePrefetchBias(gpa: std.mem.Allocator, router_bias_host: *[max_layers]?[]f32) void {
        hy4_weights.freePrefetchBias(gpa, router_bias_host);
    }

    // ── hy4_moe ──
    pub fn moeDropLastMoeAcc(last_moe_acc: *?Arr) void {
        hy4_moe.dropLastMoeAcc(last_moe_acc);
    }
    pub fn moeFfnOne(ctx: types.MoeCtx, l: usize, x: Arr) anyerror!Arr {
        return hy4_moe.ffnOne(ctx, l, x);
    }
    pub fn moeFfnFor(ctx: types.MoeCtx, l: usize, x: Arr, back: ?types.Back) anyerror!types.Fin {
        return hy4_moe.ffnFor(ctx, l, x, back);
    }
    pub fn moeFfnBatched(pinned: ?*const types.Pinned, layers: *const [max_layers]types.Layer, stq_experts: *const [max_layers]?trellis.Ragged, quant: types.Quant, s: api.Stream, l: usize) bool {
        return hy4_moe.ffnBatched(pinned, layers, stq_experts, quant, s, l);
    }
    pub fn moeFfnBatch(ctx: types.MoeCtx, l: usize, x: []const Arr, fy: []Arr) anyerror!void {
        return hy4_moe.ffnBatch(ctx, l, x, fy);
    }
};

pub fn exportAll() void {
    policy_exports.exportAll();
    unit_call.verifySigs(fwd_call.Sigs, fns);
    unit_call.exportAll("sushi_hy4flash_forward_", fns);
}
