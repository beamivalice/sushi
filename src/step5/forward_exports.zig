//! Exported C-ABI entrypoints for `step5_forward.o` (`src/step5/forward_unit.zig`).
//!
//! Comptime-verified against `step5_types.CoreHookSigs` and `step5_forward_call.Sigs`
//! via `unit_call.verifySigs`. Linked as hidden symbols from `step5_forward.o` under
//! `-Dunits=true`, and exported directly from `src/arch/registry.zig` under `-Dunits=false`
//! and GPU tests.
const std = @import("std");
const io_util = @import("../io_util.zig");
const api = @import("../tensor/api.zig");
const Ops = @import("../tensor_ops.zig").Ops;
const model_weights = @import("../model_weights.zig");
const kv_quant = @import("../kv_quant.zig");
const kld_types = @import("../kld_types.zig");
const kld_abi = @import("../kld_abi.zig");
const unit_call = @import("../unit_call.zig");

const step5_config = @import("step5_config.zig");
const types = @import("step5_types.zig");
const fwd_call = @import("step5_forward_call.zig");
const policy_exports = @import("forward_host_policy_exports.zig");

const step5_attn = @import("step5_attn.zig");
const step5_forward = @import("step5_forward.zig");
const step5_store = @import("step5_store.zig");
const step5_offload = @import("step5_offload.zig");
const step5_vision = @import("step5_vision.zig");
const step5_mtp = @import("step5_mtp.zig");
const step5_model = @import("step5_model.zig");
const step5_layer_major = @import("step5_layer_major.zig");

const Arr = api.Arr;

fn asOffload(rt: *types.OffloadRuntimeOpaque) *step5_offload.Runtime {
    return @ptrCast(@alignCast(rt));
}

pub const core_fns = struct {
    pub fn dsaDetachOffload(self: *types.DsaState) void {
        step5_store.dsaDetachOffload(self);
    }
    pub fn dsaEmptyOffload(self: *types.DsaState) void {
        step5_store.dsaEmptyOffload(self);
    }
    pub fn requestTruncate(self: *types.Request, new_pos: usize) anyerror!void {
        return step5_model.requestTruncateImpl(self, new_pos);
    }

    pub fn modelInitWith(gpa: std.mem.Allocator, cfg: step5_config.Config, w: *model_weights.Weights, s: api.Stream, src: types.Model.Sources) anyerror!*types.Model {
        return step5_model.initWithImpl(gpa, cfg, w, s, src);
    }
    pub fn modelDeinit(self: *types.Model) void {
        step5_model.deinitImpl(self);
    }
    pub fn modelInitPrefetchBias(self: *types.Model) anyerror!void {
        return step5_model.initPrefetchBiasImpl(self);
    }
    pub fn modelReserveFor(self: *types.Model, reach: usize) anyerror!void {
        return step5_model.reserveForImpl(self, reach);
    }
    pub fn modelDryState(self: *types.Model, n: usize, reach: usize) anyerror!void {
        return step5_model.dryStateImpl(self, n, reach);
    }
    pub fn modelDryHandover(self: *types.Model) anyerror!void {
        return step5_model.dryHandoverImpl(self);
    }
    pub fn modelEmbedRowsWith(self: *types.Model, ids: []const u32, image: ?types.Model.VisionRows) anyerror!Arr {
        return step5_model.embedRowsWithImpl(self, ids, image);
    }
    pub fn modelPassLayer(self: *types.Model, l: usize, hs: Arr, pos: usize) anyerror!Arr {
        return step5_model.passLayerImpl(self, l, hs, pos);
    }
    pub fn modelReleaseLayer(self: *types.Model, l: usize) void {
        step5_model.releaseLayerImpl(self, l);
    }
    pub fn modelReadout(self: *types.Model, hs: Arr, mode: types.Model.Readout) anyerror!Arr {
        return step5_model.readoutImpl(self, hs, mode);
    }
    pub fn modelForwardServed(self: *types.Model, ids: []const u32, image: ?types.Model.VisionRows, mode: types.Model.Readout) anyerror!Arr {
        return step5_model.forwardServedImpl(self, ids, image, mode);
    }
    pub fn modelForwardSplicedServed(self: *types.Model, ids: []const u32, image: ?types.Model.VisionRows, mode: types.Model.Readout) anyerror!Arr {
        return step5_model.forwardSplicedServedImpl(self, ids, image, mode);
    }
    pub fn modelExtendRows(self: *types.Model, segs: []const types.Model.Seg) anyerror!Arr {
        return step5_model.extendRowsImpl(self, segs);
    }
    pub fn modelExtendGroups(self: *types.Model, groups: []const types.Model.Group) anyerror!Arr {
        return step5_model.extendGroupsImpl(self, groups);
    }
    pub fn modelPoint(self: *types.Model) anyerror!types.Model.Point {
        return step5_model.pointImpl(self);
    }
    pub fn modelPointArrays(self: *const types.Model, p: *const types.Model.Point, out: [][types.point_arrays]?Arr) anyerror!void {
        return step5_model.pointArraysImpl(self, p, out);
    }
    pub fn modelRollbackPoint(self: *types.Model, p: *const types.Model.Point, for_rows: usize) anyerror!void {
        return step5_model.rollbackPointImpl(self, p, for_rows);
    }
    pub fn modelCapturePoint(self: *const types.Model, out: [][types.point_arrays]?Arr) anyerror!void {
        return step5_model.capturePointImpl(self, out);
    }
    pub fn modelCaptureFixed(self: *const types.Model, out: [][types.point_arrays]?Arr) anyerror!void {
        return step5_model.captureFixedImpl(self, out);
    }
    pub fn modelCaptureRows(self: *const types.Model, out: [][types.point_arrays]?Arr, pos: usize) anyerror!void {
        return step5_model.captureRowsImpl(self, out, pos);
    }
    pub fn modelRestorePoint(self: *types.Model, from: []const [types.point_arrays]?Arr, pos: usize, ids: []const u32) anyerror!void {
        return step5_model.restorePointImpl(self, from, pos, ids);
    }
    pub fn modelRestoreBegin(self: *types.Model, kv: kv_quant.KVQuantConfig, pos: usize) anyerror!void {
        return step5_model.restoreBeginImpl(self, kv, pos);
    }
    pub fn modelRestoreDest(self: *types.Model, l: usize, field: usize, row: usize, dtype: api.Dtype, shape: []const c_int) anyerror![]u8 {
        return step5_model.restoreDestImpl(self, l, field, row, dtype, shape);
    }
    pub fn modelRestoreEnd(self: *types.Model, pos: usize, ids: []const u32, rows: []const [types.point_arrays]usize) anyerror!void {
        return step5_model.restoreEndImpl(self, pos, ids, rows);
    }
    pub fn modelMark(self: *types.Model) anyerror!types.Model.Mark {
        return step5_model.markImpl(self);
    }
    pub fn modelRollbackTo(self: *types.Model, mk: *const types.Model.Mark, replay: []const u32) anyerror!void {
        return step5_model.rollbackToImpl(self, mk, replay);
    }
    pub fn modelWarmAll(self: *types.Model, rows: usize, kv: kv_quant.KVQuantConfig, drafter: ?*const types.Drafter) anyerror!void {
        return step5_model.warmAllImpl(self, rows, kv, drafter);
    }
    pub fn modelWarmMtpDry(self: *types.Model, d: *const types.Drafter, kv: kv_quant.KVQuantConfig) anyerror!void {
        return step5_model.warmMtpDryImpl(self, d, kv);
    }
    pub fn modelWarmJoinedGroups(self: *types.Model, rows: usize, kv: kv_quant.KVQuantConfig, drafter: ?*const types.Drafter) anyerror!void {
        return step5_model.warmJoinedGroupsImpl(self, rows, kv, drafter);
    }
    pub fn modelWarmJoined(self: *types.Model, rows: usize, kv: kv_quant.KVQuantConfig) anyerror!void {
        return step5_model.warmJoinedImpl(self, rows, kv);
    }
    pub fn modelWarmKernels(self: *types.Model) anyerror!void {
        return step5_model.warmKernelsImpl(self);
    }

    pub fn mtpStateMark(self: *types.MtpRequestState, s: api.Stream) anyerror!types.MtpMark {
        return step5_mtp.stateMarkImpl(self, s);
    }
    pub fn mtpStateRollback(self: *types.MtpRequestState, mk: *const types.MtpMark, s: api.Stream) anyerror!void {
        return step5_mtp.stateRollbackImpl(self, mk, s);
    }
    pub fn mtpStateSyncCommitted(self: *types.MtpRequestState, d: *const types.Drafter, m: *types.Model, ids: []const u32, h_target: Arr) anyerror!void {
        return step5_mtp.stateSyncCommittedImpl(self, d, m, ids, h_target);
    }

    pub fn mtpDrafterInit(gpa: std.mem.Allocator, cfg: *const step5_config.Config, w: *model_weights.Weights, quant: types.Quant, s: api.Stream) anyerror!?types.Drafter {
        return step5_mtp.drafterInitImpl(gpa, cfg, w, quant, s);
    }
    pub fn mtpDrafterDeinit(self: *types.Drafter) void {
        step5_mtp.drafterDeinitImpl(self);
    }
    pub fn mtpDrafterWarmKernels(self: *const types.Drafter, m: *types.Model, kv_cfg: kv_quant.KVQuantConfig) anyerror!void {
        return step5_mtp.drafterWarmKernelsImpl(self, m, kv_cfg);
    }
    pub fn mtpDrafterDraftBlock(self: *const types.Drafter, m: *types.Model, st: *types.MtpRequestState, t1: u32, h_target: ?Arr, max_drafts: usize) anyerror!types.Draft {
        return step5_mtp.drafterDraftBlockImpl(self, m, st, t1, h_target, max_drafts);
    }
    pub fn mtpDrafterDraftBatch(self: *const types.Drafter, m: *types.Model, states: []const *types.MtpRequestState, t1s: []const u32, h_targets: []const Arr, max_drafts: usize, out: []types.Draft) anyerror!void {
        return step5_mtp.drafterDraftBatchImpl(self, m, states, t1s, h_targets, max_drafts, out);
    }

    pub fn visionTowerInit(gpa: std.mem.Allocator, v: step5_config.VisionConfig, w: *const model_weights.Weights) anyerror!types.Tower {
        return step5_vision.towerInitImpl(gpa, v, w);
    }
    pub fn visionTowerDeinit(self: *types.Tower) void {
        step5_vision.towerDeinitImpl(self);
    }
    pub fn visionTowerEncodeImages(self: *const types.Tower, s: api.Stream, pixel_values: Arr, stages: ?*types.VisionStages) anyerror!Arr {
        var o: Ops = .{ .s = s };
        defer o.deinit();
        errdefer if (stages) |st| {
            st.ln_pre = null;
            for (st.blocks) |*slot| slot.* = .{ .ctx = null };
            st.vision_out = null;
            st.down1_out = null;
            st.down2_out = null;
        };
        const rows = try step5_vision.towerEncodeImagesImpl(self, &o, pixel_values, stages);
        const out = try o.result(rows);
        errdefer api.free(out);
        if (stages) |st| {
            const blk_count = @min(self.blocks.len, st.blocks.len);
            var ln_pre: ?Arr = null;
            var n_blk: usize = 0;
            var vision_out: ?Arr = null;
            var down1_out: ?Arr = null;
            var down2_out: ?Arr = null;
            errdefer {
                if (ln_pre) |a| api.free(a);
                for (st.blocks[0..n_blk]) |a| api.free(a);
                if (vision_out) |a| api.free(a);
                if (down1_out) |a| api.free(a);
                if (down2_out) |a| api.free(a);
                st.ln_pre = null;
                for (st.blocks) |*slot| slot.* = .{ .ctx = null };
                st.vision_out = null;
                st.down1_out = null;
                st.down2_out = null;
            }

            if (st.ln_pre) |a| ln_pre = try o.result(a);
            for (0..blk_count) |i| {
                st.blocks[i] = try o.result(st.blocks[i]);
                n_blk = i + 1;
            }
            if (st.vision_out) |a| vision_out = try o.result(a);
            if (st.down1_out) |a| down1_out = try o.result(a);
            if (st.down2_out) |a| down2_out = try o.result(a);

            st.ln_pre = ln_pre;
            st.vision_out = vision_out;
            st.down1_out = down1_out;
            st.down2_out = down2_out;
        }
        return out;
    }
    pub fn visionTowerEncodeHost(self: *const types.Tower, s: api.Stream, pixels: []const u8, grid_h: u32, grid_w: u32) anyerror!Arr {
        var o: Ops = .{ .s = s };
        defer o.deinit();
        const rows = try step5_vision.towerEncodeHostImpl(self, &o, pixels, grid_h, grid_w);
        return o.result(rows);
    }
    pub fn visionTowerWarmEngine(self: *const types.Tower) anyerror!void {
        return step5_vision.towerWarmEngineImpl(self);
    }
};

pub const fns = struct {
    pub fn attnForceNaxPtr() *?bool {
        return &step5_attn.force_nax;
    }
    pub fn fwdKernelsOnPtr() *bool {
        return &step5_forward.kernels_on;
    }

    pub fn offloadCreate(gpa: std.mem.Allocator, opts: types.RuntimeOptions) anyerror!*types.OffloadRuntimeOpaque {
        const rt = try step5_offload.Runtime.create(gpa, opts);
        return @ptrCast(rt);
    }
    pub fn offloadDestroy(rt: *types.OffloadRuntimeOpaque) void {
        asOffload(rt).destroy();
    }
    pub fn offloadRegisterForModel(model_ptr: *const anyopaque, rt: *types.OffloadRuntimeOpaque) anyerror!void {
        return step5_offload.registerForModel(model_ptr, asOffload(rt));
    }
    pub fn offloadUnregisterForModel(model_ptr: *const anyopaque) ?*types.OffloadRuntimeOpaque {
        const rt = step5_offload.unregisterForModel(model_ptr) orelse return null;
        return @ptrCast(rt);
    }
    pub fn offloadRuntimeForModel(model_ptr: *const anyopaque) ?*types.OffloadRuntimeOpaque {
        const rt = step5_offload.runtimeForModel(model_ptr) orelse return null;
        return @ptrCast(rt);
    }
    pub fn offloadAttachRequest(req: *types.Request, rt: *types.OffloadRuntimeOpaque, req_slot: u8) anyerror!void {
        return step5_offload.attachRequestOffload(req, asOffload(rt), req_slot);
    }
    pub fn offloadAttachModelRequests(m: *types.Model, rt: *types.OffloadRuntimeOpaque) anyerror!void {
        return step5_offload.attachModelRequests(m, asOffload(rt));
    }
    pub fn offloadResetRequest(m: *types.Model, req: *types.Request) anyerror!void {
        if (step5_offload.runtimeForModel(m)) |rt| {
            const slot = req.seat orelse 0;
            if (slot < rt.max_slots and rt.slot_active[slot]) _ = try rt.endRequest(slot, null);
            try step5_offload.attachRequestOffload(req, rt, slot);
        }
    }
    pub fn offloadResetCacheSeat(m: *types.Model, seat: ?u8) anyerror!void {
        const rt = step5_offload.runtimeForModel(m) orelse return;
        const slot = if (m.seats.len == 0) 0 else seat orelse return;
        const req = if (m.seats.len == 0) &m.own else &m.seats[slot].req;
        if (slot < rt.max_slots and rt.slot_active[slot]) _ = try rt.endRequest(slot, null);
        try step5_offload.attachRequestOffload(req, rt, slot);
    }
    pub fn offloadCanAccommodateConcurrency(rt: *const types.OffloadRuntimeOpaque, new_conc: u32) bool {
        const r: *const step5_offload.Runtime = @ptrCast(@alignCast(rt));
        return r.canAccommodateConcurrency(new_conc);
    }
    pub fn offloadEnvelopeInfo(m: *const types.Model) types.OffloadEnvelopeInfo {
        if (step5_offload.runtimeForModel(m)) |rt| {
            return .{ .active = true, .page_bytes = rt.geometry.page_bytes, .n_slabs = rt.n_slabs };
        }
        return .{};
    }
    pub fn offloadSnapshotRequest(m: *types.Model, tier_root: []const u8, id: u64, pos: usize) anyerror!bool {
        return step5_offload.snapshotRequest(m, tier_root, id, pos);
    }
    pub fn offloadRestoreSidecar(m: *types.Model, kvp_dir: []const u8, tier_ctx: ?*anyopaque, id: u64, pos: usize, out_pin_owned: *bool) anyerror!bool {
        return step5_offload.restoreSidecar(m, kvp_dir, tier_ctx, id, pos, out_pin_owned);
    }
    pub fn offloadCommitKvp(rt: *types.OffloadRuntimeOpaque, states: []types.LayerState, cfg: *const step5_config.Config, req_slot: u8, entry_id: u64, s: api.Stream) anyerror!u64 {
        return step5_offload.commitOffloadKvp(asOffload(rt), states, cfg, req_slot, entry_id, s);
    }
    pub fn offloadRestoreKvp(rt: *types.OffloadRuntimeOpaque, states: []types.LayerState, cfg: *const step5_config.Config, req_slot: u8, req_gen: u32, entry_id: u64, prefix_tokens: usize, out_pages: *u32, out_hydrated: *u32) anyerror!void {
        return step5_offload.restoreOffloadKvp(asOffload(rt), states, cfg, req_slot, req_gen, entry_id, prefix_tokens, out_pages, out_hydrated);
    }

    pub fn layerMajorWindowBytes(m: *types.Model, gpa: std.mem.Allocator, rows: u64, chunk: u64) anyerror!u64 {
        return step5_layer_major.windowBytes(m, gpa, rows, chunk);
    }
    pub fn layerMajorRunLoaded(a: std.mem.Allocator, io: std.Io, l: *kld_abi.LoadedOpaque, m: *types.Model, opts: kld_types.Options, batch: u32, chunk: usize, out: *kld_types.Out, mode: types.CaptureMode) anyerror!void {
        const loaded = kld_types.Loaded.fromOpaque(l);
        const lm_mode: step5_layer_major.Mode = .{ .head_rows = mode.head_rows, .lean = mode.lean };
        return step5_layer_major.runLoadedModel(a, io_util.local(io), loaded, m, opts, batch, chunk, out, lm_mode);
    }
};

pub fn exportAll() void {
    comptime {
        policy_exports.exportAll();
        unit_call.verifySigs(types.CoreHookSigs, core_fns);
        unit_call.exportAll("sushi_step5_forward_", core_fns);
        unit_call.verifySigs(fwd_call.Sigs, fns);
        unit_call.exportAll("sushi_step5_forward_", fns);
    }
}
