//! Mistral 5 forward-compute C-ABI exports (`sushi_mistral5_forward_*` + `sushi_mistral5_policy_*`).
//!
//! Compiled exclusively inside `mistral5_forward.o` (`src/mistral5/forward_unit.zig`) under
//! `-Dunits=true`, and via `src/arch/registry.zig` under `-Dunits=false` and GPU tests.
const std = @import("std");
const io_util = @import("../io_util.zig");
const api = @import("../tensor/api.zig");
const trunk = @import("../trunk.zig");
const model_mod = @import("../model.zig");
const model_weights = @import("../model_weights.zig");
const sampler = @import("../sampler.zig");
const kld_abi = @import("../kld_abi.zig");
const tp_contract = @import("../tp/contract.zig");
const unit_call = @import("../unit_call.zig");

const cfg_mod = @import("mistral5_config.zig");
const types = @import("mistral5_types.zig");
const state = @import("mistral5_state.zig");
const fwd_call = @import("mistral5_forward_call.zig");
const policy_exports = @import("forward_host_policy_exports.zig");

const m5_model = @import("mistral5_model.zig");
const m5_fwd = @import("mistral5_forward.zig");
const m5_mtp = @import("mistral5_mtp.zig");
const m5_vision = @import("mistral5_vision.zig");
const m5_offload = @import("mistral5_offload.zig");
const m5_load = @import("mistral5_load.zig");
const m5_calib = @import("mistral5_calib_capture.zig");
const m5_tp = @import("mistral5_tp.zig");
const m5_mlp = @import("mistral5_mlp.zig");
const metallib = @import("metallib.zig");

const Arr = api.Arr;
const ModelConfig = model_mod.ModelConfig;
const Trunk = trunk.Trunk;
const ForwardCtx = trunk.ForwardCtx;
const ModelOpaque = types.ModelOpaque;
const TowerOpaque = types.TowerOpaque;
const OffloadRuntimeOpaque = types.OffloadRuntimeOpaque;
const Request = state.Request;
const GroupSpec = state.GroupSpec;
const Group = state.Group;
const RestoreBinding = state.RestoreBinding;
const Draft = types.Draft;
const VisionConfig = types.VisionConfig;
const VisionRows = types.VisionRows;
const Mode = types.Mode;

inline fn asModel(op: *ModelOpaque) *m5_model.Model {
    return @ptrCast(@alignCast(op));
}
inline fn asModelConst(op: *const ModelOpaque) *const m5_model.Model {
    return @ptrCast(@alignCast(op));
}
inline fn asOffload(op: *OffloadRuntimeOpaque) *m5_offload.Runtime {
    return @ptrCast(@alignCast(op));
}
inline fn asOffloadConst(op: *const OffloadRuntimeOpaque) *const m5_offload.Runtime {
    return @ptrCast(@alignCast(op));
}
inline fn asTower(op: *TowerOpaque) *m5_vision.Tower {
    return @ptrCast(@alignCast(op));
}

fn unpinKvpBridge(ctx: ?*anyopaque, entry_id: u64) callconv(.c) void {
    types.callUpper("unpinKvp", .{ ctx, entry_id });
}

pub const fns = struct {
    // ── Core hooks used by `mistral5_state.zig` ──
    pub fn modelDeinit(op: *ModelOpaque) void {
        asModel(op).deinit();
    }
    pub fn modelServedWarmBegin(op: *ModelOpaque) void {
        if (asModel(op).stream) |st| st.served_warm = true;
    }
    pub fn modelServedWarmEnd(op: *ModelOpaque) void {
        if (asModel(op).stream) |st| {
            st.served_warm = false;
            st.resetBiasAdaptive();
        }
    }
    pub fn modelMtpEnabled(op: *const ModelOpaque) bool {
        return asModelConst(op).mtp_enabled;
    }
    pub fn offloadAllocSlot(op: *OffloadRuntimeOpaque) anyerror!u8 {
        return asOffload(op).allocSlot();
    }
    pub fn offloadFreeSlot(op: *OffloadRuntimeOpaque, slot: u8) void {
        asOffload(op).freeSlot(slot);
    }
    pub fn offloadClearRows(op: *OffloadRuntimeOpaque, slot: u8, layer_ord: u8, lo: usize, hi: usize) anyerror!void {
        return asOffload(op).clearRows(slot, layer_ord, lo, hi);
    }
    pub fn offloadTruncateSlot(op: *OffloadRuntimeOpaque, slot: u8, pos: usize, mtp_pos: usize) anyerror!void {
        return asOffload(op).truncateSlot(slot, pos, mtp_pos);
    }
    pub fn tpLeadDropReq(rid: u64) void {
        m5_tp.leadDropReq(rid);
    }

    // ── Model lifecycle & accessors ──
    pub fn modelInit(a: std.mem.Allocator, cfg: *const ModelConfig, w: *trunk.Weights, s: api.Stream) anyerror!*ModelOpaque {
        const m = try m5_model.Model.init(a, cfg, w, s);
        return @ptrCast(m);
    }
    pub fn modelConfigureStream(op: *ModelOpaque, bias: f32, label: ?[]const u8, auto: bool, adaptive: bool) bool {
        const engine = asModel(op).stream orelse return true;
        return engine.configureCacheBias(bias, label, auto, adaptive);
    }
    pub fn modelStreamWarmState(op: *ModelOpaque, on: bool) bool {
        const st = asModel(op).stream orelse return false;
        const prev = st.served_warm;
        st.served_warm = on;
        if (!on) st.resetBiasAdaptive();
        return prev;
    }
    pub fn modelStream(op: *const ModelOpaque) api.Stream {
        return asModelConst(op).s;
    }
    pub fn modelConfig(op: *const ModelOpaque) *const cfg_mod.Config {
        return &asModelConst(op).config;
    }
    pub fn modelStorage(op: *ModelOpaque) *trunk.Weights {
        return &asModel(op).storage;
    }
    pub fn modelOwn(op: *ModelOpaque) *Request {
        return &asModel(op).own;
    }
    pub fn modelPlainKeepHiddenPtr(op: *ModelOpaque) *bool {
        return &asModel(op).plain_keep_hidden;
    }
    pub fn modelRequest(op: *ModelOpaque, ctx: *const ForwardCtx) *Request {
        return asModel(op).request(ctx);
    }
    pub fn modelCanAccommodateOffload(op: *const ModelOpaque, n: u32) bool {
        if (asModelConst(op).kv_offload) |rt| return rt.canAccommodateConcurrency(n);
        return true;
    }
    pub fn modelKvOffload(op: *const ModelOpaque) ?*OffloadRuntimeOpaque {
        return if (asModelConst(op).kv_offload) |rt| @ptrCast(rt) else null;
    }
    pub fn modelClearKvOffloadForTest(op: *ModelOpaque) void {
        const m = asModel(op);
        m.kv_offload = null;
        m.sidecar_slots = @splat(.{});
    }
    pub fn modelUnbindSidecarKey(op: *ModelOpaque, cache_key: usize) void {
        asModel(op).unbindSidecarKey(cache_key);
    }
    pub fn modelBindSidecarSlot(op: *ModelOpaque, cache_key: usize, slot: ?u8, pos: usize) void {
        asModel(op).bindSidecarSlot(cache_key, slot, pos);
    }
    pub fn modelLookupSidecarSlot(op: *const ModelOpaque, cache_key: usize) ?u8 {
        return asModelConst(op).lookupSidecarSlot(cache_key);
    }
    pub fn modelSidecarCapturedPos(op: *const ModelOpaque, slot: u8) usize {
        return asModelConst(op).sidecar_slots[slot].captured_pos;
    }
    pub fn modelBindRestore(op: *ModelOpaque, key: usize, r: *Request) void {
        asModel(op).bindRestore(key, r);
    }
    pub fn modelRestoreBinding(op: *ModelOpaque, key: usize) ?*RestoreBinding {
        return asModel(op).restoreBinding(key);
    }
    pub fn modelFast6GreedyHead(op: *const ModelOpaque) bool {
        const m = asModelConst(op);
        return m.weights.output.mode == .fast6_g1 and m.greedyHeadSupported();
    }
    pub fn modelGreedyHeadSupported(op: *const ModelOpaque) bool {
        return asModelConst(op).greedyHeadSupported();
    }
    pub fn modelGreedyVerifyEligible(op: *const ModelOpaque, ctx: *const ForwardCtx, masked: bool, n: usize) bool {
        return asModelConst(op).greedyVerifyEligible(ctx, masked, n);
    }
    pub fn modelEnsureOffload(op: *ModelOpaque, r: *Request) anyerror!void {
        return asModel(op).ensureOffload(r);
    }

    // ── Model forward / verify / batch / warm ──
    pub fn modelEmbed(op: *ModelOpaque, ids: []const u32) anyerror!Arr {
        return asModel(op).embed(ids);
    }
    pub fn modelLmHead(op: *ModelOpaque, x: Arr) anyerror!Arr {
        return asModel(op).lmHead(x);
    }
    pub fn modelForward(op: *ModelOpaque, r: *Request, ids: []const u32, vision: ?VisionRows, mode: Mode) anyerror!Arr {
        return asModel(op).forward(r, ids, vision, mode);
    }
    pub fn modelForwardTrunk(xfm: *Trunk, ctx: *ForwardCtx, ids: Arr) anyerror!Arr {
        return m5_model.forwardTrunk(xfm, ctx, ids);
    }
    pub fn modelForwardVerifyGreedy(op: *ModelOpaque, r: *Request, ids: []const u32, suppress: ?Arr) anyerror!Arr {
        return asModel(op).forwardVerifyGreedy(r, ids, suppress);
    }
    pub fn modelVerifyPlain(op: *ModelOpaque, r: *Request, id: u32) anyerror!Arr {
        return asModel(op).verifyPlain(r, id);
    }
    pub fn modelVerifyPlainGreedy(op: *ModelOpaque, r: *Request, id: u32, suppress: ?Arr) anyerror!Arr {
        return asModel(op).verifyPlainGreedy(r, id, suppress);
    }
    pub fn modelFinishVerify(op: *ModelOpaque, r: *Request, accepted: usize) anyerror!void {
        return asModel(op).finishVerify(r, accepted);
    }
    pub fn modelJoinPlain(op: *ModelOpaque, reqs: []const *Request, ids: []const u32, keep: bool) anyerror!Arr {
        return asModel(op).joinPlain(reqs, ids, keep);
    }
    pub fn modelJoinPlainGreedy(op: *ModelOpaque, reqs: []const *Request, ids: []const u32, keep: bool, suppress: ?Arr) anyerror!Arr {
        return asModel(op).joinPlainGreedy(reqs, ids, keep, suppress);
    }
    pub fn modelForwardGroups(op: *ModelOpaque, groups: []const GroupSpec) anyerror!Arr {
        return asModel(op).forwardGroups(groups);
    }
    pub fn modelForwardGroupsGreedy(op: *ModelOpaque, groups: []const GroupSpec, suppress: ?Arr) anyerror!Arr {
        return asModel(op).forwardGroupsGreedy(groups, suppress);
    }
    pub fn forwardGroupsRaw(op: *ModelOpaque, groups: []const Group, emb: Arr) anyerror!Arr {
        return m5_fwd.forwardGroups(asModel(op), groups, emb);
    }
    pub fn warmHeadRows() anyerror!void {
        return m5_mlp.warmRows(metallib.head_rows);
    }

    // ── MTP drafter ──
    pub fn mtpPrime(op: *ModelOpaque, req: *Request, pos: usize, embedding: Arr, hidden: Arr) anyerror!Arr {
        return m5_mtp.prime(asModel(op), req, pos, embedding, hidden);
    }
    pub fn mtpDraft(op: *ModelOpaque, req: *Request, pending: u32, limit: usize) anyerror!Draft {
        return m5_mtp.draft(asModel(op), req, pending, limit);
    }
    pub fn mtpDraftSampled(op: *ModelOpaque, req: *Request, pending: u32, limit: usize, sampling: sampler.SamplingParams, round_root: u64, draw_base: u64) anyerror!Draft {
        return m5_mtp.draftSampled(asModel(op), req, pending, limit, sampling, round_root, draw_base);
    }
    pub fn mtpDraftBatch(op: *ModelOpaque, reqs: []const *Request, pendings: []const u32, limits: []const usize, drafts_out: []Draft) anyerror!void {
        return m5_mtp.draftBatch(asModel(op), reqs, pendings, limits, drafts_out);
    }

    // ── Vision tower ──
    pub fn visionTowerInit(a: std.mem.Allocator, v: VisionConfig, w: *model_weights.Weights) anyerror!*TowerOpaque {
        const t = try a.create(m5_vision.Tower);
        errdefer a.destroy(t);
        t.* = try m5_vision.Tower.init(a, v, w);
        return @ptrCast(t);
    }
    pub fn visionTowerInitDynamic(a: std.mem.Allocator, v: VisionConfig, w: *model_weights.Weights) anyerror!*TowerOpaque {
        const t = try a.create(m5_vision.Tower);
        errdefer a.destroy(t);
        t.* = try m5_vision.Tower.initDynamic(a, v, w);
        return @ptrCast(t);
    }
    pub fn visionTowerWarmDry(a: std.mem.Allocator, v: VisionConfig, use_fast8: bool) anyerror!void {
        return m5_vision.Tower.warmEngineDry(a, v, use_fast8);
    }
    pub fn visionTowerDeinit(op: *TowerOpaque) void {
        const t = asTower(op);
        const a = t.a;
        t.deinit();
        a.destroy(t);
    }
    pub fn visionTowerEncode(op: *TowerOpaque, patches: Arr, h: u32, w: u32) anyerror!Arr {
        return asTower(op).encode(patches, h, w);
    }

    // ── Offload prefix sidecar ──
    pub fn offloadReadRowsHost(op: *OffloadRuntimeOpaque, slot: u8, layer: u8, n: usize, dst: []u8) anyerror!void {
        return asOffload(op).readRowsHost(slot, layer, n, dst);
    }
    pub fn offloadWriteRowsHost(op: *OffloadRuntimeOpaque, slot: u8, layer: u8, n: usize, src: []const u8) anyerror!void {
        return asOffload(op).writeRowsHost(slot, layer, n, src);
    }
    pub fn offloadRestoreSlotFromKvp(op: *OffloadRuntimeOpaque, slot: u8, kvp_dir: []const u8, entry_id: u64, counts: []const usize) anyerror!bool {
        return asOffload(op).restoreSlotFromKvp(slot, kvp_dir, entry_id, counts);
    }
    pub fn offloadSetKvpPin(op: *OffloadRuntimeOpaque, slot: u8, tier_ctx: ?*anyopaque, entry_id: u64) void {
        asOffload(op).setKvpPin(slot, .{ .ctx = tier_ctx, .entry_id = entry_id, .unpin_fn = unpinKvpBridge });
    }
    pub fn offloadWarmPrefillTail(op: *OffloadRuntimeOpaque, slot: u8, pos: usize, mtp_pos: usize) void {
        asOffload(op).warmPrefillTail(slot, pos, mtp_pos);
    }
    pub fn offloadSnapshotSlotToKvp(op: *OffloadRuntimeOpaque, slot: u8, kvp_dir: []const u8, entry_id: u64, counts: []const usize) anyerror!bool {
        return asOffload(op).snapshotSlotToKvp(slot, kvp_dir, entry_id, counts);
    }
    pub fn offloadSlotInfo(op: *const OffloadRuntimeOpaque, slot: u8) fwd_call.OffloadSlotInfo {
        const rt = asOffloadConst(op);
        return .{
            .active = slot < rt.max_slots and !rt.slot_free[slot],
            .n_trunk = rt.n_trunk,
            .mtp_enabled = rt.mtp_enabled,
        };
    }

    // ── Load ──
    pub fn loadWeights(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8, config: *const ModelConfig, load_vision: bool) anyerror!?model_weights.Weights {
        return m5_load.weights(io_util.local(io), allocator, model_dir, config, load_vision);
    }
    pub fn loadVisionWeights(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8, config: *const ModelConfig) anyerror!model_weights.Weights {
        return m5_load.visionWeights(io_util.local(io), allocator, model_dir, config);
    }
    pub fn loadResidentLoadBytes(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8, config: *const ModelConfig, load_vision: bool, mtp_on: bool) anyerror!?u64 {
        return m5_load.residentLoadBytes(io_util.local(io), allocator, model_dir, config, load_vision, mtp_on);
    }
    pub fn loadFollowUntilWarmDone(xfm: *Trunk) anyerror!void {
        return m5_load.followUntilWarmDone(xfm);
    }

    // ── TP leader/follower RPC ──
    pub fn tpFollowLoop(xfm: *Trunk) anyerror!void {
        return m5_tp.followLoop(xfm);
    }
    pub fn tpLeadVerifyPlain(op: *const ModelOpaque, r: *Request, id: u32) anyerror!void {
        return m5_tp.leadVerifyPlain(asModelConst(op), r, id);
    }
    pub fn tpLeadVerify(op: *const ModelOpaque, r: *Request, ids: []const u32) anyerror!void {
        return m5_tp.leadVerify(asModelConst(op), r, ids);
    }
    pub fn tpLeadFinishVerify(op: *const ModelOpaque, r: *Request, accepted: usize) anyerror!void {
        return m5_tp.leadFinishVerify(asModelConst(op), r, accepted);
    }
    pub fn tpLeadAbortVerify(op: *const ModelOpaque, r: *Request) anyerror!void {
        return m5_tp.leadAbortVerify(asModelConst(op), r);
    }
    pub fn tpLeadBeginGroupVerify(op: *const ModelOpaque, r: *Request, ids: []const u32) anyerror!void {
        return m5_tp.leadBeginGroupVerify(asModelConst(op), r, ids);
    }
    pub fn tpLeadForwardPrefillGroups(op: *const ModelOpaque, groups: []const Group, goals: []const usize, resets: []const bool, ids: []const u32) anyerror!void {
        return m5_tp.leadForwardPrefillGroups(asModelConst(op), groups, goals, resets, ids);
    }
    pub fn tpOnSnapLean(snap: tp_contract.EpochedSnapId) void {
        m5_tp.onSnapLean(snap);
    }
    pub fn tpReqIdOf(op: *const ModelOpaque, r: *const Request) u64 {
        return m5_tp.reqIdOf(asModelConst(op), r);
    }
    pub fn tpLeadSnapTakeWithPeerGdp(op: *const ModelOpaque, r: *Request, pos: usize, want_kv: bool, want_peer_gdp: bool) anyerror!types.SnapTakeResult {
        return m5_tp.leadSnapTakeWithPeerGdp(asModelConst(op), r, pos, want_kv, want_peer_gdp);
    }
    pub fn tpSnapHooks() *const trunk.SSMCheckpoint.TpSnapHooks {
        return &m5_tp.snap_hooks;
    }
    pub fn tpCanRestoreSnap(cp_snap: tp_contract.EpochedSnapId, rows_snap: tp_contract.EpochedSnapId) bool {
        return m5_tp.canRestoreSnap(cp_snap, rows_snap);
    }
    pub fn tpLeadSnapRestore(r: *Request, cp_snap: tp_contract.EpochedSnapId, rows_snap: tp_contract.EpochedSnapId) anyerror!void {
        return m5_tp.leadSnapRestore(r, cp_snap, rows_snap);
    }
    pub fn tpResetSnaps() void {
        m5_tp.resetSnaps();
    }
    pub fn tpLeadDiskRestore(r: *Request, pos: usize, peer_gdp: []u8) anyerror!void {
        return m5_tp.leadDiskRestore(r, pos, peer_gdp);
    }

    // ── Calibration / KLD ──
    pub fn calibRunLoaded(
        a: std.mem.Allocator,
        io: std.Io,
        op: *ModelOpaque,
        dir: std.Io.Dir,
        path: []const u8,
        model_dir: []const u8,
        key: []const u8,
        inputs: []const []const u32,
        chunk: usize,
        batch: usize,
        pause_file: []const u8,
        head: bool,
        out: *kld_abi.Out,
    ) anyerror!void {
        return m5_calib.runLoaded(a, io_util.local(io), asModel(op), dir, path, model_dir, key, inputs, chunk, batch, pause_file, head, out);
    }
    pub fn calibBackfillTokens(a: std.mem.Allocator, io: std.Io, model_dir: []const u8, prompts_path: []const u8, calib: std.Io.Dir) anyerror!void {
        return m5_calib.backfillTokens(a, io_util.local(io), model_dir, prompts_path, calib);
    }
};

pub fn exportForwardOnly() void {
    unit_call.verifySigs(types.CoreHookSigs, fns);
    unit_call.verifySigs(fwd_call.Sigs, fns);
    unit_call.exportAll("sushi_mistral5_forward_", fns);
}

pub fn exportAll() void {
    exportForwardOnly();
    policy_exports.exportAll();
}
