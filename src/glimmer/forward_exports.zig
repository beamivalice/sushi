//! Muse-Glimmer-1.5 forward-compute C-ABI exports (`sushi_glimmer_forward_*` + `sushi_glimmer_policy_*`).
//!
//! Compiled inside `glimmer_forward.o` (`src/glimmer/forward_unit.zig`) under `-Dunits=true`,
//! and via `src/arch/registry.zig` under `-Dunits=false` and GPU tests.
const std = @import("std");
const io_util = @import("../io_util.zig");
const api = @import("../tensor/api.zig");
const trunk = @import("../trunk.zig");
const model_mod = @import("../model.zig");
const model_weights = @import("../model_weights.zig");
const unit_call = @import("../unit_call.zig");

const cfg_mod = @import("glimmer_config.zig");
const types = @import("glimmer_types.zig");
const state = @import("glimmer_state.zig");
const fwd_call = @import("glimmer_forward_call.zig");
const policy_exports = @import("forward_host_policy_exports.zig");
const g_model = @import("glimmer_model.zig");
const g_load = @import("glimmer_load.zig");
const g_vision = @import("glimmer_vision.zig");

const Arr = api.Arr;
const ModelConfig = model_mod.ModelConfig;
const Trunk = trunk.Trunk;
const ForwardCtx = trunk.ForwardCtx;
const ModelOpaque = types.ModelOpaque;
const TowerOpaque = types.TowerOpaque;
const Request = state.Request;
const Group = state.Group;
const ForwardOpts = types.ForwardOpts;
const VisionInput = types.VisionInput;
const TapSpec = types.TapSpec;

inline fn asModel(op: *ModelOpaque) *g_model.Model {
    return @ptrCast(@alignCast(op));
}

inline fn asModelConst(op: *const ModelOpaque) *const g_model.Model {
    return @ptrCast(@alignCast(op));
}

inline fn asTower(op: *TowerOpaque) *g_vision.Tower {
    return @ptrCast(@alignCast(op));
}

inline fn asTowerConst(op: *const TowerOpaque) *const g_vision.Tower {
    return @ptrCast(@alignCast(op));
}

inline fn asDFlashBox(op: *types.DFlash2StateOpaque) *g_model.DFlash2Box {
    return @ptrCast(@alignCast(op));
}

inline fn asDFlashBoxConst(op: *const types.DFlash2StateOpaque) *const g_model.DFlash2Box {
    return @ptrCast(@alignCast(op));
}

pub const fns = struct {
    pub fn modelDeinit(op: *ModelOpaque) void {
        asModel(op).deinit();
    }

    pub fn modelInit(a: std.mem.Allocator, cfg: *const ModelConfig, w: *trunk.Weights, s: api.Stream) anyerror!*ModelOpaque {
        const m = try g_model.Model.init(a, cfg, w, s);
        return @ptrCast(m);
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

    pub fn modelRequest(op: *ModelOpaque, ctx: *const ForwardCtx) *Request {
        return asModel(op).request(ctx);
    }

    pub fn modelEmbedRaw(op: *ModelOpaque, ids: []const u32) anyerror!Arr {
        return asModel(op).embedRaw(ids);
    }

    pub fn modelEmbedNormed(op: *ModelOpaque, ids: []const u32, vis: ?VisionInput) anyerror!Arr {
        return asModel(op).embedNormed(ids, vis);
    }

    pub fn modelLmHead(op: *ModelOpaque, hidden: Arr, skip_softcap: bool) anyerror!Arr {
        return asModel(op).lmHead(hidden, skip_softcap);
    }

    pub fn modelForward(op: *ModelOpaque, r: *Request, ids: []const u32, opts: ForwardOpts) anyerror!Arr {
        return asModel(op).forward(r, ids, opts);
    }

    pub fn modelForwardTrunk(xfm: *Trunk, ctx: *ForwardCtx, ids: Arr) anyerror!Arr {
        return g_model.forwardTrunk(xfm, ctx, ids);
    }

    pub fn modelJoinPlain(op: *ModelOpaque, reqs: []const *Request, ids: []const u32) anyerror!Arr {
        return asModel(op).joinPlain(reqs, ids);
    }

    pub fn modelForwardGroupsRaw(op: *ModelOpaque, groups: []const Group, emb: Arr, taps: ?TapSpec) anyerror!Arr {
        return asModel(op).forwardGroupsRaw(groups, emb, taps);
    }

    pub fn modelForwardGroupsAutoTaps(op: *ModelOpaque, groups: []const Group, emb: Arr) anyerror!Arr {
        return asModel(op).forwardGroupsAutoTaps(groups, emb);
    }

    pub fn modelLoadDrafter(io: std.Io, op: *ModelOpaque, draft_dir: []const u8) anyerror!void {
        return asModel(op).loadDrafter(io_util.local(io), draft_dir);
    }

    pub fn modelHasDrafter(op: *const ModelOpaque) bool {
        return asModelConst(op).hasDrafter();
    }

    pub fn modelDrafterBlockSize(op: *const ModelOpaque) u32 {
        return asModelConst(op).drafterBlockSize();
    }

    pub fn modelDrafterWindow(op: *const ModelOpaque) usize {
        return asModelConst(op).drafterWindow();
    }

    pub fn modelDrafterTapLayers(op: *const ModelOpaque, out: []usize) usize {
        return asModelConst(op).drafterTapLayers(out);
    }

    pub fn modelDraftBlock(op: *ModelOpaque, r: *Request, t1: u32, limit: ?u32, temp: f32, seed: ?u64) anyerror!types.Draft {
        return asModel(op).draftBlock(r, t1, limit, temp, seed);
    }

    pub fn modelDraftBlockTree(op: *ModelOpaque, r: *Request, t1: u32, limit: ?u32, temp: f32, seed: ?u64) anyerror!types.Draft {
        return asModel(op).draftBlockTree(r, t1, limit, temp, seed);
    }

    pub fn modelDraftBlocksBatch(op: *ModelOpaque, reqs: []const *Request, t1s: []const u32, limits: []const u32, temp: f32, seed: ?u64, out_drafts: []types.Draft) anyerror!void {
        return asModel(op).draftBlocksBatch(reqs, t1s, limits, temp, seed, out_drafts);
    }

    pub fn modelVerifyPlain(op: *ModelOpaque, r: *Request, id: u32) anyerror!Arr {
        return asModel(op).verifyPlain(r, id);
    }

    pub fn modelVerifyBlock(op: *ModelOpaque, r: *Request, ids: []const u32) anyerror!Arr {
        return asModel(op).verifyBlock(r, ids);
    }

    pub fn modelVerifyTree(op: *ModelOpaque, r: *Request, ids: []const u32, tree: types.TreeMeta) anyerror!Arr {
        return asModel(op).verifyTree(r, ids, tree);
    }

    pub fn modelFinishVerify(op: *ModelOpaque, r: *Request, accepted: usize) anyerror!void {
        return asModel(op).finishVerify(r, accepted);
    }

    pub fn modelFinishVerifyTree(op: *ModelOpaque, r: *Request, path: []const u32) anyerror!void {
        return asModel(op).finishVerifyTree(r, path);
    }

    pub fn modelFinishVerifyBatch(op: *ModelOpaque, reqs: []const *Request, accepteds: []const usize) anyerror!void {
        return asModel(op).finishVerifyBatch(reqs, accepteds);
    }

    pub fn modelAbortVerify(op: *ModelOpaque, r: *Request) void {
        asModel(op).abortVerify(r);
    }

    pub fn dflashStateDeinit(op: *types.DFlash2StateOpaque) void {
        asDFlashBox(op).deinitAndDestroy();
    }

    pub fn dflashStateReset(op: *types.DFlash2StateOpaque, start_pos: u32) void {
        asDFlashBox(op).state.reset(start_pos);
    }

    pub fn dflashStateBytes(op: *const types.DFlash2StateOpaque) u64 {
        return asDFlashBoxConst(op).state.byteSize();
    }

    pub fn visionTowerInit(a: std.mem.Allocator, vcfg: types.VisionConfig, w: *const model_weights.Weights) anyerror!*TowerOpaque {
        const t = try a.create(g_vision.Tower);
        errdefer a.destroy(t);
        t.* = try g_vision.Tower.init(a, vcfg, w);
        return @ptrCast(t);
    }

    pub fn visionTowerDeinit(op: *TowerOpaque) void {
        const t = asTower(op);
        const a = t.a;
        t.deinit();
        a.destroy(t);
    }

    pub fn visionTowerEncodeImage(op: *const TowerOpaque, patches: Arr, grid_h: u32, grid_w: u32) anyerror!Arr {
        return asTowerConst(op).encodeImage(patches, grid_h, grid_w);
    }

    pub fn visionTowerEncodeVideo(op: *const TowerOpaque, patches: Arr, grid_t: u32, grid_h: u32, grid_w: u32) anyerror!Arr {
        return asTowerConst(op).encodeVideo(patches, grid_t, grid_h, grid_w);
    }

    pub fn visionTowerPoolFactor(op: *const TowerOpaque) anyerror!u32 {
        return asTowerConst(op).cfg.videoPoolFactor();
    }

    pub fn loadWeights(io: std.Io, a: std.mem.Allocator, model_dir: []const u8, config: *const ModelConfig, load_vision: bool) anyerror!?model_weights.Weights {
        return g_load.weights(io_util.local(io), a, model_dir, config, load_vision);
    }

    pub fn loadResidentLoadBytes(io: std.Io, a: std.mem.Allocator, model_dir: []const u8, config: *const ModelConfig, load_vision: bool, mtp_on: bool) anyerror!?u64 {
        return g_load.residentLoadBytes(io_util.local(io), a, model_dir, config, load_vision, mtp_on);
    }
};

pub fn exportAll() void {
    policy_exports.exportAll();
    unit_call.verifySigs(types.CoreHookSigs, fns);
    unit_call.verifySigs(fwd_call.Sigs, fns);
    unit_call.exportAll("sushi_glimmer_forward_", fns);
}
