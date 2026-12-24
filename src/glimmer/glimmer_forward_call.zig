//! Type-only C-ABI client for `glimmer_forward.o` (`src/glimmer/forward_unit.zig`).
//!
//! Deliberately imports ONLY `glimmer_types.zig`, `glimmer_config.zig`, `glimmer_state.zig`,
//! and leaf modules — NEVER any forward/kernel/weights/model/load implementation files.
const std = @import("std");
const api = @import("../tensor/api.zig");
const trunk = @import("../trunk.zig");
const model_mod = @import("../model.zig");
const model_weights = @import("../model_weights.zig");
const checkpoint_catalog = @import("../checkpoint_catalog.zig");
const unit_call = @import("../unit_call.zig");

const cfg_mod = @import("glimmer_config.zig");
const types = @import("glimmer_types.zig");
const state = @import("glimmer_state.zig");

const Arr = api.Arr;
const ModelConfig = model_mod.ModelConfig;
const Trunk = trunk.Trunk;
const ForwardCtx = trunk.ForwardCtx;
const CheckpointCatalog = checkpoint_catalog.CheckpointCatalog;

pub const ModelOpaque = types.ModelOpaque;
pub const TowerOpaque = types.TowerOpaque;
pub const Request = state.Request;
pub const Group = state.Group;
pub const ForwardOpts = types.ForwardOpts;
pub const VisionInput = types.VisionInput;
pub const TapSpec = types.TapSpec;
pub const VisionConfig = types.VisionConfig;
pub const Draft = types.Draft;
pub const TreeMeta = types.TreeMeta;

pub const HostPolicySigs = struct {
    pub const loadCatalogResidentSplit = fn (std.mem.Allocator, *const CheckpointCatalog, *const ModelConfig, bool, bool, bool, bool) anyerror!?model_weights.ResidentSplit;
};

pub const Sigs = struct {
    pub const modelDeinit = fn (*ModelOpaque) void;
    pub const modelInit = fn (std.mem.Allocator, *const ModelConfig, *trunk.Weights, api.Stream) anyerror!*ModelOpaque;
    pub const modelStream = fn (*const ModelOpaque) api.Stream;
    pub const modelConfig = fn (*const ModelOpaque) *const cfg_mod.Config;
    pub const modelStorage = fn (*ModelOpaque) *trunk.Weights;
    pub const modelOwn = fn (*ModelOpaque) *Request;
    pub const modelRequest = fn (*ModelOpaque, *const ForwardCtx) *Request;
    pub const modelEmbedRaw = fn (*ModelOpaque, []const u32) anyerror!Arr;
    pub const modelEmbedNormed = fn (*ModelOpaque, []const u32, ?VisionInput) anyerror!Arr;
    pub const modelLmHead = fn (*ModelOpaque, Arr, bool) anyerror!Arr;
    pub const modelForward = fn (*ModelOpaque, *Request, []const u32, ForwardOpts) anyerror!Arr;
    pub const modelForwardTrunk = fn (*Trunk, *ForwardCtx, Arr) anyerror!Arr;
    pub const modelJoinPlain = fn (*ModelOpaque, []const *Request, []const u32) anyerror!Arr;
    pub const modelForwardGroupsRaw = fn (*ModelOpaque, []const Group, Arr, ?TapSpec) anyerror!Arr;
    pub const modelForwardGroupsAutoTaps = fn (*ModelOpaque, []const Group, Arr) anyerror!Arr;
    pub const modelLoadDrafter = fn (std.Io, *ModelOpaque, []const u8) anyerror!void;
    pub const modelHasDrafter = fn (*const ModelOpaque) bool;
    pub const modelDrafterBlockSize = fn (*const ModelOpaque) u32;
    pub const modelDrafterWindow = fn (*const ModelOpaque) usize;
    pub const modelDrafterTapLayers = fn (*const ModelOpaque, []usize) usize;
    pub const modelDraftBlock = fn (*ModelOpaque, *Request, u32, ?u32, f32, ?u64) anyerror!Draft;
    pub const modelDraftBlockTree = fn (*ModelOpaque, *Request, u32, ?u32, f32, ?u64) anyerror!Draft;
    pub const modelDraftBlocksBatch = fn (*ModelOpaque, []const *Request, []const u32, []const u32, f32, ?u64, []Draft) anyerror!void;
    pub const modelVerifyPlain = fn (*ModelOpaque, *Request, u32) anyerror!Arr;
    pub const modelVerifyBlock = fn (*ModelOpaque, *Request, []const u32) anyerror!Arr;
    pub const modelVerifyTree = fn (*ModelOpaque, *Request, []const u32, TreeMeta) anyerror!Arr;
    pub const modelFinishVerify = fn (*ModelOpaque, *Request, usize) anyerror!void;
    pub const modelFinishVerifyTree = fn (*ModelOpaque, *Request, []const u32) anyerror!void;
    pub const modelFinishVerifyBatch = fn (*ModelOpaque, []const *Request, []const usize) anyerror!void;
    pub const modelAbortVerify = fn (*ModelOpaque, *Request) void;
    pub const dflashStateDeinit = fn (*types.DFlash2StateOpaque) void;
    pub const dflashStateReset = fn (*types.DFlash2StateOpaque, u32) void;
    pub const dflashStateBytes = fn (*const types.DFlash2StateOpaque) u64;
    pub const visionTowerInit = fn (std.mem.Allocator, VisionConfig, *const model_weights.Weights) anyerror!*TowerOpaque;
    pub const visionTowerDeinit = fn (*TowerOpaque) void;
    pub const visionTowerEncodeImage = fn (*const TowerOpaque, Arr, u32, u32) anyerror!Arr;
    pub const visionTowerEncodeVideo = fn (*const TowerOpaque, Arr, u32, u32, u32) anyerror!Arr;
    pub const visionTowerPoolFactor = fn (*const TowerOpaque) anyerror!u32;
    pub const loadWeights = fn (std.Io, std.mem.Allocator, []const u8, *const ModelConfig, bool) anyerror!?model_weights.Weights;
    pub const loadResidentLoadBytes = fn (std.Io, std.mem.Allocator, []const u8, *const ModelConfig, bool, bool) anyerror!?u64;
};

inline fn callPolicy(comptime name: []const u8, args: std.meta.ArgsTuple(@field(HostPolicySigs, name))) @typeInfo(@field(HostPolicySigs, name)).@"fn".return_type.? {
    return unit_call.callTyped("sushi_glimmer_policy_" ++ name, @field(HostPolicySigs, name), args);
}

inline fn call(comptime name: []const u8, args: std.meta.ArgsTuple(@field(Sigs, name))) @typeInfo(@field(Sigs, name)).@"fn".return_type.? {
    return unit_call.callTyped("sushi_glimmer_forward_" ++ name, @field(Sigs, name), args);
}

pub fn of(xfm: *const Trunk) !*ModelOpaque {
    return state.ofConst(xfm).model orelse error.GlimmerModelMissing;
}

pub fn modelInit(a: std.mem.Allocator, cfg: *const ModelConfig, w: *trunk.Weights, s: api.Stream) anyerror!*ModelOpaque {
    return call("modelInit", .{ a, cfg, w, s });
}

pub fn modelDeinit(m: *ModelOpaque) void {
    call("modelDeinit", .{m});
}

pub fn modelStream(m: *const ModelOpaque) api.Stream {
    return call("modelStream", .{m});
}

pub fn modelConfig(m: *const ModelOpaque) *const cfg_mod.Config {
    return call("modelConfig", .{m});
}

pub fn modelStorage(m: *ModelOpaque) *trunk.Weights {
    return call("modelStorage", .{m});
}

pub fn modelOwn(m: *ModelOpaque) *Request {
    return call("modelOwn", .{m});
}

pub fn modelRequest(m: *ModelOpaque, ctx: *const ForwardCtx) *Request {
    return call("modelRequest", .{ m, ctx });
}

pub fn modelEmbedRaw(m: *ModelOpaque, ids: []const u32) anyerror!Arr {
    return call("modelEmbedRaw", .{ m, ids });
}

pub fn modelEmbedNormed(m: *ModelOpaque, ids: []const u32, vis: ?VisionInput) anyerror!Arr {
    return call("modelEmbedNormed", .{ m, ids, vis });
}

pub fn modelLmHead(m: *ModelOpaque, hidden: Arr, skip_softcap: bool) anyerror!Arr {
    return call("modelLmHead", .{ m, hidden, skip_softcap });
}

pub fn modelForward(m: *ModelOpaque, r: *Request, ids: []const u32, opts: ForwardOpts) anyerror!Arr {
    return call("modelForward", .{ m, r, ids, opts });
}

pub fn forwardTrunk(xfm: *Trunk, ctx: *ForwardCtx, ids: Arr) anyerror!Arr {
    return call("modelForwardTrunk", .{ xfm, ctx, ids });
}

pub fn modelJoinPlain(m: *ModelOpaque, reqs: []const *Request, ids: []const u32) anyerror!Arr {
    return call("modelJoinPlain", .{ m, reqs, ids });
}

pub fn modelForwardGroupsRaw(m: *ModelOpaque, groups: []const Group, emb: Arr, taps: ?TapSpec) anyerror!Arr {
    return call("modelForwardGroupsRaw", .{ m, groups, emb, taps });
}

pub fn modelForwardGroupsAutoTaps(m: *ModelOpaque, groups: []const Group, emb: Arr) anyerror!Arr {
    return call("modelForwardGroupsAutoTaps", .{ m, groups, emb });
}

pub fn modelLoadDrafter(io: std.Io, m: *ModelOpaque, draft_dir: []const u8) anyerror!void {
    return call("modelLoadDrafter", .{ io, m, draft_dir });
}

pub fn modelHasDrafter(m: *const ModelOpaque) bool {
    return call("modelHasDrafter", .{m});
}

pub fn modelDrafterBlockSize(m: *const ModelOpaque) u32 {
    return call("modelDrafterBlockSize", .{m});
}

pub fn modelDrafterWindow(m: *const ModelOpaque) usize {
    return call("modelDrafterWindow", .{m});
}

pub fn modelDrafterTapLayers(m: *const ModelOpaque, out: []usize) usize {
    return call("modelDrafterTapLayers", .{ m, out });
}

pub fn modelDraftBlock(m: *ModelOpaque, r: *Request, t1: u32, limit: ?u32, temp: f32, seed: ?u64) anyerror!Draft {
    return call("modelDraftBlock", .{ m, r, t1, limit, temp, seed });
}

pub fn modelDraftBlockTree(m: *ModelOpaque, r: *Request, t1: u32, limit: ?u32, temp: f32, seed: ?u64) anyerror!Draft {
    return call("modelDraftBlockTree", .{ m, r, t1, limit, temp, seed });
}

pub fn modelDraftBlocksBatch(m: *ModelOpaque, reqs: []const *Request, t1s: []const u32, limits: []const u32, temp: f32, seed: ?u64, out_drafts: []Draft) anyerror!void {
    return call("modelDraftBlocksBatch", .{ m, reqs, t1s, limits, temp, seed, out_drafts });
}

pub fn modelVerifyPlain(m: *ModelOpaque, r: *Request, id: u32) anyerror!Arr {
    return call("modelVerifyPlain", .{ m, r, id });
}

pub fn modelVerifyBlock(m: *ModelOpaque, r: *Request, ids: []const u32) anyerror!Arr {
    return call("modelVerifyBlock", .{ m, r, ids });
}

pub fn modelVerifyTree(m: *ModelOpaque, r: *Request, ids: []const u32, tree: TreeMeta) anyerror!Arr {
    return call("modelVerifyTree", .{ m, r, ids, tree });
}

pub fn modelFinishVerify(m: *ModelOpaque, r: *Request, accepted: usize) anyerror!void {
    return call("modelFinishVerify", .{ m, r, accepted });
}

pub fn modelFinishVerifyTree(m: *ModelOpaque, r: *Request, path: []const u32) anyerror!void {
    return call("modelFinishVerifyTree", .{ m, r, path });
}

pub fn modelFinishVerifyBatch(m: *ModelOpaque, reqs: []const *Request, accepteds: []const usize) anyerror!void {
    return call("modelFinishVerifyBatch", .{ m, reqs, accepteds });
}

pub fn modelAbortVerify(m: *ModelOpaque, r: *Request) void {
    call("modelAbortVerify", .{ m, r });
}

pub fn visionTowerInit(a: std.mem.Allocator, vcfg: VisionConfig, w: *const model_weights.Weights) anyerror!*TowerOpaque {
    return call("visionTowerInit", .{ a, vcfg, w });
}

pub fn visionTowerDeinit(t: *TowerOpaque) void {
    call("visionTowerDeinit", .{t});
}

pub fn visionTowerEncodeImage(t: *const TowerOpaque, patches: Arr, grid_h: u32, grid_w: u32) anyerror!Arr {
    return call("visionTowerEncodeImage", .{ t, patches, grid_h, grid_w });
}

pub fn visionTowerEncodeVideo(t: *const TowerOpaque, patches: Arr, grid_t: u32, grid_h: u32, grid_w: u32) anyerror!Arr {
    return call("visionTowerEncodeVideo", .{ t, patches, grid_t, grid_h, grid_w });
}

pub fn visionTowerPoolFactor(t: *const TowerOpaque) anyerror!u32 {
    return call("visionTowerPoolFactor", .{t});
}

pub const load = struct {
    pub fn weights(io: std.Io, a: std.mem.Allocator, model_dir: []const u8, config: *const ModelConfig, load_vision: bool) anyerror!?model_weights.Weights {
        return call("loadWeights", .{ io, a, model_dir, config, load_vision });
    }

    pub fn residentLoadBytes(io: std.Io, a: std.mem.Allocator, model_dir: []const u8, config: *const ModelConfig, load_vision: bool, mtp_on: bool) anyerror!?u64 {
        return call("loadResidentLoadBytes", .{ io, a, model_dir, config, load_vision, mtp_on });
    }

    pub fn catalogResidentSplit(
        a: std.mem.Allocator,
        catalog: *const CheckpointCatalog,
        config: *const ModelConfig,
        streamed: bool,
        want_vision: bool,
        mtp_on: bool,
        allow_fallback: bool,
    ) anyerror!?model_weights.ResidentSplit {
        return callPolicy("loadCatalogResidentSplit", .{ a, catalog, config, streamed, want_vision, mtp_on, allow_fallback });
    }
};
