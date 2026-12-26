//! Type-only C-ABI client for `mistral5_forward.o` (`src/mistral5/forward_unit.zig`).
//!
//! Deliberately imports ONLY `mistral5_types.zig`, `mistral5_config.zig`, `mistral5_state.zig`,
//! and leaf modules — NEVER any forward/kernel/weights/stream/vision/MTP/offload/load/calib files.
//!
//! Every signature in `Sigs` and `HostPolicySigs` is comptime-checked against
//! `forward_exports.fns` and `forward_host_policy_exports.fns` via `unit_call.verifySigs`.
const std = @import("std");
const api = @import("../tensor/api.zig");
const trunk = @import("../trunk.zig");
const model_mod = @import("../model.zig");
const model_weights = @import("../model_weights.zig");
const checkpoint_catalog = @import("../checkpoint_catalog.zig");
const sampler = @import("../sampler.zig");
const drafter_rows = @import("../drafter_rows.zig");
const kind = @import("../spec_kind.zig");
const kld_abi = @import("../kld_abi.zig");
const tp_contract = @import("../tp/contract.zig");
const unit_call = @import("../unit_call.zig");

const cfg_mod = @import("mistral5_config.zig");
const types = @import("mistral5_types.zig");
const state = @import("mistral5_state.zig");

const Arr = api.Arr;
const ModelConfig = model_mod.ModelConfig;
const Trunk = trunk.Trunk;
const ForwardCtx = trunk.ForwardCtx;
const CheckpointCatalog = checkpoint_catalog.CheckpointCatalog;

pub const ModelOpaque = types.ModelOpaque;
pub const TowerOpaque = types.TowerOpaque;
pub const OffloadRuntimeOpaque = types.OffloadRuntimeOpaque;
pub const Request = state.Request;
pub const GroupSpec = state.GroupSpec;
pub const Group = state.Group;
pub const RestoreBinding = state.RestoreBinding;
pub const Draft = types.Draft;
pub const VisionConfig = types.VisionConfig;
pub const VisionRows = types.VisionRows;
pub const Mode = types.Mode;
pub const SnapTakeResult = types.SnapTakeResult;
pub const max_batch = types.max_batch;
pub const max_group_rows = types.max_group_rows;
pub const max_dsa_layers = types.max_dsa_layers;
pub const rows = types.rows;
pub const copyRows = types.copyRows;

pub const OffloadSlotInfo = struct {
    active: bool,
    n_trunk: usize,
    mtp_enabled: bool,
};

/// Pure-CPU policy queries also exported in `host_tier == true` (`test-host-bills`, `test-host-core`).
pub const HostPolicySigs = struct {
    pub const naxMinRows = fn () c_int;
    pub const exactVerifyRows = fn (*const Trunk) usize;
    pub const stageBlock = fn (*const Trunk) u32;
    pub const stochasticDraftEnabled = fn () bool;
    pub const soloCostPriors = fn (*const Trunk) ?drafter_rows.CostPriors;
    pub const drafterDiag = fn () drafter_rows.Diag;
    pub const modelHasStream = fn (*const ModelOpaque) bool;
    pub const modelStreamCacheBias = fn (*const ModelOpaque) f32;
    pub const loadCatalogResidentSplit = fn (std.mem.Allocator, *const CheckpointCatalog, *const ModelConfig, bool, bool, bool, bool) anyerror!?model_weights.ResidentSplit;
    pub const loadStreamedSplit = fn (std.Io, std.mem.Allocator, []const u8, *const ModelConfig) anyerror!?model_weights.ResidentSplit;
    pub const loadVisionAttachBytes = fn (*const CheckpointCatalog, *const ModelConfig, bool) ?u64;
};

pub const Sigs = struct {
    // Core hooks used by `mistral5_state.zig` (also verified via `types.CoreHookSigs`)
    pub const modelDeinit = fn (*ModelOpaque) void;
    pub const modelServedWarmBegin = fn (*ModelOpaque) void;
    pub const modelServedWarmEnd = fn (*ModelOpaque) void;
    pub const modelMtpEnabled = fn (*const ModelOpaque) bool;
    pub const offloadAllocSlot = fn (*OffloadRuntimeOpaque) anyerror!u8;
    pub const offloadFreeSlot = fn (*OffloadRuntimeOpaque, u8) void;
    pub const offloadClearRows = fn (*OffloadRuntimeOpaque, u8, u8, usize, usize) anyerror!void;
    pub const offloadTruncateSlot = fn (*OffloadRuntimeOpaque, u8, usize, usize) anyerror!void;
    pub const tpLeadDropReq = fn (u64) void;

    // Model lifecycle & accessors
    pub const modelInit = fn (std.mem.Allocator, *const ModelConfig, *trunk.Weights, api.Stream) anyerror!*ModelOpaque;
    pub const modelConfigureStream = fn (*ModelOpaque, f32, ?[]const u8, bool, bool) bool;
    pub const modelStreamWarmState = fn (*ModelOpaque, bool) bool;
    pub const modelStream = fn (*const ModelOpaque) api.Stream;
    pub const modelConfig = fn (*const ModelOpaque) *const cfg_mod.Config;
    pub const modelStorage = fn (*ModelOpaque) *trunk.Weights;
    pub const modelOwn = fn (*ModelOpaque) *Request;
    pub const modelPlainKeepHiddenPtr = fn (*ModelOpaque) *bool;
    pub const modelRequest = fn (*ModelOpaque, *const ForwardCtx) *Request;
    pub const modelCanAccommodateOffload = fn (*const ModelOpaque, u32) bool;
    pub const modelKvOffload = fn (*const ModelOpaque) ?*OffloadRuntimeOpaque;
    pub const modelClearKvOffloadForTest = fn (*ModelOpaque) void;
    pub const modelUnbindSidecarKey = fn (*ModelOpaque, usize) void;
    pub const modelBindSidecarSlot = fn (*ModelOpaque, usize, ?u8, usize) void;
    pub const modelLookupSidecarSlot = fn (*const ModelOpaque, usize) ?u8;
    pub const modelSidecarCapturedPos = fn (*const ModelOpaque, u8) usize;
    pub const modelBindRestore = fn (*ModelOpaque, usize, *Request) void;
    pub const modelRestoreBinding = fn (*ModelOpaque, usize) ?*RestoreBinding;
    pub const modelFast6GreedyHead = fn (*const ModelOpaque) bool;
    pub const modelGreedyHeadSupported = fn (*const ModelOpaque) bool;
    pub const modelGreedyVerifyEligible = fn (*const ModelOpaque, *const ForwardCtx, bool, usize) bool;
    pub const modelEnsureOffload = fn (*ModelOpaque, *Request) anyerror!void;

    // Model forward / verify / batch / warm
    pub const modelEmbed = fn (*ModelOpaque, []const u32) anyerror!Arr;
    pub const modelLmHead = fn (*ModelOpaque, Arr) anyerror!Arr;
    pub const modelForward = fn (*ModelOpaque, *Request, []const u32, ?VisionRows, Mode) anyerror!Arr;
    pub const modelForwardTrunk = fn (*Trunk, *ForwardCtx, Arr) anyerror!Arr;
    pub const modelForwardVerifyGreedy = fn (*ModelOpaque, *Request, []const u32, ?Arr) anyerror!Arr;
    pub const modelVerifyPlain = fn (*ModelOpaque, *Request, u32) anyerror!Arr;
    pub const modelVerifyPlainGreedy = fn (*ModelOpaque, *Request, u32, ?Arr) anyerror!Arr;
    pub const modelFinishVerify = fn (*ModelOpaque, *Request, usize) anyerror!void;
    pub const modelJoinPlain = fn (*ModelOpaque, []const *Request, []const u32, bool) anyerror!Arr;
    pub const modelJoinPlainGreedy = fn (*ModelOpaque, []const *Request, []const u32, bool, ?Arr) anyerror!Arr;
    pub const modelForwardGroups = fn (*ModelOpaque, []const GroupSpec) anyerror!Arr;
    pub const modelForwardGroupsGreedy = fn (*ModelOpaque, []const GroupSpec, ?Arr) anyerror!Arr;
    pub const forwardGroupsRaw = fn (*ModelOpaque, []const Group, Arr) anyerror!Arr;
    pub const warmHeadRows = fn () anyerror!void;

    // MTP drafter
    pub const mtpPrime = fn (*ModelOpaque, *Request, usize, Arr, Arr) anyerror!Arr;
    pub const mtpDraft = fn (*ModelOpaque, *Request, u32, usize) anyerror!Draft;
    pub const mtpDraftSampled = fn (*ModelOpaque, *Request, u32, usize, sampler.SamplingParams, u64, u64) anyerror!Draft;
    pub const mtpDraftBatch = fn (*ModelOpaque, []const *Request, []const u32, []const usize, []Draft) anyerror!void;

    // Vision tower
    pub const visionTowerInit = fn (std.mem.Allocator, VisionConfig, *model_weights.Weights) anyerror!*TowerOpaque;
    pub const visionTowerInitDynamic = fn (std.mem.Allocator, VisionConfig, *model_weights.Weights) anyerror!*TowerOpaque;
    pub const visionTowerWarmDry = fn (std.mem.Allocator, VisionConfig, bool) anyerror!void;
    pub const visionTowerDeinit = fn (*TowerOpaque) void;
    pub const visionTowerEncode = fn (*TowerOpaque, Arr, u32, u32) anyerror!Arr;

    // Offload prefix sidecar
    pub const offloadReadRowsHost = fn (*OffloadRuntimeOpaque, u8, u8, usize, []u8) anyerror!void;
    pub const offloadWriteRowsHost = fn (*OffloadRuntimeOpaque, u8, u8, usize, []const u8) anyerror!void;
    pub const offloadRestoreSlotFromKvp = fn (*OffloadRuntimeOpaque, u8, []const u8, u64, []const usize) anyerror!bool;
    pub const offloadSetKvpPin = fn (*OffloadRuntimeOpaque, u8, ?*anyopaque, u64) void;
    pub const offloadWarmPrefillTail = fn (*OffloadRuntimeOpaque, u8, usize, usize) void;
    pub const offloadSnapshotSlotToKvp = fn (*OffloadRuntimeOpaque, u8, []const u8, u64, []const usize) anyerror!bool;
    pub const offloadSlotInfo = fn (*const OffloadRuntimeOpaque, u8) OffloadSlotInfo;

    // Load
    pub const loadWeights = fn (std.Io, std.mem.Allocator, []const u8, *const ModelConfig, bool) anyerror!?model_weights.Weights;
    pub const loadVisionWeights = fn (std.Io, std.mem.Allocator, []const u8, *const ModelConfig) anyerror!model_weights.Weights;
    pub const loadResidentLoadBytes = fn (std.Io, std.mem.Allocator, []const u8, *const ModelConfig, bool, bool) anyerror!?u64;
    pub const loadFollowUntilWarmDone = fn (*Trunk) anyerror!void;

    // ── TP leader/follower RPC (owned by `mistral5_tp.zig` inside `mistral5_forward.o`) ──
    pub const tpFollowLoop = fn (*Trunk) anyerror!void;
    pub const tpLeadVerifyPlain = fn (*const ModelOpaque, *Request, u32) anyerror!void;
    pub const tpLeadVerify = fn (*const ModelOpaque, *Request, []const u32) anyerror!void;
    pub const tpLeadFinishVerify = fn (*const ModelOpaque, *Request, usize) anyerror!void;
    pub const tpLeadAbortVerify = fn (*const ModelOpaque, *Request) anyerror!void;
    pub const tpLeadBeginGroupVerify = fn (*const ModelOpaque, *Request, []const u32) anyerror!void;
    pub const tpLeadForwardPrefillGroups = fn (*const ModelOpaque, []const Group, []const usize, []const bool, []const u32) anyerror!void;
    pub const tpOnSnapLean = fn (tp_contract.EpochedSnapId) void;
    pub const tpReqIdOf = fn (*const ModelOpaque, *const Request) u64;
    pub const tpLeadSnapTakeWithPeerGdp = fn (*const ModelOpaque, *Request, usize, bool, bool) anyerror!SnapTakeResult;
    pub const tpSnapHooks = fn () *const trunk.SSMCheckpoint.TpSnapHooks;
    pub const tpCanRestoreSnap = fn (tp_contract.EpochedSnapId, tp_contract.EpochedSnapId) bool;
    pub const tpLeadSnapRestore = fn (*Request, tp_contract.EpochedSnapId, tp_contract.EpochedSnapId) anyerror!void;
    pub const tpResetSnaps = fn () void;
    pub const tpLeadDiskRestore = fn (*Request, usize, []u8) anyerror!void;

    // Calibration / KLD
    pub const calibRunLoaded = fn (std.mem.Allocator, std.Io, *ModelOpaque, std.Io.Dir, []const u8, []const u8, []const u8, []const []const u32, usize, usize, []const u8, bool, *kld_abi.Out) anyerror!void;
    pub const calibBackfillTokens = fn (std.mem.Allocator, std.Io, []const u8, []const u8, std.Io.Dir) anyerror!void;
};

inline fn callPolicy(comptime name: []const u8, args: std.meta.ArgsTuple(@field(HostPolicySigs, name))) @typeInfo(@field(HostPolicySigs, name)).@"fn".return_type.? {
    return unit_call.callTyped("sushi_mistral5_policy_" ++ name, @field(HostPolicySigs, name), args);
}

inline fn call(comptime name: []const u8, args: std.meta.ArgsTuple(@field(Sigs, name))) @typeInfo(@field(Sigs, name)).@"fn".return_type.? {
    return unit_call.callTyped("sushi_mistral5_forward_" ++ name, @field(Sigs, name), args);
}

// ── Model helpers ──
pub fn of(xfm: *const Trunk) !*ModelOpaque {
    return state.ofConst(xfm).model orelse error.Mistral5ModelMissing;
}
pub fn modelInit(a: std.mem.Allocator, cfg: *const ModelConfig, w: *trunk.Weights, s: api.Stream) anyerror!*ModelOpaque {
    return call("modelInit", .{ a, cfg, w, s });
}
pub fn modelDeinit(m: *ModelOpaque) void {
    call("modelDeinit", .{m});
}
pub fn modelConfigureStream(m: *ModelOpaque, bias: f32, label: ?[]const u8, auto: bool, adaptive: bool) bool {
    return call("modelConfigureStream", .{ m, bias, label, auto, adaptive });
}
pub fn modelHasStream(m: *const ModelOpaque) bool {
    return callPolicy("modelHasStream", .{m});
}
pub fn modelStreamCacheBias(m: *const ModelOpaque) f32 {
    return callPolicy("modelStreamCacheBias", .{m});
}
pub fn modelStreamWarmState(m: *ModelOpaque, on: bool) bool {
    return call("modelStreamWarmState", .{ m, on });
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
pub fn modelMtpEnabled(m: *const ModelOpaque) bool {
    return call("modelMtpEnabled", .{m});
}
pub fn modelPlainKeepHiddenPtr(m: *ModelOpaque) *bool {
    return call("modelPlainKeepHiddenPtr", .{m});
}
pub fn modelRequest(m: *ModelOpaque, ctx: *const ForwardCtx) *Request {
    return call("modelRequest", .{ m, ctx });
}
pub fn modelCanAccommodateOffload(m: *const ModelOpaque, n: u32) bool {
    return call("modelCanAccommodateOffload", .{ m, n });
}
pub fn modelKvOffload(m: *const ModelOpaque) ?*OffloadRuntimeOpaque {
    return call("modelKvOffload", .{m});
}
pub fn modelClearKvOffloadForTest(m: *ModelOpaque) void {
    call("modelClearKvOffloadForTest", .{m});
}
pub fn modelUnbindSidecarKey(m: *ModelOpaque, cache_key: usize) void {
    call("modelUnbindSidecarKey", .{ m, cache_key });
}
pub fn modelBindSidecarSlot(m: *ModelOpaque, cache_key: usize, slot: ?u8, pos: usize) void {
    call("modelBindSidecarSlot", .{ m, cache_key, slot, pos });
}
pub fn modelLookupSidecarSlot(m: *const ModelOpaque, cache_key: usize) ?u8 {
    return call("modelLookupSidecarSlot", .{ m, cache_key });
}
pub fn modelSidecarCapturedPos(m: *const ModelOpaque, slot: u8) usize {
    return call("modelSidecarCapturedPos", .{ m, slot });
}
pub fn modelBindRestore(m: *ModelOpaque, key: usize, r: *Request) void {
    call("modelBindRestore", .{ m, key, r });
}
pub fn modelRestoreBinding(m: *ModelOpaque, key: usize) ?*RestoreBinding {
    return call("modelRestoreBinding", .{ m, key });
}
pub fn modelFast6GreedyHead(m: *const ModelOpaque) bool {
    return call("modelFast6GreedyHead", .{m});
}
pub fn modelGreedyHeadSupported(m: *const ModelOpaque) bool {
    return call("modelGreedyHeadSupported", .{m});
}
pub fn modelGreedyVerifyEligible(m: *const ModelOpaque, ctx: *const ForwardCtx, masked: bool, n: usize) bool {
    return call("modelGreedyVerifyEligible", .{ m, ctx, masked, n });
}
pub fn modelEnsureOffload(m: *ModelOpaque, r: *Request) anyerror!void {
    return call("modelEnsureOffload", .{ m, r });
}
pub fn modelEmbed(m: *ModelOpaque, ids: []const u32) anyerror!Arr {
    return call("modelEmbed", .{ m, ids });
}
pub fn modelLmHead(m: *ModelOpaque, x: Arr) anyerror!Arr {
    return call("modelLmHead", .{ m, x });
}
pub fn modelForward(m: *ModelOpaque, r: *Request, ids: []const u32, vision: ?VisionRows, mode: Mode) anyerror!Arr {
    return call("modelForward", .{ m, r, ids, vision, mode });
}
pub fn forwardTrunk(xfm: *Trunk, ctx: *ForwardCtx, ids: Arr) anyerror!Arr {
    return call("modelForwardTrunk", .{ xfm, ctx, ids });
}
pub fn modelForwardVerifyGreedy(m: *ModelOpaque, r: *Request, ids: []const u32, suppress: ?Arr) anyerror!Arr {
    return call("modelForwardVerifyGreedy", .{ m, r, ids, suppress });
}
pub fn modelVerifyPlain(m: *ModelOpaque, r: *Request, id: u32) anyerror!Arr {
    return call("modelVerifyPlain", .{ m, r, id });
}
pub fn modelVerifyPlainGreedy(m: *ModelOpaque, r: *Request, id: u32, suppress: ?Arr) anyerror!Arr {
    return call("modelVerifyPlainGreedy", .{ m, r, id, suppress });
}
pub fn modelFinishVerify(m: *ModelOpaque, r: *Request, accepted: usize) anyerror!void {
    return call("modelFinishVerify", .{ m, r, accepted });
}
pub fn modelJoinPlain(m: *ModelOpaque, reqs: []const *Request, ids: []const u32, keep: bool) anyerror!Arr {
    return call("modelJoinPlain", .{ m, reqs, ids, keep });
}
pub fn modelJoinPlainGreedy(m: *ModelOpaque, reqs: []const *Request, ids: []const u32, keep: bool, suppress: ?Arr) anyerror!Arr {
    return call("modelJoinPlainGreedy", .{ m, reqs, ids, keep, suppress });
}
pub fn modelForwardGroups(m: *ModelOpaque, groups: []const GroupSpec) anyerror!Arr {
    return call("modelForwardGroups", .{ m, groups });
}
pub fn modelForwardGroupsGreedy(m: *ModelOpaque, groups: []const GroupSpec, suppress: ?Arr) anyerror!Arr {
    return call("modelForwardGroupsGreedy", .{ m, groups, suppress });
}
pub fn forwardGroupsRaw(m: *ModelOpaque, groups: []const Group, emb: Arr) anyerror!Arr {
    return call("forwardGroupsRaw", .{ m, groups, emb });
}
pub fn warmHeadRows() anyerror!void {
    return call("warmHeadRows", .{});
}

// ── Vision tower ──
pub fn visionTowerInit(a: std.mem.Allocator, v: VisionConfig, w: *model_weights.Weights) anyerror!*TowerOpaque {
    return call("visionTowerInit", .{ a, v, w });
}
pub fn visionTowerInitDynamic(a: std.mem.Allocator, v: VisionConfig, w: *model_weights.Weights) anyerror!*TowerOpaque {
    return call("visionTowerInitDynamic", .{ a, v, w });
}
pub fn visionTowerWarmDry(a: std.mem.Allocator, v: VisionConfig, use_fast8: bool) anyerror!void {
    return call("visionTowerWarmDry", .{ a, v, use_fast8 });
}
pub fn visionTowerDeinit(t: *TowerOpaque) void {
    call("visionTowerDeinit", .{t});
}
pub fn visionTowerEncode(t: *TowerOpaque, patches: Arr, h: u32, w: u32) anyerror!Arr {
    return call("visionTowerEncode", .{ t, patches, h, w });
}

// ── Offload sidecar helpers ──
pub fn offloadReadRowsHost(rt: *OffloadRuntimeOpaque, slot: u8, layer: u8, n: usize, dst: []u8) anyerror!void {
    return call("offloadReadRowsHost", .{ rt, slot, layer, n, dst });
}
pub fn offloadWriteRowsHost(rt: *OffloadRuntimeOpaque, slot: u8, layer: u8, n: usize, src: []const u8) anyerror!void {
    return call("offloadWriteRowsHost", .{ rt, slot, layer, n, src });
}
pub fn offloadRestoreSlotFromKvp(rt: *OffloadRuntimeOpaque, slot: u8, kvp_dir: []const u8, entry_id: u64, counts: []const usize) anyerror!bool {
    return call("offloadRestoreSlotFromKvp", .{ rt, slot, kvp_dir, entry_id, counts });
}
pub fn offloadSetKvpPin(rt: *OffloadRuntimeOpaque, slot: u8, tier_ctx: ?*anyopaque, entry_id: u64) void {
    call("offloadSetKvpPin", .{ rt, slot, tier_ctx, entry_id });
}
pub fn offloadWarmPrefillTail(rt: *OffloadRuntimeOpaque, slot: u8, pos: usize, mtp_pos: usize) void {
    call("offloadWarmPrefillTail", .{ rt, slot, pos, mtp_pos });
}
pub fn offloadSnapshotSlotToKvp(rt: *OffloadRuntimeOpaque, slot: u8, kvp_dir: []const u8, entry_id: u64, counts: []const usize) anyerror!bool {
    return call("offloadSnapshotSlotToKvp", .{ rt, slot, kvp_dir, entry_id, counts });
}
pub fn offloadSlotInfo(rt: *const OffloadRuntimeOpaque, slot: u8) OffloadSlotInfo {
    return call("offloadSlotInfo", .{ rt, slot });
}

// ── Drafter namespace (drop-in for `mistral5_mtp.zig` across `mistral5.o`) ──
pub const drafter = struct {
    pub const kinds = [_]kind.Kind{.mtp};
    pub const head_kind: kind.Kind = .mtp;
    pub const uses_drafter_rounds = true;
    pub const Head = *Trunk;
    pub const checkpoint_depth = types.mtp_checkpoint_depth;
    pub const depth = types.mtp_depth;
    pub const max_rows = types.mtp_max_rows;
    pub const Draft = types.Draft;
    pub const diag_env = "SUSHI_MISTRAL5_MTP_ROWS";

    pub fn headOf(xfm: *Trunk, enabled: bool, _: ?*anyopaque) ?Head {
        if (!enabled) return null;
        const m = state.ofConst(xfm).model orelse return null;
        return if (modelMtpEnabled(m)) xfm else null;
    }

    pub fn drafterDiag() drafter_rows.Diag {
        return callPolicy("drafterDiag", .{});
    }

    pub fn soloCostPriorsFor(hidden_size: usize, expert_resident: bool, has_g17: bool) ?drafter_rows.CostPriors {
        if (!expert_resident) return null;
        if (has_g17) {
            return if (hidden_size <= 4096)
                .{ .plain_ms = 7.8, .step_ms = 0.7, .draft_ms = 0.8 }
            else
                .{ .plain_ms = 20.5, .step_ms = 2.2, .draft_ms = 1.0 };
        }
        return if (hidden_size <= 4096)
            .{ .plain_ms = 16.0, .step_ms = 3.0, .draft_ms = 3.5 }
        else
            .{ .plain_ms = 42.0, .step_ms = 7.5, .draft_ms = 4.5 };
    }

    pub fn soloCostPriors(xfm: *const Trunk) ?drafter_rows.CostPriors {
        return callPolicy("soloCostPriors", .{xfm});
    }

    pub fn exactVerifyRowsFor(is_pair1: bool, has_g17: bool, max_h: usize) usize {
        if (is_pair1 and has_g17) {
            const limit: usize = @intCast(@max(0, types.pair1DecodeTokensG17(max_h)));
            return @min(@as(usize, max_rows), limit);
        }
        return max_rows;
    }

    pub fn exactLosslessRowsG17(nax_min_rows: usize, top_k: usize) usize {
        return @min(max_rows, nax_min_rows -| 1, 512 / @max(top_k, 1));
    }

    pub fn exactVerifyRows(xfm: *const Trunk) usize {
        return callPolicy("exactVerifyRows", .{xfm});
    }

    pub fn stageBlock(xfm: *const Trunk) u32 {
        return callPolicy("stageBlock", .{xfm});
    }

    pub fn stochasticDraftEnabled() bool {
        return callPolicy("stochasticDraftEnabled", .{});
    }

    pub fn prime(m: *ModelOpaque, req: *Request, pos: usize, embedding: Arr, hidden: Arr) anyerror!Arr {
        return call("mtpPrime", .{ m, req, pos, embedding, hidden });
    }

    pub fn draft(m: *ModelOpaque, req: *Request, pending: u32, limit: usize) anyerror!types.Draft {
        return call("mtpDraft", .{ m, req, pending, limit });
    }

    pub fn draftSampled(m: *ModelOpaque, req: *Request, pending: u32, limit: usize, sampling: sampler.SamplingParams, round_root: u64, draw_base: u64) anyerror!types.Draft {
        return call("mtpDraftSampled", .{ m, req, pending, limit, sampling, round_root, draw_base });
    }

    pub fn draftBatch(m: *ModelOpaque, reqs: []const *Request, pendings: []const u32, limits: []const usize, drafts_out: []types.Draft) anyerror!void {
        return call("mtpDraftBatch", .{ m, reqs, pendings, limits, drafts_out });
    }
};

// ── Load namespace (drop-in for `mistral5_load.zig` across `mistral5.o`) ──
pub const load = struct {
    pub const isStreamingActive = types.isStreamingActive;

    pub fn weights(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8, config: *const ModelConfig, load_vision: bool) anyerror!?model_weights.Weights {
        return call("loadWeights", .{ io, allocator, model_dir, config, load_vision });
    }

    pub fn visionWeights(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8, config: *const ModelConfig) anyerror!model_weights.Weights {
        return call("loadVisionWeights", .{ io, allocator, model_dir, config });
    }

    pub fn visionAttachBytes(catalog: *const CheckpointCatalog, config: *const ModelConfig, vision_bf16: bool) ?u64 {
        return callPolicy("loadVisionAttachBytes", .{ catalog, config, vision_bf16 });
    }

    pub fn residentLoadBytes(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8, config: *const ModelConfig, load_vision: bool, mtp_on: bool) anyerror!?u64 {
        return call("loadResidentLoadBytes", .{ io, allocator, model_dir, config, load_vision, mtp_on });
    }

    pub fn followUntilWarmDone(xfm: *Trunk) anyerror!void {
        return call("loadFollowUntilWarmDone", .{xfm});
    }

    pub fn catalogResidentSplit(
        allocator: std.mem.Allocator,
        catalog: *const CheckpointCatalog,
        config: *const ModelConfig,
        streamed: bool,
        want_vision: bool,
        mtp_on: bool,
        allow_fallback: bool,
    ) anyerror!?model_weights.ResidentSplit {
        return callPolicy("loadCatalogResidentSplit", .{ allocator, catalog, config, streamed, want_vision, mtp_on, allow_fallback });
    }

    pub fn streamedSplit(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8, config: *const ModelConfig) anyerror!?model_weights.ResidentSplit {
        return callPolicy("loadStreamedSplit", .{ io, allocator, model_dir, config });
    }
};

// ── TP leader/follower helpers (called by `arch.zig`, `mistral5_drafter.zig`, `mistral5_sched.zig` in `mistral5.o`) ──
pub fn tpFollowLoop(xfm: *Trunk) anyerror!void {
    return call("tpFollowLoop", .{xfm});
}
pub fn tpLeadVerifyPlain(m: *const ModelOpaque, r: *Request, id: u32) anyerror!void {
    return call("tpLeadVerifyPlain", .{ m, r, id });
}
pub fn tpLeadVerify(m: *const ModelOpaque, r: *Request, ids: []const u32) anyerror!void {
    return call("tpLeadVerify", .{ m, r, ids });
}
pub fn tpLeadFinishVerify(m: *const ModelOpaque, r: *Request, accepted: usize) anyerror!void {
    return call("tpLeadFinishVerify", .{ m, r, accepted });
}
pub fn tpLeadAbortVerify(m: *const ModelOpaque, r: *Request) anyerror!void {
    return call("tpLeadAbortVerify", .{ m, r });
}
pub fn tpLeadBeginGroupVerify(m: *const ModelOpaque, r: *Request, ids: []const u32) anyerror!void {
    return call("tpLeadBeginGroupVerify", .{ m, r, ids });
}
pub fn tpLeadForwardPrefillGroups(m: *const ModelOpaque, groups: []const Group, goals: []const usize, resets: []const bool, ids: []const u32) anyerror!void {
    return call("tpLeadForwardPrefillGroups", .{ m, groups, goals, resets, ids });
}
pub fn tpOnSnapLean(snap: tp_contract.EpochedSnapId) void {
    if (@import("build_options").host_tier) return;
    return call("tpOnSnapLean", .{snap});
}
pub fn tpReqIdOf(m: *const ModelOpaque, r: *const Request) u64 {
    return call("tpReqIdOf", .{ m, r });
}
pub fn tpLeadSnapTakeWithPeerGdp(m: *const ModelOpaque, r: *Request, pos: usize, want_kv: bool, want_peer_gdp: bool) anyerror!SnapTakeResult {
    return call("tpLeadSnapTakeWithPeerGdp", .{ m, r, pos, want_kv, want_peer_gdp });
}
pub fn tpSnapHooks() *const trunk.SSMCheckpoint.TpSnapHooks {
    return call("tpSnapHooks", .{});
}
pub fn tpCanRestoreSnap(cp_snap: tp_contract.EpochedSnapId, rows_snap: tp_contract.EpochedSnapId) bool {
    if (@import("build_options").host_tier) return false;
    return call("tpCanRestoreSnap", .{ cp_snap, rows_snap });
}
pub fn tpLeadSnapRestore(r: *Request, cp_snap: tp_contract.EpochedSnapId, rows_snap: tp_contract.EpochedSnapId) anyerror!void {
    return call("tpLeadSnapRestore", .{ r, cp_snap, rows_snap });
}
pub fn tpResetSnaps() void {
    if (@import("build_options").host_tier) return;
    call("tpResetSnaps", .{});
}
pub fn tpLeadDiskRestore(r: *Request, pos: usize, peer_gdp: []u8) anyerror!void {
    return call("tpLeadDiskRestore", .{ r, pos, peer_gdp });
}

// ── Calib / KLD helpers (called by `mistral5_kld_capture.zig` in `mistral5.o`) ──
pub fn calibRunLoaded(
    a: std.mem.Allocator,
    io: std.Io,
    m: *ModelOpaque,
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
    return call("calibRunLoaded", .{ a, io, m, dir, path, model_dir, key, inputs, chunk, batch, pause_file, head, out });
}

pub fn calibBackfillTokens(a: std.mem.Allocator, io: std.Io, model_dir: []const u8, prompts_path: []const u8, calib: std.Io.Dir) anyerror!void {
    return call("calibBackfillTokens", .{ a, io, model_dir, prompts_path, calib });
}
