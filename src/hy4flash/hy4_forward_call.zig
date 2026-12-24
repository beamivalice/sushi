//! Type-only C-ABI client for `hy4flash_forward.o` (`src/hy4flash/forward_unit.zig`).
//!
//! Deliberately imports ONLY `hy4_forward_types.zig` and leaf modules — NEVER any of the
//! lower compute/kernel files (`hy4_forward`, `hy4_stq`, `hy4_latent`, `hy4_hc`,
//! `hy4_absorb`, `hy4_attn`, `hy4_chain`, `hy4_front`, `hy4_index`, `hy4_row`, `hy4_rope`,
//! `hy4_norm`, `hy4_route`, `hy4_engram_gate`).
//!
//! Every signature in `Sigs` and `HostPolicySigs` is comptime-checked against
//! `forward_exports.fns` and `forward_host_policy_exports.fns` via `unit_call.verifySigs`.
const std = @import("std");
const api = @import("../tensor/api.zig");
const Ops = @import("../tensor_ops.zig").Ops;
const kv_quant = @import("../kv_quant.zig");
const model_weights = @import("../model_weights.zig");
const engram_mod = @import("../engram_types.zig");
const hy4_config = @import("hy4_config.zig");
const trellis = @import("sushi_trellis");
const unit_call = @import("../unit_call.zig");
const types = @import("hy4_forward_types.zig");

const Arr = api.Arr;
const max_layers = hy4_config.max_layers;

/// Pure-CPU policy queries exported by `hy4flash_forward.o` and `arch/registry.zig`.
pub const HostPolicySigs = struct {
    pub const joinedRowsMax = fn () c_int;
    pub const verifyRowsMax = fn () c_int;
    pub const groupRows = fn (usize, usize, usize) usize;
    pub const visionEncodeHeldBytes = fn (hy4_config.Vision, u64, u64, u64) anyerror!u64;
};

/// Hidden C-ABI surface exported by `hy4flash_forward.o` for `hy4flash.o`.
pub const Sigs = struct {
    // Geometry & KV summary helpers
    pub const dflyQueryWidth = fn () u32;
    pub const dflyVerifyWidth = fn () u32;
    pub const kvBytesPerSparseToken = fn (kv_quant.KVQuantConfig) u64;

    // hy4_forward mutable policy readers
    pub const fwdBackMixOn = fn () bool;
    pub const fwdCoreKernelOn = fn () bool;
    pub const fwdWidenBlockBytes = fn () u64;

    // hy4_forward
    pub const fwdAbsorbQueryRows = fn (*Ops, Arr, types.Attn, types.AttnGeometry) anyerror!Arr;
    pub const fwdAbsorbServes = fn (api.Stream, Arr, types.AttnGeometry, c_int) bool;
    pub const fwdAbsorbValueGatedRows = fn (*Ops, Arr, Arr, types.Attn, types.AttnGeometry) anyerror!Arr;
    pub const fwdAdditive = fn (*Ops, Arr) anyerror!Arr;
    pub const fwdAttend = fn (*Ops, Arr, Arr, Arr, Arr, types.Attn, types.AttnGeometry, Arr, ?types.At) anyerror!Arr;
    pub const fwdAttendCoreGated = fn (*Ops, types.SpanIn, Arr, types.CoreKeys, types.Attn, types.AttnGeometry, ?types.At) anyerror!Arr;
    pub const fwdAttendDirectGated = fn (*Ops, types.SpanIn, Arr, types.DirectKeys, ?Arr, types.Attn, types.AttnGeometry, ?types.At) anyerror!Arr;
    pub const fwdAttendDrafter = fn (*Ops, types.SpanIn, Arr, Arr, Arr, types.Attn, types.AttnGeometry, Arr) anyerror!Arr;
    pub const fwdAttendGated = fn (*Ops, types.SpanIn, Arr, Arr, Arr, types.Attn, types.AttnGeometry, Arr, ?types.At) anyerror!Arr;
    pub const fwdAttendGatedCausal = fn (*Ops, types.SpanIn, Arr, Arr, Arr, types.Attn, types.AttnGeometry, c_int, c_int, ?types.At) anyerror!Arr;
    pub const fwdAttendGatedFull = fn (*Ops, types.SpanIn, Arr, Arr, Arr, types.Attn, types.AttnGeometry, c_int, ?types.At) anyerror!Arr;
    pub const fwdAttendGatedRing = fn (*Ops, types.SpanIn, Arr, Arr, Arr, types.Attn, types.AttnGeometry, c_int, c_int, c_int, ?types.At) anyerror!Arr;
    pub const fwdAttendJoinedGated = fn (std.mem.Allocator, *Ops, []Arr, []const Arr, []const ?Arr, []const Arr, []const Arr, []const Arr, types.Attn, types.AttnGeometry) anyerror!void;
    pub const fwdAttendJoinedLatent = fn (std.mem.Allocator, *Ops, Arr, Arr, []const Arr, []const Arr, types.Attn, types.AttnGeometry) anyerror!Arr;
    pub const fwdAttendJoinedLatentStacked = fn (*Ops, Arr, Arr, Arr, Arr, types.Attn, types.AttnGeometry) anyerror!Arr;
    pub const fwdAttendRowsGated = fn (*Ops, types.SpanIn, Arr, Arr, Arr, Arr, types.Attn, types.AttnGeometry, ?types.At) anyerror!Arr;
    pub const fwdAttendStraddleGated = fn (*Ops, types.SpanIn, Arr, c_int, Arr, Arr, c_int, Arr, Arr, Arr, types.Attn, types.AttnGeometry, ?types.At) anyerror!Arr;
    pub const fwdCacheBiased = fn (*Ops, types.Router, ?Arr) anyerror!types.Router;
    pub const fwdCausalLatent = fn (*Ops, Arr, Arr, Arr, Arr, types.Attn, types.AttnGeometry, types.MaskSpec) anyerror!Arr;
    pub const fwdCausalMask = fn (*Ops, c_int, c_int, c_int, c_int) anyerror!Arr;
    pub const fwdCoreAbsorbServes = fn (api.Stream, Arr, types.AttnGeometry, c_int) bool;
    pub const fwdCoreServes = fn (api.Stream, types.Attn, types.AttnGeometry, c_int) bool;
    pub const fwdDirectAttnFits = fn (api.Stream, types.Attn, types.AttnGeometry, c_int, c_int, bool, u8, u32) bool;
    pub const fwdEngramAdd = fn (*Ops, Arr, Arr, Arr, types.Engram, ?types.At) anyerror!Arr;
    pub const fwdExpand = fn (*Ops, Arr, Arr, Arr) anyerror!Arr;
    pub const fwdExpandNormMixNorm = fn (*Ops, Arr, Arr, Arr, Arr, f32, types.Mix, c_int, f32, f32, f32, Arr) anyerror!types.Expanded;
    pub const fwdExpandWhole = fn (*Ops, Arr, Arr, Arr, types.OLeft, types.Attn, f32, types.Mix, c_int, f32, f32, f32, Arr) anyerror!types.Expanded;
    pub const fwdExpertLatent = fn (*Ops, Arr, types.Lin, ?types.At) anyerror!Arr;
    pub const fwdHead = fn (*Ops, Arr, types.Mix, c_int, f32, f32) anyerror!Arr;
    pub const fwdHeadNorm = fn (*Ops, Arr, types.Mix, c_int, f32, f32, Arr) anyerror!Arr;
    pub const fwdHostPicks = fn (std.mem.Allocator, *Ops, Arr, ?u32) anyerror![]u32;
    pub const fwdHostPicksAsyncInto = fn (std.mem.Allocator, *std.ArrayList(u32), *Ops, Arr, ?u32) anyerror![]u32;
    pub const fwdHostPicksInto = fn (std.mem.Allocator, *std.ArrayList(u32), *Ops, Arr, ?u32) anyerror![]u32;
    pub const fwdIndexPrepare = fn (*Ops, Arr, Arr, Arr, types.Indexer, types.IndexerGeometry, c_int, c_int, c_int) anyerror!?types.IndexIn;
    pub const fwdIsVerifyBlock = fn (c_int) bool;
    pub const fwdLandRows = fn (*Ops, *Arr, Arr, []const u32) anyerror!void;
    pub const fwdLandRowsAsync = fn (*Ops, *Arr, Arr, []const u32) anyerror!void;
    pub const fwdLinear = fn (*Ops, Arr, types.Lin) anyerror!Arr;
    pub const fwdLinearF32 = fn (*Ops, Arr, Arr) anyerror!Arr;
    pub const fwdLinearInputDtype = fn (types.Lin) api.Dtype;
    pub const fwdLinearSpans = fn (*Ops, Arr, types.Lin, c_int) anyerror!Arr;
    pub const fwdLinearStored = fn (*Ops, Arr, types.Lin) anyerror!Arr;
    pub const fwdMixNorm = fn (*Ops, Arr, types.Mix, c_int, f32, f32, f32, Arr) anyerror!types.Mixed;
    pub const fwdMoe = fn (std.mem.Allocator, *Ops, Arr, types.Moe, types.MoeGeometry, ?types.At) anyerror!types.MoeOut;
    pub const fwdMoeFinish = fn (*Ops, Arr, types.Moe, types.MoeGeometry, Arr, ?types.At) anyerror!Arr;
    pub const fwdMoeFinishBack = fn (*Ops, Arr, types.Moe, types.MoeGeometry, Arr, ?types.At, ?types.Back) anyerror!types.Fin;
    pub const fwdMoeFinishWithShared = fn (*Ops, Arr, types.Moe, types.MoeGeometry, Arr, Arr, ?types.At) anyerror!Arr;
    pub const fwdMoeShared = fn (*Ops, Arr, types.Moe, ?types.At) anyerror!Arr;
    pub const fwdNorm = fn (*Ops, Arr, Arr, f32) anyerror!Arr;
    pub const fwdOPartsReady = fn (*Ops, Arr, types.Mix, types.Attn) bool;
    pub const fwdOutput = fn (*Ops, Arr, types.Attn, types.AttnGeometry, ?c_int) anyerror!Arr;
    pub const fwdOutputWhole = fn (*Ops, Arr, types.Attn, types.AttnGeometry, ?*types.OLeft) anyerror!Arr;
    pub const fwdPlaceExperts = fn (std.mem.Allocator, api.Stream, *Arr, Arr, Arr, ?[]const u32, []const u32, types.MoeGeometry, Arr, Arr, ?types.ExpertTap) anyerror!void;
    pub const fwdPlacedZeros = fn (api.Stream, c_int, c_int, c_int) anyerror!Arr;
    pub const fwdPool = fn (*Ops, Arr, types.Indexer, types.IndexerGeometry) anyerror!Arr;
    pub const fwdProject = fn (*Ops, Arr, types.Attn, types.AttnGeometry, c_int) anyerror!types.Projected;
    pub const fwdProjectAsQInto = fn (*Ops, Arr, types.Attn, types.AttnGeometry, c_int, api.Dtype, api.Dtype, ?types.FrontInto) anyerror!types.Projected;
    pub const fwdProjectRowsJoined = fn (*Ops, Arr, types.Attn, types.AttnGeometry, []const c_int, api.Dtype, api.Dtype) anyerror!types.ProjectedJoined;
    pub const fwdProjectRowsJoinedFull = fn (*Ops, Arr, types.Attn, types.AttnGeometry, []const c_int, api.Dtype, api.Dtype) anyerror!types.ProjectedJoined;
    pub const fwdRecalledAt = fn (*Ops, Arr, Arr, Arr, types.Indexer, types.IndexerGeometry, c_int, c_int) anyerror!types.Recalled;
    pub const fwdRecalledFromProjected = fn (*Ops, Arr, Arr, Arr, types.IndexerGeometry, c_int, c_int) anyerror!types.Recalled;
    pub const fwdRecalledPrepared = fn (*Ops, types.IndexIn, c_int, c_int, c_int, types.IndexerGeometry, c_int, c_int) anyerror!types.Recalled;
    pub const fwdRoute = fn (*Ops, Arr, types.Router, c_int, f32) anyerror!types.Routed;
    pub const fwdRouteMapped = fn (*Ops, Arr, types.Router, c_int, f32, ?Arr) anyerror!types.MappedRoute;
    pub const fwdRoutedBatched = fn (std.mem.Allocator, api.Stream, []const Arr, []const Arr, []const u32, []const u32, types.MoeGeometry, Arr, Arr, ?types.At, []Arr) anyerror!void;
    pub const fwdRoutedExperts = fn (std.mem.Allocator, api.Stream, Arr, Arr, ?[]const u32, []const u32, types.MoeGeometry, Arr, Arr, ?types.ExpertTap) anyerror!Arr;
    pub const fwdRowsLatent = fn (*Ops, Arr, Arr, Arr, Arr, Arr, types.Attn, types.AttnGeometry) anyerror!Arr;
    pub const fwdSelectedWidth = fn (Arr) c_int;
    pub const fwdSelectionSplits = fn (types.IndexerGeometry, c_int, c_int) bool;
    pub const fwdSumPlaced = fn (api.Stream, Arr, c_int, c_int) anyerror!Arr;
    pub const fwdSwiglu = fn (*Ops, Arr, types.Swiglu, ?types.At) anyerror!Arr;
    pub const fwdSwigluNormed = fn (*Ops, Arr, types.Swiglu, Arr, f32, ?types.At) anyerror!Arr;
    pub const fwdTokenKeys = fn (*Ops, Arr, types.Indexer, types.IndexerGeometry) anyerror!Arr;

    // hy4_stq
    pub const stqApplyPreparedStored = fn (*Ops, Arr, types.Bank) anyerror!Arr;
    pub const stqApplyWith = fn (*Ops, Arr, types.Bank, bool) anyerror!Arr;
    pub const stqLoad = fn (*const model_weights.Weights, []const u8, ?trellis.format.Decode, *std.ArrayList(Arr), std.mem.Allocator, api.Stream) anyerror!?types.Bank;
    pub const stqLoadExperts = fn (*model_weights.Weights, usize, api.Stream, std.mem.Allocator) anyerror!?trellis.Ragged;
    pub const stqMakeIdentityBf16 = fn (std.mem.Allocator, api.Stream, usize) anyerror!Arr;
    pub const stqReadQuant = fn (std.Io, std.mem.Allocator, []const u8) anyerror!types.Quant;
    pub const stqRouted = fn (api.Stream, trellis.format.Decode, f32, *const trellis.Ragged, Arr, Arr, Arr) anyerror!Arr;
    pub const stqRoutedAsWith = fn (api.Stream, trellis.format.Decode, f32, *const trellis.Ragged, Arr, Arr, Arr, api.Dtype, bool) anyerror!Arr;

    // hy4_latent
    pub const latentAppend = fn (api.Stream, Arr, Arr, []const Arr, c_int, c_int) anyerror!void;
    pub const latentAppendApplies = fn (api.Stream, Arr, Arr, u32, u8, c_int) bool;
    pub const latentAppendFits = fn (api.Stream, c_int, c_int, c_int, u32, u8, c_int) bool;
    pub const latentCopyRing = fn (api.Stream, [3]Arr, [3]Arr, c_int, c_int, c_int, c_int, c_int) anyerror!void;
    pub const latentCopyRingApplies = fn (api.Stream, Arr, Arr, Arr, c_int) bool;
    pub const latentGather = fn (api.Stream, Arr, Arr, Arr, u32) anyerror!Arr;
    pub const latentPackSymI8 = fn (api.Stream, Arr, u32) anyerror!types.LatentPacked;
    pub const latentRange = fn (api.Stream, Arr, Arr, u32) anyerror!Arr;
    pub const latentRangeBf16 = fn (api.Stream, Arr, Arr, u32) anyerror!Arr;
    pub const latentRingWindows = fn (api.Stream, Arr, Arr, Arr, Arr, Arr, c_int, c_int, c_int, u32) anyerror!types.RingWindowsOut;
    pub const latentRingWindowsFits = fn (api.Stream, c_int, c_int, u32, u8) bool;

    // hy4_hc
    pub const hcWideOn = fn () bool;
    pub const hcBeginCensus = fn () void;
    pub const hcStopCensus = fn () void;
    pub const hcProbeAndEndCensus = fn (api.Stream) anyerror!void;
    pub const hcAbortCensus = fn () void;
    pub const hcDecodeGrantsFor = fn ([]const u8, c_int, c_int) anyerror!bool;
    pub const hcEncodeGrants = fn (std.mem.Allocator, c_int, c_int) anyerror![]u8;
    pub const hcProbeForms = fn (api.Stream, c_int) anyerror!void;
    pub const hcProbeIdentity = fn (api.Stream, usize, usize) anyerror!void;

    // hy4_absorb
    pub const absorbApplies = fn (api.Stream, Arr, types.AbsorbGeometry, c_int) bool;
    pub const absorbValueOut = fn (api.Stream, Arr, Arr, types.AbsorbGeometry) anyerror!Arr;
    pub const absorbValueOutWideSgGated = fn (api.Stream, Arr, Arr, types.AbsorbGeometry, Arr) anyerror!Arr;
    pub const absorbValueOutWideSgGatedInto = fn (api.Stream, Arr, Arr, types.AbsorbGeometry, Arr, Arr, c_int) anyerror!void;
    pub const absorbValueOutWideSgPreparedInto = fn (api.Stream, Arr, Arr, types.AbsorbGeometry, Arr, Arr, Arr, c_int) anyerror!void;
    pub const absorbWideSgGatedApplies = fn (api.Stream, Arr, Arr, types.AbsorbGeometry, Arr, ?Arr) bool;
    pub const absorbWideSgPreparedIntoApplies = fn (api.Stream, Arr, Arr, types.AbsorbGeometry, Arr, Arr, Arr) bool;

    // hy4_chain
    pub const chainBlockMask = fn (api.Stream, c_int, c_int, ?Arr) anyerror!Arr;
    pub const chainGatedInto = fn (api.Stream, Arr, Arr, Arr, c_int) anyerror!void;
    pub const chainGatedIntoApplies = fn (api.Stream, Arr, Arr, Arr) bool;
    pub const chainGatedPreparedInto = fn (api.Stream, Arr, Arr, Arr, Arr, c_int) anyerror!void;
    pub const chainGatedPreparedIntoApplies = fn (api.Stream, Arr, Arr, Arr, Arr) bool;
    pub const chainSteelDirectKeysValid = fn (api.Stream, types.DirectKeys, c_int, c_int, c_int) bool;
    pub const chainSteelScoresGroupsFits = fn (c_int, c_int, c_int, c_int) bool;
    pub const chainSteelValuesGroupsFits = fn (c_int, c_int, c_int) bool;

    // hy4_index
    pub const indexPickTg = fn () ?usize;
    pub const indexProbeTopk = fn (api.Stream) anyerror!void;
    pub const indexWideScoresNax = fn (api.Stream, Arr, Arr, Arr, f32, i32, usize) anyerror!Arr;
    pub const indexWideScoresNaxApply = fn (api.Stream, Arr, Arr, Arr) bool;

    // hy4_row
    pub const rowAppliesStored = fn (api.Stream, Arr, Arr) bool;

    // hy4_vision
    pub const visionTowerInit = fn (std.mem.Allocator, hy4_config.Vision, *const model_weights.Weights) anyerror!types.VisionTower;
    pub const visionTowerForward = fn (*const types.VisionTower, *Ops, Arr, u32, u32, ?*types.VisionStages) anyerror!Arr;
    pub const visionTowerEncodeHost = fn (*const types.VisionTower, *Ops, []const u8, u32, u32) anyerror!Arr;
    pub const visionTowerCodecTag = fn (*const types.VisionTower) []const u8;
    pub const visionTowerWarmEngine = fn (*const types.VisionTower) anyerror!void;

    // hy4_weights
    pub const weightsGetByName = fn (*const model_weights.Weights, []const u8) anyerror!Arr;
    pub const weightsFreeDecodeEye = fn (*?Arr, *usize) void;
    pub const weightsBankOf = fn (types.LoadCtx, *const model_weights.Weights, []const u8) anyerror!?types.Bank;
    pub const weightsGatherOf = fn (types.LoadCtx, *model_weights.Weights, []const u8) anyerror!?types.EmbedGather;
    pub const weightsLinByName = fn (types.LoadCtx, *const model_weights.Weights, []const u8) anyerror!types.Lin;
    pub const weightsDenseOfByName = fn (types.LoadCtx, *model_weights.Weights, []const u8) anyerror!Arr;
    pub const weightsFreeStq = fn (std.mem.Allocator, bool, types.Quant, *?types.EmbedGather, *[max_layers]?trellis.Ragged, *std.ArrayList(Arr)) void;
    pub const weightsResolveLayer = fn (types.LoadCtx, *model_weights.Weights, usize) anyerror!types.Layer;
    pub const weightsInitEngram = fn (types.EngramCtx, *const model_weights.Weights, ?[]const u8) anyerror!void;
    pub const weightsFreeEngram = fn (std.mem.Allocator, *?*engram_mod.ReadPool, *[]u32, *[]types.EngramW) void;
    pub const weightsInitPrefetchBias = fn (std.mem.Allocator, api.Stream, hy4_config.Config, *const [max_layers]types.Layer, *[max_layers]?[]f32) anyerror!void;
    pub const weightsFreePrefetchBias = fn (std.mem.Allocator, *[max_layers]?[]f32) void;

    // hy4_moe
    pub const moeDropLastMoeAcc = fn (*?Arr) void;
    pub const moeFfnOne = fn (types.MoeCtx, usize, Arr) anyerror!Arr;
    pub const moeFfnFor = fn (types.MoeCtx, usize, Arr, ?types.Back) anyerror!types.Fin;
    pub const moeFfnBatched = fn (?*const types.Pinned, *const [max_layers]types.Layer, *const [max_layers]?trellis.Ragged, types.Quant, api.Stream, usize) bool;
    pub const moeFfnBatch = fn (types.MoeCtx, usize, []const Arr, []Arr) anyerror!void;
};

pub inline fn call(comptime name: []const u8, args: std.meta.ArgsTuple(@field(Sigs, name))) @typeInfo(@field(Sigs, name)).@"fn".return_type.? {
    return unit_call.callTyped("sushi_hy4flash_forward_" ++ name, @field(Sigs, name), args);
}

pub inline fn callPolicy(comptime name: []const u8, args: std.meta.ArgsTuple(@field(HostPolicySigs, name))) @typeInfo(@field(HostPolicySigs, name)).@"fn".return_type.? {
    return unit_call.callTyped("sushi_hy4flash_policy_" ++ name, @field(HostPolicySigs, name), args);
}

// ── Drop-in client namespaces mirroring the lower forward/kernel modules ──

pub const fwd = struct {
    pub const Lin = types.Lin;
    pub const Mix = types.Mix;
    pub const Mixed = types.Mixed;
    pub const Expanded = types.Expanded;
    pub const TapKind = types.TapKind;
    pub const Tap = types.Tap;
    pub const At = types.At;
    pub const Swiglu = types.Swiglu;
    pub const Router = types.Router;
    pub const Routed = types.Routed;
    pub const MappedRoute = types.MappedRoute;
    pub const Moe = types.Moe;
    pub const MoeGeometry = types.MoeGeometry;
    pub const MoeOut = types.MoeOut;
    pub const NextMix = types.NextMix;
    pub const Back = types.Back;
    pub const Fin = types.Fin;
    pub const ExpertTap = types.ExpertTap;
    pub const Attn = types.Attn;
    pub const AttnGeometry = types.AttnGeometry;
    pub const AttnOut = types.AttnOut;
    pub const Projected = types.Projected;
    pub const ProjectedJoined = types.ProjectedJoined;
    pub const GatedDst = types.GatedDst;
    pub const IndexIn = types.IndexIn;
    pub const SpanIn = types.SpanIn;
    pub const OLeft = types.OLeft;
    pub const MaskSpec = types.MaskSpec;
    pub const CoreKeys = types.CoreKeys;
    pub const CoreRange = types.CoreRange;
    pub const CorePicks = types.CorePicks;
    pub const Indexer = types.Indexer;
    pub const IndexerGeometry = types.IndexerGeometry;
    pub const Recall = types.Recall;
    pub const Recalled = types.Recalled;
    pub const Engram = types.Engram;

    pub const verify_rows_max: c_int = types.verify_rows_max;
    pub const batched_block: usize = types.batched_block;
    pub const default_widen_block_bytes: u64 = types.default_widen_block_bytes;

    pub fn backMixOn() bool {
        return call("fwdBackMixOn", .{});
    }
    pub fn coreKernelOn() bool {
        return call("fwdCoreKernelOn", .{});
    }
    pub fn widenBlockBytes() u64 {
        return call("fwdWidenBlockBytes", .{});
    }
    pub fn joinedRowsMax() c_int {
        return callPolicy("joinedRowsMax", .{});
    }
    pub fn groupRows(drafts: usize, cap: usize, slots: usize) usize {
        return callPolicy("groupRows", .{ drafts, cap, slots });
    }
    pub fn absorbQueryRows(o: *Ops, q_raw: Arr, w: Attn, g: AttnGeometry) anyerror!Arr {
        return call("fwdAbsorbQueryRows", .{ o, q_raw, w, g });
    }
    pub fn absorbServes(s: api.Stream, kv_b: Arr, g: AttnGeometry, rows: c_int) bool {
        return call("fwdAbsorbServes", .{ s, kv_b, g, rows });
    }
    pub fn absorbValueGatedRows(o: *Ops, u_rows: Arr, gate_rows: Arr, w: Attn, g: AttnGeometry) anyerror!Arr {
        return call("fwdAbsorbValueGatedRows", .{ o, u_rows, gate_rows, w, g });
    }
    pub fn additive(o: *Ops, keep: Arr) anyerror!Arr {
        return call("fwdAdditive", .{ o, keep });
    }
    pub fn attend(o: *Ops, x: Arr, q: Arr, c: Arr, k_pe: Arr, w: Attn, g: AttnGeometry, mask: Arr, at: ?At) anyerror!Arr {
        return call("fwdAttend", .{ o, x, q, c, k_pe, w, g, mask, at });
    }
    pub fn attendCoreGated(o: *Ops, in: SpanIn, q: Arr, core: CoreKeys, w: Attn, g: AttnGeometry, at: ?At) anyerror!Arr {
        return call("fwdAttendCoreGated", .{ o, in, q, core, w, g, at });
    }
    pub fn attendDirectGated(o: *Ops, in: SpanIn, q: Arr, keys: types.DirectKeys, keep_mask: ?Arr, w: Attn, g: AttnGeometry, at: ?At) anyerror!Arr {
        return call("fwdAttendDirectGated", .{ o, in, q, keys, keep_mask, w, g, at });
    }
    pub fn attendDrafter(o: *Ops, in: SpanIn, q: Arr, c: Arr, k_pe: Arr, w: Attn, g: AttnGeometry, mask: Arr) anyerror!Arr {
        return call("fwdAttendDrafter", .{ o, in, q, c, k_pe, w, g, mask });
    }
    pub fn attendGated(o: *Ops, in: SpanIn, q: Arr, c: Arr, k_pe: Arr, w: Attn, g: AttnGeometry, mask: Arr, at: ?At) anyerror!Arr {
        return call("fwdAttendGated", .{ o, in, q, c, k_pe, w, g, mask, at });
    }
    pub fn attendGatedCausal(o: *Ops, in: SpanIn, q: Arr, c: Arr, k_pe: Arr, w: Attn, g: AttnGeometry, p0: c_int, window: c_int, at: ?At) anyerror!Arr {
        return call("fwdAttendGatedCausal", .{ o, in, q, c, k_pe, w, g, p0, window, at });
    }
    pub fn attendGatedFull(o: *Ops, in: SpanIn, q: Arr, c: Arr, k_pe: Arr, w: Attn, g: AttnGeometry, p0: c_int, at: ?At) anyerror!Arr {
        return call("fwdAttendGatedFull", .{ o, in, q, c, k_pe, w, g, p0, at });
    }
    pub fn attendGatedRing(o: *Ops, in: SpanIn, q: Arr, c: Arr, k_pe: Arr, w: Attn, g: AttnGeometry, p0: c_int, window: c_int, ring_p0: c_int, at: ?At) anyerror!Arr {
        return call("fwdAttendGatedRing", .{ o, in, q, c, k_pe, w, g, p0, window, ring_p0, at });
    }
    pub fn attendJoinedGated(gpa: std.mem.Allocator, o: *Ops, out: []Arr, qs: []const Arr, q_raws: []const ?Arr, gates: []const Arr, cs: []const Arr, pes: []const Arr, w: Attn, g: AttnGeometry) anyerror!void {
        return call("fwdAttendJoinedGated", .{ gpa, o, out, qs, q_raws, gates, cs, pes, w, g });
    }
    pub fn attendJoinedLatent(gpa: std.mem.Allocator, o: *Ops, q_lat_rows: Arr, q_pe_rows: Arr, cs: []const Arr, pes: []const Arr, w: Attn, g: AttnGeometry) anyerror!Arr {
        return call("fwdAttendJoinedLatent", .{ gpa, o, q_lat_rows, q_pe_rows, cs, pes, w, g });
    }
    pub fn attendJoinedLatentStacked(o: *Ops, q_lat_rows: Arr, q_pe_rows: Arr, c_l: Arr, pe_l: Arr, w: Attn, g: AttnGeometry) anyerror!Arr {
        return call("fwdAttendJoinedLatentStacked", .{ o, q_lat_rows, q_pe_rows, c_l, pe_l, w, g });
    }
    pub fn attendRowsGated(o: *Ops, in: SpanIn, q: Arr, c_g_flat: Arr, pe_g_flat: Arr, keep: Arr, w: Attn, g: AttnGeometry, at: ?At) anyerror!Arr {
        return call("fwdAttendRowsGated", .{ o, in, q, c_g_flat, pe_g_flat, keep, w, g, at });
    }
    pub fn attendStraddleGated(o: *Ops, in: SpanIn, q: Arr, cut: c_int, c: Arr, k_pe: Arr, p0: c_int, c_g_flat: Arr, pe_g_flat: Arr, keep: Arr, w: Attn, g: AttnGeometry, at: ?At) anyerror!Arr {
        return call("fwdAttendStraddleGated", .{ o, in, q, cut, c, k_pe, p0, c_g_flat, pe_g_flat, keep, w, g, at });
    }
    pub fn cacheBiased(o: *Ops, w: Router, pen: ?Arr) anyerror!Router {
        return call("fwdCacheBiased", .{ o, w, pen });
    }
    pub fn causalLatent(o: *Ops, q_lat: Arr, q_pe: Arr, c: Arr, k_pe: Arr, w: Attn, g: AttnGeometry, mask_spec: MaskSpec) anyerror!Arr {
        return call("fwdCausalLatent", .{ o, q_lat, q_pe, c, k_pe, w, g, mask_spec });
    }
    pub fn causalMask(o: *Ops, t: c_int, n: c_int, p0: c_int, window: c_int) anyerror!Arr {
        return call("fwdCausalMask", .{ o, t, n, p0, window });
    }
    pub fn coreAbsorbServes(s: api.Stream, kv_b: Arr, g: AttnGeometry, rows: c_int) bool {
        return call("fwdCoreAbsorbServes", .{ s, kv_b, g, rows });
    }
    pub fn coreServes(s: api.Stream, w: Attn, g: AttnGeometry, rows: c_int) bool {
        return call("fwdCoreServes", .{ s, w, g, rows });
    }
    pub fn directAttnFits(s: api.Stream, w: Attn, g: AttnGeometry, n: c_int, rows: c_int, kv_off: bool, kv_bits: u8, kv_group_size: u32) bool {
        return call("fwdDirectAttnFits", .{ s, w, g, n, rows, kv_off, kv_bits, kv_group_size });
    }
    pub fn engramAdd(o: *Ops, h: Arr, rows: Arr, live: Arr, w: Engram, at: ?At) anyerror!Arr {
        return call("fwdEngramAdd", .{ o, h, rows, live, w, at });
    }
    pub fn expand(o: *Ops, h: Arr, post: Arr, y: Arr) anyerror!Arr {
        return call("fwdExpand", .{ o, h, post, y });
    }
    pub fn expandNormMixNorm(o: *Ops, h: Arr, post: Arr, y: Arr, y_norm_w: Arr, y_eps: f32, w: Mix, n: c_int, magnitude: f32, eps: f32, norm_eps: f32, norm_w: Arr) anyerror!Expanded {
        return call("fwdExpandNormMixNorm", .{ o, h, post, y, y_norm_w, y_eps, w, n, magnitude, eps, norm_eps, norm_w });
    }
    pub fn expandWhole(o: *Ops, h: Arr, post: Arr, y: Arr, o_left: OLeft, attn_w: Attn, o_eps: f32, w: Mix, hc_n: c_int, magnitude: f32, eps: f32, norm_eps: f32, norm_w: Arr) anyerror!Expanded {
        return call("fwdExpandWhole", .{ o, h, post, y, o_left, attn_w, o_eps, w, hc_n, magnitude, eps, norm_eps, norm_w });
    }
    pub fn expertLatent(o: *Ops, x: Arr, w: Lin, at: ?At) anyerror!Arr {
        return call("fwdExpertLatent", .{ o, x, w, at });
    }
    pub fn head(o: *Ops, h: Arr, w: Mix, n: c_int, eps: f32, norm_eps: f32) anyerror!Arr {
        return call("fwdHead", .{ o, h, w, n, eps, norm_eps });
    }
    pub fn headNorm(o: *Ops, h: Arr, w: Mix, n: c_int, eps: f32, norm_eps: f32, norm_w: Arr) anyerror!Arr {
        return call("fwdHeadNorm", .{ o, h, w, n, eps, norm_eps, norm_w });
    }
    pub fn hostPicks(gpa: std.mem.Allocator, o: *Ops, picks: Arr, result: ?u32) anyerror![]u32 {
        return call("fwdHostPicks", .{ gpa, o, picks, result });
    }
    pub fn hostPicksAsyncInto(gpa: std.mem.Allocator, out: *std.ArrayList(u32), o: *Ops, picks: Arr, result: ?u32) anyerror![]u32 {
        return call("fwdHostPicksAsyncInto", .{ gpa, out, o, picks, result });
    }
    pub fn hostPicksInto(gpa: std.mem.Allocator, out: *std.ArrayList(u32), o: *Ops, picks: Arr, result: ?u32) anyerror![]u32 {
        return call("fwdHostPicksInto", .{ gpa, out, o, picks, result });
    }
    pub fn indexPrepare(o: *Ops, x: Arr, q_resid: Arr, pooled: Arr, w: Indexer, g: IndexerGeometry, p0: c_int, r0: c_int, span: c_int) anyerror!?IndexIn {
        return call("fwdIndexPrepare", .{ o, x, q_resid, pooled, w, g, p0, r0, span });
    }
    pub fn isVerifyBlock(rows: c_int) bool {
        return call("fwdIsVerifyBlock", .{rows});
    }
    pub fn landRows(o: *Ops, sum: *Arr, value: Arr, ids: []const u32) anyerror!void {
        return call("fwdLandRows", .{ o, sum, value, ids });
    }
    pub fn landRowsAsync(o: *Ops, sum: *Arr, value: Arr, ids: []const u32) anyerror!void {
        return call("fwdLandRowsAsync", .{ o, sum, value, ids });
    }
    pub fn linear(o: *Ops, x: Arr, lin: Lin) anyerror!Arr {
        return call("fwdLinear", .{ o, x, lin });
    }
    pub fn linearF32(o: *Ops, x: Arr, w: Arr) anyerror!Arr {
        return call("fwdLinearF32", .{ o, x, w });
    }
    pub fn linearInputDtype(lin: Lin) api.Dtype {
        return call("fwdLinearInputDtype", .{lin});
    }
    pub fn linearSpans(o: *Ops, x: Arr, lin: Lin, span: c_int) anyerror!Arr {
        return call("fwdLinearSpans", .{ o, x, lin, span });
    }
    pub fn linearStored(o: *Ops, x: Arr, lin: Lin) anyerror!Arr {
        return call("fwdLinearStored", .{ o, x, lin });
    }
    pub fn mixNorm(o: *Ops, h: Arr, w: Mix, n: c_int, magnitude: f32, eps: f32, norm_eps: f32, norm_w: Arr) anyerror!Mixed {
        return call("fwdMixNorm", .{ o, h, w, n, magnitude, eps, norm_eps, norm_w });
    }
    pub fn moe(gpa: std.mem.Allocator, o: *Ops, x: Arr, w: Moe, g: MoeGeometry, at: ?At) anyerror!MoeOut {
        return call("fwdMoe", .{ gpa, o, x, w, g, at });
    }
    pub fn moeFinish(o: *Ops, x: Arr, w: Moe, g: MoeGeometry, routed: Arr, at: ?At) anyerror!Arr {
        return call("fwdMoeFinish", .{ o, x, w, g, routed, at });
    }
    pub fn moeFinishBack(o: *Ops, x: Arr, w: Moe, g: MoeGeometry, routed: Arr, at: ?At, back: ?Back) anyerror!Fin {
        return call("fwdMoeFinishBack", .{ o, x, w, g, routed, at, back });
    }
    pub fn moeFinishWithShared(o: *Ops, x: Arr, w: Moe, g: MoeGeometry, routed: Arr, shared: Arr, at: ?At) anyerror!Arr {
        return call("fwdMoeFinishWithShared", .{ o, x, w, g, routed, shared, at });
    }
    pub fn moeShared(o: *Ops, x: Arr, w: Moe, at: ?At) anyerror!Arr {
        return call("fwdMoeShared", .{ o, x, w, at });
    }
    pub fn norm(o: *Ops, x: Arr, w: Arr, eps: f32) anyerror!Arr {
        return call("fwdNorm", .{ o, x, w, eps });
    }
    pub fn oPartsReady(o: *Ops, h: Arr, w: Mix, attn_w: Attn) bool {
        return call("fwdOPartsReady", .{ o, h, w, attn_w });
    }
    pub fn output(o: *Ops, gated: Arr, w: Attn, g: AttnGeometry, span: ?c_int) anyerror!Arr {
        return call("fwdOutput", .{ o, gated, w, g, span });
    }
    pub fn outputWhole(o: *Ops, gated: Arr, w: Attn, g: AttnGeometry, o_left: ?*OLeft) anyerror!Arr {
        return call("fwdOutputWhole", .{ o, gated, w, g, o_left });
    }
    pub fn placeExperts(gpa: std.mem.Allocator, s: api.Stream, placed: *Arr, lat: Arr, wts: Arr, picks: ?[]const u32, rows: []const u32, g: MoeGeometry, gate_up_bank: Arr, down_bank: Arr, tap: ?ExpertTap) anyerror!void {
        return call("fwdPlaceExperts", .{ gpa, s, placed, lat, wts, picks, rows, g, gate_up_bank, down_bank, tap });
    }
    pub fn placedZeros(s: api.Stream, t: c_int, k: c_int, l: c_int) anyerror!Arr {
        return call("fwdPlacedZeros", .{ s, t, k, l });
    }
    pub fn pool(o: *Ops, keys: Arr, w: Indexer, g: IndexerGeometry) anyerror!Arr {
        return call("fwdPool", .{ o, keys, w, g });
    }
    pub fn project(o: *Ops, x: Arr, w: Attn, g: AttnGeometry, pos0: c_int) anyerror!Projected {
        return call("fwdProject", .{ o, x, w, g, pos0 });
    }
    pub fn projectAsQInto(o: *Ops, x: Arr, w: Attn, g: AttnGeometry, pos0: c_int, c_dt: api.Dtype, q_dt: api.Dtype, into: ?types.FrontInto) anyerror!Projected {
        return call("fwdProjectAsQInto", .{ o, x, w, g, pos0, c_dt, q_dt, into });
    }
    pub fn projectRowsJoined(o: *Ops, x: Arr, w: Attn, g: AttnGeometry, positions: []const c_int, c_dt: api.Dtype, q_dt: api.Dtype) anyerror!ProjectedJoined {
        return call("fwdProjectRowsJoined", .{ o, x, w, g, positions, c_dt, q_dt });
    }
    pub fn projectRowsJoinedFull(o: *Ops, x: Arr, w: Attn, g: AttnGeometry, positions: []const c_int, c_dt: api.Dtype, q_dt: api.Dtype) anyerror!ProjectedJoined {
        return call("fwdProjectRowsJoinedFull", .{ o, x, w, g, positions, c_dt, q_dt });
    }
    pub fn recalledAt(o: *Ops, x: Arr, q_resid: Arr, pooled: Arr, w: Indexer, g: IndexerGeometry, p0: c_int, n: c_int) anyerror!Recalled {
        return call("fwdRecalledAt", .{ o, x, q_resid, pooled, w, g, p0, n });
    }
    pub fn recalledFromProjected(o: *Ops, q_rows: Arr, hw: Arr, pooled: Arr, g: IndexerGeometry, p0: c_int, n: c_int) anyerror!Recalled {
        return call("fwdRecalledFromProjected", .{ o, q_rows, hw, pooled, g, p0, n });
    }
    pub fn recalledPrepared(o: *Ops, idx: IndexIn, r0: c_int, r1: c_int, pooled_groups: c_int, g: IndexerGeometry, p0: c_int, n: c_int) anyerror!Recalled {
        return call("fwdRecalledPrepared", .{ o, idx, r0, r1, pooled_groups, g, p0, n });
    }
    pub fn route(o: *Ops, x: Arr, w: Router, k: c_int, scale: f32) anyerror!Routed {
        return call("fwdRoute", .{ o, x, w, k, scale });
    }
    pub fn routeMapped(o: *Ops, x: Arr, w: Router, k: c_int, scale: f32, map: ?Arr) anyerror!MappedRoute {
        return call("fwdRouteMapped", .{ o, x, w, k, scale, map });
    }
    pub fn routedBatched(gpa: std.mem.Allocator, s: api.Stream, lat: []const Arr, wts: []const Arr, bank_rows: []const u32, experts: []const u32, g: MoeGeometry, gate_up_bank: Arr, down_bank: Arr, at: ?At, sums: []Arr) anyerror!void {
        return call("fwdRoutedBatched", .{ gpa, s, lat, wts, bank_rows, experts, g, gate_up_bank, down_bank, at, sums });
    }
    pub fn routedExperts(gpa: std.mem.Allocator, s: api.Stream, lat: Arr, wts: Arr, picks: ?[]const u32, rows: []const u32, g: MoeGeometry, gate_up_bank: Arr, down_bank: Arr, tap: ?ExpertTap) anyerror!Arr {
        return call("fwdRoutedExperts", .{ gpa, s, lat, wts, picks, rows, g, gate_up_bank, down_bank, tap });
    }
    pub fn rowsLatent(o: *Ops, q_lat_h: Arr, q_pe_h: Arr, c_g_flat: Arr, pe_g_flat: Arr, keep: Arr, w: Attn, g: AttnGeometry) anyerror!Arr {
        return call("fwdRowsLatent", .{ o, q_lat_h, q_pe_h, c_g_flat, pe_g_flat, keep, w, g });
    }
    pub fn selectedWidth(rows: Arr) c_int {
        return call("fwdSelectedWidth", .{rows});
    }
    pub fn selectionSplits(g: IndexerGeometry, p0: c_int, t: c_int) bool {
        return call("fwdSelectionSplits", .{ g, p0, t });
    }
    pub fn sumPlaced(s: api.Stream, placed: Arr, t: c_int, k: c_int) anyerror!Arr {
        return call("fwdSumPlaced", .{ s, placed, t, k });
    }
    pub fn swiglu(o: *Ops, x: Arr, w: Swiglu, at: ?At) anyerror!Arr {
        return call("fwdSwiglu", .{ o, x, w, at });
    }
    pub fn swigluNormed(o: *Ops, x: Arr, w: Swiglu, norm_w: Arr, eps: f32, at: ?At) anyerror!Arr {
        return call("fwdSwigluNormed", .{ o, x, w, norm_w, eps, at });
    }
    pub fn tokenKeys(o: *Ops, x: Arr, w: Indexer, g: IndexerGeometry) anyerror!Arr {
        return call("fwdTokenKeys", .{ o, x, w, g });
    }
};

pub const stq = struct {
    pub const Bank = types.Bank;
    pub const EmbedGather = types.EmbedGather;
    pub const Lin = types.Lin;
    pub const Quant = types.Quant;
    pub const decodeDenseWithEye = trellis.stq_bank.decodeDenseWithEye;

    pub fn applyPreparedStored(o: *Ops, prepared: Arr, b: Bank) anyerror!Arr {
        return call("stqApplyPreparedStored", .{ o, prepared, b });
    }
    pub fn applyWith(o: *Ops, x: Arr, b: Bank, lm_head_nax: bool) anyerror!Arr {
        return call("stqApplyWith", .{ o, x, b, lm_head_nax });
    }
    pub fn load(w: *const model_weights.Weights, base: []const u8, dec: ?trellis.format.Decode, owned: *std.ArrayList(Arr), gpa: std.mem.Allocator, s: api.Stream) anyerror!?Bank {
        return call("stqLoad", .{ w, base, dec, owned, gpa, s });
    }
    pub fn loadExperts(w: *model_weights.Weights, l: usize, s: api.Stream, gpa: std.mem.Allocator) anyerror!?trellis.Ragged {
        return call("stqLoadExperts", .{ w, l, s, gpa });
    }
    pub fn makeIdentityBf16(gpa: std.mem.Allocator, s: api.Stream, in: usize) anyerror!Arr {
        return call("stqMakeIdentityBf16", .{ gpa, s, in });
    }
    pub fn readQuant(io: std.Io, gpa: std.mem.Allocator, dir: []const u8) anyerror!Quant {
        return call("stqReadQuant", .{ io, gpa, dir });
    }
    pub fn routed(s: api.Stream, dec: trellis.format.Decode, limit: f32, rb: *const trellis.Ragged, lat: Arr, picks: Arr, wts: Arr) anyerror!Arr {
        return call("stqRouted", .{ s, dec, limit, rb, lat, picks, wts });
    }
    pub fn routedAsWith(s: api.Stream, dec: trellis.format.Decode, limit: f32, rb: *const trellis.Ragged, lat: Arr, picks: Arr, wts: Arr, out_dt: api.Dtype, routed_nax: bool) anyerror!Arr {
        return call("stqRoutedAsWith", .{ s, dec, limit, rb, lat, picks, wts, out_dt, routed_nax });
    }
};

pub const latent = struct {
    pub const Packed = types.LatentPacked;
    pub const RingWindowsOut = types.RingWindowsOut;
    pub const group_size: u32 = types.group_size;
    pub const append_rows_max: c_int = types.append_rows_max;

    pub fn append(s: api.Stream, c: Arr, k_pe: Arr, dsts: []const Arr, start_row: c_int, ring_len: c_int) anyerror!void {
        return call("latentAppend", .{ s, c, k_pe, dsts, start_row, ring_len });
    }
    pub fn appendApplies(s: api.Stream, c: Arr, k_pe: Arr, gs: u32, bits: u8, ring_len: c_int) bool {
        return call("latentAppendApplies", .{ s, c, k_pe, gs, bits, ring_len });
    }
    pub fn appendFits(s: api.Stream, rows: c_int, width: c_int, rope: c_int, gs: u32, bits: u8, ring_len: c_int) bool {
        return call("latentAppendFits", .{ s, rows, width, rope, gs, bits, ring_len });
    }
    pub fn copyRing(s: api.Stream, srcs: [3]Arr, dsts: [3]Arr, rows: c_int, src_start: c_int, dst_start: c_int, src_ring: c_int, dst_ring: c_int) anyerror!void {
        return call("latentCopyRing", .{ s, srcs, dsts, rows, src_start, dst_start, src_ring, dst_ring });
    }
    pub fn copyRingApplies(s: api.Stream, c_src: Arr, s_src: Arr, pe_src: Arr, rows: c_int) bool {
        return call("latentCopyRingApplies", .{ s, c_src, s_src, pe_src, rows });
    }
    pub fn gather(s: api.Stream, codes: Arr, scales: Arr, idx: Arr, gs: u32) anyerror!Arr {
        return call("latentGather", .{ s, codes, scales, idx, gs });
    }
    pub fn packSymI8(s: api.Stream, x: Arr, gs: u32) anyerror!Packed {
        return call("latentPackSymI8", .{ s, x, gs });
    }
    pub fn range(s: api.Stream, codes: Arr, scales: Arr, gs: u32) anyerror!Arr {
        return call("latentRange", .{ s, codes, scales, gs });
    }
    pub fn rangeBf16(s: api.Stream, codes: Arr, scales: Arr, gs: u32) anyerror!Arr {
        return call("latentRangeBf16", .{ s, codes, scales, gs });
    }
    pub fn ringWindows(s: api.Stream, codes: Arr, scales: Arr, k_pe: Arr, saved_c: Arr, saved_pe: Arr, p0: c_int, rows: c_int, win: c_int, gs: u32) anyerror!RingWindowsOut {
        return call("latentRingWindows", .{ s, codes, scales, k_pe, saved_c, saved_pe, p0, rows, win, gs });
    }
    pub fn ringWindowsFits(s: api.Stream, width: c_int, rope: c_int, gs: u32, bits: u8) bool {
        return call("latentRingWindowsFits", .{ s, width, rope, gs, bits });
    }
};

pub const hc = struct {
    pub const rows_max: usize = types.hc_rows_max;

    pub fn wideOn() bool {
        return call("hcWideOn", .{});
    }
    pub fn beginCensus() void {
        return call("hcBeginCensus", .{});
    }
    pub fn stopCensus() void {
        return call("hcStopCensus", .{});
    }
    pub fn probeAndEndCensus(s: api.Stream) anyerror!void {
        return call("hcProbeAndEndCensus", .{s});
    }
    pub fn abortCensus() void {
        return call("hcAbortCensus", .{});
    }
    pub fn decodeGrantsFor(bytes: []const u8, hc_n: c_int, d: c_int) anyerror!bool {
        return call("hcDecodeGrantsFor", .{ bytes, hc_n, d });
    }
    pub fn encodeGrants(a: std.mem.Allocator, hc_n: c_int, d: c_int) anyerror![]u8 {
        return call("hcEncodeGrants", .{ a, hc_n, d });
    }
    pub fn probeForms(s: api.Stream, d: c_int) anyerror!void {
        return call("hcProbeForms", .{ s, d });
    }
    pub fn probeIdentity(s: api.Stream, hc_n: usize, d: usize) anyerror!void {
        return call("hcProbeIdentity", .{ s, hc_n, d });
    }
};

pub const absorb = struct {
    pub const Geometry = types.AbsorbGeometry;
    pub const max_rows: c_int = types.absorb_max_rows;

    pub fn applies(s: api.Stream, kv_b: Arr, g: Geometry, rows: c_int) bool {
        return call("absorbApplies", .{ s, kv_b, g, rows });
    }
    pub fn valueOut(s: api.Stream, u_lat: Arr, kv_b: Arr, g: Geometry) anyerror!Arr {
        return call("absorbValueOut", .{ s, u_lat, kv_b, g });
    }
    pub fn valueOutWideSgGated(s: api.Stream, u_lat: Arr, kv_b: Arr, g: Geometry, gate: Arr) anyerror!Arr {
        return call("absorbValueOutWideSgGated", .{ s, u_lat, kv_b, g, gate });
    }
    pub fn valueOutWideSgGatedInto(s: api.Stream, u_lat: Arr, kv_b: Arr, g: Geometry, gate: Arr, dst: Arr, r0: c_int) anyerror!void {
        return call("absorbValueOutWideSgGatedInto", .{ s, u_lat, kv_b, g, gate, dst, r0 });
    }
    pub fn valueOutWideSgPreparedInto(s: api.Stream, u_lat: Arr, kv_b: Arr, g: Geometry, gate: Arr, suh: Arr, dst: Arr, r0: c_int) anyerror!void {
        return call("absorbValueOutWideSgPreparedInto", .{ s, u_lat, kv_b, g, gate, suh, dst, r0 });
    }
    pub fn wideSgGatedApplies(s: api.Stream, u_lat: Arr, kv_b: Arr, g: Geometry, gate: Arr, dst: ?Arr) bool {
        return call("absorbWideSgGatedApplies", .{ s, u_lat, kv_b, g, gate, dst });
    }
    pub fn wideSgPreparedIntoApplies(s: api.Stream, u_lat: Arr, kv_b: Arr, g: Geometry, gate: Arr, suh: Arr, dst: Arr) bool {
        return call("absorbWideSgPreparedIntoApplies", .{ s, u_lat, kv_b, g, gate, suh, dst });
    }
};

pub const attn = struct {
    pub const Keys = types.AttnKeys;
};

pub const front = struct {
    pub const Into = types.FrontInto;
};

pub const chain = struct {
    pub const DirectMode = types.DirectMode;
    pub const DirectKeys = types.DirectKeys;

    pub fn blockMask(s: api.Stream, t: c_int, p0: c_int, keep: ?Arr) anyerror!Arr {
        return call("chainBlockMask", .{ s, t, p0, keep });
    }
    pub fn gatedInto(s: api.Stream, u: Arr, gate: Arr, dst: Arr, r0: c_int) anyerror!void {
        return call("chainGatedInto", .{ s, u, gate, dst, r0 });
    }
    pub fn gatedIntoApplies(s: api.Stream, u: Arr, gate: Arr, dst: Arr) bool {
        return call("chainGatedIntoApplies", .{ s, u, gate, dst });
    }
    pub fn gatedPreparedInto(s: api.Stream, u: Arr, gate: Arr, suh: Arr, dst: Arr, r0: c_int) anyerror!void {
        return call("chainGatedPreparedInto", .{ s, u, gate, suh, dst, r0 });
    }
    pub fn gatedPreparedIntoApplies(s: api.Stream, u: Arr, gate: Arr, suh: Arr, dst: Arr) bool {
        return call("chainGatedPreparedIntoApplies", .{ s, u, gate, suh, dst });
    }
    pub fn steelDirectKeysValid(s: api.Stream, keys: DirectKeys, lat: c_int, rope: c_int, groups: c_int) bool {
        return call("chainSteelDirectKeysValid", .{ s, keys, lat, rope, groups });
    }
    pub fn steelScoresGroupsFits(h: c_int, n: c_int, lat: c_int, rope: c_int) bool {
        return call("chainSteelScoresGroupsFits", .{ h, n, lat, rope });
    }
    pub fn steelValuesGroupsFits(h: c_int, n: c_int, lat: c_int) bool {
        return call("chainSteelValuesGroupsFits", .{ h, n, lat });
    }
};

pub const index = struct {
    pub const rows_max: usize = types.index_rows_max;

    pub fn pickTg() ?usize {
        return call("indexPickTg", .{});
    }
    pub fn probeTopk(s: api.Stream) anyerror!void {
        return call("indexProbeTopk", .{s});
    }
    pub fn wideScoresNax(s: api.Stream, q: Arr, keys: Arr, w: Arr, wscale: f32, p0: i32, ratio: usize) anyerror!Arr {
        return call("indexWideScoresNax", .{ s, q, keys, w, wscale, p0, ratio });
    }
    pub fn wideScoresNaxApply(s: api.Stream, q: Arr, keys: Arr, w: Arr) bool {
        return call("indexWideScoresNaxApply", .{ s, q, keys, w });
    }
};

pub const row = struct {
    pub fn appliesStored(s: api.Stream, x: Arr, w: Arr) bool {
        return call("rowAppliesStored", .{ s, x, w });
    }
};

pub const vision = struct {
    pub const attn_query_rows: u32 = hy4_config.vision_attn_query_rows;
    pub const Stages = types.VisionStages;
    pub const Tower = types.VisionTower;

    pub fn encodeHeldBytes(v: hy4_config.Vision, attn_rows: u64, grid_h: u64, grid_w: u64) anyerror!u64 {
        return callPolicy("visionEncodeHeldBytes", .{ v, attn_rows, grid_h, grid_w });
    }
};

pub const weights = struct {
    pub const Ffn = types.Ffn;
    pub const EngramW = types.EngramW;
    pub const Layer = types.Layer;
    pub const DflyWeights = types.DflyWeights;
    pub const LoadCtx = types.LoadCtx;
    pub const EngramCtx = types.EngramCtx;

    pub fn get(w: *const model_weights.Weights, comptime fmt: []const u8, args: anytype) anyerror!Arr {
        var buf: [160]u8 = undefined;
        return call("weightsGetByName", .{ w, try std.fmt.bufPrint(&buf, fmt, args) });
    }
    pub fn freeDecodeEye(decode_eye: *?Arr, decode_eye_dim: *usize) void {
        return call("weightsFreeDecodeEye", .{ decode_eye, decode_eye_dim });
    }
    pub fn bankOf(ctx: LoadCtx, w: *const model_weights.Weights, base: []const u8) anyerror!?types.Bank {
        return call("weightsBankOf", .{ ctx, w, base });
    }
    pub fn gatherOf(ctx: LoadCtx, w: *model_weights.Weights, base: []const u8) anyerror!?types.EmbedGather {
        return call("weightsGatherOf", .{ ctx, w, base });
    }
    pub fn lin(ctx: LoadCtx, w: *const model_weights.Weights, comptime fmt: []const u8, args: anytype) anyerror!types.Lin {
        var buf: [160]u8 = undefined;
        return call("weightsLinByName", .{ ctx, w, try std.fmt.bufPrint(&buf, fmt, args) });
    }
    pub fn denseOf(ctx: LoadCtx, w: *model_weights.Weights, comptime fmt: []const u8, args: anytype) anyerror!Arr {
        var buf: [160]u8 = undefined;
        return call("weightsDenseOfByName", .{ ctx, w, try std.fmt.bufPrint(&buf, fmt, args) });
    }
    pub fn freeStq(gpa: std.mem.Allocator, served: bool, quant: types.Quant, embed_gather: *?types.EmbedGather, stq_experts: *[max_layers]?trellis.Ragged, stq_owned: *std.ArrayList(Arr)) void {
        return call("weightsFreeStq", .{ gpa, served, quant, embed_gather, stq_experts, stq_owned });
    }
    pub fn resolveLayer(ctx: LoadCtx, w: *model_weights.Weights, l: usize) anyerror!Layer {
        return call("weightsResolveLayer", .{ ctx, w, l });
    }
    pub fn initEngram(ctx: EngramCtx, w: *const model_weights.Weights, dir: ?[]const u8) anyerror!void {
        return call("weightsInitEngram", .{ ctx, w, dir });
    }
    pub fn freeEngram(gpa: std.mem.Allocator, engram_pool: *?*engram_mod.ReadPool, token_map: *[]u32, engram_store: *[]EngramW) void {
        return call("weightsFreeEngram", .{ gpa, engram_pool, token_map, engram_store });
    }
    pub fn initPrefetchBias(gpa: std.mem.Allocator, s: api.Stream, config: hy4_config.Config, layers: *const [max_layers]Layer, router_bias_host: *[max_layers]?[]f32) anyerror!void {
        return call("weightsInitPrefetchBias", .{ gpa, s, config, layers, router_bias_host });
    }
    pub fn freePrefetchBias(gpa: std.mem.Allocator, router_bias_host: *[max_layers]?[]f32) void {
        return call("weightsFreePrefetchBias", .{ gpa, router_bias_host });
    }
};

pub const moe = struct {
    pub const Pinned = types.Pinned;
    pub const StreamScratch = types.StreamScratch;
    pub const StqBatches = types.StqBatches;
    pub const MoeCtx = types.MoeCtx;

    pub fn dropLastMoeAcc(last_moe_acc: *?Arr) void {
        return call("moeDropLastMoeAcc", .{last_moe_acc});
    }
    pub fn ffnOne(ctx: MoeCtx, l: usize, x: Arr) anyerror!Arr {
        return call("moeFfnOne", .{ ctx, l, x });
    }
    pub fn ffnFor(ctx: MoeCtx, l: usize, x: Arr, back: ?types.Back) anyerror!types.Fin {
        return call("moeFfnFor", .{ ctx, l, x, back });
    }
    pub fn ffnBatched(pinned: ?*const Pinned, layers: *const [max_layers]types.Layer, stq_experts: *const [max_layers]?trellis.Ragged, quant: types.Quant, s: api.Stream, l: usize) bool {
        return call("moeFfnBatched", .{ pinned, layers, stq_experts, quant, s, l });
    }
    pub fn ffnBatch(ctx: MoeCtx, l: usize, x: []const Arr, fy: []Arr) anyerror!void {
        return call("moeFfnBatch", .{ ctx, l, x, fy });
    }
};
