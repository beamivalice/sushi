//! Type-only C-ABI client for `dsv41_forward.o` (`src/dsv41/forward_unit.zig`).
//!
//! Deliberately imports ONLY `dsv41_types.zig` and leaf modules — NEVER any of the 14 heavy
//! forward/compute files (`dsv41_kernels`, `dsv41_weights`, `dsv41_mla`, `dsv41_mla_joined`,
//! `dsv41_moe`, `dsv41_model`, `dsv41_forward`, `dsv41_mode`, `dsv41_snapshot`,
//! `dsv41_projection`, `dsv41_stream`, `dsv41_macro`, `dsv41_packed_prefill`, `dsv41_warm`).
//!
//! Every signature in `Sigs` is comptime-checked against `forward_exports.fns` via
//! `unit_call.verifySigs`.
const std = @import("std");
const mlx = @import("../tensor.zig");
const model_weights = @import("../model_weights.zig");
const trunk_mod = @import("../trunk.zig");
const model_handle = @import("../model_handle.zig");
const expert_stream = @import("../expert_stream_types.zig");
const round_meter = @import("../round_meter.zig");
const ablation = @import("../ablation.zig");
const exl3 = @import("sushi_trellis");
const unit_call = @import("../unit_call.zig");
const cfg_mod = @import("dsv41_config.zig");
const sc_mod = @import("dsv41_scope.zig");
const store_mod = @import("dsv41_store.zig");
const qat_mod = @import("dsv41_qat.zig");
const types = @import("dsv41_types.zig");
const kld_aux_call = @import("dsv41_kld_aux_call.zig");
pub const loop_mod = types.loop_mod;
pub const lora_mod = types.lora_mod;

const A = sc_mod.A;
const S = sc_mod.S;
const Scope = sc_mod.Scope;
const Config = cfg_mod.Config;
const State = store_mod.State;
const LState = store_mod.LState;

// Re-export leaf types & constants so upper files can drop direct imports of forward impl files cleanly.
pub const SPAN = types.SPAN;
pub const NARROW_ROWS = types.NARROW_ROWS;
pub const JOINED_NARROW_ROWS = types.JOINED_NARROW_ROWS;
pub const default_hoist_fp4_max_nc = types.default_hoist_fp4_max_nc;
pub const attn_nax_bar = types.attn_nax_bar;
pub const hc_mix_nax_bar = types.hc_mix_nax_bar;
pub const sp_index_auto_p0 = types.sp_index_auto_p0;

pub const Model = types.Model;
pub const Request = types.Request;
pub const Pass = types.Pass;
pub const Seat = types.Seat;
pub const Lent = types.Lent;
pub const Loop = types.Loop;
pub const Tap = types.Tap;
pub const TapKind = types.TapKind;
pub const VisionRows = types.VisionRows;
pub const Want = types.Want;
pub const Opts = types.Opts;
pub const Layer = types.Layer;
pub const Lin = types.Lin;
pub const Stq = types.Stq;
pub const Experts = types.Experts;
pub const DsparkW = types.DsparkW;
pub const EngramLayer = types.EngramLayer;
pub const Profile = types.Profile;
pub const Trace = types.Trace;
pub const Shared = types.Shared;
pub const SharedOp = types.SharedOp;
pub const SharedLayer = types.SharedLayer;
pub const BosKind = types.BosKind;
pub const NameBuf = types.NameBuf;
pub const Seg = types.Seg;
pub const Draft = types.Draft;
pub const Heads = types.Heads;
pub const DraftSample = types.DraftSample;
pub const LocalWidth = types.LocalWidth;
pub const WarmScope = types.WarmScope;
pub const MoeCtx = types.MoeCtx;
pub const PipeCtx = types.PipeCtx;
pub const EngramShard = types.EngramShard;
pub const HcExpandMode = types.HcExpandMode;
pub const StreamOpaque = types.StreamOpaque;
pub const StqStreamOpaque = types.StqStreamOpaque;
pub const StartStreams = types.StartStreams;
pub const HcSplit = types.HcSplit;
pub const topk_splits = types.topk_splits;
pub const Routes = types.Routes;
pub const RouteSplit = types.RouteSplit;
pub const MarkovRowOut = types.MarkovRowOut;
pub const HcMix = types.HcMix;
pub const HcPre = types.HcPre;
pub const HcPrev = types.HcPrev;
pub const RideSplit = types.RideSplit;
pub const WarmSpec = types.WarmSpec;
pub const AttnCtx = types.AttnCtx;
pub const BosBias = types.BosBias;
pub const Hc = types.Hc;

pub const key = types.key;
pub const stateStream = types.stateStream;
pub const verifyMax = types.verifyMax;
pub const tpMicrobatchEnabledWith = types.tpMicrobatchEnabledWith;
pub const tpMicrobatchEnabled = types.tpMicrobatchEnabled;
pub const tpSpIndexerEnabled = types.tpSpIndexerEnabled;
pub const setReadDiag = types.setReadDiag;
pub const weightsShared = types.weightsShared;
pub const kernelsShared = types.kernelsShared;
pub const dry_skip_greedy_choose_tls = types.dry_skip_greedy_choose_tls;
pub const forceTpMicrobatchForTestPtr = types.forceTpMicrobatchForTestPtr;
pub const tpMicrobatchMinRowsForTestPtr = types.tpMicrobatchMinRowsForTestPtr;
pub const tpSpSimForTestPtr = types.tpSpSimForTestPtr;
pub const markovHeadGathersForTestPtr = types.markovHeadGathersForTestPtr;
pub const RoutePicks = types.RoutePicks;
pub inline fn routePicksForTestPtr() *?*RoutePicks {
    comptime std.debug.assert(@import("build_options").test_seams);
    return &types.weightsShared().route_picks_for_test;
}
pub inline fn layerInputsForTestPtr() *?*[cfg_mod.max_layers]usize {
    comptime std.debug.assert(@import("build_options").test_seams);
    return &types.weightsShared().layer_inputs_for_test;
}
pub inline fn splitEveryLayerPtr() *bool {
    comptime std.debug.assert(@import("build_options").test_seams);
    return &types.weightsShared().split_every_layer;
}
pub inline fn dryGreedyHeadsForTestPtr() *usize {
    comptime std.debug.assert(@import("build_options").test_seams);
    return &types.weightsShared().dry_greedy_heads_for_test;
}

/// Pure-CPU billing/policy queries also available in `host_tier == true` (`test-host-bills`, `test-host-core`).
pub const HostPolicySigs = struct {
    pub const attnSmatOn = fn () bool;
    pub const indexSmatOn = fn () bool;
    pub const attnSmatOverridePtr = fn () *?bool;
    pub const indexSmatOverridePtr = fn () *?bool;
    pub const isTightResidency = fn (u32, u32) bool;
    pub const prefetchRow1OnFor = fn (bool, bool) bool;
    pub const prefetchRow1Early = fn () bool;
    pub const effectivePrefetchLead = fn (u8, usize, bool, bool) u8;
    pub const engramPackedCols = fn (usize, usize, mlx.mlx_dtype, bool) usize;
    pub const streamExpertBytes = fn (*const Config) anyerror!u64;
};

pub const Sigs = struct {
    // Core hooks used by `dsv41_types.zig` methods (also verified via `types.CoreHookSigs`)
    pub const modelDeinit = fn (*Model) void;
    pub const drainQuietly = fn (*Model, ?[]const u8) void;
    pub const endLocalFullWidth = fn (*Model, usize, bool) void;

    // dsv41_model
    pub const init = fn (std.mem.Allocator, Config, *model_weights.Weights, []const u8, S, Opts) anyerror!*Model;
    pub const logMemory = fn (*const Model) void;
    pub const newState = fn (*const Model) anyerror!State;
    pub const setSeats = fn (*Model, usize) anyerror!void;
    pub const takeSeat = fn (*Model, *Request, usize) void;
    pub const dropSeat = fn (*Model, usize) void;
    pub const bind = fn (*Model, *Request) anyerror!void;
    pub const unbindRows = fn (*Model, ?*Request) void;
    pub const lend = fn (*Model, *Request) Lent;
    pub const lendOwn = fn (*Model) Lent;
    pub const enterForward = fn (*Model, ?*Request) anyerror!Lent;
    pub const lendFor = fn (*Model, ?*Request) ?Lent;
    pub const checkLent = fn (*const Model) anyerror!void;
    pub const liveSlot = fn (*Model) anyerror!*?State;
    pub const reserveFor = fn (*Model, usize) anyerror!void;
    pub const reserveNew = fn (*Model, usize) anyerror!void;
    pub const prepareUnboundForward = fn (*Model, usize) anyerror!void;
    pub const bindRequest = fn (*Model, usize, bool) anyerror!void;
    pub const takeBoundState = fn (*Model) bool;
    pub const rowCaps = fn (*const State, *[cfg_mod.max_layers]u32) void;
    pub const currentState = fn (*const Model) anyerror!?*const State;
    pub const ownedBy = fn (*const Model, *const anyopaque) anyerror!bool;
    pub const ensureState = fn (*Model) anyerror!*State;
    pub const resetState = fn (*Model) void;
    pub const ownBegin = fn (*Model) S;
    pub const ownEnd = fn (*Model, S) void;
    pub const setFused = fn (*Model, bool) void;
    pub const setAttnNax = fn (*Model, f64) anyerror!void;
    pub const setHcMixNax = fn (*Model, f64) anyerror!void;
    pub const setIndexNax = fn (*Model) anyerror!void;
    pub const setDsparkExact = fn (*Model, bool) void;
    pub const beginPass = fn (*Model, *State, []const u32, usize, usize) anyerror!Pass;
    pub const imageRows = fn (*const Model, []const u32) usize;
    pub const splicesRows = fn (*const Model, []const u32, ?VisionRows) bool;
    pub const spliceImage = fn (*Scope, *const Model, []const u32, A, VisionRows, *A) anyerror!A;
    pub const startStreams = fn (*Scope, *const Model, A, usize, ?ablation.Active) anyerror!StartStreams;
    pub const convergedRows = fn (A, A, f32, S) anyerror!bool;
    pub const runLayers = fn (*Model, *Pass, usize, usize) anyerror!void;
    pub const reportChunk = fn (*Model, usize) void;
    pub const attachLoopWithFolded = fn (*Model, *const loop_mod.Loaded, usize, ?[]const u8, ?[]const u8, loop_mod.LoopSpec) anyerror!void;
    pub const setLoopParams = fn (*Model, usize, f32, loop_mod.CdRef, f32) anyerror!void;
    pub const microbatchSplit = fn (*const Model, usize, usize, usize) ?usize;
    pub const passLayer = fn (*Model, *Pass, usize) anyerror!void;
    pub const finishPass = fn (*Model, *Pass, Want) anyerror!A;
    pub const extendSpan = fn (*Model, []const u32, Want, usize) anyerror!A;
    pub const extendVision = fn (*Model, []const u32, Want, usize, ?VisionRows) anyerror!A;
    pub const extendAhead = fn (*Model, []const u32, Want, usize, ?VisionRows, []const u32) anyerror!A;
    pub const dsparkCalibrate = fn (*Model, []const u32, A, []const usize) anyerror!void;
    pub const fixSpec = fn (*Model) anyerror!void;
    pub const prefetchEngram = fn (*Model, *Pass) anyerror!void;
    pub const warmDraftEngram = fn (*Model, *const State, u32) void;

    // dsv41_forward
    pub const extendRows = fn (*Model, []const Seg) anyerror!A;
    pub const joinedUndoWidth = fn (usize, usize, usize) usize;
    pub const draftHeads = fn (*Model, u32, Heads) anyerror!Draft;
    pub const draftMeasured = fn (*Model, u32, Heads, ?u32, ?*round_meter.RoundMeter) anyerror!Draft;
    pub const draftMeasuredSampled = fn (*Model, u32, ?u32, DraftSample, ?*round_meter.RoundMeter) anyerror!Draft;
    pub const needsFullMarkovHead = fn (*const Model, bool) bool;
    pub const ensureFullMarkovHead = fn (*Model) anyerror!void;
    pub const draftBatch = fn (*Model, []const *Request, []const u32, []const u32, Heads, []Draft) anyerror!void;
    pub const beginVerifyState = fn (*Model, *State, usize) anyerror!void;
    pub const beginVerifyReq = fn (*Model, *Request, usize) anyerror!void;
    pub const dropVerifyReq = fn (*Request) void;
    pub const abortVerifyReq = fn (*Model, *Request) void;
    pub const finishVerifyJoined = fn (*Model, []const *Request, []const usize) anyerror!void;
    pub const verify = fn (*Model, []const u32) anyerror!A;
    pub const finishVerify = fn (*Model, usize) anyerror!void;
    pub const cedFork = fn (*const Model, *const Pass, Want) anyerror!?Pass;
    pub const extendState = fn (*Model, []const u32, usize, ?VisionRows, []const u32) anyerror!void;

    // dsv41_mode
    pub const dsparkSharded = fn (*const Model) bool;
    pub const rebindTpMode = fn (*Model, u32, u32) anyerror!void;
    pub const pushLocalFullWidth = fn (*Model) anyerror!LocalWidth;
    pub const prewarmAdaptivePsos = fn (*Model) anyerror!void;

    // dsv41_packed_prefill
    pub const packedMaxTokens = fn (*const trunk_mod.Trunk) usize;
    pub const packedSupported = fn (*const trunk_mod.Trunk) bool;
    pub const packedForwardPrefillRows = fn (*trunk_mod.Trunk, []const A, []const *trunk_mod.ForwardCtx, []const *model_handle.PrefilledRow) anyerror!void;

    // dsv41_projection
    pub const dropSide = fn (u1) void;
    pub const warmDirection = fn (mlx.mlx_stream, ablation.Active) anyerror!void;
    pub const projectionHasSpans = fn () bool;

    // dsv41_weights
    pub const hcMixSplitZ = fn (*Scope, A, *const Config) anyerror!qat_mod.Split;
    pub const appendStateArrays = fn (std.mem.Allocator, *std.ArrayList(A), *const LState) anyerror!void;
    pub const hcExpand = fn (*Scope, bool, A, A, A, A) anyerror!A;
    pub const hcExpandIntoFixed = fn (*Scope, bool, ?A, A, A, A, A) anyerror!?A;
    pub const hcPre = fn (*Scope, *const Config, bool, bool, A, ?HcPrev, A, *const Hc, A) anyerror!HcPre;

    // dsv41_kernels queries & helpers
    pub const attnFusedFits = fn (usize, usize) bool;
    pub const attnNaxFits = fn (usize, usize) bool;
    pub const attnQtileOn = fn () bool;
    pub const hoistFp4MaxNc = fn () usize;
    pub const dequantCompFp4GroupFits = fn (usize, usize) bool;
    pub const indexWideOn = fn () bool;
    pub const hcExpandMode = fn () HcExpandMode;
    pub const hcExpandProbed = fn () bool;
    pub const hcEps = fn (*Scope, f32, f32) anyerror!A;
    pub const globalPickU32Rows = fn (*Scope, A, usize) anyerror!A;
    pub const localMaxIdxMasked = fn (*Scope, A, u32, ?A) anyerror!A;
    pub const markovRow = fn (*Scope, A, A, A, A, A, A, usize) anyerror!MarkovRowOut;
    pub const markovRowMasked = fn (*Scope, A, A, A, A, A, A, usize, A) anyerror!MarkovRowOut;
    pub const routeSplit = fn (*Scope, A, A, usize, bool, f32, A, usize, usize, A) anyerror!RouteSplit;
    pub const topkIndicesSplit = fn (*Scope, A, usize, usize) anyerror!A;

    // dsv41_mla & dsv41_mla_joined
    pub const indexStreams = fn () usize;
    pub const indexStreamTileMin = fn (*const Config, mlx.mlx_dtype) usize;
    pub const spIndexAutoMode = fn () bool;
    pub const attnFullSpanOn = fn () bool;
    pub const dsparkNaxFits = fn (*const Config, mlx.mlx_dtype, bool, bool) bool;
    pub const attention = fn (*Scope, AttnCtx, *State, usize, A, usize, *Shared, usize, ?RideSplit) anyerror!A;
    pub const compress = fn (*Scope, AttnCtx, *State, usize, A, usize, A, *Shared, ?[2]A) anyerror!void;
    pub const warmDedupPipelines = fn (std.mem.Allocator, mlx.mlx_stream, usize, mlx.mlx_dtype) anyerror!void;
    pub const warmSpanPipelines = fn (std.mem.Allocator, mlx.mlx_stream, WarmSpec) anyerror!void;

    // dsv41_moe
    pub const pipeDrain = fn (PipeCtx) anyerror!void;
    pub const engramPackLocal = fn (*Scope, MoeCtx, *const EngramLayer, A, A, EngramShard) anyerror!A;
    pub const engramApply = fn (*Scope, MoeCtx, *const EngramLayer, A, A) anyerror!A;
    pub const engramWrite = fn (*Scope, MoeCtx, *const EngramLayer, A, A, A) anyerror!A;
    pub const router = fn (*Scope, MoeCtx, usize, A, A, BosBias, ?*HcMix, bool) anyerror!Routes;
    pub const stqRoutedEarly = fn (*Scope, exl3.format.Decode, c_int, *const exl3.Ragged, A, A, A, SharedOp, ?*exl3.rate_groups.EarlyPlanes, ?*exl3.rate_groups.Kept) anyerror!A;

    // dsv41_stream
    pub const streamCreate = fn (std.mem.Allocator, *expert_stream.Engine, *const Config, mlx.mlx_dtype) anyerror!*StreamOpaque;
    pub const streamDestroy = fn (std.mem.Allocator, *StreamOpaque) void;
    pub const streamHook = fn (*StreamOpaque) Experts.Hook;
    pub const streamEngine = fn (*StreamOpaque) *expert_stream.Engine;
    pub const streamPin = fn (*StreamOpaque, usize) anyerror!void;
    pub const streamUnpin = fn (*StreamOpaque) void;
    pub const streamPinnedLeases = fn (*const StreamOpaque) u64;
    pub const stqStreamCreate = fn (std.mem.Allocator, *expert_stream.Engine, *const Config) anyerror!*StqStreamOpaque;
    pub const stqStreamDestroy = fn (std.mem.Allocator, *StqStreamOpaque) void;
    pub const stqStreamHook = fn (*StqStreamOpaque) Experts.Hook;
    pub const stqStreamEngine = fn (*const StqStreamOpaque) *expert_stream.Engine;
    pub const stqStreamWarmDecodeFallback = fn (*StqStreamOpaque, *Model) anyerror!void;
    pub const stqStreamWarmSplit = fn (*StqStreamOpaque, *Model, usize) anyerror!void;
    pub const stqStreamHasBorrow = fn (*const StqStreamOpaque) bool;
    pub const stqStreamBeginVerifyRows = fn (*StqStreamOpaque, usize, []const f32) void;
    pub const stqStreamEndVerifyRows = fn (*StqStreamOpaque) usize;
};

inline fn callPolicy(comptime name: []const u8, args: std.meta.ArgsTuple(@field(HostPolicySigs, name))) @typeInfo(@field(HostPolicySigs, name)).@"fn".return_type.? {
    return unit_call.callTyped("sushi_dsv41_policy_" ++ name, @field(HostPolicySigs, name), args);
}

inline fn call(comptime name: []const u8, args: std.meta.ArgsTuple(@field(Sigs, name))) @typeInfo(@field(Sigs, name)).@"fn".return_type.? {
    return unit_call.callTyped("sushi_dsv41_forward_" ++ name, @field(Sigs, name), args);
}

// ── dsv41_model ──
pub fn init(gpa: std.mem.Allocator, cfg: Config, weights: *model_weights.Weights, dir_path: []const u8, s: S, opts: Opts) anyerror!*Model {
    return call("init", .{ gpa, cfg, weights, dir_path, s, opts });
}
pub fn logMemory(m: *const Model) void {
    return call("logMemory", .{m});
}
pub fn newState(m: *const Model) anyerror!State {
    return call("newState", .{m});
}
pub fn setSeats(m: *Model, n: usize) anyerror!void {
    return call("setSeats", .{ m, n });
}
pub fn takeSeat(m: *Model, r: *Request, i: usize) void {
    return call("takeSeat", .{ m, r, i });
}
pub fn dropSeat(m: *Model, i: usize) void {
    return call("dropSeat", .{ m, i });
}
pub fn bind(m: *Model, r: *Request) anyerror!void {
    return call("bind", .{ m, r });
}
pub fn unbindRows(m: *Model, was: ?*Request) void {
    return call("unbindRows", .{ m, was });
}
pub fn lend(m: *Model, r: *Request) Lent {
    return call("lend", .{ m, r });
}
pub fn lendOwn(m: *Model) Lent {
    return call("lendOwn", .{m});
}
pub fn enterForward(m: *Model, r: ?*Request) anyerror!Lent {
    return call("enterForward", .{ m, r });
}
pub fn lendFor(m: *Model, r: ?*Request) ?Lent {
    return call("lendFor", .{ m, r });
}
pub fn checkLent(m: *const Model) anyerror!void {
    return call("checkLent", .{m});
}
pub fn liveSlot(m: *Model) anyerror!*?State {
    return call("liveSlot", .{m});
}
pub fn reserveFor(m: *Model, reach: usize) anyerror!void {
    return call("reserveFor", .{ m, reach });
}
pub fn reserveNew(m: *Model, reach: usize) anyerror!void {
    return call("reserveNew", .{ m, reach });
}
pub fn prepareUnboundForward(m: *Model, n: usize) anyerror!void {
    return call("prepareUnboundForward", .{ m, n });
}
pub fn bindRequest(m: *Model, end: usize, fresh: bool) anyerror!void {
    return call("bindRequest", .{ m, end, fresh });
}
pub fn takeBoundState(m: *Model) bool {
    return call("takeBoundState", .{m});
}
pub fn rowCaps(st: *const State, into: *[cfg_mod.max_layers]u32) void {
    return call("rowCaps", .{ st, into });
}
pub fn currentState(m: *const Model) anyerror!?*const State {
    return call("currentState", .{m});
}
pub fn ownedBy(m: *const Model, cache: *const anyopaque) anyerror!bool {
    return call("ownedBy", .{ m, cache });
}
pub fn ensureState(m: *Model) anyerror!*State {
    return call("ensureState", .{m});
}
pub fn resetState(m: *Model) void {
    return call("resetState", .{m});
}
pub fn ownBegin(m: *Model) S {
    return call("ownBegin", .{m});
}
pub fn ownEnd(m: *Model, was: S) void {
    return call("ownEnd", .{ m, was });
}
pub fn setFused(m: *Model, composed: bool) void {
    return call("setFused", .{ m, composed });
}
pub fn setAttnNax(m: *Model, bar: f64) anyerror!void {
    return call("setAttnNax", .{ m, bar });
}
pub fn setHcMixNax(m: *Model, bar: f64) anyerror!void {
    return call("setHcMixNax", .{ m, bar });
}
pub fn setIndexNax(m: *Model) anyerror!void {
    return call("setIndexNax", .{m});
}
pub fn setDsparkExact(m: *Model, on: bool) void {
    return call("setDsparkExact", .{ m, on });
}
pub fn beginPass(m: *Model, st: *State, ids: []const u32, p0: usize, span: usize) anyerror!Pass {
    return call("beginPass", .{ m, st, ids, p0, span });
}
pub fn imageRows(m: *const Model, ids: []const u32) usize {
    return call("imageRows", .{ m, ids });
}
pub fn splicesRows(m: *const Model, ids: []const u32, vision: ?VisionRows) bool {
    return call("splicesRows", .{ m, ids, vision });
}
pub fn spliceImage(sc: *Scope, m: *const Model, ids: []const u32, id_arr: A, vr: VisionRows, emb: *A) anyerror!A {
    return call("spliceImage", .{ sc, m, ids, id_arr, vr, emb });
}
pub fn startStreams(sc: *Scope, m: *const Model, emb: A, L: usize, active: ?ablation.Active) anyerror!StartStreams {
    return call("startStreams", .{ sc, m, emb, L, active });
}
pub fn convergedRows(cur: A, prev: A, threshold: f32, s: S) anyerror!bool {
    return call("convergedRows", .{ cur, prev, threshold, s });
}
pub fn runLayers(m: *Model, p: *Pass, from: usize, to: usize) anyerror!void {
    return call("runLayers", .{ m, p, from, to });
}
pub fn reportChunk(m: *Model, L: usize) void {
    return call("reportChunk", .{ m, L });
}
pub fn attachLoop(m: *Model, ex: *const loop_mod.Loaded, depth: usize) anyerror!void {
    return attachLoopWithFolded(m, ex, depth, null, null, .{});
}
pub fn attachLoopWithFolded(m: *Model, ex: *const loop_mod.Loaded, depth: usize, loop_dir: ?[]const u8, pack_dir: ?[]const u8, spec: loop_mod.LoopSpec) anyerror!void {
    return call("attachLoopWithFolded", .{ m, ex, depth, loop_dir, pack_dir, spec });
}
pub fn setLoopParams(m: *Model, depth: usize, cd_omega: f32, cd_ref: loop_mod.CdRef, exit_cos: f32) anyerror!void {
    return call("setLoopParams", .{ m, depth, cd_omega, cd_ref, exit_cos });
}
pub fn microbatchSplit(m: *const Model, L: usize, span: usize, end_layer: usize) ?usize {
    return call("microbatchSplit", .{ m, L, span, end_layer });
}
pub fn passLayer(m: *Model, p: *Pass, li: usize) anyerror!void {
    return call("passLayer", .{ m, p, li });
}
pub fn finishPass(m: *Model, p: *Pass, want: Want) anyerror!A {
    return call("finishPass", .{ m, p, want });
}
pub fn extend(m: *Model, ids: []const u32, want: Want) anyerror!A {
    return extendSpan(m, ids, want, SPAN);
}
pub fn extendSpan(m: *Model, ids: []const u32, want: Want, span: usize) anyerror!A {
    return call("extendSpan", .{ m, ids, want, span });
}
pub fn extendVision(m: *Model, ids: []const u32, want: Want, span: usize, vision: ?VisionRows) anyerror!A {
    return call("extendVision", .{ m, ids, want, span, vision });
}
pub fn extendAhead(m: *Model, ids: []const u32, want: Want, span: usize, vision: ?VisionRows, ahead: []const u32) anyerror!A {
    return call("extendAhead", .{ m, ids, want, span, vision, ahead });
}
pub fn fixSpec(m: *Model) anyerror!void {
    return call("fixSpec", .{m});
}
pub fn dsparkCalibrate(m: *Model, ids: []const u32, main_rows: A, anchors: []const usize) anyerror!void {
    return call("dsparkCalibrate", .{ m, ids, main_rows, anchors });
}
pub fn prefetchEngram(m: *Model, p: *Pass) anyerror!void {
    return call("prefetchEngram", .{ m, p });
}
pub fn warmDraftEngram(m: *Model, st: *const State, t1: u32) void {
    return call("warmDraftEngram", .{ m, st, t1 });
}

// ── dsv41_forward ──
pub fn extendRows(m: *Model, segs: []const Seg) anyerror!A {
    return call("extendRows", .{ m, segs });
}
pub fn joinedUndoWidth(cap: usize, window: usize, rows: usize) usize {
    return call("joinedUndoWidth", .{ cap, window, rows });
}
pub fn draftHeads(m: *Model, t1: u32, heads_wanted: Heads) anyerror!Draft {
    return call("draftHeads", .{ m, t1, heads_wanted });
}
pub fn draftMeasured(m: *Model, t1: u32, heads_wanted: Heads, limit: ?u32, meter: ?*round_meter.RoundMeter) anyerror!Draft {
    return call("draftMeasured", .{ m, t1, heads_wanted, limit, meter });
}
pub fn draftMeasuredSampled(m: *Model, t1: u32, limit: ?u32, draft_sample: DraftSample, meter: ?*round_meter.RoundMeter) anyerror!Draft {
    return call("draftMeasuredSampled", .{ m, t1, limit, draft_sample, meter });
}
pub fn needsFullMarkovHead(m: *const Model, with_heads: bool) bool {
    return call("needsFullMarkovHead", .{ m, with_heads });
}
pub fn ensureFullMarkovHead(m: *Model) anyerror!void {
    return call("ensureFullMarkovHead", .{m});
}
pub fn draftBatch(m: *Model, reqs: []const *Request, t1s: []const u32, widths: []const u32, heads_wanted: Heads, out_drafts: []Draft) anyerror!void {
    return call("draftBatch", .{ m, reqs, t1s, widths, heads_wanted, out_drafts });
}
pub fn beginVerifyState(m: *Model, st: *State, rows: usize) anyerror!void {
    return call("beginVerifyState", .{ m, st, rows });
}
pub fn beginVerifyReq(m: *Model, req: *Request, rows: usize) anyerror!void {
    return call("beginVerifyReq", .{ m, req, rows });
}
pub fn dropVerifyReq(req: *Request) void {
    return call("dropVerifyReq", .{req});
}
pub fn abortVerifyReq(m: *Model, req: *Request) void {
    return call("abortVerifyReq", .{ m, req });
}
pub fn finishVerifyJoined(m: *Model, reqs: []const *Request, accepteds: []const usize) anyerror!void {
    return call("finishVerifyJoined", .{ m, reqs, accepteds });
}
pub fn verify(m: *Model, ids: []const u32) anyerror!A {
    return call("verify", .{ m, ids });
}
pub fn finishVerify(m: *Model, accepted: usize) anyerror!void {
    return call("finishVerify", .{ m, accepted });
}
pub fn cedFork(m: *const Model, p: *const Pass, want: Want) anyerror!?Pass {
    return call("cedFork", .{ m, p, want });
}
pub fn extendState(m: *Model, ids: []const u32, span: usize, vision: ?VisionRows, ahead: []const u32) anyerror!void {
    return call("extendState", .{ m, ids, span, vision, ahead });
}

// ── dsv41_snapshot (delegated to dsv41_kld_aux.o) ──
pub const slotCount = kld_aux_call.slotCount;
pub const captureState = kld_aux_call.captureState;
pub const captureStateOmittingOffloadComp = kld_aux_call.captureStateOmittingOffloadComp;
pub const captureStateShared = kld_aux_call.captureStateShared;
pub const freeSlot = kld_aux_call.freeSlot;
pub const restoreStateWithDspark = kld_aux_call.restoreStateWithDspark;
pub const restoreBegin = kld_aux_call.restoreBegin;
pub const restoreDest = kld_aux_call.restoreDest;
pub const restoreEnd = kld_aux_call.restoreEnd;
pub const packRestoredState = kld_aux_call.packRestoredState;
pub const packState = kld_aux_call.packState;
pub const unpackRestoredState = kld_aux_call.unpackRestoredState;
pub const storesExceed = kld_aux_call.storesExceed;
pub const rollbackState = kld_aux_call.rollbackState;
pub const captureLiveShared = kld_aux_call.captureLiveShared;

// ── dsv41_mode ──
pub fn dsparkSharded(m: *const Model) bool {
    return call("dsparkSharded", .{m});
}
pub fn rebindTpMode(m: *Model, rank: u32, size: u32) anyerror!void {
    return call("rebindTpMode", .{ m, rank, size });
}
pub fn pushLocalFullWidth(m: *Model) anyerror!LocalWidth {
    return call("pushLocalFullWidth", .{m});
}
pub fn prewarmAdaptivePsos(m: *Model) anyerror!void {
    return call("prewarmAdaptivePsos", .{m});
}

// ── dsv41_macro (delegated to dsv41_kld_aux.o) ──
pub const chunkMaxFor = kld_aux_call.chunkMaxFor;
pub const canRun = kld_aux_call.canRun;
pub const runWithAhead = kld_aux_call.runWithAhead;

// ── dsv41_packed_prefill ──
pub fn packedMaxTokens(xfm: *const trunk_mod.Trunk) usize {
    return call("packedMaxTokens", .{xfm});
}
pub fn supported(xfm: *const trunk_mod.Trunk) bool {
    return call("packedSupported", .{xfm});
}
pub fn forwardPrefillRows(xfm: *trunk_mod.Trunk, token_rows: []const A, ctxs: []const *trunk_mod.ForwardCtx, rows: []const *model_handle.PrefilledRow) anyerror!void {
    return call("packedForwardPrefillRows", .{ xfm, token_rows, ctxs, rows });
}

// ── dsv41_projection ──
pub fn dropSide(side: u1) void {
    return call("dropSide", .{side});
}
pub fn warmDirection(s: mlx.mlx_stream, active: ablation.Active) anyerror!void {
    return call("warmDirection", .{ s, active });
}
pub fn projectionHasSpans() bool {
    return call("projectionHasSpans", .{});
}

// ── dsv41_weights ──
pub fn appendStateArrays(gpa: std.mem.Allocator, ev: *std.ArrayList(A), ls: *const LState) anyerror!void {
    return call("appendStateArrays", .{ gpa, ev, ls });
}
pub fn hcExpand(sc: *Scope, fused: bool, x: A, y: A, post: A, comb: A) anyerror!A {
    return call("hcExpand", .{ sc, fused, x, y, post, comb });
}
pub fn hcExpandIntoFixed(sc: *Scope, fused: bool, dst: ?A, x: A, y: A, post: A, comb: A) anyerror!?A {
    return call("hcExpandIntoFixed", .{ sc, fused, dst, x, y, post, comb });
}
pub fn hcPre(sc: *Scope, c: *const Config, fused: bool, hc_mix_nax: bool, x: A, ex: ?HcPrev, cpre: A, hc: *const Hc, norm_w: A) anyerror!HcPre {
    return call("hcPre", .{ sc, c, fused, hc_mix_nax, x, ex, cpre, hc, norm_w });
}

// ── dsv41_kernels queries & helpers ──
pub fn attnSmatOn() bool {
    return callPolicy("attnSmatOn", .{});
}
pub fn attnFusedFits(h: usize, d: usize) bool {
    return call("attnFusedFits", .{ h, d });
}
pub fn attnNaxFits(h: usize, d: usize) bool {
    return call("attnNaxFits", .{ h, d });
}
pub fn attnQtileOn() bool {
    return call("attnQtileOn", .{});
}
pub fn hoistFp4MaxNc() usize {
    return call("hoistFp4MaxNc", .{});
}
pub fn dequantCompFp4GroupFits(d: usize, group: usize) bool {
    return call("dequantCompFp4GroupFits", .{ d, group });
}
pub fn indexSmatOn() bool {
    return callPolicy("indexSmatOn", .{});
}
pub fn indexWideOn() bool {
    return call("indexWideOn", .{});
}
pub fn hcExpandMode() HcExpandMode {
    return call("hcExpandMode", .{});
}
pub fn hcExpandProbed() bool {
    return call("hcExpandProbed", .{});
}
pub fn attnSmatOverridePtr() *?bool {
    return callPolicy("attnSmatOverridePtr", .{});
}
pub fn indexSmatOverridePtr() *?bool {
    return callPolicy("indexSmatOverridePtr", .{});
}
pub fn hcEps(sc: *Scope, rms_eps: f32, hc_eps: f32) anyerror!A {
    return call("hcEps", .{ sc, rms_eps, hc_eps });
}
pub fn globalPickU32Rows(sc: *Scope, gathered: A, rows: usize) anyerror!A {
    return call("globalPickU32Rows", .{ sc, gathered, rows });
}
pub fn localMaxIdxMasked(sc: *Scope, logits: A, vocab_lo: u32, mask: ?A) anyerror!A {
    return call("localMaxIdxMasked", .{ sc, logits, vocab_lo, mask });
}
pub fn markovRow(sc: *Scope, logits: A, head: A, embed: A, prev: A, hout: A, cw: A, k: usize) anyerror!MarkovRowOut {
    return call("markovRow", .{ sc, logits, head, embed, prev, hout, cw, k });
}
pub fn markovRowMasked(sc: *Scope, logits: A, head: A, embed: A, prev: A, hout: A, cw: A, k: usize, mask: A) anyerror!MarkovRowOut {
    return call("markovRowMasked", .{ sc, logits, head, embed, prev, hout, cw, k, mask });
}
pub fn routeSplit(sc: *Scope, logits: A, bias: A, k: usize, norm: bool, scale: f32, z: A, hc: usize, iters: usize, eps: A) anyerror!RouteSplit {
    return call("routeSplit", .{ sc, logits, bias, k, norm, scale, z, hc, iters, eps });
}
pub fn topkIndicesSplit(sc: *Scope, x: A, k: usize, splits: usize) anyerror!A {
    return call("topkIndicesSplit", .{ sc, x, k, splits });
}

// ── dsv41_mla & dsv41_mla_joined ──
pub fn indexStreams() usize {
    return call("indexStreams", .{});
}
pub fn indexStreamTileMin(cfg: *const Config, act: mlx.mlx_dtype) usize {
    return call("indexStreamTileMin", .{ cfg, act });
}
pub fn spIndexAutoMode() bool {
    return call("spIndexAutoMode", .{});
}
pub fn attnFullSpanOn() bool {
    return call("attnFullSpanOn", .{});
}
pub fn dsparkNaxFits(c: *const Config, act: mlx.mlx_dtype, attn_nax: bool, fused: bool) bool {
    return call("dsparkNaxFits", .{ c, act, attn_nax, fused });
}
pub fn attention(sc: *Scope, ctx: AttnCtx, st: *State, li: usize, h: A, p0: usize, sh: *Shared, span: usize, ride: ?RideSplit) anyerror!A {
    return call("attention", .{ sc, ctx, st, li, h, p0, sh, span, ride });
}
pub fn compress(sc: *Scope, ctx: AttnCtx, st: *State, li: usize, x: A, p0: usize, kv_in: A, sh: *Shared, pre_proj: ?[2]A) anyerror!void {
    return call("compress", .{ sc, ctx, st, li, x, p0, kv_in, sh, pre_proj });
}
pub fn warmDedupPipelines(gpa: std.mem.Allocator, s: mlx.mlx_stream, head_dim: usize, act: mlx.mlx_dtype) anyerror!void {
    return call("warmDedupPipelines", .{ gpa, s, head_dim, act });
}
pub fn warmSpanPipelines(gpa: std.mem.Allocator, s: mlx.mlx_stream, spec: WarmSpec) anyerror!void {
    return call("warmSpanPipelines", .{ gpa, s, spec });
}

// ── dsv41_moe ──
pub fn pipeDrain(pc: PipeCtx) anyerror!void {
    return call("pipeDrain", .{pc});
}
pub fn isTightResidency(slots_per_layer: u32, experts: u32) bool {
    return callPolicy("isTightResidency", .{ slots_per_layer, experts });
}
pub fn prefetchRow1OnFor(cache_bias_on: bool, tight_residency: bool) bool {
    return callPolicy("prefetchRow1OnFor", .{ cache_bias_on, tight_residency });
}
pub fn prefetchRow1Early() bool {
    return callPolicy("prefetchRow1Early", .{});
}
pub fn effectivePrefetchLead(base_lead: u8, rows: usize, cache_bias_on: bool, tight_residency: bool) u8 {
    return callPolicy("effectivePrefetchLead", .{ base_lead, rows, cache_bias_on, tight_residency });
}
pub fn engramPackedCols(d: usize, hc: usize, kv_dt: mlx.mlx_dtype, ablated: bool) usize {
    return callPolicy("engramPackedCols", .{ d, hc, kv_dt, ablated });
}
pub fn engramPackLocal(sc: *Scope, ctx: MoeCtx, e: *const EngramLayer, x: A, rows: A, sp: EngramShard) anyerror!A {
    return call("engramPackLocal", .{ sc, ctx, e, x, rows, sp });
}
pub fn engramApply(sc: *Scope, ctx: MoeCtx, e: *const EngramLayer, x: A, rows: A) anyerror!A {
    return call("engramApply", .{ sc, ctx, e, x, rows });
}
pub fn engramWrite(sc: *Scope, ctx: MoeCtx, e: *const EngramLayer, x: A, rows: A, img: A) anyerror!A {
    return call("engramWrite", .{ sc, ctx, e, x, rows, img });
}
pub fn router(sc: *Scope, ctx: MoeCtx, li: usize, h: A, img: A, bos: BosBias, mix: ?*HcMix, queued: bool) anyerror!Routes {
    return call("router", .{ sc, ctx, li, h, img, bos, mix, queued });
}
pub fn stqRoutedEarly(sc: *Scope, dec: exl3.format.Decode, limit: c_int, rb: *const exl3.Ragged, x: A, slots: A, wts: A, sh_op: SharedOp, early: ?*exl3.rate_groups.EarlyPlanes, keep: ?*exl3.rate_groups.Kept) anyerror!A {
    return call("stqRoutedEarly", .{ sc, dec, limit, rb, x, slots, wts, sh_op, early, keep });
}

// ── dsv41_stream ──
pub fn expertBytes(cfg: *const Config) anyerror!u64 {
    return callPolicy("streamExpertBytes", .{cfg});
}
pub fn streamCreate(allocator: std.mem.Allocator, engine: *expert_stream.Engine, cfg: *const Config, act: mlx.mlx_dtype) anyerror!*StreamOpaque {
    return call("streamCreate", .{ allocator, engine, cfg, act });
}
pub fn streamDestroy(allocator: std.mem.Allocator, st: *StreamOpaque) void {
    return call("streamDestroy", .{ allocator, st });
}
pub fn streamHook(st: *StreamOpaque) Experts.Hook {
    return call("streamHook", .{st});
}
pub fn streamEngine(st: *StreamOpaque) *expert_stream.Engine {
    return call("streamEngine", .{st});
}
pub fn streamPin(st: *StreamOpaque, layer: usize) anyerror!void {
    return call("streamPin", .{ st, layer });
}
pub fn streamUnpin(st: *StreamOpaque) void {
    return call("streamUnpin", .{st});
}
pub fn streamPinnedLeases(st: *const StreamOpaque) u64 {
    return call("streamPinnedLeases", .{st});
}
pub fn stqStreamCreate(allocator: std.mem.Allocator, engine: *expert_stream.Engine, cfg: *const Config) anyerror!*StqStreamOpaque {
    return call("stqStreamCreate", .{ allocator, engine, cfg });
}
pub fn stqStreamDestroy(allocator: std.mem.Allocator, st: *StqStreamOpaque) void {
    return call("stqStreamDestroy", .{ allocator, st });
}
pub fn stqStreamHook(st: *StqStreamOpaque) Experts.Hook {
    return call("stqStreamHook", .{st});
}
pub fn stqStreamEngine(st: *const StqStreamOpaque) *expert_stream.Engine {
    return call("stqStreamEngine", .{st});
}
pub fn stqStreamWarmDecodeFallback(st: *StqStreamOpaque, mdl: *Model) anyerror!void {
    return call("stqStreamWarmDecodeFallback", .{ st, mdl });
}
pub fn stqStreamWarmSplit(st: *StqStreamOpaque, mdl: *Model, width: usize) anyerror!void {
    return call("stqStreamWarmSplit", .{ st, mdl, width });
}
pub fn stqStreamHasBorrow(st: *const StqStreamOpaque) bool {
    return call("stqStreamHasBorrow", .{st});
}
pub fn stqStreamBeginVerifyRows(st: *StqStreamOpaque, rows: usize, row_surv: []const f32) void {
    return call("stqStreamBeginVerifyRows", .{ st, rows, row_surv });
}
pub fn stqStreamEndVerifyRows(st: *StqStreamOpaque) usize {
    return call("stqStreamEndVerifyRows", .{st});
}
