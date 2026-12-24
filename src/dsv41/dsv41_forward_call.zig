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
const expert_stream = @import("../expert_stream.zig");
const round_meter = @import("../round_meter.zig");
const ablation = @import("../ablation.zig");
const unit_call = @import("../unit_call.zig");
const cfg_mod = @import("dsv41_config.zig");
const sc_mod = @import("dsv41_scope.zig");
const store_mod = @import("dsv41_store.zig");
const types = @import("dsv41_types.zig");
pub const loop_mod = types.loop_mod;
pub const lora_mod = types.lora_mod;

const A = sc_mod.A;
const S = sc_mod.S;
const Scope = sc_mod.Scope;
const Config = cfg_mod.Config;
const State = store_mod.State;
const Slot = store_mod.Slot;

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
pub const force_tp_microbatch_for_test = &types.force_tp_microbatch_for_test;
pub const tp_microbatch_min_rows_for_test = &types.tp_microbatch_min_rows_for_test;
pub const tp_sp_sim_for_test = &types.tp_sp_sim_for_test;
pub const markov_head_gathers_for_test = &types.markov_head_gathers_for_test;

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
    pub const attachLoopWithFolded = fn (*Model, *const loop_mod.Loaded, usize, ?[]const u8, ?[]const u8, loop_mod.LoopSpec) anyerror!void;
    pub const setLoopParams = fn (*Model, usize, f32, loop_mod.CdRef, f32, loop_mod.LoopKvMode, loop_mod.LoopRouteReuse) anyerror!void;
    pub const microbatchSplit = fn (*const Model, usize, usize, usize) ?usize;
    pub const passLayer = fn (*Model, *Pass, usize) anyerror!void;
    pub const finishPass = fn (*Model, *Pass, Want) anyerror!A;
    pub const extendSpan = fn (*Model, []const u32, Want, usize) anyerror!A;
    pub const extendVision = fn (*Model, []const u32, Want, usize, ?VisionRows) anyerror!A;
    pub const extendAhead = fn (*Model, []const u32, Want, usize, ?VisionRows, []const u32) anyerror!A;
    pub const dsparkCalibrate = fn (*Model, []const u32, A, []const usize) anyerror!void;
    pub const prefetchEngram = fn (*Model, *Pass) anyerror!void;
    pub const warmDraftEngram = fn (*Model, *const State, u32) void;

    // dsv41_forward
    pub const extendRows = fn (*Model, []const Seg) anyerror!A;
    pub const joinedUndoWidth = fn (usize, usize, usize) usize;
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

    // dsv41_snapshot
    pub const slotCount = fn (*const Model) usize;
    pub const captureState = fn (*Model, []Slot) anyerror!void;
    pub const captureStateOmittingOffloadComp = fn (*Model, []Slot) anyerror!void;
    pub const captureStateShared = fn (*Model, []Slot) anyerror!void;
    pub const freeSlot = fn (*Slot) void;
    pub const restoreStateWithDspark = fn (*Model, []const Slot, bool, usize, []const u32) anyerror!void;
    pub const restoreBegin = fn (*Model, usize) anyerror!void;
    pub const restoreDest = fn (*Model, usize, u1, usize, mlx.mlx_dtype, []const c_int) anyerror![]u8;
    pub const restoreEnd = fn (*Model, usize, []const u32, []const [2]usize) anyerror!void;
    pub const packRestoredState = fn (std.mem.Allocator, *Model, *const State) anyerror![]u8;
    pub const packState = fn (std.mem.Allocator, *Model, *const State, bool) anyerror![]u8;
    pub const unpackRestoredState = fn (*Model, usize, usize, []const u32, []const u8) anyerror!void;
    pub const storesExceed = fn (*const Model, usize) bool;
    pub const rollbackState = fn (*Model, []const Slot, usize, []const u32) anyerror!void;
    pub const captureLiveShared = fn (*Model, []const Slot, usize, []Slot) anyerror!void;

    // dsv41_mode
    pub const dsparkSharded = fn (*const Model) bool;
    pub const rebindTpMode = fn (*Model, u32, u32) anyerror!void;
    pub const pushLocalFullWidth = fn (*Model) anyerror!LocalWidth;
    pub const prewarmAdaptivePsos = fn (*Model) anyerror!void;

    // dsv41_macro
    pub const macroChunkMaxFor = fn (*const trunk_mod.Trunk, *const trunk_mod.ForwardCtx, usize) usize;
    pub const macroCanRun = fn (*const Model, usize, ?VisionRows, ?*expert_stream.Engine) bool;
    pub const macroRunWithAhead = fn (*Model, []const u32, ?VisionRows, ?Want, *expert_stream.Engine, []const u32) anyerror!A;

    // dsv41_packed_prefill
    pub const packedMaxTokens = fn (*const trunk_mod.Trunk) usize;
    pub const packedSupported = fn (*const trunk_mod.Trunk) bool;
    pub const packedForwardPrefillRows = fn (*trunk_mod.Trunk, []const A, []const *trunk_mod.ForwardCtx, []const *model_handle.PrefilledRow) anyerror!void;

    // dsv41_warm
    pub const warmKernelsFor = fn (*Model, WarmScope) anyerror!void;
    pub const warmLentRoutes = fn (*Model) anyerror!void;
    pub const warmOwnGreedyHead = fn (*Model) anyerror!void;
    pub const warmBudget = fn (*const Model, usize) anyerror!void;

    // dsv41_projection
    pub const dropSide = fn (u1) void;
    pub const warmDirection = fn (mlx.mlx_stream, ablation.Active) anyerror!void;

    // dsv41_kernels queries
    pub const attnFusedFits = fn (usize, usize) bool;
    pub const attnNaxFits = fn (usize, usize) bool;
    pub const attnQtileOn = fn () bool;
    pub const hoistFp4MaxNc = fn () usize;
    pub const dequantCompFp4GroupFits = fn (usize, usize) bool;
    pub const indexWideOn = fn () bool;
    pub const hcExpandMode = fn () HcExpandMode;
    pub const hcExpandProbed = fn () bool;

    // dsv41_mla queries
    pub const indexStreams = fn () usize;
    pub const indexStreamTileMin = fn (*const Config, mlx.mlx_dtype) usize;
    pub const spIndexAutoMode = fn () bool;
    pub const attnFullSpanOn = fn () bool;
    pub const dsparkNaxFits = fn (*const Config, mlx.mlx_dtype, bool, bool) bool;

    // dsv41_moe
    pub const pipeDrain = fn (PipeCtx) anyerror!void;
    pub const engramPackLocal = fn (*Scope, MoeCtx, *const EngramLayer, A, A, EngramShard) anyerror!A;
    pub const engramApply = fn (*Scope, MoeCtx, *const EngramLayer, A, A) anyerror!A;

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
pub fn attachLoop(m: *Model, ex: *const loop_mod.Loaded, depth: usize) anyerror!void {
    return attachLoopWithFolded(m, ex, depth, null, null, .{});
}
pub fn attachLoopWithFolded(m: *Model, ex: *const loop_mod.Loaded, depth: usize, loop_dir: ?[]const u8, pack_dir: ?[]const u8, spec: loop_mod.LoopSpec) anyerror!void {
    return call("attachLoopWithFolded", .{ m, ex, depth, loop_dir, pack_dir, spec });
}
pub fn setLoopParams(m: *Model, depth: usize, cd_omega: f32, cd_ref: loop_mod.CdRef, exit_cos: f32, kv_mode: loop_mod.LoopKvMode, route_reuse: loop_mod.LoopRouteReuse) anyerror!void {
    return call("setLoopParams", .{ m, depth, cd_omega, cd_ref, exit_cos, kv_mode, route_reuse });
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

// ── dsv41_snapshot ──
pub fn slotCount(m: *const Model) usize {
    return call("slotCount", .{m});
}
pub fn captureState(m: *Model, out: []Slot) anyerror!void {
    return call("captureState", .{ m, out });
}
pub fn captureStateOmittingOffloadComp(m: *Model, out: []Slot) anyerror!void {
    return call("captureStateOmittingOffloadComp", .{ m, out });
}
pub fn captureStateShared(m: *Model, out: []Slot) anyerror!void {
    return call("captureStateShared", .{ m, out });
}
pub fn freeSlot(sl: *Slot) void {
    return call("freeSlot", .{sl});
}
pub fn restoreStateWithDspark(m: *Model, slots: []const Slot, saved_has_ds: bool, n: usize, ids: []const u32) anyerror!void {
    return call("restoreStateWithDspark", .{ m, slots, saved_has_ds, n, ids });
}
pub fn restoreBegin(m: *Model, pos: usize) anyerror!void {
    return call("restoreBegin", .{ m, pos });
}
pub fn restoreDest(m: *Model, snap_li: usize, field: u1, row: usize, dtype: mlx.mlx_dtype, shape: []const c_int) anyerror![]u8 {
    return call("restoreDest", .{ m, snap_li, field, row, dtype, shape });
}
pub fn restoreEnd(m: *Model, pos: usize, ids: []const u32, counts: []const [2]usize) anyerror!void {
    return call("restoreEnd", .{ m, pos, ids, counts });
}
pub fn packRestoredState(gpa: std.mem.Allocator, m: *Model, st: *const State) anyerror![]u8 {
    return call("packRestoredState", .{ gpa, m, st });
}
pub fn packState(gpa: std.mem.Allocator, m: *Model, st: *const State, scrub: bool) anyerror![]u8 {
    return call("packState", .{ gpa, m, st, scrub });
}
pub fn unpackRestoredState(m: *Model, pos: usize, goal: usize, hist: []const u32, src: []const u8) anyerror!void {
    return call("unpackRestoredState", .{ m, pos, goal, hist, src });
}
pub fn storesExceed(m: *const Model, reach: usize) bool {
    return call("storesExceed", .{ m, reach });
}
pub fn rollbackState(m: *Model, slots: []const Slot, n: usize, ids: []const u32) anyerror!void {
    return call("rollbackState", .{ m, slots, n, ids });
}
pub fn captureLiveShared(m: *Model, fixed: []const Slot, n: usize, out: []Slot) anyerror!void {
    return call("captureLiveShared", .{ m, fixed, n, out });
}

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

// ── dsv41_macro ──
pub fn chunkMaxFor(xfm: *const trunk_mod.Trunk, ctx: *const trunk_mod.ForwardCtx, base_step: usize) usize {
    return call("macroChunkMaxFor", .{ xfm, ctx, base_step });
}
pub fn canRun(m: *const Model, n: usize, vision: ?VisionRows, engine: ?*expert_stream.Engine) bool {
    return call("macroCanRun", .{ m, n, vision, engine });
}
pub fn runWithAhead(m: *Model, ids: []const u32, vision: ?VisionRows, want_opt: ?Want, engine: *expert_stream.Engine, ahead: []const u32) anyerror!A {
    return call("macroRunWithAhead", .{ m, ids, vision, want_opt, engine, ahead });
}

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

// ── dsv41_warm ──
pub fn warmKernelsFor(m: *Model, scope: WarmScope) anyerror!void {
    return call("warmKernelsFor", .{ m, scope });
}
pub fn warmLentRoutes(m: *Model) anyerror!void {
    return call("warmLentRoutes", .{m});
}
pub fn warmOwnGreedyHead(m: *Model) anyerror!void {
    return call("warmOwnGreedyHead", .{m});
}
pub fn warmBudget(m: *const Model, rows: usize) anyerror!void {
    return call("warmBudget", .{ m, rows });
}

// ── dsv41_projection ──
pub fn dropSide(side: u1) void {
    return call("dropSide", .{side});
}
pub fn warmDirection(s: mlx.mlx_stream, active: ablation.Active) anyerror!void {
    return call("warmDirection", .{ s, active });
}

// ── dsv41_kernels queries ──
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

// ── dsv41_mla queries ──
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
