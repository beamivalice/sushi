//! Type-only C-ABI client for `dsv41_kld_aux.o` (`src/dsv41/kld_aux_unit.zig`).
//!
//! Deliberately imports ONLY leaf/type modules — NEVER `kld_capture.zig`, `dsv41_plan.zig`,
//! `dsv41_encode_plan.zig`, `dsv41_macro.zig`, `dsv41_warm.zig`, or `dsv41_snapshot.zig`.
//!
//! Every signature in `Sigs` is comptime-checked against `kld_aux_exports.fns` via
//! `unit_call.verifySigs`.
const std = @import("std");
const mlx = @import("../tensor.zig");
const model = @import("../model.zig");
const trunk_mod = @import("../trunk.zig");
const expert_stream = @import("../expert_stream_types.zig");
const round_meter = @import("../round_meter.zig");
const kld_mod = @import("../kld.zig");
const loop_spec = @import("../loop_spec.zig");
const manifest = @import("../pipeline_manifest.zig");
const plan_api = @import("../tensor/plan/plan_api.zig");
const plan_host = @import("../tensor/plan/plan_host.zig");
const exl3 = @import("sushi_trellis");
const unit_call = @import("../unit_call.zig");

const sc_mod = @import("dsv41_scope.zig");
const store_mod = @import("dsv41_store.zig");
const types = @import("dsv41_types.zig");
const vision_mod = @import("dsv41_vision.zig");

const A = sc_mod.A;
const State = store_mod.State;
const Slot = store_mod.Slot;

pub const Plans = store_mod.Plans;
pub const BorrowMode = plan_host.arena_host.BorrowMode;
pub const envelope_arch = types.envelope_arch;
pub const verifyMax = types.verifyMax;
pub const Encode = struct {
    tower: *vision_mod.Dsv41Vision,
    max_patches: u64,
};

pub inline fn shared() *types.PlanSharedState {
    return types.plan_state_cell.get();
}

pub inline fn forceAliasForTestPtr() *bool {
    return &shared().force_alias_for_test;
}

const Model = types.Model;
const Request = types.Request;
const VisionRows = types.VisionRows;
const Want = types.Want;
const Seg = types.Seg;
const Draft = types.Draft;
const Heads = types.Heads;
const DraftSample = types.DraftSample;
const Dsv41Vision = vision_mod.Dsv41Vision;

pub const Sigs = struct {
    // kld_capture
    pub const kldRefuse = fn (*const model.ModelConfig, kld_mod.Options) anyerror!void;
    pub const kldBeforeLoad = fn (*model.ModelConfig, kld_mod.Options) anyerror!void;
    pub const kldSetLoopArm = fn (std.mem.Allocator, *trunk_mod.Trunk, *model.ModelConfig, loop_spec.SweepArm) anyerror!void;
    pub const kldAccepts = fn (*const model.ModelConfig, kld_mod.Options) anyerror!bool;
    pub const kldTryRun = fn (std.mem.Allocator, std.Io, kld_mod.Options, *kld_mod.Out) anyerror!bool;

    // dsv41_plan
    pub const envelopeKeyFor = fn (manifest.Key, *const Model, ?*const expert_stream.Engine, usize, usize, usize, bool, bool, u64, bool) [32]u8;
    pub const restoreFromEnvelope = fn (*Model, std.mem.Allocator, usize, usize, plan_host.sample_arena.Masks, *const manifest.LoadedPlanEnvelope) anyerror!*Plans;
    pub const record = fn (*Model, std.mem.Allocator, usize, usize, usize) anyerror!*Plans;
    pub const recordEncode = fn (*Plans, *Dsv41Vision, u64) anyerror!void;
    pub const regionAt = fn (*Model, *Plans, usize) anyerror!plan_api.region.Need;
    pub const followerMediaCapacity = fn (*const Model, *const Plans, usize) usize;
    pub const aliasEngineForServing = fn (?*expert_stream.Engine) ?*expert_stream.Engine;
    pub const makeArenaWithBorrowBudget = fn (*Model, *Plans, ?*expert_stream.Engine, BorrowMode) anyerror!void;
    pub const saveEnvelope = fn (*Plans) void;
    pub const ensureSpecFixed = fn (*Model) anyerror!void;
    pub const makeGroupPipelines = fn (*Model, std.mem.Allocator) anyerror!bool;
    pub const makeWarmPipelines = fn (*Model, std.mem.Allocator, usize, usize, ?*const expert_stream.Engine) anyerror!bool;
    pub const dryWarmWidePlans = fn (*Model, *Plans, []const [2]usize, usize) anyerror!void;
    pub const moeI8Bm32WarmEdges = fn (usize, u32, c_int, exl3.device.Class) [2]usize;
    pub const wideState = fn (*Model, []const u32, ?VisionRows, []const u32) anyerror!void;
    pub const wideAhead = fn (*Model, []const u32, Want, ?VisionRows, []const u32) anyerror!A;
    pub const run = fn (*Model, []const u32, Want, ?VisionRows) anyerror!A;
    pub const runJoined = fn (*Model, []const Seg, bool, []A) anyerror!void;
    pub const runDraftBatch = fn (*Model, []const *Request, []const u32, []const u32, []Draft) anyerror!void;
    pub const runFinishVerifyJoined = fn (*Model, []const *Request, []const usize) anyerror!void;
    pub const runDraft = fn (*Model, u32, Heads, ?u32, ?*round_meter.RoundMeter) anyerror!Draft;
    pub const runDraftSampled = fn (*Model, u32, ?u32, DraftSample, ?*round_meter.RoundMeter) anyerror!Draft;
    pub const runVerify = fn (*Model, []const u32) anyerror!A;
    pub const runFinishVerify = fn (*Model, usize) anyerror!void;
    pub const groupPlanned = fn (*const Model) bool;
    pub const groupVerifyMax = fn (*const Model) usize;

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

    // dsv41_macro
    pub const macroChunkMaxFor = fn (*const trunk_mod.Trunk, *const trunk_mod.ForwardCtx, usize) usize;
    pub const macroCanRun = fn (*const Model, usize, ?VisionRows, ?*expert_stream.Engine) bool;
    pub const macroRunWithAhead = fn (*Model, []const u32, ?VisionRows, ?Want, *expert_stream.Engine, []const u32) anyerror!A;
};

inline fn call(comptime name: []const u8, args: std.meta.ArgsTuple(@field(Sigs, name))) @typeInfo(@field(Sigs, name)).@"fn".return_type.? {
    return unit_call.callTyped("sushi_dsv41_kld_aux_" ++ name, @field(Sigs, name), args);
}

// ── kld_capture ──
pub fn kldRefuse(config: *const model.ModelConfig, opts: kld_mod.Options) anyerror!void {
    return call("kldRefuse", .{ config, opts });
}
pub fn kldBeforeLoad(config: *model.ModelConfig, opts: kld_mod.Options) anyerror!void {
    return call("kldBeforeLoad", .{ config, opts });
}
pub fn kldSetLoopArm(allocator: std.mem.Allocator, xfm: *trunk_mod.Trunk, config: *model.ModelConfig, arm: loop_spec.SweepArm) anyerror!void {
    return call("kldSetLoopArm", .{ allocator, xfm, config, arm });
}
pub fn kldAccepts(cfg: *const model.ModelConfig, opts: kld_mod.Options) anyerror!bool {
    return call("kldAccepts", .{ cfg, opts });
}
pub fn kldTryRun(a: std.mem.Allocator, io: std.Io, opts: kld_mod.Options, out: *kld_mod.Out) anyerror!bool {
    return call("kldTryRun", .{ a, io, opts, out });
}

// ── dsv41_plan ──
pub fn envelopeKeyFor(
    manifest_key: manifest.Key,
    m: *const Model,
    engine: ?*const expert_stream.Engine,
    reach: usize,
    chunk_max: usize,
    joined: usize,
    has_encode: bool,
    vision_quantized: bool,
    max_patches: u64,
    has_suppress: bool,
) [32]u8 {
    return call("envelopeKeyFor", .{ manifest_key, m, engine, reach, chunk_max, joined, has_encode, vision_quantized, max_patches, has_suppress });
}
pub fn restoreFromEnvelope(
    m: *Model,
    gpa: std.mem.Allocator,
    reach: usize,
    joined: usize,
    masks: plan_host.sample_arena.Masks,
    env: *const manifest.LoadedPlanEnvelope,
) anyerror!*Plans {
    return call("restoreFromEnvelope", .{ m, gpa, reach, joined, masks, env });
}
pub fn record(m: *Model, gpa: std.mem.Allocator, reach: usize, chunk_max: usize, joined: usize) anyerror!*Plans {
    return call("record", .{ m, gpa, reach, chunk_max, joined });
}
pub fn recordEncode(p: *Plans, encode: Encode) anyerror!void {
    return call("recordEncode", .{ p, encode.tower, encode.max_patches });
}
pub fn regionAt(m: *Model, p: *Plans, rows: usize) anyerror!plan_api.region.Need {
    return call("regionAt", .{ m, p, rows });
}
pub fn followerMediaCapacity(m: *const Model, p: *const Plans, chunk: usize) usize {
    return call("followerMediaCapacity", .{ m, p, chunk });
}
pub fn aliasEngineForServing(engine: ?*expert_stream.Engine) ?*expert_stream.Engine {
    return call("aliasEngineForServing", .{engine});
}
pub fn makeArenaWithBorrowBudget(m: *Model, p: *Plans, engine: ?*expert_stream.Engine, mode: BorrowMode) anyerror!void {
    return call("makeArenaWithBorrowBudget", .{ m, p, engine, mode });
}
pub fn saveEnvelope(p: *Plans) void {
    return call("saveEnvelope", .{p});
}
pub fn ensureSpecFixed(m: *Model) anyerror!void {
    return call("ensureSpecFixed", .{m});
}
pub fn makeGroupPipelines(m: *Model, gpa: std.mem.Allocator) anyerror!bool {
    return call("makeGroupPipelines", .{ m, gpa });
}
pub fn makeWarmPipelines(m: *Model, gpa: std.mem.Allocator, chunk: usize, beside: usize, eng: ?*const expert_stream.Engine) anyerror!bool {
    return call("makeWarmPipelines", .{ m, gpa, chunk, beside, eng });
}
pub fn dryWarmWidePlans(m: *Model, p: *Plans, plans: []const [2]usize, eff_width: usize) anyerror!void {
    return call("dryWarmWidePlans", .{ m, p, plans, eff_width });
}
pub fn moeI8Bm32WarmEdges(max_rows: usize, experts: u32, topk: c_int, class: exl3.device.Class) [2]usize {
    return call("moeI8Bm32WarmEdges", .{ max_rows, experts, topk, class });
}
pub fn wideState(m: *Model, ids: []const u32, vision: ?VisionRows, ahead: []const u32) anyerror!void {
    return call("wideState", .{ m, ids, vision, ahead });
}
pub fn wideAhead(m: *Model, ids: []const u32, want: Want, vision: ?VisionRows, ahead: []const u32) anyerror!A {
    return call("wideAhead", .{ m, ids, want, vision, ahead });
}
pub fn run(m: *Model, ids: []const u32, want: Want, vision: ?VisionRows) anyerror!A {
    return call("run", .{ m, ids, want, vision });
}
pub fn runJoined(m: *Model, segs: []const Seg, lazy_head: bool, out_views: []A) anyerror!void {
    return call("runJoined", .{ m, segs, lazy_head, out_views });
}
pub fn runDraftBatch(m: *Model, reqs: []const *Request, t1s: []const u32, widths: []const u32, out: []Draft) anyerror!void {
    return call("runDraftBatch", .{ m, reqs, t1s, widths, out });
}
pub fn runFinishVerifyJoined(m: *Model, reqs: []const *Request, accepteds: []const usize) anyerror!void {
    return call("runFinishVerifyJoined", .{ m, reqs, accepteds });
}
pub fn runDraft(m: *Model, t1: u32, heads_wanted: Heads, limit: ?u32, meter: ?*round_meter.RoundMeter) anyerror!Draft {
    return call("runDraft", .{ m, t1, heads_wanted, limit, meter });
}
pub fn runDraftSampled(m: *Model, t1: u32, limit: ?u32, draft_sample: DraftSample, meter: ?*round_meter.RoundMeter) anyerror!Draft {
    return call("runDraftSampled", .{ m, t1, limit, draft_sample, meter });
}
pub fn runVerify(m: *Model, ids: []const u32) anyerror!A {
    return call("runVerify", .{ m, ids });
}
pub fn runFinishVerify(m: *Model, accepted: usize) anyerror!void {
    return call("runFinishVerify", .{ m, accepted });
}
pub fn groupPlanned(m: *const Model) bool {
    return call("groupPlanned", .{m});
}
pub fn groupVerifyMax(m: *const Model) usize {
    return call("groupVerifyMax", .{m});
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
