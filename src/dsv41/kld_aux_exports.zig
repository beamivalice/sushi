//! Exported C-ABI entrypoints for `dsv41_kld_aux.o` (`src/dsv41/kld_aux_unit.zig`).
//!
//! Comptime-verified against `dsv41_kld_aux_call.Sigs` via `unit_call.verifySigs`.
//! Linked as hidden symbols from `dsv41_kld_aux.o` under `-Dunits=true`, and exported directly
//! from `src/arch/registry.zig` under `-Dunits=false` and GPU tests.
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
const shared_cell = @import("../shared_cell.zig");
const io_util = @import("../io_util.zig");
const unit_call = @import("../unit_call.zig");

const sc_mod = @import("dsv41_scope.zig");
const store_mod = @import("dsv41_store.zig");
const types = @import("dsv41_types.zig");
const kld_aux_call = @import("dsv41_kld_aux_call.zig");

const kld_capture = @import("kld_capture.zig");
const dsv41_plan = @import("dsv41_plan.zig");
const dsv41_vision = @import("dsv41_vision.zig");
const dsv41_snapshot = @import("dsv41_snapshot.zig");
const dsv41_macro = @import("dsv41_macro.zig");

const A = sc_mod.A;
const State = store_mod.State;
const Slot = store_mod.Slot;
const Plans = store_mod.Plans;
const BorrowMode = plan_host.arena_host.BorrowMode;
const Model = types.Model;
const Request = types.Request;
const VisionRows = types.VisionRows;
const Want = types.Want;
const Seg = types.Seg;
const Draft = types.Draft;
const Heads = types.Heads;
const DraftSample = types.DraftSample;
const Dsv41Vision = dsv41_vision.Dsv41Vision;

pub const dsv41_kld_aux_cells = .{
    types.plan_state_cell,
};

pub const fns = struct {
    // ── kld_capture ──
    pub fn kldRefuse(config: *const model.ModelConfig, opts: kld_mod.Options) anyerror!void {
        shared_cell.keepAll(dsv41_kld_aux_cells);
        return kld_capture.refuse(config, opts);
    }
    pub fn kldBeforeLoad(config: *model.ModelConfig, opts: kld_mod.Options) anyerror!void {
        return kld_capture.beforeLoad(config, opts);
    }
    pub fn kldSetLoopArm(allocator: std.mem.Allocator, xfm: *trunk_mod.Trunk, config: *model.ModelConfig, arm: loop_spec.SweepArm) anyerror!void {
        return kld_capture.setLoopArm(allocator, xfm, config, arm);
    }
    pub fn kldAccepts(cfg: *const model.ModelConfig, opts: kld_mod.Options) anyerror!bool {
        return kld_capture.accepts(cfg, opts);
    }
    pub fn kldTryRun(a: std.mem.Allocator, io: std.Io, opts: kld_mod.Options, out: *kld_mod.Out) anyerror!bool {
        return kld_capture.tryRun(a, io_util.local(io), opts, out);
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
        shared_cell.keepAll(dsv41_kld_aux_cells);
        return dsv41_plan.envelopeKeyFor(manifest_key, m, engine, reach, chunk_max, joined, has_encode, vision_quantized, max_patches, has_suppress);
    }
    pub fn restoreFromEnvelope(
        m: *Model,
        gpa: std.mem.Allocator,
        reach: usize,
        joined: usize,
        masks: plan_host.sample_arena.Masks,
        env: *const manifest.LoadedPlanEnvelope,
    ) anyerror!*Plans {
        return dsv41_plan.restoreFromEnvelope(m, gpa, reach, joined, masks, env);
    }
    pub fn record(m: *Model, gpa: std.mem.Allocator, reach: usize, chunk_max: usize, joined: usize) anyerror!*Plans {
        shared_cell.keepAll(dsv41_kld_aux_cells);
        return dsv41_plan.record(m, gpa, reach, chunk_max, joined);
    }
    pub fn recordEncode(p: *Plans, tower: *Dsv41Vision, max_patches: u64) anyerror!void {
        return dsv41_plan.recordEncode(p, .{ .tower = tower, .max_patches = max_patches });
    }
    pub fn regionAt(m: *Model, p: *Plans, rows: usize) anyerror!plan_api.region.Need {
        return dsv41_plan.regionAt(m, p, rows);
    }
    pub fn followerMediaCapacity(m: *const Model, p: *const Plans, chunk: usize) usize {
        return dsv41_plan.followerMediaCapacity(m, p, chunk);
    }
    pub fn aliasEngineForServing(engine: ?*expert_stream.Engine) ?*expert_stream.Engine {
        return dsv41_plan.aliasEngineForServing(engine);
    }
    pub fn makeArenaWithBorrowBudget(m: *Model, p: *Plans, engine: ?*expert_stream.Engine, mode: BorrowMode) anyerror!void {
        return dsv41_plan.makeArenaWithBorrowBudget(m, p, engine, mode);
    }
    pub fn saveEnvelope(p: *Plans) void {
        dsv41_plan.saveEnvelope(p);
    }
    pub fn ensureSpecFixed(m: *Model) anyerror!void {
        return dsv41_plan.ensureSpecFixed(m);
    }
    pub fn makeGroupPipelines(m: *Model, gpa: std.mem.Allocator) anyerror!bool {
        return dsv41_plan.makeGroupPipelines(m, gpa);
    }
    pub fn makeWarmPipelines(m: *Model, gpa: std.mem.Allocator, chunk: usize, beside: usize, eng: ?*const expert_stream.Engine) anyerror!bool {
        return dsv41_plan.makeWarmPipelines(m, gpa, chunk, beside, eng);
    }
    pub fn dryWarmWidePlans(m: *Model, p: *Plans, plans: []const [2]usize, eff_width: usize) anyerror!void {
        return dsv41_plan.dryWarmWidePlans(m, p, plans, eff_width);
    }
    pub fn moeI8Bm32WarmEdges(max_rows: usize, experts: u32, topk: c_int, class: exl3.device.Class) [2]usize {
        return dsv41_plan.moeI8Bm32WarmEdges(max_rows, experts, topk, class);
    }
    pub fn wideState(m: *Model, ids: []const u32, vision: ?VisionRows, ahead: []const u32) anyerror!void {
        return dsv41_plan.wideState(m, ids, vision, ahead);
    }
    pub fn wideAhead(m: *Model, ids: []const u32, want: Want, vision: ?VisionRows, ahead: []const u32) anyerror!A {
        return dsv41_plan.wideAhead(m, ids, want, vision, ahead);
    }
    pub fn run(m: *Model, ids: []const u32, want: Want, vision: ?VisionRows) anyerror!A {
        return dsv41_plan.run(m, ids, want, vision);
    }
    pub fn runJoined(m: *Model, segs: []const Seg, lazy_head: bool, out_views: []A) anyerror!void {
        return dsv41_plan.runJoined(m, segs, lazy_head, out_views);
    }
    pub fn runDraftBatch(m: *Model, reqs: []const *Request, t1s: []const u32, widths: []const u32, out: []Draft) anyerror!void {
        return dsv41_plan.runDraftBatch(m, reqs, t1s, widths, out);
    }
    pub fn runFinishVerifyJoined(m: *Model, reqs: []const *Request, accepteds: []const usize) anyerror!void {
        return dsv41_plan.runFinishVerifyJoined(m, reqs, accepteds);
    }
    pub fn runDraft(m: *Model, t1: u32, heads_wanted: Heads, limit: ?u32, meter: ?*round_meter.RoundMeter) anyerror!Draft {
        return dsv41_plan.runDraft(m, t1, heads_wanted, limit, meter);
    }
    pub fn runDraftSampled(m: *Model, t1: u32, limit: ?u32, draft_sample: DraftSample, meter: ?*round_meter.RoundMeter) anyerror!Draft {
        return dsv41_plan.runDraftSampled(m, t1, limit, draft_sample, meter);
    }
    pub fn runVerify(m: *Model, ids: []const u32) anyerror!A {
        return dsv41_plan.runVerify(m, ids);
    }
    pub fn runFinishVerify(m: *Model, accepted: usize) anyerror!void {
        return dsv41_plan.runFinishVerify(m, accepted);
    }
    pub fn groupPlanned(m: *const Model) bool {
        return dsv41_plan.groupPlanned(m);
    }
    pub fn groupVerifyMax(m: *const Model) usize {
        return dsv41_plan.groupVerifyMax(m);
    }

    // ── dsv41_snapshot ──
    pub fn slotCount(m: *const Model) usize {
        return dsv41_snapshot.slotCount(m);
    }
    pub fn captureState(m: *Model, out: []Slot) anyerror!void {
        return dsv41_snapshot.captureState(m, out);
    }
    pub fn captureStateOmittingOffloadComp(m: *Model, out: []Slot) anyerror!void {
        return dsv41_snapshot.captureStateOmittingOffloadComp(m, out);
    }
    pub fn captureStateShared(m: *Model, out: []Slot) anyerror!void {
        return dsv41_snapshot.captureStateShared(m, out);
    }
    pub fn freeSlot(sl: *Slot) void {
        dsv41_snapshot.freeSlot(sl);
    }
    pub fn restoreStateWithDspark(m: *Model, slots: []const Slot, saved_has_ds: bool, n: usize, ids: []const u32) anyerror!void {
        return dsv41_snapshot.restoreStateWithDspark(m, slots, saved_has_ds, n, ids);
    }
    pub fn restoreBegin(m: *Model, pos: usize) anyerror!void {
        return dsv41_snapshot.restoreBegin(m, pos);
    }
    pub fn restoreDest(m: *Model, snap_li: usize, field: u1, row: usize, dtype: mlx.mlx_dtype, shape: []const c_int) anyerror![]u8 {
        return dsv41_snapshot.restoreDest(m, snap_li, field, row, dtype, shape);
    }
    pub fn restoreEnd(m: *Model, pos: usize, ids: []const u32, counts: []const [2]usize) anyerror!void {
        return dsv41_snapshot.restoreEnd(m, pos, ids, counts);
    }
    pub fn packRestoredState(gpa: std.mem.Allocator, m: *Model, st: *const State) anyerror![]u8 {
        return dsv41_snapshot.packRestoredState(gpa, m, st);
    }
    pub fn packState(gpa: std.mem.Allocator, m: *Model, st: *const State, scrub: bool) anyerror![]u8 {
        return dsv41_snapshot.packState(gpa, m, st, scrub);
    }
    pub fn unpackRestoredState(m: *Model, pos: usize, goal: usize, hist: []const u32, src: []const u8) anyerror!void {
        return dsv41_snapshot.unpackRestoredState(m, pos, goal, hist, src);
    }
    pub fn storesExceed(m: *const Model, reach: usize) bool {
        return dsv41_snapshot.storesExceed(m, reach);
    }
    pub fn rollbackState(m: *Model, slots: []const Slot, n: usize, ids: []const u32) anyerror!void {
        return dsv41_snapshot.rollbackState(m, slots, n, ids);
    }
    pub fn captureLiveShared(m: *Model, fixed: []const Slot, n: usize, out: []Slot) anyerror!void {
        return dsv41_snapshot.captureLiveShared(m, fixed, n, out);
    }

    // ── dsv41_macro ──
    pub fn macroChunkMaxFor(xfm: *const trunk_mod.Trunk, ctx: *const trunk_mod.ForwardCtx, base_step: usize) usize {
        return dsv41_macro.chunkMaxFor(xfm, ctx, base_step);
    }
    pub fn macroCanRun(m: *const Model, n: usize, vision: ?VisionRows, engine: ?*expert_stream.Engine) bool {
        return dsv41_macro.canRun(m, n, vision, engine);
    }
    pub fn macroRunWithAhead(m: *Model, ids: []const u32, vision: ?VisionRows, want_opt: ?Want, engine: *expert_stream.Engine, ahead: []const u32) anyerror!A {
        return dsv41_macro.runWithAhead(m, ids, vision, want_opt, engine, ahead);
    }
};

pub fn exportAll() void {
    comptime {
        shared_cell.validateRegistry(dsv41_kld_aux_cells);
        unit_call.verifySigs(kld_aux_call.Sigs, fns);
        unit_call.exportAll("sushi_dsv41_kld_aux_", fns);
    }
}
