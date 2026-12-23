//! Exported C-ABI entrypoints for `dsv41_forward.o` (`src/dsv41/forward_unit.zig`).
//!
//! Comptime-verified against `dsv41_forward_call.Sigs` via `unit_call.verifySigs`.
//! Linked as hidden symbols from `dsv41_forward.o` under `-Dunits=true`, and exported directly
//! from `src/arch/registry.zig` under `-Dunits=false` and GPU tests.
const std = @import("std");
const mlx = @import("../tensor.zig");
const log = @import("../log.zig");
const model_weights = @import("../model_weights.zig");
const trunk_mod = @import("../trunk.zig");
const model_handle = @import("../model_handle.zig");
const expert_stream = @import("../expert_stream_types.zig");
const round_meter = @import("../round_meter.zig");
const ablation = @import("../ablation.zig");
const shared_cell = @import("../shared_cell.zig");
const unit_call = @import("../unit_call.zig");

const cfg_mod = @import("dsv41_config.zig");
const sc_mod = @import("dsv41_scope.zig");
const store_mod = @import("dsv41_store.zig");
const loop_mod = @import("dsv41_loop.zig");
const types = @import("dsv41_types.zig");
const fwd_call = @import("dsv41_forward_call.zig");
const policy_exports = @import("forward_host_policy_exports.zig");

const dsv41_kernels = @import("dsv41_kernels.zig");
const dsv41_mla = @import("dsv41_mla.zig");
const dsv41_moe = @import("dsv41_moe.zig");
const dsv41_model = @import("dsv41_model.zig");
const dsv41_forward = @import("dsv41_forward.zig");
const dsv41_snapshot = @import("dsv41_snapshot.zig");
const dsv41_mode = @import("dsv41_mode.zig");
const dsv41_macro = @import("dsv41_macro.zig");
const dsv41_packed_prefill = @import("dsv41_packed_prefill.zig");
const dsv41_warm = @import("dsv41_warm.zig");
const dsv41_projection = @import("dsv41_projection.zig");
const dsv41_stream = @import("dsv41_stream.zig");

const A = sc_mod.A;
const S = sc_mod.S;
const Scope = sc_mod.Scope;
const Config = cfg_mod.Config;
const State = store_mod.State;
const Slot = store_mod.Slot;

const Model = types.Model;
const Request = types.Request;
const Pass = types.Pass;
const Lent = types.Lent;
const VisionRows = types.VisionRows;
const Want = types.Want;
const Opts = types.Opts;
const Experts = types.Experts;
const EngramLayer = types.EngramLayer;
const Seg = types.Seg;
const Draft = types.Draft;
const Heads = types.Heads;
const DraftSample = types.DraftSample;
const LocalWidth = types.LocalWidth;
const WarmScope = types.WarmScope;
const MoeCtx = types.MoeCtx;
const PipeCtx = types.PipeCtx;
const EngramShard = types.EngramShard;
const HcExpandMode = types.HcExpandMode;
const StreamOpaque = types.StreamOpaque;
const StqStreamOpaque = types.StqStreamOpaque;

pub const dsv41_forward_cells = .{
    types.state_ids_cell,
    types.dry_skip_greedy_choose_tls,
    dsv41_projection.spans_tls,
    store_mod.state_cell,
    dsv41_mla.state_cell,
    dsv41_moe.state_cell,
    types.weights_state_cell,
    types.kernels_state_cell,
};

pub const fns = struct {
    // ── Core hooks used by `dsv41_types.zig` methods ──
    pub fn modelDeinit(m: *Model) void {
        shared_cell.keepAll(dsv41_forward_cells);
        dsv41_model.deinitModel(m);
    }

    pub fn drainQuietly(m: *Model, msg: ?[]const u8) void {
        const had = mlx.errorPending();
        defer mlx.dropLatchedErrorUnless(had);
        dsv41_moe.pipeDrain(m.pipeCtx()) catch |e| if (msg) |raw| {
            const prefix = if (std.mem.endsWith(u8, raw, "{s}\n")) raw[0 .. raw.len - 4] else raw;
            log.warn("{s}{s}\n", .{ prefix, @errorName(e) });
        };
    }

    pub fn endLocalFullWidth(m: *Model, prior: usize, prior_local: bool) void {
        dsv41_mode.endLocalFullWidth(m, prior, prior_local);
    }

    // ── dsv41_model ──
    pub fn init(gpa: std.mem.Allocator, cfg: Config, weights: *model_weights.Weights, dir_path: []const u8, s: S, opts: Opts) anyerror!*Model {
        shared_cell.keepAll(dsv41_forward_cells);
        return dsv41_model.init(gpa, cfg, weights, dir_path, s, opts);
    }
    pub fn logMemory(m: *const Model) void {
        dsv41_model.logMemory(m);
    }
    pub fn newState(m: *const Model) anyerror!State {
        return dsv41_model.newState(m);
    }
    pub fn setSeats(m: *Model, n: usize) anyerror!void {
        return dsv41_model.setSeats(m, n);
    }
    pub fn takeSeat(m: *Model, r: *Request, i: usize) void {
        dsv41_model.takeSeat(m, r, i);
    }
    pub fn dropSeat(m: *Model, i: usize) void {
        dsv41_model.dropSeat(m, i);
    }
    pub fn bind(m: *Model, r: *Request) anyerror!void {
        return dsv41_model.bind(m, r);
    }
    pub fn unbindRows(m: *Model, was: ?*Request) void {
        dsv41_model.unbindRows(m, was);
    }
    pub fn lend(m: *Model, r: *Request) Lent {
        return dsv41_model.lend(m, r);
    }
    pub fn lendOwn(m: *Model) Lent {
        return dsv41_model.lendOwn(m);
    }
    pub fn enterForward(m: *Model, r: ?*Request) anyerror!Lent {
        return dsv41_model.enterForward(m, r);
    }
    pub fn lendFor(m: *Model, r: ?*Request) ?Lent {
        return dsv41_model.lendFor(m, r);
    }
    pub fn checkLent(m: *const Model) anyerror!void {
        return dsv41_model.checkLent(m);
    }
    pub fn liveSlot(m: *Model) anyerror!*?State {
        return dsv41_model.liveSlot(m);
    }
    pub fn reserveFor(m: *Model, reach: usize) anyerror!void {
        return dsv41_model.reserveFor(m, reach);
    }
    pub fn reserveNew(m: *Model, reach: usize) anyerror!void {
        return dsv41_model.reserveNew(m, reach);
    }
    pub fn prepareUnboundForward(m: *Model, n: usize) anyerror!void {
        return dsv41_model.prepareUnboundForward(m, n);
    }
    pub fn bindRequest(m: *Model, end: usize, fresh: bool) anyerror!void {
        return dsv41_model.bindRequest(m, end, fresh);
    }
    pub fn takeBoundState(m: *Model) bool {
        return dsv41_model.takeBoundState(m);
    }
    pub fn rowCaps(st: *const State, into: *[cfg_mod.max_layers]u32) void {
        dsv41_model.rowCaps(st, into);
    }
    pub fn currentState(m: *const Model) anyerror!?*const State {
        return dsv41_model.currentState(m);
    }
    pub fn ownedBy(m: *const Model, cache: *const anyopaque) anyerror!bool {
        return dsv41_model.ownedBy(m, cache);
    }
    pub fn ensureState(m: *Model) anyerror!*State {
        return dsv41_model.ensureState(m);
    }
    pub fn resetState(m: *Model) void {
        dsv41_model.resetState(m);
    }
    pub fn ownBegin(m: *Model) S {
        return dsv41_model.ownBegin(m);
    }
    pub fn ownEnd(m: *Model, was: S) void {
        dsv41_model.ownEnd(m, was);
    }
    pub fn setFused(m: *Model, composed: bool) void {
        dsv41_model.setFused(m, composed);
    }
    pub fn setAttnNax(m: *Model, bar: f64) anyerror!void {
        return dsv41_model.setAttnNax(m, bar);
    }
    pub fn setHcMixNax(m: *Model, bar: f64) anyerror!void {
        return dsv41_model.setHcMixNax(m, bar);
    }
    pub fn setIndexNax(m: *Model) anyerror!void {
        return dsv41_model.setIndexNax(m);
    }
    pub fn setDsparkExact(m: *Model, on: bool) void {
        dsv41_model.setDsparkExact(m, on);
    }
    pub fn beginPass(m: *Model, st: *State, ids: []const u32, p0: usize, span: usize) anyerror!Pass {
        return dsv41_model.beginPass(m, st, ids, p0, span);
    }
    pub fn imageRows(m: *const Model, ids: []const u32) usize {
        return dsv41_model.imageRows(m, ids);
    }
    pub fn attachLoopWithFolded(m: *Model, ex: *const loop_mod.Loaded, depth: usize, loop_dir: ?[]const u8, pack_dir: ?[]const u8, spec: loop_mod.LoopSpec) anyerror!void {
        return dsv41_model.attachLoopWithFolded(m, ex, depth, loop_dir, pack_dir, spec);
    }
    pub fn setLoopParams(m: *Model, depth: usize, cd_omega: f32, cd_ref: loop_mod.CdRef, exit_cos: f32) anyerror!void {
        return dsv41_model.setLoopParams(m, depth, cd_omega, cd_ref, exit_cos);
    }
    pub fn microbatchSplit(m: *const Model, L: usize, span: usize, end_layer: usize) ?usize {
        return dsv41_model.microbatchSplit(m, L, span, end_layer);
    }
    pub fn passLayer(m: *Model, p: *Pass, li: usize) anyerror!void {
        return dsv41_model.passLayer(m, p, li);
    }
    pub fn finishPass(m: *Model, p: *Pass, want: Want) anyerror!A {
        return dsv41_model.finishPass(m, p, want);
    }
    pub fn extendSpan(m: *Model, ids: []const u32, want: Want, span: usize) anyerror!A {
        return dsv41_model.extendSpan(m, ids, want, span);
    }
    pub fn extendVision(m: *Model, ids: []const u32, want: Want, span: usize, vision: ?VisionRows) anyerror!A {
        return dsv41_model.extendVision(m, ids, want, span, vision);
    }
    pub fn extendAhead(m: *Model, ids: []const u32, want: Want, span: usize, vision: ?VisionRows, ahead: []const u32) anyerror!A {
        return dsv41_model.extendAhead(m, ids, want, span, vision, ahead);
    }
    pub fn dsparkCalibrate(m: *Model, ids: []const u32, main_rows: A, anchors: []const usize) anyerror!void {
        return dsv41_model.dsparkCalibrate(m, ids, main_rows, anchors);
    }
    pub fn fixSpec(m: *Model) anyerror!void {
        switch (m.experts) {
            .hook => |hk| if (hk.fix_spec) |fix| try fix(hk.ctx),
            .resident => {},
        }
    }
    pub fn prefetchEngram(m: *Model, p: *Pass) anyerror!void {
        return dsv41_model.prefetchEngram(m, p);
    }
    pub fn warmDraftEngram(m: *Model, st: *const State, t1: u32) void {
        dsv41_model.warmDraftEngram(m, st, t1);
    }

    // ── dsv41_forward ──
    pub fn extendRows(m: *Model, segs: []const Seg) anyerror!A {
        return dsv41_forward.extendRows(m, segs);
    }
    pub fn joinedUndoWidth(cap: usize, window: usize, rows: usize) usize {
        return dsv41_forward.joinedUndoWidth(cap, window, rows);
    }
    pub fn draftMeasured(m: *Model, t1: u32, heads_wanted: Heads, limit: ?u32, meter: ?*round_meter.RoundMeter) anyerror!Draft {
        return dsv41_forward.draftMeasured(m, t1, heads_wanted, limit, meter);
    }
    pub fn draftMeasuredSampled(m: *Model, t1: u32, limit: ?u32, draft_sample: DraftSample, meter: ?*round_meter.RoundMeter) anyerror!Draft {
        return dsv41_forward.draftMeasuredSampled(m, t1, limit, draft_sample, meter);
    }
    pub fn needsFullMarkovHead(m: *const Model, with_heads: bool) bool {
        return dsv41_forward.needsFullMarkovHead(m, with_heads);
    }
    pub fn ensureFullMarkovHead(m: *Model) anyerror!void {
        return dsv41_forward.ensureFullMarkovHead(m);
    }
    pub fn draftBatch(m: *Model, reqs: []const *Request, t1s: []const u32, widths: []const u32, heads_wanted: Heads, out_drafts: []Draft) anyerror!void {
        return dsv41_forward.draftBatch(m, reqs, t1s, widths, heads_wanted, out_drafts);
    }
    pub fn beginVerifyState(m: *Model, st: *State, rows: usize) anyerror!void {
        return dsv41_forward.beginVerifyState(m, st, rows);
    }
    pub fn beginVerifyReq(m: *Model, req: *Request, rows: usize) anyerror!void {
        return dsv41_forward.beginVerifyReq(m, req, rows);
    }
    pub fn dropVerifyReq(req: *Request) void {
        dsv41_forward.dropVerifyReq(req);
    }
    pub fn abortVerifyReq(m: *Model, req: *Request) void {
        dsv41_forward.abortVerifyReq(m, req);
    }
    pub fn finishVerifyJoined(m: *Model, reqs: []const *Request, accepteds: []const usize) anyerror!void {
        return dsv41_forward.finishVerifyJoined(m, reqs, accepteds);
    }
    pub fn verify(m: *Model, ids: []const u32) anyerror!A {
        return dsv41_forward.verify(m, ids);
    }
    pub fn finishVerify(m: *Model, accepted: usize) anyerror!void {
        return dsv41_forward.finishVerify(m, accepted);
    }
    pub fn cedFork(m: *const Model, p: *const Pass, want: Want) anyerror!?Pass {
        return dsv41_forward.cedFork(m, p, want);
    }
    pub fn extendState(m: *Model, ids: []const u32, span: usize, vision: ?VisionRows, ahead: []const u32) anyerror!void {
        return dsv41_forward.extendState(m, ids, span, vision, ahead);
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

    // ── dsv41_mode ──
    pub fn dsparkSharded(m: *const Model) bool {
        return dsv41_mode.dsparkSharded(m);
    }
    pub fn rebindTpMode(m: *Model, rank: u32, size: u32) anyerror!void {
        return dsv41_mode.rebindTpMode(m, rank, size);
    }
    pub fn pushLocalFullWidth(m: *Model) anyerror!LocalWidth {
        return dsv41_mode.pushLocalFullWidth(m);
    }
    pub fn prewarmAdaptivePsos(m: *Model) anyerror!void {
        return dsv41_mode.prewarmAdaptivePsos(m);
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

    // ── dsv41_packed_prefill ──
    pub fn packedMaxTokens(xfm: *const trunk_mod.Trunk) usize {
        return dsv41_packed_prefill.packedMaxTokens(xfm);
    }
    pub fn packedSupported(xfm: *const trunk_mod.Trunk) bool {
        return dsv41_packed_prefill.supported(xfm);
    }
    pub fn packedForwardPrefillRows(xfm: *trunk_mod.Trunk, token_rows: []const A, ctxs: []const *trunk_mod.ForwardCtx, rows: []const *model_handle.PrefilledRow) anyerror!void {
        return dsv41_packed_prefill.forwardPrefillRows(xfm, token_rows, ctxs, rows);
    }

    // ── dsv41_warm ──
    pub fn warmKernelsFor(m: *Model, scope: WarmScope) anyerror!void {
        return dsv41_warm.warmKernelsFor(m, scope);
    }
    pub fn warmLentRoutes(m: *Model) anyerror!void {
        return dsv41_warm.warmLentRoutes(m);
    }
    pub fn warmOwnGreedyHead(m: *Model) anyerror!void {
        return dsv41_warm.warmOwnGreedyHead(m);
    }
    pub fn warmBudget(m: *const Model, rows: usize) anyerror!void {
        return dsv41_warm.warmBudget(m, rows);
    }

    // ── dsv41_projection ──
    pub fn dropSide(side: u1) void {
        dsv41_projection.dropSide(side);
    }
    pub fn warmDirection(s: mlx.mlx_stream, active: ablation.Active) anyerror!void {
        return dsv41_projection.warmDirection(s, active);
    }

    // ── dsv41_kernels queries ──
    pub fn attnFusedFits(h: usize, d: usize) bool {
        return dsv41_kernels.attnFusedFits(h, d);
    }
    pub fn attnNaxFits(h: usize, d: usize) bool {
        return dsv41_kernels.attnNaxFits(h, d);
    }
    pub fn attnQtileOn() bool {
        return dsv41_kernels.attnQtileOn();
    }
    pub fn hoistFp4MaxNc() usize {
        return dsv41_kernels.hoistFp4MaxNc();
    }
    pub fn dequantCompFp4GroupFits(d: usize, group: usize) bool {
        return dsv41_kernels.dequantCompFp4GroupFits(d, group);
    }
    pub fn indexWideOn() bool {
        return dsv41_kernels.indexWideOn();
    }
    pub fn hcExpandMode() HcExpandMode {
        return dsv41_kernels.hcExpandMode();
    }
    pub fn hcExpandProbed() bool {
        return dsv41_kernels.hcExpandProbed();
    }

    // ── dsv41_mla queries ──
    pub fn indexStreams() usize {
        return dsv41_mla.indexStreams();
    }
    pub fn indexStreamTileMin(cfg: *const Config, act: mlx.mlx_dtype) usize {
        return dsv41_mla.indexStreamTileMin(cfg, act);
    }
    pub fn spIndexAutoMode() bool {
        return dsv41_mla.spIndexAutoMode();
    }
    pub fn attnFullSpanOn() bool {
        return dsv41_mla.attnFullSpanOn();
    }
    pub fn dsparkNaxFits(c: *const Config, act: mlx.mlx_dtype, attn_nax: bool, fused: bool) bool {
        return dsv41_mla.dsparkNaxFits(c, act, attn_nax, fused);
    }

    // ── dsv41_moe ──
    pub fn pipeDrain(pc: PipeCtx) anyerror!void {
        return dsv41_moe.pipeDrain(pc);
    }
    pub fn engramPackLocal(sc: *Scope, ctx: MoeCtx, e: *const EngramLayer, x: A, rows: A, sp: EngramShard) anyerror!A {
        return dsv41_moe.engramPackLocal(sc, ctx, e, x, rows, sp);
    }
    pub fn engramApply(sc: *Scope, ctx: MoeCtx, e: *const EngramLayer, x: A, rows: A) anyerror!A {
        return dsv41_moe.engramApply(sc, ctx, e, x, rows);
    }

    // ── dsv41_stream ──
    pub fn streamCreate(allocator: std.mem.Allocator, engine: *expert_stream.Engine, cfg: *const Config, act: mlx.mlx_dtype) anyerror!*StreamOpaque {
        const st = try allocator.create(dsv41_stream.Stream);
        st.* = .{ .engine = engine, .cfg = cfg, .act = act };
        return @ptrCast(st);
    }
    pub fn streamDestroy(allocator: std.mem.Allocator, op: *StreamOpaque) void {
        const st: *dsv41_stream.Stream = @ptrCast(@alignCast(op));
        st.deinit();
        allocator.destroy(st);
    }
    pub fn streamHook(op: *StreamOpaque) Experts.Hook {
        const st: *dsv41_stream.Stream = @ptrCast(@alignCast(op));
        return st.hook();
    }
    pub fn streamEngine(op: *StreamOpaque) *expert_stream.Engine {
        const st: *dsv41_stream.Stream = @ptrCast(@alignCast(op));
        return st.engine;
    }
    pub fn streamPin(op: *StreamOpaque, layer: usize) anyerror!void {
        const st: *dsv41_stream.Stream = @ptrCast(@alignCast(op));
        return st.pin(layer);
    }
    pub fn streamUnpin(op: *StreamOpaque) void {
        const st: *dsv41_stream.Stream = @ptrCast(@alignCast(op));
        st.unpin();
    }
    pub fn streamPinnedLeases(op: *const StreamOpaque) u64 {
        const st: *const dsv41_stream.Stream = @ptrCast(@alignCast(op));
        return st.pinned_leases;
    }
    pub fn stqStreamCreate(allocator: std.mem.Allocator, engine: *expert_stream.Engine, cfg: *const Config) anyerror!*StqStreamOpaque {
        const st = try allocator.create(dsv41_stream.StqStream);
        st.* = .{ .engine = engine, .cfg = cfg };
        return @ptrCast(st);
    }
    pub fn stqStreamDestroy(allocator: std.mem.Allocator, op: *StqStreamOpaque) void {
        const st: *dsv41_stream.StqStream = @ptrCast(@alignCast(op));
        st.deinit();
        allocator.destroy(st);
    }
    pub fn stqStreamHook(op: *StqStreamOpaque) Experts.Hook {
        const st: *dsv41_stream.StqStream = @ptrCast(@alignCast(op));
        return st.hook();
    }
    pub fn stqStreamEngine(op: *const StqStreamOpaque) *expert_stream.Engine {
        const st: *const dsv41_stream.StqStream = @ptrCast(@alignCast(op));
        return st.engine;
    }
    pub fn stqStreamWarmDecodeFallback(op: *StqStreamOpaque, mdl: *Model) anyerror!void {
        const st: *dsv41_stream.StqStream = @ptrCast(@alignCast(op));
        return st.warmDecodeFallback(mdl);
    }
    pub fn stqStreamWarmSplit(op: *StqStreamOpaque, mdl: *Model, width: usize) anyerror!void {
        const st: *dsv41_stream.StqStream = @ptrCast(@alignCast(op));
        return st.warmSplit(mdl, width);
    }
    pub fn stqStreamHasBorrow(op: *const StqStreamOpaque) bool {
        const st: *const dsv41_stream.StqStream = @ptrCast(@alignCast(op));
        return st.engine.borrow_from < st.engine.layers.len;
    }
    pub fn stqStreamBeginVerifyRows(op: *StqStreamOpaque, rows: usize, row_surv: []const f32) void {
        const st: *dsv41_stream.StqStream = @ptrCast(@alignCast(op));
        st.beginVerifyRows(rows, row_surv);
    }
    pub fn stqStreamEndVerifyRows(op: *StqStreamOpaque) usize {
        const st: *dsv41_stream.StqStream = @ptrCast(@alignCast(op));
        return st.endVerifyRows();
    }
};

pub fn exportAll() void {
    comptime {
        shared_cell.validateRegistry(dsv41_forward_cells);
        policy_exports.exportAll();
        unit_call.verifySigs(types.CoreHookSigs, fns);
        unit_call.verifySigs(fwd_call.Sigs, fns);
        unit_call.exportAll("sushi_dsv41_forward_", fns);
    }
}
