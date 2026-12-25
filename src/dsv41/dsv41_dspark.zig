//! DeepSeek-V4.1's DSpark rounds: the shared round body (`drafter_round`) over DeepSeek's model, its stages drafting a
//! block and its trunk verifying and cutting back (`dsv41_serving`).
const drafter_round = @import("../drafter_round.zig");
const dsv41_config = @import("dsv41_config.zig");
const dsv41_drafter = @import("dsv41_drafter.zig");
const dsv41_forward = @import("dsv41_types.zig");
const dsv41_serving = @import("dsv41_serving.zig");
const dsv41_state = @import("dsv41_state.zig");
const Trunk = @import("../trunk.zig").Trunk;

pub const Hooks = struct {
    pub const Draft = dsv41_forward.Draft;
    pub const row_grammar = @import("../text_chat.zig").row_grammar;
    /// A ring slack's rows.
    pub const max_verify_rows: u8 = @intCast(dsv41_config.ring_slack);
    pub const diag_env = "SUSHI_DSV41_DSPARK_ROWS";
    pub const meter_env: [:0]const u8 = "SUSHI_DSV41_DSPARK_STAGE_TIMES";
    pub const meter_tag: []const u8 = "[dspark-stage]";
    /// Drafts of the widest pass that still queues its routed chains: a copy round past them pays a wait a layer.
    pub const copy_narrow: usize = dsv41_config.route_spec_rows - 1;
    pub const draft = dsv41_serving.dsv41DraftImpl;
    pub const draftMeasured = dsv41_serving.dsv41DraftMeasured;
    pub const draftMeasuredSampled = dsv41_serving.dsv41DraftMeasuredSampled;
    pub const stochasticDraftEnabled = dsv41_serving.stochasticDraftEnabled;
    pub const verify = dsv41_serving.dsv41VerifyImpl;
    pub const finish = dsv41_serving.dsv41FinishImpl;
    pub const verdictStream = dsv41_serving.verdictStream;
    pub const sampledDraws = dsv41_serving.sampledDraws;

    /// A row of this load is the same bytes at every verify width (`Model.widthExact`: trellis banks only), so a greedy or
    /// seeded request keeps the adaptive width.
    pub fn widthExact(xfm: *Trunk) bool {
        return if (dsv41_state.modelOf(xfm)) |m| m.widthExact() else false;
    }

    pub fn vocab(xfm: *Trunk) usize {
        return if (dsv41_state.modelOf(xfm)) |m| m.cfg.vocab else 0;
    }

    /// The policy's default where DeepSeek's model is not loaded.
    pub fn stageBlock(xfm: *Trunk) u32 {
        return dsv41_drafter.stageBlock(xfm);
    }

    /// A load with no stages whose rounds draft from lookups alone (`lookup_spec.zig`): `drafter_round` never asks it for a
    /// stage block, and a round it does not draft for is a plain one-row verify.
    pub fn lookupOnly(xfm: *Trunk) bool {
        const m = dsv41_state.modelOf(xfm) orelse return false;
        return m.lookup_spec and m.dspark == null;
    }

    pub fn copyArm(xfm: *Trunk) ?drafter_round.CopyArm {
        const m = dsv41_state.modelOf(xfm) orelse return null;
        if (!m.widthExact()) return null;
        return .{ .exact_rows = m.exactVerifyRows(), .block = m.cfg.dspark.block };
    }

    /// BurstEdit & wide-verify arm (`SUSHI_DSV41_BURST_EDIT=1`): returns null when disabled so baseline runs stay untouched.
    /// On resident M5 Ultra NAX loads, allows up to `min(verifySlack(), NAX_ROWS_MAX)` (64) verify rows for unseeded
    /// sampled requests (exact point-mass rejection sampling) while keeping `T=0`/seeded requests (unless
    /// `SUSHI_DSV41_BURST_EXACT_T0=0`) and streamed loads (`!resident`, avoiding wide-arena tail-alias slab thrash)
    /// capped at `exactVerifyRows()` (`<= 16`, inside the narrow arena).
    pub fn burstArm(xfm: *Trunk, sampling: @import("../sampler.zig").SamplingParams) ?drafter_round.BurstArm {
        const cfg = dsv41_config.burstEditConfig();
        if (!cfg.enabled) return null;
        const m = dsv41_state.modelOf(xfm) orelse return null;
        if (!m.widthExact() or !m.hasVerifySlack()) return null;
        const exl3 = @import("sushi_trellis");
        const resident = switch (m.experts) {
            .resident => true,
            .hook => |hk| if (hk.all_resident) |f| f(hk.ctx) else false,
        };
        const hw_rows: usize = @intCast(exl3.project_rows.rowsMax(m.rowsOf(.verify)));
        const exact_rows = m.exactVerifyRows();
        const strict_exact = cfg.exact_t0 and (@import("../sampler.zig").isGreedyTemperature(sampling.temperature) or sampling.seed != null);
        const max_rows = @min(@as(usize, cfg.max_rows), if (strict_exact or !resident) exact_rows else hw_rows);
        if (max_rows <= 1) return null;
        return .{
            .max_rows = max_rows,
            .exact_rows = exact_rows,
            .block = m.cfg.dspark.block,
            .resident = resident,
        };
    }

    pub fn narrowVerifyMax(xfm: *Trunk) ?usize {
        const m = dsv41_state.modelOf(xfm) orelse return null;
        if (m.plans == null) return null;
        return @import("dsv41_types.zig").verifyMax(m);
    }

    pub fn drafterWindow(xfm: *Trunk) usize {
        if (dsv41_state.modelOf(xfm)) |m| if (m.cfg.window > 0) return m.cfg.window;
        return drafter_round.default_drafter_window;
    }

    pub fn beginLookupVerify(xfm: *Trunk, rows: usize, row_surv: []const f32) void {
        if (@import("../tp_types.zig").on()) return;
        if (dsv41_state.stqExpertsOf(xfm)) |stq| @import("dsv41_forward_call.zig").stqStreamBeginVerifyRows(stq, rows, row_surv);
    }

    pub fn endLookupVerify(xfm: *Trunk, rows: usize) usize {
        if (@import("../tp_types.zig").on()) return rows;
        if (dsv41_state.stqExpertsOf(xfm)) |stq| return @min(rows, @import("dsv41_forward_call.zig").stqStreamEndVerifyRows(stq));
        return rows;
    }

    /// Opt-in cumulative survival cutoff (`SUSHI_DSV41_SURV_CUTOFF`, default `0.0` = disabled).
    pub fn survCutoff() f32 {
        return dsv41_config.survCutoff();
    }

    /// Opt-in in-graph MoE routing mask cutoff (`SUSHI_DSV41_VERIFY_MASK_TAU`, default `0.0` = disabled).
    pub fn verifyMaskTau() f32 {
        return dsv41_config.verifyMaskTau();
    }

    /// Arms in-graph MoE routing masking for the upcoming verify pass (`1 <= exact_rows < rows`; works on TP1 and TP2).
    pub fn beginVerifyMask(xfm: *Trunk, exact_rows: usize) void {
        if (dsv41_state.modelOf(xfm)) |m| m.verify_mask_exact_rows = exact_rows;
    }

    /// Disarms in-graph MoE routing masking after the verify pass completes or fails.
    pub fn endVerifyMask(xfm: *Trunk) void {
        if (dsv41_state.modelOf(xfm)) |m| m.verify_mask_exact_rows = 0;
    }
};

const R = drafter_round.Rounds(Hooks);
pub const drafterRowsForRoom = R.drafterRowsForRoom;
pub const drafterFixedRows = R.drafterFixedRows;
pub const dsv41_max_drafts = R.max_drafts;
pub const dsv41_max_verify_rows = R.max_verify_rows;
pub const DrafterDiag = R.DrafterDiag;
pub const parseDrafterDiag = R.parseDrafterDiag;
pub const drafterDiag = R.drafterDiag;
pub const stageBlock = R.stageBlock;
pub const drafterEligible = R.drafterEligible;
pub const nextDrafterRound = R.nextDrafterRound;
pub const measuredRound = R.measuredRound;
pub const RoundMeter = drafter_round.RoundMeter;
pub const ConstrainedEntry = R.ConstrainedEntry;
pub const Pending = R.Pending;
pub const rowView = R.rowView;
pub const drafterNoteSerial = R.drafterNoteSerial;
pub const drafterConstrainedEntry = R.drafterConstrainedEntry;
pub const drafterSamplePending = R.drafterSamplePending;
pub const drafterJudgePending = R.drafterJudgePending;
pub const drafterObserve = R.drafterObserve;
pub const drafterEmitPending = R.drafterEmitPending;
pub const DrafterResume = R.DrafterResume;
pub const drafterResumeAfterForced = R.drafterResumeAfterForced;
pub const roundRows = R.roundRows;
pub const Verdict = R.Verdict;
pub const VerdictIn = R.VerdictIn;
pub const LazyVerdict = R.LazyVerdict;
pub const verdictBegin = R.verdictBegin;
pub const verdictInFor = R.verdictInFor;
pub const verdictOf = R.verdictOf;
pub const GroupCommitOpts = R.GroupCommitOpts;
pub const commitVerdict = R.commitVerdict;
pub const commitGroupedVerdict = R.commitGroupedVerdict;
pub const settleDrafted = R.settleDrafted;

/// Whether a decoding slot can join a grouped DSpark speculative tick.
pub fn groupEligible(gen: *const @import("../generate.zig").Generator) bool {
    if (!gen.drafter_on or gen.done or gen.spec_disabled_runtime) return false;
    if (gen.sampling.constraint != null or @import("../sampler.zig").penaltyActive(gen.sampling)) return false;
    if (gen.sampling.think_bound != null or gen.sampling.call_force != null) return false;
    if (gen.max_tokens <= gen.completion_tokens + 1) return false;
    if (!@import("../mtp.zig").mtpCtxWithinLimit(gen.opts.max_mtp_ctx, gen.mtpKvLen())) return false;
    return !gen.samplesSync();
}

test "dsv41 widthExact and copyArm gate early_exit_cos and pick_tolerance while keeping cache_bias enabled" {
    const std = @import("std");
    const t = std.testing;
    const mlx = @import("../tensor.zig");
    const tp = @import("../tp_types.zig");
    const dsv41_model = @import("dsv41_types.zig");
    const dsv41_weights = @import("dsv41_types.zig");
    const dsv41_scope = @import("dsv41_scope.zig");
    const expert_plan = @import("../expert_plan_types.zig");
    const plan_api = @import("../tensor/plan/plan_api.zig");

    const prev_tol = expert_plan.shared().pick_tolerance;
    defer expert_plan.shared().pick_tolerance = prev_tol;
    expert_plan.shared().pick_tolerance = 0;

    const prev_mode = plan_api.current().mode;
    const prev_planned = tp.shared().planned_size;
    defer {
        plan_api.current().mode = prev_mode;
        tp.shared().planned_size = prev_planned;
    }

    var m: dsv41_model.Model = undefined;
    m.cfg = .{
        .expert_dec = .{ .codebook = .mcg, .window = .w16, .table = null },
        .dspark = .{ .block = 4 },
    };
    m.head = .{ .w = .{ .ctx = null }, .s = .{ .ctx = null }, .stq = null };
    m.layers = &.{};
    m.engrams = &.{};
    m.dspark = null;
    m.loop = null;
    m.experts = .{ .resident = &.{} };
    m.borrowable_pools = false;
    m.dspark_exact = true;

    var xfm = @import("../test_support.zig").testTrunk("deepseek_v41");
    dsv41_state.of(&xfm).model = &m;

    // 1. Baseline STQ model with no loop early exit is widthExact and allows copyArm.
    try t.expect(m.widthExactLinears());
    try t.expect(m.widthExact());
    try t.expect(Hooks.widthExact(&xfm));
    try t.expect(Hooks.copyArm(&xfm) != null);

    // 2. Active loop early exit (depth >= 3, early_exit_cos > 0) disables widthExact and copyArm,
    //    while widthExactLinears stays true so joined-row load setup still succeeds.
    var lp: dsv41_model.Loop = .{
        .meta = undefined,
        .depth = 3,
        .entries = &.{},
        .core = &.{},
        .coda = &.{},
        .digest = 0,
        .early_exit_cos = 0.0,
    };
    m.loop = &lp;
    try t.expect(!lp.earlyExitActive());
    try t.expect(m.widthExact());
    try t.expect(Hooks.copyArm(&xfm) != null);

    lp.early_exit_cos = 0.99;
    try t.expect(lp.earlyExitActive());
    try t.expect(m.widthExactLinears());
    try t.expect(!m.widthExact());
    try t.expect(!Hooks.widthExact(&xfm));
    try t.expect(Hooks.copyArm(&xfm) == null);

    // Depth 2: early exit is inactive so widthExact stays true.
    lp.depth = 2;
    try t.expect(!lp.earlyExitActive());
    try t.expect(m.widthExact());

    // 3. Under TP (`tp.on()`), earlyExitActive is false so early exit is inert across widthExact/props/cache.
    lp.depth = 3;
    plan_api.current().mode = .dry;
    tp.shared().planned_size = 2;
    try t.expect(tp.on());
    try t.expect(!lp.earlyExitActive());
    try t.expect(m.widthExact());
    try t.expect(Hooks.copyArm(&xfm) != null);

    // Restore non-TP state and turn off early exit.
    plan_api.current().mode = prev_mode;
    tp.shared().planned_size = prev_planned;
    lp.early_exit_cos = 0.0;

    // 4. Streamed hook with pick_tolerance > 0 disables widthExact & copyArm,
    //    while lossy --expert-cache-bias (has_penalty) keeps adaptive widths & copyArm enabled.
    const MockHook = struct {
        resident: bool = false,
        penalty: bool = false,

        fn apply(_: *anyopaque, _: *dsv41_scope.Scope, _: usize, _: mlx.mlx_array, _: mlx.mlx_array, _: mlx.mlx_array, _: mlx.mlx_array, _: mlx.mlx_array, _: ?dsv41_weights.SharedOp) anyerror!mlx.mlx_array {
            unreachable;
        }
        fn lease(_: *anyopaque, _: *dsv41_scope.Scope, _: usize, _: mlx.mlx_array) anyerror!dsv41_weights.Experts.Lease {
            unreachable;
        }
        fn release(_: *anyopaque) void {}
        fn allResident(ctx: *anyopaque) callconv(.c) bool {
            return @as(*const @This(), @ptrCast(@alignCast(ctx))).resident;
        }
        fn hasPenalty(ctx: *anyopaque, _: usize) bool {
            return @as(*const @This(), @ptrCast(@alignCast(ctx))).penalty;
        }
    };
    var mock: MockHook = .{};
    var dummy_layer: [1]dsv41_weights.Layer = undefined;
    dummy_layer[0] = std.mem.zeroes(dsv41_weights.Layer);
    m.layers = &dummy_layer;
    m.experts = .{ .hook = .{
        .ctx = &mock,
        .apply = MockHook.apply,
        .lease = MockHook.lease,
        .release = MockHook.release,
        .all_resident = MockHook.allResident,
        .has_penalty = MockHook.hasPenalty,
    } };
    try t.expect(m.widthExact());

    expert_plan.shared().pick_tolerance = 0.3;
    try t.expect(!m.widthExact());
    try t.expect(Hooks.copyArm(&xfm) == null);
    // Resident hook ignores pick_tolerance.
    mock.resident = true;
    try t.expect(m.widthExact());
    mock.resident = false;
    expert_plan.shared().pick_tolerance = 0;

    // Streamed --expert-cache-bias penalty keeps widthExact & copyArm enabled (both sampled and greedy).
    mock.penalty = true;
    try t.expect(m.widthExact());
    try t.expect(Hooks.copyArm(&xfm) != null);
    mock.penalty = false;
    try t.expect(m.widthExact());

    // 5. BurstArm caps streamed loads (`!resident`) at exact_rows (`<= 16`, inside narrow arena)
    //    even for unseeded sampled requests with `max_rows = 64`.
    const burst_seam = &@import("../test_seam_cells.zig").state().burst_edit_override;
    const saved_burst = burst_seam.*;
    defer burst_seam.* = saved_burst;
    burst_seam.* = .{ .enabled = true, .max_rows = 64, .exact_t0 = true };
    m.lookup_spec = true;
    const sampled: @import("../sampler.zig").SamplingParams = .{ .temperature = 0.8 };
    mock.resident = false;
    const streamed_arm = Hooks.burstArm(&xfm, sampled) orelse return error.TestUnexpectedResult;
    try t.expect(!streamed_arm.resident);
    try t.expectEqual(streamed_arm.exact_rows, streamed_arm.max_rows);
    try t.expect(streamed_arm.max_rows <= dsv41_config.ring_slack);
}
