//! DeepSeek-V4.1's DSpark rounds: the shared round body (`drafter_round`) over DeepSeek's model, its stages drafting a
//! block and its trunk verifying and cutting back (`dsv41_serving`).
const drafter_round = @import("../drafter_round.zig");
const dsv41_config = @import("dsv41_config.zig");
const dsv41_drafter = @import("dsv41_drafter.zig");
const dsv41_forward = @import("dsv41_forward.zig");
const dsv41_serving = @import("dsv41_serving.zig");
const dsv41_state = @import("dsv41_state.zig");
const Trunk = @import("../trunk.zig").Trunk;

pub const Hooks = struct {
    pub const Draft = dsv41_forward.Draft;
    pub const row_grammar = @import("../text/row_grammar.zig");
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

    pub fn narrowVerifyMax(xfm: *Trunk) ?usize {
        const m = dsv41_state.modelOf(xfm) orelse return null;
        if (m.plans == null) return null;
        return @import("dsv41_plan.zig").verifyMax(m);
    }

    pub fn drafterWindow(xfm: *Trunk) usize {
        if (dsv41_state.modelOf(xfm)) |m| if (m.cfg.window > 0) return m.cfg.window;
        return drafter_round.default_drafter_window;
    }

    pub fn beginLookupVerify(xfm: *Trunk, rows: usize, row_surv: []const f32) void {
        if (@import("../tp.zig").on()) return;
        if (xfm.arch_state.dsv41.stq_experts) |stq| stq.beginVerifyRows(rows, row_surv);
    }

    pub fn endLookupVerify(xfm: *Trunk, rows: usize) usize {
        if (@import("../tp.zig").on()) return rows;
        if (xfm.arch_state.dsv41.stq_experts) |stq| return @min(rows, stq.endVerifyRows());
        return rows;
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
