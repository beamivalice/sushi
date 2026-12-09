//! Pure, MLX-free Rank 0 speculation types re-exported from `src/spec/types.zig`.
const std = @import("std");
const spec_types = @import("spec/types.zig");

pub const SpecParadigm = spec_types.SpecParadigm;
pub const Kind = spec_types.Kind;
pub const SpecDisableReason = spec_types.SpecDisableReason;
pub const SpecRoundOpts = spec_types.SpecRoundOpts;
pub const ResumeOutcome = spec_types.ResumeOutcome;
pub const MtpEvCosts = spec_types.MtpEvCosts;
pub const MTP_EV_DEFAULT_COSTS = spec_types.MTP_EV_DEFAULT_COSTS;
pub const MtpCostSurface = spec_types.MtpCostSurface;

const testing = std.testing;

test "spec_kind: Kind maps cleanly to SpecParadigm, blockDrafter, and log label" {
    try testing.expectEqual(SpecParadigm.autoregressive_mtp, Kind.mtp.paradigm());
    try testing.expectEqual(SpecParadigm.parallel_block, Kind.dspark.paradigm());
    try testing.expectEqual(SpecParadigm.parallel_block, Kind.dfly2.paradigm());
    try testing.expectEqual(SpecParadigm.legacy_dflash, Kind.dflash2.paradigm());

    try testing.expect(!Kind.mtp.blockDrafter());
    try testing.expect(Kind.dspark.blockDrafter());
    try testing.expect(Kind.dfly2.blockDrafter());
    try testing.expect(!Kind.dflash2.blockDrafter());

    try testing.expectEqualStrings("the MTP head", Kind.mtp.label());
    try testing.expectEqualStrings("DSpark", Kind.dspark.label());
    try testing.expectEqualStrings("DFly2", Kind.dfly2.label());
    try testing.expectEqualStrings("DFlash2", Kind.dflash2.label());

    try testing.expectEqualStrings("serial", SpecParadigm.none.logPath());
    try testing.expectEqualStrings("mtp", SpecParadigm.autoregressive_mtp.logPath());
    try testing.expectEqualStrings("drafter", SpecParadigm.parallel_block.logPath());
    try testing.expectEqualStrings("dflash", SpecParadigm.legacy_dflash.logPath());
}

test "spec_kind: MtpCostSurface.generic carries default costs and uncalibrated flag" {
    const s = MtpCostSurface.generic;
    try testing.expect(!s.calibrated);
    try testing.expectEqual(MTP_EV_DEFAULT_COSTS, s.ev_costs);

    const opts = SpecRoundOpts{};
    try testing.expect(!opts.lookup_disabled);
    try testing.expectEqual(@as(u32, 0), opts.max_mtp_ctx);

    const reason: SpecDisableReason = .none;
    try testing.expectEqual(SpecDisableReason.none, reason);

    const r_none: ResumeOutcome = .{ .resumed = null };
    const r_tok: ResumeOutcome = .{ .resumed = 42 };
    const r_stop: ResumeOutcome = .stopped;
    const r_ref: ResumeOutcome = .refused;
    try testing.expectEqual(@as(?u32, null), r_none.resumed);
    try testing.expectEqual(@as(?u32, 42), r_tok.resumed);
    try testing.expectEqual(ResumeOutcome.stopped, r_stop);
    try testing.expectEqual(ResumeOutcome.refused, r_ref);
}
