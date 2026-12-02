//! Pure, MLX-free Rank 0 speculation types shared by host-tier policies, cost gates,
//! scheduler leaves, and engine-level speculation modules without pulling in MLX or
//! GPU/trunk runtime dependencies.
const std = @import("std");

/// Authoritative runtime speculation paradigm. Keeps autoregressive sequential MTP heads,
/// parallel one-shot block drafters, and legacy 1.x DFlash2 strictly split.
pub const SpecParadigm = enum {
    none,
    autoregressive_mtp,
    parallel_block,
    legacy_dflash,

    /// Short path label used in `[short-gen]` diagnostics.
    pub fn logPath(p: SpecParadigm) []const u8 {
        return switch (p) {
            .none => "serial",
            .autoregressive_mtp => "mtp",
            .parallel_block => "drafter",
            .legacy_dflash => "dflash",
        };
    }
};

/// How an arch drafts, each its own drafter: `mtp` runs an autoregressive MTP head,
/// `dspark` and `dfly2` run parallel block drafter rounds (`blockDrafter`), and `dflash2`
/// runs the legacy 1.x block/tree drafter.
pub const Kind = enum {
    mtp,
    dspark,
    dfly2,
    dflash2,

    /// Drafts a block from the pending token and verifies it in the shared block-drafter rounds.
    pub fn blockDrafter(k: Kind) bool {
        return k == .dspark or k == .dfly2;
    }

    /// The speculation paradigm this drafter kind runs under.
    pub fn paradigm(k: Kind) SpecParadigm {
        return switch (k) {
            .mtp => .autoregressive_mtp,
            .dspark, .dfly2 => .parallel_block,
            .dflash2 => .legacy_dflash,
        };
    }

    /// The drafter's name in a log line.
    pub fn label(k: Kind) []const u8 {
        return switch (k) {
            .mtp => "the MTP head",
            .dspark => "DSpark",
            .dfly2 => "DFly2",
            .dflash2 => "DFlash2",
        };
    }
};

/// Why a request left speculative decoding for the rest of its generation.
pub const SpecDisableReason = enum {
    none,
    acceptance,
    max_ctx,
    /// A thinking budget closed the thought through a plain forward; the spec
    /// state is not resynced, the answer decodes regular.
    think_bound,
    /// The measured round cost more per token than a measured serial token (`BucketConfirmGate`).
    adaptive,
};

/// Launch settings the rounds read. A generator copies them when it starts, so a round never reads a process global.
pub const SpecRoundOpts = struct {
    /// `--no-mtp-lookup`: no prompt-lookup drafts in MTP rounds or native DFlash2 chains.
    lookup_disabled: bool = false,
    /// `--max-mtp-ctx N`: speculation stays off past N context tokens (0 = unlimited).
    max_mtp_ctx: u32 = 0,
};

/// How a forced commit (e.g. a think-bound closer) leaves a speculative request.
pub const ResumeOutcome = union(enum) {
    /// Speculation resumed cleanly; non-null when a block-drafter pipeline drain emitted one closer token.
    resumed: ?u32,
    stopped,
    /// Speculation could not resume; caller disables spec runtime with `.think_bound`.
    refused,
};

/// Round-cost model in units of the fixed round cost (verify-forward floor + round eval/read + commit ~= 1.0).
/// Piecewise per-position marginals cover the flat verify region, the ramp beyond `flat_max`, and an optional
/// third region starting at `nax_from`.
pub const MtpEvCosts = struct {
    draft: f32, // one sequential MTP-head step (fwd + draft lm_head)
    per_pos_lo: f32, // marginal verify+capture per position, flat region
    per_pos_hi: f32, // ... beyond flat_max (row-tile ramp)
    flat_max: u32, // last draft index in the flat verify region
    sync: f32, // the chunk-A confidence read-back
    /// First draft depth entering the third cost region. Zero disables the third region.
    nax_from: u32 = 0,
    per_pos_nax: f32 = 0.0,
    /// Serial-floor cost in ms at kv ~= 0 (zero disables the kv scaling term).
    floor_ms: f32 = 0,
    /// Context length the marginals above were fitted at (zero disables the kv scaling term).
    kv_ref_tokens: u32 = 0,
    /// Learned per-KV-token round cost B (ms/token).
    kv_ms_per_token: f32 = 0,
};

/// Default conservative piecewise MTP EV cost surface when no calibrated surface matches.
pub const MTP_EV_DEFAULT_COSTS: MtpEvCosts = .{
    .draft = 0.10,
    .per_pos_lo = 0.10,
    .per_pos_hi = 0.26,
    .flat_max = 4,
    .sync = 0.01,
    .nax_from = 7,
    .per_pos_nax = 0.52,
};

/// Arch-agnostic MTP EV prior and calibration flag. Replaces arch-named cost-profile enums:
/// an arch's drafter returns its runtime-validated surface directly, or `.generic`.
pub const MtpCostSurface = struct {
    ev_costs: MtpEvCosts = MTP_EV_DEFAULT_COSTS,
    /// True when runtime geometry matched an arch-calibrated surface (bypasses cold-start chip cap).
    calibrated: bool = false,

    /// Uncalibrated conservative default surface.
    pub const generic: MtpCostSurface = .{};
};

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
