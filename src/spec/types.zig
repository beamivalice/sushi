//! Rank 0 pure MLX-free shared speculation types, depth bounds, exact acceptance helpers,
//! and paradigm descriptors. Single canonical home for host-tier policies, cost gates,
//! planners, scheduler leaves, and engine-level speculation modules.
const std = @import("std");
const flag_value = @import("../flag_value.zig");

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
    draft: f32,
    per_pos_lo: f32,
    per_pos_hi: f32,
    flat_max: u32,
    sync: f32,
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

/// One round's draft plan. `m_hi > m_lo` means "pay the chunk-A sync and
/// extend to m_hi when the chain log-confidence clears tau_ln".
pub const MtpRoundPlan = struct {
    m_lo: u32,
    m_hi: u32,
    tau_ln: f32,
    /// A width-trial round (single-chunk at m_lo+1, measuring the round
    /// cost table): skipped by the regime gate, which compares shapes
    /// at ONE base depth.
    width_trial: bool = false,
};

pub fn isEosId(id: u32, eos: []const u32) bool {
    for (eos) |e| if (id == e) return true;
    return false;
}

/// Truthy if the env var is exactly "1". Anything else (unset, "0", "true",
/// "yes") is false — keep matching surface tight to avoid surprises.
pub fn readEnvBool(name: [:0]const u8) bool {
    const raw = std.c.getenv(name.ptr);
    if (raw == null) return false;
    const slice = std.mem.sliceTo(raw.?, 0);
    return std.mem.eql(u8, slice, "1");
}

/// How far a head's position has drifted from where the next round would read it.
pub fn headPositionDrift(pos_base: i64, seq_offset: usize, next_pos_offset: i64) i64 {
    if (seq_offset == 0) return 0;
    return next_pos_offset - (pos_base + @as(i64, @intCast(seq_offset)));
}

// ── Depth bounds (`--mtp-min-depth` / `--mtp-max-depth`) ──

/// Hard draft-depth ceiling shared across launch flags, `--help`, and `mtp.MAX_DEPTH` (MLX-free for host tests).
pub const default_max_depth: u32 = 8;

pub const Bounds = struct {
    min: u32 = 1,
    /// 0 = no flag: the planner's own cap (cost profile, per-silicon row) applies.
    max: u32 = 0,

    /// The one depth every round drafts when both flags name it.
    pub fn pinned(self: Bounds) ?u32 {
        return if (self.max != 0 and self.min == self.max) self.min else null;
    }

    pub fn explicit(self: Bounds) bool {
        return self.min != 1 or self.max != 0;
    }

    /// Whether the EV controller still picks the depth: a pinned depth leaves it nothing to choose.
    pub fn adaptive(self: Bounds, enabled: bool) bool {
        return enabled and self.pinned() == null;
    }
};

pub fn parseDepth(text: []const u8, max_depth: u32) error{NotADepth}!u32 {
    const n = flag_value.parseDigits(u32, text) orelse return error.NotADepth;
    if (n < 1 or n > max_depth) return error.NotADepth;
    return n;
}

pub fn validateBounds(b: Bounds) error{MinAboveMax}!void {
    if (b.max != 0 and b.min > b.max) return error.MinAboveMax;
}

/// A cap the planner chose on its own, lifted to the explicit floor.
pub fn liftCap(cap: u32, b: Bounds, max_depth: u32) u32 {
    return @min(max_depth, @max(cap, b.min));
}

/// The floor a round can honour: a head count or verify budget below `--mtp-min-depth` wins.
pub fn floorFor(b: Bounds, cap: u32) u32 {
    return @min(b.min, @max(cap, 1));
}

/// Clamps `width` into `[lo, hi]` with `hi` taking precedence when `lo > hi`.
/// Certified equivalent to `min(max(width, min(lo, hi)), hi)` (`proof/spec-commit/SpecDepthCost.lean:clamp_simplify`).
pub fn clampWidth(width: u32, lo: u32, hi: u32) u32 {
    return @min(@max(width, lo), hi);
}

/// The width the grouped planner gives a row of cap `cap`: a pinned depth for every row, else the
/// planner's own choice held to the range. Width 0 is a plain tick, not a depth, and stays.
/// Simplified via `proof/spec-commit/SpecDepthCost.lean:clamp_simplify`.
pub fn plannerWidth(width: u32, cap: u32, b: Bounds) u32 {
    if (b.pinned()) |d| return @min(d, cap);
    if (width == 0) return 0;
    return @min(@max(width, b.min), cap);
}

/// The widest prompt-lookup draft: its own cap, held to an explicit `--mtp-max-depth`.
pub fn lookupCap(base: u32, b: Bounds) u32 {
    return if (b.max != 0) @min(base, b.max) else base;
}

// ── Exact speculative rejection-sampling acceptance ──

pub fn specAcceptProb(p_draft: f32, q_draft: f32) f32 {
    if (!std.math.isFinite(p_draft) or !std.math.isFinite(q_draft) or p_draft <= 0.0 or q_draft <= 0.0) return 0.0;
    return @min(1.0, p_draft / @max(q_draft, 1e-12));
}

/// The longest prefix of drafts a sampled round keeps: draft k stands with probability min(1, p/q), or p alone for a
/// draft with no proposal density (a one-hot: greedy or copied).
pub fn exactPrefix(p: []const f32, q: ?[]const f32, prng: *std.Random.DefaultPrng) u32 {
    var accepted: u32 = 0;
    for (p, 0..) |mass, k| {
        const accept_prob = if (q) |proposal|
            specAcceptProb(mass, proposal[k])
        else if (!std.math.isFinite(mass) or mass <= 0.0)
            0.0
        else
            @min(1.0, mass);
        if (!(prng.random().float(f32) < accept_prob)) break;
        accepted += 1;
    }
    return accepted;
}

// ── Shared block-drafter & group-spec descriptor types ──

/// Maximum concurrent joined decode rows supported by grouped speculation (`NAX_ROWS_MAX`).
pub const max_rows: usize = 64;

/// Drafts a sampled drafter round can verify, with room past a stage block.
pub const max_drafts: usize = 16;

/// The block a drafter-round policy assumes before a model says its own.
pub const default_block: u32 = 5;

/// Forces the verify width of a request's rounds (the arch's diagnostic switch, and the tests).
pub const Diag = union(enum) { off, log, sweep, rows: u8 };

/// Parses a block-drafter diagnostic env value (`sweep`, `log`, or a clamped row count).
pub fn parseDiag(v: []const u8, max_verify_rows: u8) Diag {
    if (std.mem.eql(u8, v, "sweep")) return .sweep;
    if (std.mem.eql(u8, v, "log")) return .log;
    return if (std.fmt.parseInt(u8, v, 10)) |n| .{ .rows = std.math.clamp(n, 1, max_verify_rows) } else |_| .off;
}

/// How a forced commit leaves a drafter-round request.
pub const Resume = union(enum) {
    /// The slot decodes plain: not a drafter-round slot, its rounds already off, or a grammar owns the ticks.
    refused,
    stopped,
    /// The closer `commitForcedTokens` left pending, published now: drafter rounds follow.
    resumed: u32,
};

/// Why a drafting-enabled slot ran as a plain 1-row slot in a grouped tick.
pub const PlainReason = enum { none, gate, cap, gain, ineligible };

/// Counterfactual cap-refusal accounting captured when `allocateGroupWidthsWithCensus` hits `cap`.
pub const AllocCensus = struct {
    refused_drafts: [max_rows]u32 = @splat(0),
    refused_exp_tok: [max_rows]f64 = @splat(0),
    cap_blocked_first_draft: [max_rows]bool = @splat(false),
};

/// Plain scalar/policy inputs deciding whether a slot wants grouped drafting on this tick.
pub const SlotDraftPolicy = struct {
    eligible: bool,
    rem_tokens: usize,
    /// Non-null when `.rows => |r|` diagnostic mode pins verify width.
    diag_rows: ?u8 = null,
    /// True when `.sweep` diagnostic mode is active.
    diag_sweep: bool = false,
    policy_max_rows: usize,
    policy_draft_limit: ?u32,
};
