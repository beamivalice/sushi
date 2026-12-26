//! Rank 0 pure MLX-free unified speculative cost model and cost gates.
//!
//! Unifies:
//! 1. `CostPriors` & `SoloCostPriors`: single canonical latency-prior specification for both solo
//!    (`drafter_rows.Policy`) and grouped (`GroupCost` / `CostPolicy`) speculation.
//! 2. `SoloCost`: online EMA verify/draft latency model for solo block drafters.
//! 3. `GroupCost` + `CostPolicy` + `RowAlpha`: online linear / piecewise-cliff batch row-cost model
//!    for grouped speculation.
//! 4. `CostLadder` / `Costs` / `linearLadder`: sparse-target verify-cost ladder.
//! 5. `Profitability`, `EpisodeGate`, `StickyWarmupGate`, `PriceWindow`, `BucketConfirmGate`,
//!    `dualPriceVote`: unified speculative profitability & episode/warmup/bucket cost gates.
const std = @import("std");
const spec_types = @import("types.zig");
const unit_call = @import("../unit_call.zig");
const unit_split = @import("../unit_split.zig");

/// Maximum concurrent joined decode rows supported by grouped speculation (`NAX_ROWS_MAX`).
pub const max_rows: usize = spec_types.max_rows;

/// t1 plus the drafts of the widest block a drafter serves.
pub const MAX_ROWS: u32 = 16;
pub const MAX_DRAFTS: u32 = MAX_ROWS - 1;

/// Round cost by verify rows relative to a one-row round; index = rows, 0 unused.
pub const Costs = [MAX_ROWS + 1]f32;

// ── Unified Cost Priors ──

/// Solo linear cost priors (`plain_ms`, `step_ms`, `draft_ms`) used by `SoloCost` / `drafter_rows.Policy`,
/// convertible directly to/from the unified `CostPriors`.
pub const SoloCostPriors = struct {
    plain_ms: f32 = SoloCost.default_plain_ms,
    step_ms: f32 = SoloCost.prior_step,
    draft_ms: f32 = SoloCost.default_draft_ms,
    streamed: bool = false,

    pub fn toGroup(self: SoloCostPriors) CostPriors {
        return .{
            .base_ms = @floatCast(self.plain_ms),
            .row_ms = @floatCast(self.step_ms),
            .draft_ms = @floatCast(self.draft_ms),
        };
    }

    pub fn fromGroup(p: CostPriors) SoloCostPriors {
        return .{
            .plain_ms = @floatCast(p.base_ms),
            .step_ms = @floatCast(p.row_ms),
            .draft_ms = @floatCast(p.draft_ms),
        };
    }
};

/// Canonical latency priors (ms) and optional kernel-cliff / outlier controls for a load class
/// (resident or streamed). Shared by grouped (`GroupCost` / `CostPolicy`) and solo (`SoloCostPriors`) models.
pub const CostPriors = struct {
    base_ms: f64,
    row_ms: f64,
    draft_ms: f64,
    /// Optional row-count kernel cliff threshold (e.g. `16` for `DECODE_ROWS_MAX`; `0` disables piecewise modeling).
    /// When `> 0`, `GroupCost` isolates `total_rows > cliff_rows` step latency into `cliff_ms` + `wide_row_ms`
    /// so crossing the cliff never spikes narrow `row_ms` or triggers a `plain_gain` death spiral.
    cliff_rows: usize = 0,
    /// Optional second row-count kernel cliff threshold (e.g. `32` for wide NAX/RDMA tile step; `0` disables).
    /// Active when `cliff_rows_2 > cliff_rows`: isolates `total_rows > cliff_rows_2` into `cliff2_ms` + `wide2_row_ms`.
    cliff_rows_2: usize = 0,
    /// Maximum total rows fitting in the RDMA zero-credit buffer (`480 KiB / wire_row_bytes`; `0` = TP1 / unbounded).
    rdma_zero_credit_max_rows: usize = 0,
    /// Optional load-class override for `CostPolicy.plain_row_drift` (`null` inherits `CostPolicy.plain_row_drift`).
    plain_row_drift: ?f64 = null,
    /// Optional upward outlier winsorization multiplier for grouped loads (`0` disables rolling median,
    /// winsorization, and excess SSD fill stripping). When `> 0`, `GroupCost.observeVerifyWithFill` rejects
    /// transient 1-2 round SSD cold-miss spikes via a 5-sample rolling median and caps single-round upward
    /// slope updates at `max(current_slope, prior_row_ms) * outlier_cap_mult`.
    outlier_cap_mult: f64 = 0.0,
    /// Optional coupon-collector per-row MoE bandwidth saturation decay (`1 - top_k / n_experts`, e.g. `378/384`).
    /// `1.0` (default) preserves the exact linear model; `< 1.0` models sublinear expert activation at high `M`.
    moe_row_decay: f64 = 1.0,
    /// Non-saturating marginal cost floor fraction (`dense + attn + RDMA`) when `moe_row_decay < 1.0`.
    moe_floor_frac: f64 = 0.15,

    pub fn toSolo(self: CostPriors) SoloCostPriors {
        return SoloCostPriors.fromGroup(self);
    }
};

// ── Sparse-target verify cost ladder ──

/// Parameterized sparse-target verify-cost ladder: measured verify forward ms by row count
/// (index = rows, 0 unused; rows past `verify_ms.len - 1` extrapolate at the `2..last` slope)
/// plus the fixed per-round overhead (`fixed_ms`: drafter, head/selector, accept and append).
pub const CostLadder = struct {
    verify_ms: []const f32,
    fixed_ms: f32,

    /// Neutral default sparse-target ladder when an arch supplies no calibrated table:
    /// 1-row verify = 1.0, +0.20 per extra row, fixed round overhead = 0.20.
    pub const neutral_verify_ms = [_]f32{ 0, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.2, 2.4 };
    pub const neutral: CostLadder = .{ .verify_ms = &neutral_verify_ms, .fixed_ms = 0.2 };

    pub fn verifyMs(self: CostLadder, rows: usize) f32 {
        if (self.verify_ms.len == 0) return 0;
        if (rows < self.verify_ms.len) return self.verify_ms[rows];
        const last = self.verify_ms.len - 1;
        if (last < 2) return self.verify_ms[last];
        const slope = if (last == 2)
            self.verify_ms[last] - self.verify_ms[last - 1]
        else
            (self.verify_ms[last] - self.verify_ms[2]) / @as(f32, @floatFromInt(last - 2));
        return self.verify_ms[last] + slope * @as(f32, @floatFromInt(rows - last));
    }

    pub fn costs(self: CostLadder) Costs {
        var out: Costs = undefined;
        out[0] = 0;
        const one = self.verifyMs(1) + self.fixed_ms;
        for (1..MAX_ROWS + 1) |r| out[r] = (self.verifyMs(r) + self.fixed_ms) / one;
        return out;
    }

    /// Accepted drafts per round at which a round of `rows` rows (fractional for a mean) costs the same
    /// per token as a serial step (`verifyMs(1)`).
    pub fn breakEvenDrafts(self: CostLadder, rows: f32) f32 {
        const c = self.costs();
        const r = std.math.clamp(rows, 1, @as(f32, MAX_ROWS));
        const lo: usize = @intFromFloat(@floor(r));
        const hi: usize = @min(lo + 1, MAX_ROWS);
        const cost = c[lo] + (c[hi] - c[lo]) * (r - @as(f32, @floatFromInt(lo)));
        return cost * (self.verifyMs(1) + self.fixed_ms) / self.verifyMs(1) - 1;
    }
};

pub fn ladderFor(spec: CostLadder) Costs {
    return spec.costs();
}

pub fn ladder() Costs {
    return CostLadder.neutral.costs();
}

/// Accepted drafts per round at which a round of `rows` rows (fractional for a mean) costs the same per
/// token as a serial step, under the neutral default ladder.
pub fn breakEvenDrafts(rows: f32) f32 {
    return CostLadder.neutral.breakEvenDrafts(rows);
}

/// Round cost for a ladder that starts at `first` for one row and adds `step` per row.
pub fn linearLadder(first: f32, step: f32) Costs {
    var out: Costs = undefined;
    out[0] = 0;
    for (1..MAX_ROWS + 1) |r| out[r] = first + step * @as(f32, @floatFromInt(r - 1));
    return out;
}

// ── Solo online linear verify/draft cost model ──

/// Verify ms: `plain_ms` for the one-row step and `step_ms` for each row added to it (the decode kernels and the routed
/// experts both scale with rows from one row up). Each estimate moves by a bounded share per sample, so a cold
/// expert cache or a stall cannot pose as the machine's speed, and `step_ms` drifts back to its prior while no round
/// is measuring it, so a bad estimate cannot keep every wider verify out of reach.
pub const SoloCost = struct {
    pub const default_plain_ms: f32 = 28;
    /// One added row on the real pack at 1k to 16k of context.
    pub const prior_step: f32 = 9;
    pub const default_draft_ms: f32 = 6;

    plain_ms: f32 = default_plain_ms,
    plain_measured: bool = false,
    verify_overhead_ms: ?f32 = null,
    pipelined_plain: bool = false,
    // A warm serial probe can underprice cold SSD rounds. Keep fast backoff
    // on the smoothed plain samples while verify pricing tracks the probe.
    streamed_backoff_ms: ?f32 = null,
    step_ms: f32 = prior_step,
    draft_ms: f32 = default_draft_ms,
    /// The step `tick` drifts back to.
    prior: f32 = prior_step,
    /// True for SSD-streamed loads (default when no resident `SoloCostPriors` were supplied).
    streamed: bool = true,
    /// 5-sample rolling window rejecting transient streamed SSD-miss verify spikes before updating `step_ms`.
    step_recent: [5]f32 = @splat(0),
    step_recent_len: u8 = 0,
    step_recent_idx: u8 = 0,

    const ema: f32 = 0.85;
    const drift: f32 = 0.03;

    pub fn fromPriors(priors: SoloCostPriors) SoloCost {
        return .{
            .plain_ms = priors.plain_ms,
            .step_ms = priors.step_ms,
            .prior = priors.step_ms,
            .draft_ms = priors.draft_ms,
            .streamed = priors.streamed,
        };
    }

    pub fn resetStepWindow(self: *SoloCost) void {
        self.step_recent_len = 0;
        self.step_recent_idx = 0;
    }

    fn medianStep(self: *SoloCost, sample: f32) f32 {
        self.step_recent[self.step_recent_idx] = sample;
        self.step_recent_idx = (self.step_recent_idx + 1) % @as(u8, self.step_recent.len);
        if (self.step_recent_len < self.step_recent.len) self.step_recent_len += 1;
        var sorted: [5]f32 = undefined;
        const len: usize = self.step_recent_len;
        @memcpy(sorted[0..len], self.step_recent[0..len]);
        var i: usize = 1;
        while (i < len) : (i += 1) {
            const key = sorted[i];
            var j: usize = i;
            while (j > 0 and sorted[j - 1] > key) : (j -= 1) sorted[j] = sorted[j - 1];
            sorted[j] = key;
        }
        return sorted[(len - 1) / 2];
    }

    pub fn bounded(old: f32, sample: f32) f32 {
        return ema * old + (1 - ema) * std.math.clamp(sample, old * 0.7, old * 1.5);
    }

    fn updatePlainSample(self: *SoloCost, ms: f32, mark_measured: bool) void {
        const old = self.plain_ms;
        self.plain_ms = bounded(old, ms);
        if (mark_measured and ms >= old * 0.7 and ms <= old * 1.5) self.plain_measured = true;
        if (self.streamed_backoff_ms) |ref| self.streamed_backoff_ms = bounded(ref, ms);
    }

    pub fn verifyBase(self: *const SoloCost) f32 {
        return self.plain_ms + (self.verify_overhead_ms orelse 0);
    }

    /// A one-row step's wall ms.
    pub fn observePlain(self: *SoloCost, ms: f32) void {
        if (!std.math.isFinite(ms) or ms <= 0) return;
        if (self.pipelined_plain) {
            self.observeVerifyBase(ms);
            return;
        }
        self.updatePlainSample(ms, true);
    }

    pub fn observePipelinedPlain(self: *SoloCost, ms: f32) void {
        if (!std.math.isFinite(ms) or ms <= 0) return;
        self.updatePlainSample(ms, true);
        self.pipelined_plain = true;
    }

    pub fn observeVerifyBase(self: *SoloCost, ms: f32) void {
        if (!std.math.isFinite(ms) or ms <= 0) return;
        if (!self.pipelined_plain) {
            // Dismissed 1-row drafted blocks must not prematurely mark `plain_measured` before a true serial plain tick/probe.
            self.updatePlainSample(ms, false);
            return;
        }
        const overhead = @min(@max(ms - self.plain_ms, 0), self.plain_ms * 0.5);
        self.verify_overhead_ms = if (self.verify_overhead_ms) |old|
            ema * old + (1 - ema) * overhead
        else
            overhead;
    }

    /// A drafted round that verified `rows` rows in `verify_ms` after a draft of `draft_ms`.
    pub fn observeRound(self: *SoloCost, rows: u32, verify_ms: f32, draft_ms: f32) void {
        if (std.math.isFinite(draft_ms) and draft_ms > 0) self.draft_ms = bounded(self.draft_ms, draft_ms);
        if (!std.math.isFinite(verify_ms) or verify_ms <= 0) return;
        if (rows < 2) {
            self.observeVerifyBase(verify_ms);
            return;
        }
        const step = (verify_ms - self.verifyBase()) / @as(f32, @floatFromInt(rows - 1));
        const streamed = self.streamed;
        const min_step: f32 = if (streamed) 1.0 else 0.3;
        const clamped_step = @max(step, min_step);
        const eff_step = if (streamed) self.medianStep(clamped_step) else clamped_step;
        self.step_ms = std.math.clamp(bounded(self.step_ms, eff_step), min_step, 40);
    }

    /// Updates only `draft_ms` without fitting `step_ms` against an unmeasured `plain_ms` prior.
    pub fn observeDraftOnly(self: *SoloCost, draft_ms: f32) void {
        if (std.math.isFinite(draft_ms) and draft_ms > 0) self.draft_ms = bounded(self.draft_ms, draft_ms);
    }

    /// Any tick: the step moves back toward its prior.
    pub fn tick(self: *SoloCost) void {
        self.step_ms += drift * (self.prior - self.step_ms);
    }

    /// Round ms by rows of a block that is already drafted: the draft is spent whatever the row choice, so the
    /// one-row round carries it too.
    pub fn costs(self: *const SoloCost) Costs {
        var out: Costs = undefined;
        out[0] = 0;
        out[1] = self.plain_ms + self.draft_ms;
        const base = self.verifyBase();
        for (2..MAX_ROWS + 1) |r| out[r] = self.draft_ms + base + self.step_ms * @as(f32, @floatFromInt(r - 1));
        return out;
    }

    /// The ms of a `rows`-row verify forward, as this cost models it.
    pub fn verifyMs(self: *const SoloCost, rows: u32) f32 {
        return self.verifyBase() + self.step_ms * @as(f32, @floatFromInt(rows -| 1));
    }
};

// ── Grouped online linear / piecewise-cliff cost model ──

/// Step-size schedule for online `GroupCost.row_ms` adaptation.
pub const RowAlpha = union(enum) {
    /// Rapid initial convergence: `1 / row_samples` for `row_samples <= fast_steps`, then `steady_alpha`.
    fast: struct {
        fast_steps: u32 = 4,
        steady_alpha: f64 = 0.15,
    },
    /// Prior-damped adaptation: `1 / min(row_samples + prior_weight, max_denom)`.
    bounded: struct {
        prior_weight: u32 = 3,
        max_denom: u32 = 24,
    },
};

/// Explicit cost-model policy parameters differentiating per-architecture priors and update guards.
pub const CostPolicy = struct {
    resident: CostPriors,
    streamed: CostPriors,
    /// Per-plain-tick downward-only drift decaying inflated `row_ms` / `wide_row_ms` toward their load prior (`0` disables drift).
    plain_row_drift: f64 = 0.0,
    /// Require a measured `plain_ms[n] > 0` before fitting `row_ms` from verify batches.
    require_measured_plain: bool = false,
    /// Skip sparse verify rounds (`extra_rows < max(2, (n * 3) / 4)`) when fitting `row_ms`.
    guard_sparse_verify: bool = false,
    /// Resume faster downward drift after this many plain observations without a dense fit (0 disables).
    stale_plain_rounds: u8 = 0,
    /// Adaptation step-size schedule for `row_ms`.
    row_alpha: RowAlpha = .{ .fast = .{} },

    pub const default: CostPolicy = .{
        .resident = .{ .base_ms = 12.5, .row_ms = 3.8, .draft_ms = 4.0 },
        .streamed = .{ .base_ms = 35.0, .row_ms = 5.0, .draft_ms = 5.0, .plain_row_drift = 0.08, .outlier_cap_mult = 2.0 },
    };
};

/// Online linear (or optional piecewise-cliff) batch row-cost model for grouped speculative verify width allocation.
pub const GroupCost = struct {
    /// Rolling window size for streamed outlier-resistant median filtering (rejects up to 2/5 spike rounds).
    pub const outlier_window: usize = 5;

    policy: CostPolicy = CostPolicy.default,
    plain_streak: u8 = 0,
    /// Current group only. Excluded from timing observations and pre-draft estimates.
    sunk_draft_ms: f64 = 0,
    /// True when initialized for a streamed (non-fully-resident) load via `forLoad(policy, false)`.
    stream_mode: bool = false,
    base_ms: f64 = CostPolicy.default.resident.base_ms,
    row_ms: f64 = CostPolicy.default.resident.row_ms,
    prior_row_ms: f64 = CostPolicy.default.resident.row_ms,
    draft_ms: f64 = CostPolicy.default.resident.draft_ms,
    /// EMA of `draft_ms` on `<= default_block` grouped rounds once a wide-block (`> default_block`)
    /// draft is observed. Snapshotted before wide rounds so `B=8..15` draft timings (tracked in
    /// `draft_ms` for profitability/pre-draft pricing) cannot inflate `allowShortDraftClamp(n)` and
    /// falsely clamp sibling slots `5 -> 2`.
    base_draft_ms: ?f64 = null,
    /// Active row-count kernel cliff threshold resolved from the selected load class (`0` disables piecewise modeling).
    cliff_rows: usize = CostPolicy.default.resident.cliff_rows,
    /// Optional second row-count kernel cliff threshold (`> cliff_rows` enables 3-regime piecewise modeling).
    cliff_rows_2: usize = CostPolicy.default.resident.cliff_rows_2,
    /// Maximum total rows fitting in the RDMA zero-credit buffer (`0` = TP1 / unbounded).
    rdma_zero_credit_max_rows: usize = CostPolicy.default.resident.rdma_zero_credit_max_rows,
    /// Effective per-plain-tick downward drift resolved from the active load class.
    plain_row_drift: f64 = CostPolicy.default.plain_row_drift,
    /// Active upward outlier winsorization multiplier (`0` disables median + winsorization + excess-fill stripping).
    outlier_cap_mult: f64 = CostPolicy.default.resident.outlier_cap_mult,
    moe_row_decay: f64 = CostPolicy.default.resident.moe_row_decay,
    moe_floor_frac: f64 = CostPolicy.default.resident.moe_floor_frac,
    finish_ms: f64 = 0,
    row_samples: u32 = 0,
    plain_ms: [max_rows + 1]f64 = @splat(0),
    /// Learned steady plain-tick SSD fill latency per concurrency `n` (streamed loads only).
    plain_fill_ms: [max_rows + 1]f64 = @splat(0),
    /// Bit `n` is set once `plain_fill_ms[n]` has observed a finite fill measurement (including `0.0` on warm cache hits).
    plain_fill_seen: u128 = 0,
    /// Learned fixed latency step when `n <= cliff_rows < total_rows` (`0` when `cliff_rows == 0`).
    cliff_ms: f64 = 0,
    /// Learned marginal slope in the wide regime `total_rows > cliff_rows`.
    wide_row_ms: f64 = CostPolicy.default.resident.row_ms,
    wide_samples: u32 = 0,
    wide_slope_samples: u32 = 0,
    wide_pair_samples: u32 = 0,
    last_wide_n: usize = 0,
    last_wide_extra: usize = 0,
    last_wide_excess: f64 = 0,
    /// Learned incremental latency step when `n <= cliff_rows_2 < total_rows` (`0` when `cliff_rows_2 <= cliff_rows`).
    cliff2_ms: f64 = 0,
    /// Learned marginal slope in the ultra-wide regime `total_rows > cliff_rows_2`.
    wide2_row_ms: f64 = CostPolicy.default.resident.row_ms,
    wide2_samples: u32 = 0,
    wide2_slope_samples: u32 = 0,
    wide2_pair_samples: u32 = 0,
    last_wide2_n: usize = 0,
    last_wide2_extra: usize = 0,
    last_wide2_excess: f64 = 0,
    recent_rows: [outlier_window]f64 = @splat(0),
    recent_len: u8 = 0,
    recent_idx: u8 = 0,
    wide_recent: [outlier_window]f64 = @splat(0),
    wide_recent_len: u8 = 0,
    wide_recent_idx: u8 = 0,
    wide2_recent: [outlier_window]f64 = @splat(0),
    wide2_recent_len: u8 = 0,
    wide2_recent_idx: u8 = 0,
    fill_recent: [outlier_window]f64 = @splat(0),
    fill_recent_len: u8 = 0,
    fill_recent_idx: u8 = 0,
    sparse_recent: [outlier_window]f64 = @splat(0),
    sparse_recent_len: u8 = 0,
    sparse_recent_idx: u8 = 0,
    fill_row_ms: f64 = 0,
    fill_samples: u32 = 0,

    pub fn forLoad(policy: CostPolicy, resident: bool) GroupCost {
        const p = if (resident) policy.resident else policy.streamed;
        return .{
            .policy = policy,
            .stream_mode = !resident,
            .base_ms = p.base_ms,
            .row_ms = p.row_ms,
            .prior_row_ms = p.row_ms,
            .draft_ms = p.draft_ms,
            .cliff_rows = p.cliff_rows,
            .cliff_rows_2 = p.cliff_rows_2,
            .rdma_zero_credit_max_rows = p.rdma_zero_credit_max_rows,
            .plain_row_drift = p.plain_row_drift orelse policy.plain_row_drift,
            .outlier_cap_mult = p.outlier_cap_mult,
            .moe_row_decay = p.moe_row_decay,
            .moe_floor_frac = p.moe_floor_frac,
            .wide_row_ms = p.row_ms,
            .wide2_row_ms = p.row_ms,
        };
    }

    pub fn hasSecondCliff(self: *const GroupCost) bool {
        return self.cliff_rows_2 > self.cliff_rows;
    }

    /// Effective row cap honoring `rdma_zero_credit_max_rows` when active (`> 0`),
    /// never shrinking below `n` so active decode slots always fit.
    pub fn effectiveRowCap(self: *const GroupCost, n: usize, cap: usize) usize {
        if (self.rdma_zero_credit_max_rows == 0) return cap;
        return @min(cap, @max(n, self.rdma_zero_credit_max_rows));
    }

    pub fn plainReady(self: *const GroupCost, n: usize) bool {
        return n > 0 and n <= max_rows and std.math.isFinite(self.plain_ms[n]) and self.plain_ms[n] > 0.0;
    }

    pub fn verifyReady(self: *const GroupCost) bool {
        return self.row_samples > 0 or self.wide_samples > 0 or self.wide2_samples > 0;
    }

    /// Marginal cost (ms) of adding row `m` (0-indexed) under a coupon-collector MoE saturation curve.
    pub fn marginalRowCost(slope: f64, row_decay: f64, floor_frac: f64, m: usize) f64 {
        if (!std.math.isFinite(slope) or slope <= 0.0) return 0.0;
        if (!std.math.isFinite(row_decay) or row_decay >= 1.0 or row_decay <= 0.0) return slope;
        const fl = if (std.math.isFinite(floor_frac)) std.math.clamp(floor_frac, 0.0, 1.0) else 0.15;
        return slope * (fl + (1.0 - fl) * std.math.pow(f64, row_decay, @floatFromInt(m)));
    }

    pub fn marginalRowMs(self: *const GroupCost, m: usize) f64 {
        return marginalRowCost(self.row_ms, self.moe_row_decay, self.moe_floor_frac, m);
    }

    /// Effective saturating extra-row weight between `n` and `total_rows` (`== total_rows - n` when `moe_row_decay == 1.0`).
    pub fn effExtraRows(self: *const GroupCost, n: usize, total_rows: usize) f64 {
        if (total_rows <= n) return 0.0;
        const raw: f64 = @floatFromInt(total_rows - n);
        if (!std.math.isFinite(self.moe_row_decay) or self.moe_row_decay >= 1.0 or self.moe_row_decay <= 0.0) return raw;
        const fl = if (std.math.isFinite(self.moe_floor_frac)) std.math.clamp(self.moe_floor_frac, 0.0, 1.0) else 0.15;
        const d_n = std.math.pow(f64, self.moe_row_decay, @floatFromInt(n));
        const d_m = std.math.pow(f64, self.moe_row_decay, @floatFromInt(total_rows));
        const geom = (d_n - d_m) / (1.0 - self.moe_row_decay);
        return @max(1e-3, fl * raw + (1.0 - fl) * geom);
    }

    /// Marginal per-row acceptance breakeven `q_min = (n / plainAt(n)) * marginalRowMs(n)`.
    pub fn minRowAcceptProb(self: *const GroupCost, n: usize) f64 {
        if (n == 0 or n > max_rows) return 0.0;
        const base = self.plainAt(n);
        const marg = self.marginalRowMs(n);
        if (!std.math.isFinite(base) or base <= 0.0 or !std.math.isFinite(marg) or marg <= 0.0) return 0.0;
        return (@as(f64, @floatFromInt(n)) / @max(base, 1e-3)) * marg;
    }

    /// True when clamping grouped wide-block drafts below `default_block` (5 -> 2) saves real cost:
    /// streamed loads or spiky grouped drafters (`draft_ms >= 0.20 * plainAt(n)`). Mirrors
    /// `SoloPolicy.allowShortDraftClamp()` against the live grouped cost model instead of stale solo priors,
    /// isolating `base_draft_ms` from wide-rung (`> default_block`) burst timings.
    pub fn allowShortDraftClamp(self: *const GroupCost, n: usize) bool {
        if (self.stream_mode) return true;
        if (n == 0 or n > max_rows) return false;
        const plain = self.plainAt(n);
        const d = self.base_draft_ms orelse self.draft_ms;
        if (!std.math.isFinite(d) or !std.math.isFinite(plain)) return false;
        return plain > 0.0 and d > 0.0 and d >= 0.20 * plain;
    }

    pub fn pushWindowOrderStat(buf: *[outlier_window]f64, len: *u8, idx: *u8, sample: f64, lower_quartile: bool) f64 {
        buf[idx.*] = sample;
        idx.* = @intCast((@as(usize, idx.*) + 1) % outlier_window);
        if (len.* < outlier_window) len.* += 1;
        var sorted: [outlier_window]f64 = undefined;
        const n: usize = len.*;
        @memcpy(sorted[0..n], buf[0..n]);
        var i: usize = 1;
        while (i < n) : (i += 1) {
            const key = sorted[i];
            var j = i;
            while (j > 0 and sorted[j - 1] > key) : (j -= 1) {
                sorted[j] = sorted[j - 1];
            }
            sorted[j] = key;
        }
        return sorted[if (lower_quartile) (n - 1) / 4 else (n - 1) / 2];
    }

    pub fn pushWindowMedian(buf: *[outlier_window]f64, len: *u8, idx: *u8, sample: f64) f64 {
        return pushWindowOrderStat(buf, len, idx, sample, false);
    }

    pub fn robustOutlierOn(self: *const GroupCost) bool {
        return std.math.isFinite(self.outlier_cap_mult) and self.outlier_cap_mult > 0.0;
    }

    fn winsorizeUp(self: *const GroupCost, sample: f64, ref_slope: f64) f64 {
        if (!self.robustOutlierOn()) return sample;
        const anchor = @max(@max(ref_slope, self.prior_row_ms), 0.5);
        return @min(sample, anchor * @max(self.outlier_cap_mult, 1.0));
    }

    pub fn plainFillSeen(self: *const GroupCost, n: usize) bool {
        comptime std.debug.assert(max_rows < 128);
        return n > 0 and n <= max_rows and (self.plain_fill_seen & (@as(u128, 1) << @intCast(n))) != 0;
    }

    fn markPlainFillSeen(self: *GroupCost, n: usize) void {
        comptime std.debug.assert(max_rows < 128);
        if (n > 0 and n <= max_rows) self.plain_fill_seen |= @as(u128, 1) << @intCast(n);
    }

    fn stripExcessFill(self: *GroupCost, n: usize, verify_only_ms: f64, total_rows: usize, fill_ms: ?f64) f64 {
        if (!self.robustOutlierOn()) return verify_only_ms;
        const f_ms = fill_ms orelse return verify_only_ms;
        if (!std.math.isFinite(f_ms) or f_ms < 0.0 or total_rows == 0) return verify_only_ms;
        const rows_f: f64 = @floatFromInt(total_rows);
        const f_per_row = @min(f_ms / rows_f, 20.0);
        const excess_fill: f64 = if (self.fill_samples >= 1) blk: {
            const expected_fill = self.fill_row_ms * rows_f;
            const slack = @max(0.5, @min(expected_fill * 0.15, 1.0));
            break :blk @max(0.0, f_ms - (expected_fill + slack));
        } else if (self.plainFillSeen(n)) blk: {
            const n_f: f64 = @floatFromInt(n);
            const expected_fill = self.plain_fill_ms[n] * (rows_f / n_f);
            const slack = @max(0.5, @min(expected_fill * 0.15, 1.0));
            break :blk @max(0.0, f_ms - (expected_fill + slack));
        } else 0.0;
        const med_f = pushWindowOrderStat(&self.fill_recent, &self.fill_recent_len, &self.fill_recent_idx, f_per_row, true);
        self.fill_samples +|= 1;
        if (self.fill_samples == 1) {
            self.fill_row_ms = if (self.plainFillSeen(n))
                @min(med_f, @max(self.plain_fill_ms[n] / @as(f64, @floatFromInt(n)), 0.25))
            else
                med_f;
        } else {
            const f_cap = @max(self.fill_row_ms, 0.25) * @max(self.outlier_cap_mult, 2.0);
            const f_eff = @min(med_f, f_cap);
            const f_alpha = @max(self.stepAlpha(self.fill_samples), 0.2);
            self.fill_row_ms = (1.0 - f_alpha) * self.fill_row_ms + f_alpha * f_eff;
        }
        return @max(1e-3, verify_only_ms - @min(excess_fill, f_ms));
    }

    fn stepAlpha(self: *const GroupCost, samples: u32) f64 {
        return switch (self.policy.row_alpha) {
            .fast => |f| if (samples <= f.fast_steps) 1.0 / @as(f64, @floatFromInt(samples)) else f.steady_alpha,
            .bounded => |b| 1.0 / @as(f64, @floatFromInt(@min(samples +| b.prior_weight, @max(b.max_denom, 1)))),
        };
    }

    /// Minimum extra verify rows (`total_rows - n`) required by `guard_sparse_verify` to treat a
    /// verify round as dense enough to fit `row_ms` without `1 / extra_rows` jitter amplification.
    pub fn minDenseExtraRows(n: usize) usize {
        return @max(@as(usize, 2), (n * 3) / 4);
    }

    pub fn observePlain(self: *GroupCost, n: usize, ms: f64) void {
        self.observePlainWithFill(n, ms, null);
    }

    pub fn observePlainWithFill(self: *GroupCost, n: usize, ms: f64, fill_ms: ?f64) void {
        self.observePlainWithFillOptDrift(n, ms, fill_ms, true);
    }

    pub fn observePlainWithFillOptDrift(self: *GroupCost, n: usize, ms: f64, fill_ms: ?f64, apply_drift: bool) void {
        if (comptime unit_split.call_trunk_kld_extern) {
            return unit_call.callTyped("sushi_trunk_kld_spec_groupCostObservePlain", @TypeOf(observePlainWithFillOptDriftImpl), .{ self, n, ms, fill_ms, apply_drift });
        }
        return self.observePlainWithFillOptDriftImpl(n, ms, fill_ms, apply_drift);
    }

    pub fn observePlainWithFillOptDriftImpl(self: *GroupCost, n: usize, ms: f64, fill_ms: ?f64, apply_drift: bool) void {
        if (!std.math.isFinite(ms) or ms <= 0 or n == 0 or n > max_rows) return;
        const first_plain_n = self.plain_ms[n] == 0.0;
        self.plain_ms[n] = if (self.plain_ms[n] > 0) 0.8 * self.plain_ms[n] + 0.2 * ms else ms;
        self.sparse_recent_len = 0;
        self.sparse_recent_idx = 0;
        if (self.robustOutlierOn()) {
            if (fill_ms) |f_ms| if (std.math.isFinite(f_ms) and f_ms >= 0.0) {
                self.plain_fill_ms[n] = if (self.plainFillSeen(n)) 0.8 * self.plain_fill_ms[n] + 0.2 * f_ms else f_ms;
                self.markPlainFillSeen(n);
            };
            self.recent_len = 0;
            self.recent_idx = 0;
            self.wide_recent_len = 0;
            self.wide_recent_idx = 0;
            self.wide2_recent_len = 0;
            self.wide2_recent_idx = 0;
        }
        // A cliff learned at another concurrency (e.g. c=4) is measured relative to that concurrency's
        // plain baseline; soften it once when a newly-measured n (e.g. c=8) establishes its own plain_ms[n]
        // so stale cross-concurrency cliffs cannot lock out wide verification before n probes wide.
        if (!self.stream_mode and self.cliff_rows > 0 and first_plain_n and self.last_wide_n != 0 and self.last_wide_n != n) {
            self.cliff_ms *= 0.5;
            self.wide_samples = 0;
        }
        if (!self.stream_mode and self.hasSecondCliff() and first_plain_n and self.last_wide2_n != 0 and self.last_wide2_n != n) {
            self.cliff2_ms *= 0.5;
            self.wide2_samples = 0;
        }
        self.plain_streak +|= 1;
        const stale = self.policy.stale_plain_rounds > 0 and self.plain_streak >= self.policy.stale_plain_rounds;
        if ((apply_drift or stale) and self.plain_row_drift > 0) {
            const drift = if (stale) @max(0.08, @min(self.plain_row_drift, 1.0)) else @min(self.plain_row_drift, 1.0);
            if (self.row_ms > self.prior_row_ms) {
                self.row_ms += drift * (self.prior_row_ms - self.row_ms);
            }
            if (self.cliff_rows > 0) {
                if (self.wide_row_ms > self.prior_row_ms) {
                    self.wide_row_ms += drift * (self.prior_row_ms - self.wide_row_ms);
                }
                self.cliff_ms *= (1.0 - drift);
            }
            if (self.hasSecondCliff()) {
                if (self.wide2_row_ms > self.prior_row_ms) {
                    self.wide2_row_ms += drift * (self.prior_row_ms - self.wide2_row_ms);
                }
                self.cliff2_ms *= (1.0 - drift);
            }
        }
    }

    pub fn observeVerify(
        self: *GroupCost,
        n: usize,
        total_rows: usize,
        verify_only_ms: f64,
        finish_overhead_ms: f64,
        draft_ms: f64,
    ) void {
        self.observeVerifyWithFill(n, total_rows, verify_only_ms, finish_overhead_ms, draft_ms, null);
    }

    pub fn observeVerifyWithFill(
        self: *GroupCost,
        n: usize,
        total_rows: usize,
        verify_only_ms: f64,
        finish_overhead_ms: f64,
        draft_ms: f64,
        fill_ms: ?f64,
    ) void {
        self.observeVerifyWithFillWide(n, total_rows, verify_only_ms, finish_overhead_ms, draft_ms, fill_ms, false);
    }

    pub fn observeVerifyWithFillWide(
        self: *GroupCost,
        n: usize,
        total_rows: usize,
        verify_only_ms: f64,
        finish_overhead_ms: f64,
        draft_ms: f64,
        fill_ms: ?f64,
        wide_draft: bool,
    ) void {
        if (comptime unit_split.call_trunk_kld_extern) {
            return unit_call.callTyped("sushi_trunk_kld_spec_groupCostObserveVerify", @TypeOf(observeVerifyWithFillWideImpl), .{ self, n, total_rows, verify_only_ms, finish_overhead_ms, draft_ms, fill_ms, wide_draft });
        }
        return self.observeVerifyWithFillWideImpl(n, total_rows, verify_only_ms, finish_overhead_ms, draft_ms, fill_ms, wide_draft);
    }

    pub fn observeVerifyWithFillWideImpl(
        self: *GroupCost,
        n: usize,
        total_rows: usize,
        verify_only_ms: f64,
        finish_overhead_ms: f64,
        draft_ms: f64,
        fill_ms: ?f64,
        wide_draft: bool,
    ) void {
        if (n == 0 or n > max_rows) return;
        if (std.math.isFinite(draft_ms) and draft_ms > 0) {
            const old_draft_ms = self.draft_ms;
            self.draft_ms = 0.8 * self.draft_ms + 0.2 * draft_ms;
            if (wide_draft) {
                if (self.base_draft_ms == null and std.math.isFinite(old_draft_ms) and old_draft_ms > 0) {
                    self.base_draft_ms = old_draft_ms;
                }
            } else if (self.base_draft_ms) |base| {
                self.base_draft_ms = 0.8 * base + 0.2 * draft_ms;
            }
        }
        if (std.math.isFinite(finish_overhead_ms) and finish_overhead_ms >= 0) {
            self.finish_ms = if (self.finish_ms > 0) 0.8 * self.finish_ms + 0.2 * finish_overhead_ms else finish_overhead_ms;
        }
        if (!std.math.isFinite(verify_only_ms) or verify_only_ms <= 0 or total_rows <= n) return;
        if (self.policy.require_measured_plain and self.plain_ms[n] == 0) return;
        const extra_rows = total_rows - n;
        const sparse = self.policy.guard_sparse_verify and extra_rows < minDenseExtraRows(n);
        const base_n = self.plainAt(n);
        const extra: f64 = self.effExtraRows(n, total_rows);
        const c1_crossed = self.cliff_rows > 0 and n <= self.cliff_rows and total_rows > self.cliff_rows;
        const c2_crossed = self.hasSecondCliff() and n <= self.cliff_rows_2 and total_rows > self.cliff_rows_2;
        if (sparse) {
            if (extra_rows < 2 or self.row_ms <= self.prior_row_ms or c1_crossed or c2_crossed) return;
            const raw_sample = std.math.clamp((verify_only_ms - base_n) / extra, 0.05, 80.0);
            const med = pushWindowMedian(&self.sparse_recent, &self.sparse_recent_len, &self.sparse_recent_idx, raw_sample);
            if (self.sparse_recent_len < 3 or med >= self.row_ms * 0.75) return;
            const target = @max(med, self.prior_row_ms);
            const alpha = @min(self.stepAlpha(self.row_samples +| 1), 0.2);
            self.row_ms = (1.0 - alpha) * self.row_ms + alpha * target;
            if (self.cliff_rows > 0 and self.wide_slope_samples == 0) {
                self.wide_row_ms = if (!self.stream_mode) @min(self.row_ms, self.prior_row_ms) else self.row_ms;
            }
            if (self.hasSecondCliff() and self.wide2_slope_samples == 0) {
                self.wide2_row_ms = if (!self.stream_mode) @min(self.row_ms, self.prior_row_ms) else self.row_ms;
            }
            return;
        }
        self.sparse_recent_len = 0;
        self.sparse_recent_idx = 0;
        self.plain_streak = 0;
        const adj_verify_ms = self.stripExcessFill(n, verify_only_ms, total_rows, fill_ms);

        if (c2_crossed) {
            const prior_step = if (c1_crossed) self.cliff_ms else 0.0;
            self.observeCliffRegime(
                n,
                extra_rows,
                extra,
                (adj_verify_ms - base_n) - prior_step,
                &self.cliff2_ms,
                &self.wide2_row_ms,
                &self.wide2_samples,
                &self.wide2_slope_samples,
                &self.wide2_pair_samples,
                &self.last_wide2_n,
                &self.last_wide2_extra,
                &self.last_wide2_excess,
                &self.wide2_recent,
                &self.wide2_recent_len,
                &self.wide2_recent_idx,
                !c1_crossed,
            );
            return;
        }
        if (c1_crossed) {
            self.observeCliffRegime(
                n,
                extra_rows,
                extra,
                adj_verify_ms - base_n,
                &self.cliff_ms,
                &self.wide_row_ms,
                &self.wide_samples,
                &self.wide_slope_samples,
                &self.wide_pair_samples,
                &self.last_wide_n,
                &self.last_wide_extra,
                &self.last_wide_excess,
                &self.wide_recent,
                &self.wide_recent_len,
                &self.wide_recent_idx,
                true,
            );
            if (self.hasSecondCliff() and self.wide2_slope_samples == 0) {
                self.wide2_row_ms = if (!self.stream_mode) @min(self.wide_row_ms, self.prior_row_ms) else self.wide_row_ms;
            }
            return;
        }

        const raw_sample = std.math.clamp((adj_verify_ms - base_n) / extra, 0.05, 80.0);
        const sample = if (self.robustOutlierOn()) blk: {
            const med = pushWindowMedian(&self.recent_rows, &self.recent_len, &self.recent_idx, raw_sample);
            break :blk self.winsorizeUp(med, self.row_ms);
        } else raw_sample;
        self.row_samples +|= 1;
        const alpha = self.stepAlpha(self.row_samples);
        self.row_ms = (1.0 - alpha) * self.row_ms + alpha * sample;
        if (self.cliff_rows > 0 and self.wide_slope_samples == 0) {
            self.wide_row_ms = if (!self.stream_mode) @min(self.row_ms, self.prior_row_ms) else self.row_ms;
        }
        if (self.hasSecondCliff() and self.wide2_slope_samples == 0) {
            self.wide2_row_ms = if (!self.stream_mode) @min(self.row_ms, self.prior_row_ms) else self.row_ms;
        }
    }

    fn observeCliffRegime(
        self: *GroupCost,
        n: usize,
        extra_rows: usize,
        extra: f64,
        raw_excess: f64,
        cliff_ms: *f64,
        wide_row_ms: *f64,
        wide_samples: *u32,
        wide_slope_samples: *u32,
        wide_pair_samples: *u32,
        last_wide_n: *usize,
        last_wide_extra: *usize,
        last_wide_excess: *f64,
        wide_recent: *[outlier_window]f64,
        wide_recent_len: *u8,
        wide_recent_idx: *u8,
        sync_narrow_if_unseen: bool,
    ) void {
        const raw_avg_slope = std.math.clamp(raw_excess / extra, 0.05, 80.0);
        var excess = raw_excess;
        var avg_slope = raw_avg_slope;
        self.sparse_recent_len = 0;
        self.sparse_recent_idx = 0;
        if (self.robustOutlierOn()) {
            const raw_net_slope = std.math.clamp((raw_excess - cliff_ms.*) / extra, 0.05, 80.0);
            const med_slope = pushWindowMedian(wide_recent, wide_recent_len, wide_recent_idx, raw_net_slope);
            const max_slope = self.winsorizeUp(med_slope, wide_row_ms.*);
            const base_max_excess = cliff_ms.* + max_slope * extra;
            // Resident loads with an unlearned kernel cliff (`wide_samples < 3`) must not winsorize away
            // a deterministic step jump at `total_rows > cliff_rows` before `cliff_ms` converges, while
            // still capping transient single-round stalls; streamed loads keep strict SSD spike capping.
            const max_excess = if (!self.stream_mode and wide_samples.* < 3)
                @max(base_max_excess, wide_row_ms.* * extra + 45.0)
            else
                base_max_excess;
            if (raw_excess > max_excess) {
                excess = max_excess;
                avg_slope = std.math.clamp(excess / extra, 0.05, 80.0);
            }
        }
        wide_samples.* +|= 1;
        const alpha = self.stepAlpha(wide_samples.*);
        var cliff_slope = wide_row_ms.*;
        // On resident piecewise loads, narrow T=9..16 steps (e.g. g2->g4) can inflate `row_ms` above
        // `prior_row_ms` while wide T>16 remains flatter; never let an inflated narrow `row_ms`, a non-zero
        // `cliff_ms`, or an already pair-fitted wide slope pull `wide_row_ms` upward toward `row_ms`.
        const allow_narrow_wide_pull = self.stream_mode or
            (wide_pair_samples.* == 0 and cliff_ms.* < 1.0 and self.row_ms <= self.prior_row_ms);
        if (last_wide_n.* == n and last_wide_extra.* > 0) {
            const diff_extra: isize = @as(isize, @intCast(extra_rows)) - @as(isize, @intCast(last_wide_extra.*));
            if (@abs(diff_extra) >= 4) {
                const eff_diff = extra - self.effExtraRows(n, n + last_wide_extra.*);
                const pair_denom = if (@abs(eff_diff) >= 1e-3) eff_diff else @as(f64, @floatFromInt(diff_extra));
                const raw_pair_slope = std.math.clamp(
                    (excess - last_wide_excess.*) / pair_denom,
                    0.05,
                    80.0,
                );
                const pair_slope = self.winsorizeUp(raw_pair_slope, wide_row_ms.*);
                wide_pair_samples.* +|= 1;
                wide_slope_samples.* +|= 1;
                const slope_alpha = self.stepAlpha(wide_slope_samples.*);
                wide_row_ms.* = (1.0 - slope_alpha) * wide_row_ms.* + slope_alpha * pair_slope;
                cliff_slope = wide_row_ms.*;
                last_wide_extra.* = extra_rows;
                last_wide_excess.* = excess;
            } else {
                const eff_excess = if (extra_rows == last_wide_extra.*) blk: {
                    last_wide_excess.* = 0.7 * last_wide_excess.* + 0.3 * excess;
                    break :blk last_wide_excess.*;
                } else excess;
                const eff_slope = std.math.clamp(eff_excess / extra, 0.05, 80.0);
                const res = eff_excess - wide_row_ms.* * extra;
                const narrow_res = eff_excess - self.row_ms * extra;
                if (eff_slope < wide_row_ms.*) {
                    wide_slope_samples.* +|= 1;
                    const slope_alpha = self.stepAlpha(wide_slope_samples.*);
                    wide_row_ms.* = (1.0 - slope_alpha) * wide_row_ms.* + slope_alpha * eff_slope;
                    cliff_slope = wide_row_ms.*;
                } else if (allow_narrow_wide_pull and self.row_samples > 0 and wide_row_ms.* < self.row_ms and eff_slope <= self.row_ms * 1.15) {
                    wide_slope_samples.* +|= 1;
                    const slope_alpha = self.stepAlpha(wide_slope_samples.*);
                    wide_row_ms.* = (1.0 - slope_alpha) * wide_row_ms.* + slope_alpha * @min(eff_slope, self.row_ms);
                    cliff_slope = wide_row_ms.*;
                } else if (res > 60.0 and eff_slope > wide_row_ms.* * 1.5) {
                    wide_pair_samples.* = 0;
                    last_wide_extra.* = extra_rows;
                    last_wide_excess.* = excess;
                    wide_slope_samples.* +|= 1;
                    const slope_alpha = self.stepAlpha(wide_slope_samples.*);
                    wide_row_ms.* = (1.0 - slope_alpha) * wide_row_ms.* + slope_alpha * eff_slope;
                    cliff_slope = eff_slope;
                } else if (wide_pair_samples.* == 0 and ((self.stream_mode and self.row_samples == 0) or narrow_res > 40.0)) {
                    wide_slope_samples.* +|= 1;
                    const slope_alpha = self.stepAlpha(wide_slope_samples.*);
                    wide_row_ms.* = (1.0 - slope_alpha) * wide_row_ms.* + slope_alpha * eff_slope;
                    cliff_slope = eff_slope;
                }
            }
        } else {
            last_wide_n.* = n;
            last_wide_extra.* = extra_rows;
            last_wide_excess.* = excess;
            if (avg_slope < wide_row_ms.*) {
                wide_slope_samples.* +|= 1;
                const slope_alpha = self.stepAlpha(wide_slope_samples.*);
                wide_row_ms.* = (1.0 - slope_alpha) * wide_row_ms.* + slope_alpha * avg_slope;
                cliff_slope = wide_row_ms.*;
            } else if (allow_narrow_wide_pull and self.row_samples > 0 and wide_row_ms.* < self.row_ms and avg_slope <= self.row_ms * 1.15) {
                wide_slope_samples.* +|= 1;
                const slope_alpha = self.stepAlpha(wide_slope_samples.*);
                wide_row_ms.* = (1.0 - slope_alpha) * wide_row_ms.* + slope_alpha * @min(avg_slope, self.row_ms);
                cliff_slope = wide_row_ms.*;
            }
        }
        const raw_cliff = std.math.clamp(excess - cliff_slope * extra, -200.0, 200.0);
        const cliff_alpha = if (!self.stream_mode) blk: {
            if (raw_cliff < cliff_ms.*) break :blk @max(alpha, 0.25);
            if (wide_samples.* <= 2 and raw_cliff > cliff_ms.*) break :blk @max(alpha, 0.5);
            break :blk @max(alpha, 0.15);
        } else alpha;
        cliff_ms.* = std.math.clamp((1.0 - cliff_alpha) * cliff_ms.* + cliff_alpha * raw_cliff, 0.0, 200.0);
        if (sync_narrow_if_unseen and self.row_samples == 0) {
            if (wide_row_ms.* < self.row_ms) {
                self.row_ms = wide_row_ms.*;
            } else if (self.stream_mode and wide_pair_samples.* == 0 and wide_slope_samples.* >= 2 and cliff_ms.* < 10.0) {
                self.row_ms = wide_row_ms.*;
            }
        }
    }

    pub fn expectedMs(self: *const GroupCost, n: usize, total_rows: usize) f64 {
        const base = self.plainAt(n);
        const extra: f64 = self.effExtraRows(n, total_rows);
        const c1_crossed = self.cliff_rows > 0 and n <= self.cliff_rows and total_rows > self.cliff_rows;
        const c2_crossed = self.hasSecondCliff() and n <= self.cliff_rows_2 and total_rows > self.cliff_rows_2;
        if (c2_crossed) {
            const step = (if (c1_crossed) self.cliff_ms else 0.0) + self.cliff2_ms;
            return base + step + self.wide2_row_ms * extra;
        }
        if (c1_crossed) {
            return base + self.cliff_ms + self.wide_row_ms * extra;
        }
        return base + self.row_ms * extra;
    }

    pub fn plainAt(self: *const GroupCost, n: usize) f64 {
        if (comptime unit_split.call_trunk_kld_extern) {
            return unit_call.callTyped("sushi_trunk_kld_spec_groupCostPlainAt", @TypeOf(plainAtImpl), .{ self, n });
        }
        return self.plainAtImpl(n);
    }

    pub fn plainAtImpl(self: *const GroupCost, n: usize) f64 {
        if (n <= max_rows and std.math.isFinite(self.plain_ms[n]) and self.plain_ms[n] > 0) {
            return self.plain_ms[n];
        }
        if (n > 0 and n <= max_rows and std.math.isFinite(self.row_ms) and self.row_ms >= 0) {
            var lo_k: ?usize = null;
            var hi_k: ?usize = null;
            for (1..max_rows + 1) |k| {
                const pk = self.plain_ms[k];
                if (!std.math.isFinite(pk) or pk <= 0) continue;
                if (k < n) {
                    if (lo_k == null or k > lo_k.?) lo_k = k;
                } else if (k > n) {
                    if (hi_k == null or k < hi_k.?) hi_k = k;
                }
            }
            if (lo_k) |lk| {
                const p_lo = self.plain_ms[lk];
                if (hi_k) |hk| {
                    const p_hi = self.plain_ms[hk];
                    const frac = (@as(f64, @floatFromInt(n)) - @as(f64, @floatFromInt(lk))) /
                        (@as(f64, @floatFromInt(hk)) - @as(f64, @floatFromInt(lk)));
                    const est = p_lo + (p_hi - p_lo) * frac;
                    if (std.math.isFinite(est) and est > 0) return est;
                } else {
                    const delta: f64 = @as(f64, @floatFromInt(n)) - @as(f64, @floatFromInt(lk));
                    const est = p_lo + delta * self.row_ms;
                    if (std.math.isFinite(est) and est > 0) return est;
                }
            } else if (hi_k) |hk| {
                const pk = self.plain_ms[hk];
                const delta: f64 = @as(f64, @floatFromInt(n)) - @as(f64, @floatFromInt(hk));
                const est = pk + delta * self.row_ms;
                const proportional = pk * (@as(f64, @floatFromInt(n)) / @as(f64, @floatFromInt(hk)));
                const floor_ms = if (std.math.isFinite(self.base_ms) and self.base_ms > 0)
                    @min(self.base_ms, proportional)
                else
                    proportional;
                const clamped = if (std.math.isFinite(est)) @max(floor_ms, est) else floor_ms;
                if (std.math.isFinite(clamped) and clamped > 0) return clamped;
            }
        }
        return self.base_ms + self.row_ms * @as(f64, @floatFromInt(n));
    }

    pub fn estimatedPlainNs(self: *const GroupCost, n: usize) u64 {
        const ms = self.plainAt(n);
        if (!std.math.isFinite(ms) or ms <= 0) return 0;
        const ns = ms * 1e6;
        if (!std.math.isFinite(ns) or ns >= @as(f64, @floatFromInt(std.math.maxInt(u64)))) return std.math.maxInt(u64);
        return @intFromFloat(ns);
    }
};

// ── Unified Speculative Cost Gates ──

/// Universal switching margin: speculative rounds that lose by more than this share drop to plain,
/// and grouped candidates must beat serial by more than this share.
pub const DEFAULT_MARGIN: f64 = 0.05;

/// A round that costs more than this share above a serial token is dropped.
pub const margin: f64 = DEFAULT_MARGIN;

/// Layer 1: shared profitability core used by every solo and grouped cost gate.
pub const Profitability = struct {
    /// True when a speculative round (`spec_ms / spec_tokens`) loses to `serial_ms_per_tok`
    /// by more than `margin_in`. Returns false on any non-finite, non-positive, or negative-margin input.
    pub fn msPerTokLoses(spec_ms: f64, spec_tokens: f64, serial_ms_per_tok: f64, margin_in: f64) bool {
        if (!std.math.isFinite(spec_ms) or !std.math.isFinite(spec_tokens) or
            !std.math.isFinite(serial_ms_per_tok) or !std.math.isFinite(margin_in)) return false;
        if (spec_ms <= 0 or spec_tokens <= 0 or serial_ms_per_tok <= 0 or margin_in < 0) return false;
        return (spec_ms / spec_tokens) > serial_ms_per_tok * (1.0 + margin_in);
    }

    /// f32 ms/tok rate form (used by dual-price bucket voting where both inputs are already ms/tok).
    pub fn msPerTokRateLosesF32(spec_ms_per_tok: f32, serial_ms_per_tok: f32, margin_in: f32) bool {
        if (!std.math.isFinite(spec_ms_per_tok) or !std.math.isFinite(serial_ms_per_tok) or
            !std.math.isFinite(margin_in)) return false;
        if (!(spec_ms_per_tok > 0) or !(serial_ms_per_tok > 0) or margin_in < 0) return false;
        return spec_ms_per_tok > serial_ms_per_tok * (1.0 + margin_in);
    }

    /// Dual form for grouped MTP planning (`mtp_group_planner`): true iff the candidate's
    /// ms/tok is strictly faster than `base_ms_per_tok` by more than `margin_in`
    /// (`cand_ms_per_tok * (1 + margin_in) < base_ms_per_tok`) AND `cand_wall_ms <= stall_ceiling_ms`.
    pub fn boundedRateBeats(
        cand_ms_per_tok: f32,
        base_ms_per_tok: f32,
        cand_wall_ms: f32,
        stall_ceiling_ms: f32,
        margin_in: f32,
    ) bool {
        if (!std.math.isFinite(cand_ms_per_tok) or !std.math.isFinite(base_ms_per_tok) or
            !std.math.isFinite(cand_wall_ms) or !std.math.isFinite(stall_ceiling_ms) or
            !std.math.isFinite(margin_in)) return false;
        if (!(cand_ms_per_tok > 0) or !(base_ms_per_tok > 0) or
            !(cand_wall_ms > 0) or !(stall_ceiling_ms > 0) or margin_in < 0) return false;
        if (cand_wall_ms > stall_ceiling_ms) return false;
        return cand_ms_per_tok * (1.0 + margin_in) < base_ms_per_tok;
    }
};

pub fn roundLoses(round_ms: f64, tokens_per_round: f64, serial_ms: f64) bool {
    return Profitability.msPerTokLoses(round_ms, tokens_per_round, serial_ms, DEFAULT_MARGIN);
}

pub const Action = enum { round, plain };

const window_rounds = 8;
const probe_ticks = 3;
const retrial_tokens = 64;
const retrial_cap = 8 * retrial_tokens;
const reprobe_tokens = 512;
const decay = 0.95;

/// Optional fast micro-backoff for bimodal parallel block drafts (`edge`/`owed`/`period`).
pub const FastBackoffConfig = struct {
    edge_start: f32 = 10.0,
    edge_keep: f32 = 0.8,
    edge_gain: f32 = 0.2,
    max_period: u32 = 16,
    /// When true, a winning round (`saved >= 0`) does not trigger new backoff debt while `edge` recovers
    /// and resets the exponential backoff `period` back to 1.
    only_on_loss: bool = false,
    /// Minimum consecutive losing rounds (`saved < 0`) required before scheduling backoff debt (`1` = immediate).
    min_loss_streak: u32 = 1,
    /// Optional cap on single-round negative `saved` as a fraction of `plain_ref_ms` (`null` = uncapped).
    /// Bounds transient cold-SSD-miss latency spikes so one slow miss cannot wipe out positive `edge`.
    max_loss_frac: ?f32 = null,
};

pub const EpisodeConfig = struct {
    margin: f64 = DEFAULT_MARGIN,
    window_rounds: u32 = window_rounds,
    probe_ticks: u32 = probe_ticks,
    retrial_tokens: u32 = retrial_tokens,
    retrial_cap: u32 = retrial_cap,
    reprobe_tokens: u32 = reprobe_tokens,
    decay: f64 = decay,
    /// When true, plain episode ticks 2 and 3 (scaled by `batch_tokens`) compute a fresh
    /// `serial_ms` and invoke `reprice()` once per `.plain` episode.
    episode_reprice: bool = false,
    fast_backoff: ?FastBackoffConfig = null,
};

/// Layer 2: unified episode/probe/reprice/backoff gate.
pub const EpisodeGate = struct {
    cfg: EpisodeConfig = .{},
    mode: enum { rounds, probe, plain } = .rounds,
    ms: f64 = 0,
    tokens: f64 = 0,
    window: u32 = 0,
    serial_ms: ?f64 = null,
    probe_seen: u32 = 0,
    probe_sum: f64 = 0,
    since_probe: u32 = 0,
    plain_tokens: u32 = 0,
    retrial: u32 = retrial_tokens,
    reprobe_scale: u32 = 1,
    trial: bool = false,
    strike: bool = false,
    reprice_first: f64 = 0,
    batch_sig: u64 = 0,
    owed: u32 = 0,
    period: u32 = 1,
    loss_streak: u32 = 0,
    edge: f32 = 10.0,

    pub fn init(cfg: EpisodeConfig) EpisodeGate {
        var c = cfg;
        c.probe_ticks = @max(c.probe_ticks, 2);
        return .{
            .cfg = c,
            .retrial = c.retrial_tokens,
            .edge = if (c.fast_backoff) |fb| fb.edge_start else 10.0,
        };
    }

    pub fn next(self: *EpisodeGate) Action {
        const action: Action = switch (self.mode) {
            .probe => .plain,
            .plain => blk: {
                if (self.plain_tokens < self.retrial) break :blk .plain;
                self.mode = .rounds;
                self.trial = true;
                self.window = 0;
                self.ms = 0;
                self.tokens = 0;
                self.reprice_first = 0;
                if (self.cfg.fast_backoff) |fb| if (fb.only_on_loss) {
                    self.owed = 0;
                    self.period = 1;
                    self.loss_streak = 0;
                    self.edge = @max(self.edge, fb.edge_start);
                };
                break :blk .round;
            },
            .rounds => blk: {
                if (self.window >= self.cfg.window_rounds and (self.serial_ms == null or self.since_probe >= self.cfg.reprobe_tokens *| @max(self.reprobe_scale, 1))) {
                    self.mode = .probe;
                    self.probe_seen = 0;
                    self.probe_sum = 0;
                    self.reprice_first = 0;
                    break :blk .plain;
                }
                break :blk .round;
            },
        };
        if (self.cfg.fast_backoff != null and action == .round and self.owed > 0) {
            self.owed -= 1;
            return .plain;
        }
        return action;
    }

    pub fn probing(self: *const EpisodeGate) bool {
        return self.mode == .probe;
    }

    pub fn nextIsPlainAfter(self: *const EpisodeGate, steps: u32) bool {
        if (self.cfg.fast_backoff != null and self.owed >= steps) return true;
        return switch (self.mode) {
            .probe => self.probe_seen +| steps < @max(self.cfg.probe_ticks, 2),
            .plain => blk: {
                if (self.cfg.episode_reprice and self.plain_tokens < 3 and self.plain_tokens +| steps >= 3) break :blk false;
                break :blk self.plain_tokens +| steps < self.retrial;
            },
            .rounds => false,
        };
    }

    pub fn nextIsPlainAfterPlain(self: *const EpisodeGate) bool {
        return self.nextIsPlainAfter(1);
    }

    pub fn observeRound(self: *EpisodeGate, ms: f64, tokens: u32) void {
        self.observeRoundWithRef(ms, tokens, null);
    }

    pub fn observeRoundWithRef(self: *EpisodeGate, ms: f64, tokens: u32, plain_ref_ms: ?f32) void {
        self.reprice_first = 0;
        if (!std.math.isFinite(ms) or ms <= 0 or tokens == 0) return;
        self.ms = self.ms * self.cfg.decay + ms;
        self.tokens = self.tokens * self.cfg.decay + @as(f64, @floatFromInt(tokens));
        self.window += 1;
        self.since_probe += tokens;
        self.verdict();
        if (self.cfg.fast_backoff) |fb| if (plain_ref_ms) |ref_ms| {
            const round_ms_f32: f32 = @floatCast(ms);
            const raw_saved = @as(f32, @floatFromInt(tokens)) * ref_ms - round_ms_f32;
            if (std.math.isFinite(raw_saved)) {
                const saved = if (fb.max_loss_frac) |frac|
                    @max(raw_saved, -@abs(ref_ms) * frac)
                else
                    raw_saved;
                self.edge = fb.edge_keep * self.edge + fb.edge_gain * saved;
                if (raw_saved < 0) {
                    self.loss_streak +|= 1;
                } else {
                    self.loss_streak = 0;
                    if (fb.only_on_loss) self.period = 1;
                }
                if (self.edge < 0) {
                    const streak_ok = fb.min_loss_streak <= 1 or self.loss_streak >= fb.min_loss_streak;
                    if ((!fb.only_on_loss or raw_saved < 0) and streak_ok) {
                        self.owed = self.period;
                        self.period = @min(self.period * 2, fb.max_period);
                    }
                } else {
                    self.period = 1;
                }
            }
        };
    }

    pub fn observePlain(self: *EpisodeGate, ms: f64) void {
        self.observePlainBatch(ms, 1);
    }

    pub fn observePlainBatch(self: *EpisodeGate, ms: f64, batch_tokens: u32) void {
        if (!std.math.isFinite(ms) or ms <= 0 or batch_tokens == 0) return;
        const was_plain = self.mode == .plain;
        if (!was_plain) self.reprice_first = 0;
        self.plain_tokens +|= batch_tokens;
        if (self.mode == .probe) {
            const ticks = @max(self.cfg.probe_ticks, 2);
            self.probe_seen +|= 1;
            if (self.probe_seen > 1) self.probe_sum += ms;
            if (self.probe_seen < ticks) return;
            self.serial_ms = self.probe_sum / @as(f64, @floatFromInt(ticks - 1));
            self.since_probe = 0;
            self.mode = .rounds;
            self.verdict();
        } else if (self.mode == .plain) {
            self.serial_ms = if (self.serial_ms) |s| 0.8 * s + 0.2 * ms else ms;
        }
        if (self.cfg.episode_reprice) {
            if (was_plain and self.mode == .plain) {
                if (self.plain_tokens == 2 *| batch_tokens) {
                    self.reprice_first = ms;
                } else if (self.plain_tokens == 3 *| batch_tokens and self.reprice_first > 0) {
                    self.reprice((self.reprice_first + ms) / 2.0);
                    self.reprice_first = 0;
                }
            } else {
                self.reprice_first = 0;
            }
        }
    }

    pub fn observeLookup(self: *EpisodeGate, tokens: u32) void {
        self.plain_tokens +|= tokens;
        self.since_probe +|= tokens;
    }

    pub fn reprice(self: *EpisodeGate, fresh_ms: f64) void {
        if (self.mode != .plain or !std.math.isFinite(fresh_ms) or fresh_ms <= 0) return;
        self.serial_ms = fresh_ms;
        if (std.math.isFinite(self.ms) and self.ms > 0 and
            std.math.isFinite(self.tokens) and self.tokens > 0 and
            !Profitability.msPerTokLoses(self.ms, self.tokens, fresh_ms, self.cfg.margin))
        {
            self.plain_tokens = self.retrial;
        }
    }

    pub fn resetOnBatchChange(self: *EpisodeGate, sig: u64) void {
        if (sig == self.batch_sig) return;
        self.batch_sig = sig;
        if (self.mode == .plain) {
            self.mode = .rounds;
            self.window = 0;
            self.ms = 0;
            self.tokens = 0;
            self.strike = false;
            self.trial = false;
            self.plain_tokens = 0;
            self.reprice_first = 0;
        }
    }

    fn verdict(self: *EpisodeGate) void {
        if (self.mode != .rounds or self.window < self.cfg.window_rounds) return;
        const serial = self.serial_ms orelse return;
        if (!Profitability.msPerTokLoses(self.ms, self.tokens, serial, self.cfg.margin)) {
            self.trial = false;
            self.strike = false;
            self.retrial = self.cfg.retrial_tokens;
            return;
        }
        if (!self.trial and !self.strike) {
            self.strike = true;
            self.window = 0;
            self.ms = 0;
            self.tokens = 0;
            return;
        }
        self.strike = false;
        if (self.trial) self.retrial = @min(self.retrial * 2, self.cfg.retrial_cap);
        self.trial = false;
        self.mode = .plain;
        self.plain_tokens = 0;
        self.reprice_first = 0;
    }
};

pub const Gate = EpisodeGate;

/// Layer 3a: sticky post-warmup gate with 2-phase (warmup + post-warmup) snapshot.
pub const StickyWarmupGate = struct {
    warmup_rounds: u64 = 8,
    margin: f64 = DEFAULT_MARGIN,
    open: bool = false,
    base_attempted: u64 = 0,
    base_accepted: u64 = 0,
    base_wall_ms: f64 = 0,

    pub fn windowShouldDisable(
        warmup_rounds: u64,
        margin_in: f64,
        attempted: u64,
        accepted: u64,
        wall_ms: f64,
        serial_ms_tok: ?f32,
        fallback_break_even_accepted: f32,
    ) bool {
        if (attempted < warmup_rounds or attempted == 0) return false;
        if (serial_ms_tok) |serial| {
            if (std.math.isFinite(serial) and serial > 0) {
                const emitted: f64 = @floatFromInt(attempted + accepted);
                return Profitability.msPerTokLoses(wall_ms, emitted, @as(f64, serial), margin_in);
            }
        }
        const avg = @as(f32, @floatFromInt(accepted)) / @as(f32, @floatFromInt(attempted));
        return avg < fallback_break_even_accepted;
    }

    pub fn shouldDisable(
        self: *StickyWarmupGate,
        attempted: u64,
        accepted: u64,
        wall_ms: f64,
        serial_ms_tok: ?f32,
        fallback_break_even_accepted: f32,
    ) bool {
        if (attempted < self.warmup_rounds) return false;
        if (!self.open) {
            self.open = true;
            self.base_attempted = attempted;
            self.base_accepted = accepted;
            self.base_wall_ms = wall_ms;
            return false;
        }
        if (attempted < self.base_attempted or accepted < self.base_accepted) return false;
        return windowShouldDisable(
            self.warmup_rounds,
            self.margin,
            attempted - self.base_attempted,
            accepted - self.base_accepted,
            wall_ms - self.base_wall_ms,
            serial_ms_tok,
            fallback_break_even_accepted,
        );
    }
};

/// Consecutive rounds that must vote serial in `BucketConfirmGate`.
pub const BUCKET_CONFIRM_ROUNDS: u32 = 3;

/// Rounds in the realized price window. Full-window-only: a restore's warmup rounds must not vote.
pub const PRICE_WINDOW_LEN: u32 = 16;

/// This request's realized ms per emitted token over a trailing window of speculative rounds.
pub const PriceWindow = struct {
    ms: [PRICE_WINDOW_LEN]f32 = @splat(0),
    tok: [PRICE_WINDOW_LEN]f32 = @splat(0),
    idx: u32 = 0,
    filled: u32 = 0,

    pub fn reset(self: *PriceWindow) void {
        self.idx = 0;
        self.filled = 0;
    }

    pub fn observe(self: *PriceWindow, round_ms: f32, emitted: f32, width_trial: bool) void {
        if (width_trial) return;
        if (!std.math.isFinite(round_ms) or !(round_ms > 0)) return;
        if (!std.math.isFinite(emitted) or !(emitted > 0)) return;
        const i = self.idx % PRICE_WINDOW_LEN;
        self.ms[i] = round_ms;
        self.tok[i] = emitted;
        self.idx +%= 1;
        if (self.filled < PRICE_WINDOW_LEN) self.filled += 1;
    }

    pub fn msPerTok(self: *const PriceWindow) ?f32 {
        if (self.filled < PRICE_WINDOW_LEN) return null;
        var ms: f32 = 0;
        var tok: f32 = 0;
        for (self.ms, self.tok) |m, t| {
            ms += m;
            tok += t;
        }
        if (!(ms > 0) or !(tok > 0)) return null;
        const v = ms / tok;
        return if (std.math.isFinite(v)) v else null;
    }
};

pub const BucketVote = enum { undecided, mtp, serial };
pub const BucketArm = enum { undecided, mtp, serial };
pub const BucketAction = enum { none, to_serial, to_mtp };

pub fn dualPriceVote(
    table_ms_tok: ?f32,
    window_ms_tok: ?f32,
    serial_ms_tok: ?f32,
    margin_in: f32,
) BucketVote {
    const tbl = table_ms_tok orelse return .undecided;
    const win = window_ms_tok orelse return .undecided;
    const ser = serial_ms_tok orelse return .undecided;
    if (!std.math.isFinite(tbl) or !(tbl > 0)) return .undecided;
    if (!std.math.isFinite(win) or !(win > 0)) return .undecided;
    if (!std.math.isFinite(ser) or !(ser > 0)) return .undecided;
    if (!std.math.isFinite(margin_in) or margin_in < 0) return .undecided;
    return if (Profitability.msPerTokRateLosesF32(tbl, ser, margin_in) and
        Profitability.msPerTokRateLosesF32(win, ser, margin_in)) .serial else .mtp;
}

/// Layer 3b: bucketed-table dual-confirmation gate (Rank-0 home of `MtpAdaptive`).
pub const BucketConfirmGate = struct {
    arm: BucketArm = .undecided,
    confirm: u32 = 0,
    bucket: ?usize = null,
    reentry_declined: bool = false,
    sticky_serial: bool = false,
    last_round: ?u32 = null,
    switches: u32 = 0,
    serial_own: ?usize = null,

    pub const vote = dualPriceVote;

    pub fn round(self: *BucketConfirmGate, round_idx: u32, bucket: usize, v: BucketVote, need: u32) BucketAction {
        if (self.sticky_serial) return .none;
        if (self.last_round) |r| {
            if (r == round_idx) return .none;
        }
        self.last_round = round_idx;
        if (self.bucket == null or self.bucket.? != bucket) {
            self.bucket = bucket;
            self.confirm = 0;
        }
        switch (v) {
            .undecided => {
                self.confirm = 0;
                return .none;
            },
            .mtp => {
                self.confirm = 0;
                self.arm = .mtp;
                return .none;
            },
            .serial => {
                self.confirm += 1;
                if (self.confirm < @max(@as(u32, 1), need)) return .none;
                self.confirm = 0;
                self.arm = .serial;
                self.serial_own = null;
                self.switches += 1;
                return .to_serial;
            },
        }
    }

    pub fn declineReentry(self: *BucketConfirmGate) void {
        self.arm = .serial;
        self.reentry_declined = true;
    }

    pub fn stickSerial(self: *BucketConfirmGate) void {
        self.arm = .serial;
        self.sticky_serial = true;
    }

    pub fn serialTickAt(self: *BucketConfirmGate, bucket: usize, own: usize) BucketAction {
        if (self.arm == .serial and !self.sticky_serial and !self.reentry_declined) {
            const at = self.serial_own orelse own;
            self.serial_own = at;
            if (own != at) return self.reopen(bucket);
        }
        return self.serialTick(bucket);
    }

    pub fn serialTick(self: *BucketConfirmGate, bucket: usize) BucketAction {
        if (self.sticky_serial) return .none;
        if (self.reentry_declined) return .none;
        if (self.arm != .serial) return .none;
        if (self.bucket) |b| {
            if (b == bucket) return .none;
        }
        return self.reopen(bucket);
    }

    fn reopen(self: *BucketConfirmGate, bucket: usize) BucketAction {
        self.bucket = bucket;
        self.confirm = 0;
        self.serial_own = null;
        self.arm = .undecided;
        self.switches += 1;
        return .to_mtp;
    }
};
