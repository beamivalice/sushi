//! Rank 0 pure MLX-free speculative width pickers, online confidence calibration,
//! solo verify-width policy (`SoloPolicy`), and grouped width allocator / scheduler state
//! (`GroupSchedState`, `allocateGroupWidths*`, `pickPlannedTemplate`, `TemplateList`).
const std = @import("std");
const cost_model = @import("cost_model.zig");
const mtp_lookup = @import("../mtp_lookup.zig");
const spec_types = @import("types.zig");
const unit_call = @import("../unit_call.zig");
const unit_split = @import("../unit_split.zig");

pub const MAX_ROWS = cost_model.MAX_ROWS;
pub const MAX_DRAFTS = cost_model.MAX_DRAFTS;
pub const Costs = cost_model.Costs;
pub const max_rows = spec_types.max_rows;

/// NaN/Inf-safe probability clamping into `[0, 1]`.
pub fn unitProb(x: f64) f64 {
    return if (std.math.isFinite(x)) std.math.clamp(x, 0.0, 1.0) else 0.0;
}

/// NaN/Inf-safe f32 probability clamping into `[0, 1]`.
pub fn unitProbF32(x: f32) f32 {
    return if (std.math.isFinite(x)) std.math.clamp(x, 0.0, 1.0) else 0.0;
}

/// Logistic sigmoid `1 / (1 + exp(-x))` for raw drafter confidence logits.
pub fn sigmoidF32(x: f32) f32 {
    return 1.0 / (1.0 + @exp(-x));
}

/// Raw drafter confidence logit (unbounded `f32`, prior to sigmoid).
/// Distinct from `UnitProb` so logits cannot be passed directly into probability-domain
/// calibration or survival math (prevents double-sigmoid / logit-as-probability bugs).
pub const ConfLogit = struct {
    raw: f32,

    pub inline fn fromRaw(z: f32) ConfLogit {
        return .{ .raw = z };
    }

    pub inline fn isFinite(self: ConfLogit) bool {
        return std.math.isFinite(self.raw);
    }

    pub inline fn toProb(self: ConfLogit) UnitProb {
        return UnitProb.fromLogit(self);
    }

    pub inline fn toProbFinite(self: ConfLogit) ?UnitProb {
        return UnitProb.fromLogitFinite(self);
    }
};

/// Probability clamped into `[0, 1]` (non-finite inputs map to `0.0`).
/// Distinct from `ConfLogit` so probability-domain code never accepts raw logits.
pub const UnitProb = struct {
    raw: f32,

    pub const zero: UnitProb = .{ .raw = 0.0 };
    pub const one: UnitProb = .{ .raw = 1.0 };

    pub inline fn clamp(p: f32) UnitProb {
        return .{ .raw = unitProbF32(p) };
    }

    /// Returns `null` for non-finite inputs (`NaN` / `±Inf`) so online calibration can skip
    /// corrupt samples rather than recording them as `0.0`-confidence misses in bin 0.
    pub inline fn fromFinite(p: f32) ?UnitProb {
        if (!std.math.isFinite(p)) return null;
        return .{ .raw = std.math.clamp(p, 0.0, 1.0) };
    }

    pub inline fn fromLogit(z: ConfLogit) UnitProb {
        return clamp(sigmoidF32(z.raw));
    }

    /// Converts a raw confidence logit to `UnitProb`, returning `null` for non-finite logits
    /// (`NaN` / `±Inf`) so `Calibration.observeLogit` skips corrupt logits instead of binning them.
    pub inline fn fromLogitFinite(z: ConfLogit) ?UnitProb {
        if (!std.math.isFinite(z.raw)) return null;
        return clamp(sigmoidF32(z.raw));
    }

    pub inline fn asF64(self: UnitProb) f64 {
        return unitProb(@floatCast(self.raw));
    }
};

/// Number of drafted tokens (`d`, excluding the root `t1` token).
/// Distinct from `VerifyRows` (`r = d + 1`) to eliminate draft-vs-verify off-by-one bugs.
pub const DraftCount = struct {
    n: u32,

    pub const zero: DraftCount = .{ .n = 0 };

    pub inline fn fromUsize(x: usize) DraftCount {
        return .{ .n = @intCast(@min(x, std.math.maxInt(u32))) };
    }

    pub inline fn asUsize(self: DraftCount) usize {
        return self.n;
    }

    pub inline fn verifyRows(self: DraftCount) VerifyRows {
        return .{ .n = self.n +| 1 };
    }

    pub inline fn min(self: DraftCount, other: DraftCount) DraftCount {
        return .{ .n = @min(self.n, other.n) };
    }
};

/// Number of verification rows (`r = d + 1`, including the root `t1` token; `1` = plain step).
/// Distinct from `DraftCount` (`d = r -| 1`).
pub const VerifyRows = struct {
    n: u32,

    pub const plain: VerifyRows = .{ .n = 1 };

    pub inline fn fromUsize(x: usize) VerifyRows {
        return .{ .n = @intCast(@min(x, std.math.maxInt(u32))) };
    }

    pub inline fn asUsize(self: VerifyRows) usize {
        return self.n;
    }

    pub inline fn drafts(self: VerifyRows) DraftCount {
        return .{ .n = self.n -| 1 };
    }

    pub inline fn clamp(self: VerifyRows, lo: VerifyRows, hi: VerifyRows) VerifyRows {
        return .{ .n = std.math.clamp(self.n, lo.n, hi.n) };
    }
};

comptime {
    std.debug.assert(@sizeOf(ConfLogit) == @sizeOf(f32));
    std.debug.assert(@sizeOf(UnitProb) == @sizeOf(f32));
    std.debug.assert(@sizeOf(DraftCount) == @sizeOf(u32));
    std.debug.assert(@sizeOf(VerifyRows) == @sizeOf(u32));
}

// ── Single-slot verify width picker & confidence calibration ──

pub const Choice = struct {
    /// Rows to verify, t1 included (1 = no draft is worth its row).
    rows: VerifyRows,
    /// Expected tokens the round emits.
    tokens: f32,
};

/// A row count within this fraction of the best rate loses to the cheaper one: the model is not that
/// exact, and a verify's cost is certain where its tokens are not.
const ROW_TIE: f32 = 0.02;

fn SurvivalSliceElem(comptime SliceT: type) type {
    const ti = @typeInfo(SliceT);
    if (ti == .pointer) {
        if (ti.pointer.size == .slice) return ti.pointer.child;
        if (ti.pointer.size == .one) {
            const cti = @typeInfo(ti.pointer.child);
            if (cti == .array) return cti.array.child;
        }
    }
    @compileError("survivalDraftCount expects a slice of UnitProb (or legacy f32)");
}

fn SurvivalReturn(comptime SliceT: type, comptime TauT: type) type {
    const Elem = SurvivalSliceElem(SliceT);
    if (Elem == ConfLogit or TauT == ConfLogit) {
        @compileError("survivalDraftCount expects UnitProb, not ConfLogit; convert via UnitProb.fromLogit");
    }
    if (Elem == UnitProb and TauT == UnitProb) return DraftCount;
    if (Elem == f32 and (TauT == f32 or TauT == comptime_float)) return usize;
    @compileError("survivalDraftCount expects ([]const UnitProb, UnitProb) or legacy ([]const f32, f32)");
}

/// Strict branded cumulative survival cutoff over `UnitProb` probabilities.
pub fn survivalDraftCountProbs(p: []const UnitProb, tau: UnitProb) DraftCount {
    if (!std.math.isFinite(tau.raw) or tau.raw <= 0.0) return DraftCount.fromUsize(p.len);
    if (tau.raw > 1.0) return DraftCount.zero;
    var alive: f32 = 1.0;
    var kept: u32 = 0;
    for (p) |pk| {
        alive *= UnitProb.clamp(pk.raw).raw;
        if (alive < tau.raw) break;
        kept += 1;
    }
    return .{ .n = kept };
}

/// Cumulative survival cutoff: returns the number of leading drafts (`0..p.len`) whose
/// cumulative acceptance probability `prod_{j=0..k} clamp(p[j], 0, 1)` stays `>= tau`.
/// Returns `p.len` when `tau <= 0` or non-finite.
/// Accepts `([]const UnitProb, UnitProb) -> DraftCount` (rejecting `ConfLogit` at compile time);
/// legacy `([]const f32, f32) -> usize` callers stay source-compatible until Wave T4.
pub fn survivalDraftCount(p: anytype, tau: anytype) SurvivalReturn(@TypeOf(p), @TypeOf(tau)) {
    const Elem = SurvivalSliceElem(@TypeOf(p));
    if (Elem == UnitProb) {
        const slice: []const UnitProb = p;
        return survivalDraftCountProbs(slice, tau);
    }
    const slice: []const f32 = p;
    const tau_f32: f32 = tau;
    if (!std.math.isFinite(tau_f32) or tau_f32 <= 0.0) return slice.len;
    if (tau_f32 > 1.0) return 0;
    var alive: f32 = 1.0;
    var kept: usize = 0;
    for (slice) |pk| {
        alive *= UnitProb.clamp(pk).raw;
        if (alive < tau_f32) break;
        kept += 1;
    }
    return kept;
}

/// The row count with the best expected tokens per unit cost. `p[k]` is the probability that draft k is
/// accepted given drafts 0..k-1 were.
pub fn chooseRows(p: []const UnitProb, costs: *const Costs) Choice {
    const n: usize = @min(p.len, MAX_DRAFTS);
    var tokens: [MAX_ROWS + 1]f32 = undefined;
    tokens[1] = 1;
    var alive: f32 = 1;
    for (p[0..n], 0..) |pk, k| {
        alive *= UnitProb.clamp(pk.raw).raw;
        tokens[k + 2] = tokens[k + 1] + alive;
    }
    return bestRows(&tokens, DraftCount.fromUsize(n), costs);
}

fn bestRows(tokens: *const [MAX_ROWS + 1]f32, n: DraftCount, costs: *const Costs) Choice {
    const max_r: usize = n.verifyRows().asUsize();
    var best: f32 = 0;
    for (1..max_r + 1) |r| best = @max(best, tokens[r] / costs[r]);
    for (1..max_r + 1) |r| {
        if (tokens[r] / costs[r] >= best * (1 - ROW_TIE)) return .{ .rows = VerifyRows.fromUsize(r), .tokens = tokens[r] };
    }
    return .{ .rows = VerifyRows.plain, .tokens = 1 };
}

/// Probability that a draft is accepted given its predecessors were, by the drafter's confidence in it:
/// online bins over `-log10(1 - conf)`, each pulled toward a logistic prior by a few pseudo-counts and
/// forgetting its old rounds, so a change of content class re-calibrates in a few rounds.
pub const Calibration = struct {
    const BINS = 12;
    const PER_UNIT: f32 = 4;
    const PRIOR_WEIGHT: f32 = 3;
    pub const KEEP: f32 = 0.97;

    identity_prior: bool = false,
    hit: [BINS]f32 = @splat(0),
    seen: [BINS]f32 = @splat(0),

    fn ProbReturn(comptime T: type) type {
        return switch (T) {
            UnitProb => UnitProb,
            f32, comptime_float => f32,
            ConfLogit => @compileError("Calibration.probability expects UnitProb, not ConfLogit; call probabilityFromLogit or UnitProb.fromLogit"),
            else => @compileError("Calibration.probability expects UnitProb (or legacy f32 probability)"),
        };
    }

    fn axis(p: UnitProb) f32 {
        const c = UnitProb.fromFinite(p.raw) orelse return 0;
        return -std.math.log10(@max(1 - c.raw, 1e-3));
    }

    pub fn bin(p: UnitProb) usize {
        return @min(BINS - 1, @as(usize, @intFromFloat(axis(p) * PER_UNIT)));
    }

    pub fn prior(p: UnitProb) f32 {
        return 1 / (1 + @exp(-(-1.15 + 1.58 * axis(p))));
    }

    /// Strict branded calibration lookup in probability domain `[0, 1]`.
    pub fn probabilityProb(self: *const Calibration, p: UnitProb) UnitProb {
        const c = UnitProb.fromFinite(p.raw) orelse return UnitProb.zero;
        const b = bin(c);
        if (self.identity_prior) return UnitProb.clamp(c.raw + self.hit[b] / (self.seen[b] + PRIOR_WEIGHT));
        return UnitProb.clamp((self.hit[b] + PRIOR_WEIGHT * prior(c)) / (self.seen[b] + PRIOR_WEIGHT));
    }

    /// Converts a raw confidence logit `z` into a calibrated `UnitProb` (maps `NaN` to `UnitProb.zero`
    /// without consulting bin 0, while mapping `±Inf` via `sigmoidF32`).
    pub fn probabilityFromLogit(self: *const Calibration, z: ConfLogit) UnitProb {
        const p = UnitProb.fromFinite(sigmoidF32(z.raw)) orelse return UnitProb.zero;
        return self.probabilityProb(p);
    }

    /// Calibrates a `UnitProb` (returning `UnitProb`). Rejects `ConfLogit` at compile time.
    /// Legacy `f32` probability callers outside `spec/planner.zig` stay source-compatible until Wave T4.
    pub fn probability(self: *const Calibration, conf: anytype) ProbReturn(@TypeOf(conf)) {
        const T = @TypeOf(conf);
        if (T == UnitProb) return self.probabilityProb(conf);
        const p = UnitProb.fromFinite(@as(f32, conf)) orelse return 0;
        return self.probabilityProb(p).raw;
    }

    pub fn observe(self: *Calibration, p: UnitProb, accepted: bool) void {
        const c = UnitProb.fromFinite(p.raw) orelse return;
        const b = bin(c);
        const outcome: f32 = if (accepted) 1 else 0;
        const sample = if (self.identity_prior) outcome - c.raw else outcome;
        self.hit[b] = self.hit[b] * KEEP + sample;
        self.seen[b] = self.seen[b] * KEEP + 1;
    }

    /// Observes a raw confidence logit `z`, skipping non-finite logits (`NaN` / `±Inf`).
    pub fn observeLogit(self: *Calibration, z: ConfLogit, accepted: bool) void {
        const p = UnitProb.fromLogitFinite(z) orelse return;
        self.observe(p, accepted);
    }

    pub fn observeRoundProbs(self: *Calibration, probs: []const UnitProb, drafts: DraftCount, accepted: u32) void {
        const m: usize = @min(@min(drafts.asUsize(), probs.len), MAX_DRAFTS);
        for (0..m) |k| {
            if (k > accepted) break;
            self.observe(probs[k], k < accepted);
        }
    }

    pub fn observeRound(self: *Calibration, conf: []const f32, drafts: u32, accepted: u32) void {
        const m: usize = @min(@min(drafts, conf.len), MAX_DRAFTS);
        for (0..m) |k| {
            if (k > accepted) break;
            const p = UnitProb.fromFinite(conf[k]) orelse continue;
            self.observe(p, k < accepted);
        }
    }

    pub fn observeTree(self: *Calibration, conf: []const f32, parents: []const i32, count: usize, accepted: []const u32) void {
        var on_path: [16]bool = @splat(false);
        for (accepted) |row| on_path[row] = true;
        for (1..@min(count, @min(conf.len, 16))) |row| {
            if (on_path[@intCast(parents[row])]) {
                const p = UnitProb.fromFinite(conf[row]) orelse continue;
                self.observe(p, on_path[row]);
            }
        }
    }
};

/// Offset 0 (`d1`) starts at its raw confidence with a 30-count prior so short runs don't over-react to noise.
pub fn identityCalibration() Calibration {
    return .{ .identity_prior = true, .seen = @splat(30) };
}

/// Offsets `k >= 1` (`d2..`) calibrate separately from `k == 0` with an unbiased 24-count prior.
pub fn tailCalibration() Calibration {
    return .{ .identity_prior = true, .seen = @splat(24) };
}

/// Rows for a tree of drafts in the order taken (`parents[k]` is a draft index before k, or -1 under t1; `conf[k]`
/// the drafter's probability of draft k among its siblings).
pub fn chooseTreeRows(calib: *const Calibration, parents: []const i32, conf: []const f32, costs: *const Costs) Choice {
    const n: usize = @min(@min(parents.len, conf.len), MAX_DRAFTS);
    var tokens: [MAX_ROWS + 1]f32 = undefined;
    var path: [MAX_DRAFTS]f32 = undefined;
    tokens[1] = 1;
    for (0..n) |k| {
        const own = if (UnitProb.fromFinite(conf[k])) |p| calib.probability(p) else UnitProb.zero;
        path[k] = own.raw * (if (parents[k] < 0) 1 else path[@intCast(parents[k])]);
        tokens[k + 2] = tokens[k + 1] + path[k];
    }
    return bestRows(&tokens, DraftCount.fromUsize(n), costs);
}

pub fn pickTreeRows(calib: *const Calibration, parents: []const i32, conf: []const f32, min: u32, max: u32, costs: *const Costs) u32 {
    return chooseTreeRows(calib, parents, conf, costs).rows.clamp(.{ .n = min }, .{ .n = max }).n;
}

pub fn pickRowsFor(calib: *const Calibration, conf: []const f32, min: u32, max: u32, costs: *const Costs) u32 {
    var p: [MAX_DRAFTS]UnitProb = undefined;
    const n = @min(conf.len, p.len);
    for (conf[0..n], p[0..n]) |c, *out| {
        out.* = if (UnitProb.fromFinite(c)) |up| calib.probability(up) else UnitProb.zero;
    }
    return chooseRows(p[0..n], costs).rows.clamp(.{ .n = min }, .{ .n = max }).n;
}

pub fn pickRows(calib: *const Calibration, conf: []const f32, min: u32, max: u32) u32 {
    const costs = cost_model.ladder();
    return pickRowsFor(calib, conf, min, max, &costs);
}

// ── Solo block-drafter verify-width policy ──

/// The verify widths `--mtp-min-depth` / `--mtp-max-depth` leave a round: depth is the drafts a round verifies, so a
/// width is depth + 1. A depth past the checkpoint's block clamps to it (`clamped`), never an error.
pub const Range = struct {
    min_rows: u32 = 1,
    max_rows: u32,
    clamped: bool = false,

    pub fn of(b: spec_types.Bounds, block_drafts: u32) Range {
        const cap: DraftCount = .{ .n = if (b.max == 0) block_drafts else @min(b.max, block_drafts) };
        if (b.pinned()) |d| {
            const rows = (DraftCount{ .n = @min(d, block_drafts) }).verifyRows();
            return .{ .min_rows = rows.n, .max_rows = rows.n, .clamped = d > block_drafts };
        }
        const floor: DraftCount = .{ .n = if (b.min <= 1) 0 else @min(b.min, cap.n) };
        return .{
            .min_rows = floor.verifyRows().n,
            .max_rows = cap.verifyRows().n,
            .clamped = (b.max > block_drafts) or (b.min > block_drafts),
        };
    }

    pub inline fn minRows(self: Range) VerifyRows {
        return .{ .n = self.min_rows };
    }

    pub inline fn maxRows(self: Range) VerifyRows {
        return .{ .n = self.max_rows };
    }

    pub inline fn minDrafts(self: Range) DraftCount {
        return self.minRows().drafts();
    }

    pub inline fn maxDrafts(self: Range) DraftCount {
        return self.maxRows().drafts();
    }

    pub fn floored(self: Range) bool {
        return self.min_rows > 1;
    }
};

pub const SoloPolicy = struct {
    pub const short_drafts: u32 = 2;
    pub const draft_ladder = [_]u32{ 2, 5, 8, 12, 15 };
    const ladder_up_thresh = [_]u32{ 2, 5, 7, 10, std.math.maxInt(u32) };
    const ladder_down_thresh = [_]u32{ 0, 1, 4, 6, 9 };
    const ladder_start_rung: u8 = 1;
    const ladder_down_streak: u8 = 2;
    const group_burst_up_streak: u8 = 2;

    comptime {
        std.debug.assert(draft_ladder.len == ladder_up_thresh.len);
        std.debug.assert(draft_ladder.len == ladder_down_thresh.len);
        std.debug.assert(draft_ladder[ladder_start_rung] == spec_types.default_block);
    }

    pub const gate_cfg: cost_model.EpisodeConfig = .{
        .margin = 0.12,
        .episode_reprice = true,
        .fast_backoff = .{
            .only_on_loss = true,
            .min_loss_streak = 3,
            .max_loss_frac = 0.5,
        },
    };

    /// Resident loads (`prior < 5 ms`) skip twitchy 5-round `fast_backoff` so bimodal prose miss streaks
    /// do not spiral into `owed = 1, 2, 4, 8, 16` plain rounds while `EpisodeGate`'s 8-round verdict still
    /// gates genuinely unprofitable speculation off cleanly.
    pub const resident_gate_cfg: cost_model.EpisodeConfig = .{
        .episode_reprice = true,
        .fast_backoff = null,
    };

    low_stages: u2 = 0,
    draft_rung: u8 = ladder_start_rung,
    rung_low_streak: u8 = 0,
    /// EMA of `draft_ms` at `<= default_block` rungs on wide-block policies (`max_d > default_block`).
    /// Snapshotted on the first wide-rung observation so `B=8..15` draft timings (tracked in `cost.draft_ms`
    /// for `costs()`) cannot inflate `allowShortDraftClamp()` and falsely clamp `5 -> 2` after stepping down.
    base_draft_ms: ?f32 = null,
    gate: cost_model.EpisodeGate = cost_model.EpisodeGate.init(gate_cfg),
    calib: Calibration = identityCalibration(),
    calib_tail: Calibration = tailCalibration(),
    /// How the drafts of the request's solo copy rounds held; the stage drafts' calibration never sees them.
    copy_accept: CopyAcceptTracker = .{},
    cost: cost_model.SoloCost = .{},
    group_prior_hits: f32 = group_prior_init,
    group_prior_trials: f32 = 1.0,
    group_accept_prior: f32 = group_prior_init,
    /// Grouped wide-block (`max_d > default_block`) burst ladder state: keeps grouped slots at
    /// `default_block` (5) by default so single-slot flukes or plain-pruned slots never tax all
    /// concurrent slots in batched drafting (`max(widths)` Markov steps + extra stage/LM-head rows).
    /// Widens past `default_block` only after `group_burst_up_streak` consecutive full-rung saturations
    /// and immediately steps back down on any round that does not use the widened tail or gets plain-pruned.
    group_draft_rung: u8 = ladder_start_rung,
    group_burst_streak: u8 = 0,
    group_low_streak: u8 = 0,
    range: Range = .{ .max_rows = spec_types.default_block + 1 },

    const group_prior_init: f32 = 0.75;
    const group_prior_min: f32 = 0.05;
    const group_prior_max: f32 = 0.98;
    const group_prior_ema: f32 = 0.75;

    pub fn init(bounds: spec_types.Bounds, block_drafts: u32) SoloPolicy {
        return initWithPriors(bounds, block_drafts, null);
    }

    pub fn initWithPriors(bounds: spec_types.Bounds, block_drafts: u32, priors: ?cost_model.SoloCostPriors) SoloPolicy {
        var p: SoloPolicy = .{ .range = Range.of(bounds, block_drafts) };
        if (priors) |pr| {
            p.cost = cost_model.SoloCost.fromPriors(pr);
            if (!p.isStreamedCost()) p.gate = cost_model.EpisodeGate.init(resident_gate_cfg);
        }
        return p;
    }

    fn ladderTopRung(max_drafts_allowed: u32) u8 {
        for (draft_ladder, 0..) |w, i| {
            if (w >= max_drafts_allowed) return @intCast(i);
        }
        return @intCast(draft_ladder.len - 1);
    }

    inline fn ladderFloorRung(self: *const SoloPolicy) u8 {
        return if (self.allowShortDraftClamp()) 0 else ladder_start_rung;
    }

    fn syncDraftRungFloor(self: *SoloPolicy) void {
        const max_d = self.range.maxDrafts().n;
        if (max_d <= spec_types.default_block or self.range.min_rows != 1) return;
        const top = ladderTopRung(max_d);
        const floor_rung = self.ladderFloorRung();
        if (self.draft_rung > top) self.draft_rung = top;
        if (self.draft_rung < floor_rung) self.draft_rung = floor_rung;
        if (self.draft_rung <= floor_rung) self.rung_low_streak = 0;
    }

    fn updateDraftLadder(self: *SoloPolicy, accepted: u32, allow_demote: bool) void {
        const max_d = self.range.maxDrafts().n;
        if (max_d <= spec_types.default_block or self.range.min_rows != 1) return;
        const top = ladderTopRung(max_d);
        const floor_rung = self.ladderFloorRung();
        self.syncDraftRungFloor();
        const r = self.draft_rung;
        if (r < top and accepted >= ladder_up_thresh[r]) {
            self.draft_rung = r + 1;
            self.rung_low_streak = 0;
        } else if (r > floor_rung and accepted < ladder_down_thresh[r]) {
            if (!allow_demote) return;
            self.rung_low_streak +|= 1;
            if (self.rung_low_streak >= ladder_down_streak) {
                self.draft_rung = r - 1;
                self.rung_low_streak = 0;
            }
        } else {
            self.rung_low_streak = 0;
        }
    }

    pub fn next(self: *SoloPolicy) cost_model.Action {
        self.cost.tick();
        if (self.range.floored()) return .round;
        return self.gate.next();
    }

    /// True when verify row scaling is SSD-streamed rather than a resident/TP load
    /// (decoupled from `cost.prior` so slower non-NAX resident loads stay on resident gating).
    inline fn isStreamedCost(self: *const SoloPolicy) bool {
        return self.cost.streamed;
    }

    /// True when clamping drafts below `default_block` (5 -> 2) saves real cost:
    /// streamed loads or spiky drafters (`draft_ms >= 0.20 * plain_ms`).
    inline fn allowShortDraftClamp(self: *const SoloPolicy) bool {
        if (self.isStreamedCost()) return true;
        const d = self.base_draft_ms orelse self.cost.draft_ms;
        if (!std.math.isFinite(d) or !std.math.isFinite(self.cost.plain_ms)) return false;
        return self.cost.plain_ms > 0 and d > 0 and d >= 0.20 * self.cost.plain_ms;
    }

    pub fn draftLimit(self: *const SoloPolicy) ?u32 {
        if (self.range.min_rows != 1) return null;
        const max_d = self.range.maxDrafts().n;
        if (max_d > spec_types.default_block) {
            const top = ladderTopRung(max_d);
            const r = @min(@max(self.draft_rung, self.ladderFloorRung()), top);
            return if (r >= top) null else draft_ladder[r];
        }
        // Only skip short_drafts clamping on fast resident/TP drafters (`prior < 5 ms`) where
        // extra verify rows and draft stages are cheap; streamed loads pay real draft + SSD-miss row cost.
        return if (self.low_stages == 3 and self.allowShortDraftClamp()) short_drafts else null;
    }

    /// Grouped draft-width cap for this slot under the live grouped `allow_short_clamp` decision.
    /// Strictly identical to `draftLimit()` when `max_d <= default_block` (zero behavior change on `B <= 5` packs)
    /// or when `--mtp-min-depth` / pinned depth is set (`min_rows != 1`). For wide-block (`B > 5`) packs,
    /// floors resident loads at `default_block` (5) and widens past 5 only via `group_draft_rung`.
    pub fn groupDraftLimit(self: *const SoloPolicy, allow_short_clamp: bool) ?u32 {
        if (self.range.min_rows != 1) return null;
        const max_d = self.range.maxDrafts().n;
        if (max_d <= spec_types.default_block) return self.draftLimit();
        const top = ladderTopRung(max_d);
        const floor_rung: u8 = if (allow_short_clamp) 0 else ladder_start_rung;
        const r = @min(@max(self.group_draft_rung, floor_rung), top);
        return if (r >= top) null else draft_ladder[r];
    }

    /// Updates the grouped wide-block burst ladder after a verified stage-drafter slot round.
    /// No-op when `max_d <= default_block` or `min_rows != 1`.
    pub fn observeGroupDraftOutcome(self: *SoloPolicy, accepted: u32, pld_extended_full: bool, allow_short_clamp: bool) void {
        const max_d = self.range.maxDrafts().n;
        if (max_d <= spec_types.default_block or self.range.min_rows != 1) return;
        const top = ladderTopRung(max_d);
        const floor_rung: u8 = if (allow_short_clamp) 0 else ladder_start_rung;
        if (self.group_draft_rung > top) self.group_draft_rung = top;
        if (self.group_draft_rung < floor_rung) self.group_draft_rung = floor_rung;
        if (self.group_draft_rung <= floor_rung) self.group_low_streak = 0;
        const r = self.group_draft_rung;
        if (r < ladder_start_rung) {
            self.group_burst_streak = 0;
            if (accepted >= ladder_up_thresh[r]) {
                self.group_draft_rung = r + 1;
                self.group_low_streak = 0;
            }
            return;
        }
        if (r == ladder_start_rung) {
            if (r < top and accepted >= ladder_up_thresh[r]) {
                self.group_low_streak = 0;
                self.group_burst_streak +|= 1;
                if (self.group_burst_streak >= group_burst_up_streak) {
                    self.group_draft_rung = r + 1;
                    self.group_burst_streak = 0;
                }
            } else {
                self.group_burst_streak = 0;
                if (r > floor_rung and accepted < ladder_down_thresh[r]) {
                    if (pld_extended_full) return;
                    self.group_low_streak +|= 1;
                    if (self.group_low_streak >= ladder_down_streak) {
                        self.group_draft_rung = r - 1;
                        self.group_low_streak = 0;
                    }
                } else {
                    self.group_low_streak = 0;
                }
            }
            return;
        }
        // Widened grouped rung (`r > ladder_start_rung`): keep widening only while actually accepting
        // tokens past the lower rung (`accepted > draft_ladder[r - 1]`), else drop back one rung
        // immediately so non-bursting slots stop taxing all sibling slots in `draftBatch`.
        self.group_low_streak = 0;
        const prev_rung_w = draft_ladder[r - 1];
        if (r < top and accepted >= ladder_up_thresh[r]) {
            self.group_burst_streak +|= 1;
            if (self.group_burst_streak >= group_burst_up_streak) {
                self.group_draft_rung = r + 1;
                self.group_burst_streak = 0;
            }
            return;
        }
        self.group_burst_streak = 0;
        if (accepted <= prev_rung_w and !pld_extended_full) {
            self.group_draft_rung = r - 1;
        }
    }

    /// Immediately resets any widened grouped rung (`> default_block`) back to `default_block` (5)
    /// when a drafted slot is pruned to a 1-row plain step by confidence allocation.
    pub fn observeGroupPlainPrune(self: *SoloPolicy) void {
        const max_d = self.range.maxDrafts().n;
        if (max_d <= spec_types.default_block or self.range.min_rows != 1) return;
        if (self.group_draft_rung > ladder_start_rung) {
            self.group_draft_rung = ladder_start_rung;
        }
        self.group_burst_streak = 0;
    }

    pub fn draftCap(self: *const SoloPolicy, diag: spec_types.Diag, forced: ?usize, block_drafts: u32, rem_tokens: ?u32) ?u32 {
        return switch (diag) {
            .rows, .sweep => null,
            .off, .log => {
                var lim: ?u32 = if (forced == null) self.draftLimit() else null;
                var cap_d = self.range.maxDrafts();
                if (rem_tokens) |rem| cap_d = cap_d.min((VerifyRows{ .n = rem }).drafts());
                if (cap_d.n < block_drafts) {
                    lim = if (lim) |l| @min(l, cap_d.n) else cap_d.n;
                }
                return lim;
            },
        };
    }

    /// Calibrated per-draft `UnitProb` acceptance probabilities from branded raw confidence logits.
    pub fn calibratedUnitProbs(self: *const SoloPolicy, conf: []const ConfLogit, out: []UnitProb) usize {
        const n = @min(conf.len, out.len);
        const split_tail = !self.isStreamedCost();
        for (conf[0..n], out[0..n], 0..) |z, *o, k| {
            const cal = if (k == 0 or !split_tail) &self.calib else &self.calib_tail;
            o.* = cal.probabilityFromLogit(z);
        }
        return n;
    }

    /// Calibrated per-draft acceptance probabilities from raw confidence logits `conf`.
    pub fn calibratedProbs(self: *const SoloPolicy, conf: []const f32, out: []f32) usize {
        const n = @min(conf.len, out.len);
        const split_tail = !self.isStreamedCost();
        for (conf[0..n], out[0..n], 0..) |c, *o, k| {
            const cal = if (k == 0 or !split_tail) &self.calib else &self.calib_tail;
            o.* = cal.probabilityFromLogit(ConfLogit.fromRaw(c)).raw;
        }
        return n;
    }

    pub fn rows(self: *const SoloPolicy, conf: []const f32) u32 {
        return self.rowsWithCutoff(conf, 0.0);
    }

    /// Adaptive verify width with an optional cumulative survival cutoff `surv_cutoff` (`<= 0` disables):
    /// tail drafts whose cumulative calibrated survival `prod_{j=0..k} p[j] < surv_cutoff` are truncated
    /// before cost-model selection (still respecting `range.min_rows..range.max_rows`).
    pub fn rowsWithCutoff(self: *const SoloPolicy, conf: []const f32, surv_cutoff: f32) u32 {
        if (comptime unit_split.call_trunk_kld_extern) {
            return unit_call.callTyped("sushi_trunk_kld_spec_soloRowsWithCutoff", @TypeOf(rowsWithCutoffImpl), .{ self, conf, surv_cutoff });
        }
        return self.rowsWithCutoffImpl(conf, surv_cutoff);
    }

    pub fn rowsWithCutoffImpl(self: *const SoloPolicy, conf: []const f32, surv_cutoff: f32) u32 {
        var logits: [MAX_DRAFTS]ConfLogit = undefined;
        var p: [MAX_DRAFTS]UnitProb = undefined;
        const n_raw: usize = @min(conf.len, MAX_DRAFTS);
        for (conf[0..n_raw], logits[0..n_raw]) |c, *z| z.* = ConfLogit.fromRaw(c);
        const n = self.calibratedUnitProbs(logits[0..n_raw], &p);
        const max_d: usize = @min(n, self.range.maxDrafts().asUsize());
        const min_d: usize = @min(max_d, self.range.minDrafts().asUsize());
        const survived: DraftCount = if (!std.math.isFinite(surv_cutoff) or surv_cutoff <= 0.0)
            DraftCount.fromUsize(max_d)
        else if (surv_cutoff > 1.0)
            DraftCount.zero
        else
            survivalDraftCount(p[0..max_d], UnitProb.clamp(surv_cutoff));
        const m: usize = @max(min_d, survived.asUsize());
        const costs = self.cost.costs();
        var chosen = chooseRows(p[0..m], &costs).rows;
        // Once a block is already drafted, avoid dismissing it to 1 row when verifying `d1`
        // strictly beats 1-row throughput (only lost to ROW_TIE) or before the first streamed
        // serial probe has measured `plain_ms` (where the 28 ms default over-penalizes step/plain).
        if (chosen.n == 1 and m > 0) {
            const r1 = 1.0 / costs[1];
            const r2 = (1.0 + p[0].raw) / costs[2];
            if (r2 > r1 or (self.isStreamedCost() and self.gate.serial_ms == null and !self.cost.plain_measured and p[0].raw >= 0.25)) {
                chosen = (DraftCount{ .n = 1 }).verifyRows();
            }
        }
        return chosen.clamp(self.range.minRows(), self.range.maxRows()).n;
    }

    fn observeCalib(self: *SoloPolicy, logits: []const ConfLogit, drafts: DraftCount, accepted: u32) void {
        const m: usize = @min(@min(drafts.asUsize(), logits.len), MAX_DRAFTS);
        const split_tail = !self.isStreamedCost();
        for (0..m) |k| {
            if (k > accepted) break;
            const cal = if (k == 0 or !split_tail) &self.calib else &self.calib_tail;
            cal.observeLogit(logits[k], k < accepted);
        }
    }

    pub fn observeRound(self: *SoloPolicy, conf: []const f32, verified: u32, accepted: u32, draft_ms: f32, verify_ms: f32) void {
        self.observeRoundBounded(conf, verified, verified, accepted, draft_ms, verify_ms);
    }

    /// Records a verify round whose GPU forward ran `verified` rows while only `exact_rows` (`<= verified`)
    /// were unmasked and eligible for acceptance: calibration observes `exact_rows` so masked tail drafts
    /// are never recorded as false rejections, while the latency model observes the true `verified` width.
    pub fn observeRoundBounded(self: *SoloPolicy, conf: []const f32, verified: u32, exact_rows: u32, accepted: u32, draft_ms: f32, verify_ms: f32) void {
        if (comptime unit_split.call_trunk_kld_extern) {
            return unit_call.callTyped("sushi_trunk_kld_spec_soloObserveRoundBounded", @TypeOf(observeRoundBoundedImpl), .{ self, conf, verified, exact_rows, accepted, draft_ms, verify_ms });
        }
        return self.observeRoundBoundedImpl(conf, verified, exact_rows, accepted, draft_ms, verify_ms);
    }

    pub fn observeRoundBoundedImpl(self: *SoloPolicy, conf: []const f32, verified: u32, exact_rows: u32, accepted: u32, draft_ms: f32, verify_ms: f32) void {
        const max_d = self.range.maxDrafts().n;
        const wide_block = max_d > spec_types.default_block and self.range.min_rows == 1;
        const pre_rung = if (wide_block) @min(@max(self.draft_rung, self.ladderFloorRung()), ladderTopRung(max_d)) else 0;
        const old_draft_ms = self.cost.draft_ms;
        if (self.isStreamedCost() and self.gate.serial_ms == null and !self.cost.plain_measured) {
            // Before the first serial probe (or an un-clamped serial plain sample), update draft_ms
            // only so neither multi-row rounds nor dismissed 1-row blocks fit step_ms or leak plain_measured.
            self.cost.observeDraftOnly(draft_ms);
        } else {
            self.cost.observeRound(verified, verify_ms, draft_ms);
        }
        if (wide_block) {
            if (pre_rung > ladder_start_rung) {
                if (self.base_draft_ms == null and std.math.isFinite(old_draft_ms) and old_draft_ms > 0) {
                    self.base_draft_ms = old_draft_ms;
                }
            } else if (self.base_draft_ms) |base| {
                if (std.math.isFinite(draft_ms) and draft_ms > 0) {
                    self.base_draft_ms = cost_model.SoloCost.bounded(base, draft_ms);
                }
            }
        }
        const eff_exact: u32 = if (exact_rows >= 1 and exact_rows <= verified) exact_rows else verified;
        self.observeGroupedRound(conf, eff_exact, accepted);
        const round_ms: f32 = draft_ms + verify_ms;
        // Defer streamed fast-backoff until the first serial probe or an un-clamped serial plain sample.
        const backoff_ref: ?f32 = if (self.isStreamedCost() and self.gate.serial_ms == null and !self.cost.plain_measured)
            null
        else
            self.cost.streamed_backoff_ms orelse self.cost.plain_ms;
        self.gate.observeRoundWithRef(round_ms, 1 + accepted, backoff_ref);
    }

    pub fn observeGroupedRound(self: *SoloPolicy, conf: []const f32, verified: u32, accepted: u32) void {
        if (comptime unit_split.call_trunk_kld_extern) {
            return unit_call.callTyped("sushi_trunk_kld_spec_soloObserveGroupedRound", @TypeOf(observeGroupedRoundImpl), .{ self, conf, verified, accepted });
        }
        return self.observeGroupedRoundImpl(conf, verified, accepted);
    }

    pub fn observeGroupedRoundImpl(self: *SoloPolicy, conf: []const f32, verified: u32, accepted: u32) void {
        var logits: [MAX_DRAFTS]ConfLogit = undefined;
        const n: usize = @min(conf.len, logits.len);
        for (conf[0..n], logits[0..n]) |c, *z| z.* = ConfLogit.fromRaw(c);
        const verified_rows: VerifyRows = .{ .n = verified };
        const verified_drafts = verified_rows.drafts();
        self.low_stages = if (accepted == 0) self.low_stages +| 1 else 0;
        const pld_extended_full = n > 0 and verified_drafts.asUsize() > n and accepted >= n;
        const stage_accepted: u32 = @min(accepted, @as(u32, @intCast(n)));
        self.updateDraftLadder(stage_accepted, !pld_extended_full);
        if (verified_drafts.n > 0) self.observeCalib(logits[0..n], verified_drafts, accepted);
    }

    pub fn observeGroupPrior(self: *SoloPolicy, hits: f32, trials: f32) void {
        if (!std.math.isFinite(hits) or !std.math.isFinite(trials) or trials <= 0) return;
        const h = std.math.clamp(hits, @as(f32, 0.0), trials);
        self.group_prior_hits = self.group_prior_hits * group_prior_ema + h;
        self.group_prior_trials = self.group_prior_trials * group_prior_ema + trials;
        self.group_accept_prior = std.math.clamp(
            self.group_prior_hits / self.group_prior_trials,
            group_prior_min,
            group_prior_max,
        );
    }

    pub fn observePlain(self: *SoloPolicy, ms: f32) void {
        const was_probe = self.gate.mode == .probe;
        self.cost.observePlain(ms);
        self.gate.observePlain(ms);
        if (was_probe and self.gate.mode != .probe) self.syncPlainFromProbe();
        self.syncDraftRungFloor();
    }

    pub fn observePipelinedPlain(self: *SoloPolicy, ms: f32) void {
        const was_probe = self.gate.mode == .probe;
        self.cost.observePipelinedPlain(ms);
        self.gate.observePlain(ms);
        if (was_probe and self.gate.mode != .probe) self.syncPlainFromProbe();
        self.syncDraftRungFloor();
    }

    /// A stale baseline biases marginal verify cost in the opposite direction.
    fn syncPlainFromProbe(self: *SoloPolicy) void {
        const serial_f64 = self.gate.serial_ms orelse return;
        if (!std.math.isFinite(serial_f64) or serial_f64 <= 0) return;
        const old = self.cost.plain_ms;
        const serial = std.math.clamp(@as(f32, @floatCast(serial_f64)), old * 0.125, old * 8.0);
        if (self.isStreamedCost()) {
            const ref = self.cost.streamed_backoff_ms orelse old;
            self.cost.streamed_backoff_ms = std.math.clamp(@as(f32, @floatCast(serial_f64)), ref, ref * 8.0);
        }
        self.cost.plain_ms = serial;
        self.cost.plain_measured = true;
        if (serial > old * 1.10) {
            self.cost.step_ms = @min(self.cost.step_ms, self.cost.prior);
            self.cost.resetStepWindow();
            if (self.gate.cfg.fast_backoff) |fb| {
                // Clear stale fast-backoff debt from the lower baseline and scale edge to the measured plain step.
                const floor_edge: f32 = @max(fb.edge_start, if (self.isStreamedCost()) serial * 0.5 else fb.edge_start);
                self.gate.edge = @max(self.gate.edge, floor_edge);
                self.gate.owed = 0;
                self.gate.period = 1;
                self.gate.loss_streak = 0;
            }
        } else if (serial < old * 0.90) {
            self.cost.step_ms = @max(self.cost.step_ms, self.cost.prior);
            self.cost.resetStepWindow();
        }
    }

    pub fn nextIsPlainAfter(self: *const SoloPolicy, steps: u32) bool {
        if (self.range.floored()) return false;
        return self.gate.nextIsPlainAfter(steps);
    }

    pub fn nextIsPlainAfterPlain(self: *const SoloPolicy) bool {
        return self.nextIsPlainAfter(1);
    }

    pub fn resetGate(self: *SoloPolicy) void {
        self.gate = cost_model.EpisodeGate.init(if (self.isStreamedCost()) gate_cfg else resident_gate_cfg);
    }
};

// ── Grouped width pickers, templates, and scheduler state ──

/// Classifies why a slot ran a plain 1-row step after grouped drafting/width allocation.
pub fn classifyGroupPlain(draft_idx: ?usize, slot_max_rows: usize, cap_blocked: bool) spec_types.PlainReason {
    if (draft_idx == null or slot_max_rows <= 1) return .ineligible;
    return if (cap_blocked) .cap else .gain;
}

/// Evaluates expected batch tokens/ms for candidate descending width `tpl` mapped onto `perm[0..n]`.
pub fn expectedTemplateRate(
    n: usize,
    tpl: []const u16,
    perm: []const usize,
    probs: []const []const f32,
    base_ms: f64,
    row_ms: f64,
) f64 {
    if (!std.math.isFinite(base_ms) or !std.math.isFinite(row_ms) or row_ms < 0) return 0.0;
    var total_rows: usize = 0;
    var exp_tok: f64 = 0;
    for (0..n) |k| {
        const w = VerifyRows.fromUsize(tpl[k]);
        total_rows += w.asUsize();
        exp_tok += 1.0;
        const orig = perm[k];
        var surv: f64 = 1.0;
        for (0..w.drafts().asUsize()) |j| {
            const pj: f64 = if (j < probs[orig].len) UnitProb.clamp(probs[orig][j]).asF64() else 0.0;
            surv *= pj;
            exp_tok += surv;
        }
    }
    const exp_ms = base_ms + row_ms * @as(f64, @floatFromInt(total_rows -| n));
    return exp_tok / @max(exp_ms, 1e-3);
}

/// Evaluates expected batch tokens/ms for candidate descending width `tpl` mapped onto `perm[0..n]`,
/// accepting calibrated `UnitProb` slices directly without raw-`f32` ambiguity.
pub fn expectedTemplateRateProbs(
    n: usize,
    tpl: []const u16,
    perm: []const usize,
    probs: []const []const UnitProb,
    base_ms: f64,
    row_ms: f64,
) f64 {
    if (!std.math.isFinite(base_ms) or !std.math.isFinite(row_ms) or row_ms < 0) return 0.0;
    var total_rows: usize = 0;
    var exp_tok: f64 = 0;
    for (0..n) |k| {
        const w = VerifyRows.fromUsize(tpl[k]);
        total_rows += w.asUsize();
        exp_tok += 1.0;
        const orig = perm[k];
        var surv: f64 = 1.0;
        for (0..w.drafts().asUsize()) |j| {
            const pj: f64 = if (j < probs[orig].len) probs[orig][j].asF64() else 0.0;
            surv *= pj;
            exp_tok += surv;
        }
    }
    const exp_ms = base_ms + row_ms * @as(f64, @floatFromInt(total_rows -| n));
    return exp_tok / @max(exp_ms, 1e-3);
}

pub fn pickPlannedTemplate(
    n: usize,
    templates: []const [max_rows]u16,
    allowed: ?[]const bool,
    perm: []const usize,
    min_rows: []const usize,
    max_rows_slot: []const usize,
    probs: []const []const UnitProb,
    base_ms: f64,
    row_ms: f64,
    allow_plain: bool,
) ?usize {
    if (n == 0 or n > max_rows or !std.math.isFinite(base_ms) or !std.math.isFinite(row_ms) or row_ms < 0) return null;
    const plain_rate = @as(f64, @floatFromInt(n)) / @max(base_ms, 1e-3);
    const min_rate = if (allow_plain) plain_rate * 1.01 else 0.0;
    var best: ?usize = null;
    var best_rate: f64 = min_rate;
    for ([_]bool{ true, false }) |enforce_min| {
        for (templates, 0..) |tpl, ti| {
            if (allowed) |al| if (!al[ti]) continue;
            var fits = true;
            for (0..n) |k| {
                const orig = perm[k];
                const w: usize = tpl[k];
                if (w == 0 or w > max_rows_slot[orig]) {
                    fits = false;
                    break;
                }
                if (enforce_min and w < min_rows[orig]) {
                    fits = false;
                    break;
                }
            }
            if (!fits) continue;
            const rate = expectedTemplateRateProbs(n, tpl[0..n], perm, probs, base_ms, row_ms);
            if (rate > best_rate) {
                best_rate = rate;
                best = ti;
            }
        }
        if (best != null or !enforce_min) break;
    }
    return best;
}

pub fn sortPermByDesired(n: usize, desired_rows: []const usize, prob_slices: []const []const f32, perm: []usize) void {
    var i_sort: usize = 1;
    while (i_sort < n) : (i_sort += 1) {
        const key = perm[i_sort];
        const key_w = desired_rows[key];
        const key_p: f32 = if (prob_slices[key].len > 0) prob_slices[key][0] else 0.0;
        var j_sort = i_sort;
        while (j_sort > 0) : (j_sort -= 1) {
            const prev = perm[j_sort - 1];
            const prev_w = desired_rows[prev];
            const prev_p: f32 = if (prob_slices[prev].len > 0) prob_slices[prev][0] else 0.0;
            if (prev_w > key_w or (prev_w == key_w and prev_p >= key_p)) break;
            perm[j_sort] = prev;
        }
        perm[j_sort] = key;
    }
}

pub const TemplateList = struct {
    dst: [][max_rows]u16,
    count: usize = 0,
    slots: usize,
    lim: usize,
    cap_w: usize,

    pub fn add(self: *TemplateList, vals: []const u16) void {
        if (self.count >= self.dst.len or vals.len != self.slots) return;
        var sum: usize = 0;
        var any_multi = false;
        for (vals, 0..) |v, i| {
            if (v == 0 or v > self.cap_w) return;
            if (i > 0 and v > vals[i - 1]) return;
            if (v >= 2) any_multi = true;
            sum += v;
        }
        if (!any_multi or sum > self.lim) return;
        for (0..self.count) |j| if (std.mem.eql(u16, self.dst[j][0..self.slots], vals)) return;
        @memcpy(self.dst[self.count][0..self.slots], vals);
        self.count += 1;
    }

    pub fn addFill(self: *TemplateList, k: usize, hi: u16) void {
        if (k == 0 or k > self.slots) return;
        var row: [max_rows]u16 = @splat(1);
        @memset(row[0..k], hi);
        self.add(row[0..self.slots]);
    }

    pub fn addUniform(self: *TemplateList, uniform_max: usize) void {
        if (uniform_max < 2) return;
        for (2..uniform_max + 1) |w| {
            var row: [max_rows]u16 = @splat(@intCast(w));
            self.add(row[0..self.slots]);
        }
    }

    pub fn addTwoTier(self: *TemplateList, prefixes: []const [4]u16) void {
        if (self.slots < 4) return;
        for (prefixes) |prefix| {
            var row: [max_rows]u16 = @splat(1);
            @memcpy(row[0..4], &prefix);
            self.add(row[0..self.slots]);
        }
    }
};

pub fn maxTemplateWidth(templates: []const [max_rows]u16, fallback: usize) usize {
    var hi = fallback;
    for (templates) |tpl| hi = @max(hi, tpl[0]);
    return hi;
}

pub fn groupDraftWidthFrom(templates: []const [max_rows]u16, uniform_rows: usize, slots: usize) usize {
    const max_w = maxTemplateWidth(templates, 0);
    if (templates.len == 0 or max_w < 2 or slots == 0) return 0;
    const share = uniform_rows -| 1;
    const by_batch = (64 / slots) -| 1;
    return @min(share, @min(max_w -| 1, by_batch));
}

pub fn joinedGroupProbeSlots(joined: usize, max_batch_slots: usize, out: *[max_rows]usize) []usize {
    if (joined < 4) return out[0..0];
    const max_sl = @min(@min(joined / 2, max_batch_slots), max_rows + 1);
    if (max_sl < 2) return out[0..0];
    var n: usize = 0;
    for (2..max_sl + 1) |sl| {
        out[n] = sl;
        n += 1;
    }
    return out[0..n];
}

pub const ProbeTemplatePicks = struct {
    tis: [3]usize = @splat(0),
    sums: [3]usize = @splat(0),
    len: usize = 0,
};

pub fn selectGroupProbeTemplates(templates: []const [max_rows]u16, slots: usize, bf16_cap: ?usize) ProbeTemplatePicks {
    if (templates.len == 0) return .{};
    var best_sum: usize = 0;
    var best_ti: usize = 0;
    var widest_w: u16 = 0;
    var widest_sum: usize = 0;
    var widest_ti: usize = 0;
    var bf16_sum: usize = 0;
    var bf16_ti: usize = 0;
    for (templates, 0..) |tpl, ti| {
        var sum: usize = 0;
        for (tpl[0..slots]) |w| sum += w;
        if (sum > best_sum or (sum == best_sum and tpl[0] > templates[best_ti][0])) {
            best_sum = sum;
            best_ti = ti;
        }
        if (tpl[0] > widest_w or (tpl[0] == widest_w and sum > widest_sum)) {
            widest_w = tpl[0];
            widest_sum = sum;
            widest_ti = ti;
        }
        if (bf16_cap) |cap| if (sum <= cap and (sum > bf16_sum or (sum == bf16_sum and tpl[0] > templates[bf16_ti][0]))) {
            bf16_sum = sum;
            bf16_ti = ti;
        };
    }
    var out: ProbeTemplatePicks = .{
        .tis = .{ best_ti, widest_ti, bf16_ti },
        .sums = .{ best_sum, widest_sum, bf16_sum },
        .len = 1,
    };
    if (templates[widest_ti][0] > templates[best_ti][0]) {
        out.tis[out.len] = widest_ti;
        out.sums[out.len] = widest_sum;
        out.len += 1;
    }
    if (bf16_cap) |cap| if (best_sum > cap and bf16_sum > 0 and bf16_ti != best_ti and (out.len < 2 or bf16_ti != out.tis[1])) {
        out.tis[out.len] = bf16_ti;
        out.sums[out.len] = bf16_sum;
        out.len += 1;
    };
    return out;
}

pub fn slotWantsGroupDraft(p: spec_types.SlotDraftPolicy) bool {
    if (!p.eligible or p.rem_tokens <= 1) return false;
    if (p.diag_rows) |r| return r > 1;
    if (p.diag_sweep) return true;
    return p.policy_max_rows > 1 and (p.policy_draft_limit orelse 1) > 0;
}

pub fn allocateGroupWidths(
    n: usize,
    cap: usize,
    base_ms: f64,
    row_ms: f64,
    min_rows: []const usize,
    max_rows_slot: []const usize,
    probs: []const []const f32,
    out_rows: []usize,
) void {
    allocateGroupWidthsCurve(n, cap, base_ms, row_ms, 1.0, 0.15, min_rows, max_rows_slot, probs, out_rows, null);
}

pub fn allocateGroupWidthsWithCensus(
    n: usize,
    cap: usize,
    base_ms: f64,
    row_ms: f64,
    min_rows: []const usize,
    max_rows_slot: []const usize,
    probs: []const []const f32,
    out_rows: []usize,
    census: ?*spec_types.AllocCensus,
) void {
    allocateGroupWidthsCurve(n, cap, base_ms, row_ms, 1.0, 0.15, min_rows, max_rows_slot, probs, out_rows, census);
}

pub fn allocateGroupWidthsCurve(
    n: usize,
    cap: usize,
    base_ms: f64,
    row_ms: f64,
    moe_row_decay: f64,
    moe_floor_frac: f64,
    min_rows: []const usize,
    max_rows_slot: []const usize,
    probs: []const []const f32,
    out_rows: []usize,
    census: ?*spec_types.AllocCensus,
) void {
    if (comptime unit_split.call_trunk_kld_extern) {
        return unit_call.callTyped("sushi_trunk_kld_spec_allocateGroupWidthsCurve", @TypeOf(allocateGroupWidthsCurveImpl), .{ n, cap, base_ms, row_ms, moe_row_decay, moe_floor_frac, min_rows, max_rows_slot, probs, out_rows, census });
    }
    return allocateGroupWidthsCurveImpl(n, cap, base_ms, row_ms, moe_row_decay, moe_floor_frac, min_rows, max_rows_slot, probs, out_rows, census);
}

pub fn allocateGroupWidthsCurveImpl(
    n: usize,
    cap: usize,
    base_ms: f64,
    row_ms: f64,
    moe_row_decay: f64,
    moe_floor_frac: f64,
    min_rows: []const usize,
    max_rows_slot: []const usize,
    probs: []const []const f32,
    out_rows: []usize,
    census: ?*spec_types.AllocCensus,
) void {
    if (census) |c| c.* = .{};
    if (n == 0 or n > max_rows) return;
    var total_rows: usize = 0;
    var exp_tok: f64 = 0;
    var surv: [max_rows]f64 = @splat(1.0);
    for (0..n) |i| {
        const rem_slots = n - 1 - i;
        const cap_here = @max(@as(usize, 1), cap -| total_rows -| rem_slots);
        const lo = @max(@as(usize, 1), @min(@min(min_rows[i], max_rows_slot[i]), cap_here));
        out_rows[i] = lo;
        total_rows += lo;
        exp_tok += 1.0;
        for (0..lo - 1) |j| {
            const pj: f64 = if (j < probs[i].len) UnitProb.clamp(probs[i][j]).asF64() else 0.0;
            surv[i] *= pj;
            exp_tok += surv[i];
        }
    }
    if (!std.math.isFinite(row_ms) or row_ms <= 0) return;
    const safe_base = if (std.math.isFinite(base_ms) and base_ms > 0) base_ms else 1e-3;
    var exp_ms: f64 = safe_base;
    for (n..total_rows) |m_idx| exp_ms += cost_model.GroupCost.marginalRowCost(row_ms, moe_row_decay, moe_floor_frac, m_idx);
    var pass_caps: [2]usize = undefined;
    var n_passes: usize = 0;
    if (cap > 2 * n) {
        pass_caps[n_passes] = cap / n;
        n_passes += 1;
    }
    pass_caps[n_passes] = std.math.maxInt(usize);
    n_passes += 1;
    for (pass_caps[0..n_passes]) |slot_cap| {
        while (total_rows < cap) {
            var best_i: ?usize = null;
            var best_q: f64 = 0;
            for (0..n) |i| {
                const next_j = VerifyRows.fromUsize(out_rows[i]).drafts().asUsize();
                const slot_lim = @min(max_rows_slot[i], slot_cap);
                if (out_rows[i] >= slot_lim or next_j >= probs[i].len) continue;
                const pj: f64 = UnitProb.clamp(probs[i][next_j]).asF64();
                const q = surv[i] * pj;
                if (q > best_q) {
                    best_q = q;
                    best_i = i;
                }
            }
            const bi = best_i orelse break;
            const step_ms = cost_model.GroupCost.marginalRowCost(row_ms, moe_row_decay, moe_floor_frac, total_rows);
            if (best_q * exp_ms <= exp_tok * step_ms) break;
            surv[bi] = best_q;
            out_rows[bi] += 1;
            total_rows += 1;
            exp_tok += best_q;
            exp_ms += step_ms;
        }
    }
    if (census) |c| if (total_rows >= cap) {
        var sim_rows: [max_rows]usize = undefined;
        @memcpy(sim_rows[0..n], out_rows[0..n]);
        while (true) {
            var best_i: ?usize = null;
            var best_q: f64 = 0;
            for (0..n) |i| {
                const next_j = VerifyRows.fromUsize(sim_rows[i]).drafts().asUsize();
                if (sim_rows[i] >= max_rows_slot[i] or next_j >= probs[i].len) continue;
                const pj: f64 = UnitProb.clamp(probs[i][next_j]).asF64();
                const q = surv[i] * pj;
                if (q > best_q) {
                    best_q = q;
                    best_i = i;
                }
            }
            const bi = best_i orelse break;
            const step_ms = cost_model.GroupCost.marginalRowCost(row_ms, moe_row_decay, moe_floor_frac, total_rows);
            if (best_q * exp_ms <= exp_tok * step_ms) break;
            if (out_rows[bi] == 1 and sim_rows[bi] == 1) {
                c.cap_blocked_first_draft[bi] = true;
            }
            c.refused_drafts[bi] += 1;
            c.refused_exp_tok[bi] += best_q;
            surv[bi] = best_q;
            sim_rows[bi] += 1;
            total_rows += 1;
            exp_tok += best_q;
            exp_ms += step_ms;
        }
    };
}

pub fn expectedAllocationRate(
    cost: *const cost_model.GroupCost,
    n: usize,
    rows: []const usize,
    probs: []const []const f32,
) f64 {
    return expectedAllocationRateWithDraft(cost, n, rows, probs, 0.0);
}

pub fn expectedAllocationRateWithDraft(
    cost: *const cost_model.GroupCost,
    n: usize,
    rows: []const usize,
    probs: []const []const f32,
    draft_ms: f64,
) f64 {
    if (n == 0 or n > max_rows or rows.len < n or probs.len < n) return 0.0;
    var total_rows: usize = 0;
    var exp_tok: f64 = 0.0;
    for (0..n) |i| {
        const w = VerifyRows.fromUsize(rows[i]);
        total_rows += w.asUsize();
        exp_tok += 1.0;
        var surv: f64 = 1.0;
        for (0..w.drafts().asUsize()) |j| {
            const pj: f64 = if (j < probs[i].len) UnitProb.clamp(probs[i][j]).asF64() else 0.0;
            surv *= pj;
            exp_tok += surv;
        }
    }
    const extra_draft = if (std.math.isFinite(draft_ms) and draft_ms > 0.0) draft_ms else 0.0;
    const exp_ms = cost.expectedMs(n, total_rows) + extra_draft;
    if (!std.math.isFinite(exp_ms) or exp_ms <= 0) return 0.0;
    return exp_tok / @max(exp_ms, 1e-3);
}

pub fn allocationBeatsPlainWithDraft(
    cost: *const cost_model.GroupCost,
    n: usize,
    rows: []const usize,
    probs: []const []const f32,
    draft_ms: f64,
) bool {
    if (n == 0 or n > max_rows or rows.len < n or probs.len < n) return false;
    var total_rows: usize = 0;
    for (rows[0..n]) |w| total_rows += w;
    if (total_rows <= n) return false;
    const base_ms = cost.plainAt(n);
    if (!std.math.isFinite(base_ms) or base_ms <= 0.0) return true;
    const plain_rate = @as(f64, @floatFromInt(n)) / @max(base_ms, 1e-3);
    return expectedAllocationRateWithDraft(cost, n, rows, probs, draft_ms) > plain_rate;
}

pub fn predraftBatchProfitable(
    cost: *const cost_model.GroupCost,
    n: usize,
    cap: usize,
    priors: []const f32,
    max_d: []const usize,
    draft_margin: f64,
) bool {
    if (comptime unit_split.call_trunk_kld_extern) {
        return unit_call.callTyped("sushi_trunk_kld_spec_predraftBatchProfitable", @TypeOf(predraftBatchProfitableImpl), .{ cost, n, cap, priors, max_d, draft_margin });
    }
    return predraftBatchProfitableImpl(cost, n, cap, priors, max_d, draft_margin);
}

pub fn predraftBatchProfitableImpl(
    cost: *const cost_model.GroupCost,
    n: usize,
    cap: usize,
    priors: []const f32,
    max_d: []const usize,
    draft_margin: f64,
) bool {
    const n_cand = @min(priors.len, max_d.len);
    const eff_cap = cost.effectiveRowCap(n, cap);
    if (n == 0 or n > max_rows or eff_cap <= n or n_cand == 0) return false;
    const base_ms = cost.plainAt(n);
    if (!std.math.isFinite(base_ms) or base_ms <= 0.0 or !std.math.isFinite(cost.row_ms) or cost.row_ms <= 0.0) return true;
    const plain_rate = @as(f64, @floatFromInt(n)) / @max(base_ms, 1e-3);
    const draft_ms = if (std.math.isFinite(cost.draft_ms) and cost.draft_ms > 0.0) cost.draft_ms else 0.0;
    const m = if (std.math.isFinite(draft_margin)) std.math.clamp(draft_margin, 0.0, 1.0) else 1.0;
    const q_draft = plain_rate * draft_ms * m;

    const m_cand = @min(n_cand, max_rows);
    var surv: [max_rows]f64 = @splat(1.0);
    var clamped: [max_rows]f64 = @splat(0.0);
    var used_d: [max_rows]usize = @splat(0);
    for (0..m_cand) |k| {
        clamped[k] = if (std.math.isFinite(priors[k])) std.math.clamp(@as(f64, priors[k]), 0.05, 0.98) else 0.75;
    }

    const extra_cap = eff_cap - n;
    var extra_used: usize = 0;
    var surplus: f64 = 0.0;
    while (extra_used < extra_cap) {
        const q_min = plain_rate * cost.marginalRowMs(n + extra_used);
        var best_k: ?usize = null;
        var best_q: f64 = q_min;
        for (0..m_cand) |k| {
            if (used_d[k] >= max_d[k]) continue;
            const q = surv[k] * clamped[k];
            if (q > best_q) {
                best_q = q;
                best_k = k;
            }
        }
        const bk = best_k orelse break;
        surv[bk] = best_q;
        used_d[bk] += 1;
        extra_used += 1;
        surplus += best_q - q_min;
        if (surplus > q_draft) return true;
    }
    return surplus > q_draft;
}

pub fn allocateGroupWidthsPiecewise(
    cost: *const cost_model.GroupCost,
    n: usize,
    cap: usize,
    min_rows: []const usize,
    max_rows_slot: []const usize,
    probs: []const []const f32,
    out_rows: []usize,
) void {
    if (comptime unit_split.call_trunk_kld_extern) {
        return unit_call.callTyped("sushi_trunk_kld_spec_allocateGroupWidthsPiecewise", @TypeOf(allocateGroupWidthsPiecewiseImpl), .{ cost, n, cap, min_rows, max_rows_slot, probs, out_rows });
    }
    return allocateGroupWidthsPiecewiseImpl(cost, n, cap, min_rows, max_rows_slot, probs, out_rows);
}

pub fn allocateGroupWidthsPiecewiseImpl(
    cost: *const cost_model.GroupCost,
    n: usize,
    cap: usize,
    min_rows: []const usize,
    max_rows_slot: []const usize,
    probs: []const []const f32,
    out_rows: []usize,
) void {
    if (n == 0 or n > max_rows or min_rows.len < n or max_rows_slot.len < n or probs.len < n or out_rows.len < n) return;
    var min_sum: usize = 0;
    for (0..n) |i| {
        min_sum +|= @max(@as(usize, 1), @min(min_rows[i], max_rows_slot[i]));
    }
    const eff_cap = @min(cap, @max(min_sum, cost.effectiveRowCap(n, cap)));
    const cliff = cost.cliff_rows;
    const cliff2 = cost.cliff_rows_2;
    const crosses1 = cliff > 0 and n <= cliff and eff_cap > cliff;
    const crosses2 = cost.hasSecondCliff() and n <= cliff2 and eff_cap > cliff2;
    if (!crosses1 and !crosses2) {
        allocateGroupWidthsCurve(n, eff_cap, cost.plainAt(n), cost.row_ms, cost.moe_row_decay, cost.moe_floor_frac, min_rows, max_rows_slot, probs, out_rows, null);
        return;
    }

    const base_ms = cost.plainAt(n);
    if (!crosses2) {
        var wide_rows: [max_rows]usize = @splat(1);
        allocateGroupWidthsCurve(n, eff_cap, base_ms + cost.cliff_ms, cost.wide_row_ms, cost.moe_row_decay, cost.moe_floor_frac, min_rows, max_rows_slot, probs, wide_rows[0..n], null);
        if (min_sum > cliff) {
            @memcpy(out_rows[0..n], wide_rows[0..n]);
            return;
        }

        var narrow_rows: [max_rows]usize = @splat(1);
        allocateGroupWidthsCurve(n, cliff, base_ms, cost.row_ms, cost.moe_row_decay, cost.moe_floor_frac, min_rows, max_rows_slot, probs, narrow_rows[0..n], null);

        var wide_total: usize = 0;
        for (wide_rows[0..n]) |w| wide_total += w;
        if (wide_total > cliff) {
            const rate_narrow = expectedAllocationRate(cost, n, narrow_rows[0..n], probs);
            const rate_wide = expectedAllocationRate(cost, n, wide_rows[0..n], probs);
            if (rate_wide > rate_narrow) {
                @memcpy(out_rows[0..n], wide_rows[0..n]);
                return;
            }
        }
        @memcpy(out_rows[0..n], narrow_rows[0..n]);
        return;
    }

    // Two-cliff piecewise selection: evaluate feasible narrow (<= cliff), mid (<= cliff2),
    // and ultra-wide (<= eff_cap) allocations and keep the highest expected token/ms rate.
    const step1 = if (crosses1) cost.cliff_ms else 0.0;
    var ultra_rows: [max_rows]usize = @splat(1);
    allocateGroupWidthsCurve(n, eff_cap, base_ms + step1 + cost.cliff2_ms, cost.wide2_row_ms, cost.moe_row_decay, cost.moe_floor_frac, min_rows, max_rows_slot, probs, ultra_rows[0..n], null);
    if (min_sum > cliff2) {
        @memcpy(out_rows[0..n], ultra_rows[0..n]);
        return;
    }

    var mid_rows: [max_rows]usize = @splat(1);
    const mid_base = base_ms + step1;
    const mid_slope = if (crosses1) cost.wide_row_ms else cost.row_ms;
    allocateGroupWidthsCurve(n, cliff2, mid_base, mid_slope, cost.moe_row_decay, cost.moe_floor_frac, min_rows, max_rows_slot, probs, mid_rows[0..n], null);

    var best_rows: [max_rows]usize = undefined;
    var best_rate: f64 = -1.0;

    if (crosses1 and min_sum <= cliff) {
        var narrow_rows: [max_rows]usize = @splat(1);
        allocateGroupWidthsCurve(n, cliff, base_ms, cost.row_ms, cost.moe_row_decay, cost.moe_floor_frac, min_rows, max_rows_slot, probs, narrow_rows[0..n], null);
        @memcpy(best_rows[0..n], narrow_rows[0..n]);
        best_rate = expectedAllocationRate(cost, n, narrow_rows[0..n], probs);

        var mid_total: usize = 0;
        for (mid_rows[0..n]) |w| mid_total += w;
        if (mid_total > cliff) {
            const rate_mid = expectedAllocationRate(cost, n, mid_rows[0..n], probs);
            if (rate_mid > best_rate) {
                best_rate = rate_mid;
                @memcpy(best_rows[0..n], mid_rows[0..n]);
            }
        }
    } else {
        @memcpy(best_rows[0..n], mid_rows[0..n]);
        best_rate = expectedAllocationRate(cost, n, mid_rows[0..n], probs);
    }

    var ultra_total: usize = 0;
    for (ultra_rows[0..n]) |w| ultra_total += w;
    if (ultra_total > cliff2) {
        const rate_ultra = expectedAllocationRate(cost, n, ultra_rows[0..n], probs);
        if (rate_ultra > best_rate) {
            @memcpy(best_rows[0..n], ultra_rows[0..n]);
        }
    }
    @memcpy(out_rows[0..n], best_rows[0..n]);
}

/// Minimum acceptance prior for a slot to participate in the fair-share draft-depth pass (`cap / n_active`)
/// before surplus drafts spill greedily to the highest-prior slots. Includes cold-start turns (`0.75`) and
/// high-acceptance streams after a single miss while letting genuinely weak (`< 0.70`) slots cede budget.
pub const fair_draft_min_prior: f64 = 0.70;

fn clampGroupPrior(p: f32) f64 {
    return if (!std.math.isFinite(p)) 0.75 else std.math.clamp(@as(f64, p), 0.05, 0.98);
}

/// Confidence-weighted greedy draft width allocator across `n_drafting` slots (`sum(out_widths) <= cap`):
/// reserves at least `min_d[i]` (>= 1, clamped so remaining slots keep >= 1) per slot, fills healthy slots
/// (`prior >= fair_draft_min_prior`) up to the fair share `cap / n_drafting` (when `>= 2`), then spills
/// remaining budget greedily by marginal survival probability `prior^width`, breaking ties with `rr_offset`.
pub fn allocateDraftWidths(
    n_drafting: usize,
    cap: usize,
    min_d: []const usize,
    max_d: []const usize,
    priors: []const f32,
    rr_offset: usize,
    out_widths: []u32,
) void {
    allocateDraftWidthsWithFloor(n_drafting, cap, min_d, max_d, priors, &.{}, 0.0, rr_offset, out_widths);
}

/// Like `allocateDraftWidths`, with an optional streamed acceptance-prior floor (`min_prior > 0`):
/// non-forced slots whose clamped `priors[i] < min_prior` receive `0` drafts (excluded from batched drafting)
/// so draft budget concentrates on slots that can beat `q_min`. When `min_prior <= 0`, reduces identically
/// to `allocateDraftWidths`.
pub fn allocateDraftWidthsWithFloor(
    n_drafting: usize,
    cap: usize,
    min_d: []const usize,
    max_d: []const usize,
    priors: []const f32,
    forced: []const bool,
    min_prior: f64,
    rr_offset: usize,
    out_widths: []u32,
) void {
    if (comptime unit_split.call_trunk_kld_extern) {
        return unit_call.callTyped("sushi_trunk_kld_spec_allocateDraftWidthsWithFloor", @TypeOf(allocateDraftWidthsWithFloorImpl), .{ n_drafting, cap, min_d, max_d, priors, forced, min_prior, rr_offset, out_widths });
    }
    return allocateDraftWidthsWithFloorImpl(n_drafting, cap, min_d, max_d, priors, forced, min_prior, rr_offset, out_widths);
}

pub fn allocateDraftWidthsWithFloorImpl(
    n_drafting: usize,
    cap: usize,
    min_d: []const usize,
    max_d: []const usize,
    priors: []const f32,
    forced: []const bool,
    min_prior: f64,
    rr_offset: usize,
    out_widths: []u32,
) void {
    if (n_drafting == 0 or n_drafting > max_rows or min_d.len < n_drafting or max_d.len < n_drafting or priors.len < n_drafting or out_widths.len < n_drafting) {
        @memset(out_widths[0..@min(n_drafting, out_widths.len)], 0);
        return;
    }
    const use_floor = std.math.isFinite(min_prior) and min_prior > 0.0;
    var active: [max_rows]bool = @splat(false);
    var clamped: [max_rows]f64 = @splat(0.0);
    var n_active: usize = 0;
    if (!use_floor) {
        if (cap < n_drafting) {
            @memset(out_widths[0..n_drafting], 0);
            return;
        }
        for (max_d[0..n_drafting]) |hi| if (hi == 0) {
            @memset(out_widths[0..n_drafting], 0);
            return;
        };
        for (0..n_drafting) |i| {
            active[i] = true;
            clamped[i] = clampGroupPrior(priors[i]);
        }
        n_active = n_drafting;
    } else {
        for (0..n_drafting) |i| {
            const p = clampGroupPrior(priors[i]);
            clamped[i] = p;
            const is_forced = i < forced.len and forced[i];
            if (max_d[i] > 0 and (is_forced or p >= min_prior)) {
                active[i] = true;
                n_active += 1;
            } else {
                out_widths[i] = 0;
            }
        }
        if (n_active == 0 or cap < n_active) {
            @memset(out_widths[0..n_drafting], 0);
            return;
        }
    }

    var used: usize = 0;
    var surv: [max_rows]f64 = @splat(0.0);
    var rem_active: usize = n_active;
    for (0..n_drafting) |i| {
        if (!active[i]) continue;
        rem_active -= 1;
        const cap_here = @max(@as(usize, 1), cap -| used -| rem_active);
        const lo = @max(@as(usize, 1), @min(@min(min_d[i], max_d[i]), cap_here));
        out_widths[i] = @intCast(lo);
        used += lo;
        surv[i] = std.math.pow(f64, clamped[i], @floatFromInt(lo));
    }
    const fair_d = cap / n_active;
    if (fair_d >= 2) {
        while (used < cap) {
            var best_i: ?usize = null;
            var best_surv: f64 = -1.0;
            for (0..n_drafting) |k| {
                const idx = (rr_offset + k) % n_drafting;
                if (!active[idx] or clamped[idx] < fair_draft_min_prior) continue;
                const lim = @min(max_d[idx], fair_d);
                if (out_widths[idx] >= lim) continue;
                if (surv[idx] > best_surv) {
                    best_surv = surv[idx];
                    best_i = idx;
                }
            }
            const bi = best_i orelse break;
            out_widths[bi] += 1;
            used += 1;
            surv[bi] *= clamped[bi];
        }
    }
    while (used < cap) {
        var best_i: ?usize = null;
        var best_surv: f64 = -1.0;
        for (0..n_drafting) |k| {
            const idx = (rr_offset + k) % n_drafting;
            if (!active[idx] or out_widths[idx] >= max_d[idx]) continue;
            if (surv[idx] > best_surv) {
                best_surv = surv[idx];
                best_i = idx;
            }
        }
        const bi = best_i orelse break;
        out_widths[bi] += 1;
        used += 1;
        surv[bi] *= clamped[bi];
    }
}

/// Feeds one verified grouped slot's raw confidence logits (`f32`) and accepted count into `gs.calib`.
/// Non-finite logits (`NaN` / `±Inf`) are skipped instead of polluting bin 0 or bin 11.
pub fn observeVerifyConf(gs: *GroupSchedState, conf_slice: []const f32, accepted: u32) void {
    const n_conf = @min(conf_slice.len, max_rows);
    if (n_conf == 0) return;
    for (0..n_conf) |k| {
        if (k > accepted) break;
        gs.calib.observeLogit(ConfLogit.fromRaw(conf_slice[k]), k < accepted);
    }
}

/// Unified pre-draft profitability gate across both resident (`streamed_only = false`)
/// and streamed (`streamed_only = true`) loads, with periodic exploration probes.
pub fn shouldSkipPredraft(
    gs: *GroupSchedState,
    n: usize,
    cap: usize,
    priors: []const f32,
    max_d: []const usize,
    any_forced: bool,
    streamed_only: bool,
) bool {
    return gs.shouldSkipPredraft(n, cap, priors, max_d, any_forced, streamed_only);
}

/// Deferred end-of-tick observation captured before sampling/token emit and finalized via `completePendingTick`.
pub const PendingTickObs = union(enum) {
    plain: struct {
        n: usize,
        round_draft_ms: ?f64,
        fill_ms: ?f64 = null,
        lookup_plain: bool = false,
        predraft_plain: bool = false,
        epoch_moved: bool,
    },
    verify: struct {
        n: usize,
        total_rows: usize,
        draft_ms: f64,
        verify_only_ms: f64,
        finish_overhead_ms: f64,
        fill_ms: ?f64 = null,
        pre_ns: u64,
        total_tokens: u32,
        any_forced: bool,
        lookup_only: bool = false,
        wide_draft: bool = false,
        epoch_moved: bool,
    },
};

pub fn initGroupGates() [max_rows + 1]cost_model.EpisodeGate {
    var gates: [max_rows + 1]cost_model.EpisodeGate = @splat(cost_model.EpisodeGate.init(.{ .episode_reprice = true }));
    for (&gates, 0..) |*g, n| {
        g.reprobe_scale = @max(@as(u32, 1), @as(u32, @intCast(n)));
    }
    return gates;
}

pub const CopyAcceptTracker = struct {
    pub const prior_prob: f32 = 0.92;
    pub const strong_bonus: f32 = 0.04;
    pub const min_prob: f32 = 0.25;
    pub const max_prob: f32 = 0.98;
    const prior_weight: f32 = 8.0;
    const decay: f32 = 0.90;

    hits: f32 = prior_prob * prior_weight,
    trials: f32 = prior_weight,

    pub fn probability(self: *const CopyAcceptTracker, strong: bool) f32 {
        const base = if (self.trials > 0 and std.math.isFinite(self.hits) and std.math.isFinite(self.trials))
            std.math.clamp(self.hits / self.trials, min_prob, max_prob)
        else
            prior_prob;
        return if (strong) @min(max_prob, base + strong_bonus) else base;
    }

    pub fn observe(self: *CopyAcceptTracker, verified_drafts: usize, accepted: u32) void {
        if (verified_drafts == 0) return;
        const acc = @min(@as(usize, accepted), verified_drafts);
        const t = @min(acc + 1, verified_drafts);
        self.hits = self.hits * decay + @as(f32, @floatFromInt(acc));
        self.trials = self.trials * decay + @as(f32, @floatFromInt(t));
    }
};

pub const GroupCopyResult = struct {
    len: usize = 0,
    strong: bool = false,
};

pub const GroupCopyOpts = struct {
    verify_rows_cap: usize,
    rem_tokens: usize,
    cap: usize,
    n: usize,
    stage_max_d: usize,
    min_d: usize,
    copy_narrow: usize,
    max_drafts_cap: usize,
    copy_only: bool = false,
};

pub fn dsparkDraftCapWithCopy(cap: usize, n: usize, n_dspark: usize, copy_draft_lens: []const usize) usize {
    const avail = cap -| n;
    if (avail == 0 or n_dspark == 0) return 0;
    if (copy_draft_lens.len == 0) return @min(cap, @max(n_dspark, avail));
    const n_total = n_dspark + copy_draft_lens.len;
    const fair_share = @max(@as(usize, 1), avail / n_total);
    var copy_reserved: usize = 0;
    for (copy_draft_lens) |cl| copy_reserved += @min(cl, fair_share);
    return @min(cap, @max(n_dspark, avail -| copy_reserved));
}

pub fn probeGroupCopy(
    idx: *const mtp_lookup.Index,
    t1: u32,
    backoff: *mtp_lookup.CopyBackoff,
    opts: GroupCopyOpts,
    out_drafts: []u32,
) GroupCopyResult {
    const copy_cap = @min(
        @min(out_drafts.len, opts.max_drafts_cap),
        @min(opts.rem_tokens -| 1, @min(opts.verify_rows_cap -| 1, opts.cap -| opts.n)),
    );
    if (copy_cap == 0) return .{};
    const min_copy: usize = if (opts.copy_only)
        @max(@min(copy_cap, 2), opts.min_d)
    else
        @max(@min(opts.stage_max_d, 3), opts.min_d);
    if (min_copy == 0 or copy_cap < min_copy) return .{};

    const match = idx.matchBest(t1, @intCast(copy_cap)) orelse return .{};
    const available = idx.copyAvailable(t1, match, min_copy - 1);
    if (available < min_copy) return .{};

    const strong = match.suffix >= mtp_lookup.STRONG_SUFFIX;
    const width_cap = if (strong) copy_cap else @min(copy_cap, opts.copy_narrow);
    const n_copy = @min(available, backoff.width(width_cap, opts.copy_narrow));
    const min_accept = @max(opts.min_d, @min(min_copy, 2));
    if (n_copy < min_accept or !backoff.take()) return .{};

    @memcpy(out_drafts[0..n_copy], match.draft[0..n_copy]);
    return .{ .len = n_copy, .strong = strong };
}

pub fn probeGroupCopyExtend(
    idx: *const mtp_lookup.Index,
    tail_ids: []const u32,
    block: usize,
    verify_rows_cap: usize,
    rem_tokens: usize,
    cap: usize,
    n: usize,
    max_drafts_cap: usize,
    out_extra: []u32,
) GroupCopyResult {
    const rows = tail_ids.len;
    if (rows < mtp_lookup.NGRAM or out_extra.len == 0) return .{};
    const max_total_rows = @min(
        @min(max_drafts_cap + 1, rem_tokens),
        @min(verify_rows_cap, (cap -| n) + 1),
    );
    if (max_total_rows <= rows) return .{};
    const extra = @min(@min(max_total_rows - rows, rows - 1), out_extra.len);
    if (extra == 0) return .{};

    const match = idx.matchTail(tail_ids, @intCast(extra)) orelse return .{};
    const min_suffix: u32 = if (rows - 1 >= block and rows > mtp_lookup.NGRAM)
        @intCast(rows - 1)
    else
        @max(@as(u32, @intCast(rows - 1)), mtp_lookup.MIN_SUFFIX);
    if (match.suffix < min_suffix or match.draft.len == 0) return .{};

    @memcpy(out_extra[0..match.draft.len], match.draft);
    return .{ .len = match.draft.len, .strong = match.suffix >= mtp_lookup.STRONG_SUFFIX };
}

pub const GroupSchedState = struct {
    pub const plain_gain_probe_interval: u32 = 8;
    pub const streamed_plain_gain_probe_interval: u32 = 3;
    pub const resident_cliff_plain_gain_probe_interval: u32 = 3;
    pub const predraft_slot_margin: f64 = 0.85;
    pub const predraft_draft_margin: f64 = 0.85;
    pub const predraft_probe_interval: u32 = 10;
    pub const plain_gain_probe_min_prob: f32 = 0.35;

    pub const ScratchSlot = struct {
        ptr: ?*anyopaque = null,
        deinit_fn: ?*const fn (*anyopaque, std.mem.Allocator) void = null,
        allocator: ?std.mem.Allocator = null,

        pub fn deinit(self: *ScratchSlot) void {
            if (self.ptr) |p| {
                if (self.deinit_fn) |f| f(p, self.allocator.?);
            }
            self.* = .{};
        }
    };

    inited: bool = false,
    gates: [max_rows + 1]cost_model.EpisodeGate = initGroupGates(),
    cost: cost_model.GroupCost = .{},
    calib: Calibration = identityCalibration(),
    copy_accept: CopyAcceptTracker = .{},
    draft_rr: usize = 0,
    plain_gain_streak: u32 = 0,
    plain_gain_probed: bool = false,
    plain_gain_probe_lost: bool = false,
    predraft_skip_streak: u32 = 0,
    predraft_probed: bool = false,
    predraft_slot_probe_ticks: u32 = 0,
    tick_all_copy: bool = false,
    tick_predraft_skip: bool = false,
    rows_logged: bool = false,
    group_logged: bool = false,
    pending_tick_obs: ?PendingTickObs = null,
    /// Persistent heap-owned scratch for `group_sched.Runtime.groupForward`, lazily allocated on
    /// first grouped tick and freed via `GroupSchedState.deinit`.
    scratch: ScratchSlot = .{},

    pub fn deinit(self: *GroupSchedState) void {
        self.scratch.deinit();
    }

    pub fn ensure(self: *GroupSchedState, policy: cost_model.CostPolicy, resident: bool) void {
        if (comptime unit_split.call_trunk_kld_extern) {
            return unit_call.callTyped("sushi_trunk_kld_spec_groupSchedEnsure", @TypeOf(ensureImpl), .{ self, policy, resident });
        }
        return self.ensureImpl(policy, resident);
    }

    pub fn ensureImpl(self: *GroupSchedState, policy: cost_model.CostPolicy, resident: bool) void {
        if (self.inited) return;
        self.inited = true;
        self.gates = initGroupGates();
        self.cost = cost_model.GroupCost.forLoad(policy, resident);
        self.calib = identityCalibration();
        self.copy_accept = .{};
        self.draft_rr = 0;
        self.plain_gain_streak = 0;
        self.plain_gain_probed = false;
        self.plain_gain_probe_lost = false;
        self.predraft_skip_streak = 0;
        self.predraft_probed = false;
        self.predraft_slot_probe_ticks = 0;
        self.tick_all_copy = false;
        self.tick_predraft_skip = false;
        self.rows_logged = false;
        self.group_logged = false;
        self.pending_tick_obs = null;
    }

    pub fn resetPlainGain(self: *GroupSchedState) void {
        self.plain_gain_streak = 0;
        self.plain_gain_probed = false;
        self.plain_gain_probe_lost = false;
    }

    pub fn resetPredraftGate(self: *GroupSchedState) void {
        self.predraft_skip_streak = 0;
        self.predraft_probed = false;
        self.predraft_slot_probe_ticks = 0;
    }

    pub fn plainGainProbeInterval(self: *const GroupSchedState) u32 {
        return if (self.cost.stream_mode and self.cost.robustOutlierOn())
            streamed_plain_gain_probe_interval
        else if (!self.cost.stream_mode and (self.cost.cliff_rows > 0 or self.cost.hasSecondCliff()))
            resident_cliff_plain_gain_probe_interval
        else
            plain_gain_probe_interval;
    }

    pub fn predraftGatingReady(self: *const GroupSchedState, n: usize) bool {
        return self.cost.stream_mode and n >= 2 and self.cost.plainReady(n) and self.cost.verifyReady();
    }

    pub fn shouldSkipPredraft(
        self: *GroupSchedState,
        n: usize,
        cap: usize,
        priors: []const f32,
        max_d: []const usize,
        any_forced: bool,
        streamed_only: bool,
    ) bool {
        if (comptime unit_split.call_trunk_kld_extern) {
            return unit_call.callTyped("sushi_trunk_kld_spec_groupSchedShouldSkipPredraft", @TypeOf(shouldSkipPredraftImpl), .{ self, n, cap, priors, max_d, any_forced, streamed_only });
        }
        return self.shouldSkipPredraftImpl(n, cap, priors, max_d, any_forced, streamed_only);
    }

    pub fn shouldSkipPredraftImpl(
        self: *GroupSchedState,
        n: usize,
        cap: usize,
        priors: []const f32,
        max_d: []const usize,
        any_forced: bool,
        streamed_only: bool,
    ) bool {
        const ready = if (streamed_only)
            self.predraftGatingReady(n)
        else
            (n >= 2 and n <= max_rows and self.cost.plainReady(n) and self.cost.verifyReady());
        if (any_forced or !ready) {
            self.predraft_skip_streak = 0;
            self.predraft_probed = false;
            return false;
        }
        if (predraftBatchProfitable(&self.cost, n, cap, priors, max_d, predraft_draft_margin)) {
            self.predraft_skip_streak = 0;
            self.predraft_probed = false;
            return false;
        }
        if (self.gates[n].trial and self.gates[n].window == 0) {
            self.predraft_skip_streak = 0;
            self.predraft_probed = true;
            return false;
        }
        self.predraft_skip_streak +|= 1;
        if (self.predraft_skip_streak >= predraft_probe_interval) {
            self.predraft_skip_streak = 0;
            self.predraft_probed = true;
            return false;
        }
        self.predraft_probed = false;
        return true;
    }

    pub fn shouldSkipPredraftBatch(
        self: *GroupSchedState,
        n: usize,
        cap: usize,
        priors: []const f32,
        max_d: []const usize,
        any_forced: bool,
    ) bool {
        return self.shouldSkipPredraft(n, cap, priors, max_d, any_forced, true);
    }

    pub fn predraftSlotMinPrior(self: *GroupSchedState, n: usize, any_forced: bool) f64 {
        if (any_forced or !self.predraftGatingReady(n) or self.predraft_probed) return 0.0;
        self.predraft_slot_probe_ticks +%= 1;
        if ((self.predraft_slot_probe_ticks % predraft_probe_interval) == 0) return 0.0;
        return self.cost.minRowAcceptProb(n) * predraft_slot_margin;
    }

    pub fn maybeProbePlainGain(
        self: *GroupSchedState,
        n: usize,
        cap: usize,
        max_rows_slot: []const usize,
        prob_slices: []const []const f32,
        final_rows: []usize,
    ) bool {
        if (comptime unit_split.call_trunk_kld_extern) {
            return unit_call.callTyped("sushi_trunk_kld_spec_groupSchedMaybeProbePlainGain", @TypeOf(maybeProbePlainGainImpl), .{ self, n, cap, max_rows_slot, prob_slices, final_rows });
        }
        return self.maybeProbePlainGainImpl(n, cap, max_rows_slot, prob_slices, final_rows);
    }

    pub fn maybeProbePlainGainImpl(
        self: *GroupSchedState,
        n: usize,
        cap: usize,
        max_rows_slot: []const usize,
        prob_slices: []const []const f32,
        final_rows: []usize,
    ) bool {
        if (n == 0 or n > max_rows) return false;
        var total_rows: usize = 0;
        for (final_rows[0..n]) |w| total_rows += w;
        const eff_cap = self.cost.effectiveRowCap(n, cap);
        const avail = eff_cap -| total_rows;
        if (avail == 0) {
            self.plain_gain_streak = 0;
            return false;
        }

        var has_candidate = false;
        for (0..n) |i| {
            if (final_rows[i] == 0 or final_rows[i] >= max_rows_slot[i]) continue;
            const next_j = VerifyRows.fromUsize(final_rows[i]).drafts().asUsize();
            if (next_j >= prob_slices[i].len) continue;
            if (UnitProb.clamp(prob_slices[i][next_j]).raw >= plain_gain_probe_min_prob) {
                has_candidate = true;
                break;
            }
        }
        if (!has_candidate) {
            self.plain_gain_streak = 0;
            return false;
        }
        self.plain_gain_streak +|= 1;
        if (self.plain_gain_streak < self.plainGainProbeInterval()) return false;
        self.plain_gain_streak = 0;

        const target_extra = @min(avail, @max(@as(usize, 2), (n * 3 + 3) / 4));
        var surv: [max_rows]f64 = @splat(1.0);
        for (0..n) |i| {
            for (0..VerifyRows.fromUsize(final_rows[i]).drafts().asUsize()) |j| {
                const pj: f64 = if (j < prob_slices[i].len) UnitProb.clamp(prob_slices[i][j]).asF64() else 0.0;
                surv[i] *= pj;
            }
        }
        var added: usize = 0;
        while (added < target_extra) {
            var best_i: ?usize = null;
            var best_q: f64 = 0.0;
            for (0..n) |k| {
                const i = ((self.draft_rr % n) + k) % n;
                if (final_rows[i] == 0 or final_rows[i] >= max_rows_slot[i]) continue;
                const next_j = VerifyRows.fromUsize(final_rows[i]).drafts().asUsize();
                if (next_j >= prob_slices[i].len) continue;
                const q = surv[i] * UnitProb.clamp(prob_slices[i][next_j]).asF64();
                if (q > best_q) {
                    best_q = q;
                    best_i = i;
                }
            }
            const bi = best_i orelse break;
            if (best_q < @as(f64, plain_gain_probe_min_prob)) break;
            surv[bi] = best_q;
            final_rows[bi] += 1;
            added += 1;
        }
        if (added > 0) self.plain_gain_probed = true;
        return added > 0;
    }

    pub fn resetGateOnBatchChange(self: *GroupSchedState, n: usize, sig: u64) void {
        if (n == 0 or n > max_rows) return;
        const batch_changed = sig != self.gates[n].batch_sig;
        const was_plain = self.gates[n].mode == .plain;
        self.gates[n].resetOnBatchChange(sig);
        if (was_plain and self.gates[n].mode != .plain) self.resetPlainGain();
        if (batch_changed) self.resetPredraftGate();
    }

    pub fn copyOnlyAllowedDuringPlain(self: *const GroupSchedState, n: usize) bool {
        if (n == 0 or n > max_rows) return false;
        return self.gates[n].mode == .plain and self.gates[n].plain_tokens >= 3 *| @as(u32, @intCast(n));
    }

    pub fn observeVerify(
        self: *GroupSchedState,
        n: usize,
        total_rows: usize,
        draft_ms: f64,
        verify_only_ms: f64,
        finish_overhead_ms: f64,
        total_tokens: u32,
        any_forced: bool,
        epoch_moved: bool,
    ) void {
        self.observeVerifyWithLookup(n, total_rows, draft_ms, verify_only_ms, finish_overhead_ms, total_tokens, any_forced, false, epoch_moved);
    }

    pub fn observeVerifyWithLookup(
        self: *GroupSchedState,
        n: usize,
        total_rows: usize,
        draft_ms: f64,
        verify_only_ms: f64,
        finish_overhead_ms: f64,
        total_tokens: u32,
        any_forced: bool,
        lookup_only: bool,
        epoch_moved: bool,
    ) void {
        self.observeVerifyWithLookupFill(n, total_rows, draft_ms, verify_only_ms, finish_overhead_ms, null, total_tokens, any_forced, lookup_only, epoch_moved);
    }

    pub fn observeVerifyWithLookupFill(
        self: *GroupSchedState,
        n: usize,
        total_rows: usize,
        draft_ms: f64,
        verify_only_ms: f64,
        finish_overhead_ms: f64,
        fill_ms: ?f64,
        total_tokens: u32,
        any_forced: bool,
        lookup_only: bool,
        epoch_moved: bool,
    ) void {
        self.observeVerifyWithLookupFillWide(n, total_rows, draft_ms, verify_only_ms, finish_overhead_ms, fill_ms, total_tokens, any_forced, lookup_only, false, epoch_moved);
    }

    pub fn observeVerifyWithLookupFillWide(
        self: *GroupSchedState,
        n: usize,
        total_rows: usize,
        draft_ms: f64,
        verify_only_ms: f64,
        finish_overhead_ms: f64,
        fill_ms: ?f64,
        total_tokens: u32,
        any_forced: bool,
        lookup_only: bool,
        wide_draft: bool,
        epoch_moved: bool,
    ) void {
        if (comptime unit_split.call_trunk_kld_extern) {
            return unit_call.callTyped("sushi_trunk_kld_spec_groupSchedObserveVerify", @TypeOf(observeVerifyWithLookupFillWideImpl), .{ self, n, total_rows, draft_ms, verify_only_ms, finish_overhead_ms, fill_ms, total_tokens, any_forced, lookup_only, wide_draft, epoch_moved });
        }
        return self.observeVerifyWithLookupFillWideImpl(n, total_rows, draft_ms, verify_only_ms, finish_overhead_ms, fill_ms, total_tokens, any_forced, lookup_only, wide_draft, epoch_moved);
    }

    pub fn observeVerifyWithLookupFillWideImpl(
        self: *GroupSchedState,
        n: usize,
        total_rows: usize,
        draft_ms: f64,
        verify_only_ms: f64,
        finish_overhead_ms: f64,
        fill_ms: ?f64,
        total_tokens: u32,
        any_forced: bool,
        lookup_only: bool,
        wide_draft: bool,
        epoch_moved: bool,
    ) void {
        const was_probe = self.plain_gain_probed;
        self.plain_gain_probed = false;
        self.predraft_probed = false;
        if (epoch_moved or n == 0 or n > max_rows) return;
        const prev_row_ms = self.cost.row_ms;
        const plain_ready = !self.cost.policy.require_measured_plain or self.cost.plain_ms[n] > 0;
        self.cost.observeVerifyWithFillWide(n, total_rows, verify_only_ms, finish_overhead_ms, draft_ms, fill_ms, wide_draft and !lookup_only);
        if (!lookup_only) self.predraft_skip_streak = 0;
        if (!was_probe) {
            self.plain_gain_streak = 0;
            self.plain_gain_probe_lost = false;
        } else if (self.cost.row_ms < prev_row_ms - 1e-6) {
            self.plain_gain_probe_lost = false;
        }
        if (!any_forced and total_tokens > 0) {
            if (lookup_only) {
                self.gates[n].observeLookup(total_tokens);
                return;
            }
            const round_ms = draft_ms + verify_only_ms + finish_overhead_ms;
            if (std.math.isFinite(draft_ms) and draft_ms >= 0 and
                std.math.isFinite(verify_only_ms) and verify_only_ms >= 0 and
                std.math.isFinite(finish_overhead_ms) and finish_overhead_ms >= 0 and
                std.math.isFinite(round_ms) and round_ms > 0)
            {
                const gate = &self.gates[n];
                const lost = if (gate.serial_ms) |serial|
                    cost_model.Profitability.msPerTokLoses(round_ms, @floatFromInt(total_tokens), serial, gate.cfg.margin)
                else
                    false;
                gate.observeRound(round_ms, total_tokens);
                if (gate.mode == .plain) {
                    self.resetPlainGain();
                    self.resetPredraftGate();
                } else if (was_probe) {
                    if (lost and plain_ready and self.cost.row_ms >= prev_row_ms - 1e-6) {
                        self.plain_gain_probe_lost = true;
                    } else if (!lost or self.cost.row_ms < prev_row_ms - 1e-6) {
                        self.plain_gain_probe_lost = false;
                    }
                }
            }
        }
    }

    pub fn observePlainLookupWithFill(self: *GroupSchedState, n: usize, ms: f64, fill_ms: ?f64, epoch_moved: bool) void {
        self.predraft_probed = false;
        if (epoch_moved or n == 0 or n > max_rows) return;
        if (!std.math.isFinite(ms) or ms <= 0) return;
        self.cost.observePlainWithFill(n, ms, fill_ms);
        self.gates[n].observeLookup(@intCast(n));
    }

    pub fn observePlainPredraft(self: *GroupSchedState, n: usize, ms: f64, fill_ms: ?f64, epoch_moved: bool) void {
        self.predraft_probed = false;
        if (epoch_moved or n == 0 or n > max_rows) return;
        if (!std.math.isFinite(ms) or ms <= 0) return;
        const allow_drift = self.cost.minRowAcceptProb(n) > 0.85;
        self.cost.observePlainWithFillOptDrift(n, ms, fill_ms, allow_drift);
        self.gates[n].reprice_first = 0;
        self.gates[n].since_probe +|= @intCast(n);
    }

    pub fn observePlain(
        self: *GroupSchedState,
        n: usize,
        ms: f64,
        round_draft_ms: ?f64,
        epoch_moved: bool,
    ) void {
        self.observePlainWithFill(n, ms, null, round_draft_ms, epoch_moved);
    }

    pub fn observePlainWithFill(
        self: *GroupSchedState,
        n: usize,
        ms: f64,
        fill_ms: ?f64,
        round_draft_ms: ?f64,
        epoch_moved: bool,
    ) void {
        if (comptime unit_split.call_trunk_kld_extern) {
            return unit_call.callTyped("sushi_trunk_kld_spec_groupSchedObservePlain", @TypeOf(observePlainWithFillImpl), .{ self, n, ms, fill_ms, round_draft_ms, epoch_moved });
        }
        return self.observePlainWithFillImpl(n, ms, fill_ms, round_draft_ms, epoch_moved);
    }

    pub fn observePlainWithFillImpl(
        self: *GroupSchedState,
        n: usize,
        ms: f64,
        fill_ms: ?f64,
        round_draft_ms: ?f64,
        epoch_moved: bool,
    ) void {
        const was_predraft_probe = self.predraft_probed;
        self.predraft_probed = false;
        if (epoch_moved or n == 0 or n > max_rows) return;
        if (!std.math.isFinite(ms) or ms <= 0) return;
        self.cost.observePlainWithFill(n, ms, fill_ms);
        const gate = &self.gates[n];
        if (round_draft_ms) |draft_ms| {
            gate.reprice_first = 0;
            const shield_probe = !was_predraft_probe and self.plain_gain_streak > 0 and
                (!self.plain_gain_probe_lost or (gate.trial and gate.window == 0));
            if (!shield_probe) {
                const round_ms = draft_ms + ms;
                if (std.math.isFinite(draft_ms) and draft_ms >= 0 and std.math.isFinite(round_ms) and round_ms > 0) {
                    gate.observeRound(round_ms, @intCast(n));
                    if (gate.mode == .plain) {
                        self.resetPlainGain();
                        self.resetPredraftGate();
                    }
                }
            }
        } else {
            self.resetPlainGain();
            self.resetPredraftGate();
            const per_tok = ms / @as(f64, @floatFromInt(n));
            gate.observePlainBatch(per_tok, @intCast(n));
        }
    }

    pub fn completePendingTick(self: *GroupSchedState, tick_ns: u64) void {
        if (comptime unit_split.call_trunk_kld_extern) {
            return unit_call.callTyped("sushi_trunk_kld_spec_groupSchedCompletePendingTick", @TypeOf(completePendingTickImpl), .{ self, tick_ns });
        }
        return self.completePendingTickImpl(tick_ns);
    }

    pub fn completePendingTickImpl(self: *GroupSchedState, tick_ns: u64) void {
        const obs = self.pending_tick_obs orelse return;
        self.pending_tick_obs = null;
        switch (obs) {
            .plain => |p| {
                if (tick_ns == 0) {
                    self.plain_gain_probed = false;
                    self.predraft_probed = false;
                    return;
                }
                const ms_total: f64 = @as(f64, @floatFromInt(tick_ns)) / 1e6;
                if (p.lookup_plain) {
                    self.observePlainLookupWithFill(p.n, ms_total, p.fill_ms, p.epoch_moved);
                    return;
                }
                if (p.predraft_plain) {
                    self.observePlainPredraft(p.n, ms_total, p.fill_ms, p.epoch_moved);
                    return;
                }
                if (p.round_draft_ms) |d| {
                    if (!std.math.isFinite(d) or d < 0) {
                        self.plain_gain_probed = false;
                        self.predraft_probed = false;
                        return;
                    }
                }
                const plain_only_ms: f64 = if (p.round_draft_ms) |d| @max(0.1, ms_total - d) else ms_total;
                self.observePlainWithFill(p.n, plain_only_ms, p.fill_ms, p.round_draft_ms, p.epoch_moved);
            },
            .verify => |v| {
                const post_ms: f64 = @max(0.0, @as(f64, @floatFromInt(tick_ns -| v.pre_ns)) / 1e6);
                self.observeVerifyWithLookupFillWide(v.n, v.total_rows, v.draft_ms, v.verify_only_ms, v.finish_overhead_ms + post_ms, v.fill_ms, v.total_tokens, v.any_forced, v.lookup_only, v.wide_draft, v.epoch_moved);
            },
        }
    }

    pub fn estimatedPlainNs(self: *const GroupSchedState, n: usize) u64 {
        return self.cost.estimatedPlainNs(n);
    }
};

test "SoloPolicy draftLimit and draftCap across fast/spiky/streamed/wide ladders and remaining budget" {
    const t = std.testing;

    // Short block (default_block = 5): low_stages == 3 gates only when streamed or draft_ms >= 0.20 * plain_ms.
    var p = SoloPolicy.init(.{}, spec_types.default_block);
    p.cost.streamed = false;
    p.cost.plain_ms = 10.0;
    p.cost.draft_ms = 1.9; // < 20% of plain_ms
    p.low_stages = 3;
    try t.expectEqual(@as(?u32, null), p.draftLimit());
    try t.expectEqual(@as(?u32, null), p.draftCap(.off, null, spec_types.default_block, null));

    // Spiky drafter (draft_ms == 0.20 * plain_ms) clamps to short_drafts.
    p.cost.draft_ms = 2.0;
    try t.expectEqual(@as(?u32, SoloPolicy.short_drafts), p.draftLimit());
    try t.expectEqual(@as(?u32, SoloPolicy.short_drafts), p.draftCap(.off, null, spec_types.default_block, null));

    // Streamed load clamps at low_stages == 3 (not 2) even when draft_ms < 0.20 * plain_ms.
    p.cost.streamed = true;
    p.cost.draft_ms = 0.5;
    p.low_stages = 2;
    try t.expectEqual(@as(?u32, null), p.draftLimit());
    p.low_stages = 3;
    try t.expectEqual(@as(?u32, SoloPolicy.short_drafts), p.draftLimit());

    // Wide block (B=8): fast resident drafters hold floor at default_block (5) instead of
    // demoting to short_drafts (2) after 2 misses, while still climbing to full 8 on saturation.
    const conf8 = [_]f32{ 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0 };
    var res8 = SoloPolicy.initWithPriors(.{}, 8, .{ .plain_ms = 18.0, .step_ms = 1.2, .draft_ms = 2.0 });
    try t.expectEqual(@as(?u32, 5), res8.draftLimit());
    res8.observeRound(&conf8, 6, 0, 2.0, 19.0);
    res8.observeRound(&conf8, 6, 0, 2.0, 19.0);
    res8.observeRound(&conf8, 6, 0, 2.0, 19.0);
    try t.expectEqual(@as(?u32, 5), res8.draftLimit()); // stays at 5, never drops to 2
    res8.observeRound(&conf8, 6, 5, 2.0, 23.0);
    try t.expectEqual(@as(?u32, null), res8.draftLimit()); // climbs to full 8
    res8.observeRound(&conf8, 9, 0, 2.2, 22.0);
    res8.observeRound(&conf8, 9, 0, 2.2, 22.0);
    try t.expectEqual(@as(?u32, 5), res8.draftLimit()); // steps down 8 -> 5
    res8.observeRound(&conf8, 6, 0, 2.0, 19.0);
    res8.observeRound(&conf8, 6, 0, 2.0, 19.0);
    try t.expectEqual(@as(?u32, 5), res8.draftLimit()); // holds floor at 5

    // Spiky resident wide block (draft_ms >= 0.20 * plain_ms) still clamps 5 -> 2 after 2 misses.
    var spiky8 = SoloPolicy.initWithPriors(.{}, 8, .{ .plain_ms = 10.0, .step_ms = 1.2, .draft_ms = 2.5 });
    spiky8.observeRound(&conf8, 6, 0, 2.5, 11.0);
    spiky8.observeRound(&conf8, 6, 0, 2.5, 11.0);
    try t.expectEqual(@as(?u32, SoloPolicy.short_drafts), spiky8.draftLimit());

    // Streamed wide block still clamps 5 -> 2 after 2 misses.
    var str8 = SoloPolicy.init(.{}, 8);
    str8.observeRound(&conf8, 6, 0, 2.0, 30.0);
    str8.observeRound(&conf8, 6, 0, 2.0, 30.0);
    try t.expectEqual(@as(?u32, SoloPolicy.short_drafts), str8.draftLimit());
}

test "SoloPolicy allowShortDraftClamp edge cases: zero/non-finite costs, transient spike recovery, wide-rung isolation, and block sizes B=5..16" {
    const t = std.testing;
    const conf16: [16]f32 = @splat(1.0);

    // 1. Zero, negative, and non-finite costs on resident loads must NOT falsely trigger short_drafts clamping (0 >= 0 bug).
    inline for (.{ spec_types.default_block, 8 }) |blk| {
        const bad_pairs = [_][2]f32{
            .{ 0.0, 0.0 },
            .{ 0.0, 2.0 },
            .{ -10.0, 1.0 },
            .{ 10.0, -1.0 },
            .{ std.math.nan(f32), 2.0 },
            .{ 10.0, std.math.nan(f32) },
            .{ 10.0, std.math.inf(f32) },
            .{ std.math.inf(f32), std.math.inf(f32) },
        };
        for (bad_pairs) |pair| {
            var q = SoloPolicy.initWithPriors(.{}, blk, .{ .plain_ms = pair[0], .step_ms = 1.0, .draft_ms = pair[1] });
            q.low_stages = 3;
            q.draft_rung = 0;
            if (blk <= spec_types.default_block) {
                try t.expectEqual(@as(?u32, null), q.draftLimit());
            } else {
                try t.expectEqual(@as(?u32, 5), q.draftLimit());
            }
        }
    }

    // 2. Transient cold spike demotes 5 -> 2, then settling via observeRound OR observePlain immediately
    //    recovers draft_rung 0 -> 1 and clears rung_low_streak (no 1-round snap-back to 2 if spiky again).
    {
        var rec = SoloPolicy.initWithPriors(.{}, 8, .{ .plain_ms = 10.0, .step_ms = 1.2, .draft_ms = 2.05 });
        rec.observeRound(conf16[0..8], 6, 0, 2.05, 11.0);
        rec.observeRound(conf16[0..8], 6, 0, 2.05, 11.0);
        try t.expectEqual(@as(?u32, SoloPolicy.short_drafts), rec.draftLimit());
        try t.expectEqual(@as(u8, 0), rec.draft_rung);

        // Settling draft_ms below 0.20 * plain_ms on the very next round lifts draft_rung immediately (even on accepted == 0).
        rec.observeRound(conf16[0..8], 3, 0, 1.0, 11.0); // 0.85 * 2.05 + 0.15 * (2.05 * 0.7) = 1.95775 < 2.0
        try t.expect(rec.cost.draft_ms < 0.20 * rec.cost.plain_ms);
        try t.expectEqual(@as(u8, 1), rec.draft_rung);
        try t.expectEqual(@as(?u32, 5), rec.draftLimit());
    }
    {
        var rec_plain = SoloPolicy.initWithPriors(.{}, 8, .{ .plain_ms = 10.0, .step_ms = 1.2, .draft_ms = 2.05 });
        rec_plain.observeRound(conf16[0..8], 6, 0, 2.05, 11.0);
        rec_plain.observeRound(conf16[0..8], 6, 0, 2.05, 11.0);
        try t.expectEqual(@as(u8, 0), rec_plain.draft_rung);

        // Plain tick raises plain_ms so draft_ms < 0.20 * plain_ms: syncDraftRungFloor immediately lifts draft_rung 0 -> 1.
        rec_plain.observePlain(15.0); // 0.85 * 10 + 0.15 * 15 = 10.75 -> 0.20 * 10.75 = 2.15 > 2.05
        try t.expectEqual(@as(u8, 1), rec_plain.draft_rung);
        try t.expectEqual(@as(?u32, 5), rec_plain.draftLimit());

        // If draft_ms later ticks back over 0.20 * plain_ms, a healthy accepted == 1 plateau at B=5 stays at 5,
        // and a single accepted == 0 miss does NOT snap straight back to 2 (still requires 2 consecutive misses).
        rec_plain.cost.draft_ms = 2.5;
        rec_plain.observeRound(conf16[0..8], 6, 1, 2.5, 12.0);
        try t.expectEqual(@as(?u32, 5), rec_plain.draftLimit());
        try t.expectEqual(@as(u8, 1), rec_plain.draft_rung);
        rec_plain.observeRound(conf16[0..8], 6, 0, 2.5, 12.0);
        try t.expectEqual(@as(?u32, 5), rec_plain.draftLimit()); // 1st miss holds at 5
        rec_plain.observeRound(conf16[0..8], 6, 0, 2.5, 12.0);
        try t.expectEqual(@as(?u32, SoloPolicy.short_drafts), rec_plain.draftLimit()); // 2nd miss clamps to 2
    }
    {
        // Current round's fast draft_ms prevents stale 1-round-lag demotion on miss #2.
        var lag = SoloPolicy.initWithPriors(.{}, 8, .{ .plain_ms = 10.0, .step_ms = 1.2, .draft_ms = 2.05 });
        lag.observeRound(conf16[0..8], 6, 0, 2.05, 11.0); // miss 1 while spiky -> rung_low_streak = 1
        try t.expectEqual(@as(u8, 1), lag.rung_low_streak);
        lag.observeRound(conf16[0..8], 6, 0, 1.0, 11.0); // miss 2 brings draft_ms < 2.0 -> must NOT demote to 0
        try t.expectEqual(@as(u8, 1), lag.draft_rung);
        try t.expectEqual(@as(u8, 0), lag.rung_low_streak);
        try t.expectEqual(@as(?u32, 5), lag.draftLimit());
    }

    // 3. Wide-rung (B=8 / B=15) draft_ms >= 0.20 * plain_ms must NOT inflate allowShortDraftClamp()
    //    and falsely clamp 5 -> 2 after stepping down from a wide burst, while genuine B=5 spikiness still clamps.
    {
        var wb = SoloPolicy.initWithPriors(.{}, 8, .{ .plain_ms = 18.0, .step_ms = 1.2, .draft_ms = 2.2 });
        wb.observeRound(conf16[0..5], 6, 5, 2.2, 24.0); // climb 5 -> 8
        try t.expectEqual(@as(?u32, null), wb.draftLimit());
        for (0..16) |_| wb.observeRound(conf16[0..8], 9, 7, 4.5, 28.0); // B=8 draft_ms = 4.5 >= 0.20 * 18 = 3.6
        try t.expect(wb.cost.draft_ms >= 0.20 * wb.cost.plain_ms); // cost.draft_ms tracks B=8 for costs()
        // Step down 8 -> 5 on 2 misses at B=8.
        wb.observeRound(conf16[0..8], 9, 0, 4.5, 28.0);
        wb.observeRound(conf16[0..8], 9, 0, 4.5, 28.0);
        try t.expectEqual(@as(?u32, 5), wb.draftLimit());
        // 2 consecutive misses at B=5 (actual B=5 draft_ms = 2.2 < 3.6) must HOLD at 5, never drop to 2!
        wb.observeRound(conf16[0..5], 6, 0, 2.2, 24.0);
        wb.observeRound(conf16[0..5], 6, 0, 2.2, 24.0);
        try t.expectEqual(@as(?u32, 5), wb.draftLimit());
        try t.expectEqual(@as(u8, 1), wb.draft_rung);

        // If B=5 itself genuinely becomes spiky (>= 0.20 * plain_ms), base_draft_ms adapts and allows 5 -> 2.
        for (0..20) |_| wb.observeRound(conf16[0..5], 6, 0, 4.5, 24.0);
        try t.expectEqual(@as(?u32, SoloPolicy.short_drafts), wb.draftLimit());
    }

    // 4. Bounds and ladder safety across B = 5, 6, 7, 8, 12, 15, 16 on resident loads.
    inline for (.{ 5, 6, 7, 8, 12, 15, 16 }) |b| {
        var pol = SoloPolicy.initWithPriors(.{}, b, .{ .plain_ms = 18.0, .step_ms = 1.2, .draft_ms = 2.0 });
        if (b <= spec_types.default_block) {
            try t.expectEqual(@as(?u32, null), pol.draftLimit());
            for (0..4) |_| pol.observeRound(conf16[0..b], b + 1, 0, 2.0, 20.0);
            try t.expectEqual(@as(?u32, null), pol.draftLimit());
        } else {
            try t.expectEqual(@as(?u32, 5), pol.draftLimit());
            // Misses never demote below 5 on fast resident loads.
            for (0..4) |_| pol.observeRound(conf16[0..5], 6, 0, 2.0, 20.0);
            try t.expectEqual(@as(?u32, 5), pol.draftLimit());
            // Repeated full accepts climb cleanly to top rung (`null`) without out-of-bounds.
            for (0..6) |_| pol.observeRound(conf16[0..b], b + 1, b, 2.0, 25.0);
            try t.expectEqual(@as(?u32, null), pol.draftLimit());
            // Repeated misses step cleanly back down to floor 5 and stop there.
            for (0..12) |_| pol.observeRound(conf16[0..5], 6, 0, 2.0, 20.0);
            try t.expectEqual(@as(?u32, 5), pol.draftLimit());
        }
    }
}

test "EpisodeGate with SoloPolicy.gate_cfg backs off on losing trial, clears owed on retry, and recovers" {
    const t = std.testing;

    const gates = initGroupGates();
    try t.expect(gates[0].cfg.episode_reprice);

    var g = cost_model.EpisodeGate.init(SoloPolicy.gate_cfg);
    g.serial_ms = 10.0;
    // Drive 2 full losing windows (first sets strike=true, second enters .plain).
    var guard: usize = 0;
    while (g.mode != .plain and guard < 1024) : (guard += 1) {
        const act = g.next();
        if (act == .round) g.observeRoundWithRef(25.0, 1, 10.0) else g.observePlain(10.0);
    }
    try t.expectEqual(.plain, g.mode);
    const retrial_before = g.retrial;

    // Entering trial with only_on_loss=true clears owed debt and launches .round immediately.
    g.plain_tokens = g.retrial;
    g.owed = 3;
    try t.expectEqual(cost_model.Action.round, g.next());
    try t.expectEqual(@as(u32, 0), g.owed);
    try t.expect(g.trial);

    // Losing trial doubles retrial backoff up to retrial_cap, and never exceeds retrial_cap.
    for (0..g.cfg.window_rounds) |_| g.observeRoundWithRef(25.0, 1, 10.0);
    try t.expectEqual(.plain, g.mode);
    try t.expect(!g.trial);
    try t.expectEqual(@min(retrial_before * 2, g.cfg.retrial_cap), g.retrial);

    g.retrial = g.cfg.retrial_cap;
    g.plain_tokens = g.retrial;
    try t.expectEqual(cost_model.Action.round, g.next());
    try t.expect(g.trial);
    for (0..g.cfg.window_rounds) |_| g.observeRoundWithRef(25.0, 1, 10.0);
    try t.expectEqual(.plain, g.mode);
    try t.expectEqual(g.cfg.retrial_cap, g.retrial);

    // Winning trial resets retrial back to retrial_tokens and stays in rounds mode.
    g.plain_tokens = g.retrial;
    try t.expectEqual(cost_model.Action.round, g.next());
    try t.expect(g.trial);
    for (0..g.cfg.window_rounds) |_| g.observeRoundWithRef(12.0, 4, 10.0);
    try t.expectEqual(.rounds, g.mode);
    try t.expect(!g.trial and !g.strike);
    try t.expectEqual(g.cfg.retrial_tokens, g.retrial);
}

test "planner: survivalDraftCount and SoloPolicy.rowsWithCutoff truncate dead tail drafts losslessly" {
    const t = std.testing;

    // 1. survivalDraftCount exact cumulative product & edge cases.
    const probs = [_]f32{ 0.80, 0.50, 0.40, 0.20, 0.10 };
    // Cumulative survivals: 0.80, 0.40, 0.16, 0.032, 0.0032
    try t.expectEqual(@as(usize, 5), survivalDraftCount(&probs, 0.0));
    try t.expectEqual(@as(usize, 5), survivalDraftCount(&probs, -0.1));
    try t.expectEqual(@as(usize, 5), survivalDraftCount(&probs, std.math.nan(f32)));
    try t.expectEqual(@as(usize, 3), survivalDraftCount(&probs, 0.12));
    try t.expectEqual(@as(usize, 3), survivalDraftCount(&probs, 0.16));
    try t.expectEqual(@as(usize, 2), survivalDraftCount(&probs, 0.20));
    try t.expectEqual(@as(usize, 1), survivalDraftCount(&probs, 0.50));
    try t.expectEqual(@as(usize, 0), survivalDraftCount(&probs, 0.90));

    // 2. SoloPolicy.rowsWithCutoff on TP2 resident priors (plain=16, step=1.2, draft=2.0).
    var p = SoloPolicy.initWithPriors(.{}, 5, .{ .plain_ms = 16.0, .step_ms = 1.2, .draft_ms = 2.0, .streamed = false });
    // Raw logits -> sigmoid ≈ [0.80, 0.50, 0.40, 0.20, 0.10]
    const conf = [_]f32{ 1.3863, 0.0, -0.4055, -1.3863, -2.1972 };
    // Disabled cutoff matches rows() identically.
    try t.expectEqual(p.rows(&conf), p.rowsWithCutoff(&conf, 0.0));
    // Cutoff 0.20 trims to <= 3 rows (2 surviving drafts: 0.80, 0.40).
    try t.expectEqual(@as(u32, 3), p.rowsWithCutoff(&conf, 0.20));
    // Cutoff 0.50 trims to 2 rows (1 surviving draft: 0.80).
    try t.expectEqual(@as(u32, 2), p.rowsWithCutoff(&conf, 0.50));
    // Cutoff 0.90 cuts even d1 (bypassing r2 > r1 rescue) down to 1 plain row.
    try t.expectEqual(@as(u32, 1), p.rowsWithCutoff(&conf, 0.90));

    // 3. Respects range.min_rows floor.
    p.range.min_rows = 3;
    try t.expectEqual(@as(u32, 3), p.rowsWithCutoff(&conf, 0.90));
}

test "planner: observeRoundBounded never records masked tail drafts as false rejections" {
    const t = std.testing;
    var p = SoloPolicy.initWithPriors(.{}, 5, .{ .plain_ms = 16.0, .step_ms = 1.2, .draft_ms = 2.0, .streamed = false });
    const conf = [_]f32{ 2.0, 2.0, -1.0, -1.0, -1.0 };
    const bin_tail = Calibration.bin(UnitProb.fromLogit(ConfLogit.fromRaw(conf[2])));
    const hit_before = p.calib_tail.hit[bin_tail];
    const seen_before = p.calib_tail.seen[bin_tail];

    // Forward ran 6 rows, masked to exact_rows=3 (only d0, d1 judged), and both d0 & d1 accepted (accepted=2).
    // d2 (index 2, conf=-1.0) was masked and MUST NOT be observed as rejected in calib_tail.
    p.observeRoundBounded(&conf, 6, 3, 2, 2.0, 22.0);
    try t.expectEqual(hit_before, p.calib_tail.hit[bin_tail]);
    try t.expectEqual(seen_before, p.calib_tail.seen[bin_tail]);
}

test "SoloPolicy grouped wide-block burst ladder holds B=5 unchanged, floors resident B=8 at 5, widens on sustained bursts, and drops immediately on miss or plain prune" {
    const t = std.testing;

    // 1. Stock B=5: groupDraftLimit is strictly identical to draftLimit() (100% no-op).
    {
        var b5 = SoloPolicy.initWithPriors(.{}, 5, .{ .plain_ms = 14.5, .step_ms = 2.5, .draft_ms = 3.0 });
        try t.expectEqual(b5.draftLimit(), b5.groupDraftLimit(false));
        try t.expectEqual(b5.draftLimit(), b5.groupDraftLimit(true));
        b5.observeGroupDraftOutcome(5, false, false);
        b5.observeGroupDraftOutcome(5, false, false);
        b5.observeGroupPlainPrune();
        try t.expectEqual(@as(?u32, null), b5.groupDraftLimit(false));
        b5.low_stages = 3;
        try t.expectEqual(b5.draftLimit(), b5.groupDraftLimit(false));
    }

    // 2. Resident B=8 with stale solo priors (3.0 / 14.5 >= 0.20): grouped ladder uses live
    //    grouped allow_short_clamp=false -> never demotes 5 -> 2 on misses, needs 2 consecutive
    //    5-accept rounds to widen 5 -> 8, stays at 8 while accepted >= 6, and drops back to 5
    //    immediately on accepted <= 5 or plain pruning.
    {
        var g8 = SoloPolicy.initWithPriors(.{}, 8, .{ .plain_ms = 14.5, .step_ms = 2.5, .draft_ms = 3.0 });
        try t.expectEqual(@as(?u32, 5), g8.groupDraftLimit(false));

        // Repeated zero-accept rounds never demote below 5 on fast resident grouped loads.
        for (0..5) |_| g8.observeGroupDraftOutcome(0, false, false);
        try t.expectEqual(@as(?u32, 5), g8.groupDraftLimit(false));
        try t.expectEqual(@as(u8, 1), g8.group_draft_rung);

        // Single 5-accept fluke stays at 5; next non-saturating round clears burst streak.
        g8.observeGroupDraftOutcome(5, false, false);
        try t.expectEqual(@as(?u32, 5), g8.groupDraftLimit(false));
        g8.observeGroupDraftOutcome(4, false, false);
        g8.observeGroupDraftOutcome(5, false, false);
        try t.expectEqual(@as(?u32, 5), g8.groupDraftLimit(false));

        // Two consecutive 5-accept rounds widen 5 -> 8 (top rung -> null).
        g8.observeGroupDraftOutcome(5, false, false);
        try t.expectEqual(@as(?u32, null), g8.groupDraftLimit(false));
        try t.expectEqual(@as(u8, 2), g8.group_draft_rung);

        // Accepting >= 6 drafts sustains rung 2 (width 8).
        g8.observeGroupDraftOutcome(6, false, false);
        try t.expectEqual(@as(?u32, null), g8.groupDraftLimit(false));
        g8.observeGroupDraftOutcome(8, false, false);
        try t.expectEqual(@as(?u32, null), g8.groupDraftLimit(false));

        // Copy-extended full prefix does not spuriously demote.
        g8.observeGroupDraftOutcome(5, true, false);
        try t.expectEqual(@as(?u32, null), g8.groupDraftLimit(false));

        // Single round with accepted <= 5 immediately steps back 8 -> 5 with cleared streak (no ping-pong).
        g8.observeGroupDraftOutcome(5, false, false);
        try t.expectEqual(@as(?u32, 5), g8.groupDraftLimit(false));
        g8.observeGroupDraftOutcome(5, false, false);
        try t.expectEqual(@as(?u32, 5), g8.groupDraftLimit(false));
        g8.observeGroupDraftOutcome(5, false, false);
        try t.expectEqual(@as(?u32, null), g8.groupDraftLimit(false));

        // Plain pruning immediately resets widened rung 8 -> 5 and clears burst streak.
        g8.observeGroupPlainPrune();
        try t.expectEqual(@as(?u32, 5), g8.groupDraftLimit(false));
        try t.expectEqual(@as(u8, 1), g8.group_draft_rung);
        try t.expectEqual(@as(u8, 0), g8.group_burst_streak);
    }

    // 3. Streamed/spiky B=8 (allow_short_clamp=true) retains 5 -> 2 clamp after 2 zero-accept rounds
    //    and recovers to 5 on accepted >= 2, then respects floor=5 once allow_short_clamp turns false.
    {
        var s8 = SoloPolicy.init(.{}, 8);
        try t.expectEqual(@as(?u32, 5), s8.groupDraftLimit(true));
        s8.observeGroupDraftOutcome(0, false, true);
        try t.expectEqual(@as(?u32, 5), s8.groupDraftLimit(true));
        s8.observeGroupDraftOutcome(0, false, true);
        try t.expectEqual(@as(?u32, SoloPolicy.short_drafts), s8.groupDraftLimit(true));
        // If cost transitions to resident/non-spiky, floor immediately lifts back to 5.
        try t.expectEqual(@as(?u32, 5), s8.groupDraftLimit(false));
        s8.observeGroupDraftOutcome(2, false, true);
        try t.expectEqual(@as(?u32, 5), s8.groupDraftLimit(true));
    }

    // 4. Explicit --mtp-min-depth / pinned depth bypasses grouped ladder cap (returns null).
    {
        var pinned = SoloPolicy.init(.{ .min = 8, .max = 8 }, 8);
        try t.expectEqual(@as(?u32, null), pinned.groupDraftLimit(false));
        var floored = SoloPolicy.init(.{ .min = 2, .max = 8 }, 8);
        try t.expectEqual(@as(?u32, null), floored.groupDraftLimit(false));
    }

    // 5. GroupCost.allowShortDraftClamp tracks stream_mode, draft_ms >= 0.20 * plainAt(n),
    //    guards zero/negative/non-finite/out-of-range inputs, and isolates wide-rung (> 5) bursts
    //    via base_draft_ms so wide drafts cannot falsely clamp sibling slots 5 -> 2.
    {
        const policy: cost_model.CostPolicy = .{
            .resident = .{ .base_ms = 24.0, .row_ms = 2.0, .draft_ms = 4.5 },
            .streamed = .{ .base_ms = 35.0, .row_ms = 5.0, .draft_ms = 5.0 },
        };
        var res = cost_model.GroupCost.forLoad(policy, true);
        try t.expect(!res.allowShortDraftClamp(0));
        try t.expect(!res.allowShortDraftClamp(max_rows + 1));
        try t.expect(!res.allowShortDraftClamp(5));
        try t.expect(!res.allowShortDraftClamp(8));
        res.plain_ms[5] = 32.0;
        res.draft_ms = 6.4; // exact 20%
        try t.expect(res.allowShortDraftClamp(5));
        res.draft_ms = 6.3;
        try t.expect(!res.allowShortDraftClamp(5));

        // Zero, negative, and non-finite costs never falsely trigger clamping (no 0 >= 0 or NaN bypass).
        const bad_cases = [_][2]f64{
            .{ 0.0, 0.0 },
            .{ 0.0, 4.5 },
            .{ -20.0, 4.5 },
            .{ 24.0, 0.0 },
            .{ 24.0, -1.0 },
            .{ std.math.nan(f64), 4.5 },
            .{ 24.0, std.math.nan(f64) },
            .{ 24.0, std.math.inf(f64) },
            .{ std.math.inf(f64), std.math.inf(f64) },
        };
        for (bad_cases) |pair| {
            var bad = cost_model.GroupCost.forLoad(.{
                .resident = .{ .base_ms = pair[0], .row_ms = 0.0, .draft_ms = pair[1] },
                .streamed = policy.streamed,
            }, true);
            bad.plain_ms[4] = pair[0];
            try t.expect(!bad.allowShortDraftClamp(4));
        }

        // Wide-rung (B=8) burst draft_ms >= 0.20 * plainAt(4) must NOT trip allowShortDraftClamp(4)
        // for sibling slots, while genuine B=5 spikiness still adapts base_draft_ms and enables clamping.
        var gs: GroupSchedState = .{};
        gs.ensure(.{
            .resident = .{ .base_ms = 16.0, .row_ms = 2.0, .draft_ms = 3.8 },
            .streamed = policy.streamed,
        }, true);
        gs.cost.plain_ms[4] = 24.0; // 20% threshold = 4.8 ms
        try t.expect(!gs.cost.allowShortDraftClamp(4));
        for (0..12) |_| {
            gs.pending_tick_obs = .{ .verify = .{
                .n = 4,
                .total_rows = 24,
                .draft_ms = 6.5,
                .verify_only_ms = 36.0,
                .finish_overhead_ms = 1.0,
                .pre_ns = 44_000_000,
                .total_tokens = 18,
                .any_forced = false,
                .wide_draft = true,
                .epoch_moved = false,
            } };
            gs.completePendingTick(44_000_000);
        }
        try t.expect(gs.cost.draft_ms >= 0.20 * gs.cost.plainAt(4));
        try t.expect(!gs.cost.allowShortDraftClamp(4));
        for (0..16) |_| {
            gs.observeVerifyWithLookupFillWide(4, 20, 5.5, 34.0, 1.0, null, 12, false, false, false, false);
        }
        try t.expect(gs.cost.allowShortDraftClamp(4));

        const str = cost_model.GroupCost.forLoad(policy, false);
        try t.expect(str.allowShortDraftClamp(5));
    }

    // 6. Multi-rung wide blocks (B=6, 7, 12, 15, 16): clean bounds safety and no burst-streak leak
    //    when a copy-extended full prefix breaks consecutive saturation at an intermediate rung.
    {
        var g12 = SoloPolicy.initWithPriors(.{}, 12, .{ .plain_ms = 14.5, .step_ms = 2.5, .draft_ms = 3.0 });
        g12.observeGroupDraftOutcome(5, false, false);
        g12.observeGroupDraftOutcome(5, false, false);
        try t.expectEqual(@as(?u32, 8), g12.groupDraftLimit(false)); // rung 2 (8), top is rung 3 (12)
        g12.observeGroupDraftOutcome(7, false, false); // burst_streak = 1 toward rung 3
        try t.expectEqual(@as(u8, 1), g12.group_burst_streak);
        // Copy-extended capped prefix (accepted=5 <= prev_rung_w=5) must hold rung 2 AND clear burst_streak.
        g12.observeGroupDraftOutcome(5, true, false);
        try t.expectEqual(@as(?u32, 8), g12.groupDraftLimit(false));
        try t.expectEqual(@as(u8, 0), g12.group_burst_streak);
        // Single 7-accept after the break must NOT promote to rung 3; a 2nd consecutive 7-accept promotes.
        g12.observeGroupDraftOutcome(7, false, false);
        try t.expectEqual(@as(?u32, 8), g12.groupDraftLimit(false));
        g12.observeGroupDraftOutcome(7, false, false);
        try t.expectEqual(@as(?u32, null), g12.groupDraftLimit(false)); // top rung 3 -> null (12)
        try t.expectEqual(@as(u8, 3), g12.group_draft_rung);
        // Accepted == 9 (> 8) sustains rung 3; accepted == 8 (<= 8) drops to rung 2 (8).
        g12.observeGroupDraftOutcome(9, false, false);
        try t.expectEqual(@as(?u32, null), g12.groupDraftLimit(false));
        g12.observeGroupDraftOutcome(8, false, false);
        try t.expectEqual(@as(?u32, 8), g12.groupDraftLimit(false));
        // Plain prune drops straight from any widened rung to 5.
        g12.observeGroupPlainPrune();
        try t.expectEqual(@as(?u32, 5), g12.groupDraftLimit(false));

        inline for (.{ 6, 7, 8, 12, 15, 16 }) |b| {
            var pol = SoloPolicy.initWithPriors(.{}, b, .{ .plain_ms = 14.5, .step_ms = 2.5, .draft_ms = 3.0 });
            try t.expectEqual(@as(?u32, 5), pol.groupDraftLimit(false));
            for (0..8) |_| pol.observeGroupDraftOutcome(b, false, false);
            try t.expectEqual(@as(?u32, null), pol.groupDraftLimit(false));
            pol.observeGroupPlainPrune();
            try t.expectEqual(@as(?u32, 5), pol.groupDraftLimit(false));
        }
    }
}

test "GroupSchedState: scratch slot survives ensure and frees cleanly on idempotent deinit" {
    const t = std.testing;
    const DummyScratch = struct {
        buf: [64]u64 = @splat(0),
        fn destroyOpaque(raw: *anyopaque, alloc: std.mem.Allocator) void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            alloc.destroy(self);
        }
    };
    var gs: GroupSchedState = .{};
    const policy: cost_model.CostPolicy = .{
        .resident = .{ .base_ms = 10.0, .row_ms = 1.0, .draft_ms = 2.0 },
        .streamed = .{ .base_ms = 20.0, .row_ms = 2.0, .draft_ms = 4.0 },
    };
    gs.ensure(policy, true);
    const sc = try t.allocator.create(DummyScratch);
    sc.buf[0] = 42;
    gs.scratch = .{
        .ptr = sc,
        .deinit_fn = DummyScratch.destroyOpaque,
        .allocator = t.allocator,
    };
    // Idempotent ensure must not clobber the attached scratch slot.
    gs.ensure(policy, true);
    try t.expectEqual(@as(?*anyopaque, sc), gs.scratch.ptr);
    gs.deinit();
    try t.expect(gs.scratch.ptr == null);
    // Double deinit is safe and idempotent.
    gs.deinit();
}

test "planner: branded ConfLogit/UnitProb and DraftCount/VerifyRows enforce domain boundaries with zero layout overhead" {
    const t = std.testing;

    // 1. Zero-cost single-scalar layout.
    try t.expectEqual(@sizeOf(f32), @sizeOf(ConfLogit));
    try t.expectEqual(@sizeOf(f32), @sizeOf(UnitProb));
    try t.expectEqual(@sizeOf(u32), @sizeOf(DraftCount));
    try t.expectEqual(@sizeOf(u32), @sizeOf(VerifyRows));

    // 2. UnitProb.clamp / fromFinite / fromLogit handle finite, out-of-range, NaN, and ±Inf safely.
    try t.expectEqual(@as(f32, 0.0), UnitProb.clamp(-0.5).raw);
    try t.expectEqual(@as(f32, 1.0), UnitProb.clamp(1.5).raw);
    try t.expectEqual(@as(f32, 0.0), UnitProb.clamp(std.math.nan(f32)).raw);
    try t.expectEqual(@as(f32, 0.0), UnitProb.clamp(std.math.inf(f32)).raw);
    try t.expectEqual(@as(?UnitProb, null), UnitProb.fromFinite(std.math.nan(f32)));
    try t.expectEqual(@as(?UnitProb, null), UnitProb.fromFinite(std.math.inf(f32)));
    try t.expectEqual(@as(?UnitProb, null), UnitProb.fromFinite(-std.math.inf(f32)));
    try t.expectApproxEqAbs(@as(f32, 0.5), UnitProb.fromLogit(ConfLogit.fromRaw(0.0)).raw, 1e-6);
    try t.expectEqual(@as(f32, 0.0), UnitProb.fromLogit(ConfLogit.fromRaw(std.math.nan(f32))).raw);
    try t.expectEqual(@as(?UnitProb, null), ConfLogit.fromRaw(std.math.nan(f32)).toProbFinite());
    try t.expectEqual(@as(?UnitProb, null), ConfLogit.fromRaw(std.math.inf(f32)).toProbFinite());

    // 3. DraftCount <-> VerifyRows conversions (including saturating VerifyRows{0}.drafts()).
    const d5 = DraftCount{ .n = 5 };
    const r6 = d5.verifyRows();
    try t.expectEqual(VerifyRows{ .n = 6 }, r6);
    try t.expectEqual(d5, r6.drafts());
    try t.expectEqual(DraftCount.zero, VerifyRows.plain.drafts());
    try t.expectEqual(DraftCount.zero, (VerifyRows{ .n = 0 }).drafts());
    try t.expectEqual(VerifyRows{ .n = std.math.maxInt(u32) }, DraftCount.fromUsize(std.math.maxInt(usize)).verifyRows());
    try t.expectEqual(DraftCount{ .n = std.math.maxInt(u32) - 1 }, VerifyRows.fromUsize(std.math.maxInt(usize)).drafts());

    // 4. Calibration branded APIs: probability(UnitProb), probabilityFromLogit(ConfLogit), observe(UnitProb), observeLogit(ConfLogit).
    var cal = identityCalibration();
    const z_hi = ConfLogit.fromRaw(6.9);
    const p_hi = z_hi.toProb();
    try t.expectApproxEqAbs(cal.probability(p_hi).raw, cal.probabilityFromLogit(z_hi).raw, 1e-6);
    // NaN logit must return UnitProb.zero without consulting bin 0 even after bin 0 records hits.
    cal.observe(UnitProb.zero, true);
    try t.expectEqual(UnitProb.zero, cal.probabilityFromLogit(ConfLogit.fromRaw(std.math.nan(f32))));
    // observeLogit skips NaN/±Inf cleanly without mutating seen/hit.
    const seen_before = cal.seen;
    const hit_before = cal.hit;
    cal.observeLogit(ConfLogit.fromRaw(std.math.nan(f32)), true);
    cal.observeLogit(ConfLogit.fromRaw(std.math.inf(f32)), true);
    cal.observeLogit(ConfLogit.fromRaw(-std.math.inf(f32)), false);
    try t.expectEqualSlices(f32, &seen_before, &cal.seen);
    try t.expectEqualSlices(f32, &hit_before, &cal.hit);

    // SoloPolicy.observeGroupedRound skips NaN and ±Inf logits on both calib and calib_tail
    // while still calibrating finite extreme logits (±1000.0).
    var pol = SoloPolicy.initWithPriors(.{}, 5, .{ .plain_ms = 16.0, .step_ms = 1.2, .draft_ms = 2.0, .streamed = false });
    const pol_seen_before = pol.calib.seen;
    const pol_hit_before = pol.calib.hit;
    const tail_seen_before = pol.calib_tail.seen;
    const tail_hit_before = pol.calib_tail.hit;
    pol.observeGroupedRound(&.{ std.math.inf(f32), -std.math.inf(f32), std.math.nan(f32) }, 4, 3);
    try t.expectEqualSlices(f32, &pol_seen_before, &pol.calib.seen);
    try t.expectEqualSlices(f32, &pol_hit_before, &pol.calib.hit);
    try t.expectEqualSlices(f32, &tail_seen_before, &pol.calib_tail.seen);
    try t.expectEqualSlices(f32, &tail_hit_before, &pol.calib_tail.hit);
    pol.observeGroupedRound(&.{ 1000.0, -1000.0 }, 3, 2);
    try t.expect(pol.calib.seen[11] > pol_seen_before[11]);
    try t.expect(pol.calib_tail.seen[0] > tail_seen_before[0]);

    // 5. Branded survivalDraftCount([]const UnitProb, UnitProb) -> DraftCount and chooseRows([]const UnitProb) -> Choice{VerifyRows}.
    const up = [_]UnitProb{
        UnitProb.clamp(0.80),
        UnitProb.clamp(0.50),
        UnitProb.clamp(0.40),
        UnitProb.clamp(0.20),
    };
    try t.expectEqual(DraftCount{ .n = 3 }, survivalDraftCount(&up, UnitProb.clamp(0.16)));
    try t.expectEqual(DraftCount{ .n = 2 }, survivalDraftCount(&up, UnitProb.clamp(0.20)));
    try t.expectEqual(DraftCount{ .n = 4 }, survivalDraftCount(&up, UnitProb.zero));

    const costs = cost_model.ladder();
    const choice = chooseRows(&up, &costs);
    try t.expect(choice.rows.n >= 1 and choice.rows.n <= up.len + 1);
    try t.expectEqual(choice.rows.drafts().verifyRows(), choice.rows);

    // 6. Branded pickPlannedTemplate([]const []const UnitProb) matches expectedTemplateRateProbs.
    var tpls: [2][max_rows]u16 = std.mem.zeroes([2][max_rows]u16);
    tpls[0][0] = 4;
    tpls[0][1] = 1;
    tpls[1][0] = 2;
    tpls[1][1] = 1;
    const empty_up = [_]UnitProb{};
    const perm = [_]usize{ 0, 1 };
    const picked = pickPlannedTemplate(2, &tpls, null, &perm, &.{ 1, 1 }, &.{ 5, 1 }, &.{ &up, &empty_up }, 12.0, 1.0, true);
    try t.expectEqual(@as(?usize, 0), picked);
}

test "spec cost_model planner: Wave-2 TP2 c=8 plain_gain trajectory, downward cliff_ms convergence, and TP1/streamed invariance" {
    const t = std.testing;
    const tp2_policy: cost_model.CostPolicy = .{
        .resident = .{
            .base_ms = 11.0,
            .row_ms = 1.35,
            .draft_ms = 3.0,
            .cliff_rows = 16,
            .plain_row_drift = 0.08,
            .outlier_cap_mult = 1.5,
            .moe_row_decay = 378.0 / 384.0,
            .moe_floor_frac = 0.15,
        },
        .streamed = .{
            .base_ms = 35.0,
            .row_ms = 5.0,
            .draft_ms = 5.0,
            .cliff_rows = 16,
            .plain_row_drift = 0.08,
            .outlier_cap_mult = 2.0,
        },
        .plain_row_drift = 0.02,
        .require_measured_plain = true,
        .guard_sparse_verify = true,
        .stale_plain_rounds = 16,
        .row_alpha = .{ .bounded = .{ .prior_weight = 3, .max_denom = 24 } },
    };
    const tp1_policy: cost_model.CostPolicy = .{
        .resident = .{
            .base_ms = 24.0,
            .row_ms = 2.0,
            .draft_ms = 4.5,
            .cliff_rows = 0,
            .outlier_cap_mult = 1.5,
            .moe_row_decay = 378.0 / 384.0,
            .moe_floor_frac = 0.15,
        },
        .streamed = tp2_policy.streamed,
        .plain_row_drift = 0.02,
        .require_measured_plain = true,
        .guard_sparse_verify = true,
        .stale_plain_rounds = 16,
        .row_alpha = .{ .bounded = .{ .prior_weight = 3, .max_denom = 24 } },
    };

    const hwMs = struct {
        fn eval(total: usize) f64 {
            if (total <= 4) return 16.4;
            if (total <= 8) return 16.4 + (19.5 - 16.4) * @as(f64, @floatFromInt(total - 4)) / 4.0;
            if (total <= 16) return 29.0 + (32.0 - 29.0) * @as(f64, @floatFromInt(total - 9)) / 7.0;
            return 34.0 + (41.0 - 34.0) * @as(f64, @floatFromInt(total - 17)) / 15.0;
        }
    }.eval;

    // 1. Reproduce Wave-2 c=4 -> c=8 trajectory (plain(8)=19.5ms, verify(16)=32ms, verify(24)=37.3ms, draft=3.86ms).
    {
        var gs: GroupSchedState = .{};
        gs.ensure(tp2_policy, true);
        gs.cost.observePlain(4, 16.4);

        const mins4: [4]usize = @splat(1);
        const maxs4: [4]usize = @splat(6);
        var out4: [4]usize = undefined;
        const c4_levels = [_]f32{ 0.92, 0.85, 0.78, 0.72, 0.65, 0.55 };
        for (0..80) |tick| {
            var pbuf4: [4][5]f32 = undefined;
            var probs4: [4][]const f32 = undefined;
            for (0..4) |i| {
                var d = c4_levels[(tick * 3 + i * 2) % c4_levels.len];
                for (0..5) |j| {
                    pbuf4[i][j] = d;
                    d *= 0.94;
                }
                probs4[i] = &pbuf4[i];
            }
            var alloc = gs.cost;
            alloc.plain_ms[4] = gs.cost.plainAt(4) + 2.80;
            allocateGroupWidthsPiecewise(&alloc, 4, 64, &mins4, &maxs4, &probs4, &out4);
            var tot: usize = 0;
            for (out4) |w| tot += w;
            if (tot == 4) gs.cost.observePlain(4, 16.4) else gs.cost.observeVerify(4, tot, hwMs(tot), 0.5, 2.80);
        }
        // Two c=4 wide T=19 cliff hits (46ms) spike cliff_ms while narrow T=10..16 inflated row_ms (~1.9-2.1).
        gs.cost.observeVerify(4, 19, 46.0, 0.5, 2.80);
        gs.cost.observeVerify(4, 19, 46.0, 0.5, 2.80);

        // Transition to c=8: initial plain probe at 19.5ms + 100 heterogeneous medium/high-confidence ticks.
        for (0..4) |_| gs.cost.observePlain(8, 19.5);
        const mins8: [8]usize = @splat(1);
        const maxs8: [8]usize = @splat(6);
        var out8: [8]usize = undefined;
        const c8_levels = [_]f32{ 0.92, 0.86, 0.82, 0.78, 0.74, 0.72, 0.65, 0.58 };
        var c8_pg: usize = 0;
        var c8_wide: usize = 0;
        var c8_tok: f64 = 0;
        var c8_ms: f64 = 0;
        for (0..100) |tick| {
            var pbuf8: [8][5]f32 = undefined;
            var probs8: [8][]const f32 = undefined;
            for (0..8) |i| {
                var d = c8_levels[(tick * 5 + i * 3) % c8_levels.len];
                for (0..5) |j| {
                    pbuf8[i][j] = d;
                    d *= 0.94;
                }
                probs8[i] = &pbuf8[i];
            }
            var alloc = gs.cost;
            alloc.plain_ms[8] = gs.cost.plainAt(8) + 3.86;
            allocateGroupWidthsPiecewise(&alloc, 8, 64, &mins8, &maxs8, &probs8, &out8);
            var tot: usize = 0;
            for (out8, 0..) |w, i| {
                if (w < 2) c8_pg += 1;
                tot += w;
                c8_tok += 1.0;
                var surv: f64 = 1.0;
                for (0..w -| 1) |j| {
                    surv *= pbuf8[i][j];
                    c8_tok += surv;
                }
            }
            if (tot == 8) {
                c8_ms += 19.5 + 3.86;
                gs.cost.observePlain(8, 19.5);
            } else {
                if (tot > 16) c8_wide += 1;
                const v_ms = hwMs(tot);
                c8_ms += v_ms + 3.86;
                gs.cost.observeVerify(8, tot, v_ms, 0.5, 3.86);
            }
        }
        try t.expect(c8_pg <= 80);
        try t.expect(c8_wide >= 80);
        try t.expectApproxEqAbs(hwMs(24), gs.cost.expectedMs(8, 24), 2.5);
        try t.expect(1000.0 * c8_tok / c8_ms > 460.0);
    }

    // 2. Downward cliff_ms convergence on resident piecewise vs streamed invariance.
    {
        var res = cost_model.GroupCost.forLoad(tp2_policy, true);
        res.observePlain(8, 19.5);
        res.cliff_ms = 18.0;
        res.wide_samples = 10;
        for (0..5) |_| res.observeVerify(8, 24, 37.0, 0.5, 3.86);
        try t.expect(res.cliff_ms < 5.0);

        var str = cost_model.GroupCost.forLoad(tp2_policy, false);
        str.observePlain(8, 60.0);
        str.cliff_ms = 18.0;
        str.wide_samples = 10;
        str.wide_row_ms = 5.0;
        const extra24 = str.effExtraRows(8, 24);
        str.observeVerify(8, 24, 60.0 + 5.0 * extra24, 0.5, 5.0);
        try t.expectApproxEqAbs(18.0 * (13.0 / 14.0), str.cliff_ms, 0.05);
    }

    // 3. Narrow g2->g4 slope inflation on resident piecewise never contaminates wide_row_ms.
    {
        var res = cost_model.GroupCost.forLoad(tp2_policy, true);
        res.observePlain(8, 19.5);
        for (0..12) |_| res.observeVerify(8, 14, 31.5, 0.5, 3.86);
        try t.expect(res.row_ms > 1.75);
        try t.expectApproxEqAbs(@as(f64, 1.35), res.wide_row_ms, 1e-9);
    }

    // 4. plainGainProbeInterval: 3 on resident piecewise (!stream_mode and cliff_rows > 0), 8 on TP1, 3 on streamed.
    {
        var gs_tp1: GroupSchedState = .{};
        gs_tp1.ensure(tp1_policy, true);
        try t.expectEqual(GroupSchedState.plain_gain_probe_interval, gs_tp1.plainGainProbeInterval());

        var gs_tp2: GroupSchedState = .{};
        gs_tp2.ensure(tp2_policy, true);
        try t.expectEqual(@as(u32, 3), gs_tp2.plainGainProbeInterval());

        var gs_str: GroupSchedState = .{};
        gs_str.ensure(tp2_policy, false);
        try t.expectEqual(GroupSchedState.streamed_plain_gain_probe_interval, gs_str.plainGainProbeInterval());
    }
}
