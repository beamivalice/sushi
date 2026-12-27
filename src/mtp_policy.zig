const std = @import("std");
const shared_cell = @import("shared_cell.zig");
const chip_mod = @import("chip.zig");
const depth_bounds = @import("mtp_depth_bounds.zig");
const generate_mod = @import("generate.zig");
const spec_cost_gate = @import("spec_cost_gate.zig");
const spec_kind = @import("spec_kind.zig");
const spec_types = @import("spec_types.zig");
const group_cost = @import("mtp_group_cost.zig");
const group_planner = @import("mtp_group_planner.zig");
const io_util = @import("io_util.zig");
const log = @import("log.zig");
const mtp_lookup = @import("mtp_lookup.zig");
const mtp_mod = @import("mtp.zig");
const nax_gate = @import("nax_gate.zig");
const round_cost = @import("round_cost.zig");
const sampler = @import("sampler.zig");
const arch_state = @import("arch/handle.zig");
const arch_config = @import("arch/config.zig");
const arch_kernels = @import("arch/config.zig");
const model_mod = @import("model.zig");
const Generator = generate_mod.Generator;
const MtpHeadRef = generate_mod.MtpHeadRef;
const MtpWidthTrial = round_cost.TrialSchedule;
const MtpCostSurface = spec_kind.MtpCostSurface;
const MtpEvCosts = spec_types.MtpEvCosts;
const MTP_EV_DEFAULT_COSTS = spec_types.MTP_EV_DEFAULT_COSTS;
const MtpRoundPlan = spec_types.MtpRoundPlan;
const MtpTrace = spec_types.MtpTrace;
const MtpRegime = spec_types.MtpRegime;
const MtpAdaptiveVote = spec_types.MtpAdaptiveVote;
const MtpAdaptiveArm = spec_types.MtpAdaptiveArm;
const MtpAdaptiveAction = spec_types.MtpAdaptiveAction;
const MtpAdaptive = spec_types.MtpAdaptive;
const MTP_DEPTH_WINDOW = spec_types.MTP_DEPTH_WINDOW;
const MTP_EV_PRIOR = spec_types.MTP_EV_PRIOR;
const MTP_ADAPTIVE_CONFIRM = spec_types.MTP_ADAPTIVE_CONFIRM;
const mtpAdaptiveEnabled = spec_types.mtpAdaptiveEnabled;
const mtpPinnedDepth = spec_types.mtpPinnedDepth;
const mtpRoundOff0 = spec_types.mtpRoundOff0;
const readEnvBool = spec_types.readEnvBool;
const testing = std.testing;

/// Model-level twin of `mtpAdaptiveArchEligible`: only the in-checkpoint heads were
/// calibrated. `model_has_mtp` alone let every sidecar pack fold a cell nothing reads.
pub fn mtpAdaptiveModelEligible(model_has_mtp: bool, checkpoint_head: bool) bool {
    return model_has_mtp and checkpoint_head;
}

pub fn mtpAdaptiveModelOk(self: *const Generator) bool {
    return mtpAdaptiveModelEligible(self.model_has_mtp, arch_state.headCache(&self.xfm.arch_state) != null or arch_config.fact(&self.xfm.config, "mtp_adaptive_calibrated"));
}

/// Will anyone read a serial cell for this model? Gated on the model, not the request: a
/// per-request `enable_mtp:false` on a calibrated checkpoint is the cleanest serial sample.
pub fn serialCellWanted(self: *const Generator) bool {
    if (!mtpAdaptiveSerialEnabled() or !mtpCostTableEnabled()) return false;
    if (!mtpAdaptiveModelOk(self)) return false;
    // Not whether the head is loaded: the weights load with the trunk even under `--no-mtp`.
    if (!self.model_has_mtp) return false;
    return mtpAdaptiveKvEligible(self.mtpKvLen(), mtpAdaptiveMinKvFor(&self.xfm.config));
}

/// Inter-tick wall clock for the table's serial cell (twin of `mtpRegimeWallMs`). Null on the first read of a block,
/// and across other work of the scheduler's loop (a prefill chunk).
pub fn mtpSerialWallMs(self: *Generator) ?f32 {
    const ns = self.mtp_serial_clock.lap(self.timer.read(), self.work_epoch) orelse return null;
    return @as(f32, @floatFromInt(ns)) / @as(f32, std.time.ns_per_ms);
}

/// End a round that stays out of the cost table. The regime clock runs from
/// the last observed round, so an unobserved round must end the interval too.
pub fn mtpRoundUntimed(self: *Generator) void {
    // Across an epoch move the clock stops: the next round times itself.
    const now = self.timer.read();
    if (self.mtp_regime_clock.read(now, self.work_epoch) != null) self.mtp_regime_clock.start(now, self.work_epoch) else self.mtp_regime_clock.stop();
    self.mtp_serial_clock.stop();
    self.mtp_serial_warm = 0;
}

/// Fold one plain serial decode token into the model's serial cell. The first
/// `MTP_ADAPTIVE_PROBE_WARM` ticks of a block are transitions; contention restarts the clock.
pub fn observeSerialTick(self: *Generator) void {
    if (!serialCellWanted(self)) {
        self.mtp_serial_clock.stop();
        self.mtp_serial_warm = 0;
        return;
    }
    if (!self.spec_cost_solo) {
        self.mtp_serial_clock.stop();
        self.mtp_serial_warm = 0;
        return;
    }
    const ms = mtpSerialWallMs(self) orelse return;
    const warm = self.mtp_serial_warm < MTP_ADAPTIVE_PROBE_WARM;
    if (warm) self.mtp_serial_warm += 1;
    _ = self.xfm.spec.round_cost.observeSerial(self.mtpKvLen(), ms, true, warm);
}

/// Pure depth-policy step. `rate` is the windowed per-draft acceptance
/// probability. Returns the new depth; 0 means "disable speculation".
pub fn mtpNextDepth(current: u32, configured: u32, rate: f32) u32 {
    if (current > 1 and rate < MTP_DEMOTE_BELOW) return current - 1;
    if (current <= 1 and rate < MTP_DISABLE_BELOW) return 0;
    if (current < configured and rate > MTP_PROMOTE_ABOVE) return current + 1;
    return current;
}

/// Confidence-gated depth decision. Demoting is cheap (still
/// speculating) so it reacts on a small sample; DISABLING is sticky and
/// PROMOTING raises verify cost, so both require more evidence. A
/// 16-round window at a true 73% per-draft rate essentially never dips
/// below the 0.50 disable floor; a 5-round window does (observed live:
/// an early-story cold streak disabled a request that would have run
/// 1.11x at depth 1).
pub fn mtpDepthDecision(current: u32, configured: u32, rate: f32, window_rounds: u32, promote_blocked: bool) u32 {
    const next_depth = mtpNextDepth(current, configured, rate);
    if (next_depth == 0 and window_rounds < MTP_DEPTH_WINDOW) return current;
    if (next_depth > current and (window_rounds < 8 or promote_blocked)) return current;
    return next_depth;
}

/// Windowed adaptive-depth update, called once per nextMtp round with
/// that round's (drafted, accepted) counts.
pub fn updateMtpDepth(self: *Generator, drafted: u32, accepted: u32) void {
    const idx = self.mtp_window.idx % MTP_DEPTH_WINDOW;
    self.mtp_window.drafted[idx] = @intCast(drafted);
    self.mtp_window.accepted[idx] = @intCast(accepted);
    self.mtp_window.idx += 1;
    if (self.mtp_window.promote_cooldown > 0) self.mtp_window.promote_cooldown -= 1;
    if (self.mtp_window.rounds_since_switch < MTP_DEPTH_SWITCH_WARMUP) {
        self.mtp_window.rounds_since_switch += 1;
        return;
    }
    const n = @min(self.mtp_window.idx, MTP_DEPTH_WINDOW);
    var drafted_sum: u32 = 0;
    var accepted_sum: u32 = 0;
    var i: u32 = 0;
    while (i < n) : (i += 1) {
        drafted_sum += self.mtp_window.drafted[i];
        accepted_sum += self.mtp_window.accepted[i];
    }
    if (drafted_sum == 0) return;
    const rate = @as(f32, @floatFromInt(accepted_sum)) / @as(f32, @floatFromInt(drafted_sum));
    const decided = mtpDepthDecision(self.mtp_depth_current, self.mtp_depth, rate, n, self.mtp_window.promote_cooldown > 0);
    const next_depth = if (decided == 0) 0 else depth_bounds.clampWidth(decided, depth_bounds.floorFor(depth_bounds.shared().active, self.mtp_depth), self.mtp_depth);
    if (next_depth == self.mtp_depth_current) return;
    if (next_depth == 0) {
        log.info(
            "  mtp=disabled (windowed per-draft rate {d:.2} < {d:.2} at depth 1)\n",
            .{ rate, MTP_DISABLE_BELOW },
        );
        self.spec_disabled_runtime = true;
        self.spec_disable_reason = .acceptance;
        return;
    }
    log.debug("  [mtp-depth] {d} -> {d} (windowed per-draft rate {d:.2})\n", .{ self.mtp_depth_current, next_depth, rate });
    if (next_depth < self.mtp_depth_current) self.mtp_window.promote_cooldown = MTP_PROMOTE_COOLDOWN;
    self.mtp_depth_current = next_depth;
    self.mtp_window.rounds_since_switch = 0;
    // Reset both windows so the new depth is judged on its own rounds.
    self.mtp_window.idx = 0;
    self.mtp_price.reset();
}

/// One-shot guard for the per-silicon cap log (the row is a property of
/// the machine, so it is worth saying once per process, not per request).
pub var mtp_depth_cap_logged: bool = false;

/// Minimum kv separation before two anchors can identify B. Below it the
/// difference is dominated by round-to-round noise, not by the KV read.
/// Round-end bookkeeping shared by the full- and partial-accept paths:
/// the kv term, the regime gate and the round-cost table all read ONE
/// inter-round wall clock (tok/s is measured between round ends, so
/// per-round work outside the round stopwatch belongs to the width).
pub fn mtpRoundEndObserve(self: *Generator, m: u32, tokens: u32, two_chunk: bool, m_lo: u32, width_trial: bool, round_ms: f32) void {
    if (group_planner.enabled() and self.mtp_planner_width != null) return;
    const epoch_moved = self.epoch_moved;
    self.epoch_moved = false;
    // An interval spanning a speculative round is neither arm's number.
    self.mtp_serial_clock.stop();
    self.mtp_serial_warm = 0;
    const post_warmup = self.mtp_ev_rounds >= MTP_EV_WARMUP_ROUNDS;
    // The table wants rounds the EV controller PLANNED: the round that
    // ends warmup was still the legacy controller's (a w2 sample there
    // anchored the table at 2 on the M4 base 9B).
    const ev_planned = self.mtp_ev_rounds > MTP_EV_WARMUP_ROUNDS;
    const wall = if (post_warmup) mtpRegimeWallMs(self, round_ms) else round_ms;
    self.mtp_round_log.add(m, wall);
    const tok: f32 = @floatFromInt(tokens);
    if (post_warmup and self.spec_cost_solo and !width_trial and !epoch_moved) mtpRegimeObserve(&self.mtp_regime, two_chunk, m_lo, wall, tok);
    // A trial round was a single-chunk shape at another depth: not a
    // regime sample, but the shape its successor transitions from.
    if (width_trial) self.mtp_regime.last_two = false;
    // The table is the cost of the SINGLE-CHUNK shape at each width — the
    // quantity the m_lo loop compares. A two-chunk round chose its width
    // by its own confidence gate (tokens biased high) and paid a sync
    // (ms biased high); observed as width m_hi it read single-chunk 6
    // as better than the 5 -> 6 two-chunk it was measured FROM (M4 Max
    // 27B @16k, -4.5%). The shape question stays the regime gate's.
    const shape_changed = self.spec_round_prev_two_chunk != two_chunk or self.spec_round_prev_two_chunk2 != two_chunk;
    self.spec_round_prev_two_chunk2 = self.spec_round_prev_two_chunk;
    self.spec_round_prev_two_chunk = two_chunk;
    // The realized price of speculation for this request (every non-trial round, extension
    // included). Gated with its one consumer, `mtpAdaptiveVoteFor`.
    if (post_warmup and self.spec_cost_solo and !epoch_moved and mtpAdaptiveModelOk(self)) self.mtp_price.observe(wall, tok, width_trial);
    specObserveRound(self, m, wall, tok, ev_planned and !two_chunk, shape_changed);
}

/// Feed the model's round-cost table (`Trunk.spec.round_cost`, shared
/// by every request and both block decoders). Width = drafts this round
/// (0 = serial). The previous width is tracked on EVERY round so the
/// first observed one is not a transition by accident; a rejected
/// sample that is not an expected drop (contended, transition) logs its
/// numbers — a silent reject is the probe's anti-pattern.
pub fn specObserveRound(self: *Generator, width: u32, wall_ms: f32, tokens: f32, observe: bool, shape_changed: bool) void {
    self.observeSpecRound(width, wall_ms, tokens, observe, shape_changed);
}

/// Write the model's round-cost table to disk when this request folded
/// new samples (request end; inference thread, so no lock).
pub fn persistRoundCost(self: *Generator) void {
    const t = &self.xfm.spec.round_cost;
    const folded = round_cost.totalFolded(t);
    if (folded == t.stored_at) return;
    round_cost.storeCached(self.timer.io, self.xfm.spec.round_cost_key.slice(), t, arch_kernels.diagArmed());
    t.stored_at = folded;
}

pub const SharedState = struct {
    /// Round-cost table kill switch — SUSHI_MTP_COST_TABLE=0 keeps the
    /// table OBSERVING (its `[spec-stats]` fields stay comparable across an
    /// A/B) but the plan reads only the fitted prior and no width trial runs.
    mtp_cost_table_cache: ?bool = null,
    mtp_trace_cache: ?bool = null,
    /// Whole-mechanism kill switch (`SUSHI_MTP_ADAPTIVE_SERIAL=0`): no vote, no probe, no
    /// serial fold. Independent of `SUSHI_MTP_ADAPTIVE` (the depth controller's lever).
    mtp_adaptive_serial_cache: ?bool = null,
    /// The served warm's rounds take these plans in turn, each extending, so every two-chunk shape the planner can pick
    /// runs once whatever the costs it measures; empty for a request.
    warm_plans: []const MtpRoundPlan = &.{},
    /// Rounds that took a warm plan, for a test.
    warm_plan_at: usize = 0,
};
pub const state_cell = shared_cell.SharedOwned(.scheduler, SharedState, "mtp_policy_state", .{});
pub inline fn shared() *SharedState {
    return state_cell.get();
}

pub fn mtpCostTableEnabledFromEnv(raw: ?[]const u8) bool {
    const value = raw orelse return true;
    return value.len == 0 or value[0] != '0';
}

pub fn mtpCostTableEnabled() bool {
    const s = shared();
    if (s.mtp_cost_table_cache) |v| return v;
    const raw: ?[]const u8 = if (std.c.getenv("SUSHI_MTP_COST_TABLE")) |p| std.mem.span(p) else null;
    const on = mtpCostTableEnabledFromEnv(raw);
    s.mtp_cost_table_cache = on;
    return on;
}

/// Marginal round cost of draft position k (1-based), kv-blind. This is
/// the fitted SHAPE; `mtpEvMarginalCostAt` applies the kv term.
pub fn mtpEvMarginalCost(costs: MtpEvCosts, k: u32) f32 {
    const verify_cost = if (costs.nax_from != 0 and k >= costs.nax_from)
        costs.per_pos_nax
    else if (k <= costs.flat_max)
        costs.per_pos_lo
    else
        costs.per_pos_hi;
    return costs.draft + verify_cost;
}

/// Resolve the configured depth cap (`--mtp-max-depth`). 0 = auto (flag not passed):
/// MTP_ADAPTIVE_DEFAULT_CAP under the EV controller and DEFAULT_DEPTH in fixed mode.
/// Explicit values always win.
pub fn mtpDepthCapForSurface(configured: u32, adaptive: bool, surface: MtpCostSurface) u32 {
    const chip = chip_mod.chipBrand();
    const cap = mtpDepthCapResolved(configured, adaptive, surface, chip);
    // Name the row ONCE when a per-silicon measurement is what fenced the
    // depth. Without it `[spec-stats] depth=4` on an M1 Pro reads the same
    // as the EV controller having chosen 4, or as `--mtp-max-depth 4` — and
    // the fence is exactly what someone debugging MTP there needs to see.
    if (configured == 0 and adaptive and !mtp_depth_cap_logged) {
        const row = mtp_mod.adaptiveDepthCapForMachine(chip, MTP_ADAPTIVE_DEFAULT_CAP);
        if (cap == row.cap and row.cap < MTP_ADAPTIVE_DEFAULT_CAP) {
            mtp_depth_cap_logged = true;
            log.info("[mtp] adaptive depth cap {d} ({s} row, default {d})\n", .{
                row.cap,
                row.label,
                MTP_ADAPTIVE_DEFAULT_CAP,
            });
        }
    }
    return depth_bounds.liftCap(cap, depth_bounds.shared().active, mtp_mod.MAX_DEPTH);
}

/// The cap with no per-silicon row applied: explicit wins, else the
/// adaptive default (fixed mode keeps DEFAULT_DEPTH), never below `--mtp-min-depth`.
pub fn mtpDepthCapFree(configured: u32) u32 {
    if (configured != 0) return @min(mtp_mod.MAX_DEPTH, @max(1, configured));
    const free = if (mtpAdaptiveEnabled()) MTP_ADAPTIVE_DEFAULT_CAP else mtp_mod.DEFAULT_DEPTH;
    return depth_bounds.liftCap(free, depth_bounds.shared().active, mtp_mod.MAX_DEPTH);
}

/// Resolve depth cap against `surface`: an explicit flag always wins, fixed mode keeps `DEFAULT_DEPTH`,
/// calibrated surfaces bypass the cold-start chip cap, and uncalibrated surfaces apply the per-silicon row.
pub fn mtpDepthCapResolved(
    configured: u32,
    adaptive: bool,
    surface: MtpCostSurface,
    chip: []const u8,
) u32 {
    if (configured != 0) return @min(mtp_mod.MAX_DEPTH, @max(1, configured));
    if (!adaptive) return mtp_mod.DEFAULT_DEPTH;
    return if (surface.calibrated)
        MTP_ADAPTIVE_DEFAULT_CAP
    else
        mtp_mod.adaptiveDepthCapForMachine(chip, MTP_ADAPTIVE_DEFAULT_CAP).cap;
}

pub fn resolveMtpDepthCapForSurface(configured: u32, surface: MtpCostSurface) u32 {
    return mtpDepthCapForSurface(configured, mtpAdaptiveEnabled(), surface);
}

pub const resolveMtpDepthCapForProfile = resolveMtpDepthCapForSurface;

comptime {
    if (@hasDecl(@This(), "mtpDepthCapForProfile")) @compileError("dead test-only mtpDepthCapForProfile alias must stay removed");
    if (@hasDecl(@This(), "mtpDepthCapForProfileChip")) @compileError("dead test-only mtpDepthCapForProfileChip alias must stay removed");
}

/// Expected committed tokens for an m-deep round: the always-committed t1
/// plus the acceptance chain sum (draft k lands iff drafts 0..k all land).
pub fn mtpEvExpectedTokens(a: []const f32, m: u32) f32 {
    var chain: f32 = 1.0;
    var tok: f32 = 1.0;
    var k: u32 = 0;
    while (k < m and k < a.len) : (k += 1) {
        chain *= a[k];
        tok += chain;
    }
    return tok;
}

pub fn mtpEvMarginalCostAt(costs: MtpEvCosts, k: u32, kv_len: u32) f32 {
    _ = kv_len;
    return mtpEvMarginalCost(costs, k);
}

/// Round cost in verify-base units (piecewise per-position marginals).
pub fn mtpEvRoundCost(costs: MtpEvCosts, m: u32, with_sync: bool) f32 {
    return mtpEvRoundCostAt(costs, m, with_sync, 0);
}

pub fn mtpEvRoundCostAt(costs: MtpEvCosts, m: u32, with_sync: bool, kv_len: u32) f32 {
    var c: f32 = 1.0 + (if (with_sync) costs.sync else 0.0);
    var k: u32 = 1;
    while (k <= m) : (k += 1) c += mtpEvMarginalCostAt(costs, k, kv_len);
    return c;
}

/// Pure EV plan: pick (m_lo, m_hi, tau) maximizing expected tok/round-cost.
/// `m_lo_max` damps the base-depth climb (hysteresis — the caller passes
/// last round's m_lo + 1); demotions are never damped.
///  1. m_lo = argmax over single-chunk depths of E(m)/T(m).
///  2. m_hi = deepest position whose marginal chain still pays under FULL
///     confidence in chunk A (the best case the gate can certify).
///  3. tau: extend when the confidence-implied chain beats the stop rate
///     on the margin — c*S/dt > r  =>  tau = r*dt/S.
/// There is deliberately NO separate "is the sync worth it" gate: tau
/// already keeps low-confidence rounds single-chunk, the horizon check
/// collapses m_hi on cold EMAs (killing the sync entirely), and a
/// prior-weighted expected-gain gate measurably starves exploration —
/// deep indices are only observed when extension fires, so a gate fed by
/// their priors blocks the first trial forever (live: ext_rounds=0 on
/// pure echo).
pub fn mtpEvPlanFor(a: []const f32, cap_in: u32, costs: MtpEvCosts, m_lo_max: u32) MtpRoundPlan {
    return mtpEvPlanForAt(a, cap_in, costs, m_lo_max, 0);
}

pub fn mtpEvPlanForAt(a: []const f32, cap_in: u32, costs: MtpEvCosts, m_lo_max: u32, kv_len: u32) MtpRoundPlan {
    return mtpEvPlanSrc(a, cap_in, MtpCostSource.init(costs, kv_len, null), m_lo_max);
}

pub fn mtpEvPlanSrc(a: []const f32, cap_in: u32, src: MtpCostSource, m_lo_max: u32) MtpRoundPlan {
    const cap: u32 = @intCast(@min(@as(usize, @max(1, cap_in)), a.len));
    const lo_cap: u32 = @min(cap, @max(1, m_lo_max));
    var m_lo: u32 = 1;
    var best_r: f32 = 0.0;
    // With measured costs the standing base (m_lo_max - 1, what the
    // caller planned last round) keeps its place unless a challenger
    // beats it by the switch margin: cells are EMAs of a few samples
    // and a 5% reversal between neighbours is noise, while every
    // change of base is a transition round the table will not count
    // and the model pays for.
    const standing: u32 = if (src.fromTable()) @min(lo_cap, m_lo_max -| 1) else 0;
    var standing_r: f32 = 0.0;
    var m: u32 = 1;
    while (m <= lo_cap) : (m += 1) {
        const tok = src.measuredTokens(m) orelse mtpEvExpectedTokens(a, m);
        const r = tok / src.roundCost(m, false);
        if (m == standing) standing_r = r;
        if (r > best_r) {
            best_r = r;
            m_lo = m;
        }
    }
    if (standing >= 1 and m_lo != standing and best_r <= standing_r * (1.0 + round_cost.SWITCH_MARGIN)) {
        m_lo = standing;
        best_r = standing_r;
    }
    if (m_lo >= cap) return .{ .m_lo = m_lo, .m_hi = m_lo, .tau_ln = 0.0 };
    var m_hi: u32 = m_lo;
    var cond: f32 = 1.0;
    var s_sum: f32 = 0.0; // expected extension tokens, conditional on chunk A
    var t_sum: f32 = 0.0; // extension marginal cost (piecewise)
    while (m_hi < cap) {
        cond *= a[m_hi];
        const mc = src.marginal(m_hi + 1);
        if (cond <= best_r * mc) break;
        s_sum += cond;
        t_sum += mc;
        m_hi += 1;
    }
    if (m_hi == m_lo) {
        // Exploration valve for the horizon itself (2026-07-22): the
        // index one past m_lo is observable ONLY when extension fires —
        // at m_lo-deep rounds a[m_lo] never updates — so an EMA dragged
        // cold under an earlier workload (or an easier tau regime)
        // would otherwise close the horizon FOREVER: m stays at m_lo,
        // a[m_lo] never re-proves itself, and pure echo runs at
        // ext_rounds=0 (the exact class the TAU_MAX valve exists for,
        // resurfaced by refit #3's honest marginals). Whenever the base
        // itself pays, keep ONE extension position reachable at the
        // clamped tau; the dry-spell gate bounds the consideration tax
        // on workloads where confidence never clears it.
        if (best_r <= MTP_EV_EXPLORE_MIN_R) return .{ .m_lo = m_lo, .m_hi = m_lo, .tau_ln = 0.0 };
        const mc = src.marginal(m_lo + 1);
        // A MEASURED marginal the position cannot repay even at full
        // confidence (1 <= best_r * mc) closes the valve: the valve
        // exists to observe a[m_lo], and with the table that is the
        // width trial's job. The fitted prior keeps the valve exactly
        // as Phase 1 measured it.
        if (src.fromTable() and best_r * mc >= 1.0) return .{ .m_lo = m_lo, .m_hi = m_lo, .tau_ln = 0.0 };
        const s = @max(a[m_lo], 1e-6);
        const tau_x = std.math.clamp(best_r * mc / s, MTP_EV_TAU_MIN, MTP_EV_TAU_MAX);
        return .{ .m_lo = m_lo, .m_hi = m_lo + 1, .tau_ln = @log(tau_x) };
    }
    // The TAU_MAX clamp doubles as the exploration valve: on razor-thin
    // horizons the honest tau approaches 1 ("never extend"), and 0.95
    // lets near-perfect-confidence rounds through so the deep EMAs can
    // observe reality at all.
    const tau = std.math.clamp(best_r * t_sum / s_sum, MTP_EV_TAU_MIN, MTP_EV_TAU_MAX);
    return .{ .m_lo = m_lo, .m_hi = m_hi, .tau_ln = @log(tau) };
}

/// Update the conditional acceptance EMAs from one realized round.
/// Acceptance is prefix-structured: indices < accepted saw a success, the
/// index AT `accepted` saw the reject (when one happened), and deeper
/// indices were never conditionally reached — no observation.
pub fn mtpEvObserve(a: []f32, drafted: u32, accepted: u32, beta: f32) void {
    var i: usize = 0;
    while (i < accepted and i < a.len) : (i += 1) a[i] += beta * (1.0 - a[i]);
    if (accepted < drafted and accepted < a.len) a[accepted] += beta * (0.0 - a[accepted]);
}

/// Chain log-confidence of a drafted chunk: sum of per-draft log p_head,
/// clamped to <= 0 per term (a log-prob is never positive; bf16 noise
/// can be). NaN poisons to -inf so a broken confidence can never extend.
pub fn mtpChainLogConf(confs: []const f32) f32 {
    var sum: f32 = 0.0;
    for (confs) |c| {
        if (std.math.isNan(c)) return -std.math.inf(f32);
        sum += @min(0.0, c);
    }
    return sum;
}

pub fn mtpTraceOn() bool {
    return mtpTraceEnabled();
}

pub fn mtpTraceSub(self: *Generator, sub: MtpTrace.Sub, dur_ns: u64) void {
    if (!mtpTraceEnabled()) return;
    self.mtp_trace.addSub(sub, dur_ns);
}

pub fn mtpTraceEnabled() bool {
    const s = shared();
    if (s.mtp_trace_cache) |v| return v;
    const on = readEnvBool("SUSHI_MTP_TRACE");
    s.mtp_trace_cache = on;
    return on;
}

/// Cost-aware dry-explore threshold (consecutive dry considered rounds
/// tolerated before a cooldown), derived from the LIVE-measured sync
/// fraction `sync_ms / round_ms`. Bounded to
/// [MTP_EXT_DRY_MIN, MTP_EXT_DRY_ROUNDS] so a fresh trial always fits
/// inside an echo stretch. Unmeasured (either EMA still 0) keeps the fixed
/// budget — no behavior change until the live cost is observed.
pub fn mtpExtDryThresholdFor(sync_ms: f32, round_ms: f32) u32 {
    if (sync_ms <= 0.0 or round_ms <= 0.0) return MTP_EXT_DRY_ROUNDS;
    const frac = sync_ms / round_ms; // measured exploration cost fraction
    if (frac <= 0.0) return MTP_EXT_DRY_ROUNDS;
    const max_f: f32 = @floatFromInt(MTP_EXT_DRY_ROUNDS);
    // Tolerate ~SYNC_BUDGET round-times of accumulated sync per dry burst:
    // a costlier sync (larger frac) yields fewer tolerated dry rounds.
    const raw = @min(MTP_EXT_SYNC_BUDGET / frac, max_f);
    const rounded: u32 = @intFromFloat(@round(@max(0.0, raw)));
    return @min(MTP_EXT_DRY_ROUNDS, @max(MTP_EXT_DRY_MIN, rounded));
}

/// Pure dry-spell policy step, called once per post-warmup EV round
/// whose plan considers extension. Returns whether the two-chunk shape
/// is allowed this round; mutates the streak/cooldown state. The caller
/// bumps `streak` on a considered-but-not-extended round and zeroes it
/// when extension fires. `threshold` is the cost-aware dry limit
/// (mtpExtDryThresholdFor) — the live-cost lever that shortens dry
/// exploration bursts when the measured sync is expensive.
pub fn mtpExtDryAllows(dry_streak: *u32, cooldown: *u32, threshold: u32) bool {
    if (cooldown.* > 0) {
        cooldown.* -= 1;
        return false;
    }
    if (dry_streak.* >= threshold) {
        cooldown.* = MTP_EXT_DRY_COOLDOWN - 1;
        dry_streak.* = 0;
        return false;
    }
    return true;
}

/// Fold a nanosecond wall-time sample into a millisecond EMA. Seeds on the
/// first sample (prev <= 0). Pure — the live-cost measurement plumbing is
/// just Stopwatch reads feeding this.
pub fn mtpEmaMs(prev_ms: f32, sample_ns: u64) f32 {
    const sample_ms = @as(f32, @floatFromInt(sample_ns)) / 1.0e6;
    if (prev_ms <= 0.0) return sample_ms;
    return prev_ms + MTP_EV_COST_BETA * (sample_ms - prev_ms);
}

/// The running mean over a shape's first 1/beta samples, the cost EMA after, so no single
/// round (an all-rejected one emits 1 token) outweighs the rest.
pub fn regimeFold(prev: f32, sample: f32, n: u32) f32 {
    const w = @max(MTP_EV_COST_BETA, 1.0 / @as(f32, @floatFromInt(n)));
    return prev + w * (sample - prev);
}

/// Wall time since the previous round ended (the first round reads its
/// own stopwatch), so inter-round work is charged to the shape. An interval the scheduler's loop ran other work in
/// (a prefill chunk) is no sample: that round times itself, and is dropped as a transition (`enterEpoch`).
pub fn mtpRegimeWallMs(self: *Generator, round_ms: f32) f32 {
    return self.regimeWallMs(round_ms);
}

/// Both shapes are compared at the SAME base depth: a shape observed at
/// a new m_lo reseeds (the warmup climb's depth-1..3 rounds read 19
/// ms/tok against 11 for a two-chunk round at m_lo 4 — not a comparison).
pub fn mtpRegimeObserve(r: *MtpRegime, two_chunk: bool, m_lo: u32, round_ms: f32, tokens: f32) void {
    if (round_ms <= 0.0 or tokens <= 0.0) return;
    // The first observed round has no predecessor to transition from
    // (dropping it cost one extra pre-verdict extension round, the whole
    // of the M1 Pro 27B's -2.6% on v5.2).
    const transition = r.last_two != null and r.last_two.? != two_chunk;
    r.last_two = two_chunk;
    if (transition) return;
    if (two_chunk) {
        if (r.two_m != m_lo) {
            r.two_n = 0;
            r.two_m = m_lo;
        }
        r.two_n += 1;
        r.two_ms = regimeFold(r.two_ms, round_ms, r.two_n);
        r.two_tok = regimeFold(r.two_tok, tokens, r.two_n);
    } else {
        if (r.one_m != m_lo) {
            r.one_n = 0;
            r.one_m = m_lo;
        }
        r.one_n += 1;
        r.one_ms = regimeFold(r.one_ms, round_ms, r.one_n);
        r.one_tok = regimeFold(r.one_tok, tokens, r.one_n);
    }
}

pub fn mtpRegimeMeasured(n: u32) bool {
    return n >= MTP_REGIME_MIN_SAMPLES;
}

/// Null until BOTH shapes have been measured at the same base depth.
pub fn mtpRegimeTwoChunkWorse(r: MtpRegime) ?bool {
    return mtpRegimeVerdict(r, null);
}

/// Verdict with HYSTERESIS: a standing "worse" only flips to "better"
/// once two-chunk is at or below single, not merely inside the margin.
/// The majority shape's first observed round after a trial block is
/// still elevated (M1 Pro 9B: single 23.8 steady, 24.6-24.9 after a
/// block), which pulled the ratio inside the margin and flipped the
/// verdict 5-7 times per boot on v5.2, each flip a run of two-chunk
/// rounds on a box where that shape loses 10%.
pub fn mtpRegimeVerdict(r: MtpRegime, prev: ?bool) ?bool {
    if (!mtpRegimeMeasured(r.two_n) or !mtpRegimeMeasured(r.one_n) or r.two_m != r.one_m) return null;
    if (!(r.one_tok > 0)) return null;
    const m: f64 = if (prev == true) 0.0 else MTP_REGIME_MARGIN;
    return spec_cost_gate.Profitability.msPerTokLoses(r.two_ms, r.two_tok, @as(f64, r.one_ms) / @as(f64, r.one_tok), m);
}

/// Rounds between trials of the worse shape, from the measured gap.
pub fn mtpRegimeExplorePeriod(r: MtpRegime) u32 {
    if (!(r.two_tok > 0.0) or !(r.one_tok > 0.0) or !std.math.isFinite(r.two_tok) or !std.math.isFinite(r.one_tok)) {
        return MTP_REGIME_EXPLORE_PERIOD;
    }
    if (!(r.two_ms > 0.0) or !(r.one_ms > 0.0) or !std.math.isFinite(r.two_ms) or !std.math.isFinite(r.one_ms)) {
        return MTP_REGIME_EXPLORE_PERIOD;
    }
    const two = r.two_ms / r.two_tok;
    const one = r.one_ms / r.one_tok;
    if (!(two > 0.0) or !(one > 0.0) or !std.math.isFinite(two) or !std.math.isFinite(one)) {
        return MTP_REGIME_EXPLORE_PERIOD;
    }
    const gap = @abs(two - one) / @min(two, one);
    const block: f32 = @floatFromInt(MTP_REGIME_EXPLORE_BLOCK);
    const raw = @ceil(block * gap / MTP_REGIME_EXPLORE_DRAG);
    if (std.math.isNan(raw)) return MTP_REGIME_EXPLORE_PERIOD;
    if (!std.math.isFinite(raw)) return MTP_REGIME_EXPLORE_PERIOD_MAX;
    const min_f: f32 = @floatFromInt(MTP_REGIME_EXPLORE_PERIOD);
    const max_f: f32 = @floatFromInt(MTP_REGIME_EXPLORE_PERIOD_MAX);
    return @intFromFloat(std.math.clamp(raw, min_f, max_f));
}

/// Which shape this round runs: null = as the plan wrote it (two-chunk),
/// false = single-chunk. The plan's own default is two-chunk, so that
/// side measures itself; an unmeasured SINGLE is tried at once (v2
/// compared one_m to a two_m only a two-chunk round can set, and pinned
/// single forever). Once both are measured the worse shape runs as a
/// trial BLOCK every period so its EMA keeps tracking the workload; a
/// single-chunk trial is what gets it measured at all when the horizon
/// opens on every round (pure echo never plans one by itself).
pub fn mtpRegimeForce(r: *MtpRegime, round_idx: u32) ?bool {
    if (r.last_idx == round_idx) return r.last_force;
    const force = mtpRegimeForceAt(r, round_idx);
    r.last_idx = round_idx;
    r.last_force = force;
    return force;
}

pub fn mtpRegimeForceAt(r: *MtpRegime, round_idx: u32) ?bool {
    if (!mtpRegimeMeasured(r.two_n)) return null;
    if (!mtpRegimeMeasured(r.one_n) or r.one_m != r.two_m) return false;
    const worse = mtpRegimeVerdict(r.*, r.sched_verdict) orelse return null;
    if (r.sched_verdict != worse) {
        if (r.sched_verdict == null) r.verdict_round = round_idx;
        r.sched_verdict = worse;
        r.trial_end = 0;
        r.next_trial = round_idx + mtpRegimeExplorePeriod(r.*);
    }
    const minority: ?bool = if (worse) null else false;
    const majority: ?bool = if (worse) false else null;
    if (round_idx < r.trial_end) return minority;
    if (round_idx >= r.next_trial) {
        r.trials += 1;
        r.trial_end = round_idx + MTP_REGIME_EXPLORE_BLOCK;
        r.next_trial = r.trial_end + mtpRegimeExplorePeriod(r.*);
        return minority;
    }
    return majority;
}

/// A plan held inside the depth range: the EV argmax may sit outside it.
pub fn mtpPlanInBounds(plan: MtpRoundPlan, lo: u32, hi: u32) MtpRoundPlan {
    var p = plan;
    p.m_lo = depth_bounds.clampWidth(p.m_lo, lo, hi);
    p.m_hi = depth_bounds.clampWidth(p.m_hi, p.m_lo, hi);
    if (p.m_hi == p.m_lo and plan.m_hi != plan.m_lo) p.tau_ln = 0.0;
    return p;
}

/// Drafts per round whose verify rows stay byte-identical to serial decode: an arch whose verify keeps a decode row's
/// arithmetic only to `arch_state.verifyRowsMax` rows never plans past it; another arch's rows are row-identical at any
/// width up to `MAX_DEPTH`.
pub fn mtpVerifyDraftsMax(config: *const model_mod.ModelConfig) u32 {
    return if (arch_state.verifyRowsMax(config)) |rows| @intCast(rows - 1) else mtp_mod.MAX_DEPTH;
}

/// Sparse long-context planning on NAX (`round_cost.longCtxAcceptFor`): the single-chunk depth
/// policy stays past 8K, cost inversions are capped, and 1-round warm probes replace the block.
pub fn mtpLongCtxAccept(layout: round_cost.Layout) bool {
    return round_cost.longCtxAcceptFor(layout, nax_gate.verifyQmmNaxAvailable());
}

/// The round's depth policy: `.accept` plans a single chunk (zero chunk-A sync, live per-request
/// EMAs), `.legacy` lets the EV plan extend into a second chunk. Past `MTP_ACCEPT_MAX_KV` the
/// verify forward dominates on a dense KV and `.legacy` takes over.
pub const MtpDepthPolicy = enum { accept, legacy };

/// `.accept` serves KV lengths below this: it was fitted where a round is CPU-build bound and the
/// chunk-A confidence read costs its whole wait. From here up the verify forward dominates on a
/// dense KV, the read overlaps GPU work, and a shallow base + chunk B undercuts every single-chunk
/// depth, so the legacy planner stays.
pub const MTP_ACCEPT_MAX_KV: u32 = 8192;

pub fn mtpDepthPolicyFor(configured: MtpDepthPolicy, kv_len: u32) MtpDepthPolicy {
    return if (kv_len >= MTP_ACCEPT_MAX_KV) .legacy else configured;
}

/// Models with O(budget) sparse long-context attention stay draft-bound past 8K (unlike dense-KV
/// models, where verify dominates), so `.accept` stays active across all KV lengths. `long_ctx_gated`
/// is `mtpLongCtxAccept(layout)`: dense `.legacy` packs and non-NAX Macs keep the 8K fallback.
pub fn mtpDepthPolicyForModel(configured: MtpDepthPolicy, kv_len: u32, long_ctx_gated: bool) MtpDepthPolicy {
    if (long_ctx_gated) return configured;
    return mtpDepthPolicyFor(configured, kv_len);
}

/// Collapse an EV plan to the single chunk `.accept` runs: no extension, no tau.
pub fn mtpAcceptPlan(plan: MtpRoundPlan) MtpRoundPlan {
    return .{ .m_lo = plan.m_lo, .m_hi = plan.m_lo, .tau_ln = 0.0, .width_trial = plan.width_trial };
}

/// The depth policy a round plans under at `kv_len` for a table of `layout`: sparse long-context
/// models on NAX run single-chunk `.accept` across all KV lengths (including past `MTP_ACCEPT_MAX_KV`),
/// while dense `.legacy` packs and non-NAX Macs keep `.legacy` unchanged.
pub fn mtpDepthPolicyAt(layout: round_cost.Layout, kv_len: u32) MtpDepthPolicy {
    const long_accept = mtpLongCtxAccept(layout);
    return mtpDepthPolicyForModel(if (long_accept) .accept else .legacy, kv_len, long_accept);
}

/// A lookup's drafts are verify rows too, so they stop at the decode-row budget.
pub fn mtpLookupDraftCap(config: *const model_mod.ModelConfig) u32 {
    return @min(mtp_lookup.MAX_DRAFT_STRONG, mtpVerifyDraftsMax(config));
}

/// The widest drafts a round of the load verifies, which its warm compiles: the MTP head's depth cap `depth_cap`, or
/// a prompt-lookup chain's (`--mtp-lookup-max-depth` when set, else `--mtp-max-depth`), never past the rows a verify
/// keeps at their decode bits.
pub fn mtpWarmVerifyCap(config: *const model_mod.ModelConfig, depth_cap: u32) u32 {
    const lookup = depth_bounds.lookupCap(mtpLookupDraftCap(config), depth_bounds.shared().active);
    return @min(@max(depth_cap, lookup), mtpVerifyDraftsMax(config));
}

/// The width a pinned round drafts: never past the verify row budget.
pub fn mtpForcedWidth(forced: u32, verify_max: u32) u32 {
    return @min(forced, verify_max);
}

/// The switch's floor for this arch.
pub fn mtpAdaptiveMinKvFor(config: *const model_mod.ModelConfig) u32 {
    const floor = (arch_config.facts(config) orelse arch_config.Facts{}).mtp_adaptive_min_kv;
    return if (floor != 0) floor else MTP_ADAPTIVE_MIN_KV;
}

/// May the adaptive switch run at this context at all? Read before the vote and the probe.
pub fn mtpAdaptiveKvEligible(kv_len: u32, min_kv: u32) bool {
    return kv_len >= min_kv;
}

/// The bucket the adaptive switch speaks in. Every site resolves it the same way (the
/// decision and the re-entry once disagreed and oscillated); the fallback is the table's
/// own grid, never the free `bucketFor`.
pub fn mtpAdaptiveBucketOf(read: ?usize, kv_len: u32, layout: round_cost.Layout) usize {
    return read orelse round_cost.bucketForLayout(kv_len, layout);
}

/// One serial tick of the adaptive arm at `kv_len`, buckets resolved as the decision resolved them.
pub fn mtpAdaptiveSerialTickFor(a: *MtpAdaptive, t: *const round_cost.Table, kv_len: u32) MtpAdaptiveAction {
    return a.serialTickAt(mtpAdaptiveBucketOf(t.bucketToRead(kv_len), kv_len, t.layout), t.bucketOf(kv_len));
}

pub fn mtpAdaptiveBucket(self: *const Generator, kv_len: u32) usize {
    const t = &self.xfm.spec.round_cost;
    return mtpAdaptiveBucketOf(t.bucketToRead(kv_len), kv_len, t.layout);
}

/// Must the realized price window be dropped? It prices one arm in one bucket.
pub fn mtpAdaptiveRegimeMoved(
    prev_bucket: ?usize,
    prev_arm: MtpAdaptiveArm,
    bucket: ?usize,
    arm: MtpAdaptiveArm,
) bool {
    if (prev_arm != arm) return true;
    if (prev_bucket == null and bucket == null) return false;
    if (prev_bucket == null or bucket == null) return true;
    return prev_bucket.? != bucket.?;
}

/// Apply the rule above around a `MtpAdaptive` transition (both call sites).
pub fn mtpAdaptiveSyncWindow(self: *Generator, prev_bucket: ?usize, prev_arm: MtpAdaptiveArm) void {
    if (mtpAdaptiveRegimeMoved(prev_bucket, prev_arm, self.mtp_adaptive.bucket, self.mtp_adaptive.arm)) {
        self.mtp_price.reset();
    }
}

/// One round's vote (verbatim Rank-0 `spec_cost_gate.dualPriceVote`).
pub const mtpAdaptiveVoteFor = spec_cost_gate.dualPriceVote;

/// Arm a bounded serial probe, returning the bucket it will measure. One bucket parameter
/// (the flag and the "already measured?" check once keyed on different buckets). The
/// sample lands in the bucket the request is IN.
/// A probe buys the LAST missing input: a request that cannot fill its price window can
/// never use what the probe teaches it and just pays 8 serial tokens.
pub fn mtpSerialProbeUseful(window_ms_tok: ?f32) bool {
    return window_ms_tok != null;
}

pub fn mtpSerialProbeArm(
    t: *round_cost.Table,
    bucket: usize,
    solo: bool,
    idle: bool,
    may_resume: bool,
    useful: bool,
) ?usize {
    if (!solo or !idle or !may_resume or !useful) return null;
    if (bucket >= round_cost.N_BUCKETS) return null;
    if (t.serialMsPerTok(bucket) != null) return null;
    // Bounded retries, not a one-shot flag: an interrupted probe must not burn the bucket's only chance.
    if (t.serial_probes[bucket] >= round_cost.MAX_SERIAL_PROBES) return null;
    t.serial_probes[bucket] += 1;
    return bucket;
}

/// Default on; only an exact "0" turns it off.
pub fn mtpAdaptiveSerialEnabledFromEnv(raw: ?[]const u8) bool {
    const value = raw orelse return true;
    return !std.mem.eql(u8, value, "0");
}

pub fn mtpAdaptiveSerialEnabled() bool {
    const s = shared();
    if (s.mtp_adaptive_serial_cache) |v| return v;
    const raw: ?[]const u8 = if (std.c.getenv("SUSHI_MTP_ADAPTIVE_SERIAL")) |p| std.mem.span(p) else null;
    const on = mtpAdaptiveSerialEnabledFromEnv(raw);
    s.mtp_adaptive_serial_cache = on;
    return on;
}

/// The drift the next round would hit. A serial block advances the trunk while the head's
/// `seq_offset` stays put. Null = no head state.
pub fn mtpHeadDriftNow(self: *const Generator) ?i64 {
    if (self.mtp_cache == null) return null;
    const mc = &self.mtp_cache.?;
    return mc.positionDrift(mtpRoundOff0(self.mtp_hist_stash, mc.step()));
}

/// May this request resume MTP after a serial block? An M-RoPE turn ropes the head at an
/// absolute position where the content gap is a wrong answer, so vision turns never come back.
pub fn mtpAdaptiveHeadMayResume(self: *const Generator) bool {
    // The one predicate all three round-start doors ask (re-entry, `apply_stash`, the probe).
    if (self.mtp_adaptive.sticky_serial) return false;
    return arch_state.mropeOf(&self.ctx.arch_ctx) == null;
}

/// Does a `to_serial` on this head make the arm sticky? Only a module-owned head.
pub fn stickyOnSerialSwitch(head: ?MtpHeadRef) bool {
    const h = head orelse return false;
    return h.moduleOwned();
}

/// Does this tick newly release the module head? True exactly once per request.
pub fn stickyReleaseNow(sticky: bool, already_released: bool) bool {
    return sticky and !already_released;
}

/// Has this request released the module-owned MTP head?
pub fn mtpModuleHeadReleased(self: *const Generator) bool {
    return self.mtp_head_released;
}

/// Armed but not landed. The release lives in `nextMtp`'s serial branch and the batched
/// tick never calls `nextMtp`, so `scheduler.batchable` keeps the slot out of a group for the
/// one tick the release needs.
pub fn mtpReleasePending(self: *const Generator) bool {
    return self.mtp_adaptive.sticky_serial and !self.mtp_head_released;
}

/// Release the module-owned head at a serial block boundary, after `mtpDetachHead`; never
/// where the switch is decided (that round still runs).
pub fn mtpMaybeReleaseModuleHead(self: *Generator) void {
    if (!stickyReleaseNow(self.mtp_adaptive.sticky_serial, self.mtp_head_released)) return;
    self.mtp_head_released = true;
    log.info(
        "  [mtp] sticky-serial: module head released for the rest of the request (kv {d}) — other slots may claim it\n",
        .{self.mtpKvLen()},
    );
}

/// The heads the adaptive serial switch was calibrated for: qwen4_exp's MTP head; DeepSeek's
/// DSpark has a different verify surface. Not `moduleOwned()`: different question.
pub fn mtpAdaptiveHeadEligible(kind: spec_types.Kind) bool {
    return kind == .mtp;
}

pub fn mtpAdaptiveArchEligible(self: *const Generator) bool {
    const head = self.mtp orelse return false;
    return mtpAdaptiveHeadEligible(head.kind());
}

pub fn mtpAdaptiveSerialStep(self: *Generator, m_lo: u32, kv_len: u32) bool {
    // Read after the plan (m_lo is the width it prices) and before the width trial.
    if (mtpAdaptiveSerialEnabled() and mtpCostTableEnabled() and
        mtpAdaptiveArchEligible(self) and
        mtpAdaptiveKvEligible(kv_len, mtpAdaptiveMinKvFor(&self.xfm.config)))
    {
        const t = &self.xfm.spec.round_cost;
        const b = mtpAdaptiveBucket(self, kv_len);
        const table_ms_tok = t.msPerTok(m_lo, b);
        const window_ms_tok = self.mtp_price.msPerTok();
        const serial_ms = t.serialMsPerTok(b);
        const vote = mtpAdaptiveVoteFor(table_ms_tok, window_ms_tok, serial_ms, MTP_ADAPTIVE_MARGIN);
        const prev_bucket = self.mtp_adaptive.bucket;
        const prev_arm = self.mtp_adaptive.arm;
        const action = self.mtp_adaptive.round(self.mtp_ev_rounds, b, vote, MTP_ADAPTIVE_CONFIRM);
        mtpAdaptiveSyncWindow(self, prev_bucket, prev_arm);
        if (action == .to_serial) {
            // The round under construction still runs; the switch takes effect next tick.
            log.info(
                "  [mtp] adaptive: bucket {s} mtp table {d:.2} / window {d:.2} ms/tok (w{d}) vs serial {d:.2} ms/tok -> serial (from the next round)\n",
                .{ round_cost.bucketName(self.xfm.spec.round_cost.layout, b), table_ms_tok.?, window_ms_tok.?, m_lo, serial_ms.? },
            );
            self.spec_disabled_runtime = true;
            self.spec_disable_reason = .adaptive;
            // On a module-owned head the switch is one-way; the latch is consumed at the block boundary.
            if (stickyOnSerialSwitch(self.mtp)) self.mtp_adaptive.stickSerial();
            return true;
        }
        // Nothing to decide with: teach the bucket a serial token, once.
        const idle = self.mtp_serial_left == 0 and self.mtp_serial_exit == .none;
        if (mtpSerialProbeArm(t, b, self.spec_cost_solo, idle, mtpAdaptiveHeadMayResume(self), mtpSerialProbeUseful(window_ms_tok))) |own| {
            self.mtp_serial_left = MTP_ADAPTIVE_PROBE_TOKENS;
            log.info(
                "  [mtp] adaptive: bucket {s} has no serial cell -> probing {d} serial tokens\n",
                .{ round_cost.bucketName(self.xfm.spec.round_cost.layout, own), MTP_ADAPTIVE_PROBE_TOKENS },
            );
            return true;
        }
    }
    return false;
}

/// Target temperatures at or below this are sharp enough that the head's argmax
/// matches or beats a sampled proposal. Above it, the target is flat enough that
/// argmax misses mass and sampled proposals win.
pub const MTP_SAMPLED_PROPOSAL_MIN_TEMP: f32 = 0.5;
pub const MTP_DRAFT_TEMP: f32 = 0.6;
pub const MTP_DRAFT_TOP_P: f32 = 0.95;
pub const MTP_DRAFT_TOP_K: u32 = 20;

/// Whether a round draws every draft and verify row from the engine's keyed draw
/// of the position they predict (`self.sampling.draw` being the round's first).
pub fn mtpDrawsAtPositions(self: *const Generator) bool {
    return self.sampling.draw_root != null;
}

/// Whether a round's draft chain keeps each draft's proposal probabilities (`q_probs`): sampled drafts not drawn at
/// positions. The planner's price key reads the same answer (`mtp_policy.mtpPlannerMode`), or it prices no round.
pub fn mtpKeepsDraftProbs(draft: sampler.SamplingParams, draws_at_positions: bool) bool {
    return !sampler.isGreedyTemperature(draft.temperature) and !draws_at_positions;
}

/// Whether this request's draft proposal stays greedy: greedy targets, sharp targets, or top_k == 1
/// whose filtered p is one-hot, so its argmax proposal is already optimal.
/// A greedy target keeps the argmax proposal (the temp-0 identity contract); a sampled
/// target proposes from the draft sampler, where `min(1, p[argmax])` collapses on a flat row.
pub fn mtpDraftGreedyFor(target: sampler.SamplingParams) bool {
    return target.temperature <= MTP_SAMPLED_PROPOSAL_MIN_TEMP or target.top_k == 1;
}

pub fn mtpDraftTempFor(config: *const model_mod.ModelConfig) f32 {
    return (arch_config.facts(config) orelse arch_config.Facts{}).mtp_draft_temp orelse MTP_DRAFT_TEMP;
}

/// Draft-proposal sampler for a round: greedy targets keep greedy drafts
/// (temp-0 identity), and stochastic targets draw from a FIXED sharpened
/// proposal (temp 0.6, top_p 0.95, top_k 20) — matching oMLX Lightning's
/// `_DRAFT_SAMPLER_*`.
pub fn mtpDraftSamplingFor(target: sampler.SamplingParams, force_greedy: bool, draft_temp: f32) sampler.SamplingParams {
    var d = target;
    if (force_greedy or sampler.isGreedyTemperature(target.temperature)) {
        d.temperature = 0.0;
        return d;
    }
    d.temperature = draft_temp;
    d.top_p = MTP_DRAFT_TOP_P;
    d.top_k = MTP_DRAFT_TOP_K;
    return d;
}

/// This request's draft sampler: the per-request proposal mode and the loaded family's draft temperature, resolved
/// in ONE place so no call site can read a different proposal than the one the verify's q came from.
pub fn mtpDraftSampling(self: *const Generator) sampler.SamplingParams {
    return mtpDraftSamplingFor(self.sampling, mtpDraftGreedyFor(self.sampling), mtpDraftTempFor(&self.xfm.config));
}

/// One debug line per planned round with every input the planner read.
pub fn mtpPlannerMode(self: *const Generator) u8 {
    const head = self.mtp orelse return 0;
    return plannerModeFor(head.canRerankDrafts(), mtpDraftSampling(self), mtpDrawsAtPositions(self), !sampler.isGreedyTemperature(self.sampling.temperature));
}

/// The sampling mode a planner key names: the mode its round records (`mtp_tick.observeGroupRound`), whose proposal bit
/// is the chain's kept probabilities.
pub fn plannerModeFor(rerank: bool, draft: sampler.SamplingParams, draws_at_positions: bool, stochastic: bool) u8 {
    return group_cost.GroupShape.samplingMode(rerank, false, mtpKeepsDraftProbs(draft, draws_at_positions), stochastic);
}

pub fn mtpPlannerObserve(self: *Generator, observed: u32, accepted: u32) void {
    if (!group_planner.enabled() or !self.mtp_planner_owned) return;
    self.mtp_planner_history.observe(observed, @min(observed, accepted));
    self.mtp_planner_spec_rounds += 1;
    self.mtp_hidden_stale = false;
    self.mtp_planner_recovery.observe(self.completion_tokens, self.mtp_planner_recovering);
}

/// This row's round was folded into the planner's cost table (`mtp_tick.observeGroupRound`): a calibration probe
/// counts here and nowhere else, so a round whose sample was discarded leaves the row its probe.
pub fn mtpPlannerProbeRecorded(self: *Generator) void {
    if (self.mtp_planner_probe and !self.mtp_planner_recovering) self.mtp_planner_probes +|= 1;
}

pub fn mtpRoundPlan(self: *Generator) MtpRoundPlan {
    if (group_planner.enabled()) if (self.mtp_planner_width) |width| {
        return .{ .m_lo = width, .m_hi = width, .tau_ln = 0 };
    };
    var plan = mtpRoundPlanTraced(self);
    if (self.mtp_group_cap > 0) {
        plan.m_lo = @min(plan.m_lo, self.mtp_group_cap);
        plan.m_hi = @min(plan.m_hi, self.mtp_group_cap);
    }
    return plan;
}

pub fn mtpRoundPlanTraced(self: *Generator) MtpRoundPlan {
    if (!log.isDebug()) return mtpRoundPlanInner(self);
    const disabled_before = self.spec_disabled_runtime;
    const serial_left_before = self.mtp_serial_left;
    const plan = mtpRoundPlanInner(self);
    const kv_len = self.mtpKvLen();
    const t = &self.xfm.spec.round_cost;
    const b = mtpAdaptiveBucket(self, kv_len);
    const src = MtpCostSource.init(self.mtp_ev_costs, kv_len, if (mtpCostTableEnabled()) t else null);
    const serial_step: []const u8 = if (!disabled_before and self.spec_disabled_runtime)
        "switch"
    else if (self.mtp_serial_left > serial_left_before)
        "probe"
    else
        "none";
    var cells: [256]u8 = undefined;
    const a = self.mtp_ev_accept;
    const cap_row, const cap_free = mtpDepthCaps(self);
    const target = mtpWidthTrialTarget(t, kv_len, plan, cap_free, self.mtp_m_lo_streak >= 2);
    log.debug(
        "  [mtp-plan] r={d} kv={d} bucket={s} m_lo={d} m_hi={d} tau={d:.3} a=[{d:.2},{d:.2},{d:.2},{d:.2},{d:.2},{d:.2}] src={s} trial={s}{d} serial_step={s} streak={d} serial_left={d} drops=t{d}/c{d}/b{d} cap={d}/{d} solo={} rte={d} wt={d}/{d} tgt={?d} cells={s}\n",
        .{
            self.mtp_ev_rounds,                        kv_len,
            round_cost.bucketName(t.layout, b),        plan.m_lo,
            plan.m_hi,                                 plan.tau_ln,
            a[0],                                      a[1],
            a[2],                                      a[3],
            a[4],                                      a[5],
            if (src.fromTable()) "table" else "prior", if (plan.width_trial) "w" else "-",
            if (plan.width_trial) plan.m_lo else 0,    serial_step,
            self.mtp_m_lo_streak,                      self.mtp_serial_left,
            t.dropped_transition,                      t.dropped_contended,
            t.dropped_bad,                             cap_row,
            cap_free,                                  self.spec_cost_solo,
            self.mtp_regime.trial_end,                 self.mtp_width_trial.next_trial,
            self.mtp_width_trial.trial_end,            target,
            t.formatBucket(b, &cells),
        },
    );
    return plan;
}

/// The round's draft caps, the configured row and its free bound: neither passes the rows a verify keeps at their
/// decode bits, read each round because a machine can lose its wide arm after the load.
fn mtpDepthCaps(self: *const Generator) struct { u32, u32 } {
    const verify_max = @min(mtp_mod.MAX_DEPTH, mtpVerifyDraftsMax(&self.xfm.config));
    const row = @min(@max(@as(u32, 1), self.mtp_depth), verify_max);
    return .{ row, @min(@max(row, self.mtp_depth_free), verify_max) };
}


/// Every plan up to `cap` drafts: each single-chunk width, then each two-chunk shape extending past its first chunk.
pub fn everyPlan(buf: []MtpRoundPlan, cap: u32) []const MtpRoundPlan {
    var n: usize = 0;
    var w: u32 = 1;
    while (w <= cap and n < buf.len) : (w += 1) {
        buf[n] = .{ .m_lo = w, .m_hi = w, .tau_ln = 0 };
        n += 1;
    }
    var lo: u32 = 1;
    while (lo < cap) : (lo += 1) {
        var hi: u32 = lo + 1;
        while (hi <= cap and n < buf.len) : (hi += 1) {
            buf[n] = .{ .m_lo = lo, .m_hi = hi, .tau_ln = -std.math.inf(f32) };
            n += 1;
        }
    }
    return buf[0..n];
}

pub fn mtpRoundPlanInner(self: *Generator) MtpRoundPlan {
    const cap_row, const cap_free = mtpDepthCaps(self);
    const st = shared();
    if (st.warm_plans.len > 0) {
        const plan = st.warm_plans[st.warm_plan_at % st.warm_plans.len];
        st.warm_plan_at +%= 1;
        self.mtp_ev_m_lo_prev = plan.m_lo;
        return plan;
    }
    if (mtpPinnedDepth()) |d| {
        const forced = mtpForcedWidth(@min(d, cap_row), mtpVerifyDraftsMax(&self.xfm.config));
        self.mtp_ev_m_lo_prev = forced;
        return .{ .m_lo = forced, .m_hi = forced, .tau_ln = 0.0 };
    }
    var cap: u32 = cap_row;
    const kv_len = self.mtpKvLen();
    if (!mtpAdaptiveEnabled() or self.mtp_ev_rounds < MTP_EV_WARMUP_ROUNDS) {
        const d = depth_bounds.clampWidth(self.mtp_depth_current, depth_bounds.floorFor(depth_bounds.shared().active, cap), cap);
        self.mtp_ev_m_lo_prev = d;
        // Independent of the depth controller's kill switch and warmup.
        _ = mtpAdaptiveSerialStep(self, d, kv_len);
        return .{ .m_lo = d, .m_hi = d, .tau_ln = 0.0 };
    }
    const src = MtpCostSource.init(self.mtp_ev_costs, kv_len, if (mtpCostTableEnabled()) &self.xfm.spec.round_cost else null);
    if (src.fromTable() and !self.xfm.spec.round_cost.first_use_logged) {
        self.xfm.spec.round_cost.first_use_logged = true;
        var buf: [256]u8 = undefined;
        log.info("[mtp] cost table: bucket {s} measured {s} (ms/tok) replaces the fitted surface (scale {d:.4} at w{d})\n", .{
            round_cost.bucketName(self.xfm.spec.round_cost.layout, src.bucket),
            self.xfm.spec.round_cost.formatBucket(src.bucket, &buf),
            src.scale,
            self.xfm.spec.round_cost.narrowestMeasured(src.bucket) orelse 0,
        });
    }
    // The per-silicon row is the COLD-START cap: the plan may exceed it
    // only up to the widest TRUSTED width (never onto the prior's guess
    // above the row — that reopens the regime gate on ties the row had
    // closed), and the width trial may reach one past that to measure.
    if (src.fromTable()) cap = @min(cap_free, @max(cap_row, self.xfm.spec.round_cost.widestMeasured(src.bucket) orelse cap_row));
    var plan = mtpPlanInBounds(
        mtpEvPlanSrc(self.mtp_ev_accept[0..cap], cap, src, self.mtp_ev_m_lo_prev + 1),
        depth_bounds.floorFor(depth_bounds.shared().active, cap),
        cap,
    );
    if (plan.m_lo == self.mtp_ev_m_lo_prev) self.mtp_m_lo_streak +|= 1 else self.mtp_m_lo_streak = 0;
    self.mtp_ev_m_lo_prev = plan.m_lo;
    // Depth policy: sparse long-context models on NAX stay draft-bound past 8K (QSA attention is
    // O(budget) and NAX verify has a flat width knee), so the single-chunk `.accept` plan — no
    // chunk-A sync — keeps running there. Dense `.legacy` packs and non-NAX Macs keep the EV plan's
    // extension unchanged.
    const long_accept = mtpLongCtxAccept(self.xfm.spec.round_cost.layout);
    if (mtpDepthPolicyAt(self.xfm.spec.round_cost.layout, kv_len) == .accept) plan = mtpAcceptPlan(plan);
    // Live-cost lever: shorten dry exploration bursts when the MEASURED
    // chunk-A sync is an expensive fraction of the round (mtpExtDryThresholdFor).
    const dry_threshold = mtpExtDryThresholdFor(self.mtp_ev_sync_ms, self.mtp_ev_round_ms);
    if (plan.m_hi > plan.m_lo and
        !mtpExtDryAllows(&self.mtp_ext.dry_streak, &self.mtp_ext.cooldown, dry_threshold))
    {
        plan.m_hi = plan.m_lo;
        plan.tau_ln = 0.0;
    }
    if (plan.m_hi > plan.m_lo) {
        const force = mtpRegimeForce(&self.mtp_regime, self.mtp_ev_rounds);
        const worse = self.mtp_regime.sched_verdict;
        if (worse != null and worse != self.mtp_regime_verdict) {
            self.mtp_regime_verdict = worse;
            const r = self.mtp_regime;
            log.info("[mtp] regime gate: two-chunk {d:.2} ms/tok vs single {d:.2} ms/tok -> two-chunk {s} (period {d})\n", .{ r.two_ms / r.two_tok, r.one_ms / r.one_tok, if (worse.?) "throttled" else "every round", mtpRegimeExplorePeriod(r) });
        }
        if (force == false) {
            plan.m_hi = plan.m_lo;
            plan.tau_ln = 0.0;
        }
    }
    if (mtpAdaptiveSerialStep(self, plan.m_lo, kv_len)) return plan;
    // Width trial: a single-chunk round at the width the table needs
    // next (`mtpWidthTrialTarget`), one 2-round block per period. Never
    // inside a regime trial block (that block is the regime's own
    // measurement), and only while solo. On sparse long-context (NAX
    // `.accept`) rounds after a prompt-lookup round the trial is skipped:
    // the round is not a width sample (`times_round`), so a probe there
    // measures nothing.
    const skip_post_lookup = self.mtp_lookup.after_lookup and long_accept;
    if (mtpCostTableEnabled() and self.spec_cost_solo and !skip_post_lookup and self.mtp_ev_rounds >= self.mtp_regime.trial_end) {
        const base_settled = self.mtp_m_lo_streak >= 2;
        if (mtpWidthTrialTarget(&self.xfm.spec.round_cost, kv_len, plan, cap_free, base_settled)) |target| {
            const period = mtpWidthTrialPeriod(&self.xfm.spec.round_cost, kv_len, plan.m_lo);
            const reread = round_cost.schedulePeriodReread(self.xfm.spec.round_cost.layout);
            // Check `bucketOf(kv_len)` (the bucket the trial's samples actually land in), never
            // `src.bucket` or a borrowed neighbor from `bucketToRead`: a cold long-context bucket
            // must run a full `EXPLORE_BLOCK` even when a warm short-context bucket trusts `target`.
            const own_b = self.xfm.spec.round_cost.bucketOf(kv_len);
            const block = self.xfm.spec.round_cost.probeBlockFor(target, own_b, long_accept);
            if (self.mtp_width_trial.forceBlock(self.mtp_ev_rounds, period, block, reread)) {
                plan = mtpWidthTrialPlan(target);
            }
        }
    }
    return plan;
}

/// The single-chunk plan a width trial runs. Built from a scalar on
/// purpose: `plan = .{ .m_lo = plan.m_lo + 1, .m_hi = plan.m_lo + 1 }`
/// reads the already-written m_lo for m_hi (result-location aliasing)
/// and planned a two-chunk round — the simulated loop caught it.
pub fn mtpWidthTrialPlan(width: u32) MtpRoundPlan {
    return .{ .m_lo = width, .m_hi = width, .tau_ln = 0.0, .width_trial = true };
}

/// Which width a trial measures: the plan's own base when the bucket
/// the plan reads has not measured it, else an unmeasured m_lo+1 under
/// any shape, else a periodic m_lo+1 on single-chunk plans. Null =
/// nothing to try.
pub fn mtpWidthTrialTarget(t: *const round_cost.Table, kv_len: u32, plan: MtpRoundPlan, cap: u32, base_settled: bool) ?u32 {
    const b = t.bucketToRead(kv_len) orelse t.bucketOf(kv_len);
    // A single-chunk plan feeds its own base every round; only a
    // two-chunk plan (extensions and syncs never feed) owes a trial of
    // it — and only once the base has stopped climbing, or the first EV
    // rounds trial widths the plan is merely passing through (M1 Pro
    // 27B warm boot: one block at w3 in rep 1).
    if (t.measuredMs(plan.m_lo, b) == null) return if (plan.m_hi > plan.m_lo and base_settled) plan.m_lo else null;
    // m_lo-1 is deliberately NOT trialled: every trial block is a 3-4%
    // hit on the request that carries it (peer cells, 2026-08-22), the
    // prior below the anchor already prices narrower widths, and the
    // one cliff this was for (M1 Pro 27B, 4 -> 5) is found from 4 by
    // the m_lo+1 trial below.
    if (plan.m_lo >= cap) return null;
    // An unmeasured m_lo+1 is measured under ANY shape: a two-chunk
    // plan extends there every round on echo, blind to its cost (the
    // M1 Pro 27B's 4 -> 5 at +150 ms); the regime gate would catch it,
    // the table should know it — unless its first sample already
    // settled it as clearly worse. A settled one is re-tried only where
    // a single-chunk plan cannot otherwise reach it, at the long period.
    const up = plan.m_lo + 1;
    if (t.measuredMs(up, b) == null and !t.clearlyWorse(up, plan.m_lo, b)) return up;
    if (plan.m_hi == plan.m_lo) return up;
    return null;
}

/// `reread` is the layout's answer (`round_cost.schedulePeriodReread`): every layout re-reads
/// the period so a cold bucket cannot inherit a neighbour's date.
pub fn mtpWidthTrialForce(t: *MtpWidthTrial, round_idx: u32, period: u32, reread: bool) bool {
    return t.force(round_idx, period, reread);
}

/// Rounds between width trials: the regime's drag rule on the measured
/// ms/tok gap between m_lo+1 and m_lo (a width G worse, tried once in
/// G/DRAG rounds, costs ~DRAG of throughput); the default period while
/// either is unmeasured, so an unknown width is learned soon.
pub fn mtpWidthTrialPeriod(t: *const round_cost.Table, kv_len: u32, m_lo: u32) u32 {
    const b = t.bucketToRead(kv_len) orelse return round_cost.EXPLORE_PERIOD_COLD;
    // An untrusted target keeps the cold period until it is either
    // trusted or settled as clearly worse (then its raw sample sizes
    // the gap): a raw 10%-better w5 read as a 60-round period and no
    // 22-round request ever trialled it again (M4 Max 27B, w5 stuck
    // at one sample).
    if (t.msPerTok(m_lo + 1, b) == null and !t.clearlyWorse(m_lo + 1, m_lo, b)) return round_cost.EXPLORE_PERIOD_COLD;
    return round_cost.trialPeriod(t.msPerTok(m_lo, b), t.rawMsPerTok(m_lo + 1, b));
}

/// Track the only evidence that can justify sticky-disable: whether the
/// first draft landed while the EV base depth was exactly one. Wider base
/// rounds reset the probation window, and later extension misses do not
/// count against the depth-one floor. Returns a rate only after a full
/// fresh window has been observed.
pub fn mtpFloorDisableObserve(
    drafted_window: *[MTP_DEPTH_WINDOW]u8,
    accepted_window: *[MTP_DEPTH_WINDOW]u8,
    window_idx: *u32,
    m_lo: u32,
    drafted: u32,
    accepted: u32,
) ?f32 {
    std.debug.assert(drafted >= 1);
    if (m_lo != 1) {
        window_idx.* = 0;
        return null;
    }

    const idx = window_idx.* % MTP_DEPTH_WINDOW;
    drafted_window[idx] = 1;
    accepted_window[idx] = @intFromBool(accepted > 0);
    window_idx.* += 1;
    const n = @min(window_idx.*, MTP_DEPTH_WINDOW);
    if (n < MTP_DEPTH_WINDOW) return null;

    var accepted_sum: u32 = 0;
    var i: u32 = 0;
    while (i < n) : (i += 1) accepted_sum += accepted_window[i];
    return @as(f32, @floatFromInt(accepted_sum)) / @as(f32, @floatFromInt(n));
}

/// EV-mode per-round update: EMAs always; during warmup the legacy
/// windowed controller keeps running (today's behavior while EMAs fill);
/// post-warmup only the sticky disable floor is checked — EV owns depth.
pub fn updateMtpEvRound(self: *Generator, drafted: u32, accepted: u32) void {
    mtpEvObserve(&self.mtp_ev_accept, drafted, accepted, MTP_EV_EMA_BETA);
    self.mtp_ev_rounds += 1;
    if (mtpPinnedDepth() != null) return;
    if (self.mtp_ev_rounds <= MTP_EV_WARMUP_ROUNDS) {
        updateMtpDepth(self, drafted, accepted);
        // Warmup may evaluate several depths. None of that mixed evidence
        // belongs in the post-warmup depth-one sticky-disable window.
        if (self.mtp_ev_rounds == MTP_EV_WARMUP_ROUNDS) self.mtp_window.idx = 0;
        return;
    }
    // EV owns promotion/demotion. Sticky-disable is judged only from a
    // full, homogeneous window of first-draft outcomes at base depth one.
    const rate = mtpFloorDisableObserve(
        &self.mtp_window.drafted,
        &self.mtp_window.accepted,
        &self.mtp_window.idx,
        self.mtp_ev_m_lo_prev,
        drafted,
        accepted,
    ) orelse return;
    if (rate < MTP_DISABLE_BELOW) {
        log.info(
            "  mtp=disabled (EV: depth-1 first-draft rate {d:.2} < {d:.2})\n",
            .{ rate, MTP_DISABLE_BELOW },
        );
        self.spec_disabled_runtime = true;
        self.spec_disable_reason = .acceptance;
    }
}

pub fn verifyRowsEnabled(self: *Generator) bool {
    return self.verify_rows_hist.stageEnvEnabled("SUSHI_MTP_STAGE_TIMES");
}

/// Close one traced round; emits + resets the summary at the cadence.
pub fn mtpTraceRoundEnd(self: *Generator, m: u32, accepted: u32, m_lo: u32) void {
    if (!mtpTraceEnabled()) return;
    if (!self.mtp_trace.endRound(m, accepted, m > m_lo)) return;
    const t = &self.mtp_trace;
    var acc_buf: [64]u8 = undefined;
    log.info(
        MtpTrace.LINE_FMT,
        .{
            t.rounds,
            t.avgMs(.draft),
            t.avgMs(.sync),
            t.avgMs(.ext),
            t.avgMs(.verify),
            t.avgMs(.corr),
            t.avgMs(.eval),
            t.avgMs(.hist),
            t.avgMs(.commit),
            t.avgMs(.predraft),
            t.avgMs(.gap),
            t.totalAvgMs(),
            @as(f64, @floatFromInt(t.drafted)) / @as(f64, @floatFromInt(t.rounds)),
            @as(f64, @floatFromInt(t.accepted)) / @as(f64, @floatFromInt(t.rounds)),
            @as(f64, @floatFromInt(t.extended)) / @as(f64, @floatFromInt(t.rounds)),
            t.accIdxStr(&acc_buf),
            t.subAvgMs(.build),
            t.subAvgMs(.ple),
            t.subAvgMs(.ple_sync),
            t.subAvgMs(.dispatch),
            t.subAvgMs(.wait),
            t.subAvgMs(.chain),
        },
    );
    if (self.verify_rows_hist.hasAny()) {
        var vrbuf: [384]u8 = undefined;
        log.info("  [mtp-trace] {s}\n", .{self.verify_rows_hist.formatLine(&vrbuf)});
    }
    t.reset();
}

// ── MTP adaptive depth ──
// Unlike the drafter's binary gate, the MTP head has a useful fallback
// BETWEEN "full depth" and "off": depth 1. Measured on a 27B GDN trunk
// (M4 Max, greedy): creative content runs 48% per-draft at depth 2
// (a regression vs AR) but 73% at depth 1 (1.11× AR); code runs 89% at
// depth 2 (1.45× AR). A windowed controller demotes/promotes between
// depths and only disables outright when even depth 1 can't pay for its
// verify overhead.
pub const MTP_DEPTH_SWITCH_WARMUP: u32 = 5; // rounds before re-evaluating after a switch

// Thresholds assume the capture-based rollback (no re-forward on partial
// accept): a rejected draft costs ONLY its own MTP-layer + draft-head
// pass (~2 ms), not a second trunk forward (~30-50 ms). Extra depth pays
// whenever the marginal accept probability clears draft-cost/trunk-cost
// ≈ 0.05-0.10, so the demote floor sits far lower than the old
// re-forward-era 0.60 — hysteresis band keeps switch churn down.
pub const MTP_DEMOTE_BELOW: f32 = 0.40; // per-draft rate at depth > 1 → step down

pub const MTP_PROMOTE_ABOVE: f32 = 0.60; // per-draft rate below configured depth → step up

// Disable floor = the MEASURED depth-1 breakeven plus margin, not a
// quality judgment: a d1 round costs ~AR+6 ms (44 vs 38.4 ms at 8K on
// the 27B, mtp-trace 2026-07-22) and yields (1+p) tokens, so speculation
// pays down to p ≈ 0.15 — at p=0.45 it is +27% over AR. The old 0.50
// floor sticky-disabled mid-request on the oQ4e head at long context
// (window rate dips 0.45-0.55) and cratered 16K/32K ladder decode to
// bare AR (24-26 tok/s vs oMLX's 41-47, which never fully disables).
pub const MTP_DISABLE_BELOW: f32 = 0.20; // per-draft rate at depth 1 → disable (sticky)

pub const MTP_PROMOTE_COOLDOWN: u32 = 32; // rounds promotion stays blocked after a demotion

/// Default depth cap when `--mtp-max-depth` is not passed (0 = auto) and the
/// EV controller is active. 6 keeps the verify forward at seq 1+6 = 7,
/// the split-K verify-qmm kernel's ceiling on M1-M4. Explicit depths always win.
/// This is the DEFAULT ROW only: `mtp.adaptiveDepthCapForMachine` lowers
/// it on chips whose verify-width cliff was measured (M1 Pro: 4).
pub const MTP_ADAPTIVE_DEFAULT_CAP: u32 = 6;

/// Fraction by which a width's cost-per-position may exceed the running
/// best before the measured ladder calls it past the cliff. 5% is well
/// inside the gap the tile cliff opens (the M4 ladder turns up 12% at
/// width 8) and well outside probe rep-to-rep noise, which is bounded
/// below by keeping the MIN of the reps.
pub const MTP_CLIFF_TOLERANCE: f32 = 0.05;

/// Rounds of legacy (fixed-depth windowed) behavior while the EMAs fill.
/// Warmup, but converges in ROUNDS, not 43 s of offline calibration.
pub const MTP_EV_WARMUP_ROUNDS: u32 = 10;

/// EMA step for the per-index acceptance estimates. 0.15 demotes fast on
/// cold streaks (5 consecutive rejects: 0.72 -> 0.32) without letting a
/// single unlucky round move the plan.
pub const MTP_EV_EMA_BETA: f32 = 0.15;

/// Clamp band for the extension confidence threshold.
pub const MTP_EV_TAU_MIN: f32 = 0.05;

pub const MTP_EV_TAU_MAX: f32 = 0.95;

/// Minimum base-round EV (tokens per round-cost) for the exploration
/// horizon: below this the base itself barely beats AR, so keeping an
/// extension position reachable would only add sync tax to a dying
/// speculation (the sticky-disable floor is likely next anyway). 1.10
/// keeps fully-cold EMAs collapsed on every cost profile (cold best_r:
/// generic 1.00, G17-NAX 1.07/1.08).
pub const MTP_EV_EXPLORE_MIN_R: f32 = 1.10;

/// Smallest marginal the table may report, in floor units: a measured
/// pair that reads a wider round CHEAPER is noise, and a non-positive
/// marginal would make every extension free.
pub const MTP_EV_TABLE_MIN_MARGINAL: f32 = 0.02;

/// Where the EV plan's round costs come from: the measured round-cost
/// table when the kv bucket (or its nearest active neighbour) has
/// MIN_WIDTHS measured widths, else the fitted surface as the cold-start
/// prior. The table is in ms; the plan compares ratios but has one
/// absolute threshold (`MTP_EV_EXPLORE_MIN_R`), so the table is scaled
/// into FLOOR UNITS at its narrowest measured width — the two sources
/// agree there by construction and the table's slopes take over.
pub const MtpCostSource = struct {
    costs: MtpEvCosts,
    kv_len: u32 = 0,
    table: ?*const round_cost.Table = null,
    bucket: usize = 0,
    scale: f32 = 0,
    /// False = the table prices round TIME only and tokens come from the acceptance EMAs.
    table_tokens: bool = true,
    /// True on NAX + sparse long-context (`.long`) tables: enables monotone lower-envelope
    /// capping and `@max` untrusted-sample flooring without changing dense or non-NAX plans.
    long_accept: bool = false,

    pub fn init(costs: MtpEvCosts, kv_len: u32, table: ?*const round_cost.Table) MtpCostSource {
        const has_nax = if (table) |t| mtpLongCtxAccept(t.layout) else false;
        return initWithLongAccept(costs, kv_len, table, has_nax);
    }

    pub fn initWithLongAccept(costs: MtpEvCosts, kv_len: u32, table: ?*const round_cost.Table, long_accept: bool) MtpCostSource {
        var src = MtpCostSource{ .costs = costs, .kv_len = kv_len, .table = table, .long_accept = long_accept };
        const t = table orelse return src;
        const b = t.bucketToRead(kv_len) orelse return src;
        const ref = t.narrowestMeasured(b) orelse return src;
        const ref_ms = t.measuredMs(ref, b) orelse return src;
        if (!(ref_ms > 0) or ref > mtp_mod.MAX_DEPTH) return src;
        src.bucket = b;
        src.scale = mtpEvRoundCostAt(costs, ref, false, kv_len) / ref_ms;
        return src;
    }

    pub fn fromTable(self: MtpCostSource) bool {
        return self.scale > 0;
    }

    /// Realized tokens per single-chunk round at a MEASURED width, else
    /// null (the acceptance-EMA model fills in). The model's E(6) on the
    /// M4 Max @16k said 6.85 while the measured single-6 round emitted
    /// 6.0 — the 6th draft's rejections cost a rollback the model cannot
    /// see, and the table can.
    pub fn measuredTokens(self: MtpCostSource, m: u32) ?f32 {
        if (!self.table_tokens or self.scale <= 0) return null;
        return self.table.?.measuredTok(m, self.bucket);
    }

    fn rawRoundCost(self: MtpCostSource, m: u32) f32 {
        if (self.scale > 0) {
            const t = self.table.?;
            if (t.roundMs(m, self.bucket)) |ms| return ms * self.scale;
            // Past the widest measured width every extra position costs
            // max(last measured slope, prior marginal): continuous with
            // the table, never more optimistic than the prior (a shallow
            // measured slope run upward let the plan race to 8 unmeasured).
            if (t.widestMeasured(self.bucket)) |w| {
                if (m > w) {
                    const slope = (t.lastSlope(self.bucket) orelse 0.0) * self.scale;
                    var c = t.measuredMs(w, self.bucket).? * self.scale;
                    var k: u32 = w + 1;
                    while (k <= m) : (k += 1) {
                        c += @max(slope, mtpEvMarginalCostAt(self.costs, k, self.kv_len));
                        // One sample is evidence for WORSE, never for cheaper: an untrusted
                        // cell floors the cost. Dense and non-NAX `.accept` keep raw-time
                        // pricing; NAX sparse long-context keeps `@max` so a noisy sample
                        // cannot invert the envelope.
                        if (t.rawMs(k, self.bucket)) |raw| {
                            if (std.math.isFinite(raw) and raw > 0) {
                                c = if (self.table_tokens or self.long_accept) @max(c, raw * self.scale) else raw * self.scale;
                            }
                        }
                    }
                    return c;
                }
            }
        }
        return mtpEvRoundCostAt(self.costs, m, false, self.kv_len);
    }

    pub fn roundCost(self: MtpCostSource, m: u32, with_sync: bool) f32 {
        const sync: f32 = if (with_sync) self.costs.sync else 0.0;
        var c = self.rawRoundCost(m);
        if (self.scale > 0 and self.long_accept and m < mtp_mod.MAX_DEPTH) {
            // Backward min-envelope over wider trusted widths on sparse long-context tables:
            // scale the 0.5x-marginal floor down whenever a narrow cold spike compresses
            // `hi_ms * self.scale` below `prior_hi`, keeping `cap_c` strictly positive and
            // monotone without over-shrinking normal flat-cost tables.
            var hi: u32 = m + 1;
            var step: f32 = 0.0;
            while (hi <= mtp_mod.MAX_DEPTH) : (hi += 1) {
                step += @max(MTP_EV_TABLE_MIN_MARGINAL, 0.5 * mtpEvMarginalCostAt(self.costs, hi, self.kv_len));
                if (self.table.?.measuredMs(hi, self.bucket)) |hi_ms| {
                    if (std.math.isFinite(hi_ms) and hi_ms > 0) {
                        const hi_scaled = hi_ms * self.scale;
                        const prior_hi = mtpEvRoundCostAt(self.costs, hi, false, self.kv_len);
                        const step_scale = @min(@as(f32, 1.0), hi_scaled / prior_hi);
                        const scaled_step = @min(step * step_scale, 0.5 * hi_scaled);
                        const cap_c = hi_scaled - scaled_step;
                        if (std.math.isFinite(cap_c) and cap_c > 0 and (std.math.isNan(c) or cap_c < c)) c = cap_c;
                    }
                }
            }
        }
        return c + sync;
    }


    pub fn marginal(self: MtpCostSource, k: u32) f32 {
        if (self.scale > 0 and k >= 1) {
            return @max(self.roundCost(k, false) - self.roundCost(k - 1, false), MTP_EV_TABLE_MIN_MARGINAL);
        }
        return mtpEvMarginalCostAt(self.costs, k, self.kv_len);
    }
};

pub const SubLap = struct {
    watch: ?io_util.Stopwatch,

    pub fn start(on: bool, io: std.Io) SubLap {
        return .{ .watch = if (on) io_util.Stopwatch.init(io) else null };
    }

    pub fn read(self: SubLap) ?u64 {
        return if (self.watch) |w| w.read() else null;
    }

    pub fn stop(self: SubLap, trace: *MtpTrace, sub: MtpTrace.Sub) void {
        if (self.read()) |ns| trace.addSub(sub, ns);
    }
};

/// Extension dry-spell gate constants: after MTP_EXT_DRY_ROUNDS
/// consecutive extension-CONSIDERED rounds whose confidence gate never
/// cleared, consideration collapses to single-chunk for
/// MTP_EXT_DRY_COOLDOWN rounds, then re-opens for a fresh trial.
/// Rationale (2026-07-22, post-round-pipelining sweep): a two-chunk
/// round pays a REAL mid-pipeline cost the EV surface can't see — the
/// chunk-A boundary sync fires ~0.3 ms after the pre-draft dispatch, so
/// it blocks on the still-running head chain + confidence graphs
/// (measured sync 0.5-3.7 ms/round at ext_rate 0.00; EV default lost
/// 3-6 tok/s at 0.5K to fixed depths from this tax alone). The gate is
/// fed by the REALIZED extension rate, never by priors — the war-story
/// failure mode (docs/gotchas/engine-mlx.md, ext_rounds=0 on echo) was
/// a prior-fed expected-gain gate blocking the FIRST trial; this one
/// guarantees a fresh 16-round trial every 48 rounds, and a single
/// extension firing resets the streak entirely. Worst-case waste on a
/// permanently-dry workload: a third of rounds pay the sync. The
/// cooldown is deliberately SHORT relative to a typical request (a
/// 160-token echo ≈ 70 rounds): a 64-round blackout swallowed the whole
/// echoing stretch after a dry preamble and re-created the very
/// ext_rounds=0 regression this design avoids (caught by
/// tests/test_mtp_equivalence.sh).
pub const MTP_EXT_DRY_ROUNDS: u32 = 16;

pub const MTP_EXT_DRY_COOLDOWN: u32 = 32;

/// Floor for the cost-aware dry threshold. Even the most expensive sync
/// tolerates this many dry considered rounds before a cooldown, so the
/// worst-case fresh-trial cadence (MTP_EXT_DRY_MIN + MTP_EXT_DRY_COOLDOWN)
/// still fits inside a typical echo stretch (~70 rounds) — the horizon is
/// never closed regardless of measured cost.
pub const MTP_EXT_DRY_MIN: u32 = 3;

/// Tolerated cumulative chunk-A sync per dry exploration burst, expressed
/// as a fraction of one round. The cost-aware threshold is
/// SYNC_BUDGET / (sync_ms/round_ms): a costlier sync backs off sooner, a
/// near-free one keeps the full MTP_EXT_DRY_ROUNDS budget. Calibrated so
/// the measured 8K operating point (sync ~2.4 ms of a ~45 ms round,
/// frac ~0.053) lands near a ~15% exploration duty (threshold ~6, cooldown
/// 32) — matching oMLX's duty-bounded probing.
pub const MTP_EXT_SYNC_BUDGET: f32 = 0.30;

/// EMA weight for the live round/sync cost EMAs. Slower than the
/// acceptance EMA (cost drifts with context/thermal, not content) and
/// paired with the seed-on-first-sample rule so warmup fills them cleanly.
pub const MTP_EV_COST_BETA: f32 = 0.10;

/// The worse regime still runs one round in this many (at least) so its
/// EMAs keep tracking the live workload (context grows, thermals move).
pub const MTP_REGIME_EXPLORE_PERIOD: u32 = 8;

/// Exploration drag the period is sized to: a shape G worse than the
/// other, run once in G/DRAG rounds, costs ~DRAG of throughput. M4 base
/// measured two-chunk 26% worse; at 1-in-8 that was a 2% structural
/// drag that kept cap 5 from cap-4 parity (52.3 vs 54.6).
pub const MTP_REGIME_EXPLORE_DRAG: f32 = 0.01;

pub const MTP_REGIME_EXPLORE_PERIOD_MAX: u32 = 128;

/// A trial is a BLOCK of consecutive rounds: the first is the transition
/// (unobserved), the second is the steady-state measurement.
pub const MTP_REGIME_EXPLORE_BLOCK: u32 = 2;

/// The minority shape is measured from interleaved rounds and reads a
/// few percent slow (M4 Max 27B @16k: two-chunk 13.4 ms/tok interleaved
/// vs 13.0 homogeneous), so a throttle needs a margin the noise cannot
/// cross; the M4 base loss it exists for is 21%.
pub const MTP_REGIME_MARGIN: f32 = @floatCast(spec_cost_gate.DEFAULT_MARGIN);

/// Rounds each shape is measured over before a verdict: a round's tokens run 1..m+1, so a
/// shape judged on one round is judged on its acceptance luck.
pub const MTP_REGIME_MIN_SAMPLES: u32 = 4;

/// A round worse than serial by less than this is a tie.
pub const MTP_ADAPTIVE_MARGIN: f32 = @floatCast(spec_cost_gate.DEFAULT_MARGIN);

/// Serial ticks one probe runs; `MTP_ADAPTIVE_PROBE_WARM` of them are discarded.
pub const MTP_ADAPTIVE_PROBE_TOKENS: u32 = 8;

pub const MTP_ADAPTIVE_PROBE_WARM: u32 = 2;

/// KV below which the switch does not exist: no vote, no probe. Rounds lose to serial from
/// the 32-64k bucket up; below that the probes cost more than a switch could buy.
pub const MTP_ADAPTIVE_MIN_KV: u32 = 32768;

test "decode clocks: an interval the scheduler's loop ran other work in is no sample, for the round clock and the serial cell" {
    var gen: Generator = undefined;
    gen.timer = io_util.Stopwatch.init(testing.io);
    gen.work_epoch = 3;
    gen.epoch_moved = false;
    gen.mtp_regime_clock = .{};
    gen.mtp_serial_clock = .{};
    gen.mtp_serial_warm = 0;
    gen.spec_round_prev_width = 2;
    // The first round times itself; the one after it reads the wall since. A tick in the same epoch changes nothing.
    try testing.expectEqual(@as(f32, 7.5), mtpRegimeWallMs(&gen, 7.5));
    gen.enterEpoch(3);
    try testing.expect(mtpRegimeWallMs(&gen, 1e9) < 1e9);
    try testing.expectEqual(@as(?u32, 2), gen.spec_round_prev_width);
    // The loop ran a prefill chunk: the round times itself again and is a transition.
    gen.enterEpoch(4);
    try testing.expectEqual(@as(f32, 9.25), mtpRegimeWallMs(&gen, 9.25));
    try testing.expectEqual(@as(?u32, null), gen.spec_round_prev_width);
    try testing.expect(mtpRegimeWallMs(&gen, 1e9) < 1e9);
    // A round outside the cost table restarts the clock inside an epoch, and leaves it stopped across a move.
    mtpRoundUntimed(&gen);
    try testing.expect(gen.mtp_regime_clock.running);
    gen.enterEpoch(5);
    mtpRoundUntimed(&gen);
    try testing.expect(!gen.mtp_regime_clock.running);

    try testing.expectEqual(@as(?f32, null), mtpSerialWallMs(&gen));
    try testing.expect(mtpSerialWallMs(&gen) != null);
    // The serial block's warm-up starts again after the chunk.
    gen.mtp_serial_warm = 2;
    gen.enterEpoch(6);
    try testing.expectEqual(@as(?f32, null), mtpSerialWallMs(&gen));
    try testing.expectEqual(@as(u32, 0), gen.mtp_serial_warm);
}

test "mtpRoundEndObserve suppresses regime and price samples on the first round after an epoch move and resumes cleanly" {
    try @import("test_note.zig").needArchs(&.{"qwen4"});
    var xfm: @import("trunk.zig").Trunk = undefined;
    xfm.config = model_mod.ModelConfig{ .model_type = "qwen4_exp" };
    xfm.arch_state = .{};
    xfm.spec = .{ .round_cost = .{ .layout = .long } };
    var cache = try @import("trunk.zig").KVCache.init(testing.allocator, 0);
    defer cache.deinit();
    var moe_off: usize = 512;

    var gen: Generator = undefined;
    gen.xfm = &xfm;
    gen.ctx = .{ .cache = &cache, .moe_seq_offset = &moe_off, .ssm_entries = null, .capture_hidden = null, .vision_embeddings = null };
    gen.prompt_ids_owned = &.{};
    gen.generated_ids = .empty;
    gen.timer = io_util.Stopwatch.init(testing.io);
    gen.work_epoch = 3;
    gen.epoch_moved = false;
    gen.mtp_planner_width = null;
    gen.mtp_serial_clock = .{};
    gen.mtp_serial_warm = 0;
    gen.mtp_regime_clock = .{};
    gen.mtp_regime = .{};
    gen.mtp_price = .{};
    gen.mtp_round_log = .{};
    gen.mtp_ev_rounds = MTP_EV_WARMUP_ROUNDS + 1;
    gen.spec_cost_solo = true;
    gen.model_has_mtp = true;
    gen.spec_round_prev_two_chunk = false;
    gen.spec_round_prev_two_chunk2 = false;
    gen.spec_round_prev_width = 2;
    gen.spec_round_prev_width2 = 2;

    // Warm baseline round in epoch 3.
    mtpRoundEndObserve(&gen, 2, 3, false, 2, false, 10.0);
    try testing.expectEqual(@as(u32, 1), gen.mtp_regime.one_n);
    try testing.expectEqual(@as(u32, 1), gen.mtp_price.filled);

    // An epoch move (e.g. async prefill chunk) precedes the next round: its 500 ms tail must not poison regime or price.
    gen.enterEpoch(4);
    mtpRoundEndObserve(&gen, 2, 3, false, 2, false, 500.0);
    try testing.expectEqual(@as(u32, 1), gen.mtp_regime.one_n);
    try testing.expectEqual(@as(u32, 1), gen.mtp_price.filled);

    // The next round in the same epoch resumes observing cleanly (wait one clock tick so lap() > 0).
    while (gen.timer.read() == gen.mtp_regime_clock.at_ns) {}
    gen.enterEpoch(4);
    mtpRoundEndObserve(&gen, 2, 3, false, 2, false, 12.0);
    try testing.expectEqual(@as(u32, 2), gen.mtp_regime.one_n);
    try testing.expectEqual(@as(u32, 2), gen.mtp_price.filled);
}

test "mtpNextDepth: adaptive depth policy transitions" {
    const configured: u32 = 3;
    // Hot at configured depth: stay.
    try testing.expectEqual(@as(u32, 3), mtpNextDepth(3, configured, 0.9));
    // Sagging at depth > 1: step down (one level at a time). The demote
    // floor is 0.40 under capture-based rollback (a rejected draft costs
    // only its own head pass, not a trunk re-forward).
    try testing.expectEqual(@as(u32, 2), mtpNextDepth(3, configured, 0.35));
    try testing.expectEqual(@as(u32, 1), mtpNextDepth(2, configured, 0.30));
    // Mid-band (0.40..0.60): hold.
    try testing.expectEqual(@as(u32, 3), mtpNextDepth(3, configured, 0.48));
    try testing.expectEqual(@as(u32, 2), mtpNextDepth(2, configured, 0.55));
    try testing.expectEqual(@as(u32, 1), mtpNextDepth(1, configured, 0.55));
    // Hot below configured depth: promote (band top is 0.60).
    try testing.expectEqual(@as(u32, 2), mtpNextDepth(1, configured, 0.73));
    try testing.expectEqual(@as(u32, 3), mtpNextDepth(2, configured, 0.70));
    // Never exceeds configured.
    try testing.expectEqual(@as(u32, 3), mtpNextDepth(3, configured, 0.99));
    // Depth 1 at 0.40: speculation still pays (~+27% over AR at current
    // round costs — the disable floor sits at the measured breakeven, not
    // at "acceptance feels low"). The old 0.50 floor DISABLED here and
    // cratered the oQ4e 16K/32K ladder cells to bare AR (24-26 tok/s).
    try testing.expectEqual(@as(u32, 1), mtpNextDepth(1, configured, 0.40));
    // Depth 1 below the true breakeven (+margin): disable (0).
    try testing.expectEqual(@as(u32, 0), mtpNextDepth(1, configured, 0.15));
    // Demote-before-disable: a terrible rate at depth 2 still goes through 1.
    try testing.expectEqual(@as(u32, 1), mtpNextDepth(2, configured, 0.10));
}

test "mtpDepthDecision: confidence gates on disable, promote, cooldown" {
    const W = MTP_DEPTH_WINDOW;
    // Disable needs a FULL window of evidence; small samples hold at depth 1.
    try testing.expectEqual(@as(u32, 1), mtpDepthDecision(1, 3, 0.15, 5, false));
    try testing.expectEqual(@as(u32, 1), mtpDepthDecision(1, 3, 0.15, W - 1, false));
    try testing.expectEqual(@as(u32, 0), mtpDepthDecision(1, 3, 0.15, W, false));
    // Rates the old 0.50 floor killed keep speculating at any window size.
    try testing.expectEqual(@as(u32, 1), mtpDepthDecision(1, 3, 0.40, W, false));
    // Promote needs >= 8 rounds AND no active cooldown.
    try testing.expectEqual(@as(u32, 1), mtpDepthDecision(1, 3, 0.95, 7, false));
    try testing.expectEqual(@as(u32, 2), mtpDepthDecision(1, 3, 0.95, 8, false));
    try testing.expectEqual(@as(u32, 1), mtpDepthDecision(1, 3, 0.95, 8, true));
    // Demote reacts on a small sample, even during cooldown.
    try testing.expectEqual(@as(u32, 1), mtpDepthDecision(2, 3, 0.30, 5, true));
}

test "mtpDepthCapFor: auto cap follows the selected cost surface; explicit always wins" {
    const calibrated = MtpCostSurface{ .calibrated = true };
    // 0 = auto (--mtp-max-depth not passed).
    // .generic's auto cap is per-silicon, so the chip must be injected here
    // or the assertion is a property of whichever Mac runs the suite.
    try testing.expectEqual(MTP_ADAPTIVE_DEFAULT_CAP, mtpDepthCapResolved(0, true, .generic, "Apple M4 Max"));
    try testing.expectEqual(@as(u32, 6), mtpDepthCapResolved(0, true, .generic, ""));
    try testing.expectEqual(@as(u32, 4), mtpDepthCapResolved(0, true, .generic, "Apple M1 Pro"));
    try testing.expectEqual(@as(u32, 6), mtpDepthCapResolved(0, true, .generic, "Apple M5 Max"));
    // An explicit depth still outranks the table on a measured chip.
    try testing.expectEqual(@as(u32, 8), mtpDepthCapResolved(8, true, .generic, "Apple M1 Pro"));
    try testing.expectEqual(mtp_mod.DEFAULT_DEPTH, mtpDepthCapResolved(0, false, .generic, "Apple M1 Pro"));
    // A calibrated surface bypasses the cold-start chip cap and keeps MTP_ADAPTIVE_DEFAULT_CAP.
    try testing.expectEqual(MTP_ADAPTIVE_DEFAULT_CAP, mtpDepthCapResolved(0, true, calibrated, "Apple M1 Pro"));
    try testing.expectEqual(MTP_ADAPTIVE_DEFAULT_CAP, mtpDepthCapForSurface(0, true, calibrated));
    try testing.expectEqual(@as(u32, 6), mtpDepthCapForSurface(0, true, calibrated));
    for ([_]MtpCostSurface{ .generic, calibrated }) |surface| {
        try testing.expectEqual(mtp_mod.DEFAULT_DEPTH, mtpDepthCapForSurface(0, false, surface));
    }
    // Explicit values ignore both controller mode and surface, and remain clamped to [1, MAX_DEPTH].
    try testing.expectEqual(@as(u32, 5), mtpDepthCapForSurface(5, true, .generic));
    try testing.expectEqual(@as(u32, 5), mtpDepthCapForSurface(5, false, calibrated));
    try testing.expectEqual(@as(u32, 7), mtpDepthCapForSurface(7, true, .generic));
    try testing.expectEqual(@as(u32, 8), mtpDepthCapForSurface(8, true, .generic));
    try testing.expectEqual(@as(u32, 2), mtpDepthCapForSurface(2, true, calibrated));
    try testing.expectEqual(mtp_mod.MAX_DEPTH, mtpDepthCapForSurface(12, true, .generic));
}

test "mtpFloorDisableObserve: extension misses do not poison depth one" {
    const W = MTP_DEPTH_WINDOW;
    var drafted: [W]u8 = @splat(0);
    var accepted: [W]u8 = @splat(0);
    var idx: u32 = 0;

    var rate: ?f32 = null;
    for (0..W) |_| {
        // An eight-wide extension accepted its first draft but no later one.
        rate = mtpFloorDisableObserve(&drafted, &accepted, &idx, 1, 8, 1);
    }
    try testing.expectApproxEqAbs(@as(f32, 1.0), rate.?, 1e-5);
    for (drafted) |sample| try testing.expectEqual(@as(u8, 1), sample);

    drafted = @splat(0);
    accepted = @splat(0);
    idx = 0;
    for (0..W) |i| {
        rate = mtpFloorDisableObserve(
            &drafted,
            &accepted,
            &idx,
            1,
            8,
            @intFromBool(i % 2 == 0),
        );
    }
    try testing.expectApproxEqAbs(@as(f32, 0.5), rate.?, 1e-5);
    // A 50% depth-one window is comfortably above the breakeven floor —
    // this rate must never disable (the old 0.50 floor sat exactly here).
    try testing.expect(!(rate.? < MTP_DISABLE_BELOW));
}

test "mtpFloorDisableObserve: disable needs 16 fresh failures at base depth one" {
    const W = MTP_DEPTH_WINDOW;
    var drafted: [W]u8 = @splat(0);
    var accepted: [W]u8 = @splat(0);
    var idx: u32 = 0;

    // Fifteen depth-one failures are insufficient.
    for (0..W - 1) |_| {
        try testing.expectEqual(
            @as(?f32, null),
            mtpFloorDisableObserve(&drafted, &accepted, &idx, 1, 1, 0),
        );
    }
    // A wider base round invalidates that probation window.
    try testing.expectEqual(
        @as(?f32, null),
        mtpFloorDisableObserve(&drafted, &accepted, &idx, 2, 4, 0),
    );
    try testing.expectEqual(@as(u32, 0), idx);

    // It takes another complete run of depth-one failures to produce a rate.
    for (0..W - 1) |_| {
        try testing.expectEqual(
            @as(?f32, null),
            mtpFloorDisableObserve(&drafted, &accepted, &idx, 1, 1, 0),
        );
    }
    const rate = mtpFloorDisableObserve(&drafted, &accepted, &idx, 1, 1, 0);
    try testing.expectApproxEqAbs(@as(f32, 0.0), rate.?, 1e-5);
}

test "mtpEvExpectedTokens: 1 + sum of acceptance chain products" {
    const a = [_]f32{ 0.5, 0.5, 0.5 };
    try testing.expectApproxEqAbs(@as(f32, 1.5), mtpEvExpectedTokens(&a, 1), 1e-5);
    try testing.expectApproxEqAbs(@as(f32, 1.75), mtpEvExpectedTokens(&a, 2), 1e-5);
    try testing.expectApproxEqAbs(@as(f32, 1.875), mtpEvExpectedTokens(&a, 3), 1e-5);
    // Zero acceptance: every round still commits exactly the t1 bonus token.
    const z = [_]f32{ 0.0, 0.0 };
    try testing.expectApproxEqAbs(@as(f32, 1.0), mtpEvExpectedTokens(&z, 2), 1e-5);
}

test "mtpEvRoundCost: piecewise marginals (flat verify region, then the GDN width ramp)" {
    const costs = MtpEvCosts{ .draft = 0.10, .per_pos_lo = 0.09, .per_pos_hi = 0.22, .flat_max = 3, .sync = 0.02 };
    try testing.expectApproxEqAbs(@as(f32, 1.19), mtpEvRoundCost(costs, 1, false), 1e-5);
    try testing.expectApproxEqAbs(@as(f32, 1.57), mtpEvRoundCost(costs, 3, false), 1e-5);
    try testing.expectApproxEqAbs(@as(f32, 1.59), mtpEvRoundCost(costs, 3, true), 1e-5);
    // Positions 4+ pay the ramp: +0.32 each instead of +0.19.
    try testing.expectApproxEqAbs(@as(f32, 2.21), mtpEvRoundCost(costs, 5, false), 1e-5);
    try testing.expectApproxEqAbs(@as(f32, 0.19), mtpEvMarginalCost(costs, 3), 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 0.32), mtpEvMarginalCost(costs, 4), 1e-6);
}

test "mtpEvPlanFor: mid-decay acceptance picks a shallow base and a confidence-gated extension" {
    const costs = MtpEvCosts{ .draft = 0.10, .per_pos_lo = 0.09, .per_pos_hi = 0.22, .flat_max = 3, .sync = 0.02 };
    // Conditional acceptance decays: unconditional EV peaks at m=2, but the
    // marginal chain CONDITIONAL on chunk A landing stays profitable through
    // the flat verify region — the "draft deeper on easy stretches" shape.
    const a = [_]f32{ 0.7, 0.6, 0.55, 0.5, 0.45, 0.42, 0.4, 0.38 };
    const plan = mtpEvPlanFor(&a, 8, costs, 8);
    try testing.expectEqual(@as(u32, 2), plan.m_lo);
    try testing.expectEqual(@as(u32, 3), plan.m_hi);
    // tau = r(m_lo)*t_ext/S = 1.5362*0.19/0.55 = 0.5307 -> ln = -0.6335.
    try testing.expectApproxEqAbs(@as(f32, -0.6335), plan.tau_ln, 5e-3);
}

test "mtpEvPlanFor: hot flat acceptance rides the flat region and extends into the ramp on confidence" {
    const costs = MtpEvCosts{ .draft = 0.10, .per_pos_lo = 0.09, .per_pos_hi = 0.22, .flat_max = 3, .sync = 0.02 };
    const a = [_]f32{ 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9 };
    const plan = mtpEvPlanFor(&a, 8, costs, 8);
    // Static optimum m=3 (r=2.1904); ramp positions 4..6 pay only under full
    // confidence (0.9^k chain vs r*0.32 = 0.70 threshold).
    try testing.expectEqual(@as(u32, 3), plan.m_lo);
    try testing.expectEqual(@as(u32, 6), plan.m_hi);
    // tau = 2.1904*0.96/2.439 = 0.8621 -> ln = -0.1484.
    try testing.expectApproxEqAbs(@as(f32, -0.1484), plan.tau_ln, 5e-3);
}

test "mtpEvPlanFor: a stale-cold EMA one past m_lo cannot close the horizon permanently" {
    // a[1] is observable ONLY when extension fires (at m=1 rounds it never
    // updates), so a value dragged down under an old workload must not be
    // able to lock the horizon shut — the live regression was ext_rounds=0
    // on the equivalence echo after refit #3's honest marginals. When the
    // base pays, one extension position stays reachable at the clamped
    // exploration tau; realized extensions then re-observe a[1] honestly.
    const costs = MTP_EV_DEFAULT_COSTS;
    const a = [_]f32{ 0.75, 0.28, 0.85, 0.85, 0.85, 0.85, 0.85, 0.85 };
    const plan = mtpEvPlanFor(&a, 8, costs, 8);
    try testing.expectEqual(@as(u32, 1), plan.m_lo);
    try testing.expectEqual(@as(u32, 2), plan.m_hi);
    // tau clamps to TAU_MAX: only near-perfect-confidence rounds extend.
    try testing.expectApproxEqAbs(@log(MTP_EV_TAU_MAX), plan.tau_ln, 1e-6);
}

test "mtpEvPlanFor: cold acceptance collapses to depth 1, single chunk" {
    const costs = MtpEvCosts{ .draft = 0.10, .per_pos_lo = 0.09, .per_pos_hi = 0.22, .flat_max = 3, .sync = 0.02 };
    const a = [_]f32{ 0.2, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1 };
    const plan = mtpEvPlanFor(&a, 8, costs, 8);
    try testing.expectEqual(@as(u32, 1), plan.m_lo);
    try testing.expectEqual(@as(u32, 1), plan.m_hi);
}

test "mtpEvPlanFor: m_lo_max damps the climb without killing the extension horizon" {
    const costs = MtpEvCosts{ .draft = 0.10, .per_pos_lo = 0.09, .per_pos_hi = 0.22, .flat_max = 3, .sync = 0.02 };
    const a = [_]f32{ 0.7, 0.6, 0.55, 0.5, 0.45, 0.42, 0.4, 0.38 };
    // Same EMAs as the mid-decay case, but the controller may only raise the
    // base one step (hysteresis): m_lo caps at 1 while m_hi stays deeper.
    const plan = mtpEvPlanFor(&a, 8, costs, 1);
    try testing.expectEqual(@as(u32, 1), plan.m_lo);
    try testing.expectEqual(@as(u32, 3), plan.m_hi);
    try testing.expect(plan.tau_ln < 0.0);
}

test "mtpEvPlanFor: unobserved deep indices at the prior still open the extension horizon (exploration)" {
    const costs = MtpEvCosts{ .draft = 0.10, .per_pos_lo = 0.09, .per_pos_hi = 0.22, .flat_max = 3, .sync = 0.02 };
    // The echo shape after warmup: shallow indices observed hot, deep indices
    // never reached (still at MTP_EV_PRIOR). The horizon must open past m_lo
    // so extension can get its first trial — this is the live ext_rounds=0
    // regression (a prior at the measured average sat razor-under the ramp
    // break-even of ~0.78 and extension never fired on pure echo).
    const p = MTP_EV_PRIOR;
    const a = [_]f32{ 0.97, 0.97, p, p, p, p, p };
    const plan = mtpEvPlanFor(&a, 7, costs, 8);
    try testing.expectEqual(@as(u32, 3), plan.m_lo);
    try testing.expect(plan.m_hi > plan.m_lo);
    // tau = r(3)*0.32/0.85 = 0.8898 -> ln = -0.1168 (under the 0.95 clamp).
    try testing.expectApproxEqAbs(@as(f32, -0.1168), plan.tau_ln, 5e-3);
}

test "mtpRegime: the worse shape runs as a scheduled trial block, unmeasured runs as planned" {
    const measure = struct {
        fn shape(r: *MtpRegime, two_chunk: bool, ms: f32, tok: f32) void {
            for (0..MTP_REGIME_MIN_SAMPLES) |_| mtpRegimeObserve(r, two_chunk, 4, ms, tok);
        }
    };
    var r = MtpRegime{};
    // Unseeded: the plan stands (two-chunk measures itself); once two-chunk
    // is measured, an unmeasured single is forced AT ONCE. The first round
    // of a shape is its transition and is not observed.
    try testing.expect(mtpRegimeTwoChunkWorse(r) == null);
    try testing.expect(mtpRegimeForce(&r, 1) == null);
    measure.shape(&r, true, 129.0, 5.65); // first round counts
    try testing.expect(mtpRegimeForce(&r, 2) == false);
    // M4 base echo (measured): two-chunk 22.83 vs single 18.11 ms/tok = 26%
    // worse, so a 2-round trial block recurs every 53 rounds (1% drag). The
    // single's first round is a transition (dropped), the next ones measure.
    mtpRegimeObserve(&r, false, 4, 90.5, 5.0);
    try testing.expect(mtpRegimeForce(&r, 3) == false);
    measure.shape(&r, false, 90.5, 5.0);
    try testing.expect(mtpRegimeTwoChunkWorse(r).?);
    try testing.expectEqual(@as(u32, 53), mtpRegimeExplorePeriod(r));
    try testing.expect(mtpRegimeForce(&r, 14) == false); // verdict forms: next trial at 67
    try testing.expect(mtpRegimeForce(&r, 66) == false);
    try testing.expect(mtpRegimeForce(&r, 67) == null); // block
    try testing.expect(mtpRegimeForce(&r, 68) == null);
    try testing.expect(mtpRegimeForce(&r, 69) == false); // and not a third
    try testing.expectEqual(@as(u32, 69 + 53), r.next_trial);
    try testing.expectEqual(@as(u32, 14), r.verdict_round);
    try testing.expectEqual(@as(u32, 1), r.trials);
    // Asked twice for the same round (pre-draft + entry): same answer, no
    // schedule drift.
    try testing.expect(mtpRegimeForce(&r, 122) == null);
    try testing.expect(mtpRegimeForce(&r, 122) == null);
    try testing.expectEqual(@as(u32, 2), r.trials);
    try testing.expectEqual(@as(u32, 124 + 53), r.next_trial);
    // Two-chunk 64 ms for 6 (10.7) against single 56 for 4.96 (11.3):
    // two-chunk runs every round and a single-chunk block is scheduled once
    // per period to keep the other regime's EMA alive.
    var m = MtpRegime{};
    measure.shape(&m, true, 64.0, 6.0);
    mtpRegimeObserve(&m, false, 4, 56.0, 4.96);
    measure.shape(&m, false, 56.0, 4.96);
    try testing.expect(!mtpRegimeTwoChunkWorse(m).?);
    try testing.expectEqual(@as(u32, 12), mtpRegimeExplorePeriod(m)); // 5.8% gap
    try testing.expect(mtpRegimeForce(&m, 5) == null); // verdict forms: next trial at 17
    try testing.expect(mtpRegimeForce(&m, 16) == null);
    try testing.expect(mtpRegimeForce(&m, 17) == false);
    try testing.expect(mtpRegimeForce(&m, 18) == false);
    try testing.expect(mtpRegimeForce(&m, 19) == null);
    // M4 Max 27B @16k: 13.4 vs 12.95 ms/tok is inside the margin — the plan
    // stands (two-chunk measured +3.7% at arm level).
    var n = MtpRegime{};
    measure.shape(&n, true, 80.4, 6.0);
    mtpRegimeObserve(&n, false, 4, 64.75, 5.0);
    measure.shape(&n, false, 64.75, 5.0);
    try testing.expect(!mtpRegimeTwoChunkWorse(n).?);
    // Hysteresis (M1 Pro 9B v5.2): a standing "worse" at 26.4 vs 23.8 does
    // not flip when the post-block single reads 25.3 (ratio 1.04, inside the
    // margin); it flips only once two-chunk is at or below single.
    var h = MtpRegime{ .two_ms = 26.4, .two_tok = 1.0, .two_m = 4, .two_n = 4, .one_ms = 25.3, .one_tok = 1.0, .one_m = 4, .one_n = 4 };
    try testing.expect(mtpRegimeVerdict(h, true).?);
    try testing.expect(!mtpRegimeVerdict(h, null).?);
    h.one_ms = 26.5;
    try testing.expect(!mtpRegimeVerdict(h, true).?);
}

test "mtpRegime: a simulated round loop reaches BOTH shapes, and the worse one keeps being re-tried" {
    // Live 2026-08-22 (M4 base): v2's "try the unmeasured single shape at
    // once" rule compared one_m against a two_m that only a two-chunk round
    // can set, so it forced single-chunk forever — caps 5/6 reported cap-4
    // numbers with ext_rounds=0 and no verdict line, which reads as a PASS
    // on an echo workload. v4's `idx % period` gate then ran trial chains
    // because the block's own observation moved the period (14 of 72 rounds
    // as trials against 7). The gate is driven here exactly as mtpRoundPlan
    // drives it: ask, run that shape, feed the observation.
    const Sim = struct {
        fn run(two_ms: f32, one_ms: f32, rounds: u32) struct { two: u32, one: u32 } {
            var r = MtpRegime{};
            var two: u32 = 0;
            var one: u32 = 0;
            var i: u32 = 0;
            while (i < rounds) : (i += 1) {
                // The plan always offers two-chunk (pure echo); the gate decides.
                const two_chunk = mtpRegimeForce(&r, i) orelse true;
                if (two_chunk) two += 1 else one += 1;
                mtpRegimeObserve(&r, two_chunk, 4, if (two_chunk) two_ms else one_ms, if (two_chunk) 6.0 else 5.0);
            }
            return .{ .two = two, .one = one };
        }
    };
    // M4 base: two-chunk 26% worse. Pre-verdict 4 rounds, then 2-round
    // blocks every 53: 4 + 2*3 = 10 two-chunk rounds in 200, not 20.
    const worse = Sim.run(129.0, 90.5, 200);
    try testing.expect(worse.one > 185);
    try testing.expect(worse.two >= 6 and worse.two <= 12);
    // M4 Max: two-chunk better (5.8% gap): 2-round single blocks every 12.
    const better = Sim.run(64.0, 56.0, 200);
    try testing.expect(better.two > 160);
    try testing.expect(better.one >= 25 and better.one <= 40);
}

test "mtpRegime: one all-rejected round cannot set the verdict" {
    // A request's first two-chunk round (Flash-Next @204k, depth 6) emitted 1 token in 61.19 ms and
    // its first single round 3 in 33.09 ms; alone they read 61.2 vs 11.0 ms/tok. Pooled over the
    // rounds that follow, two-chunk is the cheaper shape (14.3 vs 14.9 ms/tok).
    var r = MtpRegime{};
    mtpRegimeObserve(&r, true, 1, 61.19, 1.0);
    mtpRegimeObserve(&r, false, 1, 33.0, 3.0); // transition
    mtpRegimeObserve(&r, false, 1, 33.09, 3.0);
    try testing.expect(mtpRegimeTwoChunkWorse(r) == null);
    for ([_]f32{ 34.0, 33.0, 34.0 }) |ms| mtpRegimeObserve(&r, false, 1, ms, 2.0);
    mtpRegimeObserve(&r, true, 1, 40.0, 4.0); // transition
    for ([_]f32{ 42.0, 40.0, 43.0 }) |ms| mtpRegimeObserve(&r, true, 1, ms, 4.0);
    try testing.expect(!mtpRegimeTwoChunkWorse(r).?);
}

test "mtpRegime: a shape is measured over MTP_REGIME_MIN_SAMPLES rounds before it is judged" {
    const n = MTP_REGIME_MIN_SAMPLES;
    var r = MtpRegime{};
    var i: u32 = 0;
    // The planned shape (two-chunk) runs until it has its samples, then single-chunk does:
    // its first round is the transition, the next n are its samples.
    while (i < n) : (i += 1) {
        try testing.expect(mtpRegimeForce(&r, i) == null);
        mtpRegimeObserve(&r, true, 4, 60.0, 3.0);
    }
    while (i < 2 * n + 1) : (i += 1) {
        try testing.expect(mtpRegimeForce(&r, i) == false);
        mtpRegimeObserve(&r, false, 4, 45.0, 2.0);
    }
    try testing.expect(!mtpRegimeTwoChunkWorse(r).?);
    try testing.expect(mtpRegimeForce(&r, i) == null);
    // A new base depth starts both shapes over.
    mtpRegimeObserve(&r, true, 5, 70.0, 4.0); // transition
    mtpRegimeObserve(&r, true, 5, 70.0, 4.0);
    try testing.expect(mtpRegimeTwoChunkWorse(r) == null);
    try testing.expect(mtpRegimeForce(&r, i + 1) == null);
}

test "mtpRegime: rounds with random acceptance run the cheaper shape most of the time" {
    // Per-round tokens are the draft chain's accepted prefix + 1 (per-draft acceptance 0.6): a
    // single-chunk round drafts 1, a two-chunk round 2, and two-chunk costs 15% less per token.
    const p: f32 = 0.6;
    const one_ms: f32 = 30.0;
    const two_ms: f32 = 0.85 * one_ms * (1.0 + p + p * p) / (1.0 + p);
    var two_rounds: u32 = 0;
    var rounds: u32 = 0;
    var seed: u64 = 0;
    while (seed < 64) : (seed += 1) {
        var prng = std.Random.DefaultPrng.init(seed);
        const rand = prng.random();
        var r = MtpRegime{};
        var i: u32 = 0;
        while (i < 300) : (i += 1) {
            const two_chunk = mtpRegimeForce(&r, i) orelse true;
            const drafts: u32 = if (two_chunk) 2 else 1;
            var tokens: f32 = 1.0;
            var d: u32 = 0;
            while (d < drafts and rand.float(f32) < p) : (d += 1) tokens += 1.0;
            if (two_chunk) two_rounds += 1;
            rounds += 1;
            mtpRegimeObserve(&r, two_chunk, 1, if (two_chunk) two_ms else one_ms, tokens);
        }
    }
    try testing.expect(@as(f32, @floatFromInt(two_rounds)) > 0.72 * @as(f32, @floatFromInt(rounds)));
}

test "MtpCostSource: a measured cliff stops the plan where the fitted surface would extend" {
    // M1 Pro 27B: depth 4 -> 5 is a +43% round. The fitted surface prices
    // position 5 at 0.26 floor units and extends; the table has measured
    // it. Same acceptance, same cap, two answers.
    const a = [_]f32{ 0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95 };
    const prior = mtpEvPlanForAt(&a, 8, MTP_EV_DEFAULT_COSTS, 8, 10000);
    try testing.expect(prior.m_hi >= 5);
    var t = round_cost.Table{};
    for (0..round_cost.MIN_SAMPLES) |_| {
        _ = t.observe(3, 10000, 60.0, 4.0, true, false);
        _ = t.observe(4, 10000, 70.0, 5.0, true, false);
        _ = t.observe(5, 10000, 102.0, 6.0, true, false);
    }
    const src = MtpCostSource.init(MTP_EV_DEFAULT_COSTS, 10000, &t);
    try testing.expect(src.fromTable());
    // Anchored at the narrowest measured width: the two sources agree
    // there, and below it the prior's shape fills in.
    try testing.expectApproxEqAbs(mtpEvRoundCostAt(MTP_EV_DEFAULT_COSTS, 3, false, 10000), src.roundCost(3, false), 1e-4);
    try testing.expectApproxEqAbs(mtpEvRoundCostAt(MTP_EV_DEFAULT_COSTS, 2, false, 10000), src.roundCost(2, false), 1e-4);
    try testing.expect(src.marginal(5) > 2.5 * src.marginal(4));
    // Past the widest measured width the cliff's slope continues (it is
    // steeper than the prior's marginal here).
    try testing.expectApproxEqAbs(src.roundCost(5, false) + (src.roundCost(5, false) - src.roundCost(4, false)), src.roundCost(6, false), 1e-3);
    const measured = mtpEvPlanSrc(&a, 8, src, 8);
    try testing.expectEqual(@as(u32, 4), measured.m_hi);
    try testing.expect(measured.m_lo <= 4);
    // ONE sample at the cliff (untrusted) already floors the horizon.
    var t1 = round_cost.Table{};
    for (0..round_cost.MIN_SAMPLES) |_| {
        _ = t1.observe(3, 10000, 60.0, 4.0, true, false);
        _ = t1.observe(4, 10000, 70.0, 5.0, true, false);
    }
    _ = t1.observe(5, 10000, 102.0, 6.0, true, false);
    const src1 = MtpCostSource.init(MTP_EV_DEFAULT_COSTS, 10000, &t1);
    try testing.expectEqual(@as(u32, 4), mtpEvPlanSrc(&a, 8, src1, 8).m_hi);
    // ...and the trial stops asking for it (two-chunk plan, nothing owed).
    try testing.expect(mtpWidthTrialTarget(&t1, 10000, .{ .m_lo = 4, .m_hi = 5, .tau_ln = 0 }, 8, true) == null);
    // An unmeasured base is trialled only under a two-chunk plan with a settled base.
    const empty_t = round_cost.Table{};
    try testing.expect(mtpWidthTrialTarget(&empty_t, 1000, .{ .m_lo = 3, .m_hi = 3, .tau_ln = 0 }, 8, true) == null);
    try testing.expect(mtpWidthTrialTarget(&empty_t, 1000, .{ .m_lo = 3, .m_hi = 5, .tau_ln = 0 }, 8, false) == null);
    try testing.expectEqual(@as(u32, 3), mtpWidthTrialTarget(&empty_t, 1000, .{ .m_lo = 3, .m_hi = 5, .tau_ln = 0 }, 8, true).?);
    try testing.expect(mtpWidthTrialPeriod(&t1, 10000, 4) >= 100);
    // An inactive bucket with no active neighbour is the prior, verbatim.
    const empty = round_cost.Table{};
    const cold = MtpCostSource.init(MTP_EV_DEFAULT_COSTS, 10000, &empty);
    try testing.expect(!cold.fromTable());
    const cold_plan = mtpEvPlanSrc(&a, 8, cold, 8);
    try testing.expectEqual(prior.m_hi, cold_plan.m_hi);
    try testing.expectEqual(prior.m_lo, cold_plan.m_lo);
}

test "mtpWidthTrial: blocks per period, idempotent per round, period grows with the measured gap" {
    var wt = round_cost.TrialSchedule{};
    var forced: u32 = 0;
    var i: u32 = 10;
    while (i < 210) : (i += 1) {
        const f = mtpWidthTrialForce(&wt, i, 8, true);
        try testing.expectEqual(f, mtpWidthTrialForce(&wt, i, 8, true)); // asked twice, same answer
        if (f) forced += 1;
    }
    // Identity checkable from the log: forced rounds == block * trials.
    try testing.expectEqual(wt.trials * round_cost.EXPLORE_BLOCK, forced);
    try testing.expect(wt.trials >= 17 and wt.trials <= 19);
    // Unmeasured next width: default period. 10% worse: 60. 21% worse: 128.
    var t = round_cost.Table{};
    try testing.expectEqual(round_cost.EXPLORE_PERIOD_COLD, mtpWidthTrialPeriod(&t, 1000, 4));
    for (0..round_cost.MIN_SAMPLES) |_| {
        _ = t.observe(4, 1000, 40.0, 4.0, true, false);
        _ = t.observe(5, 1000, 55.0, 5.0, true, false);
    }
    try testing.expectEqual(@as(u32, 60), mtpWidthTrialPeriod(&t, 1000, 4));
    // One better-looking sample is not a period: cold until trusted.
    var u = round_cost.Table{};
    for (0..round_cost.MIN_SAMPLES) |_| _ = u.observe(4, 1000, 40.0, 4.0, true, false);
    _ = u.observe(5, 1000, 45.0, 5.0, true, false);
    try testing.expectEqual(round_cost.EXPLORE_PERIOD_COLD, mtpWidthTrialPeriod(&u, 1000, 4));
    for (0..round_cost.MIN_SAMPLES) |_| _ = t.observe(6, 1000, 80.0, 6.0, true, false);
    try testing.expectEqual(@as(u32, 128), mtpWidthTrialPeriod(&t, 1000, 5));
}

test "round_cost: a simulated round loop measures every width the chooser picks and settles under the cliff" {
    // Driven as mtpRoundPlan drives it: ask the plan (prior until the
    // bucket has two widths), run that width, feed the table with a
    // synthetic machine whose round cost is flat-ish to depth 4 and cliffs
    // at 5 (M1 Pro 27B shape). Acceptance is high, so the prior alone
    // would sit at depth 6+.
    const Machine = struct {
        fn roundMs(m: u32) f32 {
            return switch (m) {
                0 => 50.0,
                1 => 56.0,
                2 => 62.0,
                3 => 68.0,
                4 => 74.0,
                else => 74.0 + 35.0 * @as(f32, @floatFromInt(m - 4)),
            };
        }
    };
    const a = [_]f32{ 0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95 };
    var t = round_cost.Table{};
    var wt = round_cost.TrialSchedule{};
    var prev: ?u32 = null;
    var prev2: ?u32 = null;
    var prev_two = false;
    var prev_two2 = false;
    var late_wide: u32 = 0;
    var streak: u32 = 0;
    var picked: [round_cost.MAX_WIDTH + 1]u32 = @splat(0);
    var m_lo_prev: u32 = 1;
    var last_m: u32 = 0;
    var i: u32 = 10;
    while (i < 600) : (i += 1) {
        const src = MtpCostSource.init(MTP_EV_DEFAULT_COSTS, 1000, &t);
        var plan = mtpEvPlanSrc(&a, 8, src, m_lo_prev + 1);
        if (plan.m_lo == m_lo_prev) streak += 1 else streak = 0;
        if (mtpWidthTrialTarget(&t, 1000, plan, 8, streak >= 2)) |target| {
            // `t` is a default (`.legacy`) table, so this loop runs the arm-once schedule it was fitted on.
            if (mtpWidthTrialForce(&wt, i, mtpWidthTrialPeriod(&t, 1000, plan.m_lo), round_cost.schedulePeriodReread(t.layout))) plan = mtpWidthTrialPlan(target);
        }
        // Run it: a two-chunk plan extends (confidence is high), so the
        // realized width is m_hi — and, as in mtpRoundEndObserve, only a
        // single-chunk round feeds the table.
        const m = plan.m_hi;
        const two_chunk = plan.m_hi > plan.m_lo;
        picked[m] += 1;
        if (i >= 200 and m >= 5) late_wide += 1;
        last_m = m;
        const tokens: f32 = mtpEvExpectedTokens(&a, m);
        const transition = prev_two or prev_two2 or (if (prev) |p| p != m else true) or (if (prev2) |p| p != m else true);
        if (!two_chunk) _ = t.observe(m, 1000, Machine.roundMs(m), tokens, true, transition);
        prev2 = prev;
        prev = m;
        prev_two2 = prev_two;
        prev_two = two_chunk;
        m_lo_prev = plan.m_lo;
    }
    // The cliff was found from ONE sample (clearly worse: never trusted,
    // never re-trialled at the cold period) and the loop settled under it.
    try testing.expect(t.rawMs(5, 0) != null);
    try testing.expect(t.clearlyWorse(5, 4, 0));
    try testing.expect(t.measuredMs(4, 0) != null);
    try testing.expect(last_m == 4);
    try testing.expect(picked[4] > 450);
    // Before the table activates the prior extends 4 -> 5 blind every round
    // (live, the regime gate throttles that shape; the sim has no gate), so
    // the bar is the settled tail: from round 200 on, width 5 appears only
    // as scheduled re-trial blocks (three in 400 rounds at this cliff).
    try testing.expect(late_wide <= 3 * round_cost.EXPLORE_BLOCK);
    try testing.expect(picked[6] + picked[7] + picked[8] <= 4); // the prior's first rounds only
    // Identity: forced rounds == 2 * trials (each block is 2 rounds).
    try testing.expect(wt.trials >= 2);
}

test "mtpEvPlanFor: DEFAULT costs carry the post-sdpa-split surface (2026-08-15 refit #4)" {
    // Pins MTP_EV_DEFAULT_COSTS to the surface measured AFTER the hd-256
    // causal sdpa split (same-session saturated forced-depth echo sweep,
    // Jundot oQ4e 27B @8K cold reps, M4 Max: T(1)=44.6 .. T(8)=142.3 →
    // floor ≈ 38.2 ms, marginals k<=4 ≈ 0.20, k5-6 ≈ 0.36, k7-8 ≈ 0.62).
    // flat_max 4: the old hi over-priced k4 at 0.34 (measured 0.24), so
    // moderate content under-drafted it. The k>=7 third region carries the
    // plain-SIMD verify-qmm register cliff — only reachable when
    // --mtp-max-depth forces past the generic cap of 6.
    const costs = MTP_EV_DEFAULT_COSTS;
    // Hot uniform 90%: base now rides the WIDER flat region (m_lo 4, was 3
    // under refit #3), extension one step into the ramp.
    const hot = [_]f32{ 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9 };
    const hot_plan = mtpEvPlanFor(&hot, 8, costs, 8);
    try testing.expectEqual(@as(u32, 4), hot_plan.m_lo);
    try testing.expectEqual(@as(u32, 5), hot_plan.m_hi);
    try testing.expectApproxEqAbs(@as(f32, -0.0943), hot_plan.tau_ln, 5e-3);
    // Marginal 75%: base stays 3, one cheap flat extension position.
    const mid = [_]f32{ 0.75, 0.75, 0.75, 0.75, 0.75, 0.75, 0.75, 0.75 };
    const mid_plan = mtpEvPlanFor(&mid, 8, costs, 8);
    try testing.expectEqual(@as(u32, 3), mid_plan.m_lo);
    try testing.expectEqual(@as(u32, 4), mid_plan.m_hi);
    try testing.expectApproxEqAbs(@as(f32, -0.786), mid_plan.tau_ln, 5e-3);
    // The oQ4e head's measured decayed chain still plans a 2-deep base.
    const oq4e = [_]f32{ 0.78, 0.50, 0.45, 0.45, 0.45, 0.45, 0.45, 0.45 };
    const oq4e_plan = mtpEvPlanFor(&oq4e, 8, costs, 8);
    try testing.expectEqual(@as(u32, 2), oq4e_plan.m_lo);
}

test "mtpExtDryAllows: a dry streak collapses to single-chunk, cooldown expires into a fresh trial" {
    var streak: u32 = 0;
    var cooldown: u32 = 0;
    const thr = MTP_EXT_DRY_ROUNDS;
    // Considering rounds below the streak threshold stay allowed.
    var i: u32 = 0;
    while (i < thr - 1) : (i += 1) {
        try testing.expect(mtpExtDryAllows(&streak, &cooldown, thr));
        streak += 1; // caller records "considered, did not extend"
    }
    // The full dry streak trips the cooldown: consideration collapses.
    streak = thr;
    try testing.expect(!mtpExtDryAllows(&streak, &cooldown, thr));
    try testing.expectEqual(@as(u32, 0), streak);
    // Cooldown rounds stay collapsed and count down.
    var blocked: u32 = 0;
    while (!mtpExtDryAllows(&streak, &cooldown, thr)) blocked += 1;
    try testing.expectEqual(MTP_EXT_DRY_COOLDOWN - 1, blocked);
    // After the cooldown, consideration re-opens (fresh trial, streak 0).
    try testing.expectEqual(@as(u32, 0), streak);
    try testing.expect(mtpExtDryAllows(&streak, &cooldown, thr));
    // An extension firing resets the streak (caller does streak = 0) — the
    // gate never trips on workloads where extension pays.
}

test "mtpExtDryAllows: a lower cost-aware threshold trips the cooldown sooner" {
    var streak: u32 = 0;
    var cooldown: u32 = 0;
    const thr: u32 = 4; // e.g. an expensive sync throttled hard
    var i: u32 = 0;
    while (i < thr - 1) : (i += 1) {
        try testing.expect(mtpExtDryAllows(&streak, &cooldown, thr));
        streak += 1;
    }
    streak = thr;
    try testing.expect(!mtpExtDryAllows(&streak, &cooldown, thr));
    try testing.expectEqual(@as(u32, 0), streak);
    // The fresh trial still fits inside an echo stretch even at the floor.
    try testing.expect(MTP_EXT_DRY_MIN + MTP_EXT_DRY_COOLDOWN < 70);
}

test "mtpExtDryThresholdFor: cost-aware dry threshold scales inversely with the measured sync fraction" {
    // Unmeasured (either EMA still 0) keeps the fixed dry budget — no behavior
    // change until the live cost is known.
    try testing.expectEqual(MTP_EXT_DRY_ROUNDS, mtpExtDryThresholdFor(0.0, 45.0));
    try testing.expectEqual(MTP_EXT_DRY_ROUNDS, mtpExtDryThresholdFor(2.4, 0.0));
    // A near-free sync (tiny fraction) tolerates the full dry budget.
    try testing.expectEqual(MTP_EXT_DRY_ROUNDS, mtpExtDryThresholdFor(0.2, 45.0));
    // An expensive sync (large fraction) collapses toward the floor.
    try testing.expectEqual(MTP_EXT_DRY_MIN, mtpExtDryThresholdFor(9.0, 45.0));
    // Monotonic: a costlier sync never tolerates MORE dry rounds.
    try testing.expect(mtpExtDryThresholdFor(4.0, 45.0) <= mtpExtDryThresholdFor(1.0, 45.0));
    // Always bounded — never below the floor (a zero threshold would trip
    // every round and close the horizon; the fresh-trial guarantee survives
    // any cost).
    try testing.expect(mtpExtDryThresholdFor(1000.0, 45.0) >= MTP_EXT_DRY_MIN);
    // The measured 8K operating point (sync ~2.4 ms of a ~45 ms round) lands
    // in the throttled band, well below the fixed 16.
    const at_8k = mtpExtDryThresholdFor(2.4, 45.0);
    try testing.expect(at_8k >= MTP_EXT_DRY_MIN and at_8k < MTP_EXT_DRY_ROUNDS);
}

test "mtpEvPlanFor: cap 1 is a plain depth-1 round" {
    const costs = MTP_EV_DEFAULT_COSTS;
    const a = [_]f32{ 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9 };
    const plan = mtpEvPlanFor(&a, 1, costs, 8);
    try testing.expectEqual(@as(u32, 1), plan.m_lo);
    try testing.expectEqual(@as(u32, 1), plan.m_hi);
}

test "mtpEvObserve: conditional EMA updates hit accepted indices, the reject index, and nothing past it" {
    var a = [_]f32{ 0.5, 0.5, 0.5, 0.5 };
    // 3 drafted, 1 accepted: index 0 saw a success, index 1 saw the reject,
    // index 2 was never conditionally reached (no observation).
    mtpEvObserve(&a, 3, 1, 0.15);
    try testing.expectApproxEqAbs(@as(f32, 0.575), a[0], 1e-5);
    try testing.expectApproxEqAbs(@as(f32, 0.425), a[1], 1e-5);
    try testing.expectApproxEqAbs(@as(f32, 0.5), a[2], 1e-5);
    try testing.expectApproxEqAbs(@as(f32, 0.5), a[3], 1e-5);
    // Full accept: every drafted index saw a success, none saw a reject.
    var b = [_]f32{ 0.5, 0.5, 0.5, 0.5 };
    mtpEvObserve(&b, 2, 2, 0.15);
    try testing.expectApproxEqAbs(@as(f32, 0.575), b[0], 1e-5);
    try testing.expectApproxEqAbs(@as(f32, 0.575), b[1], 1e-5);
    try testing.expectApproxEqAbs(@as(f32, 0.5), b[2], 1e-5);
}

test "mtpChainLogConf: sums clamped log-confidences; NaN can never pass a gate" {
    try testing.expectApproxEqAbs(@as(f32, -0.3), mtpChainLogConf(&[_]f32{ -0.1, -0.2 }), 1e-5);
    // Positive numeric noise clamps to 0 (a log-prob is never > 0).
    try testing.expectApproxEqAbs(@as(f32, -0.1), mtpChainLogConf(&[_]f32{ 0.05, -0.1 }), 1e-5);
    // NaN -> -inf: `chain >= tau_ln` is false for every finite tau.
    const nan_chain = mtpChainLogConf(&[_]f32{ -0.1, std.math.nan(f32) });
    try testing.expect(nan_chain == -std.math.inf(f32));
    try testing.expect(!(nan_chain >= @log(@as(f32, 0.05))));
}

test "mtpAdaptiveVoteFor: a switch needs BOTH measured prices past the margin" {
    const margin = MTP_ADAPTIVE_MARGIN;
    try testing.expectEqual(MtpAdaptiveVote.serial, mtpAdaptiveVoteFor(12.0, 12.0, 10.0, margin));
    // Either price inside the bar keeps speculation.
    try testing.expectEqual(MtpAdaptiveVote.mtp, mtpAdaptiveVoteFor(12.0, 9.0, 10.0, margin));
    try testing.expectEqual(MtpAdaptiveVote.mtp, mtpAdaptiveVoteFor(9.0, 12.0, 10.0, margin));
    try testing.expectEqual(MtpAdaptiveVote.mtp, mtpAdaptiveVoteFor(9.0, 9.0, 10.0, margin));
    try testing.expectEqual(MtpAdaptiveVote.mtp, mtpAdaptiveVoteFor(12.0, 12.0, 11.5, margin));
    try testing.expectEqual(MtpAdaptiveVote.serial, mtpAdaptiveVoteFor(12.0, 12.0, 11.4, margin));
    try testing.expectEqual(MtpAdaptiveVote.mtp, mtpAdaptiveVoteFor(12.0, 12.0, 12.0, 0.0));

    const nan = std.math.nan(f32);
    try testing.expectEqual(MtpAdaptiveVote.undecided, mtpAdaptiveVoteFor(null, 12.0, 10.0, margin));
    try testing.expectEqual(MtpAdaptiveVote.undecided, mtpAdaptiveVoteFor(12.0, null, 10.0, margin));
    try testing.expectEqual(MtpAdaptiveVote.undecided, mtpAdaptiveVoteFor(12.0, 12.0, null, margin));
    try testing.expectEqual(MtpAdaptiveVote.undecided, mtpAdaptiveVoteFor(0.0, 12.0, 10.0, margin));
    try testing.expectEqual(MtpAdaptiveVote.undecided, mtpAdaptiveVoteFor(12.0, 0.0, 10.0, margin));
    try testing.expectEqual(MtpAdaptiveVote.undecided, mtpAdaptiveVoteFor(12.0, 12.0, 0.0, margin));
    try testing.expectEqual(MtpAdaptiveVote.undecided, mtpAdaptiveVoteFor(nan, 12.0, 10.0, margin));
    try testing.expectEqual(MtpAdaptiveVote.undecided, mtpAdaptiveVoteFor(12.0, nan, 10.0, margin));
    try testing.expectEqual(MtpAdaptiveVote.undecided, mtpAdaptiveVoteFor(12.0, 12.0, nan, margin));
    try testing.expectEqual(MtpAdaptiveVote.undecided, mtpAdaptiveVoteFor(12.0, 12.0, 10.0, nan));
}

test "mtpAdaptiveBucketOf: the decision and the re-entry resolve ONE bucket (H6 oscillation)" {
    const kv: u32 = 40_000;
    const own = round_cost.bucketFor(kv);

    try testing.expectEqual(own, mtpAdaptiveBucketOf(null, kv, .long));
    try testing.expectEqual(@as(usize, own + 1), mtpAdaptiveBucketOf(own + 1, kv, .long));
    try testing.expect(mtpAdaptiveBucketOf(own + 1, kv, .long) != round_cost.bucketFor(kv));

    // Two resolvers oscillated: switch, crossing, re-enter, switch again.
    var osc = MtpAdaptive{};
    _ = osc.round(0, mtpAdaptiveBucketOf(own + 1, kv, .long), .serial, 1);
    try testing.expectEqual(MtpAdaptiveArm.serial, osc.arm);
    try testing.expectEqual(MtpAdaptiveAction.to_mtp, osc.serialTick(round_cost.bucketFor(kv)));

    var ok = MtpAdaptive{};
    const b = mtpAdaptiveBucketOf(own + 1, kv, .long);
    _ = ok.round(0, b, .serial, 1);
    var i: u32 = 0;
    while (i < 50) : (i += 1) {
        try testing.expectEqual(MtpAdaptiveAction.none, ok.serialTick(mtpAdaptiveBucketOf(own + 1, kv, .long)));
    }
    try testing.expectEqual(MtpAdaptiveArm.serial, ok.arm);
}

test "adaptive serial re-enters when the request crosses into a bucket nothing has measured" {
    // The pagoda request: w2 trusted in 32-64k only, the switch at 33k, then 58k serial tokens
    // to 91.8k that never re-entered: the read bucket kept resolving 64-128k back onto 32-64k.
    var t = round_cost.Table{ .layout = .long };
    for (0..round_cost.MIN_SAMPLES) |_| _ = t.observe(2, 33_000, 36.8, 1.65, true, false);
    const kv_switch: u32 = 33_000;
    const read = mtpAdaptiveBucketOf(t.bucketToRead(kv_switch), kv_switch, t.layout);
    var a = MtpAdaptive{};
    for (0..MTP_ADAPTIVE_CONFIRM) |i| _ = a.round(@intCast(i), read, .serial, MTP_ADAPTIVE_CONFIRM);
    try testing.expectEqual(MtpAdaptiveArm.serial, a.arm);

    var kv: u32 = kv_switch + 1;
    while (kv < 65_536) : (kv += 61) {
        try testing.expectEqual(MtpAdaptiveAction.none, mtpAdaptiveSerialTickFor(&a, &t, kv));
    }
    try testing.expectEqual(MtpAdaptiveAction.to_mtp, mtpAdaptiveSerialTickFor(&a, &t, 65_536));
    try testing.expectEqual(MtpAdaptiveArm.undecided, a.arm);

    // A switch that read a neighbour (own bucket unmeasured) must not re-enter on its next tick (H6).
    var lo = round_cost.Table{ .layout = .long };
    for (0..round_cost.MIN_SAMPLES) |_| _ = lo.observe(2, 20_000, 36.8, 1.65, true, false);
    var n = MtpAdaptive{};
    _ = n.round(0, mtpAdaptiveBucketOf(lo.bucketToRead(40_000), 40_000, lo.layout), .serial, 1);
    kv = 40_001;
    while (kv < 65_536) : (kv += 61) {
        try testing.expectEqual(MtpAdaptiveAction.none, mtpAdaptiveSerialTickFor(&n, &lo, kv));
    }
    try testing.expectEqual(MtpAdaptiveAction.to_mtp, mtpAdaptiveSerialTickFor(&n, &lo, 65_536));
}

test "mtpAdaptiveRegimeMoved: a switch either way, or a crossing, drops the price window" {
    const A = MtpAdaptiveArm;
    try testing.expect(!mtpAdaptiveRegimeMoved(null, .undecided, null, .undecided));
    try testing.expect(!mtpAdaptiveRegimeMoved(3, .mtp, 3, .mtp));
    try testing.expect(mtpAdaptiveRegimeMoved(3, A.mtp, 3, A.serial));
    try testing.expect(mtpAdaptiveRegimeMoved(3, A.serial, 3, A.undecided));
    try testing.expect(mtpAdaptiveRegimeMoved(3, A.undecided, 3, A.mtp));
    try testing.expect(mtpAdaptiveRegimeMoved(3, A.mtp, 4, A.mtp));
    try testing.expect(mtpAdaptiveRegimeMoved(null, A.mtp, 4, A.mtp));
    try testing.expect(mtpAdaptiveRegimeMoved(3, A.mtp, null, A.mtp));

    var a = MtpAdaptive{};
    var pb = a.bucket;
    var pa = a.arm;
    _ = a.round(0, 5, .serial, 1); // first vote: bucket null -> 5, arm -> serial
    try testing.expect(mtpAdaptiveRegimeMoved(pb, pa, a.bucket, a.arm));
    pb = a.bucket;
    pa = a.arm;
    _ = a.serialTick(6); // crossing: re-opens the decision
    try testing.expect(mtpAdaptiveRegimeMoved(pb, pa, a.bucket, a.arm));
    // A tick that changes nothing must not drop the window, or it can never fill.
    pb = a.bucket;
    pa = a.arm;
    _ = a.serialTick(6);
    try testing.expect(!mtpAdaptiveRegimeMoved(pb, pa, a.bucket, a.arm));
}

test "mtpAdaptiveKvEligible: short context is below the floor, and the floor is the default" {
    const floor = MTP_ADAPTIVE_MIN_KV;
    try testing.expectEqual(@as(u32, 32768), floor);

    var reached: u32 = 0;
    var i: u32 = 0;
    while (i < 30) : (i += 1) {
        const kv: u32 = 60 + i * 7 + 200;
        if (mtpAdaptiveKvEligible(kv, floor)) reached += 1;
    }
    try testing.expectEqual(@as(u32, 0), reached);

    try testing.expect(!mtpAdaptiveKvEligible(0, floor));
    try testing.expect(!mtpAdaptiveKvEligible(floor - 1, floor));
    try testing.expect(!mtpAdaptiveKvEligible(8_200, floor));
    try testing.expect(!mtpAdaptiveKvEligible(16_400, floor));
    try testing.expect(mtpAdaptiveKvEligible(floor, floor));
    try testing.expect(mtpAdaptiveKvEligible(62_755, floor)); // the A/B prose prompt
    try testing.expect(mtpAdaptiveKvEligible(374_000, floor)); // the ladder's top rung

    try testing.expect(mtpAdaptiveKvEligible(1, 0));
    try testing.expect(!mtpAdaptiveKvEligible(62_755, 131_072));
}

test "mtpHeadPositionDrift: re-entry may only resume a head that is provably in sync" {
    try testing.expectEqual(@as(i64, 0), spec_types.headPositionDrift(100, 20, 120));
    try testing.expectEqual(@as(i64, 7), spec_types.headPositionDrift(100, 20, 127));
    try testing.expectEqual(@as(i64, -3), spec_types.headPositionDrift(100, 20, 117));
    try testing.expectEqual(@as(i64, 0), spec_types.headPositionDrift(100, 0, 999));
    try testing.expectEqual(@as(i64, 0), spec_types.headPositionDrift(0, 0, 0));

    var a = MtpAdaptive{};
    _ = a.round(0, 3, .serial, 1);
    a.declineReentry();
    try testing.expect(a.reentry_declined);
    try testing.expectEqual(MtpAdaptiveArm.serial, a.arm);
    try testing.expectEqual(MtpAdaptiveAction.none, a.serialTick(4)); // crossing
    var i: u32 = 0;
    while (i < 2000) : (i += 1) try testing.expectEqual(MtpAdaptiveAction.none, a.serialTick(3));
}

test "mtpSerialProbeArm: bounded RETRIES per bucket, and none once the cell is trusted" {
    var t = round_cost.Table{};
    const b = round_cost.bucketFor(20_000);

    var fired: u32 = 0;
    var i: u32 = 0;
    while (i < 50) : (i += 1) {
        if (mtpSerialProbeArm(&t, b, true, true, true, true) != null) fired += 1;
    }
    try testing.expectEqual(@as(u32, round_cost.MAX_SERIAL_PROBES), fired);
    try testing.expect(round_cost.MAX_SERIAL_PROBES > 1); // else it is the old flag

    var u = round_cost.Table{};
    const kv: u32 = 20_000;
    try testing.expect(mtpSerialProbeArm(&u, b, true, true, true, true) != null);
    var k: u32 = 0;
    while (k < round_cost.MIN_SAMPLES) : (k += 1) _ = u.observeSerial(kv, 16.0, true, false);
    try testing.expect(u.serialMsPerTok(b) != null);
    try testing.expect(mtpSerialProbeArm(&u, b, true, true, true, true) == null);

    var v = round_cost.Table{};
    try testing.expect(mtpSerialProbeArm(&v, round_cost.bucketFor(1000), true, true, true, true) != null);
    try testing.expect(mtpSerialProbeArm(&v, b, true, true, true, true) != null);

    var w = round_cost.Table{};
    try testing.expect(mtpSerialProbeArm(&w, b, false, true, true, true) == null);
    try testing.expect(mtpSerialProbeArm(&w, b, true, false, true, true) == null);
    try testing.expect(mtpSerialProbeArm(&w, b, true, true, false, true) == null);
    try testing.expect(mtpSerialProbeArm(&w, round_cost.N_BUCKETS, true, true, true, true) == null);
    try testing.expectEqual(@as(u8, 0), w.serial_probes[b]);
}

test "S21: a to_serial on a per-request head is not sticky; the release stays a one-shot" {
    if (comptime !@import("arch/drafter.zig").Drafter.has("qwen4")) return error.SkipZigTest;
    // The qwen4 head keeps per-request state now (`Qwen4MtpState`), so a serial switch
    // no longer has to give the module back.
    try testing.expect(!stickyOnSerialSwitch(MtpHeadRef.ofName("qwen4", undefined)));

    var a = MtpAdaptive{};
    try testing.expectEqual(MtpAdaptiveAction.to_serial, a.round(0, 3, .serial, 1));
    a.stickSerial();
    try testing.expect(a.sticky_serial);
    try testing.expectEqual(MtpAdaptiveArm.serial, a.arm);

    try testing.expectEqual(MtpAdaptiveAction.none, a.serialTick(4));
    try testing.expectEqual(MtpAdaptiveAction.none, a.serialTick(5));
    var i: u32 = 0;
    while (i < 1024) : (i += 1) {
        try testing.expectEqual(MtpAdaptiveAction.none, a.serialTick(3));
    }
    try testing.expectEqual(MtpAdaptiveAction.none, a.round(1, 3, .mtp, 1));
    try testing.expectEqual(MtpAdaptiveAction.none, a.round(2, 4, .serial, 1));
    try testing.expectEqual(MtpAdaptiveArm.serial, a.arm);

    try testing.expect(stickyReleaseNow(true, false));
    try testing.expect(!stickyReleaseNow(true, true));
    try testing.expect(!stickyReleaseNow(false, false));
    try testing.expect(!stickyReleaseNow(false, true));
}

test "S21: a head that is not module-owned keeps its re-arm, and nothing about it changes" {
    if (comptime !@import("arch/drafter.zig").Drafter.has("qwen4")) return error.SkipZigTest;
    try testing.expect(!stickyOnSerialSwitch(MtpHeadRef.ofName("qwen4", undefined)));
    try testing.expect(!stickyOnSerialSwitch(null));

    var b = MtpAdaptive{};
    try testing.expectEqual(MtpAdaptiveAction.to_serial, b.round(0, 3, .serial, 1));
    try testing.expect(!b.sticky_serial);
    try testing.expectEqual(MtpAdaptiveAction.to_mtp, b.serialTick(4));
    try testing.expectEqual(MtpAdaptiveArm.undecided, b.arm);

    try testing.expect(!mtpAdaptiveSerialEnabledFromEnv("0"));
}

test "mtpAdaptiveSerialEnabledFromEnv: the mechanism is on unless the lever says 0" {
    try testing.expect(mtpAdaptiveSerialEnabledFromEnv(null));
    try testing.expect(mtpAdaptiveSerialEnabledFromEnv(""));
    try testing.expect(mtpAdaptiveSerialEnabledFromEnv("1"));
    try testing.expect(!mtpAdaptiveSerialEnabledFromEnv("0"));
}

test "characterization: a sidecar (legacy-layout) boot plans exactly as 26.9.1 did" {
    // A sidecar (legacy-layout) boot must plan exactly as before: a store-version bump made
    // every boot cold and a cold table runs every round as a two-chunk round (-25% decode on
    // the 27B). Every expectation below was recorded by running the 26.9.1 planner.
    const a = [_]f32{ 0.85, 0.78, 0.70, 0.60, 0.50, 0.42, 0.35, 0.30 };
    const kv: u32 = 8192; // one 27B rung; ~3.0-3.5 tok/round at m_lo 2-3
    const costs = MTP_EV_DEFAULT_COSTS;
    const cap: u32 = 6;

    const legacy_empty = round_cost.Table{ .layout = .legacy };
    try testing.expectEqual(@as(usize, 3), legacy_empty.bucketOf(kv));
    try testing.expectEqual(@as(usize, 3), round_cost.bucketFor(kv));

    // The warm table, restored from the file 26.9.1 wrote.
    const rc1_body = "rc1\n2 3 44.0000 2.7000 3\n3 3 64.0000 3.0500 3\n4 3 92.0000 3.2000 3\n";
    const warm = round_cost.parse(rc1_body, .legacy) orelse return error.TestUnexpectedResult;
    const warm_src = MtpCostSource.init(costs, kv, &warm);
    try testing.expect(warm_src.fromTable());

    // Warm: a measured marginal the position cannot repay closes the valve; every round is single-chunk.
    var prev: u32 = 1;
    for (0..8) |_| {
        const p = mtpEvPlanSrc(&a, cap, warm_src, prev + 1);
        try testing.expectEqual(@as(u32, 2), p.m_lo);
        try testing.expectEqual(@as(u32, 2), p.m_hi); // no extension
        try testing.expectEqual(@as(f32, 0.0), p.tau_ln);
        prev = p.m_lo;
    }

    // The same request on a cold table: every round extends.
    const cold_src = MtpCostSource.init(costs, kv, null);
    try testing.expect(!cold_src.fromTable());
    const cold0 = mtpEvPlanSrc(&a, cap, cold_src, 2);
    try testing.expectEqual(@as(u32, 2), cold0.m_lo);
    try testing.expectEqual(@as(u32, 4), cold0.m_hi);
    try testing.expectApproxEqAbs(@as(f32, -0.444614), cold0.tau_ln, 1e-5);
    prev = cold0.m_lo;
    for (0..7) |_| {
        const p = mtpEvPlanSrc(&a, cap, cold_src, prev + 1);
        try testing.expectEqual(@as(u32, 3), p.m_lo);
        try testing.expectEqual(@as(u32, 4), p.m_hi); // two-chunk, every round
        try testing.expectApproxEqAbs(@as(f32, -0.477666), p.tau_ln, 1e-5);
        prev = p.m_lo;
    }

    // A warm table whose cells make one extension position pay: extend by exactly one.
    var shallow = round_cost.Table{ .layout = .legacy };
    for (0..round_cost.MIN_SAMPLES) |_| {
        _ = shallow.observe(2, kv, 44.0, 2.70, true, false);
        _ = shallow.observe(3, kv, 51.0, 3.20, true, false);
        _ = shallow.observe(4, kv, 62.0, 3.50, true, false);
    }
    const shallow_src = MtpCostSource.init(costs, kv, &shallow);
    prev = 1;
    for (0..8) |_| {
        const p = mtpEvPlanSrc(&a, cap, shallow_src, prev + 1);
        try testing.expectEqual(@as(u32, 2), p.m_lo);
        try testing.expectEqual(@as(u32, 3), p.m_hi);
        try testing.expectApproxEqAbs(@as(f32, -0.488353), p.tau_ln, 1e-5);
        prev = p.m_lo;
    }

    // The width is a table-state property too: warm holds the base at 2, cold climbs to 3.
    var wide = round_cost.Table{ .layout = .legacy };
    for (0..round_cost.MIN_SAMPLES) |_| {
        _ = wide.observe(2, kv, 44.0, 2.70, true, false);
        _ = wide.observe(3, kv, 51.0, 3.20, true, false);
        _ = wide.observe(4, kv, 55.0, 4.00, true, false);
        _ = wide.observe(5, kv, 75.0, 4.20, true, false);
    }
    const wide_src = MtpCostSource.init(costs, kv, &wide);
    prev = 1;
    for (0..8) |_| {
        const p = mtpEvPlanSrc(&a, cap, wide_src, prev + 1);
        try testing.expectEqual(@as(u32, 2), p.m_lo);
        try testing.expectEqual(@as(u32, 4), p.m_hi);
        try testing.expectApproxEqAbs(@as(f32, -0.506371), p.tau_ln, 1e-5);
        prev = p.m_lo;
    }
    prev = 1;
    var cold_final: u32 = 0;
    for (0..8) |_| {
        const p = mtpEvPlanSrc(&a, cap, cold_src, prev + 1);
        cold_final = p.m_lo;
        prev = p.m_lo;
    }
    try testing.expectEqual(@as(u32, 3), cold_final);
    try testing.expect(cold_final != mtpEvPlanSrc(&a, cap, wide_src, 8).m_lo);

    try testing.expectEqual(
        @as(?u32, 3),
        mtpWidthTrialTarget(&warm, kv, .{ .m_lo = 2, .m_hi = 2, .tau_ln = 0 }, cap, true),
    );
}

test "characterization: a sidecar boot's width-trial SCHEDULE re-reads its period like qwen4" {
    // Which ROUND carries a trial: the previous arm-once schedule kept a
    // neighbour bucket's date; the re-read is every layout's.
    const legacy = round_cost.Table{ .layout = .legacy };
    const long = round_cost.Table{ .layout = .long };
    try testing.expect(round_cost.schedulePeriodReread(legacy.layout));
    try testing.expect(round_cost.schedulePeriodReread(long.layout));

    const run = struct {
        fn f(reread: bool) ?u32 {
            var wt = round_cost.TrialSchedule{};
            var i: u32 = 12;
            while (i < 200) : (i += 1) {
                const period: u32 = if (i < 18) 124 else round_cost.EXPLORE_PERIOD_COLD;
                if (mtpWidthTrialForce(&wt, i, period, reread)) return i;
            }
            return null;
        }
    }.f;
    try testing.expectEqual(@as(?u32, 136), run(false)); // the arm-once schedule
    try testing.expectEqual(@as(?u32, 20), run(true)); // shipped: every layout
}

test "mtpAdaptiveHeadEligible: the qwen4 head switches to serial, DSpark does not" {
    inline for (.{ .{ "qwen4", true }, .{ "dsv41", false } }) |c| {
        if (comptime MtpHeadRef.has(c[0])) try testing.expectEqual(c[1], mtpAdaptiveHeadEligible(MtpHeadRef.ofName(c[0], undefined).kind()));
    }
}

test "mtpAdaptiveMinKvFor: an arch's own floor, else the shared one" {
    try testing.expectEqual(MTP_ADAPTIVE_MIN_KV, mtpAdaptiveMinKvFor(&.{ .model_type = "not_a_served_arch" }));
}

test "mtpAdaptiveModelEligible: the serial row and its price window are the module head's, not every MTP model's" {
    try testing.expect(!mtpAdaptiveModelEligible(true, false));
    try testing.expect(mtpAdaptiveModelEligible(true, true));
    // `--no-mtp` on the calibrated arch still declines: the head's weights load with the trunk.
    try testing.expect(!mtpAdaptiveModelEligible(false, true));
    try testing.expect(!mtpAdaptiveModelEligible(false, false));
}

test "mtpSerialProbeUseful: a probe buys the LAST missing input, never the first" {
    try testing.expect(!mtpSerialProbeUseful(null));
    try testing.expect(mtpSerialProbeUseful(12.5));

    var t = round_cost.Table{ .layout = .long };
    const b = round_cost.bucketFor(20_000);
    try testing.expect(mtpSerialProbeArm(&t, b, true, true, true, mtpSerialProbeUseful(null)) == null);
    try testing.expectEqual(@as(u8, 0), t.serial_probes[b]);
    try testing.expectEqual(@as(?usize, b), mtpSerialProbeArm(&t, b, true, true, true, mtpSerialProbeUseful(12.5)));
    try testing.expectEqual(@as(u8, 1), t.serial_probes[b]);
}

test "selected depth bypasses legacy planning and keeps acceptance private" {
    const previous = group_planner.shared().enabled_override;
    group_planner.shared().enabled_override = true;
    defer group_planner.shared().enabled_override = previous;
    var gen: Generator = undefined;
    gen.mtp_planner_width = 2;
    gen.mtp_planner_owned = true;
    gen.mtp_planner_probe = true;
    gen.mtp_planner_probes = 0;
    gen.mtp_planner_recovery = .{};
    gen.mtp_planner_recovering = false;
    gen.completion_tokens = 10;
    gen.mtp_planner_spec_rounds = 0;
    gen.mtp_planner_history = .{};
    gen.mtp_hidden_stale = true;
    const plan = mtpRoundPlan(&gen);
    try testing.expectEqual(@as(u32, 2), plan.m_lo);
    try testing.expectEqual(plan.m_lo, plan.m_hi);
    try testing.expect(!plan.width_trial);
    mtpPlannerObserve(&gen, 2, 1);
    try testing.expectEqual(@as(u16, 1), gen.mtp_planner_history.accepted[0]);
    try testing.expectEqual(@as(u16, 0), gen.mtp_planner_history.accepted[1]);
    // The round's acceptance is observed whether or not its cost sample is recorded; the probe counts only there.
    try testing.expectEqual(@as(u8, 0), gen.mtp_planner_probes);
    mtpPlannerProbeRecorded(&gen);
    try testing.expectEqual(@as(u8, 1), gen.mtp_planner_probes);
    try testing.expect(!gen.mtp_hidden_stale);
    gen.mtp_planner_recovering = true;
    gen.completion_tokens = 12;
    mtpPlannerObserve(&gen, 2, 2);
    mtpPlannerProbeRecorded(&gen);
    try testing.expectEqual(@as(u8, 1), gen.mtp_planner_probes);
    try testing.expectEqual(@as(u8, 1), gen.mtp_planner_recovery.rounds);
    try testing.expectEqual(@as(u32, 12), gen.mtp_planner_recovery.last_spec_tokens);
}

test "MTP depth bounds: an EV plan outside min..max is clamped, one inside is untouched" {
    const wide = MtpRoundPlan{ .m_lo = 3, .m_hi = 7, .tau_ln = -1.5 };
    const low = mtpPlanInBounds(wide, 5, 8);
    try testing.expectEqual(@as(u32, 5), low.m_lo);
    try testing.expectEqual(@as(u32, 7), low.m_hi);
    try testing.expectEqual(@as(f32, -1.5), low.tau_ln);

    const high = mtpPlanInBounds(wide, 1, 2);
    try testing.expectEqual(@as(u32, 2), high.m_lo);
    try testing.expectEqual(@as(u32, 2), high.m_hi);
    // The extension collapsed: no confidence read, as in any single-chunk plan.
    try testing.expectEqual(@as(f32, 0.0), high.tau_ln);

    const pinned = mtpPlanInBounds(wide, 4, 4);
    try testing.expectEqual(@as(u32, 4), pinned.m_lo);
    try testing.expectEqual(@as(u32, 4), pinned.m_hi);

    const inside = mtpPlanInBounds(wide, 1, 8);
    try testing.expectEqual(wide, inside);
}

test "MTP depth bounds: a min above the default cap lifts both caps, an explicit max leaves them" {
    const before = depth_bounds.shared().active;
    defer depth_bounds.shared().active = before;
    depth_bounds.shared().active = .{ .min = 7 };
    try testing.expectEqual(@as(u32, 7), mtpDepthCapForSurface(0, true, .generic));
    try testing.expectEqual(@as(u32, 7), mtpDepthCapFree(0));
    depth_bounds.shared().active = .{ .min = 2, .max = 4 };
    try testing.expectEqual(@as(u32, 4), mtpDepthCapForSurface(4, true, .generic));
    try testing.expectEqual(@as(u32, 4), mtpDepthCapFree(4));
}

test "mtpDraftSamplingFor: sharpened fixed proposal for stochastic targets, greedy stays greedy" {
    // Stochastic target: drafts sample from the FIXED sharpened distribution
    // (temp 0.6 / top_p 0.95 / top_k 20 — oMLX Lightning's _DRAFT_SAMPLER_*
    // constants; matched-temp drafting collapses on high-entropy content).
    const target = sampler.SamplingParams{ .temperature = 1.0, .top_p = 1.0, .top_k = 0, .repeat_penalty = 1.1 };
    const d = mtpDraftSamplingFor(target, false, MTP_DRAFT_TEMP);
    try testing.expectEqual(@as(f32, 0.6), d.temperature);
    try testing.expectEqual(@as(f32, 0.95), d.top_p);
    try testing.expectEqual(@as(u32, 20), d.top_k);
    // Non-sampler fields ride through untouched.
    try testing.expectEqual(@as(f32, 1.1), d.repeat_penalty);

    // Greedy target keeps greedy drafts (the temp-0 identity contract).
    const greedy = sampler.SamplingParams{ .temperature = 0.0 };
    try testing.expectEqual(@as(f32, 0.0), mtpDraftSamplingFor(greedy, false, MTP_DRAFT_TEMP).temperature);
    const near_greedy = sampler.SamplingParams{ .temperature = 0.005 };
    try testing.expectEqual(@as(f32, 0.0), mtpDraftSamplingFor(near_greedy, false, MTP_DRAFT_TEMP).temperature);

    // An explicit greedy request wins.
    try testing.expectEqual(@as(f32, 0.0), mtpDraftSamplingFor(target, true, MTP_DRAFT_TEMP).temperature);

    // The draft temperature is the FAMILY's, passed in, never a global.
    try testing.expectEqual(@as(f32, 1.0), mtpDraftSamplingFor(target, false, 1.0).temperature);
}

test "mtpDraftGreedyFor: the proposal mode is a property of the REQUEST" {
    const sampled = sampler.SamplingParams{ .temperature = 1.0 };
    const warm = sampler.SamplingParams{ .temperature = 0.7 };
    const cold = sampler.SamplingParams{ .temperature = 0.0 };
    const near_cold = sampler.SamplingParams{ .temperature = 0.005 };
    // top_k 1 is a deterministic target: its filtered p is one-hot, so the
    // argmax proposal already accepts with probability 1.
    const one_way = sampler.SamplingParams{ .temperature = 1.0, .top_k = 1 };

    // Sampled targets propose from the shortlist, greedy ones do not.
    try testing.expect(!mtpDraftGreedyFor(sampled));
    try testing.expect(!mtpDraftGreedyFor(warm));
    try testing.expect(mtpDraftGreedyFor(cold));
    // Bar: a sharp target keeps the argmax, a flat one samples.
    try testing.expect(mtpDraftGreedyFor(.{ .temperature = 0.3 }));
    try testing.expect(mtpDraftGreedyFor(near_cold));
    try testing.expect(mtpDraftGreedyFor(one_way));
}

test "serial and MTP agree at the greedy temperature cutoff" {
    const cutoff: f32 = 0.01;
    const bits: u32 = @bitCast(cutoff);
    for ([_]f32{ 0.0, 0.005, @bitCast(bits - 1), cutoff, @bitCast(bits + 1), 0.6 }) |temperature| {
        const sampling = sampler.SamplingParams{ .temperature = temperature };
        const serial_greedy = sampler.sampleRowsAllGreedy(&.{sampling});
        const mtp_greedy = mtpDraftSamplingFor(sampling, false, 0.6).temperature == 0.0;
        try testing.expectEqual(temperature < cutoff, serial_greedy);
        try testing.expectEqual(serial_greedy, mtp_greedy);
    }
}

test "mtpRegimeObserve: averages the first 1/beta samples, then moves by the cost beta, reseeds on a new base depth" {
    var r = MtpRegime{};
    mtpRegimeObserve(&r, true, 3, 45.0, 4.0); // first round counts
    try testing.expect(r.two_tok > 0.0);
    mtpRegimeObserve(&r, false, 3, 45.0, 4.0); // transition: dropped
    try testing.expect(r.one_tok == 0.0);
    mtpRegimeObserve(&r, false, 3, 50.0, 4.0);
    try testing.expectApproxEqAbs(@as(f32, 50.0), r.one_ms, 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 4.0), r.one_tok, 1e-6);
    mtpRegimeObserve(&r, false, 3, 60.0, 5.0);
    try testing.expectApproxEqAbs(@as(f32, 55.0), r.one_ms, 1e-4);
    try testing.expectApproxEqAbs(@as(f32, 4.5), r.one_tok, 1e-4);
    for (0..8) |_| mtpRegimeObserve(&r, false, 3, 60.0, 5.0);
    try testing.expectApproxEqAbs(@as(f32, 59.0), r.one_ms, 1e-3);
    mtpRegimeObserve(&r, false, 3, 70.0, 5.0);
    try testing.expectApproxEqAbs(59.0 + MTP_EV_COST_BETA * 11.0, r.one_ms, 1e-3);
    // The climb moved m_lo: the depth-3 rounds are not the depth-4 regime.
    mtpRegimeObserve(&r, false, 4, 70.0, 5.0);
    try testing.expectApproxEqAbs(@as(f32, 70.0), r.one_ms, 1e-6);
    // A two-chunk reading at a different base depth yields no verdict.
    mtpRegimeObserve(&r, true, 3, 80.0, 6.0);
    mtpRegimeObserve(&r, true, 3, 80.0, 6.0);
    try testing.expect(mtpRegimeTwoChunkWorse(r) == null);
}

test "mtpEmaMs: seeds on the first sample then folds nanoseconds into a ms EMA" {
    // First sample seeds (prev <= 0): 45 ms == 45_000_000 ns, exactly.
    try testing.expectApproxEqAbs(@as(f32, 45.0), mtpEmaMs(0.0, 45_000_000), 1e-3);
    // A subsequent sample folds at MTP_EV_COST_BETA toward the new value.
    const folded = mtpEmaMs(45.0, 40_000_000); // 40 ms sample
    try testing.expectApproxEqAbs(45.0 + MTP_EV_COST_BETA * (40.0 - 45.0), folded, 1e-3);
    // Env parse: default on, "0" off, "" on.
    try testing.expect(mtpCostTableEnabledFromEnv(null));
    try testing.expect(!mtpCostTableEnabledFromEnv("0"));
    try testing.expect(mtpCostTableEnabledFromEnv(""));
}

fn mtpEvTestGenerator() Generator {
    var g: Generator = undefined;
    g.mtp_depth = MTP_ADAPTIVE_DEFAULT_CAP;
    g.mtp_depth_current = 1;
    g.mtp_window.drafted = @splat(0);
    g.mtp_window.accepted = @splat(0);
    g.mtp_window.idx = 0;
    g.mtp_window.rounds_since_switch = 0;
    g.mtp_window.promote_cooldown = 0;
    g.mtp_ev_accept = @splat(MTP_EV_PRIOR);
    g.mtp_ev_rounds = MTP_EV_WARMUP_ROUNDS;
    g.mtp_ev_m_lo_prev = 1;
    g.mtp_ev_costs = MTP_EV_DEFAULT_COSTS;
    g.spec_disabled_runtime = false;
    return g;
}

test "updateMtpEvRound: sticky disable uses the first draft at base depth one" {
    var good = mtpEvTestGenerator();
    for (0..MTP_DEPTH_WINDOW * 2) |_| updateMtpEvRound(&good, 8, 1);
    try testing.expect(!good.spec_disabled_runtime);
    for (good.mtp_window.drafted) |sample| try testing.expectEqual(@as(u8, 1), sample);
    for (good.mtp_window.accepted) |sample| try testing.expectEqual(@as(u8, 1), sample);

    var bad = mtpEvTestGenerator();
    for (0..MTP_DEPTH_WINDOW - 1) |_| {
        updateMtpEvRound(&bad, 8, 0);
        try testing.expect(!bad.spec_disabled_runtime);
    }
    updateMtpEvRound(&bad, 8, 0);
    try testing.expect(bad.spec_disabled_runtime);
}

test "updateMtpEvRound: warmup and wider base rounds reset floor evidence" {
    var g = mtpEvTestGenerator();
    g.mtp_ev_rounds = MTP_EV_WARMUP_ROUNDS - 1;
    g.mtp_window.idx = 7;
    updateMtpEvRound(&g, 4, 0);
    try testing.expectEqual(MTP_EV_WARMUP_ROUNDS, g.mtp_ev_rounds);
    try testing.expectEqual(@as(u32, 0), g.mtp_window.idx);

    for (0..MTP_DEPTH_WINDOW - 1) |_| updateMtpEvRound(&g, 1, 0);
    try testing.expect(!g.spec_disabled_runtime);
    try testing.expectEqual(MTP_DEPTH_WINDOW - 1, g.mtp_window.idx);

    g.mtp_ev_m_lo_prev = 2;
    updateMtpEvRound(&g, 4, 0);
    try testing.expectEqual(@as(u32, 0), g.mtp_window.idx);
    try testing.expect(!g.spec_disabled_runtime);
}

fn mtpBoundsPlanFixture(xfm: *@import("trunk.zig").Trunk, model_type: []const u8, prompt: []u32, depth: u32) Generator {
    xfm.config = .{ .model_type = model_type };
    xfm.spec = .{ .round_cost = .{ .layout = .long, .first_use_logged = true } };
    for (0..round_cost.MIN_SAMPLES) |_| {
        _ = xfm.spec.round_cost.observe(2, 1000, 29.0, 2.6, true, false);
        _ = xfm.spec.round_cost.observe(3, 1000, 31.0, 2.9, true, false);
        _ = xfm.spec.round_cost.observe(4, 1000, 36.0, 3.1, true, false);
        _ = xfm.spec.round_cost.observe(5, 1000, 42.0, 3.5, true, false);
    }
    return Generator{
        .opts = .{},
        .xfm = xfm,
        .ctx = undefined,
        .tok = undefined,
        .next_token_id = 0,
        .step = 0,
        .max_tokens = 1,
        .sampling = .{ .temperature = 0 },
        .prompt_tokens = 0,
        .completion_tokens = 0,
        .finish_reason = "length",
        .done = false,
        .eos_token_ids = &.{},
        .generated_ids = .empty,
        .timeout_ns = 0,
        .timer = io_util.Stopwatch.init(testing.io),
        .last_hidden = .{ .ctx = null },
        .has_last_hidden = false,
        .prompt_ids_owned = prompt,
        .mtp_depth = depth,
        .mtp_depth_free = depth,
        .mtp_ev_rounds = 64,
        .mtp_ev_accept = .{ 0.92, 0.9, 0.88, 0.86, 0.84, 0.8, 0.8, 0.8 },
        .mtp_ev_m_lo_prev = 4,
        .spec_cost_solo = false,
    };
}

test "MTP depth bounds: the planner reads min..max from its table-priced plan" {
    const before = depth_bounds.shared().active;
    defer depth_bounds.shared().active = before;
    var xfm: @import("trunk.zig").Trunk = undefined;
    var prompt: [1000]u32 = @splat(0);

    depth_bounds.shared().active = .{};
    var gen = mtpBoundsPlanFixture(&xfm, "qwen4_exp", &prompt, 6);
    try testing.expectEqual(@as(u32, 3), mtpRoundPlan(&gen).m_lo);

    depth_bounds.shared().active = .{ .min = 5 };
    gen = mtpBoundsPlanFixture(&xfm, "qwen4_exp", &prompt, 6);
    var plan = mtpRoundPlan(&gen);
    try testing.expect(plan.m_lo >= 5 and plan.m_hi >= plan.m_lo and plan.m_hi <= 6);

    depth_bounds.shared().active = .{ .max = 2 };
    gen = mtpBoundsPlanFixture(&xfm, "qwen4_exp", &prompt, 2);
    plan = mtpRoundPlan(&gen);
    try testing.expect(plan.m_lo <= 2 and plan.m_hi <= 2);
}

test "MTP depth bounds: min == max drafts that depth every round" {
    const before = depth_bounds.shared().active;
    defer depth_bounds.shared().active = before;
    var xfm: @import("trunk.zig").Trunk = undefined;
    var prompt: [1000]u32 = @splat(0);
    for ([_]u32{ 2, 4, 5 }) |depth| {
        depth_bounds.shared().active = .{ .min = depth, .max = depth };
        var gen = mtpBoundsPlanFixture(&xfm, "qwen4_exp", &prompt, depth);
        for (0..4) |_| {
            const plan = mtpRoundPlan(&gen);
            try testing.expectEqual(depth, plan.m_lo);
            try testing.expectEqual(depth, plan.m_hi);
        }
    }
}

test "MTP depth bounds: the windowed controller never leaves min..max and never disables above a floor of 1" {
    const before = depth_bounds.shared().active;
    defer depth_bounds.shared().active = before;
    depth_bounds.shared().active = .{ .min = 3, .max = 5 };
    var hot = mtpEvTestGenerator();
    hot.mtp_depth = 5;
    hot.mtp_depth_current = 3;
    for (0..64) |_| {
        updateMtpDepth(&hot, 5, 5);
        try testing.expect(hot.mtp_depth_current >= 3 and hot.mtp_depth_current <= 5);
    }
    try testing.expectEqual(@as(u32, 5), hot.mtp_depth_current);

    var cold = mtpEvTestGenerator();
    cold.mtp_depth = 5;
    cold.mtp_depth_current = 5;
    for (0..64) |_| {
        updateMtpDepth(&cold, 5, 0);
        try testing.expect(cold.mtp_depth_current >= 3 and cold.mtp_depth_current <= 5);
    }
    try testing.expectEqual(@as(u32, 3), cold.mtp_depth_current);
    try testing.expect(!cold.spec_disabled_runtime);
}

test "mtpWarmVerifyCap: widens verify warm to --mtp-lookup-max-depth without exceeding verifyRowsMax" {
    const before = depth_bounds.shared().active;
    defer depth_bounds.shared().active = before;
    const cfg: model_mod.ModelConfig = .{ .model_type = "warm-verify-cap-test" };
    const vmax = mtpVerifyDraftsMax(&cfg);

    depth_bounds.shared().active = .{ .max = 2 };
    try testing.expectEqual(@as(u32, 2), mtpWarmVerifyCap(&cfg, 2));

    depth_bounds.shared().active = .{ .max = 2, .lookup_max = 7 };
    try testing.expectEqual(@min(@as(u32, 7), vmax), mtpWarmVerifyCap(&cfg, 2));

    depth_bounds.shared().active = .{ .max = 6, .lookup_max = 2 };
    try testing.expectEqual(@min(@as(u32, 6), vmax), mtpWarmVerifyCap(&cfg, 6));
}

test "mtpRegimeExplorePeriod: zero ms and non-finite inputs return bounded period without panicking" {
    const r: MtpRegime = .{
        .two_ms = 10.0,
        .two_tok = 4.0,
        .two_n = 4,
        .two_m = 2,
        .one_ms = 0.0,
        .one_tok = 4.0,
        .one_n = 4,
        .one_m = 2,
    };
    const period = mtpRegimeExplorePeriod(r);
    try testing.expect(period >= MTP_REGIME_EXPLORE_PERIOD and period <= MTP_REGIME_EXPLORE_PERIOD_MAX);
}

test "mtpRegimeExplorePeriod: huge timing ratios clamp before integer conversion" {
    const r: MtpRegime = .{
        .two_ms = 1e6,
        .two_tok = 1.0,
        .two_n = 4,
        .two_m = 2,
        .one_ms = 1e-4,
        .one_tok = 1.0,
        .one_n = 4,
        .one_m = 2,
    };
    const period = mtpRegimeExplorePeriod(r);
    try testing.expect(period >= MTP_REGIME_EXPLORE_PERIOD and period <= MTP_REGIME_EXPLORE_PERIOD_MAX);
}

test "longCtxAcceptFor: sparse long-context accepts past 8K only on NAX" {
    try testing.expect(round_cost.longCtxAcceptFor(.long, true));
    try testing.expect(!round_cost.longCtxAcceptFor(.long, false));
    try testing.expect(!round_cost.longCtxAcceptFor(.legacy, true));
    try testing.expect(!round_cost.longCtxAcceptFor(.full_attention, true));
}

test "MtpCostSource: monotone lower envelope stops an inverted narrow cell locking the base wide" {
    var tbl = round_cost.Table{ .layout = .long };
    const kv: u32 = 262144;
    // A cold/contended spike on w2 (25 ms) beside a clean w5 (22 ms): unfloored, the
    // narrower width prices WORSE per round and the plan climbs past it.
    for (0..4) |_| _ = tbl.observe(2, kv, 25.0, 2.0, true, false);
    for (0..4) |_| _ = tbl.observe(5, kv, 22.0, 2.2, true, false);
    // Active in production (default table_tokens = true) AND when table_tokens = false.
    var src = MtpCostSource.initWithLongAccept(MTP_EV_DEFAULT_COSTS, kv, &tbl, true);
    try testing.expect(src.measuredTokens(2) != null);
    try testing.expect(src.roundCost(2, false) < src.roundCost(5, false));
    src.table_tokens = false;
    try testing.expectEqual(@as(?f32, null), src.measuredTokens(2));
    try testing.expect(src.roundCost(2, false) < src.roundCost(5, false));

    // Edge cases: empty table, NaN/zero/untrusted wider cells never corrupt or invert the envelope.
    var empty = round_cost.Table{ .layout = .long };
    const empty_src = MtpCostSource.initWithLongAccept(MTP_EV_DEFAULT_COSTS, kv, &empty, true);
    try testing.expect(std.math.isFinite(empty_src.roundCost(2, false)));
    try testing.expect(empty_src.roundCost(2, false) < empty_src.roundCost(5, false));

    // Corrupt a wider cell directly with NaN and 0, and leave w6 untrusted (1 sample).
    const b = tbl.bucketToRead(kv).?;
    tbl.cells[6][b] = .{ .ms = 1.0, .tok = 2.0, .n = 1 }; // untrusted
    tbl.cells[7][b] = .{ .ms = std.math.nan(f32), .tok = 2.0, .n = round_cost.MIN_SAMPLES };
    tbl.cells[8][b] = .{ .ms = 0.0, .tok = 2.0, .n = round_cost.MIN_SAMPLES };
    const c2 = src.roundCost(2, false);
    const c5 = src.roundCost(5, false);
    const c6 = src.roundCost(6, false);
    try testing.expect(std.math.isFinite(c2) and c2 > 0);
    try testing.expect(std.math.isFinite(c5) and c5 > c2);
    // Untrusted w6 (1 ms < w5's 22 ms) floors at extrapolated cost (@max), never below w5.
    try testing.expect(std.math.isFinite(c6) and c6 > c5);
}

test "MtpCostSource: without the long-context accept gate the raw narrow cell stands" {
    var tbl = round_cost.Table{ .layout = .long };
    const kv: u32 = 262144;
    for (0..4) |_| _ = tbl.observe(2, kv, 25.0, 2.0, true, false);
    for (0..4) |_| _ = tbl.observe(5, kv, 22.0, 2.2, true, false);
    var src = MtpCostSource.initWithLongAccept(MTP_EV_DEFAULT_COSTS, kv, &tbl, false);
    src.table_tokens = false;
    try testing.expect(src.roundCost(2, false) > src.roundCost(5, false));
    const b = tbl.bucketToRead(kv).?;
    try testing.expectEqual(round_cost.EXPLORE_BLOCK, tbl.probeBlockFor(5, b, false));
}

test "Table.probeBlockFor: a trusted, recently seen width takes a 1-round warm probe" {
    var tbl = round_cost.Table{ .layout = .long };
    const kv: u32 = 262144;
    for (0..round_cost.MIN_SAMPLES) |_| _ = tbl.observe(5, kv, 22.0, 2.2, true, false);
    const b = tbl.bucketToRead(kv).?;
    try testing.expectEqual(@as(u32, 1), tbl.probeBlockFor(5, b, true));
    // An unmeasured width keeps the block.
    try testing.expectEqual(round_cost.EXPLORE_BLOCK, tbl.probeBlockFor(6, b, true));
    // A stale cell past RESEED_GAP keeps the block.
    tbl.seq +%= round_cost.RESEED_GAP;
    try testing.expectEqual(round_cost.EXPLORE_BLOCK, tbl.probeBlockFor(5, b, true));
}

test "mtpRoundPlanInner: cold long-context bucket keeps EXPLORE_BLOCK and skips post-lookup trials" {
    var xfm: @import("trunk.zig").Trunk = undefined;
    var prompt: [1000]u32 = @splat(0);
    var gen = mtpBoundsPlanFixture(&xfm, "qwen4_exp", &prompt, 6);
    // Warm bucket 0 only; query at 262K KV where bucket 8 is cold (`bucketToRead` borrows bucket 0,
    // so `probeBlockFor` must check `bucketOf(kv_len)` = bucket 8 and keep EXPLORE_BLOCK).
    var tbl = round_cost.Table{ .layout = .long, .first_use_logged = true };
    for (0..round_cost.MIN_SAMPLES) |_| _ = tbl.observe(4, 1000, 30.0, 3.0, true, false);
    const b0 = tbl.bucketOf(1000);
    const b_long = tbl.bucketOf(262_144);
    try testing.expect(b0 != b_long);
    try testing.expectEqual(@as(u32, 1), tbl.probeBlockFor(4, b0, true));
    try testing.expectEqual(round_cost.EXPLORE_BLOCK, tbl.probeBlockFor(4, b_long, true));

    // Post-lookup width trial skip on `.long` + NAX: `after_lookup = true` suppresses trial forcing.
    if (mtpLongCtxAccept(.long)) {
        gen.spec_cost_solo = true;
        gen.mtp_ev_rounds = 100;
        gen.mtp_m_lo_streak = 4;
        gen.mtp_width_trial.startAt(100);
        gen.mtp_lookup.after_lookup = true;
        const skipped = mtpRoundPlanInner(&gen);
        try testing.expect(!skipped.width_trial);
        gen.mtp_lookup.after_lookup = false;
        const trialled = mtpRoundPlanInner(&gen);
        try testing.expect(trialled.width_trial);
    }
}

test "mtpDepthPolicyAt: sparse long-context on NAX keeps .accept past 8K, dense and non-NAX stay .legacy" {
    // Pure model predicate: configured `.accept` falls back at >= 8K unless long_ctx_gated.
    try testing.expectEqual(MtpDepthPolicy.accept, mtpDepthPolicyForModel(.accept, 4_096, false));
    try testing.expectEqual(MtpDepthPolicy.legacy, mtpDepthPolicyForModel(.accept, MTP_ACCEPT_MAX_KV, false));
    try testing.expectEqual(MtpDepthPolicy.accept, mtpDepthPolicyForModel(.accept, 262_144, true));
    try testing.expectEqual(MtpDepthPolicy.legacy, mtpDepthPolicyForModel(.legacy, 4_096, true));
    // Runtime policy matches `mtpRoundPlanInner`: `.long` + NAX is `.accept` everywhere; dense `.legacy` stays `.legacy`.
    if (mtpLongCtxAccept(.long)) {
        try testing.expectEqual(MtpDepthPolicy.accept, mtpDepthPolicyAt(.long, 4_096));
        try testing.expectEqual(MtpDepthPolicy.accept, mtpDepthPolicyAt(.long, 65_536));
        try testing.expectEqual(MtpDepthPolicy.accept, mtpDepthPolicyAt(.long, 262_144));
    } else {
        try testing.expectEqual(MtpDepthPolicy.legacy, mtpDepthPolicyAt(.long, 4_096));
        try testing.expectEqual(MtpDepthPolicy.legacy, mtpDepthPolicyAt(.long, 65_536));
    }
    try testing.expectEqual(MtpDepthPolicy.legacy, mtpDepthPolicyAt(.legacy, 4_096));
    try testing.expectEqual(MtpDepthPolicy.legacy, mtpDepthPolicyAt(.legacy, 65_536));
}

test "mtpAcceptPlan: .accept collapses an extending plan to its single chunk" {
    const plan = mtpAcceptPlan(.{ .m_lo = 3, .m_hi = 6, .tau_ln = -1.2 });
    try testing.expectEqual(@as(u32, 3), plan.m_lo);
    try testing.expectEqual(@as(u32, 3), plan.m_hi);
    try testing.expectEqual(@as(f32, 0), plan.tau_ln);
}

test "MtpCostSource.roundCost: monotone lower envelope stays positive and ordered under severe narrow spikes" {
    const kv: u32 = 262_144;
    for ([_]f32{ 45.0, 220.0 }) |spike_ms| {
        var tbl = round_cost.Table{ .layout = .long };
        for (0..4) |_| _ = tbl.observe(2, kv, spike_ms, 2.0, true, false);
        for (0..4) |_| _ = tbl.observe(8, kv, 22.0, 2.5, true, false);

        const src = MtpCostSource.initWithLongAccept(MTP_EV_DEFAULT_COSTS, kv, &tbl, true);
        var prev = src.roundCost(1, false);
        try testing.expect(std.math.isFinite(prev) and prev > 0);
        for (2..9) |w| {
            const cur = src.roundCost(@intCast(w), false);
            try testing.expect(std.math.isFinite(cur) and cur > prev);
            prev = cur;
        }
        var accept_only_src = src;
        accept_only_src.table_tokens = false;
        const a = [_]f32{ 0.85, 0.80, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
        const plan = mtpEvPlanSrc(&a, 8, accept_only_src, 8);
        try testing.expect(plan.m_lo <= 2);
    }
}
