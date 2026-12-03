//! Unified MLX-free speculative-decoding cost gate (Rank 0, host tier).
//!
//! Layers:
//! 1. `Profitability`: shared ms/tok profitability inequalities and finite/positive guards.
//! 2. `EpisodeGate` (aliased as `Gate`): episode/probe/reprice/backoff gate for native DFlash2,
//!    solo block drafters (`drafter_rows.Policy`), and grouped block drafters (`GroupSchedState`).
//! 3. `StickyWarmupGate`: 2-phase post-warmup sticky gate for generic DFlash2 (`dflash_policy.DflashGateWindow`).
//! 4. `BucketConfirmGate` + `PriceWindow` + `dualPriceVote`: KV-bucketed dual-price confirmation
//!    gate for solo MTP adaptive serial switching (`spec_types.MtpAdaptive` / `MtpPriceWindow`).
const std = @import("std");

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
    /// (`cand_ms_per_tok * (1 + margin_in) < base_ms_per_tok`, equivalent to
    /// `cand_rate > base_rate * (1 + margin_in)`) AND `cand_wall_ms <= stall_ceiling_ms`.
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

/// Rounds folded before a verdict, and per trial: fewer is one dry opening.
const window_rounds = 8;
/// Plain ticks that price a serial token; the first follows a round and is not counted.
const probe_ticks = 3;
/// Tokens a losing request decodes plain before its first trial, doubled per failed trial up to the cap.
const retrial_tokens = 64;
const retrial_cap = 8 * retrial_tokens;
/// Tokens between serial re-probes while rounds pay: the price grows with context.
const reprobe_tokens = 512;
/// Weight a round keeps in the sums after the next one lands.
const decay = 0.95;

/// Optional fast micro-backoff for bimodal parallel block drafts (`edge`/`owed`/`period`).
pub const FastBackoffConfig = struct {
    edge_start: f32 = 10.0,
    edge_keep: f32 = 0.8,
    edge_gain: f32 = 0.2,
    max_period: u32 = 16,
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
    /// Tick-2 plain measurement held until tick 3 of a `.plain` episode completes reprice.
    reprice_first: f64 = 0,
    /// Batch-membership signature for grouped gates (`resetOnBatchChange`).
    batch_sig: u64 = 0,
    /// Fast micro-backoff state (active iff `cfg.fast_backoff != null`).
    owed: u32 = 0,
    period: u32 = 1,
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

    /// True while a probe tick runs: it must be a plain tick, not a verbatim-lookup round.
    pub fn probing(self: *const EpisodeGate) bool {
        return self.mode == .probe;
    }

    pub fn nextIsPlainAfter(self: *const EpisodeGate, steps: u32) bool {
        if (self.cfg.fast_backoff != null and self.owed >= steps) return true;
        return switch (self.mode) {
            .probe => self.probe_seen +| steps < @max(self.cfg.probe_ticks, 2),
            .plain => blk: {
                // With episode reprice armed, tick 3 can end `.plain` early, so never pipeline across it.
                if (self.cfg.episode_reprice and self.plain_tokens < 3 and self.plain_tokens +| steps >= 3) break :blk false;
                break :blk self.plain_tokens +| steps < self.retrial;
            },
            .rounds => false,
        };
    }

    pub fn nextIsPlainAfterPlain(self: *const EpisodeGate) bool {
        return self.nextIsPlainAfter(1);
    }

    /// One assistant round: wall ms and tokens it emitted (the pending token plus accepted drafts).
    pub fn observeRound(self: *EpisodeGate, ms: f64, tokens: u32) void {
        self.observeRoundWithRef(ms, tokens, null);
    }

    /// One assistant round with an optional reference plain-step ms (`plain_ref_ms`) for fast micro-backoff.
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
            const saved = @as(f32, @floatFromInt(tokens)) * ref_ms - round_ms_f32;
            if (std.math.isFinite(saved)) {
                self.edge = fb.edge_keep * self.edge + fb.edge_gain * saved;
            }
            if (self.edge < 0) {
                self.owed = self.period;
                self.period = @min(self.period * 2, fb.max_period);
            } else {
                self.period = 1;
            }
        };
    }

    /// One plain one-row tick: wall ms for its token.
    pub fn observePlain(self: *EpisodeGate, ms: f64) void {
        self.observePlainBatch(ms, 1);
    }

    /// One plain tick emitting `batch_tokens` tokens at `ms` per emitted token.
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
            // Skip tick 1 (follows a round), capture tick 2, and cleanly replace stale `serial_ms` on tick 3.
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

    /// A verbatim-lookup round: priced by neither side, but it moves the clocks.
    pub fn observeLookup(self: *EpisodeGate, tokens: u32) void {
        self.plain_tokens +|= tokens;
        self.since_probe +|= tokens;
    }

    /// Replaces stale `serial_ms` with a fresh measurement and ends `.plain` early if rounds no longer lose.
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

    /// When a new set of requests enters this gate's concurrency slot, clears any stale `.plain` cooldown
    /// inherited from an earlier low-acceptance batch while keeping the calibrated `serial_ms` baseline.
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
        // One dry window is noise near the break-even; a trial's window is already the second look.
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

    /// Stateless single-window verdict over `attempted` rounds, `accepted` drafts, and `wall_ms`.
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
                // Valid serial price owns the decision: non-positive or non-finite wall_ms returns
                // false directly and never falls through to `fallback_break_even_accepted`.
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

/// This request's realized ms per emitted token over a trailing window of speculative
/// rounds. Width trials are skipped, extension rounds kept. A new request starts empty.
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

    /// Realized ms per emitted token, or null until the window is full. Summed, not averaged per round.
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

/// One round's dual-price vote. Both prices must be measured: the table's cell (cross-request, but
/// its `tok` column is a workload mixture) and this request's window (per-request, empty until full).
/// `serial` needs BOTH (`table_ms_tok > bar and window_ms_tok > bar`); anything missing = `.undecided`.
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
/// The standing choice and the streak behind it. Pure.
pub const BucketConfirmGate = struct {
    arm: BucketArm = .undecided,
    confirm: u32 = 0,
    bucket: ?usize = null,
    /// A re-entry was refused because the head's position bookkeeping is out of sync; latched.
    reentry_declined: bool = false,
    /// The switch left MTP on a module-owned head, so the arm is sticky: no re-entry, probe
    /// or round for the rest of the request. That is what buys the head's release.
    sticky_serial: bool = false,
    /// Round index of the last `round()`: `mtpRoundPlan` has two call sites per round.
    last_round: ?u32 = null,
    switches: u32 = 0,
    /// The request's own KV bucket at its first serial tick. The crossing watches it: the
    /// read bucket resolves a never-measured bucket back onto the one the switch read.
    serial_own: ?usize = null,

    pub const vote = dualPriceVote;

    pub fn round(self: *BucketConfirmGate, round_idx: u32, bucket: usize, v: BucketVote, need: u32) BucketAction {
        if (self.sticky_serial) return .none;
        if (self.last_round) |r| {
            if (r == round_idx) return .none;
        }
        self.last_round = round_idx;
        // A crossing invalidates the streak.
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

    /// Latch a refused re-entry: back to the serial arm, never ask again for this request.
    pub fn declineReentry(self: *BucketConfirmGate) void {
        self.arm = .serial;
        self.reentry_declined = true;
    }

    /// Make the serial arm permanent for this request (a `to_serial` on a module-owned head).
    pub fn stickSerial(self: *BucketConfirmGate) void {
        self.arm = .serial;
        self.sticky_serial = true;
    }

    /// `serialTick` plus a crossing of the request's own bucket (`own`).
    pub fn serialTickAt(self: *BucketConfirmGate, bucket: usize, own: usize) BucketAction {
        if (self.arm == .serial and !self.sticky_serial and !self.reentry_declined) {
            const at = self.serial_own orelse own;
            self.serial_own = at;
            if (own != at) return self.reopen(bucket);
        }
        return self.serialTick(bucket);
    }

    pub fn serialTick(self: *BucketConfirmGate, bucket: usize) BucketAction {
        // Sticky outranks both re-entry triggers, the bucket crossing included.
        if (self.sticky_serial) return .none;
        if (self.reentry_declined) return .none;
        if (self.arm != .serial) return .none;
        if (self.bucket) |b| {
            if (b == bucket) return .none; // only a bucket crossing re-opens the decision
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

// Measured workload profiles (3-row verify): round ms, tokens per round (1 + accepted drafts), serial ms/tok.
const prose = .{ .round = 50.4, .tokens = 2.02, .serial = 28.08 };
const novel = .{ .round = 59.9, .tokens = 1.77, .serial = 31.60 };
const count32k = .{ .round = 82.6, .tokens = 2.98, .serial = 40.81 };
// Clearly under the break-even yield (about 0.9 accepted drafts per round there).
const dry = .{ .round = 59.9, .tokens = 1.5, .serial = 31.60 };

test "spec cost gate: a round loses only above the serial price plus the margin" {
    try std.testing.expect(!roundLoses(prose.round, prose.tokens, prose.serial));
    try std.testing.expect(roundLoses(novel.round, novel.tokens, novel.serial));
    try std.testing.expect(!roundLoses(count32k.round, count32k.tokens, count32k.serial));
    try std.testing.expect(!roundLoses(31.0 * 1.05, 1.0, 31.0));
    try std.testing.expect(roundLoses(31.0 * 1.051, 1.0, 31.0));
}

/// Runs `ticks` ticks of a workload; `plain_log` records which ticks were plain.
fn drive(g: *Gate, ticks: usize, w: anytype, plain_log: *std.ArrayList(bool)) !void {
    var emitted: f64 = 0;
    for (0..ticks) |_| {
        const a = g.next();
        try plain_log.append(std.testing.allocator, a == .plain);
        switch (a) {
            .round => {
                const before = @floor(emitted);
                emitted += w.tokens;
                g.observeRound(w.round, @intFromFloat(@floor(emitted) - before));
            },
            .plain => g.observePlain(w.serial),
        }
    }
}

fn longestPlainRun(log: []const bool) usize {
    var best: usize = 0;
    var run: usize = 0;
    for (log) |plain| {
        run = if (plain) run + 1 else 0;
        best = @max(best, run);
    }
    return best;
}

test "spec cost gate: warm-up rounds, three probe ticks, then rounds stay on for a paying text" {
    var g = Gate{};
    var log: std.ArrayList(bool) = .empty;
    defer log.deinit(std.testing.allocator);
    try drive(&g, 11, prose, &log);
    for (log.items[0..8]) |plain| try std.testing.expect(!plain);
    for (log.items[8..11]) |plain| try std.testing.expect(plain);
    log.clearRetainingCapacity();
    try drive(&g, 100, prose, &log);
    try std.testing.expectEqual(@as(usize, 0), longestPlainRun(log.items));
}

test "spec cost gate: the first probe tick is a transition and is not priced" {
    var g = Gate{};
    var log: std.ArrayList(bool) = .empty;
    defer log.deinit(std.testing.allocator);
    try drive(&g, 8, prose, &log);
    try std.testing.expectEqual(Action.plain, g.next());
    try std.testing.expect(g.probing());
    g.observePlain(400.0);
    _ = g.next();
    g.observePlain(28.0);
    _ = g.next();
    g.observePlain(30.0);
    try std.testing.expect(!g.probing());
    try std.testing.expectApproxEqAbs(@as(f64, 29.0), g.serial_ms.?, 1e-9);
    try std.testing.expectEqual(Action.round, g.next());
}

test "spec cost gate: a losing text goes plain, retries after a stretch, and backs off" {
    var g = Gate{};
    var log: std.ArrayList(bool) = .empty;
    defer log.deinit(std.testing.allocator);
    try drive(&g, 11, dry, &log);
    log.clearRetainingCapacity();
    try drive(&g, 400, dry, &log);
    // The first losing window is a strike; the second, a window later, sends the request plain.
    for (log.items[0..8]) |plain| try std.testing.expect(!plain);
    try std.testing.expect(log.items[8]);
    var plain_run: usize = 0;
    var runs: usize = 0;
    var first_run: usize = 0;
    var second_run: usize = 0;
    var prev = false;
    for (log.items) |plain| {
        if (plain) {
            plain_run += 1;
        } else if (prev) {
            runs += 1;
            if (runs == 1) first_run = plain_run else if (runs == 2) second_run = plain_run;
            plain_run = 0;
        }
        prev = plain;
    }
    try std.testing.expect(first_run > 0);
    try std.testing.expect(second_run >= 2 * first_run);
    var rounds: usize = 0;
    for (log.items) |plain| rounds += @intFromBool(!plain);
    try std.testing.expect(rounds < log.items.len / 4);
}

test "spec cost gate: a trial that pays returns to rounds" {
    var g = Gate{};
    var log: std.ArrayList(bool) = .empty;
    defer log.deinit(std.testing.allocator);
    try drive(&g, 11, dry, &log);
    log.clearRetainingCapacity();
    try drive(&g, 2000, prose, &log);
    try std.testing.expect(longestPlainRun(log.items[200..]) <= 3);
}

test "spec cost gate: a dry spell inside a paying text does not flip it" {
    var g = Gate{};
    var log: std.ArrayList(bool) = .empty;
    defer log.deinit(std.testing.allocator);
    try drive(&g, 11 + 40, prose, &log);
    log.clearRetainingCapacity();
    try drive(&g, 3, .{ .round = 53.0, .tokens = 1.0, .serial = 28.08 }, &log);
    try std.testing.expectEqual(@as(usize, 0), longestPlainRun(log.items));
}

test "spec cost gate: lookup rounds are not priced but count toward the stretch" {
    var g = Gate{};
    var log: std.ArrayList(bool) = .empty;
    defer log.deinit(std.testing.allocator);
    try drive(&g, 11 + 8, dry, &log);
    try std.testing.expectEqual(Action.plain, g.next());
    g.observeLookup(1000);
    try std.testing.expectEqual(Action.round, g.next());
}

test "spec cost gate: one losing window among paying ones does not send a request plain" {
    var g = Gate{};
    var log: std.ArrayList(bool) = .empty;
    defer log.deinit(std.testing.allocator);
    try drive(&g, 11 + 40, prose, &log);
    log.clearRetainingCapacity();
    try drive(&g, 8, .{ .round = 53.0, .tokens = 1.0, .serial = 28.08 }, &log);
    try drive(&g, 40, prose, &log);
    try std.testing.expectEqual(@as(usize, 0), longestPlainRun(log.items));
}

test "spec cost gate: reprobe_scale scales reprobe_tokens before re-probing" {
    var g1 = Gate{};
    var g8 = Gate{ .reprobe_scale = 8 };
    var log: std.ArrayList(bool) = .empty;
    defer log.deinit(std.testing.allocator);

    // Warm up 8 rounds + 3 probe ticks so serial_ms is set and since_probe starts at 0.
    try drive(&g1, 11, prose, &log);
    try drive(&g8, 11, prose, &log);
    try std.testing.expectEqual(@as(u32, 0), g1.since_probe);
    try std.testing.expectEqual(@as(u32, 0), g8.since_probe);

    // After 512 tokens, default reprobe_scale = 1 triggers a re-probe while reprobe_scale = 8 stays in .rounds.
    for (0..64) |_| {
        try std.testing.expectEqual(Action.round, g1.next());
        g1.observeRound(prose.round, 8);
        try std.testing.expectEqual(Action.round, g8.next());
        g8.observeRound(prose.round, 8);
    }
    try std.testing.expectEqual(Action.plain, g1.next());
    try std.testing.expect(g1.probing());
    try std.testing.expectEqual(Action.round, g8.next());
    try std.testing.expect(!g8.probing());

    // Continue g8 up to 8 * 512 - 8 = 4088 tokens: still .round.
    for (64..511) |_| {
        try std.testing.expectEqual(Action.round, g8.next());
        g8.observeRound(prose.round, 8);
    }
    try std.testing.expectEqual(Action.round, g8.next());
    g8.observeRound(prose.round, 8);

    // At 8 * 512 = 4096 tokens, g8 triggers its re-probe.
    try std.testing.expectEqual(Action.plain, g8.next());
    try std.testing.expect(g8.probing());
}

test "Profitability: msPerTokLoses and boundedRateBeats enforce finite/positive guards and exact direction" {
    const nan64 = std.math.nan(f64);
    const inf64 = std.math.inf(f64);
    const nan32 = std.math.nan(f32);
    const inf32 = std.math.inf(f32);

    // msPerTokLoses guards invalid inputs.
    try std.testing.expect(!Profitability.msPerTokLoses(nan64, 2.0, 10.0, 0.05));
    try std.testing.expect(!Profitability.msPerTokLoses(inf64, 2.0, 10.0, 0.05));
    try std.testing.expect(!Profitability.msPerTokLoses(20.0, 0.0, 10.0, 0.05));
    try std.testing.expect(!Profitability.msPerTokLoses(20.0, nan64, 10.0, 0.05));
    try std.testing.expect(!Profitability.msPerTokLoses(20.0, 2.0, 0.0, 0.05));
    try std.testing.expect(!Profitability.msPerTokLoses(20.0, 2.0, -5.0, 0.05));
    try std.testing.expect(!Profitability.msPerTokLoses(20.0, 2.0, 10.0, -0.05));
    try std.testing.expect(!Profitability.msPerTokLoses(0.0, 2.0, 10.0, 0.05));

    // boundedRateBeats direction: candidate must be strictly >5% FASTER (lower ms/tok) than baseline,
    // NOT up to 5% slower (cand_ms_per_tok * (1 + margin) < base_ms_per_tok).
    // Baseline 10.0 ms/tok -> beats threshold is < 10.0 / 1.05 (~9.5238 ms/tok).
    try std.testing.expect(Profitability.boundedRateBeats(9.4, 10.0, 40.0, 100.0, 0.05));
    try std.testing.expect(!Profitability.boundedRateBeats(9.53, 10.0, 40.0, 100.0, 0.05));
    // Exact boundary cand * (1 + margin) == base must reject (matches `rate <= baseline * 1.05`).
    try std.testing.expect(!Profitability.boundedRateBeats(10.0, 10.5, 40.0, 100.0, 0.05));
    // 5% SLOWER candidate MUST be rejected.
    try std.testing.expect(!Profitability.boundedRateBeats(10.5, 10.0, 40.0, 100.0, 0.05));
    // Stall ceiling enforced on cand_wall_ms independently of cand_ms_per_tok (e.g. mean_upper_ms vs ms + 2*sigma).
    try std.testing.expect(Profitability.boundedRateBeats(9.0, 10.0, 45.0, 45.0, 0.05));
    try std.testing.expect(!Profitability.boundedRateBeats(9.0, 10.0, 45.1, 45.0, 0.05));
    // Non-finite / non-positive / negative margin guards.
    try std.testing.expect(!Profitability.boundedRateBeats(nan32, 10.0, 40.0, 100.0, 0.05));
    try std.testing.expect(!Profitability.boundedRateBeats(9.0, inf32, 40.0, 100.0, 0.05));
    try std.testing.expect(!Profitability.boundedRateBeats(0.0, 10.0, 40.0, 100.0, 0.05));
    try std.testing.expect(!Profitability.boundedRateBeats(9.0, 0.0, 40.0, 100.0, 0.05));
    try std.testing.expect(!Profitability.boundedRateBeats(9.0, 10.0, 0.0, 100.0, 0.05));
    try std.testing.expect(!Profitability.boundedRateBeats(9.0, 10.0, 40.0, 0.0, 0.05));
    try std.testing.expect(!Profitability.boundedRateBeats(9.0, 10.0, 40.0, 100.0, -0.01));
}

test "EpisodeGate: NaN, zero-token, and tick-3 boundary regression guards" {
    const nan = std.math.nan(f64);
    const inf = std.math.inf(f64);

    // 1. Non-finite / zero-token rounds and plain ticks never corrupt state or spuriously reprice.
    var g = EpisodeGate.init(.{ .episode_reprice = true, .fast_backoff = .{} });
    g.observeRoundWithRef(nan, 2, 20.0);
    g.observeRoundWithRef(inf, 2, 20.0);
    g.observeRoundWithRef(0.0, 2, 20.0);
    g.observeRoundWithRef(20.0, 0, 20.0);
    try std.testing.expectEqual(@as(u32, 0), g.window);
    try std.testing.expectEqual(@as(f64, 0.0), g.ms);
    try std.testing.expectEqual(@as(f64, 0.0), g.tokens);
    try std.testing.expectEqual(@as(u32, 0), g.owed);
    try std.testing.expectEqual(@as(f32, 10.0), g.edge);

    g.mode = .plain;
    g.ms = 0.0;
    g.tokens = 0.0;
    g.serial_ms = 20.0;
    g.retrial = 64;
    g.plain_tokens = 0;
    // Zero-token / zero-ms history must never allow reprice() to exit `.plain` early.
    g.reprice(25.0);
    try std.testing.expectEqual(@as(f64, 25.0), g.serial_ms.?);
    try std.testing.expectEqual(@as(u32, 0), g.plain_tokens);
    // NaN / non-positive fresh_ms is ignored.
    g.reprice(nan);
    g.reprice(0.0);
    g.reprice(-5.0);
    try std.testing.expectEqual(@as(f64, 25.0), g.serial_ms.?);
    // Non-finite plain ticks leave plain_tokens and reprice_first untouched.
    g.observePlainBatch(nan, 1);
    g.observePlainBatch(inf, 1);
    g.observePlainBatch(0.0, 1);
    g.observePlainBatch(25.0, 0);
    try std.testing.expectEqual(@as(u32, 0), g.plain_tokens);
    try std.testing.expectEqual(@as(f64, 0.0), g.reprice_first);

    // 2. Tick-3 early-exit guard in nextIsPlainAfter: active iff episode_reprice == true.
    var reprice_on = EpisodeGate.init(.{ .episode_reprice = true, .fast_backoff = .{} });
    reprice_on.mode = .plain;
    reprice_on.retrial = 6;
    reprice_on.plain_tokens = 0;
    reprice_on.ms = 1000;
    reprice_on.tokens = 1;
    const want_s1 = [_]bool{ true, true, false, true, true, false };
    const want_s2 = [_]bool{ true, false, false, true, false, false };
    for (want_s1, want_s2) |w1, w2| {
        try std.testing.expectEqual(Action.plain, reprice_on.next());
        try std.testing.expectEqual(w1, reprice_on.nextIsPlainAfter(1));
        try std.testing.expectEqual(w2, reprice_on.nextIsPlainAfter(2));
        reprice_on.observePlain(20.0);
    }
    try std.testing.expectEqual(Action.round, reprice_on.next());

    var reprice_off = EpisodeGate.init(.{ .episode_reprice = false });
    reprice_off.mode = .plain;
    reprice_off.retrial = 6;
    reprice_off.plain_tokens = 2;
    try std.testing.expect(reprice_off.nextIsPlainAfter(1));
    try std.testing.expect(reprice_off.nextIsPlainAfter(2));
}

test "EpisodeGate: golden trace equivalence for solo block-drafter mode (episode_reprice + fast_backoff)" {
    // Reference oracle preserving pre-unification drafter_rows.Policy (Gate + owed/period/edge + reprice).
    const Oracle = struct {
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
        trial: bool = false,
        strike: bool = false,
        owed: u32 = 0,
        period: u32 = 1,
        first_fresh: f64 = 0,
        edge: f32 = 10.0,

        fn next(self: *@This()) Action {
            const a: Action = switch (self.mode) {
                .probe => .plain,
                .plain => blk: {
                    if (self.plain_tokens < self.retrial) break :blk .plain;
                    self.mode = .rounds;
                    self.trial = true;
                    self.window = 0;
                    self.ms = 0;
                    self.tokens = 0;
                    break :blk .round;
                },
                .rounds => blk: {
                    if (self.window >= window_rounds and (self.serial_ms == null or self.since_probe >= reprobe_tokens)) {
                        self.mode = .probe;
                        self.probe_seen = 0;
                        self.probe_sum = 0;
                        break :blk .plain;
                    }
                    break :blk .round;
                },
            };
            if (a == .round and self.owed > 0) {
                self.owed -= 1;
                return .plain;
            }
            return a;
        }

        fn nextIsPlainAfter(self: *const @This(), steps: u32) bool {
            if (self.owed >= steps) return true;
            if (self.mode == .plain and self.plain_tokens < 3 and self.plain_tokens + steps >= 3) return false;
            return switch (self.mode) {
                .probe => self.probe_seen + steps < probe_ticks,
                .plain => self.plain_tokens + steps < self.retrial,
                .rounds => false,
            };
        }

        fn observeRound(self: *@This(), round_ms: f32, toks: u32, plain_ref: f32) void {
            self.ms = self.ms * decay + round_ms;
            self.tokens = self.tokens * decay + @as(f64, @floatFromInt(toks));
            self.window += 1;
            self.since_probe += toks;
            self.verdict();
            const saved = @as(f32, @floatFromInt(toks)) * plain_ref - round_ms;
            if (std.math.isFinite(saved)) self.edge = 0.8 * self.edge + 0.2 * saved;
            if (self.edge < 0) {
                self.owed = self.period;
                self.period = @min(self.period * 2, 16);
            } else self.period = 1;
        }

        fn observePlain(self: *@This(), ms_val: f32) void {
            const was_plain = self.mode == .plain;
            self.plain_tokens += 1;
            if (self.mode == .probe) {
                self.probe_seen += 1;
                if (self.probe_seen > 1) self.probe_sum += ms_val;
                if (self.probe_seen >= probe_ticks) {
                    self.serial_ms = self.probe_sum / @as(f64, probe_ticks - 1);
                    self.since_probe = 0;
                    self.mode = .rounds;
                    self.verdict();
                }
            } else if (self.mode == .plain) {
                self.serial_ms = if (self.serial_ms) |s| 0.8 * s + 0.2 * ms_val else ms_val;
            }
            if (was_plain and self.mode == .plain) {
                switch (self.plain_tokens) {
                    2 => self.first_fresh = ms_val,
                    3 => {
                        const fresh = (self.first_fresh + ms_val) / 2.0;
                        self.serial_ms = fresh;
                        if (!roundLoses(self.ms, self.tokens, fresh)) self.plain_tokens = self.retrial;
                    },
                    else => {},
                }
            }
        }

        fn verdict(self: *@This()) void {
            if (self.mode != .rounds or self.window < window_rounds) return;
            const serial = self.serial_ms orelse return;
            if (!roundLoses(self.ms, self.tokens, serial)) {
                self.trial = false;
                self.strike = false;
                self.retrial = retrial_tokens;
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
            if (self.trial) self.retrial = @min(self.retrial * 2, retrial_cap);
            self.trial = false;
            self.mode = .plain;
            self.plain_tokens = 0;
        }
    };

    var ref = Oracle{};
    var got = EpisodeGate.init(.{ .episode_reprice = true, .fast_backoff = .{} });

    // Multi-regime schedule: 20 losing rounds (triggers probe + fast-backoff + plain episode),
    // 15 ticks with elevated fresh plain (triggers tick-3 episode reprice early exit),
    // 40 winning rounds, 30 dry rounds, then recovery.
    for (0..180) |step| {
        const a_ref = ref.next();
        const a_got = got.next();
        try std.testing.expectEqual(a_ref, a_got);
        try std.testing.expectEqual(ref.nextIsPlainAfter(1), got.nextIsPlainAfter(1));
        try std.testing.expectEqual(ref.nextIsPlainAfter(2), got.nextIsPlainAfter(2));

        const plain_ms: f32 = if (step >= 25 and step < 45) 35.0 else 20.0;
        if (a_got == .plain) {
            ref.observePlain(plain_ms);
            got.observePlain(plain_ms);
        } else {
            const winning = (step >= 45 and step < 85) or step >= 130;
            const round_ms: f32 = if (winning) 48.0 else 44.0;
            const toks: u32 = if (winning) 4 else 1;
            ref.observeRound(round_ms, toks, plain_ms);
            got.observeRoundWithRef(round_ms, toks, plain_ms);
        }
        try std.testing.expectEqual(@backingInt(ref.mode), @backingInt(got.mode));
        try std.testing.expectEqual(ref.owed, got.owed);
        try std.testing.expectEqual(ref.period, got.period);
        try std.testing.expectEqual(ref.plain_tokens, got.plain_tokens);
        try std.testing.expectEqual(ref.retrial, got.retrial);
        try std.testing.expectEqual(ref.edge, got.edge);
        if (ref.serial_ms) |s| {
            try std.testing.expectEqual(s, got.serial_ms.?);
        } else {
            try std.testing.expect(got.serial_ms == null);
        }
    }
}

test "EpisodeGate: golden trace equivalence for grouped batch-scaled reprice and batch signature reset" {
    const n: u32 = 8;
    var g = EpisodeGate.init(.{ .episode_reprice = true });
    g.reprobe_scale = n;

    // Warm up 8 losing rounds + 3 probe ticks + 8 more losing rounds (2 strikes -> .plain).
    for (0..8) |_| {
        try std.testing.expectEqual(Action.round, g.next());
        g.observeRound(240.0, n); // 30 ms/tok
    }
    for (0..3) |_| {
        try std.testing.expectEqual(Action.plain, g.next());
        g.observePlainBatch(20.0, n); // probe serial = 20 ms/tok
    }
    try std.testing.expectEqual(@TypeOf(g.mode).rounds, g.mode);
    try std.testing.expect(g.strike);
    for (0..8) |_| {
        try std.testing.expectEqual(Action.round, g.next());
        g.observeRound(240.0, n);
    }
    try std.testing.expectEqual(@TypeOf(g.mode).plain, g.mode);
    try std.testing.expectEqual(@as(u32, 0), g.plain_tokens);
    try std.testing.expectEqual(@as(f64, 0.0), g.reprice_first);

    // Tick 1 (plain_tokens = n): transition tick, skipped for reprice.
    g.observePlainBatch(32.0, n);
    try std.testing.expectEqual(@as(u32, n), g.plain_tokens);
    try std.testing.expectEqual(@as(f64, 0.0), g.reprice_first);

    // Tick 2 (plain_tokens = 2*n): captured in reprice_first.
    g.observePlainBatch(32.0, n);
    try std.testing.expectEqual(@as(u32, 2 * n), g.plain_tokens);
    try std.testing.expectEqual(@as(f64, 32.0), g.reprice_first);

    // Tick 3 (plain_tokens = 3*n): reprices cleanly to (32 + 34)/2 = 33.0 ms/tok;
    // 30 ms/tok rounds beat 33.0 * 1.05 -> ends .plain early and clears reprice_first.
    g.observePlainBatch(34.0, n);
    try std.testing.expectApproxEqAbs(@as(f64, 33.0), g.serial_ms.?, 1e-12);
    try std.testing.expectEqual(g.retrial, g.plain_tokens);
    try std.testing.expectEqual(@as(f64, 0.0), g.reprice_first);
    try std.testing.expectEqual(Action.round, g.next());

    // Batch-signature change resets stale .plain cooldown and reprice_first while keeping serial_ms.
    g.mode = .plain;
    g.plain_tokens = 16;
    g.reprice_first = 31.0;
    g.batch_sig = 0xaaaa;
    g.resetOnBatchChange(0xaaaa);
    try std.testing.expectEqual(@TypeOf(g.mode).plain, g.mode);
    try std.testing.expectEqual(@as(f64, 31.0), g.reprice_first);

    g.resetOnBatchChange(0xbbbb);
    try std.testing.expectEqual(@TypeOf(g.mode).rounds, g.mode);
    try std.testing.expectEqual(@as(u32, 0), g.plain_tokens);
    try std.testing.expectEqual(@as(f64, 0.0), g.reprice_first);
    try std.testing.expectApproxEqAbs(@as(f64, 33.0), g.serial_ms.?, 1e-12);
}

test "L-120: StickyWarmupGate carries no dead clean_attempted or clean_accepted fields" {
    try std.testing.expect(!@hasField(StickyWarmupGate, "clean_attempted"));
    try std.testing.expect(!@hasField(StickyWarmupGate, "clean_accepted"));
}

test "StickyWarmupGate: 2-phase 8+8 warmup snapshot and non-fallthrough on valid serial with non-positive wall" {
    const w: u64 = 8;
    const serial: f32 = 14.5;

    // Winning steady rounds after expensive warmup stay enabled.
    var win = StickyWarmupGate{};
    var wall: f64 = 80.0 * @as(f64, @floatFromInt(w));
    for (1..w) |i| {
        try std.testing.expect(!win.shouldDisable(i, 2 * i, 80.0 * @as(f64, @floatFromInt(i)), serial, 1.0));
        try std.testing.expect(!win.open);
    }
    try std.testing.expect(!win.shouldDisable(w, 2 * w, wall, serial, 1.0));
    try std.testing.expect(win.open);
    try std.testing.expectEqual(w, win.base_attempted);
    for (w..4 * w) |n| {
        wall += 30.0;
        try std.testing.expect(!win.shouldDisable(n + 1, 2 * w + (n + 1 - w) * 5 / 2, wall, serial, 1.0));
    }

    // Losing steady rounds disable at exact round 2 * w (8 warmup + 8 post-warmup).
    var loser = StickyWarmupGate{};
    var lw: f64 = 30.0 * @as(f64, @floatFromInt(w));
    try std.testing.expect(!loser.shouldDisable(w, w, lw, serial, 1.0));
    var dropped_at: u64 = 0;
    for (w..4 * w) |n| {
        lw += 60.0;
        if (loser.shouldDisable(n + 1, w + (n + 1 - w), lw, serial, 1.0)) {
            dropped_at = n + 1;
            break;
        }
    }
    try std.testing.expectEqual(2 * w, dropped_at);

    // Regression: when serial_ms_tok is valid positive finite and wall_ms - base_wall_ms <= 0 (or NaN),
    // must return false directly and NEVER fall through to fallback_break_even_accepted (even at 0 accepted).
    var zero_wall = StickyWarmupGate{};
    try std.testing.expect(!zero_wall.shouldDisable(w, 0, 100.0, serial, 2.0));
    try std.testing.expect(!zero_wall.shouldDisable(2 * w, 0, 100.0, serial, 2.0));
    try std.testing.expect(!zero_wall.shouldDisable(2 * w, 0, 90.0, serial, 2.0));
    try std.testing.expect(!zero_wall.shouldDisable(2 * w, 0, std.math.nan(f64), serial, 2.0));
    // Without a valid serial price, the same 0-accepted window falls back and disables.
    try std.testing.expect(zero_wall.shouldDisable(2 * w, 0, 100.0, null, 2.0));
    try std.testing.expect(zero_wall.shouldDisable(2 * w, 0, 100.0, std.math.nan(f32), 2.0));
    try std.testing.expect(zero_wall.shouldDisable(2 * w, 0, 100.0, 0.0, 2.0));
}

test "PriceWindow: reads nothing until FULL, skips width trials, prices per TOKEN" {
    const N = PRICE_WINDOW_LEN;
    var w = PriceWindow{};
    try std.testing.expect(w.msPerTok() == null);

    var i: u32 = 0;
    while (i < N - 1) : (i += 1) {
        w.observe(20.0, 2.0, false);
        try std.testing.expect(w.msPerTok() == null);
    }
    w.observe(20.0, 2.0, false);
    try std.testing.expectApproxEqAbs(@as(f32, 10.0), w.msPerTok().?, 1e-4);

    var t = PriceWindow{};
    i = 0;
    while (i < N * 2) : (i += 1) t.observe(999.0, 1.0, true);
    try std.testing.expect(t.msPerTok() == null);
    try std.testing.expectEqual(@as(u32, 0), t.filled);

    var d = PriceWindow{};
    d.observe(std.math.nan(f32), 2.0, false);
    d.observe(20.0, 0.0, false);
    d.observe(-1.0, 2.0, false);
    try std.testing.expectEqual(@as(u32, 0), d.filled);

    // Summed over the window: 8 rounds at 1 tok/30 ms + 8 at 4 tok/60 ms = 18.0 ms/tok, not 22.5.
    var m = PriceWindow{};
    i = 0;
    while (i < N / 2) : (i += 1) m.observe(30.0, 1.0, false);
    while (i < N) : (i += 1) m.observe(60.0, 4.0, false);
    try std.testing.expectApproxEqAbs(@as(f32, 18.0), m.msPerTok().?, 1e-4);

    i = 0;
    while (i < N) : (i += 1) m.observe(10.0, 2.0, false);
    try std.testing.expectApproxEqAbs(@as(f32, 5.0), m.msPerTok().?, 1e-4);
    m.reset();
    try std.testing.expect(m.msPerTok() == null);
}

test "dualPriceVote: requires BOTH table and window prices past the margin (dual-price AND)" {
    const m: f32 = @floatCast(DEFAULT_MARGIN);
    const nan = std.math.nan(f32);
    // Both lose -> serial.
    try std.testing.expectEqual(BucketVote.serial, dualPriceVote(12.0, 12.0, 10.0, m));
    // Only table loses or only window loses -> mtp (never collapses to 1 price!).
    try std.testing.expectEqual(BucketVote.mtp, dualPriceVote(12.0, 9.0, 10.0, m));
    try std.testing.expectEqual(BucketVote.mtp, dualPriceVote(9.0, 12.0, 10.0, m));
    try std.testing.expectEqual(BucketVote.mtp, dualPriceVote(9.0, 9.0, 10.0, m));
    // Margin boundary.
    try std.testing.expectEqual(BucketVote.mtp, dualPriceVote(12.0, 12.0, 11.5, m));
    try std.testing.expectEqual(BucketVote.serial, dualPriceVote(12.0, 12.0, 11.4, m));
    try std.testing.expectEqual(BucketVote.mtp, dualPriceVote(12.0, 12.0, 12.0, 0.0));
    // Missing or invalid inputs -> undecided.
    try std.testing.expectEqual(BucketVote.undecided, dualPriceVote(null, 12.0, 10.0, m));
    try std.testing.expectEqual(BucketVote.undecided, dualPriceVote(12.0, null, 10.0, m));
    try std.testing.expectEqual(BucketVote.undecided, dualPriceVote(12.0, 12.0, null, m));
    try std.testing.expectEqual(BucketVote.undecided, dualPriceVote(0.0, 12.0, 10.0, m));
    try std.testing.expectEqual(BucketVote.undecided, dualPriceVote(12.0, 0.0, 10.0, m));
    try std.testing.expectEqual(BucketVote.undecided, dualPriceVote(12.0, 12.0, 0.0, m));
    try std.testing.expectEqual(BucketVote.undecided, dualPriceVote(nan, 12.0, 10.0, m));
    try std.testing.expectEqual(BucketVote.undecided, dualPriceVote(12.0, nan, 10.0, m));
    try std.testing.expectEqual(BucketVote.undecided, dualPriceVote(12.0, 12.0, nan, m));
    try std.testing.expectEqual(BucketVote.undecided, dualPriceVote(12.0, 12.0, 10.0, nan));
    try std.testing.expectEqual(BucketVote.undecided, dualPriceVote(12.0, 12.0, 10.0, -0.01));
}

test "BucketConfirmGate: confirmation streak, round idempotency, bucket crossing, sticky_serial, and dual-bucket serialTickAt" {
    const need = BUCKET_CONFIRM_ROUNDS;
    var a = BucketConfirmGate{};
    for (0..need - 1) |r| {
        try std.testing.expectEqual(BucketAction.none, a.round(@intCast(r), 3, .serial, need));
    }
    try std.testing.expectEqual(BucketAction.to_serial, a.round(need - 1, 3, .serial, need));
    try std.testing.expectEqual(BucketArm.serial, a.arm);
    try std.testing.expectEqual(@as(u32, 1), a.switches);

    // Same round index twice must not advance the confirmation streak.
    var b = BucketConfirmGate{};
    for (0..need - 1) |i| {
        try std.testing.expectEqual(BucketAction.none, b.round(@intCast(i), 3, .serial, need));
        try std.testing.expectEqual(BucketAction.none, b.round(@intCast(i), 3, .serial, need));
    }
    try std.testing.expectEqual(BucketArm.undecided, b.arm);
    try std.testing.expectEqual(BucketAction.to_serial, b.round(need - 1, 3, .serial, need));

    // `.mtp` or `.undecided` or a bucket crossing resets the streak.
    var c = BucketConfirmGate{};
    _ = c.round(0, 3, .serial, need);
    _ = c.round(1, 3, .serial, need);
    try std.testing.expectEqual(BucketAction.none, c.round(2, 3, .mtp, need));
    try std.testing.expectEqual(BucketArm.mtp, c.arm);
    try std.testing.expectEqual(BucketAction.none, c.round(3, 3, .serial, need));
    try std.testing.expectEqual(BucketAction.none, c.round(4, 3, .serial, need));
    try std.testing.expectEqual(BucketAction.to_serial, c.round(5, 3, .serial, need));

    var d = BucketConfirmGate{};
    _ = d.round(0, 3, .serial, need);
    _ = d.round(1, 3, .serial, need);
    try std.testing.expectEqual(BucketAction.none, d.round(2, 3, .undecided, need));
    try std.testing.expectEqual(BucketAction.none, d.round(3, 3, .serial, need));
    try std.testing.expectEqual(BucketArm.undecided, d.arm);

    var e = BucketConfirmGate{};
    _ = e.round(0, 3, .serial, need);
    _ = e.round(1, 3, .serial, need);
    try std.testing.expectEqual(BucketAction.none, e.round(2, 4, .serial, need));
    try std.testing.expectEqual(@as(u32, 1), e.confirm);

    var f = BucketConfirmGate{};
    try std.testing.expectEqual(BucketAction.to_serial, f.round(0, 3, .serial, 0));

    // Only a bucket crossing (or own-bucket crossing in serialTickAt) re-opens serial.
    var off = BucketConfirmGate{};
    for (0..need) |r| _ = off.round(@intCast(r), 3, .serial, need);
    for (0..10) |_| try std.testing.expectEqual(BucketAction.none, off.serialTick(3));
    try std.testing.expectEqual(BucketArm.serial, off.arm);
    try std.testing.expectEqual(BucketAction.to_mtp, off.serialTick(4));
    try std.testing.expectEqual(BucketArm.undecided, off.arm);

    // Dual-bucket tracking (`serial_own`): crossing `own` re-opens even if read `bucket` stayed constant.
    var dual = BucketConfirmGate{};
    for (0..need) |r| _ = dual.round(@intCast(r), 2, .serial, need);
    try std.testing.expectEqual(BucketAction.none, dual.serialTickAt(2, 5));
    try std.testing.expectEqual(@as(?usize, 5), dual.serial_own);
    try std.testing.expectEqual(BucketAction.none, dual.serialTickAt(2, 5));
    try std.testing.expectEqual(BucketAction.to_mtp, dual.serialTickAt(2, 6));
    try std.testing.expectEqual(@as(?usize, null), dual.serial_own);

    // `declineReentry` latches serial against future crossings.
    dual.declineReentry();
    try std.testing.expect(dual.reentry_declined);
    try std.testing.expectEqual(BucketAction.none, dual.serialTickAt(9, 10));

    // `stickSerial` outranks both bucket crossings and future round() calls.
    var sticky = BucketConfirmGate{};
    sticky.stickSerial();
    try std.testing.expect(sticky.sticky_serial);
    try std.testing.expectEqual(BucketAction.none, sticky.serialTickAt(9, 10));
    try std.testing.expectEqual(BucketAction.none, sticky.round(0, 9, .mtp, need));
    try std.testing.expectEqual(BucketArm.serial, sticky.arm);
}

test "EpisodeGate: probe_ticks == 0 clamps safely without underflow" {
    var g = EpisodeGate.init(.{ .probe_ticks = 0 });
    g.mode = .probe;
    g.observePlainBatch(10.0, 1);
    try std.testing.expect(g.serial_ms == null or std.math.isFinite(g.serial_ms.?));
}

test "EpisodeGate: probe_ticks == 1 clamps safely without NaN poisoning serial_ms" {
    var g = EpisodeGate.init(.{ .probe_ticks = 1 });
    g.mode = .probe;
    g.observePlainBatch(10.0, 1);
    if (g.serial_ms) |ms| try std.testing.expect(std.math.isFinite(ms));
    g.observePlainBatch(10.0, 1);
    try std.testing.expect(g.serial_ms != null and std.math.isFinite(g.serial_ms.?));
}

test "EpisodeGate: nextIsPlainAfter saturates plain_tokens + steps without u32 overflow" {
    var g = EpisodeGate.init(.{ .probe_ticks = 2 });
    g.mode = .plain;
    g.observePlainBatch(10.0, std.math.maxInt(u32));
    try std.testing.expect(!g.nextIsPlainAfter(1));
}

test "EpisodeGate: observeLookup saturates plain_tokens and since_probe without u32 overflow" {
    var g = EpisodeGate.init(.{});
    g.observePlainBatch(10.0, std.math.maxInt(u32));
    g.observeLookup(1);
    try std.testing.expectEqual(std.math.maxInt(u32), g.plain_tokens);
}
