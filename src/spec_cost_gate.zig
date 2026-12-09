//! Unified MLX-free speculative-decoding cost gate (Rank 0, host tier).
//! Re-exported from `src/spec/cost_model.zig`.
const std = @import("std");
const cost_model = @import("spec/cost_model.zig");

pub const DEFAULT_MARGIN = cost_model.DEFAULT_MARGIN;
pub const margin = cost_model.margin;
pub const Profitability = cost_model.Profitability;
pub const roundLoses = cost_model.roundLoses;
pub const Action = cost_model.Action;
pub const FastBackoffConfig = cost_model.FastBackoffConfig;
pub const EpisodeConfig = cost_model.EpisodeConfig;
pub const EpisodeGate = cost_model.EpisodeGate;
pub const Gate = cost_model.Gate;
pub const StickyWarmupGate = cost_model.StickyWarmupGate;
pub const BUCKET_CONFIRM_ROUNDS = cost_model.BUCKET_CONFIRM_ROUNDS;
pub const PRICE_WINDOW_LEN = cost_model.PRICE_WINDOW_LEN;
pub const PriceWindow = cost_model.PriceWindow;
pub const BucketVote = cost_model.BucketVote;
pub const BucketArm = cost_model.BucketArm;
pub const BucketAction = cost_model.BucketAction;
pub const dualPriceVote = cost_model.dualPriceVote;
pub const BucketConfirmGate = cost_model.BucketConfirmGate;

// Defaults mirrored for legacy test harness references below.
const window_rounds = 8;
const probe_ticks = 3;
const retrial_tokens = 64;
const retrial_cap = 8 * retrial_tokens;
const reprobe_tokens = 512;
const decay = 0.95;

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
