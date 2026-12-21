//! The expert prefetch's read budget, its pick order and the read-rate probe's arithmetic. Plain data, no MLX.
const std = @import("std");

/// The most candidates `rankWanted` takes (rows times ranked candidates of a prefetch job).
pub const candidates_max = 16 * 12;

/// `--ssd-prefetch auto`: the adaptive credit's starting percent and range.
pub const auto_start_pct: u8 = 65;
pub const auto_min_pct: f64 = 10;
pub const auto_max_pct: f64 = 100;

/// Per-forward prefetch observations feeding the adaptive credit: routed experts a prefetch supplied
/// (`hit`), prefetched experts no route wanted (`wasted`), prefetch reads that landed after their layer
/// routed (`late`), host claims with or without any prefetch work for their layer, and prefetch jobs queued.
pub const PfSignals = struct {
    hit: u64 = 0,
    wasted: u64 = 0,
    late: u64 = 0,
    claims: u64 = 0,
    nowork: u64 = 0,
    jobs_queued: u64 = 0,
};

/// A percent change the adaptive credit made plus the EMA snapshot behind it, so the caller can
/// log one line per adjustment without touching the credit's live state.
pub const Adjustment = struct { from: f64, to: f64, waste: f64, late: f64, cover: f64 };

/// The read budget of the prefetch, in bytes of SSD traffic. A forward's budget is `--ssd-prefetch` percent of the
/// machine's best read rate over the forward's wall time, less the demand fills the forward already read; one round's
/// unspent grant carries to the next. Each job (one layer's prediction) may spend its share of the grant plus what the
/// jobs before it left unspent, so late layers are not starved. A read is a whole expert or nothing.
pub const PrefetchCredit = struct {
    pct: f64,
    max_bps: f64,
    target_layers: f64,
    credit: f64 = 0,
    share: f64 = 0,
    slice: f64 = 0,
    reserved: f64 = 0,
    /// `--ssd-prefetch auto`: adapt `pct` to observed claim outcomes instead of holding it fixed.
    auto: bool = false,
    /// Volume-weighted count EMAs so 1-2 expert warm-cache trickles do not swamp heavy miss bursts.
    waste_hit_ema: f64 = 0,
    wasted_count_ema: f64 = 0,
    late_hit_ema: f64 = 0,
    late_count_ema: f64 = 0,
    waste_ema: f64 = 0,
    late_ema: f64 = 0,
    cover_ema: f64 = 0,
    cooldown: u32 = 0,
    /// Qualifying forwards fed to `adapt` so far, plus per-metric sample counts so zero-denominator
    /// forwards never poison an EMA with a fake zero observation.
    samples: u32 = 0,
    waste_samples: u32 = 0,
    late_samples: u32 = 0,
    cover_samples: u32 = 0,

    pub fn init(pct: u8, max_bps: f64, target_layers: usize) PrefetchCredit {
        return .{ .pct = @floatFromInt(pct), .max_bps = max_bps, .target_layers = @floatFromInt(@max(target_layers, 1)) };
    }

    /// `init` with the adaptive controller engaged (`--ssd-prefetch auto`).
    /// Starts with a 9-forward cooldown so the controller gathers a full 10-forward window before its first step.
    pub fn initAuto(pct: u8, max_bps: f64, target_layers: usize) PrefetchCredit {
        var c = init(pct, max_bps, target_layers);
        c.auto = true;
        c.cooldown = 9;
        return c;
    }

    /// Every read is granted; tests that look at what the prefetch reads, not at its budget.
    pub const unmetered: PrefetchCredit = .{ .pct = 100, .max_bps = std.math.inf(f64), .target_layers = 1, .credit = std.math.inf(f64), .share = std.math.inf(f64) };

    /// Closes a forward of `round_ns` that read `demand_bytes` for its routes.
    pub fn refill(self: *PrefetchCredit, round_ns: u64, demand_bytes: u64) void {
        _ = self.refillObserved(round_ns, demand_bytes, .{});
    }

    /// `refill` plus the forward's prefetch observations; with the adaptive controller engaged also
    /// adapts the percent and reports the change (or null), so the caller can log one line per adjustment.
    pub fn refillObserved(self: *PrefetchCredit, round_ns: u64, demand_bytes: u64, sig: PfSignals) ?Adjustment {
        if (std.math.isInf(self.max_bps)) {
            self.slice = 0;
            return null;
        }
        const allowed: f64 = if (round_ns == 0) 0 else self.pct / 100 * self.max_bps * @as(f64, @floatFromInt(round_ns)) / 1e9;
        const grant = @max(0, allowed - @as(f64, @floatFromInt(demand_bytes)));
        self.credit = @min(self.credit, grant) + grant;
        self.share = grant / self.target_layers;
        self.slice = 0;
        if (self.auto) return self.adapt(sig);
        return null;
    }

    /// EMA over per-forward claim outcomes, adjusting `pct` at most once per ten qualifying forwards:
    /// cut on waste (predictions miss) or lateness (the SSD is saturated), grow while coverage stays
    /// low with clean predictions. Forwards with zero prefetch outcomes (non-prefetchable widths,
    /// 100%-cached warmups, zero-grant rounds) or too few claims leave every EMA and cooldown untouched.
    fn adapt(self: *PrefetchCredit, sig: PfSignals) ?Adjustment {
        const waste_denom = sig.hit + sig.wasted;
        const late_denom = sig.hit + sig.late;
        const observed = waste_denom + sig.late;
        if (observed == 0) return null;
        // A flat 20-claim bar would lock out models with few streamed layers; scale it to the layer count.
        const min_claims: u64 = @intFromFloat(@min(20.0, @max(self.target_layers / 2.0, 1.0)));
        if (sig.claims < min_claims) return null;
        const alpha = 0.1;
        if (waste_denom > 0) {
            const h: f64 = @floatFromInt(sig.hit);
            const w: f64 = @floatFromInt(sig.wasted);
            if (self.waste_samples == 0) {
                self.waste_hit_ema = h;
                self.wasted_count_ema = w;
            } else {
                self.waste_hit_ema += alpha * (h - self.waste_hit_ema);
                self.wasted_count_ema += alpha * (w - self.wasted_count_ema);
            }
            const denom = self.waste_hit_ema + self.wasted_count_ema;
            self.waste_ema = if (denom > 0) self.wasted_count_ema / denom else 0;
            self.waste_samples += 1;
        }
        if (late_denom > 0) {
            // Late is a volume-weighted share of everything the prefetch supplied (hits plus lates), inside 0..1.
            const h: f64 = @floatFromInt(sig.hit);
            const l: f64 = @floatFromInt(sig.late);
            if (self.late_samples == 0) {
                self.late_hit_ema = h;
                self.late_count_ema = l;
            } else {
                self.late_hit_ema += alpha * (h - self.late_hit_ema);
                self.late_count_ema += alpha * (l - self.late_count_ema);
            }
            const denom = self.late_hit_ema + self.late_count_ema;
            self.late_ema = if (denom > 0) self.late_count_ema / denom else 0;
            self.late_samples += 1;
        }
        // Only feed coverage when this forward actively queued or supplied prefetches (never let a
        // non-prefetchable forward carrying aborted-forward waste pull cover_ema down and ramp pct).
        const cover_active = sig.jobs_queued > 0 or sig.hit + sig.late > 0;
        if (cover_active) {
            const cover = 1.0 - @as(f64, @floatFromInt(@min(sig.nowork, sig.claims))) / @as(f64, @floatFromInt(sig.claims));
            if (self.cover_samples == 0) {
                self.cover_ema = cover;
            } else {
                self.cover_ema += alpha * (cover - self.cover_ema);
            }
            self.cover_samples += 1;
        }
        self.samples += 1;
        if (self.cooldown > 0) {
            self.cooldown -= 1;
            return null;
        }
        const from = self.pct;
        if (self.waste_samples > 0 and self.waste_ema > 0.60) {
            self.pct = @max(auto_min_pct, self.pct * 0.9);
        } else if (self.late_samples > 0 and self.late_ema > 0.10) {
            self.pct = @max(auto_min_pct, self.pct * 0.95);
        } else if (cover_active and self.cover_samples > 0 and self.waste_samples > 0 and self.late_samples > 0 and self.cover_ema < 0.40 and self.waste_ema < 0.40 and self.late_ema < 0.04 and self.pct < auto_max_pct) {
            // Hysteresis on waste (cut > 60%, grow < 40%) and lateness (cut > 10%, grow < 4%) keeps productive
            // speculative prefetch growing while cutting only when misses or SSD saturation dominate.
            self.pct = @min(auto_max_pct, self.pct * 1.05);
        }
        if (self.pct == from) return null;
        // Nine skipped forwards plus the adjusting one: at most one step per ten qualifying forwards.
        self.cooldown = 9;
        return .{ .from = from, .to = self.pct, .waste = self.waste_ema, .late = self.late_ema, .cover = self.cover_ema };
    }

    /// Whether the next job could read `bytes` whole: a prediction is worth making only then.
    pub fn affords(self: *const PrefetchCredit, bytes: u64) bool {
        const b: f64 = @floatFromInt(bytes);
        // Tolerate sub-byte f64 rounding drift when `target_layers` fractional shares (`grant / target_layers`)
        // sum back to `grant` (e.g. `7 * (b / 7.0) == b - 7e-12`).
        const need = b * (1.0 - 1e-9);
        return self.credit - self.reserved >= need and self.slice - self.reserved + self.share >= need;
    }

    /// Whether the next target layer can read `bytes` whole. When the round still holds `bytes` of unreserved credit
    /// but this layer's slice plus its share falls short, its unspent share carries into `slice` for a later layer.
    pub fn nextAffords(self: *PrefetchCredit, bytes: u64) bool {
        if (self.affords(bytes)) return true;
        const b: f64 = @floatFromInt(bytes);
        if (self.credit - self.reserved >= b * (1.0 - 1e-9)) self.slice += self.share;
        return false;
    }

    pub fn beginJob(self: *PrefetchCredit) void {
        self.slice += self.share;
    }

    /// Holds `bytes` for a queued job until the worker settles its actual reads, preventing consecutive layers from
    /// burst-queuing against the same unspent credit.
    pub fn reserve(self: *PrefetchCredit, bytes: u64) void {
        self.reserved += @floatFromInt(bytes);
    }

    pub fn unreserve(self: *PrefetchCredit, bytes: u64) void {
        self.reserved = @max(0, self.reserved - @as(f64, @floatFromInt(bytes)));
    }

    /// Spends `bytes` when the job's slice and the credit both hold them whole.
    pub fn take(self: *PrefetchCredit, bytes: u64) bool {
        const b: f64 = @floatFromInt(bytes);
        const need = b * (1.0 - 1e-9);
        if (!(self.credit - self.reserved >= need) or !(self.slice - self.reserved >= need)) return false;
        self.credit = @max(0, self.credit - b);
        self.slice = @max(0, self.slice - b);
        return true;
    }
};

/// The distinct experts a prefetch job's rows want, best first, into `out`; returns how many. Each row offers the first
/// `m` of its `n` ranked candidates that are not `held` (cached, dropped or out of range). An expert ranks by how many
/// rows offer it, then by the highest predicted pick score any gave it, then by the earliest row and rank.
pub fn rankWanted(cand: []const u16, score: []const f32, held: []const bool, rows: usize, n: usize, m: usize, out: []u16) usize {
    const Entry = struct { expert: u16, rows: u16, score: f32, first: u16 };
    const total = std.math.mul(usize, rows, n) catch return 0;
    if (total == 0 or total > candidates_max or cand.len != total or score.len != cand.len or held.len != cand.len) return 0;
    var entries: [candidates_max]Entry = undefined;
    var len: usize = 0;
    for (0..rows) |r| {
        var taken: usize = 0;
        for (0..n) |k| {
            const at = r * n + k;
            if (held[at] or std.math.isNan(score[at])) continue;
            taken += 1;
            const seen = for (entries[0..len]) |*e| {
                if (e.expert == cand[at]) break e;
            } else null;
            if (seen) |e| {
                e.rows += 1;
                e.score = @max(e.score, score[at]);
            } else {
                entries[len] = .{ .expert = cand[at], .rows = 1, .score = score[at], .first = @intCast(at) };
                len += 1;
            }
            if (taken == m) break;
        }
    }
    const Order = struct {
        fn before(_: void, a: Entry, b: Entry) bool {
            if (a.rows != b.rows) return a.rows > b.rows;
            if (a.score != b.score) return a.score > b.score;
            return a.first < b.first;
        }
    };
    std.sort.pdq(Entry, entries[0..len], {}, Order.before);
    const kept = @min(len, out.len);
    for (entries[0..kept], out[0..kept]) |e, *o| o.* = e.expert;
    return kept;
}

/// Bytes a second, for `bytes` read in `ns`.
pub fn readRate(bytes: u64, ns: u64) f64 {
    if (ns == 0) return 0;
    return @as(f64, @floatFromInt(bytes)) * 1e9 / @as(f64, @floatFromInt(ns));
}

/// The machine's read rate as the probe saw it: its fastest reading.
pub fn probeMax(rates: []const f64) f64 {
    var best: f64 = 0;
    for (rates) |r| best = @max(best, r);
    return best;
}

const testing = std.testing;
const expert: u64 = 1000;

fn creditOf(grant_experts: f64, target_layers: usize) PrefetchCredit {
    // A one second round at 100% of `max_bps`, no demand: the grant is `max_bps` bytes.
    var c = PrefetchCredit.init(100, grant_experts * @as(f64, expert), target_layers);
    c.refill(std.time.ns_per_s, 0);
    return c;
}

test "prefetch credit: a grant is the share of the read rate the demand fills left over" {
    var c = PrefetchCredit.init(65, 10e9, 1);
    c.refill(100 * std.time.ns_per_ms, 0);
    try testing.expectApproxEqAbs(@as(f64, 650e6), c.credit, 1);
    c.refill(100 * std.time.ns_per_ms, 700e6);
    try testing.expectEqual(@as(f64, 0), c.share);
    c.beginJob();
    try testing.expect(!c.take(1));
    c.refill(100 * std.time.ns_per_ms, 900e6);
    try testing.expectEqual(@as(f64, 0), c.share);
}

test "prefetch credit: 1.9 experts of credit read one and carry 0.9, 0.99 reads none" {
    var c = creditOf(1.9, 1);
    c.beginJob();
    try testing.expect(c.take(expert));
    try testing.expect(!c.take(expert));
    try testing.expectApproxEqAbs(@as(f64, 900), c.credit, 1e-6);
    var d = creditOf(0.99, 1);
    d.beginJob();
    try testing.expect(!d.take(expert));
}

test "prefetch credit: the carry is capped at one round's grant" {
    var c = creditOf(1.5, 1);
    for (0..5) |_| c.refill(std.time.ns_per_s, 0);
    try testing.expectApproxEqAbs(@as(f64, 3000), c.credit, 1e-6);
    c.refill(std.time.ns_per_s, 1500);
    try testing.expectApproxEqAbs(@as(f64, 0), c.credit, 1e-6);
}

test "prefetch credit: a job spends its share and what earlier jobs left, not the whole round" {
    var c = creditOf(4, 4);
    c.beginJob();
    try testing.expect(c.take(expert));
    try testing.expect(!c.take(expert));
    c.beginJob();
    try testing.expect(c.take(expert));
    try testing.expect(!c.take(expert));
    var half = creditOf(2, 4);
    half.beginJob();
    try testing.expect(!half.take(expert));
    half.beginJob();
    try testing.expect(half.take(expert));
}

test "prefetch credit: a job is afforded only when its slice and the credit both hold a whole expert" {
    var c = creditOf(4, 4);
    try testing.expect(c.affords(expert));
    try testing.expect(!c.affords(expert + 1));
    c.beginJob();
    _ = c.take(expert);
    try testing.expect(c.affords(expert));
    var starved = creditOf(0.99, 1);
    try testing.expect(!starved.affords(expert));
    var spent = creditOf(4, 4);
    spent.credit = 10;
    try testing.expect(!spent.affords(expert));
}

test "prefetch credit: 0 percent grants nothing" {
    var c = PrefetchCredit.init(0, 10e9, 4);
    c.refill(std.time.ns_per_s, 0);
    c.beginJob();
    try testing.expect(!c.take(1));
}

test "prefetch credit: unmetered grants every read after a refill too" {
    var c = PrefetchCredit.unmetered;
    c.refill(std.time.ns_per_ms, 1 << 30);
    c.beginJob();
    for (0..100) |_| try testing.expect(c.take(1 << 30));
}

test "rank wanted: rows that want an expert, then its predicted score, then the earlier row" {
    // Three rows of three candidates, one offered each. Row 0's first is held, so it offers 2, as row 1 does.
    const cand = [_]u16{ 5, 2, 9, 2, 5, 7, 7, 5, 1 };
    const score = [_]f32{ 3.0, 2.0, 1.0, 2.5, 2.4, 1.0, 1.5, 1.0, 0.5 };
    const held = [_]bool{ true, false, false, false, false, false, false, false, false };
    var out: [9]u16 = undefined;
    // 2 is wanted by rows 0 and 1; 7 by row 2 alone.
    var got = rankWanted(&cand, &score, &held, 3, 3, 1, &out);
    try testing.expectEqualSlices(u16, &.{ 2, 7 }, out[0..got]);
    // Every first candidate offered: three experts of one row each rank by score, the tie by the earlier row.
    const cand2 = [_]u16{ 4, 8, 6 };
    const score2 = [_]f32{ 3.0, 3.5, 3.5 };
    got = rankWanted(&cand2, &score2, &.{ false, false, false }, 3, 1, 1, &out);
    try testing.expectEqualSlices(u16, &.{ 8, 6, 4 }, out[0..got]);
    // A shorter `out` keeps the best.
    got = rankWanted(&cand2, &score2, &.{ false, false, false }, 3, 1, 1, out[0..2]);
    try testing.expectEqualSlices(u16, &.{ 8, 6 }, out[0..got]);
    // m = 2 offers a row's second uncached candidate too.
    got = rankWanted(&cand, &score, &held, 3, 3, 2, &out);
    try testing.expectEqualSlices(u16, &.{ 2, 5, 7, 9 }, out[0..got]);
}

test "rank wanted: NaN scores are skipped instead of poisoning ordering" {
    const nan = std.math.nan(f32);
    const cand = [_]u16{ 1, 2, 3, 4, 5, 6 };
    const score = [_]f32{ nan, 2.0, nan, 3.0, nan, 1.0 };
    const held = [_]bool{ false, false, false, false, false, false };
    var out: [6]u16 = undefined;
    const got = rankWanted(&cand, &score, &held, 2, 3, 2, &out);
    try testing.expectEqualSlices(u16, &.{ 4, 2, 6 }, out[0..got]);
}

test "probe max is the fastest reading and 0 for none" {
    try testing.expectEqual(@as(f64, 9.4e9), probeMax(&.{ 7.2e9, 9.4e9, 9.1e9 }));
    try testing.expectEqual(@as(f64, 0), probeMax(&.{}));
    try testing.expectEqual(@as(f64, 2e9), readRate(1 << 30, 536870912));
    try testing.expectEqual(@as(f64, 0), readRate(100, 0));
}

test "prefetch credit: nextAffords carries fractional shares and reserve prevents burst-queuing" {
    // Two experts granted across four target layers (share = 0.5 experts): jobs fire on layers 1 and 3 even when
    // layer 1's job has not finished on the worker before layer 2 checks `nextAffords`.
    var c = creditOf(2, 4);
    var queued_layers: [4]usize = undefined;
    var n_queued: usize = 0;
    for (0..4) |layer| {
        if (!c.nextAffords(expert)) continue;
        c.beginJob();
        c.reserve(expert);
        queued_layers[n_queued] = layer;
        n_queued += 1;
    }
    try testing.expectEqualSlices(usize, &.{ 1, 3 }, queued_layers[0..n_queued]);
    // Worker settles both queued jobs: neither can steal the other's reservation.
    c.unreserve(expert);
    try testing.expect(c.take(expert));
    try testing.expect(!c.take(expert));
    c.unreserve(expert);
    try testing.expect(c.take(expert));
    try testing.expectApproxEqAbs(@as(f64, 0), c.credit, 1e-6);
    try testing.expectEqual(@as(f64, 0), c.reserved);

    // Without credit for a whole expert, nextAffords never advances slice or fires.
    var starved = creditOf(0.99, 4);
    for (0..4) |_| try testing.expect(!starved.nextAffords(expert));
    try testing.expectEqual(@as(f64, 0), starved.slice);
}

test "R5B-07a: unmetered PrefetchCredit.refill(0, ...) does not NaN-poison credit" {
    var c = PrefetchCredit.unmetered;
    c.refill(0, 0);
    c.beginJob();
    try testing.expect(c.take(1 << 20));
}

test "R5B-07b: rankWanted guards rows*n multiplication overflow in ReleaseSafe" {
    var out: [8]u16 = undefined;
    const huge_rows: usize = (std.math.maxInt(usize) / 2) + 1;
    try testing.expectEqual(@as(usize, 0), rankWanted(&.{}, &.{}, &.{}, huge_rows, 2, 1, &out));
}

test "prefetch credit auto: clean under-covered claims raise the percent, waste lowers it" {
    var c = PrefetchCredit.initAuto(auto_start_pct, 1e9, 40);
    const clean = PfSignals{ .hit = 90, .wasted = 2, .late = 0, .claims = 100, .nowork = 90 };
    var rose = false;
    for (0..30) |_| {
        if (c.refillObserved(std.time.ns_per_s, 0, clean)) |adj| {
            if (adj.to > adj.from) rose = true;
        }
    }
    try std.testing.expect(rose);
    try std.testing.expect(c.pct > @as(f64, auto_start_pct));
    try std.testing.expect(c.pct <= auto_max_pct);

    const messy = PfSignals{ .hit = 10, .wasted = 90, .late = 0, .claims = 100, .nowork = 0 };
    var fell = false;
    for (0..40) |_| {
        if (c.refillObserved(std.time.ns_per_s, 0, messy)) |adj| {
            if (adj.to < adj.from) fell = true;
        }
    }
    try std.testing.expect(fell);
    try std.testing.expect(c.pct >= auto_min_pct);
}

test "prefetch credit auto: lateness alone pulls the percent down" {
    var c = PrefetchCredit.initAuto(80, 1e9, 40);
    const late = PfSignals{ .hit = 85, .wasted = 0, .late = 15, .claims = 100, .nowork = 0 };
    var fell = false;
    for (0..40) |_| {
        if (c.refillObserved(std.time.ns_per_s, 0, late)) |adj| {
            if (adj.to < adj.from) fell = true;
        }
    }
    try std.testing.expect(fell);
    try std.testing.expect(c.pct >= auto_min_pct);
}

test "prefetch credit auto: the first qualifying forward seeds the EMAs instead of bumping on a cold start" {
    var c = PrefetchCredit.initAuto(auto_start_pct, 1e9, 40);
    // A clean, fully covered first forward: a zero-seeded cover would have forced instant growth.
    const clean = PfSignals{ .hit = 95, .wasted = 5, .late = 0, .claims = 100, .nowork = 0 };
    try std.testing.expect(c.refillObserved(std.time.ns_per_s, 0, clean) == null);
    try std.testing.expectEqual(@as(f64, auto_start_pct), c.pct);
    try std.testing.expectEqual(@as(f64, 1.0), c.cover_ema);
    try std.testing.expectApproxEqAbs(@as(f64, 0.05), c.waste_ema, 1e-12);
}

test "prefetch credit auto: models with few streamed layers qualify on a scaled claim bar" {
    var c = PrefetchCredit.initAuto(auto_start_pct, 1e9, 6);
    // Six target layers qualify from four claims; a flat 20-claim bar would freeze them out.
    const low_cover = PfSignals{ .hit = 4, .wasted = 0, .late = 0, .claims = 4, .nowork = 4 };
    var rose = false;
    for (0..30) |_| {
        if (c.refillObserved(std.time.ns_per_s, 0, low_cover)) |adj| {
            if (adj.to > adj.from) rose = true;
        }
    }
    try std.testing.expect(rose);
}

test "prefetch credit auto: lateness is a share of supply and the cut has hysteresis" {
    var c = PrefetchCredit.initAuto(80, 1e9, 40);
    // Every supplied expert arrived late: the rate is 1.0, never above.
    const all_late = PfSignals{ .hit = 0, .wasted = 0, .late = 50, .claims = 100, .nowork = 0 };
    _ = c.refillObserved(std.time.ns_per_s, 0, all_late);
    try std.testing.expectEqual(@as(f64, 1.0), c.late_ema);
    // A 6% late share sits inside the [4%, 10%] dead-band: neither cuts nor grows.
    var c2 = PrefetchCredit.initAuto(80, 1e9, 40);
    const borderline = PfSignals{ .hit = 94, .wasted = 0, .late = 6, .claims = 100, .nowork = 0 };
    for (0..20) |_| _ = c2.refillObserved(std.time.ns_per_s, 0, borderline);
    try std.testing.expectEqual(@as(f64, 80), c2.pct);

    // Productive speculative prefetch (70% hit / 30% waste) with occasional 0/2 warm-cache trickles stays below
    // the 60% cut bar because the EMA is volume-weighted by expert count rather than unweighted per-forward ratios.
    var c3 = PrefetchCredit.initAuto(auto_start_pct, 1e9, 40);
    const productive = PfSignals{ .hit = 9, .wasted = 4, .late = 0, .claims = 40, .nowork = 30, .jobs_queued = 4 };
    const trickle = PfSignals{ .hit = 0, .wasted = 2, .late = 0, .claims = 40, .nowork = 39, .jobs_queued = 1 };
    for (0..40) |i| {
        _ = c3.refillObserved(std.time.ns_per_s, 0, if (i % 3 == 2) trickle else productive);
    }
    try std.testing.expect(c3.waste_ema < 0.60);
    try std.testing.expect(c3.pct >= @as(f64, auto_start_pct));
}

test "prefetch credit auto: cold-start forward 1 stays at 65% and adjustments land at most once per ten qualifying forwards" {
    var c = PrefetchCredit.initAuto(auto_start_pct, 1e9, 40);
    // Clean, under-covered cold start: forwards 1..9 gather the initial window without bumping pct.
    const low = PfSignals{ .hit = 10, .wasted = 0, .late = 0, .claims = 100, .nowork = 95, .jobs_queued = 5 };
    for (0..9) |_| {
        try std.testing.expect(c.refillObserved(std.time.ns_per_s, 0, low) == null);
        try std.testing.expectEqual(@as(f64, auto_start_pct), c.pct);
    }
    const first_adj = c.refillObserved(std.time.ns_per_s, 0, low) orelse return error.TestExpectedAdjustment;
    try std.testing.expectEqual(@as(f64, auto_start_pct), first_adj.from);
    try std.testing.expect(first_adj.to > first_adj.from);
    // The next nine qualifying forwards stay in cooldown; the tenth may adjust again.
    for (0..9) |_| try std.testing.expect(c.refillObserved(std.time.ns_per_s, 0, low) == null);
    try std.testing.expect(c.refillObserved(std.time.ns_per_s, 0, low) != null);
}

test "prefetch credit auto: zero-activity and zero-denominator forwards never decay EMAs or ramp pct to 100%" {
    // Non-prefetchable / all-cached / zero-grant forwards (claims > 0, nowork == claims, zero prefetch outcomes)
    // must never ramp pct from 65% or burn cooldown.
    var idle = PrefetchCredit.initAuto(auto_start_pct, 1e9, 40);
    const noop = PfSignals{ .hit = 0, .wasted = 0, .late = 0, .claims = 100, .nowork = 100, .jobs_queued = 0 };
    for (0..100) |_| {
        try std.testing.expect(idle.refillObserved(std.time.ns_per_s, 0, noop) == null);
    }
    try std.testing.expectEqual(@as(f64, auto_start_pct), idle.pct);
    try std.testing.expectEqual(@as(u32, 0), idle.samples);
    try std.testing.expectEqual(@as(u32, 9), idle.cooldown);

    // Seed real waste (50%) and lateness (20%), then feed zero-activity and zero-denominator forwards:
    // neither waste_ema nor late_ema may decay when its denominator is zero.
    var c = PrefetchCredit.initAuto(auto_start_pct, 1e9, 40);
    const seed = PfSignals{ .hit = 40, .wasted = 40, .late = 10, .claims = 100, .nowork = 0, .jobs_queued = 10 };
    _ = c.refillObserved(std.time.ns_per_s, 0, seed);
    try std.testing.expectApproxEqAbs(@as(f64, 0.5), c.waste_ema, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.2), c.late_ema, 1e-12);
    try std.testing.expectEqual(@as(f64, 1.0), c.cover_ema);

    for (0..50) |_| _ = c.refillObserved(std.time.ns_per_s, 0, noop);
    try std.testing.expectApproxEqAbs(@as(f64, 0.5), c.waste_ema, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.2), c.late_ema, 1e-12);
    try std.testing.expectEqual(@as(f64, 1.0), c.cover_ema);

    // Pure-late forward (hit + wasted == 0) must not decay waste_ema.
    const pure_late = PfSignals{ .hit = 0, .wasted = 0, .late = 20, .claims = 100, .nowork = 0, .jobs_queued = 5 };
    _ = c.refillObserved(std.time.ns_per_s, 0, pure_late);
    try std.testing.expectApproxEqAbs(@as(f64, 0.5), c.waste_ema, 1e-12);
    try std.testing.expect(c.late_ema > 0.2);

    // Pure-waste forward (hit + late == 0, jobs_queued == 0) must not decay late_ema or cover_ema.
    const late_before = c.late_ema;
    const pure_waste = PfSignals{ .hit = 0, .wasted = 20, .late = 0, .claims = 100, .nowork = 100, .jobs_queued = 0 };
    _ = c.refillObserved(std.time.ns_per_s, 0, pure_waste);
    try std.testing.expectEqual(late_before, c.late_ema);
    try std.testing.expectEqual(@as(f64, 1.0), c.cover_ema);
    try std.testing.expect(c.waste_ema > 0.5);
}
