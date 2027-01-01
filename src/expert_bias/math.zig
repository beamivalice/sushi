//! Pure-std dimensionless expert-cache-bias math shared by router host builders,
//! per-layer `bias_auto` v4 gap calibration, and `prefetch.rankPicks`.
//!
//! One universal dimensionless log-weight tolerance `delta >= 0` (score multiplier
//! `m = exp(-delta) in (0, 1]`, max relative routing-weight drop `tau = 1 - m in [0, 1)`)
//! drives every MoE router family with zero sign-flip and zero saturation ceiling.
const std = @import("std");

/// Router pick-key space classification, resolved per `*const ModelConfig`.
pub const RouterScoreKind = enum(u8) {
    /// Pre-softmax signed logits `z` (Qwen 4 / Qwen 4 Exp): shift-invariant `z_u - delta`.
    pre_softmax_logit = 0,
    /// Signed logits + bias `z + b` (Mistral 5 Flash `bias_on_score == false`): `z_u + b_u - delta`.
    signed_logit_with_bias = 1,
    /// Non-negative post-activation score + bias `s + b` (DSv4.1 `sqrt(softplus(z)) + b`,
    /// Hy4.1 Flash `sigmoid(z) + b`, Mistral 5 Nano `sigmoid(z) + b`):
    /// `s_u * m + (b_u - (1 - m) * max(b_u - b0, 0))` where `b0 = q05(finite b)`.
    positive_score_with_bias = 2,

    pub fn wireName(self: RouterScoreKind) []const u8 {
        return @tagName(self);
    }

    pub fn parse(raw: []const u8) ?RouterScoreKind {
        if (std.mem.eql(u8, raw, "pre_softmax_logit")) return .pre_softmax_logit;
        if (std.mem.eql(u8, raw, "signed_logit_with_bias")) return .signed_logit_with_bias;
        if (std.mem.eql(u8, raw, "positive_score_with_bias")) return .positive_score_with_bias;
        return null;
    }
};

/// Upper clamp for critical flip-gap samples (`bias_auto` v4).
pub const max_critical_delta: f32 = 4.0;

/// Smooth score multiplier `m = exp(-max(delta, 0))`, strictly in `(0, 1]` for all finite `delta >= 0`
/// and `1.0` when `delta <= 0` or `NaN`.
pub fn multFromDelta(delta: f32) f32 {
    if (std.math.isNan(delta) or delta <= 0.0) return 1.0;
    if (!std.math.isFinite(delta)) return 0.0;
    // Clamp below f32 underflow (~88.7) so finite positive deltas remain strictly > 0.
    const d = @min(delta, 88.0);
    return @exp(-d);
}

/// Relative routing-weight discount `tau = 1 - exp(-max(delta, 0))` in `[0, 1)`.
pub fn tauFromDelta(delta: f32) f32 {
    return 1.0 - multFromDelta(delta);
}

/// What a verify row adds to its layer's delta, from `p`, the drafter's chance of the token it predicts (null without a
/// draft), and `reach`, the row's chance to be kept: a row where a swapped pick matters w times as much takes log(w) / 4
/// less.
pub fn rowShift(p: ?f32, reach: f32) f32 {
    // An 85% draft that is sure to be kept takes the layer's delta as it is.
    const even = 0.3;
    // A sure token's picks matter too: the tokens after it build on them.
    const open = if (p) |x| 1.15 - std.math.clamp(x, 0.0, 1.0) else even;
    return 0.25 * @log(even / (open * @max(reach, 0.05)));
}

/// Computes the robust 5th-percentile (`q05`) anchor `b0` over finite entries of `bias`,
/// using caller-provided `scratch` (`scratch.len >= bias.len`).
/// Returns `0.0` when there are no finite values or all finite values are zero;
/// immune to `-INFINITY` dropped/masked experts and up to 5% negative outliers.
pub fn biasAnchorQ05(bias: []const f32, scratch: []f32) f32 {
    std.debug.assert(scratch.len >= bias.len);
    var count: usize = 0;
    var any_nonzero = false;
    for (bias) |b| {
        if (!std.math.isFinite(b)) continue;
        scratch[count] = b;
        count += 1;
        if (b != 0.0) any_nonzero = true;
    }
    if (count == 0 or !any_nonzero) return 0.0;
    std.mem.sortUnstable(f32, scratch[0..count], {}, std.sort.asc(f32));
    const idx = @min(count - 1, count / 20);
    const q = scratch[idx];
    return if (q == 0.0) 0.0 else q;
}

/// Fills packed `[2 * E]` f32 router bias buffer for `.positive_score_with_bias` kernels:
/// `out_packed[0..E]` = effective bias `eff_bias[e]`, `out_packed[E..2*E]` = score multiplier `mult[e]`.
/// Cached experts (`cached_map[e] >= 0`) and non-finite bias entries (`-INFINITY` dropped/masked) keep
/// `(base_bias[e], 1.0)` unchanged so no NaN or unmasking can occur.
pub fn fillPackedBias(
    cached_map: []const i32,
    base_bias: []const f32,
    b0: f32,
    delta: f32,
    out_packed: []f32,
) void {
    const n = base_bias.len;
    std.debug.assert(cached_map.len == n and out_packed.len >= 2 * n);
    const m = multFromDelta(delta);
    const tau = 1.0 - m;
    const anchor = if (std.math.isFinite(b0)) b0 else 0.0;
    for (0..n) |e| {
        const b = base_bias[e];
        if (cached_map[e] >= 0 or !std.math.isFinite(b) or m == 1.0) {
            out_packed[e] = b;
            out_packed[n + e] = 1.0;
        } else {
            const db = @max(b - anchor, 0.0);
            out_packed[e] = b - tau * db;
            out_packed[n + e] = m;
        }
    }
}

/// `fillPackedBias` for a pass of `deltas.len` rows, row `r` at `deltas[r]`: `out_packed` is `[rows, 2 * E]`.
pub fn fillPackedRows(
    cached_map: []const i32,
    base_bias: []const f32,
    b0: f32,
    deltas: []const f32,
    out_packed: []f32,
) void {
    const w = 2 * base_bias.len;
    std.debug.assert(out_packed.len >= deltas.len * w);
    for (deltas, 0..) |delta, r| {
        const row = out_packed[r * w ..][0..w];
        if (r > 0 and delta == deltas[r - 1])
            @memcpy(row, out_packed[(r - 1) * w ..][0..w])
        else
            fillPackedBias(cached_map, base_bias, b0, delta, row);
    }
}

/// Fills `[E]` f32 shifted bias buffer for `.signed_logit_with_bias` routers (e.g. Mistral 5 Flash):
/// uncached finite entries become `base_bias[e] - delta`; cached and non-finite entries stay exact.
pub fn fillLogitShiftBias(
    cached_map: []const i32,
    base_bias: []const f32,
    delta: f32,
    out: []f32,
) void {
    const n = base_bias.len;
    std.debug.assert(cached_map.len == n and out.len >= n);
    const d = if (std.math.isFinite(delta) and delta > 0.0) delta else 0.0;
    for (0..n) |e| {
        const b = base_bias[e];
        if (cached_map[e] >= 0 or !std.math.isFinite(b) or d == 0.0) {
            out[e] = b;
        } else {
            out[e] = b - d;
        }
    }
}

/// Evaluates the biased pick key for a single expert (used by `prefetch.rankPicks` and parity tests).
pub fn applyScoreBias(
    score: f32,
    bias: f32,
    b0: f32,
    cached: bool,
    delta: f32,
    kind: RouterScoreKind,
) f32 {
    if (cached or !std.math.isFinite(bias)) return score + bias;
    return switch (kind) {
        .pre_softmax_logit, .signed_logit_with_bias => blk: {
            const d = if (std.math.isFinite(delta) and delta > 0.0) delta else 0.0;
            break :blk score + (bias - d);
        },
        .positive_score_with_bias => blk: {
            const m = multFromDelta(delta);
            if (m == 1.0) break :blk score + bias;
            const tau = 1.0 - m;
            const anchor = if (std.math.isFinite(b0)) b0 else 0.0;
            const db = @max(bias - anchor, 0.0);
            break :blk score * m + (bias - tau * db);
        },
    };
}

/// Numerically stable `sqrt(softplus(x))`, bit-accurate to `src/dsv41/msl.zig:65`.
pub fn stableSoftplusSqrt(x: f32) f32 {
    return @sqrt(@max(x, 0.0) + std.math.log1p(@exp(-@abs(x))));
}

/// Computes the exact critical dimensionless tolerance `delta_flip in [0, 4.0]` at which the top-1
/// expert's biased pick key equals the top-2 expert's unbiased pick key (for `bias_auto` v4).
/// Returns `null` when fewer than 2 finite experts exist or the denominator is non-positive/non-finite.
pub fn criticalDeltaGap(
    scores: []const f32,
    bias: ?[]const f32,
    b0: f32,
    kind: RouterScoreKind,
) ?f32 {
    if (scores.len < 2) return null;
    if (bias) |bs| {
        if (bs.len != scores.len) return null;
    }
    var found1 = false;
    var found2 = false;
    var k1: f32 = 0.0;
    var s1: f32 = 0.0;
    var b1: f32 = 0.0;
    var k2: f32 = 0.0;
    for (scores, 0..) |s, e| {
        const b: f32 = if (bias) |bs| bs[e] else 0.0;
        const k = s + b;
        if (!std.math.isFinite(s) or !std.math.isFinite(b) or !std.math.isFinite(k)) continue;
        if (!found1 or k > k1) {
            if (found1) {
                k2 = k1;
                found2 = true;
            }
            k1 = k;
            s1 = s;
            b1 = b;
            found1 = true;
        } else if (!found2 or k > k2) {
            k2 = k;
            found2 = true;
        }
    }
    if (!found2) return null;
    const gap = k1 - k2;
    if (!std.math.isFinite(gap) or gap < 0.0) return null;
    return switch (kind) {
        .pre_softmax_logit, .signed_logit_with_bias => @min(gap, max_critical_delta),
        .positive_score_with_bias => blk: {
            if (s1 < 0.0) break :blk null;
            const anchor = if (std.math.isFinite(b0)) b0 else 0.0;
            const db1 = @max(b1 - anchor, 0.0);
            const denom = s1 + db1;
            if (!(denom > 0.0) or !std.math.isFinite(denom)) break :blk null;
            const min_ratio = @exp(-max_critical_delta);
            const raw_ratio = 1.0 - gap / denom;
            if (!std.math.isFinite(raw_ratio)) break :blk null;
            const ratio = std.math.clamp(raw_ratio, min_ratio, 1.0);
            const delta = -@log(ratio);
            if (!std.math.isFinite(delta) or delta <= 0.0) break :blk 0.0;
            break :blk @min(delta, max_critical_delta);
        },
    };
}

test "expert_bias.math: multFromDelta and tauFromDelta bounds and monotonicity" {
    const t = std.testing;
    try t.expectEqual(@as(f32, 1.0), multFromDelta(0.0));
    try t.expectEqual(@as(f32, 1.0), multFromDelta(-1.5));
    try t.expectEqual(@as(f32, 1.0), multFromDelta(std.math.nan(f32)));
    try t.expectEqual(@as(f32, 0.0), tauFromDelta(0.0));
    try t.expect(multFromDelta(1000.0) > 0.0 and multFromDelta(1000.0) < 1.0);

    var prev = multFromDelta(0.0);
    var d: f32 = 0.25;
    while (d <= 6.0) : (d += 0.25) {
        const m = multFromDelta(d);
        try t.expect(m > 0.0 and m < prev);
        try t.expectApproxEqAbs(1.0 - m, tauFromDelta(d), 1e-6);
        prev = m;
    }
}

test "expert_bias.math: biasAnchorQ05 DC-offset shift, outlier immunity, and -INFINITY handling" {
    const t = std.testing;
    var scratch: [64]f32 = undefined;

    // Empty and all-zero return 0.
    try t.expectEqual(@as(f32, 0.0), biasAnchorQ05(&.{}, &scratch));
    try t.expectEqual(@as(f32, 0.0), biasAnchorQ05(&.{ 0, 0, -std.math.inf(f32) }, &scratch));

    // Real-checkpoint outlier distributions: Hy4 L30 (-0.4567, 1/20 = 5% outlier + -inf dropped expert).
    var b20: [21]f32 = undefined;
    for (0..20) |i| b20[i] = 0.01 + 0.001 * @as(f32, @floatFromInt(i));
    b20[0] = -0.4567;
    b20[20] = -std.math.inf(f32);
    const q_hy4 = biasAnchorQ05(&b20, &scratch);
    try t.expectApproxEqAbs(@as(f32, 0.011), q_hy4, 1e-6);

    // -2.2 and -18.7 outliers (2 outliers in 40 finite values = 5%) are completely ignored.
    var b40: [42]f32 = undefined;
    for (0..40) |i| b40[i] = 15.86 + 0.004 * @as(f32, @floatFromInt(i));
    b40[0] = -2.2;
    b40[1] = -18.7;
    b40[40] = -std.math.inf(f32);
    b40[41] = std.math.nan(f32);
    const q_dsv = biasAnchorQ05(&b40, &scratch);
    try t.expect(q_dsv >= 15.86);

    // DC-offset invariance (+57.6 like DSv4.1 Layer 39): shifting bias by C shifts b0 by C,
    // and keeps pairwise differences of biased pick keys bit-stable.
    const base_b = [_]f32{ 0.0, 0.02, 0.05, 0.08, 0.11, -std.math.inf(f32) };
    const dc: f32 = 57.6;
    var shifted_b: [base_b.len]f32 = undefined;
    for (base_b, 0..) |b, i| shifted_b[i] = if (std.math.isFinite(b)) b + dc else b;
    const b0_base = biasAnchorQ05(&base_b, &scratch);
    const b0_shift = biasAnchorQ05(&shifted_b, &scratch);
    try t.expectApproxEqAbs(b0_base + dc, b0_shift, 1e-4);

    const scores = [_]f32{ 0.9, 1.3, 0.6, 1.8, 1.1, 0.5 };
    for ([_]f32{ 0.2, 0.7, 1.2, 2.0, 6.0 }) |delta| {
        for (0..base_b.len) |i| {
            const v_base = applyScoreBias(scores[i], base_b[i], b0_base, false, delta, .positive_score_with_bias);
            const v_shift = applyScoreBias(scores[i], shifted_b[i], b0_shift, false, delta, .positive_score_with_bias);
            if (!std.math.isFinite(base_b[i])) {
                try t.expect(std.math.isNegativeInf(v_base));
                try t.expect(std.math.isNegativeInf(v_shift));
            } else {
                try t.expectApproxEqAbs(v_base + dc, v_shift, 1e-4);
            }
        }
    }
}

test "expert_bias.math: fillPackedBias preserves -INFINITY, strict monotonicity in [0,6], and matches applyScoreBias" {
    const t = std.testing;
    const cached_map = [_]i32{ 0, -1, -1, -1, 3, -1 };
    const base_bias = [_]f32{ 0.05, 0.12, -0.02, 0.08, -std.math.inf(f32), -std.math.inf(f32) };
    const scores = [_]f32{ 0.8, 1.2, 0.5, 0.9, 1.0, 1.0 };
    var scratch: [6]f32 = undefined;
    const b0 = biasAnchorQ05(&base_bias, &scratch);

    var packed_buf: [12]f32 = undefined;
    var prev_v1: f32 = std.math.inf(f32);
    var prev_v3: f32 = std.math.inf(f32);
    var delta: f32 = 0.0;
    while (delta <= 6.0) : (delta += 0.5) {
        fillPackedBias(&cached_map, &base_bias, b0, delta, &packed_buf);
        // Cached expert 0 stays exact.
        try t.expectEqual(base_bias[0], packed_buf[0]);
        try t.expectEqual(@as(f32, 1.0), packed_buf[6]);
        // Dropped/masked -INFINITY experts (cached & uncached) preserve -INFINITY and mult 1.0 with zero NaN.
        try t.expect(std.math.isNegativeInf(packed_buf[4]));
        try t.expectEqual(@as(f32, 1.0), packed_buf[10]);
        try t.expect(std.math.isNegativeInf(packed_buf[5]));
        try t.expectEqual(@as(f32, 1.0), packed_buf[11]);

        for (0..6) |e| {
            const from_packed = scores[e] * packed_buf[6 + e] + packed_buf[e];
            const from_apply = applyScoreBias(scores[e], base_bias[e], b0, cached_map[e] >= 0, delta, .positive_score_with_bias);
            if (std.math.isFinite(base_bias[e])) {
                try t.expectApproxEqAbs(from_apply, from_packed, 1e-6);
            } else {
                try t.expect(std.math.isNegativeInf(from_packed));
                try t.expect(std.math.isNegativeInf(from_apply));
            }
        }
        const v1 = scores[1] * packed_buf[7] + packed_buf[1];
        const v3 = scores[3] * packed_buf[9] + packed_buf[3];
        try t.expect(v1 < prev_v1);
        try t.expect(v3 < prev_v3);
        prev_v1 = v1;
        prev_v3 = v3;
    }
}

test "expert_bias.math: rowShift rises with confidence and falls with reach, and fillPackedRows gives each row its own delta" {
    const t = std.testing;
    try t.expectEqual(@as(f32, 0.0), rowShift(null, 1.0));
    var prev = -std.math.inf(f32);
    for ([_]f32{ 0.0, 0.3, 0.5, 0.65, 0.8, 0.95, 1.0 }) |p| {
        const shift = rowShift(p, 1.0);
        try t.expect(shift > prev and rowShift(p, 0.5) > shift);
        prev = shift;
    }
    try t.expect(rowShift(0.3, 1.0) < 0.0 and rowShift(0.95, 1.0) > 0.0);
    try t.expect(std.math.isFinite(rowShift(1.0, 0.0)));

    const map = [_]i32{ 0, -1, -1 };
    const base = [_]f32{ 0.05, 0.12, -std.math.inf(f32) };
    const deltas = [_]f32{ 0.7, 0.3, 0.3 };
    var rows: [18]f32 = undefined;
    fillPackedRows(&map, &base, 0.05, &deltas, &rows);
    for (deltas, 0..) |d, r| {
        var one: [6]f32 = undefined;
        fillPackedBias(&map, &base, 0.05, d, &one);
        try t.expectEqualSlices(f32, &one, rows[r * 6 ..][0..6]);
    }
}

test "expert_bias.math: criticalDeltaGap exact inverse and stableSoftplusSqrt edge values" {
    const t = std.testing;
    // Exact inverse verification for `.positive_score_with_bias`:
    // applyScoreBias(s1, b1, b0, false, delta_flip, .positive_score_with_bias) == s2 + b2!
    const scores = [_]f32{ 0.45, 1.35, 0.92, 0.10, 0.80 };
    const bias = [_]f32{ 57.52, 57.64, 57.60, 57.50, -std.math.inf(f32) };
    var scratch: [5]f32 = undefined;
    const b0 = biasAnchorQ05(&bias, &scratch);
    const delta_flip = criticalDeltaGap(&scores, &bias, b0, .positive_score_with_bias).?;
    try t.expect(delta_flip > 0.0 and delta_flip < max_critical_delta);
    const v1_at_flip = applyScoreBias(scores[1], bias[1], b0, false, delta_flip, .positive_score_with_bias);
    const k2 = scores[2] + bias[2];
    try t.expectApproxEqAbs(k2, v1_at_flip, 1e-4);

    // Exact inverse for `.signed_logit_with_bias` and `.pre_softmax_logit`.
    const logits = [_]f32{ -1.2, 2.4, 1.5, -std.math.inf(f32) };
    const lbias = [_]f32{ 0.1, 0.3, 0.2, 0.0 };
    const d_logit = criticalDeltaGap(&logits, &lbias, 0.0, .signed_logit_with_bias).?;
    try t.expectApproxEqAbs(@as(f32, (2.4 + 0.3) - (1.5 + 0.2)), d_logit, 1e-5);
    const v1_logit = applyScoreBias(logits[1], lbias[1], 0.0, false, d_logit, .signed_logit_with_bias);
    try t.expectApproxEqAbs(logits[2] + lbias[2], v1_logit, 1e-5);

    const d_pre = criticalDeltaGap(&.{ -2.0, 1.5, 0.25 }, null, 0.0, .pre_softmax_logit).?;
    try t.expectApproxEqAbs(@as(f32, 1.25), d_pre, 1e-5);

    // Large gap caps cleanly at max_critical_delta (4.0).
    try t.expectEqual(max_critical_delta, criticalDeltaGap(&.{ 10.0, 0.0 }, null, 0.0, .pre_softmax_logit).?);
    // Fewer than 2 finite experts returns null.
    try t.expectEqual(@as(?f32, null), criticalDeltaGap(&.{ 1.0, -std.math.inf(f32) }, null, 0.0, .pre_softmax_logit));

    // Exact tie returns canonical +0.0 (never IEEE-754 -0.0).
    const tie_delta = criticalDeltaGap(&.{ 1.2, 1.2, 0.4 }, &.{ 0.1, 0.1, 0.0 }, 0.0, .positive_score_with_bias).?;
    try t.expectEqual(@as(u32, 0), @as(u32, @bitCast(tie_delta)));

    // Outlier branch (b1 < b0): exact inverse still holds when top-1 has bias below anchor b0.
    const out_scores = [_]f32{ 1.5, 1.1 };
    const out_bias = [_]f32{ -0.4, -0.2 };
    const out_b0: f32 = 0.0;
    const out_delta = criticalDeltaGap(&out_scores, &out_bias, out_b0, .positive_score_with_bias).?;
    try t.expect(out_delta > 0.0 and out_delta < max_critical_delta);
    const out_v1 = applyScoreBias(out_scores[0], out_bias[0], out_b0, false, out_delta, .positive_score_with_bias);
    try t.expectApproxEqAbs(out_scores[1] + out_bias[1], out_v1, 1e-5);

    // Dead top-2 far below anchor b0 clamps cleanly to max_critical_delta (4.0), and negative scores reject.
    const dead_delta = criticalDeltaGap(&.{ 1.0, 0.01 }, &.{ 0.2, -5.0 }, 0.0, .positive_score_with_bias).?;
    try t.expectEqual(max_critical_delta, dead_delta);
    try t.expectEqual(@as(?f32, null), criticalDeltaGap(&.{ -0.5, -1.0 }, &.{ 1.0, 0.0 }, 0.0, .positive_score_with_bias));

    // `stableSoftplusSqrt` edge values (-50, 0, +50, -inf, +inf, NaN).
    const s_neg50 = stableSoftplusSqrt(-50.0);
    const s_zero = stableSoftplusSqrt(0.0);
    const s_pos50 = stableSoftplusSqrt(50.0);
    try t.expect(std.math.isFinite(s_neg50) and s_neg50 > 0.0);
    try t.expectApproxEqRel(@exp(@as(f32, -25.0)), s_neg50, 1e-5);
    try t.expectApproxEqAbs(@sqrt(@log(@as(f32, 2.0))), s_zero, 1e-6);
    try t.expectApproxEqAbs(@sqrt(@as(f32, 50.0)), s_pos50, 1e-5);
    try t.expectEqual(@as(f32, 0.0), stableSoftplusSqrt(-std.math.inf(f32)));
    try t.expect(std.math.isPositiveInf(stableSoftplusSqrt(std.math.inf(f32))));
    try t.expect(std.math.isNan(stableSoftplusSqrt(std.math.nan(f32))));
}

test "expert_bias.math: rowShift clamps probability to [0, 1]" {
    const t = std.testing;
    try t.expectEqual(rowShift(1.0, 1.0), rowShift(1.2, 1.0));
    try t.expectEqual(rowShift(1.0, 0.5), rowShift(5.0, 0.5));
    try t.expectEqual(rowShift(0.0, 1.0), rowShift(-0.5, 1.0));
    try t.expect(std.math.isFinite(rowShift(1.5, 0.0)));
}
