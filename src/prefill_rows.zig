//! Short-prompt burst drain and unpriced group-size calibration policy (#1662).
//!
//!  * `burstDrain`: drains a burst of >= `GROUP_MIN_ROWS` short prompts (up to `GROUP_MAX_ROWS`)
//!    in one scheduler pass so concurrent arrivals enter batched decode together instead of
//!    paying one repayment round per prompt.
//!  * `ProbeBasis` / `siblingRows`: lets an unpriced burst row count calibrate MTP probes
//!    against the nearest measured plain row count in `mtp_group_cost.SizeTable`.
const std = @import("std");
const testing = std.testing;

/// The fewest rows that drain as a burst group: a pair prefills one by one, so its first row
/// decodes (and warms its MTP head) while the second prefills.
pub const GROUP_MIN_ROWS: usize = 3;

/// Maximum short prompts drained in one burst pass.
pub const GROUP_MAX_ROWS: usize = 8;

/// What the group-size calibration probe rests on (#1662): a burst that admits a row count
/// the shape table never priced falls back to `mtp_group_cost.SizeTable` (its own row-count
/// plain tick or its nearest measured sibling's scaled prior) instead of staying plain.
pub const ProbeBasis = enum {
    /// A trusted plain tick of this exact row count.
    priced,
    /// No price for this row count: probe on the sibling row count's prior.
    unpriced_sibling,
    /// Nothing measured at all.
    cold,
};

pub fn probeBasis(priced: bool, sibling: bool) ProbeBasis {
    if (priced) return .priced;
    return if (sibling) .unpriced_sibling else .cold;
}

/// The row count whose measured plain tick stands in for an unpriced `n`-row burst: the nearest
/// count the table priced, preferring fewer rows on a tie (lower bound on `n` rows' tick).
pub fn siblingRows(n: usize, measured: []const usize) ?usize {
    if (n == 0) return null;
    var best: ?usize = null;
    for (measured) |m| {
        if (m == 0 or m == n) continue;
        if (best == null or closerRows(n, m, best.?)) best = m;
    }
    return best;
}

fn closerRows(n: usize, a: usize, b: usize) bool {
    const da = if (a < n) n - a else a - n;
    const db = if (b < n) n - b else b - n;
    if (da != db) return da < db;
    // Fewer rows win a tie: their tick is the lower bound.
    return a < b;
}

/// How many further burst slots one pass runs after the first, so a group of short prompts is
/// admitted in one pass instead of one arrival per loop turn. A pass that served decoding
/// streams (or fewer than `GROUP_MIN_ROWS` prompts) drains none.
pub fn burstDrain(group: usize, decoders_paid: bool) usize {
    if (decoders_paid or group < GROUP_MIN_ROWS) return 0;
    return @min(group, GROUP_MAX_ROWS) - 1;
}

// ── tests ──

test "probeBasis/siblingRows: an unpriced burst probes on the nearest measured row count" {
    try testing.expectEqual(ProbeBasis.priced, probeBasis(true, true));
    try testing.expectEqual(ProbeBasis.priced, probeBasis(true, false));
    try testing.expectEqual(ProbeBasis.unpriced_sibling, probeBasis(false, true));
    try testing.expectEqual(ProbeBasis.cold, probeBasis(false, false));
    const measured = [_]usize{ 1, 2, 4, 16 };
    try testing.expectEqual(@as(usize, 4), siblingRows(8, &measured).?);
    try testing.expectEqual(@as(usize, 2), siblingRows(3, &measured).?);
    try testing.expectEqual(@as(usize, 16), siblingRows(12, &measured).?);
    // A tie prefers fewer rows: their tick is the lower bound on n rows'.
    try testing.expectEqual(@as(usize, 2), siblingRows(3, &[_]usize{ 2, 4 }).?);
    try testing.expect(siblingRows(8, &[_]usize{8}) == null);
    try testing.expect(siblingRows(0, &measured) == null);
}

test "burstDrain: one pass drains a burst group, none when decoders were paid or for a pair" {
    try testing.expectEqual(@as(usize, 7), burstDrain(8, false));
    try testing.expectEqual(@as(usize, 7), burstDrain(16, false));
    try testing.expectEqual(@as(usize, 2), burstDrain(3, false));
    try testing.expectEqual(@as(usize, 0), burstDrain(2, false));
    try testing.expectEqual(@as(usize, 0), burstDrain(0, false));
    // Decoders were served: drain none.
    try testing.expectEqual(@as(usize, 0), burstDrain(8, true));
}
