//! Batched short-prompt prefill: the policy half of mlx-serve's `batched/prefill_rows`.
//!
//! mlx-serve admits every short prompt of a burst and then forwards their chunks as ONE joint pass
//! (`Trunk.forwardQwen4PrefillRows`, `GROUP_MIN_ROWS = 3`, `GROUP_MAX_TAIL = 2048`). Sushi's scheduler
//! forwards one prefill unit per loop turn, so eight prompts arriving together pay eight chunk loops
//! plus eight KV allocations before the first of them decodes — the `x8` worst-TTFT slope.
//!
//! This module holds the decisions that close that gap without a new kernel:
//!
//!  * which slots of the queue form a batch (`groupOrder`/`fillGroup`): the first eligible slot's model
//!    leads, a lone eligible slot opens a group later arrivals join, a pair stays serial (its first row
//!    decodes while the second prefills, warming its MTP head);
//!  * the contiguous KV slot block (`slotBlock`): one allocation per group instead of ~28 ms per
//!    request. A group's slots take one run of block indices, so their per-request KV buffers land
//!    side by side and one reservation covers them all;
//!  * the read-ahead plan for the following group (`prefetchPlan`): the next burst's prompt rows are
//!    warmed on the host while this group's chunks forward;
//!  * the unpriced group-size calibration probe (`probeTick`): a burst that admits eight rows has no
//!    cost-table entry for eight rows, so it must probe the width from the prior of what the same
//!    model already measured, not from a priced plain tick of that exact row count (#1662).
//!
//! Both `qwen4_moe` (H=2048/R=256/gqa=8) and `qwen4_exp` (H=2560/R=320/gqa=12) read the same policy:
//! `qwen4_sched.prefillRowsGroup` decides eligibility from the loaded pack's own facts.
const std = @import("std");
const testing = std.testing;

/// The fewest rows that forward as one: a pair prefills one by one, so its first row decodes (and warms
/// its MTP head) while the second prefills, which is worth more than one shared forward.
pub const GROUP_MIN_ROWS: usize = 3;

/// The most uncached tokens a slot brings to a group: one prefill chunk.
pub const GROUP_MAX_TAIL: usize = 2048;

/// The rows one group forwards at most (the joined-row ceiling the batched kernels take).
pub const GROUP_MAX_ROWS: usize = 8;

/// What grouping reads off a queued prefill.
pub const Fact = struct {
    /// An opaque model identity: only one model's prompts share a forward.
    model: usize,
    /// A text-only prompt whose prefill forwards nothing of its own (no vision splice, no M-RoPE table,
    /// no drafter rows, no prompt logprobs).
    eligible: bool = false,
    /// Prompt tokens the request still has to forward (its uncached tail).
    tail: usize = 0,
};

/// `order` = the group first (the eligible slots of the first eligible one's model, at most
/// `GROUP_MAX_ROWS`), then the rest, each in its own order. Returns the group's size: a lone eligible
/// slot opens a group later arrivals join.
pub fn groupOrder(facts: []const Fact, order: []usize) usize {
    for (order[0..facts.len], 0..) |*o, i| o.* = i;
    const lead = for (facts) |f| {
        if (f.eligible) break f.model;
    } else return 0;
    var n: usize = 0;
    for (facts, 0..) |f, i| if (f.eligible and f.model == lead and n < GROUP_MAX_ROWS) {
        order[n] = i;
        n += 1;
    };
    var k = n;
    for (facts, 0..) |_, i| if (std.mem.indexOfScalar(usize, order[0..n], i) == null) {
        order[k] = i;
        k += 1;
    };
    return n;
}

/// The group's size to admit, given the eligible rows on hand. A pair is serial (`GROUP_MIN_ROWS`);
/// past the ceiling the extra prompts wait for the next group.
pub fn fillGroup(eligible: usize) usize {
    if (eligible < GROUP_MIN_ROWS) return 0;
    return @min(eligible, GROUP_MAX_ROWS);
}

/// One run of block indices for a group: a group of `n` slots takes `n` contiguous block indices, so the
/// block is one reservation instead of `n` separate ones (the ~28 ms per-request KV allocation TTFT
/// penalty). Block 0 is reserved for the solo path, so a group starts at 1.
pub fn slotBlock(next_free: usize, n: usize) ?struct { start: usize, end: usize } {
    if (n == 0 or n > GROUP_MAX_ROWS or next_free == 0) return null;
    return .{ .start = next_free, .end = next_free + n };
}

/// Whether a group's KV block can be served without moving anything: every block index is already free.
pub fn blockFree(free: []const bool, start: usize, end: usize) bool {
    if (start == 0 or end <= start or end > free.len) return false;
    for (free[start..end]) |f| if (!f) return false;
    return true;
}

/// The prompt rows to warm while a group forwards: the uncached tails of the next `depth` queued
/// eligible slots, in admission order, up to `budget` tokens. Null when nothing is worth warming.
pub const Prefetch = struct {
    slots: usize,
    tokens: usize,
};

pub fn prefetchPlan(facts: []const Fact, from: usize, depth: usize, budget: usize) ?Prefetch {
    if (depth == 0 or budget == 0) return null;
    var slots: usize = 0;
    var tokens: usize = 0;
    for (facts[from..], 0..) |f, i| {
        if (i >= depth) break;
        if (!f.eligible or f.tail == 0) continue;
        const take = @min(f.tail, budget -| tokens);
        if (take == 0) break;
        tokens += take;
        slots += 1;
    }
    if (slots == 0) return null;
    return .{ .slots = slots, .tokens = tokens };
}

/// What the group-size calibration probe may rest on (#1662): a burst that admits eight rows has no
/// cost-table entry for eight rows. A priced plain tick of that row count is what the planner prices a
/// probe against; when the table holds none, the probe must still run — on the prior of what the same
/// model measured at a neighbouring row count, so an unpriced burst calibrates instead of staying plain.
pub const ProbeBasis = enum {
    /// A trusted plain tick of this exact row count.
    priced,
    /// No price for this row count: probe on the sibling row count's prior.
    unpriced_sibling,
    /// Nothing measured at all: the prior is the planner's own floor, one round only.
    cold,
};

pub fn probeBasis(priced: bool, sibling: bool) ProbeBasis {
    if (priced) return .priced;
    return if (sibling) .unpriced_sibling else .cold;
}

/// The row count whose measured plain tick stands in for an unpriced `n`-row burst: the nearest count
/// the table priced, preferring fewer rows (their tick is a lower bound on `n` rows' tick).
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

/// One calibration tick's widths: `n` rows of `width`, the widest a group probes at once.
pub fn probeWidths(n: usize, width: u8, out: []u8) usize {
    const rows = @min(@min(n, out.len), GROUP_MAX_ROWS);
    @memset(out[0..rows], width);
    return rows;
}

/// How many further burst slots one pass runs after the first, so a group of short prompts is admitted in one pass
/// instead of one arrival per loop turn. A pass that served the decoding streams (the burst gate opened) drains
/// none: the streams decoding are paid before another burst row.
pub fn burstDrain(group: usize, decoders_paid: bool) usize {
    if (decoders_paid or group < GROUP_MIN_ROWS) return 0;
    return group - 1;
}

// ── tests ──

test "groupOrder: the first eligible slot's model leads, others keep their order, a lone eligible slot leads alone" {
    var order: [6]usize = undefined;
    const mixed = [_]Fact{
        .{ .model = 1, .eligible = false },
        .{ .model = 2, .eligible = true },
        .{ .model = 3, .eligible = true },
        .{ .model = 2, .eligible = true },
        .{ .model = 2, .eligible = false },
        .{ .model = 2, .eligible = true },
    };
    try testing.expectEqual(@as(usize, 3), groupOrder(&mixed, &order));
    try testing.expectEqualSlices(usize, &.{ 1, 3, 5, 0, 2, 4 }, &order);
    const lone = [_]Fact{ .{ .model = 1, .eligible = true }, .{ .model = 2, .eligible = true }, .{ .model = 3, .eligible = false } };
    try testing.expectEqual(@as(usize, 1), groupOrder(&lone, order[0..3]));
    try testing.expectEqualSlices(usize, &.{ 0, 1, 2 }, order[0..3]);
    const none = [_]Fact{.{ .model = 1, .eligible = false }};
    try testing.expectEqual(@as(usize, 0), groupOrder(&none, order[0..1]));
    var many: [GROUP_MAX_ROWS + 2]Fact = @splat(.{ .model = 7, .eligible = true });
    var wide: [GROUP_MAX_ROWS + 2]usize = undefined;
    try testing.expectEqual(GROUP_MAX_ROWS, groupOrder(&many, &wide));
    for (wide, 0..) |o, i| try testing.expectEqual(i, o);
    many[0].eligible = false;
    try testing.expectEqual(GROUP_MAX_ROWS, groupOrder(&many, &wide));
    try testing.expectEqual(@as(usize, 0), wide[GROUP_MAX_ROWS]);
}

test "fillGroup: a pair stays serial, three rows batch, a burst past the ceiling splits" {
    try testing.expectEqual(@as(usize, 0), fillGroup(0));
    try testing.expectEqual(@as(usize, 0), fillGroup(1));
    // A pair prefills one by one: its first row decodes (warming its MTP head) while the second prefills.
    try testing.expectEqual(@as(usize, 0), fillGroup(2));
    try testing.expectEqual(GROUP_MIN_ROWS, fillGroup(3));
    try testing.expectEqual(@as(usize, 8), fillGroup(8));
    // The x8 burst is the case this exists for: eight rows, one admission, one group.
    try testing.expectEqual(GROUP_MAX_ROWS, fillGroup(9));
    try testing.expectEqual(GROUP_MAX_ROWS, fillGroup(64));
}

test "slotBlock: a group takes one contiguous block, block 0 stays the solo path, n=0 and oversize refused" {
    const b = slotBlock(1, 4).?;
    try testing.expectEqual(@as(usize, 1), b.start);
    try testing.expectEqual(@as(usize, 5), b.end);
    try testing.expect(slotBlock(0, 4) == null);
    try testing.expect(slotBlock(1, 0) == null);
    try testing.expect(slotBlock(1, GROUP_MAX_ROWS + 1) == null);
    // A group of one is not a block.
    try testing.expect(slotBlock(3, 1).?.end == 4);
}

test "blockFree: one busy block refuses the whole group, so no slot waits behind a reservation" {
    var free = [_]bool{ false, true, true, true, false, true, true, true };
    try testing.expect(blockFree(&free, 1, 4));
    try testing.expect(!blockFree(&free, 2, 6));
    try testing.expect(!blockFree(&free, 0, 2));
    try testing.expect(!blockFree(&free, 4, 4));
    try testing.expect(!blockFree(&free, 1, free.len + 1));
    // The group a burst takes after the first frees its block.
    free[4] = true;
    try testing.expect(blockFree(&free, 2, 6));
}

test "prefetchPlan: the following group's tails are warmed in admission order within the budget" {
    const facts = [_]Fact{
        .{ .model = 1, .eligible = true, .tail = 512 },
        .{ .model = 1, .eligible = true, .tail = 2048 },
        .{ .model = 1, .eligible = false, .tail = 4096 },
        .{ .model = 1, .eligible = true, .tail = 64 },
    };
    const p = prefetchPlan(&facts, 1, 2, 1024).?;
    try testing.expectEqual(@as(usize, 1), p.slots);
    try testing.expectEqual(@as(usize, 1024), p.tokens);
    const all = prefetchPlan(&facts, 0, 8, 8192).?;
    try testing.expectEqual(@as(usize, 3), all.slots);
    try testing.expectEqual(@as(usize, 512 + 2048 + 64), all.tokens);
    try testing.expect(prefetchPlan(&facts, 4, 8, 8192) == null);
    try testing.expect(prefetchPlan(&facts, 0, 0, 8192) == null);
    try testing.expect(prefetchPlan(&facts, 0, 8, 0) == null);
}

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

test "probeWidths: one calibration tick's rows, never past the group ceiling" {
    var out: [GROUP_MAX_ROWS + 2]u8 = undefined;
    try testing.expectEqual(@as(usize, 8), probeWidths(8, 2, &out));
    for (out[0..8]) |w| try testing.expectEqual(@as(u8, 2), w);
    try testing.expectEqual(GROUP_MAX_ROWS, probeWidths(64, 3, &out));
    try testing.expectEqual(@as(usize, 2), probeWidths(2, 1, &out));
    try testing.expectEqual(@as(u8, 1), out[0]);
    try testing.expectEqual(@as(u8, 3), out[2]);
}

test "burstDrain: one pass drains a burst group, none when the streams decoding were paid or for a pair" {
    try testing.expectEqual(@as(usize, 7), burstDrain(8, false));
    try testing.expectEqual(@as(usize, 2), burstDrain(3, false));
    try testing.expectEqual(@as(usize, 0), burstDrain(2, false));
    try testing.expectEqual(@as(usize, 0), burstDrain(0, false));
    // The burst gate opened: the streams decoding are served before another burst row.
    try testing.expectEqual(@as(usize, 0), burstDrain(8, true));
}
