const std = @import("std");
const testing = std.testing;

pub const MAX_WIDTH: u32 = 16;
pub const MAX_GROUP_ROWS: u32 = 16;
/// KV buckets on `round_cost`'s grid (`round_cost.N_BUCKETS`): the full-attention layout
/// goes on to 512k and 768k, so buckets 9 and 10 are legal shapes, not out-of-range ones.
const N_BUCKETS = 11;
pub const MIN_SAMPLES: u32 = 3;
pub const BETA: f32 = 0.10;
pub const RESEED_GAP: u32 = 64;
pub const Verdict = enum { folded, reseeded, bad_sample, out_of_range, wall_mismatch };
pub const GroupWall = enum(u8) { unset, round, verify };

pub const Cell = struct {
    ms: f32 = 0,
    tok: f32 = 0,
    n: u32 = 0,
    /// EMA variance of the folded samples (0 on a reseed or a sibling extrapolation).
    variance: f32 = 0,
    /// Sum of squared sample weights (`1/n` during the running-mean window, EMA thereafter) for SEM bounds.
    mean_weight_sq: f32 = 1,
    /// Observations folded since cold start or the last stale reseed past `RESEED_GAP`.
    fresh: u32 = 0,
    /// `Table.shape_seq` at the last fold — the reseed clock.
    last_seen: u32 = 0,
    wall: GroupWall = .unset,

    pub fn msPerTok(self: Cell) ?f32 {
        if (self.n == 0 or self.tok <= 0) return null;
        return self.ms / self.tok;
    }
};

pub const GroupShape = struct {
    n: u8 = 0,
    kv_format: u64 = 0,
    head_format: u64 = 0,
    padding: u16 = 0,
    attention: u8 = 0,
    moe: u8 = 0,
    head_calls: u16 = 0,
    rows: [MAX_GROUP_ROWS]u64 = @splat(0),

    pub fn samplingMode(rerank: bool, confidence: bool, proposal: bool, stochastic: bool) u8 {
        return @as(u8, @intFromBool(rerank)) | (@as(u8, @intFromBool(confidence)) << 1) |
            (@as(u8, @intFromBool(proposal)) << 2) | (@as(u8, @intFromBool(stochastic)) << 3);
    }

    pub fn row(verify: u8, head: u8, base: u8, kv: u8, head_kv: u8, history: u8, mode: u8) u64 {
        var value: u64 = 0;
        for ([_]u8{ mode, history, head_kv, kv, base, head, verify }) |byte| value = (value << 8) | byte;
        return value;
    }

    pub fn part(code: u64, shift: u6) u8 {
        return @truncate(code >> shift);
    }

    pub fn valid(self: GroupShape) bool {
        if (self.n < 1 or self.n > MAX_GROUP_ROWS or self.padding > MAX_GROUP_ROWS * (MAX_WIDTH + 1)) return false;
        for (self.rows[0..self.n]) |code| {
            if (code >> 56 != 0 or part(code, 0) > MAX_WIDTH or part(code, 8) > MAX_WIDTH or part(code, 16) > part(code, 8)) return false;
            if (part(code, 24) >= N_BUCKETS or part(code, 32) >= N_BUCKETS or part(code, 40) > MAX_WIDTH + 2 or part(code, 48) > 15) return false;
        }
        return true;
    }

    pub fn canonical(self: GroupShape) GroupShape {
        var out = self;
        std.sort.pdq(u64, out.rows[0..out.n], {}, std.sort.asc(u64));
        @memset(out.rows[out.n..], 0);
        return out;
    }

    pub fn width(self: *const GroupShape) u32 {
        var result: u32 = 0;
        for (self.rows[0..self.n]) |code| result = @max(result, part(code, 0));
        return result;
    }

    fn same(a: *const GroupShape, b: *const GroupShape) bool {
        if (a.n != b.n or a.kv_format != b.kv_format or a.head_format != b.head_format or
            a.padding != b.padding or a.attention != b.attention or a.moe != b.moe or
            a.head_calls != b.head_calls) return false;
        return std.mem.eql(u64, &a.rows, &b.rows);
    }
};

/// Row masks of the planner's pooled cohorts: the plain cohort pools rows across their own KV bucket
/// (`part(.., 24)`), the recurring cohort across KV bucket, head KV bucket and head history.
pub const PLAIN_ROW_MASK: u64 = ~(@as(u64, 0xff) << 24);
pub const RECURRING_ROW_MASK: u64 = ~((@as(u64, 0xff) << 24) | (@as(u64, 0xff) << 32) | (@as(u64, 0xff) << 40));

/// The canonical summaries a planner price compares a query key against, computed once when a
/// `ShapeCell` is populated so a 256-slot scan is scalar compares and `std.mem.eql` alone.
pub const ShapeMeta = struct {
    /// `shape.n`: the row count the sorted summaries cover.
    n: u8 = 0,
    /// Rows masked with `PLAIN_ROW_MASK`, sorted, zero-padded past `shape.n`.
    plain_rows: [MAX_GROUP_ROWS]u64 = @splat(0),
    /// Rows masked with `RECURRING_ROW_MASK`, sorted, zero-padded past `shape.n`.
    recurring_rows: [MAX_GROUP_ROWS]u64 = @splat(0),
    max_part24: u8 = 0,
    max_part32: u8 = 0,
    /// `GroupShape.width()`: the widest row's drafts.
    width: u8 = 0,
    /// Sum of the rows' drafts.
    sum_drafts: u16 = 0,
    /// The sampling mode every speculative row shares, `null` when none or several do.
    spec_mode: ?u8 = null,
    /// Any speculative row carrying a cold head history (`part(code, 40) < 2`).
    has_cold_spec: bool = false,

    pub fn of(shape: *const GroupShape) ShapeMeta {
        var meta = ShapeMeta{};
        var plain: [MAX_GROUP_ROWS]u64 = @splat(0);
        var recurring: [MAX_GROUP_ROWS]u64 = @splat(0);
        const n: usize = @min(shape.n, MAX_GROUP_ROWS);
        meta.n = @intCast(n);
        var mode: ?u8 = null;
        var mode_mixed = false;
        for (shape.rows[0..n], 0..) |code, i| {
            const drafts = GroupShape.part(code, 0);
            meta.max_part24 = @max(meta.max_part24, GroupShape.part(code, 24));
            meta.max_part32 = @max(meta.max_part32, GroupShape.part(code, 32));
            meta.width = @max(meta.width, drafts);
            meta.sum_drafts +|= drafts;
            plain[i] = code & PLAIN_ROW_MASK;
            recurring[i] = code & RECURRING_ROW_MASK;
            if (drafts == 0) continue;
            if (GroupShape.part(code, 40) < 2) meta.has_cold_spec = true;
            const row_mode = GroupShape.part(code, 48);
            if (mode) |prev| {
                if (prev != row_mode) mode_mixed = true;
            } else mode = row_mode;
        }
        std.sort.pdq(u64, plain[0..n], {}, std.sort.asc(u64));
        std.sort.pdq(u64, recurring[0..n], {}, std.sort.asc(u64));
        meta.plain_rows = plain;
        meta.recurring_rows = recurring;
        meta.spec_mode = if (mode_mixed) null else mode;
        return meta;
    }
};

/// The row order `input.canonical()` sorts the shape into, so a round's per-row emitted counts can be
/// recorded against its canonical rows.
fn canonicalOrder(shape: *const GroupShape) [MAX_GROUP_ROWS]usize {
    var order: [MAX_GROUP_ROWS]usize = undefined;
    for (0..shape.n) |i| order[i] = i;
    std.sort.insertion(usize, order[0..shape.n], shape, struct {
        fn less(input: *const GroupShape, a: usize, b: usize) bool {
            return input.rows[a] < input.rows[b];
        }
    }.less);
    return order;
}

pub const ShapeCell = struct {
    shape: GroupShape = .{},
    /// `ShapeMeta.of(&shape)`, memoized when `observeShape` populates the slot. Cells written whole by
    /// a test keep `meta_set == false` and summarize on their first read.
    meta: ShapeMeta = .{},
    meta_set: bool = false,
    cell: Cell = .{},
    variance: f32 = 0,
    // A restored estimate starts conservatively as one observation.
    mean_weight_sq: f32 = 1,
    emitted: [MAX_GROUP_ROWS]u32 = @splat(0),

    pub fn metaFor(self: *ShapeCell) ShapeMeta {
        if (!self.meta_set) {
            self.meta = ShapeMeta.of(&self.shape);
            self.meta_set = true;
        }
        return self.meta;
    }
};

pub const TABLE_SLOTS: usize = 256;
/// Protected capacity reserved for plain (`width() == 0`) baseline cells so speculative shapes
/// can never LRU-evict steady-state plain measurements.
pub const PLAIN_RESERVE: usize = 64;

pub const Table = struct {
    shapes: [TABLE_SLOTS]ShapeCell = @splat(.{}),
    shape_seq: u32 = 0,

    /// Folds one round of `input`'s shape, `ms` measured around the round's own work.
    pub fn observeShape(self: *Table, input: GroupShape, ms: f32, emitted: []const u32, wall: GroupWall) Verdict {
        if (!input.valid() or emitted.len != input.n or wall == .unset) return .out_of_range;
        if (!std.math.isFinite(ms) or ms <= 0) return .bad_sample;
        var tokens: u32 = 0;
        for (emitted) |count| {
            if (count == 0 or count > MAX_WIDTH + 1) return .bad_sample;
            tokens += count;
        }
        const key = input.canonical();
        const is_plain = key.width() == 0;
        var exact_idx: ?usize = null;
        var first_empty: ?usize = null;
        var plain_count: usize = 0;
        var spec_count: usize = 0;
        var oldest_plain: ?usize = null;
        var oldest_plain_age: u32 = 0;
        var oldest_spec: ?usize = null;
        var oldest_spec_age: u32 = 0;
        for (&self.shapes, 0..) |*entry, i| {
            if (entry.cell.n == 0) {
                if (first_empty == null) first_empty = i;
                continue;
            }
            if (GroupShape.same(&entry.shape, &key)) {
                exact_idx = i;
                break;
            }
            const age = self.shape_seq -% entry.cell.last_seen;
            if (entry.shape.width() == 0) {
                plain_count += 1;
                if (oldest_plain == null or age >= oldest_plain_age) {
                    oldest_plain = i;
                    oldest_plain_age = age;
                }
            } else {
                spec_count += 1;
                if (oldest_spec == null or age >= oldest_spec_age) {
                    oldest_spec = i;
                    oldest_spec_age = age;
                }
            }
        }
        const spec_cap = self.shapes.len - PLAIN_RESERVE;
        const victim: usize = exact_idx orelse if (is_plain) blk: {
            if (plain_count < PLAIN_RESERVE) {
                if (first_empty) |e| break :blk e;
                if (oldest_spec) |s| break :blk s;
            }
            break :blk oldest_plain orelse first_empty orelse 0;
        } else blk: {
            if (spec_count < spec_cap) {
                if (first_empty) |e| break :blk e;
            }
            break :blk oldest_spec orelse first_empty orelse oldest_plain orelse 0;
        };
        var entry = &self.shapes[victim];
        if (entry.cell.n == 0 or !GroupShape.same(&entry.shape, &key)) {
            // A new shape starts a clean slot: the fold, variance and emitted order below all begin cold.
            entry.* = .{ .shape = key, .meta = ShapeMeta.of(&key), .meta_set = true };
        }
        if (entry.cell.n > 0 and entry.cell.wall != wall) return .wall_mismatch;
        self.shape_seq +%= 1;
        const old = entry.cell;
        const result = foldInto(&entry.cell, ms, @floatFromInt(tokens), self.shape_seq);
        entry.cell.wall = wall;
        if (result == .reseeded) {
            entry.variance = 0;
            entry.mean_weight_sq = 1;
        } else {
            const beta: f32 = if (old.fresh < MIN_SAMPLES) 1.0 / @as(f32, @floatFromInt(old.fresh + 1)) else BETA;
            const delta = ms - old.ms;
            entry.variance = (1 - beta) * (entry.variance + beta * delta * delta);
            entry.mean_weight_sq = (1 - beta) * (1 - beta) * entry.mean_weight_sq + beta * beta;
        }
        const order = canonicalOrder(&input);
        for (order[0..input.n], 0..) |row_index, i| entry.emitted[i] = emitted[row_index];
        return result;
    }

    pub fn shapeCell(self: *const Table, input: GroupShape) ?ShapeCell {
        if (!input.valid()) return null;
        const key = input.canonical();
        for (&self.shapes) |*entry| if (entry.cell.n > 0 and GroupShape.same(&entry.shape, &key)) return entry.*;
        return null;
    }

    fn foldInto(cell: *Cell, ms: f32, tokens: f32, clock: u32) Verdict {
        defer cell.last_seen = clock;
        // Cold starts and gaps past RESEED_GAP begin a fresh regime cleanly so old-regime
        // outliers cannot poison the variance of a returning shape's first re-probe.
        if (cell.n == 0 or clock -% cell.last_seen > RESEED_GAP) {
            cell.ms = ms;
            cell.tok = tokens;
            cell.n +|= 1;
            cell.fresh = 1;
            return .reseeded;
        }
        // The first MIN_SAMPLES of a regime are a running MEAN (an EMA seeded from
        // sample 1 is still sample 1 at n=3); the EMA takes over after.
        const beta: f32 = if (cell.fresh < MIN_SAMPLES) 1.0 / @as(f32, @floatFromInt(cell.fresh + 1)) else BETA;
        cell.ms += beta * (ms - cell.ms);
        cell.tok += beta * (tokens - cell.tok);
        cell.n +|= 1;
        cell.fresh +|= 1;
        return .folded;
    }
};

/// Plain (`width() == 0`) group-size cells: one per admitted row count a load actually ran, `n` in
/// 1..=MAX_GROUP_ROWS. `Table` keys a cell on the whole shape (KV bucket, head history, sampling mode),
/// so a burst that admits a row count the load never ran holds no cell at all and the planner has no
/// plain tick to price a probe against (#1662). These cells key on the row count alone, which is what an
/// unpriced burst can stand on.
pub const SIZE_SLOTS: usize = MAX_GROUP_ROWS;

pub const SizeCell = struct {
    n: u8 = 0,
    ms: f32 = 0,
    variance: f32 = 0,
    mean_weight_sq: f32 = 1,
    samples: u32 = 0,
    /// `Table.shape_seq` at the last fold — the reseed clock.
    last_seen: u32 = 0,
};

pub const SizeTable = struct {
    cells: [SIZE_SLOTS]SizeCell = @splat(.{}),

    fn cellFor(self: *SizeTable, n: usize) ?*SizeCell {
        if (n == 0 or n > SIZE_SLOTS) return null;
        return &self.cells[n - 1];
    }

    /// The row counts this table priced (with at least `MIN_SAMPLES` samples).
    pub fn measured(self: *const SizeTable, out: []usize) usize {
        var count: usize = 0;
        for (self.cells, 0..) |cell, i| {
            if (cell.n == 0 or cell.samples < MIN_SAMPLES or count >= out.len) continue;
            out[count] = i + 1;
            count += 1;
        }
        return count;
    }

    /// Folds one plain tick of `n` rows: the first MIN_SAMPLES are a running mean, the EMA takes over after.
    pub fn observe(self: *SizeTable, n: usize, ms: f32, clock: u32) Verdict {
        if (!std.math.isFinite(ms) or ms <= 0) return .bad_sample;
        const cell = self.cellFor(n) orelse return .out_of_range;
        if (cell.n == 0 or clock -% cell.last_seen > RESEED_GAP) {
            cell.* = .{ .n = @intCast(n), .ms = ms, .variance = 0, .mean_weight_sq = 1, .samples = 1, .last_seen = clock };
            return .reseeded;
        }
        const beta: f32 = if (cell.samples < MIN_SAMPLES) 1.0 / @as(f32, @floatFromInt(cell.samples + 1)) else BETA;
        const delta = ms - cell.ms;
        cell.variance = (1 - beta) * (cell.variance + beta * delta * delta);
        cell.mean_weight_sq = (1 - beta) * (1 - beta) * cell.mean_weight_sq + beta * beta;
        cell.ms += beta * delta;
        cell.samples +|= 1;
        cell.last_seen = clock;
        return .folded;
    }

    /// The `n`-row plain tick, if this table holds `MIN_SAMPLES` of it.
    pub fn tick(self: *const SizeTable, n: usize) ?Cell {
        if (n == 0 or n > SIZE_SLOTS) return null;
        const cell = &self.cells[n - 1];
        if (cell.n == 0 or cell.samples < MIN_SAMPLES) return null;
        return .{ .ms = cell.ms, .tok = @floatFromInt(n), .n = cell.samples, .variance = cell.variance, .mean_weight_sq = cell.mean_weight_sq, .fresh = cell.samples, .last_seen = cell.last_seen };
    }

    /// The plain tick an unpriced `n`-row burst prices its probe from: this row count's own, else the
    /// nearest measured one scaled by the row ratio (a burst of `n` rows reads the trunk `n` times where
    /// the sibling read it `m` times), never below the sibling's own measured tick.
    pub fn priceFor(self: *const SizeTable, n: usize, priced: []const usize) ?Cell {
        if (self.tick(n)) |own| return own;
        const m = prefill_rows.siblingRows(n, priced) orelse return null;
        var sibling = self.tick(m) orelse return null;
        if (m == 0 or n == 0) return null;
        const ratio = @as(f32, @floatFromInt(n)) / @as(f32, @floatFromInt(m));
        sibling.ms *= @max(ratio, 1.0);
        sibling.tok = @floatFromInt(n);
        sibling.variance = 0;
        sibling.mean_weight_sq = 1;
        sibling.fresh = 1;
        return sibling;
    }

    /// A row count this table has no trusted tick of, whose nearest sibling it does: the probe a burst
    /// must run instead of staying plain.
    pub fn needsProbe(self: *const SizeTable, n: usize, priced: []const usize) bool {
        if (self.tick(n) != null) return false;
        return prefill_rows.siblingRows(n, priced) != null;
    }
};

const prefill_rows = @import("prefill_rows.zig");

test "group cost geometry separates equal-max-width vectors and execution arms" {
    var table: Table = .{};
    var a = GroupShape{ .n = 3, .kv_format = 8, .head_format = 8 };
    a.rows[0] = GroupShape.row(1, 1, 1, 2, 1, 2, 1);
    a.rows[1] = GroupShape.row(4, 4, 4, 2, 1, 2, 1);
    a.rows[2] = a.rows[1];
    var b = a;
    b.rows[0] = GroupShape.row(2, 2, 2, 2, 1, 2, 1);
    b.rows[1] = GroupShape.row(3, 3, 3, 2, 1, 2, 1);
    _ = table.observeShape(a, 30, &.{ 1, 2, 3 }, .round);
    _ = table.observeShape(b, 60, &.{ 2, 2, 3 }, .round);
    try testing.expectEqual(@as(f32, 30), table.shapeCell(a).?.cell.ms);
    try testing.expectEqual(@as(f32, 60), table.shapeCell(b).?.cell.ms);
    inline for (.{ "kv_format", "head_format", "padding", "attention", "moe", "head_calls" }) |field| {
        var other = a;
        @field(other, field) += 1;
        try testing.expect(table.shapeCell(other) == null);
    }
    var reversed = a;
    std.mem.reverse(u64, reversed.rows[0..reversed.n]);
    try testing.expectEqual(@as(f32, 30), table.shapeCell(reversed).?.cell.ms);
    try testing.expectEqual(Verdict.wall_mismatch, table.observeShape(a, 50, &.{ 1, 2, 3 }, .verify));
}

test "mean cost weights track EMA memory and lose confidence after a reseed" {
    var table: Table = .{};
    var shape = GroupShape{ .n = 1 };
    shape.rows[0] = GroupShape.row(2, 2, 2, 1, 0, 3, 1);
    for (0..3) |_| _ = table.observeShape(shape, 75, &.{3}, .round);
    try testing.expectApproxEqAbs(@as(f32, 1.0 / 3.0), table.shapeCell(shape).?.mean_weight_sq, 0.00001);
    for (0..200) |_| _ = table.observeShape(shape, 75, &.{3}, .round);
    const mature = table.shapeCell(shape).?.mean_weight_sq;
    try testing.expectApproxEqAbs(BETA / (2 - BETA), mature, 0.00001);
    table.shape_seq +%= RESEED_GAP + 1;
    try testing.expectEqual(Verdict.reseeded, table.observeShape(shape, 75, &.{3}, .round));
    try testing.expectEqual(@as(f32, 1), table.shapeCell(shape).?.mean_weight_sq);
    try testing.expectEqual(@as(u32, 1), table.shapeCell(shape).?.cell.fresh);
    for (0..2) |_| _ = table.observeShape(shape, 75, &.{3}, .round);
    try testing.expectEqual(@as(u32, 3), table.shapeCell(shape).?.cell.fresh);
    try testing.expectApproxEqAbs(@as(f32, 1.0 / 3.0), table.shapeCell(shape).?.mean_weight_sq, 0.00001);
}

test "stale reseed restarts running mean and variance cleanly without old-regime variance poison" {
    var table: Table = .{};
    var shape = GroupShape{ .n = 1 };
    shape.rows[0] = GroupShape.row(1, 1, 1, 2, 1, 2, 1);
    for (0..3) |_| _ = table.observeShape(shape, 130, &.{2}, .round);
    table.shape_seq +%= RESEED_GAP + 1;
    try testing.expectEqual(Verdict.reseeded, table.observeShape(shape, 40, &.{2}, .round));
    const reseeded = table.shapeCell(shape).?;
    try testing.expectEqual(@as(f32, 40), reseeded.cell.ms);
    try testing.expectEqual(@as(f32, 0), reseeded.variance);
    try testing.expectEqual(@as(f32, 1), reseeded.mean_weight_sq);
}

test "plain baseline cells are protected from LRU eviction by speculative shapes" {
    var table: Table = .{};
    var plain2 = GroupShape{ .n = 2, .kv_format = 8 };
    plain2.rows[0] = GroupShape.row(0, 0, 0, 4, 0, 0, 0);
    plain2.rows[1] = GroupShape.row(0, 0, 0, 5, 0, 0, 0);
    var plain4 = GroupShape{ .n = 4, .kv_format = 8 };
    @memset(plain4.rows[0..4], GroupShape.row(0, 0, 0, 6, 0, 0, 0));
    for (0..3) |_| {
        _ = table.observeShape(plain2, 35, &.{ 1, 1 }, .round);
        _ = table.observeShape(plain4, 58, &.{ 1, 1, 1, 1 }, .round);
    }

    // Flood with more distinct speculative shapes than total table capacity.
    const flood_n = TABLE_SLOTS + 64;
    for (0..flood_n) |idx| {
        var spec = GroupShape{ .n = 4, .kv_format = 8, .head_format = 8, .head_calls = @intCast(idx) };
        @memset(spec.rows[0..4], GroupShape.row(2, 2, 2, 6, 6, 2, 1));
        try testing.expectEqual(Verdict.reseeded, table.observeShape(spec, 95, &.{ 3, 3, 3, 3 }, .round));
    }

    // Plain baselines must survive completely untouched.
    const p2 = table.shapeCell(plain2) orelse return error.TestUnexpectedResult;
    const p4 = table.shapeCell(plain4) orelse return error.TestUnexpectedResult;
    try testing.expectEqual(@as(f32, 35), p2.cell.ms);
    try testing.expectEqual(@as(u32, 3), p2.cell.n);
    try testing.expectEqual(@as(f32, 58), p4.cell.ms);
    try testing.expectEqual(@as(u32, 3), p4.cell.n);

    // Speculative occupancy stays bounded at TABLE_SLOTS - PLAIN_RESERVE, evicting only oldest spec cells.
    var spec_live: usize = 0;
    for (table.shapes) |entry| {
        if (entry.cell.n > 0 and entry.shape.width() > 0) spec_live += 1;
    }
    try testing.expectEqual(TABLE_SLOTS - PLAIN_RESERVE, spec_live);

    // Newest speculative shape is present; oldest speculative shape was evicted.
    var newest = GroupShape{ .n = 4, .kv_format = 8, .head_format = 8, .head_calls = @intCast(flood_n - 1) };
    @memset(newest.rows[0..4], GroupShape.row(2, 2, 2, 6, 6, 2, 1));
    try testing.expect(table.shapeCell(newest) != null);
    var oldest = GroupShape{ .n = 4, .kv_format = 8, .head_format = 8, .head_calls = 0 };
    @memset(oldest.rows[0..4], GroupShape.row(2, 2, 2, 6, 6, 2, 1));
    try testing.expect(table.shapeCell(oldest) == null);

    // Plain insertions beyond PLAIN_RESERVE evict only oldest plain entries, leaving spec intact.
    for (0..PLAIN_RESERVE + 4) |idx| {
        var extra_plain = GroupShape{ .n = 1, .kv_format = 8, .head_calls = @intCast(idx + 1) };
        extra_plain.rows[0] = GroupShape.row(0, 0, 0, 2, 0, 0, 0);
        _ = table.observeShape(extra_plain, 20, &.{1}, .round);
    }
    try testing.expect(table.shapeCell(newest) != null);
}

test "a round's emitted counts follow the canonical row order" {
    var table: Table = .{};
    var shape = GroupShape{ .n = 3 };
    shape.rows[0] = GroupShape.row(2, 2, 2, 3, 0, 2, 1);
    shape.rows[1] = GroupShape.row(1, 1, 1, 3, 0, 2, 1);
    shape.rows[2] = GroupShape.row(3, 3, 3, 3, 0, 2, 1);
    // Per-row emitted counts (at most width + 1 each); the verdict must accept the round for them to be recorded.
    try testing.expect(table.observeShape(shape, 40, &.{ 3, 2, 4 }, .round) != .bad_sample);
    try testing.expectEqualSlices(u32, &.{ 2, 3, 4 }, table.shapes[0].emitted[0..3]);
}

test "shape meta matches the canonical summaries the planner scans for" {
    var shape = GroupShape{ .n = 3, .kv_format = 8, .head_format = 8 };
    shape.rows[0] = GroupShape.row(2, 2, 2, 5, 2, 3, 1);
    shape.rows[1] = GroupShape.row(4, 4, 4, 2, 1, 1, 1);
    shape.rows[2] = GroupShape.row(2, 2, 2, 5, 2, 2, 1);
    const meta = ShapeMeta.of(&shape);
    try testing.expectEqual(@as(u8, 4), meta.width);
    try testing.expectEqual(@as(u16, 8), meta.sum_drafts);
    try testing.expectEqual(@as(u8, 5), meta.max_part24);
    try testing.expectEqual(@as(u8, 2), meta.max_part32);
    try testing.expect(meta.has_cold_spec);
    try testing.expectEqual(@as(?u8, 1), meta.spec_mode);

    // Masked, sorted, zero-padded rows equal the planner's own sort of the masked rows.
    var plain: [MAX_GROUP_ROWS]u64 = @splat(0);
    var recurring: [MAX_GROUP_ROWS]u64 = @splat(0);
    for (shape.rows[0..shape.n], 0..) |code, i| {
        plain[i] = code & PLAIN_ROW_MASK;
        recurring[i] = code & RECURRING_ROW_MASK;
    }
    std.sort.pdq(u64, plain[0..shape.n], {}, std.sort.asc(u64));
    std.sort.pdq(u64, recurring[0..shape.n], {}, std.sort.asc(u64));
    try testing.expectEqualSlices(u64, &plain, &meta.plain_rows);
    try testing.expectEqualSlices(u64, &recurring, &meta.recurring_rows);

    // Plain shapes carry no speculative row, and mixed modes have no single mode.
    var plain_shape = GroupShape{ .n = 2 };
    plain_shape.rows[0] = GroupShape.row(0, 0, 0, 3, 0, 0, 8);
    plain_shape.rows[1] = GroupShape.row(0, 0, 0, 4, 0, 0, 0);
    const plain_meta = ShapeMeta.of(&plain_shape);
    try testing.expectEqual(@as(u8, 0), plain_meta.width);
    try testing.expect(!plain_meta.has_cold_spec);
    try testing.expectEqual(@as(?u8, null), plain_meta.spec_mode);
    var mixed = shape;
    mixed.rows[1] = GroupShape.row(4, 4, 4, 2, 1, 1, 9);
    try testing.expectEqual(@as(?u8, null), ShapeMeta.of(&mixed).spec_mode);
}

test "a table slot carries the memoized meta of the shape it holds" {
    var table: Table = .{};
    var shape = GroupShape{ .n = 2, .kv_format = 8, .head_format = 8 };
    shape.rows[0] = GroupShape.row(2, 2, 2, 5, 2, 3, 1);
    shape.rows[1] = GroupShape.row(0, 0, 0, 4, 0, 0, 0);
    _ = table.observeShape(shape, 42, &.{ 2, 1 }, .round);
    const entry = &table.shapes[0];
    try testing.expect(entry.meta_set);
    try testing.expectEqual(ShapeMeta.of(&shape), entry.metaFor());
    try testing.expectEqual(@as(u8, 2), entry.metaFor().width);
    // A cell a test writes whole keeps `meta_set == false` and still summarizes on read.
    table.shapes[1] = .{ .shape = shape, .cell = .{ .ms = 10, .n = 1 } };
    try testing.expect(!table.shapes[1].meta_set);
    try testing.expectEqual(@as(u8, 2), table.shapes[1].metaFor().width);
    try testing.expect(table.shapes[1].meta_set);
}

test "full-attention KV buckets 9 and 10 are valid shapes and fold without OOB" {
    var table: Table = .{};
    var shape = GroupShape{ .n = 2, .kv_format = 8, .head_format = 8 };
    shape.rows[0] = GroupShape.row(2, 2, 2, 9, 10, 10, 1);
    shape.rows[1] = GroupShape.row(0, 0, 0, 10, 0, 0, 0);
    try testing.expect(shape.valid());
    try testing.expectEqual(Verdict.reseeded, table.observeShape(shape, 42, &.{ 2, 1 }, .round));
    try testing.expectEqual(@as(f32, 42), table.shapeCell(shape).?.cell.ms);

    // One past the grid's last bucket is still rejected.
    var past = shape;
    past.rows[0] = GroupShape.row(2, 2, 2, 11, 10, 10, 1);
    try testing.expect(!past.valid());
    try testing.expectEqual(Verdict.out_of_range, table.observeShape(past, 42, &.{ 2, 1 }, .round));
}

test "group-size table: a burst's row count folds, reseeds on a stale gap, and refuses a bad sample" {
    var table: SizeTable = .{};
    try testing.expectEqual(Verdict.reseeded, table.observe(8, 120, 1));
    try testing.expect(table.tick(8) == null);
    for (2..4) |clock| try testing.expectEqual(Verdict.folded, table.observe(8, 120, @intCast(clock)));
    const tick = table.tick(8).?;
    try testing.expectEqual(@as(f32, 120), tick.ms);
    try testing.expectEqual(@as(u32, 3), tick.n);
    try testing.expectEqual(Verdict.bad_sample, table.observe(8, 0, 5));
    try testing.expectEqual(Verdict.out_of_range, table.observe(0, 5, 5));
    try testing.expectEqual(Verdict.out_of_range, table.observe(SIZE_SLOTS + 1, 5, 5));
    // A gap past RESEED_GAP begins a fresh regime: the old mean does not carry over.
    try testing.expectEqual(Verdict.reseeded, table.observe(8, 200, 5 + RESEED_GAP + 1));
    try testing.expect(table.tick(8) == null);
    for (2..4) |k| try testing.expectEqual(Verdict.folded, table.observe(8, 200, 5 + RESEED_GAP + @as(u32, @intCast(k))));
    try testing.expectEqual(@as(f32, 200), table.tick(8).?.ms);
}

test "group-size price: an unpriced row count prices from its nearest measured sibling, scaled by rows" {
    var table: SizeTable = .{};
    for (0..3) |clock| _ = table.observe(4, 40, @intCast(clock));
    var measured: [SIZE_SLOTS]usize = undefined;
    const n_measured = table.measured(&measured);
    try testing.expectEqual(@as(usize, 1), n_measured);
    try testing.expectEqual(@as(usize, 4), measured[0]);
    // The x8 burst: no cell of its own, so it stands on the 4-row tick at twice the rows.
    try testing.expect(table.tick(8) == null);
    const priced = table.priceFor(8, measured[0..n_measured]).?;
    try testing.expectEqual(@as(f32, 80), priced.ms);
    try testing.expectEqual(@as(f32, 8), priced.tok);
    // Its own tick wins once measured.
    for (3..6) |clock| _ = table.observe(8, 70, @intCast(clock));
    try testing.expectEqual(@as(f32, 70), table.priceFor(8, measured[0..n_measured]).?.ms);
    // A row count narrower than its sibling never prices below the sibling's own tick.
    try testing.expectEqual(@as(f32, 40), table.priceFor(2, measured[0..n_measured]).?.ms);
    // Nothing measured: no price at all, and no probe to run.
    var cold: SizeTable = .{};
    try testing.expect(cold.priceFor(8, &.{}) == null);
    try testing.expect(!cold.needsProbe(8, &.{}));
}

test "group-size probe: a burst row count with no trusted tick of its own is probed" {
    var table: SizeTable = .{};
    var measured: [SIZE_SLOTS]usize = undefined;
    for (1..4) |clock| _ = table.observe(2, 30, @intCast(clock));
    const n_measured = table.measured(&measured);
    try testing.expectEqual(@as(usize, 1), n_measured);
    // Two rows are priced; eight are not and must probe on the two-row prior.
    try testing.expect(!table.needsProbe(2, measured[0..n_measured]));
    try testing.expect(table.needsProbe(8, measured[0..n_measured]));
    try testing.expectEqual(@as(f32, 120), table.priceFor(8, measured[0..n_measured]).?.ms);
    for (4..7) |clock| _ = table.observe(8, 100, @intCast(clock));
    try testing.expect(!table.needsProbe(8, measured[0..n_measured]));
}

test "group-size variance: tick propagates own variance while sibling extrapolation zeros variance" {
    var table: SizeTable = .{};
    _ = table.observe(4, 36.0, 1);
    _ = table.observe(4, 40.0, 2);
    _ = table.observe(4, 44.0, 3);
    const own4 = table.tick(4).?;
    try testing.expect(own4.variance > 0);
    try testing.expectApproxEqAbs(@as(f32, 1.0 / 3.0), own4.mean_weight_sq, 1e-5);

    var measured: [SIZE_SLOTS]usize = undefined;
    const n_measured = table.measured(&measured);
    const sib8 = table.priceFor(8, measured[0..n_measured]).?;
    try testing.expectEqual(@as(f32, 0), sib8.variance);
    try testing.expectEqual(@as(f32, 1), sib8.mean_weight_sq);
    try testing.expectEqual(@as(f32, own4.ms * 2.0), sib8.ms);

    _ = table.observe(8, 55.0, 4);
    _ = table.observe(8, 60.0, 5);
    _ = table.observe(8, 65.0, 6);
    const own8 = table.tick(8).?;
    try testing.expect(own8.variance > 0);
    try testing.expectApproxEqAbs(@as(f32, 1.0 / 3.0), own8.mean_weight_sq, 1e-5);
    try testing.expectEqual(own8.variance, table.priceFor(8, measured[0..n_measured]).?.variance);
    _ = table.observe(8, 60.0, 7);
    try testing.expect(table.tick(8).?.mean_weight_sq < own8.mean_weight_sq);
}
