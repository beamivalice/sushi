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

pub const ShapeCell = struct {
    shape: GroupShape = .{},
    cell: Cell = .{},
    variance: f32 = 0,
    // A restored estimate starts conservatively as one observation.
    mean_weight_sq: f32 = 1,
    emitted: [MAX_GROUP_ROWS]u32 = @splat(0),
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
        if (entry.cell.n == 0 or !GroupShape.same(&entry.shape, &key)) entry.* = .{ .shape = key };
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
        var order: [MAX_GROUP_ROWS]usize = undefined;
        for (0..input.n) |i| order[i] = i;
        std.sort.insertion(usize, order[0..input.n], input, struct {
            fn less(shape: GroupShape, a: usize, b: usize) bool {
                return shape.rows[a] < shape.rows[b];
            }
        }.less);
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
