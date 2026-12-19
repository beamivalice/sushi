//! Host-side chunk planning for joined MLA. Each MS4 dispatch binds at most
//! four caches and writes a disjoint interval of the joined output.
const expectError = @import("../test_expect.zig").expectError;
const testing = @import("std").testing;
pub const TARGET_CONCURRENT_TGS: usize = 64;
pub const max_batch_rows: usize = 4 * 8;
pub const max_joined_rows: usize = 192;

// Index by starting row so callers may supply bindings in any order. Walking
// from zero must visit every slot exactly once, excluding gaps and overlaps.
pub const BatchPlan = struct {
    index: [max_joined_rows]usize = undefined,
    widths: [max_joined_rows]usize = @splat(0),

    pub fn add(self: *BatchPlan, i: usize, first: usize, width: usize, total: usize, pick_rows: ?usize) !void {
        if (pick_rows) |rows| if (rows < width) return error.TensorShape;
        if (total > max_joined_rows or first >= total or width == 0 or width > total - first or self.widths[first] != 0) return error.TensorShape;
        self.index[first] = i;
        self.widths[first] = width;
    }

    pub fn validate(self: *const BatchPlan, count: usize, total: usize) !void {
        var row: usize = 0;
        for (0..count) |_| {
            if (row == total or self.widths[row] == 0) return error.TensorShape;
            row += self.widths[row];
        }
        if (row != total) return error.TensorShape;
    }

    pub fn end(self: *const BatchPlan, first: usize, total: usize) usize {
        var row = first + self.widths[first];
        for (1..4) |_| {
            if (row == total or row + self.widths[row] - first > max_batch_rows) break;
            row += self.widths[row];
        }
        return row;
    }
};

// Four slots share the whole grid. Keep two partitions even at full occupancy
// for nontrivial scans so multi-row verify can still use the split-only MS4 path.
pub fn batchSplits(requested: usize, slots: usize, rows: usize, heads: usize) usize {
    if (slots != 4) return requested;
    const active = @max(@as(usize, 1), rows *| @max(@as(usize, 1), heads / 16));
    const cap = @max(2, (TARGET_CONCURRENT_TGS + active - 1) / active);
    return @min(requested, cap);
}

test "dsv41_mla_joined: ms4 split budget for four slots" {
    try testing.expectEqual(@as(usize, 4), batchSplits(16, 4, 4, 64));
    try testing.expectEqual(@as(usize, 4), batchSplits(8, 4, 5, 64));
    try testing.expectEqual(@as(usize, 8), batchSplits(16, 4, 4, 32));
    try testing.expectEqual(@as(usize, 8), batchSplits(8, 3, 4, 64));
    try testing.expectEqual(@as(usize, 1), batchSplits(1, 4, 4, 64));
    try testing.expectEqual(@as(usize, 2), batchSplits(16, 4, 16, 64));
}

test "dsv41_mla_joined: MS4 verify chunk capacity" {
    try testing.expectEqual(@as(usize, 32), max_batch_rows);
    for ([_]usize{ 32, 64 }) |rows| {
        for ([_]usize{ 16, 32, 64 }) |heads| {
            try testing.expectEqual(@as(usize, 2), batchSplits(16, 4, rows, heads));
            try testing.expectEqual(@as(usize, 1), batchSplits(1, 4, rows, heads));
        }
    }
}

test "dsv41_mla_joined: MS4 plans 4x8, 8x8, 16x4, tails and reversed bindings" {
    for ([_]usize{ 2, 3, 4, 5, 6, 7, 8, 9, 16, 64 }) |count| {
        const width: usize = @min(8, max_joined_rows / count);
        const total = width * count;
        var plan: BatchPlan = .{};
        for (0..count) |i| try plan.add(i, (count - i - 1) * width, width, total, width);
        try plan.validate(count, total);
        var first: usize = 0;
        var chunks: usize = 0;
        while (first < total) {
            try testing.expectEqual(count - first / width - 1, plan.index[first]);
            const end = plan.end(first, total);
            try testing.expectEqual(@min(total, first + 4 * width), end);
            first = end;
            chunks += 1;
        }
        try testing.expectEqual((count + 3) / 4, chunks);
    }
    var mixed: BatchPlan = .{};
    try mixed.add(0, 0, 16, 40, null);
    try mixed.add(1, 16, 16, 40, null);
    try mixed.add(2, 32, 8, 40, null);
    try mixed.validate(3, 40);
    try testing.expectEqual(@as(usize, 32), mixed.end(0, 40));
    try expectError(error.TensorShape, mixed.add(3, 32, 8, 40, null));
    try expectError(error.TensorShape, mixed.add(3, 39, 2, 40, null));
    try mixed.add(3, 31, 1, 40, null);
    try expectError(error.TensorShape, mixed.validate(4, 40));
    try expectError(error.TensorShape, mixed.validate(3, 41));
}

test "mla plan rejects a short pick list before a later chunk reads it" {
    var plan: BatchPlan = .{};
    for (0..4) |i| try plan.add(i, i * 8, 8, 64, null);
    try expectError(error.TensorShape, plan.add(4, 32, 8, 64, 7));
}
