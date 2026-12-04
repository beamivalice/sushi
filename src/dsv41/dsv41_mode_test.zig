const std = @import("std");
const mode = @import("dsv41_mode.zig");

test "adaptive TP geometry partitions all weights at static shard boundaries" {
    const t = std.testing;
    const shard_ends = [_]u32{ 640, 1280, 1792, 2304 };
    const vocab_ends = [_]u32{ 32384, 64768, 97024, 129280 };
    for (0..4) |i| {
        const shard = try mode.geometry(.{ .size = 4, .rank = @intCast(i) }, 64, 8, 2304, 129280);
        try t.expectEqual(@as(u32, 16), shard.heads);
        try t.expectEqual(@as(u32, @intCast(i * 2)), shard.groups.lo);
        try t.expectEqual(@as(u32, @intCast(i * 2 + 2)), shard.groups.hi);
        try t.expectEqual(if (i == 0) 0 else shard_ends[i - 1], shard.inter.lo);
        try t.expectEqual(shard_ends[i], shard.inter.hi);
        try t.expectEqual(if (i == 0) 0 else vocab_ends[i - 1], shard.vocab.lo);
        try t.expectEqual(vocab_ends[i], shard.vocab.hi);
    }
    const full = try mode.geometry(.{ .rank = 0, .size = 1 }, 64, 8, 2304, 129280);
    try t.expectEqual(@as(u32, 2304), full.inter.hi);
    try t.expectEqual(@as(u32, 129280), full.vocab.hi);
    try t.expectError(error.SushiTpGeometry, mode.geometry(.{ .size = 3, .rank = 0 }, 64, 8, 2304, 129280));
    try t.expectError(error.SushiTpGeometry, mode.geometry(.{ .size = 2, .rank = 2 }, 64, 8, 2304, 129280));
}
