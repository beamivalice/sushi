const std = @import("std");
const mode = @import("dsv41_mode.zig");

test "adaptive trunk columns match physically split STQ projections on Cooler" {
    const mlx = @import("../mlx.zig");
    const exl3 = @import("sushi_exl3");
    try mlx.requireGpu();
    if (!mlx.engine.matrixUnits()) return error.SkipZigTest;
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const s = mlx.engine.stream();
    const host = mlx.engine.enter(s);
    defer host.end();
    var rng = std.Random.DefaultPrng.init(0xa4c0);
    const random = rng.random();
    const it = 16;
    const ot = 32;
    const n = 64;
    const words = try std.testing.allocator.alloc(u16, it * ot * n);
    defer std.testing.allocator.free(words);
    exl3.synth.randomWords(random, words);
    const tr = try mlx.newData(words.ptr, &.{ 1, it, ot, n }, .uint16);
    defer _ = mlx.mlx_array_free(tr);
    var scales: [ot * 16]f16 = undefined;
    for (&scales) |*v| v.* = if (random.boolean()) 0.125 else -0.125;
    const su = try mlx.newData(&scales, &.{ 1, it * 16 }, .float16);
    defer _ = mlx.mlx_array_free(su);
    var values: [64 * it * 16]f16 = undefined;
    for (&values) |*v| v.* = @floatCast(random.float(f32) - 0.5);
    for ([_]usize{ 2, 4 }) |size| {
        const width = ot / size;
        const shard_words = try std.testing.allocator.alloc(u16, it * width * n);
        defer std.testing.allocator.free(shard_words);
        for (0..size) |rank| {
            const lo = rank * width;
            for (0..it) |k| @memcpy(shard_words[k * width * n ..][0 .. width * n], words[(k * ot + lo) * n ..][0 .. width * n]);
            const local = try mlx.newData(shard_words.ptr, &.{ 1, it, @intCast(width), n }, .uint16);
            defer _ = mlx.mlx_array_free(local);
            const sv = try mlx.newData(scales[lo * 16 ..].ptr, &.{ 1, @intCast(width * 16) }, .float16);
            defer _ = mlx.mlx_array_free(sv);
            const reference: exl3.Proj = .{ .trellis = local, .suh = su, .svh = sv };
            const resident: exl3.Proj = .{ .trellis = tr, .suh = su, .svh = sv, .columns = .{ .it = it, .ot = @intCast(width), .ot_lo = @intCast(lo) } };
            for ([_]c_int{ 1, 6, 64 }) |rows| {
                const x = try mlx.newData(&values, &.{ rows, it * 16 }, .float16);
                defer _ = mlx.mlx_array_free(x);
                const expected = try exl3.linear.linear(s, x, reference, .mul1);
                defer _ = mlx.mlx_array_free(expected);
                const got = try exl3.linear.linear(s, x, resident, .mul1);
                defer _ = mlx.mlx_array_free(got);
                try mlx.check(mlx.mlx_array_eval(expected));
                try mlx.check(mlx.mlx_array_eval(got));
                try std.testing.expectEqualSlices(c_int, mlx.getShape(expected), mlx.getShape(got));
                const count = mlx.mlx_array_size(got);
                const a: [*]const u16 = @ptrCast(mlx.mlx_array_data_float16(expected) orelse return error.Unreadable);
                const b: [*]const u16 = @ptrCast(mlx.mlx_array_data_float16(got) orelse return error.Unreadable);
                try std.testing.expectEqualSlices(u16, a[0..count], b[0..count]);
            }
        }
    }
}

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
