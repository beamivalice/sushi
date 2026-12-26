//! SSD prefix cache restore, lookup, and salvage tests.

const std = @import("std");
const testing = std.testing;
const mlx = @import("tensor.zig");
const kv_quant = @import("kv_quant.zig");
const trunk = @import("trunk.zig");
const write_stats = @import("disk_write_stats.zig");
const cache_stats = @import("cache_stats.zig");
const kv_disk_fs = @import("kv_disk_fs.zig");
const disk = @import("kv_disk_cache.zig");
const util = @import("kv_disk_helpers_test.zig");
const expectError = @import("test_expect.zig").expectError;

const KVCache = trunk.KVCache;
const SSMCacheEntry = trunk.SSMCacheEntry;
const DiskTier = disk.DiskTier;
const IndexEntry = disk.IndexEntry;
const PersistOutcome = disk.PersistOutcome;
const POINT_GRID = disk.POINT_GRID;
const SSM_DISK_MAX_PER_ENTRY = disk.SSM_DISK_MAX_PER_ENTRY;

const fillCache = util.fillCache;
const cacheValueAt = util.cacheValueAt;
const cacheBufValueAt = util.cacheBufValueAt;
const tmpRoot = util.tmpRoot;
const buildHybridEntries = util.buildHybridEntries;
const freeHybridEntries = util.freeHybridEntries;

test "DiskTier: a base folder that links to a folder on another volume opens the tier" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const root = try tmpRoot(&tmp, io, &buf);
    try tmp.dir.createDirPath(io, "volume/kv-cache");
    try tmp.dir.symLink(io, "volume/kv-cache", "kv-cache", .{ .is_directory = true });
    var p: [600]u8 = undefined;
    var tier = try DiskTier.init(testing.allocator, io, try std.fmt.bufPrint(&p, "{s}/kv-cache", .{root}), "fp-linked", 0, 128);
    defer tier.deinit();
    var ns = try tmp.dir.openDir(io, "volume/kv-cache/fp-linked", .{});
    ns.close(io);
}

test "DiskTier: failed checkpoint manifest keeps index ownership" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);
    var tier = try DiskTier.init(testing.allocator, io, base, "fp-owned", 0, 128);
    defer tier.deinit();
    tier.fs.vfs.fail_write_substr = "meta.json";
    defer tier.fs.vfs.fail_write_substr = null;
    const tokens = try testing.allocator.alloc(u32, 600);
    @memset(tokens, 7);
    const positions = try testing.allocator.dupe(u32, &.{512});
    const sizes = try testing.allocator.dupe(u64, &.{64});
    try tier.entries.append(testing.allocator, .{
        .id = 1,
        .tokens = tokens,
        .kv_len = 600,
        .has_tools = false,
        .quant = kv_quant.KVQuantConfig.dense,
        .bytes = 2464,
        .chunk_bytes = try testing.allocator.alloc(u64, 0),
        .ssm_positions = positions,
        .ssm_bytes = sizes,
        .last_used = 1,
    });
    tier.total_bytes = 2464;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var accounting = testing.FailingAllocator.init(arena.allocator(), .{});
    tier.allocator = accounting.allocator();
    defer tier.allocator = testing.allocator;

    if (tier.appendSsmOnly(0, null,  null, &.{}, .{ .ctx = null })) |_| {
        return error.TestExpectedError;
    } else |_| {}

    try testing.expectEqual(@as(usize, 0), accounting.allocated_bytes - accounting.freed_bytes);
    try testing.expect(tier.entries.items[0].ssm_positions.ptr == positions.ptr);
    try testing.expect(tier.entries.items[0].ssm_bytes.ptr == sizes.ptr);
    try testing.expectEqual(@as(u64, 2464), tier.total_bytes);
}

test "DiskTier: chunked commit + restore round-trips exact KV, step, offsets" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-test", 0, 128);

    // 600 tokens => 5 chunks at 128 (last partial: 88).
    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    try fillCache(&cache, s, 3, 600, 8, 0.0, .float32);
    try testing.expectEqual(@as(usize, 600), cache.step);

    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);
    _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, null, s);
    try testing.expectEqual(@as(usize, 1), tier.entryCount());

    // Restore into a fresh cache (fresh tier too — proves the restart path).
    tier.deinit();
    var tier2 = try DiskTier.init(testing.allocator, io, base, "fp-test", 0, 128);
    defer tier2.deinit();
    try testing.expectEqual(@as(usize, 1), tier2.entryCount());

    const m = tier2.bestMatch(&tokens, false, kv_quant.KVQuantConfig.dense, .{}).?;
    try testing.expectEqual(@as(u32, 600), m.usable);

    var cache2 = try KVCache.init(testing.allocator, 3);
    defer cache2.deinit();
    const restored = try tier2.restoreInto(&cache2, m.idx, s);
    try testing.expectEqual(@as(u32, 600), restored);
    try testing.expectEqual(@as(usize, 600), cache2.step);
    for (cache2.entries) |*e| {
        try testing.expect(e.initialized);
        try testing.expectEqual(@as(usize, 600), e.offset);
    }

    // Spot-check exact values across chunk boundaries and layers.
    const probes = [_][2]u32{ .{ 0, 0 }, .{ 127, 7 }, .{ 128, 0 }, .{ 300, 3 }, .{ 511, 7 }, .{ 512, 0 }, .{ 599, 7 } };
    for (probes) |p| {
        var li: u32 = 0;
        while (li < 3) : (li += 1) {
            const want = try cacheValueAt(&cache, li, p[0], p[1], s);
            const got = try cacheValueAt(&cache2, li, p[0], p[1], s);
            try testing.expectEqual(want, got);
            // V was written as -K: restored values must mirror that, so a
            // restore-side K/V swap or shared-buffer mixup fails here.
            const got_v = try cacheBufValueAt(&cache2, li, p[0], p[1], s, true);
            try testing.expectEqual(-want, got_v);
        }
    }

    // C1: toggling has_tools still hits; mismatched quant config never matches.
    const tools_m = tier2.bestMatch(&tokens, true, kv_quant.KVQuantConfig.dense, .{});
    try testing.expect(tools_m != null and tools_m.?.usable == tokens.len);
    try testing.expect(tier2.bestMatch(&tokens, false, kv_quant.KVQuantConfig.affine(4), .{}) == null);
}

test "DiskTier: extend commit appends only new chunks (full chunks untouched)" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-ext", 0, 128);
    defer tier.deinit();

    var cache = try KVCache.init(testing.allocator, 1);
    defer cache.deinit();
    try fillCache(&cache, s, 1, 600, 8, 0.0, .float32);
    var tokens: [900]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);
    _ = try tier.appendCommit(cache.entries, cache.step, cache.config, tokens[0..600], false, null, s);

    // Tamper-mark chunk 0 (a FULL chunk): record its mtime, then extend the
    // entry and assert chunk 0 was not rewritten while chunk 4 (the old
    // partial) was, and new chunks appeared.
    const c0_path = try std.fmt.allocPrint(testing.allocator, "{s}/fp-ext/e1/c000000.safetensors", .{base});
    defer testing.allocator.free(c0_path);
    const c4_path = try std.fmt.allocPrint(testing.allocator, "{s}/fp-ext/e1/c000004.safetensors", .{base});
    defer testing.allocator.free(c4_path);
    const c6_path = try std.fmt.allocPrint(testing.allocator, "{s}/fp-ext/e1/c000006.safetensors", .{base});
    defer testing.allocator.free(c6_path);
    const c0_before = kv_disk_fs.testStat(io, c0_path).?.mtime_ns;
    const c4_before = kv_disk_fs.testStat(io, c4_path).?.mtime_ns;
    try testing.expect(kv_disk_fs.testSize(io, c6_path) == null);

    // Ensure the extend write lands at a measurably later mtime.
    std.Io.sleep(io, .fromMilliseconds(20), .real) catch {};

    // Same prefix, 300 more tokens.
    try fillCache(&cache, s, 1, 300, 8, 4800.0, .float32);
    try testing.expectEqual(@as(usize, 900), cache.step);
    _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, null, s);
    try testing.expectEqual(@as(usize, 1), tier.entryCount());
    try testing.expectEqual(@as(u32, 900), tier.entries.items[0].kv_len);

    try testing.expectEqual(c0_before, kv_disk_fs.testStat(io, c0_path).?.mtime_ns); // untouched
    try testing.expect(kv_disk_fs.testStat(io, c4_path).?.mtime_ns != c4_before); // partial rewritten
    try testing.expect(kv_disk_fs.testSize(io, c6_path) != null); // new tail chunk

    // Restore the extended entry and check a value in the extension range.
    var cache2 = try KVCache.init(testing.allocator, 1);
    defer cache2.deinit();
    const restored = try tier.restoreInto(&cache2, 0, s);
    try testing.expectEqual(@as(u32, 900), restored);
    const want = try cacheValueAt(&cache, 0, 750, 5, s);
    const got = try cacheValueAt(&cache2, 0, 750, 5, s);
    try testing.expectEqual(want, got);
}

test "DiskTier: identical re-commit is a no-op; shorter prefix is superseded" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-noop", 0, 128);
    defer tier.deinit();

    var cache = try KVCache.init(testing.allocator, 1);
    defer cache.deinit();
    try fillCache(&cache, s, 1, 600, 8, 0.0, .float32);
    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);
    _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, null, s);
    const c0_path = try std.fmt.allocPrint(testing.allocator, "{s}/fp-noop/e1/c000000.safetensors", .{base});
    defer testing.allocator.free(c0_path);
    const before = kv_disk_fs.testStat(io, c0_path).?.mtime_ns;

    std.Io.sleep(io, .fromMilliseconds(20), .real) catch {};

    // Identical commit — nothing rewritten, no second entry.
    _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, null, s);
    try testing.expectEqual(@as(usize, 1), tier.entryCount());
    try testing.expectEqual(before, kv_disk_fs.testStat(io, c0_path).?.mtime_ns);

    // A shorter-prefix commit of the same conversation is covered by the
    // existing entry — also a no-op.
    var short_cache = try KVCache.init(testing.allocator, 1);
    defer short_cache.deinit();
    try fillCache(&short_cache, s, 1, 512, 8, 0.0, .float32);
    _ = try tier.appendCommit(short_cache.entries, short_cache.step, short_cache.config, tokens[0..512], false, null, s);
    try testing.expectEqual(@as(usize, 1), tier.entryCount());
}

test "DiskTier: byte budget evicts LRU entries, keeps newest" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-gc", 0, 128);
    defer tier.deinit();

    var cache = try KVCache.init(testing.allocator, 1);
    defer cache.deinit();
    try fillCache(&cache, s, 1, 520, 8, 0.0, .float32);

    var tokens_a: [520]u32 = undefined;
    for (&tokens_a, 0..) |*t, i| t.* = @intCast(i + 7);
    var tokens_b: [520]u32 = undefined;
    for (&tokens_b, 0..) |*t, i| t.* = @intCast(i + 900_000);

    // Another conversation's rows: the layer stores equal rows once, and the budget is in bytes on the volume.
    var cache_b = try KVCache.init(testing.allocator, 1);
    defer cache_b.deinit();
    try fillCache(&cache_b, s, 1, 520, 8, 5000.0, .float32);
    _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens_a, false, null, s);
    // A budget that holds one entry but not two: the newest evicts the previous one.
    tier.max_bytes = tier.budgetBytes() + tier.budgetBytes() / 2;
    const evicted_before = cache_stats.shared().process.snapshot();
    _ = try tier.appendCommit(cache_b.entries, cache_b.step, cache_b.config, &tokens_b, false, null, s);
    try testing.expectEqual(@as(usize, 1), tier.entryCount());
    const evicted_after = cache_stats.shared().process.snapshot();
    try testing.expectEqual(evicted_before.evictions[1] + 1, evicted_after.evictions[1]);
    try testing.expect(evicted_after.evicted_bytes[1] > evicted_before.evicted_bytes[1]);
    try testing.expect(std.mem.eql(u32, tier.entries.items[0].tokens, &tokens_b));

    // The evicted directory is gone from disk.
    const e1_meta = try std.fmt.allocPrint(testing.allocator, "{s}/fp-gc/e1/meta.json", .{base});
    defer testing.allocator.free(e1_meta);
    try testing.expect(kv_disk_fs.testStat(io, e1_meta) == null);
}

test "DiskTier: scan drops crash leftovers (no meta.json)" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    {
        var tier = try DiskTier.init(testing.allocator, io, base, "fp-crash", 0, 128);
        defer tier.deinit();
        var cache = try KVCache.init(testing.allocator, 1);
        defer cache.deinit();
        try fillCache(&cache, s, 1, 600, 8, 0.0, .float32);
        var tokens: [600]u32 = undefined;
        for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);
        _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, null, s);
        // Simulate a crash mid-write of a SECOND entry: chunks, no meta.
        try kv_disk_fs.testMkdirAt(io, base, "fp-crash/e9");
        try kv_disk_fs.testWriteAt(io, base, "fp-crash/e9/c000000.safetensors", "junk");
    }

    var tier2 = try DiskTier.init(testing.allocator, io, base, "fp-crash", 0, 128);
    defer tier2.deinit();
    try testing.expectEqual(@as(usize, 1), tier2.entryCount());
    // The leftover dir was removed.
    const leftover = try std.fmt.allocPrint(testing.allocator, "{s}/fp-crash/e9/c000000.safetensors", .{base});
    defer testing.allocator.free(leftover);
    try testing.expect(kv_disk_fs.testStat(io, leftover) == null);
    // next_id moved past the dropped id (no reuse of a dirty dir name).
    try testing.expect(tier2.next_id >= 10);
}

test "DiskTier: two live tiers on one root restore only their own entries" {
    // Two processes on one pack resolve the same root, and each numbers its entries from 1.
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier_a = try DiskTier.init(testing.allocator, io, base, "fp-two", 0, 128);
    defer tier_a.deinit();
    var cache_a = try KVCache.init(testing.allocator, 1);
    defer cache_a.deinit();
    try fillCache(&cache_a, s, 1, 600, 8, 0.0, .float32);
    var tokens_a: [600]u32 = undefined;
    for (&tokens_a, 0..) |*t, i| t.* = @intCast(i + 7);
    var cache_b = try KVCache.init(testing.allocator, 1);
    defer cache_b.deinit();
    try fillCache(&cache_b, s, 1, 700, 8, 50_000.0, .float32);
    var tokens_b: [700]u32 = undefined;
    for (&tokens_b, 0..) |*t, i| t.* = @intCast(i + 900_000);
    {
        var tier_b = try DiskTier.init(testing.allocator, io, base, "fp-two", 0, 128);
        defer tier_b.deinit();
        _ = try tier_a.appendCommit(cache_a.entries, cache_a.step, cache_a.config, &tokens_a, false, null, s);
        _ = try tier_b.appendCommit(cache_b.entries, cache_b.step, cache_b.config, &tokens_b, false, null, s);
        const tiers = [_]*DiskTier{ &tier_a, &tier_b };
        const srcs = [_]*KVCache{ &cache_a, &cache_b };
        const prompts = [_][]const u32{ &tokens_a, &tokens_b };
        for (tiers, srcs, prompts) |tier, src, prompt| {
            const m = tier.bestMatch(prompt, false, kv_quant.KVQuantConfig.dense, .{}) orelse return error.TestExpectedMatch;
            var out = try KVCache.init(testing.allocator, 1);
            defer out.deinit();
            _ = try tier.restoreInto(&out, m.idx, s);
            try testing.expectEqual(try cacheValueAt(src, 0, 300, 3, s), try cacheValueAt(&out, 0, 300, 3, s));
        }
    }
    // The second tier's files leave with it.
    const names = try kv_disk_fs.testList(io, tier_a.root);
    defer kv_disk_fs.Fs.freeEntries(testing.allocator, names);
    for (names) |dent| {
        if (dent.is_dir and !std.mem.eql(u8, dent.name, "v")) try testing.expectEqualStrings("e1", dent.name);
    }
}

test "DiskTier: a token record that differs from the index poisons the entry and restores nothing" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-ident", 0, 128);
    defer tier.deinit();
    var cache = try KVCache.init(testing.allocator, 1);
    defer cache.deinit();
    try fillCache(&cache, s, 1, 600, 8, 0.0, .float32);
    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);
    _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, null, s);
    // Another writer's record of the same length, under the index this tier read.
    var other: [600 * 4]u8 = undefined;
    for (0..600) |i| std.mem.writeInt(u32, other[i * 4 ..][0..4], @intCast(i + 900_000), .little);
    try kv_disk_fs.testWriteAt(io, base, "fp-ident/e1/tokens.bin", &other);

    var out = try KVCache.init(testing.allocator, 1);
    defer out.deinit();
    try expectError(error.DiskCacheTokenMismatch, tier.restoreInto(&out, 0, s));
    try testing.expect(tier.entries.items[0].poisoned);
    try testing.expect(tier.bestMatch(&tokens, false, kv_quant.KVQuantConfig.dense, .{}) == null);
}

test "DiskTier: a restore that finds a chunk file missing or short drops the entry so the prompt stores again" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    for ([_]bool{ true, false }) |delete| {
        var tmp = std.testing.tmpDir(.{ .iterate = true });
        defer tmp.cleanup();
        var buf: [512]u8 = undefined;
        const base = try tmpRoot(&tmp, io, &buf);

        var tier = try DiskTier.init(testing.allocator, io, base, "fp-gone", 0, 128);
        defer tier.deinit();
        var cache = try KVCache.init(testing.allocator, 1);
        defer cache.deinit();
        try fillCache(&cache, s, 1, 600, 8, 0.0, .float32);
        var tokens: [600]u32 = undefined;
        for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);
        _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, null, s);
        if (delete) {
            kv_disk_fs.testDeleteAt(io, base, "fp-gone/e1/c000001.safetensors");
        } else {
            try kv_disk_fs.testWriteAt(io, base, "fp-gone/e1/c000001.safetensors", "short");
        }

        var out = try KVCache.init(testing.allocator, 1);
        defer out.deinit();
        try testing.expect(std.meta.isError(tier.restoreInto(&out, 0, s)));
        try testing.expect(tier.bestMatch(&tokens, false, kv_quant.KVQuantConfig.dense, .{}) == null);

        _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, null, s);
        var again = try KVCache.init(testing.allocator, 1);
        defer again.deinit();
        const m = tier.bestMatch(&tokens, false, kv_quant.KVQuantConfig.dense, .{}) orelse return error.TestExpectedMatch;
        _ = try tier.restoreInto(&again, m.idx, s);
    }
}

test "DiskTier: a second tier in the same process sweeps around a live tier's root" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var first = try DiskTier.init(testing.allocator, io, base, "fp-first", 0, 128);
    defer first.deinit();
    var cache = try KVCache.init(testing.allocator, 1);
    defer cache.deinit();
    try fillCache(&cache, s, 1, 600, 8, 0.0, .float32);
    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);
    _ = try first.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, null, s);

    var second = try DiskTier.init(testing.allocator, io, base, "fp-second", 0, 128);
    defer second.deinit();
    second.ssd_first = true;
    // No room after the reserve: the probe keeps the zero budget, so every sibling byte is over it.
    second.armTestSpace(0, 2048 * 1024 * 1024 * 1024);
    second.max_bytes = 0;
    second.sweepSiblings();
    try testing.expect(kv_disk_fs.testStatAt(io, base, "fp-first/e1/meta.json") != null);
}

test "DiskTier: a new entry never adopts an existing entry directory" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-claim", 0, 128);
    defer tier.deinit();
    try kv_disk_fs.testMkdirAt(io, base, "fp-claim/e1");
    try kv_disk_fs.testWriteAt(io, base, "fp-claim/e1/c000000.safetensors", "not ours");
    var cache = try KVCache.init(testing.allocator, 1);
    defer cache.deinit();
    try fillCache(&cache, s, 1, 600, 8, 0.0, .float32);
    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);
    _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, null, s);

    try testing.expect(tier.entries.items[0].id != 1);
    const kept = (kv_disk_fs.testReadAt(io, base, "fp-claim/e1/c000000.safetensors", 64) orelse return error.TestUnexpectedResult);
    defer testing.allocator.free(kept);
    try testing.expectEqualStrings("not ours", kept);
}

test "DiskTier: affine-quant cache round-trips all six buffers, each width only into its own width" {
    for ([_]u8{ 4, 6, 8 }) |bits| try affineDiskRoundTrip(bits);
}

fn affineDiskRoundTrip(bits: u8) !void {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-q", 0, 128);
    defer tier.deinit();

    const qcfg = kv_quant.KVQuantConfig.affine(bits);
    var cache = try KVCache.initWithConfig(testing.allocator, 2, qcfg);
    defer cache.deinit();
    // head_dim must be a multiple of group_size (64) for affine quant.
    try fillCache(&cache, s, 2, 520, 64, 0.0, .bfloat16);
    try testing.expectEqual(@as(usize, 520), cache.step);

    var tokens: [520]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);
    _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, null, s);

    // The restart path reads the manifest back: it must still name this width.
    tier.deinit();
    tier = try DiskTier.init(testing.allocator, io, base, "fp-q", 0, 128);
    try testing.expectEqual(@as(usize, 1), tier.entryCount());
    for ([_]u8{ 4, 6, 8 }) |other| {
        if (other != bits) try testing.expect(tier.bestMatch(&tokens, false, kv_quant.KVQuantConfig.affine(other), .{}) == null);
    }
    try testing.expect(tier.bestMatch(&tokens, false, kv_quant.KVQuantConfig.dense, .{}) == null);

    var cache2 = try KVCache.initWithConfig(testing.allocator, 2, qcfg);
    defer cache2.deinit();
    const m = tier.bestMatch(&tokens, false, qcfg, .{}).?;
    try testing.expectEqual(@as(u32, 520), m.usable);
    const restored = try tier.restoreInto(&cache2, m.idx, s);
    try testing.expectEqual(@as(u32, 520), restored);

    // Dense read-back through the cache's own dequant path must agree.
    // Truncate BOTH caches to the same length first — restore leaves views
    // empty (the KVCache.restore contract) and truncate to len < offset
    // rebuilds them on both sides identically.
    try cache.truncate(519, s);
    try cache2.truncate(519, s);
    var v1 = try cache.denseView(0, s);
    defer v1.deinit();
    var v2 = try cache2.denseView(0, s);
    defer v2.deinit();
    const probes = [_][2]u32{ .{ 0, 0 }, .{ 127, 63 }, .{ 128, 0 }, .{ 300, 5 }, .{ 511, 1 }, .{ 518, 63 } };
    for (probes) |p| {
        var d1 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(d1);
        var d2 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(d2);
        const st = [_]c_int{ 0, 0, @intCast(p[0]), @intCast(p[1]) };
        const sp = [_]c_int{ 1, 1, @intCast(p[0] + 1), @intCast(p[1] + 1) };
        const sd = [_]c_int{ 1, 1, 1, 1 };
        try mlx.check(mlx.mlx_slice(&d1, v1.kArr(), &st, 4, &sp, 4, &sd, 4, s));
        try mlx.check(mlx.mlx_slice(&d2, v2.kArr(), &st, 4, &sp, 4, &sd, 4, s));
        var f1 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(f1);
        var f2 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(f2);
        try mlx.check(mlx.mlx_astype(&f1, d1, .float32, s));
        try mlx.check(mlx.mlx_astype(&f2, d2, .float32, s));
        _ = mlx.mlx_array_eval(f1);
        _ = mlx.mlx_array_eval(f2);
        try testing.expectEqual(mlx.mlx_array_data_float32(f1).?[0], mlx.mlx_array_data_float32(f2).?[0]);
    }
}

test "DiskTier: truncated chunk file salvages the valid prefix at scan (kill -9 shape)" {
    // A kill -9 mid-flush leaves a chunk file truncated while meta.json (the
    // commit point, written last) still describes the PREVIOUS valid state —
    // whose recorded size for that chunk no longer matches the file. Live
    // capture: MLX "invalid data offsets exceeding the size of the file" on
    // restore. The scan must clamp the entry to the last contiguous chunk
    // whose size matches meta, salvaging the prefix instead of poisoning a
    // restore (or dropping everything).
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    {
        var tier = try DiskTier.init(testing.allocator, io, base, "fp-trunc", 0, 128);
        defer tier.deinit();
        var cache = try KVCache.init(testing.allocator, 1);
        defer cache.deinit();
        try fillCache(&cache, s, 1, 700, 8, 0.0, .float32);
        var tokens: [700]u32 = undefined;
        for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);
        _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, null, s);
    }

    // Truncate chunk 4 (positions [512, 640)) — chunks 0-3 stay valid.
    try kv_disk_fs.testWriteAt(io, base, "fp-trunc/e1/c000004.safetensors", "trunc");

    var tier2 = try DiskTier.init(testing.allocator, io, base, "fp-trunc", 0, 128);
    defer tier2.deinit();
    try testing.expectEqual(@as(usize, 1), tier2.entryCount());
    // kv_len clamped to the last valid chunk boundary: 4 * 128 = 512.
    try testing.expectEqual(@as(u32, 512), tier2.entries.items[0].kv_len);

    // The salvaged prefix restores cleanly.
    var cache2 = try KVCache.init(testing.allocator, 1);
    defer cache2.deinit();
    const restored = try tier2.restoreInto(&cache2, 0, s);
    try testing.expectEqual(@as(u32, 512), restored);
    try testing.expectEqual(@as(usize, 512), cache2.step);
}

test "DiskTier: flush byte cap persists incrementally across commits" {
    // A 4 GB first-commit write used to stall the NEXT request ~2.5 s (the
    // flush runs on the inference thread). appendCommit caps the bytes
    // written per call at max_flush_bytes, persists a chunk-aligned prefix,
    // and reports incomplete so the caller re-flushes on later turns.
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-cap", 0, 128);
    defer tier.deinit();
    tier.max_flush_bytes = 1; // every chunk write exceeds the cap -> 1 chunk/flush

    var cache = try KVCache.init(testing.allocator, 1);
    defer cache.deinit();
    try fillCache(&cache, s, 1, 600, 8, 0.0, .float32);
    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);

    // First flush: 1 chunk (128 tokens), incomplete.
    const c1 = try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, null, s);
    try testing.expectEqual(PersistOutcome.partial, c1);
    try testing.expectEqual(@as(u32, 128), tier.entries.items[0].kv_len);
    // Second flush continues from where it left off.
    const c2 = try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, null, s);
    try testing.expectEqual(PersistOutcome.partial, c2);
    try testing.expectEqual(@as(u32, 256), tier.entries.items[0].kv_len);
    // Keep flushing until complete; entry must land at the full 600.
    var guard: u32 = 0;
    while (guard < 10) : (guard += 1) {
        if (try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, null, s) == .persisted) break;
    }
    try testing.expectEqual(@as(u32, 600), tier.entries.items[0].kv_len);

    // Restored content from an incrementally-persisted entry is exact.
    var cache2 = try KVCache.init(testing.allocator, 1);
    defer cache2.deinit();
    const restored = try tier.restoreInto(&cache2, 0, s);
    try testing.expectEqual(@as(u32, 600), restored);
    const want = try cacheValueAt(&cache, 0, 599, 7, s);
    const got = try cacheValueAt(&cache2, 0, 599, 7, s);
    try testing.expectEqual(want, got);
}

test "DiskTier: cache ahead of the token record persists the clamped prefix (EOS-stop shape)" {
    // On an EOS stop the generator has forwarded the terminator tokens into
    // the cache but they're not part of the committed token record — live
    // capture: step=2054 vs tokens=2052. The RAM tier tolerates this
    // (truncate hides the tail); the disk tier must persist min(step,
    // tokens.len) positions instead of silently skipping the whole commit.
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-eos", 0, 128);
    defer tier.deinit();

    var cache = try KVCache.init(testing.allocator, 1);
    defer cache.deinit();
    try fillCache(&cache, s, 1, 604, 8, 0.0, .float32); // 2 positions past the record
    var tokens: [602]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);
    _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, null, s);
    try testing.expectEqual(@as(usize, 1), tier.entryCount());
    try testing.expectEqual(@as(u32, 602), tier.entries.items[0].kv_len);

    var cache2 = try KVCache.init(testing.allocator, 1);
    defer cache2.deinit();
    const restored = try tier.restoreInto(&cache2, 0, s);
    try testing.expectEqual(@as(u32, 602), restored);
    const want = try cacheValueAt(&cache, 0, 601, 3, s);
    const got = try cacheValueAt(&cache2, 0, 601, 3, s);
    try testing.expectEqual(want, got);
}

// ── Phase 3: hybrid SSM checkpoint persistence ──

test "DiskTier: SSM retention thins the interior, keeping both ends" {
    // Every turn adds an end-of-prompt checkpoint; unbounded, one entry grows
    // without limit. Retention keeps at most SSM_DISK_MAX_PER_ENTRY, thinning
    // the interior (#330): front-thinning end-anchored the survivors.
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-retain", 0, 128);
    defer tier.deinit();
    // The span-preserving policy is the long-context archs'; the tier's default is drop-oldest (below).
    tier.cp_thin = .min_span_recency;
    tier.ssm_max_per_entry = SSM_DISK_MAX_PER_ENTRY;

    // KV covering 0..(N*100) so every checkpoint position is ≤ kv_len.
    const N = SSM_DISK_MAX_PER_ENTRY + 1; // 9 positions, one over the cap
    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    try fillCache(&cache, s, 3, N * 100 + 50, 8, 0.0, .float32);
    var tokens: [SSM_DISK_MAX_PER_ENTRY * 100 + 150]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);

    var srcs: [N][3]SSMCacheEntry = undefined;
    for (&srcs, 0..) |*src, i| src.* = buildHybridEntries(s, @floatFromInt((i + 1) * 1000), @floatFromInt((i + 1) * 2000));
    defer for (&srcs) |*src| freeHybridEntries(src);
    var cps: [N]trunk.SSMCheckpoint = undefined;
    for (&cps, 0..) |*cp, i| cp.* = try trunk.captureSsmCheckpoint(testing.allocator, &srcs[i], (i + 1) * 100, s);
    defer for (&cps) |*cp| cp.deinit(testing.allocator);

    _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, &cps, s);

    const e = &tier.entries.items[0];
    try testing.expectEqual(@as(usize, SSM_DISK_MAX_PER_ENTRY), e.ssm_positions.len);
    try testing.expectEqual(@as(u32, 100), e.ssm_positions[0]);
    try testing.expectEqual(@as(u32, @intCast(N * 100)), e.ssm_positions[e.ssm_positions.len - 1]);
    try testing.expect(std.mem.indexOfScalar(u32, e.ssm_positions, 200) == null);
    // The dropped position's file is gone.
    const dropped = try std.fmt.allocPrint(testing.allocator, "{s}/fp-retain/e1/s0000200.safetensors", .{base});
    defer testing.allocator.free(dropped);
    try testing.expect(kv_disk_fs.testStat(io, dropped) == null);
    const kept = try std.fmt.allocPrint(testing.allocator, "{s}/fp-retain/e1/s0000100.safetensors", .{base});
    defer testing.allocator.free(kept);
    try testing.expect(kv_disk_fs.testStat(io, kept) != null);
}

test "DiskTier: a 130-point entry commits whole, with no count thinning" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-130", 0, 128);
    defer tier.deinit();
    tier.cp_thin = .min_span_recency;
    tier.ssm_max_per_entry = SSM_DISK_MAX_PER_ENTRY;
    const N = 130;
    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    try fillCache(&cache, s, 3, N * 100 + 50, 8, 0.0, .float32);
    var tokens: [N * 100 + 50]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);
    var src = buildHybridEntries(s, 1000, 2000);
    defer freeHybridEntries(&src);
    var cps: [N]trunk.SSMCheckpoint = undefined;
    for (&cps, 0..) |*cp, i| cp.* = try trunk.captureSsmCheckpoint(testing.allocator, &src, (i + 1) * 100, s);
    defer for (&cps) |*cp| cp.deinit(testing.allocator);

    _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, &cps, s);
    try testing.expectEqual(@as(usize, N), tier.entries.items[0].ssm_positions.len);
}

test "DiskTier: one conversation over the byte budget drops its oldest restore points, keeping the newest grid point and the prompt end" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-sole", 0, 128);
    defer tier.deinit();
    tier.cp_thin = .min_span_recency;
    tier.ssm_max_per_entry = SSM_DISK_MAX_PER_ENTRY;
    const len = 3 * POINT_GRID + 74;
    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    try fillCache(&cache, s, 3, len, 8, 0.0, .float32);
    var tokens: [len]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);
    var src = buildHybridEntries(s, 1000, 2000);
    defer freeHybridEntries(&src);
    const positions = [_]usize{ 1000, 2000, 3000, POINT_GRID, 2 * POINT_GRID, 3 * POINT_GRID, 3 * POINT_GRID + 24 };
    var cps: [positions.len]trunk.SSMCheckpoint = undefined;
    for (&cps, positions) |*cp, p| cp.* = try trunk.captureSsmCheckpoint(testing.allocator, &src, p, s);
    defer for (&cps) |*cp| cp.deinit(testing.allocator);

    // Room for the rows and three of the seven points.
    const point = tier.pointFileBytes(&cps[0]);
    tier.max_bytes = tier.entryBytesAt(cache.entries, len, null, &.{}, 0) + 3 * point + point / 2;
    _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, &cps, s);

    const e = &tier.entries.items[0];
    try testing.expectEqual(@as(u32, len), e.kv_len);
    try testing.expectEqualSlices(u32, &.{ 2 * POINT_GRID, 3 * POINT_GRID, 3 * POINT_GRID + 24 }, e.ssm_positions);
    try testing.expect(tier.total_bytes <= tier.max_bytes);
    const gone = try std.fmt.allocPrint(testing.allocator, "{s}/fp-sole/e1/s0000001000.safetensors", .{base});
    defer testing.allocator.free(gone);
    try testing.expect(kv_disk_fs.testStat(io, gone) == null);

    // Rows alone over the budget fall back to the old cut: the highest point whose record fits.
    var tight = try DiskTier.init(testing.allocator, io, base, "fp-rows", 0, 128);
    defer tight.deinit();
    tight.cp_thin = .min_span_recency;
    tight.ssm_max_per_entry = SSM_DISK_MAX_PER_ENTRY;
    tight.max_bytes = tight.entryBytesAt(cache.entries, 2 * POINT_GRID, cps[0..5], &.{}, 0);
    _ = try tight.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, &cps, s);
    try testing.expect(tight.entries.items[0].kv_len <= 2 * POINT_GRID);
}

test "DiskTier: SSM salvage — one bad file drops that position, all bad drops the entry" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    {
        var tier = try DiskTier.init(testing.allocator, io, base, "fp-ssmsalv", 0, 128);
        defer tier.deinit();
        var cache = try KVCache.init(testing.allocator, 3);
        defer cache.deinit();
        try fillCache(&cache, s, 3, 600, 8, 0.0, .float32);
        var tokens: [600]u32 = undefined;
        for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);
        var src128 = buildHybridEntries(s, 100.0, 500.0);
        defer freeHybridEntries(&src128);
        var src256 = buildHybridEntries(s, 200.0, 600.0);
        defer freeHybridEntries(&src256);
        var cps = [_]trunk.SSMCheckpoint{
            try trunk.captureSsmCheckpoint(testing.allocator, &src128, 128, s),
            try trunk.captureSsmCheckpoint(testing.allocator, &src256, 256, s),
        };
        defer for (&cps) |*cp| cp.deinit(testing.allocator);
        _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, &cps, s);
    }

    // Truncate the pos-256 checkpoint file → that position drops, 128 survives.
    try kv_disk_fs.testWriteAt(io, base, "fp-ssmsalv/e1/s0000256.safetensors", "trunc");
    var tier2 = try DiskTier.init(testing.allocator, io, base, "fp-ssmsalv", 0, 128);
    defer tier2.deinit();
    try testing.expectEqual(@as(usize, 1), tier2.entryCount());
    try testing.expectEqual(@as(usize, 1), tier2.entries.items[0].ssm_positions.len);
    try testing.expectEqual(@as(u32, 128), tier2.entries.items[0].ssm_positions[0]);
    // The salvaged KV + surviving checkpoint still restore.
    var cache2 = try KVCache.init(testing.allocator, 3);
    defer cache2.deinit();
    var dst: [3]SSMCacheEntry = .{
        .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
        .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
        .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
    };
    defer freeHybridEntries(&dst);
    try testing.expectEqual(@as(u32, 128), try tier2.restoreIntoHybrid(&cache2, &dst, 0, 128, s));

    // Truncate the LAST surviving checkpoint too → hybrid entry dropped whole
    // (KV without any SSM state is unusable).
    try kv_disk_fs.testWriteAt(io, base, "fp-ssmsalv/e1/s0000128.safetensors", "trunc");
    var tier3 = try DiskTier.init(testing.allocator, io, base, "fp-ssmsalv", 0, 128);
    defer tier3.deinit();
    try testing.expectEqual(@as(usize, 0), tier3.entryCount());
}

test "DiskTier: a fresh tier over the same root ranks by the HIGHEST restorable checkpoint" {
    // A restart must restore the highest checkpoint at or below the match, not
    // the first one the manifest lists.
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    const N = 8;
    var tokens: [N * 128]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);
    // One token past the stored prefix, so the full-length checkpoint still leaves a token to compute logits.
    var prompt: [N * 128 + 1]u32 = undefined;
    @memcpy(prompt[0 .. N * 128], &tokens);
    prompt[N * 128] = 1;

    {
        var tier = try DiskTier.init(testing.allocator, io, base, "fp-coldrank", 0, 128);
        defer tier.deinit();
        var cache = try KVCache.init(testing.allocator, 3);
        defer cache.deinit();
        try fillCache(&cache, s, 3, N * 128, 8, 0.0, .float32);
        var srcs: [N][3]SSMCacheEntry = undefined;
        for (&srcs, 0..) |*src, i| src.* = buildHybridEntries(s, @floatFromInt((i + 1) * 1000), @floatFromInt((i + 1) * 2000));
        defer for (&srcs) |*src| freeHybridEntries(src);
        var cps: [N]trunk.SSMCheckpoint = undefined;
        for (&cps, 0..) |*cp, i| cp.* = try trunk.captureSsmCheckpoint(testing.allocator, &srcs[i], (i + 1) * 128, s);
        defer for (&cps) |*cp| cp.deinit(testing.allocator);
        _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, &cps, s);
        try testing.expectEqual(@as(usize, N), tier.entries.items[0].ssm_positions.len);
        const warm = tier.bestHybridMatch(&prompt, false, cache.config, prompt.len, .{}).?;
        try testing.expectEqual(@as(u32, N * 128), warm.cp);
    }

    var tier2 = try DiskTier.init(testing.allocator, io, base, "fp-coldrank", 0, 128);
    defer tier2.deinit();
    try testing.expectEqual(@as(usize, 1), tier2.entryCount());
    try testing.expectEqual(@as(usize, N), tier2.entries.items[0].ssm_positions.len);
    const cold = tier2.bestHybridMatch(&prompt, false, kv_quant.KVQuantConfig.dense, prompt.len, .{}).?;
    try testing.expectEqual(@as(u32, N * 128), cold.cp);
    try testing.expectEqual(@as(u32, N * 128), cold.usable);
}

test "DiskTier hybrid lookup leaves a prompt token to compute logits" {
    var tokens: [513]u32 = undefined;
    for (&tokens, 0..) |*tok, i| tok.* = @intCast(i);
    var positions = [_]u32{ 256, 512 };
    var entries = [_]IndexEntry{.{
        .id = 1,
        .tokens = &tokens,
        .kv_len = tokens.len,
        .has_tools = false,
        .quant = kv_quant.KVQuantConfig.dense,
        .bytes = 0,
        .chunk_bytes = &.{},
        .ssm_positions = &positions,
        .ssm_bytes = &.{},
        .last_used = 0,
    }};
    var entry_list: std.ArrayList(IndexEntry) = .empty;
    defer entry_list.deinit(testing.allocator);
    try entry_list.appendSlice(testing.allocator, &entries);
    var stats: write_stats.Stats = .{};
    const tier = DiskTier{
        .allocator = testing.allocator,
        .stats = &stats,
        .io = testing.io,
        .root = &.{},
        .max_bytes = 0,
        .chunk_tokens = 128,
        .entries = entry_list,
        .next_id = 2,
        .total_bytes = 0,
        .counter = 0,
        .fs = .{ .allocator = testing.allocator, .io = testing.io, .root = &.{}, .vfs = undefined },
    };
    const quant = kv_quant.KVQuantConfig.dense;
    try testing.expectEqual(@as(u32, 256), tier.bestHybridMatch(tokens[0..512], false, quant, 512, .{}).?.cp);
    try testing.expectEqual(@as(u32, 512), tier.bestHybridMatch(&tokens, false, quant, 513, .{}).?.cp);
    try testing.expectEqual(@as(u32, 512), tier.bestHybridMatch(&tokens, false, quant, 512, .{}).?.cp);
    try testing.expect(tier.bestHybridMatch(tokens[0..256], false, quant, 256, .{}) == null);
    try testing.expect(tier.bestHybridMatch(&.{}, false, quant, 0, .{}) == null);
}

test "DiskTier: a restore wider than the fd limit closes each chunk as it goes" {
    // Restoring more chunk files than the soft RLIMIT_NOFILE allows open at once succeeds.
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    // 600 tokens at 8 per chunk = 75 chunk files.
    var tier = try DiskTier.init(testing.allocator, io, base, "fp-fdlimit", 0, 8);
    defer tier.deinit();
    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    try fillCache(&cache, s, 3, 600, 8, 0.0, .float32);
    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 11);
    _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, null, s);
    const m = tier.bestMatch(&tokens, false, kv_quant.KVQuantConfig.dense, .{}).?;
    tier.drainEntry(tier.entries.items[m.idx].id);

    const saved = try std.posix.getrlimit(.NOFILE);
    defer std.posix.setrlimit(.NOFILE, saved) catch {};
    var top: usize = 0;
    for (0..@min(saved.cur, 4096)) |fd| {
        if (std.c.fcntl(@intCast(fd), std.c.F.GETFD) != -1) top = fd;
    }
    try std.posix.setrlimit(.NOFILE, .{ .cur = top + 1 + 16, .max = saved.max });

    var cache2 = try KVCache.init(testing.allocator, 3);
    defer cache2.deinit();
    const restored = tier.restoreInto(&cache2, m.idx, s);
    std.posix.setrlimit(.NOFILE, saved) catch {};
    try testing.expectEqual(@as(u32, 600), try restored);
    for ([_]u32{ 0, 7, 8, 333, 599 }) |pos| {
        try testing.expectEqual(try cacheValueAt(&cache, 2, pos, 5, s), try cacheValueAt(&cache2, 2, pos, 5, s));
    }
}

test "DiskTier: a failed restore drops the latch it raised and keeps a foreign one" {
    try mlx.requireGpu();
    // The caller's cold-prefill fallback must not inherit this restore's MLX error.
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-restore-latch", 0, 128);
    defer tier.deinit();
    var cache = try KVCache.init(testing.allocator, 2);
    defer cache.deinit();
    try fillCache(&cache, s, 2, 600, 8, 0.0, .float32);
    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 13);
    _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, null, s);
    const m = tier.bestMatch(&tokens, false, kv_quant.KVQuantConfig.dense, .{}).?;
    const id = tier.entries.items[m.idx].id;
    tier.drainEntry(id);
    var path_buf: [1024]u8 = undefined;
    const chunk = try std.fmt.bufPrint(&path_buf, "{s}/e{d}/c000002.safetensors", .{ tier.root, id });
    kv_disk_fs.testDelete(io, chunk);

    var target = try KVCache.init(testing.allocator, 2);
    defer target.deinit();
    try expectError(error.TensorError, tier.restoreInto(&target, m.idx, s));
    try testing.expect(!mlx.errorPending());

    mlx.latchErrorForTest("foreign pre-existing error");
    _ = tier.restoreInto(&target, m.idx, s) catch {};
    var msg: [512]u8 = undefined;
    try testing.expectEqualStrings("foreign pre-existing error", mlx.takeError(&msg).?);
}

test "DiskTier: a restore fills its buffers chunk by chunk, never holding every chunk beside the result" {
    // The restore runs before the inference thread's admission bill sees it; a concatenation at
    // the end held every loaded chunk beside the result, twice the restored KV.
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-restore-peak", 0, 128);
    defer tier.deinit();
    var cache = try KVCache.init(testing.allocator, 2);
    defer cache.deinit();
    try fillCache(&cache, s, 2, 4096, 256, 0.0, .float32);
    var tokens: [4096]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 17);
    _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, null, s);
    const m = tier.bestMatch(&tokens, false, kv_quant.KVQuantConfig.dense, .{}).?;
    tier.drainEntry(tier.entries.items[m.idx].id);

    // Two layers of K and V, 4096 rows of 256 f32: 16 MiB restored.
    const restored_bytes: u64 = 2 * 2 * 4096 * 256 * 4;
    // The stream is drained around each restore and the tier writes on this thread, so the process-wide
    // peak is the restore's own: every restore must stay under the bound.
    var excess: usize = 0;
    var cache2 = try KVCache.init(testing.allocator, 2);
    defer cache2.deinit();
    for (0..4) |_| {
        cache2.deinit();
        cache2 = try KVCache.init(testing.allocator, 2);
        _ = mlx.mlx_synchronize(s);
        _ = mlx.mlx_clear_cache();
        var before: usize = 0;
        _ = mlx.mlx_get_active_memory(&before);
        _ = mlx.mlx_reset_peak_memory();
        try testing.expectEqual(@as(u32, 4096), try tier.restoreInto(&cache2, m.idx, s));
        _ = mlx.mlx_synchronize(s);
        var peak: usize = 0;
        _ = mlx.mlx_get_peak_memory(&peak);
        excess = @max(excess, peak -| before);
    }
    if (excess >= restored_bytes * 3 / 2) {
        std.debug.print("restore peak excess {d} B, restored {d} B\n", .{ excess, restored_bytes });
        return error.TestUnexpectedResult;
    }
    for ([_]u32{ 0, 127, 128, 2049, 4095 }) |pos| {
        try testing.expectEqual(try cacheValueAt(&cache, 1, pos, 5, s), try cacheValueAt(&cache2, 1, pos, 5, s));
        try testing.expectEqual(try cacheBufValueAt(&cache, 1, pos, 5, s, true), try cacheBufValueAt(&cache2, 1, pos, 5, s, true));
    }
}

test "DiskTier: a commit holding no KV rows persists nothing, even with checkpoints" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = buf[0..try tmp.dir.realPath(io, &buf)];
    var tier = try DiskTier.init(std.testing.allocator, io, base, "fp-no-rows", 0, 128);
    defer tier.deinit();
    // A cache whose state lives elsewhere (a request-held state): every layer uninitialized, step set.
    var cache = try KVCache.init(std.testing.allocator, 3);
    defer cache.deinit();
    cache.step = 2048;
    var entries = buildHybridEntries(s, 1, 100);
    defer freeHybridEntries(&entries);
    var cp = try trunk.captureSsmCheckpoint(std.testing.allocator, &entries, 2048, s);
    defer cp.deinit(std.testing.allocator);
    var tokens: [2048]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i);
    try std.testing.expectEqual(PersistOutcome.skipped, try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, &.{cp}, s));
    try std.testing.expectEqual(@as(usize, 0), tier.entryCount());
    try std.testing.expectEqual(@as(u64, 0), tier.total_bytes);
}

test "DiskTier: where an arch's points hold its whole state, a commit holding no KV rows persists its points over its tokens" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = buf[0..try tmp.dir.realPath(io, &buf)];
    var tier = try DiskTier.init(std.testing.allocator, io, base, "fp-state-points", 0, 128);
    defer tier.deinit();
    tier.points_hold_state = true;
    // A cache whose state lives elsewhere (a request-held state): every layer uninitialized, step set.
    var cache = try KVCache.init(std.testing.allocator, 3);
    defer cache.deinit();
    cache.step = 2048;
    var entries = buildHybridEntries(s, 1, 100);
    defer freeHybridEntries(&entries);
    var cp = try trunk.captureSsmCheckpoint(std.testing.allocator, &entries, 2048, s);
    defer cp.deinit(std.testing.allocator);
    var tokens: [2048]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i);
    try std.testing.expect(try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, &.{cp}, s) != PersistOutcome.skipped);
    try std.testing.expectEqual(@as(usize, 1), tier.entryCount());
    try std.testing.expectEqual(@as(u32, 2048), tier.entries.items[0].kv_len);
    try std.testing.expectEqual(@as(usize, 1), tier.entries.items[0].ssm_positions.len);
}

test "DiskTier: a thought point past the prompt end is the newest point and survives a budget squeeze with the grid point" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    const len = 3 * POINT_GRID + 144;
    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    try fillCache(&cache, s, 3, len, 8, 0.0, .float32);
    var tokens: [len]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);
    var src = buildHybridEntries(s, 1000, 2000);
    defer freeHybridEntries(&src);
    // The grid, the prompt end 24 past the last grid point, the thought's closer 100 tokens into the reply.
    const prompt_end = 3 * POINT_GRID + 24;
    const thought = prompt_end + 100;
    const positions = [_]usize{ POINT_GRID, 2 * POINT_GRID, 3 * POINT_GRID, prompt_end, thought };
    var cps: [positions.len]trunk.SSMCheckpoint = undefined;
    for (&cps, positions) |*cp, p| cp.* = try trunk.captureSsmCheckpoint(testing.allocator, &src, p, s);
    defer for (&cps) |*cp| cp.deinit(testing.allocator);

    // Room for the rows and three points, then two: the oldest go first, the newest point and the grid point stay.
    for ([_]struct { room: u64, want: []const u32 }{
        .{ .room = 3, .want = &.{ 3 * POINT_GRID, prompt_end, thought } },
        .{ .room = 2, .want = &.{ 3 * POINT_GRID, thought } },
    }, 0..) |c, i| {
        var name: [16]u8 = undefined;
        var tier = try DiskTier.init(testing.allocator, io, base, try std.fmt.bufPrint(&name, "fp-thought{d}", .{i}), 0, 128);
        defer tier.deinit();
        tier.cp_thin = .min_span_recency;
        tier.ssm_max_per_entry = SSM_DISK_MAX_PER_ENTRY;
        const point = tier.pointFileBytes(&cps[0]);
        tier.max_bytes = tier.entryBytesAt(cache.entries, len, null, &.{}, 0) + c.room * point + point / 2;
        _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, &cps, s);
        try testing.expectEqualSlices(u32, c.want, tier.entries.items[0].ssm_positions);
    }
}

fn restorePeak(seed: bool) !u64 {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);
    var tier = try DiskTier.init(testing.allocator, io, base, "fp-peak", 0, 1024);
    defer tier.deinit();
    const qcfg = kv_quant.KVQuantConfig.affine(8);
    const rows: u32 = 8001;
    {
        var cache = try KVCache.initWithConfig(testing.allocator, 1, qcfg);
        defer cache.deinit();
        try fillCache(&cache, s, 1, rows, 256, 0.0, .bfloat16);
        const tokens = try testing.allocator.alloc(u32, rows);
        defer testing.allocator.free(tokens);
        for (tokens, 0..) |*t, i| t.* = @intCast(i + 7);
        _ = try tier.appendCommit(cache.entries, cache.step, cache.config, tokens, false, null, s);
    }
    tier.drainWriter();
    var cache2 = try KVCache.initWithConfig(testing.allocator, 1, qcfg);
    defer cache2.deinit();
    const idx: usize = 0;
    try testing.expectEqual(rows, tier.entries.items[idx].kv_len);
    try mlx.check(mlx.mlx_synchronize(s));
    _ = mlx.mlx_clear_cache();
    if (seed) {
        var held: [24]mlx.mlx_array = undefined;
        for (&held, 0..) |*h, i| {
            h.* = mlx.mlx_array_new();
            const bytes: c_int = @as(c_int, ([_]c_int{ 127, 129, 5, 9 })[i / 6]) * 16384;
            try mlx.check(mlx.mlx_zeros(h, &[_]c_int{bytes}, 1, .uint8, s));
            try mlx.check(mlx.mlx_array_eval(h.*));
        }
        try mlx.check(mlx.mlx_synchronize(s));
        for (held) |h| _ = mlx.mlx_array_free(h);
    }
    var before: usize = 0;
    _ = mlx.mlx_get_active_memory(&before);
    _ = mlx.mlx_reset_peak_memory();
    try tier.restorePrefixInto(&cache2, idx, rows, s);
    try mlx.check(mlx.mlx_synchronize(s));
    var peak: usize = 0;
    _ = mlx.mlx_get_peak_memory(&peak);
    return peak -| before;
}

test "an SSD restore fills its KV in place when MLX's pool holds buffers a page past the restored rows" {
    try mlx.requireGpu();
    const clean = try restorePeak(false);
    const seeded = try restorePeak(true);
    // The fill writes each chunk into the buffer it made (comment above `restoreKvInto`'s loop): each of the six
    // buffers may take a free one a page larger, never a second copy of the restored rows.
    try testing.expect(seeded <= clean + 6 * 16384);
}

test "kv_disk_restore: bestRingMatch skips corrupt rings with rows > pos without underflow" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);
    var tier = try DiskTier.init(testing.allocator, io, base, "fp-ring-corrupt", 0, 1024);
    defer tier.deinit();

    const toks = try testing.allocator.alloc(u32, 64);
    for (toks, 0..) |*t, i| t.* = @intCast(i + 1);
    const rings = try testing.allocator.alloc(disk.RingFile, 2);
    rings[0] = .{ .pos = 64, .rows = 128, .bytes = 64 }; // corrupt: rows > pos
    rings[1] = .{ .pos = 64, .rows = 33, .bytes = 64 }; // valid (covers clamp=63 with window=32)
    try tier.entries.append(testing.allocator, .{
        .id = 1,
        .tokens = toks,
        .kv_len = 64,
        .bytes = 128,
        .chunk_bytes = &.{},
        .ssm_positions = &.{},
        .ssm_bytes = &.{},
        .rings = rings,
        .has_tools = false,
        .quant = .dense,
        .last_used = 1,
    });
    const m = tier.bestRingMatch(toks, false, .dense, 64, 32, .{}) orelse return error.TestUnexpectedResult;
    try testing.expectEqual(@as(usize, 0), m.idx);
    try testing.expectEqual(@as(u32, 64), m.pos);
    try testing.expectEqual(@as(u32, 64), m.at);
}

test "DiskTier: concurrent commit thinning, ssm_budget, and held-point pruning spare the active PointJob checkpoint so endPoint succeeds" {
    try mlx.requireGpu();
    const vt = @import("prefix_vfs_tensors.zig");
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    const NoopSink = struct {
        fn dest(_: *anyopaque, _: usize, _: u8, _: usize, _: *const vt.Named, out_ptr: *?[*]u8, out_len: *usize) callconv(.c) @import("err_name.zig").CResult {
            out_ptr.* = null;
            out_len.* = 0;
            return .success();
        }
    };
    var dummy: u8 = 0;
    const sink: DiskTier.PointSink = .{ .ctx = &dummy, .dest = NoopSink.dest };

    // (A) ssm_max_per_entry thinning (.oldest AND .min_span_recency) must spare the restoring checkpoint.
    for ([_]trunk.ThinPolicy{ .oldest, .min_span_recency }, [_]u32{ 512, 640 }, 0..) |policy, restore_pos, ci| {
        var name: [32]u8 = undefined;
        var tier = try DiskTier.init(testing.allocator, io, base, try std.fmt.bufPrint(&name, "fp-keep-thin-{d}", .{ci}), 0, 128);
        defer tier.deinit();
        tier.points_hold_state = true;
        tier.cp_thin = policy;
        tier.ssm_max_per_entry = 3;

        var cache = try KVCache.init(testing.allocator, 3);
        defer cache.deinit();
        var src = buildHybridEntries(s, 10.0, 20.0);
        defer freeHybridEntries(&src);
        var cps1 = [_]trunk.SSMCheckpoint{
            try trunk.captureSsmCheckpoint(testing.allocator, &src, 512, s),
            try trunk.captureSsmCheckpoint(testing.allocator, &src, 640, s),
            try trunk.captureSsmCheckpoint(testing.allocator, &src, 768, s),
        };
        defer for (&cps1) |*cp| cp.deinit(testing.allocator);
        var toks1: [768]u32 = undefined;
        for (&toks1, 0..) |*t, i| t.* = @intCast(i + 5);
        cache.step = 768;
        try testing.expect(try tier.appendCommit(cache.entries, cache.step, cache.config, &toks1, false, &cps1, s) != .skipped);

        const job = try tier.beginPoint(0, restore_pos, 3, sink, s);
        defer job.deinit();

        // Concurrent commit extends the same entry past ssm_max_per_entry = 3.
        var cps2 = [_]trunk.SSMCheckpoint{
            try trunk.captureSsmCheckpoint(testing.allocator, &src, 512, s),
            try trunk.captureSsmCheckpoint(testing.allocator, &src, 640, s),
            try trunk.captureSsmCheckpoint(testing.allocator, &src, 768, s),
            try trunk.captureSsmCheckpoint(testing.allocator, &src, 896, s),
            try trunk.captureSsmCheckpoint(testing.allocator, &src, 1024, s),
        };
        defer for (&cps2) |*cp| cp.deinit(testing.allocator);
        var toks2: [1024]u32 = undefined;
        for (&toks2, 0..) |*t, i| t.* = @intCast(i + 5);
        cache.step = 1024;
        try testing.expect(try tier.appendCommit(cache.entries, cache.step, cache.config, &toks2, false, &cps2, s) != .skipped);

        try testing.expect(std.mem.indexOfScalar(u32, tier.entries.items[0].ssm_positions, restore_pos) != null);
        while (try job.step(std.math.maxInt(u64))) {}
        var out_cache = try KVCache.init(testing.allocator, 3);
        defer out_cache.deinit();
        try tier.endPoint(job, &out_cache, s);
    }

    // (B) ssm_budget thinning must spare the restoring non-grid, non-newest checkpoint.
    {
        var tier = try DiskTier.init(testing.allocator, io, base, "fp-keep-ssm-budget", 0, 128);
        defer tier.deinit();
        tier.points_hold_state = true;
        tier.cp_thin = .min_span_recency;
        tier.ssm_max_per_entry = 32;

        var cache = try KVCache.init(testing.allocator, 3);
        defer cache.deinit();
        var src = buildHybridEntries(s, 30.0, 40.0);
        defer freeHybridEntries(&src);
        const keep_p: u32 = POINT_GRID + 128;
        const len1: usize = 2 * POINT_GRID;
        var cps1 = [_]trunk.SSMCheckpoint{
            try trunk.captureSsmCheckpoint(testing.allocator, &src, POINT_GRID, s),
            try trunk.captureSsmCheckpoint(testing.allocator, &src, keep_p, s),
            try trunk.captureSsmCheckpoint(testing.allocator, &src, len1, s),
        };
        defer for (&cps1) |*cp| cp.deinit(testing.allocator);
        const toks1 = try testing.allocator.alloc(u32, len1);
        defer testing.allocator.free(toks1);
        for (toks1, 0..) |*t, i| t.* = @intCast(i + 11);
        cache.step = len1;
        try testing.expect(try tier.appendCommit(cache.entries, cache.step, cache.config, toks1, false, &cps1, s) != .skipped);

        const job = try tier.beginPoint(0, keep_p, 3, sink, s);
        defer job.deinit();

        // Cap budget so only ~2 points would normally fit (grid_top + newest), forcing ssm_budget to drop extras.
        const len2: usize = 2 * POINT_GRID + 128;
        const toks2 = try testing.allocator.alloc(u32, len2);
        defer testing.allocator.free(toks2);
        for (toks2, 0..) |*t, i| t.* = @intCast(i + 11);
        var cps2 = [_]trunk.SSMCheckpoint{
            try trunk.captureSsmCheckpoint(testing.allocator, &src, POINT_GRID, s),
            try trunk.captureSsmCheckpoint(testing.allocator, &src, keep_p, s),
            try trunk.captureSsmCheckpoint(testing.allocator, &src, len1, s),
            try trunk.captureSsmCheckpoint(testing.allocator, &src, len2, s),
        };
        defer for (&cps2) |*cp| cp.deinit(testing.allocator);
        const unit = tier.pointFileBytes(&cps2[0]);
        tier.max_bytes = tier.entryBytesAt(cache.entries, len2, null, &.{}, 0) + 2 * unit + unit / 2;
        cache.step = len2;
        try testing.expect(try tier.appendCommit(cache.entries, cache.step, cache.config, toks2, false, &cps2, s) != .skipped);

        try testing.expect(std.mem.indexOfScalar(u32, tier.entries.items[0].ssm_positions, keep_p) != null);
        while (try job.step(std.math.maxInt(u64))) {}
        var out_cache = try KVCache.init(testing.allocator, 3);
        defer out_cache.deinit();
        try tier.endPoint(job, &out_cache, s);
    }

    // (C) Held-point pruning must spare the restoring off-grid point on same-entry and cross-entry extensions.
    {
        var tier = try DiskTier.init(testing.allocator, io, base, "fp-keep-held", 0, 128);
        defer tier.deinit();
        tier.enableBackgroundWriter();
        tier.points_hold_state = true;
        tier.hold_stride = POINT_GRID;
        tier.held_cap_for_test = 16 << 20;

        var cache = try KVCache.init(testing.allocator, 3);
        defer cache.deinit();
        var src = buildHybridEntries(s, 50.0, 60.0);
        defer freeHybridEntries(&src);

        var cp640 = try trunk.captureSsmCheckpoint(testing.allocator, &src, 640, s);
        defer cp640.deinit(testing.allocator);
        var toks1: [640]u32 = undefined;
        for (&toks1, 0..) |*t, i| t.* = @intCast(i + 23);
        cache.step = 640;
        try testing.expect(try tier.appendCommit(cache.entries, cache.step, cache.config, &toks1, false, &.{cp640}, s) != .skipped);
        tier.drainWriter();
        const e1_id = tier.entries.items[0].id;
        try testing.expect(tier.heldIndex(e1_id, 640) != null);

        const job = try tier.beginPoint(0, 640, 3, sink, s);
        defer job.deinit();

        // Extend e1 with two newer off-grid checkpoints (768, 896): 768 becomes the spare, and 640 would
        // normally be pruned as an older extended held point!
        var cps_ext = [_]trunk.SSMCheckpoint{
            try trunk.captureSsmCheckpoint(testing.allocator, &src, 768, s),
            try trunk.captureSsmCheckpoint(testing.allocator, &src, 896, s),
        };
        defer for (&cps_ext) |*cp| cp.deinit(testing.allocator);
        var toks2: [896]u32 = undefined;
        for (&toks2, 0..) |*t, i| t.* = @intCast(i + 23);
        cache.step = 896;
        try testing.expect(try tier.appendCommit(cache.entries, cache.step, cache.config, &toks2, false, &cps_ext, s) != .skipped);
        tier.drainWriter();

        try testing.expect(std.mem.indexOfScalar(u32, tier.entries.items[0].ssm_positions, 640) != null);

        // Also commit a sibling branch e2 sharing tokens[0..640] (diverges at 640): cross-entry held pruning
        // must NOT call unlistPoint(e1_id, 640) while job is active.
        var toks3 = toks2;
        toks3[640] = 999_999;
        try testing.expect(try tier.appendCommit(cache.entries, cache.step, cache.config, &toks3, false, &cps_ext, s) != .skipped);
        tier.drainWriter();

        try testing.expect(std.mem.indexOfScalar(u32, tier.entries.items[0].ssm_positions, 640) != null);
        while (try job.step(std.math.maxInt(u64))) {}
        var out_cache = try KVCache.init(testing.allocator, 3);
        defer out_cache.deinit();
        try tier.endPoint(job, &out_cache, s);
    }
}

test "DiskTier: PointRead rejects a grown segment whose row count does not match span / div" {
    try mlx.requireGpu();
    const disk_format = @import("disk_format.zig");
    const vt = @import("prefix_vfs_tensors.zig");
    const helpers = @import("kv_disk_helpers_test.zig");
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-bad-seg-rows", 0, 128);
    defer tier.deinit();
    tier.points_hold_state = true;
    try tier.setGrownSpec(helpers.grow_span, &helpers.grow_divs, helpers.grow_row_bytes);

    var cache = try KVCache.init(testing.allocator, 4);
    defer cache.deinit();
    cache.step = 512;
    var cp = try helpers.growCheckpoint(s, 512);
    defer cp.deinit(testing.allocator);
    var toks: [512]u32 = undefined;
    for (&toks, 0..) |*t, i| t.* = @intCast(i + 3);
    try testing.expect(try tier.appendCommit(cache.entries, cache.step, cache.config, &toks, false, &.{cp}, s) != .skipped);

    // Overwrite g00001.safetensors with a malformed segment whose l1.conv has 4 extra rows (span/div + 4).
    const bad_rows: c_int = @intCast(helpers.grow_span / 2 + 4);
    const bad_bytes: usize = @intCast(bad_rows * 4 * 4);
    const Src = struct {
        d: disk_format.TensorDesc,
        pub fn len(_: @This()) usize {
            return 1;
        }
        pub fn desc(self: @This(), _: usize) !disk_format.TensorDesc {
            return self.d;
        }
    };
    const head = try disk_format.encodeHeader(
        testing.allocator,
        Src{ .d = .{ .key = "l1.conv", .dtype = "F32", .shape = &.{ bad_rows, 4 }, .nbytes = bad_bytes } },
        &.{},
    );
    defer testing.allocator.free(head);
    const img = try testing.allocator.alloc(u8, head.len + bad_bytes);
    defer testing.allocator.free(img);
    @memcpy(img[0..head.len], head);
    @memset(img[head.len..], 0);
    const g1_path = try std.fmt.allocPrint(testing.allocator, "{s}/e{d}/g00001.safetensors", .{ tier.root, tier.entries.items[0].id });
    defer testing.allocator.free(g1_path);
    _ = try tier.fs.saveSafetensorsBytesNow(g1_path, img, .ssm);

    const NoopSink = struct {
        fn dest(_: *anyopaque, _: usize, _: u8, _: usize, _: *const vt.Named, out_ptr: *?[*]u8, out_len: *usize) callconv(.c) @import("err_name.zig").CResult {
            out_ptr.* = null;
            out_len.* = 0;
            return .success();
        }
    };
    var dummy: u8 = 0;
    if (tier.beginPoint(0, 512, 4, .{ .ctx = &dummy, .dest = NoopSink.dest }, s)) |j| {
        j.deinit();
        return error.TestExpectedError;
    } else |err| try testing.expectEqual(error.DiskCacheCorruptSsm, err);
}

test "DiskTier: dropSuperseded and concurrent commit spare restoring off-grid point below landed so endPoint succeeds" {
    try mlx.requireGpu();
    const vt = @import("prefix_vfs_tensors.zig");
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-keep-superseded", 0, 128);
    defer tier.deinit();
    tier.points_hold_state = true;
    tier.hold_stride = 256; // pointGrid() == 256: 512 is on-grid, 600 and 700 are off-grid.

    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    var src = buildHybridEntries(s, 70.0, 80.0);
    defer freeHybridEntries(&src);

    // Initial entry e1 with [512 (grid), 600 (off-grid), 700 (off-grid)].
    var cps1 = [_]trunk.SSMCheckpoint{
        try trunk.captureSsmCheckpoint(testing.allocator, &src, 512, s),
        try trunk.captureSsmCheckpoint(testing.allocator, &src, 600, s),
        try trunk.captureSsmCheckpoint(testing.allocator, &src, 700, s),
    };
    defer for (&cps1) |*cp| cp.deinit(testing.allocator);
    var toks1: [700]u32 = undefined;
    for (&toks1, 0..) |*t, i| t.* = @intCast(i + 41);
    cache.step = 700;
    try testing.expect(try tier.appendCommit(cache.entries, cache.step, cache.config, &toks1, false, &cps1, s) != .skipped);
    const e1_id = tier.entries.items[0].id;
    try testing.expectEqualSlices(u32, &.{ 512, 600, 700 }, tier.entries.items[0].ssm_positions);

    const NoopSink = struct {
        fn dest(_: *anyopaque, _: usize, _: u8, _: usize, _: *const vt.Named, out_ptr: *?[*]u8, out_len: *usize) callconv(.c) @import("err_name.zig").CResult {
            out_ptr.* = null;
            out_len.* = 0;
            return .success();
        }
    };
    var dummy: u8 = 0;
    const job = try tier.beginPoint(0, 600, 3, .{ .ctx = &dummy, .dest = NoopSink.dest }, s);
    var job_live = true;
    defer if (job_live) job.deinit();

    // Concurrent multi-turn commit on e1 that restored at 700 (`landed = 700`) and extends to 896:
    // without keep_pos protection, dropSuperseded drops off-grid 600 (< tip 700 <= landed 700)!
    var cp896 = try trunk.captureSsmCheckpoint(testing.allocator, &src, 896, s);
    defer cp896.deinit(testing.allocator);
    var toks2: [896]u32 = undefined;
    for (&toks2, 0..) |*t, i| t.* = @intCast(i + 41);
    cache.step = 896;
    try testing.expect(try tier.appendCommitWith(.{
        .kv_entries = cache.entries,
        .step = cache.step,
        .config = cache.config,
        .tokens = &toks2,
        .has_tools = false,
        .ssm_checkpoints = &.{cp896},
        .restored = .{ .id = e1_id, .rows = 700 },
    }, s, .{}) != .skipped);

    try testing.expect(std.mem.indexOfScalar(u32, tier.entries.items[0].ssm_positions, 600) != null);
    while (try job.step(std.math.maxInt(u64))) {}
    var out_cache = try KVCache.init(testing.allocator, 3);
    defer out_cache.deinit();
    try tier.endPoint(job, &out_cache, s);

    // Once PointJob finishes, a subsequent commit with landed = 700 drops superseded off-grid 600 cleanly.
    job.deinit();
    job_live = false;
    var cp960 = try trunk.captureSsmCheckpoint(testing.allocator, &src, 960, s);
    defer cp960.deinit(testing.allocator);
    var toks3: [960]u32 = undefined;
    for (&toks3, 0..) |*t, i| t.* = @intCast(i + 41);
    cache.step = 960;
    try testing.expect(try tier.appendCommitWith(.{
        .kv_entries = cache.entries,
        .step = cache.step,
        .config = cache.config,
        .tokens = &toks3,
        .has_tools = false,
        .ssm_checkpoints = &.{cp960},
        .restored = .{ .id = e1_id, .rows = 700 },
    }, s, .{}) != .skipped);
    try testing.expect(std.mem.indexOfScalar(u32, tier.entries.items[0].ssm_positions, 600) == null);
}

test "DiskTier: endPoint on points_hold_state skips stub chunk reads, resets cache entries, and still enforces tokens.bin" {
    try mlx.requireGpu();
    const vt = @import("prefix_vfs_tensors.zig");
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    const chunk_tokens: u32 = 128;
    const pos: u32 = 8 * chunk_tokens;
    var tier = try DiskTier.init(testing.allocator, io, base, "fp-points-skip-chunks", 0, chunk_tokens);
    defer tier.deinit();
    tier.points_hold_state = true;

    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    var src = buildHybridEntries(s, 12.0, 34.0);
    defer freeHybridEntries(&src);
    var cp = try trunk.captureSsmCheckpoint(testing.allocator, &src, pos, s);
    defer cp.deinit(testing.allocator);
    var toks: [pos]u32 = undefined;
    for (&toks, 0..) |*t, i| t.* = @intCast(i + 17);
    cache.step = pos;
    try testing.expect(try tier.appendCommit(cache.entries, cache.step, cache.config, &toks, false, &.{cp}, s) != .skipped);
    try testing.expectEqual(@as(usize, 8), tier.entries.items[0].chunk_bytes.len);

    const NoopSink = struct {
        fn dest(_: *anyopaque, _: usize, _: u8, _: usize, _: *const vt.Named, out_ptr: *?[*]u8, out_len: *usize) callconv(.c) @import("err_name.zig").CResult {
            out_ptr.* = null;
            out_len.* = 0;
            return .success();
        }
    };
    var dummy: u8 = 0;
    const sink: DiskTier.PointSink = .{ .ctx = &dummy, .dest = NoopSink.dest };

    // Pre-populate out_cache with live KV arrays to confirm the fast path resets and frees them cleanly.
    var out_cache = try KVCache.init(testing.allocator, 3);
    defer out_cache.deinit();
    try fillCache(&out_cache, s, 3, 16, 8, 1.0, .float32);
    try testing.expect(out_cache.entries[0].initialized);

    {
        const job = try tier.beginPoint(0, pos, 3, sink, s);
        defer job.deinit();
        while (try job.step(std.math.maxInt(u64))) {}

        const reads_before = tier.fs.vfs.pinned_reads.load(.monotonic);
        try tier.endPoint(job, &out_cache, s);
        try testing.expectEqual(reads_before, tier.fs.vfs.pinned_reads.load(.monotonic));
        try testing.expectEqual(@as(u32, 0), tier.chunks_loaded_last);
        try testing.expectEqual(@as(usize, pos), out_cache.step);
        for (out_cache.entries) |*ce| try testing.expect(!ce.initialized);
    }

    // Corrupting tokens.bin must still fail with DiskCacheTokenMismatch and poison the entry.
    var bad_toks: [pos * 4]u8 = undefined;
    for (0..pos) |i| std.mem.writeInt(u32, bad_toks[i * 4 ..][0..4], @intCast(i + 900_000), .little);
    try kv_disk_fs.testWriteAt(io, base, "fp-points-skip-chunks/e1/tokens.bin", &bad_toks);

    var out_cache2 = try KVCache.init(testing.allocator, 3);
    defer out_cache2.deinit();
    const job2 = try tier.beginPoint(0, pos, 3, sink, s);
    defer job2.deinit();
    while (try job2.step(std.math.maxInt(u64))) {}
    try expectError(error.DiskCacheTokenMismatch, tier.endPoint(job2, &out_cache2, s));
    try testing.expect(tier.entries.items[0].poisoned);
}

test "DiskTier: record that fits the byte cap with its off-grid point held in RAM is persisted whole, not cut to the grid point" {
    try mlx.requireGpu();
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);
    var tier = try DiskTier.init(testing.allocator, io, base, "fp-held-fit", 0, 128);
    defer tier.deinit();
    tier.enableBackgroundWriter();
    tier.points_hold_state = true;
    tier.hold_stride = POINT_GRID;
    tier.held_cap_for_test = 64 << 20;

    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    var src = buildHybridEntries(s, 70.0, 80.0);
    defer freeHybridEntries(&src);
    const len: u32 = POINT_GRID + 640;
    var cps = [_]trunk.SSMCheckpoint{
        try trunk.captureSsmCheckpoint(testing.allocator, &src, POINT_GRID, s),
        try trunk.captureSsmCheckpoint(testing.allocator, &src, len, s),
    };
    defer for (&cps) |*cp| cp.deinit(testing.allocator);
    try testing.expect(tier.holdsPosition(len) and !tier.holdsPosition(POINT_GRID));
    const toks = try testing.allocator.alloc(u32, len);
    defer testing.allocator.free(toks);
    for (toks, 0..) |*t, i| t.* = @intCast(i + 31);
    // What goes to the volume: the record's rows and its grid point; the off-grid point stays in RAM.
    const on_volume = tier.entryBytesAt(cache.entries, len, cps[0..1], &.{}, 0);
    tier.max_bytes = on_volume + tier.pointFileBytes(&cps[1]) / 2;
    cache.step = len;
    try testing.expect(try tier.appendCommit(cache.entries, cache.step, cache.config, toks, false, &cps, s) != .skipped);
    tier.drainWriter();
    try testing.expectEqual(@as(usize, 1), tier.entries.items.len);
    const e = &tier.entries.items[0];
    try testing.expectEqual(len, e.kv_len);
    try testing.expect(tier.heldIndex(e.id, len) != null);
    try testing.expect(tier.budgetBytes() <= tier.max_bytes);
}

test "DiskTier: held spare point is not dropped for a per-entry point budget the volume never needed" {
    try mlx.requireGpu();
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);
    var tier = try DiskTier.init(testing.allocator, io, base, "fp-held-budget", 0, 128);
    defer tier.deinit();
    tier.enableBackgroundWriter();
    tier.points_hold_state = true;
    tier.hold_stride = POINT_GRID;
    tier.held_cap_for_test = 64 << 20;

    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    var src = buildHybridEntries(s, 90.0, 95.0);
    defer freeHybridEntries(&src);
    const spare: u32 = POINT_GRID + 128;
    const len: u32 = POINT_GRID + 640;
    var cps = [_]trunk.SSMCheckpoint{
        try trunk.captureSsmCheckpoint(testing.allocator, &src, POINT_GRID, s),
        try trunk.captureSsmCheckpoint(testing.allocator, &src, spare, s),
        try trunk.captureSsmCheckpoint(testing.allocator, &src, len, s),
    };
    defer for (&cps) |*cp| cp.deinit(testing.allocator);
    const toks = try testing.allocator.alloc(u32, len);
    defer testing.allocator.free(toks);
    for (toks, 0..) |*t, i| t.* = @intCast(i + 37);
    // Control: with no byte cap the same commit keeps the spare in RAM.
    {
        var free_tier = try DiskTier.init(testing.allocator, io, base, "fp-held-nocap", 0, 128);
        defer free_tier.deinit();
        free_tier.enableBackgroundWriter();
        free_tier.points_hold_state = true;
        free_tier.hold_stride = POINT_GRID;
        free_tier.held_cap_for_test = 64 << 20;
        cache.step = len;
        try testing.expect(try free_tier.appendCommit(cache.entries, cache.step, cache.config, toks, false, &cps, s) != .skipped);
        free_tier.drainWriter();
        try testing.expect(free_tier.heldIndex(free_tier.entries.items[0].id, spare) != null);
    }
    // Room for the rows and two point files: the grid point is the only one that goes to the volume.
    const two = [_]trunk.SSMCheckpoint{ cps[0], cps[2] };
    tier.max_bytes = tier.entryBytesAt(cache.entries, len, &two, &.{}, 0) + tier.pointFileBytes(&cps[1]) / 2;
    cache.step = len;
    try testing.expect(try tier.appendCommit(cache.entries, cache.step, cache.config, toks, false, &cps, s) != .skipped);
    tier.drainWriter();
    const e = &tier.entries.items[0];
    try testing.expectEqual(len, e.kv_len);
    try testing.expect(tier.heldIndex(e.id, len) != null);
    try testing.expect(tier.heldIndex(e.id, spare) != null);
}

test "DiskTier: write-through whose chunk point was released off the grid keeps its tip when the rest fits the cap" {
    try mlx.requireGpu();
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);
    var tier = try DiskTier.init(testing.allocator, io, base, "fp-released-fit", 0, 128);
    defer tier.deinit();
    tier.enableBackgroundWriter();
    tier.points_hold_state = true;

    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    var src = buildHybridEntries(s, 11.0, 12.0);
    defer freeHybridEntries(&src);
    const chunk_pt: u32 = 4096;
    const len: u32 = POINT_GRID + 640;
    var cps = [_]trunk.SSMCheckpoint{
        try trunk.captureSsmCheckpoint(testing.allocator, &src, chunk_pt, s),
        try trunk.captureSsmCheckpoint(testing.allocator, &src, POINT_GRID, s),
        try trunk.captureSsmCheckpoint(testing.allocator, &src, len, s),
    };
    defer for (&cps) |*cp| cp.deinit(testing.allocator);
    const toks = try testing.allocator.alloc(u32, len);
    defer testing.allocator.free(toks);
    for (toks, 0..) |*t, i| t.* = @intCast(i + 41);
    const written = [_]trunk.SSMCheckpoint{ cps[1], cps[2] };
    const need = tier.entryBytesAt(cache.entries, len, &written, &.{}, 0);
    tier.max_bytes = need + tier.pointFileBytes(&cps[0]) / 2;
    _ = @import("live_points.zig").releaseOffGrid(POINT_GRID, &cps, len);
    try testing.expect(cps[0].isReleased() and !cps[2].isReleased());
    cache.step = len;
    try testing.expect(try tier.appendCommit(cache.entries, cache.step, cache.config, toks, false, &cps, s) != .skipped);
    tier.drainWriter();
    const e = &tier.entries.items[0];
    try testing.expectEqual(len, e.kv_len);
    try testing.expect(std.mem.indexOfScalar(u32, e.ssm_positions, len) != null);
}

test "DiskTier: beginPoint returns error.RestoreBusy while active and endPoint returns error.RestoreIncomplete before all bytes are read" {
    try mlx.requireGpu();
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);
    var tier = try DiskTier.init(testing.allocator, io, base, "fp-restore-guards", 0, 128);
    defer tier.deinit();
    tier.points_hold_state = true;

    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    var src = buildHybridEntries(s, 7.0, 8.0);
    defer freeHybridEntries(&src);
    const len: u32 = 512;
    var cp = try trunk.captureSsmCheckpoint(testing.allocator, &src, len, s);
    defer cp.deinit(testing.allocator);
    var toks: [len]u32 = undefined;
    for (&toks, 0..) |*t, i| t.* = @intCast(i + 10);
    cache.step = len;
    try testing.expect(try tier.appendCommit(cache.entries, cache.step, cache.config, &toks, false, &.{cp}, s) != .skipped);

    const vt = @import("prefix_vfs_tensors.zig");
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const ScratchSink = struct {
        arena: std.mem.Allocator,
        fn dest(ctx: *anyopaque, _: usize, _: u8, _: usize, t_ptr: *const vt.Named, out_ptr: *?[*]u8, out_len: *usize) callconv(.c) @import("err_name.zig").CResult {
            const s_ptr: *@This() = @ptrCast(@alignCast(ctx));
            const t = t_ptr.*;
            var n: usize = switch (t.dtype) {
                .bool_, .uint8, .int8 => 1,
                .uint16, .int16, .float16, .bfloat16 => 2,
                .uint32, .int32, .float32 => 4,
                .uint64, .int64, .float64, .complex64 => 8,
            };
            for (t.shape) |d| n *= @intCast(d);
            const dst = s_ptr.arena.alloc(u8, n) catch |e| return .fail(e);
            out_ptr.* = dst.ptr;
            out_len.* = dst.len;
            return .success();
        }
    };
    var scratch: ScratchSink = .{ .arena = arena_state.allocator() };
    const sink: @import("kv_disk_restore.zig").PointSink = .{ .ctx = &scratch, .dest = ScratchSink.dest };

    const job = try tier.beginPoint(0, len, 3, sink, s);
    var job_live = true;
    defer if (job_live) job.deinit();

    // A second concurrent beginPoint must fail cleanly with error.RestoreBusy.
    try expectError(error.RestoreBusy, tier.beginPoint(0, len, 3, sink, s));

    // endPoint before draining all planned bytes must fail cleanly with error.RestoreIncomplete.
    try testing.expect(job.bytesLeft() > 0);
    var out_cache = try KVCache.init(testing.allocator, 3);
    defer out_cache.deinit();
    try expectError(error.RestoreIncomplete, tier.endPoint(job, &out_cache, s));

    // Once the active job is torn down, beginPoint succeeds again.
    job.deinit();
    job_live = false;
    const job2 = try tier.beginPoint(0, len, 3, sink, s);
    defer job2.deinit();
    while (try job2.step(std.math.maxInt(u64))) {}
    try tier.endPoint(job2, &out_cache, s);
}

test "R3S-01: loadSpecSnap declines spec_mtp with step > maxInt(c_int) instead of panicking" {
    const io = testing.io;
    const s = mlx.gpuStream();
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-r3s-spec-step", 0, 128);
    defer tier.deinit();

    const dir_abs = try std.fmt.allocPrint(testing.allocator, "{s}/e1", .{tier.root});
    defer testing.allocator.free(dir_abs);
    try tier.fs.mkdirp(dir_abs);

    const huge_step: u32 = @as(u32, std.math.maxInt(c_int)) + 1;
    var vals = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    const arr = try mlx.newData(&vals, &[_]c_int{ 1, 1, 1, 4 }, .float32);
    defer _ = mlx.mlx_array_free(arr);
    const safetensors = @import("safetensors.zig");
    var stamp_buf: [48]u8 = undefined;
    const stamp = try std.fmt.bufPrint(&stamp_buf, "0:{d}", .{huge_step});
    const spec_bytes = try safetensors.serialize(
        testing.allocator,
        &.{.{ .key = "m0.k", .arr = arr }},
        &.{.{ .key = "m.pos", .value = stamp }},
        s,
    );
    defer testing.allocator.free(spec_bytes);
    const spec_path = try std.fmt.allocPrint(testing.allocator, "{s}/spec.safetensors", .{dir_abs});
    defer testing.allocator.free(spec_path);
    _ = try tier.fs.saveSafetensorsBytesNow(spec_path, spec_bytes, .spec);

    const tokens = try testing.allocator.alloc(u32, 300);
    @memset(tokens, 5);
    try tier.entries.append(testing.allocator, .{
        .id = 1,
        .tokens = tokens,
        .kv_len = 300,
        .has_tools = false,
        .quant = kv_quant.KVQuantConfig.dense,
        .bytes = spec_bytes.len,
        .chunk_bytes = try testing.allocator.alloc(u64, 0),
        .ssm_positions = try testing.allocator.alloc(u32, 0),
        .ssm_bytes = try testing.allocator.alloc(u64, 0),
        .spec_bytes = spec_bytes.len,
        .spec_mtp = .{
            .base = 0,
            .step = huge_step,
            .layers = 1,
            .quant = kv_quant.KVQuantConfig.dense,
        },
        .last_used = 1,
    });

    try testing.expect(tier.loadSpecSnap(0,  1, kv_quant.KVQuantConfig.dense) == null);
}

test "R3S-02: joinGrownSegments rejects g00002 missing a growing tensor" {
    const io = testing.io;
    const s = mlx.gpuStream();
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tokens: [640]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);
    var cache = try KVCache.init(testing.allocator, 4);
    defer cache.deinit();
    try fillCache(&cache, s, 4, 640, 8, 0.0, .float32);

    var tier = try util.growTier(io, base, "fp-r3s-g2-missing", true, false);
    defer tier.deinit();
    try util.commitGrowPoints(&tier, &cache, &tokens, &.{ 256, 300 }, s);
    const id = tier.entries.items[0].id;

    // Replace g00002.safetensors with a valid safetensors file that omits l1.conv (keeping only l2.conv).
    const safetensors = @import("safetensors.zig");
    var dummy = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    const darr = try mlx.newData(&dummy, &[_]c_int{ 1, 4 }, .float32);
    defer _ = mlx.mlx_array_free(darr);
    const bad_seg = try safetensors.serialize(testing.allocator, &.{.{ .key = "l2.conv", .arr = darr }}, &.{}, s);
    defer testing.allocator.free(bad_seg);
    const g2_path = try std.fmt.allocPrint(testing.allocator, "{s}/e{d}/g00002.safetensors", .{ tier.root, id });
    defer testing.allocator.free(g2_path);
    tier.fs.deleteFile(g2_path);
    _ = try tier.fs.saveSafetensorsBytesNow(g2_path, bad_seg, .ssm);

    try expectError(error.DiskCacheCorruptSsm, tier.loadSsmFile(id, 300, 4));
}

test "R3S-02: joinGrownSegments rejects empty g00001 instead of returning only tail rows" {
    const io = testing.io;
    const s = mlx.gpuStream();
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tokens: [640]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);
    var cache = try KVCache.init(testing.allocator, 4);
    defer cache.deinit();
    try fillCache(&cache, s, 4, 640, 8, 0.0, .float32);

    var tier = try util.growTier(io, base, "fp-r3s-g1-empty", true, false);
    defer tier.deinit();
    try util.commitGrowPoints(&tier, &cache, &tokens, &.{ 128, 200 }, s);
    const id = tier.entries.items[0].id;

    // Replace g00001.safetensors with an empty valid safetensors file (0 tensors).
    const safetensors = @import("safetensors.zig");
    const empty_st = try safetensors.serialize(testing.allocator, &.{}, &.{}, s);
    defer testing.allocator.free(empty_st);
    const g1_path = try std.fmt.allocPrint(testing.allocator, "{s}/e{d}/g00001.safetensors", .{ tier.root, id });
    defer testing.allocator.free(g1_path);
    tier.fs.deleteFile(g1_path);
    _ = try tier.fs.saveSafetensorsBytesNow(g1_path, empty_st, .ssm);

    try expectError(error.DiskCacheCorruptSsm, tier.loadSsmFile(id, 200, 4));
}

test "R3S-03: restoreKvInto rejects cross-chunk dtype mismatch between c000000 and c000001" {
    const io = testing.io;
    const s = mlx.gpuStream();
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-r3s-dtype-chunk", 0, 128);
    defer tier.deinit();

    var cache = try KVCache.init(testing.allocator, 1);
    defer cache.deinit();
    try fillCache(&cache, s, 1, 512, 8, 1.0, .float32);
    var tokens: [512]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 13);
    _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, null, s);

    // Replace c000001.safetensors with matching shape [1, 1, 128, 8] but wrong dtype (.uint8 vs .float32).
    const safetensors = @import("safetensors.zig");
    var bad_bytes: [128 * 8]u8 = @splat(0x7f);
    const bad_k = try mlx.newData(&bad_bytes, &[_]c_int{ 1, 1, 128, 8 }, .uint8);
    defer _ = mlx.mlx_array_free(bad_k);
    const bad_v = try mlx.newData(&bad_bytes, &[_]c_int{ 1, 1, 128, 8 }, .uint8);
    defer _ = mlx.mlx_array_free(bad_v);
    const bad_st = try safetensors.serialize(
        testing.allocator,
        &.{ .{ .key = "l0.k", .arr = bad_k }, .{ .key = "l0.v", .arr = bad_v } },
        &.{},
        s,
    );
    defer testing.allocator.free(bad_st);
    const c1_path = try std.fmt.allocPrint(testing.allocator, "{s}/e{d}/c000001.safetensors", .{ tier.root, tier.entries.items[0].id });
    defer testing.allocator.free(c1_path);
    tier.fs.deleteFile(c1_path);
    _ = try tier.fs.saveSafetensorsBytesNow(c1_path, bad_st, .kv);

    var cache2 = try KVCache.init(testing.allocator, 1);
    defer cache2.deinit();
    try expectError(error.DiskCacheCorruptChunk, tier.restorePrefixInto(&cache2, 0, 512, s));
}

test "R3S-04: restoreKvInto rejects all-empty chunk files instead of installing uninitialized cache" {
    const io = testing.io;
    const s = mlx.gpuStream();
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-r3s-empty-chunk", 0, 128);
    defer tier.deinit();

    var cache = try KVCache.init(testing.allocator, 2);
    defer cache.deinit();
    try fillCache(&cache, s, 2, 512, 8, 1.0, .float32);
    var tokens: [512]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 11);
    _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, null, s);

    // Replace all 4 chunk files with valid empty safetensors files ({}, 0 tensors).
    const safetensors = @import("safetensors.zig");
    const empty_st = try safetensors.serialize(testing.allocator, &.{}, &.{}, s);
    defer testing.allocator.free(empty_st);
    const id = tier.entries.items[0].id;
    for (0..4) |ci| {
        const c_path = try std.fmt.allocPrint(testing.allocator, "{s}/e{d}/c{d:0>6}.safetensors", .{ tier.root, id, ci });
        defer testing.allocator.free(c_path);
        tier.fs.deleteFile(c_path);
        _ = try tier.fs.saveSafetensorsBytesNow(c_path, empty_st, .kv);
    }

    var cache2 = try KVCache.init(testing.allocator, 2);
    defer cache2.deinit();
    try expectError(error.DiskCacheCorruptChunk, tier.restorePrefixInto(&cache2, 0, 512, s));
}

test "kv_disk_restore: sym_i8 rejects wrong scale dtype and invalid packed width in sequential and parallel restore" {
    const io = testing.io;
    const s = mlx.gpuStream();
    const safetensors = @import("safetensors.zig");
    const restore_mod = @import("kv_disk_restore.zig");
    const quant = kv_quant.KVQuantConfig.symI8();

    // Case 1: valid packed u32 width (64 = 256/4), valid scale width (16 = 256/16), wrong scale dtype (.bfloat16 vs .float16).
    // Case 2: invalid packed u32 width (15, not divisible by group_size/4 = 4), valid dtypes.
    for ([_]struct { name: []const u8, k_w: c_int, sc_w: c_int, sc_dt: mlx.mlx_dtype }{
        .{ .name = "bad-scale-dtype", .k_w = 64, .sc_w = 16, .sc_dt = .bfloat16 },
        .{ .name = "bad-width-15", .k_w = 15, .sc_w = 4, .sc_dt = .float16 },
    }) |tc| {
        for ([_]bool{ true, false }) |force_seq| {
            var tmp = testing.tmpDir(.{ .iterate = true });
            defer tmp.cleanup();
            var buf: [512]u8 = undefined;
            const base = try tmpRoot(&tmp, io, &buf);
            var tier = try DiskTier.init(testing.allocator, io, base, tc.name, 0, 128);
            defer tier.deinit();

            var cache = try KVCache.initWithConfig(testing.allocator, 1, quant);
            defer cache.deinit();
            try fillCache(&cache, s, 1, 512, 256, 1.0, .bfloat16);
            var tokens: [512]u32 = undefined;
            for (&tokens, 0..) |*t, i| t.* = @intCast(i + 5);
            _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, null, s);
            try testing.expectEqual(@as(usize, 1), tier.entryCount());

            // Rewrite all 4 chunks with internally-consistent corrupt tensors.
            const id = tier.entries.items[0].id;
            const k_bytes = try testing.allocator.alloc(u32, @intCast(128 * tc.k_w));
            defer testing.allocator.free(k_bytes);
            @memset(k_bytes, 0x01010101);
            const sc_bytes = try testing.allocator.alloc(u16, @intCast(128 * tc.sc_w));
            defer testing.allocator.free(sc_bytes);
            @memset(sc_bytes, 0x3c00);
            const bad_k = try mlx.newData(k_bytes.ptr, &[_]c_int{ 1, 1, 128, tc.k_w }, .uint32);
            defer _ = mlx.mlx_array_free(bad_k);
            const bad_v = try mlx.newData(k_bytes.ptr, &[_]c_int{ 1, 1, 128, tc.k_w }, .uint32);
            defer _ = mlx.mlx_array_free(bad_v);
            const bad_ks = try mlx.newData(sc_bytes.ptr, &[_]c_int{ 1, 1, 128, tc.sc_w }, tc.sc_dt);
            defer _ = mlx.mlx_array_free(bad_ks);
            const bad_vs = try mlx.newData(sc_bytes.ptr, &[_]c_int{ 1, 1, 128, tc.sc_w }, tc.sc_dt);
            defer _ = mlx.mlx_array_free(bad_vs);
            const bad_st = try safetensors.serialize(
                testing.allocator,
                &.{
                    .{ .key = "l0.k", .arr = bad_k },
                    .{ .key = "l0.v", .arr = bad_v },
                    .{ .key = "l0.ks", .arr = bad_ks },
                    .{ .key = "l0.vs", .arr = bad_vs },
                },
                &.{},
                s,
            );
            defer testing.allocator.free(bad_st);
            for (0..4) |ci| {
                const c_path = try std.fmt.allocPrint(testing.allocator, "{s}/e{d}/c{d:0>6}.safetensors", .{ tier.root, id, ci });
                defer testing.allocator.free(c_path);
                tier.fs.deleteFile(c_path);
                _ = try tier.fs.saveSafetensorsBytesNow(c_path, bad_st, .kv);
            }

            const prev_seq = restore_mod.shared().test_force_sequential.swap(force_seq, .acq_rel);
            defer restore_mod.shared().test_force_sequential.store(prev_seq, .release);
            var cache2 = try KVCache.initWithConfig(testing.allocator, 1, quant);
            defer cache2.deinit();
            try expectError(error.DiskCacheCorruptChunk, tier.restorePrefixInto(&cache2, 0, 512, s));
        }
    }
}

test "kv_disk_restore: affine accepts fp16/fp32 scales+biases and rejects mismatched ks/kb dtype" {
    const io = testing.io;
    const s = mlx.gpuStream();
    const safetensors = @import("safetensors.zig");
    const restore_mod = @import("kv_disk_restore.zig");
    const quant = kv_quant.KVQuantConfig.affine(4);

    for ([_]struct { name: []const u8, ks_dt: mlx.mlx_dtype, kb_dt: mlx.mlx_dtype, ok: bool }{
        .{ .name = "aff-fp16", .ks_dt = .float16, .kb_dt = .float16, .ok = true },
        .{ .name = "aff-fp32", .ks_dt = .float32, .kb_dt = .float32, .ok = true },
        .{ .name = "aff-mismatch", .ks_dt = .float16, .kb_dt = .bfloat16, .ok = false },
    }) |tc| {
        for ([_]bool{ true, false }) |force_seq| {
            var tmp = testing.tmpDir(.{ .iterate = true });
            defer tmp.cleanup();
            var buf: [512]u8 = undefined;
            const base = try tmpRoot(&tmp, io, &buf);
            var tier = try DiskTier.init(testing.allocator, io, base, tc.name, 0, 128);
            defer tier.deinit();

            var cache = try KVCache.initWithConfig(testing.allocator, 1, quant);
            defer cache.deinit();
            try fillCache(&cache, s, 1, 512, 64, 1.0, .bfloat16);
            var tokens: [512]u32 = undefined;
            for (&tokens, 0..) |*t, i| t.* = @intCast(i + 9);
            _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, null, s);
            try testing.expectEqual(@as(usize, 1), tier.entryCount());

            const id = tier.entries.items[0].id;
            const k_words = try testing.allocator.alloc(u32, 128 * 8);
            defer testing.allocator.free(k_words);
            @memset(k_words, 0x01010101);
            const k_arr = try mlx.newData(k_words.ptr, &[_]c_int{ 1, 1, 128, 8 }, .uint32);
            defer _ = mlx.mlx_array_free(k_arr);
            const sc_f32: [128]f32 = @splat(1.0);
            const sc_u16: [128]u16 = @splat(0x3c00);
            const ks_arr = if (tc.ks_dt == .float32)
                try mlx.newData(&sc_f32, &[_]c_int{ 1, 1, 128, 1 }, .float32)
            else
                try mlx.newData(&sc_u16, &[_]c_int{ 1, 1, 128, 1 }, tc.ks_dt);
            defer _ = mlx.mlx_array_free(ks_arr);
            const kb_arr = if (tc.kb_dt == .float32)
                try mlx.newData(&sc_f32, &[_]c_int{ 1, 1, 128, 1 }, .float32)
            else
                try mlx.newData(&sc_u16, &[_]c_int{ 1, 1, 128, 1 }, tc.kb_dt);
            defer _ = mlx.mlx_array_free(kb_arr);
            const st = try safetensors.serialize(
                testing.allocator,
                &.{
                    .{ .key = "l0.k", .arr = k_arr },
                    .{ .key = "l0.v", .arr = k_arr },
                    .{ .key = "l0.ks", .arr = ks_arr },
                    .{ .key = "l0.kb", .arr = kb_arr },
                    .{ .key = "l0.vs", .arr = ks_arr },
                    .{ .key = "l0.vb", .arr = kb_arr },
                },
                &.{},
                s,
            );
            defer testing.allocator.free(st);
            for (0..4) |ci| {
                const c_path = try std.fmt.allocPrint(testing.allocator, "{s}/e{d}/c{d:0>6}.safetensors", .{ tier.root, id, ci });
                defer testing.allocator.free(c_path);
                tier.fs.deleteFile(c_path);
                _ = try tier.fs.saveSafetensorsBytesNow(c_path, st, .kv);
            }

            const prev_seq = restore_mod.shared().test_force_sequential.swap(force_seq, .acq_rel);
            defer restore_mod.shared().test_force_sequential.store(prev_seq, .release);
            var cache2 = try KVCache.initWithConfig(testing.allocator, 1, quant);
            defer cache2.deinit();
            if (tc.ok) {
                if (force_seq) {
                    try tier.restorePrefixInto(&cache2, 0, 512, s);
                } else {
                    // Parallel restore requires engine stream; sequential path covers allocation.
                    const was_eng = mlx.engine.isEnabled();
                    if (!was_eng) {
                        try tier.restorePrefixInto(&cache2, 0, 512, s);
                    } else {
                        try tier.restorePrefixInto(&cache2, 0, 512, mlx.engine.stream());
                    }
                }
                try testing.expectEqual(@as(usize, 512), cache2.step);
            } else {
                try expectError(error.DiskCacheCorruptChunk, tier.restorePrefixInto(&cache2, 0, 512, s));
            }
        }
    }
}

test "kv_disk_restore: loadSpecSnapFromFs rejects corrupt spec.safetensors under sym_i8" {
    const io = testing.io;
    const s = mlx.gpuStream();
    const safetensors = @import("safetensors.zig");
    const restore_mod = @import("kv_disk_restore.zig");
    const quant = kv_quant.KVQuantConfig.symI8();

    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);
    var tier = try DiskTier.init(testing.allocator, io, base, "spec-corrupt-sym-i8", 0, 128);
    defer tier.deinit();

    const dir = try std.fmt.allocPrint(testing.allocator, "{s}/e1", .{tier.root});
    defer testing.allocator.free(dir);
    try tier.fs.mkdirp(dir);

    const k_words = try testing.allocator.alloc(u32, 4 * 64);
    defer testing.allocator.free(k_words);
    @memset(k_words, 0x01010101);
    const k_arr = try mlx.newData(k_words.ptr, &[_]c_int{ 1, 1, 4, 64 }, .uint32);
    defer _ = mlx.mlx_array_free(k_arr);
    const sc_u16 = try testing.allocator.alloc(u16, 4 * 16);
    defer testing.allocator.free(sc_u16);
    @memset(sc_u16, 0x3c00);
    // Corrupt scale dtype: .bfloat16 instead of .float16 for sym_i8.
    const bad_sc = try mlx.newData(sc_u16.ptr, &[_]c_int{ 1, 1, 4, 16 }, .bfloat16);
    defer _ = mlx.mlx_array_free(bad_sc);
    const st = try safetensors.serialize(
        testing.allocator,
        &.{
            .{ .key = "m0.k", .arr = k_arr },
            .{ .key = "m0.v", .arr = k_arr },
            .{ .key = "m0.ks", .arr = bad_sc },
            .{ .key = "m0.vs", .arr = bad_sc },
        },
        &.{.{ .key = "m.pos", .value = "0:4" }},
        s,
    );
    defer testing.allocator.free(st);
    const spec_path = try std.fmt.allocPrint(testing.allocator, "{s}/e1/spec.safetensors", .{tier.root});
    defer testing.allocator.free(spec_path);
    _ = try tier.fs.saveSafetensorsBytesNow(spec_path, st, .kv);

    const entry: IndexEntry = .{
        .id = 1,
        .tokens = &.{},
        .kv_len = 0,
        .has_tools = false,
        .quant = quant,
        .bytes = 0,
        .chunk_bytes = &.{},
        .ssm_positions = &.{},
        .ssm_bytes = &.{},
        .last_used = 0,
        .spec_mtp = .{
            .base = 0,
            .step = 4,
            .layers = 1,
            .quant = quant,
        },
    };
    const got = restore_mod.loadSpecSnapFromFs(testing.allocator, &tier.fs, tier.root, s, &entry, 1, quant, false);
    if (got) |snap| {
        var sp = snap;
        sp.snap.deinit();
        return error.TestExpectedNull;
    }
}

test "C1: DiskTier bestMatchEntries and restorePrefixInto hit 100% across has_tools toggle" {
    const io = testing.io;
    const s = mlx.gpuStream();
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-c1-tools-toggle", 0, 128);
    defer tier.deinit();

    var cache = try KVCache.init(testing.allocator, 2);
    defer cache.deinit();
    try fillCache(&cache, s, 2, 512, 8, 1.5, .float32);
    var tokens: [512]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 33);
    // Commit with has_tools = true
    _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, true, null, s);

    // Follow-up queries toggling has_tools false/true must achieve 100% hit rate (39/39) and exact KV restore.
    var follow: [544]u32 = undefined;
    @memcpy(follow[0..512], &tokens);
    for (follow[512..], 0..) |*t, i| t.* = @intCast(9000 + i);
    var hits: usize = 0;
    for (0..39) |turn| {
        const want_tools = (turn % 2) == 1;
        if (tier.bestMatch(&follow, want_tools, cache.config, .{})) |m| {
            try testing.expectEqual(@as(u32, 512), m.usable);
            hits += 1;
        }
    }
    try testing.expectEqual(@as(usize, 39), hits);

    var restored = try KVCache.init(testing.allocator, 2);
    defer restored.deinit();
    const m = tier.bestMatch(&follow, false, cache.config, .{}).?;
    try tier.restorePrefixInto(&restored, m.idx, m.usable, s);
    try testing.expectEqual(@as(usize, 512), restored.step);
}

test "C2: DiskTier restoreCheckpointIntoWithAlt accepts alternate cross-dspark layer count and rejects mismatches" {
    const io = testing.io;
    const s = mlx.gpuStream();
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);
    var tier = try DiskTier.init(testing.allocator, io, base, "fp-c2-alt-layers", 0, 128);
    defer tier.deinit();

    // Persist a 6-layer SSM checkpoint (e.g. dspark ON: 4 trunk + 2 mtp stage layers).
    var cache = try KVCache.init(testing.allocator, 1);
    defer cache.deinit();
    try fillCache(&cache, s, 1, 512, 8, 1.0, .float32);

    const cp_layers = try testing.allocator.alloc(trunk.SSMCacheEntrySnapshot, 6);
    for (cp_layers) |*l| l.* = .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = true };
    var cp_in: trunk.SSMCheckpoint = .{ .pos = 512, .layers = cp_layers };
    defer cp_in.deinit(testing.allocator);
    for (cp_layers, 0..) |*l, i| {
        const val: f32 = @floatFromInt(i + 1);
        const scalar = mlx.mlx_array_new_float(val);
        defer _ = mlx.mlx_array_free(scalar);
        try mlx.check(mlx.mlx_full(&l.conv_state, &[_]c_int{ 2, 4 }, 2, scalar, .float32, s));
        try mlx.check(mlx.mlx_array_eval(l.conv_state));
    }
    const cps = [_]trunk.SSMCheckpoint{cp_in};
    var tokens: [512]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 10);
    _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, &cps, s);
    try testing.expectEqual(@as(usize, 1), tier.entries.items.len);

    var restored = try KVCache.init(testing.allocator, 1);
    defer restored.deinit();

    // Strict restoreCheckpointInto with n_layers=4 rejects 6-layer file.
    try expectError(error.DiskCacheSsmLayerMismatch, tier.restoreCheckpointInto(&restored, 0, 512, 4, s));

    // restoreCheckpointIntoWithAlt(n_layers=4, alt_n_layers=6) succeeds with all 6 recorded layers intact!
    var got = try tier.restoreCheckpointIntoWithAlt(&restored, 0, 512, 4, 6, s);
    defer got.deinit(testing.allocator);
    try testing.expectEqual(@as(usize, 6), got.layers.len);
    try testing.expectEqual(@as(usize, 512), got.pos);
    try testing.expectEqual(@as(usize, 512), restored.step);

    // Unrelated alt_n_layers (e.g. 8) still fails cleanly with DiskCacheSsmLayerMismatch.
    try expectError(error.DiskCacheSsmLayerMismatch, tier.restoreCheckpointIntoWithAlt(&restored, 0, 512, 4, 8, s));
}

fn expectKvCachesBitExact(a: *const KVCache, b: *const KVCache, s: mlx.mlx_stream) !void {
    const safetensors = @import("safetensors.zig");
    try testing.expectEqual(a.step, b.step);
    try testing.expectEqual(a.entries.len, b.entries.len);
    const scope = if (mlx.engine.isStream(s)) mlx.engine.enter(s) else null;
    defer if (scope) |sc| sc.end();

    for (a.entries, b.entries) |*ea, *eb| {
        try testing.expectEqual(ea.initialized, eb.initialized);
        try testing.expectEqual(ea.offset, eb.offset);
        if (!ea.initialized) continue;
        const sa = [_]mlx.mlx_array{ ea.keys.array, ea.values.array, ea.keys_scales.array, ea.keys_biases.array, ea.values_scales.array, ea.values_biases.array };
        const sb = [_]mlx.mlx_array{ eb.keys.array, eb.values.array, eb.keys_scales.array, eb.keys_biases.array, eb.values_scales.array, eb.values_biases.array };
        const n_slots: usize = if (a.config.scheme == .off) 2 else 6;
        for (sa[0..n_slots], sb[0..n_slots]) |arr_a, arr_b| {
            try testing.expectEqual(mlx.mlx_array_dtype(arr_a), mlx.mlx_array_dtype(arr_b));
            const shape_a = mlx.getShape(arr_a);
            const shape_b = mlx.getShape(arr_b);
            try testing.expectEqualSlices(c_int, shape_a, shape_b);
            var ca = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(ca);
            var cb = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(cb);
            try mlx.check(mlx.mlx_contiguous(&ca, arr_a, false, s));
            try mlx.check(mlx.mlx_contiguous(&cb, arr_b, false, s));
            try mlx.check(mlx.mlx_array_eval(ca));
            try mlx.check(mlx.mlx_array_eval(cb));
            const ba = safetensors.bytesOf(ca) orelse return error.TestExpectedEqual;
            const bb = safetensors.bytesOf(cb) orelse return error.TestExpectedEqual;
            try testing.expectEqualSlices(u8, ba, bb);
        }
    }
}

test "kv_disk_restore: parallel direct-pread matches sequential restore bit-for-bit across dense, quantized, partial-chunk, EMFILE fallback, and Cooler" {
    try mlx.requireGpu();
    const kv_disk_restore = @import("kv_disk_restore.zig");
    const io = testing.io;
    const s = mlx.gpuStream();

    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    // 1. Dense multi-chunk (6 chunks x 128 = 768 tokens, 3 layers, 4 heads, dim 32).
    {
        var tier = try DiskTier.init(testing.allocator, io, base, "fp-par-dense", 0, 128);
        defer tier.deinit();

        var src = try KVCache.init(testing.allocator, 3);
        defer src.deinit();
        src.bound(768);
        // Fill with distinct per-token, per-head values across 768 tokens.
        for (0..3) |li| {
            var k_vals = try testing.allocator.alloc(f32, 4 * 768 * 32);
            defer testing.allocator.free(k_vals);
            var v_vals = try testing.allocator.alloc(f32, 4 * 768 * 32);
            defer testing.allocator.free(v_vals);
            for (0..4) |h| {
                for (0..768) |t| {
                    for (0..32) |d| {
                        const idx = (h * 768 + t) * 32 + d;
                        k_vals[idx] = @floatFromInt(li * 100000 + h * 10000 + t * 32 + d);
                        v_vals[idx] = -@as(f32, @floatFromInt(li * 50000 + h * 7000 + t * 17 + d + 1));
                    }
                }
            }
            const ka = try mlx.newData(k_vals.ptr, &.{ 1, 4, 768, 32 }, .float32);
            defer _ = mlx.mlx_array_free(ka);
            const va = try mlx.newData(v_vals.ptr, &.{ 1, 4, 768, 32 }, .float32);
            defer _ = mlx.mlx_array_free(va);
            var view = try src.update(@intCast(li), ka, va, s, 0);
            view.deinit();
        }
        src.step = 768;
        var tokens: [768]u32 = undefined;
        for (&tokens, 0..) |*tk, i| tk.* = @intCast(100 + i);
        _ = try tier.appendCommit(src.entries, src.step, src.config, &tokens, false, null, s);

        // Full (768) and partial mid-chunk (600) restores: parallel vs sequential bit-exact parity.
        for ([_]u32{ 768, 600 }) |limit| {
            const waves_before = kv_disk_restore.shared().parallel_restore_stats.waves.load(.monotonic);
            const nocache_before = kv_disk_restore.shared().parallel_restore_stats.nocache_fds.load(.monotonic);
            const rdahead_before = kv_disk_restore.shared().parallel_restore_stats.readahead_off_fds.load(.monotonic);

            var par_cache = try KVCache.init(testing.allocator, 3);
            defer par_cache.deinit();
            kv_disk_restore.setForceSequentialForTest(false);
            try tier.restorePrefixInto(&par_cache, 0, limit, s);

            try testing.expectEqual(waves_before + 1, kv_disk_restore.shared().parallel_restore_stats.waves.load(.monotonic));
            try testing.expect(kv_disk_restore.shared().parallel_restore_stats.nocache_fds.load(.monotonic) > nocache_before);
            try testing.expect(kv_disk_restore.shared().parallel_restore_stats.readahead_off_fds.load(.monotonic) > rdahead_before);

            var seq_cache = try KVCache.init(testing.allocator, 3);
            defer seq_cache.deinit();
            kv_disk_restore.setForceSequentialForTest(true);
            defer kv_disk_restore.setForceSequentialForTest(false);
            try tier.restorePrefixInto(&seq_cache, 0, limit, s);

            try expectKvCachesBitExact(&seq_cache, &par_cache, s);
        }

        // Synthetic EMFILE in parallel wave -> clean 1-FD sequential fallback with bit-exact output.
        {
            const emfile_before = kv_disk_restore.shared().parallel_restore_stats.emfile_fallbacks.load(.monotonic);
            var emfile_cache = try KVCache.init(testing.allocator, 3);
            defer emfile_cache.deinit();
            kv_disk_restore.setForceEmfileForTest(true);
            defer kv_disk_restore.setForceEmfileForTest(false);
            try tier.restorePrefixInto(&emfile_cache, 0, 600, s);
            try testing.expectEqual(emfile_before + 1, kv_disk_restore.shared().parallel_restore_stats.emfile_fallbacks.load(.monotonic));

            var seq_cache = try KVCache.init(testing.allocator, 3);
            defer seq_cache.deinit();
            kv_disk_restore.setForceSequentialForTest(true);
            defer kv_disk_restore.setForceSequentialForTest(false);
            try tier.restorePrefixInto(&seq_cache, 0, 600, s);
            try expectKvCachesBitExact(&seq_cache, &emfile_cache, s);
        }

        // Cooler stream: parallel direct-pread writes directly into Cooler Metal buffers bit-identically.
        {
            const was_enabled = mlx.engine.enabled;
            mlx.engine.enable();
            defer @import("test_support.zig").restoreEngine(was_enabled);
            const cs = mlx.engine.stream();
            const sc = mlx.engine.enter(cs);
            defer sc.end();
            tier.arrays_on = cs;
            defer tier.arrays_on = null;

            var par_cooler = try KVCache.init(testing.allocator, 3);
            defer par_cooler.deinit();
            kv_disk_restore.setForceSequentialForTest(false);
            try tier.restorePrefixInto(&par_cooler, 0, 600, cs);
            try testing.expect(mlx.engine.isOurs(par_cooler.entries[0].keys.array));

            var seq_cooler = try KVCache.init(testing.allocator, 3);
            defer seq_cooler.deinit();
            kv_disk_restore.setForceSequentialForTest(true);
            defer kv_disk_restore.setForceSequentialForTest(false);
            try tier.restorePrefixInto(&seq_cooler, 0, 600, cs);

            try expectKvCachesBitExact(&seq_cooler, &par_cooler, cs);
        }
    }

    // 2. Quantized (q8: k, v, ks, kb, vs, vb) multi-chunk partial restore bit-exact parity.
    {
        const qcfg: kv_quant.KVQuantConfig = .{ .scheme = .affine, .bits = 8, .group_size = 64 };
        var tier = try DiskTier.init(testing.allocator, io, base, "fp-par-quant", 0, 128);
        defer tier.deinit();

        var src = try KVCache.initWithConfig(testing.allocator, 2, qcfg);
        defer src.deinit();
        try fillCache(&src, s, 2, 512, 64, 2.5, .bfloat16);
        var tokens: [512]u32 = undefined;
        for (&tokens, 0..) |*tk, i| tk.* = @intCast(500 + i);
        _ = try tier.appendCommit(src.entries, src.step, src.config, &tokens, false, null, s);

        var par_q = try KVCache.initWithConfig(testing.allocator, 2, qcfg);
        defer par_q.deinit();
        kv_disk_restore.setForceSequentialForTest(false);
        try tier.restorePrefixInto(&par_q, 0, 420, s);

        var seq_q = try KVCache.initWithConfig(testing.allocator, 2, qcfg);
        defer seq_q.deinit();
        kv_disk_restore.setForceSequentialForTest(true);
        defer kv_disk_restore.setForceSequentialForTest(false);
        try tier.restorePrefixInto(&seq_q, 0, 420, s);

        try expectKvCachesBitExact(&seq_q, &par_q, s);
    }
}

test "kv_disk_restore: parallel direct-pread refuses symlinks via O_NOFOLLOW and detects Phase 2 bit-rot without mutating cache" {
    try mlx.requireGpu();
    const kv_disk_restore = @import("kv_disk_restore.zig");
    const io = testing.io;
    const s = mlx.gpuStream();

    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    // 1. Phase 2 XXH3 bit-rot detection leaves target cache untouched.
    {
        var tier = try DiskTier.init(testing.allocator, io, base, "fp-par-rot", 0, 128);
        defer tier.deinit();
        var src = try KVCache.init(testing.allocator, 2);
        defer src.deinit();
        try fillCache(&src, s, 2, 512, 8, 1.0, .float32);
        var tokens: [512]u32 = undefined;
        for (&tokens, 0..) |*tk, i| tk.* = @intCast(700 + i);
        _ = try tier.appendCommit(src.entries, src.step, src.config, &tokens, false, null, s);

        const c2_path = try std.fmt.allocPrint(testing.allocator, "{s}/e{d}/c000002.safetensors", .{ tier.root, tier.entries.items[0].id });
        defer testing.allocator.free(c2_path);
        try kv_disk_fs.testFlipTensorByte(&tier.fs, c2_path);
        kv_disk_fs.testClearVerified(&tier.fs);

        var bad_cache = try KVCache.init(testing.allocator, 2);
        defer bad_cache.deinit();
        try expectError(error.TensorError, tier.restorePrefixInto(&bad_cache, 0, 512, s));
        try testing.expectEqual(@as(usize, 0), bad_cache.step);
        try testing.expect(!bad_cache.entries[0].initialized);
    }

    // 2. O_NOFOLLOW symlink rejection on pack file and packs directory.
    {
        var tier = try DiskTier.init(testing.allocator, io, base, "fp-par-symlink", 0, 128);
        defer tier.deinit();
        var src = try KVCache.init(testing.allocator, 2);
        defer src.deinit();
        try fillCache(&src, s, 2, 512, 8, 1.0, .float32);
        var tokens: [512]u32 = undefined;
        for (&tokens, 0..) |*tk, i| tk.* = @intCast(900 + i);
        _ = try tier.appendCommit(src.entries, src.step, src.config, &tokens, false, null, s);

        // Replace `<root>/v/packs/0.pack` with a symlink to a real copy of its bytes.
        var pdir = try tier.fs.vfs.vdir.openDir(io, "packs", .{ .follow_symlinks = false });
        defer pdir.close(io);
        try pdir.rename("0.pack", pdir, "0.pack.real", io);
        try pdir.symLink(io, "0.pack.real", "0.pack", .{});

        const rej_before = kv_disk_restore.shared().parallel_restore_stats.symlink_rejections.load(.monotonic);
        try expectError(error.SymlinkRejected, kv_disk_restore.openPackNoFollowNoCache(tier.fs.vfs.vdir.handle, 0));
        try testing.expectEqual(rej_before + 1, kv_disk_restore.shared().parallel_restore_stats.symlink_rejections.load(.monotonic));

        var sym_cache = try KVCache.init(testing.allocator, 2);
        defer sym_cache.deinit();
        try expectError(error.TensorError, tier.restorePrefixInto(&sym_cache, 0, 512, s));
        try testing.expectEqual(@as(usize, 0), sym_cache.step);
        try testing.expect(!sym_cache.entries[0].initialized);
        try testing.expect(kv_disk_restore.shared().parallel_restore_stats.symlink_rejections.load(.monotonic) >= rej_before + 2);

        // Also verify symlinked `packs/` directory is rejected via O_NOFOLLOW.
        try tier.fs.vfs.vdir.rename("packs", tier.fs.vfs.vdir, "packs.real", io);
        try tier.fs.vfs.vdir.symLink(io, "packs.real", "packs", .{ .is_directory = true });
        const rej_dir = kv_disk_restore.shared().parallel_restore_stats.symlink_rejections.load(.monotonic);
        try expectError(error.SymlinkRejected, kv_disk_restore.openPackNoFollowNoCache(tier.fs.vfs.vdir.handle, 0));
        try testing.expectEqual(rej_dir + 1, kv_disk_restore.shared().parallel_restore_stats.symlink_rejections.load(.monotonic));
    }
}

test "kv_disk_restore: layer-0 uint8 row markers are checkpoint-only and reject hybrid, KV-prefix, orphan, or malformed chunks" {
    try mlx.requireGpu();
    const io = testing.io;
    const s = mlx.gpuStream();
    const safetensors = @import("safetensors.zig");
    const restore_mod = @import("kv_disk_restore.zig");
    const mlx_pages = @import("tensor_pages.zig");

    var tokens: [512]u32 = undefined;
    for (&tokens, 0..) |*tk, i| tk.* = @intCast(50 + i);

    const buildMarkerCache = struct {
        fn make(n_layers: u32, quant: kv_quant.KVQuantConfig, stream: mlx.mlx_stream) !KVCache {
            var cache = try KVCache.initWithConfig(testing.allocator, n_layers, quant);
            errdefer cache.deinit();
            const e = &cache.entries[0];
            const slots = if (quant.scheme == .sym_i8)
                [_]*mlx_pages.InPlace{ &e.keys, &e.values, &e.keys_scales, &e.values_scales, &e.keys_biases, &e.values_biases }
            else
                [_]*mlx_pages.InPlace{ &e.keys, &e.values, &e.keys_scales, &e.keys_biases, &e.values_scales, &e.values_biases };
            for (slots[0..quant.bufferCount()]) |slot| {
                const zeros = blk: {
                    var z = mlx.mlx_array_new();
                    errdefer _ = mlx.mlx_array_free(z);
                    try mlx.check(mlx.mlx_zeros(&z, &[_]c_int{ 1, 1, 512, 1 }, 4, .uint8, stream));
                    break :blk z;
                };
                slot.* = mlx_pages.InPlace.adopt(zeros, .paged);
                try mlx.check(mlx.mlx_array_eval(slot.array));
            }
            e.offset = 512;
            e.initialized = true;
            cache.step = 512;
            return cache;
        }
    }.make;

    // 1. Uniform layer-0 [1,1,n,1] uint8 row markers succeed ONLY on checkpoint-only restores
    //    (`restoreCheckpointInto` with SSM checkpoints) across dense/sym_i8/affine in both sequential and parallel
    //    paths. Standard KV (`restorePrefixInto`) and hybrid real-KV+SSM restores (`restoreIntoHybrid`,
    //    `restoreIntoKda`) MUST reject layer-0 uint8 marker chunks even when SSM checkpoints exist!
    for ([_]kv_quant.KVQuantConfig{ kv_quant.KVQuantConfig.dense, kv_quant.KVQuantConfig.symI8(), kv_quant.KVQuantConfig.affine(4) }) |quant| {
        for ([_]bool{ true, false }) |has_ssm| {
            for ([_]bool{ true, false }) |force_seq| {
                var tmp = testing.tmpDir(.{ .iterate = true });
                defer tmp.cleanup();
                var buf: [512]u8 = undefined;
                const base = try tmpRoot(&tmp, io, &buf);
                var tier = try DiskTier.init(testing.allocator, io, base, "row-markers", 0, 128);
                defer tier.deinit();

                var cache = try buildMarkerCache(2, quant, s);
                defer cache.deinit();
                var ssm_src = buildHybridEntries(s, 1.0, 2.0);
                defer freeHybridEntries(&ssm_src);
                var cps = [1]trunk.SSMCheckpoint{try trunk.captureSsmCheckpoint(testing.allocator, &ssm_src, 512, s)};
                defer cps[0].deinit(testing.allocator);

                _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, if (has_ssm) &cps else null, s);
                try testing.expectEqual(@as(usize, 1), tier.entryCount());

                const prev_seq = restore_mod.shared().test_force_sequential.swap(force_seq, .acq_rel);
                defer restore_mod.shared().test_force_sequential.store(prev_seq, .release);

                // Standard KV restorePrefixInto must ALWAYS reject uint8 markers (even if has_ssm).
                {
                    var dst = try KVCache.initWithConfig(testing.allocator, 2, quant);
                    defer dst.deinit();
                    try expectError(error.DiskCacheCorruptChunk, tier.restorePrefixInto(&dst, 0, 512, s));
                    try testing.expectEqual(@as(usize, 0), dst.step);
                }

                if (has_ssm) {
                    // Hybrid Qwen4/KDA paths have real attention KV alongside SSM and must NEVER accept uint8 markers.
                    {
                        var dst = try KVCache.initWithConfig(testing.allocator, 2, quant);
                        defer dst.deinit();
                        var ssm_dst = [3]trunk.SSMCacheEntry{
                            .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
                            .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
                            .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
                        };
                        defer freeHybridEntries(&ssm_dst);
                        try expectError(error.DiskCacheCorruptChunk, tier.restoreIntoHybrid(&dst, &ssm_dst, 0, 512, s));
                        try testing.expectEqual(@as(usize, 0), dst.step);
                        try testing.expect(!dst.entries[0].initialized);
                        try testing.expect(!ssm_dst[0].initialized);
                    }
                    {
                        var dst = try KVCache.initWithConfig(testing.allocator, 2, quant);
                        defer dst.deinit();
                        var ssm_dst = [3]trunk.SSMCacheEntry{
                            .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
                            .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
                            .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
                        };
                        defer freeHybridEntries(&ssm_dst);
                        try expectError(error.DiskCacheCorruptChunk, tier.restoreIntoKda(&dst, &ssm_dst, 0, 512, s));
                        try testing.expectEqual(@as(usize, 0), dst.step);
                        try testing.expect(!dst.entries[0].initialized);
                        try testing.expect(!ssm_dst[0].initialized);
                    }
                    // Checkpoint-only restore (DSv4.1 / Mistral5 state-only cache) accepts uniform layer-0 markers.
                    {
                        var dst = try KVCache.initWithConfig(testing.allocator, 2, quant);
                        defer dst.deinit();
                        var got = try tier.restoreCheckpointInto(&dst, 0, 512, ssm_src.len, s);
                        defer got.deinit(testing.allocator);
                        try testing.expectEqual(@as(usize, 512), dst.step);
                        try testing.expect(dst.entries[0].initialized);
                        try testing.expect(!dst.entries[1].initialized);
                    }
                }
            }
        }
    }

    // 2. Malformed marker chunks (bad width=2, mixed dtype on l0, real l1 layer alongside l0 marker,
    //    orphan l1.v without l1.k, extra tensor beyond n_layers, or orphan sym_i8 scale) must be rejected
    //    even on checkpoint-only `restoreCheckpointInto`, in both sequential and parallel paths.
    const BadCase = enum { bad_width, mixed_l0, multi_layer, orphan_l1_v, extra_beyond_layers, orphan_sym_i8_scale };
    for ([_]BadCase{ .bad_width, .mixed_l0, .multi_layer, .orphan_l1_v, .extra_beyond_layers, .orphan_sym_i8_scale }) |case| {
        const quant = if (case == .orphan_sym_i8_scale) kv_quant.KVQuantConfig.symI8() else kv_quant.KVQuantConfig.dense;
        for ([_]bool{ true, false }) |force_seq| {
            var tmp = testing.tmpDir(.{ .iterate = true });
            defer tmp.cleanup();
            var buf: [512]u8 = undefined;
            const base = try tmpRoot(&tmp, io, &buf);
            var tier = try DiskTier.init(testing.allocator, io, base, "row-markers-bad", 0, 128);
            defer tier.deinit();

            var cache = try buildMarkerCache(2, quant, s);
            defer cache.deinit();
            var ssm_src = buildHybridEntries(s, 1.0, 2.0);
            defer freeHybridEntries(&ssm_src);
            var cps = [1]trunk.SSMCheckpoint{try trunk.captureSsmCheckpoint(testing.allocator, &ssm_src, 512, s)};
            defer cps[0].deinit(testing.allocator);
            _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, &cps, s);
            const id = tier.entries.items[0].id;

            const u8_1 = try testing.allocator.alloc(u8, 128);
            defer testing.allocator.free(u8_1);
            @memset(u8_1, 0);
            const u8_2 = try testing.allocator.alloc(u8, 256);
            defer testing.allocator.free(u8_2);
            @memset(u8_2, 0);
            const f32_1 = try testing.allocator.alloc(f32, 128);
            defer testing.allocator.free(f32_1);
            @memset(f32_1, 0);
            const f16_1 = try testing.allocator.alloc(u16, 128);
            defer testing.allocator.free(f16_1);
            @memset(f16_1, 0);

            const m1 = try mlx.newData(u8_1.ptr, &[_]c_int{ 1, 1, 128, 1 }, .uint8);
            defer _ = mlx.mlx_array_free(m1);
            const m2 = try mlx.newData(u8_2.ptr, &[_]c_int{ 1, 1, 128, 2 }, .uint8);
            defer _ = mlx.mlx_array_free(m2);
            const f1 = try mlx.newData(f32_1.ptr, &[_]c_int{ 1, 1, 128, 1 }, .float32);
            defer _ = mlx.mlx_array_free(f1);
            const h1 = try mlx.newData(f16_1.ptr, &[_]c_int{ 1, 1, 128, 1 }, .float16);
            defer _ = mlx.mlx_array_free(h1);

            const entries_slice: []const safetensors.Tensor = switch (case) {
                .bad_width => &.{ .{ .key = "l0.k", .arr = m2 }, .{ .key = "l0.v", .arr = m2 } },
                .mixed_l0 => &.{ .{ .key = "l0.k", .arr = m1 }, .{ .key = "l0.v", .arr = f1 } },
                .multi_layer => &.{ .{ .key = "l0.k", .arr = m1 }, .{ .key = "l0.v", .arr = m1 }, .{ .key = "l1.k", .arr = f1 }, .{ .key = "l1.v", .arr = f1 } },
                .orphan_l1_v => &.{ .{ .key = "l0.k", .arr = m1 }, .{ .key = "l0.v", .arr = m1 }, .{ .key = "l1.v", .arr = f1 } },
                .extra_beyond_layers => &.{ .{ .key = "l0.k", .arr = m1 }, .{ .key = "l0.v", .arr = m1 }, .{ .key = "l5.k", .arr = f1 } },
                .orphan_sym_i8_scale => &.{ .{ .key = "l0.k", .arr = m1 }, .{ .key = "l0.v", .arr = m1 }, .{ .key = "l0.ks", .arr = m1 }, .{ .key = "l0.vs", .arr = m1 }, .{ .key = "l1.ks", .arr = h1 } },
            };
            const st = try safetensors.serialize(testing.allocator, entries_slice, &.{}, s);
            defer testing.allocator.free(st);
            for (0..4) |ci| {
                const c_path = try std.fmt.allocPrint(testing.allocator, "{s}/e{d}/c{d:0>6}.safetensors", .{ tier.root, id, ci });
                defer testing.allocator.free(c_path);
                tier.fs.deleteFile(c_path);
                _ = try tier.fs.saveSafetensorsBytesNow(c_path, st, .kv);
            }

            const prev_seq = restore_mod.shared().test_force_sequential.swap(force_seq, .acq_rel);
            defer restore_mod.shared().test_force_sequential.store(prev_seq, .release);
            var dst = try KVCache.initWithConfig(testing.allocator, 2, quant);
            defer dst.deinit();
            try expectError(error.DiskCacheCorruptChunk, tier.restoreCheckpointInto(&dst, 0, 512, ssm_src.len, s));
            try testing.expectEqual(@as(usize, 0), dst.step);
        }
    }
}
