//! GPU / DiskTier integration tests for `disk_placement.zig` (budget enforcement, root-wide sweeps,
//! content-addressed layer accounting, and eviction-during-store invariants).
const std = @import("std");
const testing = std.testing;
const trunk = @import("trunk.zig");
const KVCache = trunk.KVCache;
const kv_quant = @import("kv_quant.zig");
const mlx = @import("tensor.zig");
const kv_disk_cache = @import("kv_disk_cache.zig");
const kv_disk_fixtures = @import("kv_disk_cache_fixtures_test.zig");
const kv_disk_fs = @import("kv_disk_fs.zig");
const disk_placement = @import("disk_placement.zig");
const io_util = @import("io_util.zig");
const prefix_vfs = @import("prefix_vfs.zig");
const expectError = @import("test_expect.zig").expectError;

const sweepBase = disk_placement.sweepBase;
const rootIsLive = disk_placement.rootIsLive;
const tierBytes = disk_placement.tierBytes;
const STRAY_MIN_AGE_NS = disk_placement.STRAY_MIN_AGE_NS;
const DEFAULT_DISK_CAP = disk_placement.DEFAULT_DISK_CAP;
const DISK_FREE_RESERVE = disk_placement.DISK_FREE_RESERVE;
const resolveDiskBudget = disk_placement.resolveDiskBudget;
const dirBytes = disk_placement.dirBytes;
const InodeSet = disk_placement.InodeSet;
const FLUSH_PIECE_BYTES = disk_placement.FLUSH_PIECE_BYTES;
const DiskBound = disk_placement.DiskBound;

fn evictionDuringStoreRound(selected: usize, evicted: usize, ssm_only: bool) !void {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try kv_disk_fixtures.tmpRoot(&tmp, io, &buf);

    var tier = try kv_disk_cache.DiskTier.init(testing.allocator, io, base, "fp-evict", 0, 128);
    tier.ssd_first = true;
    const roomy: u64 = 1024 * 1024 * 1024 * 1024;
    tier.armTestSpace(roomy, 2 * roomy);

    const seeds = [3]f64{ 0.0, 100_000.0, 200_000.0 };
    var toks: [3][640]u32 = undefined;
    for (&toks, 0..) |*t, k| for (t, 0..) |*v, i| {
        v.* = @intCast(i + 7 + k * 100_000);
    };
    for (0..3) |k| {
        var c = try KVCache.init(testing.allocator, 2);
        defer c.deinit();
        try kv_disk_fixtures.fillCache(&c, s, 2, 600, 8, seeds[k], .float32);
        _ = try tier.appendCommit(c.entries, c.step, c.config, toks[k][0..600], false, null, s);
        tier.drainWriter();
    }
    try testing.expectEqual(@as(usize, 3), tier.entryCount());
    for (0..3) |k| try testing.expectEqualSlices(u32, toks[k][0..600], tier.entries.items[k].tokens);

    // Commit entry `selected`, extended to 640 tokens or with a spec sidecar, while the probe evicts `evicted`.
    var cache = try KVCache.init(testing.allocator, 2);
    defer cache.deinit();
    try kv_disk_fixtures.fillCache(&cache, s, 2, 640, 8, seeds[selected], .float32);
    var mtp = try KVCache.init(testing.allocator, 1);
    defer mtp.deinit();
    try kv_disk_fixtures.fillCache(&mtp, s, 1, 590, 8, 9.5, .float32);
    const snap: kv_disk_cache.SpecCommit = .{ .entries = mtp.entries, .step = mtp.step, .config = mtp.config, .base_pos = 0 };
    kv_disk_cache.test_evict_tier = &tier;
    kv_disk_cache.test_evict_id = tier.entries.items[evicted].id;
    tier.space_probe = kv_disk_cache.evictingSpaceProbe;
    const len: usize = if (ssm_only) 600 else 640;
    _ = try tier.appendCommitWithSpec(cache.entries, len, cache.config, toks[selected][0..len], false, null,  if (ssm_only) snap else null, s);
    tier.drainWriter();
    try testing.expectEqual(@as(?u64, null), kv_disk_cache.test_evict_id);

    tier.deinit();
    var tier2 = try kv_disk_cache.DiskTier.init(testing.allocator, io, base, "fp-evict", 0, 128);
    defer tier2.deinit();
    for (0..3) |k| {
        if (k == evicted and k != selected) continue;
        const m = tier2.bestMatch(&toks[k], false, kv_quant.KVQuantConfig.dense, .{}).?;
        const want: u32 = if (k == selected and !ssm_only) 640 else 600;
        try testing.expectEqual(want, m.usable);
        var restored = try KVCache.init(testing.allocator, 2);
        defer restored.deinit();
        _ = try tier2.restoreInto(&restored, m.idx, s);
        try testing.expectEqual(seeds[k], try kv_disk_fixtures.cacheValueAt(&restored, 0, 0, 0, s));
        try testing.expectEqual(seeds[k] + 8.0 * @as(f64, @floatFromInt(want - 1)), try kv_disk_fixtures.cacheValueAt(&restored, 0, want - 1, 0, s));
        // The sidecar belongs to the committed entry alone.
        const sidecar = tier2.entries.items[m.idx].spec_bytes > 0;
        try testing.expectEqual(ssm_only and k == selected, sidecar);
    }
}


test "DiskTier: the root-wide sweep never deletes a root a live tier owns" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try kv_disk_fixtures.tmpRoot(&tmp, io, &buf);

    var held = try kv_disk_cache.DiskTier.init(testing.allocator, io, base, "fp-held", 0, 128);
    defer held.deinit();
    var cache = try KVCache.init(testing.allocator, 1);
    defer cache.deinit();
    try kv_disk_fixtures.fillCache(&cache, s, 1, 600, 8, 0.0, .float32);
    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);
    _ = try held.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, null, s);
    const other = try std.fmt.allocPrint(testing.allocator, "{s}/fp-other", .{base});
    defer testing.allocator.free(other);

    sweepBase(testing.allocator, io, base, other, 0);
    try testing.expect(kv_disk_fs.testStatAt(io, base, "fp-held/e1/meta.json") != null);
    try testing.expect(rootIsLive(io, held.root));
    // A load beside the live tier keeps a private root: none of those bytes are its own.
    try testing.expectEqual(@as(u64, 0), tierBytes(io, base, "fp-held"));
}


test "DiskTier: SSD-first stages the flush off-thread and indexes LAST" {
    // The commit returns with the whole entry still staged, and meta.json is submitted after
    // every chunk so the FIFO lands it last.
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try kv_disk_fixtures.tmpRoot(&tmp, io, &buf);

    var tier = try kv_disk_cache.DiskTier.init(testing.allocator, io, base, "fp-ssd-writer", 0, 128);
    tier.ssd_first = true;
    tier.armTestSpace(1024 * 1024 * 1024 * 1024, 2048 * 1024 * 1024 * 1024);
    tier.enableBackgroundWriter();
    try testing.expect(tier.writer != null);
    try testing.expectEqual(FLUSH_PIECE_BYTES, tier.max_flush_bytes);
    tier.writer.?.setPaused(true);
    defer if (tier.writer) |w| w.setPaused(false);

    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    try kv_disk_fixtures.fillCache(&cache, s, 3, 640, 8, 0.0, .float32);
    var tokens: [640]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);

    const complete = try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, null, s);
    try testing.expectEqual(kv_disk_cache.PersistOutcome.persisted, complete);
    try testing.expect(tier.writer.?.pendingBytes() > 0);
    try testing.expectEqual(@as(u64, 0), tier.writer.?.filesWritten());
    try expectError(error.FileNotFound, tmp.dir.statFile(io, "fp-ssd-writer/e1/meta.json", .{}));

    var paths = std.ArrayList([]const u8).empty;
    defer {
        for (paths.items) |p| testing.allocator.free(p);
        paths.deinit(testing.allocator);
    }
    try tier.writer.?.stagedPaths(&paths, testing.allocator);
    try testing.expectEqual(@as(usize, 6), paths.items.len); // 5 chunks + meta
    for (paths.items[0 .. paths.items.len - 1]) |p| {
        try testing.expect(std.mem.indexOf(u8, p, "/c0000") != null);
    }
    try testing.expect(std.mem.endsWith(u8, paths.items[paths.items.len - 1], "/meta.json"));

    tier.writer.?.setPaused(false);
    tier.drainWriter();
    try testing.expectEqual(@as(u64, 6), tier.writer.?.filesWritten());

    // The staged bytes are a real safetensors image: a fresh tier restores it.
    tier.deinit();
    var tier2 = try kv_disk_cache.DiskTier.init(testing.allocator, io, base, "fp-ssd-writer", 0, 128);
    defer tier2.deinit();
    try testing.expectEqual(@as(usize, 1), tier2.entryCount());
    var cache2 = try KVCache.init(testing.allocator, 3);
    defer cache2.deinit();
    try testing.expectEqual(@as(u32, 640), try tier2.restoreInto(&cache2, 0, s));
    for ([_]u32{ 0, 1, 2 }) |li| {
        for ([_]u32{ 0, 127, 128, 511, 639 }) |pos| {
            try testing.expectEqual(
                try kv_disk_fixtures.cacheValueAt(&cache, li, pos, 3, s),
                try kv_disk_fixtures.cacheValueAt(&cache2, li, pos, 3, s),
            );
        }
    }
}


test "DiskTier: a budget the load line announced is a budget the store honours (10 GiB free on a 1 TiB volume)" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try kv_disk_fixtures.tmpRoot(&tmp, io, &buf);
    const free: u64 = 10 * 1024 * 1024 * 1024;
    const total: u64 = 1024 * 1024 * 1024 * 1024;
    const plan = resolveDiskBudget(false, DEFAULT_DISK_CAP, 32, 262144, 18_400, free, 0).?;
    try testing.expectEqual(DiskBound.free_disk, plan.bound);

    var tier = try kv_disk_cache.DiskTier.init(testing.allocator, io, base, "fp-announced", plan.bytes, 128);
    defer tier.deinit();
    tier.ssd_first = true;
    tier.armTestSpace(free, total);
    var cache = try KVCache.init(testing.allocator, 2);
    defer cache.deinit();
    try kv_disk_fixtures.fillCache(&cache, s, 2, 640, 8, 0.0, .float32);
    var tokens: [640]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);
    _ = try tier.appendCommit(cache.entries, 640, cache.config, &tokens, false, null, s);
    tier.drainWriter();
    try testing.expect(!tier.store_declined);
    try testing.expectEqual(plan.bytes, tier.max_bytes);
    try testing.expectEqual(@as(usize, 1), tier.entryCount());
    try testing.expectEqual(@as(u32, 640), tier.bestMatch(&tokens, false, cache.config, .{}).?.usable);
}

test "DiskTier: a restart on a nearly full volume keeps what the tier already holds" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try kv_disk_fixtures.tmpRoot(&tmp, io, &buf);
    const total: u64 = 1024 * 1024 * 1024 * 1024;

    {
        var first = try kv_disk_cache.DiskTier.init(testing.allocator, io, base, "fp-restart", 0, 128);
        defer first.deinit();
        first.ssd_first = true;
        first.armTestSpace(total / 2, total);
        for ([_]struct { off: u32, seed: f32 }{ .{ .off = 7, .seed = 0.0 }, .{ .off = 90_000, .seed = 1000.0 } }) |rec| {
            var cache = try KVCache.init(testing.allocator, 2);
            defer cache.deinit();
            try kv_disk_fixtures.fillCache(&cache, s, 2, 640, 8, rec.seed, .float32);
            var tokens: [640]u32 = undefined;
            for (&tokens, 0..) |*t, i| t.* = @intCast(i + rec.off);
            _ = try first.appendCommit(cache.entries, 640, cache.config, &tokens, false, null, s);
        }
        first.drainWriter();
        try testing.expectEqual(@as(usize, 2), first.entryCount());
    }
    const held = tierBytes(io, base, "fp-restart");
    try testing.expect(held > 0);

    // Free space is the reserve plus half of what the tier holds: the entries alone are not "free".
    const free = DISK_FREE_RESERVE + held / 2;
    const blind = resolveDiskBudget(false, DEFAULT_DISK_CAP, 32, 262144, 18_400, free, 0).?;
    try testing.expectEqual(held / 2, blind.bytes);
    const plan = resolveDiskBudget(false, DEFAULT_DISK_CAP, 32, 262144, 18_400, free, held).?;
    try testing.expectEqual(held + held / 2, plan.bytes);
    try testing.expectEqual(DiskBound.free_disk, plan.bound);
    try testing.expectEqual(DEFAULT_DISK_CAP, plan.cap);

    var second = try kv_disk_cache.DiskTier.init(testing.allocator, io, base, "fp-restart", plan.bytes, 128);
    defer second.deinit();
    second.operator_cap = plan.cap;
    try testing.expectEqual(@as(usize, 2), second.entryCount());
    // The live bound holds the entries it was given and follows the free space back up toward the cap.
    second.armTestSpace(free, total);
    second.refreshDiskBudget();
    try testing.expectEqual(free + second.diskBytes() - DISK_FREE_RESERVE, second.max_bytes);
    try testing.expectEqual(@as(usize, 2), second.entryCount());
    second.armTestSpace(free + 8 * 1024 * 1024 * 1024, total);
    second.refreshDiskBudget();
    try testing.expectEqual(free + 8 * 1024 * 1024 * 1024 + second.diskBytes() - DISK_FREE_RESERVE, second.max_bytes);

    // An explicit flag is the budget as given, whatever the volume holds or leaves.
    const flag = resolveDiskBudget(true, 3 * held, 32, 262144, 18_400, free, held).?;
    try testing.expectEqual(3 * held, flag.bytes);
    try testing.expectEqual(DiskBound.flag, flag.bound);
    try testing.expectEqual(3 * held, flag.cap);
}

/// Two legacy plain-file records under `<base>/<fp>`, as an older build before the CAS layer left them.
fn writePlainRecords(io: std.Io, base: []const u8, fp: []const u8) !void {
    const payload: [4096]u8 = @splat(0x5A);
    for ([_][]const u8{ "e1", "e2" }) |e| {
        var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
        const dir = try std.fmt.bufPrint(&dir_buf, "{s}/{s}/{s}", .{ base, fp, e });
        try io_util.makeDirPath(io, dir);
        var d = try std.Io.Dir.openDirAbsolute(io, dir, .{});
        defer d.close(io);
        try d.writeFile(io, .{ .sub_path = "meta.json", .data = "{\"version\":6,\"kv_len\":640,\"tokens\":640}" });
        try d.writeFile(io, .{ .sub_path = "tokens.bin", .data = payload[0..2560] });
        try d.writeFile(io, .{ .sub_path = "c000000.safetensors", .data = &payload });
    }
}

test "DiskTier: a content-addressed tier deletes legacy plain-file records under its root once at attach" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try kv_disk_fixtures.tmpRoot(&tmp, io, &buf);
    var cache = try KVCache.init(testing.allocator, 2);
    defer cache.deinit();
    try kv_disk_fixtures.fillCache(&cache, s, 2, 640, 8, 0.0, .float32);
    try writePlainRecords(io, base, "fp-up");
    // Foreign names beside the records: none is a plain record.
    try tmp.dir.createDirPath(io, "fp-up/notes");
    try tmp.dir.createDirPath(io, "fp-up/e1x");
    try tmp.dir.writeFile(io, .{ .sub_path = "fp-up/e7", .data = "a file, not a record" });
    try tmp.dir.writeFile(io, .{ .sub_path = "fp-up/notes/keep.txt", .data = "keep" });
    try testing.expect(tmp.dir.statFile(io, "fp-up/e1/meta.json", .{}) catch null != null);

    {
        var layer = try kv_disk_cache.DiskTier.init(testing.allocator, io, base, "fp-up", 0, 128);
        defer layer.deinit();
        try testing.expectEqual(@as(usize, 0), layer.entryCount());
        var tokens: [640]u32 = undefined;
        for (&tokens, 0..) |*t, i| t.* = @intCast(i + 300_000);
        _ = try layer.appendCommit(cache.entries, 640, cache.config, &tokens, false, null, s);
    }
    try expectError(error.FileNotFound, tmp.dir.statFile(io, "fp-up/e1/meta.json", .{}));
    try expectError(error.FileNotFound, tmp.dir.statFile(io, "fp-up/e2/meta.json", .{}));
    try testing.expect(tmp.dir.statFile(io, "fp-up/notes/keep.txt", .{}) catch null != null);
    try testing.expect(tmp.dir.statFile(io, "fp-up/e7", .{}) catch null != null);
    var e1x = try tmp.dir.openDir(io, "fp-up/e1x", .{});
    e1x.close(io);

    // The layer's own records and files survive its next attach.
    const held = tierBytes(io, base, "fp-up");
    {
        var again = try kv_disk_cache.DiskTier.init(testing.allocator, io, base, "fp-up", 0, 128);
        defer again.deinit();
        try testing.expectEqual(@as(usize, 1), again.entryCount());
    }
    try testing.expectEqual(held, tierBytes(io, base, "fp-up"));
}

test "DiskTier: after an attach that removed plain-file records, the refreshed budget is the one the attach resolved" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try kv_disk_fixtures.tmpRoot(&tmp, io, &buf);
    try writePlainRecords(io, base, "fp-up");

    // A volume tight enough that free space bounds the budget: the attach counts the old records as the tier's room.
    const held = tierBytes(io, base, "fp-up");
    try testing.expect(held > 0);
    const free = DISK_FREE_RESERVE + held / 2;
    const plan = resolveDiskBudget(false, DEFAULT_DISK_CAP, 32, 262144, 18_400, free, held).?;
    try testing.expectEqual(DiskBound.free_disk, plan.bound);
    var tier = try kv_disk_cache.DiskTier.init(testing.allocator, io, base, "fp-up", plan.bytes, 128);
    defer tier.deinit();
    // The live tier's root reads as 0 to `tierBytes`: count the records still on disk directly.
    var seen = InodeSet.init(testing.allocator);
    defer seen.deinit();
    var left: u64 = 0;
    for ([_][]const u8{ "e1", "e2" }) |e| {
        var eb: [600]u8 = undefined;
        left += dirBytes(io, try std.fmt.bufPrint(&eb, "{s}/fp-up/{s}", .{ base, e }), &seen);
    }
    const freed = held - left;
    tier.operator_cap = plan.cap;
    tier.armTestSpace(free + freed, 1 << 40);
    tier.refreshDiskBudget();
    try testing.expectEqual(plan.bytes, tier.max_bytes);
}

test "DiskTier: on one volume the content-addressed layer deduplicates identical rows and refreshes its budget from physical space" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try kv_disk_fixtures.tmpRoot(&tmp, io, &buf);
    const total: u64 = 1024 * 1024 * 1024 * 1024;
    var cache = try KVCache.init(testing.allocator, 2);
    defer cache.deinit();
    try kv_disk_fixtures.fillCache(&cache, s, 2, 640, 8, 0.0, .float32);
    var logical_files: u64 = 0;
    {
        var tier = try kv_disk_cache.DiskTier.init(testing.allocator, io, base, "fp-vol-cas", 0, 128);
        defer tier.deinit();
        tier.enableBackgroundWriter();
        // Two records of the same rows: the layer stores those rows once.
        for ([_]u32{ 7, 90_000 }) |off| {
            var tokens: [640]u32 = undefined;
            for (&tokens, 0..) |*t, i| t.* = @intCast(i + off);
            _ = try tier.appendCommit(cache.entries, 640, cache.config, &tokens, false, null, s);
        }
        tier.drainWriter();
        logical_files = tier.fs.vfs.logicalBytes();
    }
    const held_cas = tierBytes(io, base, "fp-vol-cas");
    try testing.expect(held_cas > 0 and held_cas < logical_files);
    // The volume has what deduplication saved on top of the undeduplicated logical files.
    const free_plain = DISK_FREE_RESERVE + logical_files / 2;
    const free_cas = free_plain + logical_files - held_cas;
    const want = resolveDiskBudget(false, DEFAULT_DISK_CAP, 32, 262144, 18_400, free_plain, logical_files).?;
    const got = resolveDiskBudget(false, DEFAULT_DISK_CAP, 32, 262144, 18_400, free_cas, held_cas).?;
    try testing.expectEqual(want, got);

    var tier = try kv_disk_cache.DiskTier.init(testing.allocator, io, base, "fp-vol-cas", want.bytes, 128);
    defer tier.deinit();
    tier.operator_cap = want.cap;
    tier.armTestSpace(free_cas, total);
    tier.refreshDiskBudget();
    try testing.expectEqual(@as(usize, 2), tier.entryCount());
    try testing.expectEqual(free_cas - DISK_FREE_RESERVE + tier.diskBytes(), tier.max_bytes);
}

test "DiskTier: the free-space probe runs only before a store, never for a copy already on disk" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try kv_disk_fixtures.tmpRoot(&tmp, io, &buf);

    var tier = try kv_disk_cache.DiskTier.init(testing.allocator, io, base, "fp-probe", 0, 128);
    defer tier.deinit();
    tier.ssd_first = true;
    const roomy: u64 = 1024 * 1024 * 1024 * 1024;
    tier.armTestSpace(roomy, 2 * roomy);

    var cache = try KVCache.init(testing.allocator, 2);
    defer cache.deinit();
    try kv_disk_fixtures.fillCache(&cache, s, 2, 640, 8, 0.0, .float32);
    var tokens: [640]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);

    var p = disk_placement.test_space_probes;
    _ = try tier.appendCommit(cache.entries, 600, cache.config, tokens[0..600], false, null, s);
    tier.drainWriter();
    try testing.expect(disk_placement.test_space_probes > p);

    // Unchanged recommit never probes APFS, even after the TTL expires (copy already on disk).
    tier.budget_probe_ms = tier.budget_probe_ms.? - kv_disk_cache.DiskTier.BUDGET_PROBE_TTL_MS - 1;
    p = disk_placement.test_space_probes;
    try testing.expectEqual(kv_disk_cache.PersistOutcome.persisted, try tier.appendCommit(cache.entries, 600, cache.config, tokens[0..600], false, null, s));
    try testing.expectEqual(p, disk_placement.test_space_probes);
    tier.budget_probe_ms = tier.budget_probe_ms.? + kv_disk_cache.DiskTier.BUDGET_PROBE_TTL_MS + 1;

    // Pending spec work within TTL reuses the cached probe without re-probing APFS.
    var mtp = try KVCache.init(testing.allocator, 1);
    defer mtp.deinit();
    try kv_disk_fixtures.fillCache(&mtp, s, 1, 590, 8, 9.5, .float32);
    const snap: kv_disk_cache.SpecCommit = .{ .entries = mtp.entries, .step = mtp.step, .config = mtp.config, .base_pos = 0 };
    p = disk_placement.test_space_probes;
    _ = try tier.appendCommitWithSpec(cache.entries, 600, cache.config, tokens[0..600], false, null,  snap, s);
    tier.drainWriter();
    try testing.expectEqual(p, disk_placement.test_space_probes);

    // Once the TTL expires, the next store refreshes the volume probe.
    tier.budget_probe_ms = tier.budget_probe_ms.? - kv_disk_cache.DiskTier.BUDGET_PROBE_TTL_MS - 1;
    p = disk_placement.test_space_probes;
    _ = try tier.appendCommit(cache.entries, 640, cache.config, &tokens, false, null, s);
    tier.drainWriter();
    try testing.expect(disk_placement.test_space_probes > p);

    // Near cap (within BUDGET_PROBE_NEAR_CAP_BYTES of max_bytes), TTL cache is bypassed immediately.
    const saved_cap = tier.operator_cap;
    const saved_max = tier.max_bytes;
    tier.max_bytes = tier.total_bytes + kv_disk_cache.DiskTier.BUDGET_PROBE_NEAR_CAP_BYTES;
    p = disk_placement.test_space_probes;
    try testing.expect(tier.refreshDiskBudgetIfDue());
    try testing.expect(disk_placement.test_space_probes > p);
    tier.operator_cap = saved_cap;
    tier.max_bytes = saved_max;

    // Changing operator_cap bypasses TTL immediately, and explicit refreshDiskBudget always forces a probe.
    p = disk_placement.test_space_probes;
    try testing.expect(!tier.refreshDiskBudgetIfDue());
    try testing.expectEqual(p, disk_placement.test_space_probes);
    tier.operator_cap = 64 * 1024 * 1024 * 1024;
    try testing.expect(tier.refreshDiskBudgetIfDue());
    try testing.expect(disk_placement.test_space_probes > p);
    p = disk_placement.test_space_probes;
    tier.refreshDiskBudget();
    try testing.expect(disk_placement.test_space_probes > p);
    tier.operator_cap = saved_cap;

    // With nothing left after the reserve a copy already on disk still counts; a new entry declines.
    tier.armTestSpace(3 * 1024 * 1024 * 1024, 512 * 1024 * 1024 * 1024);
    try testing.expectEqual(kv_disk_cache.PersistOutcome.persisted, try tier.appendCommit(cache.entries, 640, cache.config, &tokens, false, null, s));
    var other: [640]u32 = undefined;
    for (&other, 0..) |*t, i| t.* = @intCast(i + 90_000);
    try testing.expectEqual(kv_disk_cache.PersistOutcome.skipped, try tier.appendCommit(cache.entries, 640, cache.config, &other, false, null, s));
    try testing.expectEqual(@as(usize, 1), tier.entryCount());
}

test "DiskTier: a budget refresh that evicts mid-commit cannot redirect the store to another entry" {
    // swapRemove moves the LAST entry into the hole: a saved index then names another entry or none.
    try evictionDuringStoreRound(0, 0, false);
    try evictionDuringStoreRound(2, 0, false);
    try evictionDuringStoreRound(0, 0, true);
    try evictionDuringStoreRound(2, 1, true);
}

test "DiskTier: the root-wide sweep drops strays and never touches the live tier's own root" {
    // A sibling's index-less entry is a crash leftover only once it is older than
    // `STRAY_MIN_AGE_NS` (another server's flush writes meta.json last); the live tier's own
    // root is skipped entirely.
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try kv_disk_fixtures.tmpRoot(&tmp, io, &buf);

    {
        var sib = try kv_disk_cache.DiskTier.init(testing.allocator, io, base, "fp-sibling", 0, 128);
        defer sib.deinit();
        var cache = try KVCache.init(testing.allocator, 1);
        defer cache.deinit();
        try kv_disk_fixtures.fillCache(&cache, s, 1, 600, 8, 0.0, .float32);
        var tokens: [600]u32 = undefined;
        for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);
        _ = try sib.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, null, s);
    }
    try tmp.dir.createDirPath(io, "fp-stray/e9");
    try tmp.dir.writeFile(io, .{ .sub_path = "fp-stray/e9/c000000.safetensors", .data = "orphan" });
    const aged: std.Io.Timestamp = .{
        .nanoseconds = std.Io.Timestamp.now(io, .real).nanoseconds - 2 * @as(i96, @intCast(STRAY_MIN_AGE_NS)),
    };
    try tmp.dir.setTimestamps(io, "fp-stray/e9/c000000.safetensors", .{ .modify_timestamp = .{ .new = aged } });
    // Its young twin: index-less but written just now, so it must survive.
    try tmp.dir.createDirPath(io, "fp-inflight/e3");
    try tmp.dir.writeFile(io, .{ .sub_path = "fp-inflight/e3/c000000.safetensors", .data = "another server" });
    var live = try kv_disk_cache.DiskTier.init(testing.allocator, io, base, "fp-live", 0, 128);
    defer live.deinit();
    live.ssd_first = true;
    live.armTestSpace(1024 * 1024 * 1024 * 1024, 2048 * 1024 * 1024 * 1024);
    // The live tier's own root, mid-write-through: chunks, no index yet. Staged after init
    // (init's own `scan` rightly drops an index-less entry).
    try tmp.dir.createDirPath(io, "fp-live/e1");
    try tmp.dir.writeFile(io, .{ .sub_path = "fp-live/e1/c000000.safetensors", .data = "inflight" });
    live.max_bytes = 1 << 40;
    sweepBase(testing.allocator, io, base, live.root, live.max_bytes);

    try expectError(error.FileNotFound, tmp.dir.statFile(io, "fp-stray/e9/c000000.safetensors", .{}));
    try testing.expect(tmp.dir.statFile(io, "fp-inflight/e3/c000000.safetensors", .{}) catch null != null);
    try testing.expect(kv_disk_fs.testStatAt(io, base, "fp-sibling/e1/meta.json") != null);
    try testing.expect(tmp.dir.statFile(io, "fp-live/e1/c000000.safetensors", .{}) catch null != null);

    // With a budget of zero the siblings' real entries go too, and the live root is still untouched.
    sweepBase(testing.allocator, io, base, live.root, 0);
    try testing.expect(kv_disk_fs.testStatAt(io, base, "fp-sibling/e1/meta.json") == null);
    try testing.expect(tmp.dir.statFile(io, "fp-live/e1/c000000.safetensors", .{}) catch null != null);
    try testing.expect(tmp.dir.statFile(io, "fp-inflight/e3/c000000.safetensors", .{}) catch null != null);
}

/// The lengths of the files directly inside `<root>/v` and `<root>/v/packs`.
fn layerLengths(io: std.Io, root: []const u8) !u64 {
    var total: u64 = 0;
    for ([_][]const u8{ "v", "v/packs" }) |sub| {
        var pb: [std.fs.max_path_bytes]u8 = undefined;
        var d = try std.Io.Dir.openDirAbsolute(io, try std.fmt.bufPrint(&pb, "{s}/{s}", .{ root, sub }), .{ .iterate = true });
        defer d.close(io);
        var it = d.iterate();
        while (try it.next(io)) |e| {
            if (e.kind == .file) total += (try d.statFile(io, e.name, .{})).size;
        }
    }
    return total;
}

/// A content-addressed sibling with three records of distinct rows, oldest first, closed again. Returns the root.
fn threeLayerRecords(io: std.Io, base: []const u8, fp: []const u8, first_bytes: *u64) ![]u8 {
    const s = mlx.gpuStream();
    var tier = try kv_disk_cache.DiskTier.init(testing.allocator, io, base, fp, 0, 128);
    defer tier.deinit();
    for (0..3) |k| {
        var cache = try KVCache.init(testing.allocator, 1);
        defer cache.deinit();
        try kv_disk_fixtures.fillCache(&cache, s, 1, 600, 32, @floatFromInt(1_000_000 * k), .float32);
        var tokens: [600]u32 = undefined;
        for (&tokens, 0..) |*t, i| t.* = @intCast(100_000 * k + i);
        _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, null, s);
    }
    first_bytes.* = tier.entries.items[0].bytes;
    return testing.allocator.dupe(u8, tier.root);
}

test "DiskTier: tierBytes counts a content-addressed root by what its packs hold on the volume, not their lengths" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try kv_disk_fixtures.tmpRoot(&tmp, io, &buf);
    var first: u64 = 0;
    const root = try threeLayerRecords(io, base, "fp-holes", &first);
    defer testing.allocator.free(root);
    var held: u64 = 0;
    {
        var tier = try kv_disk_cache.DiskTier.init(testing.allocator, io, base, "fp-holes", 0, 128);
        defer tier.deinit();
        // The two newer records' pages go as holes; the pack stays for the oldest.
        tier.invalidateNewest();
        tier.invalidateNewest();
        held = tier.diskBytes();
    }
    const counted = tierBytes(io, base, "fp-holes");
    try testing.expect(counted + first / 2 < try layerLengths(io, root));
    const slack: u64 = 4 * 4096;
    try testing.expect(counted <= held + slack and held <= counted + slack);
}

test "DiskTier: the root-wide sweep gives the volume the pages of a content-addressed sibling's records it deletes" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try kv_disk_fixtures.tmpRoot(&tmp, io, &buf);
    var first: u64 = 0;
    const root = try threeLayerRecords(io, base, "fp-swept", &first);
    defer testing.allocator.free(root);
    const before = tierBytes(io, base, "fp-swept");
    // Room for the two newer records: the oldest, first in the pack, goes.
    sweepBase(testing.allocator, io, base, "/nonexistent-live-root", first * 2 + first / 2);
    const v = try prefix_vfs.Vfs.open(testing.allocator, io, root, .{ .read_only = true });
    defer v.close();
    try testing.expect(v.stat("e1/meta.json") == null);
    try testing.expect(v.stat("e2/meta.json") != null);
    try testing.expect(tierBytes(io, base, "fp-swept") + first / 2 < before);
}

test "DiskTier: a lowered SSD budget on a restart cuts a sole over-budget entry, and the next prompt stores" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try kv_disk_fixtures.tmpRoot(&tmp, io, &buf);
    const total: u64 = 1 << 40;

    var cache = try KVCache.init(testing.allocator, 2);
    defer cache.deinit();
    try kv_disk_fixtures.fillCache(&cache, s, 2, 640, 8, 0.0, .float32);
    var tokens: [640]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);

    var held: u64 = 0;
    {
        var first = try kv_disk_cache.DiskTier.init(testing.allocator, io, base, "fp-lowered", 0, 128);
        defer first.deinit();
        first.ssd_first = true;
        first.armTestSpace(total / 2, total);
        _ = try first.appendCommit(cache.entries, 640, cache.config, &tokens, false, null, s);
        first.drainWriter();
        held = first.total_bytes;
        try testing.expect(held > 0);
    }
    // The same root, restarted with a budget of half what the last boot stored.
    var second = try kv_disk_cache.DiskTier.init(testing.allocator, io, base, "fp-lowered", held / 2, 128);
    defer second.deinit();
    second.ssd_first = true;
    second.armTestSpace(total / 2, total);
    second.refreshDiskBudget();
    if (second.total_bytes > second.max_bytes) {
        std.debug.print("fx-d5: restart at half budget: {d} entries, {d} bytes over a {d} byte cap\n", .{
            second.entryCount(), second.total_bytes, second.max_bytes,
        });
    }
    // A cap under one record's size holds no record; it must not leave the stale one over it either.
    try testing.expect(second.total_bytes <= second.max_bytes);
    // A cap that does hold a minimal record stores the next prompt again.
    second.operator_cap = held;
    second.refreshDiskBudget();
    var other: [640]u32 = undefined;
    for (&other, 0..) |*t, i| t.* = @intCast(i + 90_000);
    const outcome = try second.appendCommit(cache.entries, 640, cache.config, &other, false, null, s);
    if (outcome == .skipped or second.total_bytes > second.max_bytes) {
        std.debug.print("fx-d5: raised budget: {d} entries, {d} bytes over a {d} byte cap; next prompt: {s}\n", .{
            second.entryCount(), second.total_bytes, second.max_bytes, @tagName(outcome),
        });
    }
    try testing.expect(outcome != .skipped);
    try testing.expect(second.total_bytes <= second.max_bytes);
}

test "DiskTier: control — with two entries the same lowered budget evicts the older one" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try kv_disk_fixtures.tmpRoot(&tmp, io, &buf);
    const total: u64 = 1 << 40;

    var cache = try KVCache.init(testing.allocator, 2);
    defer cache.deinit();
    try kv_disk_fixtures.fillCache(&cache, s, 2, 640, 8, 0.0, .float32);

    var held: u64 = 0;
    {
        var first = try kv_disk_cache.DiskTier.init(testing.allocator, io, base, "fp-lowered2", 0, 128);
        defer first.deinit();
        first.ssd_first = true;
        first.armTestSpace(total / 2, total);
        for ([_]u32{ 7, 90_000 }) |off| {
            var tokens: [640]u32 = undefined;
            for (&tokens, 0..) |*t, i| t.* = @intCast(i + off);
            _ = try first.appendCommit(cache.entries, 640, cache.config, &tokens, false, null, s);
        }
        first.drainWriter();
        try testing.expectEqual(@as(usize, 2), first.entryCount());
        held = first.total_bytes;
    }
    var second = try kv_disk_cache.DiskTier.init(testing.allocator, io, base, "fp-lowered2", held / 2, 128);
    defer second.deinit();
    second.ssd_first = true;
    second.armTestSpace(total / 2, total);
    second.refreshDiskBudget();
    if (!(second.total_bytes <= second.max_bytes)) {
        std.debug.print("fx-d5: two-entry restart at half budget holds {d} over {d}\n", .{ second.total_bytes, second.max_bytes });
    }
    try testing.expect(second.total_bytes <= second.max_bytes);
    try testing.expectEqual(@as(usize, 1), second.entryCount());
}

test "DiskTier: a live cap lowered under a sole entry (admin set_cap path) leaves the tier within its cap" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try kv_disk_fixtures.tmpRoot(&tmp, io, &buf);
    const total: u64 = 1 << 40;

    var cache = try KVCache.init(testing.allocator, 2);
    defer cache.deinit();
    try kv_disk_fixtures.fillCache(&cache, s, 2, 640, 8, 0.0, .float32);
    var tokens: [640]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);

    var tier = try kv_disk_cache.DiskTier.init(testing.allocator, io, base, "fp-livecap", 0, 128);
    defer tier.deinit();
    tier.ssd_first = true;
    tier.armTestSpace(total / 2, total);
    _ = try tier.appendCommit(cache.entries, 640, cache.config, &tokens, false, null, s);
    tier.drainWriter();
    try testing.expectEqual(@as(usize, 1), tier.entryCount());
    const held = tier.total_bytes;
    // `settings_api.set_cap` writes the new cap and refreshes: the budget must follow the operator.
    tier.operator_cap = held / 2;
    tier.refreshDiskBudget();
    if (tier.total_bytes > tier.max_bytes) {
        std.debug.print("fx-d5: live cap {d} under a sole entry of {d}: tier still holds {d}\n", .{ tier.max_bytes, held, tier.total_bytes });
    }
    try testing.expect(tier.total_bytes <= tier.max_bytes);
}

test "DiskTier: a failed chunk write leaves the tier's byte count with the entry that is dropped" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try kv_disk_fixtures.tmpRoot(&tmp, io, &buf);

    var tier = try kv_disk_cache.DiskTier.init(testing.allocator, io, base, "fp-phantom", 0, 128);
    defer tier.deinit();
    tier.ssd_first = true;
    tier.armTestSpace(1024 * 1024 * 1024 * 1024, 2048 * 1024 * 1024 * 1024);
    tier.enableBackgroundWriter();
    try testing.expect(tier.writer != null);

    var cache = try KVCache.init(testing.allocator, 2);
    defer cache.deinit();
    try kv_disk_fixtures.fillCache(&cache, s, 2, 600, 8, 0.0, .float32);
    var a_tokens: [600]u32 = undefined;
    for (&a_tokens, 0..) |*t, i| t.* = @intCast(i + 7);
    var b_tokens: [600]u32 = undefined;
    for (&b_tokens, 0..) |*t, i| t.* = @intCast(i + 90_000);

    _ = try tier.appendCommit(cache.entries, 600, cache.config, &a_tokens, false, null, s);
    tier.drainWriter();
    try testing.expectEqual(@as(usize, 1), tier.entryCount());

    // B's fourth chunk fails, as a full volume's would; its manifest still lands.
    tier.writer.?.setPaused(true);
    tier.writer.?.injectFailure("e2/c000003", .write);
    _ = try tier.appendCommit(cache.entries, 600, cache.config, &b_tokens, false, null, s);
    tier.writer.?.setPaused(false);
    tier.drainWriter();
    try testing.expect(tier.writeErrors() > 0);
    try testing.expectEqual(@as(usize, 2), tier.entryCount());

    // The next commit harvests the failure, drops the dead entry, and stores B anew.
    tier.writer.?.injectFailure(null, .write);
    _ = try tier.appendCommit(cache.entries, 600, cache.config, &b_tokens, false, null, s);
    tier.drainWriter();
    var sum: u64 = 0;
    for (tier.entries.items) |e| sum += e.bytes;
    if (tier.total_bytes > sum + 4096) {
        std.debug.print("fx-d5: after a failed chunk write: total_bytes {d}, live entries {d} ({d} entries)\n", .{ tier.total_bytes, sum, tier.entries.items.len });
    }
    try testing.expect(tier.total_bytes <= sum + 4096);
}

test "DiskTier: control — a chunk deleted from a healthy entry is credited from its estimate" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try kv_disk_fixtures.tmpRoot(&tmp, io, &buf);

    var tier = try kv_disk_cache.DiskTier.init(testing.allocator, io, base, "fp-credit", 0, 128);
    defer tier.deinit();
    tier.ssd_first = true;
    tier.armTestSpace(1024 * 1024 * 1024 * 1024, 2048 * 1024 * 1024 * 1024);

    var cache = try KVCache.init(testing.allocator, 2);
    defer cache.deinit();
    try kv_disk_fixtures.fillCache(&cache, s, 2, 600, 8, 0.0, .float32);
    var a_tokens: [600]u32 = undefined;
    for (&a_tokens, 0..) |*t, i| t.* = @intCast(i + 7);
    var b_tokens: [600]u32 = undefined;
    for (&b_tokens, 0..) |*t, i| t.* = @intCast(i + 90_000);

    _ = try tier.appendCommit(cache.entries, 600, cache.config, &a_tokens, false, null, s);
    _ = try tier.appendCommit(cache.entries, 600, cache.config, &b_tokens, false, null, s);
    tier.drainWriter();
    try testing.expectEqual(@as(usize, 2), tier.entryCount());
    const b_id = tier.entries.items[1].id;
    // Remove one of B's chunk files behind the index, then evict B whole.
    var nb: [128]u8 = undefined;
    const name = try std.fmt.bufPrint(&nb, "fp-credit/e{d}/c000003.safetensors", .{b_id});
    kv_disk_fs.testDeleteAt(io, base, name);
    tier.invalidateNewest();
    var sum: u64 = 0;
    for (tier.entries.items) |e| sum += e.bytes;
    if (tier.total_bytes > sum + 1024) {
        std.debug.print("fx-d5: control (no poison): total_bytes {d}, live entries {d}\n", .{ tier.total_bytes, sum });
    }
    try testing.expect(tier.total_bytes <= sum + 1024);
}

test "DiskTier: a lowered budget on a restart cuts a sole entry to the chunks that fit" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try kv_disk_fixtures.tmpRoot(&tmp, io, &buf);
    const total: u64 = 1 << 40;

    var cache = try KVCache.init(testing.allocator, 2);
    defer cache.deinit();
    try kv_disk_fixtures.fillCache(&cache, s, 2, 640, 8, 0.0, .float32);
    var tokens: [640]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);

    var held: u64 = 0;
    {
        var first = try kv_disk_cache.DiskTier.init(testing.allocator, io, base, "fp-cut", 0, 128);
        defer first.deinit();
        first.ssd_first = true;
        first.armTestSpace(total / 2, total);
        _ = try first.appendCommit(cache.entries, 640, cache.config, &tokens, false, null, s);
        first.drainWriter();
        held = first.total_bytes;
    }
    // A cap that holds four of the five chunks: the record is cut to those, not evicted.
    const cap = held * 4 / 5 + 512;
    var second = try kv_disk_cache.DiskTier.init(testing.allocator, io, base, "fp-cut", cap, 128);
    defer second.deinit();
    second.ssd_first = true;
    second.armTestSpace(total / 2, total);
    second.refreshDiskBudget();
    if (second.entryCount() != 1 or second.entries.items[0].kv_len != 512 or second.total_bytes > second.max_bytes) {
        std.debug.print("fx-d5: cut at {d}: {d} entries, kv_len {d}, {d} bytes over {d}\n", .{
            cap, second.entryCount(), if (second.entryCount() == 1) second.entries.items[0].kv_len else 0, second.total_bytes, second.max_bytes,
        });
    }
    try testing.expectEqual(@as(usize, 1), second.entryCount());
    try testing.expectEqual(@as(u32, 512), second.entries.items[0].kv_len);
    try testing.expectEqual(@as(usize, 4), second.entries.items[0].chunk_bytes.len);
    try testing.expect(second.total_bytes <= second.max_bytes);
    var out = try KVCache.init(testing.allocator, 2);
    defer out.deinit();
    try testing.expectEqual(@as(u32, 512), try second.restoreInto(&out, 0, s));
}

test "DiskTier: a lowered cap drops a sole poisoned entry instead of cutting it" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try kv_disk_fixtures.tmpRoot(&tmp, io, &buf);
    const total: u64 = 1 << 40;

    var cache = try KVCache.init(testing.allocator, 2);
    defer cache.deinit();
    try kv_disk_fixtures.fillCache(&cache, s, 2, 640, 8, 0.0, .float32);
    var tokens: [640]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);

    var tier = try kv_disk_cache.DiskTier.init(testing.allocator, io, base, "fp-dead-cap", 0, 128);
    defer tier.deinit();
    tier.ssd_first = true;
    tier.armTestSpace(total / 2, total);
    _ = try tier.appendCommit(cache.entries, 640, cache.config, &tokens, false, null, s);
    tier.drainWriter();
    const id = tier.entries.items[0].id;
    _ = tier.poisonId(id, "test");
    const held = tier.total_bytes;
    try testing.expect(held > 0);
    // A dead entry cannot be restored; honouring the cap means dropping it, not keeping a cut corpse.
    tier.operator_cap = held * 4 / 5 + 512;
    tier.refreshDiskBudget();
    if (tier.entryCount() != 0 or tier.total_bytes != 0) {
        std.debug.print("fx-d5: poisoned sole entry at a lowered cap: {d} entries, {d} bytes\n", .{ tier.entryCount(), tier.total_bytes });
    }
    try testing.expectEqual(@as(usize, 0), tier.entryCount());
    try testing.expectEqual(@as(u64, 0), tier.total_bytes);
}

