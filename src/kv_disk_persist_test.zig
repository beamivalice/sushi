//! SSD prefix cache commit, split-row, spec, and chunk-share tests.

const std = @import("std");
const testing = std.testing;
const mlx = @import("tensor.zig");
const kv_quant = @import("kv_quant.zig");
const trunk = @import("trunk.zig");
const prefix_policy = @import("prefix_policy.zig");
const kv_disk_fs = @import("kv_disk_fs.zig");
const safetensors = @import("safetensors.zig");
const disk = @import("kv_disk_cache.zig");
const util = @import("kv_disk_helpers_test.zig");
const expectError = @import("test_expect.zig").expectError;

const KVCache = trunk.KVCache;
const SSMCacheEntry = trunk.SSMCacheEntry;
const DiskTier = disk.DiskTier;
const IndexEntry = disk.IndexEntry;
const SpecCommit = disk.SpecCommit;
const PersistOutcome = disk.PersistOutcome;
const POINT_GRID = disk.POINT_GRID;
const SSM_DISK_MAX_PER_ENTRY = disk.SSM_DISK_MAX_PER_ENTRY;
const SSM_DISK_MAX_PER_ENTRY_LEGACY = disk.SSM_DISK_MAX_PER_ENTRY_LEGACY;
const RING_DISK_MAX_PER_ENTRY = disk.RING_DISK_MAX_PER_ENTRY;
const commonPrefixLen = disk.commonPrefixLen;

const fillCache = util.fillCache;
const cacheValueAt = util.cacheValueAt;
const cacheBufValueAt = util.cacheBufValueAt;
const tmpRoot = util.tmpRoot;
const ssmArrVal = util.ssmArrVal;
const buildHybridEntries = util.buildHybridEntries;
const freeHybridEntries = util.freeHybridEntries;
const grow_span = util.grow_span;
const growCheckpoint = util.growCheckpoint;
const expectGrowPoint = util.expectGrowPoint;
const commitGrowPoints = util.commitGrowPoints;
const growTier = util.growTier;
const growFileSize = util.growFileSize;
const chunkShareTokens = util.chunkShareTokens;
const wroteKind = util.wroteKind;

test "DiskTier split rows: a split tier keeps each span of rows once, and every point restores the arrays a whole point holds" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    for ([_]bool{ false, true }) |writer| {
        var tmp = std.testing.tmpDir(.{ .iterate = true });
        defer tmp.cleanup();
        var buf: [512]u8 = undefined;
        const base = try tmpRoot(&tmp, io, &buf);
        var tokens: [600]u32 = undefined;
        for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);
        var cache = try KVCache.init(testing.allocator, 3);
        defer cache.deinit();
        try fillCache(&cache, s, 3, 600, 8, 0.0, .float32);
        // The grid, and a prompt-end point past it.
        const points = [_]usize{ 128, 256, 384, 512, 577 };

        var split = try growTier(io, base, "fp-split", true, writer);
        defer split.deinit();
        try commitGrowPoints(&split, &cache, &tokens, &points, s);
        split.drainWriter();
        var whole = try growTier(io, base, "fp-whole", false, writer);
        defer whole.deinit();
        try commitGrowPoints(&whole, &cache, &tokens, &points, s);
        whole.drainWriter();

        const e = &split.entries.items[0];
        try testing.expectEqual(@as(usize, 4), e.grown.len);
        try testing.expectEqual(grow_span, e.grown_span);
        try testing.expectEqualSlices(u32, &.{ 128, 256, 384, 512, 577 }, e.ssm_positions);
        for (points) |p| try expectGrowPoint(&split, e.id, @intCast(p), s);

        // A point's own file is no bigger than a whole one, and the entry as a whole is smaller.
        const we = &whole.entries.items[0];
        for (e.ssm_bytes, we.ssm_bytes) |sb, wb| try testing.expect(sb <= wb);
        var split_total: u64 = 0;
        var whole_total: u64 = 0;
        for (e.ssm_bytes) |b| split_total += b;
        for (e.grown) |b| split_total += b;
        for (we.ssm_bytes) |b| whole_total += b;
        try testing.expect(split_total < whole_total);
        // A point on the grid keeps no rows of its own.
        try testing.expect(e.ssm_bytes[3] < e.ssm_bytes[4]);
        // The whole tier's entry has no segment and keeps the old layout.
        try testing.expectEqual(@as(usize, 0), we.grown.len);
        const seg = try std.fmt.allocPrint(testing.allocator, "{s}/fp-whole/e{d}/g00001.safetensors", .{ base, we.id });
        defer testing.allocator.free(seg);
        try testing.expect(kv_disk_fs.testStat(io, seg) == null);
    }
}

test "DiskTier split rows: retention drops a point's file and never the rows a kept point leans on" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);
    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);
    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    try fillCache(&cache, s, 3, 600, 8, 0.0, .float32);

    var id: u64 = 0;
    {
        var tier = try growTier(io, base, "fp-drop", true, false);
        defer tier.deinit();
        tier.ssm_max_per_entry = 3;
        try commitGrowPoints(&tier, &cache, &tokens, &.{ 128, 256, 384, 512, 577 }, s);
        const e = &tier.entries.items[0];
        id = e.id;
        // The newest and the oldest stay; the interior thins.
        try testing.expectEqual(@as(usize, 3), e.ssm_positions.len);
        try testing.expectEqual(@as(u32, 128), e.ssm_positions[0]);
        try testing.expectEqual(@as(u32, 577), e.ssm_positions[2]);
        // All four segments stay though the point at 512 may be gone.
        try testing.expectEqual(@as(usize, 4), e.grown.len);
        for (1..5) |j| {
            var name_buf: [32]u8 = undefined;
            const name = try std.fmt.bufPrint(&name_buf, "g{d:0>5}.safetensors", .{j});
            try testing.expect(growFileSize(&tier, tier.root, id, name) != null);
        }
        for (e.ssm_positions) |p| try expectGrowPoint(&tier, id, p, s);
    }
    // After a restart the kept points restore from the same files.
    var again = try growTier(io, base, "fp-drop", true, false);
    defer again.deinit();
    const e = &again.entries.items[0];
    try testing.expectEqual(@as(usize, 3), e.ssm_positions.len);
    try testing.expectEqual(@as(usize, 4), e.grown.len);
    for (e.ssm_positions) |p| try expectGrowPoint(&again, id, p, s);
}

test "DiskTier split rows: a commit that extends an entry appends row segments and leaves the earlier ones untouched" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    for ([_]bool{ false, true }) |writer| {
        var tmp = std.testing.tmpDir(.{ .iterate = true });
        defer tmp.cleanup();
        var buf: [512]u8 = undefined;
        const base = try tmpRoot(&tmp, io, &buf);
        var tokens: [600]u32 = undefined;
        for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);
        var tier = try growTier(io, base, "fp-extend", true, writer);
        defer tier.deinit();

        var first = try KVCache.init(testing.allocator, 3);
        defer first.deinit();
        try fillCache(&first, s, 3, 520, 8, 0.0, .float32);
        try commitGrowPoints(&tier, &first, tokens[0..520], &.{ 128, 256, 384 }, s);
        tier.drainWriter();
        const id = tier.entries.items[0].id;
        try testing.expectEqual(@as(usize, 3), tier.entries.items[0].grown.len);
        const seg1 = try std.fmt.allocPrint(testing.allocator, "{s}/e{d}/g00001.safetensors", .{ tier.root, id });
        defer testing.allocator.free(seg1);
        const before = kv_disk_fs.testStat(io, seg1).?;
        const bytes_before = tier.entries.items[0].grown[0];

        var second = try KVCache.init(testing.allocator, 3);
        defer second.deinit();
        try fillCache(&second, s, 3, 600, 8, 0.0, .float32);
        try commitGrowPoints(&tier, &second, &tokens, &.{ 512, 577 }, s);
        tier.drainWriter();
        try testing.expectEqual(@as(usize, 1), tier.entryCount());
        const e = &tier.entries.items[0];
        try testing.expectEqual(id, e.id);
        try testing.expectEqual(@as(usize, 4), e.grown.len);
        try testing.expectEqual(bytes_before, e.grown[0]);
        const after = kv_disk_fs.testStat(io, seg1).?;
        try testing.expectEqual(before.inode, after.inode);
        try testing.expectEqual(before.mtime_ns, after.mtime_ns);
        try testing.expectEqualSlices(u32, &.{ 128, 256, 384, 512, 577 }, e.ssm_positions);
        // The old points and the new ones read back the arrays a full capture holds.
        for (e.ssm_positions) |p| try expectGrowPoint(&tier, id, p, s);
    }
}

test "DiskTier split rows: an entry's bill is the bytes its files hold, through a commit, a scan and an eviction" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);
    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);
    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    try fillCache(&cache, s, 3, 520, 8, 0.0, .float32);

    var tier = try growTier(io, base, "fp-bill", true, false);
    try commitGrowPoints(&tier, &cache, tokens[0..520], &.{ 128, 256, 384 }, s);
    var second = try KVCache.init(testing.allocator, 3);
    defer second.deinit();
    try fillCache(&second, s, 3, 600, 8, 0.0, .float32);
    try commitGrowPoints(&tier, &second, &tokens, &.{ 512, 577 }, s);

    const dir = try std.fmt.allocPrint(testing.allocator, "{s}/e{d}", .{ tier.root, tier.entries.items[0].id });
    defer testing.allocator.free(dir);
    const on_disk = struct {
        fn total(dir_path: []const u8, io_: std.Io) !u64 {
            const names = try kv_disk_fs.testList(io_, dir_path);
            defer kv_disk_fs.Fs.freeEntries(testing.allocator, names);
            var sum: u64 = 0;
            for (names) |ent| {
                if (ent.is_dir or std.mem.eql(u8, ent.name, "meta.json")) continue;
                const p = try std.fmt.allocPrint(testing.allocator, "{s}/{s}", .{ dir_path, ent.name });
                defer testing.allocator.free(p);
                sum += kv_disk_fs.testSize(io_, p).?;
            }
            return sum;
        }
    };
    const written = try on_disk.total(dir, io);
    try testing.expectEqual(written, tier.entries.items[0].bytes);
    try testing.expectEqual(written, tier.total_bytes);
    // The estimate a commit is gated on never undercounts a point's own file.
    for (tier.entries.items[0].ssm_positions, tier.entries.items[0].ssm_bytes) |p, b| {
        var cp = try growCheckpoint(s, p);
        defer cp.deinit(testing.allocator);
        try testing.expect(tier.pointFileBytes(&cp) + 1024 >= b);
    }
    tier.deinit();

    var scanned = try growTier(io, base, "fp-bill", true, false);
    defer scanned.deinit();
    try testing.expectEqual(written, scanned.entries.items[0].bytes);
    try testing.expectEqual(written, scanned.total_bytes);
    scanned.removeAt(0);
    try testing.expectEqual(@as(u64, 0), scanned.total_bytes);
}

/// A tier that may link a donor's files (`chunkShareDonor`), with the grown spec of `growTier`.
fn shareGrowTier(io: std.Io, base: []const u8, fp: []const u8, writer: bool) !DiskTier {
    var tier = try growTier(io, base, fp, true, writer);
    tier.ssd_first = true;
    tier.armTestSpace(1024 * 1024 * 1024 * 1024, 2048 * 1024 * 1024 * 1024);
    return tier;
}

fn growSegStat(io: std.Io, tier: *const DiskTier, id: u64, j: usize) ?kv_disk_fs.Stat {
    var buf: [1024]u8 = undefined;
    const p = std.fmt.bufPrint(&buf, "{s}/e{d}/g{d:0>5}.safetensors", .{ tier.root, id, j }) catch return null;
    return kv_disk_fs.testStat(io, p);
}

/// Bytes the tier's entry directories hold, a hard-linked file once (meta.json aside).
fn uniqueDirBytes(io: std.Io, tier: *const DiskTier) !u64 {
    var seen = std.AutoHashMap(u64, void).init(testing.allocator);
    defer seen.deinit();
    var sum: u64 = 0;
    for (tier.entries.items) |*e| {
        const dir = try std.fmt.allocPrint(testing.allocator, "{s}/e{d}", .{ tier.root, e.id });
        defer testing.allocator.free(dir);
        const names = try kv_disk_fs.testList(io, dir);
        defer kv_disk_fs.Fs.freeEntries(testing.allocator, names);
        for (names) |ent| {
            if (ent.is_dir or std.mem.eql(u8, ent.name, "meta.json")) continue;
            const p = try std.fmt.allocPrint(testing.allocator, "{s}/{s}", .{ dir, ent.name });
            defer testing.allocator.free(p);
            const st = kv_disk_fs.testStat(io, p).?;
            if ((try seen.getOrPut(@intCast(st.inode))).found_existing) continue;
            sum += st.size;
        }
    }
    return sum;
}

/// The tokens of a conversation that rolled back to `shared` tokens and went on with other ones.
fn divergedTokens(shared: usize) [600]u32 {
    var out: [600]u32 = undefined;
    for (&out, 0..) |*t, i| t.* = if (i < shared) @intCast(i + 7) else @intCast(9000 + i);
    return out;
}

/// Commits a donor of 520 tokens with points on the 128-token grid, then an heir of 600 that shares `shared` tokens.
fn commitDonorAndHeir(tier: *DiskTier, s: mlx.mlx_stream, shared: usize, heir_points: []const usize) !void {
    var donor_cache = try KVCache.init(testing.allocator, 3);
    defer donor_cache.deinit();
    try fillCache(&donor_cache, s, 3, 520, 8, 0.0, .float32);
    var a_tokens: [520]u32 = undefined;
    for (&a_tokens, 0..) |*t, i| t.* = @intCast(i + 7);
    try commitGrowPoints(tier, &donor_cache, &a_tokens, &.{ 128, 256, 384, 512 }, s);
    tier.drainWriter();
    const b_tokens = divergedTokens(shared);
    var heir_cache = try KVCache.init(testing.allocator, 3);
    defer heir_cache.deinit();
    try fillCache(&heir_cache, s, 3, 600, 8, 0.0, .float32);
    try commitGrowPoints(tier, &heir_cache, &b_tokens, heir_points, s);
    tier.drainWriter();
}

test "DiskTier row-segment share: an heir links the donor's whole segments inside the shared prefix and writes the rest" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    for ([_]bool{ false, true }) |writer| {
        var tmp = std.testing.tmpDir(.{ .iterate = true });
        defer tmp.cleanup();
        var buf: [512]u8 = undefined;
        const base = try tmpRoot(&tmp, io, &buf);
        var tier = try shareGrowTier(io, base, "fp-gshare", writer);
        defer tier.deinit();
        // Rows 0..400 are shared: spans 1..3 (to 384) lie inside it, span 4 (to 512) straddles the divergence.
        try commitDonorAndHeir(&tier, s, 400, &.{ 512, 577 });
        const donor_id = tier.entries.items[0].id;
        try testing.expectEqual(@as(usize, 2), tier.entryCount());
        const heir = &tier.entries.items[1];
        const heir_id = heir.id;
        try testing.expectEqual(@as(u32, 3), heir.inherited_grown);
        try testing.expectEqual(@as(usize, 4), heir.grown.len);
        for (1..4) |j| {
            const st = growSegStat(io, &tier, heir.id, j).?;
            try testing.expectEqual(@as(u64, 2), @as(u64, @intCast(st.nlink)));
            try testing.expectEqual(growSegStat(io, &tier, donor_id, j).?.inode, st.inode);
            try testing.expectEqual(tier.entries.items[0].grown[j - 1], heir.grown[j - 1]);
        }
        try testing.expectEqual(@as(u64, 1), @as(u64, @intCast(growSegStat(io, &tier, heir.id, 4).?.nlink)));
        // The heir's points read back the arrays a full capture holds, linked rows included.
        for (heir.ssm_positions) |p| try expectGrowPoint(&tier, heir.id, p, s);

        // A linked segment is billed once: the tier's bill is the bytes the directories hold.
        try testing.expectEqual(try uniqueDirBytes(io, &tier), tier.total_bytes);

        // Evicting the donor frees none of the linked segments, and the heir restores from them.
        tier.removeAt(0);
        const kept = &tier.entries.items[0];
        try testing.expectEqual(heir_id, kept.id);
        for (1..4) |j| try testing.expectEqual(@as(u64, 1), @as(u64, @intCast(growSegStat(io, &tier, kept.id, j).?.nlink)));
        for (kept.ssm_positions) |p| try expectGrowPoint(&tier, kept.id, p, s);
        try testing.expectEqual(try uniqueDirBytes(io, &tier), tier.total_bytes);
    }
}

test "DiskTier: an evicted record leaves its highest point inside the prefix a survivor shares to that survivor" {
    // An heir keeps points only past where it diverged; once the oldest record went, a request that changed an
    // early image found no point below the change and prefilled 300k tokens cold.
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);
    var probe: [600]u32 = undefined;
    for (&probe, 0..) |*t, i| t.* = if (i < 400) @intCast(i + 7) else @intCast(20000 + i);
    var heir_id: u64 = 0;
    {
        var tier = try growTier(io, base, "fp-bequeath", false, false);
        defer tier.deinit();
        tier.ssd_first = true;
        tier.armTestSpace(1024 * 1024 * 1024 * 1024, 2048 * 1024 * 1024 * 1024);
        try commitDonorAndHeir(&tier, s, 450, &.{577});
        heir_id = tier.entries.items[1].id;
        tier.max_bytes = tier.budgetBytes() - 1;
        tier.gcToBudget();
        try testing.expectEqual(@as(usize, 1), tier.entryCount());
        const m = tier.bestHybridMatch(&probe, false, kv_quant.KVQuantConfig.dense, std.math.maxInt(u32), .{}) orelse return error.TestExpectedMatch;
        try testing.expectEqual(heir_id, tier.entries.items[m.idx].id);
        try testing.expectEqual(@as(u32, 384), m.cp);
        try expectGrowPoint(&tier, heir_id, 384, s);
        try testing.expectEqual(try uniqueDirBytes(io, &tier), tier.total_bytes);
    }
    var again = try growTier(io, base, "fp-bequeath", false, false);
    defer again.deinit();
    try testing.expectEqualSlices(u32, &.{ 384, 577 }, again.entries.items[0].ssm_positions);
    try testing.expectEqual(try uniqueDirBytes(io, &again), again.total_bytes);
}

test "DiskTier row-segment share: an evicted split-row record bequeaths its highest shared point to a survivor that links its segments" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);
    var probe: [600]u32 = undefined;
    for (&probe, 0..) |*t, i| t.* = if (i < 400) @intCast(i + 7) else @intCast(20000 + i);
    var heir_id: u64 = 0;
    {
        var tier = try shareGrowTier(io, base, "fp-bequeath-split", false);
        defer tier.deinit();
        try commitDonorAndHeir(&tier, s, 450, &.{577});
        heir_id = tier.entries.items[1].id;
        tier.max_bytes = tier.budgetBytes() - 1;
        tier.gcToBudget();
        try testing.expectEqual(@as(usize, 1), tier.entryCount());
        const m = tier.bestHybridMatch(&probe, false, kv_quant.KVQuantConfig.dense, std.math.maxInt(u32), .{}) orelse return error.TestExpectedMatch;
        try testing.expectEqual(heir_id, tier.entries.items[m.idx].id);
        try testing.expectEqual(@as(u32, 384), m.cp);
        try expectGrowPoint(&tier, heir_id, 384, s);
        try testing.expectEqual(try uniqueDirBytes(io, &tier), tier.total_bytes);
    }
    var again = try shareGrowTier(io, base, "fp-bequeath-split", false);
    defer again.deinit();
    try testing.expectEqualSlices(u32, &.{ 384, 577 }, again.entries.items[0].ssm_positions);
    try testing.expectEqual(try uniqueDirBytes(io, &again), again.total_bytes);
}

test "DiskTier row-segment share: an evicted split-row record leaves no point to a survivor that wrote its own rows under another image" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    const img_at: u32 = 40;
    const k1: u64 = 0x1111_AAAA;
    const k2: u64 = 0x2222_BBBB;
    const chain = [_]prefix_policy.MediaSpan{ .{ .start = img_at, .key = k1 }, .{ .start = 420, .key = k2 } };
    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);
    // The same token ids under another image: the heir's rows past the image start are its own. Arm 0 names no
    // chain, so it links no chunk and no segment; arm 1 links the chunks below its second image but its rows are
    // restored elsewhere (`rows_base` 0), so only the segments differ.
    for (0..2) |arm| {
        var tmp = std.testing.tmpDir(.{ .iterate = true });
        defer tmp.cleanup();
        var buf: [512]u8 = undefined;
        const base = try tmpRoot(&tmp, io, &buf);
        var tier = try shareGrowTier(io, base, "fp-bequeath-split-other-image", false);
        defer tier.deinit();
        for ([_]usize{ 520, 600 }, [_]u64{ k1, k2 }, [_][]const usize{ &.{ 128, 256, 384, 512 }, &.{577} }) |len, key, pos| {
            const heir = len == 600;
            var cache = try KVCache.init(testing.allocator, 3);
            defer cache.deinit();
            try fillCache(&cache, s, 3, @intCast(len), 8, 0.0, .float32);
            const cps = try testing.allocator.alloc(trunk.SSMCheckpoint, pos.len);
            defer testing.allocator.free(cps);
            for (cps, pos) |*cp, p| cp.* = try growCheckpoint(s, p);
            defer for (cps) |*cp| cp.deinit(testing.allocator);
            if (heir and arm == 1) tier.rows_base = 0;
            _ = try tier.appendCommitWith(.{
                .kv_entries = cache.entries,
                .step = len,
                .config = cache.config,
                .tokens = tokens[0..len],
                .has_tools = false,
                .ssm_checkpoints = cps,
                .vision_key = key,
                .media_start = img_at,
                .media_chain = if (arm == 0) &.{} else if (heir) &chain else chain[0..1],
            }, s, .{ .whole = true });
        }
        try testing.expectEqual(@as(usize, 2), tier.entryCount());
        try testing.expectEqual(@as(u32, 0), tier.entries.items[1].inherited_grown);
        try testing.expectEqual(@as(u32, if (arm == 0) 0 else 3), tier.entries.items[1].inherited_chunks);

        tier.max_bytes = tier.budgetBytes() - 1;
        tier.gcToBudget();
        try testing.expectEqual(@as(usize, 1), tier.entryCount());
        try testing.expectEqualSlices(u32, &.{577}, tier.entries.items[0].ssm_positions);
        try testing.expectEqual(try uniqueDirBytes(io, &tier), tier.total_bytes);
    }
}

test "DiskTier: cutting a sole entry below its first media row clears its media stamp so text prompts share it" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);
    var tier = try shareGrowTier(io, base, "fp-cut-media", false);
    defer tier.deinit();
    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    try fillCache(&cache, s, 3, 520, 8, 0.0, .float32);
    var tokens: [520]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);
    var cps: [4]trunk.SSMCheckpoint = undefined;
    for (&cps, [_]usize{ 128, 256, 384, 512 }) |*cp, p| cp.* = try growCheckpoint(s, p);
    defer for (&cps) |*cp| cp.deinit(testing.allocator);
    _ = try tier.appendCommitWith(.{
        .kv_entries = cache.entries,
        .step = tokens.len,
        .config = cache.config,
        .tokens = &tokens,
        .has_tools = false,
        .ssm_checkpoints = &cps,
        .vision_key = 0xAA11,
        .media_start = 300,
    }, s, .{ .whole = true });
    tier.cutEntryTo(0, 256);
    try testing.expectEqual(@as(u32, 256), tier.entries.items[0].kv_len);
    try testing.expectEqual(@as(u64, 0), tier.entries.items[0].vision_key);
    try testing.expectEqual(@as(?u32, null), tier.entries.items[0].media_start);
}

test "DiskTier row-segment share: multi-image media_chain links segments past image 1 and bequeaths grid points across eviction" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);
    var tier = try shareGrowTier(io, base, "fp-multi-img-chain", false);
    defer tier.deinit();
    const k1: u64 = 0x1111_AAAA;
    const k2: u64 = 0x2222_BBBB;
    const img1_at: u32 = 40;
    const img2_at: u32 = 420;
    const chain = [_]prefix_policy.MediaSpan{
        .{ .start = img1_at, .key = k1 },
        .{ .start = img2_at, .key = k2 },
    };

    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);
    var c1 = try KVCache.init(testing.allocator, 3);
    defer c1.deinit();
    try fillCache(&c1, s, 3, 520, 8, 0.0, .float32);
    var cps1: [4]trunk.SSMCheckpoint = undefined;
    for (&cps1, [_]usize{ 128, 256, 384, 512 }) |*cp, p| cp.* = try growCheckpoint(s, p);
    defer for (&cps1) |*cp| cp.deinit(testing.allocator);
    _ = try tier.appendCommitWith(.{
        .kv_entries = c1.entries,
        .step = 520,
        .config = c1.config,
        .tokens = tokens[0..520],
        .has_tools = false,
        .ssm_checkpoints = &cps1,
        .vision_key = k1,
        .media_start = img1_at,
        .media_chain = chain[0..1],
    }, s, .{ .whole = true });

    var c2 = try KVCache.init(testing.allocator, 3);
    defer c2.deinit();
    try fillCache(&c2, s, 3, 600, 8, 0.0, .float32);
    var cps2: [1]trunk.SSMCheckpoint = .{try growCheckpoint(s, 577)};
    defer cps2[0].deinit(testing.allocator);
    _ = try tier.appendCommitWith(.{
        .kv_entries = c2.entries,
        .step = 600,
        .config = c2.config,
        .tokens = &tokens,
        .has_tools = false,
        .ssm_checkpoints = &cps2,
        .vision_key = k2,
        .media_start = img1_at,
        .media_chain = &chain,
    }, s, .{ .whole = true });

    try testing.expectEqual(@as(usize, 2), tier.entryCount());
    // All 3 whole spans before image 2 (128, 256, 384) are inherited past image 1 (at 40).
    try testing.expectEqual(@as(u32, 3), tier.entries.items[1].inherited_grown);
    try testing.expectEqual(@as(u32, 3), tier.entries.items[1].inherited_chunks);
    try testing.expectEqual(try uniqueDirBytes(io, &tier), tier.total_bytes);

    // Evicting entry 1 bequeaths its grid point at 384 to entry 2 because segments 1..3 are hard-linked.
    tier.max_bytes = tier.budgetBytes() - 1;
    tier.gcToBudget();
    try testing.expectEqual(@as(usize, 1), tier.entryCount());
    try testing.expectEqualSlices(u32, &.{ 384, 577 }, tier.entries.items[0].ssm_positions);
    try expectGrowPoint(&tier, tier.entries.items[0].id, 384, s);
    try testing.expectEqual(try uniqueDirBytes(io, &tier), tier.total_bytes);
}

test "DiskTier row-segment share: a record cut before the second image links the segments it restored from a two-image entry" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);
    var tier = try shareGrowTier(io, base, "fp-restored-seg", false);
    defer tier.deinit();
    const k1: u64 = 0x1111_AAAA;
    const k2: u64 = 0x2222_BBBB;
    const chain = [_]prefix_policy.MediaSpan{ .{ .start = 40, .key = k1 }, .{ .start = 540, .key = k2 } };
    var tokens: [700]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);
    var donor_cache = try KVCache.init(testing.allocator, 3);
    defer donor_cache.deinit();
    try fillCache(&donor_cache, s, 3, 700, 8, 0.0, .float32);
    var donor_cps: [5]trunk.SSMCheckpoint = undefined;
    for (&donor_cps, [_]usize{ 128, 256, 384, 512, 640 }) |*cp, p| cp.* = try growCheckpoint(s, p);
    defer for (&donor_cps) |*cp| cp.deinit(testing.allocator);
    _ = try tier.appendCommitWith(.{
        .kv_entries = donor_cache.entries,
        .step = 700,
        .config = donor_cache.config,
        .tokens = &tokens,
        .has_tools = false,
        .ssm_checkpoints = &donor_cps,
        .vision_key = k2,
        .media_start = 40,
        .media_chain = &chain,
    }, s, .{ .whole = true });
    const donor_id = tier.entries.items[0].id;

    // The same request cut at 520, before its second image: the stamp is image 1's, which the two-image entry does
    // not carry, so only the rows the request restored from that entry say what its segments hold.
    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    try fillCache(&cache, s, 3, 520, 8, 0.0, .float32);
    var cps: [1]trunk.SSMCheckpoint = .{try growCheckpoint(s, 512)};
    defer cps[0].deinit(testing.allocator);
    _ = try tier.appendCommitWith(.{
        .kv_entries = cache.entries,
        .step = 520,
        .config = cache.config,
        .tokens = tokens[0..520],
        .has_tools = false,
        .ssm_checkpoints = &cps,
        .vision_key = k1,
        .media_start = 40,
        .media_chain = &chain,
        .restored = .{ .id = donor_id, .rows = 512 },
    }, s, .{ .whole = true });
    try testing.expectEqual(@as(usize, 2), tier.entryCount());
    const heir = &tier.entries.items[1];
    try testing.expectEqual(@as(u32, 4), heir.inherited_grown);
    for (1..5) |j| try testing.expectEqual(growSegStat(io, &tier, donor_id, j).?.inode, growSegStat(io, &tier, heir.id, j).?.inode);
    try expectGrowPoint(&tier, heir.id, 512, s);
    try testing.expectEqual(try uniqueDirBytes(io, &tier), tier.total_bytes);
}

test "DiskTier: an evicted record leaves no point to an entry whose rows below it are its own" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);
    var tier = try growTier(io, base, "fp-bequeath-own", false, false);
    defer tier.deinit();
    // The synchronous legacy arm shares no chunk: the second record wrote its own rows.
    try commitDonorAndHeir(&tier, s, 450, &.{577});
    try testing.expectEqual(@as(u32, 0), tier.entries.items[1].inherited_chunks);
    tier.max_bytes = tier.budgetBytes() - 1;
    tier.gcToBudget();
    try testing.expectEqualSlices(u32, &.{577}, tier.entries.items[0].ssm_positions);
}

test "DiskTier row-segment share: a scan accepts linked segments and bills each once; removing the last owner frees them" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);
    var heir_id: u64 = 0;
    {
        var tier = try shareGrowTier(io, base, "fp-gscan", false);
        defer tier.deinit();
        try commitDonorAndHeir(&tier, s, 400, &.{ 512, 577 });
        heir_id = tier.entries.items[1].id;
    }
    var scanned = try shareGrowTier(io, base, "fp-gscan", false);
    defer scanned.deinit();
    try testing.expectEqual(@as(usize, 2), scanned.entryCount());
    try testing.expectEqual(try uniqueDirBytes(io, &scanned), scanned.total_bytes);
    for (scanned.entries.items) |*e| {
        if (e.id != heir_id) continue;
        try testing.expectEqual(@as(u32, 3), e.inherited_grown);
        try testing.expectEqual(@as(usize, 4), e.grown.len);
        for (e.ssm_positions) |p| try expectGrowPoint(&scanned, e.id, p, s);
    }
    // Either owner may go first; the bytes leave with the last link.
    scanned.removeAt(0);
    try testing.expectEqual(try uniqueDirBytes(io, &scanned), scanned.total_bytes);
    scanned.removeAt(0);
    try testing.expectEqual(@as(u64, 0), scanned.total_bytes);
}

test "DiskTier row-segment share: the segments come from the entry that holds them, not from the newer entry that shares more chunks" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);
    var tier = try shareGrowTier(io, base, "fp-gpick", false);
    defer tier.deinit();
    // A holds the segments. B is a later turn that diverged from A at 450 and wrote no point, so it holds none.
    try commitDonorAndHeir(&tier, s, 450, &.{});
    try testing.expectEqual(@as(usize, 0), tier.entries.items[1].grown.len);
    // C continues B for 520 tokens: B shares more chunks with it than A does, A more segments.
    var c_tokens: [600]u32 = undefined;
    for (&c_tokens, 0..) |*t, i| t.* = if (i < 450) @intCast(i + 7) else if (i < 520) @intCast(9000 + i) else @intCast(20000 + i);
    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    try fillCache(&cache, s, 3, 600, 8, 0.0, .float32);
    try commitGrowPoints(&tier, &cache, &c_tokens, &.{ 512, 577 }, s);
    tier.drainWriter();
    const c = &tier.entries.items[2];
    try testing.expectEqual(@as(u32, 3), c.inherited_grown);
    try testing.expectEqual(@as(usize, 4), c.grown.len);
    try testing.expectEqual(growSegStat(io, &tier, tier.entries.items[0].id, 1).?.inode, growSegStat(io, &tier, c.id, 1).?.inode);
    for (c.ssm_positions) |p| try expectGrowPoint(&tier, c.id, p, s);
}

test "DiskTier row-segment share: only the segments below the rows the heir took from a stored entry are linked, the span it recomputed is written fresh" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);
    var tier = try shareGrowTier(io, base, "fp-gbase", false);
    defer tier.deinit();
    // The heir shares 400 tokens but restored at 256: span 3 (256..384) holds rows it recomputed.
    tier.rows_base = 256;
    try commitDonorAndHeir(&tier, s, 400, &.{ 512, 577 });
    const heir = &tier.entries.items[1];
    try testing.expectEqual(@as(u32, 2), heir.inherited_grown);
    try testing.expectEqual(@as(usize, 4), heir.grown.len);
    try testing.expectEqual(@as(u64, 2), @as(u64, @intCast(growSegStat(io, &tier, heir.id, 2).?.nlink)));
    try testing.expectEqual(@as(u64, 1), @as(u64, @intCast(growSegStat(io, &tier, heir.id, 3).?.nlink)));
    for (heir.ssm_positions) |p| try expectGrowPoint(&tier, heir.id, p, s);
}

test "DiskTier row-segment share: a divergence inside the first span links nothing" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);
    var tier = try shareGrowTier(io, base, "fp-gnone", true);
    defer tier.deinit();
    try commitDonorAndHeir(&tier, s, 100, &.{512});
    const heir = &tier.entries.items[1];
    try testing.expectEqual(@as(u32, 0), heir.inherited_grown);
    try testing.expectEqual(@as(usize, 4), heir.grown.len);
    for (1..5) |j| try testing.expectEqual(@as(u64, 1), @as(u64, @intCast(growSegStat(io, &tier, heir.id, j).?.nlink)));
    for (heir.ssm_positions) |p| try expectGrowPoint(&tier, heir.id, p, s);
}

test "DiskTier split rows: a lost row segment drops the points that lean on it and keeps the rest" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);
    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);
    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    try fillCache(&cache, s, 3, 600, 8, 0.0, .float32);
    var id: u64 = 0;
    {
        var tier = try growTier(io, base, "fp-lost", true, false);
        defer tier.deinit();
        try commitGrowPoints(&tier, &cache, &tokens, &.{ 100, 128, 256, 384, 577 }, s);
        id = tier.entries.items[0].id;
    }
    const lost = try std.fmt.allocPrint(testing.allocator, "fp-lost/e{d}/g00003.safetensors", .{id});
    defer testing.allocator.free(lost);
    try kv_disk_fs.testWriteAt(io, base, lost, "trunc");
    var tier = try growTier(io, base, "fp-lost", true, false);
    defer tier.deinit();
    const e = &tier.entries.items[0];
    try testing.expectEqual(@as(usize, 2), e.grown.len);
    try testing.expectEqualSlices(u32, &.{ 100, 128, 256 }, e.ssm_positions);
    for (e.ssm_positions) |p| try expectGrowPoint(&tier, id, p, s);
}

test "DiskTier split rows: a tier with no split, or points with no growing arrays, writes the layout every other arch reads" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);
    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);
    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    try fillCache(&cache, s, 3, 600, 8, 0.0, .float32);

    var plain = try growTier(io, base, "fp-plain", false, false);
    defer plain.deinit();
    try commitGrowPoints(&plain, &cache, &tokens, &.{ 128, 384 }, s);
    // Every point is one self-contained file and the manifest names no segment.
    try testing.expectEqual(@as(usize, 0), plain.entries.items[0].grown.len);
    const meta_path = try std.fmt.allocPrint(testing.allocator, "{s}/e{d}/meta.json", .{ plain.root, plain.entries.items[0].id });
    defer testing.allocator.free(meta_path);
    const meta = kv_disk_fs.testRead(io, meta_path, 64 * 1024).?;
    defer testing.allocator.free(meta);
    try testing.expect(std.mem.indexOf(u8, meta, "grown") == null);
    try testing.expect(std.mem.indexOf(u8, meta, "\"v\":4") != null);
    try testing.expect(growFileSize(&plain, plain.root, plain.entries.items[0].id, "g00001.safetensors") == null);
    for (plain.entries.items[0].ssm_positions) |p| try expectGrowPoint(&plain, plain.entries.items[0].id, p, s);

    // A split tier whose layers keep no rows stores the same whole points.
    var none = try DiskTier.init(testing.allocator, io, base, "fp-none", 0, 128);
    defer none.deinit();
    none.ssm_max_per_entry = 160;
    try none.setGrownSpec(grow_span, &[_]u32{ 0, 0, 0, 0 }, 0);
    try commitGrowPoints(&none, &cache, &tokens, &.{ 128, 384 }, s);
    try testing.expectEqual(@as(usize, 0), none.entries.items[0].grown.len);
    try testing.expectEqualSlices(u64, plain.entries.items[0].ssm_bytes, none.entries.items[0].ssm_bytes);
}

test "DiskTier: SSM checkpoints persist incrementally under the flush byte cap" {
    // The per-flush byte cap covers BOTH chunks and checkpoints so a big 27B
    // turn never stalls the next request. Under a 1-byte cap the entry
    // persists one unit at a time and reports incomplete until KV + every
    // eligible checkpoint have landed.
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-ssmcap", 0, 128);
    defer tier.deinit();
    tier.max_flush_bytes = 1; // one chunk/checkpoint per flush

    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    try fillCache(&cache, s, 3, 600, 8, 0.0, .float32);
    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);
    var src128 = buildHybridEntries(s, 100.0, 500.0);
    defer freeHybridEntries(&src128);
    var src512 = buildHybridEntries(s, 300.0, 700.0);
    defer freeHybridEntries(&src512);
    var cps = [_]trunk.SSMCheckpoint{
        try trunk.captureSsmCheckpoint(testing.allocator, &src128, 128, s),
        try trunk.captureSsmCheckpoint(testing.allocator, &src512, 512, s),
    };
    defer for (&cps) |*cp| cp.deinit(testing.allocator);

    // Drive to completion; it must take multiple flushes and only report
    // complete once BOTH checkpoints are on disk.
    var complete: PersistOutcome = .partial;
    var guard: u32 = 0;
    while (guard < 40) : (guard += 1) {
        complete = try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, &cps, s);
        if (complete == .persisted) break;
    }
    try testing.expectEqual(PersistOutcome.persisted, complete);
    const e = &tier.entries.items[0];
    try testing.expectEqual(@as(u32, 600), e.kv_len);
    try testing.expectEqual(@as(usize, 2), e.ssm_positions.len);
    try testing.expectEqual(@as(u32, 128), e.ssm_positions[0]);
    try testing.expectEqual(@as(u32, 512), e.ssm_positions[1]);

    // The incrementally-persisted checkpoints restore correctly.
    var cache2 = try KVCache.init(testing.allocator, 3);
    defer cache2.deinit();
    var dst: [3]SSMCacheEntry = .{
        .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
        .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
        .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
    };
    defer freeHybridEntries(&dst);
    try testing.expectEqual(@as(u32, 512), try tier.restoreIntoHybrid(&cache2, &dst, 0, 512, s));
    try testing.expectEqual(@as(f32, 300.0), ssmArrVal(dst[0].conv_state, 0, s));
    try testing.expectEqual(@as(f32, 700.0), ssmArrVal(dst[0].ssm_state, 0, s));
}

test "DiskTier: short caches are never persisted" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-skip", 0, 128);
    defer tier.deinit();

    // Below MIN_PERSIST_TOKENS → skipped.
    var cache = try KVCache.init(testing.allocator, 1);
    defer cache.deinit();
    try fillCache(&cache, s, 1, 128, 8, 0.0, .float32);
    var tokens: [128]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i);
    _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, null, s);
    try testing.expectEqual(@as(usize, 0), tier.entryCount());
}

test "DiskTier: v4 spec snapshots round-trip; geometry mismatches decline; v3 restores clean" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-spec", 0, 128);

    var cache = try KVCache.init(testing.allocator, 2);
    defer cache.deinit();
    try fillCache(&cache, s, 2, 600, 8, 0.0, .float32);
    // MTP committed history: 2 layers, 590 (the deferred-stash lag), base 0.
    var mtp = try KVCache.init(testing.allocator, 2);
    defer mtp.deinit();
    try fillCache(&mtp, s, 2, 590, 8, 9.5, .float32);

    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);
    _ = try tier.appendCommitWithSpec(
        cache.entries,
        cache.step,
        cache.config,
        &tokens,
        false,
        null,
        .{ .entries = mtp.entries, .step = mtp.step, .config = mtp.config, .base_pos = 0 },
        s,
    );
    try testing.expect(tier.entries.items[0].spec_bytes > 0);

    // Restart shape: a fresh tier over the same root re-reads the spec meta.
    tier.deinit();
    var tier2 = try DiskTier.init(testing.allocator, io, base, "fp-spec", 0, 128);
    try testing.expectEqual(@as(usize, 1), tier2.entryCount());
    const m = tier2.bestMatch(&tokens, false, kv_quant.KVQuantConfig.dense, .{}).?;

    var loaded = tier2.loadSpecSnap(m.idx, 2, kv_quant.KVQuantConfig.dense) orelse
        return error.TestExpectedSpecSnap;
    try testing.expectEqual(@as(usize, 0), loaded.base);
    try testing.expectEqual(@as(usize, 590), loaded.snap.step);
    var mtp2 = try KVCache.init(testing.allocator, 2);
    defer mtp2.deinit();
    try mtp2.restore(&loaded.snap);
    loaded.snap.deinit();
    // Exact values, K and V (V = -K in fillCache — a swap can't false-pass).
    const probes = [_][2]u32{ .{ 0, 0 }, .{ 300, 3 }, .{ 589, 7 } };
    for (probes) |p| {
        var li: u32 = 0;
        while (li < 2) : (li += 1) {
            try testing.expectEqual(
                try cacheValueAt(&mtp, li, p[0], p[1], s),
                try cacheValueAt(&mtp2, li, p[0], p[1], s),
            );
            try testing.expectEqual(
                try cacheBufValueAt(&mtp, li, p[0], p[1], s, true),
                try cacheBufValueAt(&mtp2, li, p[0], p[1], s, true),
            );
        }
    }

    // A target the geometry doesn't fit DECLINES (KVCache.restore asserts
    // equal layer counts — the check must fire before it).
    try testing.expect(tier2.loadSpecSnap(m.idx, 3, kv_quant.KVQuantConfig.dense) == null);
    try testing.expect(tier2.loadSpecSnap(m.idx, 2, kv_quant.KVQuantConfig.affine(8)) == null);

    // A new entry committed WITHOUT spec payloads carries none.
    var tokens_b: [600]u32 = undefined;
    for (&tokens_b, 0..) |*t, i| t.* = @intCast(i + 900_000);
    _ = try tier2.appendCommit(cache.entries, cache.step, cache.config, &tokens_b, false, null, s);
    const mb = tier2.bestMatch(&tokens_b, false, kv_quant.KVQuantConfig.dense, .{}).?;
    try testing.expect(tier2.loadSpecSnap(mb.idx, 2, kv_quant.KVQuantConfig.dense) == null);

    // v3 entry (written by an older binary): rewrite the manifest to v3 with
    // no spec object — the entry must restore CLEAN, spec-less.
    {
        const e_id = tier2.entries.items[m.idx].id;
        const meta_path = try std.fmt.allocPrint(testing.allocator, "{s}/fp-spec/e{d}/meta.json", .{ base, e_id });
        defer testing.allocator.free(meta_path);
        const content = kv_disk_fs.testRead(io, meta_path, 64 * 1024) orelse return error.TestMetaUnreadable;
        defer testing.allocator.free(content);
        const spec_at = std.mem.indexOf(u8, content, ",\"spec\":") orelse return error.TestSpecFieldMissing;
        var rewritten = std.ArrayList(u8).empty;
        defer rewritten.deinit(testing.allocator);
        try rewritten.appendSlice(testing.allocator, content[0..spec_at]);
        try rewritten.append(testing.allocator, '}');
        // The manifest stamps the lowest version that describes the entry.
        _ = std.mem.replace(u8, rewritten.items, "\"v\":6", "\"v\":3", rewritten.items);
        _ = std.mem.replace(u8, rewritten.items, "\"v\":5", "\"v\":3", rewritten.items);
        _ = std.mem.replace(u8, rewritten.items, "\"v\":4", "\"v\":3", rewritten.items);
        try kv_disk_fs.testWrite(io, meta_path, rewritten.items);
    }
    tier2.deinit();
    var tier3 = try DiskTier.init(testing.allocator, io, base, "fp-spec", 0, 128);
    defer tier3.deinit();
    try testing.expectEqual(@as(usize, 2), tier3.entryCount());
    const m3 = tier3.bestMatch(&tokens, false, kv_quant.KVQuantConfig.dense, .{}).?;
    try testing.expectEqual(@as(u32, 600), m3.usable);
    try testing.expect(tier3.loadSpecSnap(m3.idx, 2, kv_quant.KVQuantConfig.dense) == null);
    var cache3 = try KVCache.init(testing.allocator, 2);
    defer cache3.deinit();
    const restored = try tier3.restoreInto(&cache3, m3.idx, s);
    try testing.expectEqual(@as(u32, 600), restored);
}

test "DiskTier: an extended spec sidecar writes only its new segments and the tail, and restores whole after a restart" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);
    var tier = try DiskTier.init(testing.allocator, io, base, "fp-spec-segs", 0, 128);
    tier.seg_span = 128;
    var cache = try KVCache.init(testing.allocator, 2);
    defer cache.deinit();
    try fillCache(&cache, s, 2, 600, 8, 0.0, .float32);
    var mtp = try KVCache.init(testing.allocator, 1);
    defer mtp.deinit();
    try fillCache(&mtp, s, 1, 590, 8, 9.5, .float32);
    var tokens: [800]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);
    _ = try tier.appendCommitWithSpec(cache.entries, cache.step, cache.config, tokens[0..600], false, null, .{ .entries = mtp.entries, .step = mtp.step, .config = mtp.config, .base_pos = 0 }, s);
    const first = wroteKind(&tier, .spec);
    try testing.expectEqual(@as(usize, 4), tier.entries.items[0].spec_segs.len);

    try fillCache(&cache, s, 2, 200, 8, 600.0, .float32);
    try fillCache(&mtp, s, 1, 200, 8, 9.5 + 590 * 8, .float32);
    _ = try tier.appendCommitWithSpec(cache.entries, cache.step, cache.config, &tokens, false, null, .{ .entries = mtp.entries, .step = mtp.step, .config = mtp.config, .base_pos = 0 }, s);
    const e = &tier.entries.items[0];
    try testing.expectEqual(@as(usize, 6), e.spec_segs.len);
    // Segments 0..3 are kept: the extension wrote segments 4 and 5 and the tail file.
    try testing.expectEqual(e.spec_segs[4].bytes + e.spec_segs[5].bytes + e.spec_bytes, wroteKind(&tier, .spec) - first);

    tier.deinit();
    var tier2 = try DiskTier.init(testing.allocator, io, base, "fp-spec-segs", 0, 128);
    defer tier2.deinit();
    const m = tier2.bestMatch(&tokens, false, kv_quant.KVQuantConfig.dense, .{}).?;
    var loaded = tier2.loadSpecSnap(m.idx, 1, kv_quant.KVQuantConfig.dense) orelse return error.TestExpectedSpecSnap;
    try testing.expectEqual(@as(usize, 790), loaded.snap.step);
    var mtp2 = try KVCache.init(testing.allocator, 1);
    defer mtp2.deinit();
    try mtp2.restore(&loaded.snap);
    loaded.snap.deinit();
    inline for (.{ 0, 127, 128, 300, 640, 789 }) |pos| {
        try testing.expectEqual(try cacheValueAt(&mtp, 0, pos, 3, s), try cacheValueAt(&mtp2, 0, pos, 3, s));
        try testing.expectEqual(try cacheBufValueAt(&mtp, 0, pos, 5, s, true), try cacheBufValueAt(&mtp2, 0, pos, 5, s, true));
    }
}

test "DiskTier: a diverging entry links the donor's spec segments, bills them once, and restores them after the donor goes" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);
    var tier = try DiskTier.init(testing.allocator, io, base, "fp-spec-heir", 0, 128);
    defer tier.deinit();
    tier.seg_span = 128;
    tier.ssd_first = true;
    tier.armTestSpace(1024 * 1024 * 1024 * 1024, 2048 * 1024 * 1024 * 1024);
    var cache = try KVCache.init(testing.allocator, 2);
    defer cache.deinit();
    try fillCache(&cache, s, 2, 600, 8, 0.0, .float32);
    var mtp = try KVCache.init(testing.allocator, 1);
    defer mtp.deinit();
    try fillCache(&mtp, s, 1, 590, 8, 9.5, .float32);
    const spec: SpecCommit = .{ .entries = mtp.entries, .step = mtp.step, .config = mtp.config, .base_pos = 0 };
    const toks = chunkShareTokens(520);
    _ = try tier.appendCommitWithSpec(cache.entries, cache.step, cache.config, &toks.a, false, null, spec, s);
    const donor_total = tier.total_bytes;
    const before = wroteKind(&tier, .spec);
    _ = try tier.appendCommitWithSpec(cache.entries, cache.step, cache.config, &toks.b, false, null, spec, s);
    const heir = &tier.entries.items[1];
    try testing.expectEqual(@as(u32, 4), heir.spec_segs_inherited);
    try testing.expectEqual(heir.spec_bytes, wroteKind(&tier, .spec) - before);
    try testing.expectEqual(donor_total + heir.bytes, tier.total_bytes);
    tier.removeAt(0);
    var loaded = tier.loadSpecSnap(0, 1, kv_quant.KVQuantConfig.dense) orelse return error.TestExpectedSpecSnap;
    var mtp2 = try KVCache.init(testing.allocator, 1);
    defer mtp2.deinit();
    try mtp2.restore(&loaded.snap);
    loaded.snap.deinit();
    inline for (.{ 0, 300, 589 }) |pos| try testing.expectEqual(try cacheValueAt(&mtp, 0, pos, 3, s), try cacheValueAt(&mtp2, 0, pos, 3, s));
}

test "DiskTier: a prefill write-through without spec leaves the entry spec-less and its segments spare, so the turn's end writes only the new ones" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);
    var tier = try DiskTier.init(testing.allocator, io, base, "fp-spec-keep", 0, 128);
    defer tier.deinit();
    tier.seg_span = 128;
    var cache = try KVCache.init(testing.allocator, 2);
    defer cache.deinit();
    try fillCache(&cache, s, 2, 600, 8, 0.0, .float32);
    var mtp = try KVCache.init(testing.allocator, 1);
    defer mtp.deinit();
    try fillCache(&mtp, s, 1, 590, 8, 9.5, .float32);
    var tokens: [800]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);
    _ = try tier.appendCommitWithSpec(cache.entries, cache.step, cache.config, tokens[0..600], false, null, .{ .entries = mtp.entries, .step = mtp.step, .config = mtp.config, .base_pos = 0 }, s);
    try fillCache(&cache, s, 2, 200, 8, 600.0, .float32);
    _ = try tier.appendCommitWithSpec(cache.entries, 700, cache.config, tokens[0..700], false, null, null, s);
    // A restore sees what it always saw after such a commit: no spec. The bill is the bytes on disk.
    try testing.expectEqual(@as(usize, 4), tier.entries.items[0].spec_segs.len);
    try testing.expect(tier.loadSpecSnap(0, 1, kv_quant.KVQuantConfig.dense) == null);
    try testing.expectEqual(try uniqueDirBytes(io, &tier), tier.total_bytes);
    const before = wroteKind(&tier, .spec);
    try fillCache(&mtp, s, 1, 200, 8, 9.5 + 590 * 8, .float32);
    _ = try tier.appendCommitWithSpec(cache.entries, cache.step, cache.config, &tokens, false, null, .{ .entries = mtp.entries, .step = mtp.step, .config = mtp.config, .base_pos = 0 }, s);
    const e = &tier.entries.items[0];
    try testing.expectEqual(@as(usize, 6), e.spec_segs.len);
    try testing.expectEqual(e.spec_segs[4].bytes + e.spec_segs[5].bytes + e.spec_bytes, wroteKind(&tier, .spec) - before);
}

test "DiskTier: spare spec segments survive a restart, billed, with the entry still spec-less" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);
    var cache = try KVCache.init(testing.allocator, 2);
    defer cache.deinit();
    try fillCache(&cache, s, 2, 700, 8, 0.0, .float32);
    var mtp = try KVCache.init(testing.allocator, 1);
    defer mtp.deinit();
    try fillCache(&mtp, s, 1, 590, 8, 9.5, .float32);
    var tokens: [700]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);
    var total: u64 = 0;
    {
        var tier = try DiskTier.init(testing.allocator, io, base, "fp-spec-spare", 0, 128);
        defer tier.deinit();
        tier.seg_span = 128;
        _ = try tier.appendCommitWithSpec(cache.entries, 600, cache.config, tokens[0..600], false, null, .{ .entries = mtp.entries, .step = mtp.step, .config = mtp.config, .base_pos = 0 }, s);
        _ = try tier.appendCommitWithSpec(cache.entries, 700, cache.config, &tokens, false, null, null, s);
        total = tier.total_bytes;
    }
    var scanned = try DiskTier.init(testing.allocator, io, base, "fp-spec-spare", 0, 128);
    defer scanned.deinit();
    try testing.expectEqual(@as(usize, 1), scanned.entryCount());
    try testing.expectEqual(@as(usize, 4), scanned.entries.items[0].spec_segs.len);
    try testing.expect(scanned.loadSpecSnap(0, 1, kv_quant.KVQuantConfig.dense) == null);
    try testing.expectEqual(total, scanned.total_bytes);
    try testing.expectEqual(try uniqueDirBytes(io, &scanned), scanned.total_bytes);
}

test "DiskTier: an entry the prefill wrote without spec links the spec segments of the record it grew from when it completes" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);
    var tier = try DiskTier.init(testing.allocator, io, base, "fp-spec-wt", 0, 128);
    defer tier.deinit();
    tier.seg_span = 128;
    tier.ssd_first = true;
    tier.armTestSpace(1024 * 1024 * 1024 * 1024, 2048 * 1024 * 1024 * 1024);
    var cache = try KVCache.init(testing.allocator, 2);
    defer cache.deinit();
    try fillCache(&cache, s, 2, 600, 8, 0.0, .float32);
    var mtp = try KVCache.init(testing.allocator, 1);
    defer mtp.deinit();
    try fillCache(&mtp, s, 1, 590, 8, 9.5, .float32);
    const spec: SpecCommit = .{ .entries = mtp.entries, .step = mtp.step, .config = mtp.config, .base_pos = 0 };
    const toks = chunkShareTokens(520);
    _ = try tier.appendCommitWithSpec(cache.entries, cache.step, cache.config, &toks.a, false, null, spec, s);
    _ = try tier.appendCommitWithSpec(cache.entries, 560, cache.config, toks.b[0..560], false, null, null, s);
    try testing.expectEqual(@as(usize, 0), tier.entries.items[1].spec_segs.len);
    const heir_id = tier.entries.items[1].id;
    const before = wroteKind(&tier, .spec);
    _ = try tier.appendCommitWithSpec(cache.entries, cache.step, cache.config, &toks.b, false, null, spec, s);
    try testing.expectEqual(@as(usize, 2), tier.entryCount());
    const heir = &tier.entries.items[1];
    try testing.expectEqual(heir_id, heir.id);
    try testing.expectEqual(@as(u32, 4), heir.spec_segs_inherited);
    try testing.expectEqual(heir.spec_bytes, wroteKind(&tier, .spec) - before);
}

test "DiskTier: a spec sidecar replaced before its manifest commits is declined, never relabelled" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-spec-crash", 0, 128);
    var cache = try KVCache.init(testing.allocator, 2);
    defer cache.deinit();
    try fillCache(&cache, s, 2, 600, 8, 0.0, .float32);
    var old_win = try KVCache.init(testing.allocator, 2);
    defer old_win.deinit();
    try fillCache(&old_win, s, 2, 300, 8, 3.5, .float32);
    var new_win = try KVCache.init(testing.allocator, 2);
    defer new_win.deinit();
    try fillCache(&new_win, s, 2, 300, 8, 700.5, .float32);

    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);
    _ = try tier.appendCommitWithSpec(
        cache.entries,
        cache.step,
        cache.config,
        &tokens,
        false,
        null,
        .{ .entries = old_win.entries, .step = old_win.step, .config = old_win.config, .base_pos = 100 },
        s,
    );
    const e = tier.entries.items[0];
    const old_bytes = e.spec_bytes;

    // The crash: the next commit's sidecar (same shape, later rows) landed, its manifest did not.
    const dir = try std.fmt.allocPrint(testing.allocator, "{s}/e{d}", .{ tier.root, e.id });
    defer testing.allocator.free(dir);
    const res = try tier.writeSpecSidecar(dir, .{ .entries = new_win.entries, .step = new_win.step, .config = new_win.config, .base_pos = 200 }, s, .{});
    try testing.expectEqual(old_bytes, res.bytes);

    tier.deinit();
    var tier2 = try DiskTier.init(testing.allocator, io, base, "fp-spec-crash", 0, 128);
    defer tier2.deinit();
    const m = tier2.bestMatch(&tokens, false, kv_quant.KVQuantConfig.dense, .{}).?;
    try testing.expect(tier2.loadSpecSnap(m.idx, 2, kv_quant.KVQuantConfig.dense) == null);
    var cache2 = try KVCache.init(testing.allocator, 2);
    defer cache2.deinit();
    try testing.expectEqual(@as(u32, 600), try tier2.restoreInto(&cache2, m.idx, s));
}

test "DiskTier: a dense MTP sidecar is rewritten at affine-8 on the next commit" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-mtp-rewrite", 0, 128);
    defer tier.deinit();

    var cache = try KVCache.init(testing.allocator, 2);
    defer cache.deinit();
    try fillCache(&cache, s, 2, 600, 8, 0.0, .float32);
    var mtp_dense = try KVCache.init(testing.allocator, 1);
    defer mtp_dense.deinit();
    try fillCache(&mtp_dense, s, 1, 590, 8, 9.5, .float32);

    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);
    _ = try tier.appendCommitWithSpec(
        cache.entries,
        cache.step,
        cache.config,
        &tokens,
        false,
        null,
        .{ .entries = mtp_dense.entries, .step = mtp_dense.step, .config = mtp_dense.config, .base_pos = 0 },
        s,
    );
    try testing.expectEqual(kv_quant.KVQuantConfig.dense, tier.entries.items[0].spec_mtp.?.quant);
    try testing.expect(tier.loadSpecSnap(0, 1, kv_quant.KVQuantConfig.affine(8)) == null);

    const q8 = kv_quant.KVQuantConfig.affine(8);
    var mtp_q = try KVCache.initWithConfig(testing.allocator, 1, q8);
    defer mtp_q.deinit();
    try fillCache(&mtp_q, s, 1, 590, 64, 9.5, .bfloat16);
    _ = try tier.appendCommitWithSpec(
        cache.entries,
        cache.step,
        cache.config,
        &tokens,
        false,
        null,
        .{ .entries = mtp_q.entries, .step = mtp_q.step, .config = mtp_q.config, .base_pos = 0 },
        s,
    );
    try testing.expectEqual(q8, tier.entries.items[0].spec_mtp.?.quant);
    var loaded = tier.loadSpecSnap(0, 1, q8) orelse return error.TestExpectedSpecSnap;
    defer loaded.snap.deinit();
    try testing.expectEqual(@as(usize, 590), loaded.snap.step);
}

test "DiskTier: a quantized MTP sidecar is rewritten to dense on the next commit" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-mtp-rewrite-dense", 0, 128);
    defer tier.deinit();

    var cache = try KVCache.init(testing.allocator, 2);
    defer cache.deinit();
    try fillCache(&cache, s, 2, 600, 8, 0.0, .float32);
    const q8 = kv_quant.KVQuantConfig.affine(8);
    var mtp_q = try KVCache.initWithConfig(testing.allocator, 1, q8);
    defer mtp_q.deinit();
    try fillCache(&mtp_q, s, 1, 590, 64, 9.5, .bfloat16);

    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);
    _ = try tier.appendCommitWithSpec(
        cache.entries,
        cache.step,
        cache.config,
        &tokens,
        false,
        null,
        .{ .entries = mtp_q.entries, .step = mtp_q.step, .config = mtp_q.config, .base_pos = 0 },
        s,
    );
    try testing.expectEqual(q8, tier.entries.items[0].spec_mtp.?.quant);
    try testing.expect(tier.loadSpecSnap(0, 1, kv_quant.KVQuantConfig.dense) == null);

    var mtp_dense = try KVCache.init(testing.allocator, 1);
    defer mtp_dense.deinit();
    try fillCache(&mtp_dense, s, 1, 590, 8, 9.5, .float32);
    _ = try tier.appendCommitWithSpec(
        cache.entries,
        cache.step,
        cache.config,
        &tokens,
        false,
        null,
        .{ .entries = mtp_dense.entries, .step = mtp_dense.step, .config = mtp_dense.config, .base_pos = 0 },
        s,
    );
    try testing.expectEqual(kv_quant.KVQuantConfig.dense, tier.entries.items[0].spec_mtp.?.quant);
    var loaded = tier.loadSpecSnap(0, 1, kv_quant.KVQuantConfig.dense) orelse return error.TestExpectedSpecSnap;
    defer loaded.snap.deinit();
    try testing.expectEqual(@as(usize, 590), loaded.snap.step);
}

test "DiskTier: a swallowed commit failure drops the latch it raised and keeps a foreign one" {
    try mlx.requireGpu();
    // Bar: the appendCommit funnel's errdefer removes only the error THIS call raised.
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-funnel", 0, 128);
    defer tier.deinit();
    var cache = try KVCache.init(testing.allocator, 2);
    defer cache.deinit();
    try fillCache(&cache, s, 2, 600, 8, 0.0, .float32);

    var src = buildHybridEntries(s, 100.0, 500.0);
    defer freeHybridEntries(&src);
    var cps = [_]trunk.SSMCheckpoint{
        try trunk.captureSsmCheckpoint(testing.allocator, &src, 128, s),
    };
    defer for (&cps) |*cp| cp.deinit(testing.allocator);

    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 31);

    // Arm a LATCHING fault at the N-th checked op after this line; the commit
    // must reach it (fired) and its errdefer must clear the latched message.
    mlx.armLatchingFaultForTest(3);
    try expectError(error.TensorError, tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, &cps, s));
    const fired_own = mlx.latchingFaultFiredForTest();
    const pending_own = mlx.errorPending();
    mlx.armLatchingFaultForTest(0);
    try testing.expect(fired_own);
    try testing.expect(!pending_own);

    // A foreign latch predates the call and must survive it untouched.
    mlx.latchErrorForTest("foreign pre-existing error");
    mlx.armLatchingFaultForTest(3);
    _ = tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, &cps, s) catch {};
    const fired_foreign = mlx.latchingFaultFiredForTest();
    mlx.armLatchingFaultForTest(0);
    try testing.expect(fired_foreign);
    var msg: [512]u8 = undefined;
    try testing.expectEqualStrings("foreign pre-existing error", mlx.takeError(&msg).?);
}

test "DiskTier: an entry's ring files thin as its RAM checkpoints do: the lowest and the newest stay" {
    var positions = [_]u32{ 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000 };
    const kept = DiskTier.thinRingPositions(&positions);
    try std.testing.expectEqual(RING_DISK_MAX_PER_ENTRY, kept.len);
    try std.testing.expectEqual(@as(u32, 100), kept[0]);
    try std.testing.expectEqual(@as(u32, 900), kept[kept.len - 2]);
    try std.testing.expectEqual(@as(u32, 1000), kept[kept.len - 1]);
    var few = [_]u32{ 100, 1000 };
    try std.testing.expectEqualSlices(u32, &.{ 100, 1000 }, DiskTier.thinRingPositions(&few));
}

test "DiskTier: SSD-first writes a checkpoint beside the chunk that closes it" {
    // Checkpoints ride outside the per-flush byte budget, so the first flush of a long hybrid
    // entry already restores; without it (arm B) the entry carries KV with no recurrent state.
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    try fillCache(&cache, s, 3, 600, 8, 0.0, .float32);
    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);
    var src128 = buildHybridEntries(s, 100.0, 500.0);
    defer freeHybridEntries(&src128);
    var cps = [_]trunk.SSMCheckpoint{
        try trunk.captureSsmCheckpoint(testing.allocator, &src128, 128, s),
    };
    defer for (&cps) |*cp| cp.deinit(testing.allocator);

    // Arm A: SSD-first. One flush, one chunk, and its checkpoint.
    {
        var tier = try DiskTier.init(testing.allocator, io, base, "fp-ssdfirst-cp", 0, 128);
        defer tier.deinit();
        tier.ssd_first = true;
        tier.armTestSpace(1024 * 1024 * 1024 * 1024, 2048 * 1024 * 1024 * 1024);
        tier.max_flush_bytes = 1; // bound the flush to one chunk

        const complete = try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, &cps, s);
        try testing.expectEqual(PersistOutcome.partial, complete); // KV is still partial
        const e = &tier.entries.items[0];
        try testing.expectEqual(@as(u32, 128), e.kv_len);
        try testing.expectEqual(@as(usize, 1), e.ssm_positions.len);
        try testing.expectEqual(@as(u32, 128), e.ssm_positions[0]);

        var cache2 = try KVCache.init(testing.allocator, 3);
        defer cache2.deinit();
        var dst: [3]SSMCacheEntry = .{
            .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
            .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
            .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
        };
        defer freeHybridEntries(&dst);
        try testing.expectEqual(@as(u32, 128), try tier.restoreIntoHybrid(&cache2, &dst, 0, 128, s));
        try testing.expectEqual(@as(f32, 100.0), ssmArrVal(dst[0].conv_state, 0, s));
    }

    // Arm B: the chunk eats the budget, no checkpoint.
    {
        var tier = try DiskTier.init(testing.allocator, io, base, "fp-legacy-cp", 0, 128);
        defer tier.deinit();
        tier.max_flush_bytes = 1;

        _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, &cps, s);
        const e = &tier.entries.items[0];
        try testing.expectEqual(@as(u32, 128), e.kv_len);
        try testing.expectEqual(@as(usize, 0), e.ssm_positions.len);
    }
}

test "DiskTier: the staged encoder carries __metadata__, and refuses a value it cannot escape" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-meta", 0, 128);
    defer tier.deinit();

    var cache = try KVCache.init(testing.allocator, 1);
    defer cache.deinit();
    try fillCache(&cache, s, 1, 128, 8, 0.0, .float32);

    var list = std.ArrayList(DiskTier.NamedTensor).empty;
    defer tier.freeNamed(&list);
    try tier.appendSlice(&list, 0, "k", cache.entries[0].keys.array, 0, 128, s);

    const meta = [_]DiskTier.MetaPair{
        .{ .key = "layers", .value = "3" },
        .{ .key = "init", .value = "0,1,2" },
        .{ .key = "qsa_ratio", .value = "4" },
    };
    const bytes = try tier.serializeNamed(list.items, &meta, s);
    defer testing.allocator.free(bytes);

    try tmp.dir.writeFile(io, .{ .sub_path = "meta-probe.safetensors", .data = bytes });
    const path = try std.fmt.allocPrint(testing.allocator, "{s}/meta-probe.safetensors", .{base});
    defer testing.allocator.free(path);

    const cpu = mlx.engine.stream();
    defer _ = mlx.mlx_stream_free(cpu);
    var loaded = try safetensors.loadFile(testing.allocator, io, path, cpu);
    defer loaded.deinit();
    inline for (.{ .{ "layers", "3" }, .{ "init", "0,1,2" }, .{ "qsa_ratio", "4" } }) |kv| {
        try testing.expectEqualStrings(kv[1], loaded.getMeta(kv[0]).?);
    }
    try testing.expect(loaded.get("l0.k") != null);

    // A value with a quote would produce a header a reader cannot parse.
    const bad = [_]DiskTier.MetaPair{.{ .key = "init", .value = "0\",\"x" }};
    try expectError(error.DiskCacheBadMetadata, tier.encodeNamed(list.items, &bad));
}

test "DiskTier: a writer-armed commit lands the whole entry in bounded pieces, in one call" {
    // A long prompt is whole on disk after its first turn, its checkpoints outside every piece's bound.
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    try fillCache(&cache, s, 3, 600, 8, 0.0, .float32);
    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);
    var src = buildHybridEntries(s, 100.0, 500.0);
    defer freeHybridEntries(&src);
    var cps = [_]trunk.SSMCheckpoint{
        try trunk.captureSsmCheckpoint(testing.allocator, &src, 256, s),
        try trunk.captureSsmCheckpoint(testing.allocator, &src, 512, s),
    };
    defer for (&cps) |*cp| cp.deinit(testing.allocator);

    for ([_]bool{ false, true }, [_][]const u8{ "fp-pieces-ram", "fp-pieces-ssd" }) |ssd_first, fp| {
        var tier = try DiskTier.init(testing.allocator, io, base, fp, 0, 128);
        defer tier.deinit();
        tier.ssd_first = ssd_first;
        if (ssd_first) tier.armTestSpace(1024 * 1024 * 1024 * 1024, 2048 * 1024 * 1024 * 1024);
        tier.enableBackgroundWriter();
        tier.max_flush_bytes = 1; // one chunk per piece

        try testing.expectEqual(PersistOutcome.persisted, try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, &cps, s));
        tier.drainWriter();
        try testing.expectEqual(@as(u64, 0), tier.writeErrors());
        const e = &tier.entries.items[0];
        try testing.expectEqual(@as(u32, 600), e.kv_len);
        try testing.expectEqualSlices(u32, &.{ 256, 512 }, e.ssm_positions);
        try testing.expect(tier.entryWholeOnDisk(e.id));

        var out = try KVCache.init(testing.allocator, 3);
        defer out.deinit();
        var dst: [3]SSMCacheEntry = .{
            .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
            .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
            .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
        };
        defer freeHybridEntries(&dst);
        try testing.expectEqual(@as(u32, 512), try tier.restoreIntoHybrid(&out, &dst, 0, 512, s));
        try testing.expectEqual(@as(f32, 100.0), ssmArrVal(dst[0].conv_state, 0, s));
        for ([_]u32{ 0, 2 }) |li| for ([_]u32{ 0, 255, 256, 511 }) |pos| {
            try testing.expectEqual(try cacheValueAt(&cache, li, pos, 3, s), try cacheValueAt(&out, li, pos, 3, s));
        };
    }
}

test "DiskTier: a sole entry over the byte budget is cut to a checkpoint that fits, and stays within it" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    try fillCache(&cache, s, 3, 600, 8, 0.0, .float32);
    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);
    var src = buildHybridEntries(s, 100.0, 500.0);
    defer freeHybridEntries(&src);
    var cps = [_]trunk.SSMCheckpoint{
        try trunk.captureSsmCheckpoint(testing.allocator, &src, 256, s),
        try trunk.captureSsmCheckpoint(testing.allocator, &src, 512, s),
    };
    defer for (&cps) |*cp| cp.deinit(testing.allocator);

    // 600 rows of 192 bytes and their files are ~121 KB; 512 rows and their files ~104 KB.
    const budget: u64 = 112_000;
    for ([_]bool{ false, true }) |writer| {
        const fp: []const u8 = if (writer) "fp-sole-writer" else "fp-sole-sync";
        {
            var tier = try DiskTier.init(testing.allocator, io, base, fp, budget, 128);
            defer tier.deinit();
            if (writer) tier.enableBackgroundWriter();
            _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, &cps, s);
            tier.drainWriter();
            try testing.expectEqual(@as(usize, 1), tier.entryCount());
            try testing.expect(tier.total_bytes <= budget);
            try testing.expectEqual(@as(u32, 512), tier.entries.items[0].kv_len);
        }
        // Reopened, the tier still holds it within the budget and restores at the checkpoint.
        var tier2 = try DiskTier.init(testing.allocator, io, base, fp, budget, 128);
        defer tier2.deinit();
        try testing.expectEqual(@as(usize, 1), tier2.entryCount());
        try testing.expect(tier2.total_bytes <= budget);
        var out = try KVCache.init(testing.allocator, 3);
        defer out.deinit();
        var dst: [3]SSMCacheEntry = .{
            .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
            .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
            .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
        };
        defer freeHybridEntries(&dst);
        try testing.expectEqual(@as(u32, 512), try tier2.restoreIntoHybrid(&out, &dst, 0, 512, s));
        try testing.expectEqual(try cacheValueAt(&cache, 2, 511, 3, s), try cacheValueAt(&out, 2, 511, 3, s));
    }
}

test "DiskTier: a multi-piece commit stages its spec sidecar once, through the writer" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var cache = try KVCache.init(testing.allocator, 2);
    defer cache.deinit();
    try fillCache(&cache, s, 2, 600, 8, 0.0, .float32);
    var mtp = try KVCache.init(testing.allocator, 1);
    defer mtp.deinit();
    try fillCache(&mtp, s, 1, 590, 8, 9.5, .float32);
    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-spec-pieces", 0, 128);
    tier.enableBackgroundWriter();
    tier.max_flush_bytes = 1; // one chunk per piece: five pieces
    tier.writer.?.setPaused(true);
    defer if (tier.writer) |w| w.setPaused(false);
    try testing.expectEqual(PersistOutcome.persisted, try tier.appendCommitWithSpec(
        cache.entries,
        cache.step,
        cache.config,
        &tokens,
        false,
        null,
        .{ .entries = mtp.entries, .step = mtp.step, .config = mtp.config, .base_pos = 0 },
        s,
    ));
    // Nothing was written on this thread, and the sidecar is staged once.
    try testing.expect(kv_disk_fs.testStatAt(io, base, "fp-spec-pieces/e1/spec.safetensors") == null);
    var paths = std.ArrayList([]const u8).empty;
    defer {
        for (paths.items) |p| testing.allocator.free(p);
        paths.deinit(testing.allocator);
    }
    try tier.writer.?.stagedPaths(&paths, testing.allocator);
    var specs: usize = 0;
    for (paths.items) |p| specs += @intFromBool(std.mem.endsWith(u8, p, "/spec.safetensors"));
    try testing.expectEqual(@as(usize, 1), specs);
    tier.writer.?.setPaused(false);
    tier.drainWriter();

    tier.deinit();
    var tier2 = try DiskTier.init(testing.allocator, io, base, "fp-spec-pieces", 0, 128);
    defer tier2.deinit();
    const m = tier2.bestMatch(&tokens, false, kv_quant.KVQuantConfig.dense, .{}).?;
    try testing.expectEqual(@as(u32, 600), m.usable);
    var mloaded = tier2.loadSpecSnap(m.idx, 1, kv_quant.KVQuantConfig.dense) orelse return error.TestExpectedSpecSnap;
    defer mloaded.snap.deinit();
    try testing.expectEqual(@as(usize, 590), mloaded.snap.step);
}

test "DiskTier: staged host bytes never pass the writer's permit; a file larger than it goes in parts" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    // 3 layers of 64-wide f32 K and V: each 128-token chunk file is ~192 KB, three permits.
    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    try fillCache(&cache, s, 3, 600, 64, 0.0, .float32);
    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);
    {
        var tier = try DiskTier.init(testing.allocator, io, base, "fp-permit", 0, 128);
        defer tier.deinit();
        tier.enableBackgroundWriter();
        tier.writer.?.permit_bytes = 64 * 1024;
        try testing.expectEqual(PersistOutcome.persisted, try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, null, s));
        tier.drainWriter();
        try testing.expectEqual(@as(u64, 0), tier.writeErrors());
        try testing.expect(tier.writer.?.peakBytes() <= 64 * 1024);
    }
    var tier2 = try DiskTier.init(testing.allocator, io, base, "fp-permit", 0, 128);
    defer tier2.deinit();
    var out = try KVCache.init(testing.allocator, 3);
    defer out.deinit();
    try testing.expectEqual(@as(u32, 600), try tier2.restoreInto(&out, 0, s));
    for ([_]u32{ 0, 2 }) |li| for ([_]u32{ 0, 127, 128, 599 }) |pos| {
        try testing.expectEqual(try cacheValueAt(&cache, li, pos, 63, s), try cacheValueAt(&out, li, pos, 63, s));
    };
}

test "DiskTier: SSD-first write-through extends without rewriting a persisted chunk" {
    // Write-through: a killed prefill leaves a restorable chunk-aligned prefix, and a persisted
    // chunk is never rewritten.
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-ssd-wt", 0, 128);
    defer tier.deinit();
    tier.ssd_first = true;
    tier.armTestSpace(1024 * 1024 * 1024 * 1024, 2048 * 1024 * 1024 * 1024);
    tier.enableBackgroundWriter();

    var cache = try KVCache.init(testing.allocator, 2);
    defer cache.deinit();
    var tokens: [768]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);

    // Chunk boundary 1: positions [0, 640) forwarded (5 chunks of 128).
    try fillCache(&cache, s, 2, 640, 8, 0.0, .float32);
    var src640 = buildHybridEntries(s, 11.0, 22.0);
    defer freeHybridEntries(&src640);
    var cps640 = [_]trunk.SSMCheckpoint{
        try trunk.captureSsmCheckpoint(testing.allocator, &src640, 640, s),
    };
    defer for (&cps640) |*cp| cp.deinit(testing.allocator);
    _ = try tier.appendCommit(cache.entries, 640, cache.config, tokens[0..640], false, &cps640, s);
    tier.drainWriter();
    try testing.expectEqual(@as(usize, 1), tier.entryCount());
    try testing.expectEqual(@as(u32, 640), tier.entries.items[0].kv_len);
    {
        var c2 = try KVCache.init(testing.allocator, 2);
        defer c2.deinit();
        var dst: [3]SSMCacheEntry = .{
            .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
            .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
            .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
        };
        defer freeHybridEntries(&dst);
        try testing.expectEqual(@as(u32, 640), try tier.restoreIntoHybrid(&c2, &dst, 0, 640, s));
    }
    tier.drainWriter(); // the restore re-indexes for LRU
    const written_after_first = tier.writer.?.filesWritten();

    // Chunk boundary 2: the prefill continues to 768. Only chunk 5 is new.
    try fillCache(&cache, s, 2, 128, 8, 640.0, .float32);
    tier.writer.?.setPaused(true);
    defer tier.writer.?.setPaused(false);
    _ = try tier.appendCommit(cache.entries, 768, cache.config, tokens[0..768], false, &cps640, s);
    var staged = std.ArrayList([]const u8).empty;
    defer {
        for (staged.items) |p| testing.allocator.free(p);
        staged.deinit(testing.allocator);
    }
    try tier.writer.?.stagedPaths(&staged, testing.allocator);
    for (staged.items) |p| {
        try testing.expect(std.mem.indexOf(u8, p, "/c000000.") == null);
        try testing.expect(std.mem.indexOf(u8, p, "/c000004.") == null);
    }
    try testing.expect(staged.items.len <= 2); // the new chunk + meta.json
    tier.writer.?.setPaused(false);
    tier.drainWriter();
    try testing.expect(tier.writer.?.filesWritten() - written_after_first <= 2);
    try testing.expectEqual(@as(usize, 1), tier.entryCount());
    try testing.expectEqual(@as(u32, 768), tier.entries.items[0].kv_len);
}

test "DiskTier: SSD-first declines to store when the VOLUME is short, and says so" {
    // 3 GiB free against a 512 GiB volume leaves nothing after the reserve: the tier stores nothing.
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-short", 0, 128);
    defer tier.deinit();
    tier.ssd_first = true;
    tier.armTestSpace(3 * 1024 * 1024 * 1024, 512 * 1024 * 1024 * 1024);

    var cache = try KVCache.init(testing.allocator, 2);
    defer cache.deinit();
    try fillCache(&cache, s, 2, 640, 8, 0.0, .float32);
    var tokens: [640]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);

    _ = try tier.appendCommit(cache.entries, 640, cache.config, &tokens, false, null, s);
    tier.drainWriter();
    try testing.expect(tier.store_declined);
    try testing.expectEqual(@as(usize, 0), tier.entryCount());
    try testing.expectEqual(@as(u64, 0), tier.total_bytes);

    tier.armTestSpace(1024 * 1024 * 1024 * 1024, 2048 * 1024 * 1024 * 1024);
    _ = try tier.appendCommit(cache.entries, 640, cache.config, &tokens, false, null, s);
    tier.drainWriter();
    try testing.expect(!tier.store_declined);
    try testing.expectEqual(@as(usize, 1), tier.entryCount());
    try testing.expectEqual(@as(u32, 640), tier.entries.items[0].kv_len);
}

test "DiskTier: entries cross the SSD-first boundary in BOTH directions (SSD-first itself bumps no manifest)" {
    // SSD-first changes when chunks are written and which checkpoints are present, never the
    // on-disk format: entries restore across both arms.
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    try fillCache(&cache, s, 3, 600, 8, 0.0, .float32);
    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);

    // Written by the legacy path, read by SSD-first.
    {
        var legacy = try DiskTier.init(testing.allocator, io, base, "fp-x-legacy", 0, 128);
        _ = try legacy.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, null, s);
        legacy.deinit();

        var ssd = try DiskTier.init(testing.allocator, io, base, "fp-x-legacy", 0, 128);
        defer ssd.deinit();
        ssd.ssd_first = true;
        ssd.armTestSpace(1024 * 1024 * 1024 * 1024, 2048 * 1024 * 1024 * 1024);
        ssd.enableBackgroundWriter();
        try testing.expectEqual(@as(usize, 1), ssd.entryCount());
        var out = try KVCache.init(testing.allocator, 3);
        defer out.deinit();
        try testing.expectEqual(@as(u32, 600), try ssd.restoreInto(&out, 0, s));
        for ([_]u32{ 0, 1, 2 }) |li| for ([_]u32{ 0, 127, 128, 599 }) |pos| {
            try testing.expectEqual(try cacheValueAt(&cache, li, pos, 3, s), try cacheValueAt(&out, li, pos, 3, s));
        };
    }

    // Written by SSD-first (background writer, hand-serialized), read by the legacy path.
    {
        var ssd = try DiskTier.init(testing.allocator, io, base, "fp-x-ssd", 0, 128);
        ssd.ssd_first = true;
        ssd.armTestSpace(1024 * 1024 * 1024 * 1024, 2048 * 1024 * 1024 * 1024);
        ssd.enableBackgroundWriter();
        _ = try ssd.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, null, s);
        ssd.drainWriter();
        ssd.deinit();

        var legacy = try DiskTier.init(testing.allocator, io, base, "fp-x-ssd", 0, 128);
        defer legacy.deinit();
        try testing.expect(legacy.writer == null);
        try testing.expectEqual(@as(usize, 1), legacy.entryCount());
        var out = try KVCache.init(testing.allocator, 3);
        defer out.deinit();
        try testing.expectEqual(@as(u32, 600), try legacy.restoreInto(&out, 0, s));
        for ([_]u32{ 0, 1, 2 }) |li| for ([_]u32{ 0, 127, 128, 599 }) |pos| {
            try testing.expectEqual(try cacheValueAt(&cache, li, pos, 3, s), try cacheValueAt(&out, li, pos, 3, s));
        };
        // No inherited chunks and no MTP head: stamps v4, the version an older reader accepts.
        const meta = (kv_disk_fs.testReadAt(io, base, "fp-x-ssd/e1/meta.json", 1 << 20) orelse return error.TestUnexpectedResult);
        defer testing.allocator.free(meta);
        try testing.expect(std.mem.indexOf(u8, meta, "\"v\":4") != null);
        try testing.expect(std.mem.indexOf(u8, meta, "\"v\":6") == null);
    }
}

test "DiskTier: the per-entry cap holds the whole 8192 grid to 1M tokens, and past it thins keeping both ends" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);
    var tier = try DiskTier.init(testing.allocator, io, base, "fp-spacing", 0, 128);
    defer tier.deinit();
    try testing.expectEqual(trunk.ThinPolicy.oldest, tier.cp_thin);
    try testing.expectEqual(SSM_DISK_MAX_PER_ENTRY_LEGACY, tier.ssm_max_per_entry);
    tier.cp_thin = .min_span_recency;
    tier.ssm_max_per_entry = SSM_DISK_MAX_PER_ENTRY;

    // The grid to 1,048,576 tokens and the prompt-end point just past it.
    var positions: [129]u32 = undefined;
    for (positions[0..128], 0..) |*p, i| p.* = @intCast((i + 1) * POINT_GRID);
    positions[128] = 128 * POINT_GRID + 24;
    const L: u32 = positions[128] + 8;
    const whole = try tier.ssmTargetPositions(null, &positions, &[_]trunk.SSMCheckpoint{}, L, null);
    defer testing.allocator.free(whole);
    try testing.expectEqualSlices(u32, &positions, whole);

    var more: [200]u32 = undefined;
    for (&more, 0..) |*p, i| p.* = @intCast((i + 1) * 1000);
    const kept = try tier.ssmTargetPositions(null, &more, &[_]trunk.SSMCheckpoint{}, 200_000, null);
    defer testing.allocator.free(kept);
    try testing.expectEqual(SSM_DISK_MAX_PER_ENTRY, kept.len);
    try testing.expectEqual(@as(u32, 1000), kept[0]);
    try testing.expectEqual(@as(u32, 200_000), kept[kept.len - 1]);

    // The ungated arm: every other arch keeps the previous retention (the highest N).
    var legacy = try DiskTier.init(testing.allocator, io, base, "fp-spacing-legacy", 0, 128);
    defer legacy.deinit();
    try testing.expectEqual(trunk.ThinPolicy.oldest, legacy.cp_thin);
    const old_kept = try legacy.ssmTargetPositions(null, &positions, &[_]trunk.SSMCheckpoint{}, L, null);
    defer testing.allocator.free(old_kept);
    try testing.expectEqualSlices(u32, positions[positions.len - SSM_DISK_MAX_PER_ENTRY_LEGACY ..], old_kept);
}

/// The pre-fix materializer (one `mlx_array_eval` per tensor), kept only as the byte-identity golden below.
fn materializeLegacyPerTensorForTest(tensors: []DiskTier.NamedTensor, s: mlx.mlx_stream) !void {
    for (tensors) |*t| {
        const cont = blk: {
            var made = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(made);
            try mlx.check(mlx.mlx_contiguous(&made, t.arr, false, s));
            break :blk made;
        };
        _ = mlx.mlx_array_free(t.arr);
        t.arr = cont;
        try mlx.check(mlx.mlx_array_eval(t.arr));
    }
}

test "DiskTier: the staged serializer evals ONCE per chunk, byte-identically to the per-tensor path" {
    // One eval per chunk file (the per-tensor eval cost ~2,300 GPU syncs on a 32k warm turn), and the bytes are unchanged.
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-eval", 0, 128);
    defer tier.deinit();

    const qcfg = kv_quant.KVQuantConfig.affine(4);
    var cache = try KVCache.initWithConfig(testing.allocator, 3, qcfg);
    defer cache.deinit();
    try fillCache(&cache, s, 3, 256, 64, 0.0, .bfloat16);

    var a = std.ArrayList(DiskTier.NamedTensor).empty;
    defer tier.freeNamed(&a);
    var b = std.ArrayList(DiskTier.NamedTensor).empty;
    defer tier.freeNamed(&b);
    for ([_]*std.ArrayList(DiskTier.NamedTensor){ &a, &b }) |list| {
        for (cache.entries, 0..) |*e, li| {
            try testing.expect(e.initialized);
            try tier.appendSlice(list, li, "k", e.keys.array, 0, 128, s);
            try tier.appendSlice(list, li, "v", e.values.array, 0, 128, s);
            try tier.appendSlice(list, li, "ks", e.keys_scales.array, 0, 128, s);
            try tier.appendSlice(list, li, "kb", e.keys_biases.array, 0, 128, s);
            try tier.appendSlice(list, li, "vs", e.values_scales.array, 0, 128, s);
            try tier.appendSlice(list, li, "vb", e.values_biases.array, 0, 128, s);
        }
    }
    try testing.expectEqual(@as(usize, 18), a.items.len);

    const before = safetensors.shared().eval_count.load(.monotonic);
    const got = try tier.serializeNamed(a.items, DiskTier.no_meta, s);
    defer testing.allocator.free(got);
    try testing.expectEqual(@as(u64, 1), safetensors.shared().eval_count.load(.monotonic) - before);

    try materializeLegacyPerTensorForTest(b.items, s);
    const mid = safetensors.shared().eval_count.load(.monotonic);
    const want = try tier.encodeNamed(b.items, DiskTier.no_meta);
    defer testing.allocator.free(want);
    try testing.expectEqual(mid, safetensors.shared().eval_count.load(.monotonic));
    try testing.expect(got.len > 4096);
    try testing.expectEqualSlices(u8, want, got);
}

test "DiskTier: a failing synchronous writeMeta frees the final path exactly once" {
    // `writeMeta` allocates `final_path` and forks; a function-scope `errdefer` plus the
    // synchronous branch's `defer` freed it twice on any disk write failure. The missing
    // `e<id>/` directory makes the manifest's write fail, the first fallible step past the defer.
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-writemeta-err", 0, 128);
    defer tier.deinit();
    try testing.expect(tier.writer == null);

    var toks = [_]u32{ 1, 2, 3 };
    var cb = [_]u64{64};
    var no_pos = [_]u32{};
    var no_sz = [_]u64{};
    const e = IndexEntry{
        .id = 777, // no e777/ directory was ever created
        .tokens = &toks,
        .kv_len = 3,
        .has_tools = false,
        .quant = kv_quant.KVQuantConfig.dense,
        .bytes = 64,
        .chunk_bytes = &cb,
        .ssm_positions = &no_pos,
        .ssm_bytes = &no_sz,
        .last_used = 0,
    };
    // The write must fail and leave exactly one free behind.
    if (tier.writeMeta(e)) |_| {
        return error.WriteMetaUnexpectedlySucceeded;
    } else |_| {}
}

// ── SSD-first chunk sharing ──

/// Two 600-token sequences that agree for the first `shared` tokens and diverge after.
fn chunkStat(io: std.Io, base: []const u8, fp: []const u8, id: u64, chunk: u32) ?kv_disk_fs.Stat {
    var buf: [1024]u8 = undefined;
    const p = std.fmt.bufPrint(&buf, "{s}/{s}/e{d}/c{d:0>6}.safetensors", .{ base, fp, id, chunk }) catch return null;
    return kv_disk_fs.testStat(io, p);
}

test "commonPrefixLen: the longest shared prefix, never past the shorter slice" {
    const a = [_]u32{ 1, 2, 3, 4 };
    const b = [_]u32{ 1, 2, 9, 4, 5 };
    try testing.expectEqual(@as(usize, 2), commonPrefixLen(&a, &b));
    try testing.expectEqual(@as(usize, 4), commonPrefixLen(&a, &a));
    try testing.expectEqual(@as(usize, 0), commonPrefixLen(&a, &[_]u32{}));
    try testing.expectEqual(@as(usize, 3), commonPrefixLen(&a, a[0..3]));
}

test "DiskTier chunk share: a prefix-diverging entry hard-links the donor's whole chunks, writes only its tail, bills once, restores whole" {
    // Turn N+1's prompt diverges inside turn N's generated span: the heir links the whole
    // chunks below the common prefix and writes the rest.
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-share", 0, 128);
    tier.ssd_first = true;
    tier.armTestSpace(1024 * 1024 * 1024 * 1024, 2048 * 1024 * 1024 * 1024);

    // 600 tokens => chunks 0..3 whole (512 tokens), chunk 4 partial (88).
    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    try fillCache(&cache, s, 3, 600, 8, 0.0, .float32);
    const toks = chunkShareTokens(520); // diverges at 520: 4 whole chunks shared
    _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &toks.a, false, null, s);
    try testing.expectEqual(@as(usize, 1), tier.entryCount());
    const donor_bytes = tier.total_bytes;
    const donor_id = tier.entries.items[0].id;

    _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &toks.b, false, null, s);
    try testing.expectEqual(@as(usize, 2), tier.entryCount());
    const heir = &tier.entries.items[1];
    try testing.expectEqual(@as(u32, 4), heir.inherited_chunks);
    try testing.expectEqual(@as(usize, 5), heir.chunk_bytes.len);
    try testing.expectEqual(@as(u32, 600), heir.kv_len);
    // The leading files are one inode with two links; the tail is its own.
    const d0 = chunkStat(io, base, "fp-share", donor_id, 0).?;
    const h0 = chunkStat(io, base, "fp-share", heir.id, 0).?;
    try testing.expectEqual(d0.inode, h0.inode);
    try testing.expectEqual(@as(u64, 2), @as(u64, @intCast(h0.nlink)));
    const h4 = chunkStat(io, base, "fp-share", heir.id, 4).?;
    try testing.expectEqual(@as(u64, 1), @as(u64, @intCast(h4.nlink)));
    try testing.expectEqual(donor_bytes + heir.chunk_bytes[4] + 600 * 4, tier.total_bytes);
    try testing.expectEqual(heir.chunk_bytes[4] + 600 * 4, heir.bytes);

    // The heir restores through a fresh tier, and its bill survives the scan.
    const total_bytes = tier.total_bytes;
    tier.deinit();
    var tier2 = try DiskTier.init(testing.allocator, io, base, "fp-share", 0, 128);
    defer tier2.deinit();
    try testing.expectEqual(@as(usize, 2), tier2.entryCount());
    try testing.expectEqual(total_bytes, tier2.total_bytes);
    const m = tier2.bestMatch(&toks.b, false, kv_quant.KVQuantConfig.dense, .{}).?;
    try testing.expectEqual(@as(u32, 600), m.usable);
    var out = try KVCache.init(testing.allocator, 3);
    defer out.deinit();
    try tier2.restorePrefixInto(&out, m.idx, 600, s);
    try testing.expectEqual(@as(usize, 600), out.step);
    inline for (.{ 0, 300, 599 }) |pos| {
        try testing.expectEqual(try cacheValueAt(&cache, 1, pos, 3, s), try cacheValueAt(&out, 1, pos, 3, s));
    }
}

test "DiskTier: rows restored from an entry's chunks serialize back to those chunk files byte for byte" {
    // Why a commit may link the chunks below its restored rows: they are the bytes it would write.
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);
    var tier = try DiskTier.init(testing.allocator, io, base, "fp-reser", 0, 128);
    defer tier.deinit();
    const q8 = kv_quant.KVQuantConfig.affine(8);
    var cache = try KVCache.initWithConfig(testing.allocator, 2, q8);
    defer cache.deinit();
    try fillCache(&cache, s, 2, 600, 64, 0.5, .bfloat16);
    const toks = chunkShareTokens(600);
    _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &toks.a, false, null, s);
    var restored = try KVCache.initWithConfig(testing.allocator, 2, q8);
    defer restored.deinit();
    try tier.restorePrefixInto(&restored, 0, 512, s);
    try fillCache(&restored, s, 2, 88, 64, 900.5, .bfloat16);
    var other: [600]u32 = toks.a;
    other[599] = 77;
    // The synchronous legacy arm links nothing: the second entry writes every chunk itself.
    _ = try tier.appendCommit(restored.entries, restored.step, restored.config, &other, false, null, s);
    try testing.expectEqual(@as(usize, 2), tier.entryCount());
    try testing.expectEqual(@as(u32, 0), tier.entries.items[1].inherited_chunks);
    for (0..4) |i| {
        var pa: [1024]u8 = undefined;
        var pb: [1024]u8 = undefined;
        const a = kv_disk_fs.testRead(io, try std.fmt.bufPrint(&pa, "{s}/e{d}/c{d:0>6}.safetensors", .{ tier.root, tier.entries.items[0].id, i }), 1 << 24).?;
        defer testing.allocator.free(a);
        const b = kv_disk_fs.testRead(io, try std.fmt.bufPrint(&pb, "{s}/e{d}/c{d:0>6}.safetensors", .{ tier.root, tier.entries.items[1].id, i }), 1 << 24).?;
        defer testing.allocator.free(b);
        try testing.expectEqualSlices(u8, a, b);
    }
}

test "DiskTier chunk share: an image turn links the chunks below its restored rows past the donor's text, and writes the rows it recomputed" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    try fillCache(&cache, s, 3, 600, 8, 0.0, .float32);
    var a: [520]u32 = undefined;
    for (&a, 0..) |*t, i| t.* = @intCast(i + 7);
    var b: [600]u32 = undefined;
    for (&b, 0..) |*t, i| t.* = @intCast(i + 7);
    // Restored at 520, the whole record: chunks 0..3. Restored at 300: the rows past it were recomputed.
    for ([_]struct { rows: ?u32, linked: u32 }{ .{ .rows = null, .linked = 1 }, .{ .rows = 520, .linked = 4 }, .{ .rows = 300, .linked = 2 } }) |c| {
        var tmp = std.testing.tmpDir(.{ .iterate = true });
        defer tmp.cleanup();
        var buf: [512]u8 = undefined;
        const base = try tmpRoot(&tmp, io, &buf);
        var tier = try DiskTier.init(testing.allocator, io, base, "fp-share-img", 0, 128);
        defer tier.deinit();
        tier.ssd_first = true;
        tier.armTestSpace(1024 * 1024 * 1024 * 1024, 2048 * 1024 * 1024 * 1024);
        _ = try tier.appendCommitWith(.{ .kv_entries = cache.entries, .step = 520, .config = cache.config, .tokens = &a, .has_tools = false, .vision_key = 0xA1, .media_start = 200 }, s, .{});
        const donor_id = tier.entries.items[0].id;
        // The next turn's chain adds a screenshot: another key, so the donor rule lends the text before the first image.
        _ = try tier.appendCommitWith(.{
            .kv_entries = cache.entries,
            .step = 600,
            .config = cache.config,
            .tokens = &b,
            .has_tools = false,
            .vision_key = 0xB2,
            .media_start = 200,
            .restored = if (c.rows) |r| .{ .id = donor_id, .rows = r } else null,
        }, s, .{});
        try testing.expectEqual(@as(usize, 2), tier.entryCount());
        const heir = &tier.entries.items[1];
        try testing.expectEqual(c.linked, heir.inherited_chunks);
        for (0..5) |i| {
            const st = chunkStat(io, base, "fp-share-img", heir.id, @intCast(i)).?;
            try testing.expectEqual(@as(u64, if (i < c.linked) 2 else 1), @as(u64, @intCast(st.nlink)));
        }
        try testing.expectEqual(try uniqueDirBytes(io, &tier), tier.total_bytes);
    }
}

test "DiskTier chunk share: total_bytes is bytes on disk whichever holder dies first" {
    // The filesystem is the refcount: donor-then-heir and heir-then-donor both land back on the pre-commit number.
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    try fillCache(&cache, s, 3, 600, 8, 0.0, .float32);
    const toks = chunkShareTokens(520);

    for ([_]bool{ true, false }) |donor_first| {
        var tmp = std.testing.tmpDir(.{ .iterate = true });
        defer tmp.cleanup();
        var buf: [512]u8 = undefined;
        const base = try tmpRoot(&tmp, io, &buf);
        var tier = try DiskTier.init(testing.allocator, io, base, "fp-order", 0, 128);
        defer tier.deinit();
        tier.ssd_first = true;
        tier.armTestSpace(1024 * 1024 * 1024 * 1024, 2048 * 1024 * 1024 * 1024);
        try testing.expectEqual(@as(u64, 0), tier.total_bytes);

        _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &toks.a, false, null, s);
        _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &toks.b, false, null, s);
        try testing.expectEqual(@as(usize, 2), tier.entryCount());
        const donor_idx: usize = 0;
        const heir_idx: usize = 1;
        const donor_id = tier.entries.items[donor_idx].id;
        const heir_id = tier.entries.items[heir_idx].id;
        var shared_bytes: u64 = 0;
        for (tier.entries.items[heir_idx].chunk_bytes[0..4]) |b| shared_bytes += b;
        const donor_own = tier.entries.items[donor_idx].bytes - shared_bytes; // its tail + tokens
        const heir_own = tier.entries.items[heir_idx].bytes; // its tail + tokens (links billed 0)
        try testing.expectEqual(shared_bytes + donor_own + heir_own, tier.total_bytes);

        if (donor_first) {
            tier.removeAt(donor_idx);
            try testing.expectEqual(shared_bytes + heir_own, tier.total_bytes);
            try testing.expect(chunkStat(io, base, "fp-order", heir_id, 0) != null);
            try testing.expect(chunkStat(io, base, "fp-order", donor_id, 0) == null);
            try testing.expectEqual(@as(u64, 1), @as(u64, @intCast(chunkStat(io, base, "fp-order", heir_id, 0).?.nlink)));
            tier.removeAt(0);
        } else {
            tier.removeAt(heir_idx);
            try testing.expectEqual(shared_bytes + donor_own, tier.total_bytes);
            try testing.expect(chunkStat(io, base, "fp-order", donor_id, 0) != null);
            try testing.expectEqual(@as(u64, 1), @as(u64, @intCast(chunkStat(io, base, "fp-order", donor_id, 0).?.nlink)));
            tier.removeAt(0);
        }
        try testing.expectEqual(@as(usize, 0), tier.entryCount());
        try testing.expectEqual(@as(u64, 0), tier.total_bytes);
    }
}

test "DiskTier budget: the cap is measured in bytes on the volume, so two records the layer stores once are both kept under a cap their file sizes pass" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    try fillCache(&cache, s, 3, 600, 8, 0.0, .float32);
    const toks = chunkShareTokens(520);
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);
    var tier = try DiskTier.init(testing.allocator, io, base, "fp-physical", 0, 128);
    defer tier.deinit();
    tier.ssd_first = true;
    tier.armTestSpace(1024 * 1024 * 1024 * 1024, 2048 * 1024 * 1024 * 1024);
    // The same rows under two keys (distinct vision_key with media_start=0 prevents chunk linking):
    // the layer stores their equal blocks once.
    _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &toks.a, false, null, s);
    _ = try tier.appendCommitWith(.{
        .kv_entries = cache.entries,
        .step = cache.step,
        .config = cache.config,
        .tokens = &toks.a,
        .has_tools = false,
        .vision_key = 0x1,
        .media_start = 0,
    }, s, .{});
    try testing.expectEqual(@as(usize, 2), tier.entryCount());
    try testing.expect(tier.budgetBytes() < tier.total_bytes);
    tier.max_bytes = tier.total_bytes - 1;
    tier.enforceBudget();
    try testing.expectEqual(@as(usize, 2), tier.entryCount());
    // Under what the volume holds, one goes.
    tier.max_bytes = tier.budgetBytes() - 1;
    tier.gcToBudget();
    try testing.expectEqual(@as(usize, 1), tier.entryCount());
}

test "DiskTier budget: room is made by the least recently used record whose removal frees it, not by an older one whose chunks an heir links" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    try fillCache(&cache, s, 3, 600, 8, 0.0, .float32);
    var other = try KVCache.init(testing.allocator, 3);
    defer other.deinit();
    try fillCache(&other, s, 3, 600, 8, 5000.0, .float32);
    const toks = chunkShareTokens(520);
    var alone: [600]u32 = undefined;
    for (&alone, 0..) |*t, i| t.* = @intCast(40000 + i);
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);
    var tier = try DiskTier.init(testing.allocator, io, base, "fp-victim", 0, 128);
    defer tier.deinit();
    tier.ssd_first = true;
    tier.armTestSpace(1024 * 1024 * 1024 * 1024, 2048 * 1024 * 1024 * 1024);
    // Oldest first: a donor, a record of another conversation, then the donor's heir, which links its whole chunks.
    _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &toks.a, false, null, s);
    _ = try tier.appendCommit(other.entries, other.step, other.config, &alone, false, null, s);
    _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &toks.b, false, null, s);
    try testing.expectEqual(@as(usize, 3), tier.entryCount());
    const ids = [3]u64{ tier.entries.items[0].id, tier.entries.items[1].id, tier.entries.items[2].id };
    const frees = [3]u64{ tier.bytesFreedByRemoving(&tier.entries.items[0]), tier.bytesFreedByRemoving(&tier.entries.items[1]), tier.bytesFreedByRemoving(&tier.entries.items[2]) };
    try testing.expect(frees[0] < frees[1]);
    // Short by more than the donor's own files: only the other conversation's record makes the room.
    const need = frees[0] + 1;
    try testing.expectEqual(@as(?usize, 1), tier.evictionVictim(need));
    tier.max_bytes = tier.budgetBytes() - need;
    tier.gcToBudget();
    try testing.expectEqual(@as(usize, 2), tier.entryCount());
    for (tier.entries.items) |e| try testing.expect(e.id == ids[0] or e.id == ids[2]);
    // No single removal frees a shortfall this large: the largest goes, the most recently used last.
    try testing.expectEqual(@as(?usize, 0), tier.evictionVictim(std.math.maxInt(u64)));
}

test "DiskTier budget: a commit that takes the tier over its cap by more than any older record frees keeps the record it wrote, and the older ones go least recently used first" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var small_a = try KVCache.init(testing.allocator, 3);
    defer small_a.deinit();
    try fillCache(&small_a, s, 3, 600, 8, 0.0, .float32);
    var small_c = try KVCache.init(testing.allocator, 3);
    defer small_c.deinit();
    try fillCache(&small_c, s, 3, 600, 8, 5000.0, .float32);
    var large = try KVCache.init(testing.allocator, 3);
    defer large.deinit();
    try fillCache(&large, s, 3, 2400, 8, 90000.0, .float32);
    var ta: [600]u32 = undefined;
    var tc: [600]u32 = undefined;
    var tb: [2400]u32 = undefined;
    for (&ta, 0..) |*t, i| t.* = @intCast(10_000 + i);
    for (&tc, 0..) |*t, i| t.* = @intCast(20_000 + i);
    for (&tb, 0..) |*t, i| t.* = @intCast(30_000 + i);
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);
    var tier = try DiskTier.init(testing.allocator, io, base, "fp-newest", 0, 128);
    defer tier.deinit();
    tier.ssd_first = true;
    tier.armTestSpace(1024 * 1024 * 1024 * 1024, 2048 * 1024 * 1024 * 1024);
    _ = try tier.appendCommit(small_a.entries, small_a.step, small_a.config, &ta, false, null, s);
    _ = try tier.appendCommit(small_c.entries, small_c.step, small_c.config, &tc, false, null, s);
    _ = try tier.appendCommit(large.entries, large.step, large.config, &tb, false, null, s);
    try testing.expectEqual(@as(usize, 3), tier.entryCount());
    const newest_id = tier.entries.items[2].id;
    const frees = [3]u64{ tier.bytesFreedByRemoving(&tier.entries.items[0]), tier.bytesFreedByRemoving(&tier.entries.items[1]), tier.bytesFreedByRemoving(&tier.entries.items[2]) };
    // Short by more than either small record frees, and by less than the new one does.
    const need = frees[0] + frees[1] - 1;
    try testing.expect(need > frees[0] and need > frees[1] and need <= frees[2]);
    try testing.expectEqual(@as(?usize, 0), tier.evictionVictim(need));
    tier.max_bytes = tier.budgetBytes() - need;
    tier.gcToBudget();
    try testing.expectEqual(@as(usize, 1), tier.entryCount());
    try testing.expectEqual(newest_id, tier.entries.items[0].id);
    // One record left: it is cut by `enforceBudget`, never evicted here.
    try testing.expectEqual(@as(?usize, null), tier.evictionVictim(1));
}

test "DiskTier chunk share: a writer-armed tier beside a RAM tier links like SSD-first" {
    // With both tiers on, every turn of one conversation lands a new disk entry; the link spares
    // each a rewrite of the whole conversation.
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);
    var tier = try DiskTier.init(testing.allocator, io, base, "fp-share-ram", 0, 128);
    defer tier.deinit();
    tier.enableBackgroundWriter();

    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    try fillCache(&cache, s, 3, 600, 8, 0.0, .float32);
    const toks = chunkShareTokens(520);
    _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &toks.a, false, null, s);
    tier.drainWriter();
    _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &toks.b, false, null, s);
    tier.drainWriter();
    try testing.expectEqual(@as(usize, 2), tier.entryCount());
    const heir = &tier.entries.items[1];
    try testing.expectEqual(@as(u32, 4), heir.inherited_chunks);
    try testing.expectEqual(@as(u64, 2), @as(u64, @intCast(chunkStat(io, base, "fp-share-ram", heir.id, 0).?.nlink)));
}

test "DiskTier chunk share: the legacy arm and the kill switch never link" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    try fillCache(&cache, s, 3, 600, 8, 0.0, .float32);
    const toks = chunkShareTokens(520);
    // Arm 1: legacy tier, switch on. Arm 2: SSD-first, switch off.
    for ([_]struct { ssd: bool, share: bool }{ .{ .ssd = false, .share = true }, .{ .ssd = true, .share = false } }) |arm| {
        var tmp = std.testing.tmpDir(.{ .iterate = true });
        defer tmp.cleanup();
        var buf: [512]u8 = undefined;
        const base = try tmpRoot(&tmp, io, &buf);
        disk.shared().chunk_share_override = arm.share;
        defer disk.shared().chunk_share_override = null;
        var tier = try DiskTier.init(testing.allocator, io, base, "fp-nolink", 0, 128);
        defer tier.deinit();
        tier.ssd_first = arm.ssd;
        tier.armTestSpace(1024 * 1024 * 1024 * 1024, 4096 * 1024 * 1024 * 1024);
        _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &toks.a, false, null, s);
        const before = tier.total_bytes;
        _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &toks.b, false, null, s);
        const heir = &tier.entries.items[1];
        try testing.expectEqual(@as(u32, 0), heir.inherited_chunks);
        try testing.expectEqual(@as(u64, 1), @as(u64, @intCast(chunkStat(io, base, "fp-nolink", heir.id, 0).?.nlink)));
        var all: u64 = 600 * 4;
        for (heir.chunk_bytes) |b| all += b;
        try testing.expectEqual(before + all, tier.total_bytes);
    }
}

test "DiskTier chunk share: meta v6 carries inherited_chunks; a v5 manifest loads with none" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);
    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    try fillCache(&cache, s, 3, 600, 8, 0.0, .float32);
    const toks = chunkShareTokens(520);
    var heir_id: u64 = 0;
    {
        var tier = try DiskTier.init(testing.allocator, io, base, "fp-v6", 0, 128);
        defer tier.deinit();
        tier.ssd_first = true;
        tier.armTestSpace(1024 * 1024 * 1024 * 1024, 2048 * 1024 * 1024 * 1024);
        _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &toks.a, false, null, s);
        _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &toks.b, false, null, s);
        heir_id = tier.entries.items[1].id;
    }
    var mp: [128]u8 = undefined;
    const meta_rel = try std.fmt.bufPrint(&mp, "fp-v6/e{d}/meta.json", .{heir_id});
    const meta = (kv_disk_fs.testReadAt(io, base, meta_rel, 1 << 20) orelse return error.TestUnexpectedResult);
    defer testing.allocator.free(meta);
    try testing.expect(std.mem.indexOf(u8, meta, "\"v\":6") != null);
    try testing.expect(std.mem.indexOf(u8, meta, "\"inherited_chunks\":4") != null);
    {
        var tier = try DiskTier.init(testing.allocator, io, base, "fp-v6", 0, 128);
        defer tier.deinit();
        var found = false;
        for (tier.entries.items) |*e| {
            if (e.id == heir_id) {
                found = true;
                try testing.expectEqual(@as(u32, 4), e.inherited_chunks);
            }
        }
        try testing.expect(found);
    }
    // An older binary's manifest (v5, no field) still loads: nothing inherited.
    var rewritten = std.ArrayList(u8).empty;
    defer rewritten.deinit(testing.allocator);
    try rewritten.appendSlice(testing.allocator, meta);
    _ = std.mem.replace(u8, rewritten.items, "\"v\":6", "\"v\":5", rewritten.items);
    const stripped = try std.mem.replaceOwned(u8, testing.allocator, rewritten.items, "\"inherited_chunks\":4,", "");
    defer testing.allocator.free(stripped);
    try kv_disk_fs.testWriteAt(io, base, meta_rel, stripped);
    {
        var tier = try DiskTier.init(testing.allocator, io, base, "fp-v6", 0, 128);
        defer tier.deinit();
        for (tier.entries.items) |*e| {
            if (e.id == heir_id) try testing.expectEqual(@as(u32, 0), e.inherited_chunks);
        }
    }
}

test "DiskTier chunk share: an heir links ONLY the donor's landed chunks; the donor's queued chunks and meta drain intact" {
    // A donor mid-persist is the common case: the heir links what is on disk, writes the rest,
    // and never touches the donor's queue.
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-landed", 0, 128);
    tier.ssd_first = true;
    tier.armTestSpace(1024 * 1024 * 1024 * 1024, 2048 * 1024 * 1024 * 1024);
    tier.enableBackgroundWriter();
    try testing.expect(tier.writer != null);

    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    try fillCache(&cache, s, 3, 600, 8, 0.0, .float32);
    const toks = chunkShareTokens(520);

    // The bound goes on the donor's commits (the write-through hook's form), not on the tier;
    // the heir commits unbounded, the way `flushPendingDisk` completes an entry.
    const donor_bound: u64 = 1;

    // Donor: chunks 0 and 1 landed, chunk 2 queued (writer paused).
    _ = try tier.appendCommitBounded(cache.entries, cache.step, cache.config, &toks.a, false, null, s, donor_bound);
    tier.drainWriter();
    _ = try tier.appendCommitBounded(cache.entries, cache.step, cache.config, &toks.a, false, null, s, donor_bound);
    tier.drainWriter();
    try testing.expectEqual(@as(u32, 256), tier.entries.items[0].kv_len);
    tier.writer.?.setPaused(true);
    defer if (tier.writer) |w| w.setPaused(false);
    _ = try tier.appendCommitBounded(cache.entries, cache.step, cache.config, &toks.a, false, null, s, donor_bound);
    try testing.expectEqual(@as(u32, 384), tier.entries.items[0].kv_len);
    const donor_id = tier.entries.items[0].id;
    try testing.expect(chunkStat(io, base, "fp-landed", donor_id, 2) == null); // still queued
    const dropped_before = tier.writer.?.files_dropped;

    // Heir: the overlap allows 4 whole chunks; only 2 have landed, so it links 2 and writes 2..4.
    _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &toks.b, false, null, s);
    try testing.expectEqual(@as(usize, 2), tier.entryCount());
    const heir = &tier.entries.items[1];
    try testing.expectEqual(@as(u32, 2), heir.inherited_chunks);
    try testing.expectEqual(@as(usize, 5), heir.chunk_bytes.len);
    try testing.expectEqual(@as(u32, 600), heir.kv_len);

    // The donor's queue was never touched.
    try testing.expectEqual(dropped_before, tier.writer.?.files_dropped);
    tier.writer.?.setPaused(false);
    tier.drainWriter();
    try testing.expectEqual(@as(u64, 0), tier.writeErrors());
    const d2 = chunkStat(io, base, "fp-landed", donor_id, 2).?;
    try testing.expectEqual(tier.entries.items[0].chunk_bytes[2], d2.size);
    try testing.expectEqual(@as(u64, 1), @as(u64, @intCast(d2.nlink))); // the heir wrote its own chunk 2
    inline for (.{ 0, 1 }) |i| try testing.expectEqual(@as(u64, 2), @as(u64, @intCast(chunkStat(io, base, "fp-landed", heir.id, i).?.nlink)));
    inline for (.{ 2, 3, 4 }) |i| try testing.expectEqual(@as(u64, 1), @as(u64, @intCast(chunkStat(io, base, "fp-landed", heir.id, i).?.nlink)));

    const heir_id = heir.id;
    tier.deinit();
    var tier2 = try DiskTier.init(testing.allocator, io, base, "fp-landed", 0, 128);
    defer tier2.deinit();
    try testing.expectEqual(@as(usize, 2), tier2.entryCount());
    for (tier2.entries.items) |*e| {
        if (e.id == donor_id) try testing.expectEqual(@as(u32, 384), e.kv_len);
        if (e.id == heir_id) {
            try testing.expectEqual(@as(u32, 600), e.kv_len);
            try testing.expectEqual(@as(u32, 2), e.inherited_chunks);
        }
    }
}

test "DiskTier: deinit RETURNS with the writer paused, and lands what was queued" {
    // `DiskTier.deinit` drains before it deinits the writer; teardown must lift a pause itself.
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    try fillCache(&cache, s, 3, 640, 8, 0.0, .float32); // > MIN_PERSIST_TOKENS
    var tokens: [640]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-paused-deinit", 0, 128);
    tier.ssd_first = true;
    tier.armTestSpace(1024 * 1024 * 1024 * 1024, 2048 * 1024 * 1024 * 1024);
    tier.enableBackgroundWriter();
    try testing.expect(tier.writer != null);
    tier.writer.?.setPaused(true);
    // No deferred unpause on purpose: teardown is the release under test.
    _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, null, s);
    try testing.expect(tier.writer.?.pendingBytes() > 0);

    // Not deferred: the bar is that the call returns.
    tier.deinit();

    // It lifted the pause rather than skipping the drain: the entry is really on disk.
    var tier2 = try DiskTier.init(testing.allocator, io, base, "fp-paused-deinit", 0, 128);
    defer tier2.deinit();
    try testing.expectEqual(@as(usize, 1), tier2.entryCount());
    try testing.expectEqual(@as(u32, 640), tier2.entries.items[0].kv_len);
}

test "kv_disk_persist: pointBudget does not underflow when ssm_max_per_entry is 1 and grid != newest" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-ptbudget", 0, 128);
    defer tier.deinit();
    tier.ssm_max_per_entry = 1;

    var small = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(small);
    // 256x256 f32 (~262 KiB) > non-point bytes (~67 KiB) so 2 * small > non_pts + small,
    // which previously underflowed `with - pts` in `pointBudget`.
    try mlx.check(mlx.mlx_zeros(&small, &[_]c_int{ 256, 256 }, 2, .float32, s));
    try mlx.check(mlx.mlx_array_eval(small));
    var big = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(big);
    try mlx.check(mlx.mlx_zeros(&big, &[_]c_int{ 512, 512 }, 2, .float32, s));
    try mlx.check(mlx.mlx_array_eval(big));
    var l0 = [_]trunk.SSMCacheEntrySnapshot{.{ .conv_state = big, .ssm_state = mlx.mlx_array_new(), .initialized = true }};
    var l1 = [_]trunk.SSMCacheEntrySnapshot{.{ .conv_state = small, .ssm_state = mlx.mlx_array_new(), .initialized = true }};
    var l2 = [_]trunk.SSMCacheEntrySnapshot{.{ .conv_state = small, .ssm_state = mlx.mlx_array_new(), .initialized = true }};
    const cps = [_]trunk.SSMCheckpoint{
        .{ .pos = 100, .layers = &l0 },
        .{ .pos = disk.POINT_GRID, .layers = &l1 },
        .{ .pos = disk.POINT_GRID + 100, .layers = &l2 },
    };
    const kept_pair = cps[1..3];
    const with_kept = tier.entryBytesAt(&.{}, disk.POINT_GRID + 100, kept_pair, &.{}, 0);
    const with_all = tier.entryBytesAt(&.{}, disk.POINT_GRID + 100, &cps, &.{}, 0);
    const raw_pair_pts = tier.pointFileBytes(&cps[1]) + tier.pointFileBytes(&cps[2]);
    try testing.expect(with_all > with_kept);
    try testing.expect(with_kept < raw_pair_pts);
    // Budget fits the scaled 2-point pair (`with_kept`), while all 3 points (`with_all`) overflow it.
    tier.max_bytes = with_kept + 1024;
    const budget = tier.pointBudget(&.{}, disk.POINT_GRID + 100, &cps, &.{}, 0);
    const expected_non_pts = with_kept - tier.pointFileBytes(&cps[1]);
    try testing.expectEqual(tier.max_bytes - expected_non_pts, budget);
}

test "kv_disk_persist: linkPointInto rejects duplicate pos and pending source files, and sameRowsBelow handles large pos" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-linkpt", 0, 128);
    defer tier.deinit();

    const dir1 = try std.fmt.allocPrint(testing.allocator, "{s}/e1", .{tier.root});
    defer testing.allocator.free(dir1);
    const dir2 = try std.fmt.allocPrint(testing.allocator, "{s}/e2", .{tier.root});
    defer testing.allocator.free(dir2);
    try tier.fs.mkdirp(dir1);
    try tier.fs.mkdirp(dir2);
    const pt1 = try std.fmt.allocPrint(testing.allocator, "{s}/s0000512.safetensors", .{dir1});
    defer testing.allocator.free(pt1);
    try tier.fs.writeInPlace(pt1, "stubpointbytes", .ssm);

    const t1 = try testing.allocator.dupe(u32, &.{ 1, 2, 3 });
    const t2 = try testing.allocator.dupe(u32, &.{ 1, 2, 3 });
    try tier.entries.append(testing.allocator, .{
        .id = 1,
        .tokens = t1,
        .kv_len = 512,
        .bytes = 14,
        .chunk_bytes = &.{},
        .ssm_positions = try testing.allocator.dupe(u32, &.{512}),
        .ssm_bytes = try testing.allocator.dupe(u64, &.{14}),
        .has_tools = false,
        .quant = .dense,
        .last_used = 1,
    });
    try tier.entries.append(testing.allocator, .{
        .id = 2,
        .tokens = t2,
        .kv_len = 512,
        .bytes = 14,
        .chunk_bytes = &.{},
        .ssm_positions = try testing.allocator.dupe(u32, &.{512}),
        .ssm_bytes = try testing.allocator.dupe(u64, &.{14}),
        .has_tools = false,
        .quant = .dense,
        .last_used = 2,
    });
    tier.total_bytes = 28;

    // Duplicate pos 512 must NOT insert a second copy or double-bill bytes.
    try expectError(error.PointAlreadyListed, tier.linkPointInto(1, 1, 512, 14));
    try testing.expectEqual(@as(usize, 1), tier.entries.items[1].ssm_positions.len);
    try testing.expectEqual(@as(u64, 28), tier.total_bytes);

    // Pending source point in background writer must be refused with PointNotLanded.
    tier.enableBackgroundWriter();
    tier.writer.?.setPaused(true);
    const pending_path = try std.fmt.allocPrint(testing.allocator, "{s}/s0000516.safetensors", .{dir1});
    const pending_bytes = try testing.allocator.dupe(u8, "pendingpointdata");
    try tier.fs.stageBytes(tier.writer.?, pending_path, pending_bytes, .ssm);
    try expectError(error.PointNotLanded, tier.linkPointInto(1, 1, 516, 16));
    tier.writer.?.setPaused(false);
    tier.drainWriter();

    // sameRowsBelow must not overflow u32 when p is near maxInt(u32).
    try testing.expect(!tier.sameRowsBelow(&tier.entries.items[0], &tier.entries.items[1], std.math.maxInt(u32)));
}

test "kv_disk_persist: appendSsmOnly frees qsa_segs on writeMeta failure" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-ssmonly-leak", 0, 128);
    defer tier.deinit();

    const dir1 = try std.fmt.allocPrint(testing.allocator, "{s}/e1", .{tier.root});
    defer testing.allocator.free(dir1);
    try tier.fs.mkdirp(dir1);
    // Fail writeMeta so appendSsmOnly exercises its error cleanup path.
    tier.fs.vfs.fail_write_substr = "meta.json";
    defer tier.fs.vfs.fail_write_substr = null;

    const segs = try testing.allocator.dupe(disk.SideSeg, &.{.{ .bytes = 128, .hash = 42 }});
    try tier.entries.append(testing.allocator, .{
        .id = 1,
        .tokens = try testing.allocator.dupe(u32, &.{ 1, 2, 3, 4 }),
        .kv_len = 4,
        .bytes = 128,
        .chunk_bytes = &.{},
        .ssm_positions = &.{},
        .ssm_bytes = &.{},
        .qsa_segs = segs,
        .has_tools = false,
        .quant = .dense,
        .last_used = 1,
    });
    // appendSsmOnly dupes qsa_segs inside persistQsaHistory, then fails in writeMeta; testing.allocator catches any leak!
    try expectError(error.NoSpaceLeft, tier.appendSsmOnly(0, null, null, &.{}, s));
}

test "kv_disk_persist: appendCommitWith uses max(restored.rows, rows_base) as landed so superseded off-grid points are pruned" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var cache = try KVCache.init(testing.allocator, 1);
    defer cache.deinit();
    try fillCache(&cache, s, 1, 10_500, 4, 0.0, .float32);
    const toks = try testing.allocator.alloc(u32, 10_500);
    defer testing.allocator.free(toks);
    for (toks, 0..) |*t, i| t.* = @intCast(100 + i);

    var srcs: [5][3]trunk.SSMCacheEntry = undefined;
    for (&srcs, 0..) |*sr, i| sr.* = buildHybridEntries(s, 11.0 + 10.0 * @as(f64, @floatFromInt(i)), 22.0 + 10.0 * @as(f64, @floatFromInt(i)));
    defer for (&srcs) |*sr| freeHybridEntries(sr);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-b4-landed", 0, 2048);
    defer tier.deinit();
    tier.ssd_first = true;
    tier.hold_stride = 8192;
    tier.armTestSpace(1 << 40, 2 << 40);

    // Seed entry with grid point 8192 and off-grid points 9000, 9500, 10000.
    var first = [_]trunk.SSMCheckpoint{
        try trunk.captureSsmCheckpoint(testing.allocator, &srcs[0], 8192, s),
        try trunk.captureSsmCheckpoint(testing.allocator, &srcs[1], 9000, s),
        try trunk.captureSsmCheckpoint(testing.allocator, &srcs[2], 9500, s),
        try trunk.captureSsmCheckpoint(testing.allocator, &srcs[3], 10_000, s),
    };
    defer for (&first) |*cp| cp.deinit(testing.allocator);
    _ = try tier.appendCommit(cache.entries, 10_000, cache.config, toks[0..10_000], false, &first, s);
    tier.drainWriter();
    const id = tier.entries.items[0].id;
    try testing.expectEqualSlices(u32, &.{ 8192, 9000, 9500, 10_000 }, tier.entries.items[0].ssm_positions);

    // Turn 2: restored from SSD at 9000 on Turn 1, then advanced live rollback base to 10000 (`rows_base = 10000`).
    // Committing a new point at 10200 must prune superseded off-grid points below 10000 (including 9500)!
    var next = [_]trunk.SSMCheckpoint{try trunk.captureSsmCheckpoint(testing.allocator, &srcs[4], 10_200, s)};
    defer next[0].deinit(testing.allocator);
    tier.rows_base = 10_000;
    defer tier.rows_base = std.math.maxInt(u32);
    _ = try tier.appendCommitWith(.{
        .kv_entries = cache.entries,
        .step = 10_500,
        .config = cache.config,
        .tokens = toks,
        .has_tools = false,
        .ssm_checkpoints = &next,
        .restored = .{ .id = id, .rows = 9000 },
    }, s, .{});
    tier.drainWriter();
    try testing.expectEqualSlices(u32, &.{ 8192, 10_000, 10_200 }, tier.entries.items[0].ssm_positions);
    try testing.expect(!tier.holdsPoint(id, 9500));
}

test "kv_disk_persist: multi-point commit flushes older spares instead of spilling incoming off-grid points" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var cache = try KVCache.init(testing.allocator, 2);
    defer cache.deinit();
    try fillCache(&cache, s, 2, 700, 8, 0.0, .float32);

    var tok_a: [700]u32 = undefined;
    var tok_b: [700]u32 = undefined;
    var tok_c: [700]u32 = undefined;
    for (0..700) |i| {
        tok_a[i] = @intCast(1000 + i);
        tok_b[i] = @intCast(5000 + i);
        tok_c[i] = @intCast(9000 + i);
    }

    var srcs: [6][3]trunk.SSMCacheEntry = undefined;
    for (&srcs, 0..) |*sr, i| sr.* = buildHybridEntries(s, 11.0 + 10.0 * @as(f64, @floatFromInt(i)), 22.0 + 10.0 * @as(f64, @floatFromInt(i)));
    defer for (&srcs) |*sr| freeHybridEntries(sr);

    // Measure one point's serialized size first, then test multi-conversation pressure at held_cap = 2 * one
    // (two spares filling held_cap) and held_cap = 4 * one (two full [P, R] conversations filling held_cap).
    var one: u64 = 0;
    {
        var probe = try DiskTier.init(testing.allocator, io, base, "fp-held-probe", 0, 128);
        defer probe.deinit();
        probe.ssd_first = true;
        probe.hold_stride = 256;
        probe.enableBackgroundWriter();
        probe.armTestSpace(1 << 40, 2 << 40);
        probe.held_cap_for_test = 1 << 30;
        var cps = [_]trunk.SSMCheckpoint{try trunk.captureSsmCheckpoint(testing.allocator, &srcs[0], 600, s)};
        defer cps[0].deinit(testing.allocator);
        _ = try probe.appendCommitWith(.{
            .kv_entries = cache.entries,
            .step = 700,
            .config = cache.config,
            .tokens = &tok_a,
            .has_tools = false,
            .ssm_checkpoints = &cps,
        }, s, .{});
        probe.drainWriter();
        one = probe.held.items[0].bytes.len;
        try testing.expect(one > 0);
    }

    // Case 1: held_cap = 4 * one (max_concurrent = 2), held_slack = one.
    // Conv A [P_a, R_a] and Conv C [P_c, R_c] fill held_cap; Conv B commits [P_b, R_b] in one commit.
    // Both P_b and R_b must stay held in RAM while older spares P_a and P_c flush to SSD.
    {
        var tier = try DiskTier.init(testing.allocator, io, base, "fp-held-multi-4", 0, 128);
        defer tier.deinit();
        tier.ssd_first = true;
        tier.hold_stride = 256;
        tier.enableBackgroundWriter();
        tier.armTestSpace(1 << 40, 2 << 40);
        tier.held_cap_for_test = 4 * one;
        tier.held_slack = one;

        var cps_a = [_]trunk.SSMCheckpoint{
            try trunk.captureSsmCheckpoint(testing.allocator, &srcs[0], 600, s),
            try trunk.captureSsmCheckpoint(testing.allocator, &srcs[1], 700, s),
        };
        defer for (&cps_a) |*cp| cp.deinit(testing.allocator);
        _ = try tier.appendCommitWith(.{
            .kv_entries = cache.entries,
            .step = 700,
            .config = cache.config,
            .tokens = &tok_a,
            .has_tools = false,
            .ssm_checkpoints = &cps_a,
        }, s, .{});
        const id_a = tier.last_store_id.?;

        var cps_c = [_]trunk.SSMCheckpoint{
            try trunk.captureSsmCheckpoint(testing.allocator, &srcs[2], 610, s),
            try trunk.captureSsmCheckpoint(testing.allocator, &srcs[3], 690, s),
        };
        defer for (&cps_c) |*cp| cp.deinit(testing.allocator);
        _ = try tier.appendCommitWith(.{
            .kv_entries = cache.entries,
            .step = 700,
            .config = cache.config,
            .tokens = &tok_c,
            .has_tools = false,
            .ssm_checkpoints = &cps_c,
        }, s, .{});
        const id_c = tier.last_store_id.?;
        tier.drainWriter();
        try testing.expectEqual(4 * one, tier.held_bytes);
        try testing.expectEqual(@as(u64, 0), tier.point_bytes_written);

        var cps_b = [_]trunk.SSMCheckpoint{
            try trunk.captureSsmCheckpoint(testing.allocator, &srcs[4], 620, s),
            try trunk.captureSsmCheckpoint(testing.allocator, &srcs[5], 680, s),
        };
        defer for (&cps_b) |*cp| cp.deinit(testing.allocator);
        _ = try tier.appendCommitWith(.{
            .kv_entries = cache.entries,
            .step = 700,
            .config = cache.config,
            .tokens = &tok_b,
            .has_tools = false,
            .ssm_checkpoints = &cps_b,
        }, s, .{});
        const id_b = tier.last_store_id.?;
        tier.drainWriter();

        try testing.expectEqual(@as(u64, 0), tier.writeErrors());
        try testing.expect(tier.held_bytes <= 4 * one);
        try testing.expect(tier.holdsPoint(id_b, 620));
        try testing.expect(tier.holdsPoint(id_b, 680));
        // Both incoming points of conv B stay held in RAM; older spares P_a and P_c flushed instead.
        try testing.expect(tier.heldIndex(id_b, 620) != null);
        try testing.expect(tier.heldIndex(id_b, 680) != null);
        try testing.expect(tier.heldIndex(id_a, 600) == null);
        try testing.expect(tier.heldIndex(id_c, 610) == null);
        try testing.expect(tier.heldIndex(id_a, 700) != null);
        try testing.expect(tier.heldIndex(id_c, 690) != null);
        try testing.expect(tier.holdsPoint(id_a, 600));
        try testing.expect(tier.holdsPoint(id_c, 610));
    }

    // Case 2: held_cap = 2 * one (max_concurrent = 1), held_slack = one.
    // Two older conversations hold one spare each (below an on-grid top) filling held_cap = 2 * one;
    // Conv B commits [P_b, R_b] in one commit and keeps both P_b and R_b held in RAM.
    {
        var tier = try DiskTier.init(testing.allocator, io, base, "fp-held-multi-2", 0, 128);
        defer tier.deinit();
        tier.ssd_first = true;
        tier.hold_stride = 256;
        tier.enableBackgroundWriter();
        tier.armTestSpace(1 << 40, 2 << 40);
        tier.held_cap_for_test = 2 * one;
        tier.held_slack = one;

        var cps_a = [_]trunk.SSMCheckpoint{
            try trunk.captureSsmCheckpoint(testing.allocator, &srcs[0], 400, s),
            try trunk.captureSsmCheckpoint(testing.allocator, &srcs[1], 512, s), // on-grid top -> 400 is spare
        };
        defer for (&cps_a) |*cp| cp.deinit(testing.allocator);
        _ = try tier.appendCommitWith(.{
            .kv_entries = cache.entries,
            .step = 700,
            .config = cache.config,
            .tokens = &tok_a,
            .has_tools = false,
            .ssm_checkpoints = &cps_a,
        }, s, .{});
        const id_a = tier.last_store_id.?;

        var cps_c = [_]trunk.SSMCheckpoint{
            try trunk.captureSsmCheckpoint(testing.allocator, &srcs[2], 420, s),
            try trunk.captureSsmCheckpoint(testing.allocator, &srcs[3], 512, s), // on-grid top -> 420 is spare
        };
        defer for (&cps_c) |*cp| cp.deinit(testing.allocator);
        _ = try tier.appendCommitWith(.{
            .kv_entries = cache.entries,
            .step = 700,
            .config = cache.config,
            .tokens = &tok_c,
            .has_tools = false,
            .ssm_checkpoints = &cps_c,
        }, s, .{});
        const id_c = tier.last_store_id.?;
        tier.drainWriter();
        try testing.expectEqual(2 * one, tier.held_bytes);

        var cps_b = [_]trunk.SSMCheckpoint{
            try trunk.captureSsmCheckpoint(testing.allocator, &srcs[4], 620, s),
            try trunk.captureSsmCheckpoint(testing.allocator, &srcs[5], 680, s),
        };
        defer for (&cps_b) |*cp| cp.deinit(testing.allocator);
        _ = try tier.appendCommitWith(.{
            .kv_entries = cache.entries,
            .step = 700,
            .config = cache.config,
            .tokens = &tok_b,
            .has_tools = false,
            .ssm_checkpoints = &cps_b,
        }, s, .{});
        const id_b = tier.last_store_id.?;
        tier.drainWriter();

        try testing.expectEqual(@as(u64, 0), tier.writeErrors());
        try testing.expect(tier.held_bytes <= 2 * one);
        try testing.expect(tier.holdsPoint(id_b, 620));
        try testing.expect(tier.holdsPoint(id_b, 680));
        try testing.expect(tier.heldIndex(id_b, 620) != null);
        try testing.expect(tier.heldIndex(id_b, 680) != null);
        try testing.expect(tier.heldIndex(id_a, 400) == null);
        try testing.expect(tier.heldIndex(id_c, 420) == null);
        try testing.expect(tier.holdsPoint(id_a, 400));
        try testing.expect(tier.holdsPoint(id_c, 420));
    }
}

test "kv_disk_persist: extending commit with [P2, T2, R2] at held_cap prunes superseded points with zero SSD spill" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var cache = try KVCache.init(testing.allocator, 2);
    defer cache.deinit();
    try fillCache(&cache, s, 2, 1000, 8, 0.0, .float32);

    var toks: [1000]u32 = undefined;
    for (&toks, 0..) |*t, i| t.* = @intCast(2000 + i);

    var srcs: [5][3]trunk.SSMCacheEntry = undefined;
    for (&srcs, 0..) |*sr, i| sr.* = buildHybridEntries(s, 11.0 + 10.0 * @as(f64, @floatFromInt(i)), 22.0 + 10.0 * @as(f64, @floatFromInt(i)));
    defer for (&srcs) |*sr| freeHybridEntries(sr);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-held-extend-3pt", 0, 128);
    defer tier.deinit();
    tier.ssd_first = true;
    tier.hold_stride = 256;
    tier.enableBackgroundWriter();
    tier.armTestSpace(1 << 40, 2 << 40);
    tier.held_cap_for_test = 1 << 30;

    // Turn 1: seed conv A with [P1=600, R1=700] held in RAM, then lock held_cap = 2 * one, held_slack = one.
    var cps1 = [_]trunk.SSMCheckpoint{
        try trunk.captureSsmCheckpoint(testing.allocator, &srcs[0], 600, s),
        try trunk.captureSsmCheckpoint(testing.allocator, &srcs[1], 700, s),
    };
    defer for (&cps1) |*cp| cp.deinit(testing.allocator);
    _ = try tier.appendCommitWith(.{
        .kv_entries = cache.entries,
        .step = 700,
        .config = cache.config,
        .tokens = toks[0..700],
        .has_tools = false,
        .ssm_checkpoints = &cps1,
    }, s, .{});
    tier.drainWriter();
    const id = tier.entries.items[0].id;
    try testing.expectEqual(@as(usize, 2), tier.held.items.len);
    const one = tier.held.items[0].bytes.len;
    tier.held_cap_for_test = 2 * one;
    tier.held_slack = one;
    try testing.expectEqual(2 * one, tier.held_bytes);
    try testing.expectEqual(@as(u64, 0), tier.point_bytes_written);

    // Turn 2: extend conv A with 3 off-grid points [P2=800, T2=850, R2=900] (stride 256: 768 is grid, 800/850/900 off-grid).
    // P1 and R1 are superseded by [T2, R2], and P2 is strictly below held spare T2 < R2: zero SSD spill!
    var cps2 = [_]trunk.SSMCheckpoint{
        try trunk.captureSsmCheckpoint(testing.allocator, &srcs[2], 800, s),
        try trunk.captureSsmCheckpoint(testing.allocator, &srcs[3], 850, s),
        try trunk.captureSsmCheckpoint(testing.allocator, &srcs[4], 900, s),
    };
    defer for (&cps2) |*cp| cp.deinit(testing.allocator);
    _ = try tier.appendCommitWith(.{
        .kv_entries = cache.entries,
        .step = 900,
        .config = cache.config,
        .tokens = toks[0..900],
        .has_tools = false,
        .ssm_checkpoints = &cps2,
    }, s, .{});
    tier.drainWriter();

    try testing.expectEqual(@as(u64, 0), tier.writeErrors());
    try testing.expectEqual(@as(u64, 0), tier.point_bytes_written);
    try testing.expectEqual(2 * one, tier.held_bytes);
    try testing.expect(tier.heldIndex(id, 900) != null);
    try testing.expect(tier.heldIndex(id, 850) != null);
    try testing.expect(tier.heldIndex(id, 800) == null);
    try testing.expect(!tier.holdsPoint(id, 800));
    try testing.expect(!tier.holdsPoint(id, 700));
    try testing.expect(!tier.holdsPoint(id, 600));
}

test "kv_disk_persist: pruneExtendedHeld, holdPointForCommit, and fitHeld spare a restoring held point" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var cache = try KVCache.init(testing.allocator, 2);
    defer cache.deinit();
    try fillCache(&cache, s, 2, 1000, 8, 0.0, .float32);

    var tok_a: [1000]u32 = undefined;
    for (&tok_a, 0..) |*t, i| t.* = @intCast(3000 + i);
    var tok_b: [700]u32 = undefined;
    for (&tok_b, 0..) |*t, i| t.* = @intCast(5000 + i);

    var srcs: [6][3]trunk.SSMCacheEntry = undefined;
    for (&srcs, 0..) |*sr, i| sr.* = buildHybridEntries(s, 7.0 + 10.0 * @as(f64, @floatFromInt(i)), 17.0 + 10.0 * @as(f64, @floatFromInt(i)));
    defer for (&srcs) |*sr| freeHybridEntries(sr);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-held-restoring-guard", 0, 128);
    defer tier.deinit();
    tier.ssd_first = true;
    tier.hold_stride = 256;
    tier.enableBackgroundWriter();
    tier.armTestSpace(1 << 40, 2 << 40);
    tier.held_cap_for_test = 1 << 30;

    // Seed conv A with [600, 700] held in RAM; 600 is marked spare and protected by `tier.restoring`.
    var cps_a1 = [_]trunk.SSMCheckpoint{
        try trunk.captureSsmCheckpoint(testing.allocator, &srcs[0], 600, s),
        try trunk.captureSsmCheckpoint(testing.allocator, &srcs[1], 700, s),
    };
    defer for (&cps_a1) |*cp| cp.deinit(testing.allocator);
    _ = try tier.appendCommitWith(.{
        .kv_entries = cache.entries,
        .step = 700,
        .config = cache.config,
        .tokens = tok_a[0..700],
        .has_tools = false,
        .ssm_checkpoints = &cps_a1,
    }, s, .{});
    tier.drainWriter();
    const id_a = tier.entries.items[0].id;
    const one = tier.held.items[0].bytes.len;
    tier.held_cap_for_test = 2 * one;
    tier.held_slack = one;
    tier.restoring = .{ .id = id_a, .pos = 600 };
    defer tier.restoring = null;

    // Case 1: Extending conv A with [800, 900] must NOT drop or flush restoring point (id_a, 600).
    var cps_a2 = [_]trunk.SSMCheckpoint{
        try trunk.captureSsmCheckpoint(testing.allocator, &srcs[2], 800, s),
        try trunk.captureSsmCheckpoint(testing.allocator, &srcs[3], 900, s),
    };
    defer for (&cps_a2) |*cp| cp.deinit(testing.allocator);
    _ = try tier.appendCommitWith(.{
        .kv_entries = cache.entries,
        .step = 900,
        .config = cache.config,
        .tokens = tok_a[0..900],
        .has_tools = false,
        .ssm_checkpoints = &cps_a2,
    }, s, .{});
    tier.drainWriter();
    try testing.expect(tier.heldIndex(id_a, 600) != null);
    try testing.expect(tier.holdsPoint(id_a, 600));
    try testing.expect(tier.heldIndex(id_a, 900) != null);
    try testing.expect(tier.held_bytes <= 2 * one);

    // Case 2: Unrelated conv B commits [620, 680] at held_cap = 2 * one:
    // pickHeldFlushVictim / holdPointForCommit / fitHeld must spare restoring (id_a, 600) and flush unprotected points instead.
    var cps_b = [_]trunk.SSMCheckpoint{
        try trunk.captureSsmCheckpoint(testing.allocator, &srcs[4], 620, s),
        try trunk.captureSsmCheckpoint(testing.allocator, &srcs[5], 680, s),
    };
    defer for (&cps_b) |*cp| cp.deinit(testing.allocator);
    _ = try tier.appendCommitWith(.{
        .kv_entries = cache.entries,
        .step = 700,
        .config = cache.config,
        .tokens = &tok_b,
        .has_tools = false,
        .ssm_checkpoints = &cps_b,
    }, s, .{});
    const id_b = tier.last_store_id.?;
    tier.drainWriter();

    try testing.expect(tier.heldIndex(id_a, 600) != null);
    try testing.expect(tier.holdsPoint(id_a, 600));
    try testing.expect(tier.heldIndex(id_a, 900) == null);
    try testing.expect(tier.holdsPoint(id_a, 900));
    try testing.expect(tier.heldIndex(id_b, 680) != null);
    try testing.expect(tier.holdsPoint(id_b, 620));
    try testing.expect(tier.held_bytes <= 2 * one);
}

test "kv_disk_persist: ssmTargetPositions trims oldest volume points for ssm_budget while keeping ram_held spare points" {
    try mlx.requireGpu();
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-ssm-budget-vol", 0, 128);
    defer tier.deinit();
    tier.enableBackgroundWriter();
    tier.points_hold_state = true;
    tier.hold_stride = POINT_GRID;
    tier.held_cap_for_test = 64 << 20;

    var src = buildHybridEntries(s, 3.0, 4.0);
    defer freeHybridEntries(&src);
    const g1: u32 = POINT_GRID;
    const held_spare: u32 = POINT_GRID + 128;
    const flushed_offgrid: u32 = POINT_GRID + 256;
    const g2: u32 = 2 * POINT_GRID;
    const g3: u32 = 3 * POINT_GRID;
    const tip: u32 = 3 * POINT_GRID + 640;

    var cp_spare = try trunk.captureSsmCheckpoint(testing.allocator, &src, held_spare, s);
    defer cp_spare.deinit(testing.allocator);
    var cp_g3 = try trunk.captureSsmCheckpoint(testing.allocator, &src, g3, s);
    defer cp_g3.deinit(testing.allocator);
    var cp_tip = try trunk.captureSsmCheckpoint(testing.allocator, &src, tip, s);
    defer cp_tip.deinit(testing.allocator);

    try testing.expectEqual(DiskTier.PointStorage.volume, tier.pointStorage(g1));
    try testing.expectEqual(DiskTier.PointStorage.volume, tier.pointStorage(g2));
    try testing.expectEqual(DiskTier.PointStorage.volume, tier.pointStorage(g3));
    try testing.expectEqual(DiskTier.PointStorage.ram_held, tier.pointStorage(held_spare));
    try testing.expectEqual(DiskTier.PointStorage.ram_held, tier.pointStorage(tip));
    try testing.expect(tier.pointVolumeBytes(&cp_g3) > 0);
    try testing.expectEqual(@as(u64, 0), tier.pointVolumeBytes(&cp_tip));

    const unit = tier.pointFileBytes(&cp_g3);
    // A checkpoint exceeding heldCap() cannot stay in RAM and must be priced at its volume size.
    const saved_cap = tier.held_cap_for_test;
    tier.held_cap_for_test = unit - 1;
    try testing.expectEqual(unit, tier.pointVolumeBytes(&cp_tip));
    tier.held_cap_for_test = saved_cap;
    try testing.expectEqual(@as(u64, 0), tier.pointVolumeBytes(&cp_tip));

    // Part A: hold `held_spare` in tier.held for entry 1; old_positions also includes `g1, g2`.
    // Budget fits 2 volume points: 3 volume points (g1, g2, g3) drop g1 while keeping `held_spare` and brand-new `tip`.
    _ = try tier.holdPoint(1, "fp-ssm-budget-vol/e1", &cp_spare, s);
    const cps = [_]trunk.SSMCheckpoint{ cp_g3, cp_tip };
    const old_a = [_]u32{ g1, held_spare, g2 };
    tier.ssm_budget = 2 * unit;
    const kept_two = try tier.ssmTargetPositions(1, &old_a, &cps, tip, null);
    defer testing.allocator.free(kept_two);
    try testing.expectEqual(@as(usize, 1), tier.ssm_budget_drops);
    try testing.expectEqualSlices(u32, &.{ held_spare, g2, g3, tip }, kept_two);

    tier.ssm_budget = unit;
    const kept_one = try tier.ssmTargetPositions(1, &old_a, &cps, tip, null);
    defer testing.allocator.free(kept_one);
    try testing.expectEqual(@as(usize, 2), tier.ssm_budget_drops);
    try testing.expectEqualSlices(u32, &.{ held_spare, g3, tip }, kept_one);

    // Part B: `flushed_offgrid` is in `old_positions` but NOT in `tier.held` (already on SSD).
    // It must be counted in `vol_count` and dropped under `ssm_budget`, while `held_spare` (in `tier.held`) stays.
    const old_b = [_]u32{ g1, held_spare, flushed_offgrid, g2 };
    tier.ssm_budget = 2 * unit;
    const kept_b = try tier.ssmTargetPositions(1, &old_b, &cps, tip, null);
    defer testing.allocator.free(kept_b);
    try testing.expectEqual(@as(usize, 2), tier.ssm_budget_drops);
    try testing.expectEqualSlices(u32, &.{ held_spare, g2, g3, tip }, kept_b);
}

test "L-82: failed index commit keeps prior ring restore-point files intact on disk" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    // Build a ringed cache with 1536 tokens and seed RING_DISK_MAX_PER_ENTRY (8) chunk-aligned ring files on disk.
    const total_toks = 1536;
    var cache = try KVCache.init(testing.allocator, 2);
    defer cache.deinit();
    try fillCache(&cache, s, 2, total_toks, 8, 0.0, .float32);
    cache.entries[0].ringed = true;
    var tokens: [total_toks]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);

    // Commit incrementally at 8 chunk-aligned positions >= MIN_DISK_ADVANTAGE_TOKENS (512) so all 8 ring files land.
    const initial_positions = [_]u32{ 512, 640, 768, 896, 1024, 1152, 1280, 1408 };
    {
        var tier = try DiskTier.init(testing.allocator, io, base, "fp-l82-ring", 0, 128);
        defer tier.deinit();
        for (initial_positions) |pos| {
            const rc: disk.RingCommit = .{ .window = 64 };
            _ = try tier.appendCommitWithRing(cache.entries, pos, cache.config, tokens[0..pos], false, null, null, rc, s);
        }
        try testing.expectEqual(@as(usize, 1), tier.entryCount());
        try testing.expectEqual(@as(usize, RING_DISK_MAX_PER_ENTRY), tier.entries.items[0].rings.len);

        // Inject failure on meta.json so the next commit fails at writeMeta after persistRings!
        tier.fs.vfs.fail_write_substr = "meta.json";
        defer tier.fs.vfs.fail_write_substr = null;

        // Extending to 1536 wants a 9th ring file, which causes retention to drop one prior ring file.
        const rc_next: disk.RingCommit = .{ .window = 64 };
        try expectError(error.NoSpaceLeft, tier.appendCommitWithRing(cache.entries, 1536, cache.config, tokens[0..1536], false, null, null, rc_next, s));

        // ALL 8 prior ring files must STILL exist intact on disk because the index commit failed!
        for (initial_positions) |pos| {
            var rbuf: [512]u8 = undefined;
            const rpath = try std.fmt.bufPrint(&rbuf, "{s}/e1/r{d:0>7}.safetensors", .{ tier.root, pos });
            try testing.expect(tier.fs.stat(rpath) != null);
        }
    }

    // Reloading from disk recovers all 8 prior ring files cleanly.
    var reloaded = try DiskTier.init(testing.allocator, io, base, "fp-l82-ring", 0, 128);
    defer reloaded.deinit();
    try testing.expectEqual(@as(usize, 1), reloaded.entryCount());
    try testing.expectEqual(@as(usize, RING_DISK_MAX_PER_ENTRY), reloaded.entries.items[0].rings.len);
}

test "L-82: failed index commit keeps prior SSM restore-point files intact on disk" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    try fillCache(&cache, s, 3, 640, 8, 0.0, .float32);
    var tokens: [640]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);

    var src128 = buildHybridEntries(s, 100.0, 500.0);
    defer freeHybridEntries(&src128);
    var src256 = buildHybridEntries(s, 200.0, 600.0);
    defer freeHybridEntries(&src256);
    var src384 = buildHybridEntries(s, 300.0, 700.0);
    defer freeHybridEntries(&src384);
    var cps1 = [_]trunk.SSMCheckpoint{
        try trunk.captureSsmCheckpoint(testing.allocator, &src128, 128, s),
        try trunk.captureSsmCheckpoint(testing.allocator, &src256, 256, s),
    };
    defer for (&cps1) |*cp| cp.deinit(testing.allocator);
    var cps2 = [_]trunk.SSMCheckpoint{
        try trunk.captureSsmCheckpoint(testing.allocator, &src384, 384, s),
    };
    defer for (&cps2) |*cp| cp.deinit(testing.allocator);

    {
        var tier = try DiskTier.init(testing.allocator, io, base, "fp-l82-ssm", 0, 128);
        defer tier.deinit();
        tier.ssm_max_per_entry = 2;

        _ = try tier.appendCommit(cache.entries, 512, cache.config, tokens[0..512], false, &cps1, s);
        try testing.expectEqualSlices(u32, &.{ 128, 256 }, tier.entries.items[0].ssm_positions);

        // Inject failure on meta.json so adding pos=384 (which wants to drop pos=128) fails at writeMeta!
        tier.fs.vfs.fail_write_substr = "meta.json";
        defer tier.fs.vfs.fail_write_substr = null;

        try expectError(error.NoSpaceLeft, tier.appendCommit(cache.entries, 640, cache.config, tokens[0..640], false, &cps2, s));

        // Prior restore-point files s0000128 and s0000256 MUST still exist intact on disk!
        for ([_]u32{ 128, 256 }) |pos| {
            var spbuf: [512]u8 = undefined;
            const spath = try std.fmt.bufPrint(&spbuf, "{s}/e1/s{d:0>7}.safetensors", .{ tier.root, pos });
            try testing.expect(tier.fs.stat(spath) != null);
        }
    }

    // Reload after failed commit: both prior SSM checkpoints survive intact!
    var reloaded = try DiskTier.init(testing.allocator, io, base, "fp-l82-ssm", 0, 128);
    defer reloaded.deinit();
    try testing.expectEqual(@as(usize, 1), reloaded.entryCount());
    try testing.expectEqualSlices(u32, &.{ 128, 256 }, reloaded.entries.items[0].ssm_positions);
}

test "R3S-05: same-kv_len token extension commit persists spec sidecar and extended tokens" {
    const io = testing.io;
    const s = mlx.gpuStream();
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-r3s-same-kvlen", 0, 128);
    defer tier.deinit();

    var cache = try KVCache.init(testing.allocator, 1);
    defer cache.deinit();
    try fillCache(&cache, s, 1, 512, 8, 0.0, .float32);

    var tokens: [520]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 21);

    // Initial commit: 512 tokens, kv_len=512, no spec sidecar.
    try testing.expectEqual(PersistOutcome.persisted, try tier.appendCommit(cache.entries, 512, cache.config, tokens[0..512], false, null, s));
    try testing.expectEqual(@as(usize, 1), tier.entryCount());
    try testing.expect(tier.entries.items[0].spec_mtp == null);

    // Follow-up commit: extended token record (520 tokens) at the same kv_len=512, carrying an MTP spec snapshot.
    var mcache = try KVCache.init(testing.allocator, 1);
    defer mcache.deinit();
    try fillCache(&mcache, s, 1, 16, 8, 1.0, .float32);
    const mspec: SpecCommit = .{ .entries = mcache.entries, .step = 16, .config = mcache.config, .base_pos = 496 };

    const out = try tier.appendCommitWithSpec(cache.entries, 512, cache.config, tokens[0..520], false, null, mspec, s);
    try testing.expectEqual(PersistOutcome.persisted, out);
    try testing.expect(tier.entries.items[0].spec_mtp != null);
    try testing.expectEqual(@as(usize, 520), tier.entries.items[0].tokens.len);
}

test "R3S-06: failed appendSsmOnly does not leak unlisted ghost held points in DiskTier.held" {
    const io = testing.io;
    const s = mlx.gpuStream();
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-r3s-ghost-held", 0, 128);
    defer tier.deinit();
    tier.enableBackgroundWriter();
    tier.hold_stride = 4096;
    tier.held_cap_for_test = 16 << 20;

    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    try fillCache(&cache, s, 3, 600, 8, 0.0, .float32);
    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 31);

    var ssm1 = buildHybridEntries(s, 1.0, 2.0);
    defer freeHybridEntries(&ssm1);
    var cp1 = try trunk.captureSsmCheckpoint(testing.allocator, &ssm1, 512, s);
    defer cp1.deinit(testing.allocator);
    _ = try tier.appendCommit(cache.entries, 600, cache.config, &tokens, false, &.{cp1}, s);
    tier.drainWriter();
    const id = tier.entries.items[0].id;
    const held_before = tier.held.items.len;
    const held_bytes_before = tier.held_bytes;

    // Pass a bad RingSource so persistRings fails right after persistSsmCheckpoints holds (id, 560).
    var bad_entry = trunk.newEmptyKVEntry();
    defer trunk.resetKVEntry(&bad_entry);
    bad_entry.initialized = true;
    bad_entry.ringed = true;
    const bad_ring: DiskTier.RingSource = .{
        .pos = 560,
        .rows = 16,
        .entries = (&bad_entry)[0..1],
    };

    var ssm2 = buildHybridEntries(s, 3.0, 4.0);
    defer freeHybridEntries(&ssm2);
    var cp2 = try trunk.captureSsmCheckpoint(testing.allocator, &ssm2, 560, s);
    defer cp2.deinit(testing.allocator);

    try expectError(error.DiskCacheBadShape, tier.appendSsmOnly(0, &.{cp2}, null, &.{bad_ring}, s));
    try testing.expect(tier.heldIndex(id, 560) == null);
    try testing.expectEqual(held_before, tier.held.items.len);
    try testing.expectEqual(held_bytes_before, tier.held_bytes);
}

test "R3S-06: failed extend commit rolls back newly held points in DiskTier.held" {
    const io = testing.io;
    const s = mlx.gpuStream();
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-r3s-extend-held", 0, 128);
    defer tier.deinit();
    tier.hold_stride = 4096;
    tier.held_cap_for_test = 16 << 20;

    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    try fillCache(&cache, s, 3, 640, 8, 0.0, .float32);
    var tokens: [640]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 51);

    var ssm1 = buildHybridEntries(s, 1.0, 2.0);
    defer freeHybridEntries(&ssm1);
    var cp1 = try trunk.captureSsmCheckpoint(testing.allocator, &ssm1, 512, s);
    defer cp1.deinit(testing.allocator);
    _ = try tier.appendCommit(cache.entries, 512, cache.config, tokens[0..512], false, &.{cp1}, s);
    const id = tier.entries.items[0].id;
    const held_before = tier.held.items.len;
    const held_bytes_before = tier.held_bytes;

    // Inject failure on meta.json so extending to 640 with a new held point at 600 fails at writeMeta.
    tier.fs.vfs.fail_write_substr = "meta.json";
    defer tier.fs.vfs.fail_write_substr = null;

    var ssm2 = buildHybridEntries(s, 3.0, 4.0);
    defer freeHybridEntries(&ssm2);
    var cp2 = try trunk.captureSsmCheckpoint(testing.allocator, &ssm2, 600, s);
    defer cp2.deinit(testing.allocator);

    try expectError(error.NoSpaceLeft, tier.appendCommit(cache.entries, 640, cache.config, tokens[0..640], false, &.{ cp1, cp2 }, s));
    try testing.expect(tier.heldIndex(id, 600) == null);
    try testing.expectEqual(held_before, tier.held.items.len);
    try testing.expectEqual(held_bytes_before, tier.held_bytes);
}

test "R3S-10: failed writeSpecSidecar on extend preserves prior spec and total_bytes accounting" {
    const io = testing.io;
    const s = mlx.gpuStream();
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-r3s-spec-drift", 0, 128);
    defer tier.deinit();

    var cache = try KVCache.init(testing.allocator, 1);
    defer cache.deinit();
    try fillCache(&cache, s, 1, 640, 8, 0.0, .float32);
    var tokens: [640]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 41);

    // Commit 512 tokens with a valid MTP spec sidecar on disk.
    var mcache = try KVCache.init(testing.allocator, 1);
    defer mcache.deinit();
    try fillCache(&mcache, s, 1, 16, 8, 1.0, .float32);
    const good_spec: SpecCommit = .{ .entries = mcache.entries, .step = 16, .config = mcache.config, .base_pos = 496 };
    _ = try tier.appendCommitWithSpec(cache.entries, 512, cache.config, tokens[0..512], false, null, good_spec, s);
    const id = tier.entries.items[0].id;
    const spec_path = try std.fmt.allocPrint(testing.allocator, "{s}/e{d}/spec.safetensors", .{ tier.root, id });
    defer testing.allocator.free(spec_path);
    const spec_on_disk = tier.fs.size(spec_path) orelse return error.TestUnexpectedResult;
    try testing.expect(spec_on_disk > 0);

    // Extend to 640 tokens with a SpecCommit that fails inside writeSpecSidecar (step = 0 -> DiskCacheEmptyEntry).
    const bad_spec: SpecCommit = .{ .entries = mcache.entries, .step = 0, .config = mcache.config, .base_pos = 624 };
    _ = try tier.appendCommitWithSpec(cache.entries, 640, cache.config, tokens[0..640], false, null, bad_spec, s);

    // Prior spec metadata, spec_bytes, and total_bytes accounting must stay aligned with spec.safetensors on disk.
    try testing.expectEqual(spec_on_disk, tier.entries.items[0].spec_bytes);
    try testing.expect(tier.entries.items[0].spec_mtp != null);
    try testing.expect(tier.fs.stat(spec_path) != null);
    var loaded = tier.loadSpecSnap(0, 1, mcache.config) orelse return error.TestUnexpectedResult;
    defer loaded.snap.deinit();
    try testing.expectEqual(@as(usize, 496), loaded.base);
}

test "R2D-03: cutEntryTo on sole inherited resident followed by off-chunk extend preserves exact total_bytes" {
    const io = testing.io;
    const s = mlx.gpuStream();
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-r2d-cut-inh", 0, 512);
    defer tier.deinit();
    tier.ssd_first = true;
    tier.armTestSpace(1 << 40, 2 << 40);

    var cache = try KVCache.init(testing.allocator, 1);
    defer cache.deinit();
    try fillCache(&cache, s, 1, 1600, 8, 1.0, .float32);

    var tok_donor: [1200]u32 = undefined;
    for (&tok_donor, 0..) |*t, i| t.* = @intCast(100 + i);
    var tok_heir: [1500]u32 = undefined;
    @memcpy(tok_heir[0..1024], tok_donor[0..1024]);
    for (tok_heir[1024..], 0..) |*t, i| t.* = @intCast(50_000 + i);

    // Donor commits 1200 tokens (3 chunks: 0, 1, 2).
    _ = try tier.appendCommit(cache.entries, 1200, cache.config, &tok_donor, false, null, s);
    // Heir shares first 1024 tokens -> inherits chunks 0 and 1 (inherited_chunks = 2).
    _ = try tier.appendCommit(cache.entries, 1200, cache.config, tok_heir[0..1200], false, null, s);
    try testing.expectEqual(@as(usize, 2), tier.entryCount());
    try testing.expectEqual(@as(u32, 2), tier.entries.items[1].inherited_chunks);

    // Evict donor so heir is the sole resident (c0, c1 now nlink == 1, billed in total_bytes).
    tier.removeAt(0);
    try testing.expectEqual(@as(usize, 1), tier.entryCount());

    // Cut heir to off-chunk-boundary 700 (keeps chunks 0, 1; chunk 1 is partial).
    tier.cutEntryTo(0, 700);
    try testing.expectEqual(@as(u32, 700), tier.entries.items[0].kv_len);

    // Extend heir to 1500: keep = 700 / 512 = 1; rewrites chunk 1 and writes chunk 2.
    _ = try tier.appendCommit(cache.entries, 1500, cache.config, &tok_heir, false, null, s);
    try testing.expectEqual(@as(u32, 1500), tier.entries.items[0].kv_len);

    // Removing the sole entry must return total_bytes to exactly 0 (no permanent upward drift).
    tier.removeAt(0);
    try testing.expectEqual(@as(usize, 0), tier.entryCount());
    try testing.expectEqual(@as(u64, 0), tier.total_bytes);
}

test "R2D-04: writeSpecSidecar failure after segment mutation or shrink preserves consistency" {
    const io = testing.io;
    const s = mlx.gpuStream();
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-r2d-spec-seg", 0, 128);
    defer tier.deinit();
    tier.seg_span = 8;

    var cache = try KVCache.init(testing.allocator, 1);
    defer cache.deinit();
    try fillCache(&cache, s, 1, 768, 8, 0.0, .float32);
    var tokens: [768]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 77);

    // Commit 512 tokens with a 12-row MTP cache (span=8 -> p00000.safetensors + 4-row spec.safetensors).
    var mcache1 = try KVCache.init(testing.allocator, 1);
    defer mcache1.deinit();
    try fillCache(&mcache1, s, 1, 12, 8, 1.0, .float32);
    const mtp1: SpecCommit = .{ .entries = mcache1.entries, .step = 12, .config = mcache1.config, .base_pos = 500 };
    _ = try tier.appendCommitWithSpec(cache.entries, 512, cache.config, tokens[0..512], false, null, mtp1, s);
    const id = tier.entries.items[0].id;
    try testing.expectEqual(@as(usize, 1), tier.entries.items[0].spec_segs.len);
    const p0_path = try std.fmt.allocPrint(testing.allocator, "{s}/e{d}/p00000.safetensors", .{ tier.root, id });
    defer testing.allocator.free(p0_path);
    try testing.expect(tier.fs.stat(p0_path) != null);

    // Case A: extend with shorter MTP (step = 4 -> n = 0 < prev.own.len = 1), fail saving spec.safetensors.
    // p00000 must NOT be deleted before spec.safetensors lands, so keepOldSpec remains loadable!
    var mcache_short = try KVCache.init(testing.allocator, 1);
    defer mcache_short.deinit();
    try fillCache(&mcache_short, s, 1, 4, 8, 2.0, .float32);
    const mtp_short: SpecCommit = .{ .entries = mcache_short.entries, .step = 4, .config = mcache_short.config, .base_pos = 636 };
    tier.fs.vfs.fail_write_substr = "spec.safetensors";
    _ = try tier.appendCommitWithSpec(cache.entries, 640, cache.config, tokens[0..640], false, null, mtp_short, s);
    tier.fs.vfs.fail_write_substr = null;
    try testing.expect(tier.fs.stat(p0_path) != null);
    try testing.expectEqual(@as(usize, 1), tier.entries.items[0].spec_segs.len);
    {
        var loaded = tier.loadSpecSnap(0, 1, mcache1.config) orelse return error.TestUnexpectedResult;
        defer loaded.snap.deinit();
        try testing.expectEqual(@as(usize, 500), loaded.base);
    }

    // Case B: fail while replacing existing p00000.safetensors in sync mode.
    // Because sync writes replace atomically (no pre-delete), p00000 must survive intact so keepOldSpec remains loadable.
    var mcache_mut = try KVCache.init(testing.allocator, 1);
    defer mcache_mut.deinit();
    try fillCache(&mcache_mut, s, 1, 12, 8, 99.0, .float32);
    const mtp_mut: SpecCommit = .{ .entries = mcache_mut.entries, .step = 12, .config = mcache_mut.config, .base_pos = 756 };
    tier.fs.vfs.fail_write_substr = "p00000.safetensors";
    _ = try tier.appendCommitWithSpec(cache.entries, 640, cache.config, tokens[0..640], false, null, mtp_mut, s);
    tier.fs.vfs.fail_write_substr = null;
    try testing.expect(tier.fs.stat(p0_path) != null);
    try testing.expectEqual(@as(usize, 1), tier.entries.items[0].spec_segs.len);
    {
        var loaded = tier.loadSpecSnap(0, 1, mcache1.config) orelse return error.TestUnexpectedResult;
        defer loaded.snap.deinit();
        try testing.expectEqual(@as(usize, 500), loaded.base);
    }

    // Case C: extend with mutated p0 (different values -> p0 overwritten), fail saving spec.safetensors.
    // Because p0 was overwritten, stale spec.safetensors must be invalidated instead of joining mismatched p0 + old spec.
    tier.fs.vfs.fail_write_substr = "spec.safetensors";
    _ = try tier.appendCommitWithSpec(cache.entries, 768, cache.config, tokens[0..768], false, null, mtp_mut, s);
    tier.fs.vfs.fail_write_substr = null;
    try testing.expect(tier.entries.items[0].spec_mtp == null);
    try testing.expectEqual(@as(usize, 0), tier.entries.items[0].spec_segs.len);
    try testing.expect(tier.loadSpecSnap(0, 1, mcache1.config) == null);
}

test "R2D-05: extending donor whose qsa.safetensors is hard-linked preserves total_bytes across heir eviction" {
    const io = testing.io;
    const s = mlx.gpuStream();
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-r2d-qsa-bill", 0, 512);
    defer tier.deinit();
    tier.ssd_first = true;
    tier.enableBackgroundWriter();
    tier.armTestSpace(1 << 40, 2 << 40);

    var cache = try KVCache.init(testing.allocator, 1);
    defer cache.deinit();
    try fillCache(&cache, s, 1, 1500, 8, 1.0, .float32);

    var tok_donor: [1500]u32 = undefined;
    for (&tok_donor, 0..) |*t, i| t.* = @intCast(200 + i);
    var tok_heir: [1000]u32 = undefined;
    @memcpy(tok_heir[0..600], tok_donor[0..600]);
    for (tok_heir[600..], 0..) |*t, i| t.* = @intCast(60_000 + i);

    // Build two checkpoints with QSA pooled banks of different sizes (rows 1000 vs 1500).
    const mkQsaCp = struct {
        fn make(alloc: std.mem.Allocator, pos: usize, n_blocks: c_int, stream: mlx.mlx_stream) !trunk.SSMCheckpoint {
            const layers = try alloc.alloc(trunk.SSMCacheEntrySnapshot, 1);
            var pooled = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_arange(&pooled, 0, @floatFromInt(n_blocks * 4), 1, .float32, stream));
            var pooled3 = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_reshape(&pooled3, pooled, &[_]c_int{ 1, n_blocks, 4 }, 3, stream));
            _ = mlx.mlx_array_free(pooled);
            var aux = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_arange(&aux, 0, 8, 1, .float32, stream));
            var aux3 = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_reshape(&aux3, aux, &[_]c_int{ 1, 2, 4 }, 3, stream));
            _ = mlx.mlx_array_free(aux);
            try mlx.check(mlx.mlx_array_eval(pooled3));
            try mlx.check(mlx.mlx_array_eval(aux3));
            layers[0] = .{
                .conv_state = mlx.mlx_array_new(),
                .ssm_state = mlx.mlx_array_new(),
                .initialized = true,
                .aux_state = aux3,
                .qsa_pooled = pooled3,
                .qsa_ratio = 4,
                .qsa_rows = @intCast(pos),
            };
            return .{ .pos = pos, .layers = layers };
        }
    }.make;

    var cp1 = try mkQsaCp(testing.allocator, 1000, 250, s);
    defer cp1.deinit(testing.allocator);
    _ = try tier.appendCommit(cache.entries, 1000, cache.config, tok_donor[0..1000], false, &.{cp1}, s);
    tier.drainWriter();
    try testing.expect(tier.entries.items[0].qsa_history_bytes > 0);

    // Heir shares 600 tokens with donor (1 whole chunk) and has no newer QSA -> hard-links donor's qsa.safetensors.
    _ = try tier.appendCommit(cache.entries, 1000, cache.config, &tok_heir, false, null, s);
    tier.drainWriter();
    try testing.expectEqual(@as(usize, 2), tier.entryCount());
    try testing.expect(tier.entries.items[1].inherited_qsa);

    // Donor extends to 1500 tokens with a larger QSA bank, replacing its qsa.safetensors while heir still links the old one.
    var cp2 = try mkQsaCp(testing.allocator, 1500, 375, s);
    defer cp2.deinit(testing.allocator);
    _ = try tier.appendCommit(cache.entries, 1500, cache.config, &tok_donor, false, &.{ cp1, cp2 }, s);
    tier.drainWriter();

    // Evict heir: total_bytes must equal donor's own bytes (must not under-count by old qsa_history_bytes).
    tier.removeAt(1);
    try testing.expectEqual(@as(usize, 1), tier.entryCount());
    try testing.expectEqual(tier.entries.items[0].bytes, tier.total_bytes);

    // Evict donor: total_bytes returns to 0.
    tier.removeAt(0);
    try testing.expectEqual(@as(u64, 0), tier.total_bytes);
}

test "kv_disk_persist: donor RAM-held checkpoint survives failed extending commit write" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var cache = try KVCache.init(testing.allocator, 2);
    defer cache.deinit();
    try fillCache(&cache, s, 2, 1200, 8, 0.0, .float32);

    var toks: [1200]u32 = undefined;
    for (&toks, 0..) |*tk, i| tk.* = @intCast(7000 + i);

    var srcs: [2][3]trunk.SSMCacheEntry = undefined;
    for (&srcs, 0..) |*sr, i| sr.* = buildHybridEntries(s, 3.0 + 10.0 * @as(f64, @floatFromInt(i)), 9.0 + 10.0 * @as(f64, @floatFromInt(i)));
    defer for (&srcs) |*sr| freeHybridEntries(sr);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-donor-held-survive", 0, 128);
    defer tier.deinit();
    tier.ssd_first = true;
    tier.hold_stride = 512;
    tier.enableBackgroundWriter();
    tier.armTestSpace(1 << 40, 2 << 40);
    tier.held_cap_for_test = 1 << 30;

    // Seed donor entry e1 with an off-grid RAM-held checkpoint at 700.
    var cp_donor = try trunk.captureSsmCheckpoint(testing.allocator, &srcs[0], 700, s);
    defer cp_donor.deinit(testing.allocator);
    _ = try tier.appendCommitWith(.{
        .kv_entries = cache.entries,
        .step = 700,
        .config = cache.config,
        .tokens = toks[0..700],
        .has_tools = false,
        .ssm_checkpoints = &.{cp_donor},
    }, s, .{});
    tier.drainWriter();
    const donor_id = tier.entries.items[0].id;
    try testing.expect(tier.heldIndex(donor_id, 700) != null);

    // Extending fork writes on-grid checkpoint 1024; hold the writer so s0001024.safetensors stays
    // pending throughout the commit and fails strictly on drainWriter().
    tier.writer.?.setPaused(true);
    defer if (tier.writer) |w| w.setPaused(false);
    tier.writer.?.injectFailure("s0001024.safetensors", .write);
    defer tier.writer.?.injectFailure(null, .write);
    var cp_grid = try trunk.captureSsmCheckpoint(testing.allocator, &srcs[1], 1024, s);
    defer cp_grid.deinit(testing.allocator);
    _ = try tier.appendCommitWith(.{
        .kv_entries = cache.entries,
        .step = 1100,
        .config = cache.config,
        .tokens = toks[0..1100],
        .has_tools = false,
        .ssm_checkpoints = &.{cp_grid},
    }, s, .{});
    tier.writer.?.setPaused(false);
    tier.drainWriter();

    try testing.expect(tier.heldIndex(donor_id, 700) != null);
    try testing.expect(tier.holdsPoint(donor_id, 700));
}
