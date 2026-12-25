//! SSD prefix cache index, manifest, poisoning, write-counter, and budget/GC tests.

const std = @import("std");
const testing = std.testing;
const test_note = @import("test_note.zig");
const mlx = @import("tensor.zig");
const kv_quant = @import("kv_quant.zig");
const trunk = @import("trunk.zig");
const prefix_arch = @import("arch/prefix.zig");
const write_stats = @import("disk_write_stats.zig");
const kv_disk_fs = @import("kv_disk_fs.zig");
const disk = @import("kv_disk_cache.zig");
const util = @import("kv_disk_helpers_test.zig");
const expectError = @import("test_expect.zig").expectError;

const KVCache = trunk.KVCache;
const SSMCacheEntry = trunk.SSMCacheEntry;
const DiskTier = disk.DiskTier;
const IndexEntry = disk.IndexEntry;
const SpecCommit = disk.SpecCommit;
const PersistOutcome = disk.PersistOutcome;
const MediaLimits = disk.MediaLimits;
const SSM_DISK_MAX_PER_ENTRY = disk.SSM_DISK_MAX_PER_ENTRY;
const SSM_DISK_MAX_PER_ENTRY_LEGACY = disk.SSM_DISK_MAX_PER_ENTRY_LEGACY;
const nonChunkBytes = disk.nonChunkBytes;
const layerArrays = disk.layerArrays;
const rowBytes = disk.rowBytes;
const sliceAxis = disk.sliceAxis;

const fillCache = util.fillCache;
const cacheValueAt = util.cacheValueAt;
const tmpRoot = util.tmpRoot;
const makeArange = util.makeArange;
const buildHybridEntries = util.buildHybridEntries;
const freeHybridEntries = util.freeHybridEntries;
const grow_divs = util.grow_divs;
const grow_row_bytes = util.grow_row_bytes;
const expectGrowPoint = util.expectGrowPoint;
const commitGrowPoints = util.commitGrowPoints;
const chunkShareTokens = util.chunkShareTokens;
const wroteKind = util.wroteKind;
const sumBytes = util.sumBytes;
const appendedOf = util.appendedOf;

test "DiskTier: an ssm/spec-only append bills the SPEC sidecar's byte delta" {
    // `appendSsmOnly` overwrote `e.spec_bytes` before taking its delta, so every commit landing
    // a spec sidecar onto a complete entry left `total_bytes` short by the sidecar (every arch).
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-specbill", 0, 128);

    var cache = try KVCache.init(testing.allocator, 2);
    defer cache.deinit();
    try fillCache(&cache, s, 2, 600, 8, 0.0, .float32);
    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);

    // Turn 1: the entry lands complete, with no spec sidecar.
    _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, null, s);
    try testing.expectEqual(@as(usize, 1), tier.entries.items.len);
    try testing.expectEqual(@as(u64, 0), tier.entries.items[0].spec_bytes);
    const bytes_before = tier.entries.items[0].bytes;
    const total_before = tier.total_bytes;

    // Turn 2: same tokens, same KV, now carrying an MTP history snap (`appendSsmOnly`).
    var mtp = try KVCache.init(testing.allocator, 1);
    defer mtp.deinit();
    try fillCache(&mtp, s, 1, 590, 8, 9.5, .float32);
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

    const e = &tier.entries.items[0];
    try testing.expect(e.spec_bytes > 0); // the sidecar really was written
    try testing.expectEqual(bytes_before + e.spec_bytes, e.bytes);
    try testing.expectEqual(total_before + e.spec_bytes, tier.total_bytes);
    var own_chunks: u64 = 0;
    for (e.chunk_bytes[@min(e.inherited_chunks, e.chunk_bytes.len)..]) |b| own_chunks += b;
    try testing.expectEqual(nonChunkBytes(e) + own_chunks, e.bytes);

    // A rescan of the same root reaches the same total.
    const total_bytes = tier.total_bytes;
    tier.deinit();
    var rescanned = try DiskTier.init(testing.allocator, io, base, "fp-specbill", 0, 128);
    defer rescanned.deinit();
    try testing.expectEqual(@as(usize, 1), rescanned.entryCount());
    try testing.expectEqual(total_bytes, rescanned.total_bytes);
}

test "DiskTier: a media record stamps v10 and its key survives the round trip above i64" {
    // The version is a compatibility claim, so a record whose rows only its pixels explain must
    // claim a version an older reader refuses (it accepts 2..9): that reader drops the record
    // instead of handing a text prompt image rows.
    const t = std.testing;
    const io = std.testing.io;
    var toks = [_]u32{ 1, 2, 3 };
    var cbytes = [_]u64{4096};
    var spos = [_]u32{};
    var sbytes = [_]u64{};
    var e = IndexEntry{
        .id = 1,
        .tokens = &toks,
        .kv_len = 600,
        .has_tools = false,
        .quant = kv_quant.KVQuantConfig.dense,
        .bytes = 4096,
        .chunk_bytes = &cbytes,
        .ssm_positions = &spos,
        .ssm_bytes = &sbytes,
        .last_used = 1,
    };
    try t.expectEqual(@as(u8, 4), DiskTier.metaVersionFor(e));
    // A Wyhash chain key runs past i64, which is all a JSON number can hold.
    e.vision_key = 0xF123_4567_89AB_CDEF;
    e.media_start = 128;
    try t.expectEqual(@as(u8, 10), DiskTier.metaVersionFor(e));

    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const root = buf[0..try tmp.dir.realPath(io, &buf)];
    var tier = try DiskTier.init(t.allocator, io, root, "fp-meta-v10", 0, 1024);
    defer tier.deinit();
    var out = std.ArrayList(u8).empty;
    defer out.deinit(t.allocator);
    try tier.renderMeta(&out, e);
    try t.expect(std.mem.indexOf(u8, out.items, "\"v\":10") != null);
    try t.expect(std.mem.indexOf(u8, out.items, "\"media\":{\"key\":\"f123456789abcdef\",\"start\":128}") != null);

    // ...and parses back as the same pair, where a JSON number would have dropped the record.
    var parsed = try std.json.parseFromSlice(std.json.Value, t.allocator, out.items, .{});
    defer parsed.deinit();
    const mv = parsed.value.object.get("media").?;
    try t.expectEqual(e.vision_key, try std.fmt.parseInt(u64, mv.object.get("key").?.string, 16));
    try t.expectEqual(@as(i64, 128), mv.object.get("start").?.integer);
}

test "DiskTier: a media record is never matched on token equality alone" {
    // Placeholder ids are ordinary vocabulary entries, so a text prompt CAN match a media
    // record's tokens past its first image row. The rows there are the record's pixels.
    const t = std.testing;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const root = buf[0..try tmp.dir.realPath(io, &buf)];
    var tier = try DiskTier.init(t.allocator, io, root, "fp-media-gate", 0, 1024);
    defer tier.deinit();
    var toks = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8 };
    var cbytes = [_]u64{4096};
    var spos = [_]u32{};
    var sbytes = [_]u64{};
    try tier.entries.append(t.allocator, .{
        .id = 1,
        .tokens = try t.allocator.dupe(u32, &toks),
        .kv_len = 8,
        .has_tools = false,
        .quant = kv_quant.KVQuantConfig.dense,
        .bytes = 4096,
        .chunk_bytes = try t.allocator.dupe(u64, &cbytes),
        .ssm_positions = try t.allocator.dupe(u32, &spos),
        .ssm_bytes = try t.allocator.dupe(u64, &sbytes),
        .vision_key = 0xABCD,
        .media_start = 3,
        .last_used = 1,
    });

    // Unconstrained (a caller with no rule) still sees the whole prefix: the rule is the gate,
    // and `prefix_cache.MediaRule` never hands the tier an empty one.
    try t.expectEqual(@as(u32, 8), tier.bestMatch(&toks, false, kv_quant.KVQuantConfig.dense, .{}).?.usable);

    // A rule that bounds this record at its first image row holds the match there...
    const Bound = struct {
        fn limitFor(_: *const anyopaque, _: u64, has_start: bool, start: u32, out: *u32) callconv(.c) bool {
            out.* = if (has_start) start else MediaLimits.UNBOUNDED;
            return true;
        }
    };
    const rule: MediaLimits = .{ .rule = .{ .ctx = &tier, .limitFor = Bound.limitFor } };
    try t.expectEqual(@as(u32, 3), tier.bestMatch(&toks, false, kv_quant.KVQuantConfig.dense, rule).?.usable);

    // ...and one that allows nothing drops the candidate entirely, rather than matching at 0.
    const Never = struct {
        fn limitFor(_: *const anyopaque, _: u64, _: bool, _: u32, _: *u32) callconv(.c) bool {
            return false;
        }
    };
    try t.expect(tier.bestMatch(&toks, false, kv_quant.KVQuantConfig.dense, .{ .rule = .{ .ctx = &tier, .limitFor = Never.limitFor } }) == null);
}

test "DiskTier: the per-entry checkpoint cap is gated; a legacy tier keeps 8" {
    const t = std.testing;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var legacy = try DiskTier.init(testing.allocator, io, base, "fp-cap-legacy", 0, 128);
    defer legacy.deinit();
    try t.expectEqual(@as(usize, 8), SSM_DISK_MAX_PER_ENTRY_LEGACY);
    try t.expectEqual(SSM_DISK_MAX_PER_ENTRY_LEGACY, legacy.ssm_max_per_entry);

    var positions: [40]u32 = undefined;
    for (&positions, 0..) |*p, i| p.* = @intCast((i + 1) * 4096);
    const L: u32 = 40 * 4096;

    const old_kept = try legacy.ssmTargetPositions(null, &positions, &[_]trunk.SSMCheckpoint{}, L, null);
    defer testing.allocator.free(old_kept);
    try t.expectEqual(SSM_DISK_MAX_PER_ENTRY_LEGACY, old_kept.len);

    var gated = try DiskTier.init(testing.allocator, io, base, "fp-cap-gated", 0, 128);
    defer gated.deinit();
    gated.cp_thin = .min_span_recency;
    gated.ssm_max_per_entry = SSM_DISK_MAX_PER_ENTRY;
    const new_kept = try gated.ssmTargetPositions(null, &positions, &[_]trunk.SSMCheckpoint{}, L, null);
    defer testing.allocator.free(new_kept);
    try t.expectEqualSlices(u32, &positions, new_kept);
}

test "DiskTier: a failed background write INVALIDATES the entry it belonged to (no completion claim, restore misses)" {
    // The writer drops a failed blob, and `writeMeta` appends the index before a byte reaches
    // disk, so the RAM copy was evicted against a hole. The failed path names the entry.
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-poison", 0, 128);
    defer tier.deinit();
    tier.ssd_first = true;
    tier.armTestSpace(1024 * 1024 * 1024 * 1024, 2048 * 1024 * 1024 * 1024);
    tier.enableBackgroundWriter();
    try testing.expect(tier.writer != null);

    var cache = try KVCache.init(testing.allocator, 2);
    defer cache.deinit();
    try fillCache(&cache, s, 2, 600, 8, 0.0, .float32);
    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);

    // Hold the writer so the failure lands strictly after the commit.
    tier.writer.?.setPaused(true);
    defer tier.writer.?.setPaused(false);
    tier.writer.?.injectFailure("c000003", .write);
    _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, null, s);
    const dead_id = tier.entries.items[0].id;
    tier.writer.?.setPaused(false);
    tier.drainWriter();
    try testing.expect(tier.writeErrors() > 0);
    // meta.json rode the same FIFO and did land: the index still describes five whole chunks.
    try testing.expectEqual(@as(usize, 5), tier.entries.items[0].chunk_bytes.len);

    try testing.expectEqual(@as(usize, 1), tier.harvestWriteFailures());
    try testing.expect(tier.entries.items[0].poisoned);
    // The death mark is `poisoned` alone; the recorded sizes stay the bill removal credits.
    for (tier.entries.items[0].chunk_bytes) |b| try testing.expect(b > 0);
    try testing.expect(!tier.holdsFullPrefix(cache.entries, cache.step, &tokens, false, cache.config));
    try testing.expect(tier.fullPrefixEntryId(cache.entries, cache.step, &tokens, false, cache.config) == null);
    try testing.expect(tier.bestMatch(&tokens, false, cache.config, .{}) == null);
    try testing.expect(!tier.entryWholeOnDisk(dead_id));
    // Attribution happens once.
    try testing.expectEqual(@as(usize, 0), tier.harvestWriteFailures());

    // The next commit reclaims the dead directory and rebuilds from scratch.
    tier.writer.?.injectFailure(null, .write);
    const out = try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, null, s);
    try testing.expectEqual(PersistOutcome.persisted, out);
    tier.drainWriter();
    try testing.expectEqual(@as(usize, 1), tier.entryCount());
    const live = &tier.entries.items[0];
    try testing.expect(live.id != dead_id);
    try testing.expect(!live.poisoned);
    try testing.expect(tier.entryWholeOnDisk(live.id));
    try testing.expect(tier.holdsFullPrefix(cache.entries, cache.step, &tokens, false, cache.config));

    var back = try KVCache.init(testing.allocator, 2);
    defer back.deinit();
    try testing.expectEqual(@as(u32, 600), try tier.restoreInto(&back, 0, s));
}

test "DiskTier: a poisoned entry is invisible to the hybrid lookup too" {
    // Poisoning is the tier's "this entry is dead" mark; the hybrid arm is the lookup an SSM-checkpoint arch
    // actually takes, so a gap there makes the mark meaningless.
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-poison-hyb", 0, 128);
    defer tier.deinit();

    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    try fillCache(&cache, s, 3, 600, 8, 0.0, .float32);
    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);
    var src = buildHybridEntries(s, 100.0, 500.0);
    defer freeHybridEntries(&src);
    var cps: [1]trunk.SSMCheckpoint = .{try trunk.captureSsmCheckpoint(testing.allocator, &src, 512, s)};
    defer for (&cps) |*cp| cp.deinit(testing.allocator);
    _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, &cps, s);

    try testing.expect(tier.bestHybridMatch(&tokens, false, cache.config, 600, .{}) != null);
    tier.entries.items[0].poisoned = true;
    try testing.expect(tier.bestMatch(&tokens, false, cache.config, .{}) == null);
    try testing.expect(tier.bestHybridMatch(&tokens, false, cache.config, 600, .{}) == null);
}

test "DiskTier: a manifest scalar that does not fit its field drops the record, never casts" {
    // meta.json is on disk and hand-editable; an unchecked @intCast of a corrupt scalar is
    // ReleaseFast UB.
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-badmeta", 0, 128);
    defer tier.deinit();

    const qcfg = kv_quant.KVQuantConfig.affine(4);
    var cache = try KVCache.initWithConfig(testing.allocator, 2, qcfg);
    defer cache.deinit();
    try fillCache(&cache, s, 2, 520, 64, 0.0, .bfloat16);
    var mtp = try KVCache.init(testing.allocator, 1);
    defer mtp.deinit();
    try fillCache(&mtp, s, 1, 520, 8, 9.5, .float32);
    var tokens: [520]u32 = undefined;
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
    const id = tier.entries.items[0].id;
    const meta_path = try std.fmt.allocPrint(testing.allocator, "{s}/fp-badmeta/e{d}/meta.json", .{ base, id });
    defer testing.allocator.free(meta_path);
    const orig = kv_disk_fs.testRead(io, meta_path, 64 * 1024).?;
    defer testing.allocator.free(orig);
    if (tier.loadEntry(id)) |l| {
        var e = l.e;
        defer tier.freeIndexEntryOwned(&e);
        try testing.expect(e.spec_mtp != null);
    } else return error.TestUnexpectedResult;

    const cases = [_]struct { find: []const u8, replace: []const u8, entry_survives: bool }{
        .{ .find = "\"bits\":4", .replace = "\"bits\":4000", .entry_survives = false },
        .{ .find = "\"group_size\":64", .replace = "\"group_size\":68719476736", .entry_survives = false },
        .{ .find = "\"layers\":1", .replace = "\"layers\":68719476736", .entry_survives = true },
    };
    for (cases) |c| {
        const patched = try std.mem.replaceOwned(u8, testing.allocator, orig, c.find, c.replace);
        defer testing.allocator.free(patched);
        try testing.expect(!std.mem.eql(u8, patched, orig));
        try kv_disk_fs.testWrite(io, meta_path, patched);
        if (tier.loadEntry(id)) |l| {
            var e = l.e;
            defer tier.freeIndexEntryOwned(&e);
            try testing.expect(c.entry_survives);
            // The spec half is the only part an out-of-range spec scalar costs.
            try testing.expect(e.spec_mtp == null);
        } else {
            try testing.expect(!c.entry_survives);
        }
    }
}

test "DiskTier: a manifest whose media block names no boundary is refused without leaking what the scan read" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);
    var tier = try DiskTier.init(testing.allocator, io, base, "fp-badmedia", 0, 1024);
    defer tier.deinit();

    const dir = try std.fmt.allocPrint(testing.allocator, "{s}/e1", .{tier.root});
    defer testing.allocator.free(dir);
    try kv_disk_fs.testMkdir(io, dir);
    const tokens = try testing.allocator.alloc(u8, 600 * 4);
    defer testing.allocator.free(tokens);
    @memset(tokens, 1);
    const files = [_]struct { name: []const u8, data: []const u8 }{
        .{ .name = "tokens.bin", .data = tokens },
        .{ .name = "c000000.safetensors", .data = "0123456789abcdef" },
        .{ .name = "s0000512.safetensors", .data = "01234567" },
    };
    for (files) |f| {
        const path = try std.fmt.allocPrint(testing.allocator, "{s}/{s}", .{ dir, f.name });
        defer testing.allocator.free(path);
        try kv_disk_fs.testWrite(io, path, f.data);
    }
    const meta = try std.fmt.allocPrint(
        testing.allocator,
        "{{\"v\":10,\"kv_len\":600,\"tokens\":600,\"has_tools\":false,\"scheme\":\"off\",\"bits\":0,\"group_size\":0," ++
            "\"chunk_tokens\":{d},\"inherited_chunks\":0,\"bytes\":1,\"chunk_bytes\":[16]," ++
            "\"ssm\":[{{\"pos\":512,\"bytes\":8}}],\"media\":{{\"key\":\"f00d\"}}}}",
        .{tier.chunk_tokens},
    );
    defer testing.allocator.free(meta);
    const meta_path = try std.fmt.allocPrint(testing.allocator, "{s}/meta.json", .{dir});
    defer testing.allocator.free(meta_path);
    try kv_disk_fs.testWrite(io, meta_path, meta);

    // The same record with a boundary loads, so the files above are valid and only the media block refuses it.
    const whole = try std.mem.replaceOwned(u8, testing.allocator, meta, "\"key\":\"f00d\"", "\"key\":\"f00d\",\"start\":3");
    defer testing.allocator.free(whole);
    try kv_disk_fs.testWrite(io, meta_path, whole);
    if (tier.loadEntry(1)) |l| {
        var e = l.e;
        defer tier.freeIndexEntryOwned(&e);
        try testing.expectEqual(@as(?u32, 3), e.media_start);
    } else return error.TestUnexpectedResult;

    try kv_disk_fs.testWrite(io, meta_path, meta);
    try testing.expect(tier.loadEntry(1) == null);
}

test "DiskTier: entryWholeOnDisk stats what the index NAMES (a truncated chunk fails it with a clean writer)" {
    // A byte can go missing with no write error at all; one stat per chunk catches it.
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-stat", 0, 128);
    defer tier.deinit();
    var cache = try KVCache.init(testing.allocator, 1);
    defer cache.deinit();
    try fillCache(&cache, s, 1, 600, 8, 0.0, .float32);
    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);
    _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, null, s);
    const id = tier.entries.items[0].id;
    try testing.expect(tier.entryWholeOnDisk(id));

    // Truncate one chunk behind the tier's back.
    try kv_disk_fs.testWriteAt(io, base, "fp-stat/e1/c000002.safetensors", "short");
    try testing.expect(!tier.entryWholeOnDisk(id));
    kv_disk_fs.testDeleteAt(io, base, "fp-stat/e1/c000002.safetensors");
    try testing.expect(!tier.entryWholeOnDisk(id));
    try testing.expect(!tier.entryWholeOnDisk(id + 999));
}

test "DiskTier write counters: a cold persist counts its kinds, an exact reuse adds nothing, an extension counts the tail and the new chunks" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var cache = try KVCache.init(testing.allocator, 2);
    defer cache.deinit();
    try fillCache(&cache, s, 2, 600, 8, 0.0, .float32);
    var mtp = try KVCache.init(testing.allocator, 2);
    defer mtp.deinit();
    try fillCache(&mtp, s, 2, 600, 8, 3.5, .float32);
    var tokens: [800]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);
    const mtp_spec: SpecCommit = .{ .entries = mtp.entries, .step = mtp.step, .config = mtp.config, .base_pos = 0 };

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-wcount", 0, 128);
    defer tier.deinit();
    tier.enableBackgroundWriter();
    const phys0 = appendedOf(&tier);
    const start = tier.stats.snapshot().totalStored();
    try testing.expectEqual(PersistOutcome.persisted, try tier.appendCommitWithSpec(cache.entries, cache.step, cache.config, tokens[0..600], false, null, mtp_spec, s));
    tier.drainWriter();

    const meta_path = try std.fmt.allocPrint(testing.allocator, "{s}/e{d}/meta.json", .{ tier.root, tier.entries.items[0].id });
    defer testing.allocator.free(meta_path);
    const meta_json = kv_disk_fs.testSize(io, meta_path) orelse return error.TestUnexpectedResult;
    const cold = tier.stats.snapshot();
    const e = &tier.entries.items[0];
    try testing.expect(e.spec_bytes > 0);
    try testing.expectEqual(sumBytes(e.chunk_bytes), cold.written[@backingInt(write_stats.Kind.kv)]);
    try testing.expectEqual(e.spec_bytes, cold.written[@backingInt(write_stats.Kind.spec)]);
    try testing.expectEqual(@as(u64, 600 * 4) + meta_json, cold.written[@backingInt(write_stats.Kind.meta)]);
    // What the layer stored is what it appended, every byte attributed: the guard on the store counters.
    try testing.expectEqual(appendedOf(&tier) - phys0, cold.totalStored() - start);
    for ([_]write_stats.Kind{ .ssm, .qsa, .ring }) |k| try testing.expectEqual(@as(u64, 0), wroteKind(&tier, k));
    try testing.expectEqual(@as(u64, 0), cold.failed);

    // The same commit again persists nothing.
    try testing.expectEqual(PersistOutcome.persisted, try tier.appendCommitWithSpec(cache.entries, cache.step, cache.config, tokens[0..600], false, null, mtp_spec, s));
    tier.drainWriter();
    try testing.expectEqual(cold, tier.stats.snapshot());

    // 600 -> 800 tokens: chunks 0-3 are whole on disk; chunk 4 (the old partial tail) is written again with chunks 5 and 6.
    try fillCache(&cache, s, 2, 200, 8, 600.0, .float32);
    try testing.expectEqual(PersistOutcome.persisted, try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, null, s));
    tier.drainWriter();
    const ext = tier.stats.snapshot();
    const grown = &tier.entries.items[0];
    try testing.expectEqual(@as(usize, 7), grown.chunk_bytes.len);
    try testing.expectEqual(sumBytes(grown.chunk_bytes[4..]), ext.written[@backingInt(write_stats.Kind.kv)] - cold.written[@backingInt(write_stats.Kind.kv)]);
    try testing.expectEqual(appendedOf(&tier) - phys0, ext.totalStored() - start);
    try testing.expectEqual(cold.written[@backingInt(write_stats.Kind.spec)], ext.written[@backingInt(write_stats.Kind.spec)]);
    try testing.expectEqual(@as(u64, 0), ext.failed);
}

test "DiskTier write counters: a spec sidecar replaced by an extension counts its full bytes again" {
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
    var tokens: [800]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-wspec", 0, 128);
    defer tier.deinit();
    const first: SpecCommit = .{ .entries = mtp.entries, .step = mtp.step, .config = mtp.config, .base_pos = 0 };
    _ = try tier.appendCommitWithSpec(cache.entries, cache.step, cache.config, tokens[0..600], false, null,  first, s);
    const spec_one = tier.entries.items[0].spec_bytes;
    try testing.expect(spec_one > 0);
    try testing.expectEqual(spec_one, wroteKind(&tier, .spec));

    try fillCache(&cache, s, 2, 200, 8, 600.0, .float32);
    try fillCache(&mtp, s, 1, 200, 8, 9.5 + 590 * 8, .float32);
    const second: SpecCommit = .{ .entries = mtp.entries, .step = mtp.step, .config = mtp.config, .base_pos = 0 };
    _ = try tier.appendCommitWithSpec(cache.entries, cache.step, cache.config, &tokens, false, null,  second, s);
    const spec_two = tier.entries.items[0].spec_bytes;
    try testing.expect(spec_two > spec_one);
    try testing.expectEqual(spec_one + spec_two, wroteKind(&tier, .spec));
}

/// Block bytes the content-addressed layer has stored for `kind`.
fn storedData(tier: *DiskTier, kind: write_stats.Kind) u64 {
    return tier.fs.vfs.stats(kind).data_bytes;
}

/// Bytes a row adds across every array of `cache`'s initialized layers.
fn cacheRowBytes(cache: *const KVCache) u64 {
    var n: u64 = 0;
    for (cache.entries) |*e| {
        if (!e.initialized) continue;
        for (layerArrays(e)) |a| n += rowBytes(a);
    }
    return n;
}

fn specOf(cache: *const KVCache, base: usize) SpecCommit {
    return .{ .entries = cache.entries, .step = cache.step, .config = cache.config, .base_pos = base };
}

test "DiskTier row groups: a spec sidecar rewritten with more rows stores only the groups from the old partial one" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    for ([_]bool{ false, true }) |writer| {
        var tmp = std.testing.tmpDir(.{ .iterate = true });
        defer tmp.cleanup();
        var buf: [512]u8 = undefined;
        const base = try tmpRoot(&tmp, io, &buf);
        var tier = try DiskTier.init(testing.allocator, io, base, "fp-spec-groups", 0, 128);
        defer tier.deinit();
        if (writer) tier.enableBackgroundWriter();

        var cache = try KVCache.init(testing.allocator, 2);
        defer cache.deinit();
        try fillCache(&cache, s, 2, 600, 8, 0.0, .float32);
        var mtp = try KVCache.init(testing.allocator, 1);
        defer mtp.deinit();
        try fillCache(&mtp, s, 1, 590, 8, 9.5, .float32);
        var tokens: [800]u32 = undefined;
        for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);
        _ = try tier.appendCommitWithSpec(cache.entries, cache.step, cache.config, tokens[0..600], false, null, specOf(&mtp, 0), s);
        tier.drainWriter();
        const before = storedData(&tier, .spec);

        try fillCache(&cache, s, 2, 200, 8, 600.0 * 8, .float32);
        try fillCache(&mtp, s, 1, 200, 8, 9.5 + 590 * 8, .float32);
        _ = try tier.appendCommitWithSpec(cache.entries, cache.step, cache.config, &tokens, false, null, specOf(&mtp, 0), s);
        tier.drainWriter();
        const e = &tier.entries.items[0];
        try testing.expectEqual(@as(u32, 790), e.spec_mtp.?.step);
        // MTP positions [0, 512) were whole groups of the old sidecar.
        const kept = 512 * cacheRowBytes(&mtp);
        try testing.expectEqual(e.spec_bytes - kept, storedData(&tier, .spec) - before);
        try testing.expectEqual(@as(u64, 0), tier.writeErrors());
    }
}

/// `growCheckpoint`'s growing arrays add `grow_row_bytes` per 4 tokens over two layers: 24 bytes a row in each.
const grow_layer_row_bytes: u64 = (4 + 2) * 4;

test "DiskTier row groups: a point's growing rows and the segment cut from them store only the groups no earlier file held whole" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    for ([_]bool{ false, true }) |writer| {
        var tmp = std.testing.tmpDir(.{ .iterate = true });
        defer tmp.cleanup();
        var buf: [512]u8 = undefined;
        const base = try tmpRoot(&tmp, io, &buf);
        var tier = try DiskTier.init(testing.allocator, io, base, "fp-grow-groups", 0, 128);
        defer tier.deinit();
        tier.cp_thin = .min_span_recency;
        tier.ssm_max_per_entry = 160;
        try tier.setGrownSpec(1024, &grow_divs, grow_row_bytes);
        if (writer) tier.enableBackgroundWriter();
        var tokens: [1300]u32 = undefined;
        for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);
        var short = try KVCache.init(testing.allocator, 3);
        defer short.deinit();
        try fillCache(&short, s, 3, 600, 8, 0.0, .float32);

        try commitGrowPoints(&tier, &short, tokens[0..600], &.{300}, s);
        tier.drainWriter();
        var before = storedData(&tier, .ssm);
        try commitGrowPoints(&tier, &short, tokens[0..600], &.{ 300, 577 }, s);
        tier.drainWriter();
        var e = &tier.entries.items[0];
        try testing.expectEqualSlices(u32, &.{ 300, 577 }, e.ssm_positions);
        // Point 300 held rows [0, 128) of layer 1 (a row per 2 tokens) and [0, 64) of layer 2 (per 4) whole.
        try testing.expectEqual(e.ssm_bytes[1] - (128 + 64) * grow_layer_row_bytes, storedData(&tier, .ssm) - before);

        var long = try KVCache.init(testing.allocator, 3);
        defer long.deinit();
        try fillCache(&long, s, 3, 1300, 8, 0.0, .float32);
        before = storedData(&tier, .ssm);
        try commitGrowPoints(&tier, &long, &tokens, &.{1200}, s);
        tier.drainWriter();
        e = &tier.entries.items[0];
        try testing.expectEqual(@as(usize, 1), e.grown.len);
        try testing.expectEqualSlices(u32, &.{ 300, 577, 1200 }, e.ssm_positions);
        // Segment 1 holds tokens [0, 1024); point 577 held its first 256 rows of layer 1 and 128 of layer 2 whole.
        try testing.expectEqual(e.grown[0] + e.ssm_bytes[2] - (256 + 128) * grow_layer_row_bytes, storedData(&tier, .ssm) - before);
        for (e.ssm_positions) |p| try expectGrowPoint(&tier, e.id, p, s);
        try testing.expectEqual(@as(u64, 0), tier.writeErrors());
    }
}

test "DiskTier row groups: a ring file over rows an earlier one held stores only the groups that one did not hold whole" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);
    var tier = try DiskTier.init(testing.allocator, io, base, "fp-ring-groups", 0, 128);
    defer tier.deinit();
    var cache = try KVCache.init(testing.allocator, 2);
    defer cache.deinit();
    try fillCache(&cache, s, 2, 1500, 8, 0.0, .float32);
    for (cache.entries) |*en| en.ringed = true;
    const dir = try std.fmt.allocPrint(testing.allocator, "{s}/e1", .{tier.root});
    defer testing.allocator.free(dir);
    try tier.fs.mkdirp(dir);

    _ = try tier.writeRingFile(dir, .{ .pos = 1000, .rows = 800, .entries = cache.entries }, cache.config, s);
    const before = storedData(&tier, .ring);
    const size = try tier.writeRingFile(dir, .{ .pos = 1300, .rows = 800, .entries = cache.entries }, cache.config, s);
    // Rows [200, 1000), then [500, 1300): only positions [512, 768) are a whole group of both, and the two files'
    // headers are one (equal shapes).
    try testing.expectEqual((800 - 256) * cacheRowBytes(&cache), storedData(&tier, .ring) - before);
    try testing.expect(size > 800 * cacheRowBytes(&cache));

    var ring = try tier.loadRingFile(1, 1300, 2, cache.config, 128);
    defer ring.deinit();
    for (ring.entries, cache.entries) |*got, *want| {
        var rows = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(rows);
        try sliceAxis(&rows, want.keys.array, 2, 500, 1300, s);
        var eq = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(eq);
        try mlx.check(mlx.mlx_array_equal(&eq, rows, got.keys.array, false, s));
        var same = false;
        try mlx.check(mlx.mlx_array_item_bool(&same, eq));
        try testing.expect(same);
    }
}

test "DiskTier write counters: a failed background write lands in failed, never in written" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-wfail", 0, 128);
    defer tier.deinit();
    tier.enableBackgroundWriter();
    var cache = try KVCache.init(testing.allocator, 2);
    defer cache.deinit();
    try fillCache(&cache, s, 2, 600, 8, 0.0, .float32);
    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);

    tier.writer.?.setPaused(true);
    defer tier.writer.?.setPaused(false);
    tier.writer.?.injectFailure("c000003", .write);
    _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, null, s);
    const cb = tier.entries.items[0].chunk_bytes;
    tier.writer.?.setPaused(false);
    tier.drainWriter();
    try testing.expectEqual(cb[3], tier.stats.snapshot().failed);
    try testing.expectEqual(sumBytes(cb) - cb[3], wroteKind(&tier, .kv));
}

test "DiskTier write counters: the synchronous manifest write counts meta on success and failed on error" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-wmeta", 0, 128);
    defer tier.deinit();
    try testing.expect(tier.writer == null);
    var toks = [_]u32{ 1, 2, 3 };
    var cb = [_]u64{64};
    var no_pos = [_]u32{};
    var no_sz = [_]u64{};
    const e = IndexEntry{
        .id = 5,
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
    try expectError(error.FileNotFound, tier.writeMeta(e));
    const missing_dir = tier.stats.snapshot();
    try testing.expect(missing_dir.failed > 0);
    try testing.expectEqual(@as(u64, 0), missing_dir.totalWritten());

    try kv_disk_fs.testMkdirAt(io, base, "fp-wmeta/e5");
    try tier.writeMeta(e);
    const path = try std.fmt.allocPrint(testing.allocator, "{s}/e5/meta.json", .{tier.root});
    defer testing.allocator.free(path);
    const landed = tier.stats.snapshot();
    try testing.expectEqual(kv_disk_fs.testSize(io, path).?, landed.written[@backingInt(write_stats.Kind.meta)]);
    try testing.expectEqual(missing_dir.failed, landed.failed);
}

fn mediaCommit(tier: *DiskTier, cache: *const KVCache, tokens: []const u32, key: u64, start: ?u32, s: mlx.mlx_stream) !PersistOutcome {
    return tier.appendCommitWith(.{
        .kv_entries = cache.entries,
        .step = tokens.len,
        .config = cache.config,
        .tokens = tokens,
        .has_tools = false,
        .vision_key = key,
        .media_start = start,
    }, s, .{});
}

fn keyedKvLen(tier: *const DiskTier, key: u64) ?u32 {
    for (tier.entries.items) |*e| {
        if (e.vision_key == key) return e.kv_len;
    }
    return null;
}

test "DiskTier: a commit under other pixels gets its own record, never superseded by or extending another image's" {
    // Two images of one size render the same placeholder ids, so the token record cannot tell their rows apart.
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);
    var tier = try DiskTier.init(testing.allocator, io, base, "fp-media-target", 0, 128);
    defer tier.deinit();
    var cache = try KVCache.init(testing.allocator, 2);
    defer cache.deinit();
    try fillCache(&cache, s, 2, 1200, 8, 0.0, .float32);
    var tokens: [1200]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);
    const ka: u64 = 0xA1A1_A1A1_A1A1_A1A1;
    const kb: u64 = 0xB2B2_B2B2_B2B2_B2B2;
    const kc: u64 = 0xC3C3_C3C3_C3C3_C3C3;

    _ = try mediaCommit(&tier, &cache, tokens[0..600], ka, 100, s);
    // B's longer commit would extend A's record.
    _ = try mediaCommit(&tier, &cache, &tokens, kb, 100, s);
    try testing.expectEqual(@as(usize, 2), tier.entryCount());
    // A's own commit is still superseded by A's record.
    _ = try mediaCommit(&tier, &cache, tokens[0..600], ka, 100, s);
    try testing.expectEqual(@as(usize, 2), tier.entryCount());
    // C's commit is covered by B's tokens, not by its rows.
    _ = try mediaCommit(&tier, &cache, tokens[0..600], kc, 100, s);
    try testing.expectEqual(@as(usize, 3), tier.entryCount());
    try testing.expectEqual(@as(?u32, 600), keyedKvLen(&tier, ka));
    try testing.expectEqual(@as(?u32, 1200), keyedKvLen(&tier, kb));
    try testing.expectEqual(@as(?u32, 600), keyedKvLen(&tier, kc));
}

test "DiskTier: a text record extends into the image turn after it, and that image's record extends under its own key" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);
    var tier = try DiskTier.init(testing.allocator, io, base, "fp-media-extend", 0, 128);
    defer tier.deinit();
    var cache = try KVCache.init(testing.allocator, 2);
    defer cache.deinit();
    try fillCache(&cache, s, 2, 1800, 8, 0.0, .float32);
    var tokens: [1800]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);
    const ka: u64 = 0xA1A1_A1A1_A1A1_A1A1;

    _ = try mediaCommit(&tier, &cache, tokens[0..600], 0, null, s);
    const id = tier.entries.items[0].id;
    _ = try mediaCommit(&tier, &cache, tokens[0..1200], ka, 700, s);
    _ = try mediaCommit(&tier, &cache, &tokens, ka, 700, s);
    try testing.expectEqual(@as(usize, 1), tier.entryCount());
    try testing.expectEqual(id, tier.entries.items[0].id);
    try testing.expectEqual(@as(u32, 1800), tier.entries.items[0].kv_len);
    try testing.expectEqual(ka, tier.entries.items[0].vision_key);
}

test "DiskTier chunk share: a donor under other pixels lends only the chunks wholly below the first image row" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);
    var tier = try DiskTier.init(testing.allocator, io, base, "fp-media-share", 0, 128);
    defer tier.deinit();
    tier.ssd_first = true;
    tier.armTestSpace(1024 * 1024 * 1024 * 1024, 2048 * 1024 * 1024 * 1024);
    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    try fillCache(&cache, s, 3, 600, 8, 0.0, .float32);
    // The token records agree through 520 (4 whole chunks); the images start at 300.
    const toks = chunkShareTokens(520);
    _ = try mediaCommit(&tier, &cache, &toks.a, 0xA1A1_A1A1_A1A1_A1A1, 300, s);
    _ = try mediaCommit(&tier, &cache, &toks.b, 0xB2B2_B2B2_B2B2_B2B2, 300, s);
    try testing.expectEqual(@as(usize, 2), tier.entryCount());
    try testing.expectEqual(@as(u32, 2), tier.entries.items[1].inherited_chunks);
}

test "DiskTier: an extend still staged behind the writer leaves an entry the scan reads at the manifest's count" {
    // A kill before the staged manifest lands leaves the previous one, whose count is shorter than the record.
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);
    var cache = try KVCache.init(testing.allocator, 2);
    defer cache.deinit();
    try fillCache(&cache, s, 2, 1200, 8, 0.0, .float32);
    var tokens: [1200]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-torn-record", 0, 128);
    defer tier.deinit();
    tier.enableBackgroundWriter();
    _ = try tier.appendCommit(cache.entries, 600, cache.config, tokens[0..600], false, null, s);
    tier.drainWriter();
    tier.writer.?.setPaused(true);
    defer tier.writer.?.setPaused(false);
    _ = try tier.appendCommit(cache.entries, 1200, cache.config, &tokens, false, null, s);

    var loaded = tier.loadEntry(1) orelse return error.TestExpectedEntry;
    defer tier.freeIndexEntryOwned(&loaded.e);
    try testing.expectEqualSlices(u32, tokens[0..600], loaded.e.tokens);
}

test "DiskTier: a token record longer than the manifest's count restores at the count" {
    // A torn append: whole tokens past the count, then a partial one.
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);
    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);
    {
        var tier = try DiskTier.init(testing.allocator, io, base, "fp-longer", 0, 128);
        defer tier.deinit();
        var cache = try KVCache.init(testing.allocator, 1);
        defer cache.deinit();
        try fillCache(&cache, s, 1, 600, 8, 0.0, .float32);
        _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, null, s);
    }
    const record = (kv_disk_fs.testReadAt(io, base, "fp-longer/e1/tokens.bin", 1 << 20) orelse return error.TestUnexpectedResult);
    defer testing.allocator.free(record);
    const torn = try std.mem.concat(testing.allocator, u8, &.{ record, &[_]u8{ 9, 0, 0, 0, 10, 0, 0, 0, 11, 0 } });
    defer testing.allocator.free(torn);
    try kv_disk_fs.testWriteAt(io, base, "fp-longer/e1/tokens.bin", torn);

    var tier2 = try DiskTier.init(testing.allocator, io, base, "fp-longer", 0, 128);
    defer tier2.deinit();
    try testing.expectEqual(@as(usize, 1), tier2.entryCount());
    try testing.expectEqualSlices(u32, &tokens, tier2.entries.items[0].tokens);
    var out = try KVCache.init(testing.allocator, 1);
    defer out.deinit();
    try testing.expectEqual(@as(u32, 600), try tier2.restoreInto(&out, 0, s));
}

test "DiskTier: an extend shorter than a stale token tail leaves a record of exactly its tokens" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);
    var cache = try KVCache.init(testing.allocator, 1);
    defer cache.deinit();
    try fillCache(&cache, s, 1, 601, 8, 0.0, .float32);
    var tokens: [601]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);
    {
        var tier = try DiskTier.init(testing.allocator, io, base, "fp-stale", 0, 128);
        defer tier.deinit();
        _ = try tier.appendCommit(cache.entries, 600, cache.config, tokens[0..600], false, null, s);
    }
    const record = (kv_disk_fs.testReadAt(io, base, "fp-stale/e1/tokens.bin", 1 << 20) orelse return error.TestUnexpectedResult);
    defer testing.allocator.free(record);
    const torn = try std.mem.concat(testing.allocator, u8, &.{ record, &[_]u8{ 9, 0, 0, 0, 10, 0, 0, 0, 11, 0, 0, 0, 12, 0 } });
    defer testing.allocator.free(torn);
    try kv_disk_fs.testWriteAt(io, base, "fp-stale/e1/tokens.bin", torn);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-stale", 0, 128);
    defer tier.deinit();
    _ = try tier.appendCommit(cache.entries, 601, cache.config, &tokens, false, null, s);
    const path = try std.fmt.allocPrint(testing.allocator, "{s}/e1/tokens.bin", .{tier.root});
    defer testing.allocator.free(path);
    try testing.expectEqual(@as(u64, tokens.len * 4), kv_disk_fs.testSize(io, path).?);
}

test "DiskTier: a token record shorter than the manifest's count drops the entry" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);
    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);
    {
        var tier = try DiskTier.init(testing.allocator, io, base, "fp-shorter", 0, 128);
        defer tier.deinit();
        var cache = try KVCache.init(testing.allocator, 1);
        defer cache.deinit();
        try fillCache(&cache, s, 1, 600, 8, 0.0, .float32);
        _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, null, s);
    }
    const record = (kv_disk_fs.testReadAt(io, base, "fp-shorter/e1/tokens.bin", 1 << 20) orelse return error.TestUnexpectedResult);
    defer testing.allocator.free(record);
    try kv_disk_fs.testWriteAt(io, base, "fp-shorter/e1/tokens.bin", record[0 .. record.len - 2]);

    var tier2 = try DiskTier.init(testing.allocator, io, base, "fp-shorter", 0, 128);
    defer tier2.deinit();
    try testing.expectEqual(@as(usize, 0), tier2.entryCount());
}

test "DiskTier: an extend writes the new tail of the token record, not the whole record" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);
    var cache = try KVCache.init(testing.allocator, 2);
    defer cache.deinit();
    try fillCache(&cache, s, 2, 1200, 8, 0.0, .float32);
    var tokens: [1200]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-tail", 0, 128);
    defer tier.deinit();
    _ = try tier.appendCommit(cache.entries, 600, cache.config, tokens[0..600], false, null, s);
    const kind = @backingInt(write_stats.Kind.meta);
    const before = tier.stats.snapshot().written[kind];
    _ = try tier.appendCommit(cache.entries, 1200, cache.config, &tokens, false, null, s);
    const grown = tier.stats.snapshot().written[kind] - before;

    const manifest = try std.fmt.allocPrint(testing.allocator, "{s}/e1/meta.json", .{tier.root});
    defer testing.allocator.free(manifest);
    try testing.expectEqual(600 * 4 + kv_disk_fs.testSize(io, manifest).?, grown);

    const record = (kv_disk_fs.testReadAt(io, base, "fp-tail/e1/tokens.bin", 1 << 20) orelse return error.TestUnexpectedResult);
    defer testing.allocator.free(record);
    try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&tokens), record);
}

/// SHA-256 over an entry directory's files in name order, each as name, length and bytes. On the content-addressed
/// layer each file is its plain-file image, regenerated from its blocks.
fn entryDirDigest(io: std.Io, abs_dir: []const u8) ![64]u8 {
    const ents = try kv_disk_fs.testList(io, abs_dir);
    defer kv_disk_fs.Fs.freeEntries(testing.allocator, ents);
    var names = std.ArrayList([]u8).empty;
    defer names.deinit(testing.allocator);
    for (ents) |ent| {
        if (ent.is_dir) continue;
        try names.append(testing.allocator, ent.name);
    }
    std.mem.sortUnstable([]u8, names.items, {}, struct {
        fn lt(_: void, a: []u8, b: []u8) bool {
            return std.mem.lessThan(u8, a, b);
        }
    }.lt);
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    for (names.items) |name| {
        const path = try std.fmt.allocPrint(testing.allocator, "{s}/{s}", .{ abs_dir, name });
        defer testing.allocator.free(path);
        const bytes = kv_disk_fs.testRead(io, path, 64 << 20) orelse return error.TestUnexpectedResult;
        defer testing.allocator.free(bytes);
        h.update(name);
        h.update(std.mem.asBytes(&@as(u64, bytes.len)));
        h.update(bytes);
    }
    return std.fmt.bytesToHex(h.finalResult(), .lower);
}

fn pinDigest(base: []const u8, fp: []const u8, io: std.Io) ![64]u8 {
    const dir = try std.fmt.allocPrint(testing.allocator, "{s}/{s}/e1", .{ base, fp });
    defer testing.allocator.free(dir);
    return entryDirDigest(io, dir);
}

// The SSD file bytes are a contract with files already on users' disks: a record the engine wrote
// must read back unchanged, and a new one must be byte-identical for the same state. Armed as production arms it.
test "DiskTier: the bytes of a dense, a hybrid-with-QSA and a head-sidecar record are pinned" {
    try test_note.needArchs(&.{"qwen4"});
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);
    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);

    {
        var tier = try DiskTier.init(testing.allocator, io, base, "pin-dense", 0, 128);
        defer tier.deinit();
        tier.enableBackgroundWriter();
        var cache = try KVCache.init(testing.allocator, 3);
        defer cache.deinit();
        try fillCache(&cache, s, 3, 600, 8, 0.0, .float32);
        _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, null, s);
    }
    {
        var tier = try DiskTier.init(testing.allocator, io, base, "pin-hybrid", 0, 128);
        defer tier.deinit();
        tier.enableBackgroundWriter();
        var cache = try KVCache.init(testing.allocator, 3);
        defer cache.deinit();
        try fillCache(&cache, s, 3, 600, 8, 0.0, .float32);
        var src128 = buildHybridEntries(s, 100.0, 500.0);
        defer freeHybridEntries(&src128);
        var src256 = buildHybridEntries(s, 200.0, 600.0);
        defer freeHybridEntries(&src256);
        src256[2].aux_state = makeArange(s, &[_]c_int{ 1, 256, 4 }, 700.0);
        src256[2].qsa_pooled = makeArange(s, &[_]c_int{ 1, 64, 4 }, 800.0);
        src256[2].qsa_ratio = 4;
        src256[1].ple_prev = .{ 42, 43, 0, 0, 0, 0, 0, 0 };
        src256[1].ple_prev_valid = true;
        var cps = [_]trunk.SSMCheckpoint{
            try trunk.captureSsmCheckpoint(testing.allocator, &src128, 128, s),
            try trunk.captureSsmCheckpoint(testing.allocator, &src256, 256, s),
        };
        defer for (&cps) |*cp| cp.deinit(testing.allocator);
        try prefix_arch.aux.attachQsaHistoryToLatest(&cps, &src256, s);
        _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, &cps, s);
    }
    {
        var tier = try DiskTier.init(testing.allocator, io, base, "pin-head", 0, 128);
        defer tier.deinit();
        tier.enableBackgroundWriter();
        var cache = try KVCache.init(testing.allocator, 2);
        defer cache.deinit();
        try fillCache(&cache, s, 2, 600, 8, 0.0, .float32);
        var mtp = try KVCache.init(testing.allocator, 1);
        defer mtp.deinit();
        try fillCache(&mtp, s, 1, 600, 8, 9.5, .float32);
        var aux_src: SSMCacheEntry = .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = true };
        defer {
            _ = mlx.mlx_array_free(aux_src.conv_state);
            _ = mlx.mlx_array_free(aux_src.ssm_state);
            prefix_arch.aux.ssmFreeQsaState(&aux_src);
        }
        aux_src.aux_state = makeArange(s, &[_]c_int{ 1, 600, 8 }, 1.0);
        aux_src.qsa_pooled = makeArange(s, &[_]c_int{ 1, 150, 8 }, -9.0);
        aux_src.qsa_ratio = 4;
        var head_snap = trunk.ssmSnapshot(&aux_src, s);
        defer trunk.ssmSnapshotDeinit(&head_snap);
        _ = try tier.appendCommitWithSpec(cache.entries, cache.step, cache.config, &tokens, false, null,  .{
            .entries = mtp.entries,
            .step = mtp.step,
            .config = mtp.config,
            .base_pos = 0,
            .head_aux = &head_snap,
            .head_pos_base = 1,
        }, s);
    }

    try testing.expectEqualStrings("46659498318c02b47573e2fdceac08a70b02f7629c37ae14a2417a17e405945e", &try pinDigest(base, "pin-dense", io));
    try testing.expectEqualStrings("c6417ab1e752894b4582b04af81cefee969b8f3cca38b2676aa32074d4a41ccc", &try pinDigest(base, "pin-hybrid", io));
    try testing.expectEqualStrings("acef87370ff1fd0fa9e12b69e37ec678dffac39e2b392f24a85e777869aefe4a", &try pinDigest(base, "pin-head", io));
}

test "DiskTier: random commits, restores, evictions and restarts keep the CAS index and files consistent" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    for ([_]u64{ 1, 2, 3 }) |seed| {
        var tmp = std.testing.tmpDir(.{ .iterate = true });
        defer tmp.cleanup();
        var buf: [512]u8 = undefined;
        const base = try tmpRoot(&tmp, io, &buf);
        const budget: u64 = 220 * 1024;
        const openTier = struct {
            fn f(io_: std.Io, base_: []const u8, budget_: u64) !DiskTier {
                var t = try DiskTier.init(testing.allocator, io_, base_, "fp-prop", budget_, 128);
                t.ssd_first = true;
                t.ssm_max_per_entry = SSM_DISK_MAX_PER_ENTRY;
                t.cp_thin = .min_span_recency;
                t.armTestSpace(1024 * 1024 * 1024 * 1024, 2048 * 1024 * 1024 * 1024);
                t.enableBackgroundWriter();
                return t;
            }
        }.f;
        var tier = try openTier(io, base, budget);
        defer tier.deinit();

        var prng = std.Random.DefaultPrng.init(seed);
        const r = prng.random();
        var convs: [3][1400]u32 = undefined;
        for (&convs, 0..) |*c, k| for (c, 0..) |*t, i| {
            t.* = if (i < 300) @intCast(i + 7) else @intCast(10_000 * (k + 1) + i);
        };
        var src = buildHybridEntries(s, 100.0, 500.0);
        defer freeHybridEntries(&src);
        for (0..36) |_| {
            switch (r.uintLessThan(u8, 10)) {
                0...5 => {
                    const k = r.uintLessThan(usize, 3);
                    const len = 520 + 64 * r.uintLessThan(usize, 14);
                    var cache = try KVCache.init(testing.allocator, 1);
                    defer cache.deinit();
                    try fillCache(&cache, s, 1, @intCast(len), 8, @floatFromInt(1000 * k), .float32);
                    var cps: [4]trunk.SSMCheckpoint = undefined;
                    const n_cps = r.uintLessThan(usize, 5);
                    for (cps[0..n_cps], 0..) |*cp, j| cp.* = try trunk.captureSsmCheckpoint(testing.allocator, &src, 128 * (j + 1), s);
                    defer for (cps[0..n_cps]) |*cp| cp.deinit(testing.allocator);
                    _ = try tier.appendCommit(cache.entries, cache.step, cache.config, convs[k][0..len], false, if (n_cps > 0) cps[0..n_cps] else null, s);
                },
                6, 7 => {
                    const k = r.uintLessThan(usize, 3);
                    const len = 520 + 64 * r.uintLessThan(usize, 14);
                    if (tier.bestMatch(convs[k][0..len], false, kv_quant.KVQuantConfig.dense, .{})) |m| {
                        var out = try KVCache.init(testing.allocator, 1);
                        defer out.deinit();
                        const n = try tier.restoreInto(&out, m.idx, s);
                        try testing.expect(n >= 512);
                        _ = try cacheValueAt(&out, 0, n - 1, 3, s);
                    }
                },
                8 => {
                    const before_n = tier.entryCount();
                    const before_bytes = tier.total_bytes;
                    tier.deinit();
                    tier = try openTier(io, base, budget);
                    try testing.expectEqual(before_n, tier.entryCount());
                    try testing.expectEqual(before_bytes, tier.total_bytes);
                },
                else => tier.invalidateNewest(),
            }
            tier.drainWriter();
            try testing.expect(tier.total_bytes <= budget);
            try testing.expectEqual(@as(u64, 0), tier.writeErrors());
        }
    }
}

/// Bytes the files directly inside `dir_abs` hold on the volume (`du`): their allocated blocks, not their lengths.
fn allocatedBytes(dir_abs: []const u8) !u64 {
    var d = try std.Io.Dir.openDirAbsolute(std.testing.io, dir_abs, .{ .iterate = true });
    defer d.close(std.testing.io);
    var total: u64 = 0;
    var it = d.iterate();
    while (try it.next(std.testing.io)) |ent| {
        if (ent.kind != .file) continue;
        var pb: [std.fs.max_path_bytes + 1]u8 = undefined;
        const p = try std.fmt.bufPrintSentinel(&pb, "{s}/{s}", .{ dir_abs, ent.name }, 0);
        var st: std.c.Stat = undefined;
        if (std.c.stat(p.ptr, &st) != 0) return error.TestUnexpectedResult;
        total += @as(u64, @intCast(st.blocks)) * 512;
    }
    return total;
}

test "DiskTier budget: evictions that leave the layer's packs partly live give the volume back every dead page" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-packs", 0, 128);
    defer tier.deinit();
    const v = tier.fs.vfs;
    // A pack takes about one round's writes, so each holds a chunk of the conversation that stays.
    v.opts.pack_limit = 128 * 1024;
    const rounds = 8;
    const dim = 32;

    var conv: [640 + 128 * rounds]u32 = undefined;
    for (&conv, 0..) |*t, i| t.* = @intCast(i + 7);
    var long = try KVCache.init(testing.allocator, 1);
    defer long.deinit();
    try fillCache(&long, s, 1, 640, dim, 0.0, .float32);
    _ = try tier.appendCommit(long.entries, long.step, long.config, conv[0..640], false, null, s);
    // The conversation at its last length beside two and a half other records.
    tier.max_bytes = 800 * 1024;
    var vb: [std.fs.max_path_bytes]u8 = undefined;
    const v_dir = try std.fmt.bufPrint(&vb, "{s}/v", .{tier.root});
    var pb: [std.fs.max_path_bytes]u8 = undefined;
    const packs_dir = try std.fmt.bufPrint(&pb, "{s}/v/packs", .{tier.root});

    for (0..rounds) |r| {
        try fillCache(&long, s, 1, 128, dim, @floatFromInt(10_000_000 * (r + 1)), .float32);
        _ = try tier.appendCommit(long.entries, long.step, long.config, conv[0..long.step], false, null, s);

        var other = try KVCache.init(testing.allocator, 1);
        defer other.deinit();
        try fillCache(&other, s, 1, 520, dim, @floatFromInt(-10_000_000 * @as(i64, @intCast(r + 1))), .float32);
        var toks: [520]u32 = undefined;
        for (&toks, 0..) |*t, i| t.* = @intCast(1_000_000 * (r + 1) + i);
        _ = try tier.appendCommit(other.entries, other.step, other.config, &toks, false, null, s);

        // The conversation in use is never what goes.
        var kept = false;
        for (tier.entries.items) |*e| kept = kept or std.mem.eql(u32, e.tokens, conv[0..long.step]);
        try testing.expect(kept);
        try testing.expect(tier.entryCount() >= 2);
        try testing.expect(tier.total_bytes <= tier.max_bytes);
        // The packs hold no page without a live byte but each pack's last: past that, the bytes over.
        const pages = try v.testLivePageBytes() + 4096 * v.packs.count();
        try testing.expectEqual(@as(u64, 0), try allocatedBytes(packs_dir) -| pages);
        // What the tier reports is what the volume holds, to a partial last page per file.
        const held = try allocatedBytes(v_dir) + try allocatedBytes(packs_dir);
        const slack = 4096 * (2 + v.packs.count());
        try testing.expect(held <= tier.diskBytes() + slack and tier.diskBytes() <= held + slack);
    }
}

test "DiskTier: a lowered cap on a restart cuts a sole hybrid entry, and the next prompt stores" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var cache = try KVCache.init(testing.allocator, 2);
    defer cache.deinit();
    try fillCache(&cache, s, 2, 768, 8, 0.0, .float32);
    var ta: [768]u32 = undefined;
    for (&ta, 0..) |*t, i| t.* = @intCast(i + 7);
    var tb: [768]u32 = undefined;
    for (&tb, 0..) |*t, i| t.* = @intCast(i + 900_000);
    var src = buildHybridEntries(s, 11.0, 22.0);
    defer freeHybridEntries(&src);
    var cps = [_]trunk.SSMCheckpoint{try trunk.captureSsmCheckpoint(testing.allocator, &src, 768, s)};
    defer for (&cps) |*cp| cp.deinit(testing.allocator);

    var held: u64 = 0;
    {
        var tier = try DiskTier.init(testing.allocator, io, base, "fp-hybrid-cap", 0, 128);
        defer tier.deinit();
        tier.ssd_first = true;
        tier.armTestSpace(1 << 40, 2 << 40);
        _ = try tier.appendCommit(cache.entries, 768, cache.config, &ta, false, &cps, s);
        tier.drainWriter();
        try testing.expectEqual(@as(usize, 1), tier.entryCount());
        held = tier.total_bytes;
        try testing.expect(held > 0);
    }
    var again = try DiskTier.init(testing.allocator, io, base, "fp-hybrid-cap", held / 2, 128);
    defer again.deinit();
    again.ssd_first = true;
    again.armTestSpace(1 << 40, 2 << 40);
    again.refreshDiskBudget();
    if (again.total_bytes > again.max_bytes) {
        std.debug.print("fx-d5: hybrid restart at half cap: {d} entries, {d} bytes over {d}\n", .{
            again.entryCount(), again.total_bytes, again.max_bytes,
        });
    }
    // A cap under one record's size holds no record; it must not leave the stale one over it either.
    try testing.expect(again.total_bytes <= again.max_bytes);
    // A cap that does hold a minimal record stores the next prompt again.
    again.operator_cap = held;
    again.refreshDiskBudget();
    const out = try again.appendCommit(cache.entries, 768, cache.config, &tb, false, null, s);
    if (out == .skipped or again.total_bytes > again.max_bytes) {
        std.debug.print("fx-d5: hybrid raised budget: {d} entries, {d} bytes over {d}; next prompt {s}\n", .{
            again.entryCount(), again.total_bytes, again.max_bytes, @tagName(out),
        });
    }
    try testing.expect(out != .skipped);
    try testing.expect(again.total_bytes <= again.max_bytes);
}

test "DiskTier points: below where a request restored, an entry keeps its grid points and one point off the grid, the highest" {
    var tier: DiskTier = undefined;
    tier.grown = null;
    tier.hold_stride = 8192;
    const a = testing.allocator;
    const all = [_]u32{ 512, 8192, 9000, 9500, 16384, 17000 };
    const Case = struct { landed: u32, kept: []const u32 };
    for ([_]Case{
        // The next turn restored at the reply's end (9500): the prompt-end point under it (9000) is superseded.
        .{ .landed = 9500, .kept = &.{ 8192, 9500, 16384, 17000 } },
        // It restored at the prompt's end instead (the reply rendered differently): that point is the tip, and stays.
        .{ .landed = 9000, .kept = &.{ 8192, 9000, 9500, 16384, 17000 } },
        // A restore at a grid point passes the points off the grid below it, but the highest.
        .{ .landed = 16384, .kept = &.{ 8192, 9500, 16384, 17000 } },
        // A cold request passed nothing.
        .{ .landed = 0, .kept = &all },
    }) |c| {
        var set: std.ArrayList(u32) = .empty;
        defer set.deinit(a);
        try set.appendSlice(a, &all);
        tier.dropSuperseded(&set, c.landed, null);
        try testing.expectEqualSlices(u32, c.kept, set.items);
    }
    // A tier that was told no grid has no point off it.
    tier.hold_stride = 0;
    var set: std.ArrayList(u32) = .empty;
    defer set.deinit(a);
    try set.appendSlice(a, &all);
    tier.dropSuperseded(&set, 17000, null);
    try testing.expectEqualSlices(u32, &all, set.items);
}

test "DiskTier points: a turn that restored at a point drops the entry's older points off the grid from disk, and room is made from points off the grid before any record" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);
    var cache = try KVCache.init(testing.allocator, 2);
    defer cache.deinit();
    try fillCache(&cache, s, 2, 900, 8, 0.0, .float32);
    var ta: [900]u32 = undefined;
    for (&ta, 0..) |*t, i| t.* = @intCast(i + 7);
    var other = try KVCache.init(testing.allocator, 2);
    defer other.deinit();
    try fillCache(&other, s, 2, 700, 8, 7000.0, .float32);
    var tb: [700]u32 = undefined;
    for (&tb, 0..) |*t, i| t.* = @intCast(i + 50_000);
    // Each point its own state: the layer stores equal points once.
    var srcs: [5][3]trunk.SSMCacheEntry = undefined;
    for (&srcs, 0..) |*sr, i| sr.* = buildHybridEntries(s, 11.0 + 10.0 * @as(f64, @floatFromInt(i)), 22.0 + 10.0 * @as(f64, @floatFromInt(i)));
    defer for (&srcs) |*sr| freeHybridEntries(sr);
    var tier = try DiskTier.init(testing.allocator, io, base, "fp-tip", 0, 128);
    defer tier.deinit();
    tier.ssd_first = true;
    tier.hold_stride = 256;
    tier.armTestSpace(1 << 40, 2 << 40);
    // Turn 1: a grid point (512), its prompt's end (600) and its reply's end (700).
    var first = [_]trunk.SSMCheckpoint{
        try trunk.captureSsmCheckpoint(testing.allocator, &srcs[0], 512, s),
        try trunk.captureSsmCheckpoint(testing.allocator, &srcs[1], 600, s),
        try trunk.captureSsmCheckpoint(testing.allocator, &srcs[2], 700, s),
    };
    defer for (&first) |*cp| cp.deinit(testing.allocator);
    _ = try tier.appendCommit(cache.entries, 700, cache.config, ta[0..700], false, &first, s);
    tier.drainWriter();
    const id = tier.entries.items[0].id;
    try testing.expectEqualSlices(u32, &.{ 512, 600, 700 }, tier.entries.items[0].ssm_positions);
    // Turn 2 restored at the reply's end and adds its own prompt end (800): the prompt-end point under it goes.
    var second = [_]trunk.SSMCheckpoint{try trunk.captureSsmCheckpoint(testing.allocator, &srcs[3], 800, s)};
    defer second[0].deinit(testing.allocator);
    _ = try tier.appendCommitWith(.{ .kv_entries = cache.entries, .step = 900, .config = cache.config, .tokens = &ta, .has_tools = false, .ssm_checkpoints = &second, .restored = .{ .id = id, .rows = 700 } }, s, .{});
    tier.drainWriter();
    try testing.expectEqualSlices(u32, &.{ 512, 700, 800 }, tier.entries.items[0].ssm_positions);
    try testing.expect(!tier.holdsPoint(id, 600));

    // Another conversation's record, then a cap one point short: the older record gives up the point off the grid
    // under its newest, and both records stay.
    var third = [_]trunk.SSMCheckpoint{try trunk.captureSsmCheckpoint(testing.allocator, &srcs[4], 600, s)};
    defer third[0].deinit(testing.allocator);
    _ = try tier.appendCommit(other.entries, 700, other.config, &tb, false, &third, s);
    tier.drainWriter();
    try testing.expectEqual(@as(usize, 2), tier.entryCount());
    tier.max_bytes = tier.budgetBytes() - 1;
    tier.gcToBudget();
    try testing.expectEqual(@as(usize, 2), tier.entryCount());
    for (tier.entries.items) |e| {
        if (e.id == id) try testing.expectEqualSlices(u32, &.{ 512, 800 }, e.ssm_positions);
    }
}

test "DiskTier held points: a commit holds no more than the cap and its one point of headroom, and writes the point that would pass them" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);
    var cache = try KVCache.init(testing.allocator, 2);
    defer cache.deinit();
    try fillCache(&cache, s, 2, 700, 8, 0.0, .float32);
    var toks: [700]u32 = undefined;
    for (&toks, 0..) |*t, i| t.* = @intCast(i + 7);
    var srcs: [3][3]trunk.SSMCacheEntry = undefined;
    for (&srcs, 0..) |*sr, i| sr.* = buildHybridEntries(s, 11.0 + 10.0 * @as(f64, @floatFromInt(i)), 22.0 + 10.0 * @as(f64, @floatFromInt(i)));
    defer for (&srcs) |*sr| freeHybridEntries(sr);
    // The first pass measures one point's size; the others bound held_cap to one point while extending the same entry
    // from 650 to 700, so 650 is the entry's own spare and cannot be flushed before install.
    var one: u64 = 0;
    for ([_]?bool{ null, false, true }) |bound| {
        const headroom = bound orelse false;
        var name_buf: [32]u8 = undefined;
        var tier = try DiskTier.init(testing.allocator, io, base, try std.fmt.bufPrint(&name_buf, "fp-held-bound-{?}", .{bound}), 0, 128);
        defer tier.deinit();
        tier.ssd_first = true;
        tier.hold_stride = 256;
        tier.enableBackgroundWriter();
        tier.armTestSpace(1 << 40, 2 << 40);
        var cp1 = [_]trunk.SSMCheckpoint{try trunk.captureSsmCheckpoint(testing.allocator, &srcs[1], 650, s)};
        defer cp1[0].deinit(testing.allocator);
        tier.held_cap_for_test = if (bound == null) 1 << 30 else one;
        tier.held_slack = if (headroom) one else 0;
        _ = try tier.appendCommit(cache.entries, 650, cache.config, toks[0..650], false, &cp1, s);
        tier.drainWriter();
        try testing.expectEqual(@as(u64, 0), tier.writeErrors());
        if (bound == null) {
            one = tier.held.items[0].bytes.len;
            try testing.expect(one > 0);
            continue;
        }
        try testing.expectEqual(one, tier.held_bytes);
        try testing.expectEqual(@as(u64, 0), tier.point_bytes_written);

        var cp2 = [_]trunk.SSMCheckpoint{try trunk.captureSsmCheckpoint(testing.allocator, &srcs[2], 700, s)};
        defer cp2[0].deinit(testing.allocator);
        _ = try tier.appendCommit(cache.entries, 700, cache.config, &toks, false, &cp2, s);
        tier.drainWriter();
        try testing.expectEqual(@as(u64, 0), tier.writeErrors());
        try testing.expect(tier.held_bytes <= one);
        const id = tier.entries.items[0].id;
        try testing.expect(tier.holdsPoint(id, 650) and tier.holdsPoint(id, 700));
        try testing.expectEqual(one, tier.point_bytes_written);
        // Without headroom 700 would pass held_cap beside 650 and is written as a file while 650 stays held;
        // with one point of headroom 700 is held during the commit and `settleHeld` writes spare 650 instead.
        try testing.expectEqual(headroom, tier.heldIndex(id, 700) != null);
        try testing.expectEqual(!headroom, tier.heldIndex(id, 650) != null);
    }
}

test "DiskTier: a lowered budget on a restart cuts a sole hybrid entry to the checkpoint that fits" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var cache = try KVCache.init(testing.allocator, 2);
    defer cache.deinit();
    try fillCache(&cache, s, 2, 768, 8, 0.0, .float32);
    var ta: [768]u32 = undefined;
    for (&ta, 0..) |*t, i| t.* = @intCast(i + 7);
    var src = buildHybridEntries(s, 11.0, 22.0);
    defer freeHybridEntries(&src);
    // Its own state at each point: the layer stores two equal points once, and the cap is in bytes on the volume.
    var later = buildHybridEntries(s, 33.0, 44.0);
    defer freeHybridEntries(&later);
    var cps = [_]trunk.SSMCheckpoint{
        try trunk.captureSsmCheckpoint(testing.allocator, &src, 512, s),
        try trunk.captureSsmCheckpoint(testing.allocator, &later, 768, s),
    };
    defer for (&cps) |*cp| cp.deinit(testing.allocator);

    {
        var tier = try DiskTier.init(testing.allocator, io, base, "fp-hybrid-cut", 0, 128);
        defer tier.deinit();
        tier.ssd_first = true;
        tier.armTestSpace(1 << 40, 2 << 40);
        _ = try tier.appendCommit(cache.entries, 768, cache.config, &ta, false, &cps, s);
        tier.drainWriter();
        try testing.expectEqual(@as(usize, 1), tier.entryCount());
        try testing.expectEqual(@as(usize, 2), tier.entries.items[0].ssm_positions.len);
        // A cap that holds the 512 point but not the 768 one: the record is cut to 512, not evicted.
        const e = tier.entries.items[0];
        tier.operator_cap = e.bytes - e.ssm_bytes[1];
        tier.refreshDiskBudget();
        try testing.expectEqual(@as(usize, 1), tier.entryCount());
        try testing.expectEqual(@as(u32, 512), tier.entries.items[0].kv_len);
        try testing.expectEqualSlices(u32, &.{512}, tier.entries.items[0].ssm_positions);
        try testing.expect(tier.total_bytes <= tier.max_bytes);
        var out = try KVCache.init(testing.allocator, 2);
        defer out.deinit();
        var dst: [3]SSMCacheEntry = .{
            .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
            .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
            .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
        };
        defer freeHybridEntries(&dst);
        try testing.expectEqual(@as(u32, 512), try tier.restoreIntoHybrid(&out, &dst, 0, 512, s));
    }
    // The cut survives a restart: 512 rows, one point, under the cap.
    var again = try DiskTier.init(testing.allocator, io, base, "fp-hybrid-cut", 0, 128);
    defer again.deinit();
    try testing.expectEqual(@as(usize, 1), again.entryCount());
    try testing.expectEqual(@as(u32, 512), again.entries.items[0].kv_len);
    try testing.expectEqualSlices(u32, &.{512}, again.entries.items[0].ssm_positions);
}

test "DiskTier: cutting a chunkless recurrent entry and inherited spec segments leaves no OOB panic or orphan files" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-cut-chunkless", 0, 128);
    defer tier.deinit();

    const dir = try std.fmt.allocPrint(testing.allocator, "{s}/e1", .{tier.root});
    defer testing.allocator.free(dir);
    try tier.fs.mkdirExclusive(dir);

    var toks: [512]u32 = undefined;
    for (&toks, 0..) |*t, i| t.* = @intCast(i + 1);
    const tpath = try std.fmt.allocPrint(testing.allocator, "{s}/tokens.bin", .{dir});
    defer testing.allocator.free(tpath);
    try tier.fs.writeAt(tpath, true, 0, std.mem.sliceAsBytes(&toks), toks.len * 4);

    const p0 = try std.fmt.allocPrint(testing.allocator, "{s}/p00000.safetensors", .{dir});
    defer testing.allocator.free(p0);
    const p1 = try std.fmt.allocPrint(testing.allocator, "{s}/p00001.safetensors", .{dir});
    defer testing.allocator.free(p1);
    const s256 = try std.fmt.allocPrint(testing.allocator, "{s}/s0000256.safetensors", .{dir});
    defer testing.allocator.free(s256);
    const s512 = try std.fmt.allocPrint(testing.allocator, "{s}/s0000512.safetensors", .{dir});
    defer testing.allocator.free(s512);
    const stub16: [16]u8 = @splat(0xab);
    const stub100: [100]u8 = @splat(0xcd);
    try tier.fs.writeAt(p0, true, 0, &stub16, stub16.len);
    try tier.fs.writeAt(p1, true, 0, &stub16, stub16.len);
    try tier.fs.writeAt(s256, true, 0, &stub100, stub100.len);
    try tier.fs.writeAt(s512, true, 0, &stub100, stub100.len);

    const entry_bytes: u64 = toks.len * 4 + 200 + 16;
    try tier.entries.append(testing.allocator, .{
        .id = 1,
        .tokens = try testing.allocator.dupe(u32, &toks),
        .kv_len = 512,
        .has_tools = false,
        .quant = kv_quant.KVQuantConfig.dense,
        .bytes = entry_bytes,
        .chunk_bytes = try testing.allocator.alloc(u64, 0),
        .ssm_positions = try testing.allocator.dupe(u32, &.{ 256, 512 }),
        .ssm_bytes = try testing.allocator.dupe(u64, &.{ 100, 100 }),
        .spec_segs = try testing.allocator.dupe(disk.SideSeg, &.{ .{ .hash = 1, .bytes = 16 }, .{ .hash = 2, .bytes = 16 } }),
        .spec_segs_inherited = 1,
        .last_used = 1,
    });
    tier.total_bytes = entry_bytes;

    // cutBytes and cutEntryTo must handle chunk_bytes.len == 0 cleanly.
    const est = tier.cutBytes(&tier.entries.items[0], 256);
    try testing.expectEqual(@as(u64, 256 * 4 + 100), est);

    tier.cutEntryTo(0, 256);
    const e = &tier.entries.items[0];
    try testing.expectEqual(@as(u32, 256), e.kv_len);
    try testing.expectEqual(@as(usize, 0), e.chunk_bytes.len);
    try testing.expectEqualSlices(u32, &.{256}, e.ssm_positions);
    try testing.expectEqual(@as(usize, 0), e.spec_segs.len);
    try testing.expectEqual(@as(u32, 0), e.spec_segs_inherited);
    // Both inherited and own spec segments must be removed from the directory.
    try testing.expect(tier.fs.stat(p0) == null);
    try testing.expect(tier.fs.stat(p1) == null);
    try testing.expect(tier.fs.stat(s512) == null);
    try testing.expect(tier.fs.stat(s256) != null);
}

test "DiskTier: loadEntry resets spec_segs_inherited on dropped spec and rejects overflowing token counts" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-load-guards", 0, 128);
    defer tier.deinit();

    // e1: spec sidecar with inherited spec_segs but no mtp metadata.
    const d1 = try std.fmt.allocPrint(testing.allocator, "{s}/e1", .{tier.root});
    defer testing.allocator.free(d1);
    try tier.fs.mkdirExclusive(d1);
    var toks: [512]u32 = undefined;
    for (&toks, 0..) |*t, i| t.* = @intCast(i + 1);
    const stub: [16]u8 = @splat(0x55);
    const files1 = [_]struct { name: []const u8, data: []const u8 }{
        .{ .name = "tokens.bin", .data = std.mem.sliceAsBytes(&toks) },
        .{ .name = "c000000.safetensors", .data = &stub },
        .{ .name = "c000001.safetensors", .data = &stub },
        .{ .name = "c000002.safetensors", .data = &stub },
        .{ .name = "c000003.safetensors", .data = &stub },
        .{ .name = "spec.safetensors", .data = &stub },
        .{ .name = "p00000.safetensors", .data = &stub },
        .{ .name = "meta.json", .data = "{\"v\":4,\"kv_len\":512,\"tokens\":512,\"has_tools\":false,\"scheme\":\"off\",\"bits\":0,\"group_size\":0,\"chunk_tokens\":128,\"inherited_chunks\":0,\"bytes\":0,\"chunk_bytes\":[16,16,16,16],\"ssm\":[],\"spec\":{\"bytes\":16,\"segs\":{\"inherited\":1,\"files\":[[16,\"1\"]]}}}" },
    };
    for (files1) |f| {
        const p = try std.fmt.allocPrint(testing.allocator, "{s}/{s}", .{ d1, f.name });
        defer testing.allocator.free(p);
        try tier.fs.writeAt(p, true, 0, f.data, f.data.len);
    }

    var loaded = tier.loadEntry(1) orelse return error.TestUnexpectedResult;
    defer tier.freeIndexEntryOwned(&loaded.e);
    try testing.expectEqual(@as(usize, 0), loaded.e.spec_segs.len);
    try testing.expectEqual(@as(u32, 0), loaded.e.spec_segs_inherited);
    _ = tier.cutBytes(&loaded.e, 256);

    // e2: corrupt meta.json with tokens = 2^62 (would overflow n_tokens * 4).
    const d2 = try std.fmt.allocPrint(testing.allocator, "{s}/e2", .{tier.root});
    defer testing.allocator.free(d2);
    try tier.fs.mkdirExclusive(d2);
    const files2 = [_]struct { name: []const u8, data: []const u8 }{
        .{ .name = "tokens.bin", .data = &stub },
        .{ .name = "c000000.safetensors", .data = &stub },
        .{ .name = "meta.json", .data = "{\"v\":2,\"kv_len\":128,\"tokens\":4611686018427387904,\"has_tools\":false,\"scheme\":\"off\",\"bits\":0,\"group_size\":0,\"chunk_tokens\":128,\"inherited_chunks\":0,\"bytes\":0,\"chunk_bytes\":[16],\"ssm\":[]}" },
    };
    for (files2) |f| {
        const p = try std.fmt.allocPrint(testing.allocator, "{s}/{s}", .{ d2, f.name });
        defer testing.allocator.free(p);
        try tier.fs.writeAt(p, true, 0, f.data, f.data.len);
    }
    try testing.expect(tier.loadEntry(2) == null);
}

test "DiskTier: enforceBudget handles empty entries and holdsPoint handles positions past u32" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-budget-empty", 100, 128);
    defer tier.deinit();
    tier.total_bytes = 200;
    tier.enforceBudget();

    try tier.entries.append(testing.allocator, .{
        .id = 1,
        .tokens = try testing.allocator.dupe(u32, &.{ 1, 2 }),
        .kv_len = 2,
        .has_tools = false,
        .quant = kv_quant.KVQuantConfig.dense,
        .bytes = 8,
        .chunk_bytes = try testing.allocator.alloc(u64, 0),
        .ssm_positions = try testing.allocator.dupe(u32, &.{2}),
        .ssm_bytes = try testing.allocator.dupe(u64, &.{8}),
        .last_used = 1,
    });
    try testing.expect(!tier.holdsPoint(1, @as(usize, std.math.maxInt(u32)) + 1));
    try testing.expect(tier.holdsPoint(1, 2));
}

test "DiskTier: every held restore point written to SSD is in one log line with its bytes, its own as it leaves RAM or the flush's sum" {
    const disk_format = @import("disk_format.zig");
    const log = @import("log.zig");
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);
    var tier = try DiskTier.init(testing.allocator, io, base, "fp-held-log", 0, 128);
    defer tier.deinit();
    const dir = try std.fmt.allocPrint(testing.allocator, "{s}/e1", .{tier.root});
    defer testing.allocator.free(dir);
    try tier.fs.mkdirExclusive(dir);

    const Src = struct {
        d: disk_format.TensorDesc,
        pub fn len(_: @This()) usize {
            return 1;
        }
        pub fn desc(self: @This(), _: usize) !disk_format.TensorDesc {
            return self.d;
        }
    };
    // Three points of 1, 2 and 3 MiB of rows.
    var want: u64 = 0;
    for ([_]u32{ 256, 384, 512 }, 1..) |pos, mib_n| {
        const rows = mib_n << 20;
        const head = try disk_format.encodeHeader(testing.allocator, Src{ .d = .{ .key = "l0.ssm", .dtype = "U8", .shape = &.{@intCast(rows)}, .nbytes = rows } }, &.{});
        defer testing.allocator.free(head);
        const image = try testing.allocator.alloc(u8, head.len + rows);
        @memcpy(image[0..head.len], head);
        @memset(image[head.len..], 7);
        try tier.held.append(testing.allocator, .{ .id = 1, .pos = pos, .bytes = image });
        tier.held_bytes += image.len;
        want += image.len;
    }

    const log_path = try std.fmt.allocPrintSentinel(testing.allocator, "{s}/held.log", .{base}, 0);
    defer testing.allocator.free(log_path);
    try log.openFile(log_path, 0);
    errdefer log.closeFile();
    try tier.flushHeldAt(0, .{ .ctx = null });
    tier.flushHeld("unload", .{ .ctx = null });
    log.closeFile();
    try testing.expectEqual(want, tier.point_bytes_written);

    const logged = try tmp.dir.readFileAlloc(io, "held.log", testing.allocator, .limited(1 << 16));
    defer testing.allocator.free(logged);
    for ([_][]const u8{
        "[disk-cache] wrote held restore point e1@256 (1.0 MB) as it left RAM\n",
        "[disk-cache] wrote 2 held restore points (5.0 MB) on unload\n",
    }) |line| if (std.mem.indexOf(u8, logged, line) == null) {
        std.debug.print("no `{s}` in: {s}\n", .{ line, logged });
        return error.NoHeldWriteLine;
    };
    try testing.expectEqual(@as(usize, 2), std.mem.count(u8, logged, "[disk-cache] wrote"));
}

test "DiskTier: cutEntryTo preserves kept held points, matches cutBytes on grown segments, and survives OOM shrink" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-cut-held-grown", 0, 128);
    defer tier.deinit();

    const dir = try std.fmt.allocPrint(testing.allocator, "{s}/e1", .{tier.root});
    defer testing.allocator.free(dir);
    try tier.fs.mkdirExclusive(dir);
    var toks: [512]u32 = undefined;
    for (&toks, 0..) |*t, i| t.* = @intCast(i + 1);
    const stub: [32]u8 = @splat(0x42);
    for ([_][]const u8{ "g00001.safetensors", "g00002.safetensors", "g00003.safetensors", "g00004.safetensors", "s0000512.safetensors" }) |name| {
        const p = try std.fmt.allocPrint(testing.allocator, "{s}/{s}", .{ dir, name });
        defer testing.allocator.free(p);
        try tier.fs.writeAt(p, true, 0, &stub, stub.len);
    }
    const tpath = try std.fmt.allocPrint(testing.allocator, "{s}/tokens.bin", .{dir});
    defer testing.allocator.free(tpath);
    try tier.fs.writeAt(tpath, true, 0, std.mem.sliceAsBytes(&toks), toks.len * 4);

    // Held points: pos=256 (MUST stay held after cut to 384) and pos=448 (MUST be dropped and credited to freed).
    try tier.held.append(testing.allocator, .{ .id = 1, .pos = 256, .bytes = try testing.allocator.dupe(u8, &stub) });
    try tier.held.append(testing.allocator, .{ .id = 1, .pos = 448, .bytes = try testing.allocator.dupe(u8, &stub) });
    tier.held_bytes = 64;

    // SSM positions: 256 (held), 448 (held), 512 (on disk); grown_span = 128, 4 segments.
    // Cutting to p = 384: highest kept SSM <= 384 is 256 -> keep_grown = 256 / 128 = 2 (NOT 384 / 128 = 3!).
    const entry_bytes: u64 = toks.len * 4 + 3 * 32 + 4 * 32;
    try tier.entries.append(testing.allocator, .{
        .id = 1,
        .tokens = try testing.allocator.dupe(u32, &toks),
        .kv_len = 512,
        .has_tools = false,
        .quant = kv_quant.KVQuantConfig.dense,
        .bytes = entry_bytes,
        .chunk_bytes = try testing.allocator.alloc(u64, 0),
        .ssm_positions = try testing.allocator.dupe(u32, &.{ 256, 448, 512 }),
        .ssm_bytes = try testing.allocator.dupe(u64, &.{ 32, 32, 32 }),
        .grown = try testing.allocator.dupe(u64, &.{ 32, 32, 32, 32 }),
        .grown_span = 128,
        .last_used = 1,
    });
    tier.total_bytes = entry_bytes;

    const est = tier.cutBytes(&tier.entries.items[0], 384);
    tier.cutEntryTo(0, 384);
    const e = &tier.entries.items[0];
    // Kept held point 256 survives; dropped held point 448 is gone; logical on-disk bytes match cutBytes!
    try testing.expect(tier.heldIndex(1, 256) != null);
    try testing.expect(tier.heldIndex(1, 448) == null);
    try testing.expectEqual(@as(u64, 32), tier.held_bytes);
    try testing.expectEqualSlices(u32, &.{256}, e.ssm_positions);
    try testing.expectEqual(@as(usize, 2), e.grown.len);
    try testing.expectEqual(est, tier.total_bytes - tier.held_bytes);
    try testing.expectEqual(est, tier.budgetBytes());
    try testing.expectEqual(tier.total_bytes, e.bytes);
}

test "DiskTier: loadEntry deduplicates ssm/ring positions and clears inherited_qsa when QSA history is dropped" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-load-dedup", 0, 128);
    defer tier.deinit();
    const d1 = try std.fmt.allocPrint(testing.allocator, "{s}/e1", .{tier.root});
    defer testing.allocator.free(d1);
    try tier.fs.mkdirExclusive(d1);
    var toks: [256]u32 = undefined;
    for (&toks, 0..) |*t, i| t.* = @intCast(i + 1);
    const stub: [16]u8 = @splat(0x33);
    const files = [_]struct { name: []const u8, data: []const u8 }{
        .{ .name = "tokens.bin", .data = std.mem.sliceAsBytes(&toks) },
        .{ .name = "c000000.safetensors", .data = &stub },
        .{ .name = "c000001.safetensors", .data = &stub },
        .{ .name = "s0000128.safetensors", .data = &stub },
        .{ .name = "r0000128.safetensors", .data = &stub },
        .{ .name = "meta.json", .data = "{\"v\":9,\"kv_len\":256,\"tokens\":256,\"has_tools\":false,\"scheme\":\"off\",\"bits\":0,\"group_size\":0,\"chunk_tokens\":128,\"inherited_chunks\":0,\"bytes\":0,\"chunk_bytes\":[16,16],\"ssm\":[{\"pos\":128,\"bytes\":16},{\"pos\":128,\"bytes\":16}],\"ring\":[{\"pos\":128,\"rows\":64,\"bytes\":16},{\"pos\":128,\"rows\":64,\"bytes\":16}],\"qsa_history\":{\"bytes\":99,\"rows\":128,\"inherited\":true}}" },
    };
    for (files) |f| {
        const p = try std.fmt.allocPrint(testing.allocator, "{s}/{s}", .{ d1, f.name });
        defer testing.allocator.free(p);
        try tier.fs.writeAt(p, true, 0, f.data, f.data.len);
    }

    var loaded = tier.loadEntry(1) orelse return error.TestUnexpectedResult;
    defer tier.freeIndexEntryOwned(&loaded.e);
    try testing.expectEqualSlices(u32, &.{128}, loaded.e.ssm_positions);
    try testing.expectEqual(@as(usize, 1), loaded.e.rings.len);
    try testing.expect(!loaded.e.inherited_qsa);
    try testing.expectEqual(@as(u32, 0), loaded.e.qsa_history_rows);

    // bestRingMatch must ignore usable == 0 instead of returning a bogus match at 0.
    try tier.entries.append(testing.allocator, loaded.e);
    loaded.e = .{
        .id = 0,
        .tokens = try testing.allocator.alloc(u32, 0),
        .kv_len = 0,
        .has_tools = false,
        .quant = kv_quant.KVQuantConfig.dense,
        .bytes = 0,
        .chunk_bytes = &.{},
        .ssm_positions = &.{},
        .ssm_bytes = &.{},
        .last_used = 0,
    };
    const disjoint = [_]u32{ 9999, 9998, 9997 };
    try testing.expect(tier.bestRingMatch(&disjoint, false, kv_quant.KVQuantConfig.dense, 256, 64, .{}) == null);
}

test "DiskTier: two records the layer stores once are budgeted at their bytes on the volume, and a deferred meta_dirty touch preserves cross-restart LRU" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    const payload = try testing.allocator.alloc(u8, 64 * 1024);
    defer testing.allocator.free(payload);
    @memset(payload, 0xAB);

    {
        var tier = try DiskTier.init(testing.allocator, io, base, "fp-dedup-lru", 0, 128);
        defer tier.deinit();

        // Create two entries sharing identical large payloads so logical >> physical (dedup).
        var toks1: [512]u32 = undefined;
        var toks2: [512]u32 = undefined;
        for (&toks1, &toks2, 0..) |*a, *b, i| {
            a.* = @intCast(i + 1);
            b.* = @intCast(i + 1000);
        }
        for ([_]u64{ 1, 2 }, [_][]const u32{ &toks1, &toks2 }) |id, toks| {
            const d = try std.fmt.allocPrint(testing.allocator, "{s}/e{d}", .{ tier.root, id });
            defer testing.allocator.free(d);
            try tier.fs.mkdirExclusive(d);
            for (0..4) |ci| {
                const cp = try std.fmt.allocPrint(testing.allocator, "{s}/c{d:0>6}.safetensors", .{ d, ci });
                defer testing.allocator.free(cp);
                try tier.fs.writeInPlace(cp, payload, .kv);
            }
            const tp = try std.fmt.allocPrint(testing.allocator, "{s}/tokens.bin", .{d});
            defer testing.allocator.free(tp);
            try tier.fs.writeAt(tp, true, 0, std.mem.sliceAsBytes(toks), toks.len * 4);
            const entry: disk.IndexEntry = .{
                .id = id,
                .tokens = try testing.allocator.dupe(u32, toks),
                .kv_len = 512,
                .has_tools = false,
                .quant = kv_quant.KVQuantConfig.dense,
                .bytes = 4 * payload.len + toks.len * 4,
                .chunk_bytes = try testing.allocator.dupe(u64, &.{ payload.len, payload.len, payload.len, payload.len }),
                .ssm_positions = &.{},
                .ssm_bytes = &.{},
                .last_used = id,
            };
            try tier.writeMeta(entry);
            try tier.entries.append(testing.allocator, entry);
            tier.total_bytes += entry.bytes;
        }
        // The files hold ~512 KiB where the layer stores one payload: the budget reads the volume's bytes.
        const sp = tier.fs.vfs.spaceBytes();
        try testing.expect(sp.logical > sp.physical);
        try testing.expect(tier.budgetBytes() <= sp.physical and tier.budgetBytes() < tier.total_bytes);

        // Simulate read-only hit on older entry e1 (last_used bumped above e2, meta_dirty = true):
        // deinit() must flush VFS `.touch` in ascending last_used order so reopen sees e1 newer than e2!
        tier.entries.items[0].last_used = 100;
        tier.entries.items[0].meta_dirty = true;
    }

    // Reopen and verify scan seeded e1.last_used > e2.last_used from meta.json mtime.
    var reopened = try DiskTier.init(testing.allocator, io, base, "fp-dedup-lru", 0, 128);
    defer reopened.deinit();
    try testing.expectEqual(@as(usize, 2), reopened.entries.items.len);
    var e1_used: u64 = 0;
    var e2_used: u64 = 0;
    for (reopened.entries.items) |e| {
        if (e.id == 1) e1_used = e.last_used;
        if (e.id == 2) e2_used = e.last_used;
    }
    try testing.expect(e1_used > e2_used);
}

test "DiskTier: enforceBudget cuts/evicts over-budget sole entry with writer armed after thinning, and thins sole survivor after evicting older entries" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var cache = try KVCache.init(testing.allocator, 2);
    defer cache.deinit();
    try fillCache(&cache, s, 2, 700, 8, 0.0, .float32);
    var other = try KVCache.init(testing.allocator, 2);
    defer other.deinit();
    try fillCache(&other, s, 2, 700, 8, 5000.0, .float32);
    var ta: [700]u32 = undefined;
    var tb: [700]u32 = undefined;
    for (&ta, &tb, 0..) |*a, *b, i| {
        a.* = @intCast(100 + i);
        b.* = @intCast(5000 + i);
    }
    var srcs: [4][3]trunk.SSMCacheEntry = undefined;
    for (&srcs, 0..) |*sr, i| sr.* = buildHybridEntries(s, 11.0 + 10.0 * @as(f64, @floatFromInt(i)), 22.0 + 10.0 * @as(f64, @floatFromInt(i)));
    defer for (&srcs) |*sr| freeHybridEntries(sr);

    // Part 1: sole entry over budget with writer armed. Dropping off-grid point 600 isn't enough;
    // enforceBudget must NOT get fooled by thinOffGridPoints staging meta.json and must cut/evict to <= max_bytes.
    {
        var tier = try DiskTier.init(testing.allocator, io, base, "fp-b1-sole", 0, 128);
        defer tier.deinit();
        tier.ssd_first = true;
        tier.hold_stride = 256;
        tier.enableBackgroundWriter();
        var cps = [_]trunk.SSMCheckpoint{
            try trunk.captureSsmCheckpoint(testing.allocator, &srcs[0], 512, s),
            try trunk.captureSsmCheckpoint(testing.allocator, &srcs[1], 600, s),
            try trunk.captureSsmCheckpoint(testing.allocator, &srcs[2], 700, s),
        };
        defer for (&cps) |*cp| cp.deinit(testing.allocator);
        _ = try tier.appendCommit(cache.entries, 700, cache.config, &ta, false, &cps, s);
        tier.drainWriter();
        try testing.expectEqual(@as(usize, 1), tier.entryCount());
        try testing.expectEqualSlices(u32, &.{ 512, 600, 700 }, tier.entries.items[0].ssm_positions);
        const pt_sz = tier.entries.items[0].ssm_bytes[1];
        const before = tier.budgetBytes();
        // A real in-flight write on the sole entry MUST still protect it from being cut/evicted.
        tier.writer.?.setPaused(true);
        const inflight_path = try std.fmt.allocPrint(testing.allocator, "{s}/e{d}/inflight.tmp", .{ tier.root, tier.entries.items[0].id });
        try tier.fs.stageBytes(tier.writer.?, inflight_path, try testing.allocator.dupe(u8, "x"), .meta);
        tier.max_bytes = before - pt_sz - 1024;
        tier.enforceBudget();
        try testing.expectEqual(@as(usize, 1), tier.entryCount());
        try testing.expectEqual(@as(u32, 700), tier.entries.items[0].kv_len);
        tier.writer.?.setPaused(false);
        tier.drainWriter();
        // Now with no real write pending, dropping 600 alone cannot satisfy max_bytes, so sole entry must be cut/evicted.
        tier.enforceBudget();
        tier.drainWriter();
        try testing.expect(tier.budgetBytes() <= tier.max_bytes);
    }

    // Part 2: len == 2 -> evicting older e1 leaves MRU e2 as sole survivor still over budget by less than one off-grid point.
    // enforceBudget must thin e2's off-grid point 600 instead of cutting e2!
    {
        var tier = try DiskTier.init(testing.allocator, io, base, "fp-b1-survivor", 0, 128);
        defer tier.deinit();
        tier.ssd_first = true;
        tier.hold_stride = 256;
        tier.enableBackgroundWriter();
        var c1 = [_]trunk.SSMCheckpoint{try trunk.captureSsmCheckpoint(testing.allocator, &srcs[3], 512, s)};
        defer c1[0].deinit(testing.allocator);
        _ = try tier.appendCommit(other.entries, 700, other.config, &tb, false, &c1, s);
        tier.drainWriter();
        const after_e1 = tier.budgetBytes();

        var c2 = [_]trunk.SSMCheckpoint{
            try trunk.captureSsmCheckpoint(testing.allocator, &srcs[0], 512, s),
            try trunk.captureSsmCheckpoint(testing.allocator, &srcs[1], 600, s),
            try trunk.captureSsmCheckpoint(testing.allocator, &srcs[2], 700, s),
        };
        defer for (&c2) |*cp| cp.deinit(testing.allocator);
        _ = try tier.appendCommit(cache.entries, 700, cache.config, &ta, false, &c2, s);
        tier.drainWriter();
        try testing.expectEqual(@as(usize, 2), tier.entryCount());
        const e2_id = tier.entries.items[1].id;
        const e2_pt600 = tier.entries.items[1].ssm_bytes[1];
        const e2_only = tier.budgetBytes() - after_e1;
        // Budget fits e2 WITHOUT its off-grid point 600, but does NOT fit e2 WITH 600 (nor both entries).
        try testing.expect(e2_pt600 > 2);
        tier.max_bytes = e2_only - 1;
        tier.enforceBudget();
        tier.drainWriter();
        try testing.expectEqual(@as(usize, 1), tier.entryCount());
        try testing.expectEqual(e2_id, tier.entries.items[0].id);
        try testing.expectEqual(@as(u32, 700), tier.entries.items[0].kv_len);
        try testing.expectEqualSlices(u32, &.{ 512, 700 }, tier.entries.items[0].ssm_positions);
        try testing.expect(tier.budgetBytes() <= tier.max_bytes);
    }
}

test "DiskTier: restart under a lowered cap thins off-grid points before evicting whole conversations" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    // Build 2 entries with grown_span = 256: e1 (older) has grid 256, off-grid 300, newest 400; e2 (newer) has grid 256.
    const pt_payload = try testing.allocator.alloc(u8, 16 * 1024);
    defer testing.allocator.free(pt_payload);
    const g_payload = try testing.allocator.alloc(u8, 32 * 1024);
    defer testing.allocator.free(g_payload);
    const c_payload: [64]u8 = @splat(0x77);
    var total_before: u64 = 0;
    {
        var tier = try DiskTier.init(testing.allocator, io, base, "fp-b2-restart", 0, 512);
        defer tier.deinit();
        var toks1: [400]u32 = undefined;
        var toks2: [400]u32 = undefined;
        for (&toks1, &toks2, 0..) |*a, *b, i| {
            a.* = @intCast(10 + i);
            b.* = @intCast(1000 + i);
        }
        // e1 (older): grown_span = 256, ssm = [256, 300, 400]
        {
            const d1 = try std.fmt.allocPrint(testing.allocator, "{s}/e1", .{tier.root});
            defer testing.allocator.free(d1);
            try tier.fs.mkdirExclusive(d1);
            const cp = try std.fmt.allocPrint(testing.allocator, "{s}/c000000.safetensors", .{d1});
            defer testing.allocator.free(cp);
            try tier.fs.writeInPlace(cp, &c_payload, .kv);
            @memset(g_payload, 0x11);
            const gp = try std.fmt.allocPrint(testing.allocator, "{s}/g00001.safetensors", .{d1});
            defer testing.allocator.free(gp);
            try tier.fs.writeInPlace(gp, g_payload, .kv);
            for ([_]u32{ 256, 300, 400 }, 0..) |pos, k| {
                @memset(pt_payload, @intCast(0x20 + k));
                const sp = try std.fmt.allocPrint(testing.allocator, "{s}/s{d:0>7}.safetensors", .{ d1, pos });
                defer testing.allocator.free(sp);
                try tier.fs.writeInPlace(sp, pt_payload, .ssm);
            }
            const tp = try std.fmt.allocPrint(testing.allocator, "{s}/tokens.bin", .{d1});
            defer testing.allocator.free(tp);
            try tier.fs.writeAt(tp, true, 0, std.mem.sliceAsBytes(&toks1), toks1.len * 4);
            const e1: disk.IndexEntry = .{
                .id = 1,
                .tokens = try testing.allocator.dupe(u32, &toks1),
                .kv_len = 400,
                .has_tools = false,
                .quant = .dense,
                .bytes = toks1.len * 4 + c_payload.len + g_payload.len + 3 * pt_payload.len,
                .chunk_bytes = try testing.allocator.dupe(u64, &.{c_payload.len}),
                .ssm_positions = try testing.allocator.dupe(u32, &.{ 256, 300, 400 }),
                .ssm_bytes = try testing.allocator.dupe(u64, &.{ pt_payload.len, pt_payload.len, pt_payload.len }),
                .grown = try testing.allocator.dupe(u64, &.{g_payload.len}),
                .grown_span = 256,
                .last_used = 1,
            };
            try tier.writeMeta(e1);
            try tier.entries.append(testing.allocator, e1);
            tier.total_bytes += e1.bytes;
        }
        // e2 (newer): grown_span = 256, ssm = [256]
        {
            const d2 = try std.fmt.allocPrint(testing.allocator, "{s}/e2", .{tier.root});
            defer testing.allocator.free(d2);
            try tier.fs.mkdirExclusive(d2);
            const cp = try std.fmt.allocPrint(testing.allocator, "{s}/c000000.safetensors", .{d2});
            defer testing.allocator.free(cp);
            try tier.fs.writeInPlace(cp, &c_payload, .kv);
            @memset(g_payload, 0x55);
            const gp = try std.fmt.allocPrint(testing.allocator, "{s}/g00001.safetensors", .{d2});
            defer testing.allocator.free(gp);
            try tier.fs.writeInPlace(gp, g_payload, .kv);
            @memset(pt_payload, 0x66);
            const sp = try std.fmt.allocPrint(testing.allocator, "{s}/s0000256.safetensors", .{d2});
            defer testing.allocator.free(sp);
            try tier.fs.writeInPlace(sp, pt_payload, .ssm);
            const tp = try std.fmt.allocPrint(testing.allocator, "{s}/tokens.bin", .{d2});
            defer testing.allocator.free(tp);
            try tier.fs.writeAt(tp, true, 0, std.mem.sliceAsBytes(&toks2), toks2.len * 4);
            const e2: disk.IndexEntry = .{
                .id = 2,
                .tokens = try testing.allocator.dupe(u32, &toks2),
                .kv_len = 400,
                .has_tools = false,
                .quant = .dense,
                .bytes = toks2.len * 4 + c_payload.len + g_payload.len + pt_payload.len,
                .chunk_bytes = try testing.allocator.dupe(u64, &.{c_payload.len}),
                .ssm_positions = try testing.allocator.dupe(u32, &.{256}),
                .ssm_bytes = try testing.allocator.dupe(u64, &.{pt_payload.len}),
                .grown = try testing.allocator.dupe(u64, &.{g_payload.len}),
                .grown_span = 256,
                .last_used = 2,
            };
            try tier.writeMeta(e2);
            try tier.entries.append(testing.allocator, e2);
            tier.total_bytes += e2.bytes;
        }
        total_before = tier.budgetBytes();
    }

    // Reopen under a cap 1 byte short of total_before: thinning e1's off-grid point 300 frees 16 KiB,
    // so BOTH conversations must survive instead of evicting e1!
    {
        var reopened = try DiskTier.init(testing.allocator, io, base, "fp-b2-restart", total_before - 1, 512);
        defer reopened.deinit();
        try testing.expectEqual(@as(usize, 2), reopened.entryCount());
        for (reopened.entries.items) |e| {
            if (e.id == 1) try testing.expectEqualSlices(u32, &.{ 256, 400 }, e.ssm_positions);
        }
    }

    // Part 2 (non-grown Qwen-style tier with `hold_stride`): initWith passes hold_stride before startup enforceBudget.
    var total_qwen: u64 = 0;
    {
        var tier = try DiskTier.init(testing.allocator, io, base, "fp-b2-qwen", 0, 512);
        defer tier.deinit();
        var toks1: [400]u32 = undefined;
        var toks2: [400]u32 = undefined;
        for (&toks1, &toks2, 0..) |*a, *b, i| {
            a.* = @intCast(10 + i);
            b.* = @intCast(1000 + i);
        }
        // e1 (older): no grown segments, ssm = [256, 300, 400]
        {
            const d1 = try std.fmt.allocPrint(testing.allocator, "{s}/e1", .{tier.root});
            defer testing.allocator.free(d1);
            try tier.fs.mkdirExclusive(d1);
            const cp = try std.fmt.allocPrint(testing.allocator, "{s}/c000000.safetensors", .{d1});
            defer testing.allocator.free(cp);
            try tier.fs.writeInPlace(cp, &c_payload, .kv);
            for ([_]u32{ 256, 300, 400 }, 0..) |pos, k| {
                @memset(pt_payload, @intCast(0x30 + k));
                const sp = try std.fmt.allocPrint(testing.allocator, "{s}/s{d:0>7}.safetensors", .{ d1, pos });
                defer testing.allocator.free(sp);
                try tier.fs.writeInPlace(sp, pt_payload, .ssm);
            }
            const tp = try std.fmt.allocPrint(testing.allocator, "{s}/tokens.bin", .{d1});
            defer testing.allocator.free(tp);
            try tier.fs.writeAt(tp, true, 0, std.mem.sliceAsBytes(&toks1), toks1.len * 4);
            const e1: disk.IndexEntry = .{
                .id = 1,
                .tokens = try testing.allocator.dupe(u32, &toks1),
                .kv_len = 400,
                .has_tools = false,
                .quant = .dense,
                .bytes = toks1.len * 4 + c_payload.len + 3 * pt_payload.len,
                .chunk_bytes = try testing.allocator.dupe(u64, &.{c_payload.len}),
                .ssm_positions = try testing.allocator.dupe(u32, &.{ 256, 300, 400 }),
                .ssm_bytes = try testing.allocator.dupe(u64, &.{ pt_payload.len, pt_payload.len, pt_payload.len }),
                .last_used = 1,
            };
            try tier.writeMeta(e1);
            try tier.entries.append(testing.allocator, e1);
            tier.total_bytes += e1.bytes;
        }
        // e2 (newer): no grown segments, ssm = [256]
        {
            const d2 = try std.fmt.allocPrint(testing.allocator, "{s}/e2", .{tier.root});
            defer testing.allocator.free(d2);
            try tier.fs.mkdirExclusive(d2);
            const cp = try std.fmt.allocPrint(testing.allocator, "{s}/c000000.safetensors", .{d2});
            defer testing.allocator.free(cp);
            try tier.fs.writeInPlace(cp, &c_payload, .kv);
            @memset(pt_payload, 0x77);
            const sp = try std.fmt.allocPrint(testing.allocator, "{s}/s0000256.safetensors", .{d2});
            defer testing.allocator.free(sp);
            try tier.fs.writeInPlace(sp, pt_payload, .ssm);
            const tp = try std.fmt.allocPrint(testing.allocator, "{s}/tokens.bin", .{d2});
            defer testing.allocator.free(tp);
            try tier.fs.writeAt(tp, true, 0, std.mem.sliceAsBytes(&toks2), toks2.len * 4);
            const e2: disk.IndexEntry = .{
                .id = 2,
                .tokens = try testing.allocator.dupe(u32, &toks2),
                .kv_len = 400,
                .has_tools = false,
                .quant = .dense,
                .bytes = toks2.len * 4 + c_payload.len + pt_payload.len,
                .chunk_bytes = try testing.allocator.dupe(u64, &.{c_payload.len}),
                .ssm_positions = try testing.allocator.dupe(u32, &.{256}),
                .ssm_bytes = try testing.allocator.dupe(u64, &.{pt_payload.len}),
                .last_used = 2,
            };
            try tier.writeMeta(e2);
            try tier.entries.append(testing.allocator, e2);
            tier.total_bytes += e2.bytes;
        }
        total_qwen = tier.budgetBytes();
    }
    {
        var reopened = try DiskTier.initWith(testing.allocator, io, base, "fp-b2-qwen", total_qwen - 1, 512, .{ .hold_stride = 256 });
        defer reopened.deinit();
        try testing.expectEqual(@as(usize, 2), reopened.entryCount());
        for (reopened.entries.items) |e| {
            if (e.id == 1) try testing.expectEqualSlices(u32, &.{ 256, 400 }, e.ssm_positions);
        }
    }
}

test "DiskTier: evictionVictim ignores RAM-held points and uses logical SSD size rather than scan-order e.bytes" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-b3-victim", 0, 128);
    defer tier.deinit();

    const chunk_data = try testing.allocator.alloc(u8, 32 * 1024);
    defer testing.allocator.free(chunk_data);
    var toks: [512]u32 = undefined;
    for (&toks, 0..) |*t, i| t.* = @intCast(i + 1);

    // Create e1 (donor, oldest) and e3 (heir, newest) sharing 4 hard-linked chunks (128 KiB total),
    // and e2 (independent, middle age) with its own 4 chunks (128 KiB total).
    for ([_]u64{ 1, 2, 3 }) |id| {
        const d = try std.fmt.allocPrint(testing.allocator, "{s}/e{d}", .{ tier.root, id });
        defer testing.allocator.free(d);
        try tier.fs.mkdirExclusive(d);
        const tp = try std.fmt.allocPrint(testing.allocator, "{s}/tokens.bin", .{d});
        defer testing.allocator.free(tp);
        try tier.fs.writeAt(tp, true, 0, std.mem.sliceAsBytes(&toks), toks.len * 4);
    }
    for (0..4) |ci| {
        @memset(chunk_data, @intCast(0x10 + ci));
        const p1 = try std.fmt.allocPrint(testing.allocator, "{s}/e1/c{d:0>6}.safetensors", .{ tier.root, ci });
        defer testing.allocator.free(p1);
        try tier.fs.writeInPlace(p1, chunk_data, .kv);
        const p3 = try std.fmt.allocPrint(testing.allocator, "{s}/e3/c{d:0>6}.safetensors", .{ tier.root, ci });
        defer testing.allocator.free(p3);
        try tier.fs.hardLink(p1, p3);

        @memset(chunk_data, @intCast(0x80 + ci));
        const p2 = try std.fmt.allocPrint(testing.allocator, "{s}/e2/c{d:0>6}.safetensors", .{ tier.root, ci });
        defer testing.allocator.free(p2);
        try tier.fs.writeInPlace(p2, chunk_data, .kv);
    }

    const cb = [_]u64{ chunk_data.len, chunk_data.len, chunk_data.len, chunk_data.len };
    const held_sz: u64 = 128 * 1024;
    const held_buf = try testing.allocator.alloc(u8, held_sz);
    @memset(held_buf, 0xEE);
    try tier.held.append(testing.allocator, .{ .id = 1, .pos = 300, .bytes = held_buf });
    tier.held_bytes = held_sz;

    // (a) Donor e1 has a large RAM-held point (0 SSD bytes!); independent e2 has 128 KiB on SSD.
    // Requesting 64 KiB must pick e2 (idx 1), NOT donor e1 (idx 0)!
    try tier.entries.append(testing.allocator, .{
        .id = 1,
        .tokens = try testing.allocator.dupe(u32, &toks),
        .kv_len = 512,
        .has_tools = false,
        .quant = .dense,
        .bytes = toks.len * 4 + 4 * chunk_data.len + held_sz,
        .chunk_bytes = try testing.allocator.dupe(u64, &cb),
        .ssm_positions = try testing.allocator.dupe(u32, &.{300}),
        .ssm_bytes = try testing.allocator.dupe(u64, &.{held_sz}),
        .last_used = 1,
    });
    try tier.entries.append(testing.allocator, .{
        .id = 2,
        .tokens = try testing.allocator.dupe(u32, &toks),
        .kv_len = 512,
        .has_tools = false,
        .quant = .dense,
        .bytes = toks.len * 4 + 4 * chunk_data.len,
        .chunk_bytes = try testing.allocator.dupe(u64, &cb),
        .ssm_positions = &.{},
        .ssm_bytes = &.{},
        .last_used = 2,
    });
    try tier.entries.append(testing.allocator, .{
        .id = 3,
        .tokens = try testing.allocator.dupe(u32, &toks),
        .kv_len = 512,
        .has_tools = false,
        .quant = .dense,
        .bytes = toks.len * 4,
        .chunk_bytes = try testing.allocator.dupe(u64, &cb),
        .inherited_chunks = 4,
        .ssm_positions = &.{},
        .ssm_bytes = &.{},
        .last_used = 3,
    });
    try testing.expectEqual(@as(?usize, 1), tier.evictionVictim(64 * 1024));

    // (b) Drop the held point and simulate post-restart scan-order mtime flip where e1.bytes was billed only tokens.bin (2048):
    // e1 still frees only 2048 of 130 KiB logical SSD bytes, so it must NOT be classified as roomy ahead of e2!
    tier.dropHeldOf(1);
    tier.allocator.free(tier.entries.items[0].ssm_positions);
    tier.allocator.free(tier.entries.items[0].ssm_bytes);
    tier.entries.items[0].ssm_positions = &.{};
    tier.entries.items[0].ssm_bytes = &.{};
    tier.entries.items[0].bytes = toks.len * 4;
    try testing.expectEqual(@as(?usize, 1), tier.evictionVictim(64 * 1024));
}

test "DiskTier: enforceBudget spares both restoring and newest entries while evicting older victims" {
    const disk_format = @import("disk_format.zig");
    const vt = @import("prefix_vfs_tensors.zig");
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-restoring-budget", 0, 128);
    defer tier.deinit();

    const Src = struct {
        d: disk_format.TensorDesc,
        pub fn len(_: @This()) usize {
            return 1;
        }
        pub fn desc(self: @This(), _: usize) !disk_format.TensorDesc {
            return self.d;
        }
    };
    const payload_sz: usize = 32 * 1024;
    const head = try disk_format.encodeHeader(
        testing.allocator,
        Src{ .d = .{ .key = "l0.ssm", .dtype = "U8", .shape = &.{ 1, payload_sz }, .nbytes = payload_sz } },
        &.{ .{ .key = "layers", .value = "1" }, .{ .key = "init", .value = "0" } },
    );
    defer testing.allocator.free(head);
    const point_img = try testing.allocator.alloc(u8, head.len + payload_sz);
    defer testing.allocator.free(point_img);
    @memcpy(point_img[0..head.len], head);

    const NoopSink = struct {
        fn dest(_: *anyopaque, _: usize, _: u8, _: usize, _: *const vt.Named, out_ptr: *?[*]u8, out_len: *usize) callconv(.c) @import("err_name.zig").CResult {
            out_ptr.* = null;
            out_len.* = 0;
            return .success();
        }
    };
    var dummy: u8 = 0;
    const sink: DiskTier.PointSink = .{ .ctx = &dummy, .dest = NoopSink.dest };

    const addEntry = struct {
        fn run(t: *DiskTier, id: u64, last_used: u64, img: []u8, hdr_len: usize) !void {
            const d = try std.fmt.allocPrint(testing.allocator, "{s}/e{d}", .{ t.root, id });
            defer testing.allocator.free(d);
            try t.fs.mkdirExclusive(d);
            var toks: [512]u32 = undefined;
            for (&toks, 0..) |*tok, i| tok.* = @intCast(id * 1000 + i);
            const tp = try std.fmt.allocPrint(testing.allocator, "{s}/tokens.bin", .{d});
            defer testing.allocator.free(tp);
            try t.fs.writeAt(tp, true, 0, std.mem.sliceAsBytes(&toks), toks.len * 4);
            for ([_]u32{ 128, 256 }, 0..) |pos, k| {
                @memset(img[hdr_len..], @truncate(id * 17 + k + 1));
                const sp = try std.fmt.allocPrint(testing.allocator, "{s}/s{d:0>7}.safetensors", .{ d, pos });
                defer testing.allocator.free(sp);
                _ = try t.fs.saveSafetensorsBytesNow(sp, img, .ssm);
            }
            const entry_bytes: u64 = toks.len * 4 + 2 * img.len;
            try t.entries.append(testing.allocator, .{
                .id = id,
                .tokens = try testing.allocator.dupe(u32, &toks),
                .kv_len = 512,
                .has_tools = false,
                .quant = kv_quant.KVQuantConfig.dense,
                .bytes = entry_bytes,
                .chunk_bytes = try testing.allocator.alloc(u64, 0),
                .ssm_positions = try testing.allocator.dupe(u32, &.{ 128, 256 }),
                .ssm_bytes = try testing.allocator.dupe(u64, &.{ img.len, img.len }),
                .last_used = last_used,
            });
            t.total_bytes += entry_bytes;
        }
    }.run;

    // Case 1: e1 (oldest, restoring), e3 (middle victim), e2 (newest). Cap fits 1 entry (~68 KiB) but NOT 2 (~134 KiB).
    // enforceBudget must evict e3 and spare BOTH e1 (restoring) and e2 (newest) intact.
    try addEntry(&tier, 1, 10, point_img, head.len);
    const one_entry_bytes = tier.budgetBytes();
    try addEntry(&tier, 3, 50, point_img, head.len);
    try addEntry(&tier, 2, 100, point_img, head.len);
    tier.max_bytes = one_entry_bytes + 16 * 1024;
    try testing.expect(tier.budgetBytes() > tier.max_bytes);

    const job = try tier.beginPoint(0, 128, 1, sink, .{ .ctx = null });
    var job_live = true;
    defer if (job_live) job.deinit();

    tier.enforceBudget();
    try testing.expectEqual(@as(usize, 2), tier.entries.items.len);
    try testing.expectEqual(@as(?usize, null), tier.evictionVictim(1));
    try testing.expect(tier.budgetBytes() > tier.max_bytes);
    var saw_e1 = false;
    var saw_e2 = false;
    for (tier.entries.items) |e| {
        if (e.id == 1) {
            saw_e1 = true;
            try testing.expectEqual(@as(u32, 512), e.kv_len);
        }
        if (e.id == 2) {
            saw_e2 = true;
            try testing.expectEqual(@as(u32, 512), e.kv_len);
        }
        try testing.expect(e.id != 3);
    }
    try testing.expect(saw_e1 and saw_e2);

    // Case 2: Swap order so newest e2 sits at entries.items[0] and restoring e1 at entries.items[1].
    // enforceBudget must NOT fall through to cut/evict entries.items[0] (e2)!
    std.mem.swap(disk.IndexEntry, &tier.entries.items[0], &tier.entries.items[1]);
    try testing.expectEqual(@as(u64, 2), tier.entries.items[0].id);
    try testing.expect(tier.budgetBytes() > tier.max_bytes);
    tier.enforceBudget();
    try testing.expectEqual(@as(usize, 2), tier.entries.items.len);
    try testing.expectEqual(@as(u64, 2), tier.entries.items[0].id);
    try testing.expectEqual(@as(u32, 512), tier.entries.items[0].kv_len);
    try testing.expectEqual(@as(u64, 1), tier.entries.items[1].id);
    try testing.expectEqual(@as(u32, 512), tier.entries.items[1].kv_len);

    // Once PointJob finishes, enforceBudget evicts older e1 and leaves newest e2 under max_bytes.
    job.deinit();
    job_live = false;
    tier.enforceBudget();
    try testing.expectEqual(@as(usize, 1), tier.entries.items.len);
    try testing.expectEqual(@as(u64, 2), tier.entries.items[0].id);
    try testing.expect(tier.budgetBytes() <= tier.max_bytes);
}

test "DiskTier: thinOffGridPoints spares restoring entry in both multi-entry and sole-survivor modes" {
    const disk_format = @import("disk_format.zig");
    const vt = @import("prefix_vfs_tensors.zig");
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-restoring-thin", 0, 128);
    defer tier.deinit();

    const Src = struct {
        d: disk_format.TensorDesc,
        pub fn len(_: @This()) usize {
            return 1;
        }
        pub fn desc(self: @This(), _: usize) !disk_format.TensorDesc {
            return self.d;
        }
    };
    const makeImg = struct {
        fn run(fill: u8) ![]u8 {
            const head = try disk_format.encodeHeader(
                testing.allocator,
                Src{ .d = .{ .key = "l0.ssm", .dtype = "U8", .shape = &.{ 1, 64 }, .nbytes = 64 } },
                &.{ .{ .key = "layers", .value = "1" }, .{ .key = "init", .value = "0" } },
            );
            defer testing.allocator.free(head);
            const img = try testing.allocator.alloc(u8, head.len + 64);
            @memcpy(img[0..head.len], head);
            @memset(img[head.len..], fill);
            return img;
        }
    }.run;

    const img256 = try makeImg(0x11);
    defer testing.allocator.free(img256);
    const img300 = try makeImg(0x22);
    defer testing.allocator.free(img300);
    const img400 = try makeImg(0x33);
    defer testing.allocator.free(img400);

    // e1 (older): grown_span = 256, ssm = [256 (grid), 300 (off-grid), 400 (newest)].
    const d1 = try std.fmt.allocPrint(testing.allocator, "{s}/e1", .{tier.root});
    defer testing.allocator.free(d1);
    try tier.fs.mkdirExclusive(d1);
    var toks1: [400]u32 = undefined;
    for (&toks1, 0..) |*t, i| t.* = @intCast(10 + i);
    const tp1 = try std.fmt.allocPrint(testing.allocator, "{s}/tokens.bin", .{d1});
    defer testing.allocator.free(tp1);
    try tier.fs.writeAt(tp1, true, 0, std.mem.sliceAsBytes(&toks1), toks1.len * 4);
    const s300_path = try std.fmt.allocPrint(testing.allocator, "{s}/s0000300.safetensors", .{d1});
    defer testing.allocator.free(s300_path);
    for ([_]u32{ 256, 300, 400 }, [_][]const u8{ img256, img300, img400 }) |pos, img| {
        const sp = try std.fmt.allocPrint(testing.allocator, "{s}/s{d:0>7}.safetensors", .{ d1, pos });
        defer testing.allocator.free(sp);
        _ = try tier.fs.saveSafetensorsBytesNow(sp, img, .ssm);
    }
    const e1_bytes: u64 = toks1.len * 4 + img256.len + img300.len + img400.len;
    try tier.entries.append(testing.allocator, .{
        .id = 1,
        .tokens = try testing.allocator.dupe(u32, &toks1),
        .kv_len = 400,
        .has_tools = false,
        .quant = .dense,
        .bytes = e1_bytes,
        .chunk_bytes = try testing.allocator.alloc(u64, 0),
        .ssm_positions = try testing.allocator.dupe(u32, &.{ 256, 300, 400 }),
        .ssm_bytes = try testing.allocator.dupe(u64, &.{ img256.len, img300.len, img400.len }),
        .grown_span = 256,
        .last_used = 10,
    });
    tier.total_bytes += e1_bytes;

    // e2 (newer): grown_span = 256, ssm = [256].
    const d2 = try std.fmt.allocPrint(testing.allocator, "{s}/e2", .{tier.root});
    defer testing.allocator.free(d2);
    try tier.fs.mkdirExclusive(d2);
    var toks2: [400]u32 = undefined;
    for (&toks2, 0..) |*t, i| t.* = @intCast(1000 + i);
    const tp2 = try std.fmt.allocPrint(testing.allocator, "{s}/tokens.bin", .{d2});
    defer testing.allocator.free(tp2);
    try tier.fs.writeAt(tp2, true, 0, std.mem.sliceAsBytes(&toks2), toks2.len * 4);
    const sp2 = try std.fmt.allocPrint(testing.allocator, "{s}/s0000256.safetensors", .{d2});
    defer testing.allocator.free(sp2);
    _ = try tier.fs.saveSafetensorsBytesNow(sp2, img256, .ssm);
    const e2_bytes: u64 = toks2.len * 4 + img256.len;
    try tier.entries.append(testing.allocator, .{
        .id = 2,
        .tokens = try testing.allocator.dupe(u32, &toks2),
        .kv_len = 400,
        .has_tools = false,
        .quant = .dense,
        .bytes = e2_bytes,
        .chunk_bytes = try testing.allocator.alloc(u64, 0),
        .ssm_positions = try testing.allocator.dupe(u32, &.{256}),
        .ssm_bytes = try testing.allocator.dupe(u64, &.{img256.len}),
        .grown_span = 256,
        .last_used = 100,
    });
    tier.total_bytes += e2_bytes;

    const NoopSink = struct {
        fn dest(_: *anyopaque, _: usize, _: u8, _: usize, _: *const vt.Named, out_ptr: *?[*]u8, out_len: *usize) callconv(.c) @import("err_name.zig").CResult {
            out_ptr.* = null;
            out_len.* = 0;
            return .success();
        }
    };
    var dummy: u8 = 0;
    const job = try tier.beginPoint(0, 300, 1, .{ .ctx = &dummy, .dest = NoopSink.dest }, .{ .ctx = null });
    var job_live = true;
    defer if (job_live) job.deinit();

    // Multi-entry mode: over budget by 1 byte; thinOffGridPoints must NOT drop e1's off-grid point 300!
    tier.max_bytes = tier.budgetBytes() - 1;
    tier.thinOffGridPoints();
    try testing.expectEqualSlices(u32, &.{ 256, 300, 400 }, tier.entries.items[0].ssm_positions);
    try testing.expect(tier.fs.stat(s300_path) != null);

    // Sole-survivor mode: remove e2, leaving ONLY restoring e1; both thinOffGridPoints and enforceBudget spare it.
    tier.removeAt(1);
    tier.max_bytes = 1;
    tier.thinOffGridPoints();
    tier.enforceBudget();
    try testing.expectEqual(@as(usize, 1), tier.entries.items.len);
    try testing.expectEqualSlices(u32, &.{ 256, 300, 400 }, tier.entries.items[0].ssm_positions);
    try testing.expect(tier.fs.stat(s300_path) != null);

    // After PointJob ends, thinOffGridPoints drops off-grid point 300 as expected.
    job.deinit();
    job_live = false;
    tier.thinOffGridPoints();
    try testing.expectEqualSlices(u32, &.{ 256, 400 }, tier.entries.items[0].ssm_positions);
    try testing.expect(tier.fs.stat(s300_path) == null);
}

test "DiskTier: cutBytes excludes RAM-held points so enforceBudget cuts a sole survivor to p1 instead of evicting it" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    // 3 SSD chunks of 512 tokens each (1536 tokens total) + 2 RAM-held off-grid points p1=700 (2 chunks) and p2=1200 (3 chunks).
    var tier = try DiskTier.init(testing.allocator, io, base, "fp-cutbytes-held", 0, 512);
    defer tier.deinit();
    tier.hold_stride = 512;

    const dir = try std.fmt.allocPrint(testing.allocator, "{s}/e1", .{tier.root});
    defer testing.allocator.free(dir);
    try tier.fs.mkdirExclusive(dir);

    var toks: [1536]u32 = undefined;
    for (&toks, 0..) |*t, i| t.* = @intCast(i + 1);
    const tpath = try std.fmt.allocPrint(testing.allocator, "{s}/tokens.bin", .{dir});
    defer testing.allocator.free(tpath);
    try tier.fs.writeAt(tpath, true, 0, std.mem.sliceAsBytes(&toks), toks.len * 4);

    const chunk_bytes: u64 = 32 * 1024;
    const chunk_data = try testing.allocator.alloc(u8, chunk_bytes);
    defer testing.allocator.free(chunk_data);
    var prng = std.Random.DefaultPrng.init(0x5551_0002);
    const rng = prng.random();
    for (0..3) |ci| {
        rng.bytes(chunk_data);
        const cp = try std.fmt.allocPrint(testing.allocator, "{s}/c{d:0>6}.safetensors", .{ dir, ci });
        defer testing.allocator.free(cp);
        try tier.fs.writeInPlace(cp, chunk_data, .kv);
    }

    const p1: u32 = 700;
    const p2: u32 = 1200;
    const held_sz: u64 = 64 * 1024;
    const h1 = try testing.allocator.alloc(u8, held_sz);
    @memset(h1, 0xAA);
    try tier.held.append(testing.allocator, .{ .id = 1, .pos = p1, .bytes = h1 });
    const h2 = try testing.allocator.alloc(u8, held_sz);
    @memset(h2, 0xBB);
    try tier.held.append(testing.allocator, .{ .id = 1, .pos = p2, .bytes = h2 });
    tier.held_bytes = 2 * held_sz;

    const entry_bytes: u64 = toks.len * 4 + 3 * chunk_bytes + 2 * held_sz;
    try tier.entries.append(testing.allocator, .{
        .id = 1,
        .tokens = try testing.allocator.dupe(u32, &toks),
        .kv_len = 1536,
        .has_tools = false,
        .quant = .dense,
        .bytes = entry_bytes,
        .chunk_bytes = try testing.allocator.dupe(u64, &.{ chunk_bytes, chunk_bytes, chunk_bytes }),
        .ssm_positions = try testing.allocator.dupe(u32, &.{ p1, p2 }),
        .ssm_bytes = try testing.allocator.dupe(u64, &.{ held_sz, held_sz }),
        .last_used = 1,
    });
    tier.total_bytes = entry_bytes;

    // Budget sits strictly between 2 * chunk_bytes + p1*4 and 2 * chunk_bytes + held_sz:
    // 3 chunks exceed it, cutting to p1 fits on SSD (2 chunks + p1*4) because p1 lives in RAM, not on SSD.
    tier.max_bytes = 2 * chunk_bytes + @as(u64, p1) * 4;
    try testing.expect(tier.max_bytes > 2 * chunk_bytes);
    try testing.expect(tier.max_bytes < 2 * chunk_bytes + held_sz);
    try testing.expect(tier.budgetBytes() > tier.max_bytes);

    tier.enforceBudget();

    try testing.expectEqual(@as(usize, 1), tier.entryCount());
    try testing.expectEqual(p1, tier.entries.items[0].kv_len);
    try testing.expect(tier.budgetBytes() <= tier.max_bytes);
    try testing.expect(tier.heldIndex(1, p1) != null);
    try testing.expect(tier.heldIndex(1, p2) == null);
    try testing.expectEqual(held_sz, tier.held_bytes);
}

test "DiskTier: chunkOnDisk, entryWholeOnDisk, bytesFreedByRemoving, and evictionVictim stay exact under zero-alloc FailingAllocator" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-zero-alloc-paths", 0, 128);
    defer tier.deinit();

    const chunk_sz: usize = 32 * 1024;
    const missing_sz: u64 = 1024;
    const chunk_data = try testing.allocator.alloc(u8, chunk_sz);
    defer testing.allocator.free(chunk_data);
    @memset(chunk_data, 0x5A);

    var toks: [512]u32 = undefined;
    for (&toks, 0..) |*t, i| t.* = @intCast(i + 1);

    const d1 = try std.fmt.allocPrint(testing.allocator, "{s}/e1", .{tier.root});
    defer testing.allocator.free(d1);
    const d2 = try std.fmt.allocPrint(testing.allocator, "{s}/e2", .{tier.root});
    defer testing.allocator.free(d2);
    const d3 = try std.fmt.allocPrint(testing.allocator, "{s}/e3", .{tier.root});
    defer testing.allocator.free(d3);
    try tier.fs.mkdirExclusive(d1);
    try tier.fs.mkdirExclusive(d2);
    try tier.fs.mkdirExclusive(d3);

    // e1 (donor): c0..c2 exist and are hard-linked into e3 (nlink=2); c3 is MISSING on disk.
    for (0..3) |ci| {
        const p1 = try std.fmt.allocPrint(testing.allocator, "{s}/c{d:0>6}.safetensors", .{ d1, ci });
        defer testing.allocator.free(p1);
        const p3 = try std.fmt.allocPrint(testing.allocator, "{s}/c{d:0>6}.safetensors", .{ d3, ci });
        defer testing.allocator.free(p3);
        try tier.fs.writeInPlace(p1, chunk_data, .kv);
        try tier.fs.hardLink(p1, p3);
    }
    // e2 (independent): c0..c1 both exist with nlink=1 (whole on disk).
    for (0..2) |ci| {
        const p2 = try std.fmt.allocPrint(testing.allocator, "{s}/c{d:0>6}.safetensors", .{ d2, ci });
        defer testing.allocator.free(p2);
        try tier.fs.writeInPlace(p2, chunk_data, .kv);
    }

    const e1_cb = [_]u64{ chunk_sz, chunk_sz, chunk_sz, missing_sz };
    const e2_cb = [_]u64{ chunk_sz, chunk_sz };
    const e3_cb = [_]u64{ chunk_sz, chunk_sz, chunk_sz };
    try tier.entries.append(testing.allocator, .{
        .id = 1,
        .tokens = try testing.allocator.dupe(u32, &toks),
        .kv_len = 512,
        .has_tools = false,
        .quant = .dense,
        .bytes = toks.len * 4 + 3 * chunk_sz + missing_sz,
        .chunk_bytes = try testing.allocator.dupe(u64, &e1_cb),
        .ssm_positions = &.{},
        .ssm_bytes = &.{},
        .last_used = 1,
    });
    try tier.entries.append(testing.allocator, .{
        .id = 2,
        .tokens = try testing.allocator.dupe(u32, &toks),
        .kv_len = 256,
        .has_tools = false,
        .quant = .dense,
        .bytes = toks.len * 4 + 2 * chunk_sz,
        .chunk_bytes = try testing.allocator.dupe(u64, &e2_cb),
        .ssm_positions = &.{},
        .ssm_bytes = &.{},
        .last_used = 2,
    });
    try tier.entries.append(testing.allocator, .{
        .id = 3,
        .tokens = try testing.allocator.dupe(u32, &toks),
        .kv_len = 384,
        .has_tools = false,
        .quant = .dense,
        .bytes = toks.len * 4,
        .inherited_chunks = 3,
        .chunk_bytes = try testing.allocator.dupe(u64, &e3_cb),
        .ssm_positions = &.{},
        .ssm_bytes = &.{},
        .last_used = 3,
    });

    // Zero-alloc FailingAllocator: every path query must stay exact with zero heap allocations.
    var failing = testing.FailingAllocator.init(testing.allocator, .{ .fail_index = 0 });
    const saved_alloc = tier.allocator;
    tier.allocator = failing.allocator();
    defer tier.allocator = saved_alloc;

    // Missing chunk c3 MUST report absent (never guess true on OOM); present chunk c0 reports present.
    try testing.expect(tier.chunkOnDisk(&tier.entries.items[0], 0));
    try testing.expect(!tier.chunkOnDisk(&tier.entries.items[0], 3));
    // Whole entry e2 MUST report whole (never guess false on OOM); incomplete e1 reports false.
    try testing.expect(tier.entryWholeOnDisk(2));
    try testing.expect(!tier.entryWholeOnDisk(1));
    // Shared chunks c0..c2 (nlink=2) must NOT be counted as freed; only tokens + unlanded c3 count.
    const want_e1_freed: u64 = toks.len * 4 + missing_sz;
    try testing.expectEqual(want_e1_freed, tier.bytesFreedByRemoving(&tier.entries.items[0]));
    // Eviction must skip linked donor e1 (frees ~3 KiB of ~99 KiB logical) and pick independent e2 (idx 1).
    try testing.expectEqual(@as(?usize, 1), tier.evictionVictim(chunk_sz));
    try testing.expectEqual(@as(usize, 0), failing.alloc_index);
}

test "EntryPath: formats every entry file path without heap allocation and returns NameTooLong on overflow" {
    const EntryPath = @import("kv_disk_index.zig").EntryPath;
    var ep = try EntryPath.init("/cache/fp", 42);
    try testing.expectEqualStrings("/cache/fp/e42", ep.dir());
    try testing.expectEqualStrings("/cache/fp/e42/", ep.dirSlash());
    try testing.expectEqualStrings("/cache/fp/e42/meta.json", try ep.file("meta.json"));
    try testing.expectEqualStrings("/cache/fp/e42/tokens.bin", try ep.file("tokens.bin"));
    try testing.expectEqualStrings("/cache/fp/e42/qsa.safetensors", try ep.file("qsa.safetensors"));
    try testing.expectEqualStrings("/cache/fp/e42/spec.safetensors", try ep.file("spec.safetensors"));
    try testing.expectEqualStrings("/cache/fp/e42/c000000.safetensors", try ep.chunk(0));
    try testing.expectEqualStrings("/cache/fp/e42/c000042.safetensors", try ep.chunk(42));
    try testing.expectEqualStrings("/cache/fp/e42/s0000512.safetensors", try ep.ssm(512));
    try testing.expectEqualStrings("/cache/fp/e42/r0000700.safetensors", try ep.ring(700));
    try testing.expectEqualStrings("/cache/fp/e42/g00001.safetensors", try ep.grown(1));
    try testing.expectEqualStrings("/cache/fp/e42/p00003.safetensors", try ep.seg('p', 3));
    try testing.expectEqualStrings("/cache/fp/e42/q00000.safetensors", try ep.seg('q', 0));
    try testing.expectEqualStrings("/cache/fp/e42/meta.json.1234.tmp", try ep.format("meta.json.{d}.tmp", .{1234}));
    // Prefix remains intact across repeated in-place tail rewrites.
    try testing.expectEqualStrings("/cache/fp/e42", ep.dir());
    try testing.expectEqualStrings("/cache/fp/e42/", ep.dirSlash());

    // Overflow during init: root + "/e1/" > max_path_bytes.
    var long_root: [std.fs.max_path_bytes]u8 = @splat('a');
    long_root[0] = '/';
    try expectError(error.NameTooLong, EntryPath.init(&long_root, 1));
    try expectError(error.NameTooLong, EntryPath.init(long_root[0 .. std.fs.max_path_bytes - 3], 1));

    // Exact-fit prefix leaves 0 bytes for any non-empty filename tail.
    var tight = try EntryPath.init(long_root[0 .. std.fs.max_path_bytes - 4], 1);
    try testing.expectEqual(std.fs.max_path_bytes, tight.dirSlash().len);
    try expectError(error.NameTooLong, tight.file("a"));
    try expectError(error.NameTooLong, tight.chunk(0));

    // Room for short name, overflow for longer chunk filename.
    var near = try EntryPath.init(long_root[0 .. std.fs.max_path_bytes - 14], 1);
    try testing.expectEqual(std.fs.max_path_bytes - 1, (try near.file("meta.json")).len);
    try expectError(error.NameTooLong, near.chunk(0));
    try expectError(error.NameTooLong, near.ssm(128));
}

test "DiskTier: cutEntryTo write failure on tokens.bin or meta.json never leaves stale metadata pointing at deleted chunks on restart" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    const Case = struct {
        fp: []const u8,
        chunk_tokens: u32,
        n_tokens: usize,
        cut_to: u32,
        ssm_positions: []const u32,
        fail_substr: []const u8,
        use_writer: bool,
    };
    const cases = [_]Case{
        // 1) tokens.bin write fails during cutEntryTo (deletes c2, c3, s512; stale tokens.bin would stay on disk).
        .{ .fp = "fp-cut-fail-tok", .chunk_tokens = 128, .n_tokens = 512, .cut_to = 256, .ssm_positions = &.{ 256, 512 }, .fail_substr = "tokens.bin", .use_writer = false },
        // 2) meta.json write fails during cutEntryTo (deletes c2, c3, s512; stale meta.json would point at deleted chunks).
        .{ .fp = "fp-cut-fail-meta", .chunk_tokens = 128, .n_tokens = 512, .cut_to = 256, .ssm_positions = &.{ 256, 512 }, .fail_substr = "meta.json", .use_writer = false },
        // 3) Disk full: BOTH tokens.bin and meta.json fail while cut keeps all 2 chunks (p=700 <= 2*512) and deletes s1024.
        // Without the fix, reopen loads stale kv_len=1024 and stale tokens.len=1024!
        .{ .fp = "fp-cut-fail-both", .chunk_tokens = 512, .n_tokens = 1024, .cut_to = 700, .ssm_positions = &.{ 700, 1024 }, .fail_substr = "e1/", .use_writer = false },
        // 4) meta.json write fails with background writer armed: cutEntryTo must still detect and invalidate synchronously.
        .{ .fp = "fp-cut-fail-writer", .chunk_tokens = 128, .n_tokens = 512, .cut_to = 256, .ssm_positions = &.{ 256, 512 }, .fail_substr = "meta.json", .use_writer = true },
    };

    var chunk_stub: [4096]u8 = undefined;
    var ssm_stub: [512]u8 = undefined;
    var prng = std.Random.DefaultPrng.init(0xC07E_0004);
    const rng = prng.random();

    const kv_disk_index = @import("kv_disk_index.zig");
    const fails_before = kv_disk_index.cutWriteFailures();
    for (cases, 1..) |c, case_idx| {
        {
            var tier = try DiskTier.init(testing.allocator, io, base, c.fp, 0, c.chunk_tokens);
            defer tier.deinit();
            if (c.use_writer) tier.enableBackgroundWriter();

            const d1 = try std.fmt.allocPrint(testing.allocator, "{s}/e1", .{tier.root});
            defer testing.allocator.free(d1);
            try tier.fs.mkdirExclusive(d1);

            const toks = try testing.allocator.alloc(u32, c.n_tokens);
            for (toks, 0..) |*t, i| t.* = @intCast(i + 10);
            const tpath = try std.fmt.allocPrint(testing.allocator, "{s}/tokens.bin", .{d1});
            defer testing.allocator.free(tpath);
            try tier.fs.writeAt(tpath, true, 0, std.mem.sliceAsBytes(toks), toks.len * 4);

            const n_chunks: usize = c.n_tokens / c.chunk_tokens;
            const cbytes = try testing.allocator.alloc(u64, n_chunks);
            for (0..n_chunks) |ci| {
                rng.bytes(&chunk_stub);
                const cp = try std.fmt.allocPrint(testing.allocator, "{s}/c{d:0>6}.safetensors", .{ d1, ci });
                defer testing.allocator.free(cp);
                try tier.fs.writeInPlace(cp, &chunk_stub, .kv);
                cbytes[ci] = chunk_stub.len;
            }
            const spos = try testing.allocator.dupe(u32, c.ssm_positions);
            const sbytes = try testing.allocator.alloc(u64, c.ssm_positions.len);
            for (c.ssm_positions, 0..) |pos, si| {
                rng.bytes(&ssm_stub);
                const sp = try std.fmt.allocPrint(testing.allocator, "{s}/s{d:0>7}.safetensors", .{ d1, pos });
                defer testing.allocator.free(sp);
                try tier.fs.writeInPlace(sp, &ssm_stub, .ssm);
                sbytes[si] = ssm_stub.len;
            }
            const total: u64 = toks.len * 4 + n_chunks * chunk_stub.len + c.ssm_positions.len * ssm_stub.len;
            const entry: IndexEntry = .{
                .id = 1,
                .tokens = toks,
                .kv_len = @intCast(c.n_tokens),
                .has_tools = false,
                .quant = .dense,
                .bytes = total,
                .chunk_bytes = cbytes,
                .ssm_positions = spos,
                .ssm_bytes = sbytes,
                .last_used = 1,
            };
            try tier.entries.append(testing.allocator, entry);
            tier.total_bytes = total;
            try tier.writeMeta(entry);
            tier.drainWriter();

            // Inject write failure during cutEntryTo.
            tier.fs.vfs.fail_write_substr = c.fail_substr;
            defer tier.fs.vfs.fail_write_substr = null;
            tier.cutEntryTo(0, c.cut_to);

            // Inconsistent entry MUST be removed cleanly in memory and on disk (never left with stale meta.json).
            try testing.expectEqual(fails_before + case_idx, kv_disk_index.cutWriteFailures());
            try testing.expectEqual(@as(usize, 0), tier.entryCount());
            try testing.expectEqual(@as(u64, 0), tier.total_bytes);
            const meta_path = try std.fmt.allocPrint(testing.allocator, "{s}/meta.json", .{d1});
            defer testing.allocator.free(meta_path);
            try testing.expect(tier.fs.stat(meta_path) == null);
        }

        // Reopen cleanly: restart MUST NEVER load stale/inconsistent metadata pointing at deleted chunks.
        var reopened = try DiskTier.init(testing.allocator, io, base, c.fp, 0, c.chunk_tokens);
        defer reopened.deinit();
        try testing.expectEqual(@as(usize, 0), reopened.entryCount());
    }

    // Also verify enforceBudget survives a cutEntryTo write failure without indexing an empty entry list.
    {
        var tier = try DiskTier.init(testing.allocator, io, base, "fp-cut-fail-enforce", 0, 128);
        defer tier.deinit();
        const d1 = try std.fmt.allocPrint(testing.allocator, "{s}/e1", .{tier.root});
        defer testing.allocator.free(d1);
        try tier.fs.mkdirExclusive(d1);
        const toks = try testing.allocator.alloc(u32, 512);
        for (toks, 0..) |*t, i| t.* = @intCast(i + 10);
        const tpath = try std.fmt.allocPrint(testing.allocator, "{s}/tokens.bin", .{d1});
        defer testing.allocator.free(tpath);
        try tier.fs.writeAt(tpath, true, 0, std.mem.sliceAsBytes(toks), toks.len * 4);
        const cbytes = try testing.allocator.alloc(u64, 4);
        for (0..4) |ci| {
            rng.bytes(&chunk_stub);
            const cp = try std.fmt.allocPrint(testing.allocator, "{s}/c{d:0>6}.safetensors", .{ d1, ci });
            defer testing.allocator.free(cp);
            try tier.fs.writeInPlace(cp, &chunk_stub, .kv);
            cbytes[ci] = chunk_stub.len;
        }
        const total: u64 = toks.len * 4 + 4 * chunk_stub.len;
        const entry: IndexEntry = .{
            .id = 1,
            .tokens = toks,
            .kv_len = 512,
            .has_tools = false,
            .quant = .dense,
            .bytes = total,
            .chunk_bytes = cbytes,
            .ssm_positions = &.{},
            .ssm_bytes = &.{},
            .last_used = 1,
        };
        try tier.entries.append(testing.allocator, entry);
        tier.total_bytes = total;
        try tier.writeMeta(entry);
        // Cap fits 2 chunks + 256 tokens, forcing enforceBudget to call cutEntryTo(0, 256).
        tier.max_bytes = 2 * chunk_stub.len + 256 * 4;
        try testing.expect(tier.budgetBytes() > tier.max_bytes);
        tier.fs.vfs.fail_write_substr = "meta.json";
        defer tier.fs.vfs.fail_write_substr = null;
        tier.enforceBudget();
        try testing.expectEqual(@as(usize, 0), tier.entryCount());
        try testing.expectEqual(@as(u64, 0), tier.budgetBytes());
        try testing.expect(!tier.budget_deferred);
    }
}

test "DiskTier: failed unlink or deleteTree does not subtract bytes as freed, whereas normal and already-missing FileNotFound deletes do" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-unlink-accounting", 0, 128);
    defer tier.deinit();
    tier.hold_stride = 256;

    const chunk_sz: usize = 4096;
    const ssm_sz: usize = 512;
    const chunk_data = try testing.allocator.alloc(u8, chunk_sz);
    defer testing.allocator.free(chunk_data);
    @memset(chunk_data, 0x3C);
    const ssm_data = try testing.allocator.alloc(u8, ssm_sz);
    defer testing.allocator.free(ssm_data);
    @memset(ssm_data, 0x7E);

    const makeEntry = struct {
        fn add(t: *DiskTier, id: u64, create_files: bool, with_offgrid_ssm: bool, cdata: []const u8, sdata: []const u8) !u64 {
            var toks: [256]u32 = undefined;
            for (&toks, 0..) |*tok, i| tok.* = @intCast(id * 1000 + i);
            if (create_files) {
                const dir = try std.fmt.allocPrint(testing.allocator, "{s}/e{d}", .{ t.root, id });
                defer testing.allocator.free(dir);
                try t.fs.mkdirExclusive(dir);
                const tp = try std.fmt.allocPrint(testing.allocator, "{s}/tokens.bin", .{dir});
                defer testing.allocator.free(tp);
                try t.fs.writeAt(tp, true, 0, std.mem.sliceAsBytes(&toks), toks.len * 4);
                const c0 = try std.fmt.allocPrint(testing.allocator, "{s}/c000000.safetensors", .{dir});
                defer testing.allocator.free(c0);
                try t.fs.writeInPlace(c0, cdata, .kv);
                const c1 = try std.fmt.allocPrint(testing.allocator, "{s}/c000001.safetensors", .{dir});
                defer testing.allocator.free(c1);
                try t.fs.writeInPlace(c1, cdata, .kv);
                if (with_offgrid_ssm) {
                    const s100 = try std.fmt.allocPrint(testing.allocator, "{s}/s0000100.safetensors", .{dir});
                    defer testing.allocator.free(s100);
                    try t.fs.writeInPlace(s100, sdata, .ssm);
                    const s256 = try std.fmt.allocPrint(testing.allocator, "{s}/s0000256.safetensors", .{dir});
                    defer testing.allocator.free(s256);
                    try t.fs.writeInPlace(s256, sdata, .ssm);
                }
            }
            const spos = if (with_offgrid_ssm) try testing.allocator.dupe(u32, &.{ 100, 256 }) else try testing.allocator.alloc(u32, 0);
            const sbytes = if (with_offgrid_ssm) try testing.allocator.dupe(u64, &.{ sdata.len, sdata.len }) else try testing.allocator.alloc(u64, 0);
            const entry_bytes: u64 = toks.len * 4 + 2 * cdata.len + (if (with_offgrid_ssm) 2 * sdata.len else 0);
            try t.entries.append(testing.allocator, .{
                .id = id,
                .tokens = try testing.allocator.dupe(u32, &toks),
                .kv_len = 256,
                .has_tools = false,
                .quant = .dense,
                .bytes = entry_bytes,
                .chunk_bytes = try testing.allocator.dupe(u64, &.{ cdata.len, cdata.len }),
                .ssm_positions = spos,
                .ssm_bytes = sbytes,
                .last_used = id,
            });
            t.total_bytes += entry_bytes;
            return entry_bytes;
        }
    }.add;

    const e1_bytes = try makeEntry(&tier, 1, true, true, chunk_data, ssm_data);
    const e2_bytes = try makeEntry(&tier, 2, false, false, chunk_data, ssm_data); // already missing on disk (FileNotFound)
    const e3_bytes = try makeEntry(&tier, 3, true, false, chunk_data, ssm_data);
    try testing.expectEqual(e1_bytes + e2_bytes + e3_bytes, tier.total_bytes);

    const e1_dir_slash = try std.fmt.allocPrint(testing.allocator, "{s}/e1/", .{tier.root});
    defer testing.allocator.free(e1_dir_slash);
    const e1_c0 = try std.fmt.allocPrint(testing.allocator, "{s}/e1/c000000.safetensors", .{tier.root});
    defer testing.allocator.free(e1_c0);
    const e1_s100 = try std.fmt.allocPrint(testing.allocator, "{s}/e1/s0000100.safetensors", .{tier.root});
    defer testing.allocator.free(e1_s100);
    const e3_dir_slash = try std.fmt.allocPrint(testing.allocator, "{s}/e3/", .{tier.root});
    defer testing.allocator.free(e3_dir_slash);
    const e3_c1 = try std.fmt.allocPrint(testing.allocator, "{s}/e3/c000001.safetensors", .{tier.root});
    defer testing.allocator.free(e3_c1);

    // 1) Read-only VFS (AccessDenied): deleteCountFreed, thinOffGridPoints, and removeAt must NOT subtract bytes.
    tier.fs.vfs.opts.read_only = true;
    defer tier.fs.vfs.opts.read_only = false;

    try testing.expectEqual(@as(u64, 0), tier.deleteCountFreed(e1_dir_slash, "c000000.safetensors"));
    try testing.expect(tier.fs.stat(e1_c0) != null);

    // thinOffGridPoints fails to unlink e1/s0000100.safetensors: point stays listed and total_bytes stays intact.
    const total_before_thin = tier.total_bytes;
    tier.max_bytes = 1;
    tier.thinOffGridPoints();
    try testing.expectEqual(total_before_thin, tier.total_bytes);
    try testing.expectEqualSlices(u32, &.{ 100, 256 }, tier.entries.items[0].ssm_positions);
    try testing.expect(tier.fs.stat(e1_s100) != null);
    tier.max_bytes = 0;

    // removeAt on e1 fails deleteTree with AccessDenied: total_bytes MUST NOT subtract e1's on-disk bytes!
    tier.removeAt(0);
    try testing.expectEqual(e1_bytes + e2_bytes + e3_bytes, tier.total_bytes);
    try testing.expect(tier.fs.stat(e1_c0) != null);

    // Already-missing entry e2 (FileNotFound) IS treated as removed even under read_only: its bytes ARE subtracted.
    // After swapRemove(0), entries are [e3, e2] -> e2 is at index 1.
    try testing.expectEqual(@as(u64, 2), tier.entries.items[1].id);
    tier.removeAt(1);
    try testing.expectEqual(e1_bytes + e3_bytes, tier.total_bytes);

    // 2) Writable VFS again: normal unlink and normal removeAt DO subtract freed bytes.
    tier.fs.vfs.opts.read_only = false;

    // Normal deleteCountFreed on e3/c000001.safetensors succeeds and returns its size.
    try testing.expectEqual(@as(u64, chunk_sz), tier.deleteCountFreed(e3_dir_slash, "c000001.safetensors"));
    try testing.expect(tier.fs.stat(e3_c1) == null);
    // Repeat deleteCountFreed on already-deleted file returns 0.
    try testing.expectEqual(@as(u64, 0), tier.deleteCountFreed(e3_dir_slash, "c000001.safetensors"));
    // Account for the manual deleteCountFreed of e3/c000001 before removing e3.
    tier.total_bytes -|= chunk_sz;
    tier.entries.items[0].chunk_bytes[1] = 0;
    tier.entries.items[0].bytes -|= chunk_sz;

    // Normal removeAt on e3 subtracts e3's remaining bytes and removes its directory.
    try testing.expectEqual(@as(u64, 3), tier.entries.items[0].id);
    tier.removeAt(0);
    try testing.expectEqual(e1_bytes, tier.total_bytes);

    // 3) cutEntryTo and invalidateAll under read_only must NOT drift total_bytes down for un-deleted files.
    const e4_bytes = try makeEntry(&tier, 4, true, false, chunk_data, ssm_data);
    try testing.expectEqual(e1_bytes + e4_bytes, tier.total_bytes);
    const e4_c0 = try std.fmt.allocPrint(testing.allocator, "{s}/e4/c000000.safetensors", .{tier.root});
    defer testing.allocator.free(e4_c0);
    tier.fs.vfs.opts.read_only = true;
    tier.cutEntryTo(0, 128);
    // cutEntryTo fails unlinking c1, fails writing tokens.bin, and fails deleteEntryDir in removeAt:
    // total_bytes must stay untouched (zero silent byte-accounting drift).
    try testing.expectEqual(@as(usize, 0), tier.entries.items.len);
    try testing.expectEqual(e1_bytes + e4_bytes, tier.total_bytes);
    try testing.expect(tier.fs.stat(e4_c0) != null);

    // 4) invalidateAll with read_only = true preserves un-deleted on-disk bytes while crediting dropped RAM-held bytes.
    tier.fs.vfs.opts.read_only = false;
    const e5_bytes = try makeEntry(&tier, 5, true, false, chunk_data, ssm_data);
    const held_sz: u64 = 1024;
    const held_buf = try testing.allocator.alloc(u8, held_sz);
    @memset(held_buf, 0x99);
    try tier.held.append(testing.allocator, .{ .id = 5, .pos = 128, .bytes = held_buf });
    tier.held_bytes += held_sz;
    testing.allocator.free(tier.entries.items[0].ssm_positions);
    testing.allocator.free(tier.entries.items[0].ssm_bytes);
    tier.entries.items[0].ssm_positions = try testing.allocator.dupe(u32, &.{128});
    tier.entries.items[0].ssm_bytes = try testing.allocator.dupe(u64, &.{held_sz});
    tier.entries.items[0].bytes += held_sz;
    tier.total_bytes += held_sz;
    const expected_on_disk = e1_bytes + e4_bytes + e5_bytes;
    try testing.expectEqual(expected_on_disk + held_sz, tier.total_bytes);

    tier.fs.vfs.opts.read_only = true;
    tier.invalidateAll();
    // RAM-held point (held_sz) was freed in memory, while e5's on-disk files failed to delete -> stays billed!
    try testing.expectEqual(@as(usize, 0), tier.held.items.len);
    try testing.expectEqual(@as(u64, 0), tier.held_bytes);
    try testing.expectEqual(expected_on_disk, tier.total_bytes);
    tier.fs.vfs.opts.read_only = false;
}

fn addPlainAccountingEntry(
    t: *DiskTier,
    id: u64,
    tokens: []const u32,
    chunk_data: []const u8,
    n_chunks: usize,
    ssm_positions: []const u32,
    ssm_data: []const u8,
) !u64 {
    const a = t.allocator;
    const dir = try std.fmt.allocPrint(a, "{s}/e{d}", .{ t.root, id });
    defer a.free(dir);
    try t.fs.mkdirExclusive(dir);

    const tp = try std.fmt.allocPrint(a, "{s}/tokens.bin", .{dir});
    defer a.free(tp);
    const tok_bytes = std.mem.sliceAsBytes(tokens);
    try t.fs.writeAt(tp, true, 0, tok_bytes, tok_bytes.len);

    const cbytes = try a.alloc(u64, n_chunks);
    for (0..n_chunks) |ci| {
        const cp = try std.fmt.allocPrint(a, "{s}/c{d:0>6}.safetensors", .{ dir, ci });
        defer a.free(cp);
        try t.fs.writeInPlace(cp, chunk_data, .kv);
        cbytes[ci] = chunk_data.len;
    }

    const spos = try a.dupe(u32, ssm_positions);
    const sbytes = try a.alloc(u64, ssm_positions.len);
    for (ssm_positions, sbytes) |pos, *sb| {
        const sp = try std.fmt.allocPrint(a, "{s}/s{d:0>7}.safetensors", .{ dir, pos });
        defer a.free(sp);
        try t.fs.writeInPlace(sp, ssm_data, .ssm);
        sb.* = ssm_data.len;
    }

    const entry_bytes: u64 = tok_bytes.len + n_chunks * chunk_data.len + ssm_positions.len * ssm_data.len;
    const e: IndexEntry = .{
        .id = id,
        .tokens = try a.dupe(u32, tokens),
        .kv_len = @intCast(tokens.len),
        .has_tools = false,
        .quant = .dense,
        .bytes = entry_bytes,
        .chunk_bytes = cbytes,
        .ssm_positions = spos,
        .ssm_bytes = sbytes,
        .last_used = t.bump(),
    };
    try t.writeMeta(e);
    try t.entries.append(a, e);
    t.total_bytes += entry_bytes;
    return entry_bytes;
}

fn exactDiskBilledBytes(t: *DiskTier) !u64 {
    const a = t.allocator;
    var seen = std.AutoHashMap(u64, void).init(a);
    defer seen.deinit();
    var sum: u64 = 0;
    const dents = try t.fs.list(a, t.root);
    defer kv_disk_fs.Fs.freeEntries(a, dents);
    for (dents) |d| {
        if (!d.is_dir) continue;
        const sub_abs = try std.fmt.allocPrint(a, "{s}/{s}", .{ t.root, d.name });
        defer a.free(sub_abs);
        const files = try t.fs.list(a, sub_abs);
        defer kv_disk_fs.Fs.freeEntries(a, files);
        for (files) |f| {
            if (f.is_dir) continue;
            if (std.mem.eql(u8, f.name, "meta.json") or std.mem.endsWith(u8, f.name, ".tmp")) continue;
            const fp = try std.fmt.allocPrint(a, "{s}/{s}", .{ sub_abs, f.name });
            defer a.free(fp);
            const st = t.fs.stat(fp) orelse continue;
            const gop = try seen.getOrPut(st.inode);
            if (!gop.found_existing) sum += st.size;
        }
    }
    return sum;
}

test "DiskTier: cutEntryTo transient chunk unlink failure reconciles total_bytes to zero after removeAt" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-cut-unlink-fail", 0, 128);
    defer tier.deinit();

    var toks: [256]u32 = undefined;
    for (&toks, 0..) |*tk, i| tk.* = @intCast(100 + i);
    const chunk_data: [4096]u8 = @splat(0x41);
    _ = try addPlainAccountingEntry(&tier, 1, &toks, &chunk_data, 2, &.{}, &.{});

    const c1_path = try std.fmt.allocPrint(testing.allocator, "{s}/e1/c000001.safetensors", .{tier.root});
    defer testing.allocator.free(c1_path);

    // Single transient VFS apply failure on unlinking c000001.safetensors during cutEntryTo.
    tier.fs.vfs.fail_apply_once = true;
    tier.cutEntryTo(0, 128);

    try testing.expectEqual(@as(usize, 1), tier.entries.items.len);
    try testing.expectEqual(try exactDiskBilledBytes(&tier), tier.total_bytes);

    // Reopen before removing to verify scan() also bills the orphaned file consistently.
    tier.deinit();
    tier = try DiskTier.init(testing.allocator, io, base, "fp-cut-unlink-fail", 0, 128);
    try testing.expectEqual(@as(usize, 1), tier.entries.items.len);
    try testing.expectEqual(try exactDiskBilledBytes(&tier), tier.total_bytes);

    tier.removeAt(0);
    try testing.expectEqual(@as(usize, 0), tier.entries.items.len);
    try testing.expect(tier.fs.stat(c1_path) == null);
    try testing.expectEqual(@as(u64, 0), try exactDiskBilledBytes(&tier));
    try testing.expectEqual(@as(u64, 0), tier.total_bytes);
}

test "DiskTier: cutEntryTo QSA unlink failure reconciles total_bytes to zero after removeAt" {
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(a, io, base, "fp-cut-qsa-unlink-fail", 0, 256);
    defer tier.deinit();

    var toks: [256]u32 = undefined;
    for (&toks, 0..) |*t, i| t.* = @intCast(i + 1);
    const chunk_data: [4096]u8 = @splat(0x33);
    _ = try addPlainAccountingEntry(&tier, 1, &toks, &chunk_data, 1, &.{}, &.{});

    const qsa_data: [2048]u8 = @splat(0x44);
    const seg_data: [1024]u8 = @splat(0x55);
    const qpath = try std.fmt.allocPrint(a, "{s}/e1/qsa.safetensors", .{tier.root});
    defer a.free(qpath);
    try tier.fs.writeInPlace(qpath, &qsa_data, .kv);
    const spath = try std.fmt.allocPrint(a, "{s}/e1/q00000.safetensors", .{tier.root});
    defer a.free(spath);
    try tier.fs.writeInPlace(spath, &seg_data, .kv);
    const segs = try a.alloc(disk.SideSeg, 1);
    segs[0] = .{ .bytes = seg_data.len, .hash = 0x1234 };
    tier.entries.items[0].qsa_history_bytes = qsa_data.len;
    tier.entries.items[0].qsa_history_rows = 256;
    tier.entries.items[0].qsa_segs = segs;
    tier.entries.items[0].bytes += qsa_data.len + seg_data.len;
    tier.total_bytes += qsa_data.len + seg_data.len;
    try tier.writeMeta(tier.entries.items[0]);

    tier.fs.vfs.fail_apply_once = true;
    tier.cutEntryTo(0, 128);
    try testing.expectEqual(try exactDiskBilledBytes(&tier), tier.total_bytes);

    tier.removeAt(0);
    try testing.expectEqual(@as(usize, 0), tier.entries.items.len);
    try testing.expectEqual(@as(u64, 0), try exactDiskBilledBytes(&tier));
    try testing.expectEqual(@as(u64, 0), tier.total_bytes);
}

test "DiskTier: hard-linked SSM checkpoint byte accounting across scan, thinOffGridPoints, bequeathPoint, and removeAt" {
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var toks1: [256]u32 = undefined;
    var toks2: [256]u32 = undefined;
    for (0..256) |i| {
        toks1[i] = @intCast(10 + i);
        toks2[i] = if (i < 128) @intCast(10 + i) else @intCast(5000 + i);
    }
    const chunk_data: [2048]u8 = @splat(0x22);
    const ssm_data: [1024]u8 = @splat(0x55);

    const addSharedHeir = struct {
        fn run(t: *DiskTier, t2: []const u32, cd: []const u8, sd: []const u8) !void {
            const alloc = t.allocator;
            const dir2 = try std.fmt.allocPrint(alloc, "{s}/e2", .{t.root});
            defer alloc.free(dir2);
            try t.fs.mkdirExclusive(dir2);
            const tp2 = try std.fmt.allocPrint(alloc, "{s}/tokens.bin", .{dir2});
            defer alloc.free(tp2);
            try t.fs.writeAt(tp2, true, 0, std.mem.sliceAsBytes(t2), t2.len * 4);
            const c0_1 = try std.fmt.allocPrint(alloc, "{s}/e1/c000000.safetensors", .{t.root});
            defer alloc.free(c0_1);
            const c0_2 = try std.fmt.allocPrint(alloc, "{s}/c000000.safetensors", .{dir2});
            defer alloc.free(c0_2);
            try t.fs.hardLink(c0_1, c0_2);
            const c1_2 = try std.fmt.allocPrint(alloc, "{s}/c000001.safetensors", .{dir2});
            defer alloc.free(c1_2);
            try t.fs.writeInPlace(c1_2, cd, .kv);
            const s256 = try std.fmt.allocPrint(alloc, "{s}/s0000256.safetensors", .{dir2});
            defer alloc.free(s256);
            try t.fs.writeInPlace(s256, sd, .ssm);
            const e2: IndexEntry = .{
                .id = 2,
                .tokens = try alloc.dupe(u32, t2),
                .kv_len = 256,
                .has_tools = false,
                .quant = .dense,
                .bytes = t2.len * 4 + cd.len + sd.len,
                .inherited_chunks = 1,
                .chunk_bytes = try alloc.dupe(u64, &.{ cd.len, cd.len }),
                .ssm_positions = try alloc.dupe(u32, &.{256}),
                .ssm_bytes = try alloc.dupe(u64, &.{sd.len}),
                .last_used = t.bump(),
            };
            try t.writeMeta(e2);
            try t.entries.append(alloc, e2);
            t.total_bytes += e2.bytes;
        }
    }.run;

    // 1) Reopen scan (billChunksOnceAt) must count hard-linked SSM checkpoints once.
    {
        var tier = try DiskTier.init(a, io, base, "fp-ssm-reopen", 0, 128);
        defer tier.deinit();
        _ = try addPlainAccountingEntry(&tier, 1, &toks1, &chunk_data, 2, &.{128}, &ssm_data);
        try addSharedHeir(&tier, &toks2, &chunk_data, &ssm_data);
        tier.bequeathPoint(0);
        try testing.expectEqual(try exactDiskBilledBytes(&tier), tier.total_bytes);

        var reopened = try DiskTier.init(a, io, base, "fp-ssm-reopen", 0, 128);
        defer reopened.deinit();
        try testing.expectEqual(try exactDiskBilledBytes(&reopened), reopened.total_bytes);
    }

    // 2) thinOffGridPoints unlinking a shared hard-linked SSM point (nlink=2) frees 0 disk bytes.
    {
        var tier = try DiskTier.init(a, io, base, "fp-ssm-thin", 0, 128);
        defer tier.deinit();
        tier.hold_stride = 256;
        _ = try addPlainAccountingEntry(&tier, 1, &toks1, &chunk_data, 2, &.{ 128, 256 }, &ssm_data);
        _ = try addPlainAccountingEntry(&tier, 2, &toks2, &chunk_data, 2, &.{256}, &ssm_data);
        try tier.linkPointInto(1, 1, 128, ssm_data.len);
        const before_exact = try exactDiskBilledBytes(&tier);
        try testing.expectEqual(before_exact, tier.total_bytes);

        tier.entries.items[1].last_used = tier.bump();
        tier.max_bytes = 1;
        tier.thinOffGridPoints();
        const after_exact = try exactDiskBilledBytes(&tier);
        try testing.expectEqual(before_exact, after_exact);
        try testing.expectEqual(after_exact, tier.total_bytes);
    }

    // 3) bequeathPoint followed by failed removeAt must not double-bill the shared SSM inode.
    {
        var tier = try DiskTier.init(a, io, base, "fp-ssm-bequeath-fail", 0, 128);
        defer tier.deinit();
        _ = try addPlainAccountingEntry(&tier, 1, &toks1, &chunk_data, 2, &.{128}, &ssm_data);
        try addSharedHeir(&tier, &toks2, &chunk_data, &ssm_data);
        const before_exact = try exactDiskBilledBytes(&tier);
        try testing.expectEqual(before_exact, tier.total_bytes);

        tier.bequeathPoint(0);
        tier.fs.vfs.fail_apply_once = true;
        tier.removeAt(0);
        const after_exact = try exactDiskBilledBytes(&tier);
        try testing.expectEqual(before_exact, after_exact);
        try testing.expectEqual(after_exact, tier.total_bytes);
    }

    // 4) removeAt / bytesFreedByRemovingAt must not subtract hard-linked SSM bytes when nlink == 2.
    {
        var tier = try DiskTier.init(a, io, base, "fp-ssm-remove-shared", 0, 128);
        defer tier.deinit();
        _ = try addPlainAccountingEntry(&tier, 1, &toks1, &chunk_data, 2, &.{128}, &ssm_data);
        _ = try addPlainAccountingEntry(&tier, 2, &toks2, &chunk_data, 2, &.{256}, &ssm_data);
        try tier.linkPointInto(1, 1, 128, ssm_data.len);
        try testing.expectEqual(try exactDiskBilledBytes(&tier), tier.total_bytes);

        const expected_e1_freed: u64 = toks1.len * 4 + 2 * chunk_data.len;
        try testing.expectEqual(expected_e1_freed, tier.bytesFreedByRemoving(&tier.entries.items[0]));
        tier.removeAt(0);
        try testing.expectEqual(try exactDiskBilledBytes(&tier), tier.total_bytes);
        tier.removeAt(0);
        try testing.expectEqual(@as(u64, 0), try exactDiskBilledBytes(&tier));
        try testing.expectEqual(@as(u64, 0), tier.total_bytes);
    }
}

test "DiskTier: cutEntryTo clamps kv_len to persisted chunks on partial entry" {
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(a, io, base, "fp-cut-past-kvlen", 0, 128);
    defer tier.deinit();

    var toks: [256]u32 = undefined;
    for (&toks, 0..) |*t, i| t.* = @intCast(i + 1);
    const chunk_data: [4096]u8 = @splat(0x77);
    _ = try addPlainAccountingEntry(&tier, 1, &toks, &chunk_data, 1, &.{}, &.{});
    tier.entries.items[0].kv_len = 128;
    try tier.writeMeta(tier.entries.items[0]);

    tier.cutEntryTo(0, 200);
    const max_persisted_kv: u32 = @intCast(tier.entries.items[0].chunk_bytes.len * tier.chunk_tokens);
    try testing.expectEqual(max_persisted_kv, tier.entries.items[0].kv_len);
    try testing.expectEqual(@as(usize, 200), tier.entries.items[0].tokens.len);
}

// ── Page-offload sidecar (`<root>/kvp/`): budget, O_NOFOLLOW, reader refcounts, adopt-by-rename, cut, startup GC ──

const kv_store = @import("kv_offload/store.zig");
const kvp_governor = @import("ssd_io_governor.zig");

const kvp_page: u32 = 4096;

fn kvpToks(base_tok: u32) [200]u32 {
    var t: [200]u32 = undefined;
    for (&t, 0..) |*x, i| x.* = base_tok + @as(u32, @intCast(i));
    return t;
}

/// A synthetic plain entry (two chunks) with distinct tokens; returns its id.
fn kvpAddEntry(tier: *DiskTier, id: u64) !u64 {
    const toks = kvpToks(@as(u32, @intCast(id)) * 1000);
    const chunk: [4096]u8 = @splat(0x11);
    _ = try addPlainAccountingEntry(tier, id, &toks, &chunk, 2, &.{}, &.{});
    return id;
}

/// Seals `pages` pages of one layer as entry `entry_id`'s sidecar through the offload store, optionally chained on `base_id`.
fn kvpSeal(tier: *DiskTier, entry_id: u64, base_id: ?u64, base_pages: u32, pages: u32) !void {
    var gov: kvp_governor.Governor = .{};
    var st = try kv_store.Store.open(testing.allocator, tier.root, .{ .page_bytes = kvp_page, .layers = 1, .max_pages = 64, .gov = &gov });
    defer st.close();
    var base: ?*kv_store.Base = null;
    if (base_id) |b| base = try st.openBase(b);
    const d = try st.createDelta(0, @intCast(entry_id), base, if (base_id != null) base_pages else 0);
    defer d.destroy();
    var buf: [kvp_page]u8 = undefined;
    for (0..pages) |i| {
        @memset(&buf, @truncate(entry_id *% 31 +% i));
        var crc: [1]u32 = undefined;
        const r = try d.appendPages(&[_][]const u8{&buf}, &crc, true);
        d.commit(0, base_pages + @as(u32, @intCast(i)), r.first_file_idx, crc[0]);
    }
    _ = try d.seal(entry_id);
}

fn kvpFileExists(tier: *DiskTier, name: []const u8) bool {
    var pb: [std.fs.max_path_bytes:0]u8 = undefined;
    const p = std.fmt.bufPrintSentinel(&pb, "{s}/kvp/{s}", .{ tier.root, name }, 0) catch return false;
    const fd = std.c.open(p.ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
    if (fd < 0) return false;
    _ = std.c.close(fd);
    return true;
}

fn kvpEntryHas(tier: *DiskTier, id: u64) bool {
    for (tier.entries.items) |e| if (e.id == id) return e.kvp_bytes > 0;
    return false;
}

fn kvpInode(tier: *DiskTier, name: []const u8) ?u64 {
    var pb: [std.fs.max_path_bytes:0]u8 = undefined;
    const p = std.fmt.bufPrintSentinel(&pb, "{s}/kvp/{s}", .{ tier.root, name }, 0) catch return null;
    var st: std.c.Stat = undefined;
    if (std.c.stat(p.ptr, &st) != 0) return null;
    return @intCast(st.ino);
}

test "DiskTier kvp: budgetBytes counts the sidecar on both sides of the @min, so the cap evicts for it alone" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);
    var tier = try DiskTier.init(testing.allocator, io, base, "fp-kvp-budget", 0, 128);
    defer tier.deinit();
    const a = try kvpAddEntry(&tier, 1);
    const b = try kvpAddEntry(&tier, 2);
    try kvpSeal(&tier, a, null, 0, 40);
    try kvpSeal(&tier, b, null, 0, 40);
    try tier.adoptSealedKvp(a, null, 0, 0);
    try tier.adoptSealedKvp(b, null, 0, 0);
    try testing.expect(tier.kvp_live_bytes > 2 * 40 * kvp_page);
    // The sidecar is on the bill in full: not clamped away by `on_volume` (which only sees the packs). What is left
    // over is the entries' own bytes, which the sidecars' manifests grew by a few hundred.
    const plain = tier.budgetBytes() - tier.kvp_live_bytes;
    try testing.expect(plain < 40 * 1024);
    try testing.expectEqual(tier.fs.heldBytes() + tier.kvp_live_bytes, tier.diskBytes());
    const each = tier.kvp_live_bytes / 2;
    // A cap that fits the plain bytes and one sidecar, not two: exactly the older entry goes, with its files.
    tier.max_bytes = plain + each + each / 2;
    tier.enforceBudget();
    try testing.expectEqual(@as(usize, 1), tier.entryCount());
    try testing.expectEqual(b, tier.entries.items[0].id);
    try testing.expectEqual(each, tier.kvp_live_bytes);
    try testing.expect(!kvpFileExists(&tier, "e1.kvp") and !kvpFileExists(&tier, "e1.kvi"));
    try testing.expect(kvpFileExists(&tier, "e2.kvp") and kvpFileExists(&tier, "e2.kvi"));
    try testing.expect(tier.budgetBytes() <= tier.max_bytes);
}

test "DiskTier kvp: a planted symlink anywhere under kvp/ is refused, never followed" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);
    var tier = try DiskTier.init(testing.allocator, io, base, "fp-kvp-nofollow", 0, 128);
    defer tier.deinit();
    const a = try kvpAddEntry(&tier, 1);
    try kvpSeal(&tier, a, null, 0, 4);
    // e1.kvp swapped for a symlink to a perfectly good sealed pair elsewhere in the directory.
    var rn: [std.fs.max_path_bytes:0]u8 = undefined;
    var rn2: [std.fs.max_path_bytes:0]u8 = undefined;
    const real = try std.fmt.bufPrintSentinel(&rn, "{s}/kvp/e1.kvp", .{tier.root}, 0);
    const moved = try std.fmt.bufPrintSentinel(&rn2, "{s}/kvp/real_copy", .{tier.root}, 0);
    try testing.expectEqual(@as(c_int, 0), std.c.rename(real.ptr, moved.ptr));
    try testing.expectEqual(@as(c_int, 0), std.c.symlink(moved.ptr, real.ptr));
    try expectError(error.SymlinkRejected, tier.adoptSealedKvp(a, null, 0, 0));
    try testing.expectEqual(@as(u64, 0), tier.kvp_live_bytes);
    try testing.expectEqual(@as(u64, 0), tier.entries.items[0].kvp_bytes);
    // A live-file name that is a link is refused for the rename adoption too.
    try testing.expectEqual(@as(c_int, 0), std.c.unlink(real.ptr));
    try testing.expectEqual(@as(c_int, 0), std.c.rename(moved.ptr, real.ptr));
    var lk: [std.fs.max_path_bytes:0]u8 = undefined;
    const live = try std.fmt.bufPrintSentinel(&lk, "{s}/kvp/live_r1_g1.kvp", .{tier.root}, 0);
    try testing.expectEqual(@as(c_int, 0), std.c.symlink(real.ptr, live.ptr));
    try expectError(error.SymlinkRejected, tier.adoptSealedKvp(a, "live_r1_g1.kvp", 0, 0));
    // A name that is not a live page file never reaches rename.
    try expectError(error.InvalidArgument, tier.adoptSealedKvp(a, "../e1.kvp", 0, 0));
    try expectError(error.InvalidArgument, tier.adoptSealedKvp(a, "e1.kvp", 0, 0));
    // The whole directory a link: every operation is refused.
    var kd: [std.fs.max_path_bytes:0]u8 = undefined;
    var kd2: [std.fs.max_path_bytes:0]u8 = undefined;
    const kvp_dir = try std.fmt.bufPrintSentinel(&kd, "{s}/kvp", .{tier.root}, 0);
    const kvp_away = try std.fmt.bufPrintSentinel(&kd2, "{s}/kvp_away", .{tier.root}, 0);
    try testing.expectEqual(@as(c_int, 0), std.c.unlink(live.ptr));
    try testing.expectEqual(@as(c_int, 0), std.c.rename(kvp_dir.ptr, kvp_away.ptr));
    try testing.expectEqual(@as(c_int, 0), std.c.symlink(kvp_away.ptr, kvp_dir.ptr));
    try expectError(error.SymlinkRejected, tier.adoptSealedKvp(a, null, 0, 0));
    try expectError(error.KvpEntryNotFound, tier.openKvpBase(a));
    try testing.expectEqual(@as(c_int, 0), std.c.unlink(kvp_dir.ptr));
    try testing.expectEqual(@as(c_int, 0), std.c.rename(kvp_away.ptr, kvp_dir.ptr));
    // And with the real directory back the same adopt now works.
    try tier.adoptSealedKvp(a, null, 0, 0);
    try testing.expect(tier.kvp_live_bytes > 0);
}

test "DiskTier kvp: c > 1 readers hold entries against the budget until every one unpins, then it evicts cleanly" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);
    var tier = try DiskTier.init(testing.allocator, io, base, "fp-kvp-readers", 0, 128);
    defer tier.deinit();
    for ([_]u64{ 1, 2, 3, 4 }) |id| {
        _ = try kvpAddEntry(&tier, id);
        try kvpSeal(&tier, id, null, 0, 8);
        try tier.adoptSealedKvp(id, null, 0, 0);
    }
    // Readers: e1 twice (two requests restoring the same entry), e2 once, on handles with open files.
    var r1a = try tier.openKvpBase(1);
    var r1b = try tier.openKvpBase(1);
    var r2 = try tier.openKvpBase(2);
    try testing.expect(r1a.kvp_fd >= 0 and r1a.kvi_fd >= 0 and r1a.kvp_bytes > 0);
    try testing.expect(tier.isKvpPinned(1) and tier.isKvpPinned(2) and !tier.isKvpPinned(3));
    try expectError(error.KvpEntryNotFound, tier.openKvpBase(99));
    // The cap fits the newest entry's sidecar and no more: e3 (unpinned, not newest) goes at once; pinned e1/e2 stay.
    tier.max_bytes = (tier.budgetBytes() - tier.kvp_live_bytes) + tier.kvp_live_bytes / 4;
    tier.enforceBudget();
    try testing.expect(!kvpEntryHas(&tier, 3));
    try testing.expect(kvpEntryHas(&tier, 1) and kvpEntryHas(&tier, 2) and kvpEntryHas(&tier, 4));
    try testing.expect(tier.budget_deferred);
    try testing.expect(kvpFileExists(&tier, "e1.kvp") and kvpFileExists(&tier, "e2.kvp") and !kvpFileExists(&tier, "e3.kvp"));
    // A clear's guard sees live readers.
    try testing.expect(tier.kvpAnyPinned());
    // One of e1's two readers leaves: still held.
    tier.closeKvpBase(&r1a);
    tier.enforceBudget();
    try testing.expect(kvpEntryHas(&tier, 1));
    // e2's only reader leaves: the deferred cap applies at once and e2 goes.
    tier.closeKvpBase(&r2);
    try testing.expect(!kvpEntryHas(&tier, 2));
    try testing.expect(!kvpFileExists(&tier, "e2.kvp"));
    try testing.expect(kvpEntryHas(&tier, 1));
    // The last reader of e1 leaves: e1 goes; only the newest entry remains.
    tier.closeKvpBase(&r1b);
    try testing.expect(!tier.kvpAnyPinned());
    try testing.expect(!kvpEntryHas(&tier, 1));
    try testing.expect(!kvpFileExists(&tier, "e1.kvp"));
    try testing.expectEqual(@as(usize, 1), tier.entryCount());
    try testing.expect(kvpEntryHas(&tier, 4));
    try testing.expectEqual(tier.entries.items[0].kvp_bytes, tier.kvp_live_bytes);
}

test "DiskTier kvp: a sidecar another entry chains on is never evicted before the entry on top of it" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);
    var tier = try DiskTier.init(testing.allocator, io, base, "fp-kvp-chain", 0, 128);
    defer tier.deinit();
    _ = try kvpAddEntry(&tier, 1);
    try kvpSeal(&tier, 1, null, 0, 8);
    try tier.adoptSealedKvp(1, null, 0, 0);
    _ = try kvpAddEntry(&tier, 2);
    try kvpSeal(&tier, 2, 1, 8, 4); // e2 reads e1's first 8 pages in place
    try tier.adoptSealedKvp(2, null, 0, 0);
    try testing.expectEqual(@as(u64, 1), tier.entries.items[1].kvp_base);
    _ = try kvpAddEntry(&tier, 3);
    try kvpSeal(&tier, 3, null, 0, 4);
    try tier.adoptSealedKvp(3, null, 0, 0);
    // e1 is the oldest, but e2 chains on it: the victim is e2 (older than newest e3), never e1.
    const victim = tier.evictionVictim(1 << 30).?;
    try testing.expectEqual(@as(u64, 2), tier.entries.items[victim].id);
    tier.removeAt(victim);
    try testing.expect(!kvpFileExists(&tier, "e2.kvp"));
    // With the dependent gone, the base is free to go too.
    const next = tier.evictionVictim(1 << 30).?;
    try testing.expectEqual(@as(u64, 1), tier.entries.items[next].id);
    tier.removeAt(next);
    try testing.expectEqual(@as(usize, 1), tier.entryCount());
    try testing.expectEqual(@as(u64, 3), tier.entries.items[0].id);
    try testing.expectEqual(tier.entries.items[0].kvp_bytes, tier.kvp_live_bytes);
}

test "DiskTier kvp: adopt promotes a live page file by rename (same inode, no copy) and bills it; adopting an unknown entry or a wrong size is refused" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);
    var tier = try DiskTier.init(testing.allocator, io, base, "fp-kvp-adopt", 0, 128);
    defer tier.deinit();
    const id = try kvpAddEntry(&tier, 7);
    // Seal under a scratch id, then dress the pair as a finished live file + final index.
    try kvpSeal(&tier, 900, null, 0, 6);
    var from: [std.fs.max_path_bytes:0]u8 = undefined;
    var to: [std.fs.max_path_bytes:0]u8 = undefined;
    const sealed = try std.fmt.bufPrintSentinel(&from, "{s}/kvp/e900.kvp", .{tier.root}, 0);
    const live = try std.fmt.bufPrintSentinel(&to, "{s}/kvp/live_r2_g3.kvp", .{tier.root}, 0);
    try testing.expectEqual(@as(c_int, 0), std.c.rename(sealed.ptr, live.ptr));
    var f2: [std.fs.max_path_bytes:0]u8 = undefined;
    var t2: [std.fs.max_path_bytes:0]u8 = undefined;
    const kvi_from = try std.fmt.bufPrintSentinel(&f2, "{s}/kvp/e900.kvi", .{tier.root}, 0);
    const kvi_to = try std.fmt.bufPrintSentinel(&t2, "{s}/kvp/e7.kvi", .{tier.root}, 0);
    try testing.expectEqual(@as(c_int, 0), std.c.rename(kvi_from.ptr, kvi_to.ptr));
    const inode = kvpInode(&tier, "live_r2_g3.kvp").?;
    try expectError(error.KvpEntryNotFound, tier.adoptSealedKvp(12345, "live_r2_g3.kvp", 0, 0));
    try testing.expect(kvpFileExists(&tier, "live_r2_g3.kvp")); // the refused adopt moved nothing
    try expectError(error.KvpSizeMismatch, tier.adoptSealedKvp(id, "live_r2_g3.kvp", 0, 12345));
    try testing.expectEqual(@as(u64, 0), tier.kvp_live_bytes);
    try tier.adoptSealedKvp(id, "live_r2_g3.kvp", 0, 0);
    try testing.expect(!kvpFileExists(&tier, "live_r2_g3.kvp"));
    try testing.expectEqual(inode, kvpInode(&tier, "e7.kvp").?); // renamed, not copied
    const e = tier.entries.items[0];
    try testing.expect(e.kvp_bytes > 6 * kvp_page);
    try testing.expectEqual(e.kvp_bytes, tier.kvp_live_bytes);
    // Re-adopting the same entry replaces, never double-bills.
    try tier.adoptSealedKvp(id, null, 0, 0);
    try testing.expectEqual(e.kvp_bytes, tier.kvp_live_bytes);
    // A reader opens the adopted pair.
    var h = try tier.openKvpBase(id);
    defer tier.closeKvpBase(&h);
    try testing.expectEqual(e.kvp_bytes, h.kvp_bytes + h.kvi_bytes);
}

test "DiskTier kvp: cutEntryTo drops the sole survivor's sidecar and the manifest forgets it" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);
    {
        var tier = try DiskTier.init(testing.allocator, io, base, "fp-kvp-cut", 0, 128);
        defer tier.deinit();
        const id = try kvpAddEntry(&tier, 1);
        try kvpSeal(&tier, id, null, 0, 6);
        try tier.adoptSealedKvp(id, null, 0, 0);
        try testing.expect(tier.kvp_live_bytes > 0);
        tier.cutEntryTo(0, 128);
        try testing.expectEqual(@as(u64, 0), tier.kvp_live_bytes);
        try testing.expectEqual(@as(u64, 0), tier.entries.items[0].kvp_bytes);
        try testing.expect(!kvpFileExists(&tier, "e1.kvp") and !kvpFileExists(&tier, "e1.kvi"));
    }
    var again = try DiskTier.init(testing.allocator, io, base, "fp-kvp-cut", 0, 128);
    defer again.deinit();
    try testing.expectEqual(@as(usize, 1), again.entryCount());
    try testing.expectEqual(@as(u64, 0), again.entries.items[0].kvp_bytes);
    try testing.expectEqual(@as(u64, 0), again.kvp_live_bytes);
}

test "DiskTier kvp: startup keeps good sidecars, forgets torn or dangling ones, and sweeps dead live files and strays" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);
    var sum: u64 = 0;
    {
        var tier = try DiskTier.init(testing.allocator, io, base, "fp-kvp-boot", 0, 128);
        defer tier.deinit();
        _ = try kvpAddEntry(&tier, 1);
        try kvpSeal(&tier, 1, null, 0, 8);
        try tier.adoptSealedKvp(1, null, 0, 0);
        _ = try kvpAddEntry(&tier, 2);
        try kvpSeal(&tier, 2, 1, 8, 4);
        try tier.adoptSealedKvp(2, null, 0, 0);
        sum = tier.kvp_live_bytes;
        // Leftovers a crash leaves: a dead request's live file, a temp, a kvi alone, a kvp alone.
        inline for (.{ "live_r5_g9.kvp", "e9.kvi.tmp", "e500.kvi", "e600.kvp" }) |n| {
            var pb: [std.fs.max_path_bytes:0]u8 = undefined;
            const p = try std.fmt.bufPrintSentinel(&pb, "{s}/kvp/{s}", .{ tier.root, n }, 0);
            const fd = std.c.open(p.ptr, .{ .ACCMODE = .WRONLY, .CREAT = true }, @as(std.c.mode_t, 0o600));
            try testing.expect(fd >= 0);
            _ = std.c.close(fd);
        }
    }
    {
        var tier = try DiskTier.init(testing.allocator, io, base, "fp-kvp-boot", 0, 128);
        defer tier.deinit();
        try testing.expectEqual(@as(usize, 2), tier.entryCount());
        try testing.expectEqual(sum, tier.kvp_live_bytes);
        try testing.expect(kvpEntryHas(&tier, 1) and kvpEntryHas(&tier, 2));
        try testing.expectEqual(@as(u64, 1), tier.entries.items[1].kvp_base);
        inline for (.{ "live_r5_g9.kvp", "e9.kvi.tmp", "e500.kvi", "e600.kvp" }) |n| try testing.expect(!kvpFileExists(&tier, n));
        try testing.expect(kvpFileExists(&tier, "e1.kvp") and kvpFileExists(&tier, "e2.kvi"));
        // Tear the base: truncate e1.kvp.
        var pb: [std.fs.max_path_bytes:0]u8 = undefined;
        const p = try std.fmt.bufPrintSentinel(&pb, "{s}/kvp/e1.kvp", .{tier.root}, 0);
        const fd = std.c.open(p.ptr, .{ .ACCMODE = .RDWR }, @as(std.c.mode_t, 0));
        try testing.expect(fd >= 0);
        try testing.expectEqual(@as(c_int, 0), std.c.ftruncate(fd, 100));
        _ = std.c.close(fd);
    }
    var tier = try DiskTier.init(testing.allocator, io, base, "fp-kvp-boot", 0, 128);
    defer tier.deinit();
    // e1's sidecar is torn, so e2 (which chains on it) is no better: both entries survive, neither keeps a sidecar.
    try testing.expectEqual(@as(usize, 2), tier.entryCount());
    try testing.expect(!kvpEntryHas(&tier, 1) and !kvpEntryHas(&tier, 2));
    try testing.expectEqual(@as(u64, 0), tier.kvp_live_bytes);
    try testing.expect(!kvpFileExists(&tier, "e1.kvp") and !kvpFileExists(&tier, "e2.kvp") and !kvpFileExists(&tier, "e2.kvi"));
}

test "DiskTier kvp: invalidateAll deletes every sidecar and zeroes the bill" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);
    var tier = try DiskTier.init(testing.allocator, io, base, "fp-kvp-clear", 0, 128);
    defer tier.deinit();
    for ([_]u64{ 1, 2 }) |id| {
        _ = try kvpAddEntry(&tier, id);
        try kvpSeal(&tier, id, null, 0, 4);
        try tier.adoptSealedKvp(id, null, 0, 0);
    }
    var h = try tier.openKvpBase(1);
    try testing.expect(tier.kvpAnyPinned()); // what `runClear` consults before it calls this
    tier.closeKvpBase(&h);
    try testing.expect(!tier.kvpAnyPinned());
    tier.invalidateAll();
    try testing.expectEqual(@as(u64, 0), tier.kvp_live_bytes);
    try testing.expectEqual(@as(usize, 0), tier.entryCount());
    try testing.expect(!kvpFileExists(&tier, "e1.kvp") and !kvpFileExists(&tier, "e2.kvi"));
}

test "kv_disk: invalidation preserves pinned chains and live deltas" {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const root = try tmpRoot(&tmp, testing.io, &buf);
    var tier = try DiskTier.init(testing.allocator, testing.io, root, "fp-kvp-pinned", 0, 128);
    defer tier.deinit();
    for (1..4) |id| {
        _ = try kvpAddEntry(&tier, id);
        try kvpSeal(&tier, id, if (id == 2) 1 else null, if (id == 2) 1 else 0, 1);
        try tier.adoptSealedKvp(id, null, 0, 0);
    }
    var st = try kv_store.Store.open(testing.allocator, tier.root, .{ .page_bytes = kvp_page, .layers = 1, .max_pages = 64 });
    defer st.close();
    const live = try st.createDelta(1, 4, null, 0);
    defer live.destroy();
    try tier.pinKvpEntry(2);
    tier.entries.items[1].last_used = 100;
    tier.invalidateNewest();
    try testing.expect(!kvpEntryHas(&tier, 3));
    const bill = tier.kvp_live_bytes;
    _ = try kvpAddEntry(&tier, 4);
    tier.invalidateAll();
    try testing.expectEqual(2, tier.entryCount());
    try testing.expectEqual(bill, tier.kvp_live_bytes);
    try testing.expect(kvpFileExists(&tier, "e1.kvp") and kvpFileExists(&tier, "e2.kvi"));
    tier.unpinKvpEntry(2);
    tier.invalidateAll();
    try testing.expectEqual(0, tier.entryCount());
    try testing.expect(kvpFileExists(&tier, "live_r1_g4.kvp"));
}

test "kv_disk: worker unpin leaves required sidecar eviction to the owner" {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const root = try tmpRoot(&tmp, testing.io, &buf);
    var tier = try DiskTier.init(testing.allocator, testing.io, root, "fp-kvp-worker", 0, 512);
    defer tier.deinit();
    const tokens: [1024]u32 = @splat(1);
    const chunk: [4096]u8 = @splat(2);
    _ = try addPlainAccountingEntry(&tier, 1, &tokens, &chunk, 2, &.{}, &.{});
    try kvpSeal(&tier, 1, null, 0, 4);
    try tier.adoptSealedKvp(1, null, 0, 0);
    tier.kvp_required = true;
    tier.max_bytes = tier.budgetBytes() - 1;
    try testing.expectEqual(@as(?u32, 512), tier.entryCutTarget(&tier.entries.items[0]));
    try tier.pinKvpEntry(1);
    tier.enforceBudget();
    try testing.expect(tier.budget_deferred);
    const worker = try std.Thread.spawn(.{}, DiskTier.unpinKvpEntry, .{ &tier, @as(u64, 1) });
    worker.join();
    try testing.expect(tier.budget_deferred and !tier.isKvpPinned(1) and kvpEntryHas(&tier, 1));
    tier.enforceBudget();
    try testing.expectEqual(0, tier.entryCount());
    try testing.expectEqual(0, tier.kvp_live_bytes);
}

test "issue 1198: extending an entry with an adopted kvp sidecar releases old kvp_live_bytes on growth and preserves kvp_bytes when kv_len is unchanged" {
    try mlx.requireGpu();
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const root = try tmpRoot(&tmp, testing.io, &buf);
    var tier = try DiskTier.init(testing.allocator, testing.io, root, "fp-kvp-extend", 0, 512);
    defer tier.deinit();
    tier.points_hold_state = true;
    tier.kvp_required = true;

    const s = mlx.gpuStream();
    var toks: [1024]u32 = undefined;
    for (&toks, 0..) |*tk, i| tk.* = @intCast(100 + i);
    var dummy_layer = try testing.allocator.alloc(trunk.SSMCacheEntrySnapshot, 1);
    defer testing.allocator.free(dummy_layer);
    var one = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(one);
    try mlx.check(mlx.mlx_zeros(&one, &[_]c_int{1}, 1, .uint8, s));
    dummy_layer[0] = .{ .conv_state = one, .ssm_state = one, .initialized = true };

    // 1. Initial commit at 512 tokens + adopt 4-page `.kvp` sidecar.
    var cp512 = [_]trunk.SSMCheckpoint{.{ .pos = 512, .layers = dummy_layer }};
    try testing.expectEqual(PersistOutcome.persisted, try tier.appendCommitWith(.{
        .kv_entries = &.{},
        .step = 512,
        .config = .dense,
        .tokens = toks[0..512],
        .has_tools = false,
        .ssm_checkpoints = &cp512,
    }, s, .{ .whole = true }));
    const id = tier.last_store_id.?;
    try kvpSeal(&tier, id, null, 0, 4);
    try tier.adoptSealedKvp(id, null, 0, 0);
    const kvp_512 = tier.entries.items[0].kvp_bytes;
    try testing.expect(kvp_512 > 0);
    try testing.expectEqual(kvp_512, tier.kvp_live_bytes);

    // 2. Extend entry in place to 1024 tokens: old `kvp_512` MUST be released from `kvp_live_bytes`
    //    and `e.kvp_bytes` cleared until the new extended `.kvp` is adopted.
    var cp1024 = [_]trunk.SSMCheckpoint{.{ .pos = 1024, .layers = dummy_layer }};
    try testing.expectEqual(PersistOutcome.persisted, try tier.appendCommitWith(.{
        .kv_entries = &.{},
        .step = 1024,
        .config = .dense,
        .tokens = toks[0..1024],
        .has_tools = false,
        .ssm_checkpoints = &cp1024,
    }, s, .{ .whole = true }));
    try testing.expectEqual(@as(usize, 1), tier.entryCount());
    try testing.expectEqual(id, tier.entries.items[0].id);
    try testing.expectEqual(@as(u64, 0), tier.entries.items[0].kvp_bytes);
    try testing.expectEqual(@as(u64, 0), tier.kvp_live_bytes);
    try testing.expect(tier.bestHybridMatch(&toks, false, .dense, 1024, .{}) == null);

    // 3. Adopt the new 8-page `.kvp` sidecar: `kvp_live_bytes` equals ONLY the new sidecar (zero leak!).
    try kvpSeal(&tier, id, null, 0, 8);
    try tier.adoptSealedKvp(id, null, 0, 0);
    const kvp_1024 = tier.entries.items[0].kvp_bytes;
    try testing.expect(kvp_1024 > kvp_512);
    try testing.expectEqual(kvp_1024, tier.kvp_live_bytes);
    try testing.expect(tier.bestHybridMatch(&toks, false, .dense, 1024, .{}) != null);

    // 4. In-place extend at the same `kv_len = 1024` (e.g. adding an interior checkpoint at 768)
    //    must preserve `kvp_bytes` and `kvp_live_bytes` intact.
    var cp768 = [_]trunk.SSMCheckpoint{.{ .pos = 768, .layers = dummy_layer }};
    try testing.expectEqual(PersistOutcome.persisted, try tier.appendCommitWith(.{
        .kv_entries = &.{},
        .step = 1024,
        .config = .dense,
        .tokens = toks[0..1024],
        .has_tools = false,
        .ssm_checkpoints = &cp768,
    }, s, .{ .whole = true }));
    try testing.expectEqual(kvp_1024, tier.entries.items[0].kvp_bytes);
    try testing.expectEqual(kvp_1024, tier.kvp_live_bytes);
    try testing.expect(tier.bestHybridMatch(&toks, false, .dense, 1024, .{}) != null);
}

test "kvp budget: oversized sole sidecar is evicted before async metadata is staged" {
    const t = std.testing;
    var tmp = t.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    var tier = try util.growTier(t.io, try util.tmpRoot(&tmp, t.io, &buf), "kvp-async", false, true);
    defer tier.deinit();
    const writer = tier.writer orelse return error.NoBackgroundWriter;
    writer.setPaused(true);
    defer writer.setPaused(false);
    tier.kvp_required = true;
    tier.max_bytes = 1;
    var store = try kv_store.Store.open(t.allocator, tier.root, .{ .page_bytes = 4096, .layers = 1, .max_pages = 1 });
    defer store.close();
    for ([_]bool{ false, true }, 1..) |pending, id| {
        try tier.entries.append(t.allocator, .{
            .id = id,
            .tokens = &.{},
            .kv_len = 0,
            .has_tools = false,
            .quant = .dense,
            .bytes = 0,
            .chunk_bytes = &.{},
            .ssm_positions = &.{},
            .ssm_bytes = &.{},
            .last_used = 0,
        });
        if (pending) try tier.writeMeta(tier.entries.items[0]);
        const delta = try store.createDelta(0, @intCast(id), null, 0);
        defer delta.destroy();
        _ = try delta.seal(id);
        try tier.adoptSealedKvp(id, null, 0, 0);
        try t.expectEqual(0, tier.entryCount());
        try t.expectEqual(0, tier.kvp_live_bytes);
        try t.expectEqual(0, writer.pendingBytes());
    }
}

test "proof(DiskRestoreLedger.scan_link_fault): failed entry append leaves shared inode unbilled for surviving sibling" {
    // proof/prefix-cooler/DiskRestoreLedger.lean: scan_link_fault
    const t = std.testing;
    const kv_disk_index = @import("kv_disk_index.zig");
    const EntryPath = @import("kv_disk_index.zig").EntryPath;
    var tmp = t.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    var tier = try util.growTier(t.io, try util.tmpRoot(&tmp, t.io, &buf), "scan-link-fault", false, false);
    defer tier.deinit();

    const id_a = try tier.claimEntryId();
    const id_b = try tier.claimEntryId();
    var ep_a = try EntryPath.init(tier.root, id_a);
    var ep_b = try EntryPath.init(tier.root, id_b);
    const chunk_payload: [4096]u8 = @splat(0x5A);
    try tier.fs.writeInPlace(try ep_a.chunk(0), &chunk_payload, .kv);
    try tier.fs.hardLink(try ep_a.chunk(0), try ep_b.chunk(0));

    var e_a: IndexEntry = .{
        .id = id_a,
        .tokens = &.{},
        .kv_len = 128,
        .has_tools = false,
        .quant = .dense,
        .bytes = 0,
        .chunk_bytes = &.{},
        .ssm_positions = &.{},
        .ssm_bytes = &.{},
        .last_used = 0,
    };
    var e_b: IndexEntry = .{
        .id = id_b,
        .tokens = &.{},
        .kv_len = 128,
        .has_tools = false,
        .quant = .dense,
        .bytes = 0,
        .chunk_bytes = &.{},
        .ssm_positions = &.{},
        .ssm_bytes = &.{},
        .last_used = 0,
    };

    var seen = std.AutoHashMap(u64, void).init(t.allocator);
    defer seen.deinit();

    const TierOps = kv_disk_index.Ops(@TypeOf(tier));
    var fail_alloc = t.FailingAllocator.init(t.allocator, .{ .fail_index = 0 });
    const real_alloc = tier.allocator;
    tier.allocator = fail_alloc.allocator();
    const admitted_a = TierOps.admitScannedEntry(&tier, &e_a, &seen);
    tier.allocator = real_alloc;

    try t.expect(!admitted_a);
    try t.expectEqual(@as(usize, 0), seen.count());
    try t.expectEqual(@as(usize, 0), tier.entryCount());
    try t.expectEqual(@as(u64, 0), tier.total_bytes);

    try t.expect(TierOps.admitScannedEntry(&tier, &e_b, &seen));
    try t.expectEqual(@as(usize, 1), tier.entryCount());
    try t.expectEqual(@as(u64, 4096), tier.entries.items[0].bytes);
    try t.expectEqual(@as(u64, 4096), tier.total_bytes);
}

test "proof(DiskRestoreLedger.clear_during_restore, poison_bypass): invalidateAll and dropPoisonedEntries spare restoring and pinned entries" {
    // proof/prefix-cooler/DiskRestoreLedger.lean: clear_during_restore, poison_bypass
    const t = std.testing;
    var tmp = t.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    var tier = try util.growTier(t.io, try util.tmpRoot(&tmp, t.io, &buf), "clear-poison-guard", false, false);
    defer tier.deinit();

    try tier.entries.append(t.allocator, .{
        .id = 7,
        .tokens = &.{},
        .kv_len = 512,
        .has_tools = false,
        .quant = .dense,
        .bytes = 0,
        .chunk_bytes = &.{},
        .ssm_positions = &.{},
        .ssm_bytes = &.{},
        .last_used = 1,
    });
    try tier.entries.append(t.allocator, .{
        .id = 8,
        .tokens = &.{},
        .kv_len = 512,
        .has_tools = false,
        .quant = .dense,
        .bytes = 0,
        .chunk_bytes = &.{},
        .ssm_positions = &.{},
        .ssm_bytes = &.{},
        .last_used = 2,
    });
    tier.restoring = .{ .id = 7, .pos = 512 };
    tier.invalidateAll();
    try t.expectEqual(@as(usize, 1), tier.entryCount());
    try t.expectEqual(@as(u64, 7), tier.entries.items[0].id);

    var store = try kv_store.Store.open(t.allocator, tier.root, .{ .page_bytes = 4096, .layers = 1, .max_pages = 1 });
    defer store.close();
    try tier.entries.append(t.allocator, .{
        .id = 9,
        .tokens = &.{},
        .kv_len = 512,
        .has_tools = false,
        .quant = .dense,
        .bytes = 0,
        .chunk_bytes = &.{},
        .ssm_positions = &.{},
        .ssm_bytes = &.{},
        .last_used = 3,
    });
    const delta = try store.createDelta(0, 9, null, 0);
    defer delta.destroy();
    _ = try delta.seal(9);
    try tier.adoptSealedKvp(9, null, 0, 0);
    try tier.pinKvpEntry(9);
    _ = tier.poisonAll("unattributed-test");

    tier.dropPoisonedEntries();
    try t.expectEqual(@as(usize, 2), tier.entryCount());

    tier.restoring = null;
    tier.dropPoisonedEntries();
    try t.expectEqual(@as(usize, 1), tier.entryCount());
    try t.expectEqual(@as(u64, 9), tier.entries.items[0].id);

    tier.unpinKvpEntry(9);
    tier.dropPoisonedEntries();
    try t.expectEqual(@as(usize, 0), tier.entryCount());
    try t.expectEqual(@as(u64, 0), tier.kvp_live_bytes);
}

test "proof(DiskRestoreLedger.last_owner_retry): worker final unpin triggers deferred budget retry on next owner unpin" {
    // proof/prefix-cooler/DiskRestoreLedger.lean: last_owner_retry
    const t = std.testing;
    var tmp = t.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    var tier = try util.growTier(t.io, try util.tmpRoot(&tmp, t.io, &buf), "worker-retry", false, false);
    defer tier.deinit();

    var store = try kv_store.Store.open(t.allocator, tier.root, .{ .page_bytes = 4096, .layers = 1, .max_pages = 2 });
    defer store.close();
    for ([_]u64{ 1, 2 }) |id| {
        try tier.entries.append(t.allocator, .{
            .id = id,
            .tokens = &.{},
            .kv_len = 128,
            .has_tools = false,
            .quant = .dense,
            .bytes = 0,
            .chunk_bytes = &.{},
            .ssm_positions = &.{},
            .ssm_bytes = &.{},
            .last_used = id,
        });
        const delta = try store.createDelta(0, @intCast(id), null, 0);
        defer delta.destroy();
        _ = try delta.seal(id);
        try tier.adoptSealedKvp(id, null, 0, 0);
    }
    const one_kvp = tier.entries.items[0].kvp_bytes;
    tier.max_bytes = one_kvp;
    try tier.pinKvpEntry(1);
    try tier.pinKvpEntry(2);
    try tier.pinKvpEntry(2);
    tier.enforceBudget();
    try t.expect(tier.budget_deferred);
    try t.expectEqual(@as(usize, 2), tier.entryCount());

    const worker = try std.Thread.spawn(.{}, @TypeOf(tier).unpinKvpEntry, .{ &tier, @as(u64, 1) });
    worker.join();
    try t.expect(tier.budget_deferred);
    try t.expect(!tier.isKvpPinned(1));
    try t.expect(tier.kvp_pins.worker_unpinned.load(.acquire));
    try t.expectEqual(@as(usize, 2), tier.entryCount());

    tier.unpinKvpEntry(2);
    try t.expect(!tier.kvp_pins.worker_unpinned.load(.acquire));
    try t.expect(!tier.budget_deferred);
    try t.expectEqual(@as(usize, 1), tier.entryCount());
    try t.expectEqual(@as(u64, 2), tier.entries.items[0].id);

    tier.unpinKvpEntry(2);
}

test "enforceBudget sets budget_deferred when returning early on pending writes" {
    const t = std.testing;
    const EntryPath = @import("kv_disk_index.zig").EntryPath;
    var tmp = t.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var pbuf: [512]u8 = undefined;
    var tier = try util.growTier(t.io, try util.tmpRoot(&tmp, t.io, &pbuf), "pending-defer", false, false);
    defer tier.deinit();
    try tier.entries.append(t.allocator, .{
        .id = 7,
        .tokens = &.{},
        .kv_len = 0,
        .has_tools = false,
        .quant = .dense,
        .bytes = 4096,
        .chunk_bytes = &.{},
        .ssm_positions = &.{},
        .ssm_bytes = &.{},
        .last_used = 1,
    });
    tier.total_bytes = 4096;
    tier.max_bytes = 1;
    var writer = @import("kv_disk_writer.zig").Writer.init(t.allocator, t.io);
    defer writer.deinit();
    const ep = try EntryPath.init(tier.root, 7);
    writer.inflight_path = ep.dirSlash();
    writer.inflight_bytes = 4096;
    defer {
        writer.inflight_path = null;
        writer.inflight_bytes = 0;
    }
    tier.writer = &writer;
    defer tier.writer = null;
    tier.enforceBudget();
    try t.expect(tier.budget_deferred);
    try t.expectEqual(@as(usize, 1), tier.entryCount());
}

test "selectStoreTarget skips extend_idx for pinned or base .kvp sidecars" {
    const t = std.testing;
    var tmp = t.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var pbuf: [512]u8 = undefined;
    var tier = try util.growTier(t.io, try util.tmpRoot(&tmp, t.io, &pbuf), "kvp-no-extend", false, false);
    defer tier.deinit();

    const toks1 = try t.allocator.dupe(u32, &.{ 1, 2, 3, 4 });
    const toks2 = try t.allocator.dupe(u32, &.{ 1, 2, 3, 4, 5, 6 });
    defer t.allocator.free(toks2);
    try tier.entries.append(t.allocator, .{
        .id = 1,
        .tokens = toks1,
        .kv_len = 4,
        .has_tools = false,
        .quant = .dense,
        .bytes = 0,
        .chunk_bytes = &.{},
        .ssm_positions = &.{},
        .ssm_bytes = &.{},
        .last_used = 1,
        .kvp_bytes = 4096,
    });
    const tgt_open = tier.selectStoreTarget(toks2, 6, false, .dense, .{ .key = 0, .start = null }, null, null, &.{});
    try t.expectEqual(@as(?usize, 0), tgt_open.extend_idx);

    try tier.pinKvpEntry(1);
    const tgt_pinned = tier.selectStoreTarget(toks2, 6, false, .dense, .{ .key = 0, .start = null }, null, null, &.{});
    try t.expectEqual(@as(?usize, null), tgt_pinned.extend_idx);
    tier.unpinKvpEntry(1);

    {
        const child_toks = try t.allocator.dupe(u32, &.{ 1, 2, 3, 4, 9, 10 });
        errdefer t.allocator.free(child_toks);
        try tier.entries.append(t.allocator, .{
            .id = 2,
            .tokens = child_toks,
            .kv_len = 6,
            .has_tools = false,
            .quant = .dense,
            .bytes = 0,
            .chunk_bytes = &.{},
            .ssm_positions = &.{},
            .ssm_bytes = &.{},
            .last_used = 2,
            .kvp_bytes = 4096,
            .kvp_base = 1,
        });
    }
    const tgt_base = tier.selectStoreTarget(toks2, 6, false, .dense, .{ .key = 0, .start = null }, null, null, &.{});
    try t.expectEqual(@as(?usize, null), tgt_base.extend_idx);
}

test "selectStoreTarget does not supersede kvp_required entry missing its .kvp sidecar" {
    const t = std.testing;
    var tmp = t.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var pbuf: [512]u8 = undefined;
    var tier = try util.growTier(t.io, try util.tmpRoot(&tmp, t.io, &pbuf), "kvp-req-retry", false, false);
    defer tier.deinit();
    tier.kvp_required = true;

    const toks = try t.allocator.dupe(u32, &.{ 10, 20, 30, 40 });
    try tier.entries.append(t.allocator, .{
        .id = 9,
        .tokens = toks,
        .kv_len = 4,
        .has_tools = false,
        .quant = .dense,
        .bytes = 0,
        .chunk_bytes = &.{},
        .ssm_positions = &.{},
        .ssm_bytes = &.{},
        .last_used = 1,
        .kvp_bytes = 0,
    });
    const tgt = tier.selectStoreTarget(toks, 4, false, .dense, .{ .key = 0, .start = null }, null, null, &.{});
    try t.expect(!tgt.superseded);
    try t.expectEqual(@as(?usize, 0), tgt.ssm_only_idx);

    tier.entries.items[0].kvp_bytes = 4096;
    const tgt_ok = tier.selectStoreTarget(toks, 4, false, .dense, .{ .key = 0, .start = null }, null, null, &.{});
    try t.expect(tgt_ok.superseded);
}

test "refreshDiskBudget enforces deferred sole over-budget entry even when space probe returns null" {
    const t = std.testing;
    const EntryPath = @import("kv_disk_index.zig").EntryPath;
    const disk_placement = @import("disk_placement.zig");
    const NullProbe = struct {
        fn probe(_: []const u8) ?disk_placement.VolumeSpace {
            return null;
        }
    };
    var tmp = t.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var pbuf: [512]u8 = undefined;
    var tier = try util.growTier(t.io, try util.tmpRoot(&tmp, t.io, &pbuf), "defer-drain", false, false);
    defer tier.deinit();
    tier.space_probe = NullProbe.probe;
    tier.max_bytes = 1;
    tier.total_bytes = 4096;
    try tier.entries.append(t.allocator, .{
        .id = 11,
        .tokens = &.{},
        .kv_len = 0,
        .has_tools = false,
        .quant = .dense,
        .bytes = 4096,
        .chunk_bytes = &.{},
        .ssm_positions = &.{},
        .ssm_bytes = &.{},
        .last_used = 1,
    });
    var ep = try EntryPath.init(tier.root, 11);
    try tier.fs.mkdirp(ep.dir());
    const payload: [4096]u8 = @splat(0xAB);
    try tier.fs.writeInPlace(try ep.chunk(0), &payload, .kv);

    var writer = @import("kv_disk_writer.zig").Writer.init(t.allocator, t.io);
    defer writer.deinit();
    writer.inflight_path = ep.dirSlash();
    writer.inflight_bytes = 4096;
    defer {
        writer.inflight_path = null;
        writer.inflight_bytes = 0;
    }
    tier.writer = &writer;
    defer tier.writer = null;
    tier.enforceBudget();
    try t.expect(tier.budget_deferred);
    try t.expectEqual(@as(usize, 1), tier.entryCount());

    writer.inflight_path = null;
    writer.inflight_bytes = 0;
    try t.expect(tier.refreshDiskBudgetIfDue());
    try t.expect(!tier.budget_deferred);
    try t.expectEqual(@as(usize, 0), tier.entryCount());
}
