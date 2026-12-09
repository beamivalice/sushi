//! Host-tier unit tests for the flat CAS blob store (`src/prefix/store.zig`).

const std = @import("std");
const testing = std.testing;
const sut = @import("store.zig");

const Store = sut.Store;
const Segment = sut.Segment;
const OwnedPayload = sut.OwnedPayload;
const Dir = std.Io.Dir;
const ta = testing.allocator;
const tio = testing.io;

fn tmpRoot(tmp: *testing.TmpDir, buf: *[512]u8) ![]const u8 {
    return buf[0..try tmp.dir.realPath(tio, buf)];
}

fn fillPattern(buf: []u8, seed: u8) void {
    for (buf, 0..) |*b, i| b.* = @truncate(i *% 131 +% seed);
}

fn countPacks(root: []const u8) !usize {
    var pb: [600]u8 = undefined;
    var d = Dir.openDirAbsolute(tio, try std.fmt.bufPrint(&pb, "{s}/v/packs", .{root}), .{ .iterate = true }) catch return 0;
    defer d.close(tio);
    var n: usize = 0;
    var it = d.iterate();
    while (try it.next(tio)) |e| {
        if (e.kind == .file and std.mem.endsWith(u8, e.name, ".pack")) n += 1;
    }
    return n;
}

fn packAllocatedBytes(root: []const u8, id: u32) !u64 {
    var pb: [600]u8 = undefined;
    const p = try std.fmt.bufPrintSentinel(&pb, "{s}/v/packs/{d}.pack", .{ root, id }, 0);
    var st: std.c.Stat = undefined;
    if (std.c.stat(p, &st) != 0) return error.FileNotFound;
    return @as(u64, @intCast(st.blocks)) * 512;
}

fn makeOwnedSegs(a: std.mem.Allocator, kind: sut.Kind, slices: []const []const u8) !OwnedPayload {
    const segs = try a.alloc(Segment, slices.len);
    var made: usize = 0;
    errdefer {
        for (segs[0..made]) |s| a.free(s.bytes);
        a.free(segs);
    }
    for (slices, segs) |src, *dst| {
        dst.* = .{ .bytes = try a.dupe(u8, src) };
        made += 1;
    }
    return .{ .kind = kind, .segments = segs };
}

test "prefix/store: flat namespace CRUD, path validation, and payload tag round-trip" {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const root = try tmpRoot(&tmp, &buf);

    const s = try Store.open(ta, tio, root, .{});
    defer s.close();

    // Path validation: dot components, NUL, and depth > 2 are rejected.
    try testing.expectError(error.InvalidPath, s.mkdirp(".."));
    try testing.expectError(error.InvalidPath, s.mkdirp("."));
    try testing.expectError(error.InvalidPath, s.mkdirp("e1/sub"));
    try testing.expectError(error.InvalidPath, s.writeBytes("e1/sub/deep", .meta, "x"));
    try testing.expectError(error.InvalidPath, s.writeBytes("e1/bad\x00name", .meta, "x"));

    // Namespace creation & exclusivity.
    try s.mkdirExclusive("e1");
    try testing.expectError(error.PathAlreadyExists, s.mkdirExclusive("e1"));
    try s.mkdirp("e1"); // idempotent
    try testing.expect(s.stat("e1").?.is_dir);

    // Tagged segments round-trip through readPayload and readBytes.
    const segs = [_]Segment{
        .{ .bytes = "alpha", .tensor = 3, .group = 7 },
        .{ .bytes = "beta1234", .tensor = 3, .group = 8 },
        .{ .bytes = "hdr", .tensor = sut.UNTAGGED, .group = sut.UNTAGGED },
    };
    const sz = try s.create("e1/chunk.safetensors", .{ .kind = .kv, .segments = &segs });
    try testing.expectEqual(@as(u64, 5 + 8 + 3), sz);
    try testing.expectError(error.PathAlreadyExists, s.create("e1/chunk.safetensors", .{ .kind = .kv, .segments = &segs }));

    const raw = try s.readBytes(ta, "e1/chunk.safetensors");
    defer ta.free(raw);
    try testing.expectEqualStrings("alphabeta1234hdr", raw);

    const payload = try s.readPayload(ta, "e1/chunk.safetensors");
    defer payload.deinit(ta);
    try testing.expectEqual(sut.Kind.kv, payload.kind);
    try testing.expectEqual(@as(usize, 3), payload.segments.len);
    try testing.expectEqual(@as(u32, 3), payload.segments[0].tensor);
    try testing.expectEqual(@as(u32, 7), payload.segments[0].group);
    try testing.expectEqualStrings("alpha", payload.segments[0].bytes);
    try testing.expectEqual(sut.UNTAGGED, payload.segments[2].tensor);

    // Listing root and namespace.
    const root_ents = try s.iterate(ta, "");
    defer Store.freeEntries(ta, root_ents);
    try testing.expectEqual(@as(usize, 1), root_ents.len);
    try testing.expectEqualStrings("e1", root_ents[0].name);
    try testing.expect(root_ents[0].is_dir);

    const e1_ents = try s.iterate(ta, "e1");
    defer Store.freeEntries(ta, e1_ents);
    try testing.expectEqual(@as(usize, 1), e1_ents.len);
    try testing.expectEqualStrings("chunk.safetensors", e1_ents[0].name);
    try testing.expect(!e1_ents[0].is_dir);

    // Delete namespace drops blob & pack.
    try s.deleteTree("e1");
    try testing.expect(s.stat("e1") == null);
    try testing.expect(s.stat("e1/chunk.safetensors") == null);
    try testing.expectEqual(@as(usize, 0), try countPacks(root));
}

test "prefix/store: CAS refcount zero-copy sharing across namespaces survives replace, delete, compaction and reopen" {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const root = try tmpRoot(&tmp, &buf);

    var data_a: [16384]u8 = undefined;
    fillPattern(&data_a, 11);
    var data_b: [16384]u8 = undefined;
    fillPattern(&data_b, 99);

    var shared_ino: u64 = 0;
    {
        const s = try Store.open(ta, tio, root, .{});
        defer s.close();
        try s.mkdirp("e1");
        try s.mkdirp("e2");
        try s.writeBytes("e1/c0.safetensors", .kv, &data_a);
        const st1 = s.stat("e1/c0.safetensors").?;
        try testing.expectEqual(@as(u32, 1), st1.nlink);
        shared_ino = st1.ino;

        const data_before = s.stats(.kv).data_bytes;
        const logical_before = s.logicalBytes();

        // Zero-copy share into e2: same blob id, refcount == 2, zero new data bytes, logical counted once.
        try s.share("e1/c0.safetensors", "e2/c0.safetensors");
        const st2 = s.stat("e2/c0.safetensors").?;
        try testing.expectEqual(shared_ino, st2.ino);
        try testing.expectEqual(@as(u32, 2), st2.nlink);
        try testing.expectEqual(@as(u32, 2), s.stat("e1/c0.safetensors").?.nlink);
        try testing.expectEqual(data_before, s.stats(.kv).data_bytes);
        try testing.expectEqual(logical_before, s.logicalBytes());

        // Identical bytes put separately dedup pack blocks, but have distinct blob id & nlink == 1.
        try s.writeBytes("e1/c1.safetensors", .kv, &data_a);
        try testing.expectEqual(data_before, s.stats(.kv).data_bytes);
        try testing.expectEqual(@as(u32, 1), s.stat("e1/c1.safetensors").?.nlink);
        try testing.expect(s.stat("e1/c1.safetensors").?.ino != shared_ino);

        try s.compact();
    }

    // Reopen after compaction: shared refcount and blob identity survive intact.
    {
        const s = try Store.open(ta, tio, root, .{});
        defer s.close();
        const st1 = s.stat("e1/c0.safetensors").?;
        const st2 = s.stat("e2/c0.safetensors").?;
        try testing.expectEqual(shared_ino, st1.ino);
        try testing.expectEqual(shared_ino, st2.ino);
        try testing.expectEqual(@as(u32, 2), st1.nlink);
        try testing.expectEqual(@as(u32, 2), st2.nlink);

        // Replacing e1/c0 must allocate a fresh blob and leave e2/c0 untouched with nlink == 1.
        try s.writeBytes("e1/c0.safetensors", .kv, &data_b);
        try testing.expect(s.stat("e1/c0.safetensors").?.ino != shared_ino);
        try testing.expectEqual(@as(u32, 1), s.stat("e1/c0.safetensors").?.nlink);
        try testing.expectEqual(shared_ino, s.stat("e2/c0.safetensors").?.ino);
        try testing.expectEqual(@as(u32, 1), s.stat("e2/c0.safetensors").?.nlink);

        const got_e2 = try s.readBytes(ta, "e2/c0.safetensors");
        defer ta.free(got_e2);
        try testing.expectEqualSlices(u8, &data_a, got_e2);

        const got_e1 = try s.readBytes(ta, "e1/c0.safetensors");
        defer ta.free(got_e1);
        try testing.expectEqualSlices(u8, &data_b, got_e1);

        // Deleting both namespaces frees every pack.
        try s.deleteTree("e1");
        try s.deleteTree("e2");
        try testing.expectEqual(@as(usize, 0), try countPacks(root));
        try testing.expectEqual(@as(u64, 0), s.logicalBytes());
    }
}

test "prefix/store: incremental writeAt deduplicates unchanged 16 KiB blocks and handles truncation" {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const root = try tmpRoot(&tmp, &buf);

    const s = try Store.open(ta, tio, root, .{});
    defer s.close();
    try s.mkdirp("e1");

    var full: [sut.BYTE_BLOCK * 3 + 500]u8 = undefined;
    fillPattern(&full, 7);

    // Append in 4 KiB steps; full 16 KiB blocks should only be stored once as they complete.
    var pos: usize = 0;
    while (pos < full.len) {
        const step = @min(4096, full.len - pos);
        try s.writeAt("e1/tokens.bin", pos == 0, pos, full[pos .. pos + step], pos + step);
        pos += step;
    }
    const got = try s.readBytes(ta, "e1/tokens.bin");
    defer ta.free(got);
    try testing.expectEqualSlices(u8, &full, got);

    // Appending 100 bytes past the end should NOT re-store the first 3 full 16 KiB blocks.
    const data_before = s.stats(.meta).data_bytes;
    var tail: [100]u8 = undefined;
    fillPattern(&tail, 55);
    try s.writeAt("e1/tokens.bin", false, full.len, &tail, full.len + tail.len);
    const added = s.stats(.meta).data_bytes - data_before;
    try testing.expectEqual(@as(u64, 600), added);

    // Truncate back to 20000 bytes.
    try s.writeAt("e1/tokens.bin", false, 0, &.{}, 20000);
    const trunc = try s.readBytes(ta, "e1/tokens.bin");
    defer ta.free(trunc);
    try testing.expectEqualSlices(u8, full[0..20000], trunc);
}

test "prefix/store: multi-part async ticket pipeline lands atomically and aborts cleanly at every step" {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const root = try tmpRoot(&tmp, &buf);

    const s = try Store.open(ta, tio, root, .{});
    defer s.close();
    try s.mkdirp("e1");

    // Multi-part landing: invisible until publishTicket.
    const p1 = try makeOwnedSegs(ta, .kv, &.{ "part1-", "part2-" });
    const t = try s.hold("e1/c0.safetensors", .replace, p1);
    const p2 = try makeOwnedSegs(ta, .kv, &.{"part3"});
    try testing.expectEqual(@as(u64, 5), try s.holdPart(t.id, p2));

    // Step part 1.
    try s.hashBlocks(t.id);
    _ = try s.appendBlocks(t.id);
    try s.fillBlocks(t.id);
    try testing.expect(s.stat("e1/c0.safetensors") == null);

    // Step part 2.
    try s.hashBlocks(t.id);
    _ = try s.appendBlocks(t.id);
    try s.fillBlocks(t.id);
    try testing.expect(s.stat("e1/c0.safetensors") == null);

    // Journal + publish.
    _ = try s.journalRecord(t.id);
    s.publishTicket(t.id);
    const got = try s.readBytes(ta, "e1/c0.safetensors");
    defer ta.free(got);
    try testing.expectEqualStrings("part1-part2-part3", got);

    // Abort at each step (0: after hold, 1: after hash, 2: after append, 3: after fill).
    for (0..4) |stage| {
        const pay = try makeOwnedSegs(ta, .ssm, &.{"aborted-payload"});
        const tk = try s.hold("e1/never.safetensors", .create, pay);
        if (stage >= 1) try s.hashBlocks(tk.id);
        if (stage >= 2) _ = try s.appendBlocks(tk.id);
        if (stage >= 3) try s.fillBlocks(tk.id);
        s.abortTicket(tk.id);
        try testing.expect(s.stat("e1/never.safetensors") == null);
    }
    // holdPart on an aborted ticket returns 0 and frees payload.
    const extra = try makeOwnedSegs(ta, .ssm, &.{"late"});
    try testing.expectEqual(@as(u64, 0), try s.holdPart(999999, extra));
}

test "prefix/store: F_PUNCHHOLE reclaims dead extents, coalesces adjacent dead runs, and survives partial reclaim crash" {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const root = try tmpRoot(&tmp, &buf);

    var b1: [10000]u8 = undefined;
    var b2: [10000]u8 = undefined;
    var b3: [10000]u8 = undefined;
    var b4: [10000]u8 = undefined;
    fillPattern(&b1, 1);
    fillPattern(&b2, 2);
    fillPattern(&b3, 3);
    fillPattern(&b4, 4);

    {
        const s = try Store.open(ta, tio, root, .{});
        defer s.close();
        try s.mkdirp("e1");
        try s.writeBytes("e1/k1", .kv, &b1);
        try s.writeBytes("e1/k2", .kv, &b2);
        try s.writeBytes("e1/k3", .kv, &b3);
        try s.writeBytes("e1/k4", .kv, &b4);

        const alloc_before = try packAllocatedBytes(root, 0);
        // Delete k2 then k3: their dead runs meet at byte 20000 and share a 4 KiB page!
        try s.delete("e1/k2");
        try s.delete("e1/k3");
        try s.testCheckDeadRuns();

        // Simulate partial reclaim (punch 1 hole, then crash before the rest).
        s.punch_limit = 1;
        const first_freed = s.reclaim();
        if (!s.holes_refused) {
            try testing.expect(first_freed > 0);
        }
        s.punch_limit = null;
        const rest_freed = s.reclaim();
        if (!s.holes_refused) {
            const alloc_after = try packAllocatedBytes(root, 0);
            try testing.expect(alloc_after < alloc_before);
            try testing.expect(first_freed + rest_freed >= 16384);
        }
        try s.testCheckDeadRuns();

        // Live neighbors k1 and k4 still read back bit-exact.
        const g1 = try s.readBytes(ta, "e1/k1");
        defer ta.free(g1);
        try testing.expectEqualSlices(u8, &b1, g1);
        const g4 = try s.readBytes(ta, "e1/k4");
        defer ta.free(g4);
        try testing.expectEqualSlices(u8, &b4, g4);

        try s.compact();
    }

    // Reopen: markGaps detects dead runs across the pack and dead runs remain consistent.
    {
        const s = try Store.open(ta, tio, root, .{});
        defer s.close();
        try s.testCheckDeadRuns();
        _ = s.reclaim();
        const g1 = try s.readBytes(ta, "e1/k1");
        defer ta.free(g1);
        try testing.expectEqualSlices(u8, &b1, g1);
        const g4 = try s.readBytes(ta, "e1/k4");
        defer ta.free(g4);
        try testing.expectEqualSlices(u8, &b4, g4);
    }
}

test "prefix/store: F_FULLFSYNC durable mode works on APFS and isFullFsyncUnsupported does not mask real I/O errors" {
    try testing.expect(sut.isFullFsyncUnsupported(@backingInt(std.c.E.OPNOTSUPP)));
    try testing.expect(sut.isFullFsyncUnsupported(@backingInt(std.c.E.INVAL)));
    try testing.expect(sut.isFullFsyncUnsupported(@backingInt(std.c.E.NOTTY)));
    if (comptime @hasField(std.c.E, "NOTSUP")) {
        try testing.expect(sut.isFullFsyncUnsupported(@backingInt(std.c.E.NOTSUP)));
    }
    try testing.expect(!sut.isFullFsyncUnsupported(@backingInt(std.c.E.IO)));
    try testing.expect(!sut.isFullFsyncUnsupported(@backingInt(std.c.E.BADF)));

    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const root = try tmpRoot(&tmp, &buf);

    {
        const s = try Store.open(ta, tio, root, .{ .sync_journal = true });
        defer s.close();
        try s.mkdirp("e1");
        try s.writeBytes("e1/meta.json", .meta, "{\"durable\":true}");
        try s.compact();
        try s.writeBytes("e1/tokens.bin", .meta, "12345678");
    }
    {
        const s = try Store.open(ta, tio, root, .{ .sync_journal = true });
        defer s.close();
        const m = try s.readBytes(ta, "e1/meta.json");
        defer ta.free(m);
        try testing.expectEqualStrings("{\"durable\":true}", m);
        const t = try s.readBytes(ta, "e1/tokens.bin");
        defer ta.free(t);
        try testing.expectEqualStrings("12345678", t);
    }
}

test "prefix/store: legacy pre-1.10.0 POSIX-VFS directory and mismatched format versions cleanly reset" {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const root = try tmpRoot(&tmp, &buf);

    // Seed a synthetic pre-1.10.0 POSIX-VFS layout (journal + snapshot + pack, NO format file).
    try tmp.dir.createDirPath(tio, "v/packs");
    try tmp.dir.writeFile(tio, .{ .sub_path = "v/journal", .data = "legacy-posix-vfs-journal-bytes" });
    try tmp.dir.writeFile(tio, .{ .sub_path = "v/snapshot", .data = "legacy-posix-vfs-snapshot-bytes" });
    try tmp.dir.writeFile(tio, .{ .sub_path = "v/packs/0.pack", .data = "legacy-pack-data" });

    // Read-only open must report format_reset without deleting or mutating legacy files!
    {
        const ro = try Store.open(ta, tio, root, .{ .read_only = true });
        defer ro.close();
        try testing.expect(ro.recovered.format_reset);
        const ents = try ro.iterate(ta, "");
        defer Store.freeEntries(ta, ents);
        try testing.expectEqual(@as(usize, 0), ents.len);
        // Legacy files untouched.
        try testing.expectEqual(@as(usize, 1), try countPacks(root));
    }

    // Writable open cleanly resets legacy directory and writes v2 format header.
    {
        const rw = try Store.open(ta, tio, root, .{});
        defer rw.close();
        try testing.expect(rw.recovered.format_reset);
        try testing.expectEqual(@as(usize, 0), try countPacks(root));
        const fmt = try tmp.dir.readFileAlloc(tio, "v/format", ta, .limited(64));
        defer ta.free(fmt);
        try testing.expectEqual(@as(usize, sut.FORMAT_HEADER_BYTES), fmt.len);
        try testing.expectEqualStrings(&sut.FORMAT_MAGIC, fmt[0..8]);
        try testing.expectEqual(sut.FORMAT_VERSION, std.mem.readInt(u32, fmt[8..12], .little));

        // Immediately usable after reset.
        try rw.mkdirp("e1");
        try rw.writeBytes("e1/meta.json", .meta, "{}");
    }

    // Subsequent open sees valid v2 format (format_reset == false) and preserves data.
    {
        const s = try Store.open(ta, tio, root, .{});
        defer s.close();
        try testing.expect(!s.recovered.format_reset);
        const m = try s.readBytes(ta, "e1/meta.json");
        defer ta.free(m);
        try testing.expectEqualStrings("{}", m);
    }

    // Corrupt/future version header also resets cleanly.
    var bad_hdr: [12]u8 = undefined;
    @memcpy(bad_hdr[0..8], &sut.FORMAT_MAGIC);
    std.mem.writeInt(u32, bad_hdr[8..12], sut.FORMAT_VERSION + 7, .little);
    try tmp.dir.writeFile(tio, .{ .sub_path = "v/format", .data = &bad_hdr });

    {
        const s = try Store.open(ta, tio, root, .{});
        defer s.close();
        try testing.expect(s.recovered.format_reset);
        try testing.expect(s.stat("e1/meta.json") == null);
    }
}

test "prefix/store: crash recovery handles torn journal, flipped journal byte, stray/tail pack bytes, corrupt snapshot, and pack bit-rot" {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const root = try tmpRoot(&tmp, &buf);

    var d1: [4096]u8 = undefined;
    var d2: [4096]u8 = undefined;
    fillPattern(&d1, 21);
    fillPattern(&d2, 42);

    {
        const s = try Store.open(ta, tio, root, .{});
        defer s.close();
        try s.mkdirp("e1");
        try s.writeBytes("e1/a", .kv, &d1);
        try s.writeBytes("e1/b", .kv, &d2);
    }

    // 1. Append torn journal tail + unreferenced pack tail + stray pack.
    const j_orig = try tmp.dir.readFileAlloc(tio, "v/journal", ta, .limited(1 << 20));
    defer ta.free(j_orig);
    {
        const jf = try tmp.dir.openFile(tio, "v/journal", .{ .mode = .read_write });
        defer jf.close(tio);
        try jf.writePositionalAll(tio, "TORN-TAIL-BYTES", j_orig.len);

        const pf = try tmp.dir.openFile(tio, "v/packs/0.pack", .{ .mode = .read_write });
        defer pf.close(tio);
        const plen = try pf.length(tio);
        try pf.writePositionalAll(tio, "UNREFERENCED-PACK-TAIL", plen);

        try tmp.dir.writeFile(tio, .{ .sub_path = "v/packs/99.pack", .data = "stray-pack" });
    }

    {
        const s = try Store.open(ta, tio, root, .{});
        defer s.close();
        try testing.expect(!s.recovered.format_reset);
        try testing.expectEqual(@as(u64, "TORN-TAIL-BYTES".len), s.recovered.journal_torn_bytes);
        try testing.expectEqual(@as(u64, "UNREFERENCED-PACK-TAIL".len), s.recovered.pack_tail_bytes);
        try testing.expectEqual(@as(usize, 1), try countPacks(root));

        const ga = try s.readBytes(ta, "e1/a");
        defer ta.free(ga);
        try testing.expectEqualSlices(u8, &d1, ga);

        // First read verified block a; second read skips re-hashing.
        const v1 = s.verify_count;
        try testing.expect(v1 >= 1);
        const ga2 = try s.readBytes(ta, "e1/a");
        defer ta.free(ga2);
        try testing.expectEqual(v1, s.verify_count);

        // Flip a byte inside block b on disk and clear verified: b fails with VfsCorrupt while a stays readable.
        const pf = try s.pinFile(ta, "e1/b");
        defer s.unpinFile(ta, pf, &.{});
        try s.testFlipPlacedByte(pf.placed[0]);
        s.testClearVerified();
        try testing.expectError(error.VfsCorrupt, s.readBytes(ta, "e1/b"));
        const ga3 = try s.readBytes(ta, "e1/a");
        defer ta.free(ga3);
        try testing.expectEqualSlices(u8, &d1, ga3);
    }

    // 2. Corrupt snapshot is dropped and reported; store remains usable.
    try tmp.dir.writeFile(tio, .{ .sub_path = "v/snapshot", .data = "corrupt-snapshot" });
    try tmp.dir.writeFile(tio, .{ .sub_path = "v/journal", .data = "" });
    {
        const s = try Store.open(ta, tio, root, .{});
        defer s.close();
        try testing.expect(s.recovered.snapshot_dropped);
        try s.mkdirp("e2");
        try s.writeBytes("e2/ok", .meta, "fresh");
        const ok = try s.readBytes(ta, "e2/ok");
        defer ta.free(ok);
        try testing.expectEqualStrings("fresh", ok);
    }
}

test "prefix/store: failed apply rolls back journal, failed rollback marks store broken (VfsBroken)" {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const root = try tmpRoot(&tmp, &buf);

    const s = try Store.open(ta, tio, root, .{});
    defer s.close();
    try s.mkdirp("e1");
    try s.writeBytes("e1/a", .meta, "hello");

    // Transient apply failure rolls back journal cleanly; store remains healthy.
    const jlen_before = s.journal_len;
    s.fail_apply_once = true;
    try testing.expectError(error.OutOfMemory, s.delete("e1/a"));
    try testing.expectEqual(jlen_before, s.journal_len);
    try testing.expect(!s.isBroken());
    try testing.expect(s.stat("e1/a") != null);

    // Failed apply + failed rollback marks store broken and rejects subsequent mutations.
    s.fail_apply_once = true;
    s.fail_rollback_set_length = true;
    try testing.expectError(error.OutOfMemory, s.delete("e1/a"));
    try testing.expect(s.isBroken());
    try testing.expectError(error.VfsBroken, s.writeBytes("e1/b", .meta, "x"));
    try testing.expectError(error.VfsBroken, s.delete("e1/a"));
    try testing.expectError(error.VfsBroken, s.mkdirp("e2"));
    try testing.expectError(error.VfsBroken, s.share("e1/a", "e1/c"));
    try testing.expectError(error.VfsBroken, s.compact());
}

test "prefix/store: pack rotation keeps open pack descriptors bounded at max_open_packs" {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const root = try tmpRoot(&tmp, &buf);

    const n_packs = sut.max_open_packs + 12;
    {
        const s = try Store.open(ta, tio, root, .{ .pack_limit = 512 });
        defer s.close();
        try s.mkdirp("e1");
        var block: [512]u8 = undefined;
        for (0..n_packs) |i| {
            fillPattern(&block, @truncate(i + 1));
            var kb: [32]u8 = undefined;
            const k = try std.fmt.bufPrint(&kb, "e1/k{d}", .{i});
            try s.writeBytes(k, .kv, &block);
        }
        try testing.expectEqual(n_packs, try countPacks(root));

        // Read every key back and assert open pack slot count never exceeds max_open_packs.
        for (0..n_packs) |i| {
            var kb: [32]u8 = undefined;
            const k = try std.fmt.bufPrint(&kb, "e1/k{d}", .{i});
            const got = try s.readBytes(ta, k);
            defer ta.free(got);
            fillPattern(&block, @truncate(i + 1));
            try testing.expectEqualSlices(u8, &block, got);
        }
        var open_cnt: usize = 0;
        for (0..n_packs) |i| {
            if (s.testPackOpen(@intCast(i))) open_cnt += 1;
        }
        try testing.expect(open_cnt <= sut.max_open_packs);
    }

    // Read-only open reads across all rotated packs and rejects writes.
    {
        const ro = try Store.open(ta, tio, root, .{ .read_only = true });
        defer ro.close();
        var block: [512]u8 = undefined;
        fillPattern(&block, 1);
        const got = try ro.readBytes(ta, "e1/k0");
        defer ta.free(got);
        try testing.expectEqualSlices(u8, &block, got);
        try testing.expectError(error.AccessDenied, ro.writeBytes("e1/k0", .kv, &block));
        try testing.expectError(error.AccessDenied, ro.delete("e1/k0"));
        try testing.expectError(error.AccessDenied, ro.mkdirp("e2"));
    }
}

test "prefix/store: truncated pack is not reused as active and markDead clamps to pack size" {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const root = try tmpRoot(&tmp, &buf);

    var d1: [8192]u8 = undefined;
    fillPattern(&d1, 33);
    {
        const s = try Store.open(ta, tio, root, .{});
        defer s.close();
        try s.mkdirp("e1");
        try s.writeBytes("e1/a", .kv, &d1);
    }
    // Truncate pack 0 to half its size externally (simulating power-loss truncation).
    {
        const pf = try tmp.dir.openFile(tio, "v/packs/0.pack", .{ .mode = .read_write });
        defer pf.close(tio);
        try pf.setLength(tio, 4096);
    }
    {
        const s = try Store.open(ta, tio, root, .{});
        defer s.close();
        // Pack 0 is shorter than its journaled end, so active must NOT point to pack 0.
        try testing.expect(s.active == null);
        // Writing a new blob opens pack 1 instead of colliding with pack 0's offsets.
        var d2: [2048]u8 = undefined;
        fillPattern(&d2, 77);
        try s.writeBytes("e1/b", .kv, &d2);
        try testing.expectEqual(@as(?u32, 1), s.active);
        const got_b = try s.readBytes(ta, "e1/b");
        defer ta.free(got_b);
        try testing.expectEqualSlices(u8, &d2, got_b);
        // Deleting e1/a clamps markDead to truncated pack size without panic/underflow.
        try s.delete("e1/a");
        try testing.expectEqual(@as(usize, 1), try countPacks(root));
    }
}
