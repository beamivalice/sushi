//! Host-tier unit tests for the flat CAS blob store (`src/prefix/store.zig`).

const std = @import("std");
const testing = std.testing;
const sut = @import("store.zig");
const expectError = @import("../test_expect.zig").expectError;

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
    try expectError(error.InvalidPath, s.mkdirp(".."));
    try expectError(error.InvalidPath, s.mkdirp("."));
    try expectError(error.InvalidPath, s.mkdirp("e1/sub"));
    try expectError(error.InvalidPath, s.writeBytes("e1/sub/deep", .meta, "x"));
    try expectError(error.InvalidPath, s.writeBytes("e1/bad\x00name", .meta, "x"));

    // Namespace creation & exclusivity.
    try s.mkdirExclusive("e1");
    try expectError(error.PathAlreadyExists, s.mkdirExclusive("e1"));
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
    try expectError(error.PathAlreadyExists, s.create("e1/chunk.safetensors", .{ .kind = .kv, .segments = &segs }));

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

test "prefix/store: one sorted span pass feeds overlap detection and gap marking" {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const root = try tmpRoot(&tmp, &buf);

    var live: [12288]u8 = undefined;
    fillPattern(&live, 3);
    var gone: [16384]u8 = undefined;
    fillPattern(&gone, 11);
    var tail: [8192]u8 = undefined;
    fillPattern(&tail, 17);

    {
        const s = try Store.open(ta, tio, root, .{});
        defer s.close();
        try s.mkdirp("e1");
        try s.writeBytes("e1/live", .kv, &live);
        try s.writeBytes("e1/gone", .kv, &gone);
        try s.writeBytes("e1/tail", .kv, &tail);
        try s.delete("e1/gone");
        try s.testCheckDeadRuns();
        try s.compact();
    }

    // Reopen: recovery sorts the live block table once; the overlap check accepts this clean pack and
    // `markGaps` re-derives the deleted run from the same cached sorted spans.
    {
        const s = try Store.open(ta, tio, root, .{});
        defer s.close();
        // Snapshot-only reopen: the overlap check's sorted spans are reused by `markGaps`, so one sort total.
        try testing.expectEqual(@as(u32, 1), s.span_sorts);
        try s.testCheckDeadRuns();
        try testing.expect(!s.holes_refused);
        if (!s.holes_refused) {
            try testing.expect(s.reclaim() >= 16384);
        }
        try s.testCheckDeadRuns();
        const g = try s.readBytes(ta, "e1/tail");
        defer ta.free(g);
        try testing.expectEqualSlices(u8, &tail, g);
    }

    // Post-snapshot journal records that add blocks invalidate the cached spans: recovery must re-sort exactly once
    // more inside `markGaps` and still derive identical holes.
    var extra: [8192]u8 = undefined;
    fillPattern(&extra, 29);
    {
        const s = try Store.open(ta, tio, root, .{});
        defer s.close();
        try testing.expectEqual(@as(u32, 1), s.span_sorts);
        try s.writeBytes("e1/extra", .kv, &extra);
    }
    {
        const s = try Store.open(ta, tio, root, .{});
        defer s.close();
        try testing.expectEqual(@as(u32, 2), s.span_sorts);
        try s.testCheckDeadRuns();
        try testing.expect(!s.holes_refused);
        const g = try s.readBytes(ta, "e1/extra");
        defer ta.free(g);
        try testing.expectEqualSlices(u8, &extra, g);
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
        try expectError(error.VfsCorrupt, s.readBytes(ta, "e1/b"));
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
    try expectError(error.OutOfMemory, s.delete("e1/a"));
    try testing.expectEqual(jlen_before, s.journal_len);
    try testing.expect(!s.isBroken());
    try testing.expect(s.stat("e1/a") != null);

    // Failed apply + failed rollback marks store broken and rejects subsequent mutations.
    s.fail_apply_once = true;
    s.fail_rollback_set_length = true;
    try expectError(error.OutOfMemory, s.delete("e1/a"));
    try testing.expect(s.isBroken());
    try expectError(error.VfsBroken, s.writeBytes("e1/b", .meta, "x"));
    try expectError(error.VfsBroken, s.delete("e1/a"));
    try expectError(error.VfsBroken, s.mkdirp("e2"));
    try expectError(error.VfsBroken, s.share("e1/a", "e1/c"));
    try expectError(error.VfsBroken, s.compact());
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
        try expectError(error.AccessDenied, ro.writeBytes("e1/k0", .kv, &block));
        try expectError(error.AccessDenied, ro.delete("e1/k0"));
        try expectError(error.AccessDenied, ro.mkdirp("e2"));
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

fn appendTestFrame(out: *std.ArrayList(u8), a: std.mem.Allocator, payload: []const u8) !void {
    const xxh3 = @import("../xxh3.zig");
    var head: [12]u8 = undefined;
    std.mem.writeInt(u32, head[0..4], @intCast(payload.len), .little);
    std.mem.writeInt(u64, head[4..12], xxh3.hash(payload), .little);
    try out.appendSlice(a, &head);
    try out.appendSlice(a, payload);
}

fn encodeTestStatePayload(out: *std.ArrayList(u8), a: std.mem.Allocator, seq: u64, next_id: u64, last_mtime: i64, last_seq: u64) !void {
    try out.append(a, 7); // Tag.state
    var b8: [8]u8 = undefined;
    std.mem.writeInt(u64, &b8, seq, .little);
    try out.appendSlice(a, &b8);
    std.mem.writeInt(u64, &b8, next_id, .little);
    try out.appendSlice(a, &b8);
    std.mem.writeInt(i64, &b8, last_mtime, .little);
    try out.appendSlice(a, &b8);
    std.mem.writeInt(u64, &b8, last_seq, .little);
    try out.appendSlice(a, &b8);
}

fn encodeTestCreateNsPayload(out: *std.ArrayList(u8), a: std.mem.Allocator, seq: u64, ns: []const u8) !void {
    try out.append(a, 1); // Tag.create_ns
    var b8: [8]u8 = undefined;
    std.mem.writeInt(u64, &b8, seq, .little);
    try out.appendSlice(a, &b8);
    var b2: [2]u8 = undefined;
    std.mem.writeInt(u16, &b2, @intCast(ns.len), .little);
    try out.appendSlice(a, &b2);
    try out.appendSlice(a, ns);
}

fn encodeTestPutSingleRefPayload(
    out: *std.ArrayList(u8),
    a: std.mem.Allocator,
    seq: u64,
    ns: []const u8,
    key: []const u8,
    blob_id: u64,
    xxh: u64,
    wy: u64,
    pack: u32,
    off: u32,
    len: u32,
) !void {
    try out.append(a, 2); // Tag.put
    var b8: [8]u8 = undefined;
    var b4: [4]u8 = undefined;
    var b2: [2]u8 = undefined;
    std.mem.writeInt(u64, &b8, seq, .little);
    try out.appendSlice(a, &b8);
    std.mem.writeInt(u16, &b2, @intCast(ns.len), .little);
    try out.appendSlice(a, &b2);
    try out.appendSlice(a, ns);
    std.mem.writeInt(u16, &b2, @intCast(key.len), .little);
    try out.appendSlice(a, &b2);
    try out.appendSlice(a, key);
    std.mem.writeInt(u64, &b8, blob_id, .little);
    try out.appendSlice(a, &b8);
    std.mem.writeInt(i64, &b8, 100, .little);
    try out.appendSlice(a, &b8);
    try out.append(a, 0); // Kind.kv
    std.mem.writeInt(u32, &b4, 0, .little); // keep
    try out.appendSlice(a, &b4);
    std.mem.writeInt(u32, &b4, 1, .little); // n refs
    try out.appendSlice(a, &b4);
    std.mem.writeInt(u64, &b8, xxh, .little);
    try out.appendSlice(a, &b8);
    std.mem.writeInt(u64, &b8, wy, .little);
    try out.appendSlice(a, &b8);
    std.mem.writeInt(u32, &b4, pack, .little);
    try out.appendSlice(a, &b4);
    std.mem.writeInt(u32, &b4, off, .little);
    try out.appendSlice(a, &b4);
    std.mem.writeInt(u32, &b4, len, .little);
    try out.appendSlice(a, &b4);
    try out.append(a, 0); // Kind.kv
    std.mem.writeInt(u32, &b4, sut.UNTAGGED, .little);
    try out.appendSlice(a, &b4);
    std.mem.writeInt(u32, &b4, sut.UNTAGGED, .little);
    try out.appendSlice(a, &b4);
}

test "prefix/store: read-only open with snapshot and missing journal attaches packs and reads bit-exact" {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const root = try tmpRoot(&tmp, &buf);

    var data: [8192]u8 = undefined;
    fillPattern(&data, 63);
    {
        const s = try Store.open(ta, tio, root, .{});
        defer s.close();
        try s.mkdirp("e1");
        try s.writeBytes("e1/blob", .kv, &data);
        try s.compact();
    }
    // Remove journal completely so only format + snapshot + packs/0.pack remain.
    try tmp.dir.deleteFile(tio, "v/journal");

    {
        const ro = try Store.open(ta, tio, root, .{ .read_only = true });
        defer ro.close();
        const got = try ro.readBytes(ta, "e1/blob");
        defer ta.free(got);
        try testing.expectEqualSlices(u8, &data, got);
    }
}

test "prefix/store: legacy reset refuses symlinked v and v/packs without touching outside directory" {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, &buf);

    // Create an outside directory with a sentinel file.
    try tmp.dir.createDirPath(tio, "outside");
    try tmp.dir.writeFile(tio, .{ .sub_path = "outside/keep.pack", .data = "do-not-delete" });
    var out_buf: [600]u8 = undefined;
    const outside_abs = try std.fmt.bufPrint(&out_buf, "{s}/outside", .{base});

    // Case 1: <root1>/v/packs is a symlink to outside, with a legacy journal present.
    try tmp.dir.createDirPath(tio, "root1/v");
    try tmp.dir.writeFile(tio, .{ .sub_path = "root1/v/journal", .data = "legacy" });
    try tmp.dir.symLink(tio, outside_abs, "root1/v/packs", .{ .is_directory = true });
    var r1_buf: [600]u8 = undefined;
    const root1 = try std.fmt.bufPrint(&r1_buf, "{s}/root1", .{base});
    if (Store.open(ta, tio, root1, .{})) |s| {
        s.close();
        return error.TestUnexpectedResult;
    } else |err| {
        try testing.expect(err == error.NotDir or err == error.SymLinkLoop);
    }
    const keep1 = try tmp.dir.readFileAlloc(tio, "outside/keep.pack", ta, .limited(64));
    defer ta.free(keep1);
    try testing.expectEqualStrings("do-not-delete", keep1);

    // Case 2: <root2>/v itself is a symlink to outside.
    try tmp.dir.createDirPath(tio, "root2");
    try tmp.dir.symLink(tio, outside_abs, "root2/v", .{ .is_directory = true });
    var r2_buf: [600]u8 = undefined;
    const root2 = try std.fmt.bufPrint(&r2_buf, "{s}/root2", .{base});
    if (Store.open(ta, tio, root2, .{})) |s| {
        s.close();
        return error.TestUnexpectedResult;
    } else |err| {
        try testing.expect(err == error.NotDir or err == error.SymLinkLoop);
    }
    // outside/packs must NOT have been created and outside/keep.pack must remain intact.
    try expectError(error.FileNotFound, tmp.dir.statFile(tio, "outside/packs", .{}));
    const keep2 = try tmp.dir.readFileAlloc(tio, "outside/keep.pack", ta, .limited(64));
    defer ta.free(keep2);
    try testing.expectEqualStrings("do-not-delete", keep2);
}

test "prefix/store: replay rejects duplicate/out-of-order journal seq, spurious journal state, and overlapping snapshot extents" {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const root = try tmpRoot(&tmp, &buf);

    {
        const s = try Store.open(ta, tio, root, .{});
        defer s.close();
        try s.mkdirp("e1");
        try s.writeBytes("e1/good", .meta, "valid");
    }

    // 1. Append a duplicate-seq frame (seq == 2, matching e1/good) and a spurious .state frame to journal.
    const j_base = try tmp.dir.readFileAlloc(tio, "v/journal", ta, .limited(1 << 20));
    defer ta.free(j_base);
    {
        var bad_tail: std.ArrayList(u8) = .empty;
        defer bad_tail.deinit(ta);
        var p1: std.ArrayList(u8) = .empty;
        defer p1.deinit(ta);
        try encodeTestCreateNsPayload(&p1, ta, 2, "dup_seq");
        try appendTestFrame(&bad_tail, ta, p1.items);

        const jf = try tmp.dir.openFile(tio, "v/journal", .{ .mode = .read_write });
        defer jf.close(tio);
        try jf.writePositionalAll(tio, bad_tail.items, j_base.len);
    }
    {
        const s = try Store.open(ta, tio, root, .{});
        defer s.close();
        try testing.expect(s.recovered.journal_torn_bytes > 0);
        try testing.expect(s.stat("dup_seq") == null);
        const got = try s.readBytes(ta, "e1/good");
        defer ta.free(got);
        try testing.expectEqualStrings("valid", got);
    }

    // 2. Append a spurious .state frame with higher seq to journal: must be rejected as torn tail.
    const j_clean = try tmp.dir.readFileAlloc(tio, "v/journal", ta, .limited(1 << 20));
    defer ta.free(j_clean);
    {
        var state_frame: std.ArrayList(u8) = .empty;
        defer state_frame.deinit(ta);
        var sp: std.ArrayList(u8) = .empty;
        defer sp.deinit(ta);
        try encodeTestStatePayload(&sp, ta, 99, 10, 100, 99);
        try appendTestFrame(&state_frame, ta, sp.items);

        const jf = try tmp.dir.openFile(tio, "v/journal", .{ .mode = .read_write });
        defer jf.close(tio);
        try jf.writePositionalAll(tio, state_frame.items, j_clean.len);
    }
    {
        const s = try Store.open(ta, tio, root, .{});
        defer s.close();
        try testing.expect(s.recovered.journal_torn_bytes > 0);
        try testing.expect(s.seq < 99);
    }

    // 3. Corrupt snapshot containing two overlapping live extents in pack 0 is cleanly dropped.
    {
        var snap: std.ArrayList(u8) = .empty;
        defer snap.deinit(ta);
        var p: std.ArrayList(u8) = .empty;
        defer p.deinit(ta);

        try encodeTestCreateNsPayload(&p, ta, 5, "e1");
        try appendTestFrame(&snap, ta, p.items);
        p.clearRetainingCapacity();

        try encodeTestPutSingleRefPayload(&p, ta, 5, "e1", "a", 2, 111, 222, 0, 0, 8192);
        try appendTestFrame(&snap, ta, p.items);
        p.clearRetainingCapacity();

        try encodeTestPutSingleRefPayload(&p, ta, 5, "e1", "b", 3, 333, 444, 0, 4096, 8192);
        try appendTestFrame(&snap, ta, p.items);
        p.clearRetainingCapacity();

        try encodeTestStatePayload(&p, ta, 5, 4, 100, 5);
        try appendTestFrame(&snap, ta, p.items);

        try tmp.dir.writeFile(tio, .{ .sub_path = "v/snapshot", .data = snap.items });
        try tmp.dir.writeFile(tio, .{ .sub_path = "v/journal", .data = "" });
    }
    {
        const s = try Store.open(ta, tio, root, .{});
        defer s.close();
        try testing.expect(s.recovered.snapshot_dropped);
        try testing.expect(s.stat("e1/a") == null);
        try testing.expect(s.stat("e1/b") == null);
    }
}

test "prefix/store: aborted unplaced tail past EOF does not trip holes_refused in reclaim" {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const root = try tmpRoot(&tmp, &buf);

    const s = try Store.open(ta, tio, root, .{});
    defer s.close();
    try s.mkdirp("e1");

    var live: [8192]u8 = undefined;
    fillPattern(&live, 5);
    try s.writeBytes("e1/live", .kv, &live);

    // Stage a 16 KiB block through appendBlocks (bumps p.size past on-disk EOF), then abort BEFORE fillBlocks.
    var phantom: [16384]u8 = undefined;
    fillPattern(&phantom, 19);
    const pay = try makeOwnedSegs(ta, .kv, &.{&phantom});
    const tk = try s.hold("e1/phantom", .create, pay);
    try s.hashBlocks(tk.id);
    _ = try s.appendBlocks(tk.id);
    s.abortTicket(tk.id);

    // Reclaim must handle the unwritten past-EOF hole cleanly without setting holes_refused.
    _ = s.reclaim();
    try testing.expect(!s.holes_refused);
    try s.testCheckDeadRuns();

    // Subsequent dead blocks in the same pack still reclaim normally.
    var victim: [16384]u8 = undefined;
    fillPattern(&victim, 29);
    var anchor: [8192]u8 = undefined;
    fillPattern(&anchor, 37);
    try s.writeBytes("e1/victim", .kv, &victim);
    try s.writeBytes("e1/anchor", .kv, &anchor);
    try s.delete("e1/victim");
    const freed = s.reclaim();
    if (!s.holes_refused) {
        try testing.expect(freed >= 12288);
    }
}

test "prefix/store: concurrent readRun survives pack FD LRU churn and dropPack of deleted file while pinned" {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const root = try tmpRoot(&tmp, &buf);

    const s = try Store.open(ta, tio, root, .{ .pack_limit = 512 });
    defer s.close();
    try s.mkdirp("e1");

    var first_data: [512]u8 = undefined;
    fillPattern(&first_data, 1);
    try s.writeBytes("e1/k0", .kv, &first_data);

    // Pin e1/k0 and start a background readRun that pauses at the read gate before calling usePack/preadv.
    const pf = try s.pinFile(ta, "e1/k0");
    var gate: sut.Gate = .{ .at = .read };
    s.gate = &gate;

    const ReaderCtx = struct {
        store: *Store,
        pack: u32,
        off: u64,
        out: [512]u8 = undefined,
        err: ?anyerror = null,
        fn run(ctx: *@This()) void {
            const dsts = [_][]u8{&ctx.out};
            ctx.store.readRun(ctx.pack, ctx.off, &dsts) catch |e| {
                ctx.err = e;
            };
        }
    };
    var rctx: ReaderCtx = .{ .store = s, .pack = pf.placed[0].pack, .off = pf.placed[0].off };
    const th = try std.Thread.spawn(.{}, ReaderCtx.run, .{&rctx});

    var waited: usize = 0;
    while (!gate.entered.load(.acquire) and waited < 5000) : (waited += 1) {
        std.Io.sleep(tio, .fromMilliseconds(1), .real) catch {};
    }
    try testing.expect(gate.entered.load(.acquire));

    // While reader is paused, delete e1/k0 (pack 0 stays pinned via pf!) and churn > max_open_packs packs.
    try s.delete("e1/k0");
    try testing.expect(s.stat("e1/k0") == null);
    var blk: [512]u8 = undefined;
    for (1..sut.max_open_packs + 10) |i| {
        fillPattern(&blk, @truncate(i + 1));
        var kb: [32]u8 = undefined;
        const k = try std.fmt.bufPrint(&kb, "e1/k{d}", .{i});
        try s.writeBytes(k, .kv, &blk);
        const got = try s.readBytes(ta, k);
        defer ta.free(got);
        try testing.expectEqualSlices(u8, &blk, got);
    }

    // Release reader gate: readRun must open/read pack 0 bit-exact despite delete + LRU churn.
    gate.open.store(true, .release);
    th.join();
    try testing.expect(rctx.err == null);
    try testing.expectEqualSlices(u8, &first_data, &rctx.out);

    // Unpinning e1/k0 now drops pack 0 and unlinks it cleanly.
    s.unpinFile(ta, pf, &.{true});
    try testing.expect(!s.testPackOpen(0));
    try expectError(error.FileNotFound, tmp.dir.statFile(tio, "v/packs/0.pack", .{}));
}

test "prefix/store: symlink guard blocks journal, snapshot, format.tmp, and snapshot.tmp without touching external targets" {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var root_buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, &root_buf);

    try tmp.dir.writeFile(tio, .{ .sub_path = "victim.txt", .data = "UNTOUCHED" });
    const victim_abs = try std.fmt.allocPrint(ta, "{s}/victim.txt", .{base});
    defer ta.free(victim_abs);

    // 1. Pre-existing v/format.tmp symlink on fresh RW open must fail and leave victim intact.
    {
        const sub = try std.fmt.allocPrint(ta, "{s}/c1", .{base});
        defer ta.free(sub);
        try tmp.dir.createDirPath(tio, "c1/v");
        try tmp.dir.symLink(tio, victim_abs, "c1/v/format.tmp", .{});
        try expectError(error.SymLinkLoop, Store.open(ta, tio, sub, .{}));
        const after = try tmp.dir.readFileAlloc(tio, "victim.txt", ta, .limited(64));
        defer ta.free(after);
        try testing.expectEqualStrings("UNTOUCHED", after);
    }

    // 2. Pre-existing v/journal symlink on RW open must fail and leave victim intact.
    {
        const sub = try std.fmt.allocPrint(ta, "{s}/c2", .{base});
        defer ta.free(sub);
        {
            const s = try Store.open(ta, tio, sub, .{});
            s.close();
        }
        try tmp.dir.deleteFile(tio, "c2/v/journal");
        try tmp.dir.symLink(tio, victim_abs, "c2/v/journal", .{});
        try expectError(error.SymLinkLoop, Store.open(ta, tio, sub, .{}));
        const after = try tmp.dir.readFileAlloc(tio, "victim.txt", ta, .limited(64));
        defer ta.free(after);
        try testing.expectEqualStrings("UNTOUCHED", after);
    }

    // 3. Pre-existing v/snapshot symlink must be rejected in BOTH read_only and read_write opens.
    {
        const sub = try std.fmt.allocPrint(ta, "{s}/c3", .{base});
        defer ta.free(sub);
        {
            const s = try Store.open(ta, tio, sub, .{});
            try s.mkdirp("e1");
            try s.writeBytes("e1/a", .meta, "hello");
            s.close();
        }
        try tmp.dir.symLink(tio, victim_abs, "c3/v/snapshot", .{});
        try expectError(error.SymLinkLoop, Store.open(ta, tio, sub, .{ .read_only = true }));
        try expectError(error.SymLinkLoop, Store.open(ta, tio, sub, .{}));
        const after = try tmp.dir.readFileAlloc(tio, "victim.txt", ta, .limited(64));
        defer ta.free(after);
        try testing.expectEqualStrings("UNTOUCHED", after);
    }

    // 4. Symlink placed at v/snapshot.tmp before compact() must fail without overwriting victim.
    {
        const sub = try std.fmt.allocPrint(ta, "{s}/c4", .{base});
        defer ta.free(sub);
        const s = try Store.open(ta, tio, sub, .{});
        defer s.close();
        try s.mkdirp("e1");
        try s.writeBytes("e1/a", .meta, "hello");
        try tmp.dir.symLink(tio, victim_abs, "c4/v/snapshot.tmp", .{});
        try expectError(error.SymLinkLoop, s.compact());
        const after = try tmp.dir.readFileAlloc(tio, "victim.txt", ta, .limited(64));
        defer ta.free(after);
        try testing.expectEqualStrings("UNTOUCHED", after);
    }

    // 5. Symlink placed at v/packs/0.pack before first write must fail without truncating victim.
    {
        const sub = try std.fmt.allocPrint(ta, "{s}/c5", .{base});
        defer ta.free(sub);
        const s = try Store.open(ta, tio, sub, .{});
        defer s.close();
        try s.mkdirp("e1");
        try tmp.dir.symLink(tio, victim_abs, "c5/v/packs/0.pack", .{});
        try expectError(error.SymLinkLoop, s.writeBytes("e1/a", .meta, "overwrite"));
        const after = try tmp.dir.readFileAlloc(tio, "victim.txt", ta, .limited(64));
        defer ta.free(after);
        try testing.expectEqualStrings("UNTOUCHED", after);
    }

    // 6. Crash recovery: stale regular format.tmp and snapshot.tmp files are cleanly truncated and replaced.
    {
        const sub = try std.fmt.allocPrint(ta, "{s}/c6", .{base});
        defer ta.free(sub);
        try tmp.dir.createDirPath(tio, "c6/v");
        try tmp.dir.writeFile(tio, .{ .sub_path = "c6/v/format.tmp", .data = "partial-crash" });
        const s = try Store.open(ta, tio, sub, .{});
        defer s.close();
        try s.mkdirp("e1");
        try s.writeBytes("e1/a", .meta, "hello-crash");
        try tmp.dir.writeFile(tio, .{ .sub_path = "c6/v/snapshot.tmp", .data = "stale-snap" });
        try s.compact();
        const ro = try Store.open(ta, tio, sub, .{ .read_only = true });
        defer ro.close();
        const got = try ro.readBytes(ta, "e1/a");
        defer ta.free(got);
        try testing.expectEqualStrings("hello-crash", got);
    }

    // 7. Replacing v/packs with a directory symlink after open blocks both pack creation and read-only pack opens.
    {
        try tmp.dir.createDirPath(tio, "outside_packs");
        const outside_packs_abs = try std.fmt.allocPrint(ta, "{s}/outside_packs", .{base});
        defer ta.free(outside_packs_abs);

        const sub = try std.fmt.allocPrint(ta, "{s}/c7", .{base});
        defer ta.free(sub);
        const s = try Store.open(ta, tio, sub, .{});
        defer s.close();
        try s.mkdirp("e1");
        try tmp.dir.deleteDir(tio, "c7/v/packs");
        try tmp.dir.symLink(tio, outside_packs_abs, "c7/v/packs", .{ .is_directory = true });
        if (s.writeBytes("e1/a", .meta, "escape")) {
            return error.TestUnexpectedResult;
        } else |err| {
            try testing.expect(err == error.NotDir or err == error.SymLinkLoop);
        }
        try expectError(error.FileNotFound, tmp.dir.statFile(tio, "outside_packs/0.pack", .{}));

        const sub_ro = try std.fmt.allocPrint(ta, "{s}/c7_ro", .{base});
        defer ta.free(sub_ro);
        {
            const w = try Store.open(ta, tio, sub_ro, .{});
            defer w.close();
            try w.mkdirp("e1");
            try w.writeBytes("e1/a", .meta, "legit-pack");
        }
        const ro = try Store.open(ta, tio, sub_ro, .{ .read_only = true });
        defer ro.close();
        try tmp.dir.deleteTree(tio, "c7_ro/v/packs");
        try tmp.dir.symLink(tio, outside_packs_abs, "c7_ro/v/packs", .{ .is_directory = true });
        if (ro.readBytes(ta, "e1/a")) |got| {
            ta.free(got);
            return error.TestUnexpectedResult;
        } else |err| {
            try testing.expect(err == error.NotDir or err == error.SymLinkLoop);
        }
    }
}

test "prefix/store: F_NOCACHE=1 and F_RDAHEAD=0 applied on pack create, LRU reopen, and attachPacks recovery" {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const root = try tmpRoot(&tmp, &buf);

    const n_packs: u32 = sut.max_open_packs + 2;
    var block: [512]u8 = undefined;

    // 1. Pack creation (`make = true` via createFileNoFollow) + LRU eviction reopen (`make = false` via pdir.openFile).
    {
        const s = try Store.open(ta, tio, root, .{ .pack_limit = 512 });
        defer s.close();
        try s.mkdirp("e1");

        const nc_before_create = sut.test_counters.nocache_set.load(.monotonic);
        const ra_before_create = sut.test_counters.readahead_off.load(.monotonic);
        for (0..n_packs) |i| {
            fillPattern(&block, @truncate(i + 1));
            var kb: [32]u8 = undefined;
            const k = try std.fmt.bufPrint(&kb, "e1/k{d}", .{i});
            try s.writeBytes(k, .kv, &block);
        }
        const nc_after_create = sut.test_counters.nocache_set.load(.monotonic);
        const ra_after_create = sut.test_counters.readahead_off.load(.monotonic);
        try testing.expect(nc_after_create - nc_before_create >= n_packs);
        try testing.expectEqual(nc_after_create - nc_before_create, ra_after_create - ra_before_create);

        // Pack 0 was evicted from the bounded open-pack cache; reading e1/k0 must reopen it (`make = false`).
        try testing.expect(!s.testPackOpen(0));
        const nc_before_reopen = sut.test_counters.nocache_set.load(.monotonic);
        const ra_before_reopen = sut.test_counters.readahead_off.load(.monotonic);
        const got0 = try s.readBytes(ta, "e1/k0");
        defer ta.free(got0);
        fillPattern(&block, 1);
        try testing.expectEqualSlices(u8, &block, got0);
        const nc_after_reopen = sut.test_counters.nocache_set.load(.monotonic);
        const ra_after_reopen = sut.test_counters.readahead_off.load(.monotonic);
        try testing.expect(nc_after_reopen > nc_before_reopen);
        try testing.expectEqual(nc_after_reopen - nc_before_reopen, ra_after_reopen - ra_before_reopen);
    }

    // 2. RW recovery (`attachPacks`) configures every attached `.pack` FD.
    {
        const nc_before_attach = sut.test_counters.nocache_set.load(.monotonic);
        const ra_before_attach = sut.test_counters.readahead_off.load(.monotonic);
        const s = try Store.open(ta, tio, root, .{ .pack_limit = 512 });
        defer s.close();
        const nc_after_attach = sut.test_counters.nocache_set.load(.monotonic);
        const ra_after_attach = sut.test_counters.readahead_off.load(.monotonic);
        try testing.expect(nc_after_attach - nc_before_attach >= n_packs);
        try testing.expectEqual(nc_after_attach - nc_before_attach, ra_after_attach - ra_before_attach);
    }

    // 3. RO recovery (`attachPacks`) and RO read (`openPackFile(..., false)`) both configure `.pack` FDs.
    {
        const nc_before_ro = sut.test_counters.nocache_set.load(.monotonic);
        const ra_before_ro = sut.test_counters.readahead_off.load(.monotonic);
        const ro = try Store.open(ta, tio, root, .{ .read_only = true });
        defer ro.close();
        const nc_after_ro_attach = sut.test_counters.nocache_set.load(.monotonic);
        const ra_after_ro_attach = sut.test_counters.readahead_off.load(.monotonic);
        try testing.expect(nc_after_ro_attach - nc_before_ro >= n_packs);
        try testing.expectEqual(nc_after_ro_attach - nc_before_ro, ra_after_ro_attach - ra_before_ro);

        const got = try ro.readBytes(ta, "e1/k0");
        defer ta.free(got);
        fillPattern(&block, 1);
        try testing.expectEqualSlices(u8, &block, got);
        const nc_after_ro_read = sut.test_counters.nocache_set.load(.monotonic);
        const ra_after_ro_read = sut.test_counters.readahead_off.load(.monotonic);
        try testing.expect(nc_after_ro_read > nc_after_ro_attach);
        try testing.expectEqual(nc_after_ro_read - nc_after_ro_attach, ra_after_ro_read - ra_after_ro_attach);
    }
}

test "prefix/store: read-only bytesBeyondEmpty reflects F_PUNCHHOLE-reclaimed pack holes" {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const root = try tmpRoot(&tmp, &buf);

    var b1: [8192]u8 = undefined;
    var b2: [65536]u8 = undefined;
    var b3: [8192]u8 = undefined;
    fillPattern(&b1, 11);
    fillPattern(&b2, 22);
    fillPattern(&b3, 33);

    var rw_after: u64 = 0;
    var punched: bool = false;
    {
        const s = try Store.open(ta, tio, root, .{});
        defer s.close();
        try s.mkdirp("e1");
        try s.writeBytes("e1/k1", .kv, &b1);
        try s.writeBytes("e1/k2", .kv, &b2);
        try s.writeBytes("e1/k3", .kv, &b3);
        const before = s.bytesBeyondEmpty();
        try s.delete("e1/k2");
        const freed = s.reclaim();
        try s.compact();
        rw_after = s.bytesBeyondEmpty();
        punched = !s.holes_refused and freed >= 65536 - 4096;
        if (punched) {
            try testing.expect(rw_after + 32768 < before);
        }
    }

    const ro = try Store.open(ta, tio, root, .{ .read_only = true });
    defer ro.close();
    const ro_after = ro.bytesBeyondEmpty();
    if (punched) {
        // Read-only stat accounts for punched holes via st_blocks*512 rather than full logical pack st_size.
        const pack_alloc = try packAllocatedBytes(root, 0);
        try testing.expect(pack_alloc < b1.len + b2.len + b3.len);
        try testing.expect(ro_after <= rw_after + 8192);
        try testing.expect(ro_after + 32768 < b1.len + b2.len + b3.len);
    } else {
        try testing.expectEqual(rw_after, ro_after);
    }
}

test "prefix/store: Rec union(Tag) wireSize matches encodeRec/decodeRec and rejects truncated payloads" {
    const sample_refs = [_]sut.Ref{
        .{
            .ext = .{ .addr = .{ .xxh = 0x1122334455667788, .wy = 0x99aabbccddeeff00 }, .len = 4096, .tensor = 3, .group = 7 },
            .pack = 2,
            .off = 8192,
            .kind = .kv,
        },
        .{
            .ext = .{ .addr = .{ .xxh = 0x0102030405060708, .wy = 0xf0e0d0c0b0a09080 }, .len = 128, .tensor = sut.UNTAGGED, .group = sut.UNTAGGED },
            .pack = 5,
            .off = 12288,
            .kind = .meta,
        },
    };
    const cases = [_]sut.Rec{
        .{ .create_ns = "e1" },
        .{ .put = .{ .ns = "e1", .key = "c000000.safetensors", .blob_id = 42, .mtime = 1_700_000_000, .kind = .kv, .keep = 1, .refs = &sample_refs } },
        .{ .share = .{ .from_ns = "e1", .from_key = "a", .to_ns = "e2", .to_key = "b" } },
        .{ .delete = .{ .ns = "e1", .key = "k" } },
        .{ .delete_ns = "e2" },
        .{ .touch = .{ .ns = "e1", .key = "k", .mtime = 1_700_000_001 } },
        .{ .state = .{ .next_id = 99, .last_mtime = 1_700_000_002, .last_seq = 7 } },
    };

    var seen_tags: [std.enums.values(sut.Tag).len]bool = @splat(false);
    var arena_state = std.heap.ArenaAllocator.init(ta);
    defer arena_state.deinit();

    for (cases, 1..) |rec, idx| {
        const tag: sut.Tag = rec;
        seen_tags[@backingInt(tag) - 1] = true;

        var enc: sut.Enc = .{ .a = ta };
        defer enc.list.deinit(ta);
        try sut.encodeRec(&enc, idx, rec);

        const payload = enc.list.items[sut.FRAME_HEAD..];
        const min_wire: usize = switch (tag) {
            inline else => |t| sut.wireSize(t),
        };
        try testing.expectEqual(sut.payloadWireSize(rec), payload.len);
        try testing.expect(payload.len >= min_wire);

        _ = arena_state.reset(.retain_capacity);
        const decoded = try sut.decodeRec(arena_state.allocator(), payload);
        try testing.expectEqual(@as(u64, idx), decoded.seq);
        try testing.expectEqual(tag, @as(sut.Tag, decoded.rec));
        try testing.expectEqual(payload.len, sut.payloadWireSize(decoded.rec));

        // Any truncation below the fixed wireSize(tag) must be rejected as VfsCorrupt.
        if (min_wire > 0) {
            try expectError(error.VfsCorrupt, sut.decodeRec(arena_state.allocator(), payload[0 .. min_wire - 1]));
        }
        // Trailing garbage byte must also be rejected as VfsCorrupt.
        const padded = try ta.alloc(u8, payload.len + 1);
        defer ta.free(padded);
        @memcpy(padded[0..payload.len], payload);
        padded[payload.len] = 0;
        try expectError(error.VfsCorrupt, sut.decodeRec(arena_state.allocator(), padded));
    }

    for (seen_tags) |seen| try testing.expect(seen);
}

test "prefix/store: readRunStaged matches readRun across unaligned offsets, multi-window stages, and empty slices" {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const root = try tmpRoot(&tmp, &buf);

    const s = try Store.open(ta, tio, root, .{});
    defer s.close();

    // Write 192 KiB starting at an intentionally unaligned offset (+513 bytes)
    const payload_len: usize = 192 * 1024;
    const pad_data = try ta.alloc(u8, 513);
    defer ta.free(pad_data);
    @memset(pad_data, 0xaa);
    const data = try ta.alloc(u8, payload_len);
    defer ta.free(data);
    var prng = std.Random.DefaultPrng.init(0x57a9ed);
    prng.random().bytes(data);

    try s.mkdirp("e1");
    try s.writeBytes("e1/pad", .meta, pad_data);
    try s.writeBytes("e1/big", .kv, data);

    const pf = try s.pinFile(ta, "e1/big");
    defer s.unpinFile(ta, pf, &.{});
    try testing.expect(pf.placed.len >= 1);
    const pack = pf.placed[0].pack;
    const off = pf.placed[0].off;

    // Build scattered destinations (including empty slices) totalling payload_len
    const sizes = [_]usize{ 0, 32 * 1024, 0, 16 * 1024, 48 * 1024, 32 * 1024, 16 * 1024, 48 * 1024, 0 };
    var dst_bufs: [sizes.len][]u8 = undefined;
    var ref_bufs: [sizes.len][]u8 = undefined;
    var allocated: usize = 0;
    defer for (0..allocated) |i| {
        ta.free(dst_bufs[i]);
        ta.free(ref_bufs[i]);
    };
    for (sizes, 0..) |sz, i| {
        dst_bufs[i] = try ta.alloc(u8, sz);
        ref_bufs[i] = try ta.alloc(u8, sz);
        allocated += 1;
        @memset(dst_bufs[i], 0x55);
        @memset(ref_bufs[i], 0x00);
    }

    // Use a small 64 KiB page-aligned stage to force multiple aligned windows over 192 KiB.
    const stage = try std.heap.page_allocator.alloc(u8, 64 * 1024);
    defer std.heap.page_allocator.free(stage);

    try s.readRun(pack, off, &ref_bufs);
    try s.readRunStaged(pack, off, &dst_bufs, stage);
    for (ref_bufs, dst_bufs) |r, d| {
        try testing.expectEqualSlices(u8, r, d);
    }
    var cur: usize = 0;
    for (dst_bufs) |d| {
        try testing.expectEqualSlices(u8, data[cur .. cur + d.len], d);
        cur += d.len;
    }
    try testing.expectEqual(payload_len, cur);

    // Unaligned stage pointer (`stage[1..]`) and undersized stage (`< 32 KiB`) fall back cleanly to `readRun`,
    // while non-multiple-of-16KiB stage lengths clamp cleanly across multi-window reads.
    for ([_][]u8{ stage[1..], stage[0 .. 16 * 1024], stage[0 .. 48 * 1024 + 777] }) |alt_stage| {
        for (dst_bufs) |d| @memset(d, 0x33);
        try s.readRunStaged(pack, off, &dst_bufs, alt_stage);
        for (ref_bufs, dst_bufs) |r, d| {
            try testing.expectEqualSlices(u8, r, d);
        }
    }
}

test "prefix/store: readRunStaged handles exact 64 KiB boundary, unaligned pack EOF, off_t overflow, and truncated EOF" {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const root = try tmpRoot(&tmp, &buf);

    const s = try Store.open(ta, tio, root, .{});
    defer s.close();

    // Exact 64 KiB + 333 bytes at pack end (unaligned EOF where aligned_need > pack file size).
    const exact_len: usize = 64 * 1024;
    const tail_len: usize = exact_len + 333;
    const data = try ta.alloc(u8, tail_len);
    defer ta.free(data);
    var prng = std.Random.DefaultPrng.init(0x64b0_e0f1);
    prng.random().bytes(data);

    try s.mkdirp("e1");
    try s.writeBytes("e1/pad", .meta, "12345");
    try s.writeBytes("e1/exact", .kv, data);

    const pf = try s.pinFile(ta, "e1/exact");
    defer s.unpinFile(ta, pf, &.{});
    const pack = pf.placed[0].pack;
    const off = pf.placed[0].off;

    const stage = try std.heap.page_allocator.alloc(u8, 128 * 1024);
    defer std.heap.page_allocator.free(stage);

    // 1. Exact 64 KiB threshold (staged) and 64 KiB - 1 (fallback), plus unaligned-EOF read to exact pack end.
    const half_a = try ta.alloc(u8, 32 * 1024);
    defer ta.free(half_a);
    const half_b = try ta.alloc(u8, 32 * 1024 + 333);
    defer ta.free(half_b);
    for ([_]usize{ exact_len - 1, exact_len, tail_len }) |want_len| {
        const b_len = want_len - half_a.len;
        @memset(half_a, 0xaa);
        @memset(half_b[0..b_len], 0xbb);
        const dsts = [_][]u8{ half_a, half_b[0..b_len] };
        try s.readRunStaged(pack, off, &dsts, stage);
        try testing.expectEqualSlices(u8, data[0..half_a.len], half_a);
        try testing.expectEqualSlices(u8, data[half_a.len..want_len], half_b[0..b_len]);
    }

    // 2. off_t overflow is rejected as VfsCorrupt without bumping pinned_reads.
    const max_off: u64 = @intCast(std.math.maxInt(std.c.off_t));
    const reads_ov = s.pinned_reads.load(.monotonic);
    const ov_dsts = [_][]u8{ half_a, half_b[0 .. 32 * 1024] };
    try expectError(error.VfsCorrupt, s.readRunStaged(pack, max_off - 4, &ov_dsts, stage));
    try testing.expectEqual(reads_ov, s.pinned_reads.load(.monotonic));

    // 3. Past-EOF read returns VfsCorrupt cleanly.
    const big = try ta.alloc(u8, 64 * 1024);
    defer ta.free(big);
    const past_dsts = [_][]u8{ half_a, big };
    try expectError(error.VfsCorrupt, s.readRunStaged(pack, off, &past_dsts, stage));
}
