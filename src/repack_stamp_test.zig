//! `sushi repack --pack-revision` against small generated packs.
const std = @import("std");
const testing = std.testing;
const repack = @import("repack.zig");
const stamp = @import("repack_stamp.zig");
const expectError = @import("test_expect.zig").expectError;

extern "c" fn symlink(target: [*:0]const u8, linkpath: [*:0]const u8) c_int;

fn io() std.Io {
    return std.Io.Threaded.global_single_threaded.io();
}

const Tmp = struct {
    tmp: testing.TmpDir,
    path: []u8,

    fn make() !Tmp {
        var tmp = testing.tmpDir(.{});
        errdefer tmp.cleanup();
        var buf: [std.fs.max_path_bytes]u8 = undefined;
        const n = try tmp.dir.realPath(io(), &buf);
        return .{ .tmp = tmp, .path = try testing.allocator.dupe(u8, buf[0..n]) };
    }

    fn deinit(self: *Tmp) void {
        testing.allocator.free(self.path);
        self.tmp.cleanup();
    }
};

fn writeFile(dir: []const u8, name: []const u8, data: []const u8) !void {
    var d = try std.Io.Dir.openDirAbsolute(io(), dir, .{});
    defer d.close(io());
    try d.writeFile(io(), .{ .sub_path = name, .data = data });
}

fn readFile(a: std.mem.Allocator, dir: []const u8, name: []const u8) ![]u8 {
    var d = try std.Io.Dir.openDirAbsolute(io(), dir, .{});
    defer d.close(io());
    return d.readFileAlloc(io(), name, a, .limited(64 << 20));
}

/// A shard of two tensors whose header is padded so the data starts on a multiple of `align_to`.
fn shardBytes(a: std.mem.Allocator, meta_json: ?[]const u8, seed: u8, align_to: usize) ![]u8 {
    var header: std.ArrayList(u8) = .empty;
    try header.append(a, '{');
    if (meta_json) |m| try header.print(a, "\"__metadata__\":{s},", .{m});
    try header.appendSlice(a, "\"a.weight\":{\"dtype\":\"U8\",\"shape\":[3000],\"data_offsets\":[0,3000]},\"b.weight\":{\"dtype\":\"F16\",\"shape\":[5],\"data_offsets\":[3000,3010]}}");
    var head_len = header.items.len;
    while ((8 + head_len) % align_to != 0) head_len += 1;
    try header.appendNTimes(a, ' ', head_len - header.items.len);
    var file: std.ArrayList(u8) = .empty;
    try file.appendNTimes(a, 0, 8);
    std.mem.writeInt(u64, file.items[0..8], header.items.len, .little);
    try file.appendSlice(a, header.items);
    for (0..3010) |i| try file.append(a, @truncate(i *% 31 +% seed));
    return file.items;
}

const config_text =
    \\{
    \\  "model_type": "tiny",
    \\  "rms_norm_eps": 1e-20,
    \\  "nested": {"pack_revision_not_me": 1}
    \\}
    \\
;

const s1 = "model-00001-of-00003.safetensors";
const s2 = "model-00002-of-00003.safetensors";
const s3 = "model-00003-of-00003.safetensors";
const long_id: []const u8 = &@as([65]u8, @splat('x'));
const linked_name = "model-00004-of-00003.safetensors";

fn makePack(a: std.mem.Allocator, dir: []const u8) !void {
    try writeFile(dir, "config.json", config_text);
    try writeFile(dir, s1, try shardBytes(a, null, 1, 8));
    try writeFile(dir, s2, try shardBytes(a, "{\"tile_order\":\"pair_major\",\"k\":\"4\"}", 2, 16384));
    try writeFile(dir, s3, try shardBytes(a, "{\"k\":\"4\"}", 3, 8));
}

fn dataOf(file: []const u8) []const u8 {
    const len = std.mem.readInt(u64, file[0..8], .little);
    return file[8 + len ..];
}

fn stampOf(a: std.mem.Allocator, file: []const u8) !?[]const u8 {
    const len = std.mem.readInt(u64, file[0..8], .little);
    const h = try std.json.parseFromSliceLeaky(std.json.Value, a, file[8..][0..len], .{});
    const meta = h.object.get("__metadata__") orelse return null;
    const v = meta.object.get("pack_revision") orelse return null;
    return v.string;
}

fn run(dir: []const u8, o: stamp.Options) !stamp.Report {
    var report: stamp.Report = .{};
    try stamp.stampPack(testing.allocator, io(), dir, o, &report);
    return report;
}

test "repack stamp: a header gains the key with or without metadata, keeps every other field, and pads to the alignment" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for ([_]?[]const u8{ null, "{\"k\":\"4\",\"tile_order\":\"pair_major\"}" }) |meta| {
        for ([_]usize{ 8, 16384 }) |al| {
            const file = try shardBytes(a, meta, 7, al);
            const old_len = std.mem.readInt(u64, file[0..8], .little);
            const head = try stamp.stampedHead(a, file[8..][0..old_len], "2.0", 8 + old_len);
            const new_len = std.mem.readInt(u64, head[0..8], .little);
            try testing.expectEqual(@as(u64, 0), (8 + new_len) % al);
            try testing.expectEqual(head.len, 8 + new_len);
            const parsed = try std.json.parseFromSliceLeaky(std.json.Value, a, head[8..], .{});
            const m = parsed.object.get("__metadata__").?.object;
            try testing.expectEqualStrings("2.0", m.get("pack_revision").?.string);
            try testing.expectEqual(@as(usize, if (meta == null) 1 else 3), m.count());
            try testing.expectEqualStrings("__metadata__", parsed.object.keys()[0]);
            const old = try std.json.parseFromSliceLeaky(std.json.Value, a, file[8..][0..old_len], .{});
            for (old.object.keys(), old.object.values()) |k, v| {
                if (std.mem.eql(u8, k, "__metadata__")) continue;
                const got = parsed.object.get(k).?;
                try testing.expectEqual(v.object.get("data_offsets").?.array.items[1].integer, got.object.get("data_offsets").?.array.items[1].integer);
                try testing.expectEqualStrings(v.object.get("dtype").?.string, got.object.get("dtype").?.string);
            }
        }
    }
}

test "repack stamp: the key lands after the existing metadata and a stamp already there is replaced" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const file = try shardBytes(a, "{\"k\":\"4\",\"pack_revision\":\"1.0\"}", 7, 8);
    const old_len = std.mem.readInt(u64, file[0..8], .little);
    const head = try stamp.stampedHead(a, file[8..][0..old_len], "2.0", 8 + old_len);
    const m = (try std.json.parseFromSliceLeaky(std.json.Value, a, head[8..], .{})).object.get("__metadata__").?.object;
    try testing.expectEqual(@as(usize, 2), m.count());
    try testing.expectEqualStrings("k", m.keys()[0]);
    try testing.expectEqualStrings("2.0", m.get("pack_revision").?.string);
}

test "repack stamp: the shard selector matches names, globs with * and ?, and nothing else" {
    try testing.expect(stamp.globMatch(s1, s1));
    try testing.expect(stamp.globMatch("model-*-of-00003.safetensors", s2));
    try testing.expect(stamp.globMatch("model-0000?-of-*", s3));
    try testing.expect(stamp.globMatch("*", s1));
    try testing.expect(stamp.globMatch("*00002*", s2));
    try testing.expect(!stamp.globMatch("*00002*", s3));
    try testing.expect(!stamp.globMatch("model-00001", s1));
    try testing.expect(!stamp.globMatch("model-0000?-of-00002.safetensors", s1));
    try testing.expect(!stamp.globMatch("", s1));
}

test "repack stamp: the whole pack is stamped, config gains the member last, and nothing else moves" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = try Tmp.make();
    defer tmp.deinit();
    try makePack(a, tmp.path);
    const before = [_][]u8{ try readFile(a, tmp.path, s1), try readFile(a, tmp.path, s2), try readFile(a, tmp.path, s3) };
    const report = try run(tmp.path, .{ .id = "2.0" });
    try testing.expectEqual(@as(usize, 3), report.stamped);
    for ([_][]const u8{ s1, s2, s3 }, before) |name, old| {
        const now = try readFile(a, tmp.path, name);
        try testing.expectEqualStrings("2.0", (try stampOf(a, now)).?);
        try testing.expect(std.mem.eql(u8, dataOf(old), dataOf(now)));
        const al: usize = if (std.mem.eql(u8, name, s2)) 16384 else 8;
        try testing.expectEqual(@as(usize, 0), (now.len - dataOf(now).len) % al);
    }
    const cfg = try readFile(a, tmp.path, "config.json");
    try testing.expect(std.mem.startsWith(u8, cfg, "{\n  \"model_type\": \"tiny\",\n  \"rms_norm_eps\": 1e-20,\n  \"nested\": {\"pack_revision_not_me\": 1}"));
    const parsed = try std.json.parseFromSliceLeaky(std.json.Value, a, cfg, .{});
    const pr = parsed.object.get("pack_revision").?.object;
    try testing.expectEqualStrings("2.0", pr.get("id").?.string);
    try testing.expectEqual(@as(usize, 0), pr.get("unstamped").?.array.items.len);
    try testing.expectEqualStrings("pack_revision", parsed.object.keys()[parsed.object.count() - 1]);
    var d = try std.Io.Dir.openDirAbsolute(io(), tmp.path, .{ .iterate = true });
    defer d.close(io());
    var it = d.iterate();
    while (try it.next(io())) |e| {
        try testing.expect(!std.mem.endsWith(u8, e.name, ".stamp-tmp"));
        try testing.expect(!std.mem.endsWith(u8, e.name, ".lock"));
    }
}

test "repack stamp: a selection stamps only its shards, the rest follows, and a rerun changes nothing" {
    repack.skip_fsync_for_test = true;
    defer repack.skip_fsync_for_test = false;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = try Tmp.make();
    defer tmp.deinit();
    try makePack(a, tmp.path);
    const third = try readFile(a, tmp.path, s3);
    var r = try run(tmp.path, .{ .id = "2.0", .shards = &.{s1} });
    try testing.expectEqual(@as(usize, 1), r.stamped);
    try testing.expect(std.mem.eql(u8, third, try readFile(a, tmp.path, s3)));
    try testing.expectEqualStrings("2.0", (try stampOf(a, try readFile(a, tmp.path, s1))).?);
    try testing.expect(null == try stampOf(a, try readFile(a, tmp.path, s2)));
    try expectError(error.RepackStampMissing, stamp.checkPack(testing.allocator, io(), tmp.path, "2.0", &.{}, &r));

    r = try run(tmp.path, .{ .id = "2.0", .shards = &.{ "*00002*", s3 } });
    try testing.expectEqual(@as(usize, 2), r.stamped);
    try stamp.checkPack(testing.allocator, io(), tmp.path, "2.0", &.{}, &r);

    const snap = [_][]u8{ try readFile(a, tmp.path, s1), try readFile(a, tmp.path, s2), try readFile(a, tmp.path, s3), try readFile(a, tmp.path, "config.json") };
    r = try run(tmp.path, .{ .id = "2.0" });
    try testing.expectEqual(@as(usize, 0), r.stamped);
    try testing.expectEqual(@as(usize, 3), r.skipped);
    for ([_][]const u8{ s1, s2, s3, "config.json" }, snap) |name, was| try testing.expect(std.mem.eql(u8, was, try readFile(a, tmp.path, name)));
}

test "repack stamp: a pattern that matches nothing is refused by name before a byte is written" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = try Tmp.make();
    defer tmp.deinit();
    try makePack(a, tmp.path);
    const before = try readFile(a, tmp.path, s1);
    var report: stamp.Report = .{};
    try expectError(error.RepackNoShardMatch, stamp.stampPack(testing.allocator, io(), tmp.path, .{ .id = "2.0", .shards = &.{ s1, "nope-*" } }, &report));
    try testing.expect(std.mem.indexOf(u8, report.text(), "nope-*") != null);
    try testing.expect(std.mem.eql(u8, before, try readFile(a, tmp.path, s1)));
    try testing.expectEqualStrings(config_text, try readFile(a, tmp.path, "config.json"));
}

test "repack stamp: a symlinked shard is refused by name unless listed, and listed it is neither read through nor written" {
    repack.skip_fsync_for_test = true;
    defer repack.skip_fsync_for_test = false;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = try Tmp.make();
    defer tmp.deinit();
    try makePack(a, tmp.path);
    try writeFile(tmp.path, "shared.bin", try shardBytes(a, null, 9, 8));
    const target = try std.fmt.allocPrintSentinel(a, "{s}/shared.bin", .{tmp.path}, 0);
    const link = try std.fmt.allocPrintSentinel(a, "{s}/{s}", .{ tmp.path, linked_name }, 0);
    try testing.expectEqual(@as(c_int, 0), symlink(target.ptr, link.ptr));
    const linked = try readFile(a, tmp.path, "shared.bin");

    var report: stamp.Report = .{};
    try expectError(error.RepackShardIsLink, stamp.stampPack(testing.allocator, io(), tmp.path, .{ .id = "2.0" }, &report));
    try testing.expect(std.mem.indexOf(u8, report.text(), linked_name) != null);
    try testing.expect(null == try stampOf(a, try readFile(a, tmp.path, s1)));

    try expectError(error.RepackUnknownShard, stamp.stampPack(testing.allocator, io(), tmp.path, .{ .id = "2.0", .unstamped = &.{"model-00009.safetensors"} }, &report));
    try testing.expect(std.mem.indexOf(u8, report.text(), "model-00009.safetensors") != null);

    report = try run(tmp.path, .{ .id = "2.0", .unstamped = &.{linked_name}, .shards = &.{"*"} });
    try testing.expectEqual(@as(usize, 3), report.stamped);
    try testing.expect(std.mem.eql(u8, linked, try readFile(a, tmp.path, "shared.bin")));
    const parsed = try std.json.parseFromSliceLeaky(std.json.Value, a, try readFile(a, tmp.path, "config.json"), .{});
    const un = parsed.object.get("pack_revision").?.object.get("unstamped").?.array.items;
    try testing.expectEqual(@as(usize, 1), un.len);
    try testing.expectEqualStrings(linked_name, un[0].string);
    try stamp.checkPack(testing.allocator, io(), tmp.path, "2.0", &.{}, &report);
}

test "repack stamp: a different existing id is refused, in a shard or in the config, and a bad id is refused" {
    repack.skip_fsync_for_test = true;
    defer repack.skip_fsync_for_test = false;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = try Tmp.make();
    defer tmp.deinit();
    try makePack(a, tmp.path);
    _ = try run(tmp.path, .{ .id = "2.0", .shards = &.{s1} });
    const snap = [_][]u8{ try readFile(a, tmp.path, s1), try readFile(a, tmp.path, s2), try readFile(a, tmp.path, "config.json") };
    var report: stamp.Report = .{};
    try expectError(error.RepackStampConflict, stamp.stampPack(testing.allocator, io(), tmp.path, .{ .id = "3.0" }, &report));
    try testing.expect(std.mem.indexOf(u8, report.text(), "2.0") != null);
    for ([_][]const u8{ s1, s2, "config.json" }, snap) |name, was| try testing.expect(std.mem.eql(u8, was, try readFile(a, tmp.path, name)));
    for ([_][]const u8{ "", "a b", "1\"2", long_id }) |bad| {
        try expectError(error.RepackStampBadId, stamp.stampPack(testing.allocator, io(), tmp.path, .{ .id = bad }, &report));
    }
}

test "repack stamp: the verify step catches a corrupted rewrite and the original stays untouched" {
    repack.skip_fsync_for_test = true;
    defer repack.skip_fsync_for_test = false;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = try Tmp.make();
    defer tmp.deinit();
    try makePack(a, tmp.path);
    const before = [_][]u8{ try readFile(a, tmp.path, s1), try readFile(a, tmp.path, "config.json") };
    var report: stamp.Report = .{};
    try expectError(error.RepackVerifyFailed, stamp.stampPack(testing.allocator, io(), tmp.path, .{ .id = "2.0", .corrupt_tmp = true }, &report));
    for ([_][]const u8{ s1, "config.json" }, before) |name, was| try testing.expect(std.mem.eql(u8, was, try readFile(a, tmp.path, name)));
    var d = try std.Io.Dir.openDirAbsolute(io(), tmp.path, .{ .iterate = true });
    defer d.close(io());
    var it = d.iterate();
    while (try it.next(io())) |e| try testing.expect(!std.mem.endsWith(u8, e.name, ".stamp-tmp"));
}

test "repack stamp: an interrupted run resumes: stamped shards are skipped and the config lands last" {
    repack.skip_fsync_for_test = true;
    defer repack.skip_fsync_for_test = false;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = try Tmp.make();
    defer tmp.deinit();
    try makePack(a, tmp.path);
    var report: stamp.Report = .{};
    try expectError(error.RepackInterrupted, stamp.stampPack(testing.allocator, io(), tmp.path, .{ .id = "2.0", .fail_after_shards = 1 }, &report));
    try testing.expectEqualStrings(config_text, try readFile(a, tmp.path, "config.json"));
    report = try run(tmp.path, .{ .id = "2.0" });
    try testing.expectEqual(@as(usize, 2), report.stamped);
    try testing.expectEqual(@as(usize, 1), report.skipped);
    try stamp.checkPack(testing.allocator, io(), tmp.path, null, &.{}, &report);
}

test "repack stamp: a full disk is refused before a write, and check names the shard that lacks the id" {
    repack.skip_fsync_for_test = true;
    defer repack.skip_fsync_for_test = false;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = try Tmp.make();
    defer tmp.deinit();
    try makePack(a, tmp.path);
    var report: stamp.Report = .{};
    try expectError(error.RepackNoSpace, stamp.stampPack(testing.allocator, io(), tmp.path, .{ .id = "2.0", .free_bytes = 1000 }, &report));
    try testing.expectEqualStrings(config_text, try readFile(a, tmp.path, "config.json"));
    try expectError(error.RepackStampMissing, stamp.checkPack(testing.allocator, io(), tmp.path, null, &.{}, &report));
    _ = try run(tmp.path, .{ .id = "2.0" });
    try expectError(error.RepackStampConflict, stamp.checkPack(testing.allocator, io(), tmp.path, "9.9", &.{}, &report));
    try writeFile(tmp.path, s2, try shardBytes(a, "{\"k\":\"4\"}", 2, 8));
    try expectError(error.RepackStampMissing, stamp.checkPack(testing.allocator, io(), tmp.path, null, &.{}, &report));
    try testing.expect(std.mem.indexOf(u8, report.text(), s2) != null);
}

test "repack stamp: the config editor replaces an existing member in place and keeps every other byte" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const raw = "{\"a\": 1, \"pack_revision\": {\"id\": \"1.0\", \"unstamped\": []}, \"z\": {\"pack_revision\": 5}}";
    try testing.expectEqualStrings(
        "{\"a\": 1, \"pack_revision\": {\"id\": \"2.0\", \"unstamped\": [\"x.safetensors\"]}, \"z\": {\"pack_revision\": 5}}",
        try stamp.stampedConfig(a, raw, "2.0", &.{"x.safetensors"}),
    );
    try expectError(error.InvalidConfig, stamp.stampedConfig(a, "[1]", "2.0", &.{}));
    try testing.expectEqualStrings("{\"a\":1,\"pack_revision\": {\"id\": \"2.0\", \"unstamped\": []}}", try stamp.stampedConfig(a, "{\"a\":1}", "2.0", &.{}));
}

test "repack stamp: the command line takes the documented options and refuses the rest" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const plain = try stamp.parseArgs(a, &.{"pack"});
    try testing.expect(!plain.stamping());
    const full = try stamp.parseArgs(a, &.{ "pack", "--pack-revision", "2.0", "--shards", "a*", "--shards", "b", "--unstamped", "c" });
    try testing.expectEqualStrings("2.0", full.id.?);
    try testing.expectEqual(@as(usize, 2), full.shards.len);
    try testing.expectEqual(@as(usize, 1), full.unstamped.len);
    const chk = try stamp.parseArgs(a, &.{ "--check", "pack" });
    try testing.expect(chk.check and chk.id == null);
    for ([_][]const []const u8{
        &.{},
        &.{ "pack", "--bogus" },
        &.{ "pack", "--pack-revision" },
        &.{ "pack", "--shards", "a" },
        &.{ "pack", "--unstamped", "a" },
        &.{ "pack", "--pack-revision", "2.0", "--pack-revision", "3.0" },
        &.{ "pack", "other" },
        &.{ "pack", "--check", "--unstamped", "a" },
        &.{ "pack", "--pack-revision", "bad id" },
    }) |args| try expectError(error.RepackBadArgs, stamp.parseArgs(a, args));
}

test "M-09: repack resolvePack refuses short name when HOME is unset instead of /tmp, while accepting absolute paths" {
    const a = testing.allocator;
    const abs = try repack.resolvePack(a, io(), "/nonexistent/pack", null);
    defer a.free(abs);
    try testing.expectEqualStrings("/nonexistent/pack", abs);
    try expectError(error.HomeNotSet, repack.resolvePack(a, io(), @import("cli.zig").aliases()[0].name, null));
}

fn makeRoutedShard(a: std.mem.Allocator, layer: usize) ![]u8 {
    var hdr: std.ArrayList(u8) = .empty;
    var body: std.ArrayList(u8) = .empty;
    try hdr.appendSlice(a, "{\"__metadata__\":{\"k\":\"4\",\"codebook\":\"pair1\",\"window\":\"16\"}");
    const projs = [_]struct { name: []const u8, in_t: usize, out_t: usize, suh_w: usize, svh_w: usize }{
        .{ .name = "gate_proj", .in_t = 16, .out_t = 8, .suh_w = 256, .svh_w = 128 },
        .{ .name = "up_proj", .in_t = 16, .out_t = 8, .suh_w = 256, .svh_w = 128 },
        .{ .name = "down_proj", .in_t = 8, .out_t = 16, .suh_w = 128, .svh_w = 256 },
    };
    for (projs) |p| {
        const t_bytes = p.in_t * p.out_t * 64 * 2;
        try hdr.print(a, ",\"model.layers.{d}.mlp.switch_mlp.{s}.g0.trellis\":{{\"dtype\":\"U16\",\"shape\":[1,{d},{d},64],\"data_offsets\":[{d},{d}]}}", .{ layer, p.name, p.in_t, p.out_t, body.items.len, body.items.len + t_bytes });
        try body.appendNTimes(a, 0x11, t_bytes);
        const suh_bytes = p.suh_w * 2;
        try hdr.print(a, ",\"model.layers.{d}.mlp.switch_mlp.{s}.g0.suh\":{{\"dtype\":\"F16\",\"shape\":[1,{d}],\"data_offsets\":[{d},{d}]}}", .{ layer, p.name, p.suh_w, body.items.len, body.items.len + suh_bytes });
        try body.appendNTimes(a, 0x22, suh_bytes);
        const svh_bytes = p.svh_w * 2;
        try hdr.print(a, ",\"model.layers.{d}.mlp.switch_mlp.{s}.g0.svh\":{{\"dtype\":\"F16\",\"shape\":[1,{d}],\"data_offsets\":[{d},{d}]}}", .{ layer, p.name, p.svh_w, body.items.len, body.items.len + svh_bytes });
        try body.appendNTimes(a, 0x33, svh_bytes);
    }
    try hdr.append(a, '}');
    const out = try a.alloc(u8, 8 + hdr.items.len + body.items.len);
    std.mem.writeInt(u64, out[0..8], hdr.items.len, .little);
    @memcpy(out[8..][0..hdr.items.len], hdr.items);
    @memcpy(out[8 + hdr.items.len ..], body.items);
    return out;
}

fn appendRoutedWeightMap(a: std.mem.Allocator, out: *std.ArrayList(u8), first: *bool, layer: usize, shard_name: []const u8) !void {
    for ([_][]const u8{ "gate_proj", "up_proj", "down_proj" }) |p| {
        for ([_][]const u8{ "trellis", "suh", "svh" }) |leaf| {
            if (!first.*) try out.append(a, ',');
            first.* = false;
            try out.print(a, "\"model.layers.{d}.mlp.switch_mlp.{s}.g0.{s}\":\"{s}\"", .{ layer, p, leaf, shard_name });
        }
    }
}

test "V2-07: repackPack exact suffix strip prevents __pad__ stem collisions across distinct shards" {
    repack.skip_fsync_for_test = true;
    defer repack.skip_fsync_for_test = false;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = try Tmp.make();
    defer tmp.deinit();

    const cfg =
        \\{
        \\ "model_type": "deepseek_v41",
        \\ "text_config": {"hidden_size": 256, "moe_intermediate_size": 128},
        \\ "expert_quant": {"format": "stq", "k": 4.0, "codebook": "pair1", "window": 16, "codebook_table": "pair1-w16-v1", "codebook_digest": "c089b4eb"}
        \\}
        \\
    ;
    try writeFile(tmp.path, "config.json", cfg);

    // Distinct shards whose stems differ only in characters from ".safetensors".
    const s_a = "experts-a.safetensors";
    const s_e = "experts-e.safetensors";
    try writeFile(tmp.path, s_a, try makeRoutedShard(a, 0));
    try writeFile(tmp.path, s_e, try makeRoutedShard(a, 1));

    var idx: std.ArrayList(u8) = .empty;
    try idx.appendSlice(a, "{\"weight_map\":{");
    var first = true;
    try appendRoutedWeightMap(a, &idx, &first, 0, s_a);
    try appendRoutedWeightMap(a, &idx, &first, 1, s_e);
    try idx.appendSlice(a, "}}\n");
    try writeFile(tmp.path, "model.safetensors.index.json", idx.items);

    const outcome = try repack.repackPack(testing.allocator, io(), tmp.path, .{ .workers = 1, .free_bytes = 2 << 30 });
    try testing.expectEqual(repack.Outcome.repacked, outcome);

    const new_idx = try readFile(a, tmp.path, "model.safetensors.index.json");
    const parsed = try std.json.parseFromSliceLeaky(std.json.Value, a, new_idx, .{ .duplicate_field_behavior = .@"error" });
    const wm = parsed.object.get("weight_map").?.object;
    try testing.expectEqualStrings(s_a, wm.get("__pad__.experts-a.0").?.string);
    try testing.expectEqualStrings(s_e, wm.get("__pad__.experts-e.0").?.string);
}

test "V2-10: repack_stamp equalExceptStamp accepts non-first __metadata__ key order" {
    repack.skip_fsync_for_test = true;
    defer repack.skip_fsync_for_test = false;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = try Tmp.make();
    defer tmp.deinit();

    try writeFile(tmp.path, "config.json", "{\"model_type\":\"tiny\"}\n");
    const hdr = "{\"a.weight\":{\"dtype\":\"U8\",\"shape\":[4],\"data_offsets\":[0,4]},\"__metadata__\":{\"format\":\"pt\"}}";
    var raw: [8 + hdr.len + 4]u8 = undefined;
    std.mem.writeInt(u64, raw[0..8], hdr.len, .little);
    @memcpy(raw[8..][0..hdr.len], hdr);
    @memcpy(raw[8 + hdr.len ..], "ABCD");
    try writeFile(tmp.path, "model-00001-of-00001.safetensors", &raw);

    const report = try run(tmp.path, .{ .id = "2.0" });
    try testing.expectEqual(@as(usize, 1), report.stamped);
    const stamped = try readFile(a, tmp.path, "model-00001-of-00001.safetensors");
    try testing.expectEqualStrings("2.0", (try stampOf(a, stamped)).?);
    try testing.expectEqualStrings("ABCD", dataOf(stamped));
    var check_rep: stamp.Report = .{};
    try stamp.checkPack(testing.allocator, io(), tmp.path, "2.0", &.{}, &check_rep);
    try testing.expectEqual(@as(usize, 1), check_rep.stamped);
}

test "V2-11: repack_stamp discovers 1-level subdir shards and indexed nested shards matching pack_stamp" {
    repack.skip_fsync_for_test = true;
    defer repack.skip_fsync_for_test = false;
    const pack_stamp = @import("pack_stamp.zig");
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    // Case 1: unindexed pack with 1-level-deep subdir shard mtp/weights.safetensors.
    {
        var tmp = try Tmp.make();
        defer tmp.deinit();
        try writeFile(tmp.path, "config.json", "{\"model_type\":\"tiny\"}\n");
        try writeFile(tmp.path, "model-00001-of-00001.safetensors", try shardBytes(a, null, 1, 8));
        try tmp.tmp.dir.createDirPath(io(), "mtp");
        try writeFile(tmp.path, "mtp/weights.safetensors", try shardBytes(a, null, 2, 8));

        const report = try run(tmp.path, .{ .id = "2.0" });
        try testing.expectEqual(@as(usize, 2), report.stamped);
        var check_rep: stamp.Report = .{};
        try stamp.checkPack(testing.allocator, io(), tmp.path, "2.0", &.{}, &check_rep);
        try testing.expectEqual(@as(usize, 2), check_rep.stamped);

        // Loader's pack_stamp.verify must accept the freshly stamped pack.
        const cfg_raw = try readFile(a, tmp.path, "config.json");
        const parsed = try std.json.parseFromSliceLeaky(std.json.Value, a, cfg_raw, .{});
        var rev = (try pack_stamp.fromConfig(testing.allocator, parsed.object)).?;
        defer rev.deinit(testing.allocator);
        try pack_stamp.verify(io(), testing.allocator, tmp.path, rev);
    }

    // Case 2: indexed nested shard weights/model.safetensors with stale revision is caught by checkPack,
    // and unstamped matches both basename and pack-relative path.
    {
        var tmp = try Tmp.make();
        defer tmp.deinit();
        try writeFile(tmp.path, "config.json", "{\"pack_revision\":{\"id\":\"3\",\"unstamped\":[]}}\n");
        try tmp.tmp.dir.createDirPath(io(), "weights");
        try writeFile(tmp.path, "weights/model.safetensors", try shardBytes(a, "{\"pack_revision\":\"2\"}", 3, 8));
        try writeFile(tmp.path, "model.safetensors.index.json", "{\"weight_map\":{\"w\":\"weights/model.safetensors\"}}");

        var report: stamp.Report = .{};
        try expectError(error.RepackStampConflict, stamp.checkPack(testing.allocator, io(), tmp.path, "3", &.{}, &report));

        // Basename in unstamped admits the nested shard (consistent with pack_stamp.Revision.isUnstamped).
        try writeFile(tmp.path, "config.json", "{\"pack_revision\":{\"id\":\"3\",\"unstamped\":[\"model.safetensors\"]}}\n");
        try stamp.checkPack(testing.allocator, io(), tmp.path, "3", &.{}, &report);
        try testing.expectEqual(@as(usize, 0), report.stamped);

        // Indexed directory path is skipped instead of being treated as a shard file.
        try writeFile(tmp.path, "config.json", "{\"pack_revision\":{\"id\":\"3\",\"unstamped\":[]}}\n");
        try writeFile(tmp.path, "weights/model.safetensors", try shardBytes(a, "{\"pack_revision\":\"3\"}", 3, 8));
        try writeFile(tmp.path, "model.safetensors.index.json", "{\"weight_map\":{\"w\":\"weights/model.safetensors\",\"dir\":\"weights\"}}");
        try stamp.checkPack(testing.allocator, io(), tmp.path, "3", &.{}, &report);
        try testing.expectEqual(@as(usize, 1), report.stamped);

        // Unsafe path traversal in index is refused.
        try writeFile(tmp.path, "model.safetensors.index.json", "{\"weight_map\":{\"w\":\"../outside.safetensors\"}}");
        try expectError(error.InvalidSafetensorsIndex, stamp.checkPack(testing.allocator, io(), tmp.path, "3", &.{}, &report));
    }
}

test "V2-12: repackPack accepts valid indexed subdir shards and rejects unsafe paths or empty weight_map" {
    repack.skip_fsync_for_test = true;
    defer repack.skip_fsync_for_test = false;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = try Tmp.make();
    defer tmp.deinit();

    const cfg =
        \\{
        \\ "model_type": "deepseek_v41",
        \\ "text_config": {"hidden_size": 256, "moe_intermediate_size": 128},
        \\ "expert_quant": {"format": "stq", "k": 4.0, "codebook": "pair1", "window": 16, "codebook_table": "pair1-w16-v1", "codebook_digest": "c089b4eb"}
        \\}
        \\
    ;
    try writeFile(tmp.path, "config.json", cfg);
    try tmp.tmp.dir.createDirPath(io(), "weights");
    try tmp.tmp.dir.createDirPath(io(), "mtp");
    try writeFile(tmp.path, "weights/experts-0.safetensors", try makeRoutedShard(a, 0));
    try writeFile(tmp.path, "mtp/weights.safetensors", try shardBytes(a, null, 5, 8));

    // Unsafe traversal path rejected.
    try writeFile(tmp.path, "model.safetensors.index.json", "{\"weight_map\":{\"x\":\"../escape.safetensors\"}}");
    try expectError(error.InvalidSafetensorsIndex, repack.repackPack(testing.allocator, io(), tmp.path, .{ .workers = 1, .free_bytes = 2 << 30 }));

    // Empty weight_map rejected.
    try writeFile(tmp.path, "model.safetensors.index.json", "{\"weight_map\":{}}");
    try expectError(error.InvalidSafetensorsIndex, repack.repackPack(testing.allocator, io(), tmp.path, .{ .workers = 1, .free_bytes = 2 << 30 }));

    // Valid pack-relative subdir shards (both routed and plain) succeed.
    var idx: std.ArrayList(u8) = .empty;
    try idx.appendSlice(a, "{\"metadata\":{},\"weight_map\":{");
    var first = true;
    try appendRoutedWeightMap(a, &idx, &first, 0, "weights/experts-0.safetensors");
    try idx.appendSlice(a, ",\"a.weight\":\"mtp/weights.safetensors\"}}");
    try writeFile(tmp.path, "model.safetensors.index.json", idx.items);

    const out = try repack.repackPack(testing.allocator, io(), tmp.path, .{ .workers = 1, .free_bytes = 2 << 30 });
    try testing.expectEqual(repack.Outcome.repacked, out);
    const new_idx = try readFile(a, tmp.path, "model.safetensors.index.json");
    const parsed = try std.json.parseFromSliceLeaky(std.json.Value, a, new_idx, .{ .duplicate_field_behavior = .@"error" });
    const wm = parsed.object.get("weight_map").?.object;
    try testing.expectEqualStrings("weights/experts-0.safetensors", wm.get("__pad__.weights_experts-0.0").?.string);
}

test "V2-13: repack.newConfig targets only top-level expert_quant and handles empty objects and escapes" {
    repack.skip_fsync_for_test = true;
    defer repack.skip_fsync_for_test = false;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    // Direct unit checks: empty object omits trailing comma; escaped key is matched; string literal ignored.
    const empty_out = try repack.newConfig(a, "{\"notes\": \"\\\"expert_quant\\\": {}\", \"expert_quant\": {}}");
    const empty_parsed = try std.json.parseFromSliceLeaky(std.json.Value, a, empty_out, .{ .duplicate_field_behavior = .@"error" });
    try testing.expectEqualStrings("pair_major", empty_parsed.object.get("expert_quant").?.object.get("tile_order").?.string);

    const esc_out = try repack.newConfig(a, "{\"expert\\u005fquant\": {\"format\": \"stq\"}}");
    const esc_parsed = try std.json.parseFromSliceLeaky(std.json.Value, a, esc_out, .{ .duplicate_field_behavior = .@"error" });
    try testing.expectEqualStrings("pair_major", esc_parsed.object.get("expert_quant").?.object.get("tile_order").?.string);

    // End-to-end repackPack with nested `"notes": {"expert_quant": {}}` before top-level `expert_quant`.
    var tmp = try Tmp.make();
    defer tmp.deinit();
    const cfg =
        \\{
        \\ "model_type": "deepseek_v41",
        \\ "notes": {"expert_quant": {}},
        \\ "text_config": {"hidden_size": 256, "moe_intermediate_size": 128},
        \\ "expert_quant": {"format": "stq", "k": 4.0, "codebook": "pair1", "window": 16, "codebook_table": "pair1-w16-v1", "codebook_digest": "c089b4eb"}
        \\}
        \\
    ;
    try writeFile(tmp.path, "config.json", cfg);
    try writeFile(tmp.path, "model-00001-of-00001.safetensors", try makeRoutedShard(a, 0));
    var idx: std.ArrayList(u8) = .empty;
    try idx.appendSlice(a, "{\"weight_map\":{");
    var first = true;
    try appendRoutedWeightMap(a, &idx, &first, 0, "model-00001-of-00001.safetensors");
    try idx.appendSlice(a, "}}");
    try writeFile(tmp.path, "model.safetensors.index.json", idx.items);

    const out = try repack.repackPack(testing.allocator, io(), tmp.path, .{ .workers = 1, .free_bytes = 2 << 30 });
    try testing.expectEqual(repack.Outcome.repacked, out);
    const updated_cfg = try readFile(a, tmp.path, "config.json");
    const parsed_cfg = try std.json.parseFromSliceLeaky(std.json.Value, a, updated_cfg, .{ .duplicate_field_behavior = .@"error" });
    try testing.expectEqual(@as(usize, 0), parsed_cfg.object.get("notes").?.object.get("expert_quant").?.object.count());
    try testing.expectEqualStrings("pair_major", parsed_cfg.object.get("expert_quant").?.object.get("tile_order").?.string);
}

test "V2-14: stampedHead, stampPack, and repack.Info.read accept __metadata__: null" {
    repack.skip_fsync_for_test = true;
    defer repack.skip_fsync_for_test = false;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    // Unit check on stampedHead with __metadata__: null.
    const raw_hdr = "{\"__metadata__\":null,\"w\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,8]}}";
    const head = try stamp.stampedHead(a, raw_hdr, "2.0", 8 + raw_hdr.len);
    const parsed = try std.json.parseFromSliceLeaky(std.json.Value, a, head[8..], .{});
    try testing.expectEqualStrings("2.0", parsed.object.get("__metadata__").?.object.get("pack_revision").?.string);

    // End-to-end stampPack + checkPack on a shard with __metadata__: null (exercises equalExceptStamp).
    {
        var tmp = try Tmp.make();
        defer tmp.deinit();
        try writeFile(tmp.path, "config.json", "{\"model_type\":\"tiny\"}\n");
        try writeFile(tmp.path, "model.safetensors", try shardBytes(a, "null", 4, 8));
        const rep = try run(tmp.path, .{ .id = "2.0" });
        try testing.expectEqual(@as(usize, 1), rep.stamped);
        var check_rep: stamp.Report = .{};
        try stamp.checkPack(testing.allocator, io(), tmp.path, "2.0", &.{}, &check_rep);
        try testing.expectEqual(@as(usize, 1), check_rep.stamped);
    }

    // End-to-end repackPack with a plain shard carrying __metadata__: null (exercises repack.Info.read).
    {
        var tmp = try Tmp.make();
        defer tmp.deinit();
        const cfg =
            \\{
            \\ "model_type": "deepseek_v41",
            \\ "text_config": {"hidden_size": 256, "moe_intermediate_size": 128},
            \\ "expert_quant": {"format": "stq", "k": 4.0, "codebook": "pair1", "window": 16, "codebook_table": "pair1-w16-v1", "codebook_digest": "c089b4eb"}
            \\}
            \\
        ;
        try writeFile(tmp.path, "config.json", cfg);
        try writeFile(tmp.path, "experts.safetensors", try makeRoutedShard(a, 0));
        try writeFile(tmp.path, "plain.safetensors", try shardBytes(a, "null", 5, 8));
        var idx: std.ArrayList(u8) = .empty;
        try idx.appendSlice(a, "{\"weight_map\":{");
        var first = true;
        try appendRoutedWeightMap(a, &idx, &first, 0, "experts.safetensors");
        try idx.appendSlice(a, ",\"a.weight\":\"plain.safetensors\"}}");
        try writeFile(tmp.path, "model.safetensors.index.json", idx.items);

        const out = try repack.repackPack(testing.allocator, io(), tmp.path, .{ .workers = 1, .free_bytes = 2 << 30 });
        try testing.expectEqual(repack.Outcome.repacked, out);
    }
}

test "V2-15: repack_stamp configRevision treats pack_revision.unstamped as optional" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = try Tmp.make();
    defer tmp.deinit();

    try writeFile(tmp.path, "config.json", "{\"model_type\":\"tiny\",\"pack_revision\":{\"id\":\"2.0\"}}\n");
    try writeFile(tmp.path, "model.safetensors", try shardBytes(a, "{\"pack_revision\":\"2.0\"}", 1, 8));
    var report: stamp.Report = .{};
    try stamp.checkPack(testing.allocator, io(), tmp.path, "2.0", &.{}, &report);
    try testing.expectEqual(@as(usize, 1), report.stamped);

    // Empty id is still rejected.
    try writeFile(tmp.path, "config.json", "{\"model_type\":\"tiny\",\"pack_revision\":{\"id\":\"\"}}\n");
    try expectError(error.InvalidConfig, stamp.checkPack(testing.allocator, io(), tmp.path, null, &.{}, &report));
}

test "V2-29: stampedConfig replaces JSON-escaped pack_revision key instead of duplicating" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const raw = "{\"pack\\u005frevision\":{\"id\":\"1.0\",\"unstamped\":[]}}";
    const updated = try stamp.stampedConfig(a, raw, "2.0", &.{"x.safetensors"});
    const parsed = try std.json.parseFromSliceLeaky(std.json.Value, a, updated, .{ .duplicate_field_behavior = .@"error" });
    const pr = parsed.object.get("pack_revision").?.object;
    try testing.expectEqualStrings("2.0", pr.get("id").?.string);
    try testing.expectEqual(@as(usize, 1), pr.get("unstamped").?.array.items.len);
    try testing.expectEqualStrings("x.safetensors", pr.get("unstamped").?.array.items[0].string);
}

test "repack stamp: partial rerun preserves existing unstamped entries and unions new ones" {
    repack.skip_fsync_for_test = true;
    defer repack.skip_fsync_for_test = false;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = try Tmp.make();
    defer tmp.deinit();
    try makePack(a, tmp.path);
    try writeFile(tmp.path, "shared.bin", try shardBytes(a, null, 9, 8));
    const target = try std.fmt.allocPrintSentinel(a, "{s}/shared.bin", .{tmp.path}, 0);
    const link = try std.fmt.allocPrintSentinel(a, "{s}/{s}", .{ tmp.path, linked_name }, 0);
    try testing.expectEqual(@as(c_int, 0), symlink(target.ptr, link.ptr));
    const linked_before = try readFile(a, tmp.path, "shared.bin");

    // Initial partial stamp marks the symlink shard unstamped and stamps s1.
    var r = try run(tmp.path, .{ .id = "2.0", .shards = &.{s1}, .unstamped = &.{linked_name} });
    try testing.expectEqual(@as(usize, 1), r.stamped);

    // Partial rerun on s2 without repeating --unstamped must succeed without clobbering linked_name.
    r = try run(tmp.path, .{ .id = "2.0", .shards = &.{s2} });
    try testing.expectEqual(@as(usize, 1), r.stamped);
    {
        const cfg = try std.json.parseFromSliceLeaky(std.json.Value, a, try readFile(a, tmp.path, "config.json"), .{});
        const un = cfg.object.get("pack_revision").?.object.get("unstamped").?.array.items;
        try testing.expectEqual(@as(usize, 1), un.len);
        try testing.expectEqualStrings(linked_name, un[0].string);
    }

    // Rerun adding a duplicate of linked_name plus s3 preserves order and deduplicates.
    r = try run(tmp.path, .{ .id = "2.0", .shards = &.{"*"}, .unstamped = &.{ linked_name, s3 } });
    try testing.expectEqual(@as(usize, 0), r.stamped);
    try testing.expectEqual(@as(usize, 2), r.skipped);
    try testing.expect(null == try stampOf(a, try readFile(a, tmp.path, s3)));
    try testing.expect(std.mem.eql(u8, linked_before, try readFile(a, tmp.path, "shared.bin")));
    {
        const cfg = try std.json.parseFromSliceLeaky(std.json.Value, a, try readFile(a, tmp.path, "config.json"), .{});
        const un = cfg.object.get("pack_revision").?.object.get("unstamped").?.array.items;
        try testing.expectEqual(@as(usize, 2), un.len);
        try testing.expectEqualStrings(linked_name, un[0].string);
        try testing.expectEqualStrings(s3, un[1].string);
    }
    try stamp.checkPack(testing.allocator, io(), tmp.path, "2.0", &.{}, &r);
}
