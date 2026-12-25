//! APFS zero-byte `clonefile` + offset `pwrite` shard exporter and bit-exact pack verifier.
//! Owned exclusively by Slice 1 (`tune-core-io-dp-optim`).
const std = @import("std");
const expectError = @import("../core/test_expect.zig").expectError;
const types = @import("tune_types.zig");

pub const ExportSummary = struct {
    cloned_shards: usize = 0,
    patched_shards: usize = 0,
    tuned_tensors: usize = 0,
    code_tensors_verified: usize = 0,
};

pub const VerifySummary = struct {
    tensors_checked: usize = 0,
    code_tensors_identical: usize = 0,
    tuned_tensors: usize = 0,
};

const pack = @import("../core/pack.zig");
const shard = @import("../core/shard.zig");
const Dir = std.Io.Dir;
const File = std.Io.File;
const manifest = "tune-manifest.json";
const block = 1 << 20;
const eql = std.mem.eql;
const PatchMap = std.StringHashMap(?*const types.OwnedPatch);

fn isCode(name: []const u8) bool {
    return std.ascii.endsWithIgnoreCase(name, ".trellis") or std.ascii.endsWithIgnoreCase(name, ".trellis_pm");
}
fn isCodeDtype(dt: []const u8) bool {
    for ([_][]const u8{ "I8", "U8", "I16", "U16", "I32", "U32", "I64", "U64", "F8_E4M3", "F8_E4M3FN", "F8_E8M0" }) |code| {
        if (std.ascii.eqlIgnoreCase(dt, code)) return true;
    }
    return false;
}

fn isShard(path: []const u8) bool {
    return std.mem.endsWith(u8, path, ".safetensors");
}

const Tensor = struct {
    name: []const u8,
    dtype: []const u8,
    shape: []const usize,
    start: u64,
    end: u64,

    fn earlier(_: void, x: Tensor, y: Tensor) bool {
        return x.start < y.start or (x.start == y.start and x.end < y.end);
    }
};

// Only the header is resident. Sorting also prevents overlapping offsets from aliasing frozen codes.
fn tensors(arena: std.mem.Allocator, io: std.Io, file: File, size: u64) ![]Tensor {
    var len: [8]u8 = undefined;
    try pack.readAllChunked(file, io, &len, 0, block);
    const n = std.mem.readInt(u64, &len, .little);
    if (n > 64 << 20 or n + 8 > size) return error.InvalidHeader;
    const raw = try arena.alloc(u8, n);
    try pack.readAllChunked(file, io, raw, 8, block);
    const root = try std.json.parseFromSliceLeaky(std.json.Value, arena, raw, .{});
    if (root != .object) return error.InvalidHeader;
    const Entry = struct { dtype: []const u8, shape: []const usize, data_offsets: [2]u64 };
    var list: std.ArrayList(Tensor) = .empty;
    var it = root.object.iterator();
    while (it.next()) |item| {
        const name = item.key_ptr.*;
        if (eql(u8, name, "__metadata__")) continue;
        const e = try std.json.parseFromValueLeaky(Entry, arena, item.value_ptr.*, .{ .ignore_unknown_fields = true });
        const lo, const hi = e.data_offsets;
        if (lo > hi or hi > size - 8 - n) return error.InvalidHeader;
        try list.append(arena, .{ .name = name, .dtype = e.dtype, .shape = e.shape, .start = 8 + n + lo, .end = 8 + n + hi });
    }
    std.mem.sortUnstable(Tensor, list.items, {}, Tensor.earlier);
    var prev: u64 = 8 + n;
    for (list.items) |entry| {
        if (entry.start < prev) return error.InvalidHeader;
        prev = entry.end;
    }
    return list.items;
}

extern "c" fn fclonefileat(src: c_int, dir: c_int, name: [*:0]const u8, flags: u32) c_int;

fn privateCopy(io: std.Io, src: File, entry: Dir.Walker.Entry, out: Dir, tmp: [:0]const u8) !bool {
    if (fclonefileat(src.handle, out.handle, tmp.ptr, 0) == 0) return true;
    switch (std.posix.errno(-1)) {
        .XDEV, .OPNOTSUPP, .INVAL, .NOSYS => {},
        else => return error.CloneFailed,
    }
    try entry.dir.copyFile(entry.basename, out, tmp, io, .{ .replace = false });
    return false;
}

fn patchShard(a: std.mem.Allocator, io: std.Io, entry: Dir.Walker.Entry, out: Dir, patches: *PatchMap, summary: *ExportSummary) !void {
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const mem = arena.allocator();
    const src = try entry.dir.openFile(io, entry.basename, .{ .follow_symlinks = false });
    defer src.close(io);
    const before = try src.stat(io);
    const list = try tensors(mem, io, src, before.size);
    var count: usize = 0;
    for (list) |t| {
        const p = (patches.get(t.name) orelse continue) orelse return error.InvalidPatch;
        if (p.ndim > p.shape.len or !eql(u8, p.dtype, t.dtype) or !eql(usize, p.shape[0..p.ndim], t.shape) or p.bytes.len != t.end - t.start) return error.InvalidPatch;
        var bytes: usize = if (eql(u8, p.dtype, "F32")) 4 else if (eql(u8, p.dtype, "F16") or eql(u8, p.dtype, "BF16")) 2 else return error.InvalidPatch;
        for (t.shape) |dim| bytes = try std.math.mul(usize, bytes, dim);
        if (bytes != p.bytes.len) return error.InvalidPatch;
        count += 1;
    }
    const tmp = try std.fmt.allocPrintSentinel(mem, "{s}.tune.tmp", .{entry.path}, 0);
    const cloned = try privateCopy(io, src, entry, out, tmp);
    errdefer out.deleteFile(io, tmp) catch {};
    const copy = try out.openFile(io, tmp, .{ .follow_symlinks = false });
    defer copy.close(io);
    const stat = try copy.stat(io);
    if (stat.inode == before.inode or stat.nlink != 1 or stat.size != before.size) return error.UnsafeClone;
    const dst = if (count == 0) copy else blk: {
        const mode = stat.permissions.toMode();
        if (mode & 0o200 == 0) try copy.setPermissions(io, .fromMode(mode | 0o200));
        const writable = try out.openFile(io, tmp, .{ .mode = .read_write, .follow_symlinks = false });
        errdefer writable.close(io);
        const reopened = try writable.stat(io);
        if (reopened.inode != stat.inode or reopened.nlink != 1 or reopened.size != stat.size) return error.UnsafeClone;
        break :blk writable;
    };
    defer if (count != 0) dst.close(io);
    for (list) |t| {
        const p = (patches.get(t.name) orelse continue) orelse return error.InvalidPatch;
        var at: usize = 0;
        while (at < p.bytes.len) : (at += pack.read_chunk) {
            try dst.writePositionalAll(io, p.bytes[at..][0..@min(pack.read_chunk, p.bytes.len - at)], t.start + at);
        }
    }
    try shard.fullSync(dst.handle);
    const after = try entry.dir.statFile(io, entry.basename, .{});
    if (before.inode != after.inode or before.size != after.size or before.mtime.nanoseconds != after.mtime.nanoseconds or before.ctime.nanoseconds != after.ctime.nanoseconds) return error.SourceChanged;
    try out.rename(tmp, out, entry.path, io);
    summary.cloned_shards += @intFromBool(cloned);
    if (count != 0) {
        summary.patched_shards += 1;
        summary.tuned_tensors += count;
    }
}

pub fn writeTunedPack(a: std.mem.Allocator, io: std.Io, src_pack_dir: []const u8, out_dir: []const u8, patches: []const types.OwnedPatch, manifest_json: []const u8) !ExportSummary {
    var map = PatchMap.init(a);
    defer map.deinit();
    for (patches) |*p| {
        if (isCode(p.tensor_name) or isCodeDtype(p.dtype)) return error.CodePatchRefused;
        if (try map.fetchPut(p.tensor_name, p) != null) return error.DuplicatePatch;
    }
    const src = try Dir.cwd().openDir(io, src_pack_dir, .{ .iterate = true });
    defer src.close(io);
    const root = try src.realPathFileAlloc(io, ".", a);
    defer a.free(root);
    const resolved = try canonicalPath(a, io, out_dir);
    defer a.free(resolved);
    if (overlaps(root, resolved)) return error.OverlappingPacks;
    const out = try pack.openOutputDir(io, resolved, false);
    defer out.close(io);
    const dest = try out.realPathFileAlloc(io, ".", a);
    defer a.free(dest);
    if (overlaps(root, dest)) return error.OverlappingPacks;
    var walker = try src.walk(a);
    defer walker.deinit();
    var summary = ExportSummary{};
    while (try walker.next(io)) |entry| {
        if (eql(u8, entry.path, manifest)) continue;
        switch (entry.kind) {
            .directory => try out.createDir(io, entry.path, .default_dir),
            .file => if (isShard(entry.path)) {
                try patchShard(a, io, entry, out, &map, &summary);
            } else {
                try src.copyFile(entry.path, out, entry.path, io, .{ .replace = false });
            },
            else => return error.UnsupportedPackEntry,
        }
    }
    if (summary.tuned_tensors != patches.len) return error.MissingTensor;
    const verified = try verify(a, io, src_pack_dir, resolved, &map);
    summary.code_tensors_verified = verified.code_tensors_identical;
    try shard.writeAtomicSynced(io, out, manifest, manifest_json);
    return summary;
}

pub fn canonicalPath(a: std.mem.Allocator, io: std.Io, path: []const u8) ![]u8 {
    const cwd = try Dir.cwd().realPathFileAlloc(io, ".", a);
    defer a.free(cwd);
    const absolute = if (std.fs.path.isAbsolute(path)) try a.dupe(u8, path) else try std.fs.path.join(a, &.{ cwd, path });
    defer a.free(absolute);
    const resolved = try resolveAncestor(a, io, absolute);
    // Cancelling a missing component can expose another existing symlink.
    if (std.mem.indexOf(u8, absolute, "/../") == null) return resolved;
    defer a.free(resolved);
    return resolveAncestor(a, io, resolved);
}

fn resolveAncestor(a: std.mem.Allocator, io: std.Io, absolute: []const u8) ![]u8 {
    var ancestor: []const u8 = absolute;
    while (true) {
        const real = Dir.cwd().realPathFileAlloc(io, ancestor, a) catch |err| switch (err) {
            error.FileNotFound => {
                ancestor = std.fs.path.dirname(ancestor) orelse return err;
                continue;
            },
            else => return err,
        };
        defer a.free(real);
        const tail = std.mem.trimStart(u8, absolute[ancestor.len..], "/");
        return std.fs.path.resolve(a, &.{ real, tail });
    }
}

pub fn overlaps(left: []const u8, right: []const u8) bool {
    return inside(left, right) or inside(right, left);
}

fn inside(root: []const u8, path: []const u8) bool {
    return std.mem.startsWith(u8, path, root) and (eql(u8, root, "/") or path.len == root.len or path[root.len] == '/');
}

pub fn verifyTunedPack(a: std.mem.Allocator, io: std.Io, src_pack_dir: []const u8, tuned_pack_dir: []const u8, tuned_names: []const []const u8) !VerifySummary {
    var names = PatchMap.init(a);
    defer names.deinit();
    for (tuned_names) |name| {
        if (isCode(name)) return error.CodePatchRefused;
        if (try names.fetchPut(name, null) != null) return error.DuplicatePatch;
    }
    return verify(a, io, src_pack_dir, tuned_pack_dir, &names);
}

fn compare(io: std.Io, left: File, right: File, buf: []u8, start: u64, end: u64, expected: ?[]const u8) !void {
    var pos = start;
    while (pos < end) {
        const n = @min(block, end - pos);
        const x = buf[0..n];
        const y = buf[block..][0..n];
        if (expected == null) try pack.readAllChunked(left, io, x, pos, block);
        try pack.readAllChunked(right, io, y, pos, block);
        if (!eql(u8, if (expected) |bytes| bytes[pos - start ..][0..n] else x, y)) return error.TensorMismatch;
        pos += n;
    }
}

fn verify(a: std.mem.Allocator, io: std.Io, src_dir: []const u8, out_dir: []const u8, names: *PatchMap) !VerifySummary {
    const src = try Dir.cwd().openDir(io, src_dir, .{ .iterate = true });
    defer src.close(io);
    const out = try Dir.cwd().openDir(io, out_dir, .{ .iterate = true });
    defer out.close(io);
    const buf = try a.alloc(u8, 2 * block);
    defer a.free(buf);
    var result = VerifySummary{};
    var walker = try src.walk(a);
    defer walker.deinit();
    var shards: usize = 0;
    while (try walker.next(io)) |entry| {
        if (entry.kind == .directory or eql(u8, entry.path, manifest)) continue;
        if (entry.kind != .file) return error.UnsupportedPackEntry;
        const left = try src.openFile(io, entry.path, .{ .follow_symlinks = false });
        defer left.close(io);
        const right = try out.openFile(io, entry.path, .{ .follow_symlinks = false });
        defer right.close(io);
        const size = (try left.stat(io)).size;
        if (size != (try right.stat(io)).size) return error.TensorMismatch;
        if (!isShard(entry.path)) {
            try compare(io, left, right, buf, 0, size, null);
            continue;
        }
        shards += 1;
        var arena = std.heap.ArenaAllocator.init(a);
        defer arena.deinit();
        var pos: u64 = 0;
        for (try tensors(arena.allocator(), io, left, size)) |t| {
            result.tensors_checked += 1;
            if (names.fetchRemove(t.name)) |match| {
                if (isCode(t.name) or isCodeDtype(t.dtype)) return error.CodePatchRefused;
                try compare(io, left, right, buf, pos, t.start, null);
                if (match.value) |patch| {
                    const bytes = patch.bytes;
                    if (bytes.len != t.end - t.start) return error.InvalidPatch;
                    try compare(io, left, right, buf, t.start, t.end, bytes);
                }
                pos = t.end;
                result.tuned_tensors += 1;
            } else if (isCode(t.name) or isCodeDtype(t.dtype)) {
                result.code_tensors_identical += 1;
            }
        }
        try compare(io, left, right, buf, pos, size, null);
    }
    var other = try out.walk(a);
    defer other.deinit();
    var out_shards: usize = 0;
    while (try other.next(io)) |entry| {
        if (entry.kind == .file and isShard(entry.path)) out_shards += 1;
    }
    if (shards == 0 or shards != out_shards or names.count() != 0) return error.MissingTensor;
    return result;
}

test "tune_host: private clone patch, immutable source, code refusal and single-bit detection" {
    const t = std.testing;
    const a = t.allocator;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDir(t.io, "src", .default_dir);
    const src = try tmp.dir.realPathFileAlloc(t.io, "src", a);
    defer a.free(src);
    const out = try std.fmt.allocPrint(a, "{s}-out", .{src});
    defer a.free(out);
    const file = "model.safetensors";
    var dir = try tmp.dir.openDir(t.io, "src", .{});
    defer dir.close(t.io);
    var builder = @import("../core/pack.zig").ShardBuilder.init(a);
    defer builder.deinit();
    const codes = [_][]const u8{ "U8", "U16", "U32", "F8_E4M3", "F8_E4M3FN", "F8_E8M0" };
    for (codes, [_]usize{ 1, 2, 4, 1, 1, 1 }) |dt, width| try builder.add(dt, dt, &.{1}, "1234"[0..width]);
    try builder.add("e.trellis_pm", "U8", &.{8}, "12345678");
    try builder.add("scale", "F16", &.{1}, "ab");
    try builder.flush(t.io, dir, file, &.{});
    try dir.writeFile(t.io, .{ .sub_path = "config.json", .data = "{}" });
    var bytes = "xy".*;
    var name = "scale".*;
    var patch = types.OwnedPatch{ .tensor_name = &name, .dtype = "F16", .shape = .{ 1, 0, 0, 0 }, .ndim = 1, .bytes = &bytes };
    for ([_][]const u8{ "e.trellis", "e.trellis_pm", "e.TreLLis_PM" }) |code| {
        patch.tensor_name = @constCast(code);
        try expectError(error.CodePatchRefused, writeTunedPack(a, t.io, src, out, &.{patch}, "{}"));
    }
    patch.tensor_name = &name;
    for (codes) |dt| {
        patch.dtype = dt;
        try expectError(error.CodePatchRefused, writeTunedPack(a, t.io, src, out, &.{patch}, "{}"));
    }
    patch.dtype = "F16";
    try expectError(error.FileNotFound, tmp.dir.access(t.io, "src-out", .{}));
    const original = try dir.openFile(t.io, file, .{});
    defer original.close(t.io);
    try original.setPermissions(t.io, .fromMode(0o444));
    const summary = try writeTunedPack(a, t.io, src, out, &.{patch}, "{}");
    try t.expectEqual(1, summary.patched_shards);
    try t.expectEqual(1, summary.cloned_shards);
    try t.expectEqual(1 + codes.len, summary.code_tensors_verified);
    try t.expectEqual(0o444, (try original.stat(t.io)).permissions.toMode() & 0o777);
    for (codes) |dt| try expectError(error.CodePatchRefused, verifyTunedPack(a, t.io, src, out, &.{ "scale", dt }));
    const before = try dir.readFileAlloc(t.io, file, a, .limited(4096));
    defer a.free(before);
    try t.expect(std.mem.endsWith(u8, before, "12345678ab"));
    const after = try tmp.dir.readFileAlloc(t.io, "src-out/" ++ file, a, .limited(4096));
    defer a.free(after);
    try t.expect(std.mem.endsWith(u8, after, "12345678xy"));
    const provenance = try tmp.dir.readFileAlloc(t.io, "src-out/tune-manifest.json", a, .limited(4096));
    defer a.free(provenance);
    try t.expectEqualStrings("{}", provenance);
    try expectError(error.MissingTensor, verifyTunedPack(a, t.io, src, out, &.{ "scale", "missing" }));
    const check = try verifyTunedPack(a, t.io, src, out, &.{"scale"});
    try t.expectEqual(2 + codes.len, check.tensors_checked);
    after[after.len - 10] ^= 1;
    try tmp.dir.writeFile(t.io, .{ .sub_path = "src-out/" ++ file, .data = after });
    try expectError(error.TensorMismatch, verifyTunedPack(a, t.io, src, out, &.{"scale"}));
}

test "tune_host: reject aliased output before creating any source subdirectory" {
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    try tmp.dir.createDir(t.io, "src", .default_dir);
    try tmp.dir.symLink(t.io, "src", "alias", .{});
    const root = try tmp.dir.realPathFileAlloc(t.io, ".", a);
    const src = try std.fs.path.join(a, &.{ root, "src" });
    const out = try std.fs.path.join(a, &.{ root, "alias/new/sub" });
    try expectError(error.OverlappingPacks, writeTunedPack(a, t.io, src, out, &.{}, "{}"));
    const indirect = try std.fs.path.join(a, &.{ root, "absent/../alias/new/sub" });
    try expectError(error.OverlappingPacks, writeTunedPack(a, t.io, src, indirect, &.{}, "{}"));
    try expectError(error.FileNotFound, tmp.dir.access(t.io, "src/new", .{}));
    try expectError(error.OverlappingPacks, writeTunedPack(a, t.io, src, root, &.{}, "{}"));
    try t.expect(inside("/", src));
}

test "tune_host: Mistral 5 consolidated export freezes PAIR1 and FAST6-G1" {
    const t = std.testing;
    const a = t.allocator;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDir(t.io, "src", .default_dir);
    const src = try tmp.dir.realPathFileAlloc(t.io, "src", a);
    defer a.free(src);
    const out = try std.fmt.allocPrint(a, "{s}-out", .{src});
    defer a.free(out);
    const dir = try tmp.dir.openDir(t.io, "src", .{});
    defer dir.close(t.io);
    for ([_][]const u8{ "params.json", "consolidated.safetensors.index.json", "tekken.json" }) |file|
        try dir.writeFile(t.io, .{ .sub_path = file, .data = "{}" });
    const file = "consolidated-00001-of-00001.safetensors";
    var builder = pack.ShardBuilder.init(a);
    defer builder.deinit();
    try builder.add("e.trellis_pm", "U16", &.{ 1, 1, 1, 2, 2 }, "pairpair");
    const names = [_][]const u8{ "e.svh", "e.suh", "q.scales", "norm.weight", "q.bias" };
    var patches: [names.len]types.OwnedPatch = undefined;
    var bytes = "abcdabcd".*;
    for (names, &patches) |name, *p| {
        try builder.add(name, "F32", &.{2}, "00000000");
        p.* = .{ .tensor_name = @constCast(name), .dtype = "F32", .shape = .{ 2, 0, 0, 0 }, .ndim = 1, .bytes = &bytes };
    }
    try builder.add("q.weight", "I32", &.{1}, "fast");
    try builder.flush(t.io, dir, file, &.{});
    var frozen = patches[0];
    frozen.tensor_name = @constCast("q.weight");
    frozen.dtype = "I32";
    try expectError(error.CodePatchRefused, writeTunedPack(a, t.io, src, out, &.{frozen}, "{}"));
    const summary = try writeTunedPack(a, t.io, src, out, &patches, "{}");
    try t.expectEqual(1, summary.cloned_shards);
    try t.expectEqual(2, summary.code_tensors_verified);
    try expectError(error.CodePatchRefused, verifyTunedPack(a, t.io, src, out, &.{"q.weight"}));
    const data = try tmp.dir.readFileAlloc(t.io, "src-out/" ++ file, a, .limited(4096));
    defer a.free(data);
    const first = data.len - 4 - bytes.len * names.len - 8;
    try t.expectEqualStrings("pairpair", data[first..][0..8]);
    try t.expectEqualStrings("fast", data[data.len - 4 ..]);
    for ([_]usize{ first, data.len - 4 }) |i| {
        data[i] ^= 1;
        try tmp.dir.writeFile(t.io, .{ .sub_path = "src-out/" ++ file, .data = data });
        try expectError(error.TensorMismatch, verifyTunedPack(a, t.io, src, out, &names));
        data[i] ^= 1;
    }
}

test "tune_host: Mistral 5 Flash 422B 41-shard FAST6-G1 embed/output and 52-layer export" {
    const t = std.testing;
    const a = t.allocator;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDir(t.io, "src", .default_dir);
    const src = try tmp.dir.realPathFileAlloc(t.io, "src", a);
    defer a.free(src);
    const out = try std.fmt.allocPrint(a, "{s}-out", .{src});
    defer a.free(out);
    const dir = try tmp.dir.openDir(t.io, "src", .{});
    defer dir.close(t.io);
    for ([_][]const u8{ "params.json", "consolidated.safetensors.index.json", "tekken.json" }) |meta_file|
        try dir.writeFile(t.io, .{ .sub_path = meta_file, .data = "{}" });

    const shard_count: usize = 41;
    var shard_name_buf: [64]u8 = undefined;
    for (1..shard_count + 1) |idx| {
        const shard_name = try std.fmt.bufPrint(&shard_name_buf, "consolidated-{d:0>5}-of-{d:0>5}.safetensors", .{ idx, shard_count });
        var builder = pack.ShardBuilder.init(a);
        defer builder.deinit();
        if (idx == 1) {
            try builder.add("tok_embeddings.weight", "I32", &.{2}, "emb0emb1");
            try builder.add("tok_embeddings.scales", "F32", &.{2}, "00000000");
            try builder.add("layers.0.moe.w1.trellis_pm", "U16", &.{ 1, 1, 1, 2, 2 }, "pair0000");
            try builder.add("layers.0.moe.w1.suh", "F32", &.{2}, "00000000");
        } else if (idx == shard_count) {
            try builder.add("layers.51.moe.w2.trellis_pm", "U16", &.{ 1, 1, 1, 2, 2 }, "pair0051");
            try builder.add("layers.51.moe.w2.svh", "F32", &.{2}, "00000000");
            try builder.add("norm.weight", "F32", &.{2}, "00000000");
            try builder.add("output.weight", "I32", &.{2}, "out0out1");
            try builder.add("output.scales", "F32", &.{2}, "00000000");
        } else {
            var code_name_buf: [64]u8 = undefined;
            const code_name = try std.fmt.bufPrint(&code_name_buf, "layers.{d}.moe.w1.trellis_pm", .{idx});
            try builder.add(code_name, "U16", &.{ 1, 1, 1, 2, 2 }, "pairmid!");
        }
        try builder.flush(t.io, dir, shard_name, &.{});
    }

    var new_bytes = "12345678".*;
    // Refuse patching FAST6-G1 I32 embed or output codes.
    const bad_embed = types.OwnedPatch{
        .tensor_name = @constCast("tok_embeddings.weight"),
        .dtype = "I32",
        .shape = .{ 2, 0, 0, 0 },
        .ndim = 1,
        .bytes = &new_bytes,
    };
    if (writeTunedPack(a, t.io, src, out, &.{bad_embed}, "{}")) |_| return error.TestExpectedError else |err| try t.expectEqual(error.CodePatchRefused, err);

    const tuned_names = [_][]const u8{
        "tok_embeddings.scales",
        "layers.0.moe.w1.suh",
        "layers.51.moe.w2.svh",
        "norm.weight",
        "output.scales",
    };
    var patches: [tuned_names.len]types.OwnedPatch = undefined;
    for (tuned_names, &patches) |name, *p| {
        p.* = .{ .tensor_name = @constCast(name), .dtype = "F32", .shape = .{ 2, 0, 0, 0 }, .ndim = 1, .bytes = &new_bytes };
    }
    const summary = try writeTunedPack(a, t.io, src, out, &patches, "{}");
    try t.expectEqual(shard_count, summary.cloned_shards);
    try t.expectEqual(@as(usize, 2), summary.patched_shards);
    try t.expectEqual(tuned_names.len, summary.tuned_tensors);
    // 2 FAST6-G1 I32 tensors (embed + output) + 41 PAIR1 U16 trellis_pm tensors = 43 code tensors verified.
    try t.expectEqual(@as(usize, 43), summary.code_tensors_verified);
    const check = try verifyTunedPack(a, t.io, src, out, &tuned_names);
    try t.expectEqual(@as(usize, 43), check.code_tensors_identical);
    try t.expectEqual(tuned_names.len, check.tuned_tensors);
}

test "tune_host: frozen I8 code tensors are refused, counted, and verified byte-for-byte" {
    const t = std.testing;
    const a = t.allocator;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDir(t.io, "src", .default_dir);
    const src = try tmp.dir.realPathFileAlloc(t.io, "src", a);
    defer a.free(src);
    const out = try std.fmt.allocPrint(a, "{s}-out", .{src});
    defer a.free(out);
    const file = "model.safetensors";
    var dir = try tmp.dir.openDir(t.io, "src", .{});
    defer dir.close(t.io);

    var builder = pack.ShardBuilder.init(a);
    defer builder.deinit();
    try builder.add("dense.weight", "I8", &.{4}, "code");
    try builder.add("scale", "F16", &.{1}, "ab");
    try builder.flush(t.io, dir, file, &.{});
    try dir.writeFile(t.io, .{ .sub_path = "config.json", .data = "{}" });

    var bad_bytes = "XXXX".*;
    const i8_patch = types.OwnedPatch{
        .tensor_name = @constCast("dense.weight"),
        .dtype = "I8",
        .shape = .{ 4, 0, 0, 0 },
        .ndim = 1,
        .bytes = &bad_bytes,
    };
    try expectError(error.CodePatchRefused, writeTunedPack(a, t.io, src, out, &.{i8_patch}, "{}"));
    try expectError(error.FileNotFound, tmp.dir.access(t.io, "src-out", .{}));

    var good_bytes = "xy".*;
    const f16_patch = types.OwnedPatch{
        .tensor_name = @constCast("scale"),
        .dtype = "F16",
        .shape = .{ 1, 0, 0, 0 },
        .ndim = 1,
        .bytes = &good_bytes,
    };
    const summary = try writeTunedPack(a, t.io, src, out, &.{f16_patch}, "{}");
    try t.expectEqual(@as(usize, 1), summary.code_tensors_verified);
    const check = try verifyTunedPack(a, t.io, src, out, &.{"scale"});
    try t.expectEqual(@as(usize, 1), check.code_tensors_identical);

    // Corrupt a frozen I8 byte: verifier must reject both untuned (TensorMismatch) and claimed-tuned (CodePatchRefused).
    const data = try tmp.dir.readFileAlloc(t.io, "src-out/" ++ file, a, .limited(4096));
    defer a.free(data);
    data[data.len - 6] ^= 1;
    try tmp.dir.writeFile(t.io, .{ .sub_path = "src-out/" ++ file, .data = data });
    try expectError(error.TensorMismatch, verifyTunedPack(a, t.io, src, out, &.{"scale"}));
    try expectError(error.CodePatchRefused, verifyTunedPack(a, t.io, src, out, &.{ "scale", "dense.weight" }));
}
