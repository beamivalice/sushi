//! APFS zero-byte `clonefile` + offset `pwrite` shard exporter and bit-exact pack verifier.
//! Owned exclusively by Slice 1 (`tune-core-io-dp-optim`).
const std = @import("std");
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

const pack = @import("pack.zig");
const shard = @import("shard.zig");
const Dir = std.Io.Dir;
const File = std.Io.File;
const manifest = "tune-manifest.json";
const block = 1 << 20;
const eql = std.mem.eql;
const PatchMap = std.StringHashMap(?*const types.OwnedPatch);

fn isCode(name: []const u8) bool {
    return std.mem.endsWith(u8, name, ".trellis") or std.mem.endsWith(u8, name, ".trellis_pm");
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
    const dst = try out.openFile(io, tmp, .{ .mode = if (count == 0) .read_only else .read_write, .follow_symlinks = false });
    defer dst.close(io);
    const stat = try dst.stat(io);
    if (stat.inode == before.inode or stat.nlink != 1 or stat.size != before.size) return error.UnsafeClone;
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
    if (count != 0) {
        summary.patched_shards += 1;
        summary.cloned_shards += @intFromBool(cloned);
        summary.tuned_tensors += count;
    }
}

pub fn writeTunedPack(a: std.mem.Allocator, io: std.Io, src_pack_dir: []const u8, out_dir: []const u8, patches: []const types.OwnedPatch, manifest_json: []const u8) !ExportSummary {
    var map = PatchMap.init(a);
    defer map.deinit();
    for (patches) |*p| {
        if (isCode(p.tensor_name)) return error.CodePatchRefused;
        if (try map.fetchPut(p.tensor_name, p) != null) return error.DuplicatePatch;
    }
    const src = try Dir.cwd().openDir(io, src_pack_dir, .{ .iterate = true });
    defer src.close(io);
    const root = try src.realPathFileAlloc(io, ".", a);
    defer a.free(root);
    const cwd = try Dir.cwd().realPathFileAlloc(io, ".", a);
    defer a.free(cwd);
    const resolved = try std.fs.path.resolve(a, &.{ cwd, out_dir });
    defer a.free(resolved);
    if (inside(root, resolved)) return error.OverlappingPacks;
    const out = try pack.openOutputDir(io, out_dir, false);
    defer out.close(io);
    const dest = try out.realPathFileAlloc(io, ".", a);
    defer a.free(dest);
    if (inside(root, dest)) return error.OverlappingPacks;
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
    const verified = try verify(a, io, src_pack_dir, out_dir, &map);
    summary.code_tensors_verified = verified.code_tensors_identical;
    try shard.writeAtomicSynced(io, out, manifest, manifest_json);
    return summary;
}

fn inside(root: []const u8, path: []const u8) bool {
    return std.mem.startsWith(u8, path, root) and (path.len == root.len or path[root.len] == '/');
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
                try compare(io, left, right, buf, pos, t.start, null);
                if (match.value) |patch| {
                    const bytes = patch.bytes;
                    if (bytes.len != t.end - t.start) return error.InvalidPatch;
                    try compare(io, left, right, buf, t.start, t.end, bytes);
                }
                pos = t.end;
                result.tuned_tensors += 1;
            } else if (isCode(t.name) or eql(u8, t.dtype, "U16") or eql(u8, t.dtype, "U32") or eql(u8, t.dtype, "U8") or eql(u8, t.dtype, "F8_E4M3")) {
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
    var builder = @import("pack.zig").ShardBuilder.init(a);
    defer builder.deinit();
    try builder.add("e.trellis_pm", "U8", &.{8}, "12345678");
    try builder.add("scale", "F16", &.{1}, "ab");
    try builder.flush(t.io, dir, file, &.{});
    try dir.writeFile(t.io, .{ .sub_path = "config.json", .data = "{}" });
    var bytes = "xy".*;
    var name = "scale".*;
    var patch = types.OwnedPatch{ .tensor_name = &name, .dtype = "F16", .shape = .{ 1, 0, 0, 0 }, .ndim = 1, .bytes = &bytes };
    for ([_][]const u8{ "e.trellis", "e.trellis_pm" }) |code| {
        patch.tensor_name = @constCast(code);
        try t.expectError(error.CodePatchRefused, writeTunedPack(a, t.io, src, out, &.{patch}, "{}"));
    }
    patch.tensor_name = &name;
    const summary = try writeTunedPack(a, t.io, src, out, &.{patch}, "{}");
    try t.expectEqual(1, summary.patched_shards);
    try t.expectEqual(1, summary.cloned_shards);
    try t.expectEqual(1, summary.code_tensors_verified);
    const before = try dir.readFileAlloc(t.io, file, a, .limited(4096));
    defer a.free(before);
    try t.expect(std.mem.endsWith(u8, before, "12345678ab"));
    const after = try tmp.dir.readFileAlloc(t.io, "src-out/" ++ file, a, .limited(4096));
    defer a.free(after);
    try t.expect(std.mem.endsWith(u8, after, "12345678xy"));
    const provenance = try tmp.dir.readFileAlloc(t.io, "src-out/tune-manifest.json", a, .limited(4096));
    defer a.free(provenance);
    try t.expectEqualStrings("{}", provenance);
    try t.expectError(error.MissingTensor, verifyTunedPack(a, t.io, src, out, &.{ "scale", "missing" }));
    const check = try verifyTunedPack(a, t.io, src, out, &.{"scale"});
    try t.expectEqual(2, check.tensors_checked);
    after[after.len - 10] ^= 1;
    try tmp.dir.writeFile(t.io, .{ .sub_path = "src-out/" ++ file, .data = after });
    try t.expectError(error.TensorMismatch, verifyTunedPack(a, t.io, src, out, &.{"scale"}));
}
