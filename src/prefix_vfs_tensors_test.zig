//! Tensor files on the prefix VFS against the safetensors path the SSD tier writes today.

const std = @import("std");
const mlx = @import("tensor.zig");
const st = @import("safetensors.zig");
const vt = @import("prefix_vfs_tensors.zig");
const prefix_vfs = @import("prefix/store.zig");
const kv_disk_cache = @import("kv_disk_cache.zig");
const kv_disk_fs = @import("kv_disk_fs.zig");
const kv_quant = @import("kv_quant.zig");
const trunk = @import("trunk.zig");
const expectError = @import("test_expect.zig").expectError;

const testing = std.testing;
const ta = testing.allocator;
const tio = testing.io;
const DiskTier = kv_disk_cache.DiskTier;
const Vfs = prefix_vfs.Store;
const RowMap = vt.RowMap;

/// The file's tensors as MLX's arrays, on its CPU stream as the tier reads them.
fn loadMlx(vfs: *Vfs, path: []const u8) !vt.Loaded {
    const cpu = mlx.engine.stream();
    defer _ = mlx.mlx_stream_free(cpu);
    return vt.loadTensors(vfs, path, cpu);
}

const TSpec = struct { key: []const u8, shape: []const c_int, dtype: mlx.mlx_dtype, rows: ?RowMap = null };
const KindSpec = struct { name: []const u8, kind: prefix_vfs.Kind, tensors: []const TSpec, meta: []const vt.MetaPair = &.{} };

fn itemSize(d: mlx.mlx_dtype) usize {
    return switch (d) {
        .bool_, .uint8, .int8 => 1,
        .float16, .bfloat16 => 2,
        .uint32, .int32, .float32 => 4,
        else => unreachable,
    };
}

fn makeArray(shape: []const c_int, dtype: mlx.mlx_dtype, seed: u64) mlx.mlx_array {
    var n: usize = 1;
    for (shape) |d| n *= @intCast(d);
    const buf = ta.alloc(u8, n * itemSize(dtype)) catch @panic("oom");
    defer ta.free(buf);
    var prng = std.Random.DefaultPrng.init(seed);
    const r = prng.random();
    switch (dtype) {
        .float32 => for (0..n) |i| std.mem.writeInt(u32, buf[i * 4 ..][0..4], @bitCast((r.float(f32) - 0.5) * 8), .little),
        .float16 => for (0..n) |i| std.mem.writeInt(u16, buf[i * 2 ..][0..2], @bitCast(@as(f16, @floatCast((r.float(f32) - 0.5) * 8))), .little),
        .bfloat16 => for (0..n) |i| std.mem.writeInt(u16, buf[i * 2 ..][0..2], @intCast(@as(u32, @bitCast((r.float(f32) - 0.5) * 8)) >> 16), .little),
        .bool_ => for (buf) |*b| {
            b.* = r.int(u1);
        },
        else => r.bytes(buf),
    }
    return mlx.mlx_array_new_data(buf.ptr, shape.ptr, @intCast(shape.len), dtype);
}

/// Rows `[13, 13 + rows)` of a buffer with 50 more rows on axis 2: a lazy strided view, as the tier's chunk slices are.
fn slicedArray(t: TSpec, seed: u64) !mlx.mlx_array {
    var big_shape: [4]c_int = undefined;
    @memcpy(&big_shape, t.shape);
    big_shape[2] += 50;
    const big = makeArray(&big_shape, t.dtype, seed);
    defer _ = mlx.mlx_array_free(big);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    const start = [_]c_int{ 0, 0, 13, 0 };
    const stop = [_]c_int{ t.shape[0], t.shape[1], 13 + t.shape[2], t.shape[3] };
    const stride = [_]c_int{ 1, 1, 1, 1 };
    try mlx.check(mlx.mlx_slice(&out, big, &start, 4, &stop, 4, &stride, 4, mlx.gpuStream()));
    return out;
}

/// A tensor list in each shape a consumer wants: the tier's own `NamedTensor`s, and this module's views.
const Built = struct {
    named: std.ArrayList(DiskTier.NamedTensor) = .empty,
    views: []vt.Tensor,
    maps: []?RowMap,

    /// `sliced` hands every 4-D array over as a strided view.
    fn init(spec: KindSpec, sliced: bool) !Built {
        var b: Built = .{ .views = try ta.alloc(vt.Tensor, spec.tensors.len), .maps = try ta.alloc(?RowMap, spec.tensors.len) };
        errdefer b.deinit();
        for (spec.tensors, 0..) |t, i| {
            const key = try ta.dupe(u8, t.key);
            errdefer ta.free(key);
            const seed = std.hash.Wyhash.hash(i, t.key);
            const arr = if (sliced and t.shape.len == 4) try slicedArray(t, seed) else makeArray(t.shape, t.dtype, seed);
            errdefer _ = mlx.mlx_array_free(arr);
            try b.named.append(ta, .{ .key = key, .arr = arr });
            b.views[i] = .{ .key = key, .arr = arr };
            b.maps[i] = t.rows;
        }
        return b;
    }

    fn deinit(self: *Built) void {
        for (self.named.items) |t| {
            ta.free(t.key);
            _ = mlx.mlx_array_free(t.arr);
        }
        self.named.deinit(ta);
        ta.free(self.views);
        ta.free(self.maps);
    }
};

const Env = struct {
    tmp: std.testing.TmpDir,
    buf: [512]u8 = undefined,
    len: usize = 0,

    fn init(self: *Env) !void {
        self.tmp = testing.tmpDir(.{ .iterate = true });
        self.len = try self.tmp.dir.realPath(tio, &self.buf);
    }
    fn deinit(self: *Env) void {
        self.tmp.cleanup();
    }
    fn root(self: *const Env) []const u8 {
        return self.buf[0..self.len];
    }
    fn path(self: *const Env, comptime fmt: []const u8, args: anytype) ![]u8 {
        const tail = try std.fmt.allocPrint(ta, fmt, args);
        defer ta.free(tail);
        return std.fmt.allocPrint(ta, "{s}/{s}", .{ self.root(), tail });
    }
};

fn cpuLoad(path: []const u8) !vt.Loaded {
    const cpu = mlx.engine.stream();
    defer _ = mlx.mlx_stream_free(cpu);
    return st.loadFile(ta, tio, path, cpu);
}

fn expectSameLoads(spec: KindSpec, want: *const vt.Loaded, got: *const vt.Loaded) !void {
    try testing.expectEqual(spec.tensors.len, want.count());
    try testing.expectEqual(spec.tensors.len, got.count());
    for (spec.tensors) |t| {
        const a = want.get(t.key) orelse return error.TestExpectedEqual;
        const b = got.get(t.key) orelse return error.TestExpectedEqual;
        try testing.expectEqual(mlx.mlx_array_dtype(a), mlx.mlx_array_dtype(b));
        try testing.expectEqualSlices(c_int, mlx.getShape(a), mlx.getShape(b));
        try mlx.check(mlx.mlx_array_eval(a));
        try mlx.check(mlx.mlx_array_eval(b));
        const ba = vt.bytesOf(a) orelse return error.NoBytes;
        const bb = vt.bytesOf(b) orelse return error.NoBytes;
        try testing.expectEqualSlices(u8, ba, bb);
    }
    for (spec.meta) |m| {
        const a = want.getMeta(m.key) orelse return error.TestExpectedEqual;
        const b = got.getMeta(m.key) orelse return error.TestExpectedEqual;
        try testing.expectEqualStrings(a, b);
        try testing.expectEqualStrings(m.value, b);
    }
}

fn readWhole(path: []const u8) ![]u8 {
    return kv_disk_cache.readFileAlloc(ta, tio, path, 1 << 30) orelse error.FileNotFound;
}

/// One kind of file written by `safetensors.saveFile` and by the VFS: the loads agree on every name, dtype, shape,
/// byte and metadata value, and the regenerated image matches byte for byte.
fn expectKindMatchesTier(spec: KindSpec, sliced: bool) !void {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    var env: Env = undefined;
    try env.init();
    defer env.deinit();

    const plain_path = try env.path("plain.safetensors", .{});
    defer ta.free(plain_path);
    var plain_size: u64 = 0;
    {
        var b = try Built.init(spec, sliced);
        defer b.deinit();
        plain_size = try st.saveFile(ta, tio, plain_path, b.views, spec.meta, s);
    }
    try testing.expectEqual(plain_size, kv_disk_cache.fileSize(tio, plain_path).?);

    const vroot = try env.path("vfs", .{});
    defer ta.free(vroot);
    var vfs = try Vfs.open(ta, tio, vroot, .{});
    defer vfs.close();
    try vfs.mkdirp("e1");
    var b = try Built.init(spec, sliced);
    defer b.deinit();
    const size = try vt.saveTensors(vfs, "e1/file.safetensors", b.views, spec.meta, b.maps, spec.kind, s);
    try testing.expectEqual(plain_size, size);
    try testing.expectEqual(plain_size, vfs.stat("e1/file.safetensors").?.size);

    const want_bytes = try readWhole(plain_path);
    defer ta.free(want_bytes);
    const regen = try vt.regenerate(vfs, ta, "e1/file.safetensors");
    defer ta.free(regen);
    try testing.expectEqualSlices(u8, want_bytes, regen);

    var loaded = try loadMlx(vfs, "e1/file.safetensors");
    defer loaded.deinit();
    var from_plain = try cpuLoad(plain_path);
    defer from_plain.deinit();
    try expectSameLoads(spec, &from_plain, &loaded);

    // The engine's own load of the file: the same again, with nothing asked of MLX.
    const was_enabled = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("test_support.zig").restoreEngine(was_enabled);
    var own = try vt.loadTensors(vfs, "e1/file.safetensors", mlx.engine.stream());
    defer own.deinit();
    try expectSameLoads(spec, &from_plain, &own);
}

const kv_rows_map = RowMap{ .axis = 2, .pos0 = 3 * 1024 };

fn kvLayer(comptime li: usize, comptime rows: c_int, comptime heads: c_int, comptime width: c_int, comptime dtype: mlx.mlx_dtype, comptime map: ?RowMap) [2]TSpec {
    return .{
        .{ .key = std.fmt.comptimePrint("l{d}.k", .{li}), .shape = &.{ 1, heads, rows, width }, .dtype = dtype, .rows = map },
        .{ .key = std.fmt.comptimePrint("l{d}.v", .{li}), .shape = &.{ 1, heads, rows, width }, .dtype = dtype, .rows = map },
    };
}

fn affineLayer(comptime li: usize, comptime rows: c_int, comptime heads: c_int, comptime words: c_int, comptime map: ?RowMap) [6]TSpec {
    const kind = [_][]const u8{ "k", "v", "ks", "kb", "vs", "vb" };
    var out: [6]TSpec = undefined;
    inline for (kind, 0..) |name, i| {
        const quant = i < 2;
        out[i] = .{
            .key = std.fmt.comptimePrint("l{d}.{s}", .{ li, name }),
            .shape = &.{ 1, heads, rows, if (quant) words else 1 },
            .dtype = if (quant) .uint32 else .bfloat16,
            .rows = map,
        };
    }
    return out;
}

const dense_f32 = kvLayer(0, 1024, 2, 16, .float32, kv_rows_map) ++ kvLayer(1, 1024, 2, 16, .float32, kv_rows_map);
const dense_bf16 = kvLayer(0, 1024, 4, 32, .bfloat16, kv_rows_map) ++ kvLayer(2, 1024, 4, 32, .bfloat16, kv_rows_map);
const aff4 = affineLayer(0, 1024, 2, 8, kv_rows_map) ++ affineLayer(3, 1024, 2, 8, kv_rows_map);
const aff6 = affineLayer(0, 1024, 2, 12, kv_rows_map) ++ affineLayer(3, 1024, 2, 12, kv_rows_map);
const aff8 = affineLayer(0, 1024, 2, 16, kv_rows_map) ++ affineLayer(3, 1024, 2, 16, kv_rows_map);
const latent = affineLayer(0, 1024, 1, 72, .{ .axis = 2, .pos0 = 5 * 1024 }) ++ kvLayer(5, 1024, 1, 576, .bfloat16, .{ .axis = 2, .pos0 = 5 * 1024 });
const unmapped = kvLayer(0, 700, 2, 16, .float32, null);

const chunk_kinds = [_]KindSpec{
    .{ .name = "dense f32 chunk", .kind = .kv, .tensors = &dense_f32 },
    .{ .name = "dense bf16 chunk", .kind = .kv, .tensors = &dense_bf16 },
    .{ .name = "affine 4 chunk", .kind = .kv, .tensors = &aff4 },
    .{ .name = "affine 6 chunk", .kind = .kv, .tensors = &aff6 },
    .{ .name = "affine 8 chunk", .kind = .kv, .tensors = &aff8 },
    .{ .name = "latent pseudo-cache chunk", .kind = .kv, .tensors = &latent },
    .{ .name = "chunk without row maps", .kind = .kv, .tensors = &unmapped },
};

const hybrid = [_]TSpec{
    .{ .key = "l0.conv", .shape = &.{ 3, 48 }, .dtype = .float32 },
    .{ .key = "l0.ssm", .shape = &.{ 1, 4, 16, 16 }, .dtype = .float32 },
    .{ .key = "l0.aux", .shape = &.{ 1, 1100, 64 }, .dtype = .bfloat16 },
    .{ .key = "l0.pooled", .shape = &.{ 1, 275, 64 }, .dtype = .bfloat16 },
    .{ .key = "l0.ple", .shape = &.{9}, .dtype = .uint32 },
    .{ .key = "l1.conv", .shape = &.{ 3, 48 }, .dtype = .bfloat16 },
    .{ .key = "l1.ssm", .shape = &.{ 1, 1024, 2100 }, .dtype = .float32 },
};
const hybrid_meta = [_]vt.MetaPair{
    .{ .key = "layers", .value = "2" },
    .{ .key = "init", .value = "0,1" },
    .{ .key = "qsa_ratio", .value = "4" },
    .{ .key = "qsa_rows", .value = "1100" },
};
const grown_cut = [_]TSpec{
    .{ .key = "l0.conv", .shape = &.{ 300, 48 }, .dtype = .float32, .rows = .{ .axis = 0, .pos0 = 8192, .per_row = 4 } },
    .{ .key = "l0.ssm", .shape = &.{ 300, 16 }, .dtype = .bfloat16, .rows = .{ .axis = 0, .pos0 = 8192, .per_row = 4 } },
    .{ .key = "l1.conv", .shape = &.{ 3, 48 }, .dtype = .float32 },
};
const grown_meta = [_]vt.MetaPair{ .{ .key = "layers", .value = "2" }, .{ .key = "init", .value = "0,1" }, .{ .key = "grown", .value = "1" } };
const segment = [_]TSpec{
    .{ .key = "l0.conv", .shape = &.{ 2048, 48 }, .dtype = .float32, .rows = .{ .axis = 0, .pos0 = 16384, .per_row = 4 } },
    .{ .key = "l0.ssm", .shape = &.{ 64, 16 }, .dtype = .bfloat16, .rows = .{ .axis = 0, .pos0 = 16384, .per_row = 128 } },
};
const ring = kvLayer(0, 640, 2, 16, .bfloat16, .{ .axis = 2, .pos0 = 360 }) ++ affineLayer(1, 640, 2, 16, .{ .axis = 2, .pos0 = 360 });
const ring_meta = [_]vt.MetaPair{.{ .key = "layers", .value = "3" }};
// The row maps below are the ones each save site gives: `writeQsaHistoryFile` maps the pooled banks (a row per ratio
// tokens, from the tail past the segments), never the raw leftovers.
const history = [_]TSpec{
    .{ .key = "l0.aux", .shape = &.{ 1, 3, 64 }, .dtype = .bfloat16 },
    .{ .key = "l0.pooled", .shape = &.{ 1, 325, 64 }, .dtype = .bfloat16, .rows = .{ .axis = 1, .pos0 = 8192, .per_row = 4 } },
    .{ .key = "l2.aux", .shape = &.{ 1, 3, 64 }, .dtype = .float32 },
    .{ .key = "l2.pooled", .shape = &.{ 1, 325, 64 }, .dtype = .float32, .rows = .{ .axis = 1, .pos0 = 8192, .per_row = 4 } },
};
const history_meta = [_]vt.MetaPair{ .{ .key = "qsa_rows", .value = "9495" }, .{ .key = "qsa_ratio", .value = "4" } };
const history_segment = [_]TSpec{
    .{ .key = "l0.pooled", .shape = &.{ 1, 2048, 64 }, .dtype = .bfloat16, .rows = .{ .axis = 1, .pos0 = 8192, .per_row = 4 } },
    .{ .key = "l2.pooled", .shape = &.{ 1, 2048, 64 }, .dtype = .float32, .rows = .{ .axis = 1, .pos0 = 8192, .per_row = 4 } },
};
// `writeSpecSidecar`: the MTP KV and the head's pooled bank from the rows past the
// segments; the head's ring and marks are fixed.
const sidecar = kvLayer(0, 600, 2, 16, .bfloat16, .{ .axis = 2, .pos0 = 77 }) ++ kvLayer(1, 600, 2, 16, .bfloat16, .{ .axis = 2, .pos0 = 77 }) ++
    [_]TSpec{
        .{ .key = "m0.k", .shape = &.{ 1, 1, 600, 16 }, .dtype = .float16, .rows = .{ .axis = 2, .pos0 = 8192 + 1 } },
        .{ .key = "mh.aux", .shape = &.{ 1, 32, 64 }, .dtype = .bfloat16 },
        .{ .key = "mh.pooled", .shape = &.{ 1, 150, 64 }, .dtype = .bfloat16, .rows = .{ .axis = 1, .pos0 = 8192, .per_row = 4 } },
        .{ .key = "mh.lv0", .shape = &.{ 3, 64 }, .dtype = .bfloat16 },
        .{ .key = "mh.lv1", .shape = &.{ 2, 64 }, .dtype = .bfloat16 },
    };
const sidecar_meta = [_]vt.MetaPair{ .{ .key = "d.pos", .value = "77:600" }, .{ .key = "m.pos", .value = "1:8792" } };
const sidecar_segment = [_]TSpec{
    .{ .key = "m0.k", .shape = &.{ 1, 1, 2048, 16 }, .dtype = .float16, .rows = .{ .axis = 2, .pos0 = 4096 + 1 } },
    .{ .key = "m0.v", .shape = &.{ 1, 1, 2048, 16 }, .dtype = .float16, .rows = .{ .axis = 2, .pos0 = 4096 + 1 } },
    .{ .key = "mh.pooled", .shape = &.{ 1, 512, 64 }, .dtype = .bfloat16, .rows = .{ .axis = 1, .pos0 = 4096, .per_row = 4 } },
};
const odd_axes = [_]TSpec{
    .{ .key = "x", .shape = &.{ 2, 700, 8 }, .dtype = .int32, .rows = .{ .axis = 1, .pos0 = 5 } },
    .{ .key = "y", .shape = &.{ 700, 3 }, .dtype = .uint8, .rows = .{ .axis = 0, .pos0 = 5 } },
    .{ .key = "z", .shape = &.{ 3, 4, 700 }, .dtype = .bool_, .rows = .{ .axis = 2, .pos0 = 5 } },
    .{ .key = "w", .shape = &.{ 2, 700 }, .dtype = .int8, .rows = .{ .axis = 1, .pos0 = 255, .per_row = 7 } },
};

const empties = [_]TSpec{
    .{ .key = "a", .shape = &.{ 1, 2, 0, 16 }, .dtype = .float32, .rows = .{ .axis = 2 } },
    .{ .key = "b", .shape = &.{0}, .dtype = .uint32 },
    .{ .key = "c", .shape = &.{ 3, 4 }, .dtype = .float32 },
};

const other_kinds = [_]KindSpec{
    .{ .name = "hybrid point with aux, pooled and ple", .kind = .ssm, .tensors = &hybrid, .meta = &hybrid_meta },
    .{ .name = "point with a grown cut", .kind = .ssm, .tensors = &grown_cut, .meta = &grown_meta },
    .{ .name = "grown segment", .kind = .ssm, .tensors = &segment },
    .{ .name = "ring file", .kind = .ring, .tensors = &ring, .meta = &ring_meta },
    .{ .name = "history file", .kind = .qsa, .tensors = &history, .meta = &history_meta },
    .{ .name = "sidecar file with the head half and marks", .kind = .spec, .tensors = &sidecar, .meta = &sidecar_meta },
    .{ .name = "rows on axes 0, 1 and 2 of other dtypes", .kind = .kv, .tensors = &odd_axes },
    .{ .name = "empty tensors", .kind = .kv, .tensors = &empties },
    .{ .name = "history segment", .kind = .qsa, .tensors = &history_segment },
    .{ .name = "sidecar segment", .kind = .spec, .tensors = &sidecar_segment },
};

test "tensor files on the vfs: every chunk kind equals what the tier's safetensors path writes and loads" {
    for (chunk_kinds) |spec| expectKindMatchesTier(spec, false) catch |e| {
        if (e != error.SkipZigTest) std.debug.print("kind: {s}: {s}\n", .{ spec.name, @errorName(e) });
        return e;
    };
}

test "tensor files on the vfs: points, segments, rings, histories and sidecars equal what the tier writes and loads" {
    for (other_kinds) |spec| expectKindMatchesTier(spec, false) catch |e| {
        if (e != error.SkipZigTest) std.debug.print("kind: {s}: {s}\n", .{ spec.name, @errorName(e) });
        return e;
    };
}

test "tensor files on the vfs: lazy strided slices, as the tier stages them, equal what the tier writes" {
    for (chunk_kinds[0..6]) |spec| expectKindMatchesTier(spec, true) catch |e| {
        if (e != error.SkipZigTest) std.debug.print("kind: {s}: {s}\n", .{ spec.name, @errorName(e) });
        return e;
    };
    for ([_]usize{ 3, 5 }) |i| expectKindMatchesTier(other_kinds[i], true) catch |e| {
        if (e != error.SkipZigTest) std.debug.print("kind: {s}: {s}\n", .{ other_kinds[i].name, @errorName(e) });
        return e;
    };
}

/// Rows of a file of `rows` rows, the first `old` of which an earlier file held, that fall in a group the earlier file
/// did not hold whole.
fn newRows(map: RowMap, old: u64, rows: u64) u64 {
    var n: u64 = 0;
    var i: u64 = 0;
    while (i < rows) {
        const g = (map.pos0 + i * map.per_row) / vt.GROUP_TOKENS;
        var end = i + 1;
        while (end < rows and (map.pos0 + end * map.per_row) / vt.GROUP_TOKENS == g) end += 1;
        if ((map.pos0 + old * map.per_row) / vt.GROUP_TOKENS <= g) n += end - i;
        i = end;
    }
    return n;
}

fn prefixRows(arr: mlx.mlx_array, axis: usize, rows: usize) !mlx.mlx_array {
    const shape = mlx.getShape(arr);
    var stop: [8]c_int = undefined;
    const start: [8]c_int = @splat(0);
    const stride: [8]c_int = @splat(1);
    @memcpy(stop[0..shape.len], shape);
    stop[axis] = @intCast(rows);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_slice(&out, arr, &start, shape.len, &stop, shape.len, &stride, shape.len, mlx.gpuStream()));
    return out;
}

const Grown = struct { key: []const u8, tail: [2]c_int, dtype: mlx.mlx_dtype };
const growth = [_]Grown{
    .{ .key = "l0.k", .tail = .{ 2, 16 }, .dtype = .bfloat16 },
    .{ .key = "l0.ks", .tail = .{ 2, 1 }, .dtype = .float32 },
};

/// A file of the first `old` rows and then of the first `rows` rows of the same buffers writes only the rows of the groups
/// the first did not hold whole, plus the new header.
fn expectGrowthWritesOnlyNewGroups(pos0: u64, old: usize, rows: usize) !void {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    var env: Env = undefined;
    try env.init();
    defer env.deinit();
    const vroot = try env.path("vfs", .{});
    defer ta.free(vroot);
    var vfs = try Vfs.open(ta, tio, vroot, .{});
    defer vfs.close();

    var full: [growth.len]mlx.mlx_array = undefined;
    var part: [growth.len]mlx.mlx_array = undefined;
    var maps: [growth.len]?RowMap = undefined;
    var full_t: [growth.len]vt.Tensor = undefined;
    var part_t: [growth.len]vt.Tensor = undefined;
    defer for (full) |a| {
        _ = mlx.mlx_array_free(a);
    };
    defer for (part) |a| {
        _ = mlx.mlx_array_free(a);
    };
    for (growth, 0..) |g, i| {
        const shape = [_]c_int{ 1, g.tail[0], @intCast(rows), g.tail[1] };
        full[i] = makeArray(&shape, g.dtype, i + 7);
        part[i] = try prefixRows(full[i], 2, old);
        maps[i] = .{ .axis = 2, .pos0 = pos0 };
        full_t[i] = .{ .key = g.key, .arr = full[i] };
        part_t[i] = .{ .key = g.key, .arr = part[i] };
    }
    _ = try vt.saveTensors(vfs, "part", &part_t, &.{}, &maps, .kv, s);
    const before = vfs.stats(.kv).data_bytes;
    const size = try vt.saveTensors(vfs, "full", &full_t, &.{}, &maps, .kv, s);
    const wrote = vfs.stats(.kv).data_bytes - before;

    var data: u64 = 0;
    var expect: u64 = 0;
    for (full, maps) |arr, m| {
        const nb = mlx.mlx_array_size(arr) * mlx.mlx_array_itemsize(arr);
        data += nb;
        expect += nb / rows * newRows(m.?, old, rows);
    }
    expect += size - data;
    try testing.expectEqual(expect, wrote);
}

test "tensor files on the vfs: a chunk tail and then the whole chunk write only the rows past the tail's whole groups" {
    try expectGrowthWritesOnlyNewGroups(4096, 600, 1024);
    try expectGrowthWritesOnlyNewGroups(4096, 1023, 1024);
    try expectGrowthWritesOnlyNewGroups(4096, 255, 1024);
    try expectGrowthWritesOnlyNewGroups(0, 256, 1024);
    try expectGrowthWritesOnlyNewGroups(4196, 900, 1024);
    try expectGrowthWritesOnlyNewGroups(77, 1, 1024);
}

test "tensor files on the vfs: an aligned chunk tail then the whole chunk writes C minus the tail's whole groups in rows" {
    const c: u64 = 1024;
    for ([_]u64{ 1, 255, 256, 257, 600, 1023 }) |l| {
        try testing.expectEqual(c - l / 256 * 256, newRows(.{ .axis = 2, .pos0 = 8192 }, l, c));
    }
}

/// `spec`'s file without the last `drop` tokens of its row tensors, then the whole file at the same path: the rewrite
/// stores its header and the rows of the groups the first file did not hold whole, and nothing of its fixed tensors.
fn expectKindGrowth(spec: KindSpec, drop: u64) !void {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    var env: Env = undefined;
    try env.init();
    defer env.deinit();
    const vroot = try env.path("vfs", .{});
    defer ta.free(vroot);
    var vfs = try Vfs.open(ta, tio, vroot, .{});
    defer vfs.close();

    var b = try Built.init(spec, false);
    defer b.deinit();
    const short = try ta.alloc(vt.Tensor, spec.tensors.len);
    defer ta.free(short);
    const owned = try ta.alloc(?mlx.mlx_array, spec.tensors.len);
    defer ta.free(owned);
    @memset(owned, null);
    defer for (owned) |o| if (o) |a| {
        _ = mlx.mlx_array_free(a);
    };
    var data: u64 = 0;
    var expect: u64 = 0;
    var changed = false;
    for (spec.tensors, b.views, short, owned) |t, v, *sh, *o| {
        const nb = mlx.mlx_array_size(v.arr) * mlx.mlx_array_itemsize(v.arr);
        data += nb;
        sh.* = v;
        const m = t.rows orelse continue;
        const rows: u64 = @intCast(t.shape[m.axis]);
        const old = rows - drop / m.per_row;
        // A tensor that lost no row is the same blocks.
        if (old == rows) continue;
        changed = true;
        o.* = try prefixRows(v.arr, m.axis, @intCast(old));
        sh.arr = o.*.?;
        expect += nb / rows * newRows(m, old, rows);
    }
    _ = try vt.saveTensors(vfs, "f", short, spec.meta, b.maps, spec.kind, s);
    const before = vfs.stats(spec.kind).data_bytes;
    const size = try vt.saveTensors(vfs, "f", b.views, spec.meta, b.maps, spec.kind, s);
    try testing.expectEqual(if (changed) expect + size - data else 0, vfs.stats(spec.kind).data_bytes - before);
}

test "tensor files on the vfs: every row-mapped kind rewritten with more rows stores only the groups from the old partial one" {
    for (other_kinds) |spec| {
        const mapped = for (spec.tensors) |t| {
            if (t.rows != null and t.shape[t.rows.?.axis] > 0) break true;
        } else false;
        if (!mapped) continue;
        for ([_]u64{ 1, 200, 256, 300 }) |drop| expectKindGrowth(spec, drop) catch |e| {
            if (e != error.SkipZigTest) std.debug.print("kind: {s}, drop {d}: {s}\n", .{ spec.name, drop, @errorName(e) });
            return e;
        };
    }
}

test "tensor files on the vfs: a history rewritten with more rows writes only the groups from the old partial one" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    var env: Env = undefined;
    try env.init();
    defer env.deinit();
    const vroot = try env.path("vfs", .{});
    defer ta.free(vroot);
    var vfs = try Vfs.open(ta, tio, vroot, .{});
    defer vfs.close();

    const rows = 1400;
    const old = 1300;
    const aux = makeArray(&.{ 1, rows, 64 }, .bfloat16, 1);
    defer _ = mlx.mlx_array_free(aux);
    const pooled = makeArray(&.{ 1, rows / 4, 64 }, .bfloat16, 2);
    defer _ = mlx.mlx_array_free(pooled);
    const maps = [_]?RowMap{ .{ .axis = 1 }, .{ .axis = 1, .per_row = 4 } };
    const full = [_]vt.Tensor{ .{ .key = "l0.aux", .arr = aux }, .{ .key = "l0.pooled", .arr = pooled } };
    const aux_old = try prefixRows(aux, 1, old);
    defer _ = mlx.mlx_array_free(aux_old);
    const pooled_old = try prefixRows(pooled, 1, old / 4);
    defer _ = mlx.mlx_array_free(pooled_old);
    const prev = [_]vt.Tensor{ .{ .key = "l0.aux", .arr = aux_old }, .{ .key = "l0.pooled", .arr = pooled_old } };

    _ = try vt.saveTensors(vfs, "qsa", &prev, &.{}, &maps, .qsa, s);
    const before = vfs.stats(.qsa).data_bytes;
    const size = try vt.saveTensors(vfs, "qsa", &full, &.{}, &maps, .qsa, s);
    const wrote = vfs.stats(.qsa).data_bytes - before;

    const row_bytes: u64 = 64 * 2;
    const aux_new = newRows(maps[0].?, old, rows);
    // Group 5 holds positions [1280, 1300) of the old file and [1280, 1400) of the new one.
    try testing.expectEqual(@as(u64, 120), aux_new);
    const header = size - row_bytes * (rows + rows / 4);
    try testing.expectEqual(header + row_bytes * (aux_new + newRows(maps[1].?, old / 4, rows / 4)), wrote);
}

test "tensor files on the vfs: a refused input stages nothing" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    var env: Env = undefined;
    try env.init();
    defer env.deinit();
    const vroot = try env.path("vfs", .{});
    defer ta.free(vroot);
    var vfs = try Vfs.open(ta, tio, vroot, .{});
    defer vfs.close();

    const f32_arr = makeArray(&.{ 4, 8 }, .float32, 1);
    defer _ = mlx.mlx_array_free(f32_arr);
    const f64_vals: [4 * 8]f64 = @splat(0);
    const f64_arr = try mlx.newData(&f64_vals, &.{ 4, 8 }, .float64);
    defer _ = mlx.mlx_array_free(f64_arr);
    const good = [_]vt.Tensor{.{ .key = "a", .arr = f32_arr }};
    const wide = [_]vt.Tensor{.{ .key = "a", .arr = f64_arr }};

    const phys = vfs.physicalBytes();
    try expectError(error.DiskCacheBadDtype, vt.saveTensors(vfs, "w", &wide, &.{}, &.{}, .kv, s));
    try expectError(error.DiskCacheBadShape, vt.saveTensors(vfs, "x", &good, &.{}, &.{.{ .axis = 2 }}, .kv, s));
    try expectError(error.DiskCacheBadShape, vt.saveTensors(vfs, "y", &good, &.{}, &.{.{ .axis = 0, .per_row = 0 }}, .kv, s));
    try expectError(error.DiskCacheBadShape, vt.saveTensors(vfs, "z", &good, &.{}, &.{ null, null }, .kv, s));
    try expectError(error.DiskCacheBadMetadata, vt.saveTensors(vfs, "m", &good, &.{.{ .key = "k", .value = "a\"b" }}, &.{}, .kv, s));
    try expectError(error.DiskCacheBadMetadata, vt.saveTensors(vfs, "dm", &good, &.{ .{ .key = "k", .value = "1" }, .{ .key = "k", .value = "2" } }, &.{}, .kv, s));
    try expectError(error.DiskCacheBadTensorName, vt.saveTensors(vfs, "bk", &.{.{ .key = "w\xff", .arr = good[0].arr }}, &.{}, &.{}, .kv, s));
    try expectError(error.DiskCacheBadMetadata, vt.saveTensors(vfs, "rk", &.{.{ .key = "__metadata__", .arr = good[0].arr }}, &.{}, &.{}, .kv, s));
    try expectError(error.DiskCacheBadMetadata, vt.saveTensors(vfs, "dk", &.{ .{ .key = "k", .arr = good[0].arr }, .{ .key = "k", .arr = good[0].arr } }, &.{}, &.{}, .kv, s));
    try expectError(error.DiskCacheBadShape, vt.saveTensors(vfs, "ov", &good, &.{}, &.{.{ .axis = 0, .pos0 = std.math.maxInt(u64) }}, .kv, s));
    for ([_][]const u8{ "w", "x", "y", "z", "m", "dm", "bk", "rk", "dk", "ov" }) |p| try testing.expect(vfs.stat(p) == null);
    try testing.expectEqual(phys, vfs.physicalBytes());
}

test "tensor files on the vfs: a row-tagged block on a zero-trailing-dim tensor is refused as corrupt, never divide-by-zero" {
    try mlx.requireGpu();
    var env: Env = undefined;
    try env.init();
    defer env.deinit();
    const vroot = try env.path("vfs", .{});
    defer ta.free(vroot);
    var vfs = try Vfs.open(ta, tio, vroot, .{});
    defer vfs.close();

    const json = "{\"__metadata__\":{},\"z\":{\"dtype\":\"F32\",\"shape\":[1,2,4,0],\"data_offsets\":[0,0]}}";
    var head: [8 + json.len]u8 = undefined;
    std.mem.writeInt(u64, head[0..8], json.len, .little);
    @memcpy(head[8..], json);
    const segs = try ta.alloc(prefix_vfs.Segment, 2);
    segs[0] = .{ .bytes = try ta.dupe(u8, "abcd"), .tensor = (2 + 1) << 24, .group = 0 };
    segs[1] = .{ .bytes = try ta.dupe(u8, &head) };
    const t = try vfs.hold("bad_row", .replace, .{ .kind = .kv, .segments = segs });
    _ = try vfs.publish(t);

    try expectError(error.TensorError, loadMlx(vfs, "bad_row"));
    try expectError(error.VfsCorrupt, vt.regenerate(vfs, ta, "bad_row"));
    var arena = std.heap.ArenaAllocator.init(ta);
    defer arena.deinit();
    const EmptySink = struct {
        fn dest(_: *anyopaque, _: vt.Named) anyerror!?[]u8 {
            return &.{};
        }
    };
    var dummy: u8 = 0;
    try expectError(error.TensorError, vt.readInto(vfs, "bad_row", arena.allocator(), .{ .ctx = &dummy, .dest = EmptySink.dest }));
}

test "tensor files on the vfs: a flipped pack byte refuses that file with the tier's MLX error and no other" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    var env: Env = undefined;
    try env.init();
    defer env.deinit();
    const vroot = try env.path("vfs", .{});
    defer ta.free(vroot);
    const a = makeArray(&.{ 1, 2, 600, 16 }, .bfloat16, 1);
    defer _ = mlx.mlx_array_free(a);
    const b = makeArray(&.{ 1, 2, 600, 16 }, .bfloat16, 2);
    defer _ = mlx.mlx_array_free(b);
    const maps = [_]?RowMap{.{ .axis = 2 }};
    {
        var vfs = try Vfs.open(ta, tio, vroot, .{});
        defer vfs.close();
        _ = try vt.saveTensors(vfs, "a", &.{.{ .key = "k", .arr = a }}, &.{}, &maps, .kv, s);
        _ = try vt.saveTensors(vfs, "b", &.{.{ .key = "k", .arr = b }}, &.{}, &maps, .kv, s);
    }
    const pack_path = try env.path("vfs/v/packs/0.pack", .{});
    defer ta.free(pack_path);
    {
        const f = try std.Io.Dir.openFileAbsolute(tio, pack_path, .{ .mode = .read_write });
        defer f.close(tio);
        var one: [1]u8 = undefined;
        _ = try f.readPositionalAll(tio, &one, 100);
        one[0] ^= 0xff;
        try f.writePositionalAll(tio, &one, 100);
    }
    var vfs = try Vfs.open(ta, tio, vroot, .{});
    defer vfs.close();
    try expectError(error.TensorError, loadMlx(vfs, "a"));
    try expectError(error.TensorError, loadMlx(vfs, "a"));
    var ok = try loadMlx(vfs, "b");
    defer ok.deinit();
    try expectError(error.FileNotFound, loadMlx(vfs, "missing"));
}

test "tensor files on the vfs: a staged file lands from another thread after its arrays are gone" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    var env: Env = undefined;
    try env.init();
    defer env.deinit();
    const vroot = try env.path("vfs", .{});
    defer ta.free(vroot);
    var vfs = try Vfs.open(ta, tio, vroot, .{});
    defer vfs.close();
    const spec = other_kinds[5];

    const ticket = blk: {
        var built = try Built.init(spec, true);
        defer built.deinit();
        break :blk try vt.stageTensors(vfs, "side", .replace, built.views, spec.meta, built.maps, spec.kind, s);
    };
    try testing.expect(vfs.stat("side") == null);

    const Land = struct {
        fn run(v: *Vfs, t: prefix_vfs.Ticket, out: *?anyerror) void {
            _ = v.publish(t) catch |e| {
                out.* = e;
            };
        }
    };
    var failed: ?anyerror = null;
    const th = try std.Thread.spawn(.{}, Land.run, .{ vfs, ticket, &failed });
    th.join();
    try testing.expect(failed == null);
    try testing.expectEqual(ticket.size, vfs.stat("side").?.size);

    var again = try Built.init(spec, true);
    defer again.deinit();
    _ = try vt.saveTensors(vfs, "ref", again.views, spec.meta, again.maps, spec.kind, s);
    const a = try vt.regenerate(vfs, ta, "side");
    defer ta.free(a);
    const b = try vt.regenerate(vfs, ta, "ref");
    defer ta.free(b);
    try testing.expectEqualSlices(u8, b, a);
}

test "tensor files on the vfs: the size is known before any array is read back" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    var env: Env = undefined;
    try env.init();
    defer env.deinit();
    const vroot = try env.path("vfs", .{});
    defer ta.free(vroot);
    var vfs = try Vfs.open(ta, tio, vroot, .{});
    defer vfs.close();
    for (other_kinds) |spec| {
        var built = try Built.init(spec, false);
        defer built.deinit();
        const want = try vt.encodedSize(ta, built.views, spec.meta);
        try testing.expectEqual(want, try vt.saveTensors(vfs, "f", built.views, spec.meta, built.maps, spec.kind, s));
    }
}

/// The tensor keys of a safetensors file in header order, which is the tier's list order.
fn headerKeys(bytes: []const u8, arena: std.mem.Allocator) ![][]const u8 {
    const n = std.mem.readInt(u64, bytes[0..8], .little);
    const root = try std.json.parseFromSliceLeaky(std.json.Value, arena, bytes[8..][0..n], .{ .allocate = .alloc_always });
    var keys: std.ArrayList([]const u8) = .empty;
    var it = root.object.iterator();
    while (it.next()) |kv| {
        if (!std.mem.eql(u8, kv.key_ptr.*, "__metadata__")) try keys.append(arena, kv.key_ptr.*);
    }
    return keys.items;
}

/// The chunk files a real commit writes, read back with mlx and stored through the VFS, regenerate byte for byte and
/// load as mlx loads them.
fn expectProductionChunks(config: kv_quant.KVQuantConfig, dtype: mlx.mlx_dtype) !void {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    var env: Env = undefined;
    try env.init();
    defer env.deinit();
    var arena_state = std.heap.ArenaAllocator.init(ta);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    var tier = try DiskTier.init(ta, tio, env.root(), "fp-prod", 0, 0);
    defer tier.deinit();
    tier.enableBackgroundWriter();
    var cache = try trunk.KVCache.initWithConfig(ta, 3, config);
    defer cache.deinit();
    try @import("kv_disk_cache_fixtures_test.zig").fillCache(&cache, s, 3, 1100, 64, 0.0, dtype);
    var tokens: [1100]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 3);
    try testing.expectEqual(kv_disk_cache.PersistOutcome.persisted, try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, null, s));
    tier.drainWriter();
    try testing.expectEqual(@as(u64, 0), tier.writeErrors());

    const vroot = try env.path("vfs", .{});
    defer ta.free(vroot);
    var vfs = try Vfs.open(ta, tio, vroot, .{});
    defer vfs.close();

    const cpu = mlx.engine.stream();
    defer _ = mlx.mlx_stream_free(cpu);
    for (0..2) |idx| {
        const file = try std.fmt.allocPrint(ta, "{s}/e{d}/c{d:0>6}.safetensors", .{ tier.root, tier.entries.items[0].id, idx });
        defer ta.free(file);
        const want = kv_disk_fs.testRead(tio, file, 1 << 30) orelse return error.FileNotFound;
        defer ta.free(want);
        const keys = try headerKeys(want, arena);
        var from_tier = try st.loadBytes(ta, want, cpu);
        defer from_tier.deinit();

        const views = try ta.alloc(vt.Tensor, keys.len);
        defer ta.free(views);
        const specs = try ta.alloc(TSpec, keys.len);
        defer ta.free(specs);
        const maps = try ta.alloc(?RowMap, keys.len);
        defer ta.free(maps);
        for (keys, views, specs, maps) |k, *v, *sp, *m| {
            const arr = from_tier.get(k) orelse return error.TestExpectedEqual;
            v.* = .{ .key = k, .arr = arr };
            sp.* = .{ .key = k, .shape = &.{}, .dtype = .float32 };
            m.* = .{ .axis = 2, .pos0 = idx * 1024 };
        }
        const size = try vt.saveTensors(vfs, "chunk", views, &.{}, maps, .kv, s);
        try testing.expectEqual(want.len, size);
        const regen = try vt.regenerate(vfs, ta, "chunk");
        defer ta.free(regen);
        try testing.expectEqualSlices(u8, want, regen);
        var loaded = try loadMlx(vfs, "chunk");
        defer loaded.deinit();
        try expectSameLoads(.{ .name = "", .kind = .kv, .tensors = specs }, &from_tier, &loaded);
    }
}

test "tensor files on the vfs: the chunk files a real commit writes regenerate byte for byte, dense and affine 4, 6 and 8" {
    try expectProductionChunks(kv_quant.KVQuantConfig.dense, .float32);
    try expectProductionChunks(kv_quant.KVQuantConfig.affine(4), .bfloat16);
    try expectProductionChunks(kv_quant.KVQuantConfig.affine(6), .bfloat16);
    try expectProductionChunks(kv_quant.KVQuantConfig.affine(8), .bfloat16);
}

test "tensor files on the vfs: a file with no row maps is a whole-file write, not a shape error" {
    try mlx.requireGpu();
    const arr = makeArray(&.{ 1, 2, 3, 4 }, .float32, 7);
    defer _ = mlx.mlx_array_free(arr);
    var parts = try vt.Parts.init(ta, &.{.{ .key = "k", .arr = arr }}, &.{}, &.{}, mlx.gpuStream());
    defer parts.deinit();
    try testing.expect(parts.size > 0);
}

test "tensor files on the vfs: a load reads its blocks with no layer lock held" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    var env: Env = undefined;
    try env.init();
    defer env.deinit();
    const vroot = try env.path("vfs", .{});
    defer ta.free(vroot);
    var vfs = try Vfs.open(ta, tio, vroot, .{});
    defer vfs.close();
    const a = makeArray(&.{ 1, 2, 600, 16 }, .bfloat16, 1);
    defer _ = mlx.mlx_array_free(a);
    const maps = [_]?RowMap{.{ .axis = 2 }};
    _ = try vt.saveTensors(vfs, "a", &.{.{ .key = "k", .arr = a }}, &.{}, &maps, .kv, s);
    const want = try vt.regenerate(vfs, ta, "a");
    defer ta.free(want);

    var gate: prefix_vfs.Gate = .{ .at = .read };
    vfs.gate = &gate;
    // The writer's side: a layer mutation while the load is held mid-read. The watcher opens the gate either way.
    const Writer = struct {
        done: std.atomic.Value(bool) = .init(false),
        free: bool = false,
        fn mutate(self: *@This(), v: *Vfs) void {
            v.writeBytes("other", .meta, "xyz") catch {};
            self.done.store(true, .release);
        }
        fn watch(self: *@This(), v: *Vfs, g: *prefix_vfs.Gate) void {
            defer g.open.store(true, .release);
            var waited: usize = 0;
            while (!g.entered.load(.acquire) and waited < 5000) : (waited += 1) std.Io.sleep(tio, .fromMilliseconds(1), .real) catch {};
            if (!g.entered.load(.acquire)) return;
            const t = std.Thread.spawn(.{}, mutate, .{ self, v }) catch return;
            waited = 0;
            while (!self.done.load(.acquire) and waited < 2000) : (waited += 1) std.Io.sleep(tio, .fromMilliseconds(1), .real) catch {};
            self.free = self.done.load(.acquire);
            g.open.store(true, .release);
            t.join();
        }
    };
    var writer: Writer = .{};
    const w = try std.Thread.spawn(.{}, Writer.watch, .{ &writer, vfs, &gate });
    const loaded = loadMlx(vfs, "a");
    w.join();
    var got = try loaded;
    defer got.deinit();
    try testing.expect(gate.entered.load(.acquire));
    try testing.expect(writer.free);
    try testing.expectEqual(@as(u64, 3), vfs.stat("other").?.size);
    const again = try vt.regenerate(vfs, ta, "a");
    defer ta.free(again);
    try testing.expectEqualSlices(u8, want, again);
}

test "tensor files on the vfs: a flipped byte in any block of a file, header, fixed or row tensor, refuses its load" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    var env: Env = undefined;
    try env.init();
    defer env.deinit();
    const vroot = try env.path("vfs", .{});
    defer ta.free(vroot);
    const f = makeArray(&.{ 3, 4000 }, .float32, 5);
    defer _ = mlx.mlx_array_free(f);
    const k = makeArray(&.{ 1, 2, 600, 16 }, .bfloat16, 6);
    defer _ = mlx.mlx_array_free(k);
    const maps = [_]?RowMap{ null, .{ .axis = 2 } };
    var n_blocks: usize = 0;
    {
        var vfs = try Vfs.open(ta, tio, vroot, .{});
        defer vfs.close();
        _ = try vt.saveTensors(vfs, "a", &.{ .{ .key = "f", .arr = f }, .{ .key = "k", .arr = k } }, &.{}, &maps, .kv, s);
        const pf = try vfs.pinFile(ta, "a");
        defer vfs.unpinFile(ta, pf, &.{});
        n_blocks = pf.placed.len;
        var fixed: usize = 0;
        var rows: usize = 0;
        for (pf.placed) |pl| {
            if (pl.tensor == prefix_vfs.UNTAGGED) continue;
            if (pl.tensor >> 24 == 0) fixed += 1 else rows += 1;
        }
        try testing.expect(fixed >= 1 and rows >= 2);
    }

    // A fresh open per block: a block this process wrote or already read whole is trusted.
    for (0..n_blocks) |i| {
        var vfs = try Vfs.open(ta, tio, vroot, .{});
        defer vfs.close();
        const pf = try vfs.pinFile(ta, "a");
        const pl = pf.placed[i];
        vfs.unpinFile(ta, pf, &.{});
        try vfs.testFlipPlacedByte(pl);
        try expectError(error.TensorError, loadMlx(vfs, "a"));
        try vfs.testFlipPlacedByte(pl);
    }

    var vfs = try Vfs.open(ta, tio, vroot, .{});
    defer vfs.close();
    var got = try loadMlx(vfs, "a");
    defer got.deinit();
    for ([_]struct { []const u8, mlx.mlx_array }{ .{ "f", f }, .{ "k", k } }) |want| {
        const arr = got.get(want[0]) orelse return error.TestExpectedEqual;
        try mlx.check(mlx.mlx_array_eval(arr));
        try mlx.check(mlx.mlx_array_eval(want[1]));
        try testing.expectEqualSlices(u8, vt.bytesOf(want[1]) orelse return error.NoBytes, vt.bytesOf(arr) orelse return error.NoBytes);
    }
}

/// A sink that takes every tensor into bytes of its own, by key.
const Taken = struct {
    arena: std.heap.ArenaAllocator = .init(ta),
    map: std.StringHashMapUnmanaged([]u8) = .empty,

    fn deinit(self: *Taken) void {
        self.arena.deinit();
    }

    fn sink(self: *Taken) vt.Sink {
        return .{ .ctx = self, .dest = dest };
    }

    fn dest(ctx: *anyopaque, t: vt.Named) anyerror!?[]u8 {
        const self: *Taken = @ptrCast(@alignCast(ctx));
        const aa = self.arena.allocator();
        var n: usize = itemSize(t.dtype);
        for (t.shape) |d| n *= @intCast(d);
        const out = try aa.alloc(u8, n);
        try self.map.put(aa, try aa.dupe(u8, t.key), out);
        return out;
    }

    fn expect(self: *const Taken, key: []const u8, arr: mlx.mlx_array) !void {
        try mlx.check(mlx.mlx_array_eval(arr));
        try testing.expectEqualSlices(u8, vt.bytesOf(arr) orelse return error.NoBytes, self.map.get(key) orelse return error.TestExpectedEqual);
    }
};

/// Rows `[0, rows)` on axis 2 of a `[1, 2, n, 16]` bfloat16 array, as an array of its own.
fn firstRows(whole: mlx.mlx_array, n: usize, rows: usize) !mlx.mlx_array {
    try mlx.check(mlx.mlx_array_eval(whole));
    const src = vt.bytesOf(whole) orelse return error.NoBytes;
    const inner = 16 * 2;
    const buf = try ta.alloc(u8, 2 * rows * inner);
    defer ta.free(buf);
    for (0..2) |o| @memcpy(buf[o * rows * inner ..][0 .. rows * inner], src[o * n * inner ..][0 .. rows * inner]);
    const shape = [_]c_int{ 1, 2, @intCast(rows), 16 };
    return mlx.mlx_array_new_data(buf.ptr, &shape, shape.len, .bfloat16);
}

test "tensor files on the vfs: a file's blocks are read in pack order, one read for each run of neighbours, into the bytes the sink names" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    var env: Env = undefined;
    try env.init();
    defer env.deinit();
    const vroot = try env.path("vfs", .{});
    defer ta.free(vroot);
    const f = makeArray(&.{ 3, 4000 }, .float32, 5);
    defer _ = mlx.mlx_array_free(f);
    const k = makeArray(&.{ 1, 2, 1100, 16 }, .bfloat16, 6);
    defer _ = mlx.mlx_array_free(k);
    const k600 = try firstRows(k, 1100, 600);
    defer _ = mlx.mlx_array_free(k600);
    const maps = [_]?RowMap{ null, .{ .axis = 2 } };
    {
        var vfs = try Vfs.open(ta, tio, vroot, .{});
        defer vfs.close();
        _ = try vt.saveTensors(vfs, "a", &.{ .{ .key = "f", .arr = f }, .{ .key = "k", .arr = k600 } }, &.{}, &maps, .kv, s);
        try vfs.writeBytes("other", .meta, "between the two files");
        // The same conversation grown: its first two groups of rows are the blocks `a` wrote, the rest are new.
        _ = try vt.saveTensors(vfs, "b", &.{ .{ .key = "f", .arr = f }, .{ .key = "k", .arr = k } }, &.{}, &maps, .kv, s);
    }
    // A fresh open: every block is hashed on this first read.
    var vfs = try Vfs.open(ta, tio, vroot, .{});
    defer vfs.close();
    var arena = std.heap.ArenaAllocator.init(ta);
    defer arena.deinit();
    {
        // `a`: its header, then three groups of two heads and one fixed block written one after another.
        var got: Taken = .{};
        defer got.deinit();
        const before = vfs.pinned_reads.load(.monotonic);
        _ = try vt.readInto(vfs, "a", arena.allocator(), got.sink());
        try testing.expectEqual(@as(u64, 2), vfs.pinned_reads.load(.monotonic) - before);
        try got.expect("f", f);
        try got.expect("k", k600);
    }
    {
        // `b`: its header, the two groups and the fixed block it shares with `a` (the group `a` ends on lies between
        // them), and its own groups past `other`.
        var got: Taken = .{};
        defer got.deinit();
        const before = vfs.pinned_reads.load(.monotonic);
        _ = try vt.readInto(vfs, "b", arena.allocator(), got.sink());
        try testing.expectEqual(@as(u64, 4), vfs.pinned_reads.load(.monotonic) - before);
        try got.expect("f", f);
        try got.expect("k", k);
    }
    // The arrays a load makes are filled the same way, a tensor at a time.
    const before = vfs.pinned_reads.load(.monotonic);
    var loaded = try loadMlx(vfs, "b");
    defer loaded.deinit();
    try testing.expectEqual(@as(u64, 4), vfs.pinned_reads.load(.monotonic) - before);
}

test "tensor files on the vfs: a planned read of two files takes its blocks a bounded step at a time, in pack order across both, and a flipped byte fails the step that reads it" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    var env: Env = undefined;
    try env.init();
    defer env.deinit();
    const vroot = try env.path("vfs", .{});
    defer ta.free(vroot);
    const f = makeArray(&.{ 3, 4000 }, .float32, 5);
    defer _ = mlx.mlx_array_free(f);
    const k = makeArray(&.{ 1, 2, 1100, 16 }, .bfloat16, 6);
    defer _ = mlx.mlx_array_free(k);
    const maps = [_]?RowMap{.{ .axis = 2 }};
    {
        var vfs = try Vfs.open(ta, tio, vroot, .{});
        defer vfs.close();
        _ = try vt.saveTensors(vfs, "rows", &.{.{ .key = "k", .arr = k }}, &.{}, &maps, .kv, s);
        _ = try vt.saveTensors(vfs, "fixed", &.{.{ .key = "f", .arr = f }}, &.{}, &.{}, .kv, s);
    }
    var arena = std.heap.ArenaAllocator.init(ta);
    defer arena.deinit();
    const group_bytes: u64 = 2 * 256 * 16 * 2;
    {
        // A budget under one block: each step is one group, however many sit right behind it.
        var vfs = try Vfs.open(ta, tio, vroot, .{});
        defer vfs.close();
        var got: Taken = .{};
        defer got.deinit();
        var r = vt.Reader.init(vfs);
        defer r.deinit();
        _ = try r.add("rows", arena.allocator(), got.sink());
        const whole = r.left;
        for (1..5) |n| {
            try testing.expect(try r.step(1000));
            try testing.expectEqual(whole - n * group_bytes, r.left);
        }
        try testing.expect(!try r.step(1000));
        try testing.expectEqual(@as(u64, 5), r.runs);
        try got.expect("k", k);
    }
    {
        var vfs = try Vfs.open(ta, tio, vroot, .{});
        defer vfs.close();
        var got: Taken = .{};
        defer got.deinit();
        var r = vt.Reader.init(vfs);
        defer r.deinit();
        // Planned in the other order than written: the read follows the pack.
        _ = try r.add("fixed", arena.allocator(), got.sink());
        _ = try r.add("rows", arena.allocator(), got.sink());
        const whole = r.left;
        try testing.expectEqual(@as(u64, 3 * 4000 * 4 + 2 * 1100 * 16 * 2), whole);
        const before = vfs.pinned_reads.load(.monotonic);
        // A budget of one group and a half: a step takes one group whole, never a part of the next.
        try testing.expect(try r.step(group_bytes * 3 / 2));
        try testing.expectEqual(whole - group_bytes, r.left);
        var steps: usize = 2;
        while (try r.step(group_bytes * 3 / 2)) steps += 1;
        try testing.expectEqual(@as(u64, 0), r.left);
        // Three whole groups, the fourth with the short fifth behind it, then the fixed tensor past the other file's
        // header.
        try testing.expectEqual(@as(usize, 5), steps);
        try testing.expectEqual(@as(u64, 5), vfs.pinned_reads.load(.monotonic) - before);
        try got.expect("f", f);
        try got.expect("k", k);
    }
    // The third group's block, rotted: the steps before it land, the one that reads it fails as a load does.
    var vfs = try Vfs.open(ta, tio, vroot, .{});
    defer vfs.close();
    const pf = try vfs.pinFile(ta, "rows");
    const pl = pf.placed[2];
    vfs.unpinFile(ta, pf, &.{});
    try vfs.testFlipPlacedByte(pl);
    var got: Taken = .{};
    defer got.deinit();
    var r = vt.Reader.init(vfs);
    defer r.deinit();
    _ = try r.add("rows", arena.allocator(), got.sink());
    try testing.expect(try r.step(group_bytes));
    try testing.expect(try r.step(group_bytes));
    try expectError(error.TensorError, r.step(group_bytes));
}

test "prefix_vfs_tensors: Parts.initFromBytes round-trips valid safetensors and rejects malformed headers/offsets" {
    const disk_format = @import("disk_format.zig");

    const Src = struct {
        list: []const disk_format.TensorDesc,
        pub fn len(self: @This()) usize {
            return self.list.len;
        }
        pub fn desc(self: @This(), i: usize) !disk_format.TensorDesc {
            return self.list[i];
        }
    };
    const descs = [_]disk_format.TensorDesc{
        .{ .key = "l0.conv", .dtype = "U8", .shape = &.{ 2, 4 }, .nbytes = 8 },
        .{ .key = "l0.ssm", .dtype = "F32", .shape = &.{ 1, 2 }, .nbytes = 8 },
    };
    const meta = [_]vt.MetaPair{ .{ .key = "layers", .value = "1" }, .{ .key = "init", .value = "0" } };
    const head = try disk_format.encodeHeader(ta, Src{ .list = &descs }, &meta);
    defer ta.free(head);
    const body = [_]u8{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 };
    const image = try ta.alloc(u8, head.len + body.len);
    defer ta.free(image);
    @memcpy(image[0..head.len], head);
    @memcpy(image[head.len..], &body);

    var env: Env = undefined;
    try env.init();
    defer env.deinit();
    const vroot = try env.path("vfs", .{});
    defer ta.free(vroot);
    const vfs = try Vfs.open(ta, tio, vroot, .{});
    defer vfs.close();
    const ticket = try vt.stageSafetensorsBytes(vfs, "s0000128.safetensors", .replace, image, .ssm);
    const landed = try vfs.publish(ticket);
    try testing.expectEqual(@as(u64, image.len), landed.size);
    const regen = try vt.regenerate(vfs, ta, "s0000128.safetensors");
    defer ta.free(regen);
    try testing.expectEqualSlices(u8, image, regen);

    // Malformed images must return SafetensorsCorrupt without panicking.
    try expectError(error.SafetensorsCorrupt, vt.Parts.initFromBytes(ta, "short"));
    var huge_hdr: [16]u8 = @splat(0);
    std.mem.writeInt(u64, huge_hdr[0..8], st.MAX_HEADER_BYTES + 1, .little);
    try expectError(error.SafetensorsCorrupt, vt.Parts.initFromBytes(ta, &huge_hdr));
    try expectError(error.SafetensorsCorrupt, vt.Parts.initFromBytes(ta, image[0 .. image.len - 4]));
    var past_end: [16]u8 = @splat(0);
    std.mem.writeInt(u64, past_end[0..8], 100, .little);
    try expectError(error.SafetensorsCorrupt, vt.Parts.initFromBytes(ta, &past_end));
}

test "Vfs.readRun: splits >1024 iovecs, skips middle zero-length slices, rejects off_t overflow and truncated-pack EOF" {
    var env: Env = undefined;
    try env.init();
    defer env.deinit();
    const vroot = try env.path("vfs", .{});
    defer ta.free(vroot);

    const payload_len: usize = 1500 * 4;
    const payload = try ta.alloc(u8, payload_len);
    defer ta.free(payload);
    for (payload, 0..) |*b, i| b.* = @truncate(i *% 31 +% 7);

    var pl: Vfs.Placed = undefined;
    {
        var vfs = try Vfs.open(ta, tio, vroot, .{});
        defer vfs.close();
        try vfs.writeBytes("blob", .kv, payload);
        const pf = try vfs.pinFile(ta, "blob");
        defer vfs.unpinFile(ta, pf, &.{});
        try testing.expectEqual(@as(usize, 1), pf.placed.len);
        pl = pf.placed[0];

        // 1) >1024 iovecs (1500 slices of 4 bytes) with zero-length slices at start, middle, and end.
        const out = try ta.alloc(u8, payload_len);
        defer ta.free(out);
        @memset(out, 0);
        var dsts: std.ArrayList([]u8) = .empty;
        defer dsts.deinit(ta);
        try dsts.append(ta, out[0..0]);
        for (0..1500) |i| {
            if (i == 500 or i == 1024) try dsts.append(ta, out[0..0]);
            try dsts.append(ta, out[i * 4 ..][0..4]);
        }
        try dsts.append(ta, out[0..0]);

        const reads_before = vfs.pinned_reads.load(.monotonic);
        try vfs.readRun(pl.pack, pl.off, dsts.items);
        try testing.expect(vfs.pinned_reads.load(.monotonic) - reads_before >= 2);
        try testing.expectEqualSlices(u8, payload, out);

        // 2) at + bytes overflowing off_t must return error.VfsCorrupt BEFORE issuing preadv (never EINVAL).
        var ov_buf: [8]u8 = undefined;
        const max_off: u64 = @intCast(std.math.maxInt(std.c.off_t));
        const reads_ov = vfs.pinned_reads.load(.monotonic);
        try expectError(error.VfsCorrupt, vfs.readRun(pl.pack, max_off - 4, &.{ov_buf[0..8]}));
        try testing.expectEqual(reads_ov, vfs.pinned_reads.load(.monotonic));
    }

    // 3) Truncated pack EOF (rc == 0) must return error.VfsCorrupt.
    const pack_path = try env.path("vfs/v/packs/{d}.pack", .{pl.pack});
    defer ta.free(pack_path);
    {
        const f = try std.Io.Dir.openFileAbsolute(tio, pack_path, .{ .mode = .read_write });
        defer f.close(tio);
        try f.setLength(tio, pl.off + payload_len / 2);
    }
    var vfs = try Vfs.open(ta, tio, vroot, .{});
    defer vfs.close();
    const trunc_out = try ta.alloc(u8, payload_len);
    defer ta.free(trunc_out);
    try expectError(error.VfsCorrupt, vfs.readRun(pl.pack, pl.off, &.{trunc_out}));
}

test "tensor files on the vfs: Reader handles deduped shared extents into two distinct destinations and cleans up atomically on add failure" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    var env: Env = undefined;
    try env.init();
    defer env.deinit();
    const vroot = try env.path("vfs", .{});
    defer ta.free(vroot);

    const a = makeArray(&.{ 3, 256 }, .float32, 17);
    defer _ = mlx.mlx_array_free(a);
    const b = makeArray(&.{ 2, 128 }, .float32, 29);
    defer _ = mlx.mlx_array_free(b);
    {
        var vfs = try Vfs.open(ta, tio, vroot, .{});
        defer vfs.close();
        _ = try vt.saveTensors(vfs, "dup_a", &.{.{ .key = "t", .arr = a }}, &.{}, &.{}, .kv, s);
        _ = try vt.saveTensors(vfs, "dup_b", &.{.{ .key = "t", .arr = a }}, &.{}, &.{}, .kv, s);
        _ = try vt.saveTensors(vfs, "two", &.{ .{ .key = "t0", .arr = a }, .{ .key = "t1", .arr = b } }, &.{}, &.{}, .kv, s);
    }

    var vfs = try Vfs.open(ta, tio, vroot, .{});
    defer vfs.close();
    // Verify dup_a and dup_b actually deduplicated to the same pack extent.
    {
        const pfa = try vfs.pinFile(ta, "dup_a");
        defer vfs.unpinFile(ta, pfa, &.{});
        const pfb = try vfs.pinFile(ta, "dup_b");
        defer vfs.unpinFile(ta, pfb, &.{});
        try testing.expectEqual(pfa.placed[0].pack, pfb.placed[0].pack);
        try testing.expectEqual(pfa.placed[0].off, pfb.placed[0].off);
    }

    var arena = std.heap.ArenaAllocator.init(ta);
    defer arena.deinit();
    var got_a: Taken = .{};
    defer got_a.deinit();
    var got_b: Taken = .{};
    defer got_b.deinit();
    var r = vt.Reader.init(vfs);
    defer r.deinit();
    _ = try r.add("dup_a", arena.allocator(), got_a.sink());
    _ = try r.add("dup_b", arena.allocator(), got_b.sink());
    const items_before_fail = r.items.items.len;
    const left_before_fail = r.left;

    // A failing sink on `add` must roll back BOTH queued items and pinned sources atomically.
    const FailOnSecond = struct {
        calls: usize = 0,
        buf: [3 * 256 * 4]u8 = undefined,
        fn dest(ctx: *anyopaque, _: vt.Named) anyerror!?[]u8 {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.calls += 1;
            if (self.calls == 1) return &self.buf;
            return error.InjectedSinkFailure;
        }
    };
    var failing: FailOnSecond = .{};
    try expectError(error.InjectedSinkFailure, r.add("two", arena.allocator(), .{ .ctx = &failing, .dest = FailOnSecond.dest }));
    try testing.expectEqual(@as(usize, 2), r.sources.items.len);
    try testing.expectEqual(items_before_fail, r.items.items.len);
    try testing.expectEqual(left_before_fail, r.left);

    while (try r.step(std.math.maxInt(u64))) {}
    try got_a.expect("t", a);
    try got_b.expect("t", a);
}

fn buildRawSafetensorsImage(a: std.mem.Allocator, keys: []const []const u8, bodies: []const []const u8) ![]u8 {
    const disk_format = @import("disk_format.zig");
    const shapes = try a.alloc([1]c_int, bodies.len);
    defer a.free(shapes);
    for (bodies, shapes) |b, *sh| sh.* = .{@intCast(b.len)};
    const Src = struct {
        keys: []const []const u8,
        bodies: []const []const u8,
        shapes: []const [1]c_int,
        pub fn len(self: @This()) usize {
            return self.keys.len;
        }
        pub fn desc(self: @This(), i: usize) !disk_format.TensorDesc {
            return .{
                .key = self.keys[i],
                .dtype = "U8",
                .shape = &self.shapes[i],
                .nbytes = self.bodies[i].len,
            };
        }
    };
    const head = try disk_format.encodeHeader(a, Src{ .keys = keys, .bodies = bodies, .shapes = shapes }, &.{});
    defer a.free(head);
    var total: usize = head.len;
    for (bodies) |b| total += b.len;
    const out = try a.alloc(u8, total);
    @memcpy(out[0..head.len], head);
    var off: usize = head.len;
    for (bodies) |b| {
        @memcpy(out[off..][0..b.len], b);
        off += b.len;
    }
    return out;
}

test "Reader parallel: parseRestoreWorkers clamps invalid, zero, negative, valid, and overflow values" {
    try testing.expectEqual(@as(usize, 8), vt.Reader.parseRestoreWorkers(null));
    try testing.expectEqual(@as(usize, 8), vt.Reader.parseRestoreWorkers(""));
    try testing.expectEqual(@as(usize, 8), vt.Reader.parseRestoreWorkers("  \t\n"));
    try testing.expectEqual(@as(usize, 8), vt.Reader.parseRestoreWorkers("abc"));
    try testing.expectEqual(@as(usize, 8), vt.Reader.parseRestoreWorkers("-abc"));
    try testing.expectEqual(@as(usize, 1), vt.Reader.parseRestoreWorkers("0"));
    try testing.expectEqual(@as(usize, 1), vt.Reader.parseRestoreWorkers("1"));
    try testing.expectEqual(@as(usize, 1), vt.Reader.parseRestoreWorkers("-1"));
    try testing.expectEqual(@as(usize, 1), vt.Reader.parseRestoreWorkers("-999999999999999999999999999"));
    try testing.expectEqual(@as(usize, 4), vt.Reader.parseRestoreWorkers(" 4\t"));
    try testing.expectEqual(@as(usize, 32), vt.Reader.parseRestoreWorkers("32"));
    try testing.expectEqual(@as(usize, 32), vt.Reader.parseRestoreWorkers("128"));
    try testing.expectEqual(@as(usize, 32), vt.Reader.parseRestoreWorkers("999999999999999999999999999"));
}

test "Reader parallel: stageLenFor returns 0 below 64 KiB, aligns to 16 KiB, and caps at MAX_STAGE_BYTES (2 MiB)" {
    try testing.expectEqual(@as(usize, 0), vt.Reader.stageLenFor(0));
    try testing.expectEqual(@as(usize, 0), vt.Reader.stageLenFor(64 * 1024 - 1));
    try testing.expectEqual(@as(usize, 96 * 1024), vt.Reader.stageLenFor(64 * 1024));
    try testing.expectEqual(@as(usize, 128 * 1024), vt.Reader.stageLenFor(86_400));
    try testing.expectEqual(@as(usize, 2 << 20), vt.Reader.stageLenFor(2 << 20));
    try testing.expectEqual(@as(usize, 2 << 20), vt.Reader.stageLenFor(8 << 20));
    try testing.expectEqual(@as(usize, 2 << 20), vt.Reader.stageLenFor(std.math.maxInt(u64)));
    try testing.expectEqual(@as(usize, 0), vt.Reader.stageLenFor(100_000) % 16384);
}

test "Reader parallel: multi-file multi-run restore across >256 tensors and >16 packs matches serial bit-exact" {
    var env: Env = undefined;
    try env.init();
    defer env.deinit();
    const vroot = try env.path("vfs", .{});
    defer ta.free(vroot);

    // 20 files x 15 tensors = 300 distinct tensors (> WORKER_DST_CAP = 256) spread across >16 packs
    // (small pack_limit = 8 KiB exercises PackFiles LRU eviction and uncached FD fallback concurrently).
    const n_files: usize = 20;
    const per_file: usize = 15;
    const n_tensors = n_files * per_file;
    var key_arena = std.heap.ArenaAllocator.init(ta);
    defer key_arena.deinit();
    const ka = key_arena.allocator();
    const all_keys = try ka.alloc([]const u8, n_tensors);
    const all_bodies = try ka.alloc([]const u8, n_tensors);
    for (0..n_tensors) |i| {
        all_keys[i] = try std.fmt.allocPrint(ka, "t_{d:0>3}", .{i});
        const len: usize = 256 + (i % 7) * 64;
        const body = try ka.alloc(u8, len);
        for (body, 0..) |*b, j| b.* = @truncate((i *% 131 +% j *% 17) ^ 0xa5);
        all_bodies[i] = body;
    }

    {
        const vfs = try Vfs.open(ta, tio, vroot, .{ .pack_limit = 8 << 10 });
        defer vfs.close();
        for (0..n_files) |fi| {
            const path = try std.fmt.allocPrint(ka, "f{d:0>2}.safetensors", .{fi});
            const img = try buildRawSafetensorsImage(ta, all_keys[fi * per_file ..][0..per_file], all_bodies[fi * per_file ..][0..per_file]);
            defer ta.free(img);
            const tk = try vt.stageSafetensorsBytes(vfs, path, .replace, img, .kv);
            _ = try vfs.publish(tk);
        }
    }

    var serial_verified: u64 = 0;
    for ([_]usize{ 1, 4, 8, 32 }) |workers| {
        const vfs = try Vfs.open(ta, tio, vroot, .{ .pack_limit = 8 << 10 });
        defer vfs.close();
        var arena = std.heap.ArenaAllocator.init(ta);
        defer arena.deinit();
        var got: Taken = .{};
        defer got.deinit();
        var r = vt.Reader.init(vfs);
        defer r.deinit();
        for (0..n_files) |fi| {
            const path = try std.fmt.allocPrint(ka, "f{d:0>2}.safetensors", .{fi});
            _ = try r.add(path, arena.allocator(), got.sink());
        }
        try testing.expectEqual(n_tensors, r.items.items.len);
        const initial_left = r.left;
        try testing.expect(initial_left > 0);
        while (try r.stepWithWorkers(std.math.maxInt(u64), workers)) {}
        try testing.expectEqual(@as(u64, 0), r.left);
        try testing.expect(r.runs > 1);
        for (all_keys, all_bodies) |k, want| {
            const actual = got.map.get(k) orelse return error.TestExpectedEqual;
            try testing.expectEqualSlices(u8, want, actual);
        }
        r.deinit();
        // Reset r so defer r.deinit() is a no-op after verifying unpinFile's verify_count.
        r = vt.Reader.init(vfs);
        if (workers == 1) {
            serial_verified = vfs.verify_count;
            try testing.expect(serial_verified >= n_tensors);
        } else {
            try testing.expectEqual(serial_verified, vfs.verify_count);
        }
    }

    // Bounded multi-step parallel restore (max_bytes smaller than total): each step makes strict progress.
    {
        const vfs = try Vfs.open(ta, tio, vroot, .{ .pack_limit = 8 << 10 });
        defer vfs.close();
        var arena = std.heap.ArenaAllocator.init(ta);
        defer arena.deinit();
        var got: Taken = .{};
        defer got.deinit();
        var r = vt.Reader.init(vfs);
        defer r.deinit();
        for (0..n_files) |fi| {
            const path = try std.fmt.allocPrint(ka, "f{d:0>2}.safetensors", .{fi});
            _ = try r.add(path, arena.allocator(), got.sink());
        }
        var steps: usize = 0;
        var prev_left = r.left;
        while (try r.stepWithWorkers(16 << 10, 8)) {
            steps += 1;
            try testing.expect(r.left < prev_left);
            prev_left = r.left;
        }
        try testing.expect(steps >= 4);
        try testing.expectEqual(@as(u64, 0), r.left);
        for (all_keys, all_bodies) |k, want| {
            try testing.expectEqualSlices(u8, want, got.map.get(k) orelse return error.TestExpectedEqual);
        }
    }
}

test "Reader parallel: >256 outer slices in a single row-mapped block exercises heap fallback in executeRunRange" {
    const disk_format = @import("disk_format.zig");
    var env: Env = undefined;
    try env.init();
    defer env.deinit();
    const vroot = try env.path("vfs", .{});
    defer ta.free(vroot);

    // Row-mapped tensor [outer=300, rows=4, inner=8] U8 on axis=1 (`code = 2`), split into 2 row groups
    // of 2 rows each. Each item has `outer = 300 > WORKER_DST_CAP (256)`, forcing:
    //  1) planner splits the two contiguous blocks into 2 runs (`300 + 300 > 256`),
    //  2) both parallel workers take the `heap_dsts` fallback (`n_dsts == 300 > 256`) and scatter strided rows.
    const outer: usize = 300;
    const rows: usize = 4;
    const inner: usize = 8;
    const nbytes = outer * rows * inner;
    const want = try ta.alloc(u8, nbytes);
    defer ta.free(want);
    for (want, 0..) |*b, i| b.* = @truncate((i *% 53 +% 11) ^ 0x3c);

    const Src = struct {
        pub fn len(_: @This()) usize {
            return 1;
        }
        pub fn desc(_: @This(), _: usize) !disk_format.TensorDesc {
            return .{ .key = "wide_row", .dtype = "U8", .shape = &.{ outer, rows, inner }, .nbytes = nbytes };
        }
    };
    const head = try disk_format.encodeHeader(ta, Src{}, &.{});
    const g0 = try ta.alloc(u8, outer * 2 * inner);
    const g1 = try ta.alloc(u8, outer * 2 * inner);
    for (0..outer) |o| {
        const row_stride = rows * inner;
        @memcpy(g0[o * 2 * inner ..][0 .. 2 * inner], want[o * row_stride ..][0 .. 2 * inner]);
        @memcpy(g1[o * 2 * inner ..][0 .. 2 * inner], want[o * row_stride + 2 * inner ..][0 .. 2 * inner]);
    }
    const row_tag: u32 = (1 + 1) << 24;
    const segs = try ta.alloc(prefix_vfs.Segment, 3);
    segs[0] = .{ .bytes = g0, .tensor = row_tag, .group = 0 };
    segs[1] = .{ .bytes = g1, .tensor = row_tag, .group = 1 };
    segs[2] = .{ .bytes = head };

    {
        const vfs = try Vfs.open(ta, tio, vroot, .{});
        defer vfs.close();
        const tk = try vfs.hold("wide.safetensors", .replace, .{ .kind = .kv, .segments = segs });
        _ = try vfs.publish(tk);
    }

    const vfs = try Vfs.open(ta, tio, vroot, .{});
    defer vfs.close();
    var arena = std.heap.ArenaAllocator.init(ta);
    defer arena.deinit();
    var got: Taken = .{};
    defer got.deinit();
    var r = vt.Reader.init(vfs);
    defer r.deinit();
    _ = try r.add("wide.safetensors", arena.allocator(), got.sink());
    try testing.expectEqual(@as(usize, 2), r.items.items.len);
    try testing.expect(!try r.stepWithWorkers(std.math.maxInt(u64), 4));
    try testing.expectEqual(@as(u64, 2), r.runs);
    try testing.expectEqual(@as(u64, 0), r.left);
    try testing.expectEqualSlices(u8, want, got.map.get("wide_row") orelse return error.TestExpectedEqual);
}

test "Reader parallel: corrupt block mid-batch cancels workers, leaves corrupt block unverified, and reports TensorError" {
    var env: Env = undefined;
    try env.init();
    defer env.deinit();
    const vroot = try env.path("vfs", .{});
    defer ta.free(vroot);

    const n_files: usize = 8;
    var key_arena = std.heap.ArenaAllocator.init(ta);
    defer key_arena.deinit();
    const ka = key_arena.allocator();
    const keys = try ka.alloc([]const u8, n_files);
    const bodies = try ka.alloc([]const u8, n_files);
    const paths = try ka.alloc([]const u8, n_files);
    for (0..n_files) |i| {
        keys[i] = try std.fmt.allocPrint(ka, "k_{d}", .{i});
        paths[i] = try std.fmt.allocPrint(ka, "c_{d}.safetensors", .{i});
        const buf = try ka.alloc(u8, 4096);
        for (buf, 0..) |*b, j| b.* = @truncate((i *% 29 +% j) ^ 0x55);
        bodies[i] = buf;
    }

    {
        const vfs = try Vfs.open(ta, tio, vroot, .{ .pack_limit = 6 << 10 });
        defer vfs.close();
        for (0..n_files) |i| {
            const img = try buildRawSafetensorsImage(ta, keys[i .. i + 1], bodies[i .. i + 1]);
            defer ta.free(img);
            const tk = try vt.stageSafetensorsBytes(vfs, paths[i], .replace, img, .kv);
            _ = try vfs.publish(tk);
        }
    }

    const vfs = try Vfs.open(ta, tio, vroot, .{ .pack_limit = 6 << 10 });
    defer vfs.close();

    // Flip a byte in file #4's data block (non-header extent).
    const corrupt_pl: Vfs.Placed = blk: {
        const pf = try vfs.pinFile(ta, paths[4]);
        defer vfs.unpinFile(ta, pf, &.{});
        for (pf.placed) |pl| {
            if (pl.tensor != prefix_vfs.UNTAGGED) break :blk pl;
        }
        return error.TestExpectedEqual;
    };
    try vfs.testFlipPlacedByte(corrupt_pl);

    var arena = std.heap.ArenaAllocator.init(ta);
    defer arena.deinit();
    // Run twice to prove the failed block was NOT marked verified on the first Reader's deinit/unpinFile.
    for (0..2) |_| {
        var got: Taken = .{};
        defer got.deinit();
        var r = vt.Reader.init(vfs);
        defer r.deinit();
        for (paths) |p| _ = try r.add(p, arena.allocator(), got.sink());
        try expectError(error.TensorError, r.stepWithWorkers(std.math.maxInt(u64), 8));
        try testing.expectEqualStrings(paths[4], r.failed orelse "");
    }

    // Repair the flipped byte and verify parallel restore now succeeds bit-exact.
    try vfs.testFlipPlacedByte(corrupt_pl);
    var got_ok: Taken = .{};
    defer got_ok.deinit();
    var r_ok = vt.Reader.init(vfs);
    defer r_ok.deinit();
    for (paths) |p| _ = try r_ok.add(p, arena.allocator(), got_ok.sink());
    try testing.expect(!try r_ok.stepWithWorkers(std.math.maxInt(u64), 8));
    try testing.expectEqual(@as(u64, 0), r_ok.left);
    for (keys, bodies) |k, want| {
        try testing.expectEqualSlices(u8, want, got_ok.map.get(k) orelse return error.TestExpectedEqual);
    }
}
