//! Indexed safetensors directory reader and BF16 scalar helpers shared by
//! Mistral-5 packing (`arch/mistral5_lossless_pack.zig`) and tuning (`tune/tune_mistral5.zig`).
const std = @import("std");
const Alloc = std.mem.Allocator;
const Bytes = []const u8;
const fmt = std.fmt.allocPrint;
const Io = std.Io;

fn eq(x: Bytes, y: Bytes) bool {
    return std.mem.eql(u8, x, y);
}

pub fn fromBf(x: u16) f32 {
    return @bitCast(@as(u32, x) << 16);
}

pub fn bf(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    // Preserve NaNs (quiet sNaNs and prevent qNaN carry wraparound into +-0.0).
    if ((bits & 0x7FFF_FFFF) > 0x7F80_0000) return @truncate((bits >> 16) | 0x0040);
    return @truncate((bits +% 0x7fff +% ((bits >> 16) & 1)) >> 16);
}

pub const index_name = "consolidated.safetensors.index.json";

pub const Index = struct {
    weight_map: std.json.ArrayHashMap(Bytes) = .{},
    metadata: struct { total_size: usize = 0 } = .{},
};

pub const Desc = struct {
    dtype: Bytes,
    shape: []const usize,
    data_offsets: [2]usize,

    pub fn fp8(d: Desc) bool {
        return eq(d.dtype, "F8_E4M3") or eq(d.dtype, "F8_E4M3FN");
    }

    pub fn size(d: Desc) !usize {
        var n: usize = if (d.fp8() or eq(d.dtype, "I8") or eq(d.dtype, "U8") or eq(d.dtype, "F8_E8M0")) 1 else if (eq(d.dtype, "BF16") or eq(d.dtype, "F16") or eq(d.dtype, "U16")) 2 else if (eq(d.dtype, "F32") or eq(d.dtype, "U32") or eq(d.dtype, "I32")) 4 else if (eq(d.dtype, "U64")) 8 else return error.UnsupportedDtype;
        for (d.shape) |dim| n = try std.math.mul(usize, n, dim);
        return n;
    }
};

pub const Entry = struct { desc: Desc, file: Io.File, pos: usize };

pub fn readAt(f: Io.File, io: Io, pos: usize, dst: []u8) !void {
    const chunk_max: usize = 256 << 20;
    var done: usize = 0;
    while (done < dst.len) {
        const take = @min(dst.len - done, chunk_max);
        if (try f.readPositionalAll(io, dst[done .. done + take], pos + done) != take) return error.TruncatedTensor;
        done += take;
    }
}

pub fn jsonFile(comptime T: type, a: Alloc, io: Io, dir: Io.Dir, name: Bytes) !T {
    const bytes = try dir.readFileAlloc(io, name, a, .limited(128 << 20));
    return std.json.parseFromSliceLeaky(T, a, bytes, .{ .ignore_unknown_fields = true });
}

pub const Source = struct {
    io: Io,
    files: std.array_hash_map.String(Io.File) = .empty,
    entries: std.array_hash_map.String(Entry) = .empty,

    pub fn open(a: Alloc, io: Io, dir: Io.Dir) !Source {
        return openIndex(a, io, dir, try jsonFile(Index, a, io, dir, index_name));
    }

    fn openIndex(a: Alloc, io: Io, dir: Io.Dir, index: Index) !Source {
        var src = Source{ .io = io };
        errdefer src.close();
        for (index.weight_map.map.values()) |name| {
            if (src.files.contains(name)) continue;
            if (!std.mem.endsWith(u8, name, ".safetensors") or std.mem.findAny(u8, name, "/\\\x00") != null) return error.InvalidShardName;
            try src.files.ensureUnusedCapacity(a, 1);
            const f = try dir.openFile(io, name, .{});
            src.files.putAssumeCapacity(name, f);
            var prefix: [8]u8 = undefined;
            try readAt(f, io, 0, &prefix);
            const len = std.mem.readInt(u64, &prefix, .little);
            const end = try f.length(io);
            if (len > 100_000_000 or len + 8 > end) return error.InvalidHeader;
            const raw = try a.alloc(u8, len);
            try readAt(f, io, 8, raw);
            const header = try std.json.parseFromSliceLeaky(std.json.Value, a, raw, .{});
            if (header != .object) return error.InvalidHeader;
            var it = header.object.iterator();
            while (it.next()) |kv| {
                const key = kv.key_ptr.*;
                if (eq(key, "__metadata__")) continue;
                if (!eq(index.weight_map.map.get(key) orelse return error.InvalidIndex, name)) return error.InvalidIndex;
                const d = try std.json.parseFromValueLeaky(Desc, a, kv.value_ptr.*, .{});
                const lo, const hi = d.data_offsets;
                if (lo > hi or hi > end - 8 - len or hi - lo != try d.size()) return error.BadShape;
                try src.entries.put(a, key, .{ .file = f, .pos = 8 + len + lo, .desc = d });
            }
        }
        if (src.entries.count() != index.weight_map.map.count()) return error.InvalidIndex;
        return src;
    }

    pub fn mxExpertParts(src: *const Source, a: Alloc, prefix: Bytes, id: usize, h: usize, l: usize) ![4]Bytes {
        var parts: [4]Bytes = undefined;
        for ([_]Bytes{ "w1.weight", "w1.weight_scale", "w2.weight", "w2.weight_scale" }, 0..) |suffix, i| {
            const key = try fmt(a, "{s}.{d}.{s}", .{ prefix, id, suffix });
            const d = (src.entries.get(key) orelse return error.MissingWeight).desc;
            const rows = if (i < 2) h else l;
            const cols = (if (i < 2) l else h) / @as(usize, if (i % 2 == 0) 2 else 32);
            if (!std.mem.eql(usize, d.shape, &.{ rows, cols }) or !(eq(d.dtype, "U8") or (i % 2 == 1 and eq(d.dtype, "F8_E8M0")))) return error.BadShape;
            parts[i] = try src.read(a, key);
        }
        return parts;
    }

    pub fn close(src: *Source) void {
        for (src.files.values()) |f| f.close(src.io);
    }

    pub fn read(src: *const Source, a: Alloc, key: Bytes) !Bytes {
        const entry = src.entries.get(key) orelse return error.MissingWeight;
        const data = try a.alloc(u8, try entry.desc.size());
        errdefer a.free(data);
        try readAt(entry.file, src.io, entry.pos, data);
        return data;
    }
};

test "safetensors_dir: bf preserves NaNs without wraparound to +-0.0 and Source.read frees buffer on short read" {
    const t = std.testing;
    const expectError = @import("test_expect.zig").expectError;

    // 1. qNaN with all-1 lower bits (0x7FFF_FFFF / 0xFFFF_FFFF) must remain NaN, never wrap into +-0.0.
    const pos_nan: f32 = @bitCast(@as(u32, 0x7FFF_FFFF));
    const neg_nan: f32 = @bitCast(@as(u32, 0xFFFF_FFFF));
    const snan: f32 = @bitCast(@as(u32, 0x7F80_0001));
    for ([_]f32{ pos_nan, neg_nan, snan }) |v| {
        const bits = bf(v);
        try t.expectEqual(@as(u16, 0x7F80), bits & 0x7F80);
        try t.expect((bits & 0x007F) != 0);
    }

    // 2. Source.read must not leak its allocated buffer when readAt fails with TruncatedTensor.
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(t.io, .{ .sub_path = "short.bin", .data = "abcd" });
    const f = try tmp.dir.openFile(t.io, "short.bin", .{});
    defer f.close(t.io);
    var src = Source{ .io = t.io };
    defer src.entries.deinit(t.allocator);
    const shape = [_]usize{8};
    try src.entries.put(t.allocator, "w", .{
        .file = f,
        .pos = 0,
        .desc = .{ .dtype = "U8", .shape = &shape, .data_offsets = .{ 0, 8 } },
    });
    try expectError(error.TruncatedTensor, src.read(t.allocator, "w"));
}
