//! Pure header parser and file validator for lossless compressed `engram_table.bin` files
//! (safetensors container with `__metadata__.format == "sushi-engram-v1"` holding one or more
//! per-row compressed `<weight_name>.{meta,blocks,lens,data}` table quartets). Links no MLX.
const std = @import("std");
const posix = std.posix;
const io_util = @import("io_util.zig");
const codec = @import("engram_codec.zig");

pub const file_name = "engram_table.bin";
pub const format_name = "sushi-engram-v1";
pub const codec_name = "huff12-row-v1";

/// Caps header allocation during `pack_state` scans while comfortably covering multi-table headers.
pub const MAX_HEADER_BYTES: u64 = 256 << 10;

pub const Region = struct {
    rows: u64,
    start: u64,
    end: u64,

    pub fn len(self: Region) u64 {
        return self.end - self.start;
    }

    fn overlaps(a: Region, b: Region) bool {
        return a.start < b.end and b.start < a.end;
    }
};

pub const TableEntry = struct {
    meta: codec.Meta,
    meta_off: u64,
    blocks_off: u64,
    blocks_len: u64,
    lens_off: u64,
    lens_len: u64,
    data_off: u64,
    data_len: u64,
};

fn headerRegion1D(
    obj: std.json.ObjectMap,
    key: []const u8,
    dtype: []const u8,
    elem: u64,
    file_size: u64,
    data_off: u64,
) !Region {
    const v = obj.get(key) orelse return error.EngramTableMissing;
    if (v != .object) return error.EngramTableHeader;
    const o = v.object;
    const dt = o.get("dtype") orelse return error.EngramTableHeader;
    if (dt != .string or !std.mem.eql(u8, dt.string, dtype)) return error.EngramTableHeader;
    const shape = o.get("shape") orelse return error.EngramTableHeader;
    if (shape != .array or shape.array.items.len != 1) return error.EngramTableHeader;
    if (shape.array.items[0] != .integer) return error.EngramTableHeader;
    const dofs = o.get("data_offsets") orelse return error.EngramTableHeader;
    if (dofs != .array or dofs.array.items.len != 2) return error.EngramTableHeader;
    if (dofs.array.items[0] != .integer or dofs.array.items[1] != .integer) return error.EngramTableHeader;

    const count_i = shape.array.items[0].integer;
    const start_i = dofs.array.items[0].integer;
    const end_i = dofs.array.items[1].integer;
    if (count_i < 0 or start_i < 0 or end_i < start_i) return error.EngramTableHeader;
    const count: u64 = @intCast(count_i);
    const start: u64 = @intCast(start_i);
    const end: u64 = @intCast(end_i);
    const need = std.math.mul(u64, count, elem) catch return error.EngramTableHeader;
    if (end - start != need) return error.EngramTableHeader;
    const abs_end = std.math.add(u64, data_off, end) catch return error.EngramTableTruncated;
    if (abs_end > file_size) return error.EngramTableTruncated;
    if (io_util.checkedOffT(data_off, end) == null) return error.EngramTableHeader;
    return .{ .rows = count, .start = start, .end = end };
}

fn validateMetadata(obj: std.json.ObjectMap) !void {
    const meta_v = obj.get("__metadata__") orelse return error.EngramTableHeader;
    if (meta_v != .object) return error.EngramTableHeader;
    const meta = meta_v.object;
    const fmt_v = meta.get("format") orelse return error.EngramTableHeader;
    if (fmt_v != .string or !std.mem.eql(u8, fmt_v.string, format_name)) return error.EngramTableHeader;
    if (meta.get("codec")) |cv| {
        if (cv != .string or !std.mem.eql(u8, cv.string, codec_name)) return error.EngramTableHeader;
    }
}

fn resolveQuartet(
    a: std.mem.Allocator,
    obj: std.json.ObjectMap,
    weight_name: []const u8,
    meta_bytes_slice: []const u8,
    file_size: u64,
    data_off: u64,
) !TableEntry {
    const meta_key = try std.fmt.allocPrint(a, "{s}.meta", .{weight_name});
    const blocks_key = try std.fmt.allocPrint(a, "{s}.blocks", .{weight_name});
    const lens_key = try std.fmt.allocPrint(a, "{s}.lens", .{weight_name});
    const data_key = try std.fmt.allocPrint(a, "{s}.data", .{weight_name});

    const r_meta = try headerRegion1D(obj, meta_key, "U8", 1, file_size, data_off);
    if (r_meta.rows != codec.meta_bytes) return error.EngramTableHeader;
    const meta = try codec.Meta.decode(meta_bytes_slice);

    const want_blocks = (codec.Meta.blockCount(meta.rows) + 1);
    const r_blocks = headerRegion1D(obj, blocks_key, "U64", 8, file_size, data_off) catch |err|
        return if (err == error.EngramTableMissing) error.EngramTableHeader else err;
    if (r_blocks.rows != want_blocks) return error.EngramTableHeader;

    const lens_dtype = if (meta.len_elem_bytes == 1) "U8" else "U16";
    const r_lens = headerRegion1D(obj, lens_key, lens_dtype, meta.len_elem_bytes, file_size, data_off) catch |err|
        return if (err == error.EngramTableMissing) error.EngramTableHeader else err;
    if (r_lens.rows != meta.rows) return error.EngramTableHeader;

    const r_data = headerRegion1D(obj, data_key, "U8", 1, file_size, data_off) catch |err|
        return if (err == error.EngramTableMissing) error.EngramTableHeader else err;
    if (r_data.rows != meta.payload_bytes) return error.EngramTableHeader;

    const regs = [_]Region{ r_meta, r_blocks, r_lens, r_data };
    for (0..regs.len) |i| {
        for (i + 1..regs.len) |j| {
            if (regs[i].overlaps(regs[j])) return error.EngramTableHeader;
        }
    }

    return .{
        .meta = meta,
        .meta_off = data_off + r_meta.start,
        .blocks_off = data_off + r_blocks.start,
        .blocks_len = r_blocks.len(),
        .lens_off = data_off + r_lens.start,
        .lens_len = r_lens.len(),
        .data_off = data_off + r_data.start,
        .data_len = r_data.len(),
    };
}

fn readExactFd(fd: c_int, dst: []u8, off: u64) !void {
    io_util.readExact(fd, dst, off) catch |err| return switch (err) {
        error.FillShortRead => error.EngramTableTruncated,
        else => error.EngramRead,
    };
}

/// Resolves and validates `<weight_name>.{meta,blocks,lens,data}` inside an open `engram_table.bin` descriptor.
pub fn locateTableFd(
    allocator: std.mem.Allocator,
    fd: c_int,
    file_size: u64,
    weight_name: []const u8,
) !TableEntry {
    if (file_size < 8) return error.EngramTableTruncated;
    var hlen_buf: [8]u8 = undefined;
    try readExactFd(fd, &hlen_buf, 0);
    const hlen_u64 = std.mem.readInt(u64, &hlen_buf, .little);
    if (hlen_u64 == 0 or hlen_u64 > MAX_HEADER_BYTES) return error.EngramTableHeader;
    if (hlen_u64 > file_size - 8) return error.EngramTableTruncated;
    const data_off = 8 + hlen_u64;

    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const header = try a.alloc(u8, @intCast(hlen_u64));
    try readExactFd(fd, header, 8);

    const parsed = std.json.parseFromSliceLeaky(std.json.Value, a, header, .{}) catch return error.EngramTableHeader;
    if (parsed != .object) return error.EngramTableHeader;
    const obj = parsed.object;
    try validateMetadata(obj);

    const meta_key = try std.fmt.allocPrint(a, "{s}.meta", .{weight_name});
    const r_meta = try headerRegion1D(obj, meta_key, "U8", 1, file_size, data_off);
    if (r_meta.rows != codec.meta_bytes) return error.EngramTableHeader;
    var meta_raw: [codec.meta_bytes]u8 = undefined;
    try readExactFd(fd, &meta_raw, data_off + r_meta.start);
    return resolveQuartet(a, obj, weight_name, &meta_raw, file_size, data_off);
}

const table_open_flags: posix.O = .{
    .ACCMODE = .RDONLY,
    .NONBLOCK = true,
    .NOCTTY = true,
    .CLOEXEC = true,
};

/// Reads `__metadata__.pack_revision` from `sub_path` (owned by `allocator`), or `null` when unstamped.
pub fn readPackRevision(io: std.Io, allocator: std.mem.Allocator, dir: std.Io.Dir, sub_path: []const u8) !?[]u8 {
    const fd = try posix.openat(dir.handle, sub_path, table_open_flags, 0);
    var file: std.Io.File = .{ .handle = fd, .flags = .{ .nonblocking = true } };
    defer file.close(io);
    const st = try file.stat(io);
    if (st.kind != .file) return error.EngramTableHeader;
    if (st.size < 8) return error.EngramTableTruncated;
    const cur_fl = std.c.fcntl(fd, std.c.F.GETFL, @as(c_int, 0));
    if (cur_fl >= 0) {
        const nonblock: c_int = @bitCast(posix.O{ .NONBLOCK = true });
        _ = std.c.fcntl(fd, std.c.F.SETFL, cur_fl & ~nonblock);
        file.flags.nonblocking = false;
    }
    var hlen_buf: [8]u8 = undefined;
    if (try file.readPositionalAll(io, &hlen_buf, 0) != hlen_buf.len) return error.EngramTableTruncated;
    const hlen_u64 = std.mem.readInt(u64, &hlen_buf, .little);
    if (hlen_u64 == 0 or hlen_u64 > MAX_HEADER_BYTES) return error.EngramTableHeader;
    if (hlen_u64 > st.size - 8) return error.EngramTableTruncated;
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const header = try a.alloc(u8, @intCast(hlen_u64));
    if (try file.readPositionalAll(io, header, 8) != header.len) return error.EngramTableTruncated;
    const parsed = std.json.parseFromSliceLeaky(std.json.Value, a, header, .{}) catch return error.EngramTableHeader;
    if (parsed != .object) return error.EngramTableHeader;
    try validateMetadata(parsed.object);
    const mv = parsed.object.get("__metadata__") orelse return error.EngramTableHeader;
    if (mv != .object) return error.EngramTableHeader;
    const rev = mv.object.get("pack_revision") orelse return null;
    if (rev != .string or rev.string.len == 0) return error.EngramTableHeader;
    return try allocator.dupe(u8, rev.string);
}

/// Validates an `engram_table.bin` file (following symlinks without blocking on FIFOs/devices):
/// checks the safetensors header, `__metadata__`, every `<weight_name>.{meta,blocks,lens,data}`
/// quartet, non-overlap across the entire file, and each `.meta` descriptor + Huffman Kraft sums.
pub fn validateFile(io: std.Io, allocator: std.mem.Allocator, dir: std.Io.Dir, sub_path: []const u8) !usize {
    const fd = try posix.openat(dir.handle, sub_path, table_open_flags, 0);
    var file: std.Io.File = .{ .handle = fd, .flags = .{ .nonblocking = true } };
    defer file.close(io);
    const st = try file.stat(io);
    if (st.kind != .file) return error.EngramTableHeader;
    if (st.size < 8) return error.EngramTableTruncated;
    const cur_fl = std.c.fcntl(fd, std.c.F.GETFL, @as(c_int, 0));
    if (cur_fl >= 0) {
        const nonblock: c_int = @bitCast(posix.O{ .NONBLOCK = true });
        _ = std.c.fcntl(fd, std.c.F.SETFL, cur_fl & ~nonblock);
        file.flags.nonblocking = false;
    }
    const size: u64 = st.size;
    var hlen_buf: [8]u8 = undefined;
    if (try file.readPositionalAll(io, &hlen_buf, 0) != hlen_buf.len) return error.EngramTableTruncated;
    const hlen_u64 = std.mem.readInt(u64, &hlen_buf, .little);
    if (hlen_u64 == 0 or hlen_u64 > MAX_HEADER_BYTES) return error.EngramTableHeader;
    if (hlen_u64 > size - 8) return error.EngramTableTruncated;
    const data_off: u64 = 8 + hlen_u64;

    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const header = try a.alloc(u8, @intCast(hlen_u64));
    if (try file.readPositionalAll(io, header, 8) != header.len) return error.EngramTableTruncated;

    const parsed = std.json.parseFromSliceLeaky(std.json.Value, a, header, .{}) catch return error.EngramTableHeader;
    if (parsed != .object) return error.EngramTableHeader;
    const obj = parsed.object;
    try validateMetadata(obj);

    var all_regions: std.ArrayList(Region) = .empty;
    var tables: usize = 0;
    var non_meta_keys: usize = 0;
    var pad_keys: usize = 0;
    for (obj.keys()) |k| {
        if (std.mem.eql(u8, k, "__metadata__")) continue;
        if (std.mem.startsWith(u8, k, "__pad__.")) {
            const r_pad = try headerRegion1D(obj, k, "U8", 1, size, data_off);
            try all_regions.append(a, r_pad);
            pad_keys += 1;
            continue;
        }
        non_meta_keys += 1;
        if (!std.mem.endsWith(u8, k, ".meta")) continue;
        const base = k[0 .. k.len - ".meta".len];
        if (base.len == 0) return error.EngramTableHeader;
        const r_meta = try headerRegion1D(obj, k, "U8", 1, size, data_off);
        if (r_meta.rows != codec.meta_bytes) return error.EngramTableHeader;
        var meta_raw: [codec.meta_bytes]u8 = undefined;
        if (try file.readPositionalAll(io, &meta_raw, data_off + r_meta.start) != meta_raw.len)
            return error.EngramTableTruncated;
        const entry = try resolveQuartet(a, obj, base, &meta_raw, size, data_off);
        _ = try codec.RowDecoder.init(entry.meta);
        try all_regions.appendSlice(a, &.{
            .{ .rows = codec.meta_bytes, .start = entry.meta_off - data_off, .end = entry.meta_off - data_off + codec.meta_bytes },
            .{ .rows = 0, .start = entry.blocks_off - data_off, .end = entry.blocks_off - data_off + entry.blocks_len },
            .{ .rows = 0, .start = entry.lens_off - data_off, .end = entry.lens_off - data_off + entry.lens_len },
            .{ .rows = 0, .start = entry.data_off - data_off, .end = entry.data_off - data_off + entry.data_len },
        });
        tables += 1;
    }
    if (tables == 0 or non_meta_keys != tables * 4 or pad_keys > tables) return error.EngramTableHeader;

    std.mem.sort(Region, all_regions.items, {}, struct {
        fn lt(_: void, x: Region, y: Region) bool {
            return x.start < y.start;
        }
    }.lt);
    for (1..all_regions.items.len) |i| {
        if (all_regions.items[i - 1].end > all_regions.items[i].start) return error.EngramTableHeader;
    }
    return tables;
}

const testing = std.testing;
extern "c" fn mkfifo(path: [*:0]const u8, mode: std.c.mode_t) c_int;

fn writeSyntheticFile(dir: std.Io.Dir, sub_path: []const u8, truncate_by: usize) !void {
    const m: codec.Meta = .{
        .rows = 4,
        .head_dim = 64,
        .sdim = 2,
        .w_row = 64,
        .min_row_bytes = 2,
        .len_elem_bytes = 1,
        .mode0 = .const_byte,
        .mode1 = .const_byte,
        .scale_uniform_flag = false,
        .raw_bytes = 4 * 66,
        .payload_bytes = 8,
        .code_lens_0 = blk: {
            var a: [256]u8 = @splat(0);
            a[0] = 0x38;
            break :blk a;
        },
        .code_lens_1 = blk: {
            var a: [256]u8 = @splat(0);
            a[0] = 127;
            break :blk a;
        },
    };
    var meta_raw: [codec.meta_bytes]u8 = undefined;
    m.encode(&meta_raw);

    const hdr =
        "{\"__metadata\":{\"format\":\"nope\"}}"[0..0] ++
        "{\"__metadata__\":{\"format\":\"sushi-engram-v1\",\"codec\":\"huff12-row-v1\"}," ++
        "\"layers.1.engram.embed.weight.meta\":{\"dtype\":\"U8\",\"shape\":[560],\"data_offsets\":[0,560]}," ++
        "\"layers.1.engram.embed.weight.blocks\":{\"dtype\":\"U64\",\"shape\":[2],\"data_offsets\":[560,576]}," ++
        "\"layers.1.engram.embed.weight.lens\":{\"dtype\":\"U8\",\"shape\":[4],\"data_offsets\":[576,580]}," ++
        "\"layers.1.engram.embed.weight.data\":{\"dtype\":\"U8\",\"shape\":[8],\"data_offsets\":[580,588]}}";

    var buf: [8 + hdr.len + 588]u8 = @splat(0);
    std.mem.writeInt(u64, buf[0..8], hdr.len, .little);
    @memcpy(buf[8..][0..hdr.len], hdr);
    const data = buf[8 + hdr.len ..];
    @memcpy(data[0..560], &meta_raw);
    std.mem.writeInt(u64, data[560..568], 0, .little);
    std.mem.writeInt(u64, data[568..576], 8, .little);
    try dir.writeFile(testing.io, .{ .sub_path = sub_path, .data = buf[0 .. buf.len - truncate_by] });
}

test "engram header: validateFile accepts valid quartet, locates table by name, and rejects truncation, extra keys, and FIFOs" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    try writeSyntheticFile(tmp.dir, file_name, 0);
    try testing.expectEqual(@as(usize, 1), try validateFile(testing.io, testing.allocator, tmp.dir, file_name));

    const fd = try posix.openat(tmp.dir.handle, file_name, .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, 0);
    defer _ = std.c.close(fd);
    const st = try (std.Io.File{ .handle = fd, .flags = .{ .nonblocking = false } }).stat(testing.io);
    const entry = try locateTableFd(testing.allocator, fd, st.size, "layers.1.engram.embed.weight");
    try testing.expectEqual(@as(u64, 4), entry.meta.rows);
    try testing.expectEqual(@as(u32, 64), entry.meta.head_dim);
    try testing.expectError(error.EngramTableMissing, locateTableFd(testing.allocator, fd, st.size, "layers.3.engram.embed.weight"));

    try writeSyntheticFile(tmp.dir, "trunc.bin", 1);
    try testing.expectError(error.EngramTableTruncated, validateFile(testing.io, testing.allocator, tmp.dir, "trunc.bin"));

    const root = try tmp.dir.realPathFileAlloc(testing.io, ".", testing.allocator);
    defer testing.allocator.free(root);
    const fifo_z = try std.fmt.allocPrintSentinel(testing.allocator, "{s}/pipe.bin", .{root}, 0);
    defer testing.allocator.free(fifo_z);
    try testing.expectEqual(@as(c_int, 0), mkfifo(fifo_z.ptr, 0o600));
    try testing.expectError(error.EngramTableHeader, validateFile(testing.io, testing.allocator, tmp.dir, "pipe.bin"));
}
