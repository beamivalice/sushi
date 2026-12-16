//! Pure header parser and file validator for merged `ngram_table.bin` files
//! (safetensors container: either raw BF16 `bits=16` or affine 2/3/4/5/6/8-bit
//! `weight`/`scales`/`biases`). Links no MLX.
const std = @import("std");
const posix = std.posix;

/// Maximum header length for `ngram_table.bin`: real headers describe only `__metadata__`
/// plus 1 (`weight`) or 3 (`weight`/`scales`/`biases`) tensors (~300 bytes). Capping at
/// 64 KiB bounds memory on `pack_state` discovery scans while leaving >150x headroom.
pub const MAX_HEADER_BYTES: u64 = 64 << 10;

pub const Parsed = struct {
    rows: u64,
    dim: u32,
    bits: u32,
    group_size: u32,
    w_off: u64,
    s_off: u64,
    b_off: u64,
    wcols: u32,
    scols: u32,
    has_format_stamp: bool,
};

/// Quantized widths packed by the converter and unpacked by `NgramTable`.
pub fn bitsSupported(bits: u32) bool {
    return switch (bits) {
        2, 3, 4, 5, 6, 8 => true,
        else => false,
    };
}

const HeaderRegion = struct {
    rows: u64,
    cols: u64,
    start: u64, // relative to the data section, as the header spells it
    end: u64,

    fn overlaps(a: HeaderRegion, b: HeaderRegion) bool {
        return a.start < b.end and b.start < a.end;
    }
};

/// One header entry, every access checked and the region proven to hold exactly
/// `rows x cols x elem` bytes inside the file.
fn headerRegion(
    obj: std.json.ObjectMap,
    key: []const u8,
    dtype: []const u8,
    elem: u64,
    file_size: u64,
    data_off: u64,
) !HeaderRegion {
    const v = obj.get(key) orelse return error.NgramTableHeader;
    if (v != .object) return error.NgramTableHeader;
    const o = v.object;
    const dt = o.get("dtype") orelse return error.NgramTableHeader;
    if (dt != .string or !std.mem.eql(u8, dt.string, dtype)) return error.NgramTableHeader;
    const shape = o.get("shape") orelse return error.NgramTableHeader;
    if (shape != .array or shape.array.items.len != 2) return error.NgramTableHeader;
    if (shape.array.items[0] != .integer or shape.array.items[1] != .integer) return error.NgramTableHeader;
    const dofs = o.get("data_offsets") orelse return error.NgramTableHeader;
    if (dofs != .array or dofs.array.items.len != 2) return error.NgramTableHeader;
    if (dofs.array.items[0] != .integer or dofs.array.items[1] != .integer) return error.NgramTableHeader;

    const rows_i = shape.array.items[0].integer;
    const cols_i = shape.array.items[1].integer;
    const start_i = dofs.array.items[0].integer;
    const end_i = dofs.array.items[1].integer;
    if (rows_i <= 0 or cols_i <= 0 or start_i < 0 or end_i < start_i) return error.NgramTableRegion;
    const r: HeaderRegion = .{
        .rows = @intCast(rows_i),
        .cols = @intCast(cols_i),
        .start = @intCast(start_i),
        .end = @intCast(end_i),
    };
    if (r.cols > std.math.maxInt(u32) or r.rows > std.math.maxInt(u32)) return error.NgramTableRegion;
    const need = std.math.mul(u64, r.rows, r.cols * elem) catch return error.NgramTableRegion;
    if (r.end - r.start != need) return error.NgramTableRegion;
    const abs_end = std.math.add(u64, data_off, r.end) catch return error.NgramTableTruncated;
    if (abs_end > file_size) return error.NgramTableTruncated;
    return r;
}

/// Parses and validates a merged `ngram_table.bin` JSON header against `file_size`.
pub fn parse(allocator: std.mem.Allocator, file_size: u64, header: []const u8, data_off: u64) !Parsed {
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const parsed = std.json.parseFromSliceLeaky(std.json.Value, a, header, .{}) catch return error.NgramTableHeader;
    if (parsed != .object) return error.NgramTableHeader;
    const obj = parsed.object;
    const meta_v = obj.get("__metadata__") orelse return error.NgramTableHeader;
    if (meta_v != .object) return error.NgramTableHeader;
    const meta = meta_v.object;
    const has_format_stamp = if (meta.get("format")) |f| blk: {
        if (f != .string or !std.mem.eql(u8, f.string, "mlx-serve-ngram")) return error.NgramTableHeader;
        break :blk true;
    } else false;
    const bits_v = meta.get("bits") orelse return error.NgramTableHeader;
    const gs_v = meta.get("group_size") orelse return error.NgramTableHeader;
    if (bits_v != .string or gs_v != .string) return error.NgramTableHeader;
    const bits: u32 = std.fmt.parseInt(u32, bits_v.string, 10) catch return error.NgramTableHeader;
    const gs: u32 = std.fmt.parseInt(u32, gs_v.string, 10) catch return error.NgramTableHeader;
    if (bits == 16) {
        // A bf16 table is one raw region: the row IS the embedding, no groups.
        const raw = try headerRegion(obj, "weight", "BF16", 2, file_size, data_off);
        return .{
            .rows = raw.rows,
            .dim = @intCast(raw.cols),
            .bits = 16,
            .group_size = 0,
            .w_off = data_off + raw.start,
            .s_off = 0,
            .b_off = 0,
            .wcols = 0,
            .scols = 0,
            .has_format_stamp = has_format_stamp,
        };
    }
    if (!bitsSupported(bits)) return error.NgramTableBits;
    if (gs == 0 or gs > 1024) return error.NgramTableBits;

    const w = try headerRegion(obj, "weight", "U32", 4, file_size, data_off);
    const sc = try headerRegion(obj, "scales", "BF16", 2, file_size, data_off);
    const bi = try headerRegion(obj, "biases", "BF16", 2, file_size, data_off);
    // The three regions describe the same rows and may not overlap.
    if (sc.rows != w.rows or bi.rows != w.rows or sc.cols != bi.cols) return error.NgramTableRegion;
    if (w.overlaps(sc) or w.overlaps(bi) or sc.overlaps(bi)) return error.NgramTableRegion;

    const dim: u64 = sc.cols * gs;
    if (dim > std.math.maxInt(u32)) return error.NgramTableRegion;
    if (dim * bits != w.cols * 32) return error.NgramTableHeader;

    return .{
        .rows = w.rows,
        .dim = @intCast(dim),
        .bits = bits,
        .group_size = gs,
        .w_off = data_off + w.start,
        .s_off = data_off + sc.start,
        .b_off = data_off + bi.start,
        .wcols = @intCast(w.cols),
        .scols = @intCast(sc.cols),
        .has_format_stamp = has_format_stamp,
    };
}

/// `openat(2)` flags for `validateFile`: follows symlinks (users may symlink a BF16 table
/// from another pack), uses `O_NONBLOCK` so a FIFO or blocking device node never hangs
/// discovery/load-gate paths, and `O_NOCTTY | O_CLOEXEC` for safety.
const table_open_flags: posix.O = .{
    .ACCMODE = .RDONLY,
    .NONBLOCK = true,
    .NOCTTY = true,
    .CLOEXEC = true,
};

/// Validates a `ngram_table.bin` file (following symlinks without blocking on FIFOs/devices)
/// by reading only its safetensors header and verifying every declared tensor region lies
/// within the file's size.
pub fn validateFile(io: std.Io, allocator: std.mem.Allocator, dir: std.Io.Dir, sub_path: []const u8) !Parsed {
    const fd = try posix.openat(dir.handle, sub_path, table_open_flags, 0);
    var file: std.Io.File = .{ .handle = fd, .flags = .{ .nonblocking = true } };
    defer file.close(io);
    const st = try file.stat(io);
    if (st.kind != .file or st.size < 8) return error.NgramTableTruncated;
    const cur_fl = std.c.fcntl(fd, std.c.F.GETFL, @as(c_int, 0));
    if (cur_fl >= 0) {
        const nonblock: c_int = @bitCast(posix.O{ .NONBLOCK = true });
        _ = std.c.fcntl(fd, std.c.F.SETFL, cur_fl & ~nonblock);
        file.flags.nonblocking = false;
    }
    const size: u64 = st.size;
    var hlen_buf: [8]u8 = undefined;
    if (try file.readPositionalAll(io, &hlen_buf, 0) != hlen_buf.len) return error.NgramTableTruncated;
    const hlen_u64 = std.mem.readInt(u64, &hlen_buf, .little);
    if (hlen_u64 == 0 or hlen_u64 > size - 8 or hlen_u64 > MAX_HEADER_BYTES) return error.NgramTableTruncated;
    const hlen: usize = @intCast(hlen_u64);
    const header = try allocator.alloc(u8, hlen);
    defer allocator.free(header);
    if (try file.readPositionalAll(io, header, 8) != hlen) return error.NgramTableTruncated;
    return parse(allocator, size, header, 8 + hlen_u64);
}

const testing = std.testing;

extern "c" fn mkfifo(path: [*:0]const u8, mode: std.c.mode_t) c_int;

fn quantHeaderJson(buf: []u8, bits: u32, gs: u32, rows: u64, dim: u64, stamp: ?[]const u8) !struct { json: []const u8, payload: u64 } {
    const wcols = (dim * bits) / 32;
    const scols = dim / gs;
    const w_bytes = rows * wcols * 4;
    const s_bytes = rows * scols * 2;
    const b_bytes = rows * scols * 2;
    const payload = w_bytes + s_bytes + b_bytes;
    const json = if (stamp) |s|
        try std.fmt.bufPrint(
            buf,
            "{{\"__metadata__\":{{\"format\":\"{s}\",\"bits\":\"{d}\",\"group_size\":\"{d}\"}},\"weight\":{{\"dtype\":\"U32\",\"shape\":[{d},{d}],\"data_offsets\":[0,{d}]}},\"scales\":{{\"dtype\":\"BF16\",\"shape\":[{d},{d}],\"data_offsets\":[{d},{d}]}},\"biases\":{{\"dtype\":\"BF16\",\"shape\":[{d},{d}],\"data_offsets\":[{d},{d}]}}}}",
            .{ s, bits, gs, rows, wcols, w_bytes, rows, scols, w_bytes, w_bytes + s_bytes, rows, scols, w_bytes + s_bytes, payload },
        )
    else
        try std.fmt.bufPrint(
            buf,
            "{{\"__metadata__\":{{\"bits\":\"{d}\",\"group_size\":\"{d}\"}},\"weight\":{{\"dtype\":\"U32\",\"shape\":[{d},{d}],\"data_offsets\":[0,{d}]}},\"scales\":{{\"dtype\":\"BF16\",\"shape\":[{d},{d}],\"data_offsets\":[{d},{d}]}},\"biases\":{{\"dtype\":\"BF16\",\"shape\":[{d},{d}],\"data_offsets\":[{d},{d}]}}}}",
            .{ bits, gs, rows, wcols, w_bytes, rows, scols, w_bytes, w_bytes + s_bytes, rows, scols, w_bytes + s_bytes, payload },
        );
    return .{ .json = json, .payload = payload };
}

test "ngram header: parse supports all quantized widths, BF16, trailing bytes, and format stamp semantics" {
    var buf: [512]u8 = undefined;
    for ([_]u32{ 2, 3, 4, 5, 6, 8 }) |bits| {
        const h = try quantHeaderJson(&buf, bits, 32, 4, 32, "mlx-serve-ngram");
        const data_off: u64 = 8 + h.json.len;
        const p = try parse(testing.allocator, data_off + h.payload, h.json, data_off);
        try testing.expectEqual(@as(u64, 4), p.rows);
        try testing.expectEqual(@as(u32, 32), p.dim);
        try testing.expectEqual(bits, p.bits);
        try testing.expectEqual(@as(u32, 32), p.group_size);
        try testing.expect(p.has_format_stamp);
        // Trailing padding bytes are accepted; 1-byte truncation is refused.
        _ = try parse(testing.allocator, data_off + h.payload + 64, h.json, data_off);
        try testing.expectError(error.NgramTableTruncated, parse(testing.allocator, data_off + h.payload - 1, h.json, data_off));
    }

    // Legacy missing format stamp is accepted with has_format_stamp=false; wrong stamp is refused.
    const legacy = try quantHeaderJson(&buf, 4, 32, 2, 32, null);
    const p_legacy = try parse(testing.allocator, 8 + legacy.json.len + legacy.payload, legacy.json, 8 + legacy.json.len);
    try testing.expect(!p_legacy.has_format_stamp);

    const wrong = try quantHeaderJson(&buf, 4, 32, 2, 32, "other-format");
    try testing.expectError(error.NgramTableHeader, parse(testing.allocator, 8 + wrong.json.len + wrong.payload, wrong.json, 8 + wrong.json.len));

    // BF16: non-zero group_size normalizes to 0; missing group_size is refused.
    const bf16_nz = "{\"__metadata__\":{\"format\":\"mlx-serve-ngram\",\"bits\":\"16\",\"group_size\":\"32\"},\"weight\":{\"dtype\":\"BF16\",\"shape\":[2,8],\"data_offsets\":[0,32]}}";
    const p_bf16 = try parse(testing.allocator, 8 + bf16_nz.len + 32, bf16_nz, 8 + bf16_nz.len);
    try testing.expectEqual(@as(u32, 16), p_bf16.bits);
    try testing.expectEqual(@as(u32, 0), p_bf16.group_size);
    const bf16_no_gs = "{\"__metadata__\":{\"format\":\"mlx-serve-ngram\",\"bits\":\"16\"},\"weight\":{\"dtype\":\"BF16\",\"shape\":[2,8],\"data_offsets\":[0,32]}}";
    try testing.expectError(error.NgramTableHeader, parse(testing.allocator, 8 + bf16_no_gs.len + 32, bf16_no_gs, 8 + bf16_no_gs.len));
}

test "ngram header: parse refuses overlapping regions, unsupported bits, and mismatched dim*bits" {
    // Overlapping weight and scales regions.
    const overlap = "{\"__metadata__\":{\"format\":\"mlx-serve-ngram\",\"bits\":\"4\",\"group_size\":\"32\"},\"weight\":{\"dtype\":\"U32\",\"shape\":[2,4],\"data_offsets\":[0,32]},\"scales\":{\"dtype\":\"BF16\",\"shape\":[2,1],\"data_offsets\":[16,20]},\"biases\":{\"dtype\":\"BF16\",\"shape\":[2,1],\"data_offsets\":[32,36]}}";
    try testing.expectError(error.NgramTableRegion, parse(testing.allocator, 1024, overlap, 8 + overlap.len));

    // Unsupported bit width (7).
    const bad_bits = "{\"__metadata__\":{\"format\":\"mlx-serve-ngram\",\"bits\":\"7\",\"group_size\":\"32\"},\"weight\":{\"dtype\":\"U32\",\"shape\":[2,7],\"data_offsets\":[0,56]},\"scales\":{\"dtype\":\"BF16\",\"shape\":[2,1],\"data_offsets\":[56,60]},\"biases\":{\"dtype\":\"BF16\",\"shape\":[2,1],\"data_offsets\":[60,64]}}";
    try testing.expectError(error.NgramTableBits, parse(testing.allocator, 1024, bad_bits, 8 + bad_bits.len));

    // Mismatched dim * bits != w.cols * 32 (dim=32, bits=4 needs wcols=4, not 8).
    const bad_wcols = "{\"__metadata__\":{\"format\":\"mlx-serve-ngram\",\"bits\":\"4\",\"group_size\":\"32\"},\"weight\":{\"dtype\":\"U32\",\"shape\":[2,8],\"data_offsets\":[0,64]},\"scales\":{\"dtype\":\"BF16\",\"shape\":[2,1],\"data_offsets\":[64,68]},\"biases\":{\"dtype\":\"BF16\",\"shape\":[2,1],\"data_offsets\":[68,72]}}";
    try testing.expectError(error.NgramTableHeader, parse(testing.allocator, 1024, bad_wcols, 8 + bad_wcols.len));
}

test "ngram header: validateFile rejects FIFO without blocking, directory, short files, zero hlen, and oversized hlen" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    // FIFO (named pipe) must fail immediately without blocking.
    const root = try tmp.dir.realPathFileAlloc(testing.io, ".", testing.allocator);
    defer testing.allocator.free(root);
    const fifo_z = try std.fmt.allocPrintSentinel(testing.allocator, "{s}/pipe.bin", .{root}, 0);
    defer testing.allocator.free(fifo_z);
    try testing.expectEqual(@as(c_int, 0), mkfifo(fifo_z.ptr, 0o600));
    try testing.expectError(error.NgramTableTruncated, validateFile(testing.io, testing.allocator, tmp.dir, "pipe.bin"));

    // Directory must be rejected.
    try tmp.dir.createDirPath(testing.io, "adir");
    try testing.expectError(error.NgramTableTruncated, validateFile(testing.io, testing.allocator, tmp.dir, "adir"));

    // Size < 8.
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "short.bin", .data = "1234" });
    try testing.expectError(error.NgramTableTruncated, validateFile(testing.io, testing.allocator, tmp.dir, "short.bin"));

    // hlen == 0.
    var zero_hlen: [16]u8 = @splat(0);
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "zero.bin", .data = &zero_hlen });
    try testing.expectError(error.NgramTableTruncated, validateFile(testing.io, testing.allocator, tmp.dir, "zero.bin"));

    // hlen > MAX_HEADER_BYTES even when file is large enough to hold hlen bytes.
    const big = try testing.allocator.alloc(u8, MAX_HEADER_BYTES + 16);
    defer testing.allocator.free(big);
    @memset(big, ' ');
    std.mem.writeInt(u64, big[0..8], MAX_HEADER_BYTES + 1, .little);
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "oversized.bin", .data = big });
    try testing.expectError(error.NgramTableTruncated, validateFile(testing.io, testing.allocator, tmp.dir, "oversized.bin"));
}
