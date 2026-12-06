//! Pure-Zig host safetensors reader with zero MLX and zero Metal imports.
//!
//! Parses safetensors headers with canonical bounds checks and reads individual
//! tensors into caller-owned host buffers (`[]u8` or typed `[]T`) for CPU-side
//! fixtures, oracle prompts, and host-tier tests.

const std = @import("std");
const builtin = @import("builtin");
const io_util = @import("io_util.zig");

const Allocator = std.mem.Allocator;

pub const MAX_HEADER_BYTES: u64 = 128 << 20;

/// Canonical safetensors wire dtype.
pub const DType = enum {
    bool_,
    u8,
    i8,
    f8_e4m3,
    f8_e5m2,
    f8_e8m0,
    u16,
    i16,
    f16,
    bf16,
    u32,
    i32,
    f32,
    u64,
    i64,
    f64,
    c64,

    pub fn fromName(name: []const u8) ?DType {
        const table = [_]struct { []const u8, DType }{
            .{ "BOOL", .bool_ },
            .{ "U8", .u8 },
            .{ "UINT8", .u8 },
            .{ "I8", .i8 },
            .{ "F8_E4M3", .f8_e4m3 },
            .{ "F8_E4M3FN", .f8_e4m3 },
            .{ "F8_E5M2", .f8_e5m2 },
            .{ "F8_E8M0", .f8_e8m0 },
            .{ "U16", .u16 },
            .{ "I16", .i16 },
            .{ "F16", .f16 },
            .{ "BF16", .bf16 },
            .{ "U32", .u32 },
            .{ "UINT32", .u32 },
            .{ "I32", .i32 },
            .{ "F32", .f32 },
            .{ "U64", .u64 },
            .{ "I64", .i64 },
            .{ "F64", .f64 },
            .{ "C64", .c64 },
        };
        for (table) |row| if (std.mem.eql(u8, row[0], name)) return row[1];
        return null;
    }

    pub fn itemSize(self: DType) usize {
        return switch (self) {
            .bool_, .u8, .i8, .f8_e4m3, .f8_e5m2, .f8_e8m0 => 1,
            .u16, .i16, .f16, .bf16 => 2,
            .u32, .i32, .f32 => 4,
            .u64, .i64, .f64, .c64 => 8,
        };
    }

    pub fn forType(comptime T: type) DType {
        return switch (T) {
            bool => .bool_,
            u8 => .u8,
            i8 => .i8,
            u16 => .u16,
            i16 => .i16,
            f16 => .f16,
            u32 => .u32,
            i32 => .i32,
            f32 => .f32,
            u64 => .u64,
            i64 => .i64,
            f64 => .f64,
            else => @compileError("safetensors_host: unsupported element type " ++ @typeName(T)),
        };
    }
};

pub const MetaPair = struct {
    key: []const u8,
    value: []const u8,
};

/// One tensor entry parsed from a safetensors JSON header.
pub const TensorInfo = struct {
    key: []const u8,
    dtype: DType,
    dtype_str: []const u8,
    shape: []usize,
    /// `[lo, hi]` byte offsets relative to the start of the tensor data section.
    data_offsets: [2]u64,

    pub fn nbytes(self: TensorInfo) usize {
        return @intCast(self.data_offsets[1] - self.data_offsets[0]);
    }

    pub fn numel(self: TensorInfo) usize {
        return self.nbytes() / self.dtype.itemSize();
    }
};

/// A parsed safetensors header allocated in the caller's arena.
pub const ParsedHeader = struct {
    data_start: u64,
    file_size: u64 = 0,
    entries: []TensorInfo,
    meta: []MetaPair,

    pub fn metaValue(self: *const ParsedHeader, key: []const u8) ?[]const u8 {
        for (self.meta) |m| if (std.mem.eql(u8, m.key, key)) return m.value;
        return null;
    }

    pub fn find(self: *const ParsedHeader, key: []const u8) ?*const TensorInfo {
        for (self.entries) |*e| if (std.mem.eql(u8, e.key, key)) return e;
        return null;
    }
};

/// Caller-owned raw tensor bytes and metadata returned by `readTensorBytes`.
pub const TensorBytes = struct {
    bytes: []u8,
    shape: []usize,
    dtype: DType,
    dtype_str: []u8,

    pub fn deinit(self: TensorBytes, allocator: Allocator) void {
        allocator.free(self.bytes);
        allocator.free(self.shape);
        allocator.free(self.dtype_str);
    }
};

/// Caller-owned typed tensor elements and shape returned by `readSliceWithShape`.
pub fn TypedSlice(comptime T: type) type {
    return struct {
        data: []T,
        shape: []usize,

        pub fn deinit(self: @This(), allocator: Allocator) void {
            allocator.free(self.data);
            allocator.free(self.shape);
        }
    };
}

/// Validates a safetensors header length prefix against `MAX_HEADER_BYTES`, `off_t`, and `file_size`.
/// Returns `data_start = 8 + hlen`.
pub fn validateHeaderLen(hlen: u64, file_size: u64) !u64 {
    if (hlen == 0) return error.InvalidSafetensorsHeader;
    if (hlen > MAX_HEADER_BYTES) return error.SafetensorsHeaderTooLarge;
    const data_start_off = io_util.checkedOffT(8, hlen) orelse return error.InvalidSafetensorsHeader;
    const data_start: u64 = @intCast(data_start_off);
    if (data_start > file_size) return error.SafetensorsUnexpectedEof;
    return data_start;
}

/// Parses and validates a safetensors JSON header into `aa`.
/// Validates every tensor's dtype, shape product, `hi - lo == nbytes`,
/// `io_util.checkedOffT(data_start, hi)`, and (when `file_size` is provided)
/// `data_start + hi <= file_size`.
pub fn parseHeaderJson(aa: Allocator, json_bytes: []const u8, data_start: u64, file_size: ?u64) !ParsedHeader {
    if (file_size) |fs| if (data_start > fs) return error.SafetensorsUnexpectedEof;
    const root = std.json.parseFromSliceLeaky(std.json.Value, aa, json_bytes, .{ .allocate = .alloc_always }) catch |err|
        return if (err == error.OutOfMemory) error.OutOfMemory else error.InvalidSafetensorsHeader;
    if (root != .object) return error.InvalidSafetensorsHeader;

    var entries: std.ArrayList(TensorInfo) = .empty;
    var meta: std.ArrayList(MetaPair) = .empty;
    var it = root.object.iterator();
    while (it.next()) |kv| {
        if (std.mem.eql(u8, kv.key_ptr.*, "__metadata__")) {
            if (kv.value_ptr.* == .null) continue;
            if (kv.value_ptr.* != .object) return error.InvalidSafetensorsHeader;
            var mit = kv.value_ptr.object.iterator();
            while (mit.next()) |m| {
                if (m.value_ptr.* != .string) return error.InvalidSafetensorsHeader;
                try meta.append(aa, .{ .key = m.key_ptr.*, .value = m.value_ptr.string });
            }
            continue;
        }
        const obj = kv.value_ptr.*;
        if (obj != .object) return error.InvalidSafetensorsHeader;
        const dt = obj.object.get("dtype") orelse return error.InvalidSafetensorsHeader;
        const sh = obj.object.get("shape") orelse return error.InvalidSafetensorsHeader;
        const offs = obj.object.get("data_offsets") orelse return error.InvalidSafetensorsHeader;
        if (dt != .string or sh != .array or offs != .array or offs.array.items.len != 2)
            return error.InvalidSafetensorsHeader;
        const dtype = DType.fromName(dt.string) orelse return error.InvalidSafetensorsHeader;
        const shape = try aa.alloc(usize, sh.array.items.len);
        var nbytes: u64 = dtype.itemSize();
        for (sh.array.items, shape) |d, *slot| {
            if (d != .integer) return error.InvalidSafetensorsHeader;
            const dim = std.math.cast(usize, d.integer) orelse return error.InvalidSafetensorsHeader;
            slot.* = dim;
            nbytes = std.math.mul(u64, nbytes, @intCast(dim)) catch return error.InvalidSafetensorsHeader;
        }
        const lo_v = offs.array.items[0];
        const hi_v = offs.array.items[1];
        if (lo_v != .integer or hi_v != .integer) return error.InvalidSafetensorsHeader;
        const lo = std.math.cast(u64, lo_v.integer) orelse return error.InvalidSafetensorsHeader;
        const hi = std.math.cast(u64, hi_v.integer) orelse return error.InvalidSafetensorsHeader;
        if (hi < lo) return error.InvalidSafetensorsHeader;
        if (hi - lo != nbytes) return error.SafetensorsPayloadMismatch;
        const abs_end_off = io_util.checkedOffT(data_start, hi) orelse return error.InvalidSafetensorsHeader;
        const abs_end: u64 = @intCast(abs_end_off);
        if (file_size) |fs| if (abs_end > fs) return error.SafetensorsTensorOutOfBounds;
        _ = std.math.cast(usize, nbytes) orelse return error.InvalidSafetensorsHeader;
        try entries.append(aa, .{
            .key = kv.key_ptr.*,
            .dtype = dtype,
            .dtype_str = dt.string,
            .shape = shape,
            .data_offsets = .{ lo, hi },
        });
    }
    return .{
        .data_start = data_start,
        .file_size = file_size orelse 0,
        .entries = entries.items,
        .meta = meta.items,
    };
}

/// Reads, parses, and bounds-checks a safetensors header from an already-open `std.Io.File`.
pub fn readHeaderFile(io: std.Io, aa: Allocator, f: std.Io.File) !ParsedHeader {
    const st = try f.stat(io);
    if (st.size < 8) return error.SafetensorsUnexpectedEof;
    var word: [8]u8 = undefined;
    if (try f.readPositionalAll(io, &word, 0) != word.len) return error.SafetensorsUnexpectedEof;
    const hlen = std.mem.readInt(u64, &word, .little);
    const data_start = try validateHeaderLen(hlen, st.size);
    const hlen_usize = std.math.cast(usize, hlen) orelse return error.SafetensorsHeaderTooLarge;
    const json_bytes = try aa.alloc(u8, hlen_usize);
    if (try f.readPositionalAll(io, json_bytes, 8) != hlen_usize) return error.SafetensorsUnexpectedEof;
    return parseHeaderJson(aa, json_bytes, data_start, st.size);
}

/// Reads raw tensor bytes, shape, and wire dtype string for `key` from `path`.
/// Caller owns the returned buffers (`result.deinit(allocator)`).
pub fn readTensorBytes(allocator: Allocator, io: std.Io, path: []const u8, key: []const u8) !TensorBytes {
    const f = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer f.close(io);

    var parse_arena = std.heap.ArenaAllocator.init(allocator);
    defer parse_arena.deinit();
    const parsed = try readHeaderFile(io, parse_arena.allocator(), f);
    const entry = parsed.find(key) orelse return error.TensorNotFound;

    const nb = entry.nbytes();
    const bytes = try allocator.alloc(u8, nb);
    errdefer allocator.free(bytes);
    if (nb > 0) {
        const data_off = parsed.data_start + entry.data_offsets[0];
        if (try f.readPositionalAll(io, bytes, data_off) != nb) return error.SafetensorsUnexpectedEof;
    }

    const shape = try allocator.dupe(usize, entry.shape);
    errdefer allocator.free(shape);
    const dtype_str = try allocator.dupe(u8, entry.dtype_str);

    return .{
        .bytes = bytes,
        .shape = shape,
        .dtype = entry.dtype,
        .dtype_str = dtype_str,
    };
}

fn readTypedFromFile(
    comptime T: type,
    allocator: Allocator,
    io: std.Io,
    f: std.Io.File,
    data_start: u64,
    entry: *const TensorInfo,
) ![]T {
    const expected = comptime DType.forType(T);
    if (entry.dtype != expected) return error.DtypeMismatch;

    const elem_size = @sizeOf(T);
    const nb = entry.nbytes();
    if (nb % elem_size != 0) return error.SafetensorsPayloadMismatch;
    const count = nb / elem_size;

    const data = try allocator.alloc(T, count);
    errdefer allocator.free(data);

    if (count > 0) {
        const data_off = data_start + entry.data_offsets[0];
        if (comptime T == bool) {
            const raw = try allocator.alloc(u8, count);
            defer allocator.free(raw);
            if (try f.readPositionalAll(io, raw, data_off) != raw.len) return error.SafetensorsUnexpectedEof;
            for (raw, data) |b, *dst| dst.* = b != 0;
        } else {
            const raw_dst = std.mem.sliceAsBytes(data);
            if (try f.readPositionalAll(io, raw_dst, data_off) != raw_dst.len) return error.SafetensorsUnexpectedEof;
            if (comptime builtin.cpu.arch.endian() == .big and elem_size > 1) {
                const Int = std.meta.Int(.unsigned, @bitSizeOf(T));
                for (data) |*elem| {
                    const bits: Int = @bitCast(elem.*);
                    elem.* = @bitCast(@byteSwap(bits));
                }
            }
        }
    }
    return data;
}

/// Reads tensor `key` from `path` as a caller-owned `[]T`, validating exact wire dtype match
/// and decoding little-endian bytes into properly aligned elements.
pub fn readSlice(comptime T: type, allocator: Allocator, io: std.Io, path: []const u8, key: []const u8) ![]T {
    const f = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer f.close(io);

    var parse_arena = std.heap.ArenaAllocator.init(allocator);
    defer parse_arena.deinit();
    const parsed = try readHeaderFile(io, parse_arena.allocator(), f);
    const entry = parsed.find(key) orelse return error.TensorNotFound;
    return readTypedFromFile(T, allocator, io, f, parsed.data_start, entry);
}

/// Reads tensor `key` from `path` as a caller-owned `TypedSlice(T)` (`data` + `shape`).
pub fn readSliceWithShape(comptime T: type, allocator: Allocator, io: std.Io, path: []const u8, key: []const u8) !TypedSlice(T) {
    const f = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer f.close(io);

    var parse_arena = std.heap.ArenaAllocator.init(allocator);
    defer parse_arena.deinit();
    const parsed = try readHeaderFile(io, parse_arena.allocator(), f);
    const entry = parsed.find(key) orelse return error.TensorNotFound;

    const data = try readTypedFromFile(T, allocator, io, f, parsed.data_start, entry);
    errdefer allocator.free(data);
    const shape = try allocator.dupe(usize, entry.shape);
    return .{ .data = data, .shape = shape };
}

// ── Tests ────────────────────────────────────────────────────────────────────

const testing = std.testing;

fn buildSafetensorsImage(allocator: Allocator, header_json: []const u8, payload: []const u8) ![]u8 {
    const out = try allocator.alloc(u8, 8 + header_json.len + payload.len);
    std.mem.writeInt(u64, out[0..8], header_json.len, .little);
    @memcpy(out[8..][0..header_json.len], header_json);
    @memcpy(out[8 + header_json.len ..], payload);
    return out;
}

fn writeTmpFile(tmp: *testing.TmpDir, name: []const u8, data: []const u8, path_buf: *[std.Io.Dir.max_path_bytes]u8) ![]const u8 {
    try tmp.dir.writeFile(testing.io, .{ .sub_path = name, .data = data });
    var dir_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const dir_path = dir_buf[0..try tmp.dir.realPath(testing.io, &dir_buf)];
    return std.fmt.bufPrint(path_buf, "{s}/{s}", .{ dir_path, name });
}

test "safetensors_host: reads i32, f32, u32, f16, u16, i64, u8, bool and raw bytes with shapes" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    var payload: std.ArrayList(u8) = .empty;
    defer payload.deinit(testing.allocator);

    const i32_vals = [_]i32{ -7, 0, 42, 1_000_003 };
    const i32_lo = payload.items.len;
    for (i32_vals) |v| {
        var b: [4]u8 = undefined;
        std.mem.writeInt(i32, &b, v, .little);
        try payload.appendSlice(testing.allocator, &b);
    }
    const i32_hi = payload.items.len;

    const f32_vals = [_]f32{ -1.5, 0.0, 3.25 };
    const f32_lo = payload.items.len;
    for (f32_vals) |v| {
        var b: [4]u8 = undefined;
        std.mem.writeInt(u32, &b, @bitCast(v), .little);
        try payload.appendSlice(testing.allocator, &b);
    }
    const f32_hi = payload.items.len;

    const u32_vals = [_]u32{ 1, 2, 0xdead_beef };
    const u32_lo = payload.items.len;
    for (u32_vals) |v| {
        var b: [4]u8 = undefined;
        std.mem.writeInt(u32, &b, v, .little);
        try payload.appendSlice(testing.allocator, &b);
    }
    const u32_hi = payload.items.len;

    const f16_vals = [_]f16{ -2.0, 0.5 };
    const f16_lo = payload.items.len;
    for (f16_vals) |v| {
        var b: [2]u8 = undefined;
        std.mem.writeInt(u16, &b, @bitCast(v), .little);
        try payload.appendSlice(testing.allocator, &b);
    }
    const f16_hi = payload.items.len;

    const u16_vals = [_]u16{ 0x1234, 0xabcd };
    const u16_lo = payload.items.len;
    for (u16_vals) |v| {
        var b: [2]u8 = undefined;
        std.mem.writeInt(u16, &b, v, .little);
        try payload.appendSlice(testing.allocator, &b);
    }
    const u16_hi = payload.items.len;

    const i64_vals = [_]i64{ -9_000_000_000, 123_456_789_012 };
    const i64_lo = payload.items.len;
    for (i64_vals) |v| {
        var b: [8]u8 = undefined;
        std.mem.writeInt(i64, &b, v, .little);
        try payload.appendSlice(testing.allocator, &b);
    }
    const i64_hi = payload.items.len;

    const u8_vals = [_]u8{ 0, 127, 255 };
    const u8_lo = payload.items.len;
    try payload.appendSlice(testing.allocator, &u8_vals);
    const u8_hi = payload.items.len;

    const bool_raw = [_]u8{ 0, 1, 1, 0 };
    const bool_lo = payload.items.len;
    try payload.appendSlice(testing.allocator, &bool_raw);
    const bool_hi = payload.items.len;

    const bf16_raw = [_]u8{ 0x80, 0x3f, 0x00, 0xc0 };
    const bf16_lo = payload.items.len;
    try payload.appendSlice(testing.allocator, &bf16_raw);
    const bf16_hi = payload.items.len;

    const header = try std.fmt.allocPrint(
        testing.allocator,
        "{{\"__metadata__\":{{\"src\":\"unit\"}}," ++
            "\"ids\":{{\"dtype\":\"I32\",\"shape\":[2,2],\"data_offsets\":[{d},{d}]}}," ++
            "\"weights\":{{\"dtype\":\"F32\",\"shape\":[3],\"data_offsets\":[{d},{d}]}}," ++
            "\"counts\":{{\"dtype\":\"U32\",\"shape\":[3],\"data_offsets\":[{d},{d}]}}," ++
            "\"half\":{{\"dtype\":\"F16\",\"shape\":[2],\"data_offsets\":[{d},{d}]}}," ++
            "\"words\":{{\"dtype\":\"U16\",\"shape\":[2],\"data_offsets\":[{d},{d}]}}," ++
            "\"big\":{{\"dtype\":\"I64\",\"shape\":[2],\"data_offsets\":[{d},{d}]}}," ++
            "\"bytes\":{{\"dtype\":\"U8\",\"shape\":[3],\"data_offsets\":[{d},{d}]}}," ++
            "\"mask\":{{\"dtype\":\"BOOL\",\"shape\":[4],\"data_offsets\":[{d},{d}]}}," ++
            "\"bf\":{{\"dtype\":\"BF16\",\"shape\":[2],\"data_offsets\":[{d},{d}]}}," ++
            "\"empty\":{{\"dtype\":\"F32\",\"shape\":[0,4],\"data_offsets\":[{d},{d}]}}}}",
        .{
            i32_lo,  i32_hi,
            f32_lo,  f32_hi,
            u32_lo,  u32_hi,
            f16_lo,  f16_hi,
            u16_lo,  u16_hi,
            i64_lo,  i64_hi,
            u8_lo,   u8_hi,
            bool_lo, bool_hi,
            bf16_lo, bf16_hi,
            bf16_hi, bf16_hi,
        },
    );
    defer testing.allocator.free(header);

    const img = try buildSafetensorsImage(testing.allocator, header, payload.items);
    defer testing.allocator.free(img);

    var path_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const path = try writeTmpFile(&tmp, "fixture.safetensors", img, &path_buf);

    const got_i32 = try readSliceWithShape(i32, testing.allocator, testing.io, path, "ids");
    defer got_i32.deinit(testing.allocator);
    try testing.expectEqualSlices(i32, &i32_vals, got_i32.data);
    try testing.expectEqualSlices(usize, &.{ 2, 2 }, got_i32.shape);

    const got_f32 = try readSlice(f32, testing.allocator, testing.io, path, "weights");
    defer testing.allocator.free(got_f32);
    try testing.expectEqualSlices(f32, &f32_vals, got_f32);

    const got_u32 = try readSlice(u32, testing.allocator, testing.io, path, "counts");
    defer testing.allocator.free(got_u32);
    try testing.expectEqualSlices(u32, &u32_vals, got_u32);

    const got_f16 = try readSlice(f16, testing.allocator, testing.io, path, "half");
    defer testing.allocator.free(got_f16);
    try testing.expectEqualSlices(f16, &f16_vals, got_f16);

    const got_u16 = try readSlice(u16, testing.allocator, testing.io, path, "words");
    defer testing.allocator.free(got_u16);
    try testing.expectEqualSlices(u16, &u16_vals, got_u16);

    const got_i64 = try readSlice(i64, testing.allocator, testing.io, path, "big");
    defer testing.allocator.free(got_i64);
    try testing.expectEqualSlices(i64, &i64_vals, got_i64);

    const got_u8 = try readSlice(u8, testing.allocator, testing.io, path, "bytes");
    defer testing.allocator.free(got_u8);
    try testing.expectEqualSlices(u8, &u8_vals, got_u8);

    const got_bool = try readSlice(bool, testing.allocator, testing.io, path, "mask");
    defer testing.allocator.free(got_bool);
    try testing.expectEqualSlices(bool, &.{ false, true, true, false }, got_bool);

    const got_bf16 = try readTensorBytes(testing.allocator, testing.io, path, "bf");
    defer got_bf16.deinit(testing.allocator);
    try testing.expectEqual(DType.bf16, got_bf16.dtype);
    try testing.expectEqualStrings("BF16", got_bf16.dtype_str);
    try testing.expectEqualSlices(usize, &.{2}, got_bf16.shape);
    try testing.expectEqualSlices(u8, &bf16_raw, got_bf16.bytes);

    const got_empty = try readSliceWithShape(f32, testing.allocator, testing.io, path, "empty");
    defer got_empty.deinit(testing.allocator);
    try testing.expectEqual(@as(usize, 0), got_empty.data.len);
    try testing.expectEqualSlices(usize, &.{ 0, 4 }, got_empty.shape);
}

test "safetensors_host: rejects dtype mismatch and missing key" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    const header = "{\"ids\":{\"dtype\":\"I32\",\"shape\":[2],\"data_offsets\":[0,8]}}";
    const payload = [_]u8{ 1, 0, 0, 0, 2, 0, 0, 0 };
    const img = try buildSafetensorsImage(testing.allocator, header, &payload);
    defer testing.allocator.free(img);

    var path_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const path = try writeTmpFile(&tmp, "mismatch.safetensors", img, &path_buf);

    try testing.expectError(error.DtypeMismatch, readSlice(u32, testing.allocator, testing.io, path, "ids"));
    try testing.expectError(error.DtypeMismatch, readSlice(f32, testing.allocator, testing.io, path, "ids"));
    try testing.expectError(error.DtypeMismatch, readSliceWithShape(i64, testing.allocator, testing.io, path, "ids"));
    try testing.expectError(error.TensorNotFound, readSlice(i32, testing.allocator, testing.io, path, "absent"));
    try testing.expectError(error.TensorNotFound, readTensorBytes(testing.allocator, testing.io, path, "absent"));
}

test "safetensors_host: rejects truncated file, OOB offsets, and payload size mismatch" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    var path_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;

    // File shorter than 8-byte header length prefix.
    const short_path = try writeTmpFile(&tmp, "short.safetensors", "1234", &path_buf);
    try testing.expectError(error.SafetensorsUnexpectedEof, readSlice(i32, testing.allocator, testing.io, short_path, "x"));

    // Header claims payload [0, 8] but file has only 4 bytes of data (OOB).
    const oob_header = "{\"x\":{\"dtype\":\"I32\",\"shape\":[2],\"data_offsets\":[0,8]}}";
    const oob_img = try buildSafetensorsImage(testing.allocator, oob_header, &.{ 1, 0, 0, 0 });
    defer testing.allocator.free(oob_img);
    const oob_path = try writeTmpFile(&tmp, "oob.safetensors", oob_img, &path_buf);
    try testing.expectError(error.SafetensorsTensorOutOfBounds, readSlice(i32, testing.allocator, testing.io, oob_path, "x"));
    try testing.expectError(error.SafetensorsTensorOutOfBounds, readTensorBytes(testing.allocator, testing.io, oob_path, "x"));

    // Header offsets span 4 bytes while shape [2] of I32 requires 8 bytes.
    const bad_span_header = "{\"x\":{\"dtype\":\"I32\",\"shape\":[2],\"data_offsets\":[0,4]}}";
    const bad_span_img = try buildSafetensorsImage(testing.allocator, bad_span_header, &.{ 1, 0, 0, 0, 2, 0, 0, 0 });
    defer testing.allocator.free(bad_span_img);
    const bad_span_path = try writeTmpFile(&tmp, "bad_span.safetensors", bad_span_img, &path_buf);
    try testing.expectError(error.SafetensorsPayloadMismatch, readSlice(i32, testing.allocator, testing.io, bad_span_path, "x"));

    // Header length prefix exceeds file size.
    var trunc_header: [16]u8 = undefined;
    std.mem.writeInt(u64, trunc_header[0..8], 100, .little);
    @memcpy(trunc_header[8..16], "{\"a\":12}");
    const trunc_path = try writeTmpFile(&tmp, "trunc_hdr.safetensors", &trunc_header, &path_buf);
    try testing.expectError(error.SafetensorsUnexpectedEof, readTensorBytes(testing.allocator, testing.io, trunc_path, "a"));
}
