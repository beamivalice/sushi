const std = @import("std");
const expectError = @import("test_expect.zig").expectError;

pub const pinpass = aligned(@embedFile("../fixtures/trellis_encode_pinpass.safetensors"));
pub const tensor = aligned(@embedFile("../fixtures/trellis_encode_tensor.safetensors"));
pub const sources = aligned(@embedFile("../fixtures/trellis_encode_sources.safetensors"));
pub const gptq = aligned(@embedFile("../fixtures/gptq_affine8.safetensors"));
pub const dsv41_expert = aligned(@embedFile("../fixtures/dsv41_expert.safetensors"));

fn aligned(comptime raw: []const u8) *align(8) const [raw.len]u8 {
    const holder = struct {
        const value: [raw.len]u8 align(8) = raw[0..raw.len].*;
    };
    return &holder.value;
}

pub const TensorView = struct {
    dtype: []const u8,
    shape: []const usize,
    bytes: []const u8,
};

/// The bytes one element of a safetensors `dtype` occupies; null for a name this parser does not know.
fn dtypeBytes(dtype: []const u8) ?usize {
    const widths = [_]struct { name: []const u8, bytes: usize }{
        .{ .name = "BOOL", .bytes = 1 },
        .{ .name = "U8", .bytes = 1 },
        .{ .name = "UINT8", .bytes = 1 },
        .{ .name = "I8", .bytes = 1 },
        .{ .name = "F8_E5M2", .bytes = 1 },
        .{ .name = "F8_E4M3", .bytes = 1 },
        .{ .name = "F8_E4M3FN", .bytes = 1 },
        .{ .name = "F8_E8M0", .bytes = 1 },
        .{ .name = "U16", .bytes = 2 },
        .{ .name = "I16", .bytes = 2 },
        .{ .name = "F16", .bytes = 2 },
        .{ .name = "BF16", .bytes = 2 },
        .{ .name = "U32", .bytes = 4 },
        .{ .name = "UINT32", .bytes = 4 },
        .{ .name = "I32", .bytes = 4 },
        .{ .name = "F32", .bytes = 4 },
        .{ .name = "U64", .bytes = 8 },
        .{ .name = "I64", .bytes = 8 },
        .{ .name = "F64", .bytes = 8 },
        .{ .name = "C64", .bytes = 8 },
    };
    for (widths) |w| if (std.mem.eql(u8, dtype, w.name)) return w.bytes;
    return null;
}

pub const File = struct {
    tensors: std.StringHashMap(TensorView),
    metadata: std.StringHashMap([]const u8),

    pub fn deinit(self: *File, allocator: std.mem.Allocator) void {
        var it = self.tensors.iterator();
        while (it.next()) |e| {
            allocator.free(e.key_ptr.*);
            allocator.free(e.value_ptr.dtype);
            allocator.free(e.value_ptr.shape);
        }
        self.tensors.deinit();
        var meta = self.metadata.iterator();
        while (meta.next()) |e| {
            allocator.free(e.key_ptr.*);
            allocator.free(e.value_ptr.*);
        }
        self.metadata.deinit();
    }
};

pub fn parse(allocator: std.mem.Allocator, raw: []const u8) !File {
    if (raw.len < 8) return error.TruncatedSafetensors;
    const header_len = std.mem.readInt(u64, raw[0..8], .little);
    if (header_len > raw.len - 8) return error.TruncatedSafetensors;
    const header = raw[8 .. 8 + header_len];
    const data = raw[8 + header_len ..];
    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, header, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return error.BadSafetensorsHeader;
    var file = File{
        .tensors = std.StringHashMap(TensorView).init(allocator),
        .metadata = std.StringHashMap([]const u8).init(allocator),
    };
    errdefer file.deinit(allocator);
    var it = parsed.value.object.iterator();
    while (it.next()) |entry| {
        if (std.mem.eql(u8, entry.key_ptr.*, "__metadata__")) {
            if (entry.value_ptr.* == .null) continue;
            if (entry.value_ptr.* != .object) return error.BadSafetensorsHeader;
            var meta = entry.value_ptr.*.object.iterator();
            while (meta.next()) |m| {
                if (m.value_ptr.* != .string) return error.BadSafetensorsHeader;
                try file.metadata.ensureUnusedCapacity(1);
                const key = try allocator.dupe(u8, m.key_ptr.*);
                errdefer allocator.free(key);
                const val = try allocator.dupe(u8, m.value_ptr.*.string);
                file.metadata.putAssumeCapacity(key, val);
            }
            continue;
        }
        if (entry.value_ptr.* != .object) continue;
        const obj = entry.value_ptr.*.object;
        const dtype = obj.get("dtype") orelse continue;
        const shape_v = obj.get("shape") orelse continue;
        const offsets = obj.get("data_offsets") orelse continue;
        if (dtype != .string or shape_v != .array or offsets != .array or offsets.array.items.len != 2) continue;
        const lo = offsets.array.items[0];
        const hi = offsets.array.items[1];
        if (lo != .integer or hi != .integer) return error.TruncatedSafetensors;
        const start = std.math.cast(usize, lo.integer) orelse return error.TruncatedSafetensors;
        const end = std.math.cast(usize, hi.integer) orelse return error.TruncatedSafetensors;
        if (end > data.len or start > end) return error.TruncatedSafetensors;
        var shape = try allocator.alloc(usize, shape_v.array.items.len);
        errdefer allocator.free(shape);
        for (shape_v.array.items, 0..) |d, i| {
            if (d != .integer) return error.TruncatedSafetensors;
            shape[i] = std.math.cast(usize, d.integer) orelse return error.TruncatedSafetensors;
        }
        // Every known dtype tensor span must match `product(shape) * width` bytes exactly.
        // Alignment is checked at the typed slice boundary (`trySlice`) so unpadded MLX / disk_format files still parse.
        if (dtypeBytes(dtype.string)) |width| {
            var expected: usize = width;
            for (shape) |dim| expected = std.math.mul(usize, expected, dim) catch return error.BadSafetensorsHeader;
            if (end - start != expected) return error.BadSafetensorsHeader;
        }
        try file.tensors.ensureUnusedCapacity(1);
        const key = try allocator.dupe(u8, entry.key_ptr.*);
        errdefer allocator.free(key);
        const dtype_copy = try allocator.dupe(u8, dtype.string);
        file.tensors.putAssumeCapacity(key, .{
            .dtype = dtype_copy,
            .shape = shape,
            .bytes = data[start..end],
        });
    }
    return file;
}

pub fn trySlice(comptime T: type, view: TensorView) error{ MisalignedTensor, BadTensorLength }![]const T {
    comptime {
        if (@sizeOf(T) == 0) @compileError("safetensors.trySlice requires a non-zero-sized element type");
    }
    if (view.bytes.len % @sizeOf(T) != 0) return error.BadTensorLength;
    if (@intFromPtr(view.bytes.ptr) % @alignOf(T) != 0) return error.MisalignedTensor;
    const aligned_bytes: []align(@alignOf(T)) const u8 = @alignCast(view.bytes);
    return std.mem.bytesAsSlice(T, aligned_bytes);
}

pub fn slice(comptime T: type, view: TensorView) []const T {
    return trySlice(T, view) catch |err| switch (err) {
        error.MisalignedTensor => @panic("safetensors.slice: misaligned tensor view"),
        error.BadTensorLength => @panic("safetensors.slice: tensor byte length not divisible by element size"),
    };
}

/// A safetensors image of `hdr`, space-padded to a multiple of 8, and `body`.
fn image(allocator: std.mem.Allocator, hdr: []const u8, body: []const u8) ![]align(8) u8 {
    const padded = std.mem.alignForward(usize, hdr.len, 8);
    const buf = try allocator.alignedAlloc(u8, .of(u64), 8 + padded + body.len);
    var len_buf: [8]u8 = undefined;
    std.mem.writeInt(u64, &len_buf, padded, .little);
    @memcpy(buf[0..8], &len_buf);
    @memcpy(buf[8..][0..hdr.len], hdr);
    @memset(buf[8 + hdr.len ..][0 .. padded - hdr.len], ' ');
    @memcpy(buf[8 + padded ..][0..body.len], body);
    return buf;
}

test "safetensors: parse frees already-parsed tensors and metadata on mid-parse error" {
    const t = std.testing;
    const cases = [_][]const u8{
        // Valid metadata + valid first tensor, followed by out-of-bounds second tensor offsets.
        "{\"__metadata__\":{\"rev\":\"abc\"},\"a\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]},\"b\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[4,999]}}",
        // Valid metadata + valid first tensor, followed by negative dimension in second tensor shape.
        "{\"__metadata__\":{\"rev\":\"abc\"},\"a\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]},\"b\":{\"dtype\":\"F32\",\"shape\":[-1],\"data_offsets\":[0,4]}}",
    };
    for (cases) |hdr| {
        var buf = std.ArrayList(u8).empty;
        defer buf.deinit(t.allocator);
        var len_buf: [8]u8 = undefined;
        std.mem.writeInt(u64, &len_buf, hdr.len, .little);
        try buf.appendSlice(t.allocator, &len_buf);
        try buf.appendSlice(t.allocator, hdr);
        try buf.appendSlice(t.allocator, &.{ 0, 0, 0, 0 });
        try expectError(error.TruncatedSafetensors, parse(t.allocator, buf.items));
    }
}

test "safetensors: parse accepts null __metadata__ emitted by MLX save_safetensors" {
    const t = std.testing;
    // Unpadded 74-byte header (74 % 8 == 2), matching mx.save_safetensors output.
    const hdr = "{\"__metadata__\":null,\"a\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}";
    try t.expectEqual(@as(usize, 74), hdr.len);
    var buf = std.ArrayList(u8).empty;
    defer buf.deinit(t.allocator);
    var len_buf: [8]u8 = undefined;
    std.mem.writeInt(u64, &len_buf, hdr.len, .little);
    try buf.appendSlice(t.allocator, &len_buf);
    try buf.appendSlice(t.allocator, hdr);
    try buf.appendSlice(t.allocator, &.{ 0, 0, 0, 0 });
    var f = try parse(t.allocator, buf.items);
    defer f.deinit(t.allocator);
    try t.expectEqual(@as(usize, 0), f.metadata.count());
    try t.expectEqual(@as(usize, 1), f.tensors.count());
}

test "safetensors: parse accepts unpadded MLX headers and tightly-packed odd start offsets" {
    const t = std.testing;
    // 1-byte UINT8 tensor followed immediately by an F32 tensor at byte offset 1, with unpadded header.
    const hdr = "{\"s\":{\"dtype\":\"UINT8\",\"shape\":[1],\"data_offsets\":[0,1]},\"w\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[1,5]}}";
    try t.expect(hdr.len % 8 != 0);
    const body = [_]u8{ 0x2a, 0x00, 0x00, 0x80, 0x3f };
    const buf = try t.allocator.alignedAlloc(u8, .of(u64), 8 + hdr.len + body.len);
    defer t.allocator.free(buf);
    std.mem.writeInt(u64, buf[0..8], hdr.len, .little);
    @memcpy(buf[8..][0..hdr.len], hdr);
    @memcpy(buf[8 + hdr.len ..][0..body.len], &body);

    var f = try parse(t.allocator, buf);
    defer f.deinit(t.allocator);
    try t.expectEqualSlices(u8, &.{0x2a}, f.tensors.get("s").?.bytes);
    try t.expectEqualSlices(u8, &.{ 0x00, 0x00, 0x80, 0x3f }, f.tensors.get("w").?.bytes);
}

test "safetensors: parse refuses data_offsets that are not a whole number of elements" {
    const t = std.testing;
    const cases = [_][]const u8{
        // F32 span of 6 bytes.
        "{\"a\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,6]}}",
        // U16 span of 3 bytes.
        "{\"a\":{\"dtype\":\"U16\",\"shape\":[1],\"data_offsets\":[0,3]}}",
        // UINT32 span of 6 bytes.
        "{\"a\":{\"dtype\":\"UINT32\",\"shape\":[1],\"data_offsets\":[0,6]}}",
        // C64 span of 4 bytes.
        "{\"a\":{\"dtype\":\"C64\",\"shape\":[1],\"data_offsets\":[0,4]}}",
    };
    for (cases) |hdr| {
        const buf = try image(t.allocator, hdr, &.{ 0, 0, 0, 0, 0, 0, 0, 0 });
        defer t.allocator.free(buf);
        try expectError(error.BadSafetensorsHeader, parse(t.allocator, buf));
    }
}

test "safetensors: trySlice rejects misaligned views and bad element byte lengths" {
    const t = std.testing;
    // 1. Misaligned start offset inside an 8-byte-aligned image.
    {
        const hdr = "{\"a\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[2,6]},\"b\":{\"dtype\":\"F8_E4M3FN\",\"shape\":[2],\"data_offsets\":[0,2]}}";
        const buf = try image(t.allocator, hdr, &.{ 1, 2, 0, 0, 0, 0, 0, 0 });
        defer t.allocator.free(buf);
        var f = try parse(t.allocator, buf);
        defer f.deinit(t.allocator);
        try expectError(error.MisalignedTensor, trySlice(f32, f.tensors.get("a").?));
        // Length not divisible by @sizeOf(f32) (2 bytes vs 4).
        try expectError(error.BadTensorLength, trySlice(f32, f.tensors.get("b").?));
        // 1-byte element slice still succeeds.
        try t.expectEqualSlices(u8, &.{ 1, 2 }, try trySlice(u8, f.tensors.get("b").?));
    }
    // 2. Unaligned raw buffer base pointer (raw shifted by +1 byte) even with aligned header + start offset 0.
    {
        const hdr = "{\"a\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}";
        const img = try image(t.allocator, hdr, &.{ 0, 0, 0, 0 });
        defer t.allocator.free(img);
        const shifted = try t.allocator.alignedAlloc(u8, .of(u64), img.len + 1);
        defer t.allocator.free(shifted);
        shifted[0] = 0;
        @memcpy(shifted[1..], img);
        var f = try parse(t.allocator, shifted[1..]);
        defer f.deinit(t.allocator);
        try expectError(error.MisalignedTensor, trySlice(f32, f.tensors.get("a").?));
        try expectError(error.BadTensorLength, trySlice(u64, f.tensors.get("a").?));
    }
}

test "safetensors: trySlice and slice keep element-aligned views sliceable" {
    const t = std.testing;
    const hdr = "{\"a\":{\"dtype\":\"U16\",\"shape\":[2],\"data_offsets\":[0,4]},\"b\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[4,8]}}";
    const buf = try image(t.allocator, hdr, &.{ 1, 0, 0, 0, 0, 0, 0, 0 });
    defer t.allocator.free(buf);
    var f = try parse(t.allocator, buf);
    defer f.deinit(t.allocator);
    try t.expectEqualSlices(u16, &.{ 1, 0 }, try trySlice(u16, f.tensors.get("a").?));
    try t.expectEqualSlices(f32, &.{0}, try trySlice(f32, f.tensors.get("b").?));
    try t.expectEqualSlices(u16, &.{ 1, 0 }, slice(u16, f.tensors.get("a").?));
    try t.expectEqualSlices(f32, &.{0}, slice(f32, f.tensors.get("b").?));
}

test "source: safetensors parse refuses byte spans that disagree with declared shape product or overflow" {
    const t = std.testing;
    const cases = [_][]const u8{
        // One F32 (4 bytes) cannot fill shape [2] (needs 8 bytes).
        "{\"a\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,4]}}",
        // Two F32 (8 bytes) cannot fill shape [1] (needs 4 bytes).
        "{\"a\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,8]}}",
        // Overflowing shape product must return BadSafetensorsHeader cleanly.
        "{\"a\":{\"dtype\":\"F32\",\"shape\":[4294967296,4294967296],\"data_offsets\":[0,4]}}",
    };
    for (cases) |hdr| {
        const buf = try image(t.allocator, hdr, &.{ 0, 0, 0, 0, 0, 0, 0, 0 });
        defer t.allocator.free(buf);
        try expectError(error.BadSafetensorsHeader, parse(t.allocator, buf));
    }
}
