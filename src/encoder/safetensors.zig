const std = @import("std");

pub const tiles = aligned(@embedFile("fixtures/exl3_encode_tiles.safetensors"));
pub const pinpass = aligned(@embedFile("fixtures/exl3_encode_pinpass.safetensors"));
pub const tensor = aligned(@embedFile("fixtures/exl3_encode_tensor.safetensors"));
pub const sources = aligned(@embedFile("fixtures/exl3_encode_sources.safetensors"));
pub const gptq = aligned(@embedFile("fixtures/gptq_affine8.safetensors"));
pub const dsv41_expert = aligned(@embedFile("fixtures/dsv41_expert.safetensors"));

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

pub fn slice(comptime T: type, view: TensorView) []const T {
    return @alignCast(std.mem.bytesAsSlice(T, view.bytes));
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
        try t.expectError(error.TruncatedSafetensors, parse(t.allocator, buf.items));
    }
}

test "safetensors: parse accepts null __metadata__ emitted by MLX save_safetensors" {
    const t = std.testing;
    const hdr = "{\"__metadata__\":null,\"a\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}";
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
