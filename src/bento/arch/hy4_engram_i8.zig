//! Multi-threaded streaming BF16 -> `sym_i8_row` safetensors shard encoder for Hy4.1 Engram tables.
//!
//! Wire format per tensor (`U8 [rows, head_dim + 2]`):
//! - Bytes `0..head_dim`: signed `i8` codes (`clamp(rint(v / scale), -127, 127)`).
//! - Bytes `head_dim..head_dim + 2`: little-endian `f16` row scale (`[0x1p-24, 65504.0]`, or `0.0`
//!   with all-zero codes when `amax == 0`).
//! - Header `__metadata__`: `{"engram_format": "sym_i8_row", "pack_revision": "..."}`.
const std = @import("std");
const builtin = @import("builtin");

pub const FORMAT_TAG = "sym_i8_row";
pub const MAX_HEADER_BYTES: u64 = 128 << 20;
pub const DEFAULT_CHUNK_ROWS: usize = 262_144;
pub const MAX_CHUNK_INPUT_BYTES: usize = 64 << 20;
pub const MAX_WORKERS: usize = 64;
const MIN_SCALE_F32: f32 = 0x1p-24;
const MAX_SCALE_F32: f32 = 65504.0;
const PAR_MIN_ROWS: usize = 1024;

pub const Stats = struct {
    rows: u64,
    head_dim: u32,
    w_row: u32,
    src_bytes: u64,
    dst_bytes: u64,
    zero_rows: u64,
};

inline fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

inline fn bf16Vec8ToF32(bits: @Vector(8, u16)) @Vector(8, f32) {
    const u: @Vector(8, u32) = @as(@Vector(8, u32), bits) << @splat(16);
    return @bitCast(u);
}

fn encodeRowBf16Impl(src_bf16: []const u16, dst_row: []u8) !bool {
    const d = src_bf16.len;
    std.debug.assert(d > 0);
    std.debug.assert(dst_row.len == d + 2);

    const V8f32 = @Vector(8, f32);
    const V8i8 = @Vector(8, i8);
    const zero_v: V8f32 = @splat(0.0);
    const inf_v: V8f32 = @splat(std.math.inf(f32));
    const max_q_v: V8f32 = @splat(127.0);
    const bias_v: V8f32 = @splat(0x1p23);

    var max_v: V8f32 = zero_v;
    var c: usize = 0;
    while (c + 8 <= d) : (c += 8) {
        const b8: @Vector(8, u16) = src_bf16[c..][0..8].*;
        const v = bf16Vec8ToF32(b8);
        const av = @abs(v);
        if (!@reduce(.And, av < inf_v)) return error.NonFiniteEngramWeight;
        max_v = @max(max_v, av);
    }
    var amax: f32 = @reduce(.Max, max_v);
    while (c < d) : (c += 1) {
        const v = bf16ToF32(src_bf16[c]);
        if (!std.math.isFinite(v)) return error.NonFiniteEngramWeight;
        amax = @max(amax, @abs(v));
    }

    if (amax == 0.0) {
        @memset(dst_row, 0);
        return true;
    }

    const clamped_scale = std.math.clamp(amax / 127.0, MIN_SCALE_F32, MAX_SCALE_F32);
    const sc_f16: f16 = @floatCast(clamped_scale);
    const sc_f32: f32 = @floatCast(sc_f16);
    const sc_v: V8f32 = @splat(sc_f32);

    c = 0;
    while (c + 8 <= d) : (c += 8) {
        const b8: @Vector(8, u16) = src_bf16[c..][0..8].*;
        const v = bf16Vec8ToF32(b8);
        const z = v / sc_v;
        const abs_z = @min(@abs(z), max_q_v);
        // Adding/subtracting 2^23 yields IEEE round-to-nearest-even (rint) for magnitudes in [0, 127].
        const mag = (abs_z + bias_v) - bias_v;
        const q_f = @select(f32, z < zero_v, -mag, mag);
        const q_i: V8i8 = @intFromFloat(q_f);
        const q_u8: [8]u8 = @bitCast(q_i);
        @memcpy(dst_row[c..][0..8], &q_u8);
    }
    while (c < d) : (c += 1) {
        const v = bf16ToF32(src_bf16[c]);
        const z = v / sc_f32;
        const abs_z = @min(@abs(z), 127.0);
        const mag = (abs_z + 0x1p23) - 0x1p23;
        const q_f: f32 = if (z < 0.0) -mag else mag;
        const q_i: i8 = @intFromFloat(q_f);
        dst_row[c] = @bitCast(q_i);
    }

    std.mem.writeInt(u16, dst_row[d..][0..2], @bitCast(sc_f16), .little);
    return false;
}

/// Encodes one BF16 embedding row (`src_bf16.len == head_dim`) into a `sym_i8_row` destination
/// slice (`dst_row.len == head_dim + 2`). Rejects non-finite weights.
pub fn encodeRowBf16(src_bf16: []const u16, dst_row: []u8) !void {
    _ = try encodeRowBf16Impl(src_bf16, dst_row);
}

const TensorLoc = struct {
    data_start: u64,
    rel_start: u64,
    rel_end: u64,
    rows: u64,
    head_dim: u32,
};

fn readSourceHeader(allocator: std.mem.Allocator, io: std.Io, file: std.Io.File, tensor_name: []const u8) !TensorLoc {
    var len_buf: [8]u8 = undefined;
    if (try file.readPositionalAll(io, &len_buf, 0) != 8) return error.InvalidSafetensors;
    const hdr_len = std.mem.readInt(u64, &len_buf, .little);
    if (hdr_len == 0 or hdr_len > MAX_HEADER_BYTES) return error.InvalidSafetensors;
    const hdr_size: usize = std.math.cast(usize, hdr_len) orelse return error.InvalidSafetensors;

    const raw = try allocator.alloc(u8, hdr_size);
    defer allocator.free(raw);
    if (try file.readPositionalAll(io, raw, 8) != hdr_size) return error.InvalidSafetensors;

    var parsed = std.json.parseFromSlice(std.json.Value, allocator, raw, .{}) catch return error.InvalidSafetensors;
    defer parsed.deinit();
    if (parsed.value != .object) return error.InvalidSafetensors;
    const entry = parsed.value.object.get(tensor_name) orelse return error.TensorNotFound;
    if (entry != .object) return error.InvalidSafetensors;

    const dtype = entry.object.get("dtype") orelse return error.InvalidSafetensors;
    if (dtype != .string or !std.mem.eql(u8, dtype.string, "BF16")) return error.UnsupportedDtype;

    const shape_val = entry.object.get("shape") orelse return error.InvalidSafetensors;
    if (shape_val != .array or shape_val.array.items.len != 2) return error.InvalidGeometry;
    const rows_v = shape_val.array.items[0];
    const dim_v = shape_val.array.items[1];
    if (rows_v != .integer or dim_v != .integer or rows_v.integer <= 0 or dim_v.integer <= 0) return error.InvalidGeometry;
    const rows: u64 = std.math.cast(u64, rows_v.integer) orelse return error.InvalidGeometry;
    const head_dim: u32 = std.math.cast(u32, dim_v.integer) orelse return error.InvalidGeometry;
    // Reject head_dim == 2 so `head_dim + 2` never aliases BF16's `2 * head_dim`.
    if (head_dim == 2) return error.InvalidGeometry;

    const offs_val = entry.object.get("data_offsets") orelse return error.InvalidSafetensors;
    if (offs_val != .array or offs_val.array.items.len != 2) return error.InvalidSafetensors;
    const s0 = offs_val.array.items[0];
    const s1 = offs_val.array.items[1];
    if (s0 != .integer or s1 != .integer or s0.integer < 0 or s1.integer < s0.integer) return error.InvalidSafetensors;
    const rel_start: u64 = @intCast(s0.integer);
    const rel_end: u64 = @intCast(s1.integer);
    const expect_bytes = std.math.mul(u64, rows, @as(u64, head_dim) * 2) catch return error.InvalidGeometry;
    if (rel_end - rel_start != expect_bytes) return error.InvalidSafetensors;

    return .{
        .data_start = 8 + hdr_len,
        .rel_start = rel_start,
        .rel_end = rel_end,
        .rows = rows,
        .head_dim = head_dim,
    };
}

fn buildOutputHeader(allocator: std.mem.Allocator, tensor_name: []const u8, pack_revision: []const u8, rows: u64, w_row: u32, dst_bytes: u64) ![]u8 {
    const escaped_name = try std.json.Stringify.valueAlloc(allocator, tensor_name, .{});
    defer allocator.free(escaped_name);
    const revision = try std.json.Stringify.valueAlloc(allocator, pack_revision, .{});
    defer allocator.free(revision);
    return std.fmt.allocPrint(
        allocator,
        "{{\"__metadata__\":{{\"engram_format\":\"{s}\",\"pack_revision\":{s}}},{s}:{{\"dtype\":\"U8\",\"shape\":[{d},{d}],\"data_offsets\":[0,{d}]}}}}",
        .{ FORMAT_TAG, revision, escaped_name, rows, w_row, dst_bytes },
    );
}

const ChunkJob = struct {
    src: []const u16,
    dst: []u8,
    head_dim: usize,
    w_row: usize,
    rows: usize,
    parts: usize,
    zeros: [MAX_WORKERS]error{NonFiniteEngramWeight}!u64 = @splat(0),

    fn runPart(self: *ChunkJob, part: usize) void {
        const lo = part * self.rows / self.parts;
        const hi = (part + 1) * self.rows / self.parts;
        var zero_count: u64 = 0;
        const d = self.head_dim;
        const wr = self.w_row;
        for (lo..hi) |r| {
            const zero = encodeRowBf16Impl(self.src[r * d ..][0..d], self.dst[r * wr ..][0..wr]) catch |err| {
                self.zeros[part] = err;
                return;
            };
            if (zero) zero_count += 1;
        }
        self.zeros[part] = zero_count;
    }
};

fn encodeChunk(src: []const u16, dst: []u8, rows: usize, head_dim: usize, w_row: usize, workers: usize) !u64 {
    const parts: usize = if (workers <= 1 or rows < PAR_MIN_ROWS) 1 else @min(workers, rows);
    var job: ChunkJob = .{
        .src = src,
        .dst = dst,
        .head_dim = head_dim,
        .w_row = w_row,
        .rows = rows,
        .parts = parts,
    };
    if (parts == 1) {
        job.runPart(0);
        return job.zeros[0];
    }
    var threads: [MAX_WORKERS]?std.Thread = @splat(null);
    for (threads[1..parts], 1..) |*slot, p| {
        slot.* = std.Thread.spawn(.{}, ChunkJob.runPart, .{ &job, p }) catch null;
    }
    job.runPart(0);
    for (threads[1..parts], 1..) |slot, p| {
        if (slot) |th| th.join() else job.runPart(p);
    }
    var total_zeros: u64 = 0;
    for (job.zeros[0..parts]) |z| total_zeros += try z;
    return total_zeros;
}

/// Streams a single BF16 embedding tensor from `src_path` into an atomic `sym_i8_row` safetensors
/// shard at `dst_path` using bounded chunk buffers (`<= 64 MiB` input) and `workers` threads.
pub fn transcodeShard(
    allocator: std.mem.Allocator,
    io: std.Io,
    src_path: []const u8,
    dst_path: []const u8,
    tensor_name: []const u8,
    pack_revision: []const u8,
    workers: usize,
) !Stats {
    if (comptime builtin.cpu.arch.endian() != .little) return error.UnsupportedEndian;
    const cwd = std.Io.Dir.cwd();
    const src_file = try cwd.openFile(io, src_path, .{});
    defer src_file.close(io);

    const loc = try readSourceHeader(allocator, io, src_file, tensor_name);
    const d: usize = loc.head_dim;
    const w_row_u32 = std.math.add(u32, loc.head_dim, 2) catch return error.InvalidGeometry;
    const w_row: usize = w_row_u32;
    const src_row_bytes: usize = d * 2;
    const src_bytes = loc.rel_end - loc.rel_start;
    const dst_bytes = std.math.mul(u64, loc.rows, w_row_u32) catch return error.InvalidGeometry;

    const max_rows_by_bytes: usize = @max(@as(usize, 1), MAX_CHUNK_INPUT_BYTES / src_row_bytes);
    const chunk_cap: usize = @intCast(@min(loc.rows, @as(u64, @min(DEFAULT_CHUNK_ROWS, max_rows_by_bytes))));

    const src_buf = try allocator.alignedAlloc(u16, .@"2", chunk_cap * d);
    defer allocator.free(src_buf);
    const dst_buf = try allocator.alloc(u8, chunk_cap * w_row);
    defer allocator.free(dst_buf);

    const hdr_json = try buildOutputHeader(allocator, tensor_name, pack_revision, loc.rows, w_row_u32, dst_bytes);
    defer allocator.free(hdr_json);
    var hdr_len_bytes: [8]u8 = undefined;
    std.mem.writeInt(u64, &hdr_len_bytes, hdr_json.len, .little);

    var parent = try cwd.openDir(io, std.fs.path.dirname(dst_path) orelse ".", .{ .iterate = true });
    defer parent.close(io);
    var staged = try parent.createFileAtomic(io, std.fs.path.basename(dst_path), .{ .replace = true });
    defer staged.deinit(io);
    const dst_file = staged.file;

    try dst_file.writePositionalAll(io, &hdr_len_bytes, 0);
    try dst_file.writePositionalAll(io, hdr_json, 8);

    const n_workers = @max(@as(usize, 1), @min(workers, MAX_WORKERS));
    const dst_data_start: u64 = 8 + hdr_json.len;
    const src_data_start: u64 = loc.data_start + loc.rel_start;

    var done_rows: u64 = 0;
    var zero_rows: u64 = 0;
    while (done_rows < loc.rows) {
        const take: usize = @intCast(@min(loc.rows - done_rows, @as(u64, chunk_cap)));
        const in_bytes = take * src_row_bytes;
        const out_bytes = take * w_row;
        const src_bytes_slice = std.mem.sliceAsBytes(src_buf[0 .. take * d]);
        if (try src_file.readPositionalAll(io, src_bytes_slice, src_data_start + done_rows * src_row_bytes) != in_bytes) {
            return error.TruncatedSafetensors;
        }
        zero_rows += try encodeChunk(src_buf[0 .. take * d], dst_buf[0..out_bytes], take, d, w_row, n_workers);
        try dst_file.writePositionalAll(io, dst_buf[0..out_bytes], dst_data_start + done_rows * w_row);
        done_rows += take;
    }

    try dst_file.sync(io);
    if (std.c.fsync(parent.handle) != 0) return error.SyncFailed;
    try staged.replace(io);
    if (std.c.fsync(parent.handle) != 0) return error.SyncFailed;

    return .{
        .rows = loc.rows,
        .head_dim = loc.head_dim,
        .w_row = w_row_u32,
        .src_bytes = src_bytes,
        .dst_bytes = dst_bytes,
        .zero_rows = zero_rows,
    };
}

const testing = std.testing;

fn f32ToBf16Bits(x: f32) u16 {
    const u: u32 = @bitCast(x);
    const bias: u32 = 0x7fff + ((u >> 16) & 1);
    return @truncate((u +% bias) >> 16);
}

test "hy4_engram_i8: encodeRowBf16 handles zero rows, non-finite inputs, and tiny/huge scales" {
    var src_zero: [96]u16 = @splat(0);
    var dst_zero: [98]u8 = @splat(0xaa);
    try testing.expect(try encodeRowBf16Impl(&src_zero, &dst_zero));
    try testing.expect(std.mem.allEqual(u8, &dst_zero, 0));

    for ([_]u16{ 0x7fc0, 0x7f80, 0xff80 }) |bits| {
        for ([_]usize{ 0, 11 }) |lane| {
            var src_nf: [12]u16 = @splat(0);
            src_nf[lane] = bits;
            var dst_nf: [14]u8 = undefined;
            if (encodeRowBf16(&src_nf, &dst_nf)) return error.TestExpectedError else |err| try testing.expectEqual(error.NonFiniteEngramWeight, err);
        }
    }

    // Huge magnitude clamps scale to f16 max (65504.0) and codes to ±127 without Inf/NaN.
    var src_huge: [10]u16 = @splat(f32ToBf16Bits(1e12));
    src_huge[1] = f32ToBf16Bits(-1e12);
    var dst_huge: [12]u8 = undefined;
    try encodeRowBf16(&src_huge, &dst_huge);
    const sc_huge: f16 = @bitCast(std.mem.readInt(u16, dst_huge[10..12], .little));
    try testing.expectEqual(@as(f16, 65504.0), sc_huge);
    try testing.expectEqual(@as(i8, 127), @as(i8, @bitCast(dst_huge[0])));
    try testing.expectEqual(@as(i8, -127), @as(i8, @bitCast(dst_huge[1])));
}

test "hy4_engram_i8: transcodeShard produces valid sym_i8_row safetensors with >43 dB SQNR" {
    const io = std.Io.Threaded.global_single_threaded.io();
    const gpa = testing.allocator;
    const rows: usize = 2048;
    const d: usize = 96;
    const name = "model.layers.1.engram_layer.multi_head_embedding.embedding.weight";

    var td = testing.tmpDir(.{});
    defer td.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = path_buf[0..try td.dir.realPath(io, &path_buf)];
    const src_path = try std.fmt.allocPrint(gpa, "{s}/src.safetensors", .{dir});
    defer gpa.free(src_path);
    const dst_path = try std.fmt.allocPrint(gpa, "{s}/dst.safetensors", .{dir});
    defer gpa.free(dst_path);

    const src_bf16 = try gpa.alloc(u16, rows * d);
    defer gpa.free(src_bf16);
    var prng = std.Random.DefaultPrng.init(42);
    const rnd = prng.random();
    for (0..rows) |r| {
        if (r == 0 or r == 17) {
            @memset(src_bf16[r * d ..][0..d], 0);
            continue;
        }
        const row_sigma: f32 = 0.02 + 0.08 * rnd.float(f32);
        for (0..d) |c| {
            // Approx Gaussian via Box-Muller for realistic embedding statistics.
            const u1_v = @max(rnd.float(f32), 1e-6);
            const u2_v = rnd.float(f32);
            const g = @sqrt(-2.0 * @log(u1_v)) * @cos(2.0 * std.math.pi * u2_v);
            src_bf16[r * d + c] = f32ToBf16Bits(g * row_sigma);
        }
    }

    const src_hdr = try std.fmt.allocPrint(
        gpa,
        "{{\"{s}\":{{\"dtype\":\"BF16\",\"shape\":[{d},{d}],\"data_offsets\":[0,{d}]}}}}",
        .{ name, rows, d, rows * d * 2 },
    );
    defer gpa.free(src_hdr);
    const src_file = try std.Io.Dir.cwd().createFile(io, src_path, .{ .truncate = true });
    var len_buf: [8]u8 = undefined;
    std.mem.writeInt(u64, &len_buf, src_hdr.len, .little);
    try src_file.writePositionalAll(io, &len_buf, 0);
    try src_file.writePositionalAll(io, src_hdr, 8);
    try src_file.writePositionalAll(io, std.mem.sliceAsBytes(src_bf16), 8 + src_hdr.len);
    src_file.close(io);

    try td.dir.writeFile(io, .{ .sub_path = "dst.safetensors.tmp", .data = "occupied" });
    const stats = try transcodeShard(gpa, io, src_path, dst_path, name, "test-rev", 4);
    try testing.expectEqual(@as(u64, rows), stats.rows);
    try testing.expectEqual(@as(u32, d), stats.head_dim);
    try testing.expectEqual(@as(u32, d + 2), stats.w_row);
    try testing.expectEqual(@as(u64, rows * d * 2), stats.src_bytes);
    try testing.expectEqual(@as(u64, rows * (d + 2)), stats.dst_bytes);
    try testing.expectEqual(@as(u64, 2), stats.zero_rows);

    // A failure in the last worker must leave the published shard intact.
    const bad = try std.Io.Dir.cwd().openFile(io, src_path, .{ .mode = .write_only });
    defer bad.close(io);
    try bad.writePositionalAll(io, &.{ 0x80, 0x7f }, 8 + src_hdr.len + src_bf16.len * 2 - 2);
    if (transcodeShard(gpa, io, src_path, dst_path, name, "replacement", 4)) |_| {
        return error.TestExpectedError;
    } else |err| try testing.expectEqual(error.NonFiniteEngramWeight, err);

    const stale = try td.dir.readFileAlloc(io, "dst.safetensors.tmp", gpa, .limited(16));
    defer gpa.free(stale);
    try testing.expectEqualStrings("occupied", stale);
    const dst_bytes = try std.Io.Dir.cwd().readFileAlloc(io, dst_path, gpa, .limited(16 << 20));
    defer gpa.free(dst_bytes);
    const dst_hdr_len: usize = @intCast(std.mem.readInt(u64, dst_bytes[0..8], .little));
    const dst_hdr_raw = dst_bytes[8 .. 8 + dst_hdr_len];
    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, dst_hdr_raw, .{});
    defer parsed.deinit();
    const meta = parsed.value.object.get("__metadata__").?.object;
    try testing.expectEqualStrings("test-rev", meta.get("pack_revision").?.string);
    try testing.expectEqualStrings(FORMAT_TAG, meta.get("engram_format").?.string);
    const tmeta = parsed.value.object.get(name).?.object;
    try testing.expectEqualStrings("U8", tmeta.get("dtype").?.string);
    try testing.expectEqual(@as(i64, rows), tmeta.get("shape").?.array.items[0].integer);
    try testing.expectEqual(@as(i64, d + 2), tmeta.get("shape").?.array.items[1].integer);

    const payload = dst_bytes[8 + dst_hdr_len ..];
    try testing.expectEqual(rows * (d + 2), payload.len);

    var sig_pow: f64 = 0.0;
    var err_pow: f64 = 0.0;
    for (0..rows) |r| {
        const row = payload[r * (d + 2) ..][0 .. d + 2];
        const sc_f16: f16 = @bitCast(std.mem.readInt(u16, row[d..][0..2], .little));
        try testing.expect(std.math.isFinite(sc_f16));
        const sc: f32 = @floatCast(sc_f16);
        if (r == 0 or r == 17) {
            try testing.expectEqual(@as(f32, 0.0), sc);
            try testing.expect(std.mem.allEqual(u8, row, 0));
        }
        for (0..d) |c| {
            const orig: f64 = bf16ToF32(src_bf16[r * d + c]);
            const q: i8 = @bitCast(row[c]);
            const recon: f64 = @as(f64, @floatFromInt(q)) * sc;
            try testing.expect(std.math.isFinite(recon));
            const diff = orig - recon;
            sig_pow += orig * orig;
            err_pow += diff * diff;
        }
    }
    const sqnr_db = 10.0 * @log10(sig_pow / err_pow);
    try testing.expect(sqnr_db > 43.0);
}
