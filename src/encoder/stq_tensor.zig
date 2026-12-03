//! `sushi convert stq`: architecture-agnostic STQ quantization, dequantization, and verification
//! for arbitrary `.safetensors` files or sharded directories.
//!
//! Writes self-describing STQ safetensors with `<name>.trellis_pm` (default, 16 KiB page-aligned
//! `pair_major` `[..., OT/2, IT, 2, n]`) or `<name>.trellis` (`pack` `[..., IT, OT, n]`),
//! `<name>.suh` (`F16`), `<name>.svh` (`F16`), and `__metadata__.stq_tensors` carrying original
//! shapes, padding, orientation, codebook, table, window, and rate for lossless round-trip decoding.
const std = @import("std");
const api = @import("sushi_exl3");
const format = api.format;
const codebook_tables = api.codebook_tables;
const host = @import("mlx_host");
const mlx = host.mlx;
const io_util = host.io_util;
const encode = @import("encode.zig");
const metal_search = @import("metal_search.zig");
const pack = @import("pack.zig");
const quantize = @import("quantize.zig");
const shard_mod = @import("shard.zig");
const source = @import("source.zig");

pub const stq_version = "1";
const page: usize = shard_mod.page;
const pad_prefix = shard_mod.pad_prefix;
const max_header_bytes: usize = 64 << 20;
const max_dims: usize = 8;

pub const Mode = enum { quantize, dequantize, verify };
pub const OutDtype = enum { bf16, f16, f32 };

pub const Options = struct {
    mode: Mode = .quantize,
    in_path: []const u8 = "",
    out_path: []const u8 = "",
    stq_path: []const u8 = "",
    hessians_path: []const u8 = "",
    rate: format.Rate = .{ .n = 64 },
    dec: format.Decode = .{ .codebook = .spec1, .window = .w16, .table = null },
    tile_order: format.TileOrder = .pair_major,
    pin_pass: u32 = encode.default_pin_pass,
    seed: u64 = 0,
    min_numel: usize = 16384,
    transpose: bool = true,
    include: []const []const u8 = &.{},
    exclude: []const []const u8 = &.{},
    out_dtype: OutDtype = .bf16,
    version: []const u8 = "sushi-encoder-1",
};

pub const Summary = struct {
    shards: usize = 0,
    quantized: usize = 0,
    passthrough: usize = 0,
    hessian_used: usize = 0,
    bytes_before: u64 = 0,
    bytes_after: u64 = 0,
    weighted_nmse: f64 = 0,
    max_abs_err: f32 = 0,
};

pub const Error = error{
    SameInOutPath,
    InputNotFound,
    InputDirEmpty,
    OutputExists,
    BadSafetensorsHeader,
    BadStqMetadata,
    UnsupportedDtype,
    MissingStqTensor,
    ShapeMismatch,
    HessianShapeMismatch,
    SourceOpenFailed,
    ReadFailed,
    ShortRead,
    EmptyTensor,
    GeometryUnsupported,
    RateUnsupported,
    WindowUnsupported,
    CodebookUnsupported,
    PinPassUnsupported,
    Exl3CodebookTableUnknown,
    MlxError,
    SyncFailed,
    OutOfMemory,
};

pub const ReportFn = *const fn (ctx: ?*anyopaque, line: []const u8) void;

/// Simple glob matcher supporting `*` (any run) and `?` (one byte).
pub fn globMatch(pattern: []const u8, text: []const u8) bool {
    var pi: usize = 0;
    var ti: usize = 0;
    var star_p: ?usize = null;
    var star_t: usize = 0;
    while (ti < text.len) {
        if (pi < pattern.len and (pattern[pi] == '?' or pattern[pi] == text[ti])) {
            pi += 1;
            ti += 1;
        } else if (pi < pattern.len and pattern[pi] == '*') {
            star_p = pi;
            pi += 1;
            star_t = ti;
        } else if (star_p) |sp| {
            pi = sp + 1;
            star_t += 1;
            ti = star_t;
        } else {
            return false;
        }
    }
    while (pi < pattern.len and pattern[pi] == '*') pi += 1;
    return pi == pattern.len;
}

fn alignUp(v: usize, a: usize) usize {
    return (v + a - 1) / a * a;
}

fn shouldQuantize(name: []const u8, en: TensorEntry, opts: Options) bool {
    if (std.mem.startsWith(u8, name, pad_prefix)) return false;
    if (en.rank != 2 and en.rank != 3) return false;
    if (!isFloatDtype(en.dtype)) return false;
    var numel: usize = 1;
    for (en.dims()) |d| {
        if (d == 0) return false;
        numel = std.math.mul(usize, numel, d) catch return false;
    }
    if (numel < opts.min_numel) return false;
    if (opts.include.len != 0) {
        var matched = false;
        for (opts.include) |pat| if (globMatch(pat, name)) {
            matched = true;
            break;
        };
        if (!matched) return false;
    }
    for (opts.exclude) |pat| if (globMatch(pat, name)) return false;
    return true;
}

fn isFloatDtype(dt: []const u8) bool {
    return std.mem.eql(u8, dt, "F32") or std.mem.eql(u8, dt, "F16") or std.mem.eql(u8, dt, "BF16");
}

const TensorEntry = struct {
    name: []const u8,
    dtype: []const u8,
    shape: [max_dims]usize = @splat(0),
    rank: usize = 0,
    start: u64 = 0,
    end: u64 = 0,

    fn dims(self: *const TensorEntry) []const usize {
        return self.shape[0..self.rank];
    }

    fn lessThan(_: void, a: TensorEntry, b: TensorEntry) bool {
        return a.start < b.start;
    }

    fn parse(name: []const u8, v: std.json.Value) !TensorEntry {
        if (v != .object) return error.BadSafetensorsHeader;
        const dt = v.object.get("dtype") orelse return error.BadSafetensorsHeader;
        const sh = v.object.get("shape") orelse return error.BadSafetensorsHeader;
        const offs = v.object.get("data_offsets") orelse return error.BadSafetensorsHeader;
        if (dt != .string or sh != .array or offs != .array or offs.array.items.len != 2 or sh.array.items.len > max_dims) {
            return error.BadSafetensorsHeader;
        }
        const lo = offs.array.items[0];
        const hi = offs.array.items[1];
        if (lo != .integer or hi != .integer or lo.integer < 0 or hi.integer < lo.integer) {
            return error.BadSafetensorsHeader;
        }
        var en = TensorEntry{
            .name = name,
            .dtype = dt.string,
            .rank = sh.array.items.len,
            .start = @intCast(lo.integer),
            .end = @intCast(hi.integer),
        };
        for (sh.array.items, 0..) |d, i| {
            if (d != .integer or d.integer < 0) return error.BadSafetensorsHeader;
            en.shape[i] = @intCast(d.integer);
        }
        return en;
    }
};

const OpenedFile = struct {
    allocator: std.mem.Allocator,
    fd: std.c.fd_t,
    header_len: u64,
    header_bytes: []u8,
    parsed: std.json.Parsed(std.json.Value),
    root: std.json.ObjectMap,

    fn open(allocator: std.mem.Allocator, path: []const u8) !OpenedFile {
        const zpath = try std.fmt.allocPrintSentinel(allocator, "{s}", .{path}, 0);
        defer allocator.free(zpath);
        const fd = std.c.open(zpath.ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
        if (fd < 0) return error.SourceOpenFailed;
        errdefer _ = std.c.close(fd);
        var len_buf: [8]u8 = undefined;
        try source.preadAll(fd, &len_buf, 0);
        const hlen = std.mem.readInt(u64, &len_buf, .little);
        if (hlen == 0 or hlen > max_header_bytes) return error.BadSafetensorsHeader;
        const hbytes = try allocator.alloc(u8, @intCast(hlen));
        errdefer allocator.free(hbytes);
        try source.preadAll(fd, hbytes, 8);
        const parsed = std.json.parseFromSlice(std.json.Value, allocator, hbytes, .{}) catch return error.BadSafetensorsHeader;
        errdefer parsed.deinit();
        if (parsed.value != .object) return error.BadSafetensorsHeader;
        return .{
            .allocator = allocator,
            .fd = fd,
            .header_len = hlen,
            .header_bytes = hbytes,
            .parsed = parsed,
            .root = parsed.value.object,
        };
    }

    fn close(self: *OpenedFile) void {
        _ = std.c.close(self.fd);
        self.parsed.deinit();
        self.allocator.free(self.header_bytes);
    }

    fn readBytes(self: *const OpenedFile, allocator: std.mem.Allocator, en: TensorEntry) ![]align(8) u8 {
        const len: usize = @intCast(en.end - en.start);
        const buf = try allocator.alignedAlloc(u8, .of(u64), len);
        errdefer allocator.free(buf);
        if (len > 0) try source.preadAll(self.fd, buf, 8 + self.header_len + en.start);
        return buf;
    }

    fn metadataString(self: *const OpenedFile, key: []const u8) ?[]const u8 {
        const m = self.root.get("__metadata__") orelse return null;
        if (m != .object) return null;
        const v = m.object.get(key) orelse return null;
        return if (v == .string) v.string else null;
    }

    fn collectEntries(self: *const OpenedFile, allocator: std.mem.Allocator) ![]TensorEntry {
        var list = std.ArrayList(TensorEntry).empty;
        errdefer list.deinit(allocator);
        var it = self.root.iterator();
        while (it.next()) |kv| {
            if (std.mem.eql(u8, kv.key_ptr.*, "__metadata__")) continue;
            try list.append(allocator, try TensorEntry.parse(kv.key_ptr.*, kv.value_ptr.*));
        }
        std.mem.sortUnstable(TensorEntry, list.items, {}, TensorEntry.lessThan);
        return list.toOwnedSlice(allocator);
    }
};

const StqTensorMeta = struct {
    orig_shape: [3]usize = @splat(0),
    orig_rank: usize = 2,
    padded_in: usize = 0,
    padded_out: usize = 0,
    n: u32 = 0,
    codebook: format.Codebook = .spec1,
    table_name: []const u8 = "",
    window: format.Window = .w16,
    tile_order: format.TileOrder = .pair_major,
    transposed: bool = true,

    fn decodeSpec(self: *const StqTensorMeta) !format.Decode {
        const rate: format.Rate = .{ .n = self.n };
        const tid: ?u8 = if (self.table_name.len > 0) blk: {
            const tb = codebook_tables.lookup(self.table_name) orelse return error.Exl3CodebookTableUnknown;
            if (tb.codebook != self.codebook) return error.Exl3CodebookTableCodebookMismatch;
            if (!tb.admits(self.window)) return error.Exl3CodebookTableWindowMismatch;
            if (tb.row(rate) == null) return error.Exl3CodebookTableRateMissing;
            break :blk codebook_tables.index(tb);
        } else null;
        const dec: format.Decode = .{ .codebook = self.codebook, .window = self.window, .table = tid };
        switch (self.codebook) {
            .spec1, .std1 => {
                if (tid == null) return error.Exl3CodebookTableUnknown;
                if (dec.hashMask(rate) == null) return error.Exl3CodebookTableRateMissing;
            },
            .pair1 => {
                if (self.codebook.pair(rate) == null) return error.Exl3CodebookTableRateMissing;
            },
            .mcg, .mul1, .alpha => {},
        }
        return dec;
    }

    fn parse(v: std.json.Value) !StqTensorMeta {
        if (v != .object) return error.BadStqMetadata;
        const obj = v.object;
        const sh = obj.get("orig_shape") orelse return error.BadStqMetadata;
        const pin = obj.get("padded_in") orelse return error.BadStqMetadata;
        const pout = obj.get("padded_out") orelse return error.BadStqMetadata;
        const nv = obj.get("n") orelse return error.BadStqMetadata;
        const cbv = obj.get("codebook") orelse return error.BadStqMetadata;
        const wv = obj.get("window") orelse return error.BadStqMetadata;
        const tov = obj.get("tile_order") orelse return error.BadStqMetadata;
        const trv = obj.get("transposed") orelse return error.BadStqMetadata;
        if (sh != .array or (sh.array.items.len != 2 and sh.array.items.len != 3)) return error.BadStqMetadata;
        if (pin != .integer or pout != .integer or nv != .integer or wv != .integer) return error.BadStqMetadata;
        if (cbv != .string or tov != .string or trv != .bool) return error.BadStqMetadata;
        const padded_in = std.math.cast(usize, pin.integer) orelse return error.BadStqMetadata;
        const padded_out = std.math.cast(usize, pout.integer) orelse return error.BadStqMetadata;
        const n = std.math.cast(u32, nv.integer) orelse return error.BadStqMetadata;
        if (padded_in == 0 or padded_out == 0) return error.BadStqMetadata;
        if (n % 2 != 0 or n < format.Rate.min_n or n > format.Rate.max_n) return error.BadStqMetadata;
        const cb = format.Codebook.fromName(cbv.string) orelse return error.BadStqMetadata;
        const win = format.Window.fromBits(wv.integer) orelse return error.BadStqMetadata;
        const to: format.TileOrder = if (std.mem.eql(u8, tov.string, "pair_major"))
            .pair_major
        else if (std.mem.eql(u8, tov.string, "pack"))
            .pack
        else
            return error.BadStqMetadata;
        var table_name: []const u8 = "";
        if (obj.get("table")) |tv| {
            if (tv != .string) return error.BadStqMetadata;
            table_name = tv.string;
        }
        var m = StqTensorMeta{
            .orig_rank = sh.array.items.len,
            .padded_in = padded_in,
            .padded_out = padded_out,
            .n = n,
            .codebook = cb,
            .table_name = table_name,
            .window = win,
            .tile_order = to,
            .transposed = trv.bool,
        };
        for (sh.array.items, 0..) |d, i| {
            if (d != .integer or d.integer <= 0) return error.BadStqMetadata;
            m.orig_shape[i] = std.math.cast(usize, d.integer) orelse return error.BadStqMetadata;
        }
        const is3d = m.orig_rank == 3;
        const d0 = if (is3d) m.orig_shape[1] else m.orig_shape[0];
        const d1 = if (is3d) m.orig_shape[2] else m.orig_shape[1];
        const orig_out = if (m.transposed) d0 else d1;
        const orig_in = if (m.transposed) d1 else d0;
        if (m.padded_in % format.HAD_DIM != 0 or m.padded_out % format.HAD_DIM != 0) return error.BadStqMetadata;
        if (orig_in > m.padded_in or orig_out > m.padded_out) return error.BadStqMetadata;
        return m;
    }
};

/// Safetensors writer supporting 16 KiB page alignment for `trellis_pm` tensors (matching `shard.zig`).
const StqShardWriter = struct {
    allocator: std.mem.Allocator,
    stem: []const u8,
    pair_major: bool,
    header: std.ArrayList(u8) = .empty,
    payload: std.ArrayList(u8) = .empty,
    pads: usize = 0,
    count: usize = 0,

    fn init(allocator: std.mem.Allocator, file_name: []const u8, pair_major: bool) StqShardWriter {
        const stem = if (std.mem.endsWith(u8, file_name, ".safetensors"))
            file_name[0 .. file_name.len - ".safetensors".len]
        else
            file_name;
        return .{ .allocator = allocator, .stem = stem, .pair_major = pair_major };
    }

    fn deinit(self: *StqShardWriter) void {
        self.header.deinit(self.allocator);
        self.payload.deinit(self.allocator);
    }

    fn add(self: *StqShardWriter, name: []const u8, dtype: []const u8, shape: []const usize, bytes: []const u8, page_align: bool) !void {
        if (page_align) {
            if (self.payload.items.len % page != 0) {
                const gap = page - self.payload.items.len % page;
                const start_pad = self.payload.items.len;
                const pad_key = try std.fmt.allocPrint(self.allocator, "{s}{s}.{d}", .{ pad_prefix, self.stem, self.pads });
                defer self.allocator.free(pad_key);
                try self.header.print(self.allocator, ",{f}:{{\"dtype\":\"U8\",\"shape\":[{d}],\"data_offsets\":[{d},{d}]}}", .{ std.json.fmt(pad_key, .{}), gap, start_pad, start_pad + gap });
                try self.payload.appendNTimes(self.allocator, 0, gap);
                self.pads += 1;
            }
        }
        const start = self.payload.items.len;
        try self.payload.appendSlice(self.allocator, bytes);
        try self.header.print(self.allocator, ",{f}:{{\"dtype\":\"{s}\",\"shape\":[", .{ std.json.fmt(name, .{}), dtype });
        for (shape, 0..) |d, i| try self.header.print(self.allocator, "{s}{d}", .{ if (i == 0) "" else ",", d });
        try self.header.print(self.allocator, "],\"data_offsets\":[{d},{d}]}}", .{ start, start + bytes.len });
        self.count += 1;
    }

    fn flush(self: *StqShardWriter, io: std.Io, dir: std.Io.Dir, file_name: []const u8, metadata: []const [2][]const u8) !void {
        var head = std.ArrayList(u8).empty;
        defer head.deinit(self.allocator);
        try head.appendSlice(self.allocator, "{\"__metadata__\":{");
        for (metadata, 0..) |pair, i| {
            try head.print(self.allocator, "{s}{f}:{f}", .{ if (i == 0) "" else ",", std.json.fmt(pair[0], .{}), std.json.fmt(pair[1], .{}) });
        }
        try head.append(self.allocator, '}');
        try head.appendSlice(self.allocator, self.header.items);
        try head.append(self.allocator, '}');
        const align_to: usize = if (self.pair_major) page else 8;
        while ((8 + head.items.len) % align_to != 0) try head.append(self.allocator, ' ');

        var len_buf: [8]u8 = undefined;
        std.mem.writeInt(u64, &len_buf, head.items.len, .little);

        const tmp_name = try std.fmt.allocPrint(self.allocator, ".{s}.tmp", .{file_name});
        defer self.allocator.free(tmp_name);
        var file = try dir.createFile(io, tmp_name, .{});
        {
            defer file.close(io);
            try file.writeStreamingAll(io, &len_buf);
            try file.writeStreamingAll(io, head.items);
            try pack.writeAllChunked(file, io, self.payload.items);
            try shard_mod.fullSync(file.handle);
        }
        errdefer dir.deleteFile(io, tmp_name) catch {};
        try dir.rename(tmp_name, dir, file_name, io);
        try shard_mod.fullSyncDir(dir);
    }
};

fn decodeFloatToF32(dtype: []const u8, raw: []align(8) const u8, dst: []f32) !void {
    if (std.mem.eql(u8, dtype, "F32")) {
        if (raw.len % @sizeOf(f32) != 0) return error.ShapeMismatch;
        const src: []const f32 = std.mem.bytesAsSlice(f32, raw);
        if (src.len != dst.len) return error.ShapeMismatch;
        @memcpy(dst, src);
    } else if (std.mem.eql(u8, dtype, "BF16")) {
        if (raw.len % @sizeOf(u16) != 0) return error.ShapeMismatch;
        const src: []const u16 = std.mem.bytesAsSlice(u16, raw);
        if (src.len != dst.len) return error.ShapeMismatch;
        try source.decodeBf16ToF32(src, dst);
    } else if (std.mem.eql(u8, dtype, "F16")) {
        if (raw.len % @sizeOf(u16) != 0) return error.ShapeMismatch;
        const src: []const u16 = std.mem.bytesAsSlice(u16, raw);
        if (src.len != dst.len) return error.ShapeMismatch;
        for (dst, src) |*o, bits| o.* = format.f16BitsToF32(bits);
    } else if (std.mem.eql(u8, dtype, "F64")) {
        if (raw.len % @sizeOf(f64) != 0) return error.ShapeMismatch;
        const src: []const f64 = std.mem.bytesAsSlice(f64, raw);
        if (src.len != dst.len) return error.ShapeMismatch;
        for (dst, src) |*o, v| o.* = @floatCast(v);
    } else {
        return error.UnsupportedDtype;
    }
}

fn encodeF32ToDtype(allocator: std.mem.Allocator, dtype: OutDtype, src: []const f32) ![]u8 {
    switch (dtype) {
        .f32 => {
            const out = try allocator.alloc(u8, src.len * 4);
            @memcpy(out, std.mem.sliceAsBytes(src));
            return out;
        },
        .bf16 => {
            const out = try allocator.alloc(u8, src.len * 2);
            for (src, 0..) |v, i| std.mem.writeInt(u16, out[i * 2 ..][0..2], pack.bf16FromF32(v), .little);
            return out;
        },
        .f16 => {
            const out = try allocator.alloc(u8, src.len * 2);
            for (src, 0..) |v, i| std.mem.writeInt(u16, out[i * 2 ..][0..2], format.f32ToF16Bits(v), .little);
            return out;
        },
    }
}

fn outDtypeTag(dt: OutDtype) []const u8 {
    return switch (dt) {
        .bf16 => "BF16",
        .f16 => "F16",
        .f32 => "F32",
    };
}

/// Loads one 2D slice of `src` (`d0 x d1`) into zero-padded `[pad_in, pad_out]` f32 buffer.
/// When `transpose` is true, `src` is `[orig_out, orig_in]`; otherwise `[orig_in, orig_out]`.
fn loadPaddedMatrix(dst: []f32, src: []const f32, orig_in: usize, orig_out: usize, pad_in: usize, pad_out: usize, transpose: bool) void {
    _ = pad_in;
    @memset(dst, 0);
    if (transpose) {
        for (0..orig_out) |o| {
            const row = src[o * orig_in ..][0..orig_in];
            for (0..orig_in) |i| dst[i * pad_out + o] = row[i];
        }
    } else {
        for (0..orig_in) |i| {
            @memcpy(dst[i * pad_out ..][0..orig_out], src[i * orig_out ..][0..orig_out]);
        }
    }
}

/// Unpads `[pad_in, pad_out]` f32 matrix back to `orig_shape` (`[orig_out, orig_in]` if `transpose`, else `[orig_in, orig_out]`).
fn unpadMatrix(dst: []f32, src: []const f32, orig_in: usize, orig_out: usize, pad_in: usize, pad_out: usize, transpose: bool) void {
    _ = pad_in;
    if (transpose) {
        for (0..orig_out) |o| {
            const row = dst[o * orig_in ..][0..orig_in];
            for (0..orig_in) |i| row[i] = src[i * pad_out + o];
        }
    } else {
        for (0..orig_in) |i| {
            @memcpy(dst[i * orig_out ..][0..orig_out], src[i * pad_out ..][0..orig_out]);
        }
    }
}

/// Fast data-free (`H = I`) GPU STQ quantization of a padded `[pad_in, pad_out]` matrix.
/// Skips `in x in` Hessian allocation and Cholesky since `H = I` has no input cross-correlation.
pub fn quantizeMatrixIdentity(
    allocator: std.mem.Allocator,
    s: mlx.mlx_stream,
    w_pad: []const f32,
    pad_in: usize,
    pad_out: usize,
    seed: u64,
    name: []const u8,
    rate: format.Rate,
    dec: format.Decode,
    pin_pass: u32,
) !quantize.Quantized {
    const both = try quantize.signs(allocator, seed, name, pad_in + pad_out);
    defer allocator.free(both);
    var reg = try quantize.regularize(allocator, w_pad, pad_in, pad_out, both[0..pad_in], both[pad_in..], .auto, null);
    defer reg.deinit(allocator);

    var gs: [1]f32 = undefined;
    const inners = [_][]const f32{reg.inner};
    try metal_search.globalScaleBatch(allocator, s, null, rate, dec, pin_pass, &inners, pad_in, pad_out, &gs);
    const g = gs[0];
    for (reg.inner) |*v| v.* *= g;

    const it = pad_in / 16;
    const ot = pad_out / 16;
    const n_tiles = it * ot;
    const tiles = try allocator.alloc(f32, n_tiles * encode.tile_len);
    defer allocator.free(tiles);
    for (0..it) |tk| for (0..ot) |tn| {
        const dst = tiles[(tk * ot + tn) * encode.tile_len ..][0..encode.tile_len];
        for (0..16) |r| {
            @memcpy(dst[r * 16 ..][0..16], reg.inner[(tk * 16 + r) * pad_out + tn * 16 ..][0..16]);
        }
    };

    const packed_out = try allocator.alloc(u16, n_tiles * rate.n);
    errdefer allocator.free(packed_out);
    try metal_search.encodeTiles(allocator, s, rate, dec, tiles, packed_out, null, pin_pass);

    const suh = try allocator.alloc(u16, pad_in);
    errdefer allocator.free(suh);
    for (suh, reg.suh) |*o, v| o.* = format.f32ToF16Bits(v / g);

    const svh = try allocator.alloc(u16, pad_out);
    errdefer allocator.free(svh);
    for (svh, reg.svh) |*o, v| o.* = format.f32ToF16Bits(v);

    return .{ .packed_out = packed_out, .suh = suh, .svh = svh, .g = g };
}

/// Calibrated GPU STQ quantization of a padded `[pad_in, pad_out]` matrix with Hessian `[pad_in, pad_in]`.
pub fn quantizeMatrixWithHessian(
    allocator: std.mem.Allocator,
    s: mlx.mlx_stream,
    w_pad: []const f32,
    h_pad: []const f32,
    pad_in: usize,
    pad_out: usize,
    seed: u64,
    name: []const u8,
    rate: format.Rate,
    dec: format.Decode,
    pin_pass: u32,
) !quantize.Quantized {
    const both = try quantize.signs(allocator, seed, name, pad_in + pad_out);
    defer allocator.free(both);
    const jobs = [_]metal_search.TensorJob{.{
        .w = w_pad,
        .h = h_pad,
        .sign_in = both[0..pad_in],
        .sign_out = both[pad_in..],
    }};
    var prepared = try metal_search.prepareBatch(allocator, null, &jobs, pad_in, pad_out, .auto, .f64);
    defer prepared.deinit();
    var res: [1]quantize.Quantized = undefined;
    metal_search.finishBatch(allocator, s, null, &prepared, rate, dec, pin_pass, null, &res, null) catch |e| return @errorCast(e);
    return res[0];
}

fn findHessianEntry(hf: *const OpenedFile, tensor_name: []const u8) !?TensorEntry {
    if (hf.root.get(tensor_name)) |v| return try TensorEntry.parse(tensor_name, v);
    var buf: [512]u8 = undefined;
    if (std.fmt.bufPrint(&buf, "{s}.H", .{tensor_name})) |k| {
        if (hf.root.get(k)) |v| return try TensorEntry.parse(k, v);
    } else |_| {}
    if (std.mem.endsWith(u8, tensor_name, ".weight")) {
        const base = tensor_name[0 .. tensor_name.len - ".weight".len];
        if (hf.root.get(base)) |v| return try TensorEntry.parse(base, v);
        if (std.fmt.bufPrint(&buf, "{s}.H", .{base})) |k| {
            if (hf.root.get(k)) |v| return try TensorEntry.parse(k, v);
        } else |_| {}
    }
    return null;
}

fn loadPaddedHessian(allocator: std.mem.Allocator, hf: *const OpenedFile, en: TensorEntry, orig_in: usize, pad_in: usize) ![]f32 {
    if (en.rank != 2 or en.shape[0] != orig_in or en.shape[1] != orig_in) return error.HessianShapeMismatch;
    const raw = try hf.readBytes(allocator, en);
    defer allocator.free(raw);
    const src = try allocator.alloc(f32, orig_in * orig_in);
    defer allocator.free(src);
    try decodeFloatToF32(en.dtype, raw, src);

    const dst = try allocator.alloc(f32, pad_in * pad_in);
    errdefer allocator.free(dst);
    @memset(dst, 0);
    var diag_sum: f64 = 0;
    for (0..orig_in) |i| {
        @memcpy(dst[i * pad_in ..][0..orig_in], src[i * orig_in ..][0..orig_in]);
        diag_sum += @max(src[i * orig_in + i], 0);
    }
    const pad_diag: f32 = if (diag_sum > 1e-20) @floatCast(diag_sum / @as(f64, @floatFromInt(orig_in))) else 1.0;
    for (orig_in..pad_in) |i| dst[i * pad_in + i] = pad_diag;
    return dst;
}

/// Decodes one STQ matrix (either `pack` or `pair_major`) into `[pad_in, pad_out]` f32.
pub fn decodeMatrix(
    allocator: std.mem.Allocator,
    trellis_raw: []const u16,
    suh: []const u16,
    svh: []const u16,
    pad_in: usize,
    pad_out: usize,
    n: u32,
    dec: format.Decode,
    tile_order: format.TileOrder,
    dst: []f32,
) !void {
    const it = pad_in / 16;
    const ot = pad_out / 16;
    if (tile_order == .pair_major) {
        const unpacked = try allocator.alloc(u16, it * ot * n);
        defer allocator.free(unpacked);
        api.group_layout.tileMajorInverse(u16, unpacked, trellis_raw, it, ot, n);
        try api.linear.decodeDense(allocator, unpacked, suh, svh, pad_in, pad_out, n, dec, dst);
    } else {
        try api.linear.decodeDense(allocator, trellis_raw, suh, svh, pad_in, pad_out, n, dec, dst);
    }
}

fn openParentAndName(io: std.Io, path: []const u8, create_parent: bool) !struct { dir: std.Io.Dir, name: []const u8, close_dir: bool } {
    const cwd = std.Io.Dir.cwd();
    const base = std.fs.path.basename(path);
    const parent = std.fs.path.dirname(path);
    if (parent) |p| {
        if (create_parent) try io_util.makeDirPath(io, p);
        return .{ .dir = try cwd.openDir(io, p, .{}), .name = base, .close_dir = true };
    }
    return .{ .dir = cwd, .name = base, .close_dir = false };
}

fn isDirectory(io: std.Io, path: []const u8) !bool {
    const cwd = std.Io.Dir.cwd();
    var d = cwd.openDir(io, path, .{}) catch |err| switch (err) {
        error.NotDir => return false,
        error.FileNotFound => return error.InputNotFound,
        else => return err,
    };
    d.close(io);
    return true;
}

fn collectSafetensorsInDir(allocator: std.mem.Allocator, io: std.Io, dir: std.Io.Dir) ![][]u8 {
    var files = std.ArrayList([]u8).empty;
    errdefer {
        for (files.items) |f| allocator.free(f);
        files.deinit(allocator);
    }
    var it = dir.iterate();
    while (try it.next(io)) |entry| {
        if (entry.kind != .file) continue;
        if (!std.mem.endsWith(u8, entry.name, ".safetensors")) continue;
        if (std.mem.startsWith(u8, entry.name, ".")) continue;
        const dup = try allocator.dupe(u8, entry.name);
        errdefer allocator.free(dup);
        try files.append(allocator, dup);
    }
    std.mem.sortUnstable([]u8, files.items, {}, struct {
        fn lt(_: void, a: []u8, b: []u8) bool {
            return std.mem.lessThan(u8, a, b);
        }
    }.lt);
    return files.toOwnedSlice(allocator);
}

fn quantizeOneFile(
    allocator: std.mem.Allocator,
    io: std.Io,
    s: mlx.mlx_stream,
    in_file: []const u8,
    out_dir: std.Io.Dir,
    out_name: []const u8,
    hf_opt: ?*const OpenedFile,
    opts: Options,
    summary: *Summary,
    report: ?ReportFn,
    report_ctx: ?*anyopaque,
) !void {
    var src = try OpenedFile.open(allocator, in_file);
    defer src.close();
    const entries = try src.collectEntries(allocator);
    defer allocator.free(entries);

    const pm = opts.tile_order == .pair_major;
    var writer = StqShardWriter.init(allocator, out_name, pm);
    defer writer.deinit();

    var stq_meta = std.ArrayList(u8).empty;
    defer stq_meta.deinit(allocator);
    try stq_meta.append(allocator, '{');
    var stq_count: usize = 0;

    const table_name: []const u8 = if (opts.dec.table) |tid| codebook_tables.tables[tid].name else "";
    const table_digest: []const u8 = if (opts.dec.table) |tid| codebook_tables.tables[tid].digest else "";
    const trellis_suffix = if (pm) ".trellis_pm" else ".trellis";

    for (entries) |en| {
        const raw = try src.readBytes(allocator, en);
        defer allocator.free(raw);
        summary.bytes_before += raw.len;

        if (!shouldQuantize(en.name, en, opts)) {
            try writer.add(en.name, en.dtype, en.dims(), raw, false);
            summary.passthrough += 1;
            summary.bytes_after += raw.len;
            continue;
        }

        const is3d = en.rank == 3;
        const slices: usize = if (is3d) en.shape[0] else 1;
        const d0: usize = if (is3d) en.shape[1] else en.shape[0];
        const d1: usize = if (is3d) en.shape[2] else en.shape[1];
        const orig_out: usize = if (opts.transpose) d0 else d1;
        const orig_in: usize = if (opts.transpose) d1 else d0;
        const pad_in = alignUp(orig_in, format.HAD_DIM);
        const pad_out = alignUp(orig_out, format.HAD_DIM);
        const it = pad_in / 16;
        const ot = pad_out / 16;
        const n = opts.rate.n;

        const elem_count = slices * orig_in * orig_out;
        const full_f32 = try allocator.alloc(f32, elem_count);
        defer allocator.free(full_f32);
        try decodeFloatToF32(en.dtype, raw, full_f32);

        const w_pad = try allocator.alloc(f32, pad_in * pad_out);
        defer allocator.free(w_pad);

        // Optional Hessian lookup (2D only).
        var h_pad: ?[]f32 = null;
        defer if (h_pad) |hp| allocator.free(hp);
        if (!is3d) if (hf_opt) |hf| {
            if (try findHessianEntry(hf, en.name)) |hen| {
                h_pad = try loadPaddedHessian(allocator, hf, hen, orig_in, pad_in);
                summary.hessian_used += 1;
            }
        };

        const per_trellis = it * ot * n;
        const all_trellis = try allocator.alloc(u16, slices * per_trellis);
        defer allocator.free(all_trellis);
        const all_suh = try allocator.alloc(u16, slices * pad_in);
        defer allocator.free(all_suh);
        const all_svh = try allocator.alloc(u16, slices * pad_out);
        defer allocator.free(all_svh);

        for (0..slices) |sl| {
            const slice_f32 = full_f32[sl * orig_in * orig_out ..][0 .. orig_in * orig_out];
            loadPaddedMatrix(w_pad, slice_f32, orig_in, orig_out, pad_in, pad_out, opts.transpose);
            const owned_sname: ?[]u8 = if (is3d) try std.fmt.allocPrint(allocator, "{s}[{d}]", .{ en.name, sl }) else null;
            defer if (owned_sname) |sn| allocator.free(sn);
            const sname = owned_sname orelse en.name;

            var q = if (h_pad) |hp|
                try quantizeMatrixWithHessian(allocator, s, w_pad, hp, pad_in, pad_out, opts.seed, sname, opts.rate, opts.dec, opts.pin_pass)
            else
                try quantizeMatrixIdentity(allocator, s, w_pad, pad_in, pad_out, opts.seed, sname, opts.rate, opts.dec, opts.pin_pass);
            defer q.deinit(allocator);

            const dst_t = all_trellis[sl * per_trellis ..][0..per_trellis];
            if (pm) {
                api.group_layout.tileMajor(u16, dst_t, q.packed_out, it, ot, n);
            } else {
                @memcpy(dst_t, q.packed_out);
            }
            @memcpy(all_suh[sl * pad_in ..][0..pad_in], q.suh);
            @memcpy(all_svh[sl * pad_out ..][0..pad_out], q.svh);
        }

        const t_name = try std.fmt.allocPrint(allocator, "{s}{s}", .{ en.name, trellis_suffix });
        defer allocator.free(t_name);
        const suh_name = try std.fmt.allocPrint(allocator, "{s}.suh", .{en.name});
        defer allocator.free(suh_name);
        const svh_name = try std.fmt.allocPrint(allocator, "{s}.svh", .{en.name});
        defer allocator.free(svh_name);

        if (is3d) {
            if (pm) {
                try writer.add(t_name, "U16", &.{ slices, ot / 2, it, 2, n }, std.mem.sliceAsBytes(all_trellis), true);
            } else {
                try writer.add(t_name, "U16", &.{ slices, it, ot, n }, std.mem.sliceAsBytes(all_trellis), false);
            }
            try writer.add(suh_name, "F16", &.{ slices, pad_in }, std.mem.sliceAsBytes(all_suh), false);
            try writer.add(svh_name, "F16", &.{ slices, pad_out }, std.mem.sliceAsBytes(all_svh), false);
        } else {
            if (pm) {
                try writer.add(t_name, "U16", &.{ ot / 2, it, 2, n }, std.mem.sliceAsBytes(all_trellis), true);
            } else {
                try writer.add(t_name, "U16", &.{ it, ot, n }, std.mem.sliceAsBytes(all_trellis), false);
            }
            try writer.add(suh_name, "F16", &.{pad_in}, std.mem.sliceAsBytes(all_suh), false);
            try writer.add(svh_name, "F16", &.{pad_out}, std.mem.sliceAsBytes(all_svh), false);
        }

        const out_bytes: u64 = std.mem.sliceAsBytes(all_trellis).len + std.mem.sliceAsBytes(all_suh).len + std.mem.sliceAsBytes(all_svh).len;
        summary.bytes_after += out_bytes;
        summary.quantized += 1;

        if (stq_count > 0) try stq_meta.append(allocator, ',');
        try stq_meta.print(allocator, "{f}:{{\"orig_shape\":[", .{std.json.fmt(en.name, .{})});
        for (en.dims(), 0..) |d, di| try stq_meta.print(allocator, "{s}{d}", .{ if (di == 0) "" else ",", d });
        try stq_meta.print(allocator, "],\"padded_in\":{d},\"padded_out\":{d},\"n\":{d},\"codebook\":\"{s}\"", .{ pad_in, pad_out, n, @tagName(opts.dec.codebook) });
        if (table_name.len > 0) try stq_meta.print(allocator, ",\"table\":\"{s}\"", .{table_name});
        try stq_meta.print(allocator, ",\"window\":{d},\"tile_order\":\"{s}\",\"transposed\":{s}}}", .{
            opts.dec.window.bits(),
            if (pm) "pair_major" else "pack",
            if (opts.transpose) "true" else "false",
        });
        stq_count += 1;

        if (report) |rep| {
            var line_buf: [512]u8 = undefined;
            const line = std.fmt.bufPrint(&line_buf, "{s}: {d}x{d}{s} -> {s} ({s}, {d:.2}x)", .{
                en.name,
                orig_out,
                orig_in,
                if (is3d) " (3D)" else "",
                if (h_pad != null) "LDLQ(H)" else "H=I",
                if (pm) "pair_major" else "pack",
                @as(f64, @floatFromInt(raw.len)) / @as(f64, @floatFromInt(@max(out_bytes, 1))),
            }) catch "";
            if (line.len > 0) rep(report_ctx, line);
        }
    }
    try stq_meta.append(allocator, '}');

    var k_buf: [16]u8 = undefined;
    var win_buf: [8]u8 = undefined;
    const k_str = opts.rate.kText(&k_buf);
    const win_str = try std.fmt.bufPrint(&win_buf, "{d}", .{opts.dec.window.bits()});

    var meta_pairs = std.ArrayList([2][]const u8).empty;
    defer meta_pairs.deinit(allocator);
    try meta_pairs.append(allocator, .{ "format", shard_mod.formatName(opts.dec.codebook) });
    try meta_pairs.append(allocator, .{ "stq_version", stq_version });
    try meta_pairs.append(allocator, .{ "codebook", @tagName(opts.dec.codebook) });
    if (table_name.len > 0) try meta_pairs.append(allocator, .{ "codebook_table", table_name });
    if (table_digest.len > 0) try meta_pairs.append(allocator, .{ "codebook_digest", table_digest });
    try meta_pairs.append(allocator, .{ "window", win_str });
    try meta_pairs.append(allocator, .{ "k", k_str });
    try meta_pairs.append(allocator, .{ "tile_order", if (pm) "pair_major" else "pack" });
    try meta_pairs.append(allocator, .{ "encoder", opts.version });
    try meta_pairs.append(allocator, .{ "stq_tensors", stq_meta.items });

    // Preserve non-STQ metadata keys from source shard.
    if (src.root.get("__metadata__")) |mv| if (mv == .object) {
        var mit = mv.object.iterator();
        while (mit.next()) |kv| {
            if (kv.value_ptr.* != .string) continue;
            var dup = false;
            for (meta_pairs.items) |existing| if (std.mem.eql(u8, existing[0], kv.key_ptr.*)) {
                dup = true;
                break;
            };
            if (!dup) try meta_pairs.append(allocator, .{ kv.key_ptr.*, kv.value_ptr.string });
        }
    };

    try writer.flush(io, out_dir, out_name, meta_pairs.items);
    summary.shards += 1;
}

fn dequantizeOneFile(
    allocator: std.mem.Allocator,
    io: std.Io,
    in_file: []const u8,
    out_dir: std.Io.Dir,
    out_name: []const u8,
    opts: Options,
    summary: *Summary,
) !void {
    var src = try OpenedFile.open(allocator, in_file);
    defer src.close();
    const stq_json = src.metadataString("stq_tensors") orelse return error.BadStqMetadata;
    const parsed_meta = std.json.parseFromSlice(std.json.Value, allocator, stq_json, .{}) catch return error.BadStqMetadata;
    defer parsed_meta.deinit();
    if (parsed_meta.value != .object) return error.BadStqMetadata;

    var consumed = std.StringHashMap(void).init(allocator);
    defer consumed.deinit();

    var writer = StqShardWriter.init(allocator, out_name, false);
    defer writer.deinit();

    var mit = parsed_meta.value.object.iterator();
    while (mit.next()) |kv| {
        const name = kv.key_ptr.*;
        const meta = try StqTensorMeta.parse(kv.value_ptr.*);
        const dec = try meta.decodeSpec();

        const t_suffix = if (meta.tile_order == .pair_major) ".trellis_pm" else ".trellis";
        const t_key = try std.fmt.allocPrint(allocator, "{s}{s}", .{ name, t_suffix });
        defer allocator.free(t_key);
        const suh_key = try std.fmt.allocPrint(allocator, "{s}.suh", .{name});
        defer allocator.free(suh_key);
        const svh_key = try std.fmt.allocPrint(allocator, "{s}.svh", .{name});
        defer allocator.free(svh_key);

        const t_entry = src.root.getEntry(t_key) orelse return error.MissingStqTensor;
        const suh_entry = src.root.getEntry(suh_key) orelse return error.MissingStqTensor;
        const svh_entry = src.root.getEntry(svh_key) orelse return error.MissingStqTensor;
        const t_en = try TensorEntry.parse(t_entry.key_ptr.*, t_entry.value_ptr.*);
        const suh_en = try TensorEntry.parse(suh_entry.key_ptr.*, suh_entry.value_ptr.*);
        const svh_en = try TensorEntry.parse(svh_entry.key_ptr.*, svh_entry.value_ptr.*);

        try consumed.put(t_entry.key_ptr.*, {});
        try consumed.put(suh_entry.key_ptr.*, {});
        try consumed.put(svh_entry.key_ptr.*, {});

        const t_bytes = try src.readBytes(allocator, t_en);
        defer allocator.free(t_bytes);
        const suh_bytes = try src.readBytes(allocator, suh_en);
        defer allocator.free(suh_bytes);
        const svh_bytes = try src.readBytes(allocator, svh_en);
        defer allocator.free(svh_bytes);
        summary.bytes_before += t_bytes.len + suh_bytes.len + svh_bytes.len;

        if (t_bytes.len % @sizeOf(u16) != 0 or suh_bytes.len % @sizeOf(u16) != 0 or svh_bytes.len % @sizeOf(u16) != 0) {
            return error.ShapeMismatch;
        }
        const t_u16: []const u16 = std.mem.bytesAsSlice(u16, t_bytes);
        const suh_u16: []const u16 = std.mem.bytesAsSlice(u16, suh_bytes);
        const svh_u16: []const u16 = std.mem.bytesAsSlice(u16, svh_bytes);

        const is3d = meta.orig_rank == 3;
        const slices: usize = if (is3d) meta.orig_shape[0] else 1;
        const d0: usize = if (is3d) meta.orig_shape[1] else meta.orig_shape[0];
        const d1: usize = if (is3d) meta.orig_shape[2] else meta.orig_shape[1];
        const orig_out: usize = if (meta.transposed) d0 else d1;
        const orig_in: usize = if (meta.transposed) d1 else d0;
        const tiles_grid = std.math.mul(usize, meta.padded_in / 16, meta.padded_out / 16) catch return error.ShapeMismatch;
        const per_t = std.math.mul(usize, tiles_grid, meta.n) catch return error.ShapeMismatch;
        const total_t = std.math.mul(usize, slices, per_t) catch return error.ShapeMismatch;
        const total_suh = std.math.mul(usize, slices, meta.padded_in) catch return error.ShapeMismatch;
        const total_svh = std.math.mul(usize, slices, meta.padded_out) catch return error.ShapeMismatch;
        if (t_u16.len != total_t or suh_u16.len != total_suh or svh_u16.len != total_svh) {
            return error.ShapeMismatch;
        }

        const pad_elems = std.math.mul(usize, meta.padded_in, meta.padded_out) catch return error.ShapeMismatch;
        const orig_slice_elems = std.math.mul(usize, orig_in, orig_out) catch return error.ShapeMismatch;
        const full_elems = std.math.mul(usize, slices, orig_slice_elems) catch return error.ShapeMismatch;
        const recon_pad = try allocator.alloc(f32, pad_elems);
        defer allocator.free(recon_pad);
        const full_f32 = try allocator.alloc(f32, full_elems);
        defer allocator.free(full_f32);

        for (0..slices) |sl| {
            try decodeMatrix(
                allocator,
                t_u16[sl * per_t ..][0..per_t],
                suh_u16[sl * meta.padded_in ..][0..meta.padded_in],
                svh_u16[sl * meta.padded_out ..][0..meta.padded_out],
                meta.padded_in,
                meta.padded_out,
                meta.n,
                dec,
                meta.tile_order,
                recon_pad,
            );
            unpadMatrix(full_f32[sl * orig_in * orig_out ..][0 .. orig_in * orig_out], recon_pad, orig_in, orig_out, meta.padded_in, meta.padded_out, meta.transposed);
        }

        const out_bytes = try encodeF32ToDtype(allocator, opts.out_dtype, full_f32);
        defer allocator.free(out_bytes);
        try writer.add(name, outDtypeTag(opts.out_dtype), meta.orig_shape[0..meta.orig_rank], out_bytes, false);
        summary.bytes_after += out_bytes.len;
        summary.quantized += 1;
    }

    // Copy non-STQ passthrough tensors, omitting alignment pad tensors.
    const entries = try src.collectEntries(allocator);
    defer allocator.free(entries);
    for (entries) |en| {
        if (consumed.contains(en.name) or std.mem.startsWith(u8, en.name, pad_prefix)) continue;
        const raw = try src.readBytes(allocator, en);
        defer allocator.free(raw);
        try writer.add(en.name, en.dtype, en.dims(), raw, false);
        summary.bytes_before += raw.len;
        summary.bytes_after += raw.len;
        summary.passthrough += 1;
    }

    try writer.flush(io, out_dir, out_name, &.{.{ "dequantized_from", "stq" }});
    summary.shards += 1;
}

fn verifyOneFile(
    allocator: std.mem.Allocator,
    src_file: []const u8,
    stq_file: []const u8,
    sse_total: *f64,
    energy_total: *f64,
    summary: *Summary,
    report: ?ReportFn,
    report_ctx: ?*anyopaque,
) !void {
    var src = try OpenedFile.open(allocator, src_file);
    defer src.close();
    var stq = try OpenedFile.open(allocator, stq_file);
    defer stq.close();

    const stq_json = stq.metadataString("stq_tensors") orelse return error.BadStqMetadata;
    const parsed_meta = std.json.parseFromSlice(std.json.Value, allocator, stq_json, .{}) catch return error.BadStqMetadata;
    defer parsed_meta.deinit();
    if (parsed_meta.value != .object) return error.BadStqMetadata;

    var mit = parsed_meta.value.object.iterator();
    while (mit.next()) |kv| {
        const name = kv.key_ptr.*;
        const meta = try StqTensorMeta.parse(kv.value_ptr.*);
        const dec = try meta.decodeSpec();

        const src_val = src.root.get(name) orelse return error.MissingStqTensor;
        const src_en = try TensorEntry.parse(name, src_val);
        const src_bytes = try src.readBytes(allocator, src_en);
        defer allocator.free(src_bytes);

        const t_suffix = if (meta.tile_order == .pair_major) ".trellis_pm" else ".trellis";
        const t_key = try std.fmt.allocPrint(allocator, "{s}{s}", .{ name, t_suffix });
        defer allocator.free(t_key);
        const suh_key = try std.fmt.allocPrint(allocator, "{s}.suh", .{name});
        defer allocator.free(suh_key);
        const svh_key = try std.fmt.allocPrint(allocator, "{s}.svh", .{name});
        defer allocator.free(svh_key);

        const t_en = try TensorEntry.parse(t_key, stq.root.get(t_key) orelse return error.MissingStqTensor);
        const suh_en = try TensorEntry.parse(suh_key, stq.root.get(suh_key) orelse return error.MissingStqTensor);
        const svh_en = try TensorEntry.parse(svh_key, stq.root.get(svh_key) orelse return error.MissingStqTensor);

        const t_bytes = try stq.readBytes(allocator, t_en);
        defer allocator.free(t_bytes);
        const suh_bytes = try stq.readBytes(allocator, suh_en);
        defer allocator.free(suh_bytes);
        const svh_bytes = try stq.readBytes(allocator, svh_en);
        defer allocator.free(svh_bytes);

        if (t_bytes.len % @sizeOf(u16) != 0 or suh_bytes.len % @sizeOf(u16) != 0 or svh_bytes.len % @sizeOf(u16) != 0) {
            return error.ShapeMismatch;
        }
        const t_u16: []const u16 = std.mem.bytesAsSlice(u16, t_bytes);
        const suh_u16: []const u16 = std.mem.bytesAsSlice(u16, suh_bytes);
        const svh_u16: []const u16 = std.mem.bytesAsSlice(u16, svh_bytes);

        const is3d = meta.orig_rank == 3;
        const slices: usize = if (is3d) meta.orig_shape[0] else 1;
        const d0: usize = if (is3d) meta.orig_shape[1] else meta.orig_shape[0];
        const d1: usize = if (is3d) meta.orig_shape[2] else meta.orig_shape[1];
        const orig_out: usize = if (meta.transposed) d0 else d1;
        const orig_in: usize = if (meta.transposed) d1 else d0;
        const tiles_grid = std.math.mul(usize, meta.padded_in / 16, meta.padded_out / 16) catch return error.ShapeMismatch;
        const per_t = std.math.mul(usize, tiles_grid, meta.n) catch return error.ShapeMismatch;
        const total_t = std.math.mul(usize, slices, per_t) catch return error.ShapeMismatch;
        const total_suh = std.math.mul(usize, slices, meta.padded_in) catch return error.ShapeMismatch;
        const total_svh = std.math.mul(usize, slices, meta.padded_out) catch return error.ShapeMismatch;
        if (t_u16.len != total_t or suh_u16.len != total_suh or svh_u16.len != total_svh) {
            return error.ShapeMismatch;
        }

        const pad_elems = std.math.mul(usize, meta.padded_in, meta.padded_out) catch return error.ShapeMismatch;
        const orig_slice_elems = std.math.mul(usize, orig_in, orig_out) catch return error.ShapeMismatch;
        const full_elems = std.math.mul(usize, slices, orig_slice_elems) catch return error.ShapeMismatch;

        const src_f32 = try allocator.alloc(f32, full_elems);
        defer allocator.free(src_f32);
        try decodeFloatToF32(src_en.dtype, src_bytes, src_f32);

        const recon_pad = try allocator.alloc(f32, pad_elems);
        defer allocator.free(recon_pad);
        const recon_f32 = try allocator.alloc(f32, full_elems);
        defer allocator.free(recon_f32);

        for (0..slices) |sl| {
            try decodeMatrix(
                allocator,
                t_u16[sl * per_t ..][0..per_t],
                suh_u16[sl * meta.padded_in ..][0..meta.padded_in],
                svh_u16[sl * meta.padded_out ..][0..meta.padded_out],
                meta.padded_in,
                meta.padded_out,
                meta.n,
                dec,
                meta.tile_order,
                recon_pad,
            );
            unpadMatrix(recon_f32[sl * orig_in * orig_out ..][0 .. orig_in * orig_out], recon_pad, orig_in, orig_out, meta.padded_in, meta.padded_out, meta.transposed);
        }

        var sse: f64 = 0;
        var energy: f64 = 0;
        var max_abs: f32 = 0;
        for (src_f32, recon_f32) |a, b| {
            const d = a - b;
            sse += @as(f64, d) * @as(f64, d);
            energy += @as(f64, a) * @as(f64, a);
            max_abs = @max(max_abs, @abs(d));
        }
        sse_total.* += sse;
        energy_total.* += energy;
        summary.max_abs_err = @max(summary.max_abs_err, max_abs);
        summary.bytes_before += src_bytes.len;
        const stq_sz: u64 = t_bytes.len + suh_bytes.len + svh_bytes.len;
        summary.bytes_after += stq_sz;
        summary.quantized += 1;

        if (report) |rep| {
            const nmse = if (energy > 0) sse / energy else 0;
            var line_buf: [512]u8 = undefined;
            const line = std.fmt.bufPrint(&line_buf, "{s}: nmse={d:.6} max_err={d:.5} ratio={d:.2}x", .{
                name,
                nmse,
                max_abs,
                @as(f64, @floatFromInt(src_bytes.len)) / @as(f64, @floatFromInt(@max(stq_sz, 1))),
            }) catch "";
            if (line.len > 0) rep(report_ctx, line);
        }
    }
    summary.shards += 1;
}

/// Executes `sushi convert stq` (quantize, dequantize, or verify) on a file or sharded directory.
pub fn run(allocator: std.mem.Allocator, io: std.Io, opts: Options, report: ?ReportFn, report_ctx: ?*anyopaque) !Summary {
    const cwd = std.Io.Dir.cwd();
    const in_is_dir = try isDirectory(io, opts.in_path);

    if (opts.mode != .verify and std.mem.eql(u8, opts.in_path, opts.out_path)) {
        return error.SameInOutPath;
    }

    var summary = Summary{};
    var hf_storage: ?OpenedFile = null;
    defer if (hf_storage) |*hf| hf.close();
    if (opts.mode == .quantize and opts.hessians_path.len > 0) {
        hf_storage = try OpenedFile.open(allocator, opts.hessians_path);
    }
    const hf_ptr: ?*const OpenedFile = if (hf_storage) |*hf| hf else null;

    if (opts.mode == .verify) {
        const stq_is_dir = try isDirectory(io, opts.stq_path);
        if (in_is_dir != stq_is_dir) return error.ShapeMismatch;
        var sse_total: f64 = 0;
        var energy_total: f64 = 0;
        if (in_is_dir) {
            var in_dir = try cwd.openDir(io, opts.in_path, .{ .iterate = true });
            defer in_dir.close(io);
            const files = try collectSafetensorsInDir(allocator, io, in_dir);
            defer {
                for (files) |f| allocator.free(f);
                allocator.free(files);
            }
            if (files.len == 0) return error.InputDirEmpty;
            for (files) |fname| {
                const sf = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ opts.in_path, fname });
                defer allocator.free(sf);
                const qf = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ opts.stq_path, fname });
                defer allocator.free(qf);
                try verifyOneFile(allocator, sf, qf, &sse_total, &energy_total, &summary, report, report_ctx);
            }
        } else {
            try verifyOneFile(allocator, opts.in_path, opts.stq_path, &sse_total, &energy_total, &summary, report, report_ctx);
        }
        summary.weighted_nmse = if (energy_total > 0) sse_total / energy_total else 0;
        return summary;
    }

    const s = if (opts.mode == .quantize) mlx.gpuStream() else undefined;

    if (!in_is_dir) {
        var target = try openParentAndName(io, opts.out_path, true);
        defer if (target.close_dir) target.dir.close(io);
        if (target.dir.statFile(io, target.name, .{})) |_| return error.OutputExists else |_| {}
        if (opts.mode == .quantize) {
            try quantizeOneFile(allocator, io, s, opts.in_path, target.dir, target.name, hf_ptr, opts, &summary, report, report_ctx);
        } else {
            try dequantizeOneFile(allocator, io, opts.in_path, target.dir, target.name, opts, &summary);
        }
        return summary;
    }

    // Sharded directory mode.
    var in_dir = try cwd.openDir(io, opts.in_path, .{ .iterate = true });
    defer in_dir.close(io);
    const files = try collectSafetensorsInDir(allocator, io, in_dir);
    defer {
        for (files) |f| allocator.free(f);
        allocator.free(files);
    }
    if (files.len == 0) return error.InputDirEmpty;

    try io_util.makeDirPath(io, opts.out_path);
    var out_dir = try cwd.openDir(io, opts.out_path, .{ .iterate = true });
    defer out_dir.close(io);
    {
        var it = out_dir.iterate();
        if (try it.next(io) != null) return error.OutputExists;
    }

    var index_entries = std.ArrayList(pack.IndexEntry).empty;
    defer {
        for (index_entries.items) |e| {
            allocator.free(e.tensor);
            allocator.free(e.file);
        }
        index_entries.deinit(allocator);
    }
    var total_size: u64 = 0;

    for (files) |fname| {
        const in_file = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ opts.in_path, fname });
        defer allocator.free(in_file);
        if (opts.mode == .quantize) {
            try quantizeOneFile(allocator, io, s, in_file, out_dir, fname, hf_ptr, opts, &summary, report, report_ctx);
        } else {
            try dequantizeOneFile(allocator, io, in_file, out_dir, fname, opts, &summary);
        }
        const out_file_z = try std.fmt.allocPrintSentinel(allocator, "{s}/{s}", .{ opts.out_path, fname }, 0);
        defer allocator.free(out_file_z);
        total_size += try pack.appendShardEntries(allocator, out_file_z, fname, &index_entries);
        try pack.appendPadEntries(allocator, out_file_z, fname, &index_entries);
    }

    // Write fresh model.safetensors.index.json when multiple shards or source had an index.
    const had_index = if (in_dir.statFile(io, "model.safetensors.index.json", .{})) |_| true else |_| false;
    if (files.len > 1 or had_index) {
        const idx_json = try pack.buildIndex(allocator, index_entries.items, total_size);
        defer allocator.free(idx_json);
        try shard_mod.writeAtomicSynced(io, out_dir, "model.safetensors.index.json", idx_json);
    }
    return summary;
}

// ── Tests ───────────────────────────────────────────────────────────────────

test "stq_tensor: globMatch handles wildcards and exact matches" {
    const t = std.testing;
    try t.expect(globMatch("*.weight", "layers.0.mlp.down_proj.weight"));
    try t.expect(!globMatch("*.weight", "layers.0.mlp.down_proj.bias"));
    try t.expect(globMatch("layers.*.mlp.*", "layers.12.mlp.gate_proj.weight"));
    try t.expect(globMatch("a?c", "abc"));
    try t.expect(!globMatch("a?c", "abbc"));
    try t.expect(globMatch("*", ""));
}

test "stq_tensor: quantize (pair_major + pack), verify, and dequantize round-trip on non-128 and 3D tensors" {
    const t = std.testing;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();

    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const tmp_abs = path_buf[0..try tmp.dir.realPath(io, &path_buf)];

    // Build a source safetensors with:
    //  1. 2D BF16 non-multiple-of-128 weight [140, 200] (PyTorch [out, in])
    //  2. 3D F16 batched weight [2, 128, 128]
    //  3. 1D F32 norm [140] (must pass through untouched)
    var prng = std.Random.DefaultPrng.init(0x57C01234);
    const rnd = prng.random();

    const w2_f32 = try t.allocator.alloc(f32, 140 * 200);
    defer t.allocator.free(w2_f32);
    for (w2_f32) |*v| v.* = rnd.floatNorm(f32) * 0.04;
    const w2_bf16 = try encodeF32ToDtype(t.allocator, .bf16, w2_f32);
    defer t.allocator.free(w2_bf16);

    const w3_f32 = try t.allocator.alloc(f32, 2 * 128 * 128);
    defer t.allocator.free(w3_f32);
    for (w3_f32) |*v| v.* = rnd.floatNorm(f32) * 0.05;
    const w3_f16 = try encodeF32ToDtype(t.allocator, .f16, w3_f32);
    defer t.allocator.free(w3_f16);

    const norm_f32 = try t.allocator.alloc(f32, 140);
    defer t.allocator.free(norm_f32);
    for (norm_f32, 0..) |*v, i| v.* = 1.0 + @as(f32, @floatFromInt(i)) * 0.01;

    {
        var sw = StqShardWriter.init(t.allocator, "src.safetensors", false);
        defer sw.deinit();
        try sw.add("proj.weight", "BF16", &.{ 140, 200 }, w2_bf16, false);
        try sw.add("experts.weight", "F16", &.{ 2, 128, 128 }, w3_f16, false);
        try sw.add("norm.weight", "F32", &.{140}, std.mem.sliceAsBytes(norm_f32), false);
        try sw.flush(io, tmp.dir, "src.safetensors", &.{});
    }

    const src_path = try std.fmt.allocPrint(t.allocator, "{s}/src.safetensors", .{tmp_abs});
    defer t.allocator.free(src_path);

    const spec1_tid = codebook_tables.indexOf("spec1-w16");
    const pair1_tid = codebook_tables.indexOf("pair1-w16-v1");

    const cases = [_]struct {
        tag: []const u8,
        dec: format.Decode,
        rate: format.Rate,
        order: format.TileOrder,
        max_nmse: f64,
    }{
        .{ .tag = "spec1_pm", .dec = .{ .codebook = .spec1, .window = .w16, .table = spec1_tid }, .rate = .{ .n = 64 }, .order = .pair_major, .max_nmse = 0.012 },
        .{ .tag = "pair1_pack", .dec = .{ .codebook = .pair1, .window = .w16, .table = pair1_tid }, .rate = .{ .n = 32 }, .order = .pack, .max_nmse = 0.11 },
    };

    for (cases) |c| {
        const stq_path = try std.fmt.allocPrint(t.allocator, "{s}/{s}.stq.safetensors", .{ tmp_abs, c.tag });
        defer t.allocator.free(stq_path);
        const dq_path = try std.fmt.allocPrint(t.allocator, "{s}/{s}.deq.safetensors", .{ tmp_abs, c.tag });
        defer t.allocator.free(dq_path);

        const qsum = try run(t.allocator, io, .{
            .mode = .quantize,
            .in_path = src_path,
            .out_path = stq_path,
            .rate = c.rate,
            .dec = c.dec,
            .tile_order = c.order,
            .pin_pass = 64,
            .min_numel = 1024,
        }, null, null);
        try t.expectEqual(@as(usize, 2), qsum.quantized);
        try t.expectEqual(@as(usize, 1), qsum.passthrough);
        try t.expect(qsum.bytes_after < qsum.bytes_before);

        // Verify pair_major writes `.trellis_pm` at 16 KiB aligned data offset.
        if (c.order == .pair_major) {
            var opened = try OpenedFile.open(t.allocator, stq_path);
            defer opened.close();
            try t.expectEqualStrings("pair_major", opened.metadataString("tile_order").?);
            try t.expectEqual(@as(u64, 0), (8 + opened.header_len) % page);
            const pm_en = try TensorEntry.parse("proj.weight.trellis_pm", opened.root.get("proj.weight.trellis_pm").?);
            try t.expectEqual(@as(u64, 0), pm_en.start % page);
            try t.expectEqualSlices(usize, &.{ 8, 16, 2, c.rate.n }, pm_en.dims());
        }

        // Verify NMSE is bounded and finite.
        const vsum = try run(t.allocator, io, .{
            .mode = .verify,
            .in_path = src_path,
            .stq_path = stq_path,
        }, null, null);
        try t.expectEqual(@as(usize, 2), vsum.quantized);
        try t.expect(std.math.isFinite(vsum.weighted_nmse) and vsum.weighted_nmse < c.max_nmse);

        // Dequantize back to F32 and check exact shapes + passthrough norm preserved bit-exact.
        const dsum = try run(t.allocator, io, .{
            .mode = .dequantize,
            .in_path = stq_path,
            .out_path = dq_path,
            .out_dtype = .f32,
        }, null, null);
        try t.expectEqual(@as(usize, 2), dsum.quantized);
        try t.expectEqual(@as(usize, 1), dsum.passthrough);

        var dq = try OpenedFile.open(t.allocator, dq_path);
        defer dq.close();
        const p2 = try TensorEntry.parse("proj.weight", dq.root.get("proj.weight").?);
        try t.expectEqualSlices(usize, &.{ 140, 200 }, p2.dims());
        const p3 = try TensorEntry.parse("experts.weight", dq.root.get("experts.weight").?);
        try t.expectEqualSlices(usize, &.{ 2, 128, 128 }, p3.dims());
        const pn = try TensorEntry.parse("norm.weight", dq.root.get("norm.weight").?);
        const pn_bytes = try dq.readBytes(t.allocator, pn);
        defer t.allocator.free(pn_bytes);
        try t.expectEqualSlices(u8, std.mem.sliceAsBytes(norm_f32), pn_bytes);
    }

    // Hessian-calibrated LDLQ path on the non-128 2D tensor [140, 200] (H is [200, 200] F32).
    const h200 = try t.allocator.alloc(f32, 200 * 200);
    defer t.allocator.free(h200);
    @memset(h200, 0);
    for (0..200) |i| h200[i * 200 + i] = 1.0 + @as(f32, @floatFromInt(i % 16)) * 0.25;
    {
        var hw = StqShardWriter.init(t.allocator, "grams.safetensors", false);
        defer hw.deinit();
        try hw.add("proj.H", "F32", &.{ 200, 200 }, std.mem.sliceAsBytes(h200), false);
        try hw.flush(io, tmp.dir, "grams.safetensors", &.{});
    }
    const h_path = try std.fmt.allocPrint(t.allocator, "{s}/grams.safetensors", .{tmp_abs});
    defer t.allocator.free(h_path);
    const stq_h_path = try std.fmt.allocPrint(t.allocator, "{s}/hess_pm.stq.safetensors", .{tmp_abs});
    defer t.allocator.free(stq_h_path);

    const hsum = try run(t.allocator, io, .{
        .mode = .quantize,
        .in_path = src_path,
        .out_path = stq_h_path,
        .hessians_path = h_path,
        .rate = .{ .n = 64 },
        .dec = .{ .codebook = .spec1, .window = .w16, .table = spec1_tid },
        .tile_order = .pair_major,
        .pin_pass = 64,
        .min_numel = 1024,
    }, null, null);
    try t.expectEqual(@as(usize, 2), hsum.quantized);
    try t.expectEqual(@as(usize, 1), hsum.hessian_used);
    const hvsum = try run(t.allocator, io, .{
        .mode = .verify,
        .in_path = src_path,
        .stq_path = stq_h_path,
    }, null, null);
    try t.expect(std.math.isFinite(hvsum.weighted_nmse) and hvsum.weighted_nmse < 0.012);
}

test "R2L-07: StqTensorMeta.parse and decodeSpec reject invalid codebook, table, rate, and overflowing n" {
    const t = std.testing;
    const decode_bad = [_][]const u8{
        // 1. spec1 without table
        \\{"orig_shape":[128,128],"padded_in":128,"padded_out":128,"n":64,"codebook":"spec1","window":16,"tile_order":"pack","transposed":true}
        ,
        // 2. std1 with n=96 (table only covers n=24..64)
        \\{"orig_shape":[128,128],"padded_in":128,"padded_out":128,"n":96,"codebook":"std1","table":"std1","window":15,"tile_order":"pack","transposed":true}
        ,
        // 3. pair1 with n=96 (PAIR1 only covers n=24..64)
        \\{"orig_shape":[128,128],"padded_in":128,"padded_out":128,"n":96,"codebook":"pair1","table":"pair1-w16-v1","window":16,"tile_order":"pack","transposed":true}
        ,
        // 4. spec1 paired with std1 table (codebook mismatch)
        \\{"orig_shape":[128,128],"padded_in":128,"padded_out":128,"n":64,"codebook":"spec1","table":"std1","window":16,"tile_order":"pack","transposed":true}
        ,
        // 5. pair1 with n=16 and no table
        \\{"orig_shape":[128,128],"padded_in":128,"padded_out":128,"n":16,"codebook":"pair1","window":16,"tile_order":"pack","transposed":true}
        ,
        // 6. pair1 table with wrong window (w15 instead of w16)
        \\{"orig_shape":[128,128],"padded_in":128,"padded_out":128,"n":64,"codebook":"pair1","table":"pair1-w16-v1","window":15,"tile_order":"pack","transposed":true}
        ,
    };
    for (decode_bad) |json| {
        const parsed = try std.json.parseFromSlice(std.json.Value, t.allocator, json, .{});
        defer parsed.deinit();
        const meta = try StqTensorMeta.parse(parsed.value);
        try t.expect(if (meta.decodeSpec()) |_| false else |_| true);
    }

    // Overflowing `n` (> maxInt(u32)) must return error.BadStqMetadata instead of @intCast panic.
    const overflow_n =
        \\{"orig_shape":[128,128],"padded_in":128,"padded_out":128,"n":1099511627776,"codebook":"spec1","table":"spec1-w16","window":16,"tile_order":"pack","transposed":true}
    ;
    const parsed_ovf = try std.json.parseFromSlice(std.json.Value, t.allocator, overflow_n, .{});
    defer parsed_ovf.deinit();
    try t.expectError(error.BadStqMetadata, StqTensorMeta.parse(parsed_ovf.value));

    // Odd byte length in decodeFloatToF32 must return ShapeMismatch instead of bytesAsSlice panic.
    var odd_buf align(8) = [_]u8{ 0, 1, 2 };
    var dst_f32: [1]f32 = undefined;
    try t.expectError(error.ShapeMismatch, decodeFloatToF32("BF16", &odd_buf, &dst_f32));
    try t.expectError(error.ShapeMismatch, decodeFloatToF32("F32", &odd_buf, &dst_f32));
}
