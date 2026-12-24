//! Shared STQ pack encoder driver and helpers used by `bento/arch/dsv41.zig`,
//! `bento/arch/qwen4_loop_fold.zig`, `bento/arch/qwen4_trunk.zig`, and `bento/arch/mistral5_stq_pack.zig`:
//! - Shared codec (`trunk_dec`), `Sink`, `Dense`, `quantizeDense`, `Sums`,
//!   capture I/O (`fileMatrix`, `fileSize`, `readWhole`, `hashCaptureFile`, `readRoutes`),
//!   `pairMajorIndex`, `writePackIndex`, router row permutation, and `putQuantObject`.
//! - Shard integrity verification (`validateShardPayload`, `validateShardFile`) ensuring
//!   `--resume` rejects any shard whose on-disk size is shorter than the maximum `data_offsets` end.
const std = @import("std");
const api = @import("sushi_trellis");
const format = api.format;
const codebook_tables = api.codebook_tables;
const sink_mod = @import("../core/sink.zig");
const convert = @import("convert.zig");
const shard = @import("../core/shard.zig");
const pack = @import("../core/pack.zig");
const st = @import("../core/safetensors.zig");
const rate_plan = @import("rate_plan.zig");
const pool_mod = @import("../core/pool.zig");
const codecs_call = @import("../codecs/call.zig");
const encode = codecs_call.encode;
const stages_mod = @import("../core/stages.zig");
const trunk_from = @import("../core/trunk_from.zig");
const quantize = codecs_call.quantize;
const metal_ctx = @import("../core/metal_ctx.zig");
const metal_ops = codecs_call.metal_ops;
const metal_search = codecs_call.metal_search;
const gpu_factor = codecs_call.gpu_factor;
const expectError = @import("../core/test_expect.zig").expectError;

/// The seed the expert converter's signs use (`convert.Policy.seed`).
pub const sign_seed: u64 = 0x5eed_e3c0_de00_0001;

pub const trunk_dec = format.Decode{ .codebook = .spec1, .window = .w15, .table = codebook_tables.indexOf("spec1-w15") };

pub const Sink = sink_mod.Sink;

pub fn say(sink: ?Sink, comptime fmt: []const u8, args: anytype) void {
    const s = sink orelse return;
    var buf: [512]u8 = undefined;
    s.write(s.ctx, std.fmt.bufPrint(&buf, fmt, args) catch return);
}

pub fn secondsBetween(from: std.Io.Timestamp, to: std.Io.Timestamp) f64 {
    return @as(f64, @floatFromInt(from.durationTo(to).nanoseconds)) / 1e9;
}

pub const globals_file = "model-globals.safetensors";

pub fn layerExpertsFile(buf: []u8, layer: u32) ![]const u8 {
    return std.fmt.bufPrint(buf, "model-layer-{d:0>2}.safetensors", .{layer});
}

pub fn layerTrunkFile(buf: []u8, layer: u32) ![]const u8 {
    return std.fmt.bufPrint(buf, "model-trunk-{d:0>2}.safetensors", .{layer});
}

pub fn exists(io: std.Io, dir: std.Io.Dir, name: []const u8) bool {
    _ = dir.statFile(io, name, .{}) catch return false;
    return true;
}

pub fn uniformClasses(a: std.mem.Allocator, experts: usize, rate: format.Rate) ![]convert.Class {
    const ids = try a.alloc(u32, experts);
    errdefer a.free(ids);
    for (ids, 0..) |*v, e| v.* = @intCast(e);
    const out = try a.alloc(convert.Class, 1);
    out[0] = .{ .gate_up = rate, .down = rate, .ids = ids };
    return out;
}

pub fn freeClasses(a: std.mem.Allocator, classes: []convert.Class) void {
    for (classes) |c| a.free(c.ids);
    a.free(classes);
}

/// Validates a rate plan against the expected layer count and expert codec searchability.
pub fn validatePlan(plan: *const rate_plan.Plan, expected_layers: usize, dec: format.Decode) !void {
    if (plan.layers.len != expected_layers) return error.RateUnsupported;
    for (plan.layers) |cl| if (cl) |classes| for (classes) |c| for ([2]format.Rate{ c.gate_up, c.down }) |r| {
        if (!encode.searchable(dec, r)) return error.RateUnsupported;
    };
}

/// Reorders the leading axis rows of `raw` according to `perm` (`out[i] = raw[perm[i]]`).
pub fn permuteRows(a: std.mem.Allocator, raw: []const u8, shape0: usize, perm: []const u32) ![]u8 {
    if (shape0 != perm.len or perm.len == 0 or raw.len % perm.len != 0) return error.RouterShape;
    const row = raw.len / perm.len;
    const out = try a.alloc(u8, raw.len);
    for (perm, 0..) |p, i| {
        if (p >= perm.len) {
            a.free(out);
            return error.RouterShape;
        }
        @memcpy(out[i * row ..][0..row], raw[p * row ..][0..row]);
    }
    return out;
}

// ── capture file & Gram I/O ──────────────────────────────────────────────────────────────────────────

/// A file's bytes as a zero-copy GPU matrix `[rows, cols]` via `mmap` -> `metal.Device.wrap`.
pub fn fileMatrix(a: std.mem.Allocator, path: []const u8, rows: usize, cols: usize, dtype: metal_ops.DType) !metal_ops.MappedMatrix {
    const ctx = try metal_ctx.default();
    return metal_ops.mapFile(a, ctx, path, rows, cols, dtype) catch |err| switch (err) {
        error.OpsFileMissing => error.CaptureFileMissing,
        error.OpsFileShort => error.CaptureRowsMismatch,
        else => err,
    };
}

pub fn fileSize(a: std.mem.Allocator, path: []const u8) !u64 {
    const z = try a.dupeSentinel(u8, path, 0);
    defer a.free(z);
    const fd = std.c.open(z.ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
    if (fd < 0) return error.CaptureFileMissing;
    defer _ = std.c.close(fd);
    var s: std.c.Stat = undefined;
    if (std.c.fstat(fd, &s) != 0) return error.CaptureFileMissing;
    return @intCast(s.size);
}

pub fn readWhole(a: std.mem.Allocator, io: std.Io, path: []const u8) ![]u8 {
    const len = try fileSize(a, path);
    const buf = try a.alloc(u8, len);
    errdefer a.free(buf);
    var f = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer f.close(io);
    try pack.readAllChunked(f, io, buf, 0, pack.read_chunk);
    return buf;
}

/// Streams `dir/name` into `h`, length-prefixing both the filename and byte length so files >2 GiB
/// hash safely without loading into RAM or colliding across file boundaries.
pub fn hashCaptureFile(io: std.Io, dir: std.Io.Dir, name: []const u8, h: *std.crypto.hash.sha2.Sha256, chunk: []u8) !void {
    var f = dir.openFile(io, name, .{}) catch |err| return if (err == error.FileNotFound) error.CaptureFileMissing else err;
    defer f.close(io);
    const size = (try f.stat(io)).size;
    var hdr: [8]u8 = undefined;
    std.mem.writeInt(u64, &hdr, name.len, .little);
    h.update(&hdr);
    h.update(name);
    std.mem.writeInt(u64, &hdr, size, .little);
    h.update(&hdr);
    var off: u64 = 0;
    while (off < size) {
        const n: usize = @intCast(@min(chunk.len, size - off));
        const got = try f.readPositionalAll(io, chunk[0..n], off);
        if (got != n) return error.UnexpectedEndOfFile;
        h.update(chunk[0..got]);
        off += got;
    }
}

/// Routed ids `[tokens * top_k]` from a `route-*.u16` file.
pub fn readRoutes(a: std.mem.Allocator, io: std.Io, path: []const u8, experts: usize) ![]i32 {
    const raw = try readWhole(a, io, path);
    defer a.free(raw);
    if (raw.len % 2 != 0) return error.CaptureRowsMismatch;
    const ids = try a.alloc(i32, raw.len / 2);
    errdefer a.free(ids);
    for (ids, 0..) |*o, i| {
        const v = std.mem.readInt(u16, raw[i * 2 ..][0..2], .little);
        if (v >= experts) return error.CaptureRouteOutOfRange;
        o.* = v;
    }
    return ids;
}

pub const Sums = struct {
    raw: []u8,
    file: st.File,

    pub fn open(a: std.mem.Allocator, io: std.Io, path: []const u8) !Sums {
        const raw = try readWhole(a, io, path);
        errdefer a.free(raw);
        return .{ .raw = raw, .file = try st.parse(a, raw) };
    }

    pub fn deinit(self: *Sums, a: std.mem.Allocator) void {
        self.file.deinit(a);
        a.free(self.raw);
    }

    /// `name`'s sum (f32, `expected_floats` elements) and its row count, or null when the capture holds none.
    pub fn get(self: *const Sums, name: []const u8, expected_floats: usize) error{CaptureSumShape}!?struct { gram: []const f32, rows: u64 } {
        var buf: [192]u8 = undefined;
        const g = self.file.tensors.get(name) orelse return null;
        const r = self.file.tensors.get(std.fmt.bufPrint(&buf, "{s}.rows", .{name}) catch return error.CaptureSumShape) orelse return error.CaptureSumShape;
        const expected_bytes = std.math.mul(usize, expected_floats, @sizeOf(f32)) catch return error.CaptureSumShape;
        if (!std.mem.eql(u8, g.dtype, "F32") or g.bytes.len != expected_bytes) return error.CaptureSumShape;
        if (!std.mem.eql(u8, r.dtype, "I64") or r.bytes.len != @sizeOf(i64)) return error.CaptureSumShape;
        const rows = std.mem.readInt(i64, r.bytes[0..@sizeOf(i64)], .little);
        if (rows < 0) return error.CaptureSumShape;
        if (@intFromPtr(g.bytes.ptr) % @alignOf(f32) != 0) return error.CaptureSumShape;
        return .{ .gram = st.slice(f32, g), .rows = @intCast(rows) };
    }
};

// ── dense trellis bank ───────────────────────────────────────────────────────────────────────────────

pub const Dense = struct {
    trellis: []u16,
    suh: []u16,
    svh: []u16,

    pub fn deinit(self: *Dense, a: std.mem.Allocator) void {
        a.free(self.trellis);
        a.free(self.suh);
        a.free(self.svh);
    }
};

/// One tensor `w` (public `[in, out]`) rounded with input Hessian `h` (identity when null), signs seeded by `name`.
pub fn quantizeDense(a: std.mem.Allocator, pool: *pool_mod.Pool, w: []const f32, h_in: ?[]const f32, in: usize, out: usize, rate: format.Rate, pin_pass: u32, name: []const u8, stages: *stages_mod.Stages) !Dense {
    return quantizeDensePrec(a, pool, w, h_in, in, out, rate, pin_pass, name, stages, .f64);
}

pub fn quantizeDensePrec(a: std.mem.Allocator, pool: *pool_mod.Pool, w: []const f32, h_in: ?[]const f32, in: usize, out: usize, rate: format.Rate, pin_pass: u32, name: []const u8, stages: *stages_mod.Stages, prec: gpu_factor.Precision) !Dense {
    const h = try a.alloc(f32, in * in);
    defer a.free(h);
    if (h_in) |given| {
        if (given.len != h.len) return error.CaptureSumShape;
        @memcpy(h, given);
    } else {
        @memset(h, 0);
        for (0..in) |i| h[i * in + i] = 1;
    }
    const signs = try quantize.signs(a, sign_seed, name, in + out);
    defer a.free(signs);
    const job = [_]metal_search.TensorJob{.{ .w = w, .h = h, .sign_in = signs[0..in], .sign_out = signs[in..] }};
    var prepared = try metal_search.prepareBatch(a, pool, &job, in, out, .auto, prec);
    defer prepared.deinit();
    var result: [1]quantize.Quantized = undefined;
    try metal_search.finishBatch(a, pool, &prepared, rate, trunk_dec, pin_pass, stages, &result, null);
    return .{ .trellis = result[0].packed_out, .suh = result[0].suh, .svh = result[0].svh };
}

// ── shard payload validation & --resume checks ───────────────────────────────────────────────────────

/// Verifies that `file_size` contains the complete payload declared by every tensor's `data_offsets`
/// in `header`. Rejects missing/malformed `data_offsets`, negative/inverted ranges, `u64` overflow,
/// or a truncated payload with `error.TruncatedSafetensors`.
fn validateShardPayloadSize(file_size: u64, header: *const trunk_from.Header) !void {
    const header_end = std.math.add(u64, 8, header.len) catch return error.TruncatedSafetensors;
    if (file_size < header_end) return error.TruncatedSafetensors;
    const payload_len = file_size - header_end;
    var max_end: u64 = 0;
    var it = header.root.iterator();
    while (it.next()) |e| {
        if (std.mem.eql(u8, e.key_ptr.*, "__metadata__")) continue;
        if (e.value_ptr.* != .object) return error.TruncatedSafetensors;
        const offs = e.value_ptr.object.get("data_offsets") orelse return error.TruncatedSafetensors;
        if (offs != .array or offs.array.items.len != 2) return error.TruncatedSafetensors;
        if (offs.array.items[0] != .integer or offs.array.items[1] != .integer) return error.TruncatedSafetensors;
        const lo = offs.array.items[0].integer;
        const hi = offs.array.items[1].integer;
        if (lo < 0 or hi < lo) return error.TruncatedSafetensors;
        const hi_u64: u64 = @intCast(hi);
        if (hi_u64 > payload_len) return error.TruncatedSafetensors;
        max_end = @max(max_end, hi_u64);
    }
    const need_size = std.math.add(u64, header_end, max_end) catch return error.TruncatedSafetensors;
    if (file_size < need_size) return error.TruncatedSafetensors;
}

/// Opens `file` once, validates its 8-byte header length against its on-disk size before allocating,
/// and parses the JSON header object. Returns `null` if absent (`FileNotFound`), propagates
/// `error.OutOfMemory`, and maps truncated/empty/malformed headers to `error.TruncatedSafetensors`.
fn readShardHeader(a: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, file: []const u8) !?struct { header: trunk_from.Header, size: u64 } {
    var f = dir.openFile(io, file, .{}) catch |err| return if (err == error.FileNotFound) null else err;
    defer f.close(io);
    const size = (try f.stat(io)).size;
    if (size < 8) return error.TruncatedSafetensors;
    var len_buf: [8]u8 = undefined;
    if (try f.readPositionalAll(io, &len_buf, 0) != 8) return error.TruncatedSafetensors;
    const len = std.mem.readInt(u64, &len_buf, .little);
    if (len == 0 or len > 1 << 30 or len > size - 8) return error.TruncatedSafetensors;
    const raw = try a.alloc(u8, @intCast(len));
    defer a.free(raw);
    if (try f.readPositionalAll(io, raw, 8) != len) return error.TruncatedSafetensors;
    const parsed = std.json.parseFromSlice(std.json.Value, a, raw, .{}) catch |err|
        return if (err == error.OutOfMemory) err else error.TruncatedSafetensors;
    if (parsed.value != .object) {
        parsed.deinit();
        return error.TruncatedSafetensors;
    }
    return .{ .header = .{ .parsed = parsed, .len = len, .root = parsed.value.object }, .size = size };
}

/// Verifies that the safetensors file on disk contains the complete payload declared by every tensor's
/// `data_offsets` in its parsed `header`. Rejects missing/malformed `data_offsets`, negative/inverted ranges,
/// overflow, or a truncated file with `error.TruncatedSafetensors`.
pub fn validateShardPayload(io: std.Io, dir: std.Io.Dir, file: []const u8, header: *const trunk_from.Header) !void {
    const stat = try dir.statFile(io, file, .{});
    try validateShardPayloadSize(stat.size, header);
}

/// Checks whether `file` exists on disk as a structurally valid, untruncated safetensors shard.
/// Returns `false` if absent (`FileNotFound`), `true` if valid, or propagates truncation/OOM errors.
pub fn validateShardFile(a: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, file: []const u8) !bool {
    var opened = (try readShardHeader(a, io, dir, file)) orelse return false;
    defer opened.header.parsed.deinit();
    try validateShardPayloadSize(opened.size, &opened.header);
    return true;
}

// ── index & config.json helpers ──────────────────────────────────────────────────────────────────────

/// The index of a pack whose routed trellis tensors are `trellis_pm`: tensors in the sorted order of their
/// pack-order names, then every shard's pads in file-name order. This is the text `sushi repack` writes
/// (docs/pack-format.md#repack), kept byte for byte; `total_size` counts the tensors, not the pads.
pub fn pairMajorIndex(a: std.mem.Allocator, entries: []const pack.IndexEntry, pads: []const pack.IndexEntry, total: u64) ![]u8 {
    const order = try a.alloc(usize, entries.len);
    defer a.free(order);
    for (order, 0..) |*o, i| o.* = i;
    const Ctx = struct {
        e: []const pack.IndexEntry,
        fn packName(t: []const u8) []const u8 {
            return if (std.mem.endsWith(u8, t, ".trellis_pm")) t[0 .. t.len - "_pm".len] else t;
        }
        fn lt(c: @This(), x: usize, y: usize) bool {
            return std.mem.lessThan(u8, packName(c.e[x].tensor), packName(c.e[y].tensor));
        }
    };
    std.mem.sortUnstable(usize, order, Ctx{ .e = entries }, Ctx.lt);
    const pad_order = try a.alloc(usize, pads.len);
    defer a.free(pad_order);
    for (pad_order, 0..) |*o, i| o.* = i;
    // Order by file, breaking ties by index to keep each shard's pads in data order.
    std.mem.sortUnstable(usize, pad_order, pads, struct {
        fn lt(p: []const pack.IndexEntry, x: usize, y: usize) bool {
            const ord = std.mem.order(u8, p[x].file, p[y].file);
            return if (ord != .eq) ord == .lt else x < y;
        }
    }.lt);
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(a);
    try out.print(a, "{{\n \"metadata\": {{\"total_size\":{d}}},\n \"weight_map\": {{\n", .{total});
    var n: usize = 0;
    for (order) |i| {
        try out.print(a, "{s}  {f}: {f}", .{ if (n == 0) "" else ",\n", std.json.fmt(entries[i].tensor, .{}), std.json.fmt(entries[i].file, .{}) });
        n += 1;
    }
    for (pad_order) |i| {
        try out.print(a, "{s}  {f}: {f}", .{ if (n == 0) "" else ",\n", std.json.fmt(pads[i].tensor, .{}), std.json.fmt(pads[i].file, .{}) });
        n += 1;
    }
    try out.appendSlice(a, "\n }\n}\n");
    return out.toOwnedSlice(a);
}

/// Scans every `model-*.safetensors` in `out`, combines with optional `extra_entries` (e.g. cloned Engram
/// tables) and `extra_total_bytes`, and atomically writes `model.safetensors.index.json` via `writeAtomicSynced`.
pub fn writePackIndex(
    a: std.mem.Allocator,
    io: std.Io,
    out: std.Io.Dir,
    out_dir: []const u8,
    pair_major: bool,
    extra_entries: []const pack.IndexEntry,
    extra_total_bytes: u64,
) !void {
    var entries = std.ArrayList(pack.IndexEntry).empty;
    defer {
        for (entries.items) |e| {
            a.free(e.tensor);
            a.free(e.file);
        }
        entries.deinit(a);
    }
    var pads = std.ArrayList(pack.IndexEntry).empty;
    defer {
        for (pads.items) |e| {
            a.free(e.tensor);
            a.free(e.file);
        }
        pads.deinit(a);
    }
    var total: u64 = extra_total_bytes;
    var it = out.iterate();
    while (try it.next(io)) |entry| {
        if (entry.kind != .file or !std.mem.startsWith(u8, entry.name, "model-") or !std.mem.endsWith(u8, entry.name, ".safetensors")) continue;
        const z = try std.fmt.allocPrintSentinel(a, "{s}/{s}", .{ out_dir, entry.name }, 0);
        defer a.free(z);
        total += try pack.appendShardEntries(a, z, entry.name, &entries);
        try pack.appendPadEntries(a, z, entry.name, &pads);
    }
    for (extra_entries) |e| {
        const t = try a.dupe(u8, e.tensor);
        errdefer a.free(t);
        const f = try a.dupe(u8, e.file);
        errdefer a.free(f);
        try entries.append(a, .{ .tensor = t, .file = f });
    }
    const body = if (pair_major) try pairMajorIndex(a, entries.items, pads.items, total) else try pack.buildIndex(a, entries.items, total);
    defer a.free(body);
    try shard.writeAtomicSynced(io, out, "model.safetensors.index.json", body);
}

/// Inserts a `{format, k, codebook, window, codebook_table, codebook_digest, ...}` quant metadata section
/// into `root` under `key`.
pub fn putQuantObject(
    ar: std.mem.Allocator,
    root: *std.json.ObjectMap,
    key: []const u8,
    dec: format.Decode,
    k_text: []const u8,
    pair_major: bool,
    extra: []const [2][]const u8,
) !void {
    const spec = pack.expertQuant(dec, k_text, &.{});
    var o = std.json.ObjectMap.empty;
    if (pair_major) try o.put(ar, "tile_order", .{ .string = "pair_major" });
    try o.put(ar, "format", .{ .string = spec.format });
    try o.put(ar, "k", .{ .number_string = spec.k_text });
    try o.put(ar, "codebook", .{ .string = spec.codebook });
    try o.put(ar, "window", spec.window.jsonValue());
    try o.put(ar, "codebook_table", .{ .string = spec.table.? });
    try o.put(ar, "codebook_digest", .{ .string = spec.digest.? });
    for (extra) |kv| try o.put(ar, kv[0], .{ .string = kv[1] });
    try root.put(ar, key, .{ .object = o });
}

// ── unit tests ───────────────────────────────────────────────────────────────────────────────────────

const testing = std.testing;

test "stq_driver: validateShardFile rejects truncated payload shorter than data_offsets" {
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    var sb = pack.ShardBuilder.init(a);
    defer sb.deinit();
    const payload: [64]u8 = @splat(0x5a);
    try sb.add("t.weight", "BF16", &.{ 4, 8 }, &payload);
    try sb.flush(io, tmp.dir, "good.safetensors", &.{});

    try testing.expect(try validateShardFile(a, io, tmp.dir, "good.safetensors"));
    try testing.expect(!try validateShardFile(a, io, tmp.dir, "missing.safetensors"));

    // Chop 1 byte off the tail: header still parses, payload falls short of data_offsets[1].
    const full = try tmp.dir.readFileAlloc(io, "good.safetensors", a, .limited(1 << 20));
    defer a.free(full);
    try tmp.dir.writeFile(io, .{ .sub_path = "trunc.safetensors", .data = full[0 .. full.len - 1] });
    try expectError(error.TruncatedSafetensors, validateShardFile(a, io, tmp.dir, "trunc.safetensors"));

    // Empty/zero-byte shard, short (<8 byte) prefix, zero-length header, oversized header len, and malformed JSON.
    try tmp.dir.writeFile(io, .{ .sub_path = "empty.safetensors", .data = "" });
    try expectError(error.TruncatedSafetensors, validateShardFile(a, io, tmp.dir, "empty.safetensors"));

    try tmp.dir.writeFile(io, .{ .sub_path = "short4.safetensors", .data = "1234" });
    try expectError(error.TruncatedSafetensors, validateShardFile(a, io, tmp.dir, "short4.safetensors"));

    var bogus_hdr: [16]u8 = @splat(0);
    try tmp.dir.writeFile(io, .{ .sub_path = "zero_hlen.safetensors", .data = &bogus_hdr });
    try expectError(error.TruncatedSafetensors, validateShardFile(a, io, tmp.dir, "zero_hlen.safetensors"));

    // Huge header length (500 MiB) on a 16-byte file must reject before allocating.
    std.mem.writeInt(u64, bogus_hdr[0..8], 500 << 20, .little);
    try tmp.dir.writeFile(io, .{ .sub_path = "huge_hlen.safetensors", .data = &bogus_hdr });
    try expectError(error.TruncatedSafetensors, validateShardFile(a, io, tmp.dir, "huge_hlen.safetensors"));

    // u64 overflow in header length (maxInt(u64) - 4).
    std.mem.writeInt(u64, bogus_hdr[0..8], std.math.maxInt(u64) - 4, .little);
    try tmp.dir.writeFile(io, .{ .sub_path = "overflow_hlen.safetensors", .data = &bogus_hdr });
    try expectError(error.TruncatedSafetensors, validateShardFile(a, io, tmp.dir, "overflow_hlen.safetensors"));

    // Malformed JSON header and non-object JSON header.
    const writeRawShard = struct {
        fn call(alloc: std.mem.Allocator, io_arg: std.Io, dir: std.Io.Dir, name: []const u8, hdr_json: []const u8, body: []const u8) !void {
            var buf = std.ArrayList(u8).empty;
            defer buf.deinit(alloc);
            var lb: [8]u8 = undefined;
            std.mem.writeInt(u64, &lb, hdr_json.len, .little);
            try buf.appendSlice(alloc, &lb);
            try buf.appendSlice(alloc, hdr_json);
            try buf.appendSlice(alloc, body);
            try dir.writeFile(io_arg, .{ .sub_path = name, .data = buf.items });
        }
    }.call;

    try writeRawShard(a, io, tmp.dir, "malformed.safetensors", "{not valid json", &payload);
    try expectError(error.TruncatedSafetensors, validateShardFile(a, io, tmp.dir, "malformed.safetensors"));

    try writeRawShard(a, io, tmp.dir, "array_root.safetensors", "[1,2,3]", &payload);
    try expectError(error.TruncatedSafetensors, validateShardFile(a, io, tmp.dir, "array_root.safetensors"));

    // Inverted data_offsets (lo > hi), negative lo, and huge >i64::MAX hi.
    try writeRawShard(a, io, tmp.dir, "inverted.safetensors", "{\"t\":{\"dtype\":\"BF16\",\"shape\":[4],\"data_offsets\":[16,8]}}", &payload);
    try expectError(error.TruncatedSafetensors, validateShardFile(a, io, tmp.dir, "inverted.safetensors"));

    try writeRawShard(a, io, tmp.dir, "negative.safetensors", "{\"t\":{\"dtype\":\"BF16\",\"shape\":[4],\"data_offsets\":[-1,8]}}", &payload);
    try expectError(error.TruncatedSafetensors, validateShardFile(a, io, tmp.dir, "negative.safetensors"));

    try writeRawShard(a, io, tmp.dir, "u64max_hi.safetensors", "{\"t\":{\"dtype\":\"BF16\",\"shape\":[4],\"data_offsets\":[0,18446744073709551615]}}", &payload);
    try expectError(error.TruncatedSafetensors, validateShardFile(a, io, tmp.dir, "u64max_hi.safetensors"));

    // Direct validateShardPayload call with crafted header.len near maxInt(u64) must not overflow 8 + header.len.
    var parsed_good = try std.json.parseFromSlice(std.json.Value, a, "{}", .{});
    defer parsed_good.deinit();
    const crafted = trunk_from.Header{ .parsed = parsed_good, .len = std.math.maxInt(u64) - 4, .root = parsed_good.value.object };
    try expectError(error.TruncatedSafetensors, validateShardPayload(io, tmp.dir, "good.safetensors", &crafted));

    // OOM during header allocation/parse propagates error.OutOfMemory cleanly without leaking fds.
    var failing = testing.FailingAllocator.init(a, .{ .fail_index = 0 });
    try expectError(error.OutOfMemory, validateShardFile(failing.allocator(), io, tmp.dir, "good.safetensors"));
}

test "stq_driver: readRoutes rejects odd-byte truncated files" {
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "odd.u16", .data = &.{ 1, 0, 2 } });
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_path = pbuf[0..try tmp.dir.realPath(io, &pbuf)];
    const full_path = try std.fmt.allocPrint(a, "{s}/odd.u16", .{dir_path});
    defer a.free(full_path);
    try expectError(error.CaptureRowsMismatch, readRoutes(a, io, full_path, 8));
}
