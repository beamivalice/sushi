//! Shared STQ pack encoder driver and helpers used by `encoder/hy4.zig`, `encoder/step5.zig`, and
//! `encoder/dsv41.zig`:
//! - Shared codecs (`trunk_dec`, `default_expert_dec`), `Codes`, `Sink`, `Dense`, `quantizeDense`, `Sums`,
//!   capture I/O (`fileArray`, `fileSize`, `readWhole`, `hashCaptureFile`, `readRoutes`, `rowsFile`),
//!   `pairMajorIndex`, `buildPackIndex`, router row permutation, `putQuantObject`, and synthetic bank generation.
//! - Shard integrity verification (`validateShardPayload`, `validateShardFile`, `resumableShard`) ensuring
//!   `--resume` rejects any shard whose on-disk size is shorter than the maximum `data_offsets` end.
//! - `StqWriter(ArchSpec)`: unified checkpoint-to-STQ writer for architectures with per-layer expert + trunk
//!   shards, synthetic / identity-Hessian / capture modes, batched trunk LDLQ rounding, and atomic synced publish.
const std = @import("std");
const host = @import("mlx_host");
const mlx = host.mlx;
const api = @import("sushi_exl3");
const format = api.format;
const codebook_tables = api.codebook_tables;
const source = @import("source.zig");
const convert = @import("convert.zig");
const shard = @import("shard.zig");
const pack = @import("pack.zig");
const st = @import("safetensors.zig");
const rate_plan = @import("rate_plan.zig");
const pool_mod = @import("pool.zig");
const encode = @import("encode.zig");
const hessians = @import("hessians.zig");
const stages_mod = @import("stages.zig");
const trunk_from = @import("trunk_from.zig");
const quantize = @import("quantize.zig");
const metal_search = @import("metal_search.zig");

const A = mlx.mlx_array;

pub const default_min_rows: u64 = 64;
/// The seed the expert converter's signs use (`convert.Policy.seed`).
pub const sign_seed: u64 = 0x5eed_e3c0_de00_0001;
/// Working memory cap per trunk search batch (`trunkJobBytes` per bank).
pub const trunk_batch_bytes: usize = 24 << 30;

/// One bank's share of a batch: its weight, Hessian and signs here, and `prepareBatch`'s regularized weight,
/// factor and damped Hessian.
pub fn trunkJobBytes(in: usize, out: usize) usize {
    return 4 * (3 * in * in + 2 * in * out + in + out);
}

pub const trunk_dec = format.Decode{ .codebook = .spec1, .window = .w15, .table = codebook_tables.indexOf("spec1-w15") };
pub const default_expert_dec = format.Decode{ .codebook = .pair1, .window = .w16, .table = codebook_tables.indexOf("pair1-w16-v1") };

pub const Codes = enum {
    synthetic,
    identity_hessian,
    capture,

    /// The `hessian` stamp of the pack's banks.
    pub fn hessian(self: Codes) []const u8 {
        return switch (self) {
            .synthetic => "none",
            .identity_hessian => "identity",
            .capture => "capture",
        };
    }
};

pub const Sink = struct {
    ctx: ?*anyopaque = null,
    write: *const fn (?*anyopaque, []const u8) void,
};

pub fn say(sink: ?Sink, comptime fmt: []const u8, args: anytype) void {
    const s = sink orelse return;
    var buf: [512]u8 = undefined;
    s.write(s.ctx, std.fmt.bufPrint(&buf, fmt, args) catch return);
}

pub fn sayStages(sink: ?Sink, label: []const u8, stages: *const stages_mod.Stages) void {
    var buf: [448]u8 = undefined;
    var sw = std.Io.Writer.fixed(&buf);
    stages.write(&sw) catch {};
    say(sink, "{s}: {s}", .{ label, sw.buffered() });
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

pub fn onGrid(shape: []const usize) bool {
    return shape.len == 2 and shape[0] % 128 == 0 and shape[1] % 128 == 0;
}

pub fn exists(io: std.Io, dir: std.Io.Dir, name: []const u8) bool {
    _ = dir.statFile(io, name, .{}) catch return false;
    return true;
}

pub fn fileBytes(io: std.Io, dir: std.Io.Dir, name: []const u8) !u64 {
    const stat = try dir.statFile(io, name, .{});
    return stat.size;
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

/// A file's bytes as a GPU array `[rows, cols]` without a copy where Metal takes the mapping.
pub fn fileArray(a: std.mem.Allocator, path: []const u8, rows: usize, cols: usize, dtype: mlx.mlx_dtype, itemsize: usize) !A {
    const z = try a.dupeSentinel(u8, path, 0);
    defer a.free(z);
    const fd = std.c.open(z.ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
    if (fd < 0) return error.CaptureFileMissing;
    defer _ = std.c.close(fd);
    var pool = host.expert_io.IoPool.init(a, host.expert_io.IoPool.default_workers);
    defer pool.deinit();
    const shape = [_]c_int{ @intCast(rows), @intCast(cols) };
    const t = try host.model_weights.readTensorArray(&pool, fd, 0, rows * cols * itemsize, &shape, dtype);
    return t.array;
}

/// Capture rows read asynchronously on a background thread using pure POSIX I/O (`IoPool.readOne` into
/// `MappedRegion` or a small host buffer), then wrapped into an `mlx_array` on the main thread (`<1 ms`,
/// zero-copy for mapped regions). Keeps all MLX/Metal calls strictly on the main thread.
pub const PrefetchedFile = struct {
    a: std.mem.Allocator,
    rows: usize,
    cols: usize,
    dtype: mlx.mlx_dtype,
    len: usize,
    region: ?*host.model_weights.MappedRegion = null,
    small_host: ?[]u8 = null,

    pub fn read(a: std.mem.Allocator, path: []const u8, rows: usize, cols: usize, dtype: mlx.mlx_dtype, itemsize: usize) !PrefetchedFile {
        const len = rows * cols * itemsize;
        const z = try a.dupeSentinel(u8, path, 0);
        defer a.free(z);
        const fd = std.c.open(z.ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
        if (fd < 0) return error.CaptureFileMissing;
        defer _ = std.c.close(fd);
        var pool = host.expert_io.IoPool.init(a, host.expert_io.IoPool.default_workers);
        defer pool.deinit();
        if (len == 0 or len < host.model_weights.importFloor(mlx.engine.own_weights)) {
            const buf = try a.alloc(u8, @max(len, 1));
            errdefer a.free(buf);
            try pool.readOne(fd, buf[0..len], 0);
            return .{ .a = a, .rows = rows, .cols = cols, .dtype = dtype, .len = len, .small_host = buf };
        }
        const region = try host.model_weights.ownedRegion(len);
        pool.readOne(fd, region.ptr[0..len], 0) catch |err| {
            host.model_weights.destroyRegion(region);
            return err;
        };
        return .{ .a = a, .rows = rows, .cols = cols, .dtype = dtype, .len = len, .region = region };
    }

    pub fn rawBytes(self: *const PrefetchedFile) []const u8 {
        if (self.region) |reg| return reg.ptr[0..self.len];
        if (self.small_host) |buf| return buf[0..self.len];
        return &.{};
    }

    /// Main-thread Metal/MLX wrap; consumes the underlying mapping/buffer on every path.
    pub fn intoArray(self: *PrefetchedFile) !A {
        const shape = [_]c_int{ @intCast(self.rows), @intCast(self.cols) };
        if (self.region) |reg| {
            self.region = null;
            const t = try host.model_weights.wrapFilledRegion(reg, self.len, &shape, self.dtype);
            return t.array;
        }
        if (self.small_host) |buf| {
            defer {
                self.a.free(buf);
                self.small_host = null;
            }
            const t = try host.model_weights.wrapSmallHostBytes(buf, self.len, &shape, self.dtype);
            return t.array;
        }
        return error.CaptureFileMissing;
    }

    pub fn deinit(self: *PrefetchedFile) void {
        if (self.region) |reg| {
            host.model_weights.destroyRegion(reg);
            self.region = null;
        }
        if (self.small_host) |buf| {
            self.a.free(buf);
            self.small_host = null;
        }
    }
};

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

/// A MoE layer's captured rows: `mlp-in-LL.bf16` at the BF16 products, `mlp-in-LL.f32` at the f32 products a
/// lossless teacher runs. Holding both or neither is refused.
pub const RowsFile = struct { path: []const u8, dtype: mlx.mlx_dtype, itemsize: usize };

pub fn rowsFile(a: std.mem.Allocator, buf: []u8, capture_dir: []const u8, layer: usize) !RowsFile {
    const forms = [_]struct { ext: []const u8, dtype: mlx.mlx_dtype, itemsize: usize }{
        .{ .ext = "bf16", .dtype = .bfloat16, .itemsize = 2 },
        .{ .ext = "f32", .dtype = .float32, .itemsize = 4 },
    };
    var found: ?usize = null;
    for (forms, 0..) |f, i| {
        const path = try std.fmt.bufPrint(buf, "{s}/mlp-in-{d:0>2}.{s}", .{ capture_dir, layer, f.ext });
        _ = fileSize(a, path) catch |err| if (err == error.CaptureFileMissing) continue else return err;
        if (found != null) return error.CaptureRowsAmbiguous;
        found = i;
    }
    const f = forms[found orelse return error.CaptureFileMissing];
    return .{ .path = try std.fmt.bufPrint(buf, "{s}/mlp-in-{d:0>2}.{s}", .{ capture_dir, layer, f.ext }), .dtype = f.dtype, .itemsize = f.itemsize };
}

/// Streaming SHA-256 over `trunk-head.safetensors` and every requested layer's capture inputs in ascending
/// layer order (`trunk-LL.safetensors`, plus `route-LL.u16` and `mlp-in-LL.*` on MoE layers).
pub fn captureDigest(a: std.mem.Allocator, io: std.Io, capture_dir: []const u8, layers: []const u32, ctx: anytype, comptime isMoeFn: fn (@TypeOf(ctx), u32) bool) ![32]u8 {
    var dir = try std.Io.Dir.cwd().openDir(io, capture_dir, .{});
    defer dir.close(io);
    const chunk = try a.alloc(u8, 1 << 20);
    defer a.free(chunk);
    const sorted = try a.dupe(u32, layers);
    defer a.free(sorted);
    std.mem.sortUnstable(u32, sorted, {}, std.sort.asc(u32));

    var h = std.crypto.hash.sha2.Sha256.init(.{});
    try hashCaptureFile(io, dir, "trunk-head.safetensors", &h, chunk);
    var nb: [64]u8 = undefined;
    var pb: [std.fs.max_path_bytes]u8 = undefined;
    var prev: ?u32 = null;
    for (sorted) |l| {
        if (prev != null and prev.? == l) continue;
        prev = l;
        try hashCaptureFile(io, dir, try std.fmt.bufPrint(&nb, "trunk-{d:0>2}.safetensors", .{l}), &h, chunk);
        if (isMoeFn(ctx, l)) {
            try hashCaptureFile(io, dir, try std.fmt.bufPrint(&nb, "route-{d:0>2}.u16", .{l}), &h, chunk);
            const rf = try rowsFile(a, &pb, capture_dir, l);
            try hashCaptureFile(io, dir, std.fs.path.basename(rf.path), &h, chunk);
        }
    }
    return h.finalResult();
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

// ── dense trellis bank & synthetic helpers ───────────────────────────────────────────────────────────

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
pub fn quantizeDense(a: std.mem.Allocator, s: mlx.mlx_stream, pool: *pool_mod.Pool, w: []const f32, h_in: ?[]const f32, in: usize, out: usize, rate: format.Rate, pin_pass: u32, name: []const u8, stages: *stages_mod.Stages) !Dense {
    return quantizeDensePrec(a, s, pool, w, h_in, in, out, rate, pin_pass, name, stages, .f64);
}

pub fn quantizeDensePrec(a: std.mem.Allocator, s: mlx.mlx_stream, pool: *pool_mod.Pool, w: []const f32, h_in: ?[]const f32, in: usize, out: usize, rate: format.Rate, pin_pass: u32, name: []const u8, stages: *stages_mod.Stages, prec: @import("gpu_factor.zig").Precision) !Dense {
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
    try metal_search.finishBatch(a, s, pool, &prepared, rate, trunk_dec, pin_pass, stages, &result, null);
    return .{ .trellis = result[0].packed_out, .suh = result[0].suh, .svh = result[0].svh };
}

pub fn tensorSeed(seed: u64, name: []const u8) u64 {
    return std.hash.Wyhash.hash(seed, name);
}

pub fn fillCodes(dst: []u16, seed: u64) void {
    var prng = std.Random.DefaultPrng.init(seed);
    prng.random().bytes(std.mem.sliceAsBytes(dst));
}

/// The RMS of the weights random codes decode to at unit scales: a scale of `rms / codeRms` gives a bank of RMS `rms`.
pub fn codeRms(a: std.mem.Allocator, rate: format.Rate, dec: format.Decode) !f32 {
    const side = 256;
    const trellis = try a.alloc(u16, (side / 16) * (side / 16) * rate.n);
    defer a.free(trellis);
    fillCodes(trellis, 0x5ca1e ^ rate.n);
    var ones: [side]u16 = undefined;
    @memset(&ones, format.f32ToF16Bits(1));
    const w = try a.alloc(u16, side * side);
    defer a.free(w);
    try format.reconstructPublic(a, trellis, &ones, &ones, side, side, rate, dec, w);
    var sum: f64 = 0;
    for (w) |b| {
        const v: f64 = format.f16BitsToF32(b);
        sum += v * v;
    }
    const rms: f32 = @floatCast(@sqrt(sum / @as(f64, @floatFromInt(w.len))));
    if (!(rms > 0) or !std.math.isFinite(rms)) return error.SyntheticCodeRms;
    return rms;
}

pub fn rmsBf16(raw: []const u8) f32 {
    var sum: f64 = 0;
    const n = raw.len / 2;
    for (0..n) |i| {
        const bits = std.mem.readInt(u16, raw[i * 2 ..][0..2], .little);
        const v: f64 = @as(f32, @bitCast(@as(u32, bits) << 16));
        sum += v * v;
    }
    return @floatCast(@sqrt(sum / @as(f64, @floatFromInt(@max(n, 1)))));
}

/// One synthetic bank `[experts, in/16, out/16, n]`: random codes, `suh` the RMS-matching scale, `svh` one.
pub const SynthBank = struct {
    trellis: []u16,
    suh: []u16,
    svh: []u16,

    pub fn init(a: std.mem.Allocator, experts: usize, in: usize, out: usize, rate: format.Rate, scale: f32, seed: u64) !SynthBank {
        const bank = try alloc(a, experts, in, out, rate);
        fillCodes(bank.trellis, seed);
        @memset(bank.suh, format.f32ToF16Bits(scale));
        @memset(bank.svh, format.f32ToF16Bits(1));
        return bank;
    }

    pub fn alloc(a: std.mem.Allocator, experts: usize, in: usize, out: usize, rate: format.Rate) !SynthBank {
        const trellis = try a.alloc(u16, experts * (in / 16) * (out / 16) * rate.n);
        errdefer a.free(trellis);
        const suh = try a.alloc(u16, experts * in);
        errdefer a.free(suh);
        return .{ .trellis = trellis, .suh = suh, .svh = try a.alloc(u16, experts * out) };
    }

    pub fn deinit(self: *SynthBank, a: std.mem.Allocator) void {
        a.free(self.trellis);
        a.free(self.suh);
        a.free(self.svh);
    }
};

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

/// With `resuming`, checks whether `file` was already written by this run's `revision`, matches `want_pair_major`
/// tile order, and contains the full payload declared by every tensor's `data_offsets`.
pub fn resumableShard(a: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, file: []const u8, revision: []const u8, want_pair_major: bool) !bool {
    var opened = (try readShardHeader(a, io, dir, file)) orelse return false;
    defer opened.header.parsed.deinit();
    const md = opened.header.root.get("__metadata__") orelse return error.ResumeRevisionMismatch;
    if (md != .object) return error.ResumeRevisionMismatch;
    const rev = md.object.get("pack_revision") orelse return error.ResumeRevisionMismatch;
    if (rev != .string or !std.mem.eql(u8, rev.string, revision)) return error.ResumeRevisionMismatch;
    const want: ?[]const u8 = if (want_pair_major) "pair_major" else null;
    const have: ?[]const u8 = if (md.object.get("tile_order")) |t| (if (t == .string) t.string else "") else null;
    if ((want == null) != (have == null) or (want != null and !std.mem.eql(u8, want.?, have.?))) return error.ResumeTileOrderMismatch;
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
    // A stable sort by file keeps each shard's pads in data order.
    std.mem.sort(usize, pad_order, pads, struct {
        fn lt(p: []const pack.IndexEntry, x: usize, y: usize) bool {
            return std.mem.lessThan(u8, p[x].file, p[y].file);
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
    try o.put(ar, "window", .{ .integer = spec.window });
    try o.put(ar, "codebook_table", .{ .string = spec.table.? });
    try o.put(ar, "codebook_digest", .{ .string = spec.digest.? });
    for (extra) |kv| try o.put(ar, kv[0], .{ .string = kv[1] });
    try root.put(ar, key, .{ .object = o });
}

/// Updates `h` with the common revision hash fields shared by `hy4` and `step5`.
pub fn hashCommonRevisionPrefix(
    h: *std.crypto.hash.sha2.Sha256,
    version: []const u8,
    rate: format.Rate,
    plan: ?*const rate_plan.Plan,
    seed: u64,
    codes: Codes,
    expert_dec: format.Decode,
    pin_pass: u32,
) void {
    var k_buf: [16]u8 = undefined;
    h.update(version);
    h.update(rate.kText(&k_buf));
    if (plan) |p| h.update(&p.sha256);
    h.update(std.mem.asBytes(&seed));
    h.update(@tagName(codes));
    h.update(@tagName(expert_dec.codebook));
    const win_bits = expert_dec.window.bits();
    h.update(std.mem.asBytes(&win_bits));
    if (expert_dec.table) |tab| {
        h.update(&.{ 1, tab });
    } else {
        h.update(&.{0});
    }
    h.update(std.mem.asBytes(&pin_pass));
}

pub fn finishRevisionId(
    buf: []u8,
    h: *std.crypto.hash.sha2.Sha256,
    codes: Codes,
    source_config: []const u8,
    index: []const u8,
    capture_digest: []const u8,
    min_rows: u64,
) ![]const u8 {
    h.update(source_config);
    h.update(index);
    h.update(capture_digest);
    h.update(std.mem.asBytes(&min_rows));
    const hex = std.fmt.bytesToHex(h.finalResult(), .lower);
    return std.fmt.bufPrint(buf, "{s}-{s}", .{ switch (codes) {
        .synthetic => "synthetic",
        .identity_hessian => "identity",
        .capture => "capture",
    }, hex[0..12] });
}

// ── parameterized STQ writer (Hy4 & Step-5) ──────────────────────────────────────────────────────────

pub const Form = enum {
    trunk_bank,
    routed,
    router,
    engram_table,
    stored,
    skip,
};

pub const TapKind = struct { name: []const u8, layer: ?u32 };

pub const ExpertGeom = struct { experts: usize, in: usize, inter: usize };

/// Validates captured MoE routes/rows and trunk/head Gram sums against the source checkpoint.
pub fn checkCaptureCore(
    a: std.mem.Allocator,
    io: std.Io,
    src: *const source.SafetensorsSource,
    capture_dir: []const u8,
    layers: []const u32,
    head: bool,
    top_k: usize,
    ctx: anytype,
    comptime Hooks: type,
) !void {
    var dir = try std.Io.Dir.cwd().openDir(io, capture_dir, .{});
    defer dir.close(io);
    var pb: [std.fs.max_path_bytes]u8 = undefined;
    var nb: [128]u8 = undefined;
    for (layers) |l| if (Hooks.isMoeLayer(ctx, l)) {
        const in_dim = try Hooks.expertInputDim(src, l);
        const routes = try fileSize(a, try std.fmt.bufPrint(&pb, "{s}/route-{d:0>2}.u16", .{ capture_dir, l }));
        if (routes % (2 * top_k) != 0) return error.CaptureRowsMismatch;
        const rf = try rowsFile(a, &pb, capture_dir, l);
        if (try fileSize(a, rf.path) != routes / (2 * top_k) * in_dim * rf.itemsize) return error.CaptureRowsMismatch;
    };
    for (0..layers.len + @intFromBool(head)) |i| {
        const layer: ?u32 = if (i < layers.len) layers[i] else null;
        const file = if (layer) |l| try std.fmt.bufPrint(&pb, "trunk-{d:0>2}.safetensors", .{l}) else "trunk-head.safetensors";
        var header = trunk_from.readHeader(a, io, dir, file) catch |err| return if (err == error.FileNotFound) error.CaptureSumMissing else err;
        defer header.parsed.deinit();
        var it = src.tensors.iterator();
        while (it.next()) |e| {
            const name = e.key_ptr.*;
            if (!std.mem.endsWith(u8, name, ".weight") or e.value_ptr.shape.len != 2) continue;
            const kind = Hooks.tapKindOf(name[0 .. name.len - ".weight".len]) orelse continue;
            if (!std.meta.eql(kind.layer, layer)) continue;
            const key = if (kind.layer) |l| try std.fmt.bufPrint(&nb, "layers.{d}.{s}", .{ l, kind.name }) else kind.name;
            var rb: [136]u8 = undefined;
            const rows_v = header.root.get(try std.fmt.bufPrint(&rb, "{s}.rows", .{key})) orelse return error.CaptureSumMissing;
            const rows_t = try trunk_from.Tensor.of(a, rows_v);
            defer rows_t.deinit(a);
            if (!std.mem.eql(u8, rows_t.dtype, "I64") or rows_t.hi - rows_t.lo != 8) return error.CaptureSumShape;
            const gram = try trunk_from.Tensor.of(a, header.root.get(key) orelse return error.CaptureSumMissing);
            defer gram.deinit(a);
            const in = e.value_ptr.shape[1];
            if (!std.mem.eql(u8, gram.dtype, "F32") or !std.mem.eql(usize, gram.shape, &.{ in, in })) return error.CaptureSumShape;
        }
    }
}

/// Shared STQ pack writer parameterized by an architecture spec (`Arch`).
/// `Arch` supplies config/options/summary/entry/unit types and pure arch-specific hooks:
/// `formOf`, `unitOf`, `bankRate`, `unitRate`, `tapKindOf`, `allowMissingCaptureLayer`,
/// `expertGeometry`, `readExpert0Rms`, `synthExpertSeed`, `topK`, `swigluLimit`, `onUnitWritten`,
/// `convert_arch`, and `post_silu_clamp`.
pub fn StqWriter(comptime Arch: type) type {
    return struct {
        const Self = @This();

        a: std.mem.Allocator,
        io: std.Io,
        src: *const source.SafetensorsSource,
        out: std.Io.Dir,
        opts: *const Arch.Options,
        entries: std.StringHashMap(Arch.Entry),
        s: mlx.mlx_stream,
        pool: *pool_mod.Pool,
        trunk_code_rms: [format.Rate.max_n + 1]f32 = @splat(0),
        expert_code_rms: [format.Rate.max_n + 1]f32 = @splat(0),
        revision: []const u8,
        summary: *Arch.Summary,
        stages: stages_mod.Stages = .{},
        cfg: *const Arch.Config,
        pair_major: bool,
        rounded: std.StringHashMap(Dense),

        pub fn deinit(self: *Self) void {
            var it = self.rounded.iterator();
            while (it.next()) |e| {
                self.a.free(e.key_ptr.*);
                e.value_ptr.deinit(self.a);
            }
            self.rounded.deinit();
        }

        pub fn metadata(self: *const Self, k_buf: []u8, rate: format.Rate) [9][2][]const u8 {
            return .{
                .{ "format", "stq" },
                .{ "codebook", "spec1" },
                .{ "codebook_table", "spec1-w15" },
                .{ "window", "15" },
                .{ "k", rate.kText(k_buf) },
                .{ "encoder", self.opts.version },
                .{ "synthetic", if (self.opts.codes == .synthetic) "true" else "false" },
                .{ "hessian", self.opts.codes.hessian() },
                .{ "pack_revision", self.revision },
            };
        }

        pub fn unitNames(self: *const Self, unit: Arch.Unit) ![][]const u8 {
            var names = std.ArrayList([]const u8).empty;
            errdefer names.deinit(self.a);
            var it = self.entries.iterator();
            while (it.next()) |e| {
                const f = Arch.formOf(self.cfg, self.opts, e.value_ptr.role, e.key_ptr.*, self.src.tensors.get(e.key_ptr.*).?);
                if (f == .routed or f == .engram_table or f == .skip) continue;
                if (!Arch.unitOf(e.value_ptr.*).eql(unit)) continue;
                try names.append(self.a, e.key_ptr.*);
            }
            std.mem.sortUnstable([]const u8, names.items, {}, struct {
                fn lt(_: void, x: []const u8, y: []const u8) bool {
                    return std.mem.lessThan(u8, x, y);
                }
            }.lt);
            return names.toOwnedSlice(self.a);
        }

        pub fn resumable(self: *const Self, file: []const u8, routed: bool) !bool {
            if (!self.opts.resuming) return false;
            return resumableShard(self.a, self.io, self.out, file, self.revision, routed and self.pair_major);
        }

        pub fn writeUnit(self: *Self, unit: Arch.Unit, file: []const u8, perm: ?[]const u32) !void {
            const names = try self.unitNames(unit);
            defer self.a.free(names);
            var b = pack.ShardBuilder.init(self.a);
            defer b.deinit();
            for (names) |name| {
                const loc = self.src.tensors.get(name).?;
                switch (Arch.formOf(self.cfg, self.opts, self.entries.get(name).?.role, name, loc)) {
                    .trunk_bank => try self.addTrunkBank(&b, name, loc),
                    .router => try self.addRouter(&b, name, loc, perm orelse return error.RouterWithoutExperts),
                    .stored => {
                        const raw = try self.src.readAllAlloc(self.a, name);
                        defer self.a.free(raw);
                        try b.add(name, loc.dtype, loc.shape, raw);
                        self.summary.stored += 1;
                    },
                    .routed, .engram_table, .skip => unreachable,
                }
            }
            self.summary.bytes_written += b.size();
            var k_buf: [16]u8 = undefined;
            const md = self.metadata(&k_buf, Arch.unitRate(self.cfg, self.opts, unit));
            try b.flush(self.io, self.out, file, &md);
            Arch.onUnitWritten(self.cfg, self.summary, unit);
        }

        fn addTrunkBank(self: *Self, b: *pack.ShardBuilder, name: []const u8, loc: source.TensorLoc) !void {
            const out = loc.shape[0];
            const in = loc.shape[1];
            const base = name[0 .. name.len - ".weight".len];
            const role = self.entries.get(name).?.role;
            const rate = Arch.bankRate(self.cfg, role, name, self.opts);
            var bank: SynthBank = undefined;
            switch (self.opts.codes) {
                .synthetic => {
                    const raw = try self.src.readAllAlloc(self.a, name);
                    defer self.a.free(raw);
                    if (self.trunk_code_rms[rate.n] == 0) self.trunk_code_rms[rate.n] = try codeRms(self.a, rate, trunk_dec);
                    bank = try SynthBank.init(self.a, 1, in, out, rate, rmsBf16(raw) / self.trunk_code_rms[rate.n], tensorSeed(self.opts.seed, name));
                },
                .identity_hessian, .capture => {
                    const kv = self.rounded.fetchRemove(base) orelse return error.TrunkBankNotRounded;
                    self.a.free(kv.key);
                    bank = .{ .trellis = kv.value.trellis, .suh = kv.value.suh, .svh = kv.value.svh };
                },
            }
            defer bank.deinit(self.a);
            var nb: [192]u8 = undefined;
            try b.add(try std.fmt.bufPrint(&nb, "{s}.trellis", .{base}), "U16", &.{ in / 16, out / 16, rate.n }, std.mem.sliceAsBytes(bank.trellis));
            try b.add(try std.fmt.bufPrint(&nb, "{s}.suh", .{base}), "F16", &.{in}, std.mem.sliceAsBytes(bank.suh));
            try b.add(try std.fmt.bufPrint(&nb, "{s}.svh", .{base}), "F16", &.{out}, std.mem.sliceAsBytes(bank.svh));
            self.summary.trunk_banks += 1;
        }

        fn trunkHessian(self: *const Self, base: []const u8, h: []f32) !enum { captured, no_capture, untapped, short } {
            if (self.opts.codes != .capture) return .no_capture;
            const kind = Arch.tapKindOf(base) orelse return .untapped;
            const allow_missing = if (kind.layer) |l| Arch.allowMissingCaptureLayer(self.cfg, l) else false;
            var pb: [std.fs.max_path_bytes]u8 = undefined;
            const file = if (kind.layer) |l| try std.fmt.bufPrint(&pb, "trunk-{d:0>2}.safetensors", .{l}) else "trunk-head.safetensors";
            var nb: [96]u8 = undefined;
            const key = if (kind.layer) |l| try std.fmt.bufPrint(&nb, "layers.{d}.{s}", .{ l, kind.name }) else kind.name;
            var dir = try std.Io.Dir.cwd().openDir(self.io, self.opts.capture_dir, .{});
            defer dir.close(self.io);
            var header = trunk_from.readHeader(self.a, self.io, dir, file) catch |err| {
                if (allow_missing and err == error.FileNotFound) return .untapped;
                return err;
            };
            defer header.parsed.deinit();
            var rb: [128]u8 = undefined;
            const rows_v = header.root.get(try std.fmt.bufPrint(&rb, "{s}.rows", .{key})) orelse return if (allow_missing) .untapped else error.CaptureSumMissing;
            const gram_v = header.root.get(key) orelse return if (allow_missing) .untapped else error.CaptureSumMissing;
            const rows_t = try trunk_from.Tensor.of(self.a, rows_v);
            defer rows_t.deinit(self.a);
            const gram_t = try trunk_from.Tensor.of(self.a, gram_v);
            defer gram_t.deinit(self.a);
            if (!std.mem.eql(u8, gram_t.dtype, "F32") or gram_t.hi - gram_t.lo != h.len * 4 or
                !std.mem.eql(u8, rows_t.dtype, "I64") or rows_t.hi - rows_t.lo != 8) return error.CaptureSumShape;
            var f = try dir.openFile(self.io, file, .{});
            defer f.close(self.io);
            const payload_start = std.math.add(u64, 8, header.len) catch return error.TruncatedSafetensors;
            const rows_off = std.math.add(u64, payload_start, rows_t.lo) catch return error.TruncatedSafetensors;
            const gram_off = std.math.add(u64, payload_start, gram_t.lo) catch return error.TruncatedSafetensors;
            var rows_bytes: [8]u8 = undefined;
            if (try f.readPositionalAll(self.io, &rows_bytes, rows_off) != 8) return error.TruncatedSafetensors;
            const rows = std.mem.readInt(i64, &rows_bytes, .little);
            if (rows < 0) return error.CaptureSumShape;
            if (@as(u64, @intCast(rows)) < self.opts.min_rows) return .short;
            if (try f.readPositionalAll(self.io, std.mem.sliceAsBytes(h), gram_off) != h.len * 4) return error.TruncatedSafetensors;
            return .captured;
        }

        pub fn roundTrunk(self: *Self, units: []const Arch.Unit) !void {
            const Job = struct { base: []const u8, in: usize, out: usize, n: u32 };
            var jobs = std.ArrayList(Job).empty;
            defer jobs.deinit(self.a);
            var it = self.entries.iterator();
            while (it.next()) |e| {
                const loc = self.src.tensors.get(e.key_ptr.*).?;
                if (Arch.formOf(self.cfg, self.opts, e.value_ptr.role, e.key_ptr.*, loc) != .trunk_bank) continue;
                const u = Arch.unitOf(e.value_ptr.*);
                var wanted = false;
                for (units) |x| wanted = wanted or x.eql(u);
                if (!wanted) continue;
                const base = e.key_ptr.*[0 .. e.key_ptr.len - ".weight".len];
                try jobs.append(self.a, .{ .base = base, .in = loc.shape[1], .out = loc.shape[0], .n = Arch.bankRate(self.cfg, e.value_ptr.role, e.key_ptr.*, self.opts).n });
            }
            std.mem.sortUnstable(Job, jobs.items, {}, struct {
                fn lt(_: void, x: Job, y: Job) bool {
                    if (x.n != y.n) return x.n < y.n;
                    if (x.in != y.in) return x.in < y.in;
                    if (x.out != y.out) return x.out < y.out;
                    return std.mem.lessThan(u8, x.base, y.base);
                }
            }.lt);
            var i: usize = 0;
            while (i < jobs.items.len) {
                const first = jobs.items[i];
                const cost = trunkJobBytes(first.in, first.out);
                var j = i + 1;
                while (j < jobs.items.len and jobs.items[j].n == first.n and jobs.items[j].in == first.in and jobs.items[j].out == first.out and (j - i + 1) * cost <= trunk_batch_bytes) j += 1;
                const bases = try self.a.alloc([]const u8, j - i);
                defer self.a.free(bases);
                for (bases, jobs.items[i..j]) |*b, job| b.* = job.base;
                try self.roundBatch(bases, first.in, first.out, .{ .n = first.n });
                i = j;
            }
        }

        fn roundBatch(self: *Self, bases: []const []const u8, in: usize, out: usize, rate: format.Rate) !void {
            const n = bases.len;
            const bufs = try self.a.alloc([]f32, 3 * n);
            defer self.a.free(bufs);
            var made: usize = 0;
            defer for (bufs[0..made]) |b| self.a.free(b);
            const jobs = try self.a.alloc(metal_search.TensorJob, n);
            defer self.a.free(jobs);
            for (bases, jobs) |base, *job| {
                const w = try self.a.alloc(f32, in * out);
                bufs[made] = w;
                made += 1;
                const h = try self.a.alloc(f32, in * in);
                bufs[made] = h;
                made += 1;
                const sg = try quantize.signs(self.a, sign_seed, base, in + out);
                bufs[made] = sg;
                made += 1;
                try self.src.readLinearPublic(self.a, base, out, in, w);
                const why = try self.trunkHessian(base, h);
                if (why != .captured) {
                    @memset(h, 0);
                    for (0..in) |r| h[r * in + r] = 1;
                }
                self.summary.untapped_banks += @intFromBool(why == .untapped);
                self.summary.short_banks += @intFromBool(why == .short);
                job.* = .{ .w = w, .h = h, .sign_in = sg[0..in], .sign_out = sg[in..] };
            }
            var prepared = try metal_search.prepareBatch(self.a, self.pool, jobs, in, out, .auto, .f64);
            defer prepared.deinit();
            const results = try self.a.alloc(quantize.Quantized, n);
            defer self.a.free(results);
            try metal_search.finishBatch(self.a, self.s, self.pool, &prepared, rate, trunk_dec, self.opts.pin_pass, &self.stages, results, null);
            var kept: usize = 0;
            errdefer for (results[kept..]) |*r| r.deinit(self.a);
            try self.rounded.ensureUnusedCapacity(@intCast(n));
            for (bases, results) |base, r| {
                const key = try self.a.dupe(u8, base);
                self.rounded.putAssumeCapacity(key, .{ .trellis = r.packed_out, .suh = r.suh, .svh = r.svh });
                kept += 1;
            }
        }

        fn addRouter(self: *Self, b: *pack.ShardBuilder, name: []const u8, loc: source.TensorLoc, perm: []const u32) !void {
            const raw = try self.src.readAllAlloc(self.a, name);
            defer self.a.free(raw);
            const out = try permuteRows(self.a, raw, loc.shape[0], perm);
            defer self.a.free(out);
            try b.add(name, loc.dtype, loc.shape, out);
            self.summary.stored += 1;
        }

        pub fn writeExperts(self: *Self, layer: u32, classes: []const convert.Class, file: []const u8) !void {
            const g = try Arch.expertGeometry(self.src, layer);
            if (self.opts.codes != .synthetic) return self.searchExperts(layer, classes, file, g);

            const rms = try Arch.readExpert0Rms(self.a, self.src, layer, g);
            const dims = [3][2]usize{ .{ g.in, g.inter }, .{ g.in, g.inter }, .{ g.inter, g.in } };
            const roles = [3][]const u8{ "gate", "up", "down" };

            const banks = try self.a.alloc([3]SynthBank, classes.len);
            defer self.a.free(banks);
            var made: usize = 0;
            defer for (banks[0..made]) |*set| for (set) |*bk| bk.deinit(self.a);
            const groups = try self.a.alloc(shard.Group, classes.len);
            defer self.a.free(groups);
            for (classes, 0..) |c, gi| {
                const rates = [3]format.Rate{ c.gate_up, c.gate_up, c.down };
                var p_done: usize = 0;
                errdefer for (banks[gi][0..p_done]) |*bk| bk.deinit(self.a);
                for (0..3) |p| {
                    var sb: [96]u8 = undefined;
                    const seed_name = try Arch.synthExpertSeed(&sb, layer, roles[p], gi);
                    if (self.expert_code_rms[rates[p].n] == 0) self.expert_code_rms[rates[p].n] = try codeRms(self.a, rates[p], self.opts.expert_dec);
                    const scale = rms[p] / self.expert_code_rms[rates[p].n];
                    banks[gi][p] = try SynthBank.init(self.a, c.ids.len, dims[p][0], dims[p][1], rates[p], scale, tensorSeed(self.opts.seed, seed_name));
                    p_done += 1;
                }
                made += 1;
                var gb: [3]shard.Bank = undefined;
                for (&gb, banks[gi], dims) |*o, bk, d| o.* = .{ .experts = c.ids.len, .in_features = d[0], .out_features = d[1], .trellis = bk.trellis, .suh = bk.suh, .svh = bk.svh };
                groups[gi] = .{ .banks = gb, .rates = rates };
            }
            var nest_buf: [48]u8 = undefined;
            const provenance = [_][2][]const u8{
                .{ "encoder", self.opts.version },
                .{ "synthetic", "true" },
                .{ "hessian", self.opts.codes.hessian() },
                .{ "pack_revision", self.revision },
            };
            try shard.writeGroupsNamed(self.a, self.io, self.out, .{ .nest = try std.fmt.bufPrint(&nest_buf, "model.layers.{d}", .{layer}), .file = file, .pair_major = self.pair_major }, groups, self.opts.expert_dec, &provenance);
            for (groups) |gr| for (gr.banks) |bk| {
                self.summary.bytes_written += (bk.trellis.len + bk.suh.len + bk.svh.len) * 2;
            };
            self.summary.expert_layers += 1;
            self.summary.expert_groups += groups.len;
        }

        fn searchExperts(self: *Self, layer: u32, classes: []const convert.Class, file: []const u8, g: ExpertGeom) !void {
            var widest = format.Rate{ .n = 0 };
            for (classes) |c| widest.n = @max(widest.n, @max(c.gate_up.n, c.down.n));
            var tok_buf: [24]u8 = undefined;
            var rows_buf: [24]u8 = undefined;
            var pin_buf: [24]u8 = undefined;
            var nest_buf: [48]u8 = undefined;
            const top_k = Arch.topK(self.cfg);
            const geom = convert.Geometry{ .experts = g.experts, .hidden = g.in, .inter = g.inter };
            var rh: ?hessians.RowsHessians = null;
            var ids: []i32 = &.{};
            defer if (ids.len > 0) self.a.free(ids);
            var x: ?A = null;
            defer if (rh) |*r| r.deinit();
            defer if (x) |arr| {
                _ = mlx.mlx_array_free(arr);
            };
            if (self.opts.codes == .capture) {
                var pb: [2][std.fs.max_path_bytes]u8 = undefined;
                const routes_path = try std.fmt.bufPrint(&pb[0], "{s}/route-{d:0>2}.u16", .{ self.opts.capture_dir, layer });
                const rf = try rowsFile(self.a, &pb[1], self.opts.capture_dir, layer);
                ids = try readRoutes(self.a, self.io, routes_path, g.experts);
                if (top_k == 0 or ids.len % top_k != 0) return error.CaptureRowsMismatch;
                const tokens = ids.len / top_k;
                if (try fileSize(self.a, rf.path) != tokens * g.in * rf.itemsize) return error.CaptureRowsMismatch;
                x = try fileArray(self.a, rf.path, tokens, g.in, rf.dtype, rf.itemsize);
                rh = try hessians.RowsHessians.init(self.a, self.s, self.src, layer, false, geom, x.?, ids, top_k);
                rh.?.arch = Arch.convert_arch;
                rh.?.limit = Arch.swigluLimit(self.cfg, layer);
                rh.?.post_silu_clamp = Arch.post_silu_clamp;
            }
            const provenance = [_][2][]const u8{
                .{ "encoder", self.opts.version },
                .{ "quantizer", "ldlq" },
                .{ "synthetic", "false" },
                .{ "hessian", self.opts.codes.hessian() },
                .{ "calib_tokens", try std.fmt.bufPrint(&tok_buf, "{d}", .{ids.len / top_k}) },
                .{ "hessian_min_rows", try std.fmt.bufPrint(&rows_buf, "{d}", .{self.opts.min_rows}) },
                .{ "pin_pass", try std.fmt.bufPrint(&pin_buf, "{d}", .{self.opts.pin_pass}) },
                .{ "pack_revision", self.revision },
            };
            const stats = try convert.convertQwenLayer(self.a, self.s, self.io, self.out, self.src, layer, false, geom, .{
                .rate = widest,
                .dec = self.opts.expert_dec,
                .min_rows = self.opts.min_rows,
                .batch = self.opts.batch,
                .pin_pass = self.opts.pin_pass,
                .provenance = &provenance,
                .classes = classes,
                .arch = Arch.convert_arch,
                .naming = .{ .nest = try std.fmt.bufPrint(&nest_buf, "model.layers.{d}", .{layer}), .file = file, .pair_major = self.pair_major },
            }, if (rh) |*r| r.hessianSource() else null);
            self.stages.merge(&stats.stages);
            self.summary.short_banks += if (self.opts.codes == .capture) stats.gate_up_identity + stats.down_identity else 0;
            self.summary.bytes_written += try fileBytes(self.io, self.out, file);
            self.summary.expert_layers += 1;
            self.summary.expert_groups += classes.len;
        }

        pub const PendingUnit = struct {
            unit: Arch.Unit,
            file: []const u8,
            perm: ?[]const u32,
        };

        /// Validates every expected shard on disk up front when `opts.resuming` is set, refusing mismatched
        /// revisions, tile orders, truncated payloads, or zero matching shards (`ResumeNothingToResume`)
        /// before any new shard is written.
        pub fn validateResumableShards(self: *const Self, layers: []const u32, extra_files: []const []const u8) !void {
            if (!self.opts.resuming) return;
            var check_buf: [64]u8 = undefined;
            var found_shards: usize = 0;
            for (layers) |layer| {
                if (Arch.isMoeLayer(self.cfg, layer) and try self.resumable(try layerExpertsFile(&check_buf, layer), true)) found_shards += 1;
                if (try self.resumable(try layerTrunkFile(&check_buf, layer), false)) found_shards += 1;
            }
            for (extra_files) |file| {
                if (try self.resumable(file, false)) found_shards += 1;
            }
            if (self.opts.only_layers == null and try self.resumable(globals_file, false)) found_shards += 1;
            if (found_shards == 0) return error.ResumeNothingToResume;
        }

        /// Converts (or resumes) every MoE layer's routed experts in `layers`, populating `perms[i]` with each
        /// MoE layer's router permutation and widening `widest` to the maximum rate across all rate groups.
        pub fn runExperts(self: *Self, layers: []const u32, perms: []?[]u32, widest: *format.Rate, sink: ?Sink) !void {
            const total_layers = Arch.numLayers(self.cfg);
            const num_experts = Arch.numExperts(self.cfg);
            for (layers, perms) |layer, *perm| {
                if (!Arch.isMoeLayer(self.cfg, layer)) continue;
                const t0 = std.Io.Timestamp.now(self.io, .awake);
                var owned: ?[]convert.Class = null;
                defer if (owned) |c| freeClasses(self.a, c);
                const classes: []const convert.Class = (if (self.opts.plan) |p| p.classes(layer) else null) orelse blk: {
                    owned = try uniformClasses(self.a, num_experts, self.opts.rate);
                    break :blk owned.?;
                };
                for (classes) |c| widest.n = @max(widest.n, @max(c.gate_up.n, c.down.n));
                perm.* = try rate_plan.permutation(self.a, classes);
                var eb: [64]u8 = undefined;
                const file = try layerExpertsFile(&eb, layer);
                if (try self.resumable(file, true)) {
                    self.summary.experts_resumed += 1;
                    continue;
                }
                try self.writeExperts(layer, classes, file);
                say(sink, "layer {d}/{d} experts: {d:.1} s", .{ layer + 1, total_layers, secondsBetween(t0, std.Io.Timestamp.now(self.io, .awake)) });
                sayStages(sink, "experts stages", &self.stages);
                self.stages = .{};
            }
        }

        /// Filters `pending` against already-resumed shards, runs batched trunk rounding for non-synthetic runs,
        /// and writes every remaining unit shard.
        pub fn runUnits(self: *Self, pending: *std.ArrayList(PendingUnit), sink: ?Sink) !void {
            var units = std.ArrayList(Arch.Unit).empty;
            defer units.deinit(self.a);
            var kept: usize = 0;
            for (pending.items) |p| {
                if (try self.resumable(p.file, false)) {
                    self.summary.units_resumed += 1;
                    continue;
                }
                try units.append(self.a, p.unit);
                pending.items[kept] = p;
                kept += 1;
            }
            pending.shrinkRetainingCapacity(kept);
            if (self.opts.codes != .synthetic) {
                const t0 = std.Io.Timestamp.now(self.io, .awake);
                try self.roundTrunk(units.items);
                say(sink, "trunk banks: {d:.1} s", .{secondsBetween(t0, std.Io.Timestamp.now(self.io, .awake))});
                sayStages(sink, "trunk stages", &self.stages);
            }
            for (pending.items) |p| try self.writeUnit(p.unit, p.file, p.perm);
        }
    };
}

// ── unit tests ───────────────────────────────────────────────────────────────────────────────────────

const testing = std.testing;

test "stq_driver: validateShardFile and resumableShard reject truncated payload shorter than data_offsets" {
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    var sb = pack.ShardBuilder.init(a);
    defer sb.deinit();
    const payload: [64]u8 = @splat(0x5a);
    try sb.add("t.weight", "BF16", &.{ 4, 8 }, &payload);
    try sb.flush(io, tmp.dir, "good.safetensors", &.{
        .{ "pack_revision", "synthetic-deadbeef1234" },
    });

    try testing.expect(try validateShardFile(a, io, tmp.dir, "good.safetensors"));
    try testing.expect(!try validateShardFile(a, io, tmp.dir, "missing.safetensors"));
    try testing.expect(try resumableShard(a, io, tmp.dir, "good.safetensors", "synthetic-deadbeef1234", false));
    try testing.expectError(error.ResumeRevisionMismatch, resumableShard(a, io, tmp.dir, "good.safetensors", "synthetic-000000000000", false));
    try testing.expectError(error.ResumeTileOrderMismatch, resumableShard(a, io, tmp.dir, "good.safetensors", "synthetic-deadbeef1234", true));

    // Chop 1 byte off the tail: header still parses, payload falls short of data_offsets[1].
    const full = try tmp.dir.readFileAlloc(io, "good.safetensors", a, .limited(1 << 20));
    defer a.free(full);
    try tmp.dir.writeFile(io, .{ .sub_path = "trunc.safetensors", .data = full[0 .. full.len - 1] });
    try testing.expectError(error.TruncatedSafetensors, validateShardFile(a, io, tmp.dir, "trunc.safetensors"));
    try testing.expectError(error.TruncatedSafetensors, resumableShard(a, io, tmp.dir, "trunc.safetensors", "synthetic-deadbeef1234", false));

    // Empty/zero-byte shard, short (<8 byte) prefix, zero-length header, oversized header len, and malformed JSON.
    try tmp.dir.writeFile(io, .{ .sub_path = "empty.safetensors", .data = "" });
    try testing.expectError(error.TruncatedSafetensors, validateShardFile(a, io, tmp.dir, "empty.safetensors"));
    try testing.expectError(error.TruncatedSafetensors, resumableShard(a, io, tmp.dir, "empty.safetensors", "synthetic-deadbeef1234", false));

    try tmp.dir.writeFile(io, .{ .sub_path = "short4.safetensors", .data = "1234" });
    try testing.expectError(error.TruncatedSafetensors, validateShardFile(a, io, tmp.dir, "short4.safetensors"));

    var bogus_hdr: [16]u8 = @splat(0);
    try tmp.dir.writeFile(io, .{ .sub_path = "zero_hlen.safetensors", .data = &bogus_hdr });
    try testing.expectError(error.TruncatedSafetensors, validateShardFile(a, io, tmp.dir, "zero_hlen.safetensors"));

    // Huge header length (500 MiB) on a 16-byte file must reject before allocating.
    std.mem.writeInt(u64, bogus_hdr[0..8], 500 << 20, .little);
    try tmp.dir.writeFile(io, .{ .sub_path = "huge_hlen.safetensors", .data = &bogus_hdr });
    try testing.expectError(error.TruncatedSafetensors, validateShardFile(a, io, tmp.dir, "huge_hlen.safetensors"));

    // u64 overflow in header length (maxInt(u64) - 4).
    std.mem.writeInt(u64, bogus_hdr[0..8], std.math.maxInt(u64) - 4, .little);
    try tmp.dir.writeFile(io, .{ .sub_path = "overflow_hlen.safetensors", .data = &bogus_hdr });
    try testing.expectError(error.TruncatedSafetensors, validateShardFile(a, io, tmp.dir, "overflow_hlen.safetensors"));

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
    try testing.expectError(error.TruncatedSafetensors, validateShardFile(a, io, tmp.dir, "malformed.safetensors"));
    try testing.expectError(error.TruncatedSafetensors, resumableShard(a, io, tmp.dir, "malformed.safetensors", "synthetic-deadbeef1234", false));

    try writeRawShard(a, io, tmp.dir, "array_root.safetensors", "[1,2,3]", &payload);
    try testing.expectError(error.TruncatedSafetensors, validateShardFile(a, io, tmp.dir, "array_root.safetensors"));

    // Inverted data_offsets (lo > hi), negative lo, and huge >i64::MAX hi.
    try writeRawShard(a, io, tmp.dir, "inverted.safetensors", "{\"t\":{\"dtype\":\"BF16\",\"shape\":[4],\"data_offsets\":[16,8]}}", &payload);
    try testing.expectError(error.TruncatedSafetensors, validateShardFile(a, io, tmp.dir, "inverted.safetensors"));

    try writeRawShard(a, io, tmp.dir, "negative.safetensors", "{\"t\":{\"dtype\":\"BF16\",\"shape\":[4],\"data_offsets\":[-1,8]}}", &payload);
    try testing.expectError(error.TruncatedSafetensors, validateShardFile(a, io, tmp.dir, "negative.safetensors"));

    try writeRawShard(a, io, tmp.dir, "u64max_hi.safetensors", "{\"t\":{\"dtype\":\"BF16\",\"shape\":[4],\"data_offsets\":[0,18446744073709551615]}}", &payload);
    try testing.expectError(error.TruncatedSafetensors, validateShardFile(a, io, tmp.dir, "u64max_hi.safetensors"));

    // Direct validateShardPayload call with crafted header.len near maxInt(u64) must not overflow 8 + header.len.
    var parsed_good = try std.json.parseFromSlice(std.json.Value, a, "{}", .{});
    defer parsed_good.deinit();
    const crafted = trunk_from.Header{ .parsed = parsed_good, .len = std.math.maxInt(u64) - 4, .root = parsed_good.value.object };
    try testing.expectError(error.TruncatedSafetensors, validateShardPayload(io, tmp.dir, "good.safetensors", &crafted));

    // OOM during header allocation/parse propagates error.OutOfMemory cleanly without leaking fds.
    var failing = testing.FailingAllocator.init(a, .{ .fail_index = 0 });
    try testing.expectError(error.OutOfMemory, validateShardFile(failing.allocator(), io, tmp.dir, "good.safetensors"));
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
    try testing.expectError(error.CaptureRowsMismatch, readRoutes(a, io, full_path, 8));
}

test "stq_driver: trunkHessian rejects non-I64 rows dtype and negative row counts" {
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_path = pbuf[0..try tmp.dir.realPath(io, &pbuf)];

    const DummyArch = struct {
        pub const Config = struct {};
        pub const Options = struct {
            codes: Codes = .capture,
            capture_dir: []const u8,
            min_rows: u64 = 1,
            seed: u64 = 0,
            expert_dec: format.Decode = default_expert_dec,
            version: []const u8 = "test",
            resuming: bool = false,
            only_layers: ?[]const u32 = null,
            rate: format.Rate = .{ .n = 32 },
            plan: ?*const rate_plan.Plan = null,
            batch: usize = 1,
            pin_pass: u32 = 0,
        };
        pub const Summary = struct {
            stored: usize = 0,
            trunk_banks: usize = 0,
            bytes_written: u64 = 0,
            untapped_banks: usize = 0,
            short_banks: usize = 0,
            expert_layers: usize = 0,
            expert_groups: usize = 0,
            experts_resumed: usize = 0,
            units_resumed: usize = 0,
        };
        pub const Entry = struct { role: u8 = 0 };
        pub const Unit = enum { globals };
        pub const convert_arch = source.Arch.hy_v4_flash;
        pub const post_silu_clamp = false;
        pub fn tapKindOf(_: []const u8) ?TapKind {
            return .{ .name = "head_in", .layer = null };
        }
        pub fn isMoeLayer(_: *const Config, _: u32) bool {
            return false;
        }
        pub fn expertInputDim(_: *const source.SafetensorsSource, _: u32) !usize {
            return 2;
        }
        pub fn allowMissingCaptureLayer(_: *const Config, _: u32) bool {
            return false;
        }
    };
    const W = StqWriter(DummyArch);
    const cfg: DummyArch.Config = .{};
    const opts: DummyArch.Options = .{ .capture_dir = dir_path };
    var summary: DummyArch.Summary = .{};
    var w: W = .{
        .a = a,
        .io = io,
        .s = undefined,
        .src = undefined,
        .cfg = &cfg,
        .opts = &opts,
        .out = tmp.dir,
        .entries = std.StringHashMap(DummyArch.Entry).init(a),
        .pool = undefined,
        .rounded = std.StringHashMap(Dense).init(a),
        .summary = &summary,
        .revision = "test",
        .pair_major = true,
    };
    defer w.entries.deinit();
    defer w.rounded.deinit();

    // 1. Non-I64 `.rows` dtype (F64 with 8 bytes) must be rejected with error.CaptureSumShape (pre-flight and runtime).
    {
        try tmp.dir.createDirPath(io, "src");
        var src_dir = try tmp.dir.openDir(io, "src", .{ .iterate = true });
        defer src_dir.close(io);
        var msb = pack.ShardBuilder.init(a);
        defer msb.deinit();
        const w_bytes: [8]u8 = @splat(0);
        try msb.add("lm_head.weight", "BF16", &.{ 2, 2 }, &w_bytes);
        try msb.flush(io, src_dir, "model.safetensors", &.{});
        var src = try source.SafetensorsSource.open(a, io, src_dir);
        defer src.deinit();

        var sb = pack.ShardBuilder.init(a);
        defer sb.deinit();
        const gram = [_]f32{ 1, 0, 0, 1 };
        const bad_rows: f64 = 10.0;
        try sb.add("head_in", "F32", &.{ 2, 2 }, std.mem.sliceAsBytes(&gram));
        try sb.add("head_in.rows", "F64", &.{1}, std.mem.asBytes(&bad_rows));
        try sb.flush(io, tmp.dir, "trunk-head.safetensors", &.{});
        try testing.expectError(error.CaptureSumShape, checkCaptureCore(a, io, &src, dir_path, &.{}, true, 1, &cfg, DummyArch));
        var h_buf: [4]f32 = undefined;
        try testing.expectError(error.CaptureSumShape, w.trunkHessian("lm_head", &h_buf));
    }

    // 2. Negative I64 `.rows` must be rejected with error.CaptureSumShape (not silently treated as `.short`).
    {
        var sb = pack.ShardBuilder.init(a);
        defer sb.deinit();
        const gram = [_]f32{ 1, 0, 0, 1 };
        const neg_rows: i64 = -5;
        try sb.add("head_in", "F32", &.{ 2, 2 }, std.mem.sliceAsBytes(&gram));
        try sb.add("head_in.rows", "I64", &.{1}, std.mem.asBytes(&neg_rows));
        try sb.flush(io, tmp.dir, "trunk-head.safetensors", &.{});
        var h_buf: [4]f32 = undefined;
        try testing.expectError(error.CaptureSumShape, w.trunkHessian("lm_head", &h_buf));
    }
}

test "stq_driver: synthetic writeExperts frees partial banks when p>0 fails before SynthBank.init" {
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    const DummyArch = struct {
        pub const Config = struct {};
        pub const Options = struct {
            codes: Codes = .synthetic,
            capture_dir: []const u8 = "",
            min_rows: u64 = 1,
            seed: u64 = 1,
            expert_dec: format.Decode = default_expert_dec,
            version: []const u8 = "test",
            resuming: bool = false,
            only_layers: ?[]const u32 = null,
            rate: format.Rate = .{ .n = 32 },
            plan: ?*const rate_plan.Plan = null,
            batch: usize = 1,
            pin_pass: u32 = 0,
        };
        pub const Summary = struct {
            stored: usize = 0,
            trunk_banks: usize = 0,
            bytes_written: u64 = 0,
            untapped_banks: usize = 0,
            short_banks: usize = 0,
            expert_layers: usize = 0,
            expert_groups: usize = 0,
            experts_resumed: usize = 0,
            units_resumed: usize = 0,
        };
        pub const Entry = struct { role: u8 = 0 };
        pub const Unit = enum { globals };
        pub const convert_arch = source.Arch.hy_v4_flash;
        pub const post_silu_clamp = false;
        pub fn expertGeometry(_: *const source.SafetensorsSource, _: u32) !ExpertGeom {
            return .{ .experts = 1, .in = 128, .inter = 128 };
        }
        pub fn readExpert0Rms(_: std.mem.Allocator, _: *const source.SafetensorsSource, _: u32, _: ExpertGeom) ![3]f32 {
            return .{ 0.1, 0.1, 0.1 };
        }
        pub fn topK(_: *const Config) usize {
            return 1;
        }
        pub fn swigluLimit(_: *const Config, _: u32) f32 {
            return 7.0;
        }
        pub fn synthExpertSeed(buf: []u8, layer: u32, role: []const u8, gi: usize) ![]const u8 {
            if (std.mem.eql(u8, role, "down")) return error.NoSpaceLeft;
            return std.fmt.bufPrint(buf, "l{d}.{s}.g{d}", .{ layer, role, gi });
        }
    };
    const W = StqWriter(DummyArch);
    const cfg: DummyArch.Config = .{};
    const opts: DummyArch.Options = .{};
    var summary: DummyArch.Summary = .{};
    var w: W = .{
        .a = a,
        .io = io,
        .s = undefined,
        .src = undefined,
        .cfg = &cfg,
        .opts = &opts,
        .out = tmp.dir,
        .entries = std.StringHashMap(DummyArch.Entry).init(a),
        .pool = undefined,
        .rounded = std.StringHashMap(Dense).init(a),
        .summary = &summary,
        .revision = "test",
        .pair_major = true,
    };
    defer w.entries.deinit();
    defer w.rounded.deinit();

    var ids = [_]u32{0};
    const classes = [_]convert.Class{.{ .gate_up = .{ .n = 32 }, .down = .{ .n = 32 }, .ids = &ids }};
    // p==0 (gate) and p==1 (up) allocate SynthBanks; p==2 (down) fails in synthExpertSeed before SynthBank.init.
    // testing.allocator asserts zero leaked bytes on exit.
    try testing.expectError(error.NoSpaceLeft, w.writeExperts(0, &classes, "unused.safetensors"));
}

test "stq_driver: PrefetchedFile reads exact bytes on background thread and cleans up" {
    const t = std.testing;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();

    var prng = std.Random.DefaultPrng.init(0x2026_beef);
    const payload = try t.allocator.alloc(u8, 64 * 128 * 2);
    defer t.allocator.free(payload);
    prng.random().bytes(payload);
    try tmp.dir.writeFile(io, .{ .sub_path = "rows.bf16", .data = payload });

    const full_path = try std.fmt.allocPrint(t.allocator, ".zig-cache/tmp/{s}/rows.bf16", .{tmp.sub_path});
    defer t.allocator.free(full_path);

    const Bg = struct {
        a: std.mem.Allocator,
        path: []const u8,
        res: ?PrefetchedFile = null,
        err: ?anyerror = null,
        fn run(self: *@This()) void {
            self.res = PrefetchedFile.read(self.a, self.path, 64, 128, .bfloat16, 2) catch |e| {
                self.err = e;
                return;
            };
        }
    };
    var bg = Bg{ .a = t.allocator, .path = full_path };
    const th = try std.Thread.spawn(.{}, Bg.run, .{&bg});
    th.join();
    if (bg.err) |e| return e;
    var pf = bg.res.?;
    defer pf.deinit();
    try t.expectEqualSlices(u8, payload, pf.rawBytes());
}
