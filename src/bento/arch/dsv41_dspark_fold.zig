//! Calibrated LDLQ Folded DSpark encoder for DeepSeek-V4.1 looped reasoning (`--loop`, `T > 1`).
//!
//! Eliminates live DSpark LoRA + Markov LoRA overhead by:
//! 1. Decoding base DSpark dense weights (`mtp.0.main_proj` + all `n_mtp` stages' 8 dense trunk
//!    linears) from `<pack-dir>`'s STQ `model-mtp-trunk-{si}.safetensors` shards (or an optional
//!    unquantized `--base-model` checkpoint for zero double-quantization error).
//! 2. Merging `W_merged = W_base + scale * (A @ B)` in f64 from `<adapter-dir>/dspark_lora.safetensors`.
//! 3. Quantizing each merged matrix with `dsv41.quantizeDense` (`spec1-w15`, default `rate.n = 80` =
//!    5.0 bpw) against precomputed Loop3 DSpark activation Grams (`--grams`, F64 or F32, falling back
//!    cleanly to identity Gram when omitted or when a key is absent).
//! 4. Copying optional merged BF16 `mtp.{n_mtp-1}.markov_head.{embed,head}.weight` from
//!    `<adapter-dir>/dspark_markov.safetensors`.
//! 5. Writing `<loop_dir>/folded_dspark.safetensors` atomically with self-verifying `__metadata__`.
const std = @import("std");
const host = @import("mlx_host");
const api = @import("sushi_exl3");
const format = api.format;
const dsv41 = @import("dsv41.zig");
const dsv41_loop_fold = @import("dsv41_loop_fold.zig");
const encode = @import("../codecs/call.zig").encode;
const pack = @import("../core/pack.zig");
const pool_mod = @import("../core/pool.zig");
const source = @import("../core/source.zig");
const st = @import("../core/safetensors.zig");
const stages_mod = @import("../core/stages.zig");
const expectError = @import("../core/test_expect.zig").expectError;

const dsv_loop = host.dsv41_model.loop_mod;
const dsv_lora = host.dsv41_model.lora_mod;

pub const lora_adapter_format = "sushi-dsv41-dspark-lora-v1";
pub const lora_filename = "dspark_lora.safetensors";
pub const markov_filename = "dspark_markov.safetensors";
pub const extras_filename = "dspark_extras.safetensors";

pub const Options = struct {
    pack_dir: []const u8,
    /// Directory containing `dspark_lora.safetensors` and optional `dspark_markov.safetensors` / `dspark_extras.safetensors`.
    adapter_dir: []const u8,
    /// Optional explicit loop directory (defaults to `<pack_dir>/loop`).
    loop_dir: ?[]const u8 = null,
    /// Optional unquantized base checkpoint directory for zero double-quantization error.
    base_model_dir: ?[]const u8 = null,
    /// Optional precomputed Loop3 DSpark activation Grams safetensors (F64 or F32).
    grams_path: ?[]const u8 = null,
    /// Output safetensors file path (defaults to `<loop_dir>/folded_dspark.safetensors`).
    out_path: ?[]const u8 = null,
    /// Target STQ packed rate `n` (default `80` = 5.0 bpw).
    rate: format.Rate = .{ .n = dsv_loop.folded_dspark_default_rate_n },
    /// Optional active DSpark block size override (`0` = inherit base pack, `1..=15`).
    block_size: u32 = 0,
    /// Trellis search pin_pass width.
    pin_pass: u32 = encode.default_pin_pass,
    version: []const u8 = "sushi-encoder-1",
};

pub const Summary = struct {
    n_mtp: usize = 0,
    matrices_quantized: usize = 0,
    lora_pairs_applied: usize = 0,
    has_markov: bool = false,
    has_extras: bool = false,
    extras_tensors: usize = 0,
    block_size: u32 = 0,
    used_grams: bool = false,
    identity_grams: usize = 0,
    used_base_model: bool = false,
    rate_n: u32 = 0,
    out_bytes: usize = 0,
};

pub const Sink = struct {
    ctx: ?*anyopaque = null,
    write: *const fn (?*anyopaque, []const u8) void,
};

fn say(sink: ?Sink, comptime fmt: []const u8, args: anytype) void {
    const s = sink orelse return;
    var buf: [512]u8 = undefined;
    s.write(s.ctx, std.fmt.bufPrint(&buf, fmt, args) catch return);
}

const native_le = @import("builtin").cpu.arch.endian() == .little;

fn copyU16Slice(a: std.mem.Allocator, bytes: []const u8) ![]u16 {
    if (bytes.len % 2 != 0) return error.BaseDsparkShapeMismatch;
    const out = try a.alloc(u16, bytes.len / 2);
    if (comptime native_le) {
        @memcpy(std.mem.sliceAsBytes(out), bytes);
    } else {
        for (out, 0..) |*v, i| v.* = std.mem.readInt(u16, bytes[i * 2 ..][0..2], .little);
    }
    return out;
}

fn isLeF32Finite(bytes: []const u8) bool {
    std.debug.assert(bytes.len % 4 == 0);
    const n = bytes.len / 4;
    var i: usize = 0;
    if (comptime native_le) {
        const U32x8 = @Vector(8, u32);
        const exp_mask: U32x8 = @splat(0x7F80_0000);
        var bad: @Vector(8, u1) = @splat(0);
        while (i + 8 <= n) : (i += 8) {
            const w: U32x8 = @bitCast(bytes[i * 4 ..][0..32].*);
            bad |= @as(@Vector(8, u1), @bitCast((w & exp_mask) == exp_mask));
        }
        if (@reduce(.Or, bad) != 0) return false;
    }
    while (i < n) : (i += 1) {
        const w = std.mem.readInt(u32, bytes[i * 4 ..][0..4], .little);
        if ((w & 0x7F80_0000) == 0x7F80_0000) return false;
    }
    return true;
}

fn isLeF64Finite(bytes: []const u8) bool {
    std.debug.assert(bytes.len % 8 == 0);
    const n = bytes.len / 8;
    var i: usize = 0;
    if (comptime native_le) {
        const U64x4 = @Vector(4, u64);
        const exp_mask: U64x4 = @splat(0x7FF0_0000_0000_0000);
        var bad: @Vector(4, u1) = @splat(0);
        while (i + 4 <= n) : (i += 4) {
            const w: U64x4 = @bitCast(bytes[i * 8 ..][0..32].*);
            bad |= @as(@Vector(4, u1), @bitCast((w & exp_mask) == exp_mask));
        }
        if (@reduce(.Or, bad) != 0) return false;
    }
    while (i < n) : (i += 1) {
        const w = std.mem.readInt(u64, bytes[i * 8 ..][0..8], .little);
        if ((w & 0x7FF0_0000_0000_0000) == 0x7FF0_0000_0000_0000) return false;
    }
    return true;
}

fn scaleLeF64ToF32Finite(bytes: []const u8, inv_mean: f64, out: []f32) !void {
    std.debug.assert(bytes.len == out.len * 8);
    var i: usize = 0;
    if (comptime native_le) {
        const F64x4 = @Vector(4, f64);
        const F32x4 = @Vector(4, f32);
        const U32x4 = @Vector(4, u32);
        const inv_v: F64x4 = @splat(inv_mean);
        const exp_mask: U32x4 = @splat(0x7F80_0000);
        var bad: @Vector(4, u1) = @splat(0);
        while (i + 4 <= out.len) : (i += 4) {
            const v: F64x4 = @bitCast(bytes[i * 8 ..][0..32].*);
            const nf: F32x4 = @floatCast(v * inv_v);
            bad |= @as(@Vector(4, u1), @bitCast((@as(U32x4, @bitCast(nf)) & exp_mask) == exp_mask));
            out[i..][0..4].* = nf;
        }
        if (@reduce(.Or, bad) != 0) return error.FoldGramNonFinite;
    }
    while (i < out.len) : (i += 1) {
        const v: f64 = @bitCast(std.mem.readInt(u64, bytes[i * 8 ..][0..8], .little));
        const nf: f32 = @floatCast(v * inv_mean);
        if (!std.math.isFinite(nf)) return error.FoldGramNonFinite;
        out[i] = nf;
    }
}

fn scaleLeF32ToF32Finite(bytes: []const u8, inv_mean: f64, out: []f32) !void {
    std.debug.assert(bytes.len == out.len * 4);
    var i: usize = 0;
    if (comptime native_le) {
        const F64x4 = @Vector(4, f64);
        const F32x4 = @Vector(4, f32);
        const U32x4 = @Vector(4, u32);
        const inv_v: F64x4 = @splat(inv_mean);
        const exp_mask: U32x4 = @splat(0x7F80_0000);
        var bad: @Vector(4, u1) = @splat(0);
        while (i + 4 <= out.len) : (i += 4) {
            const v32: F32x4 = @bitCast(bytes[i * 4 ..][0..16].*);
            const v64: F64x4 = @floatCast(v32);
            const nf: F32x4 = @floatCast(v64 * inv_v);
            bad |= @as(@Vector(4, u1), @bitCast((@as(U32x4, @bitCast(nf)) & exp_mask) == exp_mask));
            out[i..][0..4].* = nf;
        }
        if (@reduce(.Or, bad) != 0) return error.FoldGramNonFinite;
    }
    while (i < out.len) : (i += 1) {
        const v: f64 = @as(f64, @as(f32, @bitCast(std.mem.readInt(u32, bytes[i * 4 ..][0..4], .little))));
        const nf: f32 = @floatCast(v * inv_mean);
        if (!std.math.isFinite(nf)) return error.FoldGramNonFinite;
        out[i] = nf;
    }
}

fn copyF32FiniteSlice(a: std.mem.Allocator, bytes: []const u8) ![]f32 {
    if (bytes.len % 4 != 0) return error.DsparkAdapterMalformed;
    const n = bytes.len / 4;
    const out = try a.alloc(f32, n);
    errdefer a.free(out);
    var i: usize = 0;
    if (comptime native_le) {
        const U32x8 = @Vector(8, u32);
        const F32x8 = @Vector(8, f32);
        const exp_mask: U32x8 = @splat(0x7F80_0000);
        var bad: @Vector(8, u1) = @splat(0);
        while (i + 8 <= n) : (i += 8) {
            const w: U32x8 = @bitCast(bytes[i * 4 ..][0..32].*);
            bad |= @as(@Vector(8, u1), @bitCast((w & exp_mask) == exp_mask));
            out[i..][0..8].* = @as(F32x8, @bitCast(w));
        }
        if (@reduce(.Or, bad) != 0) return error.DsparkAdapterNonFinite;
    }
    while (i < n) : (i += 1) {
        const x: f32 = @bitCast(std.mem.readInt(u32, bytes[i * 4 ..][0..4], .little));
        if (!std.math.isFinite(x)) return error.DsparkAdapterNonFinite;
        out[i] = x;
    }
    return out;
}

fn addStqBank(
    builder: *pack.ShardBuilder,
    base: []const u8,
    d: dsv41.Dense,
    shape_lead: []const usize,
    in: usize,
    out: usize,
    rate: format.Rate,
) !void {
    var buf: [192]u8 = undefined;
    var shape: [5]usize = undefined;
    @memcpy(shape[0..shape_lead.len], shape_lead);
    const k = shape_lead.len;
    shape[k] = in / 16;
    shape[k + 1] = out / 16;
    shape[k + 2] = rate.n;
    try builder.add(try std.fmt.bufPrint(&buf, "{s}.trellis", .{base}), "U16", shape[0 .. k + 3], std.mem.sliceAsBytes(d.trellis));
    shape[k] = in;
    try builder.add(try std.fmt.bufPrint(&buf, "{s}.suh", .{base}), "F16", shape[0 .. k + 1], std.mem.sliceAsBytes(d.suh));
    shape[k] = out;
    try builder.add(try std.fmt.bufPrint(&buf, "{s}.svh", .{base}), "F16", shape[0 .. k + 1], std.mem.sliceAsBytes(d.svh));
}

/// Streaming header-only reader for `--grams <path.safetensors>`: avoids holding multi-GB F64 Gram
/// files in RAM simultaneously by reading only the requested `[n, n]` tensor in 4 MiB chunks,
/// converting F64/F32 -> f64, checking finiteness, and normalizing by mean diagonal before casting
/// to `[]f32` (since LDLQ damping and block-Cholesky factorization are scale-invariant in `H`).
pub const GramReader = struct {
    const Dtype = enum { f32, f64 };
    const Entry = struct {
        dtype: Dtype,
        rows: usize,
        cols: usize,
        offset: u64,
        len: u64,
    };

    a: std.mem.Allocator,
    io: std.Io,
    file: std.Io.File,
    data_start: u64,
    entries: std.StringHashMap(Entry),

    pub fn open(a: std.mem.Allocator, io: std.Io, path: []const u8) !GramReader {
        var f = try std.Io.Dir.cwd().openFile(io, path, .{});
        errdefer f.close(io);
        const fst = try f.stat(io);
        if (fst.size < 8) return error.FoldGramMalformed;
        var hlen_b: [8]u8 = undefined;
        if ((try f.readPositionalAll(io, &hlen_b, 0)) != 8) return error.FoldGramMalformed;
        const hlen = std.mem.readInt(u64, &hlen_b, .little);
        if (hlen == 0 or hlen > 64 << 20 or hlen > fst.size - 8) return error.FoldGramMalformed;
        const hdr = try a.alloc(u8, @intCast(hlen));
        defer a.free(hdr);
        if ((try f.readPositionalAll(io, hdr, 8)) != hdr.len) return error.FoldGramMalformed;
        const data_start: u64 = 8 + hlen;
        const data_len: u64 = fst.size - data_start;

        const parsed = std.json.parseFromSlice(std.json.Value, a, hdr, .{ .duplicate_field_behavior = .@"error" }) catch return error.FoldGramMalformed;
        defer parsed.deinit();
        if (parsed.value != .object) return error.FoldGramMalformed;

        var entries = std.StringHashMap(Entry).init(a);
        errdefer {
            var it = entries.keyIterator();
            while (it.next()) |k| a.free(k.*);
            entries.deinit();
        }

        var it = parsed.value.object.iterator();
        while (it.next()) |kv| {
            if (std.mem.eql(u8, kv.key_ptr.*, "__metadata__")) continue;
            if (kv.value_ptr.* != .object) return error.FoldGramMalformed;
            const obj = kv.value_ptr.object;
            const dt_v = obj.get("dtype") orelse return error.FoldGramMalformed;
            if (dt_v != .string) return error.FoldGramMalformed;
            const dt: Dtype = if (std.mem.eql(u8, dt_v.string, "F64"))
                .f64
            else if (std.mem.eql(u8, dt_v.string, "F32"))
                .f32
            else
                continue;
            const sh_v = obj.get("shape") orelse return error.FoldGramMalformed;
            if (sh_v != .array or sh_v.array.items.len != 2) continue;
            if (sh_v.array.items[0] != .integer or sh_v.array.items[1] != .integer) return error.FoldGramMalformed;
            const r0 = std.math.cast(usize, sh_v.array.items[0].integer) orelse return error.FoldGramMalformed;
            const c0 = std.math.cast(usize, sh_v.array.items[1].integer) orelse return error.FoldGramMalformed;
            const off_v = obj.get("data_offsets") orelse return error.FoldGramMalformed;
            if (off_v != .array or off_v.array.items.len != 2) return error.FoldGramMalformed;
            if (off_v.array.items[0] != .integer or off_v.array.items[1] != .integer) return error.FoldGramMalformed;
            const lo = std.math.cast(u64, off_v.array.items[0].integer) orelse return error.FoldGramMalformed;
            const hi = std.math.cast(u64, off_v.array.items[1].integer) orelse return error.FoldGramMalformed;
            const elem_sz: u64 = if (dt == .f64) 8 else 4;
            const want_bytes = std.math.mul(u64, std.math.mul(u64, r0, c0) catch return error.FoldGramMalformed, elem_sz) catch return error.FoldGramMalformed;
            if (lo > hi or hi > data_len or hi - lo != want_bytes) return error.FoldGramMalformed;
            const owned_k = try a.dupe(u8, kv.key_ptr.*);
            errdefer a.free(owned_k);
            try entries.put(owned_k, .{
                .dtype = dt,
                .rows = r0,
                .cols = c0,
                .offset = data_start + lo,
                .len = want_bytes,
            });
        }
        return .{ .a = a, .io = io, .file = f, .data_start = data_start, .entries = entries };
    }

    pub fn deinit(self: *GramReader) void {
        var it = self.entries.keyIterator();
        while (it.next()) |k| self.a.free(k.*);
        self.entries.deinit();
        self.file.close(self.io);
    }

    /// Loads `key` as a normalized `[dim, dim]` f32 Gram matrix, or returns `null` if `key` is absent
    /// or its mean diagonal is non-positive (clean identity fallback). Rejects shape mismatches and
    /// non-finite entries by error name.
    pub fn loadNormalizedF32(self: *const GramReader, key: []const u8, dim: usize) !?[]f32 {
        const entry = self.entries.get(key) orelse return null;
        if (entry.rows != dim or entry.cols != dim) return error.FoldGramShapeMismatch;
        const total = std.math.mul(usize, dim, dim) catch return error.FoldGramShapeMismatch;
        if (total == 0) return null;

        const elem_sz: usize = if (entry.dtype == .f64) 8 else 4;
        const chunk_elems: usize = @min(total, (4 << 20) / elem_sz);
        const chunk = try self.a.alloc(u8, chunk_elems * elem_sz);
        defer self.a.free(chunk);

        // Pass 1: validate finiteness across all elements (vectorized) and accumulate trace in f64 (strided, zero modulo).
        var diag_sum: f64 = 0;
        var idx: usize = 0;
        var next_diag: usize = 0;
        const diag_stride = dim + 1;
        var file_off: u64 = entry.offset;
        while (idx < total) {
            const take = @min(chunk_elems, total - idx);
            const byte_len = take * elem_sz;
            if ((try self.file.readPositionalAll(self.io, chunk[0..byte_len], file_off)) != byte_len)
                return error.FoldGramMalformed;
            const ok = switch (entry.dtype) {
                .f64 => isLeF64Finite(chunk[0..byte_len]),
                .f32 => isLeF32Finite(chunk[0..byte_len]),
            };
            if (!ok) return error.FoldGramNonFinite;
            const end_idx = idx + take;
            while (next_diag < end_idx) : (next_diag += diag_stride) {
                const k = next_diag - idx;
                const v: f64 = switch (entry.dtype) {
                    .f64 => @bitCast(std.mem.readInt(u64, chunk[k * 8 ..][0..8], .little)),
                    .f32 => @as(f64, @as(f32, @bitCast(std.mem.readInt(u32, chunk[k * 4 ..][0..4], .little)))),
                };
                diag_sum += v;
            }
            idx = end_idx;
            file_off += byte_len;
        }
        const diag_mean = diag_sum / @as(f64, @floatFromInt(dim));
        if (!std.math.isFinite(diag_mean) or diag_mean <= 0.0) return null;
        const inv_mean = 1.0 / diag_mean;

        // Pass 2: stream-convert normalized f64 -> f32 directly into output buffer.
        const out = try self.a.alloc(f32, total);
        errdefer self.a.free(out);
        idx = 0;
        file_off = entry.offset;
        while (idx < total) {
            const take = @min(chunk_elems, total - idx);
            const byte_len = take * elem_sz;
            if ((try self.file.readPositionalAll(self.io, chunk[0..byte_len], file_off)) != byte_len)
                return error.FoldGramMalformed;
            switch (entry.dtype) {
                .f64 => try scaleLeF64ToF32Finite(chunk[0..byte_len], inv_mean, out[idx..][0..take]),
                .f32 => try scaleLeF32ToF32Finite(chunk[0..byte_len], inv_mean, out[idx..][0..take]),
            }
            idx += take;
            file_off += byte_len;
        }
        return out;
    }
};

/// Cache of parsed base STQ DSpark shards from `pack_dir` for the fallback dequantization path
/// (when `--base-model` is not provided).
const PackDsparkReader = struct {
    a: std.mem.Allocator,
    io: std.Io,
    pack_dir: []const u8,
    trunk_dec: format.Decode,
    index_map: std.StringHashMap([]u8),
    shards: std.StringHashMap(LoadedShard),

    const LoadedShard = struct {
        raw: []u8,
        file: st.File,
    };

    fn init(a: std.mem.Allocator, io: std.Io, pack_dir: []const u8, trunk_dec: format.Decode) !PackDsparkReader {
        var r = PackDsparkReader{
            .a = a,
            .io = io,
            .pack_dir = pack_dir,
            .trunk_dec = trunk_dec,
            .index_map = std.StringHashMap([]u8).init(a),
            .shards = std.StringHashMap(LoadedShard).init(a),
        };
        errdefer r.deinit();
        var dir = try std.Io.Dir.cwd().openDir(io, pack_dir, .{});
        defer dir.close(io);
        if (dir.readFileAlloc(io, "model.safetensors.index.json", a, .limited(64 << 20))) |idx_raw| {
            defer a.free(idx_raw);
            const parsed = try std.json.parseFromSlice(std.json.Value, a, idx_raw, .{ .duplicate_field_behavior = .@"error" });
            defer parsed.deinit();
            if (parsed.value == .object) {
                if (parsed.value.object.get("weight_map")) |wm_v| if (wm_v == .object) {
                    var it = wm_v.object.iterator();
                    while (it.next()) |kv| {
                        if (kv.value_ptr.* != .string) continue;
                        const k = try a.dupe(u8, kv.key_ptr.*);
                        errdefer a.free(k);
                        const v = try a.dupe(u8, kv.value_ptr.string);
                        errdefer a.free(v);
                        try r.index_map.put(k, v);
                    }
                };
            }
        } else |_| {}
        return r;
    }

    fn deinit(self: *PackDsparkReader) void {
        var iit = self.index_map.iterator();
        while (iit.next()) |kv| {
            self.a.free(kv.key_ptr.*);
            self.a.free(kv.value_ptr.*);
        }
        self.index_map.deinit();
        var sit = self.shards.iterator();
        while (sit.next()) |kv| {
            self.a.free(kv.key_ptr.*);
            kv.value_ptr.file.deinit(self.a);
            self.a.free(kv.value_ptr.raw);
        }
        self.shards.deinit();
    }

    fn getShard(self: *PackDsparkReader, fname: []const u8) !*const st.File {
        if (self.shards.getPtr(fname)) |sh| return &sh.file;
        const full = try std.fs.path.join(self.a, &.{ self.pack_dir, fname });
        defer self.a.free(full);
        const f = try std.Io.Dir.cwd().openFile(self.io, full, .{});
        defer f.close(self.io);
        const sz = (try f.stat(self.io)).size;
        const raw = try self.a.alloc(u8, @intCast(sz));
        errdefer self.a.free(raw);
        try pack.readAllChunked(f, self.io, raw, 0, pack.read_chunk);
        var parsed = try st.parse(self.a, raw);
        errdefer parsed.deinit(self.a);
        const key_owned = try self.a.dupe(u8, fname);
        errdefer self.a.free(key_owned);
        try self.shards.put(key_owned, .{ .raw = raw, .file = parsed });
        return &self.shards.getPtr(key_owned).?.file;
    }

    fn resolveFileForStage(self: *PackDsparkReader, stage: usize, key: []const u8) ![]const u8 {
        if (self.index_map.get(key)) |fname| return fname;
        var nb: [48]u8 = undefined;
        const per_stage = try std.fmt.bufPrint(&nb, "model-mtp-trunk-{d}.safetensors", .{stage});
        var dir = try std.Io.Dir.cwd().openDir(self.io, self.pack_dir, .{});
        defer dir.close(self.io);
        if (dir.statFile(self.io, per_stage, .{})) |_| {
            const k = try self.a.dupe(u8, key);
            errdefer self.a.free(k);
            const v = try self.a.dupe(u8, per_stage);
            errdefer self.a.free(v);
            try self.index_map.put(k, v);
            return v;
        } else |_| {}
        return error.BaseDsparkTensorMissing;
    }

    const BankViews = struct {
        tv: st.TensorView,
        uv: st.TensorView,
        vv: st.TensorView,
    };

    fn resolveBank(self: *PackDsparkReader, stage: usize, base: []const u8) !BankViews {
        var kb: [128]u8 = undefined;
        const t_key = try std.fmt.bufPrint(&kb, "{s}.trellis", .{base});
        const fname = try self.resolveFileForStage(stage, t_key);
        const sf = try self.getShard(fname);
        const tv = sf.tensors.get(t_key) orelse return error.BaseDsparkTensorMissing;
        var ub: [128]u8 = undefined;
        const u_key = try std.fmt.bufPrint(&ub, "{s}.suh", .{base});
        var vb: [128]u8 = undefined;
        const v_key = try std.fmt.bufPrint(&vb, "{s}.svh", .{base});
        const uv = sf.tensors.get(u_key) orelse return error.BaseDsparkTensorMissing;
        const vv = sf.tensors.get(v_key) orelse return error.BaseDsparkTensorMissing;
        return .{ .tv = tv, .uv = uv, .vv = vv };
    }

    fn decodeLinear(self: *PackDsparkReader, stage: usize, base: []const u8, in: usize, out: usize, dst: []f32) !void {
        const b = try self.resolveBank(stage, base);
        if (!std.mem.eql(u8, b.tv.dtype, "U16") or !std.mem.eql(u8, b.uv.dtype, "F16") or !std.mem.eql(u8, b.vv.dtype, "F16"))
            return error.BaseDsparkShapeMismatch;
        if (b.tv.shape.len != 3 or b.tv.shape[0] != in / 16 or b.tv.shape[1] != out / 16) return error.BaseDsparkShapeMismatch;
        if (b.uv.shape.len != 1 or b.uv.shape[0] != in or b.vv.shape.len != 1 or b.vv.shape[0] != out)
            return error.BaseDsparkShapeMismatch;
        const n: u32 = std.math.cast(u32, b.tv.shape[2]) orelse return error.BaseDsparkShapeMismatch;
        const tile_words = std.math.mul(usize, (in / 16) * (out / 16), @as(usize, n)) catch return error.BaseDsparkShapeMismatch;
        const tw_bytes = std.math.mul(usize, tile_words, 2) catch return error.BaseDsparkShapeMismatch;
        if (b.tv.bytes.len != tw_bytes or b.uv.bytes.len != in * 2 or b.vv.bytes.len != out * 2)
            return error.BaseDsparkShapeMismatch;
        const words = try copyU16Slice(self.a, b.tv.bytes);
        defer self.a.free(words);
        const suh = try copyU16Slice(self.a, b.uv.bytes);
        defer self.a.free(suh);
        const svh = try copyU16Slice(self.a, b.vv.bytes);
        defer self.a.free(svh);
        try api.linear.decodeDense(self.a, words, suh, svh, in, out, n, self.trunk_dec, dst);
    }

    fn decodeWoAGroup(self: *PackDsparkReader, stage: usize, g: usize, groups: usize, gin: usize, o_lora: usize, dst: []f32) !void {
        var bb: [64]u8 = undefined;
        const base = try std.fmt.bufPrint(&bb, "mtp.{d}.attn.wo_a", .{stage});
        const b = try self.resolveBank(stage, base);
        if (!std.mem.eql(u8, b.tv.dtype, "U16") or !std.mem.eql(u8, b.uv.dtype, "F16") or !std.mem.eql(u8, b.vv.dtype, "F16"))
            return error.BaseDsparkShapeMismatch;
        if (b.tv.shape.len != 4 or b.tv.shape[0] != groups or b.tv.shape[1] != gin / 16 or b.tv.shape[2] != o_lora / 16)
            return error.BaseDsparkShapeMismatch;
        if (b.uv.shape.len != 2 or b.uv.shape[0] != groups or b.uv.shape[1] != gin or
            b.vv.shape.len != 2 or b.vv.shape[0] != groups or b.vv.shape[1] != o_lora)
            return error.BaseDsparkShapeMismatch;
        const n: u32 = std.math.cast(u32, b.tv.shape[3]) orelse return error.BaseDsparkShapeMismatch;
        const tile_words = std.math.mul(usize, (gin / 16) * (o_lora / 16), @as(usize, n)) catch return error.BaseDsparkShapeMismatch;
        const tw_bytes = std.math.mul(usize, tile_words, 2) catch return error.BaseDsparkShapeMismatch;
        const u_bytes = gin * 2;
        const v_bytes = o_lora * 2;
        if (b.tv.bytes.len != groups * tw_bytes or b.uv.bytes.len != groups * u_bytes or b.vv.bytes.len != groups * v_bytes)
            return error.BaseDsparkShapeMismatch;
        const words = try copyU16Slice(self.a, b.tv.bytes[g * tw_bytes ..][0..tw_bytes]);
        defer self.a.free(words);
        const suh = try copyU16Slice(self.a, b.uv.bytes[g * u_bytes ..][0..u_bytes]);
        defer self.a.free(suh);
        const svh = try copyU16Slice(self.a, b.vv.bytes[g * v_bytes ..][0..v_bytes]);
        defer self.a.free(svh);
        try api.linear.decodeDense(self.a, words, suh, svh, gin, o_lora, n, self.trunk_dec, dst);
    }
};

fn isLeBf16Finite(bytes: []const u8) bool {
    std.debug.assert(bytes.len % 2 == 0);
    const n = bytes.len / 2;
    var i: usize = 0;
    if (comptime native_le) {
        const U16x16 = @Vector(16, u16);
        const exp_mask: U16x16 = @splat(0x7F80);
        var bad: @Vector(16, u1) = @splat(0);
        while (i + 16 <= n) : (i += 16) {
            const w: U16x16 = @bitCast(bytes[i * 2 ..][0..32].*);
            bad |= @as(@Vector(16, u1), @bitCast((w & exp_mask) == exp_mask));
        }
        if (@reduce(.Or, bad) != 0) return false;
    }
    while (i < n) : (i += 1) {
        const bits = std.mem.readInt(u16, bytes[i * 2 ..][0..2], .little);
        if ((bits & 0x7F80) == 0x7F80) return false;
    }
    return true;
}

/// Validates that every little-endian BF16 element in `bytes` is finite (exponent bits != 0xFF).
pub fn checkBf16Finite(bytes: []const u8) !void {
    if (bytes.len % 2 != 0) return error.DsparkMarkovShape;
    if (!isLeBf16Finite(bytes)) return error.DsparkMarkovNonFinite;
}

fn convertLeF32ToBf16Finite(src_bytes: []const u8, dst_u16: ?[]u16) !void {
    std.debug.assert(src_bytes.len % 4 == 0);
    const n = src_bytes.len / 4;
    if (dst_u16) |dst| std.debug.assert(dst.len == n);
    var i: usize = 0;
    if (comptime native_le) {
        const U32x8 = @Vector(8, u32);
        const U16x8 = @Vector(8, u16);
        const Shift8 = @Vector(8, u5);
        const exp_f32: U32x8 = @splat(0x7F80_0000);
        const exp_bf16: U16x8 = @splat(0x7F80);
        const bias: U32x8 = @splat(0x7FFF);
        const one: U32x8 = @splat(1);
        const shift16: Shift8 = @splat(16);
        var bad: @Vector(8, u1) = @splat(0);
        while (i + 8 <= n) : (i += 8) {
            const bits: U32x8 = @bitCast(src_bytes[i * 4 ..][0..32].*);
            bad |= @as(@Vector(8, u1), @bitCast((bits & exp_f32) == exp_f32));
            const rounded = (bits +% bias +% ((bits >> shift16) & one)) >> shift16;
            const bf: U16x8 = @truncate(rounded);
            bad |= @as(@Vector(8, u1), @bitCast((bf & exp_bf16) == exp_bf16));
            if (dst_u16) |dst| dst[i..][0..8].* = bf;
        }
        if (@reduce(.Or, bad) != 0) return error.DsparkExtrasNonFinite;
    }
    while (i < n) : (i += 1) {
        const x: f32 = @bitCast(std.mem.readInt(u32, src_bytes[i * 4 ..][0..4], .little));
        if (!std.math.isFinite(x)) return error.DsparkExtrasNonFinite;
        const bf = f32ToBf16(x);
        if ((bf & 0x7F80) == 0x7F80) return error.DsparkExtrasNonFinite;
        if (dst_u16) |dst| dst[i] = std.mem.nativeToLittle(u16, bf);
    }
}

/// IEEE 754 round-to-nearest-even F32 -> BF16 conversion.
pub fn f32ToBf16(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    if ((bits & 0x7FFF_FFFF) > 0x7F80_0000) return @intCast((bits >> 16) | 0x0040);
    const lsb: u32 = (bits >> 16) & 1;
    const rounded: u32 = bits +% (0x7FFF + lsb);
    return @intCast(rounded >> 16);
}

/// Geometry required to validate and emit v2 `dspark_extras.safetensors` (`3 + 13 * n_mtp` tensors).
pub const ExtrasGeom = struct {
    n_mtp: usize,
    dim: usize,
    q_lora: usize,
    head_dim: usize,
    heads: usize,
    hc_mult: usize,
    dspark_experts: usize,
    markov_rank: usize,
};

fn shapeMatches(got: []const usize, want: []const usize) bool {
    if (got.len != want.len) return false;
    for (got, want) |g, w| if (g != w) return false;
    return true;
}

fn shapeElems(shape: []const usize) !usize {
    var total: usize = 1;
    for (shape) |d| total = std.math.mul(usize, total, d) catch return error.DsparkExtrasShape;
    return total;
}

fn addExtraTensor(
    a: std.mem.Allocator,
    extras_st: *const st.File,
    builder: ?*pack.ShardBuilder,
    src_key: []const u8,
    dst_key: []const u8,
    dst_dtype: []const u8,
    out_shape: []const usize,
    alt_in_shape: ?[]const usize,
) !void {
    const tv = extras_st.tensors.get(src_key) orelse return error.DsparkExtrasIncomplete;
    const shape_ok = shapeMatches(tv.shape, out_shape) or
        (if (alt_in_shape) |alt| shapeMatches(tv.shape, alt) else false);
    if (!shape_ok) return error.DsparkExtrasShape;
    const elems = try shapeElems(out_shape);
    const src_is_f32 = std.mem.eql(u8, tv.dtype, "F32");
    const src_is_bf16 = std.mem.eql(u8, tv.dtype, "BF16");
    const dst_is_bf16 = std.mem.eql(u8, dst_dtype, "BF16");
    if (dst_is_bf16) {
        if (!src_is_f32 and !src_is_bf16) return error.DsparkExtrasDtype;
    } else {
        if (!src_is_f32) return error.DsparkExtrasDtype;
    }
    const src_item: usize = if (src_is_f32) 4 else 2;
    const want_in_bytes = std.math.mul(usize, elems, src_item) catch return error.DsparkExtrasShape;
    if (tv.bytes.len != want_in_bytes) return error.DsparkExtrasShape;

    if (src_is_f32 and !dst_is_bf16) {
        // Validate every F32 element is finite; copy raw little-endian F32 bytes directly.
        if (!isLeF32Finite(tv.bytes)) return error.DsparkExtrasNonFinite;
        if (builder) |b| try b.add(dst_key, "F32", out_shape, tv.bytes);
    } else if (src_is_bf16 and dst_is_bf16) {
        if (!isLeBf16Finite(tv.bytes)) return error.DsparkExtrasNonFinite;
        if (builder) |b| try b.add(dst_key, "BF16", out_shape, tv.bytes);
    } else {
        // F32 -> BF16 conversion with finiteness guard.
        if (builder) |b| {
            const out_u16 = try a.alloc(u16, elems);
            defer a.free(out_u16);
            try convertLeF32ToBf16Finite(tv.bytes, out_u16);
            try b.add(dst_key, "BF16", out_shape, std.mem.sliceAsBytes(out_u16));
        } else {
            try convertLeF32ToBf16Finite(tv.bytes, null);
        }
    }
}

/// Validates (when `builder == null`) or validates and emits all `3 + 13 * n_mtp` v2 DSpark extra
/// tensors from `dspark_extras.safetensors` into `builder` under canonical `mtp.*` names/dtypes/shapes.
/// Returns the number of tensors processed (`3 + 13 * n_mtp`).
pub fn processExtras(
    a: std.mem.Allocator,
    extras_st: *const st.File,
    geom: ExtrasGeom,
    builder: ?*pack.ShardBuilder,
) !usize {
    if (geom.n_mtp == 0 or geom.dim == 0 or geom.q_lora == 0 or geom.head_dim == 0 or
        geom.heads == 0 or geom.hc_mult == 0 or geom.dspark_experts == 0 or geom.markov_rank == 0)
        return error.DsparkExtrasShape;
    const last = geom.n_mtp - 1;
    const conf_in = std.math.add(usize, geom.dim, geom.markov_rank) catch return error.DsparkExtrasShape;
    const hc_mix = std.math.mul(usize, std.math.add(usize, 2, geom.hc_mult) catch return error.DsparkExtrasShape, geom.hc_mult) catch return error.DsparkExtrasShape;
    const hc_in = std.math.mul(usize, geom.hc_mult, geom.dim) catch return error.DsparkExtrasShape;

    var sb: [128]u8 = undefined;
    var db: [128]u8 = undefined;
    var count: usize = 0;

    // 3 global extras: conf_proj (F32 [1, dim + rank]), main_norm (BF16 [dim]), final_norm (BF16 [dim]).
    try addExtraTensor(a, extras_st, builder, "conf_proj", try std.fmt.bufPrint(&db, "mtp.{d}.confidence_head.proj.weight", .{last}), "F32", &.{ 1, conf_in }, null);
    count += 1;
    try addExtraTensor(a, extras_st, builder, "main_norm", "mtp.0.main_norm.weight", "BF16", &.{geom.dim}, null);
    count += 1;
    try addExtraTensor(a, extras_st, builder, "final_norm", try std.fmt.bufPrint(&db, "mtp.{d}.norm.weight", .{last}), "BF16", &.{geom.dim}, null);
    count += 1;

    // 13 per-stage extras for si in 0..n_mtp.
    for (0..geom.n_mtp) |si| {
        try addExtraTensor(a, extras_st, builder, try std.fmt.bufPrint(&sb, "stages.{d}.attn_norm", .{si}), try std.fmt.bufPrint(&db, "mtp.{d}.attn_norm.weight", .{si}), "BF16", &.{geom.dim}, null);
        try addExtraTensor(a, extras_st, builder, try std.fmt.bufPrint(&sb, "stages.{d}.ffn_norm", .{si}), try std.fmt.bufPrint(&db, "mtp.{d}.ffn_norm.weight", .{si}), "BF16", &.{geom.dim}, null);
        try addExtraTensor(a, extras_st, builder, try std.fmt.bufPrint(&sb, "stages.{d}.q_norm", .{si}), try std.fmt.bufPrint(&db, "mtp.{d}.attn.q_norm.weight", .{si}), "BF16", &.{geom.q_lora}, null);
        try addExtraTensor(a, extras_st, builder, try std.fmt.bufPrint(&sb, "stages.{d}.kv_norm", .{si}), try std.fmt.bufPrint(&db, "mtp.{d}.attn.kv_norm.weight", .{si}), "BF16", &.{geom.head_dim}, null);
        try addExtraTensor(a, extras_st, builder, try std.fmt.bufPrint(&sb, "stages.{d}.attn_sink", .{si}), try std.fmt.bufPrint(&db, "mtp.{d}.attn.attn_sink", .{si}), "F32", &.{ 1, geom.heads, 1 }, &.{geom.heads});
        try addExtraTensor(a, extras_st, builder, try std.fmt.bufPrint(&sb, "stages.{d}.gate_w", .{si}), try std.fmt.bufPrint(&db, "mtp.{d}.ffn.gate.weight", .{si}), "BF16", &.{ geom.dspark_experts, geom.dim }, null);
        try addExtraTensor(a, extras_st, builder, try std.fmt.bufPrint(&sb, "stages.{d}.gate_bias", .{si}), try std.fmt.bufPrint(&db, "mtp.{d}.ffn.gate.bias", .{si}), "F32", &.{ 1, geom.dspark_experts }, &.{geom.dspark_experts});
        try addExtraTensor(a, extras_st, builder, try std.fmt.bufPrint(&sb, "stages.{d}.hc_attn_fn", .{si}), try std.fmt.bufPrint(&db, "mtp.{d}.hc_attn_fn", .{si}), "F32", &.{ hc_mix, hc_in }, null);
        try addExtraTensor(a, extras_st, builder, try std.fmt.bufPrint(&sb, "stages.{d}.hc_attn_scale", .{si}), try std.fmt.bufPrint(&db, "mtp.{d}.hc_attn_scale", .{si}), "F32", &.{3}, null);
        try addExtraTensor(a, extras_st, builder, try std.fmt.bufPrint(&sb, "stages.{d}.hc_attn_base", .{si}), try std.fmt.bufPrint(&db, "mtp.{d}.hc_attn_base", .{si}), "F32", &.{hc_mix}, null);
        try addExtraTensor(a, extras_st, builder, try std.fmt.bufPrint(&sb, "stages.{d}.hc_ffn_fn", .{si}), try std.fmt.bufPrint(&db, "mtp.{d}.hc_ffn_fn", .{si}), "F32", &.{ hc_mix, hc_in }, null);
        try addExtraTensor(a, extras_st, builder, try std.fmt.bufPrint(&sb, "stages.{d}.hc_ffn_scale", .{si}), try std.fmt.bufPrint(&db, "mtp.{d}.hc_ffn_scale", .{si}), "F32", &.{3}, null);
        try addExtraTensor(a, extras_st, builder, try std.fmt.bufPrint(&sb, "stages.{d}.hc_ffn_base", .{si}), try std.fmt.bufPrint(&db, "mtp.{d}.hc_ffn_base", .{si}), "F32", &.{hc_mix}, null);
        count += 13;
    }
    return count;
}

/// Parses and validates `dspark_lora.safetensors` metadata (`format="sushi-dsv41-dspark-lora-v1"`, finite positive `scale`).
pub fn parseAdapterScale(meta: *const std.StringHashMap([]const u8)) !f32 {
    const fmt = meta.get("format") orelse return error.DsparkAdapterFormat;
    if (!std.mem.eql(u8, fmt, lora_adapter_format)) return error.DsparkAdapterFormat;
    if (meta.get("scale")) |sc_s| {
        const x = std.fmt.parseFloat(f64, sc_s) catch return error.DsparkAdapterScale;
        if (!std.math.isFinite(x) or x <= 0.0) return error.DsparkAdapterScale;
        const f: f32 = @floatCast(x);
        if (!std.math.isFinite(f) or f <= 0.0) return error.DsparkAdapterScale;
        return f;
    }
    const alpha_s = meta.get("alpha") orelse return error.DsparkAdapterScale;
    const rank_s = meta.get("rank") orelse return error.DsparkAdapterScale;
    const alpha = std.fmt.parseFloat(f64, alpha_s) catch return error.DsparkAdapterScale;
    const rank = std.fmt.parseFloat(f64, rank_s) catch return error.DsparkAdapterScale;
    if (!std.math.isFinite(alpha) or !std.math.isFinite(rank) or alpha <= 0.0 or rank <= 0.0)
        return error.DsparkAdapterScale;
    const f: f32 = @floatCast(alpha / rank);
    if (!std.math.isFinite(f) or f <= 0.0) return error.DsparkAdapterScale;
    return f;
}

/// Merges `<prefix>.lora_a` `[in, r]` and `<prefix>.lora_b` `[r, out]` (F32) into `w` `[in, out]` if present.
/// Returns `true` if the pair was present and merged, `false` if both keys were absent, and an error on
/// half-pairs, dtype/shape mismatch, or non-finite entries.
pub fn applyLoraIfPresent(
    a: std.mem.Allocator,
    lora_st: *const st.File,
    prefix: []const u8,
    w: []f32,
    in_d: usize,
    out_d: usize,
    scale: f32,
) !bool {
    var ab: [160]u8 = undefined;
    var bb: [160]u8 = undefined;
    const a_key = try std.fmt.bufPrint(&ab, "{s}.lora_a", .{prefix});
    const b_key = try std.fmt.bufPrint(&bb, "{s}.lora_b", .{prefix});
    const av_opt = lora_st.tensors.get(a_key);
    const bv_opt = lora_st.tensors.get(b_key);
    if (av_opt == null and bv_opt == null) return false;
    if (av_opt == null or bv_opt == null) return error.DsparkAdapterMalformed;
    const av = av_opt.?;
    const bv = bv_opt.?;
    if (!std.mem.eql(u8, av.dtype, "F32") or !std.mem.eql(u8, bv.dtype, "F32")) return error.DsparkAdapterDtype;
    if (av.shape.len != 2 or bv.shape.len != 2) return error.DsparkAdapterShape;
    const rank = av.shape[1];
    if (rank == 0 or av.shape[0] != in_d or bv.shape[0] != rank or bv.shape[1] != out_d) return error.DsparkAdapterShape;
    const a_f32 = try copyF32FiniteSlice(a, av.bytes);
    defer a.free(a_f32);
    const b_f32 = try copyF32FiniteSlice(a, bv.bytes);
    defer a.free(b_f32);
    if (a_f32.len != in_d * rank or b_f32.len != rank * out_d) return error.DsparkAdapterShape;
    var b_zero = true;
    for (b_f32) |v| {
        if (v != 0.0) {
            b_zero = false;
            break;
        }
    }
    if (!b_zero) dsv41_loop_fold.addLoraDelta(w, a_f32, b_f32, in_d, rank, out_d, scale);
    return true;
}

fn readWholeFile(a: std.mem.Allocator, io: std.Io, path: []const u8) ![]u8 {
    const f = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer f.close(io);
    const sz = (try f.stat(io)).size;
    const raw = try a.alloc(u8, @intCast(sz));
    errdefer a.free(raw);
    try pack.readAllChunked(f, io, raw, 0, pack.read_chunk);
    return raw;
}

/// Maps `dsv_loop.folded_matrix_tails` index `mi` (`0..7`) to the adapter LoRA key tail (`dspark_mlx.py` schema).
fn adapterTailForMatrix(mi: usize) []const u8 {
    return switch (mi) {
        0 => "attn.linears.wq_a",
        1 => "attn.linears.wkv",
        2 => "attn.linears.wq_b",
        3 => "attn.linears.wo_a",
        4 => "attn.linears.wo_b",
        5 => "ffn.shared_experts.w1",
        6 => "ffn.shared_experts.w3",
        7 => "ffn.shared_experts.w2",
        else => unreachable,
    };
}

/// Runs calibrated LDLQ DSpark folding and writes `<out_path>` (default `<loop_dir>/folded_dspark.safetensors`).
pub fn run(a: std.mem.Allocator, io: std.Io, raw_opts: Options, sink: ?Sink) !Summary {
    if (!encode.validPinPass(raw_opts.pin_pass)) return error.PinPassUnsupported;
    if (!encode.runnableRate(raw_opts.rate) or !encode.searchable(dsv41.trunk_dec, raw_opts.rate)) return error.FoldRateUnsupported;
    if (raw_opts.block_size > dsv_loop.folded_dspark_max_block) return error.DsparkBlockSizeUnsupported;

    const pack_abs = try std.Io.Dir.cwd().realPathFileAlloc(io, raw_opts.pack_dir, a);
    defer a.free(pack_abs);
    var opts = raw_opts;
    opts.pack_dir = pack_abs;

    var mcfg = try host.model_parse.parseConfig(io, a, opts.pack_dir);
    defer mcfg.deinit(a);
    const dcfg = (mcfg.ownConfig(host.dsv41_config.Config) orelse return error.ArchitectureNotConvertible).*;
    const trunk_dec = dcfg.trunk_dec orelse return error.TrunkNotStq;
    if (dcfg.n_mtp == 0 or dcfg.dspark.block == 0 or dcfg.dspark.n_targets == 0) return error.Dsv41NoDspark;
    const geom = dsv_lora.Geometry.of(&dcfg);
    const n_mtp: usize = dcfg.n_mtp;
    const main_in: usize = @as(usize, dcfg.dspark.n_targets) * geom.dim;
    const extras_geom: ExtrasGeom = .{
        .n_mtp = n_mtp,
        .dim = geom.dim,
        .q_lora = geom.q_lora,
        .head_dim = dcfg.head_dim,
        .heads = dcfg.heads,
        .hc_mult = dcfg.hc_mult,
        .dspark_experts = dcfg.dspark.experts,
        .markov_rank = dcfg.dspark.rank,
    };

    // 1. Load DSpark LoRA adapter (`<adapter_dir>/dspark_lora.safetensors`).
    const lora_path = try std.fs.path.join(a, &.{ opts.adapter_dir, lora_filename });
    defer a.free(lora_path);
    const lora_raw = readWholeFile(a, io, lora_path) catch |e| return if (e == error.FileNotFound) error.DsparkAdapterMissing else e;
    defer a.free(lora_raw);
    var lora_st = try st.parse(a, lora_raw);
    defer lora_st.deinit(a);
    const lora_scale = try parseAdapterScale(&lora_st.metadata);

    // 2. Check optional merged Markov head (`<adapter_dir>/dspark_markov.safetensors`).
    var markov_raw: ?[]u8 = null;
    defer if (markov_raw) |mr| a.free(mr);
    var markov_st: ?st.File = null;
    defer if (markov_st) |*ms| ms.deinit(a);
    var markov_embed_view: ?st.TensorView = null;
    var markov_head_view: ?st.TensorView = null;
    {
        const mp = try std.fs.path.join(a, &.{ opts.adapter_dir, markov_filename });
        defer a.free(mp);
        if (readWholeFile(a, io, mp)) |raw| {
            markov_raw = raw;
            markov_st = try st.parse(a, raw);
            var eb: [96]u8 = undefined;
            var hb: [96]u8 = undefined;
            const last = n_mtp - 1;
            const e_key = try std.fmt.bufPrint(&eb, "mtp.{d}.markov_head.embed.weight", .{last});
            const h_key = try std.fmt.bufPrint(&hb, "mtp.{d}.markov_head.head.weight", .{last});
            const ev = markov_st.?.tensors.get(e_key);
            const hv = markov_st.?.tensors.get(h_key);
            if (ev != null or hv != null) {
                if (ev == null or hv == null) return error.DsparkMarkovIncomplete;
                const e_t = ev.?;
                const h_t = hv.?;
                if (!std.mem.eql(u8, e_t.dtype, "BF16") or !std.mem.eql(u8, h_t.dtype, "BF16")) return error.DsparkMarkovDtype;
                if (e_t.shape.len != 2 or h_t.shape.len != 2 or
                    e_t.shape[0] != dcfg.vocab or e_t.shape[1] != dcfg.dspark.rank or
                    h_t.shape[0] != dcfg.vocab or h_t.shape[1] != dcfg.dspark.rank)
                    return error.DsparkMarkovShape;
                const want_elems = std.math.mul(usize, dcfg.vocab, dcfg.dspark.rank) catch return error.DsparkMarkovShape;
                const want_bytes = std.math.mul(usize, want_elems, 2) catch return error.DsparkMarkovShape;
                if (e_t.bytes.len != want_bytes or h_t.bytes.len != want_bytes) return error.DsparkMarkovShape;
                try checkBf16Finite(e_t.bytes);
                try checkBf16Finite(h_t.bytes);
                markov_embed_view = e_t;
                markov_head_view = h_t;
            }
        } else |e| {
            if (e != error.FileNotFound) return e;
        }
    }
    const has_markov = markov_embed_view != null and markov_head_view != null;

    // 2b. Check optional v2 DSpark extras (`<adapter_dir>/dspark_extras.safetensors`) and validate upfront.
    var extras_raw: ?[]u8 = null;
    defer if (extras_raw) |er| a.free(er);
    var extras_st: ?st.File = null;
    defer if (extras_st) |*es| es.deinit(a);
    var extras_tensors: usize = 0;
    {
        const ep = try std.fs.path.join(a, &.{ opts.adapter_dir, extras_filename });
        defer a.free(ep);
        if (readWholeFile(a, io, ep)) |raw| {
            extras_raw = raw;
            extras_st = try st.parse(a, raw);
            if (extras_st.?.tensors.count() > 0) {
                extras_tensors = try processExtras(a, &extras_st.?, extras_geom, null);
            }
        } else |e| {
            if (e != error.FileNotFound) return e;
        }
    }
    const has_extras = extras_tensors > 0;

    // 3. Open optional precomputed Loop3 DSpark Grams file.
    var gram_reader: ?GramReader = null;
    defer if (gram_reader) |*gr| gr.deinit();
    if (opts.grams_path) |gp| {
        gram_reader = try GramReader.open(a, io, gp);
    }

    // 4. Open base weights source (`--base-model` unquantized source or pack STQ dequant).
    var base_src: ?source.SafetensorsSource = null;
    defer if (base_src) |*s| s.deinit();
    if (opts.base_model_dir) |bdir| {
        var bd = try std.Io.Dir.cwd().openDir(io, bdir, .{ .iterate = true });
        defer bd.close(io);
        base_src = try source.SafetensorsSource.open(a, io, bd);
    }
    var pack_reader: ?PackDsparkReader = null;
    defer if (pack_reader) |*pr| pr.deinit();
    if (base_src == null) {
        pack_reader = try PackDsparkReader.init(a, io, opts.pack_dir, trunk_dec);
    }

    say(sink, "folding DSpark: {d} stage(s) + main_proj (spec1-w15, rate.n={d}, base={s}, grams={s}, markov={s}, extras={s}, block_size={d})", .{
        n_mtp,
        opts.rate.n,
        if (opts.base_model_dir != null) "unquantized source" else "pack STQ dequant",
        if (gram_reader != null) "calibrated" else "identity",
        if (has_markov) "merged" else "stock",
        if (has_extras) "v2" else "none",
        opts.block_size,
    });

    const cpu_pool = try pool_mod.Pool.init(a, @max(1, @min(pool_mod.cpuCount(), 16) - 1));
    defer cpu_pool.deinit();
    var stages: stages_mod.Stages = .{};
    var builder = pack.ShardBuilder.init(a);
    defer builder.deinit();

    var matrices_quantized: usize = 0;
    var lora_pairs_applied: usize = 0;
    var identity_grams: usize = 0;
    var grams_used_count: usize = 0;

    // 5. Fold `mtp.0.main_proj` `[n_targets * dim, dim]`.
    {
        const w = try a.alloc(f32, main_in * geom.dim);
        defer a.free(w);
        if (base_src) |*bs| {
            if (!bs.tensors.contains("mtp.0.main_proj.weight")) return error.BaseDsparkTensorMissing;
            try bs.readLinearPublic(a, "mtp.0.main_proj", geom.dim, main_in, w);
        } else {
            try pack_reader.?.decodeLinear(0, "mtp.0.main_proj", main_in, geom.dim, w);
        }
        if (try applyLoraIfPresent(a, &lora_st, "mtp.0.main_proj", w, main_in, geom.dim, lora_scale)) {
            lora_pairs_applied += 1;
        }
        const h_f32: ?[]f32 = if (gram_reader) |*gr| try gr.loadNormalizedF32("mtp.0.main_proj.gram", main_in) else null;
        defer if (h_f32) |hf| a.free(hf);
        if (h_f32 != null) grams_used_count += 1 else identity_grams += 1;

        var d = try dsv41.quantizeDense(a, cpu_pool, w, h_f32, main_in, geom.dim, opts.rate, opts.pin_pass, "mtp.0.main_proj", &stages);
        defer d.deinit(a);
        try addStqBank(&builder, "mtp.0.main_proj", d, &.{}, main_in, geom.dim, opts.rate);
        matrices_quantized += 1;
        say(sink, "  folded mtp.0.main_proj ({d}x{d}, gram={s})", .{ main_in, geom.dim, if (h_f32 != null) "calib" else "id" });
    }

    // 6. Fold all `n_mtp` stages' 8 dense trunk linears.
    const shapes = [8][2]usize{
        .{ geom.dim, geom.q_lora }, // 0: attn.wq_a
        .{ geom.dim, geom.kv_out }, // 1: attn.wkv
        .{ geom.q_lora, geom.q_out }, // 2: attn.wq_b
        .{ geom.gin, geom.o_lora }, // 3: attn.wo_a (grouped by geom.o_groups)
        .{ geom.o_in, geom.dim }, // 4: attn.wo_b
        .{ geom.dim, geom.inter }, // 5: ffn.shared_experts.w1
        .{ geom.dim, geom.inter }, // 6: ffn.shared_experts.w3
        .{ geom.inter, geom.dim }, // 7: ffn.shared_experts.w2
    };

    for (0..n_mtp) |si| {
        // Load shared input Grams once per stage (`attn_in` shared by wq_a & wkv; `ffn_in` shared by w1 & w3).
        var gk_buf: [96]u8 = undefined;
        const h_attn_in: ?[]f32 = if (gram_reader) |*gr|
            try gr.loadNormalizedF32(try std.fmt.bufPrint(&gk_buf, "mtp.{d}.attn_in.gram", .{si}), geom.dim)
        else
            null;
        defer if (h_attn_in) |hf| a.free(hf);

        const h_ffn_in: ?[]f32 = if (gram_reader) |*gr|
            try gr.loadNormalizedF32(try std.fmt.bufPrint(&gk_buf, "mtp.{d}.ffn_in.gram", .{si}), geom.dim)
        else
            null;
        defer if (h_ffn_in) |hf| a.free(hf);

        for (dsv_loop.folded_matrix_tails, shapes, 0..) |tail, sh, mi| {
            var out_base_buf: [128]u8 = undefined;
            const out_base = try std.fmt.bufPrint(&out_base_buf, "mtp.{d}.{s}", .{ si, tail });

            if (mi == 3) {
                // Grouped attn.wo_a: [o_groups, gin, o_lora]
                const groups = geom.o_groups;
                const gin = sh[0];
                const ol = sh[1];
                const tiles = (gin / 16) * (ol / 16) * opts.rate.n;
                const tr_all = try a.alloc(u16, groups * tiles);
                defer a.free(tr_all);
                const suh_all = try a.alloc(u16, groups * gin);
                defer a.free(suh_all);
                const svh_all = try a.alloc(u16, groups * ol);
                defer a.free(svh_all);
                const part = try a.alloc(f32, gin * ol);
                defer a.free(part);

                var src_woa_all: ?[]f32 = null;
                defer if (src_woa_all) |sw| a.free(sw);
                if (base_src) |*bs| {
                    var wb: [128]u8 = undefined;
                    const w_key = try std.fmt.bufPrint(&wb, "{s}.weight", .{out_base});
                    if (!bs.tensors.contains(w_key)) return error.BaseDsparkTensorMissing;
                    const sw = try a.alloc(f32, gin * groups * ol);
                    errdefer a.free(sw);
                    try bs.readLinearPublic(a, out_base, groups * ol, gin, sw);
                    src_woa_all = sw;
                }

                var any_group_gram = false;
                for (0..groups) |g| {
                    if (src_woa_all) |sw| {
                        const total_out = groups * ol;
                        for (0..gin) |r| @memcpy(part[r * ol ..][0..ol], sw[r * total_out + g * ol ..][0..ol]);
                    } else {
                        try pack_reader.?.decodeWoAGroup(si, g, groups, gin, ol, part);
                    }
                    var ap_buf: [128]u8 = undefined;
                    const ap = try std.fmt.bufPrint(&ap_buf, "mtp.{d}.attn.linears.wo_a.g{d}", .{ si, g });
                    if (try applyLoraIfPresent(a, &lora_st, ap, part, gin, ol, lora_scale)) {
                        lora_pairs_applied += 1;
                    }
                    const h_g: ?[]f32 = if (gram_reader) |*gr|
                        try gr.loadNormalizedF32(try std.fmt.bufPrint(&gk_buf, "mtp.{d}.wo_a_in.g{d}.gram", .{ si, g }), gin)
                    else
                        null;
                    defer if (h_g) |hf| a.free(hf);
                    if (h_g != null) any_group_gram = true;

                    var nb: [160]u8 = undefined;
                    const sign_name = try std.fmt.bufPrint(&nb, "{s}@{d}", .{ out_base, g });
                    var d = try dsv41.quantizeDense(a, cpu_pool, part, h_g, gin, ol, opts.rate, opts.pin_pass, sign_name, &stages);
                    defer d.deinit(a);
                    @memcpy(tr_all[g * tiles ..][0..tiles], d.trellis);
                    @memcpy(suh_all[g * gin ..][0..gin], d.suh);
                    @memcpy(svh_all[g * ol ..][0..ol], d.svh);
                }
                if (any_group_gram) grams_used_count += 1 else identity_grams += 1;
                try addStqBank(&builder, out_base, .{ .trellis = tr_all, .suh = suh_all, .svh = svh_all }, &.{groups}, gin, ol, opts.rate);
            } else {
                const in_d = sh[0];
                const out_d = sh[1];
                const w = try a.alloc(f32, in_d * out_d);
                defer a.free(w);
                if (base_src) |*bs| {
                    var wb: [128]u8 = undefined;
                    const w_key = try std.fmt.bufPrint(&wb, "{s}.weight", .{out_base});
                    if (!bs.tensors.contains(w_key)) return error.BaseDsparkTensorMissing;
                    try bs.readLinearPublic(a, out_base, out_d, in_d, w);
                } else {
                    try pack_reader.?.decodeLinear(si, out_base, in_d, out_d, w);
                }
                var ap_buf: [128]u8 = undefined;
                const ap = try std.fmt.bufPrint(&ap_buf, "mtp.{d}.{s}", .{ si, adapterTailForMatrix(mi) });
                if (try applyLoraIfPresent(a, &lora_st, ap, w, in_d, out_d, lora_scale)) {
                    lora_pairs_applied += 1;
                }

                var owned_h: ?[]f32 = null;
                defer if (owned_h) |hf| a.free(hf);
                const h_f32: ?[]const f32 = switch (mi) {
                    0, 1 => h_attn_in,
                    2 => blk: {
                        owned_h = if (gram_reader) |*gr|
                            try gr.loadNormalizedF32(try std.fmt.bufPrint(&gk_buf, "mtp.{d}.q_lora.gram", .{si}), in_d)
                        else
                            null;
                        break :blk owned_h;
                    },
                    4 => blk: {
                        owned_h = if (gram_reader) |*gr|
                            try gr.loadNormalizedF32(try std.fmt.bufPrint(&gk_buf, "mtp.{d}.wo_b_in.gram", .{si}), in_d)
                        else
                            null;
                        break :blk owned_h;
                    },
                    5, 6 => h_ffn_in,
                    7 => blk: {
                        owned_h = if (gram_reader) |*gr|
                            try gr.loadNormalizedF32(try std.fmt.bufPrint(&gk_buf, "mtp.{d}.shared_act.gram", .{si}), in_d)
                        else
                            null;
                        break :blk owned_h;
                    },
                    else => unreachable,
                };
                if (h_f32 != null) grams_used_count += 1 else identity_grams += 1;

                var d = try dsv41.quantizeDense(a, cpu_pool, w, h_f32, in_d, out_d, opts.rate, opts.pin_pass, out_base, &stages);
                defer d.deinit(a);
                try addStqBank(&builder, out_base, d, &.{}, in_d, out_d, opts.rate);
            }
            matrices_quantized += 1;
        }
        say(sink, "  folded mtp stage {d}/{d}", .{ si + 1, n_mtp });
    }

    // 7. Reject silent no-op folds where no LoRA pair matched and no Markov/extras were supplied.
    if (lora_pairs_applied == 0 and !has_markov and !has_extras) return error.DsparkAdapterEmpty;

    // 8. Copy optional merged BF16 Markov head weights.
    if (has_markov) {
        const last = n_mtp - 1;
        var eb: [96]u8 = undefined;
        var hb: [96]u8 = undefined;
        const e_key = try std.fmt.bufPrint(&eb, "mtp.{d}.markov_head.embed.weight", .{last});
        const h_key = try std.fmt.bufPrint(&hb, "mtp.{d}.markov_head.head.weight", .{last});
        const ev = markov_embed_view.?;
        const hv = markov_head_view.?;
        try builder.add(e_key, "BF16", ev.shape, ev.bytes);
        try builder.add(h_key, "BF16", hv.shape, hv.bytes);
        say(sink, "  copied merged BF16 markov_head ({d}x{d})", .{ dcfg.vocab, dcfg.dspark.rank });
    }

    // 8b. Emit optional v2 DSpark extras (`3 + 13 * n_mtp` canonical tensors).
    if (has_extras) {
        const emitted = try processExtras(a, &extras_st.?, extras_geom, &builder);
        say(sink, "  copied {d} v2 DSpark extra tensors (canonical mtp.* dtypes/shapes)", .{emitted});
    }

    // 9. Compute self-verifying hashes and write atomically.
    const base_sha = try dsv_loop.computeBaseDsparkSha256(a, io, opts.pack_dir, dcfg.n_mtp);
    const base_sha_hex = std.fmt.bytesToHex(base_sha, .lower);

    var ah = std.crypto.hash.sha2.Sha256.init(.{});
    ah.update(lora_raw);
    if (has_markov) if (markov_raw) |mr| ah.update(mr);
    if (has_extras) if (extras_raw) |er| ah.update(er);
    var adapter_sha: [32]u8 = undefined;
    ah.final(&adapter_sha);
    const adapter_sha_hex = std.fmt.bytesToHex(adapter_sha, .lower);

    var rate_buf: [16]u8 = undefined;
    var nmtp_buf: [16]u8 = undefined;
    var scale_buf: [32]u8 = undefined;
    var block_buf: [16]u8 = undefined;
    const used_grams = grams_used_count > 0;
    const out_bytes = builder.size();

    const out_full = if (opts.out_path) |p|
        try a.dupe(u8, p)
    else if (opts.loop_dir) |ld|
        try std.fs.path.join(a, &.{ ld, dsv_loop.folded_dspark_filename })
    else
        try std.fs.path.join(a, &.{ opts.pack_dir, dsv_loop.baked_subdir, dsv_loop.folded_dspark_filename });
    defer a.free(out_full);

    const out_dir_path = std.fs.path.dirname(out_full) orelse ".";
    const out_file_name = std.fs.path.basename(out_full);
    try host.io_util.makeDirPath(io, out_dir_path);
    var out_dir = try std.Io.Dir.cwd().openDir(io, out_dir_path, .{});
    defer out_dir.close(io);

    var meta_buf: [13][2][]const u8 = undefined;
    var meta_n: usize = 0;
    meta_buf[meta_n] = .{ "format", dsv_loop.folded_dspark_format };
    meta_n += 1;
    meta_buf[meta_n] = .{ "codec", dsv_loop.folded_codec };
    meta_n += 1;
    meta_buf[meta_n] = .{ "quantizer", dsv_loop.folded_quantizer };
    meta_n += 1;
    meta_buf[meta_n] = .{ "rate_n", try std.fmt.bufPrint(&rate_buf, "{d}", .{opts.rate.n}) };
    meta_n += 1;
    meta_buf[meta_n] = .{ "n_mtp", try std.fmt.bufPrint(&nmtp_buf, "{d}", .{dcfg.n_mtp}) };
    meta_n += 1;
    meta_buf[meta_n] = .{ "base_dspark_sha256", &base_sha_hex };
    meta_n += 1;
    meta_buf[meta_n] = .{ "adapter_sha256", &adapter_sha_hex };
    meta_n += 1;
    meta_buf[meta_n] = .{ "has_markov", if (has_markov) "true" else "false" };
    meta_n += 1;
    meta_buf[meta_n] = .{ "has_extras", if (has_extras) "true" else "false" };
    meta_n += 1;
    if (opts.block_size > 0) {
        meta_buf[meta_n] = .{ "block_size", try std.fmt.bufPrint(&block_buf, "{d}", .{opts.block_size}) };
        meta_n += 1;
    }
    meta_buf[meta_n] = .{ "lora_scale", try std.fmt.bufPrint(&scale_buf, "{d}", .{lora_scale}) };
    meta_n += 1;
    meta_buf[meta_n] = .{ "used_grams", if (used_grams) "true" else "false" };
    meta_n += 1;
    meta_buf[meta_n] = .{ "encoder", opts.version };
    meta_n += 1;

    try builder.flush(io, out_dir, out_file_name, meta_buf[0..meta_n]);

    say(sink, "wrote {s} ({d:.1} MB, {d} matrices, {d} LoRA pairs, markov={s}, extras={d}, block_size={d})", .{
        out_full,
        @as(f64, @floatFromInt(out_bytes)) / (1024.0 * 1024.0),
        matrices_quantized,
        lora_pairs_applied,
        if (has_markov) "merged" else "stock",
        extras_tensors,
        opts.block_size,
    });

    return .{
        .n_mtp = n_mtp,
        .matrices_quantized = matrices_quantized,
        .lora_pairs_applied = lora_pairs_applied,
        .has_markov = has_markov,
        .has_extras = has_extras,
        .extras_tensors = extras_tensors,
        .block_size = opts.block_size,
        .used_grams = used_grams,
        .identity_grams = identity_grams,
        .used_base_model = opts.base_model_dir != null,
        .rate_n = opts.rate.n,
        .out_bytes = out_bytes,
    };
}

// ── CPU unit tests ───────────────────────────────────────────────────────

const testing = std.testing;

test "dspark fold: GramReader loads F64 and F32 Grams, normalizes by mean diag, falls back on missing/zero, and rejects non-finite" {
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    var builder = pack.ShardBuilder.init(a);
    defer builder.deinit();

    // F64 2x2 Gram: diag mean = (20 + 60) / 2 = 40 -> normalized [[0.5, 0.25], [0.25, 1.5]]
    const g64 = [_]f64{ 20.0, 10.0, 10.0, 60.0 };
    try builder.add("mtp.0.attn_in.gram", "F64", &.{ 2, 2 }, std.mem.sliceAsBytes(&g64));
    // F32 2x2 Gram: diag mean = (4 + 12) / 2 = 8 -> normalized [[0.5, -0.25], [-0.25, 1.5]]
    const g32 = [_]f32{ 4.0, -2.0, -2.0, 12.0 };
    try builder.add("mtp.0.q_lora.gram", "F32", &.{ 2, 2 }, std.mem.sliceAsBytes(&g32));
    // Zero-diagonal Gram -> clean identity fallback (null)
    const gzero = [_]f64{ 0.0, 0.0, 0.0, 0.0 };
    try builder.add("mtp.0.ffn_in.gram", "F64", &.{ 2, 2 }, std.mem.sliceAsBytes(&gzero));
    // Non-finite Gram -> error.FoldGramNonFinite
    const gnan = [_]f64{ 1.0, std.math.nan(f64), 0.0, 1.0 };
    try builder.add("mtp.0.bad.gram", "F64", &.{ 2, 2 }, std.mem.sliceAsBytes(&gnan));

    try builder.flush(io, tmp.dir, "grams.safetensors", &.{});
    const gp = try tmp.dir.realPathFileAlloc(io, "grams.safetensors", a);
    defer a.free(gp);

    var gr = try GramReader.open(a, io, gp);
    defer gr.deinit();

    const h64 = (try gr.loadNormalizedF32("mtp.0.attn_in.gram", 2)) orelse return error.TestUnexpectedResult;
    defer a.free(h64);
    try testing.expectEqualSlices(f32, &.{ 0.5, 0.25, 0.25, 1.5 }, h64);

    const h32 = (try gr.loadNormalizedF32("mtp.0.q_lora.gram", 2)) orelse return error.TestUnexpectedResult;
    defer a.free(h32);
    try testing.expectEqualSlices(f32, &.{ 0.5, -0.25, -0.25, 1.5 }, h32);

    try testing.expect((try gr.loadNormalizedF32("mtp.0.missing.gram", 2)) == null);
    try testing.expect((try gr.loadNormalizedF32("mtp.0.ffn_in.gram", 2)) == null);
    try expectError(error.FoldGramShapeMismatch, gr.loadNormalizedF32("mtp.0.attn_in.gram", 4));
    try expectError(error.FoldGramNonFinite, gr.loadNormalizedF32("mtp.0.bad.gram", 2));
}

test "dspark fold: parseAdapterScale and applyLoraIfPresent validate metadata, shapes, half-pairs, and exact f64 merge" {
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    var builder = pack.ShardBuilder.init(a);
    defer builder.deinit();

    const la = [_]f32{ 1.0, 2.0, -1.0, 0.5, 0.25, -0.75 }; // [3, 2]
    const lb = [_]f32{ 0.5, -0.5, 1.0, 2.0 }; // [2, 2]
    const half = [_]f32{ 1.0, 2.0 };
    const nan_b = [_]f32{ 0.0, std.math.nan(f32), 0.0, 0.0 };

    try builder.add("mtp.0.main_proj.lora_a", "F32", &.{ 3, 2 }, std.mem.sliceAsBytes(&la));
    try builder.add("mtp.0.main_proj.lora_b", "F32", &.{ 2, 2 }, std.mem.sliceAsBytes(&lb));
    try builder.add("mtp.0.half.lora_a", "F32", &.{ 1, 2 }, std.mem.sliceAsBytes(&half));
    try builder.add("mtp.0.nan.lora_a", "F32", &.{ 3, 2 }, std.mem.sliceAsBytes(&la));
    try builder.add("mtp.0.nan.lora_b", "F32", &.{ 2, 2 }, std.mem.sliceAsBytes(&nan_b));
    try builder.flush(io, tmp.dir, "lora.safetensors", &.{
        .{ "format", lora_adapter_format },
        .{ "rank", "2" },
        .{ "alpha", "4.0" },
        .{ "scale", "2.0" },
    });

    const lp = try tmp.dir.realPathFileAlloc(io, "lora.safetensors", a);
    defer a.free(lp);
    const raw = try readWholeFile(a, io, lp);
    defer a.free(raw);
    var sf = try st.parse(a, raw);
    defer sf.deinit(a);

    const sc = try parseAdapterScale(&sf.metadata);
    try testing.expectEqual(@as(f32, 2.0), sc);

    var w = [_]f32{ 10, 20, 30, 40, 50, 60 }; // [3, 2]
    try testing.expect(try applyLoraIfPresent(a, &sf, "mtp.0.main_proj", &w, 3, 2, sc));
    // Row 0: [1, 2] @ [[0.5, -0.5], [1, 2]] = [2.5, 3.5] * 2 = [5, 7] -> [15, 27]
    try testing.expectApproxEqAbs(@as(f32, 15.0), w[0], 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 27.0), w[1], 1e-6);

    try testing.expect(!(try applyLoraIfPresent(a, &sf, "mtp.0.absent", &w, 3, 2, sc)));
    try expectError(error.DsparkAdapterMalformed, applyLoraIfPresent(a, &sf, "mtp.0.half", &w, 1, 2, sc));
    try expectError(error.DsparkAdapterShape, applyLoraIfPresent(a, &sf, "mtp.0.main_proj", &w, 2, 2, sc));
    try expectError(error.DsparkAdapterNonFinite, applyLoraIfPresent(a, &sf, "mtp.0.nan", &w, 3, 2, sc));

    // BF16 finiteness guard for merged Markov head tensors.
    const ok_bf16 = [_]u16{ 0x0000, 0x3F80, 0xBF80, 0x7F7F }; // 0, 1, -1, max finite
    const inf_bf16 = [_]u16{ 0x3F80, 0x7F80 }; // +Inf
    const nan_bf16 = [_]u16{ 0x3F80, 0x7FC0 }; // qNaN
    try checkBf16Finite(std.mem.sliceAsBytes(&ok_bf16));
    try expectError(error.DsparkMarkovNonFinite, checkBf16Finite(std.mem.sliceAsBytes(&inf_bf16)));
    try expectError(error.DsparkMarkovNonFinite, checkBf16Finite(std.mem.sliceAsBytes(&nan_bf16)));
    try expectError(error.DsparkMarkovShape, checkBf16Finite(&[_]u8{ 0x00, 0x3F, 0x80 }));
}

test "dspark fold: f32ToBf16 RNE and processExtras convert all v2 extras to canonical dtypes/shapes and reject corrupt inputs" {
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    // RNE check: 1.0 -> 0x3F80, -2.5 -> 0xC020, tie-to-even at ULP midpoint.
    try testing.expectEqual(@as(u16, 0x3F80), f32ToBf16(1.0));
    try testing.expectEqual(@as(u16, 0xC020), f32ToBf16(-2.5));
    try testing.expectEqual(@as(u16, 0x3F80), f32ToBf16(@bitCast(@as(u32, 0x3F80_8000)))); // even stays even
    try testing.expectEqual(@as(u16, 0x3F82), f32ToBf16(@bitCast(@as(u32, 0x3F81_8000)))); // odd rounds up to even

    const geom: ExtrasGeom = .{
        .n_mtp = 2,
        .dim = 8,
        .q_lora = 4,
        .head_dim = 4,
        .heads = 2,
        .hc_mult = 2, // hc_mix = 8, hc_in = 16
        .dspark_experts = 4,
        .markov_rank = 4,
    };

    const makeExtras = struct {
        fn run(
            alloc: std.mem.Allocator,
            test_io: std.Io,
            dir: std.Io.Dir,
            fname: []const u8,
            g: ExtrasGeom,
            use_1d_alt: bool,
            drop_sink: bool,
            inject_nan: bool,
        ) ![]u8 {
            var b = pack.ShardBuilder.init(alloc);
            defer b.deinit();
            const hc_mix = (2 + g.hc_mult) * g.hc_mult;
            const hc_in = g.hc_mult * g.dim;
            var scratch = try alloc.alloc(f32, @max(hc_mix * hc_in, g.dim + g.markov_rank));
            defer alloc.free(scratch);
            for (scratch, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 7)) * 0.25 - 0.5;

            try b.add("conf_proj", "F32", &.{ 1, g.dim + g.markov_rank }, std.mem.sliceAsBytes(scratch[0 .. g.dim + g.markov_rank]));
            try b.add("main_norm", "F32", &.{g.dim}, std.mem.sliceAsBytes(scratch[0..g.dim]));
            try b.add("final_norm", "F32", &.{g.dim}, std.mem.sliceAsBytes(scratch[0..g.dim]));

            var kb: [64]u8 = undefined;
            for (0..g.n_mtp) |si| {
                try b.add(try std.fmt.bufPrint(&kb, "stages.{d}.attn_norm", .{si}), "F32", &.{g.dim}, std.mem.sliceAsBytes(scratch[0..g.dim]));
                try b.add(try std.fmt.bufPrint(&kb, "stages.{d}.ffn_norm", .{si}), "F32", &.{g.dim}, std.mem.sliceAsBytes(scratch[0..g.dim]));
                try b.add(try std.fmt.bufPrint(&kb, "stages.{d}.q_norm", .{si}), "F32", &.{g.q_lora}, std.mem.sliceAsBytes(scratch[0..g.q_lora]));
                try b.add(try std.fmt.bufPrint(&kb, "stages.{d}.kv_norm", .{si}), "F32", &.{g.head_dim}, std.mem.sliceAsBytes(scratch[0..g.head_dim]));
                if (!drop_sink or si == 0) {
                    const sink_sh: []const usize = if (use_1d_alt) &.{g.heads} else &.{ 1, g.heads, 1 };
                    try b.add(try std.fmt.bufPrint(&kb, "stages.{d}.attn_sink", .{si}), "F32", sink_sh, std.mem.sliceAsBytes(scratch[0..g.heads]));
                }
                if (inject_nan and si == 1) scratch[0] = std.math.nan(f32);
                try b.add(try std.fmt.bufPrint(&kb, "stages.{d}.gate_w", .{si}), "F32", &.{ g.dspark_experts, g.dim }, std.mem.sliceAsBytes(scratch[0 .. g.dspark_experts * g.dim]));
                if (inject_nan and si == 1) scratch[0] = 0.0;
                const gb_sh: []const usize = if (use_1d_alt) &.{g.dspark_experts} else &.{ 1, g.dspark_experts };
                try b.add(try std.fmt.bufPrint(&kb, "stages.{d}.gate_bias", .{si}), "F32", gb_sh, std.mem.sliceAsBytes(scratch[0..g.dspark_experts]));
                try b.add(try std.fmt.bufPrint(&kb, "stages.{d}.hc_attn_fn", .{si}), "F32", &.{ hc_mix, hc_in }, std.mem.sliceAsBytes(scratch[0 .. hc_mix * hc_in]));
                try b.add(try std.fmt.bufPrint(&kb, "stages.{d}.hc_attn_scale", .{si}), "F32", &.{3}, std.mem.sliceAsBytes(scratch[0..3]));
                try b.add(try std.fmt.bufPrint(&kb, "stages.{d}.hc_attn_base", .{si}), "F32", &.{hc_mix}, std.mem.sliceAsBytes(scratch[0..hc_mix]));
                try b.add(try std.fmt.bufPrint(&kb, "stages.{d}.hc_ffn_fn", .{si}), "F32", &.{ hc_mix, hc_in }, std.mem.sliceAsBytes(scratch[0 .. hc_mix * hc_in]));
                try b.add(try std.fmt.bufPrint(&kb, "stages.{d}.hc_ffn_scale", .{si}), "F32", &.{3}, std.mem.sliceAsBytes(scratch[0..3]));
                try b.add(try std.fmt.bufPrint(&kb, "stages.{d}.hc_ffn_base", .{si}), "F32", &.{hc_mix}, std.mem.sliceAsBytes(scratch[0..hc_mix]));
            }
            try b.flush(test_io, dir, fname, &.{});
            const full = try dir.realPathFileAlloc(test_io, fname, alloc);
            defer alloc.free(full);
            return readWholeFile(alloc, test_io, full);
        }
    }.run;

    // 1. Full 29-tensor (3 + 13*2) roundtrip with 3D/2D shapes, plus 1D alt shapes normalized to canonical shapes.
    for ([_]bool{ false, true }) |use_1d| {
        const raw = try makeExtras(a, io, tmp.dir, "ok.st", geom, use_1d, false, false);
        defer a.free(raw);
        var sf = try st.parse(a, raw);
        defer sf.deinit(a);

        try testing.expectEqual(@as(usize, 3 + 13 * geom.n_mtp), try processExtras(a, &sf, geom, null));

        var out_b = pack.ShardBuilder.init(a);
        defer out_b.deinit();
        try testing.expectEqual(@as(usize, 3 + 13 * geom.n_mtp), try processExtras(a, &sf, geom, &out_b));
        try out_b.flush(io, tmp.dir, "out.st", &.{});
        const out_p = try tmp.dir.realPathFileAlloc(io, "out.st", a);
        defer a.free(out_p);
        const out_raw = try readWholeFile(a, io, out_p);
        defer a.free(out_raw);
        var out_sf = try st.parse(a, out_raw);
        defer out_sf.deinit(a);

        try testing.expectEqual(@as(usize, 29), out_sf.tensors.count());
        try testing.expectEqualStrings("F32", out_sf.tensors.get("mtp.1.confidence_head.proj.weight").?.dtype);
        try testing.expectEqualStrings("BF16", out_sf.tensors.get("mtp.0.main_norm.weight").?.dtype);
        try testing.expectEqualStrings("BF16", out_sf.tensors.get("mtp.1.norm.weight").?.dtype);
        try testing.expectEqualStrings("BF16", out_sf.tensors.get("mtp.0.ffn.gate.weight").?.dtype);
        const sink_v = out_sf.tensors.get("mtp.0.attn.attn_sink").?;
        try testing.expectEqualStrings("F32", sink_v.dtype);
        try testing.expectEqualSlices(usize, &.{ 1, 2, 1 }, sink_v.shape);
        const gb_v = out_sf.tensors.get("mtp.0.ffn.gate.bias").?;
        try testing.expectEqualStrings("F32", gb_v.dtype);
        try testing.expectEqualSlices(usize, &.{ 1, 4 }, gb_v.shape);
    }

    // 2. Reject missing tensor and NaN values.
    {
        const raw = try makeExtras(a, io, tmp.dir, "miss.st", geom, false, true, false);
        defer a.free(raw);
        var sf = try st.parse(a, raw);
        defer sf.deinit(a);
        try expectError(error.DsparkExtrasIncomplete, processExtras(a, &sf, geom, null));
    }
    {
        const raw = try makeExtras(a, io, tmp.dir, "nan.st", geom, false, false, true);
        defer a.free(raw);
        var sf = try st.parse(a, raw);
        defer sf.deinit(a);
        try expectError(error.DsparkExtrasNonFinite, processExtras(a, &sf, geom, null));
    }
}

test "dspark fold: vectorized finite scans, Gram scalers, and F32->BF16 match scalar across edge lengths and specials" {
    const t = std.testing;
    const a = t.allocator;
    var prng = std.Random.DefaultPrng.init(0xd5a4_f01d);
    const rnd = prng.random();
    const lens = [_]usize{ 0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 65 };
    for (lens) |n| {
        // 1. F32 finite check, copyF32FiniteSlice, scaleLeF32ToF32Finite, convertLeF32ToBf16Finite
        const f32_bytes = try a.alloc(u8, n * 4);
        defer a.free(f32_bytes);
        const want_f32 = try a.alloc(f32, n);
        defer a.free(want_f32);
        const want_scaled = try a.alloc(f32, n);
        defer a.free(want_scaled);
        const got_scaled = try a.alloc(f32, n);
        defer a.free(got_scaled);
        const want_bf16 = try a.alloc(u16, n);
        defer a.free(want_bf16);
        const got_bf16 = try a.alloc(u16, n);
        defer a.free(got_bf16);
        const inv_mean: f64 = 0.375;
        for (0..n) |i| {
            const v: f32 = if (i == 0) -0.0 else if (i == 1) 0.0 else rnd.floatNorm(f32) * 10.0;
            std.mem.writeInt(u32, f32_bytes[i * 4 ..][0..4], @bitCast(v), .little);
            want_f32[i] = v;
            want_scaled[i] = @floatCast(@as(f64, v) * inv_mean);
            want_bf16[i] = std.mem.nativeToLittle(u16, f32ToBf16(v));
        }
        try t.expect(isLeF32Finite(f32_bytes));
        const copied = try copyF32FiniteSlice(a, f32_bytes);
        defer a.free(copied);
        try t.expectEqualSlices(u8, std.mem.sliceAsBytes(want_f32), std.mem.sliceAsBytes(copied));
        try scaleLeF32ToF32Finite(f32_bytes, inv_mean, got_scaled);
        try t.expectEqualSlices(u8, std.mem.sliceAsBytes(want_scaled), std.mem.sliceAsBytes(got_scaled));
        try convertLeF32ToBf16Finite(f32_bytes, got_bf16);
        try t.expectEqualSlices(u16, want_bf16, got_bf16);
        try convertLeF32ToBf16Finite(f32_bytes, null);

        // 2. F64 finite check and scaleLeF64ToF32Finite
        const f64_bytes = try a.alloc(u8, n * 8);
        defer a.free(f64_bytes);
        for (0..n) |i| {
            const v: f64 = if (i == 0) -0.0 else rnd.floatNorm(f64) * 10.0;
            std.mem.writeInt(u64, f64_bytes[i * 8 ..][0..8], @bitCast(v), .little);
            want_scaled[i] = @floatCast(v * inv_mean);
        }
        try t.expect(isLeF64Finite(f64_bytes));
        try scaleLeF64ToF32Finite(f64_bytes, inv_mean, got_scaled);
        try t.expectEqualSlices(u8, std.mem.sliceAsBytes(want_scaled), std.mem.sliceAsBytes(got_scaled));

        // 3. BF16 finite check
        const bf16_bytes = try a.alloc(u8, n * 2);
        defer a.free(bf16_bytes);
        for (0..n) |i| {
            var bits = rnd.int(u16);
            if ((bits & 0x7F80) == 0x7F80) bits &= ~@as(u16, 0x0080);
            std.mem.writeInt(u16, bf16_bytes[i * 2 ..][0..2], bits, .little);
        }
        try t.expect(isLeBf16Finite(bf16_bytes));

        if (n > 0) {
            // Non-finite detection in last lane (covers both vector and tail paths).
            std.mem.writeInt(u32, f32_bytes[(n - 1) * 4 ..][0..4], @bitCast(std.math.nan(f32)), .little);
            try t.expect(!isLeF32Finite(f32_bytes));
            try expectError(error.DsparkAdapterNonFinite, copyF32FiniteSlice(a, f32_bytes));
            try expectError(error.DsparkExtrasNonFinite, convertLeF32ToBf16Finite(f32_bytes, got_bf16));

            // BF16 rounding overflow from finite f32 max (`3.4028235e38` -> BF16 +Inf).
            std.mem.writeInt(u32, f32_bytes[(n - 1) * 4 ..][0..4], @bitCast(std.math.floatMax(f32)), .little);
            try expectError(error.DsparkExtrasNonFinite, convertLeF32ToBf16Finite(f32_bytes, got_bf16));

            // F64 -> F32 scaling overflow (`1e300 * 1.0` -> F32 Inf).
            std.mem.writeInt(u64, f64_bytes[(n - 1) * 8 ..][0..8], @bitCast(@as(f64, 1e300)), .little);
            try expectError(error.FoldGramNonFinite, scaleLeF64ToF32Finite(f64_bytes, 1.0, got_scaled));

            std.mem.writeInt(u64, f64_bytes[(n - 1) * 8 ..][0..8], @bitCast(std.math.inf(f64)), .little);
            try t.expect(!isLeF64Finite(f64_bytes));

            std.mem.writeInt(u16, bf16_bytes[(n - 1) * 2 ..][0..2], 0xFF80, .little);
            try t.expect(!isLeBf16Finite(bf16_bytes));
        }
    }
}
